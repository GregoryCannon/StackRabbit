#!/usr/bin/env python3
"""Engine 2: Exact-Root + Deep Common-Random-Numbers (CRN) Rollout Search.

Evaluates top-K root placements per active game using exact 7-piece stratified ply-2 rollouts
(M = 7 * reps_per_piece rollouts per contender, weighted analytically by P_NES(q | prevPiece))
of horizon D >= 1 under a greedy 1-ply student policy, sharing the EXACT same M future piece
sequences across all K contenders of each game (CRN variance cancellation).

Batch-synchronous across all concurrent games with exact C++ `tr_expand_boards_single_piece`
and `tr_dedup_boards` deduplication before MPS inference.

Mathematical identity:
  When `depth == 1` and `reps_per_piece == 1` (M = 7), reduces bit-identically to exact 2-ply
  expectimax over top-K root contenders (`< 1e-5` Teq).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np
import torch

import deep_search as ds
import train_pilot as tp


def bind_single_piece_expand(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Binds C++ `tr_expand_boards_single_piece` onto the selfplay env library."""
    ds.bind_deep_search_lib(lib)
    if getattr(lib, "_single_piece_expand_bound", False):
        return lib
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.tr_expand_boards_single_piece.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
        c_u8_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_i32_p,
        c_u16_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
        c_f32_p,
        c_u8_p,
        c_u8_p,
    ]
    lib.tr_expand_boards_single_piece.restype = ctypes.c_int
    lib._single_piece_expand_bound = True  # type: ignore[attr-defined]
    return lib


@dataclass(frozen=True)
class CrnRolloutConfig:
    """Configuration for Exact-Root + Deep CRN Rollouts."""

    name: str = "crn_k4_r2_d8"
    k1: int = 4               # Top root contenders evaluated (0 means all legal ply-1 moves)
    reps_per_piece: int = 2   # M = 7 * reps_per_piece stratified rollouts per contender
    depth: int = 8            # Rollout depth D (number of greedy placements after root move, >= 1)
    dedup: bool = True
    max_lanes_chunk: int = 192  # ~192 * 28 ≈ 5,376 boards -> fits inside one 5632/6144 MPS call
    crn_seed: int = 1234567

    @property
    def num_rollouts(self) -> int:
        return tp.NUM_PIECES * self.reps_per_piece

    def validate(self) -> None:
        if self.k1 < 0 or self.k1 == 1:
            raise ValueError(f"k1 must be 0 (all) or >= 2, got {self.k1}")
        if self.reps_per_piece < 1:
            raise ValueError(f"reps_per_piece must be >= 1, got {self.reps_per_piece}")
        if self.depth < 1:
            raise ValueError(f"depth must be >= 1, got {self.depth}")
        if self.max_lanes_chunk < 1:
            raise ValueError(f"max_lanes_chunk must be >= 1, got {self.max_lanes_chunk}")


def _sample_nes_piece_sequences(
    num_games: int,
    reps_per_piece: int,
    depth: int,
    seed: int,
    move_step: int,
    game_ids: np.ndarray,
) -> np.ndarray:
    """Samples exact 7-piece stratified NES piece sequences of shape (num_games, 7*reps, depth).

    Step t=0 is deterministically stratified: rollout `q * reps + r` starts with piece `q in 0..6`.
    Steps t=1..depth-1 follow exact NES transition probabilities `P_NES(next | prev)`.
    Each game's sequences depend ONLY on `(seed, game_id, move_step)` so results are invariant
    to batch size and contender ordering.
    """
    m_tot = tp.NUM_PIECES * reps_per_piece
    seqs = np.empty((num_games, m_tot, depth), dtype=np.uint8)
    first_pieces = np.repeat(np.arange(tp.NUM_PIECES, dtype=np.uint8), reps_per_piece)
    seqs[:, :, 0] = first_pieces[None, :]
    if depth <= 1:
        return seqs

    # Exact integer cumulative transition table out of 64
    cdf = np.cumsum(tp.NES_TRANSITION_NUM.astype(np.int32), axis=1)  # (7, 7), last col == 64
    for gi in range(num_games):
        gid = int(game_ids[gi])
        # Deterministic per-(seed, gid, move_step) RNG
        s_mix = ((seed * 0x9E3779B97F4A7C15) ^ ((gid + 1) * 0xBF58476D1CE4E5B9) ^ ((move_step + 1) * 0x94D049BB133111EB)) & 0xFFFFFFFFFFFFFFFF
        rng = np.random.default_rng(s_mix)
        draws = rng.integers(0, 64, size=(m_tot, depth - 1), dtype=np.int32)
        prev = first_pieces.copy()
        for t in range(1, depth):
            u = draws[:, t - 1]
            # Vectorized lookup in (7, 7) CDF table
            nxt = (u[:, None] >= cdf[prev]).sum(axis=1).astype(np.uint8)
            seqs[gi, :, t] = nxt
            prev = nxt
    return seqs


def _expand_single_piece_np(
    lib: ctypes.CDLL,
    rows: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    piece: np.ndarray,
    *,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    base_lines: int,
    scratch: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_p = int(lines.shape[0])
    if num_p == 0:
        offs = np.zeros(1, dtype=np.int32)
        return (
            offs,
            np.empty((0, tp.BOARD_ROWS), dtype=np.uint16),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint8),
        )
    rows_c = np.ascontiguousarray(rows, dtype=np.uint16)
    lines_c = np.ascontiguousarray(lines, dtype=np.int32)
    level_c = np.ascontiguousarray(level, dtype=np.int32)
    piece_c = np.ascontiguousarray(piece, dtype=np.uint8)
    max_out = num_p * tp.MAX_PLACEMENTS

    if scratch is not None and int(scratch["rows"].shape[0]) >= max_out and int(scratch["offs"].shape[0]) >= num_p + 1:
        offs = scratch["offs"][: num_p + 1]
        out_rows = scratch["rows"]
        out_piece = scratch["piece"]
        out_lines = scratch["lines"]
        out_level = scratch["level"]
        out_reward = scratch["reward"]
        out_term = scratch["term"]
        out_hit = scratch["hit"]
    else:
        offs = np.empty(num_p + 1, dtype=np.int32)
        out_rows = np.empty((max_out, tp.BOARD_ROWS), dtype=np.uint16)
        out_piece = np.empty(max_out, dtype=np.uint8)
        out_lines = np.empty(max_out, dtype=np.int32)
        out_level = np.empty(max_out, dtype=np.int32)
        out_reward = np.empty(max_out, dtype=np.float32)
        out_term = np.empty(max_out, dtype=np.uint8)
        out_hit = np.empty(max_out, dtype=np.uint8)

    n_out = int(
        lib.tr_expand_boards_single_piece(
            num_p,
            rows_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            lines_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            level_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            piece_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(max_lines),
            int(start_level),
            1 if fixed_level else 0,
            int(base_lines),
            int(out_rows.shape[0]),
            offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            out_piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_term.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
    )
    if n_out < 0:
        raise RuntimeError(f"tr_expand_boards_single_piece failed (num_p={num_p}, max_out={out_rows.shape[0]})")
    return (
        offs,
        out_rows[:n_out],
        out_piece[:n_out],
        out_lines[:n_out],
        out_level[:n_out],
        out_reward[:n_out],
        out_term[:n_out],
        out_hit[:n_out],
    )


def compute_crn_rollout_q_values(
    lib: ctypes.CDLL,
    env: tp.CppBatchEnv,
    total: int,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    cfg: CrnRolloutConfig,
    *,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool = False,
    value_mode: str = "next_piece",
    stats: ds.SearchStats | None = None,
    base_lines: int | None = None,
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    rem_horizon: int | None = None,
    move_step: int = 0,
    global_game_offset: int = 0,
) -> np.ndarray:
    """Computes candidate Q-values via Exact-Root + Deep Stratified CRN Rollouts."""
    bind_single_piece_expand(lib)
    cfg.validate()
    eff_base_lines = int(env.base_lines) if base_lines is None else int(base_lines)
    if eff_base_lines != int(env.base_lines):
        raise ValueError(f"base_lines={eff_base_lines} != env.base_lines={env.base_lines}")
    if total == 0:
        return np.empty(0, dtype=np.float32)

    counts = env.offsets[1:] - env.offsets[:-1]
    act_games = np.flatnonzero(counts >= 2)
    if stats is not None:
        stats.moves_total += int(act_games.size)

    # Step 1: Root 1-ply screening over all ply-1 candidates
    q1 = ds.eval_candidates_q_dedup(
        lib, model, fe,
        env.rows[:total], env.piece[:total], env.lines[:total], env.level[:total],
        env.reward[:total], env.terminal[:total], env.hit_line_cap[:total],
        max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
        use_bf16=use_bf16, value_mode=value_mode, dedup=cfg.dedup, stats=stats, ply_idx=0,
        seam_eval=seam_eval, rem_horizon=rem_horizon,
    )
    if act_games.size == 0:
        return q1
    if stats is not None:
        stats.deep_moves_triggered += int(act_games.size)

    term1 = env.terminal[:total]
    r1_teq = env.reward[:total] * np.float32(1.0 / score_unit)

    # Pick top-k1 root contenders per multi-move game; mask un-expanded moves to -1e9
    q_out = q1.copy()
    for g in act_games:
        q_out[int(env.offsets[g]) : int(env.offsets[g + 1])] = np.float32(-1e9)

    nt_cands_list: list[int] = []
    nt_game_slot_list: list[int] = []
    for slot_i, g in enumerate(act_games):
        st, en = int(env.offsets[g]), int(env.offsets[g + 1])
        cnt = en - st
        if cfg.k1 <= 0 or cnt <= cfg.k1:
            cands = np.arange(st, en, dtype=np.int32)
        else:
            rel = np.argpartition(q1[st:en], -cfg.k1)[-cfg.k1:]
            cands = (st + rel).astype(np.int32)
        q_out[cands] = q1[cands]  # preserves terminal ply-1 values
        for ci in cands:
            if term1[ci] == 0:
                nt_cands_list.append(int(ci))
                nt_game_slot_list.append(slot_i)

    if not nt_cands_list:
        return q_out

    nt_cands = np.asarray(nt_cands_list, dtype=np.int32)
    nt_gslot = np.asarray(nt_game_slot_list, dtype=np.int32)
    n_nt = int(nt_cands.size)
    m_tot = cfg.num_rollouts  # 7 * reps_per_piece

    # Sample CRN sequences shared across all contenders of each active game
    g_ids = (global_game_offset + act_games).astype(np.int64)
    seqs = _sample_nes_piece_sequences(
        int(act_games.size), cfg.reps_per_piece, cfg.depth, cfg.crn_seed, move_step, g_ids
    )  # (n_act, M, D)

    # Flatten active rollout lanes: total_lanes = n_nt * M
    total_lanes = n_nt * m_tot
    lane_rows = np.repeat(env.rows[nt_cands], m_tot, axis=0)
    lane_lines = np.repeat(env.lines[nt_cands], m_tot)
    lane_level = np.repeat(env.level[nt_cands], m_tot)
    lane_alive = np.ones(total_lanes, dtype=bool)
    lane_acc_r = np.zeros(total_lanes, dtype=np.float64)
    lane_leaf_v = np.zeros(total_lanes, dtype=np.float64)

    # Map each lane l = c * M + m -> piece sequence seqs[nt_gslot[c], m, :]
    lane_seqs = seqs[nt_gslot].reshape(total_lanes, cfg.depth)

    inv_unit = 1.0 / float(score_unit)
    chunk_sz = max(1, int(cfg.max_lanes_chunk))
    # Pre-allocate reusable chunk scratch once per move to avoid per-chunk mmap/munmap churn
    max_chunk_lanes = min(chunk_sz, total_lanes)
    max_chunk_out = max_chunk_lanes * tp.MAX_PLACEMENTS
    scratch = {
        "offs": np.empty(max_chunk_lanes + 1, dtype=np.int32),
        "rows": np.empty((max_chunk_out, tp.BOARD_ROWS), dtype=np.uint16),
        "piece": np.empty(max_chunk_out, dtype=np.uint8),
        "lines": np.empty(max_chunk_out, dtype=np.int32),
        "level": np.empty(max_chunk_out, dtype=np.int32),
        "reward": np.empty(max_chunk_out, dtype=np.float32),
        "term": np.empty(max_chunk_out, dtype=np.uint8),
        "hit": np.empty(max_chunk_out, dtype=np.uint8),
    }

    for t in range(cfg.depth):
        active_idx = np.flatnonzero(lane_alive)
        if active_idx.size == 0:
            break
        is_last = (t == cfg.depth - 1)
        ply_stat = min(3, t + 1)

        for cs in range(0, int(active_idx.size), chunk_sz):
            sub_lanes = active_idx[cs : cs + chunk_sz]
            p_cur = lane_seqs[sub_lanes, t]
            offs, c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit = _expand_single_piece_np(
                lib,
                lane_rows[sub_lanes],
                lane_lines[sub_lanes],
                lane_level[sub_lanes],
                p_cur,
                max_lines=max_lines,
                start_level=start_level,
                fixed_level=fixed_level,
                base_lines=eff_base_lines,
                scratch=scratch,
            )
            q_c = ds.eval_candidates_q_dedup(
                lib, model, fe, c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit,
                max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
                use_bf16=use_bf16, value_mode=value_mode, dedup=cfg.dedup, stats=stats,
                ply_idx=ply_stat, seam_eval=seam_eval, rem_horizon=rem_horizon,
            )

            # Greedy selection per lane
            for li_local, lane_id in enumerate(sub_lanes):
                st_c = int(offs[li_local])
                en_c = int(offs[li_local + 1])
                if en_c <= st_c:
                    # Spawn top-out -> 0.0 continuation
                    lane_alive[lane_id] = False
                    lane_leaf_v[lane_id] = 0.0
                    continue
                best_rel = int(np.argmax(q_c[st_c:en_c]))
                best_ci = st_c + best_rel
                best_q = float(q_c[best_ci])

                if is_last:
                    # Step t = D-1: q_c[best_ci] already equals imm_teq + V_leaf (or 0/tiebreak)!
                    # Clamp negative dead-spawn tiebreak at 0.0 (matching tr_env_reduce_2ply exactness)
                    lane_leaf_v[lane_id] = max(0.0, best_q)
                    lane_alive[lane_id] = False
                else:
                    imm_teq = float(c_rew[best_ci]) * inv_unit
                    lane_acc_r[lane_id] += imm_teq
                    if c_term[best_ci] != 0:
                        lane_alive[lane_id] = False
                        if c_hit[best_ci] != 0 and seam_eval is not None:
                            lane_leaf_v[lane_id] = max(0.0, best_q - imm_teq)
                        else:
                            lane_leaf_v[lane_id] = 0.0
                    else:
                        lane_rows[lane_id] = c_rows[best_ci]
                        lane_lines[lane_id] = c_lines[best_ci]
                        lane_level[lane_id] = c_level[best_ci]

    # Exact NES-stratified reduction over (n_nt, 7, reps_per_piece)
    total_ret = (lane_acc_r + lane_leaf_v).reshape(n_nt, tp.NUM_PIECES, cfg.reps_per_piece)
    piece_means = total_ret.mean(axis=2)  # (n_nt, 7)
    prev_pieces = env.piece[nt_cands].astype(np.intp)
    probs = tp.NES_TRANSITION_PROB[prev_pieces].astype(np.float64)  # (n_nt, 7)
    exp_v = (piece_means * probs).sum(axis=1)
    q_crn = r1_teq[nt_cands].astype(np.float64) + exp_v
    q_out[nt_cands] = q_crn.astype(np.float32)
    return q_out
