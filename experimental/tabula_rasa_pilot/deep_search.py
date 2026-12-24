#!/usr/bin/env python3
"""General batched N-ply runtime expectimax search (Full 2-ply, Pruned 3-ply, Pruned 4-ply).

Built on C++ `tr_expand_boards_all7`, `tr_dedup_boards`, and `tr_env_reduce_2ply` with
bit-exact `(rows[20], lines, level)` deduplication before MPS inference.
"""

from __future__ import annotations

import ctypes
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

import train_pilot as tp


def bind_deep_search_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Binds N-ply board expansion and deduplication C++ functions onto an env library."""
    if getattr(lib, "_deep_search_bound", False):
        return lib
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.tr_expand_boards_all7.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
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
    lib.tr_expand_boards_all7.restype = ctypes.c_int

    lib.tr_dedup_boards.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
        c_i32_p,
        c_i32_p,
    ]
    lib.tr_dedup_boards.restype = ctypes.c_int
    lib._deep_search_bound = True  # type: ignore[attr-defined]
    return lib


@dataclass(frozen=True)
class DeepSearchConfig:
    """Configuration for batched runtime N-ply expectimax search.

    - depth: 1, 2, 3, or 4.
    - k1: ply-1 candidates kept after 1-ply NN (<= 0 means ALL legal ply-1 moves, i.e., full 2-ply).
    - k1_deep: for depth >= 3, contenders kept after exact 2-ply Q2 ranking (<= 0 means keep all k1).
    - k2: for depth >= 3, top ply-2 moves kept per (ply1_contender, p1) slot (<= 0 means all).
    - k3: for depth >= 4, top ply-3 moves kept per (ply2_kept, p2) slot (<= 0 means all).
    - selective_gap_2ply: if > 0 (for depth >= 3), only expand ply 3+ when Q2(best)-Q2(2nd) < thresh
      OR (selective_on_holes and holes > 0) OR max_h >= selective_min_h. If <= 0, 100% of moves expand.
    - dedup: exact bit-identical (rows, lines, level) dedup before MPS inference.
    """

    name: str
    depth: int = 2
    k1: int = 0
    k1_deep: int = 0
    k2: int = 1
    k3: int = 1
    selective_gap_2ply: float = 0.0
    selective_min_h: int = 99
    selective_on_holes: bool = False
    dedup: bool = True
    max_parents_chunk: int = 768

    def validate(self) -> None:
        if self.depth not in (1, 2, 3, 4):
            raise ValueError(f"depth must be 1..4, got {self.depth}")
        if not math.isfinite(self.selective_gap_2ply) or self.selective_gap_2ply < 0.0:
            raise ValueError(f"selective_gap_2ply must be finite and >= 0, got {self.selective_gap_2ply}")
        if self.depth <= 2 and self.selective_gap_2ply > 0.0:
            raise ValueError("selective_gap_2ply > 0 is only valid for depth >= 3")
        if self.depth >= 3 and self.k1_deep == 1:
            raise ValueError("k1_deep == 1 is degenerate (cannot compare contenders); use 0 or >= 2")
        if self.k1 == 1 and self.depth >= 2:
            raise ValueError("k1 == 1 is degenerate for depth >= 2; use 0 (all) or >= 2")
        if self.max_parents_chunk <= 0:
            raise ValueError("max_parents_chunk must be > 0")


class SearchStats:
    """Tracks raw vs deduplicated MPS board evaluations and deep-trigger rates."""

    def __init__(self) -> None:
        self.raw_boards_eval = 0
        self.uniq_boards_eval = 0
        self.moves_total = 0
        self.deep_moves_triggered = 0
        self.ply_raw = [0, 0, 0, 0]
        self.ply_uniq = [0, 0, 0, 0]

    def record(self, ply_idx: int, raw_n: int, uniq_n: int) -> None:
        self.raw_boards_eval += raw_n
        self.uniq_boards_eval += uniq_n
        if 0 <= ply_idx < 4:
            self.ply_raw[ply_idx] += raw_n
            self.ply_uniq[ply_idx] += uniq_n

    @property
    def dedup_ratio(self) -> float:
        return float(self.raw_boards_eval / max(1, self.uniq_boards_eval))


def _expand_boards_all7_np(
    lib: ctypes.CDLL,
    rows: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    *,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calls C++ tr_expand_boards_all7 on contiguous parent arrays."""
    num_p = int(lines.shape[0])
    slot_off = np.empty(num_p * tp.NUM_PIECES + 1, dtype=np.int32)
    if num_p == 0:
        slot_off[0] = 0
        return (
            slot_off,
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
    max_out = num_p * tp.NUM_PIECES * tp.MAX_PLACEMENTS
    if max_out > 0x7FFFFFFF:
        raise ValueError(f"tr_expand_boards_all7 max_out={max_out} exceeds int32 max (chunk parents smaller)")

    out_rows = np.empty((max_out, tp.BOARD_ROWS), dtype=np.uint16)
    out_piece = np.empty(max_out, dtype=np.uint8)
    out_lines = np.empty(max_out, dtype=np.int32)
    out_level = np.empty(max_out, dtype=np.int32)
    out_reward = np.empty(max_out, dtype=np.float32)
    out_term = np.empty(max_out, dtype=np.uint8)
    out_hit = np.empty(max_out, dtype=np.uint8)

    n_out = int(
        lib.tr_expand_boards_all7(
            num_p,
            rows_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            lines_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            level_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(max_lines),
            int(start_level),
            1 if fixed_level else 0,
            int(max_out),
            slot_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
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
        raise RuntimeError(f"tr_expand_boards_all7 failed (num_p={num_p}, max_out={max_out})")
    return (
        slot_off,
        out_rows[:n_out],
        out_piece[:n_out],
        out_lines[:n_out],
        out_level[:n_out],
        out_reward[:n_out],
        out_term[:n_out],
        out_hit[:n_out],
    )


def _reduce_expectimax_np(
    lib: ctypes.CDLL,
    par_piece: np.ndarray,
    par_r_teq: np.ndarray,
    slot_off: np.ndarray,
    q_children: np.ndarray,
) -> np.ndarray:
    """Exact NES expectimax reduction over (num_p * 7) child slots via C++ tr_env_reduce_2ply."""
    num_p = int(par_piece.shape[0])
    out_q = np.empty(num_p, dtype=np.float32)
    if num_p == 0:
        return out_q
    pp_c = np.ascontiguousarray(par_piece, dtype=np.uint8)
    r_c = np.ascontiguousarray(par_r_teq, dtype=np.float32)
    off_c = np.ascontiguousarray(slot_off, dtype=np.int32)
    qc_c = np.ascontiguousarray(q_children, dtype=np.float32)
    rc = int(
        lib.tr_env_reduce_2ply(
            num_p,
            pp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            r_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            off_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(qc_c.shape[0]),
            qc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    )
    if rc != 0:
        raise RuntimeError(f"tr_env_reduce_2ply failed (num_p={num_p}, n_child={qc_c.shape[0]})")
    return out_q


def eval_candidates_q_dedup(
    lib: ctypes.CDLL,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    rows: np.ndarray,
    piece: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    reward_raw: np.ndarray,
    terminal: np.ndarray,
    hit_cap: np.ndarray,
    *,
    max_lines: int,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    value_mode: str,
    dedup: bool,
    stats: SearchStats | None = None,
    ply_idx: int = 0,
) -> np.ndarray:
    """Computes Q = reward/score_unit + V_cont using bit-exact (rows, lines, level) dedup."""
    if value_mode not in tp.VALID_VALUE_MODES:
        raise ValueError(f"Unsupported value_mode={value_mode!r} (expected one of {tp.VALID_VALUE_MODES})")
    n = int(lines.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float32)

    v_cont = np.zeros(n, dtype=np.float32)
    dead_mask = (terminal == 1) & (hit_cap == 0)
    if np.any(dead_mask):
        v_cont[dead_mask] = tp.DEAD_SPAWN_TIEBREAK

    nt = np.flatnonzero(terminal == 0)
    raw_n = int(nt.size)
    if raw_n > 0:
        nt_rows = np.ascontiguousarray(rows[nt], dtype=np.uint16)
        nt_lines = np.ascontiguousarray(lines[nt], dtype=np.int32)
        nt_level = np.ascontiguousarray(level[nt], dtype=np.int32)
        nt_piece = piece[nt]
        v_max_f = np.float32(model.head.v_max)

        if dedup and raw_n > 1:
            uniq_idx = np.empty(raw_n, dtype=np.int32)
            inv_map = np.empty(raw_n, dtype=np.int32)
            n_u = int(
                lib.tr_dedup_boards(
                    raw_n,
                    nt_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    nt_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    nt_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    uniq_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    inv_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
            )
            if n_u <= 0:
                raise RuntimeError(f"tr_dedup_boards failed (raw_n={raw_n}, rc={n_u})")
            if n_u == raw_n:
                u_rows, u_lines, u_level = nt_rows, nt_lines, nt_level
            else:
                u_sel = uniq_idx[:n_u]
                u_rows, u_lines, u_level = nt_rows[u_sel], nt_lines[u_sel], nt_level[u_sel]
            all7_u = tp.infer_all7_values(
                model, fe, u_rows, u_lines, u_level, max_lines, device, max_batch, use_bf16,
            )
            all7_u = np.clip(all7_u, np.float32(0.0), v_max_f)
            if value_mode == "next_piece":
                v_exp_u = np.einsum("uq,pq->up", all7_u, tp.NES_TRANSITION_PROB)
                v_cont[nt] = v_exp_u[inv_map, nt_piece]
            else:
                v_cont[nt] = all7_u[inv_map, nt_piece]
            uniq_n = n_u
        else:
            raw_v = tp.infer_values(
                model, fe, nt_rows, nt_piece, nt_lines, nt_level,
                max_lines, device, max_batch, use_bf16, value_mode=value_mode,
            )
            v_cont[nt] = np.clip(raw_v, np.float32(0.0), v_max_f)
            uniq_n = raw_n

        if stats is not None:
            stats.record(ply_idx, raw_n, uniq_n)

    return reward_raw * np.float32(1.0 / score_unit) + v_cont


def _prune_slots_top_k(
    slot_off: np.ndarray,
    q_vals: np.ndarray,
    k_keep: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Keeps up to k_keep highest-Q children in each slot (k_keep <= 0 keeps all)."""
    n_slots = int(slot_off.shape[0]) - 1
    if k_keep <= 0:
        return slot_off, np.arange(int(q_vals.shape[0]), dtype=np.int32)

    kept_off = np.empty(n_slots + 1, dtype=np.int32)
    kept_chunks: list[np.ndarray] = []
    cur = 0
    for s in range(n_slots):
        kept_off[s] = cur
        st = int(slot_off[s])
        en = int(slot_off[s + 1])
        cnt = en - st
        if cnt <= 0:
            continue
        if cnt <= k_keep:
            kept_chunks.append(np.arange(st, en, dtype=np.int32))
            cur += cnt
        elif k_keep == 1:
            best_rel = int(np.argmax(q_vals[st:en]))
            kept_chunks.append(np.array([st + best_rel], dtype=np.int32))
            cur += 1
        else:
            q_sl = q_vals[st:en]
            rel_idx = np.argpartition(q_sl, -k_keep)[-k_keep:]
            kept_chunks.append((st + rel_idx).astype(np.int32))
            cur += k_keep
    kept_off[n_slots] = cur
    kept_orig_idx = np.concatenate(kept_chunks, axis=0) if kept_chunks else np.empty(0, dtype=np.int32)
    return kept_off, kept_orig_idx


def eval_subtree_expectimax(
    lib: ctypes.CDLL,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    par_rows: np.ndarray,
    par_piece: np.ndarray,
    par_lines: np.ndarray,
    par_level: np.ndarray,
    par_r_teq: np.ndarray,
    beam_widths: tuple[int, ...],
    *,
    ply_idx: int,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    value_mode: str,
    dedup: bool,
    max_parents_chunk: int,
    stats: SearchStats | None = None,
) -> np.ndarray:
    """Recursively evaluates exact NES expectimax over `len(beam_widths)` deeper plies.

    `beam_widths` has length >= 1:
      - `(0,)` -> expand 1 more ply (all 7 pieces, all legal moves), eval leaves with NN, reduce.
      - `(k_here, *rest)` -> expand 1 ply, score with 1-ply NN to prune each (parent, piece) slot
        to top `k_here` children, recurse on non-terminal kept children with `rest`, then reduce.
    """
    num_p = int(par_lines.shape[0])
    if num_p == 0:
        return np.empty(0, dtype=np.float32)

    out_q = np.empty(num_p, dtype=np.float32)
    is_leaf_ply = len(beam_widths) == 1
    k_here = beam_widths[0]
    chunk_sz = max(1, int(max_parents_chunk))

    for cs in range(0, num_p, chunk_sz):
        ce = min(num_p, cs + chunk_sz)
        slot_off, c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit = _expand_boards_all7_np(
            lib,
            par_rows[cs:ce],
            par_lines[cs:ce],
            par_level[cs:ce],
            max_lines=max_lines,
            start_level=start_level,
            fixed_level=fixed_level,
        )
        if (not is_leaf_ply) and k_here <= 0:
            # No pruning at this ply: skip wasted 1-ply NN pass since every non-terminal child
            # will immediately be overwritten by its exact deeper expectimax value.
            q_child = c_rew * np.float32(1.0 / score_unit)
            dead_c = (c_term == 1) & (c_hit == 0)
            if np.any(dead_c):
                q_child[dead_c] += np.float32(tp.DEAD_SPAWN_TIEBREAK)
        else:
            q_child = eval_candidates_q_dedup(
                lib, model, fe, c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit,
                max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
                use_bf16=use_bf16, value_mode=value_mode, dedup=dedup, stats=stats, ply_idx=ply_idx,
            )

        if is_leaf_ply:
            out_q[cs:ce] = _reduce_expectimax_np(
                lib, par_piece[cs:ce], par_r_teq[cs:ce], slot_off, q_child
            )
            continue

        kept_off, kept_idx = _prune_slots_top_k(slot_off, q_child, k_here)
        q_kept = q_child[kept_idx].copy()
        if kept_idx.size > 0:
            k_term = c_term[kept_idx]
            nt_local = np.flatnonzero(k_term == 0)
            if nt_local.size > 0:
                nt_orig = kept_idx[nt_local]
                # Copy compact parent arrays and drop over-allocated chunk buffers before recursion
                next_rows = c_rows[nt_orig].copy()
                next_piece = c_piece[nt_orig].copy()
                next_lines = c_lines[nt_orig].copy()
                next_level = c_level[nt_orig].copy()
                next_r_teq = (c_rew[nt_orig] * np.float32(1.0 / score_unit)).copy()
                del c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit, slot_off, q_child
                q_backed = eval_subtree_expectimax(
                    lib,
                    model,
                    fe,
                    next_rows,
                    next_piece,
                    next_lines,
                    next_level,
                    next_r_teq,
                    beam_widths[1:],
                    ply_idx=ply_idx + 1,
                    max_lines=max_lines,
                    start_level=start_level,
                    fixed_level=fixed_level,
                    score_unit=score_unit,
                    device=device,
                    max_batch=max_batch,
                    use_bf16=use_bf16,
                    value_mode=value_mode,
                    dedup=dedup,
                    max_parents_chunk=max_parents_chunk,
                    stats=stats,
                )
                q_kept[nt_local] = q_backed

        out_q[cs:ce] = _reduce_expectimax_np(
            lib, par_piece[cs:ce], par_r_teq[cs:ce], kept_off, q_kept
        )

    return out_q


def compute_deep_search_q_values(
    lib: ctypes.CDLL,
    env: tp.CppBatchEnv,
    total: int,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    cfg: DeepSearchConfig,
    *,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    value_mode: str,
    stats: SearchStats | None = None,
) -> np.ndarray:
    """Computes candidate Q-values for active games in `env` under `DeepSearchConfig`.

    Guarantees that whenever a game runs deeper search (depth 2, 3, or 4) on a pruned subset of
    ply-1 contenders, un-expanded ply-1 moves are masked to -1e9F so deeper Q-values are never
    compared against shallower Q-values.
    """
    bind_deep_search_lib(lib)
    cfg.validate()
    if value_mode not in tp.VALID_VALUE_MODES:
        raise ValueError(f"Unsupported value_mode={value_mode!r} (expected one of {tp.VALID_VALUE_MODES})")
    if total == 0:
        return np.empty(0, dtype=np.float32)

    counts = env.offsets[1:] - env.offsets[:-1]
    act_games = np.flatnonzero(counts >= 2)
    if stats is not None:
        stats.moves_total += int(act_games.size)

    # Full 2-ply (depth==2, k1<=0): expand ALL non-terminal ply-1 moves without needing ply-1 NN!
    if cfg.depth == 2 and cfg.k1 <= 0:
        q_out = np.full(total, -1e9, dtype=np.float32)
        term1 = env.terminal[:total]
        hit1 = env.hit_line_cap[:total]
        r1_teq = env.reward[:total] * np.float32(1.0 / score_unit)

        # Single-move games have only one legal placement; assign finite r1_teq for greedy selection.
        for g in np.flatnonzero(counts == 1):
            st = int(env.offsets[g])
            q_out[st] = r1_teq[st]

        if act_games.size == 0:
            return q_out
        if stats is not None:
            stats.deep_moves_triggered += int(act_games.size)

        # Gather all ply-1 candidates belonging to multi-move games
        cand_idx_list = [np.arange(int(env.offsets[g]), int(env.offsets[g + 1]), dtype=np.int32) for g in act_games]
        all_c = np.concatenate(cand_idx_list, axis=0)
        # Terminal ply-1 moves keep exact terminal Q (hitCap -> r1, deadSpawn -> r1 + tiebreak)
        t_mask = term1[all_c] == 1
        if np.any(t_mask):
            tc = all_c[t_mask]
            q_out[tc] = r1_teq[tc] + np.where(hit1[tc] == 0, np.float32(tp.DEAD_SPAWN_TIEBREAK), np.float32(0.0))

        nt_c = all_c[~t_mask]
        if nt_c.size > 0:
            q2_nt = eval_subtree_expectimax(
                lib, model, fe,
                env.rows[nt_c], env.piece[nt_c], env.lines[nt_c], env.level[nt_c], r1_teq[nt_c],
                beam_widths=(0,),
                ply_idx=1,
                max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
                score_unit=score_unit, device=device, max_batch=max_batch, use_bf16=use_bf16,
                value_mode=value_mode, dedup=cfg.dedup, max_parents_chunk=cfg.max_parents_chunk,
                stats=stats,
            )
            q_out[nt_c] = q2_nt
        return q_out

    # Step 1: 1-ply NN evaluation over all ply-1 candidates
    q1 = eval_candidates_q_dedup(
        lib, model, fe,
        env.rows[:total], env.piece[:total], env.lines[:total], env.level[:total],
        env.reward[:total], env.terminal[:total], env.hit_line_cap[:total],
        max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
        use_bf16=use_bf16, value_mode=value_mode, dedup=cfg.dedup, stats=stats, ply_idx=0,
    )
    if cfg.depth == 1 or act_games.size == 0:
        return q1

    term1 = env.terminal[:total]
    r1_teq = env.reward[:total] * np.float32(1.0 / score_unit)

    # Step 2: Pick top-k1 ply-1 candidates per active multi-move game (k1 <= 0 -> all)
    game_cands_k1: list[np.ndarray] = []
    nt_global_list: list[int] = []
    for g in act_games:
        st = int(env.offsets[g])
        en = int(env.offsets[g + 1])
        cnt = en - st
        if cfg.k1 <= 0 or cnt <= cfg.k1:
            cands = np.arange(st, en, dtype=np.int32)
        else:
            rel = np.argpartition(q1[st:en], -cfg.k1)[-cfg.k1:]
            cands = (st + rel).astype(np.int32)
        game_cands_k1.append(cands)
        for c_idx in cands:
            if term1[c_idx] == 0:
                nt_global_list.append(int(c_idx))

    # Expand ply-2 ONCE for all non-terminal k1 candidates (reused by ply-3/4 if depth >= 3!)
    nt_arr = np.asarray(nt_global_list, dtype=np.int32)
    n_nt1 = int(nt_arr.size)

    if cfg.depth == 2:
        if stats is not None:
            stats.deep_moves_triggered += int(act_games.size)
        q_out = q1.copy()
        for g in act_games:
            q_out[int(env.offsets[g]) : int(env.offsets[g + 1])] = np.float32(-1e9)
        for cands in game_cands_k1:
            q_out[cands] = q1[cands]  # preserves terminal ply-1 values
        if n_nt1 > 0:
            q2_nt = eval_subtree_expectimax(
                lib, model, fe,
                env.rows[nt_arr], env.piece[nt_arr], env.lines[nt_arr], env.level[nt_arr], r1_teq[nt_arr],
                beam_widths=(0,),
                ply_idx=1,
                max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
                score_unit=score_unit, device=device, max_batch=max_batch, use_bf16=use_bf16,
                value_mode=value_mode, dedup=cfg.dedup, max_parents_chunk=cfg.max_parents_chunk,
                stats=stats,
            )
            q_out[nt_arr] = q2_nt
        return q_out

    # Depth 3 or 4: Chunk ply-2 expansion & eval by max_parents_chunk and immediately compact to
    # top-k2 kept ply-2 children per (parent, p1) slot (releases 9x over-allocated expand buffers
    # per chunk while avoiding any duplicate ply-2 work for ply 3/4).
    q2_nt = np.empty(n_nt1, dtype=np.float32)
    pruned_slot_counts = np.empty(n_nt1 * tp.NUM_PIECES, dtype=np.int32)
    pr_rows_chunks: list[np.ndarray] = []
    pr_piece_chunks: list[np.ndarray] = []
    pr_lines_chunks: list[np.ndarray] = []
    pr_level_chunks: list[np.ndarray] = []
    pr_rew_chunks: list[np.ndarray] = []
    pr_term_chunks: list[np.ndarray] = []
    pr_q2_chunks: list[np.ndarray] = []

    chunk_sz = max(1, int(cfg.max_parents_chunk))
    for cs in range(0, n_nt1, chunk_sz):
        ce = min(n_nt1, cs + chunk_sz)
        sub_nt = nt_arr[cs:ce]
        slot_c, r2_c, p2_c, l2_c, lv2_c, rw2_c, t2_c, hc2_c = _expand_boards_all7_np(
            lib,
            env.rows[sub_nt],
            env.lines[sub_nt],
            env.level[sub_nt],
            max_lines=max_lines,
            start_level=start_level,
            fixed_level=fixed_level,
        )
        q2_leaf_c = eval_candidates_q_dedup(
            lib, model, fe, r2_c, p2_c, l2_c, lv2_c, rw2_c, t2_c, hc2_c,
            max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
            use_bf16=use_bf16, value_mode=value_mode, dedup=cfg.dedup, stats=stats, ply_idx=1,
        )
        q2_nt[cs:ce] = _reduce_expectimax_np(lib, env.piece[sub_nt], r1_teq[sub_nt], slot_c, q2_leaf_c)
        k_off_c, k_idx_c = _prune_slots_top_k(slot_c, q2_leaf_c, cfg.k2)
        pruned_slot_counts[cs * tp.NUM_PIECES : ce * tp.NUM_PIECES] = k_off_c[1:] - k_off_c[:-1]
        if k_idx_c.size > 0:
            pr_rows_chunks.append(r2_c[k_idx_c].copy())
            pr_piece_chunks.append(p2_c[k_idx_c].copy())
            pr_lines_chunks.append(l2_c[k_idx_c].copy())
            pr_level_chunks.append(lv2_c[k_idx_c].copy())
            pr_rew_chunks.append(rw2_c[k_idx_c].copy())
            pr_term_chunks.append(t2_c[k_idx_c].copy())
            pr_q2_chunks.append(q2_leaf_c[k_idx_c].copy())

    pruned_slot_off = np.empty(n_nt1 * tp.NUM_PIECES + 1, dtype=np.int32)
    pruned_slot_off[0] = 0
    if n_nt1 > 0:
        np.cumsum(pruned_slot_counts, out=pruned_slot_off[1:])
    if pr_rows_chunks:
        pr_rows = np.concatenate(pr_rows_chunks, axis=0)
        pr_piece = np.concatenate(pr_piece_chunks, axis=0)
        pr_lines = np.concatenate(pr_lines_chunks, axis=0)
        pr_level = np.concatenate(pr_level_chunks, axis=0)
        pr_rew = np.concatenate(pr_rew_chunks, axis=0)
        pr_term = np.concatenate(pr_term_chunks, axis=0)
        pr_q2 = np.concatenate(pr_q2_chunks, axis=0)
    else:
        pr_rows = np.empty((0, tp.BOARD_ROWS), dtype=np.uint16)
        pr_piece = np.empty(0, dtype=np.uint8)
        pr_lines = np.empty(0, dtype=np.int32)
        pr_level = np.empty(0, dtype=np.int32)
        pr_rew = np.empty(0, dtype=np.float32)
        pr_term = np.empty(0, dtype=np.uint8)
        pr_q2 = np.empty(0, dtype=np.float32)
    del pr_rows_chunks, pr_piece_chunks, pr_lines_chunks, pr_level_chunks, pr_rew_chunks, pr_term_chunks, pr_q2_chunks

    # Assemble 2-ply Q values for all k1 moves (baseline fallback when selective 3/4-ply doesn't fire)
    q_out = q1.copy()
    for g in act_games:
        q_out[int(env.offsets[g]) : int(env.offsets[g + 1])] = np.float32(-1e9)
    for cands in game_cands_k1:
        q_out[cands] = q1[cands]
    if n_nt1 > 0:
        q_out[nt_arr] = q2_nt

    # Map global ply-1 candidate index -> index in nt_arr (for O(1) lookup into pruned ply-2 slots)
    nt_lookup: dict[int, int] = {int(c_idx): pos for pos, c_idx in enumerate(nt_arr)}

    # Decide which games trigger ply 3/4 and narrow contenders to top k1_deep by exact Q2
    mh_board = nh_board = None
    if cfg.selective_gap_2ply > 0.0:
        mh_board, nh_board = env.get_board_stats()

    deep_games_contenders: list[tuple[int, np.ndarray]] = []
    deep_nt_pos: list[int] = []
    deep_nt_global: list[int] = []

    for gi, g in enumerate(act_games):
        cands = game_cands_k1[gi]
        q2_c = q_out[cands]
        if cfg.selective_gap_2ply > 0.0:
            assert mh_board is not None and nh_board is not None
            trig = (int(mh_board[g]) >= cfg.selective_min_h) or (
                cfg.selective_on_holes and int(nh_board[g]) > 0
            )
            if not trig:
                top2 = np.partition(q2_c, -2)[-2:]
                if float(top2[1] - top2[0]) < cfg.selective_gap_2ply:
                    trig = True
            if not trig:
                continue

        # Select top k1_deep contenders by exact 2-ply Q2
        if cfg.k1_deep > 0 and cands.size > cfg.k1_deep:
            rel_d = np.argpartition(q2_c, -cfg.k1_deep)[-cfg.k1_deep:]
            contenders = cands[rel_d]
        else:
            contenders = cands

        deep_games_contenders.append((int(g), contenders))
        for c_idx in contenders:
            pos = nt_lookup.get(int(c_idx))
            if pos is not None:
                deep_nt_pos.append(pos)
                deep_nt_global.append(int(c_idx))

    if stats is not None:
        stats.deep_moves_triggered += len(deep_games_contenders)

    if not deep_games_contenders:
        return q_out

    # Mask non-contender moves in deep-triggered games so deeper Q never competes against raw Q2!
    for g, contenders in deep_games_contenders:
        st, en = int(env.offsets[g]), int(env.offsets[g + 1])
        saved_q = q_out[contenders].copy()
        q_out[st:en] = np.float32(-1e9)
        q_out[contenders] = saved_q

    if not deep_nt_pos:
        return q_out

    # Gather already-pruned ply-2 slots of ONLY the deep_nt_pos contenders
    n_deep_p = len(deep_nt_pos)
    sub_slot_off = np.empty(n_deep_p * tp.NUM_PIECES + 1, dtype=np.int32)
    kept_p2_chunks: list[np.ndarray] = []
    cur_k2 = 0
    for dp_i, orig_nt_i in enumerate(deep_nt_pos):
        for p_q in range(tp.NUM_PIECES):
            s_global = orig_nt_i * tp.NUM_PIECES + p_q
            sub_slot_off[dp_i * tp.NUM_PIECES + p_q] = cur_k2
            st2 = int(pruned_slot_off[s_global])
            en2 = int(pruned_slot_off[s_global + 1])
            cnt2 = en2 - st2
            if cnt2 > 0:
                kept_p2_chunks.append(np.arange(st2, en2, dtype=np.int32))
                cur_k2 += cnt2
    sub_slot_off[n_deep_p * tp.NUM_PIECES] = cur_k2

    kept_p2_idx = (
        np.concatenate(kept_p2_chunks, axis=0) if kept_p2_chunks else np.empty(0, dtype=np.int32)
    )
    q_kept_p2 = pr_q2[kept_p2_idx].copy()

    if kept_p2_idx.size > 0:
        nt_p2_local = np.flatnonzero(pr_term[kept_p2_idx] == 0)
        if nt_p2_local.size > 0:
            nt_p2_orig = kept_p2_idx[nt_p2_local]
            p2_rows = pr_rows[nt_p2_orig].copy()
            p2_piece = pr_piece[nt_p2_orig].copy()
            p2_lines = pr_lines[nt_p2_orig].copy()
            p2_level = pr_level[nt_p2_orig].copy()
            p2_r_teq = (pr_rew[nt_p2_orig] * np.float32(1.0 / score_unit)).copy()
            # Release pruned ply-2 arrays before ply 3/4 recursion
            del pr_rows, pr_piece, pr_lines, pr_level, pr_rew, pr_term, pr_q2
            beam_tail = (0,) if cfg.depth == 3 else (cfg.k3, 0)
            q_p2_backed = eval_subtree_expectimax(
                lib, model, fe,
                p2_rows, p2_piece, p2_lines, p2_level, p2_r_teq,
                beam_widths=beam_tail,
                ply_idx=2,
                max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
                score_unit=score_unit, device=device, max_batch=max_batch, use_bf16=use_bf16,
                value_mode=value_mode, dedup=cfg.dedup, max_parents_chunk=cfg.max_parents_chunk,
                stats=stats,
            )
            q_kept_p2[nt_p2_local] = q_p2_backed

    deep_nt_global_arr = np.asarray(deep_nt_global, dtype=np.int32)
    q_deep_final = _reduce_expectimax_np(
        lib, env.piece[deep_nt_global_arr], r1_teq[deep_nt_global_arr], sub_slot_off, q_kept_p2
    )
    q_out[deep_nt_global_arr] = q_deep_final
    return q_out


def run_deep_eval(
    lib: ctypes.CDLL,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    cfg: DeepSearchConfig,
    *,
    num_games: int,
    seed: int,
    max_lines: int = 100,
    eval_max_pieces: int = 800,
    start_level: int = 19,
    fixed_level: bool = True,
    value_mode: str = "next_piece",
    device: torch.device,
    max_batch: int = 6144,
    use_bf16: bool = False,
    return_per_game_scores: bool = True,
    progress_interval_sec: float = 60.0,
) -> dict[str, Any]:
    """Runs exact paired greedy evaluation under `DeepSearchConfig`."""
    bind_deep_search_lib(lib)
    score_unit = tp.score_unit_for_level(start_level)
    zero_t = np.zeros(num_games, dtype=np.float32)
    stats = SearchStats()
    completed: list[tp.EpisodeSummary] = []

    model.eval()
    t0 = time.time()
    last_hb_t = t0
    step_idx = 0
    with tp.CppBatchEnv(
        lib, num_games, max_lines, eval_max_pieces, seed_frac=0.0, seed=seed,
        start_level=start_level, fixed_level=fixed_level,
    ) as env:
        while len(completed) < num_games:
            total = env.expand()
            if total == 0:
                break
            q_vals = compute_deep_search_q_values(
                lib, env, total, model, fe, cfg,
                max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
                score_unit=score_unit, device=device, max_batch=max_batch, use_bf16=use_bf16,
                value_mode=value_mode, stats=stats,
            )
            chosen, _ = env.select_boltzmann(q_vals, zero_t, 0.03, 0.40, top_k=5)
            n_done = env.step(chosen, auto_reset=False)
            for i in range(n_done):
                cs = tp.EpisodeSummary()
                ctypes.memmove(ctypes.byref(cs), ctypes.byref(env.summaries[i]), ctypes.sizeof(tp.EpisodeSummary))
                completed.append(cs)
            step_idx += 1
            if progress_interval_sec > 0.0:
                now = time.time()
                if (now - last_hb_t) >= progress_interval_sec:
                    elap = now - t0
                    trig_pct = 100.0 * stats.deep_moves_triggered / max(1, stats.moves_total)
                    bps = stats.uniq_boards_eval / max(elap, 1e-6)
                    print(
                        f"[deep_eval {cfg.name} t={elap/60:5.1f}m] step={step_idx} "
                        f"done={len(completed)}/{num_games} moves={stats.moves_total:,} "
                        f"trig={trig_pct:.1f}% rate={bps:,.0f} uniq b/s dedup={stats.dedup_ratio:.2f}x",
                        flush=True,
                    )
                    last_hb_t = now

    elapsed = time.time() - t0
    completed.sort(key=lambda s: int(s.gameIdx))
    if len(completed) != num_games or [int(s.gameIdx) for s in completed] != list(range(num_games)):
        raise RuntimeError(f"Expected {num_games} aligned games, got {len(completed)}")

    scores = np.array([s.score for s in completed], dtype=np.float64)
    lines = np.array([s.lines for s in completed], dtype=np.float64)
    pieces = np.array([s.pieces for s in completed], dtype=np.float64)
    surv = float(100.0 * np.mean([1.0 if s.hitLineCap else 0.0 for s in completed]))
    tot_s = sum(int(s.singles) for s in completed)
    tot_d = sum(int(s.doubles) for s in completed)
    tot_t = sum(int(s.triples) for s in completed)
    tot_tet = sum(int(s.tetrises) for s in completed)
    tot_lc = max(1, tot_s + 2 * tot_d + 3 * tot_t + 4 * tot_tet)
    tot_moves = max(1, int(pieces.sum()))

    res: dict[str, Any] = {
        "name": cfg.name,
        "games": num_games,
        "mean_score": float(scores.mean()),
        "se_score": float(scores.std(ddof=1) / math.sqrt(len(scores))) if len(scores) > 1 else 0.0,
        "median_score": float(np.median(scores)),
        "p90_score": float(np.percentile(scores, 90)),
        "max_score": float(scores.max()),
        "surv_pct": surv,
        "trt_pct": float(400.0 * tot_tet / tot_lc),
        "mean_lines": float(lines.mean()),
        "mean_pieces": float(pieces.mean()),
        "eval_sec": round(elapsed, 2),
        "ms_per_move": round(1000.0 * elapsed / tot_moves, 2),
        "raw_boards_per_move": round(stats.raw_boards_eval / tot_moves, 1),
        "uniq_boards_per_move": round(stats.uniq_boards_eval / tot_moves, 1),
        "dedup_ratio": round(stats.dedup_ratio, 3),
        "uniq_boards_per_sec": round(stats.uniq_boards_eval / max(elapsed, 1e-6), 0),
        "deep_trigger_pct": round(100.0 * stats.deep_moves_triggered / max(1, stats.moves_total), 1),
        "ply_raw": list(stats.ply_raw),
        "ply_uniq": list(stats.ply_uniq),
    }
    if return_per_game_scores:
        res["per_game_scores"] = scores
    return res
