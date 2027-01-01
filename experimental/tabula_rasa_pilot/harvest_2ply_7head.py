#!/usr/bin/env python3
"""Exact 7-Head 2-Ply Bellman + Realized MC + Top-K Sibling Harvester for NN-Only RL.

During batched `2ply_k5` gameplay, every top-k1 candidate afterstate `b'` is expanded across
all 7 possible next pieces `q in 0..6`. The per-piece ply-2 maximum:
    V_2ply(b', q) = max_{a2 in A(b', q)} [ r(b', q, a2) + V_exp_teacher(b'', q) ]
is the exact 1-step Bellman target for all 7 heads of a `next_piece` value network, computed
at zero extra MPS cost beyond normal `2ply_k5` play.

Harvests both:
  - Clean greedy games (`is_clean=1`): authentic 2-ply gameplay with unbiased realized MC returns
    `G_t = (final_score - score_after_move_t) / score_unit` attached to the chosen afterstate
    and the actual next piece `p_{t+1}` that spawned (including final lethal top-out transitions).
  - Danger-zone / exploratory games (`is_clean=0`): elevated Boltzmann temperature plus random
    short suboptimal-move bursts to populate messy H=8..18 stacks, holes, trenches, and genuine
    spawn-deaths (`v7[q] = 0.0`) — all still labeled by exact off-policy 7-head `2ply_k5`!

Saves one compact, game-indexed atomic `.npz` archive (~70 MB per 600 games) reused across
all downstream distillation strategies (V1, V1_mc, V2_diff, rc_l) with zero game leakage.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_tracker as bt  # noqa: E402
import deep_search as ds  # noqa: E402
import delta_das as dd  # noqa: E402
import train_pilot as tp  # noqa: E402


def _reduce_per_piece_max_np(
    slot_off: np.ndarray,
    q_child: np.ndarray,
    num_parents: int,
    v_max: float,
) -> np.ndarray:
    """Computes exact V_2ply(parent, q) = max_{c in slot(parent, q)} q_child[c] for all 7 pieces.

    Empty slots (instant spawn death for piece q) or dead-spawn tiebreaks (<= 0) yield exact 0.0.
    Fully vectorized via `np.maximum.reduceat` (slots are contiguous with empty slots having st==en).
    """
    v7 = np.zeros((num_parents, tp.NUM_PIECES), dtype=np.float32)
    n_slots = num_parents * tp.NUM_PIECES
    if n_slots == 0 or q_child.size == 0:
        return v7
    starts = slot_off[:n_slots]
    ends = slot_off[1 : n_slots + 1]
    non_empty = np.flatnonzero(ends > starts)
    if non_empty.size == 0:
        return v7
    last_end = int(ends[non_empty[-1]])
    seg_max = np.maximum.reduceat(q_child[:last_end], starts[non_empty])
    v7.reshape(-1)[non_empty] = np.clip(seg_max, 0.0, float(v_max)).astype(np.float32, copy=False)
    return v7


def compute_2ply_k5_with_7head(
    lib: ctypes.CDLL,
    env: tp.CppBatchEnv,
    total: int,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    *,
    k1: int,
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
    stats: ds.SearchStats,
    base_lines: int | None = None,
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    rem_horizon: int | None = None,
    seam_payout_out: np.ndarray | None = None,
    input_speed: str = "10hz",
    stationary: bool = False,
    in_burst: np.ndarray | None = None,
    burst_style: np.ndarray | None = None,
    include_burst_cand: bool = False,
    extra_rand_prob: float = 0.0,
    rng: np.random.Generator | None = None,
    burst_local_out: np.ndarray | None = None,
    burst_tracker: bt.OrganicBurstTracker | None = None,
    step_num: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]]:
    """Evaluates top-k1 (+ optional (k1+1)-th exploratory candidate) 2-ply expectimax.

    Each item in `per_game_records` is `(game_idx, cand_global_indices, v7_targets, seam_payouts)`
    for all active games with >= 1 legal move:
      - `cand_global_indices`: (K_g,) int32 global indices of the kept candidates (sorted descending
        by q2_val). When `cnt > k1`, at most one extra (k1+1)-th candidate is appended:
        (1) if `include_burst_cand` and the pre-picked burst move is outside top-k1, that burst move;
        (2) else with probability `extra_rand_prob`, one uniformly random remaining move.
      - Callers passing `in_burst` should pass `burst_local_out` and forward it as
        `prepicked_burst_local` to `_select_danger_moves` so played and supervised burst moves match.
      - `v7_targets`: (K_g, 7) float32 exact 2-ply Bellman next-piece values in [0, v_max].
      - `seam_payouts`: (K_g,) float32 seam payout in caller Teq for cap-crossing candidates.
    """
    ds.bind_deep_search_lib(lib)
    if not math.isfinite(extra_rand_prob) or not (0.0 <= extra_rand_prob <= 1.0):
        raise ValueError(f"extra_rand_prob must be finite in [0, 1], got {extra_rand_prob}")
    if extra_rand_prob > 0.0 and rng is None:
        raise ValueError("rng is required when extra_rand_prob > 0")
    eff_base_lines = int(env.base_lines) if base_lines is None else int(base_lines)
    if eff_base_lines != int(env.base_lines):
        raise ValueError(
            f"compute_2ply_k5_with_7head base_lines={eff_base_lines} != env.base_lines={env.base_lines}"
        )
    if value_mode != "next_piece":
        raise ValueError(f"7-head harvest requires value_mode='next_piece', got {value_mode!r}")
    if total == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), []

    use_das = tp.is_das_input_speed(input_speed)
    v_max = float(model.head.v_max)
    seam_payout_all = seam_payout_out if seam_payout_out is not None else np.zeros(total, dtype=np.float32)
    q1 = ds.eval_candidates_q_dedup(
        lib, model, fe,
        env.rows[:total], env.piece[:total], env.lines[:total], env.level[:total],
        env.reward[:total], env.terminal[:total], env.hit_line_cap[:total],
        max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
        use_bf16=use_bf16, value_mode=value_mode, dedup=dedup, stats=stats, ply_idx=0,
        seam_eval=seam_eval, rem_horizon=rem_horizon, seam_payout_out=seam_payout_all,
        das=(env.das[:total] if use_das else None),
        stationary=bool(stationary),
    )

    counts = env.offsets[1:] - env.offsets[:-1]
    act_games = np.flatnonzero(counts >= 1)
    multi_games = np.flatnonzero(counts >= 2)
    stats.moves_total += int(multi_games.size)
    stats.deep_moves_triggered += int(multi_games.size)

    term1 = env.terminal[:total]
    hit1 = env.hit_line_cap[:total]
    r1_teq = env.reward[:total] * np.float32(1.0 / score_unit)

    burst_local: np.ndarray | None = None
    if burst_tracker is not None and (in_burst is not None or burst_style is not None):
        raise ValueError("burst_tracker is mutually exclusive with in_burst/burst_style")
    if burst_tracker is not None:
        if step_num is None:
            raise ValueError("step_num is required when burst_tracker is provided")
        burst_local = burst_tracker.pick_moves(env, step_num, min_candidates=2)
        if burst_local_out is not None:
            burst_local_out[:] = burst_local
    elif in_burst is not None and bool(np.any(in_burst)):
        if rng is None:
            raise ValueError("rng is required when in_burst has active games")
        burst_local = _pick_burst_moves_local(env, q1, in_burst, burst_style, rng)
        if burst_local_out is not None:
            burst_local_out[:] = burst_local
    elif burst_local_out is not None:
        burst_local_out.fill(-1)

    game_cands: list[tuple[int, np.ndarray]] = []
    nt_global_list: list[int] = []
    nt_pos_map: dict[int, int] = {}

    for g in act_games:
        gi = int(g)
        st = int(env.offsets[gi])
        en = int(env.offsets[gi + 1])
        cnt = en - st
        if k1 <= 0 or cnt <= k1:
            cands = np.arange(st, en, dtype=np.int32)
        else:
            rel = np.argpartition(q1[st:en], -k1)[-k1:].astype(np.int32)
            best_rel = int(np.argmax(q1[st:en]))
            if best_rel not in rel:
                worst_pos = int(np.argmin(q1[st + rel]))
                rel[worst_pos] = best_rel
            extra_rel = -1
            if (
                include_burst_cand
                and burst_local is not None
                and int(burst_local[gi]) >= 0
                and int(burst_local[gi]) not in rel
            ):
                extra_rel = int(burst_local[gi])
            elif extra_rand_prob > 0.0 and float(rng.random()) < extra_rand_prob:
                assert rng is not None
                rem_mask = np.ones(cnt, dtype=bool)
                rem_mask[rel] = False
                rem_pool = np.flatnonzero(rem_mask)
                if rem_pool.size > 0:
                    extra_rel = int(rem_pool[int(rng.integers(0, rem_pool.size))])
            if extra_rel >= 0:
                rel = np.append(rel, np.int32(extra_rel))
            cands = (st + rel).astype(np.int32)
        game_cands.append((gi, cands))
        for c_idx in cands:
            ci = int(c_idx)
            if term1[ci] == 0 and ci not in nt_pos_map:
                nt_pos_map[ci] = len(nt_global_list)
                nt_global_list.append(ci)

    nt_arr = np.asarray(nt_global_list, dtype=np.int32)
    n_nt = int(nt_arr.size)
    v7_nt = np.zeros((n_nt, tp.NUM_PIECES), dtype=np.float32)
    q2_nt = np.zeros(n_nt, dtype=np.float32)

    if n_nt > 0:
        par_rows = env.rows[nt_arr]
        par_piece = env.piece[nt_arr]
        par_lines = env.lines[nt_arr]
        par_level = env.level[nt_arr]
        par_das = env.das[nt_arr] if use_das else None
        par_r_teq = r1_teq[nt_arr]

        for cs in range(0, n_nt, max_parents_chunk):
            ce = min(n_nt, cs + max_parents_chunk)
            if use_das:
                assert par_das is not None
                slot_off, c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit, c_das = ds._expand_boards_all7_das_np(
                    lib,
                    par_rows[cs:ce],
                    par_lines[cs:ce],
                    par_level[cs:ce],
                    par_das[cs:ce],
                    max_lines=max_lines,
                    start_level=start_level,
                    fixed_level=fixed_level,
                    base_lines=eff_base_lines,
                    stationary=bool(stationary),
                )
            else:
                slot_off, c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit = ds._expand_boards_all7_np(
                    lib,
                    par_rows[cs:ce],
                    par_lines[cs:ce],
                    par_level[cs:ce],
                    max_lines=max_lines,
                    start_level=start_level,
                    fixed_level=fixed_level,
                    base_lines=eff_base_lines,
                    stationary=bool(stationary),
                )
                c_das = None
            q_child = ds.eval_candidates_q_dedup(
                lib, model, fe,
                c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit,
                max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
                use_bf16=use_bf16, value_mode=value_mode, dedup=dedup, stats=stats, ply_idx=1,
                seam_eval=seam_eval, rem_horizon=rem_horizon,
                das=c_das,
                stationary=bool(stationary),
            )
            v7_chunk = _reduce_per_piece_max_np(slot_off, q_child, ce - cs, v_max)
            v7_nt[cs:ce] = v7_chunk
            q2_nt[cs:ce] = ds._reduce_expectimax_np(
                lib, par_piece[cs:ce], par_r_teq[cs:ce], slot_off, q_child
            )

    q2_masked = np.full(total, np.float32(tp.MASKED_Q_SENTINEL), dtype=np.float32)
    records: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for g, cands in game_cands:
        k_g = int(cands.size)
        v7_g = np.zeros((k_g, tp.NUM_PIECES), dtype=np.float32)
        q2_g = np.empty(k_g, dtype=np.float32)
        sp_g = seam_payout_all[cands].astype(np.float32, copy=True)
        for j, c_idx in enumerate(cands):
            ci = int(c_idx)
            if term1[ci] != 0:
                q_t = float(r1_teq[ci]) + (
                    float(tp.DEAD_SPAWN_TIEBREAK) if hit1[ci] == 0 else float(seam_payout_all[ci])
                )
                q2_g[j] = np.float32(q_t)
            else:
                pos = nt_pos_map[ci]
                v7_g[j] = v7_nt[pos]
                q2_g[j] = q2_nt[pos]
        q2_masked[cands] = q2_g
        order = np.argsort(-q2_g, kind="stable")
        records.append((g, cands[order], v7_g[order], sp_g[order]))

    return q1, q2_masked, records


def _pick_burst_moves_local(
    env: tp.CppBatchEnv,
    q1: np.ndarray,
    in_burst: np.ndarray,
    burst_style: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pre-selects LOCAL burst move indices (or -1 if not bursting / single move) using env & q1."""
    out = np.full(env.num_games, -1, dtype=np.int32)
    for g in np.flatnonzero(in_burst):
        gi = int(g)
        st = int(env.offsets[gi])
        en = int(env.offsets[gi + 1])
        cnt = en - st
        if cnt <= 1:
            continue
        if burst_style is not None and int(burst_style[gi]) == 1:
            pick, _ = bt.pick_burst_move_for_slot(
                env, gi, bt.STYLE_CLEAN_HEIGHT, rng, target_h=20, min_candidates=2
            )
            if pick >= 0:
                out[gi] = np.int32(pick)
            continue
        q_slice = q1[st:en].astype(np.float64)
        top_n = min(cnt, 10)
        rel = np.argpartition(q_slice, -top_n)[-top_n:]
        logits = (q_slice[rel] - np.max(q_slice[rel])) / 0.65
        probs = np.exp(np.clip(logits, -30.0, 0.0))
        probs /= probs.sum()
        out[gi] = int(rng.choice(rel, p=probs))
    return out


def _select_danger_moves(
    env: tp.CppBatchEnv,
    q1: np.ndarray,
    q2_masked: np.ndarray,
    taus: np.ndarray,
    in_burst: np.ndarray,
    k1: int,
    rng: np.random.Generator,
    burst_style: np.ndarray | None = None,
    prepicked_burst_local: np.ndarray | None = None,
) -> np.ndarray:
    """Selects exploratory moves (LOCAL per-game indices in [0, cnt-1]) for danger games."""
    chosen_raw, _ = env.select_boltzmann(q2_masked, taus, 0.05, 0.45, top_k=max(2, k1))
    chosen = chosen_raw.copy()
    burst_local = (
        prepicked_burst_local
        if prepicked_burst_local is not None
        else _pick_burst_moves_local(env, q1, in_burst, burst_style, rng)
    )
    active = np.flatnonzero(burst_local >= 0)
    if active.size > 0:
        chosen[active] = burst_local[active]
    return chosen


def harvest_2ply_7head(
    lib: ctypes.CDLL,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    *,
    clean_games: int,
    danger_games: int,
    batch_games: int,
    k1: int,
    max_lines: int,
    max_pieces: int,
    start_level: int,
    fixed_level: bool,
    value_mode: str,
    seed: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    max_parents_chunk: int,
    base_lines: int = 0,
    input_speed: str = "10hz",
    stationary: bool = False,
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    rem_horizon: int | None = None,
    start_pool_data: tuple[Any, ...] | None = None,
    start_pool_frac: float = 0.0,
    danger_tau_min: float = 0.08,
    danger_tau_max: float = 0.40,
    danger_burst_prob: float = 0.65,
    danger_burst_min_start: int = 8,
    danger_burst_max_start: int = 0,
    danger_burst_min_len: int = 2,
    danger_burst_max_len: int = 5,
    danger_clean_burst_frac: float = 0.0,
    danger_burst_styles: str = "3style",
    danger_clean_frac: float = 0.45,
    danger_height_frac: float = 0.35,
    extra_rand_prob: float = 0.0,
    include_burst_cand: bool = False,
    ply2_mode: str = "rt18",
    max_record_cands: int = 0,
    low_das_buf: tp.LowDasBoardBuffer | None = None,
    stop_check: Callable[[], bool] | None = None,
    log_prefix: str = "[harvest]",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Harvests `clean_games` + `danger_games` exact 7-head 2-ply trajectories."""
    ds.bind_deep_search_lib(lib)
    if danger_burst_styles not in ("2style", "3style"):
        raise ValueError(f"danger_burst_styles must be '2style' or '3style', got {danger_burst_styles!r}")
    if ply2_mode not in ("rt18", "nnb"):
        raise ValueError(f"ply2_mode must be 'rt18' or 'nnb', got {ply2_mode!r}")
    if int(max_record_cands) < 0 or int(max_record_cands) == 1:
        raise ValueError(f"max_record_cands must be 0 (all) or >= 2, got {max_record_cands}")
    if not (
        math.isfinite(danger_clean_frac)
        and math.isfinite(danger_height_frac)
        and 0.0 <= danger_clean_frac <= 1.0
        and 0.0 <= danger_height_frac <= 1.0
        and danger_clean_frac + danger_height_frac <= 1.0 + 1e-9
    ):
        raise ValueError(
            f"Invalid 3-style fractions danger_clean_frac={danger_clean_frac!r}, danger_height_frac={danger_height_frac!r}"
        )
    pf = float(start_pool_frac)
    if not math.isfinite(pf) or pf < 0.0 or pf > 1.0:
        raise ValueError(f"start_pool_frac must be finite in [0, 1], got {start_pool_frac}")
    erp = float(extra_rand_prob)
    if not math.isfinite(erp) or not (0.0 <= erp <= 1.0):
        raise ValueError(f"extra_rand_prob must be finite in [0, 1], got {extra_rand_prob}")
    if pf > 0.0 and start_pool_data is None:
        raise ValueError("start_pool_data is required when start_pool_frac > 0")
    if pf == 0.0 and start_pool_data is not None:
        raise ValueError("start_pool_data must be None when start_pool_frac == 0")
    if input_speed not in ("10hz", "das_qt", "das_qt_rt18"):
        raise ValueError(f"Unsupported input_speed={input_speed!r} (expected '10hz', 'das_qt', or 'das_qt_rt18')")
    use_das = tp.is_das_input_speed(input_speed)
    is_rt18 = tp.is_rt18_input_speed(input_speed)
    if is_rt18 and (erp > 0.0 or bool(include_burst_cand)):
        raise ValueError("das_qt_rt18 harvest does not support --extra-rand-prob > 0 or --include-burst-cand")
    if low_das_buf is not None and not use_das:
        raise ValueError("low_das_buf requires a DAS+QT input_speed")
    rt_record_cap = (
        int(max_record_cands)
        if int(max_record_cands) > 0
        else (max(int(k1), 12) if int(k1) > 0 else 16)
    )
    rt_cfg = (
        ds.DeepSearchConfig(
            name="harvest_rt18_2ply",
            depth=2,
            k1=k1,
            dedup=True,
            max_parents_chunk=max_parents_chunk,
            ply2_mode=ply2_mode,
        )
        if is_rt18
        else None
    )
    if stationary and seam_eval is not None:
        raise ValueError("stationary=True is mutually exclusive with seam_eval")
    if seam_eval is not None:
        seam_eval.validate_caller_regime(
            start_level,
            bool(fixed_level),
            int(base_lines),
            max_lines,
            caller_input_speed=input_speed,
            caller_use_das=use_das,
            caller_name="harvest_dataset",
        )
    eff_rem_horizon = 0 if stationary else tp.resolve_rem_horizon(max_lines, rem_horizon)
    score_unit = tp.score_unit_for_level(start_level)
    v_max = float(model.head.v_max)
    rng = np.random.default_rng(seed + 777)
    stats = ds.SearchStats()
    t0 = time.time()

    # Compact per-batch chunk lists (4 batches instead of 150k tiny arrays)
    batch_payloads: list[dict[str, np.ndarray]] = []
    clean_summaries: list[tp.EpisodeSummary] = []
    danger_summaries: list[tp.EpisodeSummary] = []
    clean_seam_pts: list[float] = []
    danger_seam_pts: list[float] = []

    next_game_id = 0
    interrupted = False
    model.eval()

    def _run_phase(n_games: int, is_clean: bool, phase_seed: int) -> None:
        nonlocal next_game_id, interrupted
        if n_games <= 0 or interrupted:
            return
        n_batches = (n_games + batch_games - 1) // batch_games
        default_burst_hi = max(110, int(round(max_lines * 2.2))) if max_lines >= 120 else 110
        req_burst_hi = int(danger_burst_max_start) if int(danger_burst_max_start) > 0 else default_burst_hi
        burst_hi = min(req_burst_hi, max(danger_burst_min_start + 2, max_pieces // 2))
        for b_idx in range(n_batches):
            if stop_check is not None and stop_check():
                interrupted = True
                break
            cur_n = min(batch_games, n_games - b_idx * batch_games)
            batch_base_gid = next_game_id
            next_game_id += cur_n

            slot_steps: list[list[dict[str, Any]]] = [[] for _ in range(cur_n)]
            slot_done = np.zeros(cur_n, dtype=bool)
            slot_summaries: list[tp.EpisodeSummary | None] = [None] * cur_n

            burst_tracker: bt.OrganicBurstTracker | None = None
            if is_clean:
                taus = np.zeros(cur_n, dtype=np.float32)
                burst_starts = np.full(cur_n, 999999, dtype=np.int32)
                burst_ends = np.full(cur_n, -1, dtype=np.int32)
                burst_style = np.zeros(cur_n, dtype=np.int8)
            else:
                u = np.linspace(0.0, 1.0, cur_n, dtype=np.float64)
                rng.shuffle(u)
                taus = (danger_tau_min * (danger_tau_max / danger_tau_min) ** u).astype(np.float32)
                if (not is_rt18) and danger_burst_styles == "3style":
                    burst_tracker = bt.OrganicBurstTracker(
                        num_games=cur_n,
                        max_lines=max_lines if max_lines > 0 else 100,
                        max_pieces=max_pieces,
                        burst_game_frac=float(danger_burst_prob),
                        burst_max_start=max(int(danger_burst_min_start) + 1, int(burst_hi) - 1),
                        clean_frac=float(danger_clean_frac),
                        height_frac=float(danger_height_frac),
                        rng=rng,
                        min_start=int(danger_burst_min_start),
                    )
                    burst_starts = burst_tracker.start
                    burst_ends = burst_tracker.end
                    burst_style = burst_tracker.style
                else:
                    has_burst = rng.random(cur_n) < danger_burst_prob
                    burst_starts = np.where(
                        has_burst,
                        rng.integers(danger_burst_min_start, burst_hi, size=cur_n),
                        999999,
                    ).astype(np.int32)
                    burst_lens = rng.integers(danger_burst_min_len, danger_burst_max_len + 1, size=cur_n)
                    burst_ends = np.where(has_burst, burst_starts + burst_lens, -1).astype(np.int32)
                    burst_style = (rng.random(cur_n) < float(danger_clean_burst_frac)).astype(np.int8)

            step_num = np.zeros(cur_n, dtype=np.int32)
            b_seed = phase_seed + b_idx * 10007
            batch_aborted = False
            burst_local_buf = np.full(cur_n, -1, dtype=np.int32)
            last_hb = time.time()
            hb_step = 0
            with tp.CppBatchEnv(
                lib, cur_n, max_lines, max_pieces, seed_frac=0.0, seed=b_seed,
                start_level=start_level, fixed_level=fixed_level, base_lines=base_lines,
                input_speed=input_speed, stationary=bool(stationary),
            ) as env:
                if pf > 0.0:
                    assert start_pool_data is not None
                    if use_das and len(start_pool_data) < 4:
                        raise ValueError("DAS+QT harvest with start_pool_frac > 0 requires a 4-tuple start pool including 'das'")
                    pool_das = start_pool_data[3] if use_das else None
                    env.set_start_pool(pf, start_pool_data[0], start_pool_data[1], start_pool_data[2], pool_das=pool_das)
                    env.reset_all(b_seed, force_vanilla=False)
                while not np.all(slot_done):
                    if stop_check is not None and stop_check():
                        interrupted = True
                        batch_aborted = True
                        break
                    total = env.expand()
                    if total == 0:
                        break
                    hb_step += 1
                    now_t = time.time()
                    if now_t - last_hb >= 60.0:
                        act_cnt = int((~slot_done).sum())
                        el_all = max(now_t - t0, 1e-6)
                        print(
                            f"  {log_prefix} hb {'clean' if is_clean else 'danger'} b{b_idx + 1} "
                            f"step={hb_step} active={act_cnt}/{cur_n} | "
                            f"{el_all / 60.0:.1f}m ({stats.uniq_boards_eval / el_all:,.0f} uniq b/s)",
                            flush=True,
                        )
                        last_hb = now_t
                    seam_payout_buf = np.zeros(total, dtype=np.float32)
                    in_burst = (
                        np.zeros(cur_n, dtype=bool)
                        if (is_clean or burst_tracker is not None)
                        else ((step_num >= burst_starts) & (step_num < burst_ends))
                    )
                    if is_rt18:
                        assert rt_cfg is not None
                        rt_details: dict[str, Any] = {}
                        total_plans = ds.compute_rt18_deep_plan_q_values(
                            lib, env, total, model, fe, rt_cfg,
                            max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
                            score_unit=score_unit, device=device, max_batch=max_batch, use_bf16=use_bf16,
                            stats=stats, base_lines=base_lines, seam_eval=seam_eval,
                            rem_horizon=eff_rem_horizon, stationary=bool(stationary),
                            clip_v_max=v_max, details_out=rt_details,
                        )
                        seam_payout_buf = rt_details["seam_payout"]
                        v7_2_all = rt_details["v7_2ply"]
                        v7_1_all = rt_details["v7_1ply"] if rt_details["v7_1ply"] is not None else v7_2_all
                        if is_clean:
                            chosen_plan, _ = env.select_boltzmann_plans(
                                total_plans, taus, 0.03, 0.40, top_k=max(2, k1 if k1 > 0 else 5)
                            )
                        else:
                            chosen_plan, _ = env.select_boltzmann_plans(
                                total_plans, taus, 0.05, 0.45, top_k=max(2, k1 if k1 > 0 else 5)
                            )
                            assert env.plan_offsets is not None
                            for gi_b in np.flatnonzero(in_burst & (~slot_done)):
                                p0, p1 = int(env.plan_offsets[gi_b]), int(env.plan_offsets[gi_b + 1])
                                if p1 > p0:
                                    chosen_plan[gi_b] = int(rng.integers(0, p1 - p0))
                        n_done = env.step_rt(chosen_plan, auto_reset=False)
                        assert env.chosen_cand_local is not None
                        chosen = env.chosen_cand_local.copy()
                        r1_all = env.reward[:total] * np.float32(1.0 / score_unit)
                        term1_all = env.terminal[:total]
                        hit1_all = env.hit_line_cap[:total]

                        def _cand_expected_q(idx_arr: np.ndarray, v7_arr: np.ndarray, trans_p: np.ndarray) -> np.ndarray:
                            v_exp = (v7_arr * trans_p[None, :]).sum(axis=1)
                            term_q = r1_all[idx_arr] + np.where(
                                hit1_all[idx_arr] == 1, seam_payout_buf[idx_arr], np.float32(tp.DEAD_SPAWN_TIEBREAK)
                            )
                            return np.where(term1_all[idx_arr] == 0, r1_all[idx_arr] + v_exp, term_q).astype(np.float32)

                        recs = []
                        q1 = np.zeros(total, dtype=np.float32)
                        q2_masked = np.full(total, np.float32(tp.MASKED_Q_SENTINEL), dtype=np.float32)
                        for g, cands in rt_details["kept_cands"]:
                            if slot_done[g] or cands.size == 0:
                                continue
                            st_all = int(env.offsets[g])
                            en_all = int(env.offsets[g + 1])
                            prev_p = int(env.piece[cands[0]])
                            trans_p = tp.NES_TRANSITION_PROB[prev_p]
                            # Populate 1-ply Q over all game candidates for disagreement accounting (v7_1_all already spawn-masked).
                            all_c = np.arange(st_all, en_all, dtype=np.int32)
                            q1[all_c] = _cand_expected_q(all_c, np.clip(v7_1_all[all_c], 0.0, v_max), trans_p)
                            v7_g = np.where(
                                term1_all[cands, None] == 0, np.clip(v7_2_all[cands], 0.0, v_max), np.float32(0.0)
                            )
                            q2_g = _cand_expected_q(cands, v7_g, trans_p)
                            q2_masked[cands] = q2_g
                            sp_g = seam_payout_buf[cands].astype(np.float32, copy=True)
                            order = np.argsort(-q2_g, kind="stable")
                            cands_ord = cands[order]
                            v7_ord = v7_g[order]
                            sp_ord = sp_g[order]
                            # Cap recorded candidates per decision so cap-adjacent/dead boards stay within --k-pad.
                            if cands_ord.size > rt_record_cap:
                                ch_ci = st_all + int(chosen[g])
                                keep_pos = np.arange(rt_record_cap, dtype=np.int32)
                                ch_hits = np.flatnonzero(cands_ord == ch_ci)
                                if ch_hits.size > 0 and int(ch_hits[0]) >= rt_record_cap:
                                    keep_pos[-1] = int(ch_hits[0])
                                cands_ord = cands_ord[keep_pos]
                                v7_ord = v7_ord[keep_pos]
                                sp_ord = sp_ord[keep_pos]
                            recs.append((g, cands_ord, v7_ord, sp_ord))
                    else:
                        q1, q2_masked, recs = compute_2ply_k5_with_7head(
                            lib, env, total, model, fe,
                            k1=k1, max_lines=max_lines, start_level=start_level,
                            fixed_level=fixed_level, score_unit=score_unit,
                            device=device, max_batch=max_batch, use_bf16=use_bf16,
                            value_mode=value_mode, dedup=True,
                            max_parents_chunk=max_parents_chunk, stats=stats,
                            base_lines=base_lines,
                            seam_eval=seam_eval, rem_horizon=eff_rem_horizon,
                            seam_payout_out=seam_payout_buf,
                            input_speed=input_speed,
                            stationary=bool(stationary),
                            in_burst=(None if (is_clean or burst_tracker is not None) else in_burst),
                            burst_style=(None if (is_clean or burst_tracker is not None) else burst_style),
                            include_burst_cand=(bool(include_burst_cand) and (not is_clean)),
                            extra_rand_prob=float(extra_rand_prob),
                            rng=rng,
                            burst_local_out=burst_local_buf,
                            burst_tracker=burst_tracker,
                            step_num=step_num,
                        )
                        if is_clean:
                            chosen, _ = env.select_boltzmann(q2_masked, taus, 0.03, 0.40, top_k=max(2, k1))
                        else:
                            chosen = _select_danger_moves(
                                env, q1, q2_masked, taus, in_burst, k1, rng,
                                burst_style=burst_style, prepicked_burst_local=burst_local_buf,
                            )

                    step_chosen_ci: list[int] = []
                    for g, cands, v7_g, sp_g in recs:
                        if slot_done[g]:
                            continue
                        st_all = int(env.offsets[g])
                        en_all = int(env.offsets[g + 1])
                        prev_p = int(env.piece[cands[0]])
                        # chosen[g] is a LOCAL candidate index in [0, cnt-1]; convert to global index!
                        chosen_ci = st_all + int(chosen[g])
                        if not (st_all <= chosen_ci < en_all):
                            raise RuntimeError(
                                f"Out-of-range chosen index {chosen[g]} for game {g} (cnt={en_all - st_all})"
                            )
                        if low_das_buf is not None and int(env.terminal[chosen_ci]) == 0:
                            step_chosen_ci.append(chosen_ci)
                        if slot_steps[g]:
                            slot_steps[g][-1]["next_piece_spawned"] = prev_p

                        q1_g = q1[cands].astype(np.float32, copy=False)
                        q2_g = q2_masked[cands].astype(np.float32, copy=False)
                        best_1ply_global = st_all + int(np.argmax(q1[st_all:en_all]))
                        best_2ply_global = int(cands[0])
                        # Ignore exact q2 ties when counting 1-ply vs 2-ply disagreements
                        disagreed = int(
                            best_1ply_global != best_2ply_global
                            and float(q2_masked[best_2ply_global]) > float(q2_masked[best_1ply_global]) + 1e-6
                        )

                        is_ch = (cands == chosen_ci).astype(np.uint8)
                        if is_clean and int(is_ch.sum()) != 1:
                            raise RuntimeError(f"Clean greedy move {chosen_ci} missing from top-k1 cands on game {g}")
                        ch_imm = float(env.reward[chosen_ci]) / float(score_unit)
                        ch_term = int(env.terminal[chosen_ci])
                        ch_hit_cap = int(env.hit_line_cap[chosen_ci])
                        ch_seam = float(seam_payout_buf[chosen_ci]) if (ch_hit_cap == 1 and seam_eval is not None) else 0.0
                        slot_steps[g].append({
                            "rows": env.rows[cands],
                            "lines": env.lines[cands].astype(np.int16),
                            "level": env.level[cands].astype(np.uint8),
                            **({"das": env.das[cands]} if use_das else {}),
                            "v7": v7_g,
                            "seam_payout": sp_g,
                            "is_chosen": is_ch,
                            "imm_teq": env.reward[cands] * np.float32(1.0 / score_unit),
                            "term": env.terminal[cands].astype(np.uint8),
                            "hit_cap": env.hit_line_cap[cands].astype(np.uint8),
                            "q2": q2_g,
                            "q1": q1_g,
                            "prev_piece": prev_p,
                            "disagreed": disagreed,
                            "chosen_imm_teq": ch_imm,
                            "chosen_term": ch_term,
                            "chosen_hit_cap": ch_hit_cap,
                            "chosen_seam_teq": ch_seam,
                            "next_piece_spawned": -1,
                        })
                        step_num[g] += 1

                    if low_das_buf is not None and step_chosen_ci:
                        ci_arr = np.asarray(step_chosen_ci, dtype=np.int32)
                        low_das_buf.add_batch(
                            env.rows[ci_arr], env.lines[ci_arr], env.level[ci_arr], env.das[ci_arr]
                        )

                    if not is_rt18:
                        n_done = env.step(chosen, auto_reset=False)
                    for i in range(n_done):
                        cs = tp.EpisodeSummary()
                        ctypes.memmove(ctypes.byref(cs), ctypes.byref(env.summaries[i]), ctypes.sizeof(tp.EpisodeSummary))
                        g = int(cs.gameIdx)
                        slot_done[g] = True
                        slot_summaries[g] = cs

            if batch_aborted:
                break

            # Compact this completed batch into dense arrays immediately
            b_rows_l: list[np.ndarray] = []
            b_lines_l: list[np.ndarray] = []
            b_level_l: list[np.ndarray] = []
            b_das_l: list[np.ndarray] = []
            b_v7_l: list[np.ndarray] = []
            b_gid_l: list[np.ndarray] = []
            b_clean_l: list[np.ndarray] = []
            b_chosen_l: list[np.ndarray] = []
            b_mcv_l: list[np.ndarray] = []
            b_mcp_l: list[np.ndarray] = []
            b_mct_l: list[np.ndarray] = []
            d_imm_l: list[np.ndarray] = []
            d_term_l: list[np.ndarray] = []
            d_hit_l: list[np.ndarray] = []
            d_seam_l: list[np.ndarray] = []
            d_q2_l: list[np.ndarray] = []
            d_q1_l: list[np.ndarray] = []
            d_cnt_l: list[int] = []
            d_gid_l: list[int] = []
            d_clean_l: list[int] = []
            d_prev_l: list[int] = []
            d_dis_l: list[int] = []

            for g in range(cur_n):
                cs = slot_summaries[g]
                if cs is None:
                    raise RuntimeError(f"Missing summary for game slot {g}")
                steps = slot_steps[g]
                final_seam_teq = (
                    float(steps[-1]["chosen_seam_teq"])
                    if (steps and bool(cs.hitLineCap) and seam_eval is not None)
                    else 0.0
                )
                if is_clean:
                    clean_summaries.append(cs)
                    clean_seam_pts.append(final_seam_teq * float(score_unit))
                else:
                    danger_summaries.append(cs)
                    danger_seam_pts.append(final_seam_teq * float(score_unit))
                if not steps:
                    continue
                slot_steps[g] = []
                gid = batch_base_gid + g
                hit_line_cap = bool(cs.hitLineCap)
                topped_out = bool(cs.toppedOut)
                hit_piece_cap = (not hit_line_cap) and (not topped_out)

                # Attach exact spawned lethal piece for topped-out games (eliminates upward MC censoring)
                if topped_out and 0 <= int(cs.nextPiece) < tp.NUM_PIECES:
                    steps[-1]["next_piece_spawned"] = int(cs.nextPiece)

                T = len(steps)
                rem_after = np.zeros(T, dtype=np.float32)
                running = final_seam_teq
                for t in range(T - 1, -1, -1):
                    rem_after[t] = np.float32(min(running, v_max))
                    running += float(steps[t]["chosen_imm_teq"])

                # Exact realized-return conservation check on every completed non-capped game
                if is_clean and (not hit_piece_cap):
                    expected_tot = float(cs.score) / float(score_unit) + final_seam_teq
                    if abs(running - expected_tot) > 1e-2:
                        raise RuntimeError(
                            f"Score conservation mismatch on game {gid}: sum(imm)+seam={running:.4f} vs expected={expected_tot:.4f}"
                        )

                for t, st_rec in enumerate(steps):
                    k_g = int(st_rec["rows"].shape[0])
                    b_rows_l.append(st_rec["rows"])
                    b_lines_l.append(st_rec["lines"])
                    b_level_l.append(st_rec["level"])
                    if use_das:
                        b_das_l.append(st_rec["das"])
                    b_v7_l.append(st_rec["v7"])
                    b_gid_l.append(np.full(k_g, gid, dtype=np.int32))
                    b_clean_l.append(np.full(k_g, 1 if is_clean else 0, dtype=np.uint8))
                    b_chosen_l.append(st_rec["is_chosen"])

                    mc_val = np.zeros(k_g, dtype=np.uint8)
                    mc_p = np.zeros(k_g, dtype=np.uint8)
                    mc_t = np.zeros(k_g, dtype=np.float32)
                    # Valid on clean non-piece-cap games for every non-hit-cap chosen afterstate
                    # where the next piece actually spawned (including final lethal top-out step -> 0.0).
                    is_valid_mc_step = (
                        is_clean
                        and (not hit_piece_cap)
                        and st_rec["chosen_hit_cap"] == 0
                        and st_rec["next_piece_spawned"] >= 0
                    )
                    if is_valid_mc_step:
                        ch_idx = np.flatnonzero(st_rec["is_chosen"] == 1)
                        if ch_idx.size == 1:
                            ci = int(ch_idx[0])
                            mc_val[ci] = 1
                            mc_p[ci] = int(st_rec["next_piece_spawned"])
                            mc_t[ci] = rem_after[t]
                    b_mcv_l.append(mc_val)
                    b_mcp_l.append(mc_p)
                    b_mct_l.append(mc_t)

                    d_imm_l.append(st_rec["imm_teq"])
                    d_term_l.append(st_rec["term"])
                    d_hit_l.append(st_rec["hit_cap"])
                    d_seam_l.append(st_rec["seam_payout"])
                    d_q2_l.append(st_rec["q2"])
                    d_q1_l.append(st_rec["q1"])

                    d_cnt_l.append(k_g)
                    d_gid_l.append(gid)
                    d_clean_l.append(1 if is_clean else 0)
                    d_prev_l.append(st_rec["prev_piece"])
                    d_dis_l.append(st_rec["disagreed"])

            if b_rows_l:
                bp_dict: dict[str, np.ndarray] = {
                    "b_rows": np.concatenate(b_rows_l, axis=0),
                    "b_lines": np.concatenate(b_lines_l, axis=0),
                    "b_level": np.concatenate(b_level_l, axis=0),
                    "b_v7": np.concatenate(b_v7_l, axis=0),
                    "b_game_id": np.concatenate(b_gid_l, axis=0),
                    "b_is_clean": np.concatenate(b_clean_l, axis=0),
                    "b_is_chosen": np.concatenate(b_chosen_l, axis=0),
                    "b_mc_valid": np.concatenate(b_mcv_l, axis=0),
                    "b_mc_piece": np.concatenate(b_mcp_l, axis=0),
                    "b_mc_target": np.concatenate(b_mct_l, axis=0),
                    "d_imm_teq": np.concatenate(d_imm_l, axis=0),
                    "d_term": np.concatenate(d_term_l, axis=0),
                    "d_hit_cap": np.concatenate(d_hit_l, axis=0),
                    "d_seam_payout": np.concatenate(d_seam_l, axis=0),
                    "d_q2": np.concatenate(d_q2_l, axis=0),
                    "d_q1": np.concatenate(d_q1_l, axis=0),
                    "d_counts": np.asarray(d_cnt_l, dtype=np.int32),
                    "d_game_id": np.asarray(d_gid_l, dtype=np.int32),
                    "d_is_clean": np.asarray(d_clean_l, dtype=np.uint8),
                    "d_prev_piece": np.asarray(d_prev_l, dtype=np.uint8),
                    "d_disagreed": np.asarray(d_dis_l, dtype=np.uint8),
                }
                if use_das:
                    bp_dict["b_das"] = np.concatenate(b_das_l, axis=0)
                batch_payloads.append(bp_dict)

            elapsed = time.time() - t0
            kind = "clean" if is_clean else "danger"
            done_g = min((b_idx + 1) * batch_games, n_games)
            cur_sums = clean_summaries if is_clean else danger_summaries
            mean_s = float(np.mean([s.score for s in cur_sums])) if cur_sums else 0.0
            surv_s = float(100.0 * np.mean([1.0 if s.hitLineCap else 0.0 for s in cur_sums])) if cur_sums else 0.0
            tot_b = sum(int(bp["b_rows"].shape[0]) for bp in batch_payloads)
            tot_d = sum(int(bp["d_counts"].shape[0]) for bp in batch_payloads)
            print(
                f"{log_prefix} {kind} {done_g}/{n_games}g | mean={mean_s:,.0f} surv={surv_s:.1f}% "
                f"| boards={tot_b:,} dec={tot_d:,} "
                f"| {elapsed/60:.1f}m ({stats.uniq_boards_eval/max(elapsed,1e-6):,.0f} uniq b/s, dedup={stats.dedup_ratio:.2f}x)",
                flush=True,
            )

    _run_phase(clean_games, True, seed)
    _run_phase(danger_games, False, seed + 500003)

    if not batch_payloads:
        raise RuntimeError("Harvest produced zero completed batches")

    keys_concat = (
        "b_rows", "b_lines", "b_level", "b_v7", "b_game_id", "b_is_clean", "b_is_chosen",
        "b_mc_valid", "b_mc_piece", "b_mc_target", "d_imm_teq", "d_term", "d_hit_cap",
        "d_seam_payout", "d_q2", "d_q1", "d_game_id", "d_is_clean", "d_prev_piece", "d_disagreed",
    ) + (("b_das",) if use_das else ())
    payload: dict[str, np.ndarray] = {}
    d_counts_np = np.concatenate([bp.pop("d_counts") for bp in batch_payloads], axis=0)
    d_offsets = np.empty(d_counts_np.size + 1, dtype=np.int32)
    d_offsets[0] = 0
    np.cumsum(d_counts_np, out=d_offsets[1:])
    payload["d_offsets"] = d_offsets
    for k in keys_concat:
        payload[k] = np.concatenate([bp.pop(k) for bp in batch_payloads], axis=0)
    batch_payloads.clear()

    rows_nz = payload["b_rows"] != 0
    has_any = rows_nz.any(axis=1)
    top_row = np.argmax(rows_nz, axis=1)
    heights = np.where(has_any, 20 - top_row, 0)
    v7 = payload["b_v7"]
    v7_stat_mask = (payload["d_hit_cap"] == 0) if seam_eval is not None else np.ones(v7.shape[0], dtype=bool)
    v7_eff = v7[v7_stat_mask] if np.any(v7_stat_mask) else v7
    b_lines_all = payload["b_lines"]
    tercile_stats: dict[str, dict[str, Any]] = {}
    if stationary or max_lines <= 0:
        cnt_t = int(v7_stat_mask.sum())
        tercile_stats["all"] = {
            "boards": cnt_t,
            "h_ge_14_cnt": int((heights[v7_stat_mask] >= 14).sum()) if cnt_t > 0 else 0,
            "h_ge_14_pct": round(100.0 * float((heights[v7_stat_mask] >= 14).mean()), 2) if cnt_t > 0 else 0.0,
            "v7_all_zero_cnt": int((v7[v7_stat_mask].max(axis=1) <= 1e-6).sum()) if cnt_t > 0 else 0,
            "v7_all_zero_pct": round(100.0 * float((v7[v7_stat_mask].max(axis=1) <= 1e-6).mean()), 2) if cnt_t > 0 else 0.0,
        }
    else:
        t1 = max(1, max_lines // 3)
        t2 = max(t1 + 1, (2 * max_lines) // 3)
        for t_name, t_lo, t_hi in (
            (f"L0_{t1 - 1}", 0, t1),
            (f"L{t1}_{t2 - 1}", t1, t2),
            (f"L{t2}_{max_lines - 1}", t2, max_lines),
        ):
            tm = v7_stat_mask & (b_lines_all >= t_lo) & (b_lines_all < t_hi)
            cnt_t = int(tm.sum())
            if cnt_t > 0:
                tercile_stats[t_name] = {
                    "boards": cnt_t,
                    "h_ge_14_cnt": int((heights[tm] >= 14).sum()),
                    "h_ge_14_pct": round(100.0 * float((heights[tm] >= 14).mean()), 2),
                    "v7_all_zero_cnt": int((v7[tm].max(axis=1) <= 1e-6).sum()),
                    "v7_all_zero_pct": round(100.0 * float((v7[tm].max(axis=1) <= 1e-6).mean()), 2),
                }
            else:
                tercile_stats[t_name] = {"boards": 0, "h_ge_14_cnt": 0, "h_ge_14_pct": 0.0, "v7_all_zero_cnt": 0, "v7_all_zero_pct": 0.0}
    elapsed = time.time() - t0

    def _summarize_games(sums: list[tp.EpisodeSummary], seam_pts: list[float] | None = None) -> dict[str, Any]:
        if not sums:
            return {"games": 0}
        sc = np.array([s.score for s in sums], dtype=np.float64)
        tot_s = sum(int(s.singles) for s in sums)
        tot_d = sum(int(s.doubles) for s in sums)
        tot_t = sum(int(s.triples) for s in sums)
        tot_tet = sum(int(s.tetrises) for s in sums)
        tot_lc = max(1, tot_s + 2 * tot_d + 3 * tot_t + 4 * tot_tet)
        out_s: dict[str, Any] = {
            "games": len(sums),
            "mean_score": float(sc.mean()),
            "median_score": float(np.median(sc)),
            "se_score": float(sc.std(ddof=1) / math.sqrt(len(sc))) if len(sc) > 1 else 0.0,
            "surv_pct": float(100.0 * np.mean([1.0 if s.hitLineCap else 0.0 for s in sums])),
            "topped_out_pct": float(100.0 * np.mean([1.0 if s.toppedOut else 0.0 for s in sums])),
            "piece_cap_pct": float(
                100.0 * np.mean([1.0 if (not s.hitLineCap and not s.toppedOut) else 0.0 for s in sums])
            ),
            "trt_pct": float(400.0 * tot_tet / tot_lc),
            "mean_pieces": float(np.mean([s.pieces for s in sums])),
        }
        if seam_eval is not None and seam_pts is not None:
            sp = np.asarray(seam_pts, dtype=np.float64)
            fp = sc + sp
            surv_m = np.array([bool(s.hitLineCap) for s in sums], dtype=bool)
            out_s["mean_seam_pts_cond"] = float(sp[surv_m].mean()) if np.any(surv_m) else 0.0
            out_s["mean_full_proxy"] = float(fp.mean())
            out_s["se_full_proxy"] = float(fp.std(ddof=1) / math.sqrt(len(fp))) if len(fp) > 1 else 0.0
        return out_s

    meta: dict[str, Any] = {
        "clean_games_requested": clean_games,
        "danger_games_requested": danger_games,
        "clean_games_completed": len(clean_summaries),
        "danger_games_completed": len(danger_summaries),
        "interrupted": interrupted,
        "batch_games": batch_games,
        "k1": k1,
        "extra_rand_prob": float(extra_rand_prob),
        "include_burst_cand": bool(include_burst_cand),
        "danger_burst_styles": "rt18_uniform_plan" if is_rt18 else str(danger_burst_styles),
        "danger_clean_frac": None if is_rt18 else (float(danger_clean_frac) if danger_burst_styles == "3style" else None),
        "danger_height_frac": None if is_rt18 else (float(danger_height_frac) if danger_burst_styles == "3style" else None),
        "ply2_mode": str(ply2_mode) if is_rt18 else None,
        "max_cands_per_decision": int(d_counts_np.max()) if d_counts_np.size > 0 else 0,
        "max_lines": max_lines,
        "rem_horizon": eff_rem_horizon,
        "start_level": start_level,
        "fixed_level": fixed_level,
        "base_lines": base_lines,
        "seam_ckpt": str(seam_eval.ckpt_path) if seam_eval is not None else "",
        "seam_max_teq": float(seam_eval.seam_max_teq_in_units(score_unit)) if seam_eval is not None else 0.0,
        "value_mode": value_mode,
        "input_speed": str(input_speed),
        "use_das_globals": bool(use_das),
        "stationary": bool(stationary),
        "seed": seed,
        "total_boards": int(payload["b_rows"].shape[0]),
        "total_decisions": int(d_counts_np.size),
        "clean_boards": int((payload["b_is_clean"] == 1).sum()),
        "danger_boards": int((payload["b_is_clean"] == 0).sum()),
        "mc_valid_boards": int((payload["b_mc_valid"] == 1).sum()),
        "disagree_decisions": int(payload["d_disagreed"].sum()),
        "disagree_pct": round(100.0 * float(payload["d_disagreed"].mean()), 2),
        "h_ge_10_pct": round(100.0 * float((heights >= 10).mean()), 2),
        "h_ge_12_pct": round(100.0 * float((heights >= 12).mean()), 2),
        "h_ge_14_pct": round(100.0 * float((heights >= 14).mean()), 2),
        "v7_zero_head_pct": round(100.0 * float((v7_eff <= 1e-6).mean()), 2),
        "v7_all_zero_board_pct": round(100.0 * float((v7_eff.max(axis=1) <= 1e-6).mean()), 2),
        "v7_mean": round(float(v7_eff.mean()), 4),
        "tercile_stats": tercile_stats,
        "clean_stats": _summarize_games(clean_summaries, clean_seam_pts),
        "clean_empty_stats": _summarize_games(
            [s for s in clean_summaries if not s.wasSeeded],
            [p for s, p in zip(clean_summaries, clean_seam_pts) if not s.wasSeeded],
        ),
        "clean_pool_stats": _summarize_games(
            [s for s in clean_summaries if s.wasSeeded],
            [p for s, p in zip(clean_summaries, clean_seam_pts) if s.wasSeeded],
        ),
        "danger_stats": _summarize_games(danger_summaries, danger_seam_pts),
        "danger_empty_stats": _summarize_games(
            [s for s in danger_summaries if not s.wasSeeded],
            [p for s, p in zip(danger_summaries, danger_seam_pts) if not s.wasSeeded],
        ),
        "danger_pool_stats": _summarize_games(
            [s for s in danger_summaries if s.wasSeeded],
            [p for s, p in zip(danger_summaries, danger_seam_pts) if s.wasSeeded],
        ),
        "start_pool_frac": pf,
        "start_pool_size": int(start_pool_data[0].shape[0]) if start_pool_data is not None else 0,
        "wall_sec": round(elapsed, 2),
        "raw_boards_eval": int(stats.raw_boards_eval),
        "uniq_boards_eval": int(stats.uniq_boards_eval),
        "dedup_ratio": round(stats.dedup_ratio, 3),
        "uniq_boards_per_sec": round(stats.uniq_boards_eval / max(elapsed, 1e-6), 0),
    }
    return payload, meta


def save_harvest_atomic(out_path: Path, payload: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_npz.open("wb") as f:
            np.savez(f, **payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_npz, out_path)
    finally:
        if tmp_npz.exists():
            tmp_npz.unlink(missing_ok=True)
    meta_path = out_path.with_suffix(".meta.json")
    tp.atomic_json_save(meta, meta_path)


def _expand_shard_seeds(meta: dict[str, Any]) -> set[int]:
    """Returns all C++ batch seeds used by a single or merged harvest metadata dict."""
    shards = meta.get("seed_shards")
    if isinstance(shards, list) and shards:
        used: set[int] = set()
        for sh in shards:
            h_s = sh.get("seed")
            if h_s is None:
                continue
            nc = int(sh.get("clean_games_requested", sh.get("clean_games", 0)))
            nd = int(sh.get("danger_games_requested", sh.get("danger_games", 0)))
            bsz = max(1, int(sh.get("batch_games", 150)))
            for bi in range((nc + bsz - 1) // bsz):
                used.add(int(h_s) + bi * 10007)
            for bi in range((nd + bsz - 1) // bsz):
                used.add(int(h_s) + 500003 + bi * 10007)
        return used
    h_s = meta.get("seed")
    if h_s is None:
        return set()
    nc = int(meta.get("clean_games_requested", meta.get("clean_games", 0)))
    nd = int(meta.get("danger_games_requested", meta.get("danger_games", 0)))
    bsz = max(1, int(meta.get("batch_games", 150)))
    used = set()
    for bi in range((nc + bsz - 1) // bsz):
        used.add(int(h_s) + bi * 10007)
    for bi in range((nd + bsz - 1) // bsz):
        used.add(int(h_s) + 500003 + bi * 10007)
    return used


def merge_harvest_files(in_paths: list[Path], out_path: Path, *, overwrite: bool = False) -> dict[str, Any]:
    """Merges regime-compatible harvest .npz + .meta.json shards with disjoint game IDs & seeds."""
    if len(in_paths) < 2:
        raise ValueError("merge_harvest_files requires at least 2 input paths")
    res_out = out_path.expanduser().resolve()
    res_ins = [p.expanduser().resolve() for p in in_paths]
    if res_out in res_ins:
        raise ValueError(f"Refusing to overwrite input shard with merge output ({res_out})")
    if res_out.exists() and not overwrite:
        raise FileExistsError(f"Merge output already exists (pass overwrite=True): {res_out}")

    ref_meta: dict[str, Any] | None = None
    arrays: dict[str, list[np.ndarray]] = {}
    d_counts_list: list[np.ndarray] = []
    seed_shards: list[dict[str, Any]] = []
    seen_batch_seeds: set[int] = set()
    gid_offset = 0
    total_clean_g = 0
    total_danger_g = 0
    total_clean_req = 0
    total_danger_req = 0
    source_shards_summary: list[dict[str, Any]] = []
    for p in res_ins:
        mp = p.with_suffix(".meta.json")
        m = json.loads(mp.read_text(encoding="utf-8"))
        if bool(m.get("interrupted", False)):
            raise ValueError(f"Refusing to merge interrupted shard {p} (interrupted=True)")
        sh_seeds = _expand_shard_seeds(m)
        overlap = seen_batch_seeds & sh_seeds
        if overlap:
            raise ValueError(f"Shard {p} has overlapping batch seeds with earlier shard(s): {sorted(overlap)[:4]}")
        seen_batch_seeds |= sh_seeds
        if isinstance(m.get("seed_shards"), list) and m["seed_shards"]:
            seed_shards.extend(m["seed_shards"])
        elif m.get("seed") is not None:
            seed_shards.append({
                "seed": int(m["seed"]),
                "clean_games_requested": int(m.get("clean_games_requested", m.get("clean_games_completed", 0))),
                "danger_games_requested": int(m.get("danger_games_requested", m.get("danger_games_completed", 0))),
                "batch_games": int(m.get("batch_games", 150)),
            })
        source_shards_summary.append({
            "path": str(p),
            "seed": m.get("seed"),
            "search_mode": m.get("search_mode") or "2ply",
            "clean_games_completed": int(m.get("clean_games_completed", 0)),
            "danger_games_completed": int(m.get("danger_games_completed", 0)),
            "start_pool_frac": float(m.get("start_pool_frac", 0.0) or 0.0),
            "start_pool_size": int(m.get("start_pool_size", 0) or 0),
            "start_pool_npz": str(m.get("start_pool_npz", "") or ""),
            "total_boards": int(m.get("total_boards", 0)),
            "max_cands_per_decision": m.get("max_cands_per_decision"),
            "extra_rand_prob": m.get("extra_rand_prob"),
            "include_burst_cand": m.get("include_burst_cand"),
            "danger_burst_styles": m.get("danger_burst_styles"),
            "floor_leaves_per_move": m.get("floor_leaves_per_move"),
            "floor_boards_per_move": m.get("floor_boards_per_move"),
            "wall_sec": m.get("wall_sec"),
            "clean_stats": m.get("clean_stats"),
            "danger_stats": m.get("danger_stats"),
        })
        if ref_meta is None:
            ref_meta = m
        else:
            # Normalize legacy keys so 2-ply shards cannot mix with MCTS or fp16-trunk shards
            if str(m.get("search_mode") or "2ply") != str(ref_meta.get("search_mode") or "2ply"):
                raise ValueError(
                    f"Shard {p} search_mode mismatch: {m.get('search_mode') or '2ply'!r} "
                    f"!= {ref_meta.get('search_mode') or '2ply'!r}"
                )
            if bool(m.get("fp16_trunk", False)) != bool(ref_meta.get("fp16_trunk", False)):
                raise ValueError(
                    f"Shard {p} fp16_trunk mismatch: {bool(m.get('fp16_trunk', False))} "
                    f"!= {bool(ref_meta.get('fp16_trunk', False))}"
                )
            for k in (
                "max_lines", "rem_horizon", "start_level", "fixed_level", "base_lines",
                "value_mode", "k1", "ply2_mode", "teacher_target_well", "weights_kind",
                "l18_weights_kind", "l19_weights_kind", "unified_weights_kind",
                "mcts_sims", "mcts_k_root", "mcts_c_puct", "mcts_prior_temp", "mcts_backup",
            ):
                if m.get(k) != ref_meta.get(k):
                    raise ValueError(f"Shard {p} mismatch on {k}: {m.get(k)!r} != {ref_meta.get(k)!r}")
            for k, dflt in (("input_speed", "10hz"), ("use_das_globals", False), ("stationary", False)):
                if m.get(k, dflt) != ref_meta.get(k, dflt):
                    raise ValueError(f"Shard {p} mismatch on {k}: {m.get(k, dflt)!r} != {ref_meta.get(k, dflt)!r}")
            for pk in ("seam_ckpt", "delta_das_ckpt", "teacher_ckpt", "l18_ckpt", "l19_ckpt", "unified_ckpt"):
                sv = str(m.get(pk) or "").strip()
                rv = str(ref_meta.get(pk) or "").strip()
                if bool(sv) != bool(rv) or (sv and Path(sv).expanduser().resolve() != Path(rv).expanduser().resolve()):
                    raise ValueError(f"Shard {p} mismatch on {pk}: {sv!r} != {rv!r}")
            if abs(float(m.get("seam_max_teq", 0.0) or 0.0) - float(ref_meta.get("seam_max_teq", 0.0) or 0.0)) > 1e-3:
                raise ValueError(f"Shard {p} seam_max_teq mismatch")
        total_clean_g += int(m.get("clean_games_completed", 0))
        total_danger_g += int(m.get("danger_games_completed", 0))
        total_clean_req += int(m.get("clean_games_requested", m.get("clean_games_completed", 0)))
        total_danger_req += int(m.get("danger_games_requested", m.get("danger_games_completed", 0)))
        with np.load(p, allow_pickle=False) as z:
            b_gid = z["b_game_id"].astype(np.int32, copy=True) + np.int32(gid_offset)
            d_gid = z["d_game_id"].astype(np.int32, copy=True) + np.int32(gid_offset)
            max_g = int(max(b_gid.max(), d_gid.max())) if b_gid.size > 0 else gid_offset - 1
            gid_offset = max_g + 1
            merge_keys = (
                "b_rows", "b_lines", "b_level", "b_v7", "b_is_clean",
                "b_is_chosen", "b_mc_valid", "b_mc_piece", "b_mc_target",
                "d_imm_teq", "d_term", "d_hit_cap", "d_seam_payout",
                "d_q2", "d_q1", "d_is_clean", "d_prev_piece", "d_disagreed",
            ) + (("b_das",) if bool(ref_meta.get("use_das_globals", False)) else ())
            for k in merge_keys:
                arrays.setdefault(k, []).append(np.array(z[k], copy=True))
            arrays.setdefault("b_game_id", []).append(b_gid)
            arrays.setdefault("d_game_id", []).append(d_gid)
            is_mcts_shard = str(ref_meta.get("search_mode") or "2ply") == "mcts"
            for opt_k in ("b_mcts_visits", "b_mcts_npiece_pre"):
                has_opt = opt_k in z.files
                if is_mcts_shard and not has_opt:
                    raise ValueError(f"MCTS shard {p} missing required array {opt_k!r}")
                prev_has = opt_k in arrays
                if len(source_shards_summary) > 1 and has_opt != prev_has:
                    raise ValueError(f"Shard {p} optional key mismatch on {opt_k!r}: present={has_opt} != earlier={prev_has}")
                if has_opt:
                    arrays.setdefault(opt_k, []).append(np.array(z[opt_k], copy=True))
            d_off = np.asarray(z["d_offsets"], dtype=np.int64)
            d_counts_list.append(np.diff(d_off))

    assert ref_meta is not None
    out = {k: np.concatenate(v, axis=0) for k, v in arrays.items()}
    d_counts = np.concatenate(d_counts_list, axis=0)
    d_offsets = np.empty(d_counts.size + 1, dtype=np.int64)
    d_offsets[0] = 0
    np.cumsum(d_counts, out=d_offsets[1:])
    out["d_offsets"] = d_offsets
    rows_nz = out["b_rows"] != 0
    heights = np.where(rows_nz.any(axis=1), tp.BOARD_ROWS - np.argmax(rows_nz, axis=1), 0)
    v7_all = out["b_v7"]
    has_seam = bool(str(ref_meta.get("seam_ckpt") or "").strip())
    v7_valid = (out["d_hit_cap"] == 0) if has_seam else np.ones(v7_all.shape[0], dtype=bool)
    v7_zero = v7_valid & (v7_all <= 1e-6).all(axis=1)
    max_l = int(ref_meta.get("max_lines", 130))
    is_stat_merge = bool(ref_meta.get("stationary", False))
    b_ln = out["b_lines"].astype(np.int32)
    tercile_stats = {}
    if is_stat_merge or max_l <= 0:
        tn = int(v7_valid.sum())
        h14 = int((v7_valid & (heights >= 14)).sum())
        vz = int(v7_zero.sum())
        tercile_stats["all"] = {
            "boards": tn,
            "h_ge_14_cnt": h14,
            "h_ge_14_pct": round(100.0 * h14 / max(1, tn), 2),
            "v7_all_zero_cnt": vz,
            "v7_all_zero_pct": round(100.0 * vz / max(1, tn), 2),
        }
    else:
        t1 = max_l // 3
        t2 = (2 * max_l) // 3
        for t_lo, t_hi in ((0, t1 - 1), (t1, t2 - 1), (t2, max_l - 1)):
            tm = (b_ln >= t_lo) & (b_ln <= t_hi)
            tn = int(tm.sum())
            h14 = int((tm & (heights >= 14)).sum())
            vz = int((tm & v7_zero).sum())
            tercile_stats[f"L{t_lo}_{t_hi}"] = {
                "boards": tn,
                "h_ge_14_cnt": h14,
                "h_ge_14_pct": round(100.0 * h14 / max(1, tn), 2),
                "v7_all_zero_cnt": vz,
                "v7_all_zero_pct": round(100.0 * vz / max(1, tn), 2),
            }
    stale_single_shard_keys = (
        "seed", "batch_games", "wall_sec", "raw_boards_eval", "uniq_boards_eval",
        "dedup_ratio", "uniq_boards_per_sec", "clean_stats", "danger_stats",
        "clean_empty_stats", "clean_pool_stats", "danger_empty_stats", "danger_pool_stats",
        "start_pool_frac", "start_pool_size", "start_pool_npz", "regime_stats",
        "danger_burst_max_start", "danger_burst_prob",
        "danger_clean_burst_frac", "danger_burst_min_len", "danger_burst_max_len",
        "danger_tau_min", "danger_tau_max", "extra_rand_prob", "include_burst_cand",
        "danger_burst_styles", "danger_clean_frac", "danger_height_frac",
        "floor_leaves_total", "floor_boards_total", "floor_leaves_per_move",
        "floor_boards_per_move", "outside_extra_total", "mcts_diag",
        "low_das_saved_npz", "low_das_saved_count", "low_das_total_seen",
    )
    base_meta = {k: v for k, v in ref_meta.items() if k not in stale_single_shard_keys}
    v7_valid_arr = v7_all[v7_valid]
    v7_zero_head_pct = (
        round(100.0 * float((v7_valid_arr <= 1e-6).mean()), 2) if int(v7_valid_arr.size) > 0 else 0.0
    )
    merged_regime_stats = None
    if "regime_stats" in ref_meta:
        merged_regime_stats = {}
        for r_lo, r_hi in ((0, 64), (65, 129), (130, 179), (180, max_l - 1)):
            rm = (b_ln >= r_lo) & (b_ln <= r_hi)
            rn = int(rm.sum())
            rh14 = int((rm & (heights >= 14)).sum())
            rvz = int((rm & v7_zero).sum())
            merged_regime_stats[f"L{r_lo}_{r_hi}"] = {
                "boards": rn,
                "h_ge_14_cnt": rh14,
                "h_ge_14_pct": round(100.0 * rh14 / max(1, rn), 2),
                "v7_all_zero_cnt": rvz,
                "v7_all_zero_pct": round(100.0 * rvz / max(1, rn), 2),
            }
    merged_meta = {
        **base_meta,
        "interrupted": False,
        "max_cands_per_decision": int(d_counts.max()) if d_counts.size > 0 else 0,
        "merged_from": [str(p) for p in res_ins],
        "seed_shards": seed_shards,
        "source_shards_summary": source_shards_summary,
        "clean_games_requested": total_clean_req,
        "danger_games_requested": total_danger_req,
        "clean_games_completed": total_clean_g,
        "danger_games_completed": total_danger_g,
        "total_boards": int(out["b_rows"].shape[0]),
        "total_decisions": int(d_counts.size),
        "clean_boards": int((out["b_is_clean"] == 1).sum()),
        "danger_boards": int((out["b_is_clean"] == 0).sum()),
        "mc_valid_boards": int((out["b_mc_valid"] == 1).sum()),
        "disagree_decisions": int((out["d_disagreed"] != 0).sum()),
        "disagree_pct": round(100.0 * float(out["d_disagreed"].mean()), 2),
        "h_ge_10_pct": round(100.0 * float((heights >= 10).mean()), 2),
        "h_ge_12_pct": round(100.0 * float((heights >= 12).mean()), 2),
        "h_ge_14_pct": round(100.0 * float((heights >= 14).mean()), 2),
        "v7_mean": round(float(v7_valid_arr.mean()) if int(v7_valid_arr.size) > 0 else 0.0, 4),
        "v7_zero_head_pct": v7_zero_head_pct,
        "v7_all_zero_board_pct": round(100.0 * float(v7_zero.sum()) / max(1, int(v7_valid.sum())), 2),
        "tercile_stats": tercile_stats,
    }
    if merged_regime_stats is not None:
        merged_meta["regime_stats"] = merged_regime_stats
    if str(ref_meta.get("search_mode") or "2ply") == "mcts" and "b_mcts_visits" in out:
        vis_all = out["b_mcts_visits"]
        merged_meta["mcts_diag"] = {
            "visit_pct_0": round(100.0 * float((vis_all == 0).mean()), 2),
            "visit_pct_1_6": round(100.0 * float(((vis_all >= 1) & (vis_all <= 6)).mean()), 2),
            "visit_pct_7": round(100.0 * float((vis_all == 7).mean()), 2),
            "visit_pct_8_49": round(100.0 * float(((vis_all >= 8) & (vis_all <= 49)).mean()), 2),
            "visit_pct_50_199": round(100.0 * float(((vis_all >= 50) & (vis_all <= 199)).mean()), 2),
            "visit_pct_200p": round(100.0 * float((vis_all >= 200).mean()), 2),
            "mean_pre_floor_visits": round(float(vis_all.mean()), 2),
        }
        # Note per-shard floor totals/rates remain in source_shards_summary
        tot_fl = [s.get("floor_leaves_per_move") for s in source_shards_summary]
        if all(x is not None for x in tot_fl):
            merged_meta["floor_leaves_per_move_shard_mean"] = round(float(np.mean(tot_fl)), 3)
        tot_fb = [s.get("floor_boards_per_move") for s in source_shards_summary]
        if all(x is not None for x in tot_fb):
            merged_meta["floor_boards_per_move_shard_mean"] = round(float(np.mean(tot_fb)), 1)
    save_harvest_atomic(res_out, out, merged_meta)
    return merged_meta


def validate_harvest_args(args: argparse.Namespace) -> None:
    if args.clean_games < 0 or args.danger_games < 0 or (args.clean_games + args.danger_games) <= 0:
        raise ValueError("clean_games + danger_games must be > 0 and both >= 0")
    if args.batch_games <= 0:
        raise ValueError(f"--batch-games must be > 0, got {args.batch_games}")
    inp_spd = str(getattr(args, "input_speed", "10hz"))
    if inp_spd not in ("10hz", "das_qt", "das_qt_rt18"):
        raise ValueError(f"--input-speed must be '10hz', 'das_qt', or 'das_qt_rt18', got {inp_spd!r}")
    is_rt18 = tp.is_rt18_input_speed(inp_spd)
    use_das = tp.is_das_input_speed(inp_spd)
    if args.k1 < 0 or args.k1 == 1:
        raise ValueError(f"--k1 must be 0 (all) or >= 2, got {args.k1}")
    if args.k1 == 0 and not is_rt18:
        raise ValueError("--k1 0 is only supported for --input-speed das_qt_rt18 (use >= 2 for NNB)")
    p2m = str(getattr(args, "ply2_mode", "rt18"))
    if p2m not in ("rt18", "nnb"):
        raise ValueError(f"--ply2-mode must be 'rt18' or 'nnb', got {p2m!r}")
    mrc = int(getattr(args, "max_record_cands", 0))
    if mrc < 0 or mrc == 1:
        raise ValueError(f"--max-record-cands must be 0 (all) or >= 2, got {mrc}")
    if mrc > 0 and not is_rt18:
        raise ValueError("--max-record-cands > 0 is only supported for --input-speed das_qt_rt18")
    if args.start_level not in (18, 19, 26, 29):
        raise ValueError(f"--start-level must be 18, 19, 26, or 29, got {args.start_level}")
    is_stat = bool(getattr(args, "stationary", False))
    tp.validate_base_lines(args.start_level, bool(args.fixed_level), int(args.base_lines))
    if is_stat:
        if not bool(args.fixed_level) or int(args.base_lines) != 0:
            raise ValueError("--stationary requires --fixed-level and --base-lines 0")
        if int(args.max_lines) != 0:
            raise ValueError(f"--stationary requires --max-lines 0 (got {args.max_lines})")
        if str(getattr(args, "seam_ckpt", "")).strip():
            raise ValueError("--stationary is mutually exclusive with --seam-ckpt")
        if args.max_pieces <= 0 or args.num_bins < 16:
            raise ValueError("Invalid max_pieces / num_bins")
    else:
        if args.max_lines <= 0 or args.max_pieces <= 0 or args.num_bins < 16:
            raise ValueError("Invalid max_lines / max_pieces / num_bins")
        tp.resolve_rem_horizon(args.max_lines, int(getattr(args, "rem_horizon", 0)))
    dbm = int(getattr(args, "danger_burst_max_start", 0))
    if dbm != 0 and dbm < 10:
        raise ValueError(f"--danger-burst-max-start must be 0 (auto) or >= 10, got {dbm}")
    dcbf = float(getattr(args, "danger_clean_burst_frac", 0.0))
    if not math.isfinite(dcbf) or not (0.0 <= dcbf <= 1.0):
        raise ValueError(f"--danger-clean-burst-frac must be in [0, 1], got {dcbf}")
    dbs = str(getattr(args, "danger_burst_styles", "3style"))
    if dbs not in ("2style", "3style"):
        raise ValueError(f"--danger-burst-styles must be '2style' or '3style', got {dbs!r}")
    if dbs == "3style" and dcbf != 0.0:
        raise ValueError(
            "--danger-clean-burst-frac is only for --danger-burst-styles 2style; "
            "use --danger-clean-frac / --danger-height-frac for 3style"
        )
    dcf = float(getattr(args, "danger_clean_frac", 0.45))
    dhf = float(getattr(args, "danger_height_frac", 0.35))
    if not (
        math.isfinite(dcf)
        and math.isfinite(dhf)
        and 0.0 <= dcf <= 1.0
        and 0.0 <= dhf <= 1.0
        and dcf + dhf <= 1.0 + 1e-9
    ):
        raise ValueError(f"Invalid 3-style fractions clean={dcf}, height={dhf}")
    erp = float(getattr(args, "extra_rand_prob", 0.0))
    if not math.isfinite(erp) or not (0.0 <= erp <= 1.0):
        raise ValueError(f"--extra-rand-prob must be finite in [0, 1], got {erp}")
    if is_rt18 and (erp > 0.0 or bool(getattr(args, "include_burst_cand", False))):
        raise ValueError("--input-speed das_qt_rt18 does not support --extra-rand-prob > 0 or --include-burst-cand")
    dd_raw = str(getattr(args, "delta_das_ckpt", "") or "").strip()
    if dd_raw:
        if not use_das:
            raise ValueError("--delta-das-ckpt requires --input-speed das_qt or das_qt_rt18")
        if not Path(dd_raw).expanduser().is_file():
            raise FileNotFoundError(f"--delta-das-ckpt not found: {dd_raw}")
    if bool(getattr(args, "allow_cross_speed_delta_das", False)) and not dd_raw:
        raise ValueError("--allow-cross-speed-delta-das requires --delta-das-ckpt")
    if bool(getattr(args, "allow_cross_speed_teacher", False)) and not use_das:
        raise ValueError("--allow-cross-speed-teacher requires --input-speed das_qt or das_qt_rt18")
    if int(getattr(args, "low_das_capacity", 50000)) <= 0:
        raise ValueError("--low-das-capacity must be > 0")
    save_ld_raw = str(getattr(args, "save_low_das_npz", "") or "").strip()
    if save_ld_raw:
        if not use_das:
            raise ValueError("--save-low-das-npz requires --input-speed das_qt or das_qt_rt18")
        ld_p = Path(save_ld_raw).expanduser().resolve()
        if ld_p.exists() and ld_p.is_dir():
            raise ValueError(f"--save-low-das-npz points to a directory: {ld_p}")
    dbp = float(getattr(args, "danger_burst_prob", 0.65))
    if not math.isfinite(dbp) or not (0.0 <= dbp <= 1.0):
        raise ValueError(f"--danger-burst-prob must be in [0, 1], got {dbp}")
    dt_lo = float(getattr(args, "danger_tau_min", 0.08))
    dt_hi = float(getattr(args, "danger_tau_max", 0.40))
    if not (math.isfinite(dt_lo) and math.isfinite(dt_hi) and 0.0 < dt_lo <= dt_hi):
        raise ValueError(f"Invalid danger tau range [{dt_lo}, {dt_hi}]")
    dbl_lo = int(getattr(args, "danger_burst_min_len", 2))
    dbl_hi = int(getattr(args, "danger_burst_max_len", 5))
    if dbl_lo < 1 or dbl_hi < dbl_lo:
        raise ValueError(f"Invalid danger burst length range [{dbl_lo}, {dbl_hi}]")
    seam_ckpt = str(getattr(args, "seam_ckpt", "")).strip()
    if seam_ckpt and not Path(seam_ckpt).expanduser().is_file():
        raise FileNotFoundError(f"--seam-ckpt not found: {seam_ckpt}")
    if args.max_infer_batch <= 0 or args.max_parents_chunk <= 0:
        raise ValueError("--max-infer-batch and --max-parents-chunk must be > 0")
    if not (0 <= args.seed < (1 << 63)):
        raise ValueError(f"--seed must be in [0, 2^63), got {args.seed}")
    if not math.isfinite(args.start_pool_frac) or not (0.0 <= args.start_pool_frac <= 1.0):
        raise ValueError(f"--start-pool-frac must be finite in [0, 1], got {args.start_pool_frac}")
    pool_npz = str(args.start_pool_npz).strip()
    if args.start_pool_frac > 0.0:
        if not pool_npz:
            raise ValueError("--start-pool-npz is required when --start-pool-frac > 0")
        if not Path(pool_npz).expanduser().is_file():
            raise FileNotFoundError(f"--start-pool-npz not found: {pool_npz}")
    elif pool_npz:
        raise ValueError("--start-pool-npz provided with --start-pool-frac == 0")


def validate_teacher_ckpt(ck: dict[str, Any], args: argparse.Namespace, *, seam_max_teq: float = 0.0) -> str:
    base_lines = int(getattr(args, "base_lines", 0))
    is_stat = bool(getattr(args, "stationary", False))
    inp_spd = str(getattr(args, "input_speed", "10hz"))
    use_das = tp.is_das_input_speed(inp_spd)
    eff_max_lines = 0 if is_stat else int(args.max_lines)
    eff_rem_horizon = 0 if is_stat else tp.resolve_rem_horizon(eff_max_lines, int(getattr(args, "rem_horizon", 0)))
    expected_vmin, expected_vmax = tp.compute_hlgauss_bounds(
        eff_max_lines, args.num_bins,
        start_level=args.start_level, fixed_level=bool(args.fixed_level),
        base_lines=base_lines, value_mode="next_piece",
        seam_max_teq=seam_max_teq, stationary=is_stat,
        hl_v_min=getattr(args, "hl_v_min", None),
        hl_v_max=getattr(args, "hl_v_max", None),
    )
    for k in ("model_size", "max_lines", "num_bins", "start_level", "fixed_level"):
        if k not in ck or ck[k] is None:
            raise ValueError(f"Teacher checkpoint missing required metadata key {k!r}")
    got_vm = ck.get("value_mode", "prev_piece")
    if got_vm != "next_piece":
        raise ValueError(f"Teacher checkpoint value_mode={got_vm!r} != expected 'next_piece'")
    ck_spd = str(ck.get("input_speed", "10hz"))
    allow_cross = bool(getattr(args, "allow_cross_speed_teacher", False))
    if ck_spd != inp_spd:
        if not (allow_cross and tp.is_das_input_speed(ck_spd) and tp.is_das_input_speed(inp_spd)):
            raise ValueError(f"Teacher checkpoint input_speed={ck_spd!r} != CLI --input-speed={inp_spd!r}")
    got_gdim = int(ck.get("global_dim") or tp.BASE_GLOBAL_DIM)
    dd_raw = str(getattr(args, "delta_das_ckpt", "") or "").strip()
    if use_das:
        if got_gdim == tp.BASE_GLOBAL_DIM:
            if not dd_raw:
                raise ValueError(
                    f"DAS-free teacher checkpoint (global_dim={got_gdim}) requires --delta-das-ckpt"
                )
            if bool(ck.get("use_das_globals", False)):
                raise ValueError("Teacher checkpoint has use_das_globals=True despite global_dim=6")
            teacher_das_enc = "none"
        elif got_gdim in (tp.DAS_SCALAR_GLOBAL_DIM, tp.DAS_GLOBAL_DIM):
            if not bool(ck.get("use_das_globals", False)):
                raise ValueError(f"Teacher checkpoint use_das_globals mismatch for global_dim={got_gdim}")
            teacher_das_enc = tp.das_encoding_for_global_dim(got_gdim)
        else:
            raise ValueError(
                f"Teacher checkpoint global_dim={got_gdim} != expected {tp.BASE_GLOBAL_DIM}, "
                f"{tp.DAS_SCALAR_GLOBAL_DIM}, or {tp.DAS_GLOBAL_DIM}"
            )
        if ck.get("das_encoding") is not None and str(ck["das_encoding"]) != teacher_das_enc:
            raise ValueError(
                f"Teacher checkpoint das_encoding={ck['das_encoding']!r} inconsistent with global_dim={got_gdim}"
            )
    else:
        if bool(ck.get("use_das_globals", False)):
            raise ValueError(f"Teacher checkpoint use_das_globals mismatch for input_speed={inp_spd!r}")
        if got_gdim != tp.BASE_GLOBAL_DIM:
            raise ValueError(f"Teacher checkpoint global_dim={got_gdim} != expected {tp.BASE_GLOBAL_DIM}")
        teacher_das_enc = "none"
    if bool(ck.get("stationary", False)) != is_stat:
        raise ValueError(f"Teacher checkpoint stationary={ck.get('stationary', False)!r} != CLI stationary={is_stat!r}")
    checks = [
        ("model_size", args.teacher_model_size),
        ("max_lines", eff_max_lines),
        ("start_level", args.start_level),
        ("fixed_level", bool(args.fixed_level)),
        ("num_bins", args.num_bins),
    ]
    for k, exp in checks:
        if ck[k] != exp:
            raise ValueError(f"Teacher checkpoint {k}={ck[k]!r} != expected {exp!r}")
    raw_ck_bl = ck.get("base_lines", 0)
    if raw_ck_bl is None:
        raise ValueError("Teacher checkpoint has invalid base_lines=None")
    if int(raw_ck_bl) != base_lines:
        raise ValueError(f"Teacher checkpoint base_lines={raw_ck_bl!r} != expected {base_lines!r}")
    ck_rem_h = 0 if is_stat else tp.resolve_rem_horizon(int(ck["max_lines"]), ck.get("rem_horizon"))
    if ck_rem_h != eff_rem_horizon:
        raise ValueError(f"Teacher checkpoint rem_horizon={ck_rem_h} != expected {eff_rem_horizon}")
    cli_seam = str(getattr(args, "seam_ckpt", "")).strip()
    ck_seam = str(ck.get("seam_ckpt") or "").strip()
    if cli_seam and ck_seam and Path(ck_seam).expanduser().resolve() != Path(cli_seam).expanduser().resolve():
        raise ValueError(f"Teacher checkpoint seam_ckpt={ck_seam!r} != CLI --seam-ckpt={cli_seam!r}")
    for k, exp in (("v_min", expected_vmin), ("v_max", expected_vmax)):
        got = ck.get(k)
        if got is not None and abs(float(got) - float(exp)) > 1e-3:
            raise ValueError(f"Teacher checkpoint {k}={got} != expected {exp}")
    state_key = "ema_state_dict" if args.weights_kind == "ema" else "state_dict"
    if state_key not in ck:
        raise KeyError(f"Teacher checkpoint missing requested {state_key!r} (available keys: {sorted(ck.keys())})")
    tp.validate_hlgauss_edges_match(ck[state_key], expected_vmin, expected_vmax, "Teacher checkpoint")
    return state_key


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Harvest exact 7-head 2-ply Bellman + MC + sibling data.")
    p.add_argument("--teacher-ckpt", type=str, required=True)
    p.add_argument("--teacher-model-size", type=str, required=True, choices=tp.VALID_MODEL_SIZES)
    p.add_argument("--weights-kind", type=str, default="ema", choices=("ema", "online"))
    p.add_argument("--out-path", type=str, required=True)
    p.add_argument("--clean-games", type=int, default=450)
    p.add_argument("--danger-games", type=int, default=150)
    p.add_argument("--batch-games", type=int, default=150)
    p.add_argument("--k1", type=int, default=5)
    p.add_argument("--start-level", type=int, default=19)
    lvl_grp = p.add_mutually_exclusive_group(required=True)
    lvl_grp.add_argument("--fixed-level", dest="fixed_level", action="store_true")
    lvl_grp.add_argument("--no-fixed-level", dest="fixed_level", action="store_false")
    p.add_argument(
        "--base-lines",
        type=int,
        default=0,
        help="Authentic NES line offset (0, or 130 with --start-level 19 --no-fixed-level for 18-start L19->29)",
    )
    p.add_argument("--start-pool-npz", type=str, default="", help="Optional .npz start pool (rows, lines, prev_piece)")
    p.add_argument("--start-pool-frac", type=float, default=0.0, help="Fraction of clean/danger games started from pool")
    p.add_argument("--max-lines", type=int, required=True)
    p.add_argument("--input-speed", type=str, default="10hz", choices=("10hz", "das_qt", "das_qt_rt18"))
    p.add_argument("--ply2-mode", type=str, default="rt18", choices=("rt18", "nnb"),
                   help="Ply-2 expansion mode for das_qt_rt18 ('rt18' exact RT plans or 'nnb' fast NNB moves)")
    p.add_argument("--max-record-cands", type=int, default=0,
                   help="Cap stored candidates per decision for das_qt_rt18 (0 -> max(k1, 12) if k1>0 else 16)")
    p.add_argument("--delta-das-ckpt", type=str, default="",
                   help="Frozen DeltaDasNet checkpoint to wrap DAS-free (global_dim=6) or embedded teacher via FactorizedDasModel")
    p.add_argument("--allow-cross-speed-teacher", action="store_true",
                   help="Explicit opt-in to harvest cross-speed between das_qt and das_qt_rt18 teacher checkpoints")
    p.add_argument("--allow-cross-speed-delta-das", action="store_true",
                   help="Explicit opt-in to pair a cross-speed DeltaDasNet (das_qt <-> das_qt_rt18) during harvesting")
    p.add_argument("--fp16-trunk", action="store_true", help="Run teacher trunk in fp16 on MPS/CUDA")
    p.add_argument("--save-low-das-npz", type=str, default="",
                   help="Optional .npz path capturing real gameplay d<15 boards encountered during 2-ply harvest")
    p.add_argument("--low-das-capacity", type=int, default=50000)
    p.add_argument("--stationary", action="store_true", help="Uncapped stationary regime (requires --fixed-level --base-lines 0 --max-lines 0)")
    p.add_argument("--hl-v-min", type=float, default=None, help="Override HL-Gauss lower bound (e.g. stationary L29 checkpoints)")
    p.add_argument("--hl-v-max", type=float, default=None, help="Override HL-Gauss upper bound (e.g. stationary L29 checkpoints)")
    p.add_argument("--rem-horizon", type=int, default=0, help="Remaining-lines feature horizon (0 -> max_lines; 230 for L18 full-game rem)")
    p.add_argument("--seam-ckpt", type=str, default="", help="Optional frozen continuation seam-payout checkpoint")
    p.add_argument("--max-pieces", type=int, default=1000)
    p.add_argument("--num-bins", type=int, required=True)
    p.add_argument("--max-infer-batch", type=int, default=6144)
    p.add_argument("--max-parents-chunk", type=int, default=1024)
    p.add_argument("--danger-burst-max-start", type=int, default=0, help="Max piece index to start a danger burst (0 -> auto)")
    p.add_argument("--danger-burst-prob", type=float, default=0.65, help="Probability a danger game triggers a burst")
    p.add_argument("--danger-tau-min", type=float, default=0.08)
    p.add_argument("--danger-tau-max", type=float, default=0.40)
    p.add_argument("--danger-burst-styles", type=str, default="3style", choices=("2style", "3style"),
                   help="Danger burst scheduler: unified 3style OrganicBurstTracker (default) or legacy 2style")
    p.add_argument("--danger-clean-frac", type=float, default=0.45,
                   help="3style share of Clean Up-Stack bursts")
    p.add_argument("--danger-height-frac", type=float, default=0.35,
                   help="3style share of Clean Height-Push bursts (remainder is Uniform-Random)")
    p.add_argument("--danger-clean-burst-frac", type=float, default=0.0, help="Legacy 2style share of danger bursts using Clean Height-Push")
    p.add_argument("--danger-burst-min-len", type=int, default=2)
    p.add_argument("--danger-burst-max-len", type=int, default=5)
    p.add_argument("--extra-rand-prob", type=float, default=0.0,
                   help="Prob per decision (cnt > k1) of adding 1 uniformly random remaining candidate in the (k1+1)-th slot; shares slot with --include-burst-cand")
    p.add_argument("--include-burst-cand", action="store_true",
                   help="Include the chosen danger-burst move in the (k1+1)-th supervised slot when outside top-k1")
    p.add_argument("--seed", type=int, default=120001)
    p.add_argument("--overwrite", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    validate_harvest_args(args)
    out_path = Path(args.out_path).expanduser().resolve()
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists (pass --overwrite to replace): {out_path}")
    save_ld_raw = str(getattr(args, "save_low_das_npz", "") or "").strip()
    save_ld_path = Path(save_ld_raw).expanduser().resolve() if save_ld_raw else None
    if save_ld_path is not None and save_ld_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"--save-low-das-npz output already exists (pass --overwrite to replace): {save_ld_path}"
        )

    is_stat = bool(args.stationary)
    inp_spd = str(args.input_speed)
    use_das = tp.is_das_input_speed(inp_spd)
    eff_max_lines = 0 if is_stat else int(args.max_lines)
    start_pool_data: tuple[Any, ...] | None = None
    pool_path_str = ""
    if args.start_pool_frac > 0.0:
        pool_path = Path(str(args.start_pool_npz).strip()).expanduser().resolve()
        if pool_path == out_path:
            raise ValueError(f"Refusing to overwrite --start-pool-npz with --out-path ({out_path})")
        if use_das:
            start_pool_data = tp.load_and_validate_start_pool_das(
                pool_path, eff_max_lines, stationary=is_stat
            )
        else:
            start_pool_data = tp.load_and_validate_start_pool(
                pool_path, eff_max_lines, stationary=is_stat
            )
        pool_path_str = str(pool_path)

    ckpt_path = Path(args.teacher_ckpt).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")
    if ckpt_path == out_path:
        raise ValueError(f"Refusing to overwrite --teacher-ckpt with --out-path ({out_path})")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if bool(getattr(args, "fp16_trunk", False)) and device.type not in ("mps", "cuda"):
        raise ValueError(f"--fp16-trunk requires MPS or CUDA device (got {device})")
    fe = tp.BoardFeatureExtractor().to(device)
    seam_eval: tp.SeamPayoutEvaluator | None = None
    seam_max_teq = 0.0
    seam_ckpt_str = str(args.seam_ckpt).strip()
    if seam_ckpt_str:
        seam_p = Path(seam_ckpt_str).expanduser().resolve()
        if seam_p == out_path:
            raise ValueError(f"Refusing to overwrite --seam-ckpt with --out-path ({out_path})")
        seam_eval = tp.SeamPayoutEvaluator(
            seam_p, fe, device, max_batch=args.max_infer_batch, use_bf16=False
        )
        seam_eval.validate_caller_regime(
            args.start_level,
            bool(args.fixed_level),
            int(args.base_lines),
            eff_max_lines,
            caller_input_speed=inp_spd,
            caller_use_das=use_das,
            caller_name="harvest_2ply_7head",
        )
        seam_max_teq = seam_eval.seam_max_teq_in_units(tp.score_unit_for_level(args.start_level))
    eff_rem_horizon = 0 if is_stat else tp.resolve_rem_horizon(eff_max_lines, int(args.rem_horizon))

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_key = validate_teacher_ckpt(ck, args, seam_max_teq=seam_max_teq)

    stop_signum = 0

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_signum
        stop_signum = signum
        signal.signal(signum, signal.SIG_DFL)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    lib = tp.load_env_lib()
    got_gdim = int(ck.get("global_dim") or tp.BASE_GLOBAL_DIM)
    teacher_das_enc = tp.das_encoding_for_global_dim(got_gdim) if use_das else "none"
    teacher_use_das = use_das and (teacher_das_enc != "none")
    base_model = tp.build_tabula_rasa_model(
        args.teacher_model_size,
        eff_max_lines,
        args.num_bins,
        start_level=args.start_level,
        fixed_level=bool(args.fixed_level),
        base_lines=int(args.base_lines),
        value_mode="next_piece",
        seam_max_teq=seam_max_teq,
        use_das_globals=teacher_use_das,
        das_encoding=teacher_das_enc,
        stationary=is_stat,
        hl_v_min=args.hl_v_min,
        hl_v_max=args.hl_v_max,
    ).to(device)
    base_model.load_state_dict(ck[state_key])
    base_model.eval()

    model: Any = base_model
    dd_raw = str(getattr(args, "delta_das_ckpt", "") or "").strip()
    dd_path: Path | None = None
    if dd_raw:
        dd_path = Path(dd_raw).expanduser().resolve()
        if dd_path == out_path:
            raise ValueError(f"Refusing to overwrite --delta-das-ckpt with --out-path ({out_path})")
        model, _dd_ck = dd.load_and_wrap_delta_das(
            base_model,
            dd_path,
            {
                "input_speed": inp_spd,
                "max_lines": eff_max_lines,
                "rem_horizon": eff_rem_horizon,
                "start_level": int(args.start_level),
                "fixed_level": bool(args.fixed_level),
                "base_lines": int(args.base_lines),
                "stationary": is_stat,
                "seam_max_teq": seam_max_teq,
            },
            device,
            allow_cross_speed=bool(getattr(args, "allow_cross_speed_delta_das", False)),
        )
    if bool(getattr(args, "fp16_trunk", False)):
        model.enable_fp16_trunk_inference()

    if save_ld_path is not None:
        protected = [out_path, ckpt_path]
        if dd_path is not None:
            protected.append(dd_path)
        if seam_eval is not None:
            protected.append(seam_eval.ckpt_path)
        if pool_path_str:
            protected.append(Path(pool_path_str))
        if save_ld_path in protected:
            raise ValueError(f"--save-low-das-npz collides with another input/output path: {save_ld_path}")
    low_das_buf = (
        tp.LowDasBoardBuffer(int(getattr(args, "low_das_capacity", 50000)))
        if save_ld_path is not None
        else None
    )

    print(
        f"[harvest] teacher={ckpt_path} ({args.teacher_model_size}, {state_key}) "
        f"spd={inp_spd}" + (f"({args.ply2_mode})" if tp.is_rt18_input_speed(inp_spd) else "") + " "
        f"clean={args.clean_games} danger={args.danger_games} batch={args.batch_games} "
        f"k1={args.k1} fp16={int(bool(getattr(args, 'fp16_trunk', False)))} "
        f"extra_rand={args.extra_rand_prob:.2f} burst_cand={int(bool(args.include_burst_cand))} "
        f"base_lines={args.base_lines} rem_h={eff_rem_horizon} "
        + (f"seam={seam_eval.ckpt_path.parent.name}/{seam_eval.ckpt_path.name} " if seam_eval is not None else "")
        + f"pool={start_pool_data[0].shape[0] if start_pool_data is not None else 0}@{args.start_pool_frac:.2f} "
        f"seed={args.seed} -> {out_path}",
        flush=True,
    )
    payload, meta = harvest_2ply_7head(
        lib, model, fe,
        clean_games=args.clean_games,
        danger_games=args.danger_games,
        batch_games=args.batch_games,
        k1=args.k1,
        max_lines=eff_max_lines,
        max_pieces=args.max_pieces,
        start_level=args.start_level,
        fixed_level=bool(args.fixed_level),
        value_mode="next_piece",
        seed=args.seed,
        device=device,
        max_batch=args.max_infer_batch,
        use_bf16=False,
        max_parents_chunk=args.max_parents_chunk,
        base_lines=int(args.base_lines),
        input_speed=inp_spd,
        stationary=is_stat,
        seam_eval=seam_eval,
        rem_horizon=eff_rem_horizon,
        start_pool_data=start_pool_data,
        start_pool_frac=float(args.start_pool_frac),
        danger_tau_min=float(args.danger_tau_min),
        danger_tau_max=float(args.danger_tau_max),
        danger_burst_prob=float(args.danger_burst_prob),
        danger_burst_max_start=int(args.danger_burst_max_start),
        danger_burst_min_len=int(args.danger_burst_min_len),
        danger_burst_max_len=int(args.danger_burst_max_len),
        danger_clean_burst_frac=float(args.danger_clean_burst_frac),
        danger_burst_styles=str(args.danger_burst_styles),
        danger_clean_frac=float(args.danger_clean_frac),
        danger_height_frac=float(args.danger_height_frac),
        extra_rand_prob=float(args.extra_rand_prob),
        include_burst_cand=bool(args.include_burst_cand),
        ply2_mode=str(getattr(args, "ply2_mode", "rt18")),
        max_record_cands=int(getattr(args, "max_record_cands", 0)),
        low_das_buf=low_das_buf,
        stop_check=lambda: stop_signum != 0,
    )
    meta["teacher_ckpt"] = str(ckpt_path)
    meta["teacher_model_size"] = args.teacher_model_size
    meta["teacher_target_well"] = ck.get("target_well")
    meta["weights_kind"] = state_key
    meta["input_speed"] = inp_spd
    meta["ply2_mode"] = str(getattr(args, "ply2_mode", "rt18")) if tp.is_rt18_input_speed(inp_spd) else None
    meta["delta_das_ckpt"] = str(dd_path) if dd_path is not None else ""
    meta["fp16_trunk"] = bool(getattr(args, "fp16_trunk", False))
    meta["use_das_globals"] = use_das
    meta["stationary"] = is_stat
    meta["start_pool_npz"] = pool_path_str
    if low_das_buf is not None and save_ld_path is not None:
        low_das_buf.save_npz(save_ld_path)
        meta["low_das_saved_npz"] = str(save_ld_path)
        meta["low_das_saved_count"] = int(low_das_buf.size)
        meta["low_das_total_seen"] = int(low_das_buf.total_added)
        print(
            f"[harvest] Saved {low_das_buf.size:,} real low-DAS boards "
            f"(seen={low_das_buf.total_added:,}) -> {save_ld_path}",
            flush=True,
        )
    save_harvest_atomic(out_path, payload, meta)
    print(f"[harvest] Saved {out_path} ({out_path.stat().st_size / (1024*1024):.1f} MB)", flush=True)
    print(json.dumps(meta, indent=2), flush=True)
    if stop_signum != 0:
        raise SystemExit(128 + stop_signum)


if __name__ == "__main__":
    main()
