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
import deep_search as ds  # noqa: E402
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
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, np.ndarray, np.ndarray]]]:
    """Evaluates 2ply_k5 and returns (q1_all, q2_masked, per_game_records).

    Each item in `per_game_records` is `(game_idx, cand_global_indices, v7_targets)` for all
    active games with >= 1 legal move:
      - `cand_global_indices`: (K_g,) int32 global indices of the kept top-k1 candidates
        (sorted descending by q2_val).
      - `v7_targets`: (K_g, 7) float32 exact 2-ply Bellman next-piece values in [0, v_max].
        Terminal ply-1 candidates have exact `v7 = 0.0`.
    """
    ds.bind_deep_search_lib(lib)
    if value_mode != "next_piece":
        raise ValueError(f"7-head harvest requires value_mode='next_piece', got {value_mode!r}")
    if total == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), []

    v_max = float(model.head.v_max)
    q1 = ds.eval_candidates_q_dedup(
        lib, model, fe,
        env.rows[:total], env.piece[:total], env.lines[:total], env.level[:total],
        env.reward[:total], env.terminal[:total], env.hit_line_cap[:total],
        max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
        use_bf16=use_bf16, value_mode=value_mode, dedup=dedup, stats=stats, ply_idx=0,
    )

    counts = env.offsets[1:] - env.offsets[:-1]
    act_games = np.flatnonzero(counts >= 1)
    multi_games = np.flatnonzero(counts >= 2)
    stats.moves_total += int(multi_games.size)
    stats.deep_moves_triggered += int(multi_games.size)

    term1 = env.terminal[:total]
    hit1 = env.hit_line_cap[:total]
    r1_teq = env.reward[:total] * np.float32(1.0 / score_unit)

    game_cands: list[tuple[int, np.ndarray]] = []
    nt_global_list: list[int] = []
    nt_pos_map: dict[int, int] = {}

    for g in act_games:
        st = int(env.offsets[g])
        en = int(env.offsets[g + 1])
        cnt = en - st
        if k1 <= 0 or cnt <= k1:
            cands = np.arange(st, en, dtype=np.int32)
        else:
            rel = np.argpartition(q1[st:en], -k1)[-k1:]
            best_rel = int(np.argmax(q1[st:en]))
            if best_rel not in rel:
                worst_pos = int(np.argmin(q1[st + rel]))
                rel[worst_pos] = best_rel
            cands = (st + rel).astype(np.int32)
        game_cands.append((int(g), cands))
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
        par_r_teq = r1_teq[nt_arr]

        for cs in range(0, n_nt, max_parents_chunk):
            ce = min(n_nt, cs + max_parents_chunk)
            slot_off, c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit = ds._expand_boards_all7_np(
                lib,
                par_rows[cs:ce],
                par_lines[cs:ce],
                par_level[cs:ce],
                max_lines=max_lines,
                start_level=start_level,
                fixed_level=fixed_level,
            )
            q_child = ds.eval_candidates_q_dedup(
                lib, model, fe,
                c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit,
                max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
                use_bf16=use_bf16, value_mode=value_mode, dedup=dedup, stats=stats, ply_idx=1,
            )
            v7_chunk = _reduce_per_piece_max_np(slot_off, q_child, ce - cs, v_max)
            v7_nt[cs:ce] = v7_chunk
            q2_nt[cs:ce] = ds._reduce_expectimax_np(
                lib, par_piece[cs:ce], par_r_teq[cs:ce], slot_off, q_child
            )

    q2_masked = np.full(total, np.float32(tp.MASKED_Q_SENTINEL), dtype=np.float32)
    records: list[tuple[int, np.ndarray, np.ndarray]] = []
    for g, cands in game_cands:
        k_g = int(cands.size)
        v7_g = np.zeros((k_g, tp.NUM_PIECES), dtype=np.float32)
        q2_g = np.empty(k_g, dtype=np.float32)
        for j, c_idx in enumerate(cands):
            ci = int(c_idx)
            if term1[ci] != 0:
                q_t = float(r1_teq[ci]) + (float(tp.DEAD_SPAWN_TIEBREAK) if hit1[ci] == 0 else 0.0)
                q2_g[j] = np.float32(q_t)
            else:
                pos = nt_pos_map[ci]
                v7_g[j] = v7_nt[pos]
                q2_g[j] = q2_nt[pos]
        q2_masked[cands] = q2_g
        order = np.argsort(-q2_g, kind="stable")
        records.append((g, cands[order], v7_g[order]))

    return q1, q2_masked, records


def _select_danger_moves(
    env: tp.CppBatchEnv,
    q1: np.ndarray,
    q2_masked: np.ndarray,
    taus: np.ndarray,
    in_burst: np.ndarray,
    k1: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Selects exploratory moves (LOCAL per-game indices in [0, cnt-1]) for danger games."""
    chosen_raw, _ = env.select_boltzmann(q2_masked, taus, 0.05, 0.45, top_k=max(2, k1))
    chosen = chosen_raw.copy()
    burst_games = np.flatnonzero(in_burst)
    for g in burst_games:
        st = int(env.offsets[g])
        en = int(env.offsets[g + 1])
        cnt = en - st
        if cnt <= 1:
            continue
        q_slice = q1[st:en].astype(np.float64)
        top_n = min(cnt, 10)
        rel = np.argpartition(q_slice, -top_n)[-top_n:]
        logits = (q_slice[rel] - np.max(q_slice[rel])) / 0.65
        probs = np.exp(np.clip(logits, -30.0, 0.0))
        probs /= probs.sum()
        pick_rel = int(rng.choice(rel, p=probs))
        # env.step expects LOCAL per-game index in [0, cnt - 1]
        chosen[g] = pick_rel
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
    danger_tau_min: float = 0.08,
    danger_tau_max: float = 0.40,
    danger_burst_prob: float = 0.65,
    danger_burst_min_start: int = 8,
    danger_burst_min_len: int = 2,
    danger_burst_max_len: int = 5,
    stop_check: Callable[[], bool] | None = None,
    log_prefix: str = "[harvest]",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Harvests `clean_games` + `danger_games` exact 7-head 2-ply trajectories."""
    ds.bind_deep_search_lib(lib)
    score_unit = tp.score_unit_for_level(start_level)
    v_max = float(model.head.v_max)
    rng = np.random.default_rng(seed + 777)
    stats = ds.SearchStats()
    t0 = time.time()

    # Compact per-batch chunk lists (4 batches instead of 150k tiny arrays)
    batch_payloads: list[dict[str, np.ndarray]] = []
    clean_summaries: list[tp.EpisodeSummary] = []
    danger_summaries: list[tp.EpisodeSummary] = []

    next_game_id = 0
    interrupted = False
    model.eval()

    def _run_phase(n_games: int, is_clean: bool, phase_seed: int) -> None:
        nonlocal next_game_id, interrupted
        if n_games <= 0 or interrupted:
            return
        n_batches = (n_games + batch_games - 1) // batch_games
        burst_hi = min(110, max(danger_burst_min_start + 2, max_pieces // 2))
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

            if is_clean:
                taus = np.zeros(cur_n, dtype=np.float32)
                burst_starts = np.full(cur_n, 999999, dtype=np.int32)
                burst_ends = np.full(cur_n, -1, dtype=np.int32)
            else:
                u = np.linspace(0.0, 1.0, cur_n, dtype=np.float64)
                rng.shuffle(u)
                taus = (danger_tau_min * (danger_tau_max / danger_tau_min) ** u).astype(np.float32)
                has_burst = rng.random(cur_n) < danger_burst_prob
                burst_starts = np.where(
                    has_burst,
                    rng.integers(danger_burst_min_start, burst_hi, size=cur_n),
                    999999,
                ).astype(np.int32)
                burst_lens = rng.integers(danger_burst_min_len, danger_burst_max_len + 1, size=cur_n)
                burst_ends = np.where(has_burst, burst_starts + burst_lens, -1).astype(np.int32)

            step_num = np.zeros(cur_n, dtype=np.int32)
            b_seed = phase_seed + b_idx * 10007
            batch_aborted = False
            with tp.CppBatchEnv(
                lib, cur_n, max_lines, max_pieces, seed_frac=0.0, seed=b_seed,
                start_level=start_level, fixed_level=fixed_level,
            ) as env:
                while not np.all(slot_done):
                    if stop_check is not None and stop_check():
                        interrupted = True
                        batch_aborted = True
                        break
                    total = env.expand()
                    if total == 0:
                        break
                    q1, q2_masked, recs = compute_2ply_k5_with_7head(
                        lib, env, total, model, fe,
                        k1=k1, max_lines=max_lines, start_level=start_level,
                        fixed_level=fixed_level, score_unit=score_unit,
                        device=device, max_batch=max_batch, use_bf16=use_bf16,
                        value_mode=value_mode, dedup=True,
                        max_parents_chunk=max_parents_chunk, stats=stats,
                    )
                    if is_clean:
                        chosen, _ = env.select_boltzmann(q2_masked, taus, 0.03, 0.40, top_k=max(2, k1))
                    else:
                        in_burst = (step_num >= burst_starts) & (step_num < burst_ends)
                        chosen = _select_danger_moves(env, q1, q2_masked, taus, in_burst, k1, rng)

                    for g, cands, v7_g in recs:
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
                        if slot_steps[g]:
                            slot_steps[g][-1]["next_piece_spawned"] = prev_p

                        q1_g = q1[cands].astype(np.float32, copy=True)
                        q2_g = q2_masked[cands].astype(np.float32, copy=True)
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
                        slot_steps[g].append({
                            "rows": env.rows[cands].copy(),
                            "lines": env.lines[cands].astype(np.int16, copy=True),
                            "level": env.level[cands].astype(np.uint8, copy=True),
                            "v7": v7_g.copy(),
                            "is_chosen": is_ch,
                            "imm_teq": (env.reward[cands] * np.float32(1.0 / score_unit)).copy(),
                            "term": env.terminal[cands].astype(np.uint8, copy=True),
                            "hit_cap": env.hit_line_cap[cands].astype(np.uint8, copy=True),
                            "q2": q2_g,
                            "q1": q1_g,
                            "prev_piece": prev_p,
                            "disagreed": disagreed,
                            "chosen_imm_teq": ch_imm,
                            "chosen_term": ch_term,
                            "chosen_hit_cap": ch_hit_cap,
                            "next_piece_spawned": -1,
                        })
                        step_num[g] += 1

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
                if is_clean:
                    clean_summaries.append(cs)
                else:
                    danger_summaries.append(cs)
                steps = slot_steps[g]
                if not steps:
                    continue
                gid = batch_base_gid + g
                hit_line_cap = bool(cs.hitLineCap)
                topped_out = bool(cs.toppedOut)
                hit_piece_cap = (not hit_line_cap) and (not topped_out)

                # Attach exact spawned lethal piece for topped-out games (eliminates upward MC censoring)
                if topped_out and 0 <= int(cs.nextPiece) < tp.NUM_PIECES:
                    steps[-1]["next_piece_spawned"] = int(cs.nextPiece)

                T = len(steps)
                rem_after = np.zeros(T, dtype=np.float32)
                running = 0.0
                for t in range(T - 1, -1, -1):
                    rem_after[t] = np.float32(min(running, v_max))
                    running += float(steps[t]["chosen_imm_teq"])

                # Exact realized-return conservation check on every completed non-capped game
                if is_clean and (not hit_piece_cap):
                    expected_tot = float(cs.score) / float(score_unit)
                    if abs(running - expected_tot) > 1e-2:
                        raise RuntimeError(
                            f"Score conservation mismatch on game {gid}: sum(imm)={running:.4f} vs cs.score={expected_tot:.4f}"
                        )

                for t, st_rec in enumerate(steps):
                    k_g = int(st_rec["rows"].shape[0])
                    b_rows_l.append(st_rec["rows"])
                    b_lines_l.append(st_rec["lines"])
                    b_level_l.append(st_rec["level"])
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
                    d_q2_l.append(st_rec["q2"])
                    d_q1_l.append(st_rec["q1"])

                    d_cnt_l.append(k_g)
                    d_gid_l.append(gid)
                    d_clean_l.append(1 if is_clean else 0)
                    d_prev_l.append(st_rec["prev_piece"])
                    d_dis_l.append(st_rec["disagreed"])

            if b_rows_l:
                batch_payloads.append({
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
                    "d_q2": np.concatenate(d_q2_l, axis=0),
                    "d_q1": np.concatenate(d_q1_l, axis=0),
                    "d_counts": np.asarray(d_cnt_l, dtype=np.int32),
                    "d_game_id": np.asarray(d_gid_l, dtype=np.int32),
                    "d_is_clean": np.asarray(d_clean_l, dtype=np.uint8),
                    "d_prev_piece": np.asarray(d_prev_l, dtype=np.uint8),
                    "d_disagreed": np.asarray(d_dis_l, dtype=np.uint8),
                })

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
        "d_q2", "d_q1", "d_game_id", "d_is_clean", "d_prev_piece", "d_disagreed",
    )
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
    elapsed = time.time() - t0

    def _summarize_games(sums: list[tp.EpisodeSummary]) -> dict[str, Any]:
        if not sums:
            return {"games": 0}
        sc = np.array([s.score for s in sums], dtype=np.float64)
        tot_s = sum(int(s.singles) for s in sums)
        tot_d = sum(int(s.doubles) for s in sums)
        tot_t = sum(int(s.triples) for s in sums)
        tot_tet = sum(int(s.tetrises) for s in sums)
        tot_lc = max(1, tot_s + 2 * tot_d + 3 * tot_t + 4 * tot_tet)
        return {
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

    meta: dict[str, Any] = {
        "clean_games_requested": clean_games,
        "danger_games_requested": danger_games,
        "clean_games_completed": len(clean_summaries),
        "danger_games_completed": len(danger_summaries),
        "interrupted": interrupted,
        "batch_games": batch_games,
        "k1": k1,
        "max_lines": max_lines,
        "start_level": start_level,
        "fixed_level": fixed_level,
        "value_mode": value_mode,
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
        "v7_zero_head_pct": round(100.0 * float((v7 <= 1e-6).mean()), 2),
        "v7_all_zero_board_pct": round(100.0 * float((v7.max(axis=1) <= 1e-6).mean()), 2),
        "v7_mean": round(float(v7.mean()), 4),
        "clean_stats": _summarize_games(clean_summaries),
        "danger_stats": _summarize_games(danger_summaries),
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


def validate_harvest_args(args: argparse.Namespace) -> None:
    if args.clean_games < 0 or args.danger_games < 0 or (args.clean_games + args.danger_games) <= 0:
        raise ValueError("clean_games + danger_games must be > 0 and both >= 0")
    if args.batch_games <= 0:
        raise ValueError(f"--batch-games must be > 0, got {args.batch_games}")
    if args.k1 < 2:
        raise ValueError(f"--k1 must be >= 2, got {args.k1}")
    if args.start_level not in (18, 19, 29):
        raise ValueError(f"--start-level must be 18, 19, or 29, got {args.start_level}")
    if args.max_lines <= 0 or args.max_pieces <= 0 or args.num_bins < 16:
        raise ValueError("Invalid max_lines / max_pieces / num_bins")
    if args.max_infer_batch <= 0 or args.max_parents_chunk <= 0:
        raise ValueError("--max-infer-batch and --max-parents-chunk must be > 0")
    if not (0 <= args.seed < (1 << 63)):
        raise ValueError(f"--seed must be in [0, 2^63), got {args.seed}")
    if args.value_mode != "next_piece":
        raise ValueError(f"7-head harvest requires --value-mode next_piece, got {args.value_mode!r}")


def validate_teacher_ckpt(ck: dict[str, Any], args: argparse.Namespace) -> str:
    expected_vmin, expected_vmax = tp.compute_hlgauss_bounds(
        args.max_lines, args.num_bins,
        start_level=args.start_level, fixed_level=bool(args.fixed_level), value_mode=args.value_mode,
    )
    for k in ("model_size", "max_lines", "num_bins", "start_level", "fixed_level"):
        if k not in ck or ck[k] is None:
            raise ValueError(f"Teacher checkpoint missing required metadata key {k!r}")
    got_vm = ck.get("value_mode", "prev_piece")
    if got_vm != args.value_mode:
        raise ValueError(f"Teacher checkpoint value_mode={got_vm!r} != expected {args.value_mode!r}")
    checks = [
        ("model_size", args.teacher_model_size),
        ("max_lines", args.max_lines),
        ("start_level", args.start_level),
        ("fixed_level", bool(args.fixed_level)),
        ("num_bins", args.num_bins),
    ]
    for k, exp in checks:
        if ck[k] != exp:
            raise ValueError(f"Teacher checkpoint {k}={ck[k]!r} != expected {exp!r}")
    for k, exp in (("v_min", expected_vmin), ("v_max", expected_vmax)):
        got = ck.get(k)
        if got is not None and abs(float(got) - float(exp)) > 1e-3:
            raise ValueError(f"Teacher checkpoint {k}={got} != expected {exp}")
    state_key = "ema_state_dict" if args.weights_kind == "ema" else "state_dict"
    if state_key not in ck:
        raise KeyError(f"Teacher checkpoint missing requested {state_key!r} (available keys: {sorted(ck.keys())})")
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
    lvl_grp = p.add_mutually_exclusive_group()
    lvl_grp.add_argument("--fixed-level", dest="fixed_level", action="store_true", default=True)
    lvl_grp.add_argument("--no-fixed-level", dest="fixed_level", action="store_false")
    p.add_argument("--max-lines", type=int, default=100)
    p.add_argument("--max-pieces", type=int, default=1000)
    p.add_argument("--num-bins", type=int, default=160)
    p.add_argument("--value-mode", type=str, default="next_piece", choices=("next_piece",))
    p.add_argument("--max-infer-batch", type=int, default=6144)
    p.add_argument("--max-parents-chunk", type=int, default=1024)
    p.add_argument("--seed", type=int, default=120001)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    validate_harvest_args(args)
    out_path = Path(args.out_path).expanduser().resolve()
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists (pass --overwrite to replace): {out_path}")

    ckpt_path = Path(args.teacher_ckpt).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_key = validate_teacher_ckpt(ck, args)

    stop_signum = 0

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_signum
        stop_signum = signum
        signal.signal(signum, signal.SIG_DFL)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = tp.load_env_lib()
    fe = tp.BoardFeatureExtractor().to(device)
    model = tp.build_tabula_rasa_model(
        args.teacher_model_size,
        args.max_lines,
        args.num_bins,
        start_level=args.start_level,
        fixed_level=bool(args.fixed_level),
        value_mode=args.value_mode,
    ).to(device)
    model.load_state_dict(ck[state_key])
    model.eval()

    print(
        f"[harvest] teacher={ckpt_path} ({args.teacher_model_size}, {state_key}) "
        f"clean={args.clean_games} danger={args.danger_games} batch={args.batch_games} "
        f"k1={args.k1} seed={args.seed} -> {out_path}",
        flush=True,
    )
    payload, meta = harvest_2ply_7head(
        lib, model, fe,
        clean_games=args.clean_games,
        danger_games=args.danger_games,
        batch_games=args.batch_games,
        k1=args.k1,
        max_lines=args.max_lines,
        max_pieces=args.max_pieces,
        start_level=args.start_level,
        fixed_level=bool(args.fixed_level),
        value_mode=args.value_mode,
        seed=args.seed,
        device=device,
        max_batch=args.max_infer_batch,
        use_bf16=bool(args.bf16),
        max_parents_chunk=args.max_parents_chunk,
        stop_check=lambda: stop_signum != 0,
    )
    meta["teacher_ckpt"] = str(ckpt_path)
    meta["teacher_model_size"] = args.teacher_model_size
    meta["teacher_target_well"] = ck.get("target_well")
    meta["weights_kind"] = state_key
    save_harvest_atomic(out_path, payload, meta)
    print(f"[harvest] Saved {out_path} ({out_path.stat().st_size / (1024*1024):.1f} MB)", flush=True)
    print(json.dumps(meta, indent=2), flush=True)
    if stop_signum != 0:
        raise SystemExit(128 + stop_signum)


if __name__ == "__main__":
    main()
