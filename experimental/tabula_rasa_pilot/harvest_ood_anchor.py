#!/usr/bin/env python3
"""Harvests a ground-truth multi-rollout K-step OOD anchor buffer via 3-style organic bursts.

Phase A (1-ply): Runs `OrganicBurstTracker` (Clean Up-Stack, Clean Height-Push, Uniform-Random)
uniformly across the full line horizon to collect diverse organic burst-exit boards plus unchosen
immediate dead-spawn (`terminal == 1 & hit_cap == 0`) placements from `env.expand()`.

Phase B (1-ply multi-rollout): Resets `CppBatchEnv` to each unique burst-exit board with
`prev_piece = 0xFF` (opening piece drawn from `NES_STATIONARY_PROB`, ~1/7 per piece) and runs `M`
independent greedy 1-ply rollouts for up to `K` pieces:
  - Top-out within K pieces -> exact ground-truth realized return (zero teacher bootstrap).
  - Line-cap crossing -> exact realized return (+ seam payout if `--seam-ckpt` is active).
  - Survives all K pieces -> exact K-piece realized return + E_q[V_teacher(b_K, q)] on the
    recovered board (Rao-Blackwellized at step K without sampling q_K, preserving exact scale).

Averages rollouts per `(board, first_piece q)` using Welford online moments so exact per-head
sample standard deviation and standard error of the mean are saved and reported alongside
teacher-vs-rollout calibration strata.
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
import harvest_unified_230l as hu  # noqa: E402
import train_pilot as tp  # noqa: E402

_COL_SHIFTS_U16 = np.arange(tp.BOARD_WIDTH - 1, -1, -1, dtype=np.uint16)


def board_height_and_holes(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (max_h, center_h[cols 3..6], holes) for an (N, 20) uint16 board array."""
    if rows.shape[0] == 0:
        e = np.empty(0, dtype=np.int32)
        return e, e, e
    bits = ((rows[:, :, None] >> _COL_SHIFTS_U16[None, None, :]) & np.uint16(1)) != 0
    any_col = bits.any(axis=1)
    first_occ = bits.argmax(axis=1)
    col_h = np.where(any_col, tp.BOARD_ROWS - first_occ, 0)
    mh = col_h.max(axis=1).astype(np.int32)
    ch = col_h[:, 3:7].max(axis=1).astype(np.int32)
    holes = ((~bits) & np.logical_or.accumulate(bits, axis=1)).sum(axis=(1, 2)).astype(np.int32)
    return mh, ch, holes


def _eval_candidates_1ply(
    lib: ctypes.CDLL,
    mode: str,
    models: tuple[tp.ConvRowTransformer, tp.ConvRowTransformer | None],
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
    rem_horizon: int,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    stats: ds.SearchStats,
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    das: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluates 1-ply Q(b', prev_piece) in caller Teq for either unified stitched or single mode."""
    if mode == "unified":
        m18, m19 = models
        assert m19 is not None
        return hu.eval_stitched_candidates_q(
            lib, m18, m19, fe, rows, piece, lines, level, reward_raw, terminal, hit_cap,
            device=device, max_batch=max_batch, use_bf16=use_bf16, stats=stats, ply_idx=0,
            seam_line=hu.SEAM_LINE, max_lines=max_lines,
        )
    m_single = models[0]
    return ds.eval_candidates_q_dedup(
        lib, m_single, fe, rows, piece, lines, level, reward_raw, terminal, hit_cap,
        max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
        use_bf16=use_bf16, value_mode="next_piece", dedup=True, stats=stats, ply_idx=0,
        seam_eval=seam_eval, rem_horizon=rem_horizon, das=das,
    )


def _eval_all7_teacher(
    mode: str,
    models: tuple[tp.ConvRowTransformer, tp.ConvRowTransformer | None],
    fe: tp.BoardFeatureExtractor,
    rows: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    *,
    max_lines: int,
    rem_horizon: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    das: np.ndarray | None = None,
) -> np.ndarray:
    """Returns exact spawn-masked (N, 7) teacher V(b, q) in caller Teq."""
    n = int(rows.shape[0])
    if n == 0:
        return np.empty((0, tp.NUM_PIECES), dtype=np.float32)
    spawn_alive = (
        ((rows[:, 0:1] & tp.NES_SPAWN_ROW0_MASK[None, :]) == 0)
        & ((rows[:, 1:2] & tp.NES_SPAWN_ROW1_MASK[None, :]) == 0)
    )
    if mode == "unified":
        m18, m19 = models
        assert m19 is not None
        out = np.zeros((n, tp.NUM_PIECES), dtype=np.float32)
        idx18 = np.flatnonzero(lines < hu.SEAM_LINE)
        if idx18.size > 0:
            raw18 = tp.infer_all7_values(
                m18, fe, rows[idx18], lines[idx18], level[idx18],
                hu.SEAM_LINE, device, max_batch, use_bf16, rem_horizon=max_lines,
            )
            out[idx18] = np.clip(raw18, 0.0, float(m18.head.v_max))
        idx19 = np.flatnonzero(lines >= hu.SEAM_LINE)
        if idx19.size > 0:
            loc_l = lines[idx19] - np.int32(hu.SEAM_LINE)
            if int(loc_l.min()) < 0 or int(loc_l.max()) >= (max_lines - hu.SEAM_LINE):
                raise ValueError(f"Out-of-range L19 local lines [{int(loc_l.min())}, {int(loc_l.max())}]")
            raw19 = tp.infer_all7_values(
                m19, fe, rows[idx19], loc_l, level[idx19],
                max_lines - hu.SEAM_LINE, device, max_batch, use_bf16, rem_horizon=max_lines - hu.SEAM_LINE,
            )
            out[idx19] = np.clip(raw19, 0.0, float(m19.head.v_max)) * hu.L19_TO_L18_RATIO
        return np.where(spawn_alive, out, np.float32(0.0)).astype(np.float32, copy=False)

    m_single = models[0]
    raw = tp.infer_all7_values(
        m_single, fe, rows, lines, level, max_lines, device, max_batch, use_bf16,
        rem_horizon=rem_horizon, das_u8=das,
    )
    clipped = np.clip(raw, 0.0, float(m_single.head.v_max))
    return np.where(spawn_alive, clipped, np.float32(0.0)).astype(np.float32, copy=False)


def collect_organic_burst_boards(
    lib: ctypes.CDLL,
    mode: str,
    models: tuple[tp.ConvRowTransformer, tp.ConvRowTransformer | None],
    fe: tp.BoardFeatureExtractor,
    *,
    target_burst_boards: int,
    max_dead_cands: int,
    num_games: int,
    max_lines: int,
    max_pieces: int,
    start_level: int,
    fixed_level: bool,
    base_lines: int,
    rem_horizon: int,
    burst_max_start: int,
    burst_clean_frac: float,
    burst_height_frac: float,
    burst_early_frac: float,
    seed: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    input_speed: str = "10hz",
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Phase A: 1-ply self-play with 3-style OrganicBurstTracker to collect unique burst-exit & dead boards."""
    t0 = time.time()
    rng = np.random.default_rng(seed + 101)
    use_das = tp.is_das_input_speed(input_speed)
    score_unit = float(tp.score_unit_for_level(start_level))
    stats = ds.SearchStats()
    # Cover full line horizon (230 lines takes ~575-595 pieces; 2.55x reaches L229 cleanly).
    eff_burst_max_start = int(burst_max_start) if int(burst_max_start) > 0 else max(60, int(round(max_lines * 2.55)))
    tracker = bt.OrganicBurstTracker(
        num_games=num_games,
        max_lines=max_lines,
        max_pieces=max_pieces,
        burst_game_frac=1.0,
        burst_max_start=eff_burst_max_start,
        clean_frac=burst_clean_frac,
        height_frac=burst_height_frac,
        rng=rng,
        early_frac=burst_early_frac,
    )

    burst_rows_l: list[np.ndarray] = []
    burst_lines_l: list[int] = []
    burst_level_l: list[int] = []
    burst_style_l: list[int] = []
    burst_das_l: list[int] = []
    seen_burst: set[tuple[Any, ...]] = set()

    dead_rows_l: list[np.ndarray] = []
    dead_lines_l: list[int] = []
    dead_level_l: list[int] = []
    dead_das_l: list[int] = []
    seen_dead: set[tuple[Any, ...]] = set()
    dead_unique_seen = 0

    zero_t = np.zeros(num_games, dtype=np.float32)
    ep_len = np.zeros(num_games, dtype=np.int32)
    regret_buf = np.zeros(num_games, dtype=np.float32)
    slot_bursted = np.zeros(num_games, dtype=bool)
    episodes_finished = 0
    ticks = 0
    last_hb = time.time()
    interrupted = False

    with tp.CppBatchEnv(
        lib, num_games, max_lines, max_pieces, seed_frac=0.0, seed=seed,
        start_level=start_level, fixed_level=fixed_level, base_lines=base_lines,
        input_speed=input_speed,
    ) as env:
        while len(burst_rows_l) < target_burst_boards:
            if stop_check is not None and stop_check():
                interrupted = True
                break
            total = env.expand()
            if total == 0:
                break
            ticks += 1
            now_t = time.time()
            if now_t - last_hb >= 30.0:
                el = max(now_t - t0, 1e-6)
                print(
                    f"  [anchor phaseA] bursts={len(burst_rows_l)}/{target_burst_boards} "
                    f"dead={len(dead_rows_l)}/{max_dead_cands} eps={episodes_finished} | "
                    f"{el:.0f}s ({stats.uniq_boards_eval / el:,.0f} b/s)",
                    flush=True,
                )
                last_hb = now_t

            offs = env.offsets
            # Exclude already-bursted slots from MPS eval and dead_cand harvesting (zero-MPS fast top-out)
            slot_lens = offs[1:] - offs[:-1]
            eval_cand_mask = np.repeat(~slot_bursted, slot_lens)

            # Uniform reservoir sampling of unique unchosen dead-spawn placements across all Phase A ticks
            # (up to 16 candidates per tick) so both early (L18) and late (L19-L28) regimes are represented.
            if max_dead_cands > 0:
                dead_idx = np.flatnonzero(
                    eval_cand_mask & (env.terminal[:total] != 0) & (env.hit_line_cap[:total] == 0)
                )
                if dead_idx.size > 0:
                    take = min(16, int(dead_idx.size))
                    picked = dead_idx if dead_idx.size <= take else rng.choice(dead_idx, size=take, replace=False)
                    for ci in picked:
                        ci_i = int(ci)
                        r_arr = env.rows[ci_i].copy()
                        ln_i = int(env.lines[ci_i])
                        lv_i = int(env.level[ci_i])
                        ds_i = int(env.das[ci_i]) if use_das else 16
                        key = (r_arr.tobytes(), ln_i, lv_i, ds_i) if use_das else (r_arr.tobytes(), ln_i, lv_i)
                        if key in seen_dead:
                            continue
                        seen_dead.add(key)
                        dead_unique_seen += 1
                        if len(dead_rows_l) < max_dead_cands:
                            dead_rows_l.append(r_arr)
                            dead_lines_l.append(ln_i)
                            dead_level_l.append(lv_i)
                            dead_das_l.append(ds_i)
                        else:
                            j = int(rng.integers(0, dead_unique_seen))
                            if j < max_dead_cands:
                                dead_rows_l[j] = r_arr
                                dead_lines_l[j] = ln_i
                                dead_level_l[j] = lv_i
                                dead_das_l[j] = ds_i

            q1 = np.zeros(total, dtype=np.float32)
            eval_idx = np.flatnonzero(eval_cand_mask)
            if eval_idx.size > 0:
                q1[eval_idx] = _eval_candidates_1ply(
                    lib, mode, models, fe,
                    env.rows[eval_idx], env.piece[eval_idx], env.lines[eval_idx], env.level[eval_idx],
                    env.reward[eval_idx], env.terminal[eval_idx], env.hit_line_cap[eval_idx],
                    max_lines=max_lines, rem_horizon=rem_horizon, score_unit=score_unit,
                    device=device, max_batch=max_batch, use_bf16=use_bf16, stats=stats,
                    seam_eval=seam_eval,
                    das=(env.das[eval_idx] if use_das else None),
                )
            chosen, _ = env.select_boltzmann(q1, zero_t, 0.03, 0.40, top_k=5)
            regret_buf.fill(0.0)
            tracker.apply_overrides(env, ep_len, chosen, regret_buf)

            # Fast zero-MPS top-out for slots that already finished their burst (triggers immediate reset)
            for g in np.flatnonzero(slot_bursted):
                gi = int(g)
                st = int(offs[gi])
                en = int(offs[gi + 1])
                if st >= en:
                    continue
                term_sub = (env.terminal[st:en] != 0) & (env.hit_line_cap[st:en] == 0)
                if np.any(term_sub):
                    chosen[gi] = int(np.flatnonzero(term_sub)[0])
                else:
                    # Prefer stacking up the spawn zone (cols 2..6, mask 0x0F8) for fastest top-out
                    occ = (env.rows[st:en] & np.uint16(0x0F8)) != 0
                    top_row = np.where(occ.any(axis=1), occ.argmax(axis=1), tp.BOARD_ROWS)
                    chosen[gi] = int(np.argmin(top_row))

            # Capture burst-exit board right on the final move of the burst (when ep_len + 1 >= tracker.end)
            in_b_now = regret_buf == np.float32(tp.BURST_REGRET_SENTINEL)
            for g in np.flatnonzero(in_b_now):
                gi = int(g)
                if ep_len[gi] + 1 >= tracker.end[gi]:
                    st = int(offs[gi])
                    en = int(offs[gi + 1])
                    if st < en:
                        ci = st + int(chosen[gi])
                        if env.hit_line_cap[ci] == 0 and env.terminal[ci] == 0:
                            r_arr = env.rows[ci].copy()
                            ln_i = int(env.lines[ci])
                            lv_i = int(env.level[ci])
                            ds_i = int(env.das[ci]) if use_das else 16
                            key = (r_arr.tobytes(), ln_i, lv_i, ds_i) if use_das else (r_arr.tobytes(), ln_i, lv_i)
                            if key not in seen_burst and len(burst_rows_l) < target_burst_boards:
                                seen_burst.add(key)
                                burst_rows_l.append(r_arr)
                                burst_lines_l.append(ln_i)
                                burst_level_l.append(lv_i)
                                burst_style_l.append(int(tracker.style[gi]))
                                burst_das_l.append(ds_i)
                    slot_bursted[gi] = True

            ep_len += 1
            n_done = env.step(chosen, auto_reset=True)
            for i in range(n_done):
                g_done = int(env.summaries[i].gameIdx)
                episodes_finished += 1
                ep_len[g_done] = 0
                slot_bursted[g_done] = False
                tracker.reset_slot(g_done)

            # Safety guard against pathological infinite loops (e.g. tiny max_lines)
            if ticks > max(20000, target_burst_boards * 40):
                break

    burst_pack = {
        "rows": np.stack(burst_rows_l, axis=0) if burst_rows_l else np.empty((0, tp.BOARD_ROWS), dtype=np.uint16),
        "lines": np.asarray(burst_lines_l, dtype=np.int32),
        "level": np.asarray(burst_level_l, dtype=np.int32),
        "style": np.asarray(burst_style_l, dtype=np.uint8),
    }
    dead_pack = {
        "rows": np.stack(dead_rows_l, axis=0) if dead_rows_l else np.empty((0, tp.BOARD_ROWS), dtype=np.uint16),
        "lines": np.asarray(dead_lines_l, dtype=np.int32),
        "level": np.asarray(dead_level_l, dtype=np.int32),
    }
    if use_das:
        burst_pack["das"] = np.asarray(burst_das_l, dtype=np.uint8)
        dead_pack["das"] = np.asarray(dead_das_l, dtype=np.uint8)
    phase_a_el = max(time.time() - t0, 1e-6)
    phase_a_meta = {
        "phase_a_sec": round(phase_a_el, 2),
        "phase_a_ticks": ticks,
        "phase_a_episodes_finished": episodes_finished,
        "phase_a_uniq_boards_eval": stats.uniq_boards_eval,
        "phase_a_uniq_boards_per_sec": round(stats.uniq_boards_eval / phase_a_el, 1),
        "burst_boards_collected": int(burst_pack["rows"].shape[0]),
        "dead_cands_collected": int(dead_pack["rows"].shape[0]),
        "dead_cands_unique_seen": int(dead_unique_seen),
        "dead_cands_l18": int((dead_pack["lines"] < hu.SEAM_LINE).sum()),
        "dead_cands_l19": int((dead_pack["lines"] >= hu.SEAM_LINE).sum()),
        "burst_style_counts": {
            "clean_upstack": int((burst_pack["style"] == 0).sum()),
            "clean_height_push": int((burst_pack["style"] == 1).sum()),
            "uniform_random": int((burst_pack["style"] == 2).sum()),
        },
        "burst_max_start": int(eff_burst_max_start),
        "burst_clean_frac": float(burst_clean_frac),
        "burst_height_frac": float(burst_height_frac),
        "burst_early_frac": float(burst_early_frac),
        "phase_a_interrupted": interrupted,
    }
    return burst_pack, dead_pack, phase_a_meta


def _compute_strata_and_coverage(
    rows: np.ndarray,
    lines: np.ndarray,
    v7_mean_f32: np.ndarray,
    v7_mask: np.ndarray,
    v7_count: np.ndarray,
    v7_std: np.ndarray,
    v7_se: np.ndarray,
    teacher_v7: np.ndarray,
    b_surv_k: np.ndarray,
    b_cap: np.ndarray,
    b_rollouts_done: np.ndarray,
    mean_steps: np.ndarray,
    mean_end_h: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Builds per-stratum variance/bias table and head-coverage summary."""
    spawn_alive = (
        ((rows[:, 0:1] & tp.NES_SPAWN_ROW0_MASK[None, :]) == 0)
        & ((rows[:, 1:2] & tp.NES_SPAWN_ROW1_MASK[None, :]) == 0)
    )
    ge2 = (v7_count >= 2) & spawn_alive
    done_m = b_rollouts_done > 0
    mh, ch, holes = board_height_and_holes(rows)
    surv_rate = (b_surv_k + b_cap) / np.maximum(1, b_rollouts_done)

    def _summarize_stratum(msk: np.ndarray) -> dict[str, Any]:
        cnt = int(msk.sum())
        if cnt == 0:
            return {"n": 0}
        ge2_s = ge2 & msk[:, None]
        stds = v7_std[ge2_s]
        ses = v7_se[ge2_s]
        obs_m = (v7_mask == 1) & msk[:, None]
        roll_v = v7_mean_f32[obs_m]
        teach_v = teacher_v7[obs_m]
        bias = teach_v - roll_v
        end_hs = mean_end_h[msk]
        end_hs = end_hs[~np.isnan(end_hs)]
        se_sq_sum = np.where(ge2, v7_se.astype(np.float64) ** 2, 0.0).sum(axis=1)
        n_ge2_b = ge2.sum(axis=1)
        board_se_ge2 = np.sqrt(se_sq_sum) / np.maximum(1, n_ge2_b)
        board_se_all7 = np.sqrt(se_sq_sum) / float(tp.NUM_PIECES)
        b_se_s = board_se_ge2[msk & (n_ge2_b > 0)]
        b_se7_s = board_se_all7[msk & (n_ge2_b > 0)]
        return {
            "n": cnt,
            "surv_k_pct": round(100.0 * float(surv_rate[msk].mean()), 1),
            "mean_steps": round(float(mean_steps[msk].mean()), 2),
            "mean_end_h_surv": round(float(end_hs.mean()), 2) if end_hs.size > 0 else None,
            "rollout_v7_mean": round(float(roll_v.mean()), 3) if roll_v.size > 0 else 0.0,
            "teacher_v7_mean": round(float(teach_v.mean()), 3) if teach_v.size > 0 else 0.0,
            "teacher_minus_rollout": round(float(bias.mean()), 3) if bias.size > 0 else 0.0,
            "teacher_overest_p90": round(float(np.percentile(bias, 90)), 3) if bias.size > 0 else 0.0,
            "head_std_mean": round(float(stds.mean()), 3) if stds.size > 0 else 0.0,
            "head_std_p50": round(float(np.median(stds)), 3) if stds.size > 0 else 0.0,
            "head_std_p90": round(float(np.percentile(stds, 90)), 3) if stds.size > 0 else 0.0,
            "head_se_mean": round(float(ses.mean()), 3) if ses.size > 0 else 0.0,
            "head_se_p50": round(float(np.median(ses)), 3) if ses.size > 0 else 0.0,
            "head_se_p90": round(float(np.percentile(ses, 90)), 3) if ses.size > 0 else 0.0,
            "board_mean_se_ge2": round(float(b_se_s.mean()), 3) if b_se_s.size > 0 else 0.0,
            "board_mean_se_all7": round(float(b_se7_s.mean()), 3) if b_se7_s.size > 0 else 0.0,
        }

    strata = {
        "all": _summarize_stratum(done_m),
        "H_lt_12": _summarize_stratum(done_m & (mh < 12)),
        "H_12_15": _summarize_stratum(done_m & (mh >= 12) & (mh <= 15)),
        "H_16_17": _summarize_stratum(done_m & (mh >= 16) & (mh <= 17)),
        "H_ge_18": _summarize_stratum(done_m & (mh >= 18)),
        "ch_ge_18_hol_le2": _summarize_stratum(done_m & (ch >= 18) & (holes <= 2)),
        "pure_dead_0pct": _summarize_stratum(done_m & (surv_rate <= 1e-6)),
        "borderline_1_99pct": _summarize_stratum(done_m & (surv_rate > 1e-6) & (surv_rate < 1.0 - 1e-6)),
        "pure_surv_100pct": _summarize_stratum(done_m & (surv_rate >= 1.0 - 1e-6)),
        "L_0_64": _summarize_stratum(done_m & (lines < 65)),
        "L_65_129": _summarize_stratum(done_m & (lines >= 65) & (lines < 130)),
        "L_130_179": _summarize_stratum(done_m & (lines >= 130) & (lines < 180)),
        "L_180_229": _summarize_stratum(done_m & (lines >= 180)),
    }
    n_done_b = int(done_m.sum())
    alive_done = spawn_alive[done_m]
    cnt_done = v7_count[done_m]
    n_alive_heads = int(alive_done.sum())
    cov = {
        "boards_with_rollouts": n_done_b,
        "head_observed_pct": round(100.0 * float((v7_mask[done_m] == 1).mean()), 2) if n_done_b > 0 else 0.0,
        "head_ge2_pct": round(100.0 * float((cnt_done >= 2).mean()), 2) if n_done_b > 0 else 0.0,
        "alive_head_count0_pct": round(100.0 * float((cnt_done[alive_done] == 0).mean()), 2) if n_alive_heads > 0 else 0.0,
        "alive_head_count1_pct": round(100.0 * float((cnt_done[alive_done] == 1).mean()), 2) if n_alive_heads > 0 else 0.0,
    }
    return strata, cov


def merge_anchor_rollout_stats(
    src_b: dict[str, np.ndarray],
    add_b: dict[str, np.ndarray],
    ext_idx: np.ndarray,
    rows: np.ndarray,
    v_max: float,
) -> dict[str, np.ndarray]:
    """Merges independent extra rollout statistics into an existing burst anchor via Chan's parallel Welford."""
    out = {k: v.copy() for k, v in src_b.items()}
    if ext_idx.size == 0:
        return out

    # Only merge rows where add_b actually completed >= 1 rollout
    add_done = add_b["rollouts_done"].astype(np.int64) > 0
    if not bool(np.any(add_done)):
        return out
    sub_ext = ext_idx[add_done]

    n_a = out["v7_count"][sub_ext].astype(np.int64)
    n_b = add_b["v7_count"][add_done].astype(np.int64)
    n_ab = n_a + n_b
    if int(n_ab.max()) > 65535:
        raise OverflowError(f"Merged per-head rollout count {int(n_ab.max())} exceeds uint16 limit")

    mean_a = out["v7"][sub_ext].astype(np.float64)
    mean_b = add_b["v7"][add_done].astype(np.float64)
    m2_a = (out["v7_std"][sub_ext].astype(np.float64) ** 2) * np.maximum(0, n_a - 1)
    m2_b = (add_b["v7_std"][add_done].astype(np.float64) ** 2) * np.maximum(0, n_b - 1)

    both = (n_a > 0) & (n_b > 0)
    only_b = (n_a == 0) & (n_b > 0)
    mean_ab = mean_a.copy()
    m2_ab = m2_a.copy()
    if bool(np.any(both)):
        na_f = n_a[both].astype(np.float64)
        nb_f = n_b[both].astype(np.float64)
        nab_f = n_ab[both].astype(np.float64)
        delta = mean_b[both] - mean_a[both]
        mean_ab[both] = (na_f * mean_a[both] + nb_f * mean_b[both]) / nab_f
        m2_ab[both] = m2_a[both] + m2_b[both] + (delta * delta) * (na_f * nb_f / nab_f)
    if bool(np.any(only_b)):
        mean_ab[only_b] = mean_b[only_b]
        m2_ab[only_b] = m2_b[only_b]

    spawn_alive_sub = (
        ((rows[sub_ext, 0:1] & tp.NES_SPAWN_ROW0_MASK[None, :]) == 0)
        & ((rows[sub_ext, 1:2] & tp.NES_SPAWN_ROW1_MASK[None, :]) == 0)
    )
    mean_ab_f32 = np.clip(mean_ab, 0.0, float(v_max)).astype(np.float32)
    mask_ab = ((n_ab > 0) | (~spawn_alive_sub)).astype(np.uint8)
    mean_ab_f32[~spawn_alive_sub] = np.float32(0.0)

    std_ab = np.zeros_like(mean_ab_f32)
    se_ab = np.zeros_like(mean_ab_f32)
    ge2 = (n_ab >= 2) & spawn_alive_sub
    if bool(np.any(ge2)):
        var_ab = m2_ab[ge2] / np.maximum(1, n_ab[ge2] - 1)
        s_ab = np.sqrt(np.maximum(0.0, var_ab))
        std_ab[ge2] = s_ab.astype(np.float32)
        se_ab[ge2] = (s_ab / np.sqrt(n_ab[ge2])).astype(np.float32)

    rd_a = out["rollouts_done"][sub_ext].astype(np.int64)
    rd_b = add_b["rollouts_done"][add_done].astype(np.int64)
    rd_ab = rd_a + rd_b
    if int(rd_ab.max()) > 65535:
        raise OverflowError(f"Merged board rollouts_done {int(rd_ab.max())} exceeds uint16 limit")

    sk_a = out["surv_k_cnt"][sub_ext].astype(np.int64)
    sk_b = add_b["surv_k_cnt"][add_done].astype(np.int64)
    sk_ab = sk_a + sk_b
    eh_a = np.where(np.isnan(out["mean_end_h"][sub_ext]), 0.0, out["mean_end_h"][sub_ext].astype(np.float64))
    eh_b = np.where(np.isnan(add_b["mean_end_h"][add_done]), 0.0, add_b["mean_end_h"][add_done].astype(np.float64))
    eh_ab = np.where(sk_ab > 0, (sk_a * eh_a + sk_b * eh_b) / np.maximum(1, sk_ab), np.nan).astype(np.float32)

    st_ab = (
        (rd_a * out["mean_steps"][sub_ext].astype(np.float64) + rd_b * add_b["mean_steps"][add_done].astype(np.float64))
        / np.maximum(1, rd_ab)
    ).astype(np.float32)

    out["v7"][sub_ext] = mean_ab_f32
    out["v7_mask"][sub_ext] = mask_ab
    out["v7_count"][sub_ext] = n_ab.astype(np.uint16)
    out["v7_std"][sub_ext] = std_ab
    out["v7_se"][sub_ext] = se_ab
    out["surv_k_cnt"][sub_ext] = sk_ab.astype(np.uint16)
    out["topout_cnt"][sub_ext] = (out["topout_cnt"][sub_ext].astype(np.int64) + add_b["topout_cnt"][add_done].astype(np.int64)).astype(np.uint16)
    out["cap_cnt"][sub_ext] = (out["cap_cnt"][sub_ext].astype(np.int64) + add_b["cap_cnt"][add_done].astype(np.int64)).astype(np.uint16)
    out["rollouts_done"][sub_ext] = rd_ab.astype(np.uint16)
    out["mean_steps"][sub_ext] = st_ab
    out["mean_end_h"][sub_ext] = eh_ab
    return out


def label_boards_multi_rollout_1ply(
    lib: ctypes.CDLL,
    mode: str,
    models: tuple[tp.ConvRowTransformer, tp.ConvRowTransformer | None],
    fe: tp.BoardFeatureExtractor,
    rows: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    *,
    rollouts_per_board: int,
    horizon: int,
    batch_games: int,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    base_lines: int,
    rem_horizon: int,
    seed: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    input_speed: str = "10hz",
    das: np.ndarray | None = None,
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Phase B: Runs M independent K-step greedy 1-ply rollouts per board with Welford per-head moments."""
    t0 = time.time()
    n = int(rows.shape[0])
    use_das = tp.is_das_input_speed(input_speed)
    if (das is not None) != use_das:
        raise ValueError(f"label_boards_multi_rollout_1ply das mismatch vs input_speed={input_speed!r}")
    if das is not None and das.shape != (n,):
        raise ValueError(f"label_boards_multi_rollout_1ply das shape {das.shape} != ({n},)")
    score_unit = float(tp.score_unit_for_level(start_level))
    stats = ds.SearchStats()

    # Welford accumulators per (board, first_piece q in 0..6)
    v7_mean = np.zeros((n, tp.NUM_PIECES), dtype=np.float64)
    v7_m2 = np.zeros((n, tp.NUM_PIECES), dtype=np.float64)
    v7_count = np.zeros((n, tp.NUM_PIECES), dtype=np.int32)

    # Per-board rollout diagnostics
    b_surv_k = np.zeros(n, dtype=np.int32)
    b_topout = np.zeros(n, dtype=np.int32)
    b_cap = np.zeros(n, dtype=np.int32)
    b_rollouts_done = np.zeros(n, dtype=np.int32)
    b_steps_sum = np.zeros(n, dtype=np.int64)
    b_end_h_sum = np.zeros(n, dtype=np.int64)
    b_end_h_cnt = np.zeros(n, dtype=np.int32)

    # Compute exact deterministic spawn-alive mask per (board, head q)
    spawn_alive = (
        ((rows[:, 0:1] & tp.NES_SPAWN_ROW0_MASK[None, :]) == 0)
        & ((rows[:, 1:2] & tp.NES_SPAWN_ROW1_MASK[None, :]) == 0)
    )

    # Build flat task list of (board_idx, rollout_idx) -> N * M rollouts.
    # In unified mode, stably partition L18 vs L19 boards so ~96% of batches evaluate a single model.
    total_tasks = n * rollouts_per_board
    if mode == "unified":
        board_order = np.argsort((lines >= hu.SEAM_LINE).astype(np.int8), kind="stable").astype(np.int32)
    else:
        board_order = np.arange(n, dtype=np.int32)
    board_ids = np.repeat(board_order, rollouts_per_board)
    zero_t_full = np.zeros(batch_games, dtype=np.float32)
    interrupted = False
    last_hb = time.time()
    completed_tasks = 0

    for b_idx, t_start in enumerate(range(0, total_tasks, batch_games)):
        if stop_check is not None and stop_check():
            interrupted = True
            break
        cur_n = min(batch_games, total_tasks - t_start)
        b_sel = board_ids[t_start : t_start + cur_n]
        b_seed = seed + 1_000_003 + b_idx * 10007

        done = np.zeros(cur_n, dtype=bool)
        first_piece = np.full(cur_n, -1, dtype=np.int32)
        cum_score_raw = np.zeros(cur_n, dtype=np.float64)
        final_ret_teq = np.zeros(cur_n, dtype=np.float64)
        steps_taken = np.zeros(cur_n, dtype=np.int32)
        outcome = np.zeros(cur_n, dtype=np.int8)  # 1=topout, 2=cap, 3=surv_K
        end_rows = np.zeros((cur_n, tp.BOARD_ROWS), dtype=np.uint16)
        end_lines = np.zeros(cur_n, dtype=np.int32)
        end_level = np.zeros(cur_n, dtype=np.int32)
        end_prev = np.zeros(cur_n, dtype=np.uint8)
        end_das = np.zeros(cur_n, dtype=np.uint8) if use_das else None
        zero_t = zero_t_full[:cur_n]

        with tp.CppBatchEnv(
            lib, cur_n, max_lines, horizon + 4, seed_frac=0.0, seed=b_seed,
            start_level=start_level, fixed_level=fixed_level, base_lines=base_lines,
            input_speed=input_speed,
        ) as env:
            n_imm = env.reset_from_boards(
                b_seed,
                rows[b_sel],
                lines[b_sel],
                level[b_sel],
                np.full(cur_n, 0xFF, dtype=np.uint8),
                das=(das[b_sel] if das is not None else None),
            )
            for i in range(n_imm):
                s = env.summaries[i]
                lg = int(s.gameIdx)
                done[lg] = True
                first_piece[lg] = int(s.nextPiece)
                final_ret_teq[lg] = float(s.score) / score_unit
                outcome[lg] = 2 if bool(s.hitLineCap) else 1

            for step in range(horizon):
                if np.all(done):
                    break
                total = env.expand()
                if total == 0:
                    break
                offs = env.offsets.copy()
                if step == 0:
                    for lg in range(cur_n):
                        if not done[lg] and offs[lg + 1] > offs[lg]:
                            first_piece[lg] = int(env.piece[int(offs[lg])])

                q1 = _eval_candidates_1ply(
                    lib, mode, models, fe,
                    env.rows[:total], env.piece[:total], env.lines[:total], env.level[:total],
                    env.reward[:total], env.terminal[:total], env.hit_line_cap[:total],
                    max_lines=max_lines, rem_horizon=rem_horizon, score_unit=score_unit,
                    device=device, max_batch=max_batch, use_bf16=use_bf16, stats=stats,
                    seam_eval=seam_eval,
                    das=(env.das[:total] if use_das else None),
                )
                chosen, _ = env.select_boltzmann(q1, zero_t, 0.03, 0.40, top_k=5)
                act = np.flatnonzero((~done) & (offs[1:] > offs[:-1]))
                gidx = offs[act] + chosen[act]

                # Capture chosen afterstate before stepping (needed for cap seam payout & horizon-K bootstrap)
                ch_rows = env.rows[gidx].copy()
                ch_piece = env.piece[gidx].copy()
                ch_lines = env.lines[gidx].copy()
                ch_level = env.level[gidx].copy()
                ch_das = env.das[gidx].copy() if use_das else None
                ch_rew = env.reward[gidx].copy()
                ch_term = env.terminal[gidx].copy()
                ch_hit = env.hit_line_cap[gidx].copy()

                for j, lg_v in enumerate(act):
                    lg = int(lg_v)
                    cum_score_raw[lg] += float(ch_rew[j])
                    steps_taken[lg] += 1
                    if step == horizon - 1 or ch_hit[j] != 0:
                        end_rows[lg] = ch_rows[j]
                        end_lines[lg] = int(ch_lines[j])
                        end_level[lg] = int(ch_level[j])
                        end_prev[lg] = int(ch_piece[j])
                        if end_das is not None and ch_das is not None:
                            end_das[lg] = ch_das[j]

                if step == horizon - 1:
                    # Rao-Blackwellized horizon-K termination: do NOT call env.step() (which would
                    # sample q_K and double-count partial spawn death alongside E_q[V_teacher(b_K, q)]).
                    cap_done_lgs: list[int] = []
                    for j, lg_v in enumerate(act):
                        lg = int(lg_v)
                        if ch_hit[j] != 0:
                            done[lg] = True
                            outcome[lg] = 2
                            final_ret_teq[lg] = cum_score_raw[lg] / score_unit
                            if seam_eval is not None:
                                cap_done_lgs.append(lg)
                        elif ch_term[j] != 0:
                            done[lg] = True
                            outcome[lg] = 1
                            final_ret_teq[lg] = cum_score_raw[lg] / score_unit
                    if cap_done_lgs and seam_eval is not None:
                        cl_arr = np.asarray(cap_done_lgs, dtype=np.int32)
                        seam_teq = seam_eval.eval_handoffs(
                            end_rows[cl_arr], end_prev[cl_arr], end_lines[cl_arr], max_lines, score_unit,
                            das_u8=(end_das[cl_arr] if end_das is not None else None),
                        )
                        for k_s, lg in enumerate(cap_done_lgs):
                            final_ret_teq[lg] += float(seam_teq[k_s])
                else:
                    n_done = env.step(chosen, auto_reset=False)
                    cap_done_lgs = []
                    for i in range(n_done):
                        s = env.summaries[i]
                        lg = int(s.gameIdx)
                        done[lg] = True
                        final_ret_teq[lg] = float(s.score) / score_unit
                        if bool(s.hitLineCap):
                            outcome[lg] = 2
                            if seam_eval is not None:
                                cap_done_lgs.append(lg)
                        else:
                            outcome[lg] = 1
                    if cap_done_lgs and seam_eval is not None:
                        cl_arr = np.asarray(cap_done_lgs, dtype=np.int32)
                        seam_teq = seam_eval.eval_handoffs(
                            end_rows[cl_arr], end_prev[cl_arr], end_lines[cl_arr], max_lines, score_unit,
                            das_u8=(end_das[cl_arr] if end_das is not None else None),
                        )
                        for k_s, lg in enumerate(cap_done_lgs):
                            final_ret_teq[lg] += float(seam_teq[k_s])

            # Truncated survivors at step == horizon: bootstrap E_q[V_teacher(b_K, q)]
            surv_lgs = np.flatnonzero(~done)
            if surv_lgs.size > 0:
                v7_end = _eval_all7_teacher(
                    mode, models, fe, end_rows[surv_lgs], end_lines[surv_lgs], end_level[surv_lgs],
                    max_lines=max_lines, rem_horizon=rem_horizon, device=device,
                    max_batch=max_batch, use_bf16=use_bf16,
                    das=(end_das[surv_lgs] if end_das is not None else None),
                )
                probs = tp.NES_TRANSITION_PROB[end_prev[surv_lgs]]
                v_exp = np.einsum("ij,ij->i", v7_end, probs)
                end_mh, _, _ = board_height_and_holes(end_rows[surv_lgs])
                for j, lg_v in enumerate(surv_lgs):
                    lg = int(lg_v)
                    outcome[lg] = 3
                    final_ret_teq[lg] = cum_score_raw[lg] / score_unit + float(v_exp[j])
                    bi = int(b_sel[lg])
                    b_end_h_sum[bi] += int(end_mh[j])
                    b_end_h_cnt[bi] += 1

        # Update Welford moments & board diagnostics
        for lg in range(cur_n):
            bi = int(b_sel[lg])
            fp = int(first_piece[lg])
            if not (0 <= fp < tp.NUM_PIECES):
                continue
            val = float(final_ret_teq[lg])
            c_new = int(v7_count[bi, fp]) + 1
            v7_count[bi, fp] = c_new
            delta = val - v7_mean[bi, fp]
            v7_mean[bi, fp] += delta / c_new
            delta2 = val - v7_mean[bi, fp]
            v7_m2[bi, fp] += delta * delta2

            b_rollouts_done[bi] += 1
            b_steps_sum[bi] += int(steps_taken[lg])
            if outcome[lg] == 1:
                b_topout[bi] += 1
            elif outcome[lg] == 2:
                b_cap[bi] += 1
            elif outcome[lg] == 3:
                b_surv_k[bi] += 1

        completed_tasks += cur_n
        now_t = time.time()
        if now_t - last_hb >= 30.0 or completed_tasks == total_tasks:
            el = max(now_t - t0, 1e-6)
            print(
                f"  [anchor phaseB] rollouts={completed_tasks:,}/{total_tasks:,} "
                f"({100.0 * completed_tasks / max(1, total_tasks):.1f}%) | "
                f"{el / 60.0:.2f}m ({stats.uniq_boards_eval / el:,.0f} b/s)",
                flush=True,
            )
            last_hb = now_t

    # Clamp to valid [0, v_max] and fill deterministic 0.0 for spawn-blocked heads on rolled boards only
    v_max = float(models[0].head.v_max)
    if mode == "unified":
        _, v_max = tp.compute_hlgauss_bounds(
            max_lines, int(models[0].head.num_bins), start_level=18, fixed_level=False,
            base_lines=0, value_mode="next_piece",
        )
    v7_mean_f32 = np.clip(v7_mean, 0.0, v_max).astype(np.float32)
    v7_mask = (v7_count > 0).astype(np.uint8)
    done_m = b_rollouts_done > 0
    # Deterministically spawn-dead heads have exact 0.0 target and 0.0 variance (only on rolled boards)
    dead_head = (~spawn_alive) & done_m[:, None]
    v7_mean_f32[dead_head] = np.float32(0.0)
    v7_mask[dead_head] = np.uint8(1)

    v7_std = np.zeros((n, tp.NUM_PIECES), dtype=np.float32)
    v7_se = np.zeros((n, tp.NUM_PIECES), dtype=np.float32)
    ge2 = (v7_count >= 2) & spawn_alive
    if bool(np.any(ge2)):
        var = v7_m2[ge2] / np.maximum(1, v7_count[ge2] - 1)
        std = np.sqrt(np.maximum(0.0, var))
        v7_std[ge2] = std.astype(np.float32)
        v7_se[ge2] = (std / np.sqrt(v7_count[ge2])).astype(np.float32)

    # Evaluate teacher V_teacher(b_0) on all N burst boards for calibration audit
    teacher_v7 = _eval_all7_teacher(
        mode, models, fe, rows, lines, level,
        max_lines=max_lines, rem_horizon=rem_horizon, device=device,
        max_batch=max_batch, use_bf16=use_bf16, das=das,
    )

    elapsed = time.time() - t0
    out_arrays = {
        "v7": v7_mean_f32,
        "v7_mask": v7_mask,
        "v7_count": v7_count.astype(np.uint16),
        "v7_std": v7_std,
        "v7_se": v7_se,
        "teacher_v7": teacher_v7,
        "surv_k_cnt": b_surv_k.astype(np.uint16),
        "topout_cnt": b_topout.astype(np.uint16),
        "cap_cnt": b_cap.astype(np.uint16),
        "rollouts_done": b_rollouts_done.astype(np.uint16),
        "mean_steps": (b_steps_sum / np.maximum(1, b_rollouts_done)).astype(np.float32),
        "mean_end_h": np.where(b_end_h_cnt > 0, b_end_h_sum / np.maximum(1, b_end_h_cnt), np.nan).astype(np.float32),
    }

    # Build rich variance / SE & teacher-bias report
    strata, cov = _compute_strata_and_coverage(
        rows, lines, v7_mean_f32, v7_mask, v7_count, v7_std, v7_se, teacher_v7,
        b_surv_k, b_cap, b_rollouts_done, out_arrays["mean_steps"], out_arrays["mean_end_h"],
    )
    phase_b_meta = {
        "phase_b_sec": round(elapsed, 2),
        "rollouts_per_board": rollouts_per_board,
        "horizon": horizon,
        "total_rollouts_completed": completed_tasks,
        "uniq_boards_eval": stats.uniq_boards_eval,
        "uniq_boards_per_sec": round(stats.uniq_boards_eval / max(elapsed, 1e-6), 1),
        **cov,
        "phase_b_interrupted": interrupted,
        "strata": strata,
    }
    return out_arrays, phase_b_meta


def save_anchor_atomic(out_path: Path, payload: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_path.parent / f".{out_path.name}.tmp.{os.getpid()}.npz"
    meta_path = out_path.with_suffix(".meta.json")
    tmp_meta = meta_path.parent / f".{meta_path.name}.tmp.{os.getpid()}"
    try:
        with tmp_npz.open("wb") as f_npz:
            np.savez_compressed(f_npz, **payload)
            f_npz.flush()
            os.fsync(f_npz.fileno())
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_npz, out_path)
        os.replace(tmp_meta, meta_path)
    finally:
        for p in (tmp_npz, tmp_meta):
            if p.exists():
                p.unlink(missing_ok=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Harvest multi-rollout K-step organic-burst OOD anchor buffer.")
    p.add_argument("--mode", choices=("unified", "single"), required=True)
    p.add_argument("--l18-ckpt", type=str, default="")
    p.add_argument("--l19-ckpt", type=str, default="")
    p.add_argument("--ckpt", type=str, default="")
    p.add_argument("--seam-ckpt", type=str, default="")
    p.add_argument("--weights-kind", choices=("ema", "online"), default="ema")
    p.add_argument("--out-path", type=str, required=True)
    p.add_argument("--target-burst-boards", type=int, default=2500)
    p.add_argument("--max-dead-cands", type=int, default=5000)
    p.add_argument("--rollouts-per-board", type=int, default=28)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--phase-a-games", type=int, default=256)
    p.add_argument("--phase-b-batch-games", type=int, default=504)
    p.add_argument("--start-level", type=int, default=18)
    lvl_grp = p.add_mutually_exclusive_group()
    lvl_grp.add_argument("--fixed-level", dest="fixed_level", action="store_true", default=False)
    lvl_grp.add_argument("--no-fixed-level", dest="fixed_level", action="store_false")
    p.add_argument("--base-lines", type=int, default=0)
    p.add_argument("--max-lines", type=int, default=230)
    p.add_argument("--rem-horizon", type=int, default=0)
    p.add_argument("--input-speed", choices=("10hz", "das_qt"), default="10hz")
    p.add_argument("--das-resample-frac", type=float, default=0.0,
                   help="For das_qt: fraction of Phase A burst boards resampled to Uniform(0..14) DAS before Phase B rollouts")
    p.add_argument("--max-pieces", type=int, default=2000)
    p.add_argument("--burst-max-start", type=int, default=0)
    p.add_argument("--burst-clean-frac", type=float, default=0.45)
    p.add_argument("--burst-height-frac", type=float, default=0.35)
    p.add_argument("--burst-early-frac", type=float, default=0.0)
    p.add_argument("--max-infer-batch", type=int, default=6144)
    p.add_argument("--seed", type=int, default=510001)
    p.add_argument("--extend-from", type=str, default="", help="Optional existing anchor .npz to add rollouts to")
    p.add_argument("--extend-rollouts", type=int, default=0, help="Extra independent rollouts per selected board when --extend-from is set")
    p.add_argument("--extend-max-lines", type=int, default=0, help="If > 0, only extend burst boards with lines < extend-max-lines (e.g. 130 for L18)")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def validate_anchor_args(args: argparse.Namespace) -> None:
    for s_attr in ("out_path", "l18_ckpt", "l19_ckpt", "ckpt", "seam_ckpt", "extend_from"):
        setattr(args, s_attr, str(getattr(args, s_attr) or "").strip())
    if args.extend_from:
        if not (0 < args.extend_rollouts <= 65535):
            raise ValueError("--extend-from requires 0 < --extend-rollouts <= 65535")
        if args.extend_max_lines < 0:
            raise ValueError("--extend-max-lines must be >= 0")
        if float(getattr(args, "das_resample_frac", 0.0)) > 0.0:
            raise ValueError("--das-resample-frac > 0 cannot be combined with --extend-from")
    else:
        if args.extend_rollouts != 0 or args.extend_max_lines != 0:
            raise ValueError("--extend-rollouts / --extend-max-lines require --extend-from")
    if not args.out_path:
        raise ValueError("--out-path must be non-empty")
    if Path(args.out_path).suffix != ".npz":
        raise ValueError(f"--out-path must end with '.npz', got {args.out_path!r}")
    if args.start_level not in (18, 19, 29):
        raise ValueError(f"--start-level must be in (18, 19, 29), got {args.start_level}")
    if not (0 < args.max_lines <= 32767):
        raise ValueError(f"--max-lines must be in [1, 32767], got {args.max_lines}")
    if args.max_pieces < 30:
        raise ValueError(f"--max-pieces must be >= 30, got {args.max_pieces}")
    if args.burst_max_start != 0 and args.burst_max_start < 4:
        raise ValueError(f"--burst-max-start must be 0 (auto) or >= 4, got {args.burst_max_start}")
    inp_spd = str(getattr(args, "input_speed", "10hz"))
    if args.mode == "unified" and inp_spd != "10hz":
        raise ValueError(f"--mode unified only supports --input-speed 10hz, got {inp_spd!r}")
    das_rf = float(getattr(args, "das_resample_frac", 0.0))
    if not math.isfinite(das_rf) or not (0.0 <= das_rf <= 1.0):
        raise ValueError(f"--das-resample-frac must be finite in [0, 1], got {das_rf}")
    if das_rf > 0.0 and not tp.is_das_input_speed(inp_spd):
        raise ValueError("--das-resample-frac > 0 requires --input-speed das_qt")
    eff_rem_h = tp.resolve_rem_horizon(args.max_lines, int(args.rem_horizon))
    if args.mode == "unified":
        if not args.l18_ckpt or not args.l19_ckpt:
            raise ValueError("--mode unified requires both --l18-ckpt and --l19-ckpt")
        if args.ckpt or args.seam_ckpt:
            raise ValueError("--ckpt / --seam-ckpt cannot be passed with --mode unified")
        if args.start_level != 18 or args.fixed_level or args.base_lines != 0 or args.max_lines != 230:
            raise ValueError("--mode unified requires start_level=18, --no-fixed-level, base_lines=0, max_lines=230")
        if eff_rem_h != 230:
            raise ValueError(f"--mode unified requires effective rem_horizon=230, got {eff_rem_h}")
    else:
        if not args.ckpt:
            raise ValueError("--mode single requires --ckpt")
        if args.l18_ckpt or args.l19_ckpt:
            raise ValueError("--l18-ckpt / --l19-ckpt cannot be passed with --mode single")
    if args.target_burst_boards <= 0 or args.max_dead_cands < 0:
        raise ValueError("Require --target-burst-boards > 0 and --max-dead-cands >= 0")
    if not (0 < args.rollouts_per_board <= 65535) or args.horizon <= 0:
        raise ValueError("Require 0 < --rollouts-per-board <= 65535 and --horizon > 0")
    if args.phase_a_games <= 0 or args.phase_b_batch_games <= 0 or args.max_infer_batch <= 0:
        raise ValueError("Invalid batch sizes")
    for fname in ("burst_clean_frac", "burst_height_frac", "burst_early_frac"):
        val = float(getattr(args, fname))
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"--{fname.replace('_', '-')} must be finite in [0, 1], got {val}")
    if args.burst_clean_frac + args.burst_height_frac > 1.0 + 1e-9:
        raise ValueError("--burst-clean-frac + --burst-height-frac must be <= 1.0")
    tp.validate_base_lines(args.start_level, bool(args.fixed_level), int(args.base_lines))
    if not (0 <= args.seed < (1 << 63)):
        raise ValueError(f"--seed must be in [0, 2^63), got {args.seed}")


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    validate_anchor_args(args)
    out_p = Path(args.out_path).expanduser().resolve()
    meta_p = out_p.with_suffix(".meta.json")
    if out_p.is_dir() or meta_p.is_dir():
        raise IsADirectoryError(f"Output or meta path is a directory: {out_p}")
    if (out_p.exists() or meta_p.exists()) and not bool(args.overwrite):
        raise FileExistsError(f"Output or meta already exists (pass --overwrite to replace): {out_p}")
    for inp in (args.l18_ckpt, args.l19_ckpt, args.ckpt, args.seam_ckpt, args.extend_from):
        if not inp:
            continue
        inp_p = Path(inp).expanduser().resolve()
        if not inp_p.is_file():
            raise FileNotFoundError(f"Input file not found: {inp_p}")
        if inp_p in (out_p, meta_p):
            raise ValueError(f"Refusing to overwrite input file {inp} with --out-path")
        if inp == args.extend_from and inp_p.with_suffix(".meta.json") in (out_p, meta_p):
            raise ValueError("Refusing to overwrite source anchor meta with --out-path")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)
    fe = tp.BoardFeatureExtractor().to(device)
    eff_rem_horizon = tp.resolve_rem_horizon(args.max_lines, int(args.rem_horizon))
    seam_eval: tp.SeamPayoutEvaluator | None = None

    if args.mode == "unified":
        l18_p = Path(args.l18_ckpt).expanduser().resolve()
        l19_p = Path(args.l19_ckpt).expanduser().resolve()
        m19, ck19, sk19 = hu._load_validated_teacher(
            l19_p, expected_start_level=19, expected_max_lines=100, expected_base_lines=130,
            expected_rem_horizon=100, expected_seam_ckpt=None, seam_max_teq=0.0,
            expected_fixed_level=False, weights_kind=args.weights_kind, device=device,
        )
        seam_max_teq = float(m19.head.v_max) * (hu.L19_UNIT / hu.L18_UNIT)
        m18, ck18, sk18 = hu._load_validated_teacher(
            l18_p, expected_start_level=18, expected_max_lines=130, expected_base_lines=0,
            expected_rem_horizon=230, expected_seam_ckpt=l19_p, seam_max_teq=seam_max_teq,
            expected_fixed_level=False, weights_kind=args.weights_kind, device=device,
        )
        if ck18.get("target_well") != ck19.get("target_well"):
            raise ValueError(
                f"Teacher target_well mismatch: l18={ck18.get('target_well')} vs l19={ck19.get('target_well')}"
            )
        models: tuple[tp.ConvRowTransformer, tp.ConvRowTransformer | None] = (m18, m19)
        ckpt_meta = {
            "l18_ckpt": str(l18_p),
            "l19_ckpt": str(l19_p),
            "weights_kind": f"{sk18}/{sk19}",
            "teacher_target_well": ck18.get("target_well"),
        }
    else:
        inp_spd = str(getattr(args, "input_speed", "10hz"))
        use_das = tp.is_das_input_speed(inp_spd)
        ck_p = Path(args.ckpt).expanduser().resolve()
        seam_max_teq = 0.0
        seam_p: Path | None = None
        if args.seam_ckpt:
            seam_p = Path(args.seam_ckpt).expanduser().resolve()
            seam_eval = tp.SeamPayoutEvaluator(
                seam_p, fe, device, max_batch=args.max_infer_batch, use_bf16=bool(args.bf16)
            )
            seam_eval.validate_caller_regime(
                args.start_level,
                bool(args.fixed_level),
                int(args.base_lines),
                args.max_lines,
                caller_input_speed=inp_spd,
                caller_use_das=use_das,
                caller_name="harvest_ood_anchor",
            )
            seam_max_teq = seam_eval.seam_max_teq_in_units(tp.score_unit_for_level(args.start_level))
        m_s, ck_s, sk_s = hu._load_validated_teacher(
            ck_p, expected_start_level=args.start_level, expected_max_lines=args.max_lines,
            expected_base_lines=args.base_lines, expected_rem_horizon=eff_rem_horizon,
            expected_seam_ckpt=seam_p, seam_max_teq=seam_max_teq,
            expected_fixed_level=bool(args.fixed_level),
            input_speed=inp_spd,
            weights_kind=args.weights_kind, device=device,
        )
        models = (m_s, None)
        ckpt_meta = {
            "ckpt": str(ck_p),
            "seam_ckpt": str(seam_p) if seam_p is not None else "",
            "seam_max_teq": float(seam_max_teq),
            "weights_kind": sk_s,
            "teacher_target_well": ck_s.get("target_well"),
            "input_speed": inp_spd,
            "use_das_globals": bool(use_das),
            "das_encoding": tp.das_encoding_for_global_dim(int(m_s.global_dim)),
        }

    stop_signum = 0

    def _on_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_signum
        stop_signum = signum
        signal.signal(signum, signal.SIG_DFL)

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    if args.extend_from:
        ext_p = Path(args.extend_from).expanduser().resolve()
        ext_meta_p = ext_p.with_suffix(".meta.json")
        if not ext_meta_p.is_file():
            raise FileNotFoundError(f"Source anchor meta not found: {ext_meta_p}")
        src_meta = json.loads(ext_meta_p.read_text(encoding="utf-8"))
        for mk, exp in (
            ("mode", args.mode),
            ("input_speed", str(args.input_speed)),
            ("use_das_globals", bool(tp.is_das_input_speed(str(args.input_speed)))),
            ("stationary", False),
            ("max_lines", args.max_lines),
            ("rem_horizon", eff_rem_horizon),
            ("start_level", args.start_level),
            ("fixed_level", bool(args.fixed_level)),
            ("base_lines", args.base_lines),
            ("horizon", args.horizon),
        ):
            got_m = src_meta.get(mk, "10hz" if mk == "input_speed" else (False if mk in ("use_das_globals", "stationary") else None))
            if got_m != exp:
                raise ValueError(f"Source anchor meta {mk}={got_m!r} != CLI {exp!r}")
        for ck_k in ("l18_ckpt", "l19_ckpt", "ckpt", "seam_ckpt"):
            if ck_k in ckpt_meta:
                cli_ck = str(ckpt_meta[ck_k] or "").strip()
                src_ck = str(src_meta.get(ck_k) or "").strip()
                if bool(cli_ck) != bool(src_ck):
                    raise ValueError(f"Source anchor {ck_k}={src_ck!r} mismatches CLI {cli_ck!r}")
                if cli_ck and Path(src_ck).expanduser().resolve() != Path(cli_ck).expanduser().resolve():
                    raise ValueError(f"Source anchor {ck_k}={src_ck!r} != CLI {cli_ck!r}")
        if src_meta.get("weights_kind") != ckpt_meta["weights_kind"]:
            raise ValueError(
                f"Source anchor weights_kind={src_meta.get('weights_kind')!r} != CLI {ckpt_meta['weights_kind']!r}"
            )
        used_seeds = {int(src_meta["seed"])} | {int(s) for s in src_meta.get("extend_seeds", [])}
        if int(args.seed) in used_seeds or any((int(args.seed) - s) % 10007 == 0 for s in used_seeds):
            raise ValueError(
                f"--seed={args.seed} collides (exact or mod-10007 Phase B stride) with existing anchor seeds {sorted(used_seeds)}"
            )

        with np.load(ext_p) as z:
            src_src = z["b_source"]
            b_m = src_src == 0
            d_m = src_src == 1
            burst_pack = {
                "rows": z["b_rows"][b_m].copy(),
                "lines": z["b_lines"][b_m].astype(np.int32, copy=True),
                "level": z["b_level"][b_m].astype(np.int32, copy=True),
                "style": z["burst_style"].copy(),
            }
            dead_pack = {
                "rows": z["b_rows"][d_m].copy(),
                "lines": z["b_lines"][d_m].astype(np.int32, copy=True),
                "level": z["b_level"][d_m].astype(np.int32, copy=True),
            }
            if tp.is_das_input_speed(str(args.input_speed)):
                if "b_das" not in z.files:
                    raise KeyError(f"das_qt --extend-from anchor {ext_p} missing required 'b_das' array")
                burst_pack["das"] = z["b_das"][b_m].astype(np.uint8, copy=True)
                dead_pack["das"] = z["b_das"][d_m].astype(np.uint8, copy=True)
            src_b = {
                "v7": z["b_v7"][b_m].copy(),
                "v7_mask": z["b_v7_mask"][b_m].copy(),
                "v7_count": z["burst_v7_count"].copy(),
                "v7_std": z["burst_v7_std"].copy(),
                "v7_se": z["burst_v7_se"].copy(),
                "teacher_v7": z["burst_teacher_v7"].copy(),
                "surv_k_cnt": z["burst_surv_k_cnt"].copy(),
                "topout_cnt": z["burst_topout_cnt"].copy(),
                "cap_cnt": z["burst_cap_cnt"].copy(),
                "rollouts_done": z["burst_rollouts_done"].copy(),
                "mean_steps": z["burst_mean_steps"].copy(),
                "mean_end_h": z["burst_mean_end_h"].copy(),
            }
        ext_mask = (burst_pack["lines"] < args.extend_max_lines) if args.extend_max_lines > 0 else np.ones(burst_pack["rows"].shape[0], dtype=bool)
        ext_idx = np.flatnonzero(ext_mask)
        if ext_idx.size == 0:
            raise ValueError(f"--extend-max-lines={args.extend_max_lines} matched 0 burst boards")
        print(
            f"[anchor extend] src={ext_p.name} selected={ext_idx.size}/{burst_pack['rows'].shape[0]} "
            f"(lines < {args.extend_max_lines if args.extend_max_lines > 0 else 'ALL'}) "
            f"+M={args.extend_rollouts} K={args.horizon} seed={args.seed} -> {out_p}",
            flush=True,
        )
        add_out, meta_add = label_boards_multi_rollout_1ply(
            lib, args.mode, models, fe,
            burst_pack["rows"][ext_idx], burst_pack["lines"][ext_idx], burst_pack["level"][ext_idx],
            rollouts_per_board=args.extend_rollouts,
            horizon=args.horizon,
            batch_games=args.phase_b_batch_games,
            max_lines=args.max_lines,
            start_level=args.start_level,
            fixed_level=bool(args.fixed_level),
            base_lines=args.base_lines,
            rem_horizon=eff_rem_horizon,
            seed=args.seed,
            device=device,
            max_batch=args.max_infer_batch,
            use_bf16=bool(args.bf16),
            input_speed=str(args.input_speed),
            das=(burst_pack["das"][ext_idx] if "das" in burst_pack else None),
            seam_eval=seam_eval,
            stop_check=lambda: stop_signum != 0,
        )
        if stop_signum != 0 and int(meta_add["total_rollouts_completed"]) == 0:
            print(f"[anchor extend] Interrupted before any rollout completed (sig={stop_signum}); skipping save.", flush=True)
            raise SystemExit(128 + stop_signum)
        v_max_eff = float(models[0].head.v_max)
        if args.mode == "unified":
            _, v_max_eff = tp.compute_hlgauss_bounds(
                args.max_lines, int(models[0].head.num_bins), start_level=18, fixed_level=False,
                base_lines=0, value_mode="next_piece",
            )
        b_out = merge_anchor_rollout_stats(src_b, add_out, ext_idx, burst_pack["rows"], v_max_eff)
        strata_merged, cov_merged = _compute_strata_and_coverage(
            burst_pack["rows"], burst_pack["lines"], b_out["v7"], b_out["v7_mask"],
            b_out["v7_count"], b_out["v7_std"], b_out["v7_se"], b_out["teacher_v7"],
            b_out["surv_k_cnt"], b_out["cap_cnt"], b_out["rollouts_done"],
            b_out["mean_steps"], b_out["mean_end_h"],
        )
        meta_a = {
            k: src_meta[k]
            for k in (
                "phase_a_sec", "phase_a_ticks", "phase_a_episodes_finished",
                "phase_a_uniq_boards_eval", "phase_a_uniq_boards_per_sec",
                "burst_boards_collected", "dead_cands_collected", "dead_cands_unique_seen",
                "dead_cands_l18", "dead_cands_l19", "burst_style_counts",
                "burst_max_start", "burst_clean_frac", "burst_height_frac", "burst_early_frac",
                "phase_a_interrupted", "das_resample_frac", "das_resampled_boards",
            )
            if k in src_meta
        }
        meta_b = {
            "extended_from": str(ext_p),
            "extend_max_lines": int(args.extend_max_lines),
            "extend_boards_selected": int(ext_idx.size),
            "extend_rollouts_per_board": int(args.extend_rollouts),
            "extend_seeds": sorted(used_seeds | {int(args.seed)}),
            "extend_sec": meta_add["phase_b_sec"],
            "extend_rollouts_completed": meta_add["total_rollouts_completed"],
            "extend_uniq_boards_eval": meta_add["uniq_boards_eval"],
            "extend_uniq_boards_per_sec": meta_add["uniq_boards_per_sec"],
            "horizon": args.horizon,
            "total_rollouts_completed": int(b_out["rollouts_done"].astype(np.int64).sum()),
            "rollouts_per_board_min": int(b_out["rollouts_done"].min()),
            "rollouts_per_board_max": int(b_out["rollouts_done"].max()),
            **cov_merged,
            "phase_b_interrupted": bool(meta_add["phase_b_interrupted"]),
            "strata": strata_merged,
        }
    else:
        print(
            f"[anchor] mode={args.mode} spd={args.input_speed} das_rf={args.das_resample_frac:.2f} "
            f"target_bursts={args.target_burst_boards} dead_cap={args.max_dead_cands} "
            f"M={args.rollouts_per_board} K={args.horizon} max_lines={args.max_lines} "
            f"seed={args.seed} -> {out_p}",
            flush=True,
        )
        burst_pack, dead_pack, meta_a = collect_organic_burst_boards(
            lib, args.mode, models, fe,
            target_burst_boards=args.target_burst_boards,
            max_dead_cands=args.max_dead_cands,
            num_games=args.phase_a_games,
            max_lines=args.max_lines,
            max_pieces=args.max_pieces,
            start_level=args.start_level,
            fixed_level=bool(args.fixed_level),
            base_lines=args.base_lines,
            rem_horizon=eff_rem_horizon,
            burst_max_start=args.burst_max_start,
            burst_clean_frac=args.burst_clean_frac,
            burst_height_frac=args.burst_height_frac,
            burst_early_frac=args.burst_early_frac,
            seed=args.seed,
            device=device,
            max_batch=args.max_infer_batch,
            use_bf16=bool(args.bf16),
            input_speed=str(args.input_speed),
            seam_eval=seam_eval,
            stop_check=lambda: stop_signum != 0,
        )
        das_rf = float(getattr(args, "das_resample_frac", 0.0))
        das_resampled_cnt = 0
        if "das" in burst_pack and das_rf > 0.0 and burst_pack["das"].size > 0:
            rng_dr = np.random.default_rng(args.seed + 777)
            sel_dr = rng_dr.random(burst_pack["das"].size) < das_rf
            used_das_by_board: dict[tuple[bytes, int, int], set[int]] = {}
            for bi in range(burst_pack["das"].size):
                bkey = (burst_pack["rows"][bi].tobytes(), int(burst_pack["lines"][bi]), int(burst_pack["level"][bi]))
                used_das_by_board.setdefault(bkey, set()).add(int(burst_pack["das"][bi]))
            for bi in np.flatnonzero(sel_dr):
                bi_i = int(bi)
                bkey = (burst_pack["rows"][bi_i].tobytes(), int(burst_pack["lines"][bi_i]), int(burst_pack["level"][bi_i]))
                used_set = used_das_by_board[bkey]
                avail = [dv for dv in range(15) if dv not in used_set]
                if not avail:
                    continue
                new_d = int(avail[int(rng_dr.integers(0, len(avail)))])
                used_set.discard(int(burst_pack["das"][bi_i]))
                used_set.add(new_d)
                burst_pack["das"][bi_i] = np.uint8(new_d)
                das_resampled_cnt += 1
        meta_a["das_resample_frac"] = das_rf
        meta_a["das_resampled_boards"] = das_resampled_cnt
        print(f"[anchor] Phase A done: {json.dumps(meta_a)}", flush=True)
        if stop_signum != 0:
            print(f"[anchor] Interrupted during Phase A (sig={stop_signum}); skipping save.", flush=True)
            raise SystemExit(128 + stop_signum)

        b_out, meta_b = label_boards_multi_rollout_1ply(
            lib, args.mode, models, fe,
            burst_pack["rows"], burst_pack["lines"], burst_pack["level"],
            rollouts_per_board=args.rollouts_per_board,
            horizon=args.horizon,
            batch_games=args.phase_b_batch_games,
            max_lines=args.max_lines,
            start_level=args.start_level,
            fixed_level=bool(args.fixed_level),
            base_lines=args.base_lines,
            rem_horizon=eff_rem_horizon,
            seed=args.seed,
            device=device,
            max_batch=args.max_infer_batch,
            use_bf16=bool(args.bf16),
            input_speed=str(args.input_speed),
            das=(burst_pack["das"] if "das" in burst_pack else None),
            seam_eval=seam_eval,
            stop_check=lambda: stop_signum != 0,
        )
        if stop_signum != 0 and int(meta_b["total_rollouts_completed"]) == 0:
            print(f"[anchor] Interrupted before any Phase B rollout completed (sig={stop_signum}); skipping save.", flush=True)
            raise SystemExit(128 + stop_signum)

        # Filter out any unrolled burst boards (can only occur on mid-Phase-B interrupt)
        keep_b = b_out["rollouts_done"] > 0
        if stop_signum != 0 and bool(np.any(b_out["rollouts_done"] == args.rollouts_per_board)):
            keep_b = b_out["rollouts_done"] == args.rollouts_per_board
        if not bool(np.all(keep_b)):
            burst_pack = {k: v[keep_b] for k, v in burst_pack.items()}
            b_out = {k: v[keep_b] for k, v in b_out.items()}

    # Combine rollout-labeled burst boards (source=0) + dead_cand boards (source=1, exact v7=0, mask=1)
    n_b = int(burst_pack["rows"].shape[0])
    n_d = int(dead_pack["rows"].shape[0])
    all_rows = np.concatenate([burst_pack["rows"], dead_pack["rows"]], axis=0)
    all_lines = np.concatenate([burst_pack["lines"], dead_pack["lines"]], axis=0).astype(np.int16)
    all_level = np.concatenate([burst_pack["level"], dead_pack["level"]], axis=0).astype(np.uint8)
    all_v7 = np.concatenate([b_out["v7"], np.zeros((n_d, tp.NUM_PIECES), dtype=np.float32)], axis=0)
    all_mask = np.concatenate([b_out["v7_mask"], np.ones((n_d, tp.NUM_PIECES), dtype=np.uint8)], axis=0)
    all_source = np.concatenate([np.zeros(n_b, dtype=np.uint8), np.ones(n_d, dtype=np.uint8)], axis=0)

    payload = {
        "b_rows": all_rows,
        "b_lines": all_lines,
        "b_level": all_level,
        "b_v7": all_v7,
        "b_v7_mask": all_mask,
        "b_source": all_source,
        # Burst-only rich diagnostics for variance / M-sizing analysis
        "burst_style": burst_pack["style"],
        "burst_v7_count": b_out["v7_count"],
        "burst_v7_std": b_out["v7_std"],
        "burst_v7_se": b_out["v7_se"],
        "burst_teacher_v7": b_out["teacher_v7"],
        "burst_surv_k_cnt": b_out["surv_k_cnt"],
        "burst_topout_cnt": b_out["topout_cnt"],
        "burst_cap_cnt": b_out["cap_cnt"],
        "burst_rollouts_done": b_out["rollouts_done"],
        "burst_mean_steps": b_out["mean_steps"],
        "burst_mean_end_h": b_out["mean_end_h"],
    }
    if "das" in burst_pack:
        payload["b_das"] = np.concatenate([burst_pack["das"], dead_pack["das"]], axis=0).astype(np.uint8)
    meta = {
        "mode": args.mode,
        "input_speed": str(args.input_speed),
        "use_das_globals": bool(tp.is_das_input_speed(str(args.input_speed))),
        "stationary": False,
        "max_lines": args.max_lines,
        "rem_horizon": eff_rem_horizon,
        "start_level": args.start_level,
        "fixed_level": bool(args.fixed_level),
        "base_lines": args.base_lines,
        "seed": args.seed,
        "total_anchor_boards": int(all_rows.shape[0]),
        "burst_boards": n_b,
        "dead_cand_boards": n_d,
        "interrupted": bool(stop_signum != 0),
        **ckpt_meta,
        **meta_a,
        **meta_b,
    }
    save_anchor_atomic(out_p, payload, meta)
    mb = out_p.stat().st_size / (1024 * 1024)
    print(f"[anchor] Saved {out_p} ({mb:.2f} MB)", flush=True)
    print(json.dumps(meta, indent=2), flush=True)
    if stop_signum != 0:
        raise SystemExit(128 + stop_signum)


if __name__ == "__main__":
    main()
