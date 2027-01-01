#!/usr/bin/env python3
"""Harvests a scale-anchored CRN paired-differential low-DAS anchor buffer (Option 2A).

Why paired CRN rollouts instead of standalone low-DAS rollouts:
  Comparing a real rollout return R(b, d) directly against a raw NN prediction V_NN(b, 16)
  mixes two scales whenever V_NN is depressed relative to realized play, creating spurious
  inversions (d=0 appearing better than d=16 on low/safe boards).

Method (both arms rolled out on the EXACT same piece sequences for the EXACT same step count t):
  1. Source unique base boards either from `--source-npz` or live collection via `--rollout-games`.
  2. For each `(board, lines, level)` and each `d` in `--test-das` (default 5,10):
     - Arm A starts at `(board, d)` and plays greedy 1-ply until `das >= --stop-das` (default 15),
       topout, line cap, or `t == --horizon`.
     - Arm B starts at `(board, --ref-das)` (default 15) and runs the EXACT same `t` moves on the
       exact same RNG piece sequence (stopping early only if Arm B tops out, hits line cap, or
       both arms merge onto the exact same `(rows, lines, level, das, prev_piece, reward)` state).
     - Surviving arms bootstrap at step `t` off the exact same frozen `V_NN` (`E_q[V_NN(b_t, q)]`).
  3. Computes paired delta `delta = R_a - R_b` per `(board, d, first_piece q)`.
  4. Option 2A target:
       - If Arm A died with `R_a == 0.0` on ALL rollouts for `(board, d, q)`: `target = 0.0`.
       - Otherwise: `target = clip(V_frozen(b, ref_das, q) + mean(delta), 0.0, v_max)`.

Outputs a standard anchor `.npz` + `.meta.json` directly consumable by `distill_2ply.py --anchor-npz`.

Note on audit metrics: `recovered_a` means Arm A reached `das >= stop_das`, which can overlap with
`merged` when both arms merge onto the identical state on the same step `end_das_a >= stop_das`.

Note on train/val evaluation: because each base board expands to `len(test_das)` rows with shared
`b_source=0`, `distill_2ply.split_anchor_data` splits individual rows rather than grouping by
`base_idx`. Use the printed stratified audit table (and saved `base_idx` array) for base-disjoint
diagnostics.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_tracker as bt  # noqa: E402
import deep_search as ds  # noqa: E402
import delta_das as dd  # noqa: E402
import train_pilot as tp  # noqa: E402

_REQUIRED_CKPT_KEYS = ("model_size", "max_lines", "num_bins", "start_level", "fixed_level", "v_min", "v_max")
_RT18_1PLY_CFG = ds.DeepSearchConfig(name="crn_rt18_1ply", depth=1, dedup=True)


def parse_das_list(spec: str) -> list[int]:
    """Parses comma-separated DAS charges in [0, 16], deduplicated in sorted order."""
    raw = spec.strip()
    if not raw:
        raise ValueError("--test-das cannot be empty")
    vals: set[int] = set()
    for part in raw.split(","):
        s = part.strip()
        if not s:
            raise ValueError(f"--test-das contains empty entry: {spec!r}")
        v = int(s)
        if not (0 <= v <= tp.DAS_MAX_CHARGE):
            raise ValueError(f"--test-das value {v} out of [0, {tp.DAS_MAX_CHARGE}]")
        vals.add(v)
    return sorted(vals)


def board_max_height(rows: np.ndarray) -> np.ndarray:
    """Returns per-board max stack height in [0, 20]."""
    if rows.shape[0] == 0:
        return np.empty(0, dtype=np.int32)
    any_nz = rows != 0
    return np.where(any_nz.any(axis=1), tp.BOARD_ROWS - np.argmax(any_nz, axis=1), 0).astype(np.int32)


def compute_option2a_targets(
    v_ref7: np.ndarray,
    delta_sum7: np.ndarray,
    count7: np.ndarray,
    dead_a_cnt7: np.ndarray,
    ra_zero_cnt7: np.ndarray,
    *,
    v_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes Option 2A `(target_v7, mask_u8, delta_mean7)` from accumulated CRN stats.

    - Unobserved heads (`count == 0`) stay masked out (`mask == 0`, `target == 0.0`).
    - Heads where Arm A topped out with `R_a == 0.0` on ALL rollouts keep exact `0.0`.
    - All other observed heads use `max(0.0, v_ref + mean_delta)` (upper-clipped to `v_max` if given).
    """
    mask = (count7 > 0).astype(np.uint8)
    delta_mean = np.zeros_like(v_ref7, dtype=np.float32)
    target = np.zeros_like(v_ref7, dtype=np.float32)
    obs = count7 > 0
    if bool(np.any(obs)):
        delta_mean[obs] = (delta_sum7[obs] / count7[obs].astype(np.float64)).astype(np.float32)
        all_dead_zero = obs & (dead_a_cnt7 == count7) & (ra_zero_cnt7 == count7)
        alive_obs = obs & (~all_dead_zero)
        raw_t = np.maximum(0.0, v_ref7[alive_obs] + delta_mean[alive_obs])
        if v_max is not None:
            raw_t = np.minimum(raw_t, float(v_max))
        target[alive_obs] = raw_t.astype(np.float32)
        target[all_dead_zero] = 0.0
    return target, mask, delta_mean


def _dedup_rows_and_lines(rows: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Returns sorted indices of first unique `(rows, lines)` occurrence using vectorized `np.unique`."""
    n = int(rows.shape[0])
    if n <= 1:
        return np.arange(n, dtype=np.int32)
    packed = np.empty((n, tp.BOARD_ROWS * 2 + 4), dtype=np.uint8)
    packed[:, : tp.BOARD_ROWS * 2] = np.ascontiguousarray(rows, dtype=np.uint16).view(np.uint8).reshape(n, -1)
    packed[:, tp.BOARD_ROWS * 2 :] = np.ascontiguousarray(lines, dtype=np.int32).view(np.uint8).reshape(n, 4)
    key_view = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, first_idx = np.unique(key_view, return_index=True)
    return np.sort(first_idx).astype(np.int32)


def load_source_boards(
    source_path: Path,
    num_boards: int,
    *,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    base_lines: int,
    stationary: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads `(rows, lines, level)` from a harvest/anchor/pool `.npz`, validates, deduplicates, and subsamples."""
    with np.load(source_path, allow_pickle=False) as z:
        files = set(z.files)
        if "b_rows" in files and "b_lines" in files:
            rows = tp.checked_int_array(z["b_rows"], np.uint16, "source.b_rows")
            lines = tp.checked_int_array(z["b_lines"], np.int32, "source.b_lines")
            levels = (
                tp.checked_int_array(z["b_level"], np.int32, "source.b_level")
                if "b_level" in files
                else None
            )
        elif "rows" in files and "lines" in files:
            rows = tp.checked_int_array(z["rows"], np.uint16, "source.rows")
            lines = tp.checked_int_array(z["lines"], np.int32, "source.lines")
            levels = None
        else:
            raise ValueError(
                f"--source-npz {source_path} must contain (b_rows, b_lines) or (rows, lines); found {sorted(files)}"
            )
    if rows.ndim != 2 or rows.shape[1] != tp.BOARD_ROWS or rows.shape[0] == 0:
        raise ValueError(f"--source-npz rows shape invalid: {rows.shape}")
    n_tot = int(rows.shape[0])
    if lines.shape != (n_tot,):
        raise ValueError(f"--source-npz lines shape {lines.shape} != ({n_tot},)")
    if levels is not None and levels.shape != (n_tot,):
        raise ValueError(f"--source-npz level shape {levels.shape} != ({n_tot},)")

    if stationary:
        if int(lines.min()) != 0 or int(lines.max()) != 0:
            raise ValueError(
                f"stationary=True requires all source lines == 0, got [{int(lines.min())}, {int(lines.max())}]"
            )
        ok = rows.max(axis=1) < 0x3FF
    else:
        ok = (lines >= 0) & (lines < max_lines) & (rows.max(axis=1) < 0x3FF)
    idx_ok = np.flatnonzero(ok)
    if idx_ok.size == 0:
        raise ValueError(f"--source-npz {source_path} had 0 valid boards for regime max_lines={max_lines}")

    rows_ok = rows[idx_ok]
    lines_ok = lines[idx_ok]
    if levels is not None:
        levels_ok = levels[idx_ok]
        exp_lv = np.asarray(
            [tp.level_for_lines(start_level, fixed_level, base_lines, int(ln)) for ln in lines_ok],
            dtype=np.int32,
        )
        if not np.array_equal(levels_ok, exp_lv):
            bad_i = int(np.flatnonzero(levels_ok != exp_lv)[0])
            raise ValueError(
                f"--source-npz b_level mismatch at valid row {bad_i} (lines={int(lines_ok[bad_i])}): "
                f"got {int(levels_ok[bad_i])}, expected {int(exp_lv[bad_i])}"
            )
    else:
        levels_ok = np.asarray(
            [tp.level_for_lines(start_level, fixed_level, base_lines, int(ln)) for ln in lines_ok],
            dtype=np.int32,
        )

    uniq_idx = _dedup_rows_and_lines(rows_ok, lines_ok)
    rng = np.random.default_rng(seed)
    if uniq_idx.size > num_boards:
        sel = rng.choice(uniq_idx, size=num_boards, replace=False)
    else:
        sel = rng.permutation(uniq_idx)
    return rows_ok[sel].copy(), lines_ok[sel].copy(), levels_ok[sel].copy()


def collect_fresh_boards(
    lib: ctypes.CDLL,
    model: Any,
    fe: tp.BoardFeatureExtractor,
    seam_eval: tp.SeamPayoutEvaluator | None,
    *,
    num_boards: int,
    rollout_games: int,
    max_lines: int,
    rem_horizon: int,
    start_level: int,
    fixed_level: bool,
    base_lines: int,
    stationary: bool,
    score_unit: float,
    burst_game_frac: float,
    device: torch.device,
    max_batch: int,
    seed: int,
    input_speed: str = "das_qt",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collects unique diverse `(rows, lines, level)` positions via 1-ply play (+ bursts for NNB)."""
    if not tp.is_das_input_speed(input_speed):
        raise ValueError(f"collect_fresh_boards requires DAS+QT input_speed, got {input_speed!r}")
    is_rt18 = tp.is_rt18_input_speed(input_speed)
    if is_rt18 and burst_game_frac > 0.0:
        raise ValueError("--rollout-games with input_speed='das_qt_rt18' requires --burst-game-frac 0.0")
    rng = np.random.default_rng(seed)
    stats = None
    max_pieces = 600 if stationary else max(400, max_lines * 4)
    seen: set[bytes] = set()
    collected_r: list[np.ndarray] = []
    collected_l: list[int] = []
    collected_lv: list[int] = []

    tracker = (
        None
        if is_rt18
        else bt.OrganicBurstTracker(
            rollout_games,
            max_lines if not stationary else 100,
            max_pieces,
            burst_game_frac=burst_game_frac,
            burst_max_start=0,
            clean_frac=0.45,
            height_frac=0.35,
            rng=np.random.default_rng(seed + 17),
            early_frac=0.25,
        )
    )
    ep_len = np.zeros(rollout_games, dtype=np.int32)
    with tp.CppBatchEnv(
        lib,
        rollout_games,
        0 if stationary else max_lines,
        max_pieces,
        seed_frac=0.0,
        seed=seed,
        start_level=start_level,
        fixed_level=fixed_level,
        base_lines=base_lines,
        input_speed=input_speed,
        stationary=stationary,
    ) as env:
        for _tick in range(1200):
            tot = env.expand()
            if tot == 0:
                break
            has_cands = env.offsets[1:] > env.offsets[:-1]
            if is_rt18:
                tp.compute_rt18_plan_q_values(
                    env,
                    tot,
                    model,
                    fe,
                    0 if stationary else max_lines,
                    device,
                    max_batch,
                    False,
                    score_unit=score_unit,
                    use_train_reward=False,
                    seam_eval=seam_eval,
                    rem_horizon=0 if stationary else rem_horizon,
                    stationary=stationary,
                )
                assert env.plan_offsets is not None and env.plan_q is not None
                chosen_plan = np.zeros(rollout_games, dtype=np.int32)
                for i in range(rollout_games):
                    p0, p1 = int(env.plan_offsets[i]), int(env.plan_offsets[i + 1])
                    if p1 > p0:
                        chosen_plan[i] = int(np.argmax(env.plan_q[p0:p1]))
                nd = env.step_rt(chosen_plan, auto_reset=True)
                assert env.chosen_cand_local is not None
                g_idx = env.offsets[:-1] + env.chosen_cand_local
            else:
                q = ds.eval_candidates_q_dedup(
                    lib, model, fe,
                    env.rows[:tot], env.piece[:tot], env.lines[:tot], env.level[:tot],
                    env.reward[:tot], env.terminal[:tot], env.hit_line_cap[:tot],
                    max_lines=0 if stationary else max_lines,
                    score_unit=score_unit, device=device, max_batch=max_batch,
                    use_bf16=False, value_mode="next_piece", dedup=True,
                    stats=stats, ply_idx=0, seam_eval=seam_eval,
                    rem_horizon=0 if stationary else rem_horizon,
                    stationary=stationary, das=env.das[:tot],
                )
                chosen = np.zeros(rollout_games, dtype=np.int32)
                for i in range(rollout_games):
                    o0, o1 = int(env.offsets[i]), int(env.offsets[i + 1])
                    if o1 > o0:
                        chosen[i] = int(np.argmax(q[o0:o1]))
                assert tracker is not None
                tracker.apply_overrides(env, ep_len, chosen, regret=None)
                g_idx = env.offsets[:-1] + chosen
                nd = env.step(chosen, auto_reset=True)
            safe_g_idx = np.where(has_cands, g_idx, 0)
            sample_mask = (
                has_cands
                & (rng.random(rollout_games) < 0.08)
                & (env.terminal[safe_g_idx] == 0)
                & (env.hit_line_cap[safe_g_idx] == 0)
            )
            for i in np.flatnonzero(sample_mask):
                gi = int(safe_g_idx[i])
                ln = 0 if stationary else int(env.lines[gi])
                if (not stationary) and ln >= max_lines:
                    continue
                r = env.rows[gi]
                if int(r.max()) >= 0x3FF:
                    continue
                k = r.tobytes() + ln.to_bytes(4, "little", signed=True)
                if k not in seen:
                    seen.add(k)
                    collected_r.append(r.copy())
                    collected_l.append(ln)
                    collected_lv.append(int(env.level[gi]))
            ep_len += 1
            for k in range(nd):
                g = int(env.summaries[k].gameIdx)
                ep_len[g] = 0
                if tracker is not None:
                    tracker.reset_slot(g)
            if len(collected_r) >= num_boards * 3:
                break

    if not collected_r:
        raise RuntimeError("Fresh board collection produced zero boards")
    all_r = np.stack(collected_r, axis=0).astype(np.uint16)
    all_l = np.asarray(collected_l, dtype=np.int32)
    all_lv = np.asarray(collected_lv, dtype=np.int32)
    mh = board_max_height(all_r)
    bins = [(0, 6), (6, 10), (10, 14), (14, 21)]
    per_bin = max(1, num_boards // len(bins))
    picked: list[np.ndarray] = []
    leftover: list[np.ndarray] = []
    for lo, hi in bins:
        idx = np.flatnonzero((mh >= lo) & (mh < hi))
        rng.shuffle(idx)
        picked.append(idx[:per_bin])
        if idx.size > per_bin:
            leftover.append(idx[per_bin:])
    sel = np.concatenate(picked) if picked else np.empty(0, dtype=np.int64)
    if sel.size < num_boards and leftover:
        rem = np.concatenate(leftover)
        rng.shuffle(rem)
        sel = np.concatenate([sel, rem[: num_boards - sel.size]])
    rng.shuffle(sel)
    sel = sel[:num_boards]
    return all_r[sel], all_l[sel], all_lv[sel]


def _bootstrap_expected_v(
    model: Any,
    fe: tp.BoardFeatureExtractor,
    rows: np.ndarray,
    prev_piece: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    das: np.ndarray,
    *,
    max_lines: int,
    rem_horizon: int,
    stationary: bool,
    device: torch.device,
    max_batch: int,
    lib: ctypes.CDLL | None = None,
) -> np.ndarray:
    """Returns Rao-Blackwellized E_q[V_frozen(b, q)] clamped to [0, v_max]."""
    n = int(rows.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float32)
    if lib is not None and n > 1:
        v7, _ = tp.infer_all7_values_dedup(
            lib, model, fe, rows, lines, level,
            0 if stationary else max_lines,
            device, max_batch, False,
            rem_horizon=0 if stationary else rem_horizon,
            stationary=stationary,
            das_u8=das,
            dedup=True,
        )
    else:
        v7 = tp.infer_all7_values(
            model, fe, rows, lines, level,
            0 if stationary else max_lines,
            device, max_batch, False,
            rem_horizon=0 if stationary else rem_horizon,
            stationary=stationary,
            das_u8=das,
        )
    v7 = np.clip(v7, 0.0, float(model.head.v_max))
    # Spawn-colliding next pieces terminate immediately on the next step with 0 continuation.
    spawn_alive = (
        ((rows[:, 0:1] & tp.NES_SPAWN_ROW0_MASK[None, :]) == 0)
        & ((rows[:, 1:2] & tp.NES_SPAWN_ROW1_MASK[None, :]) == 0)
    )
    v7 = np.where(spawn_alive, v7, 0.0)
    return (tp.NES_TRANSITION_PROB[prev_piece] * v7).sum(axis=1).astype(np.float32)


def _bootstrap_realized_v(
    model: Any,
    fe: tp.BoardFeatureExtractor,
    rows: np.ndarray,
    next_piece: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    das: np.ndarray,
    *,
    max_lines: int,
    rem_horizon: int,
    stationary: bool,
    device: torch.device,
    max_batch: int,
    lib: ctypes.CDLL | None = None,
) -> np.ndarray:
    """Returns exact realized V_frozen(b, next_piece) clamped to [0, v_max] for RT-18 rollouts.

    In `das_qt_rt18`, the final placement on step t-1 was chosen AFTER revealing `next_piece` at
    frame 18, so bootstrapping on the realized `next_piece` preserves the exact RT correlation.
    """
    n = int(rows.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float32)
    np_arr = np.asarray(next_piece, dtype=np.int64)
    if int(np_arr.min()) < 0 or int(np_arr.max()) >= tp.NUM_PIECES:
        raise ValueError(
            f"_bootstrap_realized_v received out-of-range next_piece in [{int(np_arr.min())}, {int(np_arr.max())}]"
        )
    if lib is not None and n > 1:
        v7, _ = tp.infer_all7_values_dedup(
            lib, model, fe, rows, lines, level,
            0 if stationary else max_lines,
            device, max_batch, False,
            rem_horizon=0 if stationary else rem_horizon,
            stationary=stationary,
            das_u8=das,
            dedup=True,
        )
    else:
        v7 = tp.infer_all7_values(
            model, fe, rows, lines, level,
            0 if stationary else max_lines,
            device, max_batch, False,
            rem_horizon=0 if stationary else rem_horizon,
            stationary=stationary,
            das_u8=das,
        )
    v7 = np.clip(v7, 0.0, float(model.head.v_max))
    v_sel = v7[np.arange(n), np_arr]
    spawn_alive = (
        ((rows[:, 0] & tp.NES_SPAWN_ROW0_MASK[np_arr]) == 0)
        & ((rows[:, 1] & tp.NES_SPAWN_ROW1_MASK[np_arr]) == 0)
    )
    return np.where(spawn_alive, v_sel, 0.0).astype(np.float32)


def _record_arm_step_outcomes(
    env: tp.CppBatchEnv,
    active_mask: np.ndarray,
    counts: np.ndarray,
    chosen_local: np.ndarray,
    nd: int,
    rew_acc: np.ndarray,
    dead_out: np.ndarray,
    cap_out: np.ndarray,
    er: np.ndarray,
    el: np.ndarray,
    elv: np.ndarray,
    ep: np.ndarray,
    ed: np.ndarray,
    score_unit: float,
    end_next_p: np.ndarray | None,
) -> np.ndarray:
    offs = env.offsets
    for g in np.flatnonzero(active_mask):
        if int(counts[g]) > 0:
            gi = int(offs[g]) + int(chosen_local[g])
            rew_acc[g] += float(env.reward[gi]) / score_unit
            er[g] = env.rows[gi]
            el[g] = env.lines[gi]
            elv[g] = env.level[gi]
            ep[g] = env.piece[gi]
            ed[g] = env.das[gi]
            if int(env.hit_line_cap[gi]) == 1:
                cap_out[g] = True
            elif int(env.terminal[gi]) == 1:
                dead_out[g] = True
    for k in range(nd):
        s = env.summaries[k]
        gi = int(s.gameIdx)
        if active_mask[gi]:
            if bool(s.hitLineCap):
                cap_out[gi] = True
            elif bool(s.toppedOut):
                dead_out[gi] = True
    alive_after = active_mask & (~dead_out) & (~cap_out)
    if end_next_p is not None and bool(np.any(alive_after)):
        cur_p = env.get_cur_pieces()
        end_next_p[alive_after] = cur_p[alive_after]
    return alive_after


def _step_both_arms_1ply_joint(
    lib: ctypes.CDLL,
    env_a: tp.CppBatchEnv,
    env_b: tp.CppBatchEnv,
    model: Any,
    fe: tp.BoardFeatureExtractor,
    seam_eval: tp.SeamPayoutEvaluator | None,
    active_a: np.ndarray,
    active_b: np.ndarray,
    rew_a: np.ndarray,
    dead_a: np.ndarray,
    cap_a: np.ndarray,
    er_a: np.ndarray,
    el_a: np.ndarray,
    elv_a: np.ndarray,
    ep_a: np.ndarray,
    ed_a: np.ndarray,
    rew_b: np.ndarray,
    dead_b: np.ndarray,
    cap_b: np.ndarray,
    er_b: np.ndarray,
    el_b: np.ndarray,
    elv_b: np.ndarray,
    ep_b: np.ndarray,
    ed_b: np.ndarray,
    *,
    eff_max_lines: int,
    eff_rem_h: int,
    score_unit: float,
    stationary: bool,
    device: torch.device,
    max_batch: int,
    first_piece: np.ndarray | None = None,
    end_next_a: np.ndarray | None = None,
    end_next_b: np.ndarray | None = None,
) -> np.ndarray:
    """Jointly evaluates Arm A + Arm B candidates in one deduplicated MPS pass for 1-ply CRN steps."""
    m = int(active_a.shape[0])
    tot_a = env_a.expand()
    if tot_a == 0:
        if bool(np.any(active_a)):
            raise RuntimeError("env_a.expand() returned 0 candidates while active Arm A games remain")
        return np.zeros(m, dtype=np.bool_)
    tot_b = env_b.expand()
    if tot_b == 0 and bool(np.any(active_b)):
        raise RuntimeError("env_b.expand() returned 0 candidates while active Arm B games remain")

    counts_a = env_a.offsets[1:] - env_a.offsets[:-1]
    counts_b = env_b.offsets[1:] - env_b.offsets[:-1]
    if first_piece is not None:
        cap_g = np.flatnonzero(active_a & (counts_a > 0))
        if cap_g.size > 0:
            first_piece[cap_g] = env_a.piece[env_a.offsets[cap_g]]

    # Because stopped games are marked done in C++, every expanded candidate belongs to an active game.
    # Still intersect with active_a/active_b defensively in case a caller invokes this without mark_done.
    act_cands_a = np.repeat(active_a, counts_a) if tot_a > 0 else np.empty(0, dtype=bool)
    act_cands_b = np.repeat(active_b, counts_b) if tot_b > 0 else np.empty(0, dtype=bool)
    nt_a = np.flatnonzero((env_a.terminal[:tot_a] == 0) & act_cands_a)
    nt_b = np.flatnonzero((env_b.terminal[:tot_b] == 0) & act_cands_b) if tot_b > 0 else np.empty(0, dtype=np.int64)

    v_max_f = np.float32(model.head.v_max)
    v7_nt_a = np.empty((nt_a.size, tp.NUM_PIECES), dtype=np.float32)
    v7_nt_b = np.empty((nt_b.size, tp.NUM_PIECES), dtype=np.float32)
    if nt_a.size > 0 or nt_b.size > 0:
        if nt_a.size > 0 and nt_b.size > 0:
            rows_cat = np.concatenate([env_a.rows[nt_a], env_b.rows[nt_b]], axis=0)
            lines_cat = np.concatenate([env_a.lines[nt_a], env_b.lines[nt_b]], axis=0)
            level_cat = np.concatenate([env_a.level[nt_a], env_b.level[nt_b]], axis=0)
            das_cat = np.concatenate([env_a.das[nt_a], env_b.das[nt_b]], axis=0)
        elif nt_a.size > 0:
            rows_cat, lines_cat, level_cat, das_cat = (
                env_a.rows[nt_a], env_a.lines[nt_a], env_a.level[nt_a], env_a.das[nt_a]
            )
        else:
            rows_cat, lines_cat, level_cat, das_cat = (
                env_b.rows[nt_b], env_b.lines[nt_b], env_b.level[nt_b], env_b.das[nt_b]
            )
        v7_both, _ = tp.infer_all7_values_dedup(
            lib, model, fe, rows_cat, lines_cat, level_cat, eff_max_lines, device, max_batch, False,
            rem_horizon=eff_rem_h, stationary=stationary, das_u8=das_cat, dedup=True,
        )
        v7_both = np.maximum(v7_both, np.float32(0.0))
        if nt_a.size > 0:
            v7_nt_a = v7_both[: nt_a.size]
        if nt_b.size > 0:
            v7_nt_b = v7_both[nt_a.size :]

    cap_a_idx = (
        np.flatnonzero((env_a.hit_line_cap[:tot_a] == 1) & act_cands_a)
        if seam_eval is not None
        else np.empty(0, dtype=np.int64)
    )
    cap_b_idx = (
        np.flatnonzero((env_b.hit_line_cap[:tot_b] == 1) & act_cands_b)
        if (seam_eval is not None and tot_b > 0)
        else np.empty(0, dtype=np.int64)
    )
    seam_a = np.empty(cap_a_idx.size, dtype=np.float32)
    seam_b = np.empty(cap_b_idx.size, dtype=np.float32)
    if seam_eval is not None and (cap_a_idx.size > 0 or cap_b_idx.size > 0):
        if cap_a_idx.size > 0 and cap_b_idx.size > 0:
            sr = np.concatenate([env_a.rows[cap_a_idx], env_b.rows[cap_b_idx]], axis=0)
            sp = np.concatenate([env_a.piece[cap_a_idx], env_b.piece[cap_b_idx]], axis=0)
            sl = np.concatenate([env_a.lines[cap_a_idx], env_b.lines[cap_b_idx]], axis=0)
            sd = np.concatenate([env_a.das[cap_a_idx], env_b.das[cap_b_idx]], axis=0)
        elif cap_a_idx.size > 0:
            sr, sp, sl, sd = (
                env_a.rows[cap_a_idx], env_a.piece[cap_a_idx], env_a.lines[cap_a_idx], env_a.das[cap_a_idx]
            )
        else:
            sr, sp, sl, sd = (
                env_b.rows[cap_b_idx], env_b.piece[cap_b_idx], env_b.lines[cap_b_idx], env_b.das[cap_b_idx]
            )
        sv = seam_eval.eval_handoffs(sr, sp, sl, eff_max_lines, score_unit, das_u8=sd)
        if cap_a_idx.size > 0:
            seam_a = sv[: cap_a_idx.size]
        if cap_b_idx.size > 0:
            seam_b = sv[cap_a_idx.size :]

    def _finish_arm(
        env: tp.CppBatchEnv,
        tot: int,
        counts: np.ndarray,
        act_mask: np.ndarray,
        nt_idx: np.ndarray,
        v7_nt: np.ndarray,
        cap_idx: np.ndarray,
        seam_vals: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        if env.is_rt18:
            v7_all = np.zeros((tot, tp.NUM_PIECES), dtype=np.float32)
            if nt_idx.size > 0:
                v7_all[nt_idx] = v7_nt
            if cap_idx.size > 0:
                v7_all[cap_idx, :] = seam_vals[:, None]
            env.score_rt_plans(v7_all, score_unit, use_train_reward=False)
            assert env.plan_offsets is not None and env.plan_q is not None
            chosen_plan = np.zeros(m, dtype=np.int32)
            for g in np.flatnonzero(act_mask):
                p0, p1 = int(env.plan_offsets[g]), int(env.plan_offsets[g + 1])
                if p1 > p0:
                    chosen_plan[g] = int(np.argmax(env.plan_q[p0:p1]))
            nd = env.step_rt(chosen_plan, auto_reset=False)
            assert env.chosen_cand_local is not None
            return env.chosen_cand_local, nd
        v_cont = np.zeros(tot, dtype=np.float32)
        if nt_idx.size > 0:
            v7_c = np.minimum(v7_nt, v_max_f)
            v_cont[nt_idx] = (v7_c * tp.NES_TRANSITION_PROB[env.piece[nt_idx]]).sum(axis=1, dtype=np.float32)
        if cap_idx.size > 0:
            v_cont[cap_idx] = seam_vals
        dead_mask = (env.terminal[:tot] == 1) & (env.hit_line_cap[:tot] == 0)
        if bool(np.any(dead_mask)):
            v_cont[dead_mask] = tp.DEAD_SPAWN_TIEBREAK
        q = env.reward[:tot] * np.float32(1.0 / score_unit) + v_cont
        chosen = np.zeros(m, dtype=np.int32)
        for g in np.flatnonzero(act_mask):
            o0, o1 = int(env.offsets[g]), int(env.offsets[g + 1])
            if o1 > o0:
                chosen[g] = int(np.argmax(q[o0:o1]))
        nd = env.step(chosen, auto_reset=False)
        return chosen, nd

    chosen_a, nd_a = _finish_arm(env_a, tot_a, counts_a, active_a, nt_a, v7_nt_a, cap_a_idx, seam_a)
    alive_a = _record_arm_step_outcomes(
        env_a, active_a, counts_a, chosen_a, nd_a,
        rew_a, dead_a, cap_a, er_a, el_a, elv_a, ep_a, ed_a, score_unit, end_next_a,
    )
    if bool(np.any(active_b)):
        chosen_b, nd_b = _finish_arm(env_b, tot_b, counts_b, active_b, nt_b, v7_nt_b, cap_b_idx, seam_b)
        _record_arm_step_outcomes(
            env_b, active_b, counts_b, chosen_b, nd_b,
            rew_b, dead_b, cap_b, er_b, el_b, elv_b, ep_b, ed_b, score_unit, end_next_b,
        )
    return alive_a


def _step_one_arm_active_only(
    lib: ctypes.CDLL,
    env: tp.CppBatchEnv,
    model: Any,
    fe: tp.BoardFeatureExtractor,
    seam_eval: tp.SeamPayoutEvaluator | None,
    active_mask: np.ndarray,
    rew_acc: np.ndarray,
    dead_out: np.ndarray,
    cap_out: np.ndarray,
    er: np.ndarray,
    el: np.ndarray,
    elv: np.ndarray,
    ep: np.ndarray,
    ed: np.ndarray,
    *,
    eff_max_lines: int,
    eff_rem_h: int,
    score_unit: float,
    stationary: bool,
    device: torch.device,
    max_batch: int,
    first_piece: np.ndarray | None = None,
    end_next_p: np.ndarray | None = None,
    rt_search_cfg: ds.DeepSearchConfig | None = None,
    start_level: int = 18,
    fixed_level: bool = False,
    base_lines: int = 0,
) -> np.ndarray:
    """Advances active games by 1 greedy move (1-ply or RT-18 2-ply), running NN inference ONLY on active games."""
    m = int(active_mask.shape[0])
    tot = env.expand()
    if tot == 0:
        if bool(np.any(active_mask)):
            raise RuntimeError("env.expand() returned 0 candidates while active games remain")
        return np.zeros(m, dtype=np.bool_)

    offs = env.offsets
    counts = offs[1:] - offs[:-1]
    if first_piece is not None:
        cap_g = np.flatnonzero(active_mask & (counts > 0))
        if cap_g.size > 0:
            first_piece[cap_g] = env.piece[offs[cap_g]]

    # Slice strictly active games' candidates before running MPS inference so stopped
    # games never consume MPS compute or trigger ghost seam evaluations.
    all_active = bool(active_mask.all())
    if env.is_rt18:
        if rt_search_cfg is not None:
            rt_search_cfg.validate()
            if rt_search_cfg.depth not in (1, 2):
                raise ValueError(
                    f"_step_one_arm_active_only supports RT-18 depth 1 or 2, got depth={rt_search_cfg.depth}"
                )
            eff_cfg = rt_search_cfg if rt_search_cfg.depth == 2 else _RT18_1PLY_CFG
        else:
            eff_cfg = _RT18_1PLY_CFG
        ds.compute_rt18_deep_plan_q_values(
            lib,
            env,
            tot,
            model,
            fe,
            eff_cfg,
            max_lines=eff_max_lines,
            start_level=start_level,
            fixed_level=fixed_level,
            score_unit=score_unit,
            device=device,
            max_batch=max_batch,
            use_bf16=False,
            stats=None,
            base_lines=base_lines,
            seam_eval=seam_eval,
            rem_horizon=eff_rem_h,
            stationary=stationary,
            active_games_mask=None if all_active else active_mask,
        )
        assert env.plan_offsets is not None and env.plan_q is not None
        chosen_plan = np.zeros(m, dtype=np.int32)
        for g in np.flatnonzero(active_mask):
            p0, p1 = int(env.plan_offsets[g]), int(env.plan_offsets[g + 1])
            if p1 > p0:
                chosen_plan[g] = int(np.argmax(env.plan_q[p0:p1]))
        nd = env.step_rt(chosen_plan, auto_reset=False)
        assert env.chosen_cand_local is not None
        chosen_local = env.chosen_cand_local
    else:
        chosen = np.zeros(m, dtype=np.int32)
        if all_active:
            q_act = ds.eval_candidates_q_dedup(
                lib, model, fe,
                env.rows[:tot], env.piece[:tot], env.lines[:tot], env.level[:tot],
                env.reward[:tot], env.terminal[:tot], env.hit_line_cap[:tot],
                max_lines=eff_max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
                use_bf16=False, value_mode="next_piece", dedup=True, stats=None, ply_idx=0,
                seam_eval=seam_eval, rem_horizon=eff_rem_h, stationary=stationary, das=env.das[:tot],
            )
        else:
            cand_active = np.repeat(active_mask, counts)
            act_cands = np.flatnonzero(cand_active)
            if act_cands.size == 0:
                q_act = np.empty(0, dtype=np.float32)
            else:
                q_act = ds.eval_candidates_q_dedup(
                    lib, model, fe,
                    env.rows[act_cands], env.piece[act_cands], env.lines[act_cands], env.level[act_cands],
                    env.reward[act_cands], env.terminal[act_cands], env.hit_line_cap[act_cands],
                    max_lines=eff_max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
                    use_bf16=False, value_mode="next_piece", dedup=True, stats=None, ply_idx=0,
                    seam_eval=seam_eval, rem_horizon=eff_rem_h, stationary=stationary, das=env.das[act_cands],
                )
        if q_act.size > 0:
            pos = 0
            for g in np.flatnonzero(active_mask):
                cnt = int(counts[g])
                if cnt > 0:
                    chosen[g] = int(np.argmax(q_act[pos : pos + cnt]))
                    pos += cnt
        nd = env.step(chosen, auto_reset=False)
        chosen_local = chosen

    return _record_arm_step_outcomes(
        env, active_mask, counts, chosen_local, nd,
        rew_acc, dead_out, cap_out, er, el, elv, ep, ed, score_unit, end_next_p,
    )


def run_paired_crn_batch(
    lib: ctypes.CDLL,
    model: Any,
    fe: tp.BoardFeatureExtractor,
    seam_eval: tp.SeamPayoutEvaluator | None,
    rows: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    das_a: np.ndarray,
    *,
    ref_das: int,
    stop_das: int,
    horizon: int,
    max_lines: int,
    rem_horizon: int,
    start_level: int,
    fixed_level: bool,
    base_lines: int,
    stationary: bool,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    seed: int,
    envs: tuple[tp.CppBatchEnv, tp.CppBatchEnv] | None = None,
    v_ref_batch: np.ndarray | None = None,
    input_speed: str = "das_qt",
    rt_search_cfg: ds.DeepSearchConfig | None = None,
) -> dict[str, np.ndarray]:
    """Runs one synchronized CRN batch comparing `das_a` vs `ref_das` for the exact same step counts `t`."""
    if not tp.is_das_input_speed(input_speed):
        raise ValueError(f"run_paired_crn_batch requires DAS+QT input_speed, got {input_speed!r}")
    is_rt18 = tp.is_rt18_input_speed(input_speed)
    if rt_search_cfg is not None:
        if not is_rt18:
            raise ValueError(
                f"run_paired_crn_batch rt_search_cfg is only supported for input_speed='das_qt_rt18', got {input_speed!r}"
            )
        rt_search_cfg.validate()
        if rt_search_cfg.depth not in (1, 2):
            raise ValueError(
                f"run_paired_crn_batch supports RT-18 depth 1 or 2, got depth={rt_search_cfg.depth}"
            )
    m = int(rows.shape[0])
    das_b = np.full(m, ref_das, dtype=np.uint8)
    prev_init = np.full(m, 0xFF, dtype=np.uint8)
    eff_max_lines = 0 if stationary else max_lines
    eff_rem_h = 0 if stationary else rem_horizon

    first_piece = np.full(m, 0xFF, dtype=np.uint8)
    rew_a = np.zeros(m, dtype=np.float64)
    rew_b = np.zeros(m, dtype=np.float64)
    steps_t = np.zeros(m, dtype=np.int32)
    done_a = np.zeros(m, dtype=np.bool_)
    dead_a = np.zeros(m, dtype=np.bool_)
    cap_a = np.zeros(m, dtype=np.bool_)
    dead_b = np.zeros(m, dtype=np.bool_)
    cap_b = np.zeros(m, dtype=np.bool_)
    recovered_a = np.zeros(m, dtype=np.bool_)
    merged = np.zeros(m, dtype=np.bool_)

    end_rows_a = rows.copy()
    end_lines_a = lines.copy()
    end_level_a = level.copy()
    end_prev_a = np.zeros(m, dtype=np.uint8)
    end_das_a = das_a.copy()
    end_next_a = np.full(m, 0xFF, dtype=np.uint8)

    end_rows_b = rows.copy()
    end_lines_b = lines.copy()
    end_level_b = level.copy()
    end_prev_b = np.zeros(m, dtype=np.uint8)
    end_das_b = das_b.copy()
    end_next_b = np.full(m, 0xFF, dtype=np.uint8)

    own_envs = envs is None
    if own_envs:
        env_a = tp.CppBatchEnv(
            lib, m, eff_max_lines, horizon + 1, seed_frac=0.0, seed=seed,
            start_level=start_level, fixed_level=fixed_level, base_lines=base_lines,
            input_speed=input_speed, stationary=stationary,
        )
        env_b = tp.CppBatchEnv(
            lib, m, eff_max_lines, horizon + 1, seed_frac=0.0, seed=seed,
            start_level=start_level, fixed_level=fixed_level, base_lines=base_lines,
            input_speed=input_speed, stationary=stationary,
        )
    else:
        assert envs is not None
        env_a, env_b = envs
        if env_a.num_games != m or env_b.num_games != m:
            raise ValueError(f"Reused env size ({env_a.num_games}, {env_b.num_games}) != batch size {m}")
        if env_a.input_speed != input_speed or env_b.input_speed != input_speed:
            raise ValueError(
                f"Reused env input_speed ({env_a.input_speed!r}, {env_b.input_speed!r}) != {input_speed!r}"
            )

    try:
        imm_a = env_a.reset_from_boards(seed, rows, lines, level, prev_init, das=das_a)
        imm_b = env_b.reset_from_boards(seed, rows, lines, level, prev_init, das=das_b)
        for k in range(imm_a):
            s = env_a.summaries[k]
            g = int(s.gameIdx)
            first_piece[g] = np.uint8(s.nextPiece)
            done_a[g] = True
            dead_a[g] = True
        for k in range(imm_b):
            s = env_b.summaries[k]
            g = int(s.gameIdx)
            if int(first_piece[g]) == 0xFF:
                first_piece[g] = np.uint8(s.nextPiece)
            dead_b[g] = True

        if bool(np.any(done_a)):
            env_a.mark_done(done_a)
            env_b.mark_done(done_a | dead_b | cap_b)

        use_joint_1ply = (rt_search_cfg is None) or (rt_search_cfg.depth == 1)
        step_a_active = ~done_a
        for step_idx in range(horizon):
            if not bool(np.any(step_a_active)):
                break
            step_b_active = step_a_active & (~dead_b) & (~cap_b)
            if use_joint_1ply:
                alive_a = _step_both_arms_1ply_joint(
                    lib, env_a, env_b, model, fe, seam_eval,
                    step_a_active, step_b_active,
                    rew_a, dead_a, cap_a, end_rows_a, end_lines_a, end_level_a, end_prev_a, end_das_a,
                    rew_b, dead_b, cap_b, end_rows_b, end_lines_b, end_level_b, end_prev_b, end_das_b,
                    eff_max_lines=eff_max_lines, eff_rem_h=eff_rem_h, score_unit=score_unit,
                    stationary=stationary, device=device, max_batch=max_batch,
                    first_piece=first_piece if step_idx == 0 else None,
                    end_next_a=end_next_a if is_rt18 else None,
                    end_next_b=end_next_b if is_rt18 else None,
                )
            else:
                alive_a = _step_one_arm_active_only(
                    lib, env_a, model, fe, seam_eval, step_a_active, rew_a, dead_a, cap_a,
                    end_rows_a, end_lines_a, end_level_a, end_prev_a, end_das_a,
                    eff_max_lines=eff_max_lines, eff_rem_h=eff_rem_h, score_unit=score_unit,
                    stationary=stationary, device=device, max_batch=max_batch,
                    first_piece=first_piece if step_idx == 0 else None,
                    end_next_p=end_next_a if is_rt18 else None,
                    rt_search_cfg=rt_search_cfg,
                    start_level=start_level, fixed_level=fixed_level, base_lines=base_lines,
                )
                if bool(np.any(step_b_active)):
                    _step_one_arm_active_only(
                        lib, env_b, model, fe, seam_eval, step_b_active, rew_b, dead_b, cap_b,
                        end_rows_b, end_lines_b, end_level_b, end_prev_b, end_das_b,
                        eff_max_lines=eff_max_lines, eff_rem_h=eff_rem_h, score_unit=score_unit,
                        stationary=stationary, device=device, max_batch=max_batch,
                        first_piece=None,
                        end_next_p=end_next_b if is_rt18 else None,
                        rt_search_cfg=rt_search_cfg,
                        start_level=start_level, fixed_level=fixed_level, base_lines=base_lines,
                    )
            steps_t[step_a_active] = step_idx + 1
            surv_both = alive_a & (~dead_b) & (~cap_b)
            now_merged = np.zeros(m, dtype=np.bool_)
            if bool(np.any(surv_both)):
                sb = np.flatnonzero(surv_both)
                eq_sb = (
                    np.all(end_rows_a[sb] == end_rows_b[sb], axis=1)
                    & (end_lines_a[sb] == end_lines_b[sb])
                    & (end_level_a[sb] == end_level_b[sb])
                    & (end_das_a[sb] == end_das_b[sb])
                    & (end_prev_a[sb] == end_prev_b[sb])
                    & np.isclose(rew_a[sb], rew_b[sb], rtol=0.0, atol=1e-6)
                )
                if is_rt18:
                    eq_sb = eq_sb & (end_next_a[sb] == end_next_b[sb])
                now_merged[sb] = eq_sb
            merged |= now_merged
            reached_das = alive_a & (end_das_a >= stop_das)
            recovered_a |= reached_das
            done_a |= (~alive_a) | reached_das | now_merged
            env_a.mark_done(done_a)
            env_b.mark_done(done_a | dead_b | cap_b)
            step_a_active = ~done_a
    finally:
        if own_envs:
            env_a.close()
            env_b.close()

    val_a = rew_a.copy()
    val_b = rew_b.copy()

    # Exact zero-noise shortcut for merged pairs: both arms share identical state, reward, and continuation.
    unmerged = ~merged
    surv_a = unmerged & (~dead_a) & (~cap_a)
    surv_b_stepped = unmerged & (~dead_b) & (~cap_b) & (steps_t > 0)
    surv_b_imm0 = unmerged & (~dead_b) & (~cap_b) & (steps_t == 0)

    # Combine surviving Arm A and stepped Arm B into one batched bootstrap call.
    ia = np.flatnonzero(surv_a)
    ib = np.flatnonzero(surv_b_stepped)
    def _cat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if ia.size > 0 and ib.size > 0:
            return np.concatenate([a[ia], b[ib]], axis=0)
        return a[ia] if ia.size > 0 else b[ib]

    if ia.size > 0 or ib.size > 0:
        if is_rt18:
            v_boot = _bootstrap_realized_v(
                model, fe,
                _cat(end_rows_a, end_rows_b),
                _cat(end_next_a, end_next_b),
                _cat(end_lines_a, end_lines_b),
                _cat(end_level_a, end_level_b),
                _cat(end_das_a, end_das_b),
                max_lines=max_lines, rem_horizon=rem_horizon, stationary=stationary,
                device=device, max_batch=max_batch, lib=lib,
            )
        else:
            v_boot = _bootstrap_expected_v(
                model, fe,
                _cat(end_rows_a, end_rows_b),
                _cat(end_prev_a, end_prev_b),
                _cat(end_lines_a, end_lines_b),
                _cat(end_level_a, end_level_b),
                _cat(end_das_a, end_das_b),
                max_lines=max_lines, rem_horizon=rem_horizon, stationary=stationary,
                device=device, max_batch=max_batch, lib=lib,
            )
        if ia.size > 0:
            val_a[ia] += v_boot[: ia.size]
        if ib.size > 0:
            val_b[ib] += v_boot[ia.size :]

    # If Arm A immediately spawn-died while Arm B survived (steps_t == 0), evaluate V_frozen directly
    # on the drawn `first_piece[g]` instead of dummy `end_prev_b[g] = 0`.
    if bool(np.any(surv_b_imm0)):
        i0 = np.flatnonzero(surv_b_imm0)
        if v_ref_batch is not None:
            q0_arr = first_piece[i0]
            ok_q = q0_arr < tp.NUM_PIECES
            if bool(np.any(ok_q)):
                gi_ok = i0[ok_q]
                val_b[gi_ok] += v_ref_batch[gi_ok, q0_arr[ok_q]].astype(np.float64)
        else:
            v7_0 = tp.infer_all7_values(
                model, fe, rows[i0], lines[i0], level[i0],
                eff_max_lines, device, max_batch, False,
                rem_horizon=eff_rem_h, stationary=stationary, das_u8=das_b[i0],
            )
            v7_0 = np.clip(v7_0, 0.0, float(model.head.v_max))
            for local_k, g in enumerate(i0):
                q0 = int(first_piece[g])
                if 0 <= q0 < tp.NUM_PIECES:
                    val_b[g] += float(v7_0[local_k, q0])

    if seam_eval is not None:
        ia_c = np.flatnonzero(cap_a)
        ib_c = np.flatnonzero(cap_b)
        if ia_c.size > 0 or ib_c.size > 0:
            def _cat_c(a: np.ndarray, b: np.ndarray) -> np.ndarray:
                if ia_c.size > 0 and ib_c.size > 0:
                    return np.concatenate([a[ia_c], b[ib_c]], axis=0)
                return a[ia_c] if ia_c.size > 0 else b[ib_c]

            v_seam = seam_eval.eval_handoffs(
                _cat_c(end_rows_a, end_rows_b),
                _cat_c(end_prev_a, end_prev_b),
                _cat_c(end_lines_a, end_lines_b),
                max_lines,
                score_unit,
                das_u8=_cat_c(end_das_a, end_das_b),
            )
            if ia_c.size > 0:
                val_a[ia_c] += v_seam[: ia_c.size]
            if ib_c.size > 0:
                val_b[ib_c] += v_seam[ia_c.size :]

    delta = np.where(merged, 0.0, val_a - val_b).astype(np.float64)
    trunc_low_das = (~dead_a) & (~cap_a) & (~merged) & (end_das_a < stop_das)
    return {
        "first_piece": first_piece,
        "val_a": val_a,
        "val_b": val_b,
        "delta": delta,
        "steps_t": steps_t,
        "dead_a": dead_a,
        "cap_a": cap_a,
        "recovered_a": recovered_a,
        "trunc_low_das": trunc_low_das,
        "merged": merged,
    }


def save_anchor_atomic(out_path: Path, payload: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    """Atomically writes paired `.npz` and `.meta.json` using PID-scoped temp files and fsync."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_path.with_suffix(".meta.json")
    tmp_npz = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    tmp_meta = meta_path.with_name(f"{meta_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_npz.open("wb") as f_npz:
            np.savez_compressed(f_npz, **payload)
            f_npz.flush()
            os.fsync(f_npz.fileno())
        with tmp_meta.open("w", encoding="utf-8") as f_m:
            json.dump(meta, f_m, indent=2, allow_nan=False)
            f_m.write("\n")
            f_m.flush()
            os.fsync(f_m.fileno())
        os.replace(tmp_npz, out_path)
        os.replace(tmp_meta, meta_path)
    finally:
        for p in (tmp_npz, tmp_meta):
            if p.exists():
                p.unlink(missing_ok=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Harvest Option-2A CRN paired-differential low-DAS anchor buffer.")
    p.add_argument("--ckpt", required=True, help="Frozen DAS+QT teacher checkpoint (.pt)")
    p.add_argument("--delta-das-ckpt", default="", help="Optional frozen DeltaDasNet checkpoint to wrap base model via FactorizedDasModel")
    p.add_argument(
        "--allow-cross-speed-delta-das",
        action="store_true",
        help="Explicit opt-in to pair a das_qt DeltaDasNet with das_qt_rt18 rollouts (all other regime keys still strictly checked)",
    )
    p.add_argument(
        "--eval-input-speed",
        default="",
        choices=["", "das_qt", "das_qt_rt18"],
        help="Optional explicit override of rollout physics input_speed (defaults to checkpoint input_speed)",
    )
    p.add_argument("--fp16-trunk", action="store_true", help="Run base model trunk in fp16 on MPS/CUDA (~1.9x faster CRN rollouts)")
    p.add_argument("--search-mode", default="1ply", choices=("1ply", "2ply"), help="Rollout search depth ('2ply' supported for das_qt_rt18)")
    p.add_argument("--ply2-k1", type=int, default=12, help="Ply-1 candidate cap for RT-18 2-ply CRN rollouts (0 = all)")
    p.add_argument("--ply2-mode", default="rt18", choices=("rt18", "nnb"), help="Ply-2 expansion physics for RT-18 2-ply CRN rollouts")
    p.add_argument("--ply2-max-parents-chunk", type=int, default=64, help="Parent chunk size for RT-18 2-ply CRN rollouts")
    p.add_argument("--seam-ckpt", default="", help="Optional frozen killscreen seam checkpoint (.pt)")
    p.add_argument("--out-path", required=True, help="Output .npz path (writes paired .meta.json)")
    p.add_argument("--source-npz", default="", help="Optional source .npz (b_rows/b_lines or rows/lines) to sample boards from")
    p.add_argument("--rollout-games", type=int, default=0, help="If >0 (and no --source-npz), collect fresh boards via live play")
    p.add_argument("--burst-game-frac", type=float, default=0.25, help="Burst fraction when collecting fresh boards")
    p.add_argument("--num-boards", type=int, default=1200, help="Unique base boards sampled before expanding across --test-das")
    p.add_argument("--test-das", default="5,10", help="Comma-separated low DAS charges to calibrate against --ref-das")
    p.add_argument("--ref-das", type=int, default=15, help="Reference full DAS charge rolled out in parallel (0..16, default 15)")
    p.add_argument("--stop-das", type=int, default=15, help="Stop Arm A once ending DAS reaches >= this threshold (must be <= --ref-das)")
    p.add_argument("--rollouts-per-board", type=int, default=14, help="Paired CRN rollouts per (board, test_das)")
    p.add_argument("--horizon", type=int, default=12, help="Max rollout steps before stopping both arms")
    p.add_argument("--batch-size", type=int, default=128, help="Concurrent CRN pairs per batch")
    p.add_argument("--max-infer-batch", type=int, default=6144)
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--overwrite", action="store_true")
    return p


def validate_args(args: argparse.Namespace) -> list[int]:
    test_das = parse_das_list(args.test_das)
    if not (0 <= args.ref_das <= tp.DAS_MAX_CHARGE):
        raise ValueError(f"--ref-das must be in [0, {tp.DAS_MAX_CHARGE}], got {args.ref_das}")
    if not (1 <= args.stop_das <= tp.DAS_MAX_CHARGE):
        raise ValueError(f"--stop-das must be in [1, {tp.DAS_MAX_CHARGE}], got {args.stop_das}")
    if args.stop_das > args.ref_das:
        raise ValueError(f"--stop-das={args.stop_das} cannot exceed --ref-das={args.ref_das}")
    if args.ref_das in test_das:
        raise ValueError(f"--ref-das={args.ref_das} cannot appear inside --test-das={test_das}")
    if any(d > args.ref_das for d in test_das):
        raise ValueError(f"--test-das={test_das} must all be < --ref-das={args.ref_das}")
    for flag, val in (
        ("--num-boards", args.num_boards),
        ("--rollouts-per-board", args.rollouts_per_board),
        ("--horizon", args.horizon),
        ("--batch-size", args.batch_size),
        ("--max-infer-batch", args.max_infer_batch),
    ):
        if int(val) <= 0:
            raise ValueError(f"{flag} must be > 0, got {val}")
    if int(args.seed) < 0:
        raise ValueError(f"--seed must be >= 0, got {args.seed}")
    if int(args.rollout_games) < 0:
        raise ValueError(f"--rollout-games must be >= 0, got {args.rollout_games}")
    has_src = bool(str(args.source_npz).strip())
    has_ro = int(args.rollout_games) > 0
    if has_src == has_ro:
        raise ValueError("Specify exactly one of --source-npz or --rollout-games > 0")
    if not (0.0 <= args.burst_game_frac <= 1.0):
        raise ValueError(f"--burst-game-frac must be in [0, 1], got {args.burst_game_frac}")
    if bool(getattr(args, "allow_cross_speed_delta_das", False)) and not str(getattr(args, "delta_das_ckpt", "")).strip():
        raise ValueError("--allow-cross-speed-delta-das requires --delta-das-ckpt")
    if int(getattr(args, "ply2_k1", 12)) == 1 or int(getattr(args, "ply2_k1", 12)) < 0:
        raise ValueError(f"--ply2-k1 must be 0 (all) or >= 2, got {getattr(args, 'ply2_k1', 12)}")
    if int(getattr(args, "ply2_max_parents_chunk", 64)) <= 0:
        raise ValueError("--ply2-max-parents-chunk must be > 0")
    sm = str(getattr(args, "search_mode", "1ply"))
    if sm not in ("1ply", "2ply"):
        raise ValueError(f"--search-mode must be '1ply' or '2ply', got {sm!r}")
    p2m = str(getattr(args, "ply2_mode", "rt18"))
    if p2m not in ("rt18", "nnb"):
        raise ValueError(f"--ply2-mode must be 'rt18' or 'nnb', got {p2m!r}")
    eval_spd = str(getattr(args, "eval_input_speed", "") or "").strip()
    if eval_spd and eval_spd not in ("das_qt", "das_qt_rt18"):
        raise ValueError(f"--eval-input-speed must be 'das_qt' or 'das_qt_rt18', got {eval_spd!r}")
    if sm == "2ply" and eval_spd == "das_qt":
        raise ValueError("--search-mode 2ply is only supported for --eval-input-speed das_qt_rt18")
    return test_das


def main() -> None:
    args = build_arg_parser().parse_args()
    test_das = validate_args(args)
    out_path = Path(args.out_path).expanduser().resolve()
    ckpt_path = Path(args.ckpt).expanduser().resolve()
    dd_raw = str(getattr(args, "delta_das_ckpt", "")).strip()
    dd_path = Path(dd_raw).expanduser().resolve() if dd_raw else None
    seam_raw = str(args.seam_ckpt).strip()
    seam_path = Path(seam_raw).expanduser().resolve() if seam_raw else None
    src_raw = str(args.source_npz).strip()
    src_path = Path(src_raw).expanduser().resolve() if src_raw else None

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"--ckpt not found: {ckpt_path}")
    if dd_path is not None and not dd_path.is_file():
        raise FileNotFoundError(f"--delta-das-ckpt not found: {dd_path}")
    if seam_path is not None and not seam_path.is_file():
        raise FileNotFoundError(f"--seam-ckpt not found: {seam_path}")
    if src_path is not None and not src_path.is_file():
        raise FileNotFoundError(f"--source-npz not found: {src_path}")
    if out_path.suffix != ".npz":
        raise ValueError(f"--out-path must end with '.npz', got {out_path}")
    meta_path = out_path.with_suffix(".meta.json")
    if out_path.parent.exists() and not out_path.parent.is_dir():
        raise NotADirectoryError(f"--out-path parent is not a directory: {out_path.parent}")
    if out_path.exists() and out_path.is_dir():
        raise IsADirectoryError(f"--out-path is a directory: {out_path}")
    if meta_path.exists() and meta_path.is_dir():
        raise IsADirectoryError(f"Metadata path is a directory: {meta_path}")
    for lbl, inp_p in (
        ("--ckpt", ckpt_path),
        ("--delta-das-ckpt", dd_path),
        ("--seam-ckpt", seam_path),
        ("--source-npz", src_path),
    ):
        if inp_p is not None and out_path == inp_p:
            raise ValueError(f"Refusing to overwrite input {lbl}: {out_path}")
    if not args.overwrite:
        if out_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing {out_path} (pass --overwrite)")
        if meta_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing {meta_path} (pass --overwrite)")

    t0 = time.time()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for req_k in _REQUIRED_CKPT_KEYS:
        if req_k not in ck or ck[req_k] is None:
            raise ValueError(f"Checkpoint {ckpt_path} missing required key {req_k!r}")
    ckpt_inp_spd = str(ck.get("input_speed", "10hz"))
    if not tp.is_das_input_speed(ckpt_inp_spd):
        raise ValueError(
            f"harvest_crn_das_anchor requires a DAS+QT checkpoint (das_qt or das_qt_rt18), "
            f"got input_speed={ckpt_inp_spd!r}"
        )
    eval_inp_spd = str(getattr(args, "eval_input_speed", "") or "").strip() or ckpt_inp_spd
    if not tp.is_das_input_speed(eval_inp_spd):
        raise ValueError(f"--eval-input-speed must be a DAS+QT input speed, got {eval_inp_spd!r}")
    if tp.is_rt18_input_speed(eval_inp_spd) and int(args.rollout_games) > 0 and float(args.burst_game_frac) > 0.0:
        raise ValueError("--rollout-games with eval_input_speed='das_qt_rt18' requires --burst-game-frac 0.0")
    search_mode = str(getattr(args, "search_mode", "1ply"))
    rt_search_cfg: ds.DeepSearchConfig | None = None
    if search_mode == "2ply":
        if not tp.is_rt18_input_speed(eval_inp_spd):
            raise ValueError("--search-mode 2ply in harvest_crn_das_anchor requires das_qt_rt18")
        rt_search_cfg = ds.DeepSearchConfig(
            name="crn_rt18_2ply",
            depth=2,
            k1=int(getattr(args, "ply2_k1", 12)),
            dedup=True,
            max_parents_chunk=int(getattr(args, "ply2_max_parents_chunk", 64)),
            ply2_mode=str(getattr(args, "ply2_mode", "rt18")),
        )
        rt_search_cfg.validate()
    if str(ck.get("value_mode", "prev_piece")) != "next_piece":
        raise ValueError("harvest_crn_das_anchor requires value_mode='next_piece'")
    raw_gd = ck.get("global_dim")
    if raw_gd is None or int(raw_gd) <= 0:
        raise ValueError(f"Checkpoint {ckpt_path} has invalid global_dim={raw_gd!r}")
    global_dim = int(raw_gd)
    das_encoding = tp.das_encoding_for_global_dim(global_dim)
    model_use_das = das_encoding != "none"
    if "use_das_globals" in ck and bool(ck["use_das_globals"]) != model_use_das:
        raise ValueError(
            f"Checkpoint {ckpt_path} has use_das_globals={ck['use_das_globals']!r} inconsistent with "
            f"global_dim={global_dim} ({das_encoding!r})"
        )
    raw_tw = ck.get("target_well", -1)
    target_well = -1 if raw_tw is None else int(raw_tw)

    w_key = "ema_state_dict" if "ema_state_dict" in ck else ("state_dict" if "state_dict" in ck else "")
    if not w_key:
        raise ValueError(f"Checkpoint {ckpt_path} lacks ema_state_dict and state_dict")
    v_min = float(ck["v_min"])
    v_max = float(ck["v_max"])
    tp.validate_hlgauss_edges_match(ck[w_key], v_min, v_max, f"Checkpoint {ckpt_path}")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if bool(getattr(args, "fp16_trunk", False)) and device.type not in ("mps", "cuda"):
        raise ValueError(f"--fp16-trunk requires MPS or CUDA device (got {device})")
    fe = tp.BoardFeatureExtractor().to(device)
    lib = tp.load_env_lib()

    max_lines = int(ck["max_lines"])
    start_level = int(ck["start_level"])
    fixed_level = bool(ck["fixed_level"])
    raw_bl = ck.get("base_lines", 0)
    if raw_bl is None:
        raise ValueError(f"Checkpoint {ckpt_path} has invalid base_lines=None")
    base_lines = int(raw_bl)
    stationary = bool(ck.get("stationary", False))
    rem_horizon = 0 if stationary else tp.resolve_rem_horizon(max_lines, ck.get("rem_horizon"))
    score_unit = float(tp.score_unit_for_level(start_level))

    ck_seam_raw = str(ck.get("seam_ckpt") or "").strip()
    ck_seam_max_raw = ck.get("seam_max_teq")
    ck_seam_max = 0.0 if ck_seam_max_raw is None else float(ck_seam_max_raw)
    if (ck_seam_raw or ck_seam_max > 0.0) and seam_path is None:
        raise ValueError(
            f"Checkpoint {ckpt_path} was trained with a killscreen seam "
            f"(seam_ckpt={ck_seam_raw!r}, seam_max_teq={ck_seam_max}); pass --seam-ckpt"
        )

    seam_eval: tp.SeamPayoutEvaluator | None = None
    seam_max_teq = 0.0
    if seam_path is not None:
        if stationary:
            raise ValueError("--seam-ckpt is invalid for stationary checkpoints")
        if ck_seam_raw and Path(ck_seam_raw).expanduser().resolve() != seam_path:
            raise ValueError(f"Checkpoint seam_ckpt={ck_seam_raw!r} != --seam-ckpt={seam_path}")
        seam_eval = tp.SeamPayoutEvaluator(seam_path, fe, device, max_batch=args.max_infer_batch, use_bf16=False)
        seam_eval.validate_caller_regime(
            start_level,
            fixed_level,
            base_lines,
            max_lines,
            caller_input_speed=eval_inp_spd,
            caller_use_das=True,
            caller_name="harvest_crn_das_anchor",
        )
        seam_max_teq = float(seam_eval.seam_max_teq_in_units(score_unit))
        if ck_seam_max > 0.0 and abs(seam_max_teq - ck_seam_max) > 1e-3:
            raise ValueError(
                f"CLI seam_max_teq={seam_max_teq:.4f} != checkpoint seam_max_teq={ck_seam_max:.4f}"
            )

    base_model = tp.build_tabula_rasa_model(
        ck["model_size"], max_lines=max_lines, num_bins=int(ck["num_bins"]),
        start_level=start_level, fixed_level=fixed_level, base_lines=base_lines,
        value_mode="next_piece", seam_max_teq=seam_max_teq, stationary=stationary,
        hl_v_min=v_min, hl_v_max=v_max,
        use_das_globals=model_use_das, das_encoding=das_encoding,
    ).to(device)
    base_model.load_state_dict(ck[w_key], strict=True)
    base_model.eval()

    model: Any = base_model
    zero_penalty_wrapper = False
    if dd_path is not None:
        model, _dd_ck = dd.load_and_wrap_delta_das(
            base_model,
            dd_path,
            {
                "input_speed": eval_inp_spd,
                "max_lines": 0 if stationary else max_lines,
                "rem_horizon": rem_horizon,
                "start_level": start_level,
                "fixed_level": fixed_level,
                "base_lines": base_lines,
                "stationary": stationary,
                "seam_max_teq": seam_max_teq,
            },
            device,
            allow_cross_speed=bool(getattr(args, "allow_cross_speed_delta_das", False)),
        )
    elif not model_use_das:
        model = dd.ZeroPenaltyDasWrapper(base_model)
        zero_penalty_wrapper = True
    if bool(getattr(args, "fp16_trunk", False)):
        model.enable_fp16_trunk_inference()

    if src_path is not None:
        base_rows, base_lines_arr, base_level_arr = load_source_boards(
            src_path, args.num_boards,
            max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
            base_lines=base_lines, stationary=stationary, seed=args.seed,
        )
    else:
        base_rows, base_lines_arr, base_level_arr = collect_fresh_boards(
            lib, model, fe, seam_eval,
            num_boards=args.num_boards, rollout_games=args.rollout_games,
            max_lines=max_lines, rem_horizon=rem_horizon,
            start_level=start_level, fixed_level=fixed_level, base_lines=base_lines,
            stationary=stationary, score_unit=score_unit,
            burst_game_frac=float(args.burst_game_frac),
            device=device, max_batch=args.max_infer_batch, seed=args.seed,
            input_speed=eval_inp_spd,
        )

    # Order outer by `test_das` (descending: 10, 5) so short-recovery batches exit early.
    n_base = int(base_rows.shape[0])
    if n_base < args.num_boards:
        print(f"[crn_das] WARNING: collected {n_base:,} unique base boards < requested --num-boards={args.num_boards:,}", flush=True)
    batches_per_das_block = (n_base + args.batch_size - 1) // args.batch_size
    das_ordered = sorted(test_das, reverse=True)
    n_das = len(das_ordered)
    n_exp = n_base * n_das
    exp_rows = np.tile(base_rows, (n_das, 1))
    exp_lines = np.tile(base_lines_arr, n_das)
    exp_level = np.tile(base_level_arr, n_das)
    exp_das = np.repeat(np.asarray(das_ordered, dtype=np.uint8), n_base)
    exp_base_idx = np.tile(np.arange(n_base, dtype=np.int32), n_das)

    ref_das_base = np.full(n_base, args.ref_das, dtype=np.uint8)
    v_ref_base = tp.infer_all7_values(
        model, fe, base_rows, base_lines_arr, base_level_arr,
        0 if stationary else max_lines, device, args.max_infer_batch, False,
        rem_horizon=0 if stationary else rem_horizon, stationary=stationary, das_u8=ref_das_base,
    )
    v_ref_base = np.clip(v_ref_base, 0.0, float(model.head.v_max)).astype(np.float32)
    v_ref7 = np.tile(v_ref_base, (n_das, 1))

    delta_sum7 = np.zeros((n_exp, tp.NUM_PIECES), dtype=np.float64)
    delta_sq7 = np.zeros((n_exp, tp.NUM_PIECES), dtype=np.float64)
    count7 = np.zeros((n_exp, tp.NUM_PIECES), dtype=np.int32)
    dead_a_cnt7 = np.zeros((n_exp, tp.NUM_PIECES), dtype=np.int32)
    ra_zero_cnt7 = np.zeros((n_exp, tp.NUM_PIECES), dtype=np.int32)
    cap_a_cnt7 = np.zeros((n_exp, tp.NUM_PIECES), dtype=np.int32)
    rec_a_cnt7 = np.zeros((n_exp, tp.NUM_PIECES), dtype=np.int32)
    trunc_cnt7 = np.zeros((n_exp, tp.NUM_PIECES), dtype=np.int32)
    merge_cnt7 = np.zeros((n_exp, tp.NUM_PIECES), dtype=np.int32)
    steps_sum7 = np.zeros((n_exp, tp.NUM_PIECES), dtype=np.float64)
    skipped_invalid_fp = 0

    dd_tag = dd_path.name if dd_path is not None else ("zero_penalty" if zero_penalty_wrapper else "embedded")
    sm_tag = f"{search_mode}(k1={args.ply2_k1},{args.ply2_mode})" if search_mode == "2ply" else search_mode
    print(
        f"[crn_das] bases={n_base:,} x test_das={das_ordered} -> {n_exp:,} rows | "
        f"speed={eval_inp_spd} (ckpt={ckpt_inp_spd}) search={sm_tag} das_wrap={dd_tag} "
        f"ref_das={args.ref_das} stop_das={args.stop_das} "
        f"M={args.rollouts_per_board} K={args.horizon} fp16={bool(getattr(args, 'fp16_trunk', False))} | "
        f"ckpt={ckpt_path.name} ({w_key})",
        flush=True,
    )
    eff_max_lines = 0 if stationary else max_lines
    t_ro = time.time()
    env_cache: dict[int, tuple[tp.CppBatchEnv, tp.CppBatchEnv]] = {}
    try:
        for m_idx in range(args.rollouts_per_board):
            # Process each DAS block cleanly so d=14/12 batches finish in ~1-3 steps instead of waiting on d=0.
            for d_block_idx in range(n_das):
                b0 = d_block_idx * n_base
                b1 = b0 + n_base
                for s in range(b0, b1, args.batch_size):
                    e = min(b1, s + args.batch_size)
                    bs = e - s
                    if bs not in env_cache:
                        env_cache[bs] = (
                            tp.CppBatchEnv(
                                lib, bs, eff_max_lines, args.horizon + 1, seed_frac=0.0, seed=args.seed,
                                start_level=start_level, fixed_level=fixed_level, base_lines=base_lines,
                                input_speed=eval_inp_spd, stationary=stationary,
                            ),
                            tp.CppBatchEnv(
                                lib, bs, eff_max_lines, args.horizon + 1, seed_frac=0.0, seed=args.seed,
                                start_level=start_level, fixed_level=fixed_level, base_lines=base_lines,
                                input_speed=eval_inp_spd, stationary=stationary,
                            ),
                        )
                    local_b = (s - b0) // args.batch_size
                    batch_seed = args.seed + 1_000_003 * (m_idx + 1) + local_b * 10007
                    res = run_paired_crn_batch(
                        lib, model, fe, seam_eval,
                        exp_rows[s:e], exp_lines[s:e], exp_level[s:e], exp_das[s:e],
                        ref_das=args.ref_das, stop_das=args.stop_das, horizon=args.horizon,
                        max_lines=max_lines, rem_horizon=rem_horizon,
                        start_level=start_level, fixed_level=fixed_level, base_lines=base_lines,
                        stationary=stationary, score_unit=score_unit,
                        device=device, max_batch=args.max_infer_batch,
                        seed=batch_seed, envs=env_cache[bs], v_ref_batch=v_ref7[s:e],
                        input_speed=eval_inp_spd, rt_search_cfg=rt_search_cfg,
                    )
                    fp = res["first_piece"]
                    dl = res["delta"]
                    va = res["val_a"]
                    da = res["dead_a"]
                    ca = res["cap_a"]
                    ra = res["recovered_a"]
                    tr = res["trunc_low_das"]
                    mg = res["merged"]
                    st = res["steps_t"]
                    for i in range(bs):
                        q = int(fp[i])
                        if not (0 <= q < tp.NUM_PIECES):
                            skipped_invalid_fp += 1
                            continue
                        gi = s + i
                        d_val = float(dl[i])
                        delta_sum7[gi, q] += d_val
                        delta_sq7[gi, q] += d_val * d_val
                        count7[gi, q] += 1
                        if bool(da[i]):
                            dead_a_cnt7[gi, q] += 1
                            if float(va[i]) == 0.0:
                                ra_zero_cnt7[gi, q] += 1
                        if bool(ca[i]):
                            cap_a_cnt7[gi, q] += 1
                        if bool(ra[i]):
                            rec_a_cnt7[gi, q] += 1
                        if bool(tr[i]):
                            trunc_cnt7[gi, q] += 1
                        if bool(mg[i]):
                            merge_cnt7[gi, q] += 1
                        steps_sum7[gi, q] += float(st[i])
            elapsed = time.time() - t_ro
            print(f"  [rollout {m_idx + 1}/{args.rollouts_per_board}] elapsed={elapsed:.1f}s", flush=True)
    finally:
        for ea, eb in env_cache.values():
            ea.close()
            eb.close()

    target_v7, mask_u8, delta_mean7 = compute_option2a_targets(
        v_ref7, delta_sum7, count7, dead_a_cnt7, ra_zero_cnt7, v_max=float(model.head.v_max)
    )
    delta_se7 = np.zeros_like(delta_mean7)
    ge2 = count7 >= 2
    if bool(np.any(ge2)):
        var = np.maximum(
            0.0,
            (delta_sq7[ge2] - (delta_sum7[ge2] ** 2) / count7[ge2]) / (count7[ge2] - 1),
        )
        delta_se7[ge2] = np.sqrt(var / count7[ge2]).astype(np.float32)

    mh_exp = board_max_height(exp_rows)
    strata: dict[str, Any] = {}
    print("=== CRN Paired-DAS Audit Summary ===", flush=True)
    for lv_lo, lv_hi, lv_nm in ((0, 18, "L0-17"), (18, 19, "L18"), (19, 29, "L19-28"), (29, 99, "L29+")):
        for h_lo, h_hi, h_nm in ((0, 6, "H[0,6)"), (6, 10, "H[6,10)"), (10, 14, "H[10,14)"), (14, 21, "H[14,20]")):
            sel = (exp_level >= lv_lo) & (exp_level < lv_hi) & (mh_exp >= h_lo) & (mh_exp < h_hi)
            if int(sel.sum()) == 0:
                continue
            for d_val in test_das:
                sd = sel & (exp_das == d_val)
                obs = mask_u8[sd] > 0
                if not bool(np.any(obs)):
                    continue
                dm = delta_mean7[sd][obs]
                tc = max(1, int(count7[sd].sum()))
                entry = {
                    "n_boards": int(sd.sum()),
                    "n_heads": int(obs.sum()),
                    "mean_steps": round(float(steps_sum7[sd].sum()) / tc, 2),
                    "merge_pct": round(100.0 * int(merge_cnt7[sd].sum()) / tc, 1),
                    "recovered_pct": round(100.0 * int(rec_a_cnt7[sd].sum()) / tc, 1),
                    "trunc_low_das_pct": round(100.0 * int(trunc_cnt7[sd].sum()) / tc, 1),
                    "dead_a_cnt": int(dead_a_cnt7[sd].sum()),
                    "cap_a_cnt": int(cap_a_cnt7[sd].sum()),
                    "delta_mean": round(float(dm.mean()), 4),
                    "pct_delta_gt_p02": round(100.0 * float((dm > 0.02).mean()), 1),
                    "v_ref_mean": round(float(v_ref7[sd][obs].mean()), 3),
                    "target_mean": round(float(target_v7[sd][obs].mean()), 3),
                }
                strata[f"{lv_nm}_{h_nm}_d{d_val}"] = entry
                print(
                    f"  {lv_nm:6s} {h_nm:8s} d={d_val:2d} | nb={entry['n_boards']:4d} "
                    f"t={entry['mean_steps']:4.2f} merge={entry['merge_pct']:5.1f}% "
                    f"rec={entry['recovered_pct']:5.1f}% trunc={entry['trunc_low_das_pct']:4.1f}% "
                    f"deadA={entry['dead_a_cnt']:3d} d_mean={entry['delta_mean']:+.4f} "
                    f"P(d>+.02)={entry['pct_delta_gt_p02']:4.1f}% v_ref={entry['v_ref_mean']:.2f} tgt={entry['target_mean']:.2f}",
                    flush=True,
                )

    tot_ro = int(count7.sum())
    if skipped_invalid_fp > 0:
        print(f"[crn_das] WARNING: skipped {skipped_invalid_fp} rollouts with invalid first_piece", flush=True)
    payload: dict[str, np.ndarray] = {
        "b_rows": exp_rows.astype(np.uint16),
        "b_lines": exp_lines.astype(np.int32),
        "b_level": exp_level.astype(np.int32),
        "b_das": exp_das.astype(np.uint8),
        "b_v7": target_v7.astype(np.float32),
        "b_v7_mask": mask_u8.astype(np.uint8),
        "b_source": np.zeros(n_exp, dtype=np.uint8),
        "base_idx": exp_base_idx.astype(np.int32),
        "d_ref_v7": v_ref7.astype(np.float32),
        "delta_mean_v7": delta_mean7.astype(np.float32),
        "delta_se_v7": delta_se7.astype(np.float32),
        "count_v7": count7.astype(np.int32),
        "merge_cnt_v7": merge_cnt7.astype(np.int32),
        "dead_a_cnt_v7": dead_a_cnt7.astype(np.int32),
        "trunc_cnt_v7": trunc_cnt7.astype(np.int32),
    }
    meta: dict[str, Any] = {
        "mode": "single",
        "kind": "crn_paired_das_option2a",
        "input_speed": eval_inp_spd,
        "ckpt_input_speed": ckpt_inp_spd,
        "use_das_globals": True,
        "das_encoding": das_encoding,
        "delta_das_ckpt": str(dd_path) if dd_path is not None else "",
        "zero_penalty_wrapper": bool(zero_penalty_wrapper),
        "fp16_trunk": bool(getattr(args, "fp16_trunk", False)),
        "search_mode": search_mode,
        "ply2_k1": int(getattr(args, "ply2_k1", 12)) if search_mode == "2ply" else None,
        "ply2_mode": str(getattr(args, "ply2_mode", "rt18")) if search_mode == "2ply" else None,
        "model_size": str(ck["model_size"]),
        "num_bins": int(ck["num_bins"]),
        "v_min": v_min,
        "v_max": v_max,
        "stationary": stationary,
        "max_lines": eff_max_lines,
        "rem_horizon": rem_horizon,
        "start_level": start_level,
        "fixed_level": fixed_level,
        "base_lines": base_lines,
        "seed": int(args.seed),
        "batch_size": int(args.batch_size),
        "ckpt": str(ckpt_path),
        "weights_kind": w_key,
        "teacher_target_well": target_well,
        "seam_ckpt": str(seam_path) if seam_path is not None else "",
        "seam_max_teq": seam_max_teq if seam_path is not None else None,
        "source_npz": str(src_path) if src_path is not None else "",
        "rollout_games": int(args.rollout_games),
        "burst_game_frac": float(args.burst_game_frac) if args.rollout_games > 0 else None,
        "test_das": test_das,
        "ref_das": int(args.ref_das),
        "stop_das": int(args.stop_das),
        "num_boards_requested": int(args.num_boards),
        "num_base_boards": n_base,
        "total_anchor_boards": n_exp,
        "batches_per_das_block": int(batches_per_das_block),
        "device": str(device),
        "rollouts_per_board": int(args.rollouts_per_board),
        "total_rollouts_completed": tot_ro,
        "skipped_invalid_first_piece": int(skipped_invalid_fp),
        "horizon": int(args.horizon),
        "head_observed_pct": round(100.0 * float((mask_u8 > 0).mean()), 2),
        "merge_pct": round(100.0 * int(merge_cnt7.sum()) / max(1, tot_ro), 1),
        "recovered_pct": round(100.0 * int(rec_a_cnt7.sum()) / max(1, tot_ro), 1),
        "trunc_low_das_pct": round(100.0 * int(trunc_cnt7.sum()) / max(1, tot_ro), 1),
        "dead_a_cnt": int(dead_a_cnt7.sum()),
        "cap_a_cnt": int(cap_a_cnt7.sum()),
        "strata": strata,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    save_anchor_atomic(out_path, payload, meta)
    print(
        f"[crn_das] Saved {out_path} ({n_exp:,} rows, {meta['head_observed_pct']:.1f}% obs, "
        f"merge={meta['merge_pct']:.1f}%, rec={meta['recovered_pct']:.1f}%, trunc={meta['trunc_low_das_pct']:.1f}%) "
        f"in {meta['elapsed_sec']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
