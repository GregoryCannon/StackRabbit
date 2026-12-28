#!/usr/bin/env python3
"""Phase 3B: Paired 500-game Stitched L26->29+ Shootout, Handoff Autopsy, & Seam Honesty Audit.

Evaluates Arm A (Myopic L26->29 Control) vs. Arm B (Seam-Aware L26->29) on the exact same
`l26_eval_pool_500.npz` starting states (`seed = 91,000,000`):
  1. Plays lines 200..229 (`start_level=26, base_lines=200, max_lines=30, input_speed=das_qt`)
     capturing exact line-230 crossing afterstates `(afterBoard, prevPiece, dasAfter)` and
     per-step well-column trajectories for well-switch timing analysis.
  2. Continues every surviving line-230 handoff on stationary Level 29 (`das_qt`) using the
     frozen grounded L29 model at 1-ply (and optionally `2ply_k5`) with paired game-index seeds.
  3. Reports unconditional paired `200 -> topout` scores (`Mean +- SE`, `Median`, `Max`, paired
     `Delta +- SE`, `z`), component splits (`L26-28` vs. `L29+`), pre-sellout milestones
     (`surv220%`, `surv229%`, `surv230%`), Line-230 Handoff Mechanism Autopsy, well-switch
     timing histogram, and post-training Seam Honesty Audit (`pred V_L29` vs. `realized L29+`).
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_l26_29_pools as bp  # noqa: E402
import deep_search as ds  # noqa: E402
import eval_l29_seam_honesty as eh  # noqa: E402
import train_pilot as tp  # noqa: E402

L26_UNIT = tp.score_unit_for_level(26)  # 32,400
L29_UNIT = tp.score_unit_for_level(29)  # 36,000
L26_STRATUM_NAMES = {0: "c0", 1: "c9", 2: "messy", 3: "empty"}
_SEED_OFFSET_L29 = 2_000_000
_MAX_SEED = (1 << 63) - 1 - _SEED_OFFSET_L29


def _validate_stationary_l29_das_seam(seam_eval: tp.SeamPayoutEvaluator, label: str) -> None:
    """Enforces that a seam evaluator is stationary Level 29 DAS+QT."""
    if not seam_eval.stationary:
        raise ValueError(f"{label} ({seam_eval.ckpt_path}) must be stationary=True")
    if not seam_eval.fixed_level or seam_eval.start_level != 29:
        raise ValueError(
            f"{label} ({seam_eval.ckpt_path}) must have start_level=29, fixed_level=True "
            f"(got start_level={seam_eval.start_level}, fixed_level={seam_eval.fixed_level})"
        )
    if seam_eval.base_lines != 0 or seam_eval.max_lines != 0:
        raise ValueError(
            f"{label} ({seam_eval.ckpt_path}) must have base_lines=0, max_lines=0 "
            f"(got base_lines={seam_eval.base_lines}, max_lines={seam_eval.max_lines})"
        )
    if seam_eval.input_speed != "das_qt" or not seam_eval.use_das_globals:
        raise ValueError(
            f"{label} ({seam_eval.ckpt_path}) must use input_speed='das_qt' with DAS globals "
            f"(got input_speed={seam_eval.input_speed!r}, use_das_globals={seam_eval.use_das_globals!r})"
        )


def load_l26_arm_model(
    ckpt_path: Path,
    fe: tp.BoardFeatureExtractor,
    device: torch.device,
    *,
    expected_l29_seam: tp.SeamPayoutEvaluator | None = None,
    allow_seam_mismatch: bool = False,
    max_batch: int = 6144,
) -> tuple[tp.ConvRowTransformer, tp.SeamPayoutEvaluator | None, dict[str, Any]]:
    resolved_ckpt = ckpt_path.expanduser().resolve()
    if not resolved_ckpt.is_file():
        raise FileNotFoundError(f"L26 checkpoint not found: {resolved_ckpt}")
    ck = torch.load(resolved_ckpt, map_location="cpu", weights_only=False)
    for req in ("model_size", "num_bins"):
        if req not in ck or ck[req] is None:
            raise ValueError(f"L26 ckpt {resolved_ckpt} missing metadata key {req!r}")
    for k, exp in (
        ("input_speed", "das_qt"),
        ("start_level", 26),
        ("fixed_level", False),
        ("base_lines", 200),
        ("max_lines", 30),
        ("value_mode", "next_piece"),
    ):
        if ck.get(k) != exp:
            raise ValueError(f"L26 ckpt {resolved_ckpt} mismatch on {k}: got {ck.get(k)!r}, expected {exp!r}")
    if bool(ck.get("stationary", False)):
        raise ValueError(f"L26 ckpt {resolved_ckpt} must have stationary=False")
    raw_use_das = ck.get("use_das_globals", True)
    if raw_use_das is None or not bool(raw_use_das):
        raise ValueError(f"L26 ckpt {resolved_ckpt} must have use_das_globals=True, got {raw_use_das!r}")
    raw_gd = ck.get("global_dim", tp.DAS_GLOBAL_DIM)
    if raw_gd is None or int(raw_gd) != tp.DAS_GLOBAL_DIM:
        raise ValueError(
            f"L26 ckpt {resolved_ckpt} must have global_dim={tp.DAS_GLOBAL_DIM}, got {raw_gd!r}"
        )
    rem_horizon = tp.resolve_rem_horizon(30, ck.get("rem_horizon"))

    seam_eval: tp.SeamPayoutEvaluator | None = None
    seam_max_teq = 0.0
    seam_str = str(ck.get("seam_ckpt") or "").strip()
    resolved_seam_str = ""
    if seam_str:
        seam_path = Path(seam_str).expanduser().resolve()
        resolved_seam_str = str(seam_path)
        if expected_l29_seam is not None and seam_path == expected_l29_seam.ckpt_path:
            seam_eval = expected_l29_seam
        else:
            if expected_l29_seam is not None and not allow_seam_mismatch:
                raise ValueError(
                    f"L26 ckpt {resolved_ckpt} references seam_ckpt={seam_path}, which differs from "
                    f"--l29-ckpt={expected_l29_seam.ckpt_path} (pass --allow-seam-mismatch to override)"
                )
            seam_eval = tp.SeamPayoutEvaluator(seam_path, fe, device, max_batch=max_batch, use_bf16=False)
            seam_eval.validate_caller_regime(
                26, False, 200, 30, caller_input_speed="das_qt", caller_use_das=True, caller_name=str(resolved_ckpt)
            )
            _validate_stationary_l29_das_seam(seam_eval, f"Arm seam_ckpt for {resolved_ckpt.name}")
        seam_max_teq = seam_eval.seam_max_teq_in_units(L26_UNIT)

    model = tp.build_tabula_rasa_model(
        str(ck["model_size"]),
        30,
        int(ck["num_bins"]),
        start_level=26,
        fixed_level=False,
        base_lines=200,
        value_mode="next_piece",
        seam_max_teq=seam_max_teq,
        use_das_globals=True,
    ).to(device)
    if "ema_state_dict" in ck:
        skey = "ema_state_dict"
    elif "state_dict" in ck:
        skey = "state_dict"
    else:
        raise KeyError(f"L26 ckpt {resolved_ckpt} missing ema_state_dict/state_dict")
    tp.validate_hlgauss_edges_match(ck[skey], float(model.head.v_min), float(model.head.v_max), str(resolved_ckpt))
    model.load_state_dict(ck[skey], strict=True)
    model.eval()
    meta = {
        "ckpt_path": str(resolved_ckpt),
        "weights_key": skey,
        "seam_ckpt": resolved_seam_str,
        "rem_horizon": rem_horizon,
        "opt_steps": ck.get("opt_steps", ck.get("phase2_opt_steps")),
    }
    return model, seam_eval, meta


def _update_c24_switch_lines(
    last_c24_switch_line: np.ndarray,
    cur_lines: np.ndarray,
    act: np.ndarray,
    wc_s: np.ndarray,
    ch_lines: np.ndarray,
) -> None:
    """Updates final sustained c2..c4 switch lines in-place using pre-move cur_lines.

    Resets on entering any non-c2..c4 well (`wc >= 0 and not 2 <= wc <= 4`) and preserves
    across flat boards (`wc == -1`, e.g., immediately after clearing a Tetris).
    """
    for j_s, gi_np in enumerate(act):
        gi = int(gi_np)
        wc_j = int(wc_s[j_s])
        if 2 <= wc_j <= 4:
            if last_c24_switch_line[gi] < 0:
                last_c24_switch_line[gi] = int(cur_lines[gi])
        elif wc_j >= 0:
            last_c24_switch_line[gi] = -1
        cur_lines[gi] = int(ch_lines[j_s])


def rollout_l26_window(
    lib: ctypes.CDLL,
    model: tp.ConvRowTransformer,
    seam_eval: tp.SeamPayoutEvaluator | None,
    fe: tp.BoardFeatureExtractor,
    device: torch.device,
    rows: np.ndarray,
    lines: np.ndarray,
    prev_piece: np.ndarray,
    das: np.ndarray,
    *,
    rem_horizon: int | None = None,
    seed: int = 91000000,
    eval_max_pieces: int = 400,
    max_batch: int = 6144,
) -> dict[str, Any]:
    """Plays 1-ply L26-28 from `l26_eval_pool_500` and captures exact line-230 handoffs & trajectories."""
    n = int(rows.shape[0])
    levels = np.array([tp.level_for_lines(26, False, 200, int(l)) for l in lines], dtype=np.int32)
    zero_t = np.zeros(n, dtype=np.float32)
    completed: list[tp.EpisodeSummary] = []
    completed_das: list[tp.EpisodeDasStats] = []

    ho_valid = np.zeros(n, dtype=np.bool_)
    ho_rows = np.zeros((n, tp.BOARD_ROWS), dtype=np.uint16)
    ho_piece = np.zeros(n, dtype=np.uint8)
    ho_das = np.zeros(n, dtype=np.uint8)
    ho_lines = np.zeros(n, dtype=np.int32)

    # Track the final sustained entry into a c2..c4 well (pre-move local_lines in [0..29]).
    # Resets when entering a non-c2..c4 well (wc >= 0 and not 2 <= wc <= 4); preserves across
    # flat boards (wc == -1, e.g. immediately after clearing a Tetris).
    cur_lines = np.asarray(lines, dtype=np.int32).copy()
    last_c24_switch_line = np.full(n, -1, dtype=np.int32)
    _, _, _, init_wc = bp.board_stats_batch(rows)
    init_in_c24 = (init_wc >= 2) & (init_wc <= 4)
    last_c24_switch_line[init_in_c24] = cur_lines[init_in_c24]

    with tp.CppBatchEnv(
        lib,
        n,
        30,
        eval_max_pieces,
        seed_frac=0.0,
        seed=seed,
        start_level=26,
        fixed_level=False,
        base_lines=200,
        input_speed="das_qt",
        stationary=False,
    ) as env:
        n_imm = env.reset_from_boards(seed, rows, lines, levels, prev_piece, das=das)
        for i in range(n_imm):
            cs = tp.EpisodeSummary()
            ctypes.memmove(ctypes.byref(cs), ctypes.byref(env.summaries[i]), ctypes.sizeof(tp.EpisodeSummary))
            completed.append(cs)
            completed_das.append(tp.EpisodeDasStats(gameIdx=int(cs.gameIdx)))

        while len(completed) < n:
            total = env.expand()
            if total == 0:
                break
            q_vals, _ = tp.compute_candidate_q_values(
                env,
                total,
                model,
                fe,
                30,
                device,
                max_batch,
                False,
                score_unit=L26_UNIT,
                value_mode="next_piece",
                seam_eval=seam_eval,
                rem_horizon=rem_horizon,
                stationary=False,
            )
            chosen, _ = env.select_boltzmann(q_vals, zero_t, 0.01, 0.10, top_k=5)
            act = np.flatnonzero(env.offsets[1:] > env.offsets[:-1])
            if act.size > 0:
                gidx = env.offsets[act] + chosen[act]
                ch_rows = env.rows[gidx]
                ch_lines = env.lines[gidx]
                ch_hit = env.hit_line_cap[gidx]

                # Update final sustained c2..c4 switch line on ALL moves (including cap-crossing moves),
                # stamped with the pre-move local line count cur_lines[gi] in [0..29].
                _, _, _, wc_s = bp.board_stats_batch(ch_rows)
                _update_c24_switch_lines(last_c24_switch_line, cur_lines, act, wc_s, ch_lines)

                cap_pos = np.flatnonzero(ch_hit == 1)
                for k_c in cap_pos:
                    gi = int(act[k_c])
                    ci = int(gidx[k_c])
                    ho_valid[gi] = True
                    ho_rows[gi] = env.rows[ci]
                    ho_piece[gi] = env.piece[ci]
                    ho_das[gi] = env.das[ci]
                    ho_lines[gi] = env.lines[ci]

            n_done = env.step(chosen, auto_reset=False)
            for i in range(n_done):
                cs = tp.EpisodeSummary()
                ctypes.memmove(ctypes.byref(cs), ctypes.byref(env.summaries[i]), ctypes.sizeof(tp.EpisodeSummary))
                completed.append(cs)
                cd = tp.EpisodeDasStats()
                ctypes.memmove(ctypes.byref(cd), ctypes.byref(env.das_stats[i]), ctypes.sizeof(tp.EpisodeDasStats))
                completed_das.append(cd)

    completed.sort(key=lambda s: int(s.gameIdx))
    completed_das.sort(key=lambda d: int(d.gameIdx))
    if len(completed) != n or [int(s.gameIdx) for s in completed] != list(range(n)):
        raise RuntimeError(f"Expected {n} aligned L26 games, got {len(completed)}")

    scores_26 = np.array([float(s.score) for s in completed], dtype=np.float64)
    lines_26 = np.array([int(s.lines) for s in completed], dtype=np.int32)
    pieces_26 = np.array([int(s.pieces) for s in completed], dtype=np.int32)
    hit_cap = np.array([bool(s.hitLineCap) for s in completed], dtype=np.bool_)
    topped_out = np.array([bool(s.toppedOut) for s in completed], dtype=np.bool_)
    if not np.array_equal(ho_valid, hit_cap):
        raise RuntimeError(
            f"Captured handoff mask mismatch: ho_valid={int(ho_valid.sum())} vs hit_cap={int(hit_cap.sum())}"
        )
    piece_cap_count = int(((~hit_cap) & (~topped_out)).sum())
    tot_s = sum(int(s.singles) for s in completed)
    tot_d = sum(int(s.doubles) for s in completed)
    tot_t = sum(int(s.triples) for s in completed)
    tot_tet = sum(int(s.tetrises) for s in completed)
    tot_lc = max(1, tot_s + 2 * tot_d + 3 * tot_t + 4 * tot_tet)
    das_stats = tp.summarize_episode_das_stats(completed_das, int(pieces_26.sum()))

    return {
        "scores_l26": scores_26,
        "lines_l26": lines_26,
        "pieces_l26": pieces_26,
        "hit_cap": hit_cap,
        "piece_cap_count": piece_cap_count,
        "ho_valid": ho_valid,
        "ho_rows": ho_rows,
        "ho_piece": ho_piece,
        "ho_das": ho_das,
        "ho_lines": ho_lines,
        "last_c24_switch_line": last_c24_switch_line,
        "trt_pct": round(float(400.0 * tot_tet / tot_lc), 2),
        "das_stats": das_stats,
    }


def rollout_l29_continuation(
    lib: ctypes.CDLL,
    l29_model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    device: torch.device,
    ho_valid: np.ndarray,
    ho_rows: np.ndarray,
    ho_piece: np.ndarray,
    ho_das: np.ndarray,
    *,
    search_cfg: ds.DeepSearchConfig,
    seed: int = 93000000,
    eval_max_pieces: int = 1600,
    max_batch: int = 6144,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Continues surviving line-230 handoffs on L29 with exact game-index-paired RNG seeds.

    Non-surviving slots receive an immediately spawn-dead board (`rows[0]=0x078, rows[1]=0x038`)
    so they terminate at step 0 with 0 score and 0 MPS evaluations, preserving exact per-game
    RNG seed pairing across Arm A and Arm B whenever both survive game `gi`.
    """
    n = int(ho_valid.shape[0])
    scores_29 = np.zeros(n, dtype=np.float64)
    n_surv = int(ho_valid.sum())
    if n_surv == 0:
        return scores_29, {
            "n_survivors": 0,
            "eval_sec": 0.0,
            "ms_per_move": 0.0,
            "mean_lines_cond": 0.0,
            "mean_pieces_cond": 0.0,
            "trt_pct": 0.0,
        }
    in_rows = ho_rows.copy()
    dead_mask = ~ho_valid
    if bool(dead_mask.any()):
        in_rows[dead_mask] = 0
        in_rows[dead_mask, 0] = np.uint16(0x078)
        in_rows[dead_mask, 1] = np.uint16(0x038)
    in_lines = np.zeros(n, dtype=np.int32)
    in_level = np.full(n, 29, dtype=np.int32)
    in_prev = np.where(ho_valid, ho_piece, np.uint8(0))
    in_das = np.where(ho_valid, ho_das, np.uint8(tp.DAS_MAX_CHARGE))

    with contextlib.redirect_stdout(sys.stderr):
        res = ds.run_deep_eval(
            lib,
            l29_model,
            fe,
            search_cfg,
            num_games=n,
            seed=seed,
            max_lines=0,
            eval_max_pieces=eval_max_pieces,
            start_level=29,
            fixed_level=True,
            base_lines=0,
            value_mode="next_piece",
            device=device,
            max_batch=max_batch,
            use_bf16=False,
            return_per_game_scores=True,
            progress_interval_sec=60.0,
            init_boards=(in_rows, in_lines, in_level, in_prev, in_das),
            input_speed="das_qt",
            stationary=True,
        )
    raw_scores = np.asarray(res["per_game_scores"], dtype=np.float64)
    if bool(dead_mask.any()) and bool(np.any(raw_scores[dead_mask] != 0.0)):
        raise RuntimeError("Non-surviving dummy slot scored non-zero in rollout_l29_continuation")
    scores_29[ho_valid] = raw_scores[ho_valid]
    scale = float(n) / float(n_surv)
    telemetry = {
        "n_survivors": n_surv,
        "eval_sec": round(float(res.get("eval_sec", 0.0)), 1),
        "ms_per_move": round(float(res.get("ms_per_move", 0.0)), 2),
        "mean_lines_cond": round(float(res.get("mean_lines", 0.0)) * scale, 2),
        "mean_pieces_cond": round(float(res.get("mean_pieces", 0.0)) * scale, 1),
        "trt_pct": round(float(res.get("trt_pct", 0.0)), 2),
        "qt_move_pct": round(float(res.get("qt_move_pct", 0.0)), 2),
        "low_das_pct": round(float(res.get("low_das_pct", 0.0)), 2),
        "wall_charge_pct": round(float(res.get("wall_charge_pct", 0.0)), 2),
        "mean_incoming_das": round(float(res.get("mean_incoming_das", 0.0)), 2),
    }
    return scores_29, telemetry


def _single_arm_summary(x: np.ndarray) -> dict[str, Any]:
    n = int(x.shape[0])
    se = float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(float(x.mean()), 1),
        "se": round(se, 1),
        "median": round(float(np.median(x)), 1),
        "max": round(float(x.max()), 1),
    }


def _paired_summary(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    diff = b - a
    n = int(a.shape[0])
    se_a = float(a.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    se_b = float(b.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    se_d = float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    z = float(diff.mean() / se_d) if se_d > 1e-9 else 0.0
    return {
        "n": n,
        "arm_a_mean": round(float(a.mean()), 1),
        "arm_a_se": round(se_a, 1),
        "arm_a_median": round(float(np.median(a)), 1),
        "arm_a_max": round(float(a.max()), 1),
        "arm_b_mean": round(float(b.mean()), 1),
        "arm_b_se": round(se_b, 1),
        "arm_b_median": round(float(np.median(b)), 1),
        "arm_b_max": round(float(b.max()), 1),
        "delta_b_minus_a": round(float(diff.mean()), 1),
        "paired_se": round(se_d, 1),
        "z_score": round(z, 2),
    }


def _by_stratum_paired(
    strata: np.ndarray,
    scores_a_l26: np.ndarray,
    scores_b_l26: np.ndarray,
    scores_a_l29: np.ndarray,
    scores_b_l29: np.ndarray,
) -> dict[str, Any]:
    tot_a = scores_a_l26 + scores_a_l29
    tot_b = scores_b_l26 + scores_b_l29
    out: dict[str, Any] = {}
    for sid in sorted(set(int(x) for x in strata)):
        m = strata == sid
        sname = L26_STRATUM_NAMES.get(sid, f"stratum_{sid}")
        out[sname] = {
            "total_200_to_topout": _paired_summary(tot_a[m], tot_b[m]),
            "l26_28_only": _paired_summary(scores_a_l26[m], scores_b_l26[m]),
            "l29_plus_uncond": _paired_summary(scores_a_l29[m], scores_b_l29[m]),
        }
    return out


def _handoff_autopsy(
    l26_out: dict[str, Any],
    strata: np.ndarray,
    l29_seam: tp.SeamPayoutEvaluator,
    l29_scores_1ply: np.ndarray,
) -> dict[str, Any]:
    surv = np.flatnonzero(l26_out["ho_valid"])
    lines_26 = l26_out["lines_l26"]
    out: dict[str, Any] = {
        "surv220_pct": round(float(100.0 * (lines_26 >= 20).mean()), 1),
        "surv229_pct": round(float(100.0 * (lines_26 >= 29).mean()), 1),
        "surv230_pct": round(float(100.0 * l26_out["hit_cap"].mean()), 1),
        "handoff_count": int(surv.size),
        "l26_piece_cap_count": int(l26_out["piece_cap_count"]),
        "l26_trt_pct": l26_out["trt_pct"],
        "l26_das_stats": l26_out["das_stats"],
    }
    if surv.size == 0:
        return out
    hr = l26_out["ho_rows"][surv]
    hp = l26_out["ho_piece"][surv]
    hd = l26_out["ho_das"][surv]
    mh, hol, _, wc = bp.board_stats_batch(hr)
    clean_c24_h35 = (hol == 0) & (mh >= 3) & (mh <= 5) & (wc >= 2) & (wc <= 4)

    # Well-switch timing on c0-start games (and c9 arrival counts for symmetry diagnostics).
    c0_surv_count = 0
    c0_arrived_c24_count = 0
    c9_surv_count = 0
    c9_arrived_c24_count = 0
    c0_switch_lines: list[int] = []
    for k_i, gi_np in enumerate(surv):
        gi = int(gi_np)
        st = int(strata[gi])
        if st == 0:
            c0_surv_count += 1
            if 2 <= int(wc[k_i]) <= 4:
                c0_arrived_c24_count += 1
                sw_l = int(l26_out["last_c24_switch_line"][gi])
                if not (0 <= sw_l <= 29):
                    raise RuntimeError(
                        f"Game {gi} arrived at line 230 with well c{int(wc[k_i])} but switch line={sw_l}"
                    )
                c0_switch_lines.append(200 + sw_l)
        elif st == 1:
            c9_surv_count += 1
            if 2 <= int(wc[k_i]) <= 4:
                c9_arrived_c24_count += 1
    sw_hist: dict[str, int] = {}
    if c0_switch_lines:
        for lo in range(200, 230, 5):
            hi = lo + 4
            sw_hist[f"{lo}-{hi}"] = sum(1 for x in c0_switch_lines if lo <= x <= hi)
        if sum(sw_hist.values()) != len(c0_switch_lines):
            raise RuntimeError("Well-switch histogram sum mismatch")

    # Post-training Seam Honesty Audit on actual line-230 handoffs
    pred_l29 = eh.eval_l29_expected_pts(l29_seam, hr, hp, hd)
    real_l29 = l29_scores_1ply[surv]
    diff = pred_l29 - real_l29
    se_bias = float(diff.std(ddof=1) / math.sqrt(surv.size)) if surv.size > 1 else 0.0

    out.update({
        "handoff_max_h_mean": round(float(mh.mean()), 2),
        "handoff_holes_mean": round(float(hol.mean()), 2),
        "handoff_holes_ge1_pct": round(float(100.0 * (hol >= 1).mean()), 1),
        "handoff_das_mean": round(float(hd.mean()), 2),
        "handoff_das_ge15_pct": round(float(100.0 * (hd >= 15).mean()), 1),
        "handoff_well_hist_c0_c9": [int((wc == c).sum()) for c in range(tp.BOARD_WIDTH)],
        "handoff_well_none_cnt": int((wc < 0).sum()),
        "handoff_clean_c24_h35_pct": round(float(100.0 * clean_c24_h35.mean()), 1),
        "c0_surv_count": c0_surv_count,
        "c0_arrived_c24_count": c0_arrived_c24_count,
        "c9_surv_count": c9_surv_count,
        "c9_arrived_c24_count": c9_arrived_c24_count,
        "c0_to_c24_switch_count": len(c0_switch_lines),
        "c0_to_c24_switch_mean_line": round(float(np.mean(c0_switch_lines)), 1) if c0_switch_lines else None,
        "c0_to_c24_switch_hist_5l": sw_hist,
        "seam_honesty_audit": {
            "n_handoffs": int(surv.size),
            "pred_l29_mean": round(float(pred_l29.mean()), 1),
            "real_l29_1ply_mean": round(float(real_l29.mean()), 1),
            "bias_pred_minus_real": round(float(diff.mean()), 1),
            "bias_se": round(se_bias, 1),
            "exploitation_flagged_gt_3000": bool(float(diff.mean()) > 3000.0),
        },
    })
    return out


def _save_progress(result: dict[str, Any], out_json: Path | None) -> None:
    if out_json is None:
        return
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tp.atomic_json_save(result, out_json)


def run_stitched_shootout(
    arm_a_ckpt: Path,
    arm_b_ckpt: Path,
    l29_ckpt: Path,
    eval_pool_path: Path,
    *,
    seed: int = 91000000,
    eval_max_pieces_l26: int = 400,
    eval_max_pieces_l29: int = 1600,
    run_l29_2ply: bool = True,
    allow_seam_mismatch: bool = False,
    max_batch: int = 6144,
    out_json: Path | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    if eval_max_pieces_l26 <= 0:
        raise ValueError(f"eval_max_pieces_l26 must be > 0, got {eval_max_pieces_l26}")
    if eval_max_pieces_l29 <= 0:
        raise ValueError(f"eval_max_pieces_l29 must be > 0, got {eval_max_pieces_l29}")
    if max_batch <= 0:
        raise ValueError(f"max_batch must be > 0, got {max_batch}")
    if not (0 <= int(seed) <= _MAX_SEED):
        raise ValueError(f"seed must be in [0, {_MAX_SEED}], got {seed}")

    t0 = time.time()
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    rows, lines, prev_piece, das = tp.load_and_validate_start_pool_das(eval_pool_path, 30, stationary=False)
    if das is None:
        raise ValueError(f"Eval pool {eval_pool_path} missing required 'das' column")
    with np.load(eval_pool_path, allow_pickle=False) as z:
        if "stratum" not in z.files:
            raise ValueError(f"Eval pool {eval_pool_path} missing required 'stratum' key")
        strata = tp.checked_int_array(z["stratum"], np.uint8, "stratum")
    if strata.shape != (rows.shape[0],):
        raise ValueError(f"stratum shape {strata.shape} != ({rows.shape[0]},)")

    lib = ds.bind_deep_search_lib(tp.load_env_lib())
    fe = tp.BoardFeatureExtractor().to(device)
    l29_seam = tp.SeamPayoutEvaluator(l29_ckpt, fe, device, max_batch=max_batch, use_bf16=False)
    l29_seam.validate_caller_regime(
        26, False, 200, 30, caller_input_speed="das_qt", caller_use_das=True, caller_name="eval_stitched_l26_29"
    )
    _validate_stationary_l29_das_seam(l29_seam, "--l29-ckpt")

    model_a, seam_a, meta_a = load_l26_arm_model(
        arm_a_ckpt, fe, device,
        expected_l29_seam=l29_seam, allow_seam_mismatch=allow_seam_mismatch, max_batch=max_batch,
    )
    model_b, seam_b, meta_b = load_l26_arm_model(
        arm_b_ckpt, fe, device,
        expected_l29_seam=l29_seam, allow_seam_mismatch=allow_seam_mismatch, max_batch=max_batch,
    )

    print(f"[stitched] rolling out Arm A ({arm_a_ckpt.parent.name}) on {rows.shape[0]} starts...", file=sys.stderr, flush=True)
    out_a = rollout_l26_window(
        lib, model_a, seam_a, fe, device, rows, lines, prev_piece, das,
        rem_horizon=meta_a["rem_horizon"], seed=seed, eval_max_pieces=eval_max_pieces_l26, max_batch=max_batch,
    )
    print(f"[stitched] rolling out Arm B ({arm_b_ckpt.parent.name}) on {rows.shape[0]} starts...", file=sys.stderr, flush=True)
    out_b = rollout_l26_window(
        lib, model_b, seam_b, fe, device, rows, lines, prev_piece, das,
        rem_horizon=meta_b["rem_horizon"], seed=seed, eval_max_pieces=eval_max_pieces_l26, max_batch=max_batch,
    )

    cfg_1ply = ds.DeepSearchConfig("l29_1ply", depth=1)
    print("[stitched] continuing surviving handoffs on L29 (1-ply)...", file=sys.stderr, flush=True)
    l29_a_1, tel_a_1 = rollout_l29_continuation(
        lib, l29_seam.model, fe, device, out_a["ho_valid"], out_a["ho_rows"], out_a["ho_piece"], out_a["ho_das"],
        search_cfg=cfg_1ply, seed=seed + _SEED_OFFSET_L29, eval_max_pieces=eval_max_pieces_l29, max_batch=max_batch,
    )
    l29_b_1, tel_b_1 = rollout_l29_continuation(
        lib, l29_seam.model, fe, device, out_b["ho_valid"], out_b["ho_rows"], out_b["ho_piece"], out_b["ho_das"],
        search_cfg=cfg_1ply, seed=seed + _SEED_OFFSET_L29, eval_max_pieces=eval_max_pieces_l29, max_batch=max_batch,
    )

    tot_a_1 = out_a["scores_l26"] + l29_a_1
    tot_b_1 = out_b["scores_l26"] + l29_b_1

    result: dict[str, Any] = {
        "status": "partial_1ply_complete" if run_l29_2ply else "complete",
        "arm_a_ckpt": meta_a["ckpt_path"],
        "arm_a_weights_key": meta_a["weights_key"],
        "arm_a_opt_steps": meta_a["opt_steps"],
        "arm_a_seam_ckpt": meta_a["seam_ckpt"],
        "arm_b_ckpt": meta_b["ckpt_path"],
        "arm_b_weights_key": meta_b["weights_key"],
        "arm_b_opt_steps": meta_b["opt_steps"],
        "arm_b_seam_ckpt": meta_b["seam_ckpt"],
        "l29_ckpt": str(l29_seam.ckpt_path),
        "l29_weights_key": l29_seam.weights_key,
        "allow_seam_mismatch": bool(allow_seam_mismatch),
        "eval_pool": str(eval_pool_path.resolve()),
        "seed": int(seed),
        "n_games": int(rows.shape[0]),
        "start_lines_min": int(lines.min()),
        "start_lines_max": int(lines.max()),
        "eval_max_pieces_l26": int(eval_max_pieces_l26),
        "eval_max_pieces_l29": int(eval_max_pieces_l29),
        "l29_1ply": {
            "total_200_to_topout": _paired_summary(tot_a_1, tot_b_1),
            "l26_28_only": _paired_summary(out_a["scores_l26"], out_b["scores_l26"]),
            "l29_plus_uncond": _paired_summary(l29_a_1, l29_b_1),
            "arm_a_l29_telemetry": tel_a_1,
            "arm_b_l29_telemetry": tel_b_1,
            "by_stratum": _by_stratum_paired(strata, out_a["scores_l26"], out_b["scores_l26"], l29_a_1, l29_b_1),
        },
        "arm_a_autopsy": _handoff_autopsy(out_a, strata, l29_seam, l29_a_1),
        "arm_b_autopsy": _handoff_autopsy(out_b, strata, l29_seam, l29_b_1),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    _save_progress(result, out_json)

    if run_l29_2ply:
        cfg_2ply = ds.DeepSearchConfig("l29_2ply_k5", depth=2, k1=5, max_parents_chunk=1024)
        print("[stitched] continuing surviving handoffs on L29 (2ply_k5, Arm A)...", file=sys.stderr, flush=True)
        l29_a_2, tel_a_2 = rollout_l29_continuation(
            lib, l29_seam.model, fe, device, out_a["ho_valid"], out_a["ho_rows"], out_a["ho_piece"], out_a["ho_das"],
            search_cfg=cfg_2ply, seed=seed + _SEED_OFFSET_L29, eval_max_pieces=eval_max_pieces_l29, max_batch=max_batch,
        )
        tot_a_2 = out_a["scores_l26"] + l29_a_2
        result["status"] = "partial_2ply_arm_a_complete"
        result["l29_2ply_k5_arm_a_partial"] = {
            "total_200_to_topout": _single_arm_summary(tot_a_2),
            "l29_plus_uncond": _single_arm_summary(l29_a_2),
            "telemetry": tel_a_2,
        }
        result["elapsed_sec"] = round(time.time() - t0, 1)
        _save_progress(result, out_json)

        print("[stitched] continuing surviving handoffs on L29 (2ply_k5, Arm B)...", file=sys.stderr, flush=True)
        l29_b_2, tel_b_2 = rollout_l29_continuation(
            lib, l29_seam.model, fe, device, out_b["ho_valid"], out_b["ho_rows"], out_b["ho_piece"], out_b["ho_das"],
            search_cfg=cfg_2ply, seed=seed + _SEED_OFFSET_L29, eval_max_pieces=eval_max_pieces_l29, max_batch=max_batch,
        )
        tot_b_2 = out_b["scores_l26"] + l29_b_2
        result.pop("l29_2ply_k5_arm_a_partial", None)
        result["l29_2ply_k5"] = {
            "total_200_to_topout": _paired_summary(tot_a_2, tot_b_2),
            "l26_28_only": _paired_summary(out_a["scores_l26"], out_b["scores_l26"]),
            "l29_plus_uncond": _paired_summary(l29_a_2, l29_b_2),
            "arm_a_l29_telemetry": tel_a_2,
            "arm_b_l29_telemetry": tel_b_2,
            "by_stratum": _by_stratum_paired(strata, out_a["scores_l26"], out_b["scores_l26"], l29_a_2, l29_b_2),
        }
        result["status"] = "complete"
        result["elapsed_sec"] = round(time.time() - t0, 1)
        _save_progress(result, out_json)

    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 3B: Paired Stitched L26->29+ Shootout & Autopsy")
    p.add_argument("--arm-a", required=True, help="Path to Arm A (Myopic Control) checkpoint .pt")
    p.add_argument("--arm-b", required=True, help="Path to Arm B (Seam-Aware) checkpoint .pt")
    p.add_argument("--l29-ckpt", required=True, help="Path to frozen grounded stationary L29 checkpoint .pt")
    p.add_argument(
        "--eval-pool",
        default="experimental/tabula_rasa_pilot/runs/l26_29_pools/l26_eval_pool_500.npz",
    )
    p.add_argument("--seed", type=int, default=91000000)
    p.add_argument("--eval-max-pieces-l26", type=int, default=400)
    p.add_argument("--eval-max-pieces-l29", type=int, default=1600)
    p.add_argument("--skip-l29-2ply", action="store_true")
    p.add_argument("--allow-seam-mismatch", action="store_true")
    p.add_argument("--max-batch", type=int, default=6144)
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    out_p = Path(args.out_json).expanduser().resolve() if args.out_json else None
    res = run_stitched_shootout(
        Path(args.arm_a).expanduser().resolve(),
        Path(args.arm_b).expanduser().resolve(),
        Path(args.l29_ckpt).expanduser().resolve(),
        Path(args.eval_pool).expanduser().resolve(),
        seed=args.seed,
        eval_max_pieces_l26=args.eval_max_pieces_l26,
        eval_max_pieces_l29=args.eval_max_pieces_l29,
        run_l29_2ply=not bool(args.skip_l29_2ply),
        allow_seam_mismatch=bool(args.allow_seam_mismatch),
        max_batch=args.max_batch,
        out_json=out_p,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
