#!/usr/bin/env python3
"""Gate 2B: Evaluates stationary Level 29 DAS+QT Seam Honesty & Empty-Board Non-Regression.

Runs three quantitative checks on any stationary Level 29 DAS+QT checkpoint:
  1. Empty-board 500g held-out non-regression (seed=91,000,000, 1-ply, eval_max_pieces=1600):
     no regression > 1,500 pts below the pre-grounding champion (42,236 pts -> >= 40,736 pts).
  2. Handoff calibration across the 300-board disjoint eval pool (`l29_handoff_eval_300.npz`,
     4 strata: c0_well, c9_well, c2_c3_well, messy_h6_10):
       - Predicted V_L29(board, prev_piece, das) in NES points (exact seam formula, handling
         prev_piece == 255 via NES_STATIONARY_PROB bit-identical to sampleOpeningPiece)
       - Realized 1-ply L29 rollout score averaged over M independent seeds per board (default M=8)
       - Pass criteria: overall |pred - real| <= 2,000 pts AND outer-well (c0/c9) pred - real <= +2,500 pts.
  3. Canonical structural value-gradient probes (exact NES_STATIONARY_PROB over next piece):
       - V(c2/c3 H4, das=16) > V(empty, das=16) + 25,000
       - V(c2/c3 H4, das=16) > V(c0 H6, das=16) + 30,000
"""

from __future__ import annotations

import argparse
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

import train_pilot as tp  # noqa: E402

STRATUM_NAMES = {
    0: "c0_well",
    1: "c9_well",
    2: "c2_c3_well",
    3: "messy_h6_10",
}
L29_UNIT = tp.score_unit_for_level(29)  # 36,000
# Exact stationary distribution of NES_TRANSITION_NUM (bit-identical to core_20row.hpp:93-97).
NES_STATIONARY_PROB = (
    np.array([46655, 47988, 46655, 47989, 49284, 49321, 48024], dtype=np.float64) / 335916.0
).astype(np.float32)


def _flat_well(well_col: int, height: int) -> np.ndarray:
    b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
    if height > 0:
        mask = np.uint16(0x3FF ^ (1 << (9 - well_col)))
        b[tp.BOARD_ROWS - height :] = mask
    return b


@torch.inference_mode()
def eval_l29_expected_pts(
    seam_eval: tp.SeamPayoutEvaluator,
    rows_u16: np.ndarray,
    prev_piece_u8: np.ndarray,
    das_u8: np.ndarray,
) -> np.ndarray:
    """Computes exact expected L29 seam value in NES points, supporting prev_piece in 0..6 or 255."""
    n = int(rows_u16.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64)
    out = np.zeros(n, dtype=np.float64)
    norm_mask = prev_piece_u8 < tp.NUM_PIECES
    open_mask = prev_piece_u8 == 0xFF
    if not bool(np.all(norm_mask | open_mask)):
        raise ValueError("prev_piece entries must be in 0..6 or 255")

    if bool(norm_mask.any()):
        idx = np.flatnonzero(norm_mask)
        teq = seam_eval.eval_handoffs(
            rows_u16[idx],
            prev_piece_u8[idx],
            np.full(idx.size, 30, dtype=np.int32),
            caller_max_lines=30,
            caller_score_unit=L29_UNIT,
            das_u8=das_u8[idx],
        )
        out[idx] = teq.astype(np.float64) * L29_UNIT

    if bool(open_mask.any()):
        idx = np.flatnonzero(open_mask)
        r_sub = rows_u16[idx]
        d_sub = das_u8[idx]
        spawn_alive = (
            ((r_sub[:, 0:1] & tp.NES_SPAWN_ROW0_MASK[None, :]) == 0)
            & ((r_sub[:, 1:2] & tp.NES_SPAWN_ROW1_MASK[None, :]) == 0)
        )
        if bool(spawn_alive.any()):
            raw7 = tp.infer_all7_values(
                seam_eval.model,
                seam_eval.fe,
                r_sub,
                np.zeros(idx.size, dtype=np.int32),
                np.full(idx.size, 29, dtype=np.int32),
                0,
                seam_eval.device,
                seam_eval.max_batch,
                seam_eval.use_bf16,
                rem_horizon=0,
                stationary=True,
                das_u8=d_sub,
            )
            v7 = np.where(spawn_alive, np.clip(raw7, 0.0, float(seam_eval.model.head.v_max)), np.float32(0.0))
            exp_teq = (v7 * NES_STATIONARY_PROB[None, :]).sum(axis=1, dtype=np.float64)
            out[idx] = exp_teq * L29_UNIT
    return out


def evaluate_canonical_l29_probes(
    seam_eval: tp.SeamPayoutEvaluator,
) -> dict[str, float]:
    """Evaluates canonical L29 handoff probes in NES points under exact NES_STATIONARY_PROB."""
    empty = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
    spire18 = _flat_well(0, 6)
    spire18[2:14] = np.uint16((1 << (9 - 4)) | (1 << (9 - 5)))
    probe_defs: list[tuple[str, np.ndarray, int]] = [
        ("empty_d16", empty, 16),
        ("empty_d0", empty, 0),
        ("c2_H4_d16", _flat_well(2, 4), 16),
        ("c3_H4_d16", _flat_well(3, 4), 16),
        ("c2_H4_d0", _flat_well(2, 4), 0),
        ("c3_H4_d0", _flat_well(3, 4), 0),
        ("c0_H4_d16", _flat_well(0, 4), 16),
        ("c0_H6_d16", _flat_well(0, 6), 16),
        ("c9_H4_d16", _flat_well(9, 4), 16),
        ("c9_H6_d16", _flat_well(9, 6), 16),
        ("c0_H10_d16", _flat_well(0, 10), 16),
        ("clean_H14_d16", _flat_well(3, 14), 16),
        ("spire_H18_d16", spire18, 16),
    ]
    rows_arr = np.stack([b for _, b, _ in probe_defs], axis=0)
    prev_arr = np.full(len(probe_defs), 0xFF, dtype=np.uint8)
    das_arr = np.asarray([d for _, _, d in probe_defs], dtype=np.uint8)
    pts = eval_l29_expected_pts(seam_eval, rows_arr, prev_arr, das_arr)
    out = {name: round(float(val), 1) for (name, _, _), val in zip(probe_defs, pts)}
    out["c2c3_H4_d16_avg"] = round(0.5 * (out["c2_H4_d16"] + out["c3_H4_d16"]), 1)
    return out


def rollout_l29_from_pool(
    lib: ctypes.CDLL,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    device: torch.device,
    rows: np.ndarray,
    prev_piece: np.ndarray,
    das: np.ndarray,
    *,
    repeats: int = 8,
    eval_max_pieces: int = 1600,
    base_seed: int = 92000000,
    max_batch: int = 6144,
) -> np.ndarray:
    """Plays `repeats` independent 1-ply L29 rollouts per board; returns shape (repeats, N) scores."""
    n = int(rows.shape[0])
    lines_z = np.zeros(n, dtype=np.int32)
    level_29 = np.full(n, 29, dtype=np.int32)
    zero_t = np.zeros(n, dtype=np.float32)
    all_scores = np.zeros((repeats, n), dtype=np.float64)
    t0 = time.time()

    with tp.CppBatchEnv(
        lib,
        n,
        0,
        eval_max_pieces,
        seed_frac=0.0,
        seed=base_seed,
        start_level=29,
        fixed_level=True,
        base_lines=0,
        input_speed="das_qt",
        stationary=True,
    ) as env:
        for rep in range(repeats):
            rep_seed = base_seed + rep * 100003
            completed: list[tp.EpisodeSummary] = []
            n_imm = env.reset_from_boards(rep_seed, rows, lines_z, level_29, prev_piece, das=das)
            for i in range(n_imm):
                cs = tp.EpisodeSummary()
                ctypes.memmove(ctypes.byref(cs), ctypes.byref(env.summaries[i]), ctypes.sizeof(tp.EpisodeSummary))
                completed.append(cs)
            while len(completed) < n:
                total = env.expand()
                if total == 0:
                    break
                q_vals, _ = tp.compute_candidate_q_values(
                    env,
                    total,
                    model,
                    fe,
                    0,
                    device,
                    max_batch,
                    False,
                    score_unit=L29_UNIT,
                    value_mode="next_piece",
                    stationary=True,
                )
                chosen, _ = env.select_boltzmann(q_vals, zero_t, 0.01, 0.10, top_k=5)
                n_done = env.step(chosen, auto_reset=False)
                for i in range(n_done):
                    cs = tp.EpisodeSummary()
                    ctypes.memmove(ctypes.byref(cs), ctypes.byref(env.summaries[i]), ctypes.sizeof(tp.EpisodeSummary))
                    completed.append(cs)
            completed.sort(key=lambda s: int(s.gameIdx))
            if len(completed) != n:
                raise RuntimeError(f"Expected {n} completed games on rep {rep}, got {len(completed)}")
            all_scores[rep] = np.array([float(s.score) for s in completed], dtype=np.float64)
            print(
                f"[gate2b] handoff rep {rep + 1}/{repeats} ({n}g) mean={all_scores[rep].mean():,.0f} "
                f"elapsed={time.time() - t0:.1f}s",
                file=sys.stderr,
                flush=True,
            )
    return all_scores


def _slice_stats(pred: np.ndarray, real_by_rep: np.ndarray) -> dict[str, Any]:
    repeats, n = int(real_by_rep.shape[0]), int(pred.shape[0])
    real_mean_per_board = real_by_rep.mean(axis=0)
    diff = pred - real_mean_per_board
    se_real = float(real_mean_per_board.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    se_bias = float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    # Pure within-board Monte Carlo SE of the slice mean (0 when repeats == 1)
    mc_se = (
        float(math.sqrt(float(real_by_rep.var(axis=0, ddof=1).sum()) / (repeats * n * n)))
        if (repeats > 1 and n > 0)
        else 0.0
    )
    corr = (
        float(np.corrcoef(pred, real_mean_per_board)[0, 1])
        if (n > 1 and pred.std() > 0 and real_mean_per_board.std() > 0)
        else 0.0
    )
    return {
        "n": n,
        "pred_mean": round(float(pred.mean()), 1),
        "real_mean": round(float(real_mean_per_board.mean()), 1),
        "real_se": round(se_real, 1),
        "bias_pred_minus_real": round(float(diff.mean()), 1),
        "bias_se": round(se_bias, 1),
        "mc_se": round(mc_se, 1),
        "mae_finite_m": round(float(np.abs(diff).mean()), 1),
        "pos_err_p95_finite_m": round(float(np.percentile(diff, 95)), 1),
        "pearson_r_finite_m": round(corr, 4),
    }


def run_seam_honesty_gate(
    ckpt_path: Path,
    eval_pool_path: Path,
    *,
    empty_games: int = 500,
    empty_seed: int = 91000000,
    empty_ref_score: float = 42236.0,
    handoff_repeats: int = 8,
    handoff_seed: int = 92000000,
    eval_max_pieces: int = 1600,
    max_batch: int = 6144,
    device: torch.device | None = None,
) -> dict[str, Any]:
    if empty_games <= 0:
        raise ValueError(f"--empty-games must be > 0, got {empty_games}")
    if handoff_repeats <= 0:
        raise ValueError(f"--handoff-repeats must be > 0, got {handoff_repeats}")
    if eval_max_pieces <= 0:
        raise ValueError(f"--eval-max-pieces must be > 0, got {eval_max_pieces}")
    if max_batch <= 0:
        raise ValueError(f"--max-batch must be > 0, got {max_batch}")
    for sname, sval in (("empty_seed", empty_seed), ("handoff_seed", handoff_seed)):
        if not (0 <= sval < (1 << 63)):
            raise ValueError(f"{sname} must be in [0, 2^63), got {sval}")

    t0 = time.time()
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Validate eval pool and checkpoint BEFORE running any GPU work (fail fast!).
    rows, _lines, prev_piece, das = tp.load_and_validate_start_pool_das(eval_pool_path, 0, stationary=True)
    if das is None:
        raise ValueError(f"Eval pool {eval_pool_path} missing required 'das' column")
    with np.load(eval_pool_path, allow_pickle=False) as z:
        if "stratum" not in z.files:
            raise ValueError(f"Eval pool {eval_pool_path} missing required 'stratum' key")
        strata = tp.checked_int_array(z["stratum"], np.uint8, "stratum")
    if strata.shape != (rows.shape[0],):
        raise ValueError(f"Eval pool stratum shape {strata.shape} != ({rows.shape[0]},)")
    outer_mask = (strata == 0) | (strata == 1)
    if not bool(outer_mask.any()):
        raise ValueError("Eval pool contains zero outer-well (stratum 0 or 1) boards")

    lib = tp.load_env_lib()
    fe = tp.BoardFeatureExtractor().to(device)
    seam_eval = tp.SeamPayoutEvaluator(ckpt_path, fe, device, max_batch=max_batch, use_bf16=False)
    if (not seam_eval.stationary) or seam_eval.start_level != 29 or (not seam_eval.use_das_globals):
        raise ValueError(
            f"Expected stationary L29 das_qt checkpoint, got stationary={seam_eval.stationary}, "
            f"start_level={seam_eval.start_level}, input_speed={seam_eval.input_speed!r}"
        )

    # 1) Empty-board non-regression (500g seed=91M)
    print(f"[gate2b] running {empty_games}g empty-board eval on {ckpt_path.parent.name}/{ckpt_path.name}...", file=sys.stderr, flush=True)
    ev_empty = tp.run_greedy_eval(
        lib,
        seam_eval.model,
        fe,
        num_games=empty_games,
        max_lines=0,
        eval_max_pieces=eval_max_pieces,
        eval_seed=empty_seed,
        device=device,
        max_batch=max_batch,
        use_bf16=False,
        start_level=29,
        fixed_level=True,
        base_lines=0,
        score_unit=L29_UNIT,
        value_mode="next_piece",
        search_mode="1ply",
        input_speed="das_qt",
        stationary=True,
    )
    if ev_empty is None:
        raise RuntimeError("Empty-board run_greedy_eval returned None")
    print(
        f"[gate2b] empty {empty_games}g mean={ev_empty['mean_score']:,.1f} +- {ev_empty['se_score']:,.1f} "
        f"(elapsed={time.time() - t0:.1f}s)",
        file=sys.stderr,
        flush=True,
    )

    # 2) Handoff calibration across disjoint eval pool
    pred_pts = eval_l29_expected_pts(seam_eval, rows, prev_piece, das)
    real_by_rep = rollout_l29_from_pool(
        lib,
        seam_eval.model,
        fe,
        device,
        rows,
        prev_piece,
        das,
        repeats=handoff_repeats,
        eval_max_pieces=eval_max_pieces,
        base_seed=handoff_seed,
        max_batch=max_batch,
    )

    overall = _slice_stats(pred_pts, real_by_rep)
    by_stratum: dict[str, Any] = {}
    for sid in sorted(set(int(x) for x in strata)):
        mask = strata == sid
        sname = STRATUM_NAMES.get(sid, f"stratum_{sid}")
        by_stratum[sname] = _slice_stats(pred_pts[mask], real_by_rep[:, mask])

    outer_stats = _slice_stats(pred_pts[outer_mask], real_by_rep[:, outer_mask])

    # 3) Canonical structural probes
    probes = evaluate_canonical_l29_probes(seam_eval)

    # Gate 2B pass criteria (one-sided empty non-regression: improvements pass)
    empty_mean = float(ev_empty["mean_score"])
    empty_delta = empty_mean - float(empty_ref_score)
    pass_empty = empty_mean >= (float(empty_ref_score) - 1500.0)
    pass_overall_bias = abs(float(overall["bias_pred_minus_real"])) <= 2000.0
    pass_outer_bias = float(outer_stats["bias_pred_minus_real"]) <= 2500.0
    pass_grad_empty = float(probes["c2c3_H4_d16_avg"]) > float(probes["empty_d16"]) + 25000.0
    pass_grad_outer = float(probes["c2c3_H4_d16_avg"]) > float(probes["c0_H6_d16"]) + 30000.0
    gate_pass = all([pass_empty, pass_overall_bias, pass_outer_bias, pass_grad_empty, pass_grad_outer])

    return {
        "ckpt": str(ckpt_path.resolve()),
        "weights_key": seam_eval.weights_key,
        "eval_pool": str(eval_pool_path.resolve()),
        "elapsed_sec": round(time.time() - t0, 1),
        "empty_board_eval": {
            "games": int(ev_empty["games"]),
            "mean_score": round(empty_mean, 1),
            "se_score": round(float(ev_empty["se_score"]), 1),
            "median_score": round(float(ev_empty["median_score"]), 1),
            "max_score": round(float(ev_empty["max_score"]), 1),
            "mean_lines": round(float(ev_empty["mean_lines"]), 2),
            "trt_pct": round(float(ev_empty["trt_pct"]), 2),
            "qt_move_pct": float(ev_empty["qt_move_pct"]),
            "wall_charge_pct": float(ev_empty["wall_charge_pct"]),
            "ref_score": float(empty_ref_score),
            "delta_vs_ref": round(empty_delta, 1),
        },
        "handoff_repeats": int(handoff_repeats),
        "handoff_overall": overall,
        "handoff_outer_c0_c9": outer_stats,
        "handoff_by_stratum": by_stratum,
        "canonical_probes_pts": probes,
        "gate_checks": {
            "empty_non_regression": pass_empty,
            "overall_abs_bias_le_2000": pass_overall_bias,
            "outer_pos_bias_le_2500": pass_outer_bias,
            "c2c3_H4_gt_empty_plus_25k": pass_grad_empty,
            "c2c3_H4_gt_c0H6_plus_30k": pass_grad_outer,
            "ALL_PASS": gate_pass,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Gate 2B: Stationary L29 DAS+QT Seam Honesty Evaluator")
    p.add_argument("--ckpt", required=True, help="Path to stationary L29 DAS+QT checkpoint (.pt)")
    p.add_argument(
        "--eval-pool",
        default="experimental/tabula_rasa_pilot/runs/l26_29_pools/l29_handoff_eval_300.npz",
    )
    p.add_argument("--empty-games", type=int, default=500)
    p.add_argument("--empty-seed", type=int, default=91000000)
    p.add_argument("--empty-ref-score", type=float, default=42236.0)
    p.add_argument("--handoff-repeats", type=int, default=8)
    p.add_argument("--handoff-seed", type=int, default=92000000)
    p.add_argument("--eval-max-pieces", type=int, default=1600)
    p.add_argument("--max-batch", type=int, default=6144)
    p.add_argument("--out-json", default="")
    p.add_argument("--fail-on-gate", action="store_true", help="Exit with code 2 if Gate 2B ALL_PASS is False")
    args = p.parse_args()

    res = run_seam_honesty_gate(
        Path(args.ckpt).expanduser().resolve(),
        Path(args.eval_pool).expanduser().resolve(),
        empty_games=args.empty_games,
        empty_seed=args.empty_seed,
        empty_ref_score=args.empty_ref_score,
        handoff_repeats=args.handoff_repeats,
        handoff_seed=args.handoff_seed,
        eval_max_pieces=args.eval_max_pieces,
        max_batch=args.max_batch,
    )
    if args.out_json:
        out_p = Path(args.out_json).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tp.atomic_json_save(res, out_p)
    print(json.dumps(res, indent=2), flush=True)
    if args.fail_on_gate and not res["gate_checks"]["ALL_PASS"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
