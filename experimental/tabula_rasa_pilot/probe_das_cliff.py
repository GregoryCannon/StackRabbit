#!/usr/bin/env python3
"""DAS-Cliff Fuzziness & Strategy Diagnostic for Level 29 DAS+QT Pure-RL checkpoints.

Measures:
  1. Paired held-out 1-ply vs. full_2ply (k1=5) evaluation on seed=91M (with QT/WC/LowD/AvgD).
  2. Direct N-board DAS-penalty calibration probe on real self-play boards where legal
     placements drop DAS below 15: compares 1-ply NN predicted penalty
     `V_1ply(b', 15) - V_1ply(b', d')` against exact 2-ply C++ physics
     `V_2ply(b', 15) - V_2ply(b', d')` (Pearson r, MAE, sign agreement on |delta_2ply| >= 0.05).
  3. Incoming DAS histogram, per-column average stack height AvgH[0..9], and clean H4 well
     probes V(c_w_H4, I) at das in {16, 10, 0}.
"""

from __future__ import annotations

import argparse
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

import deep_search as ds  # noqa: E402
import train_pilot as tp  # noqa: E402


def load_das_checkpoint(
    ckpt_path: Path, device: torch.device, weights_key: str = "ema_state_dict"
) -> tuple[tp.ConvRowTransformer, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    input_speed = str(ckpt.get("input_speed", "10hz"))
    if input_speed != "das_qt":
        raise ValueError(f"Expected input_speed='das_qt' in {ckpt_path}, got {input_speed!r}")
    if not bool(ckpt.get("stationary", False)):
        raise ValueError(f"Expected stationary=True in {ckpt_path}")
    if ckpt.get("use_das_globals") is not True or int(ckpt.get("global_dim") or 0) != tp.DAS_GLOBAL_DIM:
        raise ValueError(
            f"Expected use_das_globals=True and global_dim={tp.DAS_GLOBAL_DIM} in {ckpt_path}, "
            f"got use_das_globals={ckpt.get('use_das_globals')!r}, global_dim={ckpt.get('global_dim')!r}"
        )
    if weights_key not in ckpt:
        raise KeyError(
            f"Requested weights_key={weights_key!r} not found in {ckpt_path} "
            f"(available keys: {sorted(k for k in ckpt if 'state_dict' in k)})"
        )
    model = tp.build_tabula_rasa_model(
        str(ckpt["model_size"]),
        int(ckpt["max_lines"]),
        int(ckpt["num_bins"]),
        start_level=int(ckpt["start_level"]),
        fixed_level=bool(ckpt["fixed_level"]),
        base_lines=int(ckpt.get("base_lines", 0)),
        value_mode=str(ckpt.get("value_mode", "next_piece")),
        stationary=True,
        hl_v_min=float(ckpt["v_min"]),
        hl_v_max=float(ckpt["v_max"]),
        use_das_globals=True,
    ).to(device)
    tp.validate_hlgauss_edges_match(
        ckpt[weights_key], float(model.head.v_min), float(model.head.v_max), str(ckpt_path)
    )
    model.load_state_dict(ckpt[weights_key], strict=True)
    model.eval()
    return model, ckpt


def collect_strategy_and_das_drop_samples(
    lib: Any,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    *,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    start_level: int,
    value_mode: str,
    profile_games: int,
    profile_seed: int,
    max_pieces: int,
    target_drop_boards: int,
) -> tuple[dict[str, Any], list[tuple[np.ndarray, int, int, int, int]]]:
    """Plays greedy 1-ply games to collect AvgH[0..9], incoming DAS histogram, and reservoir-sampled d'<15 boards."""
    score_unit = tp.score_unit_for_level(start_level)
    zero_t = np.zeros(profile_games, dtype=np.float32)

    inc_das_hist = np.zeros(tp.DAS_MAX_CHARGE + 1, dtype=np.int64)
    col_h_sum = np.zeros(tp.BOARD_WIDTH, dtype=np.float64)
    board_count = 0

    # Uniform Algorithm R reservoir sampling over ALL unique qualifying (afterRows, prevPiece, d_low, flags, piece_idx)
    # encountered across the ENTIRE profile_games rollout (eliminating early-step height bias).
    drop_samples: list[tuple[np.ndarray, int, int, int, int]] = []
    seen_keys: set[bytes] = set()
    n_qual_seen = 0
    step_idx = 0
    rng = np.random.default_rng(profile_seed + 777)
    shifts = np.arange(tp.BOARD_WIDTH - 1, -1, -1, dtype=np.uint16)

    done_games = 0
    with tp.CppBatchEnv(
        lib,
        profile_games,
        0,
        max_pieces,
        seed_frac=0.0,
        seed=profile_seed,
        start_level=start_level,
        fixed_level=True,
        input_speed="das_qt",
        stationary=True,
    ) as env:
        while done_games < profile_games:
            cur_d = env.get_das_charge().copy()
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
                use_bf16,
                score_unit=score_unit,
                value_mode=value_mode,
                stationary=True,
            )
            chosen, _ = env.select_boltzmann(q_vals, zero_t, 0.03, 0.40, top_k=5)

            act_g = np.flatnonzero(env.offsets[1:] > env.offsets[:-1])
            if act_g.size > 0:
                inc_das_hist += np.bincount(cur_d[act_g], minlength=tp.DAS_MAX_CHARGE + 1)
                g_cand = env.offsets[:-1][act_g] + chosen[act_g]
                ch_rows = env.rows[g_cand]
                # Exact per-column stack height (0..20)
                bits = ((ch_rows[:, :, None] >> shifts[None, None, :]) & np.uint16(1)) != 0
                has_bit = bits.any(axis=1)
                first_row = np.argmax(bits, axis=1)
                col_h = np.where(has_bit, tp.BOARD_ROWS - first_row, 0)
                col_h_sum += col_h.sum(axis=0, dtype=np.float64)
                board_count += int(act_g.size)

                # Uniform reservoir sample of unique top-5 non-terminal candidates with dasAfter < 15
                # across ALL steps of the full 100-game rollout.
                if target_drop_boards > 0:
                    for g in act_g:
                        gi = int(g)
                        s = int(env.offsets[gi])
                        e = int(env.offsets[gi + 1])
                        cnt = e - s
                        k_top = min(cnt, 5)
                        q_g = q_vals[s:e]
                        top_local = (
                            np.arange(cnt) if k_top == cnt else np.argpartition(q_g, -k_top)[-k_top:]
                        )
                        low_cands = [
                            s + int(c)
                            for c in top_local
                            if env.terminal[s + int(c)] == 0 and int(env.das[s + int(c)]) < 15
                        ]
                        if not low_cands:
                            continue
                        ci = int(low_cands[int(rng.integers(0, len(low_cands)))])
                        r_arr = env.rows[ci]
                        p_val = int(env.piece[ci])
                        d_val = int(env.das[ci])
                        key = r_arr.tobytes() + bytes((p_val, d_val))
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        n_qual_seen += 1
                        if len(drop_samples) < target_drop_boards:
                            drop_samples.append((r_arr.copy(), p_val, d_val, int(env.move_flags[ci]), step_idx))
                        else:
                            j = int(rng.integers(0, n_qual_seen))
                            if j < target_drop_boards:
                                drop_samples[j] = (r_arr.copy(), p_val, d_val, int(env.move_flags[ci]), step_idx)

            n_done = env.step(chosen, auto_reset=False)
            done_games += n_done
            step_idx += 1

    tot_moves = max(1, int(inc_das_hist.sum()))
    profile = {
        "moves_sampled": tot_moves,
        "avg_h_by_col": [round(float(v / max(1, board_count)), 2) for v in col_h_sum],
        "incoming_das_hist": {str(d): int(inc_das_hist[d]) for d in range(tp.DAS_MAX_CHARGE + 1)},
        "incoming_das_buckets_pct": {
            "d0": round(100.0 * float(inc_das_hist[0]) / tot_moves, 2),
            "d1_5": round(100.0 * float(inc_das_hist[1:6].sum()) / tot_moves, 2),
            "d6_9": round(100.0 * float(inc_das_hist[6:10].sum()) / tot_moves, 2),
            "d10_14": round(100.0 * float(inc_das_hist[10:15].sum()) / tot_moves, 2),
            "d15": round(100.0 * float(inc_das_hist[15]) / tot_moves, 2),
            "d16": round(100.0 * float(inc_das_hist[16]) / tot_moves, 2),
        },
    }
    return profile, drop_samples


def evaluate_das_penalty_calibration(
    lib: Any,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    drop_samples: list[tuple[np.ndarray, int, int, int, int]],
    *,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    start_level: int,
    value_mode: str,
) -> dict[str, Any]:
    """Compares 1-ply NN penalty V_1(b',15)-V_1(b',d') vs exact 2-ply V_2(b',15)-V_2(b',d')."""
    n = len(drop_samples)
    if n == 0:
        return {"n_boards": 0}
    score_unit = tp.score_unit_for_level(start_level)
    rows = np.stack([s[0] for s in drop_samples], axis=0)
    piece = np.array([s[1] for s in drop_samples], dtype=np.uint8)
    d_low = np.array([s[2] for s in drop_samples], dtype=np.uint8)
    flags = np.array([s[3] for s in drop_samples], dtype=np.uint8)
    piece_idx = np.array([s[4] for s in drop_samples], dtype=np.int32)
    any_nz = rows != 0
    sample_max_h = np.where(any_nz.any(axis=1), tp.BOARD_ROWS - np.argmax(any_nz, axis=1), 0)
    d_ref = np.full(n, 15, dtype=np.uint8)
    lines0 = np.zeros(n, dtype=np.int32)
    lv = np.full(n, start_level, dtype=np.int32)
    r_zero = np.zeros(n, dtype=np.float32)

    v_max_f = float(model.head.v_max)
    v1_ref = np.clip(
        tp.infer_values(
            model, fe, rows, piece, lines0, lv, 0, device, max_batch, use_bf16,
            value_mode=value_mode, stationary=True, das_u8=d_ref,
        ),
        0.0,
        v_max_f,
    )
    v1_low = np.clip(
        tp.infer_values(
            model, fe, rows, piece, lines0, lv, 0, device, max_batch, use_bf16,
            value_mode=value_mode, stationary=True, das_u8=d_low,
        ),
        0.0,
        v_max_f,
    )
    delta_1ply = (v1_ref - v1_low).astype(np.float64)

    # Exact 2-ply expectimax value from (b', prevPiece, das=15) vs (b', prevPiece, das=d_low)
    v2_ref = ds.eval_subtree_expectimax(
        lib, model, fe, rows, piece, lines0, lv, r_zero, (0,), ply_idx=1,
        max_lines=0, start_level=start_level, fixed_level=True, score_unit=score_unit,
        device=device, max_batch=max_batch, use_bf16=use_bf16, value_mode=value_mode,
        dedup=True, max_parents_chunk=256, input_speed="das_qt", stationary=True, par_das=d_ref,
    )
    v2_low = ds.eval_subtree_expectimax(
        lib, model, fe, rows, piece, lines0, lv, r_zero, (0,), ply_idx=1,
        max_lines=0, start_level=start_level, fixed_level=True, score_unit=score_unit,
        device=device, max_batch=max_batch, use_bf16=use_bf16, value_mode=value_mode,
        dedup=True, max_parents_chunk=256, input_speed="das_qt", stationary=True, par_das=d_low,
    )
    delta_2ply = (v2_ref - v2_low).astype(np.float64)

    def _summarize(mask: np.ndarray) -> dict[str, Any]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"n": 0}
        x = delta_1ply[mask]
        y = delta_2ply[mask]
        err = x - y
        mae = float(np.abs(err).mean())
        rmse = float(math.sqrt(float((err * err).mean())))
        p90_abs_err = float(np.percentile(np.abs(err), 90))
        if cnt > 1 and float(x.std()) > 1e-9 and float(y.std()) > 1e-9:
            corr = float(np.corrcoef(x, y)[0, 1])
        else:
            corr = 0.0
        sig_mask = np.abs(y) >= 0.05
        sig_n = int(sig_mask.sum())
        sign_agree = (
            round(float(100.0 * np.mean((x[sig_mask] * y[sig_mask]) > 0.0)), 1) if sig_n > 0 else None
        )
        return {
            "n": cnt,
            "mean_1ply_teq": round(float(x.mean()), 4),
            "mean_2ply_teq": round(float(y.mean()), 4),
            "mean_1ply_pts": round(float(x.mean() * score_unit), 0),
            "mean_2ply_pts": round(float(y.mean() * score_unit), 0),
            "pearson_r": round(corr, 4),
            "mae_teq": round(mae, 4),
            "rmse_teq": round(rmse, 4),
            "p90_abs_err_teq": round(p90_abs_err, 4),
            "n_nontrivial_ge0p05": sig_n,
            "sign_agree_pct": sign_agree,
        }

    all_m = np.ones(n, dtype=bool)
    d0_m = d_low == 0
    qt_m = (flags & tp.MOVE_FLAG_QUICKTAP) != 0
    mid_m = (d_low >= 1) & (d_low < 15)
    return {
        "n_boards": n,
        "mean_max_h": round(float(sample_max_h.mean()), 2),
        "p90_max_h": round(float(np.percentile(sample_max_h, 90)), 1),
        "mean_piece_idx": round(float(piece_idx.mean()), 1),
        "all_d_lt15": _summarize(all_m),
        "d_eq_0": _summarize(d0_m),
        "qt_moves": _summarize(qt_m),
        "d_1_to_14": _summarize(mid_m),
    }


def evaluate_h4_well_probes(
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    *,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    start_level: int,
    value_mode: str,
) -> dict[str, dict[str, float]]:
    """Evaluates V(c_w_H4, nextPiece=I) across wells c0..c9 at das in {16, 10, 0}."""
    if value_mode != "next_piece":
        raise ValueError(f"evaluate_h4_well_probes requires value_mode='next_piece', got {value_mode!r}")
    boards = np.zeros((tp.BOARD_WIDTH, tp.BOARD_ROWS), dtype=np.uint16)
    for w in range(tp.BOARD_WIDTH):
        boards[w, tp.BOARD_ROWS - 4 :] = np.uint16(0x3FF ^ (1 << (9 - w)))
    lines0 = np.zeros(tp.BOARD_WIDTH, dtype=np.int32)
    lv = np.full(tp.BOARD_WIDTH, start_level, dtype=np.int32)
    out: dict[str, dict[str, float]] = {}
    for d in (16, 10, 0):
        das_arr = np.full(tp.BOARD_WIDTH, d, dtype=np.uint8)
        all7 = tp.infer_all7_values(
            model, fe, boards, lines0, lv, 0, device, max_batch, use_bf16, stationary=True, das_u8=das_arr
        )
        out[f"das_{d}"] = {f"c{w}": round(float(all7[w, 0]), 3) for w in range(tp.BOARD_WIDTH)}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="DAS-Cliff Fuzziness & Strategy Diagnostic")
    p.add_argument("--ckpt", required=True, help="Path to DAS+QT checkpoint (.pt)")
    p.add_argument("--weights-key", default="ema_state_dict", choices=["ema_state_dict", "state_dict"])
    p.add_argument("--eval-1ply-games", type=int, default=100)
    p.add_argument("--eval-2ply-games", type=int, default=100)
    p.add_argument("--eval-seed", type=int, default=91000000)
    p.add_argument("--eval-max-pieces", type=int, default=2000)
    p.add_argument("--k1", type=int, default=5, help="Top-k1 ply-1 contenders for full_2ply")
    p.add_argument("--probe-boards", type=int, default=500)
    p.add_argument("--profile-games", type=int, default=100)
    p.add_argument("--max-infer-batch", type=int, default=8192)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--out-json", required=True)
    args = p.parse_args()
    if (
        args.eval_1ply_games <= 0
        or args.eval_2ply_games <= 0
        or args.profile_games <= 0
        or args.eval_max_pieces <= 0
        or args.probe_boards < 0
    ):
        raise ValueError("Game counts and eval_max_pieces must be > 0 (and probe_boards >= 0)")

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = ds.bind_deep_search_lib(tp.load_env_lib())
    fe = tp.BoardFeatureExtractor().to(device)
    ckpt_path = Path(args.ckpt).expanduser().resolve()
    model, ckpt = load_das_checkpoint(ckpt_path, device, args.weights_key)
    start_level = int(ckpt["start_level"])
    value_mode = str(ckpt.get("value_mode", "next_piece"))

    print(
        f"[probe_das_cliff] ckpt={ckpt_path.name} model={ckpt['model_size']} opt={ckpt.get('opt_steps')} "
        f"device={device} 1ply={args.eval_1ply_games}g 2ply(k1={args.k1})={args.eval_2ply_games}g "
        f"probe_boards={args.probe_boards}",
        flush=True,
    )

    ev_1ply = ds.run_deep_eval(
        lib, model, fe, ds.DeepSearchConfig("1ply", depth=1),
        num_games=args.eval_1ply_games, seed=args.eval_seed, max_lines=0,
        eval_max_pieces=args.eval_max_pieces, start_level=start_level, fixed_level=True,
        value_mode=value_mode, device=device, max_batch=args.max_infer_batch, use_bf16=bool(args.bf16),
        return_per_game_scores=True, progress_interval_sec=0.0, input_speed="das_qt", stationary=True,
    )
    ev_2ply = ds.run_deep_eval(
        lib, model, fe, ds.DeepSearchConfig(f"2ply_k{args.k1}", depth=2, k1=args.k1, dedup=True),
        num_games=args.eval_2ply_games, seed=args.eval_seed, max_lines=0,
        eval_max_pieces=args.eval_max_pieces, start_level=start_level, fixed_level=True,
        value_mode=value_mode, device=device, max_batch=args.max_infer_batch, use_bf16=bool(args.bf16),
        return_per_game_scores=True, progress_interval_sec=30.0, input_speed="das_qt", stationary=True,
    )

    n_pair = min(args.eval_1ply_games, args.eval_2ply_games)
    s1 = ev_1ply.pop("per_game_scores")
    s2 = ev_2ply.pop("per_game_scores")
    diff = s2[:n_pair] - s1[:n_pair]
    pair_delta = float(diff.mean())
    pair_se = float(diff.std(ddof=1) / math.sqrt(n_pair)) if n_pair > 1 else 0.0
    pair_z = (pair_delta / pair_se) if pair_se > 1e-9 else 0.0
    rel_gain_pct = 100.0 * pair_delta / max(1.0, float(s1[:n_pair].mean()))

    profile, drop_samples = collect_strategy_and_das_drop_samples(
        lib, model, fe, device=device, max_batch=args.max_infer_batch, use_bf16=bool(args.bf16),
        start_level=start_level, value_mode=value_mode, profile_games=args.profile_games,
        profile_seed=args.eval_seed + 1000000, max_pieces=args.eval_max_pieces,
        target_drop_boards=args.probe_boards,
    )
    cal = evaluate_das_penalty_calibration(
        lib, model, fe, drop_samples, device=device, max_batch=args.max_infer_batch,
        use_bf16=bool(args.bf16), start_level=start_level, value_mode=value_mode,
    )
    h4_probes = evaluate_h4_well_probes(
        model, fe, device=device, max_batch=args.max_infer_batch, use_bf16=bool(args.bf16),
        start_level=start_level, value_mode=value_mode,
    )

    elapsed = time.time() - t0
    report = {
        "ckpt": str(ckpt_path),
        "weights_key": args.weights_key,
        "model_size": str(ckpt["model_size"]),
        "opt_steps": int(ckpt.get("opt_steps", 0)),
        "eval_seed": args.eval_seed,
        "eval_1ply": ev_1ply,
        "eval_2ply": ev_2ply,
        "paired_2ply_minus_1ply": {
            "n_games": n_pair,
            "mean_1ply_paired": round(float(s1[:n_pair].mean()), 1),
            "mean_2ply_paired": round(float(s2[:n_pair].mean()), 1),
            "delta": round(pair_delta, 1),
            "se": round(pair_se, 1),
            "z": round(pair_z, 2),
            "rel_gain_pct": round(rel_gain_pct, 2),
        },
        "das_penalty_calibration": cal,
        "strategy_profile": profile,
        "h4_well_probes_I": h4_probes,
        "total_sec": round(elapsed, 2),
    }
    out_path = Path(args.out_json).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tp.atomic_json_save(report, out_path)

    print(
        f"[1ply {args.eval_1ply_games}g] {ev_1ply['mean_score']:,.0f} ± {ev_1ply['se_score']:,.0f} "
        f"(med={ev_1ply['median_score']:,.0f}, max={ev_1ply['max_score']:,.0f}, "
        f"lines={ev_1ply['mean_lines']:.1f}, TRT={ev_1ply['trt_pct']:.1f}%, "
        f"QT={ev_1ply['qt_move_pct']:.1f}%, WC={ev_1ply['wall_charge_pct']:.1f}%, "
        f"LowD={ev_1ply['low_das_pct']:.1f}%, AvgD={ev_1ply['mean_incoming_das']:.2f})",
        flush=True,
    )
    print(
        f"[2ply k1={args.k1} {args.eval_2ply_games}g] {ev_2ply['mean_score']:,.0f} ± {ev_2ply['se_score']:,.0f} "
        f"(med={ev_2ply['median_score']:,.0f}, max={ev_2ply['max_score']:,.0f}, "
        f"lines={ev_2ply['mean_lines']:.1f}, TRT={ev_2ply['trt_pct']:.1f}%, "
        f"QT={ev_2ply['qt_move_pct']:.1f}%, WC={ev_2ply['wall_charge_pct']:.1f}%, "
        f"LowD={ev_2ply['low_das_pct']:.1f}%, AvgD={ev_2ply['mean_incoming_das']:.2f}, "
        f"ms/mv={ev_2ply['ms_per_move']:.2f}, dedup={ev_2ply['dedup_ratio']:.2f}x)",
        flush=True,
    )
    print(
        f"[paired {n_pair}g] 2ply - 1ply = {pair_delta:+,.0f} ± {pair_se:,.0f} ({pair_z:+.1f}σ, {rel_gain_pct:+.1f}%)",
        flush=True,
    )
    all_c = cal.get("all_d_lt15", {})
    if all_c.get("n", 0) > 0:
        sa_str = "N/A" if all_c["sign_agree_pct"] is None else f"{all_c['sign_agree_pct']:.1f}%"
        print(
            f"[DAS-cliff n={all_c['n']} maxH={cal['mean_max_h']:.2f}(p90={cal['p90_max_h']:.0f}) "
            f"pc={cal['mean_piece_idx']:.1f}] mean_1ply={all_c['mean_1ply_teq']:.4f} ({all_c['mean_1ply_pts']:,.0f}) vs "
            f"mean_2ply={all_c['mean_2ply_teq']:.4f} ({all_c['mean_2ply_pts']:,.0f}) | "
            f"r={all_c['pearson_r']:.3f} MAE={all_c['mae_teq']:.4f} Teq RMSE={all_c['rmse_teq']:.4f} "
            f"sign_agree={sa_str} (n_sig={all_c['n_nontrivial_ge0p05']})",
            flush=True,
        )
    print(f"[stack AvgH] {profile['avg_h_by_col']}", flush=True)
    print(f"[DAS buckets%] {profile['incoming_das_buckets_pct']}", flush=True)
    print(f"[H4 I das=16] {h4_probes['das_16']}", flush=True)
    print(f"[H4 I das=0 ] {h4_probes['das_0']}", flush=True)
    print(f"[probe_das_cliff] saved -> {out_path} in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
