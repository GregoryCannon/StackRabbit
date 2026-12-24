#!/usr/bin/env python3
"""Value-First 2-Ply Self-Distillation Trainer (V1, V1_mc, V2_diff, rc_l).

Trains a `ConvRowTransformer` (`rc_m`, `rc_l`, `m`, `s`) on a cached 7-head exact 2-ply
Bellman harvest produced by `harvest_2ply_7head.py`:
  - V1 (`--mc-weight 0 --diff-weight 0`): Pure exact 7-head 2-ply Bellman HL-Gauss loss.
  - V1_mc (`--mc-weight 0.25 --diff-weight 0`): Exact 7-head 2-ply Bellman blended with
    unbiased realized clean-game MC returns on the actual spawned next piece.
  - V2_diff (`--diff-weight > 0`): Packs D sibling decisions (D*k_pad <= batch_size) into a
    single static-shape forward pass to combine 7-head absolute HL-Gauss supervision with
    Direct Sibling-Difference Huber Loss (delta=0.05 Teq) on continuous expected values —
    cancelling the ~15 Teq parent baseline without softmax 1/T gradient explosions.

Splits train/val strictly by contiguous `game_id` (90/10 per clean and danger strata) so
zero boards or decisions leak across splits, evaluates OOD probes + val 7-head MAE + val
sibling-difference MAE + val 2-ply top-1/regret every epoch, persists `latest.pt` +
`distill_summary.json` atomically every epoch, selects `best_ema.pt` strictly among
OOD-passing epochs, and optionally runs a held-out 500-game 1-ply shootout.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_warmstart as bw  # noqa: E402
import train_pilot as tp  # noqa: E402


def split_harvest_by_game(
    data: dict[str, np.ndarray],
    val_frac: float = 0.10,
) -> dict[str, np.ndarray]:
    """Contiguous game-level train/val split stratified across clean and danger games."""
    if not (0.0 < val_frac < 0.5):
        raise ValueError(f"val_frac must be in (0, 0.5), got {val_frac}")

    b_gid = data["b_game_id"]
    b_clean = data["b_is_clean"]
    d_gid = data["d_game_id"]

    val_gids_list: list[np.ndarray] = []
    train_gids_list: list[np.ndarray] = []
    for clean_flag in (1, 0):
        gids = np.unique(b_gid[b_clean == clean_flag])
        if gids.size == 0:
            continue
        gids.sort()
        n_val = max(1, int(round(gids.size * val_frac))) if gids.size >= 2 else 0
        if n_val > 0:
            train_gids_list.append(gids[:-n_val])
            val_gids_list.append(gids[-n_val:])
        else:
            train_gids_list.append(gids)

    train_gids = np.concatenate(train_gids_list) if train_gids_list else np.empty(0, dtype=np.int32)
    val_gids = np.concatenate(val_gids_list) if val_gids_list else np.empty(0, dtype=np.int32)
    if np.intersect1d(train_gids, val_gids).size != 0:
        raise RuntimeError("Train/val game_id overlap detected")

    b_is_val = np.isin(b_gid, val_gids)
    d_is_val = np.isin(d_gid, val_gids)

    return {
        "train_gids": train_gids,
        "val_gids": val_gids,
        "train_b_idx": np.flatnonzero(~b_is_val).astype(np.int32),
        "val_b_idx": np.flatnonzero(b_is_val).astype(np.int32),
        "train_mc_idx": np.flatnonzero((~b_is_val) & (data["b_mc_valid"] == 1)).astype(np.int32),
        "train_d_idx": np.flatnonzero(~d_is_val).astype(np.int32),
        "val_d_idx": np.flatnonzero(d_is_val).astype(np.int32),
    }


def build_padded_decisions(
    data: dict[str, np.ndarray],
    d_indices: np.ndarray,
    k_pad: int,
) -> dict[str, np.ndarray]:
    """Packs decisions into fixed-width (N_dec, k_pad) index tables with real-board padding."""
    offs = data["d_offsets"]
    n_dec = int(d_indices.size)
    cand_b_idx = np.empty((n_dec, k_pad), dtype=np.int32)
    valid_mask = np.zeros((n_dec, k_pad), dtype=np.float32)
    q2_mat = np.zeros((n_dec, k_pad), dtype=np.float32)
    imm_mat = np.zeros((n_dec, k_pad), dtype=np.float32)
    term_mat = np.zeros((n_dec, k_pad), dtype=np.float32)
    dead_tie_mat = np.zeros((n_dec, k_pad), dtype=np.float32)
    best_j = np.zeros(n_dec, dtype=np.int64)
    has_pair = np.zeros(n_dec, dtype=np.float32)

    d_q2 = data["d_q2"]
    d_imm = data["d_imm_teq"]
    d_term = data["d_term"]
    d_hit = data["d_hit_cap"]

    for i, di in enumerate(d_indices):
        st = int(offs[di])
        en = int(offs[di + 1])
        cnt = en - st
        if cnt <= 0:
            raise RuntimeError(f"Decision {di} has zero candidates")
        if cnt > k_pad:
            raise ValueError(
                f"Decision {di} has {cnt} candidates > --k-pad={k_pad}; increase --k-pad"
            )
        q_slice = d_q2[st:en]
        bj = int(np.argmax(q_slice))
        best_j[i] = bj
        has_pair[i] = 1.0 if cnt >= 2 else 0.0
        for j in range(cnt):
            cand_b_idx[i, j] = st + j
            valid_mask[i, j] = 1.0
            q2_mat[i, j] = q_slice[j]
            imm_mat[i, j] = d_imm[st + j]
            term_mat[i, j] = float(d_term[st + j])
            dead_tie_mat[i, j] = float(tp.DEAD_SPAWN_TIEBREAK) if (d_term[st + j] != 0 and d_hit[st + j] == 0) else 0.0
        for j in range(cnt, k_pad):
            cand_b_idx[i, j] = st + bj
            valid_mask[i, j] = 0.0
            q2_mat[i, j] = q_slice[bj]
            imm_mat[i, j] = d_imm[st + bj]
            term_mat[i, j] = float(d_term[st + bj])
            dead_tie_mat[i, j] = float(tp.DEAD_SPAWN_TIEBREAK) if (d_term[st + bj] != 0 and d_hit[st + bj] == 0) else 0.0

    return {
        "cand_b_idx": cand_b_idx,
        "valid_mask": valid_mask,
        "q2": q2_mat,
        "imm": imm_mat,
        "term": term_mat,
        "dead_tie": dead_tie_mat,
        "best_j": best_j,
        "has_pair": has_pair,
        "prev_piece": data["d_prev_piece"][d_indices].astype(np.int64, copy=True),
        "disagreed": data["d_disagreed"][d_indices].astype(np.uint8, copy=True),
    }


@torch.inference_mode()
def evaluate_validation(
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    data: dict[str, np.ndarray],
    val_b_idx: np.ndarray,
    val_d_idx: np.ndarray,
    *,
    max_lines: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
) -> dict[str, float]:
    """Computes held-out 7-head MAE (all/clean/danger), sibling-diff MAE, top-1 agreement, and regret."""
    if val_b_idx.size == 0:
        raise ValueError("Validation split has zero boards")
    was_training = model.training
    model.eval()
    v_max = float(model.head.v_max)

    try:
        rows = data["b_rows"][val_b_idx]
        lines = data["b_lines"][val_b_idx].astype(np.int32, copy=False)
        levels = data["b_level"][val_b_idx].astype(np.int32, copy=False)
        v7_true = data["b_v7"][val_b_idx]
        is_clean = data["b_is_clean"][val_b_idx]

        v7_pred = tp.infer_all7_values(
            model, fe, rows, lines, levels, max_lines, device, max_batch, use_bf16
        )
        v7_pred_clip = np.clip(v7_pred, 0.0, v_max)
        abs_err = np.abs(v7_pred_clip - v7_true)
        v7_mae = float(abs_err.mean())
        clean_mask = is_clean == 1
        danger_mask = is_clean == 0
        clean_mae = float(abs_err[clean_mask].mean()) if np.any(clean_mask) else v7_mae
        danger_mae = float(abs_err[danger_mask].mean()) if np.any(danger_mask) else v7_mae
        mean_bias = float((v7_pred_clip - v7_true).mean())

        g2l = np.full(int(data["b_rows"].shape[0]), -1, dtype=np.int32)
        g2l[val_b_idx] = np.arange(val_b_idx.size, dtype=np.int32)

        offs = data["d_offsets"]
        d_prev = data["d_prev_piece"]
        d_imm = data["d_imm_teq"]
        d_term = data["d_term"]
        d_hit = data["d_hit_cap"]
        d_q2 = data["d_q2"]
        d_dis = data["d_disagreed"]

        agree_all = 0.0
        agree_dis = 0.0
        n_dec = 0
        n_dis = 0
        regrets: list[float] = []
        sib_abs_errs: list[float] = []
        sib_close_errs: list[float] = []

        for di in val_d_idx:
            st = int(offs[di])
            en = int(offs[di + 1])
            cnt = en - st
            if cnt < 2:
                continue
            loc = g2l[st:en]
            if np.any(loc < 0):
                raise RuntimeError(f"Val decision {di} references non-val board")
            probs = tp.NES_TRANSITION_PROB[int(d_prev[di])]
            v_exp = v7_pred_clip[loc] @ probs
            term_s = d_term[st:en]
            hit_s = d_hit[st:en]
            dead_tie = np.where((term_s > 0) & (hit_s == 0), np.float32(tp.DEAD_SPAWN_TIEBREAK), np.float32(0.0))
            q_pred = d_imm[st:en] + np.where(term_s > 0, 0.0, v_exp) + dead_tie
            q_true = d_q2[st:en]

            b_t = int(np.argmax(q_true))
            # Permutation-invariant tie-averaging prevents index-0 bias on sorted candidates
            tied = np.flatnonzero(q_pred >= float(q_pred.max()) - 1e-7)
            ok = float((q_true[tied] >= float(q_true[b_t]) - 1e-7).mean())
            n_dec += 1
            agree_all += ok
            if d_dis[di]:
                n_dis += 1
                agree_dis += ok
            regrets.append(float(q_true[b_t] - float(q_true[tied].mean())))

            dq_pred = q_pred - q_pred[b_t]
            dq_true = q_true - q_true[b_t]
            for j in range(cnt):
                if j == b_t:
                    continue
                err = abs(float(dq_pred[j] - dq_true[j]))
                sib_abs_errs.append(err)
                if abs(float(dq_true[j])) <= 0.15:
                    sib_close_errs.append(err)

        reg_np = np.asarray(regrets, dtype=np.float64) if regrets else np.zeros(1)
        return {
            "val_v7_mae": round(v7_mae, 5),
            "val_clean_mae": round(clean_mae, 5),
            "val_danger_mae": round(danger_mae, 5),
            "val_bias": round(mean_bias, 5),
            "val_sib_mae": round(float(np.mean(sib_abs_errs)) if sib_abs_errs else 0.0, 5),
            "val_close_sib_mae": round(float(np.mean(sib_close_errs)) if sib_close_errs else 0.0, 5),
            "val_all_top1_pct": round(100.0 * agree_all / max(1, n_dec), 2),
            "val_dis_top1_pct": round(100.0 * agree_dis / max(1, n_dis), 2),
            "val_regret_mean": round(float(reg_np.mean()), 5),
            "val_regret_p99": round(float(np.percentile(reg_np, 99)), 5),
            "val_big_blunders_gt05": int((reg_np > 0.5).sum()),
            "val_decisions": int(n_dec),
            "val_disagree_decisions": int(n_dis),
        }
    finally:
        if was_training:
            model.train()


def _cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return lr_min + (lr_max - lr_min) * (float(step + 1) / float(warmup_steps))
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def _save_student_ckpt(
    path: Path,
    model: tp.ConvRowTransformer,
    ema_model: tp.ConvRowTransformer,
    args: argparse.Namespace,
    opt_steps: int,
    epoch: int,
    extra: dict[str, Any],
) -> None:
    payload = {
        "arm_name": args.arm_name,
        "target_well": args.target_well,
        "phase": 2,
        "phase2_opt_steps": opt_steps,
        "model_size": args.model_size,
        "value_mode": args.value_mode,
        "search_mode": "1ply",
        "max_lines": args.max_lines,
        "start_level": args.start_level,
        "fixed_level": bool(args.fixed_level),
        "num_bins": args.num_bins,
        "v_min": float(model.head.v_min),
        "v_max": float(model.head.v_max),
        "opt_steps": opt_steps,
        "distill_epoch": epoch,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
        **extra,
    }
    tp.atomic_torch_save(payload, path)


def validate_init_ckpt(ck: dict[str, Any], args: argparse.Namespace) -> str:
    expected_vmin, expected_vmax = tp.compute_hlgauss_bounds(
        args.max_lines, args.num_bins,
        start_level=args.start_level, fixed_level=bool(args.fixed_level), value_mode=args.value_mode,
    )
    for k in ("model_size", "max_lines", "num_bins", "start_level", "fixed_level"):
        if k not in ck or ck[k] is None:
            raise ValueError(f"Init checkpoint missing required metadata key {k!r}")
    got_vm = ck.get("value_mode", "prev_piece")
    if got_vm != args.value_mode:
        raise ValueError(f"Init checkpoint value_mode={got_vm!r} != expected {args.value_mode!r}")
    checks = [
        ("model_size", args.model_size),
        ("max_lines", args.max_lines),
        ("start_level", args.start_level),
        ("fixed_level", bool(args.fixed_level)),
        ("num_bins", args.num_bins),
    ]
    for k, exp in checks:
        if ck[k] != exp:
            raise ValueError(f"Init checkpoint {k}={ck[k]!r} != expected {exp!r}")
    tw = ck.get("target_well")
    if tw is not None and int(tw) >= 0 and args.target_well >= 0 and int(tw) != args.target_well:
        raise ValueError(f"Init checkpoint target_well={tw!r} != --target-well={args.target_well!r}")
    for k, exp in (("v_min", expected_vmin), ("v_max", expected_vmax)):
        got = ck.get(k)
        if got is not None and abs(float(got) - float(exp)) > 1e-3:
            raise ValueError(f"Init checkpoint {k}={got} != expected {exp}")
    skey = "ema_state_dict" if "ema_state_dict" in ck else "state_dict"
    if skey not in ck:
        raise KeyError("Init checkpoint missing state_dict / ema_state_dict")
    return skey


def validate_harvest_meta(meta: dict[str, Any], args: argparse.Namespace) -> None:
    for k, exp in (
        ("max_lines", args.max_lines),
        ("start_level", args.start_level),
        ("fixed_level", bool(args.fixed_level)),
        ("value_mode", args.value_mode),
    ):
        got = meta.get(k)
        if got is not None and got != exp:
            raise ValueError(f"Harvest metadata {k}={got!r} != CLI {exp!r}")
    t_tw = meta.get("teacher_target_well")
    if t_tw is not None and int(t_tw) >= 0 and args.target_well >= 0 and int(t_tw) != args.target_well:
        raise ValueError(f"Harvest teacher_target_well={t_tw} != --target-well={args.target_well}")
    h_k1 = meta.get("k1")
    if args.diff_weight > 0.0 and h_k1 is not None and int(h_k1) > args.k_pad:
        raise ValueError(f"Harvest k1={h_k1} > --k-pad={args.k_pad}; increase --k-pad")
    h_seed = meta.get("seed")
    if h_seed is not None and args.eval_games > 0:
        n_clean = int(meta.get("clean_games_requested", meta.get("clean_games", 0)))
        n_danger = int(meta.get("danger_games_requested", meta.get("danger_games", 0)))
        b_sz = max(1, int(meta.get("batch_games", 150)))
        used_seeds = set()
        for bi in range((n_clean + b_sz - 1) // b_sz):
            used_seeds.add(int(h_seed) + bi * 10007)
        for bi in range((n_danger + b_sz - 1) // b_sz):
            used_seeds.add(int(h_seed) + 500003 + bi * 10007)
        if args.eval_seed in used_seeds:
            raise ValueError(f"--eval-seed={args.eval_seed} collides with harvest seeds")


def validate_distill_args(args: argparse.Namespace) -> None:
    tp.validate_safe_name(args.run_name, "--run-name")
    tp.validate_safe_name(args.arm_name, "--arm-name")
    for fname in (
        "val_frac", "mc_weight", "diff_weight", "diff_delta",
        "lr", "lr_min", "weight_decay", "grad_clip", "ema_decay",
    ):
        val = getattr(args, fname)
        if not math.isfinite(val):
            raise ValueError(f"--{fname.replace('_', '-')} must be finite, got {val}")
    if not (0.0 < args.val_frac < 0.5):
        raise ValueError(f"--val-frac must be in (0, 0.5), got {args.val_frac}")
    if not (0.0 <= args.mc_weight <= 1.0):
        raise ValueError(f"--mc-weight must be in [0, 1], got {args.mc_weight}")
    if args.diff_weight < 0.0 or args.diff_delta <= 0.0:
        raise ValueError("Require --diff-weight >= 0 and --diff-delta > 0")
    if args.lr <= 0.0 or args.lr_min <= 0.0 or args.lr_min > args.lr:
        raise ValueError("Require 0 < lr_min <= lr")
    if args.weight_decay < 0.0 or args.grad_clip <= 0.0:
        raise ValueError("Require --weight-decay >= 0 and --grad-clip > 0")
    if not (0.0 <= args.ema_decay <= 1.0):
        raise ValueError("--ema-decay must be in [0, 1]")
    if args.value_mode != "next_piece":
        raise ValueError(f"distill_2ply requires --value-mode next_piece, got {args.value_mode!r}")
    if args.start_level not in (18, 19, 29):
        raise ValueError(f"--start-level must be 18, 19, or 29, got {args.start_level}")
    if not (-1 <= args.target_well < tp.BOARD_WIDTH):
        raise ValueError(f"--target-well must be in [-1, 9], got {args.target_well}")
    if args.max_lines <= 0 or args.eval_max_pieces <= 0 or args.num_bins < 16:
        raise ValueError("Invalid max_lines / eval_max_pieces / num_bins")
    if args.batch_size < 4 or args.k_pad < 2 or args.max_infer_batch <= 0:
        raise ValueError("Require --batch-size >= 4, --k-pad >= 2, --max-infer-batch > 0")
    if args.max_steps < 0 or (args.max_steps == 0 and args.epochs < 1) or args.warmup_steps < 0:
        raise ValueError("Invalid epochs / max_steps / warmup_steps")
    if args.eval_games < 0:
        raise ValueError("--eval-games must be >= 0")
    for sname in ("seed", "eval_seed"):
        sv = getattr(args, sname)
        if not (0 <= sv < (1 << 63)):
            raise ValueError(f"--{sname.replace('_', '-')} must be in [0, 2^63), got {sv}")


def train_distill(
    data: dict[str, np.ndarray],
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
    *,
    init_ck: dict[str, Any] | None = None,
    init_skey: str = "",
    stop_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Runs value-first 2-ply self-distillation and returns full summary."""
    t_start = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    splits = split_harvest_by_game(data, val_frac=args.val_frac)
    train_b_idx = splits["train_b_idx"]
    val_b_idx = splits["val_b_idx"]
    train_mc_idx = splits["train_mc_idx"]
    train_d_idx = splits["train_d_idx"]
    val_d_idx = splits["val_d_idx"]

    if val_b_idx.size == 0:
        raise ValueError("Validation split has zero boards (need >= 2 games in harvest)")

    use_diff = args.diff_weight > 0.0
    use_mc = args.mc_weight > 0.0
    k_pad = args.k_pad

    if use_mc and train_mc_idx.size < 1:
        raise ValueError(f"--mc-weight={args.mc_weight} requires >= 1 clean MC board, found {train_mc_idx.size}")

    if use_diff:
        dec_pack = build_padded_decisions(data, train_d_idx, k_pad=k_pad)
        n_train_dec = int(train_d_idx.size)
        d_per_batch = args.batch_size // k_pad
        if d_per_batch < 4:
            raise ValueError(f"batch_size={args.batch_size} too small for k_pad={k_pad} (need >= {4 * k_pad})")
        if n_train_dec < d_per_batch:
            raise ValueError(f"Not enough training decisions ({n_train_dec}) for d_per_batch={d_per_batch}")
        pad_boards = args.batch_size - d_per_batch * k_pad
        b_mc_sz = 0
        b_gen_sz = args.batch_size
        steps_per_epoch = n_train_dec // d_per_batch
    else:
        dec_pack = None
        n_train_dec = 0
        d_per_batch = 0
        pad_boards = 0
        b_mc_sz = max(1, args.batch_size // 4) if use_mc else 0
        b_gen_sz = args.batch_size - b_mc_sz
        if train_b_idx.size < b_gen_sz:
            raise ValueError(f"Not enough training boards ({train_b_idx.size}) for b_gen_sz={b_gen_sz}")
        steps_per_epoch = int(train_b_idx.size) // b_gen_sz

    if args.max_steps > 0:
        total_steps = args.max_steps
        num_epochs = max(1, math.ceil(total_steps / steps_per_epoch))
    else:
        num_epochs = args.epochs
        total_steps = num_epochs * steps_per_epoch

    fe = tp.BoardFeatureExtractor().to(device)
    model = tp.build_tabula_rasa_model(
        args.model_size,
        args.max_lines,
        args.num_bins,
        start_level=args.start_level,
        fixed_level=bool(args.fixed_level),
        value_mode=args.value_mode,
    ).to(device)

    init_loaded = False
    if init_ck is not None:
        model.load_state_dict(init_ck[init_skey])
        init_loaded = True
        print(f"[distill] Warm-started {args.model_size} ({init_skey}, params={tp.count_params(model):,})", flush=True)
    else:
        print(f"[distill] Cold-started {args.model_size} (params={tp.count_params(model):,})", flush=True)

    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    b_rows = data["b_rows"]
    b_lines = data["b_lines"].astype(np.int32, copy=False)
    b_level = data["b_level"].astype(np.int32, copy=False)
    b_v7 = data["b_v7"]
    b_mc_valid = data["b_mc_valid"]
    b_mc_piece = data["b_mc_piece"]
    b_mc_target = data["b_mc_target"]

    nes_prob_t = tp.get_nes_transition_tensor(device)
    v_max_f = float(model.head.v_max)
    num_bins = int(model.head.num_bins)
    use_amp = bool(args.bf16) and device.type == "mps"

    val0 = evaluate_validation(
        ema_model, fe, data, val_b_idx, val_d_idx,
        max_lines=args.max_lines, device=device, max_batch=args.max_infer_batch, use_bf16=bool(args.bf16),
    )
    ood0 = bw.evaluate_ood_probes(
        ema_model, fe, max_lines=args.max_lines, start_level=args.start_level,
        device=device, max_batch=args.max_infer_batch, use_bf16=bool(args.bf16),
        value_mode=args.value_mode, target_well=args.target_well,
    )
    print(
        f"[distill ep=0/{num_epochs}] v7_mae={val0['val_v7_mae']:.4f} (clean={val0['val_clean_mae']:.4f}, dgr={val0['val_danger_mae']:.4f}) "
        f"sib_mae={val0['val_sib_mae']:.4f} close_sib={val0['val_close_sib_mae']:.4f} "
        f"top1={val0['val_all_top1_pct']:.2f}% dis={val0['val_dis_top1_pct']:.2f}% reg={val0['val_regret_mean']:.5f} "
        f"| OOD(H12={ood0['clean_H12']:.2f}, H16={ood0['clean_H16']:.2f}, sp18={ood0['spire_H18']:.2f}, pass={ood0['ood_pass']})",
        flush=True,
    )

    history: list[dict[str, Any]] = [{"epoch": 0, "opt_steps": 0, "val": val0, "ood": ood0, "ood_gate_ok": bool(ood0["ood_pass"])}]
    best_metric = float("inf")
    best_epoch = 0
    best_saved = False
    last_epoch = 0
    global_step = 0
    eval_summary: dict[str, Any] = {}

    def _write_summary() -> dict[str, Any]:
        summary = {
            "run_name": args.run_name,
            "args": vars(args),
            "params": tp.count_params(model),
            "train_boards": int(train_b_idx.size),
            "val_boards": int(val_b_idx.size),
            "train_mc_boards": int(train_mc_idx.size),
            "train_decisions": int(train_d_idx.size),
            "val_decisions": int(val_d_idx.size),
            "steps_per_epoch": int(steps_per_epoch),
            "completed_epochs": int(last_epoch),
            "completed_steps": int(global_step),
            "best_epoch": best_epoch if best_saved else None,
            "best_metric": best_metric if best_saved else None,
            "wall_sec": round(time.time() - t_start, 2),
            "history": history,
            "eval_1ply": eval_summary,
        }
        tp.atomic_json_save(summary, out_dir / "distill_summary.json")
        return summary

    def _forward_logits(inp: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        if use_amp:
            with torch.autocast("mps", dtype=torch.bfloat16):
                feat = model._encode_features(inp)
            return model.head.forward_logits(feat.float())
        return model.head.forward_logits(model._encode_features(inp))

    for ep in range(1, num_epochs + 1):
        if stop_check is not None and stop_check():
            break
        ep_t0 = time.time()
        model.train()
        loss_v7_acc = torch.zeros((), device=device)
        loss_mc_acc = torch.zeros((), device=device)
        loss_diff_acc = torch.zeros((), device=device)
        gn_tensors: list[torch.Tensor] = []
        ep_steps = 0

        if use_diff:
            assert dec_pack is not None
            perm = rng.permutation(n_train_dec)
            n_batches = n_train_dec // d_per_batch
            for bi in range(n_batches):
                if global_step >= total_steps or (stop_check is not None and stop_check()):
                    break
                lr_now = _cosine_lr(global_step, total_steps, args.lr, args.lr_min, args.warmup_steps)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                d_sel = perm[bi * d_per_batch : (bi + 1) * d_per_batch]
                cand_idx = dec_pack["cand_b_idx"][d_sel].reshape(-1)
                flat_idx = np.concatenate([cand_idx, cand_idx[:pad_boards]], axis=0) if pad_boards > 0 else cand_idx

                inp = tp.build_raw_inputs(
                    fe, b_rows[flat_idx], b_lines[flat_idx], b_level[flat_idx], args.max_lines, device
                )
                v7_t = torch.from_numpy(b_v7[flat_idx]).to(device=device, dtype=torch.float32)

                valid_m = torch.from_numpy(dec_pack["valid_mask"][d_sel]).to(device=device)
                q2_t = torch.from_numpy(dec_pack["q2"][d_sel]).to(device=device)
                imm_t = torch.from_numpy(dec_pack["imm"][d_sel]).to(device=device)
                term_t = torch.from_numpy(dec_pack["term"][d_sel]).to(device=device)
                dead_tie_t = torch.from_numpy(dec_pack["dead_tie"][d_sel]).to(device=device)
                best_j_t = torch.from_numpy(dec_pack["best_j"][d_sel]).to(device=device, dtype=torch.long)
                has_pair_t = torch.from_numpy(dec_pack["has_pair"][d_sel]).to(device=device)
                prev_p_t = torch.from_numpy(dec_pack["prev_piece"][d_sel]).to(device=device, dtype=torch.long)

                opt.zero_grad(set_to_none=True)
                logits = _forward_logits(inp)

                n_dk = d_per_batch * k_pad
                logits_dk = logits[:n_dk]
                v7_dk = v7_t[:n_dk]
                log_p = F.log_softmax(logits_dk, dim=-1)
                t_probs = model.head.target_probs(v7_dk.reshape(-1)).view(n_dk, tp.NUM_PIECES, num_bins)
                ce_per_b = -(t_probs * log_p).sum(dim=-1).mean(dim=-1)
                valid_flat = valid_m.reshape(-1)
                loss_v7 = (ce_per_b * valid_flat).sum() / valid_flat.sum().clamp(min=1.0)

                # Reuse log_p.exp() for continuous expected values (avoids redundant softmax)
                exp_v7 = (log_p.exp() * model.head.centers).sum(dim=-1).clamp(0.0, v_max_f)
                exp_v7 = exp_v7.view(d_per_batch, k_pad, tp.NUM_PIECES)
                nes_p = nes_prob_t.index_select(0, prev_p_t).unsqueeze(1)
                v_exp = (exp_v7 * nes_p).sum(dim=-1)
                q_pred = imm_t + (1.0 - term_t) * v_exp + dead_tie_t

                q_pred_best = q_pred.gather(1, best_j_t.unsqueeze(1))
                q_true_best = q2_t.gather(1, best_j_t.unsqueeze(1))
                dq_pred = q_pred - q_pred_best
                dq_true = q2_t - q_true_best

                not_best = torch.ones_like(valid_m)
                not_best.scatter_(1, best_j_t.unsqueeze(1), 0.0)
                pair_mask = valid_m * not_best * has_pair_t.unsqueeze(1)
                huber_raw = F.huber_loss(dq_pred, dq_true, reduction="none", delta=args.diff_delta) / args.diff_delta
                loss_diff = (huber_raw * pair_mask).sum() / pair_mask.sum().clamp(min=1.0)

                if use_mc:
                    mc_v = torch.from_numpy(b_mc_valid[cand_idx]).to(device=device, dtype=torch.float32) * valid_flat
                    mc_cnt = mc_v.sum()
                    mc_p = torch.from_numpy(b_mc_piece[cand_idx]).to(device=device, dtype=torch.long)
                    mc_t = torch.from_numpy(b_mc_target[cand_idx]).to(device=device, dtype=torch.float32)
                    log_mc = log_p.gather(
                        1, mc_p.view(-1, 1, 1).expand(-1, 1, num_bins)
                    ).squeeze(1)
                    tp_mc = model.head.target_probs(mc_t)
                    ce_mc = -(tp_mc * log_mc).sum(dim=-1)
                    loss_mc = (ce_mc * mc_v).sum() / mc_cnt.clamp(min=1.0)
                    has_mc = (mc_cnt > 0.0).to(torch.float32)
                    w_mc_eff = has_mc * args.mc_weight
                    loss = (1.0 - w_mc_eff) * loss_v7 + w_mc_eff * loss_mc + args.diff_weight * loss_diff
                    loss_mc_acc = loss_mc_acc + loss_mc.detach()
                else:
                    loss = loss_v7 + args.diff_weight * loss_diff

                loss.backward()
                gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()

                global_step += 1
                ep_steps += 1
                tp.update_ema(ema_model, model, args.ema_decay, global_step, cold_start_ramp=(not init_loaded))
                loss_v7_acc = loss_v7_acc + loss_v7.detach()
                loss_diff_acc = loss_diff_acc + loss_diff.detach()
                gn_tensors.append(gn_t.detach())

                if (ep_steps % 100 == 0) and (not torch.isfinite(loss_v7_acc + loss_mc_acc + loss_diff_acc).item()):
                    raise RuntimeError(f"Non-finite training loss detected at step {global_step}")
        else:
            perm = rng.permutation(train_b_idx.size)
            n_batches = int(train_b_idx.size) // b_gen_sz

            for bi in range(n_batches):
                if global_step >= total_steps or (stop_check is not None and stop_check()):
                    break
                lr_now = _cosine_lr(global_step, total_steps, args.lr, args.lr_min, args.warmup_steps)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                gen_idx = train_b_idx[perm[bi * b_gen_sz : (bi + 1) * b_gen_sz]]
                if use_mc:
                    mc_idx = train_mc_idx[rng.integers(0, train_mc_idx.size, size=b_mc_sz)]
                    flat_idx = np.concatenate([gen_idx, mc_idx], axis=0)
                else:
                    flat_idx = gen_idx

                inp = tp.build_raw_inputs(
                    fe, b_rows[flat_idx], b_lines[flat_idx], b_level[flat_idx], args.max_lines, device
                )
                v7_t = torch.from_numpy(b_v7[flat_idx]).to(device=device, dtype=torch.float32)

                opt.zero_grad(set_to_none=True)
                logits = _forward_logits(inp)
                log_p = F.log_softmax(logits, dim=-1)

                # Compute loss_v7 strictly on uniform general boards [:b_gen_sz] so MC sub-batch
                # does not oversample clean chosen boards or downweight danger boards.
                t_probs = model.head.target_probs(v7_t[:b_gen_sz].reshape(-1)).view(b_gen_sz, tp.NUM_PIECES, num_bins)
                loss_v7 = -(t_probs * log_p[:b_gen_sz]).sum(dim=-1).mean()

                if use_mc:
                    mc_p = torch.from_numpy(b_mc_piece[mc_idx]).to(device=device, dtype=torch.long)
                    mc_t = torch.from_numpy(b_mc_target[mc_idx]).to(device=device, dtype=torch.float32)
                    log_mc = log_p[b_gen_sz:].gather(
                        1, mc_p.view(-1, 1, 1).expand(-1, 1, num_bins)
                    ).squeeze(1)
                    tp_mc = model.head.target_probs(mc_t)
                    loss_mc = -(tp_mc * log_mc).sum(dim=-1).mean()
                    loss = (1.0 - args.mc_weight) * loss_v7 + args.mc_weight * loss_mc
                    loss_mc_acc = loss_mc_acc + loss_mc.detach()
                else:
                    loss = loss_v7

                loss.backward()
                gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()

                global_step += 1
                ep_steps += 1
                tp.update_ema(ema_model, model, args.ema_decay, global_step, cold_start_ramp=(not init_loaded))
                loss_v7_acc = loss_v7_acc + loss_v7.detach()
                gn_tensors.append(gn_t.detach())

                if (ep_steps % 100 == 0) and (not torch.isfinite(loss_v7_acc + loss_mc_acc + loss_diff_acc).item()):
                    raise RuntimeError(f"Non-finite training loss detected at step {global_step}")

        if ep_steps == 0:
            break
        if device.type == "mps":
            torch.mps.synchronize()
        ep_sec = time.time() - ep_t0
        ms_opt = 1000.0 * ep_sec / max(1, ep_steps)

        loss_v7_val = float(loss_v7_acc.item()) / max(1, ep_steps)
        loss_mc_val = float(loss_mc_acc.item()) / max(1, ep_steps)
        loss_diff_val = float(loss_diff_acc.item()) / max(1, ep_steps)
        if not (math.isfinite(loss_v7_val) and math.isfinite(loss_mc_val) and math.isfinite(loss_diff_val)):
            raise RuntimeError(f"Non-finite epoch loss at ep={ep}: v7={loss_v7_val} mc={loss_mc_val} diff={loss_diff_val}")
        gn_arr = torch.stack(gn_tensors).cpu().numpy().astype(np.float64) if gn_tensors else np.zeros(1)
        last_epoch = ep

        val_m = evaluate_validation(
            ema_model, fe, data, val_b_idx, val_d_idx,
            max_lines=args.max_lines, device=device, max_batch=args.max_infer_batch, use_bf16=bool(args.bf16),
        )
        ood_m = bw.evaluate_ood_probes(
            ema_model, fe, max_lines=args.max_lines, start_level=args.start_level,
            device=device, max_batch=args.max_infer_batch, use_bf16=bool(args.bf16),
            value_mode=args.value_mode, target_well=args.target_well,
        )
        # Canonical Level-19 calibrated OOD gate (works identically for both c0 and c9)
        ood_ok = bool(ood_m["ood_pass"])

        sel_metric = val_m["val_regret_mean"] if use_diff else val_m["val_v7_mae"]
        is_best = False
        if ood_ok and sel_metric < best_metric:
            best_metric = sel_metric
            best_epoch = ep
            best_saved = True
            is_best = True
            _save_student_ckpt(
                out_dir / "best_ema.pt", model, ema_model, args, global_step, ep,
                {"val": val_m, "ood": ood_m},
            )

        _save_student_ckpt(
            out_dir / "latest.pt", model, ema_model, args, global_step, ep,
            {"val": val_m, "ood": ood_m},
        )

        rec = {
            "epoch": ep,
            "opt_steps": global_step,
            "ep_sec": round(ep_sec, 1),
            "ms_per_opt": round(ms_opt, 2),
            "loss_v7": round(loss_v7_val, 4),
            "loss_mc": round(loss_mc_val, 4),
            "loss_diff": round(loss_diff_val, 4),
            "grad_norm_p95": round(float(np.percentile(gn_arr, 95)), 3),
            "grad_norm_max": round(float(gn_arr.max()), 3),
            "val": val_m,
            "ood": ood_m,
            "ood_gate_ok": ood_ok,
            "is_best": is_best,
        }
        history.append(rec)
        _write_summary()
        print(
            f"[distill ep={ep}/{num_epochs} step={global_step:,} {ep_sec:.1f}s ({ms_opt:.1f}ms/opt)] "
            f"v7={rec['loss_v7']:.3f} mc={rec['loss_mc']:.3f} diff={rec['loss_diff']:.3f} "
            f"gn95={rec['grad_norm_p95']:.2f}(max={rec['grad_norm_max']:.2f}) | "
            f"val_v7={val_m['val_v7_mae']:.4f} sib={val_m['val_sib_mae']:.4f} close_sib={val_m['val_close_sib_mae']:.4f} "
            f"top1={val_m['val_all_top1_pct']:.2f}% dis={val_m['val_dis_top1_pct']:.2f}% reg={val_m['val_regret_mean']:.5f} | "
            f"OOD(H12={ood_m['clean_H12']:.2f}, H16={ood_m['clean_H16']:.2f}, sp18={ood_m['spire_H18']:.2f}, pass={ood_ok})"
            + (" *BEST*" if is_best else ""),
            flush=True,
        )
        if global_step >= total_steps:
            break

    if args.eval_games > 0 and (stop_check is None or not stop_check()):
        lib = tp.load_env_lib()
        score_unit = tp.score_unit_for_level(args.start_level)
        if args.eval_best_only:
            if (out_dir / "best_ema.pt").is_file():
                eval_targets = [("best_ema", out_dir / "best_ema.pt")]
            else:
                eval_targets = [("latest", out_dir / "latest.pt")]
        else:
            eval_targets = [("latest", out_dir / "latest.pt"), ("best_ema", out_dir / "best_ema.pt")]

        for tag, ck_file in eval_targets:
            if stop_check is not None and stop_check():
                break
            if not ck_file.is_file():
                continue
            if tag == "best_ema" and "latest" in eval_summary and best_epoch == last_epoch:
                eval_summary["best_ema"] = copy.deepcopy(eval_summary["latest"])
                _write_summary()
                continue
            ck_ev = torch.load(ck_file, map_location="cpu", weights_only=False)
            ema_model.load_state_dict(ck_ev["ema_state_dict"])
            ema_model.eval()
            ev = tp.run_greedy_eval(
                lib, ema_model, fe,
                args.eval_games, args.max_lines, args.eval_max_pieces, args.eval_seed,
                device, args.max_infer_batch, bool(args.bf16),
                start_level=args.start_level, fixed_level=bool(args.fixed_level),
                score_unit=score_unit, value_mode=args.value_mode, search_mode="1ply",
                stop_check=stop_check,
            )
            if ev is None:
                break
            eval_summary[tag] = ev
            _write_summary()
            print(
                f"[distill eval {tag} ({args.eval_games}g seed={args.eval_seed})] "
                f"mean={ev['mean_score']:,.0f} ± {ev['se_score']:,.0f} med={ev['median_score']:,.0f} "
                f"max={ev['max_score']:,.0f} surv={ev['surv_pct']:.1f}% trt={ev['trt_pct']:.1f}% "
                f"in {ev['eval_sec']:.1f}s ({ev['eval_boards_per_sec']:,.0f} b/s)",
                flush=True,
            )

    return _write_summary()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Value-first 7-head 2-ply self-distillation trainer.")
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--harvest-path", type=str, required=True)
    p.add_argument("--out-dir", type=str, default="experimental/tabula_rasa_pilot/runs")
    p.add_argument("--model-size", type=str, default="rc_m", choices=tp.VALID_MODEL_SIZES)
    p.add_argument("--init-ckpt", type=str, default="", help="Optional warm-start checkpoint path")
    p.add_argument("--arm-name", type=str, default="c0")
    p.add_argument("--target-well", type=int, default=0)
    p.add_argument("--value-mode", type=str, default="next_piece", choices=("next_piece",))
    p.add_argument("--start-level", type=int, default=19)
    lvl_grp = p.add_mutually_exclusive_group()
    lvl_grp.add_argument("--fixed-level", dest="fixed_level", action="store_true", default=True)
    lvl_grp.add_argument("--no-fixed-level", dest="fixed_level", action="store_false")
    p.add_argument("--max-lines", type=int, default=100)
    p.add_argument("--eval-max-pieces", type=int, default=800)
    p.add_argument("--num-bins", type=int, default=160)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=0, help="If > 0, caps total optimizer steps")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--k-pad", type=int, default=5)
    p.add_argument("--mc-weight", type=float, default=0.0)
    p.add_argument("--diff-weight", type=float, default=0.0)
    p.add_argument("--diff-delta", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--lr-min", type=float, default=1.0e-5)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--max-infer-batch", type=int, default=6144)
    p.add_argument("--eval-games", type=int, default=500)
    p.add_argument("--eval-seed", type=int, default=91000000)
    p.add_argument("--eval-best-only", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def _check_no_overwrite_collision(out_dir: Path, input_paths: list[Path], overwrite: bool) -> None:
    if not overwrite:
        return
    resolved_out = out_dir.resolve()
    for p in input_paths:
        rp = p.resolve()
        if rp == resolved_out or resolved_out in rp.parents:
            raise ValueError(
                f"Refusing --overwrite on {resolved_out} because input path {rp} lies inside it"
            )


def main() -> None:
    args = build_arg_parser().parse_args()
    validate_distill_args(args)

    out_dir_raw = Path(args.out_dir).expanduser()
    out_dir = (out_dir_raw / args.run_name).resolve() if out_dir_raw.is_absolute() else (tp.REPO_ROOT / out_dir_raw / args.run_name).resolve()
    harvest_p = Path(args.harvest_path).expanduser().resolve()
    if not harvest_p.is_file():
        raise FileNotFoundError(f"Harvest file not found: {harvest_p}")

    input_paths = [harvest_p]
    init_ck: dict[str, Any] | None = None
    init_skey = ""
    if args.init_ckpt:
        init_p = Path(args.init_ckpt).expanduser().resolve()
        if not init_p.is_file():
            raise FileNotFoundError(f"Init checkpoint not found: {init_p}")
        input_paths.append(init_p)
        init_ck = torch.load(init_p, map_location="cpu", weights_only=False)
        init_skey = validate_init_ckpt(init_ck, args)

    meta_p = harvest_p.with_suffix(".meta.json")
    if meta_p.is_file():
        validate_harvest_meta(json.loads(meta_p.read_text(encoding="utf-8")), args)

    # Validate overwrite collisions & inputs BEFORE touching out_dir!
    _check_no_overwrite_collision(out_dir, input_paths, bool(args.overwrite))
    tp.check_or_clean_run_dir(out_dir, overwrite=bool(args.overwrite))
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(harvest_p) as npz:
        data = {k: npz[k] for k in npz.files}

    stop_signum = 0

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_signum
        stop_signum = signum
        signal.signal(signum, signal.SIG_DFL)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(
        f"[distill] run={args.run_name} model={args.model_size} bs={args.batch_size} "
        f"ep={args.epochs} mc_w={args.mc_weight} diff_w={args.diff_weight}(d={args.diff_delta}) "
        f"lr={args.lr:.1e}->{args.lr_min:.1e} device={device}",
        flush=True,
    )
    summary = train_distill(
        data, args, out_dir, device,
        init_ck=init_ck, init_skey=init_skey, stop_check=lambda: stop_signum != 0,
    )
    if stop_signum != 0:
        print(f"[distill] Interrupted (signal {stop_signum}) — saved latest.pt & summary -> {out_dir}", flush=True)
        raise SystemExit(128 + stop_signum)
    print(f"[distill] Done in {summary['wall_sec']/60:.2f}m -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
