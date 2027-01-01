#!/usr/bin/env python3
"""Value-First 2-Ply Self-Distillation Trainer (V1, V2_diff, rc_l).

Trains a `ConvRowTransformer` (`rc_m`, `rc_l`, `rc_xs3`, `rc_xs2`, `rc_pico`, `m`, `s`) on a cached 7-head exact 2-ply
Bellman harvest produced by `harvest_2ply_7head.py`:
  - V1 (`--diff-weight 0`): Pure exact 7-head 2-ply Bellman HL-Gauss loss.
  - V2_diff (`--diff-weight > 0`): Packs D sibling decisions (D*k_pad <= batch_size) into a
    single static-shape forward pass to combine 7-head absolute HL-Gauss supervision with
    Direct Sibling-Difference Huber Loss (delta=0.05 Teq) on continuous expected values —
    cancelling the ~15 Teq parent baseline without softmax 1/T gradient explosions.

Splits train/val strictly by contiguous `game_id` (90/10 per clean and danger strata) so
zero boards or decisions leak across splits, evaluates OOD probes + val 7-head MAE + val
sibling-difference MAE + val 2-ply top-1/regret every epoch, persists `latest.pt` +
`distill_summary.json` atomically every epoch, selects `best_ema.pt` strictly among
OOD-passing epochs, and optionally runs a held-out 1-ply shootout on `latest.pt`.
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
import delta_das as dd  # noqa: E402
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
            # Deterministic strided selection spreads validation evenly across merged shards
            val_pos = np.linspace(0, gids.size - 1, num=n_val, dtype=np.intp)
            val_mask = np.zeros(gids.size, dtype=np.bool_)
            val_mask[val_pos] = True
            train_gids_list.append(gids[~val_mask])
            val_gids_list.append(gids[val_mask])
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
        "val_mc_idx": np.flatnonzero(b_is_val & (data["b_mc_valid"] == 1)).astype(np.int32),
        "train_d_idx": np.flatnonzero(~d_is_val).astype(np.int32),
        "val_d_idx": np.flatnonzero(d_is_val).astype(np.int32),
    }


def build_padded_decisions(
    data: dict[str, np.ndarray],
    d_indices: np.ndarray,
    k_pad: int,
    *,
    has_seam: bool = False,
) -> dict[str, np.ndarray]:
    """Packs decisions into fixed-width (N_dec, k_pad) index tables with real-board padding."""
    offs = data["d_offsets"]
    n_dec = int(d_indices.size)
    cand_b_idx = np.empty((n_dec, k_pad), dtype=np.int32)
    valid_mask = np.zeros((n_dec, k_pad), dtype=np.float32)
    v7_valid_mask = np.zeros((n_dec, k_pad), dtype=np.float32)
    q2_mat = np.zeros((n_dec, k_pad), dtype=np.float32)
    imm_mat = np.zeros((n_dec, k_pad), dtype=np.float32)
    term_mat = np.zeros((n_dec, k_pad), dtype=np.float32)
    seam_mat = np.zeros((n_dec, k_pad), dtype=np.float32)
    dead_tie_mat = np.zeros((n_dec, k_pad), dtype=np.float32)
    best_j = np.zeros(n_dec, dtype=np.int64)
    has_pair = np.zeros(n_dec, dtype=np.float32)

    d_q2 = data["d_q2"]
    d_imm = data["d_imm_teq"]
    d_term = data["d_term"]
    d_hit = data["d_hit_cap"]
    if has_seam and "d_seam_payout" not in data:
        raise KeyError("Seam-enabled harvest missing required 'd_seam_payout' array")
    d_seam = data["d_seam_payout"] if "d_seam_payout" in data else None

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
            # With a seam payout, cap-crossing boards (lines >= max_lines) transition to the seam
            # model and are excluded from 7-head student v7=0 supervision (while dead-spawn terminal
            # boards remain supervised at v7=0).
            v7_valid_mask[i, j] = 0.0 if (has_seam and d_hit[st + j] != 0) else 1.0
            q2_mat[i, j] = q_slice[j]
            imm_mat[i, j] = d_imm[st + j]
            term_mat[i, j] = float(d_term[st + j])
            seam_mat[i, j] = float(d_seam[st + j]) if d_seam is not None else 0.0
            dead_tie_mat[i, j] = float(tp.DEAD_SPAWN_TIEBREAK) if (d_term[st + j] != 0 and d_hit[st + j] == 0) else 0.0
        for j in range(cnt, k_pad):
            cand_b_idx[i, j] = st + bj
            valid_mask[i, j] = 0.0
            v7_valid_mask[i, j] = 0.0
            q2_mat[i, j] = q_slice[bj]
            imm_mat[i, j] = d_imm[st + bj]
            term_mat[i, j] = float(d_term[st + bj])
            seam_mat[i, j] = float(d_seam[st + bj]) if d_seam is not None else 0.0
            dead_tie_mat[i, j] = float(tp.DEAD_SPAWN_TIEBREAK) if (d_term[st + bj] != 0 and d_hit[st + bj] == 0) else 0.0

    return {
        "cand_b_idx": cand_b_idx,
        "valid_mask": valid_mask,
        "v7_valid_mask": v7_valid_mask,
        "q2": q2_mat,
        "imm": imm_mat,
        "term": term_mat,
        "seam_payout": seam_mat,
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
    rem_horizon: int | None = None,
    has_seam: bool = False,
    input_speed: str = "10hz",
    stationary: bool = False,
    pass_das: bool | None = None,
    full_das_only: bool = False,
) -> dict[str, float]:
    """Computes held-out 7-head MAE (all/clean/danger), sibling-diff MAE, top-1 agreement, and regret."""
    if val_b_idx.size == 0:
        raise ValueError("Validation split has zero boards")
    if has_seam and "d_seam_payout" not in data:
        raise KeyError("Seam-enabled validation missing required 'd_seam_payout' array")
    use_das_env = tp.is_das_input_speed(input_speed)
    if (use_das_env or full_das_only) and "b_das" not in data:
        raise KeyError("DAS+QT validation missing required 'b_das' array")
    use_das_in = use_das_env if pass_das is None else bool(pass_das)
    if use_das_in and "b_das" not in data:
        raise KeyError("Validation with pass_das=True missing required 'b_das' array")
    was_training = model.training
    model.eval()
    v_max = float(model.head.v_max)

    try:
        rows = data["b_rows"][val_b_idx]
        lines = data["b_lines"][val_b_idx].astype(np.int32, copy=False)
        levels = data["b_level"][val_b_idx].astype(np.int32, copy=False)
        das = data["b_das"][val_b_idx].astype(np.uint8, copy=False) if use_das_in else None
        v7_true = data["b_v7"][val_b_idx]
        is_clean = data["b_is_clean"][val_b_idx]
        hit_val = data["d_hit_cap"][val_b_idx]

        v7_pred = tp.infer_all7_values(
            model, fe, rows, lines, levels, max_lines, device, max_batch, use_bf16,
            rem_horizon=rem_horizon, stationary=bool(stationary), das_u8=das,
        )
        v7_pred_clip = np.clip(v7_pred, 0.0, v_max)
        v7_eval_mask = (hit_val == 0) if has_seam else np.ones(val_b_idx.size, dtype=bool)
        b_das_all: np.ndarray | None = None
        if full_das_only:
            b_das_all = tp.checked_int_array(data["b_das"], np.uint8, "val.b_das")
            if b_das_all.shape != (int(data["b_rows"].shape[0]),):
                raise ValueError(f"val.b_das shape {b_das_all.shape} != ({int(data['b_rows'].shape[0])},)")
            if b_das_all.size > 0 and int(b_das_all.max()) > tp.DAS_MAX_CHARGE:
                raise ValueError(f"val.b_das max value {int(b_das_all.max())} > DAS_MAX_CHARGE ({tp.DAS_MAX_CHARGE})")
            full_b_mask = b_das_all[val_b_idx] >= tp.DAS_FULL_THRESHOLD
            if not np.any(full_b_mask):
                raise ValueError("No validation boards remain with das >= 15 for full_das_only=True")
            v7_eval_mask = v7_eval_mask & full_b_mask
        if not np.any(v7_eval_mask):
            raise ValueError("Validation split has zero eligible boards after masking")
        abs_err = np.abs(v7_pred_clip - v7_true)
        v7_mae = float(abs_err[v7_eval_mask].mean())
        clean_mask = (is_clean == 1) & v7_eval_mask
        danger_mask = (is_clean == 0) & v7_eval_mask
        clean_mae = float(abs_err[clean_mask].mean()) if np.any(clean_mask) else v7_mae
        danger_mae = float(abs_err[danger_mask].mean()) if np.any(danger_mask) else v7_mae
        mean_bias = float((v7_pred_clip[v7_eval_mask] - v7_true[v7_eval_mask]).mean())

        g2l = np.full(int(data["b_rows"].shape[0]), -1, dtype=np.int32)
        g2l[val_b_idx] = np.arange(val_b_idx.size, dtype=np.int32)

        offs = data["d_offsets"]
        d_prev = data["d_prev_piece"]
        d_imm = data["d_imm_teq"]
        d_term = data["d_term"]
        d_hit = data["d_hit_cap"]
        d_seam = data["d_seam_payout"] if "d_seam_payout" in data else None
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
            if b_das_all is not None:
                full_m = b_das_all[st:en] >= tp.DAS_FULL_THRESHOLD
                if int(full_m.sum()) < 2:
                    continue
                loc = loc[full_m]
                imm_s = d_imm[st:en][full_m]
                term_s = d_term[st:en][full_m]
                hit_s = d_hit[st:en][full_m]
                seam_s = d_seam[st:en][full_m] if d_seam is not None else np.float32(0.0)
                q_true = d_q2[st:en][full_m]
                cnt = int(loc.size)
            else:
                imm_s = d_imm[st:en]
                term_s = d_term[st:en]
                hit_s = d_hit[st:en]
                seam_s = d_seam[st:en] if d_seam is not None else np.float32(0.0)
                q_true = d_q2[st:en]
            probs = tp.NES_TRANSITION_PROB[int(d_prev[di])]
            v_exp = v7_pred_clip[loc] @ probs
            dead_tie = np.where((term_s > 0) & (hit_s == 0), np.float32(tp.DEAD_SPAWN_TIEBREAK), np.float32(0.0))
            q_pred = imm_s + np.where(term_s > 0, 0.0, v_exp) + seam_s + dead_tie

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
        if full_das_only and val_d_idx.size > 0 and n_dec == 0:
            raise ValueError(
                "No validation decisions have >= 2 candidates at das >= 15 for full_das_only=True"
            )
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
    *,
    rem_horizon: int,
    seam_ckpt: str = "",
    seam_max_teq: float = 0.0,
    input_speed: str = "10hz",
    stationary: bool = False,
    delta_das_ckpt: str = "",
) -> None:
    das_enc = tp.das_encoding_for_global_dim(int(model.global_dim))
    eff_max_lines = 0 if stationary else int(args.max_lines)
    payload = {
        "arm_name": args.arm_name,
        "target_well": args.target_well,
        "phase": 2,
        "phase2_opt_steps": opt_steps,
        "model_size": args.model_size,
        "value_mode": "next_piece",
        "search_mode": "1ply",
        "input_speed": str(input_speed),
        "use_das_globals": bool(das_enc != "none"),
        "das_encoding": das_enc,
        "global_dim": int(model.global_dim),
        "delta_das_ckpt": str(delta_das_ckpt),
        "stationary": bool(stationary),
        "max_lines": eff_max_lines,
        "rem_horizon": 0 if stationary else int(rem_horizon),
        "start_level": args.start_level,
        "fixed_level": bool(args.fixed_level),
        "base_lines": int(getattr(args, "base_lines", 0)),
        "seam_ckpt": seam_ckpt,
        "seam_max_teq": float(seam_max_teq),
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


def validate_init_ckpt(ck: dict[str, Any], args: argparse.Namespace, *, seam_max_teq: float = 0.0) -> str:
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
        seam_max_teq=seam_max_teq,
        stationary=is_stat,
        hl_v_min=getattr(args, "hl_v_min", None),
        hl_v_max=getattr(args, "hl_v_max", None),
    )
    for k in ("model_size", "max_lines", "num_bins", "start_level", "fixed_level"):
        if k not in ck or ck[k] is None:
            raise ValueError(f"Init checkpoint missing required metadata key {k!r}")
    got_vm = ck.get("value_mode", "prev_piece")
    if got_vm != "next_piece":
        raise ValueError(f"Init checkpoint value_mode={got_vm!r} != expected 'next_piece'")
    got_spd = str(ck.get("input_speed", "10hz"))
    got_use_das = bool(ck.get("use_das_globals", False))
    cli_das_enc = str(getattr(args, "das_encoding", "scalar1")) if use_das else "none"
    exp_use_das_globals = use_das and (cli_das_enc != "none")
    allow_cross_init = bool(getattr(args, "allow_cross_speed_init", False))
    if got_spd != inp_spd:
        if not (allow_cross_init and tp.is_das_input_speed(got_spd) and tp.is_das_input_speed(inp_spd)):
            raise ValueError(f"Init checkpoint input_speed={got_spd!r} != CLI {inp_spd!r}")
    if got_use_das != exp_use_das_globals:
        raise ValueError(
            f"Init checkpoint use_das_globals={got_use_das} != expected {exp_use_das_globals} "
            f"(input_speed={inp_spd!r}, das_encoding={cli_das_enc!r})"
        )
    got_gdim = int(ck.get("global_dim") or tp.BASE_GLOBAL_DIM)
    if exp_use_das_globals:
        if got_gdim not in (tp.DAS_SCALAR_GLOBAL_DIM, tp.DAS_GLOBAL_DIM):
            raise ValueError(
                f"Init checkpoint global_dim={got_gdim} != expected {tp.DAS_SCALAR_GLOBAL_DIM} or {tp.DAS_GLOBAL_DIM}"
            )
    elif got_gdim != tp.BASE_GLOBAL_DIM:
        raise ValueError(f"Init checkpoint global_dim={got_gdim} != expected {tp.BASE_GLOBAL_DIM}")
    got_stat = bool(ck.get("stationary", False))
    if got_stat != is_stat:
        raise ValueError(f"Init checkpoint stationary={got_stat} != CLI {is_stat}")
    checks = [
        ("model_size", args.model_size),
        ("max_lines", eff_max_lines),
        ("start_level", args.start_level),
        ("fixed_level", bool(args.fixed_level)),
        ("num_bins", args.num_bins),
    ]
    for k, exp in checks:
        if ck[k] != exp:
            raise ValueError(f"Init checkpoint {k}={ck[k]!r} != expected {exp!r}")
    raw_ck_bl = ck.get("base_lines", 0)
    if raw_ck_bl is None:
        raise ValueError("Init checkpoint has invalid base_lines=None")
    if int(raw_ck_bl) != base_lines:
        raise ValueError(f"Init checkpoint base_lines={raw_ck_bl!r} != expected {base_lines!r}")
    if not is_stat:
        ck_rem_h = tp.resolve_rem_horizon(int(ck["max_lines"]), ck.get("rem_horizon"))
        if ck_rem_h != eff_rem_horizon:
            raise ValueError(f"Init checkpoint rem_horizon={ck_rem_h} != expected {eff_rem_horizon}")
    cli_seam = str(getattr(args, "seam_ckpt", "")).strip()
    ck_seam = str(ck.get("seam_ckpt") or "").strip()
    if cli_seam and ck_seam and Path(ck_seam).expanduser().resolve() != Path(cli_seam).expanduser().resolve():
        raise ValueError(f"Init checkpoint seam_ckpt={ck_seam!r} != CLI --seam-ckpt={cli_seam!r}")
    tw = ck.get("target_well")
    if tw is not None and int(tw) >= 0 and args.target_well >= 0 and int(tw) != args.target_well:
        raise ValueError(f"Init checkpoint target_well={tw!r} != --target-well={args.target_well!r}")
    for k, exp in (("v_min", expected_vmin), ("v_max", expected_vmax)):
        got = ck.get(k)
        if got is not None and abs(float(got) - float(exp)) > 1e-3:
            raise ValueError(f"Init checkpoint {k}={got} != expected {exp}")
    iwk = str(getattr(args, "init_weights_kind", "auto"))
    if iwk == "ema":
        skey = "ema_state_dict"
    elif iwk == "online":
        skey = "state_dict"
    elif iwk == "auto":
        skey = "ema_state_dict" if "ema_state_dict" in ck else "state_dict"
    else:
        raise ValueError(f"Unsupported --init-weights-kind={iwk!r} (expected auto, ema, or online)")
    if skey not in ck:
        raise KeyError(f"Init checkpoint missing requested weights key {skey!r}")
    tp.validate_hlgauss_edges_match(ck[skey], expected_vmin, expected_vmax, "Init checkpoint")
    return skey


def validate_harvest_meta(
    meta: dict[str, Any],
    args: argparse.Namespace,
    *,
    seam_max_teq: float = 0.0,
    seam_ckpt_path: Path | None = None,
) -> None:
    if "base_lines" in meta and meta["base_lines"] is None:
        raise ValueError("Harvest metadata has invalid base_lines=None")
    is_stat = bool(getattr(args, "stationary", False))
    inp_spd = str(getattr(args, "input_speed", "10hz"))
    use_das = tp.is_das_input_speed(inp_spd)
    eff_max_lines = 0 if is_stat else int(args.max_lines)
    eff_rem_horizon = 0 if is_stat else tp.resolve_rem_horizon(eff_max_lines, int(getattr(args, "rem_horizon", 0)))
    for k, exp, dflt in (
        ("max_lines", eff_max_lines, None),
        ("start_level", args.start_level, None),
        ("fixed_level", bool(args.fixed_level), None),
        ("base_lines", int(getattr(args, "base_lines", 0)), 0),
        ("value_mode", "next_piece", None),
        ("input_speed", inp_spd, "10hz"),
        ("use_das_globals", use_das, False),
        ("stationary", is_stat, False),
    ):
        if k in meta and meta[k] is None:
            raise ValueError(f"Harvest metadata has invalid {k}=None")
        got = meta.get(k, dflt)
        if got is not None and got != exp:
            raise ValueError(f"Harvest metadata {k}={got!r} != CLI {exp!r}")
    if not is_stat:
        meta_rem_h = tp.resolve_rem_horizon(int(meta.get("max_lines", eff_max_lines)), meta.get("rem_horizon"))
        if meta_rem_h != eff_rem_horizon:
            raise ValueError(f"Harvest metadata rem_horizon={meta_rem_h} != CLI {eff_rem_horizon}")
    meta_seam_max = float(meta.get("seam_max_teq", 0.0) or 0.0)
    if abs(meta_seam_max - float(seam_max_teq)) > 1e-3:
        raise ValueError(f"Harvest metadata seam_max_teq={meta_seam_max} != CLI {seam_max_teq}")
    meta_seam_ckpt = str(meta.get("seam_ckpt") or "").strip()
    if meta_seam_ckpt and seam_ckpt_path is not None:
        if Path(meta_seam_ckpt).expanduser().resolve() != seam_ckpt_path.expanduser().resolve():
            raise ValueError(
                f"Harvest metadata seam_ckpt={meta_seam_ckpt!r} != CLI --seam-ckpt={str(seam_ckpt_path)!r}"
            )
    elif bool(meta_seam_ckpt) != (seam_ckpt_path is not None):
        raise ValueError(
            f"Harvest metadata seam_ckpt={meta_seam_ckpt!r} mismatches CLI seam_ckpt={seam_ckpt_path!r}"
        )
    t_tw = meta.get("teacher_target_well")
    if t_tw is not None and int(t_tw) >= 0 and args.target_well >= 0 and int(t_tw) != args.target_well:
        raise ValueError(f"Harvest teacher_target_well={t_tw} != --target-well={args.target_well}")
    h_k1 = meta.get("k1")
    h_max_cands = meta.get("max_cands_per_decision")
    if args.diff_weight > 0.0:
        if h_max_cands is not None:
            if int(h_max_cands) > args.k_pad:
                raise ValueError(
                    f"Harvest max_cands_per_decision={h_max_cands} > --k-pad={args.k_pad}; increase --k-pad"
                )
        elif h_k1 is not None and int(h_k1) > args.k_pad:
            raise ValueError(f"Harvest k1={h_k1} > --k-pad={args.k_pad}; increase --k-pad")
    if args.eval_games > 0:
        seed_shards = meta.get("seed_shards")
        shards_to_check = (
            seed_shards
            if (isinstance(seed_shards, list) and seed_shards)
            else ([meta] if meta.get("seed") is not None else [])
        )
        used_seeds: set[int] = set()
        for sh in shards_to_check:
            h_seed = sh.get("seed")
            if h_seed is None:
                continue
            n_clean = int(sh.get("clean_games_requested", sh.get("clean_games", 0)))
            n_danger = int(sh.get("danger_games_requested", sh.get("danger_games", 0)))
            b_sz = max(1, int(sh.get("batch_games", 150)))
            for bi in range((n_clean + b_sz - 1) // b_sz):
                used_seeds.add(int(h_seed) + bi * 10007)
            for bi in range((n_danger + b_sz - 1) // b_sz):
                used_seeds.add(int(h_seed) + 500003 + bi * 10007)
        if args.eval_seed in used_seeds:
            raise ValueError(f"--eval-seed={args.eval_seed} collides with harvest seeds")


_REQUIRED_ANCHOR_KEYS = ("b_rows", "b_lines", "b_level", "b_v7", "b_v7_mask")


def format_anchor_log(
    anc_name: str,
    weight: float,
    batch: int,
    dead_only: bool,
    anchor_data: dict[str, np.ndarray] | None,
) -> str:
    """Formats consistent anchor summary string for distill_2ply and run_multi_arm startup banners."""
    suffix = ""
    if dead_only and anchor_data is not None:
        n_b = int(anchor_data["b_rows"].shape[0])
        n_h = int((anchor_data["b_v7_mask"] > 0).sum())
        suffix = f",dead_only:{n_b}b/{n_h}h"
    return f"anc={anc_name}(w={weight},b={batch}{suffix})"


def filter_anchor_dead_only(anc_data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Filters an anchor payload strictly to scale-invariant dead (V == 0.0) heads."""
    for req in _REQUIRED_ANCHOR_KEYS:
        if req not in anc_data:
            raise KeyError(f"Anchor npz missing required key {req!r}")
    rows = anc_data["b_rows"]
    v7 = anc_data["b_v7"]
    mask = anc_data["b_v7_mask"]
    if rows.ndim != 2:
        raise ValueError(f"Invalid anchor b_rows shape: {rows.shape}")
    n = int(rows.shape[0])
    if v7.shape != (n, tp.NUM_PIECES) or mask.shape != v7.shape:
        raise ValueError(f"Invalid anchor b_v7/b_v7_mask shapes for n={n}: {v7.shape} vs {mask.shape}")
    for key_1d in ("b_lines", "b_level"):
        if int(anc_data[key_1d].shape[0]) != n:
            raise ValueError(f"Anchor {key_1d} length {anc_data[key_1d].shape[0]} != b_rows {n}")
    dead_mask = (mask > 0) & (v7 == 0.0)
    keep = np.flatnonzero(dead_mask.any(axis=1))
    if keep.size < 2:
        raise ValueError(f"--anchor-dead-only requires >= 2 boards with dead (V == 0.0) heads, found {keep.size}")
    out: dict[str, np.ndarray] = {}
    for k, arr in anc_data.items():
        if k in ("b_v7", "b_v7_mask"):
            continue
        if isinstance(arr, np.ndarray) and arr.ndim >= 1 and int(arr.shape[0]) == n:
            out[k] = arr[keep]
        else:
            out[k] = arr
    out["b_v7_mask"] = dead_mask[keep].astype(mask.dtype)
    out["b_v7"] = np.zeros((keep.size, v7.shape[1]), dtype=v7.dtype)
    return out


def split_anchor_data(
    anc_data: dict[str, np.ndarray],
    val_frac: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified train/val split over anchor boards (by b_source: burst vs dead_cand)."""
    for req in _REQUIRED_ANCHOR_KEYS:
        if req not in anc_data:
            raise KeyError(f"Anchor npz missing required key {req!r}")
    n = int(anc_data["b_rows"].shape[0])
    if n < 2:
        raise ValueError(f"Anchor npz must contain >= 2 boards, found {n}")
    src = anc_data["b_source"] if "b_source" in anc_data else np.zeros(n, dtype=np.uint8)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for s_val in np.unique(src):
        idx = np.flatnonzero(src == s_val).astype(np.int32)
        if idx.size == 0:
            continue
        n_val = max(1, int(round(idx.size * val_frac))) if idx.size >= 2 else 0
        if n_val > 0:
            val_pos = np.linspace(0, idx.size - 1, num=n_val, dtype=np.intp)
            vmask = np.zeros(idx.size, dtype=np.bool_)
            vmask[val_pos] = True
            train_parts.append(idx[~vmask])
            val_parts.append(idx[vmask])
        else:
            train_parts.append(idx)
    train_idx = np.concatenate(train_parts) if train_parts else np.empty(0, dtype=np.int32)
    val_idx = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.int32)
    if train_idx.size == 0:
        raise ValueError("Anchor train split has zero boards")
    return train_idx, val_idx


@torch.inference_mode()
def evaluate_anchor_validation(
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    anc_data: dict[str, np.ndarray],
    val_anc_idx: np.ndarray,
    *,
    max_lines: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    rem_horizon: int | None = None,
    input_speed: str = "10hz",
    stationary: bool = False,
    pass_das: bool | None = None,
) -> dict[str, float]:
    """Computes held-out masked 7-head MAE (all / burst / dead) on the anchor validation split."""
    if val_anc_idx.size == 0:
        return {}
    use_das_in = tp.is_das_input_speed(input_speed) if pass_das is None else bool(pass_das)
    if use_das_in and "b_das" not in anc_data:
        raise KeyError("DAS+QT anchor validation missing required 'b_das' array")
    was_training = model.training
    model.eval()
    v_max = float(model.head.v_max)
    try:
        rows = anc_data["b_rows"][val_anc_idx]
        lines = anc_data["b_lines"][val_anc_idx].astype(np.int32, copy=False)
        levels = anc_data["b_level"][val_anc_idx].astype(np.int32, copy=False)
        das = anc_data["b_das"][val_anc_idx].astype(np.uint8, copy=False) if use_das_in else None
        v7_true = np.clip(anc_data["b_v7"][val_anc_idx], 0.0, v_max)
        v7_mask = anc_data["b_v7_mask"][val_anc_idx] > 0
        src = anc_data["b_source"][val_anc_idx] if "b_source" in anc_data else np.zeros(val_anc_idx.size, dtype=np.uint8)

        v7_pred = np.clip(
            tp.infer_all7_values(
                model, fe, rows, lines, levels, max_lines, device, max_batch, use_bf16,
                rem_horizon=rem_horizon, stationary=bool(stationary), das_u8=das,
            ),
            0.0,
            v_max,
        )
        abs_err = np.abs(v7_pred - v7_true)
        all_mae = float(abs_err[v7_mask].mean()) if bool(np.any(v7_mask)) else 0.0
        b_m = v7_mask & (src[:, None] == 0)
        d_m = v7_mask & (src[:, None] == 1)
        burst_mae = float(abs_err[b_m].mean()) if bool(np.any(b_m)) else all_mae
        dead_mae = float(abs_err[d_m].mean()) if bool(np.any(d_m)) else 0.0
        bias = float((v7_pred[v7_mask] - v7_true[v7_mask]).mean()) if bool(np.any(v7_mask)) else 0.0
        return {
            "val_anc_mae": round(all_mae, 5),
            "val_anc_burst_mae": round(burst_mae, 5),
            "val_anc_dead_mae": round(dead_mae, 5),
            "val_anc_bias": round(bias, 5),
        }
    finally:
        if was_training:
            model.train()


def validate_anchor_meta(
    anc_meta: dict[str, Any],
    args: argparse.Namespace,
    *,
    seam_ckpt_path: Path | None = None,
) -> None:
    is_stat = bool(getattr(args, "stationary", False))
    inp_spd = str(getattr(args, "input_speed", "10hz"))
    use_das = tp.is_das_input_speed(inp_spd)
    eff_max_lines = 0 if is_stat else int(args.max_lines)
    eff_rem_horizon = 0 if is_stat else tp.resolve_rem_horizon(eff_max_lines, int(getattr(args, "rem_horizon", 0)))
    allow_cross_dead = bool(getattr(args, "allow_cross_speed_dead_anchor", False)) and bool(
        getattr(args, "anchor_dead_only", False)
    )
    for k, exp, dflt in (
        ("max_lines", eff_max_lines, None),
        ("start_level", args.start_level, None),
        ("fixed_level", bool(args.fixed_level), None),
        ("base_lines", int(getattr(args, "base_lines", 0)), None),
        ("input_speed", inp_spd, "10hz"),
        ("use_das_globals", use_das, False),
        ("stationary", is_stat, False),
    ):
        got = anc_meta.get(k, dflt)
        if got != exp:
            if (
                k == "input_speed"
                and allow_cross_dead
                and tp.is_das_input_speed(str(got))
                and tp.is_das_input_speed(str(exp))
            ):
                continue
            raise ValueError(f"Anchor metadata {k}={got!r} != CLI {exp!r}")
    if not is_stat:
        anc_rem_h = tp.resolve_rem_horizon(int(anc_meta["max_lines"]), anc_meta.get("rem_horizon"))
        if anc_rem_h != eff_rem_horizon:
            raise ValueError(f"Anchor metadata rem_horizon={anc_rem_h} != CLI {eff_rem_horizon}")
    t_tw = anc_meta.get("teacher_target_well")
    if t_tw is not None and int(t_tw) >= 0 and args.target_well >= 0 and int(t_tw) != args.target_well:
        raise ValueError(f"Anchor teacher_target_well={t_tw} != --target-well={args.target_well}")
    anc_mode = anc_meta.get("mode")
    if anc_mode == "single":
        anc_seam = str(anc_meta.get("seam_ckpt") or "").strip()
        if anc_seam and seam_ckpt_path is not None:
            if Path(anc_seam).expanduser().resolve() != seam_ckpt_path.expanduser().resolve():
                raise ValueError(f"Anchor seam_ckpt={anc_seam!r} != CLI --seam-ckpt={str(seam_ckpt_path)!r}")
        elif bool(anc_seam) != (seam_ckpt_path is not None):
            raise ValueError(f"Anchor seam_ckpt={anc_seam!r} mismatches CLI seam_ckpt={seam_ckpt_path!r}")
        if "seam_max_teq" in anc_meta and anc_meta["seam_max_teq"] is not None:
            exp_smax = float(getattr(args, "_seam_max_teq_checked", anc_meta["seam_max_teq"]))
            if abs(float(anc_meta["seam_max_teq"]) - exp_smax) > 1e-3:
                raise ValueError(f"Anchor seam_max_teq={anc_meta['seam_max_teq']} != CLI {exp_smax}")
    elif anc_mode == "unified":
        if seam_ckpt_path is not None:
            raise ValueError(f"Unified anchor cannot be paired with --seam-ckpt={seam_ckpt_path}")
    else:
        raise ValueError(f"Anchor metadata has invalid/missing mode={anc_mode!r}")
    if args.eval_games > 0:
        anc_seeds: set[int] = set()
        if anc_meta.get("seed") is not None:
            anc_seeds.add(int(anc_meta["seed"]))
        for s in anc_meta.get("extend_seeds", []) or []:
            anc_seeds.add(int(s))
        n_ro_tot = max(1, int(anc_meta.get("total_rollouts_completed", 0) or 0))
        max_batches = max(256, (n_ro_tot // 64) + 1)
        for s in anc_seeds:
            for sname, sval in (("--eval-seed", args.eval_seed), ("--final-eval-seed", getattr(args, "final_eval_seed", None))):
                if sval is None:
                    continue
                if sval == s:
                    raise ValueError(f"{sname}={sval} collides with anchor seed {s}")
                if anc_meta.get("kind") == "crn_paired_das_option2a":
                    m_ro = max(1, int(anc_meta.get("rollouts_per_board", 1) or 1))
                    n_b_blk = max(1, int(anc_meta.get("batches_per_das_block", max_batches) or max_batches))
                    for m_idx in range(m_ro):
                        diff_b = sval - (s + 1_000_003 * (m_idx + 1))
                        if diff_b >= 0 and (diff_b % 10007 == 0) and (diff_b // 10007) < n_b_blk:
                            raise ValueError(
                                f"{sname}={sval} collides with CRN anchor batch seed from {s} (m_idx={m_idx})"
                            )
                else:
                    diff_b = sval - (s + 1_000_003)
                    if diff_b >= 0 and (diff_b % 10007 == 0) and (diff_b // 10007) < max_batches:
                        raise ValueError(f"{sname}={sval} collides with anchor Phase B batch seed from {s}")


def reset_value_head(model: tp.ConvRowTransformer) -> None:
    """Resets HL-Gauss value head logits to exact zeros (uniform neutral prior over [v_min, v_max])."""
    head = model.head
    if not (hasattr(head, "base_logits") and hasattr(head, "delta_logits")):
        raise TypeError(f"reset_value_head requires factored base_logits/delta_logits head, got {type(head).__name__}")
    with torch.no_grad():
        torch.nn.init.zeros_(head.base_logits.weight)
        torch.nn.init.zeros_(head.base_logits.bias)
        torch.nn.init.zeros_(head.delta_logits.weight)
        torch.nn.init.zeros_(head.delta_logits.bias)


@torch.inference_mode()
def evaluate_mc_validation(
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    data: dict[str, np.ndarray],
    val_mc_idx: np.ndarray,
    *,
    max_lines: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    rem_horizon: int = 0,
    stationary: bool = False,
    pass_das: bool = False,
) -> dict[str, float]:
    """Evaluates held-out realized full-game MC MAE and signed bias (pred - mc)."""
    if val_mc_idx.size == 0:
        return {"val_mc_mae": 0.0, "val_mc_bias": 0.0, "val_mc_boards": 0}
    if pass_das and "b_das" not in data:
        raise KeyError("DAS+QT MC validation requires 'b_das' in harvest npz")
    was_training = model.training
    model.eval()
    try:
        b_das = data["b_das"].astype(np.uint8, copy=False)[val_mc_idx] if pass_das else None
        pred_v7 = np.clip(
            tp.infer_all7_values(
                model, fe,
                data["b_rows"][val_mc_idx],
                data["b_lines"][val_mc_idx].astype(np.int32, copy=False),
                data["b_level"][val_mc_idx].astype(np.int32, copy=False),
                max_lines, device, max_batch, use_bf16,
                rem_horizon=rem_horizon, stationary=stationary, das_u8=b_das,
            ),
            0.0,
            float(model.head.v_max),
        )
    finally:
        if was_training:
            model.train()
    pieces = data["b_mc_piece"][val_mc_idx].astype(np.intp, copy=False)
    targets = data["b_mc_target"][val_mc_idx].astype(np.float64, copy=False)
    preds = pred_v7[np.arange(val_mc_idx.size), pieces].astype(np.float64, copy=False)
    err = preds - targets
    return {
        "val_mc_mae": round(float(np.abs(err).mean()), 5),
        "val_mc_bias": round(float(err.mean()), 5),
        "val_mc_boards": int(val_mc_idx.size),
    }


def validate_distill_args(args: argparse.Namespace) -> None:
    tp.validate_safe_name(args.run_name, "--run-name")
    tp.validate_safe_name(args.arm_name, "--arm-name")
    for fname in (
        "val_frac", "v7_weight", "mc_weight", "diff_weight", "piece_diff_weight", "diff_delta", "anchor_weight",
        "lr", "lr_min", "weight_decay", "grad_clip", "ema_decay",
    ):
        val = getattr(args, fname, 0.0)
        if not math.isfinite(val):
            raise ValueError(f"--{fname.replace('_', '-')} must be finite, got {val}")
    if not (0.0 < args.val_frac < 0.5):
        raise ValueError(f"--val-frac must be in (0, 0.5), got {args.val_frac}")
    v7_w = float(getattr(args, "v7_weight", 1.0))
    mc_w = float(getattr(args, "mc_weight", 0.0))
    mc_b = int(getattr(args, "mc_batch", 0))
    if v7_w < 0.0:
        raise ValueError(f"--v7-weight must be >= 0, got {v7_w}")
    if mc_w < 0.0:
        raise ValueError(f"--mc-weight must be >= 0, got {mc_w}")
    if mc_b < 0:
        raise ValueError(f"--mc-batch must be >= 0, got {mc_b}")
    if v7_w <= 0.0 and mc_w <= 0.0:
        raise ValueError("Require at least one of --v7-weight > 0 or --mc-weight > 0")
    if mc_w > 0.0:
        if mc_b < 1:
            raise ValueError(f"--mc-weight > 0 requires --mc-batch >= 1, got {mc_b}")
    elif mc_b != 0:
        raise ValueError("--mc-batch requires --mc-weight > 0")
    if args.diff_weight < 0.0 or args.diff_delta <= 0.0:
        raise ValueError("Require --diff-weight >= 0 and --diff-delta > 0")
    if v7_w <= 0.0 and args.diff_weight <= 0.0:
        raise ValueError("--v7-weight 0 requires --diff-weight > 0 so main decision slots carry supervision")
    pdiff_w = float(getattr(args, "piece_diff_weight", 0.0))
    if pdiff_w < 0.0:
        raise ValueError(f"--piece-diff-weight must be >= 0, got {pdiff_w}")
    if pdiff_w > 0.0 and args.diff_weight <= 0.0:
        raise ValueError("--piece-diff-weight > 0 requires --diff-weight > 0")
    if pdiff_w > 0.0 and v7_w <= 0.0:
        raise ValueError("--piece-diff-weight > 0 is incompatible with --v7-weight 0")
    if args.anchor_weight < 0.0:
        raise ValueError("Require --anchor-weight >= 0")
    if args.anchor_batch < 0:
        raise ValueError("Require --anchor-batch >= 0")
    anc_npz = str(getattr(args, "anchor_npz", "") or "").strip()
    if anc_npz:
        if args.anchor_weight <= 0.0:
            raise ValueError("--anchor-npz requires --anchor-weight > 0")
        if args.anchor_batch < 1 or args.anchor_batch >= args.batch_size:
            raise ValueError(f"--anchor-batch must be in [1, batch_size-1], got {args.anchor_batch}")
        if not Path(anc_npz).expanduser().is_file():
            raise FileNotFoundError(f"--anchor-npz not found: {anc_npz}")
    else:
        if args.anchor_weight > 0.0 or args.anchor_batch != 0:
            raise ValueError("--anchor-weight / --anchor-batch require --anchor-npz")
        if bool(getattr(args, "anchor_dead_only", False)):
            raise ValueError("--anchor-dead-only requires --anchor-npz")
    main_bs_chk = args.batch_size - mc_b - args.anchor_batch
    if main_bs_chk < 4:
        raise ValueError(
            f"--batch-size ({args.batch_size}) too small after reserving --mc-batch ({mc_b}) + "
            f"--anchor-batch ({args.anchor_batch}); need main_bs >= 4, got {main_bs_chk}"
        )
    if args.diff_weight > 0.0 and main_bs_chk < 4 * args.k_pad:
        raise ValueError(
            f"main_bs={main_bs_chk} (batch_size={args.batch_size} - mc_batch={mc_b} - anchor_batch={args.anchor_batch}) "
            f"too small for --k-pad={args.k_pad} with --diff-weight > 0 (need >= {4 * args.k_pad})"
        )
    if args.lr <= 0.0 or args.lr_min <= 0.0 or args.lr_min > args.lr:
        raise ValueError("Require 0 < lr_min <= lr")
    if args.weight_decay < 0.0 or args.grad_clip <= 0.0:
        raise ValueError("Require --weight-decay >= 0 and --grad-clip > 0")
    if not (0.0 <= args.ema_decay <= 1.0):
        raise ValueError("--ema-decay must be in [0, 1]")
    if args.start_level not in (18, 19, 26, 29):
        raise ValueError(f"--start-level must be 18, 19, 26, or 29, got {args.start_level}")
    tp.validate_base_lines(args.start_level, bool(args.fixed_level), int(getattr(args, "base_lines", 0)))
    if not (-1 <= args.target_well < tp.BOARD_WIDTH):
        raise ValueError(f"--target-well must be in [-1, 9], got {args.target_well}")
    is_stat = bool(getattr(args, "stationary", False))
    inp_spd = str(getattr(args, "input_speed", "10hz"))
    if inp_spd not in ("10hz", "das_qt", "das_qt_rt18"):
        raise ValueError(f"--input-speed must be '10hz', 'das_qt', or 'das_qt_rt18', got {inp_spd!r}")
    das_enc_arg = str(getattr(args, "das_encoding", "scalar1"))
    dd_raw = str(getattr(args, "delta_das_ckpt", "") or "").strip()
    if das_enc_arg == "none":
        if not tp.is_das_input_speed(inp_spd):
            raise ValueError(
                "--das-encoding none is only valid with --input-speed das_qt or das_qt_rt18 "
                "(non-DAS regimes already use global_dim=6)"
            )
        if args.eval_games > 0 and not dd_raw:
            raise ValueError(
                "--das-encoding none on --input-speed das_qt/das_qt_rt18 with --eval-games > 0 requires --delta-das-ckpt"
            )
        if dd_raw and not Path(dd_raw).expanduser().is_file():
            raise FileNotFoundError(f"--delta-das-ckpt not found: {dd_raw}")
    elif dd_raw:
        raise ValueError("--delta-das-ckpt requires --das-encoding none on --input-speed das_qt or das_qt_rt18")
    seam_ckpt = str(getattr(args, "seam_ckpt", "")).strip()
    if is_stat:
        if not bool(args.fixed_level) or int(getattr(args, "base_lines", 0)) != 0:
            raise ValueError("--stationary requires --fixed-level and --base-lines 0")
        if seam_ckpt:
            raise ValueError("--stationary is mutually exclusive with --seam-ckpt")
        if int(args.max_lines) != 0:
            raise ValueError(f"--stationary requires --max-lines 0 (got {args.max_lines})")
    else:
        if args.max_lines <= 0:
            raise ValueError("Invalid max_lines (must be > 0 when not --stationary)")
        tp.resolve_rem_horizon(args.max_lines, int(getattr(args, "rem_horizon", 0)))
    if args.eval_max_pieces <= 0 or args.num_bins < 16:
        raise ValueError("Invalid eval_max_pieces / num_bins")
    if seam_ckpt and not Path(seam_ckpt).expanduser().is_file():
        raise FileNotFoundError(f"--seam-ckpt not found: {seam_ckpt}")
    if args.batch_size < 4 or args.k_pad < 2 or args.max_infer_batch <= 0:
        raise ValueError("Require --batch-size >= 4, --k-pad >= 2, --max-infer-batch > 0")
    if args.max_steps < 0 or (args.max_steps == 0 and args.epochs < 1) or args.warmup_steps < 0:
        raise ValueError("Invalid epochs / max_steps / warmup_steps")
    if args.eval_games < 0:
        raise ValueError("--eval-games must be >= 0")
    iwk = str(getattr(args, "init_weights_kind", "auto"))
    init_ckpt_str = str(getattr(args, "init_ckpt", "")).strip()
    if iwk != "auto" and not init_ckpt_str:
        raise ValueError(f"--init-weights-kind={iwk!r} requires --init-ckpt")
    if bool(getattr(args, "reset_value_head", False)) and not init_ckpt_str:
        raise ValueError("--reset-value-head requires --init-ckpt")
    if bool(getattr(args, "freeze_trunk", False)) and not init_ckpt_str:
        raise ValueError("--freeze-trunk requires --init-ckpt")
    if bool(getattr(args, "allow_cross_speed_init", False)):
        if not init_ckpt_str:
            raise ValueError("--allow-cross-speed-init requires --init-ckpt")
        if not tp.is_das_input_speed(inp_spd):
            raise ValueError("--allow-cross-speed-init requires --input-speed das_qt or das_qt_rt18")
    if bool(getattr(args, "allow_cross_speed_dead_anchor", False)):
        if not str(getattr(args, "anchor_npz", "") or "").strip() or not bool(getattr(args, "anchor_dead_only", False)):
            raise ValueError("--allow-cross-speed-dead-anchor requires both --anchor-npz and --anchor-dead-only")
        if not tp.is_das_input_speed(inp_spd):
            raise ValueError("--allow-cross-speed-dead-anchor requires --input-speed das_qt or das_qt_rt18")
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
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    anchor_data: dict[str, np.ndarray] | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Runs value-first 2-ply self-distillation and returns full summary."""
    t_start = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    is_stat = bool(getattr(args, "stationary", False))
    inp_spd = str(getattr(args, "input_speed", "10hz"))
    use_das = tp.is_das_input_speed(inp_spd)
    eff_max_lines = 0 if is_stat else int(args.max_lines)
    eff_rem_horizon = 0 if is_stat else tp.resolve_rem_horizon(eff_max_lines, int(getattr(args, "rem_horizon", 0)))
    score_unit = tp.score_unit_for_level(args.start_level)
    has_seam = seam_eval is not None
    seam_max_teq = seam_eval.seam_max_teq_in_units(score_unit) if seam_eval is not None else 0.0
    seam_ckpt_str = str(seam_eval.ckpt_path) if seam_eval is not None else ""
    if use_das and "b_das" not in data:
        raise KeyError("DAS+QT distill requires 'b_das' in harvest npz")
    if has_seam:
        seam_eval.validate_caller_regime(
            args.start_level,
            bool(args.fixed_level),
            int(getattr(args, "base_lines", 0)),
            eff_max_lines,
            caller_input_speed=inp_spd,
            caller_use_das=use_das,
            caller_name="train_distill",
        )
        if "d_seam_payout" not in data:
            raise KeyError("Seam-enabled distill requires 'd_seam_payout' in harvest npz")

    splits = split_harvest_by_game(data, val_frac=args.val_frac)
    train_b_idx = splits["train_b_idx"]
    val_b_idx = splits["val_b_idx"]
    train_mc_idx = splits["train_mc_idx"]
    val_mc_idx = splits["val_mc_idx"]
    train_d_idx = splits["train_d_idx"]
    val_d_idx = splits["val_d_idx"]

    if val_b_idx.size == 0:
        raise ValueError("Validation split has zero boards (need >= 2 games in harvest)")

    v7_w = float(getattr(args, "v7_weight", 1.0))
    use_v7 = v7_w > 0.0
    mc_w = float(getattr(args, "mc_weight", 0.0))
    use_mc = mc_w > 0.0
    b_mc_sz = int(getattr(args, "mc_batch", 0)) if use_mc else 0
    reset_head = bool(getattr(args, "reset_value_head", False))
    freeze_trunk = bool(getattr(args, "freeze_trunk", False))
    use_diff = args.diff_weight > 0.0
    pdiff_w = float(getattr(args, "piece_diff_weight", 0.0))
    use_pdiff = use_diff and pdiff_w > 0.0
    use_anchor = anchor_data is not None and float(getattr(args, "anchor_weight", 0.0)) > 0.0
    k_pad = args.k_pad

    use_das = tp.is_das_input_speed(inp_spd)
    if use_das and init_ck is not None:
        init_das_enc_early = tp.das_encoding_for_global_dim(int(init_ck.get("global_dim") or tp.BASE_GLOBAL_DIM))
    elif use_das:
        init_das_enc_early = str(getattr(args, "das_encoding", "scalar1"))
    else:
        init_das_enc_early = "none"
    is_das_free_early = use_das and (init_das_enc_early == "none")

    n_total_boards = int(data["b_rows"].shape[0])
    b_das_checked: np.ndarray | None = None
    if is_das_free_early:
        b_das_checked = tp.checked_int_array(data["b_das"], np.uint8, "train.b_das")
        if b_das_checked.shape != (n_total_boards,):
            raise ValueError(f"train.b_das shape {b_das_checked.shape} != ({n_total_boards},)")
        if b_das_checked.size > 0 and int(b_das_checked.max()) > tp.DAS_MAX_CHARGE:
            raise ValueError(f"train.b_das max value {int(b_das_checked.max())} > DAS_MAX_CHARGE ({tp.DAS_MAX_CHARGE})")

    if use_mc:
        for req_k in ("b_mc_valid", "b_mc_piece", "b_mc_target"):
            if req_k not in data:
                raise KeyError(f"--mc-weight > 0 requires {req_k!r} in harvest npz")
        mc_piece_arr = tp.checked_int_array(data["b_mc_piece"], np.int64, "train.b_mc_piece")
        if mc_piece_arr.shape != (n_total_boards,):
            raise ValueError(f"b_mc_piece shape {mc_piece_arr.shape} != ({n_total_boards},)")
        mc_target_arr = np.asarray(data["b_mc_target"], dtype=np.float32)
        if mc_target_arr.shape != (n_total_boards,):
            raise ValueError(f"b_mc_target shape {mc_target_arr.shape} != ({n_total_boards},)")
        if has_seam:
            train_mc_idx = train_mc_idx[data["d_hit_cap"][train_mc_idx] == 0]
            val_mc_idx = val_mc_idx[data["d_hit_cap"][val_mc_idx] == 0]
        if is_das_free_early and b_das_checked is not None:
            train_mc_idx = train_mc_idx[b_das_checked[train_mc_idx] >= tp.DAS_FULL_THRESHOLD]
            val_mc_idx = val_mc_idx[b_das_checked[val_mc_idx] >= tp.DAS_FULL_THRESHOLD]
        if train_mc_idx.size == 0:
            raise ValueError("No valid training MC rows available for --mc-weight > 0")
        all_mc_idx = np.concatenate([train_mc_idx, val_mc_idx]) if val_mc_idx.size > 0 else train_mc_idx
        mc_p_chk = mc_piece_arr[all_mc_idx]
        if int(mc_p_chk.min()) < 0 or int(mc_p_chk.max()) >= tp.NUM_PIECES:
            raise ValueError(f"b_mc_piece out of [0, 6]: min={int(mc_p_chk.min())}, max={int(mc_p_chk.max())}")
        mc_t_chk = mc_target_arr[all_mc_idx]
        if not bool(np.all(np.isfinite(mc_t_chk))):
            raise ValueError("Non-finite b_mc_target values found on valid MC rows")
        if float(mc_t_chk.min()) < 0.0:
            raise ValueError(f"Negative b_mc_target found on valid MC rows: min={float(mc_t_chk.min())}")
        b_mc_piece = mc_piece_arr
        b_mc_target = mc_target_arr
    else:
        train_mc_idx = np.empty(0, dtype=np.int32)
        val_mc_idx = np.empty(0, dtype=np.int32)
        b_mc_piece = None
        b_mc_target = None

    if use_anchor:
        assert anchor_data is not None
        if bool(getattr(args, "anchor_dead_only", False)):
            anchor_data = filter_anchor_dead_only(anchor_data)
        if is_das_free_early:
            anchor_data = tp.filter_anchor_full_das(anchor_data)
        train_anc_idx, val_anc_idx = split_anchor_data(anchor_data, val_frac=args.val_frac)
        b_anc_sz = int(getattr(args, "anchor_batch", 32))
        anc_rows = anchor_data["b_rows"]
        anc_lines = anchor_data["b_lines"].astype(np.int32, copy=False)
        anc_level = anchor_data["b_level"].astype(np.int32, copy=False)
        if use_das:
            if "b_das" not in anchor_data:
                raise KeyError("DAS+QT anchor distill requires 'b_das' in anchor npz")
            anc_das = anchor_data["b_das"].astype(np.uint8, copy=False)
        else:
            anc_das = None
        anc_v7 = anchor_data["b_v7"].astype(np.float32, copy=False)
        anc_mask = (anchor_data["b_v7_mask"] > 0).astype(np.float32, copy=False)
    else:
        train_anc_idx = np.empty(0, dtype=np.int32)
        val_anc_idx = np.empty(0, dtype=np.int32)
        b_anc_sz = 0
        anc_rows = anc_lines = anc_level = anc_das = anc_v7 = anc_mask = None

    main_bs = args.batch_size - b_mc_sz - b_anc_sz
    if main_bs < 4:
        raise ValueError(
            f"batch_size={args.batch_size} too small after reserving mc_batch={b_mc_sz} + anchor_batch={b_anc_sz}"
        )

    if use_diff:
        if is_das_free_early and b_das_checked is not None:
            offs = data["d_offsets"]
            keep_dec = []
            for di in train_d_idx:
                st = int(offs[di])
                en = int(offs[di + 1])
                if bool(np.any(b_das_checked[st:en] >= tp.DAS_FULL_THRESHOLD)):
                    keep_dec.append(int(di))
            if not keep_dec:
                raise ValueError("No training decisions have any das >= 15 candidate for --das-encoding none")
            train_d_idx = np.asarray(keep_dec, dtype=np.int32)
        dec_pack = build_padded_decisions(data, train_d_idx, k_pad=k_pad, has_seam=has_seam)
        n_train_dec = int(train_d_idx.size)
        d_per_batch = main_bs // k_pad
        if d_per_batch < 4:
            raise ValueError(f"main_bs={main_bs} too small for k_pad={k_pad} (need >= {4 * k_pad})")
        if n_train_dec < d_per_batch:
            raise ValueError(f"Not enough training decisions ({n_train_dec}) for d_per_batch={d_per_batch}")
        pad_boards = main_bs - d_per_batch * k_pad
        b_gen_sz = main_bs
        steps_per_epoch = n_train_dec // d_per_batch
    else:
        dec_pack = None
        n_train_dec = 0
        d_per_batch = 0
        pad_boards = 0
        if has_seam:
            train_b_idx = train_b_idx[data["d_hit_cap"][train_b_idx] == 0]
        if is_das_free_early and b_das_checked is not None:
            train_b_idx = train_b_idx[b_das_checked[train_b_idx] >= tp.DAS_FULL_THRESHOLD]
        b_gen_sz = main_bs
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
    if use_das and init_ck is not None:
        init_das_enc = tp.das_encoding_for_global_dim(int(init_ck.get("global_dim") or tp.BASE_GLOBAL_DIM))
    elif use_das:
        init_das_enc = str(getattr(args, "das_encoding", "scalar1"))
    else:
        init_das_enc = "none"
    model_use_das = use_das and (init_das_enc != "none")
    is_das_free_base = use_das and (not model_use_das)
    delta_das_net: dd.DeltaDasNet | None = None
    dd_raw = str(getattr(args, "delta_das_ckpt", "")).strip()
    if is_das_free_base and dd_raw:
        delta_das_net, dd_ck = dd.load_delta_das_net(Path(dd_raw).expanduser().resolve(), device)
        dd.validate_delta_das_compatibility(
            {
                "input_speed": inp_spd,
                "max_lines": eff_max_lines,
                "rem_horizon": eff_rem_horizon,
                "start_level": int(args.start_level),
                "fixed_level": bool(args.fixed_level),
                "base_lines": int(getattr(args, "base_lines", 0)),
                "stationary": is_stat,
                "seam_max_teq": seam_max_teq,
            },
            dd_ck,
        )
    elif is_das_free_base and args.eval_games > 0:
        raise ValueError("--das-encoding none on das_qt/das_qt_rt18 with --eval-games > 0 requires --delta-das-ckpt")
    model = tp.build_tabula_rasa_model(
        args.model_size,
        eff_max_lines,
        args.num_bins,
        start_level=args.start_level,
        fixed_level=bool(args.fixed_level),
        base_lines=int(getattr(args, "base_lines", 0)),
        value_mode="next_piece",
        seam_max_teq=seam_max_teq,
        stationary=is_stat,
        hl_v_min=getattr(args, "hl_v_min", None),
        hl_v_max=getattr(args, "hl_v_max", None),
        use_das_globals=model_use_das,
        das_encoding=init_das_enc,
    ).to(device)
    model_das_enc = tp.das_encoding_for_global_dim(int(model.global_dim))
    delta_das_ckpt_saved = str(Path(dd_raw).expanduser().resolve()) if (is_das_free_base and dd_raw) else ""

    init_loaded = False
    if init_ck is not None:
        model.load_state_dict(init_ck[init_skey])
        init_loaded = True
        if reset_head:
            reset_value_head(model)
        if freeze_trunk:
            for pname, p in model.named_parameters():
                if not pname.startswith("head."):
                    p.requires_grad_(False)
        n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[distill] Warm-started {args.model_size} ({init_skey}, params={tp.count_params(model):,}, "
            f"trainable={n_train_p:,}"
            + (", reset_head=True" if reset_head else "")
            + (", freeze_trunk=True" if freeze_trunk else "")
            + ")",
            flush=True,
        )
    else:
        print(f"[distill] Cold-started {args.model_size} (params={tp.count_params(model):,})", flush=True)

    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("No trainable parameters remain after --freeze-trunk")
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    b_rows = data["b_rows"]
    b_lines = data["b_lines"].astype(np.int32, copy=False)
    b_level = data["b_level"].astype(np.int32, copy=False)
    b_das = data["b_das"].astype(np.uint8, copy=False) if use_das else None
    b_v7 = data["b_v7"]
    nes_prob_t = tp.get_nes_transition_tensor(device)
    v_max_f = float(model.head.v_max)
    num_bins = int(model.head.num_bins)

    eff_base_lines = int(getattr(args, "base_lines", 0))
    if is_stat:
        ood_probe_lines = [0]
    elif args.start_level == 18 and eff_max_lines >= 200:
        ood_probe_lines = [0, 60, 130, 190]
    elif args.start_level == 18:
        ood_probe_lines = [0, min(60, eff_max_lines - 1), eff_max_lines - 1]
    elif args.start_level == 26:
        ood_probe_lines = list(dict.fromkeys([0, eff_max_lines // 2, eff_max_lines - 1]))
    else:
        ood_probe_lines = list(dict.fromkeys([min(20, eff_max_lines - 1), 0]))

    # Prebuild static probe boards once outside _run_ood_gate for stationary / DAS+QT diagnostics.
    diag_names = ("empty", "clean_H6", "3hole_H6", "clean_H8", "clean_H12", "clean_H14", "clean_H16", "spire_H18")
    diag_w = args.target_well if 0 <= args.target_well < tp.BOARD_WIDTH else 9
    diag_full_w = np.uint16(0x3FF ^ (1 << (9 - diag_w)))
    def _mk_clean_b(h: int) -> np.ndarray:
        b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        if h > 0:
            b[tp.BOARD_ROWS - h :] = diag_full_w
        return b
    diag_3h6 = _mk_clean_b(6)
    for r_idx, col_off in ((19, 2), (17, 4), (16, 6)):
        diag_3h6[r_idx] &= np.uint16(0x3FF ^ (1 << (9 - ((diag_w + col_off) % tp.BOARD_WIDTH))))
    diag_sp18 = _mk_clean_b(6)
    diag_sp18[2:14] = np.uint16((1 << (9 - 4)) | (1 << (9 - 5)))
    diag_boards = np.stack([_mk_clean_b(0), _mk_clean_b(6), diag_3h6, _mk_clean_b(8), _mk_clean_b(12), _mk_clean_b(14), _mk_clean_b(16), diag_sp18], axis=0)
    # Full DAS charge (16f) evaluates reachable stacks in DAS+QT diagnostic mode when the model consumes DAS globals.
    diag_p_das = np.full(diag_boards.shape[0], tp.DAS_MAX_CHARGE, dtype=np.uint8) if model_use_das else None

    def _run_ood_gate(mdl: tp.ConvRowTransformer) -> tuple[dict[str, dict[str, Any]], bool]:
        by_line: dict[str, dict[str, Any]] = {}
        ok_all = True
        if (not is_stat) and (not use_das):
            for pl in ood_probe_lines:
                om = bw.evaluate_ood_probes(
                    mdl, fe, max_lines=eff_max_lines, start_level=args.start_level,
                    device=device, max_batch=args.max_infer_batch, use_bf16=False,
                    value_mode="next_piece", target_well=args.target_well,
                    probe_line=pl, fixed_level=bool(args.fixed_level), base_lines=eff_base_lines,
                    rem_horizon=eff_rem_horizon,
                )
                by_line[f"L{pl}"] = om
                ok_all = ok_all and bool(om["ood_pass"])
            return by_line, ok_all
        # Diagnostic gate for stationary / DAS+QT regimes (where 10 Hz L19 H16<=1.0 does not apply).
        # Stationary L29 models can invert clean_H6 vs 3hole_H6 under extreme gravity; gate on finite + empty > spire_H18,
        # while always evaluating the full c0..c9 x H=4..12 matrix post-training.
        n_b = diag_boards.shape[0]
        for pl in ood_probe_lines:
            p_lvl = tp.level_for_lines(args.start_level, bool(args.fixed_level), eff_base_lines, pl)
            vals = tp.infer_all7_values(
                mdl, fe, diag_boards,
                np.full(n_b, pl, dtype=np.int32),
                np.full(n_b, p_lvl, dtype=np.int32),
                eff_max_lines, device, args.max_infer_batch, False,
                rem_horizon=eff_rem_horizon, stationary=is_stat, das_u8=diag_p_das,
            ).mean(axis=1)
            om = {nm: round(float(v), 4) for nm, v in zip(diag_names, vals)}
            om["hole_order_ok"] = bool(om["clean_H6"] > om["3hole_H6"])
            om["mono_height_ok"] = bool(om["clean_H6"] > om["clean_H16"])
            om["high_stack_low_ok"] = bool(all(math.isfinite(float(v)) for v in vals) and om["empty"] > om["spire_H18"])
            om["ood_pass"] = bool(om["high_stack_low_ok"] and (om["hole_order_ok"] or is_stat))
            by_line[f"L{pl}"] = om
            ok_all = ok_all and bool(om["ood_pass"])
        return by_line, ok_all

    def _fmt_ood_gate(by_line: dict[str, dict[str, Any]], ok_all: bool) -> str:
        parts = [
            f"{k}:H12={v['clean_H12']:.2f},H16={v['clean_H16']:.2f},sp18={v['spire_H18']:.2f}"
            for k, v in by_line.items()
        ]
        return f"OOD({'; '.join(parts)}; pass={ok_all})"

    val0 = evaluate_validation(
        ema_model, fe, data, val_b_idx, val_d_idx,
        max_lines=eff_max_lines, device=device, max_batch=args.max_infer_batch, use_bf16=False,
        rem_horizon=eff_rem_horizon, has_seam=has_seam, input_speed=inp_spd, stationary=is_stat,
        pass_das=model_use_das, full_das_only=is_das_free_base,
    )
    if use_mc:
        val0.update(
            evaluate_mc_validation(
                ema_model, fe, data, val_mc_idx,
                max_lines=eff_max_lines, device=device, max_batch=args.max_infer_batch,
                use_bf16=False, rem_horizon=eff_rem_horizon,
                stationary=is_stat, pass_das=model_use_das,
            )
        )
    if use_anchor and anchor_data is not None:
        val0.update(
            evaluate_anchor_validation(
                ema_model, fe, anchor_data, val_anc_idx,
                max_lines=eff_max_lines, device=device, max_batch=args.max_infer_batch,
                use_bf16=False, rem_horizon=eff_rem_horizon,
                input_speed=inp_spd, stationary=is_stat,
                pass_das=model_use_das,
            )
        )
    ood0_by_line, ood0_gate_ok = _run_ood_gate(ema_model)
    ood0 = ood0_by_line[f"L{ood_probe_lines[0]}"]
    ood0_l0 = ood0_by_line["L0"]
    mc0_s = f" mc={val0['val_mc_mae']:.4f}({val0['val_mc_bias']:+.3f})" if "val_mc_mae" in val0 else ""
    anc0_s = f" anc={val0['val_anc_mae']:.4f}(b={val0['val_anc_burst_mae']:.4f},d={val0['val_anc_dead_mae']:.4f})" if "val_anc_mae" in val0 else ""
    print(
        f"[distill ep=0/{num_epochs}] v7_mae={val0['val_v7_mae']:.4f} (clean={val0['val_clean_mae']:.4f}, dgr={val0['val_danger_mae']:.4f}) "
        f"sib_mae={val0['val_sib_mae']:.4f} close_sib={val0['val_close_sib_mae']:.4f} "
        f"top1={val0['val_all_top1_pct']:.2f}% dis={val0['val_dis_top1_pct']:.2f}% reg={val0['val_regret_mean']:.5f}{mc0_s}{anc0_s} "
        f"| L0={ood0_l0['empty']:.2f} {_fmt_ood_gate(ood0_by_line, ood0_gate_ok)}",
        flush=True,
    )

    history: list[dict[str, Any]] = [
        {
            "epoch": 0, "opt_steps": 0, "val": val0,
            "ood": ood0, "ood_L0": ood0_l0, "ood_by_line": ood0_by_line, "ood_gate_ok": ood0_gate_ok,
        }
    ]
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
            "val_mc_boards": int(val_mc_idx.size),
            "train_decisions": int(train_d_idx.size),
            "val_decisions": int(val_d_idx.size),
            "train_anchor_boards": int(train_anc_idx.size),
            "val_anchor_boards": int(val_anc_idx.size),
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

    mc_arange = torch.arange(b_mc_sz, device=device) if use_mc else None
    anc_start = main_bs + b_mc_sz

    def _assemble_step_inputs(
        flat_idx: np.ndarray,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor],
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        rows_parts = [b_rows[flat_idx]]
        lines_parts = [b_lines[flat_idx]]
        level_parts = [b_level[flat_idx]]
        das_parts = [b_das[flat_idx]] if (model_use_das and b_das is not None) else None

        mc_p_t: torch.Tensor | None = None
        mc_val_t: torch.Tensor | None = None
        if use_mc:
            assert b_mc_piece is not None and b_mc_target is not None
            m_sel = train_mc_idx[rng.integers(0, train_mc_idx.size, size=b_mc_sz)]
            rows_parts.append(b_rows[m_sel])
            lines_parts.append(b_lines[m_sel])
            level_parts.append(b_level[m_sel])
            if das_parts is not None and b_das is not None:
                das_parts.append(b_das[m_sel])
            mc_p_t = torch.from_numpy(b_mc_piece[m_sel]).to(device=device, dtype=torch.long)
            mc_val_t = torch.from_numpy(b_mc_target[m_sel]).to(device=device, dtype=torch.float32).clamp(0.0, v_max_f)

        anc_v7_t: torch.Tensor | None = None
        anc_m_t: torch.Tensor | None = None
        if use_anchor:
            assert anc_rows is not None and anc_lines is not None and anc_level is not None and anc_v7 is not None and anc_mask is not None
            a_sel = train_anc_idx[rng.integers(0, train_anc_idx.size, size=b_anc_sz)]
            rows_parts.append(anc_rows[a_sel])
            lines_parts.append(anc_lines[a_sel])
            level_parts.append(anc_level[a_sel])
            if das_parts is not None and anc_das is not None:
                das_parts.append(anc_das[a_sel])
            anc_v7_t = torch.from_numpy(anc_v7[a_sel]).to(device=device, dtype=torch.float32).clamp(0.0, v_max_f)
            anc_m_t = torch.from_numpy(anc_mask[a_sel]).to(device=device, dtype=torch.float32)

        in_rows = rows_parts[0] if len(rows_parts) == 1 else np.concatenate(rows_parts, axis=0)
        in_lines = lines_parts[0] if len(lines_parts) == 1 else np.concatenate(lines_parts, axis=0)
        in_level = level_parts[0] if len(level_parts) == 1 else np.concatenate(level_parts, axis=0)
        in_das = None if das_parts is None else (das_parts[0] if len(das_parts) == 1 else np.concatenate(das_parts, axis=0))
        inp = tp.build_raw_inputs(
            fe, in_rows, in_lines, in_level, eff_max_lines, device,
            rem_horizon=eff_rem_horizon, stationary=is_stat,
            das_u8=in_das, use_das_globals=model_use_das,
            das_encoding=model_das_enc,
        )
        return inp, mc_p_t, mc_val_t, anc_v7_t, anc_m_t

    def _forward_logits(inp: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        if freeze_trunk:
            with torch.no_grad():
                feat = model._encode_features(inp)
            return model.head.forward_logits(feat)
        return model.head.forward_logits(model._encode_features(inp))

    def _compute_mc_ce_loss(logits: torch.Tensor, mc_p_t: torch.Tensor, mc_val_t: torch.Tensor) -> torch.Tensor:
        assert mc_arange is not None
        sel_mc_logits = logits[main_bs:anc_start][mc_arange, mc_p_t]
        mc_t_probs = model.head.target_probs(mc_val_t)
        return -(mc_t_probs * F.log_softmax(sel_mc_logits, dim=-1)).sum(dim=-1).mean()

    for ep in range(1, num_epochs + 1):
        if stop_check is not None and stop_check():
            break
        ep_t0 = time.time()
        if freeze_trunk:
            model.eval()
            model.head.train()
        else:
            model.train()
        loss_v7_acc = torch.zeros((), device=device)
        loss_mc_acc = torch.zeros((), device=device)
        loss_diff_acc = torch.zeros((), device=device)
        loss_pdiff_acc = torch.zeros((), device=device)
        loss_anc_acc = torch.zeros((), device=device)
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

                inp, mc_p_t, mc_val_t, anc_v7_t, anc_m_t = _assemble_step_inputs(flat_idx)
                v7_t = torch.from_numpy(b_v7[flat_idx]).to(device=device, dtype=torch.float32) if (use_v7 or use_pdiff) else None

                valid_m = torch.from_numpy(dec_pack["valid_mask"][d_sel]).to(device=device)
                v7_valid_m = torch.from_numpy(dec_pack["v7_valid_mask"][d_sel]).to(device=device)
                q2_t = torch.from_numpy(dec_pack["q2"][d_sel]).to(device=device)
                imm_t = torch.from_numpy(dec_pack["imm"][d_sel]).to(device=device)
                term_t = torch.from_numpy(dec_pack["term"][d_sel]).to(device=device)
                seam_t = torch.from_numpy(dec_pack["seam_payout"][d_sel]).to(device=device)
                dead_tie_t = torch.from_numpy(dec_pack["dead_tie"][d_sel]).to(device=device)
                best_j_t = torch.from_numpy(dec_pack["best_j"][d_sel]).to(device=device, dtype=torch.long)
                has_pair_t = torch.from_numpy(dec_pack["has_pair"][d_sel]).to(device=device)
                prev_p_t = torch.from_numpy(dec_pack["prev_piece"][d_sel]).to(device=device, dtype=torch.long)
                if is_das_free_base and b_das is not None:
                    valid_m, has_pair_t = tp.apply_sibling_full_das_mask(
                        b_das[cand_idx].reshape(d_per_batch, k_pad),
                        valid_m,
                        best_j_t,
                        device,
                        name="distill_2ply.sib_das",
                    )
                    v7_valid_m = v7_valid_m * valid_m

                opt.zero_grad(set_to_none=True)
                logits = _forward_logits(inp)

                n_dk = d_per_batch * k_pad
                logits_dk = logits[:n_dk]
                log_p = F.log_softmax(logits_dk, dim=-1)
                if use_v7:
                    assert v7_t is not None
                    v7_dk = v7_t[:n_dk]
                    t_probs = model.head.target_probs(v7_dk.reshape(-1)).view(n_dk, tp.NUM_PIECES, num_bins)
                    ce_per_b = -(t_probs * log_p).sum(dim=-1).mean(dim=-1)
                    v7_valid_flat = v7_valid_m.reshape(-1)
                    loss_v7 = (ce_per_b * v7_valid_flat).sum() / v7_valid_flat.sum().clamp(min=1.0)
                else:
                    loss_v7 = torch.zeros((), device=device)

                # Reuse log_p.exp() for continuous expected values (avoids redundant softmax)
                probs_dk = log_p.exp()
                loss_diff = tp.compute_v2diff_loss(
                    probs_dk,
                    model.head,
                    nes_prob_t,
                    prev_p_t,
                    imm_t,
                    term_t,
                    seam_t,
                    dead_tie_t,
                    q2_t,
                    valid_m,
                    best_j_t,
                    args.diff_delta,
                    has_pair_t=has_pair_t,
                )

                loss = (v7_w * loss_v7) + (args.diff_weight * loss_diff)

                if use_mc:
                    assert mc_p_t is not None and mc_val_t is not None
                    loss_mc = _compute_mc_ce_loss(logits, mc_p_t, mc_val_t)
                    loss = loss + mc_w * loss_mc
                    loss_mc_acc = loss_mc_acc + loss_mc.detach()

                if use_pdiff:
                    assert v7_t is not None
                    exp_v7 = (probs_dk * model.head.centers).sum(dim=-1).clamp(0.0, v_max_f).view(d_per_batch, k_pad, tp.NUM_PIECES)
                    v7_dk_view = v7_t[:n_dk].view(d_per_batch, k_pad, tp.NUM_PIECES)
                    loss_pdiff = tp.compute_piece_diff_loss(
                        exp_v7,
                        v7_dk_view,
                        v7_valid_m,
                        term_t,
                        valid_m,
                        best_j_t,
                        args.diff_delta,
                        has_pair_t=has_pair_t,
                    )
                    loss = loss + pdiff_w * loss_pdiff
                    loss_pdiff_acc = loss_pdiff_acc + loss_pdiff.detach()

                if use_anchor:
                    assert anc_v7_t is not None and anc_m_t is not None
                    loss_anc = tp.compute_masked_anchor_ce_loss(logits[anc_start:], model.head, anc_v7_t, anc_m_t)
                    loss = loss + args.anchor_weight * loss_anc
                    loss_anc_acc = loss_anc_acc + loss_anc.detach()

                loss.backward()
                gn_t = torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                opt.step()

                global_step += 1
                ep_steps += 1
                tp.update_ema(
                    ema_model, model, args.ema_decay, global_step,
                    cold_start_ramp=(not init_loaded or reset_head),
                    update_bn_ema=(not freeze_trunk),
                )
                loss_v7_acc = loss_v7_acc + loss_v7.detach()
                loss_diff_acc = loss_diff_acc + loss_diff.detach()
                gn_tensors.append(gn_t.detach())

                if (ep_steps % 100 == 0) and (not torch.isfinite(loss_v7_acc + loss_mc_acc + loss_diff_acc + loss_pdiff_acc + loss_anc_acc).item()):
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
                flat_idx = gen_idx

                inp, mc_p_t, mc_val_t, anc_v7_t, anc_m_t = _assemble_step_inputs(flat_idx)
                v7_t = torch.from_numpy(b_v7[flat_idx]).to(device=device, dtype=torch.float32)

                opt.zero_grad(set_to_none=True)
                logits = _forward_logits(inp)
                log_p = F.log_softmax(logits[:b_gen_sz], dim=-1)

                # Compute loss_v7 strictly on uniform general boards [:b_gen_sz] so MC/anchor sub-batches
                # do not oversample clean chosen boards or downweight danger boards.
                t_probs = model.head.target_probs(v7_t[:b_gen_sz].reshape(-1)).view(b_gen_sz, tp.NUM_PIECES, num_bins)
                ce_per_b = -(t_probs * log_p).sum(dim=-1).mean(dim=-1)
                if is_das_free_base and b_das is not None:
                    gen_full_m = torch.from_numpy((b_das[flat_idx[:b_gen_sz]] >= tp.DAS_FULL_THRESHOLD).astype(np.float32)).to(device=device)
                    loss_v7 = (ce_per_b * gen_full_m).sum() / gen_full_m.sum().clamp(min=1.0)
                else:
                    loss_v7 = ce_per_b.mean()

                loss = v7_w * loss_v7

                if use_mc:
                    assert mc_p_t is not None and mc_val_t is not None
                    loss_mc = _compute_mc_ce_loss(logits, mc_p_t, mc_val_t)
                    loss = loss + mc_w * loss_mc
                    loss_mc_acc = loss_mc_acc + loss_mc.detach()

                if use_anchor:
                    assert anc_v7_t is not None and anc_m_t is not None
                    loss_anc = tp.compute_masked_anchor_ce_loss(logits[anc_start:], model.head, anc_v7_t, anc_m_t)
                    loss = loss + args.anchor_weight * loss_anc
                    loss_anc_acc = loss_anc_acc + loss_anc.detach()

                loss.backward()
                gn_t = torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                opt.step()

                global_step += 1
                ep_steps += 1
                tp.update_ema(
                    ema_model, model, args.ema_decay, global_step,
                    cold_start_ramp=(not init_loaded or reset_head),
                    update_bn_ema=(not freeze_trunk),
                )
                loss_v7_acc = loss_v7_acc + loss_v7.detach()
                gn_tensors.append(gn_t.detach())

                if (ep_steps % 100 == 0) and (not torch.isfinite(loss_v7_acc + loss_mc_acc + loss_diff_acc + loss_anc_acc).item()):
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
        loss_pdiff_val = float(loss_pdiff_acc.item()) / max(1, ep_steps)
        loss_anc_val = float(loss_anc_acc.item()) / max(1, ep_steps)
        if not (
            math.isfinite(loss_v7_val)
            and math.isfinite(loss_mc_val)
            and math.isfinite(loss_diff_val)
            and math.isfinite(loss_pdiff_val)
            and math.isfinite(loss_anc_val)
        ):
            raise RuntimeError(
                f"Non-finite epoch loss at ep={ep}: v7={loss_v7_val} mc={loss_mc_val} diff={loss_diff_val} pdiff={loss_pdiff_val} anc={loss_anc_val}"
            )
        gn_arr = torch.stack(gn_tensors).cpu().numpy().astype(np.float64) if gn_tensors else np.zeros(1)
        last_epoch = ep

        val_m = evaluate_validation(
            ema_model, fe, data, val_b_idx, val_d_idx,
            max_lines=eff_max_lines, device=device, max_batch=args.max_infer_batch, use_bf16=False,
            rem_horizon=eff_rem_horizon, has_seam=has_seam, input_speed=inp_spd, stationary=is_stat,
            pass_das=model_use_das, full_das_only=is_das_free_base,
        )
        if use_mc:
            val_m.update(
                evaluate_mc_validation(
                    ema_model, fe, data, val_mc_idx,
                    max_lines=eff_max_lines, device=device, max_batch=args.max_infer_batch,
                    use_bf16=False, rem_horizon=eff_rem_horizon,
                    stationary=is_stat, pass_das=model_use_das,
                )
            )
        if use_anchor and anchor_data is not None:
            val_m.update(
                evaluate_anchor_validation(
                    ema_model, fe, anchor_data, val_anc_idx,
                    max_lines=eff_max_lines, device=device, max_batch=args.max_infer_batch,
                    use_bf16=False, rem_horizon=eff_rem_horizon,
                    input_speed=inp_spd, stationary=is_stat,
                    pass_das=model_use_das,
                )
            )
        ood_by_line, ood_ok = _run_ood_gate(ema_model)
        ood_m = ood_by_line[f"L{ood_probe_lines[0]}"]
        ood_l0_m = ood_by_line["L0"]

        sel_metric = val_m["val_regret_mean"] if use_diff else val_m["val_v7_mae"]
        is_best = False
        if ood_ok and sel_metric < best_metric:
            best_metric = sel_metric
            best_epoch = ep
            best_saved = True
            is_best = True
            _save_student_ckpt(
                out_dir / "best_ema.pt", model, ema_model, args, global_step, ep,
                {"val": val_m, "ood": ood_m, "ood_L0": ood_l0_m, "ood_by_line": ood_by_line},
                rem_horizon=eff_rem_horizon, seam_ckpt=seam_ckpt_str, seam_max_teq=seam_max_teq,
                input_speed=inp_spd, stationary=is_stat, delta_das_ckpt=delta_das_ckpt_saved,
            )

        _save_student_ckpt(
            out_dir / "latest.pt", model, ema_model, args, global_step, ep,
            {"val": val_m, "ood": ood_m, "ood_L0": ood_l0_m, "ood_by_line": ood_by_line},
            rem_horizon=eff_rem_horizon, seam_ckpt=seam_ckpt_str, seam_max_teq=seam_max_teq,
            input_speed=inp_spd, stationary=is_stat, delta_das_ckpt=delta_das_ckpt_saved,
        )

        rec = {
            "epoch": ep,
            "opt_steps": global_step,
            "ep_sec": round(ep_sec, 1),
            "ms_per_opt": round(ms_opt, 2),
            "loss_v7": round(loss_v7_val, 4),
            "loss_mc": round(loss_mc_val, 4),
            "loss_diff": round(loss_diff_val, 4),
            "loss_pdiff": round(loss_pdiff_val, 4),
            "loss_anc": round(loss_anc_val, 4),
            "grad_norm_p95": round(float(np.percentile(gn_arr, 95)), 3),
            "grad_norm_max": round(float(gn_arr.max()), 3),
            "val": val_m,
            "ood": ood_m,
            "ood_L0": ood_l0_m,
            "ood_by_line": ood_by_line,
            "ood_gate_ok": ood_ok,
            "is_best": is_best,
        }
        history.append(rec)
        _write_summary()
        mc_tr_s = f" mc={rec['loss_mc']:.3f}" if use_mc else ""
        pdiff_tr_s = f" pdiff={rec['loss_pdiff']:.3f}" if use_pdiff else ""
        anc_tr_s = f" anc={rec['loss_anc']:.3f}" if use_anchor else ""
        mc_va_s = f" val_mc={val_m['val_mc_mae']:.4f}({val_m['val_mc_bias']:+.3f})" if "val_mc_mae" in val_m else ""
        anc_va_s = f" val_anc={val_m['val_anc_mae']:.4f}" if "val_anc_mae" in val_m else ""
        print(
            f"[distill ep={ep}/{num_epochs} step={global_step:,} {ep_sec:.1f}s ({ms_opt:.1f}ms/opt)] "
            f"v7={rec['loss_v7']:.3f}{mc_tr_s} diff={rec['loss_diff']:.3f}{pdiff_tr_s}{anc_tr_s} "
            f"gn95={rec['grad_norm_p95']:.2f}(max={rec['grad_norm_max']:.2f}) | "
            f"val_v7={val_m['val_v7_mae']:.4f} sib={val_m['val_sib_mae']:.4f} close_sib={val_m['val_close_sib_mae']:.4f} "
            f"top1={val_m['val_all_top1_pct']:.2f}% dis={val_m['val_dis_top1_pct']:.2f}% reg={val_m['val_regret_mean']:.5f}{mc_va_s}{anc_va_s} | "
            f"L0={ood_l0_m['empty']:.2f} {_fmt_ood_gate(ood_by_line, ood_ok)}"
            + (" *BEST*" if is_best else ""),
            flush=True,
        )
        if global_step >= total_steps:
            break

    if not best_saved:
        print(
            f"[distill] WARNING: 0/{last_epoch} epochs passed multi-line OOD gate; best_ema.pt was NOT saved.",
            flush=True,
        )

    if args.eval_games > 0 and (stop_check is None or not stop_check()):
        lib = tp.load_env_lib()
        eval_targets = [("latest", out_dir / "latest.pt")]

        for tag, ck_file in eval_targets:
            if stop_check is not None and stop_check():
                break
            if not ck_file.is_file():
                continue
            ck_ev = torch.load(ck_file, map_location="cpu", weights_only=False)
            ema_model.load_state_dict(ck_ev["ema_state_dict"])
            ema_model.eval()
            ev_m: Any = dd.FactorizedDasModel(ema_model, delta_das_net) if (is_das_free_base and delta_das_net is not None) else ema_model
            ev = tp.run_greedy_eval(
                lib, ev_m, fe,
                args.eval_games, eff_max_lines, args.eval_max_pieces, args.eval_seed,
                device, args.max_infer_batch, False,
                start_level=args.start_level, fixed_level=bool(args.fixed_level),
                base_lines=int(getattr(args, "base_lines", 0)),
                score_unit=score_unit, value_mode="next_piece", search_mode="1ply",
                seam_eval=seam_eval, rem_horizon=eff_rem_horizon,
                stop_check=stop_check,
                input_speed=inp_spd, stationary=is_stat,
            )
            if ev is None:
                break
            eval_summary[tag] = ev
            _write_summary()
            proxy_str = f" proxy={ev['mean_full_proxy']:,.0f}" if seam_eval is not None else ""
            print(
                f"[distill eval {tag} ({args.eval_games}g seed={args.eval_seed})] "
                f"mean={ev['mean_score']:,.0f} ± {ev['se_score']:,.0f}{proxy_str} med={ev['median_score']:,.0f} "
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
    p.add_argument("--model-size", type=str, required=True, choices=tp.VALID_MODEL_SIZES)
    p.add_argument("--init-ckpt", type=str, default="", help="Optional warm-start checkpoint path")
    p.add_argument(
        "--allow-cross-speed-init",
        action="store_true",
        help="Explicit opt-in to warm-start across DAS+QT speeds (das_qt <-> das_qt_rt18)",
    )
    p.add_argument(
        "--init-weights-kind",
        type=str,
        default="auto",
        choices=("auto", "ema", "online"),
        help="Which weight dict to load from --init-ckpt (auto=ema_state_dict else state_dict)",
    )
    p.add_argument("--arm-name", type=str, default="c0")
    p.add_argument("--target-well", type=int, default=0)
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
    p.add_argument("--max-lines", type=int, required=True)
    p.add_argument("--input-speed", type=str, default="10hz", choices=("10hz", "das_qt", "das_qt_rt18"))
    p.add_argument(
        "--das-encoding",
        type=str,
        default="scalar1",
        choices=list(tp.VALID_DAS_ENCODINGS) + ["none"],
        help="DAS global encoding for DAS+QT runs (none = DAS-free global_dim=6 V_full masking d<15; must match --init-ckpt when warm-starting)",
    )
    p.add_argument(
        "--delta-das-ckpt",
        type=str,
        default="",
        help="Optional frozen DeltaDasNet checkpoint for --eval-games > 0 when --das-encoding none on DAS+QT speeds",
    )
    p.add_argument("--stationary", action="store_true", help="Uncapped stationary regime (requires --fixed-level --base-lines 0 --max-lines 0)")
    p.add_argument("--hl-v-min", type=float, default=None, help="Override HL-Gauss lower bound (e.g. stationary L29 checkpoints)")
    p.add_argument("--hl-v-max", type=float, default=None, help="Override HL-Gauss upper bound (e.g. stationary L29 checkpoints)")
    p.add_argument("--rem-horizon", type=int, default=0, help="Remaining-lines feature horizon (0 -> max_lines; 230 for L18 full-game rem)")
    p.add_argument("--seam-ckpt", type=str, default="", help="Optional frozen continuation seam-payout checkpoint")
    p.add_argument("--eval-max-pieces", type=int, default=800)
    p.add_argument("--num-bins", type=int, required=True)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=0, help="If > 0, caps total optimizer steps")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--k-pad", type=int, default=5,
                   help="Padded candidates per decision for sibling-diff loss (must be >= harvest max_cands_per_decision, e.g. 6 with --extra-rand-prob/--include-burst-cand)")
    p.add_argument("--v7-weight", type=float, default=1.0, help="Loss weight on 7-head 2-ply Bellman HL-Gauss CE (default 1.0; set 0.0 for MC-only head calibration)")
    p.add_argument("--mc-weight", type=float, default=0.0, help="Loss weight on 1-head full-game realized MC HL-Gauss CE from b_mc_valid rows")
    p.add_argument("--mc-batch", type=int, default=0, help="MC boards reserved inside each batch_size step (required >0 with --mc-weight > 0)")
    p.add_argument("--reset-value-head", action="store_true", help="Reset loaded HL-Gauss head logits to exact zeros (requires --init-ckpt)")
    p.add_argument("--freeze-trunk", action="store_true", help="Freeze all non-head parameters and keep trunk BatchNorm frozen (requires --init-ckpt)")
    p.add_argument("--diff-weight", type=float, default=0.0)
    p.add_argument("--piece-diff-weight", type=float, default=0.0,
                   help="Optional per-piece sibling-diff Huber weight across all 7 next-piece heads (requires --diff-weight > 0)")
    p.add_argument("--diff-delta", type=float, default=0.05)
    p.add_argument("--anchor-npz", type=str, default="", help="Optional multi-rollout OOD anchor .npz from harvest_ood_anchor.py")
    p.add_argument("--anchor-batch", type=int, default=0, help="Anchor boards reserved inside each batch_size step (required >0 with --anchor-npz, e.g. 32)")
    p.add_argument("--anchor-weight", type=float, default=0.0, help="Loss weight on masked 7-head anchor HL-Gauss CE (required >0 with --anchor-npz, e.g. 0.25)")
    p.add_argument("--anchor-dead-only", action="store_true", help="Filter --anchor-npz strictly to scale-invariant dead (V == 0.0) heads")
    p.add_argument(
        "--allow-cross-speed-dead-anchor",
        action="store_true",
        help="Explicit opt-in to reuse a cross-speed DAS+QT dead-only (V == 0.0) anchor with --anchor-dead-only",
    )
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--lr-min", type=float, default=1.0e-5)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--max-infer-batch", type=int, default=6144)
    p.add_argument("--eval-games", type=int, default=500)
    p.add_argument("--eval-seed", type=int, default=91000000)
    p.add_argument("--seed", type=int, default=2026)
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

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    is_stat = bool(args.stationary)
    inp_spd = str(args.input_speed)
    use_das = tp.is_das_input_speed(inp_spd)
    eff_max_lines = 0 if is_stat else int(args.max_lines)
    eff_rem_horizon = 0 if is_stat else tp.resolve_rem_horizon(eff_max_lines, int(args.rem_horizon))
    input_paths = [harvest_p]
    dd_str = str(getattr(args, "delta_das_ckpt", "") or "").strip()
    if dd_str:
        input_paths.append(Path(dd_str).expanduser().resolve())
    seam_eval: tp.SeamPayoutEvaluator | None = None
    seam_max_teq = 0.0
    seam_ckpt_str = str(args.seam_ckpt).strip()
    if seam_ckpt_str:
        seam_p = Path(seam_ckpt_str).expanduser().resolve()
        input_paths.append(seam_p)
        fe_seam = tp.BoardFeatureExtractor().to(device)
        seam_eval = tp.SeamPayoutEvaluator(
            seam_p, fe_seam, device, max_batch=args.max_infer_batch, use_bf16=False
        )
        seam_eval.validate_caller_regime(
            args.start_level,
            bool(args.fixed_level),
            int(getattr(args, "base_lines", 0)),
            eff_max_lines,
            caller_input_speed=inp_spd,
            caller_use_das=use_das,
            caller_name="distill_2ply",
        )
        seam_max_teq = seam_eval.seam_max_teq_in_units(tp.score_unit_for_level(args.start_level))

    init_ck: dict[str, Any] | None = None
    init_skey = ""
    if args.init_ckpt:
        init_p = Path(args.init_ckpt).expanduser().resolve()
        if not init_p.is_file():
            raise FileNotFoundError(f"Init checkpoint not found: {init_p}")
        input_paths.append(init_p)
        init_ck = torch.load(init_p, map_location="cpu", weights_only=False)
        init_skey = validate_init_ckpt(init_ck, args, seam_max_teq=seam_max_teq)

    meta_p = harvest_p.with_suffix(".meta.json")
    if meta_p.is_file():
        validate_harvest_meta(
            json.loads(meta_p.read_text(encoding="utf-8")),
            args,
            seam_max_teq=seam_max_teq,
            seam_ckpt_path=seam_eval.ckpt_path if seam_eval is not None else None,
        )

    anchor_data: dict[str, np.ndarray] | None = None
    anc_str = str(args.anchor_npz or "").strip()
    if anc_str:
        anc_p = Path(anc_str).expanduser().resolve()
        if not anc_p.is_file():
            raise FileNotFoundError(f"Anchor file not found: {anc_p}")
        input_paths.append(anc_p)
        anc_meta_p = anc_p.with_suffix(".meta.json")
        if not anc_meta_p.is_file():
            raise FileNotFoundError(f"Anchor metadata not found: {anc_meta_p}")
        validate_anchor_meta(
            json.loads(anc_meta_p.read_text(encoding="utf-8")),
            args,
            seam_ckpt_path=seam_eval.ckpt_path if seam_eval is not None else None,
        )

    # Validate overwrite collisions & load harvest/anchor payloads BEFORE touching out_dir!
    _check_no_overwrite_collision(out_dir, input_paths, bool(args.overwrite))
    with np.load(harvest_p) as npz:
        data = {k: npz[k] for k in npz.files}
    if anc_str:
        with np.load(anc_p) as anpz:
            anchor_data = {k: anpz[k] for k in anpz.files}
        if bool(args.anchor_dead_only):
            anchor_data = filter_anchor_dead_only(anchor_data)
        if use_das and str(getattr(args, "das_encoding", "scalar1")) == "none":
            anchor_data = tp.filter_anchor_full_das(anchor_data)
    tp.check_or_clean_run_dir(out_dir, overwrite=bool(args.overwrite))
    out_dir.mkdir(parents=True, exist_ok=True)

    stop_signum = 0

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_signum
        stop_signum = signum
        signal.signal(signum, signal.SIG_DFL)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    print(
        f"[distill] run={args.run_name} model={args.model_size} spd={inp_spd} stat={is_stat} bs={args.batch_size} k_pad={args.k_pad} "
        f"ep={args.epochs}" + (f" max_steps={args.max_steps}" if args.max_steps > 0 else "") + " "
        f"v7_w={args.v7_weight}" + (f" mc_w={args.mc_weight}(b={args.mc_batch})" if args.mc_weight > 0.0 else "") + " "
        f"diff_w={args.diff_weight}(d={args.diff_delta}) "
        + ("reset_head=True " if bool(getattr(args, "reset_value_head", False)) else "")
        + ("freeze_trunk=True " if bool(getattr(args, "freeze_trunk", False)) else "")
        + (
            format_anchor_log(
                Path(anc_str).name, args.anchor_weight, args.anchor_batch, bool(args.anchor_dead_only), anchor_data
            )
            + " "
            if anc_str
            else ""
        )
        + f"lr={args.lr:.1e}->{args.lr_min:.1e} rem_h={eff_rem_horizon} "
        + (f"seam={seam_eval.ckpt_path.parent.name}/{seam_eval.ckpt_path.name} " if seam_eval is not None else "")
        + f"device={device}",
        flush=True,
    )
    summary = train_distill(
        data, args, out_dir, device,
        init_ck=init_ck, init_skey=init_skey, seam_eval=seam_eval,
        anchor_data=anchor_data,
        stop_check=lambda: stop_signum != 0,
    )
    if stop_signum != 0:
        print(f"[distill] Interrupted (signal {stop_signum}) — saved latest.pt & summary -> {out_dir}", flush=True)
        raise SystemExit(128 + stop_signum)
    print(f"[distill] Done in {summary['wall_sec']/60:.2f}m -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
