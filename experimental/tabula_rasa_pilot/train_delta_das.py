#!/usr/bin/env python3
"""Trains a standalone monotonic step-function `DeltaDasNet` from a 5, 10 vs 15 CRN anchor buffer.

Reads all regime metadata (`input_speed`, `max_lines`, `rem_horizon`, `start_level`, `fixed_level`,
`base_lines`, `stationary`, `seam_max_teq`) directly from the paired CRN `.meta.json` — nothing is
hardcoded to a specific model, level, or horizon.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_PILOT_DIR = Path(__file__).resolve().parent
if str(_PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(_PILOT_DIR))

import delta_das as dd  # noqa: E402
import harvest_crn_das_anchor as hcd  # noqa: E402
import train_pilot as tp  # noqa: E402

_HEIGHT_BANDS: tuple[tuple[str, int, int], ...] = (
    ("H[0,6)", 0, 5),
    ("H[6,10)", 6, 9),
    ("H[10,14)", 10, 13),
    ("H[14,20]", 14, 20),
)

_REQUIRED_BASE_CKPT_KEYS = (
    "model_size",
    "max_lines",
    "num_bins",
    "start_level",
    "fixed_level",
    "v_min",
    "v_max",
    "global_dim",
    "input_speed",
    "value_mode",
)


def _level_groups(level: np.ndarray, *, fixed_level: bool, stationary: bool) -> list[tuple[str, int, int]]:
    """Derives stratified level groups directly from dataset metadata and observed levels."""
    if fixed_level or stationary:
        lv_vals = np.unique(level)
        return [(f"L{int(lv)}", int(lv), int(lv)) for lv in lv_vals]
    uniq = sorted(int(v) for v in np.unique(level))
    if not uniq:
        return []
    lo = uniq[0]
    hi = uniq[-1]
    if lo == hi:
        return [(f"L{lo}", lo, lo)]
    hi_lo = lo + 1
    hi_label = f"L{hi_lo}" if hi_lo == hi else f"L{hi_lo}-{hi}"
    return [(f"L{lo}", lo, lo), (hi_label, hi_lo, hi)]


def build_base_tensors(z: np.lib.npyio.NpzFile) -> dict[str, np.ndarray]:
    """Vectorized packing of CRN `(b_das in {5, 10})` rows into base-aligned `(N_base, 7)` targets.

    Supports sparse/non-contiguous `base_idx`, validates exact pair consistency across `d=5`/`d=10`,
    validates shapes and mask values, and zeros out masked entries before checking finiteness so
    masked-out NaNs cannot poison gradients.
    """
    b_rows = tp.checked_int_array(z["b_rows"], np.uint16, "crn.b_rows")
    b_lines = tp.checked_int_array(z["b_lines"], np.int32, "crn.b_lines")
    b_level = tp.checked_int_array(z["b_level"], np.int32, "crn.b_level")
    b_das = tp.checked_int_array(z["b_das"], np.uint8, "crn.b_das")
    b_mask = tp.checked_int_array(z["b_v7_mask"], np.uint8, "crn.b_v7_mask")
    b_v7 = np.asarray(z["b_v7"], dtype=np.float32)
    d_ref = np.asarray(z["d_ref_v7"], dtype=np.float32)
    base_idx = tp.checked_int_array(z["base_idx"], np.int32, "crn.base_idx")

    n = int(b_rows.shape[0])
    if n == 0:
        raise ValueError("CRN anchor dataset is empty")
    if b_rows.shape != (n, tp.BOARD_ROWS):
        raise ValueError(f"crn.b_rows shape {b_rows.shape} != ({n}, {tp.BOARD_ROWS})")
    for name, arr in (("b_lines", b_lines), ("b_level", b_level), ("b_das", b_das), ("base_idx", base_idx)):
        if arr.shape != (n,):
            raise ValueError(f"crn.{name} shape {arr.shape} != ({n},)")
    for name, arr in (("b_v7", b_v7), ("d_ref_v7", d_ref), ("b_v7_mask", b_mask)):
        if arr.shape != (n, tp.NUM_PIECES):
            raise ValueError(f"crn.{name} shape {arr.shape} != ({n}, {tp.NUM_PIECES})")
    if not bool(np.all((b_mask == 0) | (b_mask == 1))):
        raise ValueError("crn.b_v7_mask must contain only {0, 1}")
    if int(base_idx.min()) < 0:
        raise ValueError(f"crn.base_idx contains negative index {int(base_idx.min())}")
    if not bool(np.all((b_das == 5) | (b_das == 10))):
        bad = sorted(int(v) for v in np.unique(b_das[(b_das != 5) & (b_das != 10)]))
        raise ValueError(f"Unexpected b_das values {bad} (expected only [5, 10] for three-bucket DeltaDasNet)")

    uniq_bi, inv = np.unique(base_idx, return_inverse=True)
    n_base = int(uniq_bi.size)
    sel10 = b_das == 10
    sel5 = b_das == 5
    cnt10 = np.bincount(inv[sel10], minlength=n_base)
    cnt5 = np.bincount(inv[sel5], minlength=n_base)
    if not bool(np.all(cnt10 == 1) and np.all(cnt5 == 1)):
        raise ValueError("Every base_idx must have exactly one d=5 row and one d=10 row")

    ord10 = np.empty(n_base, dtype=np.int32)
    ord5 = np.empty(n_base, dtype=np.int32)
    ord10[inv[sel10]] = np.flatnonzero(sel10)
    ord5[inv[sel5]] = np.flatnonzero(sel5)

    # Cross-row pair consistency check.
    if not (
        bool(np.array_equal(b_rows[ord10], b_rows[ord5]))
        and bool(np.array_equal(b_lines[ord10], b_lines[ord5]))
        and bool(np.array_equal(b_level[ord10], b_level[ord5]))
    ):
        raise ValueError("Paired d=5 and d=10 rows disagree on b_rows, b_lines, or b_level")
    ref10 = d_ref[ord10]
    ref5 = d_ref[ord5]
    if not (bool(np.all(np.isfinite(ref10))) and bool(np.all(np.isfinite(ref5)))):
        raise ValueError("crn.d_ref_v7 contains non-finite values")
    if not bool(np.allclose(ref10, ref5, atol=1e-5, rtol=1e-5)):
        raise ValueError("Paired d=5 and d=10 rows disagree on d_ref_v7")

    m10_u8 = b_mask[ord10]
    m5_u8 = b_mask[ord5]
    v10 = b_v7[ord10]
    v5 = b_v7[ord5]
    if not (bool(np.all(np.isfinite(v10[m10_u8 == 1]))) and bool(np.all(np.isfinite(v5[m5_u8 == 1])))):
        raise ValueError("crn.b_v7 contains non-finite values on observed (mask==1) entries")

    # Zero masked entries before subtraction so masked NaNs never poison loss.
    v10_safe = np.where(m10_u8 == 1, v10, 0.0)
    v5_safe = np.where(m5_u8 == 1, v5, 0.0)
    y10 = np.where(m10_u8 == 1, np.maximum(ref10 - v10_safe, 0.0), 0.0).astype(np.float32)
    y5 = np.where(m5_u8 == 1, np.maximum(ref5 - v5_safe, 0.0), 0.0).astype(np.float32)
    rows = b_rows[ord10]
    return {
        "rows": rows,
        "lines": b_lines[ord10],
        "level": b_level[ord10],
        "v_ref": ref10,
        "y10": y10,
        "y5": y5,
        "m10": m10_u8.astype(np.float32),
        "m5": m5_u8.astype(np.float32),
        "max_h": hcd.board_max_height(rows),
    }


def stratified_base_split(
    level: np.ndarray,
    max_h: np.ndarray,
    *,
    fixed_level: bool,
    stationary: bool,
    val_frac: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Splits base board indices disjointly, stratified by observed `(level_group, height_band)`."""
    if not (0.0 < val_frac < 0.5):
        raise ValueError(f"--val-frac must lie in (0, 0.5), got {val_frac}")
    rng = np.random.default_rng(seed)
    tr_idx: list[np.ndarray] = []
    va_idx: list[np.ndarray] = []
    for _, lv_lo, lv_hi in _level_groups(level, fixed_level=fixed_level, stationary=stationary):
        for _, h_lo, h_hi in _HEIGHT_BANDS:
            cell = np.flatnonzero((level >= lv_lo) & (level <= lv_hi) & (max_h >= h_lo) & (max_h <= h_hi))
            if cell.size == 0:
                continue
            rng.shuffle(cell)
            if cell.size == 1:
                tr_idx.append(cell)
                continue
            n_val = max(1, min(cell.size - 1, int(round(cell.size * val_frac))))
            va_idx.append(cell[:n_val])
            tr_idx.append(cell[n_val:])
    if not tr_idx or not va_idx:
        raise ValueError("Dataset too small to form non-empty stratified train and val splits")
    return np.sort(np.concatenate(tr_idx)), np.sort(np.concatenate(va_idx))


def _compute_loss_elem(pred: torch.Tensor, target: torch.Tensor, loss_kind: str, huber_beta: float) -> torch.Tensor:
    if loss_kind == "mse":
        return (pred - target) ** 2
    if loss_kind == "huber":
        return F.smooth_l1_loss(pred, target, beta=huber_beta, reduction="none")
    raise ValueError(f"Unsupported loss={loss_kind!r} (expected 'mse' or 'huber')")


def compute_metrics(
    pred: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray,
    level: np.ndarray,
    max_h: np.ndarray,
    *,
    fixed_level: bool,
    stationary: bool,
) -> dict[str, Any]:
    obs = mask > 0.5
    if not bool(np.any(obs)):
        raise ValueError("Cannot compute metrics with zero observed heads")
    diff = pred - truth
    zero_obs = obs & (truth == 0.0)
    res: dict[str, Any] = {
        "overall_mae": float(np.abs(diff[obs]).mean()),
        "overall_rmse": float(np.sqrt(np.mean(diff[obs] ** 2))),
        "overall_bias": float(diff[obs].mean()),
        "overall_pred_mean": float(pred[obs].mean()),
        "overall_truth_mean": float(truth[obs].mean()),
        "pct_inv_lt_neg02": float(100.0 * (pred[obs] < -0.02).mean()),
        "pct_fp_gt_p02_on_zero": float(100.0 * (pred[zero_obs] > 0.02).mean()) if np.any(zero_obs) else 0.0,
        "cells": {},
    }
    for lv_name, lv_lo, lv_hi in _level_groups(level, fixed_level=fixed_level, stationary=stationary):
        for h_name, h_lo, h_hi in _HEIGHT_BANDS:
            sel = (level >= lv_lo) & (level <= lv_hi) & (max_h >= h_lo) & (max_h <= h_hi)
            m_cell = obs & sel[:, None]
            if not np.any(m_cell):
                continue
            z_cell = m_cell & (truth == 0.0)
            res["cells"][f"{lv_name}_{h_name}"] = {
                "n_bases": int(sel.sum()),
                "mae": float(np.abs(diff[m_cell]).mean()),
                "rmse": float(np.sqrt(np.mean(diff[m_cell] ** 2))),
                "bias": float(diff[m_cell].mean()),
                "pred_mean": float(pred[m_cell].mean()),
                "truth_mean": float(truth[m_cell].mean()),
                "pct_inv_lt_neg02": float(100.0 * (pred[m_cell] < -0.02).mean()),
                "pct_fp_gt_p02_on_zero": float(100.0 * (pred[z_cell] > 0.02).mean()) if np.any(z_cell) else 0.0,
            }
    return res


def _load_base_ckpt_for_compare(path: Path, meta: dict[str, Any], device: torch.device) -> tuple[nn.Module, str]:
    if not path.is_file():
        raise FileNotFoundError(f"--compare-base-ckpt not found: {path}")
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    missing = [k for k in _REQUIRED_BASE_CKPT_KEYS if k not in ck or ck[k] is None]
    if missing:
        raise ValueError(f"--compare-base-ckpt {path} missing required keys: {missing}")
    if str(ck["value_mode"]) != "next_piece":
        raise ValueError(f"--compare-base-ckpt {path} value_mode must be 'next_piece', got {ck['value_mode']!r}")
    gd = int(ck["global_dim"])
    das_enc = tp.das_encoding_for_global_dim(gd)
    if das_enc == "none":
        raise ValueError(f"--compare-base-ckpt {path} has no embedded DAS globals (global_dim={gd})")
    if ck.get("ema_state_dict") is not None:
        sd = ck["ema_state_dict"]
    elif ck.get("state_dict") is not None:
        sd = ck["state_dict"]
    else:
        raise ValueError(f"--compare-base-ckpt {path} has neither 'ema_state_dict' nor 'state_dict'")

    base_meta = {
        "input_speed": str(ck["input_speed"]),
        "max_lines": int(ck["max_lines"]),
        "rem_horizon": tp.resolve_rem_horizon(int(ck["max_lines"]), ck.get("rem_horizon")),
        "start_level": int(ck["start_level"]),
        "fixed_level": bool(ck["fixed_level"]),
        "base_lines": int(ck.get("base_lines", 0)),
        "stationary": bool(ck.get("stationary", False)),
        "seam_max_teq": ck.get("seam_max_teq"),
    }
    dd.validate_delta_das_compatibility(
        base_meta,
        {
            "buckets": list(dd.DELTA_DAS_BUCKETS),
            "input_speed": str(meta["input_speed"]),
            "max_lines": int(meta["max_lines"]),
            "rem_horizon": int(meta["rem_horizon"]),
            "start_level": int(meta["start_level"]),
            "fixed_level": bool(meta["fixed_level"]),
            "base_lines": int(meta["base_lines"]),
            "stationary": bool(meta["stationary"]),
            "seam_max_teq": meta.get("seam_max_teq"),
        },
    )
    m = tp.build_tabula_rasa_model(
        str(ck["model_size"]),
        int(ck["max_lines"]),
        int(ck["num_bins"]),
        start_level=int(ck["start_level"]),
        fixed_level=bool(ck["fixed_level"]),
        base_lines=int(ck.get("base_lines", 0)),
        value_mode=str(ck["value_mode"]),
        seam_max_teq=float(ck.get("seam_max_teq") or 0.0),
        stationary=bool(ck.get("stationary", False)),
        hl_v_min=float(ck["v_min"]),
        hl_v_max=float(ck["v_max"]),
        use_das_globals=True,
        das_encoding=das_enc,
    ).to(device)
    tp.validate_hlgauss_edges_match(
        sd, float(m.head.v_min), float(m.head.v_max), str(path)
    )
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m, das_enc


def _predict_val_batched(
    net: dd.DeltaDasNet,
    fe: tp.BoardFeatureExtractor,
    data: dict[str, np.ndarray],
    va_idx: np.ndarray,
    *,
    max_lines: int,
    rem_horizon: int | None,
    stationary: bool,
    device: torch.device,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    n_val = int(va_idx.size)
    vp10 = np.empty((n_val, tp.NUM_PIECES), dtype=np.float32)
    vp5 = np.empty((n_val, tp.NUM_PIECES), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_val, chunk_size):
            e = min(n_val, s + chunk_size)
            sub = va_idx[s:e]
            pl, gl = tp.build_raw_inputs(
                fe, data["rows"][sub], data["lines"][sub], data["level"][sub],
                max_lines, device, rem_horizon=rem_horizon, stationary=stationary, use_das_globals=False,
            )
            p10, p5 = net.forward_penalties(pl, gl)
            vp10[s:e] = p10.cpu().numpy()
            vp5[s:e] = p5.cpu().numpy()
    return vp10, vp5


def _print_metrics(label: str, n_val: int, net_m: dict[str, Any], base_m: dict[str, Any] | None) -> None:
    print(f"\n=== HELD-OUT VAL ({n_val} bases) — {label} ===")
    print(
        f"  DeltaDasNet: MAE={net_m['overall_mae']:.4f} RMSE={net_m['overall_rmse']:.4f} "
        f"bias={net_m['overall_bias']:+.4f} pred={net_m['overall_pred_mean']:.4f} "
        f"truth={net_m['overall_truth_mean']:.4f} "
        f"inv(<-.02)={net_m['pct_inv_lt_neg02']:.1f}% FP(>.02|0)={net_m['pct_fp_gt_p02_on_zero']:.1f}%"
    )
    if base_m is not None:
        print(
            f"  Raw Base   : MAE={base_m['overall_mae']:.4f} RMSE={base_m['overall_rmse']:.4f} "
            f"bias={base_m['overall_bias']:+.4f} pred={base_m['overall_pred_mean']:.4f} "
            f"truth={base_m['overall_truth_mean']:.4f} "
            f"inv(<-.02)={base_m['pct_inv_lt_neg02']:.1f}% FP(>.02|0)={base_m['pct_fp_gt_p02_on_zero']:.1f}%"
        )
    for cell_key, a in net_m["cells"].items():
        line = (
            f"  {cell_key:16s} truth={a['truth_mean']:7.4f} | "
            f"net={a['pred_mean']:7.4f} MAE={a['mae']:7.4f} RMSE={a['rmse']:7.4f} "
            f"inv={a['pct_inv_lt_neg02']:4.1f}% FP={a['pct_fp_gt_p02_on_zero']:4.1f}%"
        )
        if base_m is not None and cell_key in base_m["cells"]:
            b = base_m["cells"][cell_key]
            line += (
                f" | base={b['pred_mean']:7.4f} MAE={b['mae']:7.4f} "
                f"inv={b['pct_inv_lt_neg02']:4.1f}% FP={b['pct_fp_gt_p02_on_zero']:4.1f}%"
            )
        print(line)


def _atomic_torch_save(payload: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.stem}.", suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, str(out_path))
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a standalone monotonic step-function DeltaDasNet.")
    p.add_argument("--crn-npz", required=True, help="CRN anchor .npz harvested with --test-das 5,10 --ref-das 15")
    p.add_argument("--out-path", required=True, help="Output .pt checkpoint path (also writes paired .meta.json)")
    p.add_argument("--size", choices=dd.DELTA_DAS_SIZES, default="xs2")
    p.add_argument("--loss", choices=("mse", "huber"), default="mse")
    p.add_argument("--huber-beta", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=4.0, help="Softplus sharpness for non-negative increments")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=2e-2)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=20261233)
    p.add_argument("--device", default="auto", help="'auto', 'mps', 'cuda', or 'cpu'")
    p.add_argument("--compare-base-ckpt", default="", help="Optional raw embedded-DAS base checkpoint for val diff")
    p.add_argument("--overwrite", action="store_true")
    return p


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs <= 0 or args.batch_size <= 1:
        raise ValueError(f"--epochs must be > 0 and --batch-size must be >= 2, got {args.epochs}, {args.batch_size}")
    for name, val in (("lr", args.lr), ("wd", args.wd), ("beta", args.beta), ("huber-beta", args.huber_beta)):
        if not math.isfinite(float(val)):
            raise ValueError(f"--{name} must be finite, got {val!r}")
    if args.lr <= 0.0 or args.wd < 0.0 or args.beta <= 0.0 or args.huber_beta <= 0.0:
        raise ValueError("lr, beta, huber-beta must be > 0 and wd must be >= 0")
    if not (0.0 < args.val_frac < 0.5):
        raise ValueError(f"--val-frac must lie in (0, 0.5), got {args.val_frac}")


def _resolve_device(spec: str) -> torch.device:
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    validate_args(args)
    t0 = time.time()

    crn_path = Path(args.crn_npz)
    if crn_path.suffix != ".npz":
        raise ValueError(f"--crn-npz must end with '.npz', got {crn_path}")
    out_path = Path(args.out_path)
    if out_path.suffix != ".pt":
        raise ValueError(f"--out-path must end with '.pt', got {out_path}")
    meta_path = crn_path.with_suffix(".meta.json")
    out_meta_path = out_path.with_suffix(".meta.json")

    if crn_path.is_dir() or not crn_path.is_file():
        raise FileNotFoundError(f"CRN anchor .npz not found: {crn_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Paired CRN anchor .meta.json not found: {meta_path}")
    if out_path.resolve() == crn_path.resolve() or out_meta_path.resolve() == meta_path.resolve():
        raise ValueError("--out-path must not collide with --crn-npz or its .meta.json")
    if out_path.is_dir() or out_meta_path.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {out_path}")
    if not args.overwrite:
        for p in (out_path, out_meta_path):
            if p.exists():
                raise FileExistsError(f"Output already exists (pass --overwrite to replace): {p}")

    meta = json.loads(meta_path.read_text())
    if meta.get("kind") != "crn_paired_das_option2a":
        raise ValueError(f"Expected kind='crn_paired_das_option2a', got {meta.get('kind')!r}")
    ref_das = meta.get("ref_das")
    if meta.get("test_das") != [5, 10] or ref_das is None or int(ref_das) != 15:
        raise ValueError(
            f"Three-bucket DeltaDasNet requires test_das=[5, 10] and ref_das=15, "
            f"got test_das={meta.get('test_das')}, ref_das={ref_das!r}"
        )
    input_speed = str(meta["input_speed"])
    if not tp.is_das_input_speed(input_speed):
        raise ValueError(f"Unsupported non-DAS input_speed={input_speed!r} in {meta_path}")
    stationary = bool(meta["stationary"])
    fixed_level = bool(meta["fixed_level"])
    max_lines = int(meta["max_lines"])
    rem_horizon = int(meta["rem_horizon"])
    start_level = int(meta["start_level"])
    base_lines = int(meta["base_lines"])
    if stationary and (max_lines != 0 or rem_horizon != 0 or not fixed_level or base_lines != 0):
        raise ValueError(
            f"Invalid stationary metadata: max_lines={max_lines}, rem_horizon={rem_horizon}, "
            f"fixed_level={fixed_level}, base_lines={base_lines}"
        )
    if (not stationary) and (max_lines <= 0 or rem_horizon < max_lines):
        raise ValueError(
            f"Invalid non-stationary metadata: max_lines={max_lines}, rem_horizon={rem_horizon}"
        )

    with np.load(crn_path, allow_pickle=False) as z:
        data = build_base_tensors(z)
    if stationary and not bool(np.all(data["lines"] == 0)):
        raise ValueError("Stationary CRN anchor must have lines == 0 for all boards")

    tr_idx, va_idx = stratified_base_split(
        data["level"],
        data["max_h"],
        fixed_level=fixed_level,
        stationary=stationary,
        val_frac=float(args.val_frac),
        seed=int(args.seed),
    )
    if tr_idx.size < 2:
        raise ValueError(f"Need at least 2 training bases for BatchNorm2d, got {tr_idx.size}")

    torch.manual_seed(int(args.seed))
    np_rng = np.random.default_rng(int(args.seed))
    device = _resolve_device(str(args.device))
    fe = tp.BoardFeatureExtractor().to(device)
    net = dd.DeltaDasNet(size=str(args.size), beta=float(args.beta)).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    eff_rem_h: int | None = None if stationary else rem_horizon

    print(
        f"[delta_das] crn={crn_path.name} speed={input_speed} max_lines={max_lines} rem_h={rem_horizon} "
        f"start_lv={start_level} fixed={fixed_level} stat={stationary} | "
        f"train={tr_idx.size} val={va_idx.size} | size={args.size} ({n_params:,} params) "
        f"loss={args.loss} ep={args.epochs} device={device}",
        flush=True,
    )

    # Keep raw uint16 rows on host and extract (B, 3, 20, 10) per batch so memory stays flat at 200k+ bases.
    y10_val = data["y10"][va_idx]
    y5_val = data["y5"][va_idx]
    m10_val = data["m10"][va_idx]
    m5_val = data["m5"][va_idx]
    m10_val_den = max(1.0, float(m10_val.sum()))
    m5_val_den = max(1.0, float(m5_val.sum()))

    opt = torch.optim.AdamW(net.parameters(), lr=float(args.lr), weight_decay=float(args.wd))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(args.epochs), eta_min=float(args.lr) * 0.03)
    log_step = max(1, int(args.epochs) // 6)
    log_eps = {1, int(args.epochs)} | set(range(log_step, int(args.epochs) + 1, log_step))

    vp10_np: np.ndarray | None = None
    vp5_np: np.ndarray | None = None
    for ep in range(1, int(args.epochs) + 1):
        net.train()
        perm = tr_idx[np_rng.permutation(tr_idx.size)]
        ep_loss_t = torch.zeros((), dtype=torch.float32, device=device)
        n_steps = 0
        for s in range(0, tr_idx.size, int(args.batch_size)):
            b_idx = perm[s : s + int(args.batch_size)]
            if b_idx.size == 1:
                continue  # BatchNorm2d requires batch size >= 2 in train mode.
            pl, gl = tp.build_raw_inputs(
                fe, data["rows"][b_idx], data["lines"][b_idx], data["level"][b_idx],
                max_lines, device, rem_horizon=eff_rem_h, stationary=stationary, use_das_globals=False,
            )
            by10 = torch.from_numpy(data["y10"][b_idx]).to(device)
            by5 = torch.from_numpy(data["y5"][b_idx]).to(device)
            bm10 = torch.from_numpy(data["m10"][b_idx]).to(device)
            bm5 = torch.from_numpy(data["m5"][b_idx]).to(device)

            opt.zero_grad(set_to_none=True)
            p10, p5 = net.forward_penalties(pl, gl)
            l10 = (_compute_loss_elem(p10, by10, args.loss, args.huber_beta) * bm10).sum() / bm10.sum().clamp_min(1.0)
            l5 = (_compute_loss_elem(p5, by5, args.loss, args.huber_beta) * bm5).sum() / bm5.sum().clamp_min(1.0)
            loss = l10 + l5
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            ep_loss_t = ep_loss_t + loss.detach()
            n_steps += 1
        sched.step()
        if ep in log_eps:
            vp10_np, vp5_np = _predict_val_batched(
                net, fe, data, va_idx, max_lines=max_lines, rem_horizon=eff_rem_h, stationary=stationary, device=device
            )
            vmae10 = float((np.abs(vp10_np - y10_val) * m10_val).sum() / m10_val_den)
            vmae5 = float((np.abs(vp5_np - y5_val) * m5_val).sum() / m5_val_den)
            vrmse10 = float(np.sqrt((((vp10_np - y10_val) ** 2) * m10_val).sum() / m10_val_den))
            vrmse5 = float(np.sqrt((((vp5_np - y5_val) ** 2) * m5_val).sum() / m5_val_den))
            print(
                f"  ep={ep:3d}/{args.epochs} tr={float(ep_loss_t.item()) / max(1, n_steps):.4f} "
                f"val_mae={vmae10:.4f}/{vmae5:.4f} val_rmse={vrmse10:.4f}/{vrmse5:.4f} "
                f"lr={sched.get_last_lr()[0]:.2e}",
                flush=True,
            )

    assert vp10_np is not None and vp5_np is not None
    if not (bool(np.all(np.isfinite(vp10_np))) and bool(np.all(np.isfinite(vp5_np)))):
        raise RuntimeError("Non-finite predictions detected on validation split")
    if not (bool(np.all(vp10_np >= 0.0)) and bool(np.all(vp5_np >= vp10_np - 1e-6))):
        raise RuntimeError("Monotonicity invariant violated on validation predictions")

    base_m10: dict[str, Any] | None = None
    base_m5: dict[str, Any] | None = None
    if args.compare_base_ckpt:
        base_model, _ = _load_base_ckpt_for_compare(Path(args.compare_base_ckpt), meta, device)
        v_max_f = float(base_model.head.v_max)
        r_va, l_va, lv_va = data["rows"][va_idx], data["lines"][va_idx], data["level"][va_idx]
        vr = np.clip(
            tp.infer_all7_values(
                base_model, fe, r_va, l_va, lv_va, max_lines, device, 1024, False,
                rem_horizon=eff_rem_h, stationary=stationary,
                das_u8=np.full(va_idx.size, 15, dtype=np.uint8),
            ),
            0.0, v_max_f,
        )
        v10 = np.clip(
            tp.infer_all7_values(
                base_model, fe, r_va, l_va, lv_va, max_lines, device, 1024, False,
                rem_horizon=eff_rem_h, stationary=stationary,
                das_u8=np.full(va_idx.size, 10, dtype=np.uint8),
            ),
            0.0, v_max_f,
        )
        v5 = np.clip(
            tp.infer_all7_values(
                base_model, fe, r_va, l_va, lv_va, max_lines, device, 1024, False,
                rem_horizon=eff_rem_h, stationary=stationary,
                das_u8=np.full(va_idx.size, 5, dtype=np.uint8),
            ),
            0.0, v_max_f,
        )
        base_m10 = compute_metrics(vr - v10, y10_val, m10_val, lv_va, data["max_h"][va_idx], fixed_level=fixed_level, stationary=stationary)
        base_m5 = compute_metrics(vr - v5, y5_val, m5_val, lv_va, data["max_h"][va_idx], fixed_level=fixed_level, stationary=stationary)

    m_net_10 = compute_metrics(vp10_np, y10_val, m10_val, data["level"][va_idx], data["max_h"][va_idx], fixed_level=fixed_level, stationary=stationary)
    m_net_5 = compute_metrics(vp5_np, y5_val, m5_val, data["level"][va_idx], data["max_h"][va_idx], fixed_level=fixed_level, stationary=stationary)
    _print_metrics("d=10 (bucket [10..14])", int(va_idx.size), m_net_10, base_m10)
    _print_metrics("d=5  (bucket [0..9])", int(va_idx.size), m_net_5, base_m5)

    ckpt_payload: dict[str, Any] = {
        "state_dict": net.state_dict(),
        "size": str(args.size),
        "beta": float(args.beta),
        "loss": str(args.loss),
        "huber_beta": float(args.huber_beta) if args.loss == "huber" else None,
        "buckets": list(dd.DELTA_DAS_BUCKETS),
        "floor_rule": dd.DELTA_DAS_FLOOR_RULE,
        "input_speed": input_speed,
        "max_lines": max_lines,
        "rem_horizon": rem_horizon,
        "start_level": start_level,
        "fixed_level": fixed_level,
        "base_lines": base_lines,
        "stationary": stationary,
        "seam_max_teq": meta.get("seam_max_teq"),
        "crn_npz": str(crn_path),
        "crn_teacher_ckpt": str(meta.get("ckpt", "")),
        "n_params": n_params,
        "train_bases": int(tr_idx.size),
        "val_bases": int(va_idx.size),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "wd": float(args.wd),
        "val_frac": float(args.val_frac),
        "seed": int(args.seed),
        "device": str(device),
        "compare_base_ckpt": str(args.compare_base_ckpt),
    }
    _atomic_torch_save(ckpt_payload, out_path)
    summary: dict[str, Any] = {k: v for k, v in ckpt_payload.items() if k != "state_dict"}
    summary["wall_sec"] = time.time() - t0
    summary["val_d10"] = {"net": m_net_10, "raw_base": base_m10}
    summary["val_d5"] = {"net": m_net_5, "raw_base": base_m5}
    tp.atomic_json_save(summary, out_meta_path)
    print(f"\n[delta_das] Saved {out_path} & {out_meta_path} in {summary['wall_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
