#!/usr/bin/env python3
"""
Train speed-conditioned linear rollout policy (SRFP0001) across max5TapHeight in {6, 10, 14}.

Optimizes 3 anchor weight vectors W in R^{3 x 56} via ListNet KL loss against 2-ply teacher
Q-rankings, with smoothness regularization on W[1] vs 0.5 * (W[0] + W[2]) for intermediate speeds
(max5 = 8, 12). Evaluates held-out Top-1 and Mean Q-Regret apples-to-apples against production
C++ fastEval (no oracle terminal overrides) and verifies exact C++ <-> PyTorch parity across
all 5 speeds (including interpolated max5 = 8 and max5 = 12).
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_leaf_value import (
    ANCHOR_META,
    OOD_REGIMES,
    RingCursor,
    build_dec_batch_indices,
    listnet_kl_loss_vectorized,
    read_dec_bin,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FP_LIB_PATH = REPO_ROOT / "build" / "py_dylibs" / "libfast_policy.dylib"
FP_DIM = 56
NUM_ANCHORS = 3


def load_fp_lib() -> ctypes.CDLL:
    if not FP_LIB_PATH.is_file():
        raise FileNotFoundError(f"Missing {FP_LIB_PATH}; compile fast_policy_lib.cpp first.")
    lib = ctypes.CDLL(str(FP_LIB_PATH))
    lib.fast_policy_get_dim.argtypes = []
    lib.fast_policy_get_dim.restype = ctypes.c_int
    if lib.fast_policy_get_dim() != FP_DIM:
        raise RuntimeError(f"Feature dim mismatch: C++={lib.fast_policy_get_dim()} vs Py={FP_DIM}")

    lib.fast_policy_get_regime_info.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.fast_policy_get_regime_info.restype = ctypes.c_int
    for rid, expected_m5, label in OOD_REGIMES:
        m5 = ctypes.c_int()
        m4 = ctypes.c_int()
        if lib.fast_policy_get_regime_info(rid, ctypes.byref(m5), ctypes.byref(m4)) != 0:
            raise RuntimeError(f"fast_policy_get_regime_info failed for rid={rid}")
        if m5.value != expected_m5:
            raise RuntimeError(f"Regime {label} max5 mismatch: C++={m5.value} vs Py={expected_m5}")

    lib.fast_policy_extract_batch.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.fast_policy_extract_batch.restype = ctypes.c_int

    lib.fast_policy_eval_srfp_batch.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.fast_policy_eval_srfp_batch.restype = ctypes.c_int

    lib.prod_fasteval_score_decisions.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.prod_fasteval_score_decisions.restype = ctypes.c_int
    return lib


def extract_fp_features(lib: ctypes.CDLL, rows: np.ndarray, lc: np.ndarray, regime_id: int) -> np.ndarray:
    rows_c = np.ascontiguousarray(rows, dtype=np.uint16)
    lc_c = np.ascontiguousarray(lc, dtype=np.uint8)
    if rows_c.ndim != 2 or rows_c.shape[1] != 20:
        raise ValueError(f"Expected rows shape (N, 20), got {rows_c.shape}")
    if lc_c.ndim != 1 or lc_c.shape[0] != rows_c.shape[0]:
        raise ValueError(f"Expected lc shape ({rows_c.shape[0]},), got {lc_c.shape}")
    n = rows_c.shape[0]
    if n > 0x7FFFFFFF:
        raise ValueError(f"Batch size exceeds int32 max: {n}")
    if n == 0:
        return np.empty((0, FP_DIM), dtype=np.float32)
    out = np.empty((n, FP_DIM), dtype=np.float32)
    ret = lib.fast_policy_extract_batch(
        n,
        rows_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        lc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        regime_id,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if ret != 0:
        raise RuntimeError(f"fast_policy_extract_batch failed (code={ret})")
    return out


def score_prod_fasteval(lib: ctypes.CDLL, metas: np.ndarray, cands: np.ndarray, regime_id: int) -> np.ndarray:
    n_dec = len(metas)
    n_cands = len(cands)
    if n_dec > 0x7FFFFFFF or n_cands > 0x7FFFFFFF:
        raise ValueError("Decision or candidate count exceeds int32 max")
    offs = np.ascontiguousarray(metas["candOffset"], dtype=np.int32)
    cnts = np.ascontiguousarray(metas["candCount"], dtype=np.uint16)
    strata = np.ascontiguousarray(metas["stratum"], dtype=np.uint8)
    cand_rows = np.ascontiguousarray(cands["rows"], dtype=np.uint16)
    cand_lc = np.ascontiguousarray(cands["lc"], dtype=np.uint8)
    out = np.empty(n_cands, dtype=np.float32)
    ret = lib.prod_fasteval_score_decisions(
        n_dec,
        n_cands,
        offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        strata.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cand_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        cand_lc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        regime_id,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if ret != 0:
        raise RuntimeError(f"prod_fasteval_score_decisions failed (code={ret})")
    return out


def eval_ranking(metas: np.ndarray, q_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    if not np.isfinite(scores).all():
        raise RuntimeError("Non-finite scores passed to eval_ranking")
    hits = 0
    reg_sum = 0.0
    for m in metas:
        o0 = int(m["candOffset"])
        o1 = o0 + int(m["candCount"])
        best_pred = o0 + int(np.argmax(scores[o0:o1]))
        best_true = float(q_true[o0:o1].max())
        reg = max(0.0, best_true - float(q_true[best_pred]))
        if reg <= 1e-4:
            hits += 1
        reg_sum += reg
    return 100.0 * hits / max(1, len(metas)), reg_sum / max(1, len(metas))


# Physically monotone sign constraints on quadratic blowup terms, spawn-zone blocks, and core
# hole/well/height penalties (leaving difference pairs like col9FilledCells vs wellHeight and
# holeWeightRows vs guaranteedBurns free to express covered-well overhangs vs solid burns).
NONPOS_INDICES = [
    1,   # rankLowPen
    2,   # excessGap
    4,   # sumAbsDiff
    5,   # sumSqDiff
    6,   # numDeps
    7,   # deepDeps
    8,   # noFlatSpot
    10,  # avgHAboveScare
    11,  # avgHAboveScareSq
    14,  # centerDangerSq
    16,  # rightHighExcess
    18,  # col0DeficitSq
    20,  # col8ExcessSq
    21,  # col8Drop
    23,  # maxL5ExcessSq
    26,  # l5NeedBlocked
    28,  # maxR4ExcessSq
    31,  # trueHoles
    33,  # hasAnyTrueHole
    35,  # totalBurial
    36,  # holeCols
    37,  # holeCapCount
    38,  # wellHeight
    40,  # wellCoveredHigh
    43,  # guaranteedBurns
    48,  # dirtyAvgH
    50,  # highestHoleH
    52,  # spawnRow0Block
    53,  # spawnRow1Block
    54,  # spawnCellsTop2
    55,  # spawnRow2Block
]
NONNEG_INDICES = [
    0,   # rankNorm
    41,  # tetrisReadyRows
    42,  # tetrisReady4
    47,  # lc4 (Tetris)
]


class SpeedLinearPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros((NUM_ANCHORS, FP_DIM), dtype=torch.float32))
        w_min = torch.full((1, FP_DIM), -float("inf"), dtype=torch.float32)
        w_max = torch.full((1, FP_DIM), float("inf"), dtype=torch.float32)
        w_max[0, NONPOS_INDICES] = 0.0
        w_min[0, NONNEG_INDICES] = 0.0
        self.register_buffer("w_min", w_min)
        self.register_buffer("w_max", w_max)

    def score_anchor(self, x: torch.Tensor, aid: int) -> torch.Tensor:
        return x @ self.w[aid]

    @torch.no_grad()
    def project_monotone_(self) -> None:
        self.w.clamp_(min=self.w_min, max=self.w_max)


def export_srfp_atomic(model: SpeedLinearPolicy, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w_np = model.w.detach().cpu().numpy().astype("<f4", copy=True)
    if not np.isfinite(w_np).all():
        raise RuntimeError("Refusing to export non-finite fastPolicy weights")
    hdr = struct.pack("<8sIIIIII", b"SRFP0001", 1, FP_DIM, NUM_ANCHORS, 0, 0, 0)
    tmp = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(hdr)
            np.ascontiguousarray(w_np, dtype="<f4").tofile(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


@torch.no_grad()
def verify_cpp_parity(model: SpeedLinearPolicy, lib: ctypes.CDLL, model_path: Path,
                      val_packs: dict[int, dict]) -> None:
    w_np = model.w.detach().cpu().numpy()
    expected_w_by_rid = {
        0: w_np[0],                      # max5 = 6
        3: 0.5 * (w_np[0] + w_np[1]),    # max5 = 8 (interpolated)
        1: w_np[1],                      # max5 = 10
        4: 0.5 * (w_np[1] + w_np[2]),    # max5 = 12 (interpolated)
        2: w_np[2],                      # max5 = 14
    }
    source_aid_by_rid = {0: 0, 3: 0, 1: 1, 4: 2, 2: 2}
    max_diff = 0.0
    for rid, _, label in OOD_REGIMES:
        vp = val_packs[source_aid_by_rid[rid]]
        n = min(512, len(vp["lc"]))
        rows = np.ascontiguousarray(vp["rows"][:n], dtype=np.uint16)
        lc = np.ascontiguousarray(vp["lc"][:n], dtype=np.uint8)
        s_cpp = np.empty(n, dtype=np.float32)
        ret = lib.fast_policy_eval_srfp_batch(
            str(model_path).encode(), n,
            rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            lc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            rid,
            s_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if ret != 0:
            raise RuntimeError(f"fast_policy_eval_srfp_batch failed for {label} (code={ret})")
        feats_rid = extract_fp_features(lib, rows, lc, rid)
        s_py = feats_rid @ expected_w_by_rid[rid]
        if not (np.isfinite(s_cpp).all() and np.isfinite(s_py).all()):
            raise RuntimeError(f"Non-finite score in fastPolicy parity check ({label})")
        max_diff = max(max_diff, float(np.abs(s_cpp - s_py).max()))
    print(f"[C++ <-> PyTorch 5-Speed Parity] max_abs_diff(score)={max_diff:.2e}")
    if not (max_diff <= 1e-4):
        raise RuntimeError(f"fastPolicy parity FAILED: {max_diff}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="build/cpp_distill/data/phase1")
    ap.add_argument("--out-model", type=str, default="build/cpp_distill/models/fast_policy_1.srfp.bin")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps-per-epoch", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-2)
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--smooth-reg", type=float, default=2e-3)
    ap.add_argument("--l2-reg", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    if args.epochs < 1 or args.steps_per_epoch < 1 or args.batch_size < 1:
        ap.error("--epochs, --steps-per-epoch, and --batch-size must be >= 1")
    if not (math.isfinite(args.lr) and args.lr > 0.0 and math.isfinite(args.tau) and args.tau > 0.0):
        ap.error("--lr and --tau must be finite and > 0")
    if not (math.isfinite(args.smooth_reg) and args.smooth_reg >= 0.0 and math.isfinite(args.l2_reg) and args.l2_reg >= 0.0):
        ap.error("--smooth-reg and --l2-reg must be finite and >= 0")
    if not (0 <= args.seed < 2**32):
        ap.error("--seed must be in [0, 2^32 - 1]")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # 168-parameter linear model runs faster on CPU without MPS kernel-launch / sync overhead.
    device = torch.device("cpu")
    lib = load_fp_lib()
    data_dir = Path(args.data_dir)
    out_model = Path(args.out_model)

    t0 = time.time()
    tr_packs = {}
    va_packs = {}
    prod_metrics = {}
    for aid, meta in ANCHOR_META.items():
        tag = meta["tag"]
        tr_m, tr_c = read_dec_bin(data_dir / f"dec_{tag}_train.bin", aid)
        va_m, va_c = read_dec_bin(data_dir / f"dec_{tag}_val.bin", aid)
        tr_feats = extract_fp_features(lib, tr_c["rows"], tr_c["lc"], aid)
        va_feats = extract_fp_features(lib, va_c["rows"], va_c["lc"], aid)
        tr_packs[aid] = {
            "metas": tr_m,
            "feats_t": torch.from_numpy(tr_feats),
            "q_true_t": torch.from_numpy(tr_c["qTeacher"].astype(np.float32)),
        }
        va_packs[aid] = {
            "metas": va_m,
            "rows": va_c["rows"],
            "lc": va_c["lc"],
            "feats": va_feats,
            "q_true": va_c["qTeacher"].astype(np.float32),
        }
        prod_scores = score_prod_fasteval(lib, va_m, va_c, aid)
        p_t1, p_reg = eval_ranking(va_m, va_packs[aid]["q_true"], prod_scores)
        prod_metrics[aid] = (p_t1, p_reg)
        print(
            f"  Loaded {meta['name']:18s}: dec_tr={len(tr_m):5d} ({len(tr_c):6d} c) | "
            f"dec_va={len(va_m):4d} | Prod fastEval: Top1={p_t1:5.2f}% Regret={p_reg:.4f} Teq",
            flush=True,
        )
    print(f"Extracted all fastPolicy features + prod baselines in {time.time() - t0:.2f}s", flush=True)

    model = SpeedLinearPolicy().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    eta_min = min(1e-4, args.lr * 0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * args.steps_per_epoch, eta_min=eta_min
    )
    rng = np.random.default_rng(args.seed)
    cursors = {aid: RingCursor(len(tr_packs[aid]["metas"]), rng) for aid in (0, 1, 2)}
    inv_tau = 1.0 / args.tau

    best_reg = float("inf")
    best_state = None
    best_ep = 0

    t_tr = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_kl = 0.0
        for _ in range(args.steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            loss_kl = torch.tensor(0.0, device=device)
            for aid in (0, 1, 2):
                dp = tr_packs[aid]
                d_idx = cursors[aid].next_batch(args.batch_size)
                flat_c, sc_idx, vmask, max_m = build_dec_batch_indices(dp["metas"][d_idx])
                flat_t = torch.from_numpy(flat_c).long()
                xf = dp["feats_t"][flat_t]
                qt = dp["q_true_t"][flat_t]
                sc = model.score_anchor(xf, aid)
                loss_kl = loss_kl + listnet_kl_loss_vectorized(
                    sc, qt, torch.from_numpy(sc_idx).long(),
                    torch.from_numpy(vmask), len(d_idx), max_m, inv_tau
                ) / 3.0
            # Smooth interpolation regularizer across speeds: W[1] ~ 0.5 * (W[0] + W[2])
            mid_diff = model.w[1] - 0.5 * (model.w[0] + model.w[2])
            reg_smooth = args.smooth_reg * mid_diff.pow(2).mean()
            reg_l2 = args.l2_reg * model.w.pow(2).mean()
            loss = loss_kl + reg_smooth + reg_l2
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite fastPolicy loss at epoch {ep}")
            loss.backward()
            opt.step()
            model.project_monotone_()
            sched.step()
            ep_kl += float(loss_kl.detach().item())

        if ep == 1 or ep % 4 == 0 or ep == args.epochs:
            w_np = model.w.detach().cpu().numpy()
            regs, t1s = [], []
            for aid in (0, 1, 2):
                vp = va_packs[aid]
                sc = vp["feats"] @ w_np[aid]
                t1, reg = eval_ranking(vp["metas"], vp["q_true"], sc)
                t1s.append(t1)
                regs.append(reg)
            mean_reg = sum(regs) / 3.0
            mean_t1 = sum(t1s) / 3.0
            mark = ""
            if mean_reg < best_reg:
                best_reg = mean_reg
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mark = " *"
            print(
                f"Ep {ep:2d}/{args.epochs} ({time.time() - t_tr:4.1f}s) | tr_KL={ep_kl/args.steps_per_epoch:.4f} | "
                f"VAL Top1={mean_t1:5.2f}% MeanRegret={mean_reg:.4f} Teq{mark}",
                flush=True,
            )

    if best_state is None:
        raise RuntimeError("No valid validation checkpoint selected")
    model.load_state_dict(best_state)
    export_srfp_atomic(model, out_model)
    print(f"\nLoaded best epoch {best_ep}, exported SRFP0001 -> {out_model} ({out_model.stat().st_size} bytes)")
    verify_cpp_parity(model, lib, out_model, va_packs)

    w_np = model.w.detach().cpu().numpy()
    print("\n=== Offline Val Comparison: Production fastEval vs. New fastPolicy_1 ===")
    for aid in (0, 1, 2):
        vp = va_packs[aid]
        sc = vp["feats"] @ w_np[aid]
        n_t1, n_reg = eval_ranking(vp["metas"], vp["q_true"], sc)
        p_t1, p_reg = prod_metrics[aid]
        print(
            f"  {ANCHOR_META[aid]['name']:18s}: Prod Top1={p_t1:5.2f}% Regret={p_reg:.4f} Teq  -->  "
            f"fastPolicy_1 Top1={n_t1:5.2f}% ({n_t1 - p_t1:+5.2f}%)  Regret={n_reg:.4f} Teq ({n_reg - p_reg:+.4f})"
        )


if __name__ == "__main__":
    main()
