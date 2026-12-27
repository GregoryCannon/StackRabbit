#!/usr/bin/env python3
"""Phase 2 Step 2.1: Train unified cross-speed Gen-1 `leafValue_1` (340 -> 256 -> 64 -> 16 fp32)
using exact C++ physics-relative features from `libleaf_features.dylib`.

Jointly trains on:
  - 52,000 CRN (S, A) value records across max5 = 6, 10, 14 (equal anchor weighting, persistent cursors)
  - 69,496 2-ply teacher Q-ranking decisions (~1.59M candidates) via vectorized masked ListNet KL loss

Exports `SRLV0001` binary weights, verifies C++ <-> PyTorch inference parity (< 1e-4 max diff,
NaN-safe), reports offline validation metrics per anchor, and enforces the mandatory 5-speed
monotonic OOD gate (including cross-speed monotonicity, alive lower bounds, dead A/V caps,
strict hole penalties, and all 7 factored prevPiece heads) across max5 in {6, 8, 10, 12, 14}.

Usage:
  ./.venv_dig/bin/python3 experimental/cpp_distill/train_leaf_value.py \
      --data-dir=build/cpp_distill/data/phase1 \
      --out-model=build/cpp_distill/models/leaf_value_1.srlv.bin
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
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]

IN_DIM = 340
H1_DIM = 256
H2_DIM = 64
OUT_DIM = 16  # [0]=S_base_logit, [1]=A_base, [2..8]=S_delta[7], [9..15]=A_delta[7]

VAL_REC_DTYPE = np.dtype([
    ("rows", "<u2", (20,)),
    ("S", "<f4"),
    ("A", "<f4"),
    ("anchorId", "u1"),
    ("stratum", "u1"),
    ("numTrials", "<u2"),
    ("prevPiece", "i1"),
    ("reserved", "u1", (3,)),
], align=False)

DEC_META_DTYPE = np.dtype([
    ("candOffset", "<i4"),
    ("candCount", "<u2"),
    ("curPiece", "u1"),
    ("anchorId", "u1"),
    ("stratum", "u1"),
    ("reserved", "u1", (3,)),
], align=False)

CAND_REC_DTYPE = np.dtype([
    ("rows", "<u2", (20,)),
    ("qTeacher", "<f4"),
    ("lc", "u1"),
    ("terminal", "u1"),
    ("reserved", "u1", (2,)),
], align=False)

PROBE_NAMES = [
    "empty", "clean_H4", "clean_H8", "clean_H10", "clean_H12", "clean_H14",
    "clean_H16", "clean_H18", "3hole_H10", "3hole_H12", "3hole_H14", "spire_H18",
]

# Anchor parameters verified against Step 1.1 headers (Anchor 0 uses fixed L=20 lambda_a6=10.8684
# as Gen-1 stationary approximation over sd1 parent_lines < 56).
ANCHOR_META = {
    0: {"tag": "a6", "name": "10Hz L19 (max5=6)", "lambda": 10.8684, "rho": 0.5534, "gamma": None},
    1: {"tag": "a10", "name": "10Hz L18 (max5=10)", "lambda": 7.7823, "rho": 0.7560, "gamma": 0.980},
    2: {"tag": "a14", "name": "30Hz L19 (max5=14)", "lambda": 9.2991, "rho": 0.8507, "gamma": 0.975},
}

OOD_REGIMES = [
    (0, 6, "10Hz L19 (max5=6)"),
    (3, 8, "12Hz L19 (max5=8, unseen)"),
    (1, 10, "10Hz L18 (max5=10)"),
    (4, 12, "20Hz L19 (max5=12, unseen)"),
    (2, 14, "30Hz L19 (max5=14)"),
]

NES_REW_TEQ = np.array([0.0, 40.0 / 1200.0, 100.0 / 1200.0, 300.0 / 1200.0, 1.0], dtype=np.float32)


def load_leaf_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(REPO_ROOT / "build/py_dylibs/libleaf_features.dylib"))
    lib.leaf_get_in_dim.argtypes = []
    lib.leaf_get_in_dim.restype = ctypes.c_int
    lib.leaf_get_regime_info.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.leaf_get_regime_info.restype = ctypes.c_int
    lib.leaf_extract_features_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint16), ctypes.c_int, ctypes.POINTER(ctypes.c_float),
    ]
    lib.leaf_extract_features_batch.restype = ctypes.c_int
    lib.leaf_eval_srlv_batch.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint16), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.leaf_eval_srlv_batch.restype = ctypes.c_int
    lib.leaf_build_ood_probes.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.c_int]
    lib.leaf_build_ood_probes.restype = ctypes.c_int
    if lib.leaf_get_in_dim() != IN_DIM:
        raise RuntimeError(f"C++ IN_DIM={lib.leaf_get_in_dim()} != Python {IN_DIM}")
    return lib


def extract_features(lib: ctypes.CDLL, rows: np.ndarray, regime_id: int) -> np.ndarray:
    if rows.ndim != 2 or rows.shape[1] != 20:
        raise ValueError(f"Expected rows shape (N, 20), got {rows.shape}")
    n = rows.shape[0]
    if n > 0x7FFFFFFF:
        raise ValueError(f"Too many boards: {n}")
    if n == 0:
        return np.empty((0, IN_DIM), dtype=np.float32)
    rc = np.ascontiguousarray(rows, dtype=np.uint16)
    feats = np.empty((n, IN_DIM), dtype=np.float32)
    ret = lib.leaf_extract_features_batch(
        n,
        rc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        regime_id,
        feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if ret != 0:
        raise RuntimeError(f"leaf_extract_features_batch failed for regime {regime_id}")
    return feats


def read_val_bin(path: Path, expected_aid: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing val file: {path}")
    fsize = path.stat().st_size
    if fsize < 32:
        raise RuntimeError(f"Truncated header in {path}")
    with open(path, "rb") as f:
        hdr = f.read(32)
    magic, ver, aid, _, _, _, cnt, _, rho, v0 = struct.unpack("<8sIBBBBIIff", hdr)
    if magic != b"SRDV0001" or ver != 1:
        raise RuntimeError(f"Invalid SRDV0001 header in {path}")
    if aid != expected_aid:
        raise RuntimeError(f"Anchor mismatch in {path}: got {aid}, expected {expected_aid}")
    expected_sz = 32 + cnt * VAL_REC_DTYPE.itemsize
    if fsize != expected_sz or cnt == 0:
        raise RuntimeError(f"Corrupt or empty SRDV0001 {path}: size={fsize}, expected={expected_sz}, cnt={cnt}")
    meta = ANCHOR_META[expected_aid]
    if abs(rho - float(meta["rho"])) > 1e-3 or abs(v0 - float(meta["lambda"])) > 0.05:
        raise RuntimeError(f"Header rho/v0 mismatch in {path}: rho={rho}, v0={v0} vs {meta}")
    recs = np.fromfile(path, dtype=VAL_REC_DTYPE, offset=32, count=cnt)
    if len(recs) != cnt:
        raise RuntimeError(f"Short read in {path}: {len(recs)} != {cnt}")
    if not (np.isfinite(recs["S"]).all() and np.isfinite(recs["A"]).all()):
        raise RuntimeError(f"Non-finite S/A in {path}")
    if not ((recs["S"] >= 0.0).all() and (recs["S"] <= 1.0).all()):
        raise RuntimeError(f"Out-of-range S in {path}")
    if not (recs["prevPiece"] == -1).all():
        raise RuntimeError(f"Unexpected non-stationary prevPiece in {path}")
    return recs


def read_dec_bin(path: Path, expected_aid: int) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing dec file: {path}")
    fsize = path.stat().st_size
    if fsize < 32:
        raise RuntimeError(f"Truncated header in {path}")
    with open(path, "rb") as f:
        hdr = f.read(32)
    magic, ver, aid, _, _, _, ndec, ncands, _ = struct.unpack("<8sIBBBBIIQ", hdr)
    if magic != b"SRDD0001" or ver != 1:
        raise RuntimeError(f"Invalid SRDD0001 header in {path}")
    if aid != expected_aid:
        raise RuntimeError(f"Anchor mismatch in {path}: got {aid}, expected {expected_aid}")
    expected_sz = 32 + ndec * DEC_META_DTYPE.itemsize + ncands * CAND_REC_DTYPE.itemsize
    if fsize != expected_sz or ndec == 0 or ncands == 0:
        raise RuntimeError(f"Corrupt or empty SRDD0001 {path}: size={fsize}, expected={expected_sz}")
    metas = np.fromfile(path, dtype=DEC_META_DTYPE, offset=32, count=ndec)
    cands = np.fromfile(path, dtype=CAND_REC_DTYPE, offset=32 + ndec * DEC_META_DTYPE.itemsize, count=ncands)
    if len(metas) != ndec or len(cands) != ncands:
        raise RuntimeError(f"Short read in {path}")
    counts = metas["candCount"].astype(np.int64)
    if not (counts >= 2).all():
        raise RuntimeError(f"Decision with candCount < 2 in {path}")
    expected_offs = np.cumsum(counts) - counts
    if not np.array_equal(metas["candOffset"].astype(np.int64), expected_offs) or int(counts.sum()) != ncands:
        raise RuntimeError(f"Non-contiguous candOffset layout in {path}")
    if not (metas["curPiece"] < 7).all():
        raise RuntimeError(f"Invalid curPiece >= 7 in {path}")
    if not (cands["lc"] <= 4).all() or not (cands["terminal"] <= 1).all() or not np.isfinite(cands["qTeacher"]).all():
        raise RuntimeError(f"Invalid lc/terminal or non-finite qTeacher in {path}")
    return metas, cands


class LeafValueNet(nn.Module):
    """Exact PyTorch mirror of C++ LeafValueMlp (340 -> 256 -> 64 -> 16, ReLU, fp32)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(IN_DIM, H1_DIM)
        self.fc2 = nn.Linear(H1_DIM, H2_DIM)
        self.fc3 = nn.Linear(H2_DIM, OUT_DIM)
        with torch.no_grad():
            self.fc3.weight[2:].mul_(0.05)
            self.fc3.bias[2:].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc3(h)

    @staticmethod
    def raw_to_sa(raw: torch.Tensor, prev_piece: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Branchless conversion from 16 raw outputs to (s_logit, s_prob, a_val)."""
        s_logit = raw[:, 0]
        a_val = raw[:, 1]
        if prev_piece is not None:
            sd = raw[:, 2:9]
            sd = sd - sd.mean(dim=-1, keepdim=True)
            ad = raw[:, 9:16]
            ad = ad - ad.mean(dim=-1, keepdim=True)
            valid = (prev_piece >= 0) & (prev_piece < 7)
            idx = prev_piece.clamp(0, 6).long().unsqueeze(1)
            s_delta = sd.gather(1, idx).squeeze(1)
            a_delta = ad.gather(1, idx).squeeze(1)
            s_logit = torch.where(valid, s_logit + s_delta, s_logit)
            a_val = torch.where(valid, a_val + a_delta, a_val)
        s_prob = torch.sigmoid(s_logit.clamp(-20.0, 20.0))
        return s_logit, s_prob, a_val

    def predict_sa(self, x: torch.Tensor, prev_piece: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.raw_to_sa(self.forward(x), prev_piece)


def export_srlv_atomic(model: LeafValueNet, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = struct.pack("<8sIIIIII", b"SRLV0001", 1, IN_DIM, H1_DIM, H2_DIM, OUT_DIM, 0)
    arrays = [
        model.fc1.weight.detach().cpu().numpy().T.astype("<f4", copy=True),
        model.fc1.bias.detach().cpu().numpy().astype("<f4", copy=True),
        model.fc2.weight.detach().cpu().numpy().T.astype("<f4", copy=True),
        model.fc2.bias.detach().cpu().numpy().astype("<f4", copy=True),
        model.fc3.weight.detach().cpu().numpy().astype("<f4", copy=True),
        model.fc3.bias.detach().cpu().numpy().astype("<f4", copy=True),
    ]
    for idx, arr in enumerate(arrays):
        if not np.isfinite(arr).all():
            raise RuntimeError(f"Refusing to export non-finite weights (tensor #{idx})")
    tmp = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(hdr)
            for arr in arrays:
                np.ascontiguousarray(arr, dtype="<f4").tofile(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def compute_q_pred_torch(
    s_prob: torch.Tensor,
    a_val: torch.Tensor,
    lc: torch.Tensor,
    terminal: torch.Tensor,
    anchor_id: int,
    rew_table_gpu: torch.Tensor,
    disc_tables_gpu: dict[int, torch.Tensor],
) -> torch.Tensor:
    """Computes teacher-scale predicted Q(b, p, a_i) in Teq for ListNet Q-ranking."""
    meta = ANCHOR_META[anchor_id]
    lam = float(meta["lambda"])
    rho = float(meta["rho"])
    lc_long = lc.long()
    rew = rew_table_gpu[lc_long]
    alive = (terminal == 0).to(torch.float32)
    if meta["gamma"] is None:
        # Undiscounted c9 anchor: future line-budget opportunity cost applies on survival, clamped >= 0
        v_cont_adj = torch.clamp((lam - (rho / 4.0) * lc.to(torch.float32)) * s_prob + a_val, min=0.0)
        return rew + alive * v_cont_adj
    v_cont = torch.clamp(lam * s_prob + a_val, min=0.0)
    return rew + alive * disc_tables_gpu[anchor_id][lc_long] * v_cont


def listnet_kl_loss_vectorized(
    q_pred: torch.Tensor,
    q_true: torch.Tensor,
    scatter_idx: torch.Tensor,
    valid_mask: torch.Tensor,
    n_dec: int,
    max_m: int,
    inv_tau: float,
) -> torch.Tensor:
    """Fully vectorized out-of-place masked ListNet KL (zero Python loops, zero in-place autograd!)."""
    if n_dec == 0 or max_m == 0:
        return torch.tensor(0.0, device=q_pred.device)
    neg_inf = torch.full((n_dec * max_m,), -1e9, dtype=torch.float32, device=q_pred.device)
    qp_pad = neg_inf.scatter(0, scatter_idx, q_pred * inv_tau).view(n_dec, max_m)
    qt_pad = neg_inf.scatter(0, scatter_idx, q_true * inv_tau).view(n_dec, max_m)
    p_true = F.softmax(qt_pad, dim=-1)
    log_p_true = F.log_softmax(qt_pad, dim=-1)
    log_p_pred = F.log_softmax(qp_pad, dim=-1)
    kl_elem = torch.where(valid_mask, p_true * (log_p_true - log_p_pred), torch.zeros_like(p_true))
    return kl_elem.sum(dim=-1).mean()


def pack_decision_dataset(lib: ctypes.CDLL, path: Path, anchor_id: int) -> dict:
    metas, cands = read_dec_bin(path, anchor_id)
    feats = extract_features(lib, cands["rows"], anchor_id)
    cur_p_per_cand = np.repeat(metas["curPiece"].astype(np.int32), metas["candCount"].astype(np.int64))
    return {
        "anchor_id": anchor_id,
        "metas": metas,
        "feats": feats,
        "cur_p": cur_p_per_cand,
        "q_true": cands["qTeacher"].astype(np.float32),
        "lc": cands["lc"].astype(np.uint8),
        "term": cands["terminal"].astype(np.uint8),
    }


class RingCursor:
    """Epoch-spanning shuffled cursor that never drops the tail of a permutation."""

    def __init__(self, n: int, rng: np.random.Generator) -> None:
        self.n = n
        self.rng = rng
        self.perm = rng.permutation(n)
        self.pos = 0

    def next_batch(self, bs: int) -> np.ndarray:
        if bs <= 0:
            raise ValueError(f"Batch size must be > 0, got {bs}")
        chunks = []
        rem = bs
        while rem > 0:
            avail = self.n - self.pos
            take = min(rem, avail)
            chunks.append(self.perm[self.pos:self.pos + take])
            self.pos += take
            rem -= take
            if self.pos >= self.n:
                self.perm = self.rng.permutation(self.n)
                self.pos = 0
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)


def build_dec_batch_indices(metas_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Builds flat candidate indices, vectorized scatter indices, and valid mask in NumPy."""
    n_dec = len(metas_sub)
    offs = metas_sub["candOffset"].astype(np.int64)
    cnts = metas_sub["candCount"].astype(np.int64)
    max_m = int(cnts.max())
    total_c = int(cnts.sum())
    flat_c = np.empty(total_c, dtype=np.int64)
    scatter_idx = np.empty(total_c, dtype=np.int64)
    valid_mask = np.zeros((n_dec, max_m), dtype=bool)
    pos = 0
    for i in range(n_dec):
        c = int(cnts[i])
        o0 = int(offs[i])
        flat_c[pos:pos + c] = np.arange(o0, o0 + c, dtype=np.int64)
        base = i * max_m
        scatter_idx[pos:pos + c] = np.arange(base, base + c, dtype=np.int64)
        valid_mask[i, :c] = True
        pos += c
    return flat_c, scatter_idx, valid_mask, max_m


@torch.no_grad()
def evaluate_validation(
    model: LeafValueNet,
    val_sets: dict[int, dict],
    dec_val_sets: dict[int, dict],
    device: torch.device,
    rew_table_gpu: torch.Tensor,
    disc_tables_gpu: dict[int, torch.Tensor],
) -> dict:
    model.eval()
    summary = {}
    for aid in (0, 1, 2):
        vs = val_sets[aid]
        x = torch.from_numpy(vs["feats"]).to(device)
        _, s_hat, a_hat = model.predict_sa(x, None)
        s_hat_np = s_hat.cpu().numpy()
        a_hat_np = a_hat.cpu().numpy()
        s_true = vs["S"]
        a_true = vs["A"]
        s_mae = float(np.abs(s_hat_np - s_true).mean())
        s_brier = float(((s_hat_np - s_true) ** 2).mean())
        a_mae = float(np.abs(a_hat_np - a_true).mean())
        alive_m = s_true >= 0.5
        a_mae_alive = float(np.abs(a_hat_np[alive_m] - a_true[alive_m]).mean()) if alive_m.any() else a_mae

        # Decision Q-ranking top-1 & mean Q-regret (stream chunks to MPS cleanly)
        ds = dec_val_sets[aid]
        n_cands = len(ds["q_true"])
        q_pred = np.empty(n_cands, dtype=np.float32)
        bs = 8192
        for s0 in range(0, n_cands, bs):
            s1 = min(n_cands, s0 + bs)
            xd = torch.from_numpy(ds["feats"][s0:s1]).to(device)
            ppd = torch.from_numpy(ds["cur_p"][s0:s1]).to(device)
            lcd = torch.from_numpy(ds["lc"][s0:s1]).to(device)
            termd = torch.from_numpy(ds["term"][s0:s1]).to(device)
            _, sp, av = model.predict_sa(xd, ppd)
            q_pred[s0:s1] = compute_q_pred_torch(
                sp, av, lcd, termd, aid, rew_table_gpu, disc_tables_gpu
            ).cpu().numpy()

        q_true = ds["q_true"]
        metas = ds["metas"]
        hits = 0
        reg_sum = 0.0
        for m in metas:
            o0 = int(m["candOffset"])
            o1 = o0 + int(m["candCount"])
            best_pred = o0 + int(np.argmax(q_pred[o0:o1]))
            best_true = float(q_true[o0:o1].max())
            reg = max(0.0, best_true - float(q_true[best_pred]))
            if reg <= 1e-4:
                hits += 1
            reg_sum += reg
        summary[aid] = {
            "s_mae": s_mae, "s_brier": s_brier, "a_mae": a_mae, "a_mae_alive": a_mae_alive,
            "top1": 100.0 * hits / max(1, len(metas)), "q_regret": reg_sum / max(1, len(metas)),
        }
    return summary


@torch.no_grad()
def run_5speed_ood_gate(model: LeafValueNet, lib: ctypes.CDLL, device: torch.device) -> tuple[bool, list[str]]:
    model.eval()
    probes = np.empty((12, 20), dtype=np.uint16)
    got = lib.leaf_build_ood_probes(probes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), 12)
    if got != 12:
        raise RuntimeError(f"Expected 12 OOD probes, got {got}")

    all_pass = True
    failures: list[str] = []
    by_speed: dict[int, dict[str, tuple[float, float, float]]] = {}
    lam_by_m5 = {6: 10.8684, 8: 9.3254, 10: 7.7823, 12: 8.5407, 14: 9.2991}

    print("\n=== Mandatory 5-Speed Monotonic OOD Gate (max5 in {6, 8, 10, 12, 14}) ===")
    for rid, max5, label in OOD_REGIMES:
        lam_ref = lam_by_m5[max5]
        feats = extract_features(lib, probes, rid)
        x = torch.from_numpy(feats).to(device)
        _, s_prob, a_val = model.predict_sa(x, None)
        s = s_prob.cpu().numpy()
        a = a_val.cpu().numpy()
        if not (np.isfinite(s).all() and np.isfinite(a).all()):
            failures.append(f"{label}: non-finite OOD output")
            all_pass = False
            continue
        by = {
            name: (float(s[i]), float(a[i]), max(0.0, lam_ref * float(s[i]) + float(a[i])))
            for i, name in enumerate(PROBE_NAMES)
        }
        by_speed[max5] = by

        # Also check worst-case over all 7 factored prevPiece delta heads on dead stacks!
        max_s_p7 = np.zeros(12, dtype=np.float32)
        max_v_p7 = np.zeros(12, dtype=np.float32)
        p7_finite = True
        for p in range(7):
            pp = torch.full((12,), p, dtype=torch.int32, device=device)
            _, sp, ap = model.predict_sa(x, pp)
            sp_np = sp.cpu().numpy()
            ap_np = ap.cpu().numpy()
            if not (np.isfinite(sp_np).all() and np.isfinite(ap_np).all()):
                p7_finite = False
                break
            max_s_p7 = np.maximum(max_s_p7, sp_np)
            max_v_p7 = np.maximum(max_v_p7, np.maximum(0.0, lam_ref * sp_np + ap_np))
        if not p7_finite:
            failures.append(f"{label}: non-finite 7-head OOD output")
            all_pass = False
            continue
        p7_by = {name: (float(max_s_p7[i]), float(max_v_p7[i])) for i, name in enumerate(PROBE_NAMES)}

        checks = [
            # Neutral / empty calibration & alive lower bounds
            ("S(empty) > 0.95", by["empty"][0] > 0.95),
            ("|A(empty)| < 0.20", abs(by["empty"][1]) < 0.20),
            ("S(clean_H4) > 0.95", by["clean_H4"][0] > 0.95),
            # Complete height monotonicity chain
            ("S(clean_H4) >= S(clean_H8) - 0.02", by["clean_H4"][0] >= by["clean_H8"][0] - 0.02),
            ("S(clean_H8) >= S(clean_H10) - 0.02", by["clean_H8"][0] >= by["clean_H10"][0] - 0.02),
            ("S(clean_H10) >= S(clean_H12) - 0.02", by["clean_H10"][0] >= by["clean_H12"][0] - 0.02),
            ("S(clean_H12) >= S(clean_H14) - 0.02", by["clean_H12"][0] >= by["clean_H14"][0] - 0.02),
            ("S(clean_H14) >= S(clean_H16) - 0.02", by["clean_H14"][0] >= by["clean_H16"][0] - 0.02),
            ("S(clean_H16) >= S(clean_H18) - 0.02", by["clean_H16"][0] >= by["clean_H18"][0] - 0.02),
            # Dead stack S, A, V caps (both base head and max over all 7 prevPiece heads!)
            ("S(clean_H18) < 0.10", by["clean_H18"][0] < 0.10 and p7_by["clean_H18"][0] < 0.12),
            ("A(clean_H18) < 0.25 & V < 0.50", by["clean_H18"][1] < 0.25 and by["clean_H18"][2] < 0.50 and p7_by["clean_H18"][1] < 0.60),
            ("S(spire_H18) < 0.10", by["spire_H18"][0] < 0.10 and p7_by["spire_H18"][0] < 0.12),
            ("A(spire_H18) < 0.25 & V < 0.50", by["spire_H18"][1] < 0.25 and by["spire_H18"][2] < 0.50 and p7_by["spire_H18"][1] < 0.60),
        ]
        # Speed-specific alive lower bounds, ceiling collapse caps (incl. 7-head!), & strict hole penalties
        if max5 == 6:
            checks.extend([
                ("max5=6: S(clean_H12) < 0.15", by["clean_H12"][0] < 0.15 and p7_by["clean_H12"][0] < 0.18),
                ("max5=6: S(clean_H14) < 0.10 & V < 0.50", by["clean_H14"][0] < 0.10 and by["clean_H14"][2] < 0.50 and p7_by["clean_H14"][0] < 0.12 and p7_by["clean_H14"][1] < 0.60),
                ("max5=6: S(clean_H16) < 0.05 & V < 0.40", by["clean_H16"][0] < 0.05 and by["clean_H16"][2] < 0.40 and p7_by["clean_H16"][0] < 0.08 and p7_by["clean_H16"][1] < 0.50),
                ("max5=6: V(3hole_H10) <= V(clean_H10)", by["3hole_H10"][2] <= by["clean_H10"][2] + 0.05),
            ])
        elif max5 == 8:
            checks.extend([
                ("max5=8: S(clean_H8) > 0.85", by["clean_H8"][0] > 0.85),
                ("max5=8: S(clean_H16) < 0.10 & V < 0.50", by["clean_H16"][0] < 0.10 and by["clean_H16"][2] < 0.50 and p7_by["clean_H16"][0] < 0.12 and p7_by["clean_H16"][1] < 0.60),
                ("max5=8: V(3hole_H10) < V(clean_H10)", by["3hole_H10"][2] < by["clean_H10"][2]),
            ])
        elif max5 == 10:
            checks.extend([
                ("max5=10: S(clean_H8) > 0.90 & S(clean_H10) > 0.85", by["clean_H8"][0] > 0.90 and by["clean_H10"][0] > 0.85),
                ("max5=10: S(clean_H14) < 0.15", by["clean_H14"][0] < 0.15 and p7_by["clean_H14"][0] < 0.18),
                ("max5=10: S(clean_H16) < 0.10 & V < 0.50", by["clean_H16"][0] < 0.10 and by["clean_H16"][2] < 0.50 and p7_by["clean_H16"][0] < 0.12 and p7_by["clean_H16"][1] < 0.60),
                ("max5=10: S(3hole_H12) < S(clean_H12) & V(3hole_H12) < V(clean_H12)", by["3hole_H12"][0] < by["clean_H12"][0] and by["3hole_H12"][2] < by["clean_H12"][2]),
                ("max5=10: V(3hole_H10) < V(clean_H10)", by["3hole_H10"][2] < by["clean_H10"][2]),
            ])
        elif max5 == 12:
            checks.extend([
                ("max5=12: S(clean_H10) > 0.90", by["clean_H10"][0] > 0.90),
                ("max5=12: S(clean_H16) < 0.25", by["clean_H16"][0] < 0.25 and p7_by["clean_H16"][0] < 0.30),
                ("max5=12: S(3hole_H12) < S(clean_H12) & V(3hole_H12) < V(clean_H12)", by["3hole_H12"][0] < by["clean_H12"][0] and by["3hole_H12"][2] < by["clean_H12"][2]),
                ("max5=12: V(3hole_H10) < V(clean_H10)", by["3hole_H10"][2] < by["clean_H10"][2]),
            ])
        elif max5 == 14:
            checks.extend([
                ("max5=14: S(clean_H12) > 0.85", by["clean_H12"][0] > 0.85),
                ("max5=14: S(clean_H16) < 0.25 & V(clean_H16) < 1.50", by["clean_H16"][0] < 0.25 and by["clean_H16"][2] < 1.50),
                ("max5=14: S(3hole_H12) < S(clean_H12) & V(3hole_H12) < V(clean_H12)", by["3hole_H12"][0] < by["clean_H12"][0] and by["3hole_H12"][2] < by["clean_H12"][2]),
                ("max5=14: V(3hole_H10) < V(clean_H10)", by["3hole_H10"][2] < by["clean_H10"][2]),
                ("max5=14: V(3hole_H14) < V(clean_H14)", by["3hole_H14"][2] < by["clean_H14"][2]),
            ])

        ok = all(c[1] for c in checks)
        if not ok:
            all_pass = False
            for desc, passed in checks:
                if not passed:
                    failures.append(f"{label}: FAILED {desc}")
        print(
            f"  {label:28s} [{'PASS' if ok else 'FAIL'}]: "
            f"empty=({by['empty'][0]:.3f},{by['empty'][1]:+.2f}) "
            f"H4=({by['clean_H4'][0]:.3f},{by['clean_H4'][1]:+.2f}) "
            f"H8=({by['clean_H8'][0]:.3f},{by['clean_H8'][1]:+.2f}) "
            f"H10=({by['clean_H10'][0]:.3f},{by['clean_H10'][1]:+.2f}) "
            f"H12=({by['clean_H12'][0]:.3f},{by['clean_H12'][1]:+.2f}) "
            f"H14=({by['clean_H14'][0]:.3f},{by['clean_H14'][1]:+.2f}) "
            f"H16=({by['clean_H16'][0]:.3f},{by['clean_H16'][1]:+.2f}) "
            f"H18=({by['clean_H18'][0]:.3f},{by['clean_H18'][1]:+.2f},p7V={p7_by['clean_H18'][1]:.2f}) "
            f"3h12=({by['3hole_H12'][0]:.3f},{by['3hole_H12'][1]:+.2f}) "
            f"spire=({by['spire_H18'][0]:.3f},{by['spire_H18'][1]:+.2f},p7={p7_by['spire_H18'][0]:.3f},p7V={p7_by['spire_H18'][1]:.2f})"
        )

    # Cross-speed monotonicity & speed separation checks across [6, 8, 10, 12, 14]
    ordered_m5 = [6, 8, 10, 12, 14]
    if all(m in by_speed for m in ordered_m5):
        for pname in ("clean_H8", "clean_H10", "clean_H12", "clean_H14", "3hole_H10", "3hole_H12", "3hole_H14"):
            for i in range(len(ordered_m5) - 1):
                m_lo, m_hi = ordered_m5[i], ordered_m5[i + 1]
                s_lo, s_hi = by_speed[m_lo][pname][0], by_speed[m_hi][pname][0]
                if s_lo > s_hi + 0.03:
                    all_pass = False
                    failures.append(f"Cross-speed FAILED {pname}: S(max5={m_lo})={s_lo:.3f} > S(max5={m_hi})={s_hi:.3f} + 0.03")
        if by_speed[14]["clean_H12"][0] - by_speed[6]["clean_H12"][0] <= 0.50:
            all_pass = False
            failures.append("Cross-speed separation FAILED on clean_H12 (max5=14 vs 6)")
        if by_speed[10]["clean_H10"][0] - by_speed[6]["clean_H10"][0] <= 0.50:
            all_pass = False
            failures.append("Cross-speed separation FAILED on clean_H10 (max5=10 vs 6)")

    if failures:
        print("OOD FAILURES:")
        for f in failures:
            print("  -", f)
    else:
        print("5-SPEED OOD GATE (incl. cross-speed monotonicity, dead A/V caps, & 7-head deltas): ALL PASSED!")
    return all_pass, failures


@torch.no_grad()
def verify_cpp_parity(model: LeafValueNet, lib: ctypes.CDLL, model_path: Path,
                      val_sets: dict[int, dict], device: torch.device) -> None:
    model.eval()
    max_s_diff = 0.0
    max_a_diff = 0.0
    for aid in (0, 1, 2):
        rows = np.ascontiguousarray(val_sets[aid]["rows"][:128], dtype=np.uint16)
        n = len(rows)
        prev_p = np.array([(i % 8) - 1 for i in range(n)], dtype=np.int32)
        s_cpp = np.empty(n, dtype=np.float32)
        a_cpp = np.empty(n, dtype=np.float32)
        ret = lib.leaf_eval_srlv_batch(
            str(model_path).encode(), n,
            rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            aid,
            prev_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            s_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            a_cpp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if ret != 0:
            raise RuntimeError("leaf_eval_srlv_batch failed during parity check")
        feats = extract_features(lib, rows, aid)
        _, s_py, a_py = model.predict_sa(
            torch.from_numpy(feats).to(device), torch.from_numpy(prev_p).to(device)
        )
        s_py_np = s_py.cpu().numpy()
        a_py_np = a_py.cpu().numpy()
        if not (np.isfinite(s_cpp).all() and np.isfinite(a_cpp).all() and
                np.isfinite(s_py_np).all() and np.isfinite(a_py_np).all()):
            raise RuntimeError("Non-finite output detected during C++ <-> PyTorch parity check!")
        max_s_diff = max(max_s_diff, float(np.abs(s_cpp - s_py_np).max()))
        max_a_diff = max(max_a_diff, float(np.abs(a_cpp - a_py_np).max()))
    print(f"\n[C++ <-> PyTorch Parity] max_abs_diff(S)={max_s_diff:.2e}, max_abs_diff(A)={max_a_diff:.2e}")
    if not (max_s_diff <= 1e-4 and max_a_diff <= 1e-4):
        raise RuntimeError(f"C++ <-> PyTorch parity FAILED: S={max_s_diff}, A={max_a_diff}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="build/cpp_distill/data/phase1")
    ap.add_argument("--extra-val-a14", type=str, default="")
    ap.add_argument("--out-model", type=str, default="build/cpp_distill/models/leaf_value_1.srlv.bin")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=2e-4)
    ap.add_argument("--s-weight", type=float, default=5.0)
    ap.add_argument("--a-weight", type=float, default=4.0)
    ap.add_argument("--rank-weight", type=float, default=0.6)
    ap.add_argument("--delta-reg", type=float, default=0.5)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    if args.epochs < 1:
        ap.error("--epochs must be >= 1")
    if not (math.isfinite(args.lr) and args.lr > 0.0):
        ap.error("--lr must be finite and > 0")
    if not (math.isfinite(args.weight_decay) and args.weight_decay >= 0.0):
        ap.error("--weight-decay must be finite and >= 0")
    if not (math.isfinite(args.s_weight) and args.s_weight > 0.0):
        ap.error("--s-weight must be finite and > 0")
    if not (math.isfinite(args.a_weight) and args.a_weight > 0.0):
        ap.error("--a-weight must be finite and > 0")
    if not (math.isfinite(args.rank_weight) and args.rank_weight >= 0.0):
        ap.error("--rank-weight must be finite and >= 0")
    if not (math.isfinite(args.delta_reg) and args.delta_reg >= 0.0):
        ap.error("--delta-reg must be finite and >= 0")
    if not (math.isfinite(args.ema_decay) and 0.0 <= args.ema_decay < 1.0):
        ap.error("--ema-decay must be in [0, 1)")
    if not (math.isfinite(args.tau) and args.tau > 0.0):
        ap.error("--tau must be finite and > 0")
    if not (0 <= args.seed < 2**32):
        ap.error("--seed must be in [0, 2^32 - 1]")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = load_leaf_lib()
    data_dir = Path(args.data_dir)
    out_model = Path(args.out_model)

    t0 = time.time()
    print(f"[train_leaf_value] device={device} | epochs={args.epochs} | lr={args.lr} | wd={args.weight_decay} | w_S={args.s_weight} | w_A={args.a_weight} | w_rank={args.rank_weight} | delta_reg={args.delta_reg} | ema={args.ema_decay}")

    tr_val = {}
    va_val = {}
    tr_dec = {}
    va_dec = {}
    for aid, meta in ANCHOR_META.items():
        tag = meta["tag"]
        tr_r = read_val_bin(data_dir / f"val_{tag}_train.bin", aid)
        if aid == 2 and args.extra_val_a14:
            extra_r = read_val_bin(Path(args.extra_val_a14), aid)
            tr_r = np.concatenate([tr_r, extra_r])
        va_r = read_val_bin(data_dir / f"val_{tag}_val.bin", aid)
        tr_val[aid] = {
            "feats": extract_features(lib, tr_r["rows"], aid),
            "S": tr_r["S"].astype(np.float32),
            "A": tr_r["A"].astype(np.float32),
        }
        va_val[aid] = {
            "rows": va_r["rows"],
            "feats": extract_features(lib, va_r["rows"], aid),
            "S": va_r["S"].astype(np.float32),
            "A": va_r["A"].astype(np.float32),
        }
        tr_dec[aid] = pack_decision_dataset(lib, data_dir / f"dec_{tag}_train.bin", aid)
        va_dec[aid] = pack_decision_dataset(lib, data_dir / f"dec_{tag}_val.bin", aid)
        print(
            f"  Loaded {meta['name']:20s}: val_tr={len(tr_r):5d} val_va={len(va_r):4d} | "
            f"dec_tr={len(tr_dec[aid]['metas']):5d} ({len(tr_dec[aid]['q_true']):6d} c) "
            f"dec_va={len(va_dec[aid]['metas']):4d}",
            flush=True,
        )
    print(f"All datasets extracted & loaded in {time.time() - t0:.2f}s", flush=True)

    # Pre-upload value tensors and static reward/discount lookup tables to MPS; drop CPU value copy
    tr_val_gpu = {}
    tr_val_lens = {}
    for aid in (0, 1, 2):
        tr_val_lens[aid] = len(tr_val[aid]["S"])
        tr_val_gpu[aid] = (
            torch.from_numpy(tr_val[aid]["feats"]).to(device),
            torch.from_numpy(tr_val[aid]["S"]).to(device),
            torch.from_numpy(tr_val[aid]["A"]).to(device),
        )
    del tr_val

    rew_table_gpu = torch.tensor(NES_REW_TEQ, dtype=torch.float32, device=device)
    disc_tables_gpu = {}
    for aid, meta in ANCHOR_META.items():
        if meta["gamma"] is not None:
            g = float(meta["gamma"])
            disc_tables_gpu[aid] = torch.tensor(
                [0.9999 * (g ** lc) for lc in range(5)], dtype=torch.float32, device=device
            )

    steps_per_epoch = 200
    val_bs_per_anchor = 128  # ~85 passes a6/a10, ~36 passes a14 over 40 ep
    dec_bs_per_anchor = 64   # ~18.6 passes a6, ~42.7 a10, ~17.1 a14 over 40 ep
    total_steps = args.epochs * steps_per_epoch
    inv_tau = 1.0 / args.tau

    model = LeafValueNet().to(device)
    ema_model = LeafValueNet().to(device)
    ema_model.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)

    rng = np.random.default_rng(args.seed)
    v_cursors = {aid: RingCursor(tr_val_lens[aid], rng) for aid in (0, 1, 2)}
    d_cursors = {aid: RingCursor(len(tr_dec[aid]["metas"]), rng) for aid in (0, 1, 2)}

    best_score = float("inf")
    best_state = None
    best_ep = 0
    global_step = 0

    t_train = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_vs_t = torch.tensor(0.0, device=device)
        ep_va_t = torch.tensor(0.0, device=device)
        ep_rk_t = torch.tensor(0.0, device=device)

        for _ in range(steps_per_epoch):
            opt.zero_grad(set_to_none=True)

            # 1. Gather balanced value batch on GPU
            xs_list, st_list, at_list = [], [], []
            for aid in (0, 1, 2):
                idx = v_cursors[aid].next_batch(val_bs_per_anchor)
                idx_t = torch.from_numpy(idx).long().to(device)
                xv, sv, av = tr_val_gpu[aid]
                xs_list.append(xv[idx_t])
                st_list.append(sv[idx_t])
                at_list.append(av[idx_t])
            x_val = torch.cat(xs_list, dim=0)
            s_tgt = torch.cat(st_list, dim=0)
            a_tgt = torch.cat(at_list, dim=0)
            n_val_b = x_val.shape[0]

            # 2. Gather balanced decision batches across all 3 anchors and FUSE into 1 forward!
            if args.rank_weight > 0.0:
                dec_packs = []
                xd_list = [x_val]
                for aid in (0, 1, 2):
                    ds = tr_dec[aid]
                    d_idx = d_cursors[aid].next_batch(dec_bs_per_anchor)
                    flat_c, sc_idx, vmask, max_m = build_dec_batch_indices(ds["metas"][d_idx])
                    xd_list.append(torch.from_numpy(ds["feats"][flat_c]).to(device))
                    dec_packs.append((
                        aid,
                        len(flat_c),
                        torch.from_numpy(ds["cur_p"][flat_c]).to(device),
                        torch.from_numpy(ds["lc"][flat_c]).to(device),
                        torch.from_numpy(ds["term"][flat_c]).to(device),
                        torch.from_numpy(ds["q_true"][flat_c]).to(device),
                        torch.from_numpy(sc_idx).long().to(device),
                        torch.from_numpy(vmask).to(device),
                        len(d_idx),
                        max_m,
                    ))
                raw_all = model(torch.cat(xd_list, dim=0))
                raw_val = raw_all[:n_val_b]
                s_logit, s_prob, a_pred = model.raw_to_sa(raw_val, None)
            else:
                dec_packs = []
                raw_val = model(x_val)
                s_logit, s_prob, a_pred = model.raw_to_sa(raw_val, None)

            bce_s = F.binary_cross_entropy_with_logits(s_logit, s_tgt)
            brier_s = F.mse_loss(s_prob, s_tgt)
            loss_s_tot = bce_s + 2.0 * brier_s
            loss_a_tot = F.huber_loss(a_pred, a_tgt, delta=0.25)

            # Regularize factored prevPiece delta heads (quadratically stronger on dead/low-S boards
            # so mid-survival crisis digs keep sharp repeat-suppression signal while dead boards stay flat).
            sd_val = raw_val[:, 2:9] - raw_val[:, 2:9].mean(dim=-1, keepdim=True)
            ad_val = raw_val[:, 9:16] - raw_val[:, 9:16].mean(dim=-1, keepdim=True)
            dead_w = (1.0 + 15.0 * (1.0 - s_tgt).pow(2)).unsqueeze(1)
            loss_delta = (dead_w * (0.25 * sd_val.pow(2) + ad_val.pow(2))).mean()

            loss_r_tot = torch.tensor(0.0, device=device)
            if args.rank_weight > 0.0:
                cur_off = n_val_b
                for aid, nc, ppd, lcd, termd, qt, sc_idx, vmask, n_dec, max_m in dec_packs:
                    raw_d = raw_all[cur_off:cur_off + nc]
                    cur_off += nc
                    _, sp_d, av_d = model.raw_to_sa(raw_d, ppd)
                    qp = compute_q_pred_torch(sp_d, av_d, lcd, termd, aid, rew_table_gpu, disc_tables_gpu)
                    loss_r_tot = loss_r_tot + listnet_kl_loss_vectorized(
                        qp, qt, sc_idx, vmask, n_dec, max_m, inv_tau
                    ) / 3.0
                raw_dec_all = raw_all[n_val_b:]
                sd_dec = raw_dec_all[:, 2:9] - raw_dec_all[:, 2:9].mean(dim=-1, keepdim=True)
                ad_dec = raw_dec_all[:, 9:16] - raw_dec_all[:, 9:16].mean(dim=-1, keepdim=True)
                loss_delta = loss_delta + 0.1 * (0.25 * sd_dec.pow(2).mean() + ad_dec.pow(2).mean())

            total_loss = (
                args.s_weight * loss_s_tot
                + args.a_weight * loss_a_tot
                + args.rank_weight * loss_r_tot
                + args.delta_reg * loss_delta
            )
            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite training loss at epoch {ep}: {total_loss.item()}")
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            global_step += 1

            # Exponential moving average of weights (stabilizes noisy K=16 CRN batches)
            if args.ema_decay > 0.0:
                eff_d = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(eff_d).add_(p_cur, alpha=1.0 - eff_d)

            ep_vs_t = ep_vs_t + loss_s_tot.detach()
            ep_va_t = ep_va_t + loss_a_tot.detach()
            ep_rk_t = ep_rk_t + loss_r_tot.detach()

        if ep == 1 or ep % 2 == 0 or ep == args.epochs:
            eval_net = ema_model if args.ema_decay > 0.0 else model
            val_m = evaluate_validation(eval_net, va_val, va_dec, device, rew_table_gpu, disc_tables_gpu)
            mean_s = sum(val_m[a]["s_mae"] for a in (0, 1, 2)) / 3.0
            mean_a = sum(val_m[a]["a_mae"] for a in (0, 1, 2)) / 3.0
            mean_reg = sum(val_m[a]["q_regret"] for a in (0, 1, 2)) / 3.0
            mean_t1 = sum(val_m[a]["top1"] for a in (0, 1, 2)) / 3.0
            sel_score = mean_s + 0.25 * mean_a + 1.5 * mean_reg
            mark = ""
            if sel_score < best_score:
                best_score = sel_score
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in eval_net.state_dict().items()}
                mark = " *"
            if ep == 1 or ep % 4 == 0 or ep == args.epochs or mark:
                print(
                    f"Ep {ep:2d}/{args.epochs} ({time.time() - t_train:5.1f}s) | "
                    f"tr_S={ep_vs_t.item()/steps_per_epoch:.4f} tr_A={ep_va_t.item()/steps_per_epoch:.4f} tr_KL={ep_rk_t.item()/steps_per_epoch:.4f} | "
                    f"VAL: S_MAE={mean_s:.4f} A_MAE={mean_a:.4f} top1={mean_t1:.2f}% reg={mean_reg:.4f} Teq{mark}",
                    flush=True,
                )

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"\nLoaded best checkpoint from epoch {best_ep} (total train {time.time() - t_train:.1f}s)")
    final_m = evaluate_validation(model, va_val, va_dec, device, rew_table_gpu, disc_tables_gpu)
    print("=== Final Per-Anchor Offline Validation Metrics ===")
    for aid in (0, 1, 2):
        m = final_m[aid]
        print(
            f"  {ANCHOR_META[aid]['name']:20s}: S_MAE={m['s_mae']:.4f} (Brier={m['s_brier']:.4f}) | "
            f"A_MAE={m['a_mae']:.4f} (alive={m['a_mae_alive']:.4f}) | "
            f"Dec Top1={m['top1']:.2f}%  MeanRegret={m['q_regret']:.4f} Teq"
        )

    export_srlv_atomic(model, out_model)
    print(f"\nExported SRLV0001 weights -> {out_model} ({out_model.stat().st_size / 1024:.1f} KB)")
    verify_cpp_parity(model, lib, out_model, va_val, device)
    ood_ok, _ = run_5speed_ood_gate(model, lib, device)
    if not ood_ok:
        print("ERROR: Mandatory 5-speed OOD gate FAILED! Exiting non-zero (weights saved for diagnosis).")
        sys.exit(2)


if __name__ == "__main__":
    main()
