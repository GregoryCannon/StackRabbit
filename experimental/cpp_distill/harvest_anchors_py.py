#!/usr/bin/env python3
"""Phase 1 Step 1.2: MPS + C++ dylib harvester for Anchor 1 (max5=6, 10 Hz L19 c9/best.pt)
and Anchor 2 (max5=10, 10 Hz L18 5M TB + ConvRowM v3).

Supports `--split=val|train|all` and `--resume`. Running `--split=val` across all 3 anchors first,
then `--split=train`, loads EVERY `*_val.bin` across all 3 anchors into the C++ ExclusionSet so
zero cross-split or cross-anchor leakage can occur.

Usage:
  ./.venv_dig/bin/python3 experimental/cpp_distill/harvest_anchors_py.py \
      --anchor=all --split=val --scale=1.0 --out-dir=build/cpp_distill/data/phase1
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experimental" / "dig_arch_lab"))
sys.path.insert(0, str(REPO_ROOT / "experimental" / "tabula_rasa_pilot"))

from data import BoardFeatureExtractor  # noqa: E402
from models import ConvRowTransformer, build_model  # noqa: E402
import train_pilot as tp  # noqa: E402

ANCHOR_10HZ_L19 = 0
ANCHOR_10HZ_L18 = 1

STRATUM_NEUTRAL = 0
STRATUM_CLEAN_ABOVE = 1
STRATUM_DIG = 2
STRATUM_HIGH_CRISIS = 3
STRATUM_SYNTH_TALL = 4

PER_LINE_STEP_TIEBREAK = 0.9999
L18_OUT_MARGIN = 0.05  # Calibrated runtime margin for tb_spatial_g980_v3_m250 + ConvRowM v3
SD1_WAVE2_START = 51951  # Exact Wave 2 boundary in harvest_data.npz (game-disjoint from Waves 0+1)

NES_STAT_PROB = np.array(
    [46655, 47988, 46655, 47989, 49284, 49321, 48024], dtype=np.float64
) / 335916.0

NES_TRANS_PROB = np.array([
    [2, 10, 10, 10, 10, 12, 10],
    [10, 4, 10, 10, 10, 10, 10],
    [10, 10, 2, 10, 12, 10, 10],
    [10, 10, 10, 2, 12, 10, 10],
    [10, 10, 10, 10, 2, 10, 12],
    [10, 10, 10, 10, 10, 4, 10],
    [10, 10, 10, 12, 10, 10, 2],
], dtype=np.float32) / 64.0

NES_REW_TEQ = np.array(
    [0.0, 40.0 / 1200.0, 100.0 / 1200.0, 300.0 / 1200.0, 1.0], dtype=np.float32
)

BIT_MASKS_7 = np.array([1 << p for p in range(7)], dtype=np.uint8)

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
if VAL_REC_DTYPE.itemsize != 56:
    raise RuntimeError(f"VAL_REC_DTYPE size mismatch: {VAL_REC_DTYPE.itemsize}")

DEC_META_DTYPE = np.dtype([
    ("candOffset", "<i4"),
    ("candCount", "<u2"),
    ("curPiece", "u1"),
    ("anchorId", "u1"),
    ("stratum", "u1"),
    ("reserved", "u1", (3,)),
], align=False)
if DEC_META_DTYPE.itemsize != 12:
    raise RuntimeError(f"DEC_META_DTYPE size mismatch: {DEC_META_DTYPE.itemsize}")

CAND_REC_DTYPE = np.dtype([
    ("rows", "<u2", (20,)),
    ("qTeacher", "<f4"),
    ("lc", "u1"),
    ("terminal", "u1"),
    ("reserved", "u1", (2,)),
], align=False)
if CAND_REC_DTYPE.itemsize != 48:
    raise RuntimeError(f"CAND_REC_DTYPE size mismatch: {CAND_REC_DTYPE.itemsize}")


def has_valid_existing_file(path: Path, expected_magic: bytes, min_count: int = 1) -> bool:
    if not path.is_file():
        return False
    fsize = path.stat().st_size
    if fsize < 32:
        return False
    with open(path, "rb") as f:
        hdr = f.read(32)
    if len(hdr) < 32 or hdr[:8] != expected_magic:
        return False
    ver = struct.unpack_from("<I", hdr, 8)[0]
    if ver != 1:
        return False
    if expected_magic == b"SRDV0001":
        cnt = struct.unpack_from("<I", hdr, 16)[0]
        expected_sz = 32 + cnt * VAL_REC_DTYPE.itemsize
        return fsize == expected_sz and cnt >= min_count
    if expected_magic == b"SRDD0001":
        n_dec, n_cands = struct.unpack_from("<II", hdr, 16)
        expected_sz = 32 + n_dec * DEC_META_DTYPE.itemsize + n_cands * CAND_REC_DTYPE.itemsize
        return fsize == expected_sz and n_dec >= min_count
    return False


def write_val_file_atomic(
    path: Path,
    anchor_id: int,
    gravity: int,
    is_30hz: int,
    h_neut: int,
    rho_emp: float,
    v_empty: float,
    recs: np.ndarray,
) -> None:
    if len(recs) > 0xFFFFFFFF:
        raise OverflowError("Too many val records for uint32 header")
    hdr = struct.pack(
        "<8sIBBBBIIff",
        b"SRDV0001", 1, anchor_id, gravity, is_30hz, h_neut,
        len(recs), 0, float(rho_emp), float(v_empty),
    )
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(hdr)
            if len(recs) > 0:
                np.ascontiguousarray(recs, dtype=VAL_REC_DTYPE).tofile(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def write_dec_file_atomic(
    path: Path,
    anchor_id: int,
    gravity: int,
    is_30hz: int,
    metas: np.ndarray,
    cands: np.ndarray,
) -> None:
    if len(metas) > 0xFFFFFFFF or len(cands) > 0x7FFFFFFF:
        raise OverflowError("Decision/candidate count overflows binary header")
    hdr = struct.pack(
        "<8sIBBBBIIQ",
        b"SRDD0001", 1, anchor_id, gravity, is_30hz, 0,
        len(metas), len(cands), 0,
    )
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(hdr)
            if len(metas) > 0:
                np.ascontiguousarray(metas, dtype=DEC_META_DTYPE).tofile(f)
            if len(cands) > 0:
                np.ascontiguousarray(cands, dtype=CAND_REC_DTYPE).tofile(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def load_distill_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(REPO_ROOT / "build/py_dylibs/libcpp_distill.dylib"))

    lib.distill_nnb_tb_load.argtypes = [ctypes.c_char_p]
    lib.distill_nnb_tb_load.restype = ctypes.c_void_p
    lib.distill_nnb_tb_destroy.argtypes = [ctypes.c_void_p]
    lib.distill_nnb_tb_destroy.restype = None
    lib.distill_nnb_tb_lookup.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
    ]
    lib.distill_nnb_tb_lookup.restype = ctypes.c_int

    lib.distill_session_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.distill_session_create.restype = ctypes.c_void_p
    lib.distill_session_destroy.argtypes = [ctypes.c_void_p]
    lib.distill_session_destroy.restype = None
    lib.distill_session_reset.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
    ]
    lib.distill_session_reset.restype = ctypes.c_int
    lib.distill_session_expand.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.distill_session_expand.restype = ctypes.c_int
    lib.distill_session_get_cands.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.distill_session_get_cands.restype = None
    lib.distill_session_get_active_slots.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    lib.distill_session_get_active_slots.restype = None
    lib.distill_session_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    lib.distill_session_step.restype = ctypes.c_int
    lib.distill_session_step_argmax.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.distill_session_step_argmax.restype = ctypes.c_int
    lib.distill_session_get_results.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.distill_session_get_results.restype = None

    lib.distill_expand_batch_pairs.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.distill_expand_batch_pairs.restype = ctypes.c_int
    lib.distill_get_batch_pairs.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.distill_get_batch_pairs.restype = None

    lib.distill_compute_metrics.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.distill_compute_metrics.restype = None
    lib.distill_compute_alive_masks.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint16), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.distill_compute_alive_masks.restype = None

    lib.distill_excl_create_default_at.argtypes = [ctypes.c_char_p]
    lib.distill_excl_create_default_at.restype = ctypes.c_void_p
    lib.distill_excl_destroy.argtypes = [ctypes.c_void_p]
    lib.distill_excl_destroy.restype = None
    lib.distill_excl_size.argtypes = [ctypes.c_void_p]
    lib.distill_excl_size.restype = ctypes.c_int
    lib.distill_excl_load_dir_val_files.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.distill_excl_load_dir_val_files.restype = ctypes.c_int
    lib.distill_excl_insert_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint16)]
    lib.distill_excl_insert_batch.restype = None
    lib.distill_excl_contains_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.distill_excl_contains_batch.restype = None

    lib.distill_sample_synth_tall.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.distill_sample_synth_tall.restype = ctypes.c_int
    return lib


@contextmanager
def managed_excl(lib: ctypes.CDLL, repo_root: Path):
    ptr = lib.distill_excl_create_default_at(str(repo_root).encode())
    if not ptr:
        raise RuntimeError(f"Failed creating default ExclusionSet at {repo_root}")
    try:
        yield ptr
    finally:
        lib.distill_excl_destroy(ptr)


@contextmanager
def managed_nnb_tb(lib: ctypes.CDLL, path: str | None):
    if not path:
        yield None
        return
    ptr = lib.distill_nnb_tb_load(path.encode())
    if not ptr:
        raise RuntimeError(f"Failed loading IndexedNnbTablebase: {path}")
    try:
        yield ptr
    finally:
        lib.distill_nnb_tb_destroy(ptr)


@contextmanager
def managed_session(lib: ctypes.CDLL, gravity: int, is_30hz: int, h_neut: int, max_steps: int,
                    shared_tb_ptr):
    ptr = lib.distill_session_create(gravity, is_30hz, h_neut, max_steps, shared_tb_ptr)
    if not ptr:
        raise RuntimeError("Failed creating C++ RolloutSession")
    try:
        yield ptr
    finally:
        lib.distill_session_destroy(ptr)


def excl_contains(lib, excl, rows: np.ndarray) -> np.ndarray:
    n = rows.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.uint8)
    rc = np.ascontiguousarray(rows, dtype=np.uint16)
    hits = np.empty(n, dtype=np.uint8)
    lib.distill_excl_contains_batch(
        excl, n, rc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        hits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return hits


def compute_metrics(lib, rows: np.ndarray):
    n = rows.shape[0]
    if n == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty, empty, empty
    rc = np.ascontiguousarray(rows, dtype=np.uint16)
    ml9 = np.empty(n, dtype=np.int32)
    mall = np.empty(n, dtype=np.int32)
    c9h = np.empty(n, dtype=np.int32)
    nh = np.empty(n, dtype=np.int32)
    mad = np.empty(n, dtype=np.int32)
    lib.distill_compute_metrics(
        n, rc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        ml9.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        mall.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        c9h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nh.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        mad.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return ml9, mall, c9h, nh, mad


def compute_alive_masks(lib, rows: np.ndarray, gravity: int, is_30hz: int = 0) -> np.ndarray:
    n = rows.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.uint8)
    rc = np.ascontiguousarray(rows, dtype=np.uint16)
    out = np.empty(n, dtype=np.uint8)
    lib.distill_compute_alive_masks(
        n, rc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), gravity, is_30hz,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return out


def load_c9(device: torch.device):
    ck = torch.load(
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_s1_m_c0_c9/c9/best.pt",
        map_location="cpu", weights_only=False,
    )
    model = ConvRowTransformer(
        in_channels=3, stem_channels=32, d_model=128, nhead=4, ffn_dim=256, num_layers=4,
        use_hlgauss=True, global_dim=6, hl_num_bins=int(ck["num_bins"]),
        hl_v_min=float(ck["v_min"]), hl_v_max=float(ck["v_max"]), num_heads=7,
    )
    model.load_state_dict(ck["state_dict"], strict=True)
    model.to(device).eval()
    return model


def load_l18_spatial(device: torch.device):
    ck = torch.load(
        REPO_ROOT / "experimental/das_tablebase/data/l18_nnb/dig_arch_lab/conv_row_M_universal_g980_v3.pt",
        map_location="cpu", weights_only=False,
    )
    model = build_model(ck["model_name"])
    model.load_state_dict(ck["state_dict"], strict=True)
    model.to(device).eval()
    return model


class C9Evaluator:
    def __init__(self, model, fe, lib, device: torch.device, use_bf16: bool = True, batch_size: int = 6144):
        self.model = model
        self.fe = fe
        self.lib = lib
        self.device = device
        self.use_bf16 = use_bf16 and (device.type == "mps")
        self.batch_size = batch_size

    @torch.inference_mode()
    def __call__(self, rows: np.ndarray, prev_pieces: np.ndarray, lines: np.ndarray,
                 alive_masks: np.ndarray | None = None, skip_tb_lookup: bool = False) -> np.ndarray:
        del skip_tb_lookup
        n = rows.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float32)
        if alive_masks is None:
            alive_masks = compute_alive_masks(self.lib, rows, gravity=2, is_30hz=0)
        out = np.zeros(n, dtype=np.float32)
        live_idx = np.flatnonzero(alive_masks != 0)
        if len(live_idx) == 0:
            return out

        r_live = np.ascontiguousarray(rows[live_idx], dtype=np.uint16)
        ln_live = lines[live_idx].astype(np.int32)
        lv_live = np.full(len(live_idx), 19, dtype=np.int32)
        v7 = tp.infer_all7_values(
            self.model, self.fe, r_live, ln_live, lv_live, 100,
            self.device, self.batch_size, self.use_bf16,
        )
        v7 = np.clip(v7, 0.0, float(self.model.head.v_max))
        # Exact per-piece spawn-collision gate: zero out any dead next piece before weighting
        piece_ok = ((alive_masks[live_idx, None] & BIT_MASKS_7[None, :]) != 0).astype(np.float32)
        v7 *= piece_ok
        pp = prev_pieces[live_idx]
        w = np.where(
            (pp < 0)[:, None],
            NES_STAT_PROB[None, :],
            NES_TRANS_PROB[np.clip(pp, 0, 6)],
        )
        out[live_idx] = (v7 * w).sum(axis=-1).astype(np.float32)
        return out


class L18SpatialEvaluator:
    def __init__(self, model, fe, lib, tb_ptr, device: torch.device, use_bf16: bool = True,
                 batch_size: int = 6144, out_margin: float = L18_OUT_MARGIN):
        self.model = model
        self.fe = fe
        self.lib = lib
        self.tb_ptr = tb_ptr
        self.device = device
        self.use_bf16 = use_bf16 and (device.type == "mps")
        self.batch_size = batch_size
        self.out_margin = float(out_margin)
        self.stat_w = torch.tensor(NES_STAT_PROB, dtype=torch.float32, device=device)

    @torch.inference_mode()
    def __call__(self, rows: np.ndarray, prev_pieces: np.ndarray, lines: np.ndarray | None = None,
                 alive_masks: np.ndarray | None = None, skip_tb_lookup: bool = False) -> np.ndarray:
        del lines
        n = rows.shape[0]
        if n == 0:
            return np.empty(0, dtype=np.float32)
        if alive_masks is None:
            alive_masks = compute_alive_masks(self.lib, rows, gravity=3, is_30hz=0)
        rows_c = np.ascontiguousarray(rows, dtype=np.uint16)
        pp_c = np.ascontiguousarray(prev_pieces, dtype=np.int32)
        val = np.zeros(n, dtype=np.float32)

        if skip_tb_lookup or self.tb_ptr is None:
            miss_idx = np.flatnonzero(alive_masks != 0)
        else:
            hit = np.empty(n, dtype=np.uint8)
            self.lib.distill_nnb_tb_lookup(
                self.tb_ptr, n,
                rows_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                pp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                val.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            val[alive_masks == 0] = 0.0
            miss_idx = np.flatnonzero((hit == 0) & (alive_masks != 0))

        if len(miss_idx) == 0:
            return val

        # Bucketed MPS batching with int16 H2D transfer, optional bf16 autocast, and deferred .cpu()
        chunks_gpu: list[tuple[np.ndarray, torch.Tensor]] = []
        n_miss = len(miss_idx)
        for s in range(0, n_miss, self.batch_size):
            sub = miss_idx[s:min(n_miss, s + self.batch_size)]
            m = len(sub)
            pad_b = tp._bucket_batch_size(m, self.batch_size) if self.device.type == "mps" else m
            sub_rows = rows_c[sub]
            if pad_b > m:
                padded = np.zeros((pad_b, 20), dtype=np.uint16)
                padded[:m] = sub_rows
                r_i16 = padded.view(np.int16)
            else:
                r_i16 = sub_rows.view(np.int16)
            r_t = torch.from_numpy(r_i16).to(device=self.device, dtype=torch.int32)
            ch = self.fe.extract_spatial_planes(r_t)
            if self.use_bf16:
                # Encoder in bf16 (~1.5x faster), FactoredNnbHead in fp32 (eliminates 0.031 Teq bf16 ULP ties)
                with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                    feat = self.model._encode_features(ch)
                v7 = self.model.head(feat[:m].float())
            else:
                v7 = self.model(ch)[:m]
            v7 = (v7 - self.out_margin).clamp(min=0.0)
            pp = pp_c[sub]
            res = torch.empty(m, dtype=torch.float32, device=self.device)
            sm = torch.from_numpy(pp < 0).to(self.device)
            if sm.any():
                res[sm] = (v7[sm] * self.stat_w).sum(dim=-1)
            if (~sm).any():
                idx = torch.from_numpy(np.clip(pp[~(pp < 0)], 0, 6)).long().to(self.device)
                res[~sm] = v7[~sm].gather(1, idx.unsqueeze(1)).squeeze(1)
            chunks_gpu.append((sub, res))

        for sub, res_t in chunks_gpu:
            val[sub] = res_t.cpu().numpy()
        return val


def classify_strata_vec(ml9, mall, c9h, nh, mad, h_neut: int, high_thresh: int) -> np.ndarray:
    is_neut = (nh == 0) & (c9h == 0) & (ml9 <= h_neut) & (mad <= 2)
    st = np.full(len(ml9), STRATUM_CLEAN_ABOVE, dtype=np.uint8)
    st[nh >= 1] = STRATUM_DIG
    st[mall >= high_thresh] = STRATUM_HIGH_CRISIS
    st[is_neut] = STRATUM_NEUTRAL
    return st


def sample_gameplay_boards_and_parents(
    lib,
    gravity: int,
    h_neut: int,
    high_thresh: int,
    shared_tb_ptr,
    eval_fn,
    gamma: float | None,
    anchor_c9: bool,
    excl,
    targets_val: list[int],
    target_dec: int,
    seed: int,
    pre_seen_val: set[bytes] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Multi-epsilon trajectory sampler with adaptive epsilon shifting & stall breaker."""
    n_slots = 256
    rng = np.random.default_rng(seed)

    val_seen: set[bytes] = set(pre_seen_val) if pre_seen_val else set()
    dec_seen: set[bytes] = set()
    val_rows_list: list[np.ndarray] = []
    val_strata_list: list[int] = []
    dec_rows_list: list[np.ndarray] = []
    dec_piece_list: list[int] = []
    dec_strata_list: list[int] = []

    val_counts = [0, 0, 0, 0]
    dec_counts = [0, 0, 0, 0]
    dec_targets = [0, 0, 0, 0]
    if target_dec > 0:
        dec_targets[0] = (target_dec * 30) // 100
        dec_targets[1] = (target_dec * 25) // 100
        dec_targets[2] = (target_dec * 30) // 100
        dec_targets[3] = target_dec - sum(dec_targets[:3])
        if dec_targets[0] == 0 and target_dec >= 4:
            q4 = target_dec // 4
            dec_targets = [q4, q4, q4, target_dec - 3 * q4]

    n_act_c = ctypes.c_int(0)
    max_waves = 80
    stale_waves = 0
    prev_total = 0

    with managed_session(lib, gravity, 0, -1, 180, shared_tb_ptr) as sess:
        for wave in range(max_waves):
            need_low = (val_counts[0] < targets_val[0] or val_counts[1] < targets_val[1] or
                        dec_counts[0] < dec_targets[0] or dec_counts[1] < dec_targets[1])
            need_high = (val_counts[2] < targets_val[2] or val_counts[3] < targets_val[3] or
                         dec_counts[2] < dec_targets[2] or dec_counts[3] < dec_targets[3])
            if not need_low and not need_high:
                break

            if need_high and not need_low:
                eps_cycle = np.array([0.25, 0.40, 0.55, 0.70], dtype=np.float64)
            elif need_low and not need_high:
                eps_cycle = np.array([0.0, 0.03, 0.08, 0.14], dtype=np.float64)
            else:
                eps_cycle = np.array([0.0, 0.08, 0.22, 0.45], dtype=np.float64)
            eps_by_slot = eps_cycle[np.arange(n_slots) & 3]
            lift_dec_stride = need_high and not need_low

            zeros = np.zeros((n_slots, 20), dtype=np.uint16)
            w_seeds = np.array(
                [((seed + wave * 100003 + g * 10007) & 0xFFFFFFFFFFFFFFFF) for g in range(n_slots)],
                dtype=np.uint64,
            )
            if lib.distill_session_reset(
                sess, n_slots,
                zeros.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                w_seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                1,
            ) != 0:
                raise RuntimeError("distill_session_reset failed")

            cur_boards = np.zeros((n_slots, 20), dtype=np.uint16)
            for ply in range(180):
                val_done = all(val_counts[k] >= targets_val[k] for k in range(4))
                dec_done = len(dec_rows_list) >= target_dec
                if val_done and dec_done:
                    break
                n_cands = lib.distill_session_expand(sess, ctypes.byref(n_act_c))
                if n_cands < 0:
                    raise RuntimeError("distill_session_expand failed")
                n_act = n_act_c.value
                if n_act == 0:
                    break
                act_slots = np.empty(n_act, dtype=np.int32)
                lib.distill_session_get_active_slots(sess, act_slots.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
                offs = np.empty(n_act + 1, dtype=np.int32)
                c_rows = np.empty((n_cands, 20), dtype=np.uint16)
                c_lc = np.empty(n_cands, dtype=np.uint8)
                c_piece = np.empty(n_cands, dtype=np.uint8)
                c_intb = np.empty(n_cands, dtype=np.uint8)
                c_tbval = np.empty(n_cands, dtype=np.float32)
                c_amask = np.empty(n_cands, dtype=np.uint8)
                lib.distill_session_get_cands(
                    sess,
                    offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    c_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    c_lc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    c_piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    c_intb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    c_tbval.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    c_amask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                )

                if ply >= 3 and (not dec_done) and (lift_dec_stride or (ply % 2 == 0)):
                    p_boards = cur_boards[act_slots]
                    ex_hits = excl_contains(lib, excl, p_boards)
                    ml9, mall, c9h, nh, mad = compute_metrics(lib, p_boards)
                    sts = classify_strata_vec(ml9, mall, c9h, nh, mad, h_neut, high_thresh)
                    for a in range(n_act):
                        if ex_hits[a]:
                            continue
                        st = int(sts[a])
                        if st < 4 and dec_counts[st] < dec_targets[st]:
                            key = p_boards[a].tobytes()
                            if key not in dec_seen:
                                dec_seen.add(key)
                                dec_rows_list.append(p_boards[a].copy())
                                dec_piece_list.append(int(c_piece[offs[a]]))
                                dec_strata_list.append(st)
                                dec_counts[st] += 1

                miss = np.flatnonzero(c_intb == 0)
                v_next = c_tbval
                if len(miss) > 0:
                    if anchor_c9:
                        v_next[miss] = eval_fn(
                            c_rows[miss], c_piece[miss].astype(np.int32),
                            20 + c_lc[miss].astype(np.int32),
                            alive_masks=c_amask[miss], skip_tb_lookup=True,
                        )
                    else:
                        v_next[miss] = eval_fn(
                            c_rows[miss], c_piece[miss].astype(np.int32), None,
                            alive_masks=c_amask[miss], skip_tb_lookup=True,
                        )
                rew = NES_REW_TEQ[c_lc]
                if gamma is not None:
                    disc = (PER_LINE_STEP_TIEBREAK * np.power(gamma, c_lc.astype(np.float32))).astype(np.float32)
                    q = rew + disc * v_next
                else:
                    q = rew + v_next

                chosen = np.empty(n_act, dtype=np.int32)
                picked_rows = np.empty((n_act, 20), dtype=np.uint16)
                u_rand = rng.random(n_act)
                for a in range(n_act):
                    s0, s1 = int(offs[a]), int(offs[a + 1])
                    if u_rand[a] < eps_by_slot[act_slots[a]]:
                        ci = int(rng.integers(0, s1 - s0))
                    else:
                        ci = int(np.argmax(q[s0:s1]))
                    chosen[a] = ci
                    picked_rows[a] = c_rows[s0 + ci]
                if lib.distill_session_step(sess, chosen.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))) != 0:
                    raise RuntimeError("distill_session_step failed")
                cur_boards[act_slots] = picked_rows

                if ply >= 2 and (not val_done):
                    ex_hits = excl_contains(lib, excl, picked_rows)
                    ml9, mall, c9h, nh, mad = compute_metrics(lib, picked_rows)
                    sts = classify_strata_vec(ml9, mall, c9h, nh, mad, h_neut, high_thresh)
                    for a in range(n_act):
                        if ex_hits[a]:
                            continue
                        st = int(sts[a])
                        if st < 4 and val_counts[st] < targets_val[st]:
                            key = picked_rows[a].tobytes()
                            if key not in val_seen:
                                val_seen.add(key)
                                val_rows_list.append(picked_rows[a].copy())
                                val_strata_list.append(st)
                                val_counts[st] += 1

            cur_total = sum(val_counts) + len(dec_rows_list)
            gained = cur_total - prev_total
            rem = sum(targets_val[k] - val_counts[k] for k in range(4)) + max(0, target_dec - len(dec_rows_list))
            print(
                f"    [wave {wave + 1}] val=({val_counts[0]}/{targets_val[0]},{val_counts[1]}/{targets_val[1]},"
                f"{val_counts[2]}/{targets_val[2]},{val_counts[3]}/{targets_val[3]}) "
                f"dec={len(dec_rows_list)}/{target_dec} (+{gained})",
                flush=True,
            )
            if rem > 0 and gained < max(5, rem // 200):
                stale_waves += 1
                if stale_waves >= 4:
                    print(f"    [WARN] Sampling stalled after wave {wave + 1} (remaining={rem}); proceeding.", flush=True)
                    break
            else:
                stale_waves = 0
            prev_total = cur_total

    val_rows = np.stack(val_rows_list, axis=0) if val_rows_list else np.empty((0, 20), dtype=np.uint16)
    val_st = np.array(val_strata_list, dtype=np.uint8)
    dec_rows = np.stack(dec_rows_list, axis=0) if dec_rows_list else np.empty((0, 20), dtype=np.uint16)
    dec_p = np.array(dec_piece_list, dtype=np.uint8)
    dec_st = np.array(dec_strata_list, dtype=np.uint8)
    return val_rows, val_st, dec_rows, dec_p, dec_st


def mix_trial_seeds_u64(seed_base: int, board_indices: np.ndarray, k_trials: int) -> np.ndarray:
    """SplitMix64-hashed independent uint64 seeds (zero Weyl-stride shift collisions)."""
    b_u = board_indices.astype(np.uint64)[:, None]
    k_u = np.arange(k_trials, dtype=np.uint64)[None, :]
    z = (np.uint64(seed_base) ^ (b_u * np.uint64(0xBF58476D1CE4E5B9)) ^ (k_u * np.uint64(0x94D049BB133111EB)))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return np.ascontiguousarray(z.reshape(-1), dtype=np.uint64)


def label_crn_values_chunked(
    lib,
    sess,
    rows: np.ndarray,
    strata: np.ndarray,
    anchor_id: int,
    k_trials: int,
    rho: float,
    v_empty: float,
    eval_fn,
    gamma: float | None,
    anchor_c9: bool,
    seed_base: int,
    resume: bool = False,
    ckpt_path: Path | None = None,
) -> np.ndarray:
    """Labels neutral boards noiselessly (S=1, A=V-V0) and non-neutral boards via batched CRN
    with slot-budget chunking, C++ argmax stepping, timeout logging, and verified checkpointing."""
    if k_trials <= 0:
        raise ValueError(f"k_trials must be > 0, got {k_trials}")
    n = len(rows)
    out = np.zeros(n, dtype=VAL_REC_DTYPE)
    out["rows"] = rows
    out["anchorId"] = anchor_id
    out["stratum"] = strata
    out["prevPiece"] = -1

    neut_idx = np.flatnonzero(strata == STRATUM_NEUTRAL)
    if len(neut_idx) > 0:
        ln = np.full(len(neut_idx), 20, dtype=np.int32) if anchor_c9 else None
        vt = eval_fn(rows[neut_idx], np.full(len(neut_idx), -1, dtype=np.int32), ln, skip_tb_lookup=False)
        out["S"][neut_idx] = 1.0
        out["A"][neut_idx] = vt - v_empty
        out["numTrials"][neut_idx] = 0

    crn_idx = np.flatnonzero(strata != STRATUM_NEUTRAL)
    start_cs = 0
    if ckpt_path is not None:
        if not resume:
            ckpt_path.unlink(missing_ok=True)
        elif ckpt_path.is_file():
            with np.load(ckpt_path) as ck:
                same_rows = ("rows" in ck) and np.array_equal(ck["rows"], rows)
                same_meta = (
                    ("k_trials" in ck) and int(ck["k_trials"]) == k_trials
                    and ("anchor_id" in ck) and int(ck["anchor_id"]) == anchor_id
                    and abs(float(ck["rho"]) - rho) < 1e-6
                    and abs(float(ck["v_empty"]) - v_empty) < 1e-4
                )
                if same_rows and same_meta and int(ck["done_crn"]) <= len(crn_idx):
                    out["S"] = ck["S"]
                    out["A"] = ck["A"]
                    out["numTrials"] = ck["numTrials"]
                    start_cs = int(ck["done_crn"])
                    print(f"    Resumed verified CRN checkpoint at {start_cs}/{len(crn_idx)} boards ({ckpt_path.name})", flush=True)
                else:
                    print(f"    [WARN] Ignoring mismatched CRN checkpoint {ckpt_path.name}; restarting cleanly", flush=True)

    # Size chunks by target slot budget (4096 slots saturates MPS with ~4x fewer tail drains)
    chunk_boards = max(64, 4096 // k_trials)
    to_by_st = np.zeros(5, dtype=np.int64)
    tr_by_st = np.zeros(5, dtype=np.int64)

    t0 = time.time()
    n_act_c = ctypes.c_int(0)
    for chunk_i, cs in enumerate(range(start_cs, len(crn_idx), chunk_boards)):
        sub = crn_idx[cs:min(len(crn_idx), cs + chunk_boards)]
        nb = len(sub)
        total_slots = nb * k_trials
        tiled = np.ascontiguousarray(np.repeat(rows[sub], k_trials, axis=0), dtype=np.uint16)
        seeds = mix_trial_seeds_u64(seed_base, sub, k_trials)

        if lib.distill_session_reset(
            sess, total_slots,
            tiled.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            0,
        ) != 0:
            raise RuntimeError("distill_session_reset failed in CRN labeling")

        while True:
            n_cands = lib.distill_session_expand(sess, ctypes.byref(n_act_c))
            if n_cands < 0:
                raise RuntimeError("distill_session_expand failed in CRN labeling")
            n_act = n_act_c.value
            if n_act == 0:
                break
            c_rows = np.empty((n_cands, 20), dtype=np.uint16)
            c_lc = np.empty(n_cands, dtype=np.uint8)
            c_piece = np.empty(n_cands, dtype=np.uint8)
            c_intb = np.empty(n_cands, dtype=np.uint8)
            c_tbval = np.empty(n_cands, dtype=np.float32)
            c_amask = np.empty(n_cands, dtype=np.uint8)
            lib.distill_session_get_cands(
                sess, None,
                c_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                c_lc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                c_piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                c_intb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                c_tbval.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                c_amask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            miss = np.flatnonzero(c_intb == 0)
            v_next = c_tbval
            if len(miss) > 0:
                if anchor_c9:
                    v_next[miss] = eval_fn(
                        c_rows[miss], c_piece[miss].astype(np.int32),
                        20 + c_lc[miss].astype(np.int32),
                        alive_masks=c_amask[miss], skip_tb_lookup=True,
                    )
                else:
                    v_next[miss] = eval_fn(
                        c_rows[miss], c_piece[miss].astype(np.int32), None,
                        alive_masks=c_amask[miss], skip_tb_lookup=True,
                    )
            rew = NES_REW_TEQ[c_lc]
            if gamma is not None:
                disc = (PER_LINE_STEP_TIEBREAK * np.power(gamma, c_lc.astype(np.float32))).astype(np.float32)
                q = np.ascontiguousarray(rew + disc * v_next, dtype=np.float32)
            else:
                q = np.ascontiguousarray(rew + v_next, dtype=np.float32)
            if lib.distill_session_step_argmax(sess, q.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) != 0:
                raise RuntimeError("distill_session_step_argmax failed")

        f_rows = np.empty((total_slots, 20), dtype=np.uint16)
        f_prev = np.empty(total_slots, dtype=np.uint8)
        f_dead = np.empty(total_slots, dtype=np.uint8)
        f_neut = np.empty(total_slots, dtype=np.uint8)
        f_steps = np.empty(total_slots, dtype=np.int32)
        f_lines = np.empty(total_slots, dtype=np.int32)
        f_rew = np.empty(total_slots, dtype=np.float32)
        lib.distill_session_get_results(
            sess,
            f_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            f_prev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            f_dead.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            f_neut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            f_steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            f_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            f_rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        alive_mask = (f_dead == 0)
        timed_out = (f_dead == 0) & (f_neut == 0)
        st_rep = np.repeat(strata[sub], k_trials)
        for st_id in range(1, 5):
            m_st = (st_rep == st_id)
            tr_by_st[st_id] += int(m_st.sum())
            to_by_st[st_id] += int((m_st & timed_out).sum())

        dv = np.zeros(total_slots, dtype=np.float32)
        if np.any(alive_mask):
            ai = np.flatnonzero(alive_mask)
            pp = np.where(f_prev[ai] < 7, f_prev[ai].astype(np.int32), -1)
            fl = np.full(len(ai), 20, dtype=np.int32) if anchor_c9 else None
            dv[ai] = eval_fn(f_rows[ai], pp, fl, skip_tb_lookup=False) - v_empty
        a_trial = np.where(alive_mask, f_rew - (rho / 4.0) * f_lines + dv, f_rew)
        out["S"][sub] = alive_mask.reshape(nb, k_trials).mean(axis=1)
        out["A"][sub] = a_trial.reshape(nb, k_trials).mean(axis=1)
        out["numTrials"][sub] = k_trials

        done_b = min(len(crn_idx), cs + chunk_boards)
        el = time.time() - t0
        rate = ((done_b - start_cs) * k_trials) / max(1e-6, el)
        print(f"    CRN progress: {done_b}/{len(crn_idx)} boards ({el:.1f}s, {rate:.0f} rollouts/s)", flush=True)

        if ckpt_path is not None and (chunk_i % 3 == 2) and done_b < len(crn_idx):
            tmp_ck = ckpt_path.with_name(f"{ckpt_path.name}.tmp.{os.getpid()}.npz")
            try:
                np.savez(
                    tmp_ck, rows=rows, strata=strata, S=out["S"], A=out["A"],
                    numTrials=out["numTrials"], done_crn=np.int64(done_b),
                    k_trials=np.int64(k_trials), anchor_id=np.int64(anchor_id),
                    rho=np.float64(rho), v_empty=np.float64(v_empty),
                )
                os.replace(tmp_ck, ckpt_path)
            except Exception:
                tmp_ck.unlink(missing_ok=True)
                raise

    print(
        f"    CRN timeouts by stratum: clean={100*to_by_st[1]/max(1,tr_by_st[1]):.2f}% "
        f"dig={100*to_by_st[2]/max(1,tr_by_st[2]):.2f}% "
        f"high={100*to_by_st[3]/max(1,tr_by_st[3]):.2f}% "
        f"synth={100*to_by_st[4]/max(1,tr_by_st[4]):.2f}%",
        flush=True,
    )
    if ckpt_path is not None and ckpt_path.exists():
        ckpt_path.unlink(missing_ok=True)
    return out


def label_l18_2ply_k5_decisions(
    lib,
    sess,
    dec_rows: np.ndarray,
    dec_pieces: np.ndarray,
    dec_strata: np.ndarray,
    eval_fn,
    excl,
    max_keep: int,
    gamma: float = 0.980,
    k_top: int = 5,
    chunk_dec: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2-ply k5 selective Q-values for Anchor 2 (10 Hz L18, 5M TB + ConvRowM v3) with
    pre-eval exclusion filtering, exact terminal flags on ALL candidates, median top-k shift,
    and capping strictly below q2_max (never collapsing below a dead top-k trap)."""
    metas_chunks = []
    cands_chunks = []
    cand_offset = 0
    total_kept = 0
    t0 = time.time()

    for cs in range(0, len(dec_rows), chunk_dec):
        if total_kept >= max_keep:
            break
        ce = min(len(dec_rows), cs + chunk_dec)
        p_rows = np.ascontiguousarray(dec_rows[cs:ce], dtype=np.uint16)
        p_pieces = np.ascontiguousarray(dec_pieces[cs:ce], dtype=np.uint8)
        nb = len(p_rows)

        n1 = lib.distill_expand_batch_pairs(
            sess, nb,
            p_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            p_pieces.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if n1 < 0:
            raise RuntimeError("distill_expand_batch_pairs ply-1 failed")
        offs1 = np.empty(nb + 1, dtype=np.int32)
        r1 = np.empty((n1, 20), dtype=np.uint16)
        lc1 = np.empty(n1, dtype=np.uint8)
        intb1 = np.empty(n1, dtype=np.uint8)
        tbv1 = np.empty(n1, dtype=np.float32)
        amask1 = np.empty(n1, dtype=np.uint8)
        lib.distill_get_batch_pairs(
            sess,
            offs1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            r1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            lc1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            intb1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tbv1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            amask1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        ex1 = excl_contains(lib, excl, r1)

        # Filter contaminated or <2-cand decisions BEFORE running ply-1 MPS evals
        valid_dec = []
        keep_cand_mask = np.zeros(n1, dtype=bool)
        for i in range(nb):
            if total_kept + len(valid_dec) >= max_keep:
                break
            s0, s1 = int(offs1[i]), int(offs1[i + 1])
            if s1 - s0 < 2:
                continue
            if np.any(ex1[s0:s1]):
                continue
            valid_dec.append(i)
            keep_cand_mask[s0:s1] = True

        if not valid_dec:
            continue

        counts1 = np.diff(offs1)
        cp1 = np.repeat(p_pieces, counts1).astype(np.int32)
        miss1 = np.flatnonzero(keep_cand_mask & (intb1 == 0))
        v1 = tbv1.copy()
        if len(miss1) > 0:
            v1[miss1] = eval_fn(r1[miss1], cp1[miss1], None, alive_masks=amask1[miss1], skip_tb_lookup=True)
        term1 = (amask1 == 0).astype(np.uint8)
        v1[term1 == 1] = 0.0
        disc1 = (PER_LINE_STEP_TIEBREAK * np.power(gamma, lc1.astype(np.float32))).astype(np.float32)
        q1 = NES_REW_TEQ[lc1] + disc1 * v1

        top_global_indices = []
        for i in valid_dec:
            s0, s1 = int(offs1[i]), int(offs1[i + 1])
            order = np.argsort(-q1[s0:s1])
            kk = min(k_top, s1 - s0)
            for j in range(kk):
                top_global_indices.append(s0 + int(order[j]))

        top_arr = np.array(top_global_indices, dtype=np.int32)
        n_top = len(top_arr)
        p2_boards = np.ascontiguousarray(np.repeat(r1[top_arr], 7, axis=0), dtype=np.uint16)
        p2_pieces = np.ascontiguousarray(np.tile(np.arange(7, dtype=np.uint8), n_top), dtype=np.uint8)
        n2 = lib.distill_expand_batch_pairs(
            sess, n_top * 7,
            p2_boards.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            p2_pieces.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if n2 < 0:
            raise RuntimeError("distill_expand_batch_pairs ply-2 failed")
        offs2 = np.empty(n_top * 7 + 1, dtype=np.int32)
        r2 = np.empty((n2, 20), dtype=np.uint16)
        lc2 = np.empty(n2, dtype=np.uint8)
        intb2 = np.empty(n2, dtype=np.uint8)
        tbv2 = np.empty(n2, dtype=np.float32)
        amask2 = np.empty(n2, dtype=np.uint8)
        lib.distill_get_batch_pairs(
            sess,
            offs2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            r2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            lc2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            intb2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            tbv2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            amask2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        counts2 = np.diff(offs2)
        cp2 = np.repeat(p2_pieces, counts2).astype(np.int32)
        miss2 = np.flatnonzero(intb2 == 0)
        v2 = tbv2.copy()
        if len(miss2) > 0:
            v2[miss2] = eval_fn(r2[miss2], cp2[miss2], None, alive_masks=amask2[miss2], skip_tb_lookup=True)
        v2[amask2 == 0] = 0.0
        disc2 = (PER_LINE_STEP_TIEBREAK * np.power(gamma, lc2.astype(np.float32))).astype(np.float32)
        q2_leaf = NES_REW_TEQ[lc2] + disc2 * v2

        # Vectorized max over ply-2 placements per (top_cand, next_p)
        v_top_flat = np.zeros(n_top * 7, dtype=np.float32)
        non_empty = np.flatnonzero(counts2 > 0)
        if len(non_empty) > 0:
            v_top_flat[non_empty] = np.maximum.reduceat(q2_leaf, offs2[non_empty])
        v_top_2ply = v_top_flat.reshape(n_top, 7)
        cur_p_top = cp1[top_arr]
        exp_v2 = (v_top_2ply * NES_TRANS_PROB[cur_p_top]).sum(axis=1)
        disc_top = (PER_LINE_STEP_TIEBREAK * np.power(gamma, lc1[top_arr].astype(np.float32))).astype(np.float32)
        q_top_2ply = NES_REW_TEQ[lc1[top_arr]] + disc_top * exp_v2

        # Preallocate chunk output arrays
        n_vdec = len(valid_dec)
        n_vcands = sum(int(offs1[i + 1] - offs1[i]) for i in valid_dec)
        m_chunk = np.zeros(n_vdec, dtype=DEC_META_DTYPE)
        c_chunk = np.zeros(n_vcands, dtype=CAND_REC_DTYPE)

        pos_in_top = 0
        c_pos = 0
        for vi, i in enumerate(valid_dec):
            s0, s1 = int(offs1[i]), int(offs1[i + 1])
            m = s1 - s0
            kk = min(k_top, m)
            t_slice = top_arr[pos_in_top:pos_in_top + kk]
            q2_slice = q_top_2ply[pos_in_top:pos_in_top + kk]
            pos_in_top += kk

            q_loc = q1[s0:s1].copy()
            term_loc = term1[s0:s1]
            rew_loc = NES_REW_TEQ[lc1[s0:s1]]

            # Median top-k shift over ALIVE expanded moves only; cap alive non-expanded strictly
            # below max(q2) (and floor at 0.0 so surviving moves never rank below dead -1e-4!).
            alive_top = (term1[t_slice] == 0)
            if np.any(alive_top):
                delta_med = float(np.median(q2_slice[alive_top] - q1[t_slice[alive_top]]))
                ceil_rej = max(0.0, float(q2_slice[alive_top].max()) - 1e-4)
            else:
                delta_med = 0.0
                ceil_rej = 0.0
            exp_mask = np.zeros(m, dtype=bool)
            exp_mask[t_slice - s0] = True
            non_exp_alive = (~exp_mask) & (term_loc == 0)
            if np.any(non_exp_alive):
                q_loc[non_exp_alive] = np.clip(q_loc[non_exp_alive] + delta_med, 0.0, ceil_rej)
            q_loc[t_slice - s0] = q2_slice
            # All terminal moves have exact immediate reward (with tiny -1e-4 tiebreak when rew == 0)
            dead_mask = (term_loc == 1)
            if np.any(dead_mask):
                q_loc[dead_mask] = np.where(rew_loc[dead_mask] > 0.0, rew_loc[dead_mask], -1e-4)

            m_chunk["candOffset"][vi] = cand_offset
            m_chunk["candCount"][vi] = m
            m_chunk["curPiece"][vi] = p_pieces[i]
            m_chunk["anchorId"][vi] = ANCHOR_10HZ_L18
            m_chunk["stratum"][vi] = dec_strata[cs + i]

            c_chunk["rows"][c_pos:c_pos + m] = r1[s0:s1]
            c_chunk["qTeacher"][c_pos:c_pos + m] = q_loc
            c_chunk["lc"][c_pos:c_pos + m] = lc1[s0:s1]
            c_chunk["terminal"][c_pos:c_pos + m] = term_loc
            c_pos += m
            cand_offset += m

        metas_chunks.append(m_chunk)
        cands_chunks.append(c_chunk)
        total_kept += n_vdec

        if total_kept >= max_keep or ce == len(dec_rows) or (cs // chunk_dec) % 4 == 3:
            el = time.time() - t0
            print(f"    L18 2-ply k5 progress: {total_kept}/{max_keep} dec ({el:.1f}s, {total_kept / max(1e-6, el):.0f} dec/s)", flush=True)

    metas = np.concatenate(metas_chunks) if metas_chunks else np.empty(0, dtype=DEC_META_DTYPE)
    cands = np.concatenate(cands_chunks) if cands_chunks else np.empty(0, dtype=CAND_REC_DTYPE)
    return metas, cands


def extract_a6_sd1_decisions(lib, excl, out_dir: Path, split_mode: str, scale: float,
                             resume: bool, require_all_six_val: bool = True) -> None:
    """Extracts wave-disjoint (Wave 2 -> val, Waves 0+1 -> train), deduplicated 2-ply k5
    decisions (parentLines < 56) from sd1 harvest_data.npz using batched vectorized exclusion."""
    val_target = max(1, int(round(2000 * scale)))
    train_target = max(1, int(round(30000 * scale)))
    val_path = out_dir / "dec_a6_val.bin"
    tr_path = out_dir / "dec_a6_train.bin"
    do_val = split_mode in ("val", "all") and not (
        resume and has_valid_existing_file(val_path, b"SRDD0001", max(1, int(0.8 * val_target)))
    )
    do_train = split_mode in ("train", "all") and not (
        resume and has_valid_existing_file(tr_path, b"SRDD0001", max(1, int(0.8 * train_target)))
    )
    if not do_val and not do_train:
        print(f"[Anchor 1 sd1 decisions] --resume: skipping already-complete splits ({split_mode})", flush=True)
        return

    t0 = time.time()
    with np.load(REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_sd1_2ply_c0_c9/c9/harvest_data.npz") as hz:
        offs = hz["d_offsets"]
        prev_p = hz["d_prev_piece"]
        rows = hz["d_rows"]
        lines = hz["d_lines"]
        rew = hz["d_reward_teq"]
        term = hz["d_terminal"]
        qt = hz["d_q_teacher"]

        def rew_to_lc(r_arr: np.ndarray) -> np.ndarray:
            lc = np.zeros(len(r_arr), dtype=np.uint8)
            lc[r_arr > 0.015] = 1
            lc[r_arr > 0.06] = 2
            lc[r_arr > 0.16] = 3
            lc[r_arr > 0.60] = 4
            return lc

        all_lc = rew_to_lc(rew)
        starts = offs[:-1]
        ends = offs[1:]
        has_two = (ends - starts) >= 2
        valid_two = np.flatnonzero(has_two)
        parent_lines = lines[starts[valid_two]] - all_lc[starts[valid_two]].astype(np.int32)
        valid_ids = valid_two[parent_lines < 56]

        val_target = max(1, int(round(2000 * scale)))
        train_target = max(1, int(round(30000 * scale)))

        def build_wave_split(pool_ids: np.ndarray, cap: int, uniform_stride: bool):
            if len(pool_ids) == 0:
                return np.empty(0, dtype=DEC_META_DTYPE), np.empty(0, dtype=CAND_REC_DTYPE)

            # Gather all candidate rows in `pool_ids` for ONE batched exclusion check so
            # uniform striding spans the full 0..55 line distribution after dedup/exclusion!
            p_starts = starts[pool_ids]
            p_ends = ends[pool_ids]
            p_cnts = p_ends - p_starts
            total_c = int(p_cnts.sum())
            flat_idx = np.empty(total_c, dtype=np.int64)
            loc_offs = np.empty(len(pool_ids) + 1, dtype=np.int64)
            loc_offs[0] = 0
            np.cumsum(p_cnts, out=loc_offs[1:])
            for k in range(len(pool_ids)):
                flat_idx[loc_offs[k]:loc_offs[k + 1]] = np.arange(p_starts[k], p_ends[k])
            cand_hits = excl_contains(lib, excl, rows[flat_idx])
            dec_hits = np.add.reduceat(cand_hits.astype(np.int32), loc_offs[:-1])

            # Filter clean & deduplicate identical decisions across the full wave first
            seen_dec: set[bytes] = set()
            clean_ids = []
            clean_best_rows = []
            for k, di in enumerate(pool_ids):
                if dec_hits[k] > 0:
                    continue
                s0, s1 = int(starts[di]), int(ends[di])
                sig = bytes([int(prev_p[di]), min(255, s1 - s0)]) + rows[s0].tobytes() + rows[s1 - 1].tobytes()
                if sig in seen_dec:
                    continue
                seen_dec.add(sig)
                clean_ids.append(int(di))
                best_j = s0 + int(np.argmax(qt[s0:s1]))
                clean_best_rows.append(rows[best_j])

            if not clean_ids:
                return np.empty(0, dtype=DEC_META_DTYPE), np.empty(0, dtype=CAND_REC_DTYPE)

            if len(clean_ids) > cap:
                if uniform_stride:
                    pick = np.linspace(0, len(clean_ids) - 1, num=cap, dtype=np.int64)
                    chosen_ids = [clean_ids[int(p)] for p in pick]
                    best_rows_list = [clean_best_rows[int(p)] for p in pick]
                else:
                    chosen_ids = clean_ids[:cap]
                    best_rows_list = clean_best_rows[:cap]
            else:
                chosen_ids = clean_ids
                best_rows_list = clean_best_rows

            best_rows_arr = np.stack(best_rows_list, axis=0)
            ml9, mall, c9h, nh, mad = compute_metrics(lib, best_rows_arr)
            dec_sts = classify_strata_vec(ml9, mall, c9h, nh, mad, h_neut=4, high_thresh=9)

            chosen_arr = np.array(chosen_ids, dtype=np.int64)
            c_cnts = ends[chosen_arr] - starts[chosen_arr]
            n_out_dec = len(chosen_arr)
            n_out_c = int(c_cnts.sum())
            metas = np.zeros(n_out_dec, dtype=DEC_META_DTYPE)
            cands = np.zeros(n_out_c, dtype=CAND_REC_DTYPE)
            cand_off = 0
            for i, di in enumerate(chosen_ids):
                s0, s1 = int(starts[di]), int(ends[di])
                m = s1 - s0
                metas["candOffset"][i] = cand_off
                metas["candCount"][i] = m
                metas["curPiece"][i] = prev_p[di]
                metas["anchorId"][i] = ANCHOR_10HZ_L19
                metas["stratum"][i] = dec_sts[i]
                cands["rows"][cand_off:cand_off + m] = rows[s0:s1]
                cands["qTeacher"][cand_off:cand_off + m] = qt[s0:s1]
                cands["lc"][cand_off:cand_off + m] = all_lc[s0:s1]
                cands["terminal"][cand_off:cand_off + m] = term[s0:s1]
                cand_off += m
            return metas, cands

        if do_val:
            wave2_ids = valid_ids[valid_ids >= SD1_WAVE2_START]
            val_m, val_c = build_wave_split(wave2_ids, val_target, uniform_stride=True)
            write_dec_file_atomic(val_path, ANCHOR_10HZ_L19, 2, 0, val_m, val_c)
            print(f"[Anchor 1 sd1 val] saved {len(val_m)} dec ({len(val_c)} cands) -> {val_path}", flush=True)

        if do_train:
            # Reload all *_val.bin (including dec_a6_val.bin just written if split_mode=='all')
            if lib.distill_excl_load_dir_val_files(excl, str(out_dir).encode(), 1 if require_all_six_val else 0) < 0:
                raise RuntimeError(f"Failed reloading val exclusions from {out_dir}")
            wave01_ids = valid_ids[valid_ids < SD1_WAVE2_START]
            tr_m, tr_c = build_wave_split(wave01_ids, train_target, uniform_stride=(len(wave01_ids) > train_target * 2))
            write_dec_file_atomic(tr_path, ANCHOR_10HZ_L19, 2, 0, tr_m, tr_c)
            print(f"[Anchor 1 sd1 train] saved {len(tr_m)} dec ({len(tr_c)} cands) -> {tr_path} ({time.time() - t0:.2f}s)", flush=True)


def harvest_anchor_split(
    name: str,
    tag: str,
    split_name: str,
    anchor_id: int,
    max5: int,
    gravity: int,
    h_neut: int,
    high_thresh: int,
    rho_emp: float,
    shared_tb_ptr,
    eval_fn,
    gamma: float | None,
    anchor_c9: bool,
    lib,
    excl,
    out_dir: Path,
    seed: int,
    t_neut: int,
    t_clean: int,
    t_dig: int,
    t_high: int,
    t_synth: int,
    k_trials: int,
    t_dec: int,
    resume: bool,
) -> None:
    val_path = out_dir / f"val_{tag}_{split_name}.bin"
    dec_path = out_dir / f"dec_{tag}_{split_name}.bin"
    req_val_total = t_neut + t_clean + t_dig + t_high + t_synth
    skip_val = resume and has_valid_existing_file(val_path, b"SRDV0001", max(1, int(0.8 * req_val_total)))
    skip_dec = (t_dec == 0) or (resume and has_valid_existing_file(dec_path, b"SRDD0001", max(1, int(0.8 * t_dec))))
    if skip_val and skip_dec:
        print(f"  [{tag} {split_name}] --resume: skipping already-complete outputs", flush=True)
        return

    empty_row = np.zeros((1, 20), dtype=np.uint16)
    v_empty = float(eval_fn(
        empty_row, np.array([-1], dtype=np.int32),
        np.array([20], dtype=np.int32) if anchor_c9 else None,
        skip_tb_lookup=False,
    )[0])
    print(f"\n[{name} | {split_name}] V_teacher(empty)={v_empty:.4f} | hNeut={h_neut} | rho={rho_emp:.4f}", flush=True)

    t0 = time.time()
    eff_t_synth = 0 if skip_val else t_synth
    eff_val_targets = [0, 0, 0, 0] if skip_val else [t_neut, t_clean, t_dig, t_high]
    eff_t_dec = 0 if skip_dec else t_dec
    dec_parent_cap = (eff_t_dec + max(4, eff_t_dec // 5)) if eff_t_dec > 0 else 0

    # If resuming CRN labeling from a verified checkpoint, validate scale, metadata, and excl!
    ckpt = out_dir / f".ckpt_val_{tag}_{split_name}.npz"
    resumed_val_boards = False
    all_rows = np.empty((0, 20), dtype=np.uint16)
    all_st = np.empty(0, dtype=np.uint8)
    min_req_val = max(1, int(0.8 * req_val_total))
    if (not skip_val) and resume and ckpt.is_file():
        with np.load(ckpt) as ck:
            req_keys = ("rows", "strata", "k_trials", "anchor_id", "rho", "v_empty")
            has_keys = all(k in ck for k in req_keys)
            if has_keys:
                ck_rows = ck["rows"]
                meta_ok = (
                    len(ck_rows) >= min_req_val
                    and int(ck["k_trials"]) == k_trials
                    and int(ck["anchor_id"]) == anchor_id
                    and abs(float(ck["rho"]) - rho_emp) < 1e-6
                    and abs(float(ck["v_empty"]) - v_empty) < 1e-4
                    and int(excl_contains(lib, excl, ck_rows).sum()) == 0
                )
                if meta_ok:
                    all_rows = ck_rows.copy()
                    all_st = ck["strata"].copy()
                    resumed_val_boards = True
                    eff_t_synth = 0
                    eff_val_targets = [0, 0, 0, 0]
                    print(f"  [{tag} {split_name}] reusing {len(all_rows)} verified checkpointed boards from {ckpt.name}", flush=True)
                else:
                    print(f"  [{tag} {split_name}] [WARN] Ignoring stale/mismatched checkpoint {ckpt.name}; sampling fresh", flush=True)

    synth_rows = np.empty((eff_t_synth, 20), dtype=np.uint16)
    if eff_t_synth > 0:
        n_synth = lib.distill_sample_synth_tall(
            eff_t_synth, max5, np.uint64(seed + 77777), excl,
            synth_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        if n_synth < 0:
            raise RuntimeError("distill_sample_synth_tall failed")
        synth_rows = synth_rows[:n_synth]
    synth_st = np.full(len(synth_rows), STRATUM_SYNTH_TALL, dtype=np.uint8)
    pre_seen = {synth_rows[i].tobytes() for i in range(len(synth_rows))}

    if sum(eff_val_targets) > 0 or dec_parent_cap > 0:
        gp_rows, gp_st, dec_rows, dec_p, dec_st = sample_gameplay_boards_and_parents(
            lib, gravity, h_neut, high_thresh, shared_tb_ptr, eval_fn, gamma, anchor_c9,
            excl, eff_val_targets, dec_parent_cap, seed, pre_seen_val=pre_seen,
        )
    else:
        gp_rows = np.empty((0, 20), dtype=np.uint16)
        gp_st = np.empty(0, dtype=np.uint8)
        dec_rows = np.empty((0, 20), dtype=np.uint16)
        dec_p = np.empty(0, dtype=np.uint8)
        dec_st = np.empty(0, dtype=np.uint8)

    if not resumed_val_boards:
        all_rows = np.concatenate([gp_rows, synth_rows], axis=0) if len(gp_rows) > 0 else synth_rows
        all_st = np.concatenate([gp_st, synth_st], axis=0) if len(gp_st) > 0 else synth_st
    st_cnts = [int((all_st == s).sum()) for s in range(5)]
    print(
        f"  [{tag} {split_name}] ready {len(all_rows)} val boards "
        f"(neut={st_cnts[0]} clean={st_cnts[1]} dig={st_cnts[2]} high={st_cnts[3]} synth={st_cnts[4]}) "
        f"& {len(dec_rows)} dec parents in {time.time() - t0:.1f}s",
        flush=True,
    )

    with managed_session(lib, gravity, 0, h_neut, 120, shared_tb_ptr) as sess:
        if not skip_val:
            val_recs = label_crn_values_chunked(
                lib, sess, all_rows, all_st, anchor_id, k_trials, rho_emp, v_empty,
                eval_fn, gamma, anchor_c9, seed_base=seed + 1000000, resume=resume, ckpt_path=ckpt,
            )
            write_val_file_atomic(val_path, anchor_id, gravity, 0, h_neut, rho_emp, v_empty, val_recs)
            print(f"  [{tag} {split_name}] saved {len(val_recs)} val records -> {val_path} (total {time.time() - t0:.1f}s)", flush=True)

        if not skip_dec and len(dec_rows) > 0:
            t_d = time.time()
            eff_gamma = 0.980 if gamma is None else gamma
            metas, cands = label_l18_2ply_k5_decisions(
                lib, sess, dec_rows, dec_p, dec_st, eval_fn, excl,
                max_keep=eff_t_dec, gamma=eff_gamma,
            )
            write_dec_file_atomic(dec_path, anchor_id, gravity, 0, metas, cands)
            print(f"  [{tag} {split_name}] saved {len(metas)} dec ({len(cands)} cands) -> {dec_path} ({time.time() - t_d:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor", choices=["a6", "a10", "all"], default="all")
    ap.add_argument("--split", choices=["val", "train", "all"], default="val")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--out-dir", type=str, default="build/cpp_distill/data/phase1")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-partial-val", action="store_true",
                    help="Allow --split=train without all 6 *_val.bin files present")
    ap.add_argument("--no-bf16", action="store_true", help="Disable MPS bf16 autocast (fp32 reference)")
    args = ap.parse_args()
    if not (math.isfinite(args.scale) and 0.0 < args.scale <= 1.0):
        ap.error(f"Invalid --scale {args.scale} (expected finite float in (0, 1])")
    if not args.out_dir:
        ap.error("Empty --out-dir")

    def sc(n: int) -> int:
        return max(1, int(round(n * args.scale)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    use_bf16 = (not args.no_bf16) and (device.type == "mps")
    lib = load_distill_lib()
    fe = BoardFeatureExtractor().to(device)

    splits_to_run = ["val", "train"] if args.split == "all" else [args.split]

    with managed_excl(lib, REPO_ROOT) as excl:
        print(
            f"[harvest_anchors_py] device={device} | bf16={use_bf16} | excl={lib.distill_excl_size(excl)} "
            f"| anchor={args.anchor} | split={args.split} | scale={args.scale}",
            flush=True,
        )

        # Always run ALL requested anchors for `val` first, then load ALL `*_val.bin` into `excl`
        # before running `train` (zero cross-split or cross-anchor leakage!).
        for sp in splits_to_run:
            if sp == "train":
                req_six = 0 if args.allow_partial_val else 1
                n_ex = lib.distill_excl_load_dir_val_files(excl, str(out_dir).encode(), req_six)
                if n_ex < 0:
                    raise RuntimeError(f"Failed loading val files from {out_dir}")
                print(f"[harvest_anchors_py] Loaded all *_val.bin in {out_dir} -> excl={n_ex} keys", flush=True)

            if args.anchor in ("a6", "all"):
                c9 = load_c9(device)
                eval_c9 = C9Evaluator(c9, fe, lib, device, use_bf16=use_bf16)
                if sp == "val":
                    harvest_anchor_split(
                        "Anchor 1: 10 Hz L19 (c9/best.pt)", "a6", "val", ANCHOR_10HZ_L19,
                        max5=6, gravity=2, h_neut=4, high_thresh=9, rho_emp=0.5534,
                        shared_tb_ptr=None, eval_fn=eval_c9, gamma=None, anchor_c9=True,
                        lib=lib, excl=excl, out_dir=out_dir, seed=140100000,
                        t_neut=sc(160), t_clean=sc(130), t_dig=sc(180), t_high=sc(90), t_synth=sc(90),
                        k_trials=32, t_dec=0, resume=args.resume,
                    )
                else:
                    harvest_anchor_split(
                        "Anchor 1: 10 Hz L19 (c9/best.pt)", "a6", "train", ANCHOR_10HZ_L19,
                        max5=6, gravity=2, h_neut=4, high_thresh=9, rho_emp=0.5534,
                        shared_tb_ptr=None, eval_fn=eval_c9, gamma=None, anchor_c9=True,
                        lib=lib, excl=excl, out_dir=out_dir, seed=120100000,
                        t_neut=sc(3000), t_clean=sc(2400), t_dig=sc(3300), t_high=sc(1650), t_synth=sc(1650),
                        k_trials=8, t_dec=0, resume=args.resume,
                    )
                extract_a6_sd1_decisions(
                    lib, excl, out_dir, sp, args.scale, args.resume,
                    require_all_six_val=(not args.allow_partial_val),
                )
                del eval_c9, c9
                if device.type == "mps":
                    torch.mps.empty_cache()

            if args.anchor in ("a10", "all"):
                l18_m = load_l18_spatial(device)
                tb18_path = str(
                    REPO_ROOT / "experimental/das_tablebase/data/l18_nnb/dig_arch_lab/tb_spatial_g980_v3_m250.nnb.tb.bin"
                )
                with managed_nnb_tb(lib, tb18_path) as tb_ptr:
                    eval_l18 = L18SpatialEvaluator(l18_m, fe, lib, tb_ptr, device, use_bf16=use_bf16)
                    if sp == "val":
                        harvest_anchor_split(
                            "Anchor 2: 10 Hz L18 (5M TB + ConvRowM v3)", "a10", "val", ANCHOR_10HZ_L18,
                            max5=10, gravity=3, h_neut=5, high_thresh=11, rho_emp=0.7560,
                            shared_tb_ptr=tb_ptr, eval_fn=eval_l18, gamma=0.980, anchor_c9=False,
                            lib=lib, excl=excl, out_dir=out_dir, seed=140200000,
                            t_neut=sc(160), t_clean=sc(130), t_dig=sc(180), t_high=sc(90), t_synth=sc(90),
                            k_trials=32, t_dec=sc(1000), resume=args.resume,
                        )
                    else:
                        harvest_anchor_split(
                            "Anchor 2: 10 Hz L18 (5M TB + ConvRowM v3)", "a10", "train", ANCHOR_10HZ_L18,
                            max5=10, gravity=3, h_neut=5, high_thresh=11, rho_emp=0.7560,
                            shared_tb_ptr=tb_ptr, eval_fn=eval_l18, gamma=0.980, anchor_c9=False,
                            lib=lib, excl=excl, out_dir=out_dir, seed=120200000,
                            t_neut=sc(3000), t_clean=sc(2400), t_dig=sc(3300), t_high=sc(1650), t_synth=sc(1650),
                            k_trials=8, t_dec=sc(12000), resume=args.resume,
                        )
                del eval_l18, l18_m
                if device.type == "mps":
                    torch.mps.empty_cache()


if __name__ == "__main__":
    main()
