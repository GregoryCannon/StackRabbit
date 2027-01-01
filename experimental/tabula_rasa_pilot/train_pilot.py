#!/usr/bin/env python3
"""Minimal Option A (Tabula Rasa) NNB NES Tetris RL pilot on Apple Silicon MPS.

Zero prescriptive priors:
  - Inputs: 3 spatial planes (filled, coord_row, coord_col) + 6 raw game-state globals
    (remaining lines / max_lines, one-hot(next_lines % 4), gravity regime indicator), plus
    4 dedicated DAS charge globals ([das/16, 1[das<=5], 1[das>=10], 1[das>=15]]) in das_qt mode.
  - Architecture: ConvRowTransformer (s, rc_s, m, rc_m, or rc_l) + distributional HL-Gauss
    head predicting undiscounted remaining NES score (gamma = 1.0) in start-level Tetris units.
  - Loop: Lockstep C++ self-play (.dylib via ctypes) -> top-K Q-spread Boltzmann exploration
    with greedy tier -> backward TD(lambda) with regret-scaled trace cutting & batched EMA
    target valuation -> uniform replay training.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Union

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experimental" / "dig_arch_lab"))

from data import BoardFeatureExtractor  # noqa: E402
from models import ConvRowTransformer, count_params  # noqa: E402

BOARD_ROWS = 20
BOARD_WIDTH = 10
NUM_PIECES = 7
MAX_PLACEMENTS = 256
SCORE_UNIT_L18_TETRIS = 22800.0
DEAD_SPAWN_TIEBREAK = -1.0e-4
BURST_REGRET_SENTINEL = 1.0e6
MASKED_Q_SENTINEL = -1.0e9
VALID_VALUE_MODES = ("prev_piece", "next_piece")
VALID_SEARCH_MODES = ("1ply", "full_2ply")
VALID_MODEL_SIZES = ("s", "rc_s", "m", "rc_m", "rc_l", "rc_xs3", "rc_xs2", "rc_pico")
VALID_INPUT_SPEEDS = ("10hz", "12hz", "30hz", "das_qt", "das_qt_rt18")
# Matches selfplay_env.cpp::PilotInputMode (0..2 = InputSpeed, 3 = DasQt, 4 = DasQtRt18).
INPUT_SPEED_TO_CODE = {"10hz": 0, "30hz": 1, "12hz": 2, "das_qt": 3, "das_qt_rt18": 4}
MAX_RT_PLANS_PER_GAME = MAX_PLACEMENTS + 96  # DAS_MAX_LOCK_MOVES + DAS_MAX_ADJ_STATES


def is_das_input_speed(input_speed: str) -> bool:
    return input_speed in ("das_qt", "das_qt_rt18")


def is_rt18_input_speed(input_speed: str) -> bool:
    return input_speed == "das_qt_rt18"
BASE_GLOBAL_DIM = 6
DAS_GLOBAL_DIM = 10
DAS_SCALAR_GLOBAL_DIM = 7
DAS_MAX_CHARGE = 16
DAS_FULL_THRESHOLD = 15
DAS_MID_THRESHOLD = 10
VALID_DAS_ENCODINGS = ("scalar1", "legacy4")
# Precomputed (17, 4) float32 LUT for legacy4 DAS globals [das/16, 1[das<=5], 1[das>=10], 1[das>=15]].
_DAS_FEAT_LUT_NP = np.array(
    [
        [float(d) / float(DAS_MAX_CHARGE), float(d <= 5), float(d >= 10), float(d >= 15)]
        for d in range(DAS_MAX_CHARGE + 1)
    ],
    dtype=np.float32,
)
# Precomputed (17, 1) float32 LUT for canonical scalar1 DAS encoding:
# max(0.0, min(1.0, (d - 5) / 10)), collapsing 0..5 -> 0.0 and 15..16 -> 1.0.
_DAS_SCALAR_FEAT_LUT_NP = np.array(
    [[max(0.0, min(1.0, (float(d) - 5.0) / 10.0))] for d in range(DAS_MAX_CHARGE + 1)],
    dtype=np.float32,
)
# Matches experimental/das_tablebase/das_rt_move_gen.hpp::MOVE_FLAG_*.
MOVE_FLAG_SLOW_TAP = 1 << 0
MOVE_FLAG_QUICKTAP = 1 << 1
MOVE_FLAG_POLE_VAULT = 1 << 2
MOVE_FLAG_TUCK = 1 << 3
MOVE_FLAG_WALL_CHARGE = 1 << 4

ReplayBatch = Union[
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]


def das_global_dim_for_encoding(das_encoding: str) -> int:
    if das_encoding == "scalar1":
        return DAS_SCALAR_GLOBAL_DIM
    if das_encoding == "legacy4":
        return DAS_GLOBAL_DIM
    raise ValueError(f"Unsupported das_encoding={das_encoding!r} (expected one of {VALID_DAS_ENCODINGS})")


def das_feature_lut(das_encoding: str) -> np.ndarray:
    """Returns a read-only `(17, K)` float32 LUT for the requested DAS encoding."""
    if das_encoding == "scalar1":
        lut = _DAS_SCALAR_FEAT_LUT_NP.view()
    elif das_encoding == "legacy4":
        lut = _DAS_FEAT_LUT_NP.view()
    else:
        raise ValueError(f"Unsupported das_encoding={das_encoding!r} (expected one of {VALID_DAS_ENCODINGS})")
    lut.setflags(write=False)
    return lut


def das_encoding_for_global_dim(global_dim: int) -> str:
    gd = int(global_dim)
    if gd == DAS_SCALAR_GLOBAL_DIM:
        return "scalar1"
    if gd == DAS_GLOBAL_DIM:
        return "legacy4"
    if gd == BASE_GLOBAL_DIM:
        return "none"
    raise ValueError(
        f"Unsupported model.global_dim={gd} (expected {BASE_GLOBAL_DIM}, {DAS_SCALAR_GLOBAL_DIM}, or {DAS_GLOBAL_DIM})"
    )


def model_uses_das_globals(model: Any) -> bool:
    """Returns True for DAS-enabled models (global_dim=7 or 10), False for base (global_dim=6)."""
    return das_encoding_for_global_dim(int(getattr(model, "global_dim", BASE_GLOBAL_DIM))) != "none"


def model_accepts_das_input(model: Any) -> bool:
    """Returns True when model consumes explicit das_u8 (embedded DAS globals or FactorizedDasModel)."""
    if bool(getattr(model, "is_factorized_das", False)):
        return True
    return model_uses_das_globals(model)


def describe_model_das_mode(model: Any) -> str:
    """Concise diagnostic string describing a model's DAS input interface."""
    gdim = int(getattr(model, "global_dim", BASE_GLOBAL_DIM))
    is_fact = bool(getattr(model, "is_factorized_das", False))
    return (
        f"model(accepts_das={model_accepts_das_input(model)}, "
        f"is_factorized_das={is_fact}, global_dim={gdim})"
    )


def _full_das_mask_np(arr: np.ndarray, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    """Validates integer DAS array shape and [0, DAS_MAX_CHARGE] range; returns float32 mask (das >= 15)."""
    das_arr = checked_int_array(arr, np.uint8, name)
    if das_arr.shape != expected_shape:
        raise ValueError(f"{name} shape {das_arr.shape} != expected {expected_shape}")
    if das_arr.size > 0 and int(das_arr.max()) > DAS_MAX_CHARGE:
        raise ValueError(f"{name} max value {int(das_arr.max())} > DAS_MAX_CHARGE ({DAS_MAX_CHARGE})")
    return (das_arr >= DAS_FULL_THRESHOLD).astype(np.float32)


def apply_sibling_full_das_mask(
    sib_das_np: np.ndarray,
    valid_m: torch.Tensor,
    best_j_t: torch.Tensor,
    device: torch.device,
    *,
    name: str = "sib_das",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masks sibling candidates to das >= 15 and disables pairwise diff if best_j is low-DAS."""
    expected = (int(valid_m.shape[0]), int(valid_m.shape[1]))
    sib_full_m = torch.from_numpy(_full_das_mask_np(sib_das_np, expected, name)).to(device=device)
    bj_full_ok = sib_full_m.gather(1, best_j_t.unsqueeze(1)).squeeze(1)
    diff_valid_m = valid_m * sib_full_m
    has_pair_t = ((diff_valid_m.sum(dim=1) >= 2.0) & (bj_full_ok > 0.5)).to(dtype=torch.float32)
    return diff_valid_m, has_pair_t


def filter_anchor_full_das(anc_data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Filters an anchor payload strictly to full-DAS (das >= 15) boards."""
    for req in ("b_rows", "b_lines", "b_level", "b_v7", "b_v7_mask", "b_das"):
        if req not in anc_data:
            raise KeyError(f"DAS-free anchor payload missing required key {req!r}")
    rows = anc_data["b_rows"]
    if rows.ndim != 2:
        raise ValueError(f"Invalid anchor b_rows shape: {rows.shape}")
    n = int(rows.shape[0])
    das_arr = checked_int_array(anc_data["b_das"], np.uint8, "anchor.b_das")
    if das_arr.shape != (n,):
        raise ValueError(f"Anchor b_das shape {das_arr.shape} != ({n},)")
    if das_arr.size > 0 and int(das_arr.max()) > DAS_MAX_CHARGE:
        raise ValueError(f"Anchor b_das max value {int(das_arr.max())} > DAS_MAX_CHARGE ({DAS_MAX_CHARGE})")
    keep = np.flatnonzero(das_arr >= DAS_FULL_THRESHOLD)
    if keep.size == 0:
        raise ValueError("No anchor boards remain after filtering to das >= 15 for --das-encoding none")
    out: dict[str, np.ndarray] = {}
    for k, arr in anc_data.items():
        if isinstance(arr, np.ndarray) and arr.ndim >= 1 and int(arr.shape[0]) == n:
            out[k] = arr[keep]
        else:
            out[k] = arr
    return out


def summarize_episode_das_stats(
    completed_das: list["EpisodeDasStats"], total_moves: int
) -> dict[str, float]:
    """Aggregates per-episode EpisodeDasStats into move-weighted diagnostic rates."""
    denom = max(1, int(total_moves))
    tot_qt = sum(int(d.qtMoves) for d in completed_das)
    tot_low_das = sum(int(d.lowDasMoves) for d in completed_das)
    tot_wc = sum(int(d.wallChargeMoves) for d in completed_das)
    tot_inc_das = sum(int(d.incomingDasSum) for d in completed_das)
    return {
        "qt_move_pct": round(float(100.0 * tot_qt / denom), 2),
        "low_das_pct": round(float(100.0 * tot_low_das / denom), 2),
        "wall_charge_pct": round(float(100.0 * tot_wc / denom), 2),
        "mean_incoming_das": round(float(tot_inc_das / denom), 2),
    }
# Exact NES piece transition numerators / 64 in PIECE_CHARS (I, O, L, J, T, S, Z) order
# (bit-identical to experimental/das_tablebase/core_20row.hpp::NES_TRANSITION_NUM).
NES_TRANSITION_NUM = np.array(
    [
        [2, 10, 10, 10, 10, 12, 10],  # I
        [10, 4, 10, 10, 10, 10, 10],  # O
        [10, 10, 2, 10, 12, 10, 10],  # L
        [10, 10, 10, 2, 12, 10, 10],  # J
        [10, 10, 10, 10, 2, 10, 12],  # T
        [10, 10, 10, 10, 10, 4, 10],  # S
        [10, 10, 10, 12, 10, 10, 2],  # Z
    ],
    dtype=np.float32,
)
NES_TRANSITION_PROB = (NES_TRANSITION_NUM / 64.0).astype(np.float32)
# Exact NES spawn-row bitmasks (rows 0 and 1, col c = bit 1 << (9 - c)) for I, O, L, J, T, S, Z
# matching experimental/das_tablebase/core_20row.hpp::PIECES_20[p].rows[0] at SPAWN_COL=3, initialY.
NES_SPAWN_ROW0_MASK = np.array([0x078, 0x030, 0x038, 0x038, 0x038, 0x018, 0x030], dtype=np.uint16)
NES_SPAWN_ROW1_MASK = np.array([0x000, 0x030, 0x020, 0x008, 0x010, 0x030, 0x018], dtype=np.uint16)
_NES_PROB_DEVICE_CACHE: dict[str, torch.Tensor] = {}


def get_nes_transition_tensor(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _NES_PROB_DEVICE_CACHE.get(key)
    if t is None:
        t = torch.from_numpy(NES_TRANSITION_PROB).to(device=device, dtype=torch.float32)
        _NES_PROB_DEVICE_CACHE[key] = t
    return t
INFER_BATCH_BUCKETS = (
    64,
    128,
    256,
    512,
    1024,
    1536,
    2048,
    2560,
    3072,
    4096,
    5120,
    5632,
    6144,
    7168,
    8192,
)
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def validate_safe_name(name: str, label: str) -> str:
    if not name or name in (".", "..") or not SAFE_NAME_RE.fullmatch(name):
        raise ValueError(f"Invalid {label} {name!r}: must be a single safe path segment")
    return name


def atomic_json_save(payload: Any, path: Path) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def check_or_clean_run_dir(target_dir: Path, overwrite: bool, extra_subdirs: list[str] | None = None) -> None:
    """Prevents silent clobbering of existing checkpoints/logs unless overwrite=True."""
    artifact_names = (
        "latest.pt",
        "best.pt",
        "best_ema.pt",
        "init_warmstart.pt",
        "warmstart_summary.json",
        "harvest_data.npz",
        "harvest_stats.json",
        "metrics.jsonl",
        "leaderboard.jsonl",
        "config.json",
        "suite_config.json",
        "final_shootout.json",
        "distill_summary.json",
    )
    dirs = [target_dir]
    if extra_subdirs:
        dirs.extend(target_dir / sub for sub in extra_subdirs)
    existing = [d / fn for d in dirs if d.exists() for fn in artifact_names if (d / fn).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing artifacts in {target_dir} "
            f"(found {len(existing)} file(s), e.g. {existing[0].name}); pass --overwrite or use a new name"
        )
    if overwrite:
        for p in existing:
            p.unlink(missing_ok=True)


class EpisodeSummary(ctypes.Structure):
    _fields_ = [
        ("gameIdx", ctypes.c_int32),
        ("score", ctypes.c_int32),
        ("lines", ctypes.c_int32),
        ("pieces", ctypes.c_int32),
        ("singles", ctypes.c_int32),
        ("doubles", ctypes.c_int32),
        ("triples", ctypes.c_int32),
        ("tetrises", ctypes.c_int32),
        ("startLines", ctypes.c_int32),
        ("toppedOut", ctypes.c_uint8),
        ("hitLineCap", ctypes.c_uint8),
        ("wasSeeded", ctypes.c_uint8),
        ("nextPiece", ctypes.c_uint8),
        ("tetrisWellCol", ctypes.c_int32 * BOARD_WIDTH),
        ("cleanWellCol", ctypes.c_int32 * BOARD_WIDTH),
    ]


assert ctypes.sizeof(EpisodeSummary) == 120


class EpisodeDasStats(ctypes.Structure):
    """Per-episode DAS+QT diagnostics (lowDasMoves counts endings with dasAfter < 15)."""

    _fields_ = [
        ("gameIdx", ctypes.c_int32),
        ("qtMoves", ctypes.c_int32),
        ("lowDasMoves", ctypes.c_int32),
        ("wallChargeMoves", ctypes.c_int32),
        ("incomingDasSum", ctypes.c_int32),
    ]


assert ctypes.sizeof(EpisodeDasStats) == 20


def ensure_env_dylib() -> Path:
    src = Path(__file__).resolve().parent / "selfplay_env.cpp"
    dylib = REPO_ROOT / "build" / "py_dylibs" / "libtabula_rasa_env.dylib"
    deps = [
        src,
        REPO_ROOT / "experimental" / "das_tablebase" / "core_20row.hpp",
        REPO_ROOT / "experimental" / "das_tablebase" / "board_key.hpp",
        REPO_ROOT / "experimental" / "das_tablebase" / "das_rt_move_gen.hpp",
    ]
    need_build = not dylib.exists()
    if not need_build:
        m_dylib = dylib.stat().st_mtime
        if any(p.stat().st_mtime > m_dylib for p in deps):
            need_build = True
    if need_build:
        dylib.parent.mkdir(parents=True, exist_ok=True)
        tmp_dylib = dylib.with_name(f"{dylib.stem}.{os.getpid()}.tmp.dylib")
        cmd = [
            "clang++",
            "-O3",
            "-march=native",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            "-I",
            str(REPO_ROOT),
            "-I",
            str(REPO_ROOT / "src"),
            str(src),
            "-o",
            str(tmp_dylib),
        ]
        print(f"[build] {' '.join(cmd)}", flush=True)
        try:
            subprocess.run(cmd, cwd=REPO_ROOT, check=True)
            os.replace(tmp_dylib, dylib)
        finally:
            if tmp_dylib.exists():
                tmp_dylib.unlink(missing_ok=True)
    return dylib


def load_env_lib() -> ctypes.CDLL:
    dylib = ensure_env_dylib()
    lib = ctypes.CDLL(str(dylib))

    lib.tr_env_create_v3.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.tr_env_create_v3.restype = ctypes.c_void_p

    lib.tr_env_create_v2.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_uint64,
    ]
    lib.tr_env_create_v2.restype = ctypes.c_void_p

    lib.tr_env_create_ex2.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
    ]
    lib.tr_env_create_ex2.restype = ctypes.c_void_p

    lib.tr_env_create_ex.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_uint64,
    ]
    lib.tr_env_create_ex.restype = ctypes.c_void_p

    lib.tr_env_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_uint64,
    ]
    lib.tr_env_create.restype = ctypes.c_void_p

    lib.tr_env_destroy.argtypes = [ctypes.c_void_p]
    lib.tr_env_destroy.restype = None

    lib.tr_env_set_seed_frac.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.tr_env_set_seed_frac.restype = ctypes.c_int

    lib.tr_env_set_scaffold.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_int, ctypes.c_float]
    lib.tr_env_set_scaffold.restype = ctypes.c_int

    lib.tr_env_set_start_pool.argtypes = [
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.tr_env_set_start_pool.restype = ctypes.c_int

    lib.tr_env_set_start_pool_das.argtypes = [
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.tr_env_set_start_pool_das.restype = ctypes.c_int

    lib.tr_env_reset_from_boards.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(EpisodeSummary),
    ]
    lib.tr_env_reset_from_boards.restype = ctypes.c_int

    lib.tr_env_reset_from_boards_das.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(EpisodeSummary),
    ]
    lib.tr_env_reset_from_boards_das.restype = ctypes.c_int

    lib.tr_env_set_seed_well_range.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.tr_env_set_seed_well_range.restype = ctypes.c_int

    lib.tr_env_set_init_das.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.tr_env_set_init_das.restype = ctypes.c_int

    lib.tr_env_get_das_charge.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.tr_env_get_das_charge.restype = ctypes.c_int

    lib.tr_env_reset_all.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
    lib.tr_env_reset_all.restype = ctypes.c_int

    lib.tr_env_expand.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.tr_env_expand.restype = ctypes.c_int

    lib.tr_env_expand_das.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.tr_env_expand_das.restype = ctypes.c_int

    lib.tr_env_select_boltzmann.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.tr_env_select_boltzmann.restype = ctypes.c_int

    lib.tr_env_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(EpisodeSummary),
    ]
    lib.tr_env_step.restype = ctypes.c_int

    lib.tr_env_step_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(EpisodeSummary),
        ctypes.POINTER(EpisodeDasStats),
    ]
    lib.tr_env_step_ex.restype = ctypes.c_int

    lib.tr_env_score_rt_plans.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.tr_env_score_rt_plans.restype = ctypes.c_int

    lib.tr_env_score_rt_plans_masked.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.tr_env_score_rt_plans_masked.restype = ctypes.c_int

    lib.tr_dedup_boards.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.tr_dedup_boards.restype = ctypes.c_int

    lib.tr_dedup_boards_das.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.tr_dedup_boards_das.restype = ctypes.c_int

    lib.tr_env_step_rt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(EpisodeSummary),
        ctypes.POINTER(EpisodeDasStats),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.tr_env_step_rt.restype = ctypes.c_int

    lib.tr_env_step_rt_with_overrides.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(EpisodeSummary),
        ctypes.POINTER(EpisodeDasStats),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.tr_env_step_rt_with_overrides.restype = ctypes.c_int

    lib.tr_env_get_board_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.tr_env_get_board_stats.restype = ctypes.c_int

    lib.tr_env_get_cur_pieces.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.tr_env_get_cur_pieces.restype = ctypes.c_int
    lib.tr_env_mark_done.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.tr_env_mark_done.restype = ctypes.c_int

    lib.tr_env_get_rt_plan_best_cands.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.tr_env_get_rt_plan_best_cands.restype = ctypes.c_int

    lib.tr_env_expand_2ply.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.tr_env_expand_2ply.restype = ctypes.c_int

    lib.tr_env_expand_2ply_das.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.tr_env_expand_2ply_das.restype = ctypes.c_int

    lib.tr_env_reduce_2ply.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.tr_env_reduce_2ply.restype = ctypes.c_int

    lib.tr_env_reduce_2ply_v7.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.tr_env_reduce_2ply_v7.restype = ctypes.c_int
    return lib


class CppBatchEnv:
    """Zero-copy NumPy wrapper around libtabula_rasa_env.dylib."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        num_games: int,
        max_lines: int,
        max_pieces: int,
        seed_frac: float,
        seed: int,
        *,
        start_level: int = 18,
        fixed_level: bool = False,
        base_lines: int = 0,
        seed_max_h: int | None = None,
        target_well: int = -1,
        off_target_tet_mult: float = 1.0,
        input_speed: str = "10hz",
        stationary: bool = False,
        seed_well_range: tuple[int, int] | None = None,
    ) -> None:
        validate_base_lines(int(start_level), bool(fixed_level), int(base_lines))
        eff_seed_max_h = (5 if int(start_level) >= 19 else 7) if seed_max_h is None else int(seed_max_h)
        self.handle = None
        self.lib = lib
        self.num_games = int(num_games)
        self.max_lines = int(max_lines)
        self.start_level = int(start_level)
        self.fixed_level = bool(fixed_level)
        self.base_lines = int(base_lines)
        self.stationary = bool(stationary)
        if input_speed not in INPUT_SPEED_TO_CODE:
            raise ValueError(f"Unsupported input_speed={input_speed!r} (expected one of {VALID_INPUT_SPEEDS})")
        if self.stationary and not self.fixed_level:
            raise ValueError("stationary=True requires fixed_level=True")
        if self.stationary and self.base_lines != 0:
            raise ValueError(f"stationary=True requires base_lines=0, got {self.base_lines}")
        if self.stationary and self.max_lines != 0:
            raise ValueError(f"stationary=True requires max_lines=0, got {self.max_lines}")
        if (not self.stationary) and self.max_lines <= 0:
            raise ValueError(f"stationary=False requires max_lines > 0, got {self.max_lines}")
        if seed_well_range is not None:
            if len(seed_well_range) != 2:
                raise ValueError(f"seed_well_range must be a (min_col, max_col) pair, got {seed_well_range!r}")
            wmin, wmax = int(seed_well_range[0]), int(seed_well_range[1])
            if int(target_well) >= 0:
                raise ValueError(
                    f"Cannot combine target_well={target_well} with seed_well_range={seed_well_range!r}"
                )
            if wmin < 0 or wmax < wmin or wmax >= BOARD_WIDTH:
                raise ValueError(f"Invalid seed_well_range={seed_well_range!r} (expected 0 <= min <= max <= 9)")
        self.input_speed = input_speed
        self.use_das = is_das_input_speed(self.input_speed)
        self.is_rt18 = is_rt18_input_speed(self.input_speed)
        self.max_cands = max(self.num_games * 512, 1024) if self.is_rt18 else self.num_games * MAX_PLACEMENTS
        self.max_rt_plans = self.num_games * MAX_RT_PLANS_PER_GAME if self.is_rt18 else 0
        self.handle = lib.tr_env_create_v3(
            self.num_games,
            self.max_lines,
            int(max_pieces),
            self.start_level,
            1 if self.fixed_level else 0,
            self.base_lines,
            float(seed_frac),
            eff_seed_max_h,
            int(target_well),
            float(off_target_tet_mult),
            INPUT_SPEED_TO_CODE[self.input_speed],
            0 if self.stationary else 1,
            int(seed),
        )
        if not self.handle:
            raise RuntimeError("tr_env_create_v3 failed (invalid arguments or allocation error)")
        try:
            if seed_well_range is not None:
                self.set_seed_well_range(int(seed_well_range[0]), int(seed_well_range[1]))
                self.reset_all(int(seed), force_vanilla=False)

            self.offsets = np.zeros(self.num_games + 1, dtype=np.int32)
            self.rows = np.empty((self.max_cands, BOARD_ROWS), dtype=np.uint16)
            self.piece = np.empty(self.max_cands, dtype=np.uint8)
            self.lines = np.empty(self.max_cands, dtype=np.int32)
            self.level = np.empty(self.max_cands, dtype=np.int32)
            self.reward = np.empty(self.max_cands, dtype=np.float32)
            self.terminal = np.empty(self.max_cands, dtype=np.uint8)
            self.hit_line_cap = np.empty(self.max_cands, dtype=np.uint8)
            self.das = np.full(self.max_cands, DAS_MAX_CHARGE, dtype=np.uint8)
            self.move_flags = np.zeros(self.max_cands, dtype=np.uint8)
            self.cur_das = np.full(self.num_games, DAS_MAX_CHARGE, dtype=np.uint8)
            self.chosen = np.empty(self.num_games, dtype=np.int32)
            self.regret = np.empty(self.num_games, dtype=np.float32)
            self.max_h = np.empty(self.num_games, dtype=np.uint8)
            self.num_holes = np.empty(self.num_games, dtype=np.uint8)
            self.cur_pieces = np.full(self.num_games, 0xFF, dtype=np.uint8)
            self.summaries = (EpisodeSummary * self.num_games)()
            self.das_stats = (EpisodeDasStats * self.num_games)()
            if self.is_rt18:
                self.plan_offsets = np.zeros(self.num_games + 1, dtype=np.int32)
                self.plan_q = np.empty(self.max_rt_plans, dtype=np.float32)
                self.chosen_cand_local = np.zeros(self.num_games, dtype=np.int32)
            else:
                self.plan_offsets = None
                self.plan_q = None
                self.chosen_cand_local = None
        except BaseException:
            self.close()
            raise
        self._p2_cap_pairs = 0
        self._p2_cap_cands = 0
        self._p2_slot_offsets: np.ndarray | None = None
        self._p2_rows: np.ndarray | None = None
        self._p2_piece: np.ndarray | None = None
        self._p2_lines: np.ndarray | None = None
        self._p2_level: np.ndarray | None = None
        self._p2_reward: np.ndarray | None = None
        self._p2_terminal: np.ndarray | None = None
        self._p2_hit_cap: np.ndarray | None = None
        self._p2_das: np.ndarray | None = None

    def __enter__(self) -> "CppBatchEnv":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def close(self) -> None:
        if self.handle:
            self.lib.tr_env_destroy(self.handle)
            self.handle = None

    def __del__(self) -> None:
        self.close()

    def _check_open(self) -> None:
        if not self.handle:
            raise RuntimeError("CppBatchEnv handle is closed")

    def set_seed_frac(self, seed_frac: float) -> None:
        self._check_open()
        rc = self.lib.tr_env_set_seed_frac(self.handle, float(seed_frac))
        if rc != 0:
            raise ValueError(f"tr_env_set_seed_frac rejected seed_frac={seed_frac}")

    def set_scaffold(self, seed_frac: float, target_well: int, off_target_tet_mult: float) -> None:
        self._check_open()
        rc = self.lib.tr_env_set_scaffold(
            self.handle, float(seed_frac), int(target_well), float(off_target_tet_mult)
        )
        if rc != 0:
            raise ValueError(
                f"tr_env_set_scaffold rejected seed_frac={seed_frac}, target_well={target_well}, "
                f"off_target_tet_mult={off_target_tet_mult}"
            )

    def set_seed_well_range(self, min_col: int, max_col: int) -> None:
        self._check_open()
        rc = self.lib.tr_env_set_seed_well_range(self.handle, int(min_col), int(max_col))
        if rc != 0:
            raise ValueError(f"tr_env_set_seed_well_range rejected min_col={min_col}, max_col={max_col}")

    def set_init_das(self, init_das: int) -> None:
        """Sets starting DAS charge [0..16] applied on subsequent resets (ignored in periodic modes)."""
        self._check_open()
        rc = self.lib.tr_env_set_init_das(self.handle, int(init_das))
        if rc != 0:
            raise ValueError(f"tr_env_set_init_das rejected init_das={init_das} (expected 0..{DAS_MAX_CHARGE})")

    def get_das_charge(self) -> np.ndarray:
        """Returns current pre-move DAS charge [0..16] per game (0 for done games)."""
        self._check_open()
        rc = self.lib.tr_env_get_das_charge(
            self.handle,
            self.num_games,
            self.cur_das.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError("tr_env_get_das_charge failed")
        return self.cur_das

    def reset_all(self, seed: int, force_vanilla: bool = False) -> None:
        self._check_open()
        rc = self.lib.tr_env_reset_all(self.handle, int(seed), 1 if force_vanilla else 0)
        if rc != 0:
            raise RuntimeError("tr_env_reset_all failed")

    def set_start_pool(
        self,
        pool_frac: float,
        pool_rows: np.ndarray | None = None,
        pool_lines: np.ndarray | None = None,
        pool_prev_piece: np.ndarray | None = None,
        pool_das: np.ndarray | None = None,
    ) -> None:
        self._check_open()
        pf = float(pool_frac)
        if not math.isfinite(pf) or pf < 0.0 or pf > 1.0:
            raise ValueError(f"pool_frac must be finite and in [0, 1], got {pool_frac}")
        if pf == 0.0:
            if (
                pool_rows is not None
                or pool_lines is not None
                or pool_prev_piece is not None
                or pool_das is not None
            ):
                raise ValueError("pool arrays must be None when pool_frac == 0.0")
            rc = self.lib.tr_env_set_start_pool(self.handle, 0.0, 0, None, None, None)
            if rc != 0:
                raise ValueError("tr_env_set_start_pool failed to clear pool")
            return
        if pool_rows is None or pool_lines is None or pool_prev_piece is None:
            raise ValueError("pool_rows, pool_lines, and pool_prev_piece are required when pool_frac > 0")
        r_u16 = checked_int_array(pool_rows, np.uint16, "pool_rows")
        l_i32 = checked_int_array(pool_lines, np.int32, "pool_lines")
        p_u8 = checked_int_array(pool_prev_piece, np.uint8, "pool_prev_piece")
        if r_u16.ndim != 2 or r_u16.shape[1] != BOARD_ROWS or r_u16.shape[0] <= 0:
            raise ValueError(f"pool_rows must have shape (N>0, {BOARD_ROWS}), got {r_u16.shape}")
        n = int(r_u16.shape[0])
        if n > 0x7FFFFFFF:
            raise ValueError(f"pool_rows length {n} exceeds int32 max")
        if l_i32.shape != (n,) or p_u8.shape != (n,):
            raise ValueError(f"pool_lines {l_i32.shape} / pool_prev_piece {p_u8.shape} must match ({n},)")
        if pool_das is not None:
            if not self.use_das:
                raise ValueError("pool_das is only supported for DAS+QT input speeds (das_qt / das_qt_rt18)")
            d_u8 = _validate_das_u8(pool_das, n, "pool_das")
            rc = self.lib.tr_env_set_start_pool_das(
                self.handle,
                pf,
                n,
                r_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                l_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                p_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                d_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            fn_name = "tr_env_set_start_pool_das"
        else:
            rc = self.lib.tr_env_set_start_pool(
                self.handle,
                pf,
                n,
                r_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                l_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                p_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            fn_name = "tr_env_set_start_pool"
        if rc != 0:
            raise ValueError(
                f"{fn_name} rejected pool_frac={pool_frac}, pool_size={n} "
                f"(check seed_frac==0, lines range, valid board rows, prev_piece in 0..6 or 255, das in 0..16)"
            )

    def reset_from_boards(
        self,
        seed: int,
        rows: np.ndarray,
        lines: np.ndarray,
        level: np.ndarray,
        prev_piece: np.ndarray,
        *,
        das: np.ndarray | None = None,
    ) -> int:
        """Resets all games deterministically to supplied starting states.

        Optional `das` (uint8 shape `(num_games,)` in `0..16`, valid only for
        DAS+QT input speeds `das_qt` / `das_qt_rt18`) overrides `init_das` per game.
        Returns the number of immediate spawn top-outs written to self.summaries[0:n_done].
        """
        self._check_open()
        r_u16 = checked_int_array(rows, np.uint16, "rows")
        l_i32 = checked_int_array(lines, np.int32, "lines")
        lv_i32 = checked_int_array(level, np.int32, "level")
        p_u8 = checked_int_array(prev_piece, np.uint8, "prev_piece")
        if r_u16.shape != (self.num_games, BOARD_ROWS):
            raise ValueError(f"rows shape {r_u16.shape} != ({self.num_games}, {BOARD_ROWS})")
        if l_i32.shape != (self.num_games,) or lv_i32.shape != (self.num_games,) or p_u8.shape != (self.num_games,):
            raise ValueError("lines, level, and prev_piece must each have shape (num_games,)")
        if das is not None:
            if not self.use_das:
                raise ValueError("reset_from_boards das is only supported for DAS+QT input speeds (das_qt / das_qt_rt18)")
            d_u8 = _validate_das_u8(das, self.num_games, "das")
            n_imm = self.lib.tr_env_reset_from_boards_das(
                self.handle,
                self.num_games,
                int(seed),
                r_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                l_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                lv_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                p_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                d_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.summaries,
            )
            fn_name = "tr_env_reset_from_boards_das"
        else:
            n_imm = self.lib.tr_env_reset_from_boards(
                self.handle,
                self.num_games,
                int(seed),
                r_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                l_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                lv_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                p_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.summaries,
            )
            fn_name = "tr_env_reset_from_boards"
        if n_imm < 0:
            raise ValueError(f"{fn_name} rejected invalid board, lines, level, prev_piece, or das")
        return int(n_imm)

    def expand(self) -> int:
        self._check_open()
        if self.use_das:
            total = self.lib.tr_env_expand_das(
                self.handle,
                self.max_cands,
                self.offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                self.piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.terminal.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.hit_line_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.das.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.move_flags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        else:
            total = self.lib.tr_env_expand(
                self.handle,
                self.max_cands,
                self.offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                self.piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self.reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.terminal.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.hit_line_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        if total < 0:
            fn = "tr_env_expand_das" if self.use_das else "tr_env_expand"
            raise RuntimeError(f"{fn} failed (buffer overflow or invalid game state)")
        return int(total)

    def select_boltzmann(
        self,
        q_vals: np.ndarray,
        temp_mults: np.ndarray,
        min_tau: float,
        max_tau: float,
        top_k: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._check_open()
        q_f32 = np.ascontiguousarray(q_vals, dtype=np.float32)
        t_f32 = np.ascontiguousarray(temp_mults, dtype=np.float32)
        if q_f32.ndim != 1 or q_f32.shape[0] < int(self.offsets[self.num_games]):
            raise ValueError(
                f"q_vals shape {q_f32.shape} incompatible with offsets[num_games]={int(self.offsets[self.num_games])}"
            )
        if t_f32.shape != (self.num_games,):
            raise ValueError(f"temp_mults shape {t_f32.shape} != ({self.num_games},)")
        rc = self.lib.tr_env_select_boltzmann(
            self.handle,
            self.num_games,
            int(q_f32.shape[0]),
            self.offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            q_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            t_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(min_tau),
            float(max_tau),
            int(top_k),
            self.chosen.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.regret.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError("tr_env_select_boltzmann failed")
        return self.chosen, self.regret

    def step(self, chosen_local_idx: np.ndarray, auto_reset: bool = True) -> int:
        self._check_open()
        if self.is_rt18:
            raise ValueError("Use step_rt() for input_speed='das_qt_rt18' environments")
        chosen_i32 = np.ascontiguousarray(chosen_local_idx, dtype=np.int32)
        if chosen_i32.shape != (self.num_games,):
            raise ValueError(f"chosen_local_idx shape {chosen_i32.shape} != ({self.num_games},)")
        if self.use_das:
            n_done = self.lib.tr_env_step_ex(
                self.handle,
                self.num_games,
                chosen_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                1 if auto_reset else 0,
                self.summaries,
                self.das_stats,
            )
        else:
            n_done = self.lib.tr_env_step(
                self.handle,
                self.num_games,
                chosen_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                1 if auto_reset else 0,
                self.summaries,
            )
        if n_done < 0:
            fn = "tr_env_step_ex" if self.use_das else "tr_env_step"
            raise RuntimeError(f"{fn} failed (invalid candidate index or double step)")
        return int(n_done)

    def score_rt_plans(
        self,
        v_all7: np.ndarray,
        score_unit: float,
        *,
        use_train_reward: bool,
        cand_valid_mask: np.ndarray | None = None,
    ) -> int:
        self._check_open()
        if not self.is_rt18:
            raise ValueError("score_rt_plans is only valid for input_speed='das_qt_rt18'")
        assert self.plan_offsets is not None and self.plan_q is not None
        v_f32 = np.ascontiguousarray(v_all7, dtype=np.float32)
        if v_f32.ndim != 2 or v_f32.shape[1] != NUM_PIECES:
            raise ValueError(f"v_all7 must have shape (N, 7), got {v_f32.shape}")
        if cand_valid_mask is not None:
            m_u8 = np.ascontiguousarray(cand_valid_mask, dtype=np.uint8)
            if m_u8.shape != (v_f32.shape[0],):
                raise ValueError(f"cand_valid_mask shape {m_u8.shape} != ({v_f32.shape[0]},)")
            mask_ptr = m_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        else:
            mask_ptr = ctypes.POINTER(ctypes.c_uint8)()
        total_plans = self.lib.tr_env_score_rt_plans_masked(
            self.handle,
            int(v_f32.shape[0]),
            v_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mask_ptr,
            ctypes.c_float(float(score_unit)),
            1 if use_train_reward else 0,
            self.max_rt_plans,
            self.plan_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.plan_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if total_plans < 0:
            raise RuntimeError("tr_env_score_rt_plans_masked failed")
        return int(total_plans)

    def select_boltzmann_plans(
        self,
        total_plans: int,
        temp_mults: np.ndarray,
        min_tau: float,
        max_tau: float,
        top_k: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._check_open()
        if not self.is_rt18:
            raise ValueError("select_boltzmann_plans is only valid for input_speed='das_qt_rt18'")
        assert self.plan_offsets is not None and self.plan_q is not None
        temps_f32 = np.ascontiguousarray(temp_mults, dtype=np.float32)
        if temps_f32.shape != (self.num_games,):
            raise ValueError(f"temp_mults shape {temps_f32.shape} != ({self.num_games},)")
        if int(total_plans) < int(self.plan_offsets[self.num_games]) or int(total_plans) > self.max_rt_plans:
            raise ValueError(
                f"total_plans={total_plans} out of bounds "
                f"[{int(self.plan_offsets[self.num_games])}, {self.max_rt_plans}]"
            )
        rc = self.lib.tr_env_select_boltzmann(
            self.handle,
            self.num_games,
            int(total_plans),
            self.plan_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.plan_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            temps_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(float(min_tau)),
            ctypes.c_float(float(max_tau)),
            int(top_k),
            self.chosen.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.regret.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError("tr_env_select_boltzmann (RT plans) failed")
        return self.chosen, self.regret

    def step_rt(
        self,
        chosen_plan_idx: np.ndarray,
        auto_reset: bool = True,
        *,
        override_cand_local: np.ndarray | None = None,
    ) -> int:
        self._check_open()
        if not self.is_rt18:
            raise ValueError("step_rt is only valid for input_speed='das_qt_rt18'")
        assert self.chosen_cand_local is not None
        chosen_i32 = np.ascontiguousarray(chosen_plan_idx, dtype=np.int32)
        if chosen_i32.shape != (self.num_games,):
            raise ValueError(f"chosen_plan_idx shape {chosen_i32.shape} != ({self.num_games},)")
        if override_cand_local is None:
            n_done = self.lib.tr_env_step_rt(
                self.handle,
                self.num_games,
                chosen_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                1 if auto_reset else 0,
                self.summaries,
                self.das_stats,
                self.chosen_cand_local.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        else:
            ov_i32 = np.ascontiguousarray(override_cand_local, dtype=np.int32)
            if ov_i32.shape != (self.num_games,):
                raise ValueError(f"override_cand_local shape {ov_i32.shape} != ({self.num_games},)")
            n_done = self.lib.tr_env_step_rt_with_overrides(
                self.handle,
                self.num_games,
                chosen_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ov_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                1 if auto_reset else 0,
                self.summaries,
                self.das_stats,
                self.chosen_cand_local.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        if n_done < 0:
            fn_name = "tr_env_step_rt" if override_cand_local is None else "tr_env_step_rt_with_overrides"
            raise RuntimeError(f"{fn_name} failed (unscored plans, invalid plan/override index, or double step)")
        return int(n_done)

    def get_board_stats(self) -> tuple[np.ndarray, np.ndarray]:
        self._check_open()
        rc = self.lib.tr_env_get_board_stats(
            self.handle,
            self.num_games,
            self.max_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.num_holes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError("tr_env_get_board_stats failed")
        return self.max_h, self.num_holes

    def get_cur_pieces(self) -> np.ndarray:
        """Returns per-game current active piece (0..6, or 0xFF for done games)."""
        self._check_open()
        rc = self.lib.tr_env_get_cur_pieces(
            self.handle,
            self.num_games,
            self.cur_pieces.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            raise RuntimeError("tr_env_get_cur_pieces failed")
        return self.cur_pieces

    def mark_done(self, done_mask: np.ndarray) -> int:
        """Marks games with `done_mask[g] != 0` done in C++ so future expand/step calls skip them."""
        self._check_open()
        m_u8 = np.ascontiguousarray(done_mask, dtype=np.uint8)
        if m_u8.shape != (self.num_games,):
            raise ValueError(f"done_mask shape {m_u8.shape} != ({self.num_games},)")
        rc = int(
            self.lib.tr_env_mark_done(
                self.handle,
                self.num_games,
                m_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        )
        if rc < 0:
            raise RuntimeError("tr_env_mark_done failed")
        return rc

    def get_rt_plan_best_cands(self, plan_idx: np.ndarray) -> np.ndarray:
        """Returns (num_games, 7) int32 cached optimal local cand indices for `plan_idx` (-1 if done)."""
        self._check_open()
        if not self.is_rt18:
            raise ValueError("get_rt_plan_best_cands is only valid for input_speed='das_qt_rt18'")
        plan_i32 = np.ascontiguousarray(plan_idx, dtype=np.int32)
        if plan_i32.shape != (self.num_games,):
            raise ValueError(f"plan_idx shape {plan_i32.shape} != ({self.num_games},)")
        out = np.full((self.num_games, NUM_PIECES), -1, dtype=np.int32)
        rc = self.lib.tr_env_get_rt_plan_best_cands(
            self.handle,
            self.num_games,
            plan_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if rc != 0:
            raise RuntimeError("tr_env_get_rt_plan_best_cands failed (unscored plans or invalid plan_idx)")
        return out

    def _ensure_2ply_buffers(self, num_pairs: int) -> None:
        need_pairs = max(1, int(num_pairs))
        need_cands = need_pairs * NUM_PIECES * MAX_PLACEMENTS
        if need_pairs > self._p2_cap_pairs or need_cands > self._p2_cap_cands:
            self._p2_cap_pairs = need_pairs
            self._p2_cap_cands = need_cands
            self._p2_slot_offsets = np.empty(need_pairs * NUM_PIECES + 1, dtype=np.int32)
            self._p2_rows = np.empty((need_cands, BOARD_ROWS), dtype=np.uint16)
            self._p2_piece = np.empty(need_cands, dtype=np.uint8)
            self._p2_lines = np.empty(need_cands, dtype=np.int32)
            self._p2_level = np.empty(need_cands, dtype=np.int32)
            self._p2_reward = np.empty(need_cands, dtype=np.float32)
            self._p2_terminal = np.empty(need_cands, dtype=np.uint8)
            self._p2_hit_cap = np.empty(need_cands, dtype=np.uint8)
            self._p2_das = np.empty(need_cands, dtype=np.uint8)

    def _expand_2ply_impl(
        self, pair_game_idx: np.ndarray, pair_cand_idx: np.ndarray, *, include_das: bool
    ) -> tuple[Any, ...]:
        self._check_open()
        g_i32 = np.ascontiguousarray(pair_game_idx, dtype=np.int32)
        c_i32 = np.ascontiguousarray(pair_cand_idx, dtype=np.int32)
        if g_i32.ndim != 1 or c_i32.shape != g_i32.shape:
            raise ValueError(f"Mismatched 2-ply pair shapes: {g_i32.shape} vs {c_i32.shape}")
        n_pairs = int(g_i32.shape[0])
        self._ensure_2ply_buffers(n_pairs)
        assert self._p2_slot_offsets is not None
        assert self._p2_rows is not None
        assert self._p2_piece is not None
        assert self._p2_lines is not None
        assert self._p2_level is not None
        assert self._p2_reward is not None
        assert self._p2_terminal is not None
        assert self._p2_hit_cap is not None
        assert self._p2_das is not None
        g_ptr = g_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if n_pairs > 0 else None
        c_ptr = c_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if n_pairs > 0 else None
        if include_das:
            total2 = self.lib.tr_env_expand_2ply_das(
                self.handle,
                n_pairs,
                g_ptr,
                c_ptr,
                self._p2_cap_cands,
                self._p2_slot_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._p2_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                self._p2_piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self._p2_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._p2_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                self._p2_reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self._p2_terminal.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self._p2_hit_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self._p2_das.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            if total2 < 0:
                raise RuntimeError("tr_env_expand_2ply_das failed (invalid pair or buffer overflow)")
            return (
                int(total2),
                self._p2_slot_offsets[: n_pairs * NUM_PIECES + 1],
                self._p2_rows[:total2],
                self._p2_piece[:total2],
                self._p2_lines[:total2],
                self._p2_level[:total2],
                self._p2_reward[:total2],
                self._p2_terminal[:total2],
                self._p2_hit_cap[:total2],
                self._p2_das[:total2],
            )
        total2 = self.lib.tr_env_expand_2ply(
            self.handle,
            n_pairs,
            g_ptr,
            c_ptr,
            self._p2_cap_cands,
            self._p2_slot_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._p2_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self._p2_piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._p2_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._p2_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._p2_reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._p2_terminal.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._p2_hit_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if total2 < 0:
            raise RuntimeError("tr_env_expand_2ply failed (invalid pair or buffer overflow)")
        return (
            int(total2),
            self._p2_slot_offsets[: n_pairs * NUM_PIECES + 1],
            self._p2_rows[:total2],
            self._p2_piece[:total2],
            self._p2_lines[:total2],
            self._p2_level[:total2],
            self._p2_reward[:total2],
            self._p2_terminal[:total2],
            self._p2_hit_cap[:total2],
        )

    def expand_2ply_das(
        self, pair_game_idx: np.ndarray, pair_cand_idx: np.ndarray
    ) -> tuple[
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        if self.is_rt18:
            raise ValueError("expand_2ply_das() is not supported for input_speed='das_qt_rt18'")
        return self._expand_2ply_impl(pair_game_idx, pair_cand_idx, include_das=True)  # type: ignore[return-value]

    def expand_2ply(
        self, pair_game_idx: np.ndarray, pair_cand_idx: np.ndarray
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.is_rt18:
            raise ValueError("expand_2ply() is not supported for input_speed='das_qt_rt18'")
        if self.use_das:
            raise ValueError("Use expand_2ply_das() for das_qt environments so exact dasAfter2 is preserved")
        return self._expand_2ply_impl(pair_game_idx, pair_cand_idx, include_das=False)  # type: ignore[return-value]

    def reduce_2ply(
        self,
        pair_prev_piece: np.ndarray,
        pair_r1_teq: np.ndarray,
        slot_offsets: np.ndarray,
        q2_vals: np.ndarray,
    ) -> np.ndarray:
        prev_u8 = np.ascontiguousarray(pair_prev_piece, dtype=np.uint8)
        r1_f32 = np.ascontiguousarray(pair_r1_teq, dtype=np.float32)
        off_i32 = np.ascontiguousarray(slot_offsets, dtype=np.int32)
        q2_f32 = np.ascontiguousarray(q2_vals, dtype=np.float32)
        if q2_f32.ndim != 1:
            raise ValueError(f"q2_vals must be 1D, got shape {q2_f32.shape}")
        n_pairs = int(prev_u8.shape[0])
        if r1_f32.shape != (n_pairs,) or off_i32.shape != (n_pairs * NUM_PIECES + 1,):
            raise ValueError("Invalid shapes passed to reduce_2ply")
        out_q2 = np.empty(n_pairs, dtype=np.float32)
        rc = self.lib.tr_env_reduce_2ply(
            n_pairs,
            prev_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if n_pairs > 0 else None,
            r1_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if n_pairs > 0 else None,
            off_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(q2_f32.shape[0]),
            q2_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if q2_f32.shape[0] > 0 else None,
            out_q2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if n_pairs > 0 else None,
        )
        if rc != 0:
            raise RuntimeError("tr_env_reduce_2ply failed")
        return out_q2

    def reduce_2ply_v7(
        self,
        pair_prev_piece: np.ndarray,
        pair_r1_teq: np.ndarray,
        slot_offsets: np.ndarray,
        q2_vals: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        prev_u8 = np.ascontiguousarray(pair_prev_piece, dtype=np.uint8)
        r1_f32 = np.ascontiguousarray(pair_r1_teq, dtype=np.float32)
        off_i32 = np.ascontiguousarray(slot_offsets, dtype=np.int32)
        q2_f32 = np.ascontiguousarray(q2_vals, dtype=np.float32)
        if q2_f32.ndim != 1:
            raise ValueError(f"q2_vals must be 1D, got shape {q2_f32.shape}")
        n_pairs = int(prev_u8.shape[0])
        if r1_f32.shape != (n_pairs,) or off_i32.shape != (n_pairs * NUM_PIECES + 1,):
            raise ValueError("Invalid shapes passed to reduce_2ply_v7")
        out_q2 = np.empty(n_pairs, dtype=np.float32)
        out_v7 = np.empty((n_pairs, NUM_PIECES), dtype=np.float32)
        rc = self.lib.tr_env_reduce_2ply_v7(
            n_pairs,
            prev_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if n_pairs > 0 else None,
            r1_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if n_pairs > 0 else None,
            off_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(q2_f32.shape[0]),
            q2_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if q2_f32.shape[0] > 0 else None,
            out_q2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if n_pairs > 0 else None,
            out_v7.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if n_pairs > 0 else None,
        )
        if rc != 0:
            raise RuntimeError("tr_env_reduce_2ply_v7 failed")
        return out_q2, out_v7


def score_unit_for_level(start_level: int) -> float:
    return 1200.0 * float(start_level + 1)


def checked_int_array(arr: Any, target_dtype: Any, name: str) -> np.ndarray:
    """Validates integer dtype and target bounds before narrowing/contiguous conversion."""
    raw = np.asarray(arr)
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must have an integer dtype, got {raw.dtype}")
    dt = np.dtype(target_dtype)
    if raw.size > 0 and raw.dtype != dt:
        info = np.iinfo(dt)
        lo = int(raw.min())
        hi = int(raw.max())
        if lo < info.min or hi > info.max:
            raise ValueError(
                f"{name} values [{lo}, {hi}] out of range for {dt.name} [{info.min}, {info.max}]"
            )
    return np.ascontiguousarray(raw, dtype=dt)


def validate_hlgauss_edges_match(
    state_dict: dict[str, Any],
    expected_vmin: float,
    expected_vmax: float,
    label: str,
    tol: float = 1e-3,
) -> None:
    """Verifies persistent HL-Gauss head.edges and head.centers buffers match expected (v_min, v_max)."""
    edges = state_dict.get("head.edges")
    centers = state_dict.get("head.centers")
    if edges is None or centers is None:
        raise ValueError(f"{label} state_dict missing required HL-Gauss buffers (head.edges / head.centers)")
    if edges.ndim != 1 or centers.ndim != 1 or int(edges.shape[0]) != int(centers.shape[0]) + 1 or int(centers.shape[0]) < 2:
        raise ValueError(
            f"{label} invalid HL-Gauss buffer shapes: edges={tuple(edges.shape)}, centers={tuple(centers.shape)}"
        )
    exp_edges = torch.linspace(
        float(expected_vmin), float(expected_vmax), int(edges.shape[0]), dtype=torch.float32
    )
    exp_centers = 0.5 * (exp_edges[:-1] + exp_edges[1:])
    max_edge_err = float((edges.detach().cpu().to(torch.float32) - exp_edges).abs().max().item())
    max_center_err = float((centers.detach().cpu().to(torch.float32) - exp_centers).abs().max().item())
    if not (
        math.isfinite(max_edge_err)
        and math.isfinite(max_center_err)
        and max_edge_err <= tol
        and max_center_err <= tol
    ):
        raise ValueError(
            f"{label} HL-Gauss buffers mismatch expected [{expected_vmin:.4f}, {expected_vmax:.4f}] "
            f"(max_edge_err={max_edge_err:.5f}, max_center_err={max_center_err:.5f})"
        )


def _validate_das_u8(arr: Any, expected_len: int, name: str) -> np.ndarray:
    """Validates a 1D integer DAS array of shape (expected_len,) with values in [0, 16]."""
    d_u8 = checked_int_array(arr, np.uint8, name)
    if d_u8.shape != (expected_len,):
        raise ValueError(f"{name} shape {d_u8.shape} != ({expected_len},)")
    if expected_len > 0 and int(d_u8.max()) > DAS_MAX_CHARGE:
        raise ValueError(f"{name} max={int(d_u8.max())} exceeds {DAS_MAX_CHARGE}")
    return d_u8


def validate_base_lines(start_level: int, fixed_level: bool, base_lines: int) -> None:
    if start_level == 26:
        if fixed_level and base_lines == 0:
            return
        if (not fixed_level) and base_lines == 200:
            return
        raise ValueError(
            f"Unsupported base_lines={base_lines} for start_level=26, fixed_level={fixed_level} "
            f"(expected 200 with fixed_level=False, or 0 with fixed_level=True)"
        )
    if base_lines == 0:
        return
    if start_level == 19 and (not fixed_level) and base_lines == 130:
        return
    raise ValueError(
        f"Unsupported base_lines={base_lines} for start_level={start_level}, fixed_level={fixed_level} "
        f"(expected 0, 130 with start_level=19 and fixed_level=False, or 200 with start_level=26 and fixed_level=False)"
    )


def level_for_lines(start_level: int, fixed_level: bool, base_lines: int, lines: int) -> int:
    """Computes authentic NES level for local line count, matching selfplay_env.cpp::levelForLines."""
    if start_level not in (18, 19, 26, 29):
        raise ValueError(f"Unsupported start_level={start_level} (expected 18, 19, 26, or 29)")
    if int(lines) < 0:
        raise ValueError(f"lines must be >= 0, got {lines}")
    validate_base_lines(start_level, fixed_level, base_lines)
    if fixed_level:
        return int(start_level)
    if start_level == 19 and base_lines == 130:
        return 19 + int(lines) // 10
    if start_level == 26 and base_lines == 200:
        return 26 + int(lines) // 10
    if start_level == 18:
        return 18 if lines < 130 else 18 + (int(lines) - 120) // 10
    if start_level == 19:
        return 19 if lines < 140 else 19 + (int(lines) - 130) // 10
    return 29 if lines < 200 else 29 + (int(lines) - 190) // 10


def load_and_validate_start_pool_das(
    pool_path: Path, max_lines: int, *, stationary: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Loads and validates a start-pool .npz (rows, lines, prev_piece[, das]) before env/dir mutation."""
    if stationary and int(max_lines) != 0:
        raise ValueError(f"stationary=True requires max_lines=0, got {max_lines}")
    if (not stationary) and int(max_lines) <= 0:
        raise ValueError(f"stationary=False requires max_lines > 0, got {max_lines}")
    with np.load(pool_path, allow_pickle=False) as z:
        for key in ("rows", "lines", "prev_piece"):
            if key not in z.files:
                raise ValueError(f"--start-pool-npz {pool_path} missing required key {key!r}")
        rows = checked_int_array(z["rows"], np.uint16, "start_pool.rows")
        lines = checked_int_array(z["lines"], np.int32, "start_pool.lines")
        prev_piece = checked_int_array(z["prev_piece"], np.uint8, "start_pool.prev_piece")
        das = checked_int_array(z["das"], np.uint8, "start_pool.das") if "das" in z.files else None
    if rows.ndim != 2 or rows.shape[1] != BOARD_ROWS or rows.shape[0] <= 0:
        raise ValueError(f"--start-pool-npz rows must have shape (N>0, {BOARD_ROWS}), got {rows.shape}")
    n = int(rows.shape[0])
    if n > 0x7FFFFFFF:
        raise ValueError(f"--start-pool-npz rows length {n} exceeds int32 max")
    if lines.shape != (n,) or prev_piece.shape != (n,):
        raise ValueError(f"--start-pool-npz lines/prev_piece shapes must match ({n},)")
    if das is not None:
        das = _validate_das_u8(das, n, "--start-pool-npz das")
    if int(rows.max()) >= 0x3FF:
        raise ValueError("--start-pool-npz contains invalid or full (>= 0x3FF) board row masks")
    if stationary:
        if int(lines.min()) != 0 or int(lines.max()) != 0:
            raise ValueError("--start-pool-npz lines must all be 0 when stationary=True")
    elif int(lines.min()) < 0 or int(lines.max()) >= max_lines:
        raise ValueError(f"--start-pool-npz lines must be in [0, {max_lines - 1}]")
    valid_p = (prev_piece < NUM_PIECES) | (prev_piece == 0xFF)
    if not bool(np.all(valid_p)):
        raise ValueError("--start-pool-npz prev_piece entries must be in 0..6 or 255")
    return rows, lines, prev_piece, das


def load_and_validate_start_pool(
    pool_path: Path, max_lines: int, *, stationary: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads a 3-column non-DAS start pool; rejects pools with a 'das' column."""
    rows, lines, prev_piece, das = load_and_validate_start_pool_das(
        pool_path, max_lines, stationary=stationary
    )
    if das is not None:
        raise ValueError(
            f"--start-pool-npz {pool_path} contains 'das' column; use load_and_validate_start_pool_das() "
            f"for das_qt start pools"
        )
    return rows, lines, prev_piece


def compute_hlgauss_bounds(
    max_lines: int,
    num_bins: int,
    *,
    start_level: int = 18,
    fixed_level: bool = False,
    base_lines: int = 0,
    value_mode: str = "prev_piece",
    seam_max_teq: float = 0.0,
    stationary: bool = False,
    hl_v_min: float | None = None,
    hl_v_max: float | None = None,
) -> tuple[float, float]:
    """Computes HL-Gauss [v_min, v_max] bounds in start-level Teq with >= 4.5*sigma padding.

    When explicit hl_v_min / hl_v_max overrides are provided (required for stationary uncapped
    regimes), validates and returns them directly. Otherwise derives the base all-Tetris ceiling
    (ceil(max_lines / 4) Tetrises; the +0.5 right buffer absorbs up to +3 lines of endgame
    overflow) plus optional seam continuation ceiling `seam_max_teq`, and adds left/right padding
    so neither 0.0 nor the score ceiling suffers Gaussian truncation bias. In next_piece mode,
    scales left padding with horizon (>= max(1.25, 0.20 * raw_max_teq)) so zero-mean
    Rao-Blackwellized control-variate fluctuations on survival-critical states are not clipped
    asymmetrically.
    """
    if value_mode not in VALID_VALUE_MODES:
        raise ValueError(f"Unsupported value_mode={value_mode!r} (expected one of {VALID_VALUE_MODES})")
    sm_f = float(seam_max_teq)
    if not math.isfinite(sm_f) or sm_f < 0.0:
        raise ValueError(f"seam_max_teq must be finite and >= 0, got {seam_max_teq}")
    validate_base_lines(start_level, fixed_level, base_lines)
    if stationary:
        if not fixed_level:
            raise ValueError("stationary=True requires fixed_level=True")
        if base_lines != 0:
            raise ValueError(f"stationary=True requires base_lines=0, got {base_lines}")
        if sm_f > 0.0:
            raise ValueError(f"stationary=True is incompatible with seam_max_teq={sm_f}")
        if max_lines != 0:
            raise ValueError(f"stationary=True requires max_lines=0, got {max_lines}")
        if hl_v_min is None or hl_v_max is None:
            raise ValueError("stationary=True requires explicit hl_v_min and hl_v_max")
    elif max_lines <= 0:
        raise ValueError(f"max_lines must be > 0 when stationary=False, got {max_lines}")
    if hl_v_min is not None or hl_v_max is not None:
        if hl_v_min is None or hl_v_max is None:
            raise ValueError("Must specify both hl_v_min and hl_v_max when overriding HL-Gauss bounds")
        vmin_f = float(hl_v_min)
        vmax_f = float(hl_v_max)
        if not (math.isfinite(vmin_f) and math.isfinite(vmax_f)):
            raise ValueError(f"HL-Gauss bounds must be finite, got [{vmin_f}, {vmax_f}]")
        if not (vmin_f < 0.0 < vmax_f):
            raise ValueError(f"Require hl_v_min < 0.0 < hl_v_max, got [{vmin_f}, {vmax_f}]")
        return vmin_f, vmax_f
    score_unit = score_unit_for_level(start_level)
    lines = 0
    total_pts = 0.0
    while lines < max_lines:
        new_lines = lines + 4
        lv_after = level_for_lines(start_level, fixed_level, base_lines, new_lines)
        total_pts += 1200.0 * (lv_after + 1)
        lines = new_lines
    raw_max_teq = total_pts / score_unit + sm_f
    right_pad = max(0.6, 4.5 * 0.75 * raw_max_teq / max(1, num_bins - 9))
    if value_mode == "next_piece":
        left_pad = max(1.25, 0.20 * raw_max_teq, right_pad)
        v_min = -round(left_pad, 2)
        v_max = round(raw_max_teq + max(1.25, right_pad) + 0.5, 2)
    else:
        v_min = -round(right_pad, 2)
        v_max = round(raw_max_teq + right_pad + 0.5, 2)
    return v_min, v_max


def build_tabula_rasa_model(
    model_size: str,
    max_lines: int,
    num_bins: int,
    *,
    start_level: int = 18,
    fixed_level: bool = False,
    base_lines: int = 0,
    value_mode: str = "prev_piece",
    seam_max_teq: float = 0.0,
    stationary: bool = False,
    hl_v_min: float | None = None,
    hl_v_max: float | None = None,
    use_das_globals: bool = False,
    das_encoding: str = "legacy4",
) -> ConvRowTransformer:
    v_min, v_max = compute_hlgauss_bounds(
        max_lines,
        num_bins,
        start_level=start_level,
        fixed_level=fixed_level,
        base_lines=base_lines,
        value_mode=value_mode,
        seam_max_teq=seam_max_teq,
        stationary=stationary,
        hl_v_min=hl_v_min,
        hl_v_max=hl_v_max,
    )
    global_dim = das_global_dim_for_encoding(das_encoding) if use_das_globals else BASE_GLOBAL_DIM
    if model_size in ("s", "rc_s"):
        model = ConvRowTransformer(
            in_channels=3,
            stem_channels=24,
            d_model=80,
            nhead=4,
            ffn_dim=160,
            num_layers=3,
            use_hlgauss=True,
            global_dim=global_dim,
            hl_num_bins=num_bins,
            hl_v_min=v_min,
            hl_v_max=v_max,
            num_heads=7,
            use_col_tokens=(model_size == "rc_s"),
        )
    elif model_size in ("m", "rc_m"):
        model = ConvRowTransformer(
            in_channels=3,
            stem_channels=32,
            d_model=128,
            nhead=4,
            ffn_dim=256,
            num_layers=4,
            use_hlgauss=True,
            global_dim=global_dim,
            hl_num_bins=num_bins,
            hl_v_min=v_min,
            hl_v_max=v_max,
            num_heads=7,
            use_col_tokens=(model_size == "rc_m"),
        )
    elif model_size == "rc_l":
        model = ConvRowTransformer(
            in_channels=3,
            stem_channels=48,
            d_model=192,
            nhead=6,
            ffn_dim=384,
            num_layers=5,
            use_hlgauss=True,
            global_dim=global_dim,
            hl_num_bins=num_bins,
            hl_v_min=v_min,
            hl_v_max=v_max,
            num_heads=7,
            use_col_tokens=True,
        )
    elif model_size in ("rc_xs3", "rc_xs2"):
        model = ConvRowTransformer(
            in_channels=3,
            stem_channels=16,
            mid_channels=16,
            d_model=64,
            nhead=4,
            ffn_dim=128,
            num_layers=3 if model_size == "rc_xs3" else 2,
            row_down_dim=16,
            fc_dim=64,
            use_hlgauss=True,
            global_dim=global_dim,
            hl_num_bins=num_bins,
            hl_v_min=v_min,
            hl_v_max=v_max,
            num_heads=7,
            use_col_tokens=True,
        )
    elif model_size == "rc_pico":
        model = ConvRowTransformer(
            in_channels=3,
            stem_channels=16,
            mid_channels=16,
            d_model=32,
            nhead=2,
            ffn_dim=64,
            num_layers=2,
            row_down_dim=16,
            fc_dim=48,
            use_hlgauss=True,
            global_dim=global_dim,
            hl_num_bins=num_bins,
            hl_v_min=v_min,
            hl_v_max=v_max,
            num_heads=7,
            use_col_tokens=True,
        )
    else:
        raise ValueError(f"Unsupported model_size={model_size!r} (expected one of {VALID_MODEL_SIZES})")

    # Zero-prior neutral initialization: center initial HL-Gauss distribution at 0.0
    # rather than the bin midpoint (~17 Teq) so early TD(lambda) targets do not inherit
    # massive phantom optimism from the EMA target network.
    with torch.no_grad():
        p0 = model.head.target_probs(torch.zeros(1)).squeeze(0).clamp(min=1e-6)
        model.head.base_logits.weight.mul_(0.05)
        model.head.base_logits.bias.copy_(torch.log(p0))
    return model


def resolve_rem_horizon(max_lines: int, rem_horizon: int | None) -> int:
    if rem_horizon is None or int(rem_horizon) == 0:
        return int(max_lines)
    rh = int(rem_horizon)
    if rh < int(max_lines):
        raise ValueError(f"rem_horizon ({rh}) must be >= max_lines ({max_lines})")
    return rh


@torch.no_grad()
def build_raw_inputs(
    fe: BoardFeatureExtractor,
    rows_u16: np.ndarray,
    lines_i32: np.ndarray,
    level_i32: np.ndarray,
    max_lines: int,
    device: torch.device,
    *,
    rem_horizon: int | None = None,
    stationary: bool = False,
    das_u8: np.ndarray | None = None,
    use_das_globals: bool = False,
    das_encoding: str = "legacy4",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Converts raw board rows + game state into zero-prior (planes3, global6_7_or_10) tensors.

    When stationary=True (uncapped fixed-level regime), zeros out remaining-lines and lines%4
    globals so the network depends strictly on (board, gravity_regime[, das]) with no line-count drift.
    When use_das_globals=True, appends DAS charge globals according to `das_encoding`:
      - "scalar1" (global_dim=7): [max(0, min(1, (d - 5) / 10))]
      - "legacy4" (global_dim=10): [d / 16.0, 1[d <= 5], 1[d >= 10], 1[d >= 15]]
    """
    if use_das_globals and das_u8 is None:
        raise ValueError("build_raw_inputs requires das_u8 when use_das_globals=True")
    if (not use_das_globals) and das_u8 is not None:
        raise ValueError("build_raw_inputs received das_u8 while use_das_globals=False")

    b = int(rows_u16.shape[0])
    # Row masks are 10-bit (0..1023), fitting losslessly in signed int16 (half transfer bandwidth).
    rows_t = torch.from_numpy(rows_u16.view(np.int16)).to(device=device, dtype=torch.int32)
    planes = fe.extract_planes3(rows_t)  # (B, 3, 20, 10)

    if use_das_globals:
        assert das_u8 is not None
        das_arr = checked_int_array(das_u8, np.uint8, "das_u8")
        if das_arr.shape != (b,):
            raise ValueError(f"build_raw_inputs das_u8 shape {das_arr.shape} != ({b},)")
        if b > 0 and int(das_arr.max()) > DAS_MAX_CHARGE:
            raise ValueError(f"build_raw_inputs das_u8 max={int(das_arr.max())} exceeds {DAS_MAX_CHARGE}")
        eff_gdim = das_global_dim_for_encoding(das_encoding)
        lut = _DAS_SCALAR_FEAT_LUT_NP if das_encoding == "scalar1" else _DAS_FEAT_LUT_NP
        das_feats_np = lut[das_arr]  # (B, 1) or (B, 4) float32 on CPU
        if stationary:
            if max_lines != 0:
                raise ValueError(f"build_raw_inputs requires max_lines=0 when stationary=True, got {max_lines}")
            glob_np = np.zeros((b, eff_gdim), dtype=np.float32)
            glob_np[:, 5] = (
                (level_i32 > 18).astype(np.float32) + (level_i32 >= 29).astype(np.float32)
            ) * np.float32(0.5)
            glob_np[:, 6:eff_gdim] = das_feats_np
            return planes, torch.from_numpy(glob_np).to(device=device)

        if max_lines <= 0:
            raise ValueError(f"build_raw_inputs requires max_lines > 0 when stationary=False, got {max_lines}")
        eff_rem_h = resolve_rem_horizon(max_lines, rem_horizon)
        lines_t = torch.from_numpy(lines_i32).to(device=device)
        level_col = torch.from_numpy(level_i32).to(device=device).unsqueeze(1)
        grav_regime = ((level_col > 18).to(torch.float32) + (level_col >= 29).to(torch.float32)) * 0.5
        rem = ((float(eff_rem_h) - lines_t.to(torch.float32)) / float(eff_rem_h)).clamp(0.0, 1.0).unsqueeze(1)
        mod4 = F.one_hot(torch.remainder(lines_t.to(torch.long), 4), num_classes=4).to(torch.float32)
        das_feats = torch.from_numpy(das_feats_np).to(device=device)
        return planes, torch.cat([rem, mod4, grav_regime, das_feats], dim=1)  # (B, 7) or (B, 10)

    level_col = torch.from_numpy(level_i32).to(device=device).unsqueeze(1)
    grav_regime = ((level_col > 18).to(torch.float32) + (level_col >= 29).to(torch.float32)) * 0.5
    if stationary:
        if max_lines != 0:
            raise ValueError(f"build_raw_inputs requires max_lines=0 when stationary=True, got {max_lines}")
        glob6 = torch.zeros((b, BASE_GLOBAL_DIM), device=device, dtype=torch.float32)
        glob6[:, 5:6] = grav_regime
        return planes, glob6

    if max_lines <= 0:
        raise ValueError(f"build_raw_inputs requires max_lines > 0 when stationary=False, got {max_lines}")
    eff_rem_h = resolve_rem_horizon(max_lines, rem_horizon)
    lines_t = torch.from_numpy(lines_i32).to(device=device)
    rem = ((float(eff_rem_h) - lines_t.to(torch.float32)) / float(eff_rem_h)).clamp(0.0, 1.0).unsqueeze(1)
    mod4 = F.one_hot(torch.remainder(lines_t.to(torch.long), 4), num_classes=4).to(torch.float32)
    return planes, torch.cat([rem, mod4, grav_regime], dim=1)  # (B, 6)


def _bucket_batch_size(n: int, max_batch: int) -> int:
    for b in INFER_BATCH_BUCKETS:
        if n <= b and b <= max_batch:
            return b
    return max_batch


@torch.inference_mode()
def infer_all7_values(
    model: ConvRowTransformer,
    fe: BoardFeatureExtractor,
    rows_u16: np.ndarray,
    lines_i32: np.ndarray,
    level_i32: np.ndarray,
    max_lines: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    *,
    rem_horizon: int | None = None,
    stationary: bool = False,
    das_u8: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluates all 7 value heads (N, 7) in start-level Teq units with static MPS batch buckets."""
    das_enc = das_encoding_for_global_dim(int(getattr(model, "global_dim", BASE_GLOBAL_DIM)))
    is_fact = bool(getattr(model, "is_factorized_das", False))
    use_das_globals = (das_enc != "none") and (not is_fact)
    accepts_das = (das_enc != "none") or is_fact
    if accepts_das and das_u8 is None:
        raise ValueError(
            f"infer_all7_values requires das_u8 for model with global_dim={getattr(model, 'global_dim', DAS_SCALAR_GLOBAL_DIM)}"
        )
    if (not accepts_das) and das_u8 is not None:
        raise ValueError(
            f"infer_all7_values received das_u8 for non-DAS model (global_dim={getattr(model, 'global_dim', 6)})"
        )
    if use_bf16 and getattr(model, "fp16_trunk_mode", False):
        raise ValueError("Cannot combine use_bf16=True with fp16_trunk_mode")
    if use_bf16 and is_fact:
        raise ValueError("FactorizedDasModel does not support use_bf16=True; pass use_bf16=False")
    n = int(rows_u16.shape[0])
    if das_u8 is not None and das_u8.shape != (n,):
        raise ValueError(f"infer_all7_values das_u8 shape {das_u8.shape} != ({n},)")
    if n == 0:
        return np.empty((0, NUM_PIECES), dtype=np.float32)

    target_m = model.base_model if is_fact else model
    was_training = bool(target_m.training)
    if was_training:
        target_m.eval()
    dev_chunks: list[tuple[torch.Tensor, int]] = []
    try:
        for s in range(0, n, max_batch):
            e = min(n, s + max_batch)
            chunk_n = e - s
            target_b = _bucket_batch_size(chunk_n, max_batch) if device.type == "mps" else chunk_n
            r_sub = rows_u16[s:e]
            l_sub = lines_i32[s:e]
            lv_sub = level_i32[s:e]
            d_sub = das_u8[s:e] if das_u8 is not None else None

            if target_b > chunk_n:
                pad = target_b - chunk_n
                r_sub = np.pad(r_sub, ((0, pad), (0, 0)), mode="constant")
                l_sub = np.pad(l_sub, (0, pad), mode="constant")
                lv_sub = np.pad(lv_sub, (0, pad), mode="constant", constant_values=int(lv_sub[0]))
                if d_sub is not None:
                    d_sub = np.pad(d_sub, (0, pad), mode="constant", constant_values=DAS_MAX_CHARGE)

            inp = build_raw_inputs(
                fe,
                r_sub,
                l_sub,
                lv_sub,
                max_lines,
                device,
                rem_horizon=rem_horizon,
                stationary=stationary,
                das_u8=d_sub if use_das_globals else None,
                use_das_globals=use_das_globals,
                das_encoding=das_enc if use_das_globals else "none",
            )
            if is_fact:
                assert d_sub is not None
                d_sub_u8 = checked_int_array(d_sub, np.uint8, "infer_all7_values.das_u8")
                if d_sub_u8.size > 0 and int(d_sub_u8.max()) > DAS_MAX_CHARGE:
                    raise ValueError(
                        f"infer_all7_values das_u8 max {int(d_sub_u8.max())} > DAS_MAX_CHARGE ({DAS_MAX_CHARGE})"
                    )
                low_idx_cpu = np.flatnonzero(d_sub_u8 < DAS_FULL_THRESHOLD)
                d_t = torch.from_numpy(d_sub_u8).to(device=device, dtype=torch.int32)
                all7 = model.forward_with_das(
                    inp[0], inp[1], d_t, validate_bounds=False, low_idx_cpu=low_idx_cpu
                )
            elif use_bf16 and device.type == "mps":
                with torch.autocast("mps", dtype=torch.bfloat16):
                    feat = model._encode_features(inp)
                all7 = model.head(feat.float())
            else:
                all7 = model(inp)
            dev_chunks.append((all7, chunk_n))

        if len(dev_chunks) == 1:
            t0, c0 = dev_chunks[0]
            out = t0.cpu().numpy()[:c0].astype(np.float32, copy=False)
        else:
            host_parts = [t.cpu().numpy()[:c] for t, c in dev_chunks]
            out = np.concatenate(host_parts, axis=0).astype(np.float32, copy=False)
    finally:
        if was_training:
            target_m.train()

    if not np.all(np.isfinite(out)):
        bad = int((~np.isfinite(out)).sum())
        raise RuntimeError(f"Non-finite network prediction detected ({bad}/{n * NUM_PIECES} values)")
    return out


@torch.inference_mode()
def infer_all7_values_dedup(
    lib: ctypes.CDLL,
    model: Any,
    fe: BoardFeatureExtractor,
    rows_u16: np.ndarray,
    lines_i32: np.ndarray,
    level_i32: np.ndarray,
    max_lines: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    *,
    rem_horizon: int | None = None,
    stationary: bool = False,
    das_u8: np.ndarray | None = None,
    dedup: bool = True,
) -> tuple[np.ndarray, int]:
    """Deduplicated 7-head value inference returning `(values_all7, num_unique_trunk_evals)`.

    For factorized DAS models (`FactorizedDasModel` / `ZeroPenaltyDasWrapper`), both `base_model`
    and `delta_net` are invariant to `das`, so boards are deduplicated strictly on `(rows, lines,
    level)` without `das` (1.5x-2.8x fewer MPS evaluations under `das_qt_rt18`) and `delta_net` is
    queried once per unique board that appears with `das < 15`.
    """
    if rows_u16.ndim != 2 or int(rows_u16.shape[1]) != BOARD_ROWS:
        raise ValueError(f"infer_all7_values_dedup rows_u16 must have shape (N, {BOARD_ROWS}), got {rows_u16.shape}")
    n = int(rows_u16.shape[0])
    if lines_i32.shape != (n,) or level_i32.shape != (n,):
        raise ValueError(
            f"infer_all7_values_dedup shape mismatch: rows={rows_u16.shape}, "
            f"lines={lines_i32.shape}, level={level_i32.shape}"
        )
    if n == 0:
        return np.empty((0, NUM_PIECES), dtype=np.float32), 0
    if not dedup or n == 1:
        v = infer_all7_values(
            model, fe, rows_u16, lines_i32, level_i32, max_lines, device, max_batch, use_bf16,
            rem_horizon=rem_horizon, stationary=stationary, das_u8=das_u8,
        )
        return v, n

    is_fact = bool(getattr(model, "is_factorized_das", False))
    r_c = np.ascontiguousarray(rows_u16, dtype=np.uint16)
    l_c = np.ascontiguousarray(lines_i32, dtype=np.int32)
    lv_c = np.ascontiguousarray(level_i32, dtype=np.int32)
    uniq_idx = np.empty(n, dtype=np.int32)
    inv_map = np.empty(n, dtype=np.int32)

    if is_fact:
        if das_u8 is None:
            raise ValueError("infer_all7_values_dedup requires das_u8 for factorized DAS model")
        if use_bf16:
            raise ValueError("FactorizedDasModel does not support use_bf16=True; pass use_bf16=False")
        d_u8 = _validate_das_u8(das_u8, n, "infer_all7_values_dedup.das_u8")
        n_u = int(
            lib.tr_dedup_boards(
                n,
                r_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                l_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                lv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                uniq_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                inv_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        )
        if n_u < 0:
            raise RuntimeError(f"tr_dedup_boards failed (n={n})")
        u_idx = uniq_idx[:n_u]
        r_u = r_c[u_idx]
        l_u = l_c[u_idx]
        lv_u = lv_c[u_idx]

        # Compute low-DAS unique indices on CPU BEFORE any MPS->CPU sync so base_model and
        # delta_net execute back-to-back in a single pipelined command stream.
        low_idx = np.flatnonzero(d_u8 < DAS_FULL_THRESHOLD)
        if hasattr(model, "total_boards"):
            model.total_boards += n
        if hasattr(model, "low_das_boards"):
            model.low_das_boards += int(low_idx.size)
        has_dnet = low_idx.size > 0 and hasattr(model, "delta_net")
        low_u = np.empty(0, dtype=np.int32)
        low_inv = np.empty(0, dtype=np.int64)
        if has_dnet:
            low_u, low_inv = np.unique(inv_map[low_idx], return_inverse=True)

        target_m = model.base_model
        was_training = bool(target_m.training)
        if was_training:
            target_m.eval()
        dev_chunks: list[tuple[torch.Tensor, int]] = []
        delta_chunks: list[tuple[torch.Tensor, int]] = []
        single_pl: torch.Tensor | None = None
        single_gl6: torch.Tensor | None = None
        try:
            for s in range(0, n_u, max_batch):
                e = min(n_u, s + max_batch)
                cn = e - s
                tb = _bucket_batch_size(cn, max_batch) if device.type == "mps" else cn
                rs, ls, lvs = r_u[s:e], l_u[s:e], lv_u[s:e]
                if tb > cn:
                    pad = tb - cn
                    rs = np.pad(rs, ((0, pad), (0, 0)), mode="constant")
                    ls = np.pad(ls, (0, pad), mode="constant")
                    lvs = np.pad(lvs, (0, pad), mode="constant", constant_values=int(lvs[0]))
                pl, gl6 = build_raw_inputs(
                    fe, rs, ls, lvs, max_lines, device,
                    rem_horizon=rem_horizon, stationary=stationary, use_das_globals=False,
                )
                dev_chunks.append((model.forward_full_only(pl, gl6), cn))
                if has_dnet and s == 0 and e == n_u:
                    single_pl, single_gl6 = pl, gl6

            if has_dnet:
                n_lu = int(low_u.size)
                if single_pl is not None and single_gl6 is not None and n_lu <= max_batch:
                    tb_l = _bucket_batch_size(n_lu, max_batch) if device.type == "mps" else n_lu
                    lu_pad = low_u.astype(np.int64, copy=False)
                    if tb_l > n_lu:
                        lu_pad = np.pad(lu_pad, (0, tb_l - n_lu), mode="constant", constant_values=0)
                    low_u_t = torch.from_numpy(np.ascontiguousarray(lu_pad, dtype=np.int64)).to(
                        device=device, dtype=torch.long
                    )
                    p10_t, p5_t = model.delta_net.forward_penalties(single_pl[low_u_t], single_gl6[low_u_t])
                    delta_chunks.append((torch.stack((p10_t, p5_t), dim=-1), n_lu))
                else:
                    for s in range(0, n_lu, max_batch):
                        e = min(n_lu, s + max_batch)
                        cn_l = e - s
                        tb_l = _bucket_batch_size(cn_l, max_batch) if device.type == "mps" else cn_l
                        sub = low_u[s:e]
                        rs, ls, lvs = r_u[sub], l_u[sub], lv_u[sub]
                        if tb_l > cn_l:
                            pad = tb_l - cn_l
                            rs = np.pad(rs, ((0, pad), (0, 0)), mode="constant")
                            ls = np.pad(ls, (0, pad), mode="constant")
                            lvs = np.pad(lvs, (0, pad), mode="constant", constant_values=int(lvs[0]))
                        pl, gl6 = build_raw_inputs(
                            fe, rs, ls, lvs, max_lines, device,
                            rem_horizon=rem_horizon, stationary=stationary, use_das_globals=False,
                        )
                        p10_t, p5_t = model.delta_net.forward_penalties(pl, gl6)
                        delta_chunks.append((torch.stack((p10_t, p5_t), dim=-1), cn_l))

            if len(dev_chunks) == 1:
                v_full_u = dev_chunks[0][0].cpu().numpy()[: dev_chunks[0][1]].astype(np.float32, copy=False)
            else:
                v_full_u = np.concatenate(
                    [t.cpu().numpy()[:c] for t, c in dev_chunks], axis=0
                ).astype(np.float32, copy=False)
            pen_u: np.ndarray | None = None
            if delta_chunks:
                if len(delta_chunks) == 1:
                    pen_u = delta_chunks[0][0].cpu().numpy()[: delta_chunks[0][1]].astype(np.float32, copy=False)
                else:
                    pen_u = np.concatenate(
                        [t.cpu().numpy()[:c] for t, c in delta_chunks], axis=0
                    ).astype(np.float32, copy=False)
        finally:
            if was_training:
                target_m.train()

        if not np.all(np.isfinite(v_full_u)):
            raise RuntimeError("Non-finite base prediction in infer_all7_values_dedup")

        v_out = v_full_u[inv_map]
        if pen_u is not None:
            if not np.all(np.isfinite(pen_u)):
                raise RuntimeError("Non-finite delta_net penalty in infer_all7_values_dedup")
            p10_u = pen_u[:, :, 0]
            p5_u = pen_u[:, :, 1]
            is_mid_low = (d_u8[low_idx] >= DAS_MID_THRESHOLD)[:, None]
            pen = np.where(is_mid_low, p10_u[low_inv], p5_u[low_inv])
            v_out[low_idx] = np.maximum(v_out[low_idx] - pen, np.float32(0.0))
        return v_out, n_u

    if das_u8 is not None:
        d_u8 = _validate_das_u8(das_u8, n, "infer_all7_values_dedup.das_u8")
        das_enc = das_encoding_for_global_dim(int(getattr(model, "global_dim", BASE_GLOBAL_DIM)))
        d_key = np.clip(d_u8, 5, DAS_FULL_THRESHOLD).astype(np.uint8) if das_enc == "scalar1" else d_u8
        n_u = int(
            lib.tr_dedup_boards_das(
                n,
                r_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                l_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                lv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                d_key.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                uniq_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                inv_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        )
        if n_u < 0:
            raise RuntimeError(f"tr_dedup_boards_das failed (n={n})")
        u_idx = uniq_idx[:n_u]
        v_u = infer_all7_values(
            model, fe, r_c[u_idx], l_c[u_idx], lv_c[u_idx], max_lines, device, max_batch, use_bf16,
            rem_horizon=rem_horizon, stationary=stationary, das_u8=d_u8[u_idx],
        )
        return v_u[inv_map], n_u

    n_u = int(
        lib.tr_dedup_boards(
            n,
            r_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            l_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            lv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            uniq_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            inv_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    if n_u < 0:
        raise RuntimeError(f"tr_dedup_boards failed (n={n})")
    u_idx = uniq_idx[:n_u]
    v_u = infer_all7_values(
        model, fe, r_c[u_idx], l_c[u_idx], lv_c[u_idx], max_lines, device, max_batch, use_bf16,
        rem_horizon=rem_horizon, stationary=stationary, das_u8=None,
    )
    return v_u[inv_map], n_u


@torch.inference_mode()
def infer_values(
    model: ConvRowTransformer,
    fe: BoardFeatureExtractor,
    rows_u16: np.ndarray,
    piece_u8: np.ndarray,
    lines_i32: np.ndarray,
    level_i32: np.ndarray,
    max_lines: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    *,
    value_mode: str = "prev_piece",
    rem_horizon: int | None = None,
    stationary: bool = False,
    das_u8: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluates afterstate value V_after(afterBoard, prevPiece, nextLines, nextLevel[, das]) in Teq.

    - value_mode == 'prev_piece': gathers head[prevPiece] directly.
    - value_mode == 'next_piece': network outputs 7 next-piece heads V(b', nextPiece); clamps
      each head to [0, v_max] and takes exact analytical NES expectation sum_q P_NES(q|prev)*V(b',q).
    """
    if value_mode not in VALID_VALUE_MODES:
        raise ValueError(f"Unsupported value_mode={value_mode!r}")
    das_enc = das_encoding_for_global_dim(int(getattr(model, "global_dim", BASE_GLOBAL_DIM)))
    is_fact = bool(getattr(model, "is_factorized_das", False))
    use_das_globals = (das_enc != "none") and (not is_fact)
    accepts_das = (das_enc != "none") or is_fact
    if accepts_das and das_u8 is None:
        raise ValueError(
            f"infer_values requires das_u8 for model with global_dim={getattr(model, 'global_dim', DAS_SCALAR_GLOBAL_DIM)}"
        )
    if (not accepts_das) and das_u8 is not None:
        raise ValueError(
            f"infer_values received das_u8 for non-DAS model (global_dim={getattr(model, 'global_dim', 6)})"
        )
    if use_bf16 and getattr(model, "fp16_trunk_mode", False):
        raise ValueError("Cannot combine use_bf16=True with fp16_trunk_mode")
    if use_bf16 and is_fact:
        raise ValueError("FactorizedDasModel does not support use_bf16=True; pass use_bf16=False")
    n = int(rows_u16.shape[0])
    if das_u8 is not None and das_u8.shape != (n,):
        raise ValueError(f"infer_values das_u8 shape {das_u8.shape} != ({n},)")
    if n == 0:
        return np.empty(0, dtype=np.float32)

    target_m = model.base_model if is_fact else model
    was_training = bool(target_m.training)
    if was_training:
        target_m.eval()
    nes_prob_t = get_nes_transition_tensor(device) if value_mode == "next_piece" else None
    v_max_f = float(model.head.v_max)
    dev_chunks: list[tuple[torch.Tensor, int]] = []
    try:
        for s in range(0, n, max_batch):
            e = min(n, s + max_batch)
            chunk_n = e - s
            target_b = _bucket_batch_size(chunk_n, max_batch) if device.type == "mps" else chunk_n
            r_sub = rows_u16[s:e]
            p_sub = piece_u8[s:e]
            l_sub = lines_i32[s:e]
            lv_sub = level_i32[s:e]
            d_sub = das_u8[s:e] if das_u8 is not None else None

            if target_b > chunk_n:
                pad = target_b - chunk_n
                r_sub = np.pad(r_sub, ((0, pad), (0, 0)), mode="constant")
                p_sub = np.pad(p_sub, (0, pad), mode="constant")
                l_sub = np.pad(l_sub, (0, pad), mode="constant")
                lv_sub = np.pad(lv_sub, (0, pad), mode="constant", constant_values=int(lv_sub[0]))
                if d_sub is not None:
                    d_sub = np.pad(d_sub, (0, pad), mode="constant", constant_values=DAS_MAX_CHARGE)

            inp = build_raw_inputs(
                fe,
                r_sub,
                l_sub,
                lv_sub,
                max_lines,
                device,
                rem_horizon=rem_horizon,
                stationary=stationary,
                das_u8=d_sub if use_das_globals else None,
                use_das_globals=use_das_globals,
                das_encoding=das_enc if use_das_globals else "none",
            )
            p_t = torch.from_numpy(p_sub).to(device=device, dtype=torch.long)

            if is_fact:
                assert d_sub is not None
                d_sub_u8 = checked_int_array(d_sub, np.uint8, "infer_values.das_u8")
                if d_sub_u8.size > 0 and int(d_sub_u8.max()) > DAS_MAX_CHARGE:
                    raise ValueError(
                        f"infer_values das_u8 max {int(d_sub_u8.max())} > DAS_MAX_CHARGE ({DAS_MAX_CHARGE})"
                    )
                low_idx_cpu = np.flatnonzero(d_sub_u8 < DAS_FULL_THRESHOLD)
                d_t = torch.from_numpy(d_sub_u8).to(device=device, dtype=torch.int32)
                all7 = model.forward_with_das(
                    inp[0], inp[1], d_t, validate_bounds=False, low_idx_cpu=low_idx_cpu
                )
            elif use_bf16 and device.type == "mps":
                with torch.autocast("mps", dtype=torch.bfloat16):
                    feat = model._encode_features(inp)
                all7 = model.head(feat.float())
            else:
                all7 = model(inp)
            if value_mode == "next_piece":
                assert nes_prob_t is not None
                all7_clip = all7.clamp(0.0, v_max_f)
                probs = nes_prob_t.index_select(0, p_t)
                vals = (all7_clip * probs).sum(dim=1)
            else:
                vals = all7.gather(1, p_t.unsqueeze(1)).squeeze(1)
            dev_chunks.append((vals, chunk_n))

        if len(dev_chunks) == 1:
            t0, c0 = dev_chunks[0]
            out = t0.cpu().numpy()[:c0].astype(np.float32, copy=False)
        else:
            host_parts = [t.cpu().numpy()[:c] for t, c in dev_chunks]
            out = np.concatenate(host_parts, axis=0).astype(np.float32, copy=False)
    finally:
        if was_training:
            target_m.train()

    if not np.all(np.isfinite(out)):
        bad = int((~np.isfinite(out)).sum())
        raise RuntimeError(f"Non-finite network prediction detected ({bad}/{n} values)")
    return out


class SeamPayoutEvaluator:
    """Frozen continuation-regime value network providing exact seam payouts at cap crossing."""

    def __init__(
        self,
        ckpt_path: Path,
        fe: BoardFeatureExtractor,
        device: torch.device,
        max_batch: int = 6144,
        use_bf16: bool = False,
    ) -> None:
        self.ckpt_path = ckpt_path.expanduser().resolve()
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(f"Seam checkpoint not found: {self.ckpt_path}")
        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        for req in ("model_size", "max_lines", "num_bins", "start_level", "fixed_level"):
            if req not in ck or ck[req] is None:
                raise ValueError(f"Seam checkpoint {self.ckpt_path} missing metadata key {req!r}")
        self.model_size = str(ck["model_size"])
        self.value_mode = str(ck.get("value_mode", "prev_piece"))
        if self.value_mode != "next_piece":
            raise ValueError(
                f"Seam checkpoint {self.ckpt_path} must use value_mode='next_piece', got {self.value_mode!r}"
            )
        self.input_speed = str(ck.get("input_speed", "10hz"))
        if self.input_speed not in INPUT_SPEED_TO_CODE:
            raise ValueError(
                f"Seam checkpoint {self.ckpt_path} has unsupported input_speed={self.input_speed!r}"
            )
        self.use_das_globals = is_das_input_speed(self.input_speed)
        if self.use_das_globals:
            raw_gd = ck.get("global_dim", DAS_GLOBAL_DIM)
            if raw_gd is None or int(raw_gd) not in (DAS_SCALAR_GLOBAL_DIM, DAS_GLOBAL_DIM):
                raise ValueError(
                    f"Seam checkpoint {self.ckpt_path} has global_dim={raw_gd!r}, "
                    f"expected {DAS_SCALAR_GLOBAL_DIM} or {DAS_GLOBAL_DIM} for input_speed={self.input_speed!r}"
                )
            self.das_encoding = das_encoding_for_global_dim(int(raw_gd))
        else:
            raw_gd = ck.get("global_dim", BASE_GLOBAL_DIM)
            if raw_gd is None or int(raw_gd) != BASE_GLOBAL_DIM:
                raise ValueError(
                    f"Seam checkpoint {self.ckpt_path} has global_dim={raw_gd!r}, "
                    f"expected {BASE_GLOBAL_DIM} for input_speed={self.input_speed!r}"
                )
            self.das_encoding = "none"
        raw_use_das = ck.get("use_das_globals", self.use_das_globals)
        if raw_use_das is None or bool(raw_use_das) != self.use_das_globals:
            raise ValueError(
                f"Seam checkpoint {self.ckpt_path} has inconsistent input_speed={self.input_speed!r} "
                f"vs use_das_globals={raw_use_das!r}"
            )
        self.start_level = int(ck["start_level"])
        self.fixed_level = bool(ck["fixed_level"])
        self.stationary = bool(ck.get("stationary", False))
        raw_bl = ck.get("base_lines", 0)
        if raw_bl is None:
            raise ValueError(f"Seam checkpoint {self.ckpt_path} has invalid base_lines=None")
        self.base_lines = int(raw_bl)
        self.max_lines = int(ck["max_lines"])
        self.num_bins = int(ck["num_bins"])
        hl_v_min: float | None = None
        hl_v_max: float | None = None
        if self.stationary:
            if not self.fixed_level or self.base_lines != 0 or self.max_lines != 0:
                raise ValueError(
                    f"Stationary seam checkpoint {self.ckpt_path} requires fixed_level=True, "
                    f"base_lines=0, max_lines=0 (got fixed={self.fixed_level}, base={self.base_lines}, "
                    f"max_lines={self.max_lines})"
                )
            if ck.get("v_min") is None or ck.get("v_max") is None:
                raise ValueError(
                    f"Stationary seam checkpoint {self.ckpt_path} missing required v_min/v_max metadata"
                )
            hl_v_min = float(ck["v_min"])
            hl_v_max = float(ck["v_max"])
            self.rem_horizon = 0
        else:
            self.rem_horizon = resolve_rem_horizon(self.max_lines, ck.get("rem_horizon"))
        self.score_unit = score_unit_for_level(self.start_level)
        self.fe = fe
        self.device = device
        self.max_batch = int(max_batch)
        self.use_bf16 = bool(use_bf16)

        self.nested_seam_max_teq = float(ck.get("seam_max_teq") or 0.0)
        self.model = build_tabula_rasa_model(
            self.model_size,
            self.max_lines,
            self.num_bins,
            start_level=self.start_level,
            fixed_level=self.fixed_level,
            base_lines=self.base_lines,
            value_mode=self.value_mode,
            seam_max_teq=self.nested_seam_max_teq,
            stationary=self.stationary,
            hl_v_min=hl_v_min,
            hl_v_max=hl_v_max,
            use_das_globals=self.use_das_globals,
            das_encoding=self.das_encoding,
        ).to(device)
        skey = "ema_state_dict" if "ema_state_dict" in ck else "state_dict"
        if skey not in ck:
            raise KeyError(f"Seam checkpoint {self.ckpt_path} missing ema_state_dict/state_dict")
        validate_hlgauss_edges_match(
            ck[skey], float(self.model.head.v_min), float(self.model.head.v_max), str(self.ckpt_path)
        )
        self.model.load_state_dict(ck[skey], strict=True)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.weights_key = skey

    def seam_max_teq_in_units(self, caller_score_unit: float) -> float:
        return float(self.model.head.v_max) * (self.score_unit / float(caller_score_unit))

    def validate_caller_max_lines(self, caller_max_lines: int) -> None:
        if self.stationary:
            if int(caller_max_lines) <= 0:
                raise ValueError(
                    f"Stationary seam requires finite-horizon caller max_lines > 0, got {caller_max_lines}"
                )
            return
        if self.base_lines > 0 and int(caller_max_lines) != self.base_lines:
            raise ValueError(
                f"Seam checkpoint base_lines={self.base_lines} != caller max_lines={caller_max_lines}"
            )

    def is_compatible_input_speed(self, caller_input_speed: str) -> bool:
        """Returns True if this seam's physics match `caller_input_speed`.

        At Level 29+ (1G = 1 row/frame), any board with stack height >= 2 locks within 18 frames
        with zero post-RT branching, making stationary Level-29+ `das_qt` seams physically
        compatible with `das_qt_rt18` callers.
        """
        if caller_input_speed == self.input_speed:
            return True
        return (
            self.stationary
            and self.fixed_level
            and self.start_level >= 29
            and self.input_speed == "das_qt"
            and caller_input_speed == "das_qt_rt18"
        )

    def validate_caller_regime(
        self,
        caller_start_level: int,
        caller_fixed_level: bool,
        caller_base_lines: int,
        caller_max_lines: int,
        *,
        caller_input_speed: str | None = None,
        caller_use_das: bool | None = None,
        caller_name: str = "caller",
    ) -> None:
        """Validates caller speed/DAS parity, finite horizon, and exact exit-level continuity."""
        if caller_input_speed is not None and not self.is_compatible_input_speed(caller_input_speed):
            raise ValueError(
                f"{caller_name} input_speed={caller_input_speed!r} != seam input_speed={self.input_speed!r}"
            )
        if caller_use_das is not None and bool(caller_use_das) != self.use_das_globals:
            raise ValueError(
                f"{caller_name} use_das={bool(caller_use_das)} != seam use_das_globals={self.use_das_globals}"
            )
        if int(caller_max_lines) <= 0:
            raise ValueError(
                f"{caller_name} max_lines={caller_max_lines} must be > 0 when attaching a seam"
            )
        validate_base_lines(int(caller_start_level), bool(caller_fixed_level), int(caller_base_lines))
        if self.stationary or self.base_lines > 0:
            exit_level = level_for_lines(
                int(caller_start_level), bool(caller_fixed_level), int(caller_base_lines), int(caller_max_lines)
            )
            if exit_level != self.start_level:
                raise ValueError(
                    f"{caller_name} exits at level={exit_level} "
                    f"(start_level={caller_start_level}, fixed_level={caller_fixed_level}, "
                    f"base_lines={caller_base_lines}, max_lines={caller_max_lines}), "
                    f"but seam checkpoint starts at level={self.start_level}"
                )
        if (not self.stationary) and self.base_lines > 0:
            if int(caller_base_lines) != 0:
                raise ValueError(
                    f"{caller_name} caller_base_lines={caller_base_lines} > 0 is unsupported with "
                    f"non-stationary seam base_lines={self.base_lines}"
                )
            if int(caller_max_lines) != self.base_lines:
                raise ValueError(
                    f"{caller_name} max_lines={caller_max_lines} != seam checkpoint base_lines={self.base_lines}"
                )

    @torch.inference_mode()
    def eval_handoffs(
        self,
        rows_u16: np.ndarray,
        prev_piece_u8: np.ndarray,
        new_lines_i32: np.ndarray,
        caller_max_lines: int,
        caller_score_unit: float,
        *,
        das_u8: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluates cap-crossing handoff afterstates in caller Teq, zeroing spawn-dead pieces."""
        n = int(rows_u16.shape[0])
        if self.use_das_globals:
            if das_u8 is None:
                raise ValueError("SeamPayoutEvaluator(das_qt) requires explicit das_u8")
            das_arr = _validate_das_u8(das_u8, n, "seam_das")
        else:
            if das_u8 is not None:
                raise ValueError("SeamPayoutEvaluator(non-DAS) received unexpected das_u8")
            das_arr = None
        if n == 0:
            return np.empty(0, dtype=np.float32)
        self.validate_caller_max_lines(caller_max_lines)
        new_lines_arr = np.asarray(new_lines_i32, dtype=np.int32)
        if self.stationary:
            if int(new_lines_arr.min()) < int(caller_max_lines):
                raise ValueError(
                    f"Handoff new_lines min={int(new_lines_arr.min())} < caller_max_lines={caller_max_lines}"
                )
            local_lines = np.zeros(n, dtype=np.int32)
            seam_levels = np.full(n, self.start_level, dtype=np.int32)
        else:
            raw_local_lines = new_lines_arr - np.int32(caller_max_lines)
            if int(raw_local_lines.min()) < 0 or int(raw_local_lines.max()) >= self.max_lines:
                raise ValueError(
                    f"Handoff local_lines range [{int(raw_local_lines.min())}, {int(raw_local_lines.max())}] "
                    f"outside seam [0, {self.max_lines - 1}]"
                )
            local_lines = raw_local_lines
            seam_levels = np.array(
                [
                    level_for_lines(self.start_level, self.fixed_level, self.base_lines, int(l))
                    for l in local_lines
                ],
                dtype=np.int32,
            )
        # Mask out any next piece q in 0..6 that immediately spawn-collides on rows 0..1
        # (bit-identical to core_20row.hpp::collides20 at SPAWN_COL=3, initialY, rot=0;
        # in DAS+QT a collision-free spawn guarantees a legal vertical drop regardless of das).
        spawn_alive = (
            ((rows_u16[:, 0:1] & NES_SPAWN_ROW0_MASK[None, :]) == 0)
            & ((rows_u16[:, 1:2] & NES_SPAWN_ROW1_MASK[None, :]) == 0)
        )
        if not bool(spawn_alive.any()):
            return np.zeros(n, dtype=np.float32)
        raw7 = infer_all7_values(
            self.model,
            self.fe,
            rows_u16,
            local_lines,
            seam_levels,
            self.max_lines,
            self.device,
            self.max_batch,
            self.use_bf16,
            rem_horizon=self.rem_horizon,
            stationary=self.stationary,
            das_u8=das_arr,
        )
        v7 = np.where(spawn_alive, np.clip(raw7, 0.0, float(self.model.head.v_max)), np.float32(0.0))
        probs = NES_TRANSITION_PROB[np.asarray(prev_piece_u8, dtype=np.intp)]
        exp_v = (v7 * probs).sum(axis=1, dtype=np.float32)
        unit_ratio = np.float32(self.score_unit / float(caller_score_unit))
        return (exp_v * unit_ratio).astype(np.float32, copy=False)


def evaluate_l18_stack_probes(
    model: ConvRowTransformer,
    fe: BoardFeatureExtractor,
    max_lines: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    *,
    value_mode: str = "next_piece",
    target_well: int = 0,
    rem_horizon: int | None = None,
    probe_line: int = 60,
) -> dict[str, float]:
    """Evaluates Level-18-gravity (grav=0.0) flat well-stack height/hole probes in L18 Teq."""
    w = target_well if 0 <= target_well < BOARD_WIDTH else 0
    full_w = np.uint16(0x3FF ^ (1 << (9 - w)))

    def _clean(h: int) -> np.ndarray:
        b = np.zeros(BOARD_ROWS, dtype=np.uint16)
        if h > 0:
            b[BOARD_ROWS - h :] = full_w
        return b

    b_3h6 = _clean(6)
    for r_idx, col_off in ((19, 2), (17, 4), (16, 6)):
        c_h = (w + col_off) % BOARD_WIDTH
        b_3h6[r_idx] &= np.uint16(0x3FF ^ (1 << (9 - c_h)))
    b_sp18 = _clean(6)
    b_sp18[2:14] = np.uint16((1 << (9 - 4)) | (1 << (9 - 5)))

    names = ["H0", "H4", "H6", "3hH6", "H8", "H10", "H12", "H14", "H16", "spH18"]
    boards = np.stack(
        [_clean(0), _clean(4), _clean(6), b_3h6, _clean(8), _clean(10), _clean(12), _clean(14), _clean(16), b_sp18],
        axis=0,
    )
    eff_line = min(int(probe_line), max(0, max_lines - 1))
    n_b = boards.shape[0]
    rows_rep = np.repeat(boards, NUM_PIECES, axis=0)
    piece_rep = np.tile(np.arange(NUM_PIECES, dtype=np.uint8), n_b)
    lines_rep = np.full(n_b * NUM_PIECES, eff_line, dtype=np.int32)
    level_rep = np.full(n_b * NUM_PIECES, 18, dtype=np.int32)
    das_rep = (
        np.full(n_b * NUM_PIECES, DAS_MAX_CHARGE, dtype=np.uint8)
        if model_accepts_das_input(model)
        else None
    )
    vals = infer_values(
        model, fe, rows_rep, piece_rep, lines_rep, level_rep,
        max_lines, device, max_batch, use_bf16, value_mode=value_mode, rem_horizon=rem_horizon,
        das_u8=das_rep,
    ).reshape(n_b, NUM_PIECES).mean(axis=1)
    return {nm: round(float(v), 3) for nm, v in zip(names, vals)}


class ReplayBuffer:
    """Fixed-capacity rolling FIFO ring buffer of afterstate transitions and TD(lambda) targets."""

    def __init__(self, capacity: int, *, store_das: bool = False) -> None:
        self.capacity = int(capacity)
        self.store_das = bool(store_das)
        self.rows = np.empty((self.capacity, BOARD_ROWS), dtype=np.uint16)
        self.piece = np.empty(self.capacity, dtype=np.uint8)
        self.lines = np.empty(self.capacity, dtype=np.int32)
        self.level = np.empty(self.capacity, dtype=np.int32)
        self.target = np.empty(self.capacity, dtype=np.float32)
        self.das: np.ndarray | None = np.empty(self.capacity, dtype=np.uint8) if self.store_das else None
        self.size = 0
        self.cursor = 0
        self.total_added = 0

    def add_batch(
        self,
        rows: np.ndarray,
        piece: np.ndarray,
        lines: np.ndarray,
        level: np.ndarray,
        target: np.ndarray,
        das: np.ndarray | None = None,
    ) -> None:
        if self.store_das and das is None:
            raise ValueError("ReplayBuffer(store_das=True) requires das array in add_batch")
        if (not self.store_das) and das is not None:
            raise ValueError("ReplayBuffer(store_das=False) cannot accept das array in add_batch")
        n = int(target.shape[0])
        if n == 0:
            return
        if das is not None:
            das = checked_int_array(das, np.uint8, "replay.das")
            if das.shape != (n,):
                raise ValueError(f"ReplayBuffer.add_batch das shape {das.shape} != ({n},)")
            if int(das.max()) > DAS_MAX_CHARGE:
                raise ValueError(f"ReplayBuffer.add_batch das max={int(das.max())} exceeds {DAS_MAX_CHARGE}")
        if not np.all(np.isfinite(target)):
            raise RuntimeError("Refusing to insert non-finite targets into ReplayBuffer")
        if n >= self.capacity:
            rows = rows[-self.capacity :]
            piece = piece[-self.capacity :]
            lines = lines[-self.capacity :]
            level = level[-self.capacity :]
            target = target[-self.capacity :]
            if das is not None:
                das = das[-self.capacity :]
            n = self.capacity

        first = min(n, self.capacity - self.cursor)
        end = self.cursor + first
        self.rows[self.cursor : end] = rows[:first]
        self.piece[self.cursor : end] = piece[:first]
        self.lines[self.cursor : end] = lines[:first]
        self.level[self.cursor : end] = level[:first]
        self.target[self.cursor : end] = target[:first]
        if self.das is not None and das is not None:
            self.das[self.cursor : end] = das[:first]

        rem = n - first
        if rem > 0:
            self.rows[:rem] = rows[first:]
            self.piece[:rem] = piece[first:]
            self.lines[:rem] = lines[first:]
            self.level[:rem] = level[first:]
            self.target[:rem] = target[first:]
            if self.das is not None and das is not None:
                self.das[:rem] = das[first:]

        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.capacity, self.size + n)
        self.total_added += n

    def clear(self) -> None:
        self.size = 0
        self.cursor = 0

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> ReplayBatch:
        """Returns 5-tuple (rows, piece, lines, level, target), or 6-tuple (..., das) when store_das=True."""
        idx = rng.integers(0, self.size, size=batch_size)
        if self.das is not None:
            return (
                self.rows[idx],
                self.piece[idx],
                self.lines[idx],
                self.level[idx],
                self.target[idx],
                self.das[idx],
            )
        return self.rows[idx], self.piece[idx], self.lines[idx], self.level[idx], self.target[idx]


REPLAY_BAND_OPTIONAL = ("endgame", "burst", "reach")
BURST_RECOVERY_TAIL = 15
REACH_WINDOW_STEPS = 20


class BandStratifiedReplayBuffer:
    """Multi-ring replay buffer enforcing fixed sampling quotas across named bands.

    Bands are chosen from `("endgame", "burst", "reach")` with `main` receiving the remainder
    (`1.0 - sum(active)`). Only active bands (`frac > 0.0`) allocate a ring and receive rows.
    Routing precedence:
      1. `lines >= endgame_min_line` (when `endgame` active) -> `endgame` (includes endgame topouts)
      2. `is_reach` mask (when `reach` active: start-pool reset window) -> `reach`
      3. `is_burst` mask (when `burst` active: organic burst + recovery tail) -> `burst`
      4. everything else -> `main`
    During warmup, any ring below its quota (including `main`) is capped at its current size and
    the shortfall spills into active rings with slack. Only when total `size < batch_size` is
    oversampling with replacement used (`main` absorbs the deficit if non-empty; otherwise active
    non-empty rings split it).
    """

    def __init__(
        self,
        capacities: dict[str, int],
        band_fracs: dict[str, float],
        endgame_min_line: int,
        *,
        store_das: bool = False,
    ) -> None:
        if endgame_min_line < 0:
            raise ValueError(f"endgame_min_line must be >= 0, got {endgame_min_line}")
        for name, frac in band_fracs.items():
            if name not in REPLAY_BAND_OPTIONAL:
                raise ValueError(f"Unknown replay band {name!r} (valid: {REPLAY_BAND_OPTIONAL})")
            if not math.isfinite(frac) or frac < 0.0:
                raise ValueError(f"Replay band {name!r} frac must be finite and >= 0, got {frac!r}")
        active_fracs = {k: float(v) for k, v in band_fracs.items() if float(v) > 0.0}
        if sum(active_fracs.values()) >= 1.0:
            raise ValueError(f"Sum of active replay band fracs must be < 1.0, got {active_fracs}")
        expected_rings = {"main"} | set(active_fracs.keys())
        if set(capacities.keys()) != expected_rings:
            raise ValueError(
                f"capacities keys {sorted(capacities.keys())} != expected {sorted(expected_rings)}"
            )
        for name, cap in capacities.items():
            if int(cap) <= 0:
                raise ValueError(f"Replay band {name!r} capacity must be > 0, got {cap}")
        self.store_das = bool(store_das)
        self.endgame_min_line = int(endgame_min_line)
        self.band_fracs = active_fracs
        self.active_order = tuple(n for n in REPLAY_BAND_OPTIONAL if n in active_fracs)
        self.rings: dict[str, ReplayBuffer] = {
            name: ReplayBuffer(int(capacities[name]), store_das=self.store_das)
            for name in ("main", *self.active_order)
        }
        self.main = self.rings["main"]

    @property
    def capacity(self) -> int:
        return sum(r.capacity for r in self.rings.values())

    @property
    def size(self) -> int:
        return sum(r.size for r in self.rings.values())

    @property
    def total_added(self) -> int:
        return sum(r.total_added for r in self.rings.values())

    def band_sizes(self) -> dict[str, int]:
        return {name: ring.size for name, ring in self.rings.items()}

    def clear(self) -> None:
        for ring in self.rings.values():
            ring.clear()

    def _validate_bool_mask(self, name: str, arr: np.ndarray | None, n: int) -> None:
        if arr is None:
            return
        if not isinstance(arr, np.ndarray) or arr.dtype != np.bool_ or arr.shape != (n,):
            raise ValueError(
                f"BandStratifiedReplayBuffer.add_batch {name} must be bool ndarray shape ({n},), "
                f"got {type(arr).__name__} dtype={getattr(arr, 'dtype', None)} shape={getattr(arr, 'shape', None)}"
            )

    def add_batch(
        self,
        rows: np.ndarray,
        piece: np.ndarray,
        lines: np.ndarray,
        level: np.ndarray,
        target: np.ndarray,
        das: np.ndarray | None = None,
        is_burst: np.ndarray | None = None,
        is_reach: np.ndarray | None = None,
    ) -> None:
        if self.store_das and das is None:
            raise ValueError("BandStratifiedReplayBuffer(store_das=True) requires das array in add_batch")
        if (not self.store_das) and das is not None:
            raise ValueError("BandStratifiedReplayBuffer(store_das=False) cannot accept das array in add_batch")
        if target.ndim != 1:
            raise ValueError(f"BandStratifiedReplayBuffer.add_batch target shape {target.shape} must be 1D")
        n = int(target.shape[0])
        if n == 0:
            return
        # Validate shapes/values before mutating any ring so failed inserts are atomic for typed arrays.
        if rows.shape != (n, BOARD_ROWS):
            raise ValueError(f"BandStratifiedReplayBuffer.add_batch rows shape {rows.shape} != ({n}, {BOARD_ROWS})")
        if piece.shape != (n,):
            raise ValueError(f"BandStratifiedReplayBuffer.add_batch piece shape {piece.shape} != ({n},)")
        if lines.shape != (n,):
            raise ValueError(f"BandStratifiedReplayBuffer.add_batch lines shape {lines.shape} != ({n},)")
        if level.shape != (n,):
            raise ValueError(f"BandStratifiedReplayBuffer.add_batch level shape {level.shape} != ({n},)")
        self._validate_bool_mask("is_burst", is_burst, n)
        self._validate_bool_mask("is_reach", is_reach, n)
        if das is not None:
            das = checked_int_array(das, np.uint8, "replay.das")
            if das.shape != (n,):
                raise ValueError(f"BandStratifiedReplayBuffer.add_batch das shape {das.shape} != ({n},)")
            if int(das.max()) > DAS_MAX_CHARGE:
                raise ValueError(f"BandStratifiedReplayBuffer.add_batch das max={int(das.max())} exceeds {DAS_MAX_CHARGE}")
        if not np.all(np.isfinite(target)):
            raise RuntimeError("Refusing to insert non-finite targets into BandStratifiedReplayBuffer")

        unassigned = np.ones(n, dtype=np.bool_)
        masks: dict[str, np.ndarray] = {}
        if "endgame" in self.rings:
            m = lines >= self.endgame_min_line
            masks["endgame"] = m
            unassigned &= ~m
        if "reach" in self.rings and is_reach is not None:
            m = unassigned & is_reach
            masks["reach"] = m
            unassigned &= ~m
        if "burst" in self.rings and is_burst is not None:
            m = unassigned & is_burst
            masks["burst"] = m
            unassigned &= ~m
        masks["main"] = unassigned

        for name, mask in masks.items():
            if bool(np.any(mask)):
                self.rings[name].add_batch(
                    rows[mask],
                    piece[mask],
                    lines[mask],
                    level[mask],
                    target[mask],
                    das=das[mask] if das is not None else None,
                )

    def sample(self, batch_size: int, rng: np.random.Generator) -> ReplayBatch:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if self.size == 0:
            raise RuntimeError("Cannot sample from empty BandStratifiedReplayBuffer")

        targets: dict[str, int] = {
            name: int(round(batch_size * self.band_fracs[name])) for name in self.active_order
        }
        raw_sum = sum(targets.values())
        # If rounding across active bands exceeded batch_size, trim excess from target quotas before capping at size.
        if raw_sum > batch_size:
            excess = raw_sum - batch_size
            for name in reversed(self.active_order):
                if excess == 0:
                    break
                cut = min(targets[name], excess)
                targets[name] -= cut
                excess -= cut
            raw_sum = sum(targets.values())
        counts: dict[str, int] = {
            name: min(targets[name], self.rings[name].size) for name in self.active_order
        }
        counts["main"] = min(max(0, batch_size - raw_sum), self.main.size)

        # Distribute any warmup deficit round-robin across rings with remaining slack.
        deficit = batch_size - sum(counts.values())
        if deficit > 0:
            # Prefer active rings first so capped `main` spills to `endgame`/`burst`/`reach`;
            # include `main` last in case an active band was short while `main` has slack.
            order = (*self.active_order, "main")
            while deficit > 0:
                slacks = [n for n in order if counts[n] < self.rings[n].size]
                if not slacks:
                    break
                per = max(1, deficit // len(slacks))
                for n in slacks:
                    if deficit == 0:
                        break
                    give = min(per, self.rings[n].size - counts[n], deficit)
                    counts[n] += give
                    deficit -= give
        # Only when total buffer size < batch_size do we oversample (`main` if non-empty, else split across active).
        if deficit > 0:
            non_empty = [n for n in ("main", *self.active_order) if self.rings[n].size > 0]
            if "main" in non_empty:
                counts["main"] += deficit
            else:
                q, r = divmod(deficit, len(non_empty))
                for idx, n in enumerate(non_empty):
                    counts[n] += q + (1 if idx < r else 0)

        parts: list[ReplayBatch] = []
        for name in ("main", *self.active_order):
            cnt = counts[name]
            if cnt > 0:
                parts.append(self.rings[name].sample(cnt, rng))
        if len(parts) == 1:
            return parts[0]
        n_fields = 6 if self.store_das else 5
        return tuple(np.concatenate([p[i] for p in parts], axis=0) for i in range(n_fields))  # type: ignore[return-value]


class LowDasBoardBuffer:
    """Rolling ring buffer storing real gameplay low-DAS (d < 15) boards for DeltaDasNet training."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"Invalid LowDasBoardBuffer(capacity={capacity})")
        self.capacity = int(capacity)
        self.rows = np.empty((self.capacity, BOARD_ROWS), dtype=np.uint16)
        self.lines = np.empty(self.capacity, dtype=np.int32)
        self.level = np.empty(self.capacity, dtype=np.int32)
        self.das = np.empty(self.capacity, dtype=np.uint8)
        self.size = 0
        self.cursor = 0
        self.total_added = 0

    def add_batch(
        self,
        rows: np.ndarray,
        lines: np.ndarray,
        level: np.ndarray,
        das: np.ndarray,
    ) -> int:
        if rows.ndim != 2:
            raise ValueError(f"LowDasBoardBuffer expected 2D rows, got shape {rows.shape}")
        n = int(rows.shape[0])
        if n == 0:
            return 0
        if rows.shape != (n, BOARD_ROWS) or lines.shape != (n,) or level.shape != (n,):
            raise ValueError("LowDasBoardBuffer add_batch shape mismatch")
        if not (
            np.issubdtype(rows.dtype, np.integer)
            and np.issubdtype(lines.dtype, np.integer)
            and np.issubdtype(level.dtype, np.integer)
        ):
            raise ValueError("LowDasBoardBuffer rows/lines/level must have integer dtypes")
        das_arr = checked_int_array(das, np.uint8, "low_das_buf.das")
        if das_arr.shape != (n,) or int(das_arr.max()) > DAS_MAX_CHARGE:
            raise ValueError("LowDasBoardBuffer 'das' shape/value out of range")
        low_idx = np.flatnonzero(das_arr < DAS_FULL_THRESHOLD)
        if low_idx.size == 0:
            return 0
        r_lo, l_lo, lv_lo, d_lo = rows[low_idx], lines[low_idx], level[low_idx], das_arr[low_idx]
        m_all = int(r_lo.shape[0])
        sl = slice(-self.capacity, None) if m_all > self.capacity else slice(None)
        m = min(m_all, self.capacity)
        first = min(m, self.capacity - self.cursor)
        rem = m - first
        for dst, src in (
            (self.rows, r_lo[sl]),
            (self.lines, l_lo[sl]),
            (self.level, lv_lo[sl]),
            (self.das, d_lo[sl]),
        ):
            dst[self.cursor : self.cursor + first] = src[:first]
            if rem > 0:
                dst[:rem] = src[first:]
        self.cursor = (self.cursor + m) % self.capacity
        self.size = min(self.capacity, self.size + m)
        self.total_added += m_all
        return m

    def save_npz(self, path: Path) -> None:
        """Atomically writes captured low-DAS boards (`b_rows, b_lines, b_level, b_das`).

        Note: rows originate from chosen moves during self-play and may include terminal or
        cap-crossing boards without storing those flags; downstream DeltaDasNet trainers
        should filter appropriately if excluding terminal boards.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.npz")
        n = self.size
        try:
            np.savez(
                tmp,
                b_rows=self.rows[:n],
                b_lines=self.lines[:n],
                b_level=self.level[:n],
                b_das=self.das[:n],
            )
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


class DeadLeafReplayBuffer:
    """Rolling ring buffer storing exact all-7-head dead (V == 0.0) boards from search."""

    def __init__(self, capacity: int, *, store_das: bool = False) -> None:
        if capacity <= 0:
            raise ValueError(f"Invalid DeadLeafReplayBuffer(capacity={capacity})")
        self.capacity = int(capacity)
        self.store_das = bool(store_das)
        self.rows = np.empty((self.capacity, BOARD_ROWS), dtype=np.uint16)
        self.lines = np.empty(self.capacity, dtype=np.int32)
        self.level = np.empty(self.capacity, dtype=np.int32)
        self.das: np.ndarray | None = (
            np.empty(self.capacity, dtype=np.uint8) if self.store_das else None
        )
        self.size = 0
        self.cursor = 0
        self.total_added = 0

    def add_batch(
        self,
        rows: np.ndarray,
        lines: np.ndarray,
        level: np.ndarray,
        *,
        das: np.ndarray | None = None,
    ) -> int:
        if rows.ndim != 2:
            raise ValueError(f"DeadLeafReplayBuffer expected 2D rows, got shape {rows.shape}")
        n = int(rows.shape[0])
        if n == 0:
            return 0
        if self.store_das and das is None:
            raise ValueError("DeadLeafReplayBuffer(store_das=True) requires 'das'")
        if (not self.store_das) and das is not None:
            raise ValueError("DeadLeafReplayBuffer(store_das=False) cannot accept 'das'")
        if rows.shape != (n, BOARD_ROWS) or lines.shape != (n,) or level.shape != (n,):
            raise ValueError("DeadLeafReplayBuffer add_batch shape mismatch")
        if not (
            np.issubdtype(rows.dtype, np.integer)
            and np.issubdtype(lines.dtype, np.integer)
            and np.issubdtype(level.dtype, np.integer)
        ):
            raise ValueError("DeadLeafReplayBuffer rows/lines/level must have integer dtypes")
        if self.das is not None and das is not None:
            das_arr = checked_int_array(das, np.uint8, "dead_replay.das")
            if das_arr.shape != (n,) or int(das_arr.max()) > DAS_MAX_CHARGE:
                raise ValueError("DeadLeafReplayBuffer 'das' shape/value out of range")
        else:
            das_arr = None

        sl = slice(-self.capacity, None) if n > self.capacity else slice(None)
        m = min(n, self.capacity)
        first = min(m, self.capacity - self.cursor)
        rem = m - first
        for dst, src in ((self.rows, rows[sl]), (self.lines, lines[sl]), (self.level, level[sl])):
            dst[self.cursor : self.cursor + first] = src[:first]
            if rem > 0:
                dst[:rem] = src[first:]
        if self.das is not None and das_arr is not None:
            d_sl = das_arr[sl]
            self.das[self.cursor : self.cursor + first] = d_sl[:first]
            if rem > 0:
                self.das[:rem] = d_sl[first:]

        self.cursor = (self.cursor + m) % self.capacity
        self.size = min(self.capacity, self.size + m)
        self.total_added += m
        return m

    def clear(self) -> None:
        self.size = 0
        self.cursor = 0

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        if self.size <= 0:
            raise ValueError("DeadLeafReplayBuffer is empty")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        idx = rng.integers(0, self.size, size=batch_size)
        out: dict[str, np.ndarray] = {
            "rows": self.rows[idx],
            "lines": self.lines[idx],
            "level": self.level[idx],
            "v7": np.zeros((batch_size, NUM_PIECES), dtype=np.float32),
            "mask": np.ones((batch_size, NUM_PIECES), dtype=np.float32),
        }
        if self.das is not None:
            out["das"] = self.das[idx]
        return out


class SibDiffReplayBuffer:
    """Rolling ring buffer storing packed top-K sibling tuples for online V2_diff / v7 training."""

    def __init__(self, capacity: int, k_pad: int, *, store_das: bool = False, store_v7: bool = False) -> None:
        if capacity <= 0 or k_pad < 2:
            raise ValueError(f"Invalid SibDiffReplayBuffer(capacity={capacity}, k_pad={k_pad})")
        self.capacity = int(capacity)
        self.k_pad = int(k_pad)
        self.store_das = bool(store_das)
        self.store_v7 = bool(store_v7)
        self.rows = np.empty((self.capacity, self.k_pad, BOARD_ROWS), dtype=np.uint16)
        self.lines = np.empty((self.capacity, self.k_pad), dtype=np.int32)
        self.level = np.empty((self.capacity, self.k_pad), dtype=np.int32)
        self.das: np.ndarray | None = (
            np.empty((self.capacity, self.k_pad), dtype=np.uint8) if self.store_das else None
        )
        self.v7: np.ndarray | None = (
            np.empty((self.capacity, self.k_pad, NUM_PIECES), dtype=np.float32) if self.store_v7 else None
        )
        self.v7_mask: np.ndarray | None = (
            np.empty((self.capacity, self.k_pad), dtype=np.float32) if self.store_v7 else None
        )
        self.q2 = np.empty((self.capacity, self.k_pad), dtype=np.float32)
        self.imm = np.empty((self.capacity, self.k_pad), dtype=np.float32)
        self.term = np.empty((self.capacity, self.k_pad), dtype=np.float32)
        self.seam_payout = np.empty((self.capacity, self.k_pad), dtype=np.float32)
        self.dead_tie = np.empty((self.capacity, self.k_pad), dtype=np.float32)
        self.valid_mask = np.empty((self.capacity, self.k_pad), dtype=np.float32)
        self.best_j = np.empty(self.capacity, dtype=np.int64)
        self.prev_piece = np.empty(self.capacity, dtype=np.uint8)
        self.size = 0
        self.cursor = 0
        self.total_added = 0

    def add_batch(self, pack: dict[str, np.ndarray]) -> int:
        if not pack:
            return 0
        n = int(pack["best_j"].shape[0])
        if n == 0:
            return 0
        if self.store_das and "das" not in pack:
            raise ValueError("SibDiffReplayBuffer(store_das=True) requires 'das' in pack")
        if (not self.store_das) and ("das" in pack):
            raise ValueError("SibDiffReplayBuffer(store_das=False) cannot accept 'das' in pack")
        if self.store_v7 and ("v7" not in pack or "v7_mask" not in pack):
            raise ValueError("SibDiffReplayBuffer(store_v7=True) requires 'v7' and 'v7_mask' in pack")
        if (not self.store_v7) and ("v7" in pack or "v7_mask" in pack):
            raise ValueError("SibDiffReplayBuffer(store_v7=False) cannot accept 'v7'/'v7_mask' in pack")
        if pack["rows"].shape != (n, self.k_pad, BOARD_ROWS):
            raise ValueError(f"SibDiffReplayBuffer pack rows shape {pack['rows'].shape} != ({n}, {self.k_pad}, {BOARD_ROWS})")
        if not np.issubdtype(pack["rows"].dtype, np.integer):
            raise ValueError("SibDiffReplayBuffer pack 'rows' must have integer dtype")
        for key in ("lines", "level"):
            if key not in pack or pack[key].shape != (n, self.k_pad):
                raise ValueError(f"SibDiffReplayBuffer pack {key!r} invalid shape")
            if not np.issubdtype(pack[key].dtype, np.integer):
                raise ValueError(f"SibDiffReplayBuffer pack {key!r} must have integer dtype")
        for key in ("q2", "imm", "term", "seam_payout", "dead_tie", "valid_mask"):
            if key not in pack or pack[key].shape != (n, self.k_pad):
                raise ValueError(f"SibDiffReplayBuffer pack {key!r} invalid shape")
            if not np.all(np.isfinite(pack[key])):
                raise RuntimeError(f"Refusing to insert non-finite {key!r} into SibDiffReplayBuffer")
        if self.store_v7:
            if pack["v7"].shape != (n, self.k_pad, NUM_PIECES) or pack["v7_mask"].shape != (n, self.k_pad):
                raise ValueError("SibDiffReplayBuffer pack 'v7'/'v7_mask' invalid shape")
            if not (np.all(np.isfinite(pack["v7"])) and np.all(np.isfinite(pack["v7_mask"]))):
                raise RuntimeError("Refusing to insert non-finite 'v7'/'v7_mask' into SibDiffReplayBuffer")
            if float(pack["v7_mask"].min()) < 0.0 or float(pack["v7_mask"].max()) > 1.0:
                raise ValueError("SibDiffReplayBuffer pack 'v7_mask' values must lie in [0, 1]")
        if pack["best_j"].shape != (n,) or pack["prev_piece"].shape != (n,):
            raise ValueError("SibDiffReplayBuffer pack best_j/prev_piece invalid shape")
        if self.das is not None:
            das_arr = checked_int_array(pack["das"], np.uint8, "sib_replay.das")
            if das_arr.shape != (n, self.k_pad) or int(das_arr.max()) > DAS_MAX_CHARGE:
                raise ValueError("SibDiffReplayBuffer pack 'das' shape/value out of range")
        if int(pack["best_j"].min()) < 0 or int(pack["best_j"].max()) >= self.k_pad:
            raise ValueError("SibDiffReplayBuffer best_j out of range")
        if int(pack["prev_piece"].min()) < 0 or int(pack["prev_piece"].max()) >= NUM_PIECES:
            raise ValueError("SibDiffReplayBuffer prev_piece out of range")

        sl = slice(-self.capacity, None) if n > self.capacity else slice(None)
        m = min(n, self.capacity)
        first = min(m, self.capacity - self.cursor)
        rem = m - first

        arr_names = [
            "rows", "lines", "level", "q2", "imm", "term",
            "seam_payout", "dead_tie", "valid_mask", "best_j", "prev_piece",
        ]
        if self.das is not None:
            arr_names.append("das")
        if self.store_v7:
            arr_names.extend(["v7", "v7_mask"])
        for name in arr_names:
            src = pack[name][sl]
            dst = getattr(self, name)
            dst[self.cursor : self.cursor + first] = src[:first]
            if rem > 0:
                dst[:rem] = src[first:]

        self.cursor = (self.cursor + m) % self.capacity
        self.size = min(self.capacity, self.size + m)
        self.total_added += m
        return m

    def clear(self) -> None:
        self.size = 0
        self.cursor = 0

    def sample(self, batch_dec: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        idx = rng.integers(0, self.size, size=batch_dec)
        out = {
            "rows": self.rows[idx],
            "lines": self.lines[idx],
            "level": self.level[idx],
            "q2": self.q2[idx],
            "imm": self.imm[idx],
            "term": self.term[idx],
            "seam_payout": self.seam_payout[idx],
            "dead_tie": self.dead_tie[idx],
            "valid_mask": self.valid_mask[idx],
            "best_j": self.best_j[idx],
            "prev_piece": self.prev_piece[idx],
        }
        if self.das is not None:
            out["das"] = self.das[idx]
        if self.v7 is not None and self.v7_mask is not None:
            out["v7"] = self.v7[idx]
            out["v7_mask"] = self.v7_mask[idx]
        return out


def compute_td_lambda_targets(
    rewards_teq: np.ndarray,
    v_ema: np.ndarray,
    terminal_flags: np.ndarray,
    regrets: np.ndarray,
    hit_line_cap_last: bool,
    topped_out: bool,
    td_lambda: float,
    regret_scale: float = 0.25,
    seam_payout_last: float = 0.0,
) -> tuple[np.ndarray, int]:
    """Computes backward afterstate Retrace(lambda) remaining-score targets with regret shielding."""
    t_len = int(rewards_teq.shape[0])
    if t_len == 0:
        return np.empty(0, dtype=np.float32), 0

    seam_f = float(seam_payout_last) if hit_line_cap_last else 0.0
    targets = np.empty(t_len, dtype=np.float32)
    if hit_line_cap_last:
        targets[t_len - 1] = seam_f
        keep_count = t_len - 1
    elif topped_out:
        targets[t_len - 1] = 0.0
        keep_count = t_len
    else:
        targets[t_len - 1] = 0.0 if terminal_flags[t_len - 1] else float(v_ema[t_len - 1])
        keep_count = t_len

    base_lam = float(td_lambda)
    g_next = float(targets[t_len - 1])

    for t in range(t_len - 2, -1, -1):
        r_next = float(rewards_teq[t + 1])
        v_cur = 0.0 if terminal_flags[t] else float(v_ema[t])
        is_cap_end = (t + 1 == t_len - 1) and hit_line_cap_last
        v_boot = seam_f if is_cap_end else (0.0 if terminal_flags[t + 1] else float(v_ema[t + 1]))
        g_onpolicy = r_next + (1.0 - base_lam) * v_boot + base_lam * g_next
        reg = max(0.0, float(regrets[t + 1]))
        if reg >= BURST_REGRET_SENTINEL * 0.5:
            g_cur = v_cur
        elif regret_scale > 0.0 and reg > 0.0:
            c = math.exp(-reg / regret_scale)
            g_cur = (1.0 - c) * v_cur + c * g_onpolicy
        else:
            g_cur = g_onpolicy
        targets[t] = g_cur
        g_next = g_cur

    return targets[:keep_count], keep_count


def compute_next_piece_td_lambda_targets(
    rewards_teq: np.ndarray,
    v_cur_next: np.ndarray,
    v_after_exp: np.ndarray,
    terminal_flags: np.ndarray,
    regrets: np.ndarray,
    hit_line_cap_last: bool,
    topped_out: bool,
    td_lambda: float,
    regret_scale: float = 0.25,
    seam_payout_last: float = 0.0,
) -> tuple[np.ndarray, int]:
    """Computes Rao-Blackwellized Retrace(lambda) targets for V(afterBoard_t, nextPiece_t)."""
    t_len = int(rewards_teq.shape[0])
    if t_len == 0:
        return np.empty(0, dtype=np.float32), 0

    seam_f = float(seam_payout_last) if hit_line_cap_last else 0.0
    targets = np.empty(t_len, dtype=np.float32)
    if hit_line_cap_last:
        targets[t_len - 1] = seam_f
        keep_count = t_len - 1
    elif topped_out:
        targets[t_len - 1] = 0.0
        keep_count = t_len
    else:
        targets[t_len - 1] = 0.0 if terminal_flags[t_len - 1] else float(v_cur_next[t_len - 1])
        keep_count = t_len

    base_lam = float(td_lambda)
    g_next = float(targets[t_len - 1])

    for t in range(t_len - 2, -1, -1):
        r_next = float(rewards_teq[t + 1])
        is_cap_end = (t + 1 == t_len - 1) and hit_line_cap_last
        next_is_det_term = bool(terminal_flags[t + 1] != 0) or is_cap_end
        if next_is_det_term:
            g_onpolicy = r_next + (seam_f if is_cap_end else 0.0)
        else:
            g_onpolicy = (
                r_next
                + float(v_after_exp[t + 1])
                + base_lam * (g_next - float(v_cur_next[t + 1]))
            )
        reg = max(0.0, float(regrets[t + 1]))
        if reg >= BURST_REGRET_SENTINEL * 0.5:
            g_cur = 0.0 if terminal_flags[t] else float(v_cur_next[t])
        elif regret_scale > 0.0 and reg > 0.0:
            v_cur = 0.0 if terminal_flags[t] else float(v_cur_next[t])
            c = math.exp(-reg / regret_scale)
            g_cur = (1.0 - c) * v_cur + c * g_onpolicy
        else:
            g_cur = g_onpolicy
        targets[t] = g_cur
        g_next = g_cur

    return targets[:keep_count], keep_count


def update_ema(
    ema_model: torch.nn.Module,
    model: torch.nn.Module,
    decay: float,
    opt_step: int,
    *,
    cold_start_ramp: bool = True,
    update_bn_ema: bool = True,
) -> None:
    """EMA-updates parameters and (optionally) floating-point BatchNorm running stats cleanly."""
    eff_decay = min(decay, float(opt_step + 1) / float(opt_step + 10)) if cold_start_ramp else decay
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            if not p.requires_grad:
                continue
            p_ema.mul_(eff_decay).add_(p, alpha=1.0 - eff_decay)
        if update_bn_ema:
            for (name, b_ema), (_, b) in zip(ema_model.named_buffers(), model.named_buffers()):
                if "running_mean" in name or "running_var" in name:
                    b_ema.mul_(eff_decay).add_(b, alpha=1.0 - eff_decay)
                elif "num_batches_tracked" in name:
                    b_ema.copy_(b)


def format_well_hist(counts: np.ndarray) -> str:
    total = int(counts.sum())
    if total == 0:
        return "none"
    pcts = [f"c{c}:{100.0 * counts[c] / total:.0f}%" for c in range(BOARD_WIDTH) if counts[c] > 0]
    return " ".join(pcts)


def _cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def _cpu_optimizer_state_dict(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    raw = optimizer.state_dict()
    cpu_state: dict[Any, dict[str, Any]] = {}
    for k, v in raw["state"].items():
        cpu_state[k] = {
            sk: (sv.detach().cpu() if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()
        }
    return {"state": cpu_state, "param_groups": copy.deepcopy(raw["param_groups"])}


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def compute_candidate_q_values(
    env: CppBatchEnv,
    total: int,
    model: ConvRowTransformer,
    fe: BoardFeatureExtractor,
    max_lines: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    score_unit: float = SCORE_UNIT_L18_TETRIS,
    *,
    value_mode: str = "prev_piece",
    seam_eval: SeamPayoutEvaluator | None = None,
    rem_horizon: int | None = None,
    stationary: bool = False,
) -> tuple[np.ndarray, int]:
    """Computes Q = reward/score_unit + clamped V_cont (plus seam payout on cap-crossing moves)."""
    accepts_das = model_accepts_das_input(model)
    if env.use_das != accepts_das:
        raise ValueError(
            f"compute_candidate_q_values mismatch: env.use_das={env.use_das} "
            f"vs {describe_model_das_mode(model)}"
        )
    term_slice = env.terminal[:total]
    hit_cap_slice = env.hit_line_cap[:total]
    non_term_idx = np.flatnonzero(term_slice == 0)

    v_cont = np.zeros(total, dtype=np.float32)
    eval_count = int(non_term_idx.size)
    if eval_count == total:
        raw_v = infer_values(
            model,
            fe,
            env.rows[:total],
            env.piece[:total],
            env.lines[:total],
            env.level[:total],
            max_lines,
            device,
            max_batch,
            use_bf16,
            value_mode=value_mode,
            rem_horizon=rem_horizon,
            stationary=stationary,
            das_u8=env.das[:total] if env.use_das else None,
        )
        v_cont[:] = np.clip(raw_v, 0.0, float(model.head.v_max))
    elif eval_count > 0:
        raw_v = infer_values(
            model,
            fe,
            env.rows[non_term_idx],
            env.piece[non_term_idx],
            env.lines[non_term_idx],
            env.level[non_term_idx],
            max_lines,
            device,
            max_batch,
            use_bf16,
            value_mode=value_mode,
            rem_horizon=rem_horizon,
            stationary=stationary,
            das_u8=env.das[non_term_idx] if env.use_das else None,
        )
        v_cont[non_term_idx] = np.clip(raw_v, 0.0, float(model.head.v_max))

    if seam_eval is not None:
        if seam_eval.input_speed != env.input_speed or seam_eval.use_das_globals != env.use_das:
            raise ValueError(
                f"compute_candidate_q_values seam mismatch: env(speed={env.input_speed!r}, use_das={env.use_das}) "
                f"vs seam(speed={seam_eval.input_speed!r}, use_das={seam_eval.use_das_globals})"
            )
        cap_idx = np.flatnonzero(hit_cap_slice == 1)
        if cap_idx.size > 0:
            v_cont[cap_idx] = seam_eval.eval_handoffs(
                env.rows[cap_idx],
                env.piece[cap_idx],
                env.lines[cap_idx],
                max_lines,
                score_unit,
                das_u8=env.das[cap_idx] if env.use_das else None,
            )
            eval_count += int(cap_idx.size)

    # Ensure guaranteed instant top-out (terminal=1, hit_line_cap=0) always ranks strictly below
    # any surviving move that predicts 0.0 continuation.
    dead_spawn_mask = (term_slice == 1) & (hit_cap_slice == 0)
    if np.any(dead_spawn_mask):
        v_cont[dead_spawn_mask] = DEAD_SPAWN_TIEBREAK

    q_vals = env.reward[:total] * np.float32(1.0 / score_unit) + v_cont
    return q_vals, eval_count


def _pack_triggered_siblings(
    env: CppBatchEnv,
    triggered_games: list[tuple[int, int, int, np.ndarray]],
    q_out: np.ndarray,
    k_pad: int,
    inv_unit: np.float32,
    has_seam: bool,
    *,
    v7_all: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Packs top-K search siblings per triggered decision into (M, k_pad) V2_diff / v7 arrays."""
    m = len(triggered_games)
    rows = np.empty((m, k_pad, BOARD_ROWS), dtype=np.uint16)
    lines = np.empty((m, k_pad), dtype=np.int32)
    level = np.empty((m, k_pad), dtype=np.int32)
    das = np.empty((m, k_pad), dtype=np.uint8) if env.use_das else None
    q2 = np.empty((m, k_pad), dtype=np.float32)
    imm = np.empty((m, k_pad), dtype=np.float32)
    term = np.zeros((m, k_pad), dtype=np.float32)
    seam_payout = np.zeros((m, k_pad), dtype=np.float32)
    dead_tie = np.zeros((m, k_pad), dtype=np.float32)
    valid_mask = np.zeros((m, k_pad), dtype=np.float32)
    best_j = np.empty(m, dtype=np.int64)
    prev_piece = np.empty(m, dtype=np.uint8)
    v7_pack = np.zeros((m, k_pad, NUM_PIECES), dtype=np.float32) if v7_all is not None else None
    v7_mask = np.zeros((m, k_pad), dtype=np.float32) if v7_all is not None else None

    env_rows = env.rows
    env_lines = env.lines
    env_level = env.level
    env_reward = env.reward
    env_term = env.terminal
    env_hit = env.hit_line_cap
    env_piece = env.piece
    env_das = env.das if env.use_das else None

    for i, (_g, s, _e, top_idx) in enumerate(triggered_games):
        k = int(top_idx.size)
        if k > k_pad:
            raise ValueError(f"_pack_triggered_siblings k={k} > k_pad={k_pad}")
        cands = s + top_idx
        q_sl = q_out[cands]
        bj = int(np.argmax(q_sl))
        best_j[i] = bj
        prev_piece[i] = env_piece[cands[0]]

        # Fill 0..k-1 with the actual top siblings, and pad k..k_pad-1 with the best sibling
        # (real-board padding matching distill_2ply so BatchNorm stats never see dummy zeros).
        pad_cands = np.empty(k_pad, dtype=np.int32)
        pad_cands[:k] = cands
        if k < k_pad:
            pad_cands[k:] = cands[bj]

        rows[i] = env_rows[pad_cands]
        lines[i] = env_lines[pad_cands]
        level[i] = env_level[pad_cands]
        if das is not None and env_das is not None:
            das[i] = env_das[pad_cands]
        q2[i] = q_out[pad_cands]
        imm_row = env_reward[pad_cands] * inv_unit
        imm[i] = imm_row
        term_row = env_term[pad_cands] != 0
        hit_row = env_hit[pad_cands] != 0
        term[i] = term_row.astype(np.float32)
        if has_seam:
            seam_payout[i] = np.where(hit_row, q2[i] - imm_row, np.float32(0.0))
        dead_tie[i] = np.where(term_row & (~hit_row), np.float32(DEAD_SPAWN_TIEBREAK), np.float32(0.0))
        valid_mask[i, :k] = 1.0
        if v7_pack is not None and v7_mask is not None and v7_all is not None:
            v7_row = v7_all[pad_cands]
            # Dead non-cap siblings (and line-cap siblings when has_seam=False, matching distill_2ply)
            # carry exact 0.0 across all 7 heads; seam-capped siblings are masked out.
            zero_v7 = term_row if (not has_seam) else (term_row & (~hit_row))
            v7_row = np.where(zero_v7[:, None], np.float32(0.0), v7_row)
            v7_pack[i] = v7_row
            v7_mask[i, :k] = (~hit_row[:k]).astype(np.float32) if has_seam else np.float32(1.0)

    out: dict[str, np.ndarray] = {
        "rows": rows,
        "lines": lines,
        "level": level,
        "q2": q2,
        "imm": imm,
        "term": term,
        "seam_payout": seam_payout,
        "dead_tie": dead_tie,
        "valid_mask": valid_mask,
        "best_j": best_j,
        "prev_piece": prev_piece,
    }
    if das is not None:
        out["das"] = das
    if v7_pack is not None and v7_mask is not None:
        out["v7"] = v7_pack
        out["v7_mask"] = v7_mask
    return out


class DeadLeafChunkCollector:
    """Collects exact non-cap dead leaves (`term == 1, hit_cap == 0`) across expansion chunks with fair water-filling."""

    def __init__(self, max_collect: int, *, store_das: bool) -> None:
        if max_collect < 0:
            raise ValueError(f"max_collect must be >= 0, got {max_collect}")
        self.max_collect = int(max_collect)
        self.store_das = bool(store_das)
        self._r_parts: list[np.ndarray] = []
        self._l_parts: list[np.ndarray] = []
        self._lv_parts: list[np.ndarray] = []
        self._d_parts: list[np.ndarray] = []
        self.total_collected = 0

    def add_chunk(
        self,
        rows: np.ndarray,
        lines: np.ndarray,
        level: np.ndarray,
        term: np.ndarray,
        hit_cap: np.ndarray,
        das: np.ndarray | None = None,
    ) -> None:
        if self.max_collect <= 0 or rows.shape[0] == 0:
            return
        if self.store_das and das is None:
            raise ValueError("DeadLeafChunkCollector(store_das=True) requires das array")
        dead_idx = np.flatnonzero((term == 1) & (hit_cap == 0))
        if dead_idx.size == 0:
            return
        # Cap each chunk at max_collect so peak RAM stays bounded while keeping all chunks represented.
        if dead_idx.size > self.max_collect:
            stride_idx = np.linspace(0, dead_idx.size - 1, num=self.max_collect, dtype=np.int64)
            dead_idx = dead_idx[stride_idx]
        # Fancy indexing returns fresh contiguous copies, avoiding workspace aliasing.
        self._r_parts.append(rows[dead_idx])
        self._l_parts.append(lines[dead_idx])
        self._lv_parts.append(level[dead_idx])
        if self.store_das and das is not None:
            self._d_parts.append(das[dead_idx])
        self.total_collected += int(dead_idx.size)

    def finalize(self, dead_out: dict[str, np.ndarray]) -> None:
        dead_out.clear()
        if self.total_collected <= 0:
            return
        r_parts, l_parts, lv_parts, d_parts = self._r_parts, self._l_parts, self._lv_parts, self._d_parts
        if self.total_collected > self.max_collect:
            n_parts = len(r_parts)
            part_sizes = [int(p.shape[0]) for p in r_parts]
            quotas = [0] * n_parts
            rem_budget = self.max_collect
            while rem_budget > 0:
                active_idx = [pi for pi in range(n_parts) if quotas[pi] < part_sizes[pi]]
                if not active_idx:
                    break
                share = max(1, rem_budget // len(active_idx))
                progressed = 0
                for pi in active_idx:
                    if rem_budget <= 0:
                        break
                    take = min(share, part_sizes[pi] - quotas[pi], rem_budget)
                    quotas[pi] += take
                    rem_budget -= take
                    progressed += take
                if progressed == 0:
                    break
            sel_r: list[np.ndarray] = []
            sel_l: list[np.ndarray] = []
            sel_lv: list[np.ndarray] = []
            sel_d: list[np.ndarray] = []
            for pi, qn in enumerate(quotas):
                if qn <= 0:
                    continue
                if qn < part_sizes[pi]:
                    sidx = np.linspace(0, part_sizes[pi] - 1, num=qn, dtype=np.int64)
                    sel_r.append(r_parts[pi][sidx])
                    sel_l.append(l_parts[pi][sidx])
                    sel_lv.append(lv_parts[pi][sidx])
                    if self.store_das:
                        sel_d.append(d_parts[pi][sidx])
                else:
                    sel_r.append(r_parts[pi])
                    sel_l.append(l_parts[pi])
                    sel_lv.append(lv_parts[pi])
                    if self.store_das:
                        sel_d.append(d_parts[pi])
            r_parts, l_parts, lv_parts, d_parts = sel_r, sel_l, sel_lv, sel_d
        dead_out["rows"] = np.concatenate(r_parts, axis=0)
        dead_out["lines"] = np.concatenate(l_parts, axis=0)
        dead_out["level"] = np.concatenate(lv_parts, axis=0)
        if self.store_das:
            dead_out["das"] = np.concatenate(d_parts, axis=0)


def compute_search_q_values(
    env: CppBatchEnv,
    total: int,
    model: ConvRowTransformer,
    fe: BoardFeatureExtractor,
    max_lines: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    score_unit: float = SCORE_UNIT_L18_TETRIS,
    *,
    value_mode: str = "prev_piece",
    search_mode: str = "1ply",
    ply2_top_k: int = 4,
    max_pairs_chunk: int = 128,
    seam_eval: SeamPayoutEvaluator | None = None,
    rem_horizon: int | None = None,
    stationary: bool = False,
    sib_out: dict[str, np.ndarray] | None = None,
    collect_sib_v7: bool = False,
    dead_out: dict[str, np.ndarray] | None = None,
    dead_max_collect: int = 0,
) -> tuple[np.ndarray, int, int, int]:
    """Computes candidate Q values under 1ply or full_2ply expectimax.

    When sib_out is provided, clears it first and populates packed (M, ply2_top_k) sibling arrays
    matching distill_2ply's V2_diff schema for any triggered decision (empty if none triggered).
    When collect_sib_v7=True (requires sib_out), also populates exact backed-up `v7 (M,K,7)` and
    `v7_mask (M,K)` (1.0 on non-cap non-terminal & dead non-cap siblings, 0.0 on cap/seam siblings).
    When dead_out is provided with dead_max_collect > 0, clears it and harvests up to
    `dead_max_collect` ply-2 exact-0.0 dead leaves (`term2 == 1 & hit_cap2 == 0`).
    Returns (q_vals, n_boards_evaluated, n_triggered_games, n_active_games).
    """
    if sib_out is not None:
        sib_out.clear()
        if search_mode == "1ply":
            raise ValueError("sib_out requires search_mode != '1ply'")
        if value_mode != "next_piece":
            raise ValueError(f"sib_out requires value_mode='next_piece', got {value_mode!r}")
    if collect_sib_v7 and sib_out is None:
        raise ValueError("collect_sib_v7=True requires sib_out")
    if dead_out is not None:
        dead_out.clear()
        if dead_max_collect < 0:
            raise ValueError(f"dead_max_collect must be >= 0, got {dead_max_collect}")
        if dead_max_collect > 0 and search_mode == "1ply":
            raise ValueError("dead_out with dead_max_collect > 0 requires search_mode != '1ply'")
    if search_mode not in VALID_SEARCH_MODES:
        raise ValueError(f"Unsupported search_mode={search_mode!r} (expected one of {VALID_SEARCH_MODES})")
    if search_mode != "1ply" and int(ply2_top_k) < 2:
        raise ValueError(f"ply2_top_k must be >= 2 for search_mode={search_mode!r}, got {ply2_top_k}")
    q1, n_eval1 = compute_candidate_q_values(
        env, total, model, fe, max_lines, device, max_batch, use_bf16,
        score_unit=score_unit, value_mode=value_mode, seam_eval=seam_eval, rem_horizon=rem_horizon,
        stationary=stationary,
    )
    if search_mode == "1ply":
        n_active = int(np.count_nonzero(env.offsets[1:] > env.offsets[:-1]))
        return q1, n_eval1, 0, n_active

    triggered_games: list[tuple[int, int, int, np.ndarray]] = []
    pair_g_list: list[int] = []
    pair_c_list: list[int] = []
    pair_gidx_list: list[int] = []
    n_active = 0
    k_limit = max(1, int(ply2_top_k))

    for g in range(env.num_games):
        s = int(env.offsets[g])
        e = int(env.offsets[g + 1])
        cnt = e - s
        if cnt <= 0:
            continue
        n_active += 1
        if cnt == 1:
            continue
        q_g = q1[s:e]
        k = min(cnt, k_limit)
        if k == cnt:
            top_idx = np.arange(cnt, dtype=np.int32)
        else:
            top_idx = np.argpartition(q_g, -k)[-k:].astype(np.int32, copy=False)
        triggered_games.append((g, s, e, top_idx))
        for cidx in top_idx:
            gidx = s + int(cidx)
            if env.terminal[gidx] == 0:
                pair_g_list.append(g)
                pair_c_list.append(int(cidx))
                pair_gidx_list.append(gidx)

    n_triggered = len(triggered_games)
    if n_triggered == 0:
        return q1, n_eval1, 0, n_active

    q_out = q1.copy()
    for _, s, e, top_idx in triggered_games:
        q_out[s:e] = np.float32(MASKED_Q_SENTINEL)
        for cidx in top_idx:
            gidx = s + int(cidx)
            if env.terminal[gidx] != 0:
                q_out[gidx] = q1[gidx]

    n_pairs = len(pair_g_list)
    n_eval2 = 0
    inv_unit = np.float32(1.0 / score_unit)
    v_max_f = float(model.head.v_max)
    v7_all: np.ndarray | None = (
        np.zeros((total, NUM_PIECES), dtype=np.float32) if collect_sib_v7 else None
    )
    dead_collector = (
        DeadLeafChunkCollector(dead_max_collect, store_das=env.use_das)
        if (dead_out is not None and dead_max_collect > 0)
        else None
    )

    if n_pairs > 0:
        pair_g_arr = np.asarray(pair_g_list, dtype=np.int32)
        pair_c_arr = np.asarray(pair_c_list, dtype=np.int32)
        pair_gidx_arr = np.asarray(pair_gidx_list, dtype=np.int32)
        chunk_sz = max(1, int(max_pairs_chunk))
        for p0 in range(0, n_pairs, chunk_sz):
            p1 = min(n_pairs, p0 + chunk_sz)
            cg = pair_g_arr[p0:p1]
            cc = pair_c_arr[p0:p1]
            cgidx = pair_gidx_arr[p0:p1]
            if env.use_das:
                (
                    total2,
                    slot_off,
                    rows2,
                    piece2,
                    lines2,
                    level2,
                    reward2,
                    term2,
                    hit_cap2,
                    das2,
                ) = env.expand_2ply_das(cg, cc)
            else:
                (
                    total2,
                    slot_off,
                    rows2,
                    piece2,
                    lines2,
                    level2,
                    reward2,
                    term2,
                    hit_cap2,
                ) = env.expand_2ply(cg, cc)
                das2 = None
            if total2 > 0:
                if dead_collector is not None:
                    dead_collector.add_chunk(rows2, lines2, level2, term2, hit_cap2, das=das2)
                non_term2 = np.flatnonzero(term2 == 0)
                v_cont2 = np.zeros(total2, dtype=np.float32)
                if non_term2.size == total2:
                    raw_v2 = infer_values(
                        model, fe, rows2, piece2, lines2, level2, max_lines,
                        device, max_batch, use_bf16, value_mode=value_mode, rem_horizon=rem_horizon,
                        stationary=stationary, das_u8=das2,
                    )
                    v_cont2[:] = np.clip(raw_v2, 0.0, v_max_f)
                    n_eval2 += total2
                elif non_term2.size > 0:
                    raw_v2 = infer_values(
                        model, fe, rows2[non_term2], piece2[non_term2], lines2[non_term2],
                        level2[non_term2], max_lines, device, max_batch, use_bf16,
                        value_mode=value_mode, rem_horizon=rem_horizon, stationary=stationary,
                        das_u8=das2[non_term2] if das2 is not None else None,
                    )
                    v_cont2[non_term2] = np.clip(raw_v2, 0.0, v_max_f)
                    n_eval2 += int(non_term2.size)
                if seam_eval is not None:
                    cap2 = np.flatnonzero(hit_cap2 == 1)
                    if cap2.size > 0:
                        v_cont2[cap2] = seam_eval.eval_handoffs(
                            rows2[cap2],
                            piece2[cap2],
                            lines2[cap2],
                            max_lines,
                            score_unit,
                            das_u8=das2[cap2] if das2 is not None else None,
                        )
                        n_eval2 += int(cap2.size)
                q2_leaf = reward2 * inv_unit + v_cont2
            else:
                q2_leaf = np.empty(0, dtype=np.float32)

            prev_p = env.piece[cgidx]
            r1_teq = env.reward[cgidx] * inv_unit
            if v7_all is not None:
                q2_exp, v7_chunk = env.reduce_2ply_v7(prev_p, r1_teq, slot_off, q2_leaf)
                v7_all[cgidx] = v7_chunk
            else:
                q2_exp = env.reduce_2ply(prev_p, r1_teq, slot_off, q2_leaf)
            q_out[cgidx] = q2_exp

    if dead_collector is not None and dead_out is not None:
        dead_collector.finalize(dead_out)

    if sib_out is not None and triggered_games:
        sib_out.clear()
        sib_out.update(
            _pack_triggered_siblings(
                env,
                triggered_games,
                q_out,
                max(2, k_limit),
                inv_unit,
                has_seam=(seam_eval is not None),
                v7_all=v7_all,
            )
        )

    return q_out, n_eval1 + n_eval2, n_triggered, n_active


def _hist_mean_p90(hist: np.ndarray) -> tuple[float, float]:
    tot = int(hist.sum())
    if tot <= 0:
        return 0.0, 0.0
    vals = np.arange(hist.size, dtype=np.float64)
    mean_v = float((vals * hist).sum() / float(tot))
    cdf = np.cumsum(hist)
    p90_v = float(np.searchsorted(cdf, math.ceil(0.90 * tot)))
    return mean_v, p90_v


def _count_rows_with_holes(rows_u16: np.ndarray) -> np.ndarray:
    """Returns boolean mask (N,) indicating whether each board has >= 1 enclosed hole."""
    n = int(rows_u16.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.bool_)
    shifts = np.arange(BOARD_WIDTH - 1, -1, -1, dtype=np.uint16)
    bits = ((rows_u16[:, :, None] >> shifts[None, None, :]) & np.uint16(1)) != 0
    seen_above = np.logical_or.accumulate(bits, axis=1)
    return ((~bits) & seen_above).any(axis=(1, 2))


def compute_rt18_plan_q_values(
    env: CppBatchEnv,
    total_cands: int,
    model: ConvRowTransformer,
    fe: BoardFeatureExtractor,
    max_lines: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    *,
    score_unit: float,
    use_train_reward: bool,
    seam_eval: SeamPayoutEvaluator | None = None,
    rem_horizon: int | None = None,
    stationary: bool = False,
) -> tuple[int, int]:
    """Evaluates unique RT-18 candidate afterstates on MPS and scores all pre-RT plans in C++."""
    if not env.is_rt18:
        raise ValueError("compute_rt18_plan_q_values requires input_speed='das_qt_rt18'")
    term = env.terminal[:total_cands]
    hit_cap = env.hit_line_cap[:total_cands]
    v_all7 = np.zeros((total_cands, NUM_PIECES), dtype=np.float32)
    nt_idx = np.flatnonzero(term == 0)
    n_eval_uniq = 0
    if nt_idx.size > 0:
        v_nt, n_eval_uniq = infer_all7_values_dedup(
            env.lib,
            model,
            fe,
            env.rows[nt_idx],
            env.lines[nt_idx],
            env.level[nt_idx],
            max_lines,
            device,
            max_batch,
            use_bf16,
            rem_horizon=rem_horizon,
            stationary=stationary,
            das_u8=env.das[nt_idx],
            dedup=True,
        )
        v_all7[nt_idx] = np.maximum(v_nt, np.float32(0.0))
    if seam_eval is not None:
        if not seam_eval.is_compatible_input_speed(env.input_speed) or seam_eval.use_das_globals != env.use_das:
            raise ValueError(
                f"compute_rt18_plan_q_values seam mismatch: env=({env.input_speed}, das={env.use_das}) "
                f"vs seam=({seam_eval.input_speed}, das={seam_eval.use_das_globals})"
            )
        cap_idx = np.flatnonzero(hit_cap == 1)
        if cap_idx.size > 0:
            seam_vals = seam_eval.eval_handoffs(
                env.rows[cap_idx],
                env.piece[cap_idx],
                env.lines[cap_idx],
                max_lines,
                score_unit,
                das_u8=env.das[cap_idx],
            )
            v_all7[cap_idx, :] = seam_vals[:, None]
    total_plans = env.score_rt_plans(v_all7, score_unit, use_train_reward=use_train_reward)
    return total_plans, int(n_eval_uniq)


def run_greedy_eval(
    lib: ctypes.CDLL,
    model: ConvRowTransformer,
    fe: BoardFeatureExtractor,
    num_games: int,
    max_lines: int,
    eval_max_pieces: int,
    eval_seed: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    *,
    start_level: int = 18,
    fixed_level: bool = False,
    base_lines: int = 0,
    score_unit: float | None = None,
    return_per_game_scores: bool = False,
    value_mode: str = "prev_piece",
    search_mode: str = "1ply",
    ply2_top_k: int = 4,
    seam_eval: SeamPayoutEvaluator | None = None,
    rem_horizon: int | None = None,
    stop_check: Any = None,
    input_speed: str = "10hz",
    stationary: bool = False,
) -> dict[str, Any] | None:
    """Runs strictly unseeded, greedy (T=0) evaluation games from empty board at line 0."""
    if input_speed not in INPUT_SPEED_TO_CODE:
        raise ValueError(f"Unsupported input_speed={input_speed!r} (expected one of {VALID_INPUT_SPEEDS})")
    use_das = is_das_input_speed(input_speed)
    is_rt18 = is_rt18_input_speed(input_speed)
    if is_rt18 and value_mode != "next_piece":
        raise ValueError("run_greedy_eval with input_speed='das_qt_rt18' requires value_mode='next_piece'")
    if is_rt18 and search_mode != "1ply":
        raise ValueError("run_greedy_eval with input_speed='das_qt_rt18' requires search_mode='1ply'")
    if model_accepts_das_input(model) != use_das:
        raise ValueError(
            f"run_greedy_eval mismatch: input_speed={input_speed!r} vs {describe_model_das_mode(model)}"
        )
    if seam_eval is not None:
        if stationary:
            raise ValueError("run_greedy_eval cannot combine stationary=True with seam_eval")
        seam_eval.validate_caller_regime(
            start_level,
            fixed_level,
            base_lines,
            max_lines,
            caller_input_speed=input_speed,
            caller_use_das=use_das,
            caller_name="run_greedy_eval",
        )
    if score_unit is None:
        score_unit = score_unit_for_level(start_level)
    t0 = time.time()
    completed: list[EpisodeSummary] = []
    completed_das: list[EpisodeDasStats] = []
    zero_temps = np.zeros(num_games, dtype=np.float32)
    eval_boards = 0
    trig_sum = 0
    act_sum = 0
    mid_left_hist = np.zeros(BOARD_ROWS + 1, dtype=np.int64)
    mid_maxh_hist = np.zeros(BOARD_ROWS + 1, dtype=np.int64)
    handoff_g: list[int] = []
    handoff_rows: list[np.ndarray] = []
    handoff_piece: list[int] = []
    handoff_lines: list[int] = []
    handoff_das: list[int] = []

    with CppBatchEnv(
        lib,
        num_games,
        max_lines,
        eval_max_pieces,
        seed_frac=0.0,
        seed=eval_seed,
        start_level=start_level,
        fixed_level=fixed_level,
        base_lines=base_lines,
        seed_max_h=5 if start_level >= 19 else 7,
        target_well=-1,
        off_target_tet_mult=1.0,
        input_speed=input_speed,
        stationary=stationary,
    ) as env:
        while len(completed) < num_games:
            if stop_check is not None and stop_check():
                return None
            total = env.expand()
            if total == 0:
                break
            act_g = np.flatnonzero(env.offsets[1:] > env.offsets[:-1])
            if is_rt18:
                total_plans, n_eval = compute_rt18_plan_q_values(
                    env,
                    total,
                    model,
                    fe,
                    max_lines,
                    device,
                    max_batch,
                    use_bf16,
                    score_unit=score_unit,
                    use_train_reward=False,
                    seam_eval=seam_eval,
                    rem_horizon=rem_horizon,
                    stationary=stationary,
                )
                eval_boards += n_eval
                chosen_plan, _ = env.select_boltzmann_plans(
                    total_plans, zero_temps, min_tau=0.03, max_tau=0.40, top_k=5
                )
                n_done = env.step_rt(chosen_plan, auto_reset=False)
                assert env.chosen_cand_local is not None
                chosen_cands = env.chosen_cand_local
            else:
                q_vals, n_eval, n_trig, n_act = compute_search_q_values(
                    env,
                    total,
                    model,
                    fe,
                    max_lines,
                    device,
                    max_batch,
                    use_bf16,
                    score_unit=score_unit,
                    value_mode=value_mode,
                    search_mode=search_mode,
                    ply2_top_k=ply2_top_k,
                    seam_eval=seam_eval,
                    rem_horizon=rem_horizon,
                    stationary=stationary,
                )
                eval_boards += n_eval
                trig_sum += n_trig
                act_sum += n_act
                chosen_cands, _ = env.select_boltzmann(q_vals, zero_temps, min_tau=0.03, max_tau=0.40, top_k=5)
                n_done = env.step(chosen_cands, auto_reset=False)

            # Vectorized midgame stacking + handoff board capture from chosen afterstates
            if act_g.size > 0:
                g_cand = env.offsets[:-1][act_g] + chosen_cands[act_g]
                ch_lines = env.lines[g_cand]
                ch_hit = env.hit_line_cap[g_cand]
                mid_m = (ch_lines >= 40) & (ch_lines < 90) & (ch_hit == 0)
                if np.any(mid_m):
                    mr = env.rows[g_cand[mid_m]]
                    left_nz = (mr & np.uint16(0x300)) != 0
                    lh = np.where(left_nz.any(axis=1), BOARD_ROWS - np.argmax(left_nz, axis=1), 0)
                    any_nz = mr != 0
                    mh = np.where(any_nz.any(axis=1), BOARD_ROWS - np.argmax(any_nz, axis=1), 0)
                    mid_left_hist += np.bincount(lh, minlength=BOARD_ROWS + 1)
                    mid_maxh_hist += np.bincount(mh, minlength=BOARD_ROWS + 1)
                cap_m = np.flatnonzero(ch_hit == 1)
                for k_cap in cap_m:
                    ci = int(g_cand[k_cap])
                    handoff_g.append(int(act_g[k_cap]))
                    handoff_rows.append(env.rows[ci].copy())
                    handoff_piece.append(int(env.piece[ci]))
                    handoff_lines.append(int(env.lines[ci]))
                    if use_das:
                        handoff_das.append(int(env.das[ci]))

            for i in range(n_done):
                copy_sum = EpisodeSummary()
                ctypes.memmove(
                    ctypes.byref(copy_sum), ctypes.byref(env.summaries[i]), ctypes.sizeof(EpisodeSummary)
                )
                completed.append(copy_sum)
                if use_das:
                    copy_ds = EpisodeDasStats()
                    ctypes.memmove(
                        ctypes.byref(copy_ds), ctypes.byref(env.das_stats[i]), ctypes.sizeof(EpisodeDasStats)
                    )
                    completed_das.append(copy_ds)

    # Sort by gameIdx and assert complete alignment for exact paired SE calculations
    completed.sort(key=lambda s: int(s.gameIdx))
    if len(completed) != num_games or [int(s.gameIdx) for s in completed] != list(range(num_games)):
        raise RuntimeError(
            f"run_greedy_eval expected {num_games} aligned games, got {len(completed)}"
        )
    if use_das:
        completed_das.sort(key=lambda d: int(d.gameIdx))
        if len(completed_das) != num_games or [int(d.gameIdx) for d in completed_das] != list(range(num_games)):
            raise RuntimeError(
                f"run_greedy_eval expected {num_games} aligned EpisodeDasStats, got {len(completed_das)}"
            )
    scores = np.array([s.score for s in completed], dtype=np.float64)
    lines = np.array([s.lines for s in completed], dtype=np.float64)
    pieces = np.array([s.pieces for s in completed], dtype=np.float64)
    topped_arr = np.array([1 if s.toppedOut else 0 for s in completed], dtype=np.int32)
    surv = np.mean([1.0 if s.hitLineCap else 0.0 for s in completed]) if completed else 0.0
    topped = float(topped_arr.mean()) if completed else 0.0
    pcap = (
        np.mean([1.0 if (not s.hitLineCap and not s.toppedOut) else 0.0 for s in completed])
        if completed
        else 0.0
    )
    surv_m10 = float(100.0 * np.mean(lines >= max(0, max_lines - 10))) if completed else 0.0
    surv_m1 = float(100.0 * np.mean(lines >= max(0, max_lines - 1))) if completed else 0.0
    topouts_m1 = int(((topped_arr == 1) & (lines == max(0, max_lines - 1))).sum())

    mid_left_mean, mid_left_p90 = _hist_mean_p90(mid_left_hist)
    mid_maxh_mean, _ = _hist_mean_p90(mid_maxh_hist)
    mid_cnt = max(1, int(mid_left_hist.sum()))
    mid_left_ge6 = float(100.0 * mid_left_hist[6:].sum() / mid_cnt) if int(mid_left_hist.sum()) > 0 else 0.0
    mid_left_ge9 = float(100.0 * mid_left_hist[9:].sum() / mid_cnt) if int(mid_left_hist.sum()) > 0 else 0.0

    seam_pts_per_game = np.zeros(num_games, dtype=np.float64)
    ho_max_h = 0.0
    ho_holes_pct = 0.0
    ho_left_gt5_pct = 0.0
    ho_das_mean = 0.0
    ho_das_ge15_pct = 0.0
    mean_seam_pts_cond = 0.0
    if handoff_rows:
        ho_r = np.stack(handoff_rows, axis=0)
        ho_p = np.asarray(handoff_piece, dtype=np.uint8)
        ho_l = np.asarray(handoff_lines, dtype=np.int32)
        ho_d = np.asarray(handoff_das, dtype=np.uint8) if use_das else None
        ho_any = ho_r != 0
        ho_mh = np.where(ho_any.any(axis=1), BOARD_ROWS - np.argmax(ho_any, axis=1), 0)
        ho_lnz = (ho_r & np.uint16(0x300)) != 0
        ho_lh = np.where(ho_lnz.any(axis=1), BOARD_ROWS - np.argmax(ho_lnz, axis=1), 0)
        ho_max_h = float(ho_mh.mean())
        ho_holes_pct = float(100.0 * _count_rows_with_holes(ho_r).mean())
        ho_left_gt5_pct = float(100.0 * (ho_lh > 5).mean())
        if ho_d is not None:
            ho_das_mean = float(ho_d.mean())
            ho_das_ge15_pct = float(100.0 * (ho_d >= DAS_FULL_THRESHOLD).mean())
        if seam_eval is not None:
            ho_teq = seam_eval.eval_handoffs(ho_r, ho_p, ho_l, max_lines, score_unit, das_u8=ho_d)
            ho_pts = ho_teq.astype(np.float64) * float(score_unit)
            mean_seam_pts_cond = float(ho_pts.mean())
            for gi, pts_v in zip(handoff_g, ho_pts):
                seam_pts_per_game[gi] = float(pts_v)

    full_proxy = scores + seam_pts_per_game

    tot_s = sum(int(s.singles) for s in completed)
    tot_d = sum(int(s.doubles) for s in completed)
    tot_t = sum(int(s.triples) for s in completed)
    tot_tet = sum(int(s.tetrises) for s in completed)
    tot_lines_cleared = max(1, tot_s + 2 * tot_d + 3 * tot_t + 4 * tot_tet)

    tet_well = np.zeros(BOARD_WIDTH, dtype=np.int64)
    clean_well = np.zeros(BOARD_WIDTH, dtype=np.int64)
    for s in completed:
        for c in range(BOARD_WIDTH):
            tet_well[c] += int(s.tetrisWellCol[c])
            clean_well[c] += int(s.cleanWellCol[c])

    elapsed = time.time() - t0
    res: dict[str, Any] = {
        "games": len(completed),
        "mean_score": float(scores.mean()) if completed else 0.0,
        "median_score": float(np.median(scores)) if completed else 0.0,
        "max_score": float(scores.max()) if completed else 0.0,
        "se_score": float(scores.std(ddof=1) / math.sqrt(len(scores))) if len(scores) > 1 else 0.0,
        "surv_pct": float(100.0 * surv),
        "surv_m10_pct": surv_m10,
        "surv_m1_pct": surv_m1,
        "topouts_m1": topouts_m1,
        "topped_out_pct": float(100.0 * topped),
        "piece_cap_pct": float(100.0 * pcap),
        "mean_lines": float(lines.mean()) if completed else 0.0,
        "median_lines": float(np.median(lines)) if completed else 0.0,
        "p90_lines": float(np.percentile(lines, 90)) if completed else 0.0,
        "max_lines": float(lines.max()) if completed else 0.0,
        "mean_pieces": float(pieces.mean()) if completed else 0.0,
        "single_pct": float(100.0 * tot_s / tot_lines_cleared),
        "double_pct": float(100.0 * 2 * tot_d / tot_lines_cleared),
        "triple_pct": float(100.0 * 3 * tot_t / tot_lines_cleared),
        "trt_pct": float(400.0 * tot_tet / tot_lines_cleared),
        "tetrises_total": int(tot_tet),
        "tetris_well_hist": tet_well.tolist(),
        "clean_well_hist": clean_well.tolist(),
        "mid_left_mean": round(mid_left_mean, 2),
        "mid_left_p90": round(mid_left_p90, 1),
        "mid_left_ge6_pct": round(mid_left_ge6, 1),
        "mid_left_ge9_pct": round(mid_left_ge9, 1),
        "mid_max_h_mean": round(mid_maxh_mean, 2),
        "handoff_count": len(handoff_rows),
        "handoff_max_h": round(ho_max_h, 2),
        "handoff_holes_pct": round(ho_holes_pct, 1),
        "handoff_left_gt5_pct": round(ho_left_gt5_pct, 1),
        "eval_sec": elapsed,
        "eval_boards_per_sec": float(eval_boards / max(elapsed, 1e-6)),
        "ply2_trigger_pct": float(100.0 * trig_sum / max(act_sum, 1)),
    }
    if use_das:
        res.update(summarize_episode_das_stats(completed_das, int(pieces.sum())))
        if not stationary:
            res["handoff_das_mean"] = round(ho_das_mean, 2)
            res["handoff_das_ge15_pct"] = round(ho_das_ge15_pct, 1)
    if seam_eval is not None:
        res["mean_seam_pts_cond"] = mean_seam_pts_cond
        res["mean_full_proxy"] = float(full_proxy.mean())
        res["median_full_proxy"] = float(np.median(full_proxy))
        res["se_full_proxy"] = (
            float(full_proxy.std(ddof=1) / math.sqrt(len(full_proxy))) if len(full_proxy) > 1 else 0.0
        )
        res["max_full_proxy"] = float(full_proxy.max())
    if return_per_game_scores:
        res["per_game_scores"] = scores
        if seam_eval is not None:
            res["per_game_full_proxy"] = full_proxy
    return res


def make_temp_schedule(num_games: int, temp_profile: str) -> np.ndarray:
    """Assigns per-slot Boltzmann temperature multipliers across parallel games."""
    if temp_profile == "diverse":
        # 25% greedy (0.00), 25% low (0.08), 25% medium (0.20), 25% high (0.40)
        q = num_games // 4
        r = num_games - 3 * q
        return np.concatenate(
            [
                np.full(q, 0.00, dtype=np.float32),
                np.full(q, 0.08, dtype=np.float32),
                np.full(r, 0.20, dtype=np.float32),
                np.full(q, 0.40, dtype=np.float32),
            ]
        )
    if temp_profile == "sharp":
        # 25% greedy (0.00), 25% 0.03, 25% 0.08, 25% 0.15 (for Stage-2 2-ply fine-tuning)
        q = num_games // 4
        r = num_games - 3 * q
        return np.concatenate(
            [
                np.full(q, 0.00, dtype=np.float32),
                np.full(q, 0.03, dtype=np.float32),
                np.full(r, 0.08, dtype=np.float32),
                np.full(q, 0.15, dtype=np.float32),
            ]
        )
    if temp_profile == "warmstart":
        # 50% greedy (0.00), 25% 0.05, 25% 0.15 (for high-quality MC warm-start rollouts)
        q = num_games // 4
        g = num_games - 2 * q
        return np.concatenate(
            [
                np.full(g, 0.00, dtype=np.float32),
                np.full(q, 0.05, dtype=np.float32),
                np.full(q, 0.15, dtype=np.float32),
            ]
        )
    if temp_profile == "uniform":
        return np.full(num_games, 0.20, dtype=np.float32)
    raise ValueError(f"Unknown temp_profile={temp_profile!r}")


def _unpack_replay_batch(
    batch: ReplayBatch, use_das_globals: bool, caller: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    if len(batch) == 6:
        if not use_das_globals:
            raise ValueError(f"{caller} received 6-tuple (with das) for non-DAS model")
        return batch  # type: ignore[return-value]
    if len(batch) == 5:
        if use_das_globals:
            raise ValueError(f"{caller} requires 6-tuple (with das) for DAS model")
        rows_b, piece_b, lines_b, level_b, target_b = batch
        return rows_b, piece_b, lines_b, level_b, target_b, None
    raise ValueError(f"{caller} expected 5- or 6-tuple batch, got len={len(batch)}")


def _forward_train_logits(
    model: ConvRowTransformer, inp: dict[str, torch.Tensor], device: torch.device, use_bf16: bool
) -> torch.Tensor:
    if use_bf16 and device.type == "mps":
        with torch.autocast("mps", dtype=torch.bfloat16):
            feat = model._encode_features(inp)
        return model.head.forward_logits(feat.float())
    return model.head.forward_logits(model._encode_features(inp))


def compute_retrace_ce_loss(
    logits: torch.Tensor,
    head: HlGaussNnbHead,
    piece_t: torch.Tensor,
    target_t: torch.Tensor,
    *,
    sample_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Computes HL-Gauss cross-entropy loss on the active piece head per sample.

    When `sample_mask` (shape `(B,)`, 1=include, 0=exclude) is supplied, computes the masked mean
    over included samples and returns 0.0 when all entries are masked out.
    """
    idx_p = piece_t.view(-1, 1, 1).expand(-1, 1, logits.shape[-1])
    sel_logits = logits.gather(1, idx_p).squeeze(1)
    target_probs = head.target_probs(target_t)
    ce = -(target_probs * F.log_softmax(sel_logits, dim=-1)).sum(dim=-1)
    if sample_mask is not None:
        return (ce * sample_mask).sum() / sample_mask.sum().clamp(min=1.0)
    return ce.mean()


def compute_v2diff_loss(
    sib_probs: torch.Tensor,
    head: HlGaussNnbHead,
    nes_prob_t: torch.Tensor,
    prev_piece_t: torch.Tensor,
    imm_t: torch.Tensor,
    term_t: torch.Tensor,
    seam_t: torch.Tensor,
    dead_tie_t: torch.Tensor,
    q2_t: torch.Tensor,
    valid_m: torch.Tensor,
    best_j_t: torch.Tensor,
    diff_delta: float,
    has_pair_t: torch.Tensor | None = None,
    *,
    exp_v7_precomputed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Direct Sibling-Difference Huber loss normalized by delta over valid non-best sibling pairs."""
    if diff_delta <= 0.0:
        raise ValueError(f"diff_delta must be > 0, got {diff_delta}")
    dec_bs, k_pad = valid_m.shape
    if exp_v7_precomputed is not None:
        exp_v7 = exp_v7_precomputed
    else:
        v_max_f = float(head.v_max)
        exp_v7 = (sib_probs * head.centers).sum(dim=-1).clamp(0.0, v_max_f).view(dec_bs, k_pad, NUM_PIECES)
    nes_p = nes_prob_t.index_select(0, prev_piece_t).unsqueeze(1)
    v_exp = (exp_v7 * nes_p).sum(dim=-1)

    q_pred = imm_t + (1.0 - term_t) * v_exp + seam_t + dead_tie_t
    dq_pred = q_pred - q_pred.gather(1, best_j_t.unsqueeze(1))
    dq_true = q2_t - q2_t.gather(1, best_j_t.unsqueeze(1))

    not_best = torch.ones_like(valid_m)
    not_best.scatter_(1, best_j_t.unsqueeze(1), 0.0)
    pair_mask = valid_m * not_best
    if has_pair_t is not None:
        pair_mask = pair_mask * has_pair_t.unsqueeze(1)
    huber_raw = F.huber_loss(dq_pred, dq_true, reduction="none", delta=diff_delta) / diff_delta
    return (huber_raw * pair_mask).sum() / pair_mask.sum().clamp(min=1.0)


def compute_piece_diff_loss(
    exp_v7: torch.Tensor,
    v7_true: torch.Tensor,
    v7_mask: torch.Tensor,
    term_t: torch.Tensor,
    valid_m: torch.Tensor,
    best_j_t: torch.Tensor,
    diff_delta: float,
    has_pair_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Within-board per-piece sibling-difference Huber loss normalized by delta.

    Immediate reward, seam payout, and dead-spawn tiebreak cancel algebraically in
    (dq7_pred - dq7_true) when both the candidate and best_j are non-terminal and non-cap.
    """
    if diff_delta <= 0.0:
        raise ValueError(f"diff_delta must be > 0, got {diff_delta}")
    not_best = torch.ones_like(valid_m)
    not_best.scatter_(1, best_j_t.unsqueeze(1), 0.0)
    pair_mask = valid_m * not_best
    if has_pair_t is not None:
        pair_mask = pair_mask * has_pair_t.unsqueeze(1)
    bj_idx = best_j_t.view(-1, 1, 1).expand(-1, 1, NUM_PIECES)
    dv7_pred = exp_v7 - exp_v7.gather(1, bj_idx)
    dv7_true = v7_true - v7_true.gather(1, bj_idx)
    non_cap_nt = v7_mask * valid_m * (1.0 - term_t)
    best_j_ok = non_cap_nt.gather(1, best_j_t.unsqueeze(1))
    pdiff_mask = (pair_mask * non_cap_nt * best_j_ok).unsqueeze(-1).expand(-1, -1, NUM_PIECES)
    huber_p = F.huber_loss(dv7_pred, dv7_true, reduction="none", delta=diff_delta) / diff_delta
    return (huber_p * pdiff_mask).sum() / pdiff_mask.sum().clamp(min=1.0)


def compute_masked_anchor_ce_loss(
    logits_anc: torch.Tensor,
    head: HlGaussNnbHead,
    anc_v7_t: torch.Tensor,
    anc_mask_t: torch.Tensor,
) -> torch.Tensor:
    """Masked 7-head HL-Gauss cross-entropy loss over OOD anchor boards."""
    b_anc, _, num_bins = logits_anc.shape
    v_max_f = float(head.v_max)
    log_p_anc = F.log_softmax(logits_anc, dim=-1)
    tp_anc = head.target_probs(anc_v7_t.clamp(0.0, v_max_f).reshape(-1)).view(b_anc, NUM_PIECES, num_bins)
    ce_anc = -(tp_anc * log_p_anc).sum(dim=-1)
    return (ce_anc * anc_mask_t).sum() / anc_mask_t.sum().clamp(min=1.0)


def _set_train_mode_respecting_freeze(model: ConvRowTransformer) -> None:
    """Keeps trunk BatchNorm layers in eval mode when all non-head parameters are frozen."""
    all_trunk_frozen = not any(
        p.requires_grad for n, p in model.named_parameters() if not n.startswith("head.")
    )
    if all_trunk_frozen:
        model.eval()
        model.head.train()
    else:
        model.train()


def train_step(
    model: ConvRowTransformer,
    fe: BoardFeatureExtractor,
    optimizer: torch.optim.Optimizer,
    batch: ReplayBatch,
    max_lines: int,
    device: torch.device,
    use_bf16: bool,
    grad_clip: float,
    *,
    rem_horizon: int | None = None,
    stationary: bool = False,
) -> float:
    if grad_clip < 0.0:
        raise ValueError(f"grad_clip must be >= 0, got {grad_clip}")
    das_enc = das_encoding_for_global_dim(int(getattr(model, "global_dim", BASE_GLOBAL_DIM)))
    use_das = das_enc != "none"
    rows_b, piece_b, lines_b, level_b, target_b, das_b = _unpack_replay_batch(batch, use_das, "train_step")

    _set_train_mode_respecting_freeze(model)
    inp = build_raw_inputs(
        fe, rows_b, lines_b, level_b, max_lines, device,
        rem_horizon=rem_horizon, stationary=stationary, das_u8=das_b,
        use_das_globals=use_das, das_encoding=das_enc,
    )
    p_t = torch.from_numpy(piece_b).to(device=device, dtype=torch.long)
    t_t = torch.from_numpy(target_b).to(device=device, dtype=torch.float32)

    optimizer.zero_grad(set_to_none=True)
    logits = _forward_train_logits(model, inp, device, use_bf16)
    loss = compute_retrace_ce_loss(logits, model.head, p_t, t_t)
    loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if grad_clip > 0.0 and trainable:
        torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
    optimizer.step()
    loss_val = float(loss.item())
    if not math.isfinite(loss_val):
        raise RuntimeError(f"Non-finite training loss detected: {loss_val}")
    return loss_val


def train_step_v2diff(
    model: ConvRowTransformer,
    fe: BoardFeatureExtractor,
    optimizer: torch.optim.Optimizer,
    retrace_batch: ReplayBatch,
    max_lines: int,
    device: torch.device,
    use_bf16: bool,
    grad_clip: float,
    *,
    sib_batch: dict[str, np.ndarray] | None = None,
    ret_weight: float = 1.0,
    diff_weight: float = 0.0,
    diff_delta: float = 0.05,
    sib_v7_weight: float = 0.0,
    sib_piece_diff_weight: float = 0.0,
    anchor_batch: dict[str, np.ndarray] | None = None,
    anchor_weight: float = 0.0,
    dead_batch: dict[str, np.ndarray] | None = None,
    dead_weight: float = 0.0,
    extra_losses_out: dict[str, float] | None = None,
    rem_horizon: int | None = None,
    stationary: bool = False,
    mask_low_das: bool = False,
) -> tuple[float, float, float, float]:
    """Single-forward optimizer step: Retrace CE + optional V2_diff / sib v7 / piece_diff / anchor / dead leaves.

    When mask_low_das=True (strictly for DAS-free global_dim=6 base models in das_qt regimes),
    buffers carry exact integer `das`, `glob6` is fed without DAS inputs, and every loss term
    supervises strictly `das >= DAS_FULL_THRESHOLD` (15) boards so no low-DAS penalty leaks into V_full.
    Returns (total_loss, retrace_loss, diff_loss, anchor_loss). When extra_losses_out is provided,
    populates keys 'sib_v7', 'sib_pdiff', and 'dead'.
    """
    if (
        grad_clip < 0.0
        or not math.isfinite(ret_weight)
        or ret_weight < 0.0
        or diff_weight < 0.0
        or sib_v7_weight < 0.0
        or sib_piece_diff_weight < 0.0
        or anchor_weight < 0.0
        or dead_weight < 0.0
        or diff_delta <= 0.0
    ):
        raise ValueError(
            f"Invalid train_step_v2diff weights/params: grad_clip={grad_clip}, "
            f"ret_weight={ret_weight}, diff_weight={diff_weight}, sib_v7_weight={sib_v7_weight}, "
            f"sib_piece_diff_weight={sib_piece_diff_weight}, anchor_weight={anchor_weight}, "
            f"dead_weight={dead_weight}, diff_delta={diff_delta}"
        )
    need_sib = (diff_weight > 0.0) or (sib_v7_weight > 0.0) or (sib_piece_diff_weight > 0.0)
    if need_sib != (sib_batch is not None):
        raise ValueError("sib_batch must be provided iff any of diff_weight/sib_v7_weight/sib_piece_diff_weight > 0")
    if (anchor_weight > 0.0) != (anchor_batch is not None):
        raise ValueError("anchor_batch must be provided iff anchor_weight > 0")
    if (dead_weight > 0.0) != (dead_batch is not None):
        raise ValueError("dead_batch must be provided iff dead_weight > 0")

    das_enc = das_encoding_for_global_dim(int(getattr(model, "global_dim", BASE_GLOBAL_DIM)))
    use_das = das_enc != "none"
    if mask_low_das and use_das:
        raise ValueError(
            f"mask_low_das=True requires a DAS-free base model (global_dim={BASE_GLOBAL_DIM}), "
            f"got global_dim={getattr(model, 'global_dim', None)} ({das_enc!r})"
        )
    need_das_arrays = use_das or mask_low_das
    ret_rows, ret_piece, ret_lines, ret_level, ret_target, ret_das = _unpack_replay_batch(
        retrace_batch, need_das_arrays, "train_step_v2diff"
    )
    use_diff = sib_batch is not None and diff_weight > 0.0
    use_sib_v7 = sib_batch is not None and sib_v7_weight > 0.0
    use_sib_pdiff = sib_batch is not None and sib_piece_diff_weight > 0.0
    use_anchor = anchor_batch is not None and anchor_weight > 0.0
    use_dead = dead_batch is not None and dead_weight > 0.0
    ret_bs = int(ret_target.shape[0])

    rows_parts: list[np.ndarray] = [ret_rows]
    lines_parts: list[np.ndarray] = [ret_lines]
    level_parts: list[np.ndarray] = [ret_level]
    das_parts: list[np.ndarray] = [ret_das] if (use_das and ret_das is not None) else []

    n_dk = 0
    dec_bs = 0
    k_pad = 0
    if need_sib:
        assert sib_batch is not None
        if int(getattr(model.head, "num_pieces", 0)) != NUM_PIECES:
            raise ValueError("train_step_v2diff sibling losses require 7-head next_piece model")
        if (use_sib_v7 or use_sib_pdiff) and ("v7" not in sib_batch or "v7_mask" not in sib_batch):
            raise ValueError("sib_v7_weight/sib_piece_diff_weight require 'v7' and 'v7_mask' in sib_batch")
        dec_bs, k_pad = int(sib_batch["rows"].shape[0]), int(sib_batch["rows"].shape[1])
        n_dk = dec_bs * k_pad
        rows_parts.append(sib_batch["rows"].reshape(n_dk, BOARD_ROWS))
        lines_parts.append(sib_batch["lines"].reshape(n_dk))
        level_parts.append(sib_batch["level"].reshape(n_dk))
        if need_das_arrays and "das" not in sib_batch:
            raise ValueError("train_step_v2diff requires 'das' in sib_batch for DAS/mask_low_das mode")
        if use_das:
            das_parts.append(sib_batch["das"].reshape(n_dk))

    n_anc = 0
    if use_anchor:
        assert anchor_batch is not None
        n_anc = int(anchor_batch["rows"].shape[0])
        rows_parts.append(anchor_batch["rows"])
        lines_parts.append(anchor_batch["lines"])
        level_parts.append(anchor_batch["level"])
        if need_das_arrays and "das" not in anchor_batch:
            raise ValueError("train_step_v2diff requires 'das' in anchor_batch for DAS/mask_low_das mode")
        if use_das:
            das_parts.append(anchor_batch["das"])

    if use_dead:
        assert dead_batch is not None
        for key in ("rows", "lines", "level", "v7", "mask"):
            if key not in dead_batch:
                raise ValueError(f"train_step_v2diff missing required key {key!r} in dead_batch")
        rows_parts.append(dead_batch["rows"])
        lines_parts.append(dead_batch["lines"])
        level_parts.append(dead_batch["level"])
        if need_das_arrays and "das" not in dead_batch:
            raise ValueError("train_step_v2diff requires 'das' in dead_batch for DAS/mask_low_das mode")
        if use_das:
            das_parts.append(dead_batch["das"])

    in_rows = rows_parts[0] if len(rows_parts) == 1 else np.concatenate(rows_parts, axis=0)
    in_lines = lines_parts[0] if len(lines_parts) == 1 else np.concatenate(lines_parts, axis=0)
    in_level = level_parts[0] if len(level_parts) == 1 else np.concatenate(level_parts, axis=0)
    in_das = (das_parts[0] if len(das_parts) == 1 else np.concatenate(das_parts, axis=0)) if use_das else None

    _set_train_mode_respecting_freeze(model)
    inp = build_raw_inputs(
        fe, in_rows, in_lines, in_level, max_lines, device,
        rem_horizon=rem_horizon, stationary=stationary, das_u8=in_das,
        use_das_globals=use_das, das_encoding=das_enc,
    )
    p_ret = torch.from_numpy(ret_piece).to(device=device, dtype=torch.long)
    t_ret = torch.from_numpy(ret_target).to(device=device, dtype=torch.float32)

    optimizer.zero_grad(set_to_none=True)
    logits = _forward_train_logits(model, inp, device, use_bf16)

    ret_mask_t: torch.Tensor | None = None
    any_active_supervision = True
    if mask_low_das:
        assert ret_das is not None
        ret_full_np = _full_das_mask_np(ret_das, (ret_bs,), "train_step_v2diff.ret_das")
        ret_mask_t = torch.from_numpy(ret_full_np).to(device=device)
        any_active_supervision = bool(np.any(ret_full_np > 0.5))
    loss_ret = compute_retrace_ce_loss(logits[:ret_bs], model.head, p_ret, t_ret, sample_mask=ret_mask_t)
    loss = float(ret_weight) * loss_ret

    loss_diff_t = torch.zeros((), device=device)
    loss_sib_v7_t = torch.zeros((), device=device)
    loss_sib_pdiff_t = torch.zeros((), device=device)
    if need_sib:
        assert sib_batch is not None
        logits_dk = logits[ret_bs : ret_bs + n_dk]
        log_p_dk = F.log_softmax(logits_dk, dim=-1) if use_sib_v7 else None
        if use_diff or use_sib_pdiff:
            sib_probs = log_p_dk.exp() if log_p_dk is not None else F.softmax(logits_dk, dim=-1)
            v_max_f = float(model.head.v_max)
            exp_v7 = (sib_probs * model.head.centers).sum(dim=-1).clamp(0.0, v_max_f).view(dec_bs, k_pad, NUM_PIECES)
        else:
            sib_probs = None
            exp_v7 = None
        valid_m = torch.from_numpy(sib_batch["valid_mask"]).to(device=device, dtype=torch.float32)
        term_t = torch.from_numpy(sib_batch["term"]).to(device=device, dtype=torch.float32)
        best_j_t = torch.from_numpy(sib_batch["best_j"]).to(device=device, dtype=torch.long)
        if mask_low_das:
            diff_valid_m, has_pair_t = apply_sibling_full_das_mask(
                sib_batch["das"], valid_m, best_j_t, device, name="train_step_v2diff.sib_das"
            )
            if not any_active_supervision:
                sib_full_np = _full_das_mask_np(sib_batch["das"], (dec_bs, k_pad), "train_step_v2diff.sib_das") > 0.5
                valid_full_np = (np.asarray(sib_batch["valid_mask"]) > 0.5) & sib_full_np
                bj_np = np.asarray(sib_batch["best_j"], dtype=np.int64)
                bj_full_np = sib_full_np[np.arange(dec_bs), bj_np]
                if use_sib_v7:
                    v7_m_np = (np.asarray(sib_batch["v7_mask"]) > 0.5) & valid_full_np
                    any_active_supervision = any_active_supervision or bool(np.any(v7_m_np))
                if use_diff:
                    any_active_supervision = any_active_supervision or bool(
                        np.any((valid_full_np.sum(axis=1) >= 2) & bj_full_np)
                    )
                if use_sib_pdiff:
                    v7_m_np = (np.asarray(sib_batch["v7_mask"]) > 0.5) & valid_full_np
                    non_term_np = np.asarray(sib_batch["term"]) == 0
                    pdiff_ok_np = v7_m_np & non_term_np
                    bj_pdiff_np = pdiff_ok_np[np.arange(dec_bs), bj_np]
                    any_active_supervision = any_active_supervision or bool(
                        np.any((pdiff_ok_np.sum(axis=1) >= 2) & bj_pdiff_np)
                    )
        else:
            diff_valid_m = valid_m
            has_pair_t = (valid_m.sum(dim=1) >= 2.0).to(dtype=torch.float32)

        if use_diff:
            assert sib_probs is not None and exp_v7 is not None
            loss_diff_t = compute_v2diff_loss(
                sib_probs,
                model.head,
                get_nes_transition_tensor(device),
                torch.from_numpy(sib_batch["prev_piece"]).to(device=device, dtype=torch.long),
                torch.from_numpy(sib_batch["imm"]).to(device=device, dtype=torch.float32),
                term_t,
                torch.from_numpy(sib_batch["seam_payout"]).to(device=device, dtype=torch.float32),
                torch.from_numpy(sib_batch["dead_tie"]).to(device=device, dtype=torch.float32),
                torch.from_numpy(sib_batch["q2"]).to(device=device, dtype=torch.float32),
                diff_valid_m,
                best_j_t,
                diff_delta,
                has_pair_t=has_pair_t,
                exp_v7_precomputed=exp_v7,
            )
            loss = loss + float(diff_weight) * loss_diff_t

        if use_sib_v7 or use_sib_pdiff:
            v7_t = torch.from_numpy(sib_batch["v7"]).to(device=device, dtype=torch.float32)
            v7_m_t = torch.from_numpy(sib_batch["v7_mask"]).to(device=device, dtype=torch.float32) * diff_valid_m
            if use_sib_v7:
                assert log_p_dk is not None
                v7_m_h7 = v7_m_t.reshape(n_dk, 1).expand(-1, NUM_PIECES)
                v_max_f = float(model.head.v_max)
                tp_v7 = model.head.target_probs(v7_t.clamp(0.0, v_max_f).reshape(-1)).view(
                    n_dk, NUM_PIECES, int(logits_dk.shape[-1])
                )
                ce_v7 = -(tp_v7 * log_p_dk).sum(dim=-1)
                loss_sib_v7_t = (ce_v7 * v7_m_h7).sum() / v7_m_h7.sum().clamp(min=1.0)
                loss = loss + float(sib_v7_weight) * loss_sib_v7_t
            if use_sib_pdiff:
                assert exp_v7 is not None
                loss_sib_pdiff_t = compute_piece_diff_loss(
                    exp_v7,
                    v7_t,
                    v7_m_t,
                    term_t,
                    diff_valid_m,
                    best_j_t,
                    diff_delta,
                    has_pair_t=has_pair_t,
                )
                loss = loss + float(sib_piece_diff_weight) * loss_sib_pdiff_t

    loss_anc_t = torch.zeros((), device=device)
    if use_anchor:
        assert anchor_batch is not None
        anc_mask_np = anchor_batch["mask"].astype(np.float32, copy=False)
        if mask_low_das:
            anc_full_np = _full_das_mask_np(anchor_batch["das"], (n_anc,), "train_step_v2diff.anc_das")
            anc_mask_np = anc_mask_np * anc_full_np[:, None]
            any_active_supervision = any_active_supervision or bool(np.any(anc_mask_np > 0.5))
        loss_anc_t = compute_masked_anchor_ce_loss(
            logits[ret_bs + n_dk : ret_bs + n_dk + n_anc],
            model.head,
            torch.from_numpy(anchor_batch["v7"]).to(device=device, dtype=torch.float32),
            torch.from_numpy(anc_mask_np).to(device=device, dtype=torch.float32),
        )
        loss = loss + float(anchor_weight) * loss_anc_t

    loss_dead_t = torch.zeros((), device=device)
    if use_dead:
        assert dead_batch is not None
        logits_dead = logits[ret_bs + n_dk + n_anc :]
        dead_n = int(logits_dead.shape[0])
        if dead_n == 0:
            loss_dead_t = torch.zeros((), device=device)
        else:
            dead_mask_np = dead_batch["mask"].astype(np.float32, copy=False)
            if mask_low_das:
                dead_full_np = _full_das_mask_np(dead_batch["das"], (dead_n,), "train_step_v2diff.dead_das")
                dead_all_full = bool(np.all(dead_full_np > 0.5))
                dead_mask_np = dead_mask_np * dead_full_np[:, None]
                any_active_supervision = any_active_supervision or bool(np.any(dead_mask_np > 0.5))
            else:
                dead_all_full = True
            if dead_all_full and bool(np.all(dead_batch["v7"] == 0.0)) and bool(np.all(dead_batch["mask"] == 1.0)):
                log_p_dead = F.log_softmax(logits_dead, dim=-1)
                tp_zero = model.head.target_probs(torch.zeros((1,), device=device, dtype=torch.float32)).view(1, 1, -1)
                loss_dead_t = -(tp_zero * log_p_dead).sum(dim=-1).mean()
            else:
                loss_dead_t = compute_masked_anchor_ce_loss(
                    logits_dead,
                    model.head,
                    torch.from_numpy(dead_batch["v7"]).to(device=device, dtype=torch.float32),
                    torch.from_numpy(dead_mask_np).to(device=device, dtype=torch.float32),
                )
        loss = loss + float(dead_weight) * loss_dead_t

    if any_active_supervision:
        loss.backward()
        trainable = [p for p in model.parameters() if p.requires_grad]
        if grad_clip > 0.0 and trainable:
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        optimizer.step()

    loss_val, ret_val, diff_val, anc_val, sv7_val, spd_val, dead_val = [
        float(x)
        for x in torch.stack(
            [loss, loss_ret, loss_diff_t, loss_anc_t, loss_sib_v7_t, loss_sib_pdiff_t, loss_dead_t]
        ).detach().tolist()
    ]
    if not all(math.isfinite(x) for x in (loss_val, ret_val, diff_val, anc_val, sv7_val, spd_val, dead_val)):
        raise RuntimeError(
            f"Non-finite training loss detected: tot={loss_val} ret={ret_val} diff={diff_val} "
            f"anc={anc_val} sib_v7={sv7_val} sib_pdiff={spd_val} dead={dead_val}"
        )
    if extra_losses_out is not None:
        extra_losses_out.clear()
        extra_losses_out["sib_v7"] = sv7_val
        extra_losses_out["sib_pdiff"] = spd_val
        extra_losses_out["dead"] = dead_val
    return loss_val, ret_val, diff_val, anc_val


class PendingEpisodeQueue:
    """Buffers completed self-play episodes so EMA valuation runs in large MPS batches."""

    def __init__(self) -> None:
        self.meta: list[tuple[bool, bool, int, int, bool]] = []
        self.rows: list[np.ndarray] = []
        self.piece: list[np.ndarray] = []
        self.lines: list[np.ndarray] = []
        self.level: list[np.ndarray] = []
        self.reward: list[np.ndarray] = []
        self.terminal: list[np.ndarray] = []
        self.regret: list[np.ndarray] = []
        self.das: list[np.ndarray] = []
        self.total_steps = 0
        self.clip_low_count = 0
        self.clip_high_count = 0
        self.flushed_total = 0

    def clear(self) -> None:
        self.meta.clear()
        self.rows.clear()
        self.piece.clear()
        self.lines.clear()
        self.level.clear()
        self.reward.clear()
        self.terminal.clear()
        self.regret.clear()
        self.das.clear()
        self.total_steps = 0

    def push(
        self,
        rows: np.ndarray,
        piece: np.ndarray,
        lines: np.ndarray,
        level: np.ndarray,
        reward: np.ndarray,
        terminal: np.ndarray,
        regret: np.ndarray,
        hit_line_cap: bool,
        topped_out: bool,
        next_piece_last: int = 255,
        das: np.ndarray | None = None,
        from_start_pool: bool = False,
    ) -> None:
        t_len = int(reward.shape[0])
        if t_len == 0:
            return
        if self.meta:
            had_das = len(self.das) > 0
            if (das is not None) != had_das:
                raise ValueError(
                    f"PendingEpisodeQueue.push inconsistent das presence (had_das={had_das}, got={das is not None})"
                )
        if das is not None and das.shape != (t_len,):
            raise ValueError(f"PendingEpisodeQueue.push das shape {das.shape} != ({t_len},)")
        self.meta.append((hit_line_cap, topped_out, t_len, int(next_piece_last), bool(from_start_pool)))
        self.rows.append(rows)
        self.piece.append(piece)
        self.lines.append(lines)
        self.level.append(level)
        self.reward.append(reward)
        self.terminal.append(terminal)
        self.regret.append(regret)
        if das is not None:
            self.das.append(das)
        self.total_steps += t_len

    @staticmethod
    def _burst_keep_mask(ep_reg: np.ndarray, keep: int, t_len: int) -> np.ndarray | None:
        """Returns boolean mask excluding steps followed by a forced burst move, or None if none cut."""
        if keep <= 0 or t_len <= 1:
            return None
        nxt_cut = ep_reg[1:] >= np.float32(BURST_REGRET_SENTINEL * 0.5)
        if not bool(np.any(nxt_cut)):
            return None
        # Exclude steps immediately followed by a forced off-policy burst move
        # (Retrace cut c=0 makes target == v_ema, which would reinforce hallucinations).
        km = np.ones(keep, dtype=np.bool_)
        n_chk = min(keep, t_len - 1)
        km[:n_chk] &= ~nxt_cut[:n_chk]
        return km

    @staticmethod
    def _episode_band_masks(
        ep_reg: np.ndarray,
        keep: int,
        from_start_pool: bool,
        *,
        burst_tail: int = BURST_RECOVERY_TAIL,
        reach_window: int = REACH_WINDOW_STEPS,
        want_burst: bool = True,
        want_reach: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns event-capped `(is_burst, is_reach)` bool masks of length `keep`.

        Caps both windows so calm post-event play returns to `main` instead of drowning out short
        deaths or flooding specialized rings:
          - `reach`: `[0, min(keep, reach_window))` for start-pool reset episodes.
          - `burst`: `[first_burst, min(keep, last_burst + 1 + burst_tail))` for burst moves
            (computed even for start-pool episodes; `add_batch` precedence keeps `reach > burst`
            inside `[0, reach_window)`).
        """
        m_reach = np.zeros(keep, dtype=np.bool_)
        m_burst = np.zeros(keep, dtype=np.bool_)
        if want_reach and from_start_pool:
            end_r = min(keep, reach_window)
            if end_r > 0:
                m_reach[:end_r] = True
        if want_burst:
            burst_idx = np.flatnonzero(ep_reg >= np.float32(BURST_REGRET_SENTINEL * 0.5))
            if burst_idx.size > 0:
                first_b = int(burst_idx[0])
                last_b = int(burst_idx[-1])
                if first_b < keep:
                    end_b = min(keep, last_b + 1 + burst_tail)
                    m_burst[first_b:end_b] = True
        return m_burst, m_reach

    def flush_to_replay(
        self,
        ema_model: ConvRowTransformer,
        fe: BoardFeatureExtractor,
        replay: ReplayBuffer | BandStratifiedReplayBuffer,
        max_lines: int,
        td_lambda: float,
        regret_scale: float,
        device: torch.device,
        max_batch: int,
        use_bf16: bool,
        *,
        value_mode: str = "prev_piece",
        seam_eval: SeamPayoutEvaluator | None = None,
        score_unit: float = SCORE_UNIT_L18_TETRIS,
        rem_horizon: int | None = None,
        stationary: bool = False,
        rt_mode: bool = False,
    ) -> int:
        if value_mode not in VALID_VALUE_MODES:
            raise ValueError(f"Unsupported value_mode={value_mode!r}")
        if not self.meta:
            return 0
        accepts_das = model_accepts_das_input(ema_model)
        if replay.store_das != accepts_das:
            raise ValueError(
                f"PendingEpisodeQueue.flush_to_replay mismatch: replay.store_das={replay.store_das} "
                f"vs {describe_model_das_mode(ema_model)}"
            )
        has_das = len(self.das) == len(self.meta)
        if has_das != accepts_das:
            raise ValueError(
                f"PendingEpisodeQueue.flush_to_replay mismatch: queue has_das={has_das} vs accepts_das={accepts_das}"
            )
        cat_rows = np.concatenate(self.rows, axis=0)
        cat_piece = np.concatenate(self.piece, axis=0)
        cat_lines = np.concatenate(self.lines, axis=0)
        cat_level = np.concatenate(self.level, axis=0)
        cat_term = np.concatenate(self.terminal, axis=0)
        cat_das = np.concatenate(self.das, axis=0) if accepts_das else None
        valid_ema = cat_term == 0
        v_max_f = float(ema_model.head.v_max)

        seam_payouts = np.zeros(len(self.meta), dtype=np.float32)
        if seam_eval is not None:
            if seam_eval.use_das_globals != accepts_das:
                raise ValueError(
                    f"PendingEpisodeQueue.flush_to_replay seam DAS mismatch: accepts_das={accepts_das} "
                    f"vs seam_eval.use_das_globals={seam_eval.use_das_globals}"
                )
            cap_ep_indices: list[int] = []
            cap_flat_indices: list[int] = []
            off_scan = 0
            for idx_ep, (hit_cap, _topped, t_len, _next_p_last, _from_pool) in enumerate(self.meta):
                if hit_cap and t_len > 0:
                    cap_ep_indices.append(idx_ep)
                    cap_flat_indices.append(off_scan + t_len - 1)
                off_scan += t_len
            if cap_flat_indices:
                fi = np.asarray(cap_flat_indices, dtype=np.int32)
                vals_cap = seam_eval.eval_handoffs(
                    cat_rows[fi],
                    cat_piece[fi],
                    cat_lines[fi],
                    max_lines,
                    score_unit,
                    das_u8=cat_das[fi] if cat_das is not None else None,
                )
                for idx_ep, val_c in zip(cap_ep_indices, vals_cap):
                    seam_payouts[idx_ep] = val_c

        add_rows: list[np.ndarray] = []
        add_piece: list[np.ndarray] = []
        add_lines: list[np.ndarray] = []
        add_level: list[np.ndarray] = []
        add_targ: list[np.ndarray] = []
        add_das: list[np.ndarray] = []
        add_burst: list[np.ndarray] = []
        add_reach: list[np.ndarray] = []
        want_burst = isinstance(replay, BandStratifiedReplayBuffer) and ("burst" in replay.rings)
        want_reach = isinstance(replay, BandStratifiedReplayBuffer) and ("reach" in replay.rings)
        want_src = want_burst or want_reach

        if value_mode == "prev_piece":
            v_ema_all = np.zeros(cat_term.shape[0], dtype=np.float32)
            if np.any(valid_ema):
                v_raw = infer_values(
                    ema_model,
                    fe,
                    cat_rows[valid_ema],
                    cat_piece[valid_ema],
                    cat_lines[valid_ema],
                    cat_level[valid_ema],
                    max_lines,
                    device,
                    max_batch,
                    use_bf16,
                    value_mode="prev_piece",
                    rem_horizon=rem_horizon,
                    stationary=stationary,
                    das_u8=cat_das[valid_ema] if cat_das is not None else None,
                )
                v_ema_all[valid_ema] = np.clip(v_raw, 0.0, v_max_f)

            off = 0
            for idx_ep, (hit_cap, topped, t_len, _next_p_last, from_pool) in enumerate(self.meta):
                targs, keep = compute_td_lambda_targets(
                    self.reward[idx_ep],
                    v_ema_all[off : off + t_len],
                    self.terminal[idx_ep],
                    self.regret[idx_ep],
                    hit_cap,
                    topped,
                    td_lambda,
                    regret_scale=regret_scale,
                    seam_payout_last=float(seam_payouts[idx_ep]),
                )
                if keep > 0:
                    km = self._burst_keep_mask(self.regret[idx_ep], keep, t_len)
                    bm, rm = (
                        self._episode_band_masks(
                            self.regret[idx_ep], keep, from_pool, want_burst=want_burst, want_reach=want_reach
                        )
                        if want_src
                        else (None, None)
                    )
                    if km is None:
                        add_rows.append(cat_rows[off : off + keep])
                        add_piece.append(cat_piece[off : off + keep])
                        add_lines.append(cat_lines[off : off + keep])
                        add_level.append(cat_level[off : off + keep])
                        add_targ.append(targs)
                        if cat_das is not None:
                            add_das.append(cat_das[off : off + keep])
                        if want_burst and bm is not None:
                            add_burst.append(bm)
                        if want_reach and rm is not None:
                            add_reach.append(rm)
                    elif bool(np.any(km)):
                        add_rows.append(cat_rows[off : off + keep][km])
                        add_piece.append(cat_piece[off : off + keep][km])
                        add_lines.append(cat_lines[off : off + keep][km])
                        add_level.append(cat_level[off : off + keep][km])
                        add_targ.append(targs[km])
                        if cat_das is not None:
                            add_das.append(cat_das[off : off + keep][km])
                        if want_burst and bm is not None:
                            add_burst.append(bm[km])
                        if want_reach and rm is not None:
                            add_reach.append(rm[km])
                off += t_len
        else:
            # next_piece mode: evaluate all 7 heads once, clip identically for v_cur_next and
            # v_after_exp so the Rao-Blackwellized control variate has exact zero bias.
            v_all7 = np.zeros((cat_term.shape[0], NUM_PIECES), dtype=np.float32)
            if np.any(valid_ema):
                raw7 = infer_all7_values(
                    ema_model,
                    fe,
                    cat_rows[valid_ema],
                    cat_lines[valid_ema],
                    cat_level[valid_ema],
                    max_lines,
                    device,
                    max_batch,
                    use_bf16,
                    rem_horizon=rem_horizon,
                    stationary=stationary,
                    das_u8=cat_das[valid_ema] if cat_das is not None else None,
                )
                v_all7[valid_ema] = np.clip(raw7, 0.0, v_max_f)

            v_after_exp_all = (NES_TRANSITION_PROB[cat_piece] * v_all7).sum(axis=1).astype(np.float32)

            off = 0
            for idx_ep, (hit_cap, topped, t_len, next_p_last, from_pool) in enumerate(self.meta):
                ep_p = self.piece[idx_ep]
                q_arr = np.empty(t_len, dtype=np.uint8)
                if t_len > 1:
                    q_arr[:-1] = ep_p[1:]
                if hit_cap:
                    q_arr[-1] = 0
                else:
                    if not (0 <= next_p_last < NUM_PIECES):
                        raise RuntimeError(
                            f"Missing valid next_piece_last={next_p_last} for non-cap episode"
                        )
                    q_arr[-1] = np.uint8(next_p_last)

                ep_all7 = v_all7[off : off + t_len]
                v_cur_next_ep = ep_all7[np.arange(t_len), q_arr].copy()
                if rt_mode and topped and t_len > 0:
                    # On partial deadPieceMask top-outs, the realized dead spawn (b'_{t_len-1}, next_p_last)
                    # has exact continuation value 0.0; do not bootstrap V_ema into target[t_len - 2].
                    v_cur_next_ep[t_len - 1] = 0.0
                # In RT-18 mode, afterstate b'_{t+1} is chosen AFTER seeing nextPiece_{t+1}, so
                # using E_q[V(b'_{t+1}, q)] as a control variate would introduce negative bias.
                v_after_ep = v_cur_next_ep if rt_mode else v_after_exp_all[off : off + t_len]
                targs, keep = compute_next_piece_td_lambda_targets(
                    self.reward[idx_ep],
                    v_cur_next_ep,
                    v_after_ep,
                    self.terminal[idx_ep],
                    self.regret[idx_ep],
                    hit_cap,
                    topped,
                    td_lambda,
                    regret_scale=regret_scale,
                    seam_payout_last=float(seam_payouts[idx_ep]),
                )
                if keep > 0:
                    km = self._burst_keep_mask(self.regret[idx_ep], keep, t_len)
                    bm, rm = (
                        self._episode_band_masks(
                            self.regret[idx_ep], keep, from_pool, want_burst=want_burst, want_reach=want_reach
                        )
                        if want_src
                        else (None, None)
                    )
                    if km is None:
                        add_rows.append(cat_rows[off : off + keep])
                        add_piece.append(q_arr[:keep])
                        add_lines.append(cat_lines[off : off + keep])
                        add_level.append(cat_level[off : off + keep])
                        add_targ.append(targs)
                        if cat_das is not None:
                            add_das.append(cat_das[off : off + keep])
                        if want_burst and bm is not None:
                            add_burst.append(bm)
                        if want_reach and rm is not None:
                            add_reach.append(rm)
                    elif bool(np.any(km)):
                        add_rows.append(cat_rows[off : off + keep][km])
                        add_piece.append(q_arr[:keep][km])
                        add_lines.append(cat_lines[off : off + keep][km])
                        add_level.append(cat_level[off : off + keep][km])
                        add_targ.append(targs[km])
                        if cat_das is not None:
                            add_das.append(cat_das[off : off + keep][km])
                        if want_burst and bm is not None:
                            add_burst.append(bm[km])
                        if want_reach and rm is not None:
                            add_reach.append(rm[km])
                off += t_len

        self.clear()

        if not add_targ:
            return 0
        t_add = np.concatenate(add_targ, axis=0)
        self.clip_low_count += int(np.count_nonzero(t_add < float(ema_model.head.v_min)))
        self.clip_high_count += int(np.count_nonzero(t_add > float(ema_model.head.v_max)))
        self.flushed_total += int(t_add.shape[0])
        if want_src:
            assert isinstance(replay, BandStratifiedReplayBuffer)
            replay.add_batch(
                np.concatenate(add_rows, axis=0),
                np.concatenate(add_piece, axis=0),
                np.concatenate(add_lines, axis=0),
                np.concatenate(add_level, axis=0),
                t_add,
                das=np.concatenate(add_das, axis=0) if accepts_das else None,
                is_burst=np.concatenate(add_burst, axis=0) if want_burst else None,
                is_reach=np.concatenate(add_reach, axis=0) if want_reach else None,
            )
        else:
            replay.add_batch(
                np.concatenate(add_rows, axis=0),
                np.concatenate(add_piece, axis=0),
                np.concatenate(add_lines, axis=0),
                np.concatenate(add_level, axis=0),
                t_add,
                das=np.concatenate(add_das, axis=0) if accepts_das else None,
            )
        return int(t_add.shape[0])

