#!/usr/bin/env python3
"""Local HTTP server hooking NN-only RL models into the 20x10 DAS Inspector UI.

Serves `experimental/das_tablebase/inspector.html` and exposes the inspector JSON API
(`/ping`, `/state-info`, `/moves`, `/step-disagreement`, `/reload`) backed directly by
PyTorch `ConvRowTransformer` checkpoints (`conv_row_m`, `rc_m`, `conv_row_s`, etc.),
exact 10 Hz C++ move generation (`libnn_inspector_moves.dylib`), and exact N-ply
expectimax search (`deep_search.py`).

Usage:
  .venv_dig/bin/python3 experimental/tabula_rasa_pilot/inspector_server.py [--port 3030] [--device cpu|mps]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import deep_search as ds  # noqa: E402
import train_pilot as tp  # noqa: E402

INSPECTOR_HTML_PATH = REPO_ROOT / "experimental" / "das_tablebase" / "inspector.html"
MOVES_LIB_SRC = SCRIPT_DIR / "inspector_moves_lib.cpp"
MOVES_LIB_PATH = REPO_ROOT / "build" / "py_dylibs" / "libnn_inspector_moves.dylib"

DEFAULT_MODELS: list[tuple[str, str, str, Path]] = [
    (
        "s1b_c0",
        "S1b c0 (Left Well, 48k)",
        "S1b c0",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_s1b_m_c0_c9/c0/latest.pt",
    ),
    (
        "s1b_c9",
        "S1b c9 (Right Well, 48k)",
        "S1b c9",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_s1b_m_c0_c9/c9/latest.pt",
    ),
    (
        "s1_c0",
        "S1 c0 (Left Well, 28k)",
        "S1 c0",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_s1_m_c0_c9/c0/latest.pt",
    ),
    (
        "s1_c9",
        "S1 c9 (Right Well, 28k)",
        "S1 c9",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_s1_m_c0_c9/c9/latest.pt",
    ),
    (
        "rc_m_c0",
        "rc_m c0 (Dual-Token)",
        "rc_m c0",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_rc_m_c0/c0/latest.pt",
    ),
    (
        "l29_dasqt_rc_m_polish36k",
        "L29 DAS+QT rc_m (36k)",
        "L29 rc_m",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l29_dasqt_rc_m_polish36k/free/latest.pt",
    ),
    (
        "l29_dasqt_rc_m_24k",
        "L29 DAS+QT rc_m (24k)",
        "L29 rc_m24",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l29_dasqt_rc_m_24k/free/latest.pt",
    ),
    (
        "l29_dasqt_rc_s_polish48k",
        "L29 DAS+QT rc_s (48k)",
        "L29 rc_s",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l29_dasqt_rc_s_polish48k/free/latest.pt",
    ),
    (
        "l26_29_seam_aware_c9_center_cold",
        "L26->29 DAS+QT c9+Center Cold (12k)",
        "D+QT c9+CtrC",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l26_29_seam_aware_c9_center_cold/free/latest.pt",
    ),
    (
        "l26_29_seam_aware_c9_center",
        "L26->29 Seam-Aware c9+Center (8k)",
        "L26->29 c9+Ctr",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l26_29_seam_aware_c9_center/free/latest.pt",
    ),
    (
        "l26_29_10hz_seam_center",
        "L26->29 10Hz Seam+Center (16k)",
        "10Hz Seam+Ctr",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l26_29_10hz_seam_center/free/latest.pt",
    ),
    (
        "l26_29_10hz_myopic_ctrl",
        "L26->28 10Hz Myopic Control (16k)",
        "10Hz Myopic",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l26_29_10hz_myopic_ctrl/free/latest.pt",
    ),
    (
        "l29_10hz_s_seam_grounded",
        "L29 10Hz Seam Oracle (grounded)",
        "L29 10Hz",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l29_10hz_s_seam_grounded/free/latest.pt",
    ),
    (
        "l26_29_seam_aware_center",
        "L26->29 Seam-Aware Center (12k)",
        "L26->29 Ctr",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l26_29_seam_aware_center/free/latest.pt",
    ),
    (
        "l26_29_seam_aware",
        "L26->29 Seam-Aware (12k)",
        "L26->29 Seam",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l26_29_seam_aware/free/latest.pt",
    ),
    (
        "l26_29_myopic_ctrl",
        "L26->28 Myopic Control (12k)",
        "L26->28 Myopic",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l26_29_myopic_ctrl/free/latest.pt",
    ),
    (
        "l29_dasqt_rc_s_seam_xgrav",
        "L29 DAS+QT Seam Oracle (xgrav)",
        "L29 xgrav",
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l29_dasqt_rc_s_seam_xgrav/free/latest.pt",
    ),
]

VALID_SEARCH_MODES = ("1ply", "2ply_k5", "2ply_full", "3ply_sel_k2")


def ensure_moves_dylib() -> Path:
    MOVES_LIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    need_build = not MOVES_LIB_PATH.exists()
    if not need_build:
        src_mtime = MOVES_LIB_SRC.stat().st_mtime
        core_mtime = (REPO_ROOT / "experimental/das_tablebase/core_20row.hpp").stat().st_mtime
        das_mtime = (REPO_ROOT / "experimental/das_tablebase/das_rt_move_gen.hpp").stat().st_mtime
        lib_mtime = MOVES_LIB_PATH.stat().st_mtime
        need_build = max(src_mtime, core_mtime, das_mtime) > lib_mtime
    if need_build:
        cmd = [
            "g++",
            "-O2",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            f"-I{REPO_ROOT}",
            str(MOVES_LIB_SRC),
            "-o",
            str(MOVES_LIB_PATH),
        ]
        subprocess.run(cmd, check=True)
    return MOVES_LIB_PATH


def load_moves_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(ensure_moves_dylib()))
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.nn_insp_board_stats.argtypes = [c_u16_p, c_i32_p, c_i32_p]
    lib.nn_insp_board_stats.restype = ctypes.c_int

    lib.nn_insp_list_moves_ex.argtypes = [
        c_u16_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_u8_p,
        c_i8_p,
        c_i8_p,
        c_u8_p,
        c_i8_p,
        c_u16_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
        c_f32_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
    ]
    lib.nn_insp_list_moves_ex.restype = ctypes.c_int

    lib.nn_insp_list_moves.argtypes = [
        c_u16_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_u8_p,
        c_i8_p,
        c_i8_p,
        c_u8_p,
        c_i8_p,
        c_u16_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
        c_f32_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
    ]
    lib.nn_insp_list_moves.restype = ctypes.c_int
    lib.nn_insp_list_moves_ex2.argtypes = [
        c_u16_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_u8_p,
        c_i8_p,
        c_i8_p,
        c_u8_p,
        c_i8_p,
        c_u16_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
        c_f32_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
    ]
    lib.nn_insp_list_moves_ex2.restype = ctypes.c_int

    lib.nn_insp_list_moves_das.argtypes = [
        c_u16_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_u8_p,
        c_i8_p,
        c_i8_p,
        c_u8_p,
        c_i8_p,
        c_u16_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
        c_f32_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
    ]
    lib.nn_insp_list_moves_das.restype = ctypes.c_int
    return lib


def parse_board_200(text: str) -> np.ndarray:
    rows = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
    if text == "empty":
        return rows
    if len(text) != 200:
        raise ValueError(f"Expected 200-char board string, got len={len(text)}")
    for r in range(tp.BOARD_ROWS):
        mask = 0
        base = r * tp.BOARD_WIDTH
        for c in range(tp.BOARD_WIDTH):
            ch = text[base + c]
            if ch == "1":
                mask |= 1 << (9 - c)
            elif ch != "0":
                raise ValueError(f"Invalid board char {ch!r} at index {base + c}")
        rows[r] = mask
    return rows


def format_board_200(rows: np.ndarray) -> str:
    chars: list[str] = []
    for r in range(tp.BOARD_ROWS):
        mask = int(rows[r]) & 0x3FF
        for c in range(tp.BOARD_WIDTH):
            chars.append("1" if ((mask >> (9 - c)) & 1) else "0")
    return "".join(chars)


@dataclass
class LoadedModel:
    model_id: str
    label: str
    short_label: str
    path: Path
    model: tp.ConvRowTransformer
    model_size: str
    params: int
    target_well: int
    max_lines: int
    start_level: int
    fixed_level: bool
    base_lines: int
    rem_horizon: int
    seam_eval: tp.SeamPayoutEvaluator | None
    input_speed: str
    use_das_globals: bool
    stationary: bool
    value_mode: str
    score_unit: float
    opt_steps: int
    seam_loaded_model: "LoadedModel | None" = None

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "id": self.model_id,
            "label": self.label,
            "shortLabel": self.short_label,
            "path": str(self.path),
            "modelSize": self.model_size,
            "params": self.params,
            "targetWell": self.target_well,
            "maxLines": self.max_lines,
            "remHorizon": self.rem_horizon,
            "startLevel": self.start_level,
            "fixedLevel": self.fixed_level,
            "baseLines": self.base_lines,
            "seamCkpt": str(self.seam_eval.ckpt_path) if self.seam_eval is not None else "",
            "inputSpeed": self.input_speed,
            "useDasGlobals": self.use_das_globals,
            "isDasQt": self.input_speed == "das_qt",
            "stationary": self.stationary,
            "valueMode": self.value_mode,
            "scoreUnit": self.score_unit,
            "optSteps": self.opt_steps,
        }


def load_checkpoint_model(
    model_id: str,
    label: str,
    short_label: str,
    ckpt_path: Path,
    device: torch.device,
    fe: tp.BoardFeatureExtractor | None = None,
    max_batch: int = 2048,
) -> LoadedModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_size = str(ckpt["model_size"])
    max_lines = int(ckpt["max_lines"])
    num_bins = int(ckpt["num_bins"])
    start_level = int(ckpt.get("start_level", 19))
    fixed_level = bool(ckpt.get("fixed_level", True))
    raw_bl = ckpt.get("base_lines", 0)
    if raw_bl is None:
        raise ValueError(f"Checkpoint {ckpt_path} has invalid base_lines=None")
    base_lines = int(raw_bl)
    input_speed = str(ckpt.get("input_speed", "10hz"))
    if input_speed not in tp.INPUT_SPEED_TO_CODE:
        raise ValueError(
            f"Checkpoint {ckpt_path} has unsupported input_speed={input_speed!r} "
            f"(expected one of {tp.VALID_INPUT_SPEEDS})"
        )
    use_das_globals = input_speed == "das_qt"
    raw_use_das = ckpt.get("use_das_globals", use_das_globals)
    if raw_use_das is None or bool(raw_use_das) != use_das_globals:
        raise ValueError(
            f"Checkpoint {ckpt_path} has inconsistent input_speed={input_speed!r} vs "
            f"use_das_globals={raw_use_das!r}"
        )
    expected_gd = tp.DAS_GLOBAL_DIM if use_das_globals else tp.BASE_GLOBAL_DIM
    raw_gd = ckpt.get("global_dim", expected_gd)
    if raw_gd is None or int(raw_gd) != expected_gd:
        raise ValueError(
            f"Checkpoint {ckpt_path} has global_dim={raw_gd!r}, expected {expected_gd} "
            f"for input_speed={input_speed!r}"
        )
    stationary = bool(ckpt.get("stationary", False))
    rem_horizon = 0 if stationary else tp.resolve_rem_horizon(max_lines, ckpt.get("rem_horizon"))
    value_mode = str(ckpt.get("value_mode", "prev_piece"))
    target_well = int(ckpt.get("target_well", -1))
    score_unit = float(ckpt.get("score_unit", tp.score_unit_for_level(start_level)))
    opt_steps = int(ckpt.get("opt_steps", 0))
    hl_v_min = float(ckpt["v_min"]) if (stationary and "v_min" in ckpt) else None
    hl_v_max = float(ckpt["v_max"]) if (stationary and "v_max" in ckpt) else None

    seam_eval: tp.SeamPayoutEvaluator | None = None
    seam_max_teq = 0.0
    seam_ckpt_str = str(ckpt.get("seam_ckpt") or "").strip()
    if seam_ckpt_str:
        seam_fe = fe if fe is not None else tp.BoardFeatureExtractor().to(device)
        seam_eval = tp.SeamPayoutEvaluator(
            Path(seam_ckpt_str), seam_fe, device, max_batch=max_batch, use_bf16=False
        )
        seam_eval.validate_caller_regime(
            start_level,
            fixed_level,
            base_lines,
            max_lines,
            caller_input_speed=input_speed,
            caller_use_das=use_das_globals,
            caller_name=str(ckpt_path),
        )
        seam_max_teq = seam_eval.seam_max_teq_in_units(score_unit)

    model = tp.build_tabula_rasa_model(
        model_size,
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
        use_das_globals=use_das_globals,
    )
    sd = ckpt.get("ema_state_dict") or ckpt.get("state_dict")
    if sd is None:
        raise ValueError(f"Checkpoint {ckpt_path} has neither ema_state_dict nor state_dict")
    tp.validate_hlgauss_edges_match(sd, float(model.head.v_min), float(model.head.v_max), str(ckpt_path))
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    seam_loaded_model: LoadedModel | None = None
    if seam_eval is not None and seam_eval.stationary:
        seam_loaded_model = LoadedModel(
            model_id=f"{model_id}__seam",
            label=f"{label} -> L{seam_eval.start_level} Seam",
            short_label=f"{short_label}->L{seam_eval.start_level}",
            path=seam_eval.ckpt_path,
            model=seam_eval.model,
            model_size=seam_eval.model_size,
            params=int(tp.count_params(seam_eval.model)),
            target_well=-1,
            max_lines=0,
            start_level=seam_eval.start_level,
            fixed_level=True,
            base_lines=0,
            rem_horizon=0,
            seam_eval=None,
            input_speed=seam_eval.input_speed,
            use_das_globals=seam_eval.use_das_globals,
            stationary=True,
            value_mode=seam_eval.value_mode,
            score_unit=seam_eval.score_unit,
            opt_steps=0,
        )

    return LoadedModel(
        model_id=model_id,
        label=label,
        short_label=short_label,
        path=ckpt_path,
        model=model,
        model_size=model_size,
        params=int(tp.count_params(model)),
        target_well=target_well,
        max_lines=max_lines,
        start_level=start_level,
        fixed_level=fixed_level,
        base_lines=base_lines,
        rem_horizon=rem_horizon,
        seam_eval=seam_eval,
        input_speed=input_speed,
        use_das_globals=use_das_globals,
        stationary=stationary,
        value_mode=value_mode,
        score_unit=score_unit,
        opt_steps=opt_steps,
        seam_loaded_model=seam_loaded_model,
    )


class NnInspectorEngine:
    def __init__(
        self,
        model_specs: list[tuple[str, str, str, Path]],
        device: torch.device,
        max_batch: int = 2048,
    ) -> None:
        self.model_specs = list(model_specs)
        self.device = device
        self.max_batch = max_batch
        self.lock = threading.Lock()
        self.moves_lib = load_moves_lib()
        self.env_lib = ds.bind_deep_search_lib(tp.load_env_lib())
        self.fe = tp.BoardFeatureExtractor().to(device)
        self.models: dict[str, LoadedModel] = {}
        self.model_order: list[str] = []
        self.reload()

    def reload(self) -> list[str]:
        loaded: dict[str, LoadedModel] = {}
        order: list[str] = []
        for mid, label, short_label, path in self.model_specs:
            if not path.exists():
                continue
            lm = load_checkpoint_model(
                mid, label, short_label, path, self.device, fe=self.fe, max_batch=self.max_batch
            )
            loaded[mid] = lm
            order.append(mid)
        if not loaded:
            raise RuntimeError("No valid NN-only checkpoints were found to load.")
        with self.lock:
            self.models = loaded
            self.model_order = order
        return order

    def get_model(self, model_id: str | None) -> LoadedModel:
        if model_id and model_id in self.models:
            return self.models[model_id]
        return self.models[self.model_order[0]]

    def get_compare_model(self, compare_id: str | None) -> LoadedModel | None:
        if not compare_id or compare_id in ("none", "off", "null"):
            return None
        return self.models.get(compare_id)

    def board_stats(self, rows: np.ndarray) -> tuple[int, int]:
        max_h = ctypes.c_int32(0)
        holes = ctypes.c_int32(0)
        rc = self.moves_lib.nn_insp_board_stats(
            rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.byref(max_h),
            ctypes.byref(holes),
        )
        if rc != 0:
            raise RuntimeError(f"nn_insp_board_stats failed (rc={rc})")
        return int(max_h.value), int(holes.value)

    def list_moves(
        self,
        rows: np.ndarray,
        piece: int,
        lines: int,
        level: int,
        max_lines: int,
        fixed_level: bool,
        base_lines: int = 0,
        *,
        input_speed: str = "10hz",
        stationary: bool = False,
        das: int = tp.DAS_MAX_CHARGE,
    ) -> dict[str, Any]:
        cap = tp.MAX_PLACEMENTS
        out_rot = np.empty(cap, dtype=np.uint8)
        out_x = np.empty(cap, dtype=np.int8)
        out_y = np.empty(cap, dtype=np.int8)
        out_tuck = np.empty(cap, dtype=np.uint8)
        out_cells = np.empty((cap, 4, 2), dtype=np.int8)
        out_after_rows = np.empty((cap, tp.BOARD_ROWS), dtype=np.uint16)
        out_lc = np.empty(cap, dtype=np.uint8)
        out_next_lines = np.empty(cap, dtype=np.int32)
        out_next_level = np.empty(cap, dtype=np.int32)
        out_reward = np.empty(cap, dtype=np.float32)
        out_after_max_h = np.empty(cap, dtype=np.uint8)
        out_after_holes = np.empty(cap, dtype=np.uint8)
        out_terminal = np.empty(cap, dtype=np.uint8)
        out_hit_cap = np.empty(cap, dtype=np.uint8)

        if input_speed == "das_qt":
            out_das_after = np.empty(cap, dtype=np.uint8)
            out_move_flags = np.empty(cap, dtype=np.uint8)
            n = int(
                self.moves_lib.nn_insp_list_moves_das(
                    rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    int(piece),
                    int(lines),
                    int(level),
                    int(max_lines),
                    1 if fixed_level else 0,
                    int(base_lines),
                    int(das),
                    0 if stationary else 1,
                    cap,
                    out_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_x.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    out_tuck.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    out_after_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    out_lc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_next_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_next_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    out_after_max_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_after_holes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_terminal.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_hit_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_das_after.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_move_flags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                )
            )
            if n < 0:
                raise RuntimeError(f"nn_insp_list_moves_das failed (rc={n}, das={das})")
        else:
            out_das_after = None
            out_move_flags = None
            n = int(
                self.moves_lib.nn_insp_list_moves_ex2(
                    rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    int(piece),
                    int(lines),
                    int(level),
                    int(max_lines),
                    1 if fixed_level else 0,
                    int(base_lines),
                    tp.INPUT_SPEED_TO_CODE[input_speed],
                    0 if stationary else 1,
                    cap,
                    out_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_x.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    out_tuck.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    out_after_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    out_lc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_next_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_next_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    out_after_max_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_after_holes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_terminal.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_hit_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                )
            )
            if n < 0:
                raise RuntimeError(f"nn_insp_list_moves_ex2 failed (rc={n})")
        return {
            "count": n,
            "rot": out_rot[:n],
            "x": out_x[:n],
            "y": out_y[:n],
            "tuck": out_tuck[:n],
            "cells": out_cells[:n],
            "after_rows": out_after_rows[:n],
            "lc": out_lc[:n],
            "next_lines": out_next_lines[:n],
            "next_level": out_next_level[:n],
            "reward": out_reward[:n],
            "after_max_h": out_after_max_h[:n],
            "after_holes": out_after_holes[:n],
            "terminal": out_terminal[:n],
            "hit_cap": out_hit_cap[:n],
            "piece": np.full(n, piece, dtype=np.uint8),
            "das_after": out_das_after[:n] if out_das_after is not None else None,
            "move_flags": out_move_flags[:n] if out_move_flags is not None else None,
        }

    def eval_board_all7(
        self,
        lm: LoadedModel,
        rows: np.ndarray,
        lines: int,
        level: int,
        *,
        das: int = tp.DAS_MAX_CHARGE,
    ) -> np.ndarray:
        rows_b = np.ascontiguousarray(rows[None, :], dtype=np.uint16)
        if (not lm.stationary) and lines >= lm.max_lines:
            return np.zeros(tp.NUM_PIECES, dtype=np.float32)
        lines_b = np.array([lines if lm.stationary else min(lines, lm.max_lines)], dtype=np.int32)
        level_b = np.array([level], dtype=np.int32)
        das_b = np.array([das], dtype=np.uint8) if lm.use_das_globals else None
        all7 = tp.infer_all7_values(
            lm.model,
            self.fe,
            rows_b,
            lines_b,
            level_b,
            lm.max_lines,
            self.device,
            self.max_batch,
            use_bf16=False,
            rem_horizon=lm.rem_horizon,
            stationary=lm.stationary,
            das_u8=das_b,
        )[0]
        return np.clip(all7, np.float32(0.0), np.float32(lm.model.head.v_max))

    def eval_moves_for_model(
        self,
        lm: LoadedModel,
        mv: dict[str, Any],
        search_mode: str,
    ) -> tuple[np.ndarray, np.ndarray, bool, bool]:
        """Returns (q_search, q_1ply, used_ply2, used_ply3)."""
        n = int(mv["count"])
        if n == 0:
            empty = np.empty(0, dtype=np.float32)
            return empty, empty, False, False

        mv_das = mv["das_after"] if lm.use_das_globals else None
        q1 = ds.eval_candidates_q_dedup(
            self.env_lib,
            lm.model,
            self.fe,
            mv["after_rows"],
            mv["piece"],
            mv["next_lines"],
            mv["next_level"],
            mv["reward"],
            mv["terminal"],
            mv["hit_cap"],
            max_lines=lm.max_lines,
            score_unit=lm.score_unit,
            device=self.device,
            max_batch=self.max_batch,
            use_bf16=False,
            value_mode=lm.value_mode,
            dedup=True,
            ply_idx=0,
            seam_eval=lm.seam_eval,
            rem_horizon=lm.rem_horizon,
            stationary=lm.stationary,
            das=mv_das,
        )
        if search_mode == "1ply" or n == 1:
            return q1, q1, False, False

        r1_teq = mv["reward"] * np.float32(1.0 / lm.score_unit)
        term = mv["terminal"]

        if search_mode == "2ply_full":
            cands = np.arange(n, dtype=np.int32)
        else:
            k1 = 5
            if n <= k1:
                cands = np.arange(n, dtype=np.int32)
            else:
                rel = np.argpartition(q1, -k1)[-k1:]
                cands = np.sort(rel).astype(np.int32)

        q2 = np.full(n, np.nan, dtype=np.float32)
        for idx in cands:
            if term[idx] == 1:
                q2[idx] = q1[idx]
        nt_cands = cands[term[cands] == 0]
        if nt_cands.size > 0:
            q2_nt = ds.eval_subtree_expectimax(
                self.env_lib,
                lm.model,
                self.fe,
                mv["after_rows"][nt_cands],
                mv["piece"][nt_cands],
                mv["next_lines"][nt_cands],
                mv["next_level"][nt_cands],
                r1_teq[nt_cands],
                beam_widths=(0,),
                ply_idx=1,
                max_lines=lm.max_lines,
                start_level=lm.start_level,
                fixed_level=lm.fixed_level,
                score_unit=lm.score_unit,
                device=self.device,
                max_batch=self.max_batch,
                use_bf16=False,
                value_mode=lm.value_mode,
                dedup=True,
                max_parents_chunk=512,
                base_lines=lm.base_lines,
                seam_eval=lm.seam_eval,
                rem_horizon=lm.rem_horizon,
                input_speed=lm.input_speed,
                stationary=lm.stationary,
                par_das=mv_das[nt_cands] if mv_das is not None else None,
            )
            q2[nt_cands] = q2_nt

        if search_mode in ("2ply_k5", "2ply_full"):
            return q2, q1, True, False

        # 3ply_sel_k2: take top 2 contenders from 2-ply and expand 3-ply with k2=2.
        finite_cands = cands[np.isfinite(q2[cands])]
        if finite_cands.size <= 1:
            return q2, q1, True, False
        order2 = finite_cands[np.argsort(-q2[finite_cands])]
        top2 = order2[:2]
        nt_top2 = top2[term[top2] == 0]
        q3 = q2.copy()
        if nt_top2.size > 0:
            q3_nt = ds.eval_subtree_expectimax(
                self.env_lib,
                lm.model,
                self.fe,
                mv["after_rows"][nt_top2],
                mv["piece"][nt_top2],
                mv["next_lines"][nt_top2],
                mv["next_level"][nt_top2],
                r1_teq[nt_top2],
                beam_widths=(2, 0),
                ply_idx=1,
                max_lines=lm.max_lines,
                start_level=lm.start_level,
                fixed_level=lm.fixed_level,
                score_unit=lm.score_unit,
                device=self.device,
                max_batch=self.max_batch,
                use_bf16=False,
                value_mode=lm.value_mode,
                dedup=True,
                max_parents_chunk=256,
                base_lines=lm.base_lines,
                seam_eval=lm.seam_eval,
                rem_horizon=lm.rem_horizon,
                input_speed=lm.input_speed,
                stationary=lm.stationary,
                par_das=mv_das[nt_top2] if mv_das is not None else None,
            )
            q3[nt_top2] = q3_nt
        return q3, q1, True, True

    @staticmethod
    def _best_idx(q_search: np.ndarray, q1: np.ndarray) -> int:
        if q_search.size == 0:
            return -1
        finite = np.flatnonzero(np.isfinite(q_search))
        if finite.size > 0:
            return int(finite[int(np.argmax(q_search[finite]))])
        return int(np.argmax(q1))

    def handle_ping(self) -> dict[str, Any]:
        with self.lock:
            models_meta = [self.models[mid].to_meta_dict() for mid in self.model_order]
            default_id = "s1b_c0" if "s1b_c0" in self.models else self.model_order[0]
            compare_id = "s1b_c9" if "s1b_c9" in self.models else (
                self.model_order[1] if len(self.model_order) > 1 else ""
            )
            m0 = self.models[default_id]
        return {
            "nnOnly": True,
            "defaultPlayMode": "nnb",
            "nbLoaded": False,
            "nnbLoaded": True,
            "dualRegime": False,
            "isRt": False,
            "defaultRt": 0,
            "level": m0.start_level,
            "maxLines": m0.max_lines,
            "dasBuckets": 1,
            "rngMode": "nes",
            "device": str(self.device),
            "models": models_meta,
            "defaultModel": default_id,
            "defaultCompareModel": compare_id,
            "nnb": {
                "tbLoaded": False,
                "nnLoaded": True,
                "level": m0.start_level,
                "maxLines": m0.max_lines,
                "gamma": 1.0,
                "discountMode": "undiscounted",
                "rngMode": "nes",
                "defaultMargin": 0.0,
                "allOutPly2TopK": 0,
                "allOutPly3BeamK1": 0,
                "allOutPly3BeamK2": 0,
            },
        }

    @staticmethod
    def _resolve_active_model(lm: LoadedModel, lines: int, level: int) -> tuple[LoadedModel, int, int]:
        """Seamlessly hands off to stationary seam_eval once lines >= max_lines."""
        if (not lm.stationary) and lm.seam_loaded_model is not None and lines >= lm.max_lines:
            slm = lm.seam_loaded_model
            return slm, 0, slm.start_level
        return lm, lines, level

    def handle_state_info(self, params: dict[str, str]) -> dict[str, Any]:
        rows = parse_board_200(params.get("board", "empty"))
        lines = max(0, int(params.get("lines", "0")))
        level = max(0, min(29, int(params.get("level", "19"))))
        piece = max(0, min(6, int(params.get("piece", "0"))))
        das = max(0, min(tp.DAS_MAX_CHARGE, int(params.get("das", str(tp.DAS_MAX_CHARGE)))))
        model_id = params.get("model")
        compare_id = params.get("compareModel")

        with self.lock:
            lm_a_raw = self.get_model(model_id)
            lm_b_raw = self.get_compare_model(compare_id)
            lm_a, eff_lines_a, eff_level_a = self._resolve_active_model(lm_a_raw, lines, level)
            lm_b = None
            eff_lines_b, eff_level_b = lines, level
            if lm_b_raw is not None:
                lm_b, eff_lines_b, eff_level_b = self._resolve_active_model(lm_b_raw, lines, level)
            max_h, holes = self.board_stats(rows)
            v_a = self.eval_board_all7(lm_a, rows, eff_lines_a, eff_level_a, das=das)
            exp_a = float(np.dot(tp.NES_TRANSITION_PROB[piece], v_a))
            v_b_list: list[float] | None = None
            exp_b: float | None = None
            exp_diff: float | None = None
            if lm_b is not None:
                v_b = self.eval_board_all7(lm_b, rows, eff_lines_b, eff_level_b, das=das)
                v_b_list = [float(x) for x in v_b]
                exp_b = float(np.dot(tp.NES_TRANSITION_PROB[piece], v_b))
                exp_diff = exp_a - exp_b

        return {
            "playMode": "nnb",
            "nnOnly": True,
            "isFh": False,
            "isRt": False,
            "isDasQt": lm_a.use_das_globals,
            "das": das,
            "activeRegime": (
                f"L{eff_level_a} {lm_a.input_speed} Uncapped NNB ({lm_a.short_label})"
                if lm_a.stationary
                else f"L{eff_level_a} {lm_a.max_lines}L NNB ({lm_a.short_label})"
            ),
            "modelId": lm_a.model_id,
            "modelShortLabel": lm_a.short_label,
            "compareModelId": lm_b.model_id if lm_b else None,
            "compareModelShortLabel": lm_b.short_label if lm_b else None,
            "scoreUnit": lm_a.score_unit,
            "maxHeight": max_h,
            "holes": holes,
            "fitsKey": True,
            "inTablebase": False,
            "nnValues": [float(x) for x in v_a],
            "compareValues": v_b_list,
            "tbValues": v_b_list,
            "expectedNn": exp_a,
            "expectedCompare": exp_b,
            "expectedTb": exp_b,
            "expectedErr": exp_diff,
        }

    def handle_moves(self, params: dict[str, str]) -> dict[str, Any]:
        t0 = time.perf_counter()
        rows = parse_board_200(params.get("board", "empty"))
        piece = int(params.get("piece", "0"))
        if not (0 <= piece < tp.NUM_PIECES):
            raise ValueError(f"piece must be 0..6, got {piece}")
        lines = max(0, int(params.get("lines", "0")))
        level = max(0, min(29, int(params.get("level", "19"))))
        das = max(0, min(tp.DAS_MAX_CHARGE, int(params.get("das", str(tp.DAS_MAX_CHARGE)))))
        fast = params.get("fast", "0") == "1"
        search_mode = params.get("searchMode", "1ply")
        if search_mode not in VALID_SEARCH_MODES:
            raise ValueError(f"Invalid searchMode={search_mode!r}")
        model_id = params.get("model")
        compare_id = params.get("compareModel")

        with self.lock:
            lm_a_raw = self.get_model(model_id)
            lm_b_raw = None if fast else self.get_compare_model(compare_id)
            lm_a, eff_lines_a, eff_level_a = self._resolve_active_model(lm_a_raw, lines, level)
            lm_b = None
            eff_lines_b, eff_level_b = lines, level
            if lm_b_raw is not None:
                lm_b, eff_lines_b, eff_level_b = self._resolve_active_model(lm_b_raw, lines, level)
            max_h, holes = self.board_stats(rows)
            mv = self.list_moves(
                rows,
                piece,
                eff_lines_a,
                eff_level_a,
                lm_a.max_lines,
                lm_a.fixed_level,
                lm_a.base_lines,
                input_speed=lm_a.input_speed,
                stationary=lm_a.stationary,
                das=das,
            )
            q_a, q1_a, used_p2, used_p3 = self.eval_moves_for_model(lm_a, mv, search_mode)
            best_a = self._best_idx(q_a, q1_a)
            best_a1 = self._best_idx(q1_a, q1_a)

            q_b: np.ndarray | None = None
            q1_b: np.ndarray | None = None
            best_b = -1
            if lm_b is not None and mv["count"] > 0:
                if (
                    lm_b.max_lines,
                    lm_b.fixed_level,
                    lm_b.base_lines,
                    lm_b.input_speed,
                    lm_b.stationary,
                    eff_lines_b,
                    eff_level_b,
                ) != (
                    lm_a.max_lines,
                    lm_a.fixed_level,
                    lm_a.base_lines,
                    lm_a.input_speed,
                    lm_a.stationary,
                    eff_lines_a,
                    eff_level_a,
                ):
                    if lm_b.stationary or eff_lines_b < lm_b.max_lines:
                        mv_b = self.list_moves(
                            rows,
                            piece,
                            eff_lines_b,
                            eff_level_b,
                            lm_b.max_lines,
                            lm_b.fixed_level,
                            lm_b.base_lines,
                            input_speed=lm_b.input_speed,
                            stationary=lm_b.stationary,
                            das=das,
                        )
                        q_b_raw, q1_b_raw, _, _ = self.eval_moves_for_model(lm_b, mv_b, search_mode)
                        best_b_raw = self._best_idx(q_b_raw, q1_b_raw)
                        # Align Model B's scores onto Model A's placement list by (rot, x, y).
                        b_key_to_j = {
                            (int(mv_b["rot"][j]), int(mv_b["x"][j]), int(mv_b["y"][j])): j
                            for j in range(int(mv_b["count"]))
                        }
                        q_b = np.full(int(mv["count"]), np.nan, dtype=np.float32)
                        q1_b = np.full(int(mv["count"]), np.nan, dtype=np.float32)
                        for i in range(int(mv["count"])):
                            j = b_key_to_j.get((int(mv["rot"][i]), int(mv["x"][i]), int(mv["y"][i])))
                            if j is not None:
                                q_b[i] = q_b_raw[j]
                                q1_b[i] = q1_b_raw[j]
                                if j == best_b_raw:
                                    best_b = i
                else:
                    q_b, q1_b, _, _ = self.eval_moves_for_model(lm_b, mv, search_mode)
                    best_b = self._best_idx(q_b, q1_b)

        moves_out: list[dict[str, Any]] = []
        n = int(mv["count"])
        has_das = mv["das_after"] is not None
        for i in range(n):
            cells = [
                [int(mv["cells"][i, k, 0]), int(mv["cells"][i, k, 1])]
                for k in range(4)
                if int(mv["cells"][i, k, 0]) >= 0
            ]
            qa_val = float(q_a[i]) if math.isfinite(float(q_a[i])) else None
            q1a_val = float(q1_a[i]) if math.isfinite(float(q1_a[i])) else None
            qb_val = None
            q1b_val = None
            if q_b is not None:
                qb_val = float(q_b[i]) if math.isfinite(float(q_b[i])) else None
            if q1_b is not None:
                q1b_val = float(q1_b[i]) if math.isfinite(float(q1_b[i])) else None

            m_flags = int(mv["move_flags"][i]) if has_das else 0
            # Use finite sort key for hybridQ when pruned in 2-ply/3-ply
            mv_entry: dict[str, Any] = {
                "index": i,
                "rot": int(mv["rot"][i]),
                "x": int(mv["x"][i]),
                "y": int(mv["y"][i]),
                "tuckInput": chr(int(mv["tuck"][i])),
                "linesCleared": int(mv["lc"][i]),
                "cells": cells,
                "afterBoard": format_board_200(mv["after_rows"][i]),
                "afterFitsKey": True,
                "afterInTb": False,
                "afterMaxHeight": int(mv["after_max_h"][i]),
                "afterHoles": int(mv["after_holes"][i]),
                "hybridQ": qa_val if qa_val is not None else q1a_val,
                "searchQ": qa_val,
                "nnQ1": q1a_val,
                "compareQ": qb_val,
                "compareQ1": q1b_val,
                "tbQ": None,
                "evalQ": None,
                "isHybridBest": (i == best_a),
                "isNnBest": (i == best_a1),
                "isCompareBest": (i == best_b),
                "isEvalBest": False,
            }
            if has_das:
                mv_entry["afterDas"] = int(mv["das_after"][i])
                mv_entry["moveFlags"] = m_flags
                mv_entry["isQuicktap"] = bool(m_flags & tp.MOVE_FLAG_QUICKTAP)
                mv_entry["isWallCharge"] = bool(m_flags & tp.MOVE_FLAG_WALL_CHARGE)
                mv_entry["isSlowTap"] = bool(m_flags & tp.MOVE_FLAG_SLOW_TAP)
                mv_entry["isPoleVault"] = bool(m_flags & tp.MOVE_FLAG_POLE_VAULT)
            moves_out.append(mv_entry)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "playMode": "nnb",
            "nnOnly": True,
            "isFh": False,
            "isRt": False,
            "isDasQt": lm_a.use_das_globals,
            "das": das,
            "activeRegime": (
                f"L{level} {lm_a.input_speed} Uncapped NNB ({lm_a.short_label})"
                if lm_a.stationary
                else f"L{level} {lm_a.max_lines}L NNB ({lm_a.short_label})"
            ),
            "searchMode": search_mode,
            "modelId": lm_a.model_id,
            "modelShortLabel": lm_a.short_label,
            "compareModelId": lm_b.model_id if lm_b else None,
            "compareModelShortLabel": lm_b.short_label if lm_b else None,
            "scoreUnit": lm_a.score_unit,
            "maxLines": lm_a.max_lines,
            "outMargin": 0.0,
            "allOut": False,
            "usedPly2": used_p2,
            "usedPly3": used_p3,
            "allOutPly3BeamK1": 2 if used_p3 else 0,
            "allOutPly3BeamK2": 2 if used_p3 else 0,
            "hybChosenInTb": False,
            "boardMaxHeight": max_h,
            "boardHoles": holes,
            "boardFitsKey": True,
            "boardInTb": False,
            "elapsedMs": round(elapsed_ms, 2),
            "moves": moves_out,
        }

    def handle_step_disagreement(self, params: dict[str, str]) -> dict[str, Any]:
        rows = parse_board_200(params.get("board", "empty"))
        piece = max(0, min(6, int(params.get("piece", "0"))))
        lines = max(0, int(params.get("lines", "0")))
        level = max(0, min(29, int(params.get("level", "19"))))
        das = max(0, min(tp.DAS_MAX_CHARGE, int(params.get("das", str(tp.DAS_MAX_CHARGE)))))
        seed = int(params.get("seed", "91000000"))
        mode = params.get("mode", "a-vs-b")
        search_mode = params.get("searchMode", "1ply")
        if search_mode not in VALID_SEARCH_MODES:
            search_mode = "1ply"
        model_id = params.get("model")
        compare_id = params.get("compareModel")

        rng = np.random.default_rng(seed & 0xFFFFFFFFFFFFFFFF)
        max_steps = 80

        with self.lock:
            lm_a = self.get_model(model_id)
            lm_b = self.get_compare_model(compare_id)
            if mode == "a-vs-b" and lm_b is None:
                raise ValueError("Select a Compare Model (B) to search for A vs B disagreements.")

            cur_rows = rows.copy()
            cur_piece = piece
            cur_lines = lines
            cur_level = level
            cur_das = das
            found = False
            steps_taken = 0

            for step in range(max_steps):
                mv = self.list_moves(
                    cur_rows,
                    cur_piece,
                    cur_lines,
                    cur_level,
                    lm_a.max_lines,
                    lm_a.fixed_level,
                    lm_a.base_lines,
                    input_speed=lm_a.input_speed,
                    stationary=lm_a.stationary,
                    das=cur_das,
                )
                if mv["count"] == 0:
                    break
                q_a, q1_a, _, _ = self.eval_moves_for_model(lm_a, mv, search_mode)
                best_a = self._best_idx(q_a, q1_a)

                if step > 0:
                    if mode == "1ply-vs-2ply":
                        q_2, _, _, _ = self.eval_moves_for_model(lm_a, mv, "2ply_k5")
                        best_1 = self._best_idx(q1_a, q1_a)
                        best_2 = self._best_idx(q_2, q1_a)
                        if best_1 != best_2:
                            found = True
                            break
                    else:
                        assert lm_b is not None
                        if (
                            lm_b.max_lines,
                            lm_b.fixed_level,
                            lm_b.base_lines,
                            lm_b.input_speed,
                            lm_b.stationary,
                        ) != (
                            lm_a.max_lines,
                            lm_a.fixed_level,
                            lm_a.base_lines,
                            lm_a.input_speed,
                            lm_a.stationary,
                        ):
                            if (not lm_b.stationary) and cur_lines >= lm_b.max_lines:
                                break
                            mv_b = self.list_moves(
                                cur_rows,
                                cur_piece,
                                cur_lines,
                                cur_level,
                                lm_b.max_lines,
                                lm_b.fixed_level,
                                lm_b.base_lines,
                                input_speed=lm_b.input_speed,
                                stationary=lm_b.stationary,
                                das=cur_das,
                            )
                            if mv_b["count"] == 0:
                                found = True
                                break
                            q_b, q1_b, _, _ = self.eval_moves_for_model(lm_b, mv_b, search_mode)
                            best_b = self._best_idx(q_b, q1_b)
                            key_a = (int(mv["rot"][best_a]), int(mv["x"][best_a]), int(mv["y"][best_a]))
                            key_b = (int(mv_b["rot"][best_b]), int(mv_b["x"][best_b]), int(mv_b["y"][best_b]))
                            if key_a != key_b:
                                found = True
                                break
                        else:
                            q_b, q1_b, _, _ = self.eval_moves_for_model(lm_b, mv, search_mode)
                            best_b = self._best_idx(q_b, q1_b)
                            if best_a != best_b:
                                found = True
                                break

                # Advance one move using Model A
                cur_rows = mv["after_rows"][best_a].copy()
                cur_lines = int(mv["next_lines"][best_a])
                cur_level = int(mv["next_level"][best_a])
                if mv["das_after"] is not None:
                    cur_das = int(mv["das_after"][best_a])
                steps_taken += 1
                if ((not lm_a.stationary) and cur_lines >= lm_a.max_lines) or int(mv["terminal"][best_a]) == 1:
                    break
                probs = tp.NES_TRANSITION_PROB[cur_piece]
                cur_piece = int(rng.choice(tp.NUM_PIECES, p=probs))

        return {
            "found": found,
            "stepsTaken": steps_taken,
            "board": format_board_200(cur_rows),
            "piece": cur_piece,
            "lines": cur_lines,
            "level": cur_level,
            "das": cur_das,
            "nextSeed": seed + steps_taken + 1,
        }


def make_handler(engine: NnInspectorEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep terminal output quiet except startup/errors
            return

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, path: Path) -> None:
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            raw_qs = parse_qs(parsed.query, keep_blank_values=True)
            params = {k: v[-1] for k, v in raw_qs.items()}
            try:
                if path in ("/", "/index.html", "/inspector.html"):
                    self._send_html(INSPECTOR_HTML_PATH)
                    return
                if path == "/ping":
                    self._send_json(200, engine.handle_ping())
                    return
                if path == "/reload":
                    order = engine.reload()
                    self._send_json(200, {"reloaded": True, "models": order})
                    return
                if path == "/state-info":
                    self._send_json(200, engine.handle_state_info(params))
                    return
                if path == "/moves":
                    self._send_json(200, engine.handle_moves(params))
                    return
                if path == "/step-disagreement":
                    self._send_json(200, engine.handle_step_disagreement(params))
                    return
                self._send_json(404, {"error": f"Unknown path: {path}"})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    return Handler


def parse_model_spec(spec: str) -> tuple[str, str, str, Path]:
    """Parses `id:Label=path/to/ckpt.pt` or `id=path/to/ckpt.pt`."""
    if "=" not in spec:
        raise ValueError(f"Invalid --model spec {spec!r}: expected id[:Label]=path")
    lhs, rhs = spec.split("=", 1)
    if ":" in lhs:
        mid, label = lhs.split(":", 1)
    else:
        mid, label = lhs, lhs
    mid = mid.strip()
    label = label.strip()
    short_label = label.split("(")[0].strip() or mid
    return mid, label, short_label, Path(rhs.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="NN-only RL Inspector HTTP Server")
    parser.add_argument("--port", type=int, default=3030, help="HTTP port (default: 3030)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=("cpu", "mps", "auto"),
        help="Torch device (default: cpu to avoid contending with active MPS training)",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="Custom model spec id[:Label]=path.pt (repeatable; overrides defaults if given)",
    )
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    elif args.device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    specs = [parse_model_spec(s) for s in args.model] if args.model else DEFAULT_MODELS
    engine = NnInspectorEngine(specs, device=device)

    print(f"NN-Only Inspector Server listening on http://{args.host}:{args.port} (device={device})")
    for mid in engine.model_order:
        lm = engine.models[mid]
        print(
            f"  [{lm.model_id}] {lm.label} — {lm.model_size} ({lm.params:,} params, "
            f"L{lm.start_level}, {lm.max_lines}L, well={lm.target_well}, steps={lm.opt_steps})"
        )
    sys.stdout.flush()

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down NN-Only Inspector Server.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
