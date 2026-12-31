#!/usr/bin/env python3
"""Live FCEUX HTTP server driving StackRabbit's stackrabbit.lua with PyTorch NN agents.

Implements the exact wire contract of `src/backend/live_game_server.cpp` on port 3000
(zero edits to `src/backend/` or `src/fceux/stackrabbit.lua`):
  - GET /ping                  -> 200 "pong"
  - GET /precompute?p=<pipe>   -> 200 "Request accepted." (async background thread)
  - GET /async-result          -> waits on per-request completion event, returns 200 response
  - GET /precompute-sync?p=<pipe> -> 200 synchronous response (503 if busy)
  - GET /status                -> 200 JSON status & last-move telemetry

Note: `expectimaxDepth`, `stageBreadths`, and `aggressionLevel` are strictly validated for
wire compatibility with `stackrabbit.lua`, then ignored (search depth/k1 come from the JSON
config and soft `timeBudgetMs` fallbacks).

Move generation architecture:
  - DAS root (`dasCharge >= 0`): bit-parallel `DasBfsMoveGen` (`MaxDasPerHeld`) via
    `libnn_live_moves.dylib`, with exact input-sequence backtracking and mandatory
    `das::ref::validateNesInputSequence` checking on every emitted sequence (no pushDown).
  - Tap root (`dasCharge == -1`): `src/backend/bfs_move_search.cpp` (for `rt == 0`) or
    `src/backend/full_move_search.cpp` (for `rt > 0`).
  - Ply-2+ search: `DasRtMoveTables` via `libselfplay_env.dylib` / `deep_search.py`.

Usage:
  .venv_dig/bin/python3 experimental/tabula_rasa_pilot/nn_live_server.py \
      [--config experimental/tabula_rasa_pilot/nn_live_server_config.json]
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
import delta_das as dd  # noqa: E402
import train_pilot as tp  # noqa: E402

DEFAULT_CONFIG_PATH = SCRIPT_DIR / "nn_live_server_config.json"
LIVE_LIB_SRC = SCRIPT_DIR / "nn_live_moves_lib.cpp"
LIVE_LIB_PATH = REPO_ROOT / "build" / "py_dylibs" / "libnn_live_moves.dylib"

VALID_AGGRESSION = ("safe", "aggro", "hyper")
PIECE_CHARS = "IOLJTSZ"
MAX_CELLS = 256
MAX_ADJ = 512
MAX_EDGES = 65536
RESP_BUF_CAP = 65536
ERR_BUF_CAP = 2048
LINE_CLEAR_POINTS = np.array([0, 40, 100, 300, 1200], dtype=np.float64)
_ALLOWED_CONFIG_KEYS = frozenset({
    "host",
    "port",
    "device",
    "checkpoint",
    "delta_das_checkpoint",
    "seam_checkpoint",
    "max_batch",
    "use_bf16",
    "nnb_depth",
    "nnb_k1",
    "rt_depth",
    "rt_k1",
    "ply2_mode",
    "tie_break_eps",
    "fallback_k8_ms",
    "fallback_1ply_ms",
    "result_wait_timeout_sec",
    "enforce_mode_match",
})


def ensure_live_moves_dylib() -> Path:
    LIVE_LIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    watch_files = [
        LIVE_LIB_SRC,
        REPO_ROOT / "experimental/das_tablebase/core_20row.hpp",
        REPO_ROOT / "experimental/das_tablebase/das_rt_move_gen.hpp",
        REPO_ROOT / "experimental/das_tablebase/das_rt_move_gen_ref.hpp",
        REPO_ROOT / "experimental/das_tablebase/das_bfs_move_gen.hpp",
        REPO_ROOT / "src/data/tetrominoes.hpp",
        REPO_ROOT / "src/backend/move_search.cpp",
        REPO_ROOT / "src/backend/piece_ranges.cpp",
        REPO_ROOT / "src/backend/bfs_move_search.cpp",
        REPO_ROOT / "src/backend/full_move_search.hpp",
        REPO_ROOT / "src/backend/full_move_search.cpp",
    ]
    need_build = not LIVE_LIB_PATH.exists()
    if not need_build:
        lib_mtime = LIVE_LIB_PATH.stat().st_mtime
        for wf in watch_files:
            if wf.exists() and wf.stat().st_mtime > lib_mtime:
                need_build = True
                break
    if need_build:
        cmd = [
            "clang++",
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I.",
            str(LIVE_LIB_SRC),
            "-o",
            str(LIVE_LIB_PATH),
        ]
        print(f"[nn_live_server] compiling {LIVE_LIB_PATH.name} ...", flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    return LIVE_LIB_PATH


def load_live_moves_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(ensure_live_moves_dylib()))
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    c_p = ctypes.c_char_p

    lib.nn_live_bfs_rt.argtypes = [
        u16_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i32_p, u16_p, i32_p, i32_p, u8_p, u8_p, i32_p,
        i32_p, u8_p, i32_p,
        i32_p, i32_p, i32_p,
        i32_p, u8_p, i32_p,
    ]
    lib.nn_live_bfs_rt.restype = ctypes.c_int

    lib.nn_live_bfs_best_tied_phi.argtypes = [
        u16_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i32_p, ctypes.c_int, i32_p,
    ]
    lib.nn_live_bfs_best_tied_phi.restype = ctypes.c_int

    lib.nn_live_format_bfs_response.argtypes = [
        u16_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, i32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i32_p, c_p, ctypes.c_int, c_p, ctypes.c_int,
    ]
    lib.nn_live_format_bfs_response.restype = ctypes.c_int

    lib.nn_live_tap_search.argtypes = [
        u16_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i32_p, u16_p, i32_p, i32_p, u8_p, u8_p, i32_p,
        i32_p, i32_p,
        i32_p, i32_p, i32_p,
        i32_p, i32_p,
    ]
    lib.nn_live_tap_search.restype = ctypes.c_int

    lib.nn_live_format_tap_response.argtypes = [
        u16_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, i32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i32_p, c_p, ctypes.c_int, c_p, ctypes.c_int,
    ]
    lib.nn_live_format_tap_response.restype = ctypes.c_int
    return lib


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int
    device: str
    checkpoint: str
    delta_das_checkpoint: str
    seam_checkpoint: str
    max_batch: int
    use_bf16: bool
    nnb_depth: int
    nnb_k1: int
    rt_depth: int
    rt_k1: int
    ply2_mode: str
    tie_break_eps: float
    fallback_k8_ms: int
    fallback_1ply_ms: int
    result_wait_timeout_sec: float
    enforce_mode_match: bool


def _require_type(raw: dict[str, Any], key: str, expected: type | tuple[type, ...], default: Any = None) -> Any:
    if key not in raw:
        return default
    val = raw[key]
    if expected is int and isinstance(val, bool):
        raise ValueError(f"Config key {key!r} must be an integer, got bool")
    if expected is float and isinstance(val, bool):
        raise ValueError(f"Config key {key!r} must be a number, got bool")
    if not isinstance(val, expected):
        raise ValueError(f"Config key {key!r} has wrong type {type(val).__name__}")
    return val


def load_config(path: Path) -> ServerConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a JSON object")
    unknown = sorted(set(raw.keys()) - _ALLOWED_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {unknown}")
    if "checkpoint" not in raw:
        raise ValueError(f"Config file {path} is missing required key 'checkpoint'")

    cfg = ServerConfig(
        host=_require_type(raw, "host", str, "127.0.0.1").strip(),
        port=_require_type(raw, "port", int, 3000),
        device=_require_type(raw, "device", str, "auto").strip(),
        checkpoint=_require_type(raw, "checkpoint", str).strip(),
        delta_das_checkpoint=_require_type(raw, "delta_das_checkpoint", str, "").strip(),
        seam_checkpoint=_require_type(raw, "seam_checkpoint", str, "").strip(),
        max_batch=_require_type(raw, "max_batch", int, 1024),
        use_bf16=_require_type(raw, "use_bf16", bool, False),
        nnb_depth=_require_type(raw, "nnb_depth", int, 2),
        nnb_k1=_require_type(raw, "nnb_k1", int, 8),
        rt_depth=_require_type(raw, "rt_depth", int, 2),
        rt_k1=_require_type(raw, "rt_k1", int, 0),
        ply2_mode=_require_type(raw, "ply2_mode", str, "nnb"),
        tie_break_eps=float(_require_type(raw, "tie_break_eps", (int, float), 1e-4)),
        fallback_k8_ms=_require_type(raw, "fallback_k8_ms", int, 240),
        fallback_1ply_ms=_require_type(raw, "fallback_1ply_ms", int, 50),
        result_wait_timeout_sec=float(_require_type(raw, "result_wait_timeout_sec", (int, float), 10.0)),
        enforce_mode_match=_require_type(raw, "enforce_mode_match", bool, True),
    )
    if not cfg.host:
        raise ValueError("Config key 'host' must be non-empty")
    if not cfg.checkpoint:
        raise ValueError("Config key 'checkpoint' must be non-empty")
    if not (1 <= cfg.port <= 65535):
        raise ValueError(f"Invalid port: {cfg.port}")
    if cfg.nnb_depth not in (1, 2) or cfg.rt_depth not in (1, 2):
        raise ValueError("nnb_depth and rt_depth must be 1 or 2")
    if cfg.nnb_k1 < 0 or (0 < cfg.nnb_k1 < tp.NUM_PIECES):
        raise ValueError(f"nnb_k1 must be 0 or >= {tp.NUM_PIECES}, got {cfg.nnb_k1}")
    if cfg.rt_k1 < 0 or (0 < cfg.rt_k1 < tp.NUM_PIECES):
        raise ValueError(f"rt_k1 must be 0 or >= {tp.NUM_PIECES}, got {cfg.rt_k1}")
    if cfg.ply2_mode not in ("nnb", "rt18"):
        raise ValueError(f"ply2_mode must be 'nnb' or 'rt18', got {cfg.ply2_mode!r}")
    if cfg.max_batch <= 0:
        raise ValueError(f"max_batch must be > 0, got {cfg.max_batch}")
    if not math.isfinite(cfg.tie_break_eps) or cfg.tie_break_eps < 0.0:
        raise ValueError(f"tie_break_eps must be finite and >= 0, got {cfg.tie_break_eps}")
    if cfg.fallback_1ply_ms < 0 or cfg.fallback_k8_ms < cfg.fallback_1ply_ms:
        raise ValueError(
            f"fallback thresholds must satisfy 0 <= fallback_1ply_ms ({cfg.fallback_1ply_ms}) "
            f"<= fallback_k8_ms ({cfg.fallback_k8_ms})"
        )
    if not math.isfinite(cfg.result_wait_timeout_sec) or cfg.result_wait_timeout_sec <= 0.0:
        raise ValueError(
            f"result_wait_timeout_sec must be finite and > 0, got {cfg.result_wait_timeout_sec}"
        )
    if cfg.use_bf16 and cfg.delta_das_checkpoint:
        raise ValueError("use_bf16=true is incompatible with delta_das_checkpoint (FactorizedDasModel)")
    return cfg


def resolve_path(p: str) -> Path:
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def resolve_device(spec: str) -> torch.device:
    s = spec.strip().lower()
    if s == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(s)


@dataclass(frozen=True)
class PrecomputeRequest:
    rows: np.ndarray  # (20,) uint16
    level: int
    lines: int
    cur_piece: int
    timeline: str
    expectimax_depth: int
    stage_breadths: str
    time_budget_ms: int | None
    aggression: str
    das_charge: int
    reaction_time: int


def _parse_strict_int(token: str, field_name: str, *, allow_negative: bool = False) -> int:
    if not token:
        raise ValueError(f"{field_name} must not be empty")
    digits = token[1:] if (allow_negative and token[0] == "-") else token
    if not digits or not all("0" <= ch <= "9" for ch in digits):
        raise ValueError(f"{field_name} must be a strict ASCII integer, got {token!r}")
    return int(token)


def parse_board_200(board_str: str) -> np.ndarray:
    if len(board_str) != 200:
        raise ValueError(f"board must be 200 chars, got {len(board_str)}")
    arr = np.frombuffer(board_str.encode("ascii"), dtype=np.uint8)
    if not np.all((arr == ord("0")) | (arr == ord("1"))):
        raise ValueError("board must contain only '0' and '1'")
    bits = (arr == ord("1")).astype(np.uint16).reshape(20, 10)
    weights = (1 << np.arange(9, -1, -1, dtype=np.uint16))
    return (bits * weights).sum(axis=1, dtype=np.uint16)


def parse_precompute_pipe(raw_p: str) -> PrecomputeRequest:
    if "|" in raw_p:
        raise ValueError("pipe string must use ',' delimiters (raw '|' rejected)")
    parts = raw_p.split(",")
    if len(parts) == 13 and parts[12] == "":
        parts = parts[:12]
    if len(parts) != 12:
        raise ValueError(f"expected 12 comma-delimited fields, got {len(parts)}")

    board_str, level_s, lines_s, cur_s, next_s, timeline, depth_s, breadths, budget_s, aggro, das_s, rt_s = parts
    rows = parse_board_200(board_str)
    level = _parse_strict_int(level_s, "level")
    lines = _parse_strict_int(lines_s, "lines")
    cur_piece = _parse_strict_int(cur_s, "currentPiece")
    next_piece = _parse_strict_int(next_s, "nextPiece", allow_negative=True)
    expectimax_depth = _parse_strict_int(depth_s, "expectimaxDepth")
    das_charge = _parse_strict_int(das_s, "dasCharge", allow_negative=True)
    reaction_time = _parse_strict_int(rt_s, "reactionTime")

    if level < 18:
        raise ValueError(f"level must be >= 18 (matching main.cpp), got {level}")
    if lines < 0:
        raise ValueError(f"lines must be >= 0, got {lines}")
    if not (0 <= cur_piece <= 6):
        raise ValueError(f"currentPiece must be 0..6, got {cur_piece}")
    if next_piece != -1:
        raise ValueError(f"nextPiece must be -1 for precompute, got {next_piece}")
    if not timeline or timeline[0] != "X" or any(ch not in ("X", ".") for ch in timeline):
        raise ValueError(f"invalid inputFrameTimeline: {timeline!r}")
    if not (0 <= expectimax_depth <= 4):
        raise ValueError(f"expectimaxDepth must be 0..4, got {expectimax_depth}")
    time_budget_ms: int | None = None
    if budget_s != "":
        time_budget_ms = _parse_strict_int(budget_s, "timeBudgetMs")
        if not (1 <= time_budget_ms <= 600000):
            raise ValueError(f"timeBudgetMs must be 1..600000, got {time_budget_ms}")
    if aggro not in VALID_AGGRESSION:
        raise ValueError(f"invalid aggressionLevel: {aggro!r}")
    if not (-1 <= das_charge <= 16):
        raise ValueError(f"dasCharge must be -1..16, got {das_charge}")
    if not (0 <= reaction_time <= 60):
        raise ValueError(f"reactionTime must be 0..60, got {reaction_time}")

    return PrecomputeRequest(
        rows=rows,
        level=level,
        lines=lines,
        cur_piece=cur_piece,
        timeline=timeline,
        expectimax_depth=expectimax_depth,
        stage_breadths=breadths,
        time_budget_ms=time_budget_ms,
        aggression=aggro,
        das_charge=das_charge,
        reaction_time=reaction_time,
    )


def _num_orients_for_piece(piece_idx: int) -> int:
    if piece_idx == 1:
        return 1
    if piece_idx in (0, 5, 6):
        return 2
    return 4


def _input_count_rel_arr(rot: np.ndarray, x: np.ndarray, base_rot: int, base_x: int, num_orients: int) -> np.ndarray:
    rel_rot = (rot - base_rot) % num_orients
    rot_cost = np.where(rel_rot == 3, 1, rel_rot)
    return rot_cost + np.abs(x - base_x)


def _initial_y_for_piece(piece_idx: int) -> int:
    return -2 if piece_idx == 0 else -1


@dataclass
class LoadedAgent:
    model: Any
    ckpt_path: Path
    input_speed: str
    is_das_model: bool
    use_das_globals: bool
    stationary: bool
    max_lines: int
    rem_horizon: int
    start_level: int
    fixed_level: bool
    base_lines: int
    value_mode: str
    score_unit: float
    seam_eval: tp.SeamPayoutEvaluator | None
    delta_das_path: str
    opt_steps: int


def load_agent(cfg: ServerConfig, device: torch.device, fe: tp.BoardFeatureExtractor) -> LoadedAgent:
    ckpt_path = resolve_path(cfg.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model_size = str(ck["model_size"])
    max_lines = int(ck["max_lines"])
    num_bins = int(ck["num_bins"])
    start_level = int(ck.get("start_level", 19))
    fixed_level = bool(ck.get("fixed_level", True))
    base_lines = int(ck.get("base_lines", 0) or 0)
    input_speed = str(ck.get("input_speed", "10hz"))
    is_das_model = tp.is_das_input_speed(input_speed)
    use_das_globals = bool(ck.get("use_das_globals", is_das_model))
    das_encoding = str(ck.get("das_encoding", "legacy4"))
    stationary = bool(ck.get("stationary", False))
    rem_horizon = 0 if stationary else tp.resolve_rem_horizon(max_lines, ck.get("rem_horizon"))
    value_mode = str(ck.get("value_mode", "next_piece"))
    if value_mode not in ("prev_piece", "next_piece"):
        raise ValueError(f"Unsupported value_mode={value_mode!r} in {ckpt_path}")
    score_unit = float(ck.get("score_unit", tp.score_unit_for_level(start_level)))
    hl_v_min = float(ck["v_min"]) if "v_min" in ck else None
    hl_v_max = float(ck["v_max"]) if "v_max" in ck else None
    opt_steps = int(ck.get("opt_steps", 0))

    delta_path_str = cfg.delta_das_checkpoint.strip() or str(ck.get("delta_das_ckpt") or "").strip()
    if cfg.use_bf16 and delta_path_str:
        raise ValueError("use_bf16=true is incompatible with FactorizedDasModel (delta_das_ckpt)")
    if value_mode == "prev_piece" and is_das_model and max(cfg.nnb_depth, cfg.rt_depth) >= 2:
        raise ValueError("value_mode='prev_piece' is only supported at depth=1 for DAS models")

    seam_path_str = cfg.seam_checkpoint.strip() or str(ck.get("seam_ckpt") or "").strip()
    seam_eval: tp.SeamPayoutEvaluator | None = None
    seam_max_teq = 0.0
    if seam_path_str:
        seam_path = resolve_path(seam_path_str)
        seam_eval = tp.SeamPayoutEvaluator(seam_path, fe, device, max_batch=cfg.max_batch, use_bf16=False)
        seam_eval.validate_caller_regime(
            start_level,
            fixed_level,
            base_lines,
            max_lines,
            caller_input_speed=input_speed,
            caller_use_das=(use_das_globals or bool(delta_path_str)),
            caller_name=str(ckpt_path),
        )
        seam_max_teq = seam_eval.seam_max_teq_in_units(score_unit)

    base_model = tp.build_tabula_rasa_model(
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
        das_encoding=das_encoding,
    )
    sd = ck.get("ema_state_dict") or ck.get("state_dict")
    if sd is None:
        raise ValueError(f"Checkpoint {ckpt_path} has neither ema_state_dict nor state_dict")
    tp.validate_hlgauss_edges_match(sd, float(base_model.head.v_min), float(base_model.head.v_max), str(ckpt_path))
    base_model.load_state_dict(sd, strict=True)
    base_model.to(device)
    base_model.eval()

    model: Any = base_model
    if delta_path_str:
        delta_path = resolve_path(delta_path_str)
        model, _ = dd.load_and_wrap_delta_das(
            base_model,
            delta_path,
            ck,
            device,
            allow_cross_speed=True,
        )
        model.eval()

    return LoadedAgent(
        model=model,
        ckpt_path=ckpt_path,
        input_speed=input_speed,
        is_das_model=is_das_model,
        use_das_globals=use_das_globals,
        stationary=stationary,
        max_lines=max_lines,
        rem_horizon=rem_horizon,
        start_level=start_level,
        fixed_level=fixed_level,
        base_lines=base_lines,
        value_mode=value_mode,
        score_unit=score_unit,
        seam_eval=seam_eval,
        delta_das_path=delta_path_str,
        opt_steps=opt_steps,
    )


class _AsyncJob:
    __slots__ = ("done", "status", "body")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.status = 504
        self.body = "Still calculating"


class NnLiveEngine:
    def __init__(self, cfg: ServerConfig) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.fe = tp.BoardFeatureExtractor().to(self.device)
        self.live_lib = load_live_moves_lib()
        self.env_lib = tp.load_env_lib()
        ds.bind_deep_search_lib(self.env_lib)
        self.agent = load_agent(cfg, self.device, self.fe)

        self._lock = threading.Lock()
        self._busy = False
        self._active_job: _AsyncJob | None = None
        self._last_telemetry: dict[str, Any] = {}

        self._warmup()

    def _warmup(self) -> None:
        ag = self.agent
        accepts_das = tp.model_accepts_das_input(ag.model)
        eff_max_lines = 0 if ag.stationary else ag.max_lines
        eff_rem_horizon = 0 if ag.stationary else ag.rem_horizon
        # Warm representative MPS batch buckets AND low-DAS DeltaDasNet path.
        for bs in (64, min(512, self.cfg.max_batch), self.cfg.max_batch):
            dummy_rows = np.zeros((bs, 20), dtype=np.uint16)
            dummy_lines = np.zeros(bs, dtype=np.int32)
            dummy_level = np.full(bs, ag.start_level, dtype=np.int32)
            dummy_das = np.full(bs, 10, dtype=np.uint8) if accepts_das else None
            tp.infer_all7_values(
                ag.model,
                self.fe,
                dummy_rows,
                dummy_lines,
                dummy_level,
                eff_max_lines,
                self.device,
                self.cfg.max_batch,
                use_bf16=self.cfg.use_bf16,
                rem_horizon=eff_rem_horizon,
                stationary=ag.stationary,
                das_u8=dummy_das,
            )
        if ag.seam_eval is not None:
            ag.seam_eval.eval_handoffs(
                np.zeros((4, 20), dtype=np.uint16),
                np.zeros(4, dtype=np.uint8),
                np.full(4, ag.max_lines, dtype=np.int32),
                ag.max_lines,
                ag.score_unit,
                das_u8=np.full(4, 10, dtype=np.uint8) if accepts_das else None,
            )
        # Warm C++ empty-board RT caches for L18/L19.
        empty_rows = np.zeros(20, dtype=np.uint16)
        if ag.is_das_model:
            for lvl in (18, 19):
                for rt in (0, 18):
                    req = PrecomputeRequest(empty_rows, lvl, 0, 4, "X..", 4, "", None, "aggro", 15, rt)
                    self._call_bfs_rt(req)
        if self.device.type == "mps":
            torch.mps.synchronize()

    def _select_search_tier(self, req: PrecomputeRequest) -> tuple[int, int]:
        if req.reaction_time == 0:
            depth = self.cfg.nnb_depth
            k1 = self.cfg.nnb_k1
        else:
            depth = self.cfg.rt_depth
            k1 = self.cfg.rt_k1

        if req.time_budget_ms is not None:
            if req.time_budget_ms < self.cfg.fallback_1ply_ms:
                depth = 1
                k1 = 0
            elif depth == 2 and k1 == 0 and req.time_budget_ms < self.cfg.fallback_k8_ms:
                k1 = 8
        return depth, k1

    def _call_root_moves(self, req: PrecomputeRequest, is_das: bool) -> dict[str, Any]:
        unique_cells = np.empty((MAX_CELLS, 4), dtype=np.int32)
        after_rows = np.empty((MAX_CELLS, 20), dtype=np.uint16)
        next_lines = np.empty(MAX_CELLS, dtype=np.int32)
        next_level = np.empty(MAX_CELLS, dtype=np.int32)
        terminal = np.empty(MAX_CELLS, dtype=np.uint8)
        hit_cap = np.empty(MAX_CELLS, dtype=np.uint8)
        num_cells = ctypes.c_int32(0)

        early_cell = np.empty(MAX_CELLS, dtype=np.int32)
        num_early = ctypes.c_int32(0)

        adj_states = np.empty((MAX_ADJ, 9), dtype=np.int32)
        adj_offsets = np.empty(MAX_ADJ + 1, dtype=np.int32)
        num_adj = ctypes.c_int32(0)

        adj_edge_cell = np.empty(MAX_EDGES, dtype=np.int32)
        num_edges = ctypes.c_int32(0)

        max_lines_cap = 0 if self.agent.stationary else self.agent.max_lines
        fixed_flag = 1 if self.agent.fixed_level else 0

        if is_das:
            early_das = np.empty(MAX_CELLS, dtype=np.uint8)
            adj_edge_das = np.empty(MAX_EDGES, dtype=np.uint8)
            rc = self.live_lib.nn_live_bfs_rt(
                req.rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                req.cur_piece, req.level, req.lines, req.das_charge, req.reaction_time,
                max_lines_cap, fixed_flag, MAX_CELLS, MAX_ADJ, MAX_EDGES,
                unique_cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                after_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                next_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                next_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                terminal.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                hit_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(num_cells),
                early_cell.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                early_das.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(num_early),
                adj_states.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                adj_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(num_adj),
                adj_edge_cell.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                adj_edge_das.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(num_edges),
            )
            if rc != 0:
                raise RuntimeError(f"nn_live_bfs_rt failed with code {rc}")
            ne = int(num_early.value)
            ned = int(num_edges.value)
            early_das_out = early_das[:ne].astype(np.int32)
            edge_das_out = adj_edge_das[:ned].astype(np.int32)
        else:
            rc = self.live_lib.nn_live_tap_search(
                req.rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                req.cur_piece, req.level, req.lines, req.timeline.encode("ascii"),
                req.reaction_time, max_lines_cap, fixed_flag, MAX_CELLS, MAX_ADJ, MAX_EDGES,
                unique_cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                after_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                next_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                next_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                terminal.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                hit_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(num_cells),
                early_cell.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(num_early),
                adj_states.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                adj_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(num_adj),
                adj_edge_cell.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(num_edges),
            )
            if rc != 0:
                raise RuntimeError(f"nn_live_tap_search failed with code {rc}")
            ne = int(num_early.value)
            ned = int(num_edges.value)
            early_das_out = np.full(ne, -1, dtype=np.int32)
            edge_das_out = np.full(ned, -1, dtype=np.int32)

        nc = int(num_cells.value)
        na = int(num_adj.value)
        return {
            "unique_cells": unique_cells[:nc].copy(),
            "after_rows": after_rows[:nc].copy(),
            "next_lines": next_lines[:nc].copy(),
            "next_level": next_level[:nc].copy(),
            "terminal": terminal[:nc].copy(),
            "hit_cap": hit_cap[:nc].copy(),
            "early_cell": early_cell[:ne].copy(),
            "early_das": early_das_out,
            "adj_states": adj_states[:na].copy(),
            "adj_offsets": adj_offsets[: na + 1].copy(),
            "adj_edge_cell": adj_edge_cell[:ned].copy(),
            "adj_edge_das": edge_das_out,
        }

    def _call_bfs_rt(self, req: PrecomputeRequest) -> dict[str, Any]:
        return self._call_root_moves(req, is_das=True)

    def _eval_unique_pairs(
        self,
        req: PrecomputeRequest,
        tree: dict[str, Any],
        is_das: bool,
        depth: int,
        k1: int,
    ) -> tuple[np.ndarray, dict[tuple[int, int], int], np.ndarray, np.ndarray, int]:
        """Evaluates unique `(cell_idx, das_after)` pairs.

        Returns `(q_table (m, 7) float64, pair_to_idx, pair_cells (m,), pair_das (m,), n_eval)`.
        """
        uc = tree["unique_cells"]
        after_rows = tree["after_rows"]
        next_lines = tree["next_lines"]
        next_level = tree["next_level"]
        terminal = tree["terminal"]
        hit_cap = tree["hit_cap"]

        pair_set: set[tuple[int, int]] = set()
        for ci, da in zip(tree["early_cell"].tolist(), tree["early_das"].tolist()):
            pair_set.add((int(ci), int(da)))
        for ci, da in zip(tree["adj_edge_cell"].tolist(), tree["adj_edge_das"].tolist()):
            pair_set.add((int(ci), int(da)))
        pairs = sorted(pair_set)
        if not pairs:
            empty_q = np.empty((0, 7), dtype=np.float64)
            empty_i = np.empty(0, dtype=np.int32)
            return empty_q, {}, empty_i, empty_i, 0

        pair_to_idx = {p: i for i, p in enumerate(pairs)}
        m = len(pairs)
        p_cell = np.array([c for c, _ in pairs], dtype=np.int32)
        p_das = np.array([d for _, d in pairs], dtype=np.int32)
        p_rows = after_rows[p_cell]
        p_lines = next_lines[p_cell]
        p_level = next_level[p_cell]
        p_term = terminal[p_cell]
        p_cap = hit_cap[p_cell]
        p_lc = uc[p_cell, 3]
        p_rew_teq = (LINE_CLEAR_POINTS[p_lc] * (p_level.astype(np.float64) + 1.0)) / self.agent.score_unit

        ag = self.agent
        eff_max_lines = 0 if ag.stationary else ag.max_lines
        eff_rem_horizon = 0 if ag.stationary else ag.rem_horizon
        accepts_das = tp.model_accepts_das_input(ag.model)
        das_u8 = p_das.astype(np.uint8) if (is_das and accepts_das) else None
        nt_all = np.flatnonzero(p_term == 0).astype(np.int32)

        def _fill_seam(out: np.ndarray, idx_arr: np.ndarray) -> None:
            if ag.seam_eval is not None:
                cap_local = np.flatnonzero(p_cap[idx_arr] == 1)
                if cap_local.size > 0:
                    gc = idx_arr[cap_local]
                    sp = ag.seam_eval.eval_handoffs(
                        p_rows[gc],
                        np.full(gc.size, req.cur_piece, dtype=np.uint8),
                        p_lines[gc],
                        ag.max_lines,
                        ag.score_unit,
                        das_u8=p_das[gc].astype(np.uint8) if is_das else None,
                    )
                    out[cap_local, :] = sp[:, None]

        def _eval_v7_1ply(idx_arr: np.ndarray) -> np.ndarray:
            out = np.zeros((int(idx_arr.size), tp.NUM_PIECES), dtype=np.float32)
            nt_local = np.flatnonzero(p_term[idx_arr] == 0)
            if nt_local.size > 0:
                g_idx = idx_arr[nt_local]
                v_nt, _ = tp.infer_all7_values_dedup(
                    self.env_lib,
                    ag.model,
                    self.fe,
                    p_rows[g_idx],
                    p_lines[g_idx],
                    p_level[g_idx],
                    eff_max_lines,
                    self.device,
                    self.cfg.max_batch,
                    self.cfg.use_bf16,
                    rem_horizon=eff_rem_horizon,
                    stationary=ag.stationary,
                    das_u8=das_u8[g_idx] if das_u8 is not None else None,
                    dedup=True,
                )
                v_nt = np.maximum(v_nt, np.float32(0.0))
                if ag.value_mode == "next_piece":
                    v_nt = ds._zero_spawn_dead_v7(p_rows[g_idx], v_nt)
                out[nt_local] = v_nt
            _fill_seam(out, idx_arr)
            return out

        all_idx = np.arange(m, dtype=np.int32)
        can_run_2ply = (depth == 2) and (m > 1) and ((is_das and accepts_das) or (not is_das))
        if depth == 2 and not can_run_2ply and nt_all.size > 0:
            print(
                f"[warn] skipping 2-ply (is_das={is_das}, accepts_das={accepts_das}); using 1-ply",
                file=sys.stderr,
                flush=True,
            )

        skip_1ply = can_run_2ply and (k1 <= 0 or nt_all.size <= k1)
        if skip_1ply:
            q_final = np.repeat(p_rew_teq[:, None], 7, axis=1)
            v_seam = np.zeros((m, tp.NUM_PIECES), dtype=np.float32)
            _fill_seam(v_seam, all_idx)
            q_final += v_seam.astype(np.float64)
            nt_keep = nt_all
        else:
            v1_all = _eval_v7_1ply(all_idx)
            q_final = p_rew_teq[:, None] + v1_all.astype(np.float64)
            nt_keep = nt_all

        used_2ply = False
        if can_run_2ply and nt_all.size > 0:
            if k1 > 0 and nt_all.size > k1:
                # Rank only non-terminal pairs (terminals need 0 ply-2 work) and union in
                # every next piece's top-1 non-terminal move so no piece drops to -1e9.
                q1_nt = q_final[nt_all]
                best_per_p = q1_nt.max(axis=0, keepdims=True)
                min_regret = (q1_nt - best_per_p).max(axis=1)
                rel = np.argpartition(min_regret, -k1)[-k1:]
                keep_local = np.zeros(nt_all.size, dtype=bool)
                keep_local[rel] = True
                for np_i in range(tp.NUM_PIECES):
                    keep_local[int(np.argmax(q1_nt[:, np_i]))] = True
                nt_keep = nt_all[keep_local]

            if nt_keep.size > 0:
                if is_das and accepts_das:
                    v2_nt = ds._expand_and_eval_2ply_v7_rt18(
                        self.env_lib,
                        ag.model,
                        self.fe,
                        p_rows[nt_keep],
                        p_lines[nt_keep],
                        p_level[nt_keep],
                        p_das[nt_keep].astype(np.uint8),
                        ply2_mode=self.cfg.ply2_mode,
                        max_lines=ag.max_lines,
                        start_level=ag.start_level,
                        fixed_level=ag.fixed_level,
                        score_unit=ag.score_unit,
                        device=self.device,
                        max_batch=self.cfg.max_batch,
                        use_bf16=self.cfg.use_bf16,
                        dedup=True,
                        max_parents_chunk=512,
                        stats=None,
                        base_lines=ag.base_lines,
                        seam_eval=ag.seam_eval,
                        rem_horizon=ag.rem_horizon,
                        stationary=ag.stationary,
                    )
                    q_final[nt_keep] = p_rew_teq[nt_keep, None] + v2_nt.astype(np.float64)
                    used_2ply = True
                elif not is_das:
                    q2_exp = ds.eval_subtree_expectimax(
                        self.env_lib,
                        ag.model,
                        self.fe,
                        p_rows[nt_keep],
                        np.full(nt_keep.size, req.cur_piece, dtype=np.uint8),
                        p_lines[nt_keep],
                        p_level[nt_keep],
                        p_rew_teq[nt_keep].astype(np.float32),
                        beam_widths=(0,),
                        ply_idx=1,
                        max_lines=ag.max_lines,
                        start_level=ag.start_level,
                        fixed_level=ag.fixed_level,
                        score_unit=ag.score_unit,
                        device=self.device,
                        max_batch=self.cfg.max_batch,
                        use_bf16=self.cfg.use_bf16,
                        value_mode=ag.value_mode,
                        dedup=True,
                        max_parents_chunk=512,
                        base_lines=ag.base_lines,
                        seam_eval=ag.seam_eval,
                        rem_horizon=ag.rem_horizon,
                        input_speed=ag.input_speed,
                        stationary=ag.stationary,
                        par_das=None,
                    )
                    q_final[nt_keep, :] = q2_exp.astype(np.float64)[:, None]
                    used_2ply = True

            if used_2ply and k1 > 0 and nt_all.size > k1:
                kept_mask = np.zeros(m, dtype=bool)
                kept_mask[nt_keep] = True
                dropped = (~kept_mask) & (p_term == 0)
                q_final[dropped, :] = -1e9

        if ag.value_mode == "prev_piece" and not used_2ply:
            # In prev_piece mode, the 7 heads are indexed by the piece just placed.
            q_final = np.repeat(q_final[:, req.cur_piece : req.cur_piece + 1], 7, axis=1)

        return q_final, pair_to_idx, p_cell, p_das, (int(nt_keep.size) if used_2ply else m)

    def _collapse_and_format(
        self,
        req: PrecomputeRequest,
        tree: dict[str, Any],
        q_table: np.ndarray,
        pair_to_idx: dict[tuple[int, int], int],
        p_cell: np.ndarray,
        p_das: np.ndarray,
        is_das: bool,
    ) -> tuple[str, dict[str, Any]]:
        uc = tree["unique_cells"]
        adj_states = tree["adj_states"]
        adj_offsets = tree["adj_offsets"]
        adj_edge_cell = tree["adj_edge_cell"]
        adj_edge_das = tree["adj_edge_das"]
        early_cell = tree["early_cell"]
        early_das = tree["early_das"]
        eps = self.cfg.tie_break_eps
        probs = tp.NES_TRANSITION_PROB[req.cur_piece].astype(np.float64)
        num_orients = _num_orients_for_piece(req.cur_piece)
        init_y = _initial_y_for_piece(req.cur_piece)

        if uc.shape[0] == 0 or q_table.shape[0] == 0:
            return "none", {"result": "none"}

        p_rot = uc[p_cell, 0]
        p_x = uc[p_cell, 1]
        early_idx = np.array(
            [pair_to_idx[(int(ci), int(da))] for ci, da in zip(early_cell.tolist(), early_das.tolist())],
            dtype=np.int32,
        )
        edge_idx = np.array(
            [pair_to_idx[(int(ci), int(da))] for ci, da in zip(adj_edge_cell.tolist(), adj_edge_das.tolist())],
            dtype=np.int32,
        )

        def _pick_best_vec(
            e_ids: np.ndarray,
            base_rot: int,
            base_x: int,
            prefer_eid: int = -1,
        ) -> tuple[np.ndarray, float]:
            q_sub = q_table[e_ids]  # (E, 7)
            best_q_per_p = q_sub.max(axis=0)  # (7,)
            das_sub = p_das[e_ids]
            inp_sub = _input_count_rel_arr(p_rot[e_ids], p_x[e_ids], base_rot, base_x, num_orients)

            chosen = np.empty(7, dtype=np.int32)
            # Check prefer_eid once outside the piece loop.
            prefer_pos = -1
            if prefer_eid >= 0:
                hits = np.flatnonzero(e_ids == prefer_eid)
                if hits.size > 0:
                    prefer_pos = int(hits[0])

            total_val = 0.0
            for np_i in range(7):
                bq = float(best_q_per_p[np_i])
                if prefer_pos >= 0 and float(q_sub[prefer_pos, np_i]) >= bq - eps:
                    eid = prefer_eid
                    total_val += probs[np_i] * float(q_sub[prefer_pos, np_i])
                else:
                    ok = np.flatnonzero(q_sub[:, np_i] >= bq - eps)
                    # Higher das, then fewer inputs, then exact higher q.
                    order = np.lexsort((q_sub[ok, np_i], -inp_sub[ok], das_sub[ok]))
                    pick = int(ok[order[-1]])
                    eid = int(e_ids[pick])
                    total_val += probs[np_i] * float(q_sub[pick, np_i])
                chosen[np_i] = eid
            return chosen, total_val

        chosen_is_early = False
        chosen_phi_idx = -1
        chosen_def_eid = -1
        chosen_piece_eids = np.full(7, -1, dtype=np.int32)
        best_val = -1e18
        chosen_val = -1e18

        if req.reaction_time == 0:
            if adj_states.shape[0] == 0:
                return "none", {"result": "none"}
            st0, en0 = int(adj_offsets[0]), int(adj_offsets[1])
            if st0 >= en0:
                return "none", {"result": "none"}
            chosen_phi_idx = 0
            chosen_piece_eids, chosen_val = _pick_best_vec(edge_idx[st0:en0], 0, 3)
            best_val = chosen_val
        else:
            # Evaluate early-lock candidates (no mid-air adjustment).
            early_cands: list[tuple[float, int, int, int]] = []
            if early_idx.size > 0:
                e_vals = q_table[early_idx] @ probs
                e_inps = _input_count_rel_arr(p_rot[early_idx], p_x[early_idx], 0, 3, num_orients)
                for j in range(early_idx.size):
                    eid = int(early_idx[j])
                    val = float(e_vals[j])
                    early_cands.append((val, eid, int(p_das[eid]), int(e_inps[j])))
                    if val > best_val:
                        best_val = val

            # Evaluate each reachable RT adjustment state phi.
            phi_cands: list[tuple[float, int, int, int, int, np.ndarray]] = []
            for pi in range(adj_states.shape[0]):
                st0, en0 = int(adj_offsets[pi]), int(adj_offsets[pi + 1])
                if st0 >= en0:
                    continue
                phi = adj_states[pi]
                ph_rot, ph_x, ph_das = int(phi[2]), int(phi[0]), int(phi[4])
                tmp_eids, val = _pick_best_vec(edge_idx[st0:en0], ph_rot, ph_x)
                inp = int(_input_count_rel_arr(np.array([ph_rot]), np.array([ph_x]), 0, 3, num_orients)[0])
                phi_cands.append((val, pi, min(ph_das, 15), ph_das, inp, tmp_eids))
                if val > best_val:
                    best_val = val

            tied_phis = [c for c in phi_cands if c[0] >= best_val - eps]
            if tied_phis:
                max_eff_das = max(c[2] for c in tied_phis)
                top_phis = [c for c in tied_phis if c[2] == max_eff_das]
                picked = top_phis[0]
                if len(top_phis) > 1:
                    if is_das:
                        phi_arr = np.ascontiguousarray(
                            adj_states[[c[1] for c in top_phis]], dtype=np.int32
                        )
                        out_idx = ctypes.c_int32(-1)
                        rc = self.live_lib.nn_live_bfs_best_tied_phi(
                            req.rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                            req.cur_piece,
                            req.level,
                            req.das_charge,
                            req.reaction_time,
                            phi_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                            len(top_phis),
                            ctypes.byref(out_idx),
                        )
                        if rc == 0 and 0 <= out_idx.value < len(top_phis):
                            picked = top_phis[out_idx.value]
                        else:
                            picked = max(top_phis, key=lambda c: (c[3], -c[4], c[0]))
                    else:
                        picked = max(top_phis, key=lambda c: (c[3], -c[4], c[0]))
                chosen_val, chosen_phi_idx, _, _, _, chosen_piece_eids = picked
                chosen_is_early = False
            else:
                tied_early = [c for c in early_cands if c[0] >= best_val - eps]
                if tied_early:
                    picked_e = max(tied_early, key=lambda c: (c[2], -c[3], c[0]))
                    chosen_val, chosen_def_eid, _, _ = picked_e
                    chosen_is_early = True
                    chosen_phi_idx = -1
                    chosen_piece_eids.fill(-1)

            if not chosen_is_early and chosen_phi_idx >= 0:
                phi = adj_states[chosen_phi_idx]
                ph_rot, ph_x = int(phi[2]), int(phi[0])
                st0, en0 = int(adj_offsets[chosen_phi_idx]), int(adj_offsets[chosen_phi_idx + 1])
                e_ids = edge_idx[st0:en0]
                vote: dict[int, float] = {}
                for np_i in range(7):
                    eid = int(chosen_piece_eids[np_i])
                    if eid >= 0:
                        vote[eid] = vote.get(eid, 0.0) + float(probs[np_i])
                if not vote:
                    return "none", {"result": "none"}

                def _def_score(eid: int) -> tuple[float, int, int, float]:
                    inp = int(
                        _input_count_rel_arr(np.array([p_rot[eid]]), np.array([p_x[eid]]), ph_rot, ph_x, num_orients)[0]
                    )
                    return (vote[eid], int(p_das[eid]), -inp, float(np.dot(probs, q_table[eid])))

                chosen_def_eid = max(vote.keys(), key=_def_score)
                chosen_piece_eids, chosen_val = _pick_best_vec(e_ids, ph_rot, ph_x, prefer_eid=chosen_def_eid)

        piece_choices = np.zeros((7, 5), dtype=np.int32)
        for np_i in range(7):
            eid = int(chosen_piece_eids[np_i])
            if eid >= 0:
                ci = int(p_cell[eid])
                piece_choices[np_i, 0] = 1
                piece_choices[np_i, 1] = int(uc[ci, 0])
                piece_choices[np_i, 2] = int(uc[ci, 1])
                piece_choices[np_i, 3] = int(uc[ci, 2])
                piece_choices[np_i, 4] = int(p_das[eid])

        has_adj = 1 if (req.reaction_time > 0 and not chosen_is_early and chosen_phi_idx >= 0) else 0
        phi_arr = adj_states[chosen_phi_idx].copy() if has_adj else np.zeros(9, dtype=np.int32)
        has_default = 1 if (chosen_def_eid >= 0) else 0
        if has_default:
            def_ci = int(p_cell[chosen_def_eid])
            def_rot = int(uc[def_ci, 0])
            def_x = int(uc[def_ci, 1])
            def_y = int(uc[def_ci, 2])
            def_das = int(p_das[chosen_def_eid])
        else:
            def_rot, def_x, def_y, def_das = 0, 0, init_y, req.das_charge

        out_buf = ctypes.create_string_buffer(RESP_BUF_CAP)
        err_buf = ctypes.create_string_buffer(ERR_BUF_CAP)
        if is_das:
            rc = self.live_lib.nn_live_format_bfs_response(
                req.rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                req.cur_piece, req.level, req.lines, req.das_charge, req.reaction_time,
                1 if self.agent.fixed_level else 0, has_adj,
                phi_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                has_default, 1 if chosen_is_early else 0,
                def_rot, def_x, def_y, def_das,
                piece_choices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_buf, RESP_BUF_CAP, err_buf, ERR_BUF_CAP,
            )
        else:
            rc = self.live_lib.nn_live_format_tap_response(
                req.rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                req.cur_piece, req.level, req.lines, req.timeline.encode("ascii"),
                req.reaction_time, 1 if self.agent.fixed_level else 0, has_adj,
                phi_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                has_default, 1 if chosen_is_early else 0,
                def_rot, def_x, def_y,
                piece_choices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_buf, RESP_BUF_CAP, err_buf, ERR_BUF_CAP,
            )
        if rc < 0:
            err_msg = err_buf.value.decode("utf-8", errors="replace")
            raise RuntimeError(f"format_response failed (rc={rc}): {err_msg}")
        resp_str = out_buf.value.decode("ascii")
        meta = {
            "chosenValTeq": round(chosen_val, 5),
            "chosenIsEarly": chosen_is_early,
            "numAdjStates": int(adj_states.shape[0]),
            "numUniqueCells": int(uc.shape[0]),
        }
        return resp_str, meta

    def compute_sync(self, req: PrecomputeRequest) -> tuple[str, dict[str, Any]]:
        """Unlocked internal compute (caller must hold busy reservation via _lock)."""
        t0 = time.perf_counter()
        is_das = req.das_charge >= 0
        if self.cfg.enforce_mode_match and is_das != self.agent.is_das_model:
            raise ValueError(
                f"Mode mismatch: request dasCharge={req.das_charge} ({'DAS' if is_das else 'tap'}) "
                f"vs loaded model input_speed={self.agent.input_speed!r}"
            )
        depth, k1 = self._select_search_tier(req)
        t_mg0 = time.perf_counter()
        tree = self._call_root_moves(req, is_das)
        mg_ms = (time.perf_counter() - t_mg0) * 1000.0

        t_ev0 = time.perf_counter()
        q_table, pair_to_idx, p_cell, p_das, n_eval = self._eval_unique_pairs(req, tree, is_das, depth, k1)
        ev_ms = (time.perf_counter() - t_ev0) * 1000.0

        t_fm0 = time.perf_counter()
        resp, meta = self._collapse_and_format(req, tree, q_table, pair_to_idx, p_cell, p_das, is_das)
        fm_ms = (time.perf_counter() - t_fm0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        meta.update({
            "mode": "DAS" if is_das else "tap",
            "level": req.level,
            "lines": req.lines,
            "piece": PIECE_CHARS[req.cur_piece],
            "rt": req.reaction_time,
            "dasCharge": req.das_charge,
            "depth": depth,
            "k1": k1,
            "timeBudgetMs": req.time_budget_ms,
            "nEval": n_eval,
            "moveGenMs": round(mg_ms, 2),
            "evalMs": round(ev_ms, 2),
            "formatAndValidateMs": round(fm_ms, 2),
            "totalMs": round(total_ms, 2),
        })
        return resp, meta

    def handle_precompute_sync(self, raw_p: str) -> tuple[int, str]:
        with self._lock:
            if self._busy:
                return 503, "Busy"
            self._busy = True
        try:
            req = parse_precompute_pipe(raw_p)
            resp, meta = self.compute_sync(req)
            with self._lock:
                self._last_telemetry = meta
            return 200, resp
        except Exception as exc:  # noqa: BLE001
            err_text = f"Error: {exc}"
            with self._lock:
                self._last_telemetry = {"error": str(exc)}
            return 500, err_text
        finally:
            with self._lock:
                self._busy = False

    def kick_async(self, raw_p: str) -> tuple[int, str]:
        job = _AsyncJob()
        with self._lock:
            if self._busy:
                return 503, "Busy"
            self._busy = True
            self._active_job = job

        def _worker() -> None:
            try:
                req = parse_precompute_pipe(raw_p)
                resp, meta = self.compute_sync(req)
                job.status = 200
                job.body = resp
                with self._lock:
                    self._last_telemetry = meta
                    self._busy = False
                job.done.set()
                print(
                    f"[compute] total={meta['totalMs']:.1f}ms (mg={meta['moveGenMs']:.1f} "
                    f"eval={meta['evalMs']:.1f} fmt={meta['formatAndValidateMs']:.1f}) "
                    f"p={meta['piece']} L={meta['level']} rt={meta['rt']} das={meta['dasCharge']} "
                    f"tier={meta['depth']}p/k1={meta['k1']} phi={meta.get('numAdjStates', 0)} "
                    f"val={meta.get('chosenValTeq', 0)}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                err_text = f"Error: {exc}"
                job.status = 500
                job.body = err_text
                with self._lock:
                    self._last_telemetry = {"error": str(exc)}
                    self._busy = False
                job.done.set()
                print(f"[error] {err_text}", file=sys.stderr, flush=True)

        try:
            th = threading.Thread(target=_worker, daemon=True)
            th.start()
        except Exception as exc:  # noqa: BLE001
            job.status = 500
            job.body = f"Error: failed to spawn worker: {exc}"
            with self._lock:
                self._busy = False
            job.done.set()
            return 500, job.body
        return 200, "Request accepted."

    def wait_async_result(self) -> tuple[int, str]:
        with self._lock:
            job = self._active_job
        if job is None:
            return 404, "No previous async request has been made"
        if not job.done.wait(timeout=self.cfg.result_wait_timeout_sec):
            return 504, "Still calculating"
        return job.status, job.body

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "checkpoint": str(self.agent.ckpt_path),
                "deltaDasCheckpoint": self.agent.delta_das_path,
                "inputSpeed": self.agent.input_speed,
                "isDasModel": self.agent.is_das_model,
                "valueMode": self.agent.value_mode,
                "stationary": self.agent.stationary,
                "device": str(self.device),
                "maxBatch": self.cfg.max_batch,
                "nnbDepth": self.cfg.nnb_depth,
                "nnbK1": self.cfg.nnb_k1,
                "rtDepth": self.cfg.rt_depth,
                "rtK1": self.cfg.rt_k1,
                "ply2Mode": self.cfg.ply2_mode,
                "tieBreakEps": self.cfg.tie_break_eps,
                "busy": self._busy,
                "lastMove": dict(self._last_telemetry),
            }


def make_handler(engine: NnLiveEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_text(self, status: int, body: str, content_type: str = "text/plain") -> None:
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _extract_p(self, qs: dict[str, list[str]]) -> str | None:
            if "p" not in qs or not qs["p"]:
                self._send_text(400, "Error: missing p parameter")
                return None
            return qs["p"][0]

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query, keep_blank_values=True)

            if path == "/ping":
                self._send_text(200, "pong")
                return
            if path == "/status":
                self._send_text(200, json.dumps(engine.status_dict(), indent=2), "application/json")
                return
            if path == "/precompute":
                raw_p = self._extract_p(qs)
                if raw_p is None:
                    return
                status, body = engine.kick_async(raw_p)
                self._send_text(status, body)
                return
            if path == "/async-result":
                status, body = engine.wait_async_result()
                self._send_text(status, body)
                return
            if path == "/precompute-sync":
                raw_p = self._extract_p(qs)
                if raw_p is None:
                    return
                status, body = engine.handle_precompute_sync(raw_p)
                self._send_text(status, body)
                return
            self._send_text(200, f"Unknown request type. Received: {path}")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Live FCEUX HTTP server for PyTorch NN agents")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="JSON config path")
    parser.add_argument("--port", type=int, default=None, help="Optional port override")
    args = parser.parse_args()

    cfg = load_config(args.config.expanduser().resolve())
    if args.port is not None:
        cfg = ServerConfig(**{**cfg.__dict__, "port": args.port})

    engine = NnLiveEngine(cfg)
    server = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(engine))
    print(
        f"[nn_live_server] listening on http://{cfg.host}:{cfg.port} "
        f"| model={engine.agent.ckpt_path.name} ({engine.agent.input_speed}) "
        f"| device={engine.device} max_batch={cfg.max_batch} "
        f"| NNB={cfg.nnb_depth}p(k1={cfg.nnb_k1}) RT={cfg.rt_depth}p(k1={cfg.rt_k1}, ply2={cfg.ply2_mode})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[nn_live_server] shutting down", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
