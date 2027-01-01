#!/usr/bin/env python3
"""General batched N-ply runtime expectimax search (Full 2-ply, Pruned 3-ply, Pruned 4-ply).

Built on C++ `tr_expand_boards_all7_ex2` / `tr_expand_boards_all7_das`, `tr_dedup_boards` /
`tr_dedup_boards_das`, and `tr_env_reduce_2ply` with bit-exact `(rows[20], lines, level[, das])`
deduplication before MPS inference.
"""

from __future__ import annotations

import ctypes
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

import train_pilot as tp


def bind_deep_search_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Binds N-ply board expansion and deduplication C++ functions onto an env library."""
    if getattr(lib, "_deep_search_bound", False):
        return lib
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.tr_expand_boards_all7_ex.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_i32_p,
        c_u16_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
        c_f32_p,
        c_u8_p,
        c_u8_p,
    ]
    lib.tr_expand_boards_all7_ex.restype = ctypes.c_int

    lib.tr_expand_boards_all7.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_i32_p,
        c_u16_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
        c_f32_p,
        c_u8_p,
        c_u8_p,
    ]
    lib.tr_expand_boards_all7.restype = ctypes.c_int

    lib.tr_expand_boards_all7_ex2.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_i32_p,
        c_u16_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
        c_f32_p,
        c_u8_p,
        c_u8_p,
    ]
    lib.tr_expand_boards_all7_ex2.restype = ctypes.c_int

    lib.tr_expand_boards_all7_das.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
        c_u8_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_i32_p,
        c_u16_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
        c_f32_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
    ]
    lib.tr_expand_boards_all7_das.restype = ctypes.c_int

    lib.tr_expand_boards_all7_rt18.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
        c_u8_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_i32_p,
        c_u16_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
        c_f32_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
        c_u16_p,
        c_i32_p,
    ]
    lib.tr_expand_boards_all7_rt18.restype = ctypes.c_int

    lib.tr_reduce_rt18_slots.argtypes = [
        ctypes.c_int,
        c_u8_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        c_i32_p,
        c_f32_p,
        c_u8_p,
        c_u8_p,
        c_u8_p,
        c_f32_p,
        ctypes.c_int,
        c_i32_p,
        ctypes.c_int,
        c_i32_p,
        c_u16_p,
        c_f32_p,
    ]
    lib.tr_reduce_rt18_slots.restype = ctypes.c_int
    lib._deep_search_bound = True  # type: ignore[attr-defined]
    return lib


@dataclass(frozen=True)
class DeepSearchConfig:
    """Configuration for batched runtime N-ply expectimax search.

    - depth: 1, 2, 3, or 4.
    - k1: ply-1 candidates kept after 1-ply NN (<= 0 means ALL legal ply-1 moves, i.e., full 2-ply).
    - k1_deep: for depth >= 3, contenders kept after exact 2-ply Q2 ranking (<= 0 means keep all k1).
    - k2: for depth >= 3, top ply-2 moves kept per (ply1_contender, p1) slot (<= 0 means all).
    - k3: for depth >= 4, top ply-3 moves kept per (ply2_kept, p2) slot (<= 0 means all).
    - dedup: exact bit-identical (rows, lines, level[, das]) dedup before MPS inference.
    """

    name: str
    depth: int = 2
    k1: int = 0
    k1_deep: int = 0
    k2: int = 1
    k3: int = 1
    dedup: bool = True
    max_parents_chunk: int = 768
    ply2_mode: str = "rt18"

    def validate(self) -> None:
        if self.depth not in (1, 2, 3, 4):
            raise ValueError(f"depth must be 1..4, got {self.depth}")
        if self.depth >= 3 and self.k1_deep == 1:
            raise ValueError("k1_deep == 1 is degenerate (cannot compare contenders); use 0 or >= 2")
        if self.k1 == 1 and self.depth >= 2:
            raise ValueError("k1 == 1 is degenerate for depth >= 2; use 0 (all) or >= 2")
        if self.max_parents_chunk <= 0:
            raise ValueError("max_parents_chunk must be > 0")
        if self.ply2_mode not in ("rt18", "nnb"):
            raise ValueError(f"ply2_mode must be 'rt18' or 'nnb', got {self.ply2_mode!r}")


class SearchStats:
    """Tracks raw vs deduplicated MPS board evaluations and deep-trigger rates."""

    def __init__(self) -> None:
        self.raw_boards_eval = 0
        self.uniq_boards_eval = 0
        self.moves_total = 0
        self.deep_moves_triggered = 0
        self.ply_raw = [0, 0, 0, 0]
        self.ply_uniq = [0, 0, 0, 0]

    def record(self, ply_idx: int, raw_n: int, uniq_n: int) -> None:
        self.raw_boards_eval += raw_n
        self.uniq_boards_eval += uniq_n
        if 0 <= ply_idx < 4:
            self.ply_raw[ply_idx] += raw_n
            self.ply_uniq[ply_idx] += uniq_n

    @property
    def dedup_ratio(self) -> float:
        return float(self.raw_boards_eval / max(1, self.uniq_boards_eval))


def _expand_boards_all7_impl(
    lib: ctypes.CDLL,
    rows: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    das: np.ndarray | None,
    *,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    base_lines: int = 0,
    input_speed: str = "10hz",
    stationary: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
]:
    """Shared C++ all-7 board expansion helper for periodic (das=None) and DAS+QT modes."""
    if stationary and int(base_lines) != 0:
        raise ValueError(f"stationary=True requires base_lines=0, got {base_lines}")
    tp.validate_base_lines(int(start_level), bool(fixed_level), int(base_lines))
    if input_speed not in tp.INPUT_SPEED_TO_CODE:
        raise ValueError(f"Unsupported input_speed={input_speed!r}")
    if input_speed == "das_qt" and das is None:
        raise ValueError("input_speed='das_qt' requires explicit parent das array (use _expand_boards_all7_das_np)")
    if lines.ndim != 1:
        raise ValueError(f"lines must be 1D, got shape {lines.shape}")
    num_p = int(lines.shape[0])
    if rows.ndim != 2 or rows.shape != (num_p, tp.BOARD_ROWS):
        raise ValueError(f"rows shape {rows.shape} != ({num_p}, {tp.BOARD_ROWS})")
    if level.shape != (num_p,):
        raise ValueError(f"level shape {level.shape} != ({num_p},)")
    das_c: np.ndarray | None = None
    if das is not None:
        das_c = tp.checked_int_array(das, np.uint8, "das")
        if das_c.shape != (num_p,):
            raise ValueError(f"das shape {das_c.shape} != ({num_p},)")
        if num_p > 0 and int(das_c.max()) > tp.DAS_MAX_CHARGE:
            raise ValueError(f"das max={int(das_c.max())} exceeds {tp.DAS_MAX_CHARGE}")
    slot_off = np.empty(num_p * tp.NUM_PIECES + 1, dtype=np.int32)
    if num_p == 0:
        slot_off[0] = 0
        return (
            slot_off,
            np.empty((0, tp.BOARD_ROWS), dtype=np.uint16),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint8) if das_c is not None else None,
        )

    rows_c = np.ascontiguousarray(rows, dtype=np.uint16)
    lines_c = np.ascontiguousarray(lines, dtype=np.int32)
    level_c = np.ascontiguousarray(level, dtype=np.int32)
    max_out = num_p * tp.NUM_PIECES * tp.MAX_PLACEMENTS
    fn_name = "tr_expand_boards_all7_das" if das_c is not None else "tr_expand_boards_all7_ex2"
    if max_out > 0x7FFFFFFF:
        raise ValueError(f"{fn_name} max_out={max_out} exceeds int32 max (chunk parents smaller)")

    out_rows = np.empty((max_out, tp.BOARD_ROWS), dtype=np.uint16)
    out_piece = np.empty(max_out, dtype=np.uint8)
    out_lines = np.empty(max_out, dtype=np.int32)
    out_level = np.empty(max_out, dtype=np.int32)
    out_reward = np.empty(max_out, dtype=np.float32)
    out_term = np.empty(max_out, dtype=np.uint8)
    out_hit = np.empty(max_out, dtype=np.uint8)

    if das_c is not None:
        out_das = np.empty(max_out, dtype=np.uint8)
        n_out = int(
            lib.tr_expand_boards_all7_das(
                num_p,
                rows_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                lines_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                level_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                das_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(max_lines),
                int(start_level),
                1 if fixed_level else 0,
                int(base_lines),
                tp.INPUT_SPEED_TO_CODE[input_speed],
                0 if stationary else 1,
                int(max_out),
                slot_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out_piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_term.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_das.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        )
    else:
        out_das = None
        n_out = int(
            lib.tr_expand_boards_all7_ex2(
                num_p,
                rows_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                lines_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                level_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(max_lines),
                int(start_level),
                1 if fixed_level else 0,
                int(base_lines),
                tp.INPUT_SPEED_TO_CODE[input_speed],
                0 if stationary else 1,
                int(max_out),
                slot_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out_piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_term.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        )
    if n_out < 0:
        raise RuntimeError(
            f"{fn_name} failed (num_p={num_p}, max_out={max_out}, "
            f"base_lines={base_lines}, input_speed={input_speed}, stationary={stationary})"
        )
    return (
        slot_off,
        out_rows[:n_out],
        out_piece[:n_out],
        out_lines[:n_out],
        out_level[:n_out],
        out_reward[:n_out],
        out_term[:n_out],
        out_hit[:n_out],
        out_das[:n_out] if out_das is not None else None,
    )


@dataclass(slots=True)
class Rt18ExpandResult:
    """CSR expansion result from `tr_expand_boards_all7_rt18`."""

    cand_offsets: np.ndarray
    rows: np.ndarray
    piece: np.ndarray
    lines: np.ndarray
    level: np.ndarray
    reward: np.ndarray
    terminal: np.ndarray
    hit_cap: np.ndarray
    das: np.ndarray
    dead_mask: np.ndarray
    plan_offsets: np.ndarray
    edge_offsets: np.ndarray
    edge_cands: np.ndarray


def _zero_spawn_dead_v7(rows_u16: np.ndarray, v7: np.ndarray) -> np.ndarray:
    """Zeroes entries `(i, p)` where piece `p` collides at spawn on `rows_u16[i]`."""
    if rows_u16.shape[0] == 0:
        return v7
    spawn_alive = (
        ((rows_u16[:, 0:1] & tp.NES_SPAWN_ROW0_MASK[None, :]) == 0)
        & ((rows_u16[:, 1:2] & tp.NES_SPAWN_ROW1_MASK[None, :]) == 0)
    )
    return np.where(spawn_alive, v7, np.float32(0.0))


class _Rt18ExpandWorkspace:
    """Reusable high-water NumPy buffers for `tr_expand_boards_all7_rt18` to avoid per-chunk mmap churn."""

    def __init__(self) -> None:
        self.cap_cands = 0
        self.cap_plans = 0
        self.cap_edges = 0
        self.rows = np.empty((0, tp.BOARD_ROWS), dtype=np.uint16)
        self.piece = np.empty(0, dtype=np.uint8)
        self.lines = np.empty(0, dtype=np.int32)
        self.level = np.empty(0, dtype=np.int32)
        self.reward = np.empty(0, dtype=np.float32)
        self.term = np.empty(0, dtype=np.uint8)
        self.hit = np.empty(0, dtype=np.uint8)
        self.das = np.empty(0, dtype=np.uint8)
        self.dmask = np.empty(0, dtype=np.uint8)
        self.edge_off = np.empty(1, dtype=np.int32)
        self.edge_cands = np.empty(0, dtype=np.uint16)

    def ensure(self, need_cands: int, need_plans: int, need_edges: int) -> None:
        if need_cands > 0x7FFFFFFF or need_plans > 0x7FFFFFFF or need_edges > 0x7FFFFFFF:
            raise ValueError(
                f"tr_expand_boards_all7_rt18 buffer cap exceeds int32 "
                f"(cands={need_cands}, plans={need_plans}, edges={need_edges})"
            )
        if need_cands > self.cap_cands:
            self.cap_cands = need_cands
            self.rows = np.empty((need_cands, tp.BOARD_ROWS), dtype=np.uint16)
            self.piece = np.empty(need_cands, dtype=np.uint8)
            self.lines = np.empty(need_cands, dtype=np.int32)
            self.level = np.empty(need_cands, dtype=np.int32)
            self.reward = np.empty(need_cands, dtype=np.float32)
            self.term = np.empty(need_cands, dtype=np.uint8)
            self.hit = np.empty(need_cands, dtype=np.uint8)
            self.das = np.empty(need_cands, dtype=np.uint8)
            self.dmask = np.empty(need_cands, dtype=np.uint8)
        if need_plans > self.cap_plans:
            self.cap_plans = need_plans
            self.edge_off = np.empty(need_plans + 1, dtype=np.int32)
        if need_edges > self.cap_edges:
            self.cap_edges = need_edges
            self.edge_cands = np.empty(need_edges, dtype=np.uint16)


_RT18_EXPAND_WS = _Rt18ExpandWorkspace()


def _expand_boards_all7_rt18_np(
    lib: ctypes.CDLL,
    rows: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    das: np.ndarray,
    *,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    base_lines: int = 0,
    stationary: bool = False,
) -> Rt18ExpandResult:
    """Expands all 7 next pieces under exact `das_qt_rt18` physics with persistent high-water buffers.

    Note: returned `Rt18ExpandResult` array views (all fields except `cand_offsets` and
    `plan_offsets`) alias the module-global `_RT18_EXPAND_WS` workspace and are overwritten on the
    next call; callers must consume or copy them before invoking this helper again (not re-entrant).
    """
    bind_deep_search_lib(lib)
    if stationary and int(base_lines) != 0:
        raise ValueError(f"stationary=True requires base_lines=0, got {base_lines}")
    tp.validate_base_lines(int(start_level), bool(fixed_level), int(base_lines))
    if lines.ndim != 1:
        raise ValueError(f"lines must be 1D, got shape {lines.shape}")
    num_p = int(lines.shape[0])
    if rows.ndim != 2 or rows.shape != (num_p, tp.BOARD_ROWS):
        raise ValueError(f"rows shape {rows.shape} != ({num_p}, {tp.BOARD_ROWS})")
    if level.shape != (num_p,):
        raise ValueError(f"level shape {level.shape} != ({num_p},)")
    das_c = tp.checked_int_array(das, np.uint8, "das")
    if das_c.shape != (num_p,):
        raise ValueError(f"das shape {das_c.shape} != ({num_p},)")
    if num_p > 0 and int(das_c.max()) > tp.DAS_MAX_CHARGE:
        raise ValueError(f"das max={int(das_c.max())} exceeds {tp.DAS_MAX_CHARGE}")
    num_slots = num_p * tp.NUM_PIECES
    cand_off = np.empty(num_slots + 1, dtype=np.int32)
    plan_off = np.empty(num_slots + 1, dtype=np.int32)
    if num_p == 0:
        cand_off[0] = 0
        plan_off[0] = 0
        return Rt18ExpandResult(
            cand_offsets=cand_off,
            rows=np.empty((0, tp.BOARD_ROWS), dtype=np.uint16),
            piece=np.empty(0, dtype=np.uint8),
            lines=np.empty(0, dtype=np.int32),
            level=np.empty(0, dtype=np.int32),
            reward=np.empty(0, dtype=np.float32),
            terminal=np.empty(0, dtype=np.uint8),
            hit_cap=np.empty(0, dtype=np.uint8),
            das=np.empty(0, dtype=np.uint8),
            dead_mask=np.empty(0, dtype=np.uint8),
            plan_offsets=plan_off,
            edge_offsets=np.zeros(1, dtype=np.int32),
            edge_cands=np.empty(0, dtype=np.uint16),
        )

    rows_c = np.ascontiguousarray(rows, dtype=np.uint16)
    lines_c = np.ascontiguousarray(lines, dtype=np.int32)
    level_c = np.ascontiguousarray(level, dtype=np.int32)
    totals = np.zeros(2, dtype=np.int32)

    ws = _RT18_EXPAND_WS
    max_cands = max(ws.cap_cands, 1024, num_slots * 192)
    max_plans = max(ws.cap_plans, 1024, num_slots * 128)
    max_edges = max(ws.cap_edges, 4096, num_slots * 2560)
    for _attempt in range(5):
        ws.ensure(max_cands, max_plans, max_edges)
        n_cands = int(
            lib.tr_expand_boards_all7_rt18(
                num_p,
                rows_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                lines_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                level_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                das_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(max_lines),
                int(start_level),
                1 if fixed_level else 0,
                int(base_lines),
                0 if stationary else 1,
                int(ws.cap_cands),
                int(ws.cap_plans),
                int(ws.cap_edges),
                cand_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ws.rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ws.piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ws.lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ws.level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ws.reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ws.term.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ws.hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ws.das.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ws.dmask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                plan_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ws.edge_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ws.edge_cands.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                totals.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        )
        if n_cands == -2:
            max_cands = ws.cap_cands * 2
            max_plans = ws.cap_plans * 2
            max_edges = ws.cap_edges * 2
            continue
        if n_cands < 0:
            raise RuntimeError(
                f"tr_expand_boards_all7_rt18 failed (rc={n_cands}, num_p={num_p}, "
                f"base_lines={base_lines}, stationary={stationary})"
            )
        n_plans = int(totals[0])
        n_edges = int(totals[1])
        return Rt18ExpandResult(
            cand_offsets=cand_off,
            rows=ws.rows[:n_cands],
            piece=ws.piece[:n_cands],
            lines=ws.lines[:n_cands],
            level=ws.level[:n_cands],
            reward=ws.reward[:n_cands],
            terminal=ws.term[:n_cands],
            hit_cap=ws.hit[:n_cands],
            das=ws.das[:n_cands],
            dead_mask=ws.dmask[:n_cands],
            plan_offsets=plan_off,
            edge_offsets=ws.edge_off[: n_plans + 1],
            edge_cands=ws.edge_cands[:n_edges],
        )
    raise RuntimeError(f"tr_expand_boards_all7_rt18 overflowed after retries (num_p={num_p})")


def dedup_boards_das_np(
    lib: ctypes.CDLL,
    rows: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    das: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicates `(rows, lines, level, das)` via C++ `tr_dedup_boards_das`."""
    bind_deep_search_lib(lib)
    if lines.ndim != 1:
        raise ValueError(f"dedup_boards_das_np lines must be 1D, got shape {lines.shape}")
    n = int(lines.shape[0])
    if rows.ndim != 2 or rows.shape != (n, tp.BOARD_ROWS):
        raise ValueError(f"dedup_boards_das_np rows shape {rows.shape} != ({n}, {tp.BOARD_ROWS})")
    if level.shape != (n,):
        raise ValueError(f"dedup_boards_das_np level shape {level.shape} != ({n},)")
    d_c = tp.checked_int_array(das, np.uint8, "dedup_boards_das_np.das")
    if d_c.shape != (n,):
        raise ValueError(f"dedup_boards_das_np das shape {d_c.shape} != ({n},)")
    if n == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    if int(d_c.max()) > tp.DAS_MAX_CHARGE:
        raise ValueError(f"dedup_boards_das_np das max={int(d_c.max())} exceeds {tp.DAS_MAX_CHARGE}")
    r_c = np.ascontiguousarray(rows, dtype=np.uint16)
    l_c = np.ascontiguousarray(lines, dtype=np.int32)
    lv_c = np.ascontiguousarray(level, dtype=np.int32)
    uniq_idx = np.empty(n, dtype=np.int32)
    inv_map = np.empty(n, dtype=np.int32)
    n_u = int(
        lib.tr_dedup_boards_das(
            n,
            r_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            l_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            lv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            d_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            uniq_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            inv_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    if n_u < 0:
        raise RuntimeError(f"tr_dedup_boards_das failed (n={n})")
    return uniq_idx[:n_u], inv_map


def _expand_and_eval_2ply_v7_rt18(
    lib: ctypes.CDLL,
    model: Any,
    fe: tp.BoardFeatureExtractor,
    par_rows: np.ndarray,
    par_lines: np.ndarray,
    par_level: np.ndarray,
    par_das: np.ndarray,
    *,
    ply2_mode: str,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    dedup: bool,
    max_parents_chunk: int,
    stats: SearchStats | None,
    base_lines: int,
    seam_eval: tp.SeamPayoutEvaluator | None,
    rem_horizon: int | None,
    stationary: bool,
    clip_v_max: float = 0.0,
    dead_out: dict[str, np.ndarray] | None = None,
    dead_max_collect: int = 0,
) -> np.ndarray:
    """Computes exact (num_parents, 7) ply-2 continuation values for `das_qt_rt18` parents.

    Deduplicates identical `(rows, lines, level, das)` parents before ply-2 expansion, then runs
    either `ply2_mode='rt18'` (exact RT-18 plans on ply 2) or `ply2_mode='nnb'` (fast NNB `das_qt`
    placement of `p_1` on ply 2). When `dead_out` is provided with `dead_max_collect > 0`, collects
    exact all-7-dead non-cap ply-2 leaves (`term == 1, hit_cap == 0`) via fair chunk water-filling.
    """
    if dead_max_collect < 0:
        raise ValueError(f"dead_max_collect must be >= 0, got {dead_max_collect}")
    if dead_out is not None:
        dead_out.clear()
    n_par = int(par_lines.shape[0])
    if n_par == 0:
        return np.empty((0, tp.NUM_PIECES), dtype=np.float32)
    if ply2_mode not in ("rt18", "nnb"):
        raise ValueError(f"ply2_mode must be 'rt18' or 'nnb', got {ply2_mode!r}")

    if dedup and n_par > 1:
        uniq_p, inv_p = dedup_boards_das_np(lib, par_rows, par_lines, par_level, par_das)
        u_rows = par_rows[uniq_p]
        u_lines = par_lines[uniq_p]
        u_level = par_level[uniq_p]
        u_das = par_das[uniq_p]
    else:
        inv_p = None
        u_rows, u_lines, u_level, u_das = par_rows, par_lines, par_level, par_das

    n_u = int(u_lines.shape[0])
    v7_u = np.zeros((n_u, tp.NUM_PIECES), dtype=np.float32)
    eff_chunk = max(1, int(max_parents_chunk))
    if ply2_mode == "rt18":
        # Cap RT-18 expansion chunks so CSR buffers stay compact on 16 GB MPS hosts.
        eff_chunk = min(eff_chunk, 128)
    slot_piece_pattern = np.arange(tp.NUM_PIECES, dtype=np.uint8)
    dead_collector = (
        tp.DeadLeafChunkCollector(dead_max_collect, store_das=True)
        if (dead_out is not None and dead_max_collect > 0)
        else None
    )

    for cs in range(0, n_u, eff_chunk):
        ce = min(n_u, cs + eff_chunk)
        cn = ce - cs
        if ply2_mode == "nnb":
            slot_off, r2, p2, l2, lv2, rw2, t2, hc2, d2 = _expand_boards_all7_das_np(
                lib,
                u_rows[cs:ce],
                u_lines[cs:ce],
                u_level[cs:ce],
                u_das[cs:ce],
                max_lines=max_lines,
                start_level=start_level,
                fixed_level=fixed_level,
                base_lines=base_lines,
                input_speed="das_qt",
                stationary=stationary,
            )
            if dead_collector is not None:
                dead_collector.add_chunk(r2, l2, lv2, t2, hc2, das=d2)
            q_child = eval_candidates_q_dedup(
                lib, model, fe,
                r2, p2, l2, lv2, rw2, t2, hc2,
                max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
                use_bf16=use_bf16, value_mode="next_piece", dedup=dedup, stats=stats, ply_idx=1,
                seam_eval=seam_eval, rem_horizon=rem_horizon, stationary=stationary, das=d2,
            )
            n_slots = cn * tp.NUM_PIECES
            starts = slot_off[:n_slots]
            ends = slot_off[1 : n_slots + 1]
            non_empty = np.flatnonzero(ends > starts)
            v7_c = np.zeros((cn, tp.NUM_PIECES), dtype=np.float32)
            if non_empty.size > 0 and q_child.size > 0:
                last_end = int(ends[non_empty[-1]])
                seg_max = np.maximum.reduceat(q_child[:last_end], starts[non_empty])
                seg_max = np.maximum(seg_max, np.float32(0.0))
                if clip_v_max > 0.0:
                    seg_max = np.minimum(seg_max, np.float32(clip_v_max))
                v7_c.reshape(-1)[non_empty] = seg_max.astype(np.float32, copy=False)
            v7_u[cs:ce] = v7_c
        else:
            exp2 = _expand_boards_all7_rt18_np(
                lib,
                u_rows[cs:ce],
                u_lines[cs:ce],
                u_level[cs:ce],
                u_das[cs:ce],
                max_lines=max_lines,
                start_level=start_level,
                fixed_level=fixed_level,
                base_lines=base_lines,
                stationary=stationary,
            )
            tot2 = int(exp2.rows.shape[0])
            if dead_collector is not None:
                dead_collector.add_chunk(exp2.rows, exp2.lines, exp2.level, exp2.terminal, exp2.hit_cap, das=exp2.das)
            v_all7_2 = np.zeros((tot2, tp.NUM_PIECES), dtype=np.float32)
            nt2 = np.flatnonzero(exp2.terminal == 0)
            if nt2.size > 0:
                all_nt2 = int(nt2.size) == tot2
                v_nt2, n_u2 = tp.infer_all7_values_dedup(
                    lib,
                    model,
                    fe,
                    exp2.rows if all_nt2 else exp2.rows[nt2],
                    exp2.lines if all_nt2 else exp2.lines[nt2],
                    exp2.level if all_nt2 else exp2.level[nt2],
                    0 if stationary else max_lines,
                    device,
                    max_batch,
                    use_bf16,
                    rem_horizon=0 if stationary else rem_horizon,
                    stationary=stationary,
                    das_u8=exp2.das if all_nt2 else exp2.das[nt2],
                    dedup=dedup,
                )
                if stats is not None:
                    stats.record(1, int(nt2.size), n_u2)
                # Match eval_candidates_q_dedup non-negative continuation clamp for monolithic HL-Gauss models.
                if all_nt2:
                    v_all7_2 = np.maximum(v_nt2, np.float32(0.0))
                else:
                    v_all7_2[nt2] = np.maximum(v_nt2, np.float32(0.0))
            if seam_eval is not None:
                cap2 = np.flatnonzero(exp2.hit_cap == 1)
                if cap2.size > 0:
                    s_vals = seam_eval.eval_handoffs(
                        exp2.rows[cap2], exp2.piece[cap2], exp2.lines[cap2],
                        max_lines, score_unit, das_u8=exp2.das[cap2],
                    )
                    v_all7_2[cap2, :] = s_vals[:, None]
            n_slots = cn * tp.NUM_PIECES
            slot_pieces = np.tile(slot_piece_pattern, cn)
            out_slot_v = np.empty(n_slots, dtype=np.float32)
            v_all7_2_c = np.ascontiguousarray(v_all7_2, dtype=np.float32)
            rc = int(
                lib.tr_reduce_rt18_slots(
                    n_slots,
                    slot_pieces.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.c_float(float(score_unit)),
                    ctypes.c_float(float(clip_v_max)),
                    tot2,
                    exp2.cand_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    exp2.reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    exp2.terminal.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    exp2.hit_cap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    exp2.dead_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    v_all7_2_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    int(exp2.plan_offsets[-1]),
                    exp2.plan_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    int(exp2.edge_offsets[-1]),
                    exp2.edge_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    exp2.edge_cands.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    out_slot_v.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
            )
            if rc != 0:
                raise RuntimeError(f"tr_reduce_rt18_slots failed (rc={rc}, n_slots={n_slots}, tot2={tot2})")
            v7_u[cs:ce] = out_slot_v.reshape(cn, tp.NUM_PIECES)

    if dead_collector is not None and dead_out is not None:
        dead_collector.finalize(dead_out)

    return v7_u[inv_p] if inv_p is not None else v7_u


def compute_rt18_deep_plan_q_values(
    lib: ctypes.CDLL,
    env: tp.CppBatchEnv,
    total: int,
    model: Any,
    fe: tp.BoardFeatureExtractor,
    cfg: DeepSearchConfig,
    *,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    stats: SearchStats | None = None,
    base_lines: int | None = None,
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    rem_horizon: int | None = None,
    stationary: bool | None = None,
    clip_v_max: float = 0.0,
    details_out: dict[str, Any] | None = None,
    include_v1_in_details: bool = True,
    dead_out: dict[str, np.ndarray] | None = None,
    dead_max_collect: int = 0,
    active_games_mask: np.ndarray | None = None,
) -> int:
    """Computes 1-ply or exact 2-ply pre-RT plan Q-values for `das_qt_rt18` into `env.plan_q`.

    When `cfg.depth == 2`:
      - `cfg.k1 <= 0`: expands ALL non-terminal ply-1 locks (exact unpruned 2-ply).
      - `cfg.k1 > 0`: ranks ply-1 locks by min-regret across all 7 next pieces
        `max_p (Q_1ply(c, p) - best_Q_1ply(g, p))` so piece-specialist locks (`c_S`, `c_Z`) survive,
        and unions in the 7 optimal edges of the 1-ply top plan so at least one full pre-RT plan is
        always finite across all 7 pieces. Pruned non-terminal locks are masked out via
        `cand_valid_mask` (plans without valid edges receive `-1e9`).

    Optional output dicts (always cleared on entry):
      - `details_out`: populated with `v7_1ply` (`None` when `depth == 2` and `include_v1_in_details=False`),
        `v7_2ply`, `seam_payout`, and `kept_cands` (skipped when `total == 0`).
      - `dead_out`: when provided with `dead_max_collect > 0` (`depth == 2` required), populated with
        fairly water-filled all-7-dead non-cap ply-2 leaves (`rows`, `lines`, `level`, `das`).
    """
    bind_deep_search_lib(lib)
    cfg.validate()
    if not env.is_rt18:
        raise ValueError("compute_rt18_deep_plan_q_values requires input_speed='das_qt_rt18'")
    if cfg.depth not in (1, 2):
        raise ValueError(f"das_qt_rt18 deep search supports depth 1 or 2, got depth={cfg.depth}")
    if dead_max_collect < 0:
        raise ValueError(f"dead_max_collect must be >= 0, got {dead_max_collect}")
    if dead_out is not None and dead_max_collect > 0 and cfg.depth == 1:
        raise ValueError("dead_out with dead_max_collect > 0 requires cfg.depth == 2")
    if dead_out is not None:
        dead_out.clear()
    if details_out is not None:
        details_out.clear()
    eff_base_lines = int(env.base_lines) if base_lines is None else int(base_lines)
    if eff_base_lines != int(env.base_lines):
        raise ValueError(
            f"compute_rt18_deep_plan_q_values base_lines={eff_base_lines} != env.base_lines={env.base_lines}"
        )
    eff_stationary = bool(env.stationary) if stationary is None else bool(stationary)
    if eff_stationary != bool(env.stationary):
        raise ValueError(
            f"compute_rt18_deep_plan_q_values stationary={eff_stationary} != env.stationary={env.stationary}"
        )
    if not tp.model_accepts_das_input(model):
        raise ValueError(
            f"compute_rt18_deep_plan_q_values requires DAS-accepting model, got {tp.describe_model_das_mode(model)}"
        )
    if seam_eval is not None:
        if not seam_eval.is_compatible_input_speed(env.input_speed) or seam_eval.use_das_globals != env.use_das:
            raise ValueError(
                f"compute_rt18_deep_plan_q_values seam mismatch: env=({env.input_speed}, das={env.use_das}) "
                f"vs seam=({seam_eval.input_speed}, das={seam_eval.use_das_globals})"
            )
    if total == 0:
        return 0

    counts = env.offsets[1:] - env.offsets[:-1]
    if active_games_mask is not None:
        am = np.asarray(active_games_mask, dtype=bool)
        if am.shape != (env.num_games,):
            raise ValueError(f"active_games_mask shape {am.shape} != ({env.num_games},)")
        act_games = np.flatnonzero(am & (counts >= 1))
        multi_games = np.flatnonzero(am & (counts >= 2))
        cand_active_mask = np.repeat(am, counts)
    else:
        act_games = np.flatnonzero(counts >= 1)
        multi_games = np.flatnonzero(counts >= 2)
        cand_active_mask = None
    if stats is not None:
        stats.moves_total += int(multi_games.size)

    term1 = env.terminal[:total]
    hit1 = env.hit_line_cap[:total]
    r1_teq = env.reward[:total] * np.float32(1.0 / score_unit)
    seam_payout_all = np.zeros(total, dtype=np.float32)
    cap1 = np.empty(0, dtype=np.int64)
    if seam_eval is not None:
        cap1_m = hit1 == 1
        if cand_active_mask is not None:
            cap1_m = cap1_m & cand_active_mask
        cap1 = np.flatnonzero(cap1_m)
        if cap1.size > 0:
            seam_payout_all[cap1] = seam_eval.eval_handoffs(
                env.rows[cap1], env.piece[cap1], env.lines[cap1],
                max_lines, score_unit, das_u8=env.das[cap1],
            )

    def _fill_seam(v_arr: np.ndarray) -> None:
        if seam_eval is not None and cap1.size > 0:
            v_arr[cap1, :] = seam_payout_all[cap1, None]

    def _eval_ply1_v7() -> np.ndarray:
        v1 = np.zeros((total, tp.NUM_PIECES), dtype=np.float32)
        nt1_m = term1 == 0
        if cand_active_mask is not None:
            nt1_m = nt1_m & cand_active_mask
        nt1 = np.flatnonzero(nt1_m)
        if nt1.size > 0:
            v1_nt, n_u1 = tp.infer_all7_values_dedup(
                lib, model, fe,
                env.rows[nt1], env.lines[nt1], env.level[nt1],
                0 if eff_stationary else max_lines, device, max_batch, use_bf16,
                rem_horizon=0 if eff_stationary else rem_horizon, stationary=eff_stationary,
                das_u8=env.das[nt1], dedup=cfg.dedup,
            )
            if stats is not None:
                stats.record(0, int(nt1.size), n_u1)
            v1[nt1] = _zero_spawn_dead_v7(env.rows[nt1], np.maximum(v1_nt, np.float32(0.0)))
        _fill_seam(v1)
        return v1

    if cfg.depth == 1 or (multi_games.size == 0 and details_out is None):
        v1 = _eval_ply1_v7()
        total_plans = env.score_rt_plans(v1, score_unit, use_train_reward=False)
        if details_out is not None:
            details_out.clear()
            details_out["v7_1ply"] = v1
            details_out["v7_2ply"] = v1
            details_out["seam_payout"] = seam_payout_all
            details_out["kept_cands"] = [
                (int(g), np.arange(int(env.offsets[g]), int(env.offsets[g + 1]), dtype=np.int32))
                for g in act_games
            ]
        return total_plans

    if stats is not None:
        stats.deep_moves_triggered += int(multi_games.size)

    def _eval_2ply(idx_arr: np.ndarray) -> np.ndarray:
        return _expand_and_eval_2ply_v7_rt18(
            lib, model, fe,
            env.rows[idx_arr], env.lines[idx_arr], env.level[idx_arr], env.das[idx_arr],
            ply2_mode=cfg.ply2_mode,
            max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
            score_unit=score_unit, device=device, max_batch=max_batch, use_bf16=use_bf16,
            dedup=cfg.dedup, max_parents_chunk=cfg.max_parents_chunk, stats=stats,
            base_lines=eff_base_lines, seam_eval=seam_eval, rem_horizon=rem_horizon,
            stationary=eff_stationary, clip_v_max=clip_v_max,
            dead_out=dead_out, dead_max_collect=dead_max_collect,
        )

    v1_for_details: np.ndarray | None = None
    kept_cands_per_game: list[tuple[int, np.ndarray]] = []
    if cfg.k1 <= 0:
        # Full unpruned 2-ply: expand every non-terminal ply-1 candidate across all 7 next pieces.
        if details_out is not None and include_v1_in_details:
            v1_for_details = _eval_ply1_v7()
        nt_m = term1 == 0
        if cand_active_mask is not None:
            nt_m = nt_m & cand_active_mask
        nt_idx = np.flatnonzero(nt_m)
        v7_2 = np.zeros((total, tp.NUM_PIECES), dtype=np.float32)
        if nt_idx.size > 0:
            v7_2[nt_idx] = _eval_2ply(nt_idx)
        _fill_seam(v7_2)
        for g in act_games:
            kept_cands_per_game.append(
                (int(g), np.arange(int(env.offsets[g]), int(env.offsets[g + 1]), dtype=np.int32))
            )
        total_plans = env.score_rt_plans(v7_2, score_unit, use_train_reward=False)
    else:
        # Pruned 2-ply: 1-ply screening + min-regret per-piece lock selection + top-1 plan edge union.
        v1 = _eval_ply1_v7()
        v1_for_details = v1
        env.score_rt_plans(v1, score_unit, use_train_reward=False)
        assert env.plan_offsets is not None and env.plan_q is not None
        best_p1 = np.zeros(env.num_games, dtype=np.int32)
        for g in act_games:
            gi = int(g)
            p0, p1 = int(env.plan_offsets[gi]), int(env.plan_offsets[gi + 1])
            if p1 > p0:
                best_p1[gi] = int(np.argmax(env.plan_q[p0:p1]))
        top_plan_cands = env.get_rt_plan_best_cands(best_p1)

        # Mark inactive games' candidates valid (unused by caller) and active games' kept candidates valid.
        cand_valid_mask = np.ones(total, dtype=np.uint8)
        nt_keep_list: list[np.ndarray] = []
        for g in act_games:
            gi = int(g)
            st, en = int(env.offsets[gi]), int(env.offsets[gi + 1])
            cnt = en - st
            if cnt <= cfg.k1:
                cands = np.arange(st, en, dtype=np.int32)
            else:
                q1_c = r1_teq[st:en, None] + v1[st:en]  # (cnt, 7) with spawn-dead entries already zeroed
                best_per_p = q1_c.max(axis=0, keepdims=True)
                score_keep = (q1_c - best_per_p).max(axis=1)  # min-regret across all 7 pieces
                rel = np.argpartition(score_keep, -cfg.k1)[-cfg.k1:]
                keep_mask = np.zeros(cnt, dtype=bool)
                keep_mask[rel] = True
                # Always keep every optimal edge of the 1-ply best plan + all terminal locks (0 ply-2 cost).
                for np_i in range(tp.NUM_PIECES):
                    lc = int(top_plan_cands[gi, np_i])
                    if 0 <= lc < cnt:
                        keep_mask[lc] = True
                keep_mask |= term1[st:en] == 1
                cands = (st + np.flatnonzero(keep_mask)).astype(np.int32)
                cand_valid_mask[st:en] = keep_mask.astype(np.uint8)
            kept_cands_per_game.append((gi, cands))
            nt_sub = cands[term1[cands] == 0]
            if nt_sub.size > 0:
                nt_keep_list.append(nt_sub)

        nt_keep = np.concatenate(nt_keep_list, axis=0) if nt_keep_list else np.empty(0, dtype=np.int32)
        v7_2 = np.zeros((total, tp.NUM_PIECES), dtype=np.float32)
        if nt_keep.size > 0:
            v7_2[nt_keep] = _eval_2ply(nt_keep)
        _fill_seam(v7_2)
        total_plans = env.score_rt_plans(
            v7_2, score_unit, use_train_reward=False, cand_valid_mask=cand_valid_mask
        )

    if details_out is not None:
        details_out.clear()
        details_out["v7_1ply"] = v1_for_details if include_v1_in_details else None
        details_out["v7_2ply"] = v7_2
        details_out["seam_payout"] = seam_payout_all
        details_out["kept_cands"] = kept_cands_per_game
    return total_plans


def pack_rt18_siblings(
    env: tp.CppBatchEnv,
    total: int,
    v7_2: np.ndarray,
    seam_payout: np.ndarray,
    kept_cands: list[tuple[int, np.ndarray]],
    k_pad: int,
    inv_unit: np.float32,
    *,
    has_seam: bool,
    v_max: float,
    collect_v7: bool,
    chosen_cand_local: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Packs top-`k_pad` RT-18 2-ply siblings per multi-candidate decision into `SibDiffReplayBuffer` format.

    Ranks candidates within each decision by expected 2-ply Q (`imm + E_{p1|p0}[V_2ply]`), keeps
    top `k_pad` (retaining `chosen_cand_local[g]` in the last slot when it falls outside top `k_pad`),
    and real-board-pads shorter decisions with the best sibling (matching `_pack_triggered_siblings`).
    """
    if not env.is_rt18:
        raise ValueError("pack_rt18_siblings requires input_speed='das_qt_rt18'")
    if k_pad < 2:
        raise ValueError(f"pack_rt18_siblings requires k_pad >= 2, got {k_pad}")
    valid_games = [(int(g), cands) for (g, cands) in kept_cands if int(cands.size) >= 2]
    m = len(valid_games)
    if m == 0:
        return {}

    rows = np.empty((m, k_pad, tp.BOARD_ROWS), dtype=np.uint16)
    lines = np.empty((m, k_pad), dtype=np.int32)
    level = np.empty((m, k_pad), dtype=np.int32)
    das = np.empty((m, k_pad), dtype=np.uint8)
    q2 = np.empty((m, k_pad), dtype=np.float32)
    imm = np.empty((m, k_pad), dtype=np.float32)
    term = np.zeros((m, k_pad), dtype=np.float32)
    seam_out = np.zeros((m, k_pad), dtype=np.float32)
    dead_tie = np.zeros((m, k_pad), dtype=np.float32)
    valid_mask = np.zeros((m, k_pad), dtype=np.float32)
    best_j = np.zeros(m, dtype=np.int64)
    prev_piece = np.empty(m, dtype=np.uint8)
    v7_pack = np.zeros((m, k_pad, tp.NUM_PIECES), dtype=np.float32) if collect_v7 else None
    v7_mask = np.zeros((m, k_pad), dtype=np.float32) if collect_v7 else None

    env_rows = env.rows
    env_lines = env.lines
    env_level = env.level
    env_das = env.das
    env_piece = env.piece
    r1_all = env.reward[:total] * inv_unit
    term1_all = env.terminal[:total]
    hit1_all = env.hit_line_cap[:total]
    v_max_f = np.float32(v_max)

    for i, (g, cands) in enumerate(valid_games):
        prev_p = int(env_piece[cands[0]])
        prev_piece[i] = np.uint8(prev_p)
        trans_p = tp.NES_TRANSITION_PROB[prev_p]
        c_term = term1_all[cands]
        c_hit = hit1_all[cands]
        c_imm = r1_all[cands]
        v7_c = np.where(c_term[:, None] == 0, np.clip(v7_2[cands], np.float32(0.0), v_max_f), np.float32(0.0))
        v_exp = (v7_c * trans_p[None, :]).sum(axis=1)
        seam_c = seam_payout[cands] if has_seam else np.float32(0.0)
        term_q = c_imm + np.where(c_hit == 1, seam_c, np.float32(tp.DEAD_SPAWN_TIEBREAK))
        q2_c = np.where(c_term == 0, c_imm + v_exp, term_q).astype(np.float32)

        order = np.argsort(-q2_c, kind="stable")
        if order.size > k_pad:
            keep_pos = order[:k_pad].copy()
            if chosen_cand_local is not None:
                ch_local = int(chosen_cand_local[g])
                if ch_local >= 0:
                    ch_ci = int(env.offsets[g]) + ch_local
                    ch_hits = np.flatnonzero(cands[order] == ch_ci)
                    if ch_hits.size > 0 and int(ch_hits[0]) >= k_pad:
                        keep_pos[-1] = order[int(ch_hits[0])]
            sel_local = keep_pos
        else:
            sel_local = order

        k = int(sel_local.size)
        sel_cands = cands[sel_local]
        pad_cands = np.empty(k_pad, dtype=np.int32)
        pad_cands[:k] = sel_cands
        if k < k_pad:
            pad_cands[k:] = sel_cands[0]

        q2_sel = q2_c[sel_local]
        q2_pad = np.empty(k_pad, dtype=np.float32)
        q2_pad[:k] = q2_sel
        if k < k_pad:
            q2_pad[k:] = q2_sel[0]

        rows[i] = env_rows[pad_cands]
        lines[i] = env_lines[pad_cands]
        level[i] = env_level[pad_cands]
        das[i] = env_das[pad_cands]
        q2[i] = q2_pad
        imm[i] = r1_all[pad_cands]
        term_row = term1_all[pad_cands] != 0
        hit_row = hit1_all[pad_cands] != 0
        term[i] = term_row.astype(np.float32)
        if has_seam:
            seam_out[i] = np.where(hit_row, seam_payout[pad_cands], np.float32(0.0))
        dead_tie[i] = np.where(term_row & (~hit_row), np.float32(tp.DEAD_SPAWN_TIEBREAK), np.float32(0.0))
        valid_mask[i, :k] = 1.0
        best_j[i] = 0

        if v7_pack is not None and v7_mask is not None:
            v7_pad = np.clip(v7_2[pad_cands], np.float32(0.0), v_max_f)
            zero_v7 = term_row if (not has_seam) else (term_row & (~hit_row))
            v7_pack[i] = np.where(zero_v7[:, None], np.float32(0.0), v7_pad)
            v7_mask[i, :k] = (~hit_row[:k]).astype(np.float32) if has_seam else np.float32(1.0)

    out: dict[str, np.ndarray] = {
        "rows": rows,
        "lines": lines,
        "level": level,
        "das": das,
        "q2": q2,
        "imm": imm,
        "term": term,
        "seam_payout": seam_out,
        "dead_tie": dead_tie,
        "valid_mask": valid_mask,
        "best_j": best_j,
        "prev_piece": prev_piece,
    }
    if v7_pack is not None and v7_mask is not None:
        out["v7"] = v7_pack
        out["v7_mask"] = v7_mask
    return out


def _expand_boards_all7_das_np(
    lib: ctypes.CDLL,
    rows: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    das: np.ndarray,
    *,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    base_lines: int = 0,
    input_speed: str = "das_qt",
    stationary: bool = False,
) -> tuple[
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
    """Calls C++ tr_expand_boards_all7_das on contiguous parent arrays with exact DAS tracking."""
    out = _expand_boards_all7_impl(
        lib, rows, lines, level, das,
        max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
        base_lines=base_lines, input_speed=input_speed, stationary=stationary,
    )
    assert out[8] is not None
    return out  # type: ignore[return-value]


def _expand_boards_all7_np(
    lib: ctypes.CDLL,
    rows: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    *,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    base_lines: int = 0,
    input_speed: str = "10hz",
    stationary: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calls C++ tr_expand_boards_all7_ex2 on contiguous parent arrays (periodic speeds only)."""
    out = _expand_boards_all7_impl(
        lib, rows, lines, level, None,
        max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
        base_lines=base_lines, input_speed=input_speed, stationary=stationary,
    )
    return out[:8]


def _reduce_expectimax_np(
    lib: ctypes.CDLL,
    par_piece: np.ndarray,
    par_r_teq: np.ndarray,
    slot_off: np.ndarray,
    q_children: np.ndarray,
) -> np.ndarray:
    """Exact NES expectimax reduction over (num_p * 7) child slots via C++ tr_env_reduce_2ply."""
    num_p = int(par_piece.shape[0])
    out_q = np.empty(num_p, dtype=np.float32)
    if num_p == 0:
        return out_q
    pp_c = np.ascontiguousarray(par_piece, dtype=np.uint8)
    r_c = np.ascontiguousarray(par_r_teq, dtype=np.float32)
    off_c = np.ascontiguousarray(slot_off, dtype=np.int32)
    qc_c = np.ascontiguousarray(q_children, dtype=np.float32)
    rc = int(
        lib.tr_env_reduce_2ply(
            num_p,
            pp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            r_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            off_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(qc_c.shape[0]),
            qc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    )
    if rc != 0:
        raise RuntimeError(f"tr_env_reduce_2ply failed (num_p={num_p}, n_child={qc_c.shape[0]})")
    return out_q


def eval_candidates_q_dedup(
    lib: ctypes.CDLL,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    rows: np.ndarray,
    piece: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    reward_raw: np.ndarray,
    terminal: np.ndarray,
    hit_cap: np.ndarray,
    *,
    max_lines: int,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    value_mode: str,
    dedup: bool,
    stats: SearchStats | None = None,
    ply_idx: int = 0,
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    rem_horizon: int | None = None,
    seam_payout_out: np.ndarray | None = None,
    stationary: bool = False,
    das: np.ndarray | None = None,
) -> np.ndarray:
    """Computes Q = reward/score_unit + V_cont using bit-exact (rows, lines, level[, das]) dedup."""
    if value_mode not in tp.VALID_VALUE_MODES:
        raise ValueError(f"Unsupported value_mode={value_mode!r} (expected one of {tp.VALID_VALUE_MODES})")
    accepts_das = tp.model_accepts_das_input(model)
    if (das is not None) != accepts_das:
        raise ValueError(
            f"eval_candidates_q_dedup mismatch: das is {'provided' if das is not None else 'None'} "
            f"vs {tp.describe_model_das_mode(model)}"
        )
    n = int(lines.shape[0])
    if das is not None and das.shape != (n,):
        raise ValueError(f"eval_candidates_q_dedup das shape {das.shape} != ({n},)")
    if n == 0:
        return np.empty(0, dtype=np.float32)

    v_cont = np.zeros(n, dtype=np.float32)
    dead_mask = (terminal == 1) & (hit_cap == 0)
    if np.any(dead_mask):
        v_cont[dead_mask] = tp.DEAD_SPAWN_TIEBREAK
    if seam_payout_out is not None:
        seam_payout_out.fill(0.0)
    if seam_eval is not None:
        if seam_eval.use_das_globals != accepts_das:
            raise ValueError(
                f"eval_candidates_q_dedup seam DAS mismatch: accepts_das={accepts_das} "
                f"vs seam_eval.use_das_globals={seam_eval.use_das_globals}"
            )
        cap_idx = np.flatnonzero((terminal == 1) & (hit_cap == 1))
        if cap_idx.size > 0:
            sp = seam_eval.eval_handoffs(
                rows[cap_idx],
                piece[cap_idx],
                lines[cap_idx],
                max_lines,
                score_unit,
                das_u8=das[cap_idx] if das is not None else None,
            )
            v_cont[cap_idx] = sp
            if seam_payout_out is not None:
                seam_payout_out[cap_idx] = sp

    nt = np.flatnonzero(terminal == 0)
    raw_n = int(nt.size)
    if raw_n > 0:
        nt_rows = np.ascontiguousarray(rows[nt], dtype=np.uint16)
        nt_lines = np.ascontiguousarray(lines[nt], dtype=np.int32)
        nt_level = np.ascontiguousarray(level[nt], dtype=np.int32)
        nt_das = tp.checked_int_array(das[nt], np.uint8, "das") if das is not None else None
        if nt_das is not None and int(nt_das.max()) > tp.DAS_MAX_CHARGE:
            raise ValueError(f"eval_candidates_q_dedup das max={int(nt_das.max())} exceeds {tp.DAS_MAX_CHARGE}")
        nt_piece = piece[nt]
        v_max_f = np.float32(model.head.v_max)

        if dedup and raw_n > 1:
            all7, uniq_n = tp.infer_all7_values_dedup(
                lib, model, fe, nt_rows, nt_lines, nt_level, max_lines, device, max_batch, use_bf16,
                rem_horizon=rem_horizon, stationary=stationary, das_u8=nt_das, dedup=True,
            )
            np.clip(all7, np.float32(0.0), v_max_f, out=all7)
            if value_mode == "next_piece":
                v_cont[nt] = (all7 * tp.NES_TRANSITION_PROB[nt_piece]).sum(axis=1, dtype=np.float32)
            else:
                v_cont[nt] = all7[np.arange(raw_n), nt_piece]
        else:
            raw_v = tp.infer_values(
                model, fe, nt_rows, nt_piece, nt_lines, nt_level,
                max_lines, device, max_batch, use_bf16, value_mode=value_mode,
                rem_horizon=rem_horizon, stationary=stationary, das_u8=nt_das,
            )
            v_cont[nt] = np.clip(raw_v, np.float32(0.0), v_max_f)
            uniq_n = raw_n

        if stats is not None:
            stats.record(ply_idx, raw_n, uniq_n)

    return reward_raw * np.float32(1.0 / score_unit) + v_cont


def _prune_slots_top_k(
    slot_off: np.ndarray,
    q_vals: np.ndarray,
    k_keep: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Keeps up to k_keep highest-Q children in each slot (k_keep <= 0 keeps all)."""
    n_slots = int(slot_off.shape[0]) - 1
    if k_keep <= 0:
        return slot_off, np.arange(int(q_vals.shape[0]), dtype=np.int32)

    kept_off = np.empty(n_slots + 1, dtype=np.int32)
    kept_chunks: list[np.ndarray] = []
    cur = 0
    for s in range(n_slots):
        kept_off[s] = cur
        st = int(slot_off[s])
        en = int(slot_off[s + 1])
        cnt = en - st
        if cnt <= 0:
            continue
        if cnt <= k_keep:
            kept_chunks.append(np.arange(st, en, dtype=np.int32))
            cur += cnt
        elif k_keep == 1:
            best_rel = int(np.argmax(q_vals[st:en]))
            kept_chunks.append(np.array([st + best_rel], dtype=np.int32))
            cur += 1
        else:
            q_sl = q_vals[st:en]
            rel_idx = np.argpartition(q_sl, -k_keep)[-k_keep:]
            kept_chunks.append((st + rel_idx).astype(np.int32))
            cur += k_keep
    kept_off[n_slots] = cur
    kept_orig_idx = np.concatenate(kept_chunks, axis=0) if kept_chunks else np.empty(0, dtype=np.int32)
    return kept_off, kept_orig_idx


def eval_subtree_expectimax(
    lib: ctypes.CDLL,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    par_rows: np.ndarray,
    par_piece: np.ndarray,
    par_lines: np.ndarray,
    par_level: np.ndarray,
    par_r_teq: np.ndarray,
    beam_widths: tuple[int, ...],
    *,
    ply_idx: int,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    value_mode: str,
    dedup: bool,
    max_parents_chunk: int,
    stats: SearchStats | None = None,
    base_lines: int = 0,
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    rem_horizon: int | None = None,
    input_speed: str = "10hz",
    stationary: bool = False,
    par_das: np.ndarray | None = None,
) -> np.ndarray:
    """Recursively evaluates exact NES expectimax over `len(beam_widths)` deeper plies.

    `beam_widths` has length >= 1:
      - `(0,)` -> expand 1 more ply (all 7 pieces, all legal moves), eval leaves with NN, reduce.
      - `(k_here, *rest)` -> expand 1 ply, score with 1-ply NN to prune each (parent, piece) slot
        to top `k_here` children, recurse on non-terminal kept children with `rest`, then reduce.
    """
    if tp.is_rt18_input_speed(input_speed):
        raise ValueError("eval_subtree_expectimax does not support das_qt_rt18; use compute_rt18_deep_plan_q_values()")
    use_das = input_speed == "das_qt"
    num_p = int(par_lines.shape[0])
    if use_das and par_das is None:
        raise ValueError("eval_subtree_expectimax requires par_das when input_speed == 'das_qt'")
    if (not use_das) and par_das is not None:
        raise ValueError("eval_subtree_expectimax received par_das for non-DAS input_speed")
    if seam_eval is not None:
        if not seam_eval.is_compatible_input_speed(input_speed) or seam_eval.use_das_globals != use_das:
            raise ValueError(
                f"eval_subtree_expectimax seam mismatch: caller(speed={input_speed!r}, use_das={use_das}) "
                f"vs seam(speed={seam_eval.input_speed!r}, use_das={seam_eval.use_das_globals})"
            )
    if num_p == 0:
        return np.empty(0, dtype=np.float32)

    out_q = np.empty(num_p, dtype=np.float32)
    is_leaf_ply = len(beam_widths) == 1
    k_here = beam_widths[0]
    chunk_sz = max(1, int(max_parents_chunk))

    for cs in range(0, num_p, chunk_sz):
        ce = min(num_p, cs + chunk_sz)
        slot_off, c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit, c_das = _expand_boards_all7_impl(
            lib,
            par_rows[cs:ce],
            par_lines[cs:ce],
            par_level[cs:ce],
            par_das[cs:ce] if par_das is not None else None,
            max_lines=max_lines,
            start_level=start_level,
            fixed_level=fixed_level,
            base_lines=base_lines,
            input_speed=input_speed,
            stationary=stationary,
        )
        if (not is_leaf_ply) and k_here <= 0:
            # No pruning at this ply: skip wasted 1-ply NN pass since every non-terminal child
            # will immediately be overwritten by its exact deeper expectimax value.
            q_child = c_rew * np.float32(1.0 / score_unit)
            dead_c = (c_term == 1) & (c_hit == 0)
            if np.any(dead_c):
                q_child[dead_c] += np.float32(tp.DEAD_SPAWN_TIEBREAK)
            if seam_eval is not None:
                cap_c = np.flatnonzero((c_term == 1) & (c_hit == 1))
                if cap_c.size > 0:
                    q_child[cap_c] += seam_eval.eval_handoffs(
                        c_rows[cap_c],
                        c_piece[cap_c],
                        c_lines[cap_c],
                        max_lines,
                        score_unit,
                        das_u8=c_das[cap_c] if c_das is not None else None,
                    )
        else:
            q_child = eval_candidates_q_dedup(
                lib, model, fe, c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit,
                max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
                use_bf16=use_bf16, value_mode=value_mode, dedup=dedup, stats=stats, ply_idx=ply_idx,
                seam_eval=seam_eval, rem_horizon=rem_horizon, stationary=stationary, das=c_das,
            )

        if is_leaf_ply:
            out_q[cs:ce] = _reduce_expectimax_np(
                lib, par_piece[cs:ce], par_r_teq[cs:ce], slot_off, q_child
            )
            continue

        kept_off, kept_idx = _prune_slots_top_k(slot_off, q_child, k_here)
        q_kept = q_child[kept_idx].copy()
        if kept_idx.size > 0:
            k_term = c_term[kept_idx]
            nt_local = np.flatnonzero(k_term == 0)
            if nt_local.size > 0:
                nt_orig = kept_idx[nt_local]
                # Copy compact parent arrays and drop over-allocated chunk buffers before recursion
                next_rows = c_rows[nt_orig].copy()
                next_piece = c_piece[nt_orig].copy()
                next_lines = c_lines[nt_orig].copy()
                next_level = c_level[nt_orig].copy()
                next_das = c_das[nt_orig].copy() if c_das is not None else None
                next_r_teq = (c_rew[nt_orig] * np.float32(1.0 / score_unit)).copy()
                del c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit, c_das, slot_off, q_child
                q_backed = eval_subtree_expectimax(
                    lib,
                    model,
                    fe,
                    next_rows,
                    next_piece,
                    next_lines,
                    next_level,
                    next_r_teq,
                    beam_widths[1:],
                    ply_idx=ply_idx + 1,
                    max_lines=max_lines,
                    start_level=start_level,
                    fixed_level=fixed_level,
                    score_unit=score_unit,
                    device=device,
                    max_batch=max_batch,
                    use_bf16=use_bf16,
                    value_mode=value_mode,
                    dedup=dedup,
                    max_parents_chunk=max_parents_chunk,
                    stats=stats,
                    base_lines=base_lines,
                    seam_eval=seam_eval,
                    rem_horizon=rem_horizon,
                    input_speed=input_speed,
                    stationary=stationary,
                    par_das=next_das,
                )
                q_kept[nt_local] = q_backed

        out_q[cs:ce] = _reduce_expectimax_np(
            lib, par_piece[cs:ce], par_r_teq[cs:ce], kept_off, q_kept
        )

    return out_q


def compute_deep_search_q_values(
    lib: ctypes.CDLL,
    env: tp.CppBatchEnv,
    total: int,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    cfg: DeepSearchConfig,
    *,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    value_mode: str,
    stats: SearchStats | None = None,
    base_lines: int | None = None,
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    rem_horizon: int | None = None,
    input_speed: str | None = None,
    stationary: bool | None = None,
) -> np.ndarray:
    """Computes candidate Q-values for active games in `env` under `DeepSearchConfig`.

    Guarantees that whenever a game runs deeper search (depth 2, 3, or 4) on a pruned subset of
    ply-1 contenders, un-expanded ply-1 moves are masked to -1e9F so deeper Q-values are never
    compared against shallower Q-values.
    """
    bind_deep_search_lib(lib)
    cfg.validate()
    eff_base_lines = int(env.base_lines) if base_lines is None else int(base_lines)
    if eff_base_lines != int(env.base_lines):
        raise ValueError(
            f"compute_deep_search_q_values base_lines={eff_base_lines} != env.base_lines={env.base_lines}"
        )
    eff_input_speed = str(env.input_speed) if input_speed is None else str(input_speed)
    if eff_input_speed != str(env.input_speed):
        raise ValueError(
            f"compute_deep_search_q_values input_speed={eff_input_speed!r} != env.input_speed={env.input_speed!r}"
        )
    eff_stationary = bool(env.stationary) if stationary is None else bool(stationary)
    if eff_stationary != bool(env.stationary):
        raise ValueError(
            f"compute_deep_search_q_values stationary={eff_stationary} != env.stationary={env.stationary}"
        )
    if value_mode not in tp.VALID_VALUE_MODES:
        raise ValueError(f"Unsupported value_mode={value_mode!r} (expected one of {tp.VALID_VALUE_MODES})")
    if tp.is_rt18_input_speed(eff_input_speed):
        raise ValueError(
            "compute_deep_search_q_values does not support das_qt_rt18; use compute_rt18_deep_plan_q_values()"
        )
    use_das = eff_input_speed == "das_qt"
    if tp.model_accepts_das_input(model) != use_das:
        raise ValueError(
            f"compute_deep_search_q_values mismatch: input_speed={eff_input_speed!r} "
            f"vs {tp.describe_model_das_mode(model)}"
        )
    if seam_eval is not None:
        if not seam_eval.is_compatible_input_speed(eff_input_speed) or seam_eval.use_das_globals != use_das:
            raise ValueError(
                f"compute_deep_search_q_values seam mismatch: "
                f"caller(speed={eff_input_speed!r}, use_das={use_das}) "
                f"vs seam(speed={seam_eval.input_speed!r}, use_das={seam_eval.use_das_globals})"
            )
    if total == 0:
        return np.empty(0, dtype=np.float32)

    counts = env.offsets[1:] - env.offsets[:-1]
    act_games = np.flatnonzero(counts >= 2)
    if stats is not None:
        stats.moves_total += int(act_games.size)

    # Full 2-ply (depth==2, k1<=0): expand ALL non-terminal ply-1 moves without ply-1 NN!
    if cfg.depth == 2 and cfg.k1 <= 0:
        q_out = np.full(total, -1e9, dtype=np.float32)
        term1 = env.terminal[:total]
        hit1 = env.hit_line_cap[:total]
        r1_teq = env.reward[:total] * np.float32(1.0 / score_unit)

        # Single-move games have only one legal placement; assign finite r1_teq for greedy selection.
        for g in np.flatnonzero(counts == 1):
            st = int(env.offsets[g])
            q_out[st] = r1_teq[st]

        if act_games.size == 0:
            return q_out
        if stats is not None:
            stats.deep_moves_triggered += int(act_games.size)

        # Gather all ply-1 candidates belonging to multi-move games
        cand_idx_list = [np.arange(int(env.offsets[g]), int(env.offsets[g + 1]), dtype=np.int32) for g in act_games]
        all_c = np.concatenate(cand_idx_list, axis=0)
        # Terminal ply-1 moves keep exact terminal Q (hitCap -> r1 + seam, deadSpawn -> r1 + tiebreak)
        t_mask = term1[all_c] == 1
        if np.any(t_mask):
            tc = all_c[t_mask]
            q_out[tc] = r1_teq[tc] + np.where(hit1[tc] == 0, np.float32(tp.DEAD_SPAWN_TIEBREAK), np.float32(0.0))
            if seam_eval is not None:
                tc_cap = tc[hit1[tc] == 1]
                if tc_cap.size > 0:
                    q_out[tc_cap] += seam_eval.eval_handoffs(
                        env.rows[tc_cap],
                        env.piece[tc_cap],
                        env.lines[tc_cap],
                        max_lines,
                        score_unit,
                        das_u8=env.das[tc_cap] if use_das else None,
                    )

        nt_c = all_c[~t_mask]
        if nt_c.size > 0:
            q2_nt = eval_subtree_expectimax(
                lib, model, fe,
                env.rows[nt_c], env.piece[nt_c], env.lines[nt_c], env.level[nt_c], r1_teq[nt_c],
                beam_widths=(0,),
                ply_idx=1,
                max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
                score_unit=score_unit, device=device, max_batch=max_batch, use_bf16=use_bf16,
                value_mode=value_mode, dedup=cfg.dedup, max_parents_chunk=cfg.max_parents_chunk,
                stats=stats, base_lines=eff_base_lines,
                seam_eval=seam_eval, rem_horizon=rem_horizon,
                input_speed=eff_input_speed, stationary=eff_stationary,
                par_das=env.das[nt_c] if use_das else None,
            )
            q_out[nt_c] = q2_nt
        return q_out

    # Step 1: 1-ply NN evaluation over all ply-1 candidates
    q1 = eval_candidates_q_dedup(
        lib, model, fe,
        env.rows[:total], env.piece[:total], env.lines[:total], env.level[:total],
        env.reward[:total], env.terminal[:total], env.hit_line_cap[:total],
        max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
        use_bf16=use_bf16, value_mode=value_mode, dedup=cfg.dedup, stats=stats, ply_idx=0,
        seam_eval=seam_eval, rem_horizon=rem_horizon, stationary=eff_stationary,
        das=env.das[:total] if use_das else None,
    )
    if cfg.depth == 1 or act_games.size == 0:
        return q1

    term1 = env.terminal[:total]
    r1_teq = env.reward[:total] * np.float32(1.0 / score_unit)

    # Step 2: Pick top-k1 ply-1 candidates per active multi-move game (k1 <= 0 -> all)
    game_cands_k1: list[np.ndarray] = []
    nt_global_list: list[int] = []
    for g in act_games:
        st = int(env.offsets[g])
        en = int(env.offsets[g + 1])
        cnt = en - st
        if cfg.k1 <= 0 or cnt <= cfg.k1:
            cands = np.arange(st, en, dtype=np.int32)
        else:
            rel = np.argpartition(q1[st:en], -cfg.k1)[-cfg.k1:]
            cands = (st + rel).astype(np.int32)
        game_cands_k1.append(cands)
        for c_idx in cands:
            if term1[c_idx] == 0:
                nt_global_list.append(int(c_idx))

    # Expand ply-2 ONCE for all non-terminal k1 candidates (reused by ply-3/4 if depth >= 3!)
    nt_arr = np.asarray(nt_global_list, dtype=np.int32)
    n_nt1 = int(nt_arr.size)

    if cfg.depth == 2:
        if stats is not None:
            stats.deep_moves_triggered += int(act_games.size)
        q_out = q1.copy()
        for g in act_games:
            q_out[int(env.offsets[g]) : int(env.offsets[g + 1])] = np.float32(-1e9)
        for cands in game_cands_k1:
            q_out[cands] = q1[cands]  # preserves terminal ply-1 values
        if n_nt1 > 0:
            q2_nt = eval_subtree_expectimax(
                lib, model, fe,
                env.rows[nt_arr], env.piece[nt_arr], env.lines[nt_arr], env.level[nt_arr], r1_teq[nt_arr],
                beam_widths=(0,),
                ply_idx=1,
                max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
                score_unit=score_unit, device=device, max_batch=max_batch, use_bf16=use_bf16,
                value_mode=value_mode, dedup=cfg.dedup, max_parents_chunk=cfg.max_parents_chunk,
                stats=stats, base_lines=eff_base_lines,
                seam_eval=seam_eval, rem_horizon=rem_horizon,
                input_speed=eff_input_speed, stationary=eff_stationary,
                par_das=env.das[nt_arr] if use_das else None,
            )
            q_out[nt_arr] = q2_nt
        return q_out

    # Depth 3 or 4: Chunk ply-2 expansion & eval by max_parents_chunk and immediately compact to
    # top-k2 kept ply-2 children per (parent, p1) slot (releases 9x over-allocated expand buffers
    # per chunk while avoiding any duplicate ply-2 work for ply 3/4).
    q2_nt = np.empty(n_nt1, dtype=np.float32)
    pruned_slot_counts = np.empty(n_nt1 * tp.NUM_PIECES, dtype=np.int32)
    pr_rows_chunks: list[np.ndarray] = []
    pr_piece_chunks: list[np.ndarray] = []
    pr_lines_chunks: list[np.ndarray] = []
    pr_level_chunks: list[np.ndarray] = []
    pr_das_chunks: list[np.ndarray] = []
    pr_rew_chunks: list[np.ndarray] = []
    pr_term_chunks: list[np.ndarray] = []
    pr_q2_chunks: list[np.ndarray] = []

    chunk_sz = max(1, int(cfg.max_parents_chunk))
    for cs in range(0, n_nt1, chunk_sz):
        ce = min(n_nt1, cs + chunk_sz)
        sub_nt = nt_arr[cs:ce]
        slot_c, r2_c, p2_c, l2_c, lv2_c, rw2_c, t2_c, hc2_c, d2_c = _expand_boards_all7_impl(
            lib,
            env.rows[sub_nt],
            env.lines[sub_nt],
            env.level[sub_nt],
            env.das[sub_nt] if use_das else None,
            max_lines=max_lines,
            start_level=start_level,
            fixed_level=fixed_level,
            base_lines=eff_base_lines,
            input_speed=eff_input_speed,
            stationary=eff_stationary,
        )
        q2_leaf_c = eval_candidates_q_dedup(
            lib, model, fe, r2_c, p2_c, l2_c, lv2_c, rw2_c, t2_c, hc2_c,
            max_lines=max_lines, score_unit=score_unit, device=device, max_batch=max_batch,
            use_bf16=use_bf16, value_mode=value_mode, dedup=cfg.dedup, stats=stats, ply_idx=1,
            seam_eval=seam_eval, rem_horizon=rem_horizon, stationary=eff_stationary, das=d2_c,
        )
        q2_nt[cs:ce] = _reduce_expectimax_np(lib, env.piece[sub_nt], r1_teq[sub_nt], slot_c, q2_leaf_c)
        k_off_c, k_idx_c = _prune_slots_top_k(slot_c, q2_leaf_c, cfg.k2)
        pruned_slot_counts[cs * tp.NUM_PIECES : ce * tp.NUM_PIECES] = k_off_c[1:] - k_off_c[:-1]
        if k_idx_c.size > 0:
            pr_rows_chunks.append(r2_c[k_idx_c].copy())
            pr_piece_chunks.append(p2_c[k_idx_c].copy())
            pr_lines_chunks.append(l2_c[k_idx_c].copy())
            pr_level_chunks.append(lv2_c[k_idx_c].copy())
            if d2_c is not None:
                pr_das_chunks.append(d2_c[k_idx_c].copy())
            pr_rew_chunks.append(rw2_c[k_idx_c].copy())
            pr_term_chunks.append(t2_c[k_idx_c].copy())
            pr_q2_chunks.append(q2_leaf_c[k_idx_c].copy())

    pruned_slot_off = np.empty(n_nt1 * tp.NUM_PIECES + 1, dtype=np.int32)
    pruned_slot_off[0] = 0
    if n_nt1 > 0:
        np.cumsum(pruned_slot_counts, out=pruned_slot_off[1:])
    if pr_rows_chunks:
        pr_rows = np.concatenate(pr_rows_chunks, axis=0)
        pr_piece = np.concatenate(pr_piece_chunks, axis=0)
        pr_lines = np.concatenate(pr_lines_chunks, axis=0)
        pr_level = np.concatenate(pr_level_chunks, axis=0)
        pr_das = np.concatenate(pr_das_chunks, axis=0) if use_das else None
        pr_rew = np.concatenate(pr_rew_chunks, axis=0)
        pr_term = np.concatenate(pr_term_chunks, axis=0)
        pr_q2 = np.concatenate(pr_q2_chunks, axis=0)
    else:
        pr_rows = np.empty((0, tp.BOARD_ROWS), dtype=np.uint16)
        pr_piece = np.empty(0, dtype=np.uint8)
        pr_lines = np.empty(0, dtype=np.int32)
        pr_level = np.empty(0, dtype=np.int32)
        pr_das = np.empty(0, dtype=np.uint8) if use_das else None
        pr_rew = np.empty(0, dtype=np.float32)
        pr_term = np.empty(0, dtype=np.uint8)
        pr_q2 = np.empty(0, dtype=np.float32)
    del pr_rows_chunks, pr_piece_chunks, pr_lines_chunks, pr_level_chunks, pr_das_chunks, pr_rew_chunks, pr_term_chunks, pr_q2_chunks

    # Assemble 2-ply Q values for all k1 moves (baseline fallback when selective 3/4-ply doesn't fire)
    q_out = q1.copy()
    for g in act_games:
        q_out[int(env.offsets[g]) : int(env.offsets[g + 1])] = np.float32(-1e9)
    for cands in game_cands_k1:
        q_out[cands] = q1[cands]
    if n_nt1 > 0:
        q_out[nt_arr] = q2_nt

    # Map global ply-1 candidate index -> index in nt_arr (for O(1) lookup into pruned ply-2 slots)
    nt_lookup: dict[int, int] = {int(c_idx): pos for pos, c_idx in enumerate(nt_arr)}

    # Narrow contenders to top k1_deep by exact Q2 for ply 3/4
    deep_games_contenders: list[tuple[int, np.ndarray]] = []
    deep_nt_pos: list[int] = []
    deep_nt_global: list[int] = []

    for gi, g in enumerate(act_games):
        cands = game_cands_k1[gi]
        q2_c = q_out[cands]

        # Select top k1_deep contenders by exact 2-ply Q2
        if cfg.k1_deep > 0 and cands.size > cfg.k1_deep:
            rel_d = np.argpartition(q2_c, -cfg.k1_deep)[-cfg.k1_deep:]
            contenders = cands[rel_d]
        else:
            contenders = cands

        deep_games_contenders.append((int(g), contenders))
        for c_idx in contenders:
            pos = nt_lookup.get(int(c_idx))
            if pos is not None:
                deep_nt_pos.append(pos)
                deep_nt_global.append(int(c_idx))

    if stats is not None:
        stats.deep_moves_triggered += len(deep_games_contenders)

    if not deep_games_contenders:
        return q_out

    # Mask non-contender moves in deep-triggered games so deeper Q never competes against raw Q2!
    for g, contenders in deep_games_contenders:
        st, en = int(env.offsets[g]), int(env.offsets[g + 1])
        saved_q = q_out[contenders].copy()
        q_out[st:en] = np.float32(-1e9)
        q_out[contenders] = saved_q

    if not deep_nt_pos:
        return q_out

    # Gather already-pruned ply-2 slots of ONLY the deep_nt_pos contenders
    n_deep_p = len(deep_nt_pos)
    sub_slot_off = np.empty(n_deep_p * tp.NUM_PIECES + 1, dtype=np.int32)
    kept_p2_chunks: list[np.ndarray] = []
    cur_k2 = 0
    for dp_i, orig_nt_i in enumerate(deep_nt_pos):
        for p_q in range(tp.NUM_PIECES):
            s_global = orig_nt_i * tp.NUM_PIECES + p_q
            sub_slot_off[dp_i * tp.NUM_PIECES + p_q] = cur_k2
            st2 = int(pruned_slot_off[s_global])
            en2 = int(pruned_slot_off[s_global + 1])
            cnt2 = en2 - st2
            if cnt2 > 0:
                kept_p2_chunks.append(np.arange(st2, en2, dtype=np.int32))
                cur_k2 += cnt2
    sub_slot_off[n_deep_p * tp.NUM_PIECES] = cur_k2

    kept_p2_idx = (
        np.concatenate(kept_p2_chunks, axis=0) if kept_p2_chunks else np.empty(0, dtype=np.int32)
    )
    q_kept_p2 = pr_q2[kept_p2_idx].copy()

    if kept_p2_idx.size > 0:
        nt_p2_local = np.flatnonzero(pr_term[kept_p2_idx] == 0)
        if nt_p2_local.size > 0:
            nt_p2_orig = kept_p2_idx[nt_p2_local]
            p2_rows = pr_rows[nt_p2_orig].copy()
            p2_piece = pr_piece[nt_p2_orig].copy()
            p2_lines = pr_lines[nt_p2_orig].copy()
            p2_level = pr_level[nt_p2_orig].copy()
            p2_das = pr_das[nt_p2_orig].copy() if pr_das is not None else None
            p2_r_teq = (pr_rew[nt_p2_orig] * np.float32(1.0 / score_unit)).copy()
            # Release pruned ply-2 arrays before ply 3/4 recursion
            del pr_rows, pr_piece, pr_lines, pr_level, pr_das, pr_rew, pr_term, pr_q2
            beam_tail = (0,) if cfg.depth == 3 else (cfg.k3, 0)
            q_p2_backed = eval_subtree_expectimax(
                lib, model, fe,
                p2_rows, p2_piece, p2_lines, p2_level, p2_r_teq,
                beam_widths=beam_tail,
                ply_idx=2,
                max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
                score_unit=score_unit, device=device, max_batch=max_batch, use_bf16=use_bf16,
                value_mode=value_mode, dedup=cfg.dedup, max_parents_chunk=cfg.max_parents_chunk,
                stats=stats, base_lines=eff_base_lines,
                seam_eval=seam_eval, rem_horizon=rem_horizon,
                input_speed=eff_input_speed, stationary=eff_stationary,
                par_das=p2_das,
            )
            q_kept_p2[nt_p2_local] = q_p2_backed

    deep_nt_global_arr = np.asarray(deep_nt_global, dtype=np.int32)
    q_deep_final = _reduce_expectimax_np(
        lib, env.piece[deep_nt_global_arr], r1_teq[deep_nt_global_arr], sub_slot_off, q_kept_p2
    )
    q_out[deep_nt_global_arr] = q_deep_final
    return q_out


def run_deep_eval(
    lib: ctypes.CDLL,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    cfg: DeepSearchConfig,
    *,
    num_games: int,
    seed: int,
    max_lines: int = 100,
    eval_max_pieces: int = 800,
    start_level: int = 19,
    fixed_level: bool = True,
    base_lines: int = 0,
    value_mode: str = "next_piece",
    device: torch.device,
    max_batch: int = 6144,
    use_bf16: bool = False,
    return_per_game_scores: bool = True,
    return_terminal_states: bool = False,
    progress_interval_sec: float = 60.0,
    init_boards: (
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        | None
    ) = None,
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    rem_horizon: int | None = None,
    input_speed: str = "10hz",
    stationary: bool = False,
    low_das_buf: tp.LowDasBoardBuffer | None = None,
) -> dict[str, Any]:
    """Runs exact paired greedy evaluation under `DeepSearchConfig`.

    Optional `init_boards` is `(rows, lines, level, prev_piece)` or, in DAS+QT modes,
    `(rows, lines, level, prev_piece, das)` to start each game from a supplied board and DAS
    charge instead of empty board at line 0 (faithfully recording immediate spawn top-outs).

    When `return_terminal_states=True` (independent of `return_per_game_scores`), also returns
    aligned per-game arrays `per_game_topped_out`, `per_game_hit_cap`, `per_game_lines`,
    `per_game_pieces`, `per_game_seam_pts`, `term_surv_mask`, `term_rows`, `term_lines`,
    `term_level`, `term_das`, and `term_next_piece` capturing the exact post-placement board
    and realized next piece of every episode truncated alive at `eval_max_pieces`.
    """
    bind_deep_search_lib(lib)
    cfg.validate()
    if input_speed not in tp.INPUT_SPEED_TO_CODE:
        raise ValueError(f"Unsupported input_speed={input_speed!r} (expected one of {tp.VALID_INPUT_SPEEDS})")
    use_das = tp.is_das_input_speed(input_speed)
    is_rt18 = tp.is_rt18_input_speed(input_speed)
    if is_rt18 and value_mode != "next_piece":
        raise ValueError("run_deep_eval with input_speed='das_qt_rt18' requires value_mode='next_piece'")
    if is_rt18 and cfg.depth not in (1, 2):
        raise ValueError(f"run_deep_eval with input_speed='das_qt_rt18' supports depth 1 or 2, got {cfg.depth}")
    if low_das_buf is not None and not use_das:
        raise ValueError("low_das_buf requires a DAS+QT input_speed")
    if tp.model_accepts_das_input(model) != use_das:
        raise ValueError(
            f"run_deep_eval mismatch: input_speed={input_speed!r} "
            f"vs {tp.describe_model_das_mode(model)}"
        )
    if seam_eval is not None:
        if stationary:
            raise ValueError("run_deep_eval cannot combine stationary=True with seam_eval")
        seam_eval.validate_caller_regime(
            start_level,
            fixed_level,
            base_lines,
            max_lines,
            caller_input_speed=input_speed,
            caller_use_das=use_das,
            caller_name="run_deep_eval",
        )
    eff_rem_horizon = 0 if stationary else tp.resolve_rem_horizon(max_lines, rem_horizon)
    score_unit = tp.score_unit_for_level(start_level)
    zero_t = np.zeros(num_games, dtype=np.float32)
    stats = SearchStats()
    completed: list[tp.EpisodeSummary] = []
    completed_das: list[tp.EpisodeDasStats] = []
    seam_pts_by_game = np.zeros(num_games, dtype=np.float64)
    ho_games: list[int] = []
    ho_rows: list[np.ndarray] = []
    ho_piece: list[int] = []
    ho_lines: list[int] = []
    ho_das: list[int] = []
    term_surv_mask = np.zeros(num_games, dtype=bool) if return_terminal_states else None
    term_rows = np.zeros((num_games, tp.BOARD_ROWS), dtype=np.uint16) if return_terminal_states else None
    term_lines = np.zeros(num_games, dtype=np.int32) if return_terminal_states else None
    term_level = np.zeros(num_games, dtype=np.int32) if return_terminal_states else None
    term_das = np.full(num_games, tp.DAS_MAX_CHARGE, dtype=np.uint8) if return_terminal_states else None
    term_next_piece = np.full(num_games, 0xFF, dtype=np.uint8) if return_terminal_states else None

    model.eval()
    t0 = time.time()
    last_hb_t = t0
    step_idx = 0
    with tp.CppBatchEnv(
        lib, num_games, max_lines, eval_max_pieces, seed_frac=0.0, seed=seed,
        start_level=start_level, fixed_level=fixed_level, base_lines=base_lines,
        input_speed=input_speed, stationary=stationary,
    ) as env:
        if init_boards is not None:
            if len(init_boards) == 5:
                in_rows, in_lines, in_level, in_prev, in_das = init_boards
            elif len(init_boards) == 4:
                in_rows, in_lines, in_level, in_prev = init_boards
                in_das = None
            else:
                raise ValueError(f"init_boards must be a 4-tuple or 5-tuple, got len={len(init_boards)}")
            n_imm = env.reset_from_boards(seed, in_rows, in_lines, in_level, in_prev, das=in_das)
            for i in range(n_imm):
                cs = tp.EpisodeSummary()
                ctypes.memmove(ctypes.byref(cs), ctypes.byref(env.summaries[i]), ctypes.sizeof(tp.EpisodeSummary))
                completed.append(cs)
                if use_das:
                    completed_das.append(tp.EpisodeDasStats(gameIdx=int(cs.gameIdx)))
        while len(completed) < num_games:
            total = env.expand()
            if total == 0:
                break
            act = np.flatnonzero(env.offsets[1:] > env.offsets[:-1])
            if is_rt18:
                total_plans = compute_rt18_deep_plan_q_values(
                    lib, env, total, model, fe, cfg,
                    max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
                    score_unit=score_unit, device=device, max_batch=max_batch, use_bf16=use_bf16,
                    stats=stats, base_lines=base_lines,
                    seam_eval=seam_eval, rem_horizon=eff_rem_horizon, stationary=stationary,
                )
                chosen_plan, _ = env.select_boltzmann_plans(total_plans, zero_t, 0.03, 0.40, top_k=5)
                n_done = env.step_rt(chosen_plan, auto_reset=False)
                assert env.chosen_cand_local is not None
                gidx = env.offsets[act] + env.chosen_cand_local[act]
            else:
                q_vals = compute_deep_search_q_values(
                    lib, env, total, model, fe, cfg,
                    max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
                    score_unit=score_unit, device=device, max_batch=max_batch, use_bf16=use_bf16,
                    value_mode=value_mode, stats=stats, base_lines=base_lines,
                    seam_eval=seam_eval, rem_horizon=eff_rem_horizon,
                    input_speed=input_speed, stationary=stationary,
                )
                chosen, _ = env.select_boltzmann(q_vals, zero_t, 0.03, 0.40, top_k=5)
                gidx = env.offsets[act] + chosen[act]
                n_done = env.step(chosen, auto_reset=False)
            if low_das_buf is not None and gidx.size > 0:
                nt_gidx = gidx[env.terminal[gidx] == 0]
                if nt_gidx.size > 0:
                    low_das_buf.add_batch(
                        env.rows[nt_gidx], env.lines[nt_gidx], env.level[nt_gidx], env.das[nt_gidx]
                    )
            if seam_eval is not None and gidx.size > 0:
                cap_hits = np.flatnonzero(env.hit_line_cap[gidx] == 1)
                for j_i in cap_hits:
                    ci = int(gidx[j_i])
                    ho_games.append(int(act[j_i]))
                    ho_rows.append(env.rows[ci].copy())
                    ho_piece.append(int(env.piece[ci]))
                    ho_lines.append(int(env.lines[ci]))
                    if use_das:
                        ho_das.append(int(env.das[ci]))
            act_gidx_map: dict[int, int] | None = None
            for i in range(n_done):
                cs = tp.EpisodeSummary()
                ctypes.memmove(ctypes.byref(cs), ctypes.byref(env.summaries[i]), ctypes.sizeof(tp.EpisodeSummary))
                completed.append(cs)
                if use_das:
                    cd = tp.EpisodeDasStats()
                    ctypes.memmove(ctypes.byref(cd), ctypes.byref(env.das_stats[i]), ctypes.sizeof(tp.EpisodeDasStats))
                    completed_das.append(cd)
                if return_terminal_states and cs.toppedOut == 0 and cs.hitLineCap == 0:
                    if act_gidx_map is None:
                        act_gidx_map = {int(act[j]): int(gidx[j]) for j in range(act.size)}
                    gi = int(cs.gameIdx)
                    if gi not in act_gidx_map:
                        raise RuntimeError(f"Truncated surviving game {gi} missing from active step map")
                    ci = act_gidx_map[gi]
                    if int(env.lines[ci]) != int(cs.lines) or int(env.terminal[ci]) != 0 or int(env.hit_line_cap[ci]) != 0:
                        raise RuntimeError(
                            f"Terminal state mismatch on game {gi}: env=(lines={int(env.lines[ci])}, "
                            f"term={int(env.terminal[ci])}, hit={int(env.hit_line_cap[ci])}) vs "
                            f"summary=(lines={int(cs.lines)}, top={int(cs.toppedOut)}, hit={int(cs.hitLineCap)})"
                        )
                    nxt_p = int(cs.nextPiece)
                    if nxt_p < 0 or nxt_p >= tp.NUM_PIECES:
                        raise RuntimeError(f"Invalid terminal nextPiece={nxt_p} on surviving game {gi}")
                    if (
                        term_surv_mask is None
                        or term_rows is None
                        or term_lines is None
                        or term_level is None
                        or term_das is None
                        or term_next_piece is None
                    ):
                        raise RuntimeError("Terminal state buffers were not initialized")
                    term_surv_mask[gi] = True
                    term_rows[gi] = env.rows[ci]
                    term_lines[gi] = int(env.lines[ci])
                    term_level[gi] = int(env.level[ci])
                    term_das[gi] = int(env.das[ci]) if use_das else tp.DAS_MAX_CHARGE
                    term_next_piece[gi] = nxt_p
            step_idx += 1
            if progress_interval_sec > 0.0:
                now = time.time()
                if (now - last_hb_t) >= progress_interval_sec:
                    elap = now - t0
                    trig_pct = 100.0 * stats.deep_moves_triggered / max(1, stats.moves_total)
                    bps = stats.uniq_boards_eval / max(elap, 1e-6)
                    print(
                        f"[deep_eval {cfg.name} t={elap/60:5.1f}m] step={step_idx} "
                        f"done={len(completed)}/{num_games} moves={stats.moves_total:,} "
                        f"trig={trig_pct:.1f}% rate={bps:,.0f} uniq b/s dedup={stats.dedup_ratio:.2f}x",
                        flush=True,
                    )
                    last_hb_t = now

    if seam_eval is not None and ho_rows:
        s_teq = seam_eval.eval_handoffs(
            np.stack(ho_rows, axis=0),
            np.asarray(ho_piece, dtype=np.uint8),
            np.asarray(ho_lines, dtype=np.int32),
            max_lines,
            score_unit,
            das_u8=np.asarray(ho_das, dtype=np.uint8) if use_das else None,
        )
        for gi, teq_v in zip(ho_games, s_teq):
            seam_pts_by_game[gi] = float(teq_v) * float(score_unit)

    elapsed = time.time() - t0
    completed.sort(key=lambda s: int(s.gameIdx))
    if len(completed) != num_games or [int(s.gameIdx) for s in completed] != list(range(num_games)):
        raise RuntimeError(f"Expected {num_games} aligned games, got {len(completed)}")
    if use_das:
        completed_das.sort(key=lambda d: int(d.gameIdx))
        if len(completed_das) != num_games or [int(d.gameIdx) for d in completed_das] != list(range(num_games)):
            raise RuntimeError(f"Expected {num_games} aligned EpisodeDasStats, got {len(completed_das)}")

    scores = np.array([s.score for s in completed], dtype=np.float64)
    lines = np.array([s.lines for s in completed], dtype=np.float64)
    pieces = np.array([s.pieces for s in completed], dtype=np.float64)
    topped_out_arr = np.array([bool(s.toppedOut) for s in completed], dtype=bool)
    hit_cap_arr = np.array([bool(s.hitLineCap) for s in completed], dtype=bool)
    surv = float(100.0 * np.mean(hit_cap_arr))
    tot_s = sum(int(s.singles) for s in completed)
    tot_d = sum(int(s.doubles) for s in completed)
    tot_t = sum(int(s.triples) for s in completed)
    tot_tet = sum(int(s.tetrises) for s in completed)
    tot_lc_raw = tot_s + 2 * tot_d + 3 * tot_t + 4 * tot_tet
    tot_lc = max(1, tot_lc_raw)
    tot_moves = max(1, int(pieces.sum()))
    abs_lines = lines + float(base_lines)

    res: dict[str, Any] = {
        "name": cfg.name,
        "games": num_games,
        "mean_score": float(scores.mean()),
        "se_score": float(scores.std(ddof=1) / math.sqrt(len(scores))) if len(scores) > 1 else 0.0,
        "median_score": float(np.median(scores)),
        "p90_score": float(np.percentile(scores, 90)),
        "max_score": float(scores.max()),
        "surv_pct": surv,
        "topped_out_pct": float(100.0 * np.mean(topped_out_arr)),
        "piece_cap_pct": float(100.0 * np.mean((~topped_out_arr) & (~hit_cap_arr))),
        "trt_pct": float(400.0 * tot_tet / tot_lc),
        "total_tetrises": int(tot_tet),
        "total_lines_cleared": int(tot_lc_raw),
        "total_moves": int(pieces.sum()),
        "mean_lines": float(lines.mean()),
        "mean_pieces": float(pieces.mean()),
        "eval_sec": round(elapsed, 2),
        "ms_per_move": round(1000.0 * elapsed / tot_moves, 2),
        "raw_boards_per_move": round(stats.raw_boards_eval / tot_moves, 1),
        "uniq_boards_per_move": round(stats.uniq_boards_eval / tot_moves, 1),
        "dedup_ratio": round(stats.dedup_ratio, 3),
        "uniq_boards_per_sec": round(stats.uniq_boards_eval / max(elapsed, 1e-6), 0),
        "deep_trigger_pct": round(100.0 * stats.deep_moves_triggered / max(1, stats.moves_total), 1),
        "ply_raw": list(stats.ply_raw),
        "ply_uniq": list(stats.ply_uniq),
    }
    if init_boards is None and not stationary and (max_lines + base_lines) >= 230:
        res["surv130_pct"] = float(100.0 * np.mean(abs_lines >= 130.0))
        res["surv220_pct"] = float(100.0 * np.mean(abs_lines >= 220.0))
        res["surv229_pct"] = float(100.0 * np.mean(abs_lines >= 229.0))
    if use_das:
        res.update(tp.summarize_episode_das_stats(completed_das, tot_moves))
        res["total_low_das_moves"] = int(sum(int(d.lowDasMoves) for d in completed_das))
    if seam_eval is not None:
        full_proxy = scores + np.where(hit_cap_arr, seam_pts_by_game, 0.0)
        res["mean_seam_pts_cond"] = float(seam_pts_by_game[hit_cap_arr].mean()) if np.any(hit_cap_arr) else 0.0
        res["mean_full_proxy"] = float(full_proxy.mean())
        res["se_full_proxy"] = float(full_proxy.std(ddof=1) / math.sqrt(len(full_proxy))) if len(full_proxy) > 1 else 0.0
        res["median_full_proxy"] = float(np.median(full_proxy))
        res["max_full_proxy"] = float(full_proxy.max())
        if return_per_game_scores:
            res["per_game_full_proxy"] = full_proxy
    if return_per_game_scores:
        res["per_game_scores"] = scores
    if return_terminal_states:
        expected_term_surv = (~topped_out_arr) & (~hit_cap_arr)
        if term_surv_mask is None or not np.array_equal(term_surv_mask, expected_term_surv):
            rec_n = 0 if term_surv_mask is None else int(term_surv_mask.sum())
            raise RuntimeError(
                f"Terminal survival mask mismatch: recorded={rec_n} "
                f"vs summary={int(expected_term_surv.sum())}"
            )
        if np.any(topped_out_arr & hit_cap_arr):
            raise RuntimeError("Invalid episode state: both toppedOut and hitLineCap set")
        if (
            term_rows is None
            or term_lines is None
            or term_level is None
            or term_das is None
            or term_next_piece is None
        ):
            raise RuntimeError("Terminal state buffers were not initialized")
        res["per_game_topped_out"] = topped_out_arr
        res["per_game_hit_cap"] = hit_cap_arr
        res["per_game_lines"] = lines.astype(np.int32)
        res["per_game_pieces"] = pieces.astype(np.int32)
        res["per_game_seam_pts"] = seam_pts_by_game
        res["term_surv_mask"] = term_surv_mask
        res["term_rows"] = term_rows
        res["term_lines"] = term_lines
        res["term_level"] = term_level
        res["term_das"] = term_das
        res["term_next_piece"] = term_next_piece
    return res
