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

    lib.tr_dedup_boards.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
        c_i32_p,
        c_i32_p,
    ]
    lib.tr_dedup_boards.restype = ctypes.c_int

    lib.tr_dedup_boards_das.argtypes = [
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
    ]
    lib.tr_dedup_boards_das.restype = ctypes.c_int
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
    - selective_gap_2ply: if > 0 (for depth >= 3), only expand ply 3+ when Q2(best)-Q2(2nd) < thresh
      OR (selective_on_holes and holes > 0) OR max_h >= selective_min_h. If <= 0, 100% of moves expand.
    - selective_das_loss_2ply: if True (for depth == 2, input_speed == 'das_qt'), only expand ply-2
      when any top contender (top `selective_das_top_n` if > 0, else top `k1`) has
      `dasAfter < selective_das_thresh`, OR `q1_gap < selective_gap_1ply`, OR `max_h >= selective_min_h`,
      OR (`selective_on_holes` and `holes > 0`).
    - dedup: exact bit-identical (rows, lines, level[, das]) dedup before MPS inference.
    """

    name: str
    depth: int = 2
    k1: int = 0
    k1_deep: int = 0
    k2: int = 1
    k3: int = 1
    selective_gap_2ply: float = 0.0
    selective_gap_1ply: float = 0.0
    selective_das_loss_2ply: bool = False
    selective_das_thresh: int = tp.DAS_FULL_THRESHOLD
    selective_das_top_n: int = 0
    selective_min_h: int = 99
    selective_on_holes: bool = False
    dedup: bool = True
    max_parents_chunk: int = 768

    def validate(self) -> None:
        if self.depth not in (1, 2, 3, 4):
            raise ValueError(f"depth must be 1..4, got {self.depth}")
        if not math.isfinite(self.selective_gap_2ply) or self.selective_gap_2ply < 0.0:
            raise ValueError(f"selective_gap_2ply must be finite and >= 0, got {self.selective_gap_2ply}")
        if not math.isfinite(self.selective_gap_1ply) or self.selective_gap_1ply < 0.0:
            raise ValueError(f"selective_gap_1ply must be finite and >= 0, got {self.selective_gap_1ply}")
        if self.depth <= 2 and self.selective_gap_2ply > 0.0:
            raise ValueError("selective_gap_2ply > 0 is only valid for depth >= 3")
        if (self.selective_das_loss_2ply or self.selective_gap_1ply > 0.0) and self.depth != 2:
            raise ValueError("selective_das_loss_2ply / selective_gap_1ply are only valid for depth == 2")
        if self.selective_das_loss_2ply:
            if self.k1 < 2:
                raise ValueError("selective_das_loss_2ply=True requires k1 >= 2")
            if not (1 <= self.selective_das_thresh <= tp.DAS_MAX_CHARGE):
                raise ValueError(
                    f"selective_das_thresh must be in [1, {tp.DAS_MAX_CHARGE}], got {self.selective_das_thresh}"
                )
            if self.selective_das_top_n < 0 or self.selective_das_top_n > self.k1:
                raise ValueError(
                    f"selective_das_top_n must be in [0, k1={self.k1}], got {self.selective_das_top_n}"
                )
        if self.depth >= 3 and self.k1_deep == 1:
            raise ValueError("k1_deep == 1 is degenerate (cannot compare contenders); use 0 or >= 2")
        if self.k1 == 1 and self.depth >= 2:
            raise ValueError("k1 == 1 is degenerate for depth >= 2; use 0 (all) or >= 2")
        if self.max_parents_chunk <= 0:
            raise ValueError("max_parents_chunk must be > 0")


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
    model_use_das = tp.model_uses_das_globals(model)
    if (das is not None) != model_use_das:
        raise ValueError(
            f"eval_candidates_q_dedup mismatch: das is {'provided' if das is not None else 'None'} "
            f"vs model.global_dim={getattr(model, 'global_dim', tp.BASE_GLOBAL_DIM)}"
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
        if seam_eval.use_das_globals != model_use_das:
            raise ValueError(
                f"eval_candidates_q_dedup seam DAS mismatch: model_use_das={model_use_das} "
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
            uniq_idx = np.empty(raw_n, dtype=np.int32)
            inv_map = np.empty(raw_n, dtype=np.int32)
            if nt_das is not None:
                n_u = int(
                    lib.tr_dedup_boards_das(
                        raw_n,
                        nt_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                        nt_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        nt_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        nt_das.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        uniq_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        inv_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    )
                )
            else:
                n_u = int(
                    lib.tr_dedup_boards(
                        raw_n,
                        nt_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                        nt_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        nt_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        uniq_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        inv_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    )
                )
            if n_u <= 0:
                dedup_fn = "tr_dedup_boards_das" if nt_das is not None else "tr_dedup_boards"
                raise RuntimeError(f"{dedup_fn} failed (raw_n={raw_n}, rc={n_u})")
            if n_u == raw_n:
                u_rows, u_lines, u_level, u_das = nt_rows, nt_lines, nt_level, nt_das
            else:
                u_sel = uniq_idx[:n_u]
                u_rows, u_lines, u_level = nt_rows[u_sel], nt_lines[u_sel], nt_level[u_sel]
                u_das = nt_das[u_sel] if nt_das is not None else None
            all7_u = tp.infer_all7_values(
                model, fe, u_rows, u_lines, u_level, max_lines, device, max_batch, use_bf16,
                rem_horizon=rem_horizon, stationary=stationary, das_u8=u_das,
            )
            all7_u = np.clip(all7_u, np.float32(0.0), v_max_f)
            if value_mode == "next_piece":
                v_exp_u = np.einsum("uq,pq->up", all7_u, tp.NES_TRANSITION_PROB)
                v_cont[nt] = v_exp_u[inv_map, nt_piece]
            else:
                v_cont[nt] = all7_u[inv_map, nt_piece]
            uniq_n = n_u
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
    use_das = input_speed == "das_qt"
    num_p = int(par_lines.shape[0])
    if use_das and par_das is None:
        raise ValueError("eval_subtree_expectimax requires par_das when input_speed == 'das_qt'")
    if (not use_das) and par_das is not None:
        raise ValueError("eval_subtree_expectimax received par_das for non-DAS input_speed")
    if seam_eval is not None:
        if seam_eval.input_speed != input_speed or seam_eval.use_das_globals != use_das:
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
    use_das = eff_input_speed == "das_qt"
    if cfg.selective_das_loss_2ply and not use_das:
        raise ValueError("selective_das_loss_2ply=True requires input_speed='das_qt'")
    if tp.model_uses_das_globals(model) != use_das:
        raise ValueError(
            f"compute_deep_search_q_values mismatch: input_speed={eff_input_speed!r} "
            f"vs model.global_dim={getattr(model, 'global_dim', tp.BASE_GLOBAL_DIM)}"
        )
    if seam_eval is not None:
        if seam_eval.input_speed != eff_input_speed or seam_eval.use_das_globals != use_das:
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

    is_sel_2ply = (
        cfg.depth == 2
        and (
            cfg.selective_das_loss_2ply
            or cfg.selective_gap_1ply > 0.0
            or cfg.selective_min_h <= tp.BOARD_ROWS
            or cfg.selective_on_holes
        )
    )

    # Full 2-ply (depth==2, k1<=0, non-selective): expand ALL non-terminal ply-1 moves without ply-1 NN!
    if cfg.depth == 2 and cfg.k1 <= 0 and not is_sel_2ply:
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
    if cfg.depth == 2 and is_sel_2ply:
        need_stats = (cfg.selective_min_h <= tp.BOARD_ROWS) or cfg.selective_on_holes
        mh_board, nh_board = env.get_board_stats() if need_stats else (None, None)
        trig_games: list[tuple[int, np.ndarray]] = []
        nt_sel_list: list[int] = []
        for g in act_games:
            st = int(env.offsets[g])
            en = int(env.offsets[g + 1])
            cnt = en - st
            q_g = q1[st:en]
            if cfg.k1 <= 0 or cnt <= cfg.k1:
                cands = np.arange(st, en, dtype=np.int32)
            else:
                rel = np.argpartition(q_g, -cfg.k1)[-cfg.k1:]
                cands = (st + rel).astype(np.int32)
            trig = False
            if need_stats:
                assert mh_board is not None and nh_board is not None
                if (int(mh_board[g]) >= cfg.selective_min_h) or (
                    cfg.selective_on_holes and int(nh_board[g]) > 0
                ):
                    trig = True
            if (not trig) and cfg.selective_das_loss_2ply:
                if cfg.selective_das_top_n > 0 and cfg.selective_das_top_n < cands.size:
                    q_c = q1[cands]
                    top_rel = np.argpartition(q_c, -cfg.selective_das_top_n)[-cfg.selective_das_top_n:]
                    chk_cands = cands[top_rel]
                else:
                    chk_cands = cands
                if bool(np.any(env.das[chk_cands] < cfg.selective_das_thresh)):
                    trig = True
            if (not trig) and cfg.selective_gap_1ply > 0.0:
                top2 = np.partition(q_g, -2)[-2:]
                if float(top2[1] - top2[0]) < cfg.selective_gap_1ply:
                    trig = True
            if not trig:
                continue
            trig_games.append((int(g), cands))
            for c_idx in cands:
                if term1[c_idx] == 0:
                    nt_sel_list.append(int(c_idx))

        if stats is not None:
            stats.deep_moves_triggered += len(trig_games)
        if not trig_games:
            return q1
        q_out = q1.copy()
        for g, cands in trig_games:
            q_out[int(env.offsets[g]) : int(env.offsets[g + 1])] = np.float32(-1e9)
            q_out[cands] = q1[cands]  # preserves terminal ply-1 values
        nt_sel_arr = np.asarray(nt_sel_list, dtype=np.int32)
        if nt_sel_arr.size > 0:
            q2_nt = eval_subtree_expectimax(
                lib, model, fe,
                env.rows[nt_sel_arr], env.piece[nt_sel_arr], env.lines[nt_sel_arr],
                env.level[nt_sel_arr], r1_teq[nt_sel_arr],
                beam_widths=(0,),
                ply_idx=1,
                max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
                score_unit=score_unit, device=device, max_batch=max_batch, use_bf16=use_bf16,
                value_mode=value_mode, dedup=cfg.dedup, max_parents_chunk=cfg.max_parents_chunk,
                stats=stats, base_lines=eff_base_lines,
                seam_eval=seam_eval, rem_horizon=rem_horizon,
                input_speed=eff_input_speed, stationary=eff_stationary,
                par_das=env.das[nt_sel_arr] if use_das else None,
            )
            q_out[nt_sel_arr] = q2_nt
        return q_out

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

    # Decide which games trigger ply 3/4 and narrow contenders to top k1_deep by exact Q2
    mh_board = nh_board = None
    if cfg.selective_gap_2ply > 0.0:
        mh_board, nh_board = env.get_board_stats()

    deep_games_contenders: list[tuple[int, np.ndarray]] = []
    deep_nt_pos: list[int] = []
    deep_nt_global: list[int] = []

    for gi, g in enumerate(act_games):
        cands = game_cands_k1[gi]
        q2_c = q_out[cands]
        if cfg.selective_gap_2ply > 0.0:
            assert mh_board is not None and nh_board is not None
            trig = (int(mh_board[g]) >= cfg.selective_min_h) or (
                cfg.selective_on_holes and int(nh_board[g]) > 0
            )
            if not trig:
                top2 = np.partition(q2_c, -2)[-2:]
                if float(top2[1] - top2[0]) < cfg.selective_gap_2ply:
                    trig = True
            if not trig:
                continue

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
) -> dict[str, Any]:
    """Runs exact paired greedy evaluation under `DeepSearchConfig`.

    Optional `init_boards` is `(rows, lines, level, prev_piece)` or, in `das_qt` mode,
    `(rows, lines, level, prev_piece, das)` to start each game from a supplied board and DAS
    charge instead of empty board at line 0 (faithfully recording immediate spawn top-outs).
    """
    bind_deep_search_lib(lib)
    if input_speed not in tp.INPUT_SPEED_TO_CODE:
        raise ValueError(f"Unsupported input_speed={input_speed!r} (expected one of {tp.VALID_INPUT_SPEEDS})")
    use_das = input_speed == "das_qt"
    if tp.model_uses_das_globals(model) != use_das:
        raise ValueError(
            f"run_deep_eval mismatch: input_speed={input_speed!r} "
            f"vs model.global_dim={getattr(model, 'global_dim', tp.BASE_GLOBAL_DIM)}"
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
            q_vals = compute_deep_search_q_values(
                lib, env, total, model, fe, cfg,
                max_lines=max_lines, start_level=start_level, fixed_level=fixed_level,
                score_unit=score_unit, device=device, max_batch=max_batch, use_bf16=use_bf16,
                value_mode=value_mode, stats=stats, base_lines=base_lines,
                seam_eval=seam_eval, rem_horizon=eff_rem_horizon,
                input_speed=input_speed, stationary=stationary,
            )
            chosen, _ = env.select_boltzmann(q_vals, zero_t, 0.03, 0.40, top_k=5)
            if seam_eval is not None:
                act = np.flatnonzero(env.offsets[1:] > env.offsets[:-1])
                gidx = env.offsets[act] + chosen[act]
                cap_hits = np.flatnonzero(env.hit_line_cap[gidx] == 1)
                for j_i in cap_hits:
                    ci = int(gidx[j_i])
                    ho_games.append(int(act[j_i]))
                    ho_rows.append(env.rows[ci].copy())
                    ho_piece.append(int(env.piece[ci]))
                    ho_lines.append(int(env.lines[ci]))
                    if use_das:
                        ho_das.append(int(env.das[ci]))
            n_done = env.step(chosen, auto_reset=False)
            for i in range(n_done):
                cs = tp.EpisodeSummary()
                ctypes.memmove(ctypes.byref(cs), ctypes.byref(env.summaries[i]), ctypes.sizeof(tp.EpisodeSummary))
                completed.append(cs)
                if use_das:
                    cd = tp.EpisodeDasStats()
                    ctypes.memmove(ctypes.byref(cd), ctypes.byref(env.das_stats[i]), ctypes.sizeof(tp.EpisodeDasStats))
                    completed_das.append(cd)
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
    surv = float(100.0 * np.mean([1.0 if s.hitLineCap else 0.0 for s in completed]))
    tot_s = sum(int(s.singles) for s in completed)
    tot_d = sum(int(s.doubles) for s in completed)
    tot_t = sum(int(s.triples) for s in completed)
    tot_tet = sum(int(s.tetrises) for s in completed)
    tot_lc = max(1, tot_s + 2 * tot_d + 3 * tot_t + 4 * tot_tet)
    tot_moves = max(1, int(pieces.sum()))

    res: dict[str, Any] = {
        "name": cfg.name,
        "games": num_games,
        "mean_score": float(scores.mean()),
        "se_score": float(scores.std(ddof=1) / math.sqrt(len(scores))) if len(scores) > 1 else 0.0,
        "median_score": float(np.median(scores)),
        "p90_score": float(np.percentile(scores, 90)),
        "max_score": float(scores.max()),
        "surv_pct": surv,
        "trt_pct": float(400.0 * tot_tet / tot_lc),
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
    if use_das:
        res.update(tp.summarize_episode_das_stats(completed_das, tot_moves))
    if seam_eval is not None:
        surv_mask = np.array([bool(s.hitLineCap) for s in completed], dtype=bool)
        full_proxy = scores + np.where(surv_mask, seam_pts_by_game, 0.0)
        res["mean_seam_pts_cond"] = float(seam_pts_by_game[surv_mask].mean()) if np.any(surv_mask) else 0.0
        res["mean_full_proxy"] = float(full_proxy.mean())
        res["se_full_proxy"] = float(full_proxy.std(ddof=1) / math.sqrt(len(full_proxy))) if len(full_proxy) > 1 else 0.0
        res["median_full_proxy"] = float(np.median(full_proxy))
        res["max_full_proxy"] = float(full_proxy.max())
        if return_per_game_scores:
            res["per_game_full_proxy"] = full_proxy
    if return_per_game_scores:
        res["per_game_scores"] = scores
    return res
