#!/usr/bin/env python3
"""Engine 3: Python ctypes driver for C++ Batched Expectimax Chance MCTS (`chance_mcts.cpp`).

Runs lockstep multi-game Expectimax Chance MCTS across 100-150 concurrent games:
  - 1 expansion leaf per active game per iteration (~2,800-4,200 boards/MPS call, zero virtual loss)
  - Exact bit-identical `tr_dedup_boards` deduplication before batched 7-head MPS inference
  - Exact 2-ply equivalence when `num_sims == 7 * k_root`, `backup_mode == "max"`, and high `c_puct`.
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import deep_search as ds
import train_pilot as tp


def ensure_mcts_dylib() -> Path:
    src = Path(__file__).resolve().parent / "chance_mcts.cpp"
    dylib = tp.REPO_ROOT / "build" / "py_dylibs" / "libchance_mcts.dylib"
    deps = [
        src,
        tp.REPO_ROOT / "experimental" / "das_tablebase" / "core_20row.hpp",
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
            str(tp.REPO_ROOT),
            "-I",
            str(tp.REPO_ROOT / "src"),
            str(src),
            "-o",
            str(tmp_dylib),
        ]
        print(f"[build] {' '.join(cmd)}", flush=True)
        try:
            subprocess.run(cmd, cwd=tp.REPO_ROOT, check=True)
            os.replace(tmp_dylib, dylib)
        finally:
            if tmp_dylib.exists():
                tmp_dylib.unlink(missing_ok=True)
    return dylib


def load_mcts_lib() -> ctypes.CDLL:
    dylib = ensure_mcts_dylib()
    lib = ctypes.CDLL(str(dylib))
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.cmcts_create.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
    ]
    lib.cmcts_create.restype = ctypes.c_void_p

    lib.cmcts_destroy.argtypes = [ctypes.c_void_p]
    lib.cmcts_destroy.restype = None

    lib.cmcts_set_seam_enabled.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.cmcts_set_seam_enabled.restype = ctypes.c_int

    lib.cmcts_set_dead_leaf_cap.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    lib.cmcts_set_dead_leaf_cap.restype = ctypes.c_int

    lib.cmcts_get_dead_leaves.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
        c_i64_p,
    ]
    lib.cmcts_get_dead_leaves.restype = ctypes.c_int

    lib.cmcts_set_root_seam.argtypes = [ctypes.c_void_p, ctypes.c_int, c_f32_p]
    lib.cmcts_set_root_seam.restype = ctypes.c_int

    lib.cmcts_get_pending_seam.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        c_u16_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
    ]
    lib.cmcts_get_pending_seam.restype = ctypes.c_int

    lib.cmcts_apply_seam_payouts.argtypes = [ctypes.c_void_p, ctypes.c_int, c_f32_p]
    lib.cmcts_apply_seam_payouts.restype = ctypes.c_int

    lib.cmcts_reset_roots.argtypes = [
        ctypes.c_void_p,
        c_i32_p,
        c_i32_p,
        c_u16_p,
        c_u8_p,
        c_i32_p,
        c_i32_p,
        c_f32_p,
        c_u8_p,
        c_u8_p,
        c_f32_p,
    ]
    lib.cmcts_reset_roots.restype = ctypes.c_int

    lib.cmcts_select_and_expand_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
        c_i32_p,
    ]
    lib.cmcts_select_and_expand_batch.restype = ctypes.c_int

    lib.cmcts_select_and_expand_vloss_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
        c_i32_p,
        c_i32_p,
    ]
    lib.cmcts_select_and_expand_vloss_batch.restype = ctypes.c_int

    lib.cmcts_apply_evals_and_backup.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        c_f32_p,
    ]
    lib.cmcts_apply_evals_and_backup.restype = ctypes.c_int

    lib.cmcts_get_root_q.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        c_f32_p,
        c_i32_p,
    ]
    lib.cmcts_get_root_q.restype = ctypes.c_int

    lib.cmcts_get_root_v7.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        c_f32_p,
        c_i32_p,
    ]
    lib.cmcts_get_root_v7.restype = ctypes.c_int

    lib.cmcts_queue_floor_slots.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        c_u8_p,
        c_i32_p,
    ]
    lib.cmcts_queue_floor_slots.restype = ctypes.c_int

    lib.cmcts_expand_floor_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        c_u16_p,
        c_i32_p,
        c_i32_p,
        c_i32_p,
        c_i32_p,
    ]
    lib.cmcts_expand_floor_chunk.restype = ctypes.c_int
    return lib


@dataclass(frozen=True)
class ChanceMctsConfig:
    """Configuration for C++ Batched Expectimax Chance MCTS."""

    name: str = "mcts_s450"
    num_sims: int = 450      # Tree expansions per active game per move (~450 * 28 ≈ 12.6k evals/mv)
    k_root: int = 0          # Root move cap (<= 0 keeps ALL legal ply-1 moves; > 0 keeps top k_root)
    c_puct: float = 1.25     # Exploration constant on scale-normalized [0, 1] Q
    prior_temp: float = 0.25 # Softmax-Q temperature (Teq) for PUCT prior
    backup_mode: str = "max"  # exact Bellman max (mean backup is disproven)
    dedup: bool = True
    virtual_batch_size: int = 1  # > 1 enables intra-tree virtual-loss batching for batch_games=1

    def validate(self) -> None:
        if self.num_sims < 0:
            raise ValueError(f"num_sims must be >= 0, got {self.num_sims}")
        if self.k_root < 0 or self.k_root == 1:
            raise ValueError(f"k_root must be 0 (all) or >= 2, got {self.k_root}")
        if not math.isfinite(self.c_puct) or self.c_puct < 0.0:
            raise ValueError(f"c_puct must be finite and >= 0, got {self.c_puct}")
        if not math.isfinite(self.prior_temp) or self.prior_temp <= 0.0:
            raise ValueError(f"prior_temp must be finite and > 0, got {self.prior_temp}")
        if self.backup_mode != "max":
            raise ValueError(f"backup_mode must be 'max' (mean backup is disproven), got {self.backup_mode!r}")
        if self.virtual_batch_size < 1:
            raise ValueError(f"virtual_batch_size must be >= 1, got {self.virtual_batch_size}")

    @property
    def backup_mode_int(self) -> int:
        return 0


class CppBatchMcts:
    """RAII wrapper around C++ BatchMcts handle reusable across all moves of a game batch."""

    def __init__(
        self,
        mcts_lib: ctypes.CDLL,
        num_games: int,
        max_lines: int,
        start_level: int,
        fixed_level: bool,
        base_lines: int,
        score_unit: float,
        v_max: float,
        cfg: ChanceMctsConfig,
        *,
        seam_enabled: bool = False,
        dead_leaf_cap: int = 0,
        dead_leaf_seed: int = 0,
    ) -> None:
        cfg.validate()
        if dead_leaf_cap < 0:
            raise ValueError(f"dead_leaf_cap must be >= 0, got {dead_leaf_cap}")
        self.lib = mcts_lib
        self.num_games = int(num_games)
        self.max_lines = int(max_lines)
        self.start_level = int(start_level)
        self.fixed_level = bool(fixed_level)
        self.base_lines = int(base_lines)
        self.score_unit = float(score_unit)
        self.v_max = float(v_max)
        self.cfg = cfg
        self.seam_enabled = bool(seam_enabled)
        self.dead_leaf_cap = int(dead_leaf_cap)
        self.handle = mcts_lib.cmcts_create(
            self.num_games,
            int(max_lines),
            int(start_level),
            1 if fixed_level else 0,
            int(base_lines),
            float(score_unit),
            float(v_max),
            float(cfg.c_puct),
            float(cfg.prior_temp),
            int(cfg.backup_mode_int),
        )
        if not self.handle:
            raise RuntimeError("cmcts_create failed")
        if self.seam_enabled:
            rc_s = int(mcts_lib.cmcts_set_seam_enabled(self.handle, 1))
            if rc_s != 0:
                mcts_lib.cmcts_destroy(self.handle)
                self.handle = None
                raise RuntimeError(f"cmcts_set_seam_enabled failed (rc={rc_s})")
        if self.dead_leaf_cap > 0:
            rc_d = int(
                mcts_lib.cmcts_set_dead_leaf_cap(
                    self.handle,
                    self.dead_leaf_cap,
                    ctypes.c_uint64(int(dead_leaf_seed) & ((1 << 64) - 1)),
                )
            )
            if rc_d != 0:
                mcts_lib.cmcts_destroy(self.handle)
                self.handle = None
                raise RuntimeError(f"cmcts_set_dead_leaf_cap failed (rc={rc_d})")
        max_out = max(self.num_games * tp.MAX_PLACEMENTS, 6144)
        self.buf_rows = np.empty((max_out, tp.BOARD_ROWS), dtype=np.uint16)
        self.buf_lines = np.empty(max_out, dtype=np.int32)
        self.buf_level = np.empty(max_out, dtype=np.int32)
        self.max_out = max_out
        self.seam_buf_rows = np.empty((64, tp.BOARD_ROWS), dtype=np.uint16)
        self.seam_buf_prev = np.empty(64, dtype=np.uint8)
        self.seam_buf_lines = np.empty(64, dtype=np.int32)
        d_cap = max(1, self.dead_leaf_cap)
        self.dead_buf_rows = np.empty((d_cap, tp.BOARD_ROWS), dtype=np.uint16)
        self.dead_buf_lines = np.empty(d_cap, dtype=np.int32)
        self.dead_buf_level = np.empty(d_cap, dtype=np.int32)

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.cmcts_destroy(self.handle)
            self.handle = None

    def __enter__(self) -> "CppBatchMcts":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def _infer_all7_dedup(
    env_lib: ctypes.CDLL,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    rows: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    *,
    max_lines: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    dedup: bool,
    stats: ds.SearchStats | None,
    ply_idx: int,
    rem_horizon: int | None,
) -> np.ndarray:
    """Evaluates (N, 7) values with bit-exact (rows, lines, level) deduplication."""
    raw_n = int(lines.shape[0])
    if raw_n == 0:
        return np.empty((0, tp.NUM_PIECES), dtype=np.float32)

    rows_c = np.ascontiguousarray(rows, dtype=np.uint16)
    lines_c = np.ascontiguousarray(lines, dtype=np.int32)
    level_c = np.ascontiguousarray(level, dtype=np.int32)

    if dedup and raw_n > 1:
        uniq_idx = np.empty(raw_n, dtype=np.int32)
        inv_map = np.empty(raw_n, dtype=np.int32)
        n_u = int(
            env_lib.tr_dedup_boards(
                raw_n,
                rows_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                lines_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                level_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                uniq_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                inv_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        )
        if n_u <= 0:
            raise RuntimeError(f"tr_dedup_boards failed (raw_n={raw_n}, rc={n_u})")
        if n_u == raw_n:
            u_rows, u_lines, u_level = rows_c, lines_c, level_c
        else:
            u_sel = uniq_idx[:n_u]
            u_rows, u_lines, u_level = rows_c[u_sel], lines_c[u_sel], level_c[u_sel]
        all7_u = tp.infer_all7_values(
            model, fe, u_rows, u_lines, u_level, max_lines, device, max_batch, use_bf16,
            rem_horizon=rem_horizon,
        )
        out = all7_u[inv_map] if n_u < raw_n else all7_u
        uniq_n = n_u
    else:
        out = tp.infer_all7_values(
            model, fe, rows_c, lines_c, level_c, max_lines, device, max_batch, use_bf16,
            rem_horizon=rem_horizon,
        )
        uniq_n = raw_n

    if stats is not None:
        stats.record(ply_idx, raw_n, uniq_n)
    return np.ascontiguousarray(out, dtype=np.float32)


_NULL_U16_P = ctypes.POINTER(ctypes.c_uint16)()
_NULL_U8_P = ctypes.POINTER(ctypes.c_uint8)()
_NULL_I32_P = ctypes.POINTER(ctypes.c_int32)()


def _eval_seam_handoffs_dedup(
    seam_eval: tp.SeamPayoutEvaluator,
    rows_u16: np.ndarray,
    prev_piece_u8: np.ndarray,
    lines_i32: np.ndarray,
    max_lines: int,
    score_unit: float,
) -> np.ndarray:
    """Evaluates seam handoffs with exact row deduplication for stationary seams."""
    n = int(rows_u16.shape[0])
    if n <= 1 or not seam_eval.stationary:
        return np.ascontiguousarray(
            seam_eval.eval_handoffs(rows_u16, prev_piece_u8, lines_i32, max_lines, score_unit),
            dtype=np.float32,
        )
    # For stationary seams, NN v7 depends strictly on board rows; prev_piece only weights the dot product.
    rows_c = np.ascontiguousarray(rows_u16, dtype=np.uint16)
    lines_c = np.ascontiguousarray(lines_i32, dtype=np.int32)
    prev_c = np.ascontiguousarray(prev_piece_u8, dtype=np.uint8)
    raw_view = rows_c.view(np.dtype((np.void, rows_c.shape[1] * 2))).ravel()
    _, first_idx, inv_idx = np.unique(raw_view, return_index=True, return_inverse=True)
    if int(first_idx.size) == n:
        return np.ascontiguousarray(
            seam_eval.eval_handoffs(rows_c, prev_c, lines_c, max_lines, score_unit),
            dtype=np.float32,
        )
    u_rows = rows_c[first_idx]
    u_lines = lines_c[first_idx]
    u_levels = np.full(int(first_idx.size), seam_eval.start_level, dtype=np.int32)
    u_local_lines = np.zeros(int(first_idx.size), dtype=np.int32)
    spawn_alive = (
        ((u_rows[:, 0:1] & tp.NES_SPAWN_ROW0_MASK[None, :]) == 0)
        & ((u_rows[:, 1:2] & tp.NES_SPAWN_ROW1_MASK[None, :]) == 0)
    )
    if not bool(spawn_alive.any()):
        return np.zeros(n, dtype=np.float32)
    with torch.inference_mode():
        raw7_u = tp.infer_all7_values(
            seam_eval.model, seam_eval.fe, u_rows, u_local_lines, u_levels,
            seam_eval.max_lines, seam_eval.device, seam_eval.max_batch, seam_eval.use_bf16,
            rem_horizon=seam_eval.rem_horizon, stationary=True,
        )
    v7_u = np.where(spawn_alive, np.clip(raw7_u, 0.0, float(seam_eval.model.head.v_max)), np.float32(0.0))
    v7_all = v7_u[inv_idx]
    probs = tp.NES_TRANSITION_PROB[prev_c.astype(np.intp)]
    exp_v = (v7_all * probs).sum(axis=1, dtype=np.float32)
    unit_ratio = np.float32(seam_eval.score_unit / float(score_unit))
    return np.ascontiguousarray(exp_v * unit_ratio, dtype=np.float32)


def _apply_pending_seam_if_any(
    mcts: CppBatchMcts,
    seam_eval: tp.SeamPayoutEvaluator | None,
    *,
    max_lines: int,
    score_unit: float,
) -> None:
    """Evaluates and applies continuation seam payouts for any pending cap-crossing MCTS nodes."""
    if seam_eval is None:
        return
    n_seam = int(
        mcts.lib.cmcts_get_pending_seam(
            mcts.handle, 0, _NULL_U16_P, _NULL_U8_P, _NULL_I32_P, _NULL_I32_P,
        )
    )
    if n_seam < 0:
        raise RuntimeError(f"cmcts_get_pending_seam (query) failed (rc={n_seam})")
    if n_seam == 0:
        return
    if n_seam > int(mcts.seam_buf_lines.shape[0]):
        cap = max(n_seam, int(mcts.seam_buf_lines.shape[0]) * 2)
        mcts.seam_buf_rows = np.empty((cap, tp.BOARD_ROWS), dtype=np.uint16)
        mcts.seam_buf_prev = np.empty(cap, dtype=np.uint8)
        mcts.seam_buf_lines = np.empty(cap, dtype=np.int32)
    rc_g = int(
        mcts.lib.cmcts_get_pending_seam(
            mcts.handle,
            n_seam,
            mcts.seam_buf_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            mcts.seam_buf_prev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            mcts.seam_buf_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            _NULL_I32_P,
        )
    )
    if rc_g != n_seam:
        raise RuntimeError(f"cmcts_get_pending_seam (copy) failed (rc={rc_g}, expected={n_seam})")
    payouts = _eval_seam_handoffs_dedup(
        seam_eval,
        mcts.seam_buf_rows[:n_seam],
        mcts.seam_buf_prev[:n_seam],
        mcts.seam_buf_lines[:n_seam],
        max_lines,
        score_unit,
    )
    rc_a = int(
        mcts.lib.cmcts_apply_seam_payouts(
            mcts.handle,
            n_seam,
            payouts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    )
    if rc_a != 0:
        raise RuntimeError(f"cmcts_apply_seam_payouts failed (rc={rc_a}, n_seam={n_seam})")


def compute_chance_mcts_q_values(
    env_lib: ctypes.CDLL,
    mcts: CppBatchMcts,
    env: tp.CppBatchEnv,
    total: int,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    *,
    max_lines: int,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool = False,
    stats: ds.SearchStats | None = None,
    rem_horizon: int | None = None,
    out_visits: np.ndarray | None = None,
    seam_eval: tp.SeamPayoutEvaluator | None = None,
) -> np.ndarray:
    """Runs C++ Batched Expectimax Chance MCTS across all active games in `env`."""
    ds.bind_deep_search_lib(env_lib)
    cfg = mcts.cfg
    if bool(mcts.seam_enabled) != (seam_eval is not None):
        raise ValueError(
            f"mcts.seam_enabled={mcts.seam_enabled} does not match seam_eval is not None ({seam_eval is not None})"
        )
    if seam_eval is not None:
        seam_eval.validate_caller_regime(
            mcts.start_level, mcts.fixed_level, mcts.base_lines, int(max_lines),
            caller_input_speed="10hz", caller_use_das=False, caller_name="chance_mcts",
        )
    if mcts.num_games != int(env.num_games):
        raise ValueError(f"mcts.num_games ({mcts.num_games}) != env.num_games ({env.num_games})")
    if int(max_lines) != mcts.max_lines:
        raise ValueError(f"max_lines ({max_lines}) != mcts.max_lines ({mcts.max_lines})")
    if int(env.base_lines) != mcts.base_lines:
        raise ValueError(f"env.base_lines ({env.base_lines}) != mcts.base_lines ({mcts.base_lines})")
    if abs(float(score_unit) - mcts.score_unit) > 1e-3:
        raise ValueError(f"score_unit ({score_unit}) != mcts.score_unit ({mcts.score_unit})")
    if abs(float(model.head.v_max) - mcts.v_max) > 1e-3:
        raise ValueError(f"model.head.v_max ({float(model.head.v_max)}) != mcts.v_max ({mcts.v_max})")
    max_total = int(env.offsets[env.num_games])
    if total < 0 or total > max_total:
        raise ValueError(f"total ({total}) out of bounds [0, {max_total}]")
    if out_visits is not None:
        if (
            out_visits.ndim != 1
            or out_visits.dtype != np.int32
            or not out_visits.flags.c_contiguous
            or int(out_visits.shape[0]) < total
        ):
            raise ValueError(
                f"out_visits must be 1D contiguous int32 with len >= {total}, "
                f"got shape={out_visits.shape}, dtype={out_visits.dtype}, c_contig={out_visits.flags.c_contiguous}"
            )
    if total == 0:
        return np.empty(0, dtype=np.float32)

    counts = env.offsets[1:] - env.offsets[:-1]
    act_games = np.flatnonzero(counts >= 2)
    if stats is not None:
        stats.moves_total += int(act_games.size)

    # Step 1: Evaluate all non-terminal ply-1 boards with 7-head NN (exact root initialization)
    term1 = env.terminal[:total]
    nt1 = np.flatnonzero(term1 == 0)
    v7_full = np.zeros((total, tp.NUM_PIECES), dtype=np.float32)
    if nt1.size > 0:
        v7_nt = _infer_all7_dedup(
            env_lib, model, fe,
            env.rows[nt1], env.lines[nt1], env.level[nt1],
            max_lines=max_lines, device=device, max_batch=max_batch, use_bf16=use_bf16,
            dedup=cfg.dedup, stats=stats, ply_idx=0, rem_horizon=rem_horizon,
        )
        v7_full[nt1] = v7_nt

    v_max_f = np.float32(model.head.v_max)
    r1_teq = env.reward[:total] * np.float32(1.0 / score_unit)

    # Compute 1-ply Q for optional k_root pruning (and single-move / num_sims==0 fallback)
    q1 = r1_teq.copy()
    hit1 = env.hit_line_cap[:total]
    dead1 = (term1 == 1) & (hit1 == 0)
    if np.any(dead1):
        q1[dead1] += np.float32(tp.DEAD_SPAWN_TIEBREAK)
    seam_payout_all = np.zeros(total, dtype=np.float32)
    if seam_eval is not None:
        seam1 = np.flatnonzero((term1 == 1) & (hit1 == 1))
        if seam1.size > 0:
            sp1 = seam_eval.eval_handoffs(
                env.rows[seam1], env.piece[seam1], env.lines[seam1], int(max_lines), float(score_unit)
            )
            seam_payout_all[seam1] = sp1
            q1[seam1] += sp1
    if nt1.size > 0:
        v7_clip = np.clip(v7_full[nt1], np.float32(0.0), v_max_f)
        probs1 = tp.NES_TRANSITION_PROB[env.piece[nt1].astype(np.intp)]
        q1[nt1] += (v7_clip * probs1).sum(axis=1, dtype=np.float32)

    if act_games.size == 0 or cfg.num_sims == 0:
        if out_visits is not None:
            out_visits[:total].fill(0)
        return q1

    if stats is not None:
        stats.deep_moves_triggered += int(act_games.size)

    # Build root candidate lists (either all legal moves if k_root <= 0, or top k_root by q1)
    num_g = mcts.num_games
    root_offs = np.empty(num_g + 1, dtype=np.int32)
    sel_chunks: list[np.ndarray] = []
    cur = 0
    for g in range(num_g):
        root_offs[g] = cur
        st, en = int(env.offsets[g]), int(env.offsets[g + 1])
        cnt = en - st
        if cnt <= 0:
            continue
        if cfg.k_root <= 0 or cnt <= cfg.k_root or cnt == 1:
            sel = np.arange(st, en, dtype=np.int32)
        else:
            rel = np.argpartition(q1[st:en], -cfg.k_root)[-cfg.k_root:]
            sel = (st + rel).astype(np.int32)
        sel_chunks.append(sel)
        cur += int(sel.size)
    root_offs[num_g] = cur

    sel_idx = np.concatenate(sel_chunks, axis=0) if sel_chunks else np.empty(0, dtype=np.int32)
    r_rows = np.ascontiguousarray(env.rows[sel_idx], dtype=np.uint16)
    r_piece = np.ascontiguousarray(env.piece[sel_idx], dtype=np.uint8)
    r_lines = np.ascontiguousarray(env.lines[sel_idx], dtype=np.int32)
    r_level = np.ascontiguousarray(env.level[sel_idx], dtype=np.int32)
    r_rew = np.ascontiguousarray(env.reward[sel_idx], dtype=np.float32)
    r_term = np.ascontiguousarray(env.terminal[sel_idx], dtype=np.uint8)
    r_hit = np.ascontiguousarray(env.hit_line_cap[sel_idx], dtype=np.uint8)
    r_v7 = np.ascontiguousarray(v7_full[sel_idx], dtype=np.float32)

    rc = int(
        mcts.lib.cmcts_reset_roots(
            mcts.handle,
            root_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sel_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            r_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            r_piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            r_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            r_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            r_rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            r_term.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            r_hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            r_v7.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    )
    if rc != 0:
        raise RuntimeError(f"cmcts_reset_roots failed (rc={rc})")
    if seam_eval is not None:
        rc_rs = int(
            mcts.lib.cmcts_set_root_seam(
                mcts.handle,
                total,
                seam_payout_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if rc_rs != 0:
            raise RuntimeError(f"cmcts_set_root_seam failed (rc={rc_rs})")

    # Step 2: Run num_sims lockstep tree expansion + MPS batch eval + backup iterations
    pending_leaves = ctypes.c_int32(0)
    rows_ptr = mcts.buf_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    lines_ptr = mcts.buf_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    level_ptr = mcts.buf_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

    v_batch = int(cfg.virtual_batch_size)
    if v_batch > 1:
        sims_consumed_c = ctypes.c_int32(0)
        sims_done = 0
        while sims_done < cfg.num_sims:
            want_l = min(v_batch, cfg.num_sims - sims_done)
            n_nt = int(
                mcts.lib.cmcts_select_and_expand_vloss_batch(
                    mcts.handle,
                    want_l,
                    mcts.max_out,
                    rows_ptr,
                    lines_ptr,
                    level_ptr,
                    ctypes.byref(pending_leaves),
                    ctypes.byref(sims_consumed_c),
                )
            )
            if n_nt < 0:
                raise RuntimeError(f"cmcts_select_and_expand_vloss_batch failed (rc={n_nt})")
            consumed = int(sims_consumed_c.value)
            if consumed == 0:
                break
            if n_nt > 0:
                v7_leaf = _infer_all7_dedup(
                    env_lib, model, fe,
                    mcts.buf_rows[:n_nt], mcts.buf_lines[:n_nt], mcts.buf_level[:n_nt],
                    max_lines=max_lines, device=device, max_batch=max_batch, use_bf16=use_bf16,
                    dedup=cfg.dedup, stats=stats, ply_idx=1, rem_horizon=rem_horizon,
                )
                v7_ptr = v7_leaf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            else:
                v7_ptr = ctypes.POINTER(ctypes.c_float)()
            _apply_pending_seam_if_any(mcts, seam_eval, max_lines=int(max_lines), score_unit=float(score_unit))
            rc_b = int(mcts.lib.cmcts_apply_evals_and_backup(mcts.handle, n_nt, v7_ptr))
            if rc_b != 0:
                raise RuntimeError(f"cmcts_apply_evals_and_backup failed (rc={rc_b}, n_nt={n_nt})")
            sims_done += consumed
    else:
        for _ in range(cfg.num_sims):
            n_nt = int(
                mcts.lib.cmcts_select_and_expand_batch(
                    mcts.handle,
                    mcts.max_out,
                    rows_ptr,
                    lines_ptr,
                    level_ptr,
                    ctypes.byref(pending_leaves),
                )
            )
            if n_nt < 0:
                raise RuntimeError(f"cmcts_select_and_expand_batch failed (rc={n_nt})")
            if pending_leaves.value == 0:
                continue

            if n_nt > 0:
                v7_leaf = _infer_all7_dedup(
                    env_lib, model, fe,
                    mcts.buf_rows[:n_nt], mcts.buf_lines[:n_nt], mcts.buf_level[:n_nt],
                    max_lines=max_lines, device=device, max_batch=max_batch, use_bf16=use_bf16,
                    dedup=cfg.dedup, stats=stats, ply_idx=1, rem_horizon=rem_horizon,
                )
                v7_ptr = v7_leaf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            else:
                v7_ptr = ctypes.POINTER(ctypes.c_float)()

            _apply_pending_seam_if_any(mcts, seam_eval, max_lines=int(max_lines), score_unit=float(score_unit))
            rc_b = int(mcts.lib.cmcts_apply_evals_and_backup(mcts.handle, n_nt, v7_ptr))
            if rc_b != 0:
                raise RuntimeError(f"cmcts_apply_evals_and_backup failed (rc={rc_b}, n_nt={n_nt})")

    # Step 3: Gather final root Q values (un-expanded moves stay masked at -1e9)
    q_out = np.full(total, -1e9, dtype=np.float32)
    vis_ptr = (
        out_visits.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        if out_visits is not None
        else ctypes.POINTER(ctypes.c_int32)()
    )
    if out_visits is not None:
        out_visits[:total].fill(0)
    rc_g = int(
        mcts.lib.cmcts_get_root_q(
            mcts.handle,
            total,
            q_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vis_ptr,
        )
    )
    if rc_g != 0:
        raise RuntimeError(f"cmcts_get_root_q failed (rc={rc_g})")
    return q_out


def _reduce_per_piece_max_np(
    slot_off: np.ndarray,
    q_child: np.ndarray,
    num_parents: int,
    v_max: float,
) -> np.ndarray:
    """Exact per-piece ply-2 max over contiguous slots (0.0 for empty/dead slots)."""
    v7 = np.zeros((num_parents, tp.NUM_PIECES), dtype=np.float32)
    n_slots = num_parents * tp.NUM_PIECES
    if n_slots == 0 or q_child.size == 0:
        return v7
    starts = slot_off[:n_slots]
    ends = slot_off[1 : n_slots + 1]
    non_empty = np.flatnonzero(ends > starts)
    if non_empty.size == 0:
        return v7
    last_end = int(ends[non_empty[-1]])
    seg_max = np.maximum.reduceat(q_child[:last_end], starts[non_empty])
    v7.reshape(-1)[non_empty] = np.clip(seg_max, 0.0, float(v_max)).astype(np.float32, copy=False)
    return v7


def compute_chance_mcts_with_7head(
    env_lib: ctypes.CDLL,
    mcts: CppBatchMcts,
    env: tp.CppBatchEnv,
    total: int,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    *,
    k_keep: int,
    max_lines: int,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool = False,
    stats: ds.SearchStats | None = None,
    rem_horizon: int | None = None,
    max_parents_chunk: int = 1024,
    forced_extra_local: np.ndarray | None = None,
    extra_rand_prob: float = 0.0,
    rng: np.random.Generator | None = None,
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    seam_payout_out: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    dict[str, int],
]:
    """Runs pure MCTS on top-k_root, then finishes a 2-ply floor on kept (+ optional extra) cands.

    Design invariants:
      - Forced burst/random extra candidates are NEVER injected into the MCTS root before search
        so root `Q_min` normalization inside `selectDecisionAction` is 100% undistorted.
      - All unvisited spawn-alive (kept_cand, piece) slots (including forced single-move `cnt==1`
        games) are expanded in a single chunked batched floor pass so every kept entry has
        `nPiece[q] >= 1` (at least exact 2-ply backup).
      - Kept candidates are re-sorted descending by post-floor MCTS Q; terminal candidates are
        zeroed on all 7 heads so `d_q2` equals `imm + E_q[b_v7]` (+ dead tiebreak or seam payout) algebraically.

    Returns `(q1, q_post_masked, records, floor_info)` where each record is:
      `(game_idx, cands_sorted, v7_sorted, pre_visits_sorted, pre_npiece_sorted, pre_q_sorted)`.
    """
    ds.bind_deep_search_lib(env_lib)
    cfg = mcts.cfg
    if k_keep < 2:
        raise ValueError(f"k_keep must be >= 2, got {k_keep}")
    if cfg.k_root > 0 and cfg.k_root < k_keep:
        raise ValueError(f"mcts k_root ({cfg.k_root}) must be 0 or >= k_keep ({k_keep})")
    if not math.isfinite(extra_rand_prob) or not (0.0 <= extra_rand_prob <= 1.0):
        raise ValueError(f"extra_rand_prob must be finite in [0, 1], got {extra_rand_prob}")
    if extra_rand_prob > 0.0 and rng is None:
        raise ValueError("rng is required when extra_rand_prob > 0")
    if mcts.num_games != int(env.num_games):
        raise ValueError(f"mcts.num_games ({mcts.num_games}) != env.num_games ({env.num_games})")
    if int(max_lines) != mcts.max_lines:
        raise ValueError(f"max_lines ({max_lines}) != mcts.max_lines ({mcts.max_lines})")
    if int(env.base_lines) != mcts.base_lines:
        raise ValueError(f"env.base_lines ({env.base_lines}) != mcts.base_lines ({mcts.base_lines})")
    if abs(float(score_unit) - mcts.score_unit) > 1e-3:
        raise ValueError(f"score_unit ({score_unit}) != mcts.score_unit ({mcts.score_unit})")
    if abs(float(model.head.v_max) - mcts.v_max) > 1e-3:
        raise ValueError(f"model.head.v_max ({float(model.head.v_max)}) != mcts.v_max ({mcts.v_max})")
    if bool(mcts.seam_enabled) != (seam_eval is not None):
        raise ValueError(
            f"mcts.seam_enabled={mcts.seam_enabled} does not match seam_eval is not None ({seam_eval is not None})"
        )
    if seam_eval is not None:
        seam_eval.validate_caller_regime(
            mcts.start_level, mcts.fixed_level, mcts.base_lines, int(max_lines),
            caller_input_speed="10hz", caller_use_das=False, caller_name="chance_mcts_with_7head",
        )
    if seam_payout_out is not None:
        if (
            seam_payout_out.ndim != 1
            or seam_payout_out.dtype != np.float32
            or not seam_payout_out.flags.c_contiguous
            or not seam_payout_out.flags.writeable
            or int(seam_payout_out.shape[0]) < total
        ):
            raise ValueError(
                f"seam_payout_out must be writeable 1D contiguous float32 with len >= {total}, "
                f"got shape={seam_payout_out.shape}, dtype={seam_payout_out.dtype}, writeable={seam_payout_out.flags.writeable}"
            )
    if max_batch <= 0:
        raise ValueError(f"max_batch must be > 0, got {max_batch}")
    if max_parents_chunk <= 0:
        raise ValueError(f"max_parents_chunk must be > 0, got {max_parents_chunk}")
    if forced_extra_local is not None and int(forced_extra_local.shape[0]) != mcts.num_games:
        raise ValueError(
            f"forced_extra_local len ({forced_extra_local.shape[0]}) != num_games ({mcts.num_games})"
        )
    max_total = int(env.offsets[env.num_games])
    if total < 0 or total > max_total:
        raise ValueError(f"total ({total}) out of bounds [0, {max_total}]")
    if total == 0:
        return (
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            [],
            {"floor_leaves": 0, "floor_boards": 0, "outside_extra": 0},
        )

    counts = env.offsets[1:] - env.offsets[:-1]
    act_games = np.flatnonzero(counts >= 1)
    multi_games = np.flatnonzero(counts >= 2)
    if stats is not None:
        stats.moves_total += int(multi_games.size)

    # Step 1: Evaluate all non-terminal ply-1 boards with 7-head NN
    term1 = env.terminal[:total]
    hit1 = env.hit_line_cap[:total]
    nt1 = np.flatnonzero(term1 == 0)
    v7_full_1ply = np.zeros((total, tp.NUM_PIECES), dtype=np.float32)
    if nt1.size > 0:
        v7_full_1ply[nt1] = _infer_all7_dedup(
            env_lib, model, fe,
            env.rows[nt1], env.lines[nt1], env.level[nt1],
            max_lines=max_lines, device=device, max_batch=max_batch, use_bf16=use_bf16,
            dedup=cfg.dedup, stats=stats, ply_idx=0, rem_horizon=rem_horizon,
        )

    v_max_f = float(model.head.v_max)
    r1_teq = env.reward[:total] * np.float32(1.0 / score_unit)
    q1 = r1_teq.copy()
    dead1 = (term1 == 1) & (hit1 == 0)
    if np.any(dead1):
        q1[dead1] += np.float32(tp.DEAD_SPAWN_TIEBREAK)
    seam_payout_all = seam_payout_out[:total] if seam_payout_out is not None else np.zeros(total, dtype=np.float32)
    seam_payout_all.fill(0.0)
    if seam_eval is not None:
        seam1 = np.flatnonzero((term1 == 1) & (hit1 == 1))
        if seam1.size > 0:
            sp1 = seam_eval.eval_handoffs(
                env.rows[seam1], env.piece[seam1], env.lines[seam1], int(max_lines), float(score_unit)
            )
            seam_payout_all[seam1] = sp1
            q1[seam1] += sp1
    if nt1.size > 0:
        v7_clip = np.clip(v7_full_1ply[nt1], np.float32(0.0), np.float32(v_max_f))
        probs1 = tp.NES_TRANSITION_PROB[env.piece[nt1].astype(np.intp)]
        q1[nt1] += (v7_clip * probs1).sum(axis=1, dtype=np.float32)

    if stats is not None and multi_games.size > 0 and cfg.num_sims > 0:
        stats.deep_moves_triggered += int(multi_games.size)

    # Initialize roots for ALL active games (including cnt==1 so forced moves get exact 2-ply floor!)
    num_g = mcts.num_games
    root_offs = np.empty(num_g + 1, dtype=np.int32)
    sel_chunks: list[np.ndarray] = []
    cur = 0
    for g in range(num_g):
        root_offs[g] = cur
        st, en = int(env.offsets[g]), int(env.offsets[g + 1])
        cnt = en - st
        if cnt <= 0:
            continue
        if cfg.k_root <= 0 or cnt <= cfg.k_root or cnt == 1:
            sel = np.arange(st, en, dtype=np.int32)
        else:
            rel = np.argpartition(q1[st:en], -cfg.k_root)[-cfg.k_root:]
            best_rel = int(np.argmax(q1[st:en]))
            if best_rel not in rel:
                rel[int(np.argmin(q1[st + rel]))] = best_rel
            sel = (st + rel).astype(np.int32)
        sel_chunks.append(sel)
        cur += int(sel.size)
    root_offs[num_g] = cur

    sel_idx = np.concatenate(sel_chunks, axis=0) if sel_chunks else np.empty(0, dtype=np.int32)
    r_rows = np.ascontiguousarray(env.rows[sel_idx], dtype=np.uint16)
    r_piece = np.ascontiguousarray(env.piece[sel_idx], dtype=np.uint8)
    r_lines = np.ascontiguousarray(env.lines[sel_idx], dtype=np.int32)
    r_level = np.ascontiguousarray(env.level[sel_idx], dtype=np.int32)
    r_rew = np.ascontiguousarray(env.reward[sel_idx], dtype=np.float32)
    r_term = np.ascontiguousarray(env.terminal[sel_idx], dtype=np.uint8)
    r_hit = np.ascontiguousarray(env.hit_line_cap[sel_idx], dtype=np.uint8)
    r_v7 = np.ascontiguousarray(v7_full_1ply[sel_idx], dtype=np.float32)

    rc = int(
        mcts.lib.cmcts_reset_roots(
            mcts.handle,
            root_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sel_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            r_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            r_piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            r_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            r_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            r_rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            r_term.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            r_hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            r_v7.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
    )
    if rc != 0:
        raise RuntimeError(f"cmcts_reset_roots failed (rc={rc})")
    if seam_eval is not None:
        rc_rs = int(
            mcts.lib.cmcts_set_root_seam(
                mcts.handle,
                total,
                seam_payout_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if rc_rs != 0:
            raise RuntimeError(f"cmcts_set_root_seam failed (rc={rc_rs})")

    # Step 2: Run pure MCTS simulations strictly over top-k_root
    pending_leaves = ctypes.c_int32(0)
    rows_ptr = mcts.buf_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    lines_ptr = mcts.buf_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    level_ptr = mcts.buf_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

    if multi_games.size > 0 and cfg.num_sims > 0:
        for _ in range(cfg.num_sims):
            n_nt = int(
                mcts.lib.cmcts_select_and_expand_batch(
                    mcts.handle,
                    mcts.max_out,
                    rows_ptr,
                    lines_ptr,
                    level_ptr,
                    ctypes.byref(pending_leaves),
                )
            )
            if n_nt < 0:
                raise RuntimeError(f"cmcts_select_and_expand_batch failed (rc={n_nt})")
            if pending_leaves.value == 0:
                continue
            if n_nt > 0:
                v7_leaf = _infer_all7_dedup(
                    env_lib, model, fe,
                    mcts.buf_rows[:n_nt], mcts.buf_lines[:n_nt], mcts.buf_level[:n_nt],
                    max_lines=max_lines, device=device, max_batch=max_batch, use_bf16=use_bf16,
                    dedup=cfg.dedup, stats=stats, ply_idx=1, rem_horizon=rem_horizon,
                )
                v7_ptr = v7_leaf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            else:
                v7_ptr = ctypes.POINTER(ctypes.c_float)()
            _apply_pending_seam_if_any(mcts, seam_eval, max_lines=int(max_lines), score_unit=float(score_unit))
            rc_b = int(mcts.lib.cmcts_apply_evals_and_backup(mcts.handle, n_nt, v7_ptr))
            if rc_b != 0:
                raise RuntimeError(f"cmcts_apply_evals_and_backup failed (rc={rc_b}, n_nt={n_nt})")

    # Snapshot pre-floor root Q, visits, and per-piece visit counts for diagnostics
    q_pre = np.full(total, -1e9, dtype=np.float32)
    vis_pre = np.zeros(total, dtype=np.int32)
    v7_pre = np.zeros((total, tp.NUM_PIECES), dtype=np.float32)
    npiece_pre = np.zeros((total, tp.NUM_PIECES), dtype=np.int32)
    if int(
        mcts.lib.cmcts_get_root_q(
            mcts.handle,
            total,
            q_pre.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vis_pre.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    ) != 0:
        raise RuntimeError("cmcts_get_root_q (pre-floor) failed")
    if int(
        mcts.lib.cmcts_get_root_v7(
            mcts.handle,
            total,
            v7_pre.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            npiece_pre.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    ) != 0:
        raise RuntimeError("cmcts_get_root_v7 (pre-floor) failed")

    # Step 3: Select kept top-k_keep root moves + optional post-search extra/burst candidate
    keep_mask = np.zeros(total, dtype=np.uint8)
    game_kept: list[tuple[int, np.ndarray]] = []
    outside_extra_nt: list[int] = []
    outside_seen: set[int] = set()
    outside_total = 0

    for g in act_games:
        gi = int(g)
        st, en = int(env.offsets[gi]), int(env.offsets[gi + 1])
        cnt = en - st
        in_root = np.flatnonzero(q_pre[st:en] > -1e8)
        if in_root.size == 0:
            raise RuntimeError(f"Active game {gi} missing root entries in BatchMcts")
        if in_root.size <= k_keep:
            top_rel = in_root
        else:
            # Sort descending by (q_pre, vis_pre) so ties prefer more-visited moves
            ord_r = np.lexsort((-vis_pre[st + in_root], -q_pre[st + in_root]))
            top_rel = in_root[ord_r[:k_keep]]
        kept_rel = top_rel.astype(np.int32, copy=True)

        if forced_extra_local is not None and int(forced_extra_local[gi]) >= 0:
            f_rel_chk = int(forced_extra_local[gi])
            if not (0 <= f_rel_chk < cnt):
                raise ValueError(f"forced_extra_local[{gi}]={f_rel_chk} out of range [0, {cnt})")
        if cnt > int(kept_rel.size):
            extra_rel = -1
            if forced_extra_local is not None and int(forced_extra_local[gi]) >= 0:
                f_rel = int(forced_extra_local[gi])
                if f_rel not in kept_rel:
                    extra_rel = f_rel
            if extra_rel < 0 and extra_rand_prob > 0.0 and float(rng.random()) < extra_rand_prob:
                assert rng is not None
                rem_mask = np.ones(cnt, dtype=bool)
                rem_mask[kept_rel] = False
                rem_pool = np.flatnonzero(rem_mask)
                if rem_pool.size > 0:
                    extra_rel = int(rem_pool[int(rng.integers(0, rem_pool.size))])
            if extra_rel >= 0:
                kept_rel = np.append(kept_rel, np.int32(extra_rel))
                extra_ci = st + extra_rel
                if float(q_pre[extra_ci]) <= -1e8:
                    outside_total += 1
                    if term1[extra_ci] == 0 and extra_ci not in outside_seen:
                        outside_seen.add(extra_ci)
                        outside_extra_nt.append(extra_ci)

        cands = (st + kept_rel).astype(np.int32)
        keep_mask[cands] = 1
        game_kept.append((gi, cands))

    # Step 4: Chunked batched floor expansion for all unvisited in-root (cand, piece) slots
    queued_c = ctypes.c_int32(0)
    if int(
        mcts.lib.cmcts_queue_floor_slots(
            mcts.handle,
            total,
            keep_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(queued_c),
        )
    ) != 0:
        raise RuntimeError("cmcts_queue_floor_slots failed")
    floor_leaves = int(queued_c.value)
    floor_boards = 0
    if floor_leaves > 0:
        rem_c = ctypes.c_int32(floor_leaves)
        floor_max_out = min(mcts.max_out, max(tp.MAX_PLACEMENTS, int(max_batch)))
        while rem_c.value > 0:
            n_nt = int(
                mcts.lib.cmcts_expand_floor_chunk(
                    mcts.handle,
                    floor_max_out,
                    rows_ptr,
                    lines_ptr,
                    level_ptr,
                    ctypes.byref(pending_leaves),
                    ctypes.byref(rem_c),
                )
            )
            if n_nt < 0:
                raise RuntimeError(f"cmcts_expand_floor_chunk failed (rc={n_nt})")
            if pending_leaves.value == 0:
                continue
            floor_boards += n_nt
            if n_nt > 0:
                v7_leaf = _infer_all7_dedup(
                    env_lib, model, fe,
                    mcts.buf_rows[:n_nt], mcts.buf_lines[:n_nt], mcts.buf_level[:n_nt],
                    max_lines=max_lines, device=device, max_batch=max_batch, use_bf16=use_bf16,
                    dedup=cfg.dedup, stats=stats, ply_idx=1, rem_horizon=rem_horizon,
                )
                v7_ptr = v7_leaf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            else:
                v7_ptr = ctypes.POINTER(ctypes.c_float)()
            _apply_pending_seam_if_any(mcts, seam_eval, max_lines=int(max_lines), score_unit=float(score_unit))
            rc_b = int(mcts.lib.cmcts_apply_evals_and_backup(mcts.handle, n_nt, v7_ptr))
            if rc_b != 0:
                raise RuntimeError(f"cmcts_apply_evals_and_backup (floor) failed (rc={rc_b}, n_nt={n_nt})")

    # Read post-floor values for all in-root candidates
    q_post = np.full(total, np.float32(tp.MASKED_Q_SENTINEL), dtype=np.float32)
    v7_post = np.zeros((total, tp.NUM_PIECES), dtype=np.float32)
    if int(
        mcts.lib.cmcts_get_root_q(
            mcts.handle,
            total,
            q_post.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int32)(),
        )
    ) != 0:
        raise RuntimeError("cmcts_get_root_q (post-floor) failed")
    if int(
        mcts.lib.cmcts_get_root_v7(
            mcts.handle,
            total,
            v7_post.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int32)(),
        )
    ) != 0:
        raise RuntimeError("cmcts_get_root_v7 (post-floor) failed")

    # Step 5: Exact 2-ply floor for any non-terminal forced/random extra candidate outside k_root
    if outside_extra_nt:
        ext_arr = np.asarray(outside_extra_nt, dtype=np.int32)
        n_ext = int(ext_arr.size)
        par_rows = env.rows[ext_arr]
        par_piece = env.piece[ext_arr]
        par_lines = env.lines[ext_arr]
        par_level = env.level[ext_arr]
        par_r_teq = r1_teq[ext_arr]
        for cs in range(0, n_ext, int(max_parents_chunk)):
            ce = min(n_ext, cs + int(max_parents_chunk))
            slot_off, c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit = ds._expand_boards_all7_np(
                env_lib,
                par_rows[cs:ce],
                par_lines[cs:ce],
                par_level[cs:ce],
                max_lines=max_lines,
                start_level=mcts.start_level,
                fixed_level=mcts.fixed_level,
                base_lines=mcts.base_lines,
            )
            floor_boards += int(np.sum(c_term == 0))
            nt_c = np.flatnonzero(c_term == 0)
            q_child = c_rew * np.float32(1.0 / score_unit)
            dead_c = (c_term == 1) & (c_hit == 0)
            if np.any(dead_c):
                q_child[dead_c] += np.float32(tp.DEAD_SPAWN_TIEBREAK)
            if seam_eval is not None:
                seam_c = np.flatnonzero((c_term == 1) & (c_hit == 1))
                if seam_c.size > 0:
                    q_child[seam_c] += _eval_seam_handoffs_dedup(
                        seam_eval, c_rows[seam_c], c_piece[seam_c], c_lines[seam_c], int(max_lines), float(score_unit)
                    )
            if nt_c.size > 0:
                v7_c = _infer_all7_dedup(
                    env_lib, model, fe,
                    c_rows[nt_c], c_lines[nt_c], c_level[nt_c],
                    max_lines=max_lines, device=device, max_batch=max_batch, use_bf16=use_bf16,
                    dedup=cfg.dedup, stats=stats, ply_idx=1, rem_horizon=rem_horizon,
                )
                v7_cc = np.clip(v7_c, np.float32(0.0), np.float32(v_max_f))
                probs_c = tp.NES_TRANSITION_PROB[c_piece[nt_c].astype(np.intp)]
                q_child[nt_c] += (v7_cc * probs_c).sum(axis=1, dtype=np.float32)

            v7_chunk = _reduce_per_piece_max_np(slot_off, q_child, ce - cs, v_max_f)
            q2_chunk = ds._reduce_expectimax_np(
                env_lib, par_piece[cs:ce], par_r_teq[cs:ce], slot_off, np.clip(q_child, 0.0, v_max_f).astype(np.float32, copy=False)
            )
            sel_e = ext_arr[cs:ce]
            v7_post[sel_e] = v7_chunk
            q_post[sel_e] = q2_chunk
            slot_diffs = np.diff(slot_off[: (ce - cs) * tp.NUM_PIECES + 1]).reshape(ce - cs, tp.NUM_PIECES)
            floor_leaves += int((slot_diffs > 0).sum())

    # Step 6: Build output records sorted strictly by post-floor MCTS Q, zeroing terminals
    q_masked = np.full(total, np.float32(tp.MASKED_Q_SENTINEL), dtype=np.float32)
    records: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for gi, cands in game_kept:
        k_g = int(cands.size)
        v7_g = v7_post[cands].astype(np.float32, copy=True)
        q_g = np.empty(k_g, dtype=np.float32)
        prev_p = int(env.piece[cands[0]])
        probs_g = tp.NES_TRANSITION_PROB[prev_p]
        for j, ci_np in enumerate(cands):
            ci = int(ci_np)
            if term1[ci] != 0:
                v7_g[j].fill(0.0)
                q_t = float(r1_teq[ci]) + (
                    float(tp.DEAD_SPAWN_TIEBREAK) if hit1[ci] == 0 else float(seam_payout_all[ci])
                )
                q_g[j] = np.float32(q_t)
            else:
                q_alg = float(r1_teq[ci]) + float(np.dot(v7_g[j].astype(np.float64), probs_g.astype(np.float64)))
                if abs(q_alg - float(q_post[ci])) > 1e-4:
                    raise RuntimeError(
                        f"Post-floor Q mismatch on game {gi} cand {ci}: alg={q_alg:.6f} vs cpp={float(q_post[ci]):.6f}"
                    )
                q_g[j] = np.float32(q_alg)
        q_masked[cands] = q_g
        order = np.argsort(-q_g, kind="stable")
        c_ord = cands[order]
        records.append((
            gi,
            c_ord,
            v7_g[order],
            vis_pre[c_ord].astype(np.int32, copy=True),
            npiece_pre[c_ord].astype(np.int32, copy=True),
            np.where(q_pre[c_ord] > -1e8, q_pre[c_ord], np.float32(np.nan)).astype(np.float32, copy=True),
        ))

    floor_info = {
        "floor_leaves": int(floor_leaves),
        "floor_boards": int(floor_boards),
        "outside_extra": int(outside_total),
    }
    return q1, q_masked, records, floor_info


def get_mcts_dead_leaves(mcts: CppBatchMcts) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Reads reservoir-sampled exact dead-spawn interior leaves from the last MCTS search."""
    if not mcts.handle:
        raise RuntimeError("CppBatchMcts handle is closed")
    total_seen = ctypes.c_int64(0)
    n_dead = int(
        mcts.lib.cmcts_get_dead_leaves(
            mcts.handle, 0, _NULL_U16_P, _NULL_I32_P, _NULL_I32_P, ctypes.byref(total_seen),
        )
    )
    if n_dead < 0:
        raise RuntimeError(f"cmcts_get_dead_leaves (query) failed (rc={n_dead})")
    if n_dead == 0:
        return (
            np.empty((0, tp.BOARD_ROWS), dtype=np.uint16),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            int(total_seen.value),
        )
    if n_dead > int(mcts.dead_buf_lines.shape[0]):
        mcts.dead_buf_rows = np.empty((n_dead, tp.BOARD_ROWS), dtype=np.uint16)
        mcts.dead_buf_lines = np.empty(n_dead, dtype=np.int32)
        mcts.dead_buf_level = np.empty(n_dead, dtype=np.int32)
    rc_g = int(
        mcts.lib.cmcts_get_dead_leaves(
            mcts.handle,
            n_dead,
            mcts.dead_buf_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            mcts.dead_buf_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            mcts.dead_buf_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(total_seen),
        )
    )
    if rc_g != n_dead:
        raise RuntimeError(f"cmcts_get_dead_leaves (copy) failed (rc={rc_g}, expected={n_dead})")
    return (
        mcts.dead_buf_rows[:n_dead].copy(),
        mcts.dead_buf_lines[:n_dead].copy(),
        mcts.dead_buf_level[:n_dead].copy(),
        int(total_seen.value),
    )


def pack_mcts_siblings_for_replay(
    env: tp.CppBatchEnv,
    records: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    q_masked: np.ndarray,
    seam_payout_all: np.ndarray,
    k_pad: int,
    inv_unit: np.float32,
    *,
    has_seam: bool,
    collect_v7: bool = True,
) -> dict[str, np.ndarray]:
    """Packs post-floor MCTS root records into SibDiffReplayBuffer(store_v7=collect_v7) schema."""
    if k_pad < 2:
        raise ValueError(f"k_pad must be >= 2, got {k_pad}")
    if env.use_das:
        raise ValueError("pack_mcts_siblings_for_replay does not support DAS environments")
    m = len(records)
    if m == 0:
        return {}

    rows = np.empty((m, k_pad, tp.BOARD_ROWS), dtype=np.uint16)
    lines = np.empty((m, k_pad), dtype=np.int32)
    level = np.empty((m, k_pad), dtype=np.int32)
    q2 = np.empty((m, k_pad), dtype=np.float32)
    imm = np.empty((m, k_pad), dtype=np.float32)
    term = np.zeros((m, k_pad), dtype=np.float32)
    seam_payout = np.zeros((m, k_pad), dtype=np.float32)
    dead_tie = np.zeros((m, k_pad), dtype=np.float32)
    valid_mask = np.zeros((m, k_pad), dtype=np.float32)
    best_j = np.empty(m, dtype=np.int64)
    prev_piece = np.empty(m, dtype=np.uint8)
    v7_pack = np.zeros((m, k_pad, tp.NUM_PIECES), dtype=np.float32) if collect_v7 else None
    v7_mask = np.zeros((m, k_pad), dtype=np.float32) if collect_v7 else None

    env_rows = env.rows
    env_lines = env.lines
    env_level = env.level
    env_reward = env.reward
    env_term = env.terminal
    env_hit = env.hit_line_cap
    env_piece = env.piece

    for i, (_gi, c_ord, v7_ord, _vis, _npiece, _qpre) in enumerate(records):
        k = int(c_ord.size)
        if k <= 0 or k > k_pad:
            raise ValueError(f"pack_mcts_siblings_for_replay record {i} has k={k} outside [1, {k_pad}]")
        q_sl = q_masked[c_ord]
        bj = int(np.argmax(q_sl))
        best_j[i] = bj
        prev_piece[i] = env_piece[c_ord[0]]

        pad_cands = np.empty(k_pad, dtype=np.int32)
        pad_cands[:k] = c_ord
        if k < k_pad:
            pad_cands[k:] = c_ord[bj]

        rows[i] = env_rows[pad_cands]
        lines[i] = env_lines[pad_cands]
        level[i] = env_level[pad_cands]
        q2[i] = q_masked[pad_cands]
        imm_row = env_reward[pad_cands] * inv_unit
        imm[i] = imm_row
        term_row = env_term[pad_cands] != 0
        hit_row = env_hit[pad_cands] != 0
        term[i] = term_row.astype(np.float32)
        if has_seam:
            seam_payout[i] = np.where(hit_row, seam_payout_all[pad_cands], np.float32(0.0))
        dead_tie[i] = np.where(
            term_row & (~hit_row), np.float32(tp.DEAD_SPAWN_TIEBREAK), np.float32(0.0)
        )
        valid_mask[i, :k] = 1.0
        if v7_pack is not None and v7_mask is not None:
            v7_pack[i, :k] = v7_ord
            if k < k_pad:
                v7_pack[i, k:] = v7_ord[bj]
            zero_v7 = term_row if (not has_seam) else (term_row & (~hit_row))
            v7_pack[i] = np.where(zero_v7[:, None], np.float32(0.0), v7_pack[i])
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
    if v7_pack is not None and v7_mask is not None:
        out["v7"] = v7_pack
        out["v7_mask"] = v7_mask
    return out
