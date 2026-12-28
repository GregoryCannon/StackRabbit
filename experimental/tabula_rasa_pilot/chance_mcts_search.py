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
    return lib


@dataclass(frozen=True)
class ChanceMctsConfig:
    """Configuration for C++ Batched Expectimax Chance MCTS."""

    name: str = "mcts_s450"
    num_sims: int = 450      # Tree expansions per active game per move (~450 * 28 ≈ 12.6k evals/mv)
    k_root: int = 0          # Root move cap (<= 0 keeps ALL legal ply-1 moves; > 0 keeps top k_root)
    c_puct: float = 1.25     # Exploration constant on scale-normalized [0, 1] Q
    prior_temp: float = 0.25 # Softmax-Q temperature (Teq) for PUCT prior
    backup_mode: str = "max" # "max" (exact Bellman) or "mean" (visit-weighted running average)
    dedup: bool = True

    def validate(self) -> None:
        if self.num_sims < 0:
            raise ValueError(f"num_sims must be >= 0, got {self.num_sims}")
        if self.k_root < 0 or self.k_root == 1:
            raise ValueError(f"k_root must be 0 (all) or >= 2, got {self.k_root}")
        if not math.isfinite(self.c_puct) or self.c_puct < 0.0:
            raise ValueError(f"c_puct must be finite and >= 0, got {self.c_puct}")
        if not math.isfinite(self.prior_temp) or self.prior_temp <= 0.0:
            raise ValueError(f"prior_temp must be finite and > 0, got {self.prior_temp}")
        if self.backup_mode not in ("max", "mean"):
            raise ValueError(f"backup_mode must be 'max' or 'mean', got {self.backup_mode!r}")

    @property
    def backup_mode_int(self) -> int:
        return 0 if self.backup_mode == "max" else 1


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
    ) -> None:
        cfg.validate()
        self.lib = mcts_lib
        self.num_games = int(num_games)
        self.max_lines = int(max_lines)
        self.start_level = int(start_level)
        self.fixed_level = bool(fixed_level)
        self.base_lines = int(base_lines)
        self.score_unit = float(score_unit)
        self.v_max = float(v_max)
        self.cfg = cfg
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
        max_out = self.num_games * tp.MAX_PLACEMENTS
        self.buf_rows = np.empty((max_out, tp.BOARD_ROWS), dtype=np.uint16)
        self.buf_lines = np.empty(max_out, dtype=np.int32)
        self.buf_level = np.empty(max_out, dtype=np.int32)
        self.max_out = max_out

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
) -> np.ndarray:
    """Runs C++ Batched Expectimax Chance MCTS across all active games in `env`."""
    ds.bind_deep_search_lib(env_lib)
    cfg = mcts.cfg
    if mcts.num_games != int(env.num_games):
        raise ValueError(f"mcts.num_games ({mcts.num_games}) != env.num_games ({env.num_games})")
    if int(max_lines) != mcts.max_lines:
        raise ValueError(f"max_lines ({max_lines}) != mcts.max_lines ({mcts.max_lines})")
    if int(env.base_lines) != mcts.base_lines:
        raise ValueError(f"env.base_lines ({env.base_lines}) != mcts.base_lines ({mcts.base_lines})")
    if abs(float(score_unit) - mcts.score_unit) > 1e-3:
        raise ValueError(f"score_unit ({score_unit}) != mcts.score_unit ({mcts.score_unit})")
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
    dead1 = (term1 == 1) & (env.hit_line_cap[:total] == 0)
    if np.any(dead1):
        q1[dead1] += np.float32(tp.DEAD_SPAWN_TIEBREAK)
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

    # Step 2: Run num_sims lockstep tree expansion + MPS batch eval + backup iterations
    pending_leaves = ctypes.c_int32(0)
    rows_ptr = mcts.buf_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    lines_ptr = mcts.buf_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    level_ptr = mcts.buf_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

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
