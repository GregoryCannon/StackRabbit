#!/usr/bin/env python3
"""Option 3 Pure-MCTS OOD Anchor Relabeler (fallback when pure all-MCTS fails tiered OOD).

Relabels the 2,500 burst boards from a unified 230-line L18 anchor `.npz` using exact per-piece
Chance MCTS (`tr_expand_boards_single_piece` -> `cmcts_reset_roots` -> `num_sims` iterations),
so every `(board, q)` entry is evaluated for the EXACT starting piece `q` (never `in_prev_piece`).
All 940 immediate `dead_cand` boards remain at exact `v7 = 0.0` with `v7_mask = 1`.

Features:
  - Full regime/metadata validation on `--teacher-ckpt` and `--src-anchor-npz`.
  - Atomic binary-handle `.npz` saving with `fsync`, periodic checkpointing, and `SIGINT`/`SIGTERM`
    clean save-and-exit (`--resume` supported).
  - Reuses one `CppBatchMcts` handle across full-sized chunks.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experimental" / "tabula_rasa_pilot"))

import chance_mcts_search as cmcts  # noqa: E402
import crn_rollout_search as crn  # noqa: E402
import deep_search as ds  # noqa: E402
import train_pilot as tp  # noqa: E402

L18_UNIT = float(tp.score_unit_for_level(18))


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_p.open("wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_p, path)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)


def _expand_single_piece_batch(
    env_lib: ctypes.CDLL,
    rows: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    pieces: np.ndarray,
    *,
    max_lines: int = 230,
    start_level: int = 18,
    fixed_level: bool = False,
    base_lines: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expands exact legal 10 Hz placements for each (board_i, exact_piece_i) pair in C++."""
    n = int(rows.shape[0])
    max_out = n * tp.MAX_PLACEMENTS
    r_in = np.ascontiguousarray(rows, dtype=np.uint16)
    l_in = np.ascontiguousarray(lines, dtype=np.int32)
    lv_in = np.ascontiguousarray(level, dtype=np.int32)
    p_in = np.ascontiguousarray(pieces, dtype=np.uint8)

    offs = np.empty(n + 1, dtype=np.int32)
    c_rows = np.empty((max_out, tp.BOARD_ROWS), dtype=np.uint16)
    c_piece = np.empty(max_out, dtype=np.uint8)
    c_lines = np.empty(max_out, dtype=np.int32)
    c_level = np.empty(max_out, dtype=np.int32)
    c_rew = np.empty(max_out, dtype=np.float32)
    c_term = np.empty(max_out, dtype=np.uint8)
    c_hit = np.empty(max_out, dtype=np.uint8)

    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    total = int(
        env_lib.tr_expand_boards_single_piece(
            n,
            r_in.ctypes.data_as(c_u16_p),
            l_in.ctypes.data_as(c_i32_p),
            lv_in.ctypes.data_as(c_i32_p),
            p_in.ctypes.data_as(c_u8_p),
            int(max_lines),
            int(start_level),
            1 if fixed_level else 0,
            int(base_lines),
            max_out,
            offs.ctypes.data_as(c_i32_p),
            c_rows.ctypes.data_as(c_u16_p),
            c_piece.ctypes.data_as(c_u8_p),
            c_lines.ctypes.data_as(c_i32_p),
            c_level.ctypes.data_as(c_i32_p),
            c_rew.ctypes.data_as(c_f32_p),
            c_term.ctypes.data_as(c_u8_p),
            c_hit.ctypes.data_as(c_u8_p),
        )
    )
    if total < 0:
        raise RuntimeError(f"tr_expand_boards_single_piece failed (n={n}, rc={total})")
    return (
        offs,
        c_rows[:total],
        c_piece[:total],
        c_lines[:total],
        c_level[:total],
        c_rew[:total],
        c_term[:total],
        c_hit[:total],
    )


def _eval_chunk_exact_piece_mcts(
    env_lib: ctypes.CDLL,
    mcts: cmcts.CppBatchMcts,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    rows: np.ndarray,
    lines: np.ndarray,
    levels: np.ndarray,
    pieces: np.ndarray,
    *,
    device: torch.device,
    max_batch: int = 6144,
) -> tuple[np.ndarray, int, int]:
    """Runs exact-piece MCTS on `len(rows) == mcts.num_games` pairs; returns `(v_best, n_no_legal, n_single_move)`."""
    n_g = mcts.num_games
    if int(rows.shape[0]) != n_g:
        raise ValueError(f"Chunk size mismatch: len(rows)={rows.shape[0]} != mcts.num_games={n_g}")
    cfg = mcts.cfg
    offs, c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit = _expand_single_piece_batch(
        env_lib, rows, lines, levels, pieces,
        max_lines=230, start_level=18, fixed_level=False, base_lines=0,
    )
    total = int(c_lines.shape[0])
    v_out = np.zeros(n_g, dtype=np.float32)
    if total == 0:
        return v_out, n_g, 0

    v_max_f = float(model.head.v_max)
    nt1 = np.flatnonzero(c_term == 0)
    v7_full = np.zeros((total, tp.NUM_PIECES), dtype=np.float32)
    if nt1.size > 0:
        v7_full[nt1] = cmcts._infer_all7_dedup(
            env_lib, model, fe,
            c_rows[nt1], c_lines[nt1], c_level[nt1],
            max_lines=230, device=device, max_batch=max_batch, use_bf16=False,
            dedup=cfg.dedup, stats=None, ply_idx=0, rem_horizon=230,
        )

    r1_teq = c_rew * np.float32(1.0 / L18_UNIT)
    q1 = r1_teq.copy()
    dead1 = (c_term == 1) & (c_hit == 0)
    if np.any(dead1):
        q1[dead1] += np.float32(tp.DEAD_SPAWN_TIEBREAK)
    if nt1.size > 0:
        v7_clip = np.clip(v7_full[nt1], np.float32(0.0), np.float32(v_max_f))
        probs1 = tp.NES_TRANSITION_PROB[c_piece[nt1].astype(np.intp)]
        q1[nt1] += (v7_clip * probs1).sum(axis=1, dtype=np.float32)

    n_no_legal = 0
    n_single_move = 0
    if cfg.num_sims == 0:
        for g in range(n_g):
            s0, e0 = int(offs[g]), int(offs[g + 1])
            if e0 <= s0:
                n_no_legal += 1
            else:
                if (e0 - s0) == 1:
                    n_single_move += 1
                v_out[g] = np.float32(np.clip(float(np.max(q1[s0:e0])), 0.0, v_max_f))
        return v_out, n_no_legal, n_single_move

    # Select top-k_root candidates per pair; record forced cnt==1 roots for 2-ply floor pass
    root_offs = np.empty(n_g + 1, dtype=np.int32)
    single_keep_mask = np.zeros(total, dtype=np.uint8)
    sel_chunks: list[np.ndarray] = []
    cur = 0
    for g in range(n_g):
        root_offs[g] = cur
        s0, e0 = int(offs[g]), int(offs[g + 1])
        cnt = e0 - s0
        if cnt <= 0:
            n_no_legal += 1
            continue
        if cnt == 1:
            n_single_move += 1
            single_keep_mask[s0] = 1
        if cfg.k_root <= 0 or cnt <= cfg.k_root or cnt == 1:
            sel = np.arange(s0, e0, dtype=np.int32)
        else:
            rel = np.argpartition(q1[s0:e0], -cfg.k_root)[-cfg.k_root:]
            best_rel = int(np.argmax(q1[s0:e0]))
            if best_rel not in rel:
                rel[int(np.argmin(q1[s0 + rel]))] = best_rel
            sel = (s0 + rel).astype(np.int32)
        sel_chunks.append(sel)
        cur += int(sel.size)
    root_offs[n_g] = cur
    if cur == 0:
        return v_out, n_no_legal, n_single_move

    sel_idx = np.concatenate(sel_chunks, axis=0)
    r_rows = np.ascontiguousarray(c_rows[sel_idx], dtype=np.uint16)
    r_piece = np.ascontiguousarray(c_piece[sel_idx], dtype=np.uint8)
    r_lines = np.ascontiguousarray(c_lines[sel_idx], dtype=np.int32)
    r_level = np.ascontiguousarray(c_level[sel_idx], dtype=np.int32)
    r_rew = np.ascontiguousarray(c_rew[sel_idx], dtype=np.float32)
    r_term = np.ascontiguousarray(c_term[sel_idx], dtype=np.uint8)
    r_hit = np.ascontiguousarray(c_hit[sel_idx], dtype=np.uint8)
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

    pending_leaves = ctypes.c_int32(0)
    rows_ptr = mcts.buf_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    lines_ptr = mcts.buf_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    level_ptr = mcts.buf_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

    for _ in range(cfg.num_sims):
        n_nt = int(
            mcts.lib.cmcts_select_and_expand_batch(
                mcts.handle, mcts.max_out, rows_ptr, lines_ptr, level_ptr, ctypes.byref(pending_leaves)
            )
        )
        if n_nt < 0:
            raise RuntimeError(f"cmcts_select_and_expand_batch failed (rc={n_nt})")
        if pending_leaves.value == 0:
            continue
        if n_nt > 0:
            v7_leaf = cmcts._infer_all7_dedup(
                env_lib, model, fe,
                mcts.buf_rows[:n_nt], mcts.buf_lines[:n_nt], mcts.buf_level[:n_nt],
                max_lines=230, device=device, max_batch=max_batch, use_bf16=False,
                dedup=cfg.dedup, stats=None, ply_idx=1, rem_horizon=230,
            )
            v7_ptr = v7_leaf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            v7_ptr = ctypes.POINTER(ctypes.c_float)()
        rc_b = int(mcts.lib.cmcts_apply_evals_and_backup(mcts.handle, n_nt, v7_ptr))
        if rc_b != 0:
            raise RuntimeError(f"cmcts_apply_evals_and_backup failed (rc={rc_b})")

    # Ensure forced single-move (board, q) pairs receive an exact 2-ply floor evaluation
    # instead of staying at raw 1-ply teacher NN value (cmcts_select_and_expand_batch skips cnt==1).
    if n_single_move > 0:
        queued_c = ctypes.c_int32(0)
        rc_q = int(
            mcts.lib.cmcts_queue_floor_slots(
                mcts.handle,
                total,
                single_keep_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(queued_c),
            )
        )
        if rc_q != 0:
            raise RuntimeError(f"cmcts_queue_floor_slots failed (rc={rc_q})")
        rem_c = ctypes.c_int32(int(queued_c.value))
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
            if n_nt > 0:
                v7_leaf = cmcts._infer_all7_dedup(
                    env_lib, model, fe,
                    mcts.buf_rows[:n_nt], mcts.buf_lines[:n_nt], mcts.buf_level[:n_nt],
                    max_lines=230, device=device, max_batch=max_batch, use_bf16=False,
                    dedup=cfg.dedup, stats=None, ply_idx=1, rem_horizon=230,
                )
                v7_ptr = v7_leaf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            else:
                v7_ptr = ctypes.POINTER(ctypes.c_float)()
            rc_b = int(mcts.lib.cmcts_apply_evals_and_backup(mcts.handle, n_nt, v7_ptr))
            if rc_b != 0:
                raise RuntimeError(f"cmcts_apply_evals_and_backup (floor) failed (rc={rc_b})")

    q_out = np.full(total, -1e9, dtype=np.float32)
    rc_g = int(
        mcts.lib.cmcts_get_root_q(
            mcts.handle, total,
            q_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.POINTER(ctypes.c_int32)(),
        )
    )
    if rc_g != 0:
        raise RuntimeError(f"cmcts_get_root_q failed (rc={rc_g})")

    for g in range(n_g):
        s0, e0 = int(offs[g]), int(offs[g + 1])
        if e0 <= s0:
            continue
        v_out[g] = np.float32(np.clip(float(np.max(q_out[s0:e0])), 0.0, v_max_f))
    return v_out, n_no_legal, n_single_move


def _validate_unified_meta(meta: dict[str, Any], label: str) -> None:
    max_lines = meta.get("max_lines")
    start_level = meta.get("start_level")
    base_lines = meta.get("base_lines")
    fixed_level = meta.get("fixed_level")
    if max_lines is None or start_level is None or base_lines is None or fixed_level is None:
        raise ValueError(f"{label} missing required unified regime metadata fields")
    if int(max_lines) != 230 or int(start_level) != 18:
        raise ValueError(f"{label} must be unified 230-line start_level=18 regime")
    if bool(fixed_level) or int(base_lines) != 0:
        raise ValueError(f"{label} must have fixed_level=False and base_lines=0")
    if tp.resolve_rem_horizon(230, meta.get("rem_horizon")) != 230:
        raise ValueError(f"{label} must have rem_horizon=230")


def main() -> None:
    p = argparse.ArgumentParser(description="Relabel unified 230L OOD anchor with exact per-piece MCTS.")
    p.add_argument("--teacher-ckpt", type=str, required=True)
    p.add_argument("--src-anchor-npz", type=str, required=True)
    p.add_argument("--out-npz", type=str, required=True)
    p.add_argument("--sims", type=int, default=500)
    p.add_argument("--k-root", type=int, default=12)
    p.add_argument("--c-puct", type=float, default=1.0)
    p.add_argument("--prior-temp", type=float, default=0.20)
    p.add_argument("--backup", choices=("max", "mean"), default="max")
    p.add_argument("--batch-size", type=int, default=150)
    p.add_argument("--max-infer-batch", type=int, default=6144)
    fp16_grp = p.add_mutually_exclusive_group()
    fp16_grp.add_argument("--fp16-trunk", dest="fp16_trunk", action="store_true", default=True)
    fp16_grp.add_argument("--no-fp16-trunk", dest="fp16_trunk", action="store_false")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--max-chunks", type=int, default=0, help="Optional cap for Rule-5 timing slices (0=all)")
    args = p.parse_args()

    out_p = Path(args.out_npz).expanduser().resolve()
    meta_p = out_p.with_suffix(".meta.json")
    ckpt_p = out_p.with_suffix(".partial.npz")
    ckpt_meta_p = out_p.with_suffix(".partial.meta.json")
    src_p = Path(args.src_anchor_npz).expanduser().resolve()
    ck_p = Path(args.teacher_ckpt).expanduser().resolve()

    if out_p.suffix != ".npz":
        raise ValueError(f"--out-npz must end with '.npz', got {out_p}")
    if args.batch_size < 1 or args.max_infer_batch < 1 or args.sims < 0 or args.max_chunks < 0:
        raise ValueError("Require --batch-size >= 1, --max-infer-batch >= 1, --sims >= 0, --max-chunks >= 0")
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive")
    if not src_p.is_file() or not ck_p.is_file():
        raise FileNotFoundError("Missing --src-anchor-npz or --teacher-ckpt")
    if any(dst in (src_p, ck_p) for dst in (out_p, meta_p, ckpt_p, ckpt_meta_p)):
        raise ValueError("Refusing to overwrite input files")
    if args.resume:
        if not ckpt_p.is_file():
            if out_p.exists() or meta_p.exists():
                raise FileExistsError(
                    f"Output already completed (no partial checkpoint at {ckpt_p}); pass --overwrite to rerun: {out_p}"
                )
            raise FileNotFoundError(f"--resume requested but partial checkpoint missing: {ckpt_p}")
        if not ckpt_meta_p.is_file():
            raise FileNotFoundError(f"--resume requested but partial metadata missing: {ckpt_meta_p}")
    elif (out_p.exists() or meta_p.exists()) and not args.overwrite:
        raise FileExistsError(f"Output already exists (pass --overwrite or --resume): {out_p}")

    src_meta_p = src_p.with_suffix(".meta.json")
    if not src_meta_p.is_file():
        raise FileNotFoundError(f"Source anchor metadata missing: {src_meta_p}")
    src_meta = json.loads(src_meta_p.read_text(encoding="utf-8"))
    _validate_unified_meta(src_meta, str(src_meta_p))
    if src_meta.get("mode") != "unified":
        raise ValueError(f"Source anchor mode={src_meta.get('mode')!r} != 'unified'")

    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
    _validate_unified_meta(ck, str(ck_p))
    if str(ck.get("value_mode", "")) != "next_piece":
        raise ValueError(f"Teacher value_mode={ck.get('value_mode')!r} != 'next_piece'")
    if (
        str(ck.get("input_speed", "10hz")) != "10hz"
        or bool(ck.get("use_das_globals", False))
        or bool(ck.get("stationary", False))
        or int(ck.get("global_dim") or tp.BASE_GLOBAL_DIM) != tp.BASE_GLOBAL_DIM
    ):
        raise ValueError("Teacher checkpoint must be non-stationary 10 Hz non-DAS with BASE_GLOBAL_DIM globals")
    if "ema_state_dict" not in ck or "model_size" not in ck or "num_bins" not in ck:
        raise ValueError(f"Teacher checkpoint missing required keys (ema_state_dict/model_size/num_bins): {ck_p}")
    ck_tw = ck.get("target_well")
    if ck_tw is None:
        raise ValueError(f"Teacher checkpoint missing 'target_well': {ck_p}")
    ck_tw_i = int(ck_tw)
    src_tw = src_meta.get("teacher_target_well")
    if src_tw is not None and int(src_tw) >= 0 and ck_tw_i >= 0 and int(src_tw) != ck_tw_i:
        raise ValueError(f"Teacher target_well={ck_tw_i} != source anchor teacher_target_well={src_tw}")

    cfg = cmcts.ChanceMctsConfig(
        name=f"anchor_mcts_s{args.sims}",
        num_sims=int(args.sims),
        k_root=int(args.k_root),
        c_puct=float(args.c_puct),
        prior_temp=float(args.prior_temp),
        backup_mode=str(args.backup),
        dedup=True,
    )
    cfg.validate()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    env_lib = tp.load_env_lib()
    mcts_lib = cmcts.load_mcts_lib()
    ds.bind_deep_search_lib(env_lib)
    crn.bind_single_piece_expand(env_lib)
    fe = tp.BoardFeatureExtractor().to(device)

    model = tp.build_tabula_rasa_model(
        str(ck["model_size"]), 230, int(ck["num_bins"]),
        start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece",
    ).to(device)
    tp.validate_hlgauss_edges_match(
        ck["ema_state_dict"], float(model.head.v_min), float(model.head.v_max), "Teacher checkpoint"
    )
    model.load_state_dict(ck["ema_state_dict"])
    model.eval()
    use_fp16 = bool(args.fp16_trunk and device.type in ("mps", "cuda"))
    if use_fp16:
        model.enable_fp16_trunk_inference()

    with np.load(src_p, allow_pickle=False) as az:
        b_rows = np.array(az["b_rows"], copy=True)
        b_lines = np.array(az["b_lines"], copy=True)
        b_level = np.array(az["b_level"], copy=True)
        b_source = np.array(az["b_source"], copy=True)

    if b_rows.ndim != 2 or b_rows.shape[1] != tp.BOARD_ROWS or b_rows.dtype != np.uint16:
        raise ValueError(f"Unexpected b_rows shape/dtype: {b_rows.shape} {b_rows.dtype}")
    n_tot = int(b_rows.shape[0])
    if b_lines.shape != (n_tot,) or b_level.shape != (n_tot,) or b_source.shape != (n_tot,):
        raise ValueError("Source anchor array length mismatch")
    if not np.issubdtype(b_lines.dtype, np.integer) or not np.issubdtype(b_level.dtype, np.integer):
        raise ValueError(f"Expected integer dtypes for b_lines/b_level, got {b_lines.dtype}/{b_level.dtype}")
    if n_tot > 0 and (int(b_lines.min()) < 0 or int(b_lines.max()) >= 230 or int(b_level.min()) < 18):
        raise ValueError("Source anchor b_lines/b_level out of unified 230L L18+ range")
    if not np.all(np.isin(b_source, (0, 1))):
        raise ValueError(f"Source anchor b_source must contain only {{0, 1}}, got {np.unique(b_source).tolist()}")

    burst_idx = np.flatnonzero(b_source == 0)
    spawn_alive = (
        ((b_rows[burst_idx, 0:1] & tp.NES_SPAWN_ROW0_MASK[None, :]) == 0)
        & ((b_rows[burst_idx, 1:2] & tp.NES_SPAWN_ROW1_MASK[None, :]) == 0)
    )
    pairs = [
        (int(burst_idx[i]), q)
        for i in range(burst_idx.size)
        for q in range(tp.NUM_PIECES)
        if bool(spawn_alive[i, q])
    ]
    n_pairs = len(pairs)

    ck_st = ck_p.stat()
    src_st = src_p.stat()
    fingerprint = {
        "teacher_ckpt": str(ck_p),
        "teacher_size": int(ck_st.st_size),
        "teacher_mtime_ns": int(ck_st.st_mtime_ns),
        "src_anchor_npz": str(src_p),
        "src_size": int(src_st.st_size),
        "src_mtime_ns": int(src_st.st_mtime_ns),
        "sims": int(args.sims),
        "k_root": int(args.k_root),
        "c_puct": float(args.c_puct),
        "prior_temp": float(args.prior_temp),
        "backup": str(args.backup),
        "fp16_trunk": bool(use_fp16),
        "n_tot": n_tot,
        "n_pairs": n_pairs,
    }

    b_v7 = np.zeros((n_tot, tp.NUM_PIECES), dtype=np.float32)
    b_v7_mask = np.ones((n_tot, tp.NUM_PIECES), dtype=np.uint8)
    done_pairs = np.zeros(n_pairs, dtype=np.uint8)
    n_no_legal_tot = 0
    n_single_move_tot = 0
    cum_wall_sec = 0.0
    if args.resume:
        pmeta = json.loads(ckpt_meta_p.read_text(encoding="utf-8"))
        for fk, fv in fingerprint.items():
            if pmeta.get(fk) != fv:
                raise ValueError(f"--resume mismatch on {fk}: partial={pmeta.get(fk)!r} != CLI={fv!r}")
        with np.load(ckpt_p, allow_pickle=False) as pz:
            loaded_v7 = pz["b_v7"]
            loaded_done = pz["done_pairs"]
        if loaded_v7.shape != b_v7.shape or loaded_v7.dtype != np.float32 or not bool(np.all(np.isfinite(loaded_v7))):
            raise ValueError("Corrupt b_v7 in partial checkpoint")
        if bool(np.any(loaded_v7[b_source == 1] != 0.0)):
            raise ValueError("Partial checkpoint has non-zero dead_cand entries")
        if bool(np.any((loaded_v7 < 0.0) | (loaded_v7 > float(model.head.v_max)))):
            raise ValueError("Partial checkpoint b_v7 out of [0, v_max]")
        if loaded_done.shape != done_pairs.shape or loaded_done.dtype != np.uint8 or not bool(np.all(np.isin(loaded_done, (0, 1)))):
            raise ValueError("Corrupt done_pairs in partial checkpoint")
        b_v7[:] = loaded_v7
        done_pairs[:] = loaded_done
        n_no_legal_tot = int(pmeta.get("n_no_legal_tot", 0))
        n_single_move_tot = int(pmeta.get("n_single_move_tot", 0))
        cum_wall_sec = float(pmeta.get("cum_wall_sec", 0.0))
        print(f"[anchor_mcts] Resumed {int(done_pairs.sum())}/{n_pairs} pairs from {ckpt_p}", flush=True)

    stop_signum = 0

    def _on_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_signum
        stop_signum = signum
        signal.signal(signum, signal.SIG_DFL)

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    todo_indices = np.flatnonzero(done_pairs == 0)
    print(
        f"[anchor_mcts] Exact-piece {cfg.num_sims}-sim MCTS: {todo_indices.size}/{n_pairs} alive pairs left "
        f"(+{int((b_source == 1).sum())} exact-zero dead_cand) | B={args.batch_size} fp16={int(use_fp16)} -> {out_p}",
        flush=True,
    )

    def _save_partial(wall_now: float) -> None:
        _atomic_save_npz(ckpt_p, b_v7=b_v7, done_pairs=done_pairs)
        p_out = dict(fingerprint)
        p_out["n_no_legal_tot"] = int(n_no_legal_tot)
        p_out["n_single_move_tot"] = int(n_single_move_tot)
        p_out["cum_wall_sec"] = round(float(cum_wall_sec + wall_now), 3)
        tp.atomic_json_save(p_out, ckpt_meta_p)

    t0 = time.time()
    chunks_run = 0
    bs = int(args.batch_size)
    infer_bs = int(args.max_infer_batch)
    full_mcts: cmcts.CppBatchMcts | None = None
    if int(todo_indices.size) >= bs:
        full_mcts = cmcts.CppBatchMcts(
            mcts_lib, bs, 230, 18, False, 0, L18_UNIT, float(model.head.v_max), cfg
        )
    try:
        for pos in range(0, int(todo_indices.size), bs):
            if stop_signum != 0:
                break
            if args.max_chunks > 0 and chunks_run >= args.max_chunks:
                break
            t_idx = todo_indices[pos : pos + bs]
            chunk = [pairs[int(k)] for k in t_idx]
            cur_n = len(chunk)
            r_c = np.stack([b_rows[i] for i, _ in chunk], axis=0)
            l_c = np.array([int(b_lines[i]) for i, _ in chunk], dtype=np.int32)
            lv_c = np.array([int(b_level[i]) for i, _ in chunk], dtype=np.int32)
            p_c = np.array([q for _, q in chunk], dtype=np.uint8)

            if cur_n == bs and full_mcts is not None:
                v_best, n_nl, n_sm = _eval_chunk_exact_piece_mcts(
                    env_lib, full_mcts, model, fe, r_c, l_c, lv_c, p_c, device=device, max_batch=infer_bs
                )
            else:
                with cmcts.CppBatchMcts(
                    mcts_lib, cur_n, 230, 18, False, 0, L18_UNIT, float(model.head.v_max), cfg
                ) as tail_mcts:
                    v_best, n_nl, n_sm = _eval_chunk_exact_piece_mcts(
                        env_lib, tail_mcts, model, fe, r_c, l_c, lv_c, p_c, device=device, max_batch=infer_bs
                    )

            if not bool(np.all(np.isfinite(v_best))):
                raise RuntimeError(f"Non-finite MCTS output in chunk {chunks_run + 1}")
            for g, (bi, q) in enumerate(chunk):
                b_v7[bi, q] = v_best[g]
            done_pairs[t_idx] = 1
            n_no_legal_tot += int(n_nl)
            n_single_move_tot += int(n_sm)
            chunks_run += 1

            done_now = int(done_pairs.sum())
            rem_now = n_pairs - done_now
            hit_cap = args.max_chunks > 0 and chunks_run >= args.max_chunks
            if chunks_run % 10 == 0 or rem_now == 0 or hit_cap:
                el = time.time() - t0
                done_run = pos + cur_n
                eta = el * (int(todo_indices.size) - done_run) / max(1, done_run)
                print(
                    f"  [anchor_mcts] {done_now}/{n_pairs} ({100.0 * done_now / max(1, n_pairs):.1f}%) "
                    f"chunk={chunks_run} single_mv={n_single_move_tot} | {el / 60:.1f}m elapsed, eta={eta / 60:.1f}m",
                    flush=True,
                )
                if rem_now > 0 and not hit_cap:
                    _save_partial(el)
    finally:
        if full_mcts is not None:
            full_mcts.close()

    wall_seg = time.time() - t0
    if int(done_pairs.sum()) < n_pairs:
        _save_partial(wall_seg)
        print(f"[anchor_mcts] Partial checkpoint saved ({int(done_pairs.sum())}/{n_pairs}) -> {ckpt_p}", flush=True)
        if stop_signum != 0:
            raise SystemExit(128 + stop_signum)
        return

    if not bool(np.all(np.isfinite(b_v7))):
        raise RuntimeError("Non-finite values in relabeled MCTS anchor")

    wall_tot = cum_wall_sec + wall_seg
    alive_vals = np.array([b_v7[bi, q] for bi, q in pairs], dtype=np.float32) if n_pairs > 0 else np.zeros(0, dtype=np.float32)
    ext_seeds: list[int] = []
    if src_meta.get("seed") is not None:
        ext_seeds.append(int(src_meta["seed"]))
    for s in src_meta.get("extend_seeds", []) or []:
        si = int(s)
        if si not in ext_seeds:
            ext_seeds.append(si)
    meta = {
        "mode": "unified",
        "max_lines": 230,
        "rem_horizon": 230,
        "start_level": 18,
        "fixed_level": False,
        "base_lines": 0,
        "seed": int(src_meta["seed"]) if src_meta.get("seed") is not None else None,
        "extend_seeds": ext_seeds,
        "l18_ckpt": src_meta.get("l18_ckpt"),
        "l19_ckpt": src_meta.get("l19_ckpt"),
        "total_rollouts_completed": int(src_meta.get("total_rollouts_completed", 0) or 0),
        "teacher_ckpt": str(ck_p),
        "teacher_target_well": ck_tw_i,
        "src_anchor_npz": str(src_p),
        "search_mode": "mcts",
        "fp16_trunk": bool(use_fp16),
        "mcts_sims": int(args.sims),
        "mcts_k_root": int(args.k_root),
        "mcts_c_puct": float(args.c_puct),
        "mcts_prior_temp": float(args.prior_temp),
        "mcts_backup": str(args.backup),
        "total_anchor_boards": n_tot,
        "burst_boards": int(burst_idx.size),
        "dead_cand_boards": int((b_source == 1).sum()),
        "alive_pairs_relabeled": n_pairs,
        "mcts_pairs_relabeled": n_pairs,
        "single_move_pairs_floored": int(n_single_move_tot) if cfg.num_sims > 0 else 0,
        "no_legal_placements_pairs": int(n_no_legal_tot),
        "burst_v7_mean": round(float(b_v7[burst_idx].mean()), 4) if burst_idx.size > 0 else 0.0,
        "burst_alive_v7_mean": round(float(alive_vals.mean()), 4) if alive_vals.size > 0 else 0.0,
        "wall_sec": round(wall_tot, 2),
    }
    _atomic_save_npz(
        out_p,
        b_rows=b_rows,
        b_lines=b_lines,
        b_level=b_level,
        b_v7=b_v7,
        b_v7_mask=b_v7_mask,
        b_source=b_source,
    )
    tp.atomic_json_save(meta, meta_p)
    if ckpt_p.exists():
        ckpt_p.unlink(missing_ok=True)
    if ckpt_meta_p.exists():
        ckpt_meta_p.unlink(missing_ok=True)
    print(
        f"[anchor_mcts] Saved {out_p} in {wall_tot / 60:.2f}m "
        f"(burst_v7_mean={meta['burst_v7_mean']:.4f}, alive_mean={meta['burst_alive_v7_mean']:.4f}, "
        f"single_mv_floored={meta['single_move_pairs_floored']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
