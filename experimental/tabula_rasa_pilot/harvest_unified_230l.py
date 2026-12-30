#!/usr/bin/env python3
"""Unified 0 -> 230 7-head 2-ply or MCTS harvester for pure-NN NES Tetris.

Plays authentic full 18-start progressive NES Tetris games (lines 0 -> 230, Level 18 -> 29) in a
single 230-line CppBatchEnv. Supports:
  - `--search-mode 2ply`: single unified net or stitched L18 + L19*20/19 teachers.
  - `--search-mode mcts`: single unified net using C++ Batched Expectimax Chance MCTS with
    search-root isolation and a single chunked batched 2-ply floor pass across kept siblings.

Outputs the same .npz + .meta.json schema as harvest_2ply_7head.py (plus `b_mcts_visits` and
`b_mcts_npiece_pre` in MCTS mode) so distill_2ply.py trains directly on merged shards.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_tracker as bt  # noqa: E402
import chance_mcts_search as cmcts  # noqa: E402
import deep_search as ds  # noqa: E402
import harvest_2ply_7head as h2  # noqa: E402
import train_pilot as tp  # noqa: E402

SEAM_LINE = 130
UNIFIED_MAX_LINES = 230
L18_UNIT = float(tp.score_unit_for_level(18))
L19_UNIT = float(tp.score_unit_for_level(19))
L19_TO_L18_RATIO = np.float32(L19_UNIT / L18_UNIT)


def _load_validated_teacher(
    ckpt_path: Path,
    *,
    expected_start_level: int,
    expected_max_lines: int,
    expected_base_lines: int,
    expected_rem_horizon: int,
    expected_seam_ckpt: Path | None,
    seam_max_teq: float = 0.0,
    expected_fixed_level: bool = False,
    input_speed: str = "10hz",
    weights_kind: str,
    device: torch.device,
) -> tuple[tp.ConvRowTransformer, dict[str, Any], str]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for req in ("model_size", "max_lines", "num_bins", "start_level", "fixed_level"):
        if req not in ck or ck[req] is None:
            raise ValueError(f"Teacher checkpoint {ckpt_path} missing metadata key {req!r}")
    if str(ck.get("value_mode", "prev_piece")) != "next_piece":
        raise ValueError(f"Teacher {ckpt_path} must use value_mode='next_piece'")
    use_das = tp.is_das_input_speed(input_speed)
    ck_spd = str(ck.get("input_speed", "10hz"))
    if ck_spd != input_speed:
        raise ValueError(f"Teacher {ckpt_path} input_speed={ck_spd!r} != expected {input_speed!r}")
    if bool(ck.get("use_das_globals", False)) != use_das:
        raise ValueError(f"Teacher {ckpt_path} use_das_globals={bool(ck.get('use_das_globals', False))} != {use_das}")
    if use_das:
        raw_gd = ck.get("global_dim")
        if raw_gd is None:
            raise ValueError(f"Teacher {ckpt_path} missing global_dim for input_speed={input_speed!r}")
        ck_gd = int(raw_gd)
        if ck_gd not in (tp.DAS_SCALAR_GLOBAL_DIM, tp.DAS_GLOBAL_DIM):
            raise ValueError(
                f"Teacher {ckpt_path} global_dim={ck_gd} invalid for input_speed={input_speed!r} "
                f"(expected {tp.DAS_SCALAR_GLOBAL_DIM} or {tp.DAS_GLOBAL_DIM})"
            )
        das_enc = tp.das_encoding_for_global_dim(ck_gd)
        if "das_encoding" in ck and ck["das_encoding"] is not None and str(ck["das_encoding"]) != das_enc:
            raise ValueError(f"Teacher {ckpt_path} das_encoding={ck['das_encoding']!r} != global_dim={ck_gd} ({das_enc})")
    else:
        raw_gd = ck.get("global_dim")
        if raw_gd is not None and int(raw_gd) != tp.BASE_GLOBAL_DIM:
            raise ValueError(
                f"Teacher {ckpt_path} global_dim={raw_gd} != {tp.BASE_GLOBAL_DIM} for input_speed={input_speed!r}"
            )
        das_enc = "none"
    if int(ck["start_level"]) != expected_start_level:
        raise ValueError(f"Teacher {ckpt_path} start_level={ck['start_level']} != {expected_start_level}")
    if bool(ck["fixed_level"]) != bool(expected_fixed_level):
        raise ValueError(
            f"Teacher {ckpt_path} fixed_level={bool(ck['fixed_level'])} != {bool(expected_fixed_level)}"
        )
    if int(ck["max_lines"]) != expected_max_lines:
        raise ValueError(f"Teacher {ckpt_path} max_lines={ck['max_lines']} != {expected_max_lines}")
    if int(ck.get("base_lines", 0) or 0) != expected_base_lines:
        raise ValueError(f"Teacher {ckpt_path} base_lines={ck.get('base_lines')} != {expected_base_lines}")
    rem_h = tp.resolve_rem_horizon(expected_max_lines, ck.get("rem_horizon"))
    if rem_h != expected_rem_horizon:
        raise ValueError(f"Teacher {ckpt_path} rem_horizon={rem_h} != {expected_rem_horizon}")

    if expected_seam_ckpt is not None:
        ck_seam = str(ck.get("seam_ckpt") or "").strip()
        if not ck_seam:
            raise ValueError(f"Teacher {ckpt_path} missing seam_ckpt metadata")
        if Path(ck_seam).expanduser().resolve() != expected_seam_ckpt.expanduser().resolve():
            raise ValueError(
                f"Teacher {ckpt_path} seam_ckpt={ck_seam!r} != expected {str(expected_seam_ckpt)!r}"
            )
        ck_seam_max = ck.get("seam_max_teq")
        if ck_seam_max is None or not math.isfinite(float(ck_seam_max)) or not math.isfinite(float(seam_max_teq)):
            raise ValueError(
                f"Teacher {ckpt_path} seam_max_teq={ck_seam_max!r} invalid/non-finite (expected {seam_max_teq!r})"
            )
        if abs(float(ck_seam_max) - float(seam_max_teq)) > 1e-3:
            raise ValueError(
                f"Teacher {ckpt_path} seam_max_teq={float(ck_seam_max)} != expected {float(seam_max_teq)}"
            )
    else:
        ck_seam = str(ck.get("seam_ckpt") or "").strip()
        ck_seam_max = float(ck.get("seam_max_teq", 0.0) or 0.0)
        if ck_seam or abs(ck_seam_max) > 1e-6:
            raise ValueError(
                f"Teacher {ckpt_path} unexpectedly carries seam_ckpt={ck_seam!r} / seam_max_teq={ck_seam_max}"
            )

    model = tp.build_tabula_rasa_model(
        str(ck["model_size"]),
        expected_max_lines,
        int(ck["num_bins"]),
        start_level=expected_start_level,
        fixed_level=bool(expected_fixed_level),
        base_lines=expected_base_lines,
        value_mode="next_piece",
        seam_max_teq=seam_max_teq,
        hl_v_min=float(ck["v_min"]) if ("v_min" in ck and ck["v_min"] is not None) else None,
        hl_v_max=float(ck["v_max"]) if ("v_max" in ck and ck["v_max"] is not None) else None,
        use_das_globals=use_das,
        das_encoding=das_enc,
    ).to(device)
    skey = "ema_state_dict" if weights_kind == "ema" else "state_dict"
    if skey not in ck:
        raise KeyError(f"Teacher {ckpt_path} missing {skey!r}")
    tp.validate_hlgauss_edges_match(ck[skey], float(model.head.v_min), float(model.head.v_max), str(ckpt_path))
    model.load_state_dict(ck[skey], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ck, skey


def _eval_slice_dedup_all7(
    lib: ctypes.CDLL,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    rows: np.ndarray,
    piece: np.ndarray,
    lines_model: np.ndarray,
    level: np.ndarray,
    *,
    model_max_lines: int,
    model_rem_horizon: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    stats: ds.SearchStats,
    ply_idx: int,
) -> np.ndarray:
    """Evaluates E_q[V(rows, q)] with exact NES spawn-collision masking and C++ board dedup."""
    n = int(rows.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float32)

    nt_rows = np.ascontiguousarray(rows, dtype=np.uint16)
    nt_lines = np.ascontiguousarray(lines_model, dtype=np.int32)
    nt_level = np.ascontiguousarray(level, dtype=np.int32)
    if n > 1:
        uniq_idx = np.empty(n, dtype=np.int32)
        inv_map = np.empty(n, dtype=np.int32)
        u_n = int(
            lib.tr_dedup_boards(
                n,
                nt_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                nt_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                nt_level.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                uniq_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                inv_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
        )
        if u_n <= 0:
            raise RuntimeError(f"tr_dedup_boards failed (n={n}, rc={u_n})")
        if u_n == n:
            u_rows, u_lines, u_level = nt_rows, nt_lines, nt_level
        else:
            u_sel = uniq_idx[:u_n]
            u_rows, u_lines, u_level = nt_rows[u_sel], nt_lines[u_sel], nt_level[u_sel]
    else:
        u_n = 1
        inv_map = np.zeros(1, dtype=np.int32)
        u_rows, u_lines, u_level = nt_rows, nt_lines, nt_level

    stats.record(ply_idx, n, u_n)
    raw7 = tp.infer_all7_values(
        model, fe, u_rows, u_lines, u_level,
        model_max_lines, device, max_batch, use_bf16,
        rem_horizon=model_rem_horizon,
    )
    spawn_alive = (
        ((u_rows[:, 0:1] & tp.NES_SPAWN_ROW0_MASK[None, :]) == 0)
        & ((u_rows[:, 1:2] & tp.NES_SPAWN_ROW1_MASK[None, :]) == 0)
    )
    v7_u = np.where(spawn_alive, np.clip(raw7, 0.0, float(model.head.v_max)), np.float32(0.0))
    v_exp_u = np.einsum("uq,pq->up", v7_u, tp.NES_TRANSITION_PROB)
    return v_exp_u[inv_map, piece].astype(np.float32, copy=False)


def eval_stitched_candidates_q(
    lib: ctypes.CDLL,
    m18: tp.ConvRowTransformer,
    m19: tp.ConvRowTransformer | None,
    fe: tp.BoardFeatureExtractor,
    rows: np.ndarray,
    piece: np.ndarray,
    lines: np.ndarray,
    level: np.ndarray,
    reward_raw: np.ndarray,
    terminal: np.ndarray,
    hit_cap: np.ndarray,
    *,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    stats: ds.SearchStats,
    ply_idx: int,
    seam_line: int = SEAM_LINE,
    max_lines: int = UNIFIED_MAX_LINES,
) -> np.ndarray:
    """Scores unified 0..230 candidates in L18 Teq using a single unified net (m19=None) or stitched m18+m19."""
    n = int(rows.shape[0])
    v_cont = np.zeros(n, dtype=np.float32)
    live_m = terminal == 0
    if bool(np.any(live_m)):
        if m19 is None:
            live_idx = np.flatnonzero(live_m)
            live_l = lines[live_idx]
            if int(live_l.min()) < 0 or int(live_l.max()) >= max_lines:
                raise ValueError(f"Out-of-range unified live lines [{int(live_l.min())}, {int(live_l.max())}]")
            v_cont[live_idx] = _eval_slice_dedup_all7(
                lib, m18, fe, rows[live_idx], piece[live_idx], live_l, level[live_idx],
                model_max_lines=max_lines, model_rem_horizon=max_lines,
                device=device, max_batch=max_batch, use_bf16=use_bf16, stats=stats, ply_idx=ply_idx,
            )
        else:
            l18_idx = np.flatnonzero(live_m & (lines < seam_line))
            if l18_idx.size > 0:
                v_cont[l18_idx] = _eval_slice_dedup_all7(
                    lib, m18, fe, rows[l18_idx], piece[l18_idx], lines[l18_idx], level[l18_idx],
                    model_max_lines=seam_line, model_rem_horizon=max_lines,
                    device=device, max_batch=max_batch, use_bf16=use_bf16, stats=stats, ply_idx=ply_idx,
                )
            l19_idx = np.flatnonzero(live_m & (lines >= seam_line))
            if l19_idx.size > 0:
                local_l = lines[l19_idx] - np.int32(seam_line)
                if int(local_l.min()) < 0 or int(local_l.max()) >= (max_lines - seam_line):
                    raise ValueError(
                        f"Out-of-range L19 local lines [{int(local_l.min())}, {int(local_l.max())}]"
                    )
                v_l19 = _eval_slice_dedup_all7(
                    lib, m19, fe, rows[l19_idx], piece[l19_idx], local_l, level[l19_idx],
                    model_max_lines=(max_lines - seam_line), model_rem_horizon=(max_lines - seam_line),
                    device=device, max_batch=max_batch, use_bf16=use_bf16, stats=stats, ply_idx=ply_idx,
                )
                v_cont[l19_idx] = v_l19 * L19_TO_L18_RATIO

    dead_spawn = (terminal == 1) & (hit_cap == 0)
    if bool(np.any(dead_spawn)):
        v_cont[dead_spawn] = np.float32(tp.DEAD_SPAWN_TIEBREAK)
    return (reward_raw * np.float32(1.0 / L18_UNIT) + v_cont).astype(np.float32, copy=False)


def compute_unified_2ply_k5_with_7head(
    lib: ctypes.CDLL,
    env: tp.CppBatchEnv,
    total: int,
    m18: tp.ConvRowTransformer,
    m19: tp.ConvRowTransformer | None,
    fe: tp.BoardFeatureExtractor,
    *,
    k1: int,
    v_max_unified: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    max_parents_chunk: int,
    stats: ds.SearchStats,
    seam_line: int = SEAM_LINE,
    max_lines: int = UNIFIED_MAX_LINES,
    in_burst: np.ndarray | None = None,
    burst_style: np.ndarray | None = None,
    include_burst_cand: bool = False,
    extra_rand_prob: float = 0.0,
    rng: np.random.Generator | None = None,
    burst_local_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, np.ndarray, np.ndarray]]]:
    """Computes top-k1 (+ optional (k1+1)-th exploratory candidate) unified 2-ply Q & 7-head v7 across lines 0..229."""
    if not math.isfinite(extra_rand_prob) or not (0.0 <= extra_rand_prob <= 1.0):
        raise ValueError(f"extra_rand_prob must be finite in [0, 1], got {extra_rand_prob}")
    if extra_rand_prob > 0.0 and rng is None:
        raise ValueError("rng is required when extra_rand_prob > 0")
    q1 = eval_stitched_candidates_q(
        lib, m18, m19, fe,
        env.rows[:total], env.piece[:total], env.lines[:total], env.level[:total],
        env.reward[:total], env.terminal[:total], env.hit_line_cap[:total],
        device=device, max_batch=max_batch, use_bf16=use_bf16,
        stats=stats, ply_idx=0, seam_line=seam_line, max_lines=max_lines,
    )
    term1 = env.terminal[:total]
    hit1 = env.hit_line_cap[:total]
    r1_teq = env.reward[:total] * np.float32(1.0 / L18_UNIT)

    burst_local: np.ndarray | None = None
    if in_burst is not None and bool(np.any(in_burst)):
        if rng is None:
            raise ValueError("rng is required when in_burst has active games")
        burst_local = h2._pick_burst_moves_local(env, q1, in_burst, burst_style, rng)
        if burst_local_out is not None:
            burst_local_out[:] = burst_local
    elif burst_local_out is not None:
        burst_local_out.fill(-1)

    game_cands: list[tuple[int, np.ndarray]] = []
    nt_global_list: list[int] = []
    nt_pos_map: dict[int, int] = {}

    for g in range(env.num_games):
        st = int(env.offsets[g])
        en = int(env.offsets[g + 1])
        cnt = en - st
        if cnt <= 0:
            continue
        if cnt <= k1:
            sel_local = np.arange(cnt, dtype=np.int32)
        else:
            q_sl = q1[st:en]
            sel_local = np.argpartition(q_sl, -k1)[-k1:].astype(np.int32)
            best_rel = int(np.argmax(q_sl))
            if best_rel not in sel_local:
                worst_pos = int(np.argmin(q_sl[sel_local]))
                sel_local[worst_pos] = best_rel
            extra_rel = -1
            if (
                include_burst_cand
                and burst_local is not None
                and int(burst_local[g]) >= 0
                and int(burst_local[g]) not in sel_local
            ):
                extra_rel = int(burst_local[g])
            elif extra_rand_prob > 0.0 and float(rng.random()) < extra_rand_prob:
                assert rng is not None
                rem_mask = np.ones(cnt, dtype=bool)
                rem_mask[sel_local] = False
                rem_pool = np.flatnonzero(rem_mask)
                if rem_pool.size > 0:
                    extra_rel = int(rem_pool[int(rng.integers(0, rem_pool.size))])
            if extra_rel >= 0:
                sel_local = np.append(sel_local, np.int32(extra_rel))
        cands = (st + sel_local).astype(np.int32)
        game_cands.append((g, cands))
        for c_idx in cands:
            ci = int(c_idx)
            if term1[ci] == 0 and ci not in nt_pos_map:
                nt_pos_map[ci] = len(nt_global_list)
                nt_global_list.append(ci)

    nt_arr = np.asarray(nt_global_list, dtype=np.int32)
    n_nt = int(nt_arr.size)
    v7_nt = np.zeros((n_nt, tp.NUM_PIECES), dtype=np.float32)
    q2_nt = np.zeros(n_nt, dtype=np.float32)

    if n_nt > 0:
        par_rows = env.rows[nt_arr]
        par_piece = env.piece[nt_arr]
        par_lines = env.lines[nt_arr]
        par_level = env.level[nt_arr]
        par_r_teq = r1_teq[nt_arr]

        for cs in range(0, n_nt, max_parents_chunk):
            ce = min(n_nt, cs + max_parents_chunk)
            slot_off, c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit = ds._expand_boards_all7_np(
                lib,
                par_rows[cs:ce],
                par_lines[cs:ce],
                par_level[cs:ce],
                max_lines=max_lines,
                start_level=18,
                fixed_level=False,
                base_lines=0,
            )
            q_child = eval_stitched_candidates_q(
                lib, m18, m19, fe,
                c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit,
                device=device, max_batch=max_batch, use_bf16=use_bf16,
                stats=stats, ply_idx=1, seam_line=seam_line, max_lines=max_lines,
            )
            v7_chunk = h2._reduce_per_piece_max_np(slot_off, q_child, ce - cs, v_max_unified)
            v7_nt[cs:ce] = v7_chunk
            q2_nt[cs:ce] = ds._reduce_expectimax_np(
                lib, par_piece[cs:ce], par_r_teq[cs:ce], slot_off, q_child
            )

    q2_masked = np.full(total, np.float32(tp.MASKED_Q_SENTINEL), dtype=np.float32)
    records: list[tuple[int, np.ndarray, np.ndarray]] = []
    for g, cands in game_cands:
        k_g = int(cands.size)
        v7_g = np.zeros((k_g, tp.NUM_PIECES), dtype=np.float32)
        q2_g = np.empty(k_g, dtype=np.float32)
        for j, c_idx in enumerate(cands):
            ci = int(c_idx)
            if term1[ci] != 0:
                q_t = float(r1_teq[ci]) + (float(tp.DEAD_SPAWN_TIEBREAK) if hit1[ci] == 0 else 0.0)
                q2_g[j] = np.float32(q_t)
            else:
                pos = nt_pos_map[ci]
                v7_g[j] = v7_nt[pos]
                q2_g[j] = q2_nt[pos]
        q2_masked[cands] = q2_g
        order = np.argsort(-q2_g, kind="stable")
        records.append((g, cands[order], v7_g[order]))

    return q1, q2_masked, records


def _select_unified_danger_moves(
    env: tp.CppBatchEnv,
    q1: np.ndarray,
    q2_masked: np.ndarray,
    taus: np.ndarray,
    in_burst: np.ndarray,
    burst_style: np.ndarray,
    k1: int,
    rng: np.random.Generator,
    prepicked_burst_local: np.ndarray | None = None,
) -> np.ndarray:
    """Selects danger moves using Clean Height-Push bursts + high-tau top-10 bursts."""
    chosen_raw, _ = env.select_boltzmann(q2_masked, taus, 0.05, 0.45, top_k=max(2, k1))
    chosen = chosen_raw.copy()
    burst_local = (
        prepicked_burst_local
        if prepicked_burst_local is not None
        else h2._pick_burst_moves_local(env, q1, in_burst, burst_style, rng)
    )
    active = np.flatnonzero(burst_local >= 0)
    if active.size > 0:
        chosen[active] = burst_local[active]
    return chosen


def _pick_3style_burst_moves_local(
    env: tp.CppBatchEnv,
    in_burst: np.ndarray,
    burst_style: np.ndarray,
    burst_target_h: np.ndarray,
    burst_ends: np.ndarray,
    step_num: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """3-style organic burst move picker matching OrganicBurstTracker.

    Mutates `burst_ends` in-place when early-stopping at `burst_target_h` or when all legal moves
    are terminal (`pool.size == 0`).

    Styles:
      0 (Clean Up-Stack): uniform among min-hole, zero-line-clear placements; stops early at target_h.
      1 (Clean Height-Push): random from top-3 highest-max_h, min-hole, zero-clear; stops early at target_h.
      2 (Uniform-Random): uniform across all non-terminal legal placements.
    """
    return bt.pick_3style_burst_moves(
        env,
        in_burst,
        burst_style,
        burst_target_h,
        burst_ends,
        step_num,
        rng,
        min_candidates=2,
    )


def harvest_unified_230l(
    lib: ctypes.CDLL,
    m18: tp.ConvRowTransformer,
    m19: tp.ConvRowTransformer | None,
    fe: tp.BoardFeatureExtractor,
    *,
    clean_games: int,
    danger_games: int,
    batch_games: int,
    k1: int,
    max_pieces: int,
    num_bins: int,
    seed: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    max_parents_chunk: int,
    extra_rand_prob: float = 0.0,
    include_burst_cand: bool = False,
    l19_danger_frac: float = 0.40,
    search_mode: str = "2ply",
    mcts_sims: int = 500,
    mcts_k_root: int = 12,
    mcts_c_puct: float = 1.0,
    mcts_prior_temp: float = 0.20,
    mcts_backup: str = "max",
    fp16_trunk: bool = False,
    danger_burst_styles: str = "2style",
    danger_clean_frac: float = 0.45,
    danger_height_frac: float = 0.35,
    seam_eval: tp.SeamPayoutEvaluator | None = None,
    start_pool_data: tuple[Any, ...] | None = None,
    start_pool_frac: float = 0.0,
    start_pool_npz: str = "",
    stop_check: Callable[[], bool] | None = None,
    log_prefix: str = "[harvest_u230]",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Harvests clean and danger-burst unified 0 -> 230 trajectories via 2-ply or Chance MCTS."""
    ds.bind_deep_search_lib(lib)
    if search_mode not in ("2ply", "mcts"):
        raise ValueError(f"search_mode must be '2ply' or 'mcts', got {search_mode!r}")
    if search_mode == "mcts" and m19 is not None:
        raise ValueError("search_mode='mcts' requires a single unified model (m19=None)")
    pf = float(start_pool_frac)
    if not math.isfinite(pf) or not (0.0 <= pf <= 1.0):
        raise ValueError(f"start_pool_frac must be finite in [0, 1], got {start_pool_frac}")
    if pf > 0.0 and start_pool_data is None:
        raise ValueError("start_pool_data is required when start_pool_frac > 0")
    if pf == 0.0 and start_pool_data is not None:
        raise ValueError("start_pool_data must be None when start_pool_frac == 0")
    if search_mode == "2ply" and (seam_eval is not None or pf > 0.0):
        raise ValueError(
            "seam_eval and start_pool are only wired for search_mode='mcts' in harvest_unified_230l; "
            "use harvest_2ply_7head.py for unified 2-ply harvests with seam/start-pool"
        )
    if seam_eval is not None:
        seam_eval.validate_caller_regime(
            18, False, 0, UNIFIED_MAX_LINES,
            caller_input_speed="10hz", caller_use_das=False, caller_name="harvest_u230",
        )
        if m19 is not None:
            raise ValueError("seam_eval cannot be combined with stitched m19 teacher")
    if danger_burst_styles not in ("2style", "3style"):
        raise ValueError(f"danger_burst_styles must be '2style' or '3style', got {danger_burst_styles!r}")
    if search_mode == "2ply" and danger_burst_styles == "3style":
        raise ValueError("danger_burst_styles='3style' is only supported with search_mode='mcts'")
    if search_mode == "mcts" and danger_burst_styles == "2style" and bool(include_burst_cand):
        raise ValueError("search_mode='mcts' with include_burst_cand=True requires danger_burst_styles='3style'")
    if bool(getattr(m18, "fp16_trunk_mode", False)) != bool(fp16_trunk):
        raise ValueError(
            f"fp16_trunk={bool(fp16_trunk)} does not match m18.fp16_trunk_mode={bool(getattr(m18, 'fp16_trunk_mode', False))}"
        )
    if not (math.isfinite(danger_clean_frac) and math.isfinite(danger_height_frac)
            and 0.0 <= danger_clean_frac <= 1.0 and 0.0 <= danger_height_frac <= 1.0
            and danger_clean_frac + danger_height_frac <= 1.0 + 1e-9):
        raise ValueError(f"Invalid 3-style fractions clean={danger_clean_frac}, height={danger_height_frac}")
    cmcts.ChanceMctsConfig(
        num_sims=int(mcts_sims), k_root=int(mcts_k_root), c_puct=float(mcts_c_puct),
        prior_temp=float(mcts_prior_temp), backup_mode=str(mcts_backup),
    ).validate()
    if int(mcts_k_root) > 0 and int(mcts_k_root) < k1:
        raise ValueError(f"mcts_k_root ({mcts_k_root}) must be 0 or >= k1 ({k1})")
    erp = float(extra_rand_prob)
    if not math.isfinite(erp) or not (0.0 <= erp <= 1.0):
        raise ValueError(f"extra_rand_prob must be finite in [0, 1], got {extra_rand_prob}")
    l19f = float(l19_danger_frac)
    if not math.isfinite(l19f) or not (0.0 <= l19f <= 1.0):
        raise ValueError(f"l19_danger_frac must be finite in [0, 1], got {l19_danger_frac}")
    is_mcts = search_mode == "mcts"
    mcts_lib = cmcts.load_mcts_lib() if is_mcts else None
    mcts_cfg = (
        cmcts.ChanceMctsConfig(
            name=f"harvest_mcts_s{mcts_sims}",
            num_sims=int(mcts_sims),
            k_root=int(mcts_k_root),
            c_puct=float(mcts_c_puct),
            prior_temp=float(mcts_prior_temp),
            backup_mode=str(mcts_backup),
            dedup=True,
        )
        if is_mcts
        else None
    )
    if pf == 0.0 and str(start_pool_npz).strip():
        raise ValueError("start_pool_npz must be empty when start_pool_frac == 0")
    score_unit_u = float(L18_UNIT)
    # In unified mode derive v_max from the loaded teacher head so explicit HL-Gauss bounds
    # match the model and seam-enabled MCTS; preserve the 230L bound in stitched L18+L19 mode.
    if m19 is None:
        v_max_unified = float(m18.head.v_max)
    else:
        _, v_max_unified = tp.compute_hlgauss_bounds(
            UNIFIED_MAX_LINES, num_bins, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
        )
    rng = np.random.default_rng(seed + 777)
    stats = ds.SearchStats()
    t0 = time.time()
    floor_leaves_total = 0
    floor_boards_total = 0
    outside_extra_total = 0
    mcts_moves_count = 0
    interrupted_partial_batch = False

    batch_payloads: list[dict[str, np.ndarray]] = []
    clean_summaries: list[tp.EpisodeSummary] = []
    danger_summaries: list[tp.EpisodeSummary] = []
    clean_seam_pts: list[float] = []
    danger_seam_pts: list[float] = []
    next_game_id = 0
    interrupted = False
    m18.eval()
    if m19 is not None:
        m19.eval()

    def _run_phase(n_games: int, is_clean: bool, phase_seed: int) -> None:
        nonlocal next_game_id, interrupted, interrupted_partial_batch
        nonlocal floor_leaves_total, floor_boards_total, outside_extra_total, mcts_moves_count
        if n_games <= 0 or interrupted:
            return
        n_batches = (n_games + batch_games - 1) // batch_games
        for b_idx in range(n_batches):
            if stop_check is not None and stop_check():
                interrupted = True
                break
            cur_n = min(batch_games, n_games - b_idx * batch_games)
            batch_base_gid = next_game_id
            next_game_id += cur_n

            slot_steps: list[list[dict[str, Any]]] = [[] for _ in range(cur_n)]
            slot_done = np.zeros(cur_n, dtype=bool)
            slot_summaries: list[tp.EpisodeSummary | None] = [None] * cur_n
            burst_target_h = np.full(cur_n, 20, dtype=np.int32)

            if is_clean:
                taus = np.zeros(cur_n, dtype=np.float32)
                is_l19_danger = np.zeros(cur_n, dtype=bool)
                burst_starts = np.full(cur_n, 999999, dtype=np.int32)
                burst_ends = np.full(cur_n, -1, dtype=np.int32)
                l19_trigger_lines = np.full(cur_n, 999999, dtype=np.int32)
                l19_burst_lens = np.zeros(cur_n, dtype=np.int32)
                burst_style = np.zeros(cur_n, dtype=np.int8)
            else:
                u = np.linspace(0.0, 1.0, cur_n, dtype=np.float64)
                rng.shuffle(u)
                taus = (0.12 * (0.48 / 0.12) ** u).astype(np.float32)
                has_burst = rng.random(cur_n) < 0.95
                # 60% L18 bursts; 40% L19->29 danger games play greedy through L0..129 so ~99%
                # enter L19 alive, then trigger by line count in [130, 215].
                is_l19_danger = rng.random(cur_n) < l19f
                st_l18_hi = max(12, min(280, max_pieces - 20))
                st_l18 = rng.integers(8, st_l18_hi, size=cur_n)
                if danger_burst_styles == "3style":
                    u_st = rng.random(cur_n)
                    burst_style = np.where(
                        u_st < danger_clean_frac,
                        0,
                        np.where(u_st < danger_clean_frac + danger_height_frac, 1, 2),
                    ).astype(np.int8)
                    l18_len = np.where(
                        burst_style == 0,
                        rng.integers(8, 19, size=cur_n),
                        np.where(
                            burst_style == 1,
                            rng.integers(6, 17, size=cur_n),
                            rng.integers(3, 8, size=cur_n),
                        ),
                    )
                    l19_burst_lens = np.where(
                        burst_style == 0,
                        rng.integers(5, 12, size=cur_n),
                        np.where(
                            burst_style == 1,
                            rng.integers(5, 11, size=cur_n),
                            rng.integers(3, 7, size=cur_n),
                        ),
                    ).astype(np.int32)
                    burst_target_h = np.where(
                        burst_style == 0,
                        rng.integers(14, 19, size=cur_n),
                        np.where(burst_style == 1, rng.integers(15, 19, size=cur_n), 20),
                    ).astype(np.int32)
                else:
                    burst_style = np.where(
                        is_l19_danger,
                        (rng.random(cur_n) < 0.60).astype(np.int8),
                        (rng.random(cur_n) < 0.70).astype(np.int8),
                    )
                    l18_len = np.where(
                        burst_style == 1,
                        rng.integers(8, 17, size=cur_n),
                        rng.integers(5, 11, size=cur_n),
                    )
                    l19_burst_lens = np.where(
                        burst_style == 1,
                        rng.integers(5, 11, size=cur_n),
                        rng.integers(3, 7, size=cur_n),
                    ).astype(np.int32)
                burst_starts = np.where(has_burst & (~is_l19_danger), st_l18, 999999).astype(np.int32)
                burst_ends = np.where(has_burst & (~is_l19_danger), burst_starts + l18_len, -1).astype(np.int32)
                l19_trigger_lines = np.where(
                    has_burst & is_l19_danger,
                    rng.integers(130, 216, size=cur_n),
                    999999,
                ).astype(np.int32)

            step_num = np.zeros(cur_n, dtype=np.int32)
            cur_game_lines = np.zeros(cur_n, dtype=np.int32)
            b_seed = phase_seed + b_idx * 10007
            batch_aborted = False
            burst_local_buf = np.full(cur_n, -1, dtype=np.int32)
            last_hb = time.time()
            hb_step = 0
            mcts_ctx = (
                cmcts.CppBatchMcts(
                    mcts_lib, cur_n, UNIFIED_MAX_LINES, 18, False, 0,
                    score_unit_u, float(v_max_unified), mcts_cfg,
                    seam_enabled=(seam_eval is not None),
                )
                if is_mcts
                else None
            )
            try:
                with tp.CppBatchEnv(
                    lib, cur_n, UNIFIED_MAX_LINES, max_pieces, seed_frac=0.0, seed=b_seed,
                    start_level=18, fixed_level=False, base_lines=0,
                ) as env:
                    if pf > 0.0:
                        assert start_pool_data is not None
                        env.set_start_pool(pf, start_pool_data[0], start_pool_data[1], start_pool_data[2])
                        env.reset_all(b_seed, force_vanilla=False)
                    while not np.all(slot_done):
                        if stop_check is not None and stop_check():
                            interrupted = True
                            batch_aborted = True
                            break
                        total = env.expand()
                        if total == 0:
                            break
                        if hb_step == 0 and pf > 0.0:
                            # Seed initial line counts for pool-started games before step 0 burst/temp checks.
                            for g_i in range(cur_n):
                                st_i = int(env.offsets[g_i])
                                if int(env.offsets[g_i + 1]) > st_i:
                                    cur_game_lines[g_i] = int(env.lines[st_i])
                        hb_step += 1
                        now_t = time.time()
                        if now_t - last_hb >= 60.0:
                            act_cnt = int((~slot_done).sum())
                            el_all = max(now_t - t0, 1e-6)
                            med_l = int(np.median(cur_game_lines[~slot_done])) if act_cnt > 0 else UNIFIED_MAX_LINES
                            print(
                                f"  {log_prefix} hb {'clean' if is_clean else 'danger'} b{b_idx + 1} step={hb_step} "
                                f"active={act_cnt}/{cur_n} medL={med_l} | "
                                f"{el_all / 60.0:.1f}m ({stats.uniq_boards_eval / el_all:,.0f} uniq b/s)",
                                flush=True,
                            )
                            last_hb = now_t
                        if is_clean:
                            in_burst = np.zeros(cur_n, dtype=bool)
                        else:
                            # Arm L19 line-triggered bursts once game crosses its target line in [130, 215]
                            trig_now = is_l19_danger & (burst_starts >= 999999) & (cur_game_lines >= l19_trigger_lines)
                            if bool(np.any(trig_now)):
                                burst_starts = np.where(trig_now, step_num, burst_starts)
                                burst_ends = np.where(trig_now, step_num + l19_burst_lens, burst_ends)
                            in_burst = (step_num >= burst_starts) & (step_num < burst_ends)

                        seam_payout_buf = np.zeros(total, dtype=np.float32)
                        if is_mcts:
                            assert mcts_ctx is not None
                            if (not is_clean) and bool(np.any(in_burst)):
                                if danger_burst_styles == "3style":
                                    burst_local_buf[:] = _pick_3style_burst_moves_local(
                                        env, in_burst, burst_style, burst_target_h, burst_ends, step_num, rng
                                    )
                                else:
                                    # In 2-style mode, burst moves depend on q1 and are selected after MCTS returns.
                                    burst_local_buf.fill(-1)
                            else:
                                burst_local_buf.fill(-1)
                            forced_arg = (
                                burst_local_buf
                                if (include_burst_cand and (not is_clean) and danger_burst_styles == "3style")
                                else None
                            )
                            q1, q2_masked, m_recs, f_info = cmcts.compute_chance_mcts_with_7head(
                                lib, mcts_ctx, env, total, m18, fe,
                                k_keep=k1, max_lines=UNIFIED_MAX_LINES, score_unit=score_unit_u,
                                device=device, max_batch=max_batch, use_bf16=use_bf16,
                                stats=stats, rem_horizon=UNIFIED_MAX_LINES,
                                max_parents_chunk=max_parents_chunk,
                                forced_extra_local=forced_arg,
                                extra_rand_prob=float(extra_rand_prob),
                                rng=rng,
                                seam_eval=seam_eval,
                                seam_payout_out=seam_payout_buf,
                            )
                            floor_leaves_total += int(f_info["floor_leaves"])
                            floor_boards_total += int(f_info["floor_boards"])
                            outside_extra_total += int(f_info["outside_extra"])
                            mcts_moves_count += int(len(m_recs))
                            recs_iter: list[tuple[int, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]] = [
                                (g, cands, v7_g, vis_g, np_pre_g, qp_g)
                                for (g, cands, v7_g, vis_g, np_pre_g, qp_g) in m_recs
                            ]
                            # Mask out outside-k_root 2-ply exploratory candidates from action selection
                            # so clean games and pre-seam/Boltzmann play follow MCTS values strictly.
                            q_play_masked = np.full(total, np.float32(tp.MASKED_Q_SENTINEL), dtype=np.float32)
                            in_root_best_by_g: dict[int, int] = {}
                            for g, cands, _v7_g, _vis_g, _npp, qp_g in recs_iter:
                                assert qp_g is not None
                                in_r_pos = np.flatnonzero(np.isfinite(qp_g))
                                if in_r_pos.size == 0:
                                    raise RuntimeError(f"Game {g} has zero in-root MCTS candidates")
                                q_play_masked[cands[in_r_pos]] = q2_masked[cands[in_r_pos]]
                                in_root_best_by_g[g] = int(cands[int(in_r_pos[0])])
                            if is_clean:
                                chosen = np.zeros(cur_n, dtype=np.int32)
                                for g, best_ci in in_root_best_by_g.items():
                                    chosen[g] = best_ci - int(env.offsets[g])
                            else:
                                eff_taus = np.where(is_l19_danger & (cur_game_lines < SEAM_LINE), np.float32(0.0), taus)
                                if danger_burst_styles == "3style":
                                    chosen_raw, _ = env.select_boltzmann(q_play_masked, eff_taus, 0.05, 0.45, top_k=max(2, k1))
                                    chosen = chosen_raw.copy()
                                    act_b = np.flatnonzero(burst_local_buf >= 0)
                                    if act_b.size > 0:
                                        chosen[act_b] = burst_local_buf[act_b]
                                else:
                                    chosen = _select_unified_danger_moves(
                                        env, q1, q_play_masked, eff_taus, in_burst, burst_style, k1, rng,
                                        prepicked_burst_local=None,
                                    )
                        else:
                            q1, q2_masked, recs_2ply = compute_unified_2ply_k5_with_7head(
                                lib, env, total, m18, m19, fe,
                                k1=k1, v_max_unified=v_max_unified,
                                device=device, max_batch=max_batch, use_bf16=use_bf16,
                                max_parents_chunk=max_parents_chunk, stats=stats,
                                in_burst=(None if is_clean else in_burst),
                                burst_style=(None if is_clean else burst_style),
                                include_burst_cand=(bool(include_burst_cand) and (not is_clean)),
                                extra_rand_prob=float(extra_rand_prob),
                                rng=rng,
                                burst_local_out=burst_local_buf,
                            )
                            recs_iter = [(g, cands, v7_g, None, None, None) for (g, cands, v7_g) in recs_2ply]
                            in_root_best_by_g = {g: int(cands[0]) for (g, cands, _v7_g) in recs_2ply}
                            if is_clean:
                                chosen, _ = env.select_boltzmann(q2_masked, taus, 0.03, 0.40, top_k=max(2, k1))
                            else:
                                eff_taus = np.where(is_l19_danger & (cur_game_lines < SEAM_LINE), np.float32(0.0), taus)
                                chosen = _select_unified_danger_moves(
                                    env, q1, q2_masked, eff_taus, in_burst, burst_style, k1, rng,
                                    prepicked_burst_local=burst_local_buf,
                                )

                        for g, cands, v7_g, vis_g, np_pre_g, _qp_g in recs_iter:
                            if slot_done[g]:
                                continue
                            st_all = int(env.offsets[g])
                            en_all = int(env.offsets[g + 1])
                            prev_p = int(env.piece[cands[0]])
                            chosen_ci = st_all + int(chosen[g])
                            if not (st_all <= chosen_ci < en_all):
                                raise RuntimeError(f"Out-of-range chosen index {chosen[g]} for game {g}")
                            if slot_steps[g]:
                                slot_steps[g][-1]["next_piece_spawned"] = prev_p

                            q1_g = q1[cands].astype(np.float32, copy=True)
                            q2_g = q2_masked[cands].astype(np.float32, copy=True)
                            best_1ply_global = st_all + int(np.argmax(q1[st_all:en_all]))
                            best_search_global = in_root_best_by_g[g]
                            disagreed = int(
                                best_1ply_global != best_search_global
                                and float(q2_masked[best_search_global]) > float(q2_masked[best_1ply_global]) + 1e-6
                            )
                            is_ch = (cands == chosen_ci).astype(np.uint8)
                            if is_clean and int(is_ch.sum()) != 1:
                                raise RuntimeError(f"Clean greedy move missing from kept cands on game {g}")
                            ch_hit_cap = int(env.hit_line_cap[chosen_ci])
                            ch_seam = (
                                float(seam_payout_buf[chosen_ci])
                                if (ch_hit_cap == 1 and seam_eval is not None)
                                else 0.0
                            )
                            st_dict: dict[str, Any] = {
                                "rows": env.rows[cands].copy(),
                                "lines": env.lines[cands].astype(np.int16, copy=True),
                                "level": env.level[cands].astype(np.uint8, copy=True),
                                "v7": v7_g.copy(),
                                "is_chosen": is_ch,
                                "imm_teq": (env.reward[cands] * np.float32(1.0 / L18_UNIT)).copy(),
                                "term": env.terminal[cands].astype(np.uint8, copy=True),
                                "hit_cap": env.hit_line_cap[cands].astype(np.uint8, copy=True),
                                "seam_payout": seam_payout_buf[cands].astype(np.float32, copy=True),
                                "q2": q2_g,
                                "q1": q1_g,
                                "prev_piece": prev_p,
                                "disagreed": disagreed,
                                "chosen_imm_teq": float(env.reward[chosen_ci]) / L18_UNIT,
                                "chosen_seam_teq": ch_seam,
                                "next_piece_spawned": -1,
                            }
                            if vis_g is not None and np_pre_g is not None:
                                if int(np_pre_g.max(initial=0)) > 65535:
                                    raise ValueError(f"mcts_npiece_pre overflow (>65535): {int(np_pre_g.max())}")
                                st_dict["mcts_visits"] = vis_g.astype(np.int32, copy=True)
                                st_dict["mcts_npiece_pre"] = np_pre_g.astype(np.uint16, copy=True)
                            slot_steps[g].append(st_dict)
                            cur_game_lines[g] = int(env.lines[chosen_ci])
                            step_num[g] += 1

                        n_done = env.step(chosen, auto_reset=False)
                        for i in range(n_done):
                            cs = tp.EpisodeSummary()
                            ctypes.memmove(ctypes.byref(cs), ctypes.byref(env.summaries[i]), ctypes.sizeof(tp.EpisodeSummary))
                            g = int(cs.gameIdx)
                            slot_done[g] = True
                            slot_summaries[g] = cs
            finally:
                if mcts_ctx is not None:
                    mcts_ctx.close()

            if batch_aborted:
                interrupted_partial_batch = True
                # Drain any already-completed games from this single batch so zero finished games are lost.
                done_indices = [g for g in range(cur_n) if slot_done[g] and slot_summaries[g] is not None]
                if not done_indices:
                    break
            else:
                done_indices = list(range(cur_n))

            b_rows_l, b_lines_l, b_level_l, b_v7_l = [], [], [], []
            b_gid_l, b_clean_l, b_chosen_l, b_mcv_l, b_mcp_l, b_mct_l = [], [], [], [], [], []
            b_vis_l, b_npp_l = [], []
            d_imm_l, d_term_l, d_hit_l, d_seam_l, d_q2_l, d_q1_l = [], [], [], [], [], []
            d_cnt_l, d_gid_l, d_clean_l, d_prev_l, d_dis_l = [], [], [], [], []

            for g in done_indices:
                cs = slot_summaries[g]
                if cs is None:
                    raise RuntimeError(f"Missing summary for game slot {g}")
                (clean_summaries if is_clean else danger_summaries).append(cs)
                steps = slot_steps[g]
                slot_steps[g] = []
                if not steps:
                    (clean_seam_pts if is_clean else danger_seam_pts).append(0.0)
                    continue
                gid = batch_base_gid + g
                hit_line_cap = bool(cs.hitLineCap)
                topped_out = bool(cs.toppedOut)
                hit_piece_cap = (not hit_line_cap) and (not topped_out)
                final_seam_teq = (
                    float(steps[-1]["chosen_seam_teq"])
                    if (steps and hit_line_cap and seam_eval is not None)
                    else 0.0
                )
                (clean_seam_pts if is_clean else danger_seam_pts).append(final_seam_teq * L18_UNIT)
                if topped_out and 0 <= int(cs.nextPiece) < tp.NUM_PIECES:
                    steps[-1]["next_piece_spawned"] = int(cs.nextPiece)

                T = len(steps)
                rem_after = np.zeros(T, dtype=np.float32)
                running = final_seam_teq
                for t in range(T - 1, -1, -1):
                    rem_after[t] = np.float32(min(running, v_max_unified))
                    running += float(steps[t]["chosen_imm_teq"])

                if is_clean and (not hit_piece_cap):
                    expected_tot = float(cs.score) / L18_UNIT + final_seam_teq
                    if abs(running - expected_tot) > 1e-2:
                        raise RuntimeError(
                            f"Score conservation mismatch on game {gid}: sum(imm)+seam={running:.4f} vs expected={expected_tot:.4f}"
                        )

                for t, st_rec in enumerate(steps):
                    k_g = int(st_rec["rows"].shape[0])
                    b_rows_l.append(st_rec["rows"])
                    b_lines_l.append(st_rec["lines"])
                    b_level_l.append(st_rec["level"])
                    b_v7_l.append(st_rec["v7"])
                    b_gid_l.append(np.full(k_g, gid, dtype=np.int32))
                    b_clean_l.append(np.full(k_g, 1 if is_clean else 0, dtype=np.uint8))
                    b_chosen_l.append(st_rec["is_chosen"])
                    if is_mcts:
                        b_vis_l.append(st_rec["mcts_visits"])
                        b_npp_l.append(st_rec["mcts_npiece_pre"])

                    mcv = np.zeros(k_g, dtype=np.uint8)
                    mcp = np.zeros(k_g, dtype=np.uint8)
                    mct = np.zeros(k_g, dtype=np.float32)
                    if is_clean and (not hit_piece_cap):
                        ch_pos = np.flatnonzero(st_rec["is_chosen"] == 1)
                        if ch_pos.size == 1:
                            p_idx = int(ch_pos[0])
                            np_sp = int(st_rec["next_piece_spawned"])
                            if int(st_rec["hit_cap"][p_idx]) == 0 and 0 <= np_sp < tp.NUM_PIECES:
                                mcv[p_idx] = 1
                                mcp[p_idx] = np.uint8(np_sp)
                                mct[p_idx] = rem_after[t]
                    b_mcv_l.append(mcv)
                    b_mcp_l.append(mcp)
                    b_mct_l.append(mct)

                    d_imm_l.append(st_rec["imm_teq"])
                    d_term_l.append(st_rec["term"])
                    d_hit_l.append(st_rec["hit_cap"])
                    d_seam_l.append(st_rec["seam_payout"])
                    d_q2_l.append(st_rec["q2"])
                    d_q1_l.append(st_rec["q1"])
                    d_cnt_l.append(k_g)
                    d_gid_l.append(gid)
                    d_clean_l.append(1 if is_clean else 0)
                    d_prev_l.append(int(st_rec["prev_piece"]))
                    d_dis_l.append(int(st_rec["disagreed"]))

            if b_rows_l:
                bp_dict: dict[str, np.ndarray] = {
                    "b_rows": np.concatenate(b_rows_l, axis=0),
                    "b_lines": np.concatenate(b_lines_l, axis=0),
                    "b_level": np.concatenate(b_level_l, axis=0),
                    "b_v7": np.concatenate(b_v7_l, axis=0),
                    "b_game_id": np.concatenate(b_gid_l, axis=0),
                    "b_is_clean": np.concatenate(b_clean_l, axis=0),
                    "b_is_chosen": np.concatenate(b_chosen_l, axis=0),
                    "b_mc_valid": np.concatenate(b_mcv_l, axis=0),
                    "b_mc_piece": np.concatenate(b_mcp_l, axis=0),
                    "b_mc_target": np.concatenate(b_mct_l, axis=0),
                    "d_counts": np.asarray(d_cnt_l, dtype=np.int32),
                    "d_imm_teq": np.concatenate(d_imm_l, axis=0),
                    "d_term": np.concatenate(d_term_l, axis=0),
                    "d_hit_cap": np.concatenate(d_hit_l, axis=0),
                    "d_seam_payout": np.concatenate(d_seam_l, axis=0),
                    "d_q2": np.concatenate(d_q2_l, axis=0),
                    "d_q1": np.concatenate(d_q1_l, axis=0),
                    "d_game_id": np.asarray(d_gid_l, dtype=np.int32),
                    "d_is_clean": np.asarray(d_clean_l, dtype=np.uint8),
                    "d_prev_piece": np.asarray(d_prev_l, dtype=np.uint8),
                    "d_disagreed": np.asarray(d_dis_l, dtype=np.uint8),
                }
                if is_mcts:
                    bp_dict["b_mcts_visits"] = np.concatenate(b_vis_l, axis=0)
                    bp_dict["b_mcts_npiece_pre"] = np.concatenate(b_npp_l, axis=0)
                batch_payloads.append(bp_dict)

            elapsed = time.time() - t0
            ph_sums = clean_summaries if is_clean else danger_summaries
            done_g = len(ph_sums)
            mean_sc = float(np.mean([s.score for s in ph_sums])) if ph_sums else 0.0
            surv_230 = 100.0 * float(np.mean([1.0 if s.hitLineCap else 0.0 for s in ph_sums])) if ph_sums else 0.0
            surv_130 = 100.0 * float(np.mean([1.0 if s.lines >= 130 else 0.0 for s in ph_sums])) if ph_sums else 0.0
            tot_b = sum(int(p["b_rows"].shape[0]) for p in batch_payloads)
            tot_d = sum(int(p["d_counts"].shape[0]) for p in batch_payloads)
            print(
                f"{log_prefix} {'clean' if is_clean else 'danger'} {done_g}/{n_games}g | "
                f"mean={mean_sc:,.0f} surv130={surv_130:.1f}% surv230={surv_230:.1f}% | "
                f"boards={tot_b:,} dec={tot_d:,} | {elapsed / 60.0:.1f}m "
                f"({stats.uniq_boards_eval / max(elapsed, 1e-6):,.0f} uniq b/s, "
                f"dedup={stats.dedup_ratio:.2f}x)",
                flush=True,
            )
            if batch_aborted:
                break

    _run_phase(clean_games, True, seed)
    _run_phase(danger_games, False, seed + 500003)

    if not batch_payloads:
        raise RuntimeError("Unified harvest produced zero completed batches")

    out_keys = [
        "b_rows", "b_lines", "b_level", "b_v7", "b_game_id", "b_is_clean",
        "b_is_chosen", "b_mc_valid", "b_mc_piece", "b_mc_target",
        "d_imm_teq", "d_term", "d_hit_cap", "d_seam_payout",
        "d_q2", "d_q1", "d_game_id", "d_is_clean", "d_prev_piece", "d_disagreed",
    ]
    if is_mcts:
        out_keys.extend(["b_mcts_visits", "b_mcts_npiece_pre"])
    out: dict[str, np.ndarray] = {}
    if len(batch_payloads) == 1:
        bp0 = batch_payloads[0]
        for k in out_keys:
            out[k] = bp0[k]
        d_counts = bp0["d_counts"]
    else:
        for k in out_keys:
            out[k] = np.concatenate([p[k] for p in batch_payloads], axis=0)
        d_counts = np.concatenate([p["d_counts"] for p in batch_payloads], axis=0)
    d_offsets = np.empty(d_counts.size + 1, dtype=np.int64)
    d_offsets[0] = 0
    np.cumsum(d_counts, out=d_offsets[1:])
    out["d_offsets"] = d_offsets

    wall_sec = time.time() - t0
    rows_nz = out["b_rows"] != 0
    heights = np.where(rows_nz.any(axis=1), tp.BOARD_ROWS - np.argmax(rows_nz, axis=1), 0)
    v7_all = out["b_v7"]
    v7_zero_board = (out["d_hit_cap"] == 0) & (v7_all <= 1e-6).all(axis=1)
    b_ln = out["b_lines"].astype(np.int32)

    regime_stats = {}
    for tag, lo, hi in (("L0_64", 0, 64), ("L65_129", 65, 129), ("L130_179", 130, 179), ("L180_229", 180, 229)):
        tm = (b_ln >= lo) & (b_ln <= hi)
        tn = int(tm.sum())
        h14 = int((tm & (heights >= 14)).sum())
        vz = int((tm & v7_zero_board).sum())
        regime_stats[tag] = {
            "boards": tn,
            "h_ge_14_cnt": h14,
            "h_ge_14_pct": round(100.0 * h14 / max(1, tn), 2),
            "v7_all_zero_cnt": vz,
            "v7_all_zero_pct": round(100.0 * vz / max(1, tn), 2),
        }

    def _summarize_u230(sums: list[tp.EpisodeSummary], seam_pts: list[float]) -> dict[str, Any]:
        n_s = len(sums)
        if n_s == 0:
            return {"games": 0}
        sc = np.array([float(s.score) for s in sums], dtype=np.float64)
        s130 = float(np.mean([100.0 if s.lines >= 130 else 0.0 for s in sums]))
        s200 = float(np.mean([100.0 if s.lines >= 200 else 0.0 for s in sums]))
        s220 = float(np.mean([100.0 if s.lines >= 220 else 0.0 for s in sums]))
        s229 = float(np.mean([100.0 if s.lines >= 229 else 0.0 for s in sums]))
        s230 = float(np.mean([100.0 if s.hitLineCap else 0.0 for s in sums]))
        top = float(np.mean([100.0 if s.toppedOut else 0.0 for s in sums]))
        pcs = float(np.mean([float(s.pieces) for s in sums]))
        l_tot = sum(int(s.singles) + 2 * int(s.doubles) + 3 * int(s.triples) + 4 * int(s.tetrises) for s in sums)
        tet_l = sum(4 * int(s.tetrises) for s in sums)
        out_s: dict[str, Any] = {
            "games": n_s,
            "mean_score": round(float(sc.mean()), 1),
            "median_score": round(float(np.median(sc)), 1),
            "se_score": round(float(sc.std(ddof=1) / math.sqrt(n_s)) if n_s > 1 else 0.0, 1),
            "surv130_pct": round(s130, 2),
            "reach200_pct": round(s200, 2),
            "surv220_pct": round(s220, 2),
            "surv229_pct": round(s229, 2),
            "surv230_pct": round(s230, 2),
            "topped_out_pct": round(top, 2),
            "trt_pct": round(100.0 * tet_l / max(1, l_tot), 2),
            "mean_pieces": round(pcs, 1),
        }
        if seam_eval is not None and len(seam_pts) == n_s:
            sp = np.asarray(seam_pts, dtype=np.float64)
            surv_m = np.array([bool(s.hitLineCap) for s in sums], dtype=bool)
            out_s["mean_seam_pts_uncond"] = round(float(sp.mean()), 1)
            out_s["mean_seam_pts_cond"] = round(float(sp[surv_m].mean()), 1) if np.any(surv_m) else 0.0
        return out_s

    meta: dict[str, Any] = {
        "search_mode": search_mode,
        "fp16_trunk": bool(fp16_trunk),
        "mcts_sims": int(mcts_sims) if is_mcts else None,
        "mcts_k_root": int(mcts_k_root) if is_mcts else None,
        "mcts_c_puct": float(mcts_c_puct) if is_mcts else None,
        "mcts_prior_temp": float(mcts_prior_temp) if is_mcts else None,
        "mcts_backup": str(mcts_backup) if is_mcts else None,
        "danger_burst_styles": str(danger_burst_styles),
        "danger_clean_frac": float(danger_clean_frac) if danger_burst_styles == "3style" else None,
        "danger_height_frac": float(danger_height_frac) if danger_burst_styles == "3style" else None,
        "clean_games_requested": clean_games,
        "danger_games_requested": danger_games,
        "clean_games_completed": len(clean_summaries),
        "danger_games_completed": len(danger_summaries),
        "interrupted": interrupted,
        "interrupted_partial_batch": interrupted_partial_batch,
        "batch_games": batch_games,
        "k1": k1,
        "extra_rand_prob": float(extra_rand_prob),
        "include_burst_cand": bool(include_burst_cand),
        "l19_danger_frac": float(l19_danger_frac),
        "max_cands_per_decision": int(d_counts.max()) if d_counts.size > 0 else 0,
        "max_lines": UNIFIED_MAX_LINES,
        "rem_horizon": UNIFIED_MAX_LINES,
        "start_level": 18,
        "fixed_level": False,
        "base_lines": 0,
        "seam_ckpt": str(seam_eval.ckpt_path) if seam_eval is not None else "",
        "seam_max_teq": float(seam_eval.seam_max_teq_in_units(score_unit_u)) if seam_eval is not None else 0.0,
        "seam_dtype": "fp32" if seam_eval is not None else "",
        "start_pool_frac": pf,
        "start_pool_size": int(start_pool_data[0].shape[0]) if start_pool_data is not None else 0,
        "start_pool_npz": str(start_pool_npz) if pf > 0.0 else "",
        "value_mode": "next_piece",
        "seed": seed,
        "total_boards": int(out["b_rows"].shape[0]),
        "total_decisions": int(d_counts.size),
        "clean_boards": int((out["b_is_clean"] == 1).sum()),
        "danger_boards": int((out["b_is_clean"] == 0).sum()),
        "mc_valid_boards": int((out["b_mc_valid"] == 1).sum()),
        "disagree_pct": round(100.0 * float(out["d_disagreed"].mean()), 2),
        "h_ge_10_pct": round(100.0 * float((heights >= 10).mean()), 2),
        "h_ge_12_pct": round(100.0 * float((heights >= 12).mean()), 2),
        "h_ge_14_pct": round(100.0 * float((heights >= 14).mean()), 2),
        "v7_mean": round(float(v7_all[out["d_hit_cap"] == 0].mean()) if (seam_eval is not None and bool((out["d_hit_cap"] == 0).any())) else float(v7_all.mean()), 4),
        "regime_stats": regime_stats,
        "clean_stats": _summarize_u230(clean_summaries, clean_seam_pts),
        "danger_stats": _summarize_u230(danger_summaries, danger_seam_pts),
        "wall_sec": round(wall_sec, 2),
        "raw_boards_eval": stats.raw_boards_eval,
        "uniq_boards_eval": stats.uniq_boards_eval,
        "dedup_ratio": round(stats.dedup_ratio, 3),
        "uniq_boards_per_sec": round(stats.uniq_boards_eval / max(wall_sec, 1e-6), 1),
    }
    if is_mcts:
        meta["floor_leaves_total"] = int(floor_leaves_total)
        meta["floor_boards_total"] = int(floor_boards_total)
        meta["outside_extra_total"] = int(outside_extra_total)
        meta["floor_leaves_per_move"] = round(floor_leaves_total / max(1, mcts_moves_count), 3)
        meta["floor_boards_per_move"] = round(floor_boards_total / max(1, mcts_moves_count), 1)
        vis_all = out["b_mcts_visits"]
        meta["mcts_diag"] = {
            "visit_pct_0": round(100.0 * float((vis_all == 0).mean()), 2),
            "visit_pct_1_6": round(100.0 * float(((vis_all >= 1) & (vis_all <= 6)).mean()), 2),
            "visit_pct_7": round(100.0 * float((vis_all == 7).mean()), 2),
            "visit_pct_8_49": round(100.0 * float(((vis_all >= 8) & (vis_all <= 49)).mean()), 2),
            "visit_pct_50_199": round(100.0 * float(((vis_all >= 50) & (vis_all <= 199)).mean()), 2),
            "visit_pct_200p": round(100.0 * float((vis_all >= 200).mean()), 2),
            "mean_pre_floor_visits": round(float(vis_all.mean()), 2),
        }
    return out, meta


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Harvest unified 0->230 7-head dataset (2-ply or Chance MCTS) from a single unified teacher or stitched L18 + L19 teachers."
    )
    p.add_argument("--unified-ckpt", type=str, default="", help="Single unified 0->230 teacher checkpoint (mutually exclusive with --l18-ckpt/--l19-ckpt)")
    p.add_argument("--unified-weights-kind", choices=("ema", "online"), default="ema")
    p.add_argument("--l18-ckpt", type=str, default="")
    p.add_argument("--l19-ckpt", type=str, default="")
    p.add_argument("--l18-weights-kind", choices=("ema", "online"), default="ema")
    p.add_argument("--l19-weights-kind", choices=("ema", "online"), default="ema")
    p.add_argument("--out-path", type=str, required=True)
    p.add_argument("--clean-games", type=int, default=400)
    p.add_argument("--danger-games", type=int, default=150)
    p.add_argument("--batch-games", type=int, default=150)
    p.add_argument("--k1", type=int, default=5)
    p.add_argument("--max-pieces", type=int, default=2000)
    p.add_argument("--num-bins", type=int, default=256)
    p.add_argument("--max-infer-batch", type=int, default=6144)
    p.add_argument("--max-parents-chunk", type=int, default=1024)
    p.add_argument("--extra-rand-prob", type=float, default=0.0,
                   help="Prob per decision (cnt > k1) of adding 1 uniformly random remaining candidate in the (k1+1)-th slot; shares slot with --include-burst-cand")
    p.add_argument("--include-burst-cand", action="store_true",
                   help="Include the chosen danger-burst move in the (k1+1)-th supervised slot when outside top-k1")
    p.add_argument("--l19-danger-frac", type=float, default=0.40,
                   help="Share of danger games targeting L19->29 (line-triggered in [130, 215]); remainder target L18")
    p.add_argument("--search-mode", type=str, default="2ply", choices=("2ply", "mcts"))
    p.add_argument("--mcts-sims", type=int, default=500)
    p.add_argument("--mcts-k-root", type=int, default=12)
    p.add_argument("--mcts-c-puct", type=float, default=1.0)
    p.add_argument("--mcts-prior-temp", type=float, default=0.20)
    p.add_argument("--mcts-backup", type=str, default="max", choices=("max",))
    p.add_argument("--fp16-trunk", action="store_true", help="Fused Conv+BN fp16 trunk + fp32 head inference (MPS/CUDA only)")
    p.add_argument("--danger-burst-styles", type=str, default="2style", choices=("2style", "3style"))
    p.add_argument("--danger-clean-frac", type=float, default=0.45)
    p.add_argument("--danger-height-frac", type=float, default=0.35)
    p.add_argument("--seam-ckpt", type=str, default="",
                   help="Optional frozen continuation seam-payout checkpoint (unified MCTS mode)")
    p.add_argument("--start-pool-npz", type=str, default="",
                   help="Optional .npz start pool (rows, lines, prev_piece) for reachability shards (MCTS mode)")
    p.add_argument("--start-pool-frac", type=float, default=0.0,
                   help="Fraction of games started from --start-pool-npz")
    p.add_argument("--seed", type=int, default=420001)
    p.add_argument("--overwrite", action="store_true")
    return p


def validate_unified_args(args: argparse.Namespace) -> None:
    for attr in ("unified_ckpt", "l18_ckpt", "l19_ckpt", "out_path", "seam_ckpt", "start_pool_npz"):
        setattr(args, attr, str(getattr(args, attr, "") or "").strip())
    if not args.out_path:
        raise ValueError("--out-path must be non-empty")
    if Path(args.out_path).suffix != ".npz":
        raise ValueError(f"--out-path must end with '.npz', got {args.out_path!r}")
    has_uni = bool(args.unified_ckpt)
    has_stitched = bool(args.l18_ckpt) or bool(args.l19_ckpt)
    if has_uni and has_stitched:
        raise ValueError("--unified-ckpt cannot be combined with --l18-ckpt / --l19-ckpt")
    if not has_uni and not (args.l18_ckpt and args.l19_ckpt):
        raise ValueError("Provide either --unified-ckpt OR both --l18-ckpt and --l19-ckpt")
    if args.clean_games < 0 or args.danger_games < 0 or (args.clean_games + args.danger_games) <= 0:
        raise ValueError("Require clean_games >= 0, danger_games >= 0, total > 0")
    if args.batch_games <= 0 or args.k1 < 2 or args.max_pieces < 100 or args.num_bins < 16:
        raise ValueError("Invalid batch_games / k1 / max_pieces / num_bins")
    if args.max_infer_batch <= 0 or args.max_parents_chunk <= 0:
        raise ValueError("Invalid batch/chunk sizes")
    erp = float(getattr(args, "extra_rand_prob", 0.0))
    if not math.isfinite(erp) or not (0.0 <= erp <= 1.0):
        raise ValueError(f"--extra-rand-prob must be finite in [0, 1], got {erp}")
    l19f = float(getattr(args, "l19_danger_frac", 0.40))
    if not math.isfinite(l19f) or not (0.0 <= l19f <= 1.0):
        raise ValueError(f"--l19-danger-frac must be finite in [0, 1], got {l19f}")
    sm = str(getattr(args, "search_mode", "2ply"))
    m_sims = int(getattr(args, "mcts_sims", 500))
    m_kroot = int(getattr(args, "mcts_k_root", 12))
    m_cp = float(getattr(args, "mcts_c_puct", 1.0))
    m_tp = float(getattr(args, "mcts_prior_temp", 0.20))
    m_bm = str(getattr(args, "mcts_backup", "max"))
    cmcts.ChanceMctsConfig(
        num_sims=m_sims, k_root=m_kroot, c_puct=m_cp, prior_temp=m_tp, backup_mode=m_bm
    ).validate()
    if m_kroot > 0 and m_kroot < args.k1:
        raise ValueError(f"--mcts-k-root ({m_kroot}) must be 0 or >= --k1 ({args.k1})")
    if sm == "mcts" and not has_uni:
        raise ValueError("--search-mode mcts requires --unified-ckpt (single unified network)")
    if not math.isfinite(args.start_pool_frac) or not (0.0 <= args.start_pool_frac <= 1.0):
        raise ValueError(f"--start-pool-frac must be finite in [0, 1], got {args.start_pool_frac}")
    if args.start_pool_frac > 0.0:
        if not args.start_pool_npz:
            raise ValueError("--start-pool-npz is required when --start-pool-frac > 0")
        if not Path(args.start_pool_npz).expanduser().resolve().is_file():
            raise FileNotFoundError(f"Start pool not found: {args.start_pool_npz}")
    elif args.start_pool_npz:
        raise ValueError("--start-pool-npz requires --start-pool-frac > 0")
    if args.seam_ckpt:
        if not has_uni:
            raise ValueError("--seam-ckpt requires --unified-ckpt (mutually exclusive with --l18-ckpt/--l19-ckpt)")
        if not Path(args.seam_ckpt).expanduser().resolve().is_file():
            raise FileNotFoundError(f"Seam checkpoint not found: {args.seam_ckpt}")
    if sm == "2ply" and (args.seam_ckpt or args.start_pool_frac > 0.0):
        raise ValueError(
            "--seam-ckpt and --start-pool-frac > 0 are only supported with --search-mode mcts in harvest_unified_230l.py; "
            "use harvest_2ply_7head.py for unified 2-ply harvests"
        )
    dbs = str(getattr(args, "danger_burst_styles", "2style"))
    dcf = float(getattr(args, "danger_clean_frac", 0.45))
    dhf = float(getattr(args, "danger_height_frac", 0.35))
    if not (math.isfinite(dcf) and math.isfinite(dhf) and 0.0 <= dcf <= 1.0 and 0.0 <= dhf <= 1.0 and dcf + dhf <= 1.0 + 1e-9):
        raise ValueError(f"Invalid 3-style fractions clean={dcf}, height={dhf}")
    if sm == "2ply" and dbs == "3style":
        raise ValueError("--danger-burst-styles 3style is only supported with --search-mode mcts")
    if sm == "mcts" and dbs == "2style" and bool(getattr(args, "include_burst_cand", False)):
        raise ValueError("--search-mode mcts with --include-burst-cand requires --danger-burst-styles 3style")
    if not (0 <= args.seed < (1 << 63)):
        raise ValueError(f"--seed must be in [0, 2^63), got {args.seed}")
    out_p = Path(args.out_path).expanduser().resolve()
    meta_p = out_p.with_suffix(".meta.json")
    if out_p.is_dir() or meta_p.is_dir():
        raise IsADirectoryError(f"--out-path or meta path is a directory: {out_p}")
    if (out_p.exists() or meta_p.exists()) and not bool(args.overwrite):
        raise FileExistsError(f"Output or meta already exists (pass --overwrite to replace): {out_p}")
    in_ckpts = [args.unified_ckpt] if has_uni else [args.l18_ckpt, args.l19_ckpt]
    if args.seam_ckpt:
        in_ckpts.append(args.seam_ckpt)
    if args.start_pool_npz:
        in_ckpts.append(args.start_pool_npz)
    for ck_s in in_ckpts:
        ck_p = Path(ck_s).expanduser().resolve()
        if not ck_p.is_file():
            raise FileNotFoundError(f"Input file not found: {ck_p}")
        if ck_p in (out_p, meta_p):
            raise ValueError(f"Refusing to overwrite input file {ck_p} with --out-path")


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    validate_unified_args(args)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if bool(getattr(args, "fp16_trunk", False)) and device.type not in ("mps", "cuda"):
        raise ValueError(f"--fp16-trunk requires mps/cuda device, got {device}")
    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)
    fe = tp.BoardFeatureExtractor().to(device)

    seam_eval: tp.SeamPayoutEvaluator | None = None
    seam_max_teq_u = 0.0
    start_pool_data: tuple[Any, ...] | None = None
    start_pool_npz_str = ""
    if args.seam_ckpt:
        seam_p = Path(args.seam_ckpt).expanduser().resolve()
        seam_eval = tp.SeamPayoutEvaluator(seam_p, fe, device=device, max_batch=args.max_infer_batch, use_bf16=False)
        seam_eval.validate_caller_regime(
            18, False, 0, UNIFIED_MAX_LINES,
            caller_input_speed="10hz", caller_use_das=False, caller_name="harvest_unified_230l",
        )
        seam_max_teq_u = seam_eval.seam_max_teq_in_units(L18_UNIT)
    if args.start_pool_frac > 0.0:
        pool_p = Path(args.start_pool_npz).expanduser().resolve()
        start_pool_data = tp.load_and_validate_start_pool(pool_p, max_lines=UNIFIED_MAX_LINES)
        start_pool_npz_str = str(pool_p)

    out_p = Path(args.out_path).expanduser().resolve()
    if args.unified_ckpt:
        uni_p = Path(args.unified_ckpt).expanduser().resolve()
        m18, ck_u, sk_u = _load_validated_teacher(
            uni_p, expected_start_level=18, expected_max_lines=230, expected_base_lines=0,
            expected_rem_horizon=230,
            expected_seam_ckpt=(seam_eval.ckpt_path if seam_eval is not None else None),
            seam_max_teq=seam_max_teq_u,
            expected_fixed_level=False, weights_kind=args.unified_weights_kind, device=device,
        )
        m19: tp.ConvRowTransformer | None = None
        teacher_desc = f"unified={uni_p.parent.name}/{uni_p.name}({sk_u})"
        teacher_meta = {
            "unified_ckpt": str(uni_p),
            "unified_weights_kind": sk_u,
            "teacher_target_well": ck_u.get("target_well"),
        }
    else:
        l18_p = Path(args.l18_ckpt).expanduser().resolve()
        l19_p = Path(args.l19_ckpt).expanduser().resolve()
        m19, ck19, sk19 = _load_validated_teacher(
            l19_p, expected_start_level=19, expected_max_lines=100, expected_base_lines=130,
            expected_rem_horizon=100, expected_seam_ckpt=None, seam_max_teq=0.0,
            expected_fixed_level=False, weights_kind=args.l19_weights_kind, device=device,
        )
        seam_max_teq = float(m19.head.v_max) * (L19_UNIT / L18_UNIT)
        m18, ck18, sk18 = _load_validated_teacher(
            l18_p, expected_start_level=18, expected_max_lines=130, expected_base_lines=0,
            expected_rem_horizon=230, expected_seam_ckpt=l19_p, seam_max_teq=seam_max_teq,
            expected_fixed_level=False, weights_kind=args.l18_weights_kind, device=device,
        )
        tw18, tw19 = ck18.get("target_well"), ck19.get("target_well")
        if tw18 is not None and tw19 is not None and int(tw18) >= 0 and int(tw19) >= 0 and int(tw18) != int(tw19):
            raise ValueError(f"Teacher target_well mismatch: L18={tw18} vs L19={tw19}")
        teacher_desc = (
            f"l18={l18_p.parent.name}/{l18_p.name}({sk18}) + "
            f"l19={l19_p.parent.name}/{l19_p.name}({sk19})"
        )
        teacher_meta = {
            "l18_ckpt": str(l18_p),
            "l19_ckpt": str(l19_p),
            "l18_weights_kind": sk18,
            "l19_weights_kind": sk19,
            "teacher_target_well": ck18.get("target_well"),
        }

    if bool(getattr(args, "fp16_trunk", False)):
        if device.type not in ("mps", "cuda"):
            raise ValueError(f"--fp16-trunk requires mps/cuda device, got {device}")
        m18.enable_fp16_trunk_inference()
        if m19 is not None:
            m19.enable_fp16_trunk_inference()

    stop_signum = 0

    def _on_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_signum
        stop_signum = signum
        signal.signal(signum, signal.SIG_DFL)

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    print(
        f"[harvest_u230] {teacher_desc} | mode={args.search_mode} fp16={int(bool(args.fp16_trunk))} "
        + (
            f"mcts(s={args.mcts_sims},kr={args.mcts_k_root},c={args.mcts_c_puct},t={args.mcts_prior_temp},{args.mcts_backup}) "
            if args.search_mode == "mcts"
            else ""
        )
        + f"clean={args.clean_games} danger={args.danger_games} batch={args.batch_games} "
        f"k1={args.k1} extra_rand={args.extra_rand_prob:.2f} burst_cand={int(bool(args.include_burst_cand))} "
        f"styles={args.danger_burst_styles} l19_dgr={args.l19_danger_frac:.2f} seed={args.seed} -> {out_p}",
        flush=True,
    )
    try:
        data, meta = harvest_unified_230l(
            lib, m18, m19, fe,
            clean_games=args.clean_games,
            danger_games=args.danger_games,
            batch_games=args.batch_games,
            k1=args.k1,
            max_pieces=args.max_pieces,
            num_bins=args.num_bins,
            seed=args.seed,
            device=device,
            max_batch=args.max_infer_batch,
            use_bf16=False,
            max_parents_chunk=args.max_parents_chunk,
            extra_rand_prob=float(args.extra_rand_prob),
            include_burst_cand=bool(args.include_burst_cand),
            l19_danger_frac=float(args.l19_danger_frac),
            search_mode=str(args.search_mode),
            mcts_sims=int(args.mcts_sims),
            mcts_k_root=int(args.mcts_k_root),
            mcts_c_puct=float(args.mcts_c_puct),
            mcts_prior_temp=float(args.mcts_prior_temp),
            mcts_backup=str(args.mcts_backup),
            fp16_trunk=bool(args.fp16_trunk),
            danger_burst_styles=str(args.danger_burst_styles),
            danger_clean_frac=float(args.danger_clean_frac),
            danger_height_frac=float(args.danger_height_frac),
            seam_eval=seam_eval,
            start_pool_data=start_pool_data,
            start_pool_frac=float(args.start_pool_frac),
            start_pool_npz=start_pool_npz_str,
            stop_check=lambda: stop_signum != 0,
        )
    except RuntimeError as exc:
        if stop_signum != 0 and "zero completed batches" in str(exc):
            print(f"[harvest_u230] Interrupted (signal {stop_signum}) before any game completed; nothing saved.", flush=True)
            raise SystemExit(128 + stop_signum)
        raise
    meta.update(teacher_meta)
    h2.save_harvest_atomic(out_p, data, meta)
    mb = out_p.stat().st_size / (1024 * 1024)
    print(f"[harvest_u230] Saved {out_p} ({mb:.1f} MB)", flush=True)
    print(json.dumps(meta, indent=2), flush=True)
    if stop_signum != 0:
        print(f"[harvest_u230] Exited early after signal {stop_signum} (completed batches saved).", flush=True)
        raise SystemExit(128 + stop_signum)


if __name__ == "__main__":
    main()
