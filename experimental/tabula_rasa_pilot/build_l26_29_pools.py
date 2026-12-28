#!/usr/bin/env python3
"""Builds deterministic, mirror-disjoint start/eval pools for the Level 26-29 DAS+QT Seam prototype.

Outputs four validated .npz pools (plus a JSON summary manifest):
  1. l29_handoff_train_pool.npz (~5,000 boards, lines=0):
       - slice 0: ~3,000 authentic line-230 handoff boards (c0/c9 mirrored balance, varied das)
       - slice 1: ~1,000 synthetic clean c0/c9/c1/c8 wells (H=2..8, 0 holes, das in {0,10,16})
       - slice 2: ~1,000 harvested/synthetic messy danger boards (H=6..12, 1..4 holes, das in {0,10,16})
  2. l29_handoff_eval_300.npz (300 boards, lines=0, exact & mirror-disjoint from train pool):
       - stratum 0 (75): c0-well handoffs (H=2..8)
       - stratum 1 (75): c9-well handoffs (H=2..8)
       - stratum 2 (75): clean c2/c3 wells (H=2..6)
       - stratum 3 (75): messy recovery boards (H=6..10, 1..3 holes)
  3. l26_train_start_pool.npz (~6,000 boards, lines in 0..24):
       - slice 0 (50%, 3,000): realistic local_lines=0 (L=200) boards (50% c0, 25% c9, 15% messy, 10% empty)
       - slice 1 (25%, 1,500): on-policy mid-window (local_lines=8..22) c0/c9 boards, authentic das
       - slice 2 (25%, 1,500): clean low (H=0..5) random-well c0..c9 exploring starts (local_lines=6..24, das in {0,10,16})
  4. l26_eval_pool_500.npz (500 boards, local_lines=0, exact & mirror-disjoint from l26_train_start_pool):
       - stratum 0 (250): real midgame c0-well clean/mild-burn (H=1..7, authentic das)
       - stratum 1 (125): horizontal mirrors (c9-well equivalents, authentic das)
       - stratum 2 (75):  messy 1..2 hole recovery states (H=6..10, authentic das)
       - stratum 3 (50):  empty boards (das=16, prev_piece=255)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_pilot as tp  # noqa: E402

# Bit-exact 10-bit horizontal mirror lookup table: col c (bit 9-c) <-> col 9-c (bit c).
_MIRROR_10BIT_LUT = np.array(
    [
        sum(((v >> c) & 1) << (9 - c) for c in range(tp.BOARD_WIDTH))
        for v in range(1 << tp.BOARD_WIDTH)
    ],
    dtype=np.uint16,
)
_POPCOUNT_10BIT_LUT = np.array([bin(v).count("1") for v in range(1 << tp.BOARD_WIDTH)], dtype=np.int32)
_COL_SHIFTS = np.arange(tp.BOARD_WIDTH - 1, -1, -1, dtype=np.uint16)
_ALL_SPAWN_MASK_R0 = np.uint16(0x078)


def mirror_rows(rows: np.ndarray) -> np.ndarray:
    """Horizontally mirrors a (20,) or (N, 20) uint16 NES board."""
    r_u16 = np.asarray(rows, dtype=np.uint16)
    return _MIRROR_10BIT_LUT[r_u16]


def board_cell_count(rows: np.ndarray) -> int:
    return int(_POPCOUNT_10BIT_LUT[np.asarray(rows, dtype=np.uint16)].sum())


def build_canonical_probe_forbidden() -> set[bytes]:
    """Mirror-closed set of non-empty canonical Gate 2B probe boards excluded from training pools."""
    forbidden: set[bytes] = set()

    def _flat_well(well_col: int, height: int) -> np.ndarray:
        b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        if height > 0:
            b[tp.BOARD_ROWS - height :] = np.uint16(0x3FF ^ (1 << (9 - well_col)))
        return b

    # Exclude exact canonical Gate 2B flat shelves (and their horizontal mirrors)
    for w, h in (
        (2, 4), (3, 4), (0, 4), (0, 6), (9, 4), (9, 6), (0, 10), (9, 10), (3, 14),
    ):
        b = _flat_well(w, h)
        forbidden.add(b.tobytes())
        forbidden.add(mirror_rows(b).tobytes())

    # Exclude canonical spire_H18 and its mirror
    spire18 = _flat_well(0, 6)
    spire18[2:14] = np.uint16((1 << (9 - 4)) | (1 << (9 - 5)))
    forbidden.add(spire18.tobytes())
    forbidden.add(mirror_rows(spire18).tobytes())
    return forbidden


def board_stats_batch(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (max_h, num_holes, col_heights, well_col) for (N, 20) uint16 boards."""
    n = int(rows.shape[0])
    if n == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty((0, tp.BOARD_WIDTH), dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    bits = ((rows[:, :, None] >> _COL_SHIFTS[None, None, :]) & np.uint16(1)) != 0
    any_f = bits.any(axis=1)
    first = np.argmax(bits, axis=1)
    col_h = np.where(any_f, tp.BOARD_ROWS - first, 0).astype(np.int32)
    max_h = col_h.max(axis=1)
    cum_filled = np.maximum.accumulate(bits, axis=1)
    holes = (cum_filled & (~bits)).sum(axis=(1, 2)).astype(np.int32)
    order = np.argsort(col_h, axis=1)
    c0 = order[:, 0]
    c1 = order[:, 1]
    idx = np.arange(n)
    well_col = np.where((col_h[idx, c1] - col_h[idx, c0]) >= 2, c0, -1).astype(np.int32)
    return max_h, holes, col_h, well_col


def is_spawn_safe_board(row: np.ndarray) -> bool:
    """Checks valid 10-bit non-full rows and unobstructed I-piece spawn (row 0 cols 3..6)."""
    if int(row.max()) >= 0x3FF:
        return False
    return (int(row[0]) & int(_ALL_SPAWN_MASK_R0)) == 0


def build_board_from_heights(col_h: np.ndarray) -> np.ndarray:
    rows = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
    for c in range(tp.BOARD_WIDTH):
        hc = int(col_h[c])
        if hc > 0:
            rows[tp.BOARD_ROWS - hc :] |= np.uint16(1 << (9 - c))
    return rows


def _make_clean_well_board(
    rng: np.random.Generator, well_col: int, min_h: int, max_h: int
) -> np.ndarray:
    """Generates a parity-valid (even popcount), 0-hole board with an open well at `well_col`."""
    if min_h < 1 or max_h < min_h or max_h > 18:
        raise ValueError(f"Invalid clean-well height bounds [{min_h}, {max_h}]")
    h = np.zeros(tp.BOARD_WIDTH, dtype=np.int32)
    target_h = int(rng.integers(min_h, max_h + 1))
    mode = int(rng.integers(0, 3))
    non_well = np.zeros(tp.BOARD_WIDTH - 1, dtype=np.int32)
    lo_col = min_h
    if mode == 0:
        cur = target_h
        for i in range(tp.BOARD_WIDTH - 1):
            cur = int(np.clip(cur + int(rng.integers(-1, 2)), lo_col, max_h))
            non_well[i] = cur
        if int(rng.integers(0, 2)) == 1:
            non_well = non_well[::-1]
    elif mode == 1:
        for i in range(tp.BOARD_WIDTH - 1):
            dip = int(rng.choice([0, 1, 2], p=[0.45, 0.35, 0.20]))
            non_well[i] = max(lo_col, target_h - dip)
    else:
        for i in range(tp.BOARD_WIDTH - 1):
            delta = int(rng.integers(-1, 2))
            non_well[i] = int(np.clip(target_h + delta, lo_col, max_h))

    idx = 0
    for c in range(tp.BOARD_WIDTH):
        if c == well_col:
            h[c] = 0
        else:
            h[c] = non_well[idx]
            idx += 1

    # Enforce even parity (every NES tetromino adds 4 cells; every line clear removes 10).
    if int(h.sum()) % 2 != 0:
        cands_dec = [c for c in range(tp.BOARD_WIDTH) if c != well_col and h[c] > lo_col]
        cands_inc = [c for c in range(tp.BOARD_WIDTH) if c != well_col and h[c] < max_h]
        if cands_dec:
            h[int(rng.choice(cands_dec))] -= 1
        elif cands_inc:
            h[int(rng.choice(cands_inc))] += 1
        else:
            # Occurs only when min_h == max_h (all 9 non-well columns pinned equal -> odd sum):
            # drop one non-well column by 1 while keeping the well at 0 and parity strictly even.
            cands_any = [c for c in range(tp.BOARD_WIDTH) if c != well_col and h[c] > 0]
            h[int(rng.choice(cands_any))] -= 1
    if int(h.sum()) % 2 != 0:
        raise RuntimeError(f"Failed to preserve even parity in _make_clean_well_board({well_col}, {min_h}, {max_h})")
    return build_board_from_heights(h)


def _make_messy_board(
    rng: np.random.Generator, min_h: int, max_h: int, min_holes: int, max_holes: int
) -> np.ndarray:
    """Generates a parity-valid messy board (H in [min_h, max_h], holes in [min_holes, max_holes])."""
    for _ in range(64):
        well = int(rng.choice([0, 0, 9, 9, 1, 2, 3, 8]))
        rows = _make_clean_well_board(rng, well, min_h, max_h).copy()
        n_holes = int(rng.integers(min_holes, max_holes + 1))
        bits = ((rows[:, None] >> _COL_SHIFTS[None, :]) & np.uint16(1)) != 0
        any_f = bits.any(axis=0)
        top_r = np.where(any_f, np.argmax(bits, axis=0), tp.BOARD_ROWS)
        eligible: list[tuple[int, int]] = []
        for c in range(tp.BOARD_WIDTH):
            if top_r[c] < tp.BOARD_ROWS - 1:
                for r in range(int(top_r[c]) + 1, tp.BOARD_ROWS):
                    eligible.append((r, c))
        if len(eligible) < n_holes:
            continue
        picks = rng.choice(len(eligible), size=n_holes, replace=False)
        for p_i in picks:
            r, c = eligible[int(p_i)]
            rows[r] &= np.uint16(0x3FF ^ (1 << (9 - c)))

        # Repair odd cell count (e.g. after carving 1 or 3 holes) by toggling one surface cell
        # without exposing any hole, exceeding max_h, or creating a full row (0x3FF).
        if board_cell_count(rows) % 2 != 0:
            repaired = False
            cols_ord = rng.permutation(tp.BOARD_WIDTH)
            for c_i in cols_ord:
                c = int(c_i)
                if c == well:
                    continue
                tr = int(top_r[c])
                bit = np.uint16(1 << (9 - c))
                # Try adding one cell above current top if within max_h and row stays non-full
                if tr > (tp.BOARD_ROWS - max_h) and (int(rows[tr - 1] | bit) < 0x3FF):
                    rows[tr - 1] |= bit
                    repaired = True
                    break
                # Or remove top cell if row immediately below is filled (never uncovers a hole)
                if tr < tp.BOARD_ROWS - 1 and (int(rows[tr + 1]) & int(bit)) != 0:
                    rows[tr] &= np.uint16(0x3FF ^ int(bit))
                    repaired = True
                    break
            if not repaired:
                continue

        if int(rows.max()) >= 0x3FF or (board_cell_count(rows) % 2 != 0):
            continue
        mh, hol, _, _ = board_stats_batch(rows[None, :])
        if min_h <= int(mh[0]) <= max_h and min_holes <= int(hol[0]) <= max_holes and is_spawn_safe_board(rows):
            return rows
    raise RuntimeError(
        f"Failed to synthesize valid even-parity messy board (H=[{min_h},{max_h}], holes=[{min_holes},{max_holes}])"
    )


def load_bootstrap_model(
    ckpt_path: Path, device: torch.device
) -> tuple[tp.ConvRowTransformer, dict[str, Any]]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Bootstrap checkpoint not found: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k, exp in (
        ("input_speed", "das_qt"),
        ("start_level", 26),
        ("fixed_level", False),
        ("base_lines", 200),
        ("max_lines", 30),
        ("value_mode", "next_piece"),
    ):
        if ck.get(k) != exp:
            raise ValueError(f"Bootstrap ckpt {ckpt_path} mismatch on {k}: got {ck.get(k)!r}, expected {exp!r}")
    model = tp.build_tabula_rasa_model(
        str(ck["model_size"]),
        int(ck["max_lines"]),
        int(ck["num_bins"]),
        start_level=26,
        fixed_level=False,
        base_lines=200,
        value_mode="next_piece",
        use_das_globals=True,
    ).to(device)
    skey = "ema_state_dict" if "ema_state_dict" in ck else "state_dict"
    tp.validate_hlgauss_edges_match(ck[skey], float(model.head.v_min), float(model.head.v_max), str(ckpt_path))
    model.load_state_dict(ck[skey], strict=True)
    model.eval()
    return model, ck


def harvest_bootstrap_rollouts(
    lib: ctypes.CDLL,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    device: torch.device,
    *,
    num_games: int,
    batch_games: int,
    seed: int,
    max_batch: int = 6144,
) -> dict[str, list[tuple[np.ndarray, int, int, int]]]:
    """Plays persistent auto-reset mixed greedy + mild-tau + c0/c9-seeded L26-28 games.

    Each stored tuple is `(rows_u16, local_lines, prev_piece, das)`.
    Using `auto_reset=True` keeps all batch slots saturated with zero tail-drain overhead.
    """
    if num_games <= 0:
        raise ValueError(f"rollout_games must be > 0, got {num_games}")
    if batch_games <= 0:
        raise ValueError(f"batch_games must be > 0, got {batch_games}")
    score_unit = tp.score_unit_for_level(26)
    out: dict[str, list[tuple[np.ndarray, int, int, int]]] = {
        "handoffs": [],
        "mid_clean_c0": [],
        "mid_window_outer": [],
        "mid_messy": [],
    }
    seen_ho: set[bytes] = set()
    seen_clean: set[bytes] = set()
    seen_midw: set[tuple[bytes, int]] = set()
    seen_messy: set[bytes] = set()

    n_van = max(1, int(round(num_games * 0.40)))
    n_c0 = max(0, int(round(num_games * 0.35)))
    n_c9 = max(0, num_games - n_van - n_c0)
    recipes = [
        ("vanilla_greedy", n_van, 0.0, -1, 0.0, seed),
        ("c0_explore", n_c0, 0.04, 0, 0.30, seed + 100003),
        ("c9_explore", n_c9, 0.05, 9, 0.40, seed + 200009),
    ]
    t0 = time.time()
    for r_name, r_games, tau_mult, t_well, s_frac, r_seed in recipes:
        if r_games <= 0:
            continue
        ng = min(batch_games, r_games)
        temps = np.full(ng, tau_mult, dtype=np.float32)
        with tp.CppBatchEnv(
            lib,
            ng,
            30,
            400,
            seed_frac=s_frac,
            seed=r_seed,
            start_level=26,
            fixed_level=False,
            base_lines=200,
            seed_max_h=5,
            target_well=t_well,
            off_target_tet_mult=1.0,
            input_speed="das_qt",
            stationary=False,
        ) as env:
            done = 0
            step = 0
            while done < r_games:
                total = env.expand()
                if total == 0:
                    break
                q_vals, _ = tp.compute_candidate_q_values(
                    env,
                    total,
                    model,
                    fe,
                    30,
                    device,
                    max_batch,
                    False,
                    score_unit=score_unit,
                    value_mode="next_piece",
                    stationary=False,
                )
                chosen, _ = env.select_boltzmann(q_vals, temps, min_tau=0.01, max_tau=0.06, top_k=5)
                act = np.flatnonzero(env.offsets[1:] > env.offsets[:-1])
                if act.size > 0:
                    gidx = env.offsets[act] + chosen[act]
                    ch_rows = env.rows[gidx]
                    ch_piece = env.piece[gidx]
                    ch_lines = env.lines[gidx]
                    ch_das = env.das[gidx]
                    ch_hit = env.hit_line_cap[gidx]
                    ch_term = env.terminal[gidx]

                    # 1) Authentic line-230 handoffs
                    cap_pos = np.flatnonzero(ch_hit == 1)
                    for k in cap_pos:
                        r_b = ch_rows[k].copy()
                        if not is_spawn_safe_board(r_b):
                            continue
                        kb = r_b.tobytes()
                        if kb not in seen_ho:
                            seen_ho.add(kb)
                            out["handoffs"].append((r_b, 0, int(ch_piece[k]), int(ch_das[k])))

                    # 2) Sample midgame non-terminal states every 3rd step to reduce temporal clones
                    if step % 3 == 0:
                        nt_pos = np.flatnonzero(ch_term == 0)
                        if nt_pos.size > 0:
                            nt_rows = ch_rows[nt_pos]
                            mh, hol, _, wcol = board_stats_batch(nt_rows)
                            for idx_i, k in enumerate(nt_pos):
                                r_b = ch_rows[k]
                                if not is_spawn_safe_board(r_b):
                                    continue
                                h_i = int(mh[idx_i])
                                hol_i = int(hol[idx_i])
                                w_i = int(wcol[idx_i])
                                ln_i = int(ch_lines[k])
                                pp_i = int(ch_piece[k])
                                d_i = int(ch_das[k])
                                if 1 <= h_i <= 7 and hol_i <= 1 and w_i in (0, 9):
                                    r_c0 = r_b.copy() if w_i == 0 else mirror_rows(r_b)
                                    kb = r_c0.tobytes()
                                    if kb not in seen_clean:
                                        seen_clean.add(kb)
                                        out["mid_clean_c0"].append((r_c0, ln_i, pp_i, d_i))
                                    if 8 <= ln_i <= 22:
                                        r_orig = r_b.copy()
                                        k_mw = (r_orig.tobytes(), ln_i)
                                        if k_mw not in seen_midw:
                                            seen_midw.add(k_mw)
                                            out["mid_window_outer"].append((r_orig, ln_i, pp_i, d_i))
                                elif 6 <= h_i <= 10 and 1 <= hol_i <= 2:
                                    r_m = r_b.copy()
                                    kb = r_m.tobytes()
                                    if kb not in seen_messy:
                                        seen_messy.add(kb)
                                        out["mid_messy"].append((r_m, ln_i, pp_i, d_i))
                done += env.step(chosen, auto_reset=True)
                step += 1
        print(
            f"[harvest {r_name}] games={done}/{r_games} handoffs={len(out['handoffs']):,} "
            f"clean_c0={len(out['mid_clean_c0']):,} midw={len(out['mid_window_outer']):,} "
            f"messy={len(out['mid_messy']):,} ({time.time() - t0:.1f}s)",
            file=sys.stderr,
            flush=True,
        )
    return out


def _atomic_savez_compressed(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _save_pool_npz(
    path: Path,
    rows: list[np.ndarray],
    lines: list[int],
    prev_piece: list[int],
    das: list[int],
    tag_name: str,
    tags: list[int],
    *,
    max_lines: int,
    stationary: bool,
) -> dict[str, Any]:
    r_arr = np.stack(rows, axis=0).astype(np.uint16)
    l_arr = np.asarray(lines, dtype=np.int32)
    p_arr = np.asarray(prev_piece, dtype=np.uint8)
    d_arr = np.asarray(das, dtype=np.uint8)
    t_arr = np.asarray(tags, dtype=np.uint8)
    # Verify even NES parity across every board before saving
    popcounts = _POPCOUNT_10BIT_LUT[r_arr].sum(axis=1)
    if bool(np.any((popcounts & 1) != 0)):
        odd_n = int(np.count_nonzero((popcounts & 1) != 0))
        raise RuntimeError(f"Pool {path.name} contains {odd_n} unreachable odd-parity boards!")
    _atomic_savez_compressed(path, rows=r_arr, lines=l_arr, prev_piece=p_arr, das=d_arr, **{tag_name: t_arr})
    vr, vl, vp, vd = tp.load_and_validate_start_pool_das(path, max_lines, stationary=stationary)
    if vr.shape != r_arr.shape or vd is None:
        raise RuntimeError(f"Round-trip validation failed for {path}")
    mh, hol, _, wcol = board_stats_batch(vr)
    tag_counts = {int(k): int((t_arr == k).sum()) for k in sorted(set(int(x) for x in t_arr))}
    return {
        "path": str(path),
        "count": int(vr.shape[0]),
        "lines_min": int(vl.min()),
        "lines_max": int(vl.max()),
        "mean_max_h": round(float(mh.mean()), 2),
        "mean_holes": round(float(hol.mean()), 2),
        "holes_ge1_pct": round(float(100.0 * (hol >= 1).mean()), 1),
        "das_mean": round(float(vd.mean()), 2),
        "das_zero_pct": round(float(100.0 * (vd == 0).mean()), 1),
        "das_ge15_pct": round(float(100.0 * (vd >= 15).mean()), 1),
        "well_hist": [int((wcol == c).sum()) for c in range(tp.BOARD_WIDTH)],
        f"{tag_name}_counts": tag_counts,
    }


def _fill_with_cap(label: str, target: int, step_fn: Any) -> int:
    """Calls `step_fn()` up to `max(2000, target * 60)` times until `target` items are added."""
    added = 0
    max_attempts = max(2000, int(target) * 60)
    attempts = 0
    while added < target:
        if attempts >= max_attempts:
            raise RuntimeError(f"Pool fill '{label}' exhausted {max_attempts} attempts ({added}/{target} added)")
        attempts += 1
        if step_fn(added):
            added += 1
    return added


def _check_out_dir_overwrite(out_dir: Path, overwrite: bool) -> None:
    if overwrite:
        return
    out_files = [
        out_dir / "l29_handoff_train_pool.npz",
        out_dir / "l29_handoff_eval_300.npz",
        out_dir / "l26_train_start_pool.npz",
        out_dir / "l26_eval_pool_500.npz",
        out_dir / "l26_29_pools_manifest.json",
    ]
    existing = [p for p in out_files if p.exists()]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite existing pool artifacts in {out_dir} "
            f"(e.g. {existing[0].name}); pass --overwrite or choose a new --out-dir"
        )


def assemble_pools_from_harvest(
    harvested: dict[str, list[tuple[np.ndarray, int, int, int]]],
    out_dir: Path,
    *,
    seed: int = 262900,
    meta: dict[str, Any] | None = None,
    n_l29_train_ho: int = 3000,
    n_l29_train_synth_outer: int = 1000,
    n_l29_train_messy: int = 1000,
    n_l29_eval_per_stratum: int = 75,
    n_l26_train_total: int = 6000,
    n_l26_eval_c0: int = 250,
    n_l26_eval_c9: int = 125,
    n_l26_eval_messy: int = 75,
    n_l26_eval_empty: int = 50,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Builds and validates all 4 disjoint .npz pools from harvested rollout buckets."""
    _check_out_dir_overwrite(out_dir, overwrite)

    rng = np.random.default_rng(seed)
    shuffled: dict[str, list[tuple[np.ndarray, int, int, int]]] = {}
    for k, items in harvested.items():
        idx = rng.permutation(len(items))
        shuffled[k] = [items[int(i)] for i in idx]

    canonical_probes = build_canonical_probe_forbidden()
    das_cycle = [0, 10, 16]

    # ------------------------------------------------------------------
    # 1) Build l29_handoff_eval_300.npz FIRST (mirror-closed keys prevent internal mirror dups)
    # ------------------------------------------------------------------
    l29_eval_rows: list[np.ndarray] = []
    l29_eval_lines: list[int] = []
    l29_eval_prev: list[int] = []
    l29_eval_das: list[int] = []
    l29_eval_strat: list[int] = []
    l29_eval_keys_mc: set[bytes] = set()  # mirror-closed key set

    ho_c0: list[tuple[np.ndarray, int, int]] = []
    ho_c9: list[tuple[np.ndarray, int, int]] = []
    ho_messy: list[tuple[np.ndarray, int, int]] = []
    if shuffled["handoffs"]:
        ho_arr = np.stack([x[0] for x in shuffled["handoffs"]], axis=0)
        mh_h, hol_h, _, w_h = board_stats_batch(ho_arr)
        for i, (rb, _, pp, d) in enumerate(shuffled["handoffs"]):
            if 2 <= int(mh_h[i]) <= 8 and int(hol_h[i]) <= 1 and int(w_h[i]) == 0:
                ho_c0.append((rb, pp, d))
            elif 2 <= int(mh_h[i]) <= 8 and int(hol_h[i]) <= 1 and int(w_h[i]) == 9:
                ho_c9.append((rb, pp, d))
            elif 6 <= int(mh_h[i]) <= 10 and 1 <= int(hol_h[i]) <= 3:
                ho_messy.append((rb, pp, d))

    def _add_l29_eval(rb: np.ndarray, pp: int, d: int, strat: int) -> bool:
        kb = rb.tobytes()
        mkb = mirror_rows(rb).tobytes()
        if kb in l29_eval_keys_mc or mkb in l29_eval_keys_mc or not is_spawn_safe_board(rb):
            return False
        if board_cell_count(rb) % 2 != 0:
            return False
        l29_eval_keys_mc.add(kb)
        l29_eval_keys_mc.add(mkb)
        l29_eval_rows.append(rb.copy())
        l29_eval_lines.append(0)
        l29_eval_prev.append(pp)
        l29_eval_das.append(d)
        l29_eval_strat.append(strat)
        return True

    # Stratum 0: c0_well
    s0_cnt = 0
    for rb, pp, d in ho_c0:
        if s0_cnt >= n_l29_eval_per_stratum:
            break
        if _add_l29_eval(rb, pp, d if (s0_cnt % 2 == 0) else das_cycle[s0_cnt % 3], 0):
            s0_cnt += 1
    for rb, pp, d in ho_c9:
        if s0_cnt >= n_l29_eval_per_stratum:
            break
        if _add_l29_eval(mirror_rows(rb), pp, d if (s0_cnt % 2 == 0) else das_cycle[s0_cnt % 3], 0):
            s0_cnt += 1
    _fill_with_cap(
        "l29_eval_s0_c0",
        n_l29_eval_per_stratum - s0_cnt,
        lambda k: _add_l29_eval(
            _make_clean_well_board(rng, 0, 2, 8), int(rng.integers(0, 7)), das_cycle[(s0_cnt + k) % 3], 0
        ),
    )

    # Stratum 1: c9_well
    s1_cnt = 0
    for rb, pp, d in ho_c9:
        if s1_cnt >= n_l29_eval_per_stratum:
            break
        if _add_l29_eval(rb, pp, d if (s1_cnt % 2 == 0) else das_cycle[s1_cnt % 3], 1):
            s1_cnt += 1
    for rb, pp, d in ho_c0:
        if s1_cnt >= n_l29_eval_per_stratum:
            break
        if _add_l29_eval(mirror_rows(rb), pp, d if (s1_cnt % 2 == 0) else das_cycle[s1_cnt % 3], 1):
            s1_cnt += 1
    _fill_with_cap(
        "l29_eval_s1_c9",
        n_l29_eval_per_stratum - s1_cnt,
        lambda k: _add_l29_eval(
            _make_clean_well_board(rng, 9, 2, 8), int(rng.integers(0, 7)), das_cycle[(s1_cnt + k) % 3], 1
        ),
    )

    # Stratum 2: clean c2/c3 wells H=2..6
    _fill_with_cap(
        "l29_eval_s2_c2c3",
        n_l29_eval_per_stratum,
        lambda k: _add_l29_eval(
            _make_clean_well_board(rng, 2 if (k % 2 == 0) else 3, 2, 6),
            int(rng.integers(0, 7)),
            das_cycle[k % 3],
            2,
        ),
    )

    # Stratum 3: messy H=6..10, 1..3 holes
    s3_cnt = 0
    for rb, pp, d in ho_messy:
        if s3_cnt >= n_l29_eval_per_stratum:
            break
        if _add_l29_eval(rb, pp, d if (s3_cnt % 2 == 0) else das_cycle[s3_cnt % 3], 3):
            s3_cnt += 1
    for rb, _, pp, d in shuffled["mid_messy"]:
        if s3_cnt >= n_l29_eval_per_stratum:
            break
        if _add_l29_eval(rb, pp, d if (s3_cnt % 2 == 0) else das_cycle[s3_cnt % 3], 3):
            s3_cnt += 1
    _fill_with_cap(
        "l29_eval_s3_messy",
        n_l29_eval_per_stratum - s3_cnt,
        lambda k: _add_l29_eval(
            _make_messy_board(rng, 6, 10, 1, 3), int(rng.integers(0, 7)), das_cycle[(s3_cnt + k) % 3], 3
        ),
    )

    # ------------------------------------------------------------------
    # 2) Build l29_handoff_train_pool.npz (exact & mirror-disjoint from eval AND canonical probes)
    # ------------------------------------------------------------------
    l29_tr_rows: list[np.ndarray] = []
    l29_tr_lines: list[int] = []
    l29_tr_prev: list[int] = []
    l29_tr_das: list[int] = []
    l29_tr_slice: list[int] = []
    # Forbid exact eval, mirror eval, and canonical Gate 2B probes (and their mirrors).
    # Allow both rb and mirror(rb) inside train Slice 0 for genuine left/right balance on train-only boards.
    l29_tr_forbidden: set[bytes] = set(l29_eval_keys_mc) | set(canonical_probes)
    l29_tr_seen: set[bytes] = set(l29_tr_forbidden)

    def _add_l29_tr(rb: np.ndarray, pp: int, d: int, sl: int) -> bool:
        kb = rb.tobytes()
        if kb in l29_tr_seen or not is_spawn_safe_board(rb) or (board_cell_count(rb) % 2 != 0):
            return False
        l29_tr_seen.add(kb)
        l29_tr_rows.append(rb.copy())
        l29_tr_lines.append(0)
        l29_tr_prev.append(pp)
        l29_tr_das.append(d)
        l29_tr_slice.append(sl)
        return True

    # Slice 0: authentic line-230 handoffs (original + mirror for left/right symmetry)
    sl0 = 0
    for rb, _, pp, d in shuffled["handoffs"]:
        if sl0 >= n_l29_train_ho:
            break
        if _add_l29_tr(rb, pp, d if (sl0 % 2 == 0) else das_cycle[sl0 % 3], 0):
            sl0 += 1
        if sl0 < n_l29_train_ho:
            if _add_l29_tr(mirror_rows(rb), pp, d if (sl0 % 2 == 0) else das_cycle[sl0 % 3], 0):
                sl0 += 1
    for rb, _, pp, d in shuffled["mid_clean_c0"]:
        if sl0 >= n_l29_train_ho:
            break
        cand = rb if (sl0 % 2 == 0) else mirror_rows(rb)
        if _add_l29_tr(cand, pp, d if (sl0 % 2 == 0) else das_cycle[sl0 % 3], 0):
            sl0 += 1
    _fill_with_cap(
        "l29_tr_sl0_handoffs",
        n_l29_train_ho - sl0,
        lambda k: _add_l29_tr(
            _make_clean_well_board(rng, 0 if (k % 2 == 0) else 9, 2, 8),
            int(rng.integers(0, 7)),
            das_cycle[(sl0 + k) % 3],
            0,
        ),
    )

    # Slice 1: synthetic clean c0/c9/c1/c8 wells H=2..8
    outer_cols = [0, 9, 1, 8]
    _fill_with_cap(
        "l29_tr_sl1_outer",
        n_l29_train_synth_outer,
        lambda k: _add_l29_tr(
            _make_clean_well_board(rng, outer_cols[k % 4], 2, 8),
            int(rng.integers(0, 7)),
            das_cycle[k % 3],
            1,
        ),
    )

    # Slice 2: messy H=6..12 danger boards
    sl2 = 0
    for rb, _, pp, d in shuffled["mid_messy"]:
        if sl2 >= n_l29_train_messy // 2:
            break
        if _add_l29_tr(rb, pp, d if (sl2 % 2 == 0) else das_cycle[sl2 % 3], 2):
            sl2 += 1
    _fill_with_cap(
        "l29_tr_sl2_messy",
        n_l29_train_messy - sl2,
        lambda k: _add_l29_tr(
            _make_messy_board(rng, 6, 12, 1, 4), int(rng.integers(0, 7)), das_cycle[(sl2 + k) % 3], 2
        ),
    )

    # ------------------------------------------------------------------
    # 3) Build l26_eval_pool_500.npz FIRST (mirror-closed non-empty keys)
    # ------------------------------------------------------------------
    l26_ev_rows: list[np.ndarray] = []
    l26_ev_lines: list[int] = []
    l26_ev_prev: list[int] = []
    l26_ev_das: list[int] = []
    l26_ev_strat: list[int] = []
    l26_ev_keys_mc: set[bytes] = set()

    def _add_l26_ev(rb: np.ndarray, pp: int, d: int, strat: int, *, allow_dup_empty: bool = False) -> bool:
        if not allow_dup_empty:
            kb = rb.tobytes()
            mkb = mirror_rows(rb).tobytes()
            if kb in l26_ev_keys_mc or mkb in l26_ev_keys_mc or not is_spawn_safe_board(rb):
                return False
            if board_cell_count(rb) % 2 != 0:
                return False
            l26_ev_keys_mc.add(kb)
            l26_ev_keys_mc.add(mkb)
        l26_ev_rows.append(rb.copy())
        l26_ev_lines.append(0)
        l26_ev_prev.append(pp)
        l26_ev_das.append(d)
        l26_ev_strat.append(strat)
        return True

    # Stratum 0 (250): real midgame c0-well boards H=1..7
    c0_src = shuffled["mid_clean_c0"]
    c0_cursor = 0
    ev0 = 0
    while ev0 < n_l26_eval_c0 and c0_cursor < len(c0_src):
        rb, _, pp, d = c0_src[c0_cursor]
        c0_cursor += 1
        if _add_l26_ev(rb, pp, d, 0):
            ev0 += 1
    _fill_with_cap(
        "l26_eval_s0_c0",
        n_l26_eval_c0 - ev0,
        lambda _k: _add_l26_ev(_make_clean_well_board(rng, 0, 2, 7), int(rng.integers(0, 7)), 16, 0),
    )

    # Stratum 1 (125): horizontal mirrors of disjoint c0-well boards -> c9-well equivalents
    ev1 = 0
    while ev1 < n_l26_eval_c9 and c0_cursor < len(c0_src):
        rb, _, pp, d = c0_src[c0_cursor]
        c0_cursor += 1
        if _add_l26_ev(mirror_rows(rb), pp, d, 1):
            ev1 += 1
    _fill_with_cap(
        "l26_eval_s1_c9",
        n_l26_eval_c9 - ev1,
        lambda _k: _add_l26_ev(_make_clean_well_board(rng, 9, 2, 7), int(rng.integers(0, 7)), 16, 1),
    )

    # Stratum 2 (75): messy 1..2 hole H=6..10 recovery states
    messy_src = shuffled["mid_messy"]
    m_cursor = 0
    ev2 = 0
    while ev2 < n_l26_eval_messy and m_cursor < len(messy_src):
        rb, _, pp, d = messy_src[m_cursor]
        m_cursor += 1
        if _add_l26_ev(rb, pp, d, 2):
            ev2 += 1
    _fill_with_cap(
        "l26_eval_s2_messy",
        n_l26_eval_messy - ev2,
        lambda _k: _add_l26_ev(
            _make_messy_board(rng, 6, 10, 1, 2), int(rng.integers(0, 7)), int(rng.choice([10, 16, 16])), 2
        ),
    )

    # Stratum 3 (50): empty boards (das=16, prev_piece=255)
    empty_b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
    for _ in range(n_l26_eval_empty):
        _add_l26_ev(empty_b, 255, tp.DAS_MAX_CHARGE, 3, allow_dup_empty=True)

    # ------------------------------------------------------------------
    # 4) Build l26_train_start_pool.npz (exact & mirror-disjoint from l26_eval_pool_500)
    # ------------------------------------------------------------------
    n_sl0 = n_l26_train_total // 2
    n_sl1 = n_l26_train_total // 4
    n_sl2 = n_l26_train_total - n_sl0 - n_sl1

    l26_tr_rows: list[np.ndarray] = []
    l26_tr_lines: list[int] = []
    l26_tr_prev: list[int] = []
    l26_tr_das: list[int] = []
    l26_tr_slice: list[int] = []

    def _add_l26_tr(rb: np.ndarray, ln: int, pp: int, d: int, sl: int, *, is_empty: bool = False) -> bool:
        if not is_empty:
            kb = rb.tobytes()
            if kb in l26_ev_keys_mc or not is_spawn_safe_board(rb) or (board_cell_count(rb) % 2 != 0):
                return False
        l26_tr_rows.append(rb.copy())
        l26_tr_lines.append(ln)
        l26_tr_prev.append(pp)
        l26_tr_das.append(d)
        l26_tr_slice.append(sl)
        return True

    # Slice 0 (50%): realistic local_lines=0 (50% c0, 25% c9, 15% messy, 10% empty)
    n0_c0 = int(round(n_sl0 * 0.50))
    n0_c9 = int(round(n_sl0 * 0.25))
    n0_messy = int(round(n_sl0 * 0.15))
    n0_empty = n_sl0 - n0_c0 - n0_c9 - n0_messy

    rem_c0 = [x for x in c0_src[c0_cursor:] if x[0].tobytes() not in l26_ev_keys_mc]
    rem_m = [x for x in messy_src[m_cursor:] if x[0].tobytes() not in l26_ev_keys_mc]

    c_idx = 0
    def _next_l26_c0(_k: int) -> bool:
        nonlocal c_idx
        if c_idx < len(rem_c0):
            rb, _, pp, d = rem_c0[c_idx]
            c_idx += 1
        else:
            rb = _make_clean_well_board(rng, 0, 2, 7)
            pp, d = int(rng.integers(0, 7)), int(rng.choice([10, 15, 16, 16]))
        return _add_l26_tr(rb, 0, pp, d, 0)
    _fill_with_cap("l26_tr_sl0_c0", n0_c0, _next_l26_c0)

    def _next_l26_c9(_k: int) -> bool:
        nonlocal c_idx
        if c_idx < len(rem_c0):
            rb, _, pp, d = rem_c0[c_idx]
            c_idx += 1
            rb = mirror_rows(rb)
        else:
            rb = _make_clean_well_board(rng, 9, 2, 7)
            pp, d = int(rng.integers(0, 7)), int(rng.choice([10, 15, 16, 16]))
        return _add_l26_tr(rb, 0, pp, d, 0)
    _fill_with_cap("l26_tr_sl0_c9", n0_c9, _next_l26_c9)

    m_idx = 0
    def _next_l26_messy(_k: int) -> bool:
        nonlocal m_idx
        if m_idx < len(rem_m):
            rb, _, pp, d = rem_m[m_idx]
            m_idx += 1
        else:
            rb = _make_messy_board(rng, 6, 10, 1, 2)
            pp, d = int(rng.integers(0, 7)), int(rng.choice([0, 10, 16, 16]))
        return _add_l26_tr(rb, 0, pp, d, 0)
    _fill_with_cap("l26_tr_sl0_messy", n0_messy, _next_l26_messy)

    for _ in range(n0_empty):
        _add_l26_tr(empty_b, 0, 255, tp.DAS_MAX_CHARGE, 0, is_empty=True)

    # Slice 1 (25%): on-policy mid-window (local_lines=8..22) c0/c9 boards
    mw_src = [x for x in shuffled["mid_window_outer"] if x[0].tobytes() not in l26_ev_keys_mc]
    mw_idx = 0
    def _next_l26_midw(k: int) -> bool:
        nonlocal mw_idx
        if mw_idx < len(mw_src):
            rb, ln, pp, d = mw_src[mw_idx]
            mw_idx += 1
            if (k % 2 == 1) and (mirror_rows(rb).tobytes() not in l26_ev_keys_mc):
                rb = mirror_rows(rb)
        else:
            w = 0 if (k % 2 == 0) else 9
            rb = _make_clean_well_board(rng, w, 2, 7)
            ln = int(rng.integers(8, 23))
            pp = int(rng.integers(0, 7))
            d = int(rng.choice([10, 15, 16, 16]))
        return _add_l26_tr(rb, ln, pp, d, 1)
    _fill_with_cap("l26_tr_sl1_midw", n_sl1, _next_l26_midw)

    # Slice 2 (25%): clean low (H=0..5) random-well c0..c9 exploring starts at local_lines=6..24
    def _next_l26_explore(k: int) -> bool:
        w = k % tp.BOARD_WIDTH
        h_pick = int(rng.integers(0, 6))
        rb = empty_b if h_pick == 0 else _make_clean_well_board(rng, w, 1, h_pick)
        ln = int(rng.integers(6, 25))
        pp = 255 if h_pick == 0 else int(rng.integers(0, 7))
        d = das_cycle[k % 3]
        return _add_l26_tr(rb, ln, pp, d, 2, is_empty=(h_pick == 0))
    _fill_with_cap("l26_tr_sl2_explore", n_sl2, _next_l26_explore)

    # Strict exact + mirror + canonical-probe disjointness verification (safe under python -O)
    l29_tr_set = {r.tobytes() for r in l29_tr_rows}
    if not l29_tr_set.isdisjoint(l29_eval_keys_mc):
        raise RuntimeError("Exact or horizontal-mirror leakage detected between l29_handoff_train and l29_handoff_eval!")
    if not l29_tr_set.isdisjoint(canonical_probes):
        raise RuntimeError("Canonical Gate 2B probe leakage detected in l29_handoff_train!")
    l26_tr_ne = {r.tobytes() for r in l26_tr_rows if int(r.max()) > 0}
    if not l26_tr_ne.isdisjoint(l26_ev_keys_mc):
        raise RuntimeError("Exact or horizontal-mirror leakage detected between l26_train_start_pool and l26_eval_pool_500!")

    summary: dict[str, Any] = {
        **(meta or {}),
        "seed": int(seed),
        "harvested_unique_counts": {k: len(v) for k, v in shuffled.items()},
        "pools": {
            "l29_handoff_train": _save_pool_npz(
                out_dir / "l29_handoff_train_pool.npz",
                l29_tr_rows, l29_tr_lines, l29_tr_prev, l29_tr_das, "slice_id", l29_tr_slice,
                max_lines=0, stationary=True,
            ),
            "l29_handoff_eval_300": _save_pool_npz(
                out_dir / "l29_handoff_eval_300.npz",
                l29_eval_rows, l29_eval_lines, l29_eval_prev, l29_eval_das, "stratum", l29_eval_strat,
                max_lines=0, stationary=True,
            ),
            "l26_train_start_pool": _save_pool_npz(
                out_dir / "l26_train_start_pool.npz",
                l26_tr_rows, l26_tr_lines, l26_tr_prev, l26_tr_das, "slice_id", l26_tr_slice,
                max_lines=30, stationary=False,
            ),
            "l26_eval_pool_500": _save_pool_npz(
                out_dir / "l26_eval_pool_500.npz",
                l26_ev_rows, l26_ev_lines, l26_ev_prev, l26_ev_das, "stratum", l26_ev_strat,
                max_lines=30, stationary=False,
            ),
        },
    }
    tp.atomic_json_save(summary, out_dir / "l26_29_pools_manifest.json")
    return summary


def build_all_pools(
    ckpt_path: Path,
    out_dir: Path,
    *,
    rollout_games: int = 3000,
    batch_games: int = 256,
    max_batch: int = 6144,
    seed: int = 262900,
    device: torch.device | None = None,
    overwrite: bool = False,
    **pool_size_kwargs: int,
) -> dict[str, Any]:
    if rollout_games <= 0:
        raise ValueError(f"--rollout-games must be > 0, got {rollout_games}")
    if batch_games <= 0:
        raise ValueError(f"--batch-games must be > 0, got {batch_games}")
    if max_batch <= 0:
        raise ValueError(f"--max-batch must be > 0, got {max_batch}")
    if not (0 <= seed < (1 << 63)):
        raise ValueError(f"--seed must be in [0, 2^63), got {seed}")
    _check_out_dir_overwrite(out_dir, overwrite)
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = tp.load_env_lib()
    fe = tp.BoardFeatureExtractor().to(device)
    model, ck = load_bootstrap_model(ckpt_path, device)

    harvested = harvest_bootstrap_rollouts(
        lib, model, fe, device, num_games=rollout_games, batch_games=batch_games, seed=seed, max_batch=max_batch
    )
    return assemble_pools_from_harvest(
        harvested,
        out_dir,
        seed=seed,
        meta={
            "bootstrap_ckpt": str(ckpt_path.resolve()),
            "bootstrap_opt_steps": int(ck.get("opt_steps", 0)),
            "rollout_games": int(rollout_games),
        },
        overwrite=overwrite,
        **pool_size_kwargs,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Build L26-29 DAS+QT Seam training and evaluation pools.")
    p.add_argument(
        "--bootstrap-ckpt",
        default="experimental/tabula_rasa_pilot/runs/l26_29_bootstrap_rc_s_12k/free/latest.pt",
        help="Path to Phase 1A bootstrap L26-28 checkpoint",
    )
    p.add_argument(
        "--out-dir",
        default="experimental/tabula_rasa_pilot/runs/l26_29_pools",
        help="Output directory for the 4 .npz pools and manifest JSON",
    )
    p.add_argument("--rollout-games", type=int, default=3000)
    p.add_argument("--batch-games", type=int, default=256)
    p.add_argument("--max-batch", type=int, default=6144)
    p.add_argument("--seed", type=int, default=262900)
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting existing pool files")
    args = p.parse_args()

    summary = build_all_pools(
        Path(args.bootstrap_ckpt).expanduser().resolve(),
        Path(args.out_dir).expanduser().resolve(),
        rollout_games=args.rollout_games,
        batch_games=args.batch_games,
        max_batch=args.max_batch,
        seed=args.seed,
        overwrite=bool(args.overwrite),
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
