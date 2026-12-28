#!/usr/bin/env python3
"""Builds `l29_handoff_train_pool_v2.npz` by augmenting `l29_handoff_train_pool.npz` with
gravity-2 (Level 26-28) organic-burst tall clean stacks (`H = 8..17`) and tall clean `c0..c9`
shelves that are unreachable under Level 29 (gravity = 1) trajectories alone.

Enforces strict exact + horizontal-mirror disjointness against `l29_handoff_eval_300.npz`
and all canonical Gate 2B probe boards (plus `clean_c3_H{8,10,12,14,16}` flat shelves).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_l26_29_pools as bp  # noqa: E402
import train_pilot as tp  # noqa: E402


def build_extended_probe_forbidden() -> set[bytes]:
    """Mirror-closed set of Gate 2B canonical probes + all exact flat c0..c9 H=4..16 diagnostic shelves."""
    forbidden = set(bp.build_canonical_probe_forbidden())
    for h in (4, 8, 10, 12, 14, 16):
        for c in range(tp.BOARD_WIDTH):
            b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
            b[tp.BOARD_ROWS - h :] = np.uint16(0x3FF ^ (1 << (9 - c)))
            forbidden.add(b.tobytes())
            forbidden.add(bp.mirror_rows(b).tobytes())
    return forbidden


def harvest_gravity2_tall_clean_bursts(
    lib: ctypes.CDLL,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    device: torch.device,
    forbidden: set[bytes],
    *,
    target_count: int = 2000,
    num_games: int = 1024,
    batch_games: int = 256,
    seed: int = 262988,
    max_batch: int = 6144,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plays gravity-2 L26-28 with Clean Up-Stack / Clean Height-Push bursts to harvest
    authentic 0-hole / 1-hole tall boards (`H = 8..17`) across all well columns."""
    rng = np.random.default_rng(seed)
    L26_UNIT = tp.score_unit_for_level(26)
    if target_count <= 0:
        return (
            np.empty((0, tp.BOARD_ROWS), dtype=np.uint16),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint8),
        )
    seen: set[bytes] = set(forbidden)
    out_rows: list[np.ndarray] = []
    out_prev: list[int] = []
    out_das: list[int] = []
    n_batches = max(1, (num_games + batch_games - 1) // batch_games)

    for b_idx in range(n_batches):
        if len(out_rows) >= target_count:
            break
        cur_n = min(batch_games, num_games - b_idx * batch_games)
        b_seed = seed + b_idx * 10007
        # Burst schedule: 100% of games run a Clean Up-Stack (50%) or Clean Height-Push (50%) burst
        # starting at piece 2..18 until target_h in [10..17] (up to 22 pieces).
        burst_start = rng.integers(2, 19, size=cur_n)
        burst_end = burst_start + rng.integers(10, 23, size=cur_n)
        burst_style = rng.integers(0, 2, size=cur_n)  # 0=clean up-stack, 1=clean height-push
        burst_tgt_h = rng.integers(10, 18, size=cur_n)
        ep_len = np.zeros(cur_n, dtype=np.int32)
        ep_harvested = np.zeros(cur_n, dtype=np.int32)
        temps = np.full(cur_n, 0.04, dtype=np.float32)

        with tp.CppBatchEnv(
            lib,
            cur_n,
            30,
            120,
            seed_frac=0.50,
            seed=b_seed,
            start_level=26,
            fixed_level=False,
            base_lines=200,
            seed_max_h=6,
            input_speed="das_qt",
            stationary=False,
            seed_well_range=(0, 9),
        ) as env:
            done = 0
            while done < cur_n and len(out_rows) < target_count:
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
                    score_unit=L26_UNIT,
                    value_mode="next_piece",
                    stationary=False,
                )
                chosen, _ = env.select_boltzmann(q_vals, temps, 0.01, 0.10, top_k=5)
                act = np.flatnonzero(env.offsets[1:] > env.offsets[:-1])
                for gi_np in act:
                    gi = int(gi_np)
                    if burst_start[gi] <= ep_len[gi] < burst_end[gi]:
                        st = int(env.offsets[gi])
                        en = int(env.offsets[gi + 1])
                        term_sub = env.terminal[st:en]
                        pool = np.flatnonzero(term_sub == 0)
                        if pool.size == 0:
                            burst_end[gi] = ep_len[gi]
                            continue
                        r_sub = env.rows[st + pool]
                        mh_s, hol_s, _, _ = bp.board_stats_batch(r_sub)
                        sub_idx = np.flatnonzero(hol_s == hol_s.min())
                        noclear = env.reward[st + pool[sub_idx]] == 0.0
                        if bool(np.any(noclear)):
                            sub_idx = sub_idx[noclear]
                        if int(burst_style[gi]) == 0:
                            pick_sub = int(sub_idx[int(rng.integers(0, sub_idx.size))])
                        else:
                            keys = mh_s[sub_idx].astype(np.float64) + rng.uniform(0.0, 1e-3, size=sub_idx.size)
                            top_k = min(3, sub_idx.size)
                            top_ord = np.argsort(-keys)[:top_k]
                            pick_sub = int(sub_idx[int(top_ord[int(rng.integers(0, top_k))])])
                        chosen[gi] = np.int32(pool[pick_sub])
                        if int(mh_s[pick_sub]) >= int(burst_tgt_h[gi]):
                            burst_end[gi] = ep_len[gi] + 1

                if act.size > 0:
                    gidx = env.offsets[act] + chosen[act]
                    ch_rows = env.rows[gidx]
                    ch_term = env.terminal[gidx]
                    ch_piece = env.piece[gidx]
                    ch_das = env.das[gidx]
                    mh, hol, _, _ = bp.board_stats_batch(ch_rows)
                    for j_i in range(act.size):
                        if len(out_rows) >= target_count:
                            break
                        gi = int(act[j_i])
                        if int(ch_term[j_i]) != 0 or int(ep_harvested[gi]) >= 3 or (int(ep_len[gi]) % 3) != 0:
                            continue
                        if not (8 <= int(mh[j_i]) <= 17 and int(hol[j_i]) <= 1):
                            continue
                        row_j = ch_rows[j_i].copy()
                        if not bp.is_spawn_safe_board(row_j):
                            continue
                        # Randomly mirror 50% so c0..c9 have symmetric gravity-2 tall coverage
                        if int(rng.integers(0, 2)) == 1:
                            row_j = bp.mirror_rows(row_j)
                        key = row_j.tobytes()
                        if key in seen:
                            continue
                        seen.add(key)
                        ep_harvested[gi] += 1
                        out_rows.append(row_j)
                        out_prev.append(int(ch_piece[j_i]))
                        # 50% authentic das, 50% uniform {0, 10, 16}
                        if int(rng.integers(0, 2)) == 0:
                            out_das.append(int(ch_das[j_i]))
                        else:
                            out_das.append(int(rng.choice([0, 10, 16])))

                ep_len[act] += 1
                done += env.step(chosen, auto_reset=False)

    if not out_rows:
        return (
            np.empty((0, tp.BOARD_ROWS), dtype=np.uint16),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint8),
        )
    return (
        np.stack(out_rows, axis=0),
        np.asarray(out_prev, dtype=np.uint8),
        np.asarray(out_das, dtype=np.uint8),
    )


def build_synthetic_tall_clean_shelves(
    rng: np.random.Generator,
    forbidden: set[bytes],
    *,
    target_count: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates parity-valid, 0-hole, spawn-safe tall clean wells (`c0..c9`, `H = 8..17`)
    strictly disjoint from `forbidden` (exact + mirror)."""
    if target_count <= 0:
        return (
            np.empty((0, tp.BOARD_ROWS), dtype=np.uint16),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint8),
        )
    seen: set[bytes] = set(forbidden)
    rows_list: list[np.ndarray] = []
    das_list: list[int] = []
    attempts = 0
    max_attempts = target_count * 40
    while len(rows_list) < target_count and attempts < max_attempts:
        attempts += 1
        w = len(rows_list) % tp.BOARD_WIDTH
        h_lo = int(rng.integers(8, 16))
        h_hi = min(17, h_lo + int(rng.integers(1, 3)))
        b = bp._make_clean_well_board(rng, w, h_lo, h_hi)
        if not bp.is_spawn_safe_board(b):
            continue
        key = b.tobytes()
        if key in seen:
            continue
        seen.add(key)
        rows_list.append(b)
        das_list.append(int(rng.choice([0, 10, 16])))
    if len(rows_list) < target_count:
        raise RuntimeError(f"Only generated {len(rows_list)}/{target_count} tall clean shelves")
    return (
        np.stack(rows_list, axis=0),
        np.full(target_count, 255, dtype=np.uint8),
        np.asarray(das_list, dtype=np.uint8),
    )


def build_v2_pool(
    base_pool_path: Path,
    eval_pool_path: Path,
    bootstrap_ckpt: Path,
    out_path: Path,
    *,
    n_organic: int = 2000,
    n_synth: int = 1000,
    seed: int = 262988,
    overwrite: bool = False,
    device: torch.device | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing {out_path} (pass --overwrite)")
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    b_rows, b_lines, b_prev, b_das = tp.load_and_validate_start_pool_das(base_pool_path, 0, stationary=True)
    if b_das is None:
        raise ValueError(f"Base pool {base_pool_path} missing required 'das' column")
    e_rows, _, _, _ = tp.load_and_validate_start_pool_das(eval_pool_path, 0, stationary=True)

    forbidden = build_extended_probe_forbidden()
    for r in e_rows:
        forbidden.add(r.tobytes())
        forbidden.add(bp.mirror_rows(r).tobytes())

    # Filter any base-pool boards colliding with extended flat probes (none collide with eval pool)
    keep_b = np.array([r.tobytes() not in forbidden for r in b_rows], dtype=np.bool_)
    b_rows = b_rows[keep_b]
    b_prev = b_prev[keep_b]
    b_das = b_das[keep_b]
    for r in b_rows:
        forbidden.add(r.tobytes())

    lib = tp.load_env_lib()
    fe = tp.BoardFeatureExtractor().to(device)
    model, _ = bp.load_bootstrap_model(bootstrap_ckpt, device)

    org_rows, org_prev, org_das = harvest_gravity2_tall_clean_bursts(
        lib, model, fe, device, forbidden, target_count=n_organic, num_games=1536, seed=seed,
    )
    if org_rows.shape[0] < n_organic:
        raise RuntimeError(f"Harvested only {org_rows.shape[0]}/{n_organic} gravity-2 tall clean boards")

    for r in org_rows:
        forbidden.add(r.tobytes())
    rng = np.random.default_rng(seed + 999)
    syn_rows, syn_prev, syn_das = build_synthetic_tall_clean_shelves(rng, forbidden, target_count=n_synth)

    all_rows = np.concatenate([b_rows, org_rows, syn_rows], axis=0)
    all_lines = np.zeros(all_rows.shape[0], dtype=np.int32)
    all_prev = np.concatenate([b_prev, org_prev, syn_prev], axis=0)
    all_das = np.concatenate([b_das, org_das, syn_das], axis=0)

    # Final exact + mirror disjointness and even-parity check across ALL rows
    eval_keys = {r.tobytes() for r in e_rows} | {bp.mirror_rows(r).tobytes() for r in e_rows}
    probe_keys = build_extended_probe_forbidden()
    for r in all_rows:
        rk = r.tobytes()
        if rk in eval_keys:
            raise RuntimeError("Leakage detected against l29_handoff_eval_300.npz")
        if rk in probe_keys:
            raise RuntimeError("Leakage detected against canonical Gate 2B / flat diagnostic probes")
        if (bp.board_cell_count(r) & 1) != 0:
            raise RuntimeError("Odd-parity board detected in v2 training pool")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bp._atomic_savez_compressed(out_path, rows=all_rows, lines=all_lines, prev_piece=all_prev, das=all_das)
    # Re-validate saved artifact with production loader
    tp.load_and_validate_start_pool_das(out_path, 0, stationary=True)

    new_rows = np.concatenate([org_rows, syn_rows], axis=0)
    mh, hol, _, wc = bp.board_stats_batch(new_rows)
    return {
        "out_path": str(out_path.resolve()),
        "total_count": int(all_rows.shape[0]),
        "base_count": int(b_rows.shape[0]),
        "gravity2_organic_tall_count": int(org_rows.shape[0]),
        "synth_tall_clean_count": int(syn_rows.shape[0]),
        "added_mean_max_h": round(float(mh.mean()), 2),
        "added_max_h_ge12_pct": round(float(100.0 * (mh >= 12).mean()), 1),
        "added_holes_0_pct": round(float(100.0 * (hol == 0).mean()), 1),
        "added_well_hist_c0_c9": [int((wc == c).sum()) for c in range(tp.BOARD_WIDTH)],
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build cross-gravity L29 handoff training pool v2")
    p.add_argument(
        "--base-pool",
        default="experimental/tabula_rasa_pilot/runs/l26_29_pools/l29_handoff_train_pool.npz",
    )
    p.add_argument(
        "--eval-pool",
        default="experimental/tabula_rasa_pilot/runs/l26_29_pools/l29_handoff_eval_300.npz",
    )
    p.add_argument(
        "--bootstrap-ckpt",
        default="experimental/tabula_rasa_pilot/runs/l26_29_bootstrap_rc_s_cont24k/free/latest.pt",
    )
    p.add_argument(
        "--out-npz",
        default="experimental/tabula_rasa_pilot/runs/l26_29_pools/l29_handoff_train_pool_v2.npz",
    )
    p.add_argument("--n-organic", type=int, default=2000)
    p.add_argument("--n-synth", type=int, default=1000)
    p.add_argument("--seed", type=int, default=262988)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    summary = build_v2_pool(
        Path(args.base_pool).expanduser().resolve(),
        Path(args.eval_pool).expanduser().resolve(),
        Path(args.bootstrap_ckpt).expanduser().resolve(),
        Path(args.out_npz).expanduser().resolve(),
        n_organic=args.n_organic,
        n_synth=args.n_synth,
        seed=args.seed,
        overwrite=bool(args.overwrite),
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
