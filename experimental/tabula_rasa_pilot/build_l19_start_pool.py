#!/usr/bin/env python3
"""Builds a probe-disjoint L=0..3 non-empty start pool (.npz) for Progressive Level 19->29 RL.

Produces four balanced slices (zero tablebase data):
  1. Clean midgame stacks (H=2..11, 0 holes) from NN-only L19 harvests, reassigned to L=0..3.
  2. Real Level 18 handoff boards captured from Day-One Warm K=1.75 & Capped rollouts (authentic L=0..3 & prev_piece).
  3. Holed recovery boards (1..4 holes, H=4..13) from NN-only L19 harvests, reassigned to L=0..3.
  4. Diverse smooth tall clean stacks (H=5..10, 0 holes, parity-valid) excluding exact OOD/flat probes.

Output .npz schema (compatible with run_multi_arm.py --start-pool-npz):
  - rows:       (N, 20) uint16  (valid non-full 10-bit masks)
  - lines:      (N,)    int32   (in [0, 3])
  - prev_piece: (N,)    uint8   (in 0..6 or 255)
  - slice_id:   (N,)    uint8   (0=clean_mid, 1=l18_handoff, 2=holed_rec, 3=smooth_tall)
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_pilot as tp  # noqa: E402

REPO_ROOT = tp.REPO_ROOT
DEFAULT_CKPT = REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_ei1_rc_m_v2diff_w6/best_ema.pt"
DEFAULT_H1 = REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_ei1_rc_m_c0/harvest_600g.npz"
DEFAULT_H2 = REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_ei2_rc_m_c0/harvest_450g.npz"
L19_UNIT = 24000.0


def build_forbidden_probe_set() -> set[bytes]:
    """Exact canonical OOD probes (bootstrap_warmstart.evaluate_ood_probes) + all flat slabs H=1..19."""
    forbidden: set[bytes] = set()
    spire_mask = np.uint16((1 << (9 - 4)) | (1 << (9 - 5)))  # cols {4, 5} = 0x030

    # Empty board (already covered by unseeded L=0 starts)
    forbidden.add(np.zeros(tp.BOARD_ROWS, dtype=np.uint16).tobytes())

    # Exact canonical probes for EVERY well column w in 0..9 (matching bootstrap_warmstart.py:524-545)
    for w in range(tp.BOARD_WIDTH):
        full_w = np.uint16(0x3FF ^ (1 << (9 - w)))

        def _clean(h: int, mask: np.uint16 = full_w) -> np.ndarray:
            b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
            if h > 0:
                b[tp.BOARD_ROWS - h :] = mask
            return b

        # Flat well slabs for every height 1..19 (covers clean_H6, H8, H12, H14, H16 & Seam Audit flat H6..H12)
        for h in range(1, 20):
            forbidden.add(_clean(h).tobytes())

        # Exact canonical 3hole_H6 from bootstrap_warmstart.py:534-537
        b_3h6 = _clean(6)
        for r_idx, col_off in ((19, 2), (17, 4), (16, 6)):
            c_h = (w + col_off) % tp.BOARD_WIDTH
            b_3h6[r_idx] &= np.uint16(0x3FF ^ (1 << (9 - c_h)))
        forbidden.add(b_3h6.tobytes())

        # Exact canonical spire_H18 from bootstrap_warmstart.py:542-545 (6-row base + spire on rows 2..13)
        b_spire18 = _clean(6)
        b_spire18[2:14] = spire_mask
        forbidden.add(b_spire18.tobytes())

    # Also exclude bare center spires heights 14..20
    for h in range(14, 21):
        sp = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        sp[tp.BOARD_ROWS - h :] = spire_mask
        forbidden.add(sp.tobytes())
    return forbidden


def board_metrics(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (max_h, num_holes, left_h) for (N, 20) uint16 boards."""
    if rows.shape[0] == 0:
        z = np.empty(0, dtype=np.int32)
        return z, z, z
    bits = ((rows[:, :, None] >> np.arange(9, -1, -1, dtype=np.uint16)[None, None, :]) & 1) != 0
    any_f = bits.any(axis=1)
    first = np.argmax(bits, axis=1)
    col_h = np.where(any_f, 20 - first, 0).astype(np.int32)
    max_h = col_h.max(axis=1)
    left_h = np.maximum(col_h[:, 0], col_h[:, 1])
    cum_filled = np.maximum.accumulate(bits, axis=1)
    holes = (cum_filled & (~bits)).sum(axis=(1, 2)).astype(np.int32)
    return max_h, holes, left_h


def _empty_slice() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.empty((0, tp.BOARD_ROWS), dtype=np.uint16),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.uint8),
    )


def _is_valid_non_forbidden(row: np.ndarray, forbidden: set[bytes]) -> bool:
    if int(row.max()) >= 0x3FF:
        return False
    return row.tobytes() not in forbidden


def sample_harvest_slices(
    harvest_paths: list[Path],
    n_clean_mid: int,
    n_holed_rec: int,
    forbidden: set[bytes],
    rng: np.random.Generator,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extracts unique non-terminal midgame clean & holed boards from cached L19 harvests."""
    if n_clean_mid == 0 and n_holed_rec == 0:
        return _empty_slice(), _empty_slice()

    rows_all = []
    prev_all = []
    for hp in harvest_paths:
        with np.load(hp, allow_pickle=False) as z:
            b_rows = tp.checked_int_array(z["b_rows"], np.uint16, "b_rows")
            b_lines = z["b_lines"].astype(np.int32)
            d_term = z["d_term"]
            d_off = z["d_offsets"]
            d_prev = z["d_prev_piece"]
            counts = d_off[1:] - d_off[:-1]
            b_prev = np.repeat(d_prev, counts).astype(np.uint8)
            mask = (d_term == 0) & (b_lines >= 12) & (b_lines <= 60)
            rows_all.append(b_rows[mask])
            prev_all.append(b_prev[mask])

    all_r = np.concatenate(rows_all, axis=0)
    all_p = np.concatenate(prev_all, axis=0)
    max_h, holes, _left_h = board_metrics(all_r)

    def _pick_unique(mask: np.ndarray, target_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if target_n == 0:
            return _empty_slice()
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            raise RuntimeError("No harvest boards matched slice mask")
        sub_r = all_r[idx]
        sub_p = all_p[idx]
        _, u_idx = np.unique(sub_r, axis=0, return_index=True)
        u_r = sub_r[u_idx]
        u_p = sub_p[u_idx]
        keep = [i for i in range(u_r.shape[0]) if _is_valid_non_forbidden(u_r[i], forbidden)]
        if len(keep) < target_n:
            raise RuntimeError(f"Only {len(keep)} unique valid boards available, need {target_n}")
        pick = rng.choice(np.asarray(keep, dtype=np.int64), size=target_n, replace=False)
        sel_r = u_r[pick].astype(np.uint16, copy=True)
        sel_p = u_p[pick].astype(np.uint8, copy=True)
        sel_l = rng.integers(0, 4, size=target_n, dtype=np.int32)
        return sel_r, sel_l, sel_p

    if n_clean_mid > 0:
        clean_lo_mask = (holes == 0) & (max_h >= 2) & (max_h <= 6)
        clean_hi_mask = (holes == 0) & (max_h >= 7) & (max_h <= 11)
        n_hi = n_clean_mid // 2
        n_lo = n_clean_mid - n_hi
        r_lo, l_lo, p_lo = _pick_unique(clean_lo_mask, n_lo)
        r_hi, l_hi, p_hi = _pick_unique(clean_hi_mask, n_hi)
        s1 = (
            np.concatenate([r_lo, r_hi], axis=0),
            np.concatenate([l_lo, l_hi], axis=0),
            np.concatenate([p_lo, p_hi], axis=0),
        )
    else:
        s1 = _empty_slice()

    holed_mask = (holes >= 1) & (holes <= 4) & (max_h >= 4) & (max_h <= 13)
    s3 = _pick_unique(holed_mask, n_holed_rec)
    return s1, s3


def capture_l18_handoffs(
    lib: Any,
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    device: torch.device,
    *,
    warm_games: int,
    capped_games: int,
    batch_games: int,
    seed: int,
    forbidden: set[bytes],
    stop_check: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plays 1-ply Level 18 130-line games and collects unique playable line-130..133 handoffs."""
    if warm_games == 0 and capped_games == 0:
        return _empty_slice()
    t0 = time.time()
    seen: set[bytes] = set(forbidden)
    out_r: list[np.ndarray] = []
    out_l: list[int] = []
    out_p: list[int] = []

    def _run_mode(n_games: int, in_max_lines: int, grav_level: int, scale_k: float, handoff: bool, base_seed: int):
        if n_games <= 0:
            return
        n_batches = (n_games + batch_games - 1) // batch_games
        for bi in range(n_batches):
            if stop_check is not None and stop_check():
                return
            cur_n = min(batch_games, n_games - bi * batch_games)
            zero_t = np.zeros(cur_n, dtype=np.float32)
            done = 0
            with tp.CppBatchEnv(
                lib, cur_n, 130, 1200, seed_frac=0.0, seed=base_seed + bi * 10007,
                start_level=18, fixed_level=False,
            ) as env:
                while done < cur_n:
                    if stop_check is not None and stop_check():
                        return
                    total = env.expand()
                    if total == 0:
                        break
                    offs = env.offsets.copy()
                    term = env.terminal[:total]
                    cap = env.hit_line_cap[:total]
                    v = np.zeros(total, dtype=np.float32)
                    ig = np.flatnonzero(term == 0)
                    if ig.size:
                        lv = np.full(ig.size, grav_level, dtype=np.int32)
                        raw = tp.infer_values(
                            model, fe, env.rows[ig], env.piece[ig], env.lines[ig], lv,
                            in_max_lines, device, 6144, False, value_mode="next_piece",
                        )
                        v[ig] = np.float32(scale_k) * np.clip(raw, 0.0, float(model.head.v_max))
                    capi = np.flatnonzero((term == 1) & (cap == 1))
                    if handoff and capi.size:
                        l_after = (env.lines[capi] - 130).astype(np.int32)
                        lv = np.full(capi.size, 19, dtype=np.int32)
                        raw_h = tp.infer_values(
                            model, fe, env.rows[capi], env.piece[capi], l_after, lv,
                            100, device, 6144, False, value_mode="next_piece",
                        )
                        v[capi] = np.clip(raw_h, 0.0, float(model.head.v_max))
                    v[(term == 1) & (cap == 0)] = tp.DEAD_SPAWN_TIEBREAK
                    q = env.reward[:total] * np.float32(1.0 / L19_UNIT) + v
                    chosen, _ = env.select_boltzmann(q, zero_t, 0.03, 0.40, top_k=5)

                    act = np.flatnonzero(offs[1:] > offs[:-1])
                    gidx = offs[act] + chosen[act]
                    for j in np.flatnonzero(cap[gidx] == 1):
                        ci = int(gidx[j])
                        ln_after = int(env.lines[ci]) - 130
                        if not (0 <= ln_after <= 3):
                            continue
                        row_b = env.rows[ci].copy()
                        # Filter spawn-blocked dead handoffs (row 0 cols 3..6 = 0x078 guarantees legal I-piece)
                        if (int(row_b[0]) & 0x078) != 0:
                            continue
                        key = row_b.tobytes()
                        if int(row_b.max()) < 0x3FF and key not in seen:
                            seen.add(key)
                            out_r.append(row_b)
                            out_l.append(ln_after)
                            out_p.append(int(env.piece[ci]))

                    done += env.step(chosen, auto_reset=False)
            print(
                f"[pool handoff] batch {bi + 1}/{n_batches} (k={scale_k}, handoff={handoff}) "
                f"collected={len(out_r):,} elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    _run_mode(warm_games, 230, 19, 1.75, True, seed)
    _run_mode(capped_games, 130, 18, 1.0, False, seed + 500003)
    if not out_r:
        return _empty_slice()
    return (
        np.stack(out_r, axis=0).astype(np.uint16),
        np.asarray(out_l, dtype=np.int32),
        np.asarray(out_p, dtype=np.uint8),
    )


def synthesize_smooth_tall_clean(
    target_n: int,
    forbidden: set[bytes],
    existing_keys: set[bytes],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generates unique parity-valid 0-hole tall smooth stacks (H=5..10), probe-disjoint."""
    if target_n == 0:
        return _empty_slice()
    seen = set(forbidden) | set(existing_keys)
    out_r: list[np.ndarray] = []
    attempts = 0
    max_attempts = target_n * 40

    while len(out_r) < target_n and attempts < max_attempts:
        attempts += 1
        mode = int(rng.integers(0, 3))
        h = np.zeros(10, dtype=np.int32)
        if mode == 0:
            base_h = int(rng.integers(5, 11))
            h[0] = 0
            for c in range(1, 10):
                dip = int(rng.choice([0, 0, 1, 2], p=[0.45, 0.25, 0.20, 0.10]))
                h[c] = max(1, base_h - dip)
        elif mode == 1:
            max_h = int(rng.integers(6, 11))
            h[0] = int(rng.choice([0, 0, 0, 1, 2]))
            h[1] = int(rng.integers(max(3, max_h - 3), max_h + 1))
            for c in range(2, 10):
                step = int(rng.integers(-2, 3))
                h[c] = int(np.clip(h[c - 1] + step, 2, max_h))
        else:
            max_h = int(rng.integers(6, 11))
            well_c = 0 if rng.random() < 0.8 else int(rng.integers(1, 10))
            h[:] = rng.integers(max(2, max_h - 3), max_h + 1, size=10)
            h[well_c] = 0

        h -= h.min()
        if int(h.max()) < 5 or int(h.max()) > 10:
            continue
        if int(h.sum()) % 2 != 0:
            cands = np.flatnonzero(h >= 2)
            if cands.size == 0:
                continue
            h[int(rng.choice(cands))] -= 1
            if int(h.max()) < 5:
                continue

        rows = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        for c in range(10):
            hc = int(h[c])
            if hc > 0:
                rows[20 - hc : 20] |= np.uint16(1 << (9 - c))
        key = rows.tobytes()
        if int(rows.max()) >= 0x3FF or key in seen:
            continue
        seen.add(key)
        out_r.append(rows)

    if len(out_r) < target_n:
        raise RuntimeError(f"Only generated {len(out_r)}/{target_n} smooth tall clean boards")
    arr_r = np.stack(out_r, axis=0).astype(np.uint16)
    arr_l = rng.integers(0, 4, size=target_n, dtype=np.int32)
    arr_p = np.full(target_n, 0xFF, dtype=np.uint8)
    return arr_r, arr_l, arr_p


def capture_trained_l18_handoffs(
    lib: Any,
    model: tp.ConvRowTransformer,
    seam_eval: tp.SeamPayoutEvaluator,
    fe: tp.BoardFeatureExtractor,
    device: torch.device,
    *,
    num_games: int,
    batch_games: int,
    seed: int,
    forbidden: set[bytes],
    stop_check: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plays authentic 1-ply Level 18 0->130 games with frozen seam payout and collects unique L=130..133 handoffs."""
    if num_games <= 0:
        return _empty_slice()
    t0 = time.time()
    seen: set[bytes] = set(forbidden)
    out_r: list[np.ndarray] = []
    out_l: list[int] = []
    out_p: list[int] = []
    l18_unit = float(tp.score_unit_for_level(18))
    n_batches = (num_games + batch_games - 1) // batch_games
    for bi in range(n_batches):
        if stop_check is not None and stop_check():
            break
        cur_n = min(batch_games, num_games - bi * batch_games)
        zero_t = np.zeros(cur_n, dtype=np.float32)
        done = 0
        with tp.CppBatchEnv(
            lib, cur_n, 130, 1200, seed_frac=0.0, seed=seed + bi * 10007,
            start_level=18, fixed_level=False, base_lines=0,
        ) as env:
            while done < cur_n:
                if stop_check is not None and stop_check():
                    break
                total = env.expand()
                if total == 0:
                    break
                offs = env.offsets.copy()
                term = env.terminal[:total]
                cap = env.hit_line_cap[:total]
                v = np.zeros(total, dtype=np.float32)
                ig = np.flatnonzero(term == 0)
                if ig.size:
                    raw = tp.infer_values(
                        model, fe, env.rows[ig], env.piece[ig], env.lines[ig], env.level[ig],
                        130, device, 6144, False, value_mode="next_piece", rem_horizon=230,
                    )
                    v[ig] = np.clip(raw, 0.0, float(model.head.v_max))
                capi = np.flatnonzero((term == 1) & (cap == 1))
                if capi.size:
                    v[capi] = seam_eval.eval_handoffs(
                        env.rows[capi], env.piece[capi], env.lines[capi], 130, l18_unit
                    )
                v[(term == 1) & (cap == 0)] = tp.DEAD_SPAWN_TIEBREAK
                q = env.reward[:total] * np.float32(1.0 / l18_unit) + v
                chosen, _ = env.select_boltzmann(q, zero_t, 0.03, 0.40, top_k=5)

                act = np.flatnonzero(offs[1:] > offs[:-1])
                gidx = offs[act] + chosen[act]
                for j in np.flatnonzero(cap[gidx] == 1):
                    ci = int(gidx[j])
                    ln_after = int(env.lines[ci]) - 130
                    if not (0 <= ln_after <= 3):
                        continue
                    row_b = env.rows[ci].copy()
                    if (int(row_b[0]) & 0x078) != 0:
                        continue
                    key = row_b.tobytes()
                    if int(row_b.max()) < 0x3FF and key not in seen:
                        seen.add(key)
                        out_r.append(row_b)
                        out_l.append(ln_after)
                        out_p.append(int(env.piece[ci]))

                done += env.step(chosen, auto_reset=False)
        print(
            f"[pool l18_handoff] batch {bi + 1}/{n_batches} "
            f"collected={len(out_r):,} elapsed={time.time() - t0:.1f}s",
            flush=True,
        )
    if not out_r:
        return _empty_slice()
    return (
        np.stack(out_r, axis=0).astype(np.uint16),
        np.asarray(out_l, dtype=np.int32),
        np.asarray(out_p, dtype=np.uint8),
    )


def validate_l18_ckpt(
    ck: dict[str, Any],
    ckpt_label: str,
    seam_ckpt_path: Path,
    seam_max_teq: float,
    weights_kind: str,
) -> str:
    """Validates a trained Level 18 0->130 full-game-rem seam-payout checkpoint."""
    if weights_kind not in ("ema", "online"):
        raise ValueError(f"Unsupported --l18-weights-kind={weights_kind!r}")
    checks = [
        ("value_mode", "next_piece"),
        ("start_level", 18),
        ("fixed_level", False),
        ("max_lines", 130),
        ("rem_horizon", 230),
    ]
    for k, exp in checks:
        got = ck.get(k)
        if got != exp:
            raise ValueError(f"L18 checkpoint {ckpt_label} mismatch on {k}: got {got!r}, expected {exp!r}")
    raw_bl = ck.get("base_lines", 0)
    if raw_bl is None or int(raw_bl) != 0:
        raise ValueError(f"L18 checkpoint {ckpt_label} expected base_lines=0, got {raw_bl!r}")
    ck_seam = str(ck.get("seam_ckpt") or "").strip()
    if not ck_seam or Path(ck_seam).expanduser().resolve() != seam_ckpt_path.expanduser().resolve():
        raise ValueError(
            f"L18 checkpoint {ckpt_label} seam_ckpt={ck_seam!r} != --seam-ckpt={str(seam_ckpt_path)!r}"
        )
    skey = "ema_state_dict" if weights_kind == "ema" else "state_dict"
    if skey not in ck:
        raise KeyError(f"L18 checkpoint {ckpt_label} missing {skey!r}")
    num_bins = int(ck["num_bins"])
    exp_vmin, exp_vmax = tp.compute_hlgauss_bounds(
        130, num_bins, start_level=18, fixed_level=False, base_lines=0,
        value_mode="next_piece", seam_max_teq=seam_max_teq,
    )
    tp.validate_hlgauss_edges_match(ck[skey], exp_vmin, exp_vmax, ckpt_label)
    return skey


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_games <= 0:
        raise ValueError(f"--batch-games must be > 0, got {args.batch_games}")
    for fname in ("n_clean_mid", "n_holed_rec", "n_smooth_tall", "warm_l18_games", "capped_l18_games", "l18_games"):
        v = int(getattr(args, fname))
        if v < 0:
            raise ValueError(f"--{fname.replace('_', '-')} must be >= 0, got {v}")
    use_trained_l18 = bool(str(args.l18_ckpt).strip())
    use_legacy_l18 = (args.warm_l18_games > 0) or (args.capped_l18_games > 0)
    if use_trained_l18 and use_legacy_l18:
        raise ValueError(
            "--l18-ckpt is mutually exclusive with --warm-l18-games / --capped-l18-games "
            "(pass --warm-l18-games 0 --capped-l18-games 0)"
        )
    if use_trained_l18:
        if not str(args.seam_ckpt).strip():
            raise ValueError("--l18-ckpt requires --seam-ckpt")
        if args.l18_games <= 0:
            raise ValueError(f"--l18-ckpt requires --l18-games > 0, got {args.l18_games}")
        if not Path(args.l18_ckpt).expanduser().is_file():
            raise FileNotFoundError(f"L18 checkpoint not found: {args.l18_ckpt}")
        if not Path(args.seam_ckpt).expanduser().is_file():
            raise FileNotFoundError(f"Seam checkpoint not found: {args.seam_ckpt}")
    else:
        if str(args.seam_ckpt).strip() or args.l18_games > 0 or args.l18_weights_kind != "ema":
            raise ValueError("--seam-ckpt, --l18-games, and --l18-weights-kind require --l18-ckpt")
    if (args.n_clean_mid + args.n_holed_rec + args.n_smooth_tall + args.warm_l18_games + args.capped_l18_games + args.l18_games) <= 0:
        raise ValueError("At least one slice count or L18 game count must be > 0")
    if not (0 <= int(args.seed) < (1 << 63)):
        raise ValueError(f"--seed must be in [0, 2^63), got {args.seed}")
    if args.n_clean_mid > 0 or args.n_holed_rec > 0:
        for hp_s in (args.harvest_1, args.harvest_2):
            if not Path(hp_s).expanduser().is_file():
                raise FileNotFoundError(f"Harvest input not found: {hp_s}")
    if use_legacy_l18:
        if not Path(args.ckpt).expanduser().is_file():
            raise FileNotFoundError(f"Checkpoint input not found: {args.ckpt}")


def validate_l19_fixed_ckpt(ck: dict[str, Any], ckpt_label: str) -> str:
    """Validates that the L18-rollout teacher checkpoint is rc_m fixed-L19 next_piece 100L."""
    checks = [
        ("model_size", "rc_m"),
        ("value_mode", "next_piece"),
        ("start_level", 19),
        ("fixed_level", True),
        ("max_lines", 100),
        ("num_bins", 160),
    ]
    for k, exp in checks:
        got = ck.get(k)
        if got != exp:
            raise ValueError(f"Checkpoint {ckpt_label} mismatch on {k}: got {got!r}, expected {exp!r}")
    raw_bl = ck.get("base_lines", 0)
    if raw_bl is None or int(raw_bl) != 0:
        raise ValueError(f"Checkpoint {ckpt_label} expected base_lines=0, got {raw_bl!r}")
    if "ema_state_dict" not in ck:
        raise KeyError(f"Checkpoint {ckpt_label} missing 'ema_state_dict'")
    exp_vmin, exp_vmax = tp.compute_hlgauss_bounds(
        100, 160, start_level=19, fixed_level=True, base_lines=0, value_mode="next_piece"
    )
    tp.validate_hlgauss_edges_match(ck["ema_state_dict"], exp_vmin, exp_vmax, ckpt_label)
    return "ema_state_dict"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build probe-disjoint L=0..3 start pool for Progressive L19->29 RL.")
    p.add_argument("--out-path", type=str, required=True)
    p.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT))
    p.add_argument("--harvest-1", type=str, default=str(DEFAULT_H1))
    p.add_argument("--harvest-2", type=str, default=str(DEFAULT_H2))
    p.add_argument("--n-clean-mid", type=int, default=2400)
    p.add_argument("--n-holed-rec", type=int, default=1600)
    p.add_argument("--n-smooth-tall", type=int, default=2200)
    p.add_argument("--warm-l18-games", type=int, default=1500)
    p.add_argument("--capped-l18-games", type=int, default=500)
    p.add_argument("--l18-ckpt", type=str, default="", help="Optional trained Level 18 0->130 checkpoint (mutually exclusive with --warm/capped-l18-games)")
    p.add_argument("--seam-ckpt", type=str, default="", help="Frozen L19->29 seam checkpoint paired with --l18-ckpt")
    p.add_argument("--l18-weights-kind", choices=("ema", "online"), default="ema")
    p.add_argument("--l18-games", type=int, default=0, help="Number of trained L18 games when --l18-ckpt is set")
    p.add_argument("--batch-games", type=int, default=500)
    p.add_argument("--seed", type=int, default=180001)
    p.add_argument("--handoff-cache", type=str, default="", help="Optional cache .npz path for L18 handoffs")
    p.add_argument("--overwrite", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    validate_args(args)
    out_path = Path(args.out_path).expanduser().resolve()
    if out_path.is_dir():
        raise IsADirectoryError(f"--out-path is an existing directory: {out_path}")
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists (pass --overwrite): {out_path}")

    stop_signum = 0

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_signum
        stop_signum = signum
        signal.signal(signum, signal.SIG_DFL)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    forbidden = build_forbidden_probe_set()

    # 1 & 3. Harvest slices
    h_paths = [Path(args.harvest_1).expanduser().resolve(), Path(args.harvest_2).expanduser().resolve()]
    s1, s3 = sample_harvest_slices(h_paths, args.n_clean_mid, args.n_holed_rec, forbidden, rng)
    print(f"[pool] Sampled harvest slices: clean_mid={s1[0].shape[0]:,}, holed_rec={s3[0].shape[0]:,}", flush=True)

    # 2. Real L18 handoff boards (with optional atomic cache persistence so rollouts are never lost)
    existing_keys = {r.tobytes() for r in s1[0]} | {r.tobytes() for r in s3[0]}
    cache_path = (
        Path(args.handoff_cache).expanduser().resolve()
        if str(args.handoff_cache).strip()
        else out_path.with_name(f"{out_path.stem}_handoffs_cache.npz")
    )
    use_trained_l18 = bool(str(args.l18_ckpt).strip())
    expected_cache_prov = json.dumps({
        "l18_source": "trained_l18" if use_trained_l18 else "legacy_l19_dayone",
        "l18_ckpt": str(Path(args.l18_ckpt).expanduser().resolve()) if use_trained_l18 else str(Path(args.ckpt).expanduser().resolve()),
        "seam_ckpt": str(Path(args.seam_ckpt).expanduser().resolve()) if use_trained_l18 else "",
        "l18_weights_kind": args.l18_weights_kind if use_trained_l18 else "ema",
        "l18_games": int(args.l18_games),
        "warm_l18_games": int(args.warm_l18_games),
        "capped_l18_games": int(args.capped_l18_games),
        "batch_games": int(args.batch_games),
        "seed": int(args.seed),
    }, sort_keys=True)
    if cache_path == out_path:
        raise ValueError(f"--handoff-cache ({cache_path}) cannot equal --out-path")
    if use_trained_l18 or args.warm_l18_games > 0 or args.capped_l18_games > 0:
        loaded_cache = False
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as zc:
                got_prov = str(zc["provenance_json"].item()) if "provenance_json" in zc else ""
                if got_prov == expected_cache_prov:
                    cr = tp.checked_int_array(zc["rows"], np.uint16, "cache.rows")
                    cl = tp.checked_int_array(zc["lines"], np.int32, "cache.lines")
                    cp = tp.checked_int_array(zc["prev_piece"], np.uint8, "cache.prev_piece")
                    seen_c = set(forbidden) | set(existing_keys)
                    keep_c: list[int] = []
                    for i in range(cr.shape[0]):
                        kb = cr[i].tobytes()
                        if (int(cr[i, 0]) & 0x078) == 0 and int(cr[i].max()) < 0x3FF and kb not in seen_c:
                            seen_c.add(kb)
                            keep_c.append(i)
                    s2 = (cr[keep_c], cl[keep_c], cp[keep_c]) if keep_c else _empty_slice()
                    loaded_cache = True
                    print(f"[pool] Loaded {s2[0].shape[0]:,} cached L18 handoffs from {cache_path}", flush=True)
                else:
                    print(f"[pool] Ignoring stale/unverified handoff cache {cache_path} (provenance mismatch)", flush=True)
        if not loaded_cache:
            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            lib = tp.load_env_lib()
            fe = tp.BoardFeatureExtractor().to(device)
            if use_trained_l18:
                l18_p = Path(args.l18_ckpt).expanduser().resolve()
                seam_p = Path(args.seam_ckpt).expanduser().resolve()
                seam_eval = tp.SeamPayoutEvaluator(seam_p, fe, device, max_batch=6144, use_bf16=False)
                seam_eval.validate_caller_max_lines(130)
                seam_max_teq = seam_eval.seam_max_teq_in_units(float(tp.score_unit_for_level(18)))
                ck = torch.load(l18_p, map_location="cpu", weights_only=False)
                sd_key = validate_l18_ckpt(ck, str(l18_p), seam_p, seam_max_teq, args.l18_weights_kind)
                model = tp.build_tabula_rasa_model(
                    str(ck["model_size"]), 130, int(ck["num_bins"]),
                    start_level=18, fixed_level=False, base_lines=0,
                    value_mode="next_piece", seam_max_teq=seam_max_teq,
                ).to(device)
                model.load_state_dict(ck[sd_key], strict=True)
                model.eval()
                s2 = capture_trained_l18_handoffs(
                    lib, model, seam_eval, fe, device,
                    num_games=args.l18_games,
                    batch_games=args.batch_games,
                    seed=args.seed,
                    forbidden=forbidden | existing_keys,
                    stop_check=lambda: stop_signum != 0,
                )
            else:
                model = tp.build_tabula_rasa_model(
                    "rc_m", 100, 160, start_level=19, fixed_level=True, base_lines=0, value_mode="next_piece"
                ).to(device)
                ck = torch.load(Path(args.ckpt).expanduser().resolve(), map_location="cpu", weights_only=False)
                sd_key = validate_l19_fixed_ckpt(ck, args.ckpt)
                model.load_state_dict(ck[sd_key], strict=True)
                model.eval()
                s2 = capture_l18_handoffs(
                    lib, model, fe, device,
                    warm_games=args.warm_l18_games,
                    capped_games=args.capped_l18_games,
                    batch_games=args.batch_games,
                    seed=args.seed,
                    forbidden=forbidden | existing_keys,
                    stop_check=lambda: stop_signum != 0,
                )
            if stop_signum != 0:
                raise SystemExit(128 + stop_signum)
            # Persist expensive L18 handoff capture immediately before downstream synthesis/checks
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_c = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
            try:
                with tmp_c.open("wb") as f:
                    np.savez(
                        f,
                        rows=s2[0],
                        lines=s2[1],
                        prev_piece=s2[2],
                        provenance_json=np.asarray(expected_cache_prov),
                    )
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_c, cache_path)
            finally:
                if tmp_c.exists():
                    tmp_c.unlink(missing_ok=True)
            print(f"[pool] Persisted L18 handoff cache ({s2[0].shape[0]:,} boards) -> {cache_path}", flush=True)
        existing_keys |= {r.tobytes() for r in s2[0]}
    else:
        s2 = _empty_slice()

    # 4. Smooth tall clean stacks (probe-disjoint)
    s4 = synthesize_smooth_tall_clean(args.n_smooth_tall, forbidden, existing_keys, rng)

    rows = np.concatenate([s1[0], s2[0], s3[0], s4[0]], axis=0).astype(np.uint16)
    lines = np.concatenate([s1[1], s2[1], s3[1], s4[1]], axis=0).astype(np.int32)
    prev_piece = np.concatenate([s1[2], s2[2], s3[2], s4[2]], axis=0).astype(np.uint8)
    slice_id = np.concatenate([
        np.full(s1[0].shape[0], 0, dtype=np.uint8),
        np.full(s2[0].shape[0], 1, dtype=np.uint8),
        np.full(s3[0].shape[0], 2, dtype=np.uint8),
        np.full(s4[0].shape[0], 3, dtype=np.uint8),
    ], axis=0)
    if rows.shape[0] == 0:
        raise RuntimeError("Start pool ended up empty (0 boards collected)")

    perm = rng.permutation(rows.shape[0])
    rows, lines, prev_piece, slice_id = rows[perm], lines[perm], prev_piece[perm], slice_id[perm]

    # Explicit invariant checks (always run, even under python -O)
    if int(rows.max()) >= 0x3FF:
        raise RuntimeError("Pool contains invalid or full row mask (>= 0x3FF)")
    if int(lines.min()) < 0 or int(lines.max()) > 3:
        raise RuntimeError(f"Pool lines out of [0, 3]: [{int(lines.min())}, {int(lines.max())}]")
    if not bool(np.all((prev_piece < 7) | (prev_piece == 0xFF))):
        raise RuntimeError("Pool contains invalid prev_piece outside 0..6 or 255")
    uniq_keys = {rows[i].tobytes() for i in range(rows.shape[0])}
    if len(uniq_keys) != rows.shape[0]:
        raise RuntimeError(f"Pool contains duplicate boards: {rows.shape[0]} vs {len(uniq_keys)} unique")
    if uniq_keys & forbidden:
        raise RuntimeError("Pool contains forbidden canonical OOD/flat probe board!")
    # Exact even cell-count parity is guaranteed on synthetic zero-hole boards (slice 3).
    # Real gameplay boards (slices 0..2) can legitimately have odd visible cell count for the
    # remainder of a game after any earlier top-row piece clip above row 0.
    mh, ho, lh = board_metrics(rows)
    bits_count = np.unpackbits(rows.view(np.uint8), axis=1).sum(axis=1)
    if bool(np.any(((bits_count & 1) != 0) & (slice_id == 3))):
        raise RuntimeError("Pool contains synthetic board with odd cell count (violates NES parity)")
    if stop_signum != 0:
        raise SystemExit(128 + stop_signum)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as f:
            np.savez(f, rows=rows, lines=lines, prev_piece=prev_piece, slice_id=slice_id)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    n_tot = int(rows.shape[0])
    meta: dict[str, Any] = {
        "out_path": str(out_path),
        "l18_source": "trained_l18" if use_trained_l18 else "legacy_l19_dayone",
        "l18_ckpt": str(Path(args.l18_ckpt).expanduser().resolve()) if use_trained_l18 else "",
        "seam_ckpt": str(Path(args.seam_ckpt).expanduser().resolve()) if use_trained_l18 else "",
        "total_boards": n_tot,
        "slices": {
            "clean_mid": int((slice_id == 0).sum()),
            "l18_handoff": int((slice_id == 1).sum()),
            "holed_rec": int((slice_id == 2).sum()),
            "smooth_tall": int((slice_id == 3).sum()),
        },
        "slice_pct": {
            "clean_mid": round(100.0 * float((slice_id == 0).mean()), 1),
            "l18_handoff": round(100.0 * float((slice_id == 1).mean()), 1),
            "holed_rec": round(100.0 * float((slice_id == 2).mean()), 1),
            "smooth_tall": round(100.0 * float((slice_id == 3).mean()), 1),
        },
        "lines_hist": [int((lines == k).sum()) for k in range(4)],
        "max_h_mean": round(float(mh.mean()), 2),
        "max_h_ge7_pct": round(100.0 * float((mh >= 7).mean()), 1),
        "left_h_ge6_pct": round(100.0 * float((lh >= 6).mean()), 1),
        "holes_gt0_pct": round(100.0 * float((ho > 0).mean()), 1),
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    tp.atomic_json_save(meta, out_path.with_suffix(".meta.json"))
    print(f"[pool] Saved {out_path} ({n_tot:,} boards) in {meta['elapsed_sec']:.1f}s", flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
