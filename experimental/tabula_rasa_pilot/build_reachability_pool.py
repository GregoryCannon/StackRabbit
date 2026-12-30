#!/usr/bin/env python3
"""Domain-agnostic physics-native reachability start-pool generator.

Generates strictly probe-disjoint `(rows, lines, prev_piece[, das])` boards for
`run_multi_arm.py --start-pool-npz` so the live C++ engine itself determines
where pieces stop being able to reach or clear columns across heights and levels
with zero human "spire = bad" bias and zero cross-domain dead labels.

Composition:
  - Reachability boards (100% without `--include-das`, 75% with `--include-das`):
      * Base height 0..7 (30% sparse 0..2, 70% irregular 2..7 with random well 0..9).
      * 1 or 2 columns chosen uniformly at random across ALL columns 0..9.
      * Each chosen column stacked uniformly to H in 10..19 (center spawn cols 3..6
        capped at H=18 so spawn rows 0..1 stay playable and the engine observes the turn).
      * Optional 0..3 small holes on 30% of boards so stacks vary beyond solid pillars.
  - Low/mid clean boards (25% when `--include-das` is set):
      * Base height 0..9 with random well 0..9 (0..2 holes on 20% of boards) so
        non-board controller state (e.g., low DAS) is also exercised on low stacks.
  - Zero full rows (0x3FF), zero spawn-row center blockers (rows 0..1, cols 3..6),
    and strictly disjoint from canonical flat/3h6/spire probes and single-col spires
    over any flat clean base.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_l18_ood_pool as l18p  # noqa: E402
import train_pilot as tp  # noqa: E402

SPAWN_CENTER_COLS = (3, 4, 5, 6)
CENTER_SPAWN_MASK = np.uint16(sum(1 << (9 - c) for c in SPAWN_CENTER_COLS))
ALL_COLS = np.arange(tp.BOARD_WIDTH, dtype=np.int32)


def build_forbidden_reach_probes() -> set[bytes]:
    """Canonical flat/3h6/spH18 probes plus all single-col spires over any flat well base."""
    forbidden = set(l18p.build_forbidden_probe_bytes())
    # Exclude every single-column spire (c in 0..9, top H in 10..19) over any clean flat base (h in 0..10, well in 0..9).
    for w in range(tp.BOARD_WIDTH):
        full_w = np.uint16(0x3FF ^ (1 << (9 - w)))
        for base_h in range(0, 11):
            base = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
            if base_h > 0:
                base[tp.BOARD_ROWS - base_h :] = full_w
            for c in range(tp.BOARD_WIDTH):
                bit = np.uint16(1 << (9 - c))
                for spire_h in range(max(10, base_h + 1), tp.BOARD_ROWS + 1):
                    b = base.copy()
                    b[tp.BOARD_ROWS - spire_h :] |= bit
                    forbidden.add(b.tobytes())
    return forbidden


def _apply_col_heights(col_h: np.ndarray) -> np.ndarray:
    b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
    for c in range(tp.BOARD_WIDTH):
        h_c = int(col_h[c])
        if h_c > 0:
            b[tp.BOARD_ROWS - h_c : tp.BOARD_ROWS] |= np.uint16(1 << (9 - c))
    return b


def _clear_full_rows(b: np.ndarray, well: int) -> None:
    full_rows = np.flatnonzero(b == np.uint16(0x3FF))
    if full_rows.size > 0:
        b[full_rows] &= np.uint16(0x3FF ^ (1 << (9 - well)))


def _add_holes(b: np.ndarray, col_h: np.ndarray, max_holes: int, rng: np.random.Generator) -> None:
    n_holes = int(rng.integers(1, max_holes + 1))
    for _ in range(n_holes):
        c = int(rng.integers(0, tp.BOARD_WIDTH))
        if int(col_h[c]) >= 2:
            r = int(rng.integers(tp.BOARD_ROWS - int(col_h[c]) + 1, tp.BOARD_ROWS))
            b[r] &= np.uint16(0x3FF ^ (1 << (9 - c)))


def _sample_das(n: int, low_das_frac: float, rng: np.random.Generator) -> np.ndarray:
    out = np.empty(n, dtype=np.uint8)
    is_low = rng.random(n) < low_das_frac
    n_low = int(is_low.sum())
    n_hi = n - n_low
    if n_low > 0:
        out[is_low] = rng.integers(0, 15, size=n_low, dtype=np.uint8)
    if n_hi > 0:
        out[~is_low] = rng.integers(15, tp.DAS_MAX_CHARGE + 1, size=n_hi, dtype=np.uint8)
    return out


def generate_reachability_pool(
    num_boards: int,
    max_lines: int,
    *,
    stationary: bool = False,
    include_das: bool = False,
    low_das_frac: float = 0.60,
    seed: int = 20261229,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
    if num_boards <= 0:
        raise ValueError(f"num_boards must be > 0, got {num_boards}")
    if stationary and max_lines != 0:
        raise ValueError(f"stationary=True requires max_lines=0, got {max_lines}")
    if (not stationary) and max_lines <= 0:
        raise ValueError(f"stationary=False requires max_lines > 0, got {max_lines}")
    if not (0.0 <= low_das_frac <= 1.0):
        raise ValueError(f"low_das_frac must be in [0, 1], got {low_das_frac}")

    t0 = time.time()
    rng = np.random.default_rng(seed)
    forbidden = build_forbidden_reach_probes()
    seen = set(forbidden)

    n_low_clean = (num_boards // 4) if include_das else 0
    n_reach = num_boards - n_low_clean

    rows_list: list[np.ndarray] = []
    # Slice A: Unbiased reachability boards (uniform 1-2 columns in 0..9, H in 10..19).
    col_hits = np.zeros(tp.BOARD_WIDTH, dtype=np.int64)
    attempts = 0
    max_attempts = max(5000, n_reach * 25)
    while len(rows_list) < n_reach and attempts < max_attempts:
        attempts += 1
        n_towers = 1 if rng.random() < 0.50 else 2
        chosen_cols = rng.choice(ALL_COLS, size=n_towers, replace=False)
        chosen_set = {int(c) for c in chosen_cols}
        well_cands = [c for c in range(tp.BOARD_WIDTH) if c not in chosen_set]
        well = int(well_cands[int(rng.integers(0, len(well_cands)))])
        if rng.random() < 0.30:
            col_h = rng.integers(0, 3, size=tp.BOARD_WIDTH, dtype=np.int32)
        else:
            base_h = int(rng.integers(2, 8))
            col_h = np.clip(base_h + rng.integers(-2, 3, size=tp.BOARD_WIDTH), 0, 9).astype(np.int32)
        col_h[well] = int(rng.integers(0, max(1, min(3, int(col_h[well]) + 1))))
        for c_raw in chosen_cols:
            c = int(c_raw)
            h_max = 18 if c in SPAWN_CENTER_COLS else 19
            col_h[c] = int(rng.integers(10, h_max + 1))

        b = _apply_col_heights(col_h)
        if rng.random() < 0.30:
            _add_holes(b, col_h, max_holes=3, rng=rng)
        _clear_full_rows(b, well)

        # Row 0 (H=20) is always clear by construction; confirm center spawn rows 0..1 stay clear.
        if int(b[0]) != 0 or int(b[1] & CENTER_SPAWN_MASK) != 0 or int(b.max()) >= 0x3FF:
            continue
        key = b.tobytes()
        if key in seen:
            continue
        seen.add(key)
        rows_list.append(b)
        for c_raw in chosen_cols:
            col_hits[int(c_raw)] += 1
    if len(rows_list) < n_reach:
        raise RuntimeError(f"Reachability slice underfilled: {len(rows_list)} < {n_reach}")

    # Slice B: Low/mid clean boards for non-board state (DAS) diversification on low stacks.
    attempts = 0
    max_att_low = max(2000, n_low_clean * 25)
    while len(rows_list) < num_boards and attempts < max_att_low:
        attempts += 1
        well = int(rng.integers(0, tp.BOARD_WIDTH))
        base_h = int(rng.integers(0, 10))
        if base_h == 0:
            col_h = rng.integers(0, 3, size=tp.BOARD_WIDTH, dtype=np.int32)
        else:
            col_h = np.clip(base_h + rng.integers(-2, 3, size=tp.BOARD_WIDTH), 0, 9).astype(np.int32)
        col_h[well] = 0 if rng.random() < 0.6 else int(rng.integers(0, max(1, min(3, int(col_h[well]) + 1))))
        b = _apply_col_heights(col_h)
        if rng.random() < 0.20:
            _add_holes(b, col_h, max_holes=2, rng=rng)
        _clear_full_rows(b, well)
        if int(b.max()) >= 0x3FF or int(b[0]) != 0 or int(b[1] & CENTER_SPAWN_MASK) != 0:
            continue
        key = b.tobytes()
        if key in seen:
            continue
        seen.add(key)
        rows_list.append(b)
    if len(rows_list) < num_boards:
        raise RuntimeError(f"Low/mid DAS slice underfilled: {len(rows_list)} < {n_low_clean}")

    rows = np.stack(rows_list, axis=0).astype(np.uint16)
    lines = (
        np.zeros(num_boards, dtype=np.int32)
        if stationary
        else rng.integers(0, max_lines, size=num_boards, dtype=np.int32)
    )
    prev_piece = rng.integers(0, tp.NUM_PIECES, size=num_boards, dtype=np.uint8)
    das = _sample_das(num_boards, low_das_frac, rng) if include_das else None

    perm = rng.permutation(num_boards)
    rows = rows[perm]
    lines = lines[perm]
    prev_piece = prev_piece[perm]
    if das is not None:
        das = das[perm]

    if int(rows.max()) >= 0x3FF:
        raise RuntimeError("Generated pool contains invalid/full row mask")
    if not bool(np.all(rows[:, 0] == 0)) or not bool(np.all((rows[:, 1] & CENTER_SPAWN_MASK) == 0)):
        raise RuntimeError("Generated pool contains occupied spawn cell")
    for i in range(num_boards):
        if rows[i].tobytes() in forbidden:
            raise RuntimeError(f"Probe collision detected at index {i}")

    any_nz = rows != 0
    heights = np.where(any_nz.any(axis=1), tp.BOARD_ROWS - np.argmax(any_nz, axis=1), 0)
    meta: dict[str, Any] = {
        "total_boards": int(num_boards),
        "n_reach": int(n_reach),
        "n_low_clean": int(n_low_clean),
        "max_lines": int(max_lines),
        "stationary": bool(stationary),
        "include_das": bool(include_das),
        "low_das_frac_target": float(low_das_frac) if include_das else None,
        "low_das_le14_pct": round(100.0 * float((das <= 14).mean()), 1) if das is not None else None,
        "h_lt_10_pct": round(100.0 * float((heights < 10).mean()), 1),
        "h_10_14_pct": round(100.0 * float(((heights >= 10) & (heights <= 14)).mean()), 1),
        "h_15_19_pct": round(100.0 * float((heights >= 15).mean()), 1),
        "h_19_pct": round(100.0 * float((heights == 19).mean()), 1),
        "tower_col_hits": [int(x) for x in col_hits],
        "seed": int(seed),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return rows, lines, prev_piece, das, meta


def save_pool_atomic(
    out_path: Path,
    rows: np.ndarray,
    lines: np.ndarray,
    prev_piece: np.ndarray,
    das: np.ndarray | None,
    meta: dict[str, Any],
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    payload: dict[str, np.ndarray] = {"rows": rows, "lines": lines, "prev_piece": prev_piece}
    if das is not None:
        payload["das"] = das
    try:
        with tmp_npz.open("wb") as f:
            np.savez_compressed(f, **payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_npz, out_path)
    finally:
        if tmp_npz.exists():
            tmp_npz.unlink(missing_ok=True)
    tp.atomic_json_save(meta, out_path.with_suffix(".meta.json"))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build domain-agnostic probe-disjoint reachability start pool.")
    p.add_argument("--out-path", type=str, required=True)
    p.add_argument("--num-boards", type=int, default=6000)
    p.add_argument("--max-lines", type=int, default=230)
    p.add_argument("--stationary", action="store_true", help="Emit lines==0 for stationary regimes (requires --max-lines 0)")
    p.add_argument("--include-das", action="store_true", help="Emit diversified das uint8 column (0..16) and 25% low/mid clean boards")
    p.add_argument("--low-das-frac", type=float, default=0.60, help="Fraction of boards given low DAS (0..14) when --include-das is set")
    p.add_argument("--seed", type=int, default=20261229)
    p.add_argument("--overwrite", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    out_path = Path(args.out_path).expanduser().resolve()
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing {out_path} (pass --overwrite)")
    rows, lines, prev_piece, das, meta = generate_reachability_pool(
        args.num_boards,
        args.max_lines,
        stationary=bool(args.stationary),
        include_das=bool(args.include_das),
        low_das_frac=float(args.low_das_frac),
        seed=int(args.seed),
    )
    save_pool_atomic(out_path, rows, lines, prev_piece, das, meta)
    # Round-trip validate with the exact loader used by run_multi_arm.py.
    tp.load_and_validate_start_pool_das(out_path, args.max_lines, stationary=bool(args.stationary))
    print(f"[reach_pool] saved {out_path} meta={meta}", flush=True)


if __name__ == "__main__":
    main()
