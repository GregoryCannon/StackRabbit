#!/usr/bin/env python3
"""Unit tests for experimental/tabula_rasa_pilot/build_reachability_pool.py."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_reachability_pool as brp  # noqa: E402
import train_pilot as tp  # noqa: E402


def test_reachability_pool_das_and_invariants() -> None:
    rows, lines, prev_p, das, meta = brp.generate_reachability_pool(
        400, 230, stationary=False, include_das=True, low_das_frac=0.60, seed=42
    )
    assert rows.shape == (400, tp.BOARD_ROWS) and rows.dtype == np.uint16
    assert lines.shape == (400,) and int(lines.min()) >= 0 and int(lines.max()) < 230
    assert prev_p.shape == (400,) and int(prev_p.max()) < tp.NUM_PIECES
    assert das is not None and das.shape == (400,) and int(das.min()) >= 0 and int(das.max()) <= tp.DAS_MAX_CHARGE
    assert 0.45 <= float((das <= 14).mean()) <= 0.75
    assert int(rows.max()) < 0x3FF
    assert bool(np.all(rows[:, 0] == 0))
    assert bool(np.all((rows[:, 1] & brp.CENTER_SPAWN_MASK) == 0))

    # Every column 0..9 should be chosen roughly uniformly for reachability towers.
    hits = np.asarray(meta["tower_col_hits"], dtype=np.int64)
    assert int(hits.min()) > 0 and float(hits.max()) / float(hits.min()) < 2.5, f"Biased col hits: {hits}"
    assert meta["h_15_19_pct"] > 20.0 and meta["h_lt_10_pct"] > 15.0 and meta["h_19_pct"] > 0.0

    # Confirm hole count stays within the documented 0..3 range (no accidental vertical holes in towers).
    bits = ((rows[:, :, None] >> np.arange(9, -1, -1, dtype=np.uint16)[None, None, :]) & 1) != 0
    seen_above = np.logical_or.accumulate(bits, axis=1)
    hole_cnts = ((~bits) & seen_above).sum(axis=(1, 2))
    assert int(hole_cnts.max()) <= 3, f"Unexpected >3 holes: max={int(hole_cnts.max())}"

    forbidden = brp.build_forbidden_reach_probes()
    assert len({r.tobytes() for r in rows}) == 400
    for i in range(400):
        assert rows[i].tobytes() not in forbidden

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "reach_u230.npz"
        brp.save_pool_atomic(out_p, rows, lines, prev_p, das, meta)
        lr, ll, lp, ld = tp.load_and_validate_start_pool_das(out_p, 230, stationary=False)
        assert np.array_equal(lr, rows) and np.array_equal(ll, lines) and np.array_equal(lp, prev_p)
        assert ld is not None and np.array_equal(ld, das)


def test_reachability_pool_stationary_no_das_and_validation() -> None:
    rows, lines, prev_p, das, meta = brp.generate_reachability_pool(
        200, 0, stationary=True, include_das=False, seed=77
    )
    assert das is None and np.all(lines == 0) and meta["n_low_clean"] == 0 and meta["h_lt_10_pct"] == 0.0
    for bad_call in (
        lambda: brp.generate_reachability_pool(0, 230),
        lambda: brp.generate_reachability_pool(10, 0, stationary=False),
        lambda: brp.generate_reachability_pool(10, 230, stationary=True),
        lambda: brp.generate_reachability_pool(10, 230, include_das=True, low_das_frac=1.5),
    ):
        try:
            bad_call()
            raise AssertionError("Expected ValueError")
        except ValueError:
            pass


if __name__ == "__main__":
    test_reachability_pool_das_and_invariants()
    test_reachability_pool_stationary_no_das_and_validation()
    print("test_reachability_pool PASSED")
