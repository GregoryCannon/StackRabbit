#!/usr/bin/env python3
"""Unit tests for the shared 3-style OrganicBurstTracker module."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import burst_tracker as bt  # noqa: E402
import train_pilot as tp  # noqa: E402


def test_validation() -> None:
    rng = np.random.default_rng(7)
    bad_calls = [
        dict(burst_game_frac=1.5, clean_frac=0.5, height_frac=0.5),
        dict(burst_game_frac=0.5, clean_frac=0.7, height_frac=0.5),
        dict(burst_game_frac=0.5, clean_frac=-0.1, height_frac=0.5),
        dict(burst_game_frac=0.5, clean_frac=0.5, height_frac=float("nan")),
        dict(burst_game_frac=0.5, clean_frac=0.5, height_frac=0.5, early_frac=1.2),
        dict(burst_game_frac=0.5, clean_frac=0.5, height_frac=0.5, clean_len_range=(10, 10)),
        dict(burst_game_frac=0.5, clean_frac=0.5, height_frac=0.5, clean_target_h_range=(-1, 5)),
    ]
    for kwargs in bad_calls:
        try:
            bt.OrganicBurstTracker(4, 100, 200, burst_max_start=50, rng=rng, **kwargs)
            raise AssertionError(f"Expected ValueError for {kwargs}")
        except ValueError:
            pass


def test_styles_early_stop_and_guards() -> None:
    lib = tp.load_env_lib()
    with tp.CppBatchEnv(lib, 12, 100, 100, seed_frac=0.0, seed=42, start_level=19, fixed_level=True) as env:
        env.expand()
        tracker = bt.OrganicBurstTracker(
            12,
            100,
            100,
            burst_game_frac=1.0,
            burst_max_start=10,
            clean_frac=0.45,
            height_frac=0.35,
            rng=np.random.default_rng(123),
        )
        tracker.start[:] = 0
        tracker.end[:] = 5
        tracker.style[:4] = bt.STYLE_CLEAN_UPSTACK
        tracker.style[4:8] = bt.STYLE_CLEAN_HEIGHT
        tracker.style[8:] = bt.STYLE_UNIFORM_RANDOM
        tracker.target_h[:] = 18
        tracker.target_h[0] = 1  # triggers early stop on first non-empty placement

        chosen = np.zeros(12, dtype=np.int32)
        regret = np.zeros(12, dtype=np.float32)
        n_ovr = tracker.apply_overrides(env, np.zeros(12, dtype=np.int32), chosen, regret)
        assert n_ovr == 12
        assert bool(np.all(regret == tp.BURST_REGRET_SENTINEL))
        assert int(tracker.end[0]) == 1
        assert tracker.burst_moves_total == 12
        assert tracker.burst_episodes_triggered == 12
        for g in range(12):
            cnt = int(env.offsets[g + 1] - env.offsets[g])
            assert 0 <= int(chosen[g]) < cnt

        # regret=None path (distillation / pool builders)
        tracker.start[0] = 0
        tracker.end[0] = 5
        chosen_nr = np.full(12, -1, dtype=np.int32)
        tracker.apply_overrides(env, np.zeros(12, dtype=np.int32), chosen_nr, regret=None)
        assert bool(np.all(chosen_nr >= 0))

        # pick_moves does not mutate chosen and respects early-stop / all-terminal guard
        env.terminal[: int(env.offsets[1])] = 1
        tracker.start[0] = 0
        tracker.end[0] = 5
        picked = tracker.pick_moves(env, np.zeros(12, dtype=np.int32), min_candidates=1)
        assert int(picked[0]) == -1 and int(tracker.end[0]) == 0
        assert bool(np.all(picked[1:] >= 0))

        # All-terminal slot in apply_overrides must NOT stamp BURST_REGRET_SENTINEL
        tracker.start[0] = 0
        tracker.end[0] = 5
        reg_guard = np.zeros(12, dtype=np.float32)
        tracker.apply_overrides(env, np.zeros(12, dtype=np.int32), chosen, reg_guard)
        assert float(reg_guard[0]) == 0.0 and int(tracker.end[0]) == 0

        # pick_3style_burst_moves stateless helper parity
        env.terminal[: int(env.offsets[1])] = 1
        ends = np.full(12, 5, dtype=np.int32)
        tgts = np.full(12, 18, dtype=np.int32)
        tgts[1] = 1
        out_3 = bt.pick_3style_burst_moves(
            env,
            np.ones(12, dtype=bool),
            tracker.style,
            tgts,
            ends,
            np.zeros(12, dtype=np.int32),
            np.random.default_rng(999),
            min_candidates=2,
        )
        assert int(out_3[0]) == -1 and int(ends[0]) == 0
        assert int(out_3[1]) >= 0 and int(ends[1]) == 1
        assert bool(np.all(out_3[1:] >= 0))


def test_custom_ranges_and_distribution() -> None:
    rng = np.random.default_rng(2026)
    tracker = bt.OrganicBurstTracker(
        500,
        100,
        200,
        burst_game_frac=1.0,
        burst_max_start=18,
        clean_frac=0.50,
        height_frac=0.50,
        rng=rng,
        early_frac=0.0,
        min_start=2,
        clean_len_range=(10, 23),
        height_len_range=(10, 23),
        clean_target_h_range=(10, 18),
        height_target_h_range=(10, 18),
    )
    assert bool(np.all((tracker.style == bt.STYLE_CLEAN_UPSTACK) | (tracker.style == bt.STYLE_CLEAN_HEIGHT)))
    assert bool(np.all((tracker.start >= 2) & (tracker.start <= 18)))
    lens = tracker.end - tracker.start
    assert bool(np.all((lens >= 10) & (lens < 23)))
    assert bool(np.all((tracker.target_h >= 10) & (tracker.target_h < 18)))

    # burst_game_frac=0.0 disables all slots
    disabled = bt.OrganicBurstTracker(8, 100, 200, 0.0, 50, 0.5, 0.5, np.random.default_rng(1))
    assert bool(np.all(disabled.start == -1)) and not bool(disabled.in_burst_mask(np.zeros(8, dtype=np.int32)).any())

    # min_start >= 50 with early_frac > 0.0 stays safely within [min_start, max_start]
    late = bt.OrganicBurstTracker(
        64, 200, 400, 1.0, 120, 0.4, 0.4, np.random.default_rng(2), early_frac=1.0, min_start=60
    )
    assert bool(np.all((late.start >= 60) & (late.start <= 120)))


if __name__ == "__main__":
    test_validation()
    test_styles_early_stop_and_guards()
    test_custom_ranges_and_distribution()
    print("test_burst_tracker.py: ALL PASSED")
