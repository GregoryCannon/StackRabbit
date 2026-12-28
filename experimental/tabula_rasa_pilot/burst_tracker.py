"""Shared 3-style organic burst scheduler for OOD height and recovery calibration.

Provides a single canonical implementation across 1-ply RL (`run_multi_arm.py`),
OOD anchor harvesting (`harvest_ood_anchor.py`), 2-ply distillation
(`harvest_2ply_7head.py`), unified 230L / MCTS harvesting (`harvest_unified_230l.py`),
and synthetic pool generation (`build_l29_cross_gravity_pool.py`).

Styles:
  0 (Clean Up-Stack): uniform among min-hole, zero-line-clear placements; stops early at target_h.
  1 (Clean Height-Push): random from top-3 highest-max_h, min-hole, zero-clear placements; stops early at target_h.
  2 (Uniform-Random): uniform across all non-terminal legal placements.
"""

from __future__ import annotations

import math

import numpy as np

import train_pilot as tp

COL_SHIFTS_U16 = np.arange(tp.BOARD_WIDTH - 1, -1, -1, dtype=np.uint16)

STYLE_CLEAN_UPSTACK = 0
STYLE_CLEAN_HEIGHT = 1
STYLE_UNIFORM_RANDOM = 2


def _validate_range(name: str, bounds: tuple[int, int]) -> tuple[int, int]:
    lo, hi = int(bounds[0]), int(bounds[1])
    if lo < 0 or hi <= lo:
        raise ValueError(f"{name} must be (lo, hi) with 0 <= lo < hi, got {bounds!r}")
    return (lo, hi)


def pick_burst_move_for_slot(
    env: tp.CppBatchEnv,
    gi: int,
    style: int,
    rng: np.random.Generator,
    *,
    target_h: int = 20,
    min_candidates: int = 1,
) -> tuple[int, bool]:
    """Selects a LOCAL legal burst move index for slot `gi`.

    Returns `(pick, end_burst)`:
      - `(-1, False)` if the slot has fewer than `min_candidates` legal moves.
      - `(-1, True)` if all legal moves are terminal (caller ends burst cleanly without
        stamping `BURST_REGRET_SENTINEL` so genuine deaths are not shielded away).
      - `(pick, hit_target_h)` for a valid non-terminal move index in `[0, cnt - 1]`.
    """
    st = int(env.offsets[gi])
    en = int(env.offsets[gi + 1])
    cnt = en - st
    if cnt < int(min_candidates):
        return -1, False
    term_sub = env.terminal[st:en]
    pool = np.flatnonzero(term_sub == 0)
    if pool.size == 0:
        return -1, True

    sty = int(style)
    if sty == STYLE_UNIFORM_RANDOM:
        return int(pool[int(rng.integers(0, pool.size))]), False
    if sty not in (STYLE_CLEAN_UPSTACK, STYLE_CLEAN_HEIGHT):
        raise ValueError(f"Unknown organic burst style: {sty!r} (expected 0, 1, or 2)")

    r_sub = env.rows[st + pool]
    any_nz = r_sub != 0
    mh = np.where(any_nz.any(axis=1), tp.BOARD_ROWS - np.argmax(any_nz, axis=1), 0)
    bits = ((r_sub[:, :, None] >> COL_SHIFTS_U16[None, None, :]) & np.uint16(1)) != 0
    seen_above = np.logical_or.accumulate(bits, axis=1)
    holes = ((~bits) & seen_above).sum(axis=(1, 2))
    sub_idx = np.flatnonzero(holes == holes.min())
    noclear = env.reward[st + pool[sub_idx]] == 0.0
    if bool(np.any(noclear)):
        sub_idx = sub_idx[noclear]
    if sty == STYLE_CLEAN_UPSTACK:
        chosen_sub = int(sub_idx[int(rng.integers(0, sub_idx.size))])
    else:
        # Break height ties uniformly at random so left/right orientation is not biased.
        keys = mh[sub_idx].astype(np.float64) + rng.uniform(0.0, 1e-3, size=sub_idx.size)
        top_k = min(3, sub_idx.size)
        top_ord = np.argsort(-keys)[:top_k]
        chosen_sub = int(sub_idx[int(top_ord[int(rng.integers(0, top_k))])])
    pick = int(pool[chosen_sub])
    hit_target = int(mh[chosen_sub]) >= int(target_h)
    return pick, hit_target


def pick_3style_burst_moves(
    env: tp.CppBatchEnv,
    in_burst: np.ndarray,
    burst_style: np.ndarray,
    burst_target_h: np.ndarray,
    burst_ends: np.ndarray,
    step_num: np.ndarray,
    rng: np.random.Generator,
    *,
    min_candidates: int = 2,
) -> np.ndarray:
    """Stateless 3-style organic burst move picker returning LOCAL indices (or -1).

    Mutates `burst_ends` in-place when early-stopping at `burst_target_h` or when all
    legal moves are terminal.
    """
    out = np.full(env.num_games, -1, dtype=np.int32)
    for g in np.flatnonzero(in_burst):
        gi = int(g)
        pick, end_now = pick_burst_move_for_slot(
            env,
            gi,
            int(burst_style[gi]),
            rng,
            target_h=int(burst_target_h[gi]),
            min_candidates=min_candidates,
        )
        if pick < 0:
            if end_now:
                burst_ends[gi] = int(step_num[gi])
            continue
        out[gi] = np.int32(pick)
        if end_now:
            burst_ends[gi] = int(step_num[gi]) + 1
    return out


class OrganicBurstTracker:
    """Per-slot organic 3-style burst scheduler for probe-agnostic tall/OOD exploration.

    In RL (`run_multi_arm.py`), pass `regret` to `apply_overrides` so every burst move
    emits `BURST_REGRET_SENTINEL` and Retrace(lambda) cuts the trace at the burst boundary
    (shielding clean pre-burst play). In distillation/harvesting, pass `regret=None`
    or call `pick_moves` to select burst moves without sentinel stamping.
    """

    def __init__(
        self,
        num_games: int,
        max_lines: int,
        max_pieces: int,
        burst_game_frac: float,
        burst_max_start: int,
        clean_frac: float,
        height_frac: float,
        rng: np.random.Generator,
        early_frac: float = 0.50,
        *,
        min_start: int = 2,
        clean_len_range: tuple[int, int] = (8, 19),
        height_len_range: tuple[int, int] = (6, 17),
        random_len_range: tuple[int, int] = (3, 8),
        clean_target_h_range: tuple[int, int] = (14, 19),
        height_target_h_range: tuple[int, int] = (15, 19),
    ) -> None:
        self.num_games = int(num_games)
        self.burst_game_frac = float(burst_game_frac)
        self.clean_frac = float(clean_frac)
        self.height_frac = float(height_frac)
        self.early_frac = float(early_frac)
        self.min_start = int(min_start)
        if not (math.isfinite(self.burst_game_frac) and 0.0 <= self.burst_game_frac <= 1.0):
            raise ValueError(f"burst_game_frac must be in [0, 1], got {burst_game_frac!r}")
        if not (
            math.isfinite(self.clean_frac)
            and math.isfinite(self.height_frac)
            and 0.0 <= self.clean_frac <= 1.0
            and 0.0 <= self.height_frac <= 1.0
            and self.clean_frac + self.height_frac <= 1.0 + 1e-9
        ):
            raise ValueError(
                f"Invalid 3-style fractions clean_frac={clean_frac!r}, height_frac={height_frac!r}"
            )
        if not (math.isfinite(self.early_frac) and 0.0 <= self.early_frac <= 1.0):
            raise ValueError(f"early_frac must be in [0, 1], got {early_frac!r}")
        if self.min_start < 0:
            raise ValueError(f"min_start must be >= 0, got {min_start!r}")

        self.clean_len_range = _validate_range("clean_len_range", clean_len_range)
        self.height_len_range = _validate_range("height_len_range", height_len_range)
        self.random_len_range = _validate_range("random_len_range", random_len_range)
        self.clean_target_h_range = _validate_range("clean_target_h_range", clean_target_h_range)
        self.height_target_h_range = _validate_range("height_target_h_range", height_target_h_range)

        raw_hi = int(burst_max_start) if int(burst_max_start) > 0 else max(60, int(round(max_lines * 2.2)))
        floor_hi = max(self.min_start + 2, 4)
        self.max_start = max(floor_hi, min(raw_hi, max(floor_hi, int(max_pieces) - 20)))
        self.rng = rng

        self.start = np.full(self.num_games, -1, dtype=np.int32)
        self.end = np.full(self.num_games, -1, dtype=np.int32)
        self.style = np.zeros(self.num_games, dtype=np.int8)
        self.target_h = np.full(self.num_games, 20, dtype=np.int32)
        self.burst_moves_total = 0
        self.burst_episodes_triggered = 0
        self._ep_triggered = np.zeros(self.num_games, dtype=np.bool_)
        self.reset_all()

    def reset_slot(self, g: int) -> None:
        self._ep_triggered[g] = False
        if self.burst_game_frac <= 0.0 or float(self.rng.random()) >= self.burst_game_frac:
            self.start[g] = -1
            self.end[g] = -1
            return
        u_style = float(self.rng.random())
        if u_style < self.clean_frac:
            st = STYLE_CLEAN_UPSTACK
            b_len = int(self.rng.integers(self.clean_len_range[0], self.clean_len_range[1]))
            tgt_h = int(self.rng.integers(self.clean_target_h_range[0], self.clean_target_h_range[1]))
        elif u_style < self.clean_frac + self.height_frac:
            st = STYLE_CLEAN_HEIGHT
            b_len = int(self.rng.integers(self.height_len_range[0], self.height_len_range[1]))
            tgt_h = int(self.rng.integers(self.height_target_h_range[0], self.height_target_h_range[1]))
        else:
            st = STYLE_UNIFORM_RANDOM
            b_len = int(self.rng.integers(self.random_len_range[0], self.random_len_range[1]))
            tgt_h = 20
        early_hi = min(50, self.max_start)
        if self.early_frac > 0.0 and float(self.rng.random()) < self.early_frac and early_hi > self.min_start:
            b_start = int(self.rng.integers(self.min_start, early_hi + 1))
        else:
            b_start = int(self.rng.integers(self.min_start, self.max_start + 1))
        self.start[g] = b_start
        self.end[g] = b_start + b_len
        self.style[g] = st
        self.target_h[g] = tgt_h

    def reset_all(self) -> None:
        for g in range(self.num_games):
            self.reset_slot(g)

    def in_burst_mask(self, ep_len: np.ndarray) -> np.ndarray:
        if self.burst_game_frac <= 0.0:
            return np.zeros(self.num_games, dtype=bool)
        return (self.start >= 0) & (ep_len >= self.start) & (ep_len < self.end)

    def pick_moves(self, env: tp.CppBatchEnv, ep_len: np.ndarray, *, min_candidates: int = 1) -> np.ndarray:
        """Selects LOCAL burst move indices (or -1 if not bursting / skipped) without mutating `chosen`."""
        if self.burst_game_frac <= 0.0:
            return np.full(self.num_games, -1, dtype=np.int32)
        in_burst = (self.start >= 0) & (ep_len >= self.start) & (ep_len < self.end)
        out = np.full(self.num_games, -1, dtype=np.int32)
        if not bool(in_burst.any()):
            return out
        for g in np.flatnonzero(in_burst):
            gi = int(g)
            pick, end_now = pick_burst_move_for_slot(
                env,
                gi,
                int(self.style[gi]),
                self.rng,
                target_h=int(self.target_h[gi]),
                min_candidates=min_candidates,
            )
            if pick < 0:
                if end_now:
                    self.end[gi] = int(ep_len[gi])
                continue
            out[gi] = np.int32(pick)
            if end_now:
                self.end[gi] = int(ep_len[gi]) + 1
            self.burst_moves_total += 1
            if not self._ep_triggered[gi]:
                self._ep_triggered[gi] = True
                self.burst_episodes_triggered += 1
        return out

    def apply_overrides(
        self,
        env: tp.CppBatchEnv,
        ep_len: np.ndarray,
        chosen: np.ndarray,
        regret: np.ndarray | None = None,
    ) -> int:
        if self.burst_game_frac <= 0.0:
            return 0
        picked = self.pick_moves(env, ep_len, min_candidates=1)
        mask = picked >= 0
        if not bool(mask.any()):
            return 0
        chosen[mask] = picked[mask]
        if regret is not None:
            regret[mask] = np.float32(tp.BURST_REGRET_SENTINEL)
        return int(mask.sum())
