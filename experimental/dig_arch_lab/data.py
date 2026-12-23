"""Zero-copy loaders for SRDIGT02 (NNB / NB-0f / NB-RT), SRDIGT03 (FH RT), and SRDIG002."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BOARD_ROWS = 20
BOARD_WIDTH = 10
NUM_PIECES = 7

OUT_OF_TB_MOVE_FLAG_IN_TB = 1 << 0
OUT_OF_TB_MOVE_FLAG_TERMINAL = 1 << 1
OUT_OF_TB_MOVE_FLAG_SUPERVISED = 1 << 2

REWARD_NORM_TETRIS = (0.0, 40.0 / 1200.0, 100.0 / 1200.0, 300.0 / 1200.0, 1.0)
NES_RAW_BASE_POINTS = (0.0, 40.0, 100.0, 300.0, 1200.0)
FH_POINT_UNIT = 36000.0
PER_LINE_STEP_TIEBREAK = 0.9999

# Exact 10 Hz L18 reachability caps from nnue_20row.hpp
V3_L18_LEFT5_CAP = (10, 10, 11, 13, 15, 17, 19, 20, 20, 20)
V3_L18_LEFTL_CAP = (11, 12, 12, 13, 15, 17, 19, 20, 20, 20)
V3_L18_RIGHT4_CAP = (20, 20, 20, 20, 20, 18, 16, 14, 12, 12)
L19_LEFT_CAP_10HZ = (5, 5, 8, 11, 14)
L19_RIGHT_CAP_10HZ = (14, 11, 8, 8)

DECISION_DTYPE = np.dtype(
    [
        ("rows", "<u2", (BOARD_ROWS,)),
        ("moveOffset", "<u4"),
        ("moveCount", "<u2"),
        ("curPiece", "<i1"),
        ("nextPiece", "<i1"),
        ("dasCharge", "<i1"),
        ("crisisTier", "<u1"),
        ("hasRolloutQ", "<u1"),
        ("reserved0", "<u1"),
        ("lines", "<u2"),
        ("reserved1", "<u2"),
        ("sourceGame", "<u4"),
        ("vParentBellman", "<f4"),
    ],
    align=False,
)
assert DECISION_DTYPE.itemsize == 64

MOVE_DTYPE = np.dtype(
    [
        ("afterRows", "<u2", (BOARD_ROWS,)),
        ("linesCleared", "<u1"),
        ("flags", "<u1"),
        ("endingDasBucket", "<u1"),
        ("reserved0", "<u1"),
        ("contBellman", "<f4"),
        ("qBellman", "<f4"),
        ("qRollout", "<f4"),
    ],
    align=False,
)
assert MOVE_DTYPE.itemsize == 56


@dataclass
class SrDigT02Dataset:
    path: str
    num_decisions: int
    total_moves: int
    play_mode: int
    level: int
    rng_mode: int
    discount_mode: int
    input_speed: int
    gamma: float
    harvest_seed: int
    num_das_buckets: int
    # Decision arrays
    dec_move_offset: np.ndarray  # (N,) int64
    dec_move_count: np.ndarray  # (N,) int64
    dec_cur_piece: np.ndarray  # (N,) int64
    dec_next_piece: np.ndarray  # (N,) int64 (-1 for NNB, 0..6 for NB)
    dec_crisis_tier: np.ndarray  # (N,) uint8
    dec_reserved0: np.ndarray  # (N,) uint8 (always 0 in valid SRDIGT03; value-only anchors use moveCount == 1)
    dec_source_game: np.ndarray  # (N,) uint32
    dec_v_parent: np.ndarray  # (N,) float32
    # Move arrays
    mv_after_rows: np.ndarray  # (M, 20) uint16
    mv_lines_cleared: np.ndarray  # (M,) uint8
    mv_flags: np.ndarray  # (M,) uint8
    mv_ending_das_bucket: np.ndarray  # (M,) uint8
    mv_cont_bellman: np.ndarray  # (M,) float32
    mv_q_bellman: np.ndarray  # (M,) float32
    mv_q_rollout: np.ndarray  # (M,) float32
    # Precomputed per-move decision index & discount helpers
    mv_cur_piece: np.ndarray  # (M,) int64
    mv_head_idx: np.ndarray  # (M,) int64 (nextP*K + kb for NB RT, else curPiece)
    mv_reward: np.ndarray  # (M,) float32
    mv_disc: np.ndarray  # (M,) float32


def load_srdigt02(path: str | Path) -> SrDigT02Dataset:
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < 88:
        raise ValueError(f"File too small for SRDIGT02 header: {p}")
    magic = raw[:8]
    if magic != b"SRDIGT02":
        raise ValueError(f"Expected SRDIGT02 magic, got {magic!r} in {p}")
    hdr = struct.unpack_from("<13IB3xdQ2I", raw, 8)
    (
        version,
        num_dec,
        total_moves,
        play_mode,
        level,
        rng_mode,
        discount_mode,
        _rt_frames,
        _num_das_buckets,
        _move_flags,
        _dpad_gap,
        _rot_gap,
        _quicktap,
        input_speed,
        gamma,
        harvest_seed,
        _rollout_h,
        _rollout_n,
    ) = hdr
    assert version == 2, f"Unexpected version {version}"

    dec_end = 88 + num_dec * 64
    mv_end = dec_end + total_moves * 56
    if len(raw) != mv_end:
        raise ValueError(f"Size mismatch in {p}: expected {mv_end}, got {len(raw)}")

    decs = np.frombuffer(raw, dtype=DECISION_DTYPE, count=num_dec, offset=88).copy()
    moves = np.frombuffer(raw, dtype=MOVE_DTYPE, count=total_moves, offset=dec_end).copy()

    dec_move_offset = decs["moveOffset"].astype(np.int64)
    dec_move_count = decs["moveCount"].astype(np.int64)
    dec_cur_piece = decs["curPiece"].astype(np.int64)
    dec_next_piece = decs["nextPiece"].astype(np.int64)

    # Validate contiguity, bounds, and finiteness so grouped indexing & gathers are exact
    if num_dec == 0 or total_moves == 0:
        raise ValueError(f"Empty SRDIGT02 dataset: {p} (dec={num_dec}, moves={total_moves})")
    if np.any(dec_move_count <= 0) or int(dec_move_count.sum()) != int(total_moves):
        raise ValueError(f"Invalid moveCount sum/zero in {p}")
    expected_offsets = np.cumsum(np.concatenate(([0], dec_move_count[:-1])))
    if not np.array_equal(dec_move_offset, expected_offsets):
        raise ValueError(f"Non-contiguous moveOffset layout in {p}")
    if np.any((dec_cur_piece < 0) | (dec_cur_piece >= NUM_PIECES)):
        raise ValueError(f"Invalid curPiece out of [0, 6] in {p}")

    mv_cur_piece = np.repeat(dec_cur_piece, dec_move_count)
    mv_ending_das = moves["endingDasBucket"].copy()
    if play_mode == 0:
        if np.any((dec_next_piece < 0) | (dec_next_piece >= NUM_PIECES)):
            raise ValueError(f"Invalid nextPiece out of [0, 6] in {p}")
        mv_next_piece = np.repeat(dec_next_piece, dec_move_count)
        if _num_das_buckets >= 2:
            if np.any(mv_ending_das >= _num_das_buckets):
                raise ValueError(f"Invalid endingDasBucket >= {_num_das_buckets} in {p}")
            mv_head_idx = mv_next_piece * int(_num_das_buckets) + mv_ending_das.astype(np.int64)
        else:
            mv_head_idx = mv_next_piece.copy()
    else:
        mv_head_idx = mv_cur_piece.copy()
    if not (
        np.all(np.isfinite(moves["contBellman"]))
        and np.all(np.isfinite(moves["qBellman"]))
        and np.all(np.isfinite(decs["vParentBellman"]))
    ):
        raise ValueError(f"Non-finite Bellman targets in {p}")
    lc = moves["linesCleared"].astype(np.int64)
    rew_lut = np.array(REWARD_NORM_TETRIS, dtype=np.float32)
    if discount_mode == 1:  # PerLine
        disc_lut = np.array(
            [PER_LINE_STEP_TIEBREAK * (gamma**k) for k in range(5)], dtype=np.float32
        )
    else:
        disc_lut = np.full(5, gamma, dtype=np.float32)

    return SrDigT02Dataset(
        path=str(p),
        num_decisions=num_dec,
        total_moves=total_moves,
        play_mode=play_mode,
        level=level,
        rng_mode=rng_mode,
        discount_mode=discount_mode,
        input_speed=input_speed,
        gamma=gamma,
        harvest_seed=harvest_seed,
        num_das_buckets=int(_num_das_buckets),
        dec_move_offset=dec_move_offset,
        dec_move_count=dec_move_count,
        dec_cur_piece=dec_cur_piece,
        dec_next_piece=dec_next_piece,
        dec_crisis_tier=decs["crisisTier"].copy(),
        dec_reserved0=decs["reserved0"].copy(),
        dec_source_game=decs["sourceGame"].copy(),
        dec_v_parent=decs["vParentBellman"].copy(),
        mv_after_rows=moves["afterRows"].copy(),
        mv_lines_cleared=moves["linesCleared"].copy(),
        mv_flags=moves["flags"].copy(),
        mv_ending_das_bucket=mv_ending_das,
        mv_cont_bellman=moves["contBellman"].copy(),
        mv_q_bellman=moves["qBellman"].copy(),
        mv_q_rollout=moves["qRollout"].copy(),
        mv_cur_piece=mv_cur_piece,
        mv_head_idx=mv_head_idx,
        mv_reward=rew_lut[lc],
        mv_disc=disc_lut[lc],
    )


def concat_srdigt02(datasets: list[SrDigT02Dataset]) -> SrDigT02Dataset:
    """Concatenates multiple regime-matched SRDIGT02 datasets in memory."""
    if not datasets:
        raise ValueError("concat_srdigt02 requires at least one dataset")
    if len(datasets) == 1:
        return datasets[0]
    base = datasets[0]
    for ds in datasets[1:]:
        if (
            ds.play_mode,
            ds.level,
            ds.rng_mode,
            ds.discount_mode,
            ds.input_speed,
            ds.num_das_buckets,
        ) != (
            base.play_mode,
            base.level,
            base.rng_mode,
            base.discount_mode,
            base.input_speed,
            base.num_das_buckets,
        ) or abs(ds.gamma - base.gamma) > 1e-9:
            raise ValueError(f"Regime mismatch concatenating {ds.path} with {base.path}")
    dec_counts = np.concatenate([d.dec_move_count for d in datasets])
    dec_offsets = np.cumsum(np.concatenate(([0], dec_counts[:-1])))
    return SrDigT02Dataset(
        path=",".join(d.path for d in datasets),
        num_decisions=int(sum(d.num_decisions for d in datasets)),
        total_moves=int(sum(d.total_moves for d in datasets)),
        play_mode=base.play_mode,
        level=base.level,
        rng_mode=base.rng_mode,
        discount_mode=base.discount_mode,
        input_speed=base.input_speed,
        gamma=base.gamma,
        harvest_seed=base.harvest_seed,
        num_das_buckets=base.num_das_buckets,
        dec_move_offset=dec_offsets,
        dec_move_count=dec_counts,
        dec_cur_piece=np.concatenate([d.dec_cur_piece for d in datasets]),
        dec_next_piece=np.concatenate([d.dec_next_piece for d in datasets]),
        dec_crisis_tier=np.concatenate([d.dec_crisis_tier for d in datasets]),
        dec_reserved0=np.concatenate([d.dec_reserved0 for d in datasets]),
        dec_source_game=np.concatenate([d.dec_source_game for d in datasets]),
        dec_v_parent=np.concatenate([d.dec_v_parent for d in datasets]),
        mv_after_rows=np.concatenate([d.mv_after_rows for d in datasets], axis=0),
        mv_lines_cleared=np.concatenate([d.mv_lines_cleared for d in datasets]),
        mv_flags=np.concatenate([d.mv_flags for d in datasets]),
        mv_ending_das_bucket=np.concatenate([d.mv_ending_das_bucket for d in datasets]),
        mv_cont_bellman=np.concatenate([d.mv_cont_bellman for d in datasets]),
        mv_q_bellman=np.concatenate([d.mv_q_bellman for d in datasets]),
        mv_q_rollout=np.concatenate([d.mv_q_rollout for d in datasets]),
        mv_cur_piece=np.concatenate([d.mv_cur_piece for d in datasets]),
        mv_head_idx=np.concatenate([d.mv_head_idx for d in datasets]),
        mv_reward=np.concatenate([d.mv_reward for d in datasets]),
        mv_disc=np.concatenate([d.mv_disc for d in datasets]),
    )


def fh_reward_at_lines_18_start_vec(lines: np.ndarray, lc: np.ndarray) -> np.ndarray:
    """Vectorized exact NES 18-start raw points for clearing `lc` lines starting from `lines`."""
    lines_i = lines.astype(np.int64)
    lc_i = lc.astype(np.int64)
    new_lines = lines_i + lc_i
    lv_after = np.where(new_lines < 130, 18, 18 + (new_lines - 120) // 10)
    base_lut = np.array(NES_RAW_BASE_POINTS, dtype=np.float64)
    raw = np.where((lc_i > 0) & (lc_i <= 4), base_lut[np.clip(lc_i, 0, 4)] * (lv_after + 1), 0.0)
    return raw.astype(np.float32)


@dataclass
class SrDigT03Dataset:
    path: str
    num_decisions: int
    total_moves: int
    play_mode: int
    level: int
    rng_mode: int
    num_das_buckets: int
    rt_frames: int
    min_lines: int
    max_lines: int
    terminal_lines: int
    harvest_seed: int
    # Decision arrays
    dec_move_offset: np.ndarray  # (N,) int64
    dec_move_count: np.ndarray  # (N,) int64
    dec_cur_piece: np.ndarray  # (N,) int64
    dec_next_piece: np.ndarray  # (N,) int64
    dec_lines: np.ndarray  # (N,) int32
    dec_crisis_tier: np.ndarray  # (N,) uint8
    dec_reserved0: np.ndarray  # (N,) uint8 (always 0 in valid SRDIGT03; value-only anchors use moveCount == 1)
    dec_source_game: np.ndarray  # (N,) uint32
    dec_v_parent: np.ndarray  # (N,) float32 (in FH_POINT_UNIT units)
    # Move arrays (scaled by 1 / FH_POINT_UNIT = 1 / 36000.0)
    mv_after_rows: np.ndarray  # (M, 20) uint16
    mv_lines_cleared: np.ndarray  # (M,) uint8
    mv_flags: np.ndarray  # (M,) uint8
    mv_ending_das_bucket: np.ndarray  # (M,) int64
    mv_cont_bellman: np.ndarray  # (M,) float32 (in FH_POINT_UNIT units)
    mv_q_bellman: np.ndarray  # (M,) float32 (in FH_POINT_UNIT units)
    mv_q_rollout: np.ndarray  # (M,) float32 (in FH_POINT_UNIT units)
    # Precomputed per-move helpers
    mv_next_piece: np.ndarray  # (M,) int64
    mv_head_idx: np.ndarray  # (M,) int64 = next_piece * K + ending_das_bucket
    mv_next_lines: np.ndarray  # (M,) int32 = dec_lines + lines_cleared
    mv_reward: np.ndarray  # (M,) float32 (in FH_POINT_UNIT units)


def load_srdigt03(path: str | Path, point_unit: float = FH_POINT_UNIT) -> SrDigT03Dataset:
    """Loads a 104-byte-header SRDIGT03 finite-horizon dataset, scaling raw NES points by 1/point_unit."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < 104:
        raise ValueError(f"File too small for SRDIGT03 header: {p}")
    magic = raw[:8]
    if magic != b"SRDIGT03":
        raise ValueError(f"Expected SRDIGT03 magic, got {magic!r} in {p}")
    hdr = struct.unpack_from("<13IB3xdQ2I4I", raw, 8)
    (
        version,
        num_dec,
        total_moves,
        play_mode,
        level,
        rng_mode,
        _discount_mode,
        rt_frames,
        num_das_buckets,
        _move_flags,
        _dpad_gap,
        _rot_gap,
        _quicktap,
        _input_speed,
        _gamma,
        harvest_seed,
        _rollout_h,
        _rollout_n,
        min_lines,
        max_lines,
        terminal_lines,
        reserved1,
    ) = hdr
    if version != 3:
        raise ValueError(f"Unexpected SRDIGT03 version {version} in {p}")
    if reserved1 != 0:
        raise ValueError(f"Unexpected SRDIGT03 reserved1={reserved1} in {p}")
    if num_das_buckets != 2:
        raise ValueError(f"Expected K=2 DAS buckets, got {num_das_buckets} in {p}")
    if not np.isfinite(point_unit) or point_unit <= 0.0:
        raise ValueError(f"Invalid point_unit={point_unit}")

    dec_end = 104 + num_dec * 64
    mv_end = dec_end + total_moves * 56
    if len(raw) != mv_end:
        raise ValueError(f"Size mismatch in {p}: expected {mv_end}, got {len(raw)}")

    decs = np.frombuffer(raw, dtype=DECISION_DTYPE, count=num_dec, offset=104).copy()
    moves = np.frombuffer(raw, dtype=MOVE_DTYPE, count=total_moves, offset=dec_end).copy()

    dec_move_offset = decs["moveOffset"].astype(np.int64)
    dec_move_count = decs["moveCount"].astype(np.int64)
    dec_cur_piece = decs["curPiece"].astype(np.int64)
    dec_next_piece = decs["nextPiece"].astype(np.int64)
    dec_lines = decs["lines"].astype(np.int32)

    if num_dec > 0:
        if not np.all(dec_move_count > 0):
            raise ValueError(f"Zero moveCount decision in {p}")
        if int(dec_move_count.sum()) != int(total_moves):
            raise ValueError(
                f"Sum of dec_move_count ({int(dec_move_count.sum())}) != total_moves ({total_moves}) in {p}"
            )
        expected_offsets = np.cumsum(np.concatenate(([0], dec_move_count[:-1])))
        if not np.array_equal(dec_move_offset, expected_offsets):
            raise ValueError(f"Non-contiguous moveOffset layout in {p}")
        if np.any((dec_next_piece < 0) | (dec_next_piece >= 7)):
            raise ValueError(f"Out-of-range dec_next_piece in {p}")
    elif total_moves != 0:
        raise ValueError(f"0 decisions with {total_moves} moves in {p}")

    mv_next_piece = np.repeat(dec_next_piece, dec_move_count)
    mv_dec_lines = np.repeat(dec_lines, dec_move_count)
    mv_lc = moves["linesCleared"].copy()
    mv_next_lines = (mv_dec_lines + mv_lc.astype(np.int32)).astype(np.int32)
    mv_das_bkt = moves["endingDasBucket"].astype(np.int64)
    if total_moves > 0 and np.any((mv_das_bkt < 0) | (mv_das_bkt >= int(num_das_buckets))):
        raise ValueError(f"Out-of-range endingDasBucket in {p}")
    mv_head_idx = mv_next_piece * int(num_das_buckets) + mv_das_bkt

    inv_unit = np.float32(1.0 / float(point_unit))
    mv_reward = fh_reward_at_lines_18_start_vec(mv_dec_lines, mv_lc) * inv_unit

    dec_v_parent = (decs["vParentBellman"] * inv_unit).astype(np.float32)
    mv_cont_bellman = (moves["contBellman"] * inv_unit).astype(np.float32)
    mv_q_bellman = (moves["qBellman"] * inv_unit).astype(np.float32)
    mv_q_rollout = (moves["qRollout"] * inv_unit).astype(np.float32)
    if not (
        np.all(np.isfinite(dec_v_parent))
        and np.all(np.isfinite(mv_cont_bellman))
        and np.all(np.isfinite(mv_q_bellman))
        and np.all(np.isfinite(mv_q_rollout))
    ):
        raise ValueError(f"Non-finite float targets in {p}")

    # Strictly exclude horizon-terminal (nl >= terminal_lines) moves from NN value supervision,
    # preserving any nl < terminal_lines spawn-collision top-outs if supervised by a Bellman file.
    mv_flags = moves["flags"].copy()
    is_horizon_term = mv_next_lines >= int(terminal_lines)
    mv_flags = np.where(is_horizon_term, mv_flags | np.uint8(OUT_OF_TB_MOVE_FLAG_TERMINAL), mv_flags)
    mv_flags = np.where(
        is_horizon_term,
        mv_flags & np.uint8(~OUT_OF_TB_MOVE_FLAG_SUPERVISED & 0xFF),
        mv_flags,
    )

    return SrDigT03Dataset(
        path=str(p),
        num_decisions=int(num_dec),
        total_moves=int(total_moves),
        play_mode=int(play_mode),
        level=int(level),
        rng_mode=int(rng_mode),
        num_das_buckets=int(num_das_buckets),
        rt_frames=int(rt_frames),
        min_lines=int(min_lines),
        max_lines=int(max_lines),
        terminal_lines=int(terminal_lines),
        harvest_seed=int(harvest_seed),
        dec_move_offset=dec_move_offset,
        dec_move_count=dec_move_count,
        dec_cur_piece=dec_cur_piece,
        dec_next_piece=dec_next_piece,
        dec_lines=dec_lines,
        dec_crisis_tier=decs["crisisTier"].copy(),
        dec_reserved0=decs["reserved0"].copy(),
        dec_source_game=decs["sourceGame"].copy(),
        dec_v_parent=dec_v_parent,
        mv_after_rows=moves["afterRows"].copy(),
        mv_lines_cleared=mv_lc,
        mv_flags=mv_flags,
        mv_ending_das_bucket=mv_das_bkt,
        mv_cont_bellman=mv_cont_bellman,
        mv_q_bellman=mv_q_bellman,
        mv_q_rollout=mv_q_rollout,
        mv_next_piece=mv_next_piece,
        mv_head_idx=mv_head_idx,
        mv_next_lines=mv_next_lines,
        mv_reward=mv_reward,
    )


def concat_srdigt03(datasets: list[SrDigT03Dataset]) -> SrDigT03Dataset:
    """Concatenates multiple regime-matched SRDIGT03 datasets in memory."""
    if not datasets:
        raise ValueError("concat_srdigt03 requires at least one dataset")
    if len(datasets) == 1:
        return datasets[0]
    base = datasets[0]
    for ds in datasets[1:]:
        if (
            ds.play_mode,
            ds.level,
            ds.rng_mode,
            ds.num_das_buckets,
            ds.rt_frames,
            ds.terminal_lines,
        ) != (
            base.play_mode,
            base.level,
            base.rng_mode,
            base.num_das_buckets,
            base.rt_frames,
            base.terminal_lines,
        ):
            raise ValueError(f"SRDIGT03 regime mismatch concatenating {ds.path} with {base.path}")
    dec_counts = np.concatenate([d.dec_move_count for d in datasets])
    if len(dec_counts) > 0:
        dec_offsets = np.cumsum(np.concatenate(([0], dec_counts[:-1])))
    else:
        dec_offsets = np.zeros((0,), dtype=np.int64)
    return SrDigT03Dataset(
        path=",".join(d.path for d in datasets),
        num_decisions=int(sum(d.num_decisions for d in datasets)),
        total_moves=int(sum(d.total_moves for d in datasets)),
        play_mode=base.play_mode,
        level=base.level,
        rng_mode=base.rng_mode,
        num_das_buckets=base.num_das_buckets,
        rt_frames=base.rt_frames,
        min_lines=min(d.min_lines for d in datasets),
        max_lines=max(d.max_lines for d in datasets),
        terminal_lines=base.terminal_lines,
        harvest_seed=base.harvest_seed,
        dec_move_offset=dec_offsets,
        dec_move_count=dec_counts,
        dec_cur_piece=np.concatenate([d.dec_cur_piece for d in datasets]),
        dec_next_piece=np.concatenate([d.dec_next_piece for d in datasets]),
        dec_lines=np.concatenate([d.dec_lines for d in datasets]),
        dec_crisis_tier=np.concatenate([d.dec_crisis_tier for d in datasets]),
        dec_reserved0=np.concatenate([d.dec_reserved0 for d in datasets]),
        dec_source_game=np.concatenate([d.dec_source_game for d in datasets]),
        dec_v_parent=np.concatenate([d.dec_v_parent for d in datasets]),
        mv_after_rows=np.concatenate([d.mv_after_rows for d in datasets], axis=0),
        mv_lines_cleared=np.concatenate([d.mv_lines_cleared for d in datasets]),
        mv_flags=np.concatenate([d.mv_flags for d in datasets]),
        mv_ending_das_bucket=np.concatenate([d.mv_ending_das_bucket for d in datasets]),
        mv_cont_bellman=np.concatenate([d.mv_cont_bellman for d in datasets]),
        mv_q_bellman=np.concatenate([d.mv_q_bellman for d in datasets]),
        mv_q_rollout=np.concatenate([d.mv_q_rollout for d in datasets]),
        mv_next_piece=np.concatenate([d.mv_next_piece for d in datasets]),
        mv_head_idx=np.concatenate([d.mv_head_idx for d in datasets]),
        mv_next_lines=np.concatenate([d.mv_next_lines for d in datasets]),
        mv_reward=np.concatenate([d.mv_reward for d in datasets]),
    )


@dataclass
class SrCtb001Dataset:
    num_boards: int
    level: int
    max_holes: int
    rows: np.ndarray       # (N, 20) uint16
    vals: np.ndarray       # (N, 7) float32
    max_h: np.ndarray      # (N,) uint8
    num_holes: np.ndarray  # (N,) uint8


_CLEAN_TB_DTYPE = np.dtype(
    [
        ("rows", "<u2", (20,)),
        ("vals", "<f4", (7,)),
        ("max_h", "u1"),
        ("num_holes", "u1"),
        ("reserved", "<u2"),
    ],
    align=False,
)
assert _CLEAN_TB_DTYPE.itemsize == 72


def load_srctb001(path: str | Path) -> SrCtb001Dataset:
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < 24 or raw[:8] != b"SRCTB001":
        raise ValueError(f"Invalid SRCTB001 header in {p}")
    num_boards, level, max_holes = struct.unpack_from("<QII", raw, 8)
    expected = 24 + num_boards * 72
    if len(raw) != expected:
        raise ValueError(f"Size mismatch in {p}: got {len(raw)}, expected {expected}")
    arr = np.frombuffer(raw, dtype=_CLEAN_TB_DTYPE, count=num_boards, offset=24)
    return SrCtb001Dataset(
        num_boards=int(num_boards),
        level=int(level),
        max_holes=int(max_holes),
        rows=arr["rows"].copy(),
        vals=arr["vals"].copy(),
        max_h=arr["max_h"].copy(),
        num_holes=arr["num_holes"].copy(),
    )


@dataclass
class LoadedTinyDasNet:
    magic: str
    feature_version: int
    in_dim: int
    h1: int
    h2: int
    out_dim: int
    rng_mode: int
    level: int
    input_speed: int
    w1: np.ndarray  # (in_dim, h1)
    b1: np.ndarray  # (h1,)
    w2: np.ndarray  # (h1, h2)
    b2: np.ndarray  # (h2,)
    w3: np.ndarray  # (out_dim, h2)
    b3: np.ndarray  # (out_dim,)


def load_tinydasnet(path: str | Path) -> LoadedTinyDasNet:
    raw = Path(path).read_bytes()
    magic = raw[:8].decode("ascii")
    fv, in_dim, h1, h2, out_dim, rng_mode, level, input_speed, reserved = struct.unpack_from(
        "<5I4B", raw, 8
    )
    assert reserved == 0
    params = np.frombuffer(raw, dtype="<f4", offset=32).copy()
    off = 0
    w1 = params[off : off + in_dim * h1].reshape(in_dim, h1)
    off += in_dim * h1
    b1 = params[off : off + h1]
    off += h1
    w2 = params[off : off + h1 * h2].reshape(h1, h2)
    off += h1 * h2
    b2 = params[off : off + h2]
    off += h2
    w3 = params[off : off + out_dim * h2].reshape(out_dim, h2)
    off += out_dim * h2
    b3 = params[off : off + out_dim]
    off += out_dim
    assert off == params.size, f"Param count mismatch: {off} vs {params.size}"
    return LoadedTinyDasNet(
        magic=magic,
        feature_version=fv,
        in_dim=in_dim,
        h1=h1,
        h2=h2,
        out_dim=out_dim,
        rng_mode=rng_mode,
        level=level,
        input_speed=input_speed,
        w1=w1,
        b1=b1,
        w2=w2,
        b2=b2,
        w3=w3,
        b3=b3,
    )


class BoardFeatureExtractor(torch.nn.Module):
    """GPU/MPS-native exact feature extractor from raw (B, 20) 10-bit row masks.

    Produces:
      - spatial planes (B, 12, 20, 10)
      - exact fv3 vector (B, 335) matching nnue_20row.hpp (L18 10 Hz)
      - hole/surface-anchored local window (B, 4, 8, 10) for NNUE++
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("bit_shifts", torch.arange(9, -1, -1, dtype=torch.int32).view(1, 1, 10))
        self.register_buffer("row_heights", torch.arange(20, 0, -1, dtype=torch.float32).view(1, 20, 1))
        self.register_buffer("row_indices", torch.arange(20, dtype=torch.float32).view(1, 20, 1))
        self.register_buffer(
            "coord_row",
            (torch.arange(20, dtype=torch.float32) / 19.0).view(1, 1, 20, 1).expand(1, 1, 20, 10).clone(),
        )
        self.register_buffer(
            "coord_col",
            (torch.arange(10, dtype=torch.float32) / 9.0).view(1, 1, 1, 10).expand(1, 1, 20, 10).clone(),
        )
        self.register_buffer("l18_left5_cap", torch.tensor(V3_L18_LEFT5_CAP, dtype=torch.float32).view(1, 10))
        self.register_buffer("l18_leftl_cap", torch.tensor(V3_L18_LEFTL_CAP, dtype=torch.float32).view(1, 10))
        self.register_buffer("l18_right4_cap", torch.tensor(V3_L18_RIGHT4_CAP, dtype=torch.float32).view(1, 10))
        tight_cap = [min(a, b, c) for a, b, c in zip(V3_L18_LEFT5_CAP, V3_L18_LEFTL_CAP, V3_L18_RIGHT4_CAP)]
        self.register_buffer("l18_tight_cap", torch.tensor(tight_cap, dtype=torch.float32).view(1, 1, 10))
        self.register_buffer("l19_left_cap", torch.tensor(L19_LEFT_CAP_10HZ, dtype=torch.float32).view(1, 5))
        self.register_buffer("l19_right_cap", torch.tensor(L19_RIGHT_CAP_10HZ, dtype=torch.float32).view(1, 4))
        self.register_buffer("win_offsets", torch.arange(-3, 5, dtype=torch.long).view(1, 8))
        r_idx = torch.arange(20, dtype=torch.int32).view(1, 20, 1)
        c_idx = torch.arange(10, dtype=torch.int32).view(1, 1, 10)
        self.register_buffer("checker", ((r_idx + c_idx) & 1).to(torch.float32))

    @torch.no_grad()
    def _base_masks(self, rows_i32: torch.Tensor) -> dict[str, torch.Tensor]:
        # rows_i32: (B, 20) int32
        filled = ((rows_i32.unsqueeze(-1) >> self.bit_shifts) & 1).to(torch.float32)  # (B, 20, 10)
        empty = 1.0 - filled

        # covered[r] = OR_{j < r} filled[j]
        cov_incl = torch.cummax(filled, dim=1).values
        covered = F.pad(cov_incl[:, :-1, :], (0, 0, 1, 0))  # (B, 20, 10)

        holes = empty * covered
        sky_open = empty * (1.0 - covered)
        adj_sky = (
            (F.pad(sky_open[:, :, :-1], (1, 0)) + F.pad(sky_open[:, :, 1:], (0, 1))) > 0.5
        ).to(torch.float32)
        open_overhang = holes * adj_sky
        true_hole = holes * (1.0 - adj_sky)

        # below_true_hole[r] = OR_{j > r} true_hole[j]
        th_rev = torch.flip(true_hole, dims=(1,))
        bth_incl = torch.flip(torch.cummax(th_rev, dim=1).values, dims=(1,))
        below_true_hole = F.pad(bth_incl[:, 1:, :], (0, 0, 0, 1))
        burial_cell = filled * below_true_hole

        heights = (filled * self.row_heights).max(dim=1).values  # (B, 10)
        return {
            "filled": filled,
            "empty": empty,
            "covered": covered,
            "holes": holes,
            "sky_open": sky_open,
            "open_overhang": open_overhang,
            "true_hole": true_hole,
            "burial_cell": burial_cell,
            "heights": heights,
        }

    @torch.no_grad()
    def extract_spatial_planes(
        self, rows_i32: torch.Tensor, m: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Returns (B, 12, 20, 10) float32 tensor."""
        if m is None:
            m = self._base_masks(rows_i32)
        filled = m["filled"]
        empty = m["empty"]
        B = filled.shape[0]

        row_fill_frac = (filled.sum(dim=2, keepdim=True) * 0.1).expand(B, 20, 10)
        is_burial_row = (m["burial_cell"].sum(dim=2, keepdim=True) > 0.5).to(torch.float32)
        row_missing_on_burial = empty * is_burial_row
        hole_cap = filled * F.pad(empty[:, 1:, :], (0, 0, 0, 1))
        col_height_norm = (m["heights"].unsqueeze(1) * (1.0 / 20.0)).expand(B, 20, 10)
        l18_excess = ((m["heights"].unsqueeze(1) - self.l18_tight_cap) * 0.1).clamp(-1.0, 1.0).expand(B, 20, 10)

        planes = torch.stack(
            [
                filled,
                m["true_hole"],
                m["open_overhang"],
                m["burial_cell"],
                m["sky_open"],
                row_fill_frac,
                row_missing_on_burial,
                hole_cap,
                col_height_norm,
                self.coord_row.squeeze(1).expand(B, 20, 10),
                self.coord_col.squeeze(1).expand(B, 20, 10),
                l18_excess,
            ],
            dim=1,
        )
        return planes

    @torch.no_grad()
    def extract_spatial_planes_v2(
        self, rows_i32: torch.Tensor, m: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Returns (B, 16, 20, 10) float32 tensor: 12 base planes + 4 Tetris dig geometry planes."""
        if m is None:
            m = self._base_masks(rows_i32)
        base12 = self.extract_spatial_planes(rows_i32, m=m)
        filled = m["filled"]
        empty = m["empty"]

        # Plane 12: continuous burial depth on true_hole cells (filled cells above each hole / 10)
        filled_above = F.pad(torch.cumsum(filled, dim=1)[:, :-1, :], (0, 0, 1, 0))
        hole_burial_depth = (m["true_hole"] * filled_above * 0.1).clamp(max=1.5)

        # Plane 13: well_cell (sky-open empty cell bounded on both left and right by filled/wall)
        f_pad = F.pad(filled, (1, 1), value=1.0)
        walled_both = f_pad[:, :, :-2] * f_pad[:, :, 2:]
        well_cell = m["sky_open"] * walled_both

        # Plane 14: parity checkerboard on filled cells ((r + c) % 2)
        parity_filled = filled * self.checker

        # Plane 15: tuck_corridor (empty cells horizontally adjacent to open_overhang or sky-open corridor)
        oh = m["open_overhang"]
        adj_oh = ((F.pad(oh[:, :, :-1], (1, 0)) + F.pad(oh[:, :, 1:], (0, 1))) > 0.5).to(torch.float32)
        tuck_corridor = empty * ((oh + adj_oh) > 0.5).to(torch.float32)

        extra4 = torch.stack([hole_burial_depth, well_cell, parity_filled, tuck_corridor], dim=1)
        return torch.cat([base12, extra4], dim=1)

    @torch.no_grad()
    def extract_global_vec(
        self, rows_i32: torch.Tensor, m: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Extracts 43 compact global structural/dig/L18-reachability scalars from fv3."""
        fv3 = self.extract_fv3(rows_i32, m=m)
        # [240..268] (29 v2 globals) + [272] (holeWeight) + [303..308] (6 v3 hole/diag) + [328..334] (7 flat/L18 reach)
        return torch.cat([fv3[:, 240:269], fv3[:, 272:273], fv3[:, 303:309], fv3[:, 328:335]], dim=1)

    @torch.no_grad()
    def extract_planes3(self, rows_i32: torch.Tensor) -> torch.Tensor:
        """Returns (B, 3, 20, 10) pure spatial planes: filled, coord_row, coord_col."""
        filled = ((rows_i32.unsqueeze(-1) >> self.bit_shifts) & 1).to(torch.float32)  # (B, 20, 10)
        B = filled.shape[0]
        return torch.stack(
            [
                filled,
                self.coord_row.squeeze(1).expand(B, 20, 10),
                self.coord_col.squeeze(1).expand(B, 20, 10),
            ],
            dim=1,
        )

    @torch.no_grad()
    def extract_fh_line_context(
        self, next_lines_i32: torch.Tensor, terminal_lines: int = 230
    ) -> torch.Tensor:
        """Returns (B, 5) global line-context token: [(termL - nl)/30.0, one_hot(nl % 4)]."""
        nl_f = next_lines_i32.to(torch.float32)
        rem = ((float(terminal_lines) - nl_f) / 30.0).unsqueeze(1)
        mod4 = torch.remainder(next_lines_i32.to(torch.long), 4)
        onehot = F.one_hot(mod4, num_classes=4).to(torch.float32)
        return torch.cat([rem, onehot], dim=1)

    @torch.no_grad()
    def extract_planes3_and_line(
        self, rows_i32: torch.Tensor, next_lines_i32: torch.Tensor, terminal_lines: int = 230
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.extract_planes3(rows_i32), self.extract_fh_line_context(
            next_lines_i32, terminal_lines=terminal_lines
        )

    @torch.no_grad()
    def extract_planes16_and_glob(self, rows_i32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused single-_base_masks extractor for planes16 + 43-dim global vector."""
        m = self._base_masks(rows_i32)
        return self.extract_spatial_planes_v2(rows_i32, m=m), self.extract_global_vec(rows_i32, m=m)

    @torch.no_grad()
    def extract_anchored_window(self, rows_i32: torch.Tensor) -> torch.Tensor:
        """Returns (B, 4, 8, 10) local window anchored to highest true hole (or surface if clean)."""
        m = self._base_masks(rows_i32)
        filled = m["filled"]
        B = filled.shape[0]
        device = filled.device

        # Highest hole row index (smallest r in 0..19), or surface top row if no holes
        row_has_hole = m["holes"].sum(dim=2) > 0.5  # (B, 20)
        has_any_hole = row_has_hole.any(dim=1)  # (B,)
        # Argmax on bool/float returns first True index (0 if all False)
        first_hole_r = row_has_hole.to(torch.float32).argmax(dim=1)  # (B,)
        max_h = m["heights"].max(dim=1).values.to(torch.long)  # (B,)
        surface_r = (20 - max_h + 2).clamp(3, 15)  # center top of stack in window
        anchor_r = torch.where(has_any_hole, first_hole_r, surface_r).clamp(3, 15)  # (B,)

        idx = (anchor_r.unsqueeze(1) + self.win_offsets).clamp(0, 19)  # (B, 8)
        idx_exp = idx.unsqueeze(1).unsqueeze(-1).expand(B, 4, 8, 10)
        four_ch = torch.stack([filled, m["true_hole"], m["open_overhang"], m["burial_cell"]], dim=1)
        return torch.gather(four_ch, dim=2, index=idx_exp)

    @torch.no_grad()
    def extract_fv3(
        self, rows_i32: torch.Tensor, m: dict[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Exact vectorized PyTorch port of extractNnFeatures20 + extractV3Suffix20 (L18 10 Hz)."""
        if m is None:
            m = self._base_masks(rows_i32)
        filled = m["filled"]
        empty = m["empty"]
        covered = m["covered"]
        holes = m["holes"]
        heights = m["heights"]  # (B, 10)
        B = filled.shape[0]
        device = filled.device

        # [0..199]: raw cells
        cells_flat = filled.reshape(B, 200)

        # [200..209]: heights / 20
        heights_norm = heights * (1.0 / 20.0)

        # [210..219]: colHoles / 10 (clamped at 10)
        col_holes = holes.sum(dim=1)  # (B, 10)
        col_holes_norm = col_holes.clamp(max=10.0) * 0.1

        # [220..239]: row fills / 10
        row_cnt = filled.sum(dim=2)  # (B, 20)
        row_fills_norm = row_cnt * 0.1

        # Row transitions: empty rows above stack contribute 2 (matching C++ padded walls!)
        padded_row = F.pad(filled, (1, 1), value=1.0)  # (B, 20, 12)
        row_trans = (padded_row[:, :, :-1] != padded_row[:, :, 1:]).to(torch.float32).sum(dim=(1, 2))

        # Col transitions: ceiling(0) -> row0 -> ... -> row19 -> floor(1)
        col_with_ceil = F.pad(filled, (0, 0, 1, 0), value=0.0)
        col_with_floor = F.pad(col_with_ceil, (0, 0, 0, 1), value=1.0)
        col_trans = (col_with_floor[:, :-1, :] != col_with_floor[:, 1:, :]).to(torch.float32).sum(dim=(1, 2))

        # filledAboveCol[c] BEFORE row r is cumsum(filled) shifted down by 1
        filled_above = F.pad(torch.cumsum(filled, dim=1)[:, :-1, :], (0, 0, 1, 0))
        buried_depth2plus = (holes * (filled_above >= 1.5).to(torch.float32)).sum(dim=(1, 2))

        # coveredPerCol[c] = filledAboveCol[c] at the LOWEST hole in column c (0 if no hole)
        # Since filled_above is non-decreasing down each column, max(holes * filled_above) gives exact value!
        covered_per_col = (holes * filled_above).max(dim=1).values  # (B, 10)
        covered_mino_count = covered_per_col.sum(dim=1)

        # tuckableHoles: exact C++ check:
        # (c >= 2 && bits[c-2,c-1,c] == 0) || (c <= 7 && bits[c,c+1,c+2] == 0)
        # Note: in C++ ((row >> (9 - c)) & 0x7) checks bits (9-c), (10-c), (11-c) = cols c, c-1, c-2!
        # And ((row >> (7 - c)) & 0x7) checks bits (7-c), (8-c), (9-c) = cols c+2, c+1, c!
        e_pad = F.pad(empty, (2, 2), value=0.0)  # (B, 20, 14)
        left3_empty = e_pad[:, :, 0:10] * e_pad[:, :, 1:11] * e_pad[:, :, 2:12]
        right3_empty = e_pad[:, :, 2:12] * e_pad[:, :, 3:13] * e_pad[:, :, 4:14]
        tuck_mask = ((left3_empty + right3_empty) > 0.5).to(torch.float32)
        tuckable_holes = (holes * tuck_mask).sum(dim=(1, 2))

        total_holes = col_holes.sum(dim=1)
        sealed_holes = total_holes - tuckable_holes
        hole_cols = (col_holes > 0.5).to(torch.float32).sum(dim=1)
        row_has_hole = (holes.sum(dim=2) > 0.5).to(torch.float32)  # (B, 20)
        hole_rows = row_has_hole.sum(dim=1)

        has_hole = (total_holes > 0.5).to(torch.float32)
        # highestHoleRow = smallest r with hole; lowestHoleRow = largest r with hole
        highest_hole_h = (row_has_hole * self.row_heights.squeeze(-1)).max(dim=1).values  # 20 - r
        lowest_hole_r = (row_has_hole * (self.row_indices.squeeze(-1) + 1.0)).max(dim=1).values - 1.0
        lowest_hole_h = torch.where(has_hole > 0.5, 20.0 - lowest_hole_r, torch.zeros_like(lowest_hole_r))

        highest_hole_r = torch.where(has_hole > 0.5, 20.0 - highest_hole_h, torch.full_like(highest_hole_h, -1.0))
        # coverRowMissing: if highestHoleRow > 0: 10 - popcount(rows[highestHoleRow - 1])
        prev_r_idx = (highest_hole_r - 1.0).clamp(min=0.0).to(torch.long)  # (B,)
        prev_row_cnt = row_cnt.gather(1, prev_r_idx.unsqueeze(1)).squeeze(1)
        cover_row_missing = torch.where(highest_hole_r > 0.5, 10.0 - prev_row_cnt, torch.zeros_like(prev_row_cnt))

        # tetrisReadyRows: row == 0x3FE (cols 0..8 filled, col 9 empty) and col 9 uncovered
        cols08_full = (filled[:, :, :9].sum(dim=2) > 8.5).to(torch.float32)
        col9_open = empty[:, :, 9] * (1.0 - covered[:, :, 9])
        tetris_ready_rows = (cols08_full * col9_open).sum(dim=1)

        total_cells = row_cnt.sum(dim=1)
        sum_h = heights.sum(dim=1)
        sum_h_sq = (heights * heights).sum(dim=1)
        max_h = heights.max(dim=1).values
        even_sum = heights[:, 0::2].sum(dim=1)
        odd_sum = heights[:, 1::2].sum(dim=1)

        col_diffs_raw = heights[:, 1:] - heights[:, :-1]  # (B, 9)
        bumpiness = col_diffs_raw.abs().sum(dim=1)
        safe_flat_pairs = ((col_diffs_raw == 0) & (heights[:, :-1] <= 10.0)).to(torch.float32).sum(dim=1)

        h_pad = F.pad(heights, (1, 1), value=20.0)  # (B, 12)
        well_depth = (torch.minimum(h_pad[:, :-2], h_pad[:, 2:]) - heights).clamp(min=0.0)  # (B, 10)
        well_ge2 = well_depth >= 1.5
        well_count = well_ge2.to(torch.float32).sum(dim=1)
        max_well_depth = torch.where(well_ge2, well_depth, torch.zeros_like(well_depth)).max(dim=1).values
        well_depth_sq = torch.where(well_ge2, well_depth * well_depth, torch.zeros_like(well_depth)).sum(dim=1)

        col9_well_depth = (heights[:, 8] - heights[:, 9]).clamp(min=0.0)
        inacc_left = (heights[:, :5] - self.l19_left_cap).clamp(min=0.0).max(dim=1).values
        inacc_right = (heights[:, 6:10] - self.l19_right_cap).clamp(min=0.0).max(dim=1).values

        g = torch.stack(
            [
                total_holes.clamp(max=20.0) * 0.1,
                sealed_holes.clamp(max=20.0) * 0.1,
                tuckable_holes.clamp(max=10.0) * 0.1,
                has_hole,
                hole_cols * 0.1,
                hole_rows * 0.1,
                covered_mino_count.clamp(max=40.0) * 0.05,
                buried_depth2plus.clamp(max=20.0) * 0.1,
                cover_row_missing * 0.1,
                highest_hole_h * 0.05,
                lowest_hole_h * 0.05,
                total_cells * (1.0 / 200.0),
                sum_h * (1.0 / 200.0),
                max_h * 0.05,
                sum_h_sq * (1.0 / 2000.0),
                bumpiness * (1.0 / 40.0),
                row_trans * 0.01,
                col_trans * 0.01,
                well_count * 0.2,
                max_well_depth * 0.1,
                well_depth_sq.clamp(max=200.0) * 0.01,
                col9_well_depth * 0.1,
                tetris_ready_rows * 0.1,
                heights[:, 9] * 0.05,
                (heights[:, 0] + heights[:, 1]) * (1.0 / 40.0),
                inacc_left * 0.1,
                inacc_right * 0.1,
                (even_sum - odd_sum).abs() * 0.05,
                safe_flat_pairs * (1.0 / 9.0),
            ],
            dim=1,
        )  # (B, 29)
        horizon = torch.zeros((B, 3), dtype=torch.float32, device=device)

        # V3 suffix [272..334] (63 floats)
        burial_cell = m["burial_cell"]
        hw_row_mask = (burial_cell.sum(dim=2) > 0.5).to(torch.float32)  # (B, 20)
        hole_weight = hw_row_mask.sum(dim=1, keepdim=True) * 0.05  # (B, 1)
        col_burial = burial_cell.sum(dim=1) * 0.05  # (B, 10)

        true_holes_cnt = m["true_hole"].sum(dim=(1, 2)).clamp(max=20.0) * 0.1
        open_overhang_cnt = m["open_overhang"].sum(dim=(1, 2)).clamp(max=10.0) * 0.1

        # holeCapRows & holeCapCount: r > 0, capMask = (~row[r]) & row[r-1]
        cap_mask = empty[:, 1:, :] * filled[:, :-1, :]  # (B, 19, 10)
        hole_cap_rows = (cap_mask.sum(dim=2) > 0.5).to(torch.float32).sum(dim=1).clamp(max=10.0) * 0.1
        hole_cap_count = cap_mask.sum(dim=(1, 2)).clamp(max=20.0) * 0.1

        # diagAdjHoles1 & diagAdjHoles2: r > 0, holes[r] & ~holes[r-1] adjacent to holes[r-1] by |dc|==1 or 2
        prev_h = holes[:, :-1, :]  # (B, 19, 10)
        cur_h = holes[:, 1:, :]
        non_aligned = cur_h * (1.0 - prev_h)
        shift1 = ((F.pad(prev_h[:, :, :-1], (1, 0)) + F.pad(prev_h[:, :, 1:], (0, 1))) > 0.5).to(torch.float32)
        shift2 = ((F.pad(prev_h[:, :, :-2], (2, 0)) + F.pad(prev_h[:, :, 2:], (0, 2))) > 0.5).to(torch.float32)
        d1 = non_aligned * shift1
        d2 = non_aligned * (1.0 - d1) * shift2
        diag1_cnt = d1.sum(dim=(1, 2)).clamp(max=10.0) * 0.1
        diag2_cnt = d2.sum(dim=(1, 2)).clamp(max=10.0) * 0.1

        col_diff_v3 = col_diffs_raw.clamp(-6.0, 6.0) * (1.0 / 6.0)  # (B, 9)
        col_well_v3 = well_depth.clamp(max=10.0) * 0.1  # (B, 10)
        flat_spots_v3 = (col_diffs_raw == 0).to(torch.float32).sum(dim=1) * (1.0 / 9.0)

        left5_ex = (heights[:, :7] - self.l18_left5_cap[:, :7]).clamp(min=0.0).max(dim=1).values
        leftl_ex = (heights[:, :7] - self.l18_leftl_cap[:, :7]).clamp(min=0.0).max(dim=1).values
        right4_ex = (heights[:, 5:10] - self.l18_right4_cap[:, 5:10]).clamp(min=0.0).max(dim=1).values

        v3_scalars = torch.stack(
            [
                true_holes_cnt,
                open_overhang_cnt,
                hole_cap_rows,
                hole_cap_count,
                diag1_cnt,
                diag2_cnt,
            ],
            dim=1,
        )  # (B, 6)
        v3_tail = torch.stack(
            [
                flat_spots_v3,
                left5_ex.clamp(max=10.0) * 0.1,
                (left5_ex > 0.5).to(torch.float32),
                leftl_ex.clamp(max=10.0) * 0.1,
                (leftl_ex > 0.5).to(torch.float32),
                right4_ex.clamp(max=10.0) * 0.1,
                (right4_ex > 0.5).to(torch.float32),
            ],
            dim=1,
        )  # (B, 7)

        out = torch.cat(
            [
                cells_flat,
                heights_norm,
                col_holes_norm,
                row_fills_norm,
                g,
                horizon,
                hole_weight,
                col_burial,
                hw_row_mask,
                v3_scalars,
                col_diff_v3,
                col_well_v3,
                v3_tail,
            ],
            dim=1,
        )
        assert out.shape[1] == 335, f"Expected 335 fv3 features, got {out.shape[1]}"
        return out
