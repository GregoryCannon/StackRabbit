#!/usr/bin/env python3
"""MC rollout warm-starter & 2-ply Q-KL self-distillation trainer for Option A Tabula Rasa RL.

Rolls out authentic unseeded target-horizon games in complete auto_reset=False batches (zero
in-flight truncation bias) using either 1-ply or exact 2-ply top-K teacher search, labels visited
afterstates with exact undiscounted Monte Carlo remaining NES score plus Decision-Level Teacher
Q-Softmax KL targets (with safe 2-ply/1-ply stitching and optional disagreement-balanced sampling):
  - 50% pure greedy games (100% of every game kept),
  - 50% exploring-prefix + strictly greedy-suffix games (random pre-prefix + 1..5 exploratory
    moves, then temp=0.0 strictly greedy to game end, keeping only t >= t_switch -> exact zero
    survivorship/collider bias on both recoveries and top-outs).

Supports both cold-start warm-starting (e.g. 30L conv_row_s -> 100L conv_row_m) and warm-started
2-ply self-distillation (--init-student-from-teacher), with atomic harvest_data.npz persistence/reuse
and built-in Level-19-calibrated OOD monotonicity probes.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deep_search as ds  # noqa: E402
import train_pilot as tp  # noqa: E402


VALID_TEACHER_SEARCH_MODES = ("1ply", "2ply")


def parse_teacher_arms_spec(spec: str) -> list[tuple[str, int, Path]]:
    """Parses e.g. 'c0:0:/path/to/c0.pt,c9:9:/path/to/c9.pt'."""
    out: list[tuple[str, int, Path]] = []
    seen: set[str] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        pieces = part.split(":", 2)
        if len(pieces) != 3:
            raise ValueError(f"--teacher-arms entries must be name:well:ckpt_path, got {part!r}")
        name = tp.validate_safe_name(pieces[0].strip(), "arm name")
        if name in seen:
            raise ValueError(f"Duplicate arm {name!r}")
        well = int(pieces[1].strip())
        if well < -1 or well >= tp.BOARD_WIDTH:
            raise ValueError(f"Invalid target well {well} for arm {name!r}")
        ckpt_path = Path(pieces[2].strip()).expanduser().resolve()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Teacher checkpoint not found for {name!r}: {ckpt_path}")
        seen.add(name)
        out.append((name, well, ckpt_path))
    if not out:
        raise ValueError("Must specify at least one arm in --teacher-arms")
    return out


def map_lines_for_teacher(
    cur_lines: np.ndarray,
    after_lines: np.ndarray,
    target_max_lines: int,
    teacher_max_lines: int,
) -> np.ndarray:
    """Pre-move-anchored teacher line mapping preserving monotone line cost and endgame parity.

    For each candidate (cur_lines -> after_lines = cur_lines + lc):
      - When teacher_max_lines >= target_max_lines: returns after_lines unchanged.
      - Otherwise with cutoff = target_max_lines - teacher_max_lines (e.g. 70 for 100L -> 30L):
          * cur_lines < cutoff: base = (cur_lines - cutoff) % 4, mapped = base + lc (in [0..7])
            so every 0/1/2/3/4-line clear advances monotonically by +lc (no sawtooth wraparound)
            while preserving exact (target_max_lines - lines) % 4 parity across the cutoff.
          * cur_lines >= cutoff: mapped = min(after_lines - cutoff, teacher_max_lines - 1),
            matching exact remaining budget (30..1 -> 0..29) for endgame overflow.
    """
    if teacher_max_lines >= target_max_lines:
        return after_lines.astype(np.int32, copy=False)
    cutoff = target_max_lines - teacher_max_lines
    lc = after_lines - cur_lines
    base = np.remainder(cur_lines - cutoff, 4)
    mapped_pre = np.minimum(base + lc, teacher_max_lines - 1)
    mapped_post = np.minimum(after_lines - cutoff, teacher_max_lines - 1)
    mapped = np.where(cur_lines < cutoff, mapped_pre, mapped_post)
    return np.maximum(mapped, 0).astype(np.int32, copy=False)


def compute_prefix_filtered_mc_returns(
    rewards_teq: np.ndarray,
    hit_line_cap: bool,
    topped_out: bool,
    keep_from_step: int = 0,
) -> tuple[np.ndarray, int]:
    """Computes exact undiscounted remaining-score MC returns from keep_from_step onward.

    Because keep_from_step is fixed BEFORE any moves at t >= keep_from_step execute (and all
    moves at t >= keep_from_step are strictly greedy temp=0.0), eligibility depends strictly
    on the past with exact zero survivorship/collider bias.

    Returns (targets[keep_from_step:keep_end], keep_end). Empty if episode truncated at
    piece_cap or ended before keep_from_step.
    """
    t_len = int(rewards_teq.shape[0])
    if t_len == 0 or (not hit_line_cap and not topped_out):
        return np.empty(0, dtype=np.float32), 0

    keep_end = (t_len - 1) if hit_line_cap else t_len
    start = max(0, int(keep_from_step))
    if keep_end <= start:
        return np.empty(0, dtype=np.float32), keep_end

    targets = np.empty(t_len, dtype=np.float32)
    targets[t_len - 1] = 0.0
    for t in range(t_len - 2, -1, -1):
        targets[t] = float(rewards_teq[t + 1]) + float(targets[t + 1])
    return targets[start:keep_end], keep_end


def load_and_validate_teacher_ckpt(
    teacher_ckpt_path: Path, args: argparse.Namespace, target_well: int = -1
) -> dict[str, Any]:
    ckpt = torch.load(teacher_ckpt_path, map_location="cpu", weights_only=False)
    for req_key in ("model_size", "max_lines", "num_bins", "start_level", "fixed_level"):
        if req_key not in ckpt:
            raise ValueError(f"Teacher checkpoint {teacher_ckpt_path} missing required key {req_key!r}")
    if "ema_state_dict" not in ckpt and "state_dict" not in ckpt:
        raise ValueError(f"Teacher checkpoint {teacher_ckpt_path} has neither ema_state_dict nor state_dict")
    t_size = str(ckpt["model_size"])
    if t_size not in tp.VALID_MODEL_SIZES:
        raise ValueError(f"Teacher checkpoint {teacher_ckpt_path} unsupported model_size={t_size!r}")
    t_max_lines = int(ckpt["max_lines"])
    t_num_bins = int(ckpt["num_bins"])
    if t_max_lines < 8 or t_num_bins < 16:
        raise ValueError(
            f"Teacher checkpoint {teacher_ckpt_path} invalid max_lines={t_max_lines} or num_bins={t_num_bins}"
        )
    ckpt_tw = ckpt.get("target_well")
    if target_well >= 0 and ckpt_tw is not None and int(ckpt_tw) >= 0 and int(ckpt_tw) != target_well:
        raise ValueError(
            f"Teacher checkpoint {teacher_ckpt_path} target_well={ckpt_tw} != arm target_well={target_well} "
            "(possible swapped arm checkpoints)"
        )
    t_start_level = int(ckpt["start_level"])
    t_fixed_level = bool(ckpt["fixed_level"])
    t_value_mode = str(ckpt.get("value_mode", "prev_piece"))
    if (
        str(ckpt.get("input_speed", "10hz")) == "das_qt"
        or bool(ckpt.get("use_das_globals", False))
        or int(ckpt.get("global_dim") or tp.BASE_GLOBAL_DIM) != tp.BASE_GLOBAL_DIM
    ):
        raise ValueError(
            f"Teacher checkpoint {teacher_ckpt_path} uses DAS+QT globals, unsupported by bootstrap_warmstart.py"
        )
    if t_value_mode not in tp.VALID_VALUE_MODES:
        raise ValueError(f"Teacher checkpoint {teacher_ckpt_path} invalid value_mode={t_value_mode!r}")
    if t_start_level != args.start_level or t_fixed_level != bool(args.fixed_level):
        raise ValueError(
            f"Teacher checkpoint {teacher_ckpt_path} level regime mismatch: "
            f"ckpt=({t_start_level}, fixed={t_fixed_level}) vs args=({args.start_level}, fixed={args.fixed_level})"
        )
    exp_vmin, exp_vmax = tp.compute_hlgauss_bounds(
        t_max_lines,
        t_num_bins,
        start_level=t_start_level,
        fixed_level=t_fixed_level,
        value_mode=t_value_mode,
    )
    if "v_min" in ckpt and abs(float(ckpt["v_min"]) - exp_vmin) > 1e-4:
        raise ValueError(
            f"Teacher checkpoint {teacher_ckpt_path} v_min={ckpt['v_min']} != expected {exp_vmin}"
        )
    if "v_max" in ckpt and abs(float(ckpt["v_max"]) - exp_vmax) > 1e-4:
        raise ValueError(
            f"Teacher checkpoint {teacher_ckpt_path} v_max={ckpt['v_max']} != expected {exp_vmax}"
        )
    if args.teacher_search_mode == "2ply" and t_max_lines != args.max_lines:
        raise ValueError(
            f"2ply teacher search requires matching horizon: teacher max_lines={t_max_lines} != args.max_lines={args.max_lines}"
        )
    if bool(args.init_student_from_teacher):
        mismatches = []
        if t_size != args.target_model_size:
            mismatches.append(f"model_size {t_size!r} != {args.target_model_size!r}")
        if t_max_lines != args.max_lines:
            mismatches.append(f"max_lines {t_max_lines} != {args.max_lines}")
        if t_num_bins != args.num_bins:
            mismatches.append(f"num_bins {t_num_bins} != {args.num_bins}")
        if t_value_mode != args.value_mode:
            mismatches.append(f"value_mode {t_value_mode!r} != {args.value_mode!r}")
        if mismatches:
            raise ValueError(
                f"--init-student-from-teacher requires exact teacher/student architecture match "
                f"for {teacher_ckpt_path}: " + ", ".join(mismatches)
            )
    return ckpt


def stitch_2ply_distill_targets(
    q1_sl: np.ndarray,
    q2_top_vals: np.ndarray,
    top_rel_idx: np.ndarray,
    term_sl: np.ndarray,
    hit_cap_sl: np.ndarray,
    stitch_margin: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Combines exact 2-ply Q on top-K contenders with locally aligned 1-ply Q on rejected moves.

    Returns:
      - q_act: exact 2-ply/terminal Q on `top_rel_idx` and `MASKED_Q_SENTINEL` elsewhere (used for
        teacher action selection so 2-ply contenders are never compared against 1-ply values).
      - q_distill: finite Q targets for all legal candidates. Top-K moves keep exact `q2_top_vals`.
        Rejected non-terminal moves are shifted uniformly by
        `eff_delta = min(median(q2_top_nt - q1_top_nt), min_top - stitch_margin - max(q1_rej_nt))`,
        guaranteeing every rejected move stays strictly below all alive top-K contenders while
        preserving exact relative Q-gaps among rejected moves with zero flat-clamping distortion.
      - disagreed: True iff 2-ply strictly overturns 1-ply's argmax (`q_act[best2] > q_act[best1] + 1e-6`).
    """
    cnt = int(q1_sl.shape[0])
    q_act = np.full(cnt, tp.MASKED_Q_SENTINEL, dtype=np.float32)
    q_act[top_rel_idx] = q2_top_vals

    best_1ply = int(np.argmax(q1_sl))
    best_2ply = int(np.argmax(q_act))
    disagreed = (
        best_2ply != best_1ply
        and float(q_act[best_1ply]) > tp.MASKED_Q_SENTINEL * 0.5
        and float(q_act[best_2ply]) > float(q_act[best_1ply]) + 1e-6
    )

    if int(top_rel_idx.size) == cnt:
        return q_act, q_act.copy(), disagreed

    q_distill = q1_sl.copy()
    q_distill[top_rel_idx] = q2_top_vals

    in_top = np.zeros(cnt, dtype=bool)
    in_top[top_rel_idx] = True
    rej_nt = (~in_top) & (term_sl == 0)
    if np.any(rej_nt):
        top_nt_mask = term_sl[top_rel_idx] == 0
        if np.any(top_nt_mask):
            delta = float(np.median(q2_top_vals[top_nt_mask] - q1_sl[top_rel_idx[top_nt_mask]]))
        else:
            delta = 0.0
        top_alive_mask = (term_sl[top_rel_idx] == 0) | (hit_cap_sl[top_rel_idx] == 1)
        top_healthy_mask = top_alive_mask & (q2_top_vals > float(stitch_margin))
        if np.any(top_healthy_mask):
            min_top = float(np.min(q2_top_vals[top_healthy_mask]))
            ceil_rej = max(0.0, min_top - float(stitch_margin))
        elif np.any(top_alive_mask):
            min_top = float(np.min(q2_top_vals[top_alive_mask]))
            ceil_rej = max(0.0, min_top - float(stitch_margin))
        else:
            ceil_rej = 0.0
        max_rej_q1 = float(np.max(q1_sl[rej_nt]))
        eff_delta = min(delta, ceil_rej - max_rej_q1)
        # Floor surviving rejected moves at 0.0 so they never fall below DEAD_SPAWN_TIEBREAK (-1e-4).
        q_distill[rej_nt] = np.maximum(
            np.float32(0.0), (q1_sl[rej_nt] + np.float32(eff_delta)).astype(np.float32)
        )

    return q_act, q_distill, disagreed


def compute_teacher_2ply_q_and_distill(
    lib: Any,
    env: tp.CppBatchEnv,
    total: int,
    active: np.ndarray,
    teacher: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    *,
    k1: int,
    stitch_margin: float,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    score_unit: float,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    value_mode: str,
    stats: ds.SearchStats | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes exact 2-ply `q_act`, stitched full-candidate `q_distill`, and per-game `disagreed`."""
    num_games = int(active.shape[0])
    counts = env.offsets[1:] - env.offsets[:-1]
    disagreed_games = np.zeros(num_games, dtype=np.uint8)
    if total == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty, disagreed_games

    q1 = ds.eval_candidates_q_dedup(
        lib,
        teacher,
        fe,
        env.rows[:total],
        env.piece[:total],
        env.lines[:total],
        env.level[:total],
        env.reward[:total],
        env.terminal[:total],
        env.hit_line_cap[:total],
        max_lines=max_lines,
        score_unit=score_unit,
        device=device,
        max_batch=max_batch,
        use_bf16=use_bf16,
        value_mode=value_mode,
        dedup=True,
        stats=stats,
        ply_idx=0,
    )
    act_multi = np.flatnonzero(active & (counts >= 2))
    if stats is not None:
        stats.moves_total += int(act_multi.size)
        stats.deep_moves_triggered += int(act_multi.size)
    if act_multi.size == 0:
        return q1, q1, disagreed_games

    term1 = env.terminal[:total]
    hit1 = env.hit_line_cap[:total]
    r1_teq = env.reward[:total] * np.float32(1.0 / score_unit)

    game_top_rel: list[np.ndarray] = []
    nt_global_list: list[int] = []
    for g in act_multi:
        st = int(env.offsets[g])
        en = int(env.offsets[g + 1])
        cnt = en - st
        if k1 <= 0 or cnt <= k1:
            rel = np.arange(cnt, dtype=np.int32)
        else:
            q_sl = q1[st:en]
            rel = np.argpartition(q_sl, -k1)[-k1:].astype(np.int32)
            best1 = int(np.argmax(q_sl))
            if best1 not in rel:
                # Guarantee argmax(q1) is included even if > k1 candidates tie at max(q1).
                worst_pos = int(np.argmin(q_sl[rel]))
                rel[worst_pos] = best1
        game_top_rel.append(rel)
        for r_idx in rel:
            g_c = st + int(r_idx)
            if term1[g_c] == 0:
                nt_global_list.append(g_c)

    q2_nt_map: dict[int, float] = {}
    if nt_global_list:
        nt_arr = np.asarray(nt_global_list, dtype=np.int32)
        q2_nt = ds.eval_subtree_expectimax(
            lib,
            teacher,
            fe,
            env.rows[nt_arr],
            env.piece[nt_arr],
            env.lines[nt_arr],
            env.level[nt_arr],
            r1_teq[nt_arr],
            beam_widths=(0,),
            ply_idx=1,
            max_lines=max_lines,
            start_level=start_level,
            fixed_level=fixed_level,
            score_unit=score_unit,
            device=device,
            max_batch=max_batch,
            use_bf16=use_bf16,
            value_mode=value_mode,
            dedup=True,
            max_parents_chunk=768,
            stats=stats,
        )
        for idx_pos, g_c in enumerate(nt_global_list):
            q2_nt_map[g_c] = float(q2_nt[idx_pos])

    q_act = q1.copy()
    q_distill = q1.copy()
    for g, rel in zip(act_multi, game_top_rel):
        st = int(env.offsets[g])
        en = int(env.offsets[g + 1])
        q2_top = np.empty(rel.size, dtype=np.float32)
        for j, r_idx in enumerate(rel):
            g_c = st + int(r_idx)
            if term1[g_c] == 0:
                q2_top[j] = np.float32(q2_nt_map[g_c])
            else:
                q2_top[j] = q1[g_c]
        qa_sl, qd_sl, dis = stitch_2ply_distill_targets(
            q1[st:en],
            q2_top,
            rel,
            term1[st:en],
            hit1[st:en],
            stitch_margin=stitch_margin,
        )
        q_act[st:en] = qa_sl
        q_distill[st:en] = qd_sl
        disagreed_games[g] = 1 if dis else 0

    return q_act, q_distill, disagreed_games


def save_harvest_npz(
    dataset: dict[str, np.ndarray],
    distill_data: dict[str, np.ndarray] | None,
    stats: dict[str, Any],
    arm_dir: Path,
) -> Path:
    """Atomically saves harvested MC + distillation arrays and metadata for reuse."""
    npz_path = arm_dir / "harvest_data.npz"
    tmp_path = arm_dir / f"harvest_data.{os.getpid()}.tmp.npz"
    payload: dict[str, np.ndarray] = {f"mc_{k}": v for k, v in dataset.items()}
    if distill_data is not None:
        payload["has_distill"] = np.array([1], dtype=np.uint8)
        for k, v in distill_data.items():
            payload[f"d_{k}"] = v
    else:
        payload["has_distill"] = np.array([0], dtype=np.uint8)
    try:
        with tmp_path.open("wb") as f:
            np.savez(f, **payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, npz_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    tp.atomic_json_save(stats, arm_dir / "harvest_stats.json")
    return npz_path


def validate_harvest_stats_file(
    harvest_arm_dir: Path,
    *,
    expected_well: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Validates cached harvest files exist and match target regime before overwriting anything."""
    npz_path = harvest_arm_dir / "harvest_data.npz"
    stats_path = harvest_arm_dir / "harvest_stats.json"
    if not npz_path.is_file() or not stats_path.is_file():
        raise FileNotFoundError(
            f"Cached harvest missing in {harvest_arm_dir} (need harvest_data.npz & harvest_stats.json)"
        )
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    for req_k in (
        "target_well",
        "target_max_lines",
        "start_level",
        "fixed_level",
        "target_value_mode",
        "teacher_search_mode",
    ):
        if req_k not in stats:
            raise ValueError(f"Cached harvest {stats_path} missing required metadata key {req_k!r}")
    if expected_well >= 0 and int(stats["target_well"]) != expected_well:
        raise ValueError(
            f"Cached harvest {harvest_arm_dir} target_well={stats['target_well']} != arm target_well={expected_well}"
        )
    for k, exp in (
        ("target_max_lines", int(args.max_lines)),
        ("start_level", int(args.start_level)),
        ("fixed_level", bool(args.fixed_level)),
        ("target_value_mode", str(args.value_mode)),
    ):
        if stats[k] != exp:
            raise ValueError(f"Cached harvest {harvest_arm_dir} mismatch on {k}: {stats[k]!r} != {exp!r}")
    if (args.teacher_search_mode == "2ply" or float(args.distill_disagree_frac) > 0.0) and stats[
        "teacher_search_mode"
    ] != "2ply":
        raise ValueError(
            f"Cached harvest {harvest_arm_dir} has teacher_search_mode={stats['teacher_search_mode']!r}, expected '2ply'"
        )
    return stats


def load_harvest_npz(
    harvest_arm_dir: Path,
    *,
    expected_well: int,
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None, dict[str, Any]]:
    """Loads and regime-validates previously saved harvest_data.npz + harvest_stats.json."""
    stats = validate_harvest_stats_file(harvest_arm_dir, expected_well=expected_well, args=args)
    npz_path = harvest_arm_dir / "harvest_data.npz"
    with np.load(npz_path, allow_pickle=False) as z:
        dataset = {k[3:]: np.array(z[k], copy=True) for k in z.files if k.startswith("mc_")}
        has_d = int(z["has_distill"][0]) == 1 if "has_distill" in z.files else False
        distill_data = (
            {k[2:]: np.array(z[k], copy=True) for k in z.files if k.startswith("d_")} if has_d else None
        )
    if int(args.distill_decisions) == 0 or float(args.distill_weight) == 0.0:
        distill_data = None
    elif distill_data is None:
        raise ValueError(
            f"Cached harvest {npz_path} has no distill decisions, but --distill-weight={args.distill_weight} "
            f"and --distill-decisions={args.distill_decisions} requested Q-KL distillation"
        )
    return dataset, distill_data, stats


def evaluate_ood_probes(
    model: tp.ConvRowTransformer,
    fe: tp.BoardFeatureExtractor,
    *,
    max_lines: int,
    start_level: int,
    device: torch.device,
    max_batch: int,
    use_bf16: bool,
    value_mode: str,
    target_well: int,
    probe_line: int | None = None,
    fixed_level: bool = True,
    base_lines: int = 0,
    rem_horizon: int | None = None,
) -> dict[str, Any]:
    """Evaluates synthetic OOD height/hole monotonicity probes calibrated for target_well & level.

    On Level 19 10 Hz, a flat left-well stack is already I-piece-unreachable by H=8 (true value 0.0),
    whereas H=6 is alive for both c0 and c9. Probes check alive hole ordering (clean_H6 > 3hole_H6),
    alive-to-dead height decay (clean_H6 > clean_H12 >= clean_H14 >= clean_H16 within tolerance),
    and low values on dead stacks (clean_H16 <= 1.0, symmetric center spire_H18 <= 2.0).
    """
    w = target_well if 0 <= target_well < tp.BOARD_WIDTH else 9
    full_w = np.uint16(0x3FF ^ (1 << (9 - w)))

    def _clean(h: int) -> np.ndarray:
        b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        if h > 0:
            b[tp.BOARD_ROWS - h :] = full_w
        return b

    b_empty = _clean(0)
    b_c6 = _clean(6)
    b_3h6 = _clean(6)
    for r_idx, col_off in ((19, 2), (17, 4), (16, 6)):
        c_h = (w + col_off) % tp.BOARD_WIDTH
        b_3h6[r_idx] &= np.uint16(0x3FF ^ (1 << (9 - c_h)))
    b_c8 = _clean(8)
    b_c12 = _clean(12)
    b_c14 = _clean(14)
    b_c16 = _clean(16)
    b_spire18 = _clean(6)
    # Symmetric center spire on columns {4, 5} (away from both c0 and c9 wells).
    spire_mask = np.uint16((1 << (9 - 4)) | (1 << (9 - 5)))
    b_spire18[2:14] = spire_mask

    names = ["empty", "clean_H6", "3hole_H6", "clean_H8", "clean_H12", "clean_H14", "clean_H16", "spire_H18"]
    boards = np.stack([b_empty, b_c6, b_3h6, b_c8, b_c12, b_c14, b_c16, b_spire18], axis=0)
    n_b = boards.shape[0]
    rows_rep = np.repeat(boards, tp.NUM_PIECES, axis=0)
    piece_rep = np.tile(np.arange(tp.NUM_PIECES, dtype=np.uint8), n_b)
    eff_line = min(20, max(0, max_lines - 1)) if probe_line is None else int(probe_line)
    if eff_line < 0 or eff_line >= max_lines:
        raise ValueError(f"probe_line={eff_line} out of range [0, {max_lines - 1}]")
    eff_level = tp.level_for_lines(start_level, bool(fixed_level), int(base_lines), eff_line)
    lines_rep = np.full(n_b * tp.NUM_PIECES, eff_line, dtype=np.int32)
    level_rep = np.full(n_b * tp.NUM_PIECES, eff_level, dtype=np.int32)

    vals = tp.infer_values(
        model, fe, rows_rep, piece_rep, lines_rep, level_rep,
        max_lines, device, max_batch, use_bf16, value_mode=value_mode, rem_horizon=rem_horizon,
    ).reshape(n_b, tp.NUM_PIECES).mean(axis=1)
    out: dict[str, Any] = {nm: round(float(v), 4) for nm, v in zip(names, vals)}
    out["hole_order_ok"] = bool(out["clean_H6"] > out["3hole_H6"])
    out["mono_height_ok"] = bool(
        out["clean_H6"] > out["clean_H12"]
        and out["clean_H12"] >= out["clean_H14"] - 0.05
        and out["clean_H14"] >= out["clean_H16"] - 0.05
    )
    out["high_stack_low_ok"] = bool(out["clean_H16"] <= 1.0 and out["spire_H18"] <= 2.0)
    out["ood_pass"] = bool(out["mono_height_ok"] and out["hole_order_ok"] and out["high_stack_low_ok"])
    return out


def validate_warmstart_args(args: argparse.Namespace) -> list[tuple[str, int, Path]]:
    tp.validate_safe_name(args.suite_name, "--suite-name")
    arm_specs = parse_teacher_arms_spec(args.teacher_arms)
    for fname in (
        "min_tau", "max_tau", "lr", "lr_min", "weight_decay", "grad_clip", "ema_decay",
        "mc_weight", "distill_weight", "distill_temp_teacher", "distill_temp_student",
        "stitch_margin", "distill_disagree_frac",
    ):
        val = getattr(args, fname)
        if not math.isfinite(val):
            raise ValueError(f"--{fname.replace('_', '-')} must be finite, got {val}")
    if args.teacher_search_mode not in VALID_TEACHER_SEARCH_MODES:
        raise ValueError(f"Invalid --teacher-search-mode {args.teacher_search_mode!r}")
    if args.teacher_search_mode == "2ply":
        if args.teacher_ply2_top_k < 0 or args.teacher_ply2_top_k == 1:
            raise ValueError(
                f"--teacher-ply2-top-k must be 0 (all) or >= 2, got {args.teacher_ply2_top_k}"
            )
        if args.teacher_ply2_top_k > 0 and args.boltz_top_k > args.teacher_ply2_top_k:
            raise ValueError(
                f"--boltz-top-k ({args.boltz_top_k}) must be <= --teacher-ply2-top-k ({args.teacher_ply2_top_k}) "
                "under 2ply teacher search"
            )
    elif args.distill_disagree_frac > 0.0 and not args.reuse_harvest_dir:
        raise ValueError("--distill-disagree-frac > 0 requires --teacher-search-mode=2ply (or 2ply --reuse-harvest-dir)")
    if args.stitch_margin < 0.0:
        raise ValueError(f"--stitch-margin must be >= 0, got {args.stitch_margin}")
    if not (0.0 <= args.distill_disagree_frac <= 1.0):
        raise ValueError(f"--distill-disagree-frac must be in [0, 1], got {args.distill_disagree_frac}")
    if bool(args.save_harvest) and bool(args.reuse_harvest_dir):
        raise ValueError("--save-harvest and --reuse-harvest-dir are mutually exclusive")
    if args.reuse_harvest_dir:
        r_dir = Path(args.reuse_harvest_dir).expanduser().resolve()
        if not r_dir.is_dir():
            raise FileNotFoundError(f"--reuse-harvest-dir not found: {r_dir}")
    if args.value_mode not in tp.VALID_VALUE_MODES:
        raise ValueError(f"Invalid --value-mode {args.value_mode!r}")
    if args.start_level not in (18, 19, 29):
        raise ValueError(f"--start-level must be 18, 19, or 29, got {args.start_level}")
    if args.max_lines <= 0 or args.max_pieces <= 0 or args.eval_max_pieces <= 0:
        raise ValueError("max_lines, max_pieces, eval_max_pieces must be > 0")
    if args.num_games <= 0 or args.num_bins < 16 or args.max_infer_batch <= 0:
        raise ValueError("Invalid num_games, num_bins, or max_infer_batch")
    if args.rollout_games <= 0 or args.train_steps <= 0 or args.batch_size <= 0 or args.eval_games <= 0:
        raise ValueError("rollout_games, train_steps, batch_size, eval_games must be > 0")
    if args.min_tau <= 0.0 or args.max_tau < args.min_tau or args.boltz_top_k < 2:
        raise ValueError("Invalid Boltzmann parameters")
    if args.explore_max_prefix < 0 or args.explore_min_k < 1 or args.explore_max_k < args.explore_min_k:
        raise ValueError("Invalid exploring-prefix parameters")
    if args.lr <= 0.0 or args.lr_min <= 0.0 or args.lr_min > args.lr:
        raise ValueError("Require 0 < lr_min <= lr")
    if args.weight_decay < 0.0 or args.grad_clip < 0.0 or not (0.0 <= args.ema_decay <= 1.0):
        raise ValueError("Invalid weight_decay, grad_clip, or ema_decay")
    if args.mc_weight < 0.0:
        raise ValueError(f"--mc-weight must be >= 0, got {args.mc_weight}")
    if (
        args.distill_decisions < 0
        or args.distill_batch_decisions <= 0
        or args.distill_weight < 0.0
        or args.distill_temp_teacher < 1e-4
        or args.distill_temp_student < 1e-4
    ):
        raise ValueError("Invalid teacher Q-distillation parameters (temps must be >= 1e-4)")
    if args.mc_weight == 0.0 and (args.distill_weight == 0.0 or args.distill_decisions == 0):
        raise ValueError("At least one of --mc-weight or (--distill-weight & --distill-decisions) must be > 0")
    for sname in ("seed", "eval_seed"):
        sval = getattr(args, sname)
        if sval < 0 or sval >= (1 << 63):
            raise ValueError(f"--{sname.replace('_', '-')} must be in [0, 2^63), got {sval}")
    return arm_specs


def check_no_input_overwrite_collision(
    suite_dir: Path, input_paths: list[Path], overwrite: bool
) -> None:
    if not overwrite:
        return
    resolved_suite = suite_dir.resolve()
    for p in input_paths:
        rp = p.resolve()
        if rp == resolved_suite or resolved_suite in rp.parents:
            raise ValueError(
                f"Refusing --overwrite: input path {rp} lies inside target suite_dir {resolved_suite}"
            )


def collect_teacher_mc_dataset(
    lib: Any,
    fe: tp.BoardFeatureExtractor,
    teacher_ckpt_path: Path,
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
    *,
    teacher_ckpt: dict[str, Any] | None = None,
    target_well: int = -1,
    stop_check: Any = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None, dict[str, Any]] | None:
    ckpt = (
        teacher_ckpt
        if teacher_ckpt is not None
        else load_and_validate_teacher_ckpt(teacher_ckpt_path, args, target_well=target_well)
    )
    t_size = str(ckpt["model_size"])
    t_max_lines = int(ckpt["max_lines"])
    t_num_bins = int(ckpt["num_bins"])
    t_start_level = int(ckpt["start_level"])
    t_fixed_level = bool(ckpt["fixed_level"])
    t_value_mode = str(ckpt.get("value_mode", "prev_piece"))
    if (
        str(ckpt.get("input_speed", "10hz")) == "das_qt"
        or bool(ckpt.get("use_das_globals", False))
        or int(ckpt.get("global_dim") or tp.BASE_GLOBAL_DIM) != tp.BASE_GLOBAL_DIM
    ):
        raise ValueError(
            f"Teacher checkpoint {teacher_ckpt_path} uses DAS+QT globals, unsupported by bootstrap_warmstart.py"
        )
    t_score_unit = tp.score_unit_for_level(t_start_level)
    target_score_unit = tp.score_unit_for_level(args.start_level)
    use_2ply = args.teacher_search_mode == "2ply"
    if use_2ply:
        ds.bind_deep_search_lib(lib)
    search_stats = ds.SearchStats() if use_2ply else None

    teacher = tp.build_tabula_rasa_model(
        t_size,
        t_max_lines,
        t_num_bins,
        start_level=t_start_level,
        fixed_level=t_fixed_level,
        value_mode=t_value_mode,
    ).to(device)
    w_key = "ema_state_dict" if "ema_state_dict" in ckpt else "state_dict"
    teacher.load_state_dict(ckpt[w_key])
    teacher.eval()

    num_games = int(args.num_games)
    max_pieces = int(args.max_pieces)
    num_batches = int(math.ceil(float(args.rollout_games) / float(num_games)))
    n_greedy_per_batch = num_games // 2
    n_explore_per_batch = num_games - n_greedy_per_batch
    np_rng = np.random.default_rng(seed + 17)

    ep_rows = np.empty((num_games, max_pieces, tp.BOARD_ROWS), dtype=np.uint16)
    ep_piece = np.empty((num_games, max_pieces), dtype=np.uint8)
    ep_lines = np.empty((num_games, max_pieces), dtype=np.int32)
    ep_level = np.empty((num_games, max_pieces), dtype=np.int32)
    ep_reward = np.empty((num_games, max_pieces), dtype=np.float32)

    all_rows: list[np.ndarray] = []
    all_piece: list[np.ndarray] = []
    all_lines: list[np.ndarray] = []
    all_level: list[np.ndarray] = []
    all_targ: list[np.ndarray] = []

    max_distill_dec = int(args.distill_decisions) if float(args.distill_weight) > 0.0 else 0
    dec_rows: list[np.ndarray] = []
    dec_lines: list[np.ndarray] = []
    dec_level: list[np.ndarray] = []
    dec_reward: list[np.ndarray] = []
    dec_term: list[np.ndarray] = []
    dec_hit_cap: list[np.ndarray] = []
    dec_q_teacher: list[np.ndarray] = []
    dec_prev_piece: list[int] = []
    dec_counts: list[int] = []
    dec_disagreed: list[int] = []
    n_elig_dec_seen = 0
    n_disagree_seen = 0

    greedy_scores: list[int] = []
    greedy_surv: list[int] = []
    greedy_tetrises = 0
    greedy_lines_cleared = 0
    greedy_well_hist = np.zeros(tp.BOARD_WIDTH, dtype=np.int64)
    total_games = 0
    kept_greedy_trans = 0
    kept_explore_trans = 0
    total_transitions = 0
    skipped_piece_cap = 0
    boards_eval = 0
    t0 = time.time()
    aborted = False

    try:
        with tp.CppBatchEnv(
            lib,
            num_games,
            args.max_lines,
            max_pieces,
            seed_frac=0.0,
            seed=seed,
            start_level=args.start_level,
            fixed_level=args.fixed_level,
            seed_max_h=5 if args.start_level >= 19 else 7,
            target_well=-1,
            off_target_tet_mult=1.0,
        ) as env:
            for b_idx in range(num_batches):
                if stop_check is not None and stop_check():
                    aborted = True
                    break
                if b_idx > 0:
                    env.reset_all(seed + b_idx * 999983, force_vanilla=True)

                # Per-game exploring-prefix schedule sampled BEFORE any moves execute:
                #   - slots [0 .. n_greedy-1]: pure greedy (keep from step 0)
                #   - slots [n_greedy .. num_games-1]: greedy for t_pre moves, exploratory for k_exp
                #     moves (half at tm=0.15, half at tm=0.30), then strictly greedy to game end,
                #     keeping only t >= t_switch = t_pre + k_exp (exact zero survivorship bias).
                t_pre = np.zeros(num_games, dtype=np.int32)
                t_switch = np.zeros(num_games, dtype=np.int32)
                exp_tm = np.zeros(num_games, dtype=np.float32)
                if n_explore_per_batch > 0:
                    t_pre[n_greedy_per_batch:] = np_rng.integers(
                        0, args.explore_max_prefix + 1, size=n_explore_per_batch, dtype=np.int32
                    )
                    k_exp = np_rng.integers(
                        args.explore_min_k, args.explore_max_k + 1, size=n_explore_per_batch, dtype=np.int32
                    )
                    t_switch[n_greedy_per_batch:] = t_pre[n_greedy_per_batch:] + k_exp
                    half_e = n_explore_per_batch // 2
                    exp_tm[n_greedy_per_batch : n_greedy_per_batch + half_e] = np.float32(0.15)
                    exp_tm[n_greedy_per_batch + half_e :] = np.float32(0.30)

                cur_lines = np.zeros(num_games, dtype=np.int32)
                ep_len = np.zeros(num_games, dtype=np.int32)
                active = np.ones(num_games, dtype=bool)
                done_in_batch = 0

                while done_in_batch < num_games:
                    if stop_check is not None and stop_check():
                        aborted = True
                        break
                    total = env.expand()
                    if total == 0:
                        break
                    counts = env.offsets[1:] - env.offsets[:-1]
                    cand_games = np.repeat(np.arange(num_games, dtype=np.int32), counts)
                    cand_cur_lines = cur_lines[cand_games]

                    term_slice = env.terminal[:total]
                    hit_cap_slice = env.hit_line_cap[:total]
                    disagreed_games: np.ndarray | None = None
                    if use_2ply:
                        q_act, q_distill_vals, disagreed_games = compute_teacher_2ply_q_and_distill(
                            lib,
                            env,
                            total,
                            active,
                            teacher,
                            fe,
                            k1=int(args.teacher_ply2_top_k),
                            stitch_margin=float(args.stitch_margin),
                            max_lines=t_max_lines,
                            start_level=t_start_level,
                            fixed_level=t_fixed_level,
                            score_unit=t_score_unit,
                            device=device,
                            max_batch=args.max_infer_batch,
                            use_bf16=bool(args.bf16),
                            value_mode=t_value_mode,
                            stats=search_stats,
                        )
                    else:
                        non_term = np.flatnonzero(term_slice == 0)
                        v_cont = np.zeros(total, dtype=np.float32)
                        if non_term.size == total:
                            t_lines = map_lines_for_teacher(
                                cand_cur_lines, env.lines[:total], args.max_lines, t_max_lines
                            )
                            raw_v = tp.infer_values(
                                teacher, fe, env.rows[:total], env.piece[:total], t_lines, env.level[:total],
                                t_max_lines, device, args.max_infer_batch, bool(args.bf16), value_mode=t_value_mode,
                            )
                            v_cont[:] = np.clip(raw_v, 0.0, float(teacher.head.v_max))
                            boards_eval += total
                        elif non_term.size > 0:
                            t_lines = map_lines_for_teacher(
                                cand_cur_lines[non_term], env.lines[non_term], args.max_lines, t_max_lines
                            )
                            raw_v = tp.infer_values(
                                teacher, fe, env.rows[non_term], env.piece[non_term], t_lines, env.level[non_term],
                                t_max_lines, device, args.max_infer_batch, bool(args.bf16), value_mode=t_value_mode,
                            )
                            v_cont[non_term] = np.clip(raw_v, 0.0, float(teacher.head.v_max))
                            boards_eval += int(non_term.size)

                        dead_mask = (term_slice == 1) & (hit_cap_slice == 0)
                        if np.any(dead_mask):
                            v_cont[dead_mask] = tp.DEAD_SPAWN_TIEBREAK
                        q_act = env.reward[:total] * np.float32(1.0 / t_score_unit) + v_cont
                        q_distill_vals = q_act

                    if max_distill_dec > 0:
                        # Exact Algorithm R reservoir sampling for uniform coverage across all
                        # batches, games, and line depths (0..max_lines-1) with bounded RAM.
                        elig_g = np.flatnonzero(active & (counts >= 2))
                        for g_d in elig_g:
                            st_d = int(env.offsets[g_d])
                            en_d = int(env.offsets[g_d + 1])
                            if int(np.count_nonzero(term_slice[st_d:en_d] == 0)) == 0:
                                continue
                            q_sl = q_distill_vals[st_d:en_d]
                            if not np.all(np.isfinite(q_sl)):
                                continue
                            dis_flag = int(disagreed_games[g_d]) if disagreed_games is not None else 0
                            n_elig_dec_seen += 1
                            n_disagree_seen += dis_flag
                            if len(dec_rows) < max_distill_dec:
                                dec_rows.append(env.rows[st_d:en_d].copy())
                                dec_lines.append(env.lines[st_d:en_d].copy())
                                dec_level.append(env.level[st_d:en_d].copy())
                                dec_reward.append(
                                    (env.reward[st_d:en_d] * np.float32(1.0 / target_score_unit)).copy()
                                )
                                dec_term.append(term_slice[st_d:en_d].copy())
                                dec_hit_cap.append(hit_cap_slice[st_d:en_d].copy())
                                dec_q_teacher.append(q_sl.copy())
                                dec_prev_piece.append(int(env.piece[st_d]))
                                dec_counts.append(en_d - st_d)
                                dec_disagreed.append(dis_flag)
                            else:
                                repl_j = int(np_rng.integers(0, n_elig_dec_seen))
                                if repl_j < max_distill_dec:
                                    dec_rows[repl_j] = env.rows[st_d:en_d].copy()
                                    dec_lines[repl_j] = env.lines[st_d:en_d].copy()
                                    dec_level[repl_j] = env.level[st_d:en_d].copy()
                                    dec_reward[repl_j] = (
                                        env.reward[st_d:en_d] * np.float32(1.0 / target_score_unit)
                                    ).copy()
                                    dec_term[repl_j] = term_slice[st_d:en_d].copy()
                                    dec_hit_cap[repl_j] = hit_cap_slice[st_d:en_d].copy()
                                    dec_q_teacher[repl_j] = q_sl.copy()
                                    dec_prev_piece[repl_j] = int(env.piece[st_d])
                                    dec_counts[repl_j] = en_d - st_d
                                    dec_disagreed[repl_j] = dis_flag

                    in_exp_window = active & (ep_len >= t_pre) & (ep_len < t_switch)
                    step_temps = np.where(in_exp_window, exp_tm, np.float32(0.0)).astype(np.float32)
                    chosen, _ = env.select_boltzmann(
                        q_act, step_temps, args.min_tau, args.max_tau, top_k=args.boltz_top_k
                    )

                    act_g = np.flatnonzero(active)
                    act_cand = env.offsets[act_g] + chosen[act_g]
                    act_t = ep_len[act_g]
                    ep_rows[act_g, act_t] = env.rows[act_cand]
                    ep_piece[act_g, act_t] = env.piece[act_cand]
                    ep_lines[act_g, act_t] = env.lines[act_cand]
                    ep_level[act_g, act_t] = env.level[act_cand]
                    ep_reward[act_g, act_t] = env.reward[act_cand] * np.float32(1.0 / target_score_unit)
                    cur_lines[act_g] = env.lines[act_cand]
                    ep_len[act_g] += 1

                    n_done = env.step(chosen, auto_reset=False)
                    for i in range(n_done):
                        sm = env.summaries[i]
                        g = int(sm.gameIdx)
                        active[g] = False
                        done_in_batch += 1
                        total_games += 1
                        t_len = int(ep_len[g])
                        hit_cap = bool(sm.hitLineCap)
                        topped = bool(sm.toppedOut)
                        next_p_last = int(sm.nextPiece)
                        is_greedy = g < n_greedy_per_batch

                        if is_greedy:
                            greedy_scores.append(int(sm.score))
                            greedy_surv.append(1 if hit_cap else 0)
                            greedy_tetrises += int(sm.tetrises)
                            greedy_lines_cleared += (
                                int(sm.singles)
                                + 2 * int(sm.doubles)
                                + 3 * int(sm.triples)
                                + 4 * int(sm.tetrises)
                            )
                            for c in range(tp.BOARD_WIDTH):
                                greedy_well_hist[c] += int(sm.tetrisWellCol[c])

                        if not hit_cap and not topped:
                            skipped_piece_cap += 1
                            continue

                        keep_from = 0 if is_greedy else int(t_switch[g])
                        targs, keep_end = compute_prefix_filtered_mc_returns(
                            ep_reward[g, :t_len], hit_cap, topped, keep_from_step=keep_from
                        )
                        total_transitions += keep_end
                        if targs.shape[0] == 0:
                            continue

                        if args.value_mode == "next_piece":
                            q_arr = np.empty(t_len, dtype=np.uint8)
                            if t_len > 1:
                                q_arr[:-1] = ep_piece[g, 1:t_len]
                            if hit_cap:
                                q_arr[-1] = 0
                            else:
                                if not (0 <= next_p_last < tp.NUM_PIECES):
                                    raise RuntimeError(f"Invalid nextPiece={next_p_last} on topout")
                                q_arr[-1] = np.uint8(next_p_last)
                            piece_slice = q_arr[keep_from:keep_end]
                        else:
                            piece_slice = ep_piece[g, keep_from:keep_end]

                        all_rows.append(ep_rows[g, keep_from:keep_end].copy())
                        all_piece.append(piece_slice.copy())
                        all_lines.append(ep_lines[g, keep_from:keep_end].copy())
                        all_level.append(ep_level[g, keep_from:keep_end].copy())
                        all_targ.append(targs.copy())
                        if is_greedy:
                            kept_greedy_trans += int(targs.shape[0])
                        else:
                            kept_explore_trans += int(targs.shape[0])
                if aborted:
                    break
    finally:
        del teacher
        if device.type == "mps":
            torch.mps.empty_cache()

    if aborted:
        return None
    elapsed = time.time() - t0
    if not all_targ:
        raise RuntimeError(f"Teacher rollout produced 0 valid training transitions from {teacher_ckpt_path}")

    dataset = {
        "rows": np.concatenate(all_rows, axis=0),
        "piece": np.concatenate(all_piece, axis=0),
        "lines": np.concatenate(all_lines, axis=0),
        "level": np.concatenate(all_level, axis=0),
        "target": np.concatenate(all_targ, axis=0),
    }
    n_distill_dec = len(dec_rows)
    distill_data: dict[str, np.ndarray] | None = None
    if n_distill_dec > 0:
        offsets_d = np.empty(n_distill_dec + 1, dtype=np.int32)
        offsets_d[0] = 0
        np.cumsum(np.asarray(dec_counts, dtype=np.int32), out=offsets_d[1:])
        distill_data = {
            "offsets": offsets_d,
            "prev_piece": np.asarray(dec_prev_piece, dtype=np.uint8),
            "disagreed": np.asarray(dec_disagreed, dtype=np.uint8),
            "rows": np.concatenate(dec_rows, axis=0),
            "lines": np.concatenate(dec_lines, axis=0),
            "level": np.concatenate(dec_level, axis=0),
            "reward_teq": np.concatenate(dec_reward, axis=0),
            "terminal": np.concatenate(dec_term, axis=0),
            "hit_cap": np.concatenate(dec_hit_cap, axis=0),
            "q_teacher": np.concatenate(dec_q_teacher, axis=0),
        }
    gs_arr = np.asarray(greedy_scores, dtype=np.float64)
    kept_total = kept_greedy_trans + kept_explore_trans
    eff_boards_eval = search_stats.uniq_boards_eval if search_stats is not None else boards_eval
    stats = {
        "teacher_ckpt": str(teacher_ckpt_path),
        "teacher_model_size": t_size,
        "teacher_max_lines": t_max_lines,
        "teacher_value_mode": t_value_mode,
        "teacher_search_mode": str(args.teacher_search_mode),
        "teacher_ply2_top_k": int(args.teacher_ply2_top_k) if use_2ply else 0,
        "target_well": int(target_well),
        "target_max_lines": int(args.max_lines),
        "start_level": int(args.start_level),
        "fixed_level": bool(args.fixed_level),
        "target_value_mode": str(args.value_mode),
        "rollout_games": total_games,
        "num_batches": num_batches,
        "skipped_piece_cap": skipped_piece_cap,
        "total_transitions": total_transitions,
        "kept_transitions": kept_total,
        "kept_greedy_transitions": kept_greedy_trans,
        "kept_explore_transitions": kept_explore_trans,
        "kept_frac": float(kept_total / max(1, total_transitions)),
        "distill_decisions": int(n_distill_dec),
        "distill_decisions_seen": int(n_elig_dec_seen),
        "distill_disagree_kept": int(np.sum(distill_data["disagreed"])) if distill_data is not None else 0,
        "distill_disagree_pct": round(100.0 * n_disagree_seen / max(1, n_elig_dec_seen), 2),
        "distill_candidates": int(distill_data["q_teacher"].shape[0]) if distill_data is not None else 0,
        "rollout_sec": round(elapsed, 1),
        "boards_per_sec": round(eff_boards_eval / max(elapsed, 1e-6), 0),
        "dedup_ratio": round(search_stats.dedup_ratio, 3) if search_stats is not None else 1.0,
        "greedy_games": int(gs_arr.size),
        "greedy_mean_score": float(gs_arr.mean()) if gs_arr.size else 0.0,
        "greedy_median_score": float(np.median(gs_arr)) if gs_arr.size else 0.0,
        "greedy_surv_pct": float(100.0 * np.mean(greedy_surv)) if greedy_surv else 0.0,
        "greedy_trt_pct": float(400.0 * greedy_tetrises / max(1, greedy_lines_cleared)),
        "greedy_tetris_well_hist": greedy_well_hist.tolist(),
    }
    return dataset, distill_data, stats


def train_student_from_mc(
    dataset: dict[str, np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
    seed: int,
    *,
    distill_data: dict[str, np.ndarray] | None = None,
    init_state_dict: dict[str, torch.Tensor] | None = None,
    stop_check: Any = None,
) -> tuple[tp.ConvRowTransformer, tp.ConvRowTransformer, dict[str, Any]] | None:
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    model = tp.build_tabula_rasa_model(
        args.target_model_size,
        args.max_lines,
        args.num_bins,
        start_level=args.start_level,
        fixed_level=args.fixed_level,
        value_mode=args.value_mode,
    ).to(device)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    fe = tp.BoardFeatureExtractor().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    rows = dataset["rows"]
    piece = dataset["piece"]
    lines = dataset["lines"]
    level = dataset["level"]
    target = dataset["target"]
    n_samples = int(target.shape[0])

    use_distill = (
        distill_data is not None
        and int(args.distill_decisions) > 0
        and float(args.distill_weight) > 0.0
        and int(distill_data["prev_piece"].shape[0]) > 0
    )
    nes_prob_t = tp.get_nes_transition_tensor(device) if use_distill else None
    n_distill = int(distill_data["prev_piece"].shape[0]) if use_distill and distill_data is not None else 0
    v_max_f = float(model.head.v_max)

    dis_arr_all = (
        distill_data["disagreed"]
        if (use_distill and distill_data is not None and "disagreed" in distill_data)
        else None
    )
    dis_idx = np.flatnonzero(dis_arr_all != 0).astype(np.int64) if dis_arr_all is not None else np.empty(0, dtype=np.int64)
    agr_idx = np.flatnonzero(dis_arr_all == 0).astype(np.int64) if dis_arr_all is not None else np.empty(0, dtype=np.int64)
    use_dis_balance = (
        use_distill
        and float(args.distill_disagree_frac) > 0.0
        and dis_idx.size > 0
        and agr_idx.size > 0
    )

    t0 = time.time()
    loss_first = 0.0
    loss_last = 0.0
    kl_first = 0.0
    kl_last = 0.0
    agree_first = 0.0
    agree_last = 0.0
    dis_agree_first_sum = 0.0
    dis_agree_first_n = 0
    dis_agree_last_sum = 0.0
    dis_agree_last_n = 0
    window = max(1, min(200, args.train_steps // 5))
    cold_ema_ramp = init_state_dict is None
    mc_w = float(args.mc_weight)
    for step in range(1, args.train_steps + 1):
        if stop_check is not None and stop_check():
            return None
        prog = float(step - 1) / float(max(1, args.train_steps - 1))
        lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        idx = np_rng.integers(0, n_samples, size=args.batch_size)
        in_first_win = step <= window
        in_last_win = step > args.train_steps - window
        track_win = in_first_win or in_last_win
        agree_v = 0.0
        dis_agree_t: torch.Tensor | None = None
        agree_t: torch.Tensor | None = None
        if not use_distill or distill_data is None:
            batch = (rows[idx], piece[idx], lines[idx], level[idx], target[idx])
            lv = tp.train_step(
                model, fe, optimizer, batch, args.max_lines, device, bool(args.bf16), args.grad_clip
            )
            kl_v = 0.0
        else:
            b_dec = min(int(args.distill_batch_decisions), n_distill)
            if use_dis_balance:
                frac = float(args.distill_disagree_frac)
                n_dis = int(round(b_dec * frac))
                if 0.0 < frac < 1.0 and b_dec >= 2:
                    n_dis = max(1, min(b_dec - 1, n_dis))
                else:
                    n_dis = max(0, min(b_dec, n_dis))
                n_agr = b_dec - n_dis
                parts = []
                if n_dis > 0:
                    parts.append(dis_idx[np_rng.integers(0, dis_idx.size, size=n_dis)])
                if n_agr > 0:
                    parts.append(agr_idx[np_rng.integers(0, agr_idx.size, size=n_agr)])
                d_idx = np.concatenate(parts, axis=0)
            else:
                d_idx = np_rng.integers(0, n_distill, size=b_dec)
            d_off = distill_data["offsets"]
            d_starts = d_off[d_idx]
            d_ends = d_off[d_idx + 1]
            d_lens = d_ends - d_starts
            max_k = int(d_lens.max())
            d_prev_p = distill_data["prev_piece"][d_idx]

            flat_idx = np.concatenate([np.arange(s, e, dtype=np.int32) for s, e in zip(d_starts, d_ends)])
            n_cand = int(flat_idx.shape[0])
            row_id = np.repeat(np.arange(b_dec, dtype=np.int64), d_lens)
            col_id = np.concatenate([np.arange(ln, dtype=np.int64) for ln in d_lens])
            cand_prev_p = np.repeat(d_prev_p, d_lens)

            c_term = distill_data["terminal"][flat_idx]
            c_hit = distill_data["hit_cap"][flat_idx]
            nt_pos = np.flatnonzero(c_term == 0)
            n_nt = int(nt_pos.shape[0])
            b_mc = int(idx.shape[0])

            model.train()
            optimizer.zero_grad(set_to_none=True)
            if n_nt > 0:
                nt_flat = flat_idx[nt_pos]
                raw_b = b_mc + n_nt
                # Bucket combined batch to multiples of 128 on MPS using real dataset boards for
                # padding so BatchNorm2d stats stay authentic while avoiding MPSGraph recompiles.
                b_bucket = ((raw_b + 127) // 128) * 128
                pad_n = b_bucket - raw_b
                if pad_n > 0:
                    pad_idx = np_rng.integers(0, n_samples, size=pad_n)
                    comb_rows = np.concatenate([rows[idx], distill_data["rows"][nt_flat], rows[pad_idx]], axis=0)
                    comb_lines = np.concatenate([lines[idx], distill_data["lines"][nt_flat], lines[pad_idx]], axis=0)
                    comb_level = np.concatenate([level[idx], distill_data["level"][nt_flat], level[pad_idx]], axis=0)
                else:
                    comb_rows = np.concatenate([rows[idx], distill_data["rows"][nt_flat]], axis=0)
                    comb_lines = np.concatenate([lines[idx], distill_data["lines"][nt_flat]], axis=0)
                    comb_level = np.concatenate([level[idx], distill_data["level"][nt_flat]], axis=0)
            else:
                comb_rows = rows[idx]
                comb_lines = lines[idx]
                comb_level = level[idx]

            inp = tp.build_raw_inputs(fe, comb_rows, comb_lines, comb_level, args.max_lines, device)
            p_t = torch.from_numpy(piece[idx]).to(device=device, dtype=torch.long)
            t_t = torch.from_numpy(target[idx]).to(device=device, dtype=torch.float32)

            if bool(args.bf16) and device.type == "mps":
                with torch.autocast("mps", dtype=torch.bfloat16):
                    feat = model._encode_features(inp)
                logits = model.head.forward_logits(feat.float())
            else:
                feat = model._encode_features(inp)
                logits = model.head.forward_logits(feat)

            logits_mc = logits[:b_mc]
            idx_p = p_t.view(-1, 1, 1).expand(-1, 1, logits_mc.shape[-1])
            sel_logits = logits_mc.gather(1, idx_p).squeeze(1)
            target_probs = model.head.target_probs(t_t)
            loss_mc = -(target_probs * F.log_softmax(sel_logits, dim=-1)).sum(dim=-1).mean()

            loss_kl_t: torch.Tensor | None = None
            if n_nt > 0:
                logits_nt = logits[b_mc : b_mc + n_nt]
                # Clamp per-head BEFORE NES weighting to match infer_values semantics while keeping
                # gradients live around 0.0 at neutral init and preventing deep negative head sinks.
                v_all7_nt = model.head.expected_from_logits(logits_nt).clamp(min=-0.25, max=v_max_f)
                nt_pp_t = torch.from_numpy(cand_prev_p[nt_pos]).to(device=device, dtype=torch.long)
                if args.value_mode == "next_piece":
                    assert nes_prob_t is not None
                    v_nt = (nes_prob_t[nt_pp_t] * v_all7_nt).sum(dim=1)
                else:
                    v_nt = v_all7_nt.gather(1, nt_pp_t.unsqueeze(1)).squeeze(1)

                base_v = np.zeros(n_cand, dtype=np.float32)
                base_v[(c_term == 1) & (c_hit == 0)] = tp.DEAD_SPAWN_TIEBREAK
                v_cont = torch.from_numpy(base_v).to(device=device)
                nt_pos_t = torch.from_numpy(nt_pos.astype(np.int64)).to(device=device)
                v_cont = v_cont.index_copy(0, nt_pos_t, v_nt)

                q_s_flat = torch.from_numpy(distill_data["reward_teq"][flat_idx]).to(device=device) + v_cont
                q_t_flat = torch.from_numpy(distill_data["q_teacher"][flat_idx]).to(device=device)
                row_id_t = torch.from_numpy(row_id).to(device=device)
                col_id_t = torch.from_numpy(col_id).to(device=device)

                k_bucket = max(32, ((max_k + 15) // 16) * 16)
                valid_pad = torch.zeros((b_dec, k_bucket), device=device, dtype=torch.bool)
                valid_pad[row_id_t, col_id_t] = True
                q_t_pad = torch.full((b_dec, k_bucket), -1e9, device=device, dtype=torch.float32)
                q_t_pad[row_id_t, col_id_t] = q_t_flat
                q_s_pad = torch.full((b_dec, k_bucket), -1e9, device=device, dtype=torch.float32)
                q_s_pad = q_s_pad.index_put((row_id_t, col_id_t), q_s_flat)

                q_t_max = q_t_pad.max(dim=1, keepdim=True).values
                q_s_max = q_s_pad.max(dim=1, keepdim=True).values.detach()
                neg_mask = torch.full_like(q_t_pad, -1e4)
                q_t_scaled = torch.where(
                    valid_pad, (q_t_pad - q_t_max) / float(args.distill_temp_teacher), neg_mask
                )
                q_s_scaled = torch.where(
                    valid_pad, (q_s_pad - q_s_max) / float(args.distill_temp_student), neg_mask
                )
                log_p_t = F.log_softmax(q_t_scaled, dim=1)
                log_p_s = F.log_softmax(q_s_scaled, dim=1)
                zeros_pad = torch.zeros_like(log_p_t)
                p_t_safe = torch.where(valid_pad, log_p_t.exp(), zeros_pad)
                log_p_t_safe = torch.where(valid_pad, log_p_t, zeros_pad)
                log_p_s_safe = torch.where(valid_pad, log_p_s, zeros_pad)
                loss_kl_t = (p_t_safe * (log_p_t_safe - log_p_s_safe)).sum(dim=1).mean()
                loss = mc_w * loss_mc + float(args.distill_weight) * loss_kl_t
                if track_win:
                    with torch.no_grad():
                        match_vec = (q_t_pad.argmax(dim=1) == q_s_pad.argmax(dim=1)).float()
                        agree_t = match_vec.mean()
                        if dis_arr_all is not None:
                            dis_mask_np = dis_arr_all[d_idx] != 0
                            if np.any(dis_mask_np):
                                dis_mask_t = torch.from_numpy(dis_mask_np).to(device=device)
                                dis_agree_t = match_vec[dis_mask_t].mean()
            else:
                loss = mc_w * loss_mc

            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            lv = float(loss_mc.item())
            kl_v = float(loss_kl_t.item()) if loss_kl_t is not None else 0.0
            if not (math.isfinite(lv) and math.isfinite(kl_v)):
                raise RuntimeError(f"Non-finite warmstart loss detected: mc={lv}, kl={kl_v}")
            if agree_t is not None:
                agree_v = float(agree_t.item())
            if dis_agree_t is not None:
                dv = float(dis_agree_t.item())
                if in_first_win:
                    dis_agree_first_sum += dv
                    dis_agree_first_n += 1
                if in_last_win:
                    dis_agree_last_sum += dv
                    dis_agree_last_n += 1

        tp.update_ema(ema_model, model, args.ema_decay, step, cold_start_ramp=cold_ema_ramp)
        if in_first_win:
            loss_first += lv / window
            kl_first += kl_v / window
            agree_first += agree_v / window
        if in_last_win:
            loss_last += lv / window
            kl_last += kl_v / window
            agree_last += agree_v / window

    elapsed = time.time() - t0
    info = {
        "train_steps": args.train_steps,
        "train_sec": round(elapsed, 1),
        "ms_per_opt": round(1000.0 * elapsed / max(1, args.train_steps), 2),
        "init_from_teacher": bool(init_state_dict is not None),
        "mc_weight": mc_w,
        "loss_start": round(loss_first, 4),
        "loss_end": round(loss_last, 4),
        "kl_start": round(kl_first, 4),
        "kl_end": round(kl_last, 4),
        "top1_agree_start_pct": round(100.0 * agree_first, 1),
        "top1_agree_end_pct": round(100.0 * agree_last, 1),
        "disagree_top1_start_pct": round(100.0 * dis_agree_first_sum / dis_agree_first_n, 1) if dis_agree_first_n else None,
        "disagree_top1_end_pct": round(100.0 * dis_agree_last_sum / dis_agree_last_n, 1) if dis_agree_last_n else None,
        "distill_decisions_used": n_distill if use_distill else 0,
        "distill_disagree_used": int(dis_idx.size) if use_dis_balance else 0,
        "target_mean_teq": round(float(target.mean()), 3),
        "target_p95_teq": round(float(np.percentile(target, 95)), 3),
        "target_zero_pct": round(float(100.0 * np.mean(target <= 1e-6)), 2),
    }
    return model, ema_model, info


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MC Rollout Warm-Starter for Option A Tabula Rasa RL")
    p.add_argument("--suite-name", default="l19_100l_warmstart_c0_c9")
    p.add_argument("--out-dir", default="experimental/tabula_rasa_pilot/runs")
    p.add_argument("--teacher-arms", required=True, help="name:well:ckpt_path,...")
    p.add_argument("--target-model-size", choices=list(tp.VALID_MODEL_SIZES), default="m")
    p.add_argument("--value-mode", choices=list(tp.VALID_VALUE_MODES), default="next_piece")
    p.add_argument("--start-level", type=int, default=19)
    lvl_grp = p.add_mutually_exclusive_group()
    lvl_grp.add_argument("--fixed-level", dest="fixed_level", action="store_true", default=True)
    lvl_grp.add_argument("--no-fixed-level", dest="fixed_level", action="store_false")
    p.add_argument("--max-lines", type=int, default=100)
    p.add_argument("--max-pieces", type=int, default=1000)
    p.add_argument("--eval-max-pieces", type=int, default=800)
    p.add_argument("--num-bins", type=int, default=160)
    p.add_argument("--num-games", type=int, default=256)
    p.add_argument("--rollout-games", type=int, default=2560)
    p.add_argument("--min-tau", type=float, default=0.02)
    p.add_argument("--max-tau", type=float, default=0.30)
    p.add_argument("--boltz-top-k", type=int, default=5)
    p.add_argument("--explore-max-prefix", type=int, default=140, help="Max greedy prefix moves before 1..K exploration")
    p.add_argument("--explore-min-k", type=int, default=1)
    p.add_argument("--explore-max-k", type=int, default=5)
    p.add_argument("--train-steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--mc-weight", type=float, default=1.0, help="Weight on MC HL-Gauss value loss")
    p.add_argument("--distill-decisions", type=int, default=24000, help="Teacher candidate decisions for Q-KL distillation (0=off)")
    p.add_argument("--distill-batch-decisions", type=int, default=20, help="Teacher decisions per train step for Q-KL")
    p.add_argument("--distill-weight", type=float, default=2.0, help="Weight on teacher Q-softmax KL ranking loss")
    p.add_argument("--distill-temp-teacher", type=float, default=0.08, help="Teacher Q-softmax temperature (Teq)")
    p.add_argument("--distill-temp-student", type=float, default=0.12, help="Student Q-softmax temperature (Teq)")
    p.add_argument("--teacher-search-mode", choices=list(VALID_TEACHER_SEARCH_MODES), default="1ply")
    p.add_argument("--teacher-ply2-top-k", type=int, default=5, help="Ply-1 contenders expanded at 2-ply (0=all)")
    p.add_argument("--stitch-margin", type=float, default=0.02, help="Min gap below min(Q2_topK) for rejected moves")
    p.add_argument("--distill-disagree-frac", type=float, default=0.0, help="Fraction of KL batch from 2ply!=1ply moves")
    p.add_argument("--init-student-from-teacher", action="store_true", help="Warm-start student & EMA from teacher")
    p.add_argument("--save-harvest", action="store_true", help="Persist harvest_data.npz per arm before training")
    p.add_argument("--reuse-harvest-dir", default="", help="Load cached <arm>/harvest_data.npz from existing suite dir")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--max-infer-batch", type=int, default=6144)
    p.add_argument("--eval-games", type=int, default=128)
    p.add_argument("--seed", type=int, default=2001)
    p.add_argument("--eval-seed", type=int, default=90000000)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    arm_specs = validate_warmstart_args(args)

    suite_dir = (tp.REPO_ROOT / args.out_dir / args.suite_name).resolve()
    # Pre-validate collisions, teacher checkpoints, and any cached harvests BEFORE --overwrite deletes anything.
    input_paths = [p for _, _, p in arm_specs]
    reuse_dir: Path | None = None
    if args.reuse_harvest_dir:
        reuse_dir = Path(args.reuse_harvest_dir).expanduser().resolve()
        input_paths.append(reuse_dir)
        for name, _, _ in arm_specs:
            input_paths.append(reuse_dir / name / "harvest_data.npz")
            input_paths.append(reuse_dir / name / "harvest_stats.json")
    check_no_input_overwrite_collision(suite_dir, input_paths, bool(args.overwrite))
    preloaded_ckpts = {
        name: load_and_validate_teacher_ckpt(p, args, target_well=well)
        for name, well, p in arm_specs
    }
    if reuse_dir is not None:
        for name, well, _ in arm_specs:
            validate_harvest_stats_file(reuse_dir / name, expected_well=well, args=args)

    tp.check_or_clean_run_dir(
        suite_dir, overwrite=bool(args.overwrite), extra_subdirs=[n for n, _, _ in arm_specs]
    )
    suite_dir.mkdir(parents=True, exist_ok=True)

    stop_signum = 0

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_signum
        stop_signum = signum
        signal.signal(signum, signal.SIG_DFL)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = tp.load_env_lib()
    fe = tp.BoardFeatureExtractor().to(device)
    score_unit = tp.score_unit_for_level(args.start_level)

    summary_arms: list[dict[str, Any]] = []
    t_all = time.time()

    for idx, (name, target_well, teacher_path) in enumerate(arm_specs):
        if stop_signum != 0:
            break
        arm_seed = int(args.seed) + idx * 100003
        arm_dir = suite_dir / name
        arm_dir.mkdir(parents=True, exist_ok=True)

        if reuse_dir is not None:
            print(
                f"\n[warmstart] arm={name} (well {f'c{target_well}' if target_well >= 0 else 'free'}) "
                f"loading cached harvest from {reuse_dir / name}...",
                flush=True,
            )
            dataset, distill_data, r_stats = load_harvest_npz(
                reuse_dir / name, expected_well=target_well, args=args
            )
        else:
            print(
                f"\n[warmstart] arm={name} (well {f'c{target_well}' if target_well >= 0 else 'free'}) "
                f"collecting >= {args.rollout_games:,} unseeded L{args.start_level} {args.max_lines}L games "
                f"(search={args.teacher_search_mode}"
                + (f", k1={args.teacher_ply2_top_k}" if args.teacher_search_mode == "2ply" else "")
                + f") from {teacher_path.name}...",
                flush=True,
            )
            res_col = collect_teacher_mc_dataset(
                lib, fe, teacher_path, args, device, arm_seed,
                teacher_ckpt=preloaded_ckpts[name], target_well=target_well,
                stop_check=lambda: stop_signum != 0,
            )
            if res_col is None:
                break
            dataset, distill_data, r_stats = res_col
            if bool(args.save_harvest):
                save_harvest_npz(dataset, distill_data, r_stats, arm_dir)

        tw_teacher = tp.format_well_hist(np.asarray(r_stats["greedy_tetris_well_hist"], dtype=np.int64))
        dis_str = (
            f", disagree={r_stats.get('distill_disagree_kept', 0):,} ({r_stats.get('distill_disagree_pct', 0.0):.1f}%)"
            f", dedup={r_stats.get('dedup_ratio', 1.0):.2f}x"
            if args.teacher_search_mode == "2ply" or r_stats.get("teacher_search_mode") == "2ply"
            else ""
        )
        print(
            f"[warmstart] arm={name} teacher {args.max_lines}L greedy ({r_stats['greedy_games']}g): "
            f"mean={r_stats['greedy_mean_score']:,.0f} med={r_stats['greedy_median_score']:,.0f} "
            f"surv={r_stats['greedy_surv_pct']:.1f}% trt={r_stats['greedy_trt_pct']:.1f}% "
            f"well=[{tw_teacher}] | kept={r_stats['kept_transitions']:,}/{r_stats['total_transitions']:,} "
            f"(greedy={r_stats['kept_greedy_transitions']:,}, explore={r_stats['kept_explore_transitions']:,}, "
            f"{100.0 * r_stats['kept_frac']:.1f}%), distill_dec={r_stats['distill_decisions']:,}{dis_str} "
            f"in {r_stats['rollout_sec']}s",
            flush=True,
        )

        init_sd = None
        if bool(args.init_student_from_teacher):
            ck_t = preloaded_ckpts[name]
            init_sd = ck_t["ema_state_dict"] if "ema_state_dict" in ck_t else ck_t["state_dict"]

        res_tr = train_student_from_mc(
            dataset, args, device, arm_seed + 555, distill_data=distill_data,
            init_state_dict=init_sd, stop_check=lambda: stop_signum != 0,
        )
        del dataset, distill_data
        if res_tr is None:
            break
        model, ema_model, tr_info = res_tr
        dis_top1_str = (
            f" dis_top1 {tr_info['disagree_top1_start_pct']}% -> {tr_info['disagree_top1_end_pct']}%"
            if tr_info["disagree_top1_start_pct"] is not None
            else ""
        )
        print(
            f"[warmstart] arm={name} trained conv_row_{args.target_model_size} ({args.value_mode}, "
            f"init={'teacher' if tr_info['init_from_teacher'] else 'cold'}, mc_w={tr_info['mc_weight']}, "
            f"hl=[{model.head.v_min:.2f},{model.head.v_max:.2f}]x{args.num_bins}) "
            f"{tr_info['train_steps']:,} steps in {tr_info['train_sec']}s ({tr_info['ms_per_opt']}ms/opt) "
            f"mc_loss {tr_info['loss_start']} -> {tr_info['loss_end']} "
            f"kl {tr_info['kl_start']} -> {tr_info['kl_end']} "
            f"top1 {tr_info['top1_agree_start_pct']}% -> {tr_info['top1_agree_end_pct']}%{dis_top1_str} "
            f"(target mean={tr_info['target_mean_teq']} Teq, zero={tr_info['target_zero_pct']}%)",
            flush=True,
        )

        ood_ema = evaluate_ood_probes(
            ema_model, fe, max_lines=args.max_lines, start_level=args.start_level,
            device=device, max_batch=args.max_infer_batch, use_bf16=bool(args.bf16),
            value_mode=args.value_mode, target_well=target_well,
            fixed_level=bool(args.fixed_level),
        )
        print(
            f"[warmstart] arm={name} OOD(ema): empty={ood_ema['empty']:.2f} H6={ood_ema['clean_H6']:.2f} "
            f"3hH6={ood_ema['3hole_H6']:.2f} H8={ood_ema['clean_H8']:.2f} H12={ood_ema['clean_H12']:.2f} "
            f"H14={ood_ema['clean_H14']:.2f} H16={ood_ema['clean_H16']:.2f} spH18={ood_ema['spire_H18']:.2f} "
            f"pass={ood_ema['ood_pass']}",
            flush=True,
        )

        ev_on = tp.run_greedy_eval(
            lib, model, fe, args.eval_games, args.max_lines, args.eval_max_pieces, args.eval_seed,
            device, args.max_infer_batch, bool(args.bf16),
            start_level=args.start_level, fixed_level=args.fixed_level,
            score_unit=score_unit, value_mode=args.value_mode, stop_check=lambda: stop_signum != 0,
        )
        if ev_on is None:
            del model, ema_model
            break
        ev_ema = tp.run_greedy_eval(
            lib, ema_model, fe, args.eval_games, args.max_lines, args.eval_max_pieces, args.eval_seed,
            device, args.max_infer_batch, bool(args.bf16),
            start_level=args.start_level, fixed_level=args.fixed_level,
            score_unit=score_unit, value_mode=args.value_mode, stop_check=lambda: stop_signum != 0,
        )
        if ev_ema is None:
            del model, ema_model
            break

        tw_ema = tp.format_well_hist(np.asarray(ev_ema["tetris_well_hist"], dtype=np.int64))
        print(
            f"[warmstart] arm={name} student {args.eval_games}g eval: "
            f"online={ev_on['mean_score']:,.0f} | ema={ev_ema['mean_score']:,.0f} ± {ev_ema['se_score']:,.0f} "
            f"med={ev_ema['median_score']:,.0f} surv={ev_ema['surv_pct']:.1f}% trt={ev_ema['trt_pct']:.1f}% "
            f"well=[{tw_ema}]",
            flush=True,
        )

        ckpt_payload = {
            "arm_name": name,
            "target_well": target_well,
            "phase": 2,
            "phase2_opt_steps": 0,
            "opt_steps": 0,
            "bootstrap_train_steps": args.train_steps,
            "model_size": args.target_model_size,
            "value_mode": args.value_mode,
            "max_lines": args.max_lines,
            "start_level": args.start_level,
            "fixed_level": bool(args.fixed_level),
            "num_bins": args.num_bins,
            "v_min": float(model.head.v_min),
            "v_max": float(model.head.v_max),
            "state_dict": tp._cpu_state_dict(model),
            "ema_state_dict": tp._cpu_state_dict(ema_model),
            "teacher_rollout": r_stats,
            "train_info": tr_info,
            "eval_online": ev_on,
            "eval_ema": ev_ema,
            "ood_ema": ood_ema,
        }
        ckpt_out = arm_dir / "init_warmstart.pt"
        tp.atomic_torch_save(ckpt_payload, ckpt_out)
        summary_arms.append(
            {
                "arm": name,
                "target_well": target_well,
                "ckpt_path": str(ckpt_out),
                "teacher_rollout": r_stats,
                "train_info": tr_info,
                "eval_online": ev_on,
                "eval_ema": ev_ema,
                "ood_ema": ood_ema,
            }
        )
        # Incremental atomic summary persistence after every completed arm.
        tp.atomic_json_save(
            {
                "suite_name": args.suite_name,
                "wall_sec": round(time.time() - t_all, 1),
                "args": vars(args),
                "arms": summary_arms,
            },
            suite_dir / "warmstart_summary.json",
        )
        del model, ema_model
        if device.type == "mps":
            torch.mps.empty_cache()

    if stop_signum != 0:
        print(f"[warmstart] Interrupted (signal {stop_signum}) after {len(summary_arms)} arm(s)", flush=True)
        raise SystemExit(128 + stop_signum)
    print(f"\n[warmstart] Done in {(time.time() - t_all) / 60.0:.1f}m -> {suite_dir}", flush=True)


if __name__ == "__main__":
    main()
