#!/usr/bin/env python3
"""Tier 0 Audit, Tier 1B Uniform-Start CRN Micro-Episodes & Tier 2 Paired Evaluator.

Implements the locked evaluation harness specified in `docs/nn_hard_rules.md`:
- `build-bank`: Builds a fixed neutral start bank sampled uniformly across the
  full line horizon [0, max_lines - 1] from clean production-search games.
- `run-arm`: Evaluates a single EMA checkpoint (+ optional frozen DeltaDasNet and
  Level 29 seam) either on a start bank for `H` pieces (Tier 1B) or on full games
  from line 0 (Tier 1A / Tier 2), caching exact per-game outcomes and surviving
  terminal states for exact paired reuse.
- `adjudicate`: Pairs two cached Tier 1B micro-episode runs (Champion A vs.
  Candidate B), verifies bit-exact CRN piece-stream alignment, and scores
  surviving terminal boards under both `V_A` and `V_B` (reporting `Δ_sym`,
  `Δ_VA`, `Δ_VB`, sign agreement, raw score delta, survival/TRT/lowD deltas,
  and line-tercile / outcome-pair decompositions).
- `pair-full`: Pairs cached Tier 1A / Tier 2 full-game runs (supporting multi-shard
  contiguous `N1 -> N_max` pooling) and applies the 3-zone sequential rule.
- `tier0-audit`: Fast (< 15s) diagnostic gate covering held-out full-DAS validation
  (sibling MAE, top-1, regret, height/level-bucketed burn & ΔH), exhaustive
  instant-dead anchor audit, full-horizon empty-board monotonicity, and canonical /
  tall-slab OOD probes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent.parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import deep_search as ds
import delta_das as dd
import distill_2ply as d2p
import train_pilot as tp


DEFAULT_SEAM_CKPT = str(
    _SCRIPT_DIR / "runs/l29_dasqt_rc_s_seam_xgrav/free/latest.pt"
)
DEFAULT_DEAD_ANCHOR_NPZ = str(
    _SCRIPT_DIR / "runs/2026-12-31_rt18_phase4/clean_instant_dead_anchor_rt18_u230.npz"
)
DEFAULT_VAL_HARVEST_NPZ = str(
    _SCRIPT_DIR / "runs/2026-12-31_rt18_phase4/h_rt18_u230_ei1_k0_nnb_320g.npz"
)

_NES_BASE_POINTS_TO_LC = {0: 0, 40: 1, 100: 2, 300: 3, 1200: 4}


def _dump_strict_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, allow_nan=False) + "\n"


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_str)


def _validate_input_speed(input_speed: str) -> None:
    if input_speed not in tp.INPUT_SPEED_TO_CODE:
        raise ValueError(
            f"Unsupported input_speed={input_speed!r} (expected one of {tp.VALID_INPUT_SPEEDS})"
        )


def _board_max_heights(rows_u16: np.ndarray) -> np.ndarray:
    """Returns stack height in [0..20] for each board (rows_u16 shape (N, 20))."""
    n = int(rows_u16.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.int32)
    nonzero = rows_u16 != 0
    has_any = nonzero.any(axis=1)
    first_nz = np.argmax(nonzero, axis=1)
    return np.where(has_any, tp.BOARD_ROWS - first_nz, 0).astype(np.int32)


def _recover_lines_cleared(
    imm_teq: np.ndarray,
    post_level: np.ndarray,
    score_unit: float,
) -> np.ndarray:
    """Recovers exact lines cleared in {0, 1, 2, 3, 4} from NES immediate clear reward."""
    pts = np.rint(imm_teq.astype(np.float64) * float(score_unit)).astype(np.int64)
    lv_mult = post_level.astype(np.int64) + 1
    lc = np.zeros(pts.shape[0], dtype=np.int32)
    nz = np.flatnonzero(pts > 0)
    for i in nz:
        base = int(round(float(pts[i]) / float(lv_mult[i])))
        if base not in _NES_BASE_POINTS_TO_LC:
            raise ValueError(
                f"Cannot decode NES clear reward pts={int(pts[i])} at level={int(post_level[i])} "
                f"(base={base})"
            )
        lc[i] = _NES_BASE_POINTS_TO_LC[base]
    return lc


def load_eval_arm(
    ckpt_path: str | Path,
    *,
    fe: tp.BoardFeatureExtractor | None = None,
    delta_das_ckpt: str = "",
    seam_ckpt: str = "",
    seam_max_teq_override: float | None = None,
    input_speed: str = "das_qt_rt18",
    start_level: int = 18,
    fixed_level: bool = False,
    base_lines: int = 0,
    max_lines: int = 230,
    rem_horizon: int | None = None,
    stationary: bool = False,
    device: torch.device,
    max_batch: int = 4096,
    fp16_trunk: bool = True,
    allow_cross_speed_delta_das: bool = True,
) -> tuple[Any, dict[str, Any], tp.SeamPayoutEvaluator | None, float]:
    """Loads final EMA checkpoint (+ optional frozen DeltaDasNet and seam) for eval.

    Always loads `ema_state_dict` (falling back to `state_dict` only if absent,
    never selecting intermediate snapshots).
    """
    _validate_input_speed(input_speed)
    if max_batch <= 0:
        raise ValueError(f"max_batch must be > 0, got {max_batch}")
    ck_path = Path(ckpt_path).expanduser().resolve()
    if not ck_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ck_path}")
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    state_key = "ema_state_dict" if "ema_state_dict" in ck else "state_dict"
    if state_key not in ck:
        raise KeyError(f"Checkpoint {ck_path} missing ema_state_dict/state_dict")

    model_size = str(ck["model_size"])
    value_mode = str(ck.get("value_mode", "next_piece"))
    num_bins = int(ck["num_bins"])
    v_min = float(ck["v_min"])
    v_max = float(ck["v_max"])
    ck_max_lines = int(ck["max_lines"])
    ck_start_level = int(ck["start_level"])
    ck_fixed_level = bool(ck["fixed_level"])
    ck_base_lines = int(ck.get("base_lines", 0) or 0)
    ck_stationary = bool(ck.get("stationary", False))
    ck_rem_h = 0 if ck_stationary else tp.resolve_rem_horizon(ck_max_lines, ck.get("rem_horizon"))
    eff_rem_h = 0 if stationary else tp.resolve_rem_horizon(max_lines, rem_horizon)
    eff_max_lines = 0 if stationary else max_lines

    if (
        ck_max_lines != eff_max_lines
        or ck_start_level != start_level
        or ck_fixed_level != fixed_level
        or ck_base_lines != base_lines
        or ck_stationary != stationary
        or ck_rem_h != eff_rem_h
    ):
        raise ValueError(
            f"Checkpoint regime mismatch for {ck_path}: "
            f"ckpt=(L{ck_start_level}, fixed={ck_fixed_level}, bl={ck_base_lines}, "
            f"ml={ck_max_lines}, rem={ck_rem_h}, stat={ck_stationary}) vs "
            f"req=(L{start_level}, fixed={fixed_level}, bl={base_lines}, "
            f"ml={eff_max_lines}, rem={eff_rem_h}, stat={stationary})"
        )

    if "das_encoding" in ck and ck["das_encoding"] is not None:
        das_enc = str(ck["das_encoding"])
    elif "global_dim" in ck and ck["global_dim"] is not None:
        das_enc = tp.das_encoding_for_global_dim(int(ck["global_dim"]))
    else:
        das_enc = "legacy4" if bool(ck.get("use_das_globals", False)) else "none"
    use_das_glob_ck = das_enc != "none"

    base_model = tp.build_tabula_rasa_model(
        model_size,
        max_lines=eff_max_lines,
        num_bins=num_bins,
        start_level=start_level,
        fixed_level=fixed_level,
        base_lines=base_lines,
        value_mode=value_mode,
        stationary=stationary,
        hl_v_min=v_min,
        hl_v_max=v_max,
        use_das_globals=use_das_glob_ck,
        das_encoding=(das_enc if use_das_glob_ck else "legacy4"),
    ).to(device)
    base_model.load_state_dict(ck[state_key], strict=True)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    fe_dev = fe if fe is not None else tp.BoardFeatureExtractor().to(device)
    seam_eval: tp.SeamPayoutEvaluator | None = None
    use_das = tp.is_das_input_speed(input_speed)
    score_unit = float(tp.score_unit_for_level(start_level))
    if seam_ckpt:
        seam_path = Path(seam_ckpt).expanduser().resolve()
        seam_eval = tp.SeamPayoutEvaluator(
            seam_path,
            fe_dev,
            device,
            max_batch=max_batch,
            use_bf16=False,
        )
        seam_eval.validate_caller_regime(
            start_level,
            fixed_level,
            base_lines,
            max_lines,
            caller_input_speed=input_speed,
            caller_use_das=use_das,
            caller_name="eval_crn_micro.load_eval_arm",
        )
        eff_seam_max_teq = float(seam_eval.seam_max_teq_in_units(score_unit))
    elif seam_max_teq_override is not None:
        eff_seam_max_teq = float(seam_max_teq_override)
    else:
        eff_seam_max_teq = float(ck.get("seam_max_teq") or 0.0)

    dd_meta: dict[str, Any] | None = None
    model: Any = base_model
    if delta_das_ckpt:
        regime_meta = {
            "input_speed": input_speed,
            "start_level": start_level,
            "fixed_level": fixed_level,
            "base_lines": base_lines,
            "max_lines": eff_max_lines,
            "rem_horizon": eff_rem_h,
            "stationary": stationary,
            "seam_max_teq": eff_seam_max_teq,
        }
        model, dd_meta = dd.load_and_wrap_delta_das(
            base_model,
            delta_das_ckpt,
            regime_meta,
            device,
            allow_cross_speed=allow_cross_speed_delta_das,
        )
    elif use_das and das_enc == "none":
        raise ValueError(
            f"DAS-free checkpoint {ck_path} requires --delta-das-ckpt under input_speed={input_speed!r}"
        )

    if fp16_trunk and device.type in ("mps", "cuda"):
        model.enable_fp16_trunk_inference()

    # Compute V(empty, L0, start_level, das=16) as a clean scale-reference scalar.
    r0 = np.zeros((1, tp.BOARD_ROWS), dtype=np.uint16)
    l0 = np.zeros(1, dtype=np.int32)
    lv0 = np.array([start_level], dtype=np.int32)
    d0 = np.array([tp.DAS_MAX_CHARGE], dtype=np.uint8) if tp.model_accepts_das_input(model) else None
    v7_0 = tp.infer_all7_values(
        model,
        fe_dev,
        r0,
        l0,
        lv0,
        eff_max_lines,
        device,
        max_batch=128,
        use_bf16=False,
        rem_horizon=eff_rem_h,
        stationary=stationary,
        das_u8=d0,
    )
    v_l0_teq = float(v7_0[0].mean())

    meta = {
        "ckpt": str(ck_path),
        "weights_kind": state_key,
        "model_size": model_size,
        "value_mode": value_mode,
        "das_encoding": das_enc,
        "num_bins": num_bins,
        "v_min": v_min,
        "v_max": v_max,
        "delta_das_ckpt": str(Path(delta_das_ckpt).expanduser().resolve()) if delta_das_ckpt else "",
        "delta_das_input_speed": str(dd_meta.get("input_speed", "")) if dd_meta else "",
        "seam_ckpt": str(Path(seam_ckpt).expanduser().resolve()) if seam_ckpt else "",
        "seam_max_teq": eff_seam_max_teq,
        "v_l0_teq": round(v_l0_teq, 5),
        "fp16_trunk": bool(fp16_trunk and device.type in ("mps", "cuda")),
    }
    return model, meta, seam_eval, v_l0_teq


def build_uniform_start_bank(
    harvest_npz: str | Path,
    out_npz: str | Path,
    *,
    num_starts: int = 300,
    num_buckets: int = 23,
    max_lines: int = 230,
    start_level: int = 18,
    fixed_level: bool = False,
    base_lines: int = 0,
    input_speed: str = "das_qt_rt18",
    seed: int = 20270101,
    validate_env: bool = True,
) -> dict[str, Any]:
    """Builds a fixed neutral uniform-across-horizon start bank from clean games.

    Samples chosen non-terminal afterstates from `harvest_npz` uniformly across
    `num_buckets` equal line buckets covering `[0, max_lines - 1]`, deduplicating
    states and spreading draws across distinct games inside each bucket.
    """
    _validate_input_speed(input_speed)
    if num_starts <= 0:
        raise ValueError(f"num_starts must be > 0, got {num_starts}")
    if num_buckets <= 0 or num_buckets > max_lines:
        raise ValueError(f"Invalid num_buckets={num_buckets} for max_lines={max_lines}")

    src_path = Path(harvest_npz).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Harvest file not found: {src_path}")

    with np.load(str(src_path)) as d:
        b_rows = d["b_rows"].astype(np.uint16, copy=False)
        b_lines = d["b_lines"].astype(np.int32, copy=False)
        b_level = d["b_level"].astype(np.int32, copy=False)
        b_das = d["b_das"].astype(np.uint8, copy=False) if "b_das" in d.files else None
        b_is_clean = d["b_is_clean"].astype(np.uint8, copy=False)
        b_is_chosen = d["b_is_chosen"].astype(np.uint8, copy=False)
        b_game_id = d["b_game_id"].astype(np.int32, copy=False)
        d_term = d["d_term"].astype(np.uint8, copy=False)
        d_hit_cap = d["d_hit_cap"].astype(np.uint8, copy=False)
        d_offsets = d["d_offsets"].astype(np.int64, copy=False)
        d_prev_piece = d["d_prev_piece"].astype(np.uint8, copy=False)

    use_das = tp.is_das_input_speed(input_speed)
    if use_das and b_das is None:
        raise ValueError(f"Harvest {src_path} missing b_das required for {input_speed!r}")

    elig = np.flatnonzero(
        (b_is_clean == 1)
        & (b_is_chosen == 1)
        & (d_term == 0)
        & (d_hit_cap == 0)
        & (b_lines >= 0)
        & (b_lines < max_lines)
    )
    if elig.size < num_starts:
        raise ValueError(f"Only {elig.size} eligible clean states < requested {num_starts}")

    # Map each chosen board index to its parent decision index to recover exact prev_piece.
    dec_idx = np.searchsorted(d_offsets[1:], elig, side="right")
    if np.any(dec_idx < 0) or np.any(dec_idx >= d_prev_piece.size):
        raise RuntimeError("Decision offset lookup out of range")
    if np.any(elig < d_offsets[dec_idx]) or np.any(elig >= d_offsets[dec_idx + 1]):
        raise RuntimeError("Decision offset lookup mismatch")
    elig_prev = d_prev_piece[dec_idx]

    # Deduplicate on exact (rows, lines, level, das, prev_piece).
    seen: set[bytes] = set()
    uniq_pos: list[int] = []
    for k, idx in enumerate(elig):
        i = int(idx)
        key = (
            b_rows[i].tobytes()
            + int(b_lines[i]).to_bytes(2, "little", signed=False)
            + int(b_level[i]).to_bytes(1, "little", signed=False)
            + (int(b_das[i]) if b_das is not None else 16).to_bytes(1, "little", signed=False)
            + int(elig_prev[k]).to_bytes(1, "little", signed=False)
        )
        if key not in seen:
            seen.add(key)
            uniq_pos.append(k)
    u_pos = np.asarray(uniq_pos, dtype=np.int64)
    u_idx = elig[u_pos]
    u_prev = elig_prev[u_pos]
    u_lines = b_lines[u_idx]
    u_gid = b_game_id[u_idx]

    rng = np.random.default_rng(seed)
    edges = np.linspace(0, max_lines, num_buckets + 1, dtype=np.int32)
    base_q = num_starts // num_buckets
    rem_q = num_starts % num_buckets
    rem_buckets = set(np.linspace(0, num_buckets - 1, rem_q, dtype=np.int32).tolist()) if rem_q > 0 else set()
    quotas = [base_q + (1 if bi in rem_buckets else 0) for bi in range(num_buckets)]
    if sum(quotas) != num_starts:
        raise RuntimeError(f"Bucket quotas sum {sum(quotas)} != num_starts {num_starts}")

    picked_local: list[int] = []
    bucket_counts: list[int] = []
    for bi in range(num_buckets):
        lo = int(edges[bi])
        hi = int(edges[bi + 1])
        q = quotas[bi]
        in_b = np.flatnonzero((u_lines >= lo) & (u_lines < hi))
        if in_b.size < q:
            raise ValueError(f"Bucket [{lo}, {hi}) has only {in_b.size} unique states < quota {q}")
        by_game: dict[int, list[int]] = {}
        for pos in in_b:
            by_game.setdefault(int(u_gid[pos]), []).append(int(pos))
        game_keys = list(by_game.keys())
        rng.shuffle(game_keys)
        for gk in game_keys:
            rng.shuffle(by_game[gk])
        chosen_b: list[int] = []
        round_idx = 0
        while len(chosen_b) < q:
            added_any = False
            for gk in game_keys:
                lst = by_game[gk]
                if round_idx < len(lst):
                    chosen_b.append(lst[round_idx])
                    added_any = True
                    if len(chosen_b) == q:
                        break
            if not added_any:
                break
            round_idx += 1
        if len(chosen_b) != q:
            raise RuntimeError(f"Bucket [{lo}, {hi}) failed to fill quota {q}, got {len(chosen_b)}")
        picked_local.extend(chosen_b)
        bucket_counts.append(len(chosen_b))

    p_arr = np.asarray(picked_local, dtype=np.int64)
    rng.shuffle(p_arr)
    sel_idx = u_idx[p_arr]
    rows = np.ascontiguousarray(b_rows[sel_idx], dtype=np.uint16)
    lines = np.ascontiguousarray(b_lines[sel_idx], dtype=np.int32)
    level = np.ascontiguousarray(b_level[sel_idx], dtype=np.int32)
    prev_piece = np.ascontiguousarray(u_prev[p_arr], dtype=np.uint8)
    das = (
        np.ascontiguousarray(b_das[sel_idx], dtype=np.uint8)
        if b_das is not None
        else np.full(num_starts, tp.DAS_MAX_CHARGE, dtype=np.uint8)
    )
    game_id = np.ascontiguousarray(b_game_id[sel_idx], dtype=np.int32)

    n_imm_val = 0
    if validate_env:
        lib = tp.load_env_lib()
        with tp.CppBatchEnv(
            lib,
            num_starts,
            max_lines,
            800,
            seed_frac=0.0,
            seed=seed,
            start_level=start_level,
            fixed_level=fixed_level,
            base_lines=base_lines,
            input_speed=input_speed,
            stationary=False,
        ) as env:
            n_imm_val = env.reset_from_boards(
                seed, rows, lines, level, prev_piece, das=(das if use_das else None)
            )

    out_path = Path(out_npz).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        rows=rows,
        lines=lines,
        level=level,
        prev_piece=prev_piece,
        das=das,
        game_id=game_id,
    )
    bank_sha = _sha256_file(out_path)
    heights = _board_max_heights(rows)
    meta = {
        "bank_path": str(out_path),
        "bank_sha256": bank_sha,
        "source_harvest": str(src_path),
        "num_starts": int(num_starts),
        "num_buckets": int(num_buckets),
        "bucket_edges": [int(x) for x in edges.tolist()],
        "bucket_counts": bucket_counts,
        "max_lines": int(max_lines),
        "start_level": int(start_level),
        "fixed_level": bool(fixed_level),
        "base_lines": int(base_lines),
        "input_speed": str(input_speed),
        "seed": int(seed),
        "unique_games": int(np.unique(game_id).size),
        "mean_lines": round(float(lines.mean()), 2),
        "min_lines": int(lines.min()),
        "max_lines_seen": int(lines.max()),
        "mean_height": round(float(heights.mean()), 2),
        "h_ge_10_pct": round(float(100.0 * np.mean(heights >= 10)), 2),
        "h_ge_12_pct": round(float(100.0 * np.mean(heights >= 12)), 2),
        "low_das_pct": round(float(100.0 * np.mean(das < tp.DAS_FULL_THRESHOLD)), 2),
        "validate_immediate_dead": int(n_imm_val),
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(_dump_strict_json(meta))
    return meta


def run_arm_eval(
    *,
    ckpt: str,
    delta_das_ckpt: str = "",
    seam_ckpt: str = DEFAULT_SEAM_CKPT,
    out_npz: str,
    out_json: str = "",
    name: str = "arm",
    input_speed: str = "das_qt_rt18",
    depth: int = 2,
    k1: int = 0,
    ply2_mode: str = "nnb",
    seed: int = 92100000,
    num_games: int | None = None,
    start_bank_npz: str = "",
    horizon_pieces: int = 800,
    start_level: int = 18,
    fixed_level: bool = False,
    base_lines: int = 0,
    max_lines: int = 230,
    rem_horizon: int | None = None,
    stationary: bool = False,
    max_batch: int = 6144,
    max_parents_chunk: int = 1024,
    fp16_trunk: bool = True,
    device_str: str = "auto",
    progress_interval_sec: float = 60.0,
) -> dict[str, Any]:
    """Runs a single model arm on either a CRN start bank or full games and caches results."""
    _validate_input_speed(input_speed)
    if horizon_pieces <= 0:
        raise ValueError(f"horizon_pieces must be > 0, got {horizon_pieces}")
    if max_batch <= 0 or max_parents_chunk <= 0:
        raise ValueError(f"max_batch ({max_batch}) and max_parents_chunk ({max_parents_chunk}) must be > 0")
    if start_bank_npz and num_games is not None:
        raise ValueError("Specify either start_bank_npz OR num_games, not both")
    if not start_bank_npz:
        eff_num_games = 100 if num_games is None else int(num_games)
        if eff_num_games <= 0:
            raise ValueError(f"num_games must be > 0, got {eff_num_games}")
    else:
        eff_num_games = 0

    device = _resolve_device(device_str)
    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)
    fe = tp.BoardFeatureExtractor().to(device)
    eff_rem_h = 0 if stationary else tp.resolve_rem_horizon(max_lines, rem_horizon)
    score_unit = float(tp.score_unit_for_level(start_level))

    model, arm_meta, seam_eval, v_l0_teq = load_eval_arm(
        ckpt,
        fe=fe,
        delta_das_ckpt=delta_das_ckpt,
        seam_ckpt=seam_ckpt,
        input_speed=input_speed,
        start_level=start_level,
        fixed_level=fixed_level,
        base_lines=base_lines,
        max_lines=max_lines,
        rem_horizon=eff_rem_h,
        stationary=stationary,
        device=device,
        max_batch=max_batch,
        fp16_trunk=fp16_trunk,
    )

    init_boards = None
    bank_path_str = ""
    bank_sha = ""
    bank_start_lines: np.ndarray | None = None
    if start_bank_npz:
        bp = Path(start_bank_npz).expanduser().resolve()
        if not bp.is_file():
            raise FileNotFoundError(f"Start bank not found: {bp}")
        bank_path_str = str(bp)
        bank_sha = _sha256_file(bp)
        with np.load(str(bp)) as bd:
            b_rows = bd["rows"].astype(np.uint16, copy=True)
            b_lines = bd["lines"].astype(np.int32, copy=True)
            b_level = bd["level"].astype(np.int32, copy=True)
            b_prev = bd["prev_piece"].astype(np.uint8, copy=True)
            b_das = bd["das"].astype(np.uint8, copy=True) if "das" in bd.files else None
        eff_num_games = int(b_lines.shape[0])
        if eff_num_games <= 0:
            raise ValueError(f"Start bank {bp} is empty")
        bank_start_lines = b_lines
        if tp.is_das_input_speed(input_speed):
            if b_das is None:
                raise ValueError(f"Start bank {bp} missing 'das' array for {input_speed!r}")
            init_boards = (b_rows, b_lines, b_level, b_prev, b_das)
        else:
            init_boards = (b_rows, b_lines, b_level, b_prev)

    cfg = ds.DeepSearchConfig(
        name=name,
        depth=int(depth),
        k1=int(k1),
        dedup=True,
        max_parents_chunk=int(max_parents_chunk),
        ply2_mode=str(ply2_mode),
    )
    res = ds.run_deep_eval(
        lib,
        model,
        fe,
        cfg,
        num_games=eff_num_games,
        seed=int(seed),
        max_lines=0 if stationary else max_lines,
        eval_max_pieces=int(horizon_pieces),
        start_level=start_level,
        fixed_level=fixed_level,
        base_lines=base_lines,
        value_mode=str(arm_meta["value_mode"]),
        device=device,
        max_batch=max_batch,
        use_bf16=False,
        return_per_game_scores=True,
        return_terminal_states=True,
        progress_interval_sec=progress_interval_sec,
        init_boards=init_boards,
        seam_eval=seam_eval,
        rem_horizon=eff_rem_h,
        input_speed=input_speed,
        stationary=stationary,
    )

    out_npz_p = Path(out_npz).expanduser().resolve()
    out_npz_p.parent.mkdir(parents=True, exist_ok=True)
    save_arrays: dict[str, np.ndarray] = {
        "per_game_scores": res.pop("per_game_scores"),
        "per_game_topped_out": res.pop("per_game_topped_out"),
        "per_game_hit_cap": res.pop("per_game_hit_cap"),
        "per_game_lines": res.pop("per_game_lines"),
        "per_game_pieces": res.pop("per_game_pieces"),
        "per_game_seam_pts": res.pop("per_game_seam_pts"),
        "term_surv_mask": res.pop("term_surv_mask"),
        "term_rows": res.pop("term_rows"),
        "term_lines": res.pop("term_lines"),
        "term_level": res.pop("term_level"),
        "term_das": res.pop("term_das"),
        "term_next_piece": res.pop("term_next_piece"),
    }
    if "per_game_full_proxy" in res:
        save_arrays["per_game_full_proxy"] = res.pop("per_game_full_proxy")
    if bank_start_lines is not None:
        save_arrays["start_lines"] = bank_start_lines
    np.savez_compressed(str(out_npz_p), **save_arrays)

    summary = {
        "arm_meta": arm_meta,
        "eval_cfg": {
            "name": name,
            "input_speed": input_speed,
            "depth": int(depth),
            "k1": int(k1),
            "ply2_mode": str(ply2_mode),
            "seed": int(seed),
            "num_games": int(eff_num_games),
            "horizon_pieces": int(horizon_pieces),
            "start_level": int(start_level),
            "fixed_level": bool(fixed_level),
            "base_lines": int(base_lines),
            "max_lines": 0 if stationary else int(max_lines),
            "rem_horizon": int(eff_rem_h),
            "stationary": bool(stationary),
            "score_unit": score_unit,
            "start_bank_npz": bank_path_str,
            "start_bank_sha256": bank_sha,
        },
        "metrics": res,
        "out_npz": str(out_npz_p),
    }
    if seam_eval is not None and not start_bank_npz:
        realized_teq = float(res["mean_full_proxy"]) / score_unit
        summary["metrics"]["v_l0_teq"] = round(v_l0_teq, 4)
        summary["metrics"]["scale_gap_teq"] = round(realized_teq - v_l0_teq, 4)

    out_json_p = Path(out_json).expanduser().resolve() if out_json else out_npz_p.with_suffix(".json")
    out_json_p.parent.mkdir(parents=True, exist_ok=True)
    out_json_p.write_text(_dump_strict_json(summary))
    return summary


def _paired_stats(delta: np.ndarray) -> tuple[dict[str, Any], float]:
    """Computes paired summary stats (strict JSON-safe) and returns `(stats_dict, raw_z)`."""
    d = np.asarray(delta, dtype=np.float64)
    n = int(d.size)
    if n == 0:
        return (
            {"n": 0, "mean": 0.0, "se": 0.0, "z": 0.0, "median": 0.0, "wins": 0, "losses": 0, "ties": 0},
            0.0,
        )
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    if se > 0.0:
        z_raw = float(mean / se)
        z_json: float | None = round(z_raw, 3)
        z_inf: str | None = None
    elif mean != 0.0:
        z_raw = math.copysign(math.inf, mean)
        z_json = None
        z_inf = "+inf" if mean > 0.0 else "-inf"
    else:
        z_raw = 0.0
        z_json = 0.0
        z_inf = None
    wins = int(np.sum(d > 1e-6))
    losses = int(np.sum(d < -1e-6))
    ties = int(n - wins - losses)
    st: dict[str, Any] = {
        "n": n,
        "mean": round(mean, 2),
        "se": round(se, 2),
        "z": z_json,
        "median": round(float(np.median(d)), 2),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }
    if z_inf is not None:
        st["z_infinite"] = z_inf
    return st, z_raw


def _eval_terminal_values_pair(
    lib: Any,
    model: Any,
    fe: tp.BoardFeatureExtractor,
    da: dict[str, np.ndarray],
    db: dict[str, np.ndarray],
    *,
    max_lines: int,
    rem_horizon: int,
    stationary: bool,
    score_unit: float,
    use_das: bool,
    device: torch.device,
    max_batch: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluates surviving truncated endpoints of BOTH arms in one batched pass under `model`.

    Returns `(v_exact_a, v_exp_a, v_exact_b, v_exp_b)` in points (0.0 on non-truncated games).
    """
    surv_a = da["term_surv_mask"].astype(bool, copy=False)
    surv_b = db["term_surv_mask"].astype(bool, copy=False)
    n_games = int(surv_a.shape[0])
    v_ex_a = np.zeros(n_games, dtype=np.float64)
    v_ep_a = np.zeros(n_games, dtype=np.float64)
    v_ex_b = np.zeros(n_games, dtype=np.float64)
    v_ep_b = np.zeros(n_games, dtype=np.float64)
    idx_a = np.flatnonzero(surv_a)
    idx_b = np.flatnonzero(surv_b)
    na, nb = int(idx_a.size), int(idx_b.size)
    if na == 0 and nb == 0:
        return v_ex_a, v_ep_a, v_ex_b, v_ep_b

    rows_parts = []
    lines_parts = []
    level_parts = []
    das_parts = []
    nxt_parts = []
    for arm_d, idx in ((da, idx_a), (db, idx_b)):
        if idx.size > 0:
            nxt = arm_d["term_next_piece"][idx].astype(np.int64, copy=False)
            if np.any(nxt < 0) or np.any(nxt >= tp.NUM_PIECES):
                raise RuntimeError("Invalid term_next_piece on surviving truncated board")
            rows_parts.append(arm_d["term_rows"][idx].astype(np.uint16, copy=False))
            lines_parts.append(arm_d["term_lines"][idx].astype(np.int32, copy=False))
            level_parts.append(arm_d["term_level"][idx].astype(np.int32, copy=False))
            if use_das:
                das_parts.append(arm_d["term_das"][idx].astype(np.uint8, copy=False))
            nxt_parts.append(nxt)

    rows = np.concatenate(rows_parts, axis=0)
    lines = np.concatenate(lines_parts, axis=0)
    level = np.concatenate(level_parts, axis=0)
    das = np.concatenate(das_parts, axis=0) if use_das else None
    nxt_all = np.concatenate(nxt_parts, axis=0)

    v7_raw, _ = tp.infer_all7_values_dedup(
        lib,
        model,
        fe,
        rows,
        lines,
        level,
        0 if stationary else max_lines,
        device,
        max_batch,
        False,
        rem_horizon=0 if stationary else rem_horizon,
        stationary=stationary,
        das_u8=das,
        dedup=True,
    )
    v7 = ds._zero_spawn_dead_v7(rows, np.maximum(v7_raw, np.float32(0.0)))
    v_ex_all = v7[np.arange(v7.shape[0]), nxt_all].astype(np.float64) * float(score_unit)
    v_ep_all = v7.mean(axis=1, dtype=np.float64) * float(score_unit)
    if na > 0:
        v_ex_a[idx_a] = v_ex_all[:na]
        v_ep_a[idx_a] = v_ep_all[:na]
    if nb > 0:
        v_ex_b[idx_b] = v_ex_all[na:]
        v_ep_b[idx_b] = v_ep_all[na:]
    return v_ex_a, v_ep_a, v_ex_b, v_ep_b


def adjudicate_crn_pair(
    arm_a_json: str | Path,
    arm_b_json: str | Path,
    *,
    device_str: str = "auto",
    out_json: str = "",
) -> dict[str, Any]:
    """Symmetrized CRN terminal adjudication of Candidate B vs. Champion A."""
    ja = json.loads(Path(arm_a_json).expanduser().resolve().read_text())
    jb = json.loads(Path(arm_b_json).expanduser().resolve().read_text())
    ca, cb = ja["eval_cfg"], jb["eval_cfg"]
    for key in (
        "input_speed",
        "depth",
        "k1",
        "ply2_mode",
        "seed",
        "num_games",
        "horizon_pieces",
        "start_level",
        "fixed_level",
        "base_lines",
        "max_lines",
        "rem_horizon",
        "stationary",
        "start_bank_sha256",
    ):
        if ca[key] != cb[key]:
            raise ValueError(f"CRN pair mismatch on {key}: A={ca[key]!r} vs B={cb[key]!r}")
    if not ca["start_bank_sha256"]:
        raise ValueError("adjudicate_crn_pair requires micro-episode runs with a start_bank_npz")
    if ja["arm_meta"]["seam_ckpt"] != jb["arm_meta"]["seam_ckpt"]:
        raise ValueError(
            f"Seam mismatch between A and B: {ja['arm_meta']['seam_ckpt']!r} vs {jb['arm_meta']['seam_ckpt']!r}"
        )

    with np.load(ja["out_npz"]) as da_f:
        da = {k: da_f[k] for k in da_f.files}
    with np.load(jb["out_npz"]) as db_f:
        db = {k: db_f[k] for k in db_f.files}

    n_games = int(ca["num_games"])
    if int(da["per_game_scores"].shape[0]) != n_games or int(db["per_game_scores"].shape[0]) != n_games:
        raise ValueError(f"Per-game array length mismatch against num_games={n_games}")

    surv_a = da["term_surv_mask"].astype(bool)
    surv_b = db["term_surv_mask"].astype(bool)
    both_surv = surv_a & surv_b
    if np.any(both_surv):
        np_a = da["term_next_piece"][both_surv]
        np_b = db["term_next_piece"][both_surv]
        if not np.array_equal(np_a, np_b):
            mism = int(np.sum(np_a != np_b))
            raise RuntimeError(
                f"CRN piece-stream alignment violation: {mism}/{int(both_surv.sum())} "
                "doubly-surviving episodes ended on different next_piece!"
            )

    device = _resolve_device(device_str)
    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)
    fe = tp.BoardFeatureExtractor().to(device)
    use_das = tp.is_das_input_speed(ca["input_speed"])
    score_unit = float(ca["score_unit"])

    seam_max_a = ja["arm_meta"].get("seam_max_teq")
    seam_max_b = jb["arm_meta"].get("seam_max_teq")
    model_a, _, _, v_l0_a = load_eval_arm(
        ja["arm_meta"]["ckpt"],
        fe=fe,
        delta_das_ckpt=ja["arm_meta"]["delta_das_ckpt"],
        seam_ckpt="",
        seam_max_teq_override=(float(seam_max_a) if seam_max_a is not None else None),
        input_speed=ca["input_speed"],
        start_level=ca["start_level"],
        fixed_level=ca["fixed_level"],
        base_lines=ca["base_lines"],
        max_lines=ca["max_lines"],
        rem_horizon=ca["rem_horizon"],
        stationary=ca["stationary"],
        device=device,
        fp16_trunk=bool(ja["arm_meta"]["fp16_trunk"]),
    )
    model_b, _, _, v_l0_b = load_eval_arm(
        jb["arm_meta"]["ckpt"],
        fe=fe,
        delta_das_ckpt=jb["arm_meta"]["delta_das_ckpt"],
        seam_ckpt="",
        seam_max_teq_override=(float(seam_max_b) if seam_max_b is not None else None),
        input_speed=cb["input_speed"],
        start_level=cb["start_level"],
        fixed_level=cb["fixed_level"],
        base_lines=cb["base_lines"],
        max_lines=cb["max_lines"],
        rem_horizon=cb["rem_horizon"],
        stationary=cb["stationary"],
        device=device,
        fp16_trunk=bool(jb["arm_meta"]["fp16_trunk"]),
    )

    eval_kw = dict(
        max_lines=ca["max_lines"],
        rem_horizon=ca["rem_horizon"],
        stationary=ca["stationary"],
        score_unit=score_unit,
        use_das=use_das,
        device=device,
    )
    va_on_a, va_exp_on_a, va_on_b, va_exp_on_b = _eval_terminal_values_pair(
        lib, model_a, fe, da, db, **eval_kw
    )
    vb_on_a, vb_exp_on_a, vb_on_b, vb_exp_on_b = _eval_terminal_values_pair(
        lib, model_b, fe, da, db, **eval_kw
    )

    base_a = da["per_game_scores"].astype(np.float64) + np.where(
        da["per_game_hit_cap"].astype(bool), da["per_game_seam_pts"].astype(np.float64), 0.0
    )
    base_b = db["per_game_scores"].astype(np.float64) + np.where(
        db["per_game_hit_cap"].astype(bool), db["per_game_seam_pts"].astype(np.float64), 0.0
    )

    delta_va = (base_b + va_on_b) - (base_a + va_on_a)
    delta_vb = (base_b + vb_on_b) - (base_a + vb_on_a)
    delta_sym = 0.5 * (delta_va + delta_vb)

    delta_va_exp = (base_b + va_exp_on_b) - (base_a + va_exp_on_a)
    delta_vb_exp = (base_b + vb_exp_on_b) - (base_a + vb_exp_on_a)
    delta_sym_exp = 0.5 * (delta_va_exp + delta_vb_exp)

    delta_raw = base_b - base_a

    st_va, _ = _paired_stats(delta_va)
    st_vb, _ = _paired_stats(delta_vb)
    st_sym, _ = _paired_stats(delta_sym)
    st_sym_exp, _ = _paired_stats(delta_sym_exp)
    st_raw, _ = _paired_stats(delta_raw)

    mean_va_raw = float(delta_va.mean())
    mean_vb_raw = float(delta_vb.mean())
    sign_agree = bool(
        (mean_va_raw > 0.0 and mean_vb_raw > 0.0)
        or (mean_va_raw < 0.0 and mean_vb_raw < 0.0)
    )
    mean_va_exp = float(delta_va_exp.mean())
    mean_vb_exp = float(delta_vb_exp.mean())
    sign_agree_exp = bool(
        (mean_va_exp > 0.0 and mean_vb_exp > 0.0)
        or (mean_va_exp < 0.0 and mean_vb_exp < 0.0)
    )

    # Disjoint outcome-pair breakdown separating top-outs, cap hits, and truncated survivals.
    top_a = da["per_game_topped_out"].astype(bool)
    top_b = db["per_game_topped_out"].astype(bool)
    cap_a = da["per_game_hit_cap"].astype(bool)
    cap_b = db["per_game_hit_cap"].astype(bool)
    outcome_masks = {
        "both_trunc": surv_a & surv_b,
        "a_top_b_alive": top_a & (~top_b),
        "a_alive_b_top": (~top_a) & top_b,
        "both_top": top_a & top_b,
        "any_cap_no_top": (cap_a | cap_b) & (~top_a) & (~top_b),
    }
    outcome_breakdown: dict[str, Any] = {}
    for k, m in outcome_masks.items():
        outcome_breakdown[k] = {
            "count": int(m.sum()),
            "delta_sym_mean": round(float(delta_sym[m].mean()), 2) if np.any(m) else 0.0,
            "delta_va_mean": round(float(delta_va[m].mean()), 2) if np.any(m) else 0.0,
            "delta_vb_mean": round(float(delta_vb[m].mean()), 2) if np.any(m) else 0.0,
        }

    tercile_breakdown: dict[str, Any] = {}
    if "start_lines" in da and int(ca["max_lines"]) > 0:
        sl = da["start_lines"].astype(np.int32)
        ml = int(ca["max_lines"])
        t_edges = np.linspace(0, ml, 4, dtype=np.int32)
        for ti in range(3):
            lo, hi = int(t_edges[ti]), int(t_edges[ti + 1])
            label = f"L{lo}_{hi - 1}"
            m = (sl >= lo) & (sl < hi)
            st_t, _ = _paired_stats(delta_sym[m])
            tercile_breakdown[label] = {
                "count": int(m.sum()),
                "delta_sym": st_t,
                "delta_va_mean": round(float(delta_va[m].mean()), 2) if np.any(m) else 0.0,
                "delta_vb_mean": round(float(delta_vb[m].mean()), 2) if np.any(m) else 0.0,
            }

    scale_gap_teq = float(v_l0_b - v_l0_a)
    both_partners_changed = bool(
        ja["arm_meta"]["ckpt"] != jb["arm_meta"]["ckpt"]
        and ja["arm_meta"]["delta_das_ckpt"] != jb["arm_meta"]["delta_das_ckpt"]
    )
    result = {
        "arm_a": ja["eval_cfg"]["name"],
        "arm_b": jb["eval_cfg"]["name"],
        "arm_a_json": str(Path(arm_a_json).expanduser().resolve()),
        "arm_b_json": str(Path(arm_b_json).expanduser().resolve()),
        "arm_a_meta": ja["arm_meta"],
        "arm_b_meta": jb["arm_meta"],
        "both_partners_changed": both_partners_changed,
        "fp16_mismatch": bool(ja["arm_meta"]["fp16_trunk"] != jb["arm_meta"]["fp16_trunk"]),
        "eval_cfg": ca,
        "v_l0_a_teq": round(v_l0_a, 4),
        "v_l0_b_teq": round(v_l0_b, 4),
        "scale_gap_b_minus_a_teq": round(scale_gap_teq, 4),
        "scale_gap_warning": abs(scale_gap_teq) > 1.0,
        "delta_sym": st_sym,
        "delta_va": st_va,
        "delta_vb": st_vb,
        "sign_agree": sign_agree,
        "delta_sym_exp": st_sym_exp,
        "delta_va_exp_mean": round(mean_va_exp, 2),
        "delta_vb_exp_mean": round(mean_vb_exp, 2),
        "sign_agree_exp": sign_agree_exp,
        "delta_raw_no_term_v": st_raw,
        "mechanism_deltas": {
            "topout_pct_a": round(float(100.0 * top_a.mean()), 2),
            "topout_pct_b": round(float(100.0 * top_b.mean()), 2),
            "delta_topout_pp": round(float(100.0 * (top_b.mean() - top_a.mean())), 2),
            "cap_pct_a": round(float(100.0 * cap_a.mean()), 2),
            "cap_pct_b": round(float(100.0 * cap_b.mean()), 2),
            "delta_cap_pp": round(float(100.0 * (cap_b.mean() - cap_a.mean())), 2),
            "trt_pct_a": round(float(ja["metrics"]["trt_pct"]), 2),
            "trt_pct_b": round(float(jb["metrics"]["trt_pct"]), 2),
            "delta_trt_pp": round(float(jb["metrics"]["trt_pct"] - ja["metrics"]["trt_pct"]), 2),
            "low_das_pct_a": round(float(ja["metrics"].get("low_das_pct", 0.0)), 2),
            "low_das_pct_b": round(float(jb["metrics"].get("low_das_pct", 0.0)), 2),
            "delta_low_das_pp": round(
                float(jb["metrics"].get("low_das_pct", 0.0) - ja["metrics"].get("low_das_pct", 0.0)), 2
            ),
        },
        "outcome_breakdown": outcome_breakdown,
        "tercile_breakdown": tercile_breakdown,
    }
    if out_json:
        p = Path(out_json).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_dump_strict_json(result))
    return result


def compare_full_game_arms(
    arm_a_jsons: list[str],
    arm_b_jsons: list[str],
    *,
    stage: str = "N1",
    out_json: str = "",
) -> dict[str, Any]:
    """Pairs full-game cached shards (e.g., N1=100 or pooled N_max=200) and applies 3-zone rule."""
    if stage not in ("N1", "N_max", "tier1a", "diagnostic"):
        raise ValueError(f"Invalid stage={stage!r} (expected 'N1', 'N_max', 'tier1a', or 'diagnostic')")
    if len(arm_a_jsons) != len(arm_b_jsons) or not arm_a_jsons:
        raise ValueError("arm_a_jsons and arm_b_jsons must have equal non-zero lengths")

    proxy_a_parts: list[np.ndarray] = []
    proxy_b_parts: list[np.ndarray] = []
    raw_a_parts: list[np.ndarray] = []
    raw_b_parts: list[np.ndarray] = []
    lines_a_parts: list[np.ndarray] = []
    lines_b_parts: list[np.ndarray] = []
    cap_a_parts: list[np.ndarray] = []
    cap_b_parts: list[np.ndarray] = []
    top_a_parts: list[np.ndarray] = []
    top_b_parts: list[np.ndarray] = []
    seeds: list[int] = []
    seed_ranges: list[tuple[int, int]] = []
    ref_cfg: dict[str, Any] | None = None
    meta_a: dict[str, Any] | None = None
    meta_b: dict[str, Any] | None = None

    # Exact pooled counters across shards for mechanism telemetry (TRT and lowD).
    a_tot_tet = a_tot_lc = a_tot_moves = a_tot_low_das = 0
    b_tot_tet = b_tot_lc = b_tot_moves = b_tot_low_das = 0

    for pa, pb in zip(arm_a_jsons, arm_b_jsons):
        ja = json.loads(Path(pa).expanduser().resolve().read_text())
        jb = json.loads(Path(pb).expanduser().resolve().read_text())
        ca, cb = ja["eval_cfg"], jb["eval_cfg"]
        ma, mb = ja["arm_meta"], jb["arm_meta"]

        for k in (
            "input_speed",
            "depth",
            "k1",
            "ply2_mode",
            "seed",
            "num_games",
            "horizon_pieces",
            "start_level",
            "fixed_level",
            "base_lines",
            "max_lines",
            "rem_horizon",
            "stationary",
        ):
            if ca[k] != cb[k]:
                raise ValueError(f"Full-game pair mismatch on {k}: A={ca[k]!r} vs B={cb[k]!r}")
        if ca.get("start_bank_sha256") or cb.get("start_bank_sha256"):
            raise ValueError("compare_full_game_arms expects full-game runs (empty start_bank)")
        if ma.get("seam_ckpt", "") != mb.get("seam_ckpt", ""):
            raise ValueError(
                f"Seam mismatch between A and B: A={ma.get('seam_ckpt')!r} vs B={mb.get('seam_ckpt')!r}"
            )

        if ref_cfg is None:
            ref_cfg = ca
            meta_a = ma
            meta_b = mb
        else:
            for k in (
                "input_speed",
                "depth",
                "k1",
                "ply2_mode",
                "horizon_pieces",
                "start_level",
                "fixed_level",
                "base_lines",
                "max_lines",
                "rem_horizon",
                "stationary",
            ):
                if ca[k] != ref_cfg[k]:
                    raise ValueError(f"Cross-shard eval_cfg mismatch on {k}: {ca[k]!r} vs {ref_cfg[k]!r}")
            for mk in ("ckpt", "delta_das_ckpt", "seam_ckpt", "fp16_trunk"):
                assert meta_a is not None and meta_b is not None
                if ma.get(mk) != meta_a.get(mk):
                    raise ValueError(f"Cross-shard Arm A drift on {mk}: {ma.get(mk)!r} vs {meta_a.get(mk)!r}")
                if mb.get(mk) != meta_b.get(mk):
                    raise ValueError(f"Cross-shard Arm B drift on {mk}: {mb.get(mk)!r} vs {meta_b.get(mk)!r}")

        sd = int(ca["seed"])
        ng = int(ca["num_games"])
        for prev_lo, prev_hi in seed_ranges:
            if not (sd + ng <= prev_lo or prev_hi <= sd):
                raise ValueError(
                    f"Duplicate or overlapping shard seed ranges: [{sd}, {sd + ng}) overlaps [{prev_lo}, {prev_hi})"
                )
        seed_ranges.append((sd, sd + ng))
        seeds.append(sd)

        has_seam = bool(ma.get("seam_ckpt", ""))
        with np.load(ja["out_npz"]) as da:
            raw_a = da["per_game_scores"].astype(np.float64)
            if has_seam and "per_game_full_proxy" not in da.files:
                raise ValueError(f"Seamed Arm A shard {pa} missing per_game_full_proxy")
            proxy_a = da["per_game_full_proxy"].astype(np.float64) if has_seam else raw_a
            lines_a = da["per_game_lines"].astype(np.int32)
            cap_a = da["per_game_hit_cap"].astype(bool)
            top_a = da["per_game_topped_out"].astype(bool) if "per_game_topped_out" in da.files else (~cap_a)
        with np.load(jb["out_npz"]) as db:
            raw_b = db["per_game_scores"].astype(np.float64)
            if has_seam and "per_game_full_proxy" not in db.files:
                raise ValueError(f"Seamed Arm B shard {pb} missing per_game_full_proxy")
            proxy_b = db["per_game_full_proxy"].astype(np.float64) if has_seam else raw_b
            lines_b = db["per_game_lines"].astype(np.int32)
            cap_b = db["per_game_hit_cap"].astype(bool)
            top_b = db["per_game_topped_out"].astype(bool) if "per_game_topped_out" in db.files else (~cap_b)

        if raw_a.shape[0] != ng or raw_b.shape[0] != ng:
            raise ValueError(f"Shard array length mismatch vs num_games={ng}: A={raw_a.shape[0]}, B={raw_b.shape[0]}")

        proxy_a_parts.append(proxy_a)
        proxy_b_parts.append(proxy_b)
        raw_a_parts.append(raw_a)
        raw_b_parts.append(raw_b)
        lines_a_parts.append(lines_a)
        lines_b_parts.append(lines_b)
        cap_a_parts.append(cap_a)
        cap_b_parts.append(cap_b)
        top_a_parts.append(top_a)
        top_b_parts.append(top_b)

        m_a = ja.get("metrics", {})
        m_b = jb.get("metrics", {})
        a_tot_tet += int(m_a.get("total_tetrises", 0))
        a_tot_lc += int(m_a.get("total_lines_cleared", 0))
        a_tot_moves += int(m_a.get("total_moves", 0))
        a_tot_low_das += int(m_a.get("total_low_das_moves", 0))
        b_tot_tet += int(m_b.get("total_tetrises", 0))
        b_tot_lc += int(m_b.get("total_lines_cleared", 0))
        b_tot_moves += int(m_b.get("total_moves", 0))
        b_tot_low_das += int(m_b.get("total_low_das_moves", 0))

    assert ref_cfg is not None and meta_a is not None and meta_b is not None
    if stage in ("N1", "N_max") and ref_cfg["input_speed"] == "das_qt_rt18" and int(ref_cfg["depth"]) == 1:
        raise ValueError(
            "docs/nn_hard_rules.md forbids Tier 2 N1/N_max promotion/rejection on 1-ply das_qt_rt18; "
            "use stage='tier1a' (collapse alarm z <= -3.0) or 'diagnostic' instead."
        )

    pa_all = np.concatenate(proxy_a_parts)
    pb_all = np.concatenate(proxy_b_parts)
    ra_all = np.concatenate(raw_a_parts)
    rb_all = np.concatenate(raw_b_parts)
    la_all = np.concatenate(lines_a_parts)
    lb_all = np.concatenate(lines_b_parts)
    ca_all = np.concatenate(cap_a_parts)
    cb_all = np.concatenate(cap_b_parts)
    ta_all = np.concatenate(top_a_parts)
    tb_all = np.concatenate(top_b_parts)

    st_proxy, z_raw = _paired_stats(pb_all - pa_all)
    st_raw, _ = _paired_stats(rb_all - ra_all)
    if stage == "N1":
        if z_raw >= 2.5:
            verdict = "EARLY_PROMOTE"
        elif z_raw >= 0.5:
            verdict = "EXTEND_TO_NMAX"
        else:
            verdict = "REJECT_AND_REVERT"
    elif stage == "N_max":
        if z_raw >= 2.0:
            verdict = "PROMOTE"
        elif z_raw >= 1.0:
            verdict = "GRAY_ZONE_ESCALATE"
        else:
            verdict = "REJECT_AND_REVERT"
    elif stage == "tier1a":
        verdict = "COLLAPSE_ALARM" if z_raw <= -3.0 else "PASS_NO_COLLAPSE"
    else:
        verdict = "DIAGNOSTIC"

    base_l = int(ref_cfg["base_lines"])
    max_l = int(ref_cfg["max_lines"])
    is_stat = bool(ref_cfg["stationary"])

    def _arm_summary(
        p: np.ndarray,
        r: np.ndarray,
        ln: np.ndarray,
        cap: np.ndarray,
        top: np.ndarray,
        tot_tet: int,
        tot_lc: int,
        tot_moves: int,
        tot_low_das: int,
    ) -> dict[str, Any]:
        n = int(p.size)
        abs_l = ln + base_l
        d_out: dict[str, Any] = {
            "games": n,
            "mean_full_proxy": round(float(p.mean()), 2),
            "se_full_proxy": round(float(p.std(ddof=1) / math.sqrt(n)), 2) if n > 1 else 0.0,
            "median_full_proxy": round(float(np.median(p)), 2),
            "mean_raw": round(float(r.mean()), 2),
            "cap_surv_pct": round(float(100.0 * np.mean(cap)), 2),
            "topped_out_pct": round(float(100.0 * np.mean(top)), 2),
            "piece_cap_pct": round(float(100.0 * np.mean((~top) & (~cap))), 2),
            "trt_pct": round(float(400.0 * tot_tet / max(1, tot_lc)), 2) if tot_lc > 0 else 0.0,
            "low_das_pct": round(float(100.0 * tot_low_das / max(1, tot_moves)), 2) if tot_moves > 0 else 0.0,
        }
        if not is_stat and (max_l + base_l) >= 230:
            d_out["surv130_pct"] = round(float(100.0 * np.mean(abs_l >= 130)), 2)
            d_out["surv220_pct"] = round(float(100.0 * np.mean(abs_l >= 220)), 2)
            d_out["surv229_pct"] = round(float(100.0 * np.mean(abs_l >= 229)), 2)
            d_out["surv230_pct"] = d_out["cap_surv_pct"]
        return d_out

    both_partners_changed = bool(
        meta_a.get("ckpt") != meta_b.get("ckpt")
        and meta_a.get("delta_das_ckpt", "") != meta_b.get("delta_das_ckpt", "")
    )
    out = {
        "stage": stage,
        "seeds": seeds,
        "n_total": int(pa_all.size),
        "both_partners_changed": both_partners_changed,
        "arm_a_meta": meta_a,
        "arm_b_meta": meta_b,
        "arm_a": _arm_summary(pa_all, ra_all, la_all, ca_all, ta_all, a_tot_tet, a_tot_lc, a_tot_moves, a_tot_low_das),
        "arm_b": _arm_summary(pb_all, rb_all, lb_all, cb_all, tb_all, b_tot_tet, b_tot_lc, b_tot_moves, b_tot_low_das),
        "paired_full_proxy": st_proxy,
        "paired_raw": st_raw,
        "verdict_3zone": verdict,
    }
    if out_json:
        p = Path(out_json).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_dump_strict_json(out))
    return out


def _make_probe_board(heights: list[int], holes: list[tuple[int, int]] | None = None) -> np.ndarray:
    """Builds a 20-row uint16 board with column heights `heights` (len 10) and optional holes."""
    rows = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
    for c, h in enumerate(heights):
        for r in range(tp.BOARD_ROWS - h, tp.BOARD_ROWS):
            rows[r] |= np.uint16(1 << c)
    if holes:
        for r_from_bot, c in holes:
            r = tp.BOARD_ROWS - 1 - r_from_bot
            if 0 <= r < tp.BOARD_ROWS:
                rows[r] &= np.uint16(0xFFFF ^ (1 << c))
    return rows


def _audit_dead_anchors(
    dead_anchor_npz: str,
    infer_fn: Any,
) -> dict[str, Any]:
    if not dead_anchor_npz:
        return {}
    p = Path(dead_anchor_npz).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Dead anchor NPZ not found: {p} (pass '' to explicitly skip)")
    with np.load(str(p)) as ad:
        a_rows = ad["b_rows"].astype(np.uint16)
        a_lines = ad["b_lines"].astype(np.int32)
        a_level = ad["b_level"].astype(np.int32)
        a_mask = ad["b_v7_mask"].astype(bool)
        if "b_v7" in ad.files:
            a_v7 = ad["b_v7"].astype(np.float32)
            if np.any(a_mask) and not np.allclose(a_v7[a_mask], 0.0, atol=1e-6):
                raise ValueError(
                    f"Dead anchor NPZ {p} contains non-zero masked targets (max={float(np.abs(a_v7[a_mask]).max()):.4f})"
                )
    if not np.any(a_mask):
        raise ValueError(f"Dead anchor NPZ {p} has zero masked heads")
    v7_a = infer_fn(a_rows, a_lines, a_level)
    vals_all = np.maximum(v7_a[a_mask], 0.0)
    l18_m = a_mask & (a_level[:, None] == 18)
    l19_m = a_mask & (a_level[:, None] >= 19)
    v_l18 = np.maximum(v7_a[l18_m], 0.0)
    v_l19 = np.maximum(v7_a[l19_m], 0.0)
    return {
        "num_boards": int(a_rows.shape[0]),
        "num_heads": int(vals_all.size),
        "mean": round(float(vals_all.mean()), 5),
        "p95": round(float(np.percentile(vals_all, 95)), 5),
        "p99": round(float(np.percentile(vals_all, 99)), 5),
        "max": round(float(vals_all.max()), 5),
        "gt_025_cnt": int(np.sum(vals_all > 0.25)),
        "l18_p95": round(float(np.percentile(v_l18, 95)), 5) if v_l18.size else 0.0,
        "l19_p95": round(float(np.percentile(v_l19, 95)), 5) if v_l19.size else 0.0,
        "l19_max": round(float(v_l19.max()), 5) if v_l19.size else 0.0,
    }


def _audit_horizon_monotonicity(
    model: Any,
    fe: tp.BoardFeatureExtractor,
    infer_fn: Any,
    *,
    arm_meta: dict[str, Any],
    start_level: int,
    fixed_level: bool,
    base_lines: int,
    max_lines: int,
    rem_horizon: int,
    device: torch.device,
    use_das_glob: bool,
) -> dict[str, Any]:
    all_l = np.arange(max_lines, dtype=np.int32)
    all_lv = np.array(
        [tp.level_for_lines(start_level, fixed_level, base_lines, int(x)) for x in all_l],
        dtype=np.int32,
    )
    empty_rows = np.zeros((max_lines, tp.BOARD_ROWS), dtype=np.uint16)
    v7_empty = infer_fn(empty_rows, all_l, all_lv)
    curve = v7_empty.mean(axis=1)
    diffs = np.diff(curve)
    n_up = int(np.sum(diffs > 1e-4))
    max_up = float(diffs.max()) if diffs.size else 0.0

    # Bucket-pad to 64 boards on MPS to avoid dynamic-shape compile; cast feat to float32 for fp16_trunk.
    b_pad = 64 if device.type == "mps" else 2
    r_end = np.zeros((b_pad, tp.BOARD_ROWS), dtype=np.uint16)
    l_end = np.zeros(b_pad, dtype=np.int32)
    lv_end = np.full(b_pad, int(all_lv[0]), dtype=np.int32)
    l_end[1] = max_lines - 1
    lv_end[1] = int(all_lv[-1])
    d_end = np.full(b_pad, tp.DAS_MAX_CHARGE, dtype=np.uint8) if use_das_glob else None
    with torch.inference_mode():
        inp_e = tp.build_raw_inputs(
            fe,
            r_end,
            l_end,
            lv_end,
            max_lines,
            device,
            rem_horizon=rem_horizon,
            stationary=False,
            das_u8=d_end,
            use_das_globals=use_das_glob,
            das_encoding=arm_meta["das_encoding"],
        )
        feat_e = model._encode_features(inp_e)
        if feat_e.dtype != torch.float32:
            feat_e = feat_e.float()
        logits_e = model.head.forward_logits(feat_e[:2])
        probs_e = torch.softmax(logits_e.float(), dim=-1)
        centers = model.head.centers.float()
        mean_e = (probs_e * centers).sum(dim=-1, keepdim=True)
        std_e = torch.sqrt(((probs_e * (centers - mean_e) ** 2).sum(dim=-1)).clamp_min(0.0)).mean(dim=-1)
        hl_std_start, hl_std_end = std_e.cpu().tolist()

    checkpoints = [0, 60, 130, 190, 220, max_lines - 1]
    seen_cp: set[int] = set()
    cp_vals: dict[str, float] = {}
    for ln in checkpoints:
        if 0 <= ln < max_lines and ln not in seen_cp:
            seen_cp.add(ln)
            cp_vals[f"v_L{ln}"] = round(float(curve[ln]), 4)

    return {
        "max_lines": int(max_lines),
        "n_up": n_up,
        "max_up": round(max_up, 5),
        "monotonic_pass": n_up == 0,
        **cp_vals,
        "hl_std_L0": round(float(hl_std_start), 4),
        f"hl_std_L{max_lines - 1}": round(float(hl_std_end), 4),
    }


def _audit_ood_probes(
    infer_fn: Any,
    *,
    start_level: int,
    fixed_level: bool,
    base_lines: int,
    max_lines: int,
) -> tuple[dict[str, dict[str, Any]], int, int]:
    probe_specs = [
        ("empty", _make_probe_board([0] * 10)),
        ("clean_H6", _make_probe_board([6] * 9 + [0])),
        ("3hole_H6", _make_probe_board([6] * 9 + [0], holes=[(1, 2), (2, 5), (3, 7)])),
        ("flat_H12", _make_probe_board([12] * 9 + [0])),
        ("flat_H14", _make_probe_board([14] * 9 + [0])),
        ("flat_H16", _make_probe_board([16] * 9 + [0])),
        ("flat_H17", _make_probe_board([17] * 9 + [0])),
        ("sp1_c4_H18", _make_probe_board([0, 0, 0, 0, 18, 0, 0, 0, 0, 0])),
        ("sp1_c7_H18", _make_probe_board([0, 0, 0, 0, 0, 0, 0, 18, 0, 0])),
        ("wall3_c345_H18", _make_probe_board([0, 0, 0, 18, 18, 18, 0, 0, 0, 0])),
    ]
    raw_lines = [0, 60, 130, 190] if max_lines >= 200 else [0, max_lines // 3, (2 * max_lines) // 3]
    probe_lines = sorted({ln for ln in raw_lines if 0 <= ln < max_lines})
    p_rows = np.stack([b for _ in probe_lines for _, b in probe_specs], axis=0)
    p_l = np.array([ln for ln in probe_lines for _ in probe_specs], dtype=np.int32)
    p_lv = np.array(
        [tp.level_for_lines(start_level, fixed_level, base_lines, int(ln)) for ln in p_l],
        dtype=np.int32,
    )
    v7_p = infer_fn(p_rows, p_l, p_lv).mean(axis=1)
    ood_probes: dict[str, dict[str, Any]] = {}
    passed = 0
    idx_p = 0
    for ln in probe_lines:
        row_d: dict[str, Any] = {}
        for pname, _ in probe_specs:
            row_d[pname] = round(float(v7_p[idx_p]), 3)
            idx_p += 1
        ok = bool(
            row_d["empty"] >= row_d["clean_H6"] - 0.1
            and row_d["clean_H6"] > row_d["3hole_H6"]
            and row_d["flat_H12"] > row_d["flat_H14"] > row_d["flat_H16"] >= row_d["flat_H17"] - 0.05
        )
        row_d["canonical_pass"] = ok
        if ok:
            passed += 1
        ood_probes[f"L{ln}"] = row_d
    return ood_probes, passed, len(probe_lines)


def _audit_val_harvest(
    val_harvest_npz: str,
    infer_fn: Any,
    *,
    start_level: int,
) -> dict[str, Any]:
    if not val_harvest_npz:
        return {}
    p = Path(val_harvest_npz).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Validation harvest NPZ not found: {p} (pass '' to explicitly skip)")

    score_unit = float(tp.score_unit_for_level(start_level))
    with np.load(str(p)) as vd:
        d_offsets = vd["d_offsets"].astype(np.int64)
        d_game_id = vd["d_game_id"].astype(np.int32)
        b_game_id = vd["b_game_id"].astype(np.int32)
        b_is_clean = vd["b_is_clean"].astype(np.uint8)
        b_mc_valid = vd["b_mc_valid"].astype(np.uint8)
        d_prev_piece = vd["d_prev_piece"].astype(np.uint8)
        b_rows = vd["b_rows"].astype(np.uint16)
        b_lines = vd["b_lines"].astype(np.int32)
        b_level = vd["b_level"].astype(np.int32)
        b_das = vd["b_das"].astype(np.uint8) if "b_das" in vd.files else None
        d_imm = vd["d_imm_teq"].astype(np.float32)
        d_term = vd["d_term"].astype(np.uint8)
        d_hit = vd["d_hit_cap"].astype(np.uint8)
        d_seam = vd["d_seam_payout"].astype(np.float32)
        d_q2 = vd["d_q2"].astype(np.float32)

    split = d2p.split_harvest_by_game(
        {
            "b_game_id": b_game_id,
            "b_is_clean": b_is_clean,
            "b_mc_valid": b_mc_valid,
            "d_game_id": d_game_id,
        },
        val_frac=0.10,
    )
    val_dec_idx = split["val_d_idx"]

    b_idx_list: list[np.ndarray] = []
    dec_kept: list[int] = []
    dec_lens: list[int] = []
    for di in val_dec_idx:
        st = int(d_offsets[di])
        en = int(d_offsets[di + 1])
        if en - st < 2:
            continue
        sub_idx = np.arange(st, en, dtype=np.int64)
        if b_das is not None:
            keep = (d_term[sub_idx] == 1) | (b_das[sub_idx] >= tp.DAS_FULL_THRESHOLD)
            f_idx = sub_idx[keep]
        else:
            f_idx = sub_idx
        if f_idx.size < 2:
            continue
        dec_kept.append(int(di))
        dec_lens.append(int(f_idx.size))
        b_idx_list.append(f_idx)

    if not b_idx_list:
        return {}

    flat_b = np.concatenate(b_idx_list)
    nt_m = d_term[flat_b] == 0
    v7_pred = np.zeros((flat_b.size, tp.NUM_PIECES), dtype=np.float32)
    nt_pos = np.flatnonzero(nt_m)
    if nt_pos.size > 0:
        nt_b = flat_b[nt_pos]
        v7_nt = infer_fn(b_rows[nt_b], b_lines[nt_b], b_level[nt_b])
        v7_pred[nt_pos] = np.maximum(v7_nt, np.float32(0.0))
    heights_all = _board_max_heights(b_rows[flat_b])
    lc_all = _recover_lines_cleared(d_imm[flat_b], b_level[flat_b], score_unit)

    sib_abs: list[float] = []
    close_abs: list[float] = []
    top1_hits = 0.0
    regrets: list[float] = []
    bucket_stats: dict[str, dict[str, float]] = {
        k: {"n": 0.0, "burn_pred": 0.0, "burn_ref": 0.0, "dh_vs_ref": 0.0}
        for k in ("all", "H_lt8", "H_8_11", "H_ge12", "L_lt130", "L_ge130")
    }

    pos = 0
    for di, ln_c in zip(dec_kept, dec_lens):
        sl = slice(pos, pos + ln_c)
        pos += ln_c
        idxs = flat_b[sl]
        trans = tp.NES_TRANSITION_PROB[int(d_prev_piece[di])]
        dead_spawn = (d_term[idxs] == 1) & (d_hit[idxs] == 0)
        cont = np.where(
            d_hit[idxs] == 1,
            d_seam[idxs],
            np.where(d_term[idxs] == 0, v7_pred[sl] @ trans, 0.0),
        )
        q_pred = np.where(dead_spawn, np.float32(tp.DEAD_SPAWN_TIEBREAK), d_imm[idxs] + cont)
        q_ref = d_q2[idxs]

        # Permutation-invariant tie-averaging against max q_pred and max q_ref.
        ref_max = float(q_ref.max())
        ref_best_mask = q_ref >= (ref_max - 1e-6)
        best_ref = int(np.argmax(q_ref))
        pred_max = float(q_pred.max())
        pred_ties = np.flatnonzero(q_pred >= (pred_max - 1e-6))
        top1_hits += float(np.mean(ref_best_mask[pred_ties]))
        regrets.append(float(ref_max - float(q_ref[pred_ties].mean())))

        # Pairwise sibling difference MAE relative to the best reference candidate.
        dq_pred = q_pred - q_pred[best_ref]
        dq_ref = q_ref - q_ref[best_ref]
        err = np.abs(dq_pred - dq_ref)
        other_m = (np.arange(ln_c) != best_ref) & (~dead_spawn)
        if np.any(other_m):
            sib_abs.append(float(err[other_m].mean()))
            close_m = other_m & (np.abs(dq_ref) <= 0.15)
            if np.any(close_m):
                close_abs.append(float(err[close_m].mean()))

        lc_dec = lc_all[sl]
        h_c = heights_all[sl]
        parent_l = int(b_lines[idxs[best_ref]]) - int(lc_dec[best_ref])
        is_burn_pred = float(np.mean((lc_dec[pred_ties] > 0) & (lc_dec[pred_ties] < 4)))
        is_burn_ref = 1.0 if (0 < int(lc_dec[best_ref]) < 4) else 0.0
        h_ref = int(h_c[best_ref])
        dh_vs_ref = float(h_c[pred_ties].mean() - float(h_ref))
        h_bucket = "H_lt8" if h_ref < 8 else ("H_8_11" if h_ref < 12 else "H_ge12")
        l_bucket = "L_lt130" if parent_l < 130 else "L_ge130"
        for bk in ("all", h_bucket, l_bucket):
            bs = bucket_stats[bk]
            bs["n"] += 1.0
            bs["burn_pred"] += is_burn_pred
            bs["burn_ref"] += is_burn_ref
            bs["dh_vs_ref"] += dh_vs_ref

    n_dec = len(dec_kept)
    b_summary = {}
    for bk, bs in bucket_stats.items():
        cnt = max(1.0, bs["n"])
        bp = 100.0 * bs["burn_pred"] / cnt
        br = 100.0 * bs["burn_ref"] / cnt
        b_summary[bk] = {
            "n": int(bs["n"]),
            "burn_pred_pct": round(bp, 2),
            "burn_ref_pct": round(br, 2),
            "delta_burn_pp": round(bp - br, 2),
            "mean_dh_vs_ref": round(bs["dh_vs_ref"] / cnt, 4),
        }
    return {
        "decisions": n_dec,
        "sib_mae_vs_best": round(float(np.mean(sib_abs)), 5) if sib_abs else 0.0,
        "close_sib_mae": round(float(np.mean(close_abs)), 5) if close_abs else 0.0,
        "top1_pct": round(float(100.0 * top1_hits / max(1, n_dec)), 2),
        "regret_mean": round(float(np.mean(regrets)), 5),
        "buckets": b_summary,
    }


def run_tier0_audit(
    ckpt: str,
    *,
    dead_anchor_npz: str = DEFAULT_DEAD_ANCHOR_NPZ,
    val_harvest_npz: str = DEFAULT_VAL_HARVEST_NPZ,
    start_level: int = 18,
    fixed_level: bool = False,
    base_lines: int = 0,
    max_lines: int = 230,
    rem_horizon: int | None = None,
    device_str: str = "auto",
    fp16_trunk: bool = False,
    out_json: str = "",
) -> dict[str, Any]:
    """Runs mandatory fast (< 15s) Tier 0 diagnostic gate on an EMA value checkpoint."""
    t0 = time.time()
    device = _resolve_device(device_str)
    fe = tp.BoardFeatureExtractor().to(device)
    eff_rem_h = tp.resolve_rem_horizon(max_lines, rem_horizon)

    model, arm_meta, _, _ = load_eval_arm(
        ckpt,
        fe=fe,
        delta_das_ckpt="",
        seam_ckpt="",
        input_speed="10hz",
        start_level=start_level,
        fixed_level=fixed_level,
        base_lines=base_lines,
        max_lines=max_lines,
        rem_horizon=eff_rem_h,
        stationary=False,
        device=device,
        fp16_trunk=fp16_trunk,
    )
    use_das_glob = tp.model_accepts_das_input(model)

    def _infer(rows_u16: np.ndarray, lines_i32: np.ndarray, level_i32: np.ndarray) -> np.ndarray:
        das = np.full(lines_i32.shape[0], tp.DAS_MAX_CHARGE, dtype=np.uint8) if use_das_glob else None
        return tp.infer_all7_values(
            model,
            fe,
            rows_u16,
            lines_i32,
            level_i32,
            max_lines,
            device,
            max_batch=4096,
            use_bf16=False,
            rem_horizon=eff_rem_h,
            stationary=False,
            das_u8=das,
        )

    dead_audit = _audit_dead_anchors(dead_anchor_npz, _infer)
    horizon_audit = _audit_horizon_monotonicity(
        model,
        fe,
        _infer,
        arm_meta=arm_meta,
        start_level=start_level,
        fixed_level=fixed_level,
        base_lines=base_lines,
        max_lines=max_lines,
        rem_horizon=eff_rem_h,
        device=device,
        use_das_glob=use_das_glob,
    )
    ood_probes, ood_passed, ood_total = _audit_ood_probes(
        _infer,
        start_level=start_level,
        fixed_level=fixed_level,
        base_lines=base_lines,
        max_lines=max_lines,
    )
    val_audit = _audit_val_harvest(val_harvest_npz, _infer, start_level=start_level)

    out = {
        "arm_meta": arm_meta,
        "elapsed_sec": round(time.time() - t0, 2),
        "dead_anchor_audit": dead_audit,
        "horizon_audit": horizon_audit,
        "ood_canonical_passed": ood_passed,
        "ood_canonical_total": ood_total,
        "ood_canonical_ok": ood_passed == ood_total,
        "ood_canonical_pass": f"{ood_passed}/{ood_total}",
        "ood_probes": ood_probes,
        "val_audit": val_audit,
    }
    if out_json:
        p = Path(out_json).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_dump_strict_json(out))
    return out


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tier 0, Tier 1B CRN Micro-Episodes & Tier 2 Evaluator.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build-bank", help="Build uniform-across-horizon neutral start bank.")
    pb.add_argument("--harvest-npz", required=True)
    pb.add_argument("--out-npz", required=True)
    pb.add_argument("--num-starts", type=int, default=300)
    pb.add_argument("--num-buckets", type=int, default=23)
    pb.add_argument("--max-lines", type=int, default=230)
    pb.add_argument("--start-level", type=int, default=18)
    pb.add_argument("--fixed-level", action="store_true")
    pb.add_argument("--base-lines", type=int, default=0)
    pb.add_argument("--input-speed", default="das_qt_rt18", choices=tp.VALID_INPUT_SPEEDS)
    pb.add_argument("--seed", type=int, default=20270101)

    pr = sub.add_parser("run-arm", help="Evaluate one arm (CRN micro-episodes or full games).")
    pr.add_argument("--ckpt", required=True)
    pr.add_argument("--delta-das-ckpt", default="")
    pr.add_argument("--seam-ckpt", default=DEFAULT_SEAM_CKPT)
    pr.add_argument("--out-npz", required=True)
    pr.add_argument("--out-json", default="")
    pr.add_argument("--name", default="arm")
    pr.add_argument("--input-speed", default="das_qt_rt18", choices=tp.VALID_INPUT_SPEEDS)
    pr.add_argument("--depth", type=int, default=2)
    pr.add_argument("--k1", type=int, default=0)
    pr.add_argument("--ply2-mode", default="nnb", choices=("nnb", "rt18"))
    pr.add_argument("--seed", type=int, default=92100000)
    pr.add_argument("--num-games", type=int, default=None)
    pr.add_argument("--start-bank-npz", default="")
    pr.add_argument("--horizon-pieces", type=int, default=800)
    pr.add_argument("--max-lines", type=int, default=230)
    pr.add_argument("--start-level", type=int, default=18)
    pr.add_argument("--fixed-level", action="store_true")
    pr.add_argument("--base-lines", type=int, default=0)
    pr.add_argument("--rem-horizon", type=int, default=None)
    pr.add_argument("--stationary", action="store_true")
    pr.add_argument("--max-batch", type=int, default=6144)
    pr.add_argument("--max-parents-chunk", type=int, default=1024)
    pr.add_argument("--no-fp16-trunk", action="store_true")
    pr.add_argument("--device", default="auto")
    pr.add_argument("--progress-interval-sec", type=float, default=60.0)

    pa = sub.add_parser("adjudicate", help="Symmetrized CRN adjudication of Candidate B vs Champion A.")
    pa.add_argument("--arm-a-json", required=True)
    pa.add_argument("--arm-b-json", required=True)
    pa.add_argument("--out-json", default="")
    pa.add_argument("--device", default="auto")

    pf = sub.add_parser("pair-full", help="Compare full-game cached shards with 3-zone rule.")
    pf.add_argument("--arm-a-jsons", nargs="+", required=True)
    pf.add_argument("--arm-b-jsons", nargs="+", required=True)
    pf.add_argument("--stage", default="N1", choices=("N1", "N_max", "tier1a", "diagnostic"))
    pf.add_argument("--out-json", default="")

    pt = sub.add_parser("tier0-audit", help="Run fast Tier 0 diagnostic audit.")
    pt.add_argument("--ckpt", required=True)
    pt.add_argument("--dead-anchor-npz", default=DEFAULT_DEAD_ANCHOR_NPZ)
    pt.add_argument("--val-harvest-npz", default=DEFAULT_VAL_HARVEST_NPZ)
    pt.add_argument("--start-level", type=int, default=18)
    pt.add_argument("--fixed-level", action="store_true")
    pt.add_argument("--base-lines", type=int, default=0)
    pt.add_argument("--max-lines", type=int, default=230)
    pt.add_argument("--rem-horizon", type=int, default=None)
    pt.add_argument("--out-json", default="")
    pt.add_argument("--device", default="auto")
    pt.add_argument("--fp16-trunk", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.cmd == "build-bank":
        meta = build_uniform_start_bank(
            args.harvest_npz,
            args.out_npz,
            num_starts=args.num_starts,
            num_buckets=args.num_buckets,
            max_lines=args.max_lines,
            start_level=args.start_level,
            fixed_level=args.fixed_level,
            base_lines=args.base_lines,
            input_speed=args.input_speed,
            seed=args.seed,
        )
        print(_dump_strict_json(meta), end="", flush=True)
        return 0
    if args.cmd == "run-arm":
        summary = run_arm_eval(
            ckpt=args.ckpt,
            delta_das_ckpt=args.delta_das_ckpt,
            seam_ckpt=args.seam_ckpt,
            out_npz=args.out_npz,
            out_json=args.out_json,
            name=args.name,
            input_speed=args.input_speed,
            depth=args.depth,
            k1=args.k1,
            ply2_mode=args.ply2_mode,
            seed=args.seed,
            num_games=args.num_games,
            start_bank_npz=args.start_bank_npz,
            horizon_pieces=args.horizon_pieces,
            start_level=args.start_level,
            fixed_level=args.fixed_level,
            base_lines=args.base_lines,
            max_lines=args.max_lines,
            rem_horizon=args.rem_horizon,
            stationary=args.stationary,
            max_batch=args.max_batch,
            max_parents_chunk=args.max_parents_chunk,
            fp16_trunk=not args.no_fp16_trunk,
            device_str=args.device,
            progress_interval_sec=args.progress_interval_sec,
        )
        print(_dump_strict_json(summary), end="", flush=True)
        return 0
    if args.cmd == "adjudicate":
        res = adjudicate_crn_pair(
            args.arm_a_json,
            args.arm_b_json,
            device_str=args.device,
            out_json=args.out_json,
        )
        print(_dump_strict_json(res), end="", flush=True)
        return 0
    if args.cmd == "pair-full":
        res = compare_full_game_arms(
            args.arm_a_jsons,
            args.arm_b_jsons,
            stage=args.stage,
            out_json=args.out_json,
        )
        print(_dump_strict_json(res), end="", flush=True)
        return 0
    if args.cmd == "tier0-audit":
        res = run_tier0_audit(
            args.ckpt,
            dead_anchor_npz=args.dead_anchor_npz,
            val_harvest_npz=args.val_harvest_npz,
            start_level=args.start_level,
            fixed_level=args.fixed_level,
            base_lines=args.base_lines,
            max_lines=args.max_lines,
            rem_horizon=args.rem_horizon,
            device_str=args.device,
            fp16_trunk=args.fp16_trunk,
            out_json=args.out_json,
        )
        print(_dump_strict_json(res), end="", flush=True)
        return 0
    raise AssertionError(f"Unhandled cmd={args.cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())
