#!/usr/bin/env python3
"""Lockstep simultaneous multi-arm Option A shootout on Apple Silicon MPS.

Runs K completely isolated arms (independent models, EMA models, optimizers, replay buffers,
and C++ self-play environments) in single-process round-robin lockstep so:
  - Zero multi-process MPS contention (full peak GPU utilization).
  - Exact equal-compute comparisons at identical optimizer step milestones.
  - Phase 1 (opt_steps < scaffold_opt_steps): targeted 0-hole starting well + temporary
    off-target Tetris discount so each arm cleanly establishes its assigned basin.
  - Phase 2 (opt_steps >= scaffold_opt_steps): reward shaping turned 100% OFF (1.0x raw NES
    score on every column; starts from empty L = 0 boards by default, or from an optional
    --start-pool-npz board pool when scaffold_opt_steps == 0, or optional unshaped 0-hole
    exploring starts via --phase2-seed-frac and --seed-well-range), replay & in-flight episodes
    flushed, warmup gate until balanced episodes finish, with cosine LR decay down to lr_min.
    All reported evaluations remain strictly unseeded L = 0 games.
  - Only Phase-2 pure-NES checkpoints can win best.pt / best_ema.pt when scaffold > 0,
    ending in a held-out 1,000-game paired shootout with full KxK paired deltas and SEs.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from burst_tracker import OrganicBurstTracker  # noqa: E402
import chance_mcts_search as cmcts  # noqa: E402
import deep_search as ds  # noqa: E402
import delta_das as dd  # noqa: E402
import distill_2ply as d2  # noqa: E402
import train_pilot as tp  # noqa: E402

ENDGAME_BAND_LINES = 30
TRAIN_SEARCH_MODES = (*tp.VALID_SEARCH_MODES, "mcts")


def parse_replay_bands_spec(spec: str) -> dict[str, float]:
    """Parses e.g. 'endgame=0.25,burst=0.10,reach=0.05' into {name: frac} ('' -> {})."""
    raw = spec.strip()
    if not raw:
        return {}
    out: dict[str, float] = {}
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"--replay-bands cannot be punctuation-only: {spec!r}")
    for part in parts:
        if "=" not in part:
            raise ValueError(
                f"--replay-bands entries must be name=frac (e.g. endgame=0.25,burst=0.10,reach=0.05), got {part!r}"
            )
        name_s, val_s = part.split("=", 1)
        name = name_s.strip()
        if name not in tp.REPLAY_BAND_OPTIONAL:
            raise ValueError(
                f"--replay-bands unknown band {name!r} (valid: {tp.REPLAY_BAND_OPTIONAL}; 'main' gets the remainder automatically)"
            )
        if name in out:
            raise ValueError(f"--replay-bands duplicate band {name!r} in {spec!r}")
        try:
            frac = float(val_s.strip())
        except ValueError as exc:
            raise ValueError(f"--replay-bands invalid float for {name!r}: {val_s!r}") from exc
        if not math.isfinite(frac) or frac <= 0.0:
            raise ValueError(f"--replay-bands {name!r} frac must be finite and > 0, got {frac!r}")
        out[name] = frac
    if sum(out.values()) >= 1.0:
        raise ValueError(f"--replay-bands sum must be < 1.0 (got {out})")
    return out


def parse_arms_spec(spec: str) -> list[tuple[str, int]]:
    """Parses e.g. 'c0:0,c6:6,c7:7,c9:9' or 'free:-1' into [(name, target_well), ...]."""
    arms: list[tuple[str, int]] = []
    seen: set[str] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Arm spec must be name:col (e.g. c9:9 or free:-1), got {part!r}")
        name, col_s = part.split(":", 1)
        name = tp.validate_safe_name(name.strip(), "arm name")
        if name in seen:
            raise ValueError(f"Duplicate arm name {name!r} in {spec!r}")
        col = int(col_s.strip())
        if col < -1 or col >= tp.BOARD_WIDTH:
            raise ValueError(f"Target well col must be in [-1, 9], got {col} for arm {name!r}")
        seen.add(name)
        arms.append((name, col))
    if not arms:
        raise ValueError("Must specify at least one arm in --arms")
    return arms


def parse_seed_well_range(spec: str) -> tuple[int, int] | None:
    """Parses optional inclusive well-column range 'min:max' (e.g. '2:8') or '' -> None."""
    raw = spec.strip()
    if not raw:
        return None
    parts = raw.split(":")
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError(f"--seed-well-range must be 'min:max' (e.g. '2:8'), got {spec!r}")
    try:
        lo = int(parts[0].strip())
        hi = int(parts[1].strip())
    except ValueError as exc:
        raise ValueError(f"--seed-well-range must contain integer endpoints 'min:max', got {spec!r}") from exc
    if lo < 0 or hi < lo or hi >= tp.BOARD_WIDTH:
        raise ValueError(f"--seed-well-range requires 0 <= min <= max <= 9, got {spec!r}")
    return (lo, hi)


def parse_init_ckpts_spec(spec: str, valid_arm_names: set[str]) -> dict[str, Path]:
    """Parses e.g. 'c0:/path/to/c0.pt,c9:/path/to/c9.pt' or 'warm_c0:/path,cold_c0:none'.

    When non-empty, requires full coverage of all arms (use 'arm:none' for an explicitly cold arm)
    so an arm is never silently left cold by typo.
    """
    out: dict[str, Path] = {}
    seen: set[str] = set()
    raw = spec.strip()
    if not raw:
        return out
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"--init-ckpts cannot be punctuation-only: {spec!r}")
    for part in parts:
        if ":" not in part:
            raise ValueError(f"--init-ckpts entries must be arm:path (or arm:none), got {part!r}")
        name, path_s = part.split(":", 1)
        name = name.strip()
        if name not in valid_arm_names:
            raise ValueError(f"--init-ckpts unknown arm {name!r} (valid: {sorted(valid_arm_names)})")
        if name in seen:
            raise ValueError(f"--init-ckpts duplicate arm {name!r}")
        seen.add(name)
        val_s = path_s.strip()
        if val_s.lower() == "none":
            continue
        p = Path(val_s).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--init-ckpts file not found for arm {name!r}: {p}")
        out[name] = p
    missing = sorted(valid_arm_names - seen)
    if missing:
        raise ValueError(
            f"--init-ckpts must cover all arms when specified (use arm:none for cold arms; missing: {missing})"
        )
    return out


def parse_arm_int_overrides(
    spec: str, valid_arm_names: set[str], flag_name: str, min_val: int, max_val: int
) -> dict[str, int]:
    out: dict[str, int] = {}
    raw = spec.strip()
    if not raw:
        return out
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{flag_name} cannot be punctuation-only: {spec!r}")
    for part in parts:
        if ":" not in part:
            raise ValueError(f"{flag_name} entries must be arm:int, got {part!r}")
        name, val_s = part.split(":", 1)
        name = name.strip()
        if name not in valid_arm_names:
            raise ValueError(f"{flag_name} unknown arm {name!r} (valid: {sorted(valid_arm_names)})")
        if name in out:
            raise ValueError(f"{flag_name} duplicate arm {name!r}")
        v = int(val_s.strip())
        if v < min_val or v > max_val:
            raise ValueError(f"{flag_name} for {name!r} must be in [{min_val}, {max_val}], got {v}")
        out[name] = v
    return out


def parse_arm_float_overrides(
    spec: str, valid_arm_names: set[str], flag_name: str, min_val: float
) -> dict[str, float]:
    out: dict[str, float] = {}
    raw = spec.strip()
    if not raw:
        return out
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{flag_name} cannot be punctuation-only: {spec!r}")
    for part in parts:
        if ":" not in part:
            raise ValueError(f"{flag_name} entries must be arm:float, got {part!r}")
        name, val_s = part.split(":", 1)
        name = name.strip()
        if name not in valid_arm_names:
            raise ValueError(f"{flag_name} unknown arm {name!r} (valid: {sorted(valid_arm_names)})")
        if name in out:
            raise ValueError(f"{flag_name} duplicate arm {name!r}")
        v = float(val_s.strip())
        if not math.isfinite(v) or v <= min_val:
            raise ValueError(f"{flag_name} for {name!r} must be finite and > {min_val}, got {v}")
        out[name] = v
    return out


def validate_init_ckpt_payload(
    arm_name: str,
    target_well: int,
    ckpt_path: Path,
    ckpt: dict[str, Any],
    args: argparse.Namespace,
    *,
    seam_max_teq: float = 0.0,
) -> str:
    """Validates an init checkpoint against target run config and returns weight dict key."""
    ckpt_vm = str(ckpt.get("value_mode", "prev_piece"))
    allow_cross = bool(getattr(args, "allow_cross_regime_init", False))
    base_lines = int(getattr(args, "base_lines", 0))
    raw_ck_bl = ckpt.get("base_lines", 0)
    if raw_ck_bl is None:
        raise ValueError(f"[{arm_name}] Init checkpoint {ckpt_path} has invalid base_lines=None")
    exp_use_das_env = tp.is_das_input_speed(args.input_speed)
    raw_das_enc = str(getattr(args, "das_encoding", "scalar1"))
    exp_das_enc = raw_das_enc if exp_use_das_env else "none"
    exp_use_das_globals = exp_use_das_env and (exp_das_enc != "none")
    exp_global_dim = tp.das_global_dim_for_encoding(exp_das_enc) if exp_use_das_globals else tp.BASE_GLOBAL_DIM
    raw_ck_gd = ckpt.get("global_dim", tp.BASE_GLOBAL_DIM)
    if raw_ck_gd is None:
        raise ValueError(f"[{arm_name}] Init checkpoint {ckpt_path} has invalid global_dim=None")
    checks: list[tuple[str, Any, Any]] = [
        ("model_size", args.model_size, ckpt.get("model_size")),
        ("value_mode", args.value_mode, ckpt_vm),
        ("use_das_globals", exp_use_das_globals, bool(ckpt.get("use_das_globals", False))),
        ("global_dim", exp_global_dim, int(raw_ck_gd)),
        ("stationary", bool(args.stationary), bool(ckpt.get("stationary", False))),
    ]
    if "das_encoding" in ckpt and ckpt["das_encoding"] is not None:
        checks.append(("das_encoding", exp_das_enc, str(ckpt["das_encoding"])))
    if not allow_cross:
        checks.append(("input_speed", args.input_speed, str(ckpt.get("input_speed", "10hz"))))
    checks.extend([
        ("max_lines", args.max_lines, ckpt.get("max_lines")),
        ("start_level", args.start_level, ckpt.get("start_level")),
        ("num_bins", args.num_bins, ckpt.get("num_bins")),
    ])
    if not allow_cross:
        checks.append(("fixed_level", bool(args.fixed_level), bool(ckpt.get("fixed_level", False))))
        checks.append(("base_lines", base_lines, int(raw_ck_bl)))
        exp_rem_h = (
            0
            if bool(args.stationary)
            else tp.resolve_rem_horizon(args.max_lines, int(getattr(args, "rem_horizon", 0)))
        )
        ck_rem_h = (
            0
            if bool(ckpt.get("stationary", False))
            else tp.resolve_rem_horizon(int(ckpt.get("max_lines", args.max_lines)), ckpt.get("rem_horizon"))
        )
        checks.append(("rem_horizon", exp_rem_h, ck_rem_h))
        cli_seam = str(getattr(args, "seam_ckpt", "")).strip()
        ck_seam = str(ckpt.get("seam_ckpt") or "").strip()
        if cli_seam and ck_seam and Path(ck_seam).expanduser().resolve() != Path(cli_seam).expanduser().resolve():
            raise ValueError(
                f"[{arm_name}] Init checkpoint {ckpt_path} seam_ckpt={ck_seam!r} != CLI --seam-ckpt={cli_seam!r}"
            )
    for key, expected, got in checks:
        if got != expected:
            raise ValueError(
                f"[{arm_name}] Init checkpoint {ckpt_path} mismatch on {key}: "
                f"ckpt={got!r} vs expected={expected!r}"
            )
    ckpt_tw = ckpt.get("target_well")
    if ckpt_tw is not None and int(ckpt_tw) >= 0 and target_well >= 0 and int(ckpt_tw) != target_well:
        raise ValueError(
            f"[{arm_name}] Init checkpoint {ckpt_path} target_well={ckpt_tw} != arm target_well={target_well} "
            f"(possible swapped checkpoint paths)"
        )
    exp_vmin, exp_vmax = tp.compute_hlgauss_bounds(
        args.max_lines,
        args.num_bins,
        start_level=args.start_level,
        fixed_level=args.fixed_level,
        base_lines=base_lines,
        value_mode=args.value_mode,
        seam_max_teq=seam_max_teq,
        stationary=bool(args.stationary),
        hl_v_min=args.hl_v_min,
        hl_v_max=args.hl_v_max,
    )
    if "ema_state_dict" in ckpt:
        sd_key = "ema_state_dict"
    elif "state_dict" in ckpt:
        sd_key = "state_dict"
    else:
        raise ValueError(f"[{arm_name}] Init checkpoint {ckpt_path} lacks ema_state_dict and state_dict")
    if not allow_cross:
        if "v_min" in ckpt and ckpt["v_min"] is not None and abs(float(ckpt["v_min"]) - exp_vmin) > 1e-4:
            raise ValueError(f"[{arm_name}] Init checkpoint v_min={ckpt['v_min']} != {exp_vmin}")
        if "v_max" in ckpt and ckpt["v_max"] is not None and abs(float(ckpt["v_max"]) - exp_vmax) > 1e-4:
            raise ValueError(f"[{arm_name}] Init checkpoint v_max={ckpt['v_max']} != {exp_vmax}")
        tp.validate_hlgauss_edges_match(
            ckpt[sd_key], exp_vmin, exp_vmax, f"[{arm_name}] Init checkpoint {ckpt_path}"
        )
    else:
        if ckpt.get("v_min") is None or ckpt.get("v_max") is None:
            raise ValueError(f"[{arm_name}] Cross-regime init requires non-None v_min/v_max in {ckpt_path}")
        tp.validate_hlgauss_edges_match(
            ckpt[sd_key], float(ckpt["v_min"]), float(ckpt["v_max"]), f"[{arm_name}] Source checkpoint {ckpt_path}"
        )
    return sd_key


def check_no_init_overwrite_collision(
    suite_dir: Path,
    init_ckpts: dict[str, Path],
    overwrite: bool,
    extra_input_paths: list[tuple[str, Path]] | None = None,
) -> None:
    if not overwrite:
        return
    resolved_suite = suite_dir.resolve()
    items: list[tuple[str, Path]] = [(f"--init-ckpts ({name})", p) for name, p in init_ckpts.items()]
    if extra_input_paths:
        items.extend(extra_input_paths)
    for label, p in items:
        rp = p.resolve()
        if rp == resolved_suite or resolved_suite in rp.parents:
            raise ValueError(
                f"Refusing --overwrite: {label} ({rp}) lies inside target suite_dir {resolved_suite}"
            )


def load_and_validate_start_pool_das(
    pool_path: Path, max_lines: int, *, stationary: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Loads and validates a start-pool .npz once before any suite_dir mutation."""
    return tp.load_and_validate_start_pool_das(pool_path, max_lines, stationary=stationary)


def cosine_phase2_lr(
    next_opt_step: int,
    scaffold_opt_steps: int,
    max_opt_steps: int,
    lr_max: float,
    lr_min: float,
) -> float:
    """Cosine decay over Phase-2 steps (next_opt_step in [scaffold+1 .. max_opt_steps])."""
    if next_opt_step <= scaffold_opt_steps or max_opt_steps <= scaffold_opt_steps:
        return lr_max
    prog = min(1.0, float(next_opt_step - scaffold_opt_steps) / float(max_opt_steps - scaffold_opt_steps))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def phase2_temp_scale(
    opt_steps: int,
    scaffold_opt_steps: int,
    max_opt_steps: int,
    late_temp_scale: float,
) -> float:
    """Linearly tapers exploratory temperature multipliers over the second half of Phase 2."""
    if late_temp_scale >= 1.0 or opt_steps <= scaffold_opt_steps or max_opt_steps <= scaffold_opt_steps:
        return 1.0
    prog = min(1.0, float(opt_steps - scaffold_opt_steps) / float(max_opt_steps - scaffold_opt_steps))
    if prog <= 0.5:
        return 1.0
    frac = (prog - 0.5) / 0.5
    return 1.0 + frac * (late_temp_scale - 1.0)


def top_well_str(hist: list[int], target_well: int) -> str:
    tot = sum(hist)
    if tot == 0:
        return "none"
    best_c = int(np.argmax(hist))
    best_pct = 100.0 * hist[best_c] / tot
    if target_well >= 0:
        tgt_pct = 100.0 * hist[target_well] / tot
        if best_c == target_well:
            return f"c{best_c}:{best_pct:.0f}%"
        return f"c{best_c}:{best_pct:.0f}%(tgt c{target_well}:{tgt_pct:.0f}%)"
    return f"c{best_c}:{best_pct:.0f}%"


def reset_value_head(model: tp.ConvRowTransformer) -> None:
    """Resets HL-Gauss value head logits to exact zeros (uniform neutral prior over [v_min, v_max])."""
    head = model.head
    if not (hasattr(head, "base_logits") and hasattr(head, "delta_logits")):
        raise TypeError(f"reset_value_head requires factored base_logits/delta_logits head, got {type(head).__name__}")
    with torch.no_grad():
        torch.nn.init.zeros_(head.base_logits.weight)
        torch.nn.init.zeros_(head.base_logits.bias)
        torch.nn.init.zeros_(head.delta_logits.weight)
        torch.nn.init.zeros_(head.delta_logits.bias)


class ArmRunner:
    """One completely isolated training arm with its own weights, EMA, replay, and C++ env."""

    def __init__(
        self,
        name: str,
        target_well: int,
        arm_index: int,
        args: argparse.Namespace,
        lib: Any,
        fe: tp.BoardFeatureExtractor,
        device: torch.device,
        suite_dir: Path,
        init_ckpt_path: Path | None = None,
        init_ckpt_data: dict[str, Any] | None = None,
        start_pool_data: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]
            | tuple[np.ndarray, np.ndarray, np.ndarray]
            | None
        ) = None,
        seam_eval: tp.SeamPayoutEvaluator | None = None,
        anchor_pack: tuple[dict[str, np.ndarray], np.ndarray, np.ndarray] | None = None,
        scaffold_opt_steps_override: int | None = None,
        lr_override: float | None = None,
        frozen_actor_model: tp.ConvRowTransformer | None = None,
        frozen_actor_ckpt_path: Path | None = None,
        delta_das_net: dd.DeltaDasNet | None = None,
        delta_das_ckpt_path: Path | None = None,
    ) -> None:
        self.name = name
        self.target_well = target_well
        self.arm_index = arm_index
        self.args = args
        self.lib = lib
        self.fe = fe
        self.device = device
        self.score_unit = tp.score_unit_for_level(args.start_level)
        self.base_lines = int(getattr(args, "base_lines", 0))
        self.rem_horizon = (
            0
            if bool(args.stationary)
            else tp.resolve_rem_horizon(args.max_lines, getattr(args, "rem_horizon", 0))
        )
        self.seam_eval = seam_eval
        self.seam_max_teq = (
            seam_eval.seam_max_teq_in_units(self.score_unit) if seam_eval is not None else 0.0
        )
        self.scaffold_opt_steps = (
            int(args.scaffold_opt_steps)
            if scaffold_opt_steps_override is None
            else int(scaffold_opt_steps_override)
        )
        self.arm_lr = float(args.lr) if lr_override is None else float(lr_override)
        self.arm_lr_min = min(float(args.lr_min), self.arm_lr)
        self.phase2_seed_frac = float(getattr(args, "phase2_seed_frac", 0.0))
        self.use_bf16 = False
        self.use_das = tp.is_das_input_speed(args.input_speed)
        self.is_rt18 = tp.is_rt18_input_speed(args.input_speed)
        self.init_ckpt_path = init_ckpt_path.resolve() if init_ckpt_path is not None else None
        raw_pool_npz = str(getattr(args, "start_pool_npz", "")).strip()
        self.start_pool_path = Path(raw_pool_npz).expanduser().resolve() if raw_pool_npz else None
        self.start_pool_frac = float(getattr(args, "start_pool_frac", 0.0))
        self.start_pool_size = int(start_pool_data[0].shape[0]) if start_pool_data is not None else 0

        self.run_dir = suite_dir / name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"

        # Deterministic per-arm seed gives each arm independent initialization and training RNG.
        arm_seed = int(args.seed) + arm_index * 100003
        self.arm_seed = arm_seed
        torch.manual_seed(arm_seed)
        self.np_rng = np.random.default_rng(arm_seed)

        self.das_encoding = (
            str(getattr(args, "das_encoding", "scalar1")) if self.use_das else "none"
        )
        self.model_use_das = self.use_das and (self.das_encoding != "none")
        self.is_das_free_base = self.use_das and (not self.model_use_das)
        self.delta_das_net = delta_das_net
        self.delta_das_ckpt_path = delta_das_ckpt_path.resolve() if delta_das_ckpt_path is not None else None
        if self.is_das_free_base and self.delta_das_net is None:
            raise ValueError(f"[{self.name}] das_encoding='none' on DAS+QT input speeds requires delta_das_net")
        self.model = tp.build_tabula_rasa_model(
            args.model_size,
            args.max_lines,
            args.num_bins,
            start_level=args.start_level,
            fixed_level=args.fixed_level,
            base_lines=self.base_lines,
            value_mode=args.value_mode,
            seam_max_teq=self.seam_max_teq,
            stationary=bool(args.stationary),
            hl_v_min=args.hl_v_min,
            hl_v_max=args.hl_v_max,
            use_das_globals=self.model_use_das,
            das_encoding=self.das_encoding,
        ).to(device)
        self.reset_value_head = bool(getattr(args, "reset_value_head", False))
        self.freeze_trunk = bool(getattr(args, "freeze_trunk", False))
        self.actor_model = frozen_actor_model
        self.actor_fp16_trunk = bool(getattr(args, "actor_fp16_trunk", False))
        self.actor_fp16_model: tp.ConvRowTransformer | None = None
        self._actor_fp16_opt_steps = -1
        self.frozen_actor_ckpt_path = frozen_actor_ckpt_path.resolve() if frozen_actor_ckpt_path is not None else None
        if self.init_ckpt_path is not None:
            self._load_init_weights(self.init_ckpt_path, preloaded=init_ckpt_data)
        if self.reset_value_head:
            reset_value_head(self.model)
        if self.freeze_trunk:
            for pname, p in self.model.named_parameters():
                if not pname.startswith("head."):
                    p.requires_grad_(False)
        self.ema_model = copy.deepcopy(self.model).to(device)
        self.ema_model.eval()
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError(f"[{self.name}] No trainable parameters remain after --freeze-trunk")
        self.optimizer = torch.optim.AdamW(
            trainable_params, lr=self.arm_lr, weight_decay=args.weight_decay
        )

        self.in_phase2 = self.scaffold_opt_steps <= 0
        self.seed_well_range = parse_seed_well_range(args.seed_well_range)
        init_seed_frac = self.phase2_seed_frac if self.in_phase2 else args.phase1_seed_frac
        init_tw = -1 if self.in_phase2 else target_well
        init_mult = 1.0 if (self.in_phase2 or target_well < 0) else args.off_target_tet_mult
        init_well_range = (
            self.seed_well_range
            if (self.seed_well_range is not None and init_tw < 0 and init_seed_frac > 0.0)
            else None
        )

        self.env = tp.CppBatchEnv(
            lib,
            args.num_games,
            args.max_lines,
            args.max_pieces,
            seed_frac=init_seed_frac,
            seed=arm_seed,
            start_level=args.start_level,
            fixed_level=args.fixed_level,
            base_lines=self.base_lines,
            seed_max_h=args.seed_max_h,
            target_well=init_tw,
            off_target_tet_mult=init_mult,
            input_speed=args.input_speed,
            stationary=bool(args.stationary),
            seed_well_range=init_well_range,
        )
        if self.start_pool_frac > 0.0:
            if start_pool_data is None:
                assert self.start_pool_path is not None
                start_pool_data = load_and_validate_start_pool_das(
                    self.start_pool_path, args.max_lines, stationary=bool(args.stationary)
                )
                self.start_pool_size = int(start_pool_data[0].shape[0])
            if len(start_pool_data) == 4:
                p_rows, p_lines, p_prev, p_das = start_pool_data
            elif len(start_pool_data) == 3:
                p_rows, p_lines, p_prev = start_pool_data
                p_das = None
            else:
                raise ValueError(
                    f"[{name}] start_pool_data must be a 3-tuple or 4-tuple, got len={len(start_pool_data)}"
                )
            if p_das is not None and not self.use_das:
                raise ValueError(
                    f"[{name}] Start pool {self.start_pool_path} contains 'das' column "
                    f"which is only supported for input_speed='das_qt' or 'das_qt_rt18' (got {args.input_speed!r})"
                )
            self.env.set_start_pool(self.start_pool_frac, p_rows, p_lines, p_prev, pool_das=p_das)
            self.env.reset_all(arm_seed, force_vanilla=False)
            print(
                f"[start_pool] arm={name} loaded {self.start_pool_size:,} boards from "
                f"{self.start_pool_path} (pool_frac={self.start_pool_frac:.2f}"
                + (", das=pool" if p_das is not None else "")
                + ")",
                flush=True,
            )
        band_fracs = parse_replay_bands_spec(str(args.replay_bands))
        if band_fracs:
            total_cap = int(args.replay_capacity)
            caps: dict[str, int] = {}
            used_cap = 0
            for band_name, frac in band_fracs.items():
                c_n = max(1, int(round(total_cap * frac)))
                caps[band_name] = c_n
                used_cap += c_n
            caps["main"] = max(1, total_cap - used_cap)
            end_min_line = max(0, int(args.max_lines) - ENDGAME_BAND_LINES) if "endgame" in band_fracs else 0
            self.replay: tp.ReplayBuffer | tp.BandStratifiedReplayBuffer = tp.BandStratifiedReplayBuffer(
                caps,
                band_fracs,
                end_min_line,
                store_das=self.use_das,
            )
        else:
            self.replay = tp.ReplayBuffer(args.replay_capacity, store_das=self.use_das)
        self.pending = tp.PendingEpisodeQueue()
        self.base_temp_mults = tp.make_temp_schedule(args.num_games, args.temp_profile)
        self.burst_tracker = OrganicBurstTracker(
            args.num_games,
            args.max_lines,
            args.max_pieces,
            burst_game_frac=float(getattr(args, "burst_game_frac", 0.0)),
            burst_max_start=int(getattr(args, "burst_max_start", 0)),
            clean_frac=float(getattr(args, "burst_clean_frac", 0.50)),
            height_frac=float(getattr(args, "burst_height_frac", 0.25)),
            rng=np.random.default_rng(arm_seed + 54321),
            early_frac=float(getattr(args, "burst_early_frac", 0.50)),
        )
        self.dead_cand_max_per_tick = int(getattr(args, "dead_cand_max_per_tick", 0))
        self.dead_cand_added = 0
        self.ply2_dead_max_per_tick = int(getattr(args, "ply2_dead_max_per_tick", 0))
        self.ply2_dead_added = 0
        self.is_mcts = str(args.search_mode) == "mcts"
        self.mcts_dead_max_per_tick = int(getattr(args, "mcts_dead_max_per_tick", 0))
        self.mcts_dead_added = 0
        self.mcts_dead_seen = 0
        self.mcts_floor_leaves = 0
        self.mcts_stats: ds.SearchStats | None = ds.SearchStats() if self.is_mcts else None
        self.mcts_ctx: cmcts.CppBatchMcts | None = None
        if self.is_mcts:
            mcts_lib = cmcts.load_mcts_lib()
            cfg_m = cmcts.ChanceMctsConfig(
                name=f"online_mcts_s{int(args.mcts_sims)}_k{int(args.mcts_k_root)}",
                num_sims=int(args.mcts_sims),
                k_root=int(args.mcts_k_root),
                c_puct=float(args.mcts_c_puct),
                prior_temp=float(args.mcts_prior_temp),
                backup_mode="max",
                dedup=True,
            )
            self.mcts_ctx = cmcts.CppBatchMcts(
                mcts_lib,
                int(args.num_games),
                int(args.max_lines),
                int(args.start_level),
                bool(args.fixed_level),
                int(self.base_lines),
                float(self.score_unit),
                float(self.model.head.v_max),
                cfg_m,
                seam_enabled=(self.seam_eval is not None),
                dead_leaf_cap=self.mcts_dead_max_per_tick,
                dead_leaf_seed=arm_seed + 9876543,
            )
        self.dead_weight = float(getattr(args, "dead_weight", 0.0))
        self.dead_batch = int(getattr(args, "dead_batch", 0))
        self.dead_replay: tp.DeadLeafReplayBuffer | None = (
            tp.DeadLeafReplayBuffer(
                int(getattr(args, "dead_replay_capacity", 50000)),
                store_das=self.use_das,
            )
            if self.dead_weight > 0.0
            else None
        )
        self.ret_weight = float(getattr(args, "ret_weight", 1.0))
        self.diff_weight = float(getattr(args, "diff_weight", 0.0))
        self.sib_v7_weight = float(getattr(args, "sib_v7_weight", 0.0))
        self.sib_piece_diff_weight = float(getattr(args, "sib_piece_diff_weight", 0.0))
        self.diff_delta = float(getattr(args, "diff_delta", 0.05))
        self.diff_batch_dec = int(getattr(args, "diff_batch_dec", 0))
        self.need_sib_replay = (
            (self.diff_weight > 0.0)
            or (self.sib_v7_weight > 0.0)
            or (self.sib_piece_diff_weight > 0.0)
        )
        self.collect_sib_v7 = (self.sib_v7_weight > 0.0) or (self.sib_piece_diff_weight > 0.0)
        self.rt18_ply2_mode = str(getattr(args, "rt18_ply2_mode", "nnb"))
        self.rt18_ply2_k1 = int(getattr(args, "rt18_ply2_k1", 0))
        self.rt18_sib_k_pad = int(getattr(args, "rt18_sib_k_pad", 12))
        self.rt18_deep_cfg: ds.DeepSearchConfig | None = None
        if self.is_rt18 and args.search_mode == "full_2ply":
            ds.bind_deep_search_lib(self.lib)
            self.rt18_deep_cfg = ds.DeepSearchConfig(
                name=f"rt18_k{self.rt18_ply2_k1}_{self.rt18_ply2_mode}",
                depth=2,
                k1=self.rt18_ply2_k1,
                ply2_mode=self.rt18_ply2_mode,
                dedup=True,
                max_parents_chunk=int(getattr(args, "ply2_max_pairs_chunk", 1024)),
            )
            self.rt18_deep_cfg.validate()
        sib_k_pad = (
            int(args.mcts_k_root)
            if self.is_mcts
            else (self.rt18_sib_k_pad if self.is_rt18 else max(2, int(args.ply2_top_k)))
        )
        self.sib_replay: tp.SibDiffReplayBuffer | None = (
            tp.SibDiffReplayBuffer(
                int(getattr(args, "sib_replay_capacity", 100000)),
                k_pad=sib_k_pad,
                store_das=self.use_das,
                store_v7=self.collect_sib_v7,
            )
            if self.need_sib_replay
            else None
        )
        self.anchor_weight = float(getattr(args, "anchor_weight", 0.0))
        self.anchor_batch = int(getattr(args, "anchor_batch", 0))
        self.anchor_data = anchor_pack[0] if anchor_pack is not None else None
        self.anchor_train_idx = anchor_pack[1] if anchor_pack is not None else None
        self.anchor_val_idx = anchor_pack[2] if anchor_pack is not None else None
        self.use_v2diff_step = (
            self.need_sib_replay
            or (self.anchor_weight > 0.0)
            or (self.dead_weight > 0.0)
            or (self.ret_weight != 1.0)
            or self.is_das_free_base
        )
        raw_save_ld = str(getattr(args, "save_low_das_npz", "")).strip()
        self.save_low_das_path = Path(raw_save_ld).expanduser().resolve() if raw_save_ld else None
        self.low_das_buf: tp.LowDasBoardBuffer | None = (
            tp.LowDasBoardBuffer(int(getattr(args, "low_das_capacity", 50000)))
            if self.save_low_das_path is not None
            else None
        )
        self.eval_ema_wrapped: tp.ConvRowTransformer | dd.FactorizedDasModel | None = None
        self.eval_online_wrapped: tp.ConvRowTransformer | dd.FactorizedDasModel | None = None
        self.frozen_actor_wrapped: dd.FactorizedDasModel | None = None
        self.ret_loss_sum = 0.0
        self.diff_loss_sum = 0.0
        self.sib_v7_loss_sum = 0.0
        self.sib_pdiff_loss_sum = 0.0
        self.dead_loss_sum = 0.0
        self.anc_loss_sum = 0.0

        self.ep_rows = np.empty((args.num_games, args.max_pieces, tp.BOARD_ROWS), dtype=np.uint16)
        self.ep_piece = np.empty((args.num_games, args.max_pieces), dtype=np.uint8)
        self.ep_lines = np.empty((args.num_games, args.max_pieces), dtype=np.int32)
        self.ep_level = np.empty((args.num_games, args.max_pieces), dtype=np.int32)
        self.ep_das: np.ndarray | None = (
            np.empty((args.num_games, args.max_pieces), dtype=np.uint8) if self.use_das else None
        )
        self.ep_reward = np.empty((args.num_games, args.max_pieces), dtype=np.float32)
        self.ep_terminal = np.empty((args.num_games, args.max_pieces), dtype=np.uint8)
        self.ep_regret = np.empty((args.num_games, args.max_pieces), dtype=np.float32)
        self.ep_len = np.zeros(args.num_games, dtype=np.int32)
        self.game_indices = np.arange(args.num_games, dtype=np.int32)

        self.opt_steps = 0
        if self.actor_fp16_trunk:
            self._refresh_actor_fp16_model()
        self.phase2_opt_steps = 0
        self.phase2_games_done = 0
        self.sp_games = 0
        self.sp_transitions = 0
        self.sp_boards = 0
        self.ply2_trig_sum = 0
        self.ply2_act_sum = 0
        self.train_budget = 0.0
        self.budget_clipped_samples = 0.0
        self.max_steps_per_tick = max(
            32, int(math.ceil(8.0 * args.num_games * args.replay_ratio / args.batch_size))
        )
        wave_horizon = float(args.max_pieces) if args.stationary else max(64.0, 3.0 * float(args.max_lines))
        self.max_train_budget = max(
            32.0 * float(args.batch_size),
            4.0 * args.replay_ratio * float(args.ema_flush_min),
            args.replay_ratio * float(args.num_games) * wave_horizon,
        )
        self.phase2_slot_done = np.zeros(args.num_games, dtype=np.bool_)
        self.phase2_warmup_slots = (
            max(1, int(math.ceil(0.90 * args.num_games)))
            if (self.scaffold_opt_steps > 0 or init_ckpt_path is not None)
            else 0
        )
        self.loss_sum = 0.0
        self.loss_cnt = 0
        self.best_online_score = -1.0
        self.best_ema_score = -1.0

        cfg = {
            "arm_name": self.name,
            "target_well": target_well,
            "arm_seed": arm_seed,
            "arm_scaffold_opt_steps": self.scaffold_opt_steps,
            "arm_lr": self.arm_lr,
            "arm_lr_min": self.arm_lr_min,
            "init_ckpt_path": str(self.init_ckpt_path) if self.init_ckpt_path is not None else "",
            "frozen_actor_ckpt_path": str(self.frozen_actor_ckpt_path) if self.frozen_actor_ckpt_path is not None else "",
            "seam_ckpt_path": str(self.seam_eval.ckpt_path) if self.seam_eval is not None else "",
            "seam_max_teq": self.seam_max_teq,
            "effective_rem_horizon": self.rem_horizon,
            "start_pool_path": str(self.start_pool_path) if self.start_pool_path is not None else "",
            "start_pool_size": self.start_pool_size,
            "effective_burst_max_start": self.burst_tracker.max_start,
            "effective_phase1_tet_mult": init_mult,
            "score_unit": self.score_unit,
            "v_min": float(self.model.head.v_min),
            "v_max": float(self.model.head.v_max),
            **{k: v for k, v in vars(args).items() if not k.startswith("_")},
        }
        tp.atomic_json_save(cfg, self.run_dir / "config.json")

    def _load_init_weights(self, ckpt_path: Path, preloaded: dict[str, Any] | None = None) -> None:
        ckpt = preloaded if preloaded is not None else torch.load(ckpt_path, map_location="cpu", weights_only=False)
        use_ema_key = validate_init_ckpt_payload(
            self.name, self.target_well, ckpt_path, ckpt, self.args, seam_max_teq=self.seam_max_teq
        )
        allow_cross = bool(getattr(self.args, "allow_cross_regime_init", False))
        src_sd = ckpt[use_ema_key]
        if allow_cross:
            # Preserve the target model's HL-Gauss bin grid buffers (head.edges / head.centers)
            # so cross-regime loading rescales the existing bin logits cleanly onto the new support.
            filtered_sd = {k: v for k, v in src_sd.items() if k not in ("head.edges", "head.centers")}
            load_res = self.model.load_state_dict(filtered_sd, strict=False)
            if not set(load_res.missing_keys).issubset({"head.edges", "head.centers"}) or load_res.unexpected_keys:
                raise RuntimeError(
                    f"[{self.name}] Unexpected key mismatch on cross-regime load: "
                    f"missing={load_res.missing_keys}, unexpected={load_res.unexpected_keys}"
                )
        else:
            self.model.load_state_dict(src_sd, strict=True)
        tp.validate_hlgauss_edges_match(
            self.model.state_dict(),
            float(self.model.head.v_min),
            float(self.model.head.v_max),
            f"[{self.name}] Post-load model",
            tol=1e-4,
        )
        extra_note = ""
        if allow_cross:
            extra_note = (
                f" [cross-regime hl: ({ckpt.get('v_min')}, {ckpt.get('v_max')})x{ckpt.get('num_bins')} -> "
                f"({float(self.model.head.v_min):.2f}, {float(self.model.head.v_max):.2f})x{self.args.num_bins}]"
            )
        print(
            f"[init_ckpt] arm={self.name} loaded {use_ema_key} from {ckpt_path} "
            f"(ckpt_opt={ckpt.get('opt_steps', 0)}, value_mode={ckpt.get('value_mode', 'prev_piece')}){extra_note}",
            flush=True,
        )

    def close(self) -> None:
        if self.mcts_ctx is not None:
            self.mcts_ctx.close()
            self.mcts_ctx = None
        self.env.close()

    @property
    def is_phase2_trained(self) -> bool:
        return self.phase2_opt_steps > 0

    def _enter_phase2(self) -> None:
        if self.in_phase2:
            return
        self.in_phase2 = True
        self.phase2_games_done = 0
        self.phase2_slot_done.fill(False)
        p2_seed = float(self.phase2_seed_frac)
        self.env.set_scaffold(seed_frac=p2_seed, target_well=-1, off_target_tet_mult=1.0)
        if p2_seed > 0.0 and self.seed_well_range is not None:
            self.env.set_seed_well_range(self.seed_well_range[0], self.seed_well_range[1])
        else:
            self.env.set_seed_well_range(-1, -1)
        # Reset in-flight scaffolded episodes and flush Phase-1 transitions so Phase 2
        # trains strictly on unshaped 1.0x raw NES score (with optional persistent start seeding).
        self.env.reset_all(self.arm_seed + 777777, force_vanilla=(p2_seed == 0.0))
        self.ep_len.fill(0)
        self.burst_tracker.reset_all()
        self.pending.clear()
        self.replay.clear()
        if self.sib_replay is not None:
            self.sib_replay.clear()
        if self.dead_replay is not None:
            self.dead_replay.clear()
        self.train_budget = 0.0
        range_str = (
            f" well_range={self.seed_well_range[0]}:{self.seed_well_range[1]}"
            if (p2_seed > 0.0 and self.seed_well_range is not None)
            else ""
        )
        print(
            f"[phase2] arm={self.name} entered pure NES-score Phase 2 at opt={self.opt_steps:,} "
            f"(seed_frac={p2_seed:.2f}{range_str}, all wells 1.0x, replay flushed, "
            f"warmup={self.phase2_warmup_slots}/{self.args.num_games} slots)",
            flush=True,
        )

    def _update_lr(self, next_opt_step: int) -> float:
        lr = cosine_phase2_lr(
            next_opt_step,
            self.scaffold_opt_steps,
            self.args.max_opt_steps,
            self.arm_lr,
            self.arm_lr_min,
        )
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr

    def _wrap_if_das_free(self, net: tp.ConvRowTransformer) -> tp.ConvRowTransformer | dd.FactorizedDasModel:
        if not self.is_das_free_base:
            return net
        assert self.delta_das_net is not None
        if net is self.model:
            if self.eval_online_wrapped is None:
                self.eval_online_wrapped = dd.FactorizedDasModel(net, self.delta_das_net)
            return self.eval_online_wrapped
        if net is self.ema_model:
            if self.eval_ema_wrapped is None:
                self.eval_ema_wrapped = dd.FactorizedDasModel(net, self.delta_das_net)
            return self.eval_ema_wrapped
        return dd.FactorizedDasModel(net, self.delta_das_net)

    def _refresh_actor_fp16_model(self) -> None:
        if not self.actor_fp16_trunk:
            return
        src = self.actor_model if self.actor_model is not None else self.ema_model
        # Frozen actor only needs to be converted once; live EMA skips redundant refreshes when opt_steps is unchanged.
        if self.actor_fp16_model is not None:
            if self.actor_model is not None or self._actor_fp16_opt_steps == self.opt_steps:
                return
        self.actor_fp16_model = None
        fp16_copy = copy.deepcopy(src)
        fp16_copy.eval()
        fp16_copy.enable_fp16_trunk_inference()
        if self.is_das_free_base:
            assert self.delta_das_net is not None
            self.actor_fp16_model = dd.FactorizedDasModel(fp16_copy, self.delta_das_net)  # type: ignore[assignment]
        else:
            self.actor_fp16_model = fp16_copy
        self._actor_fp16_opt_steps = self.opt_steps

    def _replay_ready(self) -> bool:
        if self.replay.size < self.args.min_replay:
            return False
        if self.sib_replay is not None and self.sib_replay.size < max(64, self.diff_batch_dec):
            return False
        if self.in_phase2 and int(self.phase2_slot_done.sum()) < self.phase2_warmup_slots:
            return False
        return True

    def _sample_anchor_batch(self) -> dict[str, np.ndarray] | None:
        if self.anchor_weight <= 0.0 or self.anchor_data is None or self.anchor_train_idx is None:
            return None
        idx = self.anchor_train_idx[
            self.np_rng.integers(0, self.anchor_train_idx.size, size=self.anchor_batch)
        ]
        out: dict[str, np.ndarray] = {
            "rows": self.anchor_data["b_rows"][idx],
            "lines": self.anchor_data["b_lines"][idx].astype(np.int32, copy=False),
            "level": self.anchor_data["b_level"][idx].astype(np.int32, copy=False),
            "v7": self.anchor_data["b_v7"][idx].astype(np.float32, copy=False),
            "mask": (self.anchor_data["b_v7_mask"][idx] > 0).astype(np.float32, copy=False),
        }
        if self.use_das:
            if "b_das" not in self.anchor_data:
                raise KeyError("DAS+QT anchor data missing required 'b_das' array")
            out["das"] = self.anchor_data["b_das"][idx].astype(np.uint8, copy=False)
        return out

    def _ingest_ply2_dead_leaves(self, dead_out: dict[str, np.ndarray] | None) -> None:
        if self.dead_replay is None or not dead_out:
            return
        d_rows = dead_out["rows"]
        d_lines = dead_out["lines"]
        d_level = dead_out["level"]
        d_das = dead_out.get("das") if self.use_das else None
        if self.is_das_free_base and d_das is not None:
            keep = d_das >= tp.DAS_FULL_THRESHOLD
            d_rows, d_lines, d_level, d_das = d_rows[keep], d_lines[keep], d_level[keep], d_das[keep]
        if d_rows.shape[0] > 0:
            self.ply2_dead_added += self.dead_replay.add_batch(d_rows, d_lines, d_level, das=d_das)

    def step_tick(self, opt_cap: int) -> int:
        """Executes one lockstep self-play tick + any earned replay updates up to opt_cap."""
        if self.opt_steps >= opt_cap:
            return 0
        if (not self.in_phase2) and self.opt_steps >= self.scaffold_opt_steps:
            self._enter_phase2()

        total = self.env.expand()
        if total == 0:
            raise RuntimeError(f"[{self.name}] Unexpected 0 candidates with auto_reset=True")
        if np.any(self.env.offsets[1:] <= self.env.offsets[:-1]):
            raise RuntimeError(f"[{self.name}] Active self-play game produced 0 legal candidates")

        t_scale = phase2_temp_scale(
            self.opt_steps,
            self.scaffold_opt_steps,
            self.args.max_opt_steps,
            self.args.late_temp_scale,
        )
        cur_temps = self.base_temp_mults if t_scale >= 1.0 else (self.base_temp_mults * np.float32(t_scale))
        if self.actor_fp16_model is not None:
            search_model: Any = self.actor_fp16_model
        elif self.actor_model is not None:
            if self.is_das_free_base:
                if self.frozen_actor_wrapped is None:
                    self.frozen_actor_wrapped = self._wrap_if_das_free(self.actor_model)  # type: ignore[assignment]
                search_model = self.frozen_actor_wrapped
            else:
                search_model = self.actor_model
        else:
            search_model = self._wrap_if_das_free(self.model)

        if self.is_rt18:
            rt_details: dict[str, Any] | None = None
            if self.rt18_deep_cfg is not None:
                rt_details = {} if (self.in_phase2 and self.sib_replay is not None) else None
                dead_out_rt: dict[str, np.ndarray] | None = (
                    {}
                    if (self.in_phase2 and self.dead_replay is not None and self.ply2_dead_max_per_tick > 0)
                    else None
                )
                tick_stats = ds.SearchStats()
                total_plans = ds.compute_rt18_deep_plan_q_values(
                    self.lib,
                    self.env,
                    total,
                    search_model,
                    self.fe,
                    self.rt18_deep_cfg,
                    max_lines=self.args.max_lines,
                    start_level=self.args.start_level,
                    fixed_level=self.args.fixed_level,
                    score_unit=self.score_unit,
                    device=self.device,
                    max_batch=self.args.max_infer_batch,
                    use_bf16=self.use_bf16,
                    stats=tick_stats,
                    base_lines=self.base_lines,
                    seam_eval=self.seam_eval,
                    rem_horizon=self.rem_horizon,
                    stationary=bool(self.args.stationary),
                    clip_v_max=float(self.model.head.v_max),
                    details_out=rt_details,
                    include_v1_in_details=False,
                    dead_out=dead_out_rt,
                    dead_max_collect=self.ply2_dead_max_per_tick,
                )
                n_eval = int(tick_stats.uniq_boards_eval)
                self.sp_boards += n_eval
                self.ply2_trig_sum += int(tick_stats.deep_moves_triggered)
                self.ply2_act_sum += int(tick_stats.moves_total)
                self._ingest_ply2_dead_leaves(dead_out_rt)
            else:
                total_plans, n_eval = tp.compute_rt18_plan_q_values(
                    self.env,
                    total,
                    search_model,
                    self.fe,
                    self.args.max_lines,
                    self.device,
                    self.args.max_infer_batch,
                    self.use_bf16,
                    score_unit=self.score_unit,
                    use_train_reward=True,
                    seam_eval=self.seam_eval,
                    rem_horizon=self.rem_horizon,
                    stationary=bool(self.args.stationary),
                )
                self.sp_boards += n_eval
            chosen_plan, regret = self.env.select_boltzmann_plans(
                total_plans,
                cur_temps,
                self.args.min_tau,
                self.args.max_tau,
                top_k=self.args.boltz_top_k,
            )
            override_cands: np.ndarray | None = None
            if self.in_phase2 and self.burst_tracker.burst_game_frac > 0.0:
                picked_b = self.burst_tracker.pick_moves(self.env, self.ep_len, min_candidates=1)
                b_mask = picked_b >= 0
                if bool(b_mask.any()):
                    override_cands = picked_b
                    regret[b_mask] = np.float32(tp.BURST_REGRET_SENTINEL)
            n_done = self.env.step_rt(chosen_plan, auto_reset=True, override_cand_local=override_cands)
            assert self.env.chosen_cand_local is not None
            g_cand_idx = self.env.offsets[:-1] + self.env.chosen_cand_local
            if self.sib_replay is not None and rt_details:
                sib_rt = ds.pack_rt18_siblings(
                    self.env,
                    total,
                    rt_details["v7_2ply"],
                    rt_details["seam_payout"],
                    rt_details["kept_cands"],
                    self.rt18_sib_k_pad,
                    np.float32(1.0 / self.score_unit),
                    has_seam=(self.seam_eval is not None),
                    v_max=float(self.model.head.v_max),
                    collect_v7=self.collect_sib_v7,
                    chosen_cand_local=self.env.chosen_cand_local,
                )
                if sib_rt:
                    self.sib_replay.add_batch(sib_rt)
        else:
            if self.actor_fp16_model is not None:
                search_model = self.actor_fp16_model
            elif self.actor_model is not None:
                search_model = self.actor_model
            else:
                search_model = self.model
            if self.is_mcts:
                assert self.mcts_ctx is not None and self.mcts_stats is not None
                prev_uniq = int(self.mcts_stats.uniq_boards_eval)
                prev_trig = int(self.mcts_stats.deep_moves_triggered)
                prev_act = int(self.mcts_stats.moves_total)
                if self.sib_replay is not None:
                    seam_buf = np.zeros(total, dtype=np.float32)
                    _q1, q_vals, records, floor_info = cmcts.compute_chance_mcts_with_7head(
                        self.lib,
                        self.mcts_ctx,
                        self.env,
                        total,
                        search_model,
                        self.fe,
                        k_keep=int(self.args.mcts_k_root),
                        max_lines=self.args.max_lines,
                        score_unit=self.score_unit,
                        device=self.device,
                        max_batch=self.args.max_infer_batch,
                        use_bf16=self.use_bf16,
                        stats=self.mcts_stats,
                        rem_horizon=self.rem_horizon,
                        seam_eval=self.seam_eval,
                        seam_payout_out=seam_buf,
                    )
                    self.mcts_floor_leaves += int(floor_info.get("floor_leaves", 0))
                    if self.in_phase2 and records:
                        sib_pack = cmcts.pack_mcts_siblings_for_replay(
                            self.env,
                            records,
                            q_vals,
                            seam_buf,
                            self.sib_replay.k_pad,
                            np.float32(1.0 / self.score_unit),
                            has_seam=(self.seam_eval is not None),
                            collect_v7=self.collect_sib_v7,
                        )
                        if sib_pack:
                            self.sib_replay.add_batch(sib_pack)
                else:
                    q_vals = cmcts.compute_chance_mcts_q_values(
                        self.lib,
                        self.mcts_ctx,
                        self.env,
                        total,
                        search_model,
                        self.fe,
                        max_lines=self.args.max_lines,
                        score_unit=self.score_unit,
                        device=self.device,
                        max_batch=self.args.max_infer_batch,
                        use_bf16=self.use_bf16,
                        stats=self.mcts_stats,
                        rem_horizon=self.rem_horizon,
                        seam_eval=self.seam_eval,
                    )
                n_eval = int(self.mcts_stats.uniq_boards_eval) - prev_uniq
                n_trig = int(self.mcts_stats.deep_moves_triggered) - prev_trig
                n_act = int(self.mcts_stats.moves_total) - prev_act
                if self.in_phase2 and self.dead_replay is not None and self.mcts_dead_max_per_tick > 0:
                    d_rows, d_lines, d_level, d_seen = cmcts.get_mcts_dead_leaves(self.mcts_ctx)
                    self.mcts_dead_seen += d_seen
                    if d_lines.size > 0:
                        self.mcts_dead_added += self.dead_replay.add_batch(d_rows, d_lines, d_level)
            else:
                sib_out: dict[str, np.ndarray] | None = (
                    {} if (self.in_phase2 and self.sib_replay is not None) else None
                )
                dead_out: dict[str, np.ndarray] | None = (
                    {}
                    if (self.in_phase2 and self.dead_replay is not None and self.ply2_dead_max_per_tick > 0)
                    else None
                )
                q_vals, n_eval, n_trig, n_act = tp.compute_search_q_values(
                    self.env,
                    total,
                    search_model,
                    self.fe,
                    self.args.max_lines,
                    self.device,
                    self.args.max_infer_batch,
                    self.use_bf16,
                    score_unit=self.score_unit,
                    value_mode=self.args.value_mode,
                    search_mode=self.args.search_mode,
                    ply2_top_k=self.args.ply2_top_k,
                    max_pairs_chunk=int(getattr(self.args, "ply2_max_pairs_chunk", 1024)),
                    seam_eval=self.seam_eval,
                    rem_horizon=self.rem_horizon,
                    stationary=bool(self.args.stationary),
                    sib_out=sib_out,
                    collect_sib_v7=self.collect_sib_v7,
                    dead_out=dead_out,
                    dead_max_collect=self.ply2_dead_max_per_tick,
                )
                if self.sib_replay is not None and sib_out:
                    self.sib_replay.add_batch(sib_out)
                self._ingest_ply2_dead_leaves(dead_out)
            self.sp_boards += n_eval
            self.ply2_trig_sum += n_trig
            self.ply2_act_sum += n_act
            chosen, regret = self.env.select_boltzmann(
                q_vals,
                cur_temps,
                self.args.min_tau,
                self.args.max_tau,
                top_k=self.args.boltz_top_k,
            )
            if self.in_phase2:
                self.burst_tracker.apply_overrides(self.env, self.ep_len, chosen, regret)
            g_cand_idx = self.env.offsets[:-1] + chosen
            n_done = self.env.step(chosen, auto_reset=True)

        if self.dead_cand_max_per_tick > 0 and self.in_phase2 and (
            self.dead_replay is not None or self.replay.size > 0
        ):
            dead_m = (self.env.terminal[:total] == 1) & (self.env.hit_line_cap[:total] == 0)
            if self.is_das_free_base:
                dead_m = dead_m & (self.env.das[:total] >= tp.DAS_FULL_THRESHOLD)
            if bool(np.any(dead_m)):
                dead_m[g_cand_idx] = False
                dead_idx = np.flatnonzero(dead_m)
                if dead_idx.size > 0:
                    k_dead = min(int(dead_idx.size), self.dead_cand_max_per_tick)
                    if dead_idx.size > k_dead:
                        pick_d = self.np_rng.choice(dead_idx, size=k_dead, replace=False)
                    else:
                        pick_d = dead_idx
                    if self.dead_replay is not None:
                        # Dead non-cap boards have zero legal moves for every piece: supervise all 7 heads = 0.0.
                        self.dead_replay.add_batch(
                            self.env.rows[pick_d],
                            self.env.lines[pick_d],
                            self.env.level[pick_d],
                            das=self.env.das[pick_d] if self.use_das else None,
                        )
                    else:
                        if self.args.value_mode == "next_piece":
                            p_dead = self.np_rng.integers(0, tp.NUM_PIECES, size=k_dead, dtype=np.uint8)
                        else:
                            p_dead = self.env.piece[pick_d]
                        # Route synthetic rejected-candidate 0.0 labels to `main` so they do not
                        # crowd out burst/reach recovery trajectories or endgame transitions.
                        dead_dst = (
                            self.replay.main
                            if isinstance(self.replay, tp.BandStratifiedReplayBuffer)
                            else self.replay
                        )
                        dead_dst.add_batch(
                            self.env.rows[pick_d],
                            p_dead,
                            self.env.lines[pick_d],
                            self.env.level[pick_d],
                            np.zeros(k_dead, dtype=np.float32),
                            das=self.env.das[pick_d] if self.use_das else None,
                        )
                    self.dead_cand_added += k_dead

        self.ep_rows[self.game_indices, self.ep_len] = self.env.rows[g_cand_idx]
        self.ep_piece[self.game_indices, self.ep_len] = self.env.piece[g_cand_idx]
        self.ep_lines[self.game_indices, self.ep_len] = self.env.lines[g_cand_idx]
        self.ep_level[self.game_indices, self.ep_len] = self.env.level[g_cand_idx]
        if self.use_das:
            assert self.ep_das is not None
            self.ep_das[self.game_indices, self.ep_len] = self.env.das[g_cand_idx]
            if self.low_das_buf is not None:
                nt_ld = g_cand_idx[self.env.terminal[g_cand_idx] == 0]
                if nt_ld.size > 0:
                    self.low_das_buf.add_batch(
                        self.env.rows[nt_ld],
                        self.env.lines[nt_ld],
                        self.env.level[nt_ld],
                        self.env.das[nt_ld],
                    )
        self.ep_reward[self.game_indices, self.ep_len] = self.env.reward[g_cand_idx] * np.float32(
            1.0 / self.score_unit
        )
        self.ep_terminal[self.game_indices, self.ep_len] = self.env.terminal[g_cand_idx]
        self.ep_regret[self.game_indices, self.ep_len] = regret
        self.ep_len += 1

        if n_done > 0:
            for i in range(n_done):
                g = int(self.env.summaries[i].gameIdx)
                hit_cap = bool(self.env.summaries[i].hitLineCap)
                topped = bool(self.env.summaries[i].toppedOut)
                next_p_last = int(self.env.summaries[i].nextPiece)
                t_len = int(self.ep_len[g])
                if t_len > 0:
                    self.pending.push(
                        self.ep_rows[g, :t_len].copy(),
                        self.ep_piece[g, :t_len].copy(),
                        self.ep_lines[g, :t_len].copy(),
                        self.ep_level[g, :t_len].copy(),
                        self.ep_reward[g, :t_len].copy(),
                        self.ep_terminal[g, :t_len].copy(),
                        self.ep_regret[g, :t_len].copy(),
                        hit_cap,
                        topped,
                        next_piece_last=next_p_last,
                        das=self.ep_das[g, :t_len].copy() if (self.use_das and self.ep_das is not None) else None,
                        from_start_pool=bool(self.env.summaries[i].wasSeeded) and (self.start_pool_frac > 0.0),
                    )
                self.ep_len[g] = 0
                self.burst_tracker.reset_slot(g)
                self.sp_games += 1
                if self.in_phase2:
                    self.phase2_games_done += 1
                    self.phase2_slot_done[g] = True

            if self.pending.total_steps >= self.args.ema_flush_min:
                ema_eval_m: Any = self._wrap_if_das_free(self.ema_model)
                added = self.pending.flush_to_replay(
                    ema_eval_m,
                    self.fe,
                    self.replay,
                    self.args.max_lines,
                    self.args.td_lambda,
                    self.args.regret_scale,
                    self.device,
                    self.args.max_infer_batch,
                    self.use_bf16,
                    value_mode=self.args.value_mode,
                    seam_eval=self.seam_eval,
                    score_unit=self.score_unit,
                    rem_horizon=self.rem_horizon,
                    stationary=bool(self.args.stationary),
                    rt_mode=self.is_rt18,
                )
                self.sp_transitions += added
                if self.actor_fp16_trunk and self.actor_model is None:
                    self._refresh_actor_fp16_model()
                if self._replay_ready():
                    raw_budget = self.train_budget + self.args.replay_ratio * float(added)
                    if raw_budget > self.max_train_budget:
                        self.budget_clipped_samples += raw_budget - self.max_train_budget
                        self.train_budget = self.max_train_budget
                    else:
                        self.train_budget = raw_budget

        steps_done = 0
        if self._replay_ready():
            while (
                self.train_budget >= float(self.args.batch_size)
                and steps_done < self.max_steps_per_tick
                and self.opt_steps < opt_cap
            ):
                self._update_lr(self.opt_steps + 1)
                batch = self.replay.sample(self.args.batch_size, self.np_rng)
                if self.use_v2diff_step:
                    sib_b = (
                        self.sib_replay.sample(self.diff_batch_dec, self.np_rng)
                        if (self.sib_replay is not None and self.need_sib_replay)
                        else None
                    )
                    anc_b = self._sample_anchor_batch()
                    has_dead_samples = (
                        self.dead_replay is not None and self.dead_weight > 0.0 and self.dead_replay.size > 0
                    )
                    dead_b = self.dead_replay.sample(self.dead_batch, self.np_rng) if has_dead_samples else None
                    eff_dead_w = self.dead_weight if has_dead_samples else 0.0
                    extra_l: dict[str, float] = {}
                    step_loss, l_ret, l_diff, l_anc = tp.train_step_v2diff(
                        self.model,
                        self.fe,
                        self.optimizer,
                        batch,
                        self.args.max_lines,
                        self.device,
                        self.use_bf16,
                        self.args.grad_clip,
                        sib_batch=sib_b,
                        ret_weight=self.ret_weight,
                        diff_weight=self.diff_weight,
                        diff_delta=self.diff_delta,
                        sib_v7_weight=self.sib_v7_weight,
                        sib_piece_diff_weight=self.sib_piece_diff_weight,
                        anchor_batch=anc_b,
                        anchor_weight=self.anchor_weight,
                        dead_batch=dead_b,
                        dead_weight=eff_dead_w,
                        extra_losses_out=extra_l,
                        rem_horizon=self.rem_horizon,
                        stationary=bool(self.args.stationary),
                        mask_low_das=self.is_das_free_base,
                    )
                    self.ret_loss_sum += l_ret
                    self.diff_loss_sum += l_diff
                    self.sib_v7_loss_sum += extra_l.get("sib_v7", 0.0)
                    self.sib_pdiff_loss_sum += extra_l.get("sib_pdiff", 0.0)
                    self.dead_loss_sum += extra_l.get("dead", 0.0)
                    self.anc_loss_sum += l_anc
                else:
                    step_loss = tp.train_step(
                        self.model,
                        self.fe,
                        self.optimizer,
                        batch,
                        self.args.max_lines,
                        self.device,
                        self.use_bf16,
                        self.args.grad_clip,
                        rem_horizon=self.rem_horizon,
                        stationary=bool(self.args.stationary),
                    )
                self.loss_sum += step_loss
                self.loss_cnt += 1
                self.opt_steps += 1
                if self.in_phase2:
                    self.phase2_opt_steps += 1
                steps_done += 1
                tp.update_ema(
                    self.ema_model,
                    self.model,
                    self.args.ema_decay,
                    self.opt_steps,
                    cold_start_ramp=(self.init_ckpt_path is None or self.reset_value_head),
                    update_bn_ema=(not self.freeze_trunk),
                )
                self.train_budget -= float(self.args.batch_size)

                if (not self.in_phase2) and self.opt_steps >= self.scaffold_opt_steps:
                    self._enter_phase2()
                    break
            if steps_done > 0 and self.actor_fp16_trunk and self.actor_model is None:
                self._refresh_actor_fp16_model()

        return n_eval

    def _base_meta(self) -> dict[str, Any]:
        return {
            "arm_name": self.name,
            "target_well": self.target_well,
            "phase": 2 if self.is_phase2_trained else 1,
            "phase2_opt_steps": self.phase2_opt_steps,
            "arm_scaffold_opt_steps": self.scaffold_opt_steps,
            "arm_lr": self.arm_lr,
            "model_size": self.args.model_size,
            "value_mode": self.args.value_mode,
            "search_mode": self.args.search_mode,
            "rt18_ply2_mode": self.rt18_ply2_mode if self.rt18_deep_cfg is not None else "",
            "rt18_ply2_k1": self.rt18_ply2_k1 if self.rt18_deep_cfg is not None else 0,
            "rt18_sib_k_pad": self.rt18_sib_k_pad if (self.rt18_deep_cfg is not None and self.sib_replay is not None) else 0,
            "input_speed": self.args.input_speed,
            "use_das_globals": self.model_use_das,
            "das_encoding": self.das_encoding,
            "global_dim": int(self.model.global_dim),
            "delta_das_ckpt": str(self.delta_das_ckpt_path) if self.delta_das_ckpt_path is not None else "",
            "stationary": bool(self.args.stationary),
            "phase2_seed_frac": self.phase2_seed_frac,
            "seed_well_range": self.args.seed_well_range,
            "max_lines": self.args.max_lines,
            "rem_horizon": self.rem_horizon,
            "start_level": self.args.start_level,
            "fixed_level": self.args.fixed_level,
            "base_lines": self.base_lines,
            "seam_ckpt": str(self.seam_eval.ckpt_path) if self.seam_eval is not None else "",
            "seam_max_teq": self.seam_max_teq,
            "num_bins": self.args.num_bins,
            "v_min": float(self.model.head.v_min),
            "v_max": float(self.model.head.v_max),
            "init_ckpt_path": str(self.init_ckpt_path) if self.init_ckpt_path is not None else "",
            "reset_value_head": self.reset_value_head,
            "freeze_trunk": self.freeze_trunk,
            "frozen_actor_ckpt": str(self.frozen_actor_ckpt_path) if self.frozen_actor_ckpt_path is not None else "",
            "allow_cross_regime_init": bool(getattr(self.args, "allow_cross_regime_init", False)),
            "start_pool_npz": str(self.start_pool_path) if self.start_pool_path is not None else "",
            "start_pool_size": self.start_pool_size,
            "start_pool_frac": self.start_pool_frac,
            "burst_game_frac": self.burst_tracker.burst_game_frac,
            "effective_burst_max_start": self.burst_tracker.max_start,
            "burst_clean_frac": self.burst_tracker.clean_frac,
            "burst_height_frac": self.burst_tracker.height_frac,
            "burst_early_frac": self.burst_tracker.early_frac,
            "burst_episodes_triggered": self.burst_tracker.burst_episodes_triggered,
            "burst_moves_total": self.burst_tracker.burst_moves_total,
            "dead_cand_max_per_tick": self.dead_cand_max_per_tick,
            "dead_cand_added": self.dead_cand_added,
            "ply2_dead_max_per_tick": self.ply2_dead_max_per_tick,
            "ply2_dead_added": self.ply2_dead_added,
            "mcts_dead_max_per_tick": self.mcts_dead_max_per_tick,
            "mcts_dead_added": self.mcts_dead_added,
            "mcts_dead_seen": self.mcts_dead_seen,
            "mcts_floor_leaves": self.mcts_floor_leaves,
            "mcts_sims": int(self.args.mcts_sims) if self.is_mcts else 0,
            "mcts_k_root": int(self.args.mcts_k_root) if self.is_mcts else 0,
            "mcts_c_puct": float(self.args.mcts_c_puct) if self.is_mcts else 0.0,
            "mcts_prior_temp": float(self.args.mcts_prior_temp) if self.is_mcts else 0.0,
            "dead_weight": self.dead_weight,
            "dead_batch": self.dead_batch,
            "dead_replay_capacity": self.dead_replay.capacity if self.dead_replay is not None else 0,
            "actor_fp16_trunk": self.actor_fp16_trunk,
            "ret_weight": self.ret_weight,
            "diff_weight": self.diff_weight,
            "sib_v7_weight": self.sib_v7_weight,
            "sib_piece_diff_weight": self.sib_piece_diff_weight,
            "diff_delta": self.diff_delta,
            "diff_batch_dec": self.diff_batch_dec,
            "sib_replay_capacity": self.sib_replay.capacity if self.sib_replay is not None else 0,
            "anchor_weight": self.anchor_weight,
            "anchor_batch": self.anchor_batch,
            "anchor_dead_only": bool(getattr(self.args, "anchor_dead_only", False)),
            "replay_bands": str(self.args.replay_bands),
            "replay_band_sizes": self.replay.band_sizes() if isinstance(self.replay, tp.BandStratifiedReplayBuffer) else None,
            "opt_steps": self.opt_steps,
            "sp_games": self.sp_games,
            "sp_transitions": self.sp_transitions,
            "sp_boards": self.sp_boards,
            "best_online_score": self.best_online_score,
            "best_ema_score": self.best_ema_score,
        }

    def _evaluate_l18_empty_lines(self) -> dict[str, float] | None:
        if (
            self.args.start_level != 18
            or bool(self.args.stationary)
            or self.args.max_lines < 200
            or self.args.value_mode != "next_piece"
        ):
            return None
        probe_ls = np.array([0, 60, 130, 160, 190, 220], dtype=np.int32)
        probe_ls = probe_ls[probe_ls < self.args.max_lines]
        probe_lvls = np.array(
            [
                tp.level_for_lines(
                    self.args.start_level, bool(self.args.fixed_level), int(self.args.base_lines), int(ln)
                )
                for ln in probe_ls
            ],
            dtype=np.int32,
        )
        empty_rows = np.zeros((probe_ls.size, tp.BOARD_ROWS), dtype=np.uint16)
        empty_das = (
            np.full(probe_ls.size, tp.DAS_MAX_CHARGE, dtype=np.uint8) if self.model_use_das else None
        )
        v7_empty = tp.infer_all7_values(
            self.ema_model,
            self.fe,
            empty_rows,
            probe_ls,
            probe_lvls,
            self.args.max_lines,
            self.device,
            self.args.max_infer_batch,
            self.use_bf16,
            rem_horizon=self.rem_horizon,
            stationary=False,
            das_u8=empty_das,
        )
        v_empty_mean = np.clip(v7_empty, 0.0, float(self.ema_model.head.v_max)).mean(axis=1)
        return {f"L{int(ln)}": round(float(val), 3) for ln, val in zip(probe_ls, v_empty_mean)}

    def evaluate_and_checkpoint(
        self,
        tag: str,
        wall_sec: float,
        eval_games: int,
        eval_seed: int,
        save_best: bool = True,
        stop_check: Any = None,
    ) -> dict[str, Any] | None:
        ev_on = tp.run_greedy_eval(
            self.lib,
            self._wrap_if_das_free(self.model),
            self.fe,
            eval_games,
            self.args.max_lines,
            self.args.eval_max_pieces,
            eval_seed,
            self.device,
            self.args.max_infer_batch,
            self.use_bf16,
            start_level=self.args.start_level,
            fixed_level=self.args.fixed_level,
            base_lines=self.base_lines,
            score_unit=self.score_unit,
            value_mode=self.args.value_mode,
            search_mode=self.args.eval_search_mode,
            ply2_top_k=self.args.ply2_top_k,
            seam_eval=self.seam_eval,
            rem_horizon=self.rem_horizon,
            stop_check=stop_check,
            input_speed=self.args.input_speed,
            stationary=bool(self.args.stationary),
        )
        if ev_on is None:
            return None
        # At opt_steps == 0, ema_model is an exact copy of model.
        if self.opt_steps == 0:
            ev_ema = copy.deepcopy(ev_on)
        else:
            ev_ema = tp.run_greedy_eval(
                self.lib,
                self._wrap_if_das_free(self.ema_model),
                self.fe,
                eval_games,
                self.args.max_lines,
                self.args.eval_max_pieces,
                eval_seed,
                self.device,
                self.args.max_infer_batch,
                self.use_bf16,
                start_level=self.args.start_level,
                fixed_level=self.args.fixed_level,
                base_lines=self.base_lines,
                score_unit=self.score_unit,
                value_mode=self.args.value_mode,
                search_mode=self.args.eval_search_mode,
                ply2_top_k=self.args.ply2_top_k,
                seam_eval=self.seam_eval,
                rem_horizon=self.rem_horizon,
                stop_check=stop_check,
                input_speed=self.args.input_speed,
                stationary=bool(self.args.stationary),
            )
            if ev_ema is None:
                return None

        l18_probes: dict[str, float] | None = None
        l18_sp18_lines: dict[str, float] | None = None
        l18_empty_lines: dict[str, float] | None = None
        if self.args.start_level == 18:
            tw_p = self.target_well if self.target_well >= 0 else 0
            l18_probes = tp.evaluate_l18_stack_probes(
                self.ema_model,
                self.fe,
                self.args.max_lines,
                self.device,
                self.args.max_infer_batch,
                self.use_bf16,
                value_mode=self.args.value_mode,
                target_well=tw_p,
                rem_horizon=self.rem_horizon,
                probe_line=min(60, max(0, self.args.max_lines - 1)),
            )
            p_l0 = tp.evaluate_l18_stack_probes(
                self.ema_model, self.fe, self.args.max_lines, self.device,
                self.args.max_infer_batch, self.use_bf16, value_mode=self.args.value_mode,
                target_well=tw_p, rem_horizon=self.rem_horizon, probe_line=0,
            )
            p_lend = tp.evaluate_l18_stack_probes(
                self.ema_model, self.fe, self.args.max_lines, self.device,
                self.args.max_infer_batch, self.use_bf16, value_mode=self.args.value_mode,
                target_well=tw_p, rem_horizon=self.rem_horizon, probe_line=max(0, self.args.max_lines - 1),
            )
            l18_sp18_lines = {
                "L0": float(p_l0["spH18"]),
                "L60": float(l18_probes["spH18"]),
                f"L{max(0, self.args.max_lines - 1)}": float(p_lend["spH18"]),
            }
            l18_empty_lines = self._evaluate_l18_empty_lines()

        mean_loss = (self.loss_sum / self.loss_cnt) if self.loss_cnt > 0 else 0.0
        mean_ret_loss = (self.ret_loss_sum / self.loss_cnt) if self.loss_cnt > 0 else 0.0
        mean_diff_loss = (self.diff_loss_sum / self.loss_cnt) if self.loss_cnt > 0 else 0.0
        mean_sib_v7_loss = (self.sib_v7_loss_sum / self.loss_cnt) if self.loss_cnt > 0 else 0.0
        mean_sib_pdiff_loss = (self.sib_pdiff_loss_sum / self.loss_cnt) if self.loss_cnt > 0 else 0.0
        mean_dead_loss = (self.dead_loss_sum / self.loss_cnt) if self.loss_cnt > 0 else 0.0
        mean_anc_loss = (self.anc_loss_sum / self.loss_cnt) if self.loss_cnt > 0 else 0.0
        self.loss_sum = 0.0
        self.ret_loss_sum = 0.0
        self.diff_loss_sum = 0.0
        self.sib_v7_loss_sum = 0.0
        self.sib_pdiff_loss_sum = 0.0
        self.dead_loss_sum = 0.0
        self.anc_loss_sum = 0.0
        self.loss_cnt = 0

        anc_val_stats: dict[str, float] = {}
        if self.anchor_data is not None and self.anchor_val_idx is not None and self.anchor_val_idx.size > 0:
            anc_val_stats = d2.evaluate_anchor_validation(
                self.ema_model,
                self.fe,
                self.anchor_data,
                self.anchor_val_idx,
                max_lines=self.args.max_lines,
                device=self.device,
                max_batch=self.args.max_infer_batch,
                use_bf16=self.use_bf16,
                rem_horizon=self.rem_horizon,
                input_speed=self.args.input_speed,
                stationary=bool(self.args.stationary),
                pass_das=self.model_use_das,
            )

        # When Phase 2 exists (scaffold_opt_steps < max_opt_steps), only pure-NES Phase-2
        # checkpoints (and strictly trained opt_steps > 0) are eligible for best.pt / best_ema.pt.
        eligible_for_best = save_best and (self.opt_steps > 0) and (
            self.is_phase2_trained or self.scaffold_opt_steps >= self.args.max_opt_steps
        )
        sel_key = "mean_full_proxy" if self.seam_eval is not None else "mean_score"
        is_best_on = eligible_for_best and (ev_on[sel_key] > self.best_online_score)
        if is_best_on:
            self.best_online_score = ev_on[sel_key]
        is_best_ema = eligible_for_best and (ev_ema[sel_key] > self.best_ema_score)
        if is_best_ema:
            self.best_ema_score = ev_ema[sel_key]

        rec = {
            "tag": tag,
            "arm": self.name,
            "target_well": self.target_well,
            "phase": 2 if self.is_phase2_trained else 1,
            "phase2_opt_steps": self.phase2_opt_steps,
            "wall_sec": round(wall_sec, 1),
            "opt_steps": self.opt_steps,
            "sp_games": self.sp_games,
            "sp_transitions": self.sp_transitions,
            "replay_size": self.replay.size,
            "burst_episodes_triggered": self.burst_tracker.burst_episodes_triggered,
            "burst_moves_total": self.burst_tracker.burst_moves_total,
            "dead_cand_added": self.dead_cand_added,
            "mean_loss": round(mean_loss, 4),
            "lr": self.optimizer.param_groups[0]["lr"],
            "online": ev_on,
            "ema": ev_ema,
        }
        if self.use_v2diff_step:
            rec["mean_ret_loss"] = round(mean_ret_loss, 4)
            rec["mean_diff_loss"] = round(mean_diff_loss, 4)
            if self.sib_v7_weight > 0.0:
                rec["mean_sib_v7_loss"] = round(mean_sib_v7_loss, 4)
            if self.sib_piece_diff_weight > 0.0:
                rec["mean_sib_pdiff_loss"] = round(mean_sib_pdiff_loss, 4)
            if self.dead_weight > 0.0:
                rec["mean_dead_loss"] = round(mean_dead_loss, 4)
            rec["mean_anc_loss"] = round(mean_anc_loss, 4)
        if self.sib_replay is not None:
            rec["sib_replay_size"] = self.sib_replay.size
        if self.dead_replay is not None:
            rec["dead_replay_size"] = self.dead_replay.size
            if self.is_mcts:
                rec["mcts_dead_added"] = self.mcts_dead_added
                rec["mcts_dead_seen"] = self.mcts_dead_seen
            else:
                rec["ply2_dead_added"] = self.ply2_dead_added
        if self.is_mcts:
            rec["mcts_floor_leaves"] = self.mcts_floor_leaves
        if isinstance(self.replay, tp.BandStratifiedReplayBuffer):
            rec["replay_band_sizes"] = self.replay.band_sizes()
        if anc_val_stats:
            rec["anc_val"] = anc_val_stats
        if l18_probes is not None:
            rec["l18_probes"] = l18_probes
        if l18_sp18_lines is not None:
            rec["l18_sp18_lines"] = l18_sp18_lines
        if l18_empty_lines is not None:
            rec["l18_empty_lines"] = l18_empty_lines
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        meta = self._base_meta()
        online_sd = tp._cpu_state_dict(self.model)
        ema_sd = tp._cpu_state_dict(self.ema_model)

        latest_ckpt = {
            **meta,
            "state_dict": online_sd,
            "ema_state_dict": ema_sd,
            "optimizer_state_dict": tp._cpu_optimizer_state_dict(self.optimizer),
            "eval_online": ev_on,
            "eval_ema": ev_ema,
        }
        tp.atomic_torch_save(latest_ckpt, self.run_dir / "latest.pt")
        if is_best_on:
            tp.atomic_torch_save({**meta, "state_dict": online_sd, "eval_online": ev_on}, self.run_dir / "best.pt")
        if is_best_ema:
            tp.atomic_torch_save(
                {**meta, "ema_state_dict": ema_sd, "eval_ema": ev_ema}, self.run_dir / "best_ema.pt"
            )
        return rec

    def save_latest_only(self) -> None:
        ckpt = {
            **self._base_meta(),
            "state_dict": tp._cpu_state_dict(self.model),
            "ema_state_dict": tp._cpu_state_dict(self.ema_model),
            "optimizer_state_dict": tp._cpu_optimizer_state_dict(self.optimizer),
        }
        tp.atomic_torch_save(ckpt, self.run_dir / "latest.pt")


def _print_arm_diagnostics(r: dict[str, Any]) -> None:
    parts: list[str] = []
    if "l18_probes" in r:
        pr = r["l18_probes"]
        sp3 = ""
        if "l18_sp18_lines" in r:
            sp3 = " sp18(" + "/".join(f"{k}={v:.1f}" for k, v in r["l18_sp18_lines"].items()) + ")"
        parts.append(
            f"L18@L60[H0={pr['H0']:.1f} H6={pr['H6']:.1f} 3hH6={pr['3hH6']:.1f} H8={pr['H8']:.1f} "
            f"H10={pr['H10']:.1f} H12={pr['H12']:.1f} H14={pr['H14']:.1f} H16={pr['H16']:.1f} sp18={pr['spH18']:.1f}{sp3}]"
        )
    if "l18_empty_lines" in r:
        parts.append("H0(" + " ".join(f"{k}={v:.2f}" for k, v in r["l18_empty_lines"].items()) + ")")
    if "mean_ret_loss" in r:
        l_parts = [f"ret={r['mean_ret_loss']:.4f}", f"diff={r['mean_diff_loss']:.4f}"]
        if "mean_sib_v7_loss" in r:
            l_parts.append(f"v7={r['mean_sib_v7_loss']:.4f}")
        if "mean_dead_loss" in r:
            l_parts.append(f"dead={r['mean_dead_loss']:.4f}")
        l_parts.append(f"anc={r['mean_anc_loss']:.4f}")
        parts.append("loss(" + ",".join(l_parts) + ")")
    if "anc_val" in r:
        av = r["anc_val"]
        parts.append(f"anc_val(all={av['val_anc_mae']:.3f},dead={av['val_anc_dead_mae']:.3f})")
    if parts:
        print(f"  [{r['arm']}] " + " | ".join(parts), flush=True)


def print_leaderboard(
    tag: str, wall_sec: float, recs: list[dict[str, Any]], *, stationary: bool = False
) -> None:
    has_proxy = bool(recs and "mean_full_proxy" in recs[0]["ema"])
    print(f"\n=== {len(recs)}-Arm Leaderboard [{tag}] t={wall_sec / 60.0:.1f}m ===", flush=True)
    if has_proxy:
        has_das = bool(recs and "qt_move_pct" in recs[0]["ema"])
        das_hdr = f" {'HODAS':>6} {'QT%':>5} {'WC%':>5}" if has_das else ""
        print(
            f"{'Arm':<8} {'Ph':>2} {'Opt':>6} {'Games':>6} {'OnProxy':>9} {'EmaProxy':>9} {'BaseMean':>8} "
            f"{'Sm10/m1/Cap':>15} {'TRT%':>5} {'Left(m/6+/9+)':>15} {'HO(H/hol%)':>11} {'TetWell':<14}{das_hdr}",
            flush=True,
        )
        for r in recs:
            on = r["online"]
            em = r["ema"]
            tw = top_well_str(em["tetris_well_hist"], r["target_well"])
            surv_s = f"{em['surv_m10_pct']:4.1f}/{em['surv_m1_pct']:4.1f}/{em['surv_pct']:4.1f}"
            left_s = f"{em['mid_left_mean']:.1f}/{em['mid_left_ge6_pct']:2.0f}%/{em['mid_left_ge9_pct']:2.0f}%"
            ho_s = f"{em['handoff_max_h']:.1f}/{em['handoff_holes_pct']:3.0f}%"
            ho_das_str = (
                f"{em.get('handoff_das_mean', 0.0):>6.1f}" if em.get("handoff_count", 0) > 0 else f"{'n/a':>6}"
            )
            das_s = (
                f" {ho_das_str} {em['qt_move_pct']:>4.1f}% {em['wall_charge_pct']:>4.1f}%"
                if has_das
                else ""
            )
            print(
                f"{r['arm']:<8} {r['phase']:>2} {r['opt_steps']:>6,} {r['sp_games']:>6,} "
                f"{on['mean_full_proxy']:>9,.0f} {em['mean_full_proxy']:>9,.0f} {em['mean_score']:>8,.0f} "
                f"{surv_s:>15} {em['trt_pct']:>4.1f}% {left_s:>15} {ho_s:>11} {tw:<14}{das_s}",
                flush=True,
            )
            _print_arm_diagnostics(r)
    else:
        end_hdr = "Cap%" if stationary else "Surv%"
        has_das = bool(recs and "qt_move_pct" in recs[0]["ema"])
        das_hdr = f" {'QT%':>5} {'WC%':>5} {'LowD%':>6} {'AvgD':>5}" if has_das else ""
        print(
            f"{'Arm':<8} {'Ph':>2} {'Opt':>6} {'Games':>7} {'OnlineMean':>10} {'EmaMean':>10} "
            f"{'EmaMed':>9} {'Lines':>6} {end_hdr:>6} {'S/D/T/Tet%':<14} {'TetWell':<18} {'CleanWellCnt':>12}{das_hdr}",
            flush=True,
        )
        for r in recs:
            on = r["online"]
            em = r["ema"]
            tw = top_well_str(em["tetris_well_hist"], r["target_well"])
            cw = sum(em["clean_well_hist"])
            end_val = em["piece_cap_pct"] if stationary else em["surv_pct"]
            sdtt = (
                f"{em['single_pct']:.0f}/{em['double_pct']:.0f}/"
                f"{em['triple_pct']:.0f}/{em['trt_pct']:.0f}"
            )
            das_col = (
                f" {em['qt_move_pct']:>4.1f}% {em['wall_charge_pct']:>4.1f}% "
                f"{em['low_das_pct']:>5.1f}% {em['mean_incoming_das']:>5.2f}"
                if has_das
                else ""
            )
            print(
                f"{r['arm']:<8} {r['phase']:>2} {r['opt_steps']:>6,} {r['sp_games']:>7,} "
                f"{on['mean_score']:>10,.0f} {em['mean_score']:>10,.0f} {em['median_score']:>9,.0f} "
                f"{em['mean_lines']:>6.1f} {end_val:>5.1f}% {sdtt:<14} {tw:<18} {cw:>12,}{das_col}",
                flush=True,
            )
            _print_arm_diagnostics(r)
    print("", flush=True)


def _build_paired_summary(
    results: list[dict[str, Any]],
    score_vecs: dict[str, np.ndarray],
    header: str,
    *,
    rank_key: str = "mean_score",
    se_key: str = "se_score",
    med_key: str = "median_score",
    max_key: str = "max_score",
    stationary: bool = False,
) -> dict[str, Any]:
    results = sorted(results, key=lambda x: -x[rank_key])
    leader = results[0]["arm"]
    leader_vec = score_vecs[leader]

    end_hdr = "Cap%" if stationary else "Surv%"
    show_das = any("qt_move_pct" in r for r in results)
    das_hdr = f" {'QT%':>5} {'WC%':>5} {'LowD%':>6} {'AvgD':>5}" if show_das else ""
    print(f"\n=== {header} ===", flush=True)
    print(
        f"{'Rank':<4} {'Arm':<8} {'Ckpt (Ph/Opt)':<21} {'Mean ± SE':>17} {'Median':>9} {'Max':>8} "
        f"{'Lines':>6} {end_hdr:>6} {'TRT%':>5} {'vs Leader (paired)':>20} {'TetWell':<18}{das_hdr}",
        flush=True,
    )
    paired_vs_leader: dict[str, dict[str, float]] = {}
    for rank, r in enumerate(results, start=1):
        vec = score_vecs[r["arm"]]
        diff = vec - leader_vec
        delta = float(diff.mean())
        se_diff = float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 0.0
        z = (delta / se_diff) if se_diff > 1e-9 else 0.0
        paired_vs_leader[r["arm"]] = {"delta_vs_leader": delta, "se": se_diff, "z": z}
        vs_str = "LEADER" if r["arm"] == leader else f"{delta:+,.0f} ± {se_diff:,.0f} ({z:+.1f}σ)"
        tw = top_well_str(r["tetris_well_hist"], r["target_well"])
        ckpt_tag = f"{r['ckpt_used']}(p{r['ckpt_phase']}@{r['ckpt_opt_steps']})"
        end_val = r["piece_cap_pct"] if stationary else r["surv_pct"]
        das_str = ""
        if show_das:
            das_str = (
                f" {float(r.get('qt_move_pct', 0.0)):>4.1f}%"
                f" {float(r.get('wall_charge_pct', 0.0)):>4.1f}%"
                f" {float(r.get('low_das_pct', 0.0)):>5.1f}%"
                f" {float(r.get('mean_incoming_das', 0.0)):>5.2f}"
            )
        print(
            f"#{rank:<3} {r['arm']:<8} {ckpt_tag:<21} "
            f"{r[rank_key]:>8,.0f} ± {r[se_key]:<6,.0f} {r[med_key]:>9,.0f} "
            f"{r[max_key]:>8,.0f} {r['mean_lines']:>6.1f} {end_val:>5.1f}% {r['trt_pct']:>4.1f}% "
            f"{vs_str:>20} {tw:<18}{das_str}",
            flush=True,
        )

    pairwise: dict[str, dict[str, dict[str, float]]] = {}
    for ra in results:
        a = ra["arm"]
        pairwise[a] = {}
        for rb in results:
            b = rb["arm"]
            diff = score_vecs[a] - score_vecs[b]
            delta = float(diff.mean())
            se = float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 0.0
            pairwise[a][b] = {"delta": delta, "se": se, "z": (delta / se) if se > 1e-9 else 0.0}

    return {
        "leader": leader,
        "results": results,
        "paired_vs_leader": paired_vs_leader,
        "pairwise": pairwise,
    }


def run_final_paired_shootout(
    arms: list[ArmRunner],
    args: argparse.Namespace,
    suite_dir: Path,
    stop_check: Any = None,
) -> dict[str, Any] | None:
    """Evaluates both best-selected Phase-2 checkpoints and zero-selection-bias latest EMA."""
    use_proxy = bool(arms and arms[0].seam_eval is not None)
    results: list[dict[str, Any]] = []
    score_vecs: dict[str, np.ndarray] = {}
    latest_results: list[dict[str, Any]] = []
    latest_vecs: dict[str, np.ndarray] = {}

    def _eval_ckpt(
        arm: ArmRunner, ckpt_path: Path, use_ema: bool
    ) -> tuple[dict[str, Any], np.ndarray] | None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        eval_model = tp.build_tabula_rasa_model(
            args.model_size,
            args.max_lines,
            args.num_bins,
            start_level=args.start_level,
            fixed_level=args.fixed_level,
            base_lines=int(getattr(args, "base_lines", 0)),
            value_mode=args.value_mode,
            seam_max_teq=arm.seam_max_teq,
            stationary=bool(args.stationary),
            hl_v_min=args.hl_v_min,
            hl_v_max=args.hl_v_max,
            use_das_globals=arm.model_use_das,
            das_encoding=arm.das_encoding,
        ).to(arm.device)
        eval_model.load_state_dict(ckpt["ema_state_dict"] if use_ema else ckpt["state_dict"])
        eval_model.eval()
        ev = tp.run_greedy_eval(
            arm.lib,
            arm._wrap_if_das_free(eval_model),
            arm.fe,
            args.final_eval_games,
            args.max_lines,
            args.eval_max_pieces,
            args.final_eval_seed,
            arm.device,
            args.max_infer_batch,
            arm.use_bf16,
            start_level=args.start_level,
            fixed_level=args.fixed_level,
            base_lines=int(getattr(args, "base_lines", 0)),
            score_unit=arm.score_unit,
            return_per_game_scores=True,
            value_mode=args.value_mode,
            search_mode=args.final_eval_search_mode,
            ply2_top_k=args.ply2_top_k,
            seam_eval=arm.seam_eval,
            rem_horizon=arm.rem_horizon,
            stop_check=stop_check,
            input_speed=args.input_speed,
            stationary=bool(args.stationary),
        )
        del eval_model
        if arm.device.type == "mps":
            torch.mps.empty_cache()
        if ev is None:
            return None
        per_game_raw = ev.pop("per_game_scores")
        per_game_proxy = ev.pop("per_game_full_proxy", None)
        per_game = per_game_proxy if (use_proxy and per_game_proxy is not None) else per_game_raw
        ev["arm"] = arm.name
        ev["target_well"] = arm.target_well
        ev["ckpt_used"] = ckpt_path.name
        ev["weights_kind"] = "ema" if use_ema else "online"
        ev["ckpt_opt_steps"] = int(ckpt.get("opt_steps", 0))
        ev["ckpt_phase"] = int(ckpt.get("phase", 0))
        return ev, per_game

    for arm in arms:
        if stop_check is not None and stop_check():
            return None
        best_ema_path = arm.run_dir / "best_ema.pt"
        best_on_path = arm.run_dir / "best.pt"
        latest_path = arm.run_dir / "latest.pt"
        use_ema = best_ema_path.exists() and (arm.best_ema_score >= arm.best_online_score)
        ckpt_path = best_ema_path if use_ema else best_on_path
        if not ckpt_path.exists():
            ckpt_path = latest_path
            use_ema = True
        res_best = _eval_ckpt(arm, ckpt_path, use_ema)
        if res_best is None:
            return None
        ev_best, vec_best = res_best
        results.append(ev_best)
        score_vecs[arm.name] = vec_best

        # Also evaluate latest.pt (EMA) for zero-selection-bias comparison (reuse if identical opt_steps).
        if use_ema and (ckpt_path == latest_path or ev_best["ckpt_opt_steps"] == arm.opt_steps):
            ev_lat = copy.deepcopy(ev_best)
            ev_lat["ckpt_used"] = "latest.pt"
            latest_results.append(ev_lat)
            latest_vecs[arm.name] = vec_best
        else:
            if stop_check is not None and stop_check():
                return None
            res_lat = _eval_ckpt(arm, latest_path, True)
            if res_lat is None:
                return None
            ev_lat, vec_lat = res_lat
            latest_results.append(ev_lat)
            latest_vecs[arm.name] = vec_lat

    rank_kw = (
        {
            "rank_key": "mean_full_proxy",
            "se_key": "se_full_proxy",
            "med_key": "median_full_proxy",
            "max_key": "max_full_proxy",
        }
        if use_proxy
        else {}
    )
    metric_label = " [Full-Game Proxy]" if use_proxy else ""
    best_summary = _build_paired_summary(
        results,
        score_vecs,
        f"Final Held-Out Paired Shootout{metric_label} ({args.final_eval_games} games, "
        f"seed={args.final_eval_seed}, search={args.final_eval_search_mode})",
        stationary=bool(args.stationary),
        **rank_kw,
    )
    latest_summary = _build_paired_summary(
        latest_results,
        latest_vecs,
        f"Zero-Selection-Bias Paired Shootout{metric_label}: latest.pt EMA ({args.final_eval_games} games, "
        f"seed={args.final_eval_seed}, search={args.final_eval_search_mode})",
        stationary=bool(args.stationary),
        **rank_kw,
    )
    out = {
        "provenance": {
            "final_eval_games": int(args.final_eval_games),
            "final_eval_seed": int(args.final_eval_seed),
            "final_eval_search_mode": args.final_eval_search_mode,
            "start_level": int(args.start_level),
            "fixed_level": bool(args.fixed_level),
            "base_lines": int(getattr(args, "base_lines", 0)),
            "rem_horizon": arms[0].rem_horizon if arms else int(args.max_lines),
            "seam_ckpt": str(arms[0].seam_eval.ckpt_path) if (arms and arms[0].seam_eval is not None) else "",
            "rank_metric": "mean_full_proxy" if use_proxy else "mean_score",
            "max_lines": int(args.max_lines),
            "value_mode": args.value_mode,
            "input_speed": args.input_speed,
            "use_das_globals": bool(arms[0].model_use_das) if arms else tp.is_das_input_speed(args.input_speed),
            "das_encoding": (
                tp.das_encoding_for_global_dim(int(arms[0].model.global_dim))
                if arms
                else str(getattr(args, "das_encoding", "scalar1"))
            ),
            "global_dim": int(arms[0].model.global_dim) if arms else tp.BASE_GLOBAL_DIM,
            "delta_das_ckpt": str(arms[0].delta_das_ckpt_path) if (arms and arms[0].delta_das_ckpt_path is not None) else "",
            "stationary": bool(args.stationary),
            "ply2_top_k": int(args.ply2_top_k),
        },
        **best_summary,
        "latest_ema": latest_summary,
    }
    tp.atomic_json_save(out, suite_dir / "final_shootout.json")
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Lockstep multi-arm Option A shootout on MPS")
    p.add_argument("--suite-name", default="l19_30l_well_shootout")
    p.add_argument("--out-dir", default="experimental/tabula_rasa_pilot/runs")
    p.add_argument("--arms", default="c0:0,c6:6,c7:7,c9:9")
    p.add_argument("--model-size", choices=list(tp.VALID_MODEL_SIZES), required=True)
    p.add_argument("--value-mode", choices=list(tp.VALID_VALUE_MODES), required=True)
    p.add_argument("--init-ckpts", default="", help="Optional per-arm init checkpoints: c0:/path,c9:/path")
    p.add_argument("--search-mode", choices=list(TRAIN_SEARCH_MODES), default="1ply")
    p.add_argument("--eval-search-mode", choices=list(tp.VALID_SEARCH_MODES), default="1ply")
    p.add_argument("--final-eval-search-mode", choices=list(tp.VALID_SEARCH_MODES), default="1ply")
    p.add_argument("--ply2-top-k", type=int, default=4)
    p.add_argument("--ply2-max-pairs-chunk", type=int, default=1024, help="Max 2-ply parent candidates expanded per chunk")
    p.add_argument("--mcts-sims", type=int, default=128, help="Chance MCTS simulations per move (--search-mode mcts)")
    p.add_argument("--mcts-k-root", type=int, default=6, help="Root candidates expanded in Chance MCTS (--search-mode mcts)")
    p.add_argument("--mcts-c-puct", type=float, default=1.0, help="PUCT exploration constant (--search-mode mcts)")
    p.add_argument("--mcts-prior-temp", type=float, default=0.20, help="Softmax-Q prior temperature (--search-mode mcts)")
    p.add_argument("--mcts-dead-max-per-tick", type=int, default=0, help="Max reservoir-sampled in-tree exact-0.0 dead leaves harvested per tick (--search-mode mcts)")
    p.add_argument(
        "--rt18-ply2-mode",
        choices=("nnb", "rt18"),
        default="nnb",
        help="Ply-2 expansion physics for das_qt_rt18 --search-mode full_2ply ('nnb' fast canonical or 'rt18' exact)",
    )
    p.add_argument(
        "--rt18-ply2-k1",
        type=int,
        default=0,
        help="Ply-1 candidate cap for das_qt_rt18 --search-mode full_2ply (0 = exact unpruned ALL; >0 = min-regret per-piece cap)",
    )
    p.add_argument(
        "--rt18-sib-k-pad",
        type=int,
        default=12,
        help="Max siblings packed per decision into SibDiffReplayBuffer for das_qt_rt18 --search-mode full_2ply",
    )
    p.add_argument("--skip-final-shootout", action="store_true", help="Skip final paired shootout after training")
    p.add_argument(
        "--start-level",
        type=int,
        default=19,
        help="Starting NES level (18, 19, 26, or 29)",
    )
    p.add_argument("--input-speed", choices=list(tp.VALID_INPUT_SPEEDS), default="10hz")
    p.add_argument(
        "--das-encoding",
        choices=list(tp.VALID_DAS_ENCODINGS) + ["none"],
        default="scalar1",
        help="DAS global encoding for das_qt/das_qt_rt18: scalar1 (global_dim=7, canonical), legacy4 (global_dim=10), or none (DAS-free global_dim=6 V_full; requires --delta-das-ckpt)",
    )
    p.add_argument(
        "--delta-das-ckpt",
        default="",
        help="Frozen DeltaDasNet checkpoint used with --das-encoding none on DAS+QT speeds (FactorizedDasModel wraps V_full during search/flush/eval; d<15 masked out of V_full loss)",
    )
    p.add_argument(
        "--save-low-das-npz",
        default="",
        help="Optional output .npz path capturing real gameplay d<15 boards (b_rows, b_lines, b_level, b_das) for DeltaDasNet training",
    )
    p.add_argument(
        "--low-das-capacity",
        type=int,
        default=50000,
        help="Max low-DAS (d<15) boards retained in LowDasBoardBuffer",
    )
    lvl_grp = p.add_mutually_exclusive_group(required=True)
    lvl_grp.add_argument("--fixed-level", dest="fixed_level", action="store_true")
    lvl_grp.add_argument("--no-fixed-level", dest="fixed_level", action="store_false")
    p.add_argument(
        "--base-lines",
        type=int,
        default=0,
        help="Authentic NES line offset (0; 130 with --start-level 19 --no-fixed-level; 200 with --start-level 26 --no-fixed-level)",
    )
    p.add_argument(
        "--allow-cross-regime-init",
        action="store_true",
        help="Explicit opt-in to load --init-ckpts across fixed/progressive, base-lines, or level/bin regime change",
    )
    p.add_argument(
        "--allow-cross-speed-delta-das",
        action="store_true",
        help="Explicit opt-in to pair a cross-speed DeltaDasNet (das_qt <-> das_qt_rt18) during training",
    )
    p.add_argument("--seam-ckpt", default="", help="Optional frozen continuation checkpoint for cap-crossing seam payout")
    p.add_argument(
        "--rem-horizon",
        type=int,
        default=0,
        help="Horizon for rem=(rem_horizon-lines)/rem_horizon input (0=max_lines; e.g. 230 for full-game rem on L18)",
    )
    p.add_argument(
        "--start-pool-npz",
        default="",
        help="Optional .npz pool (rows, lines, prev_piece[, das]) for seeded resets (lines==0 in --stationary mode; das requires DAS+QT input speed)",
    )
    p.add_argument("--start-pool-frac", type=float, default=0.0, help="Fraction of training resets drawn from start pool")
    p.add_argument("--burst-game-frac", type=float, default=0.0, help="Fraction of Phase-2 episodes with an organic 3-style burst")
    p.add_argument("--burst-max-start", type=int, default=0, help="Max piece index for burst start (0=auto max(60, round(max_lines*2.2)))")
    p.add_argument("--burst-clean-frac", type=float, default=0.50, help="Share of bursts using Clean Up-Stack (min holes, 0 clears)")
    p.add_argument("--burst-height-frac", type=float, default=0.25, help="Share of bursts using Clean Height-Push (min holes, top-3 max_h)")
    p.add_argument("--burst-early-frac", type=float, default=0.50, help="Share of bursts biased to early pieces [2, 50] (0.0=uniform across [2, max_start])")
    p.add_argument("--dead-cand-max-per-tick", type=int, default=0, help="Max rejected terminal=1 non-cap candidates added to replay/tick with target 0.0")
    p.add_argument(
        "--stationary",
        action="store_true",
        default=False,
        help="Uncapped stationary regime (no line cap; zeros rem/mod4 globals; requires --fixed-level and explicit --hl-v-min/--hl-v-max)",
    )
    p.add_argument(
        "--max-lines",
        type=int,
        default=None,
        help="Episode line cap (required unless --stationary; mutually exclusive with --stationary)",
    )
    p.add_argument("--hl-v-min", type=float, default=None, help="Explicit HL-Gauss lower bound (Teq)")
    p.add_argument("--hl-v-max", type=float, default=None, help="Explicit HL-Gauss upper bound (Teq)")
    p.add_argument("--max-pieces", type=int, default=600)
    p.add_argument("--eval-max-pieces", type=int, default=400)
    p.add_argument("--num-bins", type=int, required=True)
    p.add_argument("--num-games", type=int, default=256)
    p.add_argument("--seed-max-h", type=int, default=5)
    p.add_argument("--phase1-seed-frac", type=float, default=0.50)
    p.add_argument(
        "--phase2-seed-frac",
        type=float,
        default=0.0,
        help="Optional persistent 0-hole start seeding fraction in Phase 2 (1.0x unshaped NES score; mutually exclusive with --start-pool-frac; eval always 0.0)",
    )
    p.add_argument(
        "--seed-well-range",
        default="",
        help="Optional inclusive 'min:max' column range (e.g. '2:8') for uniform random-well 0-hole start seeding",
    )
    p.add_argument("--off-target-tet-mult", type=float, default=0.35)
    p.add_argument("--scaffold-opt-steps", type=int, default=4000)
    p.add_argument("--arm-scaffold-steps", default="", help="Optional per-arm scaffold overrides: warm_c0:0,cold_c0:4000")
    p.add_argument("--arm-lrs", default="", help="Optional per-arm peak LR overrides: warm_c0:1.2e-4,cold_c0:3.0e-4")
    p.add_argument("--max-opt-steps", type=int, default=16000)
    p.add_argument("--max-wall-sec", type=float, default=0.0, help="Optional soft wall-clock training cap (0=none)")
    p.add_argument("--eval-every-opt", type=int, default=2000)
    p.add_argument("--eval-games", type=int, default=128)
    p.add_argument("--final-eval-games", type=int, default=1000)
    p.add_argument("--temp-profile", choices=["diverse", "sharp", "warmstart", "uniform"], default="diverse")
    p.add_argument("--late-temp-scale", type=float, default=1.0, help="Scale exploratory temps over 2nd half of Phase 2")
    p.add_argument("--min-tau", type=float, default=0.03)
    p.add_argument("--max-tau", type=float, default=0.40)
    p.add_argument("--boltz-top-k", type=int, default=5)
    p.add_argument("--td-lambda", type=float, default=0.92)
    p.add_argument("--regret-scale", type=float, default=0.25)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--ema-flush-min", type=int, default=1920)
    p.add_argument("--replay-capacity", type=int, default=200000)
    p.add_argument(
        "--replay-bands",
        default="",
        help=(
            f"Optional stratified replay quotas as comma-separated name=frac from {tp.REPLAY_BAND_OPTIONAL} "
            f"(e.g. 'endgame=0.25,burst=0.10,reach=0.05'; 'main' gets the remainder; ''=flat). "
            f"Precedence: endgame (last {ENDGAME_BAND_LINES} lines) > reach (first {tp.REACH_WINDOW_STEPS} "
            f"steps of --start-pool-npz resets) > burst (forced burst moves + {tp.BURST_RECOVERY_TAIL} recovery steps) > main."
        ),
    )
    p.add_argument("--min-replay", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--replay-ratio", type=float, default=2.0)
    p.add_argument("--ret-weight", type=float, default=1.0, help="Weight on Retrace CE loss in train_step_v2diff (1.0=default)")
    p.add_argument("--diff-weight", type=float, default=0.0, help="Optional online V2_diff sibling Huber weight (0=off)")
    p.add_argument("--sib-v7-weight", type=float, default=0.0, help="Optional HL-Gauss CE weight on all k1 x 7 backed-up sibling v7 targets (0=off)")
    p.add_argument("--sib-piece-diff-weight", type=float, default=0.0, help="Optional per-piece sibling-difference Huber weight on k1 x 7 targets (0=off)")
    p.add_argument("--diff-delta", type=float, default=0.05, help="Huber delta (Teq) for online V2_diff / piece_diff")
    p.add_argument("--diff-batch-dec", type=int, default=0, help="Decisions per step for sibling losses (boards = dec * k_pad: ply2_top_k, mcts_k_root, or rt18_sib_k_pad)")
    p.add_argument("--sib-replay-capacity", type=int, default=100000, help="Max decisions stored in SibDiffReplayBuffer")
    p.add_argument("--ply2-dead-max-per-tick", type=int, default=0, help="Max ply-2 exact-0.0 dead leaves harvested per tick into DeadLeafReplayBuffer")
    p.add_argument("--dead-replay-capacity", type=int, default=50000, help="Max exact-0.0 dead boards stored in DeadLeafReplayBuffer")
    p.add_argument("--dead-batch", type=int, default=0, help="Dead all-7-head 0.0 boards sampled per optimizer step")
    p.add_argument("--dead-weight", type=float, default=0.0, help="CE weight for live all-7-head dead-leaf replay (0=off)")
    p.add_argument(
        "--actor-fp16-trunk",
        action="store_true",
        help=(
            "Run self-play search on an fp16-trunk shadow copy (MPS/CUDA only). "
            "Without --frozen-actor-ckpt, self-play uses flush-refreshed EMA weights instead of live self.model."
        ),
    )
    p.add_argument("--anchor-npz", default="", help="Optional OOD anchor .npz (paired with <stem>.meta.json)")
    p.add_argument("--anchor-weight", type=float, default=0.0, help="CE weight for anchor replay (0=off)")
    p.add_argument("--anchor-batch", type=int, default=0, help="Anchor boards sampled per optimizer step")
    p.add_argument("--anchor-dead-only", action="store_true", help="Filter --anchor-npz strictly to scale-invariant dead (V == 0.0) heads")
    p.add_argument("--reset-value-head", action="store_true", help="Reset loaded value head logits to exact zeros (uniform neutral prior)")
    p.add_argument("--freeze-trunk", action="store_true", help="Freeze all non-head parameters and keep trunk BatchNorm stats frozen")
    p.add_argument("--frozen-actor-ckpt", default="", help="Optional frozen checkpoint driving self-play action selection and V2_diff targets")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-infer-batch", type=int, default=8192)
    p.add_argument("--seed", type=int, default=1001)
    p.add_argument("--eval-seed", type=int, default=90000000)
    p.add_argument("--final-eval-seed", type=int, default=91000000)
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing suite directory")
    return p


def validate_multi_args(args: argparse.Namespace) -> tuple[list[tuple[str, int]], dict[str, Path]]:
    tp.validate_safe_name(args.suite_name, "--suite-name")
    arm_specs = parse_arms_spec(args.arms)
    arm_names = {n for n, _ in arm_specs}
    init_ckpts = parse_init_ckpts_spec(args.init_ckpts, arm_names)
    for fname in (
        "phase1_seed_frac",
        "phase2_seed_frac",
        "off_target_tet_mult",
        "min_tau",
        "max_tau",
        "td_lambda",
        "regret_scale",
        "ema_decay",
        "replay_ratio",
        "lr",
        "lr_min",
        "weight_decay",
        "grad_clip",
        "late_temp_scale",
        "max_wall_sec",
        "start_pool_frac",
        "burst_game_frac",
        "burst_clean_frac",
        "burst_height_frac",
        "burst_early_frac",
        "ret_weight",
        "diff_weight",
        "sib_v7_weight",
        "sib_piece_diff_weight",
        "diff_delta",
        "dead_weight",
        "anchor_weight",
        "mcts_c_puct",
        "mcts_prior_temp",
    ):
        val = getattr(args, fname)
        if not math.isfinite(val):
            raise ValueError(f"--{fname.replace('_', '-')} must be finite, got {val}")
    if args.value_mode not in tp.VALID_VALUE_MODES:
        raise ValueError(f"Invalid --value-mode {args.value_mode!r}")
    if args.search_mode not in TRAIN_SEARCH_MODES:
        raise ValueError(f"Invalid --search-mode {args.search_mode!r}")
    for sm_name in ("eval_search_mode", "final_eval_search_mode"):
        sm_val = getattr(args, sm_name)
        if sm_val not in tp.VALID_SEARCH_MODES:
            raise ValueError(f"Invalid --{sm_name.replace('_', '-')} {sm_val!r}")
    if args.temp_profile not in ("diverse", "sharp", "warmstart", "uniform"):
        raise ValueError(f"Invalid --temp-profile {args.temp_profile!r}")
    if not (0.0 < args.late_temp_scale <= 1.0):
        raise ValueError(f"--late-temp-scale must be in (0, 1], got {args.late_temp_scale}")
    if args.max_wall_sec < 0.0:
        raise ValueError(f"--max-wall-sec must be >= 0, got {args.max_wall_sec}")
    any_non_rt18_2ply = (not tp.is_rt18_input_speed(args.input_speed)) and any(
        m == "full_2ply" for m in (args.search_mode, args.eval_search_mode, args.final_eval_search_mode)
    )
    min_k2 = 2 if any_non_rt18_2ply else 1
    if args.ply2_top_k < min_k2:
        raise ValueError(
            f"Invalid ply2 search arguments (ply2_top_k must be >= {min_k2} when 2-ply is enabled)"
        )
    if args.mcts_dead_max_per_tick < 0:
        raise ValueError(f"--mcts-dead-max-per-tick must be >= 0, got {args.mcts_dead_max_per_tick}")
    if args.mcts_sims < 1:
        raise ValueError(f"--mcts-sims must be >= 1, got {args.mcts_sims}")
    if args.mcts_k_root < 2:
        raise ValueError(f"--mcts-k-root must be >= 2 for online MCTS, got {args.mcts_k_root}")
    if args.mcts_c_puct < 0.0 or args.mcts_prior_temp <= 0.0:
        raise ValueError(f"Invalid --mcts-c-puct={args.mcts_c_puct} / --mcts-prior-temp={args.mcts_prior_temp}")
    if args.search_mode == "mcts":
        if args.input_speed != "10hz":
            raise ValueError(f"--search-mode mcts requires --input-speed 10hz, got {args.input_speed!r}")
        if args.value_mode != "next_piece":
            raise ValueError(f"--search-mode mcts requires --value-mode next_piece, got {args.value_mode!r}")
        if args.stationary:
            raise ValueError("--search-mode mcts does not support --stationary")
        if args.start_level not in (18, 19, 29):
            raise ValueError(f"--search-mode mcts requires --start-level in (18, 19, 29), got {args.start_level}")
        if int(args.base_lines) != 0 and not (args.start_level == 19 and (not args.fixed_level) and int(args.base_lines) == 130):
            raise ValueError(f"--search-mode mcts unsupported base_lines={args.base_lines} for start_level={args.start_level}")
        if args.ply2_dead_max_per_tick > 0:
            raise ValueError("--ply2-dead-max-per-tick cannot be used with --search-mode mcts (use --mcts-dead-max-per-tick)")
    elif args.mcts_dead_max_per_tick > 0:
        raise ValueError("--mcts-dead-max-per-tick requires --search-mode mcts")
    if tp.is_rt18_input_speed(args.input_speed) and int(args.ply2_top_k) != 4:
        raise ValueError(
            "--ply2-top-k is not used on --input-speed das_qt_rt18 "
            "(use --rt18-ply2-k1 and --rt18-sib-k-pad instead)"
        )
    rt18_ply2_mode = str(getattr(args, "rt18_ply2_mode", "nnb"))
    rt18_ply2_k1 = int(getattr(args, "rt18_ply2_k1", 0))
    rt18_sib_k_pad = int(getattr(args, "rt18_sib_k_pad", 12))
    if rt18_ply2_mode not in ("nnb", "rt18"):
        raise ValueError(f"Invalid --rt18-ply2-mode {rt18_ply2_mode!r}")
    if rt18_ply2_k1 < 0 or rt18_ply2_k1 == 1:
        raise ValueError(f"--rt18-ply2-k1 must be 0 (unpruned ALL) or >= 2, got {rt18_ply2_k1}")
    if rt18_sib_k_pad < 2:
        raise ValueError(f"--rt18-sib-k-pad must be >= 2, got {rt18_sib_k_pad}")
    is_rt18_full2 = tp.is_rt18_input_speed(args.input_speed) and args.search_mode == "full_2ply"
    if not is_rt18_full2 and (rt18_ply2_k1 != 0 or rt18_ply2_mode != "nnb"):
        raise ValueError("--rt18-ply2-k1 / --rt18-ply2-mode require --input-speed das_qt_rt18 and --search-mode full_2ply")
    need_sib_early = (args.diff_weight > 0.0) or (args.sib_v7_weight > 0.0) or (args.sib_piece_diff_weight > 0.0)
    if rt18_sib_k_pad != 12 and not (is_rt18_full2 and need_sib_early):
        raise ValueError(
            "--rt18-sib-k-pad requires --input-speed das_qt_rt18 --search-mode full_2ply "
            "with an active sibling loss (--diff-weight/--sib-v7-weight/--sib-piece-diff-weight > 0)"
        )
    if args.allow_cross_regime_init and not init_ckpts:
        raise ValueError("--allow-cross-regime-init requires at least one non-none entry in --init-ckpts")
    if args.start_level not in (18, 19, 26, 29):
        raise ValueError(f"--start-level must be one of 18, 19, 26, 29, got {args.start_level}")
    if args.input_speed not in tp.VALID_INPUT_SPEEDS:
        raise ValueError(f"Invalid --input-speed {args.input_speed!r}")
    tp.validate_base_lines(args.start_level, bool(args.fixed_level), int(args.base_lines))
    seam_raw = str(args.seam_ckpt).strip()
    if args.stationary:
        if not args.fixed_level:
            raise ValueError("--stationary requires --fixed-level (cannot combine with --no-fixed-level)")
        if int(args.base_lines) != 0:
            raise ValueError("--stationary requires --base-lines 0")
        if int(args.rem_horizon) != 0:
            raise ValueError("--stationary is mutually exclusive with --rem-horizon")
        if seam_raw:
            raise ValueError("--stationary is mutually exclusive with --seam-ckpt")
        if (not getattr(args, "_stationary_max_lines_normalized", False)) and args.max_lines is not None:
            raise ValueError("--stationary and --max-lines are mutually exclusive")
        if args.hl_v_min is None or args.hl_v_max is None:
            raise ValueError("--stationary requires explicit --hl-v-min and --hl-v-max")
        args.max_lines = 0
        args._stationary_max_lines_normalized = True
    else:
        if args.max_lines is None:
            raise ValueError("Must specify either --max-lines or --stationary")
        if args.max_lines <= 0:
            raise ValueError(f"--max-lines must be > 0, got {args.max_lines}")
        tp.resolve_rem_horizon(args.max_lines, args.rem_horizon)
    if args.hl_v_min is not None or args.hl_v_max is not None:
        tp.compute_hlgauss_bounds(
            args.max_lines,
            args.num_bins,
            start_level=args.start_level,
            fixed_level=args.fixed_level,
            base_lines=int(args.base_lines),
            value_mode=args.value_mode,
            stationary=bool(args.stationary),
            hl_v_min=args.hl_v_min,
            hl_v_max=args.hl_v_max,
        )
    if seam_raw and not Path(seam_raw).expanduser().is_file():
        raise FileNotFoundError(f"--seam-ckpt not found: {seam_raw}")
    if not (0.0 <= args.phase2_seed_frac <= 1.0):
        raise ValueError(f"--phase2-seed-frac must be in [0, 1], got {args.phase2_seed_frac}")
    if not (0.0 <= args.start_pool_frac <= 1.0):
        raise ValueError(f"--start-pool-frac must be in [0, 1], got {args.start_pool_frac}")
    if not (0.0 <= args.burst_game_frac <= 1.0):
        raise ValueError(f"--burst-game-frac must be in [0, 1], got {args.burst_game_frac}")
    if not (0.0 <= args.burst_clean_frac <= 1.0) or not (0.0 <= args.burst_height_frac <= 1.0):
        raise ValueError("--burst-clean-frac and --burst-height-frac must be in [0, 1]")
    if not (0.0 <= args.burst_early_frac <= 1.0):
        raise ValueError(f"--burst-early-frac must be in [0, 1], got {args.burst_early_frac}")
    if args.burst_clean_frac + args.burst_height_frac > 1.0 + 1e-9:
        raise ValueError("--burst-clean-frac + --burst-height-frac must be <= 1.0")
    if args.burst_max_start < 0 or (args.burst_max_start > 0 and args.burst_max_start < 10):
        raise ValueError(f"--burst-max-start must be 0 (auto) or >= 10, got {args.burst_max_start}")
    if args.burst_game_frac > 0.0 and args.regret_scale <= 0.0:
        raise ValueError("--burst-game-frac > 0 requires --regret-scale > 0.0 for Retrace burst shielding")
    if args.dead_cand_max_per_tick < 0:
        raise ValueError(f"--dead-cand-max-per-tick must be >= 0, got {args.dead_cand_max_per_tick}")
    if args.start_pool_frac > 0.0:
        if not str(args.start_pool_npz).strip():
            raise ValueError("--start-pool-npz is required when --start-pool-frac > 0")
        if not Path(args.start_pool_npz).expanduser().is_file():
            raise FileNotFoundError(f"--start-pool-npz not found: {args.start_pool_npz}")
        if args.scaffold_opt_steps > 0 or str(args.arm_scaffold_steps).strip():
            raise ValueError("--start-pool-frac > 0 is mutually exclusive with scaffold steps")
        if args.phase2_seed_frac > 0.0:
            raise ValueError("--start-pool-frac > 0 is mutually exclusive with --phase2-seed-frac > 0")
    elif str(args.start_pool_npz).strip():
        raise ValueError("--start-pool-npz provided with --start-pool-frac == 0")
    if tp.is_rt18_input_speed(args.input_speed):
        if args.value_mode != "next_piece":
            raise ValueError("--input-speed das_qt_rt18 requires --value-mode next_piece")
        if args.search_mode not in ("1ply", "full_2ply"):
            raise ValueError(
                f"--input-speed das_qt_rt18 supports --search-mode '1ply' or 'full_2ply', got {args.search_mode!r}"
            )
        if args.eval_search_mode != "1ply" or args.final_eval_search_mode != "1ply":
            raise ValueError(
                "--input-speed das_qt_rt18 requires --eval-search-mode 1ply and --final-eval-search-mode 1ply "
                "(use deep_search.run_deep_eval for RT-18 2-ply shootouts)"
            )
        if args.burst_game_frac > 0.0 and args.search_mode == "full_2ply" and args.rt18_ply2_k1 != 0:
            raise ValueError(
                "--input-speed das_qt_rt18 --search-mode full_2ply requires --rt18-ply2-k1 0 "
                "when --burst-game-frac > 0 so overridden burst moves remain inside kept_cands"
            )
    if args.max_pieces <= 0 or args.eval_max_pieces <= 0:
        raise ValueError("max_pieces and eval_max_pieces must be > 0")
    max_allowed_h = 6 if args.start_level >= 19 else 10
    if not (2 <= args.seed_max_h <= max_allowed_h):
        raise ValueError(
            f"--seed-max-h must be in [2, {max_allowed_h}] for start_level={args.start_level}, "
            f"got {args.seed_max_h}"
        )
    if not (0.0 <= args.phase1_seed_frac <= 1.0):
        raise ValueError("--phase1-seed-frac must be in [0, 1]")
    if not (0.0 <= args.phase2_seed_frac <= 1.0):
        raise ValueError("--phase2-seed-frac must be in [0, 1]")
    if not (0.0 <= args.off_target_tet_mult <= 1.0):
        raise ValueError("--off-target-tet-mult must be in [0, 1]")
    if args.scaffold_opt_steps < 0 or args.max_opt_steps <= 0 or args.scaffold_opt_steps > args.max_opt_steps:
        raise ValueError("Require 0 <= scaffold_opt_steps <= max_opt_steps and max_opt_steps > 0")
    arm_scaf_ovr = parse_arm_int_overrides(
        args.arm_scaffold_steps, arm_names, "--arm-scaffold-steps", 0, args.max_opt_steps
    )
    if is_rt18_full2 and (args.scaffold_opt_steps > 0 or any(v > 0 for v in arm_scaf_ovr.values())):
        raise ValueError("--input-speed das_qt_rt18 --search-mode full_2ply requires scaffold_opt_steps == 0 (unshaped Phase 2 only)")
    all_skip_phase2 = all(arm_scaf_ovr.get(n, args.scaffold_opt_steps) >= args.max_opt_steps for n in arm_names)
    if (args.burst_game_frac > 0.0 or args.dead_cand_max_per_tick > 0) and all_skip_phase2:
        raise ValueError("--burst-game-frac / --dead-cand-max-per-tick require Phase 2 (scaffold_opt_steps < max_opt_steps)")
    if args.phase2_seed_frac > 0.0 and all_skip_phase2:
        raise ValueError("--phase2-seed-frac > 0 requires scaffold_opt_steps < max_opt_steps (Phase 2 must run)")
    seed_well_range = parse_seed_well_range(args.seed_well_range)
    args.seed_well_range = f"{seed_well_range[0]}:{seed_well_range[1]}" if seed_well_range is not None else ""
    if seed_well_range is not None:
        has_p2_seed = args.phase2_seed_frac > 0.0
        has_p1_untargeted_seed = any(
            arm_scaf_ovr.get(n, args.scaffold_opt_steps) > 0 and args.phase1_seed_frac > 0.0 and tw < 0
            for n, tw in arm_specs
        )
        if not (has_p2_seed or has_p1_untargeted_seed):
            raise ValueError(
                "--seed-well-range has no active untargeted seeding phase "
                "(set --phase2-seed-frac > 0 or use untargeted arms in Phase 1 with --phase1-seed-frac > 0)"
            )
    arm_lr_ovr = parse_arm_float_overrides(args.arm_lrs, arm_names, "--arm-lrs", 0.0)
    if args.lr <= 0.0 or args.lr_min <= 0.0 or args.lr_min > args.lr:
        raise ValueError("Require 0 < lr_min <= lr")
    for aname, alr in arm_lr_ovr.items():
        if args.lr_min > alr:
            raise ValueError(f"--lr-min ({args.lr_min}) must be <= --arm-lrs[{aname}] ({alr})")
    if args.eval_every_opt <= 0 or args.eval_games <= 0 or args.final_eval_games <= 0:
        raise ValueError("eval_every_opt, eval_games, final_eval_games must be > 0")
    if args.batch_size <= 0 or args.min_replay < args.batch_size or args.replay_capacity < args.min_replay:
        raise ValueError("Require 0 < batch_size <= min_replay <= replay_capacity")
    if args.replay_ratio <= 0.0:
        raise ValueError(f"--replay-ratio must be > 0, got {args.replay_ratio}")
    band_fracs = parse_replay_bands_spec(str(args.replay_bands))
    if band_fracs:
        if "endgame" in band_fracs and (bool(args.stationary) or int(args.max_lines) <= ENDGAME_BAND_LINES):
            raise ValueError(
                f"--replay-bands 'endgame' requires non-stationary regime with --max-lines > {ENDGAME_BAND_LINES}"
            )
        if "burst" in band_fracs and float(args.burst_game_frac) <= 0.0:
            raise ValueError("--replay-bands 'burst' requires --burst-game-frac > 0")
        if "reach" in band_fracs:
            if float(args.start_pool_frac) <= 0.0:
                raise ValueError("--replay-bands 'reach' requires --start-pool-frac > 0")
            if float(args.start_pool_frac) >= 1.0:
                raise ValueError(
                    "--replay-bands 'reach' requires --start-pool-frac < 1.0 so real non-pool transitions populate `main`"
                )
        rounded_sum = 0
        for name, frac in band_fracs.items():
            cnt = int(round(args.batch_size * frac))
            if cnt == 0:
                raise ValueError(
                    f"--replay-bands {name}={frac} rounds to 0 samples at --batch-size={args.batch_size}"
                )
            rounded_sum += cnt
        if rounded_sum >= args.batch_size:
            raise ValueError(
                f"--replay-bands rounded active quotas ({rounded_sum}) leave 0 samples for 'main' at --batch-size={args.batch_size}"
            )
    if args.weight_decay < 0.0 or args.grad_clip < 0.0:
        raise ValueError(f"--weight-decay and --grad-clip must be >= 0, got {args.weight_decay}, {args.grad_clip}")
    if args.min_tau <= 0.0 or args.max_tau < args.min_tau or args.boltz_top_k < 2:
        raise ValueError("Invalid Boltzmann parameters")
    if not (0.0 <= args.td_lambda <= 1.0) or args.regret_scale < 0.0 or not (0.0 <= args.ema_decay <= 1.0):
        raise ValueError("Invalid TD/EMA parameters")
    for sname in ("seed", "eval_seed", "final_eval_seed"):
        sval = getattr(args, sname)
        if sval < 0 or sval >= (1 << 63):
            raise ValueError(f"--{sname.replace('_', '-')} must be in [0, 2^63), got {sval}")
    if args.eval_seed == args.final_eval_seed:
        raise ValueError("--eval-seed and --final-eval-seed must differ to prevent validation selection leakage")
    if args.num_games <= 0 or args.num_bins < 16 or args.max_infer_batch <= 0 or args.ema_flush_min <= 0:
        raise ValueError("Invalid batch/bin counts")
    if int(getattr(args, "ply2_max_pairs_chunk", 1024)) < 1:
        raise ValueError("--ply2-max-pairs-chunk must be >= 1")
    if (
        args.ret_weight < 0.0
        or args.diff_weight < 0.0
        or args.sib_v7_weight < 0.0
        or args.sib_piece_diff_weight < 0.0
        or args.diff_delta <= 0.0
        or args.diff_batch_dec < 0
        or args.sib_replay_capacity <= 0
    ):
        raise ValueError("Invalid V2_diff / sibling-v7 parameters")
    need_sib = (args.diff_weight > 0.0) or (args.sib_v7_weight > 0.0) or (args.sib_piece_diff_weight > 0.0)
    if args.ret_weight == 0.0 and not (need_sib or args.anchor_weight > 0.0):
        raise ValueError("--ret-weight 0.0 requires --diff-weight/--sib-v7-weight/--sib-piece-diff-weight > 0 or --anchor-weight > 0")
    if need_sib:
        if args.search_mode == "1ply":
            raise ValueError("Sibling losses (--diff-weight/--sib-v7-weight/--sib-piece-diff-weight) require --search-mode != '1ply'")
        if args.value_mode != "next_piece":
            raise ValueError("Sibling losses require --value-mode next_piece")
        if args.diff_batch_dec < 2:
            raise ValueError(f"Sibling losses require --diff-batch-dec >= 2, got {args.diff_batch_dec}")
        if args.sib_replay_capacity < max(64, args.diff_batch_dec):
            raise ValueError(
                f"--sib-replay-capacity ({args.sib_replay_capacity}) must be >= max(64, --diff-batch-dec={args.diff_batch_dec})"
            )
        if args.scaffold_opt_steps > 0 or any(v > 0 for v in arm_scaf_ovr.values()):
            raise ValueError("Sibling losses require scaffold_opt_steps == 0 (unshaped Phase 2 only)")
    elif args.diff_batch_dec != 0:
        raise ValueError("--diff-batch-dec requires --diff-weight, --sib-v7-weight, or --sib-piece-diff-weight > 0")
    if args.ply2_dead_max_per_tick < 0 or args.dead_replay_capacity <= 0 or args.dead_batch < 0 or args.dead_weight < 0.0:
        raise ValueError("Invalid dead-leaf replay parameters")
    if args.dead_weight > 0.0:
        if args.value_mode != "next_piece":
            raise ValueError("--dead-weight > 0 requires --value-mode next_piece")
        if args.dead_batch < 1:
            raise ValueError(f"--dead-weight > 0 requires --dead-batch >= 1, got {args.dead_batch}")
        if args.dead_replay_capacity < args.dead_batch:
            raise ValueError("--dead-replay-capacity must be >= --dead-batch")
        if args.ply2_dead_max_per_tick <= 0 and args.mcts_dead_max_per_tick <= 0 and args.dead_cand_max_per_tick <= 0:
            raise ValueError(
                "--dead-weight > 0 requires --ply2-dead-max-per-tick > 0, --mcts-dead-max-per-tick > 0, or --dead-cand-max-per-tick > 0"
            )
        if args.ply2_dead_max_per_tick > 0 and args.search_mode == "1ply":
            raise ValueError("--ply2-dead-max-per-tick > 0 requires --search-mode != '1ply'")
        if args.scaffold_opt_steps > 0 or any(v > 0 for v in arm_scaf_ovr.values()):
            raise ValueError("--dead-weight > 0 requires scaffold_opt_steps == 0 (unshaped Phase 2 only)")
    elif args.dead_batch != 0 or args.ply2_dead_max_per_tick > 0 or args.mcts_dead_max_per_tick > 0:
        raise ValueError("--dead-batch, --ply2-dead-max-per-tick, and --mcts-dead-max-per-tick require --dead-weight > 0")
    if args.search_mode == "mcts" and (args.scaffold_opt_steps > 0 or any(v > 0 for v in arm_scaf_ovr.values())):
        raise ValueError("--search-mode mcts requires scaffold_opt_steps == 0 (unshaped Phase 2 only)")
    if bool(getattr(args, "actor_fp16_trunk", False)):
        if bool(getattr(args, "bf16", False)):
            raise ValueError("Cannot combine --actor-fp16-trunk with --bf16")
    dd_raw = str(getattr(args, "delta_das_ckpt", "")).strip()
    das_enc_arg = str(getattr(args, "das_encoding", "scalar1"))
    if das_enc_arg == "none":
        if not tp.is_das_input_speed(args.input_speed):
            raise ValueError("--das-encoding none is only valid with --input-speed das_qt or das_qt_rt18 (non-DAS regimes already use global_dim=6)")
        if not dd_raw:
            raise ValueError("--das-encoding none on DAS input speeds requires --delta-das-ckpt")
        if not Path(dd_raw).expanduser().is_file():
            raise FileNotFoundError(f"--delta-das-ckpt not found: {dd_raw}")
    elif dd_raw:
        raise ValueError("--delta-das-ckpt requires --das-encoding none on --input-speed das_qt or das_qt_rt18")
    if bool(getattr(args, "allow_cross_speed_delta_das", False)) and not dd_raw:
        raise ValueError("--allow-cross-speed-delta-das requires --delta-das-ckpt")
    save_ld_raw = str(getattr(args, "save_low_das_npz", "")).strip()
    if int(getattr(args, "low_das_capacity", 50000)) <= 0:
        raise ValueError("--low-das-capacity must be > 0")
    if save_ld_raw:
        if not tp.is_das_input_speed(args.input_speed):
            raise ValueError("--save-low-das-npz requires --input-speed das_qt or das_qt_rt18")
        if len(arm_specs) > 1:
            raise ValueError(
                f"--save-low-das-npz currently requires a single arm (got {len(arm_specs)} arms) "
                "to avoid overwriting earlier arms' captured low-DAS buffers"
            )
        save_ld_p = Path(save_ld_raw).expanduser().resolve()
        if save_ld_p.exists() and save_ld_p.is_dir():
            raise ValueError(f"--save-low-das-npz points to an existing directory: {save_ld_p}")
        in_paths_check = []
        for raw_in in (
            dd_raw,
            str(getattr(args, "anchor_npz", "")).strip(),
            str(getattr(args, "start_pool_npz", "")).strip(),
            str(getattr(args, "seam_ckpt", "")).strip(),
            str(getattr(args, "frozen_actor_ckpt", "")).strip(),
        ):
            if raw_in:
                in_paths_check.append(Path(raw_in).expanduser().resolve())
        for p_init in init_ckpts.values():
            in_paths_check.append(Path(p_init).expanduser().resolve())
        if save_ld_p in in_paths_check:
            raise ValueError(f"--save-low-das-npz would overwrite an input file: {save_ld_p}")
    anc_raw = str(getattr(args, "anchor_npz", "")).strip()
    if args.anchor_weight < 0.0 or args.anchor_batch < 0:
        raise ValueError("Invalid anchor weight/batch")
    if anc_raw:
        if args.anchor_weight <= 0.0 or args.anchor_batch < 1:
            raise ValueError("--anchor-npz requires --anchor-weight > 0 and --anchor-batch >= 1")
        if args.value_mode != "next_piece":
            raise ValueError("--anchor-npz requires --value-mode next_piece")
        if not Path(anc_raw).expanduser().is_file():
            raise FileNotFoundError(f"--anchor-npz not found: {anc_raw}")
    elif args.anchor_weight > 0.0 or args.anchor_batch != 0:
        raise ValueError("--anchor-weight / --anchor-batch require --anchor-npz")
    elif bool(getattr(args, "anchor_dead_only", False)):
        raise ValueError("--anchor-dead-only requires --anchor-npz")
    missing_init = sorted(arm_names - set(init_ckpts))
    if bool(getattr(args, "reset_value_head", False)):
        if missing_init:
            raise ValueError(
                f"--reset-value-head requires a non-none --init-ckpts checkpoint for every arm (missing: {missing_init})"
            )
        if float(args.td_lambda) < 1.0:
            raise ValueError(
                f"--reset-value-head requires --td-lambda 1.0 to avoid bootstrapping from an untrained head (got {args.td_lambda})"
            )
    if bool(getattr(args, "freeze_trunk", False)) and missing_init:
        raise ValueError(
            f"--freeze-trunk requires a non-none --init-ckpts checkpoint for every arm (missing: {missing_init})"
        )
    fa_raw = str(getattr(args, "frozen_actor_ckpt", "")).strip()
    if fa_raw:
        if bool(getattr(args, "allow_cross_regime_init", False)):
            raise ValueError("--frozen-actor-ckpt cannot be combined with --allow-cross-regime-init")
        if not Path(fa_raw).expanduser().is_file():
            raise FileNotFoundError(f"--frozen-actor-ckpt not found: {fa_raw}")
    return arm_specs, init_ckpts


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    arm_specs, init_ckpts = validate_multi_args(args)

    suite_dir = (tp.REPO_ROOT / args.out_dir / args.suite_name).resolve()
    arm_names = {n for n, _ in arm_specs}
    arm_scaffold_ovr = parse_arm_int_overrides(
        args.arm_scaffold_steps, arm_names, "--arm-scaffold-steps", 0, args.max_opt_steps
    )
    arm_lr_ovr = parse_arm_float_overrides(args.arm_lrs, arm_names, "--arm-lrs", 0.0)

    # Pre-validate overwrite collisions, seam checkpoint, init checkpoints, and start pool BEFORE deleting anything!
    extra_inputs: list[tuple[str, Path]] = []
    preloaded_pool: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None
    seam_path: Path | None = None
    if args.start_pool_frac > 0.0:
        pool_p = Path(args.start_pool_npz).expanduser().resolve()
        extra_inputs.append(("--start-pool-npz", pool_p))
    if str(args.seam_ckpt).strip():
        seam_path = Path(str(args.seam_ckpt).strip()).expanduser().resolve()
        extra_inputs.append(("--seam-ckpt", seam_path))
    anc_path: Path | None = None
    anchor_pack: tuple[dict[str, np.ndarray], np.ndarray, np.ndarray] | None = None
    if str(getattr(args, "anchor_npz", "")).strip():
        anc_path = Path(str(args.anchor_npz).strip()).expanduser().resolve()
        extra_inputs.append(("--anchor-npz", anc_path))
        anc_meta_p = anc_path.with_suffix(".meta.json")
        if not anc_meta_p.is_file():
            raise FileNotFoundError(f"Anchor metadata not found: {anc_meta_p}")
        anc_meta = json.loads(anc_meta_p.read_text(encoding="utf-8"))
        for _aname, tw in arm_specs:
            d2.validate_anchor_meta(
                anc_meta,
                argparse.Namespace(**vars(args), target_well=tw),
                seam_ckpt_path=seam_path,
            )
    fa_raw = str(getattr(args, "frozen_actor_ckpt", "")).strip()
    frozen_actor_path: Path | None = None
    if fa_raw:
        frozen_actor_path = Path(fa_raw).expanduser().resolve()
        extra_inputs.append(("--frozen-actor-ckpt", frozen_actor_path))
    delta_das_net: dd.DeltaDasNet | None = None
    delta_das_path: Path | None = None
    dd_raw = str(getattr(args, "delta_das_ckpt", "")).strip()
    if dd_raw:
        delta_das_path = Path(dd_raw).expanduser().resolve()
        extra_inputs.append(("--delta-das-ckpt", delta_das_path))
    check_no_init_overwrite_collision(suite_dir, init_ckpts, bool(args.overwrite), extra_inputs)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if bool(getattr(args, "actor_fp16_trunk", False)) and device.type not in ("mps", "cuda"):
        raise ValueError(f"--actor-fp16-trunk requires MPS or CUDA device (got {device})")
    fe = tp.BoardFeatureExtractor().to(device)
    seam_eval: tp.SeamPayoutEvaluator | None = None
    seam_max_teq = 0.0
    if seam_path is not None:
        seam_eval = tp.SeamPayoutEvaluator(
            seam_path, fe, device, max_batch=args.max_infer_batch, use_bf16=False
        )
        seam_eval.validate_caller_regime(
            args.start_level,
            bool(args.fixed_level),
            int(args.base_lines),
            args.max_lines,
            caller_input_speed=args.input_speed,
            caller_use_das=tp.is_das_input_speed(args.input_speed),
            caller_name="run_multi_arm",
        )
        seam_max_teq = seam_eval.seam_max_teq_in_units(tp.score_unit_for_level(args.start_level))
    if delta_das_path is not None:
        delta_das_net, dd_ck = dd.load_delta_das_net(delta_das_path, device)
        dd_meta_check = dict(dd_ck)
        if bool(getattr(args, "allow_cross_speed_delta_das", False)):
            if not tp.is_das_input_speed(args.input_speed):
                raise ValueError(
                    f"--allow-cross-speed-delta-das requires DAS+QT input speed, got {args.input_speed!r}"
                )
            dd_spd = str(dd_ck.get("input_speed", ""))
            if not tp.is_das_input_speed(dd_spd):
                raise ValueError(
                    f"--allow-cross-speed-delta-das requires a DAS+QT DeltaDasNet checkpoint, got {dd_spd!r}"
                )
            dd_meta_check["input_speed"] = args.input_speed
        dd.validate_delta_das_compatibility(
            {
                "input_speed": args.input_speed,
                "max_lines": int(args.max_lines or 0),
                "rem_horizon": (0 if bool(args.stationary) else tp.resolve_rem_horizon(args.max_lines, int(args.rem_horizon))),
                "start_level": int(args.start_level),
                "fixed_level": bool(args.fixed_level),
                "base_lines": int(args.base_lines),
                "stationary": bool(args.stationary),
                "seam_max_teq": seam_max_teq,
            },
            dd_meta_check,
        )
        print(
            f"[delta_das] loaded {delta_das_path.name} (size={delta_das_net.size}, beta={delta_das_net.beta})",
            flush=True,
        )

    if args.start_pool_frac > 0.0:
        preloaded_pool = load_and_validate_start_pool_das(
            pool_p, args.max_lines, stationary=bool(args.stationary)
        )
        if preloaded_pool[3] is not None and not tp.is_das_input_speed(args.input_speed):
            raise ValueError(
                f"--start-pool-npz {pool_p} contains 'das' column, which requires DAS+QT input speed "
                f"(got {args.input_speed!r})"
            )
    preloaded_init: dict[str, dict[str, Any]] = {}
    for name, tw in arm_specs:
        p_init = init_ckpts.get(name)
        if p_init is not None:
            ck = torch.load(p_init, map_location="cpu", weights_only=False)
            validate_init_ckpt_payload(name, tw, p_init, ck, args, seam_max_teq=seam_max_teq)
            preloaded_init[name] = ck
    frozen_actor_model: tp.ConvRowTransformer | None = None
    if frozen_actor_path is not None:
        fa_ck = torch.load(frozen_actor_path, map_location="cpu", weights_only=False)
        fa_args = argparse.Namespace(**{**vars(args), "allow_cross_regime_init": False})
        fa_key = ""
        for aname, tw in arm_specs:
            fa_key = validate_init_ckpt_payload(
                f"frozen_actor({aname})", tw, frozen_actor_path, fa_ck, fa_args, seam_max_teq=seam_max_teq
            )
        fa_use_das = tp.is_das_input_speed(args.input_speed) and (str(getattr(args, "das_encoding", "scalar1")) != "none")
        fa_das_enc = str(getattr(args, "das_encoding", "scalar1")) if tp.is_das_input_speed(args.input_speed) else "none"
        frozen_actor_model = tp.build_tabula_rasa_model(
            args.model_size,
            args.max_lines,
            args.num_bins,
            start_level=args.start_level,
            fixed_level=args.fixed_level,
            base_lines=int(args.base_lines),
            value_mode=args.value_mode,
            seam_max_teq=seam_max_teq,
            stationary=bool(args.stationary),
            hl_v_min=args.hl_v_min,
            hl_v_max=args.hl_v_max,
            use_das_globals=fa_use_das,
            das_encoding=fa_das_enc,
        ).to(device)
        frozen_actor_model.load_state_dict(fa_ck[fa_key], strict=True)
        ckpt_opt_fa = fa_ck.get("opt_steps", "?")
        del fa_ck
        frozen_actor_model.eval()
        for p in frozen_actor_model.parameters():
            p.requires_grad_(False)
        print(
            f"[frozen_actor] loaded {fa_key} from {frozen_actor_path} (ckpt_opt={ckpt_opt_fa})",
            flush=True,
        )
    if anc_path is not None:
        with np.load(anc_path) as anpz:
            anc_dict = {k: anpz[k] for k in anpz.files}
        if bool(getattr(args, "anchor_dead_only", False)):
            anc_dict = d2.filter_anchor_dead_only(anc_dict)
        if str(getattr(args, "das_encoding", "scalar1")) == "none" and tp.is_das_input_speed(args.input_speed):
            anc_dict = tp.filter_anchor_full_das(anc_dict)
        anc_tr_idx, anc_va_idx = d2.split_anchor_data(anc_dict, val_frac=0.10)
        anchor_pack = (anc_dict, anc_tr_idx, anc_va_idx)

    tp.check_or_clean_run_dir(
        suite_dir, overwrite=bool(args.overwrite), extra_subdirs=[n for n, _ in arm_specs]
    )
    suite_dir.mkdir(parents=True, exist_ok=True)
    lb_path = suite_dir / "leaderboard.jsonl"
    tp.atomic_json_save(
        {k: v for k, v in vars(args).items() if not k.startswith("_")},
        suite_dir / "suite_config.json",
    )

    lib = tp.load_env_lib()

    stop_signum = 0

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_signum
        stop_signum = signum
        signal.signal(signum, signal.SIG_DFL)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    arms: list[ArmRunner] = []
    t_start = time.time()
    total_boards = 0
    last_hb_t = time.time()

    def _maybe_heartbeat(prefix: str = "progress") -> None:
        nonlocal last_hb_t
        now = time.time()
        if now - last_hb_t < 60.0:
            return
        elapsed = now - t_start
        opts_str = " ".join(f"{a.name}:{a.opt_steps:,}" for a in arms)
        total_opt = sum(a.opt_steps for a in arms)
        mem_str = ""
        if device.type == "mps":
            alloc_mb = torch.mps.current_allocated_memory() / (1024 * 1024)
            drv_mb = torch.mps.driver_allocated_memory() / (1024 * 1024)
            mem_str = f" mps={alloc_mb:.0f}/{drv_mb:.0f}MB"
        clip_str = ""
        tot_clip = sum(a.budget_clipped_samples for a in arms)
        if tot_clip > 0.0:
            clip_str = f" clipped={tot_clip:,.0f}"
        tclip_lo = sum(a.pending.clip_low_count for a in arms)
        tclip_hi = sum(a.pending.clip_high_count for a in arms)
        tclip_str = f" tclip={tclip_lo}/{tclip_hi}" if (tclip_lo + tclip_hi) > 0 else ""
        p2_str = ""
        if args.search_mode == "mcts":
            tot_flr = sum(a.mcts_floor_leaves for a in arms)
            p2_str = f" mcts(s{args.mcts_sims}:k{args.mcts_k_root},flr={tot_flr:,})"
        elif args.search_mode != "1ply":
            tot_tr = sum(a.ply2_trig_sum for a in arms)
            tot_ac = max(1, sum(a.ply2_act_sum for a in arms))
            p2_str = f" 2ply={100.0 * tot_tr / tot_ac:.1f}%"
        aux_str = ""
        tot_bep = sum(a.burst_tracker.burst_episodes_triggered for a in arms)
        tot_bmv = sum(a.burst_tracker.burst_moves_total for a in arms)
        tot_dc = sum(a.dead_cand_added for a in arms)
        tot_p2d = sum(a.ply2_dead_added for a in arms)
        tot_md = sum(a.mcts_dead_added for a in arms)
        tot_ms = sum(a.mcts_dead_seen for a in arms)
        if tot_bep > 0 or tot_dc > 0 or tot_p2d > 0 or tot_md > 0 or tot_ms > 0:
            p2d_part = f" p2_dead={tot_p2d:,}" if tot_p2d > 0 else ""
            md_part = f" mcts_dead={tot_md:,}({tot_ms:,}seen)" if (tot_md > 0 or tot_ms > 0) else ""
            aux_str = f" burst={tot_bep}ep/{tot_bmv}mv dead_c={tot_dc:,}{p2d_part}{md_part}"
        print(
            f"[{prefix} t={elapsed / 60.0:5.1f}m] opt=[{opts_str}] "
            f"rate={total_boards / max(elapsed, 1e-6):,.0f} boards/s "
            f"({total_opt / max(elapsed / 60.0, 1e-6):.0f} agg_opt/min){p2_str}{aux_str}{mem_str}{clip_str}{tclip_str}",
            flush=True,
        )
        last_hb_t = now

    try:
        for idx, (name, tw) in enumerate(arm_specs):
            arms.append(
                ArmRunner(
                    name, tw, idx, args, lib, fe, device, suite_dir,
                    init_ckpt_path=init_ckpts.get(name),
                    init_ckpt_data=preloaded_init.get(name),
                    start_pool_data=preloaded_pool,
                    seam_eval=seam_eval,
                    anchor_pack=anchor_pack,
                    scaffold_opt_steps_override=arm_scaffold_ovr.get(name),
                    lr_override=arm_lr_ovr.get(name),
                    frozen_actor_model=frozen_actor_model,
                    frozen_actor_ckpt_path=frozen_actor_path,
                    delta_das_net=delta_das_net,
                    delta_das_ckpt_path=delta_das_path,
                )
            )
        preloaded_init.clear()
        preloaded_pool = None
        anchor_pack = None

        # Warm up MPS shaders once
        with torch.inference_mode():
            dummy_r = np.zeros((256, tp.BOARD_ROWS), dtype=np.uint16)
            dummy_l = np.zeros(256, dtype=np.int32)
            dummy_lv = np.full(256, args.start_level, dtype=np.int32)
            dummy_p = np.zeros(256, dtype=np.uint8)
            dummy_d = np.full(256, tp.DAS_MAX_CHARGE, dtype=np.uint8) if arms[0].model_use_das else None
            _ = tp.infer_values(
                arms[0].model, fe, dummy_r, dummy_p, dummy_l, dummy_lv, args.max_lines, device, 256,
                False, value_mode=args.value_mode, rem_horizon=arms[0].rem_horizon,
                stationary=bool(args.stationary), das_u8=dummy_d,
            )
            if device.type == "mps":
                torch.mps.synchronize()

        scaf_str = (
            ",".join(f"{a.name}:{a.scaffold_opt_steps:,}" for a in arms)
            if arm_scaffold_ovr
            else f"{args.scaffold_opt_steps:,}"
        )
        print(
            f"[multi_arm] suite={args.suite_name} arms={[f'{n}:c{w}' for n, w in arm_specs]} "
            f"device={device} prec=fp32 "
            f"model=conv_row_{args.model_size} params={tp.count_params(arms[0].model):,} "
            f"val={args.value_mode} search={args.search_mode}"
            + (
                f"(k1={args.rt18_ply2_k1},{args.rt18_ply2_mode}"
                + (
                    f",sib_k={args.rt18_sib_k_pad}"
                    if (args.diff_weight > 0.0 or args.sib_v7_weight > 0.0 or args.sib_piece_diff_weight > 0.0)
                    else ""
                )
                + ")"
                if (tp.is_rt18_input_speed(args.input_speed) and args.search_mode == "full_2ply")
                else ""
            )
            + f" speed={args.input_speed} "
            f"level={args.start_level}({'fixed' if args.fixed_level else 'prog'},base={args.base_lines}) "
            f"{'stationary(uncapped)' if args.stationary else f'max_lines={args.max_lines} rem_h={arms[0].rem_horizon}'} "
            f"hl=[{arms[0].model.head.v_min:.2f}, {arms[0].model.head.v_max:.2f}]x{args.num_bins} "
            f"scaffold={scaf_str} max_opt={args.max_opt_steps:,}"
            + (f" p2_seed={args.phase2_seed_frac:.2f}@H<={args.seed_max_h}" if args.phase2_seed_frac > 0.0 else "")
            + (f" well_range={args.seed_well_range}" if args.seed_well_range.strip() else "")
            + (f" seam={seam_eval.ckpt_path.parent.name}/{seam_eval.ckpt_path.name}" if seam_eval is not None else "")
            + (f" pool={arms[0].start_pool_size:,}@{args.start_pool_frac:.2f}" if args.start_pool_frac > 0.0 else "")
            + (
                f" burst={args.burst_game_frac:.2f}(c{args.burst_clean_frac:.2f}/h{args.burst_height_frac:.2f},max={arms[0].burst_tracker.max_start})"
                if args.burst_game_frac > 0.0
                else ""
            )
            + (f" dead_c={args.dead_cand_max_per_tick}/tk" if args.dead_cand_max_per_tick > 0 else "")
            + (" reset_head" if bool(getattr(args, "reset_value_head", False)) else "")
            + (" freeze_trunk" if bool(getattr(args, "freeze_trunk", False)) else "")
            + (f" actor={frozen_actor_path.parent.name}/{frozen_actor_path.name}" if frozen_actor_path is not None else "")
            + (
                " bands("
                + ",".join(
                    f"{n}={f:.2f}@L{max(0, args.max_lines - ENDGAME_BAND_LINES)}+"
                    if n == "endgame"
                    else f"{n}={f:.2f}"
                    for n, f in parse_replay_bands_spec(str(args.replay_bands)).items()
                )
                + ")"
                if str(args.replay_bands).strip()
                else ""
            )
            + (f" ret_w={args.ret_weight}" if args.ret_weight != 1.0 else "")
            + (
                f" sib(dec={args.diff_batch_dec},cap={args.sib_replay_capacity})"
                + (f" diff_w={args.diff_weight}" if args.diff_weight > 0.0 else "")
                + (f" sib_v7={args.sib_v7_weight}" if args.sib_v7_weight > 0.0 else "")
                + (f" sib_pdiff={args.sib_piece_diff_weight}" if args.sib_piece_diff_weight > 0.0 else "")
                if (args.diff_weight > 0.0 or args.sib_v7_weight > 0.0 or args.sib_piece_diff_weight > 0.0)
                else ""
            )
            + (
                f" dead_w={args.dead_weight}(b={args.dead_batch},"
                + (
                    f"mcts={args.mcts_dead_max_per_tick}/tk"
                    if args.search_mode == "mcts"
                    else f"p2={args.ply2_dead_max_per_tick}/tk"
                )
                + ")"
                if args.dead_weight > 0.0
                else ""
            )
            + (
                f" mcts(s={args.mcts_sims},k={args.mcts_k_root},c={args.mcts_c_puct},t={args.mcts_prior_temp})"
                if args.search_mode == "mcts"
                else ""
            )
            + (
                " actor_fp16(frozen)"
                if (bool(getattr(args, "actor_fp16_trunk", False)) and frozen_actor_path is not None)
                else (" actor_fp16(ema-live)" if bool(getattr(args, "actor_fp16_trunk", False)) else "")
            )
            + (
                " "
                + d2.format_anchor_log(
                    Path(args.anchor_npz).name,
                    args.anchor_weight,
                    args.anchor_batch,
                    bool(getattr(args, "anchor_dead_only", False)),
                    arms[0].anchor_data,
                )
                if str(getattr(args, "anchor_npz", "")).strip()
                else ""
            )
            + (" cross_regime=True" if args.allow_cross_regime_init else "")
            + (f" wall_cap={args.max_wall_sec / 60.0:.1f}m" if args.max_wall_sec > 0.0 else ""),
            flush=True,
        )

        # Initial step-0 baseline (never eligible for best.pt)
        init_recs: list[dict[str, Any]] = []
        for arm in arms:
            if stop_signum != 0:
                break
            rec0 = arm.evaluate_and_checkpoint(
                "init", time.time() - t_start, args.eval_games, args.eval_seed,
                save_best=False, stop_check=lambda: stop_signum != 0,
            )
            if rec0 is None:
                break
            init_recs.append(rec0)
        if stop_signum == 0 and len(init_recs) == len(arms):
            if device.type == "mps":
                torch.mps.empty_cache()
            print_leaderboard("init", time.time() - t_start, init_recs, stationary=bool(args.stationary))
            with lb_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps({"tag": "init", "wall_sec": round(time.time() - t_start, 1), "arms": init_recs})
                    + "\n"
                )

        milestones_set = set(range(args.eval_every_opt, args.max_opt_steps + 1, args.eval_every_opt))
        for arm in arms:
            if arm.scaffold_opt_steps > 0:
                milestones_set.add(arm.scaffold_opt_steps)
        milestones_set.add(args.max_opt_steps)
        milestones = sorted(milestones_set)

        wall_capped = False
        max_opt_skew = 64
        for target_opt in milestones:
            if stop_signum != 0:
                break
            # Check soft wall cap BEFORE starting a new milestone so post-eval overrun never
            # triggers a redundant tick + duplicate evaluation.
            if args.max_wall_sec > 0.0 and (time.time() - t_start) >= args.max_wall_sec:
                wall_capped = True
                print(
                    f"[wall_cap] Reached {args.max_wall_sec / 60.0:.1f}m soft wall cap at milestone boundary "
                    f"(opt={arms[0].opt_steps:,}); stopping cleanly.",
                    flush=True,
                )
                break

            while (stop_signum == 0) and any(arm.opt_steps < target_opt for arm in arms):
                min_opt = min(a.opt_steps for a in arms)
                for arm in arms:
                    if stop_signum != 0:
                        break
                    if arm.opt_steps < target_opt and arm.opt_steps <= min_opt + max_opt_skew:
                        total_boards += arm.step_tick(target_opt)

                if args.max_wall_sec > 0.0 and (time.time() - t_start) >= args.max_wall_sec:
                    wall_capped = True
                    sync_opt = min(target_opt, max(a.opt_steps for a in arms))
                    while (stop_signum == 0) and any(arm.opt_steps < sync_opt for arm in arms):
                        for arm in arms:
                            if stop_signum != 0:
                                break
                            if arm.opt_steps < sync_opt:
                                total_boards += arm.step_tick(sync_opt)
                        _maybe_heartbeat("wall_sync")
                    if stop_signum == 0:
                        print(
                            f"[wall_cap] Reached {args.max_wall_sec / 60.0:.1f}m soft wall cap; "
                            f"synced all arms to opt={sync_opt:,}",
                            flush=True,
                        )
                    break

                _maybe_heartbeat("progress")

            if stop_signum != 0:
                break

            tag = f"wall_opt{arms[0].opt_steps}" if wall_capped else f"opt{target_opt}"
            recs: list[dict[str, Any]] = []
            for arm in arms:
                if stop_signum != 0:
                    break
                rec = arm.evaluate_and_checkpoint(
                    tag, time.time() - t_start, args.eval_games, args.eval_seed,
                    stop_check=lambda: stop_signum != 0,
                )
                if rec is None:
                    break
                recs.append(rec)
            if stop_signum != 0 or len(recs) != len(arms):
                break
            if device.type == "mps":
                torch.mps.empty_cache()
            print_leaderboard(tag, time.time() - t_start, recs, stationary=bool(args.stationary))
            with lb_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps({"tag": tag, "wall_sec": round(time.time() - t_start, 1), "arms": recs})
                    + "\n"
                )
            if wall_capped:
                break

        if stop_signum != 0:
            print(
                f"[multi_arm] Interrupted (signal {stop_signum}) — saving latest.pt for all arms...",
                flush=True,
            )
            for arm in arms:
                arm.save_latest_only()
        elif not args.skip_final_shootout:
            # Final milestone already persisted latest.pt/best*.pt with full eval metadata;
            # never overwrite latest.pt if interrupted during the final shootout.
            run_final_paired_shootout(arms, args, suite_dir, stop_check=lambda: stop_signum != 0)
    finally:
        for arm in arms:
            try:
                if arm.low_das_buf is not None and arm.save_low_das_path is not None and arm.low_das_buf.size > 0:
                    arm.low_das_buf.save_npz(arm.save_low_das_path)
                    print(
                        f"[low_das] arm={arm.name} saved {arm.low_das_buf.size:,} boards "
                        f"(total_seen={arm.low_das_buf.total_added:,}) -> {arm.save_low_das_path}",
                        flush=True,
                    )
            finally:
                arm.close()

    if stop_signum != 0:
        raise SystemExit(128 + stop_signum)
    print(f"[multi_arm] Done in {(time.time() - t_start) / 60.0:.1f}m -> {suite_dir}", flush=True)


if __name__ == "__main__":
    main()
