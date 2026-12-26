#!/usr/bin/env python3
"""Lockstep simultaneous multi-arm Option A shootout on Apple Silicon MPS.

Runs K completely isolated arms (independent models, EMA models, optimizers, replay buffers,
and C++ self-play environments) in single-process round-robin lockstep so:
  - Zero multi-process MPS contention (full peak GPU utilization).
  - Exact equal-compute comparisons at identical optimizer step milestones.
  - Phase 1 (opt_steps < scaffold_opt_steps): targeted 0-hole starting well + temporary
    off-target Tetris discount so each arm cleanly establishes its assigned basin.
  - Phase 2 (opt_steps >= scaffold_opt_steps): scaffold turned 100% OFF (pure empty-board
    L = 0 starts, 1.0x raw NES score on every column, replay & in-flight episodes flushed,
    warmup gate until balanced episodes finish), with cosine LR decay down to lr_min.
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
import train_pilot as tp  # noqa: E402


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


def parse_init_ckpts_spec(spec: str, valid_arm_names: set[str]) -> dict[str, Path]:
    """Parses e.g. 'c0:/path/to/c0.pt,c9:/path/to/c9.pt' into {arm_name: Path}.

    When non-empty, requires full coverage of all arms so an arm is never silently left cold.
    """
    out: dict[str, Path] = {}
    raw = spec.strip()
    if not raw:
        return out
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"--init-ckpts cannot be punctuation-only: {spec!r}")
    for part in parts:
        if ":" not in part:
            raise ValueError(f"--init-ckpts entries must be arm:path, got {part!r}")
        name, path_s = part.split(":", 1)
        name = name.strip()
        if name not in valid_arm_names:
            raise ValueError(f"--init-ckpts unknown arm {name!r} (valid: {sorted(valid_arm_names)})")
        if name in out:
            raise ValueError(f"--init-ckpts duplicate arm {name!r}")
        p = Path(path_s.strip()).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--init-ckpts file not found for arm {name!r}: {p}")
        out[name] = p
    missing = sorted(valid_arm_names - set(out.keys()))
    if missing:
        raise ValueError(
            f"--init-ckpts must cover all arms when specified (missing: {missing})"
        )
    return out


def validate_init_ckpt_payload(
    arm_name: str,
    target_well: int,
    ckpt_path: Path,
    ckpt: dict[str, Any],
    args: argparse.Namespace,
) -> str:
    """Validates an init checkpoint against target run config and returns weight dict key."""
    ckpt_vm = str(ckpt.get("value_mode", "prev_piece"))
    checks = [
        ("model_size", args.model_size, ckpt.get("model_size")),
        ("value_mode", args.value_mode, ckpt_vm),
        ("max_lines", args.max_lines, ckpt.get("max_lines")),
        ("start_level", args.start_level, ckpt.get("start_level")),
        ("fixed_level", bool(args.fixed_level), bool(ckpt.get("fixed_level", False))),
        ("num_bins", args.num_bins, ckpt.get("num_bins")),
    ]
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
        value_mode=args.value_mode,
    )
    if "v_min" in ckpt and abs(float(ckpt["v_min"]) - exp_vmin) > 1e-4:
        raise ValueError(f"[{arm_name}] Init checkpoint v_min={ckpt['v_min']} != {exp_vmin}")
    if "v_max" in ckpt and abs(float(ckpt["v_max"]) - exp_vmax) > 1e-4:
        raise ValueError(f"[{arm_name}] Init checkpoint v_max={ckpt['v_max']} != {exp_vmax}")
    if "ema_state_dict" in ckpt:
        return "ema_state_dict"
    if "state_dict" in ckpt:
        return "state_dict"
    raise ValueError(f"[{arm_name}] Init checkpoint {ckpt_path} lacks ema_state_dict and state_dict")


def check_no_init_overwrite_collision(
    suite_dir: Path, init_ckpts: dict[str, Path], overwrite: bool
) -> None:
    if not overwrite or not init_ckpts:
        return
    resolved_suite = suite_dir.resolve()
    for name, p in init_ckpts.items():
        rp = p.resolve()
        if rp == resolved_suite or resolved_suite in rp.parents:
            raise ValueError(
                f"Refusing --overwrite: --init-ckpts for arm {name!r} ({rp}) lies inside "
                f"target suite_dir {resolved_suite}"
            )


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
    ) -> None:
        self.name = name
        self.target_well = target_well
        self.arm_index = arm_index
        self.args = args
        self.lib = lib
        self.fe = fe
        self.device = device
        self.score_unit = tp.score_unit_for_level(args.start_level)
        self.use_bf16 = bool(args.bf16)
        self.init_ckpt_path = init_ckpt_path

        self.run_dir = suite_dir / name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"

        # Deterministic per-arm seed gives each arm independent initialization and training RNG.
        arm_seed = int(args.seed) + arm_index * 100003
        self.arm_seed = arm_seed
        torch.manual_seed(arm_seed)
        self.np_rng = np.random.default_rng(arm_seed)

        self.model = tp.build_tabula_rasa_model(
            args.model_size,
            args.max_lines,
            args.num_bins,
            start_level=args.start_level,
            fixed_level=args.fixed_level,
            value_mode=args.value_mode,
        ).to(device)
        if init_ckpt_path is not None:
            self._load_init_weights(init_ckpt_path, preloaded=init_ckpt_data)
        self.ema_model = copy.deepcopy(self.model).to(device)
        self.ema_model.eval()
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )

        self.in_phase2 = args.scaffold_opt_steps <= 0
        init_seed_frac = 0.0 if self.in_phase2 else args.phase1_seed_frac
        init_tw = -1 if self.in_phase2 else target_well
        init_mult = 1.0 if (self.in_phase2 or target_well < 0) else args.off_target_tet_mult

        self.env = tp.CppBatchEnv(
            lib,
            args.num_games,
            args.max_lines,
            args.max_pieces,
            seed_frac=init_seed_frac,
            seed=arm_seed,
            start_level=args.start_level,
            fixed_level=args.fixed_level,
            seed_max_h=args.seed_max_h,
            target_well=init_tw,
            off_target_tet_mult=init_mult,
        )
        self.replay = tp.ReplayBuffer(args.replay_capacity)
        self.pending = tp.PendingEpisodeQueue()
        self.base_temp_mults = tp.make_temp_schedule(args.num_games, args.temp_profile)

        self.ep_rows = np.empty((args.num_games, args.max_pieces, tp.BOARD_ROWS), dtype=np.uint16)
        self.ep_piece = np.empty((args.num_games, args.max_pieces), dtype=np.uint8)
        self.ep_lines = np.empty((args.num_games, args.max_pieces), dtype=np.int32)
        self.ep_level = np.empty((args.num_games, args.max_pieces), dtype=np.int32)
        self.ep_reward = np.empty((args.num_games, args.max_pieces), dtype=np.float32)
        self.ep_terminal = np.empty((args.num_games, args.max_pieces), dtype=np.uint8)
        self.ep_regret = np.empty((args.num_games, args.max_pieces), dtype=np.float32)
        self.ep_len = np.zeros(args.num_games, dtype=np.int32)
        self.game_indices = np.arange(args.num_games, dtype=np.int32)

        self.opt_steps = 0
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
        self.max_train_budget = max(
            32.0 * float(args.batch_size),
            4.0 * args.replay_ratio * float(args.ema_flush_min),
            args.replay_ratio * float(args.num_games) * max(64.0, 2.5 * float(args.max_lines)),
        )
        self.phase2_slot_done = np.zeros(args.num_games, dtype=np.bool_)
        self.phase2_warmup_slots = (
            max(1, int(math.ceil(0.90 * args.num_games)))
            if (args.scaffold_opt_steps > 0 or init_ckpt_path is not None)
            else 0
        )
        self.loss_sum = 0.0
        self.loss_cnt = 0
        self.best_online_score = -1.0
        self.best_ema_score = -1.0

        cfg = {
            "arm_name": name,
            "target_well": target_well,
            "arm_seed": arm_seed,
            "init_ckpt_path": str(init_ckpt_path) if init_ckpt_path is not None else "",
            "effective_phase1_tet_mult": init_mult,
            "score_unit": self.score_unit,
            "v_min": float(self.model.head.v_min),
            "v_max": float(self.model.head.v_max),
            **vars(args),
        }
        tp.atomic_json_save(cfg, self.run_dir / "config.json")

    def _load_init_weights(self, ckpt_path: Path, preloaded: dict[str, Any] | None = None) -> None:
        ckpt = preloaded if preloaded is not None else torch.load(ckpt_path, map_location="cpu", weights_only=False)
        use_ema_key = validate_init_ckpt_payload(self.name, self.target_well, ckpt_path, ckpt, self.args)
        self.model.load_state_dict(ckpt[use_ema_key])
        print(
            f"[init_ckpt] arm={self.name} loaded {use_ema_key} from {ckpt_path} "
            f"(ckpt_opt={ckpt.get('opt_steps', 0)}, value_mode={ckpt.get('value_mode', 'prev_piece')})",
            flush=True,
        )

    def close(self) -> None:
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
        self.env.set_scaffold(seed_frac=0.0, target_well=-1, off_target_tet_mult=1.0)
        # Reset in-flight seeded/scaffolded episodes and flush Phase-1 transitions so Phase 2
        # trains strictly on 100% pure unseeded L=0 trajectories with 1.0x raw NES score.
        self.env.reset_all(self.arm_seed + 777777, force_vanilla=True)
        self.ep_len.fill(0)
        self.pending.clear()
        self.replay.clear()
        self.train_budget = 0.0
        print(
            f"[phase2] arm={self.name} entered pure NES-score Phase 2 at opt={self.opt_steps:,} "
            f"(seed_frac=0.0, all wells 1.0x, replay flushed, warmup={self.phase2_warmup_slots}/{self.args.num_games} slots)",
            flush=True,
        )

    def _update_lr(self, next_opt_step: int) -> float:
        lr = cosine_phase2_lr(
            next_opt_step,
            self.args.scaffold_opt_steps,
            self.args.max_opt_steps,
            self.args.lr,
            self.args.lr_min,
        )
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr

    def _replay_ready(self) -> bool:
        if self.replay.size < self.args.min_replay:
            return False
        if self.in_phase2 and int(self.phase2_slot_done.sum()) < self.phase2_warmup_slots:
            return False
        return True

    def step_tick(self, opt_cap: int) -> int:
        """Executes one lockstep self-play tick + any earned replay updates up to opt_cap."""
        if self.opt_steps >= opt_cap:
            return 0
        if (not self.in_phase2) and self.opt_steps >= self.args.scaffold_opt_steps:
            self._enter_phase2()

        total = self.env.expand()
        if total == 0:
            raise RuntimeError(f"[{self.name}] Unexpected 0 candidates with auto_reset=True")
        if np.any(self.env.offsets[1:] <= self.env.offsets[:-1]):
            raise RuntimeError(f"[{self.name}] Active self-play game produced 0 legal candidates")

        q_vals, n_eval, n_trig, n_act = tp.compute_search_q_values(
            self.env,
            total,
            self.model,
            self.fe,
            self.args.max_lines,
            self.device,
            self.args.max_infer_batch,
            self.use_bf16,
            score_unit=self.score_unit,
            value_mode=self.args.value_mode,
            search_mode=self.args.search_mode,
            ply2_top_k=self.args.ply2_top_k,
            ply2_gap_thresh=self.args.ply2_gap_thresh,
            ply2_min_height=self.args.ply2_min_height,
            ply2_on_holes=bool(self.args.ply2_on_holes),
        )
        self.sp_boards += n_eval
        self.ply2_trig_sum += n_trig
        self.ply2_act_sum += n_act
        t_scale = phase2_temp_scale(
            self.opt_steps,
            self.args.scaffold_opt_steps,
            self.args.max_opt_steps,
            self.args.late_temp_scale,
        )
        cur_temps = self.base_temp_mults if t_scale >= 1.0 else (self.base_temp_mults * np.float32(t_scale))
        chosen, regret = self.env.select_boltzmann(
            q_vals,
            cur_temps,
            self.args.min_tau,
            self.args.max_tau,
            top_k=self.args.boltz_top_k,
        )

        g_cand_idx = self.env.offsets[:-1] + chosen
        self.ep_rows[self.game_indices, self.ep_len] = self.env.rows[g_cand_idx]
        self.ep_piece[self.game_indices, self.ep_len] = self.env.piece[g_cand_idx]
        self.ep_lines[self.game_indices, self.ep_len] = self.env.lines[g_cand_idx]
        self.ep_level[self.game_indices, self.ep_len] = self.env.level[g_cand_idx]
        self.ep_reward[self.game_indices, self.ep_len] = self.env.reward[g_cand_idx] * np.float32(
            1.0 / self.score_unit
        )
        self.ep_terminal[self.game_indices, self.ep_len] = self.env.terminal[g_cand_idx]
        self.ep_regret[self.game_indices, self.ep_len] = regret
        self.ep_len += 1

        n_done = self.env.step(chosen, auto_reset=True)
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
                    )
                self.ep_len[g] = 0
                self.sp_games += 1
                if self.in_phase2:
                    self.phase2_games_done += 1
                    self.phase2_slot_done[g] = True

            if self.pending.total_steps >= self.args.ema_flush_min:
                added = self.pending.flush_to_replay(
                    self.ema_model,
                    self.fe,
                    self.replay,
                    self.args.max_lines,
                    self.args.td_lambda,
                    self.args.regret_scale,
                    self.device,
                    self.args.max_infer_batch,
                    self.use_bf16,
                    value_mode=self.args.value_mode,
                )
                self.sp_transitions += added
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
                step_loss = tp.train_step(
                    self.model,
                    self.fe,
                    self.optimizer,
                    batch,
                    self.args.max_lines,
                    self.device,
                    self.use_bf16,
                    self.args.grad_clip,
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
                    cold_start_ramp=(self.init_ckpt_path is None),
                )
                self.train_budget -= float(self.args.batch_size)

                if (not self.in_phase2) and self.opt_steps >= self.args.scaffold_opt_steps:
                    self._enter_phase2()
                    break

        return n_eval

    def _base_meta(self) -> dict[str, Any]:
        return {
            "arm_name": self.name,
            "target_well": self.target_well,
            "phase": 2 if self.is_phase2_trained else 1,
            "phase2_opt_steps": self.phase2_opt_steps,
            "model_size": self.args.model_size,
            "value_mode": self.args.value_mode,
            "search_mode": self.args.search_mode,
            "max_lines": self.args.max_lines,
            "start_level": self.args.start_level,
            "fixed_level": self.args.fixed_level,
            "num_bins": self.args.num_bins,
            "v_min": float(self.model.head.v_min),
            "v_max": float(self.model.head.v_max),
            "opt_steps": self.opt_steps,
            "sp_games": self.sp_games,
            "sp_transitions": self.sp_transitions,
            "sp_boards": self.sp_boards,
            "best_online_score": self.best_online_score,
            "best_ema_score": self.best_ema_score,
        }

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
            self.model,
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
            score_unit=self.score_unit,
            value_mode=self.args.value_mode,
            search_mode=self.args.eval_search_mode,
            ply2_top_k=self.args.ply2_top_k,
            ply2_gap_thresh=self.args.ply2_gap_thresh,
            ply2_min_height=self.args.ply2_min_height,
            ply2_on_holes=bool(self.args.ply2_on_holes),
            stop_check=stop_check,
        )
        if ev_on is None:
            return None
        # At opt_steps == 0, ema_model is an exact copy of model.
        if self.opt_steps == 0:
            ev_ema = copy.deepcopy(ev_on)
        else:
            ev_ema = tp.run_greedy_eval(
                self.lib,
                self.ema_model,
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
                score_unit=self.score_unit,
                value_mode=self.args.value_mode,
                search_mode=self.args.eval_search_mode,
                ply2_top_k=self.args.ply2_top_k,
                ply2_gap_thresh=self.args.ply2_gap_thresh,
                ply2_min_height=self.args.ply2_min_height,
                ply2_on_holes=bool(self.args.ply2_on_holes),
                stop_check=stop_check,
            )
            if ev_ema is None:
                return None

        mean_loss = (self.loss_sum / self.loss_cnt) if self.loss_cnt > 0 else 0.0
        self.loss_sum = 0.0
        self.loss_cnt = 0

        # When Phase 2 exists (scaffold_opt_steps < max_opt_steps), only pure-NES Phase-2
        # checkpoints (and strictly trained opt_steps > 0) are eligible for best.pt / best_ema.pt.
        eligible_for_best = save_best and (self.opt_steps > 0) and (
            self.is_phase2_trained or self.args.scaffold_opt_steps >= self.args.max_opt_steps
        )
        is_best_on = eligible_for_best and (ev_on["mean_score"] > self.best_online_score)
        if is_best_on:
            self.best_online_score = ev_on["mean_score"]
        is_best_ema = eligible_for_best and (ev_ema["mean_score"] > self.best_ema_score)
        if is_best_ema:
            self.best_ema_score = ev_ema["mean_score"]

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
            "mean_loss": round(mean_loss, 4),
            "lr": self.optimizer.param_groups[0]["lr"],
            "online": ev_on,
            "ema": ev_ema,
        }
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


def print_leaderboard(tag: str, wall_sec: float, recs: list[dict[str, Any]]) -> None:
    print(f"\n=== {len(recs)}-Arm Leaderboard [{tag}] t={wall_sec / 60.0:.1f}m ===", flush=True)
    print(
        f"{'Arm':<6} {'Ph':>2} {'Opt':>6} {'Games':>7} {'OnlineMean':>10} {'EmaMean':>10} "
        f"{'EmaMed':>9} {'Surv%':>6} {'TRT%':>5} {'TetWell':<18} {'CleanWellCnt':>12}",
        flush=True,
    )
    for r in recs:
        on = r["online"]
        em = r["ema"]
        tw = top_well_str(em["tetris_well_hist"], r["target_well"])
        cw = sum(em["clean_well_hist"])
        print(
            f"{r['arm']:<6} {r['phase']:>2} {r['opt_steps']:>6,} {r['sp_games']:>7,} "
            f"{on['mean_score']:>10,.0f} {em['mean_score']:>10,.0f} {em['median_score']:>9,.0f} "
            f"{em['surv_pct']:>5.1f}% {em['trt_pct']:>4.1f}% {tw:<18} {cw:>12,}",
            flush=True,
        )
    print("", flush=True)


def _build_paired_summary(
    results: list[dict[str, Any]], score_vecs: dict[str, np.ndarray], header: str
) -> dict[str, Any]:
    results = sorted(results, key=lambda x: -x["mean_score"])
    leader = results[0]["arm"]
    leader_vec = score_vecs[leader]

    print(f"\n=== {header} ===", flush=True)
    print(
        f"{'Rank':<4} {'Arm':<6} {'Ckpt (Ph/Opt)':<21} {'Mean ± SE':>17} {'Median':>9} {'Max':>8} "
        f"{'Surv%':>6} {'TRT%':>5} {'vs Leader (paired)':>20} {'TetWell':<18}",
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
        print(
            f"#{rank:<3} {r['arm']:<6} {ckpt_tag:<21} "
            f"{r['mean_score']:>8,.0f} ± {r['se_score']:<6,.0f} {r['median_score']:>9,.0f} "
            f"{r['max_score']:>8,.0f} {r['surv_pct']:>5.1f}% {r['trt_pct']:>4.1f}% "
            f"{vs_str:>20} {tw:<18}",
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
            value_mode=args.value_mode,
        ).to(arm.device)
        eval_model.load_state_dict(ckpt["ema_state_dict"] if use_ema else ckpt["state_dict"])
        eval_model.eval()
        ev = tp.run_greedy_eval(
            arm.lib,
            eval_model,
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
            score_unit=arm.score_unit,
            return_per_game_scores=True,
            value_mode=args.value_mode,
            search_mode=args.final_eval_search_mode,
            ply2_top_k=args.ply2_top_k,
            ply2_gap_thresh=args.ply2_gap_thresh,
            ply2_min_height=args.ply2_min_height,
            ply2_on_holes=bool(args.ply2_on_holes),
            stop_check=stop_check,
        )
        del eval_model
        if arm.device.type == "mps":
            torch.mps.empty_cache()
        if ev is None:
            return None
        per_game = ev.pop("per_game_scores")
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

    best_summary = _build_paired_summary(
        results,
        score_vecs,
        f"Final Held-Out Paired Shootout ({args.final_eval_games} games, "
        f"seed={args.final_eval_seed}, search={args.final_eval_search_mode})",
    )
    latest_summary = _build_paired_summary(
        latest_results,
        latest_vecs,
        f"Zero-Selection-Bias Paired Shootout: latest.pt EMA ({args.final_eval_games} games, "
        f"seed={args.final_eval_seed}, search={args.final_eval_search_mode})",
    )
    out = {
        "provenance": {
            "final_eval_games": int(args.final_eval_games),
            "final_eval_seed": int(args.final_eval_seed),
            "final_eval_search_mode": args.final_eval_search_mode,
            "value_mode": args.value_mode,
            "ply2_top_k": int(args.ply2_top_k),
            "ply2_gap_thresh": float(args.ply2_gap_thresh),
            "ply2_min_height": int(args.ply2_min_height),
            "ply2_on_holes": bool(args.ply2_on_holes),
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
    p.add_argument("--model-size", choices=list(tp.VALID_MODEL_SIZES), default="s")
    p.add_argument("--value-mode", choices=list(tp.VALID_VALUE_MODES), default="prev_piece")
    p.add_argument("--init-ckpts", default="", help="Optional per-arm init checkpoints: c0:/path,c9:/path")
    p.add_argument("--search-mode", choices=list(tp.VALID_SEARCH_MODES), default="1ply")
    p.add_argument("--eval-search-mode", choices=list(tp.VALID_SEARCH_MODES), default="1ply")
    p.add_argument("--final-eval-search-mode", choices=list(tp.VALID_SEARCH_MODES), default="1ply")
    p.add_argument("--ply2-top-k", type=int, default=4)
    p.add_argument("--ply2-gap-thresh", type=float, default=0.30)
    p.add_argument("--ply2-min-height", type=int, default=8)
    holes_grp = p.add_mutually_exclusive_group()
    holes_grp.add_argument("--ply2-on-holes", dest="ply2_on_holes", action="store_true", default=True)
    holes_grp.add_argument("--no-ply2-on-holes", dest="ply2_on_holes", action="store_false")
    p.add_argument("--skip-final-shootout", action="store_true", help="Skip final paired shootout after training")
    p.add_argument("--start-level", type=int, default=19)
    lvl_grp = p.add_mutually_exclusive_group()
    lvl_grp.add_argument("--fixed-level", dest="fixed_level", action="store_true", default=True)
    lvl_grp.add_argument("--no-fixed-level", dest="fixed_level", action="store_false")
    p.add_argument("--max-lines", type=int, default=30)
    p.add_argument("--max-pieces", type=int, default=600)
    p.add_argument("--eval-max-pieces", type=int, default=400)
    p.add_argument("--num-bins", type=int, default=128)
    p.add_argument("--num-games", type=int, default=256)
    p.add_argument("--seed-max-h", type=int, default=5)
    p.add_argument("--phase1-seed-frac", type=float, default=0.50)
    p.add_argument("--off-target-tet-mult", type=float, default=0.35)
    p.add_argument("--scaffold-opt-steps", type=int, default=4000)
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
    p.add_argument("--min-replay", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--replay-ratio", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-infer-batch", type=int, default=8192)
    p.add_argument("--seed", type=int, default=1001)
    p.add_argument("--eval-seed", type=int, default=90000000)
    p.add_argument("--final-eval-seed", type=int, default=91000000)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing suite directory")
    return p


def validate_multi_args(args: argparse.Namespace) -> tuple[list[tuple[str, int]], dict[str, Path]]:
    tp.validate_safe_name(args.suite_name, "--suite-name")
    arm_specs = parse_arms_spec(args.arms)
    init_ckpts = parse_init_ckpts_spec(args.init_ckpts, {n for n, _ in arm_specs})
    for fname in (
        "phase1_seed_frac",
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
        "ply2_gap_thresh",
    ):
        val = getattr(args, fname)
        if not math.isfinite(val):
            raise ValueError(f"--{fname.replace('_', '-')} must be finite, got {val}")
    if args.value_mode not in tp.VALID_VALUE_MODES:
        raise ValueError(f"Invalid --value-mode {args.value_mode!r}")
    for sm_name in ("search_mode", "eval_search_mode", "final_eval_search_mode"):
        sm_val = getattr(args, sm_name)
        if sm_val not in tp.VALID_SEARCH_MODES:
            raise ValueError(f"Invalid --{sm_name.replace('_', '-')} {sm_val!r}")
    if args.temp_profile not in ("diverse", "sharp", "warmstart", "uniform"):
        raise ValueError(f"Invalid --temp-profile {args.temp_profile!r}")
    if not (0.0 < args.late_temp_scale <= 1.0):
        raise ValueError(f"--late-temp-scale must be in (0, 1], got {args.late_temp_scale}")
    if args.max_wall_sec < 0.0:
        raise ValueError(f"--max-wall-sec must be >= 0, got {args.max_wall_sec}")
    any_2ply = any(
        m != "1ply" for m in (args.search_mode, args.eval_search_mode, args.final_eval_search_mode)
    )
    min_k2 = 2 if any_2ply else 1
    if args.ply2_top_k < min_k2 or args.ply2_gap_thresh < 0.0 or args.ply2_min_height < 0:
        raise ValueError(
            f"Invalid ply2 search arguments (ply2_top_k must be >= {min_k2} when 2-ply is enabled)"
        )
    if args.start_level not in (18, 19, 29):
        raise ValueError(f"--start-level must be one of 18, 19, 29, got {args.start_level}")
    if args.max_lines <= 0 or args.max_pieces <= 0 or args.eval_max_pieces <= 0:
        raise ValueError("max_lines, max_pieces, eval_max_pieces must be > 0")
    max_allowed_h = 6 if args.start_level >= 19 else 7
    if not (2 <= args.seed_max_h <= max_allowed_h):
        raise ValueError(
            f"--seed-max-h must be in [2, {max_allowed_h}] for start_level={args.start_level}, "
            f"got {args.seed_max_h}"
        )
    if not (0.0 <= args.phase1_seed_frac <= 1.0):
        raise ValueError("--phase1-seed-frac must be in [0, 1]")
    if not (0.0 <= args.off_target_tet_mult <= 1.0):
        raise ValueError("--off-target-tet-mult must be in [0, 1]")
    if args.scaffold_opt_steps < 0 or args.max_opt_steps <= 0 or args.scaffold_opt_steps > args.max_opt_steps:
        raise ValueError("Require 0 <= scaffold_opt_steps <= max_opt_steps and max_opt_steps > 0")
    if args.eval_every_opt <= 0 or args.eval_games <= 0 or args.final_eval_games <= 0:
        raise ValueError("eval_every_opt, eval_games, final_eval_games must be > 0")
    if args.batch_size <= 0 or args.min_replay < args.batch_size or args.replay_capacity < args.min_replay:
        raise ValueError("Require 0 < batch_size <= min_replay <= replay_capacity")
    if args.replay_ratio <= 0.0:
        raise ValueError(f"--replay-ratio must be > 0, got {args.replay_ratio}")
    if args.lr <= 0.0 or args.lr_min <= 0.0 or args.lr_min > args.lr:
        raise ValueError("Require 0 < lr_min <= lr")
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
    return arm_specs, init_ckpts


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    arm_specs, init_ckpts = validate_multi_args(args)

    suite_dir = (tp.REPO_ROOT / args.out_dir / args.suite_name).resolve()
    # Pre-validate overwrite collision and all init checkpoint metadata BEFORE deleting anything!
    check_no_init_overwrite_collision(suite_dir, init_ckpts, bool(args.overwrite))
    preloaded_init: dict[str, dict[str, Any]] = {}
    for name, tw in arm_specs:
        p_init = init_ckpts.get(name)
        if p_init is not None:
            ck = torch.load(p_init, map_location="cpu", weights_only=False)
            validate_init_ckpt_payload(name, tw, p_init, ck, args)
            preloaded_init[name] = ck

    tp.check_or_clean_run_dir(
        suite_dir, overwrite=bool(args.overwrite), extra_subdirs=[n for n, _ in arm_specs]
    )
    suite_dir.mkdir(parents=True, exist_ok=True)
    lb_path = suite_dir / "leaderboard.jsonl"
    tp.atomic_json_save(vars(args), suite_dir / "suite_config.json")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = tp.load_env_lib()
    fe = tp.BoardFeatureExtractor().to(device)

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
        if args.search_mode != "1ply":
            tot_tr = sum(a.ply2_trig_sum for a in arms)
            tot_ac = max(1, sum(a.ply2_act_sum for a in arms))
            p2_str = f" 2ply={100.0 * tot_tr / tot_ac:.1f}%"
        print(
            f"[{prefix} t={elapsed / 60.0:5.1f}m] opt=[{opts_str}] "
            f"rate={total_boards / max(elapsed, 1e-6):,.0f} boards/s "
            f"({total_opt / max(elapsed / 60.0, 1e-6):.0f} agg_opt/min){p2_str}{mem_str}{clip_str}{tclip_str}",
            flush=True,
        )
        last_hb_t = now

    try:
        for idx, (name, tw) in enumerate(arm_specs):
            arms.append(
                ArmRunner(
                    name, tw, idx, args, lib, fe, device, suite_dir,
                    init_ckpt_path=init_ckpts.get(name), init_ckpt_data=preloaded_init.get(name),
                )
            )
        preloaded_init.clear()

        # Warm up MPS shaders once
        with torch.inference_mode():
            dummy_r = np.zeros((256, tp.BOARD_ROWS), dtype=np.uint16)
            dummy_l = np.zeros(256, dtype=np.int32)
            dummy_lv = np.full(256, args.start_level, dtype=np.int32)
            dummy_p = np.zeros(256, dtype=np.uint8)
            _ = tp.infer_values(
                arms[0].model, fe, dummy_r, dummy_p, dummy_l, dummy_lv, args.max_lines, device, 256,
                bool(args.bf16), value_mode=args.value_mode,
            )
            if device.type == "mps":
                torch.mps.synchronize()

        print(
            f"[multi_arm] suite={args.suite_name} arms={[f'{n}:c{w}' for n, w in arm_specs]} "
            f"device={device} prec={'bf16' if (args.bf16 and device.type == 'mps') else 'fp32'} "
            f"model=conv_row_{args.model_size} params={tp.count_params(arms[0].model):,} "
            f"val={args.value_mode} search={args.search_mode} "
            f"level={args.start_level}({'fixed' if args.fixed_level else 'prog'}) max_lines={args.max_lines} "
            f"hl=[{arms[0].model.head.v_min:.2f}, {arms[0].model.head.v_max:.2f}]x{args.num_bins} "
            f"scaffold={args.scaffold_opt_steps:,} max_opt={args.max_opt_steps:,}"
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
            print_leaderboard("init", time.time() - t_start, init_recs)
            with lb_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps({"tag": "init", "wall_sec": round(time.time() - t_start, 1), "arms": init_recs})
                    + "\n"
                )

        milestones_set = set(range(args.eval_every_opt, args.max_opt_steps + 1, args.eval_every_opt))
        if args.scaffold_opt_steps > 0:
            milestones_set.add(args.scaffold_opt_steps)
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
            print_leaderboard(tag, time.time() - t_start, recs)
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
            arm.close()

    if stop_signum != 0:
        raise SystemExit(128 + stop_signum)
    print(f"[multi_arm] Done in {(time.time() - t_start) / 60.0:.1f}m -> {suite_dir}", flush=True)


if __name__ == "__main__":
    main()
