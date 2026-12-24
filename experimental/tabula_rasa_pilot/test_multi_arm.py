#!/usr/bin/env python3
"""Unit tests for experimental/tabula_rasa_pilot/run_multi_arm.py."""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_multi_arm as ma  # noqa: E402
import train_pilot as tp  # noqa: E402


def test_parse_arms_validation_and_lr_schedule() -> None:
    arms = ma.parse_arms_spec("c0:0,c6:6,c7:7,c9:9")
    assert arms == [("c0", 0), ("c6", 6), ("c7", 7), ("c9", 9)]
    assert ma.parse_arms_spec("free:-1") == [("free", -1)]

    for bad in ("", "c0", "c0:10", "c0:-2", "c0:0,c0:1", "../bad:0", "a/b:0"):
        try:
            ma.parse_arms_spec(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass

    parser = ma.build_arg_parser()
    for bad_cli in (
        ["--replay-ratio", "0"],
        ["--replay-ratio=-1"],
        ["--weight-decay=-1e-4"],
        ["--grad-clip=-1"],
        ["--eval-seed", "9000", "--final-eval-seed", "9000"],
        ["--start-level", "10"],
        ["--start-level", "19", "--seed-max-h", "7"],
        ["--suite-name", "../escape"],
    ):
        try:
            ma.validate_multi_args(parser.parse_args(bad_cli))
            raise AssertionError(f"Expected ValueError for {bad_cli}")
        except ValueError:
            pass

    # Cosine LR schedule: constant in Phase 1, smooth decay over [scaffold+1 .. max_opt]
    assert ma.cosine_phase2_lr(1, 4000, 16000, 3e-4, 3e-5) == 3e-4
    assert ma.cosine_phase2_lr(4000, 4000, 16000, 3e-4, 3e-5) == 3e-4
    mid = ma.cosine_phase2_lr(10000, 4000, 16000, 3e-4, 3e-5)
    assert abs(mid - 0.5 * (3e-4 + 3e-5)) < 1e-9
    end = ma.cosine_phase2_lr(16000, 4000, 16000, 3e-4, 3e-5)
    assert abs(end - 3e-5) < 1e-9


def test_overwrite_protection() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "suite1"
        (d / "c0").mkdir(parents=True)
        (d / "c0" / "best.pt").write_bytes(b"stub")
        try:
            tp.check_or_clean_run_dir(d, overwrite=False, extra_subdirs=["c0"])
            raise AssertionError("Expected FileExistsError")
        except FileExistsError:
            pass
        tp.check_or_clean_run_dir(d, overwrite=True, extra_subdirs=["c0"])
        assert not (d / "c0" / "best.pt").exists()


def test_l19_30l_hlgauss_bounds_and_two_phase_lockstep() -> None:
    v_min, v_max = tp.compute_hlgauss_bounds(30, 128, start_level=19, fixed_level=True)
    # Theoretical max 30L L19 score = 7 Tetrises + 1 Single + 1 Tetris = 192,800 (8.0333 Teq)
    assert v_min <= -0.6 and v_max >= 8.9, (v_min, v_max)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = tp.load_env_lib()
    fe = tp.BoardFeatureExtractor().to(device)

    parser = ma.build_arg_parser()
    with tempfile.TemporaryDirectory() as td:
        args = parser.parse_args(
            [
                "--suite-name",
                "unit_suite",
                "--out-dir",
                td,
                "--arms",
                "c0:0,c9:9",
                "--num-games",
                "16",
                "--min-replay",
                "64",
                "--batch-size",
                "32",
                "--ema-flush-min",
                "64",
                "--scaffold-opt-steps",
                "4",
                "--max-opt-steps",
                "8",
                "--eval-every-opt",
                "4",
                "--eval-games",
                "8",
                "--final-eval-games",
                "16",
            ]
        )
        arm_specs, init_ckpts = ma.validate_multi_args(args)
        assert not init_ckpts
        suite_dir = Path(td) / "unit_suite"
        suite_dir.mkdir(parents=True, exist_ok=True)
        arms = [
            ma.ArmRunner(n, w, i, args, lib, fe, device, suite_dir)
            for i, (n, w) in enumerate(arm_specs)
        ]
        try:
            # Phase 1 -> exact opt=4: boundary eval MUST be phase=1 and MUST NOT create best.pt
            while any(a.opt_steps < 4 for a in arms):
                for a in arms:
                    if a.opt_steps < 4:
                        a.step_tick(4)
            for a in arms:
                assert a.opt_steps == 4
                assert a.in_phase2 and not a.is_phase2_trained
                assert a.replay.size == 0 and a.pending.total_steps == 0
                rec = a.evaluate_and_checkpoint("opt4", 1.0, 8, 90000000)
                assert rec["phase"] == 1 and rec["phase2_opt_steps"] == 0
                assert not (a.run_dir / "best.pt").exists()
                assert not (a.run_dir / "best_ema.pt").exists()

            # Phase 2 -> exact opt=8 (pure NES score, LR reaches lr_min, Phase-2 warmup gate satisfied)
            while any(a.opt_steps < 8 for a in arms):
                for a in arms:
                    if a.opt_steps < 8:
                        a.step_tick(8)
            for a in arms:
                assert a.opt_steps == 8 and a.phase2_opt_steps == 4 and a.is_phase2_trained
                assert int(a.phase2_slot_done.sum()) >= a.phase2_warmup_slots
                assert abs(a.optimizer.param_groups[0]["lr"] - args.lr_min) < 1e-9
                rec2 = a.evaluate_and_checkpoint("opt8", 2.0, 8, 90000000)
                assert rec2["phase"] == 2
                assert (a.run_dir / "best.pt").exists() and (a.run_dir / "best_ema.pt").exists()
                a.save_latest_only()
                ckpt_lat = torch.load(a.run_dir / "latest.pt", map_location="cpu", weights_only=False)
                # Verify optimizer tensors were saved on CPU (not mps:0)
                for st in ckpt_lat["optimizer_state_dict"]["state"].values():
                    for sv in st.values():
                        if isinstance(sv, torch.Tensor):
                            assert sv.device.type == "cpu"

            out = ma.run_final_paired_shootout(arms, args, suite_dir)
            assert out is not None and out["leader"] in ("c0", "c9")
            assert len(out["results"]) == 2
            assert "latest_ema" in out and len(out["latest_ema"]["results"]) == 2
            assert all(r["ckpt_phase"] == 2 for r in out["results"])
            assert "c0" in out["pairwise"] and "c9" in out["pairwise"]["c0"]
            assert math.isfinite(out["paired_vs_leader"]["c0"]["se"])
            assert (suite_dir / "final_shootout.json").exists()
        finally:
            for a in arms:
                a.close()


def test_warmstart_next_piece_init_ckpt_and_selective_2ply() -> None:
    import subprocess
    import bootstrap_warmstart as bw

    # 1) Pre-move-anchored teacher line mapping: monotone +lc pre-cutoff & exact parity across cutoff=70
    cur_l = np.array([0, 0, 3, 3, 69, 69, 70, 99], dtype=np.int32)
    aft_l = np.array([0, 4, 3, 4, 69, 70, 74, 100], dtype=np.int32)
    mapped = bw.map_lines_for_teacher(cur_l, aft_l, 100, 30)
    # cutoff=70: base(0)=(0-70)%4=2 -> 0:2, +4:6; base(3)=1 -> +0:1, +1:2 (no backward wrap!);
    # base(69)=(-1)%4=3 -> +0:3, +1:4; post-cutoff 70->74: 4; 99->100: min(30,29)=29
    assert list(mapped) == [2, 6, 1, 2, 3, 4, 4, 29]

    # 2) Prefix-filtered exact MC returns (hitLineCap, topOut, pieceCap, keep_from_step)
    t_to, ke_to = bw.compute_prefix_filtered_mc_returns(
        np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), hit_line_cap=False, topped_out=True, keep_from_step=1
    )
    assert ke_to == 4 and list(t_to.round(4)) == [1.0, 0.0, 0.0]
    t_cap, ke_cap = bw.compute_prefix_filtered_mc_returns(
        np.array([0.0, 0.5, 1.0], dtype=np.float32), hit_line_cap=True, topped_out=False, keep_from_step=0
    )
    assert ke_cap == 2 and list(t_cap.round(4)) == [1.5, 1.0]
    t_pc, ke_pc = bw.compute_prefix_filtered_mc_returns(
        np.array([0.0, 1.0], dtype=np.float32), hit_line_cap=False, topped_out=False, keep_from_step=0
    )
    assert ke_pc == 0 and t_pc.size == 0

    # 3) Temperature taper schedule & validate_multi_args / validate_warmstart_args guards
    assert ma.phase2_temp_scale(4000, 4000, 16000, 0.4) == 1.0
    assert ma.phase2_temp_scale(10000, 4000, 16000, 0.4) == 1.0
    assert abs(ma.phase2_temp_scale(13000, 4000, 16000, 0.4) - 0.7) < 1e-6
    assert abs(ma.phase2_temp_scale(16000, 4000, 16000, 0.4) - 0.4) < 1e-6

    for bad_cli in [
        ["--search-mode", "selective_2ply", "--ply2-top-k", "1"],
        ["--late-temp-scale", "0.0"],
        ["--late-temp-scale", "1.5"],
        ["--max-wall-sec", "-1"],
        ["--init-ckpts", ","],
    ]:
        try:
            ma.validate_multi_args(ma.build_arg_parser().parse_args(bad_cli))
            raise AssertionError(f"Expected ValueError for {bad_cli}")
        except ValueError:
            pass

    # 4) End-to-end: teacher -> real bootstrap_warmstart.py CLI -> real init_warmstart.pt ->
    #    overwrite-collision guard -> Stage 1/2 ArmRunner + wall_cap + provenance + stop_check
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = tp.load_env_lib()
    fe = tp.BoardFeatureExtractor().to(device)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        t_model = tp.build_tabula_rasa_model("s", 30, 128, start_level=19, fixed_level=True)
        t_ckpt = td_path / "teacher_c0.pt"
        tp.atomic_torch_save(
            {
                "model_size": "s",
                "value_mode": "prev_piece",
                "target_well": 0,
                "max_lines": 30,
                "start_level": 19,
                "fixed_level": True,
                "num_bins": 128,
                "v_min": float(t_model.head.v_min),
                "v_max": float(t_model.head.v_max),
                "ema_state_dict": tp._cpu_state_dict(t_model),
            },
            t_ckpt,
        )

        # validate_warmstart_args rejects NaN / negative seed / bad level
        for bad_ws in [
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--lr", "nan"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--seed", "-1"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--start-level", "15"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--distill-decisions", "-1"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--distill-batch-decisions", "0"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--distill-weight", "-0.1"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--distill-temp-teacher", "0.0"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--distill-temp-teacher", "1e-6"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--distill-temp-student", "0.0"],
        ]:
            try:
                bw.validate_warmstart_args(bw.build_arg_parser().parse_args(bad_ws))
                raise AssertionError(f"Expected ValueError for {bad_ws}")
            except ValueError:
                pass

        # Teacher checkpoint regime & v_max mismatch rejection
        bad_lv_args = bw.build_arg_parser().parse_args(
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--start-level", "18"]
        )
        try:
            bw.load_and_validate_teacher_ckpt(t_ckpt, bad_lv_args)
            raise AssertionError("Expected ValueError on teacher start_level mismatch")
        except ValueError:
            pass

        # Overwrite collision guard must refuse BEFORE deleting anything
        bw_collide = td_path / "collide_suite"
        (bw_collide / "c0").mkdir(parents=True)
        in_dir_ckpt = bw_collide / "c0" / "init_warmstart.pt"
        in_dir_ckpt.write_bytes(b"keep")
        try:
            bw.check_no_input_overwrite_collision(bw_collide, [in_dir_ckpt], overwrite=True)
            raise AssertionError("Expected ValueError on bootstrap overwrite collision")
        except ValueError:
            assert in_dir_ckpt.exists()
        try:
            ma.check_no_init_overwrite_collision(bw_collide, {"c0": in_dir_ckpt}, overwrite=True)
            raise AssertionError("Expected ValueError on run_multi_arm overwrite collision")
        except ValueError:
            assert in_dir_ckpt.exists()
        # check_or_clean_run_dir cleans init_warmstart.pt & warmstart_summary.json under overwrite=True
        (bw_collide / "warmstart_summary.json").write_text("{}", encoding="utf-8")
        tp.check_or_clean_run_dir(bw_collide, overwrite=True, extra_subdirs=["c0"])
        assert not in_dir_ckpt.exists() and not (bw_collide / "warmstart_summary.json").exists()

        # Run actual bootstrap_warmstart.py CLI end-to-end
        cmd_ws = [
            sys.executable,
            str(Path(__file__).resolve().parent / "bootstrap_warmstart.py"),
            "--suite-name", "ws_cli",
            "--out-dir", str(td_path),
            "--teacher-arms", f"c0:0:{t_ckpt}",
            "--target-model-size", "s",
            "--value-mode", "next_piece",
            "--max-lines", "100",
            "--max-pieces", "40",
            "--eval-max-pieces", "30",
            "--num-bins", "160",
            "--num-games", "8",
            "--rollout-games", "16",
            "--explore-max-prefix", "5",
            "--train-steps", "4",
            "--batch-size", "16",
            "--distill-decisions", "64",
            "--distill-batch-decisions", "4",
            "--eval-games", "4",
        ]
        subprocess.run(cmd_ws, check=True)
        init_p = td_path / "ws_cli" / "c0" / "init_warmstart.pt"
        ws_sum_p = td_path / "ws_cli" / "warmstart_summary.json"
        assert init_p.is_file() and ws_sum_p.is_file()
        ws_sum = json.loads(ws_sum_p.read_text(encoding="utf-8"))
        assert ws_sum["arms"][0]["teacher_rollout"]["distill_decisions"] == 64
        assert ws_sum["arms"][0]["train_info"]["distill_decisions_used"] == 64
        assert math.isfinite(float(ws_sum["arms"][0]["train_info"]["kl_end"]))
        assert float(ws_sum["arms"][0]["train_info"]["kl_end"]) >= 0.0

        # Direct synthetic Q-KL unit test for BOTH next_piece & prev_piece modes with mixed
        # non-terminal + hit_cap=1 + dead_spawn candidates verifying KL drop & non-zero gradients
        syn_rows = np.zeros((32, 20), dtype=np.uint16)
        syn_rows[:, 19] = 0x3FE  # clean c9 row
        syn_ds = {
            "rows": syn_rows,
            "piece": np.zeros(32, dtype=np.uint8),
            "lines": np.full(32, 10, dtype=np.int32),
            "level": np.full(32, 19, dtype=np.int32),
            "target": np.full(32, 5.0, dtype=np.float32),
        }
        d_rows = np.zeros((4, 20), dtype=np.uint16)
        d_rows[0, 19] = 0x3FE  # good move
        d_rows[1, 15:] = 0x155  # ugly hole move
        syn_distill = {
            "offsets": np.array([0, 4], dtype=np.int32),
            "prev_piece": np.array([0], dtype=np.uint8),
            "rows": d_rows,
            "lines": np.array([10, 10, 100, 10], dtype=np.int32),
            "level": np.full(4, 19, dtype=np.int32),
            "reward_teq": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            "terminal": np.array([0, 0, 1, 1], dtype=np.uint8),
            "hit_cap": np.array([0, 0, 1, 0], dtype=np.uint8),
            "q_teacher": np.array([6.0, 1.0, 1.0, tp.DEAD_SPAWN_TIEBREAK], dtype=np.float32),
        }
        for vmode in ("next_piece", "prev_piece"):
            syn_args = bw.build_arg_parser().parse_args(
                [
                    "--teacher-arms", f"c0:0:{t_ckpt}",
                    "--target-model-size", "s",
                    "--value-mode", vmode,
                    "--max-lines", "100",
                    "--num-bins", "160",
                    "--train-steps", "12",
                    "--batch-size", "16",
                    "--distill-decisions", "1",
                    "--distill-batch-decisions", "1",
                    "--distill-weight", "2.0",
                    "--lr", "1e-3",
                    "--lr-min", "1e-3",
                ]
            )
            res_syn = bw.train_student_from_mc(syn_ds, syn_args, device, 77, distill_data=syn_distill)
            assert res_syn is not None
            m_syn, _, info_syn = res_syn
            assert math.isfinite(info_syn["kl_end"]) and info_syn["kl_end"] < info_syn["kl_start"]
            del m_syn

        # Partial --init-ckpts (missing c9) must fail loudly
        try:
            ma.validate_multi_args(
                ma.build_arg_parser().parse_args(
                    ["--arms", "c0:0,c9:9", "--init-ckpts", f"c0:{init_p}"]
                )
            )
            raise AssertionError("Expected ValueError on partial --init-ckpts")
        except ValueError:
            pass

        # Target-well swap detection (loading c0 init checkpoint into c9 arm)
        swap_args = ma.build_arg_parser().parse_args(
            [
                "--suite-name", "s_swap",
                "--out-dir", str(td_path),
                "--arms", "c9:9",
                "--model-size", "s",
                "--value-mode", "next_piece",
                "--init-ckpts", f"c9:{init_p}",
                "--max-lines", "100",
                "--num-bins", "160",
            ]
        )
        _, swap_init = ma.validate_multi_args(swap_args)
        try:
            ma.ArmRunner("c9", 9, 0, swap_args, lib, fe, device, td_path / "s_swap", init_ckpt_path=swap_init["c9"])
            raise AssertionError("Expected ValueError on swapped target_well")
        except ValueError:
            pass

        # Load real init_warmstart.pt into selective_2ply ArmRunner + test best.pt (state_dict-only) load
        ma_args = ma.build_arg_parser().parse_args(
            [
                "--suite-name", "s2_unit",
                "--out-dir", str(td_path),
                "--arms", "c0:0",
                "--model-size", "s",
                "--value-mode", "next_piece",
                "--init-ckpts", f"c0:{init_p}",
                "--search-mode", "selective_2ply",
                "--final-eval-search-mode", "selective_2ply",
                "--ply2-top-k", "3",
                "--start-level", "19",
                "--fixed-level",
                "--max-lines", "100",
                "--max-pieces", "40",
                "--eval-max-pieces", "30",
                "--num-bins", "160",
                "--num-games", "8",
                "--scaffold-opt-steps", "0",
                "--max-opt-steps", "4",
                "--eval-every-opt", "4",
                "--min-replay", "32",
                "--batch-size", "16",
                "--ema-flush-min", "32",
                "--temp-profile", "sharp",
                "--late-temp-scale", "0.5",
                "--eval-games", "4",
                "--final-eval-games", "4",
            ]
        )
        arm_specs, init_ckpts = ma.validate_multi_args(ma_args)
        sdir = td_path / "s2_unit"
        sdir.mkdir(parents=True, exist_ok=True)
        arm = ma.ArmRunner("c0", 0, 0, ma_args, lib, fe, device, sdir, init_ckpt_path=init_ckpts["c0"])
        try:
            while arm.opt_steps < 4:
                arm.step_tick(4)
            assert arm.opt_steps == 4 and arm.phase2_opt_steps == 4 and arm.is_phase2_trained
            assert arm.ply2_act_sum > 0
            rec = arm.evaluate_and_checkpoint("opt4", 1.0, 4, 90000000)
            assert rec is not None and rec["phase"] == 2
            assert (arm.run_dir / "best.pt").exists() and (arm.run_dir / "best_ema.pt").exists()

            # stop_check=True aborts final shootout cleanly without writing final_shootout.json
            assert ma.run_final_paired_shootout([arm], ma_args, sdir, stop_check=lambda: True) is None
            assert not (sdir / "final_shootout.json").exists()

            # 2-ply final shootout writes provenance cleanly
            out2 = ma.run_final_paired_shootout([arm], ma_args, sdir)
            assert out2 is not None and out2["provenance"]["final_eval_search_mode"] == "selective_2ply"
            assert out2["provenance"]["value_mode"] == "next_piece"

            # Verify state_dict-only best.pt loads cleanly via --init-ckpts
            best_on = arm.run_dir / "best.pt"
            arm_b = ma.ArmRunner("c0", 0, 0, ma_args, lib, fe, device, td_path / "s2_best_on", init_ckpt_path=best_on)
            arm_b.close()
        finally:
            arm.close()

        # Run actual run_multi_arm.py CLI with tiny --max-wall-sec + --skip-final-shootout
        # Verify 2-arm mid-milestone wall_sync (both arms synced to equal opt_steps > 0 + wall_opt* record).
        import signal as _sig
        import time as _time

        # Bootstrap teacher target_well swap guard check
        ws_swap_args = bw.build_arg_parser().parse_args(
            [
                "--suite-name", "ws_swap",
                "--out-dir", str(td_path),
                "--teacher-arms", f"c9:9:{t_ckpt}",
                "--start-level", "19",
                "--fixed-level",
            ]
        )
        try:
            bw.load_and_validate_teacher_ckpt(t_ckpt, ws_swap_args, target_well=9)
            raise AssertionError("Expected ValueError on swapped teacher target_well")
        except ValueError:
            pass

        # Clone c0 init checkpoint as c9 for 2-arm wall_sync + SIGTERM tests
        init_p_c9 = td_path / "ws_cli" / "c9_init.pt"
        ck_c9 = torch.load(init_p, map_location="cpu", weights_only=False)
        ck_c9["target_well"] = 9
        tp.atomic_torch_save(ck_c9, init_p_c9)

        cmd_wall = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--suite-name", "wall_cli",
            "--out-dir", str(td_path),
            "--arms", "c0:0,c9:9",
            "--model-size", "s",
            "--value-mode", "next_piece",
            "--init-ckpts", f"c0:{init_p},c9:{init_p_c9}",
            "--max-lines", "100",
            "--max-pieces", "20",
            "--eval-max-pieces", "15",
            "--num-bins", "160",
            "--num-games", "8",
            "--scaffold-opt-steps", "0",
            "--max-opt-steps", "5000",
            "--eval-every-opt", "2500",
            "--min-replay", "32",
            "--batch-size", "16",
            "--ema-flush-min", "32",
            "--eval-games", "4",
            "--max-wall-sec", "4.0",
            "--skip-final-shootout",
        ]
        subprocess.run(cmd_wall, check=True)
        c0_lat = torch.load(td_path / "wall_cli" / "c0" / "latest.pt", map_location="cpu", weights_only=False)
        c9_lat = torch.load(td_path / "wall_cli" / "c9" / "latest.pt", map_location="cpu", weights_only=False)
        assert int(c0_lat["opt_steps"]) == int(c9_lat["opt_steps"]) and int(c0_lat["opt_steps"]) > 0
        lb_lines = [
            json.loads(line)
            for line in (td_path / "wall_cli" / "leaderboard.jsonl").read_text().splitlines()
            if line.strip()
        ]
        assert any(str(row.get("tag", "")).startswith("wall_opt") for row in lb_lines)
        assert not (td_path / "wall_cli" / "final_shootout.json").exists()

        # Verify SIGTERM exits 143 (128 + 15) and saves latest.pt cleanly
        cmd_sig = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--suite-name", "sig_cli",
            "--out-dir", str(td_path),
            "--arms", "c0:0",
            "--model-size", "s",
            "--value-mode", "next_piece",
            "--init-ckpts", f"c0:{init_p}",
            "--max-lines", "100",
            "--max-pieces", "20",
            "--eval-max-pieces", "15",
            "--num-bins", "160",
            "--num-games", "8",
            "--scaffold-opt-steps", "0",
            "--max-opt-steps", "50000",
            "--eval-every-opt", "25000",
            "--min-replay", "32",
            "--batch-size", "16",
            "--ema-flush-min", "32",
            "--eval-games", "4",
            "--skip-final-shootout",
        ]
        proc = subprocess.Popen(cmd_sig, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = _time.time() + 15.0
        sig_lat = td_path / "sig_cli" / "c0" / "latest.pt"
        while _time.time() < deadline and not sig_lat.is_file():
            _time.sleep(0.1)
        assert sig_lat.is_file(), "sig_cli never completed init checkpoint before timeout"
        _time.sleep(0.4)
        proc.send_signal(_sig.SIGTERM)
        rc = proc.wait(timeout=30.0)
        assert rc == 128 + int(_sig.SIGTERM), f"Expected SIGTERM exit 143, got {rc}"
        assert sig_lat.is_file()

        # Verify value_mode mismatch raises ValueError loudly!
        bad_args = ma.build_arg_parser().parse_args(
            [
                "--suite-name", "s2_bad",
                "--out-dir", str(td_path),
                "--arms", "c0:0",
                "--model-size", "s",
                "--value-mode", "prev_piece",
                "--init-ckpts", f"c0:{init_p}",
                "--max-lines", "100",
                "--num-bins", "160",
            ]
        )
        _, bad_init = ma.validate_multi_args(bad_args)
        try:
            ma.ArmRunner("c0", 0, 0, bad_args, lib, fe, device, td_path / "s2_bad", init_ckpt_path=bad_init["c0"])
            raise AssertionError("Expected ValueError on value_mode mismatch")
        except ValueError:
            pass


def test_2ply_self_distillation_stitching_parity_and_cli() -> None:
    import subprocess
    import bootstrap_warmstart as bw
    import deep_search as ds

    # 1) Unit test stitch_2ply_distill_targets: trap case (no flat-clamping, strict margin, order preserved)
    q1 = np.array([10.0, 9.8, 9.5, 9.2, 9.0, 8.9, 8.5, 8.0, tp.DEAD_SPAWN_TIEBREAK], dtype=np.float32)
    top_rel = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    # Move 0 (1-ply best) turns out to be a 2-ply trap (drops to 6.0); move 1 wins at 9.7.
    q2_top = np.array([6.0, 9.7, 9.4, 9.1, 8.9], dtype=np.float32)
    term = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=np.uint8)
    hit = np.zeros(9, dtype=np.uint8)
    q_act, q_dist, dis = bw.stitch_2ply_distill_targets(q1, q2_top, top_rel, term, hit, stitch_margin=0.02)
    assert dis is True
    assert int(np.argmax(q_act)) == 1 and int(np.argmax(q_dist)) == 1
    assert np.all(q_act[5:] == tp.MASKED_Q_SENTINEL)
    assert np.allclose(q_dist[:5], q2_top)
    # Rejected non-terminal moves [5, 6, 7] must all sit <= min(q2_top) - 0.02 = 5.98 AND keep exact gaps!
    assert abs(float(q_dist[5]) - 5.98) < 1e-4
    assert abs(float(q_dist[5] - q_dist[6]) - 0.4) < 1e-4
    assert abs(float(q_dist[6] - q_dist[7]) - 0.5) < 1e-4
    # Dead-spawn terminal move untouched
    assert abs(float(q_dist[8]) - tp.DEAD_SPAWN_TIEBREAK) < 1e-7

    # Agreement / exact tie case
    q2_same = np.array([10.1, 9.7, 9.4, 9.1, 8.9], dtype=np.float32)
    _, q_dist2, dis2 = bw.stitch_2ply_distill_targets(q1, q2_same, top_rel, term, hit, stitch_margin=0.02)
    assert dis2 is False
    # Normal median delta = -0.1 -> move 5 shifts to 8.8 <= 8.9 - 0.02 = 8.88 (no extra shift!)
    assert abs(float(q_dist2[5]) - 8.8) < 1e-4

    # Severe 2-ply trap (q2=0.0) alongside healthy moves + dead_spawn: rejected surviving moves must
    # stay >= 0.0 > DEAD_SPAWN_TIEBREAK and remain strictly below healthy top-K moves!
    q2_zero_trap = np.array([0.0, 9.7, 9.4, 9.1, 8.9], dtype=np.float32)
    _, q_dist_zt, dis_zt = bw.stitch_2ply_distill_targets(q1, q2_zero_trap, top_rel, term, hit, stitch_margin=0.02)
    assert dis_zt is True
    assert np.all(q_dist_zt[5:8] >= 0.0) and np.all(q_dist_zt[5:8] > tp.DEAD_SPAWN_TIEBREAK)
    assert float(np.max(q_dist_zt[5:8])) <= 8.9 - 0.02 + 1e-5
    # All top-K collapse to 0.0: rejected surviving moves floor cleanly to 0.0 > DEAD_SPAWN_TIEBREAK
    q2_all_zero = np.zeros(5, dtype=np.float32)
    _, q_dist_az, _ = bw.stitch_2ply_distill_targets(q1, q2_all_zero, top_rel, term, hit, stitch_margin=0.02)
    assert np.all(q_dist_az[5:8] == 0.0) and abs(float(q_dist_az[8]) - tp.DEAD_SPAWN_TIEBREAK) < 1e-7
    # All-expanded case (cnt == len(top_rel)) returns exact copy
    qa_all, qd_all, _ = bw.stitch_2ply_distill_targets(
        q1[:5], q2_top, np.arange(5, dtype=np.int32), term[:5], hit[:5], stitch_margin=0.02
    )
    assert np.allclose(qa_all, qd_all)

    # 2) Parity between compute_teacher_2ply_q_and_distill and deep_search.compute_deep_search_q_values
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = ds.bind_deep_search_lib(tp.load_env_lib())
    fe = tp.BoardFeatureExtractor().to(device)
    torch.manual_seed(123)
    model = tp.build_tabula_rasa_model("s", 100, 160, start_level=19, fixed_level=True, value_mode="next_piece").to(device)
    model.eval()
    score_unit = tp.score_unit_for_level(19)
    with tp.CppBatchEnv(lib, 6, 100, 100, seed_frac=0.0, seed=4242, start_level=19, fixed_level=True) as env:
        total = env.expand()
        active = np.ones(6, dtype=bool)
        q_act, q_dist, _ = bw.compute_teacher_2ply_q_and_distill(
            lib, env, total, active, model, fe,
            k1=5, stitch_margin=0.02, max_lines=100, start_level=19, fixed_level=True,
            score_unit=score_unit, device=device, max_batch=4096, use_bf16=False, value_mode="next_piece",
        )
        q_ref = ds.compute_deep_search_q_values(
            lib, env, total, model, fe, ds.DeepSearchConfig(name="2ply_k5", depth=2, k1=5),
            max_lines=100, start_level=19, fixed_level=True, score_unit=score_unit,
            device=device, max_batch=4096, use_bf16=False, value_mode="next_piece",
        )
        assert np.allclose(q_act, q_ref, atol=1e-4), f"max diff={np.max(np.abs(q_act - q_ref))}"
        assert np.all(np.isfinite(q_dist))
        for g in range(6):
            st, en = int(env.offsets[g]), int(env.offsets[g + 1])
            assert int(np.argmax(q_dist[st:en])) == int(np.argmax(q_act[st:en]))

    # 3) End-to-end CLI test: 2ply harvest + --init-student-from-teacher + --save-harvest + --reuse-harvest-dir
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        t_ckpt = td_path / "s1_c0.pt"
        tp.atomic_torch_save(
            {
                "model_size": "s",
                "value_mode": "next_piece",
                "target_well": 0,
                "max_lines": 100,
                "start_level": 19,
                "fixed_level": True,
                "num_bins": 160,
                "v_min": float(model.head.v_min),
                "v_max": float(model.head.v_max),
                "ema_state_dict": tp._cpu_state_dict(model),
            },
            t_ckpt,
        )

        # CLI validation guards
        for bad_cli in [
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--teacher-search-mode", "2ply", "--teacher-ply2-top-k", "1"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--teacher-search-mode", "2ply", "--teacher-ply2-top-k", "3", "--boltz-top-k", "5"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--teacher-search-mode", "1ply", "--distill-disagree-frac", "0.5"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--stitch-margin", "-0.01"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--distill-disagree-frac", "1.5"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--mc-weight", "-0.1"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--mc-weight", "0.0", "--distill-weight", "0.0"],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--save-harvest", "--reuse-harvest-dir", str(td_path)],
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--reuse-harvest-dir", str(td_path / "does_not_exist")],
        ]:
            try:
                bw.validate_warmstart_args(bw.build_arg_parser().parse_args(bad_cli))
                raise AssertionError(f"Expected ValueError/FileNotFoundError for {bad_cli}")
            except (ValueError, FileNotFoundError):
                pass

        # Deterministic synthetic disagreement-balanced KL + --mc-weight=0.25 test
        syn_rows = np.zeros((16, 20), dtype=np.uint16)
        syn_rows[:, 19] = 0x3FE
        syn_ds = {
            "rows": syn_rows,
            "piece": np.zeros(16, dtype=np.uint8),
            "lines": np.full(16, 10, dtype=np.int32),
            "level": np.full(16, 19, dtype=np.int32),
            "target": np.full(16, 5.0, dtype=np.float32),
        }
        d_rows_2 = np.zeros((4, 20), dtype=np.uint16)
        d_rows_2[0, 19] = 0x3FE
        d_rows_2[1, 15:] = 0x155
        d_rows_2[2, 19] = 0x1FF
        d_rows_2[3, 15:] = 0x2AA
        syn_dis_data = {
            "offsets": np.array([0, 2, 4], dtype=np.int32),
            "prev_piece": np.array([0, 1], dtype=np.uint8),
            "disagreed": np.array([1, 0], dtype=np.uint8),
            "rows": d_rows_2,
            "lines": np.full(4, 10, dtype=np.int32),
            "level": np.full(4, 19, dtype=np.int32),
            "reward_teq": np.zeros(4, dtype=np.float32),
            "terminal": np.zeros(4, dtype=np.uint8),
            "hit_cap": np.zeros(4, dtype=np.uint8),
            "q_teacher": np.array([6.0, 1.0, 6.0, 1.0], dtype=np.float32),
        }
        syn_dis_args = bw.build_arg_parser().parse_args(
            [
                "--teacher-arms", f"c0:0:{t_ckpt}",
                "--target-model-size", "s",
                "--value-mode", "next_piece",
                "--teacher-search-mode", "2ply",
                "--distill-disagree-frac", "0.5",
                "--mc-weight", "0.25",
                "--distill-weight", "2.0",
                "--max-lines", "100",
                "--num-bins", "160",
                "--train-steps", "10",
                "--batch-size", "8",
                "--distill-decisions", "10",
                "--distill-batch-decisions", "2",
                "--lr", "1e-3",
                "--lr-min", "1e-3",
            ]
        )
        res_dis = bw.train_student_from_mc(
            syn_ds, syn_dis_args, device, 88, distill_data=syn_dis_data, init_state_dict=tp._cpu_state_dict(model)
        )
        assert res_dis is not None
        _, _, info_dis = res_dis
        assert info_dis["distill_disagree_used"] == 1
        assert info_dis["mc_weight"] == 0.25
        assert info_dis["disagree_top1_end_pct"] is not None and info_dis["disagree_top1_end_pct"] > 0.0

        # Arch mismatch under --init-student-from-teacher must fail loudly
        bad_init_args = bw.build_arg_parser().parse_args(
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--target-model-size", "m", "--init-student-from-teacher"]
        )
        try:
            bw.load_and_validate_teacher_ckpt(t_ckpt, bad_init_args, target_well=0)
            raise AssertionError("Expected ValueError on model_size mismatch under --init-student-from-teacher")
        except ValueError:
            pass

        cmd_2ply = [
            sys.executable,
            str(Path(__file__).resolve().parent / "bootstrap_warmstart.py"),
            "--suite-name", "sd_2ply",
            "--out-dir", str(td_path),
            "--teacher-arms", f"c0:0:{t_ckpt}",
            "--target-model-size", "s",
            "--value-mode", "next_piece",
            "--teacher-search-mode", "2ply",
            "--teacher-ply2-top-k", "5",
            "--init-student-from-teacher",
            "--distill-disagree-frac", "0.5",
            "--save-harvest",
            "--max-lines", "100",
            "--max-pieces", "18",
            "--eval-max-pieces", "15",
            "--num-bins", "160",
            "--num-games", "4",
            "--rollout-games", "4",
            "--explore-max-prefix", "4",
            "--train-steps", "4",
            "--batch-size", "8",
            "--distill-decisions", "64",
            "--distill-batch-decisions", "4",
            "--distill-temp-teacher", "0.08",
            "--distill-temp-student", "0.08",
            "--lr", "1e-4",
            "--lr-min", "1e-5",
            "--eval-games", "4",
        ]
        subprocess.run(cmd_2ply, check=True)
        sd_dir = td_path / "sd_2ply"
        assert (sd_dir / "c0" / "harvest_data.npz").is_file()
        assert (sd_dir / "c0" / "harvest_stats.json").is_file()
        assert (sd_dir / "c0" / "init_warmstart.pt").is_file()
        sm = json.loads((sd_dir / "warmstart_summary.json").read_text(encoding="utf-8"))
        assert sm["arms"][0]["train_info"]["init_from_teacher"] is True
        assert "ood_ema" in sm["arms"][0] and "clean_H6" in sm["arms"][0]["ood_ema"]

        # load_harvest_npz regime & target_well & overwrite-collision guards
        try:
            bw.check_no_input_overwrite_collision(
                sd_dir / "c0", [sd_dir, sd_dir / "c0" / "harvest_data.npz"], overwrite=True
            )
            raise AssertionError("Expected ValueError on arm-subdir overwrite collision")
        except ValueError:
            pass
        reuse_ok_args = bw.build_arg_parser().parse_args(
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--teacher-search-mode", "2ply", "--max-lines", "100", "--value-mode", "next_piece"]
        )
        try:
            bw.load_harvest_npz(sd_dir / "c0", expected_well=9, args=reuse_ok_args)
            raise AssertionError("Expected ValueError on target_well swap in load_harvest_npz")
        except ValueError:
            pass
        reuse_bad_l = bw.build_arg_parser().parse_args(
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--teacher-search-mode", "2ply", "--max-lines", "30", "--value-mode", "next_piece"]
        )
        try:
            bw.load_harvest_npz(sd_dir / "c0", expected_well=0, args=reuse_bad_l)
            raise AssertionError("Expected ValueError on max_lines mismatch in load_harvest_npz")
        except ValueError:
            pass

        # Reuse cached harvest into a new suite dir (skips rollout completely!)
        cmd_reuse = [
            sys.executable,
            str(Path(__file__).resolve().parent / "bootstrap_warmstart.py"),
            "--suite-name", "sd_reuse",
            "--out-dir", str(td_path),
            "--teacher-arms", f"c0:0:{t_ckpt}",
            "--target-model-size", "s",
            "--value-mode", "next_piece",
            "--teacher-search-mode", "2ply",
            "--init-student-from-teacher",
            "--distill-disagree-frac", "0.5",
            "--mc-weight", "0.25",
            "--reuse-harvest-dir", str(sd_dir),
            "--max-lines", "100",
            "--eval-max-pieces", "15",
            "--num-bins", "160",
            "--train-steps", "4",
            "--batch-size", "8",
            "--distill-batch-decisions", "4",
            "--lr", "1e-4",
            "--lr-min", "1e-5",
            "--eval-games", "4",
        ]
        subprocess.run(cmd_reuse, check=True)
        assert (td_path / "sd_reuse" / "c0" / "init_warmstart.pt").is_file()


def test_conv_rowcol_rc_m_forward_grad_and_mismatch_guards() -> None:
    import bootstrap_warmstart as bw

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    m_base = tp.build_tabula_rasa_model("m", 100, 160, start_level=19, fixed_level=True, value_mode="next_piece").to(device)
    m_rc = tp.build_tabula_rasa_model("rc_m", 100, 160, start_level=19, fixed_level=True, value_mode="next_piece").to(device)
    assert not m_base.use_col_tokens and m_rc.use_col_tokens
    assert m_rc.row_pos.shape == (1, 31, 128) and m_base.row_pos.shape == (1, 21, 128)
    assert tp.count_params(m_rc) > tp.count_params(m_base)

    rows = np.zeros((8, 20), dtype=np.uint16)
    rows[:, 19] = 0x3FE
    rows[1, 10:] = 0x1FF
    inp = tp.build_raw_inputs(fe, rows, np.full(8, 20, dtype=np.int32), np.full(8, 19, dtype=np.int32), 100, device)
    vals, logits = m_rc.forward_with_logits(inp)
    assert vals.shape == (8, 7) and logits.shape == (8, 7, 160)
    assert torch.all(torch.isfinite(vals)) and torch.all(torch.isfinite(logits))
    loss = vals.sum()
    loss.backward()
    assert m_rc.col_proj.weight.grad is not None and float(m_rc.col_proj.weight.grad.abs().sum().item()) > 0.0

    # Cross-model warmstart: m teacher -> rc_m student allowed without --init-student-from-teacher,
    # rejected with --init-student-from-teacher.
    with tempfile.TemporaryDirectory() as td:
        t_ckpt = Path(td) / "teacher_m.pt"
        tp.atomic_torch_save(
            {
                "model_size": "m",
                "value_mode": "next_piece",
                "target_well": 0,
                "max_lines": 100,
                "start_level": 19,
                "fixed_level": True,
                "num_bins": 160,
                "v_min": float(m_base.head.v_min),
                "v_max": float(m_base.head.v_max),
                "ema_state_dict": tp._cpu_state_dict(m_base),
            },
            t_ckpt,
        )
        ok_args = bw.build_arg_parser().parse_args(
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--target-model-size", "rc_m", "--value-mode", "next_piece", "--max-lines", "100", "--num-bins", "160"]
        )
        bw.load_and_validate_teacher_ckpt(t_ckpt, ok_args, target_well=0)
        bad_args = bw.build_arg_parser().parse_args(
            ["--teacher-arms", f"c0:0:{t_ckpt}", "--target-model-size", "rc_m", "--init-student-from-teacher", "--value-mode", "next_piece", "--max-lines", "100", "--num-bins", "160"]
        )
        try:
            bw.load_and_validate_teacher_ckpt(t_ckpt, bad_args, target_well=0)
            raise AssertionError("Expected ValueError for m -> rc_m with --init-student-from-teacher")
        except ValueError:
            pass


if __name__ == "__main__":
    test_parse_arms_validation_and_lr_schedule()
    test_overwrite_protection()
    test_l19_30l_hlgauss_bounds_and_two_phase_lockstep()
    test_warmstart_next_piece_init_ckpt_and_selective_2ply()
    test_2ply_self_distillation_stitching_parity_and_cli()
    test_conv_rowcol_rc_m_forward_grad_and_mismatch_guards()
    print("test_multi_arm PASSED")
