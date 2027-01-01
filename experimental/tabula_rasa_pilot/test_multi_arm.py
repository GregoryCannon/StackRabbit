#!/usr/bin/env python3
"""Unit tests for experimental/tabula_rasa_pilot/run_multi_arm.py."""

from __future__ import annotations

import json
import math
import subprocess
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
    req_cli = ["--model-size", "s", "--value-mode", "prev_piece", "--fixed-level", "--max-lines", "30", "--num-bins", "128"]
    for bad_cli in (
        req_cli + ["--replay-ratio", "0"],
        req_cli + ["--replay-ratio=-1"],
        req_cli + ["--weight-decay=-1e-4"],
        req_cli + ["--grad-clip=-1"],
        req_cli + ["--eval-seed", "9000", "--final-eval-seed", "9000"],
        req_cli + ["--start-level", "10"],
        req_cli + ["--start-level", "19", "--seed-max-h", "7"],
        req_cli + ["--suite-name", "../escape"],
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
                "--model-size",
                "s",
                "--value-mode",
                "prev_piece",
                "--fixed-level",
                "--max-lines",
                "30",
                "--num-bins",
                "128",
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

    base_req = ["--model-size", "s", "--value-mode", "next_piece", "--fixed-level", "--max-lines", "30", "--num-bins", "128"]
    for bad_cli in [
        base_req + ["--search-mode", "full_2ply", "--ply2-top-k", "1"],
        base_req + ["--late-temp-scale", "0.0"],
        base_req + ["--late-temp-scale", "1.5"],
        base_req + ["--max-wall-sec", "-1"],
        base_req + ["--init-ckpts", ","],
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
                    ["--arms", "c0:0,c9:9", "--init-ckpts", f"c0:{init_p}", "--model-size", "s", "--value-mode", "next_piece", "--fixed-level", "--max-lines", "100", "--num-bins", "160"]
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
                "--fixed-level",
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

        # Load real init_warmstart.pt into full_2ply ArmRunner + test best.pt (state_dict-only) load
        ma_args = ma.build_arg_parser().parse_args(
            [
                "--suite-name", "s2_unit",
                "--out-dir", str(td_path),
                "--arms", "c0:0",
                "--model-size", "s",
                "--value-mode", "next_piece",
                "--init-ckpts", f"c0:{init_p}",
                "--search-mode", "full_2ply",
                "--final-eval-search-mode", "full_2ply",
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
            assert out2 is not None and out2["provenance"]["final_eval_search_mode"] == "full_2ply"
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
            "--fixed-level",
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
            "--fixed-level",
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
                "--fixed-level",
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


def test_stationary_12hz_l29_inputs_validation_and_smoke() -> None:
    import subprocess

    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    rows = np.zeros((4, 20), dtype=np.uint16)
    rows[:, 19] = 0x3FE
    lines_a = np.array([0, 7, 25, 137], dtype=np.int32)
    lines_b = np.array([10, 42, 99, 3], dtype=np.int32)
    levels = np.full(4, 29, dtype=np.int32)

    p_a, g_a = tp.build_raw_inputs(fe, rows, lines_a, levels, 0, device, stationary=True)
    p_b, g_b = tp.build_raw_inputs(fe, rows, lines_b, levels, 0, device, stationary=True)
    assert torch.equal(p_a, p_b)
    assert torch.equal(g_a, g_b), "Stationary globals must be strictly invariant to line count"
    assert torch.all(g_a[:, :5] == 0.0)
    assert torch.all(g_a[:, 5] == 1.0)

    # Validation guards for stationary mode & explicit bounds
    for bad_cli in [
        ["--stationary", "--max-lines", "30", "--hl-v-min", "-1.0", "--hl-v-max", "8.0"],
        ["--stationary", "--max-lines", "0", "--hl-v-min", "-1.0", "--hl-v-max", "8.0"],
        ["--stationary", "--no-fixed-level", "--hl-v-min", "-1.0", "--hl-v-max", "8.0"],
        ["--stationary"],
        ["--stationary", "--hl-v-min", "-1.0"],
        ["--stationary", "--hl-v-max", "8.0"],
        ["--stationary", "--hl-v-min", "0.5", "--hl-v-max", "8.0"],
        ["--stationary", "--hl-v-min", "-1.0", "--hl-v-max", "0.0"],
    ]:
        stat_req = ["--model-size", "s", "--value-mode", "next_piece", "--num-bins", "128"]
        a_bad = ma.build_arg_parser().parse_args(stat_req + (bad_cli if "--no-fixed-level" in bad_cli else ["--fixed-level"] + bad_cli))
        try:
            ma.validate_multi_args(a_bad)
            raise AssertionError(f"Expected ValueError for {bad_cli}")
        except ValueError:
            pass

    # Idempotent validate_multi_args on valid --stationary args
    a_ok = ma.build_arg_parser().parse_args(
        ["--model-size", "s", "--value-mode", "next_piece", "--num-bins", "128", "--stationary", "--start-level", "29", "--fixed-level", "--input-speed", "12hz", "--hl-v-min", "-1.5", "--hl-v-max", "10.0"]
    )
    ma.validate_multi_args(a_ok)
    ma.validate_multi_args(a_ok)
    assert a_ok.max_lines == 0

    # validate_init_ckpt_payload rejects input_speed / stationary mismatch and accepts legacy defaults
    stat_edges = torch.linspace(-1.5, 10.0, 129)
    fake_ckpt = {
        "model_size": "s",
        "value_mode": "next_piece",
        "input_speed": "12hz",
        "stationary": True,
        "max_lines": 0,
        "start_level": 29,
        "fixed_level": True,
        "num_bins": 128,
        "v_min": -1.5,
        "v_max": 10.0,
        "ema_state_dict": {
            "head.edges": stat_edges,
            "head.centers": 0.5 * (stat_edges[:-1] + stat_edges[1:]),
        },
    }
    a_stat = ma.build_arg_parser().parse_args(
        ["--model-size", "s", "--value-mode", "next_piece", "--input-speed", "12hz", "--start-level", "29", "--fixed-level", "--stationary", "--hl-v-min", "-1.5", "--hl-v-max", "10.0", "--num-bins", "128"]
    )
    ma.validate_multi_args(a_stat)
    assert ma.validate_init_ckpt_payload("free", -1, Path("fake.pt"), fake_ckpt, a_stat) == "ema_state_dict"
    for bad_patch in [{"input_speed": "10hz"}, {"stationary": False}]:
        patched = {**fake_ckpt, **bad_patch}
        try:
            ma.validate_init_ckpt_payload("free", -1, Path("fake.pt"), patched, a_stat)
            raise AssertionError(f"Expected mismatch for {bad_patch}")
        except ValueError:
            pass
    # Legacy checkpoint omitting input_speed/stationary defaults to 10hz/capped
    leg_vmin, leg_vmax = tp.compute_hlgauss_bounds(
        30, 128, start_level=19, fixed_level=True, value_mode="next_piece"
    )
    leg_edges = torch.linspace(leg_vmin, leg_vmax, 129)
    legacy_ckpt = {
        "model_size": "s",
        "value_mode": "next_piece",
        "max_lines": 30,
        "start_level": 19,
        "fixed_level": True,
        "num_bins": 128,
        "ema_state_dict": {
            "head.edges": leg_edges,
            "head.centers": 0.5 * (leg_edges[:-1] + leg_edges[1:]),
        },
    }
    a_leg = ma.build_arg_parser().parse_args(
        ["--model-size", "s", "--value-mode", "next_piece", "--start-level", "19", "--fixed-level", "--max-lines", "30", "--num-bins", "128"]
    )
    ma.validate_multi_args(a_leg)
    assert ma.validate_init_ckpt_payload("free", -1, Path("legacy.pt"), legacy_ckpt, a_leg) == "ema_state_dict"
    try:
        ma.validate_init_ckpt_payload("free", -1, Path("legacy.pt"), legacy_ckpt, a_stat)
        raise AssertionError("Expected mismatch loading legacy 10hz capped ckpt into 12hz stationary")
    except ValueError:
        pass
    # Stationary full_2ply eval smoke check
    lib = tp.load_env_lib()
    m_s = tp.build_tabula_rasa_model(
        "s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
        stationary=True, hl_v_min=-1.5, hl_v_max=10.0,
    ).to(device)
    ev2 = tp.run_greedy_eval(
        lib, m_s, fe, 2, 0, 50, 9999, device, 256, False,
        start_level=29, fixed_level=True, value_mode="next_piece",
        search_mode="full_2ply", ply2_top_k=3,
        input_speed="12hz", stationary=True,
    )
    assert ev2 is not None and ev2["surv_pct"] == 0.0 and ev2["games"] == 2

    # End-to-end 1-arm stationary 12 Hz Level 29 smoke test
    with tempfile.TemporaryDirectory() as td:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--suite-name", "smoke_l29_12hz_free",
            "--out-dir", td,
            "--arms", "free:-1",
            "--model-size", "rc_s",
            "--value-mode", "next_piece",
            "--input-speed", "12hz",
            "--start-level", "29",
            "--fixed-level",
            "--stationary",
            "--hl-v-min", "-1.5",
            "--hl-v-max", "10.0",
            "--num-bins", "128",
            "--num-games", "16",
            "--max-pieces", "200",
            "--eval-max-pieces", "200",
            "--scaffold-opt-steps", "0",
            "--max-opt-steps", "4",
            "--eval-every-opt", "4",
            "--eval-games", "8",
            "--final-eval-games", "8",
            "--replay-capacity", "1024",
            "--min-replay", "64",
            "--batch-size", "32",
            "--ema-flush-min", "64",
            "--replay-ratio", "4.0",
            "--min-tau", "0.01",
            "--max-tau", "0.08",
            "--regret-scale", "0.06",
            "--td-lambda", "0.80",
            "--seed", "42",
        ]
        subprocess.run(cmd, check=True)
        ckpt = torch.load(Path(td) / "smoke_l29_12hz_free" / "free" / "latest.pt", map_location="cpu", weights_only=False)
        assert ckpt["input_speed"] == "12hz"
        assert ckpt["stationary"] is True
        assert ckpt["max_lines"] == 0
        assert ckpt["start_level"] == 29
        assert ckpt["fixed_level"] is True
        assert abs(float(ckpt["v_min"]) - (-1.5)) < 1e-5
        assert abs(float(ckpt["v_max"]) - 10.0) < 1e-5
        assert ckpt["eval_ema"]["surv_pct"] == 0.0
        assert abs((ckpt["eval_ema"]["topped_out_pct"] + ckpt["eval_ema"]["piece_cap_pct"]) - 100.0) < 1e-6
        assert "median_lines" in ckpt["eval_ema"] and "max_lines" in ckpt["eval_ema"]


def test_phase2_seed_frac_and_seed_well_range() -> None:
    # 1) parse_seed_well_range parsing & validation
    assert ma.parse_seed_well_range("") is None
    assert ma.parse_seed_well_range("  ") is None
    assert ma.parse_seed_well_range("2:8") == (2, 8)
    assert ma.parse_seed_well_range("4:4") == (4, 4)
    assert ma.parse_seed_well_range("0:9") == (0, 9)
    for bad in ("8:2", "-1:8", "2:10", "2", "2:3:4", "a:b", ":", "2:", ":8"):
        try:
            ma.parse_seed_well_range(bad)
            raise AssertionError(f"Expected ValueError for seed_well_range={bad!r}")
        except ValueError:
            pass

    # 2) validate_multi_args guards for --phase2-seed-frac and --seed-well-range
    parser = ma.build_arg_parser()
    p2_req = ["--model-size", "s", "--value-mode", "prev_piece", "--fixed-level", "--max-lines", "30", "--num-bins", "128"]
    for bad_cli in [
        p2_req + ["--phase2-seed-frac", "-0.1"],
        p2_req + ["--phase2-seed-frac", "1.1"],
        p2_req + ["--phase2-seed-frac", "nan"],
        p2_req + ["--scaffold-opt-steps", "4000", "--max-opt-steps", "4000", "--phase2-seed-frac", "0.25"],
        # seed-well-range with no active untargeted seeding phase
        p2_req + ["--arms", "free:-1", "--scaffold-opt-steps", "0", "--seed-well-range", "2:8"],
        p2_req + ["--arms", "c4:4", "--scaffold-opt-steps", "4000", "--max-opt-steps", "8000", "--seed-well-range", "2:8"],
        p2_req + ["--arms", "free:-1", "--scaffold-opt-steps", "4000", "--phase1-seed-frac", "0.0", "--seed-well-range", "2:8"],
    ]:
        try:
            ma.validate_multi_args(parser.parse_args(bad_cli))
            raise AssertionError(f"Expected ValueError for {bad_cli}")
        except ValueError:
            pass

    # Valid combinations: persistent Phase-2 seeding, Phase-1 targeted -> Phase-2 random-well,
    # and mixed arms with untargeted Phase-1 random-well seeding (+ whitespace normalization).
    a_p2 = parser.parse_args(
        p2_req + ["--arms", "free:-1", "--scaffold-opt-steps", "0", "--phase2-seed-frac", "0.30", "--seed-well-range", " 2 : 8 "]
    )
    ma.validate_multi_args(a_p2)
    assert a_p2.seed_well_range == "2:8"
    a_p1p2 = parser.parse_args(
        p2_req + [
            "--arms", "c4:4", "--scaffold-opt-steps", "4", "--max-opt-steps", "8",
            "--phase2-seed-frac", "0.25", "--seed-well-range", "2:8",
        ]
    )
    ma.validate_multi_args(a_p1p2)
    a_mixed = parser.parse_args(
        p2_req + [
            "--arms", "c4:4,free:-1", "--scaffold-opt-steps", "4", "--max-opt-steps", "8",
            "--phase1-seed-frac", "0.50", "--phase2-seed-frac", "0.0", "--seed-well-range", "2:8",
        ]
    )
    ma.validate_multi_args(a_mixed)

    # 3) CppBatchEnv seed_well_range mutual exclusion + initial reset verification
    lib = tp.load_env_lib()
    try:
        tp.CppBatchEnv(
            lib, 4, 0, 100, seed_frac=1.0, seed=7, start_level=29, fixed_level=True,
            seed_max_h=5, target_well=4, input_speed="12hz", stationary=True, seed_well_range=(2, 8),
        )
        raise AssertionError("Expected ValueError combining target_well >= 0 and seed_well_range")
    except ValueError:
        pass

    with tp.CppBatchEnv(
        lib, 64, 0, 100, seed_frac=1.0, seed=77, start_level=29, fixed_level=True,
        seed_max_h=5, target_well=-1, input_speed="12hz", stationary=True, seed_well_range=(2, 8),
    ) as env:
        max_h, holes = env.get_board_stats()
        assert np.all(max_h >= 1) and np.all(max_h <= 5)
        assert np.all(holes == 0)

    # 4) ArmRunner Phase-1 targeted -> Phase-2 persistent random-well seeding transition + unseeded eval
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    with tempfile.TemporaryDirectory() as td:
        args = parser.parse_args(
            [
                "--suite-name", "p2_randwell_unit",
                "--out-dir", td,
                "--arms", "c4:4",
                "--model-size", "s",
                "--value-mode", "next_piece",
                "--input-speed", "12hz",
                "--start-level", "29",
                "--fixed-level",
                "--stationary",
                "--hl-v-min", "-1.5",
                "--hl-v-max", "10.0",
                "--num-bins", "128",
                "--num-games", "16",
                "--max-pieces", "120",
                "--eval-max-pieces", "120",
                "--seed-max-h", "5",
                "--phase1-seed-frac", "0.50",
                "--phase2-seed-frac", "0.30",
                "--seed-well-range", "2:8",
                "--scaffold-opt-steps", "4",
                "--max-opt-steps", "8",
                "--eval-every-opt", "4",
                "--eval-games", "4",
                "--final-eval-games", "4",
                "--replay-capacity", "1024",
                "--min-replay", "64",
                "--batch-size", "32",
                "--ema-flush-min", "64",
                "--replay-ratio", "4.0",
                "--min-tau", "0.01",
                "--max-tau", "0.08",
                "--regret-scale", "0.06",
                "--td-lambda", "0.85",
                "--seed", "99",
            ]
        )
        ma.validate_multi_args(args)
        sdir = Path(td) / "p2_randwell_unit"
        sdir.mkdir(parents=True, exist_ok=True)
        arm = ma.ArmRunner("c4", 4, 0, args, lib, fe, device, sdir)
        try:
            while arm.opt_steps < 4:
                arm.step_tick(4)
            assert arm.in_phase2
            # Verify Phase-2 env has seeded games active (30% of 16 games -> non-zero max_h on some slots)
            max_h_p2, holes_p2 = arm.env.get_board_stats()
            assert np.all(holes_p2 == 0)
            assert np.any(max_h_p2 > 0) and np.any(max_h_p2 == 0)
            while arm.opt_steps < 8:
                arm.step_tick(8)
            rec = arm.evaluate_and_checkpoint("opt8", 1.0, 4, 90000000)
            assert rec is not None and rec["phase"] == 2
            ckpt = torch.load(arm.run_dir / "latest.pt", map_location="cpu", weights_only=False)
            assert abs(float(ckpt["phase2_seed_frac"]) - 0.30) < 1e-6
            assert ckpt["seed_well_range"] == "2:8"
        finally:
            arm.close()

    # 5) ArmRunner cold-start scaffold_opt_steps=0 with persistent --phase2-seed-frac & --seed-well-range
    #    AND Phase-1 untargeted random-well -> Phase-2 vanilla (phase2_seed_frac=0.0) transition
    with tempfile.TemporaryDirectory() as td:
        args_cold = parser.parse_args(
            [
                "--suite-name", "p2_cold_randwell",
                "--out-dir", td,
                "--arms", "free:-1",
                "--model-size", "s",
                "--value-mode", "next_piece",
                "--input-speed", "12hz",
                "--start-level", "29",
                "--fixed-level",
                "--stationary",
                "--hl-v-min", "-1.5",
                "--hl-v-max", "10.0",
                "--num-bins", "128",
                "--num-games", "32",
                "--max-pieces", "120",
                "--eval-max-pieces", "120",
                "--seed-max-h", "5",
                "--phase2-seed-frac", "0.30",
                "--seed-well-range", "2:8",
                "--scaffold-opt-steps", "0",
                "--max-opt-steps", "4",
                "--eval-every-opt", "4",
                "--eval-games", "4",
                "--final-eval-games", "4",
                "--replay-capacity", "1024",
                "--min-replay", "64",
                "--batch-size", "32",
                "--ema-flush-min", "64",
                "--replay-ratio", "4.0",
                "--min-tau", "0.01",
                "--max-tau", "0.08",
                "--regret-scale", "0.06",
                "--td-lambda", "0.85",
                "--seed", "99",
            ]
        )
        ma.validate_multi_args(args_cold)
        sdir_c = Path(td) / "p2_cold_randwell"
        sdir_c.mkdir(parents=True, exist_ok=True)
        arm_c = ma.ArmRunner("free", -1, 0, args_cold, lib, fe, device, sdir_c)
        try:
            assert arm_c.in_phase2
            mh0, ho0 = arm_c.env.get_board_stats()
            assert np.all(ho0 == 0)
            assert np.any(mh0 > 0) and np.any(mh0 == 0)
            while arm_c.opt_steps < 4:
                arm_c.step_tick(4)
            rec_c = arm_c.evaluate_and_checkpoint("opt4", 1.0, 4, 90000000)
            assert rec_c is not None and rec_c["phase"] == 2
        finally:
            arm_c.close()

        # Phase-1 untargeted random-well -> Phase-2 pure empty-board transition
        args_p1u = parser.parse_args(
            [
                "--suite-name", "p1_untargeted_randwell",
                "--out-dir", td,
                "--arms", "free:-1",
                "--model-size", "s",
                "--value-mode", "next_piece",
                "--input-speed", "12hz",
                "--start-level", "29",
                "--fixed-level",
                "--stationary",
                "--hl-v-min", "-1.5",
                "--hl-v-max", "10.0",
                "--num-bins", "128",
                "--num-games", "32",
                "--max-pieces", "120",
                "--eval-max-pieces", "120",
                "--seed-max-h", "5",
                "--phase1-seed-frac", "0.50",
                "--phase2-seed-frac", "0.0",
                "--seed-well-range", "2:8",
                "--scaffold-opt-steps", "4",
                "--max-opt-steps", "8",
                "--eval-every-opt", "4",
                "--eval-games", "4",
                "--final-eval-games", "4",
                "--replay-capacity", "1024",
                "--min-replay", "64",
                "--batch-size", "32",
                "--ema-flush-min", "64",
                "--replay-ratio", "4.0",
                "--min-tau", "0.01",
                "--max-tau", "0.08",
                "--regret-scale", "0.06",
                "--td-lambda", "0.85",
                "--seed", "99",
            ]
        )
        ma.validate_multi_args(args_p1u)
        sdir_u = Path(td) / "p1_untargeted_randwell"
        sdir_u.mkdir(parents=True, exist_ok=True)
        arm_u = ma.ArmRunner("free", -1, 0, args_p1u, lib, fe, device, sdir_u)
        try:
            assert not arm_u.in_phase2
            mh_p1, ho_p1 = arm_u.env.get_board_stats()
            assert np.all(ho_p1 == 0) and np.any(mh_p1 > 0)
            while arm_u.opt_steps < 4:
                arm_u.step_tick(4)
            assert arm_u.in_phase2
            mh_p2, _ = arm_u.env.get_board_stats()
            assert np.all(mh_p2 == 0), "Phase-2 with phase2_seed_frac=0.0 must reset all games to empty boards"
        finally:
            arm_u.close()


def test_das_qt_l29_validation_and_end_to_end_smoke() -> None:
    import subprocess

    parser = ma.build_arg_parser()
    # 1) validate_init_ckpt_payload rejects 12hz <-> das_qt and use_das_globals / global_dim mismatches
    das_edges = torch.linspace(-1.5, 10.0, 129)
    das_ckpt = {
        "model_size": "s",
        "value_mode": "next_piece",
        "input_speed": "das_qt",
        "use_das_globals": True,
        "global_dim": 10,
        "stationary": True,
        "max_lines": 0,
        "start_level": 29,
        "fixed_level": True,
        "num_bins": 128,
        "v_min": -1.5,
        "v_max": 10.0,
        "ema_state_dict": {
            "head.edges": das_edges,
            "head.centers": 0.5 * (das_edges[:-1] + das_edges[1:]),
        },
    }
    a_das = parser.parse_args(
        [
            "--model-size", "s", "--value-mode", "next_piece", "--input-speed", "das_qt",
            "--start-level", "29", "--fixed-level", "--stationary",
            "--hl-v-min", "-1.5", "--hl-v-max", "10.0", "--num-bins", "128",
            "--das-encoding", "legacy4",
        ]
    )
    ma.validate_multi_args(a_das)
    assert ma.validate_init_ckpt_payload("free", -1, Path("das.pt"), das_ckpt, a_das) == "ema_state_dict"
    for bad_patch in [
        {"input_speed": "12hz"},
        {"use_das_globals": False},
        {"global_dim": 6},
        {"global_dim": 7},
        {"global_dim": None},
    ]:
        try:
            ma.validate_init_ckpt_payload("free", -1, Path("das.pt"), {**das_ckpt, **bad_patch}, a_das)
            raise AssertionError(f"Expected ValueError for {bad_patch}")
        except ValueError:
            pass
    # Stationary + --seam-ckpt remains rejected; das_qt + --seam-ckpt is now valid (with finite horizon)
    try:
        ma.validate_multi_args(
            parser.parse_args(
                [
                    "--model-size", "s", "--value-mode", "next_piece", "--num-bins", "128",
                    "--input-speed", "das_qt", "--start-level", "29", "--fixed-level", "--stationary",
                    "--hl-v-min", "-1.5", "--hl-v-max", "10.0", "--seam-ckpt", "dummy.pt",
                ]
            )
        )
        raise AssertionError("Expected ValueError combining --stationary with --seam-ckpt")
    except ValueError:
        pass
    a_12hz = parser.parse_args(
        [
            "--model-size", "s", "--value-mode", "next_piece", "--input-speed", "12hz",
            "--start-level", "29", "--fixed-level", "--stationary",
            "--hl-v-min", "-1.5", "--hl-v-max", "10.0", "--num-bins", "128",
        ]
    )
    ma.validate_multi_args(a_12hz)
    try:
        ma.validate_init_ckpt_payload("free", -1, Path("das.pt"), das_ckpt, a_12hz)
        raise AssertionError("Expected ValueError loading das_qt ckpt into 12hz run")
    except ValueError:
        pass

    # 2) End-to-end 1-arm stationary DAS+QT Level 29 smoke test with 30% random-well starts (2:8)
    with tempfile.TemporaryDirectory() as td:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--suite-name", "smoke_l29_dasqt",
            "--out-dir", td,
            "--arms", "free:-1",
            "--model-size", "rc_s",
            "--value-mode", "next_piece",
            "--input-speed", "das_qt",
            "--start-level", "29",
            "--fixed-level",
            "--stationary",
            "--hl-v-min", "-1.5",
            "--hl-v-max", "10.0",
            "--num-bins", "128",
            "--num-games", "16",
            "--max-pieces", "120",
            "--eval-max-pieces", "120",
            "--seed-max-h", "5",
            "--phase2-seed-frac", "0.30",
            "--seed-well-range", "2:8",
            "--scaffold-opt-steps", "0",
            "--max-opt-steps", "4",
            "--eval-every-opt", "4",
            "--eval-games", "8",
            "--final-eval-games", "8",
            "--replay-capacity", "1024",
            "--min-replay", "64",
            "--batch-size", "32",
            "--ema-flush-min", "64",
            "--replay-ratio", "4.0",
            "--min-tau", "0.01",
            "--max-tau", "0.08",
            "--regret-scale", "0.06",
            "--td-lambda", "0.85",
            "--seed", "2912",
        ]
        subprocess.run(cmd, check=True)
        suite_dir = Path(td) / "smoke_l29_dasqt"
        ckpt = torch.load(suite_dir / "free" / "latest.pt", map_location="cpu", weights_only=False)
        assert ckpt["model_size"] == "rc_s"
        assert ckpt["input_speed"] == "das_qt"
        assert ckpt["use_das_globals"] is True
        assert ckpt["global_dim"] == 7
        assert ckpt["das_encoding"] == "scalar1"
        assert ckpt["stationary"] is True
        assert ckpt["seed_well_range"] == "2:8"
        for key in ("qt_move_pct", "low_das_pct", "wall_charge_pct", "mean_incoming_das"):
            assert key in ckpt["eval_ema"]
        assert (suite_dir / "final_shootout.json").is_file()


def test_l26_29_das_qt_seam_and_stationary_start_pool_smoke() -> None:
    """End-to-end smoke: stationary L29 DAS+QT with DAS start pool -> L26 base_lines=200 seam run."""
    import subprocess
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pool29_p = td_p / "l29_pool.npz"
        rows = np.zeros((8, tp.BOARD_ROWS), dtype=np.uint16)
        rows[2:, 18:20] = np.uint16(0x3FF ^ (1 << (9 - 2)))
        np.savez(
            pool29_p,
            rows=rows,
            lines=np.zeros(8, dtype=np.int32),
            prev_piece=np.array([0, 1, 2, 3, 4, 5, 6, 255], dtype=np.uint8),
            das=np.array([0, 10, 16, 0, 10, 16, 15, 16], dtype=np.uint8),
        )
        # 1) Stationary L29 DAS+QT run using --start-pool-npz with custom das column
        cmd_l29 = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--suite-name", "smoke_l29_pool",
            "--out-dir", td,
            "--arms", "free:-1",
            "--model-size", "rc_s",
            "--value-mode", "next_piece",
            "--input-speed", "das_qt",
            "--start-level", "29",
            "--fixed-level",
            "--stationary",
            "--hl-v-min", "-1.5",
            "--hl-v-max", "10.0",
            "--num-bins", "128",
            "--start-pool-npz", str(pool29_p),
            "--start-pool-frac", "0.50",
            "--num-games", "16",
            "--max-pieces", "80",
            "--eval-max-pieces", "80",
            "--scaffold-opt-steps", "0",
            "--max-opt-steps", "3",
            "--eval-every-opt", "3",
            "--eval-games", "4",
            "--final-eval-games", "4",
            "--replay-capacity", "512",
            "--min-replay", "32",
            "--batch-size", "32",
            "--ema-flush-min", "32",
            "--replay-ratio", "4.0",
            "--seed", "29001",
            "--skip-final-shootout",
        ]
        subprocess.run(cmd_l29, check=True)
        seam_ckpt = td_p / "smoke_l29_pool" / "free" / "latest.pt"
        assert seam_ckpt.is_file()

        # 2) L26 base_lines=200 max_lines=30 DAS+QT run attached to the stationary L29 seam_ckpt
        pool26_p = td_p / "l26_pool.npz"
        np.savez(
            pool26_p,
            rows=rows,
            lines=np.array([0, 0, 8, 12, 18, 22, 26, 28], dtype=np.int32),
            prev_piece=np.array([0, 1, 2, 3, 4, 5, 6, 255], dtype=np.uint8),
            das=np.array([16, 10, 0, 16, 10, 16, 15, 0], dtype=np.uint8),
        )
        cmd_l26 = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--suite-name", "smoke_l26_seam",
            "--out-dir", td,
            "--arms", "free:-1",
            "--model-size", "rc_s",
            "--value-mode", "next_piece",
            "--input-speed", "das_qt",
            "--start-level", "26",
            "--no-fixed-level",
            "--base-lines", "200",
            "--max-lines", "30",
            "--num-bins", "160",
            "--seam-ckpt", str(seam_ckpt),
            "--start-pool-npz", str(pool26_p),
            "--start-pool-frac", "0.60",
            "--num-games", "16",
            "--max-pieces", "100",
            "--eval-max-pieces", "100",
            "--scaffold-opt-steps", "0",
            "--max-opt-steps", "3",
            "--eval-every-opt", "3",
            "--eval-games", "4",
            "--final-eval-games", "4",
            "--replay-capacity", "512",
            "--min-replay", "32",
            "--batch-size", "32",
            "--ema-flush-min", "32",
            "--replay-ratio", "4.0",
            "--seed", "26001",
        ]
        subprocess.run(cmd_l26, check=True)
        l26_dir = td_p / "smoke_l26_seam"
        ck26 = torch.load(l26_dir / "free" / "latest.pt", map_location="cpu", weights_only=False)
        assert ck26["start_level"] == 26 and ck26["base_lines"] == 200 and ck26["max_lines"] == 30
        assert ck26["fixed_level"] is False and ck26["input_speed"] == "das_qt"
        assert Path(ck26["seam_ckpt"]).resolve() == seam_ckpt.resolve()
        assert "mean_full_proxy" in ck26["eval_ema"]
        assert (l26_dir / "final_shootout.json").is_file()


def test_online_v2diff_sib_buffer_loss_and_cli_smoke() -> None:
    import subprocess
    import torch.nn.functional as F

    parser = ma.build_arg_parser()
    v2_req = ["--model-size", "s", "--fixed-level", "--max-lines", "30", "--num-bins", "128"]
    for bad_cli in (
        v2_req + ["--diff-weight", "2.0", "--diff-batch-dec", "4", "--scaffold-opt-steps", "0", "--value-mode", "next_piece", "--search-mode", "1ply"],
        v2_req + ["--diff-weight", "2.0", "--diff-batch-dec", "4", "--scaffold-opt-steps", "10", "--value-mode", "next_piece", "--search-mode", "full_2ply"],
        v2_req + ["--diff-weight", "2.0", "--diff-batch-dec", "4", "--scaffold-opt-steps", "0", "--arm-scaffold-steps", "c0:5", "--value-mode", "next_piece", "--search-mode", "full_2ply"],
        v2_req + ["--diff-weight", "2.0", "--diff-batch-dec", "4", "--scaffold-opt-steps", "0", "--value-mode", "prev_piece", "--search-mode", "full_2ply"],
        v2_req + ["--diff-weight", "2.0", "--diff-batch-dec", "1", "--scaffold-opt-steps", "0", "--value-mode", "next_piece", "--search-mode", "full_2ply"],
        v2_req + ["--diff-weight", "2.0", "--diff-batch-dec", "4", "--sib-replay-capacity", "32", "--scaffold-opt-steps", "0", "--value-mode", "next_piece", "--search-mode", "full_2ply"],
        v2_req + ["--value-mode", "next_piece", "--diff-batch-dec", "4"],
        v2_req + ["--anchor-weight", "0.08", "--anchor-batch", "4", "--value-mode", "next_piece"],
        v2_req + ["--anchor-dead-only", "--value-mode", "next_piece"],
    ):
        try:
            ma.validate_multi_args(parser.parse_args(bad_cli))
            raise AssertionError(f"Expected ValueError for {bad_cli}")
        except ValueError:
            pass

    # 1) SibDiffReplayBuffer wrap-around, clear, DAS support, and sib_out clearing on n_triggered==0
    lib = tp.load_env_lib()
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = tp.build_tabula_rasa_model(
        "rc_xs2", 230, 64, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
    ).to(device)
    sib_buf = tp.SibDiffReplayBuffer(capacity=5, k_pad=5, store_das=False)
    su = tp.score_unit_for_level(18)

    with tp.CppBatchEnv(lib, 4, 230, 100, seed_frac=0.0, seed=77, start_level=18, fixed_level=False) as env:
        tot0 = env.expand()
        stale_sib = {"stale": np.array([1.0], dtype=np.float32)}
        tp.compute_search_q_values(
            env, tot0, model, fe, 230, device, 256, False, score_unit=su,
            value_mode="next_piece", search_mode="full_2ply", ply2_top_k=5,
            rem_horizon=230, sib_out=stale_sib,
        )
        assert "stale" not in stale_sib, "Expected stale sib_out cleared"

        for _ in range(2):
            tot = env.expand()
            sib_out: dict[str, np.ndarray] = {}
            q_vals, _, n_trig, n_act = tp.compute_search_q_values(
                env, tot, model, fe, 230, device, 256, False, score_unit=su,
                value_mode="next_piece", search_mode="full_2ply", ply2_top_k=5,
                rem_horizon=230, sib_out=sib_out,
            )
            assert n_act == 4 and n_trig == 4
            assert sib_out["rows"].shape == (4, 5, tp.BOARD_ROWS)
            added = sib_buf.add_batch(sib_out)
            assert added == 4
            chosen, _ = env.select_boltzmann(q_vals, np.zeros(4, dtype=np.float32), 0.03, 0.4, top_k=5)
            env.step(chosen, auto_reset=False)
    assert sib_buf.size == 5 and sib_buf.total_added == 8  # wrapped cleanly at cap=5

    # DAS buffer round-trip & clear()
    sib_das = tp.SibDiffReplayBuffer(capacity=4, k_pad=5, store_das=True)
    das_pack = sib_buf.sample(2, np.random.default_rng(1))
    das_pack["das"] = np.full((2, 5), tp.DAS_MAX_CHARGE, dtype=np.uint8)
    assert sib_das.add_batch(das_pack) == 2 and sib_das.sample(1, np.random.default_rng(1))["das"].shape == (1, 5)
    sib_das.clear()
    assert sib_das.size == 0

    # 2) Exact V2_diff + partial anchor-mask loss/gradient parity vs reference formula
    rng = np.random.default_rng(9)
    sib_b = sib_buf.sample(3, rng)
    # Inject edge cases: k < k_pad (mask out last 2 slots), terminal dead sibling, and seam payout sibling
    sib_b["valid_mask"][0, 3:] = 0.0
    sib_b["best_j"][0] = 0
    sib_b["term"][1, 2] = 1.0
    sib_b["dead_tie"][1, 2] = float(tp.DEAD_SPAWN_TIEBREAK)
    sib_b["seam_payout"][2, 1] = 2.5

    ret_b = (
        np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16),
        np.array([0, 1, 2, 3], dtype=np.uint8),
        np.array([10, 20, 140, 200], dtype=np.int32),
        np.array([18, 18, 19, 25], dtype=np.int32),
        np.array([30.0, 28.0, 12.0, 3.0], dtype=np.float32),
    )
    anc_mask = np.ones((4, tp.NUM_PIECES), dtype=np.float32)
    anc_mask[:, 1::2] = 0.0  # mask out odd heads to verify zero contribution from masked heads
    anc_v7 = np.zeros((4, tp.NUM_PIECES), dtype=np.float32)
    anc_v7[:, 1::2] = 99.0  # masked poison values must have zero effect
    anc_b = {
        "rows": np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16),
        "lines": np.array([10, 50, 140, 190], dtype=np.int32),
        "level": np.array([18, 18, 19, 24], dtype=np.int32),
        "v7": anc_v7,
        "mask": anc_mask,
    }

    # Reference loss & gradient computation matching distill_2ply.py on identical concatenated forward
    m_ref = tp.build_tabula_rasa_model(
        "rc_xs2", 230, 64, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
    ).to(device)
    m_ref.load_state_dict(model.state_dict())
    m_ref.train()
    model.train()

    in_rows = np.concatenate([ret_b[0], sib_b["rows"].reshape(15, tp.BOARD_ROWS), anc_b["rows"]], axis=0)
    in_lines = np.concatenate([ret_b[2], sib_b["lines"].reshape(15), anc_b["lines"]], axis=0)
    in_level = np.concatenate([ret_b[3], sib_b["level"].reshape(15), anc_b["level"]], axis=0)
    inp_ref = tp.build_raw_inputs(fe, in_rows, in_lines, in_level, 230, device, rem_horizon=230)
    logits_ref = m_ref.head.forward_logits(m_ref._encode_features(inp_ref))
    sel_ref = logits_ref[:4].gather(1, torch.from_numpy(ret_b[1]).long().view(-1, 1, 1).expand(-1, 1, 64)).squeeze(1)
    loss_ret_ref = -(m_ref.head.target_probs(torch.from_numpy(ret_b[4])) * F.log_softmax(sel_ref, dim=-1)).sum(-1).mean()
    lp_dk = F.log_softmax(logits_ref[4:19], dim=-1)
    exp_v7 = (lp_dk.exp() * m_ref.head.centers).sum(-1).clamp(0.0, float(m_ref.head.v_max)).view(3, 5, 7)
    nes_p = tp.get_nes_transition_tensor(device).index_select(0, torch.from_numpy(sib_b["prev_piece"]).long()).unsqueeze(1)
    q_p = torch.from_numpy(sib_b["imm"]) + (1.0 - torch.from_numpy(sib_b["term"])) * (exp_v7 * nes_p).sum(-1) + torch.from_numpy(sib_b["seam_payout"]) + torch.from_numpy(sib_b["dead_tie"])
    bj_t = torch.from_numpy(sib_b["best_j"]).long().unsqueeze(1)
    vm_t = torch.from_numpy(sib_b["valid_mask"])
    not_b = torch.ones_like(vm_t)
    not_b.scatter_(1, bj_t, 0.0)
    pm = vm_t * not_b
    q2_t = torch.from_numpy(sib_b["q2"])
    loss_diff_ref = ((F.huber_loss(q_p - q_p.gather(1, bj_t), q2_t - q2_t.gather(1, bj_t), reduction="none", delta=0.05) / 0.05) * pm).sum() / pm.sum().clamp(min=1.0)
    lp_anc = F.log_softmax(logits_ref[19:], dim=-1)
    tp_anc = m_ref.head.target_probs(torch.from_numpy(anc_v7).clamp(0.0, float(m_ref.head.v_max)).reshape(-1)).view(4, 7, 64)
    loss_anc_ref = (-(tp_anc * lp_anc).sum(-1) * torch.from_numpy(anc_mask)).sum() / torch.from_numpy(anc_mask).sum()
    loss_tot_ref = loss_ret_ref + 2.0 * loss_diff_ref + 0.08 * loss_anc_ref
    loss_tot_ref.backward()

    # Single zero-LR step to inspect exact unstepped losses & parameter gradients from train_step_v2diff
    opt_zero = torch.optim.SGD(model.parameters(), lr=0.0)
    tot_l, ret_l, diff_l, anc_l = tp.train_step_v2diff(
        model, fe, opt_zero, ret_b, 230, device, False, 0.0,
        sib_batch=sib_b, diff_weight=2.0, diff_delta=0.05,
        anchor_batch=anc_b, anchor_weight=0.08, rem_horizon=230,
    )
    assert abs(tot_l - float(loss_tot_ref.item())) < 1e-6
    assert abs(ret_l - float(loss_ret_ref.item())) < 1e-6
    assert abs(diff_l - float(loss_diff_ref.item())) < 1e-6
    assert abs(anc_l - float(loss_anc_ref.item())) < 1e-6
    for (n1, p1), (_, p2) in zip(model.named_parameters(), m_ref.named_parameters()):
        if p1.grad is not None and p2.grad is not None:
            gdiff = float((p1.grad - p2.grad).abs().max().item())
            assert gdiff < 1e-5, f"Grad mismatch on {n1}: {gdiff}"

    # Verify diff-only, anchor-only, and parent-offset invariance of V2_diff
    opt_a = torch.optim.AdamW(model.parameters(), lr=1e-4)
    _, _, d_only, a_zero = tp.train_step_v2diff(
        model, fe, opt_a, ret_b, 230, device, False, 1.0,
        sib_batch=sib_b, diff_weight=2.0, diff_delta=0.05, rem_horizon=230,
    )
    assert d_only >= 0.0 and a_zero == 0.0
    _, _, d_zero, a_only = tp.train_step_v2diff(
        model, fe, opt_a, ret_b, 230, device, False, 1.0,
        anchor_batch=anc_b, anchor_weight=0.08, rem_horizon=230,
    )
    assert d_zero == 0.0 and a_only > 0.0

    sib_shifted = {k: v.copy() for k, v in sib_b.items()}
    sib_shifted["q2"] = sib_shifted["q2"] + 5.0
    m_copy = tp.build_tabula_rasa_model(
        "rc_xs2", 230, 64, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
    ).to(device)
    m_copy.load_state_dict(model.state_dict())
    opt2 = torch.optim.AdamW(m_copy.parameters(), lr=1e-4)
    _, _, diff_a, _ = tp.train_step_v2diff(
        model, fe, opt_a, ret_b, 230, device, False, 1.0,
        sib_batch=sib_b, diff_weight=2.0, diff_delta=0.05, rem_horizon=230,
    )
    _, _, diff_b, _ = tp.train_step_v2diff(
        m_copy, fe, opt2, ret_b, 230, device, False, 1.0,
        sib_batch=sib_shifted, diff_weight=2.0, diff_delta=0.05, rem_horizon=230,
    )
    assert abs(diff_a - diff_b) < 1e-6, f"V2_diff not invariant to parent offset: {diff_a} vs {diff_b}"

    # 2b) filter_anchor_dead_only unit test (mixed alive/dead heads, pure-alive dropped, DAS lockstep, error on <2 dead)
    import distill_2ply as d2
    anc_mixed = {
        "b_rows": np.arange(4 * tp.BOARD_ROWS, dtype=np.uint16).reshape(4, tp.BOARD_ROWS),
        "b_lines": np.array([10, 50, 140, 180], dtype=np.int16),
        "b_level": np.array([18, 18, 19, 24], dtype=np.uint8),
        "b_v7": np.array([
            [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0],  # all alive -> dropped
            [0.0, 12.0, 0.0, 15.0, 0.0, 0.0, 0.0],       # mixed -> only masked dead heads kept
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],         # all dead -> kept
            [5.0, 0.0, 5.0, 5.0, 5.0, 5.0, 5.0],         # dead head is unmasked -> dropped
        ], dtype=np.float32),
        "b_v7_mask": np.array([
            [1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1],
            [1, 0, 1, 1, 1, 1, 1],
        ], dtype=np.uint8),
        "b_source": np.array([0, 0, 1, 0], dtype=np.uint8),
        "b_das": np.array([1, 5, 16, 8], dtype=np.uint8),
    }
    anc_dead = d2.filter_anchor_dead_only(anc_mixed)
    assert anc_dead["b_rows"].shape == (2, tp.BOARD_ROWS)
    assert np.array_equal(anc_dead["b_lines"], np.array([50, 140], dtype=np.int16))
    assert np.array_equal(anc_dead["b_das"], np.array([5, 16], dtype=np.uint8))
    assert np.array_equal(anc_dead["b_source"], np.array([0, 1], dtype=np.uint8))
    assert anc_dead["b_v7"].dtype == np.float32 and anc_dead["b_v7_mask"].dtype == np.uint8
    assert np.all(anc_dead["b_v7"] == 0.0)
    assert int((anc_dead["b_v7_mask"] > 0).sum()) == 9  # 2 from board 1 + 7 from board 2
    assert np.array_equal(anc_dead["b_v7_mask"][0], np.array([1, 0, 1, 0, 0, 0, 0], dtype=np.uint8))
    for bad_anc in (
        {**anc_mixed, "b_v7": np.ones((4, 7), dtype=np.float32)},  # 0 surviving
        {**anc_mixed, "b_v7": np.vstack([np.ones((3, 7), dtype=np.float32), np.zeros((1, 7), dtype=np.float32)])},  # 1 surviving
        {**anc_mixed, "b_v7": np.zeros((3, 7), dtype=np.float32), "b_v7_mask": np.ones((3, 7), dtype=np.uint8)},  # row mismatch
    ):
        try:
            d2.filter_anchor_dead_only(bad_anc)
            raise AssertionError("Expected ValueError for invalid/insufficient dead anchor")
        except ValueError:
            pass
    try:
        d2.validate_distill_args(d2.build_arg_parser().parse_args(["--run-name", "t", "--harvest-path", "x.npz", "--model-size", "s", "--fixed-level", "--max-lines", "100", "--num-bins", "160", "--anchor-dead-only"]))
        raise AssertionError("Expected distill_2ply ValueError for --anchor-dead-only without --anchor-npz")
    except ValueError:
        pass

    # 3) End-to-end subprocess CLI smoke test (full_2ply + V2_diff + dead-only anchor + bursts + no ema_opt*.pt)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        anc_p = td_p / "tiny_anc.npz"
        anc_meta_p = td_p / "tiny_anc.meta.json"
        n_anc = 20
        b_v7_anc = np.zeros((n_anc, tp.NUM_PIECES), dtype=np.float32)
        b_v7_anc[:8, :] = 15.0  # pure alive boards (must be filtered out by --anchor-dead-only)
        b_v7_anc[8:14, :3] = 12.0  # mixed boards (only dead heads 3..6 kept)
        np.savez(
            anc_p,
            b_rows=np.zeros((n_anc, tp.BOARD_ROWS), dtype=np.uint16),
            b_lines=np.linspace(0, 220, n_anc, dtype=np.int16),
            b_level=np.where(np.linspace(0, 220, n_anc) < 130, 18, 19).astype(np.uint8),
            b_v7=b_v7_anc,
            b_v7_mask=np.ones((n_anc, tp.NUM_PIECES), dtype=np.uint8),
            b_source=np.array([0] * 14 + [1] * 6, dtype=np.uint8),
        )
        anc_meta_p.write_text(
            json.dumps({
                "mode": "unified",
                "max_lines": 230,
                "rem_horizon": 230,
                "start_level": 18,
                "fixed_level": False,
                "base_lines": 0,
                "input_speed": "10hz",
                "use_das_globals": False,
                "stationary": False,
                "seed": 610001,
            }),
            encoding="utf-8",
        )
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--suite-name", "smoke_online_v2diff",
            "--out-dir", td,
            "--arms", "u230:-1",
            "--model-size", "rc_xs2",
            "--value-mode", "next_piece",
            "--start-level", "18",
            "--no-fixed-level",
            "--base-lines", "0",
            "--max-lines", "230",
            "--rem-horizon", "230",
            "--num-bins", "64",
            "--search-mode", "full_2ply",
            "--ply2-top-k", "5",
            "--ply2-max-pairs-chunk", "64",
            "--diff-weight", "2.0",
            "--diff-delta", "0.05",
            "--diff-batch-dec", "4",
            "--sib-replay-capacity", "512",
            "--anchor-npz", str(anc_p),
            "--anchor-weight", "0.08",
            "--anchor-batch", "4",
            "--anchor-dead-only",
            "--td-lambda", "0.99",
            "--regret-scale", "1.0",
            "--burst-game-frac", "0.25",
            "--dead-cand-max-per-tick", "2",
            "--num-games", "8",
            "--max-pieces", "80",
            "--eval-max-pieces", "60",
            "--scaffold-opt-steps", "0",
            "--max-opt-steps", "3",
            "--eval-every-opt", "3",
            "--eval-games", "4",
            "--final-eval-games", "4",
            "--replay-capacity", "512",
            "--min-replay", "16",
            "--batch-size", "8",
            "--ema-flush-min", "16",
            "--replay-ratio", "4.0",
            "--seed", "42001",
            "--skip-final-shootout",
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        assert "dead_only:12b/66h" in proc.stdout, f"Expected dead_only banner in stdout:\n{proc.stdout}"
        run_d = td_p / "smoke_online_v2diff" / "u230"
        assert (run_d / "latest.pt").is_file() and (run_d / "best_ema.pt").is_file()
        assert list(run_d.glob("ema_opt*.pt")) == [], "Intermediate ema_opt*.pt checkpoints must not be written"
        ck_lat = torch.load(run_d / "latest.pt", map_location="cpu", weights_only=False)
        assert ck_lat.get("anchor_dead_only") is True
        lines_m = [json.loads(x) for x in (run_d / "metrics.jsonl").read_text().splitlines() if x.strip()]
        assert len(lines_m) >= 2
        last_rec = lines_m[-1]
        assert "mean_ret_loss" in last_rec and "mean_diff_loss" in last_rec and "mean_anc_loss" in last_rec
        assert "anc_val" in last_rec and last_rec["sib_replay_size"] > 0
        assert set(last_rec["l18_empty_lines"].keys()) == {"L0", "L60", "L130", "L160", "L190", "L220"}
        assert all(math.isfinite(float(v)) for v in last_rec["l18_empty_lines"].values())


def test_band_stratified_replay_and_validation() -> None:
    """Verifies unified --replay-bands 4-ring routing (main/endgame/burst/reach), event caps, DAS, CLI, and smoke."""
    rng = np.random.default_rng(123)
    buf = tp.BandStratifiedReplayBuffer(
        capacities={"main": 64, "endgame": 64, "burst": 64, "reach": 64},
        band_fracs={"endgame": 0.25, "burst": 0.15, "reach": 0.10},
        endgame_min_line=200,
        store_das=True,
    )
    assert buf.capacity == 256
    # 6 boards:
    #   [0]=main (L199, no flags)
    #   [1]=endgame (L200, no flags)
    #   [2]=endgame precedence over reach & burst (L210, both flags True)
    #   [3]=reach precedence over burst (L50, reach=True, burst=True)
    #   [4]=burst (L60, burst=True, reach=False)
    #   [5]=main (L70, no flags)
    rows = np.zeros((6, tp.BOARD_ROWS), dtype=np.uint16)
    rows[0, 4] = 1
    rows[1:, 16:] = 1
    piece = np.array([0, 1, 2, 3, 4, 5], dtype=np.uint8)
    lines = np.array([199, 200, 210, 50, 60, 70], dtype=np.int32)
    level = np.array([19, 19, 19, 18, 18, 18], dtype=np.int32)
    target = np.array([10.0, 5.0, 0.0, 2.0, 1.0, 9.0], dtype=np.float32)
    das = np.array([16, 15, 14, 8, 4, 16], dtype=np.uint8)
    is_burst = np.array([False, False, True, True, True, False], dtype=np.bool_)
    is_reach = np.array([False, False, True, True, False, False], dtype=np.bool_)

    # Empty add_batch is a no-op; empty sample raises RuntimeError.
    buf.add_batch(rows[:0], piece[:0], lines[:0], level[:0], target[:0], das=das[:0], is_burst=is_burst[:0], is_reach=is_reach[:0])
    assert buf.size == 0
    try:
        buf.sample(4, rng)
        raise AssertionError("Expected RuntimeError on empty sample")
    except RuntimeError:
        pass

    # Warmup fallback when only main is populated.
    buf.add_batch(rows[:1], piece[:1], lines[:1], level[:1], target[:1], das=das[:1])
    b0 = buf.sample(20, rng)
    assert len(b0) == 6 and b0[0].shape == (20, tp.BOARD_ROWS) and np.all(b0[4] == 10.0)

    # Routing precedence + warmup cap (main=2, endgame=2<5, burst=1<3, reach=1<2 -> total=6 < 20).
    buf.add_batch(rows[1:], piece[1:], lines[1:], level[1:], target[1:], das=das[1:], is_burst=is_burst[1:], is_reach=is_reach[1:])
    assert buf.size == 6 and buf.total_added == 6
    assert buf.band_sizes() == {"main": 2, "endgame": 2, "burst": 1, "reach": 1}
    b_cap = buf.sample(20, rng)
    assert int(((b_cap[2] == 199) | (b_cap[2] == 70)).sum()) == 16  # 10 + 3 + 2 + 1
    assert int((b_cap[2] >= 200).sum()) == 2
    assert int((b_cap[2] == 60).sum()) == 1
    assert int((b_cap[2] == 50).sum()) == 1

    # Once all rings exceed their quota (20 -> 10 main / 5 endgame / 3 burst / 2 reach).
    for _ in range(5):
        buf.add_batch(rows, piece, lines, level, target, das=das, is_burst=is_burst, is_reach=is_reach)
    b1 = buf.sample(20, rng)
    assert int(((b1[2] == 199) | (b1[2] == 70)).sum()) == 10
    assert int((b1[2] >= 200).sum()) == 5
    assert int((b1[2] == 60).sum()) == 3
    assert int((b1[2] == 50).sum()) == 2
    # Confirm DAS column stays aligned with routed rows.
    assert np.all(b1[5][b1[2] == 60] == 4)
    assert np.all(b1[5][b1[2] == 50] == 8)
    assert np.all(b1[5][(b1[2] == 199) | (b1[2] == 70)] == 16)

    # Atomic validation: NaN target, bad das, bad bool masks, shape mismatches leave all rings untouched.
    prev_sz = buf.band_sizes()
    bad_t = target.copy(); bad_t[4] = float("nan")
    try:
        buf.add_batch(rows, piece, lines, level, bad_t, das=das, is_burst=is_burst, is_reach=is_reach)
        raise AssertionError("Expected RuntimeError for NaN target")
    except RuntimeError:
        pass
    for bad_call in (
        lambda: buf.add_batch(rows, piece, lines, level, target, das=np.array([0, 0, 0, 0, 0, 99], dtype=np.uint8)),
        lambda: buf.add_batch(rows, piece, lines, level, target, das=np.zeros(6, dtype=np.float32)),
        lambda: buf.add_batch(rows, piece, lines, level, target, das=das[:4]),
        lambda: buf.add_batch(rows, piece, lines, level, target.reshape(-1, 1), das=das),
        lambda: buf.add_batch(rows[:, :10], piece, lines, level, target, das=das),
        lambda: buf.add_batch(rows, piece[:4], lines, level, target, das=das),
        lambda: buf.add_batch(rows, piece, lines, level, target, das=das, is_burst=is_burst[:4]),
        lambda: buf.add_batch(rows, piece, lines, level, target, das=das, is_reach=is_reach.astype(np.uint8)),
        lambda: buf.add_batch(rows, piece, lines, level, target, das=das, is_reach=[False] * 6),  # type: ignore[arg-type]
    ):
        try:
            bad_call()
            raise AssertionError("Expected ValueError for invalid add_batch input")
        except ValueError:
            pass
    assert buf.band_sizes() == prev_sz

    # Asymmetric warmup: main=1 < quota=10 spills deficit=9 round-robin across (endgame, burst, reach) -> (8, 6, 5).
    buf_asym = tp.BandStratifiedReplayBuffer(
        capacities={"main": 64, "endgame": 64, "burst": 64, "reach": 64},
        band_fracs={"endgame": 0.25, "burst": 0.15, "reach": 0.10},
        endgame_min_line=200,
        store_das=True,
    )
    buf_asym.add_batch(rows[:1], piece[:1], lines[:1], level[:1], target[:1], das=das[:1])
    for _ in range(10):
        buf_asym.add_batch(rows[1:5], piece[1:5], lines[1:5], level[1:5], target[1:5], das=das[1:5], is_burst=is_burst[1:5], is_reach=is_reach[1:5])
    assert buf_asym.band_sizes() == {"main": 1, "endgame": 20, "burst": 10, "reach": 10}
    b_asym = buf_asym.sample(20, rng)
    assert int((b_asym[2] == 199).sum()) == 1
    assert int((b_asym[2] >= 200).sum()) == 8
    assert int((b_asym[2] == 60).sum()) == 6
    assert int((b_asym[2] == 50).sum()) == 5

    # raw_sum > batch_size trims targets before capping at ring size (empty reach does not trim healthy burst).
    buf_trim = tp.BandStratifiedReplayBuffer(
        capacities={"main": 32, "endgame": 32, "burst": 32, "reach": 32},
        band_fracs={"endgame": 0.35, "burst": 0.35, "reach": 0.29},
        endgame_min_line=200,
        store_das=False,
    )
    buf_trim.add_batch(rows[1:2], piece[1:2], lines[1:2], level[1:2], target[1:2])
    buf_trim.add_batch(rows[4:5], piece[4:5], lines[4:5], level[4:5], target[4:5], is_burst=np.array([True]))
    buf_trim.add_batch(rows[0:1], piece[0:1], lines[0:1], level[0:1], target[0:1])
    # batch_size=2: raw targets (endgame=1, burst=1, reach=1) -> raw_sum=3 > 2; trims reach to 0, keeps endgame=1, burst=1.
    b_tr = buf_trim.sample(2, rng)
    assert int((b_tr[2] >= 200).sum()) == 1 and int((b_tr[2] == 60).sum()) == 1

    # store_das mismatch & invalid batch_size errors.
    buf_nd = tp.BandStratifiedReplayBuffer(
        capacities={"main": 32, "endgame": 32}, band_fracs={"endgame": 0.25}, endgame_min_line=200, store_das=False
    )
    for fn in (
        lambda: buf.add_batch(rows[:1], piece[:1], lines[:1], level[:1], target[:1]),
        lambda: buf_nd.add_batch(rows[:1], piece[:1], lines[:1], level[:1], target[:1], das=das[:1]),
        lambda: buf.sample(0, rng),
    ):
        try:
            fn()
            raise AssertionError("Expected ValueError")
        except ValueError:
            pass

    # Inactive bands are not allocated at all (exact capacity parity) and rows fall back to active rings / main.
    buf_reach_only = tp.BandStratifiedReplayBuffer(
        capacities={"main": 100, "reach": 28},
        band_fracs={"reach": 0.10},
        endgame_min_line=200,
        store_das=False,
    )
    assert buf_reach_only.capacity == 128 and list(buf_reach_only.rings.keys()) == ["main", "reach"]
    buf_reach_only.add_batch(rows, piece, lines, level, target, is_burst=is_burst, is_reach=is_reach)
    assert buf_reach_only.band_sizes() == {"main": 4, "reach": 2}
    # main==0 fallback when only reach is populated.
    buf_reach_only.clear()
    buf_reach_only.add_batch(rows[2:4], piece[2:4], lines[2:4], level[2:4], target[2:4], is_reach=is_reach[2:4])
    b_ro = buf_reach_only.sample(10, rng)
    assert np.all((b_ro[2] == 210) | (b_ro[2] == 50))

    # Event-capped _episode_band_masks: burst caps at last_burst + burst_tail; reach caps at reach_window.
    ep_reg_long = np.zeros(50, dtype=np.float32)
    ep_reg_long[10:13] = tp.BURST_REGRET_SENTINEL
    mb_l, mr_l = tp.PendingEpisodeQueue._episode_band_masks(ep_reg_long, 50, False, burst_tail=5, reach_window=6)
    assert not bool(np.any(mr_l))
    assert int(mb_l.sum()) == 8 and bool(np.all(mb_l[10:18])) and not bool(np.any(mb_l[:10])) and not bool(np.any(mb_l[18:]))
    mb_r, mr_r = tp.PendingEpisodeQueue._episode_band_masks(np.zeros(50, dtype=np.float32), 50, True, burst_tail=5, reach_window=6)
    assert not bool(np.any(mb_r))
    assert int(mr_r.sum()) == 6 and bool(np.all(mr_r[:6])) and not bool(np.any(mr_r[6:]))
    # first_burst >= keep yields all-False burst mask.
    ep_reg_tail = np.array([0.0, 0.0, 0.0, tp.BURST_REGRET_SENTINEL], dtype=np.float32)
    mb_t, mr_t = tp.PendingEpisodeQueue._episode_band_masks(ep_reg_tail, 3, False)
    assert not bool(np.any(mb_t)) and not bool(np.any(mr_t))
    # from_start_pool=True with organic burst inside AND after reach_window populates both masks
    # (add_batch precedence keeps reach > burst in [0, reach_window) while post-window bursts route to burst!).
    ep_reg_both = np.zeros(30, dtype=np.float32)
    ep_reg_both[2] = tp.BURST_REGRET_SENTINEL
    ep_reg_both[15] = tp.BURST_REGRET_SENTINEL
    mb_b, mr_b = tp.PendingEpisodeQueue._episode_band_masks(ep_reg_both, 30, True, burst_tail=5, reach_window=6)
    assert int(mr_b.sum()) == 6 and bool(np.all(mr_b[:6]))
    assert bool(mb_b[2]) and bool(mb_b[15]) and bool(mb_b[20]) and not bool(mb_b[21])
    # With want_reach=False (burst-only mode on a start-pool episode), m_burst is still populated.
    mb_bo, mr_bo = tp.PendingEpisodeQueue._episode_band_masks(ep_reg_both, 30, True, burst_tail=5, reach_window=6, want_burst=True, want_reach=False)
    assert not bool(np.any(mr_bo)) and bool(mb_bo[2]) and bool(mb_bo[15])

    # End-to-end PendingEpisodeQueue.flush_to_replay -> 4-ring BandStratifiedReplayBuffer (prev_piece + next_piece).
    for vm_flush in ("prev_piece", "next_piece"):
        m_fl = tp.build_tabula_rasa_model("rc_xs2", 230, 32, value_mode=vm_flush).to("cpu").eval()
        fe_fl = tp.BoardFeatureExtractor()
        rb_fl = tp.BandStratifiedReplayBuffer(
            capacities={"main": 64, "endgame": 64, "burst": 64, "reach": 64},
            band_fracs={"endgame": 0.25, "burst": 0.15, "reach": 0.10},
            endgame_min_line=200,
            store_das=False,
        )
        pq_fl = tp.PendingEpisodeQueue()
        # Ep 1: clean (0,1), burst (2,3), recovery (4..25) — burst_tail=15 caps burst at step 3+15=18 -> 19..25 back to main!
        t1 = 26
        z1 = np.zeros((t1, tp.BOARD_ROWS), dtype=np.uint16)
        rg1 = np.zeros(t1, dtype=np.float32)
        rg1[2:4] = tp.BURST_REGRET_SENTINEL
        tm1 = np.zeros(t1, dtype=np.uint8); tm1[-1] = 1
        pq_fl.push(z1, np.zeros(t1, dtype=np.uint8), np.full(t1, 50, dtype=np.int32), np.full(t1, 18, dtype=np.int32),
                   np.zeros(t1, dtype=np.float32), tm1, rg1, hit_line_cap=False, topped_out=True, next_piece_last=0)
        # Ep 2: start-pool episode (25 steps at L50 + 2 at L205) -> first 20 to reach, 20..24 to main, 25..26 to endgame!
        t2 = 27
        z2 = np.zeros((t2, tp.BOARD_ROWS), dtype=np.uint16)
        l2 = np.full(t2, 50, dtype=np.int32); l2[25:] = 205
        tm2 = np.zeros(t2, dtype=np.uint8); tm2[-1] = 1
        pq_fl.push(z2, np.zeros(t2, dtype=np.uint8), l2, np.full(t2, 18, dtype=np.int32),
                   np.zeros(t2, dtype=np.float32), tm2, np.zeros(t2, dtype=np.float32),
                   hit_line_cap=False, topped_out=True, next_piece_last=0, from_start_pool=True)
        flushed_n = pq_fl.flush_to_replay(
            m_fl, fe_fl, rb_fl, max_lines=230, td_lambda=0.92, regret_scale=0.15,
            device=torch.device("cpu"), max_batch=32, use_bf16=False, value_mode=vm_flush,
        )
        # Ep 1: km drops steps 1 and 2 (before burst 2 & 3) -> 24 kept: step 0->main, steps 3..18 (16)->burst, steps 19..25 (7)->main
        # Ep 2: 27 kept: steps 0..19 (20)->reach, steps 20..24 (5)->main, steps 25..26 (2)->endgame
        assert flushed_n == 51, f"[{vm_flush}] Expected 51, got {flushed_n}"
        assert rb_fl.band_sizes() == {"main": 13, "endgame": 2, "burst": 16, "reach": 20}, f"[{vm_flush}] {rb_fl.band_sizes()}"

    # Partial band sets through flush_to_replay (burst-only, reach-only, endgame-only).
    m_p = tp.build_tabula_rasa_model("rc_xs2", 230, 32, value_mode="next_piece").to("cpu").eval()
    fe_p = tp.BoardFeatureExtractor()
    for p_caps, p_fracs, exp_sz in (
        ({"main": 64, "burst": 64}, {"burst": 0.15}, {"main": 35, "burst": 16}),
        ({"main": 64, "reach": 64}, {"reach": 0.10}, {"main": 31, "reach": 20}),
        ({"main": 64, "endgame": 64}, {"endgame": 0.25}, {"main": 49, "endgame": 2}),
    ):
        rb_p = tp.BandStratifiedReplayBuffer(capacities=p_caps, band_fracs=p_fracs, endgame_min_line=200, store_das=False)
        pq_p = tp.PendingEpisodeQueue()
        t1 = 26
        rg1 = np.zeros(t1, dtype=np.float32); rg1[2:4] = tp.BURST_REGRET_SENTINEL
        tm1 = np.zeros(t1, dtype=np.uint8); tm1[-1] = 1
        pq_p.push(np.zeros((t1, tp.BOARD_ROWS), dtype=np.uint16), np.zeros(t1, dtype=np.uint8), np.full(t1, 50, dtype=np.int32),
                  np.full(t1, 18, dtype=np.int32), np.zeros(t1, dtype=np.float32), tm1, rg1, False, True, next_piece_last=0)
        t2 = 27
        l2 = np.full(t2, 50, dtype=np.int32); l2[25:] = 205
        tm2 = np.zeros(t2, dtype=np.uint8); tm2[-1] = 1
        pq_p.push(np.zeros((t2, tp.BOARD_ROWS), dtype=np.uint16), np.zeros(t2, dtype=np.uint8), l2,
                  np.full(t2, 18, dtype=np.int32), np.zeros(t2, dtype=np.float32), tm2, np.zeros(t2, dtype=np.float32),
                  False, True, next_piece_last=0, from_start_pool=True)
        pq_p.flush_to_replay(m_p, fe_p, rb_p, 230, 0.92, 0.15, torch.device("cpu"), 32, False, value_mode="next_piece")
        assert rb_p.band_sizes() == exp_sz, f"Partial {p_fracs}: got {rb_p.band_sizes()}, expected {exp_sz}"

    # Direct __init__ & parser validation checks.
    for bad_init in (
        dict(capacities={"main": 0, "reach": 4}, band_fracs={"reach": 0.1}, endgame_min_line=10),
        dict(capacities={"main": 4, "reach": 4}, band_fracs={"reach": 0.1}, endgame_min_line=-1),
        dict(capacities={"main": 4}, band_fracs={"reach": 0.1}, endgame_min_line=10),
        dict(capacities={"main": 4, "bad": 4}, band_fracs={"bad": 0.1}, endgame_min_line=10),
        dict(capacities={"main": 4, "reach": 4}, band_fracs={"reach": -0.1}, endgame_min_line=10),
        dict(capacities={"main": 4, "reach": 4}, band_fracs={"reach": float("nan")}, endgame_min_line=10),
        dict(capacities={"main": 4, "endgame": 4, "burst": 4}, band_fracs={"endgame": 0.6, "burst": 0.4}, endgame_min_line=10),
    ):
        try:
            tp.BandStratifiedReplayBuffer(**bad_init)
            raise AssertionError(f"Expected ValueError for {bad_init}")
        except ValueError:
            pass

    assert ma.parse_replay_bands_spec("") == {}
    assert ma.parse_replay_bands_spec("   ") == {}
    assert ma.parse_replay_bands_spec(" reach = 0.10 , endgame = 0.25 ") == {"reach": 0.10, "endgame": 0.25}
    for bad_spec in (",", "endgame", "main=0.5", "foo=0.1", "endgame=0.2,endgame=0.2", "endgame=0", "endgame=-0.1", "endgame=nan", "endgame=inf", "endgame=abc", "endgame=0.6,burst=0.4"):
        try:
            ma.parse_replay_bands_spec(bad_spec)
            raise AssertionError(f"Expected ValueError for --replay-bands={bad_spec!r}")
        except ValueError:
            pass

    # CLI validation checks (stationary, max_lines, burst/reach source requirements, rounding to 0 for active or main).
    for bad_flags, exp_sub in (
        (["--replay-bands", "endgame=0.25", "--max-lines", "30"], "--max-lines > 30"),
        (["--replay-bands", "endgame=0.25", "--stationary", "--fixed-level", "--hl-v-min", "-1.5", "--hl-v-max", "10.0"], "non-stationary"),
        (["--replay-bands", "burst=0.15", "--max-lines", "60"], "--burst-game-frac > 0"),
        (["--replay-bands", "reach=0.10", "--max-lines", "60"], "--start-pool-frac > 0"),
        (["--replay-bands", "endgame=0.0001", "--batch-size", "64", "--max-lines", "60"], "rounds to 0"),
        (["--replay-bands", "endgame=0.49,burst=0.49", "--batch-size", "4", "--max-lines", "60", "--burst-game-frac", "0.2"], "leave 0 samples for 'main'"),
    ):
        a = ma.build_arg_parser().parse_args(["--suite-name", "ut_band_bad", "--arms", "c0:0", "--model-size", "s", "--value-mode", "next_piece", "--fixed-level", "--num-bins", "128", *bad_flags])
        try:
            ma.validate_multi_args(a)
            raise AssertionError(f"Expected ValueError for {bad_flags}")
        except ValueError as exc:
            assert exp_sub in str(exc), f"Expected {exp_sub!r} in {str(exc)!r}"

    # Verify burst-only works with --stationary, and reach validates < 1.0 start-pool-frac.
    a_ok = ma.build_arg_parser().parse_args([
        "--suite-name", "ut_band_ok", "--arms", "c0:0",
        "--model-size", "s", "--value-mode", "next_piece", "--num-bins", "128",
        "--stationary", "--fixed-level", "--hl-v-min", "-1.5", "--hl-v-max", "10.0",
        "--replay-bands", "burst=0.15", "--burst-game-frac", "0.2",
    ])
    ma.validate_multi_args(a_ok)
    with tempfile.TemporaryDirectory() as td_sp:
        sp_p = Path(td_sp) / "sp.npz"
        np.savez(
            sp_p,
            rows=np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16),
            lines=np.zeros(2, dtype=np.int32),
            prev_piece=np.zeros(2, dtype=np.uint8),
        )
        a_sp = ma.build_arg_parser().parse_args([
            "--suite-name", "ut_band_sp_ok", "--arms", "c0:0",
            "--model-size", "s", "--value-mode", "next_piece", "--fixed-level", "--num-bins", "128",
            "--max-lines", "60", "--scaffold-opt-steps", "0",
            "--replay-bands", "reach=0.10", "--start-pool-frac", "0.05", "--start-pool-npz", str(sp_p),
        ])
        ma.validate_multi_args(a_sp)
        a_sp_full = ma.build_arg_parser().parse_args([
            "--suite-name", "ut_band_sp_bad", "--arms", "c0:0",
            "--model-size", "s", "--value-mode", "next_piece", "--fixed-level", "--num-bins", "128",
            "--max-lines", "60", "--scaffold-opt-steps", "0",
            "--replay-bands", "reach=0.10", "--start-pool-frac", "1.0", "--start-pool-npz", str(sp_p),
        ])
        try:
            ma.validate_multi_args(a_sp_full)
            raise AssertionError("Expected ValueError for --start-pool-frac 1.0 with reach band")
        except ValueError as exc:
            assert "--start-pool-frac < 1.0" in str(exc), f"Unexpected error: {exc}"

    # End-to-end tiny smoke run verifying bands(...) banner, arm_name preservation in config.json,
    # and replay_band_sizes in latest.pt & metrics.jsonl.
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sp_p = td_p / "reach_smoke.npz"
        np.savez(
            sp_p,
            rows=np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16),
            lines=np.array([10, 20, 30, 40], dtype=np.int32),
            prev_piece=np.zeros(4, dtype=np.uint8),
        )
        cmd = [
            sys.executable, str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--suite-name", "smoke_band_replay", "--out-dir", str(td_p),
            "--arms", "c0:0", "--model-size", "rc_xs2", "--value-mode", "next_piece",
            "--start-level", "18", "--fixed-level", "--max-lines", "60", "--num-bins", "128", "--num-games", "8",
            "--batch-size", "16", "--min-replay", "32", "--replay-capacity", "512",
            "--ema-flush-min", "16", "--replay-bands", "endgame=0.25,burst=0.15,reach=0.10",
            "--burst-game-frac", "0.3", "--start-pool-frac", "0.25", "--start-pool-npz", str(sp_p),
            "--dead-cand-max-per-tick", "4",
            "--max-opt-steps", "2", "--scaffold-opt-steps", "0", "--eval-every-opt", "2", "--eval-games", "4", "--final-eval-games", "4",
            "--overwrite",
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        assert "bands(endgame=0.25@L30+,burst=0.15,reach=0.10)" in proc.stdout, f"Missing bands banner:\n{proc.stdout}"
        cfg = json.loads((td_p / "smoke_band_replay" / "c0" / "config.json").read_text(encoding="utf-8"))
        assert cfg["arm_name"] == "c0", f"arm_name corrupted by loop variable shadowing: {cfg['arm_name']!r}"
        ck = torch.load(td_p / "smoke_band_replay" / "c0" / "latest.pt", map_location="cpu", weights_only=False)
        assert ck["replay_bands"] == "endgame=0.25,burst=0.15,reach=0.10"
        assert isinstance(ck["replay_band_sizes"], dict) and set(ck["replay_band_sizes"].keys()) == {"main", "endgame", "burst", "reach"}
        metrics_lines = (td_p / "smoke_band_replay" / "c0" / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
        m_last = json.loads(metrics_lines[-1])
        assert m_last["replay_band_sizes"] == ck["replay_band_sizes"]
        assert sum(m_last["replay_band_sizes"].values()) == m_last["replay_size"]


def test_route4b_reset_head_freeze_trunk_and_frozen_actor() -> None:
    import json
    import subprocess
    import sys
    import tempfile

    # Validation guards: reset/freeze require non-none --init-ckpts and td_lambda=1.0; frozen-actor rejects cross-regime and missing files.
    for bad_cli in (
        ["--model-size", "rc_xs2", "--value-mode", "next_piece", "--no-fixed-level", "--max-lines", "60", "--num-bins", "32", "--reset-value-head"],
        ["--model-size", "rc_xs2", "--value-mode", "next_piece", "--no-fixed-level", "--max-lines", "60", "--num-bins", "32", "--freeze-trunk"],
        ["--arms", "c0:0,c9:9", "--init-ckpts", f"c0:{__file__},c9:none", "--model-size", "rc_xs2", "--value-mode", "next_piece", "--no-fixed-level", "--max-lines", "60", "--num-bins", "32", "--reset-value-head"],
        ["--arms", "c9:9", "--init-ckpts", f"c9:{__file__}", "--model-size", "rc_xs2", "--value-mode", "next_piece", "--no-fixed-level", "--max-lines", "60", "--num-bins", "32", "--reset-value-head", "--td-lambda", "0.95"],
        ["--arms", "c9:9", "--init-ckpts", f"c9:{__file__}", "--model-size", "rc_xs2", "--value-mode", "next_piece", "--no-fixed-level", "--max-lines", "60", "--num-bins", "32", "--frozen-actor-ckpt", __file__, "--allow-cross-regime-init"],
        ["--model-size", "rc_xs2", "--value-mode", "next_piece", "--no-fixed-level", "--max-lines", "60", "--num-bins", "32", "--frozen-actor-ckpt", "/tmp/nonexistent_actor_ckpt.pt"],
    ):
        a = ma.build_arg_parser().parse_args(bad_cli)
        try:
            ma.validate_multi_args(a)
            raise AssertionError(f"Expected error for {bad_cli}")
        except (ValueError, FileNotFoundError):
            pass
    # das_qt_rt18 accepts --frozen-actor-ckpt via unified search_model routing.
    ma.validate_multi_args(
        ma.build_arg_parser().parse_args(
            ["--model-size", "rc_xs2", "--value-mode", "next_piece", "--input-speed", "das_qt_rt18", "--no-fixed-level", "--max-lines", "60", "--num-bins", "32", "--frozen-actor-ckpt", __file__]
        )
    )

    # Exact uniform neutral prior after reset_value_head.
    m = tp.build_tabula_rasa_model(
        "rc_xs2", 60, 32, start_level=18, fixed_level=False, base_lines=0,
        value_mode="next_piece", stationary=False, use_das_globals=True, das_encoding="scalar1",
    ).eval()
    actor_m = tp.build_tabula_rasa_model(
        "rc_xs2", 60, 32, start_level=18, fixed_level=False, base_lines=0,
        value_mode="next_piece", stationary=False, use_das_globals=True, das_encoding="scalar1",
    ).eval()
    ma.reset_value_head(m)
    with torch.no_grad():
        h = torch.randn(4, m.fc_dim)
        lg = m.head.forward_logits(h)
        assert torch.allclose(lg, torch.zeros_like(lg))
        exp_mid = 0.5 * (float(m.head.v_min) + float(m.head.v_max))
        ev = m.head.expected_from_logits(lg)
        assert torch.allclose(ev, torch.full_like(ev, exp_mid), atol=1e-4)

    # End-to-end CLI smoke test: reset head + freeze trunk + distinct frozen 2-ply actor + td_lambda=1.0 + V2_diff.
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        init_p = td_p / "init.pt"
        actor_p = td_p / "actor.pt"
        init_sd = m.state_dict()
        # Use non-dyadic BN running stats so any fp32 EMA blending drift is caught immediately.
        for k in list(init_sd.keys()):
            if "running_mean" in k:
                init_sd[k] = torch.full_like(init_sd[k], 0.1234567)
            elif "running_var" in k:
                init_sd[k] = torch.full_like(init_sd[k], 1.3456789)
        base_meta = {
            "model_size": "rc_xs2", "value_mode": "next_piece", "input_speed": "das_qt",
            "das_encoding": "scalar1", "global_dim": 7, "use_das_globals": True,
            "stationary": False, "max_lines": 60, "start_level": 18, "fixed_level": False,
            "base_lines": 0, "rem_horizon": 60, "num_bins": 32,
            "v_min": float(m.head.v_min), "v_max": float(m.head.v_max), "target_well": 9,
        }
        torch.save({**base_meta, "ema_state_dict": init_sd}, init_p)
        torch.save({**base_meta, "ema_state_dict": actor_m.state_dict()}, actor_p)

        cmd = [
            sys.executable, str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--suite-name", "smoke_r4b", "--out-dir", str(td_p), "--arms", "c9:9",
            "--model-size", "rc_xs2", "--value-mode", "next_piece", "--input-speed", "das_qt",
            "--das-encoding", "scalar1", "--no-fixed-level", "--start-level", "18", "--base-lines", "0",
            "--max-lines", "60", "--rem-horizon", "60", "--num-bins", "32",
            "--init-ckpts", f"c9:{init_p}", "--frozen-actor-ckpt", str(actor_p),
            "--reset-value-head", "--freeze-trunk",
            "--search-mode", "full_2ply", "--eval-search-mode", "1ply", "--final-eval-search-mode", "1ply",
            "--ply2-top-k", "3", "--diff-weight", "2.0", "--diff-delta", "0.05", "--diff-batch-dec", "4",
            "--sib-replay-capacity", "128", "--td-lambda", "1.0", "--regret-scale", "0.0",
            "--num-games", "8", "--max-pieces", "20", "--eval-max-pieces", "15",
            "--batch-size", "16", "--min-replay", "32", "--replay-capacity", "512", "--ema-flush-min", "16",
            "--max-opt-steps", "4", "--scaffold-opt-steps", "0", "--eval-every-opt", "4",
            "--eval-games", "4", "--final-eval-games", "4", "--overwrite",
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        assert "reset_head" in proc.stdout and "freeze_trunk" in proc.stdout and "actor=" in proc.stdout
        cfg = json.loads((td_p / "smoke_r4b" / "c9" / "config.json").read_text(encoding="utf-8"))
        assert cfg["reset_value_head"] is True and cfg["freeze_trunk"] is True
        assert cfg["frozen_actor_ckpt_path"] == str(actor_p.resolve())
        ck = torch.load(td_p / "smoke_r4b" / "c9" / "latest.pt", map_location="cpu", weights_only=False)
        assert ck["reset_value_head"] is True and ck["freeze_trunk"] is True
        new_sd = ck["ema_state_dict"]
        # Trunk weights AND non-dyadic BatchNorm running stats must be BIT-IDENTICAL to init_sd.
        for k, v0 in init_sd.items():
            if not k.startswith("head."):
                assert torch.equal(new_sd[k], v0), f"Frozen trunk tensor drifted: {k}"
        # Value head must have updated away from exact zero reset.
        assert not torch.equal(new_sd["head.base_logits.bias"], torch.zeros_like(new_sd["head.base_logits.bias"]))


def test_ret_weight_scaling() -> None:
    torch.manual_seed(7)
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = tp.build_tabula_rasa_model(
        "rc_xs2", 230, 64, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
    ).to(device)
    init_sd = {k: v.clone() for k, v in model.state_dict().items()}
    ret_b = (
        np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16),
        np.array([0, 1, 2, 3], dtype=np.uint8),
        np.array([0, 10, 20, 30], dtype=np.int32),
        np.array([18, 18, 18, 18], dtype=np.int32),
        np.array([10.0, 12.0, 8.0, 15.0], dtype=np.float32),
    )

    def _run(rw: float) -> tuple[float, float, torch.Tensor]:
        model.load_state_dict(init_sd)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0)
        tot_l, ret_l, _, _ = tp.train_step_v2diff(
            model, fe, opt, ret_b, 230, device, False, 1.0, ret_weight=rw, rem_horizon=230,
        )
        g_bias = model.head.base_logits.bias.grad.detach().clone()
        return tot_l, ret_l, g_bias

    tot_1, ret_1, g_1 = _run(1.0)
    tot_q, ret_q, g_q = _run(0.25)
    tot_0, ret_0, g_0 = _run(0.0)
    assert abs(ret_1 - ret_q) < 1e-6 and abs(ret_1 - ret_0) < 1e-6, (ret_1, ret_q, ret_0)
    assert abs(tot_q - 0.25 * ret_1) < 1e-5, (tot_q, ret_1)
    assert abs(tot_0) < 1e-7, tot_0
    assert torch.allclose(g_q, 0.25 * g_1, atol=1e-5, rtol=1e-4)
    assert torch.allclose(g_0, torch.zeros_like(g_0), atol=1e-7)
    for bad in (-0.1, float("nan"), float("inf")):
        try:
            _run(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for ret_weight={bad}")
    # CLI guard: --ret-weight 0.0 without any auxiliary loss must fail validation.
    proc = subprocess.run(
        [
            sys.executable, str(Path(__file__).with_name("run_multi_arm.py")),
            "--suite-name", "bad_ret0", "--out-dir", "/tmp",
            "--arms", "free:-1", "--model-size", "rc_xs2", "--value-mode", "next_piece",
            "--search-mode", "mcts", "--mcts-sims", "8", "--mcts-k-root", "4",
            "--start-level", "18", "--no-fixed-level", "--max-lines", "230", "--num-bins", "64",
            "--ret-weight", "0.0",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode != 0 and "--ret-weight 0.0 requires" in (proc.stdout + proc.stderr), proc.stderr
    proc_dead = subprocess.run(
        [
            sys.executable, str(Path(__file__).with_name("run_multi_arm.py")),
            "--suite-name", "bad_ret0_dead", "--out-dir", "/tmp",
            "--arms", "free:-1", "--model-size", "rc_xs2", "--value-mode", "next_piece",
            "--search-mode", "mcts", "--mcts-sims", "8", "--mcts-k-root", "4",
            "--start-level", "18", "--no-fixed-level", "--max-lines", "230", "--num-bins", "64",
            "--ret-weight", "0.0", "--dead-weight", "0.25", "--dead-batch", "4", "--mcts-dead-max-per-tick", "8",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc_dead.returncode != 0 and "--ret-weight 0.0 requires" in (proc_dead.stdout + proc_dead.stderr), proc_dead.stderr


if __name__ == "__main__":
    test_parse_arms_validation_and_lr_schedule()
    test_overwrite_protection()
    test_l19_30l_hlgauss_bounds_and_two_phase_lockstep()
    test_warmstart_next_piece_init_ckpt_and_selective_2ply()
    test_2ply_self_distillation_stitching_parity_and_cli()
    test_conv_rowcol_rc_m_forward_grad_and_mismatch_guards()
    test_stationary_12hz_l29_inputs_validation_and_smoke()
    test_phase2_seed_frac_and_seed_well_range()
    test_das_qt_l29_validation_and_end_to_end_smoke()
    test_l26_29_das_qt_seam_and_stationary_start_pool_smoke()
    test_online_v2diff_sib_buffer_loss_and_cli_smoke()
    test_band_stratified_replay_and_validation()
    test_route4b_reset_head_freeze_trunk_and_frozen_actor()
    test_ret_weight_scaling()
    print("test_multi_arm PASSED")
