#!/usr/bin/env python3
"""Unit tests for eval_stitched_l26_29.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import deep_search as ds  # noqa: E402
import eval_stitched_l26_29 as es  # noqa: E402
import train_pilot as tp  # noqa: E402


def _make_l29_ckpt(path: Path, **overrides) -> Path:
    m29 = tp.build_tabula_rasa_model(
        "rc_s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
        stationary=True, hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=True,
    )
    payload = {
        "model_size": "rc_s", "value_mode": "next_piece", "input_speed": "das_qt",
        "use_das_globals": True, "global_dim": tp.DAS_GLOBAL_DIM,
        "start_level": 29, "fixed_level": True, "base_lines": 0, "max_lines": 0,
        "num_bins": 128, "stationary": True, "v_min": -1.5, "v_max": 10.0,
        "ema_state_dict": m29.state_dict(),
    }
    payload.update(overrides)
    torch.save(payload, path)
    return path


def _make_l26_ckpt(path: Path, seam_ckpt: str = "", **overrides) -> Path:
    seam_max = 10.0 * (36000.0 / 32400.0) if seam_ckpt else 0.0
    m = tp.build_tabula_rasa_model(
        "rc_s", 30, 160, start_level=26, fixed_level=False, base_lines=200,
        value_mode="next_piece", seam_max_teq=seam_max, use_das_globals=True,
    )
    payload = {
        "model_size": "rc_s", "value_mode": "next_piece", "input_speed": "das_qt",
        "use_das_globals": True, "global_dim": tp.DAS_GLOBAL_DIM,
        "start_level": 26, "fixed_level": False, "base_lines": 200, "max_lines": 30,
        "num_bins": 160, "stationary": False, "seam_ckpt": seam_ckpt,
        "ema_state_dict": m.state_dict(),
    }
    payload.update(overrides)
    torch.save(payload, path)
    return path


def test_stitched_shootout_smoke_and_handoff_stitch() -> None:
    torch.manual_seed(2629)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        l29_p = _make_l29_ckpt(td_p / "l29.pt")
        arm_a_p = _make_l26_ckpt(td_p / "arm_a.pt", seam_ckpt="")
        arm_b_p = _make_l26_ckpt(td_p / "arm_b.pt", seam_ckpt=str(l29_p))

        # Small eval pool starting at lines=29 with an almost-full bottom row so some games cross line 230!
        rows = np.zeros((8, tp.BOARD_ROWS), dtype=np.uint16)
        rows[:6, 19] = np.uint16(0x1FF)
        eval_p = td_p / "eval_8.npz"
        np.savez(
            eval_p,
            rows=rows,
            lines=np.array([29, 29, 29, 29, 29, 29, 0, 0], dtype=np.int32),
            prev_piece=np.array([0, 1, 2, 3, 4, 5, 255, 255], dtype=np.uint8),
            das=np.array([16, 10, 0, 16, 10, 16, 16, 16], dtype=np.uint8),
            stratum=np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.uint8),
        )
        out_json = td_p / "shootout.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "eval_stitched_l26_29.py"),
                "--arm-a", str(arm_a_p),
                "--arm-b", str(arm_b_p),
                "--l29-ckpt", str(l29_p),
                "--eval-pool", str(eval_p),
                "--eval-max-pieces-l26", "40",
                "--eval-max-pieces-l29", "40",
                "--out-json", str(out_json),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        # stdout must be pure parseable JSON (all progress / deep_eval logs go to stderr)
        stdout_data = json.loads(proc.stdout)
        data = json.loads(out_json.read_text())
        assert stdout_data == data
        assert data["status"] == "complete"
        assert data["n_games"] == 8
        assert data["start_lines_min"] == 0 and data["start_lines_max"] == 29
        assert data["arm_a_weights_key"] == "ema_state_dict"
        assert data["arm_b_weights_key"] == "ema_state_dict"
        assert data["l29_weights_key"] == "ema_state_dict"
        assert data["arm_a_seam_ckpt"] == ""
        assert data["arm_b_seam_ckpt"] == str(l29_p.resolve())
        for block in ("l29_1ply", "l29_2ply_k5"):
            assert "total_200_to_topout" in data[block]
            assert "arm_a_l29_telemetry" in data[block]
            assert "arm_b_l29_telemetry" in data[block]
            assert "qt_move_pct" in data[block]["arm_a_l29_telemetry"]
            assert set(data[block]["by_stratum"].keys()) == {"c0", "c9", "messy", "empty"}
        assert "surv229_pct" in data["arm_a_autopsy"] and "surv230_pct" in data["arm_b_autopsy"]
        assert "l26_piece_cap_count" in data["arm_a_autopsy"]
        assert data["arm_a_autopsy"]["handoff_count"] > 0 or data["arm_b_autopsy"]["handoff_count"] > 0
        for key in ("arm_a_autopsy", "arm_b_autopsy"):
            if data[key]["handoff_count"] > 0:
                assert "seam_honesty_audit" in data[key]
                assert "handoff_das_mean" in data[key]
                assert "c0_surv_count" in data[key]
                assert "c0_arrived_c24_count" in data[key]
                assert "c9_surv_count" in data[key]
                assert "c9_arrived_c24_count" in data[key]

        # Also verify --skip-l29-2ply path
        proc_skip = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "eval_stitched_l26_29.py"),
                "--arm-a", str(arm_a_p),
                "--arm-b", str(arm_b_p),
                "--l29-ckpt", str(l29_p),
                "--eval-pool", str(eval_p),
                "--eval-max-pieces-l26", "40",
                "--eval-max-pieces-l29", "40",
                "--skip-l29-2ply",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        skip_data = json.loads(proc_skip.stdout)
        assert skip_data["status"] == "complete"
        assert "l29_1ply" in skip_data and "l29_2ply_k5" not in skip_data


def test_paired_dummy_slot_rng_invariance_and_zero_survivors() -> None:
    device = torch.device("cpu")
    torch.manual_seed(99)
    lib = ds.bind_deep_search_lib(tp.load_env_lib())
    fe = tp.BoardFeatureExtractor().to(device)
    m29 = tp.build_tabula_rasa_model(
        "rc_s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
        stationary=True, hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=True,
    ).to(device)
    m29.eval()
    cfg = ds.DeepSearchConfig("l29_1ply", depth=1)

    n = 6
    ho_rows = np.zeros((n, tp.BOARD_ROWS), dtype=np.uint16)
    ho_piece = np.array([0, 1, 2, 3, 4, 5], dtype=np.uint8)
    ho_das = np.array([16, 10, 0, 16, 10, 16], dtype=np.uint8)

    # Full valid batch vs masked batch (slots 0, 2, 4 dead) for BOTH 1-ply and 2ply_k5:
    # surviving slots 1, 3, 5 must match bit-exact.
    full_valid = np.ones(n, dtype=np.bool_)
    partial_valid = np.array([False, True, False, True, False, True], dtype=np.bool_)
    for test_cfg in (cfg, ds.DeepSearchConfig("l29_2ply_k5", depth=2, k1=5, max_parents_chunk=1024)):
        s_full, tel_full = es.rollout_l29_continuation(
            lib, m29, fe, device, full_valid, ho_rows, ho_piece, ho_das,
            search_cfg=test_cfg, seed=93000000, eval_max_pieces=20,
        )
        s_part, tel_part = es.rollout_l29_continuation(
            lib, m29, fe, device, partial_valid, ho_rows, ho_piece, ho_das,
            search_cfg=test_cfg, seed=93000000, eval_max_pieces=20,
        )
        assert tel_full["n_survivors"] == 6 and tel_part["n_survivors"] == 3
        assert np.all(s_part[~partial_valid] == 0.0)
        assert np.array_equal(s_part[partial_valid], s_full[partial_valid]), (
            f"Dummy slots altered surviving RNG scores ({test_cfg.name}): {s_part[partial_valid]} != {s_full[partial_valid]}"
        )

    # Zero survivors path
    zero_valid = np.zeros(n, dtype=np.bool_)
    s_zero, tel_zero = es.rollout_l29_continuation(
        lib, m29, fe, device, zero_valid, ho_rows, ho_piece, ho_das,
        search_cfg=cfg, seed=93000000, eval_max_pieces=30,
    )
    assert np.all(s_zero == 0.0) and tel_zero["n_survivors"] == 0


def test_handoff_autopsy_zero_survivors_and_well_switch_alignment() -> None:
    device = torch.device("cpu")
    torch.manual_seed(77)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        l29_p = _make_l29_ckpt(td_p / "l29.pt")
        fe = tp.BoardFeatureExtractor().to(device)
        l29_seam = tp.SeamPayoutEvaluator(l29_p, fe, device)

        # 0-survivor autopsy
        empty_out = {
            "ho_valid": np.zeros(4, dtype=np.bool_),
            "hit_cap": np.zeros(4, dtype=np.bool_),
            "lines_l26": np.array([5, 10, 20, 29], dtype=np.int32),
            "piece_cap_count": 1,
            "trt_pct": 0.0,
            "das_stats": {},
        }
        aut0 = es._handoff_autopsy(empty_out, np.array([0, 0, 1, 2], dtype=np.uint8), l29_seam, np.zeros(4))
        assert aut0["handoff_count"] == 0 and aut0["l26_piece_cap_count"] == 1
        assert "seam_honesty_audit" not in aut0

        # Well-switch alignment: c0 start arrives with c3 well (with a hole!) and switch line=29 -> bin 225-229
        c3_holed = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        c3_holed[16:20] = np.uint16(0x3FF ^ (1 << (9 - 3)))
        c3_holed[19] = np.uint16(int(c3_holed[19]) & ~(1 << (9 - 8)))  # hole in col 8
        one_out = {
            "ho_valid": np.array([True, True], dtype=np.bool_),
            "hit_cap": np.array([True, True], dtype=np.bool_),
            "ho_rows": np.stack([c3_holed, c3_holed], axis=0),
            "ho_piece": np.array([0, 1], dtype=np.uint8),
            "ho_das": np.array([16, 16], dtype=np.uint8),
            "lines_l26": np.array([30, 31], dtype=np.int32),
            "last_c24_switch_line": np.array([29, 12], dtype=np.int32),
            "piece_cap_count": 0,
            "trt_pct": 50.0,
            "das_stats": {},
        }
        aut1 = es._handoff_autopsy(one_out, np.array([0, 0], dtype=np.uint8), l29_seam, np.array([10000.0, 20000.0]))
        assert aut1["c0_surv_count"] == 2
        assert aut1["c0_arrived_c24_count"] == 2
        assert aut1["c0_to_c24_switch_count"] == 2
        assert aut1["c0_to_c24_switch_hist_5l"]["210-214"] == 1
        assert aut1["c0_to_c24_switch_hist_5l"]["225-229"] == 1
        assert sum(aut1["c0_to_c24_switch_hist_5l"].values()) == 2
        assert aut1["handoff_clean_c24_h35_pct"] == 0.0
        assert aut1["handoff_holes_ge1_pct"] == 100.0

        # Clean H=4 c3 board asserts 100% clean_c24_h35 and 0% holes
        c3_clean = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        c3_clean[16:20] = np.uint16(0x3FF ^ (1 << (9 - 3)))
        clean_out = dict(one_out, ho_rows=np.stack([c3_clean, c3_clean], axis=0))
        aut_clean = es._handoff_autopsy(clean_out, np.array([0, 1], dtype=np.uint8), l29_seam, np.array([10000.0, 20000.0]))
        assert aut_clean["handoff_clean_c24_h35_pct"] == 100.0
        assert aut_clean["handoff_holes_ge1_pct"] == 0.0
        assert aut_clean["c0_arrived_c24_count"] == 1 and aut_clean["c9_arrived_c24_count"] == 1

        # Direct test of _update_c24_switch_lines state machine:
        # g0: blip c2@L=2 -> revert c0@L=4 -> switch c3@L=18 -> flat(-1)@L=22 -> cap c3@L=28->32 => stamped 18
        # g1: stays c0 until cap-crossing move@L=29->30 into c4 => stamped 29
        # g2: starts in c2@L=0 -> flat(-1)@L=4 -> c2@L=4 => stays 0
        sw = np.array([-1, -1, 0], dtype=np.int32)
        cl = np.array([2, 2, 0], dtype=np.int32)
        act = np.array([0, 1, 2], dtype=np.int32)
        es._update_c24_switch_lines(sw, cl, act, np.array([2, 0, -1]), np.array([4, 10, 4]))
        assert list(sw) == [2, -1, 0]
        es._update_c24_switch_lines(sw, cl, act, np.array([0, 0, 2]), np.array([18, 29, 8]))
        assert list(sw) == [-1, -1, 0]
        es._update_c24_switch_lines(sw, cl, act, np.array([3, 4, 2]), np.array([22, 30, 12]))
        assert list(sw) == [18, 29, 0]
        es._update_c24_switch_lines(sw, cl, np.array([0]), np.array([-1]), np.array([28]))
        assert sw[0] == 18
        es._update_c24_switch_lines(sw, cl, np.array([0]), np.array([3]), np.array([32]))
        assert sw[0] == 18


def test_negative_validation_guards() -> None:
    device = torch.device("cpu")
    torch.manual_seed(11)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        l29_a = _make_l29_ckpt(td_p / "l29_a.pt")
        l29_b = _make_l29_ckpt(td_p / "l29_b.pt")
        arm_a = _make_l26_ckpt(td_p / "arm_a.pt", seam_ckpt="")
        arm_b_other = _make_l26_ckpt(td_p / "arm_b_other.pt", seam_ckpt=str(l29_b))
        arm_bad_stat = _make_l26_ckpt(td_p / "arm_bad_stat.pt", stationary=True)
        arm_bad_gd = _make_l26_ckpt(td_p / "arm_bad_gd.pt", global_dim=tp.BASE_GLOBAL_DIM)

        # Non-stationary L29 ckpt
        m_nonstat = tp.build_tabula_rasa_model(
            "rc_s", 10, 128, start_level=29, fixed_level=True, value_mode="next_piece",
            stationary=False, use_das_globals=True,
        )
        l29_nonstat = td_p / "l29_nonstat.pt"
        torch.save(
            {
                "model_size": "rc_s", "value_mode": "next_piece", "input_speed": "das_qt",
                "use_das_globals": True, "global_dim": tp.DAS_GLOBAL_DIM,
                "start_level": 29, "fixed_level": True, "base_lines": 0, "max_lines": 10,
                "num_bins": 128, "stationary": False, "ema_state_dict": m_nonstat.state_dict(),
            },
            l29_nonstat,
        )

        fe = tp.BoardFeatureExtractor().to(device)
        seam_a = tp.SeamPayoutEvaluator(l29_a, fe, device)

        # Seam mismatch rejected unless allow_seam_mismatch=True
        try:
            es.load_l26_arm_model(arm_b_other, fe, device, expected_l29_seam=seam_a, allow_seam_mismatch=False)
            raise AssertionError("Expected ValueError on seam_ckpt mismatch")
        except ValueError as exc:
            assert "differs from --l29-ckpt" in str(exc)

        _, loaded_seam, meta = es.load_l26_arm_model(
            arm_b_other, fe, device, expected_l29_seam=seam_a, allow_seam_mismatch=True
        )
        assert loaded_seam is not None and meta["seam_ckpt"] == str(l29_b.resolve())

        # Matching seam reuses expected_l29_seam object directly
        arm_b_match = _make_l26_ckpt(td_p / "arm_b_match.pt", seam_ckpt=str(l29_a))
        _, reused_seam, _ = es.load_l26_arm_model(arm_b_match, fe, device, expected_l29_seam=seam_a)
        assert reused_seam is seam_a

        # Bad stationary / global_dim L26 ckpts rejected
        for bad_p, needle in ((arm_bad_stat, "stationary=False"), (arm_bad_gd, "global_dim")):
            try:
                es.load_l26_arm_model(bad_p, fe, device)
                raise AssertionError(f"Expected ValueError for {bad_p}")
            except ValueError as exc:
                assert needle in str(exc)

        # Non-stationary L29 seam rejected
        seam_ns = tp.SeamPayoutEvaluator(l29_nonstat, fe, device)
        try:
            es._validate_stationary_l29_das_seam(seam_ns, "--l29-ckpt")
            raise AssertionError("Expected ValueError on non-stationary L29 seam")
        except ValueError as exc:
            assert "stationary=True" in str(exc)

        # Fail-fast bad CLI/API args
        dummy_pool = td_p / "dummy.npz"
        for kwargs in (
            {"eval_max_pieces_l26": 0},
            {"eval_max_pieces_l29": -5},
            {"max_batch": 0},
            {"seed": -1},
            {"seed": es._MAX_SEED + 1},
        ):
            try:
                es.run_stitched_shootout(arm_a, arm_a, l29_a, dummy_pool, **kwargs)
                raise AssertionError(f"Expected ValueError for {kwargs}")
            except ValueError:
                pass


if __name__ == "__main__":
    test_stitched_shootout_smoke_and_handoff_stitch()
    test_paired_dummy_slot_rng_invariance_and_zero_survivors()
    test_handoff_autopsy_zero_survivors_and_well_switch_alignment()
    test_negative_validation_guards()
    print("test_eval_stitched_l26_29 PASSED")
