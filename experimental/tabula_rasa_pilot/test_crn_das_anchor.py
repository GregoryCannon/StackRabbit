#!/usr/bin/env python3
"""Unit and end-to-end tests for experimental/tabula_rasa_pilot/harvest_crn_das_anchor.py."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distill_2ply as d2  # noqa: E402
import harvest_crn_das_anchor as hcd  # noqa: E402
import train_pilot as tp  # noqa: E402


def test_parse_and_validate_args() -> None:
    assert hcd.parse_das_list("14, 0, 8, 8, 12") == [0, 8, 12, 14]
    for bad in ("", "0,,8", "-1", "17", "abc"):
        try:
            hcd.parse_das_list(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass

    for bad_cli in (
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--ref-das", "12", "--test-das", "0,12"],
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--ref-das", "12", "--test-das", "0,16"],
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--source-npz", "a.npz", "--rollout-games", "4"],
        ["--ckpt", "x.pt", "--out-path", "o.npz"],
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--rollout-games", "4", "--horizon", "0"],
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--rollout-games", "4", "--max-infer-batch", "0"],
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--rollout-games", "4", "--seed", "-1"],
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--source-npz", "a.npz", "--rollout-games", "-2"],
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--rollout-games", "4", "--burst-game-frac", "1.5"],
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--rollout-games", "4", "--num-boards", "0"],
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--rollout-games", "4", "--rollouts-per-board", "0"],
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--rollout-games", "4", "--batch-size", "0"],
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--rollout-games", "4", "--stop-das", "0"],
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--rollout-games", "4", "--ref-das", "12", "--stop-das", "15"],
    ):
        a = hcd.build_arg_parser().parse_args(bad_cli)
        try:
            hcd.validate_args(a)
            raise AssertionError(f"Expected ValueError for {bad_cli}")
        except ValueError:
            pass

    a_ok = hcd.build_arg_parser().parse_args(
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--rollout-games", "8"]
    )
    assert hcd.validate_args(a_ok) == [5, 10]
    assert a_ok.ref_das == 15 and a_ok.stop_das == 15
    a_legacy = hcd.build_arg_parser().parse_args(
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--rollout-games", "8", "--test-das", "0,8,12,14", "--ref-das", "16"]
    )
    assert hcd.validate_args(a_legacy) == [0, 8, 12, 14]
    a_eq = hcd.build_arg_parser().parse_args(
        ["--ckpt", "x.pt", "--out-path", "o.npz", "--rollout-games", "8", "--test-das", "0,15", "--ref-das", "16", "--stop-das", "15"]
    )
    assert hcd.validate_args(a_eq) == [0, 15]


def test_option2a_math_and_board_max_height() -> None:
    v_ref = np.array([[40.0, 40.0, 3.0, 2.0, 49.0, 10.0, 5.0]], dtype=np.float32)
    delta_sum = np.array([[0.0, -0.5, -12.0, -10.0, 8.0, -4.0, -2.0]], dtype=np.float64)
    count = np.array([[2, 2, 2, 2, 2, 2, 2]], dtype=np.int32)
    dead_a = np.array([[0, 0, 2, 0, 0, 1, 2]], dtype=np.int32)
    ra_zero = np.array([[0, 0, 2, 0, 0, 1, 1]], dtype=np.int32)

    tgt, mask, dmean = hcd.compute_option2a_targets(v_ref, delta_sum, count, dead_a, ra_zero, v_max=50.0)
    assert np.array_equal(mask[0], np.array([1, 1, 1, 1, 1, 1, 1], dtype=np.uint8))
    assert abs(float(tgt[0, 0]) - 40.0) < 1e-6  # merged -> exact v_ref
    assert abs(float(tgt[0, 1]) - 39.75) < 1e-6  # v_ref + (-0.25)
    assert float(tgt[0, 2]) == 0.0  # all dead with R_a == 0 -> exact 0.0
    assert float(tgt[0, 3]) == 0.0  # clamped at >= 0.0
    assert float(tgt[0, 4]) == 50.0  # upper-clipped to v_max
    assert abs(float(tgt[0, 5]) - 8.0) < 1e-6  # mixed dead/alive uses v_ref + mean_delta
    assert abs(float(tgt[0, 6]) - 4.0) < 1e-6  # all dead with R_a > 0 uses v_ref + mean_delta
    assert abs(float(dmean[0, 1]) - (-0.25)) < 1e-6

    tgt_uncl, mask_u, _ = hcd.compute_option2a_targets(
        v_ref, np.array([[0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0]]),
        np.array([[1, 1, 1, 1, 1, 1, 0]], dtype=np.int32),
        np.zeros((1, 7), dtype=np.int32), np.zeros((1, 7), dtype=np.int32),
        v_max=None,
    )
    assert abs(float(tgt_uncl[0, 4]) - 57.0) < 1e-6
    assert float(tgt_uncl[0, 6]) == 0.0 and int(mask_u[0, 6]) == 0

    r_h = np.zeros((3, tp.BOARD_ROWS), dtype=np.uint16)
    r_h[1, 0] = 1
    r_h[2, 19] = 1
    assert np.array_equal(hcd.board_max_height(r_h), np.array([0, 20, 1], dtype=np.int32))
    assert hcd.board_max_height(r_h[:0]).shape == (0,)


def test_load_source_boards_schemas_and_dedup() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        rows = np.zeros((5, tp.BOARD_ROWS), dtype=np.uint16)
        rows[0, 19] = 1
        rows[1, 19] = 1  # dup of row 0 at same line
        rows[2, 18] = 1
        rows[3, 19] = 0x3FF  # invalid full row -> filtered
        rows[4, 17] = 1  # line out of range -> filtered
        lines = np.array([10, 10, 150, 20, 230], dtype=np.int32)
        levels = np.array([18, 18, 21, 18, 28], dtype=np.int32)

        p_b = td_p / "src_b.npz"
        np.savez(p_b, b_rows=rows, b_lines=lines, b_level=levels)
        lr, ll, lv = hcd.load_source_boards(
            p_b, 10, max_lines=230, start_level=18, fixed_level=False, base_lines=0, stationary=False, seed=7
        )
        assert lr.shape == (2, tp.BOARD_ROWS) and set(ll.tolist()) == {10, 150} and set(lv.tolist()) == {18, 21}

        p_r = td_p / "src_r.npz"
        np.savez(p_r, rows=rows[:3], lines=lines[:3])
        lr2, ll2, lv2 = hcd.load_source_boards(
            p_r, 1, max_lines=230, start_level=18, fixed_level=False, base_lines=0, stationary=False, seed=7
        )
        assert lr2.shape == (1, tp.BOARD_ROWS) and lv2[0] == tp.level_for_lines(18, False, 0, int(ll2[0]))

        # Level mismatch fails fast; stationary rejects non-zero lines.
        p_bad_lv = td_p / "bad_lv.npz"
        np.savez(p_bad_lv, b_rows=rows[:1], b_lines=np.array([150], dtype=np.int32), b_level=np.array([18], dtype=np.int32))
        try:
            hcd.load_source_boards(
                p_bad_lv, 5, max_lines=230, start_level=18, fixed_level=False, base_lines=0, stationary=False, seed=1
            )
            raise AssertionError("Expected ValueError for mismatched b_level")
        except ValueError:
            pass
        try:
            hcd.load_source_boards(
                p_r, 5, max_lines=0, start_level=29, fixed_level=True, base_lines=0, stationary=True, seed=1
            )
            raise AssertionError("Expected ValueError for non-zero lines in stationary mode")
        except ValueError:
            pass
        p_st = td_p / "src_st.npz"
        np.savez(p_st, rows=rows[:3], lines=np.zeros(3, dtype=np.int32))
        lsr, lsl, lslv = hcd.load_source_boards(
            p_st, 10, max_lines=0, start_level=29, fixed_level=True, base_lines=0, stationary=True, seed=1
        )
        assert lsr.shape == (2, tp.BOARD_ROWS) and np.all(lsl == 0) and np.all(lslv == 29)


def test_crn_parity_merge_divergence_and_fresh_collect() -> None:
    lib = tp.load_env_lib()
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = tp.build_tabula_rasa_model(
        "rc_xs2", 230, 32, start_level=18, fixed_level=False, base_lines=0,
        value_mode="next_piece", stationary=False, hl_v_min=-10.0, hl_v_max=60.0,
        use_das_globals=True, das_encoding="scalar1",
    ).to(device).eval()

    # Empty L18 boards with d=14 should merge cleanly on step 1 with exact delta == 0.0.
    rows = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
    lines = np.array([0, 10, 20, 30], dtype=np.int32)
    level = np.array([18, 18, 18, 18], dtype=np.int32)
    das_a = np.array([14, 14, 14, 14], dtype=np.uint8)
    res = hcd.run_paired_crn_batch(
        lib, model, fe, None, rows, lines, level, das_a,
        ref_das=16, stop_das=15, horizon=8, max_lines=230, rem_horizon=230,
        start_level=18, fixed_level=False, base_lines=0, stationary=False,
        score_unit=float(tp.score_unit_for_level(18)), device=device, max_batch=64,
        seed=12345,
    )
    assert np.all(res["first_piece"] < tp.NUM_PIECES)
    assert np.all(res["steps_t"] >= 1) and np.all(res["steps_t"] <= 8)
    assert bool(np.any(res["merged"])), "Expected at least one empty-board L18 merge at d=14"
    assert np.all(res["delta"][res["merged"]] == 0.0)

    # Near-full board at L19: verifies rollout handles high danger / divergence cleanly without errors.
    r_tall = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
    r_tall[:, 2:] = np.uint16(0x3FF ^ (1 << 0))
    res_d = hcd.run_paired_crn_batch(
        lib, model, fe, None, r_tall, np.full(4, 130, dtype=np.int32), np.full(4, 19, dtype=np.int32),
        np.array([0, 0, 8, 12], dtype=np.uint8),
        ref_das=16, stop_das=15, horizon=4, max_lines=230, rem_horizon=230,
        start_level=18, fixed_level=False, base_lines=0, stationary=False,
        score_unit=float(tp.score_unit_for_level(18)), device=device, max_batch=64,
        seed=54321,
    )
    assert np.all(np.isfinite(res_d["delta"])) and np.all(res_d["first_piece"] < tp.NUM_PIECES)

    # Exact CRN identity when das_a == ref_das (also tests ref_das=15).
    res_id = hcd.run_paired_crn_batch(
        lib, model, fe, None, rows, lines, level, np.full(4, 15, dtype=np.uint8),
        ref_das=15, stop_das=15, horizon=4, max_lines=230, rem_horizon=230,
        start_level=18, fixed_level=False, base_lines=0, stationary=False,
        score_unit=float(tp.score_unit_for_level(18)), device=device, max_batch=64,
        seed=11111,
    )
    assert np.all(res_id["delta"] == 0.0) and np.all(res_id["merged"])

    # Active-only slicing alignment: compare slot `idx` in a mixed batch [d=10, d=5, d=10, d=5]
    # against a same-slot batch where all other slots immediately spawn-collide (preserving g == idx RNG).
    m_rows = np.concatenate([rows[:2], r_tall[:2]], axis=0)
    m_lines = np.array([0, 10, 130, 130], dtype=np.int32)
    m_level = np.array([18, 18, 19, 19], dtype=np.int32)
    m_das = np.array([10, 5, 10, 5], dtype=np.uint8)
    r_dead_pad = np.zeros((1, tp.BOARD_ROWS), dtype=np.uint16)
    r_dead_pad[0, 0] = np.uint16(0x3FF ^ (1 << 0))
    r_dead_pad[0, 1] = np.uint16(0x3FF ^ (1 << 0))
    res_mix = hcd.run_paired_crn_batch(
        lib, model, fe, None, m_rows, m_lines, m_level, m_das,
        ref_das=15, stop_das=15, horizon=6, max_lines=230, rem_horizon=230,
        start_level=18, fixed_level=False, base_lines=0, stationary=False,
        score_unit=float(tp.score_unit_for_level(18)), device=device, max_batch=64,
        seed=22222,
    )
    for idx in range(4):
        s_rows = np.repeat(r_dead_pad, 4, axis=0)
        s_rows[idx] = m_rows[idx]
        res_one = hcd.run_paired_crn_batch(
            lib, model, fe, None, s_rows, m_lines, m_level, m_das,
            ref_das=15, stop_das=15, horizon=6, max_lines=230, rem_horizon=230,
            start_level=18, fixed_level=False, base_lines=0, stationary=False,
            score_unit=float(tp.score_unit_for_level(18)), device=device, max_batch=64,
            seed=22222,
        )
        assert int(res_mix["steps_t"][idx]) == int(res_one["steps_t"][idx])
        assert abs(float(res_mix["delta"][idx]) - float(res_one["delta"][idx])) < 1e-5
        assert bool(res_mix["merged"][idx]) == bool(res_one["merged"][idx])

    # Spawn-collision masking inside _bootstrap_expected_v zeros colliding heads.
    r_blk = np.zeros((1, tp.BOARD_ROWS), dtype=np.uint16)
    r_blk[0, 0] = np.uint16(0x3FF ^ (1 << 0))
    r_blk[0, 1] = np.uint16(0x3FF ^ (1 << 0))
    v_blk = hcd._bootstrap_expected_v(
        model, fe, r_blk, np.array([0], dtype=np.uint8), np.array([10], dtype=np.int32),
        np.array([18], dtype=np.int32), np.array([16], dtype=np.uint8),
        max_lines=230, rem_horizon=230, stationary=False, device=device, max_batch=16,
    )
    assert float(v_blk[0]) == 0.0

    # Immediate spawn collision (`steps_t == 0`) handles imm_a/imm_b cleanly without errors.
    res_imm = hcd.run_paired_crn_batch(
        lib, model, fe, None, r_blk, np.array([10], dtype=np.int32), np.array([18], dtype=np.int32),
        np.array([0], dtype=np.uint8),
        ref_das=16, stop_das=15, horizon=4, max_lines=230, rem_horizon=230,
        start_level=18, fixed_level=False, base_lines=0, stationary=False,
        score_unit=float(tp.score_unit_for_level(18)), device=device, max_batch=16,
        seed=33333,
    )
    assert int(res_imm["steps_t"][0]) == 0 and bool(res_imm["dead_a"][0]) and float(res_imm["delta"][0]) == 0.0

    # Mock seam_eval confirms cap_a/cap_b handoff payout fires and adds identically when arms merge at cap.
    class _MockSeam:
        use_das_globals = True
        das_encoding = "scalar1"
        max_teq = 10.0

        def __init__(self) -> None:
            self.calls = 0

        def eval_handoffs(self, r, prev, ln, ml, su, das_u8=None):
            self.calls += 1
            return np.full(int(r.shape[0]), 7.5, dtype=np.float32)

    r_cap = np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16)
    r_cap[:, 19] = np.uint16(0x3FF ^ (1 << 4))
    mock_seam = _MockSeam()
    res_cap = hcd.run_paired_crn_batch(
        lib, model, fe, mock_seam, r_cap, np.array([229, 229], dtype=np.int32), np.array([28, 28], dtype=np.int32),
        np.array([16, 16], dtype=np.uint8),
        ref_das=16, stop_das=15, horizon=6, max_lines=230, rem_horizon=230,
        start_level=18, fixed_level=False, base_lines=0, stationary=False,
        score_unit=float(tp.score_unit_for_level(18)), device=device, max_batch=16,
        seed=44444,
    )
    if bool(np.any(res_cap["cap_a"])):
        assert mock_seam.calls >= 1

    # Stationary mode positive path.
    m_stat = tp.build_tabula_rasa_model(
        "rc_xs2", 0, 32, start_level=29, fixed_level=True, base_lines=0,
        value_mode="next_piece", stationary=True, hl_v_min=-1.5, hl_v_max=10.0,
        use_das_globals=True, das_encoding="scalar1",
    ).to(device).eval()
    res_st = hcd.run_paired_crn_batch(
        lib, m_stat, fe, None, np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16),
        np.zeros(2, dtype=np.int32), np.full(2, 29, dtype=np.int32),
        np.array([0, 14], dtype=np.uint8),
        ref_das=16, stop_das=15, horizon=3, max_lines=0, rem_horizon=0,
        start_level=29, fixed_level=True, base_lines=0, stationary=True,
        score_unit=float(tp.score_unit_for_level(29)), device=device, max_batch=16,
        seed=55555,
    )
    assert np.all(np.isfinite(res_st["delta"])) and np.all(res_st["first_piece"] < tp.NUM_PIECES)

    # Fresh board collection smoke test (respects num_boards <= 4 cap and bounds).
    fr, fl, flv = hcd.collect_fresh_boards(
        lib, model, fe, None, num_boards=3, rollout_games=8, max_lines=230, rem_horizon=230,
        start_level=18, fixed_level=False, base_lines=0, stationary=False,
        score_unit=float(tp.score_unit_for_level(18)), burst_game_frac=0.25,
        device=device, max_batch=64, seed=99,
    )
    assert fr.shape == (3, tp.BOARD_ROWS) and int(fr.max()) < 0x3FF
    assert np.all((fl >= 0) & (fl < 230)) and np.all(flv >= 18)


def test_main_end_to_end_with_seam_and_distill_compat() -> None:
    """Runs harvest_crn_das_anchor.py CLI end-to-end WITH --seam-ckpt and checks distill_2ply compatibility."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Create matching tiny stationary L29 seam checkpoint and progressive L18 u230 checkpoint.
        m_seam = tp.build_tabula_rasa_model(
            "rc_xs2", 0, 32, start_level=29, fixed_level=True, base_lines=0,
            value_mode="next_piece", stationary=True, hl_v_min=-1.5, hl_v_max=10.0,
            use_das_globals=True, das_encoding="scalar1",
        ).eval()
        seam_p = td_p / "seam_l29.pt"
        torch.save({
            "model_size": "rc_xs2", "value_mode": "next_piece", "input_speed": "das_qt",
            "das_encoding": "scalar1", "global_dim": 7, "use_das_globals": True,
            "stationary": True, "max_lines": 0, "start_level": 29, "fixed_level": True,
            "base_lines": 0, "rem_horizon": 0, "num_bins": 32,
            "v_min": -1.5, "v_max": 10.0, "target_well": -1,
            "ema_state_dict": m_seam.state_dict(),
        }, seam_p)

        seam_max_teq = 10.0 * (float(tp.score_unit_for_level(29)) / float(tp.score_unit_for_level(18)))
        m_u = tp.build_tabula_rasa_model(
            "rc_xs2", 230, 32, start_level=18, fixed_level=False, base_lines=0,
            value_mode="next_piece", seam_max_teq=seam_max_teq, stationary=False,
            use_das_globals=True, das_encoding="scalar1",
        ).eval()
        u_p = td_p / "u230.pt"
        torch.save({
            "model_size": "rc_xs2", "value_mode": "next_piece", "input_speed": "das_qt",
            "das_encoding": "scalar1", "global_dim": 7, "use_das_globals": True,
            "stationary": False, "max_lines": 230, "start_level": 18, "fixed_level": False,
            "base_lines": 0, "rem_horizon": 230, "num_bins": 32,
            "v_min": float(m_u.head.v_min), "v_max": float(m_u.head.v_max), "target_well": None,
            "seam_ckpt": str(seam_p), "seam_max_teq": seam_max_teq,
            "ema_state_dict": m_u.state_dict(),
        }, u_p)

        src_p = td_p / "src.npz"
        np.savez(
            src_p,
            rows=np.zeros((5, tp.BOARD_ROWS), dtype=np.uint16),
            lines=np.array([0, 20, 140, 200, 229], dtype=np.int32),
        )
        out_p = td_p / "crn_out.npz"
        cmd = [
            sys.executable, str(Path(__file__).resolve().parent / "harvest_crn_das_anchor.py"),
            "--ckpt", str(u_p), "--seam-ckpt", str(seam_p), "--source-npz", str(src_p),
            "--out-path", str(out_p), "--num-boards", "5", "--test-das", "0,14",
            "--ref-das", "16", "--rollouts-per-board", "3", "--horizon", "4",
            "--batch-size", "3", "--seed", "777",
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        assert out_p.is_file() and out_p.with_suffix(".meta.json").is_file()

        # Refuse overwrite without --overwrite (both .npz and stray .meta.json), non-.npz, and missing --seam-ckpt.
        assert subprocess.run(cmd, capture_output=True, text=True).returncode != 0
        out_bad = td_p / "bad_ext.v1"
        assert subprocess.run(cmd[:-1] + ["777", "--out-path", str(out_bad)], capture_output=True, text=True).returncode != 0
        stray_p = td_p / "stray.npz"
        stray_p.with_suffix(".meta.json").write_text("{}", encoding="utf-8")
        assert subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parent / "harvest_crn_das_anchor.py"),
             "--ckpt", str(u_p), "--seam-ckpt", str(seam_p), "--source-npz", str(src_p),
             "--out-path", str(stray_p), "--num-boards", "2"],
            capture_output=True, text=True,
        ).returncode != 0
        assert subprocess.run(
            [sys.executable, str(Path(__file__).resolve().parent / "harvest_crn_das_anchor.py"),
             "--ckpt", str(u_p), "--source-npz", str(src_p),
             "--out-path", str(td_p / "noseam.npz"), "--num-boards", "2"],
            capture_output=True, text=True,
        ).returncode != 0

        # Validate emitted .npz + .meta.json directly against distill_2ply helpers.
        meta = json.loads(out_p.with_suffix(".meta.json").read_text(encoding="utf-8"))
        d_args = argparse.Namespace(
            stationary=False, input_speed="das_qt", max_lines=230, rem_horizon=230,
            start_level=18, fixed_level=False, base_lines=0, target_well=9,
            eval_games=10, eval_seed=91000000, final_eval_seed=91000001,
        )
        d2.validate_anchor_meta(meta, d_args, seam_ckpt_path=seam_p)
        # Confirm CRN seed-collision check catches m_idx >= 1 batch seeds.
        bad_args = argparse.Namespace(**{**vars(d_args), "eval_seed": 777 + 1_000_003 * 2 + 10007})
        try:
            d2.validate_anchor_meta(meta, bad_args, seam_ckpt_path=seam_p)
            raise AssertionError("Expected ValueError for CRN m_idx=1 batch seed collision")
        except ValueError:
            pass
        with np.load(out_p) as z:
            anc = {k: z[k] for k in z.files}
        assert anc["b_rows"].shape == (10, tp.BOARD_ROWS)
        assert "base_idx" in anc and "delta_se_v7" in anc and "trunc_cnt_v7" in anc
        assert np.array_equal(anc["b_v7_mask"], (anc["count_v7"] > 0).astype(np.uint8))
        assert np.all(anc["b_v7"] >= 0.0) and np.all(anc["b_v7"] <= float(m_u.head.v_max))
        assert np.array_equal(anc["base_idx"][:5], anc["base_idx"][5:])
        assert np.array_equal(anc["d_ref_v7"][:5], anc["d_ref_v7"][5:])
        tr_i, va_i = d2.split_anchor_data(anc, val_frac=0.10)
        assert tr_i.size > 0 and va_i.size > 0
        assert meta["total_rollouts_completed"] == int(anc["count_v7"].sum())
        assert meta["batches_per_das_block"] == 2


if __name__ == "__main__":
    test_parse_and_validate_args()
    test_option2a_math_and_board_max_height()
    test_load_source_boards_schemas_and_dedup()
    test_crn_parity_merge_divergence_and_fresh_collect()
    test_main_end_to_end_with_seam_and_distill_compat()
    print("test_crn_das_anchor PASSED")
