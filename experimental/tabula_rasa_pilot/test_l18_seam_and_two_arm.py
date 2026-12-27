#!/usr/bin/env python3
"""Unit tests for Level 18 seam payout, full-game rem, warm HL-Gauss projection, and two-arm RL."""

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
import run_multi_arm as rma  # noqa: E402
import train_pilot as tp  # noqa: E402


def _make_clean_board(h: int, well_col: int = 0) -> np.ndarray:
    b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
    if h > 0:
        b[tp.BOARD_ROWS - h :] = np.uint16(0x3FF ^ (1 << (9 - well_col)))
    return b


def test_rem_horizon_and_grav_bias_absorption() -> None:
    assert tp.resolve_rem_horizon(130, None) == 130
    assert tp.resolve_rem_horizon(130, 0) == 130
    assert tp.resolve_rem_horizon(130, 230) == 230
    try:
        tp.resolve_rem_horizon(130, 100)
        raise AssertionError("Expected ValueError for rem_horizon < max_lines")
    except ValueError:
        pass

    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    rows = np.stack([_make_clean_board(0), _make_clean_board(4), _make_clean_board(6)], axis=0)
    lines = np.array([0, 129, 230], dtype=np.int32)
    levels = np.array([18, 18, 29], dtype=np.int32)
    _, glob = tp.build_raw_inputs(fe, rows, lines, levels, 130, device, rem_horizon=230)
    assert abs(float(glob[0, 0].item()) - 1.0) < 1e-6
    assert abs(float(glob[1, 0].item()) - (101.0 / 230.0)) < 1e-6
    assert abs(float(glob[2, 0].item()) - 0.0) < 1e-6
    assert abs(float(glob[0, 5].item()) - 0.0) < 1e-6
    assert abs(float(glob[2, 5].item()) - 1.0) < 1e-6

    # Analytic grav_regime=0.5 -> 0.0 bias absorption must be bit-identical at step 0
    torch.manual_seed(123)
    m_src = tp.build_tabula_rasa_model(
        "s", 100, 160, start_level=19, fixed_level=True, value_mode="next_piece"
    ).to(device)
    with torch.no_grad():
        m_src.head.base_logits.weight.normal_(0.0, 0.25)
        m_src.head.delta_logits.weight.normal_(0.0, 0.05)
    m_src.eval()

    m_abs = tp.build_tabula_rasa_model(
        "s", 100, 160, start_level=19, fixed_level=True, value_mode="next_piece"
    ).to(device)
    m_abs.load_state_dict(m_src.state_dict(), strict=True)
    tp.absorb_grav_regime_shift(m_abs, +0.5)
    m_abs.eval()

    v_src_g05 = tp.infer_all7_values(
        m_src, fe, rows, np.array([0, 60, 129], dtype=np.int32), np.array([19, 19, 19], dtype=np.int32),
        130, device, 64, False, rem_horizon=230,
    )
    v_abs_g00 = tp.infer_all7_values(
        m_abs, fe, rows, np.array([0, 60, 129], dtype=np.int32), np.array([18, 18, 18], dtype=np.int32),
        130, device, 64, False, rem_horizon=230,
    )
    max_diff = float(np.abs(v_src_g05 - v_abs_g00).max())
    assert max_diff < 1e-5, f"Expected <1e-5 grav bias absorption parity, got {max_diff}"

    # Invalid grav_shift rejected
    try:
        tp.absorb_grav_regime_shift(m_abs, float("nan"))
        raise AssertionError("Expected ValueError on NaN grav_shift")
    except ValueError:
        pass


def test_project_hlgauss_head_linear_160_to_256() -> None:
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    torch.manual_seed(42)
    m_src = tp.build_tabula_rasa_model(
        "s", 100, 160, start_level=19, fixed_level=True, value_mode="next_piece"
    ).to(device)
    # Give the source head realistic peaked Gaussian-like distributions centered around ~7..14 Teq
    with torch.no_grad():
        centers = m_src.head.centers
        for c_idx, mu in enumerate([7.0, 10.5, 14.0]):
            m_src.head.base_logits.weight[:, c_idx] = -0.05 * ((centers - mu) ** 2)
        m_src.head.base_logits.bias.copy_(-0.08 * ((centers - 11.0) ** 2))
        m_src.head.delta_logits.weight.normal_(0.0, 0.02)
        m_src.head.delta_logits.bias.normal_(0.0, 0.05)
    m_src.eval()

    scale_k = 2.583
    seam_max_teq = 32.75 * (20.0 / 19.0)
    m_dst = tp.build_tabula_rasa_model(
        "s", 130, 256, start_level=18, fixed_level=False, value_mode="next_piece", seam_max_teq=seam_max_teq
    ).to(device)
    trunk_sd = {k: v for k, v in m_src.state_dict().items() if not k.startswith("head.")}
    m_dst.load_state_dict(trunk_sd, strict=False)
    tp.project_hlgauss_head_linear(
        m_src.state_dict(), float(m_src.head.v_min), float(m_src.head.v_max), m_dst.head, scale_k
    )
    tp.absorb_grav_regime_shift(m_dst, +0.5)
    m_dst.eval()

    rows = np.stack([_make_clean_board(0), _make_clean_board(4), _make_clean_board(6)], axis=0)
    lines = np.array([0, 60, 129], dtype=np.int32)
    v_ref = scale_k * tp.infer_all7_values(
        m_src, fe, rows, lines, np.full(3, 19, dtype=np.int32), 130, device, 64, False, rem_horizon=230
    )
    v_dst = tp.infer_all7_values(
        m_dst, fe, rows, lines, np.full(3, 18, dtype=np.int32), 130, device, 64, False, rem_horizon=230
    )
    max_err = float(np.abs(v_dst - v_ref).max())
    assert max_err < 0.05, f"Expected <0.05 Teq projection parity, got {max_err}"

    # Verify target edges/centers untouched
    tp.validate_hlgauss_edges_match(
        m_dst.state_dict(), float(m_dst.head.v_min), float(m_dst.head.v_max), "projected_dst"
    )

    # Reject invalid scale_k
    for bad_k in (0.0, -1.0, float("nan"), float("inf")):
        try:
            tp.project_hlgauss_head_linear(
                m_src.state_dict(), float(m_src.head.v_min), float(m_src.head.v_max), m_dst.head, bad_k
            )
            raise AssertionError(f"Expected ValueError for scale_k={bad_k}")
        except ValueError:
            pass


def test_td_lambda_seam_payout_conservation() -> None:
    # 3-step episode ending in hit_line_cap with seam_payout_last=18.5
    rew = np.array([0.0, 1.0, 1.0526316], dtype=np.float32)
    v_cur = np.array([20.0, 19.0, 0.0], dtype=np.float32)
    v_exp = np.array([20.5, 19.2, 0.0], dtype=np.float32)
    term = np.array([0, 0, 1], dtype=np.uint8)
    reg = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    targs, keep = tp.compute_next_piece_td_lambda_targets(
        rew, v_cur, v_exp, term, reg,
        hit_line_cap_last=True, topped_out=False, td_lambda=0.90, regret_scale=0.25, seam_payout_last=18.5,
    )
    assert keep == 2 and targs.shape == (2,)
    exp_g1 = float(rew[2]) + 18.5
    exp_g0 = float(rew[1]) + float(v_exp[1]) + 0.90 * (exp_g1 - float(v_cur[1]))
    assert abs(float(targs[1]) - exp_g1) < 1e-5, f"G_1={targs[1]} vs {exp_g1}"
    assert abs(float(targs[0]) - exp_g0) < 1e-5, f"G_0={targs[0]} vs {exp_g0}"

    # Regret shielding on cap-crossing step blends G_{T-2} toward v_cur[T-2]
    reg_hi = np.array([0.0, 0.0, 0.5], dtype=np.float32)
    targs_reg, keep_reg = tp.compute_next_piece_td_lambda_targets(
        rew, v_cur, v_exp, term, reg_hi,
        hit_line_cap_last=True, topped_out=False, td_lambda=0.90, regret_scale=0.25, seam_payout_last=18.5,
    )
    c = math.exp(-0.5 / 0.25)
    exp_g1_reg = (1.0 - c) * float(v_cur[1]) + c * exp_g1
    assert keep_reg == 2 and abs(float(targs_reg[1]) - exp_g1_reg) < 1e-5

    # prev_piece mode conservation too
    v_ema = np.array([20.0, 19.0, 0.0], dtype=np.float32)
    t_prev, k_prev = tp.compute_td_lambda_targets(
        rew, v_ema, term, reg,
        hit_line_cap_last=True, topped_out=False, td_lambda=0.90, regret_scale=0.25, seam_payout_last=18.5,
    )
    assert k_prev == 2 and abs(float(t_prev[1]) - exp_g1) < 1e-5

    # Topped-out episode must ignore seam_payout_last
    t_top, k_top = tp.compute_next_piece_td_lambda_targets(
        rew, v_cur, v_exp, np.array([0, 0, 0], dtype=np.uint8), reg,
        hit_line_cap_last=False, topped_out=True, td_lambda=0.90, regret_scale=0.25, seam_payout_last=18.5,
    )
    assert k_top == 3 and abs(float(t_top[2])) < 1e-6

    # Single-step cap-crossing episode keeps 0 transitions cleanly
    t_one, k_one = tp.compute_next_piece_td_lambda_targets(
        np.array([1.0], dtype=np.float32), np.array([0.0], dtype=np.float32), np.array([0.0], dtype=np.float32),
        np.array([1], dtype=np.uint8), np.array([0.0], dtype=np.float32),
        hit_line_cap_last=True, topped_out=False, td_lambda=0.90, seam_payout_last=18.5,
    )
    assert k_one == 0 and t_one.shape == (0,)


def _save_constant_seam_ckpt(path: Path, const_val_l19: float) -> None:
    m = tp.build_tabula_rasa_model(
        "s", 100, 160, start_level=19, fixed_level=False, base_lines=130, value_mode="next_piece"
    )
    with torch.no_grad():
        p = m.head.target_probs(torch.tensor([const_val_l19], dtype=torch.float32)).squeeze(0).clamp(min=1e-7)
        m.head.base_logits.weight.zero_()
        m.head.base_logits.bias.copy_(torch.log(p))
        m.head.delta_logits.weight.zero_()
        m.head.delta_logits.bias.zero_()
    sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    tp.atomic_torch_save(
        {
            "arm_name": "c0",
            "target_well": 0,
            "model_size": "s",
            "value_mode": "next_piece",
            "start_level": 19,
            "fixed_level": False,
            "base_lines": 130,
            "max_lines": 100,
            "num_bins": 160,
            "v_min": float(m.head.v_min),
            "v_max": float(m.head.v_max),
            "opt_steps": 10,
            "state_dict": sd,
            "ema_state_dict": sd,
        },
        path,
    )


def test_seam_evaluator_q_values_and_replay_flush() -> None:
    device = torch.device("cpu")
    lib = tp.load_env_lib()
    fe = tp.BoardFeatureExtractor().to(device)
    const_l19 = 17.0
    expected_l18 = const_l19 * (24000.0 / 22800.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        seam_p = Path(tmpdir) / "seam_prog.pt"
        _save_constant_seam_ckpt(seam_p, const_l19)
        seam_eval = tp.SeamPayoutEvaluator(seam_p, fe, device, max_batch=256, use_bf16=False)
        assert abs(seam_eval.seam_max_teq_in_units(22800.0) - 32.75 * 20.0 / 19.0) < 1e-4

        # Evaluate handoffs at L=130..133 -> exact 20/19 L18-Teq conversion
        ho_rows = np.stack([_make_clean_board(0), _make_clean_board(4)], axis=0)
        ho_prev = np.array([0, 3], dtype=np.uint8)
        ho_lines = np.array([130, 133], dtype=np.int32)
        vals = seam_eval.eval_handoffs(ho_rows, ho_prev, ho_lines, caller_max_lines=130, caller_score_unit=22800.0)
        assert np.allclose(vals, expected_l18, atol=0.05), f"Got {vals} vs expected {expected_l18}"

        # Verify spawn-dead spire board evaluates to exact 0.0 (zero hallucinated continuation)
        spire_dead = _make_clean_board(4, well_col=0)
        spire_dead[0:16] |= np.uint16(1 << (9 - 5))  # col 5 spire to row 0 collides with all 7 pieces
        dead_val = seam_eval.eval_handoffs(
            spire_dead[None, :], np.array([0], dtype=np.uint8), np.array([130], dtype=np.int32),
            caller_max_lines=130, caller_score_unit=22800.0,
        )
        assert float(dead_val[0]) == 0.0, f"Expected exact 0.0 on spawn-dead spire, got {dead_val[0]}"

        # Verify partial per-piece spawn collision (row 1 col 6 blocks ONLY J=3 and Z=6)
        # matches C++ tr_env_reset_from_boards bit-identically across all 7 pieces!
        partial_b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        partial_b[1] = np.uint16(1 << (9 - 6))
        prev_p = 0  # I-piece transition probs: [2, 10, 10, 10, 10, 12, 10] / 64
        alive_mask = (
            ((partial_b[0] & tp.NES_SPAWN_ROW0_MASK) == 0)
            & ((partial_b[1] & tp.NES_SPAWN_ROW1_MASK) == 0)
        )
        assert alive_mask.tolist() == [True, True, True, False, True, True, False]
        alive_prob = float(tp.NES_TRANSITION_PROB[prev_p][alive_mask].sum())  # 44/64
        part_val = seam_eval.eval_handoffs(
            partial_b[None, :], np.array([prev_p], dtype=np.uint8), np.array([130], dtype=np.int32),
            caller_max_lines=130, caller_score_unit=22800.0,
        )
        assert abs(float(part_val[0]) - expected_l18 * alive_prob) < 0.05, (
            f"Partial spawn val={part_val[0]} vs expected {expected_l18 * alive_prob}"
        )

        # Cross-check NES_SPAWN_ROW0/1_MASK against C++ hasAnyLegalMove10Hz via reset_from_boards
        with tp.CppBatchEnv(
            lib, 128, 100, 20, seed_frac=0.0, seed=7, start_level=19, fixed_level=False, base_lines=130
        ) as env_chk:
            n_imm_chk = env_chk.reset_from_boards(
                7,
                np.tile(partial_b[None, :], (128, 1)),
                np.zeros(128, dtype=np.int32),
                np.full(128, 19, dtype=np.int32),
                np.full(128, 0xFF, dtype=np.uint8),
            )
            dead_pieces = {int(env_chk.summaries[i].nextPiece) for i in range(n_imm_chk)}
            assert dead_pieces == {3, 6}, f"Expected C++ dead pieces {{3, 6}}, got {dead_pieces}"

        # Reject mismatched caller_max_lines or out-of-range handoff lines
        for bad_call in [
            lambda: seam_eval.eval_handoffs(ho_rows, ho_prev, ho_lines, caller_max_lines=100, caller_score_unit=22800.0),
            lambda: seam_eval.eval_handoffs(ho_rows, ho_prev, np.array([129, 130], dtype=np.int32), caller_max_lines=130, caller_score_unit=22800.0),
            lambda: seam_eval.eval_handoffs(ho_rows, ho_prev, np.array([130, 230], dtype=np.int32), caller_max_lines=130, caller_score_unit=22800.0),
        ]:
            try:
                bad_call()
                raise AssertionError("Expected ValueError on invalid eval_handoffs call")
            except ValueError:
                pass

        # Verify compute_candidate_q_values (1-ply) AND compute_search_q_values (full_2ply) inject
        # seam payout ONLY on hit_line_cap == 1 (non-vacuous: assert BOTH cap and non-cap exist!)
        l18_model = tp.build_tabula_rasa_model(
            "s", 130, 256, start_level=18, fixed_level=False, value_mode="next_piece",
            seam_max_teq=seam_eval.seam_max_teq_in_units(22800.0),
        ).to(device)
        l18_model.eval()
        tetris_b = _make_clean_board(4, well_col=0)
        with tp.CppBatchEnv(
            lib, 1, 130, 50, seed_frac=0.0, seed=1, start_level=18, fixed_level=False, base_lines=0
        ) as env:
            found_cap = False
            for seed_try in range(1, 64):
                n_imm = env.reset_from_boards(
                    seed_try,
                    tetris_b[None, :],
                    np.array([129], dtype=np.int32),
                    np.array([18], dtype=np.int32),
                    np.array([0xFF], dtype=np.uint8),
                )
                assert n_imm == 0
                total = env.expand()
                assert total > 0
                cap_mask = env.hit_line_cap[:total] == 1
                if np.any(cap_mask) and np.any(~cap_mask):
                    found_cap = True
                    break
            assert found_cap, "Failed to find a seed with both cap-crossing and non-cap moves at L=129"
            q_no, _ = tp.compute_candidate_q_values(
                env, total, l18_model, fe, 130, device, 256, False,
                score_unit=22800.0, value_mode="next_piece", rem_horizon=230,
            )
            q_yes, _ = tp.compute_candidate_q_values(
                env, total, l18_model, fe, 130, device, 256, False,
                score_unit=22800.0, value_mode="next_piece", seam_eval=seam_eval, rem_horizon=230,
            )
            diffs = q_yes[cap_mask] - q_no[cap_mask]
            assert np.allclose(diffs, expected_l18, atol=0.05), f"Cap Q delta={diffs} vs {expected_l18}"
            assert np.allclose(q_yes[~cap_mask], q_no[~cap_mask], atol=1e-6)

            # Verify full_2ply seam payout: both ply-1 cap moves AND non-cap moves whose ply-2 crosses L=130
            q2_no, _, _, _ = tp.compute_search_q_values(
                env, total, l18_model, fe, 130, device, 256, False,
                score_unit=22800.0, value_mode="next_piece", search_mode="full_2ply",
                ply2_top_k=64, rem_horizon=230,
            )
            q2_yes, _, _, _ = tp.compute_search_q_values(
                env, total, l18_model, fe, 130, device, 256, False,
                score_unit=22800.0, value_mode="next_piece", search_mode="full_2ply",
                ply2_top_k=64, seam_eval=seam_eval, rem_horizon=230,
            )
            assert np.allclose(q2_yes[cap_mask] - q2_no[cap_mask], expected_l18, atol=0.05)
            # Non-cap ply-1 move on 4-row c0-well board can clear on ply-2 with I-piece (prob >= 2/64)
            non_cap_lift = float((q2_yes[~cap_mask] - q2_no[~cap_mask]).max())
            assert non_cap_lift > 0.5, f"Expected ply-2 cap seam lift > 0.5 Teq, got {non_cap_lift}"

        # Verify PendingEpisodeQueue.flush_to_replay injects exact seam_payout_last into replay target
        pq = tp.PendingEpisodeQueue()
        rb = tp.ReplayBuffer(64)
        ep_rows = np.stack([_make_clean_board(4), _make_clean_board(0)], axis=0)
        ep_piece = np.array([1, 0], dtype=np.uint8)
        ep_lines = np.array([129, 133], dtype=np.int32)
        ep_level = np.array([18, 19], dtype=np.int32)
        ep_rew = np.array([0.0, 24000.0 / 22800.0], dtype=np.float32)
        ep_term = np.array([0, 1], dtype=np.uint8)
        ep_reg = np.array([0.0, 0.0], dtype=np.float32)
        pq.push(ep_rows, ep_piece, ep_lines, ep_level, ep_rew, ep_term, ep_reg, hit_line_cap=True, topped_out=False)
        added = pq.flush_to_replay(
            l18_model, fe, rb, 130, 0.92, 0.25, device, 256, False,
            value_mode="next_piece", seam_eval=seam_eval, score_unit=22800.0, rem_horizon=230,
        )
        assert added == 1
        expected_g0 = (24000.0 / 22800.0) + expected_l18
        assert abs(float(rb.target[0]) - expected_g0) < 0.05, f"Replay target={rb.target[0]} vs {expected_g0}"


def test_mixed_warm_cold_cli_validation_and_smoke() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        seam_p = tmp_p / "seam_prog.pt"
        _save_constant_seam_ckpt(seam_p, 17.0)

        # Save a fixed-L19 160-bin warm-start source checkpoint
        m19 = tp.build_tabula_rasa_model(
            "s", 100, 160, start_level=19, fixed_level=True, value_mode="next_piece"
        )
        sd19 = {k: v.detach().cpu() for k, v in m19.state_dict().items()}
        warm_p = tmp_p / "v2diff_l19.pt"
        tp.atomic_torch_save(
            {
                "arm_name": "c0",
                "target_well": 0,
                "model_size": "s",
                "value_mode": "next_piece",
                "start_level": 19,
                "fixed_level": True,
                "base_lines": 0,
                "max_lines": 100,
                "num_bins": 160,
                "v_min": float(m19.head.v_min),
                "v_max": float(m19.head.v_max),
                "opt_steps": 10,
                "state_dict": sd19,
                "ema_state_dict": sd19,
            },
            warm_p,
        )

        # CLI validation checks
        p = rma.build_arg_parser()
        base = [
            "--suite-name", "s_test",
            "--arms", "warm_c0:0,cold_c0:0",
            "--model-size", "s",
            "--value-mode", "next_piece",
            "--start-level", "18",
            "--no-fixed-level",
            "--max-lines", "130",
            "--rem-horizon", "230",
            "--num-bins", "256",
            "--seed-max-h", "10",
            "--seam-ckpt", str(seam_p),
            "--init-ckpts", f"warm_c0:{warm_p},cold_c0:none",
            "--allow-cross-regime-init",
            "--warm-hl-scale", "2.583",
            "--warm-absorb-grav-shift", "0.5",
            "--scaffold-opt-steps", "0",
            "--arm-scaffold-steps", "warm_c0:0,cold_c0:4",
            "--arm-lrs", "warm_c0:1.2e-4,cold_c0:3.0e-4",
            "--phase2-seed-frac", "0.25",
            "--lr", "3.0e-4",
            "--lr-min", "2.0e-5",
            "--max-opt-steps", "8",
            "--eval-every-opt", "4",
        ]
        specs, cks = rma.validate_multi_args(p.parse_args(base))
        assert [n for n, _ in specs] == ["warm_c0", "cold_c0"]
        assert set(cks.keys()) == {"warm_c0"}

        # Reject missing arm in --init-ckpts, --warm-hl-scale without cross-regime, bad rem-horizon, bad lr_min
        for bad_override in [
            ["--init-ckpts", f"warm_c0:{warm_p}"],
            ["--rem-horizon", "100"],
            ["--lr-min", "2.0e-4"],  # > warm_c0 lr 1.2e-4
            ["--warm-hl-scale", "-1.0"],
            ["--phase2-seed-frac", "1.5"],
        ]:
            try:
                rma.validate_multi_args(p.parse_args(base + bad_override))
                raise AssertionError(f"Expected ValueError for {bad_override}")
            except ValueError:
                pass

        # End-to-end 2-arm lockstep smoke test (warm_c0 + cold_c0) with seam payout & full-proxy shootout
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--out-dir", str(tmp_p),
            "--suite-name", "l18_two_arm_smoke",
            "--arms", "warm_c0:0,cold_c0:0",
            "--model-size", "s",
            "--value-mode", "next_piece",
            "--start-level", "18",
            "--no-fixed-level",
            "--max-lines", "130",
            "--rem-horizon", "230",
            "--max-pieces", "30",
            "--eval-max-pieces", "20",
            "--num-bins", "256",
            "--num-games", "16",
            "--seed-max-h", "10",
            "--seam-ckpt", str(seam_p),
            "--init-ckpts", f"warm_c0:{warm_p},cold_c0:none",
            "--allow-cross-regime-init",
            "--warm-hl-scale", "2.583",
            "--warm-absorb-grav-shift", "0.5",
            "--scaffold-opt-steps", "0",
            "--arm-scaffold-steps", "warm_c0:0,cold_c0:2",
            "--arm-lrs", "warm_c0:1.2e-4,cold_c0:3.0e-4",
            "--phase2-seed-frac", "0.25",
            "--max-opt-steps", "4",
            "--eval-every-opt", "2",
            "--eval-games", "4",
            "--final-eval-games", "4",
            "--replay-capacity", "1024",
            "--min-replay", "32",
            "--batch-size", "16",
            "--ema-flush-min", "32",
            "--lr", "3.0e-4",
            "--lr-min", "2.0e-5",
            "--seed", "42",
        ]
        subprocess.run(cmd, check=True)

        suite_dir = tmp_p / "l18_two_arm_smoke"
        fs = json.loads((suite_dir / "final_shootout.json").read_text(encoding="utf-8"))
        assert fs["provenance"]["rank_metric"] == "mean_full_proxy"
        assert fs["provenance"]["rem_horizon"] == 230
        assert len(fs["results"]) == 2
        for arm_name, exp_scaf, exp_lr in (("warm_c0", 0, 1.2e-4), ("cold_c0", 2, 3.0e-4)):
            ck = torch.load(suite_dir / arm_name / "latest.pt", map_location="cpu", weights_only=False)
            assert ck["rem_horizon"] == 230
            assert ck["num_bins"] == 256
            assert ck["arm_scaffold_opt_steps"] == exp_scaf
            assert abs(float(ck["arm_lr"]) - exp_lr) < 1e-9
            tp.validate_hlgauss_edges_match(
                ck["ema_state_dict"], float(ck["v_min"]), float(ck["v_max"]), arm_name
            )
            with (suite_dir / arm_name / "metrics.jsonl").open("r", encoding="utf-8") as f:
                recs = [json.loads(line) for line in f if line.strip()]
            assert len(recs) >= 2
            assert "l18_probes" in recs[-1]
            assert "mean_full_proxy" in recs[-1]["ema"]
            assert "mid_left_mean" in recs[-1]["ema"]


def main() -> None:
    test_rem_horizon_and_grav_bias_absorption()
    test_project_hlgauss_head_linear_160_to_256()
    test_td_lambda_seam_payout_conservation()
    test_seam_evaluator_q_values_and_replay_flush()
    test_mixed_warm_cold_cli_validation_and_smoke()
    print("test_l18_seam_and_two_arm PASSED", flush=True)


if __name__ == "__main__":
    main()
