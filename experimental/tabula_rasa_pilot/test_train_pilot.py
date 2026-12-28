#!/usr/bin/env python3
"""Unit tests for experimental/tabula_rasa_pilot/train_pilot.py."""

from __future__ import annotations

import copy
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_pilot as tp  # noqa: E402


def test_td_lambda_targets_and_regret_cut() -> None:
    rew = np.array([0.0, 0.0333, 0.0, 1.0, 0.0], dtype=np.float32)
    v_ema = np.array([5.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float32)
    term_none = np.zeros(5, dtype=np.uint8)
    reg_zero = np.zeros(5, dtype=np.float32)

    # Pure Monte Carlo (lambda = 1.0) on top-out episode: G_t = sum_{k > t} r_k
    targs, keep = tp.compute_td_lambda_targets(
        rew, v_ema, term_none, reg_zero, hit_line_cap_last=False, topped_out=True, td_lambda=1.0, regret_scale=0.0
    )
    assert keep == 5
    expected_mc = np.array([1.0333, 1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    assert np.allclose(targs, expected_mc, atol=1e-5), f"{targs} vs {expected_mc}"

    # Pure 1-step TD (lambda = 0.0) on top-out episode: G_t = r_{t+1} + v_ema[t+1], G_{T-1} = 0.0
    targs0, keep0 = tp.compute_td_lambda_targets(
        rew, v_ema, term_none, reg_zero, hit_line_cap_last=False, topped_out=True, td_lambda=0.0, regret_scale=0.0
    )
    assert keep0 == 5
    expected_td0 = np.array([0.0333 + 4.0, 0.0 + 3.0, 1.0 + 2.0, 0.0 + 1.0, 0.0], dtype=np.float32)
    assert np.allclose(targs0, expected_td0, atol=1e-5), f"{targs0} vs {expected_td0}"

    # Deterministic all-dead terminal on last move (term[4] == 1): v_ema[4]=1.0 must NOT leak into G[3]
    term_dead = np.array([0, 0, 0, 0, 1], dtype=np.uint8)
    targs_dead, keep_dead = tp.compute_td_lambda_targets(
        rew, v_ema, term_dead, reg_zero, hit_line_cap_last=False, topped_out=True, td_lambda=0.5, regret_scale=0.0
    )
    assert keep_dead == 5
    assert abs(float(targs_dead[3])) < 1e-6, f"All-dead v_ema leaked into G[3]: {targs_dead[3]}"

    # Exact afterstate Retrace(lambda) regret shielding:
    # 1) Non-lethal exploratory blunder at step 2 (regret=9.0): G[1] must stay shielded at v_ema[1]=4.0,
    #    and G[0] must bootstrap cleanly from G[1]=4.0 rather than blundered post-step-2 returns.
    reg_blunder = np.array([0.0, 0.0, 9.0, 0.0, 0.0], dtype=np.float32)
    targs_reg, _ = tp.compute_td_lambda_targets(
        rew, v_ema, term_none, reg_blunder, hit_line_cap_last=False, topped_out=True, td_lambda=0.95, regret_scale=0.25
    )
    assert abs(float(targs_reg[1]) - 4.0) < 1e-4, f"Blunder shielding failed at t=1: {targs_reg[1]}"
    assert abs(float(targs_reg[0]) - (0.0333 + 4.0)) < 1e-4, f"Blunder shielding failed at t=0: {targs_reg[0]}"

    # 2) Exploratory suicide on final step (terminal[4]=1, regret[4]=10.0):
    #    s'_4 itself gets exact G[4]=0.0, while healthy ancestor s'_3 stays shielded at v_ema[3]=2.0!
    reg_suicide = np.array([0.0, 0.0, 0.0, 0.0, 10.0], dtype=np.float32)
    targs_sui, _ = tp.compute_td_lambda_targets(
        rew, v_ema, term_dead, reg_suicide, hit_line_cap_last=False, topped_out=True, td_lambda=0.92, regret_scale=0.25
    )
    assert abs(float(targs_sui[4])) < 1e-6, f"Suicide state must still get 0.0: {targs_sui[4]}"
    assert abs(float(targs_sui[3]) - 2.0) < 1e-4, f"Ancestor of suicide was contaminated: {targs_sui[3]}"

    # Episode ending by hitting max_lines on last move: exclude last afterstate, G_{T-2} = r_{T-1}
    rew_cap = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    v_cap = np.array([2.0, 1.5, 99.0], dtype=np.float32)
    term_cap = np.array([0, 0, 1], dtype=np.uint8)
    targs_cap, keep_cap = tp.compute_td_lambda_targets(
        rew_cap, v_cap, term_cap, np.zeros(3, dtype=np.float32),
        hit_line_cap_last=True, topped_out=False, td_lambda=0.5, regret_scale=0.0,
    )
    assert keep_cap == 2
    assert np.allclose(targs_cap, np.array([1.75, 1.0], dtype=np.float32), atol=1e-5), targs_cap

    # T=1 edge cases
    t1_cap, k1_cap = tp.compute_td_lambda_targets(
        np.array([1.0], dtype=np.float32), np.array([5.0], dtype=np.float32),
        np.array([1], dtype=np.uint8), np.array([0.0], dtype=np.float32),
        hit_line_cap_last=True, topped_out=False, td_lambda=0.92,
    )
    assert k1_cap == 0 and t1_cap.shape[0] == 0

    t1_to, k1_to = tp.compute_td_lambda_targets(
        np.array([0.0], dtype=np.float32), np.array([5.0], dtype=np.float32),
        np.array([0], dtype=np.uint8), np.array([0.0], dtype=np.float32),
        hit_line_cap_last=False, topped_out=True, td_lambda=0.92,
    )
    assert k1_to == 1 and float(t1_to[0]) == 0.0


def test_raw_inputs_and_hlgauss_bounds() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    rows = np.zeros((3, tp.BOARD_ROWS), dtype=np.uint16)
    rows[0, 19] = 1 << 9  # col 0, bottom row
    rows[1, 0] = 1 << 0   # col 9, top row
    lines = np.array([0, 129, 229], dtype=np.int32)
    level = np.array([18, 19, 29], dtype=np.int32)

    planes, glob = tp.build_raw_inputs(fe, rows, lines, level, max_lines=230, device=device)
    assert planes.shape == (3, 3, 20, 10)
    assert glob.shape == (3, 6)
    assert float(planes[0, 0, 19, 0]) == 1.0 and float(planes[0, 0, 19, 9]) == 0.0
    assert float(planes[1, 0, 0, 9]) == 1.0 and float(planes[1, 0, 0, 0]) == 0.0
    # grav_regime: L18->0.0, L19->0.5, L29->1.0
    assert np.allclose(glob[:, 5].cpu().numpy(), [0.0, 0.5, 1.0], atol=1e-6)
    # mod4 one-hot: 0->idx0, 129%4=1->idx1, 229%4=1->idx1
    assert float(glob[0, 1]) == 1.0 and float(glob[1, 2]) == 1.0 and float(glob[2, 2]) == 1.0

    # HL-Gauss bounds have >= 4*sigma padding on both ends
    for max_l in (130, 230, 300):
        v_min, v_max = tp.compute_hlgauss_bounds(max_l, 256)
        assert v_min < -0.5 and v_max > 33.5 if max_l == 130 else v_max > 66.0


def test_zero_centered_init_ema_and_train_step() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = tp.build_tabula_rasa_model("s", max_lines=130, num_bins=256).to(device)
    ema_model = copy.deepcopy(model).to(device)

    rows = np.zeros((32, tp.BOARD_ROWS), dtype=np.uint16)
    piece = np.arange(32, dtype=np.uint8) % 7
    lines = np.zeros(32, dtype=np.int32)
    level = np.full(32, 18, dtype=np.int32)

    v_init = tp.infer_values(model, fe, rows, piece, lines, level, 130, device, 256, use_bf16=False)
    assert np.all(np.isfinite(v_init))
    assert abs(float(v_init.mean())) < 0.15, f"Initial mean V too far from 0: {v_init.mean()}"

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    targets = np.full(32, 1.0, dtype=np.float32)
    loss1 = tp.train_step(model, fe, opt, (rows, piece, lines, level, targets), 130, device, False, 1.0)
    assert np.isfinite(loss1) and loss1 > 0.0

    # EMA update should blend params and BN running stats without touching constant HL-Gauss edges
    edges_before = ema_model.head.edges.clone()
    tp.update_ema(ema_model, model, decay=0.995, opt_step=1)
    assert torch.equal(ema_model.head.edges, edges_before)


def test_dead_spawn_loses_to_zero_surviving_move() -> None:
    # Verify DEAD_SPAWN_TIEBREAK ranks guaranteed death strictly below a 0.0-clamped surviving move
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = tp.load_env_lib()
    fe = tp.BoardFeatureExtractor().to(device)
    model = tp.build_tabula_rasa_model("s", max_lines=130, num_bins=256).to(device)
    with tp.CppBatchEnv(lib, 2, 130, 50, seed_frac=0.0, seed=1) as env:
        total = env.expand()
        assert total >= 2
        # Artificially mark candidate 0 as dead spawn (terminal=1, hit_line_cap=0) and candidate 1 surviving
        env.terminal[0] = 1
        env.hit_line_cap[0] = 0
        env.reward[0] = 0.0
        env.terminal[1] = 0
        env.hit_line_cap[1] = 0
        env.reward[1] = 0.0
        q_vals, _ = tp.compute_candidate_q_values(env, total, model, fe, 130, device, 256, use_bf16=False)
        assert q_vals[0] < 0.0 and q_vals[1] >= 0.0


def test_checkpoint_resume_and_validation() -> None:
    parser = tp.build_arg_parser()
    args = parser.parse_args(["--max-lines", "130", "--num-bins", "256", "--model-size", "s"])
    tp.validate_args(args)

    # Bad args rejected
    for bad in (
        ["--min-replay", "10000", "--replay-capacity", "5000"],
        ["--min-tau", "0"],
        ["--seed-frac", "1.5"],
        ["--td-lambda", "-0.1"],
    ):
        try:
            tp.validate_args(parser.parse_args(bad))
            raise AssertionError(f"Expected ValueError for {bad}")
        except ValueError:
            pass

    model = tp.build_tabula_rasa_model("s", 130, 256)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ckpt.pt"
        payload = {
            "model_size": "s",
            "max_lines": 130,
            "num_bins": 256,
            "v_min": float(model.head.v_min),
            "v_max": float(model.head.v_max),
            "state_dict": tp._cpu_state_dict(model),
            "ema_state_dict": tp._cpu_state_dict(ema),
            "optimizer_state_dict": opt.state_dict(),
            "opt_steps": 42,
            "sp_games": 100,
            "sp_transitions": 3000,
            "sp_boards": 75000,
            "best_eval_score": 12345.0,
        }
        tp.atomic_torch_save(payload, p)
        m2 = tp.build_tabula_rasa_model("s", 130, 256)
        e2 = copy.deepcopy(m2)
        o2 = torch.optim.AdamW(m2.parameters(), lr=3e-4)
        restored = tp.load_resume_checkpoint(str(p), args, m2, e2, o2)
        assert restored["opt_steps"] == 42 and restored["best_eval_score"] == 12345.0

        # Mismatched max_lines must raise ValueError
        bad_args = parser.parse_args(["--max-lines", "230", "--num-bins", "256", "--model-size", "s"])
        m3 = tp.build_tabula_rasa_model("s", 230, 256)
        e3 = copy.deepcopy(m3)
        o3 = torch.optim.AdamW(m3.parameters(), lr=3e-4)
        try:
            tp.load_resume_checkpoint(str(p), bad_args, m3, e3, o3)
            raise AssertionError("Expected ValueError on max_lines mismatch")
        except ValueError:
            pass


def test_replay_buffer_and_pending_queue_end_to_end() -> None:
    buf = tp.ReplayBuffer(capacity=10)
    for k in range(3):
        buf.add_batch(
            np.full((6, tp.BOARD_ROWS), k, dtype=np.uint16),
            np.full(6, k, dtype=np.uint8),
            np.full(6, k * 10, dtype=np.int32),
            np.full(6, 18, dtype=np.int32),
            np.full(6, float(k), dtype=np.float32),
        )
    assert buf.size == 10 and buf.total_added == 18
    assert int((buf.target == 2.0).sum()) == 6 and int((buf.target == 1.0).sum()) == 4

    # Test PendingEpisodeQueue directly with mixed top-out and hit-line-cap episodes
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = tp.load_env_lib()
    fe = tp.BoardFeatureExtractor().to(device)
    model = tp.build_tabula_rasa_model("s", max_lines=130, num_bins=256).to(device)

    pq = tp.PendingEpisodeQueue()
    pq.push(
        np.zeros((3, tp.BOARD_ROWS), dtype=np.uint16),
        np.array([0, 1, 2], dtype=np.uint8),
        np.array([0, 0, 130], dtype=np.int32),
        np.array([18, 18, 19], dtype=np.int32),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
        np.array([0, 0, 1], dtype=np.uint8),
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
        hit_line_cap=True,
        topped_out=False,
    )
    pq.push(
        np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16),
        np.array([3, 4], dtype=np.uint8),
        np.array([0, 0], dtype=np.int32),
        np.array([18, 18], dtype=np.int32),
        np.array([0.0, 0.0], dtype=np.float32),
        np.array([0, 1], dtype=np.uint8),
        np.array([0.0, 0.0], dtype=np.float32),
        hit_line_cap=False,
        topped_out=True,
    )
    rb2 = tp.ReplayBuffer(capacity=16)
    added = pq.flush_to_replay(model, fe, rb2, 130, 0.92, 0.25, device, 256, use_bf16=False)
    assert added == 4 and rb2.size == 4 and pq.total_steps == 0
    assert abs(float(rb2.target[1]) - 1.0) < 1e-5  # hit_line_cap penultimate step gets exact r_{T-1}=1.0
    assert abs(float(rb2.target[3])) < 1e-5  # top-out final step gets exact 0.0

    ev = tp.run_greedy_eval(
        lib, model, fe, num_games=16, max_lines=130, eval_max_pieces=200,
        eval_seed=123, device=device, max_batch=1024, use_bf16=False,
    )
    assert ev["games"] == 16 and ev["mean_pieces"] >= 5.0 and ev["eval_boards_per_sec"] > 0.0


def test_next_piece_rao_blackwell_unbiasedness_and_2ply_parity() -> None:
    # 1) NES_TRANSITION_PROB exact row sums
    assert tp.NES_TRANSITION_PROB.shape == (7, 7)
    assert np.allclose(tp.NES_TRANSITION_PROB.sum(axis=1), 1.0, atol=1e-6)

    # 2) Exact zero-bias & strict variance reduction of Rao-Blackwellized TD(lambda) on synthetic 7-piece MDP
    # True values V*(b', q) = [4.0, 2.0, 2.5, 2.5, 2.5, 1.0, 1.0]; noisy/imperfect V_ema = 0.8 * V* + 0.3
    v_true = np.array([4.0, 2.0, 2.5, 2.5, 2.5, 1.0, 1.0], dtype=np.float64)
    v_ema = 0.8 * v_true + 0.3
    prev_p = 4  # T
    probs = tp.NES_TRANSITION_PROB[prev_p].astype(np.float64)
    v_after_ema = float(np.dot(probs, v_ema))
    v_after_true = float(np.dot(probs, v_true))
    r1 = 1.0
    lam = 0.92

    # Enumerate exact expectation over all 7 realized draws q in 0..6
    rb_vals = []
    naive_vals = []
    for q in range(7):
        targs, keep = tp.compute_next_piece_td_lambda_targets(
            rewards_teq=np.array([0.0, r1], dtype=np.float32),
            v_cur_next=np.array([2.0, v_ema[q]], dtype=np.float32),
            v_after_exp=np.array([2.0, v_after_ema], dtype=np.float32),
            terminal_flags=np.array([0, 0], dtype=np.uint8),
            regrets=np.array([0.0, 0.0], dtype=np.float32),
            hit_line_cap_last=False,
            topped_out=False,
            td_lambda=lam,
            regret_scale=0.25,
        )
        # With topped_out=False and hit_line_cap_last=False, t=1 bootstraps to v_cur_next[1]=v_ema[q].
        # For a 3-step trajectory where step 1 yields true value v_true[q] at step 2:
        targs3, keep3 = tp.compute_next_piece_td_lambda_targets(
            rewards_teq=np.array([0.0, r1, v_true[q]], dtype=np.float32),
            v_cur_next=np.array([2.0, v_ema[q], 0.0], dtype=np.float32),
            v_after_exp=np.array([2.0, v_after_ema, 0.0], dtype=np.float32),
            terminal_flags=np.array([0, 0, 1], dtype=np.uint8),
            regrets=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            hit_line_cap_last=True,
            topped_out=False,
            td_lambda=lam,
            regret_scale=0.25,
        )
        assert keep == 2 and keep3 == 2
        assert abs(float(targs[0]) - (r1 + v_after_ema)) < 1e-5
        rb_vals.append(float(targs3[0]))
        naive_vals.append(r1 + (1.0 - lam) * v_after_ema + lam * v_true[q])

    rb_arr = np.asarray(rb_vals)
    nv_arr = np.asarray(naive_vals)
    exp_rb = float(np.dot(probs, rb_arr))
    exp_nv = float(np.dot(probs, nv_arr))
    expected_exact = r1 + (1.0 - lam) * v_after_ema + lam * v_after_true
    assert abs(exp_rb - expected_exact) < 1e-5
    assert abs(exp_rb - exp_nv) < 1e-5
    var_rb = float(np.dot(probs, (rb_arr - exp_rb) ** 2))
    var_nv = float(np.dot(probs, (nv_arr - exp_nv) ** 2))
    assert var_rb < 0.1 * var_nv, f"Expected big variance reduction: rb={var_rb} vs naive={var_nv}"

    # 3) Retrace regret shielding in next_piece mode
    t_sh, k_sh = tp.compute_next_piece_td_lambda_targets(
        rewards_teq=np.array([0.0, 0.0], dtype=np.float32),
        v_cur_next=np.array([5.0, 0.0], dtype=np.float32),
        v_after_exp=np.array([5.0, 0.0], dtype=np.float32),
        terminal_flags=np.array([0, 1], dtype=np.uint8),
        regrets=np.array([0.0, 2.0], dtype=np.float32),
        hit_line_cap_last=False,
        topped_out=True,
        td_lambda=0.92,
        regret_scale=0.25,
    )
    assert k_sh == 2 and abs(float(t_sh[1])) < 1e-6 and float(t_sh[0]) > 4.99

    # 4) PendingEpisodeQueue in next_piece mode shifts ep_piece[1:] + next_piece_last cleanly
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = tp.load_env_lib()
    fe = tp.BoardFeatureExtractor().to(device)
    model = tp.build_tabula_rasa_model(
        "s", max_lines=100, num_bins=160, start_level=19, fixed_level=True, value_mode="next_piece"
    ).to(device)
    assert abs(model.head.v_min - (-5.0)) < 1e-5
    assert model.head.v_max >= 26.5

    # infer_values(next_piece) exact parity with NES_TRANSITION_PROB @ clip(infer_all7_values, 0, v_max)
    r_test = np.zeros((7, tp.BOARD_ROWS), dtype=np.uint16)
    r_test[:, 19] = np.arange(1, 8, dtype=np.uint16)
    p_test = np.arange(7, dtype=np.uint8)
    l_test = np.zeros(7, dtype=np.int32)
    lv_test = np.full(7, 19, dtype=np.int32)
    v7 = np.clip(
        tp.infer_all7_values(model, fe, r_test, l_test, lv_test, 100, device, 256, False),
        0.0,
        float(model.head.v_max),
    )
    v_exp_ref = (tp.NES_TRANSITION_PROB[p_test] * v7).sum(axis=1)
    v_exp_got = tp.infer_values(
        model, fe, r_test, p_test, l_test, lv_test, 100, device, 256, False, value_mode="next_piece"
    )
    assert np.allclose(v_exp_got, v_exp_ref, atol=1e-5)

    # Edge cases T=0, T=1, and piece-cap in compute_next_piece_td_lambda_targets
    t0, k0 = tp.compute_next_piece_td_lambda_targets(
        np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32),
        np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.float32), False, False, 0.92,
    )
    assert k0 == 0 and t0.size == 0
    t1_cap, k1_cap = tp.compute_next_piece_td_lambda_targets(
        np.array([1.0], dtype=np.float32), np.array([2.0], dtype=np.float32), np.array([2.0], dtype=np.float32),
        np.array([1], dtype=np.uint8), np.array([0.0], dtype=np.float32), True, False, 0.92,
    )
    assert k1_cap == 0 and t1_cap.size == 0
    t1_pc, k1_pc = tp.compute_next_piece_td_lambda_targets(
        np.array([0.0], dtype=np.float32), np.array([3.5], dtype=np.float32), np.array([3.5], dtype=np.float32),
        np.array([0], dtype=np.uint8), np.array([0.0], dtype=np.float32), False, False, 0.92,
    )
    assert k1_pc == 1 and abs(float(t1_pc[0]) - 3.5) < 1e-5

    pq = tp.PendingEpisodeQueue()
    pq.push(
        np.zeros((3, tp.BOARD_ROWS), dtype=np.uint16),
        np.array([0, 2, 5], dtype=np.uint8),
        np.array([0, 0, 100], dtype=np.int32),
        np.array([19, 19, 19], dtype=np.int32),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
        np.array([0, 0, 1], dtype=np.uint8),
        np.array([0.0, 0.0, 0.0], dtype=np.float32),
        hit_line_cap=True,
        topped_out=False,
        next_piece_last=255,
    )
    pq.push(
        np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16),
        np.array([1, 4], dtype=np.uint8),
        np.array([0, 0], dtype=np.int32),
        np.array([19, 19], dtype=np.int32),
        np.array([0.0, 0.0], dtype=np.float32),
        np.array([0, 1], dtype=np.uint8),
        np.array([0.0, 0.0], dtype=np.float32),
        hit_line_cap=False,
        topped_out=True,
        next_piece_last=6,
    )
    pq.push(
        np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16),
        np.array([2, 3], dtype=np.uint8),
        np.array([0, 0], dtype=np.int32),
        np.array([19, 19], dtype=np.int32),
        np.array([0.0, 0.0], dtype=np.float32),
        np.array([0, 0], dtype=np.uint8),
        np.array([0.0, 0.0], dtype=np.float32),
        hit_line_cap=False,
        topped_out=False,
        next_piece_last=0,
    )
    rb = tp.ReplayBuffer(capacity=16)
    added = pq.flush_to_replay(
        model, fe, rb, 100, 0.92, 0.25, device, 256, use_bf16=False, value_mode="next_piece"
    )
    assert added == 6 and pq.flushed_total == 6
    assert list(rb.piece[:6]) == [2, 5, 4, 6, 3, 0]
    assert abs(float(rb.target[1]) - 1.0) < 1e-5
    assert abs(float(rb.target[3])) < 1e-5

    # Invalid next_piece_last=255 on non-cap episode must raise RuntimeError
    pq_bad = tp.PendingEpisodeQueue()
    pq_bad.push(
        np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16),
        np.array([1, 4], dtype=np.uint8),
        np.array([0, 0], dtype=np.int32),
        np.array([19, 19], dtype=np.int32),
        np.array([0.0, 0.0], dtype=np.float32),
        np.array([0, 1], dtype=np.uint8),
        np.array([0.0, 0.0], dtype=np.float32),
        hit_line_cap=False,
        topped_out=True,
        next_piece_last=255,
    )
    try:
        pq_bad.flush_to_replay(model, fe, rb, 100, 0.92, 0.25, device, 256, False, value_mode="next_piece")
        raise AssertionError("Expected RuntimeError on invalid next_piece_last=255")
    except RuntimeError:
        pass

    # 5) compute_search_q_values selective_2ply triggers, passthrough, chunking, and terminal top-K preservation
    with tp.CppBatchEnv(
        lib, 4, 100, 200, seed_frac=0.0, seed=77, start_level=19, fixed_level=True
    ) as env:
        tot = env.expand()
        # Passthrough when gap_thresh=0, min_height=25, ply2_on_holes=False -> 0 triggered
        q_pass, n_ev_p, n_trig_p, n_act_p = tp.compute_search_q_values(
            env, tot, model, fe, 100, device, 2048, False, score_unit=24000.0,
            value_mode="next_piece", search_mode="selective_2ply", ply2_top_k=3,
            ply2_gap_thresh=0.0, ply2_min_height=25, ply2_on_holes=False,
        )
        assert n_act_p == 4 and n_trig_p == 0 and n_ev_p == tot

        # Full 2-ply with tiny max_pairs_chunk=2 exercises multi-chunk expansion cleanly
        q2_full, n_ev, n_trig, n_act = tp.compute_search_q_values(
            env, tot, model, fe, 100, device, 2048, False, score_unit=24000.0,
            value_mode="next_piece", search_mode="full_2ply", ply2_top_k=3, max_pairs_chunk=2,
        )
        assert n_act == 4 and n_trig == 4 and n_ev > tot
        for g in range(4):
            s, e = int(env.offsets[g]), int(env.offsets[g + 1])
            unmasked = int(np.count_nonzero(q2_full[s:e] > -1.0e8))
            assert unmasked == min(3, e - s)
        tm = np.array([0.0, 0.08, 0.20, 0.40], dtype=np.float32)
        chosen, regret = env.select_boltzmann(q2_full, tm, 0.03, 0.40, top_k=5)
        for g in range(4):
            s = int(env.offsets[g])
            assert q2_full[s + int(chosen[g])] > -1.0e8
            assert math.isfinite(float(regret[g])) and float(regret[g]) >= 0.0

    # 6) run_greedy_eval under selective_2ply + stop_check early abort + temp profiles + cold_start_ramp=False
    ev2 = tp.run_greedy_eval(
        lib, model, fe, num_games=4, max_lines=100, eval_max_pieces=40, eval_seed=321,
        device=device, max_batch=2048, use_bf16=False, start_level=19, fixed_level=True,
        value_mode="next_piece", search_mode="selective_2ply", ply2_top_k=3,
    )
    assert ev2 is not None and ev2["games"] == 4 and ev2["ply2_trigger_pct"] >= 0.0
    ev_aborted = tp.run_greedy_eval(
        lib, model, fe, num_games=4, max_lines=100, eval_max_pieces=40, eval_seed=321,
        device=device, max_batch=2048, use_bf16=False, start_level=19, fixed_level=True,
        value_mode="next_piece", stop_check=lambda: True,
    )
    assert ev_aborted is None

    s_temps = tp.make_temp_schedule(8, "sharp")
    w_temps = tp.make_temp_schedule(8, "warmstart")
    assert list(s_temps[:2]) == [0.0, 0.0] and abs(float(s_temps.max()) - 0.15) < 1e-6
    assert int((w_temps == 0.0).sum()) == 4 and abs(float(w_temps.max()) - 0.15) < 1e-6

    m_a = tp.build_tabula_rasa_model("s", 30, 128)
    m_b = copy.deepcopy(m_a)
    with torch.no_grad():
        for p in m_a.parameters():
            p.add_(1.0)
    tp.update_ema(m_b, m_a, decay=0.995, opt_step=1, cold_start_ramp=False)
    # Without cold_start_ramp, step 1 moves only 0.5% toward m_a (vs ~82% with ramp)
    delta_first = float((next(m_a.parameters()) - next(m_b.parameters())).detach().abs().mean())
    assert abs(delta_first - 0.995) < 1e-4

    # load_resume_checkpoint must reject next_piece checkpoints
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "np_ckpt.pt"
        m_np = tp.build_tabula_rasa_model("s", 130, 256, value_mode="next_piece")
        tp.atomic_torch_save(
            {
                "model_size": "s",
                "value_mode": "next_piece",
                "max_lines": 130,
                "num_bins": 256,
                "v_min": float(m_np.head.v_min),
                "v_max": float(m_np.head.v_max),
                "state_dict": tp._cpu_state_dict(m_np),
            },
            p,
        )
        args = tp.build_arg_parser().parse_args(["--max-lines", "130", "--num-bins", "256"])
        m_prev = tp.build_tabula_rasa_model("s", 130, 256)
        try:
            tp.load_resume_checkpoint(str(p), args, m_prev, copy.deepcopy(m_prev), torch.optim.AdamW(m_prev.parameters()))
            raise AssertionError("Expected ValueError on next_piece resume into train_pilot.py")
        except ValueError:
            pass


def test_das_qt_inputs_replay_and_training() -> None:
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    das_vals = np.array([0, 5, 6, 9, 10, 14, 15, 16], dtype=np.uint8)
    n = das_vals.shape[0]
    rows = np.zeros((n, tp.BOARD_ROWS), dtype=np.uint16)
    rows[:, 19] = 0x3FE
    lines = np.zeros(n, dtype=np.int32)
    levels = np.full(n, 29, dtype=np.int32)

    planes, glob = tp.build_raw_inputs(
        fe, rows, lines, levels, 0, device, stationary=True, das_u8=das_vals, use_das_globals=True
    )
    assert planes.shape == (n, 3, 20, 10) and glob.shape == (n, 10)
    assert torch.all(glob[:, :5] == 0.0) and torch.all(glob[:, 5] == 1.0)
    expected_das = torch.tensor(
        [
            [0.0 / 16.0, 1.0, 0.0, 0.0],
            [5.0 / 16.0, 1.0, 0.0, 0.0],
            [6.0 / 16.0, 0.0, 0.0, 0.0],
            [9.0 / 16.0, 0.0, 0.0, 0.0],
            [10.0 / 16.0, 0.0, 1.0, 0.0],
            [14.0 / 16.0, 0.0, 1.0, 0.0],
            [15.0 / 16.0, 0.0, 1.0, 1.0],
            [16.0 / 16.0, 0.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(glob[:, 6:], expected_das, atol=1e-6)

    # Mismatch, out-of-range, and mod-256 integer-narrowing guards
    for kwargs in [
        dict(das_u8=None, use_das_globals=True),
        dict(das_u8=das_vals, use_das_globals=False),
        dict(das_u8=np.full(n, 17, dtype=np.uint8), use_das_globals=True),
        dict(das_u8=np.full(n, 256, dtype=np.int32), use_das_globals=True),
        dict(das_u8=np.full(n, 272, dtype=np.int32), use_das_globals=True),
    ]:
        try:
            tp.build_raw_inputs(fe, rows, lines, levels, 0, device, stationary=True, **kwargs)
            raise AssertionError(f"Expected ValueError for {kwargs}")
        except ValueError:
            pass

    # rc_s model (row+col, global_dim=10) + absorb_grav_regime_shift + ReplayBuffer(store_das=True)
    model = tp.build_tabula_rasa_model(
        "rc_s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
        stationary=True, hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=True,
    ).to(device)
    assert model.global_dim == tp.DAS_GLOBAL_DIM and model.use_col_tokens
    assert tp.model_uses_das_globals(model) is True
    tp.absorb_grav_regime_shift(model, 0.0)
    ema = copy.deepcopy(model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    rb = tp.ReplayBuffer(12, store_das=True)
    pq = tp.PendingEpisodeQueue()
    for ep_i in range(3):
        t_len = 5
        pq.push(
            rows[:t_len].copy(),
            np.arange(t_len, dtype=np.uint8) % 7,
            np.zeros(t_len, dtype=np.int32),
            np.full(t_len, 29, dtype=np.int32),
            np.zeros(t_len, dtype=np.float32),
            np.array([0, 0, 0, 0, 1], dtype=np.uint8),
            np.zeros(t_len, dtype=np.float32),
            hit_line_cap=False,
            topped_out=True,
            next_piece_last=ep_i % 7,
            das=np.array([16, 15, 10, 0, 16], dtype=np.uint8),
        )
    added = pq.flush_to_replay(
        ema, fe, rb, 0, 0.85, 0.06, device, 64, False, value_mode="next_piece", stationary=True
    )
    assert added == 15 and rb.size == 12
    rng = np.random.default_rng(123)
    batch = rb.sample(8, rng)
    assert len(batch) == 6
    assert set(batch[5].tolist()).issubset({0, 10, 15, 16})
    loss = tp.train_step(model, fe, opt, batch, 0, device, False, 1.0, stationary=True)
    assert math.isfinite(loss)
    assert model.glob_proj[0].weight.grad is not None
    assert float(model.glob_proj[0].weight.grad[:, 6:].abs().sum().item()) > 0.0

    # Non-DAS model rejects 6-tuple batch and DAS model rejects 5-tuple batch
    try:
        tp.train_step(model, fe, opt, batch[:5], 0, device, False, 1.0, stationary=True)
        raise AssertionError("Expected ValueError passing 5-tuple to DAS model")
    except ValueError:
        pass
    m_nodas = tp.build_tabula_rasa_model(
        "s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
        stationary=True, hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=False,
    ).to(device)
    try:
        tp.train_step(m_nodas, fe, torch.optim.AdamW(m_nodas.parameters()), batch, 0, device, False, 1.0, stationary=True)
        raise AssertionError("Expected ValueError passing 6-tuple to non-DAS model")
    except ValueError:
        pass

    # Legacy expand_2ply must reject das_qt env; ReplayBuffer rejects out-of-range das
    lib = tp.load_env_lib()
    with tp.CppBatchEnv(
        lib, 2, 0, 40, seed_frac=0.0, seed=2929, start_level=29, fixed_level=True,
        input_speed="das_qt", stationary=True,
    ) as env_d:
        env_d.expand()
        try:
            env_d.expand_2ply(np.array([0], dtype=np.int32), np.array([0], dtype=np.int32))
            raise AssertionError("Expected ValueError calling expand_2ply on das_qt env")
        except ValueError:
            pass
    try:
        rb.add_batch(
            rows[:1], np.zeros(1, dtype=np.uint8), np.zeros(1, dtype=np.int32),
            np.full(1, 29, dtype=np.int32), np.zeros(1, dtype=np.float32),
            das=np.array([272], dtype=np.int32),
        )
        raise AssertionError("Expected ValueError for out-of-range int32 das in ReplayBuffer")
    except ValueError:
        pass

    # End-to-end run_greedy_eval in das_qt mode reports EpisodeDasStats keys
    ev = tp.run_greedy_eval(
        lib, model, fe, num_games=4, max_lines=0, eval_max_pieces=40, eval_seed=2929,
        device=device, max_batch=512, use_bf16=False, start_level=29, fixed_level=True,
        value_mode="next_piece", search_mode="selective_2ply", ply2_top_k=3, ply2_min_height=99,
        ply2_gap_thresh=0.0, ply2_on_holes=False, ply2_on_das_loss=True, ply2_das_thresh=15,
        ply2_das_top_n=2, input_speed="das_qt", stationary=True,
    )
    assert ev is not None and ev["games"] == 4
    for key in ("qt_move_pct", "low_das_pct", "wall_charge_pct", "mean_incoming_das"):
        assert key in ev and math.isfinite(float(ev[key]))
    assert 0.0 <= float(ev["mean_incoming_das"]) <= 16.0

    # Non-DAS env and invalid ply2_top_k/ply2_das_top_n must be rejected
    with tp.CppBatchEnv(
        lib, 1, 0, 20, seed_frac=0.0, seed=2929, start_level=29, fixed_level=True,
        input_speed="das_qt", stationary=True,
    ) as env_d2:
        totd2 = env_d2.expand()
        for bad_kw in (
            dict(search_mode="selective_2ply", ply2_top_k=1, ply2_on_das_loss=True),
            dict(search_mode="selective_2ply", ply2_top_k=3, ply2_on_das_loss=True, ply2_das_top_n=4),
            dict(search_mode="full_2ply", ply2_top_k=3, ply2_on_das_loss=True),
        ):
            try:
                tp.compute_search_q_values(
                    env_d2, totd2, model, fe, 0, device, 64, False,
                    score_unit=tp.score_unit_for_level(29), value_mode="next_piece",
                    stationary=True, **bad_kw,
                )
                raise AssertionError(f"Expected ValueError for {bad_kw}")
            except ValueError:
                pass
    with tp.CppBatchEnv(
        lib, 1, 0, 20, seed_frac=0.0, seed=2929, start_level=29, fixed_level=True,
        input_speed="12hz", stationary=True,
    ) as env_12:
        tot12 = env_12.expand()
        try:
            tp.compute_search_q_values(
                env_12, tot12, m_nodas, fe, 0, device, 64, False,
                score_unit=tp.score_unit_for_level(29), value_mode="next_piece",
                search_mode="selective_2ply", ply2_top_k=3, ply2_on_das_loss=True, stationary=True,
            )
            raise AssertionError("Expected ValueError for ply2_on_das_loss on non-DAS env")
        except ValueError:
            pass


def test_l26_base200_start_pool_das_and_stationary_das_seam() -> None:
    # 1) start_level=26 / base_lines=200 authentic NES progression & validation
    assert tp.level_for_lines(26, False, 200, 0) == 26
    assert tp.level_for_lines(26, False, 200, 9) == 26
    assert tp.level_for_lines(26, False, 200, 10) == 27
    assert tp.level_for_lines(26, False, 200, 19) == 27
    assert tp.level_for_lines(26, False, 200, 20) == 28
    assert tp.level_for_lines(26, False, 200, 29) == 28
    assert tp.level_for_lines(26, False, 200, 30) == 29
    assert tp.level_for_lines(26, False, 200, 33) == 29
    assert tp.level_for_lines(26, True, 0, 25) == 26
    for bad_args in [(26, False, 0), (26, False, 130), (26, True, 200)]:
        try:
            tp.validate_base_lines(*bad_args)
            raise AssertionError(f"Expected ValueError for {bad_args}")
        except ValueError:
            pass

    # 2) load_and_validate_start_pool_das (stationary + finite-horizon + optional das)
    with tempfile.TemporaryDirectory() as td:
        p_ok = Path(td) / "pool_stat_das.npz"
        rows = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
        rows[1, 19] = np.uint16(0x1FF)
        np.savez(
            p_ok,
            rows=rows,
            lines=np.zeros(4, dtype=np.int32),
            prev_piece=np.array([0, 1, 6, 255], dtype=np.uint8),
            das=np.array([0, 10, 15, 16], dtype=np.uint8),
        )
        r_out, l_out, pp_out, d_out = tp.load_and_validate_start_pool_das(p_ok, 0, stationary=True)
        assert r_out.shape == (4, 20) and l_out.tolist() == [0, 0, 0, 0]
        assert pp_out.tolist() == [0, 1, 6, 255] and d_out is not None and d_out.tolist() == [0, 10, 15, 16]
        # 3-tuple non-DAS wrapper rejects pools containing 'das', and accepts 3-column pools
        try:
            tp.load_and_validate_start_pool(p_ok, 0, stationary=True)
            raise AssertionError("Expected ValueError for 3-tuple load_and_validate_start_pool on DAS pool")
        except ValueError:
            pass
        p_nodas = Path(td) / "pool_stat_nodas.npz"
        np.savez(p_nodas, rows=rows, lines=np.zeros(4, dtype=np.int32), prev_piece=pp_out)
        r3, l3, pp3 = tp.load_and_validate_start_pool(p_nodas, 0, stationary=True)
        assert np.array_equal(r3, r_out) and np.array_equal(l3, l_out) and np.array_equal(pp3, pp_out)

        # Stationary rejects non-zero lines; das > 16 rejected
        p_bad_ln = Path(td) / "bad_stat_ln.npz"
        np.savez(p_bad_ln, rows=rows, lines=np.array([0, 1, 0, 0], dtype=np.int32), prev_piece=pp_out)
        p_bad_das = Path(td) / "bad_das.npz"
        np.savez(p_bad_das, rows=rows, lines=np.zeros(4, dtype=np.int32), prev_piece=pp_out, das=np.array([0, 17, 10, 16], dtype=np.uint8))
        for bad_p in (p_bad_ln, p_bad_das):
            try:
                tp.load_and_validate_start_pool_das(bad_p, 0, stationary=True)
                raise AssertionError(f"Expected ValueError for {bad_p}")
            except ValueError:
                pass

        # 3) SeamPayoutEvaluator stationary das_qt payout math, spawn-dead zeroing, & das sensitivity
        device = torch.device("cpu")
        fe = tp.BoardFeatureExtractor().to(device)
        torch.manual_seed(2629)
        seam_model = tp.build_tabula_rasa_model(
            "rc_s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
            stationary=True, hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=True,
        ).to(device)
        # Non-zero head weights so das=0 vs das=16 produce distinct finite positive values
        with torch.no_grad():
            seam_model.head.base_logits.weight.normal_(0.0, 0.2)
            seam_model.head.base_logits.bias.fill_(0.0)
            seam_model.head.base_logits.bias[40:80].fill_(2.0)
            seam_model.head.delta_logits.weight.normal_(0.0, 0.15)
        seam_ckpt_p = Path(td) / "l29_seam.pt"
        torch.save(
            {
                "model_size": "rc_s",
                "value_mode": "next_piece",
                "input_speed": "das_qt",
                "use_das_globals": True,
                "global_dim": tp.DAS_GLOBAL_DIM,
                "start_level": 29,
                "fixed_level": True,
                "base_lines": 0,
                "max_lines": 0,
                "num_bins": 128,
                "stationary": True,
                "v_min": -1.5,
                "v_max": 10.0,
                "ema_state_dict": seam_model.state_dict(),
            },
            seam_ckpt_p,
        )
        seam_eval = tp.SeamPayoutEvaluator(seam_ckpt_p, fe, device, max_batch=64)
        assert seam_eval.stationary is True and seam_eval.use_das_globals is True
        l26_unit = tp.score_unit_for_level(26)  # 32,400
        assert abs(seam_eval.seam_max_teq_in_units(l26_unit) - 10.0 * (36000.0 / 32400.0)) < 1e-5

        b_empty = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        b_dead = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        b_dead[0] = np.uint16(0x078)
        b_dead[1] = np.uint16(0x038)
        ho_rows = np.stack([b_empty, b_empty, b_empty, b_dead], axis=0)
        ho_prev = np.array([0, 0, 0, 0], dtype=np.uint8)
        ho_lines = np.array([30, 33, 30, 30], dtype=np.int32)
        ho_das = np.array([16, 16, 0, 16], dtype=np.uint8)
        got = seam_eval.eval_handoffs(ho_rows, ho_prev, ho_lines, 30, l26_unit, das_u8=ho_das)
        assert got.shape == (4,) and np.all(np.isfinite(got))
        # Overshoot 30 vs 33 identical on stationary L29
        assert abs(float(got[0]) - float(got[1])) < 1e-6
        # Spawn-dead board pays exact 0.0
        assert float(got[3]) == 0.0
        # das=16 vs das=0 produce distinct payouts
        assert abs(float(got[0]) - float(got[2])) > 1e-4, f"Expected das sensitivity, got {got[0]} vs {got[2]}"
        # Exact match against manual infer_all7_values * NES_TRANSITION_PROB * (36000/32400)
        raw7 = tp.infer_all7_values(
            seam_eval.model, fe, ho_rows[:3], np.zeros(3, dtype=np.int32),
            np.full(3, 29, dtype=np.int32), 0, device, 64, False,
            rem_horizon=0, stationary=True, das_u8=ho_das[:3],
        )
        exp_v = (np.clip(raw7, 0.0, 10.0) * tp.NES_TRANSITION_PROB[ho_prev[:3]]).sum(axis=1)
        assert np.allclose(got[:3], exp_v * (36000.0 / 32400.0), atol=1e-5)

        # Reject missing das_u8, invalid das=17, new_lines < caller_max_lines, and regime mismatches
        for bad_call in (
            lambda: seam_eval.eval_handoffs(ho_rows[:1], ho_prev[:1], ho_lines[:1], 30, l26_unit),
            lambda: seam_eval.eval_handoffs(ho_rows[:1], ho_prev[:1], ho_lines[:1], 30, l26_unit, das_u8=np.array([17], dtype=np.uint8)),
            lambda: seam_eval.eval_handoffs(ho_rows[:1], ho_prev[:1], np.array([29], dtype=np.int32), 30, l26_unit, das_u8=np.array([16], dtype=np.uint8)),
            # Exit-level / speed regime guards (validate_caller_regime)
            lambda: seam_eval.validate_caller_regime(26, True, 0, 30, caller_input_speed="das_qt", caller_use_das=True),
            lambda: seam_eval.validate_caller_regime(26, False, 200, 20, caller_input_speed="das_qt", caller_use_das=True),
            lambda: seam_eval.validate_caller_regime(18, False, 0, 130, caller_input_speed="das_qt", caller_use_das=True),
            lambda: seam_eval.validate_caller_regime(26, False, 200, 30, caller_input_speed="10hz", caller_use_das=False),
        ):
            try:
                bad_call()
                raise AssertionError("Expected ValueError on invalid stationary das_qt seam call")
            except ValueError:
                pass
        # Valid caller regimes for L29 seam pass cleanly
        seam_eval.validate_caller_regime(26, False, 200, 30, caller_input_speed="das_qt", caller_use_das=True)
        seam_eval.validate_caller_regime(19, False, 130, 100, caller_input_speed="das_qt", caller_use_das=True)
        seam_eval.validate_caller_regime(18, False, 0, 230, caller_input_speed="das_qt", caller_use_das=True)

        # Malformed stationary seam metadata (missing v_min/v_max) must fail fast
        bad_seam_p = Path(td) / "bad_seam.pt"
        torch.save(
            {
                "model_size": "rc_s", "value_mode": "next_piece", "input_speed": "das_qt",
                "use_das_globals": True, "global_dim": tp.DAS_GLOBAL_DIM,
                "start_level": 29, "fixed_level": True, "base_lines": 0, "max_lines": 0,
                "num_bins": 128, "stationary": True, "ema_state_dict": seam_model.state_dict(),
            },
            bad_seam_p,
        )
        try:
            tp.SeamPayoutEvaluator(bad_seam_p, fe, device, max_batch=64)
            raise AssertionError("Expected ValueError for stationary seam missing v_min/v_max")
        except ValueError:
            pass

        # 4) Deterministic PendingEpisodeQueue.flush_to_replay with das_qt + stationary seam_eval
        m26 = tp.build_tabula_rasa_model(
            "rc_s", 30, 160, start_level=26, fixed_level=False, base_lines=200,
            value_mode="next_piece", seam_max_teq=seam_eval.seam_max_teq_in_units(l26_unit),
            use_das_globals=True,
        ).to(device)
        m26.eval()
        rb = tp.ReplayBuffer(capacity=32, store_das=True)
        pq = tp.PendingEpisodeQueue()
        for ep_das in (16, 0):
            ep_rows = np.stack([b_empty, b_empty], axis=0)
            ep_piece = np.array([1, 0], dtype=np.uint8)
            ep_lines = np.array([29, 33], dtype=np.int32)
            ep_level = np.array([28, 29], dtype=np.int32)
            ep_rew = np.array([0.0, 36000.0 / l26_unit], dtype=np.float32)
            ep_term = np.array([0, 1], dtype=np.uint8)
            ep_reg = np.array([0.0, 0.0], dtype=np.float32)
            ep_das_arr = np.array([16, ep_das], dtype=np.uint8)
            pq.push(
                ep_rows, ep_piece, ep_lines, ep_level, ep_rew, ep_term, ep_reg,
                hit_line_cap=True, topped_out=False, next_piece_last=0xFF, das=ep_das_arr,
            )
        added = pq.flush_to_replay(
            m26, fe, rb, max_lines=30, td_lambda=0.90, regret_scale=0.06,
            device=device, max_batch=64, use_bf16=False, value_mode="next_piece",
            seam_eval=seam_eval, score_unit=l26_unit, rem_horizon=30, stationary=False,
        )
        assert added == 2 and rb.size == 2
        # Step-0 target for each 2-step episode with regret=0 and r1=36000/32400 is exactly r1 + seam(das)
        exp_t_16 = (36000.0 / l26_unit) + float(got[0])
        exp_t_0 = (36000.0 / l26_unit) + float(got[2])
        assert abs(float(rb.target[0]) - exp_t_16) < 1e-4, f"{rb.target[0]} vs {exp_t_16}"
        assert abs(float(rb.target[1]) - exp_t_0) < 1e-4, f"{rb.target[1]} vs {exp_t_0}"
        assert abs(float(rb.target[0]) - float(rb.target[1])) > 1e-4

        # 5) End-to-end run_greedy_eval on L26 base_lines=200 max_lines=30 das_qt with stationary L29 seam
        lib = tp.load_env_lib()
        ev = tp.run_greedy_eval(
            lib, m26, fe, num_games=4, max_lines=30, eval_max_pieces=80, eval_seed=2629,
            device=device, max_batch=256, use_bf16=False, start_level=26, fixed_level=False,
            base_lines=200, score_unit=l26_unit, value_mode="next_piece", search_mode="1ply",
            seam_eval=seam_eval, input_speed="das_qt", stationary=False,
        )
        assert ev is not None and ev["games"] == 4
        assert "mean_full_proxy" in ev and "qt_move_pct" in ev and "handoff_das_mean" in ev


def test_das_qt_rt18_end_to_end_and_retrace() -> None:
    """Tests das_qt_rt18 greedy eval, zero-bias rt_mode=True Retrace(lambda), and cross-regime warm load."""
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = tp.build_tabula_rasa_model(
        "rc_s", max_lines=30, num_bins=64, start_level=19, fixed_level=True,
        value_mode="next_piece", use_das_globals=True,
    ).to(device)
    model.eval()
    lib = tp.load_env_lib()

    # 1) End-to-end run_greedy_eval under das_qt_rt18
    ev = tp.run_greedy_eval(
        lib, model, fe, num_games=4, max_lines=30, eval_max_pieces=80, eval_seed=1819,
        device=device, max_batch=256, use_bf16=False, start_level=19, fixed_level=True,
        value_mode="next_piece", search_mode="1ply", input_speed="das_qt_rt18", stationary=False,
    )
    assert ev is not None and ev["games"] == 4 and "low_das_pct" in ev

    # 2) PendingEpisodeQueue.flush_to_replay with rt_mode=True:
    #    (a) topped_out=True zeroes v_cur_next[-1] so target[0] = r1 + 0.0 (no dead-spawn bootstrap leak)
    #    (b) non-topout (piece cap) uses v_cur_next[1] directly (no NNB v_after_exp negative bias)
    rb_rt = tp.ReplayBuffer(16, store_das=True)
    pq = tp.PendingEpisodeQueue()
    ep_rows = np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16)
    ep_rows[1, 19] = 0x3FE
    ep_piece = np.array([0, 1], dtype=np.uint8)
    ep_lines = np.array([0, 4], dtype=np.int32)
    ep_level = np.array([19, 19], dtype=np.int32)
    ep_rew = np.array([0.0, 1.0], dtype=np.float32)
    ep_term = np.array([0, 0], dtype=np.uint8)
    ep_reg = np.array([0.0, 0.0], dtype=np.float32)
    ep_das = np.array([16, 10], dtype=np.uint8)
    pq.push(
        ep_rows, ep_piece, ep_lines, ep_level, ep_rew, ep_term, ep_reg,
        hit_line_cap=False, topped_out=True, next_piece_last=2, das=ep_das,
    )
    pq.push(
        ep_rows, ep_piece, ep_lines, ep_level, ep_rew, ep_term, ep_reg,
        hit_line_cap=False, topped_out=False, next_piece_last=2, das=ep_das,
    )
    added = pq.flush_to_replay(
        model, fe, rb_rt, max_lines=30, td_lambda=0.80, regret_scale=0.15,
        device=device, max_batch=64, use_bf16=False, value_mode="next_piece",
        score_unit=24000.0, rt_mode=True,
    )
    assert added == 4
    v_all7_1 = np.clip(
        tp.infer_all7_values(
            model, fe, ep_rows[1:2], ep_lines[1:2], ep_level[1:2],
            max_lines=30, device=device, max_batch=16, use_bf16=False, das_u8=ep_das[1:2],
        ),
        0.0,
        float(model.head.v_max),
    )
    v_cur_next_1 = float(v_all7_1[0, 2])
    # Episode 0 (topped_out=True): v_cur_next[1] zeroed -> target[0] = 1.0, target[1] = 0.0
    assert abs(float(rb_rt.target[0]) - 1.0) < 1e-5, f"{rb_rt.target[0]} vs 1.0"
    assert abs(float(rb_rt.target[1]) - 0.0) < 1e-6
    # Episode 1 (topped_out=False, piece cap): target[1] = v_cur_next_1, target[0] = 1.0 + v_cur_next_1
    assert abs(float(rb_rt.target[2]) - (1.0 + v_cur_next_1)) < 1e-4
    assert abs(float(rb_rt.target[3]) - v_cur_next_1) < 1e-4


def test_scalar1_das_encoding_and_compat() -> None:
    """Verifies canonical 1-scalar DAS encoding (global_dim=7) and legacy4 (global_dim=10) compatibility."""
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    rows = np.zeros((17, tp.BOARD_ROWS), dtype=np.uint16)
    lines = np.full(17, 10, dtype=np.int32)
    levels = np.full(17, 19, dtype=np.int32)
    das_all = np.arange(17, dtype=np.uint8)

    _, g_s1 = tp.build_raw_inputs(
        fe, rows, lines, levels, 100, device, das_u8=das_all, use_das_globals=True, das_encoding="scalar1"
    )
    assert g_s1.shape == (17, 7), f"Expected (17, 7), got {g_s1.shape}"
    expected = np.array([max(0.0, min(1.0, (float(d) - 5.0) / 10.0)) for d in range(17)], dtype=np.float32)
    assert np.allclose(g_s1[:, 6].numpy(), expected, atol=1e-6), f"{g_s1[:, 6].numpy()} vs {expected}"

    _, g_s1_stat = tp.build_raw_inputs(
        fe, rows, lines, levels, 0, device, stationary=True,
        das_u8=das_all, use_das_globals=True, das_encoding="scalar1",
    )
    assert g_s1_stat.shape == (17, 7)
    assert np.allclose(g_s1_stat[:, 6].numpy(), expected, atol=1e-6)

    _, g_l4 = tp.build_raw_inputs(
        fe, rows, lines, levels, 100, device, das_u8=das_all, use_das_globals=True, das_encoding="legacy4"
    )
    assert g_l4.shape == (17, 10)

    # Verify scalar1 rc_s model builds, infers, and trains cleanly
    m_s1 = tp.build_tabula_rasa_model(
        "rc_s", max_lines=100, num_bins=64, start_level=19, fixed_level=False,
        base_lines=130, value_mode="next_piece", use_das_globals=True, das_encoding="scalar1",
    ).to(device)
    assert m_s1.global_dim == 7
    assert tp.model_uses_das_globals(m_s1) is True
    assert tp.das_encoding_for_global_dim(m_s1.global_dim) == "scalar1"
    vals = tp.infer_all7_values(
        m_s1, fe, rows, lines, levels, 100, device, 32, False, das_u8=das_all
    )
    assert vals.shape == (17, 7) and np.all(np.isfinite(vals))
    opt = torch.optim.AdamW(m_s1.parameters(), lr=1e-4)
    batch = (
        rows[:4],
        np.zeros(4, dtype=np.uint8),
        lines[:4],
        levels[:4],
        np.full(4, 10.0, dtype=np.float32),
        das_all[:4],
    )
    loss = tp.train_step(m_s1, fe, opt, batch, 100, device, False, 1.0)
    assert np.isfinite(loss)


if __name__ == "__main__":
    test_td_lambda_targets_and_regret_cut()
    test_raw_inputs_and_hlgauss_bounds()
    test_zero_centered_init_ema_and_train_step()
    test_dead_spawn_loses_to_zero_surviving_move()
    test_checkpoint_resume_and_validation()
    test_replay_buffer_and_pending_queue_end_to_end()
    test_next_piece_rao_blackwell_unbiasedness_and_2ply_parity()
    test_das_qt_inputs_replay_and_training()
    test_l26_base200_start_pool_das_and_stationary_das_seam()
    test_das_qt_rt18_end_to_end_and_retrace()
    test_scalar1_das_encoding_and_compat()
    print("test_train_pilot PASSED")
