#!/usr/bin/env python3
"""Unit and MPS smoke tests for online full_2ply v7, piece_diff, ply-2 dead leaves, and fp16 actor."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_multi_arm as rma  # noqa: E402
import train_pilot as tp  # noqa: E402


def test_reduce_2ply_v7_exact_parity() -> None:
    lib = tp.load_env_lib()
    with tp.CppBatchEnv(
        lib, 2, 230, 50, seed_frac=0.0, seed=123, start_level=18, fixed_level=False, base_lines=0,
        input_speed="das_qt", stationary=False,
    ) as env:
        prev_p = np.array([0, 3], dtype=np.uint8)
        r1 = np.array([0.0, 0.25], dtype=np.float32)
        # Pair 0 has empty slot q=2; pair 1 has a negative-only slot q=5 (clamped to 0.0).
        slot_off = np.array(
            [0, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 13], dtype=np.int32
        )
        q2_vals = np.array(
            [1.0, 2.5, 0.4, 3.0, 1.2, 0.8, 0.9, 5.0, 2.0, 1.5, 4.0, 6.0, -0.5], dtype=np.float32
        )
        q_ref = env.reduce_2ply(prev_p, r1, slot_off, q2_vals)
        q_v7, v7 = env.reduce_2ply_v7(prev_p, r1, slot_off, q2_vals)
        assert np.allclose(q_ref, q_v7, atol=1e-7)
        exp_v7 = np.array(
            [
                [2.5, 0.4, 0.0, 3.0, 1.2, 0.8, 0.9],
                [5.0, 2.0, 1.5, 4.0, 6.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        assert np.allclose(v7, exp_v7, atol=1e-7)


def test_dead_and_sib_v7_buffers() -> None:
    rng = np.random.default_rng(1)
    db = tp.DeadLeafReplayBuffer(capacity=4, store_das=True)
    try:
        db.sample(1, rng)
        raise AssertionError("Expected ValueError sampling empty DeadLeafReplayBuffer")
    except ValueError:
        pass
    try:
        db.add_batch(np.zeros(tp.BOARD_ROWS, dtype=np.uint16), np.zeros(1, dtype=np.int32), np.zeros(1, dtype=np.int32), das=np.zeros(1, dtype=np.uint8))
        raise AssertionError("Expected ValueError on 1D rows")
    except ValueError:
        pass
    r = np.zeros((3, tp.BOARD_ROWS), dtype=np.uint16)
    l = np.array([10, 20, 30], dtype=np.int32)
    lv = np.array([18, 18, 18], dtype=np.int32)
    d = np.array([16, 10, 5], dtype=np.uint8)
    assert db.add_batch(r, l, lv, das=d) == 3
    assert db.add_batch(r[:2], l[:2] + 100, lv[:2], das=d[:2]) == 2
    assert db.size == 4
    try:
        db.sample(0, rng)
        raise AssertionError("Expected ValueError on batch_size=0")
    except ValueError:
        pass
    s = db.sample(6, rng)
    assert s["v7"].shape == (6, 7) and np.all(s["v7"] == 0.0)
    assert s["mask"].shape == (6, 7) and np.all(s["mask"] == 1.0)
    assert s["das"].shape == (6,)

    sb = tp.SibDiffReplayBuffer(capacity=4, k_pad=2, store_das=True, store_v7=True)
    pack = {
        "rows": np.zeros((2, 2, tp.BOARD_ROWS), dtype=np.uint16),
        "lines": np.zeros((2, 2), dtype=np.int32),
        "level": np.full((2, 2), 18, dtype=np.int32),
        "das": np.full((2, 2), 15, dtype=np.uint8),
        "q2": np.ones((2, 2), dtype=np.float32),
        "imm": np.zeros((2, 2), dtype=np.float32),
        "term": np.zeros((2, 2), dtype=np.float32),
        "seam_payout": np.zeros((2, 2), dtype=np.float32),
        "dead_tie": np.zeros((2, 2), dtype=np.float32),
        "valid_mask": np.ones((2, 2), dtype=np.float32),
        "best_j": np.zeros(2, dtype=np.int64),
        "prev_piece": np.zeros(2, dtype=np.uint8),
        "v7": np.full((2, 2, 7), 10.0, dtype=np.float32),
        "v7_mask": np.ones((2, 2), dtype=np.float32),
    }
    assert sb.add_batch(pack) == 2
    sp = sb.sample(3, rng)
    assert sp["v7"].shape == (3, 2, 7) and sp["v7_mask"].shape == (3, 2)
    bad = dict(pack)
    del bad["v7"]
    try:
        sb.add_batch(bad)
        raise AssertionError("Expected ValueError missing v7")
    except ValueError:
        pass
    bad_mask = dict(pack)
    bad_mask["v7_mask"] = np.array([[1.5, 0.0], [0.0, 1.0]], dtype=np.float32)
    try:
        sb.add_batch(bad_mask)
        raise AssertionError("Expected ValueError on v7_mask > 1.0")
    except ValueError:
        pass
    sb_no_v7 = tp.SibDiffReplayBuffer(capacity=4, k_pad=2, store_das=True, store_v7=False)
    try:
        sb_no_v7.add_batch(pack)
        raise AssertionError("Expected ValueError when store_v7=False receives v7")
    except ValueError:
        pass


def test_piece_diff_loss_numeric_and_masking() -> None:
    # Batch of 2 decisions, k_pad=3, 7 pieces.
    # Decision 0: best_j=0, sibling 1 valid non-term non-cap, sibling 2 padded (valid_mask=0).
    # Decision 1: best_j=1, sibling 0 is terminal (term=1), sibling 2 is cap (v7_mask=0).
    exp_v7 = torch.tensor(
        [
            [[10.0] * 7, [9.0] * 7, [99.0] * 7],
            [[0.0] * 7, [5.0] * 7, [50.0] * 7],
        ],
        dtype=torch.float32,
    )
    v7_true = torch.tensor(
        [
            [[10.0] * 7, [8.0] * 7, [0.0] * 7],
            [[1.0] * 7, [5.0] * 7, [0.0] * 7],
        ],
        dtype=torch.float32,
    )
    v7_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float32)
    term_t = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
    valid_m = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
    best_j_t = torch.tensor([0, 1], dtype=torch.long)
    delta = 0.5
    loss = tp.compute_piece_diff_loss(
        exp_v7, v7_true, v7_mask, term_t, valid_m, best_j_t, delta,
        has_pair_t=torch.tensor([1.0, 1.0], dtype=torch.float32),
    )
    # Only decision 0 sibling 1 survives: dv7_pred = -1.0, dv7_true = -2.0 -> |err| = 1.0 > delta=0.5.
    # Huber(1.0, delta=0.5) / 0.5 = (0.5 * (1.0 - 0.25)) / 0.5 = 0.75.
    assert abs(float(loss.item()) - 0.75) < 1e-6, f"Expected 0.75, got {float(loss.item())}"

    # When best_j itself is masked by v7_mask=0, all pairs must mask out -> loss == 0.0.
    v7_mask_bj0 = torch.tensor([[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float32)
    loss_zero = tp.compute_piece_diff_loss(
        exp_v7, v7_true, v7_mask_bj0, term_t, valid_m, best_j_t, delta
    )
    assert float(loss_zero.item()) == 0.0


def test_pack_siblings_v7_mask_padding_and_cap() -> None:
    lib = tp.load_env_lib()
    with tp.CppBatchEnv(
        lib, 1, 230, 50, seed_frac=0.0, seed=7, start_level=18, fixed_level=False, base_lines=0,
        input_speed="das_qt", stationary=False,
    ) as env:
        r_empty = np.zeros((1, tp.BOARD_ROWS), dtype=np.uint16)
        env.reset_from_boards(
            7, r_empty, np.array([229], dtype=np.int32), np.array([28], dtype=np.int32),
            np.array([0], dtype=np.uint8), das=np.array([15], dtype=np.uint8),
        )
        tot = env.expand()
        assert tot >= 3
        q_out = np.linspace(1.0, 1.0 + tot, tot, dtype=np.float32)
        v7_all = np.full((tot, 7), 7.5, dtype=np.float32)
        k = 3
        k_pad = 5
        # Mark first candidate hit_line_cap=1 (always terminal in C++) to verify seam cap mask is 0.0
        # and padded slots k..k_pad-1 stay 0.0.
        env.hit_line_cap[0] = 1
        env.terminal[0] = 1
        # Mark second candidate dead non-cap to verify exact 0.0 v7 target with v7_mask == 1.0.
        env.hit_line_cap[1] = 0
        env.terminal[1] = 1
        pack = tp._pack_triggered_siblings(
            env, [(0, 0, tot, np.arange(k, dtype=np.int32))], q_out, k_pad,
            np.float32(1.0 / float(tp.score_unit_for_level(18))), has_seam=True, v7_all=v7_all,
        )
        assert pack["v7_mask"][0, 0] == 0.0
        assert pack["v7_mask"][0, 1] == 1.0 and np.all(pack["v7"][0, 1] == 0.0)
        assert pack["v7_mask"][0, 2] == 1.0 and np.all(pack["v7"][0, 2] == 7.5)
        assert np.all(pack["v7_mask"][0, k:] == 0.0)
        assert np.all(pack["valid_mask"][0, k:] == 0.0)

        # Non-seam capped sibling gets v7_mask == 1.0 and v7 == 0.0 (matching distill_2ply).
        pack_ns = tp._pack_triggered_siblings(
            env, [(0, 0, tot, np.arange(k, dtype=np.int32))], q_out, k_pad,
            np.float32(1.0 / float(tp.score_unit_for_level(18))), has_seam=False, v7_all=v7_all,
        )
        assert pack_ns["v7_mask"][0, 0] == 1.0 and np.all(pack_ns["v7"][0, 0] == 0.0)
        assert np.all(pack_ns["v7_mask"][0, k:] == 0.0)


def test_validation_guards() -> None:
    base_argv = [
        "--suite-name", "s",
        "--arms", "a:-1",
        "--model-size", "rc_xs2",
        "--num-bins", "32",
        "--input-speed", "das_qt_rt18",
        "--no-fixed-level",
        "--max-lines", "60",
        "--value-mode", "next_piece",
        "--scaffold-opt-steps", "0",
    ]
    # das_qt_rt18 accepts --actor-fp16-trunk, 1-ply --dead-cand-max-per-tick, and full_2ply
    # online RL (sibling losses + --ply2-dead-max-per-tick); 1-ply --ply2-dead-max-per-tick,
    # 2-ply eval, non-zero scaffold under full_2ply, degenerate k1=1, and mismatched mode flags are rejected.
    for ok_extra in (
        ["--actor-fp16-trunk"],
        ["--dead-weight", "0.5", "--dead-batch", "4", "--dead-cand-max-per-tick", "4"],
        ["--search-mode", "full_2ply", "--sib-v7-weight", "1.0", "--diff-batch-dec", "2", "--rt18-sib-k-pad", "8"],
        ["--search-mode", "full_2ply", "--dead-weight", "0.5", "--dead-batch", "4", "--ply2-dead-max-per-tick", "4"],
    ):
        rma.validate_multi_args(rma.build_arg_parser().parse_args(base_argv + ok_extra))
    for extra in (
        ["--dead-weight", "0.5", "--dead-batch", "4", "--ply2-dead-max-per-tick", "4"],
        ["--search-mode", "full_2ply", "--eval-search-mode", "full_2ply"],
        ["--search-mode", "full_2ply", "--scaffold-opt-steps", "10"],
        ["--search-mode", "full_2ply", "--rt18-ply2-k1", "1"],
        ["--search-mode", "full_2ply", "--rt18-sib-k-pad", "8"],
        ["--search-mode", "full_2ply", "--ply2-top-k", "8"],
        ["--rt18-ply2-k1", "8"],
        ["--rt18-ply2-mode", "rt18"],
        ["--rt18-sib-k-pad", "8"],
    ):
        args = rma.build_arg_parser().parse_args(base_argv + extra)
        try:
            rma.validate_multi_args(args)
            raise AssertionError(f"Expected ValueError for {extra}")
        except ValueError:
            pass
    # Non-RT18 full_2ply rejects RT-18-specific flags.
    nnb_argv = [x if x != "das_qt_rt18" else "das_qt" for x in base_argv] + ["--search-mode", "full_2ply"]
    for extra in (["--rt18-ply2-k1", "8"], ["--rt18-ply2-mode", "rt18"], ["--rt18-sib-k-pad", "8"]):
        args = rma.build_arg_parser().parse_args(nnb_argv + extra)
        try:
            rma.validate_multi_args(args)
            raise AssertionError(f"Expected ValueError for non-RT18 {extra}")
        except ValueError:
            pass


def test_compute_search_v7_dead_and_train_step() -> None:
    lib = tp.load_env_lib()
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = tp.build_tabula_rasa_model(
        "rc_xs2", 230, 32, start_level=18, fixed_level=False, value_mode="next_piece",
        seam_max_teq=15.0, hl_v_min=-10.0, hl_v_max=60.0, use_das_globals=True, das_encoding="scalar1",
    ).to(device)
    # Construct near-full boards so ply-2 produces exact terminal dead leaves (term2==1, hit_cap2==0).
    r_high = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
    r_high[:, 3:] = np.uint16(0b1111111110)
    with tp.CppBatchEnv(
        lib, 4, 230, 50, seed_frac=0.0, seed=99, start_level=18, fixed_level=False, base_lines=0,
        input_speed="das_qt", stationary=False,
    ) as env:
        env.reset_from_boards(99, r_high, np.full(4, 20, dtype=np.int32), np.full(4, 18, dtype=np.int32),
                              np.full(4, 0, dtype=np.uint8), das=np.full(4, 15, dtype=np.uint8))
        tot = env.expand()
        assert tot > 0
        sib_out: dict[str, np.ndarray] = {}
        dead_out: dict[str, np.ndarray] = {}
        q2, _, n_trig, _ = tp.compute_search_q_values(
            env, tot, model, fe, 230, device, 128, False,
            score_unit=float(tp.score_unit_for_level(18)),
            value_mode="next_piece", search_mode="full_2ply", ply2_top_k=3,
            rem_horizon=230, sib_out=sib_out, collect_sib_v7=True,
            dead_out=dead_out, dead_max_collect=16,
        )
        assert n_trig > 0 and "v7" in sib_out and "v7_mask" in sib_out
        assert sib_out["v7"].shape == (n_trig, 3, 7)
        assert sib_out["v7_mask"].shape == (n_trig, 3)
        assert np.all(np.isfinite(q2)) and np.all(np.isfinite(sib_out["v7"]))
        # Verify dead non-cap ply-1 siblings carry exact 0.0 targets with mask == 1.0.
        dead_nc = (sib_out["term"] > 0.5) & (sib_out["v7_mask"] > 0.5)
        if np.any(dead_nc):
            assert np.all(sib_out["v7"][dead_nc] == 0.0)
        assert "rows" in dead_out and dead_out["rows"].shape[0] > 0

        # Verify dead_out with search_mode='1ply' raises ValueError.
        try:
            tp.compute_search_q_values(
                env, tot, model, fe, 230, device, 128, False,
                score_unit=float(tp.score_unit_for_level(18)),
                value_mode="next_piece", search_mode="1ply",
                rem_horizon=230, dead_out={}, dead_max_collect=4,
            )
            raise AssertionError("Expected ValueError for dead_out with search_mode='1ply'")
        except ValueError:
            pass

        # Verify every harvested ply-2 dead leaf genuinely has 0 legal moves across all 7 pieces.
        n_dead = int(dead_out["rows"].shape[0])
        for piece_id in range(tp.NUM_PIECES):
            with tp.CppBatchEnv(
                lib, n_dead, 230, 50, seed_frac=0.0, seed=100 + piece_id, start_level=18,
                fixed_level=False, base_lines=0, input_speed="das_qt", stationary=False,
            ) as check_env:
                check_env.reset_from_boards(
                    100 + piece_id,
                    dead_out["rows"],
                    dead_out["lines"],
                    dead_out["level"],
                    np.full(n_dead, piece_id, dtype=np.uint8),
                    das=dead_out["das"],
                )
                assert check_env.expand() == 0, f"dead_out board has legal move for piece {piece_id}"

        # Verify dead_out -> DeadLeafReplayBuffer.add_batch -> sample roundtrip.
        dead_buf = tp.DeadLeafReplayBuffer(capacity=64, store_das=True)
        assert dead_buf.add_batch(
            dead_out["rows"], dead_out["lines"], dead_out["level"], das=dead_out["das"]
        ) == n_dead
        dead_b = dead_buf.sample(min(4, n_dead), np.random.default_rng(7))

        # Train one step with Retrace + V2_diff + sib_v7 + sib_pdiff + dead_replay.
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        ret_b = (
            r_high, np.array([0, 1, 2, 3], dtype=np.uint8),
            np.full(4, 20, dtype=np.int32), np.full(4, 18, dtype=np.int32),
            np.array([1.0, 2.0, 0.0, 3.0], dtype=np.float32), np.full(4, 15, dtype=np.uint8),
        )
        extra: dict[str, float] = {"stale": 123.0}
        tot_l, ret_l, diff_l, anc_l = tp.train_step_v2diff(
            model, fe, opt, ret_b, 230, device, False, 1.0,
            sib_batch=sib_out, diff_weight=1.0, diff_delta=0.05,
            sib_v7_weight=1.0, sib_piece_diff_weight=1.0,
            dead_batch=dead_b, dead_weight=0.5, extra_losses_out=extra,
            rem_horizon=230,
        )
        assert "stale" not in extra
        assert anc_l == 0.0 and tot_l > 0.0 and ret_l > 0.0
        assert all(np.isfinite(v) for v in (tot_l, ret_l, diff_l, extra["sib_v7"], extra["sib_pdiff"], extra["dead"]))
        assert extra["sib_v7"] > 0.0 and extra["dead"] > 0.0

        # Verify missing key in dead_batch raises ValueError instead of KeyError.
        bad_dead = dict(dead_b)
        del bad_dead["mask"]
        try:
            tp.train_step_v2diff(
                model, fe, opt, ret_b, 230, device, False, 1.0,
                dead_batch=bad_dead, dead_weight=0.5, rem_horizon=230,
            )
            raise AssertionError("Expected ValueError missing dead_batch mask")
        except ValueError:
            pass


def test_run_multi_arm_online_2ply_v7_and_fp16_mps() -> None:
    if not torch.backends.mps.is_available():
        print("Skipping MPS smoke (MPS unavailable)")
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        init_ck = tmp / "init.pt"
        m = tp.build_tabula_rasa_model(
            "rc_xs2", 40, 32, start_level=18, fixed_level=False, base_lines=0,
            value_mode="next_piece", seam_max_teq=0.0, stationary=False,
            hl_v_min=-5.0, hl_v_max=20.0, use_das_globals=True, das_encoding="scalar1",
        )
        torch.save(
            {
                "state_dict": m.state_dict(), "ema_state_dict": m.state_dict(),
                "model_size": "rc_xs2", "max_lines": 40, "rem_horizon": 40, "num_bins": 32,
                "start_level": 18, "fixed_level": False, "base_lines": 0, "stationary": False,
                "seam_max_teq": 0.0, "value_mode": "next_piece", "v_min": -5.0, "v_max": 20.0,
                "global_dim": tp.DAS_SCALAR_GLOBAL_DIM, "use_das_globals": True, "input_speed": "das_qt", "opt_steps": 0,
            },
            init_ck,
        )
        cmd = [
            sys.executable, str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--suite-name", "smoke_online_2ply_v7",
            "--out-dir", str(tmp),
            "--arms", "free:-1",
            "--init-ckpts", f"free:{init_ck}",
            "--model-size", "rc_xs2",
            "--value-mode", "next_piece",
            "--search-mode", "full_2ply",
            "--eval-search-mode", "1ply",
            "--final-eval-search-mode", "1ply",
            "--skip-final-shootout",
            "--input-speed", "das_qt",
            "--no-fixed-level",
            "--das-encoding", "scalar1",
            "--start-level", "18",
            "--max-lines", "40",
            "--hl-v-min", "-5.0",
            "--hl-v-max", "20.0",
            "--num-bins", "32",
            "--num-games", "8",
            "--max-pieces", "60",
            "--burst-game-frac", "0.5",
            "--eval-games", "4",
            "--eval-every-opt", "2",
            "--scaffold-opt-steps", "0",
            "--max-opt-steps", "2",
            "--min-replay", "16",
            "--ema-flush-min", "32",
            "--batch-size", "16",
            "--ply2-top-k", "3",
            "--diff-weight", "1.0",
            "--sib-v7-weight", "1.0",
            "--sib-piece-diff-weight", "1.0",
            "--diff-batch-dec", "2",
            "--sib-replay-capacity", "64",
            "--ply2-dead-max-per-tick", "16",
            "--dead-cand-max-per-tick", "4",
            "--dead-replay-capacity", "64",
            "--dead-batch", "4",
            "--dead-weight", "0.5",
            "--actor-fp16-trunk",
            "--overwrite",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"run_multi_arm failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        cfg = json.loads((tmp / "smoke_online_2ply_v7" / "free" / "config.json").read_text())
        assert cfg["actor_fp16_trunk"] is True
        assert cfg["sib_v7_weight"] == 1.0 and cfg["sib_piece_diff_weight"] == 1.0
        assert cfg["dead_weight"] == 0.5 and cfg["ply2_dead_max_per_tick"] == 16
        rows = [json.loads(line) for line in (tmp / "smoke_online_2ply_v7" / "free" / "metrics.jsonl").read_text().splitlines() if line.strip()]
        last = rows[-1]
        assert last["sib_replay_size"] > 0 and last["dead_replay_size"] > 0
        assert last["mean_sib_v7_loss"] > 0.0 and last["mean_dead_loss"] > 0.0
        assert "mean_sib_pdiff_loss" in last and np.isfinite(last["mean_sib_pdiff_loss"]) and last["mean_sib_pdiff_loss"] >= 0.0
        assert "ply2_dead_added" in last and last["ply2_dead_added"] >= 0


if __name__ == "__main__":
    test_reduce_2ply_v7_exact_parity()
    test_dead_and_sib_v7_buffers()
    test_piece_diff_loss_numeric_and_masking()
    test_pack_siblings_v7_mask_padding_and_cap()
    test_validation_guards()
    test_compute_search_v7_dead_and_train_step()
    test_run_multi_arm_online_2ply_v7_and_fp16_mps()
    print("test_online_2ply_v7 PASSED")
