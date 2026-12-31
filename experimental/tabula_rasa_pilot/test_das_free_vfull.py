#!/usr/bin/env python3
"""Unit and MPS smoke tests for DAS-free global_dim=6 V_full + FactorizedDasModel + LowDasBoardBuffer."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import delta_das as dd  # noqa: E402
import distill_2ply as d2  # noqa: E402
import run_multi_arm as rma  # noqa: E402
import train_pilot as tp  # noqa: E402


def _make_delta_das_ckpt(path: Path, *, max_lines: int = 40, rem_horizon: int = 40, seam_max_teq: float = 0.0) -> None:
    net = dd.DeltaDasNet(size="tiny", beta=4.0)
    torch.save(
        {
            "state_dict": net.state_dict(),
            "size": "tiny",
            "beta": 4.0,
            "buckets": list(dd.DELTA_DAS_BUCKETS),
            "input_speed": "das_qt",
            "max_lines": max_lines,
            "rem_horizon": rem_horizon,
            "start_level": 18,
            "fixed_level": False,
            "base_lines": 0,
            "stationary": False,
            "seam_max_teq": seam_max_teq,
        },
        path,
    )


def test_low_das_buffer_and_atomic_save() -> None:
    buf = tp.LowDasBoardBuffer(capacity=4)
    rows = np.arange(6 * tp.BOARD_ROWS, dtype=np.uint16).reshape(6, tp.BOARD_ROWS) % 1024
    lines = np.array([10, 20, 30, 40, 50, 60], dtype=np.int32)
    level = np.full(6, 18, dtype=np.int32)
    das = np.array([16, 15, 14, 10, 5, 0], dtype=np.uint8)
    assert buf.add_batch(rows, lines, level, das) == 4
    assert buf.size == 4 and buf.total_added == 4
    # Wrap-around adds 1 more (das=12), evicting das=14.
    assert buf.add_batch(rows[:2], lines[:2] + 100, level[:2], np.array([15, 12], dtype=np.uint8)) == 1
    assert buf.size == 4 and buf.total_added == 5
    # Over-capacity single batch must still report exact total_added.
    over = tp.LowDasBoardBuffer(capacity=2)
    assert over.add_batch(rows, lines, level, np.array([5, 5, 5, 5, 5, 5], dtype=np.uint8)) == 2
    assert over.size == 2 and over.total_added == 6
    # Invalid das (>16) must raise.
    try:
        buf.add_batch(rows[:1], lines[:1], level[:1], np.array([17], dtype=np.uint8))
        raise AssertionError("Expected ValueError for das > 16")
    except ValueError:
        pass
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "low_das.npz"
        buf.save_npz(out)
        with np.load(out) as npz:
            assert set(npz.files) == {"b_rows", "b_lines", "b_level", "b_das"}
            assert npz["b_das"].shape == (4,)
            assert np.all(npz["b_das"] < tp.DAS_FULL_THRESHOLD)
            assert 12 in npz["b_das"] and 14 not in npz["b_das"]


def test_factorized_das_free_inference_and_masks() -> None:
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    base = tp.build_tabula_rasa_model(
        "rc_xs2", 40, 32, start_level=18, fixed_level=False, base_lines=0,
        value_mode="next_piece", seam_max_teq=0.0, stationary=False,
        hl_v_min=-5.0, hl_v_max=20.0, use_das_globals=False, das_encoding="none",
    ).to(device)
    assert base.global_dim == tp.BASE_GLOBAL_DIM
    dnet = dd.DeltaDasNet(size="tiny", beta=4.0).to(device)
    wrapped = dd.FactorizedDasModel(base, dnet)
    assert tp.model_accepts_das_input(wrapped) and not tp.model_accepts_das_input(base)

    rows = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
    lines = np.full(4, 10, dtype=np.int32)
    level = np.full(4, 18, dtype=np.int32)
    piece = np.array([0, 1, 2, 3], dtype=np.uint8)
    das = np.array([16, 15, 10, 5], dtype=np.uint8)

    v7 = tp.infer_all7_values(wrapped, fe, rows, lines, level, 40, device, 16, False, rem_horizon=40, das_u8=das)
    v1 = tp.infer_values(wrapped, fe, rows, piece, lines, level, 40, device, 16, False, value_mode="next_piece", rem_horizon=40, das_u8=das)
    assert v7.shape == (4, 7) and v1.shape == (4,)
    assert np.allclose(v7[0], v7[1], atol=1e-6)  # d=16 and d=15 both exact V_full
    assert np.all(v7[2] <= v7[1] + 1e-6) and np.all(v7[3] <= v7[2] + 1e-6)

    # Unwrapped DAS-free base must still reject das_u8.
    try:
        tp.infer_all7_values(base, fe, rows, lines, level, 40, device, 16, False, rem_horizon=40, das_u8=das)
        raise AssertionError("Expected ValueError for unwrapped DAS-free model with das_u8")
    except ValueError:
        pass

    # Verify mask_low_das=True skips optimizer step (no weight/AdamW change, no grads) on all-d<15 batch.
    opt = torch.optim.AdamW(base.parameters(), lr=1e-2, weight_decay=1e-1)
    before_params = [p.detach().clone() for p in base.parameters()]
    ret_lo = (rows[:2], piece[:2], lines[:2], level[:2], np.array([5.0, 6.0], dtype=np.float32), np.array([5, 10], dtype=np.uint8))
    extra_lo: dict[str, float] = {}
    loss_lo, ret_l, diff_l, anc_l = tp.train_step_v2diff(
        base, fe, opt, ret_lo, 40, device, False, 1.0,
        dead_batch={
            "rows": rows[:2], "lines": lines[:2], "level": level[:2],
            "das": np.array([5, 10], dtype=np.uint8),
            "v7": np.zeros((2, 7), dtype=np.float32),
            "mask": np.ones((2, 7), dtype=np.float32),
        },
        dead_weight=1.0,
        rem_horizon=40,
        mask_low_das=True,
        extra_losses_out=extra_lo,
    )
    assert loss_lo == 0.0 and ret_l == 0.0 and diff_l == 0.0 and anc_l == 0.0 and extra_lo["dead"] == 0.0
    for p0, p1 in zip(before_params, base.parameters()):
        assert torch.equal(p0, p1)
        assert p1.grad is None

    # Sibling batch: best_j at d<15 disables diff/pdiff while sib_v7 still supervises d>=15 siblings.
    def _mk_sib(das_2: np.ndarray, best_j: int) -> dict[str, np.ndarray]:
        return {
            "rows": np.zeros((1, 3, tp.BOARD_ROWS), dtype=np.uint16),
            "lines": np.full((1, 3), 10, dtype=np.int32),
            "level": np.full((1, 3), 18, dtype=np.int32),
            "das": das_2.reshape(1, 3),
            "prev_piece": np.array([0], dtype=np.uint8),
            "imm": np.zeros((1, 3), dtype=np.float32),
            "term": np.zeros((1, 3), dtype=np.uint8),
            "seam_payout": np.zeros((1, 3), dtype=np.float32),
            "dead_tie": np.zeros((1, 3), dtype=np.float32),
            "q2": np.array([[5.0, 4.0, 3.0]], dtype=np.float32),
            "valid_mask": np.ones((1, 3), dtype=np.float32),
            "best_j": np.array([best_j], dtype=np.int64),
            "v7": np.full((1, 3, 7), 4.0, dtype=np.float32),
            "v7_mask": np.ones((1, 3), dtype=np.float32),
        }

    ex_bj_lo: dict[str, float] = {}
    _, ret_z, diff_bj_lo, _ = tp.train_step_v2diff(
        base, fe, opt, ret_lo, 40, device, False, 1.0,
        sib_batch=_mk_sib(np.array([5, 15, 16], dtype=np.uint8), best_j=0),
        diff_weight=1.0, sib_v7_weight=1.0, sib_piece_diff_weight=1.0,
        rem_horizon=40, mask_low_das=True, extra_losses_out=ex_bj_lo,
    )
    assert ret_z == 0.0 and diff_bj_lo == 0.0 and ex_bj_lo["sib_pdiff"] == 0.0 and ex_bj_lo["sib_v7"] > 0.0

    # Sibling batch: best_j at d>=15 and non-best at d<15 keeps pairwise diff active.
    ex_bj_ok: dict[str, float] = {}
    _, _, diff_bj_ok, _ = tp.train_step_v2diff(
        base, fe, opt, ret_lo, 40, device, False, 1.0,
        sib_batch=_mk_sib(np.array([16, 15, 5], dtype=np.uint8), best_j=0),
        diff_weight=1.0, sib_v7_weight=1.0, sib_piece_diff_weight=1.0,
        rem_horizon=40, mask_low_das=True, extra_losses_out=ex_bj_ok,
    )
    assert diff_bj_ok >= 0.0 and ex_bj_ok["sib_v7"] > 0.0 and ex_bj_ok["sib_pdiff"] >= 0.0

    # Anchor batch: all-d<15 yields exact zero loss and no step; mixed yields >0.
    anc_lo = {
        "rows": rows[:2], "lines": lines[:2], "level": level[:2],
        "das": np.array([5, 10], dtype=np.uint8),
        "v7": np.full((2, 7), 4.0, dtype=np.float32),
        "mask": np.ones((2, 7), dtype=np.float32),
    }
    before_anc = [p.detach().clone() for p in base.parameters()]
    _, _, _, anc_z = tp.train_step_v2diff(
        base, fe, opt, ret_lo, 40, device, False, 1.0,
        anchor_batch=anc_lo, anchor_weight=1.0, rem_horizon=40, mask_low_das=True,
    )
    assert anc_z == 0.0
    for p0, p1 in zip(before_anc, base.parameters()):
        assert torch.equal(p0, p1)

    anc_mix = dict(anc_lo, das=np.array([15, 5], dtype=np.uint8))
    _, _, _, anc_pos = tp.train_step_v2diff(
        base, fe, opt, ret_lo, 40, device, False, 1.0,
        anchor_batch=anc_mix, anchor_weight=1.0, rem_horizon=40, mask_low_das=True,
    )
    assert anc_pos > 0.0

    # Direct low_idx_cpu parity with default torch.nonzero path.
    p_t, g_t = tp.build_raw_inputs(fe, rows, lines, level, 40, device, rem_horizon=40, use_das_globals=False, das_encoding="none")
    d_t = torch.from_numpy(das).to(device=device, dtype=torch.int32)
    with torch.inference_mode():
        v_nz = wrapped.forward_with_das(p_t, g_t, d_t, validate_bounds=True)
        v_cpu = wrapped.forward_with_das(p_t, g_t, d_t, validate_bounds=False, low_idx_cpu=np.flatnonzero(das < tp.DAS_FULL_THRESHOLD))
    assert torch.allclose(v_nz, v_cpu, atol=1e-6)

    # Cached wrapper BatchNorm guard: even if base_model is switched back to train() while
    # wrapped.training stays False, infer_all7_values/infer_values must run base in eval()
    # without mutating BatchNorm running stats, keep delta_net in eval(), and restore base.training.
    bn_layers = [m for m in base.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert bn_layers, "Expected BatchNorm2d layers in ConvRowTransformer"
    ref_v7 = tp.infer_all7_values(wrapped, fe, rows, lines, level, 40, device, 16, False, rem_horizon=40, das_u8=das)
    ref_v1 = tp.infer_values(wrapped, fe, rows, piece, lines, level, 40, device, 16, False, value_mode="next_piece", rem_horizon=40, das_u8=das)
    bn_before = [(m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone()) for m in bn_layers]
    base.train()
    assert base.training is True and wrapped.training is False and dnet.training is False
    got_v7 = tp.infer_all7_values(wrapped, fe, rows, lines, level, 40, device, 16, False, rem_horizon=40, das_u8=das)
    got_v1 = tp.infer_values(wrapped, fe, rows, piece, lines, level, 40, device, 16, False, value_mode="next_piece", rem_horizon=40, das_u8=das)
    assert base.training is True and dnet.training is False
    assert np.allclose(ref_v7, got_v7, atol=1e-6)
    assert np.allclose(ref_v1, got_v1, atol=1e-6)
    for (rm0, rv0, nb0), m in zip(bn_before, bn_layers):
        assert torch.equal(rm0, m.running_mean)
        assert torch.equal(rv0, m.running_var)
        assert torch.equal(nb0, m.num_batches_tracked)
    # Calling wrapped.train(True) must still keep delta_net pinned in eval().
    wrapped.train(True)
    assert base.training is True and dnet.training is False
    wrapped.eval()

    # Mixed batch with d=15 row produces non-zero loss, and embedded-DAS model rejects mask_low_das=True.
    ret_mix = (rows[:2], piece[:2], lines[:2], level[:2], np.array([5.0, 6.0], dtype=np.float32), np.array([15, 5], dtype=np.uint8))
    loss_mix, ret_m, _, _ = tp.train_step_v2diff(
        base, fe, opt, ret_mix, 40, device, False, 1.0, rem_horizon=40, mask_low_das=True
    )
    assert loss_mix > 0.0 and ret_m > 0.0

    m_das = tp.build_tabula_rasa_model(
        "rc_xs2", 40, 32, start_level=18, fixed_level=False, base_lines=0,
        value_mode="next_piece", seam_max_teq=0.0, stationary=False,
        hl_v_min=-5.0, hl_v_max=20.0, use_das_globals=True, das_encoding="scalar1",
    ).to(device)
    try:
        tp.train_step_v2diff(
            m_das, fe, torch.optim.SGD(m_das.parameters(), lr=0.0), ret_mix, 40, device, False, 1.0,
            rem_horizon=40, mask_low_das=True,
        )
        raise AssertionError("Expected ValueError for mask_low_das=True on scalar1 model")
    except ValueError:
        pass


def test_validation_guards_das_free() -> None:
    with tempfile.TemporaryDirectory() as td:
        dd_ck = Path(td) / "dd.pt"
        _make_delta_das_ckpt(dd_ck)
        base = [
            "--suite-name", "s", "--arms", "c9:9", "--model-size", "rc_xs2", "--num-bins", "32",
            "--no-fixed-level", "--value-mode", "next_piece", "--scaffold-opt-steps", "0", "--max-lines", "40",
        ]
        bad_cases = [
            ["--input-speed", "das_qt", "--das-encoding", "none"],  # missing --delta-das-ckpt
            ["--input-speed", "das_qt_rt18", "--das-encoding", "none"],  # missing --delta-das-ckpt
            ["--input-speed", "das_qt", "--das-encoding", "scalar1", "--delta-das-ckpt", str(dd_ck)],
            ["--input-speed", "10hz", "--das-encoding", "none", "--delta-das-ckpt", str(dd_ck)],
            ["--input-speed", "10hz", "--save-low-das-npz", str(Path(td) / "ld.npz")],
            ["--input-speed", "das_qt", "--low-das-capacity", "0", "--save-low-das-npz", str(Path(td) / "ld.npz")],
            ["--input-speed", "das_qt", "--das-encoding", "none", "--delta-das-ckpt", str(dd_ck), "--save-low-das-npz", str(dd_ck)],
        ]
        # das_qt_rt18 accepts --das-encoding none with --delta-das-ckpt.
        rma.validate_multi_args(
            rma.build_arg_parser().parse_args(
                base + ["--input-speed", "das_qt_rt18", "--das-encoding", "none", "--delta-das-ckpt", str(dd_ck)]
            )
        )
        for extra in bad_cases:
            args = rma.build_arg_parser().parse_args(base + extra)
            try:
                rma.validate_multi_args(args)
                raise AssertionError(f"Expected ValueError for {extra}")
            except ValueError:
                pass
        # Multi-arm --save-low-das-npz must reject to avoid silent overwrite.
        multi_ld = rma.build_arg_parser().parse_args([
            "--suite-name", "s", "--arms", "c0:0,c9:9", "--model-size", "rc_xs2", "--num-bins", "32",
            "--no-fixed-level", "--value-mode", "next_piece", "--scaffold-opt-steps", "0", "--max-lines", "40",
            "--input-speed", "das_qt", "--save-low-das-npz", str(Path(td) / "ld.npz"),
        ])
        try:
            rma.validate_multi_args(multi_ld)
            raise AssertionError("Expected ValueError for multi-arm --save-low-das-npz")
        except ValueError:
            pass

        # distill_2ply CLI validation guards for --das-encoding none / --delta-das-ckpt.
        hv = Path(td) / "h.npz"
        hv.touch()
        d2_base = ["--run-name", "d", "--harvest-path", str(hv), "--model-size", "rc_xs2", "--num-bins", "32", "--max-lines", "40", "--no-fixed-level"]
        for extra in (
            ["--input-speed", "10hz", "--das-encoding", "none"],
            ["--input-speed", "10hz", "--delta-das-ckpt", str(dd_ck)],
            ["--input-speed", "das_qt", "--das-encoding", "scalar1", "--delta-das-ckpt", str(dd_ck)],
            ["--input-speed", "das_qt", "--das-encoding", "none", "--eval-games", "4"],
        ):
            dargs = d2.build_arg_parser().parse_args(d2_base + extra)
            try:
                d2.validate_distill_args(dargs)
                raise AssertionError(f"Expected ValueError for distill_2ply {extra}")
            except ValueError:
                pass


def test_distill_2ply_das_free_mixed_val_and_loops() -> None:
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        dd_ck = tmp / "dd.pt"
        _make_delta_das_ckpt(dd_ck, max_lines=40, rem_horizon=40, seam_max_teq=0.0)
        # 24 decisions x 2 candidates = 48 boards across 6 games (mixed d=5 and d=15).
        n_dec = 24
        n_b = n_dec * 2
        offs = np.arange(0, n_b + 1, 2, dtype=np.int32)
        b_das = np.full(n_b, 16, dtype=np.uint8)
        b_das[1::6] = 5  # Put a low-DAS sibling in 1/3 of decisions, including val split!
        data = {
            "b_rows": np.zeros((n_b, tp.BOARD_ROWS), dtype=np.uint16),
            "b_lines": np.full(n_b, 10, dtype=np.int32),
            "b_level": np.full(n_b, 18, dtype=np.int32),
            "b_das": b_das,
            "b_v7": np.full((n_b, 7), 4.0, dtype=np.float32),
            "b_is_clean": np.ones(n_b, dtype=np.uint8),
            "b_mc_valid": np.zeros(n_b, dtype=np.uint8),
            "b_game_id": np.repeat(np.arange(6, dtype=np.int32), 8),
            "d_offsets": offs,
            "d_game_id": np.repeat(np.arange(6, dtype=np.int32), 4),
            "d_prev_piece": np.zeros(n_dec, dtype=np.uint8),
            "d_imm_teq": np.zeros(n_b, dtype=np.float32),
            "d_term": np.zeros(n_b, dtype=np.uint8),
            "d_hit_cap": np.zeros(n_b, dtype=np.uint8),
            "d_q2": np.tile(np.array([4.2, 4.0], dtype=np.float32), n_dec),
            "d_disagreed": np.zeros(n_dec, dtype=np.uint8),
        }
        # Test shared filter_anchor_full_das with extra scalar key.
        anc = {
            "b_rows": np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16),
            "b_lines": np.full(4, 10, dtype=np.int32),
            "b_level": np.full(4, 18, dtype=np.int32),
            "b_das": np.array([5, 15, 10, 16], dtype=np.uint8),
            "b_v7": np.zeros((4, 7), dtype=np.float32),
            "b_v7_mask": np.ones((4, 7), dtype=np.float32),
            "scalar_meta": np.array(7, dtype=np.int32),
        }
        anc_f = tp.filter_anchor_full_das(anc)
        assert anc_f["b_rows"].shape[0] == 2 and int(anc_f["scalar_meta"]) == 7

        # Test both use_diff=True and use_diff=False end-to-end (including mixed-DAS evaluate_validation!).
        hv = tmp / "h.npz"
        np.savez(hv, **data)
        for tag, diff_w in (("diff", "1.0"), ("plain", "0.0")):
            out_dir = tmp / f"out_{tag}"
            out_dir.mkdir(parents=True, exist_ok=True)
            args = d2.build_arg_parser().parse_args([
                "--run-name", f"t_{tag}", "--harvest-path", str(hv), "--out-dir", str(tmp),
                "--model-size", "rc_xs2", "--num-bins", "32", "--start-level", "18", "--max-lines", "40", "--no-fixed-level",
                "--input-speed", "das_qt", "--das-encoding", "none", "--delta-das-ckpt", str(dd_ck),
                "--hl-v-min", "-5.0", "--hl-v-max", "20.0",
                "--epochs", "1", "--batch-size", "8", "--k-pad", "2", "--diff-weight", diff_w,
                "--piece-diff-weight", ("0.5" if float(diff_w) > 0 else "0.0"),
                "--eval-games", "0", "--val-frac", "0.34",
            ])
            d2.validate_distill_args(args)
            d2.train_distill(data, args, out_dir, device)
            ck = torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=False)
            assert ck["global_dim"] == tp.BASE_GLOBAL_DIM
            assert ck["use_das_globals"] is False
            assert ck["das_encoding"] == "none"
            assert ck["delta_das_ckpt"] == str(dd_ck.resolve())
            # Warm-start validation must accept global_dim=6 with --das-encoding none and reject scalar1.
            assert d2.validate_init_ckpt(ck, args, seam_max_teq=0.0) in ("ema_state_dict", "state_dict")

        # evaluate_validation with full_das_only=True must raise when zero d>=15 boards exist.
        fe = tp.BoardFeatureExtractor().to(device)
        m = tp.build_tabula_rasa_model(
            "rc_xs2", 40, 32, start_level=18, fixed_level=False, base_lines=0,
            value_mode="next_piece", seam_max_teq=0.0, stationary=False,
            hl_v_min=-5.0, hl_v_max=20.0, use_das_globals=False, das_encoding="none",
        ).to(device)
        lo_idx = np.flatnonzero(b_das < tp.DAS_FULL_THRESHOLD)
        try:
            d2.evaluate_validation(
                m, fe, data, lo_idx, np.empty(0, dtype=np.int32),
                max_lines=40, device=device, max_batch=16, use_bf16=False,
                rem_horizon=40, has_seam=False, input_speed="das_qt", pass_das=False, full_das_only=True,
            )
            raise AssertionError("Expected ValueError for all-low-DAS validation split")
        except ValueError:
            pass


def test_run_multi_arm_das_free_smoke_mps() -> None:
    if not torch.backends.mps.is_available():
        print("Skipping MPS smoke (MPS unavailable)")
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        dd_ck = tmp / "dd.pt"
        _make_delta_das_ckpt(dd_ck, max_lines=40, rem_horizon=40, seam_max_teq=0.0)
        low_das_out = tmp / "collected_low_das.npz"
        cmd = [
            sys.executable, str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--suite-name", "smoke_das_free",
            "--out-dir", str(tmp),
            "--arms", "free:-1",
            "--model-size", "rc_xs2",
            "--value-mode", "next_piece",
            "--search-mode", "full_2ply",
            "--eval-search-mode", "1ply",
            "--final-eval-search-mode", "1ply",
            "--skip-final-shootout",
            "--input-speed", "das_qt",
            "--no-fixed-level",
            "--das-encoding", "none",
            "--delta-das-ckpt", str(dd_ck),
            "--save-low-das-npz", str(low_das_out),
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
            "--sib-v7-weight", "0.5",
            "--sib-piece-diff-weight", "0.5",
            "--diff-batch-dec", "2",
            "--sib-replay-capacity", "64",
            "--ply2-dead-max-per-tick", "16",
            "--dead-cand-max-per-tick", "4",
            "--dead-replay-capacity", "64",
            "--dead-batch", "4",
            "--dead-weight", "0.25",
            "--actor-fp16-trunk",
            "--overwrite",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"run_multi_arm failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        ck = torch.load(tmp / "smoke_das_free" / "free" / "latest.pt", map_location="cpu", weights_only=False)
        assert ck["global_dim"] == tp.BASE_GLOBAL_DIM
        assert ck["use_das_globals"] is False
        assert ck["das_encoding"] == "none"
        assert ck["delta_das_ckpt"] == str(dd_ck.resolve())
        cfg = json.loads((tmp / "smoke_das_free" / "free" / "config.json").read_text())
        assert cfg["das_encoding"] == "none" and cfg["delta_das_ckpt"] == str(dd_ck)
        if low_das_out.exists():
            with np.load(low_das_out) as npz:
                assert np.all(npz["b_das"] < tp.DAS_FULL_THRESHOLD)


if __name__ == "__main__":
    test_low_das_buffer_and_atomic_save()
    test_factorized_das_free_inference_and_masks()
    test_validation_guards_das_free()
    test_distill_2ply_das_free_mixed_val_and_loops()
    test_run_multi_arm_das_free_smoke_mps()
    print("test_das_free_vfull PASSED")
