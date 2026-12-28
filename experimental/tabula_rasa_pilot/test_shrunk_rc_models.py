#!/usr/bin/env python3
"""Unit tests for shrunk Metal-aligned Row+Col models (rc_xs3, rc_xs2, rc_pico) & fp16 trunk mode."""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import distill_2ply as d2  # noqa: E402
import train_pilot as tp  # noqa: E402


def test_shrunk_model_builds_and_param_counts() -> None:
    expected = [
        ("rc_xs3", 256, 290_000, 325_000, 3, 64, 4, 16, 16, 16, 64),
        ("rc_xs2", 256, 255_000, 290_000, 2, 64, 4, 16, 16, 16, 64),
        ("rc_pico", 128, 105_000, 120_000, 2, 32, 2, 16, 16, 16, 48),
        ("rc_pico", 256, 150_000, 175_000, 2, 32, 2, 16, 16, 16, 48),
    ]
    fe = tp.BoardFeatureExtractor()
    rows = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
    lines = np.array([0, 65, 130, 210], dtype=np.int32)
    levels = np.array([18, 18, 19, 27], dtype=np.int32)
    inp = tp.build_raw_inputs(fe, rows, lines, levels, 230, torch.device("cpu"))

    for sz, bins, lo, hi, n_l, d_m, nh, stem_c, mid_c, rd, fc_d in expected:
        m = tp.build_tabula_rasa_model(
            sz, max_lines=230, num_bins=bins, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
        )
        n_params = tp.count_params(m)
        assert lo <= n_params <= hi, f"{sz}({bins}b) params={n_params} outside [{lo}, {hi}]"
        assert m.use_col_tokens is True
        assert m.num_layers == n_l
        assert m.d_model == d_m
        assert m.nhead == nh
        assert m.stem_channels == stem_c
        assert m.mid_channels == mid_c
        assert m.row_down_dim == rd
        assert m.fc_dim == fc_d
        assert m.row_pos.shape == (1, 31, d_m)

        out, logits = m.forward_with_logits(inp)
        assert out.shape == (4, 7)
        assert logits.shape == (4, 7, bins)
        assert torch.isfinite(out).all() and torch.isfinite(logits).all()

        loss = out.sum()
        loss.backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad in {sz}.{name}"

    for kw in ({"mid_channels": 0}, {"row_down_dim": 0}, {"fc_dim": -4}):
        try:
            tp.ConvRowTransformer(**kw)
            raise AssertionError(f"Expected ValueError for {kw}")
        except ValueError:
            pass


def test_rc_m_backwards_compat_and_fp16_contract() -> None:
    m_base = tp.build_tabula_rasa_model(
        "rc_m", max_lines=230, num_bins=256, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
    )
    assert m_base.mid_channels == 24
    assert m_base.row_down_dim == 32
    assert m_base.fc_dim == 128
    assert tp.count_params(m_base) == 1_077_784

    # CPU guard on enable_fp16_trunk_inference
    try:
        m_base.enable_fp16_trunk_inference()
        raise AssertionError("Expected ValueError on CPU enable_fp16_trunk_inference")
    except ValueError:
        pass

    if not torch.backends.mps.is_available():
        return

    device = torch.device("mps")
    fe = tp.BoardFeatureExtractor().to(device)
    rng = np.random.default_rng(77)
    rows = rng.integers(0, 1023, size=(128, tp.BOARD_ROWS), dtype=np.uint16)
    lines = rng.integers(0, 229, size=(128,), dtype=np.int32)
    levels = np.where(lines < 130, 18, 19 + (lines - 130) // 10).astype(np.int32)
    piece = rng.integers(0, 7, size=(128,), dtype=np.uint8)

    # Synthetic contract test (independent of local checkpoints) across shrunk sizes
    for sz, bins in (("rc_xs3", 256), ("rc_xs2", 256), ("rc_pico", 128)):
        torch.manual_seed(1234)
        m32 = tp.build_tabula_rasa_model(
            sz, max_lines=230, num_bins=bins, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
        ).to(device)
        with torch.no_grad():
            m32.head.base_logits.weight.normal_(0.0, 0.25)
            m32.head.delta_logits.weight.normal_(0.0, 0.1)
            # Non-trivial BN running stats to verify exact Conv+BN fp32 folding
            m32.stem[1].running_mean.normal_(0.0, 0.2)
            m32.stem[1].running_var.uniform_(0.2, 2.0)
            m32.stem[4].running_mean.normal_(0.0, 0.2)
            m32.stem[4].running_var.uniform_(0.2, 2.0)
        m32.eval()

        m16 = copy.deepcopy(m32)
        head_edges_before = m16.head.edges.detach().cpu().clone()
        head_bw_before = m16.head.base_logits.weight.detach().cpu().clone()
        m16.enable_fp16_trunk_inference()
        # Idempotence on second call
        m16.enable_fp16_trunk_inference()

        # Stem Conv+BN folded to 4-layer Sequential(Conv2d, SiLU, Conv2d, SiLU) in fp16; head untouched fp32
        assert len(m16.stem) == 4
        assert isinstance(m16.stem[0], torch.nn.Conv2d) and m16.stem[0].bias is not None
        assert m16.stem[0].weight.dtype == torch.float16
        assert m16.row_pos.dtype == torch.float16
        assert m16.head.base_logits.weight.dtype == torch.float32
        assert m16.head.edges.dtype == torch.float32
        assert torch.equal(m16.head.edges.detach().cpu(), head_edges_before)
        assert torch.equal(m16.head.base_logits.weight.detach().cpu(), head_bw_before)

        # copy.deepcopy preserves fp16_trunk_mode and outputs
        m16_cp = copy.deepcopy(m16)
        assert m16_cp.fp16_trunk_mode is True

        # Cannot switch back to train mode
        try:
            m16.train(True)
            raise AssertionError("Expected RuntimeError when calling train(True) on fp16_trunk_mode model")
        except RuntimeError:
            pass

        # Parity on infer_all7_values, infer_values (next_piece), and forward_with_logits
        v32 = tp.infer_all7_values(m32, fe, rows, lines, levels, 230, device, 256, use_bf16=False)
        v16 = tp.infer_all7_values(m16, fe, rows, lines, levels, 230, device, 256, use_bf16=False)
        v16_cp = tp.infer_all7_values(m16_cp, fe, rows, lines, levels, 230, device, 256, use_bf16=False)
        assert np.array_equal(v16, v16_cp)
        max_diff = float(np.max(np.abs(v32 - v16)))
        assert max_diff < 5e-3, f"{sz} fp16_trunk all7 max_diff={max_diff:.6f}"

        ev32 = tp.infer_values(m32, fe, rows, piece, lines, levels, 230, device, 256, use_bf16=False, value_mode="next_piece")
        ev16 = tp.infer_values(m16, fe, rows, piece, lines, levels, 230, device, 256, use_bf16=False, value_mode="next_piece")
        assert float(np.max(np.abs(ev32 - ev16))) < 5e-3

        with torch.inference_mode():
            inp = tp.build_raw_inputs(fe, rows[:16], lines[:16], levels[:16], 230, device)
            o32, l32 = m32.forward_with_logits(inp)
            o16, l16 = m16.forward_with_logits(inp)
            assert l16.dtype == torch.float32 and o16.dtype == torch.float32
            assert float((o32 - o16).abs().max().item()) < 5e-3

        # Mutually exclusive use_bf16=True + fp16_trunk_mode guards
        for fn in (
            lambda: tp.infer_all7_values(m16, fe, rows, lines, levels, 230, device, 256, use_bf16=True),
            lambda: tp.infer_values(m16, fe, rows, piece, lines, levels, 230, device, 256, use_bf16=True, value_mode="next_piece"),
        ):
            try:
                fn()
                raise AssertionError("Expected ValueError for use_bf16=True with fp16_trunk_mode")
            except ValueError:
                pass

    # Atomic overflow guard: failed enable_fp16_trunk_inference must leave original weights & mode intact
    m_ov = tp.build_tabula_rasa_model(
        "rc_pico", max_lines=230, num_bins=128, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
    ).to(device)
    with torch.no_grad():
        m_ov.row_proj.weight.fill_(1.0e5)
    try:
        m_ov.enable_fp16_trunk_inference()
        raise AssertionError("Expected ValueError for fp16 weight overflow")
    except ValueError:
        pass
    assert m_ov.fp16_trunk_mode is False
    assert m_ov.stem[0].weight.dtype == torch.float32
    assert len(m_ov.stem) == 6
    assert m_ov.row_proj.weight.requires_grad is True

    # export_conv_row_tx_srspn001 rejects fp16_trunk_mode even for non-col-token models
    from models import export_conv_row_tx_srspn001
    m_exp = tp.ConvRowTransformer(in_channels=3, stem_channels=16, mid_channels=16, d_model=32, nhead=2, ffn_dim=64, num_layers=1, global_dim=5, use_col_tokens=False).to(device)
    m_exp.enable_fp16_trunk_inference()
    try:
        export_conv_row_tx_srspn001(m_exp, "/tmp/unused_should_fail.bin", finite_horizon=True, das_k2=False)
        raise AssertionError("Expected ValueError exporting fp16_trunk_mode model")
    except ValueError:
        pass

    # Real u230_ei2 champion backwards-compatibility + tight fp16 parity check (if present locally)
    champ_path = tp.REPO_ROOT / "experimental/tabula_rasa_pilot/runs/u230_ei2_rc_m_v2diff_anc_w008/best_ema.pt"
    if champ_path.is_file():
        ck = torch.load(champ_path, map_location="cpu", weights_only=False)
        c32 = tp.build_tabula_rasa_model(
            "rc_m", max_lines=230, num_bins=256, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
        ).to(device)
        c32.load_state_dict(ck["ema_state_dict"], strict=True)
        c32.eval()
        c16 = copy.deepcopy(c32).enable_fp16_trunk_inference()
        cv32 = tp.infer_all7_values(c32, fe, rows, lines, levels, 230, device, 256, use_bf16=False)
        cv16 = tp.infer_all7_values(c16, fe, rows, lines, levels, 230, device, 256, use_bf16=False)
        max_c_diff = float(np.max(np.abs(cv32 - cv16)))
        assert max_c_diff < 1e-3, f"u230_ei2 fused fp16_trunk max_diff={max_c_diff:.6f}"


def test_cold_distill_smoke_all_shrunk_sizes() -> None:
    rng = np.random.default_rng(99)
    n_games = 10
    dec_per_game = 4
    k_cands = 3
    n_dec = n_games * dec_per_game
    n_boards = n_dec * k_cands

    b_rows = rng.integers(0, 512, size=(n_boards, tp.BOARD_ROWS), dtype=np.uint16)
    b_lines = rng.integers(0, 220, size=(n_boards,), dtype=np.int32)
    b_level = np.where(b_lines < 130, 18, 19 + (b_lines - 130) // 10).astype(np.int32)
    b_v7 = rng.uniform(1.0, 35.0, size=(n_boards, 7)).astype(np.float32)
    b_gid = np.repeat(np.arange(n_games, dtype=np.int32), dec_per_game * k_cands)
    b_clean = (b_gid < 7).astype(np.uint8)
    d_gid = np.repeat(np.arange(n_games, dtype=np.int32), dec_per_game)
    d_clean = (d_gid < 7).astype(np.uint8)
    d_offsets = np.arange(0, n_boards + 1, k_cands, dtype=np.int32)
    d_prev = rng.integers(0, 7, size=(n_dec,), dtype=np.uint8)
    d_q2 = np.zeros(n_boards, dtype=np.float32)
    for di in range(n_dec):
        st = di * k_cands
        probs = tp.NES_TRANSITION_PROB[int(d_prev[di])]
        d_q2[st : st + k_cands] = b_v7[st : st + k_cands] @ probs
    data = {
        "b_rows": b_rows,
        "b_lines": b_lines,
        "b_level": b_level,
        "b_v7": b_v7,
        "b_game_id": b_gid,
        "b_is_clean": b_clean,
        "b_is_chosen": np.zeros(n_boards, dtype=np.uint8),
        "b_mc_valid": np.zeros(n_boards, dtype=np.uint8),
        "b_mc_piece": np.zeros(n_boards, dtype=np.uint8),
        "b_mc_target": np.zeros(n_boards, dtype=np.float32),
        "d_imm_teq": np.zeros(n_boards, dtype=np.float32),
        "d_term": np.zeros(n_boards, dtype=np.uint8),
        "d_hit_cap": np.zeros(n_boards, dtype=np.uint8),
        "d_seam_payout": np.zeros(n_boards, dtype=np.float32),
        "d_q2": d_q2,
        "d_q1": d_q2.copy(),
        "d_game_id": d_gid,
        "d_is_clean": d_clean,
        "d_prev_piece": d_prev,
        "d_disagreed": np.zeros(n_dec, dtype=np.uint8),
        "d_offsets": d_offsets,
    }
    anc_data = {
        "b_rows": rng.integers(0, 1023, size=(20, tp.BOARD_ROWS), dtype=np.uint16),
        "b_lines": rng.integers(0, 220, size=(20,), dtype=np.int32),
        "b_level": np.full(20, 18, dtype=np.int32),
        "b_v7": rng.uniform(0.0, 20.0, size=(20, 7)).astype(np.float32),
        "b_v7_mask": np.ones((20, 7), dtype=np.uint8),
        "b_source": np.array([0] * 14 + [1] * 6, dtype=np.uint8),
    }

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    for sz, bins in (("rc_xs3", 256), ("rc_xs2", 256), ("rc_pico", 128)):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / f"smoke_{sz}"
            out_dir.mkdir(parents=True, exist_ok=True)
            dummy_anc = Path(td) / "dummy_anc.npz"
            np.savez(dummy_anc, **anc_data)
            args = d2.build_arg_parser().parse_args(
                [
                    "--run-name", f"smoke_{sz}",
                    "--harvest-path", "dummy.npz",
                    "--model-size", sz,
                    "--start-level", "18",
                    "--no-fixed-level",
                    "--max-lines", "230",
                    "--rem-horizon", "230",
                    "--num-bins", str(bins),
                    "--epochs", "1",
                    "--max-steps", "2",
                    "--batch-size", "24",
                    "--k-pad", "4",
                    "--diff-weight", "2.0",
                    "--anchor-npz", str(dummy_anc),
                    "--anchor-batch", "4",
                    "--anchor-weight", "0.08",
                    "--eval-games", "0",
                    "--lr", "4e-4",
                ]
            )
            d2.validate_distill_args(args)
            summary = d2.train_distill(data, args, out_dir, device, anchor_data=anc_data)
            assert summary["completed_steps"] == 2
            ckpt_p = out_dir / "latest.pt"
            assert ckpt_p.is_file()
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            assert ck["model_size"] == sz and int(ck["num_bins"]) == bins
            m_re = tp.build_tabula_rasa_model(
                sz, max_lines=230, num_bins=bins, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
            ).to(device)
            tp.validate_hlgauss_edges_match(ck["ema_state_dict"], float(m_re.head.v_min), float(m_re.head.v_max), str(ckpt_p))
            m_re.load_state_dict(ck["ema_state_dict"], strict=True)
            if device.type == "mps":
                m_re.enable_fp16_trunk_inference()
                assert m_re.fp16_trunk_mode is True


def main() -> None:
    test_shrunk_model_builds_and_param_counts()
    print("[PASS] test_shrunk_model_builds_and_param_counts")
    test_rc_m_backwards_compat_and_fp16_contract()
    print("[PASS] test_rc_m_backwards_compat_and_fp16_contract")
    test_cold_distill_smoke_all_shrunk_sizes()
    print("[PASS] test_cold_distill_smoke_all_shrunk_sizes")
    print("ALL SHRUNK RC MODEL TESTS PASSED")


if __name__ == "__main__":
    main()
