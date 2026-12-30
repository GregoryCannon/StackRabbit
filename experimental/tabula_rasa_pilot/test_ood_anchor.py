#!/usr/bin/env python3
"""Unit tests for harvest_ood_anchor.py (Phase A collection, Phase B multi-rollout K-step & Welford SE)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deep_search as ds  # noqa: E402
import distill_2ply as d2  # noqa: E402
import harvest_ood_anchor as hoa  # noqa: E402
import harvest_unified_230l as hu  # noqa: E402
import train_pilot as tp  # noqa: E402


def _make_const_model(
    value_teq: float,
    *,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    base_lines: int,
    seam_max_teq: float = 0.0,
    device: torch.device = torch.device("cpu"),
) -> tp.ConvRowTransformer:
    m = tp.build_tabula_rasa_model(
        "s", max_lines, 64, start_level=start_level, fixed_level=fixed_level,
        base_lines=base_lines, value_mode="next_piece", seam_max_teq=seam_max_teq,
    ).to(device)
    with torch.no_grad():
        m.head.base_logits.weight.zero_()
        m.head.delta_logits.weight.zero_()
        p = m.head.target_probs(torch.tensor([float(value_teq)])).squeeze(0).clamp(min=1e-6)
        m.head.base_logits.bias.copy_(torch.log(p))
    m.eval()
    return m


def _save_dummy_ckpt(
    path: Path,
    model: tp.ConvRowTransformer,
    *,
    max_lines: int,
    start_level: int,
    fixed_level: bool,
    base_lines: int,
    rem_horizon: int,
    seam_ckpt: str = "",
    target_well: int = -1,
) -> None:
    torch.save(
        {
            "model_size": "s",
            "max_lines": max_lines,
            "num_bins": int(model.head.num_bins),
            "start_level": start_level,
            "fixed_level": fixed_level,
            "base_lines": base_lines,
            "rem_horizon": rem_horizon,
            "seam_ckpt": seam_ckpt,
            "value_mode": "next_piece",
            "target_well": target_well,
            "ema_state_dict": model.state_dict(),
            "state_dict": model.state_dict(),
        },
        path,
    )


def test_anchor_analytic_and_step_k_no_double_count():
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)

    m19 = _make_const_model(19.0, max_lines=100, start_level=19, fixed_level=False, base_lines=130, device=device)
    seam_max = float(m19.head.v_max) * (hu.L19_UNIT / hu.L18_UNIT)
    m18 = _make_const_model(
        25.0, max_lines=130, start_level=18, fixed_level=False, base_lines=0, seam_max_teq=seam_max, device=device
    )

    # 3 analytic boards:
    # (0) empty L=20 -> survives K=4 -> bootstraps m18 (~25.0)
    # (1) empty L=140 -> survives K=4 -> bootstraps m19*(20/19) (~20.0)
    # (2) row 0+1 blocked across spawn zone L=20 -> immediate spawn death (0.0, zero std/SE)
    rows = np.zeros((3, tp.BOARD_ROWS), dtype=np.uint16)
    rows[2, 0] = np.uint16(0x0F8)
    rows[2, 1] = np.uint16(0x0F8)
    lines = np.array([20, 140, 20], dtype=np.int32)
    level = np.array([18, 20, 18], dtype=np.int32)

    out, meta = hoa.label_boards_multi_rollout_1ply(
        lib, "unified", (m18, m19), fe, rows, lines, level,
        rollouts_per_board=28, horizon=4, batch_games=28,
        max_lines=230, start_level=18, fixed_level=False, base_lines=0, rem_horizon=230,
        seed=12345, device=device, max_batch=128, use_bf16=False,
    )
    assert int(out["surv_k_cnt"][0]) == 28 and int(out["topout_cnt"][0]) == 0
    assert int(out["surv_k_cnt"][1]) == 28 and int(out["topout_cnt"][1]) == 0
    assert int(out["topout_cnt"][2]) == 28 and int(out["surv_k_cnt"][2]) == 0
    m0 = out["v7"][0][out["v7_mask"][0] == 1]
    m1 = out["v7"][1][out["v7_mask"][1] == 1]
    assert np.all((m0 >= 24.5) & (m0 <= 26.5)), f"Unexpected empty L20 v7: {m0}"
    assert np.all((m1 >= 19.5) & (m1 <= 21.5)), f"Unexpected empty L140 v7: {m1}"
    assert np.all(out["v7"][2] == 0.0) and np.all(out["v7_mask"][2] == 1)
    assert np.all(out["v7_std"][2] == 0.0) and np.all(out["v7_se"][2] == 0.0)
    assert meta["total_rollouts_completed"] == 84

    # Regression test for H1 (Rao-Blackwellized horizon-K termination, zero p_A^2 double-counting):
    # Fill row 1 bit at col 4 (0x020) so pieces overlapping (row 1, col 4) are spawn-blocked while
    # row 0 is clear (I-piece spawns on row 0 only and lands near the bottom, leaving row 1 bit intact!).
    # Verify spawn_alive has 0 < p_A < 1, and at horizon=1 with constant V=20.0, surviving I-head returns
    # p_A * 20.0 (NOT p_A^2 * 20.0).
    m_fix = _make_const_model(20.0, max_lines=100, start_level=19, fixed_level=True, base_lines=0, device=device)
    part_rows = np.zeros((1, tp.BOARD_ROWS), dtype=np.uint16)
    part_rows[0, 1] = np.uint16(1 << (tp.BOARD_WIDTH - 1 - 4))  # col 4 in row 1
    alive_mask = (
        ((part_rows[:, 0:1] & tp.NES_SPAWN_ROW0_MASK[None, :]) == 0)
        & ((part_rows[:, 1:2] & tp.NES_SPAWN_ROW1_MASK[None, :]) == 0)
    )[0]
    assert alive_mask.any() and not alive_mask.all(), f"Expected partial spawn block, got {alive_mask}"
    # Find an alive piece (e.g. I-piece) and compute exact p_A = sum_{q in A} P_NES(q | p)
    alive_p = int(np.flatnonzero(alive_mask)[0])
    p_alive = float(tp.NES_TRANSITION_PROB[alive_p, alive_mask].sum())
    assert 0.1 < p_alive < 0.95, f"Expected non-trivial p_alive, got {p_alive}"
    # Verify actual model constant output at V=20.0
    v_const = float(hoa._eval_all7_teacher(
        "single", (m_fix, None), fe, np.zeros((1, tp.BOARD_ROWS), dtype=np.uint16),
        np.array([0], dtype=np.int32), np.array([19], dtype=np.int32),
        max_lines=100, rem_horizon=100, device=device, max_batch=16, use_bf16=False,
    )[0, 0])
    out_h1, _ = hoa.label_boards_multi_rollout_1ply(
        lib, "single", (m_fix, None), fe, part_rows, np.array([0], dtype=np.int32), np.array([19], dtype=np.int32),
        rollouts_per_board=140, horizon=1, batch_games=70,
        max_lines=100, start_level=19, fixed_level=True, base_lines=0, rem_horizon=100,
        seed=777, device=device, max_batch=128, use_bf16=False,
    )
    # Every rollout with alive_p survives step 1 (zero random q_K death!) and yields exact p_alive * v_const
    expected_v = p_alive * v_const
    got_v = float(out_h1["v7"][0, alive_p])
    assert abs(got_v - expected_v) < 0.05, (
        f"H1 double-count regression: got {got_v:.3f}, expected p_A*V={expected_v:.3f} (p_A^2*V={p_alive*expected_v:.3f})"
    )
    assert float(out_h1["v7_std"][0, alive_p]) < 1e-4, f"Expected zero step-1 variance, got {out_h1['v7_std'][0, alive_p]}"


def test_welford_std_se_and_cap_seam_and_interrupt():
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)

    # Cap-crossing with SeamPayoutEvaluator on step == horizon - 1 (single mode):
    # Board at lines=129 (max_lines=130) with bottom row 9/10 filled (col 9 empty) -> I-piece clears 1 line
    # and crosses cap on step 0 (= horizon - 1 for horizon=1), triggering exact seam payout!
    m19 = _make_const_model(19.0, max_lines=100, start_level=19, fixed_level=False, base_lines=130, device=device)
    seam_max = float(m19.head.v_max) * (hu.L19_UNIT / hu.L18_UNIT)
    m18 = _make_const_model(
        10.0, max_lines=130, start_level=18, fixed_level=False, base_lines=0, seam_max_teq=seam_max, device=device
    )
    with tempfile.TemporaryDirectory() as td:
        p19 = Path(td) / "m19.pt"
        _save_dummy_ckpt(p19, m19, max_lines=100, start_level=19, fixed_level=False, base_lines=130, rem_horizon=100)
        seam_eval = tp.SeamPayoutEvaluator(p19, fe, device, max_batch=64, use_bf16=False)

        cap_rows = np.zeros((1, tp.BOARD_ROWS), dtype=np.uint16)
        cap_rows[0, 19] = np.uint16(0x3FE)  # cols 0..8 filled, col 9 empty -> vertical I clears 1 line (cap!)
        out_cap, _ = hoa.label_boards_multi_rollout_1ply(
            lib, "single", (m18, None), fe, cap_rows,
            np.array([129], dtype=np.int32), np.array([18], dtype=np.int32),
            rollouts_per_board=70, horizon=1, batch_games=70,
            max_lines=130, start_level=18, fixed_level=False, base_lines=0, rem_horizon=230,
            seed=2026, device=device, max_batch=128, use_bf16=False, seam_eval=seam_eval,
        )
        # Seam payout ~ 19.0 * (20/19) = 20.0 Teq (much higher than m18=10.0), so I-piece (idx 0) picks the cap clear!
        assert int(out_cap["cap_cnt"][0]) > 0, "Expected cap crossings on lines=129"
        i_piece = 0
        assert float(out_cap["v7"][0, i_piece]) > 18.0, f"Expected seam payout ~20 Teq on cap, got {out_cap['v7'][0, i_piece]}"

        # Verify Welford std/SE matches numpy ddof=1 on a stochastic multi-step board
        # (lines=129 with bottom row 9/10 filled and horizon=3: non-I pieces clear or don't clear depending on seq)
        out_w, _ = hoa.label_boards_multi_rollout_1ply(
            lib, "single", (m18, None), fe, cap_rows,
            np.array([129], dtype=np.int32), np.array([18], dtype=np.int32),
            rollouts_per_board=56, horizon=3, batch_games=56,
            max_lines=130, start_level=18, fixed_level=False, base_lines=0, rem_horizon=230,
            seed=3033, device=device, max_batch=128, use_bf16=False, seam_eval=seam_eval,
        )
        # Check non-trivial std > 0 and exact relationship se == std / sqrt(count)
        ge2 = out_w["v7_count"][0] >= 2
        assert bool(np.any(out_w["v7_std"][0, ge2] > 0.1)), f"Expected non-zero Welford std, got {out_w['v7_std'][0]}"
        expected_se = out_w["v7_std"][0, ge2] / np.sqrt(out_w["v7_count"][0, ge2].astype(np.float32))
        assert np.allclose(out_w["v7_se"][0, ge2], expected_se, atol=1e-5)

        # Interrupt safety: immediate stop_check -> 0 rollouts, no NaN in meta, v7_mask stays 0 even on dead heads!
        dead_b = np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16)
        dead_b[0, 0] = np.uint16(0x0F8)
        dead_b[0, 1] = np.uint16(0x0F8)
        out_int, meta_int = hoa.label_boards_multi_rollout_1ply(
            lib, "single", (m18, None), fe, dead_b,
            np.array([0, 0], dtype=np.int32), np.array([18, 18], dtype=np.int32),
            rollouts_per_board=14, horizon=2, batch_games=14,
            max_lines=130, start_level=18, fixed_level=False, base_lines=0, rem_horizon=230,
            seed=11, device=device, max_batch=64, use_bf16=False, stop_check=lambda: True,
        )
        assert int(meta_int["total_rollouts_completed"]) == 0
        assert not np.any(out_int["v7_mask"] != 0), "Unrolled board leaked v7_mask=1 on dead heads!"
        json.dumps(meta_int, allow_nan=False)  # must contain zero NaNs!

        # Empty board array (n == 0) must also serialize with allow_nan=False
        _, meta_empty = hoa.label_boards_multi_rollout_1ply(
            lib, "single", (m18, None), fe,
            np.empty((0, tp.BOARD_ROWS), dtype=np.uint16),
            np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32),
            rollouts_per_board=14, horizon=2, batch_games=14,
            max_lines=130, start_level=18, fixed_level=False, base_lines=0, rem_horizon=230,
            seed=12, device=device, max_batch=64, use_bf16=False,
        )
        json.dumps(meta_empty, allow_nan=False)


def test_phase_a_and_main_cli_roundtrip():
    device = torch.device("cpu")
    m19 = _make_const_model(19.0, max_lines=100, start_level=19, fixed_level=False, base_lines=130, device=device)
    seam_max = float(m19.head.v_max) * (hu.L19_UNIT / hu.L18_UNIT)
    m18 = _make_const_model(
        25.0, max_lines=130, start_level=18, fixed_level=False, base_lines=0, seam_max_teq=seam_max, device=device
    )
    m_fix = _make_const_model(15.0, max_lines=100, start_level=19, fixed_level=True, base_lines=0, device=device)

    # CLI validation checks
    hoa_req = ["--no-fixed-level", "--max-lines", "230"]
    for bad_args in [
        hoa_req + ["--mode", "unified", "--out-path", "o.npz"],
        hoa_req + ["--mode", "single", "--l18-ckpt", "a.pt", "--out-path", "o.npz"],
        hoa_req + ["--mode", "unified", "--l18-ckpt", "a.pt", "--l19-ckpt", "b.pt", "--out-path", "o.bin"],
        hoa_req + ["--mode", "unified", "--l18-ckpt", "a.pt", "--l19-ckpt", "b.pt", "--out-path", "o.npz", "--rem-horizon", "100"],
        hoa_req + ["--mode", "unified", "--l18-ckpt", "a.pt", "--l19-ckpt", "b.pt", "--out-path", "o.npz", "--burst-clean-frac", "0.7", "--burst-height-frac", "0.5"],
        hoa_req + ["--mode", "unified", "--l18-ckpt", "a.pt", "--l19-ckpt", "b.pt", "--out-path", "o.npz", "--rollouts-per-board", "0"],
        hoa_req + ["--mode", "unified", "--l18-ckpt", "a.pt", "--l19-ckpt", "b.pt", "--out-path", "o.npz", "--rollouts-per-board", "70000"],
        hoa_req + ["--mode", "single", "--ckpt", "a.pt", "--out-path", "o.npz", "--max-pieces", "10"],
        hoa_req + ["--mode", "single", "--ckpt", "a.pt", "--out-path", "o.npz", "--burst-max-start", "2"],
        hoa_req + ["--mode", "unified", "--l18-ckpt", "a.pt", "--l19-ckpt", "b.pt", "--out-path", "o.npz", "--extend-from", "x.npz"],
        hoa_req + ["--mode", "unified", "--l18-ckpt", "a.pt", "--l19-ckpt", "b.pt", "--out-path", "o.npz", "--extend-rollouts", "14"],
    ]:
        try:
            hoa.validate_anchor_args(hoa.build_arg_parser().parse_args(bad_args))
            raise AssertionError(f"Expected ValueError for {bad_args}")
        except ValueError:
            pass

    with tempfile.TemporaryDirectory() as td:
        p19 = Path(td) / "m19.pt"
        p18 = Path(td) / "m18.pt"
        pfix = Path(td) / "mfix.pt"
        _save_dummy_ckpt(p19, m19, max_lines=100, start_level=19, fixed_level=False, base_lines=130, rem_horizon=100)
        _save_dummy_ckpt(
            p18, m18, max_lines=130, start_level=18, fixed_level=False, base_lines=0, rem_horizon=230, seam_ckpt=str(p19)
        )
        _save_dummy_ckpt(pfix, m_fix, max_lines=100, start_level=19, fixed_level=True, base_lines=0, rem_horizon=100)

        # End-to-end unified main() CLI test
        out_u = Path(td) / "anchor_u.npz"
        hoa.main([
            "--mode", "unified", "--l18-ckpt", str(p18), "--l19-ckpt", str(p19),
            "--out-path", str(out_u), "--no-fixed-level", "--max-lines", "230",
            "--target-burst-boards", "6", "--max-dead-cands", "8",
            "--rollouts-per-board", "14", "--horizon", "3",
            "--phase-a-games", "8", "--phase-b-batch-games", "28",
            "--max-pieces", "200", "--burst-max-start", "20", "--seed", "42",
        ])
        assert out_u.is_file() and out_u.with_suffix(".meta.json").is_file()
        with np.load(out_u) as z:
            n_b = int((z["b_source"] == 0).sum())
            n_d = int((z["b_source"] == 1).sum())
            assert n_b == 6 and z["b_rows"].shape[0] == n_b + n_d
            assert z["burst_v7_std"].shape == (6, 7)
        meta_u = json.loads(out_u.with_suffix(".meta.json").read_text())
        assert meta_u["burst_boards"] == 6 and meta_u["total_rollouts_completed"] == 6 * 14
        assert meta_u["dead_cands_collected"] == n_d and meta_u["dead_cands_unique_seen"] >= n_d
        assert meta_u["dead_cands_l18"] + meta_u["dead_cands_l19"] == n_d
        assert meta_u["burst_max_start"] == 20

        # Overwrite guard must reject without --overwrite
        try:
            hoa.main([
                "--mode", "unified", "--l18-ckpt", str(p18), "--l19-ckpt", str(p19),
                "--out-path", str(out_u), "--no-fixed-level", "--max-lines", "230",
                "--target-burst-boards", "2", "--rollouts-per-board", "7",
            ])
            raise AssertionError("Expected FileExistsError without --overwrite")
        except FileExistsError:
            pass

        # End-to-end single --fixed-level main() CLI test
        out_f = Path(td) / "anchor_fix.npz"
        hoa.main([
            "--mode", "single", "--ckpt", str(pfix),
            "--out-path", str(out_f),
            "--start-level", "19", "--fixed-level", "--base-lines", "0", "--max-lines", "100",
            "--target-burst-boards", "4", "--max-dead-cands", "4",
            "--rollouts-per-board", "14", "--horizon", "3",
            "--phase-a-games", "8", "--phase-b-batch-games", "28",
            "--max-pieces", "200", "--burst-max-start", "20", "--seed", "43",
        ])
        assert out_f.is_file() and out_f.with_suffix(".meta.json").is_file()

        # Mismatched --no-fixed-level against fixed_level=True checkpoint must raise ValueError
        try:
            hoa.main([
                "--mode", "single", "--ckpt", str(pfix),
                "--out-path", str(Path(td) / "bad.npz"),
                "--start-level", "19", "--no-fixed-level", "--base-lines", "0", "--max-lines", "100",
                "--target-burst-boards", "2", "--rollouts-per-board", "7",
            ])
            raise AssertionError("Expected ValueError on fixed_level mismatch")
        except ValueError:
            pass

        # End-to-end --extend-from CLI test (doubling L18 rollouts from 14 -> 28)
        out_ext = Path(td) / "anchor_u_ext.npz"
        hoa.main([
            "--mode", "unified", "--l18-ckpt", str(p18), "--l19-ckpt", str(p19),
            "--extend-from", str(out_u), "--extend-rollouts", "14", "--extend-max-lines", "130",
            "--out-path", str(out_ext), "--no-fixed-level", "--max-lines", "230", "--horizon", "3",
            "--phase-b-batch-games", "28", "--seed", "142",
        ])
        with np.load(out_ext) as ze:
            b_m = ze["b_source"] == 0
            l18_m = ze["b_lines"][b_m] < 130
            assert bool(np.all(ze["burst_rollouts_done"][l18_m] == 28))
            assert bool(np.all(ze["burst_rollouts_done"][~l18_m] == 14))
        meta_ext = json.loads(out_ext.with_suffix(".meta.json").read_text())
        assert meta_ext["extend_seeds"] == [42, 142]

        # Seed collision on --extend-from must raise ValueError
        try:
            hoa.main([
                "--mode", "unified", "--l18-ckpt", str(p18), "--l19-ckpt", str(p19),
                "--extend-from", str(out_u), "--extend-rollouts", "14",
                "--out-path", str(Path(td) / "bad_ext.npz"), "--no-fixed-level", "--max-lines", "230",
                "--horizon", "3", "--seed", "42",
            ])
            raise AssertionError("Expected ValueError on seed collision")
        except ValueError:
            pass


def test_chan_parallel_welford_and_distill_anchor():
    # Exact numeric test of Chan's parallel Welford merge vs numpy ground truth
    rng = np.random.default_rng(7)
    rows = np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16)
    samples_a = [rng.normal(15.0, 4.0, size=k) for k in (4, 0, 1, 5, 3, 2, 6)]
    samples_b = [rng.normal(15.0, 4.0, size=k) for k in (5, 3, 2, 0, 4, 1, 5)]

    def _pack(s_list):
        cnt = np.zeros((2, 7), dtype=np.uint16)
        mean = np.zeros((2, 7), dtype=np.float32)
        std = np.zeros((2, 7), dtype=np.float32)
        se = np.zeros((2, 7), dtype=np.float32)
        for q, arr in enumerate(s_list):
            if arr.size > 0:
                cnt[0, q] = arr.size
                mean[0, q] = float(arr.mean())
            if arr.size >= 2:
                std[0, q] = float(arr.std(ddof=1))
                se[0, q] = float(std[0, q] / np.sqrt(arr.size))
        return {
            "v7": mean, "v7_mask": (cnt > 0).astype(np.uint8), "v7_count": cnt,
            "v7_std": std, "v7_se": se, "teacher_v7": np.zeros((2, 7), dtype=np.float32),
            "surv_k_cnt": np.array([10, 5], dtype=np.uint16),
            "topout_cnt": np.array([2, 3], dtype=np.uint16),
            "cap_cnt": np.array([0, 0], dtype=np.uint16),
            "rollouts_done": np.array([12, 8], dtype=np.uint16),
            "mean_steps": np.array([10.0, 8.0], dtype=np.float32),
            "mean_end_h": np.array([11.0, 9.0], dtype=np.float32),
        }

    src = _pack(samples_a)
    add = _pack(samples_b)
    # Only extend board 0
    add_sub = {k: v[:1].copy() for k, v in add.items()}
    merged = hoa.merge_anchor_rollout_stats(src, add_sub, np.array([0], dtype=np.int32), rows, v_max=60.0)
    for q in range(7):
        comb = np.concatenate([samples_a[q], samples_b[q]])
        assert int(merged["v7_count"][0, q]) == comb.size
        assert abs(float(merged["v7"][0, q]) - float(comb.mean())) < 1e-4
        assert abs(float(merged["v7_std"][0, q]) - float(comb.std(ddof=1))) < 1e-4
        assert abs(float(merged["v7_se"][0, q]) - float(comb.std(ddof=1) / np.sqrt(comb.size))) < 1e-4
    # Board 1 must be completely untouched
    assert int(merged["rollouts_done"][1]) == 8 and float(merged["mean_steps"][1]) == 8.0

    # Distill integration smoke test (both V2_diff and V1 with --anchor-npz)
    device = torch.device("cpu")
    n_dec = 16
    k_c = 3
    n_b = n_dec * k_c
    h_data = {
        "b_rows": np.zeros((n_b, tp.BOARD_ROWS), dtype=np.uint16),
        "b_lines": np.zeros(n_b, dtype=np.int16),
        "b_level": np.full(n_b, 18, dtype=np.uint8),
        "b_v7": np.full((n_b, 7), 12.0, dtype=np.float32),
        "b_game_id": np.repeat(np.arange(4, dtype=np.int32), n_b // 4),
        "b_is_clean": np.repeat(np.array([1, 1, 0, 0], dtype=np.uint8), n_b // 4),
        "b_mc_valid": np.zeros(n_b, dtype=np.uint8),
        "b_mc_piece": np.zeros(n_b, dtype=np.uint8),
        "b_mc_target": np.zeros(n_b, dtype=np.float32),
        "d_offsets": np.arange(0, n_b + 1, k_c, dtype=np.int32),
        "d_game_id": np.repeat(np.arange(4, dtype=np.int32), n_dec // 4),
        "d_prev_piece": np.zeros(n_dec, dtype=np.uint8),
        "d_disagreed": np.zeros(n_dec, dtype=np.uint8),
        "d_q2": np.full(n_b, 12.0, dtype=np.float32),
        "d_imm_teq": np.zeros(n_b, dtype=np.float32),
        "d_term": np.zeros(n_b, dtype=np.uint8),
        "d_hit_cap": np.zeros(n_b, dtype=np.uint8),
    }
    anc_data = {
        "b_rows": np.zeros((20, tp.BOARD_ROWS), dtype=np.uint16),
        "b_lines": np.zeros(20, dtype=np.int16),
        "b_level": np.full(20, 18, dtype=np.uint8),
        "b_v7": np.full((20, 7), 2.0, dtype=np.float32),
        "b_v7_mask": np.ones((20, 7), dtype=np.uint8),
        "b_source": np.array([0] * 12 + [1] * 8, dtype=np.uint8),
    }
    with tempfile.TemporaryDirectory() as td:
        for diff_w, tag in ((2.0, "v2diff"), (0.0, "v1")):
            out_d = Path(td) / tag
            out_d.mkdir()
            args = d2.build_arg_parser().parse_args([
                "--run-name", f"ut_{tag}", "--harvest-path", "dummy.npz",
                "--model-size", "s", "--start-level", "18", "--no-fixed-level",
                "--base-lines", "0", "--max-lines", "230", "--rem-horizon", "230",
                "--num-bins", "64", "--epochs", "1", "--batch-size", "16", "--k-pad", "3",
                "--diff-weight", str(diff_w), "--anchor-batch", "4", "--anchor-weight", "0.25",
                "--eval-games", "0", "--seed", "77",
            ])
            summ = d2.train_distill(h_data, args, out_d, device, anchor_data=anc_data)
            assert summ["train_anchor_boards"] > 0 and summ["val_anchor_boards"] > 0
            assert "val_anc_mae" in summ["history"][-1]["val"]
            assert summ["history"][-1]["loss_anc"] > 0.0

        # Anchor meta validation rejects mismatched max_lines
        bad_args = d2.build_arg_parser().parse_args([
            "--run-name", "ut_m", "--harvest-path", "dummy.npz",
            "--model-size", "s", "--num-bins", "64",
            "--start-level", "18", "--no-fixed-level", "--max-lines", "230", "--rem-horizon", "230",
        ])
        try:
            d2.validate_anchor_meta(
                {"mode": "unified", "max_lines": 130, "rem_horizon": 130, "start_level": 18, "fixed_level": False, "base_lines": 0},
                bad_args,
            )
            raise AssertionError("Expected ValueError on anchor meta max_lines mismatch")
        except ValueError:
            pass

        # Anchor CLI validation rejects --anchor-weight/--anchor-batch without --anchor-npz
        d2_req = ["--run-name", "ut_m", "--harvest-path", "dummy.npz", "--model-size", "s", "--no-fixed-level", "--max-lines", "230", "--num-bins", "64"]
        for bad_d2 in (
            d2_req + ["--anchor-weight", "0.25"],
            d2_req + ["--anchor-batch", "32"],
        ):
            try:
                d2.validate_distill_args(d2.build_arg_parser().parse_args(bad_d2))
                raise AssertionError(f"Expected ValueError for {bad_d2}")
            except ValueError:
                pass

    print("test_ood_anchor PASSED")


def test_das_qt_anchor_and_extend_validation() -> None:
    """Verifies das_qt single-ckpt anchor round-trip, --das-resample-frac dedup, and --extend-from guards."""
    hoa_req = ["--no-fixed-level", "--max-lines", "100"]
    for bad_cli in (
        hoa_req + ["--mode", "unified", "--l18-ckpt", "a.pt", "--l19-ckpt", "b.pt", "--input-speed", "das_qt", "--out-path", "o.npz"],
        hoa_req + ["--mode", "single", "--ckpt", "a.pt", "--input-speed", "10hz", "--das-resample-frac", "0.3", "--out-path", "o.npz"],
        hoa_req + ["--mode", "single", "--ckpt", "a.pt", "--input-speed", "das_qt", "--das-resample-frac", "1.2", "--out-path", "o.npz"],
        hoa_req + ["--mode", "single", "--ckpt", "a.pt", "--input-speed", "das_qt", "--extend-from", "s.npz", "--extend-rollouts", "4", "--das-resample-frac", "0.3", "--out-path", "o.npz"],
    ):
        try:
            hoa.validate_anchor_args(hoa.build_arg_parser().parse_args(bad_cli))
            raise AssertionError(f"Expected ValueError for {bad_cli}")
        except ValueError:
            pass

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ck_p = td_p / "dqt_s.pt"
        m = tp.build_tabula_rasa_model(
            "rc_s", max_lines=100, num_bins=64, start_level=19, fixed_level=False,
            base_lines=130, value_mode="next_piece", use_das_globals=True, das_encoding="scalar1",
        )
        tp.atomic_torch_save({
            "model_size": "rc_s", "max_lines": 100, "num_bins": 64, "start_level": 19,
            "fixed_level": False, "base_lines": 130, "rem_horizon": 100, "value_mode": "next_piece",
            "input_speed": "das_qt", "use_das_globals": True, "global_dim": 7, "das_encoding": "scalar1",
            "target_well": 9, "v_min": float(m.head.v_min), "v_max": float(m.head.v_max),
            "ema_state_dict": m.state_dict(), "state_dict": m.state_dict(),
        }, ck_p)
        anc1 = td_p / "anc1.npz"
        hoa.main([
            "--mode", "single", "--ckpt", str(ck_p), "--input-speed", "das_qt",
            "--das-resample-frac", "0.5", "--target-burst-boards", "6", "--max-dead-cands", "4",
            "--rollouts-per-board", "4", "--horizon", "2", "--phase-a-games", "8",
            "--phase-b-batch-games", "16", "--start-level", "19", "--no-fixed-level",
            "--base-lines", "130", "--max-lines", "100", "--rem-horizon", "100",
            "--burst-max-start", "16", "--seed", "7001", "--out-path", str(anc1),
        ])
        with np.load(anc1) as z:
            assert "b_das" in z.files
            assert z["b_das"].dtype == np.uint8 and z["b_das"].shape[0] == z["b_rows"].shape[0]
            b_m = z["b_source"] == 0
            keys = [
                (z["b_rows"][i].tobytes(), int(z["b_lines"][i]), int(z["b_level"][i]), int(z["b_das"][i]))
                for i in np.flatnonzero(b_m)
            ]
            assert len(keys) == len(set(keys)), "Duplicate (rows, lines, level, das) after resampling!"
        anc1_meta = json.loads(anc1.with_suffix(".meta.json").read_text())
        assert anc1_meta["input_speed"] == "das_qt" and anc1_meta["use_das_globals"] is True
        d2_args = d2.build_arg_parser().parse_args([
            "--run-name", "ut_dqt_anc", "--harvest-path", "dummy.npz",
            "--model-size", "rc_s", "--num-bins", "64",
            "--input-speed", "das_qt", "--das-encoding", "scalar1", "--target-well", "9",
            "--start-level", "19", "--no-fixed-level", "--base-lines", "130",
            "--max-lines", "100", "--rem-horizon", "100", "--eval-games", "0",
        ])
        d2.validate_anchor_meta(anc1_meta, d2_args)

        # --extend-from works with das_qt
        anc2 = td_p / "anc2.npz"
        hoa.main([
            "--mode", "single", "--ckpt", str(ck_p), "--input-speed", "das_qt",
            "--extend-from", str(anc1), "--extend-rollouts", "4",
            "--horizon", "2", "--phase-b-batch-games", "16", "--start-level", "19", "--no-fixed-level",
            "--base-lines", "130", "--max-lines", "100", "--rem-horizon", "100",
            "--seed", "8002", "--out-path", str(anc2),
        ])
        with np.load(anc2) as z2:
            assert int(z2["burst_rollouts_done"].min()) == 8
        anc2_meta = json.loads(anc2.with_suffix(".meta.json").read_text())
        assert anc2_meta["das_resample_frac"] == 0.5

        # --extend-from rejects mismatched input_speed
        try:
            hoa.main([
                "--mode", "single", "--ckpt", str(ck_p), "--input-speed", "10hz",
                "--extend-from", str(anc1), "--extend-rollouts", "4",
                "--horizon", "2", "--phase-b-batch-games", "16", "--start-level", "19", "--no-fixed-level",
                "--base-lines", "130", "--max-lines", "100", "--rem-horizon", "100",
                "--seed", "9003", "--out-path", str(td_p / "bad_ext.npz"),
            ])
            raise AssertionError("Expected ValueError on input_speed mismatch in --extend-from")
        except ValueError:
            pass
    print("test_das_qt_anchor_and_extend_validation PASSED")


if __name__ == "__main__":
    test_anchor_analytic_and_step_k_no_double_count()
    test_welford_std_se_and_cap_seam_and_interrupt()
    test_phase_a_and_main_cli_roundtrip()
    test_chan_parallel_welford_and_distill_anchor()
    test_das_qt_anchor_and_extend_validation()
