#!/usr/bin/env python3
"""Unit tests for rc_l, harvest_2ply_7head.py, and distill_2ply.py."""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deep_search as ds  # noqa: E402
import distill_2ply as d2  # noqa: E402
import harvest_2ply_7head as h2  # noqa: E402
import run_multi_arm as rma  # noqa: E402
import train_pilot as tp  # noqa: E402


def _make_perturbed_model(size: str = "s", max_lines: int = 100, num_bins: int = 64, seed: int = 42) -> tp.ConvRowTransformer:
    torch.manual_seed(seed)
    m = tp.build_tabula_rasa_model(
        size, max_lines=max_lines, num_bins=num_bins,
        start_level=19, fixed_level=True, value_mode="next_piece",
    )
    with torch.no_grad():
        m.head.base_logits.weight.normal_(0.0, 0.2)
        m.head.delta_logits.weight.normal_(0.0, 0.2)
    m.eval()
    return m


def test_rc_l_build_and_forward() -> None:
    model = tp.build_tabula_rasa_model(
        "rc_l", max_lines=100, num_bins=160, start_level=19, fixed_level=True, value_mode="next_piece"
    )
    n_params = tp.count_params(model)
    assert 2_000_000 <= n_params <= 2_600_000, f"Unexpected rc_l param count: {n_params}"
    fe = tp.BoardFeatureExtractor()
    rows = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
    lines = np.zeros(4, dtype=np.int32)
    levels = np.full(4, 19, dtype=np.int32)
    inp = tp.build_raw_inputs(fe, rows, lines, levels, 100, torch.device("cpu"))
    out = model(inp)
    assert out.shape == (4, 7)
    assert torch.isfinite(out).all()


def test_7head_parity_and_danger_bursts() -> None:
    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = _make_perturbed_model("s", max_lines=100, num_bins=64, seed=42).to(device)

    score_unit = tp.score_unit_for_level(19)
    cfg = ds.DeepSearchConfig(name="2ply_k5", depth=2, k1=5, dedup=True, max_parents_chunk=64)
    rng = np.random.default_rng(123)
    with tp.CppBatchEnv(lib, 6, 100, 50, seed_frac=0.5, seed=12345, start_level=19, fixed_level=True) as env:
        for step in range(5):
            total = env.expand()
            if total == 0:
                break
            q2_ref = ds.compute_deep_search_q_values(
                lib, env, total, model, fe, cfg,
                max_lines=100, start_level=19, fixed_level=True, score_unit=score_unit,
                device=device, max_batch=512, use_bf16=False, value_mode="next_piece",
            )
            stats = ds.SearchStats()
            q1, q2_harv, recs = h2.compute_2ply_k5_with_7head(
                lib, env, total, model, fe,
                k1=5, max_lines=100, start_level=19, fixed_level=True, score_unit=score_unit,
                device=device, max_batch=512, use_bf16=False, value_mode="next_piece",
                dedup=True, max_parents_chunk=64, stats=stats,
            )
            counts = env.offsets[1:] - env.offsets[:-1]
            for g in np.flatnonzero(counts >= 2):
                st, en = int(env.offsets[g]), int(env.offsets[g + 1])
                diff = np.max(np.abs(q2_ref[st:en] - q2_harv[st:en]))
                assert diff < 1e-4, f"Q2 parity mismatch on game {g}: max_diff={diff}"

            for g, cands, v7_g, sp_g in recs:
                assert float(np.max(np.abs(sp_g))) == 0.0
                prev_p = int(env.piece[cands[0]])
                probs = tp.NES_TRANSITION_PROB[prev_p]
                for j, ci in enumerate(cands):
                    r1 = float(env.reward[ci]) / float(score_unit)
                    q_from_v7 = r1 + float(v7_g[j] @ probs)
                    assert abs(q_from_v7 - float(q2_harv[ci])) <= 2e-4
                    assert np.all(v7_g[j] >= 0.0) and np.all(v7_g[j] <= float(model.head.v_max) + 1e-5)
                    if env.terminal[ci] != 0:
                        assert np.allclose(v7_g[j], 0.0)

            # Force danger bursts on ALL 6 games (including g >= 1) and verify env.step accepts local indices!
            if step == 2:
                chosen = h2._select_danger_moves(
                    env, q1, q2_harv, np.full(6, 0.2, dtype=np.float32),
                    np.ones(6, dtype=bool), 5, rng,
                )
                for g in range(6):
                    cnt = int(counts[g])
                    if cnt > 0:
                        assert 0 <= int(chosen[g]) < cnt, f"Non-local burst index {chosen[g]} >= {cnt}"
            else:
                chosen, _ = env.select_boltzmann(q2_harv, np.zeros(6, dtype=np.float32), 0.03, 0.4, top_k=5)
            env.step(chosen, auto_reset=False)


def test_harvest_mc_conservation_and_distill_modes() -> None:
    lib = tp.load_env_lib()
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    teacher = _make_perturbed_model("s", max_lines=10, num_bins=32, seed=7).to(device)

    # Forced danger bursts on batch_games=4 ensure g>=1 burst path executes cleanly
    payload, meta = h2.harvest_2ply_7head(
        lib, teacher, fe,
        clean_games=6, danger_games=4, batch_games=4, k1=5,
        max_lines=10, max_pieces=40, start_level=19, fixed_level=True,
        value_mode="next_piece", seed=999, device=device, max_batch=512,
        use_bf16=False, max_parents_chunk=64,
        danger_burst_prob=1.0, danger_burst_min_start=1, danger_burst_min_len=2, danger_burst_max_len=3,
        danger_burst_styles="2style",
    )
    assert meta["total_boards"] > 60
    assert meta["clean_boards"] > 0 and meta["danger_boards"] > 0

    # H1 verification: EVERY clean decision (including g >= 1!) has exactly 1 chosen candidate!
    n_clean_dec = int((payload["d_is_clean"] == 1).sum())
    n_clean_chosen = int(payload["b_is_chosen"][payload["b_is_clean"] == 1].sum())
    assert n_clean_chosen == n_clean_dec, f"Expected {n_clean_dec} chosen clean moves, got {n_clean_chosen}"

    # Danger & non-chosen boards must NEVER have b_mc_valid == 1
    assert np.all(payload["b_mc_valid"][payload["b_is_clean"] == 0] == 0)
    assert np.all(payload["b_mc_valid"][payload["b_is_chosen"] == 0] == 0)

    # Exact Bellman telescoping on clean MC returns & inclusion of final top-out step -> 0.0
    clean_gids = np.unique(payload["b_game_id"][payload["b_is_clean"] == 1])
    assert clean_gids.size == 6
    saw_zero_terminal_mc = False
    for gid in clean_gids:
        mask = (payload["b_game_id"] == gid) & (payload["b_mc_valid"] == 1)
        idxs = np.flatnonzero(mask)
        assert idxs.size >= 1, f"Clean game {gid} had zero valid MC samples"
        imms = payload["d_imm_teq"][idxs]
        mct = payload["b_mc_target"][idxs]
        for t in range(idxs.size - 1):
            assert abs(float(mct[t]) - float(imms[t + 1] + mct[t + 1])) < 1e-3, (
                f"MC telescoping mismatch on game {gid} step {t}: {mct[t]} vs {imms[t+1] + mct[t+1]}"
            )
        if float(mct[-1]) == 0.0:
            saw_zero_terminal_mc = True
    assert saw_zero_terminal_mc, "Expected final top-out transition (mc_target == 0.0) in clean MC targets"

    # Game-level split has zero overlap
    splits = d2.split_harvest_by_game(payload, val_frac=0.2)
    assert np.intersect1d(splits["train_gids"], splits["val_gids"]).size == 0
    assert np.intersect1d(splits["train_b_idx"], splits["val_b_idx"]).size == 0
    assert np.intersect1d(splits["train_d_idx"], splits["val_d_idx"]).size == 0

    # H3 tie-averaging check: constant-zero model must NOT get fake 100% top1 on sorted candidates
    zero_m = tp.build_tabula_rasa_model(
        "s", max_lines=10, num_bins=32, start_level=19, fixed_level=True, value_mode="next_piece"
    )
    with torch.no_grad():
        zero_m.head.base_logits.weight.zero_()
        zero_m.head.delta_logits.weight.zero_()
    val_z = d2.evaluate_validation(
        zero_m, fe, payload, splits["val_b_idx"], splits["val_d_idx"],
        max_lines=10, device=device, max_batch=512, use_bf16=False,
    )
    assert val_z["val_all_top1_pct"] < 80.0, f"Tie-breaking leaked sorted order: {val_z['val_all_top1_pct']}%"

    with tempfile.TemporaryDirectory() as td:
        h_path = Path(td) / "harvest.npz"
        h2.save_harvest_atomic(h_path, payload, meta)
        assert h_path.is_file() and h_path.with_suffix(".meta.json").is_file()

        # Test V1 and V2_diff modes (multi-epoch max_steps=0 and capped max_steps=2)
        last_ckpt_path: Path | None = None
        for mode_name, diff_w, epochs, max_steps in [
            ("v1", 0.0, 2, 0),
            ("v2_diff", 2.0, 2, 0),
            ("v2_diff_cap", 2.0, 1, 2),
        ]:
            args = d2.build_arg_parser().parse_args([
                "--run-name", f"smoke_{mode_name}",
                "--harvest-path", str(h_path),
                "--model-size", "s",
                "--fixed-level",
                "--max-lines", "10",
                "--num-bins", "32",
                "--val-frac", "0.2",
                "--epochs", str(epochs),
                "--max-steps", str(max_steps),
                "--batch-size", "25",
                "--diff-weight", str(diff_w),
                "--eval-games", "0",
            ])
            d2.validate_distill_args(args)
            out_dir = Path(td) / mode_name
            out_dir.mkdir(parents=True, exist_ok=True)
            summary = d2.train_distill(payload, args, out_dir, device)
            assert (out_dir / "latest.pt").is_file()
            assert (out_dir / "distill_summary.json").is_file()
            assert summary["completed_epochs"] == epochs, (
                f"{mode_name}: completed {summary['completed_epochs']} != expected {epochs}"
            )
            assert np.isfinite(summary["history"][-1]["val"]["val_v7_mae"])
            last_ckpt_path = out_dir / "latest.pt"

        # Checkpoint round-trip compatibility with run_multi_arm.validate_init_ckpt_payload
        assert last_ckpt_path is not None
        ck_loaded = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        rma_args = rma.build_arg_parser().parse_args([
            "--suite-name", "compat_check",
            "--arms", "c0:0",
            "--model-size", "s",
            "--value-mode", "next_piece",
            "--start-level", "19",
            "--fixed-level",
            "--max-lines", "10",
            "--num-bins", "32",
        ])
        rma.validate_init_ckpt_payload("c0", 0, last_ckpt_path, ck_loaded, rma_args)


def test_cli_validation_and_guards() -> None:
    # --no-fixed-level works on both CLIs
    h_req = ["--teacher-ckpt", "x.pt", "--teacher-model-size", "rc_m", "--out-path", "o.npz", "--max-lines", "100", "--num-bins", "160"]
    d_req = ["--run-name", "r1", "--harvest-path", "h.npz", "--model-size", "rc_m", "--max-lines", "100", "--num-bins", "160"]
    a_h = h2.build_arg_parser().parse_args(h_req + ["--no-fixed-level"])
    assert a_h.fixed_level is False
    a_d = d2.build_arg_parser().parse_args(d_req + ["--no-fixed-level"])
    assert a_d.fixed_level is False

    # NaN / batch_size < 4 rejected
    bad_nan = d2.build_arg_parser().parse_args(d_req + ["--fixed-level", "--diff-delta", "nan"])
    try:
        d2.validate_distill_args(bad_nan)
        raise AssertionError("Expected ValueError for NaN diff-delta")
    except ValueError:
        pass

    bad_bs = d2.build_arg_parser().parse_args(d_req + ["--fixed-level", "--batch-size", "3"])
    try:
        d2.validate_distill_args(bad_bs)
        raise AssertionError("Expected ValueError for batch_size < 4")
    except ValueError:
        pass

    # Overwrite collision guard
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "run_a"
        out_dir.mkdir()
        ck_inside = out_dir / "best_ema.pt"
        ck_inside.write_bytes(b"dummy")
        try:
            d2._check_no_overwrite_collision(out_dir, [ck_inside], overwrite=True)
            raise AssertionError("Expected ValueError for overwrite collision")
        except ValueError:
            pass

    # --piece-diff-weight validation guards
    for bad_cli in (
        d_req + ["--fixed-level", "--piece-diff-weight", "-0.1", "--diff-weight", "1.0"],
        d_req + ["--fixed-level", "--piece-diff-weight", "nan", "--diff-weight", "1.0"],
        d_req + ["--fixed-level", "--piece-diff-weight", "1.0", "--diff-weight", "0.0"],
    ):
        bad_pd = d2.build_arg_parser().parse_args(bad_cli)
        try:
            d2.validate_distill_args(bad_pd)
            raise AssertionError(f"Expected ValueError for {bad_cli}")
        except ValueError:
            pass


def test_piece_diff_weight_smoke() -> None:
    """Smoke-tests --piece-diff-weight > 0 produces finite, logged loss_pdiff without crashing."""
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Synthesize a tiny 4-game harvest (2 clean + 2 danger, 3 cands/dec, 1 cap-crossing)
        rng = np.random.default_rng(7)
        d_offsets = [0]
        b_rows, b_lines, b_level, b_v7, b_gid, b_cl, b_ch, b_mcv, b_mcp, b_mct = ([] for _ in range(10))
        d_imm, d_term, d_hit, d_sp, d_q2, d_q1, d_gid, d_cl, d_pp, d_dis = ([] for _ in range(10))
        for g in range(4):
            cl = 1 if g < 2 else 0
            for dec in range(8):
                pp = int(rng.integers(0, 7))
                for c in range(3):
                    r = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
                    r[19] = np.uint16((1 << (c % 10)))
                    v7 = rng.uniform(0.5, 4.0, size=7).astype(np.float32)
                    hit = 1 if (dec == 7 and c == 2) else 0
                    term = 1 if hit else 0
                    if hit:
                        v7[:] = 0.0
                    imm = float(rng.choice([0.0, 0.25]))
                    sp = 0.5 if hit else 0.0
                    q2 = imm + (0.0 if term else float(v7 @ tp.NES_TRANSITION_PROB[pp])) + sp
                    b_rows.append(r); b_lines.append(10 if not hit else 100); b_level.append(19)
                    b_v7.append(v7); b_gid.append(g); b_cl.append(cl); b_ch.append(1 if c == 0 else 0)
                    b_mcv.append(0); b_mcp.append(0); b_mct.append(0.0)
                    d_imm.append(imm); d_term.append(term); d_hit.append(hit); d_sp.append(sp)
                    d_q2.append(q2); d_q1.append(q2)
                d_offsets.append(len(b_rows))
                d_gid.append(g); d_cl.append(cl); d_pp.append(pp); d_dis.append(1 if dec % 2 == 0 else 0)
        data = {
            "d_offsets": np.asarray(d_offsets, dtype=np.int32),
            "b_rows": np.stack(b_rows),
            "b_lines": np.asarray(b_lines, dtype=np.int16),
            "b_level": np.asarray(b_level, dtype=np.uint8),
            "b_v7": np.stack(b_v7),
            "b_game_id": np.asarray(b_gid, dtype=np.int32),
            "b_is_clean": np.asarray(b_cl, dtype=np.uint8),
            "b_is_chosen": np.asarray(b_ch, dtype=np.uint8),
            "b_mc_valid": np.asarray(b_mcv, dtype=np.uint8),
            "b_mc_piece": np.asarray(b_mcp, dtype=np.uint8),
            "b_mc_target": np.asarray(b_mct, dtype=np.float32),
            "d_imm_teq": np.asarray(d_imm, dtype=np.float32),
            "d_term": np.asarray(d_term, dtype=np.uint8),
            "d_hit_cap": np.asarray(d_hit, dtype=np.uint8),
            "d_seam_payout": np.asarray(d_sp, dtype=np.float32),
            "d_q2": np.asarray(d_q2, dtype=np.float32),
            "d_q1": np.asarray(d_q1, dtype=np.float32),
            "d_game_id": np.asarray(d_gid, dtype=np.int32),
            "d_is_clean": np.asarray(d_cl, dtype=np.uint8),
            "d_prev_piece": np.asarray(d_pp, dtype=np.uint8),
            "d_disagreed": np.asarray(d_dis, dtype=np.uint8),
        }
        args = d2.build_arg_parser().parse_args([
            "--run-name", "ut_pdiff", "--harvest-path", "dummy.npz",
            "--model-size", "s", "--start-level", "19", "--fixed-level", "--max-lines", "100", "--num-bins", "160",
            "--epochs", "1", "--batch-size", "16", "--k-pad", "3",
            "--diff-weight", "2.0", "--piece-diff-weight", "1.5",
            "--eval-games", "0", "--val-frac", "0.25",
        ])
        d2.validate_distill_args(args)
        (td_p / "ut_pdiff").mkdir()
        summary = d2.train_distill(data, args, td_p / "ut_pdiff", device)
        assert summary["history"][-1]["loss_pdiff"] > 0.0
        assert np.isfinite(summary["history"][-1]["loss_pdiff"])


def test_offline_mc_head_calibration_and_guards() -> None:
    """Verifies --mc-weight/--v7-weight/--reset-value-head/--freeze-trunk guards, 3-slice layout, trunk freeze, and MC climb."""
    d_req = [
        "--run-name", "ut_mc", "--harvest-path", "dummy.npz",
        "--model-size", "s", "--start-level", "19", "--max-lines", "100", "--num-bins", "160",
    ]
    for bad_cli in (
        d_req + ["--fixed-level", "--v7-weight", "-0.1"],
        d_req + ["--fixed-level", "--v7-weight", "nan"],
        d_req + ["--fixed-level", "--mc-weight", "-0.1", "--mc-batch", "8"],
        d_req + ["--fixed-level", "--mc-weight", "nan", "--mc-batch", "8"],
        d_req + ["--fixed-level", "--v7-weight", "0.0", "--mc-weight", "0.0", "--diff-weight", "1.0"],
        d_req + ["--fixed-level", "--v7-weight", "0.0", "--mc-weight", "1.0", "--mc-batch", "8", "--diff-weight", "0.0"],
        d_req + ["--fixed-level", "--mc-weight", "1.0", "--mc-batch", "0"],
        d_req + ["--fixed-level", "--mc-weight", "0.0", "--mc-batch", "8"],
        d_req + ["--fixed-level", "--mc-weight", "1.0", "--mc-batch", "512", "--batch-size", "512"],
        d_req + ["--fixed-level", "--mc-weight", "1.0", "--mc-batch", "509", "--batch-size", "512"],
        d_req + ["--fixed-level", "--mc-weight", "1.0", "--mc-batch", "20", "--batch-size", "30", "--k-pad", "3", "--diff-weight", "1.0"],
        d_req + ["--fixed-level", "--v7-weight", "0.0", "--mc-weight", "1.0", "--mc-batch", "8", "--diff-weight", "1.0", "--piece-diff-weight", "0.5"],
        d_req + ["--fixed-level", "--reset-value-head"],
        d_req + ["--fixed-level", "--freeze-trunk"],
    ):
        bad_a = d2.build_arg_parser().parse_args(bad_cli)
        try:
            d2.validate_distill_args(bad_a)
            raise AssertionError(f"Expected ValueError for {bad_cli}")
        except ValueError:
            pass

    device = torch.device("cpu")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Build init checkpoint with non-zero trunk & head weights; also verify reset_value_head zeroes all 4 tensors
        init_m = tp.build_tabula_rasa_model(
            "s", 100, 160, start_level=19, fixed_level=True, value_mode="next_piece",
            use_das_globals=False, das_encoding="none",
        )
        with torch.no_grad():
            init_m.head.base_logits.weight.fill_(0.05)
            init_m.head.base_logits.bias.fill_(0.25)
        init_sd = {k: v.clone() for k, v in init_m.state_dict().items()}
        reset_chk = copy.deepcopy(init_m)
        d2.reset_value_head(reset_chk)
        for t in (
            reset_chk.head.base_logits.weight,
            reset_chk.head.base_logits.bias,
            reset_chk.head.delta_logits.weight,
            reset_chk.head.delta_logits.bias,
        ):
            assert float(t.abs().max().item()) == 0.0
        init_ck = {
            "model_size": "s", "max_lines": 100, "num_bins": 160, "start_level": 19,
            "fixed_level": True, "base_lines": 0, "value_mode": "next_piece",
            "input_speed": "das_qt_rt18", "use_das_globals": False, "das_encoding": "none",
            "global_dim": 6, "stationary": False, "target_well": 9,
            "v_min": float(init_m.head.v_min), "v_max": float(init_m.head.v_max),
            "ema_state_dict": init_sd,
        }
        init_p = td_p / "init.pt"
        torch.save(init_ck, init_p)

        # Synthetic 4-game harvest with MC target = 16.0 Teq (vs neutral ~10.9 & v7 = 5.0) + mixed DAS
        # Include a poisoned low-DAS MC row (b_das=5, target=0.1) to prove full-DAS filtering excludes it!
        rng = np.random.default_rng(19)
        d_offsets = [0]
        b_rows, b_lines, b_level, b_das, b_v7, b_gid, b_cl, b_ch, b_mcv, b_mcp, b_mct = ([] for _ in range(11))
        d_imm, d_term, d_hit, d_sp, d_q2, d_q1, d_gid, d_cl, d_pp, d_dis = ([] for _ in range(10))
        for g in range(4):
            cl = 1 if g < 2 else 0
            for dec in range(8):
                pp = int(rng.integers(0, 7))
                for c in range(3):
                    r = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
                    r[19] = np.uint16((1 << (c % 10)))
                    v7 = np.full(7, 5.0 + 0.1 * c, dtype=np.float32)
                    q2 = float(v7 @ tp.NES_TRANSITION_PROB[pp])
                    is_lo = (c == 2)
                    b_rows.append(r); b_lines.append(10); b_level.append(19)
                    b_das.append(5 if is_lo else 16)
                    b_v7.append(v7); b_gid.append(g); b_cl.append(cl); b_ch.append(1 if c == 0 else 0)
                    b_mcv.append(1 if (cl == 1 and c in (0, 2)) else 0)
                    b_mcp.append(pp)
                    b_mct.append(0.1 if (cl == 1 and is_lo) else (16.0 if (cl == 1 and c == 0) else 0.0))
                    d_imm.append(0.0); d_term.append(0); d_hit.append(0); d_sp.append(0.0)
                    d_q2.append(q2); d_q1.append(q2)
                d_offsets.append(len(b_rows))
                d_gid.append(g); d_cl.append(cl); d_pp.append(pp); d_dis.append(0)
        data = {
            "d_offsets": np.asarray(d_offsets, dtype=np.int32),
            "b_rows": np.stack(b_rows),
            "b_lines": np.asarray(b_lines, dtype=np.int16),
            "b_level": np.asarray(b_level, dtype=np.uint8),
            "b_das": np.asarray(b_das, dtype=np.uint8),
            "b_v7": np.stack(b_v7),
            "b_game_id": np.asarray(b_gid, dtype=np.int32),
            "b_is_clean": np.asarray(b_cl, dtype=np.uint8),
            "b_is_chosen": np.asarray(b_ch, dtype=np.uint8),
            "b_mc_valid": np.asarray(b_mcv, dtype=np.uint8),
            "b_mc_piece": np.asarray(b_mcp, dtype=np.uint8),
            "b_mc_target": np.asarray(b_mct, dtype=np.float32),
            "d_imm_teq": np.asarray(d_imm, dtype=np.float32),
            "d_term": np.asarray(d_term, dtype=np.uint8),
            "d_hit_cap": np.asarray(d_hit, dtype=np.uint8),
            "d_seam_payout": np.asarray(d_sp, dtype=np.float32),
            "d_q2": np.asarray(d_q2, dtype=np.float32),
            "d_q1": np.asarray(d_q1, dtype=np.float32),
            "d_game_id": np.asarray(d_gid, dtype=np.int32),
            "d_is_clean": np.asarray(d_cl, dtype=np.uint8),
            "d_prev_piece": np.asarray(d_pp, dtype=np.uint8),
            "d_disagreed": np.asarray(d_dis, dtype=np.uint8),
        }
        # Synthetic full-DAS dead anchor to exercise the full 3-slice [main | mc | anchor] layout
        n_anc = 12
        anc_rows = np.full((n_anc, tp.BOARD_ROWS), 0x3FF, dtype=np.uint16)
        anc_data = {
            "b_rows": anc_rows,
            "b_lines": np.full(n_anc, 20, dtype=np.int16),
            "b_level": np.full(n_anc, 19, dtype=np.uint8),
            "b_das": np.full(n_anc, 16, dtype=np.uint8),
            "b_v7": np.zeros((n_anc, 7), dtype=np.float32),
            "b_v7_mask": np.ones((n_anc, 7), dtype=np.uint8),
            "b_is_burst": np.zeros(n_anc, dtype=np.uint8),
        }
        anc_p = td_p / "dead_anc.npz"
        np.savez(anc_p, **anc_data)

        args = d2.build_arg_parser().parse_args([
            "--run-name", "ut_mc_cal", "--harvest-path", "dummy.npz",
            "--init-ckpt", str(init_p), "--reset-value-head", "--freeze-trunk",
            "--model-size", "s", "--start-level", "19", "--fixed-level", "--max-lines", "100", "--num-bins", "160",
            "--input-speed", "das_qt_rt18", "--das-encoding", "none", "--target-well", "9",
            "--epochs", "1", "--max-steps", "40", "--batch-size", "28", "--k-pad", "3",
            "--v7-weight", "0.0", "--mc-weight", "1.0", "--mc-batch", "12", "--diff-weight", "1.0",
            "--anchor-npz", str(anc_p), "--anchor-dead-only", "--anchor-weight", "0.5", "--anchor-batch", "4",
            "--lr", "2e-2", "--lr-min", "2e-3", "--warmup-steps", "0", "--ema-decay", "0.9",
            "--eval-games", "0", "--val-frac", "0.25",
        ])
        d2.validate_distill_args(args)
        out_dir = td_p / "ut_mc_cal"
        out_dir.mkdir()
        summary = d2.train_distill(data, args, out_dir, device, init_ck=init_ck, init_skey="ema_state_dict", anchor_data=anc_data)
        # Low-DAS MC rows (8/16 per clean game) must be excluded -> only 8 train + 8 val MC boards survive
        assert summary["train_mc_boards"] == 8 and summary["val_mc_boards"] == 8
        rec0 = summary["history"][0]
        rec1 = summary["history"][-1]
        assert rec1["loss_v7"] == 0.0
        assert rec1["loss_mc"] > 0.0 and np.isfinite(rec1["loss_mc"])
        assert rec1["loss_anc"] > 0.0 and np.isfinite(rec1["loss_anc"])
        # Verify genuine upward MC scale climb toward 16.0 (val_mc_mae drops substantially from ep0!)
        assert rec1["val"]["val_mc_mae"] < rec0["val"]["val_mc_mae"] - 1.0, (
            f"Expected MC scale climb to drop val_mc_mae: ep0={rec0['val']['val_mc_mae']} ep1={rec1['val']['val_mc_mae']}"
        )
        # Verify trunk weights AND BatchNorm running stats are bit-exact frozen, while head updated!
        saved = torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=False)
        for sd_key in ("state_dict", "ema_state_dict"):
            sd = saved[sd_key]
            head_changed = False
            for k, v0 in init_sd.items():
                if k.startswith("head."):
                    if not torch.equal(sd[k], v0):
                        head_changed = True
                else:
                    assert torch.equal(sd[k], v0), f"Frozen trunk tensor {k} changed in {sd_key}!"
            assert head_changed, f"Expected head weights to update in {sd_key}"

        # Also exercise the use_diff=False + use_mc=True (else:) branch + invalid b_mc_target guard
        args_nodiff = d2.build_arg_parser().parse_args([
            "--run-name", "ut_mc_nodiff", "--harvest-path", "dummy.npz",
            "--model-size", "s", "--start-level", "19", "--fixed-level", "--max-lines", "100", "--num-bins", "160",
            "--input-speed", "das_qt_rt18", "--das-encoding", "none", "--target-well", "9",
            "--epochs", "1", "--max-steps", "2", "--batch-size", "20", "--k-pad", "3",
            "--v7-weight", "1.0", "--mc-weight", "0.5", "--mc-batch", "8", "--diff-weight", "0.0",
            "--eval-games", "0", "--val-frac", "0.25",
        ])
        d2.validate_distill_args(args_nodiff)
        out_nd = td_p / "ut_mc_nodiff"
        out_nd.mkdir()
        sum_nd = d2.train_distill(data, args_nodiff, out_nd, device)
        assert sum_nd["history"][-1]["loss_mc"] > 0.0 and np.isfinite(sum_nd["history"][-1]["loss_mc"])

        bad_data = dict(data)
        bad_data["b_mc_target"] = data["b_mc_target"].copy()
        bad_data["b_mc_target"][0] = -1.0
        try:
            d2.train_distill(bad_data, args_nodiff, out_nd, device)
            raise AssertionError("Expected ValueError for negative b_mc_target")
        except ValueError:
            pass


if __name__ == "__main__":
    test_rc_l_build_and_forward()
    test_7head_parity_and_danger_bursts()
    test_harvest_mc_conservation_and_distill_modes()
    test_cli_validation_and_guards()
    test_piece_diff_weight_smoke()
    test_offline_mc_head_calibration_and_guards()
    print("test_distill_2ply PASSED")
