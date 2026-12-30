#!/usr/bin/env python3
"""Unit tests for harvest_unified_230l.py, merge_harvest_files, and unified OOD/distill gates."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deep_search as ds  # noqa: E402
import distill_2ply as d2  # noqa: E402
import harvest_2ply_7head as h2  # noqa: E402
import harvest_unified_230l as hu  # noqa: E402
import train_pilot as tp  # noqa: E402


def _make_const_teachers(device: torch.device):
    """Creates constant-value teachers: m18=25.0 L18-Teq, m19=19.0 L19-Teq (=20.0 L18-Teq)."""
    m19 = tp.build_tabula_rasa_model(
        "s", 100, 64, start_level=19, fixed_level=False, base_lines=130, value_mode="next_piece"
    ).to(device)
    with torch.no_grad():
        m19.head.base_logits.weight.zero_()
        m19.head.delta_logits.weight.zero_()
        p19 = m19.head.target_probs(torch.tensor([19.0])).squeeze(0).clamp(min=1e-6)
        m19.head.base_logits.bias.copy_(torch.log(p19))
    m19.eval()

    seam_max = float(m19.head.v_max) * (hu.L19_UNIT / hu.L18_UNIT)
    m18 = tp.build_tabula_rasa_model(
        "s", 130, 64, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece", seam_max_teq=seam_max
    ).to(device)
    with torch.no_grad():
        m18.head.base_logits.weight.zero_()
        m18.head.delta_logits.weight.zero_()
        p18 = m18.head.target_probs(torch.tensor([25.0])).squeeze(0).clamp(min=1e-6)
        m18.head.base_logits.bias.copy_(torch.log(p18))
    m18.eval()
    return m18, m19, seam_max


def test_stitched_eval_scale_and_cross_seam():
    """Verifies m18 (<130) vs m19*(20/19) (>=130), spawn-dead masking, and cross-seam 2-ply targets."""
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)
    m18, m19, _ = _make_const_teachers(device)

    # 3 boards: (0) L=60 live -> 25.0, (1) L=130 live -> 1.0 + 19.0*(20/19) = 21.0, (2) L=130 spawn-blocked -> 0.0
    rows = np.zeros((3, tp.BOARD_ROWS), dtype=np.uint16)
    rows[2, 0] = np.uint16(0x078)
    piece = np.array([0, 0, 0], dtype=np.uint8)
    lines = np.array([60, 130, 130], dtype=np.int32)
    level = np.array([18, 19, 19], dtype=np.int32)
    rew = np.array([0.0, 22800.0, 0.0], dtype=np.float32)
    term = np.array([0, 0, 0], dtype=np.uint8)
    hit = np.array([0, 0, 0], dtype=np.uint8)
    stats = ds.SearchStats()
    q = hu.eval_stitched_candidates_q(
        lib, m18, m19, fe, rows, piece, lines, level, rew, term, hit,
        device=device, max_batch=64, use_bf16=False, stats=stats, ply_idx=0,
    )
    assert abs(float(q[0]) - 25.0) < 0.25, f"Expected ~25.0 on L=60, got {q[0]}"
    assert abs(float(q[1]) - 21.0) < 0.25, f"Expected 1.0 + 19*(20/19) = 21.0 on L=130, got {q[1]}"
    assert abs(float(q[2]) - 0.0) < 1e-5, f"Expected 0.0 on spawn-blocked L=130, got {q[2]}"

    # Explicit cross-seam 2-ply test: board at L=128 with 2 almost-full rows (col 9 open).
    # Find a seed that deals an I-piece (so vertical col-9 placement clears 2 lines: L=128 -> 130,
    # level 18 -> 19), verifying ply-2 children are evaluated by m19*(20/19) (~20.0 L18-Teq)
    # rather than m18 (~25.0 L18-Teq).
    seam_board = np.zeros((1, tp.BOARD_ROWS), dtype=np.uint16)
    seam_board[0, 18] = np.uint16(0x3FE)  # 9 cells filled, col 9 empty
    seam_board[0, 19] = np.uint16(0x3FE)
    with tp.CppBatchEnv(
        lib, 1, max_lines=230, max_pieces=10, seed_frac=0.0, seed=999,
        start_level=18, fixed_level=False, base_lines=0,
    ) as env:
        total = 0
        cross_idx = np.empty(0, dtype=np.int64)
        for s_try in range(990, 1050):
            env.reset_from_boards(
                s_try, seam_board, np.array([128], dtype=np.int32),
                np.array([18], dtype=np.int32), np.array([0], dtype=np.uint8),
            )
            total = env.expand()
            cross_idx = np.flatnonzero(env.lines[:total] >= 130)
            if cross_idx.size > 0:
                break
        assert cross_idx.size > 0, "Expected at least one cross-seam candidate from L=128"
        _, _, records = hu.compute_unified_2ply_k5_with_7head(
            lib, env, total, m18, m19, fe,
            k1=total, v_max_unified=70.0, device=device, max_batch=256, use_bf16=False,
            max_parents_chunk=64, stats=ds.SearchStats(),
        )
        assert len(records) == 1
        _, cands, v7_g = records[0]
        checked_cross = False
        checked_pre = False
        for j, ci in enumerate(cands):
            l_after = int(env.lines[int(ci)])
            v_mean = float(v7_g[j].mean())
            if l_after >= 130:
                # Ply-2 children are at L>=130 -> evaluated by m19*(20/19) ≈ 20.0 (+ tiny clear reward)
                assert 19.5 < v_mean < 21.0, f"Cross-seam child at L={l_after} got v7={v_mean}, expected ~20.0"
                checked_cross = True
            elif l_after < 130:
                # Non-crossing child stays at L<130 -> ply-2 children stay in m18 (~25.0)
                assert 24.5 < v_mean < 26.0, f"Pre-seam child at L={l_after} got v7={v_mean}, expected ~25.0"
                checked_pre = True
        assert checked_cross and checked_pre, "Expected both crossing and non-crossing candidates in L=128 test"

    # End-to-end mini unified harvest with exploratory 6th candidate + burst-move inclusion
    data, meta = hu.harvest_unified_230l(
        lib, m18, m19, fe,
        clean_games=2, danger_games=2, batch_games=2, k1=5, max_pieces=120, num_bins=64,
        seed=12345, device=device, max_batch=256, use_bf16=False, max_parents_chunk=64,
        extra_rand_prob=1.0, include_burst_cand=True,
    )
    assert meta["max_lines"] == 230 and meta["rem_horizon"] == 230 and meta["seam_ckpt"] == ""
    assert meta["max_cands_per_decision"] == 6, f"Expected 6-cand decisions, got {meta['max_cands_per_decision']}"
    assert int(data["b_rows"].shape[0]) > 0
    assert bool(np.all(data["d_seam_payout"] == 0.0))

    # Also verify 5-cand shard merges cleanly with 6-cand shard and requires --k-pad >= 6
    data_k5, meta_k5 = hu.harvest_unified_230l(
        lib, m18, m19, fe,
        clean_games=2, danger_games=0, batch_games=2, k1=5, max_pieces=120, num_bins=64,
        seed=22345, device=device, max_batch=256, use_bf16=False, max_parents_chunk=64,
        extra_rand_prob=0.0, include_burst_cand=False,
    )
    assert meta_k5["max_cands_per_decision"] == 5

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        h_p = td_p / "u230.npz"
        h2.save_harvest_atomic(h_p, data, meta)
        # --k-pad 5 must be rejected upfront for a 6-cand harvest
        bad_kpad_args = d2.build_arg_parser().parse_args([
            "--run-name", "u230_bad_kpad", "--harvest-path", str(h_p), "--out-dir", str(td_p),
            "--model-size", "s", "--arm-name", "warm_c0", "--target-well", "0",
            "--start-level", "18", "--no-fixed-level", "--base-lines", "0",
            "--max-lines", "230", "--rem-horizon", "230", "--num-bins", "64",
            "--epochs", "1", "--batch-size", "32", "--k-pad", "5",
            "--diff-weight", "6.0", "--eval-games", "0", "--seed", "77",
        ])
        try:
            d2.validate_harvest_meta(meta, bad_kpad_args, seam_max_teq=0.0, seam_ckpt_path=None)
            raise AssertionError("Expected validate_harvest_meta to reject --k-pad 5 on 6-cand harvest")
        except ValueError:
            pass

        args = d2.build_arg_parser().parse_args([
            "--run-name", "u230_unit", "--harvest-path", str(h_p), "--out-dir", str(td_p),
            "--model-size", "s", "--arm-name", "warm_c0", "--target-well", "0",
            "--start-level", "18", "--no-fixed-level", "--base-lines", "0",
            "--max-lines", "230", "--rem-horizon", "230", "--num-bins", "64",
            "--epochs", "1", "--batch-size", "36", "--k-pad", "6",
            "--diff-weight", "6.0", "--eval-games", "0", "--seed", "77",
        ])
        d2.validate_distill_args(args)
        d2.validate_harvest_meta(meta, args, seam_max_teq=0.0, seam_ckpt_path=None)
        (td_p / "u230_unit").mkdir(parents=True, exist_ok=True)
        summary = d2.train_distill(data, args, td_p / "u230_unit", device)
        ood_keys = set(summary["history"][0]["ood_by_line"].keys())
        assert ood_keys == {"L0", "L60", "L130", "L190"}, f"Unexpected unified OOD keys: {ood_keys}"

        # Verify 5-cand + 6-cand mixed merge produces max_cands_per_decision == 6, rejects k_pad=5, and trains cleanly
        h_k5 = td_p / "u230_k5.npz"
        h2.save_harvest_atomic(h_k5, data_k5, meta_k5)
        mix_out = td_p / "merged_k5_k6.npz"
        mix_meta = h2.merge_harvest_files([h_k5, h_p], mix_out)
        assert mix_meta["max_cands_per_decision"] == 6
        assert "regime_stats" in mix_meta
        d2.validate_harvest_meta(mix_meta, args, seam_max_teq=0.0, seam_ckpt_path=None)
        try:
            d2.validate_harvest_meta(mix_meta, bad_kpad_args, seam_max_teq=0.0, seam_ckpt_path=None)
            raise AssertionError("Expected mixed k5+k6 merge to reject --k-pad 5")
        except ValueError:
            pass
        with np.load(mix_out, allow_pickle=False) as zm_mix:
            mix_data = {k: np.array(zm_mix[k], copy=True) for k in zm_mix.files}
        (td_p / "u230_mix_train").mkdir(parents=True, exist_ok=True)
        mix_args = copy.deepcopy(args)
        mix_args.run_name = "u230_mix_train"
        mix_args.harvest_path = str(mix_out)
        d2.train_distill(mix_data, mix_args, td_p / "u230_mix_train", device)

        # Verify isolated include_burst_cand=True (with extra_rand_prob=0.0) on harvest_2ply_7head
        # guarantees burst moves outside top-k1 are included
        _, m_burst = h2.harvest_2ply_7head(
            lib, m18, fe, clean_games=0, danger_games=2, batch_games=2, k1=5,
            max_lines=130, max_pieces=80, start_level=18, fixed_level=False,
            value_mode="next_piece", seed=77701, device=device, max_batch=256,
            use_bf16=False, max_parents_chunk=64, base_lines=0, rem_horizon=230,
            danger_burst_prob=1.0, danger_burst_min_start=1, danger_burst_max_start=4,
            danger_burst_min_len=12, danger_burst_max_len=15, danger_clean_burst_frac=1.0,
            danger_burst_styles="2style",
            extra_rand_prob=0.0, include_burst_cand=True,
        )
        assert m_burst["include_burst_cand"] is True and m_burst["extra_rand_prob"] == 0.0
        assert m_burst["max_cands_per_decision"] == 6, (
            f"Expected isolated include_burst_cand to produce 6-cand burst decisions, got {m_burst['max_cands_per_decision']}"
        )
        # Verify CLI validation rejects invalid --extra-rand-prob values on both harvesters
        for bad_val in ("-0.1", "1.1", "nan", "inf"):
            try:
                h2.validate_harvest_args(h2.build_arg_parser().parse_args([
                    "--teacher-ckpt", "x.pt", "--teacher-model-size", "s", "--out-path", "o.npz",
                    "--no-fixed-level", "--max-lines", "130", "--num-bins", "64",
                    "--extra-rand-prob", bad_val,
                ]))
                raise AssertionError(f"h2 failed to reject --extra-rand-prob {bad_val}")
            except ValueError:
                pass
            try:
                hu.validate_unified_args(hu.build_arg_parser().parse_args([
                    "--l18-ckpt", "a.pt", "--l19-ckpt", "b.pt", "--out-path", "o.npz",
                    "--extra-rand-prob", bad_val,
                ]))
                raise AssertionError(f"hu failed to reject --extra-rand-prob {bad_val}")
            except ValueError:
                pass
        # Verify Python API rejects extra_rand_prob > 0 with rng=None
        try:
            with tp.CppBatchEnv(lib, 1, 130, 10, seed_frac=0.0, seed=1, start_level=18, fixed_level=False) as env_r:
                tot_r = env_r.expand()
                h2.compute_2ply_k5_with_7head(
                    lib, env_r, tot_r, m18, fe, k1=5, max_lines=130, start_level=18,
                    fixed_level=False, score_unit=hu.L18_UNIT, device=device, max_batch=64,
                    use_bf16=False, value_mode="next_piece", dedup=True, max_parents_chunk=64,
                    stats=ds.SearchStats(), extra_rand_prob=0.5, rng=None,
                )
            raise AssertionError("Expected ValueError for extra_rand_prob > 0 with rng=None")
        except ValueError:
            pass

        # Verify --init-weights-kind != auto without --init-ckpt is rejected
        bad_args = d2.build_arg_parser().parse_args([
            "--run-name", "bad_iwk", "--harvest-path", str(h_p), "--out-dir", str(td_p),
            "--model-size", "s", "--init-weights-kind", "online",
            "--start-level", "18", "--no-fixed-level", "--base-lines", "0",
            "--max-lines", "230", "--rem-horizon", "230", "--num-bins", "64", "--eval-games", "0",
        ])
        try:
            d2.validate_distill_args(bad_args)
            raise AssertionError("Expected validate_distill_args to reject --init-weights-kind without --init-ckpt")
        except ValueError:
            pass

        # Verify merge_harvest_files rejects overlapping seeds
        h_dup = td_p / "u230_dup.npz"
        h2.save_harvest_atomic(h_dup, data, meta)
        try:
            h2.merge_harvest_files([h_p, h_dup], td_p / "bad_merge.npz")
            raise AssertionError("Expected merge_harvest_files to reject overlapping seeds")
        except ValueError:
            pass

        # Verify merge_harvest_files succeeds with disjoint seeds, tracks seed_shards, and catches eval-seed collision
        meta2 = copy.deepcopy(meta)
        meta2["seed"] = 555001
        h_p2 = td_p / "u230_2.npz"
        h2.save_harvest_atomic(h_p2, data, meta2)
        m_out = td_p / "merged.npz"
        m_meta = h2.merge_harvest_files([h_p, h_p2], m_out)
        assert m_meta["total_boards"] == 2 * meta["total_boards"]
        assert m_meta["total_decisions"] == 2 * meta["total_decisions"]
        assert len(m_meta["seed_shards"]) == 2
        with np.load(m_out, allow_pickle=False) as zm:
            assert int(zm["d_offsets"][-1]) == m_meta["total_boards"]
            assert len(np.unique(zm["d_game_id"])) == 2 * len(np.unique(data["d_game_id"]))

        # Validate merged metadata passes with disjoint eval-seed and rejects shard-2 eval-seed collision
        d2.validate_harvest_meta(m_meta, args, seam_max_teq=0.0, seam_ckpt_path=None)
        collide_args = copy.deepcopy(args)
        collide_args.eval_games = 10
        collide_args.eval_seed = 555001
        try:
            d2.validate_harvest_meta(m_meta, collide_args, seam_max_teq=0.0, seam_ckpt_path=None)
            raise AssertionError("Expected validate_harvest_meta to catch shard-2 eval_seed collision")
        except ValueError:
            pass

        # Unconditional single-unified-teacher (--unified-ckpt / m19=None) scale, masking, CLI & merge tests
        mu_const = tp.build_tabula_rasa_model(
            "s", 230, 64, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
        ).to(device)
        with torch.no_grad():
            mu_const.head.base_logits.weight.zero_()
            mu_const.head.delta_logits.weight.zero_()
            pu = mu_const.head.target_probs(torch.tensor([25.0])).squeeze(0).clamp(min=1e-6)
            mu_const.head.base_logits.bias.copy_(torch.log(pu))
        mu_const.eval()

        # Verify exact L18-Teq scaling across L=60 and L=130 (no 20/19 rescaling!), spawn-blocked, dead, cap
        u_rows = np.zeros((5, tp.BOARD_ROWS), dtype=np.uint16)
        u_rows[2, 0] = np.uint16(0x078)
        u_q = hu.eval_stitched_candidates_q(
            lib, mu_const, None, fe, u_rows,
            np.zeros(5, dtype=np.uint8),
            np.array([60, 130, 130, 190, 230], dtype=np.int32),
            np.array([18, 19, 19, 25, 29], dtype=np.int32),
            np.array([0.0, 22800.0, 0.0, 0.0, 34800.0], dtype=np.float32),
            np.array([0, 0, 0, 1, 1], dtype=np.uint8),
            np.array([0, 0, 0, 0, 1], dtype=np.uint8),
            device=device, max_batch=64, use_bf16=False, stats=ds.SearchStats(), ply_idx=0,
        )
        assert abs(float(u_q[0]) - 25.0) < 0.25, f"Unified L=60 expected ~25.0, got {u_q[0]}"
        assert abs(float(u_q[1]) - 26.0) < 0.25, f"Unified L=130+1Teq expected ~26.0 (no 20/19 scale), got {u_q[1]}"
        assert abs(float(u_q[2]) - 0.0) < 1e-5, f"Unified spawn-blocked expected 0.0, got {u_q[2]}"
        assert abs(float(u_q[3]) - float(tp.DEAD_SPAWN_TIEBREAK)) < 1e-7
        assert abs(float(u_q[4]) - (34800.0 / hu.L18_UNIT)) < 1e-4

        l19_ck = td_p / "l19.pt"
        l18_ck = td_p / "l18.pt"
        u230_ck = td_p / "u230.pt"
        u230_ck2 = td_p / "u230_other.pt"
        torch.save({
            "model_size": "s", "max_lines": 100, "num_bins": 64, "start_level": 19,
            "fixed_level": False, "base_lines": 130, "rem_horizon": 100, "value_mode": "next_piece",
            "ema_state_dict": m19.state_dict(), "state_dict": m19.state_dict(),
        }, l19_ck)
        torch.save({
            "model_size": "s", "max_lines": 130, "num_bins": 64, "start_level": 18,
            "fixed_level": False, "base_lines": 0, "rem_horizon": 230, "value_mode": "next_piece",
            "seam_ckpt": str(l19_ck),
            "ema_state_dict": m18.state_dict(), "state_dict": m18.state_dict(),
        }, l18_ck)
        u_payload = {
            "model_size": "s", "max_lines": 230, "num_bins": 64, "start_level": 18,
            "fixed_level": False, "base_lines": 0, "rem_horizon": 230, "value_mode": "next_piece",
            "target_well": 0,
            "ema_state_dict": mu_const.state_dict(), "state_dict": mu_const.state_dict(),
        }
        torch.save(u_payload, u230_ck)
        torch.save(u_payload, u230_ck2)

        for bad_hu in (
            ["--unified-ckpt", str(u230_ck), "--l18-ckpt", str(l18_ck), "--l19-ckpt", str(l19_ck), "--out-path", str(td_p / "x.npz")],
            ["--unified-ckpt", str(u230_ck), "--l18-ckpt", str(l18_ck), "--out-path", str(td_p / "x.npz")],
            ["--unified-ckpt", str(u230_ck), "--l19-ckpt", str(l19_ck), "--out-path", str(td_p / "x.npz")],
            ["--l18-ckpt", str(l18_ck), "--out-path", str(td_p / "x.npz")],
            ["--l19-ckpt", str(l19_ck), "--out-path", str(td_p / "x.npz")],
            ["--out-path", str(td_p / "x.npz")],
            ["--unified-ckpt", str(u230_ck), "--out-path", str(td_p / "x.npz"), "--l19-danger-frac", "-0.1"],
            ["--unified-ckpt", str(u230_ck), "--out-path", str(td_p / "x.npz"), "--l19-danger-frac", "1.1"],
            ["--unified-ckpt", str(u230_ck), "--out-path", str(td_p / "x.npz"), "--l19-danger-frac", "nan"],
        ):
            try:
                hu.validate_unified_args(hu.build_arg_parser().parse_args(bad_hu))
                raise AssertionError(f"Expected ValueError for {bad_hu}")
            except ValueError:
                pass

        uni_h_out = td_p / "uni_single_harvest.npz"
        hu.main([
            "--unified-ckpt", str(u230_ck), "--out-path", str(uni_h_out),
            "--clean-games", "2", "--danger-games", "2", "--batch-games", "2",
            "--k1", "5", "--max-pieces", "120", "--num-bins", "64",
            "--extra-rand-prob", "0.35", "--include-burst-cand", "--l19-danger-frac", "0.40", "--seed", "88001",
        ])
        assert uni_h_out.is_file() and uni_h_out.with_suffix(".meta.json").is_file()
        uh_meta = json.loads(uni_h_out.with_suffix(".meta.json").read_text())
        assert uh_meta["unified_ckpt"] == str(u230_ck.resolve())
        assert uh_meta["l19_danger_frac"] == 0.40
        assert "l18_ckpt" not in uh_meta and uh_meta["total_boards"] > 0
        d2.validate_harvest_meta(uh_meta, args, seam_max_teq=0.0, seam_ckpt_path=None)

        # Verify merge_harvest_files rejects mismatched unified_ckpt shards
        uni_h_out2 = td_p / "uni_single_harvest2.npz"
        uh_meta2 = copy.deepcopy(uh_meta)
        uh_meta2["seed"] = 98001
        uh_meta2["unified_ckpt"] = str(u230_ck2.resolve())
        with np.load(uni_h_out, allow_pickle=False) as zu:
            h2.save_harvest_atomic(uni_h_out2, {k: zu[k] for k in zu.files}, uh_meta2)
        try:
            h2.merge_harvest_files([uni_h_out, uni_h_out2], td_p / "bad_uni_merge.npz")
            raise AssertionError("Expected merge_harvest_files to reject mismatched unified_ckpt shards")
        except ValueError:
            pass

        # End-to-end MCTS harvest (3-style bursts + include_burst_cand + extra_rand_prob=1.0)
        # -> merge_harvest_files guards -> distill_2ply 1-epoch smoke load
        mcts_h_out = td_p / "mcts_clean_dgr.npz"
        hu.main([
            "--unified-ckpt", str(u230_ck), "--out-path", str(mcts_h_out),
            "--search-mode", "mcts", "--mcts-sims", "20", "--mcts-k-root", "8",
            "--mcts-c-puct", "1.0", "--mcts-prior-temp", "0.20", "--mcts-backup", "max",
            "--clean-games", "2", "--danger-games", "2", "--batch-games", "2",
            "--k1", "5", "--max-pieces", "120", "--num-bins", "64",
            "--danger-burst-styles", "3style", "--extra-rand-prob", "1.0",
            "--include-burst-cand", "--l19-danger-frac", "0.40", "--seed", "920001",
        ])
        assert mcts_h_out.is_file() and mcts_h_out.with_suffix(".meta.json").is_file()
        mh_meta = json.loads(mcts_h_out.with_suffix(".meta.json").read_text())
        assert mh_meta["search_mode"] == "mcts" and mh_meta["mcts_sims"] == 20
        assert mh_meta["mcts_k_root"] == 8 and mh_meta["k1"] == 5
        assert mh_meta["danger_burst_styles"] == "3style"
        assert "floor_leaves_per_move" in mh_meta and "mcts_diag" in mh_meta
        d2.validate_harvest_meta(mh_meta, args, seam_max_teq=0.0, seam_ckpt_path=None)

        # Reject merging 2ply shard with mcts shard
        try:
            h2.merge_harvest_files([uni_h_out, mcts_h_out], td_p / "bad_2ply_mcts_merge.npz")
            raise AssertionError("Expected merge_harvest_files to reject 2ply + mcts merge")
        except ValueError:
            pass
        # Verify saved MCTS .npz algebraic parity, terminal zeroing, and clean mc_target conservation
        with np.load(mcts_h_out, allow_pickle=False) as zm_check:
            mc_d = {k: np.array(zm_check[k], copy=True) for k in zm_check.files}
        offs_mc = mc_d["d_offsets"]
        for di in range(offs_mc.size - 1):
            s0, e0 = int(offs_mc[di]), int(offs_mc[di + 1])
            probs_d = tp.NES_TRANSITION_PROB[int(mc_d["d_prev_piece"][di])]
            for ci in range(s0, e0):
                if mc_d["d_term"][ci] != 0:
                    assert np.all(mc_d["b_v7"][ci] == 0.0)
                else:
                    q_alg = float(mc_d["d_imm_teq"][ci]) + float(np.dot(mc_d["b_v7"][ci].astype(np.float64), probs_d.astype(np.float64)))
                    assert abs(q_alg - float(mc_d["d_q2"][ci])) < 1e-4
            if mc_d["d_is_clean"][di] == 1:
                assert int(mc_d["b_is_chosen"][s0:e0].sum()) == 1
        assert np.all(mc_d["b_mcts_visits"] >= 0)
        assert np.all(mc_d["b_mcts_npiece_pre"] >= 0)

        # Reject invalid CLI & Python API mode combinations
        for bad_cli in (
            ["--unified-ckpt", str(u230_ck), "--out-path", str(td_p / "x.npz"), "--search-mode", "2ply", "--danger-burst-styles", "3style"],
            ["--unified-ckpt", str(u230_ck), "--out-path", str(td_p / "x.npz"), "--search-mode", "2ply", "--mcts-sims", "-1"],
            ["--unified-ckpt", str(u230_ck), "--out-path", str(td_p / "x.npz"), "--search-mode", "2ply", "--danger-clean-frac", "nan"],
        ):
            try:
                hu.validate_unified_args(hu.build_arg_parser().parse_args(bad_cli))
                raise AssertionError(f"Expected ValueError for {bad_cli}")
            except ValueError:
                pass
        try:
            hu.harvest_unified_230l(
                lib, mu_const, None, fe, clean_games=1, danger_games=0, batch_games=1,
                k1=5, max_pieces=120, num_bins=64, seed=1, device=device, max_batch=64,
                use_bf16=False, max_parents_chunk=64,
                search_mode="mcts", danger_burst_styles="2style", include_burst_cand=True,
            )
            raise AssertionError("Expected ValueError for mcts+2style+include_burst_cand in Python API")
        except ValueError:
            pass
        try:
            hu.harvest_unified_230l(
                lib, mu_const, None, fe, clean_games=1, danger_games=0, batch_games=1,
                k1=5, max_pieces=120, num_bins=64, seed=1, device=device, max_batch=64,
                use_bf16=False, max_parents_chunk=64, search_mode="mcts", fp16_trunk=True,
            )
            raise AssertionError("Expected ValueError for fp16_trunk mismatch in Python API")
        except ValueError:
            pass

        # Unit-test _pick_3style_burst_moves_local (styles 0/1/2 + early stop + all-terminal)
        with tp.CppBatchEnv(lib, 3, 230, 50, seed_frac=0.0, seed=321, start_level=18, fixed_level=False) as env_3s:
            env_3s.expand()
            b_ends = np.array([10, 10, 10], dtype=np.int32)
            picks_3s = hu._pick_3style_burst_moves_local(
                env_3s,
                np.array([True, True, True]),
                np.array([0, 1, 2], dtype=np.int8),
                np.array([1, 1, 20], dtype=np.int32),  # styles 0 & 1 should early-stop at target_h=1
                b_ends,
                np.array([2, 2, 2], dtype=np.int32),
                np.random.default_rng(7),
            )
            for gi in range(3):
                cnt_g = int(env_3s.offsets[gi + 1] - env_3s.offsets[gi])
                assert 0 <= int(picks_3s[gi]) < cnt_g
            assert int(b_ends[0]) == 3 and int(b_ends[1]) == 3 and int(b_ends[2]) == 10

        # Reject merging mismatched mcts_sims, mcts_k_root, mcts_c_puct, mcts_prior_temp, mcts_backup, fp16_trunk, or missing b_mcts_visits
        mcts_h_bad = td_p / "mcts_bad.npz"
        for bad_key, bad_val in (
            ("mcts_sims", 50),
            ("mcts_k_root", 10),
            ("mcts_c_puct", 2.0),
            ("mcts_prior_temp", 0.5),
            ("mcts_backup", "mean"),
            ("fp16_trunk", True),
        ):
            mh_bad_meta = copy.deepcopy(mh_meta)
            mh_bad_meta["seed"] = 930001
            mh_bad_meta[bad_key] = bad_val
            with np.load(mcts_h_out, allow_pickle=False) as zm_m:
                h2.save_harvest_atomic(mcts_h_bad, {k: zm_m[k] for k in zm_m.files}, mh_bad_meta)
            try:
                h2.merge_harvest_files([mcts_h_out, mcts_h_bad], td_p / "bad_mcts_merge.npz")
                raise AssertionError(f"Expected merge_harvest_files to reject mismatched {bad_key}")
            except ValueError:
                pass
        mh_miss_meta = copy.deepcopy(mh_meta)
        mh_miss_meta["seed"] = 930009
        with np.load(mcts_h_out, allow_pickle=False) as zm_m:
            h2.save_harvest_atomic(
                mcts_h_bad, {k: zm_m[k] for k in zm_m.files if k != "b_mcts_visits"}, mh_miss_meta
            )
        try:
            h2.merge_harvest_files([mcts_h_out, mcts_h_bad], td_p / "bad_mcts_miss.npz")
            raise AssertionError("Expected merge_harvest_files to reject MCTS shard missing b_mcts_visits")
        except ValueError:
            pass
        # Accept merging matching MCTS shards & verify optional arrays + recomputed mcts_diag preserved
        mcts_h_ok = td_p / "mcts_ok2.npz"
        mh_ok_meta = copy.deepcopy(mh_meta)
        mh_ok_meta["seed"] = 940001
        with np.load(mcts_h_out, allow_pickle=False) as zm_m:
            h2.save_harvest_atomic(mcts_h_ok, {k: zm_m[k] for k in zm_m.files}, mh_ok_meta)
        mcts_merged = td_p / "mcts_merged.npz"
        mm_meta = h2.merge_harvest_files([mcts_h_out, mcts_h_ok], mcts_merged)
        assert mm_meta["search_mode"] == "mcts" and mm_meta["mcts_sims"] == 20
        assert "mcts_diag" in mm_meta and "floor_leaves_per_move_shard_mean" in mm_meta
        with np.load(mcts_merged, allow_pickle=False) as zmm:
            assert "b_mcts_visits" in zmm.files and "b_mcts_npiece_pre" in zmm.files
            assert int(zmm["b_mcts_visits"].shape[0]) == mm_meta["total_boards"]
            mcts_data_loaded = {k: np.array(zmm[k], copy=True) for k in zmm.files}

        # Smoke test distill_2ply 1-epoch load on merged MCTS harvest
        mcts_d_args = copy.deepcopy(args)
        mcts_d_args.run_name = "mcts_distill_smoke"
        mcts_d_args.harvest_path = str(mcts_merged)
        (td_p / "mcts_distill_smoke").mkdir(parents=True, exist_ok=True)
        mcts_sum = d2.train_distill(mcts_data_loaded, mcts_d_args, td_p / "mcts_distill_smoke", device)
        assert mcts_sum["completed_epochs"] == 1
        assert np.isfinite(mcts_sum["history"][-1]["val"]["val_v7_mae"])

        # Smoke test scratch/benchmark_stitched_18to29.py (stitched 1ply+2ply_k5 and unified 1ply+2ply_k5 + compare-npz)
        bench_path = Path(
            "/Users/gregcannon/.gemini/antigravity/brain/1e4bad80-c03f-4551-b5cd-d4e425e1ed38/scratch/benchmark_stitched_18to29.py"
        )
        if bench_path.exists():
            spec = importlib.util.spec_from_file_location("benchmark_stitched_18to29", bench_path)
            assert spec is not None and spec.loader is not None
            bm = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(bm)

            s_json = td_p / "stitched.json"
            s_npz = td_p / "stitched.npz"
            u_json = td_p / "unified.json"
            bm.main([
                "--mode", "stitched", "--l18-ckpt", str(l18_ck), "--l19-ckpt", str(l19_ck),
                "--search-mode", "2ply_k5", "--games", "2", "--seed", "777",
                "--out-json", str(s_json), "--out-npz", str(s_npz),
            ])
            bm.main([
                "--mode", "unified", "--unified-ckpt", str(u230_ck),
                "--search-mode", "2ply_k5", "--games", "2", "--seed", "777",
                "--out-json", str(u_json), "--compare-npz", str(s_npz),
            ])
            uj = json.loads(u_json.read_text())
            assert uj["paired_vs_compare"]["pairing_scope"] == "l18_paired_l19_independent_rng"
            assert not np.isnan(uj["full_se"]) and not np.isnan(uj["l19_cond_se"])

    print("test_unified_230l PASSED")


def test_load_validated_teacher_das_guards() -> None:
    """Verifies _load_validated_teacher handles das_qt/scalar1/legacy4 and rejects mismatches."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        m_s1 = tp.build_tabula_rasa_model(
            "rc_s", max_lines=100, num_bins=64, start_level=19, fixed_level=False,
            base_lines=130, value_mode="next_piece", use_das_globals=True, das_encoding="scalar1",
        )
        ck_s1 = td_p / "s1.pt"
        tp.atomic_torch_save({
            "model_size": "rc_s", "max_lines": 100, "num_bins": 64, "start_level": 19,
            "fixed_level": False, "base_lines": 130, "rem_horizon": 100, "value_mode": "next_piece",
            "input_speed": "das_qt", "use_das_globals": True, "global_dim": 7, "das_encoding": "scalar1",
            "v_min": float(m_s1.head.v_min), "v_max": float(m_s1.head.v_max),
            "ema_state_dict": m_s1.state_dict(), "state_dict": m_s1.state_dict(),
        }, ck_s1)
        loaded, _, _ = hu._load_validated_teacher(
            ck_s1, expected_start_level=19, expected_max_lines=100, expected_base_lines=130,
            expected_rem_horizon=100, expected_seam_ckpt=None, input_speed="das_qt",
            weights_kind="ema", device=torch.device("cpu"),
        )
        assert loaded.global_dim == 7

        # Reject input_speed mismatch
        try:
            hu._load_validated_teacher(
                ck_s1, expected_start_level=19, expected_max_lines=100, expected_base_lines=130,
                expected_rem_horizon=100, expected_seam_ckpt=None, input_speed="10hz",
                weights_kind="ema", device=torch.device("cpu"),
            )
            raise AssertionError("Expected ValueError on input_speed mismatch")
        except ValueError:
            pass

        # Reject bogus global_dim=6 with use_das_globals=True
        ck_bad_gd = td_p / "bad_gd.pt"
        tp.atomic_torch_save({
            "model_size": "rc_s", "max_lines": 100, "num_bins": 64, "start_level": 19,
            "fixed_level": False, "base_lines": 130, "rem_horizon": 100, "value_mode": "next_piece",
            "input_speed": "das_qt", "use_das_globals": True, "global_dim": 6,
            "ema_state_dict": m_s1.state_dict(), "state_dict": m_s1.state_dict(),
        }, ck_bad_gd)
        try:
            hu._load_validated_teacher(
                ck_bad_gd, expected_start_level=19, expected_max_lines=100, expected_base_lines=130,
                expected_rem_horizon=100, expected_seam_ckpt=None, input_speed="das_qt",
                weights_kind="ema", device=torch.device("cpu"),
            )
            raise AssertionError("Expected ValueError on invalid global_dim=6 for das_qt")
        except ValueError:
            pass
    print("test_load_validated_teacher_das_guards PASSED")


if __name__ == "__main__":
    test_stitched_eval_scale_and_cross_seam()
    test_load_validated_teacher_das_guards()
