#!/usr/bin/env python3
"""Unit tests for Phase 3 Deep-Search Engines: Uniform Expectimax, CRN Rollouts, and C++ Chance MCTS."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chance_mcts_search as cmcts  # noqa: E402
import crn_rollout_search as crn  # noqa: E402
import deep_search as ds  # noqa: E402
import train_pilot as tp  # noqa: E402


def _make_test_model(seed: int = 42) -> tp.ConvRowTransformer:
    torch.manual_seed(seed)
    m = tp.build_tabula_rasa_model(
        "rc_pico", max_lines=230, num_bins=64,
        start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece",
    )
    with torch.no_grad():
        m.head.base_logits.weight.normal_(0.0, 0.25)
        m.head.delta_logits.weight.normal_(0.0, 0.10)
    m.eval()
    return m


def test_crn_d1_r1_exact_2ply_equivalence() -> None:
    lib = tp.load_env_lib()
    crn.bind_single_piece_expand(lib)
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = _make_test_model(101).to(device)
    score_unit = tp.score_unit_for_level(18)

    cfg_2ply = ds.DeepSearchConfig(name="2ply_k5", depth=2, k1=5, dedup=True, max_parents_chunk=64)
    cfg_crn1 = crn.CrnRolloutConfig(name="crn_d1_r1", k1=5, reps_per_piece=1, depth=1, dedup=True, max_lanes_chunk=64)

    with tp.CppBatchEnv(
        lib, 6, 230, 100, seed_frac=0.5, seed=5555, start_level=18, fixed_level=False, base_lines=0
    ) as env:
        for step in range(3):
            total = env.expand()
            assert total > 0
            q_2ply = ds.compute_deep_search_q_values(
                lib, env, total, model, fe, cfg_2ply,
                max_lines=230, start_level=18, fixed_level=False, score_unit=score_unit,
                device=device, max_batch=512, use_bf16=False, value_mode="next_piece",
            )
            q_crn = crn.compute_crn_rollout_q_values(
                lib, env, total, model, fe, cfg_crn1,
                max_lines=230, start_level=18, fixed_level=False, score_unit=score_unit,
                device=device, max_batch=512, use_bf16=False, value_mode="next_piece",
                move_step=step, global_game_offset=0,
            )
            mask_2 = q_2ply > -1e8
            mask_c = q_crn > -1e8
            assert np.array_equal(mask_2, mask_c), f"Step {step} active candidate mask mismatch"
            max_err = float(np.max(np.abs(q_2ply[mask_2] - q_crn[mask_c])))
            assert max_err < 1e-5, f"Step {step} CRN D=1,r=1 vs exact 2ply_k5 mismatch: {max_err:.2e}"
            chosen, _ = env.select_boltzmann(q_2ply, np.zeros(6, dtype=np.float32), 0.03, 0.4, top_k=5)
            env.step(chosen, auto_reset=False)


def test_crn_deep_stratification_and_batch_invariance() -> None:
    lib = tp.load_env_lib()
    crn.bind_single_piece_expand(lib)
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = _make_test_model(102).to(device)
    score_unit = tp.score_unit_for_level(18)

    # Verify exact 7-piece stratification on step 0 and valid piece IDs on steps 1..D-1
    seqs = crn._sample_nes_piece_sequences(4, reps_per_piece=3, depth=6, seed=999, move_step=5, game_ids=np.array([0, 1, 2, 3]))
    assert seqs.shape == (4, 21, 6)
    expected_t0 = np.repeat(np.arange(7, dtype=np.uint8), 3)
    for g in range(4):
        assert np.array_equal(seqs[g, :, 0], expected_t0)
    assert int(seqs.min()) >= 0 and int(seqs.max()) <= 6

    # Multi-step deep CRN (D=4, r=2) true 1-game vs 4-game batch invariance
    cfg_deep = crn.CrnRolloutConfig(name="crn_k3_r2_d4", k1=3, reps_per_piece=2, depth=4, dedup=True, max_lanes_chunk=32, crn_seed=777)
    rows4 = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
    rows4[0, 18:20] = 0x3FE
    rows4[1, 16:20] = 0x3F0
    rows4[2, 15:20] = 0x3EE  # distinct board for game 2
    rows4[3, 17:20] = 0x3FC
    lines4 = np.array([10, 40, 85, 130], dtype=np.int32)
    levels4 = np.array([18, 18, 18, 19], dtype=np.int32)
    pieces4 = np.array([0, 2, 5, 6], dtype=np.uint8)
    with (
        tp.CppBatchEnv(lib, 4, 230, 100, seed_frac=0.0, seed=8888, start_level=18, fixed_level=False) as env4,
        tp.CppBatchEnv(lib, 1, 230, 100, seed_frac=0.0, seed=8888, start_level=18, fixed_level=False) as env1,
    ):
        env4.reset_from_boards(8888, rows4, lines4, levels4, pieces4)
        env1.reset_from_boards(8888, rows4[2:3], lines4[2:3], levels4[2:3], pieces4[2:3])
        tot4 = env4.expand()
        tot1 = env1.expand()
        st4 = ds.SearchStats()
        q4 = crn.compute_crn_rollout_q_values(
            lib, env4, tot4, model, fe, cfg_deep,
            max_lines=230, start_level=18, fixed_level=False, score_unit=score_unit,
            device=device, max_batch=512, stats=st4, move_step=3, global_game_offset=0,
        )
        q1 = crn.compute_crn_rollout_q_values(
            lib, env1, tot1, model, fe, cfg_deep,
            max_lines=230, start_level=18, fixed_level=False, score_unit=score_unit,
            device=device, max_batch=512, move_step=3, global_game_offset=2,
        )
        assert st4.raw_boards_eval > 0 and st4.uniq_boards_eval > 0
        g2_st, g2_en = int(env4.offsets[2]), int(env4.offsets[3])
        assert g2_en - g2_st == tot1
        q_g2_from_batch = q4[g2_st:g2_en].copy()
        assert np.all(np.isfinite(q_g2_from_batch))
        assert int((q_g2_from_batch > -1e8).sum()) == min(3, tot1)
        assert float(np.max(np.abs(q_g2_from_batch - q1))) < 1e-5, "1-game vs 4-game CRN batch invariance failed"

        # Check deterministic repeatability on same env4
        q4_rep = crn.compute_crn_rollout_q_values(
            lib, env4, tot4, model, fe, cfg_deep,
            max_lines=230, start_level=18, fixed_level=False, score_unit=score_unit,
            device=device, max_batch=512, move_step=3, global_game_offset=0,
        )
        assert np.array_equal(q4, q4_rep), "CRN rollouts must be bit-deterministic for fixed crn_seed"

    # Negative check on C++ tr_expand_boards_single_piece invalid arguments
    import ctypes
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    dummy_rows = np.zeros((1, tp.BOARD_ROWS), dtype=np.uint16)
    dummy_i32 = np.zeros(2, dtype=np.int32)
    dummy_u8 = np.zeros(1, dtype=np.uint8)
    dummy_f32 = np.zeros(1, dtype=np.float32)
    bad_piece = np.array([7], dtype=np.uint8)
    rc_bad_piece = lib.tr_expand_boards_single_piece(
        1,
        dummy_rows.ctypes.data_as(c_u16_p),
        dummy_i32.ctypes.data_as(c_i32_p),
        dummy_i32.ctypes.data_as(c_i32_p),
        bad_piece.ctypes.data_as(c_u8_p),
        230, 18, 0, 0, 1,
        dummy_i32.ctypes.data_as(c_i32_p),
        dummy_rows.ctypes.data_as(c_u16_p),
        dummy_u8.ctypes.data_as(c_u8_p),
        dummy_i32.ctypes.data_as(c_i32_p),
        dummy_i32.ctypes.data_as(c_i32_p),
        dummy_f32.ctypes.data_as(c_f32_p),
        dummy_u8.ctypes.data_as(c_u8_p),
        dummy_u8.ctypes.data_as(c_u8_p),
    )
    assert rc_bad_piece == -1, f"Expected -1 for invalid piece_id=7, got {rc_bad_piece}"


def test_mcts_7k_exact_2ply_equivalence() -> None:
    env_lib = tp.load_env_lib()
    mcts_lib = cmcts.load_mcts_lib()
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = _make_test_model(201).to(device)
    score_unit = tp.score_unit_for_level(18)

    k_root = 5
    cfg_2ply = ds.DeepSearchConfig(name="2ply_k5", depth=2, k1=k_root, dedup=True, max_parents_chunk=64)
    # High c_puct + uniform-ish prior forces exact round-robin 7 visits per root action (1 per piece q=0..6)
    cfg_mcts = cmcts.ChanceMctsConfig(
        name="mcts_exact_2ply", num_sims=7 * k_root, k_root=k_root,
        c_puct=1e4, prior_temp=100.0, backup_mode="max", dedup=True,
    )

    with (
        tp.CppBatchEnv(env_lib, 6, 230, 100, seed_frac=0.0, seed=4242, start_level=18, fixed_level=False) as env,
        cmcts.CppBatchMcts(mcts_lib, 6, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg_mcts) as mcts,
    ):
        for step in range(3):
            total = env.expand()
            assert total > 0
            q_2ply = ds.compute_deep_search_q_values(
                env_lib, env, total, model, fe, cfg_2ply,
                max_lines=230, start_level=18, fixed_level=False, score_unit=score_unit,
                device=device, max_batch=512, use_bf16=False, value_mode="next_piece",
            )
            visits = np.zeros(total, dtype=np.int32)
            q_mcts = cmcts.compute_chance_mcts_q_values(
                env_lib, mcts, env, total, model, fe,
                max_lines=230, score_unit=score_unit, device=device,
                max_batch=512, use_bf16=False, out_visits=visits,
            )
            mask_2 = q_2ply > -1e8
            mask_m = q_mcts > -1e8
            assert np.array_equal(mask_2, mask_m), f"Step {step} MCTS vs 2ply_k5 mask mismatch"
            max_err = float(np.max(np.abs(q_2ply[mask_2] - q_mcts[mask_m])))
            assert max_err < 1e-5, f"Step {step} MCTS 7*K vs exact 2ply_k5 mismatch: {max_err:.2e}"
            # Verify cmcts_get_root_v7 matches exact per-piece 2-ply reconstruction
            v7_root = np.zeros((total, tp.NUM_PIECES), dtype=np.float32)
            np_root = np.zeros((total, tp.NUM_PIECES), dtype=np.int32)
            rc_v7 = int(
                mcts_lib.cmcts_get_root_v7(
                    mcts.handle,
                    total,
                    v7_root.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_float)),
                    np_root.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_int32)),
                )
            )
            assert rc_v7 == 0
            for ci in np.flatnonzero(mask_m):
                r1_t = float(env.reward[ci]) / float(score_unit)
                probs = tp.NES_TRANSITION_PROB[int(env.piece[ci])]
                q_from_v7 = r1_t + float(np.dot(v7_root[ci].astype(np.float64), probs.astype(np.float64)))
                assert abs(q_from_v7 - float(q_2ply[ci])) < 1e-5, (
                    f"Step {step} v7 recon mismatch on cand {ci}: {q_from_v7} vs {q_2ply[ci]}"
                )
                if env.terminal[ci] == 0:
                    assert np.all(np_root[ci] == 1), f"Expected np_root==1 on cand {ci}, got {np_root[ci]}"
            # Every selected non-terminal root action must have received exactly 7 visits
            assert np.all(visits[mask_m] == 7), f"Expected 7 visits per root action, got {visits[mask_m]}"
            chosen, _ = env.select_boltzmann(q_2ply, np.zeros(6, dtype=np.float32), 0.03, 0.4, top_k=5)
            env.step(chosen, auto_reset=False)


def test_mcts_mean_backup_batch_invariance_and_edge_cases() -> None:
    env_lib = tp.load_env_lib()
    mcts_lib = cmcts.load_mcts_lib()
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = _make_test_model(202).to(device)
    score_unit = tp.score_unit_for_level(18)

    # 1. Exact Bellman MAX backup over deeper search (num_sims=50, k_root=0 -> all legal moves);
    #    mean backup is rejected by ChanceMctsConfig.validate().
    try:
        cmcts.ChanceMctsConfig(
            name="bad_mean", num_sims=10, k_root=0, c_puct=1.0, prior_temp=0.25, backup_mode="mean", dedup=True
        ).validate()
        raise AssertionError("Expected ValueError for disproven backup_mode='mean'")
    except ValueError:
        pass
    for bmode in ("max",):
        cfg = cmcts.ChanceMctsConfig(
            name=f"mcts_{bmode}", num_sims=50, k_root=0, c_puct=1.25, prior_temp=0.25, backup_mode=bmode, dedup=True
        )
        with (
            tp.CppBatchEnv(env_lib, 4, 230, 100, seed_frac=0.5, seed=9090, start_level=18, fixed_level=False) as env,
            cmcts.CppBatchMcts(mcts_lib, 4, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg) as mcts,
        ):
            for _ in range(3):
                total = env.expand()
                if total == 0:
                    break
                visits = np.zeros(total, dtype=np.int32)
                st = ds.SearchStats()
                q_m = cmcts.compute_chance_mcts_q_values(
                    env_lib, mcts, env, total, model, fe,
                    max_lines=230, score_unit=score_unit, device=device,
                    max_batch=512, stats=st, out_visits=visits,
                )
                assert np.all(np.isfinite(q_m))
                for g in range(4):
                    s0, e0 = int(env.offsets[g]), int(env.offsets[g + 1])
                    if e0 - s0 >= 2:
                        assert int(visits[s0:e0].sum()) == 50, f"Expected 50 root visits on game {g}, got {visits[s0:e0].sum()}"
                chosen, _ = env.select_boltzmann(q_m, np.zeros(4, dtype=np.float32), 0.03, 0.4, top_k=5)
                env.step(chosen, auto_reset=False)

    # 2. Multi-game batch invariance: game 0 in 4-game batch == game 0 in 1-game batch
    cfg_inv = cmcts.ChanceMctsConfig(name="inv", num_sims=35, k_root=0, c_puct=1.0, prior_temp=0.2, backup_mode="max", dedup=True)
    with (
        tp.CppBatchEnv(env_lib, 4, 230, 100, seed_frac=0.5, seed=7777, start_level=18, fixed_level=False) as env4,
        cmcts.CppBatchMcts(mcts_lib, 4, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg_inv) as mcts4,
        tp.CppBatchEnv(env_lib, 1, 230, 100, seed_frac=0.5, seed=7777, start_level=18, fixed_level=False) as env1,
        cmcts.CppBatchMcts(mcts_lib, 1, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg_inv) as mcts1,
    ):
        tot4 = env4.expand()
        tot1 = env1.expand()
        vis4 = np.zeros(tot4, dtype=np.int32)
        vis1 = np.zeros(tot1, dtype=np.int32)
        q4 = cmcts.compute_chance_mcts_q_values(env_lib, mcts4, env4, tot4, model, fe, max_lines=230, score_unit=score_unit, device=device, max_batch=512, out_visits=vis4)
        q1 = cmcts.compute_chance_mcts_q_values(env_lib, mcts1, env1, tot1, model, fe, max_lines=230, score_unit=score_unit, device=device, max_batch=512, out_visits=vis1)
        g0_end = int(env4.offsets[1])
        assert g0_end == tot1
        assert np.array_equal(vis4[:g0_end], vis1), "Batch vs single-game MCTS visit counts diverged"
        assert float(np.max(np.abs(q4[:g0_end] - q1))) < 1e-5, "Batch vs single-game MCTS Q diverged"

    # 3. Near-cap (max_lines=4) and near-topout (H=18) terminal edge cases
    cfg_edge = cmcts.ChanceMctsConfig(name="edge", num_sims=30, k_root=0, c_puct=1.0, prior_temp=0.2, backup_mode="max", dedup=True)
    with (
        tp.CppBatchEnv(env_lib, 2, 4, 50, seed_frac=0.0, seed=1234, start_level=18, fixed_level=False) as env_e,
        cmcts.CppBatchMcts(mcts_lib, 2, 4, 18, False, 0, score_unit, float(model.head.v_max), cfg_edge) as mcts_e,
    ):
        # Board 0: 3 lines cleared, 1 line from cap; Board 1: tall H=18 board near spawn death
        rows_init = np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16)
        rows_init[0, 19] = 0x3FC  # 8 filled cells on bottom row
        rows_init[1, 2:20] = 0x3FE  # H=18 clean stack (col 9 open, blocks spawn on several pieces!)
        env_e.reset_from_boards(
            1234, rows_init,
            np.array([3, 0], dtype=np.int32),
            np.array([18, 18], dtype=np.int32),
            np.array([0, 0], dtype=np.uint8),
        )
        tot_e = env_e.expand()
        if tot_e > 0:
            q_e = cmcts.compute_chance_mcts_q_values(
                env_lib, mcts_e, env_e, tot_e, model, fe,
                max_lines=4, score_unit=score_unit, device=device, max_batch=512,
            )
            assert np.all(np.isfinite(q_e))

    # 4. Boundary & validation checks: num_sims=0, bad out_visits, env<->mcts mismatch
    cfg_zero = cmcts.ChanceMctsConfig(name="zero", num_sims=0, k_root=0, c_puct=1.0, prior_temp=0.2, backup_mode="max", dedup=True)
    with (
        tp.CppBatchEnv(env_lib, 2, 230, 100, seed_frac=0.0, seed=1234, start_level=18, fixed_level=False) as env_z,
        cmcts.CppBatchMcts(mcts_lib, 2, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg_zero) as mcts_z,
        cmcts.CppBatchMcts(mcts_lib, 3, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg_zero) as mcts_wrong_n,
    ):
        tot_z = env_z.expand()
        q_z = cmcts.compute_chance_mcts_q_values(
            env_lib, mcts_z, env_z, tot_z, model, fe,
            max_lines=230, score_unit=score_unit, device=device, max_batch=512,
        )
        assert np.all(np.isfinite(q_z))

        # Bad out_visits dtype
        try:
            cmcts.compute_chance_mcts_q_values(
                env_lib, mcts_z, env_z, tot_z, model, fe,
                max_lines=230, score_unit=score_unit, device=device, max_batch=512,
                out_visits=np.zeros(tot_z, dtype=np.float32),
            )
            raise AssertionError("Expected ValueError for float32 out_visits")
        except ValueError:
            pass

        # Bad out_visits length
        try:
            cmcts.compute_chance_mcts_q_values(
                env_lib, mcts_z, env_z, tot_z, model, fe,
                max_lines=230, score_unit=score_unit, device=device, max_batch=512,
                out_visits=np.zeros(max(0, tot_z - 1), dtype=np.int32),
            )
            raise AssertionError("Expected ValueError for short out_visits")
        except ValueError:
            pass

        # env<->mcts batch size mismatch
        try:
            cmcts.compute_chance_mcts_q_values(
                env_lib, mcts_wrong_n, env_z, tot_z, model, fe,
                max_lines=230, score_unit=score_unit, device=device, max_batch=512,
            )
            raise AssertionError("Expected ValueError for env/mcts batch mismatch")
        except ValueError:
            pass


def test_uniform_expectimax_3ply_dedup_parity() -> None:
    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = _make_test_model(303).to(device)
    score_unit = tp.score_unit_for_level(18)

    cfg_on = ds.DeepSearchConfig(name="exp3_dedup_on", depth=3, k1=4, k1_deep=3, k2=2, dedup=True, max_parents_chunk=64)
    cfg_off = ds.DeepSearchConfig(name="exp3_dedup_off", depth=3, k1=4, k1_deep=3, k2=2, dedup=False, max_parents_chunk=64)

    with tp.CppBatchEnv(lib, 3, 230, 100, seed_frac=0.5, seed=31415, start_level=18, fixed_level=False) as env:
        total = env.expand()
        st_on = ds.SearchStats()
        q_on = ds.compute_deep_search_q_values(
            lib, env, total, model, fe, cfg_on,
            max_lines=230, start_level=18, fixed_level=False, score_unit=score_unit,
            device=device, max_batch=512, use_bf16=False, value_mode="next_piece", stats=st_on,
        )
        q_off = ds.compute_deep_search_q_values(
            lib, env, total, model, fe, cfg_off,
            max_lines=230, start_level=18, fixed_level=False, score_unit=score_unit,
            device=device, max_batch=512, use_bf16=False, value_mode="next_piece",
        )
        assert st_on.deep_moves_triggered == st_on.moves_total == 3
        assert float(np.max(np.abs(q_on - q_off))) < 1e-5


def test_mcts_7head_floor_isolation_and_single_move() -> None:
    env_lib = tp.load_env_lib()
    mcts_lib = cmcts.load_mcts_lib()
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = _make_test_model(205).to(device)
    score_unit = tp.score_unit_for_level(18)

    cfg = cmcts.ChanceMctsConfig(
        name="mcts_floor_test", num_sims=20, k_root=6, c_puct=1.0, prior_temp=0.2, backup_mode="max", dedup=True
    )
    with (
        tp.CppBatchEnv(env_lib, 3, 230, 100, seed_frac=0.0, seed=5151, start_level=18, fixed_level=False) as env,
        cmcts.CppBatchMcts(mcts_lib, 3, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg) as mcts_a,
        cmcts.CppBatchMcts(mcts_lib, 3, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg) as mcts_b,
    ):
        total = env.expand()
        assert total > 0
        # Run A: no forced extra candidate
        q1_a, qm_a, recs_a, fi_a = cmcts.compute_chance_mcts_with_7head(
            env_lib, mcts_a, env, total, model, fe,
            k_keep=5, max_lines=230, score_unit=score_unit, device=device, max_batch=512,
        )
        # Pick an extra candidate for game 0 that is OUTSIDE top-k_root (guaranteed by unvisited q_pre)
        cands0 = recs_a[0][1]
        st0, en0 = int(env.offsets[0]), int(env.offsets[1])
        forced_arr = np.full(3, -1, dtype=np.int32)
        outside_rel = -1
        for rel in range(en0 - st0):
            if (st0 + rel) not in cands0:
                outside_rel = rel
                break
        assert outside_rel >= 0
        forced_arr[0] = outside_rel

        # Run B: with forced extra candidate appended POST-search
        q1_b, qm_b, recs_b, fi_b = cmcts.compute_chance_mcts_with_7head(
            env_lib, mcts_b, env, total, model, fe,
            k_keep=5, max_lines=230, score_unit=score_unit, device=device, max_batch=512,
            forced_extra_local=forced_arr,
        )
        assert np.array_equal(q1_a, q1_b)
        # Verify search tree (pre-floor visits, pre-floor Q, pre-floor nPiece) is 100% bit-identical!
        for g in range(3):
            g_a, c_a, _v7_a, vis_a, npp_a, qp_a = recs_a[g]
            g_b, c_b, _v7_b, vis_b, npp_b, qp_b = recs_b[g]
            assert g_a == g_b
            map_a = {int(ci): i for i, ci in enumerate(c_a)}
            map_b = {int(ci): i for i, ci in enumerate(c_b)}
            for ci in c_a:
                ia, ib = map_a[int(ci)], map_b[int(ci)]
                assert int(vis_a[ia]) == int(vis_b[ib]), "Forced extra candidate altered pre-floor visits!"
                assert np.array_equal(npp_a[ia], npp_b[ib]), "Forced extra candidate altered pre-floor nPiece!"
                if np.isfinite(qp_a[ia]):
                    assert abs(float(qp_a[ia]) - float(qp_b[ib])) < 1e-6, "Forced extra altered pre-floor Q!"
        # Forced candidate must be included in recs_b[0] and expand all 7 alive pieces
        assert (st0 + outside_rel) in recs_b[0][1]
        assert int(recs_b[0][1].size) == 6
        assert fi_b["floor_leaves"] >= fi_a["floor_leaves"]
        # Check every in-root kept candidate in mcts_b reached nPiece[q] >= 1 on all alive pieces
        v7_post_b = np.zeros((total, tp.NUM_PIECES), dtype=np.float32)
        np_post_b = np.zeros((total, tp.NUM_PIECES), dtype=np.int32)
        assert int(mcts_lib.cmcts_get_root_v7(
            mcts_b.handle, total,
            v7_post_b.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_float)),
            np_post_b.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_int32)),
        )) == 0
        for g, c_b, v7_b, _vis_b, _npp_b, qp_b in recs_b:
            prev_p = int(env.piece[c_b[0]])
            probs = tp.NES_TRANSITION_PROB[prev_p]
            for j, ci in enumerate(c_b):
                r1_t = float(env.reward[ci]) / float(score_unit)
                if env.terminal[ci] == 0:
                    q_alg = r1_t + float(np.dot(v7_b[j].astype(np.float64), probs.astype(np.float64)))
                    assert abs(q_alg - float(qm_b[ci])) < 1e-5
                    if np.isfinite(qp_b[j]):
                        # Check directly via tr_expand_boards_all7_ex that every piece with >=1 legal placement has nPiece >= 1
                        s_off, *_rest = ds._expand_boards_all7_np(
                            env_lib, env.rows[ci : ci + 1], env.lines[ci : ci + 1], env.level[ci : ci + 1],
                            max_lines=230, start_level=18, fixed_level=False, base_lines=0,
                        )
                        for q in range(tp.NUM_PIECES):
                            if s_off[q + 1] > s_off[q]:
                                assert int(np_post_b[ci, q]) >= 1, (
                                    f"Alive slot (cand={ci}, piece={q}) not floored (nPiece={np_post_b[ci, q]})"
                                )

        # Test null-pointer rejection upfront in cmcts_expand_floor_chunk
        dummy_p0 = tp.ctypes.c_int32(0)
        dummy_r0 = tp.ctypes.c_int32(0)
        assert int(mcts_lib.cmcts_expand_floor_chunk(
            mcts_b.handle, 64,
            tp.ctypes.POINTER(tp.ctypes.c_uint16)(),
            tp.ctypes.POINTER(tp.ctypes.c_int32)(),
            tp.ctypes.POINTER(tp.ctypes.c_int32)(),
            tp.ctypes.byref(dummy_p0), tp.ctypes.byref(dummy_r0),
        )) == -1

        # Test forced single-move (cnt == 1) board gets exact 2-ply floor on all alive pieces
        with (
            tp.CppBatchEnv(env_lib, 1, 230, 50, seed_frac=0.0, seed=1, start_level=18, fixed_level=False) as env1,
            cmcts.CppBatchMcts(mcts_lib, 1, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg) as mcts1,
        ):
            # Force cnt == 1 directly via cmcts_reset_roots with a 1-candidate slice
            tot1 = env1.expand()
            assert tot1 >= 1
            offs1 = np.array([0, 1], dtype=np.int32)
            orig1 = np.array([0], dtype=np.int32)
            v7_init = np.full((1, tp.NUM_PIECES), 10.0, dtype=np.float32)
            assert int(mcts_lib.cmcts_reset_roots(
                mcts1.handle,
                offs1.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_int32)),
                orig1.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_int32)),
                np.ascontiguousarray(env1.rows[:1]).ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_uint16)),
                np.ascontiguousarray(env1.piece[:1]).ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_uint8)),
                np.ascontiguousarray(env1.lines[:1]).ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_int32)),
                np.ascontiguousarray(env1.level[:1]).ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_int32)),
                np.ascontiguousarray(env1.reward[:1]).ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_float)),
                np.ascontiguousarray(env1.terminal[:1]).ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_uint8)),
                np.ascontiguousarray(env1.hit_line_cap[:1]).ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_uint8)),
                v7_init.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_float)),
            )) == 0
            keep1 = np.array([1], dtype=np.uint8)
            queued = tp.ctypes.c_int32(0)
            assert int(mcts_lib.cmcts_queue_floor_slots(
                mcts1.handle, 1,
                keep1.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_uint8)),
                tp.ctypes.byref(queued),
            )) == 0
            assert queued.value == 7, f"Expected 7 queued floor slots for cnt==1 move, got {queued.value}"
            # Verify cmcts_select_and_expand_batch refuses while floorQueue non-empty
            dummy_p = tp.ctypes.c_int32(0)
            assert int(mcts_lib.cmcts_select_and_expand_batch(
                mcts1.handle, mcts1.max_out,
                mcts1.buf_rows.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_uint16)),
                mcts1.buf_lines.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_int32)),
                mcts1.buf_level.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_int32)),
                tp.ctypes.byref(dummy_p),
            )) == -1
            # Drain with tiny chunking (max_out_boards=64) to exercise multi-chunk loop!
            rem_c = tp.ctypes.c_int32(queued.value)
            chunks = 0
            while rem_c.value > 0:
                chunks += 1
                n_nt = int(mcts_lib.cmcts_expand_floor_chunk(
                    mcts1.handle, 64,
                    mcts1.buf_rows.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_uint16)),
                    mcts1.buf_lines.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_int32)),
                    mcts1.buf_level.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_int32)),
                    tp.ctypes.byref(dummy_p), tp.ctypes.byref(rem_c),
                ))
                assert n_nt >= 0
                if dummy_p.value == 0:
                    continue
                v7_c = np.full((n_nt, tp.NUM_PIECES), 2.5, dtype=np.float32) if n_nt > 0 else np.empty((0, 7), dtype=np.float32)
                assert int(mcts_lib.cmcts_apply_evals_and_backup(
                    mcts1.handle, n_nt,
                    v7_c.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_float)) if n_nt > 0 else tp.ctypes.POINTER(tp.ctypes.c_float)(),
                )) == 0
            assert chunks >= 2, f"Expected multi-chunk draining at max_out=64, got {chunks}"
            v7_1 = np.zeros((1, tp.NUM_PIECES), dtype=np.float32)
            np_1 = np.zeros((1, tp.NUM_PIECES), dtype=np.int32)
            assert int(mcts_lib.cmcts_get_root_v7(
                mcts1.handle, 1,
                v7_1.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_float)),
                np_1.ctypes.data_as(tp.ctypes.POINTER(tp.ctypes.c_int32)),
            )) == 0
            assert np.all(np_1[0] == 1), f"Expected all 7 pieces floored to nPiece==1, got {np_1[0]}"
            assert np.allclose(v7_1[0], 2.5, atol=1e-4)


def test_mcts_virtual_loss_batching() -> None:
    env_lib = tp.load_env_lib()
    mcts_lib = cmcts.load_mcts_lib()
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = _make_test_model(404).to(device)
    score_unit = tp.score_unit_for_level(18)

    try:
        cmcts.ChanceMctsConfig(virtual_batch_size=0).validate()
        raise AssertionError("Expected virtual_batch_size=0 to fail validation")
    except ValueError:
        pass

    cfg_1 = cmcts.ChanceMctsConfig(
        name="vl1", num_sims=7 * 5, k_root=5, c_puct=1e6, prior_temp=0.2,
        backup_mode="max", dedup=True, virtual_batch_size=1,
    )
    cfg_v = cmcts.ChanceMctsConfig(
        name="vl16", num_sims=7 * 5, k_root=5, c_puct=1e6, prior_temp=0.2,
        backup_mode="max", dedup=True, virtual_batch_size=16,
    )
    with tp.CppBatchEnv(env_lib, 1, 230, 100, seed_frac=0.0, seed=777, start_level=18, fixed_level=False) as env:
        total = env.expand()
        vis_1 = np.zeros(total, dtype=np.int32)
        vis_v = np.zeros(total, dtype=np.int32)
        with cmcts.CppBatchMcts(mcts_lib, 1, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg_1) as c1:
            q1 = cmcts.compute_chance_mcts_q_values(
                env_lib, c1, env, total, model, fe,
                max_lines=230, score_unit=score_unit, device=device, max_batch=512,
                use_bf16=False, out_visits=vis_1,
            )
        with cmcts.CppBatchMcts(mcts_lib, 1, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg_v) as cv:
            qv = cmcts.compute_chance_mcts_q_values(
                env_lib, cv, env, total, model, fe,
                max_lines=230, score_unit=score_unit, device=device, max_batch=512,
                use_bf16=False, out_visits=vis_v,
            )
        in_root = q1 > -1e8
        assert float(np.max(np.abs(q1[in_root] - qv[in_root]))) < 1e-5
        assert np.array_equal(vis_1, vis_v) and int(vis_v.sum()) == 35

    cfg_vl_d = cmcts.ChanceMctsConfig(
        name="vl_max", num_sims=80, k_root=8, c_puct=1.0, prior_temp=0.2,
        backup_mode="max", dedup=True, virtual_batch_size=16,
    )
    with tp.CppBatchEnv(env_lib, 2, 230, 100, seed_frac=0.5, seed=888, start_level=18, fixed_level=False) as env:
        total = env.expand()
        vis_m = np.zeros(total, dtype=np.int32)
        with cmcts.CppBatchMcts(mcts_lib, 2, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg_vl_d) as cm:
            qm = cmcts.compute_chance_mcts_q_values(
                env_lib, cm, env, total, model, fe,
                max_lines=230, score_unit=score_unit, device=device, max_batch=512,
                use_bf16=False, out_visits=vis_m,
            )
        assert np.all(np.isfinite(qm[qm > -1e8]))
        for g in range(2):
            st, en = int(env.offsets[g]), int(env.offsets[g + 1])
            assert int(vis_m[st:en].sum()) == 80, f"game {g}: expected 80 visits, got {vis_m[st:en].sum()}"


def test_mcts_seam_payout_root_and_interior() -> None:
    """Verifies exact seam payout parity at root, interior leaves, and 7-head harvest floor."""
    import tempfile

    env_lib = tp.load_env_lib()
    mcts_lib = cmcts.load_mcts_lib()
    ds.bind_deep_search_lib(env_lib)
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    score_unit = tp.score_unit_for_level(18)

    with tempfile.TemporaryDirectory() as td:
        # Build a tiny stationary L29 seam model and save it to disk for SeamPayoutEvaluator
        torch.manual_seed(303)
        seam_m = tp.build_tabula_rasa_model(
            "rc_pico", max_lines=0, num_bins=32, start_level=29, fixed_level=True,
            base_lines=0, value_mode="next_piece", stationary=True, hl_v_min=-1.5, hl_v_max=10.0,
        )
        with torch.no_grad():
            seam_m.head.base_logits.weight.normal_(0.0, 0.25)
            seam_m.head.base_logits.bias.fill_(-5.0)
            seam_m.head.base_logits.bias[18:24] = 4.0  # Strongly positive ~5 Teq L29 payout
            seam_m.head.delta_logits.weight.normal_(0.0, 0.10)
        seam_path = Path(td) / "seam_l29.pt"
        torch.save(
            {
                "model_size": "rc_pico",
                "max_lines": 0,
                "num_bins": 32,
                "start_level": 29,
                "fixed_level": True,
                "base_lines": 0,
                "value_mode": "next_piece",
                "stationary": True,
                "input_speed": "10hz",
                "use_das_globals": False,
                "v_min": -1.5,
                "v_max": 10.0,
                "ema_state_dict": seam_m.state_dict(),
            },
            seam_path,
        )
        seam_eval = tp.SeamPayoutEvaluator(seam_path, fe, device=device, max_batch=512, use_bf16=False)
        seam_max_teq = seam_eval.seam_max_teq_in_units(score_unit)

        torch.manual_seed(304)
        model = tp.build_tabula_rasa_model(
            "rc_pico", max_lines=230, num_bins=64, start_level=18, fixed_level=False,
            base_lines=0, value_mode="next_piece", seam_max_teq=seam_max_teq,
        ).to(device)
        with torch.no_grad():
            model.head.base_logits.weight.normal_(0.0, 0.25)
            model.head.delta_logits.weight.normal_(0.0, 0.10)
        model.eval()

        # Game 0: line 229 (root moves hit line 230 -> root seam payouts)
        # Game 1: line 228 (root single clears stay <230, interior ply-2 clears hit 230 -> interior seam payouts)
        rows = np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16)
        rows[0, 19] = 0x3FE  # col 0 open for single/line clear to 230 with I piece
        rows[1, 18:20] = 0x3FE  # 2 lines ready across 2 plies
        lines = np.array([229, 228], dtype=np.int32)
        levels = np.array([28, 28], dtype=np.int32)
        pieces = np.array([6, 6], dtype=np.uint8)  # I-piece

        cfg_2p = ds.DeepSearchConfig(name="2ply_k5", depth=2, k1=5, dedup=True, max_parents_chunk=64)
        # Note: terminal root candidate (g=0, i=15) pays 9.4 Teq > non-terminal 1-ply 0.04 Teq, so
        # `prior_temp=100.0` keeps softmax priors near-uniform; `compute_chance_mcts_with_7head`
        # enforces exact 2-ply floor regardless of visit count.
        cfg_m = cmcts.ChanceMctsConfig(
            name="mcts_exact_2p", num_sims=35, k_root=5, c_puct=1e6, prior_temp=100.0,
            backup_mode="max", dedup=True,
        )
        with tp.CppBatchEnv(
            env_lib, 2, 230, 100, seed_frac=0.0, seed=1234, start_level=18, fixed_level=False, base_lines=0
        ) as env:
            env.reset_from_boards(1234, rows, lines, levels, pieces)
            total = env.expand()
            assert total > 0
            q_2ply = ds.compute_deep_search_q_values(
                env_lib, env, total, model, fe, cfg_2p,
                max_lines=230, start_level=18, fixed_level=False, score_unit=score_unit,
                device=device, max_batch=512, use_bf16=False, value_mode="next_piece",
                seam_eval=seam_eval,
            )
            with cmcts.CppBatchMcts(
                mcts_lib, 2, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg_m,
                seam_enabled=True,
            ) as mctx:
                q_mcts = cmcts.compute_chance_mcts_q_values(
                    env_lib, mctx, env, total, model, fe,
                    max_lines=230, score_unit=score_unit, device=device, max_batch=512,
                    use_bf16=False, seam_eval=seam_eval,
                )
                sp_buf = np.zeros(total, dtype=np.float32)
                q1_h, qm_h, recs, _ = cmcts.compute_chance_mcts_with_7head(
                    env_lib, mctx, env, total, model, fe,
                    k_keep=5, max_lines=230, score_unit=score_unit, device=device, max_batch=512,
                    use_bf16=False, seam_eval=seam_eval, seam_payout_out=sp_buf,
                )
            mask = q_2ply > -1e8
            assert np.array_equal(mask, q_mcts > -1e8)
            assert np.array_equal(mask, qm_h > -1e8)
            # Confirm seam payouts actually fired (strictly > 0 on cap-crossing root moves)
            assert float(sp_buf.max()) > 0.1, f"Expected non-zero root seam payout, got max={sp_buf.max()}"
            # Confirm exact 2-ply seam parity on interior game 1 (and all moves of both games via 7-head floor!)
            # Note: game 0's terminal hitCap==1 root move absorbs visits from non-terminal moves in raw q_mcts
            # only if sims are scarce; 7-head floor guarantees exact parity on ALL candidates of BOTH games.
            g1_mask = np.zeros_like(mask)
            g1_st, g1_en = int(env.offsets[1]), int(env.offsets[2])
            g1_mask[g1_st:g1_en] = mask[g1_st:g1_en]
            max_err_g1 = float(np.max(np.abs(q_2ply[g1_mask] - q_mcts[g1_mask])))
            assert max_err_g1 < 1e-4, f"MCTS interior seam vs 2ply seam mismatch: {max_err_g1:.3e}"
            max_err_h = float(np.max(np.abs(q_2ply[mask] - qm_h[mask])))
            assert max_err_h < 1e-4, f"MCTS 7-head seam vs 2ply seam mismatch: {max_err_h:.3e}"
            assert np.all(np.isfinite(q1_h)) and len(recs) == 2
            # Also verify root hitCap==1 move in raw q_mcts equals exact 2ply_k5 with seam
            seam_root_idx = np.flatnonzero(mask & (env.terminal[:total] == 1) & (env.hit_line_cap[:total] == 1))
            assert seam_root_idx.size > 0
            assert float(np.max(np.abs(q_2ply[seam_root_idx] - q_mcts[seam_root_idx]))) < 1e-5

            # Confirm mismatched seam_enabled vs seam_eval fails fast in both directions
            for flag, se_arg in ((False, seam_eval), (True, None)):
                try:
                    with cmcts.CppBatchMcts(
                        mcts_lib, 2, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg_m,
                        seam_enabled=flag,
                    ) as bad_ctx:
                        cmcts.compute_chance_mcts_q_values(
                            env_lib, bad_ctx, env, total, model, fe,
                            max_lines=230, score_unit=score_unit, device=device, max_batch=512,
                            seam_eval=se_arg,
                        )
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"Expected ValueError for seam_enabled={flag} with seam_eval={se_arg is not None}")

            # Verify virtual-loss batching with seam_eval matches non-empty finite values
            cfg_vl = cmcts.ChanceMctsConfig(
                name="mcts_vl_seam", num_sims=32, k_root=5, c_puct=1.0, prior_temp=0.25,
                backup_mode="max", dedup=True, virtual_batch_size=8,
            )
            with cmcts.CppBatchMcts(
                mcts_lib, 2, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg_vl,
                seam_enabled=True,
            ) as vl_ctx:
                q_vl = cmcts.compute_chance_mcts_q_values(
                    env_lib, vl_ctx, env, total, model, fe,
                    max_lines=230, score_unit=score_unit, device=device, max_batch=512,
                    seam_eval=seam_eval,
                )
                assert float(q_vl[seam_root_idx].max()) > 0.1

            # Verify Step 5 outside_extra_nt with seam_eval and extra_rand_prob=1.0
            rng_ext = np.random.default_rng(42)
            with cmcts.CppBatchMcts(
                mcts_lib, 2, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg_m,
                seam_enabled=True,
            ) as ext_ctx:
                _, q_ext, recs_ext, f_ext = cmcts.compute_chance_mcts_with_7head(
                    env_lib, ext_ctx, env, total, model, fe,
                    k_keep=5, max_lines=230, score_unit=score_unit, device=device, max_batch=512,
                    use_bf16=False, extra_rand_prob=1.0, rng=rng_ext, seam_eval=seam_eval,
                )
                assert f_ext["outside_extra"] > 0
                assert len(recs_ext) == 2 and np.all(np.isfinite(q_ext[q_ext > -1e8]))

        # Direct C API fail-fast: cmcts_set_root_seam rejects negative value without mutating game 0
        import ctypes as _ct
        with tp.CppBatchEnv(
            env_lib, 2, 230, 100, seed_frac=0.0, seed=1234, start_level=18, fixed_level=False, base_lines=0
        ) as env_c:
            env_c.reset_from_boards(1234, rows, lines, levels, pieces)
            tot_c = env_c.expand()
            with cmcts.CppBatchMcts(
                mcts_lib, 2, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg_m,
                seam_enabled=True,
            ) as c_ctx:
                v7_z = np.zeros((tot_c, tp.NUM_PIECES), dtype=np.float32)
                sel = np.arange(tot_c, dtype=np.int32)
                assert int(mcts_lib.cmcts_reset_roots(
                    c_ctx.handle,
                    env_c.offsets.ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                    sel.ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                    env_c.rows[:tot_c].ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
                    env_c.piece[:tot_c].ctypes.data_as(_ct.POINTER(_ct.c_uint8)),
                    env_c.lines[:tot_c].ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                    env_c.level[:tot_c].ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                    env_c.reward[:tot_c].ctypes.data_as(_ct.POINTER(_ct.c_float)),
                    env_c.terminal[:tot_c].ctypes.data_as(_ct.POINTER(_ct.c_uint8)),
                    env_c.hit_line_cap[:tot_c].ctypes.data_as(_ct.POINTER(_ct.c_uint8)),
                    v7_z.ctypes.data_as(_ct.POINTER(_ct.c_float)),
                )) == 0
                bad_seam = np.full(tot_c, -1.0, dtype=np.float32)
                assert int(mcts_lib.cmcts_set_root_seam(
                    c_ctx.handle, tot_c, bad_seam.ctypes.data_as(_ct.POINTER(_ct.c_float))
                )) == -1
                # Confirm apply_evals fails fast when seamEnabled and pendingSeam is non-empty
                p_leaves = _ct.c_int32(0)
                n_se = 0
                for _ in range(40):
                    n_nt = int(mcts_lib.cmcts_select_and_expand_batch(
                        c_ctx.handle, c_ctx.max_out,
                        c_ctx.buf_rows.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
                        c_ctx.buf_lines.ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                        c_ctx.buf_level.ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                        _ct.byref(p_leaves),
                    ))
                    assert n_nt >= 0
                    n_se = int(mcts_lib.cmcts_get_pending_seam(
                        c_ctx.handle, 0,
                        _ct.POINTER(_ct.c_uint16)(), _ct.POINTER(_ct.c_uint8)(),
                        _ct.POINTER(_ct.c_int32)(), _ct.POINTER(_ct.c_int32)(),
                    ))
                    if n_se > 0:
                        dummy_v = np.zeros((max(1, n_nt), tp.NUM_PIECES), dtype=np.float32)
                        assert int(mcts_lib.cmcts_apply_evals_and_backup(
                            c_ctx.handle, n_nt, dummy_v.ctypes.data_as(_ct.POINTER(_ct.c_float))
                        )) == -1
                        break
                    if p_leaves.value > 0:
                        dummy_v = np.zeros((max(1, n_nt), tp.NUM_PIECES), dtype=np.float32)
                        assert int(mcts_lib.cmcts_apply_evals_and_backup(
                            c_ctx.handle, n_nt, dummy_v.ctypes.data_as(_ct.POINTER(_ct.c_float))
                        )) == 0
                assert n_se > 0, "Expected interior pendingSeam node to trigger fail-fast test"

        # Verify harvest_unified_230l end-to-end with seam_eval + start_pool_frac=1.0 AND merge with 0.0
        import harvest_2ply_7head as h2
        import harvest_unified_230l as hu
        pool_rows = np.repeat(rows[1:2], 4, axis=0)
        pool_lines = np.full(4, 228, dtype=np.int32)
        pool_prev = np.full(4, 6, dtype=np.uint8)
        h_pool_d, h_pool_m = hu.harvest_unified_230l(
            env_lib, model, None, fe,
            clean_games=4, danger_games=2, batch_games=4, k1=5, max_pieces=200,
            num_bins=64, seed=999, device=device, max_batch=512, use_bf16=False,
            max_parents_chunk=64, search_mode="mcts", mcts_sims=12, mcts_k_root=5,
            danger_burst_styles="3style", seam_eval=seam_eval,
            start_pool_data=(pool_rows, pool_lines, pool_prev),
            start_pool_frac=1.0, start_pool_npz="synthetic_pool.npz",
        )
        h_emp_d, h_emp_m = hu.harvest_unified_230l(
            env_lib, model, None, fe,
            clean_games=2, danger_games=0, batch_games=2, k1=5, max_pieces=200,
            num_bins=64, seed=1999, device=device, max_batch=512, use_bf16=False,
            max_parents_chunk=64, search_mode="mcts", mcts_sims=8, mcts_k_root=5,
            danger_burst_styles="3style", seam_eval=seam_eval,
        )
        assert Path(h_pool_m["seam_ckpt"]).resolve() == seam_path.resolve()
        assert abs(float(h_pool_m["seam_max_teq"]) - seam_max_teq) < 1e-4
        assert h_pool_m["start_pool_frac"] == 1.0 and h_pool_m["start_pool_size"] == 4
        assert h_pool_m["seam_dtype"] == "fp32"
        assert int(h_pool_d["d_hit_cap"].sum()) > 0
        assert float(h_pool_d["d_seam_payout"].max()) > 0.1
        assert np.all(np.isfinite(h_pool_d["d_q2"])) and np.all(np.isfinite(h_pool_d["b_mc_target"]))
        # Merge mixed start_pool_frac (1.0 + 0.0) MCTS seam shards with mcts_sims matched
        h_emp_m["mcts_sims"] = h_pool_m["mcts_sims"]
        p_pool = Path(td) / "pool_shard.npz"
        p_emp = Path(td) / "emp_shard.npz"
        p_mrg = Path(td) / "merged.npz"
        h2.save_harvest_atomic(p_pool, h_pool_d, h_pool_m)
        h2.save_harvest_atomic(p_emp, h_emp_d, h_emp_m)
        m_meta = h2.merge_harvest_files([p_emp, p_pool], p_mrg, overwrite=True)
        assert m_meta["total_boards"] == h_emp_m["total_boards"] + h_pool_m["total_boards"]
        assert m_meta["source_shards_summary"][1]["start_pool_frac"] == 1.0
        assert m_meta["source_shards_summary"][1]["start_pool_npz"] == "synthetic_pool.npz"


def test_mcts_dead_leaf_reservoir_and_sibling_packer() -> None:
    import ctypes as _ct
    import tempfile

    env_lib = ds.bind_deep_search_lib(tp.load_env_lib())
    mcts_lib = cmcts.load_mcts_lib()
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = _make_test_model(707).to(device)
    score_unit = tp.score_unit_for_level(18)

    # Game 0: high messy stack at L18 (guaranteed interior dead leaves); Game 1: 228L seam cap-crossing
    rows = np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16)
    rows[0, 3:20] = 0x3FD  # 17-high stack with col-8 open -> many interior spawn-dead children
    rows[0, 2] = 0x201     # side pillars
    rows[1, 16:20] = 0x3FE # 4-high clean Tetris setup at 228 lines
    lines = np.array([40, 228], dtype=np.int32)
    levels = np.array([18, 28], dtype=np.int32)
    pieces = np.array([0, 6], dtype=np.uint8)

    with tempfile.TemporaryDirectory() as td:
        seam_m = tp.build_tabula_rasa_model(
            "rc_pico", max_lines=0, num_bins=64, start_level=29, fixed_level=True,
            base_lines=0, value_mode="next_piece", stationary=True, hl_v_min=-2.0, hl_v_max=10.0,
        )
        with torch.no_grad():
            seam_m.head.base_logits.weight.zero_()
            seam_m.head.base_logits.bias.fill_(-5.0)
            seam_m.head.base_logits.bias[40] = 5.0
            seam_m.head.delta_logits.weight.zero_()
            seam_m.head.delta_logits.bias.zero_()
        seam_path = Path(td) / "seam_l29.pt"
        torch.save({
            "model_size": "rc_pico", "value_mode": "next_piece", "input_speed": "10hz",
            "use_das_globals": False, "global_dim": tp.BASE_GLOBAL_DIM, "stationary": True,
            "max_lines": 0, "rem_horizon": 0, "start_level": 29, "fixed_level": True,
            "base_lines": 0, "num_bins": 64, "v_min": float(seam_m.head.v_min),
            "v_max": float(seam_m.head.v_max), "ema_state_dict": seam_m.state_dict(),
        }, seam_path)
        seam_eval = tp.SeamPayoutEvaluator(seam_path, fe, device, max_batch=512, use_bf16=False)

        cfg = cmcts.ChanceMctsConfig(
            name="mcts_dead_test", num_sims=36, k_root=5, c_puct=1.0, prior_temp=0.20,
            backup_mode="max", dedup=True,
        )
        with (
            tp.CppBatchEnv(env_lib, 2, 230, 100, seed_frac=0.0, seed=31415, start_level=18, fixed_level=False) as env,
            cmcts.CppBatchMcts(
                mcts_lib, 2, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg,
                seam_enabled=True, dead_leaf_cap=12, dead_leaf_seed=12345,
            ) as mcts_on,
            cmcts.CppBatchMcts(
                mcts_lib, 2, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg,
                seam_enabled=True, dead_leaf_cap=0,
            ) as mcts_off,
        ):
            # Fail-fast C API check: negative cap rejected
            assert int(mcts_lib.cmcts_set_dead_leaf_cap(mcts_on.handle, -1, 0)) == -1

            env.reset_from_boards(31415, rows, lines, levels, pieces)
            total = env.expand()
            assert total > 0

            # Disabled cap=0 returns 0 leaves and 0 seen
            _, _, _, _ = cmcts.compute_chance_mcts_with_7head(
                env_lib, mcts_off, env, total, model, fe, k_keep=5, max_lines=230,
                score_unit=score_unit, device=device, max_batch=512, seam_eval=seam_eval,
            )
            off_r, off_l, off_lv, off_seen = cmcts.get_mcts_dead_leaves(mcts_off)
            assert off_r.shape == (0, tp.BOARD_ROWS) and off_l.size == 0 and off_lv.size == 0 and off_seen == 0

            # Enabled cap=12 collects verified exact spawn-dead leaves and excludes hitCap boards
            seam_buf = np.zeros(total, dtype=np.float32)
            _q1, q_masked, records, _finfo = cmcts.compute_chance_mcts_with_7head(
                env_lib, mcts_on, env, total, model, fe, k_keep=5, max_lines=230,
                score_unit=score_unit, device=device, max_batch=512,
                seam_eval=seam_eval, seam_payout_out=seam_buf,
            )
            d_rows, d_lines, d_level, d_seen = cmcts.get_mcts_dead_leaves(mcts_on)
            assert d_seen > 2, f"Expected > 2 interior dead leaves, got {d_seen}"
            assert d_rows.shape[0] == min(12, d_seen)
            assert np.all(d_lines < 230), f"Cap-crossing board leaked into dead leaves: {d_lines}"

            # Independently verify via C++ tr_expand_boards_all7 that EVERY harvested dead leaf has 0 legal moves for all 7 pieces
            slot_off, _, _, _, _, _, _, _ = ds._expand_boards_all7_np(
                env_lib, d_rows, d_lines, d_level, max_lines=230, start_level=18, fixed_level=False, base_lines=0,
            )
            assert int(slot_off[d_rows.shape[0] * tp.NUM_PIECES]) == 0, "Harvested dead leaf has a legal move!"

            # C API error-code checks on cmcts_get_dead_leaves (including out_total_seen preservation on error)
            n_cur = int(d_rows.shape[0])
            sentinel_seen = _ct.c_int64(-999)
            assert int(mcts_lib.cmcts_get_dead_leaves(
                mcts_on.handle, -1, _ct.POINTER(_ct.c_uint16)(), _ct.POINTER(_ct.c_int32)(),
                _ct.POINTER(_ct.c_int32)(), _ct.byref(sentinel_seen),
            )) == -1
            assert int(sentinel_seen.value) == -999
            if n_cur > 1:
                assert int(mcts_lib.cmcts_get_dead_leaves(
                    mcts_on.handle, n_cur - 1,
                    mcts_on.dead_buf_rows.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
                    mcts_on.dead_buf_lines.ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                    mcts_on.dead_buf_level.ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                    _ct.byref(sentinel_seen),
                )) == -1
                assert int(sentinel_seen.value) == -999
            assert int(mcts_lib.cmcts_get_dead_leaves(
                mcts_on.handle, n_cur, _ct.POINTER(_ct.c_uint16)(), _ct.POINTER(_ct.c_int32)(),
                _ct.POINTER(_ct.c_int32)(), _ct.byref(sentinel_seen),
            )) == -1
            assert int(sentinel_seen.value) == -999
            # Query with out_total_seen == nullptr succeeds
            assert int(mcts_lib.cmcts_get_dead_leaves(
                mcts_on.handle, 0, _ct.POINTER(_ct.c_uint16)(), _ct.POINTER(_ct.c_int32)(),
                _ct.POINTER(_ct.c_int32)(), _ct.POINTER(_ct.c_int64)(),
            )) == n_cur

            # Reservoir replacement & determinism check (cap=2 < d_seen)
            with (
                cmcts.CppBatchMcts(
                    mcts_lib, 2, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg,
                    seam_enabled=True, dead_leaf_cap=2, dead_leaf_seed=777,
                ) as res_a,
                cmcts.CppBatchMcts(
                    mcts_lib, 2, 230, 18, False, 0, score_unit, float(model.head.v_max), cfg,
                    seam_enabled=True, dead_leaf_cap=2, dead_leaf_seed=777,
                ) as res_b,
            ):
                cmcts.compute_chance_mcts_with_7head(
                    env_lib, res_a, env, total, model, fe, k_keep=5, max_lines=230,
                    score_unit=score_unit, device=device, max_batch=512, seam_eval=seam_eval,
                )
                cmcts.compute_chance_mcts_with_7head(
                    env_lib, res_b, env, total, model, fe, k_keep=5, max_lines=230,
                    score_unit=score_unit, device=device, max_batch=512, seam_eval=seam_eval,
                )
                ra_r, ra_l, ra_lv, ra_s = cmcts.get_mcts_dead_leaves(res_a)
                rb_r, rb_l, rb_lv, rb_s = cmcts.get_mcts_dead_leaves(res_b)
                assert ra_s > 2 and ra_r.shape[0] == 2
                assert ra_s == rb_s and np.array_equal(ra_r, rb_r) and np.array_equal(ra_l, rb_l) and np.array_equal(ra_lv, rb_lv)

            # Pack siblings for SibDiffReplayBuffer(store_v7=True) and verify exact algebraic parity,
            # padding (k < k_pad), k == 1 single-move record, collect_v7=False, and has_seam=False.
            inv_u = np.float32(1.0 / score_unit)
            pack = cmcts.pack_mcts_siblings_for_replay(
                env, records, q_masked, seam_buf, k_pad=6, inv_unit=inv_u, has_seam=True, collect_v7=True,
            )
            assert pack["rows"].shape == (2, 6, tp.BOARD_ROWS)
            sib_buf = tp.SibDiffReplayBuffer(capacity=64, k_pad=6, store_das=False, store_v7=True)
            assert sib_buf.add_batch(pack) == 2
            for i in range(2):
                probs = tp.NES_TRANSITION_PROB[int(pack["prev_piece"][i])]
                for j in range(6):
                    if pack["valid_mask"][i, j] <= 0.0:
                        assert pack["v7_mask"][i, j] == 0.0
                        continue
                    is_term = pack["term"][i, j] > 0.5
                    is_cap = pack["lines"][i, j] >= 230
                    if is_cap:
                        assert pack["v7_mask"][i, j] == 0.0, "Seam cap-crossing sibling must mask out v7"
                        assert pack["seam_payout"][i, j] > 0.1
                    else:
                        assert pack["v7_mask"][i, j] == 1.0
                    exp_q = float(pack["imm"][i, j]) + (
                        float(pack["seam_payout"][i, j]) + float(pack["dead_tie"][i, j])
                        if is_term
                        else float(np.dot(pack["v7"][i, j].astype(np.float64), probs.astype(np.float64)))
                    )
                    assert abs(exp_q - float(pack["q2"][i, j])) < 1e-4, f"Pack Q parity error: {exp_q} vs {pack['q2'][i, j]}"

            # Single-move (k == 1), collect_v7=False, and has_seam=False coverage
            gi0, c0, v7_0, vis0, np0, qp0 = records[0]
            rec_k1 = [(gi0, c0[:1], v7_0[:1], vis0[:1], np0[:1], qp0[:1])]
            pack_k1 = cmcts.pack_mcts_siblings_for_replay(
                env, rec_k1, q_masked, seam_buf, k_pad=4, inv_unit=inv_u, has_seam=False, collect_v7=True,
            )
            assert pack_k1["valid_mask"][0, 0] == 1.0 and np.all(pack_k1["valid_mask"][0, 1:] == 0.0)
            assert pack_k1["v7_mask"][0, 0] == 1.0 and np.all(pack_k1["v7_mask"][0, 1:] == 0.0)
            assert np.all(pack_k1["seam_payout"] == 0.0)
            pack_nov7 = cmcts.pack_mcts_siblings_for_replay(
                env, records, q_masked, seam_buf, k_pad=5, inv_unit=inv_u, has_seam=True, collect_v7=False,
            )
            assert "v7" not in pack_nov7 and "v7_mask" not in pack_nov7

            # Verify cmcts_reset_roots clears deadLeaves and deadLeavesSeen, and non-idle fails fast
            v7_z = np.zeros((total, tp.NUM_PIECES), dtype=np.float32)
            sel = np.arange(total, dtype=np.int32)
            assert int(mcts_lib.cmcts_reset_roots(
                mcts_on.handle,
                env.offsets.ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                sel.ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                env.rows[:total].ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
                env.piece[:total].ctypes.data_as(_ct.POINTER(_ct.c_uint8)),
                env.lines[:total].ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                env.level[:total].ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                env.reward[:total].ctypes.data_as(_ct.POINTER(_ct.c_float)),
                env.terminal[:total].ctypes.data_as(_ct.POINTER(_ct.c_uint8)),
                env.hit_line_cap[:total].ctypes.data_as(_ct.POINTER(_ct.c_uint8)),
                v7_z.ctypes.data_as(_ct.POINTER(_ct.c_float)),
            )) == 0
            r_clr, _, _, seen_clr = cmcts.get_mcts_dead_leaves(mcts_on)
            assert r_clr.shape[0] == 0 and seen_clr == 0
            p_leaves = _ct.c_int32(0)
            n_nt = int(mcts_lib.cmcts_select_and_expand_batch(
                mcts_on.handle, mcts_on.max_out,
                mcts_on.buf_rows.ctypes.data_as(_ct.POINTER(_ct.c_uint16)),
                mcts_on.buf_lines.ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                mcts_on.buf_level.ctypes.data_as(_ct.POINTER(_ct.c_int32)),
                _ct.byref(p_leaves),
            ))
            assert n_nt >= 0 and p_leaves.value > 0
            assert int(mcts_lib.cmcts_set_dead_leaf_cap(mcts_on.handle, 4, 1)) == -1
            assert int(mcts_lib.cmcts_get_dead_leaves(
                mcts_on.handle, 0, _ct.POINTER(_ct.c_uint16)(), _ct.POINTER(_ct.c_int32)(),
                _ct.POINTER(_ct.c_int32)(), _ct.POINTER(_ct.c_int64)(),
            )) == -1


def test_run_multi_arm_online_mcts_end_to_end() -> None:
    import json
    import subprocess
    import tempfile
    import run_multi_arm as rma

    # 1. CLI validation guard checks
    p = rma.build_arg_parser()
    base = [
        "--model-size", "rc_pico", "--value-mode", "next_piece", "--arms", "free:-1",
        "--start-level", "18", "--no-fixed-level", "--max-lines", "230", "--num-bins", "64",
        "--scaffold-opt-steps", "0", "--search-mode", "mcts",
    ]
    for bad_extra in (
        ["--ply2-dead-max-per-tick", "4", "--dead-weight", "0.5", "--dead-batch", "4"],
        ["--input-speed", "das_qt"],
        ["--scaffold-opt-steps", "10"],
        ["--mcts-dead-max-per-tick", "4"],  # missing --dead-weight > 0
        ["--mcts-k-root", "1"],
        ["--mcts-sims", "0"],
        ["--mcts-c-puct", "-0.1"],
        ["--mcts-prior-temp", "0.0"],
        ["--mcts-dead-max-per-tick", "-1"],
        ["--value-mode", "prev_piece"],
        ["--start-level", "26"],
    ):
        a = p.parse_args(base + bad_extra)
        try:
            rma.validate_multi_args(a)
            raise AssertionError(f"Expected ValueError for {bad_extra}")
        except ValueError:
            pass
    for bad_argv in (
        [
            "--model-size", "rc_pico", "--value-mode", "next_piece", "--arms", "free:-1",
            "--start-level", "18", "--no-fixed-level", "--max-lines", "230", "--num-bins", "64",
            "--scaffold-opt-steps", "0", "--search-mode", "1ply",
            "--mcts-dead-max-per-tick", "4", "--dead-weight", "0.5", "--dead-batch", "4",
        ],
        [
            "--model-size", "rc_pico", "--value-mode", "next_piece", "--arms", "free:-1",
            "--start-level", "18", "--no-fixed-level", "--max-lines", "230", "--num-bins", "64",
            "--scaffold-opt-steps", "0", "--search-mode", "full_2ply",
            "--mcts-dead-max-per-tick", "4", "--dead-weight", "0.5", "--dead-batch", "4",
        ],
        [
            "--model-size", "rc_pico", "--value-mode", "next_piece", "--arms", "free:-1",
            "--start-level", "29", "--fixed-level", "--stationary", "--hl-v-min", "-2.0", "--hl-v-max", "10.0",
            "--num-bins", "64", "--scaffold-opt-steps", "0", "--search-mode", "mcts",
        ],
    ):
        a_bad = p.parse_args(bad_argv)
        try:
            rma.validate_multi_args(a_bad)
            raise AssertionError(f"Expected ValueError for {bad_argv}")
        except ValueError:
            pass

    # 2. End-to-end online MCTS run WITH --seam-ckpt, --dead-cand-max-per-tick 0 (isolates MCTS in-tree dead leaves),
    #    and --actor-fp16-trunk when MPS is available.
    with tempfile.TemporaryDirectory() as td:
        seam_m = tp.build_tabula_rasa_model(
            "rc_pico", max_lines=0, num_bins=64, start_level=29, fixed_level=True,
            base_lines=0, value_mode="next_piece", stationary=True, hl_v_min=-2.0, hl_v_max=10.0,
        )
        seam_path = Path(td) / "seam_l29.pt"
        torch.save({
            "model_size": "rc_pico", "value_mode": "next_piece", "input_speed": "10hz",
            "use_das_globals": False, "global_dim": tp.BASE_GLOBAL_DIM, "stationary": True,
            "max_lines": 0, "rem_horizon": 0, "start_level": 29, "fixed_level": True,
            "base_lines": 0, "num_bins": 64, "v_min": float(seam_m.head.v_min),
            "v_max": float(seam_m.head.v_max), "ema_state_dict": seam_m.state_dict(),
        }, seam_path)

        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--suite-name", "smoke_online_mcts",
            "--out-dir", td,
            "--arms", "free:-1",
            "--model-size", "rc_pico",
            "--value-mode", "next_piece",
            "--search-mode", "mcts",
            "--eval-search-mode", "1ply",
            "--skip-final-shootout",
            "--seam-ckpt", str(seam_path),
            "--mcts-sims", "12",
            "--mcts-k-root", "4",
            "--mcts-c-puct", "1.0",
            "--mcts-prior-temp", "0.20",
            "--mcts-dead-max-per-tick", "32",
            "--dead-cand-max-per-tick", "0",
            "--dead-replay-capacity", "1024",
            "--dead-batch", "4",
            "--dead-weight", "0.5",
            "--sib-replay-capacity", "1024",
            "--diff-batch-dec", "4",
            "--sib-v7-weight", "1.0",
            "--diff-weight", "1.0",
            "--start-level", "18",
            "--no-fixed-level",
            "--max-lines", "230",
            "--rem-horizon", "230",
            "--max-pieces", "120",
            "--eval-max-pieces", "120",
            "--num-bins", "64",
            "--scaffold-opt-steps", "0",
            "--num-games", "4",
            "--min-replay", "32",
            "--ema-flush-min", "32",
            "--batch-size", "16",
            "--replay-ratio", "4.0",
            "--max-opt-steps", "4",
            "--eval-every-opt", "4",
            "--eval-games", "4",
            "--td-lambda", "1.0",
            "--regret-scale", "0.0",
            "--overwrite",
        ]
        if torch.backends.mps.is_available():
            cmd.append("--actor-fp16-trunk")
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"run_multi_arm online MCTS failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        run_dir = Path(td) / "smoke_online_mcts" / "free"
        ck_path = run_dir / "latest.pt"
        assert ck_path.is_file()
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        assert int(ck["mcts_sims"]) == 12 and int(ck["mcts_k_root"]) == 4
        assert abs(float(ck["mcts_c_puct"]) - 1.0) < 1e-6 and abs(float(ck["mcts_prior_temp"]) - 0.20) < 1e-6
        lines_m = [json.loads(ln) for ln in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines_m) >= 2
        last = lines_m[-1]
        assert int(last["opt_steps"]) == 4
        assert int(last["sib_replay_size"]) > 0
        assert int(last["mcts_floor_leaves"]) > 0
        assert int(last["dead_replay_size"]) > 0 and int(last["mcts_dead_added"]) > 0
        assert np.isfinite(float(last["mean_loss"]))
        assert np.isfinite(float(last["mean_sib_v7_loss"]))
        assert np.isfinite(float(last["mean_dead_loss"]))

        # Verify post-SGD actor_fp16 refresh stays 0 steps behind opt_steps on MPS
        if torch.backends.mps.is_available():
            a_live = p.parse_args(cmd[2:])
            a_live.suite_name = "smoke_fp16_refresh"
            rma.validate_multi_args(a_live)
            dev = torch.device("mps")
            fe_m = tp.BoardFeatureExtractor().to(dev)
            env_l = tp.load_env_lib()
            se_m = tp.SeamPayoutEvaluator(seam_path, fe_m, dev, max_batch=512, use_bf16=False)
            arm = rma.ArmRunner(
                "free", -1, 0, a_live, env_l, fe_m, dev, Path(td) / "smoke_fp16_refresh",
                seam_eval=se_m,
            )
            try:
                while arm.opt_steps < 4:
                    arm.step_tick(4)
                assert arm._actor_fp16_opt_steps == arm.opt_steps == 4, (
                    f"actor_fp16 stale after SGD: {arm._actor_fp16_opt_steps} != {arm.opt_steps}"
                )
            finally:
                arm.close()


def main() -> None:
    test_crn_d1_r1_exact_2ply_equivalence()
    print("[PASS] test_crn_d1_r1_exact_2ply_equivalence")
    test_crn_deep_stratification_and_batch_invariance()
    print("[PASS] test_crn_deep_stratification_and_batch_invariance")
    test_mcts_7k_exact_2ply_equivalence()
    print("[PASS] test_mcts_7k_exact_2ply_equivalence")
    test_mcts_mean_backup_batch_invariance_and_edge_cases()
    print("[PASS] test_mcts_mean_backup_batch_invariance_and_edge_cases")
    test_mcts_7head_floor_isolation_and_single_move()
    print("[PASS] test_mcts_7head_floor_isolation_and_single_move")
    test_mcts_virtual_loss_batching()
    print("[PASS] test_mcts_virtual_loss_batching")
    test_uniform_expectimax_3ply_dedup_parity()
    print("[PASS] test_uniform_expectimax_3ply_dedup_parity")
    test_mcts_seam_payout_root_and_interior()
    print("[PASS] test_mcts_seam_payout_root_and_interior")
    test_mcts_dead_leaf_reservoir_and_sibling_packer()
    print("[PASS] test_mcts_dead_leaf_reservoir_and_sibling_packer")
    test_run_multi_arm_online_mcts_end_to_end()
    print("[PASS] test_run_multi_arm_online_mcts_end_to_end")
    print("ALL PHASE 3 DEEP SEARCH TESTS PASSED")


if __name__ == "__main__":
    main()
