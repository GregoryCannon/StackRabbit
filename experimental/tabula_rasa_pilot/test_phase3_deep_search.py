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

    # 1. Both MAX and MEAN backup over deeper search (num_sims=50, k_root=0 -> all legal moves)
    for bmode in ("max", "mean"):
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
    cfg_zero = cmcts.ChanceMctsConfig(name="zero", num_sims=0, k_root=0, c_puct=1.0, prior_temp=0.2, backup_mode="mean", dedup=True)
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

    cfg_on = ds.DeepSearchConfig(name="exp3_dedup_on", depth=3, k1=4, k1_deep=3, k2=2, selective_gap_2ply=0.0, dedup=True, max_parents_chunk=64)
    cfg_off = ds.DeepSearchConfig(name="exp3_dedup_off", depth=3, k1=4, k1_deep=3, k2=2, selective_gap_2ply=0.0, dedup=False, max_parents_chunk=64)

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


def main() -> None:
    test_crn_d1_r1_exact_2ply_equivalence()
    print("[PASS] test_crn_d1_r1_exact_2ply_equivalence")
    test_crn_deep_stratification_and_batch_invariance()
    print("[PASS] test_crn_deep_stratification_and_batch_invariance")
    test_mcts_7k_exact_2ply_equivalence()
    print("[PASS] test_mcts_7k_exact_2ply_equivalence")
    test_mcts_mean_backup_batch_invariance_and_edge_cases()
    print("[PASS] test_mcts_mean_backup_batch_invariance_and_edge_cases")
    test_uniform_expectimax_3ply_dedup_parity()
    print("[PASS] test_uniform_expectimax_3ply_dedup_parity")
    print("ALL PHASE 3 DEEP SEARCH TESTS PASSED")


if __name__ == "__main__":
    main()
