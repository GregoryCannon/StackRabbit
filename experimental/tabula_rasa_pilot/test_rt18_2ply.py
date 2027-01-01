#!/usr/bin/env python3
"""Unit, parity, and CLI smoke tests for `das_qt_rt18` 1-ply & 2-ply plumbing."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PILOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PILOT_DIR))

import deep_search as ds  # noqa: E402
import delta_das as dd  # noqa: E402
import distill_2ply as d2  # noqa: E402
import harvest_2ply_7head as h2  # noqa: E402
import harvest_crn_das_anchor as hcd  # noqa: E402
import run_multi_arm as rma  # noqa: E402
import train_pilot as tp  # noqa: E402


def _make_vfull_and_delta(
    device: torch.device,
    *,
    max_lines: int = 40,
    start_level: int = 18,
    fixed_level: bool = False,
    seam_max_teq: float = 0.0,
) -> tuple[tp.ConvRowTransformer, dd.DeltaDasNet, dd.FactorizedDasModel]:
    torch.manual_seed(1234)
    base = tp.build_tabula_rasa_model(
        "rc_xs2",
        max_lines,
        32,
        start_level=start_level,
        fixed_level=fixed_level,
        base_lines=0,
        value_mode="next_piece",
        seam_max_teq=seam_max_teq,
        stationary=False,
        hl_v_min=-5.0,
        hl_v_max=20.0,
        use_das_globals=False,
        das_encoding="none",
    ).to(device)
    base.eval()
    dnet = dd.DeltaDasNet(size="tiny", beta=4.0).to(device)
    dnet.eval()
    wrapped = dd.FactorizedDasModel(base, dnet)
    wrapped.eval()
    return base, dnet, wrapped


def _save_vfull_ckpt(
    path: Path,
    base: tp.ConvRowTransformer,
    *,
    input_speed: str = "das_qt",
    max_lines: int = 40,
    start_level: int = 18,
    fixed_level: bool = False,
    seam_max_teq: float = 0.0,
) -> None:
    torch.save(
        {
            "model_size": "rc_xs2",
            "max_lines": max_lines,
            "rem_horizon": max_lines,
            "num_bins": 32,
            "start_level": start_level,
            "fixed_level": fixed_level,
            "base_lines": 0,
            "stationary": False,
            "value_mode": "next_piece",
            "input_speed": input_speed,
            "use_das_globals": False,
            "global_dim": tp.BASE_GLOBAL_DIM,
            "das_encoding": "none",
            "v_min": -5.0,
            "v_max": 20.0,
            "seam_max_teq": seam_max_teq,
            "ema_state_dict": base.state_dict(),
        },
        path,
    )


def _save_delta_ckpt(
    path: Path,
    dnet: dd.DeltaDasNet,
    *,
    input_speed: str = "das_qt_rt18",
    max_lines: int = 40,
    seam_max_teq: float = 0.0,
) -> None:
    torch.save(
        {
            "state_dict": dnet.state_dict(),
            "size": dnet.size,
            "beta": dnet.beta,
            "buckets": list(dd.DELTA_DAS_BUCKETS),
            "input_speed": input_speed,
            "max_lines": max_lines,
            "rem_horizon": max_lines,
            "start_level": 18,
            "fixed_level": False,
            "base_lines": 0,
            "stationary": False,
            "seam_max_teq": seam_max_teq,
        },
        path,
    )


def _save_stationary_l29_seam(path: Path) -> None:
    torch.manual_seed(77)
    m = tp.build_tabula_rasa_model(
        "rc_xs2", 0, 32, start_level=29, fixed_level=True, base_lines=0,
        value_mode="next_piece", seam_max_teq=0.0, stationary=True,
        hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=True, das_encoding="scalar1",
    )
    torch.save(
        {
            "model_size": "rc_xs2",
            "max_lines": 0,
            "num_bins": 32,
            "start_level": 29,
            "fixed_level": True,
            "base_lines": 0,
            "stationary": True,
            "value_mode": "next_piece",
            "input_speed": "das_qt",
            "use_das_globals": True,
            "global_dim": tp.DAS_SCALAR_GLOBAL_DIM,
            "das_encoding": "scalar1",
            "v_min": -1.5,
            "v_max": 10.0,
            "ema_state_dict": m.state_dict(),
        },
        path,
    )


def test_cur_pieces_and_rt_plan_best_cands() -> None:
    lib = tp.load_env_lib()
    with tp.CppBatchEnv(
        lib, 6, 40, 200, seed_frac=0.0, seed=42, start_level=18, fixed_level=False,
        input_speed="das_qt_rt18", stationary=False,
    ) as env:
        tot = env.expand()
        assert tot > 0
        cp0 = env.get_cur_pieces().copy()
        for g in range(6):
            assert int(cp0[g]) == int(env.piece[env.offsets[g]])
        v7 = np.linspace(0.1, 3.0, tot * 7, dtype=np.float32).reshape(tot, 7)
        env.score_rt_plans(v7, 22800.0, use_train_reward=False)
        assert env.plan_offsets is not None and env.plan_q is not None
        best_p = np.array(
            [int(np.argmax(env.plan_q[int(env.plan_offsets[g]) : int(env.plan_offsets[g + 1])])) for g in range(6)],
            dtype=np.int32,
        )
        best_cands_7 = env.get_rt_plan_best_cands(best_p)
        assert best_cands_7.shape == (6, 7)
        env.step_rt(best_p, auto_reset=False)
        assert env.chosen_cand_local is not None
        cp1 = env.get_cur_pieces().copy()
        for g in range(6):
            np_drawn = int(cp1[g])
            assert 0 <= np_drawn < 7
            assert int(env.chosen_cand_local[g]) == int(best_cands_7[g, np_drawn])

        # Invalid plan_idx raises RuntimeError.
        bad_p = np.full(6, 999999, dtype=np.int32)
        try:
            env.get_rt_plan_best_cands(bad_p)
            raise AssertionError("Expected out-of-range plan_idx to raise RuntimeError")
        except RuntimeError:
            pass

        # mark_done skips done games in expand(), sets get_cur_pieces()=0xFF and get_rt_plan_best_cands()=-1.
        done_m = np.array([1, 0, 1, 0, 1, 0], dtype=np.uint8)
        newly = env.mark_done(done_m)
        assert newly == 3
        tot_after = env.expand()
        assert tot_after > 0
        cp_after = env.get_cur_pieces().copy()
        for g in range(6):
            cnt_g = int(env.offsets[g + 1]) - int(env.offsets[g])
            if done_m[g]:
                assert cnt_g == 0 and int(cp_after[g]) == 0xFF
            else:
                assert cnt_g > 0 and 0 <= int(cp_after[g]) < 7
        v7_after = np.ones((tot_after, 7), dtype=np.float32)
        env.score_rt_plans(v7_after, 22800.0, use_train_reward=False)
        bc_after = env.get_rt_plan_best_cands(np.zeros(6, dtype=np.int32))
        for g in range(6):
            if done_m[g]:
                assert bool(np.all(bc_after[g] == -1))
            else:
                assert bool(np.all(bc_after[g] >= 0))
    print("  [ok] test_cur_pieces_and_rt_plan_best_cands")


def test_cand_valid_mask_and_boltzmann_sentinel() -> None:
    """Pruned candidates cannot win rtPlanBestCand (even with deadPieceMask) and pruned plans get -1e9."""
    lib = tp.load_env_lib()
    with tp.CppBatchEnv(
        lib, 2, 40, 200, seed_frac=0.0, seed=17, start_level=18, fixed_level=False,
        input_speed="das_qt_rt18", stationary=False,
    ) as env:
        # Game 0: empty board; Game 1: tall board where some placements have partial deadPieceMask.
        rows = np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16)
        rows[1, 3:20] = 0x3FE
        rows[1, 2] = 0x03C
        env.reset_from_boards(
            17, rows, np.array([0, 10], dtype=np.int32), np.array([18, 18], dtype=np.int32),
            np.array([0xFF, 0xFF], dtype=np.uint8), das=np.array([16, 16], dtype=np.uint8),
        )
        tot = env.expand()
        assert tot > 0
        v7 = np.linspace(1.0, 2.0, tot * 7, dtype=np.float32).reshape(tot, 7)
        total_plans_full = env.score_rt_plans(v7, 22800.0, use_train_reward=False)
        assert env.plan_offsets is not None and env.plan_q is not None
        best_p = np.array(
            [int(np.argmax(env.plan_q[int(env.plan_offsets[g]) : int(env.plan_offsets[g + 1])])) for g in range(2)],
            dtype=np.int32,
        )
        best_cands = env.get_rt_plan_best_cands(best_p)
        # Keep ONLY the optimal edges of best_p for each game; mask out every other candidate.
        mask = np.zeros(tot, dtype=np.uint8)
        for g in range(2):
            st = int(env.offsets[g])
            for np_i in range(7):
                c_loc = int(best_cands[g, np_i])
                if c_loc >= 0:
                    mask[st + c_loc] = 1

        # Poison masked-out candidates with huge values; mask must still ignore them completely.
        v7_poison = v7.copy()
        v7_poison[mask == 0] = 999.0
        total_plans_masked = env.score_rt_plans(
            v7_poison, 22800.0, use_train_reward=False, cand_valid_mask=mask,
        )
        assert total_plans_masked == total_plans_full
        q_masked = env.plan_q[:total_plans_masked].copy()

        # Verify surviving best_p keeps exact unmasked Q and masked-out plans get exact -1e9 sentinel.
        for g in range(2):
            p0, p1 = int(env.plan_offsets[g]), int(env.plan_offsets[g + 1])
            q_g = q_masked[p0:p1]
            assert np.isfinite(q_g[int(best_p[g])]) and q_g[int(best_p[g])] > 0.0
            n_pruned = int(np.sum(q_g <= -9.9e8))
            assert n_pruned > 0, f"Expected some pruned plans for game {g}, got min={float(q_g.min())}"
            assert bool(np.all(np.isclose(q_g[q_g <= -9.9e8], -1.0e9, atol=1e-2)))
            # No pruned plan can ever leak into rtPlanBestCand as a masked-out candidate.
            valid_plans = np.flatnonzero(q_g > -9.9e8)
            for vp in valid_plans:
                probe = np.zeros(2, dtype=np.int32)
                probe[g] = int(vp)
                bc = env.get_rt_plan_best_cands(probe)[g]
                st = int(env.offsets[g])
                for np_i in range(7):
                    assert mask[st + int(bc[np_i])] == 1, "Masked-out candidate leaked into rtPlanBestCand!"

        # Verify Boltzmann selection never selects a -1e9 pruned plan and doesn't blow up tau from sentinel.
        chosen_p, chosen_ent = env.select_boltzmann_plans(
            total_plans_masked, np.array([1.0, 1.0], dtype=np.float32), min_tau=0.05, max_tau=1.0, top_k=5,
        )
        for g in range(2):
            p0 = int(env.plan_offsets[g])
            assert float(q_masked[p0 + int(chosen_p[g])]) > -9.9e8
            assert np.isfinite(float(chosen_ent[g]))
    print("  [ok] test_cand_valid_mask_and_boltzmann_sentinel")


def test_infer_all7_values_dedup_parity() -> None:
    """Verify infer_all7_values_dedup matches infer_all7_values for Factorized, ZeroPenalty, and scalar1."""
    lib = tp.load_env_lib()
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    base, _dnet, wrapped = _make_vfull_and_delta(device, max_lines=40)
    zero_wrap = dd.ZeroPenaltyDasWrapper(base)

    torch.manual_seed(99)
    mono_s1 = tp.build_tabula_rasa_model(
        "rc_xs2", 40, 32, start_level=18, fixed_level=False, base_lines=0,
        value_mode="next_piece", seam_max_teq=0.0, stationary=False,
        hl_v_min=-5.0, hl_v_max=20.0, use_das_globals=True, das_encoding="scalar1",
    ).to(device)
    mono_s1.eval()
    # Also test FactorizedDasModel wrapping an embedded-DAS (scalar1) base model!
    fact_s1 = dd.FactorizedDasModel(mono_s1, _dnet)
    fact_s1.eval()

    # ZeroPenaltyDasWrapper must reject embedded-DAS (global_dim != 6) base models.
    try:
        dd.ZeroPenaltyDasWrapper(mono_s1)
        raise AssertionError("Expected ZeroPenaltyDasWrapper to reject global_dim != 6")
    except ValueError:
        pass

    # 3 distinct boards repeated across 5 different DAS levels (15 rows total -> 3 board uniques, 9 clipped DAS uniques).
    b3 = np.zeros((3, tp.BOARD_ROWS), dtype=np.uint16)
    b3[1, 15:20] = 0x3FE
    b3[2, 10:20] = 0x1FF
    rows = np.repeat(b3, 5, axis=0)
    lines = np.repeat(np.array([0, 8, 22], dtype=np.int32), 5)
    level = np.full(15, 18, dtype=np.int32)
    das = np.tile(np.array([0, 5, 10, 15, 16], dtype=np.uint8), 3)

    for label, mdl, expected_u in (
        ("FactorizedDasModel(none)", wrapped, 3),
        ("FactorizedDasModel(scalar1)", fact_s1, 3),
        ("ZeroPenaltyDasWrapper", zero_wrap, 3),
        ("monolithic_scalar1", mono_s1, 9),  # clip(d, 5, 15) collapses {0,5}->5 and {15,16}->15 => 3*3=9
    ):
        v_ref = tp.infer_all7_values(
            mdl, fe, rows, lines, level, 40, device, 64, False,
            rem_horizon=40, stationary=False, das_u8=das,
        )
        v_dedup, n_u = tp.infer_all7_values_dedup(
            lib, mdl, fe, rows, lines, level, 40, device, 64, False,
            rem_horizon=40, stationary=False, das_u8=das, dedup=True,
        )
        assert n_u == expected_u, f"{label}: expected {expected_u} uniques, got {n_u}"
        diff = float(np.max(np.abs(v_ref - v_dedup)))
        assert diff < 1e-5, f"{label}: dedup mismatch max_diff={diff}"
        # Also verify infer_values agrees with infer_all7_values!
        pieces = np.arange(15, dtype=np.uint8) % 7
        v_1d = tp.infer_values(
            mdl, fe, rows, pieces, lines, level, 40, device, 64, False,
            value_mode="next_piece", rem_horizon=40, stationary=False, das_u8=das,
        )
        v_ref_exp = (np.maximum(v_ref, 0.0) * tp.NES_TRANSITION_PROB[pieces]).sum(axis=1)
        assert float(np.max(np.abs(v_1d - v_ref_exp))) < 1e-5, f"{label}: infer_values mismatch"

    # Negative-value clamping parity: 1-ply tp.compute_rt18_plan_q_values == ds.compute_rt18_deep_plan_q_values(depth=1)
    # even when a monolithic v_min < 0 model outputs negative raw expectations.
    class _NegMonoModel(torch.nn.Module):
        def __init__(self, inner: tp.ConvRowTransformer) -> None:
            super().__init__()
            self.inner = inner
            self.global_dim = inner.global_dim
            self.das_encoding = tp.das_encoding_for_global_dim(inner.global_dim)
            self.head = inner.head

        def forward(self, x: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            b = int(x[0].shape[0])
            return torch.full((b, 7), -2.5, device=x[0].device, dtype=torch.float32)

    neg_mdl = _NegMonoModel(mono_s1).eval()
    with tp.CppBatchEnv(
        lib, 2, 40, 20, seed_frac=0.0, seed=55, start_level=18, fixed_level=False,
        input_speed="das_qt_rt18", stationary=False,
    ) as env_neg:
        tot_n = env_neg.expand()
        tp.compute_rt18_plan_q_values(
            env_neg, tot_n, neg_mdl, fe, 40, device, 64, False,
            score_unit=tp.score_unit_for_level(18), use_train_reward=False, rem_horizon=40,
        )
        assert env_neg.plan_offsets is not None and env_neg.plan_q is not None
        q_tp = env_neg.plan_q[: int(env_neg.plan_offsets[2])].copy()
        ds.compute_rt18_deep_plan_q_values(
            lib, env_neg, tot_n, neg_mdl, fe, ds.DeepSearchConfig(name="p1", depth=1),
            max_lines=40, start_level=18, fixed_level=False, score_unit=tp.score_unit_for_level(18),
            device=device, max_batch=64, use_bf16=False, rem_horizon=40,
        )
        q_ds = env_neg.plan_q[: int(env_neg.plan_offsets[2])].copy()
        assert np.allclose(q_tp, q_ds, atol=1e-6), f"Negative-v 1-ply mismatch: {q_tp} vs {q_ds}"
        assert float(q_tp.min()) >= 0.0, f"Expected non-negative clamped Q, got min={float(q_tp.min())}"
    print("  [ok] test_infer_all7_values_dedup_parity")


def test_rt18_2ply_brute_force_parity_and_seam() -> None:
    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    _base, _dnet, wrapped = _make_vfull_and_delta(device, max_lines=230, seam_max_teq=10.0)

    # 4 diverse parent boards including cap-adjacent lines=229 (hits L29 seam on any clear).
    rows = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
    rows[1, 14:20] = 0x3FE
    rows[2, 2:20] = 0x3FE
    rows[2, 0] = 0x018
    rows[3, 16:20] = 0x3FE
    lines = np.array([0, 12, 20, 229], dtype=np.int32)
    level = np.array([18, 18, 18, 28], dtype=np.int32)
    das = np.array([16, 10, 5, 15], dtype=np.uint8)
    score_unit = tp.score_unit_for_level(18)

    with tempfile.TemporaryDirectory() as td:
        seam_p = Path(td) / "l29_seam.pt"
        _save_stationary_l29_seam(seam_p)
        seam_eval = tp.SeamPayoutEvaluator(seam_p, fe, device, max_batch=256, use_bf16=False)
        seam_eval.validate_caller_regime(
            18, False, 0, 230, caller_input_speed="das_qt_rt18", caller_use_das=True, caller_name="test"
        )
        try:
            seam_eval.validate_caller_regime(
                18, False, 0, 40, caller_input_speed="das_qt_rt18", caller_use_das=True, caller_name="test"
            )
            raise AssertionError("Expected L18 max_lines=40 to fail L29 exit-level check")
        except ValueError:
            pass

        # Compare batched _expand_and_eval_2ply_v7_rt18 (BOTH rt18 and nnb, WITH live seam_eval!) vs brute-force!
        for mode_name, env_spd in (("rt18", "das_qt_rt18"), ("nnb", "das_qt")):
            v7_batched = ds._expand_and_eval_2ply_v7_rt18(
                lib, wrapped, fe, rows, lines, level, das,
                ply2_mode=mode_name, max_lines=230, start_level=18, fixed_level=False,
                score_unit=score_unit, device=device, max_batch=512, use_bf16=False,
                dedup=True, max_parents_chunk=2, stats=None, base_lines=0,
                seam_eval=seam_eval, rem_horizon=230, stationary=False, clip_v_max=20.0,
            )
            ref_v7 = np.full((4, 7), np.nan, dtype=np.float32)
            with tp.CppBatchEnv(
                lib, 1, 230, 10, seed_frac=0.0, seed=1, start_level=18, fixed_level=False,
                input_speed=env_spd, stationary=False,
            ) as env_ref:
                for bi in range(4):
                    seen_p: set[int] = set()
                    for s_try in range(1, 350):
                        if len(seen_p) == 7:
                            break
                        n_imm = env_ref.reset_from_boards(
                            s_try,
                            rows[bi : bi + 1],
                            lines[bi : bi + 1],
                            level[bi : bi + 1],
                            np.array([0xFF], dtype=np.uint8),
                            das=das[bi : bi + 1],
                        )
                        if n_imm > 0:
                            p_imm = int(env_ref.summaries[0].nextPiece)
                            if p_imm not in seen_p:
                                seen_p.add(p_imm)
                                ref_v7[bi, p_imm] = 0.0
                            continue
                        p_cur = int(env_ref.get_cur_pieces()[0])
                        if p_cur in seen_p:
                            continue
                        seen_p.add(p_cur)
                        tot = env_ref.expand()
                        if mode_name == "rt18":
                            tp.compute_rt18_plan_q_values(
                                env_ref, tot, wrapped, fe, 230, device, 512, False,
                                score_unit=score_unit, use_train_reward=False,
                                seam_eval=seam_eval, rem_horizon=230,
                            )
                            assert env_ref.plan_offsets is not None and env_ref.plan_q is not None
                            n_pl = int(env_ref.plan_offsets[1])
                            best_q = float(np.max(env_ref.plan_q[:n_pl])) if n_pl > 0 else 0.0
                        else:
                            q_arr, _ = tp.compute_candidate_q_values(
                                env_ref, tot, wrapped, fe, 230, device, 512, False,
                                score_unit=score_unit, value_mode="next_piece",
                                seam_eval=seam_eval, rem_horizon=230,
                            )
                            best_q = float(np.max(q_arr[:tot])) if tot > 0 else 0.0
                        ref_v7[bi, p_cur] = float(np.clip(best_q, 0.0, 20.0))
                    assert len(seen_p) == 7, f"Board {bi} ({mode_name}) only saw {seen_p}"

            max_diff = float(np.max(np.abs(v7_batched - ref_v7)))
            assert max_diff < 1e-4, f"2-ply {mode_name} parity mismatch: max_diff={max_diff}\n{v7_batched}\nvs\n{ref_v7}"
            if mode_name == "rt18":
                v7_rt18 = v7_batched
            else:
                v7_nnb = v7_batched

        assert float(np.min(v7_rt18 - v7_nnb)) >= -1e-4, (
            f"Expected RT18 >= NNB, min diff={float(np.min(v7_rt18 - v7_nnb))}"
        )

        # Also exercise seam_eval inside compute_rt18_deep_plan_q_values on cap-crossing board (lines=229).
        with tp.CppBatchEnv(
            lib, 2, 230, 10, seed_frac=0.0, seed=9, start_level=18, fixed_level=False,
            input_speed="das_qt_rt18", stationary=False,
        ) as env_seam:
            env_seam.reset_from_boards(
                9, rows[[0, 3]], lines[[0, 3]], level[[0, 3]],
                np.array([0xFF, 0xFF], dtype=np.uint8), das=das[[0, 3]],
            )
            tot_s = env_seam.expand()
            det: dict = {}
            n_pl_s = ds.compute_rt18_deep_plan_q_values(
                lib, env_seam, tot_s, wrapped, fe,
                ds.DeepSearchConfig(name="rt18_seam", depth=2, k1=6, ply2_mode="nnb", max_parents_chunk=8),
                max_lines=230, start_level=18, fixed_level=False, score_unit=score_unit,
                device=device, max_batch=512, use_bf16=False,
                seam_eval=seam_eval, rem_horizon=230, details_out=det,
            )
            assert n_pl_s > 0
            assert float(det["seam_payout"].max()) > 0.0, "Expected non-zero seam payout on lines=229 clears"

    # Validate tr_reduce_rt18_slots rejects NaN values, negative clip_max, and non-finite cand_reward.
    def _call_reduce(v_val: float, clip_max: float, rew_val: float) -> int:
        return int(
            lib.tr_reduce_rt18_slots(
                1,
                np.array([0], dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_float(score_unit),
                ctypes.c_float(clip_max),
                1,
                np.array([0, 1], dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                np.array([rew_val], dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                np.array([0], dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                np.array([0], dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                np.array([0], dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                np.full((1, 7), v_val, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                1,
                np.array([0, 1], dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                1,
                np.array([0, 1], dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                np.array([0], dtype=np.uint16).ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                np.zeros(1, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )

    assert _call_reduce(float("nan"), 0.0, 0.0) == -1
    assert _call_reduce(1.0, -1.0, 0.0) == -1
    assert _call_reduce(1.0, 0.0, float("inf")) == -1

    # Stationary (use_line_cap=0) RT-18 2-ply must accept curLines > 0 (cumulative lines cleared in episode).
    stat_m = tp.build_tabula_rasa_model(
        "rc_xs2", 0, 32, start_level=29, fixed_level=True, base_lines=0,
        value_mode="next_piece", seam_max_teq=0.0, stationary=True,
        hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=True, das_encoding="scalar1",
    ).to(device).eval()
    stat_rows = np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16)
    stat_rows[1, 17:20] = 0x3FE
    stat_lines = np.array([0, 14], dtype=np.int32)
    stat_level = np.array([29, 29], dtype=np.int32)
    stat_das = np.array([16, 10], dtype=np.uint8)
    v7_stat = ds._expand_and_eval_2ply_v7_rt18(
        lib, stat_m, fe, stat_rows, stat_lines, stat_level, stat_das,
        ply2_mode="rt18", max_lines=0, start_level=29, fixed_level=True,
        score_unit=tp.score_unit_for_level(29), device=device, max_batch=256,
        use_bf16=False, dedup=True, max_parents_chunk=2, stats=None,
        base_lines=0, seam_eval=None, rem_horizon=0, stationary=True, clip_v_max=10.0,
    )
    assert v7_stat.shape == (2, 7) and bool(np.all(np.isfinite(v7_stat)))
    print("  [ok] test_rt18_2ply_brute_force_parity_and_seam")


def test_rt18_active_mask_deep_eval_harvest_and_crn() -> None:
    lib = tp.load_env_lib()
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    base, _dnet, wrapped = _make_vfull_and_delta(device, max_lines=12)
    score_unit = tp.score_unit_for_level(18)

    # 1. Mixed True/False active_games_mask in compute_rt18_deep_plan_q_values matches unmasked run on active games.
    with tp.CppBatchEnv(
        lib, 4, 12, 30, seed_frac=0.0, seed=73, start_level=18, fixed_level=False,
        input_speed="das_qt_rt18", stationary=False,
    ) as env_a, tp.CppBatchEnv(
        lib, 4, 12, 30, seed_frac=0.0, seed=73, start_level=18, fixed_level=False,
        input_speed="das_qt_rt18", stationary=False,
    ) as env_b:
        tot_a = env_a.expand()
        tot_b = env_b.expand()
        assert tot_a == tot_b
        mask = np.array([True, False, True, False], dtype=bool)
        for cfg in (
            ds.DeepSearchConfig(name="m1", depth=1),
            ds.DeepSearchConfig(name="m2_k6", depth=2, k1=6, ply2_mode="nnb", max_parents_chunk=8),
            ds.DeepSearchConfig(name="m2_k0", depth=2, k1=0, ply2_mode="nnb", max_parents_chunk=8),
        ):
            ds.compute_rt18_deep_plan_q_values(
                lib, env_a, tot_a, wrapped, fe, cfg,
                max_lines=12, start_level=18, fixed_level=False, score_unit=score_unit,
                device=device, max_batch=512, use_bf16=False, active_games_mask=None,
            )
            ds.compute_rt18_deep_plan_q_values(
                lib, env_b, tot_b, wrapped, fe, cfg,
                max_lines=12, start_level=18, fixed_level=False, score_unit=score_unit,
                device=device, max_batch=512, use_bf16=False, active_games_mask=mask,
            )
            assert env_a.plan_offsets is not None and env_b.plan_offsets is not None
            assert env_a.plan_q is not None and env_b.plan_q is not None
            for g in (0, 2):
                p0, p1 = int(env_a.plan_offsets[g]), int(env_a.plan_offsets[g + 1])
                assert np.allclose(env_a.plan_q[p0:p1], env_b.plan_q[p0:p1], atol=1e-5)

    # 2. run_deep_eval for das_qt_rt18 (1ply, 2ply k1=8 nnb/rt18, 2ply k1=0 nnb/rt18) + low_das_buf capture
    captured_any_low_das = False
    for cfg in (
        ds.DeepSearchConfig(name="rt18_1ply", depth=1),
        ds.DeepSearchConfig(name="rt18_2ply_k8_nnb", depth=2, k1=8, ply2_mode="nnb", max_parents_chunk=16),
        ds.DeepSearchConfig(name="rt18_2ply_k8_rt18", depth=2, k1=8, ply2_mode="rt18", max_parents_chunk=16),
        ds.DeepSearchConfig(name="rt18_2ply_all_nnb", depth=2, k1=0, ply2_mode="nnb", max_parents_chunk=16),
        ds.DeepSearchConfig(name="rt18_2ply_all_rt18", depth=2, k1=0, ply2_mode="rt18", max_parents_chunk=16),
    ):
        ld_buf = tp.LowDasBoardBuffer(capacity=1000)
        res = ds.run_deep_eval(
            lib, wrapped, fe, cfg,
            num_games=2, seed=101, max_lines=12, eval_max_pieces=12,
            start_level=18, fixed_level=False, value_mode="next_piece",
            device=device, max_batch=512, input_speed="das_qt_rt18",
            progress_interval_sec=0.0, low_das_buf=ld_buf,
        )
        assert res["games"] == 2 and np.isfinite(res["mean_score"])
        assert "low_das_pct" in res
        if ld_buf.size > 0:
            captured_any_low_das = True
    assert captured_any_low_das, "Expected run_deep_eval low_das_buf to capture at least one d < 15 state"

    # 3. harvest_2ply_7head for das_qt_rt18 (rt18/nnb, k1=6/k1=0, max_record_cands=8)
    for p2m, k1_val, max_rc in (("rt18", 6, 8), ("nnb", 0, 8)):
        ld_buf = tp.LowDasBoardBuffer(capacity=1000)
        payload, meta = h2.harvest_2ply_7head(
            lib, wrapped, fe,
            clean_games=1, danger_games=1, batch_games=1, k1=k1_val,
            max_lines=12, max_pieces=10, start_level=18, fixed_level=False,
            value_mode="next_piece", seed=303, device=device, max_batch=512,
            use_bf16=False, max_parents_chunk=16, input_speed="das_qt_rt18",
            ply2_mode=p2m, max_record_cands=max_rc, low_das_buf=ld_buf,
        )
        assert payload["b_rows"].shape[0] > 0
        assert payload["b_v7"].shape == (payload["b_rows"].shape[0], 7)
        assert "b_das" in payload
        assert meta["input_speed"] == "das_qt_rt18"
        # Verify max_record_cands actually caps per-decision candidate count.
        dec_counts = np.diff(payload["d_offsets"])
        assert int(dec_counts.max()) <= max_rc, f"max_record_cands={max_rc} violated: max={int(dec_counts.max())}"

    # 4. harvest_crn_das_anchor: 1ply, 2ply-nnb, 2ply-rt18 (d=15 vs d=15 => delta == 0 and merged == True!)
    rows_c = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
    rows_c[1, 16:20] = 0x3FE
    lines_c = np.array([0, 2, 4, 6], dtype=np.int32)
    level_c = np.full(4, 18, dtype=np.int32)
    das_same = np.full(4, 15, dtype=np.uint8)
    for cfg_crn in (
        None,
        ds.DeepSearchConfig(name="crn2_nnb", depth=2, k1=6, ply2_mode="nnb", max_parents_chunk=16),
        ds.DeepSearchConfig(name="crn2_rt18", depth=2, k1=6, ply2_mode="rt18", max_parents_chunk=16),
    ):
        out_same = hcd.run_paired_crn_batch(
            lib, wrapped, fe, None, rows_c, lines_c, level_c, das_same,
            ref_das=15, stop_das=15, horizon=4, max_lines=12, rem_horizon=12,
            start_level=18, fixed_level=False, base_lines=0, stationary=False,
            score_unit=score_unit, device=device, max_batch=512,
            seed=555, input_speed="das_qt_rt18", rt_search_cfg=cfg_crn,
        )
        assert np.allclose(out_same["delta"], 0.0, atol=1e-6), f"Expected 0 delta on d=15 vs 15: {out_same['delta']}"
        assert bool(out_same["merged"].all()), f"Expected all surviving d=15 vs 15 pairs merged: {out_same['merged']}"

    # ZeroPenaltyDasWrapper on d=5 vs d=15 + collect_fresh_boards under das_qt_rt18
    zero_wrap = dd.ZeroPenaltyDasWrapper(base)
    out_zero = hcd.run_paired_crn_batch(
        lib, zero_wrap, fe, None, rows_c, lines_c, level_c, np.full(4, 5, dtype=np.uint8),
        ref_das=15, stop_das=15, horizon=4, max_lines=12, rem_horizon=12,
        start_level=18, fixed_level=False, base_lines=0, stationary=False,
        score_unit=score_unit, device=device, max_batch=512,
        seed=556, input_speed="das_qt_rt18",
    )
    assert bool(np.all(np.isfinite(out_zero["delta"])))

    fr_r, fr_l, fr_lv = hcd.collect_fresh_boards(
        lib, wrapped, fe, None,
        num_boards=16, rollout_games=4, max_lines=12, rem_horizon=12,
        start_level=18, fixed_level=False, base_lines=0, stationary=False,
        score_unit=score_unit, burst_game_frac=0.0, device=device, max_batch=512,
        seed=777, input_speed="das_qt_rt18",
    )
    assert fr_r.shape == (16, tp.BOARD_ROWS) and fr_l.shape == (16,) and fr_lv.shape == (16,)

    # Boundary guards on run_paired_crn_batch / collect_fresh_boards: reject non-DAS speed & invalid rt_search_cfg.
    for bad_spd, bad_cfg in (
        ("10hz", None),
        ("das_qt", ds.DeepSearchConfig(name="bad_nnb", depth=2, k1=6)),
        ("das_qt_rt18", ds.DeepSearchConfig(name="bad_d3", depth=3, k1=6, k2=2)),
    ):
        try:
            hcd.run_paired_crn_batch(
                lib, wrapped, fe, None, rows_c, lines_c, level_c, das_same,
                ref_das=15, stop_das=15, horizon=2, max_lines=12, rem_horizon=12,
                start_level=18, fixed_level=False, base_lines=0, stationary=False,
                score_unit=score_unit, device=device, max_batch=512,
                seed=555, input_speed=bad_spd, rt_search_cfg=bad_cfg,
            )
            raise AssertionError(f"Expected run_paired_crn_batch({bad_spd}, {bad_cfg}) to fail")
        except ValueError:
            pass

    # NNB joint 1-ply CRN dead-spawn tiebreak + reused env_cache parity vs sequential _step_one_arm_active_only.
    class _ZeroModel(torch.nn.Module):
        def __init__(self, inner: tp.ConvRowTransformer) -> None:
            super().__init__()
            self.inner = inner
            self.global_dim = inner.global_dim
            self.head = inner.head

        def forward(self, x: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            return torch.zeros((int(x[0].shape[0]), 7), device=x[0].device, dtype=torch.float32)

    zero_nnb_m = tp.build_tabula_rasa_model(
        "rc_xs2", 12, 32, start_level=18, fixed_level=False, base_lines=0,
        value_mode="next_piece", seam_max_teq=0.0, stationary=False,
        hl_v_min=-5.0, hl_v_max=20.0, use_das_globals=True, das_encoding="scalar1",
    ).to(device).eval()
    zero_nnb = _ZeroModel(zero_nnb_m).eval()
    rows_tie = np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16)
    rows_tie[0, 3:20] = 0x3FE  # near-death board where dead-spawn and surviving 0-value moves coexist
    rows_tie[1, 16:20] = 0x3FE
    with tp.CppBatchEnv(
        lib, 2, 12, 5, seed_frac=0.0, seed=1, start_level=18, fixed_level=False,
        input_speed="das_qt", stationary=False,
    ) as ea_reuse, tp.CppBatchEnv(
        lib, 2, 12, 5, seed_frac=0.0, seed=1, start_level=18, fixed_level=False,
        input_speed="das_qt", stationary=False,
    ) as eb_reuse:
        for s_run in (88, 89):
            out_r = hcd.run_paired_crn_batch(
                lib, zero_nnb, fe, None, rows_tie, np.array([0, 2], dtype=np.int32),
                np.array([18, 18], dtype=np.int32), np.array([5, 10], dtype=np.uint8),
                ref_das=15, stop_das=15, horizon=3, max_lines=12, rem_horizon=12,
                start_level=18, fixed_level=False, base_lines=0, stationary=False,
                score_unit=score_unit, device=device, max_batch=512,
                seed=s_run, envs=(ea_reuse, eb_reuse), input_speed="das_qt",
            )
            assert bool(np.all(np.isfinite(out_r["delta"])))
    print("  [ok] test_rt18_active_mask_deep_eval_harvest_and_crn")


def test_cli_validation_and_e2e_subprocesses() -> None:
    device = torch.device("cpu")
    base, dnet, _wrapped = _make_vfull_and_delta(device, max_lines=40)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        vfull_p = td_p / "vfull_nnb.pt"
        dd_p = td_p / "delta_rt18.pt"
        _save_vfull_ckpt(vfull_p, base, input_speed="das_qt", max_lines=40)
        _save_delta_ckpt(dd_p, dnet, input_speed="das_qt_rt18", max_lines=40)

        # 0. load_and_wrap_delta_das cross-speed and non-DAS validation
        reg_meta = {
            "input_speed": "das_qt", "max_lines": 40, "rem_horizon": 40,
            "start_level": 18, "fixed_level": False, "base_lines": 0,
            "stationary": False, "seam_max_teq": 0.0,
        }
        try:
            dd.load_and_wrap_delta_das(base, dd_p, reg_meta, device, allow_cross_speed=False)
            raise AssertionError("Expected cross-speed delta_das without allow_cross_speed to fail")
        except ValueError:
            pass
        wrapped_ok, _ = dd.load_and_wrap_delta_das(base, dd_p, reg_meta, device, allow_cross_speed=True)
        assert isinstance(wrapped_ok, dd.FactorizedDasModel)
        try:
            dd.load_and_wrap_delta_das(
                base, dd_p, dict(reg_meta, input_speed="10hz"), device, allow_cross_speed=True
            )
            raise AssertionError("Expected non-DAS caller to fail even with allow_cross_speed=True")
        except ValueError:
            pass

        # 1. harvest_2ply_7head CLI validation + subprocess smoke + merge ply2_mode mismatch + distill_2ply E2E
        h2_parser = h2.build_arg_parser()
        h2_base = [
            "--teacher-ckpt", str(vfull_p),
            "--teacher-model-size", "rc_xs2",
            "--delta-das-ckpt", str(dd_p),
            "--allow-cross-speed-teacher",
            "--out-path", str(td_p / "h2_out.npz"),
            "--save-low-das-npz", str(td_p / "h2_lowdas.npz"),
            "--input-speed", "das_qt_rt18",
            "--ply2-mode", "nnb",
            "--k1", "0",
            "--max-record-cands", "8",
            "--clean-games", "2",
            "--danger-games", "2",
            "--batch-games", "2",
            "--max-lines", "40",
            "--max-pieces", "10",
            "--num-bins", "32",
            "--hl-v-min", "-5.0",
            "--hl-v-max", "20.0",
            "--no-fixed-level",
            "--start-level", "18",
            "--max-parents-chunk", "16",
            "--overwrite",
        ]
        h2.validate_harvest_args(h2_parser.parse_args(h2_base))
        for bad_flag in (["--extra-rand-prob", "0.1"], ["--include-burst-cand"], ["--max-record-cands", "1"]):
            try:
                h2.validate_harvest_args(h2_parser.parse_args(h2_base + bad_flag))
                raise AssertionError(f"Expected {bad_flag} to fail under das_qt_rt18")
            except ValueError:
                pass
        try:
            h2.validate_harvest_args(h2_parser.parse_args(h2_base + ["--input-speed", "das_qt"]))
            raise AssertionError("Expected --k1 0 to fail under das_qt")
        except ValueError:
            pass

        res_h2 = subprocess.run(
            [sys.executable, str(PILOT_DIR / "harvest_2ply_7head.py")] + h2_base,
            capture_output=True, text=True, check=False,
        )
        assert res_h2.returncode == 0, f"harvest_2ply_7head rt18 smoke failed:\n{res_h2.stdout}\n{res_h2.stderr}"
        assert (td_p / "h2_out.npz").is_file()
        assert (td_p / "h2_lowdas.npz").is_file()

        # Verify --save-low-das-npz refuses to overwrite existing file without --overwrite!
        h2_no_ow = [a for a in h2_base if a != "--overwrite"]
        h2_no_ow[h2_no_ow.index("--out-path") + 1] = str(td_p / "h2_out_new.npz")
        res_h2_ow = subprocess.run(
            [sys.executable, str(PILOT_DIR / "harvest_2ply_7head.py")] + h2_no_ow,
            capture_output=True, text=True, check=False,
        )
        assert res_h2_ow.returncode != 0, "Expected --save-low-das-npz without --overwrite to fail"

        # Verify merge_harvest_files rejects mismatched ply2_mode shards!
        h2_rt18_p = td_p / "h2_out_rt18.npz"
        h2_rt18_cmd = list(h2_base)
        h2_rt18_cmd[h2_rt18_cmd.index("--out-path") + 1] = str(h2_rt18_p)
        h2_rt18_cmd[h2_rt18_cmd.index("--ply2-mode") + 1] = "rt18"
        h2_rt18_cmd[h2_rt18_cmd.index("--clean-games") + 1] = "1"
        h2_rt18_cmd[h2_rt18_cmd.index("--danger-games") + 1] = "0"
        h2_rt18_cmd[h2_rt18_cmd.index("--k1") + 1] = "6"
        res_h2_b = subprocess.run(
            [sys.executable, str(PILOT_DIR / "harvest_2ply_7head.py")] + h2_rt18_cmd,
            capture_output=True, text=True, check=False,
        )
        assert res_h2_b.returncode == 0, f"Second shard harvest failed:\n{res_h2_b.stderr}"
        try:
            h2.merge_harvest_files([td_p / "h2_out.npz", h2_rt18_p], td_p / "merged.npz", overwrite=True)
            raise AssertionError("Expected merge_harvest_files to reject ply2_mode/k1 mismatch")
        except ValueError:
            pass

        # 1b. distill_2ply.py validation + E2E subprocess on h2_out.npz under --input-speed das_qt_rt18
        #     (including --diff-weight > 0 where harvest k1 > k_pad is allowed via max_record_cands <= k_pad).
        d2_parser = d2.build_arg_parser()
        d2_argv = [
            "--run-name", "distill_rt18",
            "--harvest-path", str(td_p / "h2_out.npz"),
            "--out-dir", str(td_p),
            "--model-size", "rc_xs2",
            "--input-speed", "das_qt_rt18",
            "--das-encoding", "none",
            "--delta-das-ckpt", str(dd_p),
            "--no-fixed-level",
            "--start-level", "18",
            "--max-lines", "40",
            "--num-bins", "32",
            "--hl-v-min", "-5.0",
            "--hl-v-max", "20.0",
            "--epochs", "1",
            "--max-steps", "2",
            "--batch-size", "32",
            "--k-pad", "8",
            "--diff-weight", "1.0",
            "--eval-games", "2",
            "--eval-max-pieces", "12",
            "--overwrite",
        ]
        d2_args = d2_parser.parse_args(d2_argv)
        d2.validate_distill_args(d2_args)
        # Cross-speed init & dead-only anchor opt-in guards.
        vfull_ck = torch.load(vfull_p, map_location="cpu", weights_only=False)
        try:
            d2.validate_init_ckpt(vfull_ck, d2_args, seam_max_teq=0.0)
            raise AssertionError("Expected cross-speed init without --allow-cross-speed-init to fail")
        except ValueError:
            pass
        d2_args_cs = d2_parser.parse_args(d2_argv + ["--init-ckpt", str(vfull_p), "--allow-cross-speed-init"])
        d2.validate_distill_args(d2_args_cs)
        assert d2.validate_init_ckpt(vfull_ck, d2_args_cs, seam_max_teq=0.0) == "ema_state_dict"
        anc_meta_nnb = {
            "mode": "single", "max_lines": 40, "rem_horizon": 40, "start_level": 18, "fixed_level": False,
            "base_lines": 0, "input_speed": "das_qt", "use_das_globals": True, "stationary": False, "seam_ckpt": "",
        }
        try:
            d2.validate_anchor_meta(anc_meta_nnb, d2_args, seam_ckpt_path=None)
            raise AssertionError("Expected cross-speed anchor without opt-in to fail")
        except ValueError:
            pass
        d2_args_da = d2_parser.parse_args(
            d2_argv + ["--batch-size", "40", "--anchor-npz", str(td_p / "h2_out.npz"), "--anchor-batch", "4", "--anchor-weight", "0.25", "--anchor-dead-only", "--allow-cross-speed-dead-anchor"]
        )
        d2.validate_distill_args(d2_args_da)
        d2.validate_anchor_meta(anc_meta_nnb, d2_args_da, seam_ckpt_path=None)
        # validate_harvest_meta must accept k1=12 > k_pad=8 when max_cands_per_decision <= 8!
        d2.validate_harvest_meta(
            {
                "max_lines": 40, "rem_horizon": 40, "start_level": 18, "fixed_level": False,
                "base_lines": 0, "value_mode": "next_piece", "input_speed": "das_qt_rt18",
                "use_das_globals": True, "stationary": False, "seam_ckpt": "",
                "k1": 12, "max_cands_per_decision": 8,
            },
            d2_args,
            seam_ckpt_path=None,
        )
        res_d2 = subprocess.run(
            [sys.executable, str(PILOT_DIR / "distill_2ply.py")] + d2_argv,
            capture_output=True, text=True, check=False,
        )
        assert res_d2.returncode == 0, f"distill_2ply rt18 E2E failed:\n{res_d2.stdout}\n{res_d2.stderr}"
        assert (td_p / "distill_rt18" / "latest.pt").is_file()

        # 2. harvest_crn_das_anchor CLI guards + subprocess smokes (2ply + 1ply ZeroPenaltyDasWrapper)
        crn_parser = hcd.build_arg_parser()
        crn_base = [
            "--ckpt", str(vfull_p),
            "--eval-input-speed", "das_qt_rt18",
            "--rollout-games", "4",
            "--burst-game-frac", "0.0",
            "--num-boards", "6",
            "--test-das", "5",
            "--rollouts-per-board", "2",
            "--horizon", "3",
            "--batch-size", "12",
            "--out-path", str(td_p / "crn_zero.npz"),
            "--overwrite",
        ]
        hcd.validate_args(crn_parser.parse_args(crn_base))
        for bad_crn in (
            ["--eval-input-speed", "das_qt", "--search-mode", "2ply"],
            ["--allow-cross-speed-delta-das"],
            ["--ply2-k1", "1"],
        ):
            try:
                hcd.validate_args(crn_parser.parse_args(crn_base + bad_crn))
                raise AssertionError(f"Expected CRN guard {bad_crn} to fail")
            except ValueError:
                pass
        # Subprocess smoke WITHOUT --delta-das-ckpt (exercises ZeroPenaltyDasWrapper CLI path)
        res_crn0 = subprocess.run(
            [sys.executable, str(PILOT_DIR / "harvest_crn_das_anchor.py")] + crn_base,
            capture_output=True, text=True, check=False,
        )
        assert res_crn0.returncode == 0, f"harvest_crn_das_anchor zero-penalty smoke failed:\n{res_crn0.stdout}\n{res_crn0.stderr}"
        assert (td_p / "crn_zero.npz").is_file()

        crn_out = td_p / "crn_rt18.npz"
        res_crn = subprocess.run(
            [
                sys.executable, str(PILOT_DIR / "harvest_crn_das_anchor.py"),
                "--ckpt", str(vfull_p),
                "--delta-das-ckpt", str(dd_p),
                "--eval-input-speed", "das_qt_rt18",
                "--search-mode", "2ply",
                "--ply2-mode", "nnb",
                "--ply2-k1", "6",
                "--ply2-max-parents-chunk", "16",
                "--rollout-games", "4",
                "--burst-game-frac", "0.0",
                "--num-boards", "6",
                "--test-das", "5",
                "--rollouts-per-board", "2",
                "--horizon", "3",
                "--batch-size", "12",
                "--out-path", str(crn_out),
                "--overwrite",
            ],
            capture_output=True, text=True, check=False,
        )
        assert res_crn.returncode == 0, f"harvest_crn_das_anchor rt18 smoke failed:\n{res_crn.stdout}\n{res_crn.stderr}"
        assert crn_out.is_file()

        # 3. run_multi_arm validation + E2E smoke with --dead-weight > 0 and --frozen-actor-ckpt
        rma_parser = rma.build_arg_parser()
        rma_base = [
            "--suite-name", "rt18_smoke",
            "--out-dir", str(td_p),
            "--arms", "free:-1",
            "--model-size", "rc_xs2",
            "--value-mode", "next_piece",
            "--input-speed", "das_qt_rt18",
            "--das-encoding", "none",
            "--delta-das-ckpt", str(dd_p),
            "--no-fixed-level",
            "--start-level", "18",
            "--max-lines", "40",
            "--num-bins", "32",
            "--hl-v-min", "-5.0",
            "--hl-v-max", "20.0",
            "--scaffold-opt-steps", "0",
            "--dead-cand-max-per-tick", "4",
            "--dead-weight", "0.25",
            "--dead-batch", "4",
            "--actor-fp16-trunk",
        ]
        rma.validate_multi_args(rma_parser.parse_args(rma_base))
        # das_qt_rt18 supports 3-style organic bursts via candidate overrides when k1=0 (or 1-ply).
        rma.validate_multi_args(rma_parser.parse_args(rma_base + ["--burst-game-frac", "0.2"]))
        try:
            rma.validate_multi_args(
                rma_parser.parse_args(
                    rma_base
                    + [
                        "--search-mode", "full_2ply",
                        "--rt18-ply2-mode", "nnb",
                        "--rt18-ply2-k1", "4",
                        "--burst-game-frac", "0.2",
                    ]
                )
            )
            raise AssertionError("Expected --burst-game-frac > 0 with rt18_ply2_k1 > 0 to fail")
        except ValueError:
            pass

        vfull_rt18_p = td_p / "vfull_rt18.pt"
        _save_vfull_ckpt(vfull_rt18_p, base, input_speed="das_qt_rt18", max_lines=40)
        cmd_rma = [
            sys.executable, str(PILOT_DIR / "run_multi_arm.py"),
            "--suite-name", "rt18_e2e",
            "--out-dir", str(td_p),
            "--arms", "free:-1",
            "--model-size", "rc_xs2",
            "--value-mode", "next_piece",
            "--input-speed", "das_qt_rt18",
            "--das-encoding", "none",
            "--delta-das-ckpt", str(dd_p),
            "--frozen-actor-ckpt", str(vfull_rt18_p),
            "--no-fixed-level",
            "--start-level", "18",
            "--max-lines", "40",
            "--num-bins", "32",
            "--hl-v-min", "-5.0",
            "--hl-v-max", "20.0",
            "--scaffold-opt-steps", "0",
            "--max-opt-steps", "2",
            "--num-games", "4",
            "--max-pieces", "30",
            "--eval-max-pieces", "20",
            "--eval-games", "2",
            "--final-eval-games", "2",
            "--min-replay", "8",
            "--batch-size", "8",
            "--ema-flush-min", "8",
            "--dead-cand-max-per-tick", "4",
            "--dead-weight", "0.25",
            "--dead-batch", "4",
            "--skip-final-shootout",
            "--overwrite",
        ]
        if torch.backends.mps.is_available():
            cmd_rma.append("--actor-fp16-trunk")
        res_rma = subprocess.run(cmd_rma, capture_output=True, text=True, check=False)
        assert res_rma.returncode == 0, f"run_multi_arm rt18 smoke failed:\n{res_rma.stdout}\n{res_rma.stderr}"
        ckpt = torch.load(td_p / "rt18_e2e" / "free" / "latest.pt", map_location="cpu", weights_only=False)
        assert ckpt["input_speed"] == "das_qt_rt18"
        assert ckpt["global_dim"] == tp.BASE_GLOBAL_DIM
        assert ckpt["das_encoding"] == "none"
    print("  [ok] test_cli_validation_and_e2e_subprocesses")


def test_rt18_online_full_2ply_and_pack_siblings() -> None:
    """Tests RT-18 ply-2 dead-leaf collection, pack_rt18_siblings, and online full_2ply E2E."""
    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    torch.manual_seed(91)
    base = tp.build_tabula_rasa_model(
        "rc_xs2", 40, 32, start_level=18, fixed_level=False, value_mode="next_piece",
        hl_v_min=-5.0, hl_v_max=20.0, use_das_globals=False, das_encoding="none",
    ).to(device)
    dnet = dd.DeltaDasNet(size="xs2", beta=4.0).to(device)
    wrapped = dd.FactorizedDasModel(base, dnet).to(device)
    wrapped.eval()

    # 1. Near-full boards trigger multi-chunk water-filled ply-2 dead leaves in both nnb and rt18 ply2_mode,
    #    include_v1_in_details=False preserves exact plan_q / v7_2ply while skipping ply-1, and early returns
    #    clear stale dead_out / details_out dicts cleanly.
    r_high = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
    r_high[:, 3:] = np.uint16(0b1111111110)
    with tp.CppBatchEnv(
        lib, 4, 40, 40, seed_frac=0.0, seed=101, start_level=18, fixed_level=False,
        base_lines=0, input_speed="das_qt_rt18", stationary=False,
    ) as env:
        env.reset_from_boards(
            101, r_high, np.zeros(4, dtype=np.int32), np.full(4, 18, dtype=np.int32),
            np.zeros(4, dtype=np.uint8), das=np.full(4, 16, dtype=np.uint8),
        )
        total = env.expand()
        assert total > 0
        # Negative contract checks on compute_rt18_deep_plan_q_values
        stale_dead = {"stale": np.zeros(1)}
        stale_det = {"stale": 1}
        assert ds.compute_rt18_deep_plan_q_values(
            lib, env, 0, wrapped, fe, ds.DeepSearchConfig(name="z", depth=2, k1=0, ply2_mode="nnb"),
            max_lines=40, start_level=18, fixed_level=False, score_unit=tp.score_unit_for_level(18),
            device=device, max_batch=64, use_bf16=False, details_out=stale_det, dead_out=stale_dead,
        ) == 0
        assert not stale_dead and not stale_det
        for bad_cfg, bad_dmc in (
            (ds.DeepSearchConfig(name="d1", depth=1), 4),
            (ds.DeepSearchConfig(name="d2", depth=2, k1=0, ply2_mode="nnb"), -1),
        ):
            try:
                ds.compute_rt18_deep_plan_q_values(
                    lib, env, total, wrapped, fe, bad_cfg,
                    max_lines=40, start_level=18, fixed_level=False, score_unit=tp.score_unit_for_level(18),
                    device=device, max_batch=64, use_bf16=False, dead_out={}, dead_max_collect=bad_dmc,
                )
                raise AssertionError(f"Expected ValueError for {(bad_cfg.name, bad_dmc)}")
            except ValueError:
                pass

        for p2m in ("nnb", "rt18"):
            # max_parents_chunk=2 exercises multi-chunk water-filling across expansion chunks.
            cfg = ds.DeepSearchConfig(name=f"t_{p2m}", depth=2, k1=0, ply2_mode=p2m, max_parents_chunk=2)
            det_full: dict[str, object] = {}
            det_nov1: dict[str, object] = {}
            dead_out: dict[str, np.ndarray] = {"stale": np.zeros(1)}
            n_pl1 = ds.compute_rt18_deep_plan_q_values(
                lib, env, total, wrapped, fe, cfg,
                max_lines=40, start_level=18, fixed_level=False,
                score_unit=tp.score_unit_for_level(18), device=device, max_batch=256, use_bf16=False,
                clip_v_max=20.0, details_out=det_full, include_v1_in_details=True,
            )
            pq1 = env.plan_q[:n_pl1].copy()
            n_pl2 = ds.compute_rt18_deep_plan_q_values(
                lib, env, total, wrapped, fe, cfg,
                max_lines=40, start_level=18, fixed_level=False,
                score_unit=tp.score_unit_for_level(18), device=device, max_batch=256, use_bf16=False,
                clip_v_max=20.0, details_out=det_nov1, include_v1_in_details=False,
                dead_out=dead_out, dead_max_collect=6,
            )
            assert n_pl1 == n_pl2
            assert np.allclose(pq1, env.plan_q[:n_pl2], atol=1e-6), f"plan_q drift on {p2m}"
            assert det_full["v7_1ply"] is not None and det_nov1["v7_1ply"] is None
            assert np.allclose(det_full["v7_2ply"], det_nov1["v7_2ply"], atol=1e-6)
            assert "stale" not in dead_out
            assert dead_out and 1 <= dead_out["rows"].shape[0] <= 6, f"Expected 1..6 ply-2 dead leaves on {p2m}"
            assert dead_out["das"].shape[0] == dead_out["rows"].shape[0]

    # 2. Verify pack_rt18_siblings edge cases (descending q2, out-of-top-k chosen retention,
    #    real-board padding when k < k_pad, has_seam=True/False, collect_v7=False) + live train_step_v2diff.
    with tp.CppBatchEnv(
        lib, 4, 40, 40, seed_frac=0.0, seed=102, start_level=18, fixed_level=False,
        base_lines=0, input_speed="das_qt_rt18", stationary=False,
    ) as env_e:
        total_e = env_e.expand()
        assert total_e > 0
        det_e: dict[str, object] = {}
        cfg_e = ds.DeepSearchConfig(name="pack_t", depth=2, k1=0, ply2_mode="nnb", max_parents_chunk=32)
        ds.compute_rt18_deep_plan_q_values(
            lib, env_e, total_e, wrapped, fe, cfg_e,
            max_lines=40, start_level=18, fixed_level=False,
            score_unit=tp.score_unit_for_level(18), device=device, max_batch=256, use_bf16=False,
            clip_v_max=20.0, details_out=det_e, include_v1_in_details=False,
        )
        # Empty board has > 6 candidates per game, so k_pad=4 exercises truncation + chosen retention.
        k_pad = 4
        v7_2e = det_e["v7_2ply"].copy()
        sp_e = np.full(total_e, 3.5, dtype=np.float32)
        kept_e = list(det_e["kept_cands"])
        # Force the worst candidate in game 0 to be chosen_cand_local and verify it lands in slot -1.
        c0 = kept_e[0][1]
        assert c0.size > k_pad
        v7_2e[c0[-1]] = 0.0
        v7_2e[c0[:-1]] = 5.0
        fake_chosen = np.full(4, -1, dtype=np.int32)
        fake_chosen[0] = int(c0[-1] - env_e.offsets[0])
        sib_tr = ds.pack_rt18_siblings(
            env_e, total_e, v7_2e, sp_e, kept_e, k_pad, np.float32(1.0 / tp.score_unit_for_level(18)),
            has_seam=False, v_max=20.0, collect_v7=True, chosen_cand_local=fake_chosen,
        )
        assert sib_tr and sib_tr["rows"].shape == (4, k_pad, tp.BOARD_ROWS)
        assert np.all(sib_tr["best_j"] == 0)
        assert np.array_equal(sib_tr["rows"][0, -1], env_e.rows[c0[-1]]), "Out-of-top-k chosen cand not retained"
        assert np.all(sib_tr["seam_payout"] == 0.0)
        assert np.all(sib_tr["q2"][:, 0] >= sib_tr["q2"][:, 1])
        # Verify collect_v7=False omits v7/v7_mask and k < k_pad pads with best sibling.
        short_kept = [(0, c0[:2])]
        sib_short = ds.pack_rt18_siblings(
            env_e, total_e, v7_2e, sp_e, short_kept, 5, np.float32(1.0 / tp.score_unit_for_level(18)),
            has_seam=True, v_max=20.0, collect_v7=False,
        )
        assert "v7" not in sib_short and "v7_mask" not in sib_short
        assert np.allclose(sib_short["valid_mask"][0], [1.0, 1.0, 0.0, 0.0, 0.0])
        assert np.array_equal(sib_short["rows"][0, 2], sib_short["rows"][0, 0])
        # Verify hit_cap == 1 with has_seam=True zeroes v7_mask and preserves seam_payout.
        orig_term = int(env_e.terminal[c0[0]])
        orig_hit = int(env_e.hit_line_cap[c0[0]])
        env_e.terminal[c0[0]] = 1
        env_e.hit_line_cap[c0[0]] = 1
        try:
            sib_seam = ds.pack_rt18_siblings(
                env_e, total_e, v7_2e, sp_e, [(0, c0[:3])], 3, np.float32(1.0 / tp.score_unit_for_level(18)),
                has_seam=True, v_max=20.0, collect_v7=True,
            )
            cap_pos = np.flatnonzero(sib_seam["seam_payout"][0] > 0.0)
            assert cap_pos.size == 1 and float(sib_seam["v7_mask"][0, int(cap_pos[0])]) == 0.0
        finally:
            env_e.terminal[c0[0]] = orig_term
            env_e.hit_line_cap[c0[0]] = orig_hit

        # Live train_step_v2diff(mask_low_das=True) on packed RT-18 siblings + dead leaves
        buf = tp.SibDiffReplayBuffer(64, k_pad=k_pad, store_das=True, store_v7=True)
        buf.add_batch(sib_tr)
        assert buf.size == 4
        opt = torch.optim.AdamW(base.parameters(), lr=1e-4)
        ret_b = (
            env_e.rows[:4].copy(),
            np.zeros(4, dtype=np.uint8),
            np.zeros(4, dtype=np.int32),
            np.full(4, 18, dtype=np.int32),
            np.full(4, 5.0, dtype=np.float32),
            np.full(4, 16, dtype=np.uint8),
        )
        dead_b = {
            "rows": r_high[:2].copy(),
            "lines": np.zeros(2, dtype=np.int32),
            "level": np.full(2, 18, dtype=np.int32),
            "das": np.full(2, 16, dtype=np.uint8),
            "v7": np.zeros((2, tp.NUM_PIECES), dtype=np.float32),
            "mask": np.ones((2, tp.NUM_PIECES), dtype=np.float32),
        }
        extra_l: dict[str, float] = {}
        tot_l, ret_l, diff_l, _ = tp.train_step_v2diff(
            base, fe, opt, ret_b, 40, device, False, 1.0,
            sib_batch=buf.sample(2, np.random.default_rng(7)),
            diff_weight=1.0, sib_v7_weight=0.5, dead_batch=dead_b, dead_weight=0.25,
            extra_losses_out=extra_l, mask_low_das=True,
        )
        assert np.isfinite(tot_l) and np.isfinite(ret_l) and np.isfinite(diff_l)
        assert "sib_v7" in extra_l and "dead" in extra_l and np.isfinite(extra_l["sib_v7"])

    # 3. E2E subprocess of run_multi_arm.py with das_qt_rt18 --search-mode full_2ply (k1=0, nnb)
    with tempfile.TemporaryDirectory(prefix="rt18_online_2ply_") as td:
        td_p = Path(td)
        dd_p = td_p / "dd_rt18.pt"
        vfull_p = td_p / "vfull_rt18.pt"
        ld_p = td_p / "captured_low_das.npz"
        _save_delta_ckpt(dd_p, dnet, input_speed="das_qt_rt18", max_lines=40)
        _save_vfull_ckpt(vfull_p, base, input_speed="das_qt_rt18", max_lines=40)
        cmd = [
            sys.executable, str(PILOT_DIR / "run_multi_arm.py"),
            "--suite-name", "rt18_full2_e2e",
            "--out-dir", str(td_p),
            "--arms", "free:-1",
            "--model-size", "rc_xs2",
            "--value-mode", "next_piece",
            "--input-speed", "das_qt_rt18",
            "--search-mode", "full_2ply",
            "--rt18-ply2-mode", "nnb",
            "--rt18-ply2-k1", "0",
            "--rt18-sib-k-pad", "8",
            "--das-encoding", "none",
            "--delta-das-ckpt", str(dd_p),
            "--init-ckpts", f"free:{vfull_p}",
            "--no-fixed-level",
            "--start-level", "18",
            "--max-lines", "40",
            "--num-bins", "32",
            "--hl-v-min", "-5.0",
            "--hl-v-max", "20.0",
            "--scaffold-opt-steps", "0",
            "--max-opt-steps", "2",
            "--num-games", "4",
            "--max-pieces", "24",
            "--eval-max-pieces", "16",
            "--eval-games", "2",
            "--final-eval-games", "2",
            "--min-replay", "8",
            "--batch-size", "8",
            "--ema-flush-min", "8",
            "--diff-weight", "1.0",
            "--sib-v7-weight", "0.5",
            "--diff-batch-dec", "2",
            "--sib-replay-capacity", "128",
            "--dead-cand-max-per-tick", "4",
            "--ply2-dead-max-per-tick", "4",
            "--dead-weight", "0.25",
            "--dead-batch", "4",
            "--save-low-das-npz", str(ld_p),
            "--skip-final-shootout",
            "--overwrite",
        ]
        if torch.backends.mps.is_available():
            cmd.append("--actor-fp16-trunk")
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"run_multi_arm rt18 full_2ply smoke failed:\n{res.stdout}\n{res.stderr}"
        ckpt = torch.load(td_p / "rt18_full2_e2e" / "free" / "latest.pt", map_location="cpu", weights_only=False)
        assert ckpt["input_speed"] == "das_qt_rt18"
        assert ckpt["search_mode"] == "full_2ply"
        assert ckpt["rt18_ply2_mode"] == "nnb"
        assert ckpt["rt18_ply2_k1"] == 0
        assert ckpt["rt18_sib_k_pad"] == 8
        assert ckpt["opt_steps"] == 2
        assert ckpt["sp_boards"] > 0
        assert ld_p.is_file(), "Expected save_low_das_npz output"
        with np.load(ld_p) as zld:
            assert set(("b_rows", "b_lines", "b_level", "b_das")).issubset(zld.files)
            if zld["b_das"].size > 0:
                assert int(zld["b_das"].max()) < tp.DAS_FULL_THRESHOLD
    print("  [ok] test_rt18_online_full_2ply_and_pack_siblings")


def test_rt18_organic_burst_override_and_trace_cut() -> None:
    """Verifies RT-18 candidate overrides, Retrace burst cut, band routing, and CLI E2E."""
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = tp.load_env_lib()
    with tp.CppBatchEnv(
        lib,
        num_games=4,
        max_lines=40,
        max_pieces=40,
        seed_frac=0.0,
        seed=20261291,
        start_level=18,
        fixed_level=False,
        input_speed="das_qt_rt18",
        stationary=False,
    ) as env:
        total = env.expand()
        assert total > 0
        v7 = np.ones((total, tp.NUM_PIECES), dtype=np.float32)
        total_plans = env.score_rt_plans(v7, tp.SCORE_UNIT_L18_TETRIS, use_train_reward=True)
        chosen_plan, _ = env.select_boltzmann_plans(
            total_plans, np.full(4, 0.1, dtype=np.float32), 0.05, 0.2, top_k=5
        )
        ov = np.array([1 if (env.offsets[1] - env.offsets[0]) > 1 else 0, -1, -1, -1], dtype=np.int32)
        bad_ov = ov.copy()
        bad_ov[0] = int(env.offsets[1] - env.offsets[0])
        try:
            env.step_rt(chosen_plan, auto_reset=True, override_cand_local=bad_ov)
            raise AssertionError("Expected RuntimeError for out-of-range override_cand_local")
        except RuntimeError:
            pass
        env.step_rt(chosen_plan, auto_reset=True, override_cand_local=ov)
        assert env.chosen_cand_local is not None
        assert int(env.chosen_cand_local[0]) == int(ov[0])

    # PendingEpisodeQueue with rt_mode=True must cut pre-burst step and route burst + recovery to 'burst'.
    base, _dnet, _wrapped = _make_vfull_and_delta(device, max_lines=40, start_level=18)
    fe = tp.BoardFeatureExtractor().to(device)
    replay = tp.BandStratifiedReplayBuffer(
        capacities={"main": 128, "endgame": 64, "burst": 64, "reach": 64},
        band_fracs={"endgame": 0.2, "burst": 0.2, "reach": 0.1},
        endgame_min_line=30,
        store_das=False,
    )
    pq = tp.PendingEpisodeQueue()
    t_len = 6
    rows = np.zeros((t_len, tp.BOARD_ROWS), dtype=np.uint16)
    piece = np.zeros(t_len, dtype=np.uint8)
    lines = np.arange(t_len, dtype=np.int32)
    level = np.full(t_len, 18, dtype=np.int32)
    reward = np.zeros(t_len, dtype=np.float32)
    term = np.zeros(t_len, dtype=np.uint8)
    regret = np.zeros(t_len, dtype=np.float32)
    regret[2] = np.float32(tp.BURST_REGRET_SENTINEL)
    pq.push(rows, piece, lines, level, reward, term, regret, False, False, next_piece_last=0)
    added = pq.flush_to_replay(
        base,
        fe,
        replay,
        max_lines=40,
        td_lambda=0.92,
        regret_scale=0.15,
        device=device,
        max_batch=32,
        use_bf16=False,
        value_mode="next_piece",
        rt_mode=True,
    )
    # Step 1 (immediately before forced burst at step 2) must be dropped; steps 0, 2, 3, 4, 5 remain.
    assert added == 5, f"Expected 5 kept steps after burst cut, got {added}"
    assert replay.rings["burst"].size == 4, f"Expected 4 burst+recovery steps, got {replay.rings['burst'].size}"
    assert replay.main.size == 1, f"Expected 1 clean pre-burst step in main, got {replay.main.size}"

    # Full run_multi_arm E2E smoke with --input-speed das_qt_rt18 --burst-game-frac 1.0 --replay-bands burst=0.2
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        vfull_p = td_p / "vfull.pt"
        dd_p = td_p / "dd.pt"
        _save_vfull_ckpt(vfull_p, base, input_speed="das_qt_rt18", max_lines=40, start_level=18)
        _save_delta_ckpt(dd_p, _dnet, input_speed="das_qt_rt18", max_lines=40)
        cmd = [
            sys.executable,
            str(PILOT_DIR / "run_multi_arm.py"),
            "--suite-name", "rt18_burst_e2e",
            "--out-dir", str(td_p),
            "--arms", "free:-1",
            "--model-size", "rc_xs2",
            "--value-mode", "next_piece",
            "--input-speed", "das_qt_rt18",
            "--search-mode", "full_2ply",
            "--rt18-ply2-mode", "nnb",
            "--rt18-ply2-k1", "0",
            "--rt18-sib-k-pad", "8",
            "--das-encoding", "none",
            "--delta-das-ckpt", str(dd_p),
            "--init-ckpts", f"free:{vfull_p}",
            "--no-fixed-level",
            "--start-level", "18",
            "--max-lines", "40",
            "--num-bins", "32",
            "--hl-v-min", "-5.0",
            "--hl-v-max", "20.0",
            "--scaffold-opt-steps", "0",
            "--max-opt-steps", "1",
            "--num-games", "4",
            "--max-pieces", "24",
            "--eval-max-pieces", "16",
            "--eval-games", "2",
            "--final-eval-games", "2",
            "--min-replay", "8",
            "--batch-size", "8",
            "--ema-flush-min", "8",
            "--burst-game-frac", "1.0",
            "--burst-max-start", "10",
            "--replay-bands", "endgame=0.2,burst=0.2",
            "--diff-weight", "1.0",
            "--diff-batch-dec", "2",
            "--sib-replay-capacity", "128",
            "--skip-final-shootout",
            "--overwrite",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"run_multi_arm rt18 burst E2E failed:\n{res.stdout}\n{res.stderr}"
        ckpt = torch.load(td_p / "rt18_burst_e2e" / "free" / "latest.pt", map_location="cpu", weights_only=False)
        assert int(ckpt["burst_episodes_triggered"]) > 0, f"Expected bursts triggered, got {ckpt.get('burst_episodes_triggered')}"
        assert int(ckpt["burst_moves_total"]) > 0, f"Expected burst moves, got {ckpt.get('burst_moves_total')}"
        assert int(ckpt["replay_band_sizes"]["burst"]) > 0, f"Expected burst ring populated, got {ckpt.get('replay_band_sizes')}"
    print("  [ok] test_rt18_organic_burst_override_and_trace_cut")


if __name__ == "__main__":
    test_cur_pieces_and_rt_plan_best_cands()
    test_cand_valid_mask_and_boltzmann_sentinel()
    test_infer_all7_values_dedup_parity()
    test_rt18_2ply_brute_force_parity_and_seam()
    test_rt18_active_mask_deep_eval_harvest_and_crn()
    test_cli_validation_and_e2e_subprocesses()
    test_rt18_online_full_2ply_and_pack_siblings()
    test_rt18_organic_burst_override_and_trace_cut()
    print("test_rt18_2ply PASSED")
