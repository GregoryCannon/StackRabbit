#!/usr/bin/env python3
"""Unit tests for experimental/tabula_rasa_pilot/deep_search.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deep_search as ds  # noqa: E402
import train_pilot as tp  # noqa: E402


class DeterministicBoardModel:
    """Tiny analytic model for exact hand-checkable 1/2/3/4-ply expectimax parity tests."""

    class _Head:
        v_max = 30.0

    def __init__(self) -> None:
        self.head = self._Head()

    def eval(self) -> None:
        pass


def test_parity_with_train_pilot_1ply_and_2ply() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lib = ds.bind_deep_search_lib(tp.load_env_lib())
    fe = tp.BoardFeatureExtractor().to(device)
    torch.manual_seed(123)
    model = tp.build_tabula_rasa_model("s", 100, 160, start_level=19, fixed_level=True, value_mode="next_piece").to(device)
    # Give non-trivial random logits so candidate values vary meaningfully
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    model.eval()

    # 1) Exact 1-ply parity (dedup=True vs dedup=False vs train_pilot.run_greedy_eval)
    ev_tp1 = tp.run_greedy_eval(
        lib, model, fe, num_games=8, max_lines=100, eval_max_pieces=30, eval_seed=777,
        device=device, max_batch=2048, use_bf16=False, start_level=19, fixed_level=True,
        value_mode="next_piece", search_mode="1ply", return_per_game_scores=True,
    )
    ev_ds1_d = ds.run_deep_eval(
        lib, model, fe, ds.DeepSearchConfig("1ply_dedup", depth=1, dedup=True),
        num_games=8, seed=777, eval_max_pieces=30, device=device, max_batch=2048,
    )
    ev_ds1_nd = ds.run_deep_eval(
        lib, model, fe, ds.DeepSearchConfig("1ply_nodedup", depth=1, dedup=False),
        num_games=8, seed=777, eval_max_pieces=30, device=device, max_batch=2048,
    )
    assert np.array_equal(ev_tp1["per_game_scores"], ev_ds1_d["per_game_scores"])
    assert np.array_equal(ev_tp1["per_game_scores"], ev_ds1_nd["per_game_scores"])

    # 2) Exact 2-ply top-K parity vs train_pilot full_2ply (ply2_top_k=3)
    ev_tp2 = tp.run_greedy_eval(
        lib, model, fe, num_games=8, max_lines=100, eval_max_pieces=25, eval_seed=777,
        device=device, max_batch=2048, use_bf16=False, start_level=19, fixed_level=True,
        value_mode="next_piece", search_mode="full_2ply", ply2_top_k=3, return_per_game_scores=True,
    )
    ev_ds2 = ds.run_deep_eval(
        lib, model, fe, ds.DeepSearchConfig("2ply_k3", depth=2, k1=3, dedup=True),
        num_games=8, seed=777, eval_max_pieces=25, device=device, max_batch=2048,
    )
    assert np.array_equal(ev_tp2["per_game_scores"], ev_ds2["per_game_scores"])

    # 3) Bit-exact Q-value parity: dedup=True vs dedup=False for Full 2-ply, 3-ply, and 4-ply!
    with tp.CppBatchEnv(lib, 2, 100, 30, seed_frac=0.0, seed=555, start_level=19, fixed_level=True) as env:
        total = env.expand()
        assert total >= 4
        for cfg_name, kwargs in [
            ("full2", dict(depth=2, k1=0)),
            ("p3_k3_k2", dict(depth=3, k1=4, k1_deep=2, k2=2)),
            ("p4_k2_k1_k1", dict(depth=4, k1=3, k1_deep=2, k2=1, k3=1)),
        ]:
            st_d = ds.SearchStats()
            st_nd = ds.SearchStats()
            q_d = ds.compute_deep_search_q_values(
                lib, env, total, model, fe, ds.DeepSearchConfig(cfg_name, dedup=True, **kwargs),
                max_lines=100, start_level=19, fixed_level=True,
                score_unit=tp.score_unit_for_level(19), device=device, max_batch=2048,
                use_bf16=False, value_mode="next_piece", stats=st_d,
            )
            q_nd = ds.compute_deep_search_q_values(
                lib, env, total, model, fe, ds.DeepSearchConfig(cfg_name, dedup=False, **kwargs),
                max_lines=100, start_level=19, fixed_level=True,
                score_unit=tp.score_unit_for_level(19), device=device, max_batch=2048,
                use_bf16=False, value_mode="next_piece", stats=st_nd,
            )
            assert q_d.shape == q_nd.shape == (total,)
            assert np.all(np.isfinite(q_d))
            max_diff = float(np.max(np.abs(q_d - q_nd)))
            assert max_diff < 1e-4, f"{cfg_name}: dedup vs nodedup max_diff={max_diff}"
            assert st_d.raw_boards_eval == st_nd.raw_boards_eval
            assert st_d.uniq_boards_eval <= st_d.raw_boards_eval
            if kwargs["depth"] >= 3:
                assert st_d.dedup_ratio > 1.0, f"{cfg_name}: expected dedup_ratio > 1.0, got {st_d.dedup_ratio}"

    # 4) Masking safety check: for k1_deep=2, non-contender moves must be masked to -1e9
    with tp.CppBatchEnv(lib, 2, 100, 30, seed_frac=0.0, seed=555, start_level=19, fixed_level=True) as env:
        total = env.expand()
        q3 = ds.compute_deep_search_q_values(
            lib, env, total, model, fe,
            ds.DeepSearchConfig("mask_chk", depth=3, k1=5, k1_deep=2, k2=1),
            max_lines=100, start_level=19, fixed_level=True,
            score_unit=tp.score_unit_for_level(19), device=device, max_batch=2048,
            use_bf16=False, value_mode="next_piece",
        )
        for g in range(2):
            sl = q3[int(env.offsets[g]) : int(env.offsets[g + 1])]
            unmasked = int(np.count_nonzero(sl > -1e8))
            assert unmasked == 2, f"Expected exactly 2 unmasked contenders, got {unmasked}"

    # 5) Config validation guards (including selective_gap_2ply on depth <= 2 and NaN)
    for bad_cfg in [
        ds.DeepSearchConfig("bad_d", depth=5),
        ds.DeepSearchConfig("bad_k1", depth=2, k1=1),
        ds.DeepSearchConfig("bad_k1d", depth=3, k1=4, k1_deep=1),
        ds.DeepSearchConfig("bad_sel_d2", depth=2, k1=3, selective_gap_2ply=0.1),
        ds.DeepSearchConfig("bad_sel_nan", depth=3, k1=3, selective_gap_2ply=float("nan")),
    ]:
        try:
            bad_cfg.validate()
            raise AssertionError(f"Expected ValueError for {bad_cfg}")
        except ValueError:
            pass

    # 6) prev_piece mode + chunking invariance (max_parents_chunk=1 vs 768) + selective_gap_2ply > 0
    with tp.CppBatchEnv(lib, 2, 100, 30, seed_frac=0.0, seed=555, start_level=19, fixed_level=True) as env:
        total = env.expand()
        q_c1 = ds.compute_deep_search_q_values(
            lib, env, total, model, fe,
            ds.DeepSearchConfig("chunk1", depth=3, k1=4, k1_deep=2, k2=2, max_parents_chunk=1),
            max_lines=100, start_level=19, fixed_level=True,
            score_unit=tp.score_unit_for_level(19), device=device, max_batch=2048,
            use_bf16=False, value_mode="next_piece",
        )
        q_c768 = ds.compute_deep_search_q_values(
            lib, env, total, model, fe,
            ds.DeepSearchConfig("chunk768", depth=3, k1=4, k1_deep=2, k2=2, max_parents_chunk=768),
            max_lines=100, start_level=19, fixed_level=True,
            score_unit=tp.score_unit_for_level(19), device=device, max_batch=2048,
            use_bf16=False, value_mode="next_piece",
        )
        assert float(np.max(np.abs(q_c1 - q_c768))) < 1e-4

        # prev_piece mode parity (dedup=True vs dedup=False)
        q_pp_d = ds.compute_deep_search_q_values(
            lib, env, total, model, fe,
            ds.DeepSearchConfig("pp_d", depth=2, k1=3, dedup=True),
            max_lines=100, start_level=19, fixed_level=True,
            score_unit=tp.score_unit_for_level(19), device=device, max_batch=2048,
            use_bf16=False, value_mode="prev_piece",
        )
        q_pp_nd = ds.compute_deep_search_q_values(
            lib, env, total, model, fe,
            ds.DeepSearchConfig("pp_nd", depth=2, k1=3, dedup=False),
            max_lines=100, start_level=19, fixed_level=True,
            score_unit=tp.score_unit_for_level(19), device=device, max_batch=2048,
            use_bf16=False, value_mode="prev_piece",
        )
        assert float(np.max(np.abs(q_pp_d - q_pp_nd))) < 1e-4

        # selective_gap_2ply > 0: tiny threshold should fall back to 2-ply when gap is large,
        # huge threshold should trigger 100% and match unconditional 3-ply!
        st_hi = ds.SearchStats()
        q_sel_hi = ds.compute_deep_search_q_values(
            lib, env, total, model, fe,
            ds.DeepSearchConfig("sel_hi", depth=3, k1=4, k1_deep=2, k2=2, selective_gap_2ply=100.0),
            max_lines=100, start_level=19, fixed_level=True,
            score_unit=tp.score_unit_for_level(19), device=device, max_batch=2048,
            use_bf16=False, value_mode="next_piece", stats=st_hi,
        )
        assert st_hi.deep_moves_triggered == 2
        assert float(np.max(np.abs(q_sel_hi - q_c768))) < 1e-4

        st_lo = ds.SearchStats()
        q_sel_lo = ds.compute_deep_search_q_values(
            lib, env, total, model, fe,
            ds.DeepSearchConfig("sel_lo", depth=3, k1=4, k1_deep=2, k2=2, selective_gap_2ply=1e-9),
            max_lines=100, start_level=19, fixed_level=True,
            score_unit=tp.score_unit_for_level(19), device=device, max_batch=2048,
            use_bf16=False, value_mode="next_piece", stats=st_lo,
        )
        assert st_lo.deep_moves_triggered == 0
        q_2ply_ref = ds.compute_deep_search_q_values(
            lib, env, total, model, fe,
            ds.DeepSearchConfig("ref2", depth=2, k1=4),
            max_lines=100, start_level=19, fixed_level=True,
            score_unit=tp.score_unit_for_level(19), device=device, max_batch=2048,
            use_bf16=False, value_mode="next_piece",
        )
        assert float(np.max(np.abs(q_sel_lo - q_2ply_ref))) < 1e-4

        # Invalid value_mode must raise ValueError loudly even with dedup=True
        try:
            ds.compute_deep_search_q_values(
                lib, env, total, model, fe, ds.DeepSearchConfig("bad_vm", depth=1, dedup=True),
                max_lines=100, start_level=19, fixed_level=True,
                score_unit=tp.score_unit_for_level(19), device=device, max_batch=2048,
                use_bf16=False, value_mode="bogus_mode",
            )
            raise AssertionError("Expected ValueError on invalid value_mode")
        except ValueError:
            pass


def test_exact_analytic_3ply_constant_value() -> None:
    """Exact non-constant brute-force reference parity test for depths 2, 3, and 4 with non-zero
    rewards (line clears + hitLineCap terminals) and asymmetric piece-conditioned P_NES(q | p)."""
    device = torch.device("cpu")
    lib = ds.bind_deep_search_lib(tp.load_env_lib())
    fe = tp.BoardFeatureExtractor().to(device)
    score_unit = tp.score_unit_for_level(19)

    # Non-constant, piece-asymmetric analytic V(board, nextPiece):
    # Depends on board popcount, lines, and nextPiece index q (so any wrong NES transition,
    # dropped/double-counted reward r1..r4, or wrong terminal handling immediately fails!).
    piece_bonus = np.array([1.2, 0.3, 0.7, 0.5, 0.9, 0.4, 1.5], dtype=np.float32)

    def analytic_all7(rows: np.ndarray, lines: np.ndarray) -> np.ndarray:
        n = rows.shape[0]
        pop = np.zeros(n, dtype=np.float32)
        geom = np.zeros(n, dtype=np.float32)
        for r in range(20):
            col = rows[:, r]
            geom += ((r + 1) * 1.37e-5) * col.astype(np.float32)
            for b in range(10):
                pop += ((col >> b) & 1).astype(np.float32)
        base = np.maximum(0.0, 5.0 - 0.03 * pop - 0.15 * lines.astype(np.float32) + geom)
        return np.clip(base[:, None] + piece_bonus[None, :], 0.0, 30.0).astype(np.float32)

    def analytic_v_exp(rows: np.ndarray, piece: np.ndarray, lines: np.ndarray) -> np.ndarray:
        a7 = analytic_all7(rows, lines)
        return (a7 * tp.NES_TRANSITION_PROB[piece]).sum(axis=1).astype(np.float32)

    def ref_expectimax_single(row: np.ndarray, prev_p: int, ln: int, lv: int, r_teq: float,
                              beam: tuple[int, ...], max_lines: int) -> float:
        slot_off, cr, cp, cl, clv, crw, ct, chc = ds._expand_boards_all7_np(
            lib, row[None, :], np.array([ln], dtype=np.int32), np.array([lv], dtype=np.int32),
            max_lines=max_lines, start_level=19, fixed_level=True,
        )
        # Leaf 1-ply Q for children
        q_c = crw * np.float32(1.0 / score_unit)
        nt = np.flatnonzero(ct == 0)
        if nt.size > 0:
            q_c[nt] += analytic_v_exp(cr[nt], cp[nt], cl[nt])
        q_c[(ct == 1) & (chc == 0)] += np.float32(tp.DEAD_SPAWN_TIEBREAK)

        exp_v = 0.0
        k_here = beam[0]
        for q in range(7):
            st, en = int(slot_off[q]), int(slot_off[q + 1])
            if en <= st:
                continue
            sl = q_c[st:en]
            if len(beam) == 1:
                best = float(np.max(sl))
            else:
                if k_here <= 0 or (en - st) <= k_here:
                    idxs = np.arange(st, en)
                elif k_here == 1:
                    idxs = np.array([st + int(np.argmax(sl))])
                else:
                    idxs = st + np.argpartition(sl, -k_here)[-k_here:]
                vals = []
                for idx_i in idxs:
                    if ct[idx_i] == 1:
                        vals.append(float(q_c[idx_i]))
                    else:
                        vals.append(
                            ref_expectimax_single(
                                cr[idx_i], int(cp[idx_i]), int(cl[idx_i]), int(clv[idx_i]),
                                float(crw[idx_i]) / score_unit, beam[1:], max_lines,
                            )
                        )
                best = max(vals)
            exp_v += float(tp.NES_TRANSITION_PROB[prev_p, q]) * max(0.0, best)
        return r_teq + exp_v

    orig_infer_all7 = tp.infer_all7_values
    orig_infer_val = tp.infer_values
    try:
        tp.infer_all7_values = (
            lambda m, fe, rows, lines, level, ml, dev, mb, bf16, rem_horizon=None, stationary=False, das_u8=None:
            analytic_all7(rows, lines)
        )
        tp.infer_values = (
            lambda m, fe, rows, piece, lines, level, ml, dev, mb, bf16, value_mode="next_piece", rem_horizon=None, stationary=False, das_u8=None:
            analytic_v_exp(rows, piece, lines)
        )
        dm = DeterministicBoardModel()
        # Use max_lines=4 and seed_frac=1.0 so line clears & hitLineCap=1 terminals fire inside 2/3/4-ply!
        with tp.CppBatchEnv(lib, 1, 4, 30, seed_frac=1.0, seed=19, start_level=19, fixed_level=True) as env:
            total = env.expand()
            assert total >= 3
            for cfg in [
                ds.DeepSearchConfig("ref_d2", depth=2, k1=3),
                ds.DeepSearchConfig("ref_d3", depth=3, k1=3, k1_deep=2, k2=2),
                ds.DeepSearchConfig("ref_d4", depth=4, k1=3, k1_deep=2, k2=1, k3=1),
            ]:
                q_got = ds.compute_deep_search_q_values(
                    lib, env, total, dm, fe, cfg,
                    max_lines=4, start_level=19, fixed_level=True,
                    score_unit=score_unit, device=device, max_batch=256,
                    use_bf16=False, value_mode="next_piece",
                )
                unmasked = np.flatnonzero(q_got > -1e8)
                assert unmasked.size >= 2
                beam = (0,) if cfg.depth == 2 else ((cfg.k2, 0) if cfg.depth == 3 else (cfg.k2, cfg.k3, 0))
                for c_idx in unmasked:
                    r1_t = float(env.reward[c_idx]) / score_unit
                    if env.terminal[c_idx] == 1:
                        expected = r1_t + (tp.DEAD_SPAWN_TIEBREAK if env.hit_line_cap[c_idx] == 0 else 0.0)
                    else:
                        expected = ref_expectimax_single(
                            env.rows[c_idx], int(env.piece[c_idx]), int(env.lines[c_idx]),
                            int(env.level[c_idx]), r1_t, beam, max_lines=4,
                        )
                    assert abs(float(q_got[c_idx]) - expected) < 1e-4, (
                        f"{cfg.name} c={c_idx}: got={q_got[c_idx]} vs ref={expected}"
                    )
    finally:
        tp.infer_all7_values = orig_infer_all7
        tp.infer_values = orig_infer_val


def test_das_qt_deep_search_dedup_and_analytic_parity() -> None:
    lib = ds.bind_deep_search_lib(tp.load_env_lib())
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    score_unit = tp.score_unit_for_level(29)

    class DasDeterministicModel:
        class _Head:
            v_max = 10.0

        head = _Head()
        global_dim = 10

    def analytic_all7_das(rows: np.ndarray, das: np.ndarray) -> np.ndarray:
        n = rows.shape[0]
        bits = np.unpackbits(rows.view(np.uint8), axis=1).sum(axis=1).astype(np.float32)
        base = 0.5 + 0.002 * bits + 0.05 * das.astype(np.float32)
        p_off = np.array([0.00, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18], dtype=np.float32)
        return np.clip(base[:, None] + p_off[None, :], 0.0, 10.0).astype(np.float32)

    def analytic_v_exp_das(rows: np.ndarray, piece: np.ndarray, das: np.ndarray) -> np.ndarray:
        a7 = analytic_all7_das(rows, das)
        probs = tp.NES_TRANSITION_PROB[piece]
        return (a7 * probs).sum(axis=1).astype(np.float32)

    def ref_das_expectimax(
        row: np.ndarray, prev_p: int, lines: int, level: int, das_v: int, r_teq: float, beam: tuple[int, ...]
    ) -> float:
        slot_off, cr, cp, cl, clv, crw, ct, chc, cda = ds._expand_boards_all7_das_np(
            lib,
            row[None, :],
            np.array([lines], dtype=np.int32),
            np.array([level], dtype=np.int32),
            np.array([das_v], dtype=np.uint8),
            max_lines=0,
            start_level=29,
            fixed_level=True,
            input_speed="das_qt",
            stationary=True,
        )
        n_c = int(cr.shape[0])
        if n_c == 0:
            return r_teq
        q_c = crw * np.float32(1.0 / score_unit)
        nt = np.flatnonzero(ct == 0)
        if nt.size > 0:
            q_c[nt] += analytic_v_exp_das(cr[nt], cp[nt], cda[nt])
        q_c[(ct == 1) & (chc == 0)] += np.float32(tp.DEAD_SPAWN_TIEBREAK)

        exp_v = 0.0
        k_here = beam[0]
        for q in range(7):
            st, en = int(slot_off[q]), int(slot_off[q + 1])
            if en <= st:
                continue
            sl = q_c[st:en]
            if len(beam) == 1:
                best = float(np.max(sl))
            else:
                if k_here <= 0 or (en - st) <= k_here:
                    idxs = np.arange(st, en)
                elif k_here == 1:
                    idxs = np.array([st + int(np.argmax(sl))])
                else:
                    idxs = st + np.argpartition(sl, -k_here)[-k_here:]
                vals = []
                for idx_i in idxs:
                    if ct[idx_i] == 1:
                        vals.append(float(q_c[idx_i]))
                    else:
                        vals.append(
                            ref_das_expectimax(
                                cr[idx_i], int(cp[idx_i]), int(cl[idx_i]), int(clv[idx_i]),
                                int(cda[idx_i]), float(crw[idx_i]) / score_unit, beam[1:],
                            )
                        )
                best = max(vals)
            exp_v += float(tp.NES_TRANSITION_PROB[prev_p, q]) * max(0.0, best)
        return r_teq + exp_v

    orig_infer_all7 = tp.infer_all7_values
    orig_infer_val = tp.infer_values
    try:
        tp.infer_all7_values = (
            lambda m, fe, rows, lines, level, ml, dev, mb, bf16, rem_horizon=None, stationary=False, das_u8=None:
            analytic_all7_das(rows, das_u8)
        )
        tp.infer_values = (
            lambda m, fe, rows, piece, lines, level, ml, dev, mb, bf16, value_mode="next_piece", rem_horizon=None, stationary=False, das_u8=None:
            analytic_v_exp_das(rows, piece, das_u8)
        )
        dm = DasDeterministicModel()
        # Verify identical boards with different das are NOT collapsed by dedup in eval_candidates_q_dedup
        same_r = np.zeros((3, 20), dtype=np.uint16)
        same_p = np.zeros(3, dtype=np.uint8)
        same_l = np.zeros(3, dtype=np.int32)
        same_lv = np.full(3, 29, dtype=np.int32)
        same_rw = np.zeros(3, dtype=np.float32)
        same_t = np.zeros(3, dtype=np.uint8)
        same_hc = np.zeros(3, dtype=np.uint8)
        diff_d = np.array([0, 10, 16], dtype=np.uint8)
        q_dedup = ds.eval_candidates_q_dedup(
            lib, dm, fe, same_r, same_p, same_l, same_lv, same_rw, same_t, same_hc,
            max_lines=0, score_unit=score_unit, device=device, max_batch=64, use_bf16=False,
            value_mode="next_piece", dedup=True, stationary=True, das=diff_d,
        )
        assert float(q_dedup[0]) < float(q_dedup[1]) < float(q_dedup[2])
        assert abs(float(q_dedup[2] - q_dedup[0]) - 0.8) < 1e-4

        # Verify bit-exact parity across 1ply, full 2ply, pruned 2ply, 3ply, 4ply (dedup=True vs dedup=False vs ref)
        with tp.CppBatchEnv(
            lib, 1, 0, 40, seed_frac=0.0, seed=2901, start_level=29, fixed_level=True,
            input_speed="das_qt", stationary=True,
        ) as env:
            total = env.expand()
            assert total >= 3
            for cfg in [
                ds.DeepSearchConfig("das_full2", depth=2, k1=0, dedup=True),
                ds.DeepSearchConfig("das_k2", depth=2, k1=3, dedup=True),
                ds.DeepSearchConfig("das_k3", depth=3, k1=3, k1_deep=2, k2=2, dedup=True),
                ds.DeepSearchConfig("das_k4", depth=4, k1=3, k1_deep=2, k2=1, k3=1, dedup=True),
            ]:
                cfg_nodedup = ds.DeepSearchConfig(
                    cfg.name + "_nd", depth=cfg.depth, k1=cfg.k1, k1_deep=cfg.k1_deep,
                    k2=cfg.k2, k3=cfg.k3, dedup=False,
                )
                q_d = ds.compute_deep_search_q_values(
                    lib, env, total, dm, fe, cfg,
                    max_lines=0, start_level=29, fixed_level=True, score_unit=score_unit,
                    device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
                    input_speed="das_qt", stationary=True,
                )
                q_nd = ds.compute_deep_search_q_values(
                    lib, env, total, dm, fe, cfg_nodedup,
                    max_lines=0, start_level=29, fixed_level=True, score_unit=score_unit,
                    device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
                    input_speed="das_qt", stationary=True,
                )
                assert np.allclose(q_d, q_nd, atol=1e-5), f"{cfg.name}: dedup vs nodedup mismatch"
                unmasked = np.flatnonzero(q_d > -1e8)
                beam = (0,) if cfg.depth == 2 else ((cfg.k2, 0) if cfg.depth == 3 else (cfg.k2, cfg.k3, 0))
                for c_idx in unmasked:
                    r1_t = float(env.reward[c_idx]) / score_unit
                    expected = ref_das_expectimax(
                        env.rows[c_idx], int(env.piece[c_idx]), int(env.lines[c_idx]),
                        int(env.level[c_idx]), int(env.das[c_idx]), r1_t, beam,
                    )
                    assert abs(float(q_d[c_idx]) - expected) < 1e-4, (
                        f"{cfg.name} c={c_idx}: got={q_d[c_idx]} vs ref={expected}"
                    )
    finally:
        tp.infer_all7_values = orig_infer_all7
        tp.infer_values = orig_infer_val

    # Upfront model.global_dim vs input_speed / das mismatch guards (even when n=0)
    m_nodas = tp.build_tabula_rasa_model(
        "s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
        stationary=True, hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=False,
    ).to(device)
    try:
        ds.run_deep_eval(
            lib, m_nodas, fe, ds.DeepSearchConfig("bad_mismatch", depth=1),
            num_games=1, seed=1, max_lines=0, eval_max_pieces=10,
            start_level=29, fixed_level=True, device=device, max_batch=64, use_bf16=False,
            value_mode="next_piece", input_speed="das_qt", stationary=True,
        )
        raise AssertionError("Expected ValueError for non-DAS model in das_qt run_deep_eval")
    except ValueError:
        pass
    try:
        ds._expand_boards_all7_np(
            lib, np.zeros((1, 20), dtype=np.uint16), np.zeros(1, dtype=np.int32),
            np.full(1, 29, dtype=np.int32), max_lines=0, start_level=29, fixed_level=True,
            input_speed="das_qt", stationary=True,
        )
        raise AssertionError("Expected ValueError calling _expand_boards_all7_np with das_qt")
    except ValueError:
        pass

    # End-to-end run_deep_eval smoke with a real rc_s (global_dim=10, use_col_tokens=True) model
    m_das = tp.build_tabula_rasa_model(
        "rc_s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
        stationary=True, hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=True,
    ).to(device)
    assert m_das.use_col_tokens and m_das.global_dim == tp.DAS_GLOBAL_DIM
    ev = ds.run_deep_eval(
        lib, m_das, fe, ds.DeepSearchConfig("das_2ply_smoke", depth=2, k1=3),
        num_games=2, seed=2999, max_lines=0, eval_max_pieces=30,
        start_level=29, fixed_level=True, device=device, max_batch=256, use_bf16=False,
        value_mode="next_piece", input_speed="das_qt", stationary=True,
    )
    assert ev["games"] == 2
    for key in ("qt_move_pct", "low_das_pct", "wall_charge_pct", "mean_incoming_das"):
        assert key in ev and bool(np.isfinite(float(ev[key])))


def test_selective_das_loss_2ply() -> None:
    lib = ds.bind_deep_search_lib(tp.load_env_lib())
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    score_unit = tp.score_unit_for_level(29)

    # Validation checks on DeepSearchConfig
    for bad_cfg in [
        ds.DeepSearchConfig("bad_d3", depth=3, k1=5, selective_das_loss_2ply=True),
        ds.DeepSearchConfig("bad_k0", depth=2, k1=0, selective_das_loss_2ply=True),
        ds.DeepSearchConfig("bad_th0", depth=2, k1=5, selective_das_loss_2ply=True, selective_das_thresh=0),
        ds.DeepSearchConfig("bad_topn", depth=2, k1=3, selective_das_loss_2ply=True, selective_das_top_n=4),
    ]:
        try:
            bad_cfg.validate()
            raise AssertionError(f"Expected ValueError for {bad_cfg.name}")
        except ValueError:
            pass

    # Non-DAS env must reject selective_das_loss_2ply=True
    m_nodas = tp.build_tabula_rasa_model(
        "s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
        stationary=True, hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=False,
    ).to(device)
    with tp.CppBatchEnv(
        lib, 1, 0, 20, seed_frac=0.0, seed=77, start_level=29, fixed_level=True,
        input_speed="12hz", stationary=True,
    ) as env_12:
        tot = env_12.expand()
        try:
            ds.compute_deep_search_q_values(
                lib, env_12, tot, m_nodas, fe,
                ds.DeepSearchConfig("bad_speed", depth=2, k1=5, selective_das_loss_2ply=True),
                max_lines=0, start_level=29, fixed_level=True, score_unit=score_unit,
                device=device, max_batch=64, use_bf16=False, value_mode="next_piece",
                input_speed="12hz", stationary=True,
            )
            raise AssertionError("Expected ValueError for selective_das_loss_2ply on 12hz env")
        except ValueError:
            pass

    # Deterministic DAS-aware test: verify non-triggered game keeps exact q1, triggered game matches 2ply_k5
    m_das = tp.build_tabula_rasa_model(
        "rc_s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
        stationary=True, hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=True,
    ).to(device)
    with tp.CppBatchEnv(
        lib, 8, 0, 20, seed_frac=0.0, seed=2942, start_level=29, fixed_level=True,
        input_speed="das_qt", stationary=True,
    ) as env:
        tot = env.expand()
        q1 = ds.compute_deep_search_q_values(
            lib, env, tot, m_das, fe, ds.DeepSearchConfig("d1", depth=1),
            max_lines=0, start_level=29, fixed_level=True, score_unit=score_unit,
            device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
            input_speed="das_qt", stationary=True,
        )
        q2_all = ds.compute_deep_search_q_values(
            lib, env, tot, m_das, fe, ds.DeepSearchConfig("d2_k5", depth=2, k1=5),
            max_lines=0, start_level=29, fixed_level=True, score_unit=score_unit,
            device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
            input_speed="das_qt", stationary=True,
        )
        st_sel = ds.SearchStats()
        q_sel = ds.compute_deep_search_q_values(
            lib, env, tot, m_das, fe,
            ds.DeepSearchConfig(
                "d2_sel_top1", depth=2, k1=5, selective_das_loss_2ply=True,
                selective_das_thresh=15, selective_das_top_n=1,
            ),
            max_lines=0, start_level=29, fixed_level=True, score_unit=score_unit,
            device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
            stats=st_sel, input_speed="das_qt", stationary=True,
        )
        # Check per-game exact routing: top-1 das < 15 -> matches q2_all; top-1 das >= 15 -> matches q1
        expected_trig = 0
        for g in range(8):
            s = int(env.offsets[g])
            e = int(env.offsets[g + 1])
            best1 = s + int(np.argmax(q1[s:e]))
            if int(env.das[best1]) < 15:
                expected_trig += 1
                assert np.allclose(q_sel[s:e], q2_all[s:e], atol=1e-5), f"game {g}: triggered mismatch"
            else:
                assert np.allclose(q_sel[s:e], q1[s:e], atol=1e-5), f"game {g}: non-triggered mismatch"
        assert st_sel.deep_moves_triggered == expected_trig

        # Smoke parity against train_pilot.compute_search_q_values(ply2_on_das_loss=True)
        q_tp, _, n_trig_tp, _ = tp.compute_search_q_values(
            env, tot, m_das, fe, 0, device, 256, False, score_unit=score_unit,
            value_mode="next_piece", search_mode="selective_2ply", ply2_top_k=5,
            ply2_gap_thresh=0.0, ply2_min_height=99, ply2_on_holes=False,
            ply2_on_das_loss=True, ply2_das_thresh=15, ply2_das_top_n=1, stationary=True,
        )
        assert n_trig_tp == expected_trig
        for g in range(8):
            s = int(env.offsets[g])
            e = int(env.offsets[g + 1])
            assert int(np.argmax(q_tp[s:e])) == int(np.argmax(q_sel[s:e]))
            unm = q_sel[s:e] > -1e8
            assert np.allclose(q_tp[s:e][unm], q_sel[s:e][unm], atol=1e-4)


def test_das_qt_stationary_seam_deep_search() -> None:
    import tempfile

    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    torch.manual_seed(2629)
    l26_unit = tp.score_unit_for_level(26)

    seam_model = tp.build_tabula_rasa_model(
        "rc_s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
        stationary=True, hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=True,
    ).to(device)
    with torch.no_grad():
        seam_model.head.base_logits.weight.normal_(0.0, 0.2)
        seam_model.head.base_logits.bias[40:80].fill_(2.0)
        seam_model.head.delta_logits.weight.normal_(0.0, 0.15)

    with tempfile.TemporaryDirectory() as td:
        seam_p = Path(td) / "l29_seam.pt"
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
            seam_p,
        )
        seam_eval = tp.SeamPayoutEvaluator(seam_p, fe, device, max_batch=64)
        m26 = tp.build_tabula_rasa_model(
            "rc_s", 30, 160, start_level=26, fixed_level=False, base_lines=200,
            value_mode="next_piece", seam_max_teq=seam_eval.seam_max_teq_in_units(l26_unit),
            use_das_globals=True,
        ).to(device)
        m26.eval()

        # Start 4 games at lines=29 (level=28) with c2 H4 well and varied das in {0, 10, 16}
        # so cap-crossing moves fire immediately on both 1-ply and 2-ply paths!
        well_row = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        well_row[16:20] = np.uint16(0x3FF ^ (1 << (9 - 2)))
        in_rows = np.stack([well_row] * 4, axis=0)
        in_lines = np.array([29, 29, 28, 29], dtype=np.int32)
        in_level = np.array([28, 28, 28, 28], dtype=np.int32)
        in_prev = np.array([0, 1, 2, 3], dtype=np.uint8)
        in_das = np.array([16, 10, 0, 16], dtype=np.uint8)

        with tp.CppBatchEnv(
            lib, 4, 30, 40, seed_frac=0.0, seed=2629, start_level=26, fixed_level=False,
            base_lines=200, input_speed="das_qt", stationary=False,
        ) as env:
            assert env.reset_from_boards(2629, in_rows, in_lines, in_level, in_prev, das=in_das) == 0
            assert env.get_das_charge().tolist() == [16, 10, 0, 16]
            tot = env.expand()
            assert np.any(env.hit_line_cap[:tot] == 1), "Expected at least one cap-crossing candidate at L=29"

            q1_ds = ds.compute_deep_search_q_values(
                lib, env, tot, m26, fe, ds.DeepSearchConfig("d1", depth=1),
                max_lines=30, start_level=26, fixed_level=False, score_unit=l26_unit,
                device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
                base_lines=200, seam_eval=seam_eval, input_speed="das_qt", stationary=False,
            )
            q1_tp, _ = tp.compute_candidate_q_values(
                env, tot, m26, fe, 30, device, 256, False, score_unit=l26_unit,
                value_mode="next_piece", seam_eval=seam_eval, stationary=False,
            )
            assert np.allclose(q1_ds, q1_tp, atol=1e-5)

            q2_full = ds.compute_deep_search_q_values(
                lib, env, tot, m26, fe, ds.DeepSearchConfig("d2_full", depth=2, k1=0),
                max_lines=30, start_level=26, fixed_level=False, score_unit=l26_unit,
                device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
                base_lines=200, seam_eval=seam_eval, input_speed="das_qt", stationary=False,
            )
            q2_tp, _, _, _ = tp.compute_search_q_values(
                env, tot, m26, fe, 30, device, 256, False, score_unit=l26_unit,
                value_mode="next_piece", search_mode="full_2ply", ply2_top_k=256,
                seam_eval=seam_eval, stationary=False,
            )
            assert np.allclose(q2_full, q2_tp, atol=1e-4)

        # End-to-end run_deep_eval with 5-tuple init_boards + stationary das_qt seam_eval
        res = ds.run_deep_eval(
            lib, m26, fe, ds.DeepSearchConfig("d2_k5", depth=2, k1=5),
            num_games=4, seed=2629, max_lines=30, eval_max_pieces=30, start_level=26,
            fixed_level=False, base_lines=200, value_mode="next_piece", device=device,
            max_batch=256, use_bf16=False, progress_interval_sec=0.0,
            init_boards=(in_rows, in_lines, in_level, in_prev, in_das),
            seam_eval=seam_eval, input_speed="das_qt", stationary=False,
        )
        assert res["games"] == 4 and "mean_full_proxy" in res and "qt_move_pct" in res

        # Cross-speed seam mismatch (10hz env + 12hz seam) must be rejected upfront on 1-ply
        m12 = tp.build_tabula_rasa_model(
            "rc_s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
            stationary=True, hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=False,
        ).to(device)
        seam12_p = Path(td) / "l29_12hz_seam.pt"
        torch.save(
            {
                "model_size": "rc_s", "value_mode": "next_piece", "input_speed": "12hz",
                "use_das_globals": False, "global_dim": tp.BASE_GLOBAL_DIM,
                "start_level": 29, "fixed_level": True, "base_lines": 0, "max_lines": 0,
                "num_bins": 128, "stationary": True, "v_min": -1.5, "v_max": 10.0,
                "ema_state_dict": m12.state_dict(),
            },
            seam12_p,
        )
        seam12 = tp.SeamPayoutEvaluator(seam12_p, fe, device, max_batch=64)
        m26_10 = tp.build_tabula_rasa_model(
            "rc_s", 30, 160, start_level=26, fixed_level=False, base_lines=200,
            value_mode="next_piece", seam_max_teq=seam12.seam_max_teq_in_units(l26_unit),
            use_das_globals=False,
        ).to(device)
        with tp.CppBatchEnv(
            lib, 1, 30, 20, seed_frac=0.0, seed=10, start_level=26, fixed_level=False,
            base_lines=200, input_speed="10hz", stationary=False,
        ) as env10:
            tot10 = env10.expand()
            try:
                ds.compute_deep_search_q_values(
                    lib, env10, tot10, m26_10, fe, ds.DeepSearchConfig("d1", depth=1),
                    max_lines=30, start_level=26, fixed_level=False, score_unit=l26_unit,
                    device=device, max_batch=64, use_bf16=False, value_mode="next_piece",
                    base_lines=200, seam_eval=seam12, input_speed="10hz", stationary=False,
                )
                raise AssertionError("Expected ValueError for 10hz caller + 12hz seam in compute_deep_search_q_values")
            except ValueError:
                pass


if __name__ == "__main__":
    test_parity_with_train_pilot_1ply_and_2ply()
    test_exact_analytic_3ply_constant_value()
    test_das_qt_deep_search_dedup_and_analytic_parity()
    test_selective_das_loss_2ply()
    test_das_qt_stationary_seam_deep_search()
    print("test_deep_search PASSED")
