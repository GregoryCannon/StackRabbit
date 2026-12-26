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
        tp.infer_all7_values = lambda m, fe, rows, lines, level, ml, dev, mb, bf16, rem_horizon=None: analytic_all7(rows, lines)
        tp.infer_values = lambda m, fe, rows, piece, lines, level, ml, dev, mb, bf16, value_mode="next_piece", rem_horizon=None: (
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


if __name__ == "__main__":
    test_parity_with_train_pilot_1ply_and_2ply()
    test_exact_analytic_3ply_constant_value()
    print("test_deep_search PASSED")
