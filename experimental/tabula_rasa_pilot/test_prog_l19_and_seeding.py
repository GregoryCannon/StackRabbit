#!/usr/bin/env python3
"""Unit tests for progressive L19->29 (base_lines=130), reset_from_boards, and start-pool seeding."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_warmstart as bw  # noqa: E402
import build_l19_start_pool as pool_builder  # noqa: E402
import deep_search as ds  # noqa: E402
import distill_2ply as d2  # noqa: E402
import harvest_2ply_7head as h2  # noqa: E402
import inspector_server as insp  # noqa: E402
import run_multi_arm as rma  # noqa: E402
import train_pilot as tp  # noqa: E402


def _make_tetris_ready_board() -> np.ndarray:
    """Bottom 4 rows filled except col 0 (0x1FF), guaranteed legal vertical-I Tetris."""
    rows = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
    rows[16:20] = 0x1FF
    return rows


def test_base_lines_validation_and_hlgauss_bounds() -> None:
    tp.validate_base_lines(18, False, 0)
    tp.validate_base_lines(19, True, 0)
    tp.validate_base_lines(19, False, 130)

    for bad in [(19, True, 130), (18, False, 130), (29, False, 130), (19, False, 120), (19, False, -10)]:
        try:
            tp.validate_base_lines(*bad)
            raise AssertionError(f"Expected ValueError for {bad}")
        except ValueError:
            pass

    vmin, vmax = tp.compute_hlgauss_bounds(
        100, 160, start_level=19, fixed_level=False, base_lines=130, value_mode="next_piece"
    )
    assert abs(vmin - (-6.20)) < 1e-4, f"Unexpected vmin={vmin}"
    assert abs(vmax - 32.75) < 1e-4, f"Unexpected vmax={vmax}"


def test_progressive_l19_scoring_1ply_2ply_all7_and_non_tetris() -> None:
    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)

    # Exact NES 18-start post-transition Tetris scores across level boundaries:
    test_cases = [
        (0, 19, 19, 24000.0),
        (5, 19, 19, 24000.0),
        (6, 19, 20, 25200.0),
        (16, 20, 21, 26400.0),
        (56, 24, 25, 31200.0),
        (96, 28, 29, 36000.0),
        (99, 28, 29, 36000.0),
    ]

    board = _make_tetris_ready_board()
    n = len(test_cases)
    in_rows = np.tile(board[None, :], (n, 1))
    in_lines = np.array([c[0] for c in test_cases], dtype=np.int32)
    in_level = np.array([c[1] for c in test_cases], dtype=np.int32)

    # 1. Verify tr_expand_boards_all7_ex directly (tests I-piece slot 0 for every parent)
    slot_off, _c_rows, _c_piece, c_lines, c_level, c_rew, c_term, c_hit = ds._expand_boards_all7_np(
        lib, in_rows, in_lines, in_level, max_lines=100, start_level=19, fixed_level=False, base_lines=130
    )
    for i, (ln, _lv, exp_next_lv, exp_tet_rew) in enumerate(test_cases):
        s0, e0 = int(slot_off[i * 7 + 0]), int(slot_off[i * 7 + 1])  # piece 0 = I
        tet_mask = (c_lines[s0:e0] - ln) == 4
        assert np.any(tet_mask), f"No I-Tetris found for case {i}"
        got_lv = int(c_level[s0:e0][tet_mask][0])
        got_rew = float(c_rew[s0:e0][tet_mask][0])
        assert got_lv == exp_next_lv, f"Case {i} (L={ln}): got_lv={got_lv} != {exp_next_lv}"
        assert abs(got_rew - exp_tet_rew) < 1e-3, f"Case {i} (L={ln}): got_rew={got_rew} != {exp_tet_rew}"
        if ln + 4 >= 100:
            assert int(c_hit[s0:e0][tet_mask][0]) == 1 and int(c_term[s0:e0][tet_mask][0]) == 1

    # 2. Verify non-Tetris boundary clears (Single 9+1->10, Double 8+2->10, Triple 7+3->10, Single 99+1->100)
    nt_boards = []
    for k_rows in (1, 2, 3, 1):
        b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        b[20 - k_rows : 20] = 0x1FF  # col 0 open on bottom k_rows rows -> vertical I clears k_rows
        nt_boards.append(b)
    nt_rows = np.stack(nt_boards, axis=0)
    nt_lines = np.array([9, 8, 7, 99], dtype=np.int32)
    nt_level = np.array([19, 19, 19, 28], dtype=np.int32)
    exp_nt = [(1, 20, 40.0 * 21), (2, 20, 100.0 * 21), (3, 20, 300.0 * 21), (1, 29, 40.0 * 30)]
    so_nt, _, _, l_nt, lv_nt, rw_nt, _, hc_nt = ds._expand_boards_all7_np(
        lib, nt_rows, nt_lines, nt_level, max_lines=100, start_level=19, fixed_level=False, base_lines=130
    )
    for i, (exp_lc, exp_lv, exp_rw) in enumerate(exp_nt):
        s0, e0 = int(so_nt[i * 7 + 0]), int(so_nt[i * 7 + 1])  # I piece
        m = (l_nt[s0:e0] - nt_lines[i]) == exp_lc
        assert np.any(m), f"Missing {exp_lc}-line clear for non-Tetris case {i}"
        assert int(lv_nt[s0:e0][m][0]) == exp_lv
        assert abs(float(rw_nt[s0:e0][m][0]) - exp_rw) < 1e-3
        if i == 3:
            assert int(hc_nt[s0:e0][m][0]) == 1

    # 3. Verify CppBatchEnv 1-ply expand across ALL 7 test_cases (search seeds until every case draws I-piece!)
    verified_cases = set()
    with tp.CppBatchEnv(
        lib, n, 100, 400, seed_frac=0.0, seed=1, start_level=19, fixed_level=False, base_lines=130
    ) as env:
        for try_seed in range(1, 200):
            n_imm = env.reset_from_boards(try_seed, in_rows, in_lines, in_level, np.full(n, 0xFF, dtype=np.uint8))
            assert n_imm == 0
            total = env.expand()
            assert total > 0
            for g, (ln, _lv, exp_next_lv, exp_tet_rew) in enumerate(test_cases):
                s, e = int(env.offsets[g]), int(env.offsets[g + 1])
                if int(env.piece[s]) != 0:  # not I-piece
                    continue
                found_tet = False
                for ci in range(s, e):
                    if int(env.lines[ci]) - ln == 4:
                        assert int(env.level[ci]) == exp_next_lv
                        assert abs(float(env.reward[ci]) - exp_tet_rew) < 1e-3
                        found_tet = True
                assert found_tet, f"I-piece drew no Tetris for case {g}"
                verified_cases.add(g)
            if len(verified_cases) == n:
                break
        assert len(verified_cases) == n, f"Only verified {len(verified_cases)}/{n} 1-ply Tetris cases"

        # 4. Verify expand_2ply uses base_lines=130 identically (game 2: local_lines=6 -> 10 => L20, 25,200)
        s2, e2 = int(env.offsets[2]), int(env.offsets[3])
        c0_local = -1
        for ci in range(s2, e2):
            if int(env.lines[ci]) == 6 and int(env.terminal[ci]) == 0:
                if np.all((env.rows[ci, 16:20] & (1 << 9)) == 0):
                    c0_local = ci - s2
                    break
        assert c0_local >= 0
        tot2, so2, _r2, _p2, l2, lv2, rw2, _t2, _h2 = env.expand_2ply(
            np.array([2], dtype=np.int32), np.array([c0_local], dtype=np.int32)
        )
        assert tot2 > 0
        si0, ei0 = int(so2[0]), int(so2[1])
        tm2 = (l2[si0:ei0] - 6) == 4
        assert np.any(tm2)
        assert int(lv2[si0:ei0][tm2][0]) == 20
        assert abs(float(rw2[si0:ei0][tm2][0]) - 25200.0) < 1e-3

        # 5. Verify base_lines mismatch detection in compute_deep_search_q_values & compute_2ply_k5_with_7head
        device = torch.device("cpu")
        fe = tp.BoardFeatureExtractor().to(device)
        m = tp.build_tabula_rasa_model(
            "s", 100, 160, start_level=19, fixed_level=False, base_lines=130, value_mode="next_piece"
        ).to(device)
        cfg2 = ds.DeepSearchConfig(name="2ply_k3", depth=2, k1=3)
        try:
            ds.compute_deep_search_q_values(
                lib, env, total, m, fe, cfg2,
                max_lines=100, start_level=19, fixed_level=False, score_unit=24000.0,
                device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
                base_lines=0,
            )
            raise AssertionError("Expected ValueError on base_lines mismatch in compute_deep_search_q_values")
        except ValueError:
            pass
        try:
            h2.compute_2ply_k5_with_7head(
                lib, env, total, m, fe,
                k1=3, max_lines=100, start_level=19, fixed_level=False, score_unit=24000.0,
                device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
                dedup=True, max_parents_chunk=64, stats=ds.SearchStats(), base_lines=0,
            )
            raise AssertionError("Expected ValueError on base_lines mismatch in compute_2ply_k5_with_7head")
        except ValueError:
            pass

    # 6. Verify inspector_moves_lib nn_insp_list_moves_ex with base_lines=130
    moves_lib = insp.load_moves_lib()
    out_rot = np.empty(tp.MAX_PLACEMENTS, dtype=np.uint8)
    out_x = np.empty(tp.MAX_PLACEMENTS, dtype=np.int8)
    out_y = np.empty(tp.MAX_PLACEMENTS, dtype=np.int8)
    out_tuck = np.empty(tp.MAX_PLACEMENTS, dtype=np.uint8)
    out_cells = np.empty((tp.MAX_PLACEMENTS, 4, 2), dtype=np.int8)
    out_ar = np.empty((tp.MAX_PLACEMENTS, tp.BOARD_ROWS), dtype=np.uint16)
    out_lc = np.empty(tp.MAX_PLACEMENTS, dtype=np.uint8)
    out_nl = np.empty(tp.MAX_PLACEMENTS, dtype=np.int32)
    out_nlv = np.empty(tp.MAX_PLACEMENTS, dtype=np.int32)
    out_rw = np.empty(tp.MAX_PLACEMENTS, dtype=np.float32)
    out_mh = np.empty(tp.MAX_PLACEMENTS, dtype=np.uint8)
    out_ho = np.empty(tp.MAX_PLACEMENTS, dtype=np.uint8)
    out_tm = np.empty(tp.MAX_PLACEMENTS, dtype=np.uint8)
    out_hc = np.empty(tp.MAX_PLACEMENTS, dtype=np.uint8)
    cnt = int(
        moves_lib.nn_insp_list_moves_ex(
            board.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            0, 6, 19, 100, 0, 130, tp.MAX_PLACEMENTS,
            out_rot.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_x.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            out_tuck.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            out_ar.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            out_lc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_nl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_nlv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_rw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_mh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_ho.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out_hc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
    )
    assert cnt > 0
    tm_insp = out_lc[:cnt] == 4
    assert np.any(tm_insp)
    assert int(out_nlv[:cnt][tm_insp][0]) == 20
    assert abs(float(out_rw[:cnt][tm_insp][0]) - 25200.0) < 1e-3


def test_reset_from_boards_and_deep_eval_immediate_topout() -> None:
    lib = tp.load_env_lib()
    ds.bind_deep_search_lib(lib)

    empty = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
    dead = np.full(tp.BOARD_ROWS, 0x1FE, dtype=np.uint16)  # blocks spawn cols 1..8, not full

    rows = np.stack([empty, dead, _make_tetris_ready_board(), dead], axis=0)
    lines = np.array([0, 2, 10, 50], dtype=np.int32)
    level = np.array([19, 19, 20, 24], dtype=np.int32)
    prev_p = np.array([0xFF, 0, 3, 5], dtype=np.uint8)

    with tp.CppBatchEnv(
        lib, 4, 100, 100, seed_frac=0.0, seed=77, start_level=19, fixed_level=False, base_lines=130
    ) as env:
        n_imm = env.reset_from_boards(77, rows, lines, level, prev_p)
        assert n_imm == 2
        imm_sums = {int(env.summaries[i].gameIdx): env.summaries[i] for i in range(n_imm)}
        assert sorted(imm_sums.keys()) == [1, 3]
        for g, s in imm_sums.items():
            assert int(s.toppedOut) == 1 and int(s.hitLineCap) == 0
            assert int(s.score) == 0 and int(s.pieces) == 0
            assert int(s.lines) == int(lines[g]) and int(s.startLines) == int(lines[g])
            assert int(s.wasSeeded) == 1 and 0 <= int(s.nextPiece) < 7

        total = env.expand()
        assert total > 0
        counts = env.offsets[1:] - env.offsets[:-1]
        assert counts[0] > 0 and counts[1] == 0 and counts[2] > 0 and counts[3] == 0

        # Reject mismatched level, full row, float dtype, and out-of-range int wraparound
        bad_lv = level.copy()
        bad_lv[2] = 19
        for bad_call in [
            lambda: env.reset_from_boards(77, rows, lines, bad_lv, prev_p),
            lambda: env.reset_from_boards(77, np.where(np.arange(4)[:, None] == 0, np.uint16(0x3FF), rows), lines, level, prev_p),
            lambda: env.reset_from_boards(77, rows, lines.astype(np.float32), level, prev_p),
            lambda: env.reset_from_boards(77, rows, lines, level, np.array([-1, 0, 3, 5], dtype=np.int32)),
            lambda: env.reset_from_boards(77, rows, lines, level, np.array([256, 0, 3, 5], dtype=np.int32)),
            lambda: env.reset_from_boards(77, rows.astype(np.int32) + 65536, lines, level, prev_p),
        ]:
            try:
                bad_call()
                raise AssertionError("Expected ValueError on invalid reset_from_boards input")
            except ValueError:
                pass

    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = tp.build_tabula_rasa_model(
        "s", 100, 160, start_level=19, fixed_level=False, base_lines=130, value_mode="next_piece"
    ).to(device)

    # Partial immediate top-out + depth=2 progressive search
    cfg2 = ds.DeepSearchConfig(name="2ply_k3_init", depth=2, k1=3)
    res = ds.run_deep_eval(
        lib, model, fe, cfg2,
        num_games=4, seed=99, max_lines=100, eval_max_pieces=20,
        start_level=19, fixed_level=False, base_lines=130, value_mode="next_piece",
        device=device, max_batch=256, progress_interval_sec=0.0,
        init_boards=(rows, lines, level, prev_p),
    )
    assert res["games"] == 4
    assert res["per_game_scores"][1] == 0.0 and res["per_game_scores"][3] == 0.0

    # 100% immediate top-out boards handled cleanly
    all_dead = np.stack([dead, dead], axis=0)
    res_dead = ds.run_deep_eval(
        lib, model, fe, ds.DeepSearchConfig(name="1ply_dead", depth=1),
        num_games=2, seed=99, max_lines=100, eval_max_pieces=20,
        start_level=19, fixed_level=False, base_lines=130, value_mode="next_piece",
        device=device, max_batch=256, progress_interval_sec=0.0,
        init_boards=(all_dead, np.array([0, 1], dtype=np.int32), np.array([19, 19], dtype=np.int32), np.array([0, 1], dtype=np.uint8)),
    )
    assert res_dead["games"] == 2 and res_dead["mean_score"] == 0.0


def test_start_pool_seed_max_h_and_validation() -> None:
    lib = tp.load_env_lib()
    pool_rows = np.stack([_make_tetris_ready_board(), _make_tetris_ready_board()], axis=0)
    pool_lines = np.array([2, 3], dtype=np.int32)
    pool_prev = np.array([0, 0xFF], dtype=np.uint8)

    with tp.CppBatchEnv(
        lib, 8, 100, 200, seed_frac=0.0, seed=42, start_level=19, fixed_level=False, base_lines=130
    ) as env:
        # Invalid pool_frac & asymmetric pool_frac=0 with arrays must raise ValueError
        for bad_call in [
            lambda: env.set_start_pool(-0.1),
            lambda: env.set_start_pool(float("nan")),
            lambda: env.set_start_pool(0.0, pool_rows, pool_lines, pool_prev),
            lambda: env.set_start_pool(0.5, pool_rows, pool_lines, np.array([-1, 0], dtype=np.int32)),
            lambda: env.set_start_pool(0.5, pool_rows.astype(np.int32) + 65536, pool_lines, pool_prev),
        ]:
            try:
                bad_call()
                raise AssertionError("Expected ValueError on invalid set_start_pool")
            except ValueError:
                pass

        env.set_start_pool(1.0, pool_rows, pool_lines, pool_prev)
        env.reset_all(42, force_vanilla=False)
        assert env.expand() > 0
        for g in range(8):
            s = int(env.offsets[g])
            assert 2 <= int(env.lines[s]) <= 7

        # force_vanilla=True bypasses start pool
        env.reset_all(42, force_vanilla=True)
        assert env.expand() > 0
        for g in range(8):
            s = int(env.offsets[g])
            assert int(env.lines[s]) == 0

        # Mutually exclusive with seed_frac > 0
        for bad_call in [
            lambda: env.set_seed_frac(0.5),
            lambda: env.set_scaffold(0.5, 0, 0.5),
        ]:
            try:
                bad_call()
                raise AssertionError("Expected ValueError on pool_frac vs seed_frac conflict")
            except ValueError:
                pass

        env.set_start_pool(0.0)
        env.set_seed_frac(0.5)
        try:
            env.set_start_pool(0.5, pool_rows, pool_lines, pool_prev)
            raise AssertionError("Expected ValueError on seed_frac vs pool_frac conflict")
        except ValueError:
            pass

    # Level 18 allows seed_max_h=10; Level 19 rejects seed_max_h=7
    with tp.CppBatchEnv(
        lib, 4, 130, 100, seed_frac=1.0, seed=11, start_level=18, fixed_level=False, seed_max_h=10, target_well=0
    ) as env18:
        assert env18.expand() > 0
    try:
        tp.CppBatchEnv(
            lib, 4, 100, 100, seed_frac=1.0, seed=11, start_level=19, fixed_level=True, seed_max_h=7
        )
        raise AssertionError("Expected RuntimeError for L19 seed_max_h=7")
    except RuntimeError:
        pass


def test_cross_regime_init_preserves_hlgauss_buffers_and_rejects_poisoned_ckpts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        m_fix = tp.build_tabula_rasa_model(
            "s", 100, 160, start_level=19, fixed_level=True, base_lines=0, value_mode="next_piece"
        )
        init_ckpt = tmp_p / "fixed_l19.pt"
        torch.save(
            {
                "model_size": "s",
                "value_mode": "next_piece",
                "max_lines": 100,
                "start_level": 19,
                "fixed_level": True,
                "base_lines": 0,
                "num_bins": 160,
                "target_well": 0,
                "v_min": float(m_fix.head.v_min),
                "v_max": float(m_fix.head.v_max),
                "opt_steps": 10,
                "ema_state_dict": m_fix.state_dict(),
            },
            init_ckpt,
        )
        pool_path = tmp_p / "pool.npz"
        np.savez(
            pool_path,
            rows=np.stack([_make_tetris_ready_board()] * 4, axis=0),
            lines=np.array([0, 1, 2, 3], dtype=np.int32),
            prev_piece=np.array([0, 1, 2, 0xFF], dtype=np.uint8),
        )

        # 1. Without --allow-cross-regime-init, validation must reject fixed->prog init
        p = rma.build_arg_parser()
        args_strict = p.parse_args(
            [
                "--suite-name", "prog_strict",
                "--arms", "c0:0",
                "--model-size", "s",
                "--value-mode", "next_piece",
                "--init-ckpts", f"c0:{init_ckpt}",
                "--start-level", "19",
                "--no-fixed-level",
                "--base-lines", "130",
                "--max-lines", "100",
                "--num-bins", "160",
                "--scaffold-opt-steps", "0",
                "--max-opt-steps", "4",
                "--start-pool-npz", str(pool_path),
                "--start-pool-frac", "0.5",
            ]
        )
        ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        try:
            rma.validate_init_ckpt_payload("c0", 0, init_ckpt, ck, args_strict)
            raise AssertionError("Expected ValueError without --allow-cross-regime-init")
        except ValueError:
            pass

        # 2. With --allow-cross-regime-init, run end-to-end 4 optimizer steps and verify HL-Gauss buffers!
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "run_multi_arm.py"),
            "--suite-name", "prog_smoke",
            "--out-dir", str(tmp_p),
            "--arms", "c0:0",
            "--model-size", "s",
            "--value-mode", "next_piece",
            "--init-ckpts", f"c0:{init_ckpt}",
            "--allow-cross-regime-init",
            "--start-level", "19",
            "--no-fixed-level",
            "--base-lines", "130",
            "--max-lines", "100",
            "--max-pieces", "120",
            "--eval-max-pieces", "80",
            "--num-bins", "160",
            "--num-games", "8",
            "--scaffold-opt-steps", "0",
            "--max-opt-steps", "4",
            "--eval-every-opt", "4",
            "--eval-games", "4",
            "--skip-final-shootout",
            "--replay-capacity", "2048",
            "--min-replay", "32",
            "--batch-size", "16",
            "--ema-flush-min", "32",
            "--start-pool-npz", str(pool_path),
            "--start-pool-frac", "0.5",
            "--seed", "42",
        ]
        subprocess.run(cmd, check=True)
        out_ck = torch.load(tmp_p / "prog_smoke" / "c0" / "latest.pt", map_location="cpu", weights_only=False)
        assert out_ck["base_lines"] == 130
        assert out_ck["fixed_level"] is False
        assert abs(float(out_ck["v_min"]) - (-6.20)) < 1e-4
        assert abs(float(out_ck["v_max"]) - 32.75) < 1e-4
        # Persistent HL-Gauss buffers must reflect target [-6.20, 32.75], not source [-5.0, 26.75].
        for sd_name in ("state_dict", "ema_state_dict"):
            edges = out_ck[sd_name]["head.edges"]
            centers = out_ck[sd_name]["head.centers"]
            assert abs(float(edges[0].item()) - (-6.20)) < 1e-4, f"{sd_name} edges[0]={edges[0].item()}"
            assert abs(float(edges[-1].item()) - 32.75) < 1e-4, f"{sd_name} edges[-1]={edges[-1].item()}"
            assert float(centers[-1].item()) > 32.5, f"{sd_name} centers[-1]={centers[-1].item()}"

        # Verify target_probs(31.0) on loaded model puts mass near 31.0 (not uniform 10.875!)
        m_loaded = tp.build_tabula_rasa_model(
            "s", 100, 160, start_level=19, fixed_level=False, base_lines=130, value_mode="next_piece"
        )
        m_loaded.load_state_dict(out_ck["ema_state_dict"], strict=True)
        tp31 = m_loaded.head.target_probs(torch.tensor([31.0]))
        mean31 = float((tp31 * m_loaded.head.centers).sum().item())
        assert abs(mean31 - 31.0) < 0.05, f"target_probs(31.0) mean corrupted: {mean31}"

        # 3. Verify harvest_2ply_7head and distill_2ply accept clean progressive ckpt AND reject poisoned head.edges!
        h_args = h2.build_arg_parser().parse_args(
            [
                "--teacher-ckpt", str(tmp_p / "prog_smoke" / "c0" / "latest.pt"),
                "--teacher-model-size", "s",
                "--out-path", str(tmp_p / "h.npz"),
                "--start-level", "19", "--no-fixed-level", "--base-lines", "130",
                "--max-lines", "100", "--num-bins", "160",
            ]
        )
        assert h2.validate_teacher_ckpt(out_ck, h_args) == "ema_state_dict"

        d_args = d2.build_arg_parser().parse_args(
            [
                "--run-name", "d_test",
                "--harvest-path", str(tmp_p / "h.npz"),
                "--model-size", "s",
                "--start-level", "19", "--no-fixed-level", "--base-lines", "130",
                "--max-lines", "100", "--num-bins", "160",
            ]
        )
        assert d2.validate_init_ckpt(out_ck, d_args) == "ema_state_dict"

        poisoned = dict(out_ck)
        poisoned_sd = dict(out_ck["ema_state_dict"])
        poisoned_sd["head.edges"] = m_fix.head.edges.clone()
        poisoned["ema_state_dict"] = poisoned_sd
        poisoned_c = dict(out_ck)
        poisoned_c_sd = dict(out_ck["ema_state_dict"])
        poisoned_c_sd["head.centers"] = m_fix.head.centers.clone()
        poisoned_c["ema_state_dict"] = poisoned_c_sd
        for bad_ck in (poisoned, poisoned_c):
            for check_fn in [
                lambda c=bad_ck: h2.validate_teacher_ckpt(c, h_args),
                lambda c=bad_ck: d2.validate_init_ckpt(c, d_args),
                lambda c=bad_ck: rma.validate_init_ckpt_payload("c0", 0, tmp_p / "p.pt", c, args_strict),
            ]:
                try:
                    check_fn()
                    raise AssertionError("Expected ValueError on poisoned head.edges/centers buffer")
                except ValueError:
                    pass

        # 4. Verify --overwrite rejects start_pool_npz inside suite_dir & CLI mutual exclusions
        try:
            rma.check_no_init_overwrite_collision(
                tmp_p / "prog_smoke", {}, True, [("--start-pool-npz", tmp_p / "prog_smoke" / "pool.npz")]
            )
            raise AssertionError("Expected ValueError on start_pool_npz inside suite_dir")
        except ValueError:
            pass
        rma_req = ["--model-size", "s", "--value-mode", "next_piece", "--no-fixed-level", "--max-lines", "100", "--num-bins", "160"]
        for bad_cli in [
            rma_req + ["--suite-name", "x", "--arms", "c0:0", "--allow-cross-regime-init"],
            rma_req + [
                "--suite-name", "x", "--arms", "c0:0",
                "--start-pool-npz", str(pool_path), "--start-pool-frac", "0.5", "--scaffold-opt-steps", "10",
            ],
        ]:
            try:
                rma.validate_multi_args(p.parse_args(bad_cli))
                raise AssertionError(f"Expected ValueError on bad CLI {bad_cli}")
            except ValueError:
                pass


def test_start_pool_builder_forbidden_probes_and_validation() -> None:
    forb = pool_builder.build_forbidden_probe_set()
    # Verify exact match against bootstrap_warmstart.evaluate_ood_probes for all 10 wells
    spire_mask = np.uint16((1 << (9 - 4)) | (1 << (9 - 5)))
    for w in (0, 6, 7, 9):
        full_w = np.uint16(0x3FF ^ (1 << (9 - w)))
        for h in (0, 6, 7, 8, 12, 14, 16):
            b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
            if h > 0:
                b[tp.BOARD_ROWS - h :] = full_w
            assert b.tobytes() in forb, f"Missing flat H{h} w={w} in forbidden set"
        b_3h6 = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        b_3h6[tp.BOARD_ROWS - 6 :] = full_w
        for r_idx, col_off in ((19, 2), (17, 4), (16, 6)):
            c_h = (w + col_off) % tp.BOARD_WIDTH
            b_3h6[r_idx] &= np.uint16(0x3FF ^ (1 << (9 - c_h)))
        assert b_3h6.tobytes() in forb, f"Missing canonical 3hole_H6 w={w} in forbidden set"
        b_sp = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        b_sp[tp.BOARD_ROWS - 6 :] = full_w
        b_sp[2:14] = spire_mask
        assert b_sp.tobytes() in forb, f"Missing canonical spire_H18 w={w} in forbidden set"

    # Verify validate_args rejects invalid inputs
    p = pool_builder.build_arg_parser()
    for bad in [
        ["--out-path", "/tmp/x.npz", "--batch-games", "0"],
        ["--out-path", "/tmp/x.npz", "--seed", "-1"],
        ["--out-path", "/tmp/x.npz", "--n-smooth-tall", "-5"],
        [
            "--out-path", "/tmp/x.npz", "--n-clean-mid", "0", "--n-holed-rec", "0",
            "--n-smooth-tall", "0", "--warm-l18-games", "0", "--capped-l18-games", "0",
        ],
    ]:
        try:
            pool_builder.validate_args(p.parse_args(bad))
            raise AssertionError(f"Expected ValueError for {bad}")
        except ValueError:
            pass

    # Verify smooth tall generator produces parity-valid, unique, probe-disjoint boards
    rng = np.random.default_rng(123)
    r, l, pr = pool_builder.synthesize_smooth_tall_clean(64, forb, set(), rng)
    assert r.shape == (64, tp.BOARD_ROWS) and l.shape == (64,) and pr.shape == (64,)
    assert int(r.max()) < 0x3FF and int(l.min()) >= 0 and int(l.max()) <= 3
    for i in range(64):
        assert r[i].tobytes() not in forb
        assert int(np.unpackbits(r[i].view(np.uint8)).sum()) % 2 == 0


def test_harvest_with_start_pool_and_validation() -> None:
    lib = tp.load_env_lib()
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    model = tp.build_tabula_rasa_model(
        "s", 100, 160, start_level=19, fixed_level=False, base_lines=130, value_mode="next_piece"
    ).to(device)

    # CLI validation rejects invalid start-pool combinations
    hp = h2.build_arg_parser()
    base_cli = ["--teacher-ckpt", "/tmp/t.pt", "--teacher-model-size", "s", "--out-path", "/tmp/o.npz", "--no-fixed-level", "--max-lines", "100", "--num-bins", "160"]
    for bad_extra in [
        ["--start-pool-frac", "-0.1"],
        ["--start-pool-frac", "1.5"],
        ["--start-pool-frac", "nan"],
        ["--start-pool-frac", "0.3"],
        ["--start-pool-npz", "/tmp/pool.npz"],
    ]:
        try:
            h2.validate_harvest_args(hp.parse_args(base_cli + bad_extra))
            raise AssertionError(f"Expected ValueError for harvest args {bad_extra}")
        except ValueError:
            pass

    pool_rows = np.stack([_make_tetris_ready_board(), _make_tetris_ready_board()], axis=0)
    pool_lines = np.array([2, 3], dtype=np.int32)
    pool_prev = np.array([0, 0xFF], dtype=np.uint8)
    pool_data = (pool_rows, pool_lines, pool_prev)

    # Function-level validation rejects asymmetric pool args
    for pf, pd in [(0.5, None), (0.0, pool_data), (-0.1, None)]:
        try:
            h2.harvest_2ply_7head(
                lib, model, fe,
                clean_games=2, danger_games=0, batch_games=2, k1=3,
                max_lines=100, max_pieces=10, start_level=19, fixed_level=False,
                value_mode="next_piece", seed=123, device=device, max_batch=256,
                use_bf16=False, max_parents_chunk=32, base_lines=130,
                start_pool_data=pd, start_pool_frac=pf,
            )
            raise AssertionError(f"Expected ValueError for pf={pf}, has_data={pd is not None}")
        except ValueError:
            pass

    # End-to-end 2-ply harvest with start pool splits empty vs pool stats cleanly
    payload, meta = h2.harvest_2ply_7head(
        lib, model, fe,
        clean_games=8, danger_games=4, batch_games=8, k1=3,
        max_lines=100, max_pieces=12, start_level=19, fixed_level=False,
        value_mode="next_piece", seed=456, device=device, max_batch=256,
        use_bf16=False, max_parents_chunk=32, base_lines=130,
        start_pool_data=pool_data, start_pool_frac=0.5,
    )
    assert meta["clean_stats"]["games"] == 8
    assert meta["clean_empty_stats"]["games"] + meta["clean_pool_stats"]["games"] == 8
    assert meta["clean_empty_stats"]["games"] > 0 and meta["clean_pool_stats"]["games"] > 0
    assert meta["danger_empty_stats"]["games"] + meta["danger_pool_stats"]["games"] == 4
    assert meta["start_pool_frac"] == 0.5 and meta["start_pool_size"] == 2
    assert int(payload["b_rows"].shape[0]) > 0

    # Verify distill_2ply metadata validator accepts the start-pool progressive harvest
    dp = d2.build_arg_parser()
    d_args = dp.parse_args([
        "--run-name", "tmp_d", "--harvest-path", "/tmp/h.npz",
        "--model-size", "s", "--start-level", "19", "--no-fixed-level", "--base-lines", "130",
        "--max-lines", "100", "--num-bins", "160", "--target-well", "0", "--eval-games", "0",
    ])
    d2.validate_harvest_meta(meta, d_args)


def test_ood_dual_line_and_pool_loader_rejection() -> None:
    # 1. level_for_lines matches authentic NES progressive progression
    assert tp.level_for_lines(19, True, 0, 20) == 19
    assert tp.level_for_lines(19, False, 130, 0) == 19
    assert tp.level_for_lines(19, False, 130, 20) == 21
    assert tp.level_for_lines(19, False, 130, 99) == 28
    assert tp.level_for_lines(19, False, 130, 100) == 29
    assert tp.level_for_lines(18, False, 0, 129) == 18
    assert tp.level_for_lines(18, False, 0, 130) == 19

    # 2. validate_hlgauss_edges_match rejects NaN buffers
    m = tp.build_tabula_rasa_model(
        "s", 100, 160, start_level=19, fixed_level=False, base_lines=130, value_mode="next_piece"
    )
    nan_sd = {k: v.clone() for k, v in m.state_dict().items()}
    nan_sd["head.edges"][0] = float("nan")
    try:
        tp.validate_hlgauss_edges_match(nan_sd, float(m.head.v_min), float(m.head.v_max), "nan_test")
        raise AssertionError("Expected ValueError on NaN head.edges")
    except ValueError:
        pass

    # 3. evaluate_ood_probes supports explicit probe_line=0 & progressive base_lines=130
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    o0 = bw.evaluate_ood_probes(
        m, fe, max_lines=100, start_level=19, device=device, max_batch=64, use_bf16=False,
        value_mode="next_piece", target_well=0, probe_line=0, fixed_level=False, base_lines=130,
    )
    o20 = bw.evaluate_ood_probes(
        m, fe, max_lines=100, start_level=19, device=device, max_batch=64, use_bf16=False,
        value_mode="next_piece", target_well=0, probe_line=20, fixed_level=False, base_lines=130,
    )
    assert "spire_H18" in o0 and "ood_pass" in o0 and "spire_H18" in o20
    for bad_line in (-1, 100):
        try:
            bw.evaluate_ood_probes(
                m, fe, max_lines=100, start_level=19, device=device, max_batch=64, use_bf16=False,
                value_mode="next_piece", target_well=0, probe_line=bad_line,
                fixed_level=False, base_lines=130,
            )
            raise AssertionError(f"Expected ValueError for probe_line={bad_line}")
        except ValueError:
            pass

    # 4. load_and_validate_start_pool rejects malformed archives
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        ok_rows = np.stack([_make_tetris_ready_board()], axis=0)
        ok_lines = np.array([0], dtype=np.int32)
        ok_prev = np.array([0], dtype=np.uint8)
        bad_cases = [
            ("missing_key.npz", {"rows": ok_rows, "lines": ok_lines}),
            ("full_row.npz", {"rows": np.full((1, 20), 0x3FF, dtype=np.uint16), "lines": ok_lines, "prev_piece": ok_prev}),
            ("line_oob.npz", {"rows": ok_rows, "lines": np.array([100], dtype=np.int32), "prev_piece": ok_prev}),
            ("float_lines.npz", {"rows": ok_rows, "lines": np.array([0.0], dtype=np.float32), "prev_piece": ok_prev}),
            ("bad_prev.npz", {"rows": ok_rows, "lines": ok_lines, "prev_piece": np.array([7], dtype=np.uint8)}),
        ]
        for fname, kwargs in bad_cases:
            p = tmp_p / fname
            np.savez(p, **kwargs)
            try:
                tp.load_and_validate_start_pool(p, max_lines=100)
                raise AssertionError(f"Expected ValueError for {fname}")
            except ValueError:
                pass


def test_start_pool_builder_trained_l18_mode_validation() -> None:
    p = pool_builder.build_arg_parser()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        # 1. Mutual exclusion with legacy warm/capped games
        args_both = p.parse_args([
            "--out-path", str(tmp_p / "p.npz"),
            "--l18-ckpt", str(tmp_p / "l18.pt"),
            "--seam-ckpt", str(tmp_p / "l19.pt"),
            "--l18-games", "10",
            "--warm-l18-games", "5", "--capped-l18-games", "0",
            "--n-clean-mid", "0", "--n-holed-rec", "0", "--n-smooth-tall", "4",
        ])
        try:
            pool_builder.validate_args(args_both)
            raise AssertionError("Expected ValueError on mutually exclusive --l18-ckpt + --warm-l18-games")
        except ValueError:
            pass

        # 2. Missing --seam-ckpt rejected
        args_noseam = p.parse_args([
            "--out-path", str(tmp_p / "p.npz"),
            "--l18-ckpt", str(tmp_p / "l18.pt"),
            "--l18-games", "10",
            "--warm-l18-games", "0", "--capped-l18-games", "0",
            "--n-clean-mid", "0", "--n-holed-rec", "0", "--n-smooth-tall", "4",
        ])
        try:
            pool_builder.validate_args(args_noseam)
            raise AssertionError("Expected ValueError on --l18-ckpt without --seam-ckpt")
        except ValueError:
            pass

        # 2b. --l18-weights-kind online without --l18-ckpt rejected
        args_wk = p.parse_args([
            "--out-path", str(tmp_p / "p.npz"),
            "--l18-weights-kind", "online",
            "--warm-l18-games", "0", "--capped-l18-games", "0",
            "--n-clean-mid", "0", "--n-holed-rec", "0", "--n-smooth-tall", "4",
        ])
        try:
            pool_builder.validate_args(args_wk)
            raise AssertionError("Expected ValueError on --l18-weights-kind online without --l18-ckpt")
        except ValueError:
            pass

        # 3. validate_l18_ckpt verifies regime, seam path, and HL-Gauss edges
        m19 = tp.build_tabula_rasa_model(
            "s", 100, 160, start_level=19, fixed_level=False, base_lines=130, value_mode="next_piece"
        )
        seam_p = tmp_p / "l19_seam.pt"
        torch.save({
            "model_size": "s", "value_mode": "next_piece", "start_level": 19,
            "fixed_level": False, "base_lines": 130, "max_lines": 100, "num_bins": 160,
            "ema_state_dict": m19.state_dict(),
        }, seam_p)
        fe = tp.BoardFeatureExtractor()
        seam_eval = tp.SeamPayoutEvaluator(seam_p, fe, torch.device("cpu"), max_batch=64, use_bf16=False)
        seam_max_teq = seam_eval.seam_max_teq_in_units(float(tp.score_unit_for_level(18)))
        m18 = tp.build_tabula_rasa_model(
            "s", 130, 256, start_level=18, fixed_level=False, base_lines=0,
            value_mode="next_piece", seam_max_teq=seam_max_teq,
        )
        ck_ok = {
            "model_size": "s", "value_mode": "next_piece", "start_level": 18,
            "fixed_level": False, "base_lines": 0, "max_lines": 130, "rem_horizon": 230,
            "num_bins": 256, "seam_ckpt": str(seam_p), "ema_state_dict": m18.state_dict(),
        }
        assert pool_builder.validate_l18_ckpt(ck_ok, "ok", seam_p, seam_max_teq, "ema") == "ema_state_dict"
        ck_bad_seam = dict(ck_ok, seam_ckpt=str(tmp_p / "other.pt"))
        try:
            pool_builder.validate_l18_ckpt(ck_bad_seam, "bad_seam", seam_p, seam_max_teq, "ema")
            raise AssertionError("Expected ValueError on mismatched seam_ckpt")
        except ValueError:
            pass
        # Smoke capture_trained_l18_handoffs (ensures C++ env + seam evaluator execute without error)
        lib = tp.load_env_lib()
        r_h, l_h, p_h = pool_builder.capture_trained_l18_handoffs(
            lib, m18, seam_eval, fe, torch.device("cpu"),
            num_games=4, batch_games=4, seed=12345, forbidden=pool_builder.build_forbidden_probe_set(),
        )
        assert r_h.ndim == 2 and r_h.shape[1] == 20 and l_h.shape[0] == r_h.shape[0] and p_h.shape[0] == r_h.shape[0]


def main() -> None:
    test_base_lines_validation_and_hlgauss_bounds()
    test_progressive_l19_scoring_1ply_2ply_all7_and_non_tetris()
    test_reset_from_boards_and_deep_eval_immediate_topout()
    test_start_pool_seed_max_h_and_validation()
    test_cross_regime_init_preserves_hlgauss_buffers_and_rejects_poisoned_ckpts()
    test_start_pool_builder_forbidden_probes_and_validation()
    test_start_pool_builder_trained_l18_mode_validation()
    test_harvest_with_start_pool_and_validation()
    test_ood_dual_line_and_pool_loader_rejection()
    print("test_prog_l19_and_seeding PASSED", flush=True)


if __name__ == "__main__":
    main()
