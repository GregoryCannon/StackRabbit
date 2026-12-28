#!/usr/bin/env python3
"""Unit tests for build_l26_29_pools.py and eval_l29_seam_honesty.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_l26_29_pools as bp  # noqa: E402
import eval_l29_seam_honesty as eh  # noqa: E402
import train_pilot as tp  # noqa: E402


def test_mirror_parity_and_board_stats() -> None:
    b_c0 = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
    b_c0[16:20] = np.uint16(0x1FF)
    b_c9 = bp.mirror_rows(b_c0)
    assert np.all(b_c9[16:20] == np.uint16(0x3FE))
    assert np.array_equal(bp.mirror_rows(b_c9), b_c0)

    mh, hol, col_h, wcol = bp.board_stats_batch(np.stack([b_c0, b_c9], axis=0))
    assert mh.tolist() == [4, 4] and hol.tolist() == [0, 0]
    assert wcol.tolist() == [0, 9]
    assert col_h[0, 0] == 0 and col_h[0, 9] == 4
    assert col_h[1, 9] == 0 and col_h[1, 0] == 4

    # Synthetic clean wells (including min_h == max_h == 1 edge case!) must have strictly even parity
    rng = np.random.default_rng(123)
    for w in range(tp.BOARD_WIDTH):
        b1 = bp._make_clean_well_board(rng, w, 1, 1)
        assert bp.board_cell_count(b1) % 2 == 0 and bp.is_spawn_safe_board(b1)
        b2 = bp._make_clean_well_board(rng, w, 2, 6)
        mh2, hol2, ch2, w2 = bp.board_stats_batch(b2[None, :])
        assert int(hol2[0]) == 0 and int(ch2[0, w]) == 0 and 2 <= int(mh2[0]) <= 6
        assert int(w2[0]) == w and bp.board_cell_count(b2) % 2 == 0 and bp.is_spawn_safe_board(b2)

    # Synthetic messy boards across every hole count 1..4 must have strictly even parity
    for h_cnt in (1, 2, 3, 4):
        for _ in range(15):
            bm = bp._make_messy_board(rng, 6, 12, h_cnt, h_cnt)
            mhm, holm, _, _ = bp.board_stats_batch(bm[None, :])
            assert 6 <= int(mhm[0]) <= 12 and int(holm[0]) == h_cnt
            assert bp.board_cell_count(bm) % 2 == 0 and bp.is_spawn_safe_board(bm)


def test_harvested_assembly_disjointness_and_env_compat() -> None:
    """Exercises harvested-board paths, mirror/probe disjointness, even parity, and CppBatchEnv loading."""
    rng = np.random.default_rng(777)
    # Build rich realistic harvested buckets (including exact canonical probes to verify exclusion!)
    ho_list: list[tuple[np.ndarray, int, int, int]] = []
    # Inject canonical c0_H4 and c9_H6 flat probes to confirm they are filtered out of train pool
    flat_c0_h4 = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
    flat_c0_h4[16:20] = np.uint16(0x1FF)
    ho_list.append((flat_c0_h4, 0, 0, 16))
    for _ in range(30):
        ho_list.append((bp._make_clean_well_board(rng, 0, 2, 8), 0, int(rng.integers(0, 7)), 16))
        ho_list.append((bp._make_clean_well_board(rng, 9, 2, 8), 0, int(rng.integers(0, 7)), 10))
        ho_list.append((bp._make_messy_board(rng, 6, 10, 1, 3), 0, int(rng.integers(0, 7)), 0))
    clean_list = [
        (bp._make_clean_well_board(rng, 0, 2, 7), int(rng.integers(2, 24)), int(rng.integers(0, 7)), 16)
        for _ in range(40)
    ]
    midw_list = [
        (bp._make_clean_well_board(rng, 0 if i % 2 == 0 else 9, 2, 7), int(rng.integers(8, 23)), int(rng.integers(0, 7)), 15)
        for i in range(30)
    ]
    messy_list = [
        (bp._make_messy_board(rng, 6, 10, 1, 2), int(rng.integers(4, 24)), int(rng.integers(0, 7)), 10)
        for _ in range(30)
    ]
    harvested = {
        "handoffs": ho_list,
        "mid_clean_c0": clean_list,
        "mid_window_outer": midw_list,
        "mid_messy": messy_list,
    }

    with tempfile.TemporaryDirectory() as td:
        pools_dir = Path(td) / "pools"
        summary = bp.assemble_pools_from_harvest(
            harvested,
            pools_dir,
            seed=99,
            n_l29_train_ho=30,
            n_l29_train_synth_outer=12,
            n_l29_train_messy=12,
            n_l29_eval_per_stratum=6,
            n_l26_train_total=48,
            n_l26_eval_c0=10,
            n_l26_eval_c9=6,
            n_l26_eval_messy=4,
            n_l26_eval_empty=4,
        )
        assert summary["pools"]["l29_handoff_train"]["count"] == 54
        assert summary["pools"]["l29_handoff_eval_300"]["count"] == 24
        assert summary["pools"]["l26_train_start_pool"]["count"] == 48
        assert summary["pools"]["l26_eval_pool_500"]["count"] == 24

        # Overwrite protection rejects re-running without overwrite=True
        try:
            bp.assemble_pools_from_harvest(harvested, pools_dir, seed=99, overwrite=False)
            raise AssertionError("Expected FileExistsError without overwrite=True")
        except FileExistsError:
            pass

        # Load every saved pool and verify exact + mirror + canonical-probe disjointness and even parity
        l29_tr_r, l29_tr_l, l29_tr_p, l29_tr_d = tp.load_and_validate_start_pool_das(
            pools_dir / "l29_handoff_train_pool.npz", 0, stationary=True
        )
        l29_ev_r, _, _, _ = tp.load_and_validate_start_pool_das(
            pools_dir / "l29_handoff_eval_300.npz", 0, stationary=True
        )
        l26_tr_r, l26_tr_l, l26_tr_p, l26_tr_d = tp.load_and_validate_start_pool_das(
            pools_dir / "l26_train_start_pool.npz", 30, stationary=False
        )
        l26_ev_r, _, l26_ev_p, _ = tp.load_and_validate_start_pool_das(
            pools_dir / "l26_eval_pool_500.npz", 30, stationary=False
        )
        assert l29_tr_d is not None and l26_tr_d is not None
        assert int((l26_ev_p == 255).sum()) == 4

        l29_tr_set = {r.tobytes() for r in l29_tr_r}
        l29_ev_mc = {r.tobytes() for r in l29_ev_r} | {bp.mirror_rows(r).tobytes() for r in l29_ev_r}
        assert l29_tr_set.isdisjoint(l29_ev_mc)
        assert l29_tr_set.isdisjoint(bp.build_canonical_probe_forbidden())

        l26_tr_ne = {r.tobytes() for r in l26_tr_r if int(r.max()) > 0}
        l26_ev_mc = {r.tobytes() for r in l26_ev_r if int(r.max()) > 0} | {
            bp.mirror_rows(r).tobytes() for r in l26_ev_r if int(r.max()) > 0
        }
        assert l26_tr_ne.isdisjoint(l26_ev_mc)

        # Verify CppBatchEnv.set_start_pool directly accepts both training pools
        lib = tp.load_env_lib()
        with tp.CppBatchEnv(
            lib, 8, 0, 80, seed_frac=0.0, seed=1, start_level=29, fixed_level=True,
            input_speed="das_qt", stationary=True,
        ) as env29:
            env29.set_start_pool(0.5, l29_tr_r, l29_tr_l, l29_tr_p, pool_das=l29_tr_d)
            env29.reset_all(2, force_vanilla=False)
        with tp.CppBatchEnv(
            lib, 8, 30, 80, seed_frac=0.0, seed=1, start_level=26, fixed_level=False,
            base_lines=200, input_speed="das_qt", stationary=False,
        ) as env26:
            env26.set_start_pool(0.6, l26_tr_r, l26_tr_l, l26_tr_p, pool_das=l26_tr_d)
            env26.reset_all(2, force_vanilla=False)


def test_build_pools_and_honesty_gate_e2e_and_prev255() -> None:
    device = torch.device("cpu")
    torch.manual_seed(2629)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        m26 = tp.build_tabula_rasa_model(
            "rc_s", 30, 160, start_level=26, fixed_level=False, base_lines=200,
            value_mode="next_piece", use_das_globals=True,
        )
        ck26_p = td_p / "boot_l26.pt"
        torch.save(
            {
                "model_size": "rc_s", "value_mode": "next_piece", "input_speed": "das_qt",
                "use_das_globals": True, "global_dim": tp.DAS_GLOBAL_DIM,
                "start_level": 26, "fixed_level": False, "base_lines": 200, "max_lines": 30,
                "num_bins": 160, "stationary": False, "opt_steps": 10,
                "ema_state_dict": m26.state_dict(),
            },
            ck26_p,
        )
        m29 = tp.build_tabula_rasa_model(
            "rc_s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
            stationary=True, hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=True,
        )
        with torch.no_grad():
            m29.head.base_logits.weight.normal_(0.0, 0.2)
            m29.head.base_logits.bias[40:80].fill_(2.0)
        ck29_p = td_p / "l29_stat.pt"
        torch.save(
            {
                "model_size": "rc_s", "value_mode": "next_piece", "input_speed": "das_qt",
                "use_das_globals": True, "global_dim": tp.DAS_GLOBAL_DIM,
                "start_level": 29, "fixed_level": True, "base_lines": 0, "max_lines": 0,
                "num_bins": 128, "stationary": True, "v_min": -1.5, "v_max": 10.0,
                "ema_state_dict": m29.state_dict(),
            },
            ck29_p,
        )

        # Verify CLI invalid args rejected up front
        for bad_kw in (dict(rollout_games=0), dict(batch_games=0), dict(max_batch=0)):
            try:
                bp.build_all_pools(ck26_p, td_p / "bad", device=device, **bad_kw)
                raise AssertionError(f"Expected ValueError for {bad_kw}")
            except ValueError:
                pass

        pools_dir = td_p / "pools"
        summary = bp.build_all_pools(
            ck26_p,
            pools_dir,
            rollout_games=12,
            batch_games=6,
            seed=42,
            device=device,
            n_l29_train_ho=20,
            n_l29_train_synth_outer=8,
            n_l29_train_messy=8,
            n_l29_eval_per_stratum=4,
            n_l26_train_total=32,
            n_l26_eval_c0=6,
            n_l26_eval_c9=4,
            n_l26_eval_messy=4,
            n_l26_eval_empty=2,
        )
        assert summary["pools"]["l29_handoff_eval_300"]["count"] == 16

        # Verify eval_l29_expected_pts handles prev_piece == 255 with exact NES_STATIONARY_PROB
        fe = tp.BoardFeatureExtractor().to(device)
        seam_eval = tp.SeamPayoutEvaluator(ck29_p, fe, device, max_batch=64)
        b_empty = np.zeros((2, tp.BOARD_ROWS), dtype=np.uint16)
        pts_255 = eh.eval_l29_expected_pts(
            seam_eval, b_empty, np.array([255, 0], dtype=np.uint8), np.array([16, 16], dtype=np.uint8)
        )
        raw7 = tp.infer_all7_values(
            seam_eval.model, fe, b_empty[:1], np.zeros(1, dtype=np.int32),
            np.array([29], dtype=np.int32), 0, device, 64, False,
            rem_horizon=0, stationary=True, das_u8=np.array([16], dtype=np.uint8),
        )[0]
        exp_255 = float(np.dot(np.clip(raw7, 0.0, 10.0), eh.NES_STATIONARY_PROB)) * 36000.0
        assert abs(float(pts_255[0]) - exp_255) < 1e-2

        # Run Gate 2B via subprocess with --out-json and --fail-on-gate (synthetic model fails gate -> exit 2)
        out_json = td_p / "gate2b.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "eval_l29_seam_honesty.py"),
                "--ckpt", str(ck29_p),
                "--eval-pool", str(pools_dir / "l29_handoff_eval_300.npz"),
                "--empty-games", "4",
                "--handoff-repeats", "2",
                "--eval-max-pieces", "40",
                "--out-json", str(out_json),
                "--fail-on-gate",
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 2, f"Expected exit 2 on synthetic gate failure, got {proc.returncode}: {proc.stderr}"
        payload = json.loads(out_json.read_text())
        assert payload["weights_key"] == "ema_state_dict"
        assert "mc_se" in payload["handoff_overall"]
        assert payload["gate_checks"]["ALL_PASS"] is False


if __name__ == "__main__":
    test_mirror_parity_and_board_stats()
    test_harvested_assembly_disjointness_and_env_compat()
    test_build_pools_and_honesty_gate_e2e_and_prev255()
    print("test_l26_29_pools_and_honesty PASSED")
