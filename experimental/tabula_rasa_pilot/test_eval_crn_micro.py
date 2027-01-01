#!/usr/bin/env python3
"""Comprehensive unit tests for eval_crn_micro.py and run_deep_eval(return_terminal_states=True)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import deep_search as ds
import delta_das as dd
import eval_crn_micro as ecm
import train_pilot as tp


def _save_dummy_vfull_ckpt(
    path: Path,
    *,
    seed: int,
    shift_bias: float = 0.0,
    das_encoding: str = "none",
    include_seam_max_teq: bool = True,
    seam_max_teq: float = 0.0,
) -> None:
    torch.manual_seed(seed)
    use_das = das_encoding != "none"
    m = tp.build_tabula_rasa_model(
        "rc_xs2",
        max_lines=230,
        num_bins=64,
        start_level=18,
        fixed_level=False,
        base_lines=0,
        value_mode="next_piece",
        hl_v_min=-5.0,
        hl_v_max=65.0,
        use_das_globals=use_das,
        das_encoding=(das_encoding if use_das else "legacy4"),
    )
    with torch.no_grad():
        if shift_bias != 0.0:
            centers = m.head.centers.float()
            target_logits = -0.5 * ((centers - (25.0 + shift_bias)) / 3.0) ** 2
            m.head.base_logits.bias.copy_(target_logits)
    ck: dict[str, object] = {
        "model_size": "rc_xs2",
        "value_mode": "next_piece",
        "das_encoding": das_encoding,
        "global_dim": tp.das_global_dim_for_encoding(das_encoding) if use_das else tp.BASE_GLOBAL_DIM,
        "num_bins": 64,
        "v_min": -5.0,
        "v_max": 65.0,
        "max_lines": 230,
        "rem_horizon": 230,
        "start_level": 18,
        "fixed_level": False,
        "base_lines": 0,
        "stationary": False,
        "ema_state_dict": m.state_dict(),
    }
    if include_seam_max_teq:
        ck["seam_max_teq"] = float(seam_max_teq)
    torch.save(ck, str(path))


def _save_dummy_seam_ckpt(path: Path, *, seed: int) -> float:
    """Saves a stationary Level 29 das_qt seam checkpoint and returns its L18 seam_max_teq."""
    torch.manual_seed(seed)
    m = tp.build_tabula_rasa_model(
        "rc_xs2",
        max_lines=0,
        num_bins=64,
        start_level=29,
        fixed_level=True,
        base_lines=0,
        value_mode="next_piece",
        stationary=True,
        hl_v_min=-2.0,
        hl_v_max=10.0,
        use_das_globals=True,
        das_encoding="legacy4",
    )
    ck = {
        "model_size": "rc_xs2",
        "value_mode": "next_piece",
        "input_speed": "das_qt",
        "das_encoding": "legacy4",
        "use_das_globals": True,
        "global_dim": tp.das_global_dim_for_encoding("legacy4"),
        "num_bins": 64,
        "v_min": -2.0,
        "v_max": 10.0,
        "max_lines": 0,
        "rem_horizon": 0,
        "start_level": 29,
        "fixed_level": True,
        "base_lines": 0,
        "stationary": True,
        "ema_state_dict": m.state_dict(),
    }
    torch.save(ck, str(path))
    fe = tp.BoardFeatureExtractor()
    se = tp.SeamPayoutEvaluator(path, fe, torch.device("cpu"), max_batch=64, use_bf16=False)
    return float(se.seam_max_teq_in_units(tp.score_unit_for_level(18)))


def _save_dummy_delta_das(path: Path, *, seed: int, seam_max_teq: float = 0.0) -> None:
    torch.manual_seed(seed)
    net = dd.DeltaDasNet(size="xs2", beta=4.0)
    ck = {
        "size": "xs2",
        "beta": 4.0,
        "buckets": list(dd.DELTA_DAS_BUCKETS),
        "input_speed": "das_qt_rt18",
        "start_level": 18,
        "fixed_level": False,
        "base_lines": 0,
        "max_lines": 230,
        "rem_horizon": 230,
        "stationary": False,
        "seam_max_teq": float(seam_max_teq),
        "state_dict": net.state_dict(),
    }
    torch.save(ck, str(path))


def _make_synthetic_start_bank(path: Path, n: int = 16, *, include_immediate_dead: bool = False) -> None:
    rng = np.random.default_rng(1234)
    rows = np.zeros((n, tp.BOARD_ROWS), dtype=np.uint16)
    lines = np.linspace(0, 224, n, dtype=np.int32)
    level = np.array([tp.level_for_lines(18, False, 0, int(x)) for x in lines], dtype=np.int32)
    prev_piece = rng.integers(0, 7, size=n, dtype=np.uint8)
    das = np.where(np.arange(n) % 4 == 0, 5, 16).astype(np.uint8)
    for i in range(n):
        h = int(2 + (i % 4))
        for r in range(tp.BOARD_ROWS - h, tp.BOARD_ROWS):
            rows[i, r] = np.uint16(0x01FF)
    if include_immediate_dead:
        # All 20 rows filled in cols 0..8 (valid non-full rows, spawn cols 3..6 blocked).
        rows[0, :] = np.uint16(0x01FF)
        lines[0] = 20
        level[0] = 18
    np.savez_compressed(
        str(path),
        rows=rows,
        lines=lines,
        level=level,
        prev_piece=prev_piece,
        das=das,
        game_id=np.arange(n, dtype=np.int32),
    )


def _expect_raises(exc_type: type[Exception], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} from {fn.__name__}")


def test_crn_micro_seam_identity_antisymmetry_and_immediate_dead() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        seam_p = tmp / "seam_l29.pt"
        seam_max_teq = _save_dummy_seam_ckpt(seam_p, seed=55)
        assert seam_max_teq > 0.0

        # Base ckpts intentionally omit seam_max_teq to verify adjudicate_crn_pair uses arm_meta['seam_max_teq'].
        ck_a = tmp / "model_a.pt"
        ck_b = tmp / "model_b.pt"
        dd_p = tmp / "dd_seam.pt"
        bank_p = tmp / "bank.npz"
        _save_dummy_vfull_ckpt(ck_a, seed=101, shift_bias=0.0, include_seam_max_teq=False)
        _save_dummy_vfull_ckpt(ck_b, seed=202, shift_bias=8.0, include_seam_max_teq=False)
        _save_dummy_delta_das(dd_p, seed=303, seam_max_teq=seam_max_teq)
        _make_synthetic_start_bank(bank_p, n=12, include_immediate_dead=True)

        # Verify mutually exclusive mode guard (start_bank_npz + num_games).
        _expect_raises(
            ValueError,
            ecm.run_arm_eval,
            ckpt=str(ck_a),
            delta_das_ckpt=str(dd_p),
            seam_ckpt=str(seam_p),
            out_npz=str(tmp / "bad.npz"),
            start_bank_npz=str(bank_p),
            num_games=12,
            device_str="cpu",
        )
        # Verify invalid input_speed rejection.
        _expect_raises(
            ValueError,
            ecm.run_arm_eval,
            ckpt=str(ck_a),
            delta_das_ckpt=str(dd_p),
            seam_ckpt=str(seam_p),
            out_npz=str(tmp / "bad2.npz"),
            input_speed="das_qt_rt19",
            num_games=4,
            device_str="cpu",
        )

        for depth, k1 in ((1, 0), (2, 0)):
            tag = f"d{depth}"
            sa = ecm.run_arm_eval(
                ckpt=str(ck_a),
                delta_das_ckpt=str(dd_p),
                seam_ckpt=str(seam_p),
                out_npz=str(tmp / f"arm_a_{tag}.npz"),
                out_json=str(tmp / f"arm_a_{tag}.json"),
                name=f"A_{tag}",
                input_speed="das_qt_rt18",
                depth=depth,
                k1=k1,
                ply2_mode="nnb",
                seed=777001,
                start_bank_npz=str(bank_p),
                horizon_pieces=6,
                fp16_trunk=False,
                device_str="cpu",
                progress_interval_sec=0.0,
            )
            sb = ecm.run_arm_eval(
                ckpt=str(ck_b),
                delta_das_ckpt=str(dd_p),
                seam_ckpt=str(seam_p),
                out_npz=str(tmp / f"arm_b_{tag}.npz"),
                out_json=str(tmp / f"arm_b_{tag}.json"),
                name=f"B_{tag}",
                input_speed="das_qt_rt18",
                depth=depth,
                k1=k1,
                ply2_mode="nnb",
                seed=777001,
                start_bank_npz=str(bank_p),
                horizon_pieces=6,
                fp16_trunk=False,
                device_str="cpu",
                progress_interval_sec=0.0,
            )
            assert sa["metrics"]["games"] == 12
            assert abs(sa["arm_meta"]["seam_max_teq"] - seam_max_teq) < 1e-5
            # Strict RFC 8259 JSON round-trip check.
            json.loads((tmp / f"arm_a_{tag}.json").read_text())

            with np.load(sa["out_npz"]) as da:
                t_out = da["per_game_topped_out"].astype(bool)
                h_cap = da["per_game_hit_cap"].astype(bool)
                t_surv = da["term_surv_mask"].astype(bool)
                assert t_out[0] and (not t_surv[0]) and (not h_cap[0]), "Board 0 must immediate top-out"
                assert np.all((t_out.astype(int) + h_cap.astype(int) + t_surv.astype(int)) == 1)

            id_res = ecm.adjudicate_crn_pair(
                tmp / f"arm_a_{tag}.json", tmp / f"arm_a_{tag}.json", device_str="cpu"
            )
            assert id_res["delta_sym"]["mean"] == 0.0
            assert id_res["delta_sym"]["ties"] == 12

            ab = ecm.adjudicate_crn_pair(
                tmp / f"arm_a_{tag}.json",
                tmp / f"arm_b_{tag}.json",
                device_str="cpu",
                out_json=str(tmp / f"adj_{tag}.json"),
            )
            ba = ecm.adjudicate_crn_pair(
                tmp / f"arm_b_{tag}.json", tmp / f"arm_a_{tag}.json", device_str="cpu"
            )
            assert abs(ab["delta_sym"]["mean"] + ba["delta_sym"]["mean"]) < 1e-2
            assert abs(ab["delta_va"]["mean"] + ba["delta_vb"]["mean"]) < 1e-2
            assert abs(ab["delta_vb"]["mean"] + ba["delta_va"]["mean"]) < 1e-2
            assert ab["scale_gap_warning"] is True
            assert ab["both_partners_changed"] is False
            assert set(ab["outcome_breakdown"].keys()) == {
                "both_trunc", "a_top_b_alive", "a_alive_b_top", "both_top", "any_cap_no_top"
            }
            assert sum(v["count"] for v in ab["outcome_breakdown"].values()) == 12
            # Strict JSON parse verification.
            json.loads((tmp / f"adj_{tag}.json").read_text())

        # Corrupt next_piece on Arm B to verify CRN alignment violation raises RuntimeError.
        bad_npz = tmp / "arm_b_d1_corrupt.npz"
        with np.load(tmp / "arm_b_d1.npz") as d0:
            arrs = {k: d0[k].copy() for k in d0.files}
        surv_idx = np.flatnonzero(arrs["term_surv_mask"])
        assert surv_idx.size > 0
        arrs["term_next_piece"][surv_idx[0]] = (int(arrs["term_next_piece"][surv_idx[0]]) + 1) % 7
        np.savez_compressed(str(bad_npz), **arrs)
        jb_corrupt = json.loads((tmp / "arm_b_d1.json").read_text())
        jb_corrupt["out_npz"] = str(bad_npz)
        corrupt_j = tmp / "arm_b_d1_corrupt.json"
        corrupt_j.write_text(json.dumps(jb_corrupt))
        _expect_raises(
            RuntimeError, ecm.adjudicate_crn_pair, tmp / "arm_a_d1.json", corrupt_j, device_str="cpu"
        )
    print("  [ok] test_crn_micro_seam_identity_antisymmetry_and_immediate_dead")


def test_build_bank_multi_cand_and_pair_full_guards() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Multi-candidate harvest (2 cands per decision, chosen at index 1) with non-divisible quota.
        n_dec = 92
        n_b = n_dec * 2
        b_rows = np.zeros((n_b, tp.BOARD_ROWS), dtype=np.uint16)
        b_lines = np.repeat(np.repeat(np.arange(0, 230, 5, dtype=np.int16), 2), 2)
        b_level = np.array([tp.level_for_lines(18, False, 0, int(x)) for x in b_lines], dtype=np.uint8)
        b_das = np.full(n_b, 16, dtype=np.uint8)
        b_is_clean = np.ones(n_b, dtype=np.uint8)
        b_is_chosen = np.tile(np.array([0, 1], dtype=np.uint8), n_dec)
        b_game_id = np.repeat(np.arange(n_dec, dtype=np.int32) % 6, 2)
        d_term = np.zeros(n_b, dtype=np.uint8)
        d_hit_cap = np.zeros(n_b, dtype=np.uint8)
        d_offsets = np.arange(0, n_b + 1, 2, dtype=np.int64)
        d_prev_piece = (np.arange(n_dec, dtype=np.uint8) % 7)
        for i in range(n_b):
            b_rows[i, tp.BOARD_ROWS - 1] = np.uint16(1 << (i % 9))
        h_path = tmp / "synth_harvest.npz"
        np.savez_compressed(
            str(h_path),
            b_rows=b_rows,
            b_lines=b_lines,
            b_level=b_level,
            b_das=b_das,
            b_is_clean=b_is_clean,
            b_is_chosen=b_is_chosen,
            b_game_id=b_game_id,
            d_term=d_term,
            d_hit_cap=d_hit_cap,
            d_offsets=d_offsets,
            d_prev_piece=d_prev_piece,
        )
        bank_p = tmp / "uniform_bank.npz"
        meta = ecm.build_uniform_start_bank(
            h_path, bank_p, num_starts=50, num_buckets=23, seed=42, validate_env=True
        )
        assert meta["num_starts"] == 50
        assert sum(meta["bucket_counts"]) == 50
        assert min(meta["bucket_counts"]) == 2 and max(meta["bucket_counts"]) == 3
        assert meta["validate_immediate_dead"] == 0

        # Multi-shard full-game comparison + strict guards.
        def _write_fg(tag: str, seed: int, shift: float, *, depth: int = 2, seam: str = "/s.pt", dd_p: str = "/d.pt") -> Path:
            rng = np.random.default_rng(seed)
            noise = rng.normal(0.0, 5000.0, size=50)
            p_npz = tmp / f"fg_{tag}_{seed}.npz"
            np.savez_compressed(
                str(p_npz),
                per_game_scores=1200000.0 + shift + noise,
                per_game_full_proxy=1230000.0 + shift + noise,
                per_game_lines=np.full(50, 231, dtype=np.int32),
                per_game_hit_cap=np.ones(50, dtype=bool),
                per_game_topped_out=np.zeros(50, dtype=bool),
            )
            p_json = tmp / f"fg_{tag}_{seed}.json"
            p_json.write_text(
                ecm._dump_strict_json(
                    {
                        "arm_meta": {"ckpt": tag, "delta_das_ckpt": dd_p, "seam_ckpt": seam, "fp16_trunk": True},
                        "eval_cfg": {
                            "input_speed": "das_qt_rt18",
                            "depth": depth,
                            "k1": 0,
                            "ply2_mode": "nnb",
                            "seed": seed,
                            "num_games": 50,
                            "horizon_pieces": 800,
                            "start_level": 18,
                            "fixed_level": False,
                            "base_lines": 0,
                            "max_lines": 230,
                            "rem_horizon": 230,
                            "stationary": False,
                            "start_bank_sha256": "",
                        },
                        "metrics": {
                            "total_tetrises": 2000,
                            "total_lines_cleared": 10000,
                            "total_moves": 25000,
                            "total_low_das_moves": 4000,
                        },
                        "out_npz": str(p_npz),
                    }
                )
            )
            return p_json

        a1 = _write_fg("A", 92200000, 0.0)
        b1 = _write_fg("B", 92200000, 25000.0)
        a2 = _write_fg("A", 92200050, 0.0)
        b2 = _write_fg("B", 92200050, 25000.0)
        res_pool = ecm.compare_full_game_arms([str(a1), str(a2)], [str(b1), str(b2)], stage="N_max")
        assert res_pool["n_total"] == 100
        assert res_pool["verdict_3zone"] == "PROMOTE"
        assert res_pool["arm_a"]["trt_pct"] == 80.0
        assert res_pool["arm_a"]["low_das_pct"] == 16.0
        assert res_pool["both_partners_changed"] is False
        # Strict JSON check even when delta has zero SE (constant shift).
        ecm._dump_strict_json(res_pool)

        # Reject duplicate shard seeds.
        _expect_raises(ValueError, ecm.compare_full_game_arms, [str(a1), str(a1)], [str(b1), str(b1)], stage="N_max")
        # Reject seam mismatch.
        b_noseam = _write_fg("B", 92200000, 0.0, seam="")
        _expect_raises(ValueError, ecm.compare_full_game_arms, [str(a1)], [str(b_noseam)], stage="N1")
        # Reject invalid stage.
        _expect_raises(ValueError, ecm.compare_full_game_arms, [str(a1)], [str(b1)], stage="N2")
        # Reject Tier 2 N1 on 1-ply das_qt_rt18 (must use tier1a).
        a_1p = _write_fg("A", 92000000, 0.0, depth=1)
        b_1p = _write_fg("B", 92000000, -5000.0, depth=1)
        _expect_raises(ValueError, ecm.compare_full_game_arms, [str(a_1p)], [str(b_1p)], stage="N1")
        res_t1a = ecm.compare_full_game_arms([str(a_1p)], [str(b_1p)], stage="tier1a")
        assert res_t1a["verdict_3zone"] == "COLLAPSE_ALARM"
    print("  [ok] test_build_bank_multi_cand_and_pair_full_guards")


def test_tier0_audit_das_fp16_and_exact_burn() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ck_nodas = tmp / "m_nodas.pt"
        ck_das = tmp / "m_scalar1.pt"
        _save_dummy_vfull_ckpt(ck_nodas, seed=11, das_encoding="none")
        _save_dummy_vfull_ckpt(ck_das, seed=22, das_encoding="scalar1")

        # Build synthetic valid dead anchor + synthetic invalid (non-zero) dead anchor.
        dead_ok = tmp / "dead_ok.npz"
        dead_bad = tmp / "dead_bad.npz"
        rows_d = np.full((4, tp.BOARD_ROWS), 0x03FF, dtype=np.uint16)
        np.savez_compressed(
            str(dead_ok),
            b_rows=rows_d,
            b_lines=np.array([10, 50, 140, 200], dtype=np.int32),
            b_level=np.array([18, 18, 19, 25], dtype=np.int32),
            b_das=np.full(4, 16, dtype=np.uint8),
            b_v7=np.zeros((4, 7), dtype=np.float32),
            b_v7_mask=np.ones((4, 7), dtype=np.uint8),
        )
        np.savez_compressed(
            str(dead_bad),
            b_rows=rows_d,
            b_lines=np.array([10, 50, 140, 200], dtype=np.int32),
            b_level=np.array([18, 18, 19, 25], dtype=np.int32),
            b_das=np.full(4, 16, dtype=np.uint8),
            b_v7=np.full((4, 7), 12.0, dtype=np.float32),
            b_v7_mask=np.ones((4, 7), dtype=np.uint8),
        )

        # Build a synthetic val harvest where EVERY candidate clears >= 1 line (1 single + 1 tetris)
        # to verify exact NES-reward line-clear recovery (tetris is NOT misclassified as a burn).
        su = float(tp.score_unit_for_level(18))  # 22800
        n_g = 10
        # 2 candidates per decision: cand 0 = Tetris (4 lines, 1200*(18+1)=22800=1.0 Teq), cand 1 = Single (1 line, 40*19=760)
        b_rows = np.zeros((n_g * 2, tp.BOARD_ROWS), dtype=np.uint16)
        b_lines = np.tile(np.array([14, 11], dtype=np.int16), n_g)  # parent_l = 10
        b_level = np.full(n_g * 2, 18, dtype=np.uint8)
        b_das = np.full(n_g * 2, 16, dtype=np.uint8)
        b_gid = np.repeat(np.arange(n_g, dtype=np.int32), 2)
        d_imm = np.tile(np.array([22800.0 / su, 760.0 / su], dtype=np.float32), n_g)
        d_q2 = np.tile(np.array([30.0, 29.0], dtype=np.float32), n_g)
        val_p = tmp / "val_all_clear.npz"
        np.savez_compressed(
            str(val_p),
            d_offsets=np.arange(0, n_g * 2 + 1, 2, dtype=np.int64),
            d_game_id=np.arange(n_g, dtype=np.int32),
            b_game_id=b_gid,
            b_is_clean=np.ones(n_g * 2, dtype=np.uint8),
            b_mc_valid=np.ones(n_g * 2, dtype=np.uint8),
            d_prev_piece=np.zeros(n_g, dtype=np.uint8),
            b_rows=b_rows,
            b_lines=b_lines,
            b_level=b_level,
            b_das=b_das,
            d_imm_teq=d_imm,
            d_term=np.zeros(n_g * 2, dtype=np.uint8),
            d_hit_cap=np.zeros(n_g * 2, dtype=np.uint8),
            d_seam_payout=np.zeros(n_g * 2, dtype=np.float32),
            d_q2=d_q2,
        )

        # Missing file raises FileNotFoundError (no silent skip).
        _expect_raises(
            FileNotFoundError,
            ecm.run_tier0_audit,
            str(ck_nodas),
            dead_anchor_npz=str(tmp / "nonexistent.npz"),
            val_harvest_npz="",
            device_str="cpu",
        )
        # Non-zero dead anchor targets raise ValueError.
        _expect_raises(
            ValueError,
            ecm.run_tier0_audit,
            str(ck_nodas),
            dead_anchor_npz=str(dead_bad),
            val_harvest_npz="",
            device_str="cpu",
        )

        # Native DAS model + exact burn check (ref chooses Tetris -> burn_ref_pct MUST be 0.0!).
        res_das = ecm.run_tier0_audit(
            str(ck_das),
            dead_anchor_npz=str(dead_ok),
            val_harvest_npz=str(val_p),
            device_str="cpu",
            fp16_trunk=False,
        )
        assert res_das["val_audit"]["buckets"]["all"]["burn_ref_pct"] == 0.0
        assert res_das["dead_anchor_audit"]["num_heads"] == 28

        # MPS fp16_trunk check when MPS is available.
        if torch.backends.mps.is_available():
            res_mps = ecm.run_tier0_audit(
                str(ck_nodas),
                dead_anchor_npz=str(dead_ok),
                val_harvest_npz=str(val_p),
                device_str="mps",
                fp16_trunk=True,
            )
            assert res_mps["arm_meta"]["fp16_trunk"] is True
            assert res_mps["horizon_audit"]["hl_std_L0"] >= 0.0
    print("  [ok] test_tier0_audit_das_fp16_and_exact_burn")


def main() -> int:
    test_crn_micro_seam_identity_antisymmetry_and_immediate_dead()
    test_build_bank_multi_cand_and_pair_full_guards()
    test_tier0_audit_das_fp16_and_exact_burn()
    print("test_eval_crn_micro PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
