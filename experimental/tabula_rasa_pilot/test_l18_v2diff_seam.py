#!/usr/bin/env python3
"""Unit tests for Phase 5 seam-aware 2-ply search, 7-head harvesting, V2_diff distillation,
multi-line Level 18 OOD gating, and inspector checkpoint loading.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_warmstart as bw  # noqa: E402
import build_l18_ood_pool as ood_pool  # noqa: E402
import deep_search as ds  # noqa: E402
import distill_2ply as d2  # noqa: E402
import harvest_2ply_7head as h2  # noqa: E402
import inspector_server as insp  # noqa: E402
import run_multi_arm as rma  # noqa: E402
import train_pilot as tp  # noqa: E402


def _make_tiny_seam_ckpt(tmp_dir: Path, base_lines: int = 0) -> Path:
    """Creates a real small progressive L19->29 checkpoint with known non-zero predictions."""
    seam_path = tmp_dir / f"tiny_seam_bl{base_lines}.pt"
    seam_model = tp.build_tabula_rasa_model(
        "s", 100, 160, start_level=19, fixed_level=False, base_lines=base_lines, value_mode="next_piece"
    )
    # Bias head logits toward bin 100 (~18 Teq) so seam payouts are cleanly non-zero and distinct.
    with torch.no_grad():
        seam_model.head.base_logits.weight.zero_()
        seam_model.head.base_logits.bias.fill_(-5.0)
        seam_model.head.base_logits.bias[100] = 5.0
        seam_model.head.delta_logits.weight.zero_()
        seam_model.head.delta_logits.bias.zero_()
    sd = {k: v.detach().cpu() for k, v in seam_model.state_dict().items()}
    tp.atomic_torch_save(
        {
            "model_size": "s",
            "max_lines": 100,
            "num_bins": 160,
            "start_level": 19,
            "fixed_level": False,
            "base_lines": base_lines,
            "value_mode": "next_piece",
            "v_min": float(seam_model.head.v_min),
            "v_max": float(seam_model.head.v_max),
            "opt_steps": 1,
            "state_dict": sd,
            "ema_state_dict": sd,
        },
        seam_path,
    )
    return seam_path


def test_deep_search_seam_1ply_2ply_3ply():
    """Verifies exact seam payout injection across 1ply, 2ply_k5, 2ply_full, and 3ply."""
    device = torch.device("cpu")
    lib = ds.bind_deep_search_lib(tp.load_env_lib())
    fe = tp.BoardFeatureExtractor().to(device)
    score_unit = tp.score_unit_for_level(18)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        max_lines = 4
        seam_path = _make_tiny_seam_ckpt(td_p, base_lines=0)
        seam_eval = tp.SeamPayoutEvaluator(seam_path, fe, device, max_batch=256, use_bf16=False)
        seam_max_teq = seam_eval.seam_max_teq_in_units(score_unit)

        model = tp.build_tabula_rasa_model(
            "s", max_lines, 64, start_level=18, fixed_level=False, base_lines=0,
            value_mode="next_piece", seam_max_teq=seam_max_teq,
        ).to(device)
        model.eval()

        # Construct a board at line 3 (max_lines=4) with a 9-wide bottom row so any line-clearing
        # move crosses the cap (hit_line_cap == 1) while non-clearing moves stay at line 3 (term == 0).
        b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        b[19] = np.uint16(0x1FF)  # col 0 open; an I or J/L/S/T/O/Z placement can clear or avoid
        rows_init = np.repeat(b[None, :], 7, axis=0)
        lines_init = np.full(7, 3, dtype=np.int32)
        level_init = np.full(7, 18, dtype=np.int32)
        prev_init = np.arange(7, dtype=np.uint8)

        with tp.CppBatchEnv(
            lib, 7, max_lines, 50, seed_frac=0.0, seed=42, start_level=18, fixed_level=False, base_lines=0
        ) as env:
            n_imm = env.reset_from_boards(42, rows_init, lines_init, level_init, prev_init)
            assert n_imm == 0
            total = env.expand()
            assert total > 0
            cap_mask = (env.terminal[:total] == 1) & (env.hit_line_cap[:total] == 1)
            nt_mask = env.terminal[:total] == 0
            assert np.any(cap_mask), "Test setup must produce non-vacuous cap-crossing moves"
            assert np.any(nt_mask), "Test setup must produce non-vacuous non-terminal moves"

            # 1-ply parity vs train_pilot.compute_candidate_q_values
            q_tp, _ = tp.compute_candidate_q_values(
                env, total, model, fe, max_lines, device, 256, False,
                score_unit=score_unit, value_mode="next_piece", seam_eval=seam_eval, rem_horizon=230,
            )
            q_ds = ds.eval_candidates_q_dedup(
                lib, model, fe,
                env.rows[:total], env.piece[:total], env.lines[:total], env.level[:total],
                env.reward[:total], env.terminal[:total], env.hit_line_cap[:total],
                max_lines=max_lines, score_unit=score_unit, device=device, max_batch=256,
                use_bf16=False, value_mode="next_piece", dedup=True,
                seam_eval=seam_eval, rem_horizon=230,
            )
            assert np.max(np.abs(q_tp - q_ds)) < 1e-4, f"1ply seam mismatch: {np.max(np.abs(q_tp - q_ds))}"

            # Confirm seam payout actually lifted cap-crossing moves well above immediate reward!
            r_teq = env.reward[:total] / np.float32(score_unit)
            assert float((q_ds[cap_mask] - r_teq[cap_mask]).min()) > 10.0

            # 2ply_full (depth=2, k1=0) vs 2ply_k5 (depth=2, k1=5) vs no-seam 2ply_full
            q2_full_seam = ds.compute_deep_search_q_values(
                lib, env, total, model, fe, ds.DeepSearchConfig("2f", depth=2, k1=0),
                max_lines=max_lines, start_level=18, fixed_level=False, score_unit=score_unit,
                device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
                seam_eval=seam_eval, rem_horizon=230,
            )
            q2_full_noseam = ds.compute_deep_search_q_values(
                lib, env, total, model, fe, ds.DeepSearchConfig("2f", depth=2, k1=0),
                max_lines=max_lines, start_level=18, fixed_level=False, score_unit=score_unit,
                device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
                seam_eval=None, rem_horizon=230,
            )
            # Ply-1 cap-crossing moves must match q_ds exactly in 2ply_full
            assert np.max(np.abs(q2_full_seam[cap_mask] - q_ds[cap_mask])) < 1e-4
            # Non-terminal ply-1 moves at line 3 can cross line 4 on ply 2 -> seam lifts ply-2 leaves too!
            assert float((q2_full_seam[nt_mask] - q2_full_noseam[nt_mask]).max()) > 5.0

            # 2ply_k5 must match 2ply_full_seam on all unmasked entries
            q2_k5 = ds.compute_deep_search_q_values(
                lib, env, total, model, fe, ds.DeepSearchConfig("2k5", depth=2, k1=5),
                max_lines=max_lines, start_level=18, fixed_level=False, score_unit=score_unit,
                device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
                seam_eval=seam_eval, rem_horizon=230,
            )
            unmasked_k5 = q2_k5 > -1e8
            assert np.any(unmasked_k5)
            assert np.max(np.abs(q2_k5[unmasked_k5] - q2_full_seam[unmasked_k5])) < 1e-4

            # 3ply (both pruned k2=2 and unpruned non-leaf k2=0) must lift Q well above no-seam 3ply
            for cfg3 in (
                ds.DeepSearchConfig("3s", depth=3, k1=4, k1_deep=2, k2=2),
                ds.DeepSearchConfig("3u", depth=3, k1=3, k1_deep=2, k2=0),
            ):
                q3_seam = ds.compute_deep_search_q_values(
                    lib, env, total, model, fe, cfg3,
                    max_lines=max_lines, start_level=18, fixed_level=False, score_unit=score_unit,
                    device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
                    seam_eval=seam_eval, rem_horizon=230,
                )
                q3_noseam = ds.compute_deep_search_q_values(
                    lib, env, total, model, fe, cfg3,
                    max_lines=max_lines, start_level=18, fixed_level=False, score_unit=score_unit,
                    device=device, max_batch=256, use_bf16=False, value_mode="next_piece",
                    seam_eval=None, rem_horizon=230,
                )
                u3 = (q3_seam > -1e8) & (q3_noseam > -1e8)
                assert np.any(u3)
                assert float((q3_seam[u3] - q3_noseam[u3]).max()) > 5.0

        # run_deep_eval with seam_eval starting 1 line below cap reports full proxy > score
        ev = ds.run_deep_eval(
            lib, model, fe, ds.DeepSearchConfig("2k5", depth=2, k1=5),
            num_games=4, seed=101, max_lines=max_lines, eval_max_pieces=80,
            start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece",
            device=device, max_batch=256, use_bf16=False, progress_interval_sec=0.0,
            init_boards=(rows_init[:4], lines_init[:4], level_init[:4], prev_init[:4]),
            seam_eval=seam_eval, rem_horizon=230,
        )
        assert ev["surv_pct"] > 0.0
        assert ev["mean_full_proxy"] > ev["mean_score"] + 100000.0
        assert ev["mean_seam_pts_cond"] > 100000.0


def test_harvest_distill_inspector_seam_end_to_end():
    """Verifies seam harvest -> d_seam_payout -> V2_diff masking -> 3-line L18 OOD -> inspector load."""
    device = torch.device("cpu")
    lib = ds.bind_deep_search_lib(tp.load_env_lib())
    fe = tp.BoardFeatureExtractor().to(device)
    score_unit = tp.score_unit_for_level(18)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        max_lines = 4
        seam_path = _make_tiny_seam_ckpt(td_p, base_lines=0)
        seam_eval = tp.SeamPayoutEvaluator(seam_path, fe, device, max_batch=256, use_bf16=False)
        seam_max_teq = seam_eval.seam_max_teq_in_units(score_unit)

        teacher = tp.build_tabula_rasa_model(
            "s", max_lines, 64, start_level=18, fixed_level=False, base_lines=0,
            value_mode="next_piece", seam_max_teq=seam_max_teq,
        ).to(device)
        teacher.eval()

        # 1. Harvest 8 clean + 4 danger games starting from a near-cap pool so games cross cap
        b_pool = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
        b_pool[:, 19] = np.uint16(0x1FF)
        b_pool[:, 18] = np.uint16(0x1FF)
        l_pool = np.full(4, 2, dtype=np.int32)
        p_pool = np.array([0, 1, 2, 3], dtype=np.uint8)
        payload, meta = h2.harvest_2ply_7head(
            lib, teacher, fe,
            clean_games=8, danger_games=4, batch_games=4, k1=4,
            max_lines=max_lines, max_pieces=120,
            start_level=18, fixed_level=False, value_mode="next_piece",
            seed=555, device=device, max_batch=256, use_bf16=False,
            max_parents_chunk=64, base_lines=0,
            seam_eval=seam_eval, rem_horizon=230,
            start_pool_data=(b_pool, l_pool, p_pool), start_pool_frac=1.0,
        )
        assert "d_seam_payout" in payload
        assert "tercile_stats" in meta and len(meta["tercile_stats"]) == 3
        assert meta["rem_horizon"] == 230
        assert abs(meta["seam_max_teq"] - seam_max_teq) < 1e-4
        hit_m = payload["d_hit_cap"] == 1
        assert np.any(hit_m), "Expected at least one cap-crossing candidate in 4-line harvest"
        assert float(payload["d_seam_payout"][hit_m].min()) > 10.0
        assert float(np.max(np.abs(payload["d_seam_payout"][~hit_m]))) == 0.0
        # Clean cap-crossing games must propagate seam payout into MC targets on prior steps
        mc_m = payload["b_mc_valid"] == 1
        assert np.any(mc_m) and float(payload["b_mc_target"][mc_m].max()) > 10.0
        # Exact q2 = imm + seam_payout on cap-crossing candidates
        diff_q2_cap = np.abs(payload["d_q2"][hit_m] - (payload["d_imm_teq"][hit_m] + payload["d_seam_payout"][hit_m]))
        assert float(diff_q2_cap.max()) < 1e-4
        assert meta["clean_stats"]["mean_full_proxy"] > meta["clean_stats"]["mean_score"]

        # 2. Verify build_padded_decisions masks v7_valid_mask ONLY on hit_cap==1 (keeps non-cap & dead-spawn)
        dec_idx = np.arange(int(payload["d_game_id"].shape[0]), dtype=np.int32)
        pack = d2.build_padded_decisions(payload, dec_idx, k_pad=4, has_seam=True)
        valid_slots = pack["valid_mask"] == 1.0
        cap_slots = valid_slots & (pack["seam_payout"] > 0.0)
        non_cap_valid = valid_slots & (pack["seam_payout"] == 0.0)
        assert np.any(cap_slots) and np.any(non_cap_valid)
        assert np.all(pack["v7_valid_mask"][cap_slots] == 0.0)
        assert np.all(pack["v7_valid_mask"][non_cap_valid] == 1.0)

        # Explicitly verify dead-spawn (term=1, hit_cap=0) retains v7_valid_mask==1.0 alongside hit_cap==1
        synth = {
            "d_offsets": np.array([0, 3], dtype=np.int32),
            "d_q2": np.array([18.5, 5.0, -1e-4], dtype=np.float32),
            "d_imm_teq": np.array([0.5, 0.0, 0.0], dtype=np.float32),
            "d_term": np.array([1, 0, 1], dtype=np.uint8),
            "d_hit_cap": np.array([1, 0, 0], dtype=np.uint8),
            "d_seam_payout": np.array([18.0, 0.0, 0.0], dtype=np.float32),
            "d_prev_piece": np.array([0], dtype=np.uint8),
            "d_disagreed": np.array([0], dtype=np.uint8),
        }
        spack = d2.build_padded_decisions(synth, np.array([0], dtype=np.int32), k_pad=4, has_seam=True)
        assert spack["v7_valid_mask"][0].tolist() == [0.0, 1.0, 1.0, 0.0]
        assert spack["valid_mask"][0].tolist() == [1.0, 1.0, 1.0, 0.0]
        assert abs(float(spack["seam_payout"][0, 0]) - 18.0) < 1e-5
        assert abs(float(spack["dead_tie"][0, 2]) - float(tp.DEAD_SPAWN_TIEBREAK)) < 1e-6

        # Missing d_seam_payout with has_seam=True must fail loud
        payload_no_sp = {k: v for k, v in payload.items() if k != "d_seam_payout"}
        try:
            d2.build_padded_decisions(payload_no_sp, dec_idx, k_pad=4, has_seam=True)
            raise AssertionError("Expected KeyError for missing d_seam_payout")
        except KeyError:
            pass

        # 3. Run 1-epoch V2_diff AND 1-epoch V1 distill with seam_eval & rem_horizon=230
        for run_name, diff_w in (("seam_v2diff", 6.0), ("seam_v1", 0.0)):
            out_dir = td_p / run_name
            out_dir.mkdir(parents=True, exist_ok=True)
            args = d2.build_arg_parser().parse_args([
                "--run-name", run_name,
                "--harvest-path", str(td_p / "dummy.npz"),
                "--model-size", "s",
                "--start-level", "18",
                "--no-fixed-level",
                "--base-lines", "0",
                "--max-lines", str(max_lines),
                "--rem-horizon", "230",
                "--seam-ckpt", str(seam_path),
                "--num-bins", "64",
                "--epochs", "1",
                "--batch-size", "16",
                "--k-pad", "4",
                "--diff-weight", str(diff_w),
                "--eval-games", "2",
                "--eval-max-pieces", "60",
                "--eval-seed", "9999",
                "--max-infer-batch", "256",
            ])
            d2.validate_distill_args(args)
            d2.validate_harvest_meta(meta, args, seam_max_teq=seam_max_teq, seam_ckpt_path=seam_eval.ckpt_path)
            summary = d2.train_distill(payload, args, out_dir, device, seam_eval=seam_eval)
            assert summary["completed_epochs"] == 1
            ep1_ood = summary["history"][-1]["ood_by_line"]
            assert "L0" in ep1_ood and f"L{max_lines - 1}" in ep1_ood
            assert "eval_1ply" in summary and len(summary["eval_1ply"]) >= 1
            ev1 = next(iter(summary["eval_1ply"].values()))
            assert "mean_full_proxy" in ev1

            # Verify saved latest.pt metadata and round-trip load + move eval in inspector_server
            latest_pt = out_dir / "latest.pt"
            ck_saved = torch.load(latest_pt, map_location="cpu", weights_only=False)
            assert ck_saved["rem_horizon"] == 230
            assert ck_saved["seam_ckpt"] == str(seam_eval.ckpt_path)
            assert abs(ck_saved["seam_max_teq"] - seam_max_teq) < 1e-4

            lm = insp.load_checkpoint_model("test_l18", "Test L18", "L18", latest_pt, device, fe=fe, max_batch=256)
            assert lm.rem_horizon == 230
            assert lm.seam_eval is not None
            assert lm.seam_eval.ckpt_path == seam_eval.ckpt_path

            # Validate mismatch rejection on rem_horizon, seam_max_teq, seam_ckpt path, and validate_teacher_ckpt
            args_bad_rem = d2.build_arg_parser().parse_args([
                "--run-name", "bad_rem", "--harvest-path", str(td_p / "dummy.npz"),
                "--model-size", "s", "--start-level", "18", "--no-fixed-level",
                "--max-lines", str(max_lines), "--rem-horizon", "100", "--num-bins", "64",
            ])
            for fn in (
                lambda: d2.validate_init_ckpt(ck_saved, args_bad_rem, seam_max_teq=seam_max_teq),
                lambda: d2.validate_harvest_meta(meta, args_bad_rem, seam_max_teq=seam_max_teq, seam_ckpt_path=seam_eval.ckpt_path),
                lambda: d2.validate_harvest_meta(meta, args, seam_max_teq=0.0, seam_ckpt_path=None),
                lambda: d2.validate_harvest_meta(meta, args, seam_max_teq=seam_max_teq, seam_ckpt_path=td_p / "other_seam.pt"),
            ):
                try:
                    fn()
                    raise AssertionError("Expected ValueError on metadata mismatch")
                except ValueError:
                    pass

            h_args_bad = h2.build_arg_parser().parse_args([
                "--teacher-ckpt", str(latest_pt), "--teacher-model-size", "s",
                "--out-path", str(td_p / "out.npz"),
                "--start-level", "18", "--no-fixed-level",
                "--max-lines", str(max_lines), "--rem-horizon", "100", "--num-bins", "64",
            ])
            try:
                h2.validate_teacher_ckpt(ck_saved, h_args_bad, seam_max_teq=seam_max_teq)
                raise AssertionError("Expected ValueError for validate_teacher_ckpt rem_horizon mismatch")
            except ValueError:
                pass

        # Verify inspector_server loads legacy prev_piece checkpoints (without value_mode/seam_ckpt/rem_horizon)
        legacy_m = tp.build_tabula_rasa_model(
            "s", 30, 128, start_level=19, fixed_level=True, base_lines=0, value_mode="prev_piece"
        )
        legacy_sd = {k: v.detach().cpu() for k, v in legacy_m.state_dict().items()}
        legacy_p = td_p / "legacy_prev.pt"
        tp.atomic_torch_save(
            {
                "model_size": "s", "max_lines": 30, "num_bins": 128,
                "start_level": 19, "fixed_level": True,
                "v_min": float(legacy_m.head.v_min), "v_max": float(legacy_m.head.v_max),
                "state_dict": legacy_sd,
            },
            legacy_p,
        )
        lm_leg = insp.load_checkpoint_model("leg", "Legacy", "L", legacy_p, device, fe=fe, max_batch=256)
        assert lm_leg.value_mode == "prev_piece" and lm_leg.seam_eval is None and lm_leg.rem_horizon == 30

        # Verify run_multi_arm.validate_init_ckpt_payload rejects rem_horizon & seam_ckpt mismatch
        rma_args = rma.build_arg_parser().parse_args([
            "--suite-name", "test_rem_chk", "--arms", "warm_c0:0",
            "--model-size", "s", "--value-mode", "next_piece",
            "--start-level", "18", "--no-fixed-level", "--base-lines", "0",
            "--max-lines", str(max_lines), "--rem-horizon", "100", "--num-bins", "64",
        ])
        try:
            rma.validate_init_ckpt_payload(
                "warm_c0", 0, latest_pt, ck_saved, rma_args, seam_max_teq=seam_max_teq
            )
            raise AssertionError("Expected ValueError for run_multi_arm rem_horizon mismatch")
        except ValueError:
            pass
        rma_args_bad_seam = rma.build_arg_parser().parse_args([
            "--suite-name", "test_seam_chk", "--arms", "warm_c0:0",
            "--model-size", "s", "--value-mode", "next_piece",
            "--start-level", "18", "--no-fixed-level", "--base-lines", "0",
            "--max-lines", str(max_lines), "--rem-horizon", "230", "--num-bins", "64",
            "--seam-ckpt", str(td_p / "other_seam.pt"),
        ])
        try:
            rma.validate_init_ckpt_payload(
                "warm_c0", 0, latest_pt, ck_saved, rma_args_bad_seam, seam_max_teq=seam_max_teq
            )
            raise AssertionError("Expected ValueError for run_multi_arm seam_ckpt mismatch")
        except ValueError:
            pass

        # Verify harvest_2ply_7head rejects invalid danger_burst_max_start and seam_ckpt mismatch
        h_bad_burst = h2.build_arg_parser().parse_args([
            "--teacher-ckpt", str(latest_pt), "--teacher-model-size", "s",
            "--out-path", str(td_p / "out.npz"), "--danger-burst-max-start", "5",
            "--no-fixed-level", "--max-lines", str(max_lines), "--num-bins", "64",
        ])
        try:
            h2.validate_harvest_args(h_bad_burst)
            raise AssertionError("Expected ValueError for danger_burst_max_start=5")
        except ValueError:
            pass

        # Verify inspector_server eval_moves_for_model executes on a loaded seam checkpoint
        eng = insp.NnInspectorEngine([("test_l18", "Test L18", "L18", latest_pt)], device, max_batch=256)
        lm = eng.models["test_l18"]
        b_near = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        b_near[19] = np.uint16(0x1FF)
        mv = eng.list_moves(
            b_near, piece=0, lines=3, level=18,
            max_lines=lm.max_lines, fixed_level=lm.fixed_level, base_lines=lm.base_lines,
        )
        q2_insp, q1_insp, used2, used3 = eng.eval_moves_for_model(lm, mv, "2ply_k5")
        assert used2 and (not used3) and np.all(np.isfinite(q1_insp))
        cap_i = mv["hit_cap"] == 1
        assert np.any(cap_i) and float(q1_insp[cap_i].min()) > 10.0


def test_l18_ood_pool_builder():
    """Verifies build_l18_ood_pool synthetic generator, probe disjointness, spawn clearance, and atomic save."""
    forbidden = ood_pool.build_forbidden_probe_bytes()
    assert len(forbidden) >= 200
    seen = set(forbidden)
    rows_l, lines_l, prev_l = ood_pool.generate_synthetic_tall_and_spire_boards(
        80, 40, seed=4242, seen=seen
    )
    assert len(rows_l) == 120
    rows = np.stack(rows_l, axis=0).astype(np.uint16)
    lines = np.asarray(lines_l, dtype=np.int32)
    prev = np.asarray(prev_l, dtype=np.uint8)
    assert bool(np.all(rows[:, 0:2] == 0))
    assert int(rows.max()) < 0x3FF
    assert int(lines.min()) >= 0 and int(lines.max()) < 130
    for i in range(rows.shape[0]):
        assert rows[i].tobytes() not in forbidden
    # Verify narrow center H=17..18 spawn-blocking spire coverage across low lines
    bits = ((rows[:, :, None] >> np.arange(9, -1, -1, dtype=np.uint16)[None, None, :]) & 1).astype(np.uint8)
    col_h = np.where(bits.any(axis=1), 20 - bits.argmax(axis=1), 0)
    narrow_ctr = (col_h[:, 4:6].max(axis=1) >= 17) & (np.maximum(col_h[:, 2], col_h[:, 7]) <= 10)
    assert int(narrow_ctr.sum()) >= 12, f"Expected >=12 narrow center H17-18 spires, got {int(narrow_ctr.sum())}"
    assert int((narrow_ctr & (lines <= 30)).sum()) >= 3
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "pool.npz"
        ood_pool.save_pool_atomic(out_p, rows, lines, prev, {"total_boards": 120})
        vr, vl, vp = tp.load_and_validate_start_pool(out_p, max_lines=130)
        assert vr.shape == (120, tp.BOARD_ROWS) and vl.shape == (120,) and vp.shape == (120,)


def test_ood_probes_rem_horizon():
    """Verifies bootstrap_warmstart.evaluate_ood_probes accepts and propagates rem_horizon."""
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    torch.manual_seed(123)
    model = tp.build_tabula_rasa_model(
        "s", 130, 64, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
    ).to(device)
    with torch.no_grad():
        model.head.base_logits.weight.normal_(0.0, 1.0)
    model.eval()
    p1 = bw.evaluate_ood_probes(
        model, fe, max_lines=130, start_level=18, device=device, max_batch=64,
        use_bf16=False, value_mode="next_piece", target_well=0, probe_line=60,
        fixed_level=False, base_lines=0, rem_horizon=230,
    )
    p2 = bw.evaluate_ood_probes(
        model, fe, max_lines=130, start_level=18, device=device, max_batch=64,
        use_bf16=False, value_mode="next_piece", target_well=0, probe_line=60,
        fixed_level=False, base_lines=0, rem_horizon=130,
    )
    # Different rem_horizon changes the normalized remaining-lines input feature -> distinct predictions
    assert p1["empty"] != p2["empty"] or p1["clean_H6"] != p2["clean_H6"]


def test_organic_bursts_and_retrace_shielding():
    """Verifies OrganicBurstTracker styles, Retrace burst trace-cut skipping, and CLI validation."""
    device = torch.device("cpu")
    fe = tp.BoardFeatureExtractor().to(device)
    torch.manual_seed(99)
    ema = tp.build_tabula_rasa_model(
        "s", 130, 64, start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece"
    ).to(device)
    with torch.no_grad():
        # Force a known non-zero value prediction so we can verify burst shielding vs post-burst 0.0
        ema.head.base_logits.weight.zero_()
        ema.head.delta_logits.weight.zero_()
        p_hi = ema.head.target_probs(torch.tensor([10.0])).squeeze(0).clamp(min=1e-6)
        ema.head.base_logits.bias.copy_(torch.log(p_hi))
    ema.eval()

    # Build a synthetic 7-step topped-out episode:
    # steps 0..1: clean pre-burst (regret=0)
    # steps 2..3: forced burst moves (regret=BURST_REGRET_SENTINEL)
    # steps 4..6: post-burst normal play ending in top-out at step 6 (target=0.0)
    t_len = 7
    rows = np.zeros((t_len, tp.BOARD_ROWS), dtype=np.uint16)
    for t in range(t_len):
        rows[t, 19] = np.uint16(1 << t)  # distinct board per step for identification
    piece = np.array([0, 1, 2, 3, 4, 5, 6], dtype=np.uint8)
    lines = np.zeros(t_len, dtype=np.int32)
    level = np.full(t_len, 18, dtype=np.int32)
    reward = np.zeros(t_len, dtype=np.float32)
    terminal = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.uint8)
    regret = np.array([0.0, 0.0, tp.BURST_REGRET_SENTINEL, tp.BURST_REGRET_SENTINEL, 0.0, 0.0, 0.0], dtype=np.float32)

    pq = tp.PendingEpisodeQueue()
    pq.push(rows, piece, lines, level, reward, terminal, regret, hit_line_cap=False, topped_out=True, next_piece_last=0)
    replay = tp.ReplayBuffer(64)
    added = pq.flush_to_replay(
        ema, fe, replay, max_lines=130, td_lambda=0.92, regret_scale=0.25,
        device=device, max_batch=64, use_bf16=False, value_mode="next_piece", rem_horizon=230,
    )
    # Steps 1 (before burst move 2) and 2 (before burst move 3) MUST be skipped;
    # steps 0 (clean pre-burst), 3 (final burst board!), 4, 5, 6 (post-burst -> top-out 0.0) MUST be kept!
    assert added == 5, f"Expected 5 kept steps (0, 3, 4, 5, 6), got {added}"
    kept_masks = [int(replay.rows[i, 19]) for i in range(added)]
    assert kept_masks == [1 << 0, 1 << 3, 1 << 4, 1 << 5, 1 << 6], f"Unexpected kept steps: {kept_masks}"
    # Step 0 (clean pre-burst) must stay shielded at exact ~10.0 (NOT dragged toward 0.0!)
    assert abs(float(replay.target[0]) - 10.0) < 0.05, f"Pre-burst clean step 0 was contaminated: {replay.target[0]}"
    # Step 3 (final burst board, 3 steps before top-out): exact TD(0.92) = 0.08*10 + 0.92*(0.08*10) = 1.536
    assert abs(float(replay.target[1]) - 1.536) < 0.05, f"Final burst board step 3 target mismatch: {replay.target[1]}"
    assert abs(float(replay.target[4])) < 1e-5, f"Terminal step 6 target not 0.0: {replay.target[4]}"

    # Verify prev_piece mode parity for burst trace-cut skipping
    pq_pp = tp.PendingEpisodeQueue()
    pq_pp.push(rows, piece, lines, level, reward, terminal, regret, hit_line_cap=False, topped_out=True, next_piece_last=0)
    rep_pp = tp.ReplayBuffer(64)
    added_pp = pq_pp.flush_to_replay(
        ema, fe, rep_pp, max_lines=130, td_lambda=0.92, regret_scale=0.25,
        device=device, max_batch=64, use_bf16=False, value_mode="prev_piece", rem_horizon=230,
    )
    assert added_pp == 5 and [int(rep_pp.rows[i, 19]) for i in range(added_pp)] == [1 << 0, 1 << 3, 1 << 4, 1 << 5, 1 << 6]
    assert abs(float(rep_pp.target[0]) - 10.0) < 0.05
    assert abs(float(rep_pp.target[4])) < 1e-5

    # Verify burst-dies-mid-burst keeps final dead board (0.0) & pre-burst step 0, skipping intermediate burst steps
    reg_mid = np.array([0.0, 0.0, tp.BURST_REGRET_SENTINEL, tp.BURST_REGRET_SENTINEL], dtype=np.float32)
    pq_mid = tp.PendingEpisodeQueue()
    pq_mid.push(rows[:4], piece[:4], lines[:4], level[:4], reward[:4], np.array([0, 0, 0, 1], dtype=np.uint8), reg_mid, hit_line_cap=False, topped_out=True, next_piece_last=0)
    rep_mid = tp.ReplayBuffer(64)
    added_mid = pq_mid.flush_to_replay(
        ema, fe, rep_mid, max_lines=130, td_lambda=0.92, regret_scale=0.25,
        device=device, max_batch=64, use_bf16=False, value_mode="next_piece", rem_horizon=230,
    )
    assert added_mid == 2 and [int(rep_mid.rows[i, 19]) for i in range(added_mid)] == [1 << 0, 1 << 3]
    assert abs(float(rep_mid.target[0]) - 10.0) < 0.05 and abs(float(rep_mid.target[1])) < 1e-5

    # Verify OrganicBurstTracker executes all 3 styles, target_h early-stop, and all-terminal guard
    lib = tp.load_env_lib()
    with tp.CppBatchEnv(lib, 12, 130, 100, seed_frac=0.0, seed=77, start_level=18, fixed_level=False) as env:
        bt = rma.OrganicBurstTracker(
            12, 130, 100, burst_game_frac=1.0, burst_max_start=10,
            clean_frac=0.50, height_frac=0.25, rng=np.random.default_rng(123),
        )
        bt.start[:] = 0
        bt.end[:] = 5
        bt.style[:4] = 0
        bt.style[4:8] = 1
        bt.style[8:] = 2
        bt.target_h[:] = 18
        bt.target_h[0] = 1  # triggers immediate early-stop (max_h >= 1 on first piece)
        total = env.expand()
        chosen = np.zeros(12, dtype=np.int32)
        reg = np.zeros(12, dtype=np.float32)
        n_ovr = bt.apply_overrides(env, np.zeros(12, dtype=np.int32), chosen, reg)
        assert n_ovr == 12
        assert bool(np.all(reg == tp.BURST_REGRET_SENTINEL))
        assert int(bt.end[0]) == 1, f"Expected target_h early-stop end=1, got {bt.end[0]}"
        for g in range(12):
            cnt = int(env.offsets[g + 1] - env.offsets[g])
            assert 0 <= int(chosen[g]) < cnt

        # Verify all-terminal pool.size == 0 guard does NOT stamp BURST_REGRET_SENTINEL
        env.terminal[: int(env.offsets[1])] = 1
        bt.start[0] = 0
        bt.end[0] = 5
        reg_guard = np.zeros(12, dtype=np.float32)
        bt.apply_overrides(env, np.zeros(12, dtype=np.int32), chosen, reg_guard)
        assert float(reg_guard[0]) == 0.0 and int(bt.end[0]) == 0

    # Verify ArmRunner dead_cand_max_per_tick injection (excludes chosen, respects cap, target=0.0)
    with tempfile.TemporaryDirectory() as td:
        a_dc = rma.build_arg_parser().parse_args([
            "--suite-name", "dc_unit", "--arms", "a:0", "--model-size", "s", "--value-mode", "next_piece",
            "--start-level", "18", "--no-fixed-level", "--max-lines", "130", "--rem-horizon", "230",
            "--num-bins", "64", "--num-games", "4", "--scaffold-opt-steps", "0", "--max-opt-steps", "10",
            "--batch-size", "4", "--min-replay", "4", "--replay-capacity", "128",
            "--dead-cand-max-per-tick", "3",
        ])
        runner = rma.ArmRunner("a", 0, 0, a_dc, lib, fe, device, Path(td))
        try:
            # Seed replay with 1 dummy board so replay.size > 0 activates dead-cand injection
            runner.replay.add_batch(
                np.zeros((1, tp.BOARD_ROWS), dtype=np.uint16), np.zeros(1, dtype=np.uint8),
                np.zeros(1, dtype=np.int32), np.full(1, 18, dtype=np.int32), np.array([5.0], dtype=np.float32),
            )
            # Construct a near-full board (rows 2..19 filled, spawn rows 0..1 clear) so placements near center hit terminal=1
            b_high = np.zeros((4, tp.BOARD_ROWS), dtype=np.uint16)
            b_high[:, 2:20] = np.uint16(0x1FF)
            runner.env.reset_from_boards(999, b_high, np.zeros(4, dtype=np.int32), np.full(4, 18, dtype=np.int32), np.zeros(4, dtype=np.uint8))
            runner.step_tick(opt_cap=10)
            assert runner.dead_cand_added > 0 and runner.dead_cand_added <= 3
            # All injected dead candidates have target == 0.0
            n_inj = runner.dead_cand_added
            assert np.all(runner.replay.target[1 : 1 + n_inj] == 0.0)
            assert runner.sp_transitions == 0 or runner.train_budget == 0.0  # dead cands don't inflate budget alone
        finally:
            runner.close()

    # Verify CLI validation rejects invalid burst/dead-cand args
    rma_req = ["--model-size", "s", "--value-mode", "next_piece", "--fixed-level", "--max-lines", "30", "--num-bins", "64"]
    for bad_args in (
        rma_req + ["--suite-name", "tb1", "--arms", "a:0", "--burst-game-frac", "0.1", "--regret-scale", "0.0"],
        rma_req + ["--suite-name", "tb2", "--arms", "a:0", "--burst-clean-frac", "0.8", "--burst-height-frac", "0.4"],
        rma_req + ["--suite-name", "tb3", "--arms", "a:0", "--burst-max-start", "5"],
        rma_req + ["--suite-name", "tb4", "--arms", "a:0", "--dead-cand-max-per-tick", "-1"],
        rma_req + ["--suite-name", "tb5", "--arms", "a:0", "--burst-game-frac", "0.1", "--scaffold-opt-steps", "100", "--max-opt-steps", "100"],
        rma_req + ["--suite-name", "tb6", "--arms", "a:0", "--burst-early-frac", "1.5"],
    ):
        a = rma.build_arg_parser().parse_args(bad_args)
        try:
            rma.validate_multi_args(a)
            raise AssertionError(f"Expected ValueError for {bad_args}")
        except ValueError:
            pass


if __name__ == "__main__":
    test_ood_probes_rem_horizon()
    test_l18_ood_pool_builder()
    test_organic_bursts_and_retrace_shielding()
    test_deep_search_seam_1ply_2ply_3ply()
    test_harvest_distill_inspector_seam_end_to_end()
    print("test_l18_v2diff_seam PASSED")
