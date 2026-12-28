#!/usr/bin/env python3
"""Unit tests for Phase 4B DAS+QT support in inspector_moves_lib.cpp & inspector_server.py."""

from __future__ import annotations

import ctypes
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import inspector_server as insp  # noqa: E402
import train_pilot as tp  # noqa: E402


def _make_synthetic_ckpt(
    path: Path,
    *,
    input_speed: str,
    model_size: str = "rc_s",
    start_level: int = 29,
    stationary: bool = True,
) -> None:
    use_das = input_speed == "das_qt"
    max_lines = 0 if stationary else 100
    hl_v_min = -1.5 if stationary else None
    hl_v_max = 10.0 if stationary else None
    torch.manual_seed(1234 if use_das else 5678)
    model = tp.build_tabula_rasa_model(
        model_size,
        max_lines,
        128,
        start_level=start_level,
        fixed_level=True,
        value_mode="next_piece",
        stationary=stationary,
        hl_v_min=hl_v_min,
        hl_v_max=hl_v_max,
        use_das_globals=use_das,
    )
    # Give glob_proj non-zero weights so DAS changes produce distinct value predictions
    with torch.no_grad():
        model.glob_proj[0].weight.normal_(mean=0.0, std=0.25)
        model.head.base_logits.weight.normal_(mean=0.0, std=0.25)
    payload = {
        "model_size": model_size,
        "max_lines": max_lines,
        "num_bins": 128,
        "start_level": start_level,
        "fixed_level": True,
        "base_lines": 0,
        "input_speed": input_speed,
        "use_das_globals": use_das,
        "global_dim": tp.DAS_GLOBAL_DIM if use_das else tp.BASE_GLOBAL_DIM,
        "stationary": stationary,
        "value_mode": "next_piece",
        "target_well": -1,
        "score_unit": tp.score_unit_for_level(start_level),
        "opt_steps": 100,
        "v_min": float(model.head.v_min),
        "v_max": float(model.head.v_max),
        "ema_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, path)


def test_inspector_moves_das_parity_and_validation() -> None:
    moves_lib = insp.load_moves_lib()
    env_lib = tp.load_env_lib()

    # Build a height-4 c2-well board where QT/WC/DAS cliffs are active on Level 29
    rows = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
    well_mask = np.uint16(0x3FF ^ (1 << (9 - 2)))
    rows[16:20] = well_mask

    # Legacy nn_insp_list_moves_ex2 must reject DasQt code (3)
    cap = tp.MAX_PLACEMENTS
    rot = np.empty(cap, dtype=np.uint8)
    x = np.empty(cap, dtype=np.int8)
    y = np.empty(cap, dtype=np.int8)
    tuck = np.empty(cap, dtype=np.uint8)
    cells = np.empty((cap, 4, 2), dtype=np.int8)
    after_rows = np.empty((cap, tp.BOARD_ROWS), dtype=np.uint16)
    lc = np.empty(cap, dtype=np.uint8)
    nl = np.empty(cap, dtype=np.int32)
    nlv = np.empty(cap, dtype=np.int32)
    rew = np.empty(cap, dtype=np.float32)
    mh = np.empty(cap, dtype=np.uint8)
    hol = np.empty(cap, dtype=np.uint8)
    term = np.empty(cap, dtype=np.uint8)
    hit = np.empty(cap, dtype=np.uint8)
    das_out = np.empty(cap, dtype=np.uint8)
    flags_out = np.empty(cap, dtype=np.uint8)

    rc_bad = int(
        moves_lib.nn_insp_list_moves_ex2(
            rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            0, 0, 29, 0, 1, 0, tp.INPUT_SPEED_TO_CODE["das_qt"], 0, cap,
            rot.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            tuck.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            after_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            lc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            nl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            nlv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            hol.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            term.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
    )
    assert rc_bad == -1, f"Expected -1 for DasQt in legacy nn_insp_list_moves_ex2, got {rc_bad}"

    # Invalid start_das (-1, 17) must fail cleanly
    for bad_das in (-1, 17):
        rc_d = int(
            moves_lib.nn_insp_list_moves_das(
                rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                0, 0, 29, 0, 1, 0, bad_das, 0, cap,
                rot.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                y.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                tuck.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                after_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                lc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                nl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                nlv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                mh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                hol.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                term.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                das_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                flags_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
        )
        assert rc_d == -1, f"Expected -1 for bad_das={bad_das}, got {rc_d}"

    # Bit-exact parity against selfplay_env's tr_expand_boards_all7_das across das=0, 10, 16
    import deep_search as ds

    ds.bind_deep_search_lib(env_lib)
    for start_das in (0, 10, 16):
        slot_off, c_rows, c_piece, c_lines, c_level, c_rew, c_term, c_hit, c_das = (
            ds._expand_boards_all7_das_np(
                env_lib,
                rows[None, :],
                np.array([0], dtype=np.int32),
                np.array([29], dtype=np.int32),
                np.array([start_das], dtype=np.uint8),
                max_lines=0,
                start_level=29,
                fixed_level=True,
                input_speed="das_qt",
                stationary=True,
            )
        )
        for p in range(tp.NUM_PIECES):
            n = int(
                moves_lib.nn_insp_list_moves_das(
                    rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    p, 0, 29, 0, 1, 0, start_das, 0, cap,
                    rot.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    x.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    y.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    tuck.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    after_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    lc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    nl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    nlv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    mh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    hol.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    term.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    das_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    flags_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                )
            )
            st, en = int(slot_off[p]), int(slot_off[p + 1])
            assert n == (en - st), f"das={start_das} p={p}: count {n} != {en - st}"
            assert np.array_equal(after_rows[:n], c_rows[st:en])
            assert np.array_equal(das_out[:n], c_das[st:en])
            assert np.array_equal(term[:n], c_term[st:en])
            assert np.array_equal(hit[:n], c_hit[st:en])
            assert np.allclose(rew[:n], c_rew[st:en], atol=1e-6)


def test_inspector_engine_das_qt_endpoints() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        p_das = tmp / "das_rc_s.pt"
        p_12 = tmp / "hz12_rc_s.pt"
        _make_synthetic_ckpt(p_das, input_speed="das_qt", model_size="rc_s", start_level=29, stationary=True)
        _make_synthetic_ckpt(p_12, input_speed="12hz", model_size="rc_s", start_level=29, stationary=True)

        engine = insp.NnInspectorEngine(
            [
                ("das_a", "L29 DAS+QT A", "DAS A", p_das),
                ("hz12_b", "L29 12Hz B", "12Hz B", p_12),
            ],
            device=torch.device("cpu"),
            max_batch=256,
        )

        # /ping metadata
        ping = engine.handle_ping()
        assert ping["nnOnly"] is True
        m_das = next(m for m in ping["models"] if m["id"] == "das_a")
        m_12 = next(m for m in ping["models"] if m["id"] == "hz12_b")
        assert m_das["isDasQt"] is True and m_das["useDasGlobals"] is True and m_das["inputSpeed"] == "das_qt"
        assert m_12["isDasQt"] is False and m_12["useDasGlobals"] is False and m_12["inputSpeed"] == "12hz"

        # /state-info responds to das=0 vs das=16
        si16 = engine.handle_state_info(
            {"board": "empty", "piece": "0", "lines": "0", "level": "29", "das": "16", "model": "das_a"}
        )
        si0 = engine.handle_state_info(
            {"board": "empty", "piece": "0", "lines": "0", "level": "29", "das": "0", "model": "das_a"}
        )
        assert si16["isDasQt"] is True and si16["das"] == 16
        assert si0["isDasQt"] is True and si0["das"] == 0
        assert not np.allclose(si16["nnValues"], si0["nnValues"]), "DAS global had no effect on /state-info"

        # /moves in 1ply + 2ply_k5 with cross-speed compare (das_qt vs 12hz)
        rows = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        rows[16:20] = np.uint16(0x3FF ^ (1 << (9 - 2)))
        b200 = insp.format_board_200(rows)
        mv1 = engine.handle_moves(
            {
                "board": b200, "piece": "0", "lines": "0", "level": "29", "das": "16",
                "searchMode": "1ply", "model": "das_a", "compareModel": "hz12_b",
            }
        )
        assert mv1["isDasQt"] is True and mv1["das"] == 16 and len(mv1["moves"]) > 0
        # Every DAS+QT move must expose afterDas, moveFlags, isQuicktap, isWallCharge
        has_qt = False
        has_wc = False
        for m in mv1["moves"]:
            assert 0 <= int(m["afterDas"]) <= 16
            assert isinstance(m["isQuicktap"], bool)
            assert isinstance(m["isWallCharge"], bool)
            if m["isQuicktap"]:
                has_qt = True
            if m["isWallCharge"]:
                has_wc = True
        assert has_qt, "Expected at least one QuickTap move on H4 board at L29 das=16"
        assert has_wc, "Expected at least one Wall-Charge move on H4 board at L29 das=16"

        # Verify 2ply_k5 and 3ply_sel_k2 work cleanly in das_qt mode
        mv2 = engine.handle_moves(
            {
                "board": b200, "piece": "0", "lines": "0", "level": "29", "das": "16",
                "searchMode": "2ply_k5", "model": "das_a",
            }
        )
        assert mv2["usedPly2"] is True and mv2["usedPly3"] is False
        assert any(m["searchQ"] is not None for m in mv2["moves"])

        mv3 = engine.handle_moves(
            {
                "board": b200, "piece": "0", "lines": "0", "level": "29", "das": "16",
                "searchMode": "3ply_sel_k2", "model": "das_a",
            }
        )
        assert mv3["usedPly2"] is True and mv3["usedPly3"] is True
        assert any(m["searchQ"] is not None for m in mv3["moves"])

        # Verify /step-disagreement tracks das across steps (both a-vs-b and 1ply-vs-2ply)
        for d_mode in ("a-vs-b", "1ply-vs-2ply"):
            sd = engine.handle_step_disagreement(
                {
                    "board": "empty", "piece": "0", "lines": "0", "level": "29", "das": "16",
                    "mode": d_mode, "searchMode": "1ply", "model": "das_a", "compareModel": "hz12_b",
                    "seed": "91000000",
                }
            )
            assert "das" in sd and 0 <= int(sd["das"]) <= 16


def test_inspector_l26_base200_das_qt_seam() -> None:
    device = torch.device("cpu")
    l26_unit = tp.score_unit_for_level(26)

    with tempfile.TemporaryDirectory() as td:
        seam_p = Path(td) / "l29_seam.pt"
        l26_p = Path(td) / "l26_seam.pt"
        torch.manual_seed(2629)
        m29 = tp.build_tabula_rasa_model(
            "rc_s", 0, 128, start_level=29, fixed_level=True, value_mode="next_piece",
            stationary=True, hl_v_min=-1.5, hl_v_max=10.0, use_das_globals=True,
        )
        with torch.no_grad():
            m29.head.base_logits.weight.normal_(0.0, 0.25)
            m29.head.base_logits.bias[40:80].fill_(2.0)
            m29.head.delta_logits.weight.normal_(0.0, 0.15)
        torch.save(
            {
                "model_size": "rc_s", "value_mode": "next_piece", "input_speed": "das_qt",
                "use_das_globals": True, "global_dim": tp.DAS_GLOBAL_DIM,
                "start_level": 29, "fixed_level": True, "base_lines": 0, "max_lines": 0,
                "num_bins": 128, "stationary": True, "v_min": -1.5, "v_max": 10.0,
                "ema_state_dict": m29.state_dict(),
            },
            seam_p,
        )
        seam_max_teq = 10.0 * (36000.0 / l26_unit)
        m26 = tp.build_tabula_rasa_model(
            "rc_s", 30, 160, start_level=26, fixed_level=False, base_lines=200,
            value_mode="next_piece", seam_max_teq=seam_max_teq, use_das_globals=True,
        )
        torch.save(
            {
                "model_size": "rc_s", "value_mode": "next_piece", "input_speed": "das_qt",
                "use_das_globals": True, "global_dim": tp.DAS_GLOBAL_DIM,
                "start_level": 26, "fixed_level": False, "base_lines": 200, "max_lines": 30,
                "num_bins": 160, "stationary": False, "seam_ckpt": str(seam_p),
                "ema_state_dict": m26.state_dict(),
            },
            l26_p,
        )
        engine = insp.NnInspectorEngine(
            [("l26_seam", "L26 Seam", "l26", l26_p)],
            device=device,
            max_batch=64,
        )
        lm26 = engine.get_model("l26_seam")
        assert lm26.seam_eval is not None and lm26.base_lines == 200 and lm26.use_das_globals is True

        rows = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        rows[16:20] = np.uint16(0x3FF ^ (1 << (9 - 2)))
        b200 = insp.format_board_200(rows)
        # At local_lines=29 (line 229, level 28), dropping vertical I into c2 crosses to 233 at L29 score 36,000
        mv_raw = engine.list_moves(rows, 0, 29, 28, 30, False, 200, input_speed="das_qt", stationary=False, das=16)
        assert np.any((mv_raw["next_lines"] == 33) & (mv_raw["next_level"] == 29) & (mv_raw["reward"] == 36000.0))
        mv1 = engine.handle_moves(
            {"board": b200, "piece": "0", "lines": "29", "level": "28", "das": "16", "searchMode": "1ply", "model": "l26_seam"}
        )
        mv2 = engine.handle_moves(
            {"board": b200, "piece": "0", "lines": "29", "level": "28", "das": "16", "searchMode": "2ply_k5", "model": "l26_seam"}
        )
        assert mv1["isDasQt"] is True and len(mv1["moves"]) > 0
        # Cap-crossing Tetris move (linesCleared==4) must include non-zero seam payout above raw 36000/32400
        tet_moves = [m for m in mv1["moves"] if int(m["linesCleared"]) == 4]
        assert len(tet_moves) > 0 and float(tet_moves[0]["nnQ1"]) > (36000.0 / l26_unit) + 0.1
        assert mv2["usedPly2"] is True and any(m["searchQ"] is not None for m in mv2["moves"])


if __name__ == "__main__":
    test_inspector_moves_das_parity_and_validation()
    test_inspector_engine_das_qt_endpoints()
    test_inspector_l26_base200_das_qt_seam()
    print("test_inspector_das_qt PASSED")
