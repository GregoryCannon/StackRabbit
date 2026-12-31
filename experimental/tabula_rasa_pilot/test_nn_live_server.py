#!/usr/bin/env python3
"""Automated unit & end-to-end HTTP tests for nn_live_server.py and libnn_live_moves.dylib."""

from __future__ import annotations

import ctypes
import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import nn_live_server as srv  # noqa: E402

PIECE_ORDER = "IOLJTSZ"
VALID_SEQ_CHARS = set("._LRABEIFGlrabefig*^~")


def _assert_seq_chars(seq: str) -> None:
    bad = set(seq) - VALID_SEQ_CHARS
    assert not bad, f"Unexpected chars {bad} in seq {seq!r}"


def assert_lua_wire_contract(resp: str, rt: int, expected_das_mode: bool) -> None:
    if resp == "none":
        return
    rows = resp.split("\n")
    assert len(rows) == 8, f"Expected 8 rows, got {len(rows)}: {resp!r}"
    assert rows[0].startswith("Default:"), f"Bad Default prefix: {rows[0]!r}"
    if rt == 0:
        assert rows[0] == "Default:N/A (0 reaction time)", f"Bad rt=0 Default: {rows[0]!r}"
    else:
        payload = rows[0].split(":", 1)[1]
        parts = payload.split("|")
        assert len(parts) == 6, f"Bad Default payload parts: {parts!r}"
        rel = [int(v) for v in parts[0].split(",")]
        assert len(rel) == 3 and rel[0] >= 0, f"Bad rel tuple: {parts[0]!r}"
        seq = parts[1]
        _assert_seq_chars(seq)
        assert seq.count("~~") == 1, f"Expected single ~~ marker in Default seq: {seq!r}"
        expected_slice = rt + 1 if seq.startswith("_") else rt
        marker_idx = seq.index("~~")
        plain_len = len(seq) - 2
        assert marker_idx == min(expected_slice, plain_len), (
            f"Bad ~~ slice index {marker_idx}, expected {min(expected_slice, plain_len)} in {seq!r}"
        )
        assert len(parts[2]) == 200 and set(parts[2]) <= {"0", "1"}, "Bad Default board"
        assert int(parts[3]) >= 18
        assert int(parts[4]) >= 0
        das_val = int(parts[5])
        if expected_das_mode:
            assert 0 <= das_val <= 16, f"Bad DAS charge {das_val}"
        else:
            assert das_val == -1, f"Expected tap das=-1, got {das_val}"

    for i, ch in enumerate(PIECE_ORDER):
        line = rows[1 + i]
        assert line.startswith(f"{ch}:"), f"Row {i+1} wrong piece order: {line!r}"
        val = line.split(":", 1)[1]
        if val in ("continue", "none"):
            continue
        parts = val.split("|")
        assert len(parts) == 6, f"Bad piece payload parts on {ch}: {parts!r}"
        rel = [int(v) for v in parts[0].split(",")]
        assert len(rel) == 3 and rel[0] >= 0, f"Bad piece rel tuple on {ch}: {parts[0]!r}"
        _assert_seq_chars(parts[1])
        assert len(parts[2]) == 200 and set(parts[2]) <= {"0", "1"}, f"Bad board on {ch}"
        assert int(parts[3]) >= 18
        assert int(parts[4]) >= 0
        das_val = int(parts[5])
        if expected_das_mode:
            assert 0 <= das_val <= 16
        else:
            assert das_val == -1


class TestConfigAndPipeValidation(unittest.TestCase):
    def test_valid_pipe(self) -> None:
        b = "0" * 200
        req = srv.parse_precompute_pipe(f"{b},18,0,4,-1,X..,4,,150,aggro,15,18,")
        self.assertEqual(req.level, 18)
        self.assertEqual(req.lines, 0)
        self.assertEqual(req.cur_piece, 4)
        self.assertEqual(req.time_budget_ms, 150)
        self.assertEqual(req.das_charge, 15)
        self.assertEqual(req.reaction_time, 18)

    def test_rejects_bad_pipes(self) -> None:
        b = "0" * 200
        bad_cases = [
            f"{b}|18|0|4|-1|X..|4||150|aggro|15|18|",
            f"{'0'*199},18,0,4,-1,X..,4,,150,aggro,15,18,",
            f"{b},17,0,4,-1,X..,4,,150,aggro,15,18,",  # level < 18
            f"{b}, 18,0,4,-1,X..,4,,150,aggro,15,18,",  # whitespace
            f"{b},18,0,7,-1,X..,4,,150,aggro,15,18,",
            f"{b},18,0,4,0,X..,4,,150,aggro,15,18,",
            f"{b},18,0,4,-1,.X,4,,150,aggro,15,18,",
            f"{b},18,0,4,-1,X..,4,,0,aggro,15,18,",
            f"{b},18,0,4,-1,X..,4,,150,bad,15,18,",
            f"{b},18,0,4,-1,X..,4,,150,aggro,17,18,",
            f"{b},18,0,4,-1,X..,4,,150,aggro,15,61,",
        ]
        for case in bad_cases:
            with self.assertRaises(ValueError, msg=case):
                srv.parse_precompute_pipe(case)

    def test_load_config_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            def write_cfg(obj: object) -> Path:
                p = Path(td) / "c.json"
                p.write_text(json.dumps(obj), encoding="utf-8")
                return p

            bad_objs: list[object] = [
                [],
                {"unknown_key": 1, "checkpoint": "x"},
                {"checkpoint": ""},
                {"checkpoint": "x", "use_bf16": "false"},
                {"checkpoint": "x", "nnb_k1": 3},
                {"checkpoint": "x", "fallback_1ply_ms": 200, "fallback_k8_ms": 100},
                {"checkpoint": "x", "tie_break_eps": float("nan")},
                {"checkpoint": "x", "use_bf16": True, "delta_das_checkpoint": "d.pt"},
            ]
            for obj in bad_objs:
                with self.assertRaises(ValueError, msg=str(obj)):
                    srv.load_config(write_cfg(obj))


class TestDylibContracts(unittest.TestCase):
    def test_tap_mode_rt0_and_rt18_and_error_guards(self) -> None:
        lib = srv.load_live_moves_lib()
        rows = np.zeros(20, dtype=np.uint16)
        rows[19] = 0b1111111110  # right well open
        for rt in (0, 18):
            uc = np.empty((256, 4), dtype=np.int32)
            ar = np.empty((256, 20), dtype=np.uint16)
            nl = np.empty(256, dtype=np.int32)
            nv = np.empty(256, dtype=np.int32)
            tm = np.empty(256, dtype=np.uint8)
            hc = np.empty(256, dtype=np.uint8)
            nc = ctypes.c_int32(0)
            ec = np.empty(256, dtype=np.int32)
            ne = ctypes.c_int32(0)
            ad = np.empty((512, 9), dtype=np.int32)
            ao = np.empty(513, dtype=np.int32)
            na = ctypes.c_int32(0)
            ed = np.empty(65536, dtype=np.int32)
            ned = ctypes.c_int32(0)
            rc = lib.nn_live_tap_search(
                rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                4, 19, 0, b"X..", rt, 0, 0, 256, 512, 65536,
                uc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ar.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                nl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                nv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                tm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                hc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.byref(nc),
                ec.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(ne),
                ad.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ao.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(na),
                ed.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.byref(ned),
            )
            self.assertEqual(rc, 0)
            self.assertGreater(nc.value, 0)
            self.assertGreater(na.value, 0)
            self.assertGreater(ned.value, 0)

            phi = ad[0].copy()
            st0, en0 = int(ao[0]), int(ao[1])
            c0 = int(ed[st0])
            choices = np.zeros((7, 5), dtype=np.int32)
            for p_i in range(7):
                ci = int(ed[st0 + (p_i % (en0 - st0))])
                choices[p_i, 0] = 1
                choices[p_i, 1:4] = uc[ci, :3]
                choices[p_i, 4] = -1
            out_buf = ctypes.create_string_buffer(65536)
            err_buf = ctypes.create_string_buffer(2048)
            rc2 = lib.nn_live_format_tap_response(
                rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                4, 19, 0, b"X..", rt, 0,
                1 if rt > 0 else 0,
                phi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                1 if rt > 0 else 0, 0,
                int(uc[c0, 0]), int(uc[c0, 1]), int(uc[c0, 2]),
                choices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_buf, 65536, err_buf, 2048,
            )
            self.assertGreater(rc2, 0, msg=err_buf.value.decode("utf-8", "replace"))
            resp = out_buf.value.decode("ascii")
            assert_lua_wire_contract(resp, rt, expected_das_mode=False)

            # Missing phi_fields when has_adj=1 must fail with -1 (not silently skip).
            if rt > 0:
                rc_bad = lib.nn_live_format_tap_response(
                    rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    4, 19, 0, b"X..", rt, 0, 1, None, 1, 0,
                    int(uc[c0, 0]), int(uc[c0, 1]), int(uc[c0, 2]),
                    choices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_buf, 65536, err_buf, 2048,
                )
                self.assertEqual(rc_bad, -1)

    def test_das_early_lock_high_board(self) -> None:
        lib = srv.load_live_moves_lib()
        rows = np.zeros(20, dtype=np.uint16)
        for r in range(5, 20):
            rows[r] = 0b1111111110
        uc = np.empty((256, 4), dtype=np.int32)
        ar = np.empty((256, 20), dtype=np.uint16)
        nl = np.empty(256, dtype=np.int32)
        nv = np.empty(256, dtype=np.int32)
        tm = np.empty(256, dtype=np.uint8)
        hc = np.empty(256, dtype=np.uint8)
        nc = ctypes.c_int32(0)
        ec = np.empty(256, dtype=np.int32)
        ed_arr = np.empty(256, dtype=np.uint8)
        ne = ctypes.c_int32(0)
        ad = np.empty((512, 9), dtype=np.int32)
        ao = np.empty(513, dtype=np.int32)
        na = ctypes.c_int32(0)
        ed = np.empty(65536, dtype=np.int32)
        eda = np.empty(65536, dtype=np.uint8)
        ned = ctypes.c_int32(0)
        rc = lib.nn_live_bfs_rt(
            rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            4, 19, 140, 15, 18, 230, 0, 256, 512, 65536,
            uc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ar.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            nl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            nv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            hc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(nc),
            ec.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ed_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(ne),
            ad.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ao.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(na),
            ed.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            eda.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(ned),
        )
        self.assertEqual(rc, 0)
        self.assertGreater(ne.value, 0)
        ci = int(ec[0])
        da = int(ed_arr[0])
        choices = np.zeros((7, 5), dtype=np.int32)
        out_buf = ctypes.create_string_buffer(65536)
        err_buf = ctypes.create_string_buffer(2048)
        rc2 = lib.nn_live_format_bfs_response(
            rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            4, 19, 140, 15, 18, 0, 0, None, 1, 1,
            int(uc[ci, 0]), int(uc[ci, 1]), int(uc[ci, 2]), da,
            choices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_buf, 65536, err_buf, 2048,
        )
        self.assertGreater(rc2, 0, msg=err_buf.value.decode("utf-8", "replace"))
        assert_lua_wire_contract(out_buf.value.decode("ascii"), rt=18, expected_das_mode=True)


class TestEndToEndHttp(unittest.TestCase):
    def test_real_checkpoint_http_flow(self) -> None:
        cfg = srv.load_config(srv.DEFAULT_CONFIG_PATH)
        ckpt_path = srv.resolve_path(cfg.checkpoint)
        if not ckpt_path.is_file():
            self.skipTest(f"Default checkpoint missing: {ckpt_path}")

        cfg = srv.ServerConfig(**{**cfg.__dict__, "port": 0})
        engine = srv.NnLiveEngine(cfg)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(engine))
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/ping", timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertEqual(r.read().decode("utf-8"), "pong")

            with self.assertRaises(HTTPError) as ctx:
                urlopen(f"http://127.0.0.1:{port}/async-result", timeout=5)
            self.assertEqual(ctx.exception.code, 404)

            # 1. First piece (rt=0, das=0, L18)
            empty_b = "0" * 200
            p1 = f"{empty_b},18,0,4,-1,X..,4,,300,aggro,0,0,"
            with urlopen(f"http://127.0.0.1:{port}/precompute?p={p1}", timeout=5) as r:
                self.assertEqual(r.read().decode("utf-8"), "Request accepted.")
            with urlopen(f"http://127.0.0.1:{port}/async-result", timeout=15) as r:
                body1 = r.read().decode("utf-8")
            assert_lua_wire_contract(body1, rt=0, expected_das_mode=True)

            # 2. Mid-game L19 (rt=18, das=15, right well, budget=300 -> full 2ply_all)
            mid_rows = ["0" * 10] * 17 + ["1111111110"] * 3
            mid_b = "".join(mid_rows)
            p2 = f"{mid_b},19,140,2,-1,X..,4,,300,aggro,15,18,"
            with urlopen(f"http://127.0.0.1:{port}/precompute?p={p2}", timeout=5) as r:
                self.assertEqual(r.read().decode("utf-8"), "Request accepted.")
            with urlopen(f"http://127.0.0.1:{port}/async-result", timeout=15) as r:
                body2 = r.read().decode("utf-8")
            assert_lua_wire_contract(body2, rt=18, expected_das_mode=True)

            # 3. Synchronous endpoint with tight budget -> k1=8 fallback
            p3 = f"{mid_b},19,140,2,-1,X..,4,,150,aggro,15,18,"
            with urlopen(f"http://127.0.0.1:{port}/precompute-sync?p={p3}", timeout=15) as r:
                self.assertEqual(r.status, 200)
                body3 = r.read().decode("utf-8")
            assert_lua_wire_contract(body3, rt=18, expected_das_mode=True)

            with urlopen(f"http://127.0.0.1:{port}/status", timeout=5) as r:
                status = json.loads(r.read().decode("utf-8"))
            print(f"\n[e2e status] lastMove={status['lastMove']}", flush=True)

            # 4. Raw '|' delimiter rejected with 500
            bad_p = f"{empty_b}|18|0|4|-1|X..|4||250|aggro|15|18|"
            with self.assertRaises(HTTPError) as ctx2:
                urlopen(f"http://127.0.0.1:{port}/precompute-sync?p={bad_p}", timeout=5)
            self.assertEqual(ctx2.exception.code, 500)

            # 5. Mode mismatch (tap request against DAS model) rejected with 500
            tap_p = f"{empty_b},19,140,2,-1,X..,4,,250,aggro,-1,18,"
            with self.assertRaises(HTTPError) as ctx3:
                urlopen(f"http://127.0.0.1:{port}/precompute-sync?p={tap_p}", timeout=5)
            self.assertEqual(ctx3.exception.code, 500)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
