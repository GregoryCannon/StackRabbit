#!/usr/bin/env python3
"""Smoke & binary-parity tests for libcpp_distill.dylib and harvest_anchors_py.py."""

from __future__ import annotations

import ctypes
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experimental" / "cpp_distill"))

import harvest_anchors_py as hp  # noqa: E402


def main() -> None:
    lib = hp.load_distill_lib()

    # 1. ExclusionSet C API + invalid/empty bounds safety
    with hp.managed_excl(lib, REPO_ROOT) as excl:
        n_ex = lib.distill_excl_size(excl)
        assert n_ex >= 5000, f"Expected >= 5000 exclusion keys, got {n_ex}"
        # Empty board must NOT be excluded
        empty = np.zeros((1, 20), dtype=np.uint16)
        assert hp.excl_contains(lib, excl, empty)[0] == 0
        # Synthetic tall boards must be valid and excluded-free
        synth = np.empty((32, 20), dtype=np.uint16)
        got = lib.distill_sample_synth_tall(
            32, 6, np.uint64(42), excl, synth.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        )
        assert got == 32
        assert np.all(hp.excl_contains(lib, excl, synth) == 0)
        assert np.all(synth < 0x3FF)

    # 2. Alive-mask C API (empty=0x7F, spawn-blocked=0x00)
    boards = np.zeros((2, 20), dtype=np.uint16)
    boards[1, 0] = 0x078  # row 0 spawn blocked
    masks = hp.compute_alive_masks(lib, boards, gravity=2, is_30hz=0)
    assert masks[0] == 0x7F and masks[1] == 0x00, f"Unexpected alive masks: {masks}"

    # 3. Session expand + step_argmax + reset negative guard
    with hp.managed_session(lib, 2, 0, 4, 10, None) as sess:
        assert lib.distill_session_reset(sess, -5, None, None, 0) == -1
        starts = np.zeros((4, 20), dtype=np.uint16)
        seeds = np.array([101, 102, 103, 104], dtype=np.uint64)
        assert lib.distill_session_reset(
            sess, 4,
            starts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            1,
        ) == 0
        n_act = ctypes.c_int(0)
        n_cands = lib.distill_session_expand(sess, ctypes.byref(n_act))
        assert n_act.value == 4 and n_cands >= 40
        q = np.linspace(0.0, 1.0, n_cands, dtype=np.float32)
        assert lib.distill_session_step_argmax(sess, q.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) == 0

    # 4. Python <-> C++ SRDV0001 / SRDD0001 binary parity via addAllValFilesInDir
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        v_recs = np.zeros(2, dtype=hp.VAL_REC_DTYPE)
        v_recs["rows"][0, 15:20] = 0x3FE
        v_recs["S"][0] = 1.0
        v_recs["A"][0] = 0.25
        v_recs["rows"][1, 10:20] = 0x3FC
        v_recs["S"][1] = 0.5
        v_recs["A"][1] = -1.25
        vp = td_path / "val_a6_val.bin"
        hp.write_val_file_atomic(vp, 0, 2, 0, 4, 0.5534, 10.86, v_recs)
        assert hp.has_valid_existing_file(vp, b"SRDV0001", 2)

        d_meta = np.zeros(1, dtype=hp.DEC_META_DTYPE)
        d_meta["candOffset"][0] = 0
        d_meta["candCount"][0] = 1
        d_cand = np.zeros(1, dtype=hp.CAND_REC_DTYPE)
        d_cand["rows"][0, 12:20] = 0x3FA
        d_cand["qTeacher"][0] = 7.5
        dp = td_path / "dec_a6_val.bin"
        hp.write_dec_file_atomic(dp, 0, 2, 0, d_meta, d_cand)
        assert hp.has_valid_existing_file(dp, b"SRDD0001", 1)

        # Verify C++ reader parses Python-written SRDV0001 & SRDD0001 identically!
        with hp.managed_excl(lib, REPO_ROOT) as excl:
            # Strict requireAllSix=1 must FAIL when only 2 of 6 val files exist
            assert lib.distill_excl_load_dir_val_files(excl, str(td_path).encode(), 1) == -1
            # Partial load succeeds and finds all Python-written records
            n_after = lib.distill_excl_load_dir_val_files(excl, str(td_path).encode(), 0)
            assert n_after > 0
            hits = hp.excl_contains(lib, excl, np.vstack([v_recs["rows"], d_cand["rows"]]))
            assert np.all(hits == 1), f"C++ failed to read Python-written records: {hits}"

        # Exact file-size & min_count checks in has_valid_existing_file
        assert not hp.has_valid_existing_file(vp, b"SRDV0001", min_count=10)
        corrupt = td_path / "corrupt_val.bin"
        corrupt.write_bytes(vp.read_bytes()[:-4])  # truncated by 4 bytes
        assert not hp.has_valid_existing_file(corrupt, b"SRDV0001", min_count=1)

    # 5. SplitMix64 trial-seed independence check in Python + C++ dylib
    s_seeds = hp.mix_trial_seeds_u64(140100000, np.array([7], dtype=np.int64), 8)
    assert len(np.unique(s_seeds)) == 8
    # Verify consecutive differences are NOT equal to SplitMix64 Weyl constant
    diffs = np.diff(s_seeds)
    assert not np.any(diffs == np.uint64(0x9E3779B97F4A7C15)), "Weyl-stride collision detected!"

    print("[Test] ALL Python <-> C++ dylib & binary parity tests PASSED!")


if __name__ == "__main__":
    main()
