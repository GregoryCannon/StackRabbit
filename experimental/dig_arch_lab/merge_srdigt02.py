"""Merge multiple SRDIGT02 files cleanly with contiguous moveOffset adjustment."""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import numpy as np

from data import DECISION_DTYPE, MOVE_DTYPE


def merge_srdigt02(in_paths: list[str], out_path: str) -> None:
    hdr_bytes = None
    base_regime = None
    all_decs = []
    all_moves = []
    cum_moves = 0

    for p in in_paths:
        raw = Path(p).read_bytes()
        if len(raw) < 88 or raw[:8] != b"SRDIGT02":
            raise ValueError(f"{p} is not a valid SRDIGT02 file")
        hdr = struct.unpack_from("<13IB3xdQ2I", raw, 8)
        # Validate full regime + rollout-header compatibility (ignore harvestSeed at hdr[15])
        regime = (hdr[0], hdr[3:14], round(hdr[14], 9), hdr[16], hdr[17])
        if hdr_bytes is None:
            hdr_bytes = bytearray(raw[:88])
            base_regime = regime
        elif regime != base_regime:
            raise ValueError(f"Regime mismatch merging {p}: {regime} != {base_regime}")
        num_dec, total_mv = hdr[1], hdr[2]
        expected_len = 88 + num_dec * 64 + total_mv * 56
        if len(raw) != expected_len:
            raise ValueError(f"Size mismatch in {p}: expected {expected_len}, got {len(raw)}")
        decs = np.frombuffer(raw, dtype=DECISION_DTYPE, count=num_dec, offset=88).copy()
        moves = np.frombuffer(raw, dtype=MOVE_DTYPE, count=total_mv, offset=88 + num_dec * 64).copy()
        decs["moveOffset"] = decs["moveOffset"].astype(np.uint64) + np.uint64(cum_moves)
        all_decs.append(decs)
        all_moves.append(moves)
        cum_moves += total_mv
        print(f"  + {p}: {num_dec} dec, {total_mv} moves", flush=True)

    cat_decs = np.concatenate(all_decs)
    cat_moves = np.concatenate(all_moves)
    assert hdr_bytes is not None
    struct.pack_into("<2I", hdr_bytes, 12, len(cat_decs), len(cat_moves))

    tmp_path = f"{out_path}.tmp"
    with open(tmp_path, "wb") as f:
        f.write(hdr_bytes)
        f.write(cat_decs.tobytes())
        f.write(cat_moves.tobytes())
    os.replace(tmp_path, out_path)
    print(f"Merged {len(cat_decs)} dec, {len(cat_moves)} moves -> {out_path}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit("Usage: merge_srdigt02.py OUT_PATH IN1 IN2 [IN3 ...]")
    merge_srdigt02(sys.argv[2:], sys.argv[1])
