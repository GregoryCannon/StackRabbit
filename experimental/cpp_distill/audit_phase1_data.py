#!/usr/bin/env python3
"""Phase 1 Step 1.3: Comprehensive sanity, distribution, and zero-leakage audit
across all 12 harvested binary files in build/cpp_distill/data/phase1/."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experimental" / "cpp_distill"))

import harvest_anchors_py as hp  # noqa: E402


def read_val_bin(path: Path):
    with open(path, "rb") as f:
        hdr = f.read(32)
    magic, ver, aid, grav, is30, hneut, cnt, res, rho, v0 = struct.unpack("<8sIBBBBIIff", hdr)
    assert magic == b"SRDV0001" and ver == 1, f"Bad header in {path}"
    expected_sz = 32 + cnt * hp.VAL_REC_DTYPE.itemsize
    assert path.stat().st_size == expected_sz, f"Size mismatch in {path}"
    recs = np.fromfile(path, dtype=hp.VAL_REC_DTYPE, offset=32)
    assert len(recs) == cnt
    return {"anchor_id": aid, "gravity": grav, "is30hz": is30, "h_neut": hneut, "rho": rho, "v0": v0}, recs


def read_dec_bin(path: Path):
    with open(path, "rb") as f:
        hdr = f.read(32)
    magic, ver, aid, grav, is30, r0, ndec, ncands, r1 = struct.unpack("<8sIBBBBIIQ", hdr)
    assert magic == b"SRDD0001" and ver == 1, f"Bad header in {path}"
    expected_sz = 32 + ndec * hp.DEC_META_DTYPE.itemsize + ncands * hp.CAND_REC_DTYPE.itemsize
    assert path.stat().st_size == expected_sz, f"Size mismatch in {path}"
    metas = np.fromfile(path, dtype=hp.DEC_META_DTYPE, offset=32, count=ndec)
    cands = np.fromfile(path, dtype=hp.CAND_REC_DTYPE, offset=32 + ndec * hp.DEC_META_DTYPE.itemsize, count=ncands)
    assert len(metas) == ndec and len(cands) == ncands
    return {"anchor_id": aid, "gravity": grav, "is30hz": is30}, metas, cands


def main() -> None:
    data_dir = REPO_ROOT / "build/cpp_distill/data/phase1"
    lib = hp.load_distill_lib()

    with hp.managed_excl(lib, REPO_ROOT) as repo_excl:
        print(f"=== Phase 1 Step 1.3 Audit ({data_dir}) | repo_excl={lib.distill_excl_size(repo_excl)} ===")

        # Build cross-anchor validation RowsOnlyKey set (all non-empty boards across all 6 *_val.bin)
        val_board_set: set[bytes] = set()
        for tag in ("a6", "a10", "a14"):
            vh, vr = read_val_bin(data_dir / f"val_{tag}_val.bin")
            dh, dm, dc = read_dec_bin(data_dir / f"dec_{tag}_val.bin")
            assert np.all(np.isfinite(vr["S"])) and np.all(np.isfinite(vr["A"]))
            assert np.all((vr["S"] >= 0.0) & (vr["S"] <= 1.0))
            assert np.all(np.isfinite(dc["qTeacher"]))
            for r in vr["rows"]:
                if r.any():
                    val_board_set.add(r.tobytes())
            for r in dc["rows"]:
                if r.any():
                    val_board_set.add(r.tobytes())
        print(f"Total unique non-empty boards across all 6 *_val.bin files: {len(val_board_set):,}")

        print("\n--- Value Datasets (SRDV0001) ---")
        total_tr_v = 0
        total_va_v = 0
        for split in ("val", "train"):
            for tag in ("a6", "a10", "a14"):
                p = data_dir / f"val_{tag}_{split}.bin"
                vh, vr = read_val_bin(p)
                assert np.all(np.isfinite(vr["S"])) and np.all(np.isfinite(vr["A"]))
                assert np.all((vr["S"] >= 0.0) & (vr["S"] <= 1.0))
                assert np.all(vr["rows"] < 0x3FF), f"Full row mask in {p}"

                repo_hits = int(hp.excl_contains(lib, repo_excl, vr["rows"]).sum())
                val_overlap = 0
                if split == "train":
                    for r in vr["rows"]:
                        if r.any() and r.tobytes() in val_board_set:
                            val_overlap += 1
                    total_tr_v += len(vr)
                else:
                    total_va_v += len(vr)

                ml9, mall, c9h, nh, mad = hp.compute_metrics(lib, vr["rows"])
                st_counts = [int((vr["stratum"] == s).sum()) for s in range(5)]
                s_lt05 = 100.0 * float((vr["S"] < 0.5).mean())
                s_mid = 100.0 * float(((vr["S"] > 0.0) & (vr["S"] < 1.0)).mean())
                s_zero = 100.0 * float((vr["S"] == 0.0).mean())
                h_ge12 = 100.0 * float((mall >= 12).mean())
                hole_ge1 = 100.0 * float((nh >= 1).mean())
                aq = np.quantile(vr["A"], [0.05, 0.50, 0.95])
                print(
                    f"  {p.name:18s}: n={len(vr):5d} st={st_counts} | S_mean={vr['S'].mean():.3f} "
                    f"(S==0:{s_zero:4.1f}% S<0.5:{s_lt05:4.1f}% 0<S<1:{s_mid:4.1f}%) | "
                    f"H>=12:{h_ge12:4.1f}% hole>=1:{hole_ge1:4.1f}% | A[p5/50/95]=[{aq[0]:+.2f},{aq[1]:+.2f},{aq[2]:+.2f}] | "
                    f"repoLeak={repo_hits} valLeak={val_overlap}"
                )
                assert repo_hits == 0, f"Repo leakage in {p}: {repo_hits}"
                assert val_overlap == 0, f"Cross-anchor val->train leakage in {p}: {val_overlap}"

        print("\n--- Decision Q-Ranking Datasets (SRDD0001) ---")
        total_tr_d = 0
        total_va_d = 0
        for split in ("val", "train"):
            for tag in ("a6", "a10", "a14"):
                p = data_dir / f"dec_{tag}_{split}.bin"
                dh, dm, dc = read_dec_bin(p)
                assert np.all(np.isfinite(dc["qTeacher"]))
                assert np.all(dc["rows"] < 0x3FF), f"Full row mask in {p}"
                repo_hits = int(hp.excl_contains(lib, repo_excl, dc["rows"]).sum())
                val_overlap = 0
                if split == "train":
                    for r in dc["rows"]:
                        if r.any() and r.tobytes() in val_board_set:
                            val_overlap += 1
                    total_tr_d += len(dm)
                else:
                    total_va_d += len(dm)

                st_counts = [int((dm["stratum"] == s).sum()) for s in range(4)]
                term_pct = 100.0 * float((dc["terminal"] == 1).mean())
                # Verify offsets strictly contiguous and candCount >= 2
                assert np.all(dm["candCount"] >= 2)
                if len(dm) > 0:
                    assert dm["candOffset"][0] == 0
                    assert int(dm["candOffset"][-1]) + int(dm["candCount"][-1]) == len(dc)
                qq = np.quantile(dc["qTeacher"], [0.05, 0.50, 0.95])
                print(
                    f"  {p.name:18s}: dec={len(dm):5d} cands={len(dc):7d} st={st_counts} | "
                    f"term={term_pct:4.1f}% | Q[p5/50/95]=[{qq[0]:+.2f},{qq[1]:+.2f},{qq[2]:+.2f}] | "
                    f"repoLeak={repo_hits} valLeak={val_overlap}"
                )
                assert repo_hits == 0, f"Repo leakage in {p}: {repo_hits}"
                assert val_overlap == 0, f"Cross-anchor val->train leakage in {p}: {val_overlap}"

        print(f"\nAUDIT PASSED: 0 repo leaks, 0 cross-anchor val->train leaks!")
        print(f"Totals: {total_tr_v:,} train val boards, {total_va_v:,} val boards | {total_tr_d:,} train dec, {total_va_d:,} val dec")


if __name__ == "__main__":
    main()
