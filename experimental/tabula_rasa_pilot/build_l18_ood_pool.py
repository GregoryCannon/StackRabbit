#!/usr/bin/env python3
"""Builds a strictly probe-disjoint Level 18 start pool (`rows, lines, prev_piece`)
spanning lines 0..129 with tall/messy/spire-like stacks (`max_h <= 18`, spawn rows 0..1 clear)
for short OOD-remediation RL polish prior to 2-ply harvesting.

Composition (~6,000 unique boards):
  - Slice 0 (~25%, default 1,500): Authentic messy/tall Level 18 boards harvested from
    exploratory 1-ply rollouts of the source checkpoint (high temperature + random bursts
    across L=0..128, filtered to max_h >= 12 or (max_h >= 10 and holes >= 2), rows 0..1 clear).
  - Slice 1 (~50%, default 3,000): Diverse center/off-center jagged towers & spires
    (H=11..18 over an irregular base H=2..9, widths 1..4 cols, biased to H=14..18 so 1-piece
    afterstates populate H=15..18 clear-spawn boards, rows 0..1 clear) — strictly excluding
    all canonical flat stacks H=0..19, 3h6, and center spires across every well 0..9.
  - Slice 2 (~25%, default 1,500): Tall clean/holed near-death stacks (H=11..17, 0..6 holes,
    varied wells and surface profiles, rows 0..1 clear) spanning L=0..129 uniformly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_pilot as tp  # noqa: E402


def build_forbidden_probe_bytes() -> set[bytes]:
    """Returns exact byte keys of canonical flat stacks (H=0..19), 3h6, and spH18 across all wells 0..9."""
    forbidden: set[bytes] = set()
    spire_mask = np.uint16((1 << (9 - 4)) | (1 << (9 - 5)))
    for w in range(tp.BOARD_WIDTH):
        full_w = np.uint16(0x3FF ^ (1 << (9 - w)))

        def _clean(h: int) -> np.ndarray:
            b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
            if h > 0:
                b[tp.BOARD_ROWS - h :] = full_w
            return b

        for h in range(tp.BOARD_ROWS):
            forbidden.add(_clean(h).tobytes())
        b_3h6 = _clean(6)
        for r_idx, col_off in ((19, 2), (17, 4), (16, 6)):
            c_h = (w + col_off) % tp.BOARD_WIDTH
            b_3h6[r_idx] &= np.uint16(0x3FF ^ (1 << (9 - c_h)))
        forbidden.add(b_3h6.tobytes())
        b_sp18 = _clean(6)
        b_sp18[2:14] = spire_mask
        forbidden.add(b_sp18.tobytes())
    # Also exclude bare center spires over empty base at any top height 12..19
    for top_r in range(1, 9):
        b_bare = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        b_bare[top_r:tp.BOARD_ROWS] = spire_mask
        forbidden.add(b_bare.tobytes())
    return forbidden


def _board_max_h_and_holes(b: np.ndarray) -> tuple[int, int]:
    bits = ((b[:, None] >> np.arange(9, -1, -1, dtype=np.uint16)[None, :]) & 1).astype(np.uint8)
    any_col = bits.any(axis=0)
    first_occ = bits.argmax(axis=0)
    col_h = np.where(any_col, 20 - first_occ, 0)
    row_idx = np.arange(20, dtype=np.int32)[:, None]
    below = any_col[None, :] & (row_idx > first_occ[None, :])
    holes = int((below & (bits == 0)).sum())
    return int(col_h.max()), holes


def validate_pool_args(args: argparse.Namespace) -> None:
    if args.rollout_games <= 0:
        raise ValueError(f"--rollout-games must be > 0, got {args.rollout_games}")
    for name in ("n_rollout_boards", "n_spires", "n_slabs"):
        if int(getattr(args, name)) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be >= 0")
    if (args.n_rollout_boards + args.n_spires + args.n_slabs) <= 0:
        raise ValueError("Total requested boards must be > 0")
    if not (0 <= args.seed < (1 << 63)):
        raise ValueError(f"--seed must be in [0, 2^63), got {args.seed}")
    src_p = Path(args.source_ckpt).expanduser().resolve()
    seam_p = Path(args.seam_ckpt).expanduser().resolve()
    out_p = Path(args.out_path).expanduser().resolve()
    if not src_p.is_file():
        raise FileNotFoundError(f"--source-ckpt not found: {src_p}")
    if not seam_p.is_file():
        raise FileNotFoundError(f"--seam-ckpt not found: {seam_p}")
    if out_p.is_dir():
        raise IsADirectoryError(f"--out-path is a directory: {out_p}")
    if out_p in (src_p, seam_p):
        raise ValueError(f"Refusing to overwrite input checkpoint with --out-path ({out_p})")
    if out_p.exists() and not bool(args.overwrite):
        raise FileExistsError(f"Output already exists (pass --overwrite to replace): {out_p}")


def collect_exploratory_tall_boards(
    ckpt_path: Path,
    seam_ckpt_path: Path,
    *,
    num_games: int,
    target_count: int,
    seed: int,
    device: torch.device,
    forbidden: set[bytes],
) -> tuple[list[np.ndarray], list[int], list[int]]:
    """Plays exploratory L18 games and harvests authentic tall/messy boards (rows 0..1 clear)."""
    if target_count <= 0:
        return [], [], []
    lib = tp.load_env_lib()
    fe = tp.BoardFeatureExtractor().to(device)
    score_unit = tp.score_unit_for_level(18)
    seam_eval = tp.SeamPayoutEvaluator(seam_ckpt_path, fe, device, max_batch=6144, use_bf16=False)
    seam_eval.validate_caller_regime(
        18, False, 0, 130, caller_input_speed="10hz", caller_use_das=False, caller_name="build_l18_ood_pool"
    )
    seam_max_teq = seam_eval.seam_max_teq_in_units(score_unit)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k, exp in (
        ("start_level", 18),
        ("fixed_level", False),
        ("max_lines", 130),
        ("value_mode", "next_piece"),
    ):
        if ck.get(k) != exp:
            raise ValueError(f"Source checkpoint {ckpt_path} {k}={ck.get(k)!r} != expected {exp!r}")
    if int(ck.get("base_lines", 0) or 0) != 0:
        raise ValueError(f"Source checkpoint {ckpt_path} base_lines={ck.get('base_lines')!r} != 0")
    if tp.resolve_rem_horizon(130, ck.get("rem_horizon")) != 230:
        raise ValueError(
            f"Source checkpoint {ckpt_path} rem_horizon={ck.get('rem_horizon')!r} != 230"
        )
    ck_seam = str(ck.get("seam_ckpt") or "").strip()
    if ck_seam and Path(ck_seam).expanduser().resolve() != seam_ckpt_path.expanduser().resolve():
        raise ValueError(
            f"Source checkpoint seam_ckpt={ck_seam!r} != --seam-ckpt={str(seam_ckpt_path)!r}"
        )

    model = tp.build_tabula_rasa_model(
        str(ck["model_size"]), 130, int(ck["num_bins"]),
        start_level=18, fixed_level=False, base_lines=0, value_mode="next_piece",
        seam_max_teq=seam_max_teq,
    ).to(device)
    skey = "ema_state_dict" if "ema_state_dict" in ck else "state_dict"
    tp.validate_hlgauss_edges_match(ck[skey], float(model.head.v_min), float(model.head.v_max), str(ckpt_path))
    model.load_state_dict(ck[skey], strict=True)
    model.eval()

    rng = np.random.default_rng(seed)
    taus = np.linspace(0.20, 0.75, num_games, dtype=np.float32)
    rng.shuffle(taus)
    burst_starts = rng.integers(5, 280, size=num_games)
    burst_lens = rng.integers(3, 8, size=num_games)
    burst_ends = burst_starts + burst_lens

    out_rows: list[np.ndarray] = []
    out_lines: list[int] = []
    out_prev: list[int] = []
    seen: set[bytes] = set(forbidden)

    done = np.zeros(num_games, dtype=bool)
    step = 0
    with tp.CppBatchEnv(
        lib, num_games, 130, 800, seed_frac=0.35, seed=seed,
        start_level=18, fixed_level=False, base_lines=0, seed_max_h=10,
    ) as env:
        while not np.all(done):
            total = env.expand()
            if total == 0:
                break
            offs = env.offsets.copy()
            q, _ = tp.compute_candidate_q_values(
                env, total, model, fe, 130, device, 6144, False,
                score_unit=score_unit, value_mode="next_piece", seam_eval=seam_eval, rem_horizon=230,
            )
            chosen, _ = env.select_boltzmann(q, taus, 0.05, 0.65, top_k=8)
            in_burst = (step >= burst_starts) & (step < burst_ends) & (~done)
            for g in np.flatnonzero(in_burst):
                st, en = int(offs[g]), int(offs[g + 1])
                cnt = en - st
                if cnt > 1:
                    chosen[g] = int(rng.integers(0, cnt))

            act = np.flatnonzero((offs[1:] > offs[:-1]) & (~done))
            for g in act:
                ci = int(offs[g]) + int(chosen[g])
                if env.terminal[ci] != 0:
                    continue
                b = env.rows[ci]
                if b[0] != 0 or b[1] != 0:
                    continue
                if int(b.max()) >= 0x3FF:
                    continue
                ln = int(env.lines[ci])
                if not (0 <= ln < 130):
                    continue
                mh, nh = _board_max_h_and_holes(b)
                if mh >= 12 or (mh >= 10 and nh >= 2):
                    key = b.tobytes()
                    if key not in seen:
                        seen.add(key)
                        out_rows.append(b.copy())
                        out_lines.append(ln)
                        out_prev.append(int(env.piece[ci]))

            n_done = env.step(chosen, auto_reset=False)
            for i in range(n_done):
                done[int(env.summaries[i].gameIdx)] = True
            step += 1

    min_req = max(1, target_count // 2)
    if len(out_rows) < min_req:
        raise RuntimeError(
            f"Exploratory rollout under-collected: got {len(out_rows)} tall boards < minimum {min_req} "
            f"(requested {target_count} from {num_games} games)"
        )
    if len(out_rows) > target_count:
        idx = rng.choice(len(out_rows), size=target_count, replace=False)
        out_rows = [out_rows[int(i)] for i in idx]
        out_lines = [out_lines[int(i)] for i in idx]
        out_prev = [out_prev[int(i)] for i in idx]
    return out_rows, out_lines, out_prev


def generate_synthetic_tall_and_spire_boards(
    n_spires: int,
    n_slabs: int,
    *,
    seed: int,
    seen: set[bytes],
) -> tuple[list[np.ndarray], list[int], list[int]]:
    """Generates diverse probe-disjoint spires/towers (H=11..18) and tall slabs (H=11..17)."""
    rng = np.random.default_rng(seed)
    out_rows: list[np.ndarray] = []
    out_lines: list[int] = []
    out_prev: list[int] = []

    def _sample_line() -> int:
        u = float(rng.random())
        if u < 0.20:
            return int(rng.integers(0, 12))
        if u < 0.35:
            return int(rng.integers(0, 30))
        if u < 0.48:
            return int(rng.integers(120, 130))
        return int(rng.integers(0, 130))

    def _add(b: np.ndarray) -> bool:
        if b[0] != 0 or b[1] != 0 or int(b.max()) >= 0x3FF or int(b.max()) == 0:
            return False
        key = b.tobytes()
        if key in seen:
            return False
        seen.add(key)
        out_rows.append(b)
        out_lines.append(_sample_line())
        out_prev.append(int(rng.integers(0, tp.NUM_PIECES)))
        return True

    # Slice 1a: General diverse jagged towers & spires across the board (H=11..18).
    n_sp_general = n_spires // 2
    n_sp_center = n_spires - n_sp_general
    added_sp_gen = 0
    attempts = 0
    max_att_sp = max(1000, n_sp_general * 20)
    while added_sp_gen < n_sp_general and attempts < max_att_sp:
        attempts += 1
        b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        well = int(rng.choice([0, 0, 0, 1, 2, 7, 8, 9]))
        base_h = int(rng.integers(2, 10))
        col_h = np.clip(base_h + rng.integers(-2, 3, size=tp.BOARD_WIDTH), 1, 10)
        col_h[well] = int(rng.integers(0, max(1, base_h - 2)))
        n_towers = 1 if rng.random() < 0.72 else 2
        for _ in range(n_towers):
            width = int(rng.choice([1, 2, 2, 3, 4]))
            start_c = (
                int(rng.integers(1, max(2, tp.BOARD_WIDTH - width)))
                if rng.random() < 0.8
                else int(rng.integers(0, tp.BOARD_WIDTH - width + 1))
            )
            t_h = int(rng.integers(14, 19)) if rng.random() < 0.70 else int(rng.integers(11, 15))
            for c in range(start_c, min(tp.BOARD_WIDTH, start_c + width)):
                col_h[c] = max(int(col_h[c]), max(11, t_h - int(rng.integers(0, 2))))
        for c in range(tp.BOARD_WIDTH):
            h_c = int(col_h[c])
            if h_c > 0:
                b[tp.BOARD_ROWS - h_c : tp.BOARD_ROWS] |= np.uint16(1 << (9 - c))
        n_holes = int(rng.integers(0, 6))
        for _ in range(n_holes):
            c = int(rng.integers(0, tp.BOARD_WIDTH))
            if col_h[c] >= 2:
                r = int(rng.integers(tp.BOARD_ROWS - int(col_h[c]) + 1, tp.BOARD_ROWS))
                b[r] &= np.uint16(0x3FF ^ (1 << (9 - c)))
        for r in np.flatnonzero(b == 0x3FF):
            b[r] &= np.uint16(0x3FF ^ (1 << (9 - well)))
        if _add(b):
            added_sp_gen += 1
    if added_sp_gen < n_sp_general:
        raise RuntimeError(f"Synthetic general spire slice underfilled: {added_sp_gen} < {n_sp_general}")

    # Slice 1b: Narrow spawn-blocking center towers (cols overlapping {4,5} at H=15..18 with low/mid
    # jagged flanks, strictly probe-disjoint). Survivable move-1 side placements preserve the H=17..18
    # center tower in the afterstate so RL directly observes its near-zero continuation value.
    center_spans = (
        (4, 5), (4, 5), (4, 5),
        (3, 4), (5, 6),
        (3, 4, 5), (4, 5, 6),
        (4,), (5,),
    )
    added_sp_ctr = 0
    attempts = 0
    max_att_ctr = max(2000, n_sp_center * 30)
    while added_sp_ctr < n_sp_center and attempts < max_att_ctr:
        attempts += 1
        b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        well = int(rng.choice([0, 0, 0, 1, 2, 7, 8, 9]))
        u_base = float(rng.random())
        if u_base < 0.25:
            # Sparse/low flanks (0..3 rows, varied columns)
            col_h = rng.integers(0, 4, size=tp.BOARD_WIDTH)
        elif u_base < 0.70:
            # Low jagged flanks (1..6 rows)
            base_h = int(rng.integers(2, 6))
            col_h = np.clip(base_h + rng.integers(-2, 3, size=tp.BOARD_WIDTH), 0, 7)
        else:
            # Mid jagged flanks (4..9 rows)
            base_h = int(rng.integers(5, 9))
            col_h = np.clip(base_h + rng.integers(-2, 3, size=tp.BOARD_WIDTH), 1, 10)
        col_h[well] = int(rng.integers(0, min(3, max(1, int(col_h[well])))))
        span = center_spans[int(rng.integers(0, len(center_spans)))]
        t_h = int(rng.choice([15, 16, 17, 17, 18, 18, 18]))
        flat_top = rng.random() < 0.70
        for c in span:
            col_h[c] = t_h if flat_top else max(15, t_h - int(rng.integers(0, 2)))
        for c in range(tp.BOARD_WIDTH):
            h_c = int(col_h[c])
            if h_c > 0:
                b[tp.BOARD_ROWS - h_c : tp.BOARD_ROWS] |= np.uint16(1 << (9 - c))
        n_holes = int(rng.integers(0, 5))
        for _ in range(n_holes):
            c = int(rng.integers(0, tp.BOARD_WIDTH))
            if col_h[c] >= 2:
                r = int(rng.integers(tp.BOARD_ROWS - int(col_h[c]) + 1, tp.BOARD_ROWS))
                b[r] &= np.uint16(0x3FF ^ (1 << (9 - c)))
        for r in np.flatnonzero(b == 0x3FF):
            b[r] &= np.uint16(0x3FF ^ (1 << (9 - well)))
        if _add(b):
            added_sp_ctr += 1
    if added_sp_ctr < n_sp_center:
        raise RuntimeError(f"Synthetic center spire slice underfilled: {added_sp_ctr} < {n_sp_center}")

    # Slice 2: Tall near-death stacks (H=11..17, 0..6 holes, varied surfaces)
    added_sl = 0
    attempts = 0
    max_att_sl = max(1000, n_slabs * 20)
    while added_sl < n_slabs and attempts < max_att_sl:
        attempts += 1
        b = np.zeros(tp.BOARD_ROWS, dtype=np.uint16)
        well = int(rng.choice([0, 0, 0, 0, 1, 8, 9]))
        mean_h = int(rng.integers(11, 18))
        col_h = np.clip(mean_h + rng.integers(-2, 2, size=tp.BOARD_WIDTH), 5, 17)
        col_h[well] = int(rng.integers(0, min(4, mean_h - 3)))
        for c in range(tp.BOARD_WIDTH):
            h_c = int(col_h[c])
            if h_c > 0:
                b[tp.BOARD_ROWS - h_c : tp.BOARD_ROWS] |= np.uint16(1 << (9 - c))
        n_holes = int(rng.integers(0, 7))
        for _ in range(n_holes):
            c = int(rng.integers(0, tp.BOARD_WIDTH))
            if col_h[c] >= 2:
                r = int(rng.integers(tp.BOARD_ROWS - int(col_h[c]) + 1, tp.BOARD_ROWS))
                b[r] &= np.uint16(0x3FF ^ (1 << (9 - c)))
        for r in np.flatnonzero(b == 0x3FF):
            b[r] &= np.uint16(0x3FF ^ (1 << (9 - well)))
        if _add(b):
            added_sl += 1
    if added_sl < n_slabs:
        raise RuntimeError(f"Synthetic slab slice underfilled: {added_sl} < {n_slabs}")

    return out_rows, out_lines, out_prev


def save_pool_atomic(out_path: Path, rows: np.ndarray, lines: np.ndarray, prev_piece: np.ndarray, meta: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    try:
        with tmp_npz.open("wb") as f:
            np.savez_compressed(f, rows=rows, lines=lines, prev_piece=prev_piece)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_npz, out_path)
    finally:
        if tmp_npz.exists():
            tmp_npz.unlink(missing_ok=True)
    tp.atomic_json_save(meta, out_path.with_suffix(".meta.json"))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build probe-disjoint Level 18 OOD remediation start pool.")
    p.add_argument("--source-ckpt", type=str, required=True)
    p.add_argument("--seam-ckpt", type=str, required=True)
    p.add_argument("--out-path", type=str, required=True)
    p.add_argument("--rollout-games", type=int, default=120)
    p.add_argument("--n-rollout-boards", type=int, default=1500)
    p.add_argument("--n-spires", type=int, default=3000)
    p.add_argument("--n-slabs", type=int, default=1500)
    p.add_argument("--seed", type=int, default=18099)
    p.add_argument("--overwrite", action="store_true")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    validate_pool_args(args)

    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    forbidden = build_forbidden_probe_bytes()

    r0, l0, p0 = collect_exploratory_tall_boards(
        Path(args.source_ckpt).expanduser().resolve(),
        Path(args.seam_ckpt).expanduser().resolve(),
        num_games=args.rollout_games,
        target_count=args.n_rollout_boards,
        seed=args.seed,
        device=device,
        forbidden=forbidden,
    )
    seen = set(forbidden) | {b.tobytes() for b in r0}
    r12, l12, p12 = generate_synthetic_tall_and_spire_boards(
        args.n_spires, args.n_slabs, seed=args.seed + 1009, seen=seen
    )

    combined = r0 + r12
    if not combined:
        raise RuntimeError("Start pool generation produced zero boards")
    all_rows = np.stack(combined, axis=0).astype(np.uint16)
    all_lines = np.asarray(l0 + l12, dtype=np.int32)
    all_prev = np.asarray(p0 + p12, dtype=np.uint8)

    rng = np.random.default_rng(args.seed + 2027)
    perm = rng.permutation(all_rows.shape[0])
    all_rows = all_rows[perm]
    all_lines = all_lines[perm]
    all_prev = all_prev[perm]

    if not bool(np.all(all_rows[:, 0:2] == 0)):
        raise RuntimeError("Start pool contains occupied spawn rows 0..1")
    for i in range(all_rows.shape[0]):
        if all_rows[i].tobytes() in forbidden:
            raise RuntimeError(f"Probe collision detected at pool index {i}")

    rows_nz = all_rows != 0
    heights = np.where(rows_nz.any(axis=1), 20 - np.argmax(rows_nz, axis=1), 0)
    bits = ((all_rows[:, :, None] >> np.arange(9, -1, -1, dtype=np.uint16)[None, None, :]) & 1).astype(np.uint8)
    col_h = np.where(bits.any(axis=1), 20 - bits.argmax(axis=1), 0)
    narrow_ctr = (col_h[:, 4:6].max(axis=1) >= 17) & (np.maximum(col_h[:, 2], col_h[:, 7]) <= 10)
    meta = {
        "total_boards": int(all_rows.shape[0]),
        "n_rollout_boards": len(r0),
        "n_spires": args.n_spires,
        "n_slabs": args.n_slabs,
        "h_ge_12_pct": round(100.0 * float((heights >= 12).mean()), 1),
        "h_ge_14_pct": round(100.0 * float((heights >= 14).mean()), 1),
        "h_ge_16_pct": round(100.0 * float((heights >= 16).mean()), 1),
        "h_18_pct": round(100.0 * float((heights == 18).mean()), 1),
        "narrow_center_h17_18_cnt": int(narrow_ctr.sum()),
        "narrow_center_h17_18_l30_cnt": int((narrow_ctr & (all_lines <= 30)).sum()),
        "l0_43_pct": round(100.0 * float((all_lines < 44).mean()), 1),
        "l44_87_pct": round(100.0 * float(((all_lines >= 44) & (all_lines < 88)).mean()), 1),
        "l88_129_pct": round(100.0 * float((all_lines >= 88).mean()), 1),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = Path(args.out_path).expanduser().resolve()
    save_pool_atomic(out_path, all_rows, all_lines, all_prev, meta)
    v_rows, _, _ = tp.load_and_validate_start_pool(out_path, max_lines=130)
    if v_rows.shape != all_rows.shape:
        raise RuntimeError(f"Round-trip pool shape mismatch: {v_rows.shape} != {all_rows.shape}")

    print(f"[l18_ood_pool] Saved {out_path} ({meta['total_boards']:,} boards in {meta['elapsed_sec']:.1f}s)", flush=True)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
