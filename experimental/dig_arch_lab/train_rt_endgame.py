"""MPS training, SRSPN001 export, and dual-bucket OOD audit for 18f RT Endgame ConvRowTransformer."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import (
    FH_POINT_UNIT,
    OUT_OF_TB_MOVE_FLAG_SUPERVISED,
    OUT_OF_TB_MOVE_FLAG_TERMINAL,
    BoardFeatureExtractor,
    SrDigT03Dataset,
    concat_srdigt03,
    load_srdigt03,
)
from models import (
    ConvRowTransformer,
    build_model,
    count_params,
    estimate_macs_per_board,
    export_conv_row_tx_srspn001,
)

NES_STATIONARY_PROB = np.array(
    [46655.0, 47988.0, 46655.0, 47989.0, 49284.0, 49321.0, 48024.0], dtype=np.float64
) / 335916.0


def precompute_messy_mask_fh(ds: SrDigT03Dataset) -> np.ndarray:
    rows = ds.mv_after_rows
    tall = rows[:, :12].any(axis=1)
    covered = np.zeros(rows.shape[0], dtype=np.uint16)
    has_hole = np.zeros(rows.shape[0], dtype=bool)
    for r in range(20):
        row = rows[:, r] & np.uint16(0x3FF)
        has_hole |= ((~row) & covered & np.uint16(0x3FF)) != 0
        covered |= row
    return tall | has_hole


def make_ood_probe_boards() -> list[tuple[str, np.ndarray]]:
    def make_clean(h: int) -> np.ndarray:
        rows = np.zeros(20, dtype=np.uint16)
        for r in range(20 - h, 20):
            rows[r] = 0x3FE
        return rows

    def make_holed(h: int, holes: int) -> np.ndarray:
        rows = make_clean(h)
        for k in range(min(holes, h - 1)):
            r = 19 - k
            c = (k * 3) % 8
            rows[r] &= np.uint16(~(1 << (9 - c)) & 0x3FF)
        return rows

    def make_spire() -> np.ndarray:
        rows = np.zeros(20, dtype=np.uint16)
        for r in range(2, 20):
            rows[r] = 0x070
        return rows

    return [
        ("empty", np.zeros(20, dtype=np.uint16)),
        ("clean_H8", make_clean(8)),
        ("clean_H12", make_clean(12)),
        ("clean_H14", make_clean(14)),
        ("clean_H16", make_clean(16)),
        ("3hole_H12", make_holed(12, 3)),
        ("spire_H18", make_spire()),
    ]


@torch.no_grad()
def run_ood_audit(
    model: ConvRowTransformer,
    fe: BoardFeatureExtractor,
    device: torch.device,
    terminal_lines: int = 230,
    lines_list: tuple[int, ...] = (200, 210, 220, 228),
) -> dict:
    """Dual-bucket alive-vs-dead OOD monotonicity & dead-stack cap audit for FH Endgame.

    Note on NES Tetris Endgame physics:
      - `clean_H8` is a 0-hole Tetris-ready well, which legitimately beats `empty` near L=228.
      - `clean_H14` at L=228 can immediately drop an I-piece Tetris (+34,800 pts -> L=232) and
        terminate, so dead-stack caps apply to `clean_H16` & `spire_H18` at all L, and to
        `clean_H14` on L <= 220.
    """
    model.eval()
    probes = make_ood_probe_boards()
    rows_np = np.stack([p[1] for p in probes], axis=0).astype(np.int32)
    rows_t = torch.from_numpy(rows_np).to(device)
    planes = fe.extract_planes3(rows_t)

    report: dict = {"lines": {}, "passed": True, "failures": []}
    for L in lines_list:
        nl_t = torch.full((len(probes),), L, dtype=torch.int32, device=device)
        g_t = fe.extract_fh_line_context(nl_t, terminal_lines=terminal_lines)
        out = model((planes, g_t)).float().cpu().numpy()  # (P, 14) in 36k units
        line_entry = {}
        for kb in (1, 0):
            vals = {}
            for pi, (name, _) in enumerate(probes):
                ev = float(sum(NES_STATIONARY_PROB[c] * out[pi, c * 2 + kb] for c in range(7)))
                vals[name] = ev
            line_entry[f"kb{kb}"] = vals

            if not all(math.isfinite(v) for v in vals.values()):
                report["passed"] = False
                report["failures"].append(f"L={L} kb={kb} non-finite OOD probe prediction")
                continue

            alive_ref = max(vals["empty"], vals["clean_H8"])
            h16_cap = max(0.35, 0.12 * max(0.0, alive_ref))
            spire_cap = 0.35
            # Alive-vs-dead ordering: healthy clean stacks strictly above H12, H12 above H14/H16 & dead floor
            if not (vals["empty"] > vals["clean_H12"] and vals["clean_H8"] > vals["clean_H12"]):
                report["passed"] = False
                report["failures"].append(
                    f"L={L} kb={kb} alive<=H12 (empty={vals['empty']:.3f}, H8={vals['clean_H8']:.3f}, H12={vals['clean_H12']:.3f})"
                )
            if not (vals["clean_H12"] > vals["clean_H16"] and vals["clean_H14"] >= vals["clean_H16"] - 0.05):
                report["passed"] = False
                report["failures"].append(
                    f"L={L} kb={kb} high-stack decay fail (H12={vals['clean_H12']:.3f}, H14={vals['clean_H14']:.3f}, H16={vals['clean_H16']:.3f})"
                )
            if L <= 220 and not (vals["clean_H12"] > vals["clean_H14"]):
                report["passed"] = False
                report["failures"].append(
                    f"L={L} kb={kb} H12<=H14 inversion (H12={vals['clean_H12']:.3f}, H14={vals['clean_H14']:.3f})"
                )
            if not (vals["3hole_H12"] < vals["clean_H8"]):
                report["passed"] = False
                report["failures"].append(
                    f"L={L} kb={kb} 3hole_H12>=clean_H8 ({vals['3hole_H12']:.3f} vs {vals['clean_H8']:.3f})"
                )
            if vals["clean_H16"] > h16_cap or vals["spire_H18"] > spire_cap:
                report["passed"] = False
                report["failures"].append(
                    f"L={L} kb={kb} dead-cap fail (H16={vals['clean_H16']:.3f}/{h16_cap:.3f}, spire={vals['spire_H18']:.3f}/{spire_cap:.3f})"
                )
            if L <= 220 and vals["clean_H14"] > max(0.50, 0.35 * max(0.0, alive_ref)):
                report["passed"] = False
                report["failures"].append(
                    f"L={L} kb={kb} H14 cap fail (H14={vals['clean_H14']:.3f}, alive={alive_ref:.3f})"
                )
        report["lines"][str(L)] = line_entry
    return report


def print_ood_audit(report: dict) -> None:
    print(f"\n=== Dual-Bucket OOD Audit (passed={report['passed']}) ===", flush=True)
    for L_str, entry in report["lines"].items():
        for kb in (1, 0):
            v = entry[f"kb{kb}"]
            s = " ".join(f"{k}={v[k]:.3f}({v[k]*FH_POINT_UNIT/1000.0:.1f}k)" for k in v)
            print(f"  L={L_str} kb={kb}: {s}", flush=True)
    if report["failures"]:
        for f in report["failures"]:
            print(f"  [OOD FAIL] {f}", flush=True)


@torch.no_grad()
def evaluate_srdigt03(
    model: ConvRowTransformer,
    fe: BoardFeatureExtractor,
    val_ds: SrDigT03Dataset,
    messy_mask: np.ndarray,
    device: torch.device,
    batch_moves: int = 4096,
    use_bf16: bool = False,
) -> dict:
    model.eval()
    M = val_ds.total_moves
    pred_v = np.empty(M, dtype=np.float32)

    t0 = time.time()
    for start in range(0, M, batch_moves):
        end = min(M, start + batch_moves)
        rows = torch.from_numpy(val_ds.mv_after_rows[start:end].astype(np.int32)).to(device)
        nls = torch.from_numpy(val_ds.mv_next_lines[start:end]).to(device)
        h_idx = torch.from_numpy(val_ds.mv_head_idx[start:end]).to(device)
        inp = fe.extract_planes3_and_line(rows, nls, terminal_lines=val_ds.terminal_lines)
        if use_bf16 and device.type == "mps":
            with torch.autocast("mps", dtype=torch.bfloat16):
                out = model(inp)
        else:
            out = model(inp)
        pv = out.float().gather(1, h_idx.unsqueeze(1)).squeeze(1)
        pred_v[start:end] = pv.cpu().numpy()
    if device.type == "mps":
        torch.mps.synchronize()
    eval_sec = time.time() - t0

    sup = (val_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0
    err = pred_v - val_ds.mv_cont_bellman
    sup_err = err[sup]
    messy_err = err[sup & messy_mask]

    is_term = (val_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0
    pred_v_rt = np.where(is_term, 0.0, np.maximum(0.0, pred_v))
    pred_q_rt = val_ds.mv_reward + pred_v_rt
    true_q = val_ds.mv_q_bellman

    N = val_ds.num_decisions
    offsets = val_ds.dec_move_offset
    counts = val_ds.dec_move_count
    tiers = val_ds.dec_crisis_tier
    lines = val_ds.dec_lines

    regrets = np.empty(N, dtype=np.float64)
    top1 = np.empty(N, dtype=bool)
    has_sig = np.empty(N, dtype=bool)
    for i in range(N):
        s = offsets[i]
        e = s + counts[i]
        tq = true_q[s:e]
        best_q = float(tq.max())
        min_q = float(tq.min())
        has_sig[i] = (e - s >= 2) and (best_q > min_q + 1e-6) and (val_ds.dec_reserved0[i] == 0)
        idx = int(np.argmax(pred_q_rt[s:e]))
        reg = max(0.0, best_q - float(tq[idx]))
        regrets[i] = reg
        top1[i] = reg <= 1e-5

    sig = has_sig
    r_sig = regrets[sig]
    metrics = {
        "n_decisions": int(sig.sum()),
        "top1_acc": float(np.mean(top1[sig])) if sig.any() else 0.0,
        "mean_q_regret_u": float(np.mean(r_sig)) if sig.any() else 0.0,
        "mean_q_regret_pts": float(np.mean(r_sig) * FH_POINT_UNIT) if sig.any() else 0.0,
        "cont_mae_pts": float(np.mean(np.abs(sup_err)) * FH_POINT_UNIT) if sup_err.size else 0.0,
        "cont_bias_pts": float(np.mean(sup_err) * FH_POINT_UNIT) if sup_err.size else 0.0,
        "messy_mae_pts": float(np.mean(np.abs(messy_err)) * FH_POINT_UNIT) if messy_err.size else 0.0,
        "messy_bias_pts": float(np.mean(messy_err) * FH_POINT_UNIT) if messy_err.size else 0.0,
        "messy_p95_pts": float(np.percentile(messy_err, 95) * FH_POINT_UNIT) if messy_err.size else 0.0,
        "eval_boards_per_sec": float(M / max(eval_sec, 1e-6)),
    }
    for t in (1, 2, 3, 4):
        tm = sig & (tiers == t)
        if tm.any():
            metrics[f"t{t}_top1"] = float(np.mean(top1[tm]))
            metrics[f"t{t}_regret_pts"] = float(np.mean(regrets[tm]) * FH_POINT_UNIT)
    for lo, hi in ((200, 209), (210, 219), (220, 229)):
        dm = sig & (lines >= lo) & (lines <= hi)
        if dm.any():
            metrics[f"L{lo}_{hi}_top1"] = float(np.mean(top1[dm]))
            metrics[f"L{lo}_{hi}_regret_pts"] = float(np.mean(regrets[dm]) * FH_POINT_UNIT)
    return metrics


def make_decision_batches_fh(ds: SrDigT03Dataset, batch_decisions: int, rng: np.random.Generator):
    N = ds.num_decisions
    perm = rng.permutation(N)
    offsets = ds.dec_move_offset
    counts = ds.dec_move_count
    batches = []
    for start in range(0, N, batch_decisions):
        d_idx = perm[start : start + batch_decisions]
        d_cnt = counts[d_idx]
        d_off = offsets[d_idx]
        total_m = int(d_cnt.sum())
        mv_idx = np.empty(total_m, dtype=np.int64)
        dec_pos = np.empty(total_m, dtype=np.int64)
        slot_pos = np.empty(total_m, dtype=np.int64)
        pos = 0
        for b, (o, c) in enumerate(zip(d_off, d_cnt)):
            mv_idx[pos : pos + c] = np.arange(o, o + c, dtype=np.int64)
            dec_pos[pos : pos + c] = b
            slot_pos[pos : pos + c] = np.arange(c, dtype=np.int64)
            pos += c
        batches.append((mv_idx, dec_pos, slot_pos, d_cnt, d_idx))
    return batches


def atomic_torch_save(obj: dict, path: Path) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(obj, tmp)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(obj: dict, path: Path) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(obj, indent=2))
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def export_parity_fixture(out_dir: Path, seed: int = 42) -> None:
    """Exports a deterministic conv_row_tx_rt_eg SRSPN001 + 64 boards + fp32 PyTorch ref outputs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_model("conv_row_tx_rt_eg")
    fe = BoardFeatureExtractor()
    rng = np.random.default_rng(seed)
    B = 64
    boards = np.zeros((B, 20), dtype=np.uint16)
    for b in range(B):
        h = int(rng.integers(0, 18))
        for r in range(20 - h, 20):
            boards[b, r] = np.uint16(rng.integers(1, 0x3FF))
    nls = rng.integers(200, 230, size=(B,), dtype=np.int32)
    rows_t = torch.from_numpy(boards.astype(np.int32))
    nls_t = torch.from_numpy(nls)

    model.train()
    for _ in range(3):
        _ = model(fe.extract_planes3_and_line(rows_t, nls_t, 230))
    model.eval()

    with torch.no_grad():
        ref = model(fe.extract_planes3_and_line(rows_t, nls_t, 230)).float().numpy().astype("<f4")

    spn_path = out_dir / "parity_model.spn.bin"
    export_conv_row_tx_srspn001(model, spn_path)
    (out_dir / "parity_boards.bin").write_bytes(boards.astype("<u2").tobytes())
    (out_dir / "parity_nls.bin").write_bytes(nls.astype("<i4").tobytes())
    (out_dir / "parity_ref.bin").write_bytes(ref.tobytes())
    print(
        f"Exported parity fixture to {out_dir} | params={count_params(model):,} "
        f"| MACs={estimate_macs_per_board(model, fe.extract_planes3_and_line(rows_t[:1], nls_t[:1], 230)):,}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-parity-dir", type=str, default="")
    ap.add_argument("--train", type=str, nargs="*", default=[])
    ap.add_argument("--val", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="experimental/das_tablebase/data/rt18")
    ap.add_argument("--save-name", type=str, default="conv_row_tx_rt_eg_r1")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-decisions", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-weight", type=float, default=1.0)
    ap.add_argument("--rank-weight", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=62000001)
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()

    if args.export_parity_dir:
        if args.train or args.val:
            raise SystemExit("Error: --export-parity-dir is mutually exclusive with --train/--val")
        export_parity_fixture(Path(args.export_parity_dir), seed=args.seed)
        return

    if not args.train or not args.val:
        raise SystemExit("Error: provide --train and --val (or --export-parity-dir)")
    if args.epochs <= 0 or args.batch_decisions <= 0 or not (math.isfinite(args.lr) and args.lr > 0.0):
        raise SystemExit("Error: --epochs, --batch-decisions, and --lr must be finite and > 0")
    if (
        not math.isfinite(args.weight_decay)
        or args.weight_decay < 0.0
        or not math.isfinite(args.val_weight)
        or args.val_weight < 0.0
        or not math.isfinite(args.rank_weight)
        or args.rank_weight < 0.0
        or (args.val_weight + args.rank_weight) <= 0.0
        or not (math.isfinite(args.temperature) and args.temperature > 0.0)
    ):
        raise SystemExit("Error: invalid loss/regularization hyperparameters")

    val_resolved = Path(args.val).resolve()
    for tp in args.train:
        if Path(tp).resolve() == val_resolved:
            raise SystemExit(f"Error: --val aliases --train path: {tp}")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    train_parts = [load_srdigt03(p) for p in args.train]
    train_ds = concat_srdigt03(train_parts)
    val_ds = load_srdigt03(args.val)
    if (
        train_ds.play_mode,
        train_ds.level,
        train_ds.rng_mode,
        train_ds.num_das_buckets,
        train_ds.rt_frames,
        train_ds.min_lines,
        train_ds.max_lines,
        train_ds.terminal_lines,
    ) != (
        val_ds.play_mode,
        val_ds.level,
        val_ds.rng_mode,
        val_ds.num_das_buckets,
        val_ds.rt_frames,
        val_ds.min_lines,
        val_ds.max_lines,
        val_ds.terminal_lines,
    ):
        raise SystemExit("Error: train and val SRDIGT03 regime metadata mismatch")

    messy_val = precompute_messy_mask_fh(val_ds)
    n_rank_dec = int(((train_ds.dec_reserved0 == 0) & (train_ds.dec_move_count >= 2)).sum())
    print(
        f"Loaded train: {train_ds.num_decisions:,} dec / {train_ds.total_moves:,} moves "
        f"(rank_enabled={n_rank_dec:,}, val_only={train_ds.num_decisions - n_rank_dec:,})",
        flush=True,
    )
    print(
        f"Loaded val:   {val_ds.num_decisions:,} dec / {val_ds.total_moves:,} moves | device={device}",
        flush=True,
    )

    fe = BoardFeatureExtractor().to(device)
    model = build_model("conv_row_tx_rt_eg").to(device)
    assert isinstance(model, ConvRowTransformer)

    term_l = int(val_ds.terminal_lines)
    s_rows = torch.from_numpy(val_ds.mv_after_rows[:16].astype(np.int32)).to(device)
    s_nls = torch.from_numpy(val_ds.mv_next_lines[:16]).to(device)
    n_params = count_params(model)
    macs = estimate_macs_per_board(model, fe.extract_planes3_and_line(s_rows, s_nls, term_l))
    print(
        f"Model conv_row_tx_rt_eg | params={n_params:,} | MACs/board={macs:,} | "
        f"valW={args.val_weight} rankW={args.rank_weight} T={args.temperature} "
        f"epochs={args.epochs} lr={args.lr} bf16={args.bf16}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_ep = math.ceil(train_ds.num_decisions / args.batch_decisions)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(1, min(steps_per_ep, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Pre-upload the compact ~44 MB dataset tensors to device once to eliminate per-batch host copies
    t_rows_all = torch.from_numpy(train_ds.mv_after_rows.astype(np.int32)).to(device)
    t_nls_all = torch.from_numpy(train_ds.mv_next_lines).to(device)
    t_head_all = torch.from_numpy(train_ds.mv_head_idx).to(device)
    t_cont_all = torch.from_numpy(train_ds.mv_cont_bellman).to(device)
    t_sup_all = torch.from_numpy(
        ((train_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0).astype(np.float32)
    ).to(device)
    use_rank = args.rank_weight > 0.0
    if use_rank:
        t_rew_all = torch.from_numpy(train_ds.mv_reward).to(device)
        t_q_all = torch.from_numpy(train_ds.mv_q_bellman).to(device)
        t_term_all = torch.from_numpy((train_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0).to(
            device
        )
        t_rank_en_all = torch.from_numpy(
            ((train_ds.dec_reserved0 == 0) & (train_ds.dec_move_count >= 2)).astype(np.float32)
        ).to(device)
    else:
        t_rew_all = t_q_all = t_term_all = t_rank_en_all = None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / f"{args.save_name}.pt"
    spn_path = out_dir / f"{args.save_name}.spn.bin"
    json_path = out_dir / f"{args.save_name}_metrics.json"

    inv_t = 1.0 / float(args.temperature)
    best_regret = float("inf")
    best_metrics: dict = {}
    best_ep = 0
    history = []

    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        batches = make_decision_batches_fh(train_ds, args.batch_decisions, rng)
        ep_vloss_t = torch.zeros((), device=device)
        ep_rloss_t = torch.zeros((), device=device)

        for mv_idx, dec_pos, slot_pos, d_cnt, d_idx in batches:
            mv_t = torch.from_numpy(mv_idx).to(device)
            rows_b = t_rows_all[mv_t]
            nls_b = t_nls_all[mv_t]
            head_b = t_head_all[mv_t]
            cont_b = t_cont_all[mv_t]
            sup_b = t_sup_all[mv_t]

            inp = fe.extract_planes3_and_line(rows_b, nls_b, terminal_lines=term_l)
            optimizer.zero_grad(set_to_none=True)

            if args.bf16 and device.type == "mps":
                with torch.autocast("mps", dtype=torch.bfloat16):
                    pred_all, logits_all = model.forward_with_logits(inp)
            else:
                pred_all, logits_all = model.forward_with_logits(inp)

            pred_all = pred_all.float()
            logits_all = logits_all.float()
            pv = pred_all.gather(1, head_b.unsqueeze(1)).squeeze(1)
            lg = logits_all.gather(
                1, head_b.view(-1, 1, 1).expand(-1, 1, model.hl_num_bins)
            ).squeeze(1)

            sup_denom = sup_b.sum().clamp(min=1.0)
            target_p = model.head.target_probs(cont_b)
            log_p = F.log_softmax(lg, dim=-1)
            hl_ce = -(target_p * log_p).sum(dim=-1)
            v_loss = (hl_ce * sup_b).sum() / sup_denom

            r_loss = torch.zeros((), device=device)
            if use_rank:
                B_dec = len(d_cnt)
                max_m = int(d_cnt.max())
                dec_pos_t = torch.from_numpy(dec_pos).to(device)
                slot_pos_t = torch.from_numpy(slot_pos).to(device)
                d_idx_t = torch.from_numpy(d_idx).to(device)
                rew_b = t_rew_all[mv_t]
                q_true_b = t_q_all[mv_t]
                term_b = t_term_all[mv_t]
                rank_en_t = t_rank_en_all[d_idx_t]

                pred_q = rew_b + torch.where(term_b, torch.zeros_like(pv), pv)
                q_pred_mat = torch.full((B_dec, max_m), -1e9, device=device)
                q_true_mat = torch.full((B_dec, max_m), -1e9, device=device)
                q_pred_mat[dec_pos_t, slot_pos_t] = pred_q
                q_true_mat[dec_pos_t, slot_pos_t] = q_true_b

                valid_mask = torch.zeros((B_dec, max_m), dtype=torch.bool, device=device)
                valid_mask[dec_pos_t, slot_pos_t] = True
                q_max = torch.where(valid_mask, q_true_mat, torch.full_like(q_true_mat, -1e9)).max(dim=1).values
                q_min = torch.where(valid_mask, q_true_mat, torch.full_like(q_true_mat, 1e9)).min(dim=1).values
                sig_mask = ((q_max - q_min) > 1e-5).to(torch.float32) * rank_en_t
                p_true = F.softmax(q_true_mat * inv_t, dim=1)
                p_true = torch.where(valid_mask, p_true, torch.zeros_like(p_true))
                log_p_pred = F.log_softmax(q_pred_mat * inv_t, dim=1)
                log_p_pred = torch.where(valid_mask, log_p_pred, torch.zeros_like(log_p_pred))
                ce_dec = -(p_true * log_p_pred).sum(dim=1)
                r_loss = (ce_dec * sig_mask).sum() / sig_mask.sum().clamp(min=1.0)

            loss = args.val_weight * v_loss + args.rank_weight * r_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            ep_vloss_t = ep_vloss_t + v_loss.detach()
            ep_rloss_t = ep_rloss_t + r_loss.detach()

        if device.type == "mps":
            torch.mps.synchronize()
        ep_sec = time.time() - t_ep
        ep_vloss = float(ep_vloss_t.item()) / max(1, len(batches))
        ep_rloss = float(ep_rloss_t.item()) / max(1, len(batches))

        val_m = evaluate_srdigt03(model, fe, val_ds, messy_val, device, use_bf16=False)
        val_m["epoch"] = ep
        val_m["train_vloss"] = ep_vloss
        val_m["train_rloss"] = ep_rloss
        val_m["ep_sec"] = ep_sec
        history.append(val_m)

        marker = ""
        if math.isfinite(val_m["mean_q_regret_pts"]) and val_m["mean_q_regret_pts"] < best_regret:
            best_regret = val_m["mean_q_regret_pts"]
            best_metrics = dict(val_m)
            best_ep = ep
            atomic_torch_save(
                {
                    "model_name": "conv_row_tx_rt_eg",
                    "epoch": ep,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "val_metrics": best_metrics,
                    "args": vars(args),
                },
                pt_path,
            )
            marker = " *BEST*"

        print(
            f"  ep {ep:2d}/{args.epochs} ({ep_sec:4.1f}s) | vL={ep_vloss:.4f} "
            f"rL={ep_rloss:.4f} | top1={val_m['top1_acc']*100:.2f}% "
            f"reg={val_m['mean_q_regret_pts']:.0f}pts | mae={val_m['cont_mae_pts']:.0f} "
            f"bias={val_m['cont_bias_pts']:+.0f} | messyP95={val_m['messy_p95_pts']:+.0f} "
            f"| L220={val_m.get('L220_229_top1', 0.0)*100:.1f}%{marker}",
            flush=True,
        )

    if best_ep == 0:
        raise SystemExit("Error: no finite validation checkpoint produced during training")

    # Load best checkpoint and run mandatory dual-bucket OOD gate BEFORE exporting SRSPN001
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    ood_report = run_ood_audit(model, fe, device, terminal_lines=term_l)
    print_ood_audit(ood_report)

    exported_spn = ""
    if ood_report["passed"]:
        export_conv_row_tx_srspn001(
            model,
            spn_path,
            value_scale=FH_POINT_UNIT,
            finite_horizon=True,
            das_k2=True,
            min_lines=train_ds.min_lines,
            terminal_lines=train_ds.terminal_lines,
        )
        exported_spn = str(spn_path)
    else:
        spn_path.unlink(missing_ok=True)

    summary = {
        "save_name": args.save_name,
        "best_epoch": best_ep,
        "best_metrics": best_metrics,
        "ood_audit": ood_report,
        "total_sec": time.time() - t_start,
        "spn_path": exported_spn,
        "pt_path": str(pt_path),
        "history": history,
    }
    atomic_write_json(summary, json_path)

    if not ood_report["passed"]:
        print(
            f"\nHALT {args.save_name}: OOD gate FAILED (saved {pt_path} and {json_path}, "
            f"skipped SRSPN001 export)",
            flush=True,
        )
        raise SystemExit(2)

    print(
        f"\nDONE {args.save_name} in {(time.time() - t_start)/60.0:.2f}m | "
        f"best_ep={best_ep} top1={best_metrics['top1_acc']*100:.2f}% "
        f"reg={best_metrics['mean_q_regret_pts']:.0f}pts | ood_pass=True "
        f"| exported -> {spn_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
