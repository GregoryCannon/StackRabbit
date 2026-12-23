#!/usr/bin/env python3
"""MPS trainer for stationary 18f RT ConvRowTransformer (K=2, 14 heads, global_dim=0).

Trains on stop-at-core CRN SRDIGT02 datasets + clean/dead value-only anchors using
HL-Gauss (60 bins, [-0.5, 9.5]) + decision-level Boltzmann ranking loss, audits
dual-bucket stationary OOD probes, and exports SRSPN001 (value_scale=1.0, das_k2=True).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import (  # noqa: E402
    OUT_OF_TB_MOVE_FLAG_SUPERVISED,
    OUT_OF_TB_MOVE_FLAG_TERMINAL,
    BoardFeatureExtractor,
    SrDigT02Dataset,
    concat_srdigt02,
    load_srdigt02,
)
from models import (  # noqa: E402
    ConvRowTransformer,
    count_params,
    estimate_macs_per_board,
    export_conv_row_tx_srspn001,
)

NES_STATIONARY_PROB = np.array(
    [46655, 47988, 46655, 47989, 49284, 49321, 48024],
    dtype=np.float64,
) / 335916.0


def build_stationary_ood_probes() -> list[tuple[str, np.ndarray]]:
    """Canonical dual-bucket stationary OOD boards (exact match to C++ probes)."""
    probes: list[tuple[str, np.ndarray]] = []
    probes.append(("empty", np.zeros(20, dtype=np.uint16)))
    for h in (8, 12, 14, 16, 18):
        rows = np.zeros(20, dtype=np.uint16)
        for r in range(20 - h, 20):
            rows[r] = 0x3FE  # clean right well col 9
        probes.append((f"clean_H{h}", rows))
    rows_3h = np.zeros(20, dtype=np.uint16)
    for r in range(8, 20):
        rows_3h[r] = 0x3FE
    for k in range(3):
        r = 19 - k
        c = (k * 3) % 8
        rows_3h[r] &= ~(1 << (9 - c)) & 0x3FF
    probes.append(("3hole_H12", rows_3h))
    rows_spire = np.zeros(20, dtype=np.uint16)
    for r in range(2, 20):
        rows_spire[r] = 0x070  # 3-wide center spire cols 3..5 (exact C++ canonical probe)
    probes.append(("spire_H18", rows_spire))
    return probes


def precompute_messy_mask(ds: SrDigT02Dataset) -> np.ndarray:
    """Boolean mask of moves with max_h >= 12 or >= 4 holes."""
    rows = ds.mv_after_rows  # (M, 20) uint16
    nz = rows != 0
    has_any = nz.any(axis=1)
    first_nz = nz.argmax(axis=1)
    max_h = np.where(has_any, 20 - first_nz, 0)
    col_bits = np.bitwise_or.accumulate(rows, axis=1)
    holes_mask = col_bits & (~rows & 0x3FF)
    lut = np.array([bin(i).count("1") for i in range(1024)], dtype=np.int32)
    num_holes = lut[holes_mask].sum(axis=1)
    return (max_h >= 12) | (num_holes >= 4)


@torch.no_grad()
def run_ood_audit_stationary(
    model: ConvRowTransformer,
    fe: BoardFeatureExtractor,
    device: torch.device,
    expected_empty_val: float,
) -> dict:
    """Audits stationary dual-bucket OOD probes across both DAS buckets kb in {0, 1}."""
    model.eval()
    probes = build_stationary_ood_probes()
    rows_arr = np.stack([p[1] for p in probes], axis=0).astype(np.int32)
    rows_t = torch.from_numpy(rows_arr).to(device)
    out = model(fe.extract_planes3(rows_t)).float().cpu().numpy()  # (P, 14)

    by_bucket: dict[int, dict[str, float]] = {0: {}, 1: {}}
    for pi, (name, _) in enumerate(probes):
        for kb in (0, 1):
            vals = np.array([out[pi, p * 2 + kb] for p in range(7)], dtype=np.float64)
            by_bucket[kb][name] = float(np.dot(NES_STATIONARY_PROB, vals))

    failures: list[str] = []
    if not np.all(np.isfinite(out)):
        failures.append("Non-finite OOD predictions")
    for kb in (0, 1):
        v = by_bucket[kb]
        if not (v["empty"] > v["clean_H12"]):
            failures.append(f"kb={kb}: empty={v['empty']:.3f} <= clean_H12={v['clean_H12']:.3f}")
        if not (v["clean_H8"] > v["clean_H12"] > v["clean_H14"] >= v["clean_H16"] - 0.05):
            failures.append(
                f"kb={kb}: non-monotonic clean H8={v['clean_H8']:.3f} H12={v['clean_H12']:.3f} "
                f"H14={v['clean_H14']:.3f} H16={v['clean_H16']:.3f}"
            )
        if not (v["3hole_H12"] < v["clean_H8"]):
            failures.append(
                f"kb={kb}: 3hole_H12={v['3hole_H12']:.3f} >= clean_H8={v['clean_H8']:.3f}"
            )
        if v["clean_H16"] > 0.75:
            failures.append(f"kb={kb}: clean_H16={v['clean_H16']:.3f} > 0.75")
        if v["clean_H18"] > 0.35:
            failures.append(f"kb={kb}: clean_H18={v['clean_H18']:.3f} > 0.35")
        if v["spire_H18"] > 0.35:
            failures.append(f"kb={kb}: spire_H18={v['spire_H18']:.3f} > 0.35")
    if abs(by_bucket[1]["empty"] - expected_empty_val) > 0.50:
        failures.append(
            f"kb=1 empty={by_bucket[1]['empty']:.3f} deviates from target {expected_empty_val:.3f}"
        )
    if by_bucket[0]["empty"] > by_bucket[1]["empty"] + 0.15:
        failures.append(
            f"empty DAS inverted: kb=0 ({by_bucket[0]['empty']:.3f}) > kb=1 ({by_bucket[1]['empty']:.3f})"
        )
    return {"passed": len(failures) == 0, "failures": failures, "by_bucket": by_bucket}


def print_ood_audit(report: dict) -> None:
    status = "PASS" if report["passed"] else "FAIL"
    print(f"\n=== Stationary Dual-Bucket OOD Audit: {status} ===", flush=True)
    for kb in (1, 0):
        v = report["by_bucket"][kb]
        s = " ".join(f"{k}={v[k]:.4f}" for k in v)
        print(f"  kb={kb}: {s}", flush=True)
    for f in report["failures"]:
        print(f"  [OOD FAIL] {f}", flush=True)


@torch.no_grad()
def evaluate_srdigt02(
    model: ConvRowTransformer,
    fe: BoardFeatureExtractor,
    val_ds: SrDigT02Dataset,
    val_rows_t: torch.Tensor,
    val_heads_t: torch.Tensor,
    messy_mask: np.ndarray,
    batch_moves: int = 4096,
) -> dict:
    model.eval()
    M = val_ds.total_moves
    pred_cont = np.empty(M, dtype=np.float32)

    for b0 in range(0, M, batch_moves):
        b1 = min(M, b0 + batch_moves)
        out = model(fe.extract_planes3(val_rows_t[b0:b1])).float()
        pv = out.gather(1, val_heads_t[b0:b1].unsqueeze(1)).squeeze(1)
        pred_cont[b0:b1] = pv.cpu().numpy()

    sup = (val_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0
    term = (val_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0
    pred_q = val_ds.mv_reward + val_ds.mv_disc * np.where(term, 0.0, np.maximum(0.0, pred_cont))
    err = pred_cont - val_ds.mv_cont_bellman

    sup_err = err[sup]
    messy_sup = sup & messy_mask
    messy_err = err[messy_sup] if np.any(messy_sup) else sup_err

    n_sig = 0
    top1_hits = 0
    regret_sum = 0.0
    tier_sig: dict[int, int] = {}
    tier_top1: dict[int, int] = {}
    tier_reg: dict[int, float] = {}

    for di in range(val_ds.num_decisions):
        cnt = int(val_ds.dec_move_count[di])
        if cnt <= 1:
            continue
        off = int(val_ds.dec_move_offset[di])
        qt = val_ds.mv_q_bellman[off : off + cnt]
        qp = pred_q[off : off + cnt]
        q_max = float(qt.max())
        q_min = float(qt.min())
        if q_max - q_min <= 1e-5:
            continue
        n_sig += 1
        pick = int(np.argmax(qp))
        reg = q_max - float(qt[pick])
        regret_sum += reg
        hit = 1 if reg <= 1e-4 else 0
        top1_hits += hit
        t = int(val_ds.dec_crisis_tier[di])
        tier_sig[t] = tier_sig.get(t, 0) + 1
        tier_top1[t] = tier_top1.get(t, 0) + hit
        tier_reg[t] = tier_reg.get(t, 0.0) + reg

    metrics = {
        "n_signal_dec": n_sig,
        "top1_acc": top1_hits / max(1, n_sig),
        "mean_q_regret": regret_sum / max(1, n_sig),
        "cont_mae": float(np.mean(np.abs(sup_err))) if sup_err.size > 0 else 0.0,
        "cont_bias": float(np.mean(sup_err)) if sup_err.size > 0 else 0.0,
        "messy_p95": float(np.percentile(messy_err, 95)) if messy_err.size > 0 else 0.0,
    }
    for t in sorted(tier_sig):
        metrics[f"T{t}_top1"] = tier_top1[t] / max(1, tier_sig[t])
        metrics[f"T{t}_reg"] = tier_reg[t] / max(1, tier_sig[t])
    return metrics


def make_decision_batches(
    dec_move_offset: np.ndarray,
    dec_move_count: np.ndarray,
    total_moves: int,
    max_batch_moves: int,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, int, int]]:
    """Packs shuffled decisions into fixed-length padded move batches + compact rank-only indices.

    Padded move slots are filled with uniform random real moves from the dataset (masked to 0.0
    in loss) so BatchNorm2d batch/running stats remain unbiased i.i.d. at fixed shape max_batch_moves.
    """
    order = rng.permutation(len(dec_move_count))
    counts = dec_move_count[order]
    offsets = dec_move_offset[order]

    batches = []
    n_dec = len(order)
    i = 0
    while i < n_dec:
        # Greedily group decisions up to max_batch_moves (always taking at least 1 decision).
        mv_sum = int(counts[i])
        j = i + 1
        while j < n_dec and mv_sum + int(counts[j]) <= max_batch_moves:
            mv_sum += int(counts[j])
            j += 1

        b_cnts = counts[i:j]
        b_offs = offsets[i:j]
        # Vectorized move index expansion: off[d] + (0..cnt[d]-1)
        rep_offs = np.repeat(b_offs, b_cnts)
        rep_starts = np.repeat(np.cumsum(b_cnts) - b_cnts, b_cnts)
        mv_local = np.arange(mv_sum, dtype=np.int64) - rep_starts
        mv_idx = rep_offs + mv_local

        # Pad to fixed max_batch_moves with uniform random real moves so BatchNorm2d stats stay
        # unbiased i.i.d. (sup_b zeros padded slots in v_loss and rank_mv_pos stays < mv_sum).
        if mv_sum < max_batch_moves:
            mv_idx_padded = np.empty(max_batch_moves, dtype=np.int64)
            mv_idx_padded[:mv_sum] = mv_idx
            mv_idx_padded[mv_sum:] = rng.integers(
                0, total_moves, size=max_batch_moves - mv_sum, dtype=np.int64
            )
        else:
            mv_idx_padded = mv_idx

        # Compact ranking coordinates strictly for multi-move decisions (cnt > 1), bucketed by 32.
        multi_mask = b_cnts > 1
        n_rank_dec = int(multi_mask.sum())
        if n_rank_dec > 0:
            dec_starts = np.cumsum(b_cnts) - b_cnts
            r_cnts = b_cnts[multi_mask]
            r_starts = dec_starts[multi_mask]
            r_tot = int(r_cnts.sum())
            r_local_starts = np.repeat(np.cumsum(r_cnts) - r_cnts, r_cnts)
            rank_slot_pos = np.arange(r_tot, dtype=np.int64) - r_local_starts
            rank_mv_pos = np.repeat(r_starts, r_cnts) + rank_slot_pos
            rank_dec_pos = np.repeat(np.arange(n_rank_dec, dtype=np.int64), r_cnts)
            raw_max_m = int(r_cnts.max())
            rank_max_m = max(64, ((raw_max_m + 15) // 16) * 16)
            rank_dec_cap = ((n_rank_dec + 31) // 32) * 32
        else:
            rank_mv_pos = np.empty(0, dtype=np.int64)
            rank_dec_pos = np.empty(0, dtype=np.int64)
            rank_slot_pos = np.empty(0, dtype=np.int64)
            rank_max_m = 0
            rank_dec_cap = 0

        batches.append(
            (mv_idx_padded, mv_sum, rank_mv_pos, rank_dec_pos, rank_slot_pos, rank_dec_cap, rank_max_m)
        )
        i = j
    return batches


def atomic_torch_save(obj: dict, path: Path) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(obj, tmp)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(obj: dict, path: Path) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=2) + "\n")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def validate_cli_args(args: argparse.Namespace) -> list[str]:
    train_paths = [p.strip() for p in args.train.split(",") if p.strip()]
    if not train_paths:
        raise SystemExit("Error: --train must specify at least one SRDIGT02 file")
    if "/" in args.save_name or "\\" in args.save_name or not args.save_name.strip():
        raise SystemExit(f"Error: invalid --save-name '{args.save_name}'")
    val_resolved = Path(args.val).resolve()
    for tp in train_paths:
        if Path(tp).resolve() == val_resolved:
            raise SystemExit(f"Error: --val aliases training path '{tp}'")
    if args.epochs <= 0:
        raise SystemExit("Error: --epochs must be > 0")
    if args.batch_moves <= 0:
        raise SystemExit("Error: --batch-moves must be > 0")
    for name in ("lr", "min_lr", "weight_decay", "val_weight", "rank_weight", "temp", "hl_v_min", "hl_v_max", "expected_empty"):
        v = getattr(args, name)
        if not math.isfinite(v):
            raise SystemExit(f"Error: --{name.replace('_', '-')} must be finite")
    if args.lr <= 0.0 or args.min_lr < 0.0 or args.min_lr > args.lr:
        raise SystemExit("Error: require 0 <= --min-lr <= --lr and --lr > 0")
    if args.weight_decay < 0.0:
        raise SystemExit("Error: --weight-decay must be >= 0")
    if args.val_weight < 0.0 or args.rank_weight < 0.0 or (args.val_weight == 0.0 and args.rank_weight == 0.0):
        raise SystemExit("Error: --val-weight and --rank-weight must be >= 0 with sum > 0")
    if args.temp <= 0.0:
        raise SystemExit("Error: --temp must be > 0")
    if args.hl_v_max <= args.hl_v_min:
        raise SystemExit("Error: --hl-v-max must exceed --hl-v-min")
    return train_paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="Comma-separated SRDIGT02 training paths")
    ap.add_argument("--val", required=True, help="Disjoint SRDIGT02 validation path")
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--save-name", required=True)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-moves", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-weight", type=float, default=1.0)
    ap.add_argument("--rank-weight", type=float, default=1.5)
    ap.add_argument("--temp", type=float, default=0.25)
    ap.add_argument("--hl-v-min", type=float, default=-0.5)
    ap.add_argument("--hl-v-max", type=float, default=9.5)
    ap.add_argument("--expected-empty", type=float, default=6.94)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()

    train_paths = validate_cli_args(args)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    train_ds = concat_srdigt02([load_srdigt02(p) for p in train_paths])
    val_ds = load_srdigt02(args.val)
    if train_ds.play_mode != 0 or train_ds.num_das_buckets != 2:
        raise SystemExit(
            f"Expected NB K=2 SRDIGT02, got play_mode={train_ds.play_mode}, K={train_ds.num_das_buckets}"
        )
    if (
        val_ds.play_mode != train_ds.play_mode
        or val_ds.num_das_buckets != train_ds.num_das_buckets
        or val_ds.level != train_ds.level
        or val_ds.rng_mode != train_ds.rng_mode
        or val_ds.discount_mode != train_ds.discount_mode
        or val_ds.input_speed != train_ds.input_speed
        or abs(val_ds.gamma - train_ds.gamma) > 1e-9
    ):
        raise SystemExit(
            "Error: train/val SRDIGT02 regime mismatch "
            f"(train L{train_ds.level} g={train_ds.gamma} vs val L{val_ds.level} g={val_ds.gamma})"
        )

    messy_val = precompute_messy_mask(val_ds)
    val_rows_t = torch.from_numpy(val_ds.mv_after_rows.astype(np.int32)).to(device)
    val_heads_t = torch.from_numpy(val_ds.mv_head_idx).to(device)

    fe = BoardFeatureExtractor().to(device)
    model = ConvRowTransformer(
        in_channels=3,
        stem_channels=32,
        d_model=128,
        nhead=4,
        ffn_dim=256,
        num_layers=4,
        use_hlgauss=True,
        global_dim=0,
        hl_num_bins=60,
        hl_v_min=args.hl_v_min,
        hl_v_max=args.hl_v_max,
        num_heads=14,
    ).to(device)

    sample_x = fe.extract_planes3(val_rows_t[:1])
    macs_m = estimate_macs_per_board(model, sample_x) / 1e6
    print(
        f"=== Train Stationary 18f RT ConvRowTransformer ({args.save_name}) ===\n"
        f"  device={device} bf16={args.bf16} params={count_params(model):,} "
        f"MACs/bd={macs_m:.2f}M\n"
        f"  train={train_ds.num_decisions:,} dec / {train_ds.total_moves:,} moves | "
        f"val={val_ds.num_decisions:,} dec / {val_ds.total_moves:,} moves\n"
        f"  hl=[{args.hl_v_min}, {args.hl_v_max}] bins=60 | valW={args.val_weight} "
        f"rankW={args.rank_weight} T={args.temp} lr={args.lr}->{args.min_lr}",
        flush=True,
    )

    t_rows_all = torch.from_numpy(train_ds.mv_after_rows.astype(np.int32)).to(device)
    t_head_all = torch.from_numpy(train_ds.mv_head_idx).to(device)
    t_cont_all = torch.from_numpy(train_ds.mv_cont_bellman).to(device)
    t_sup_all = torch.from_numpy(
        ((train_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0).astype(np.float32)
    ).to(device)
    t_rew_all = torch.from_numpy(train_ds.mv_reward).to(device)
    t_disc_all = torch.from_numpy(train_ds.mv_disc).to(device)
    t_q_all = torch.from_numpy(train_ds.mv_q_bellman).to(device)
    t_term_all = torch.from_numpy((train_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0).to(device)

    rng = np.random.default_rng(args.seed)
    est_batches_per_ep = max(1, math.ceil(train_ds.total_moves / max(1, args.batch_moves)))
    total_steps = max(1, est_batches_per_ep * args.epochs)
    min_lr_ratio = args.min_lr / args.lr
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int) -> float:
        prog = min(1.0, float(step) / float(total_steps))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    pt_path = save_dir / f"{args.save_name}.pt"
    spn_path = save_dir / f"{args.save_name}.spn.bin"
    json_path = save_dir / f"{args.save_name}.json"

    best_regret = float("inf")
    best_ep = 0
    best_metrics: dict = {}
    history = []
    inv_t = 1.0 / args.temp
    use_rank = args.rank_weight > 0.0
    t_start = time.time()
    arange_pad = torch.arange(args.batch_moves, device=device)

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        batches = make_decision_batches(
            train_ds.dec_move_offset,
            train_ds.dec_move_count,
            train_ds.total_moves,
            args.batch_moves,
            rng,
        )
        ep_vloss_t = torch.zeros((), device=device)
        ep_rloss_t = torch.zeros((), device=device)

        for mv_idx, actual_m, r_mv_pos, r_dec_pos, r_slot_pos, n_rank_dec, rank_max_m in batches:
            mv_t = torch.from_numpy(mv_idx).to(device)
            rows_b = t_rows_all[mv_t]
            head_b = t_head_all[mv_t]
            cont_b = t_cont_all[mv_t]
            sup_b = t_sup_all[mv_t]
            if len(mv_idx) == args.batch_moves and actual_m < args.batch_moves:
                sup_b = sup_b * (arange_pad < actual_m).to(torch.float32)

            inp = fe.extract_planes3(rows_b)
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
            if use_rank and n_rank_dec > 0:
                r_mv_pos_t = torch.from_numpy(r_mv_pos).to(device)
                r_dec_pos_t = torch.from_numpy(r_dec_pos).to(device)
                r_slot_pos_t = torch.from_numpy(r_slot_pos).to(device)
                r_mv_ids = mv_t[r_mv_pos_t]
                pv_r = pv[r_mv_pos_t]
                rew_r = t_rew_all[r_mv_ids]
                disc_r = t_disc_all[r_mv_ids]
                q_true_r = t_q_all[r_mv_ids]
                term_r = t_term_all[r_mv_ids]

                pred_q = rew_r + disc_r * torch.where(term_r, torch.zeros_like(pv_r), pv_r)
                q_pred_mat = torch.full((n_rank_dec, rank_max_m), -1e9, device=device)
                q_true_mat = torch.full((n_rank_dec, rank_max_m), -1e9, device=device)
                q_pred_mat[r_dec_pos_t, r_slot_pos_t] = pred_q
                q_true_mat[r_dec_pos_t, r_slot_pos_t] = q_true_r

                valid_mask = torch.zeros((n_rank_dec, rank_max_m), dtype=torch.bool, device=device)
                valid_mask[r_dec_pos_t, r_slot_pos_t] = True
                q_max = torch.where(valid_mask, q_true_mat, torch.full_like(q_true_mat, -1e9)).max(dim=1).values
                q_min = torch.where(valid_mask, q_true_mat, torch.full_like(q_true_mat, 1e9)).min(dim=1).values
                sig_mask = ((q_max - q_min) > 1e-5).to(torch.float32)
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

        val_m = evaluate_srdigt02(model, fe, val_ds, val_rows_t, val_heads_t, messy_val)
        val_m["epoch"] = ep
        val_m["train_vloss"] = ep_vloss
        val_m["train_rloss"] = ep_rloss
        val_m["ep_sec"] = ep_sec
        history.append(val_m)

        marker = ""
        if math.isfinite(val_m["mean_q_regret"]) and val_m["mean_q_regret"] < best_regret:
            best_regret = val_m["mean_q_regret"]
            best_metrics = dict(val_m)
            best_ep = ep
            atomic_torch_save(
                {
                    "model_name": "conv_row_tx_rt_l19",
                    "epoch": ep,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "val_metrics": best_metrics,
                    "args": vars(args),
                },
                pt_path,
            )
            marker = " *BEST*"

        print(
            f"  ep {ep:2d}/{args.epochs} ({ep_sec:4.1f}s) | vL={ep_vloss:.4f} rL={ep_rloss:.4f} | "
            f"top1={val_m['top1_acc']*100:.2f}% reg={val_m['mean_q_regret']:.4f} | "
            f"mae={val_m['cont_mae']:.4f} bias={val_m['cont_bias']:+.4f} "
            f"messyP95={val_m['messy_p95']:+.4f} | "
            f"T1={val_m.get('T1_top1', 0.0)*100:.1f}% "
            f"T2={val_m.get('T2_top1', 0.0)*100:.1f}% "
            f"T3={val_m.get('T3_top1', 0.0)*100:.1f}%{marker}",
            flush=True,
        )

    if best_ep == 0:
        raise SystemExit("Error: no finite validation checkpoint produced during training")

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    ood_report = run_ood_audit_stationary(model, fe, device, expected_empty_val=args.expected_empty)
    print_ood_audit(ood_report)

    exported_spn = ""
    if ood_report["passed"]:
        export_conv_row_tx_srspn001(
            model,
            spn_path,
            value_scale=1.0,
            finite_horizon=False,
            das_k2=True,
            min_lines=0,
            terminal_lines=0,
        )
        exported_spn = str(spn_path)
    else:
        spn_path.unlink(missing_ok=True)

    summary = {
        "save_name": args.save_name,
        "best_epoch": best_ep,
        "best_metrics": best_metrics,
        "ood_audit": ood_report,
        "pt_path": str(pt_path),
        "spn_path": exported_spn,
        "total_sec": time.time() - t_start,
        "args": vars(args),
        "history": history,
    }
    atomic_write_json(summary, json_path)
    print(
        f"\nSaved best checkpoint (ep {best_ep}, reg={best_regret:.4f}) -> {pt_path} "
        f"| spn={'EXPORTED' if exported_spn else 'BLOCKED_OOD'} | total={summary['total_sec']:.1f}s",
        flush=True,
    )
    if not ood_report["passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
