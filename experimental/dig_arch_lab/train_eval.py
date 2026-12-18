"""Training and evaluation harness for NNB Level 18 dig architecture bake-off."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import (
    OUT_OF_TB_MOVE_FLAG_SUPERVISED,
    OUT_OF_TB_MOVE_FLAG_TERMINAL,
    BoardFeatureExtractor,
    SrDigT02Dataset,
    load_srdigt02,
    load_tinydasnet,
)
from models import TinyDasNetModel, build_model, count_params, estimate_macs_per_board


def extract_model_inputs(
    fe: BoardFeatureExtractor, rows_i32: torch.Tensor, input_kind: str
) -> torch.Tensor:
    if input_kind == "fv3":
        return fe.extract_fv3(rows_i32)
    if input_kind == "fv3_win":
        fv3 = fe.extract_fv3(rows_i32)
        win = fe.extract_anchored_window(rows_i32).flatten(1)
        return torch.cat([fv3, win], dim=1)
    if input_kind == "planes":
        return fe.extract_spatial_planes(rows_i32)
    if input_kind == "planes16":
        return fe.extract_spatial_planes_v2(rows_i32)
    if input_kind == "planes16_glob":
        return (fe.extract_spatial_planes_v2(rows_i32), fe.extract_global_vec(rows_i32))
    raise ValueError(f"Unknown input_kind: {input_kind}")


def precompute_messy_mask(ds: SrDigT02Dataset) -> np.ndarray:
    """Boolean mask (M,) for moves whose after-board has holes > 0 or maxH > 8."""
    rows = ds.mv_after_rows  # (M, 20) uint16
    # maxH > 8 iff any of rows[0..11] is non-zero
    tall = rows[:, :12].any(axis=1)
    # holes > 0 iff (~row & covered) != 0
    covered = np.zeros(rows.shape[0], dtype=np.uint16)
    has_hole = np.zeros(rows.shape[0], dtype=bool)
    for r in range(20):
        row = rows[:, r] & np.uint16(0x3FF)
        has_hole |= ((~row) & covered & np.uint16(0x3FF)) != 0
        covered |= row
    return tall | has_hole


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    fe: BoardFeatureExtractor,
    val_ds: SrDigT02Dataset,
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
        cur_p = torch.from_numpy(val_ds.mv_cur_piece[start:end]).to(device)
        inp = extract_model_inputs(fe, rows, model.input_kind)
        if use_bf16 and device.type == "mps":
            with torch.autocast("mps", dtype=torch.bfloat16):
                out = model(inp)
        else:
            out = model(inp)
        out = out.float()
        pv = out.gather(1, cur_p.unsqueeze(1)).squeeze(1)
        pred_v[start:end] = pv.cpu().numpy()
    if device.type == "mps":
        torch.mps.synchronize()
    eval_sec = time.time() - t0

    # Continuation value calibration metrics (on supervised moves)
    sup = (val_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0
    err = pred_v - val_ds.mv_cont_bellman
    sup_err = err[sup]
    messy_sup_err = err[sup & messy_mask]
    cont_mae = float(np.mean(np.abs(sup_err)))
    cont_bias = float(np.mean(sup_err))
    messy_mae = float(np.mean(np.abs(messy_sup_err)))
    messy_bias = float(np.mean(messy_sup_err))
    messy_p95 = float(np.percentile(messy_sup_err, 95))
    messy_p99 = float(np.percentile(messy_sup_err, 99))

    # Runtime-exact Q (terminal moves clamped to 0.0) & Raw Q
    is_term = (val_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0
    pred_v_rt = np.where(is_term, 0.0, np.maximum(0.0, pred_v))
    pred_q_rt = val_ds.mv_reward + val_ds.mv_disc * pred_v_rt
    pred_q_raw = val_ds.mv_reward + val_ds.mv_disc * pred_v
    true_q = val_ds.mv_q_bellman

    N = val_ds.num_decisions
    offsets = val_ds.dec_move_offset
    counts = val_ds.dec_move_count
    tiers = val_ds.dec_crisis_tier

    regrets_rt = np.empty(N, dtype=np.float64)
    regrets_raw = np.empty(N, dtype=np.float64)
    top1_rt = np.empty(N, dtype=bool)
    has_sig = np.empty(N, dtype=bool)

    for i in range(N):
        s = offsets[i]
        e = s + counts[i]
        tq = true_q[s:e]
        best_q = float(tq.max())
        min_q = float(tq.min())
        has_sig[i] = (e - s >= 2) and (best_q > min_q + 1e-9)

        idx_rt = int(np.argmax(pred_q_rt[s:e]))
        idx_raw = int(np.argmax(pred_q_raw[s:e]))
        reg_rt = max(0.0, best_q - float(tq[idx_rt]))
        reg_raw = max(0.0, best_q - float(tq[idx_raw]))
        regrets_rt[i] = reg_rt
        regrets_raw[i] = reg_raw
        top1_rt[i] = reg_rt <= 1e-6

    sig = has_sig
    r_sig = regrets_rt[sig]
    metrics = {
        "n_decisions": int(sig.sum()),
        "mean_q_regret": float(np.mean(r_sig)),
        "mean_q_regret_raw": float(np.mean(regrets_raw[sig])),
        "median_q_regret": float(np.median(r_sig)),
        "top1_acc": float(np.mean(top1_rt[sig])),
        "blunder_025": float(np.mean(r_sig > 0.25)),
        "blunder_050": float(np.mean(r_sig > 0.50)),
        "blunder_100": float(np.mean(r_sig > 1.00)),
        "cont_mae": cont_mae,
        "cont_bias": cont_bias,
        "messy_mae": messy_mae,
        "messy_bias": messy_bias,
        "messy_p95": messy_p95,
        "messy_p99": messy_p99,
        "eval_boards_per_sec": float(M / max(eval_sec, 1e-6)),
    }
    for t in (1, 2, 3):
        tm = sig & (tiers == t)
        if tm.any():
            rt_t = regrets_rt[tm]
            metrics[f"t{t}_q_regret"] = float(np.mean(rt_t))
            metrics[f"t{t}_top1"] = float(np.mean(top1_rt[tm]))
            metrics[f"t{t}_blunder_050"] = float(np.mean(rt_t > 0.50))
    return metrics


def make_decision_batches(
    ds: SrDigT02Dataset, batch_decisions: int, rng: np.random.Generator
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Pre-groups shuffled decisions into contiguous move index slices for fast GPU steps."""
    N = ds.num_decisions
    perm = rng.permutation(N)
    offsets = ds.dec_move_offset
    counts = ds.dec_move_count
    batches = []
    for start in range(0, N, batch_decisions):
        d_idx = perm[start : start + batch_decisions]
        d_cnt = counts[d_idx]
        d_off = offsets[d_idx]
        # Build flat move index vector for this batch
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
        batches.append((mv_idx, dec_pos, slot_pos, d_cnt))
    return batches


def train_model(
    model_name: str,
    train_ds: SrDigT02Dataset,
    val_ds: SrDigT02Dataset,
    messy_mask: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_decisions: int,
    lr: float,
    weight_decay: float,
    child_val_weight: float,
    rank_weight: float,
    huber_delta: float,
    temperature: float,
    seed: int,
    use_bf16: bool,
    save_dir: Path,
    init_ckpt: str = "",
    run_tag: str = "",
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    fe = BoardFeatureExtractor().to(device)
    model = build_model(model_name).to(device)
    if init_ckpt:
        ckpt = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        src_sd = ckpt["state_dict"]
        dst_sd = model.state_dict()
        loaded_exact, loaded_partial, skipped = 0, 0, 0
        for k, v in src_sd.items():
            if k not in dst_sd:
                skipped += 1
                continue
            if dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v)
                loaded_exact += 1
            elif dst_sd[k].ndim == v.ndim and all(d >= s for d, s in zip(dst_sd[k].shape, v.shape)):
                # Zero-padded channel/token expansion (e.g., 12 -> 16 input planes, 20 -> 21 tokens)
                dst_sd[k].zero_()
                slices = tuple(slice(0, s) for s in v.shape)
                dst_sd[k][slices].copy_(v)
                loaded_partial += 1
            else:
                skipped += 1
        model.load_state_dict(dst_sd)
        print(
            f"Loaded warm init from {init_ckpt} (exact={loaded_exact}, partial={loaded_partial}, skipped={skipped})",
            flush=True,
        )
    save_stem = f"{model_name}_{run_tag}" if run_tag else model_name

    # Profile params & MACs
    sample_rows = torch.from_numpy(val_ds.mv_after_rows[:16].astype(np.int32)).to(device)
    sample_inp = extract_model_inputs(fe, sample_rows, model.input_kind)
    n_params = count_params(model)
    macs = estimate_macs_per_board(model, sample_inp)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(train_ds.num_decisions / batch_decisions)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, min(steps_per_epoch, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Keep lightweight CPU tensors for fast indexing
    all_rows = train_ds.mv_after_rows.astype(np.int32)
    all_cur_p = train_ds.mv_cur_piece
    all_rew = train_ds.mv_reward
    all_disc = train_ds.mv_disc
    all_cont = train_ds.mv_cont_bellman
    all_q = train_ds.mv_q_bellman
    all_sup = ((train_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0).astype(np.float32)

    inv_t = 1.0 / temperature
    best_regret = float("inf")
    best_metrics = {}
    best_epoch = 0
    history = []

    t_train_start = time.time()
    print(
        f"\n=== Training {model_name} | params={n_params:,} | MACs/board={macs:,} | "
        f"epochs={epochs} | lr={lr} | bf16={use_bf16} ===",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        batches = make_decision_batches(train_ds, batch_decisions, rng)
        ep_val_loss = 0.0
        ep_rank_loss = 0.0
        n_steps = 0

        for mv_idx, dec_pos, slot_pos, d_cnt in batches:
            B_dec = len(d_cnt)
            max_m = int(d_cnt.max())

            rows_b = torch.from_numpy(all_rows[mv_idx]).to(device)
            cur_p_b = torch.from_numpy(all_cur_p[mv_idx]).to(device)
            rew_b = torch.from_numpy(all_rew[mv_idx]).to(device)
            disc_b = torch.from_numpy(all_disc[mv_idx]).to(device)
            cont_b = torch.from_numpy(all_cont[mv_idx]).to(device)
            q_true_b = torch.from_numpy(all_q[mv_idx]).to(device)
            sup_b = torch.from_numpy(all_sup[mv_idx]).to(device)
            dec_pos_t = torch.from_numpy(dec_pos).to(device)
            slot_pos_t = torch.from_numpy(slot_pos).to(device)

            inp = extract_model_inputs(fe, rows_b, model.input_kind)
            optimizer.zero_grad(set_to_none=True)

            use_hlgauss = hasattr(model, "use_hlgauss") and model.use_hlgauss
            if use_bf16 and device.type == "mps":
                with torch.autocast("mps", dtype=torch.bfloat16):
                    out, logits = model.forward_with_logits(inp) if use_hlgauss else (model(inp), None)
            else:
                out, logits = model.forward_with_logits(inp) if use_hlgauss else (model(inp), None)
            out = out.float()
            pred_v = out.gather(1, cur_p_b.unsqueeze(1)).squeeze(1)

            # 1. Per-decision mean child value loss (HL-Gauss CE or Huber)
            if use_hlgauss:
                logits_f = logits.float()  # (M, 7, K)
                sel_idx = cur_p_b.view(-1, 1, 1).expand(-1, 1, logits_f.shape[-1])
                sel_logits = logits_f.gather(1, sel_idx).squeeze(1)  # (M, K)
                tgt_probs = model.head.target_probs(cont_b)  # (M, K)
                ce_elem = -(tgt_probs * F.log_softmax(sel_logits, dim=-1)).sum(dim=-1) * sup_b
                dec_val_sum = torch.zeros(B_dec, device=device).scatter_add_(0, dec_pos_t, ce_elem)
            else:
                huber_elem = F.huber_loss(pred_v, cont_b, delta=huber_delta, reduction="none") * sup_b
                dec_val_sum = torch.zeros(B_dec, device=device).scatter_add_(0, dec_pos_t, huber_elem)
            dec_sup_cnt = torch.zeros(B_dec, device=device).scatter_add_(0, dec_pos_t, sup_b).clamp(min=1.0)
            val_loss = (dec_val_sum / dec_sup_cnt).mean()

            # 2. Per-decision Boltzmann listwise CE ranking loss
            pred_q = rew_b + disc_b * pred_v
            pred_q_pad = torch.full((B_dec, max_m), -1e9, device=device)
            true_q_pad = torch.full((B_dec, max_m), -1e9, device=device)
            pred_q_pad[dec_pos_t, slot_pos_t] = pred_q
            true_q_pad[dec_pos_t, slot_pos_t] = q_true_b

            # Mask decisions with no ranking signal (maxQ <= minQ + 1e-9)
            valid_mask = true_q_pad > -1e8
            t_max = true_q_pad.max(dim=1).values
            t_min = torch.where(valid_mask, true_q_pad, torch.full_like(true_q_pad, 1e9)).min(dim=1).values
            has_sig = (t_max > t_min + 1e-9).float()

            p_true = F.softmax(true_q_pad * inv_t, dim=1)
            log_q = F.log_softmax(pred_q_pad * inv_t, dim=1)
            # Zero out padded entries cleanly (p_true is ~0 there anyway)
            ce_per_dec = -(p_true * torch.where(valid_mask, log_q, torch.zeros_like(log_q))).sum(dim=1)
            rank_loss = (ce_per_dec * has_sig).sum() / has_sig.sum().clamp(min=1.0)

            loss = child_val_weight * val_loss + rank_weight * rank_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            ep_val_loss += float(val_loss.item())
            ep_rank_loss += float(rank_loss.item())
            n_steps += 1

        if device.type == "mps":
            torch.mps.synchronize()
        ep_sec = time.time() - t_ep

        # Evaluate every epoch (or on final)
        val_m = evaluate_model(model, fe, val_ds, messy_mask, device, use_bf16=use_bf16)
        row = {
            "epoch": ep,
            "ep_sec": round(ep_sec, 1),
            "train_val_loss": round(ep_val_loss / n_steps, 5),
            "train_rank_loss": round(ep_rank_loss / n_steps, 5),
            **val_m,
        }
        history.append(row)

        improved = ""
        if val_m["mean_q_regret"] < best_regret:
            best_regret = val_m["mean_q_regret"]
            best_metrics = dict(val_m)
            best_epoch = ep
            improved = " *BEST*"
            torch.save(
                {"model_name": model_name, "state_dict": model.state_dict(), "metrics": best_metrics, "epoch": ep},
                save_dir / f"{save_stem}_best.pt",
            )

        print(
            f"  ep {ep:2d}/{epochs} ({ep_sec:5.1f}s) | "
            f"Qreg={val_m['mean_q_regret']:.4f} (T1={val_m['t1_q_regret']:.4f} "
            f"T2={val_m['t2_q_regret']:.4f} T3={val_m['t3_q_regret']:.4f}) | "
            f"top1={val_m['top1_acc']*100:5.2f}% | b>0.5={val_m['blunder_050']*100:5.2f}% | "
            f"MAE={val_m['cont_mae']:.4f} p95={val_m['messy_p95']:+.4f}{improved}",
            flush=True,
        )

    total_sec = time.time() - t_train_start
    result = {
        "model": save_stem,
        "arch": model_name,
        "params": n_params,
        "macs_per_board": macs,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "train_sec": round(total_sec, 1),
        "best_metrics": best_metrics,
        "history": history,
    }
    (save_dir / f"{save_stem}_result.json").write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--models", default="fv3_mlp,nnue_pp,tetris_resnet,conv_axial,conv_row_tx,recurrent_axial")
    parser.add_argument("--eval-cpp", default="")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-decisions", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--child-val-weight", type=float, default=3.0)
    parser.add_argument("--rank-weight", type=float, default=1.5)
    parser.add_argument("--huber-delta", type=float, default=0.25)
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--init-ckpt", default="")
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--out-dir", default="experimental/das_tablebase/data/l18_nnb/dig_arch_lab")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    save_dir = Path(args.out_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device} | Loading datasets...", flush=True)
    val_ds = load_srdigt02(args.val)
    messy_mask = precompute_messy_mask(val_ds)
    print(f"Val: {val_ds.num_decisions} dec, {val_ds.total_moves} moves (messy={messy_mask.mean()*100:.1f}%)", flush=True)

    fe = BoardFeatureExtractor().to(device)
    summary = []

    if args.eval_cpp:
        for spec in args.eval_cpp.split(","):
            if not spec.strip():
                continue
            label, path = spec.split(":", 1)
            loaded = load_tinydasnet(path)
            m = TinyDasNetModel.from_cpp(loaded).to(device)
            met = evaluate_model(m, fe, val_ds, messy_mask, device, use_bf16=False)
            print(
                f"[C++ Baseline] {label:16s} | Qreg={met['mean_q_regret']:.4f} "
                f"(T1={met['t1_q_regret']:.4f} T2={met['t2_q_regret']:.4f} T3={met['t3_q_regret']:.4f}) | "
                f"top1={met['top1_acc']*100:5.2f}% | b>0.5={met['blunder_050']*100:5.2f}% | "
                f"MAE={met['cont_mae']:.4f} bias={met['cont_bias']:+.4f} p95={met['messy_p95']:+.4f}",
                flush=True,
            )
            summary.append(
                {
                    "model": f"cpp:{label}",
                    "params": count_params(m),
                    "macs_per_board": estimate_macs_per_board(
                        m, fe.extract_fv3(torch.from_numpy(val_ds.mv_after_rows[:4].astype(np.int32)).to(device))
                    ),
                    "best_metrics": met,
                }
            )

    model_list = [x.strip() for x in args.models.split(",") if x.strip()]
    if model_list:
        train_ds = load_srdigt02(args.train)
        print(f"Train: {train_ds.num_decisions} dec, {train_ds.total_moves} moves", flush=True)
        for name in model_list:
            # Tiny MLP benefits from slightly higher LR; deeper models use args.lr
            use_lr = args.lr if name != "fv3_mlp" else max(args.lr, 2e-3)
            res = train_model(
                model_name=name,
                train_ds=train_ds,
                val_ds=val_ds,
                messy_mask=messy_mask,
                device=device,
                epochs=args.epochs,
                batch_decisions=args.batch_decisions,
                lr=use_lr,
                weight_decay=args.weight_decay,
                child_val_weight=args.child_val_weight,
                rank_weight=args.rank_weight,
                huber_delta=args.huber_delta,
                temperature=args.temperature,
                seed=args.seed,
                use_bf16=args.bf16,
                save_dir=save_dir,
                init_ckpt=args.init_ckpt,
                run_tag=args.run_tag,
            )
            summary.append(res)

    (save_dir / "bakeoff_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY TABLE ===", flush=True)
    print(
        f"{'Model':18s} | {'Params':>9s} | {'MACs':>10s} | {'Qreg':>7s} | "
        f"{'T1':>6s} | {'T2':>6s} | {'T3':>6s} | {'Top1':>6s} | {'b>0.5':>6s} | {'MAE':>6s} | {'p95':>7s}",
        flush=True,
    )
    print("-" * 116, flush=True)
    for row in summary:
        bm = row["best_metrics"]
        print(
            f"{row['model']:18s} | {row['params']:9,d} | {row['macs_per_board']:10,d} | "
            f"{bm['mean_q_regret']:7.4f} | {bm['t1_q_regret']:6.4f} | {bm['t2_q_regret']:6.4f} | "
            f"{bm['t3_q_regret']:6.4f} | {bm['top1_acc']*100:5.2f}% | {bm['blunder_050']*100:5.2f}% | "
            f"{bm['cont_mae']:6.4f} | {bm['messy_p95']:+7.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
