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
    OUT_OF_TB_MOVE_FLAG_IN_TB,
    OUT_OF_TB_MOVE_FLAG_SUPERVISED,
    OUT_OF_TB_MOVE_FLAG_TERMINAL,
    BoardFeatureExtractor,
    SrCtb001Dataset,
    SrDigT02Dataset,
    concat_srdigt02,
    load_srctb001,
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
        return fe.extract_planes16_and_glob(rows_i32)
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
    cont_mae = float(np.mean(np.abs(sup_err))) if sup_err.size > 0 else 0.0
    cont_bias = float(np.mean(sup_err)) if sup_err.size > 0 else 0.0
    messy_mae = float(np.mean(np.abs(messy_sup_err))) if messy_sup_err.size > 0 else 0.0
    messy_bias = float(np.mean(messy_sup_err)) if messy_sup_err.size > 0 else 0.0
    messy_p95 = float(np.percentile(messy_sup_err, 95)) if messy_sup_err.size > 0 else 0.0
    messy_p99 = float(np.percentile(messy_sup_err, 99)) if messy_sup_err.size > 0 else 0.0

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


@torch.no_grad()
def evaluate_clean_srdigt02(
    model: nn.Module,
    fe: BoardFeatureExtractor,
    clean_val_ds: SrDigT02Dataset,
    device: torch.device,
    batch_moves: int = 4096,
    use_bf16: bool = False,
) -> dict:
    model.eval()
    M = clean_val_ds.total_moves
    pred_v = np.empty(M, dtype=np.float32)
    for start in range(0, M, batch_moves):
        end = min(M, start + batch_moves)
        rows = torch.from_numpy(clean_val_ds.mv_after_rows[start:end].astype(np.int32)).to(device)
        cur_p = torch.from_numpy(clean_val_ds.mv_cur_piece[start:end]).to(device)
        inp = extract_model_inputs(fe, rows, model.input_kind)
        if use_bf16 and device.type == "mps":
            with torch.autocast("mps", dtype=torch.bfloat16):
                out = model(inp)
        else:
            out = model(inp)
        pred_v[start:end] = out.float().gather(1, cur_p.unsqueeze(1)).squeeze(1).cpu().numpy()
    if device.type == "mps":
        torch.mps.synchronize()
    sup = (clean_val_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0
    in_tb = sup & ((clean_val_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_IN_TB) != 0)
    is_term = sup & ((clean_val_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0)
    out_alive = sup & (~in_tb) & (~is_term)
    err = pred_v - clean_val_ds.mv_cont_bellman
    return {
        "clean_intb_mae": float(np.mean(np.abs(err[in_tb]))) if in_tb.any() else 0.0,
        "clean_out_mae": float(np.mean(np.abs(err[out_alive]))) if out_alive.any() else 0.0,
        "clean_out_p95": float(np.percentile(err[out_alive], 95)) if out_alive.any() else 0.0,
        "clean_term_mae": float(np.mean(np.abs(err[is_term]))) if is_term.any() else 0.0,
    }


def build_height_stratified_probs(max_h: np.ndarray, alpha: float, min_bucket_floor: float = 1000.0) -> np.ndarray:
    """Computes per-board sampling probabilities proportional to max(count(h), floor)^(-alpha)."""
    N = len(max_h)
    if N == 0:
        return np.empty(0, dtype=np.float64)
    if alpha <= 0.0:
        return np.full(N, 1.0 / N, dtype=np.float64)
    counts = np.bincount(max_h, minlength=21).astype(np.float64)
    bucket_w = np.where(counts > 0, np.maximum(counts, min_bucket_floor) ** (-alpha), 0.0)
    w = bucket_w[max_h]
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return np.full(N, 1.0 / N, dtype=np.float64)
    return w / w_sum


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
        batches.append((mv_idx, dec_pos, slot_pos, d_cnt, d_idx))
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
    save_name: str = "",
    save_policy: str = "best_qreg",
    clean_tb_ds: SrCtb001Dataset | None = None,
    clean_tb_per_epoch: int = 0,
    clean_tb_weight: float = 2.5,
    clean_tb_height_alpha: float = 0.5,
    val_clean_ds: SrDigT02Dataset | None = None,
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
        partial_allowlist = {"stem.0.weight", "row_pos", "fc.weight"}
        for k, v in src_sd.items():
            if k not in dst_sd:
                skipped += 1
                continue
            if dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v)
                loaded_exact += 1
            elif (
                k in partial_allowlist
                and dst_sd[k].ndim == v.ndim
                and all(d >= s for d, s in zip(dst_sd[k].shape, v.shape))
            ):
                # Safe zero-padded expansion for 12 -> 16 input planes and 20 -> 21 tokens only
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
    save_stem = save_name if save_name else (f"{model_name}_{run_tag}" if run_tag else model_name)
    single_ckpt_path = (save_dir / f"{save_name}.pt") if save_name else None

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
    all_dec_rank_en = (train_ds.dec_reserved0 == 0).astype(np.float32)

    tb_probs = None
    tb_batch_size = 0
    if (
        clean_tb_ds is not None
        and clean_tb_per_epoch > 0
        and clean_tb_weight > 0.0
        and clean_tb_ds.num_boards > 0
    ):
        assert clean_tb_ds.level == train_ds.level, (
            f"Clean TB level mismatch: {clean_tb_ds.level} vs train_ds {train_ds.level}"
        )
        tb_probs = (
            build_height_stratified_probs(clean_tb_ds.max_h, clean_tb_height_alpha)
            if clean_tb_height_alpha > 0.0
            else None
        )
        tb_batch_size = max(1, int(round(clean_tb_per_epoch / max(1, steps_per_epoch))))
        print(
            f"Clean TB stream: pool={clean_tb_ds.num_boards:,} boards (maxHoles={clean_tb_ds.max_holes}) | "
            f"draws/ep={tb_batch_size * steps_per_epoch:,} ({tb_batch_size}/step) | "
            f"weight={clean_tb_weight} | height_alpha={clean_tb_height_alpha} (single mixed BN pass)",
            flush=True,
        )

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
        tb_epoch_idx = None
        if clean_tb_ds is not None and tb_batch_size > 0:
            if tb_probs is not None:
                tb_epoch_idx = rng.choice(
                    clean_tb_ds.num_boards,
                    size=len(batches) * tb_batch_size,
                    replace=True,
                    p=tb_probs,
                )
            else:
                tb_epoch_idx = rng.integers(
                    0, clean_tb_ds.num_boards, size=len(batches) * tb_batch_size
                )
        ep_val_loss = 0.0
        ep_rank_loss = 0.0
        ep_tb_loss = 0.0
        n_steps = 0

        for step_i, (mv_idx, dec_pos, slot_pos, d_cnt, d_idx) in enumerate(batches):
            B_dec = len(d_cnt)
            max_m = int(d_cnt.max())

            rows_b = torch.from_numpy(all_rows[mv_idx]).to(device)
            cur_p_b = torch.from_numpy(all_cur_p[mv_idx]).to(device)
            rew_b = torch.from_numpy(all_rew[mv_idx]).to(device)
            disc_b = torch.from_numpy(all_disc[mv_idx]).to(device)
            cont_b = torch.from_numpy(all_cont[mv_idx]).to(device)
            q_true_b = torch.from_numpy(all_q[mv_idx]).to(device)
            sup_b = torch.from_numpy(all_sup[mv_idx]).to(device)
            dec_rank_en_t = torch.from_numpy(all_dec_rank_en[d_idx]).to(device)
            dec_pos_t = torch.from_numpy(dec_pos).to(device)
            slot_pos_t = torch.from_numpy(slot_pos).to(device)

            m_dig = rows_b.shape[0]
            tb_vals_b = None
            if tb_epoch_idx is not None and clean_tb_ds is not None:
                tb_idx = tb_epoch_idx[step_i * tb_batch_size : (step_i + 1) * tb_batch_size]
                tb_rows_b = torch.from_numpy(clean_tb_ds.rows[tb_idx].astype(np.int32)).to(device)
                tb_vals_b = torch.from_numpy(clean_tb_ds.vals[tb_idx]).to(device)
                # Concatenate dig + clean TB rows into ONE mixed forward pass so BatchNorm2d
                # sees true mixed clean+dig stats matching eval-time running statistics.
                comb_rows = torch.cat([rows_b, tb_rows_b], dim=0)
            else:
                comb_rows = rows_b

            inp = extract_model_inputs(fe, comb_rows, model.input_kind)
            optimizer.zero_grad(set_to_none=True)

            use_hlgauss = hasattr(model, "use_hlgauss") and model.use_hlgauss
            if use_bf16 and device.type == "mps":
                with torch.autocast("mps", dtype=torch.bfloat16):
                    comb_out, comb_logits = (
                        model.forward_with_logits(inp) if use_hlgauss else (model(inp), None)
                    )
            else:
                comb_out, comb_logits = (
                    model.forward_with_logits(inp) if use_hlgauss else (model(inp), None)
                )
            comb_out = comb_out.float()
            out = comb_out[:m_dig]
            logits = comb_logits[:m_dig] if comb_logits is not None else None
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
            has_sig = (t_max > t_min + 1e-9).float() * dec_rank_en_t

            p_true = F.softmax(true_q_pad * inv_t, dim=1)
            log_q = F.log_softmax(pred_q_pad * inv_t, dim=1)
            # Zero out padded entries cleanly (p_true is ~0 there anyway)
            ce_per_dec = -(p_true * torch.where(valid_mask, log_q, torch.zeros_like(log_q))).sum(dim=1)
            rank_loss = (ce_per_dec * has_sig).sum() / has_sig.sum().clamp(min=1.0)

            loss = child_val_weight * val_loss + rank_weight * rank_loss
            if tb_vals_b is not None:
                tb_out = comb_out[m_dig:]
                if use_hlgauss:
                    tb_logits_f = comb_logits[m_dig:].float().reshape(-1, comb_logits.shape[-1])
                    tb_tgt = model.head.target_probs(tb_vals_b.reshape(-1))
                    tb_loss = -(tb_tgt * F.log_softmax(tb_logits_f, dim=-1)).sum(dim=-1).mean()
                else:
                    tb_loss = F.huber_loss(tb_out, tb_vals_b, delta=huber_delta)
                loss = loss + clean_tb_weight * tb_loss
                ep_tb_loss += float(tb_loss.item())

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
        clean_m = (
            evaluate_clean_srdigt02(model, fe, val_clean_ds, device, use_bf16=use_bf16)
            if val_clean_ds is not None
            else {}
        )
        row = {
            "epoch": ep,
            "ep_sec": round(ep_sec, 1),
            "train_val_loss": round(ep_val_loss / n_steps, 5),
            "train_rank_loss": round(ep_rank_loss / n_steps, 5),
            "train_tb_loss": round(ep_tb_loss / n_steps, 5),
            **val_m,
            **clean_m,
        }
        history.append(row)

        improved = ""
        if val_m["mean_q_regret"] < best_regret:
            best_regret = val_m["mean_q_regret"]
            best_metrics = dict(val_m)
            best_metrics.update(clean_m)
            best_epoch = ep
            improved = " *BEST*"
            if single_ckpt_path is None:
                tmp_ckpt = save_dir / f"{save_stem}_best.pt.tmp"
                torch.save(
                    {"model_name": model_name, "state_dict": model.state_dict(), "metrics": best_metrics, "epoch": ep},
                    tmp_ckpt,
                )
                tmp_ckpt.replace(save_dir / f"{save_stem}_best.pt")
            elif save_policy == "best_qreg":
                tmp_ckpt = save_dir / f"{save_name}.pt.tmp"
                torch.save(
                    {"model_name": model_name, "state_dict": model.state_dict(), "metrics": best_metrics, "epoch": ep},
                    tmp_ckpt,
                )
                tmp_ckpt.replace(single_ckpt_path)

        clean_str = (
            f" | inTB={clean_m['clean_intb_mae']:.4f} outCln={clean_m['clean_out_mae']:.4f}"
            if clean_m
            else ""
        )
        print(
            f"  ep {ep:2d}/{epochs} ({ep_sec:5.1f}s) | "
            f"Qreg={val_m['mean_q_regret']:.4f} (T1={val_m.get('t1_q_regret', 0.0):.4f} "
            f"T2={val_m.get('t2_q_regret', 0.0):.4f} T3={val_m.get('t3_q_regret', 0.0):.4f}) | "
            f"top1={val_m['top1_acc']*100:5.2f}% | b>0.5={val_m['blunder_050']*100:5.2f}% | "
            f"MAE={val_m['cont_mae']:.4f} p95={val_m['messy_p95']:+.4f}{clean_str}{improved}",
            flush=True,
        )

    last_metrics = {**val_m, **clean_m} if epochs > 0 else {}
    if single_ckpt_path is None:
        tmp_last = save_dir / f"{save_stem}_last.pt.tmp"
        torch.save(
            {"model_name": model_name, "state_dict": model.state_dict(), "metrics": last_metrics, "epoch": epochs},
            tmp_last,
        )
        tmp_last.replace(save_dir / f"{save_stem}_last.pt")
    elif save_policy == "last":
        tmp_ckpt = save_dir / f"{save_name}.pt.tmp"
        torch.save(
            {"model_name": model_name, "state_dict": model.state_dict(), "metrics": last_metrics, "epoch": epochs},
            tmp_ckpt,
        )
        tmp_ckpt.replace(single_ckpt_path)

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
    parser.add_argument(
        "--save-name",
        default="",
        help="Exact promoted checkpoint stem (writes <out-dir>/<save-name>.pt without _best/_last suffix)",
    )
    parser.add_argument(
        "--save-policy",
        choices=["best_qreg", "last"],
        default="best_qreg",
        help="Which epoch to promote to <save-name>.pt when --save-name is set",
    )
    parser.add_argument("--clean-tb-file", default="", help="Optional SRCTB001 clean TB board dataset")
    parser.add_argument("--clean-tb-per-epoch", type=int, default=250000)
    parser.add_argument("--clean-tb-weight", type=float, default=2.5)
    parser.add_argument("--clean-tb-height-alpha", type=float, default=0.5)
    parser.add_argument("--val-clean", default="", help="Optional SRDIGT02 clean val set for per-epoch logging")
    parser.add_argument("--out-dir", default="experimental/das_tablebase/data/l18_nnb/dig_arch_lab")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    save_dir = Path(args.out_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device} | Loading datasets...", flush=True)
    val_ds = load_srdigt02(args.val)
    messy_mask = precompute_messy_mask(val_ds)
    print(f"Val: {val_ds.num_decisions} dec, {val_ds.total_moves} moves (messy={messy_mask.mean()*100:.1f}%)", flush=True)
    val_clean_ds = load_srdigt02(args.val_clean) if args.val_clean else None
    if val_clean_ds is not None and (
        abs(val_clean_ds.gamma - val_ds.gamma) > 1e-9
        or val_clean_ds.level != val_ds.level
        or val_clean_ds.discount_mode != val_ds.discount_mode
        or val_clean_ds.rng_mode != val_ds.rng_mode
    ):
        raise ValueError(
            f"Regime mismatch between --val ({val_ds.gamma}, L{val_ds.level}) and "
            f"--val-clean ({val_clean_ds.gamma}, L{val_clean_ds.level})"
        )
    clean_tb_ds = load_srctb001(args.clean_tb_file) if args.clean_tb_file else None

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
                f"(T1={met.get('t1_q_regret', 0.0):.4f} T2={met.get('t2_q_regret', 0.0):.4f} T3={met.get('t3_q_regret', 0.0):.4f}) | "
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
    if args.save_name and len(model_list) != 1:
        raise SystemExit(f"--save-name requires exactly 1 model in --models, got {len(model_list)}")
    if model_list:
        train_paths = [p.strip() for p in args.train.split(",") if p.strip()]
        train_ds = concat_srdigt02([load_srdigt02(p) for p in train_paths])
        if (
            abs(train_ds.gamma - val_ds.gamma) > 1e-9
            or train_ds.level != val_ds.level
            or train_ds.discount_mode != val_ds.discount_mode
            or train_ds.rng_mode != val_ds.rng_mode
        ):
            raise ValueError(
                f"Regime mismatch between --train ({train_ds.gamma}, L{train_ds.level}) and "
                f"--val ({val_ds.gamma}, L{val_ds.level})"
            )
        print(f"Train ({len(train_paths)} file(s)): {train_ds.num_decisions} dec, {train_ds.total_moves} moves", flush=True)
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
                save_name=args.save_name,
                save_policy=args.save_policy,
                clean_tb_ds=clean_tb_ds,
                clean_tb_per_epoch=args.clean_tb_per_epoch,
                clean_tb_weight=args.clean_tb_weight,
                clean_tb_height_alpha=args.clean_tb_height_alpha,
                val_clean_ds=val_clean_ds,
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
            f"{bm['mean_q_regret']:7.4f} | {bm.get('t1_q_regret', 0.0):6.4f} | {bm.get('t2_q_regret', 0.0):6.4f} | "
            f"{bm.get('t3_q_regret', 0.0):6.4f} | {bm['top1_acc']*100:5.2f}% | {bm['blunder_050']*100:5.2f}% | "
            f"{bm['cont_mae']:6.4f} | {bm['messy_p95']:+7.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
