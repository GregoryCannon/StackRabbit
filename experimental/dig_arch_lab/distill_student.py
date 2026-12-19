"""Master -> Student 7-head distillation harness for compact universal ConvRowTransformer models.

Pre-scores all messy dig and clean-fringe/OOD training boards once with the Master checkpoint
(all 7 piece heads, fp32), then trains a fast compact Student in a single mixed BatchNorm2d pass
combining:
  1. 7-head Master value distillation + ground-truth 2-ply value + soft-Q ranking on messy digs
  2. 7-head Master value distillation on auxiliary clean-fringe / danger / tall-slab OOD boards
  3. 7-head exact TB supervision on height-stratified 0-hole TB boards (SRCTB001)
"""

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
    SrDigT02Dataset,
    load_srctb001,
    load_srdigt02,
)
from models import build_model, count_params, estimate_macs_per_board
from train_eval import (
    build_height_stratified_probs,
    evaluate_model,
    extract_model_inputs,
    make_decision_batches,
    precompute_messy_mask,
)


@torch.no_grad()
def prescore_teacher_all7(
    teacher: nn.Module,
    fe: BoardFeatureExtractor,
    rows_u16: np.ndarray,
    is_term: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    """Scores (N, 20) u16 boards with teacher in fp32, returning (N, 7) float32; terminals -> 0."""
    teacher.eval()
    n = rows_u16.shape[0]
    out_v7 = np.empty((n, 7), dtype=np.float32)
    t0 = time.time()
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        r_t = torch.from_numpy(rows_u16[s:e].astype(np.int32)).to(device)
        inp = extract_model_inputs(fe, r_t, teacher.input_kind)
        preds = teacher(inp).float().cpu().numpy()
        if not np.isfinite(preds).all():
            raise RuntimeError(f"Non-finite teacher prediction in slice {s}:{e}")
        out_v7[s:e] = preds
    if device.type == "mps":
        torch.mps.synchronize()
    if is_term is not None and is_term.any():
        out_v7[is_term] = 0.0
    dt = time.time() - t0
    print(f"  pre-scored {n:,} boards in {dt:.1f}s ({n / max(dt, 1e-6):,.0f} boards/s)", flush=True)
    return out_v7


@torch.no_grad()
def evaluate_clean_split(
    model: nn.Module,
    fe: BoardFeatureExtractor,
    clean_val_ds: SrDigT02Dataset,
    has_hole: np.ndarray,
    device: torch.device,
    batch_moves: int = 4096,
) -> dict:
    model.eval()
    m = clean_val_ds.total_moves
    pred_v = np.empty(m, dtype=np.float32)
    for s in range(0, m, batch_moves):
        e = min(m, s + batch_moves)
        r_t = torch.from_numpy(clean_val_ds.mv_after_rows[s:e].astype(np.int32)).to(device)
        p_t = torch.from_numpy(clean_val_ds.mv_cur_piece[s:e]).to(device)
        out = model(extract_model_inputs(fe, r_t, model.input_kind)).float()
        pred_v[s:e] = out.gather(1, p_t.unsqueeze(1)).squeeze(1).cpu().numpy()
    if device.type == "mps":
        torch.mps.synchronize()
    sup = (clean_val_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0
    in_tb = sup & ((clean_val_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_IN_TB) != 0)
    term = sup & ((clean_val_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0)
    out_alive = sup & (~in_tb) & (~term)
    err = pred_v - clean_val_ds.mv_cont_bellman
    in_0h = in_tb & (~has_hole)
    out_0h = out_alive & (~has_hole)
    return {
        "inTB_0h_mae": float(np.mean(np.abs(err[in_0h]))) if in_0h.any() else 0.0,
        "inTB_0h_p95": float(np.percentile(err[in_0h], 95)) if in_0h.any() else 0.0,
        "out_0h_p95": float(np.percentile(err[out_0h], 95)) if out_0h.any() else 0.0,
        "term_mae": float(np.mean(np.abs(err[term]))) if term.any() else 0.0,
    }


@torch.no_grad()
def compute_distill_mae(
    student: nn.Module,
    fe: BoardFeatureExtractor,
    rows_u16: np.ndarray,
    teacher_v7: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> float:
    student.eval()
    n = rows_u16.shape[0]
    abs_sum = 0.0
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        r_t = torch.from_numpy(rows_u16[s:e].astype(np.int32)).to(device)
        preds = student(extract_model_inputs(fe, r_t, student.input_kind)).float().cpu().numpy()
        abs_sum += float(np.abs(preds - teacher_v7[s:e]).sum())
    if device.type == "mps":
        torch.mps.synchronize()
    return abs_sum / max(1, n * 7)


def compute_has_hole(rows_u16: np.ndarray) -> np.ndarray:
    covered = np.zeros(rows_u16.shape[0], dtype=np.uint16)
    has_hole = np.zeros(rows_u16.shape[0], dtype=bool)
    for r in range(20):
        row = rows_u16[:, r] & np.uint16(0x3FF)
        has_hole |= ((~row) & covered & np.uint16(0x3FF)) != 0
        covered |= row
    return has_hole


def compute_max_height(rows_u16: np.ndarray) -> np.ndarray:
    nonzero = (rows_u16 & np.uint16(0x3FF)) != 0
    any_nz = nonzero.any(axis=1)
    first_r = np.argmax(nonzero, axis=1)
    return np.where(any_nz, 20 - first_r, 0).astype(np.uint8)


def dedup_aux_boards(rows_u16: np.ndarray, is_term: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicates aux boards by exact 20x10 masked rows, OR-aggregating terminal flags."""
    masked = np.ascontiguousarray(rows_u16 & np.uint16(0x3FF))
    view = masked.view(np.dtype((np.void, masked.shape[1] * 2))).ravel()
    _, first_idx, inv = np.unique(view, return_index=True, return_inverse=True)
    uniq_rows = masked[first_idx]
    uniq_term = np.zeros(len(first_idx), dtype=bool)
    np.logical_or.at(uniq_term, inv, is_term)
    return uniq_rows, uniq_term


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", required=True, help="Master .pt checkpoint")
    parser.add_argument("--student-arch", default="conv_row_s")
    parser.add_argument("--init-ckpt", default="", help="Optional warm-start checkpoint for student")
    parser.add_argument("--save-name", required=True, help="Promoted stem (writes <out-dir>/<save-name>.pt)")
    parser.add_argument("--dig-train", required=True, help="Messy 2-ply SRDIGT02 dataset")
    parser.add_argument("--aux-train", required=True, help="Clean-fringe / danger / OOD SRDIGT02 dataset")
    parser.add_argument("--clean-tb-file", required=True, help="SRCTB001 0-hole TB board pool")
    parser.add_argument("--val", required=True, help="Dig validation SRDIGT02")
    parser.add_argument("--val-clean", required=True, help="Clean/OOD validation SRDIGT02")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-decisions", type=int, default=128)
    parser.add_argument("--aux-batch", type=int, default=1024)
    parser.add_argument("--clean-tb-per-epoch", type=int, default=300000)
    parser.add_argument("--clean-tb-height-alpha", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--w-dig-v7", type=float, default=2.0)
    parser.add_argument("--w-dig-gt", type=float, default=1.0)
    parser.add_argument("--w-rank-gt", type=float, default=0.75)
    parser.add_argument("--w-rank-teacher", type=float, default=0.75)
    parser.add_argument("--w-aux-v7", type=float, default=1.5)
    parser.add_argument("--w-clean-tb", type=float, default=1.5)
    parser.add_argument("--huber-delta", type=float, default=0.15)
    parser.add_argument("--temp-gt", type=float, default=0.35)
    parser.add_argument("--temp-teacher", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--out-dir", default="experimental/das_tablebase/data/l18_nnb/dig_arch_lab")
    args = parser.parse_args()

    if args.aux_batch <= 0 or args.clean_tb_per_epoch <= 0 or args.epochs <= 0:
        raise SystemExit("--aux-batch, --clean-tb-per-epoch, and --epochs must all be >= 1")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    save_dir = Path(args.out_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    fe = BoardFeatureExtractor().to(device)

    print(f"Device: {device} | Loading datasets & Master {args.teacher}...", flush=True)
    dig_ds = load_srdigt02(args.dig_train)
    aux_ds = load_srdigt02(args.aux_train)
    clean_tb_ds = load_srctb001(args.clean_tb_file)
    val_ds = load_srdigt02(args.val)
    val_clean_ds = load_srdigt02(args.val_clean)
    for tag, ds in [("dig", dig_ds), ("aux", aux_ds), ("val", val_ds), ("val_clean", val_clean_ds)]:
        assert ds.play_mode == 1, f"{tag} must be NNB (play_mode=1), got {ds.play_mode}"
        assert ds.level == dig_ds.level and abs(ds.gamma - dig_ds.gamma) < 1e-6 and ds.discount_mode == dig_ds.discount_mode, (
            f"Regime mismatch on {tag}: level={ds.level} gamma={ds.gamma} dm={ds.discount_mode}"
        )
    assert clean_tb_ds.level == dig_ds.level, f"Level mismatch: {clean_tb_ds.level} vs {dig_ds.level}"

    val_messy_mask = precompute_messy_mask(val_ds)
    val_clean_has_hole = compute_has_hole(val_clean_ds.mv_after_rows)

    t_ckpt = torch.load(args.teacher, map_location="cpu", weights_only=False)
    teacher = build_model(t_ckpt["model_name"]).to(device)
    teacher.load_state_dict(t_ckpt["state_dict"])
    teacher.eval()
    print(f"Loaded Master ({t_ckpt['model_name']}, {count_params(teacher):,} params)", flush=True)

    # Deduplicate aux_train boards & height-stratify so tall-slab OOD (H=12..18) isn't diluted
    dig_is_term = (dig_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0
    aux_raw_term = (aux_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0
    aux_uniq_rows, aux_uniq_term = dedup_aux_boards(aux_ds.mv_after_rows, aux_raw_term)
    aux_max_h = compute_max_height(aux_uniq_rows)
    aux_probs = build_height_stratified_probs(aux_max_h, alpha=0.5, min_bucket_floor=500.0)
    print(
        f"Aux boards deduplicated: {aux_ds.total_moves:,} -> {len(aux_uniq_rows):,} unique "
        f"(term={int(aux_uniq_term.sum()):,}, H>=12={int((aux_max_h >= 12).sum()):,})",
        flush=True,
    )
    val_is_term = (val_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0

    print("Pre-scoring dig_train (all 7 heads)...", flush=True)
    dig_t_v7 = prescore_teacher_all7(teacher, fe, dig_ds.mv_after_rows, dig_is_term, device)
    print("Pre-scoring aux_train unique boards (all 7 heads)...", flush=True)
    aux_t_v7 = prescore_teacher_all7(teacher, fe, aux_uniq_rows, aux_uniq_term, device)
    print("Pre-scoring val (all 7 heads for fidelity tracking)...", flush=True)
    val_t_v7 = prescore_teacher_all7(teacher, fe, val_ds.mv_after_rows, val_is_term, device)

    # Free teacher weights from MPS memory before student training
    del teacher
    if device.type == "mps":
        torch.mps.empty_cache()

    # Build Master runtime Q for soft decision distillation (exact TB value on IN_TB moves)
    dig_is_in_tb = (dig_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_IN_TB) != 0
    dig_t_v1 = dig_t_v7[np.arange(dig_ds.total_moves), dig_ds.mv_cur_piece]
    dig_t_v_eff = np.where(dig_is_in_tb, dig_ds.mv_cont_bellman, np.maximum(0.0, dig_t_v1))
    dig_t_q = (dig_ds.mv_reward + dig_ds.mv_disc * dig_t_v_eff).astype(np.float32)

    # Build Student
    student = build_model(args.student_arch).to(device)
    if args.init_ckpt:
        s_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        student.load_state_dict(s_ckpt["state_dict"])
        print(f"Warm-initialized student from {args.init_ckpt}", flush=True)
    sample_r = torch.from_numpy(val_ds.mv_after_rows[:16].astype(np.int32)).to(device)
    n_params = count_params(student)
    macs = estimate_macs_per_board(student, extract_model_inputs(fe, sample_r, student.input_kind))

    steps_per_epoch = math.ceil(dig_ds.num_decisions / args.batch_decisions)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, min(steps_per_epoch, total_steps // 10))
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    tb_probs = (
        build_height_stratified_probs(clean_tb_ds.max_h, args.clean_tb_height_alpha)
        if args.clean_tb_height_alpha > 0.0
        else None
    )
    tb_batch = max(1, int(round(args.clean_tb_per_epoch / max(1, steps_per_epoch))))

    dig_rows_i32 = dig_ds.mv_after_rows.astype(np.int32)
    aux_rows_i32 = aux_uniq_rows.astype(np.int32)
    dig_sup = ((dig_ds.mv_flags & OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0).astype(np.float32)
    dig_rank_en = (dig_ds.dec_reserved0 == 0).astype(np.float32)
    inv_t_gt = 1.0 / args.temp_gt
    inv_t_tch = 1.0 / args.temp_teacher

    print(
        f"\n=== Distilling {args.save_name} ({args.student_arch}) | params={n_params:,} | "
        f"MACs={macs:,} | epochs={args.epochs} | steps/ep={steps_per_epoch} | "
        f"aux={args.aux_batch}/step | tb={tb_batch}/step ({tb_batch * steps_per_epoch:,}/ep) ===",
        flush=True,
    )

    history = []
    t_start = time.time()
    val_m: dict = {}
    cln_m: dict = {}
    dist_mae = 0.0

    for ep in range(1, args.epochs + 1):
        student.train()
        t_ep = time.time()
        batches = make_decision_batches(dig_ds, args.batch_decisions, rng)
        aux_idx_ep = rng.choice(len(aux_uniq_rows), size=len(batches) * args.aux_batch, replace=True, p=aux_probs)
        if tb_probs is not None:
            tb_idx_ep = rng.choice(
                clean_tb_ds.num_boards, size=len(batches) * tb_batch, replace=True, p=tb_probs
            )
        else:
            tb_idx_ep = rng.integers(0, clean_tb_ds.num_boards, size=len(batches) * tb_batch)

        for step_i, (mv_idx, dec_pos, slot_pos, d_cnt, d_idx) in enumerate(batches):
            b_dec = len(d_cnt)
            max_m = int(d_cnt.max())
            m_dig = len(mv_idx)

            a_idx = aux_idx_ep[step_i * args.aux_batch : (step_i + 1) * args.aux_batch]
            t_idx = tb_idx_ep[step_i * tb_batch : (step_i + 1) * tb_batch]

            r_dig = torch.from_numpy(dig_rows_i32[mv_idx]).to(device)
            r_aux = torch.from_numpy(aux_rows_i32[a_idx]).to(device)
            r_tb = torch.from_numpy(clean_tb_ds.rows[t_idx].astype(np.int32)).to(device)

            # Single mixed forward pass across dig + aux + clean TB for consistent BatchNorm2d
            comb_rows = torch.cat([r_dig, r_aux, r_tb], dim=0)
            comb_inp = extract_model_inputs(fe, comb_rows, student.input_kind)

            optimizer.zero_grad(set_to_none=True)
            comb_out = student(comb_inp).float()
            out_dig = comb_out[:m_dig]
            out_aux = comb_out[m_dig : m_dig + args.aux_batch]
            out_tb = comb_out[m_dig + args.aux_batch :]

            # 1. Dig 7-head Master distillation + 1-head ground-truth value
            t_dig_v7 = torch.from_numpy(dig_t_v7[mv_idx]).to(device)
            loss_dig_v7 = F.huber_loss(out_dig, t_dig_v7, delta=args.huber_delta)

            cur_p = torch.from_numpy(dig_ds.mv_cur_piece[mv_idx]).to(device)
            pred_v = out_dig.gather(1, cur_p.unsqueeze(1)).squeeze(1)
            gt_cont = torch.from_numpy(dig_ds.mv_cont_bellman[mv_idx]).to(device)
            sup_b = torch.from_numpy(dig_sup[mv_idx]).to(device)
            dec_pos_t = torch.from_numpy(dec_pos).to(device)
            slot_pos_t = torch.from_numpy(slot_pos).to(device)

            gt_elem = F.huber_loss(pred_v, gt_cont, delta=0.20, reduction="none") * sup_b
            dec_v_sum = torch.zeros(b_dec, device=device).scatter_add_(0, dec_pos_t, gt_elem)
            dec_v_cnt = torch.zeros(b_dec, device=device).scatter_add_(0, dec_pos_t, sup_b).clamp(min=1.0)
            loss_dig_gt = (dec_v_sum / dec_v_cnt).mean()

            # 2. Decision ranking distillation (both ground-truth 2-ply Q and Master Q)
            rew_b = torch.from_numpy(dig_ds.mv_reward[mv_idx]).to(device)
            disc_b = torch.from_numpy(dig_ds.mv_disc[mv_idx]).to(device)
            gt_q = torch.from_numpy(dig_ds.mv_q_bellman[mv_idx]).to(device)
            tch_q = torch.from_numpy(dig_t_q[mv_idx]).to(device)
            rank_en = torch.from_numpy(dig_rank_en[d_idx]).to(device)

            pred_q = rew_b + disc_b * pred_v
            pred_pad = torch.full((b_dec, max_m), -1e9, device=device)
            gt_pad = torch.full((b_dec, max_m), -1e9, device=device)
            tch_pad = torch.full((b_dec, max_m), -1e9, device=device)
            pred_pad[dec_pos_t, slot_pos_t] = pred_q
            gt_pad[dec_pos_t, slot_pos_t] = gt_q
            tch_pad[dec_pos_t, slot_pos_t] = tch_q

            valid = gt_pad > -1e8
            gt_max = gt_pad.max(dim=1).values
            gt_min = torch.where(valid, gt_pad, torch.full_like(gt_pad, 1e9)).min(dim=1).values
            has_sig = (gt_max > gt_min + 1e-9).float() * rank_en
            sig_denom = has_sig.sum().clamp(min=1.0)

            p_gt = F.softmax(gt_pad * inv_t_gt, dim=1)
            log_q_gt = F.log_softmax(pred_pad * inv_t_gt, dim=1)
            ce_gt = -(p_gt * torch.where(valid, log_q_gt, torch.zeros_like(log_q_gt))).sum(dim=1)
            loss_rank_gt = (ce_gt * has_sig).sum() / sig_denom

            p_tch = F.softmax(tch_pad * inv_t_tch, dim=1)
            log_q_tch = F.log_softmax(pred_pad * inv_t_tch, dim=1)
            ce_tch = -(p_tch * torch.where(valid, log_q_tch, torch.zeros_like(log_q_tch))).sum(dim=1)
            loss_rank_tch = (ce_tch * has_sig).sum() / sig_denom

            # 3. Auxiliary fringe/OOD 7-head Master distillation + Clean 0-hole TB 7-head Huber
            t_aux_v7 = torch.from_numpy(aux_t_v7[a_idx]).to(device)
            loss_aux = F.huber_loss(out_aux, t_aux_v7, delta=args.huber_delta)

            tb_vals = torch.from_numpy(clean_tb_ds.vals[t_idx]).to(device)
            loss_tb = F.huber_loss(out_tb, tb_vals, delta=args.huber_delta)

            loss = (
                args.w_dig_v7 * loss_dig_v7
                + args.w_dig_gt * loss_dig_gt
                + args.w_rank_gt * loss_rank_gt
                + args.w_rank_teacher * loss_rank_tch
                + args.w_aux_v7 * loss_aux
                + args.w_clean_tb * loss_tb
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

        if device.type == "mps":
            torch.mps.synchronize()
        ep_sec = time.time() - t_ep

        val_m = evaluate_model(student, fe, val_ds, val_messy_mask, device, use_bf16=False)
        cln_m = evaluate_clean_split(student, fe, val_clean_ds, val_clean_has_hole, device)
        dist_mae = compute_distill_mae(student, fe, val_ds.mv_after_rows, val_t_v7, device)
        history.append({"epoch": ep, "ep_sec": round(ep_sec, 1), "distill_mae": round(dist_mae, 4), **val_m, **cln_m})
        print(
            f"  ep {ep:2d}/{args.epochs} ({ep_sec:4.1f}s) | Qreg={val_m['mean_q_regret']:.4f} "
            f"(T1={val_m.get('t1_q_regret',0):.4f} T2={val_m.get('t2_q_regret',0):.4f} T3={val_m.get('t3_q_regret',0):.4f}) | "
            f"top1={val_m['top1_acc']*100:5.2f}% b>0.5={val_m['blunder_050']*100:4.2f}% | "
            f"MAE={val_m['cont_mae']:.4f} p95={val_m['messy_p95']:+.4f} | "
            f"inTB0h={cln_m['inTB_0h_mae']:.4f} (p95={cln_m['inTB_0h_p95']:+.4f}) out0h_p95={cln_m['out_0h_p95']:+.4f} | "
            f"vsMaster={dist_mae:.4f}",
            flush=True,
        )

    out_pt = save_dir / f"{args.save_name}.pt"
    tmp_pt = save_dir / f"{args.save_name}.pt.tmp"
    torch.save(
        {
            "model_name": args.student_arch,
            "state_dict": student.state_dict(),
            "metrics": {**val_m, **cln_m, "distill_mae": dist_mae},
            "epoch": args.epochs,
            "teacher": str(args.teacher),
        },
        tmp_pt,
    )
    tmp_pt.replace(out_pt)
    (save_dir / f"{args.save_name}_result.json").write_text(
        json.dumps(
            {
                "model": args.save_name,
                "arch": args.student_arch,
                "teacher": str(args.teacher),
                "params": n_params,
                "macs_per_board": macs,
                "train_sec": round(time.time() - t_start, 1),
                "final_metrics": {**val_m, **cln_m, "distill_mae": dist_mae},
                "history": history,
            },
            indent=2,
        )
    )
    print(f"Saved distilled student -> {out_pt} ({time.time() - t_start:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
