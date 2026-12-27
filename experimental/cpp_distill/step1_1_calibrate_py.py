#!/usr/bin/env python3
"""Phase 1 Step 1.1: Calibrate neutral stopping sets N_r, rho_r, boundary continuity,
and (A, S) <-> V_teacher correlation for MPS-backed anchor teachers:
  - Anchor 1 (max5 = 6, 10 Hz L19): c9/best.pt (anchored at parentLines=20, childLines=20+lc)
  - Anchor 2 (max5 = 10, 10 Hz L18): tb_spatial_g980_v3_m250.nnb.tb.bin + conv_row_M_universal_g980_v3.pt
"""

from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experimental" / "dig_arch_lab"))
sys.path.insert(0, str(REPO_ROOT / "experimental" / "tabula_rasa_pilot"))

from data import BoardFeatureExtractor  # noqa: E402
from models import ConvRowTransformer, build_model  # noqa: E402
import train_pilot as tp  # noqa: E402

PROBE_NAMES = [
    "empty", "clean_H4", "clean_H8", "clean_H10", "clean_H12", "clean_H14",
    "clean_H16", "clean_H18", "3hole_H10", "3hole_H12", "3hole_H14", "spire_H18",
]

NES_STAT_PROB = np.array([
    46655, 47988, 46655, 47989, 49284, 49321, 48024,
], dtype=np.float64) / 335916.0

NES_TRANS_PROB = np.array([
    [2, 10, 10, 10, 10, 12, 10],
    [10, 4, 10, 10, 10, 10, 10],
    [10, 10, 2, 10, 12, 10, 10],
    [10, 10, 10, 2, 12, 10, 10],
    [10, 10, 10, 10, 2, 10, 12],
    [10, 10, 10, 10, 10, 4, 10],
    [10, 10, 10, 12, 10, 10, 2],
], dtype=np.float32) / 64.0

NES_REW_TEQ = np.array([0.0, 40.0 / 1200.0, 100.0 / 1200.0, 300.0 / 1200.0, 1.0], dtype=np.float32)


def load_distill_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(REPO_ROOT / "build/py_dylibs/libcpp_distill.dylib"))
    lib.distill_session_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
    lib.distill_session_create.restype = ctypes.c_void_p
    lib.distill_session_destroy.argtypes = [ctypes.c_void_p]
    lib.distill_session_reset.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
    ]
    lib.distill_session_expand.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.distill_session_expand.restype = ctypes.c_int
    lib.distill_session_get_cands.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.distill_session_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    lib.distill_session_get_results.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.distill_lookup_nnb_tb.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
    ]
    lib.distill_lookup_nnb_tb.restype = ctypes.c_int
    lib.distill_compute_metrics.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.distill_build_ood_probes.argtypes = [ctypes.POINTER(ctypes.c_uint16)]
    return lib


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    def avg_ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a)
        ranks = np.empty_like(a, dtype=np.float64)
        n = len(a)
        i = 0
        while i < n:
            j = i + 1
            while j < n and a[order[j]] == a[order[i]]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + j - 1)
            i = j
        return ranks
    rx, ry = avg_ranks(x), avg_ranks(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def load_c9(device: torch.device):
    ck = torch.load(
        REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_s1_m_c0_c9/c9/best.pt",
        map_location="cpu", weights_only=False,
    )
    model = ConvRowTransformer(
        in_channels=3, stem_channels=32, d_model=128, nhead=4, ffn_dim=256, num_layers=4,
        use_hlgauss=True, global_dim=6, hl_num_bins=int(ck["num_bins"]),
        hl_v_min=float(ck["v_min"]), hl_v_max=float(ck["v_max"]), num_heads=7,
    )
    model.load_state_dict(ck["state_dict"], strict=True)
    model.to(device).eval()
    return model


def load_l18_spatial(device: torch.device):
    ck = torch.load(
        REPO_ROOT / "experimental/das_tablebase/data/l18_nnb/dig_arch_lab/conv_row_M_universal_g980_v3.pt",
        map_location="cpu", weights_only=False,
    )
    model = build_model(ck["model_name"])
    model.load_state_dict(ck["state_dict"], strict=True)
    model.to(device).eval()
    return model


@torch.no_grad()
def eval_c9_boards(model, fe, rows: np.ndarray, prev_pieces: np.ndarray,
                   lines: np.ndarray, device: torch.device, batch_size: int = 6144) -> np.ndarray:
    """Evaluate c9/best.pt; prev_pieces == -1 averages with NES stationary distribution."""
    n = rows.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float32)
    lv = np.full(n, 19, dtype=np.int32)
    # Run next_piece mode: output (B, 7) -> transition weighted for prev>=0, stationary for prev<0
    out = np.empty(n, dtype=np.float32)
    # Build (B, 7) via tp.infer_values? For prev_pieces >= 0 use tp.infer_values directly;
    # for prev_pieces == -1 average across all 7 heads with NES_STAT_PROB.
    stat_mask = prev_pieces < 0
    if not np.any(stat_mask):
        return tp.infer_values(
            model, fe, rows, prev_pieces.astype(np.uint8), lines.astype(np.int32), lv,
            100, device, batch_size, False, value_mode="next_piece",
        )
    # General path: evaluate all 7 heads via tp.infer_all7_values
    v7 = tp.infer_all7_values(
        model, fe, np.ascontiguousarray(rows, dtype=np.uint16),
        lines.astype(np.int32), lv, 100, device, batch_size, False,
    )
    v7 = np.clip(v7, 0.0, float(model.head.v_max))
    w = np.where(
        stat_mask[:, None],
        NES_STAT_PROB[None, :],
        NES_TRANS_PROB[np.clip(prev_pieces, 0, 6)],
    )
    return (v7 * w).sum(axis=-1).astype(np.float32)


@torch.no_grad()
def eval_l18_boards(model, fe, lib, sess, rows: np.ndarray, prev_pieces: np.ndarray,
                    device: torch.device, batch_size: int = 6144) -> np.ndarray:
    """Evaluate Anchor 2 (TB hit in C++ + ConvRowTransformer on misses)."""
    n = rows.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float32)
    rows_c = np.ascontiguousarray(rows, dtype=np.uint16)
    pp_c = np.ascontiguousarray(prev_pieces, dtype=np.int32)
    hit = np.empty(n, dtype=np.uint8)
    val = np.empty(n, dtype=np.float32)
    lib.distill_lookup_nnb_tb(
        sess, n,
        rows_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        pp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        val.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    miss_idx = np.flatnonzero(hit == 0)
    if len(miss_idx) > 0:
        stat_w = torch.tensor(NES_STAT_PROB, dtype=torch.float32, device=device)
        for s in range(0, len(miss_idx), batch_size):
            sub = miss_idx[s:min(len(miss_idx), s + batch_size)]
            r_t = torch.from_numpy(rows_c[sub].astype(np.int32)).to(device)
            ch = fe.extract_spatial_planes(r_t)
            v7 = model(ch).clamp(min=0.0)  # (B, 7) indexed by prevPiece
            pp = pp_c[sub]
            res = torch.empty(len(sub), dtype=torch.float32, device=device)
            sm = torch.from_numpy(pp < 0).to(device)
            if sm.any():
                res[sm] = (v7[sm] * stat_w).sum(dim=-1)
            if (~sm).any():
                idx = torch.from_numpy(np.clip(pp[~(pp < 0)], 0, 6)).long().to(device)
                res[~sm] = v7[~sm].gather(1, idx.unsqueeze(1)).squeeze(1)
            val[sub] = res.cpu().numpy()
    return val


def run_batched_crn(lib, sess, start_rows: np.ndarray, k_trials: int, rho: float,
                    v_empty: float, eval_fn, gamma: float | None,
                    force_step1: bool, seed_base: int, anchor_c9: bool) -> tuple[np.ndarray, np.ndarray, float, float]:
    n_boards = start_rows.shape[0]
    total_slots = n_boards * k_trials
    tiled_rows = np.repeat(start_rows, k_trials, axis=0)
    seeds = np.empty(total_slots, dtype=np.uint64)
    for i in range(n_boards):
        for k in range(k_trials):
            seeds[i * k_trials + k] = np.uint64((seed_base + i * 1009 + k * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)

    tiled_c = np.ascontiguousarray(tiled_rows, dtype=np.uint16)
    lib.distill_session_reset(
        sess, total_slots,
        tiled_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        1 if force_step1 else 0,
    )

    tb_hits_tot = 0
    cand_tot = 0
    n_act_c = ctypes.c_int(0)
    while True:
        n_cands = lib.distill_session_expand(sess, ctypes.byref(n_act_c))
        n_act = n_act_c.value
        if n_act == 0:
            break
        offs = np.empty(n_act + 1, dtype=np.int32)
        c_rows = np.empty((n_cands, 20), dtype=np.uint16)
        c_lc = np.empty(n_cands, dtype=np.uint8)
        c_piece = np.empty(n_cands, dtype=np.uint8)
        c_intb = np.empty(n_cands, dtype=np.uint8)
        c_tbval = np.empty(n_cands, dtype=np.float32)
        lib.distill_session_get_cands(
            sess,
            offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            c_lc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c_piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c_intb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c_tbval.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        cand_tot += n_cands
        miss = np.flatnonzero(c_intb == 0)
        tb_hits_tot += (n_cands - len(miss))
        v_next = c_tbval
        if len(miss) > 0:
            if anchor_c9:
                child_lines = (20 + c_lc[miss].astype(np.int32))
                v_next[miss] = eval_fn(c_rows[miss], c_piece[miss].astype(np.int32), child_lines)
            else:
                v_next[miss] = eval_fn(c_rows[miss], c_piece[miss].astype(np.int32), None)
        rew = NES_REW_TEQ[c_lc]
        if gamma is not None:
            disc = np.power(gamma, c_lc.astype(np.float32))
            q = rew + disc * v_next
        else:
            q = rew + v_next

        chosen = np.empty(n_act, dtype=np.int32)
        for a in range(n_act):
            s0, s1 = int(offs[a]), int(offs[a + 1])
            chosen[a] = int(np.argmax(q[s0:s1]))
        lib.distill_session_step(sess, chosen.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))

    f_rows = np.empty((total_slots, 20), dtype=np.uint16)
    f_prev = np.empty(total_slots, dtype=np.uint8)
    f_dead = np.empty(total_slots, dtype=np.uint8)
    f_neut = np.empty(total_slots, dtype=np.uint8)
    f_steps = np.empty(total_slots, dtype=np.int32)
    f_lines = np.empty(total_slots, dtype=np.int32)
    f_rew = np.empty(total_slots, dtype=np.float32)
    lib.distill_session_get_results(
        sess,
        f_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        f_prev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        f_dead.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        f_neut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        f_steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        f_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        f_rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    alive_mask = (f_dead == 0)
    dv = np.zeros(total_slots, dtype=np.float32)
    if np.any(alive_mask):
        ai = np.flatnonzero(alive_mask)
        pp = np.where(f_prev[ai] < 7, f_prev[ai].astype(np.int32), -1)
        fl = np.full(len(ai), 20, dtype=np.int32) if anchor_c9 else None
        dv[ai] = eval_fn(f_rows[ai], pp, fl) - v_empty

    a_trial = np.where(alive_mask, f_rew - (rho / 4.0) * f_lines + dv, f_rew)
    s_out = alive_mask.reshape(n_boards, k_trials).mean(axis=1)
    a_out = a_trial.reshape(n_boards, k_trials).mean(axis=1)
    avg_steps = float(f_steps.mean())
    to_frac = float(((f_dead == 0) & (f_neut == 0)).mean())
    if cand_tot > 0 and not anchor_c9:
        print(f"    (TB fast-path hit rate during rollouts: {100.0 * tb_hits_tot / cand_tot:.1f}%)")
    return s_out, a_out, avg_steps, to_frac


def calibrate_py_anchor(label: str, lib, gravity: int, h_neut: int, tb_path: str | None,
                        eval_fn, gamma: float | None, anchor_c9: bool, seed: int) -> None:
    t0 = time.time()
    sess = lib.distill_session_create(
        gravity, 0, h_neut, 80, tb_path.encode() if tb_path else None,
    )
    assert sess, f"Failed to create session for {label}"
    empty_row = np.zeros((1, 20), dtype=np.uint16)
    v_empty = float(eval_fn(empty_row, np.array([-1], dtype=np.int32),
                            np.array([20], dtype=np.int32) if anchor_c9 else None)[0])
    print("\n====================================================================")
    print(f"Step 1.1 Calibration: {label} (hNeut={h_neut}, V_teacher(empty)={v_empty:.4f})")
    print("====================================================================")

    # 1. Measure equilibrium rho via 80 greedy games of 250 steps (using a high-maxSteps session with hNeut=-1)
    eq_sess = lib.distill_session_create(
        gravity, 0, -1, 250, tb_path.encode() if tb_path else None,
    )
    n_eq = 80
    zeros = np.zeros((n_eq, 20), dtype=np.uint16)
    eq_seeds = np.array([seed + g * 10007 for g in range(n_eq)], dtype=np.uint64)
    lib.distill_session_reset(
        eq_sess, n_eq,
        zeros.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        eq_seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        1,
    )
    # Also collect 200 diverse boards while stepping (with eps noise on half the games!)
    rng = np.random.default_rng(seed)
    n_act_c = ctypes.c_int(0)
    # First run clean equilibrium games (40) for pure rho
    step_i = 0
    while True:
        n_cands = lib.distill_session_expand(eq_sess, ctypes.byref(n_act_c))
        n_act = n_act_c.value
        if n_act == 0:
            break
        offs = np.empty(n_act + 1, dtype=np.int32)
        c_rows = np.empty((n_cands, 20), dtype=np.uint16)
        c_lc = np.empty(n_cands, dtype=np.uint8)
        c_piece = np.empty(n_cands, dtype=np.uint8)
        c_intb = np.empty(n_cands, dtype=np.uint8)
        c_tbval = np.empty(n_cands, dtype=np.float32)
        lib.distill_session_get_cands(
            eq_sess,
            offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            c_lc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c_piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c_intb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c_tbval.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        miss = np.flatnonzero(c_intb == 0)
        v_next = c_tbval
        if len(miss) > 0:
            if anchor_c9:
                v_next[miss] = eval_fn(c_rows[miss], c_piece[miss].astype(np.int32),
                                       20 + c_lc[miss].astype(np.int32))
            else:
                v_next[miss] = eval_fn(c_rows[miss], c_piece[miss].astype(np.int32), None)
        rew = NES_REW_TEQ[c_lc]
        q = rew + (np.power(gamma, c_lc.astype(np.float32)) * v_next if gamma is not None else v_next)
        chosen = np.empty(n_act, dtype=np.int32)
        for a in range(n_act):
            s0, s1 = int(offs[a]), int(offs[a + 1])
            chosen[a] = int(np.argmax(q[s0:s1]))
        lib.distill_session_step(eq_sess, chosen.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        step_i += 1

    f_rows = np.empty((n_eq, 20), dtype=np.uint16)
    f_prev = np.empty(n_eq, dtype=np.uint8)
    f_dead = np.empty(n_eq, dtype=np.uint8)
    f_neut = np.empty(n_eq, dtype=np.uint8)
    f_steps = np.empty(n_eq, dtype=np.int32)
    f_lines = np.empty(n_eq, dtype=np.int32)
    f_rew = np.empty(n_eq, dtype=np.float32)
    lib.distill_session_get_results(
        eq_sess,
        f_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        f_prev.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        f_dead.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        f_neut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        f_steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        f_lines.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        f_rew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    rho = float(4.0 * f_rew.sum() / max(1, int(f_lines.sum())))
    print(f"Equilibrium play ({n_eq} games, {int(f_lines.sum())} lines, surv={100*(1-f_dead.mean()):.1f}%): rho_emp = {rho:.4f} Teq/4L")

    # 2. Sample 200 diverse boards using noisy rollouts (eps=0.0, 0.15, 0.35 across 120 games)
    n_samp = 120
    zeros_s = np.zeros((n_samp, 20), dtype=np.uint16)
    s_seeds = np.array([seed + 50000 + g * 10007 for g in range(n_samp)], dtype=np.uint64)
    lib.distill_session_reset(
        eq_sess, n_samp,
        zeros_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        s_seeds.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        1,
    )
    eps_by_slot = np.array([0.0 if g % 3 == 0 else (0.15 if g % 3 == 1 else 0.35) for g in range(n_samp)])
    targets = [40, 50, 60, 50]
    counts = [0, 0, 0, 0]
    cal_rows_list: list[np.ndarray] = []
    cal_strata: list[int] = []
    for stp in range(120):
        if sum(counts) >= 200:
            break
        n_cands = lib.distill_session_expand(eq_sess, ctypes.byref(n_act_c))
        n_act = n_act_c.value
        if n_act == 0:
            break
        offs = np.empty(n_act + 1, dtype=np.int32)
        c_rows = np.empty((n_cands, 20), dtype=np.uint16)
        c_lc = np.empty(n_cands, dtype=np.uint8)
        c_piece = np.empty(n_cands, dtype=np.uint8)
        c_intb = np.empty(n_cands, dtype=np.uint8)
        c_tbval = np.empty(n_cands, dtype=np.float32)
        lib.distill_session_get_cands(
            eq_sess,
            offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            c_lc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c_piece.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c_intb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c_tbval.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        miss = np.flatnonzero(c_intb == 0)
        v_next = c_tbval
        if len(miss) > 0:
            if anchor_c9:
                v_next[miss] = eval_fn(c_rows[miss], c_piece[miss].astype(np.int32),
                                       20 + c_lc[miss].astype(np.int32))
            else:
                v_next[miss] = eval_fn(c_rows[miss], c_piece[miss].astype(np.int32), None)
        rew = NES_REW_TEQ[c_lc]
        q = rew + (np.power(gamma, c_lc.astype(np.float32)) * v_next if gamma is not None else v_next)
        chosen = np.empty(n_act, dtype=np.int32)
        picked_rows = np.empty((n_act, 20), dtype=np.uint16)
        for a in range(n_act):
            s0, s1 = int(offs[a]), int(offs[a + 1])
            if rng.random() < eps_by_slot[a % n_samp]:
                c_idx = int(rng.integers(0, s1 - s0))
            else:
                c_idx = int(np.argmax(q[s0:s1]))
            chosen[a] = c_idx
            picked_rows[a] = c_rows[s0 + c_idx]
        lib.distill_session_step(eq_sess, chosen.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))

        if stp >= 6 and stp % 4 == 0:
            ml9 = np.empty(n_act, dtype=np.int32)
            mall = np.empty(n_act, dtype=np.int32)
            c9h = np.empty(n_act, dtype=np.int32)
            nh = np.empty(n_act, dtype=np.int32)
            mad = np.empty(n_act, dtype=np.int32)
            lib.distill_compute_metrics(
                n_act, picked_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ml9.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                mall.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                c9h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                nh.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                mad.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            for a in range(n_act):
                is_neut = (nh[a] == 0 and c9h[a] == 0 and ml9[a] <= h_neut and mad[a] <= 2)
                st = -1
                if is_neut and ml9[a] == h_neut:
                    st = 0
                elif (not is_neut) and nh[a] == 0 and mall[a] <= h_neut + 4:
                    st = 1
                elif (not is_neut) and nh[a] >= 1 and mall[a] <= h_neut + 5:
                    st = 2
                elif (not is_neut) and mall[a] > h_neut + 5:
                    st = 3
                if st >= 0 and counts[st] < targets[st]:
                    cal_rows_list.append(picked_rows[a].copy())
                    cal_strata.append(st)
                    counts[st] += 1
                    if sum(counts) >= 200:
                        break
    lib.distill_session_destroy(eq_sess)

    cal_rows = np.stack(cal_rows_list, axis=0)
    cal_strata_arr = np.array(cal_strata, dtype=np.int32)
    v_teachers = eval_fn(
        cal_rows, np.full(len(cal_rows), -1, dtype=np.int32),
        np.full(len(cal_rows), 20, dtype=np.int32) if anchor_c9 else None,
    )
    print(f"Sampled {len(cal_rows)} cal boards: boundary(H={h_neut})={counts[0]}, clean_above={counts[1]}, dig={counts[2]}, high={counts[3]}")

    # 3. Run K=16 CRN rollouts (force_step1 for boundary stratum 0, normal for strata 1..3)
    k_trials = 16
    bnd_idx = np.flatnonzero(cal_strata_arr == 0)
    non_idx = np.flatnonzero(cal_strata_arr != 0)
    if len(bnd_idx) > 0:
        s_b, a_b, st_b, to_b = run_batched_crn(
            lib, sess, cal_rows[bnd_idx], k_trials, rho, v_empty, eval_fn, gamma,
            force_step1=True, seed_base=seed + 100000, anchor_c9=anchor_c9,
        )
        a_dir = v_teachers[bnd_idx] - v_empty
        print(f"Boundary continuity (H={h_neut}, n={len(bnd_idx)}): S_rollout={s_b.mean():.4f} | mean(A_roll - A_direct)={(a_b - a_dir).mean():+.4f} | MAE={np.abs(a_b - a_dir).mean():.4f} Teq (steps={st_b:.1f}, TO={100*to_b:.2f}%)")

    s_n, a_n, st_n, to_n = run_batched_crn(
        lib, sess, cal_rows[non_idx], k_trials, rho, v_empty, eval_fn, gamma,
        force_step1=False, seed_base=seed + 200000, anchor_c9=anchor_c9,
    )
    print(f"Non-neutral CRN (n={len(non_idx)}, K={k_trials}): avgSteps={st_n:.1f} | timeoutFrac={100*to_n:.2f}%")
    vt_n = v_teachers[non_idx]
    best_lam, best_sp, best_pr = v_empty, -2.0, -2.0
    for lam in np.arange(2.0, 14.5, 0.5):
        comb = np.maximum(0.0, lam * s_n + a_n)
        sp = spearman(comb, vt_n)
        pr = float(np.corrcoef(comb, vt_n)[0, 1])
        if sp > best_sp:
            best_sp, best_pr, best_lam = sp, pr, float(lam)
    comb_v0 = np.maximum(0.0, v_empty * s_n + a_n)
    print(f"  at lambda = V0 ({v_empty:.2f}): Spearman = {spearman(comb_v0, vt_n):.4f}, Pearson = {float(np.corrcoef(comb_v0, vt_n)[0, 1]):.4f}")
    print(f"  best lambda ({best_lam:.2f})   : Spearman = {best_sp:.4f}, Pearson = {best_pr:.4f}")

    # 4. OOD Probes
    probes = np.empty((12, 20), dtype=np.uint16)
    lib.distill_build_ood_probes(probes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)))
    vt_p = eval_fn(probes, np.full(12, -1, dtype=np.int32),
                   np.full(12, 20, dtype=np.int32) if anchor_c9 else None)
    s_p, a_p, _, _ = run_batched_crn(
        lib, sess, probes, k_trials, rho, v_empty, eval_fn, gamma,
        force_step1=False, seed_base=seed + 900000, anchor_c9=anchor_c9,
    )
    print(f"OOD Probe realized (S, A) via CRN (K={k_trials}):")
    for i, name in enumerate(PROBE_NAMES):
        print(f"  {name:12s} : S={s_p[i]:6.3f}  A={a_p[i]:+7.3f}  (V_teacher={vt_p[i]:6.3f})")

    lib.distill_session_destroy(sess)
    print(f"Elapsed: {time.time() - t0:.2f}s")


def main() -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Step 1.1 Python Calibration] device={device}")
    lib = load_distill_lib()
    fe = BoardFeatureExtractor().to(device)

    # Anchor 1: 10 Hz L19 (c9/best.pt)
    c9 = load_c9(device)
    calibrate_py_anchor(
        "Anchor 1: 10 Hz L19 NNB (max5=6, c9/best.pt @ lines=20)",
        lib, gravity=2, h_neut=4, tb_path=None,
        eval_fn=lambda r, pp, ln: eval_c9_boards(c9, fe, r, pp, ln, device),
        gamma=None, anchor_c9=True, seed=140000011,
    )
    del c9

    # Anchor 2: 10 Hz L18 NNB (5M spatial TB + ConvRowTransformer M v3)
    l18_m = load_l18_spatial(device)
    tb18_path = str(REPO_ROOT / "experimental/das_tablebase/data/l18_nnb/dig_arch_lab/tb_spatial_g980_v3_m250.nnb.tb.bin")
    sess_lookup = lib.distill_session_create(3, 0, 5, 80, tb18_path.encode())
    calibrate_py_anchor(
        "Anchor 2: 10 Hz L18 NNB (max5=10, 5M TB + ConvRowM v3)",
        lib, gravity=3, h_neut=5, tb_path=tb18_path,
        eval_fn=lambda r, pp, ln: eval_l18_boards(l18_m, fe, lib, sess_lookup, r, pp, device),
        gamma=0.980, anchor_c9=False, seed=140000012,
    )
    lib.distill_session_destroy(sess_lookup)


if __name__ == "__main__":
    main()
