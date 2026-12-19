"""Calibration and OOD high-stack monotonicity audit for NNB Level 18 spatial checkpoints.

Uses exact C++ board_key.hpp bit layout (col c -> bit 9 - c, so col 9 right well = 0x3FE),
exact nnue_20row.hpp printOodProbes shapes, and exact core_20row.hpp NES_STATIONARY_PROB weights.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from data import (
    OUT_OF_TB_MOVE_FLAG_IN_TB,
    OUT_OF_TB_MOVE_FLAG_SUPERVISED,
    OUT_OF_TB_MOVE_FLAG_TERMINAL,
    BoardFeatureExtractor,
    SrDigT02Dataset,
    load_srdigt02,
    load_tinydasnet,
)
from models import TinyDasNetModel, build_model
from train_eval import evaluate_model, extract_model_inputs, precompute_messy_mask

# Exact NES_STATIONARY_PROB from core_20row.hpp (T, J, Z, O, S, L, I)
NES_STATIONARY_PROB = np.array(
    [46655, 47988, 46655, 47989, 49284, 49321, 48024], dtype=np.float64
) / 335916.0


def make_clean_right_well(h: int, well_col: int = 9) -> np.ndarray:
    rows = np.zeros(20, dtype=np.int32)
    mask = 0x3FF & ~(1 << (9 - well_col))  # well_col=9 -> 0x3FE (col 9 open)
    if h > 0:
        rows[20 - h :] = mask
    return rows


def make_cpp_holed(h: int, hole_count: int = 3) -> np.ndarray:
    """Exact match to nnue_20row.hpp::printOodProbes makeHoled(h, holeCount)."""
    rows = make_clean_right_well(h, 9)
    for k in range(min(hole_count, max(0, h - 1))):
        r = 19 - k
        c = (k * 3) % 8
        rows[r] &= ~(1 << (9 - c))
    return rows


def make_cpp_spire() -> np.ndarray:
    """Exact match to nnue_20row.hpp::printOodProbes makeSpire() (center spire H=18)."""
    rows = np.zeros(20, dtype=np.int32)
    rows[2:20] = 0x070
    return rows


def build_ood_probes() -> list[tuple[str, np.ndarray]]:
    return [
        ("empty", make_clean_right_well(0)),
        ("clean_H4", make_clean_right_well(4)),
        ("clean_H8", make_clean_right_well(8)),
        ("clean_H10", make_clean_right_well(10)),
        ("clean_H12", make_clean_right_well(12)),
        ("clean_H14", make_clean_right_well(14)),
        ("clean_H16", make_clean_right_well(16)),
        ("clean_H18", make_clean_right_well(18)),
        ("3hole_H10", make_cpp_holed(10, 3)),
        ("3hole_H12", make_cpp_holed(12, 3)),
        ("3hole_H14", make_cpp_holed(14, 3)),
        ("spire_H18", make_cpp_spire()),
    ]


@torch.inference_mode()
def eval_clean_breakdown(
    model: torch.nn.Module,
    fe: BoardFeatureExtractor,
    ds: SrDigT02Dataset,
    device: torch.device,
) -> dict:
    M = ds.total_moves
    pred_v = np.empty(M, dtype=np.float32)
    for s in range(0, M, 4096):
        e = min(M, s + 4096)
        rows = torch.from_numpy(ds.mv_after_rows[s:e].astype(np.int32)).to(device)
        cur_p = torch.from_numpy(ds.mv_cur_piece[s:e]).to(device)
        out = model(extract_model_inputs(fe, rows, model.input_kind)).float()
        pred_v[s:e] = out.gather(1, cur_p.unsqueeze(1)).squeeze(1).cpu().numpy()
    if device.type == "mps":
        torch.mps.synchronize()

    sup = (ds.mv_flags & OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0
    in_tb = (ds.mv_flags & OUT_OF_TB_MOVE_FLAG_IN_TB) != 0
    term = (ds.mv_flags & OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0
    err = pred_v - ds.mv_cont_bellman

    res = {}
    for name, mask in [("in_tb", sup & in_tb), ("term", sup & term), ("out_alive", sup & (~in_tb) & (~term))]:
        if mask.any():
            e_m = err[mask]
            res[f"{name}_n"] = int(mask.sum())
            res[f"{name}_mae"] = float(np.mean(np.abs(e_m)))
            res[f"{name}_bias"] = float(np.mean(e_m))
            res[f"{name}_p95"] = float(np.percentile(e_m, 95))
    return res


@torch.inference_mode()
def audit_one(
    label: str,
    model: torch.nn.Module,
    fe: BoardFeatureExtractor,
    val_crn_ds: SrDigT02Dataset,
    val_crn_messy: np.ndarray,
    val_clean_ds: SrDigT02Dataset | None,
    device: torch.device,
) -> bool:
    model.eval()
    crn_m = evaluate_model(model, fe, val_crn_ds, val_crn_messy, device)
    print(f"\n=== AUDIT: {label} ===", flush=True)
    print(
        f"  [val_crn1k] Qreg={crn_m['mean_q_regret']:.4f} "
        f"(T1={crn_m.get('t1_q_regret', 0.0):.4f} T2={crn_m.get('t2_q_regret', 0.0):.4f} "
        f"T3={crn_m.get('t3_q_regret', 0.0):.4f}) | Top1={crn_m['top1_acc']*100:.2f}% | "
        f"b>0.5={crn_m['blunder_050']*100:.2f}% | MAE={crn_m['cont_mae']:.4f} "
        f"bias={crn_m['cont_bias']:+.4f} | Messy_p95={crn_m['messy_p95']:+.4f} p99={crn_m['messy_p99']:+.4f}",
        flush=True,
    )

    if val_clean_ds is not None:
        cb = eval_clean_breakdown(model, fe, val_clean_ds, device)
        print(
            f"  [val_clean] inTB(n={cb.get('in_tb_n',0)}) MAE={cb.get('in_tb_mae',0):.4f} "
            f"bias={cb.get('in_tb_bias',0):+.4f} p95={cb.get('in_tb_p95',0):+.4f} | "
            f"term(n={cb.get('term_n',0)}) MAE={cb.get('term_mae',0):.4f} p95={cb.get('term_p95',0):+.4f} | "
            f"outAlive(n={cb.get('out_alive_n',0)}) MAE={cb.get('out_alive_mae',0):.4f} "
            f"bias={cb.get('out_alive_bias',0):+.4f} p95={cb.get('out_alive_p95',0):+.4f}",
            flush=True,
        )

    probes = build_ood_probes()
    rows = np.stack([p[1] for p in probes], axis=0)
    rows_t = torch.from_numpy(rows).to(device)
    out = model(extract_model_inputs(fe, rows_t, model.input_kind)).float().cpu().numpy()  # (P, 7)
    ev = (out * NES_STATIONARY_PROB[None, :]).sum(axis=1)
    vals = {name: float(ev[i]) for i, (name, _) in enumerate(probes)}

    print(
        f"  [OOD Clean R-Well] empty={vals['empty']:.3f} H4={vals['clean_H4']:.3f} H8={vals['clean_H8']:.3f} "
        f"H10={vals['clean_H10']:.3f} H12={vals['clean_H12']:.3f} H14={vals['clean_H14']:.3f} "
        f"H16={vals['clean_H16']:.3f} H18={vals['clean_H18']:.3f}",
        flush=True,
    )
    print(
        f"  [OOD Messy C++]    3h_H10={vals['3hole_H10']:.3f} 3h_H12={vals['3hole_H12']:.3f} "
        f"3h_H14={vals['3hole_H14']:.3f} | spire_H18={vals['spire_H18']:.3f}",
        flush=True,
    )

    mono_clean = (
        vals["empty"] > vals["clean_H10"]
        and vals["clean_H10"] > vals["clean_H12"]
        and vals["clean_H12"] > vals["clean_H14"]
        and vals["clean_H14"] >= vals["clean_H16"] - 0.05
        and vals["clean_H16"] >= vals["clean_H18"] - 0.05
    )
    dead_cap = vals["clean_H16"] <= 0.50 and vals["clean_H18"] <= 0.25 and vals["spire_H18"] <= 0.35
    messy_ok = vals["3hole_H12"] < vals["clean_H10"] and vals["3hole_H14"] <= 1.25
    passed = mono_clean and dead_cap and messy_ok
    print(
        f"  [GATE] mono_clean={int(mono_clean)} dead_cap={int(dead_cap)} "
        f"messy_ok={int(messy_ok)} => OOD_PASS={int(passed)}",
        flush=True,
    )
    return passed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-crn", required=True)
    parser.add_argument("--val-clean", default="")
    parser.add_argument("--checkpoints", default="", help="Comma-separated .pt paths")
    parser.add_argument("--cpp-nets", default="", help="Comma-separated label:path C++ SRNNN002 nets")
    parser.add_argument("--fail-on-ood", action="store_true", help="Exit 1 if any .pt fails OOD_PASS")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    fe = BoardFeatureExtractor().to(device)
    val_crn = load_srdigt02(args.val_crn)
    val_crn_messy = precompute_messy_mask(val_crn)
    val_clean = load_srdigt02(args.val_clean) if args.val_clean else None

    if args.cpp_nets:
        for spec in args.cpp_nets.split(","):
            if not spec.strip():
                continue
            label, p = spec.split(":", 1)
            m = TinyDasNetModel.from_cpp(load_tinydasnet(p)).to(device)
            audit_one(f"cpp:{label}", m, fe, val_crn, val_crn_messy, val_clean, device)

    all_pt_passed = True
    if args.checkpoints:
        for p in args.checkpoints.split(","):
            p = p.strip()
            if not p:
                continue
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            m = build_model(ckpt["model_name"]).to(device)
            m.load_state_dict(ckpt["state_dict"])
            ok = audit_one(Path(p).name, m, fe, val_crn, val_crn_messy, val_clean, device)
            all_pt_passed = all_pt_passed and ok

    if args.fail_on_ood and not all_pt_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
