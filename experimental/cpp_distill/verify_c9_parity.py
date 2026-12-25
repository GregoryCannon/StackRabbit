#!/usr/bin/env python3
"""Phase 0 Step 0.1: Verify local inference parity of tabula_rasa_pilot c9/best.pt."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "experimental" / "dig_arch_lab"))
sys.path.insert(0, str(REPO_ROOT / "experimental" / "tabula_rasa_pilot"))

from data import BoardFeatureExtractor  # noqa: E402
from models import ConvRowTransformer  # noqa: E402
import train_pilot as tp  # noqa: E402
import deep_search as ds  # noqa: E402


def load_c9_model(ckpt_path: Path, device: torch.device) -> tuple[ConvRowTransformer, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ck["model_size"] == "m", f"Expected model_size=='m', got {ck['model_size']}"
    model = ConvRowTransformer(
        in_channels=3,
        stem_channels=32,
        d_model=128,
        nhead=4,
        ffn_dim=256,
        num_layers=4,
        use_hlgauss=True,
        global_dim=6,
        hl_num_bins=int(ck["num_bins"]),
        hl_v_min=float(ck["v_min"]),
        hl_v_max=float(ck["v_max"]),
        num_heads=7,
    )
    model.load_state_dict(ck["state_dict"], strict=True)
    model.to(device).eval()
    return model, ck


def main() -> None:
    ckpt_path = REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_s1_m_c0_c9/c9/best.pt"
    ref_json = REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_s1_m_c0_c9/deep_search_3ply_c0_c9_200g.json"
    ref = json.loads(ref_json.read_text())["results"]["c9_1ply"]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Step 0.1] device={device}, ckpt={ckpt_path.name}")
    model, ck = load_c9_model(ckpt_path, device)
    fe = BoardFeatureExtractor().to(device)
    lib = tp.load_env_lib()

    cfg = ds.DeepSearchConfig(name="1ply", depth=1)
    t0 = time.time()
    res = ds.run_deep_eval(
        lib,
        model,
        fe,
        cfg,
        num_games=200,
        seed=91000000,
        max_lines=int(ck["max_lines"]),
        eval_max_pieces=800,
        start_level=int(ck["start_level"]),
        fixed_level=bool(ck["fixed_level"]),
        value_mode=str(ck["value_mode"]),
        device=device,
        max_batch=6144,
        use_bf16=False,
        return_per_game_scores=False,
        progress_interval_sec=0.0,
    )
    elapsed = time.time() - t0
    print(f"[Parity 200g seed=91M 1ply] elapsed={elapsed:.2f}s  rate={res['uniq_boards_per_sec']:.0f} b/s")
    print(
        f"  LOCAL : mean={res['mean_score']:.1f}  med={res['median_score']:.1f}  "
        f"surv={res['surv_pct']:.2f}%  trt={res['trt_pct']:.4f}%"
    )
    print(
        f"  REF   : mean={ref['mean_score']:.1f}  med={ref['median_score']:.1f}  "
        f"surv={ref['surv_pct']:.2f}%  trt={ref['trt_pct']:.4f}%"
    )
    delta = abs(res["mean_score"] - ref["mean_score"])
    print(f"  |delta_mean| = {delta:.1f}  ({'EXACT/PASS' if delta < 100.0 else 'CHECK'})")

    # Quick stationary query sanity check: compare lines=0, 10, 20, 40 on 500 decisions from sd1 harvest
    hz = np.load(REPO_ROOT / "experimental/tabula_rasa_pilot/runs/l19_100l_sd1_2ply_c0_c9/c9/harvest_data.npz")
    offsets = hz["d_offsets"]
    n_dec = 500
    end_c = int(offsets[n_dec])
    rows = hz["d_rows"][:end_c]
    # Reconstruct prev_piece per candidate
    counts = np.diff(offsets[: n_dec + 1])
    pieces = np.repeat(hz["d_prev_piece"][:n_dec], counts)
    rews = hz["d_reward_teq"][:end_c]
    terms = hz["d_terminal"][:end_c]
    lv = np.full(end_c, 19, dtype=np.int32)

    q_by_line = {}
    for fixed_l in (0, 10, 20, 40):
        ln = np.full(end_c, fixed_l, dtype=np.int32)
        v = tp.infer_values(
            model, fe, rows, pieces, ln, lv, 100, device, 6144, False, value_mode="next_piece"
        )
        q_by_line[fixed_l] = rews + np.where(terms == 0, v, 0.0)

    def top1_agree(qa: np.ndarray, qb: np.ndarray) -> float:
        hits = 0
        for i in range(n_dec):
            s, e = int(offsets[i]), int(offsets[i + 1])
            if int(np.argmax(qa[s:e])) == int(np.argmax(qb[s:e])):
                hits += 1
        return 100.0 * hits / n_dec

    print("[Stationary fixed-line top-1 agreement across 500 sd1 decisions vs lines=20]")
    for fl in (0, 10, 40):
        print(f"  lines={fl:2d} vs lines=20: top1_agree = {top1_agree(q_by_line[fl], q_by_line[20]):.2f}%")


if __name__ == "__main__":
    main()
