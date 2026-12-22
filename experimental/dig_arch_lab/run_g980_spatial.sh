#!/usr/bin/env zsh
# Exploratory gamma=0.980 NNB Level 18 spatial pipeline via human-approved alpha=1.0
# upward bridge (docs/gamma_transfer_guide.md §6) + 100% native gamma=0.980 dataset
# bootstrap + cold universal spatial net + matched Pass-2 5M spatial re-solve.
#
# Fine-grained resumable stages (START_STAGE default 0):
#   0  : Native gamma=0.980 header seed TB (1-outer fast solve, ~0.5m)
#   10 : Pass-1 5M prescore with gamma=0.975 SRC_CKPT (alpha=1.0 bridge, ~51m)
#   11 : Pass-1 TB_R1 solve (m=0.25) + 4k Soft-MC gate (~2.5m)
#   20 : Native gamma=0.980 C++ walker (256x64, universal loss, ~4.5m)
#   21 : Native gamma=0.980 danger/OOD train (4k) + clean/danger val (2.5k) (~6.2m)
#   22 : Native gamma=0.980 H=40 CRN val (1k M=64) + seed train (3k M=32) (~13.5m)
#   23 : Extract 0-hole clean TB seed pool (~3s)
#   24 : Interim native gamma=0.980 leaf net (g980_seed.pt) + OOD/bias gate (~7.0m)
#   25 : Native gamma=0.980 2-ply messy harvest with g980_seed (6k+14k+2k val, ~35.5m)
#   26 : Extract final 0-hole clean TB pool excluding all val sets (~3s)
#   30 : Train conv_row_M_universal_g980_v1.pt COLD (14 ep, 27k dig+300k/ep clean, ~22.5m)
#   31 : Dual audit (native CRN + 2-ply + clean + OOD/bias gate -> JSON, ~0.5m)
#   40 : Pass-2 5M prescore with conv_row_M_universal_g980_v1.pt (~51m)
#   41 : Dynamic safe-margin Pass-2 solves + 4k Soft-MC gates + lag check (~6.6m)
#   50 : Paired 2,000g full-hybrid (fp32, seed=30M) on passing margins + 500g standalone (~21.5m)
#
# Usage:
#   caffeinate -ims zsh experimental/dig_arch_lab/run_g980_spatial.sh
#   START_STAGE=30 caffeinate -ims zsh experimental/dig_arch_lab/run_g980_spatial.sh

set -euo pipefail

export PYTHONPATH=experimental/dig_arch_lab
PY=.venv_dig/bin/python
START_STAGE="${START_STAGE:-0}"

if [[ ! "$START_STAGE" =~ '^[0-9]+$' ]]; then
  echo "FATAL: START_STAGE must be a non-negative integer, got '$START_STAGE'" >&2
  exit 1
fi

STATES="experimental/das_tablebase/data/l18_nnb/dec10_r5core.states.bin"
BIGFRAC="experimental/das_tablebase/data/l18_nnb/dec10_18stat_nnb_l19bound_g955_5m_g975r5_bigfracB.nn.bin"
OUT="experimental/das_tablebase/data/l18_nnb/dig_arch_lab"

SRC_CKPT="$OUT/conv_row_M_universal_v1.pt"
RELABEL_SRC="$OUT/train_crn24k_m64_h40.bin"
VAL_OLD_CRN="$OUT/val_crn1k_m128_h40.bin"
VAL_OLD_DIG="$OUT/val_r3_2ply_2k.bin"
VAL_OLD_CLEAN="$OUT/val_clean_ood.bin"

# Stage outputs
TB_HARD="$OUT/tb_g980_hard.nnb.tb.bin"
R1_BO_PFX="$OUT/g980_r1_bestout"
TB_R1="$OUT/tb_g980_r1_m250.nnb.tb.bin"

WALKER_NN="$OUT/clean_g980_r1_walker.nn.bin"
TRAIN_DANGER="$OUT/train_danger_ood_g980_4k.bin"
VAL_CLEAN="$OUT/val_clean_ood_g980.bin"
TRAIN_DANGER_2PLY="$OUT/train_danger_2ply_g980_4k.bin"
VAL_CLEAN_2PLY="$OUT/val_clean_2ply_g980.bin"

TRAIN_REL6K="$OUT/train_g980_2ply_rel6k.bin"
TRAIN_LIVE14K="$OUT/train_g980_2ply_live14k.bin"
TRAIN_20K="$OUT/train_g980_2ply_20k.bin"
VAL_2PLY="$OUT/val_g980_2ply_2k.bin"
CLEAN_TB="$OUT/clean_tb_g980_r1_0h.bin"

G980_STEM="conv_row_M_universal_g980_v1"
G980_CKPT="$OUT/${G980_STEM}.pt"
AUDIT_2PLY_JSON="$OUT/audit_${G980_STEM}_2ply.json"

R2_BO_PFX="$OUT/g980_r2_bestout"
PASSED_FILE="$OUT/g980_r2_passed_margins.txt"

# Pre-flight verification of binaries and required inputs
for f in \
  "$PY" \
  "build/solve_20row" \
  "build/train_nn_20row" \
  "build/prescore_nnb_bestout" \
  "build/solve_nnb_from_bestout" \
  "build/crn_dig_harvester" \
  "build/extract_clean_ood_srdigt02" \
  "build/nnb_r2_2ply_harvester" \
  "build/extract_clean_tb_boards" \
  "build/nnb_batched_bench" \
  "$STATES" "$BIGFRAC" "$SRC_CKPT" "$RELABEL_SRC" "$VAL_OLD_CRN" "$VAL_OLD_DIG" "$VAL_OLD_CLEAN"
do
  if [[ ! -e "$f" ]]; then
    echo "FATAL: missing required file/binary: $f" >&2
    exit 1
  fi
done

# Ensure all 4 modified dynamic-gamma C++ binaries are fresher than their source files
for tool in crn_dig_harvester extract_clean_ood_srdigt02 nnb_r2_2ply_harvester nnb_batched_bench; do
  if [[ "experimental/dig_arch_lab/${tool}.cpp" -nt "build/${tool}" ]]; then
    echo "FATAL: build/${tool} is older than ${tool}.cpp — recompile first!" >&2
    exit 1
  fi
done

echo "=================================================================="
echo "Starting gamma=0.980 Native Spatial Pipeline (START_STAGE=$START_STAGE)"
date
echo "=================================================================="

# ------------------------------------------------------------------
# STAGE 0 (~0.5m): Fast native gamma=0.980 SRTBN002 header/keys seed
# ------------------------------------------------------------------
if (( START_STAGE <= 0 )); then
  echo ""
  echo "=== [Stage 0] Seed native gamma=0.980 SRTBN002 header/keys (1-outer fast, ~0.5m) ==="
  date
  ./build/solve_20row \
    --in="$STATES" \
    --out="$TB_HARD" \
    --play-mode=nnb \
    --level=18 \
    --rng=nes \
    --gamma=0.980 \
    --discount-mode=line \
    --max-outer=1 \
    --inner-sweeps=0 \
    --mc-games=0 \
    --threads=10
fi

# ------------------------------------------------------------------
# STAGE 10 (~51m): Human-approved alpha=1.0 upward bridge Pass-1 prescore
# Uses conv_row_M_universal_v1.pt (gamma=0.975, E=6.426) unscaled as
# strictly-from-below scaffolding boundary for Pass-1 ONLY.
# ------------------------------------------------------------------
if (( START_STAGE <= 10 )); then
  echo ""
  echo "=== [Stage 10] Pre-score 5M gamma=0.980 Pass-1 (alpha=1.0 bridge, ~51m) ==="
  date
  "$PY" -u experimental/dig_arch_lab/eval_server.py \
    --bin build/prescore_nnb_bestout \
    --checkpoint "$SRC_CKPT" \
    --all7 --bf16 --max-batch 8192 -- \
    --tb="$TB_HARD" \
    --proxy-nn="$BIGFRAC" \
    --out-prefix="$R1_BO_PFX" \
    --margins=0.25,0.30 \
    --top-k=5 \
    --chunk=32768 \
    --threads=10
fi

# ------------------------------------------------------------------
# STAGE 11 (~2.5m): Solve Pass-1 TB (m=0.25) + 4k Soft-MC gate
# ------------------------------------------------------------------
if (( START_STAGE <= 11 )); then
  echo ""
  echo "=== [Stage 11] Solve Pass-1 TB_R1 (m=0.25) + 4k Soft-MC gate (~2.5m) ==="
  date
  ./build/solve_nnb_from_bestout \
    --in-tb="$TB_HARD" \
    --best-out="${R1_BO_PFX}_m250.bin" \
    --out="$TB_R1" \
    --threads=10 \
    --mc-games=4000 \
    --min-mc-steps=35 \
    --fail-on-holes
fi

# ------------------------------------------------------------------
# STAGE 20 (~4.5m): Native gamma=0.980 C++ walker (universal loss)
# ------------------------------------------------------------------
if (( START_STAGE <= 20 )); then
  echo ""
  echo "=== [Stage 20] Train native gamma=0.980 C++ walker (v3 256x64, universal loss, ~4.5m) ==="
  date
  ./build/train_nn_20row \
    --tb="$TB_R1" \
    --out="$WALKER_NN" \
    --feature-version=3 \
    --h1=256 --h2=64 \
    --max-decisions=600000 \
    --epochs=25 \
    --val-weight=3.0 \
    --child-val-weight=3.0 \
    --rank-weight=1.5 \
    --huber-delta=0.25 \
    --danger-frac=0.15 \
    --danger-eps=0.35 \
    --threads=10
fi

# ------------------------------------------------------------------
# STAGE 21 (~6.2m): Native gamma=0.980 danger/OOD train + clean/danger val
# ------------------------------------------------------------------
if (( START_STAGE <= 21 )); then
  echo ""
  echo "=== [Stage 21] Extract native gamma=0.980 danger/OOD (4k) + clean/danger val (2.5k) (~6.2m) ==="
  date
  ./build/extract_clean_ood_srdigt02 \
    --tb="$TB_R1" \
    --nn="$WALKER_NN" \
    --out-train="$TRAIN_DANGER" \
    --out-val="$VAL_CLEAN" \
    --exclude-keys-from="${RELABEL_SRC},${VAL_OLD_CRN},${VAL_OLD_DIG},${VAL_OLD_CLEAN}" \
    --train-clean=0 \
    --train-danger=2500 \
    --train-tall-ood=1500 \
    --val-clean=2000 \
    --val-danger=500 \
    --streams=16 \
    --horizon=36 \
    --threads=10 \
    --seed=78000000
fi

# Note: Stage 25a/25b immediately relabel VAL_CLEAN and TRAIN_DANGER with exact 2-ply
# using TB_R1 + SRC_CKPT so no clean-only C++ walker OOD spires enter training or validation.

# ------------------------------------------------------------------
# STAGE 25 (~35.5m): Exact 2-ply relabeling & harvest on TB_R1 + SRC_CKPT
# Eliminates clean-only C++ walker OOD spires/dig-collapse completely.
# Measured TB_R1 E[V(0)]=6.792 vs SRC_CKPT empty=6.426 (+0.366 / +5.7% gap).
# ------------------------------------------------------------------
if (( START_STAGE <= 25 )); then
  echo ""
  echo "=== [Stage 25a] Exact 2-ply relabel val_clean (2.5k, zero walker spire, ~2m) ==="
  date
  "$PY" -u experimental/dig_arch_lab/eval_server.py \
    --bin build/nnb_r2_2ply_harvester \
    --checkpoint "$SRC_CKPT" \
    --bf16 --max-batch 8192 -- \
    --tb="$TB_R1" \
    --relabel-in="$VAL_CLEAN" \
    --relabel-offset=0 \
    --target-decisions=2500 \
    --ply2-out-margin=0.05 \
    --out="$VAL_CLEAN_2PLY"

  echo ""
  echo "=== [Stage 25b] Exact 2-ply relabel train_danger_ood (4k, zero walker spire, ~2.5m) ==="
  date
  "$PY" -u experimental/dig_arch_lab/eval_server.py \
    --bin build/nnb_r2_2ply_harvester \
    --checkpoint "$SRC_CKPT" \
    --bf16 --max-batch 8192 -- \
    --tb="$TB_R1" \
    --relabel-in="$TRAIN_DANGER" \
    --relabel-offset=0 \
    --target-decisions=4000 \
    --ply2-out-margin=0.05 \
    --out="$TRAIN_DANGER_2PLY"

  echo ""
  echo "=== [Stage 25c] Exact 2-ply harvest: 6k relabel [18000..24000) (~5.8m) ==="
  date
  "$PY" -u experimental/dig_arch_lab/eval_server.py \
    --bin build/nnb_r2_2ply_harvester \
    --checkpoint "$SRC_CKPT" \
    --bf16 --max-batch 8192 -- \
    --tb="$TB_R1" \
    --relabel-in="$RELABEL_SRC" \
    --relabel-offset=18000 \
    --target-decisions=6000 \
    --ply2-out-margin=0.05 \
    --out="$TRAIN_REL6K"

  echo ""
  echo "=== [Stage 25d] Exact 2-ply harvest: 14k live (~22m) ==="
  date
  "$PY" -u experimental/dig_arch_lab/eval_server.py \
    --bin build/nnb_r2_2ply_harvester \
    --checkpoint "$SRC_CKPT" \
    --bf16 --max-batch 8192 -- \
    --tb="$TB_R1" \
    --exclude-keys-from="${TRAIN_REL6K},${TRAIN_DANGER_2PLY},${VAL_CLEAN_2PLY},${VAL_OLD_CRN},${VAL_OLD_DIG},${VAL_OLD_CLEAN}" \
    --target-decisions=14000 \
    --wave=256 --label-batch=32 \
    --max-captures-per-game=5 --max-t1-frac=0.45 \
    --in-tb-eps=0.06 --play-out-margin=0.05 --ply2-out-margin=0.05 \
    --checkpoint-every=5000 \
    --seed=93000000 \
    --out="$TRAIN_LIVE14K"

  echo ""
  echo "=== [Stage 25e] Merge 20k gamma=0.980 2-ply train set ==="
  "$PY" -u experimental/dig_arch_lab/merge_srdigt02.py "$TRAIN_20K" "$TRAIN_REL6K" "$TRAIN_LIVE14K"

  echo ""
  echo "=== [Stage 25f] Exact 2-ply disjoint val (2k, ~3.2m) ==="
  date
  "$PY" -u experimental/dig_arch_lab/eval_server.py \
    --bin build/nnb_r2_2ply_harvester \
    --checkpoint "$SRC_CKPT" \
    --bf16 --max-batch 8192 -- \
    --tb="$TB_R1" \
    --exclude-keys-from="${TRAIN_20K},${TRAIN_DANGER_2PLY},${VAL_CLEAN_2PLY},${VAL_OLD_CRN},${VAL_OLD_DIG},${VAL_OLD_CLEAN}" \
    --target-decisions=2000 \
    --wave=256 --label-batch=32 \
    --max-captures-per-game=5 --max-t1-frac=0.45 \
    --in-tb-eps=0.06 --play-out-margin=0.05 --ply2-out-margin=0.05 \
    --checkpoint-every=0 \
    --seed=94000000 \
    --out="$VAL_2PLY"
fi

# ------------------------------------------------------------------
# STAGE 26 (~3s): Final 0-hole clean TB pool excluding ALL val sets
# ------------------------------------------------------------------
if (( START_STAGE <= 26 )); then
  echo ""
  echo "=== [Stage 26] Extract final 0-hole native gamma=0.980 clean TB pool (~3s) ==="
  date
  ./build/extract_clean_tb_boards \
    --tb="$TB_R1" \
    --out="$CLEAN_TB" \
    --max-holes=0 \
    --exclude-srdigt="${VAL_CLEAN_2PLY},${VAL_2PLY},${VAL_OLD_CLEAN},${VAL_OLD_DIG},${VAL_OLD_CRN}"
fi

# ------------------------------------------------------------------
# STAGE 30 (~20.5m): Train universal 671k gamma=0.980 spatial net COLD
# Zero warm-start leakage or gamma=0.975 weight inertia.
# ------------------------------------------------------------------
if (( START_STAGE <= 30 )); then
  echo ""
  echo "=== [Stage 30] Train ${G980_STEM} COLD (671k, 14 ep, 24k 2-ply+300k/ep clean, ~20.5m) ==="
  date
  "$PY" -u experimental/dig_arch_lab/train_eval.py \
    --train="${TRAIN_20K},${TRAIN_DANGER_2PLY}" \
    --val="$VAL_2PLY" \
    --val-clean="$VAL_CLEAN_2PLY" \
    --clean-tb-file="$CLEAN_TB" \
    --clean-tb-per-epoch=300000 \
    --clean-tb-weight=1.5 \
    --clean-tb-height-alpha=0.5 \
    --models=conv_row_tx \
    --epochs=14 \
    --batch-decisions=256 \
    --lr=1.5e-3 \
    --child-val-weight=3.0 \
    --rank-weight=1.5 \
    --huber-delta=0.25 \
    --bf16 \
    --seed=980 \
    --save-name="$G980_STEM" \
    --save-policy=last \
    --out-dir="$OUT"
fi

# ------------------------------------------------------------------
# STAGE 31 (~0.3m): Audit + pre-Stage-40 fail-fast margin & dig-health gate
# ------------------------------------------------------------------
if (( START_STAGE <= 31 )); then
  echo ""
  echo "=== [Stage 31a] Audit ${G980_STEM} on exact 2-ply dig + clean val (OOD + bias + blunder gate) ==="
  date
  "$PY" -u experimental/dig_arch_lab/audit_spatial_net.py \
    --val-crn="$VAL_2PLY" \
    --val-clean="$VAL_CLEAN_2PLY" \
    --checkpoints="$G980_CKPT" \
    --fail-on-ood \
    --max-abs-bias=0.15 \
    --max-blunder-050=0.02 \
    --out-json="$AUDIT_2PLY_JSON"

  echo ""
  echo "=== [Stage 31b] Pre-Stage-40 safety margin feasibility check (<= 0.50) ==="
  "$PY" - "$AUDIT_2PLY_JSON" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))[0]
in_tb_mae = float(r["val_clean"].get("in_tb_mae", 0.0))
out_0h_p95 = float(r["val_clean"].get("out_0h_p95", 0.0))
ply2_messy_p95 = float(r["val_dig"].get("messy_p95", 0.0))
min_safe = max(3.0 * in_tb_mae, ply2_messy_p95, out_0h_p95, 0.15)
print(
    f"[pre-Stage-40 margin check] 3*inTB_MAE={3*in_tb_mae:.4f} 2ply_Messy_p95={ply2_messy_p95:+.4f} "
    f"out0h_p95={out_0h_p95:+.4f} => min_safe={min_safe:.4f}"
)
if min_safe > 0.50 + 1e-9:
    print(f"FATAL: min_safe={min_safe:.4f} exceeds max prescored margin 0.50 — halting before Stage 40!", file=sys.stderr)
    sys.exit(1)
PYEOF
fi

# ------------------------------------------------------------------
# STAGE 40 (~51m): Pass-2 5M prescore with conv_row_M_universal_g980_v1
# ------------------------------------------------------------------
if (( START_STAGE <= 40 )); then
  echo ""
  echo "=== [Stage 40] Pre-score 5M gamma=0.980 Pass-2 with ${G980_STEM} (~51m) ==="
  date
  "$PY" -u experimental/dig_arch_lab/eval_server.py \
    --bin build/prescore_nnb_bestout \
    --checkpoint "$G980_CKPT" \
    --all7 --bf16 --max-batch 8192 -- \
    --tb="$TB_R1" \
    --proxy-nn="$BIGFRAC" \
    --out-prefix="$R2_BO_PFX" \
    --margins=0.15,0.20,0.25,0.30,0.40,0.50 \
    --top-k=5 \
    --chunk=32768 \
    --threads=10
fi

# ------------------------------------------------------------------
# STAGE 41 (~6.6m): Dynamic safe-margin Pass-2 solves + Soft-MC gates
# Selects up to 3 margins obeying m >= max(3*inTB_MAE, 2ply_Messy_p95, out0h_p95)
# and records passing margins without aborting Stage 5 on a single tight-margin fail.
# ------------------------------------------------------------------
if (( START_STAGE <= 41 )); then
  echo ""
  echo "=== [Stage 41] Dynamic safe-margin Pass-2 solves + Soft-MC gates (~6.6m) ==="
  date

  SAFE_MTAGS=( $("$PY" - "$AUDIT_2PLY_JSON" <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))[0]
in_tb_mae = float(r["val_clean"].get("in_tb_mae", 0.0))
out_0h_p95 = float(r["val_clean"].get("out_0h_p95", 0.0))
ply2_messy_p95 = float(r["val_dig"].get("messy_p95", 0.0))
min_safe = max(3.0 * in_tb_mae, ply2_messy_p95, out_0h_p95, 0.15)
cands = [("m150", 0.15), ("m200", 0.20), ("m250", 0.25), ("m300", 0.30), ("m400", 0.40), ("m500", 0.50)]
safe = [tag for tag, val in cands if val >= min_safe - 1e-9]
print(
    f"[margin-gate] 3*inTB_MAE={3*in_tb_mae:.4f} 2ply_Messy_p95={ply2_messy_p95:+.4f} "
    f"out0h_p95={out_0h_p95:+.4f} => min_safe={min_safe:.4f} | safe={safe}",
    file=sys.stderr,
)
if not safe:
    print(f"FATAL: min_safe={min_safe:.4f} exceeds max prescored margin 0.50!", file=sys.stderr)
    sys.exit(1)
# Pick up to 3 margins starting from the tightest safe margin (excluding m150 unless <3 others),
# ordered widest-first so safest margin runs first.
if "m200" in safe:
    chosen = [t for t in ("m300", "m250", "m200") if t in safe]
else:
    chosen = list(reversed(safe[:3]))
print(" ".join(chosen))
PYEOF
  ) )

  echo "Selected safe margins for Pass-2 solve: ${SAFE_MTAGS[*]}"
  : > "$PASSED_FILE"
  for mtag in "${SAFE_MTAGS[@]}"; do
    echo "--- Solving gamma=0.980 Pass-2 $mtag ---"
    date
    if ./build/solve_nnb_from_bestout \
      --in-tb="$TB_R1" \
      --best-out="${R2_BO_PFX}_${mtag}.bin" \
      --out="$OUT/tb_g980_r2_${mtag}.nnb.tb.bin" \
      --threads=10 \
      --mc-games=4000 \
      --min-mc-steps=35 \
      --fail-on-holes
    then
      echo "$mtag" >> "$PASSED_FILE"
    else
      echo "WARNING: Pass-2 solve gate failed on $mtag (persisted TB kept on disk; skipping $mtag in Stage 5)" >&2
    fi
  done

  if [[ ! -s "$PASSED_FILE" ]]; then
    echo "FATAL: ZERO Pass-2 margins passed Soft-MC + hole gates!" >&2
    exit 1
  fi

  # Report exact E(r2) - E(r1) convergence lag and ENFORCE two-sided ceiling E_bound - m <= E_r2
  "$PY" - "$TB_R1" "$AUDIT_2PLY_JSON" "$OUT" "$PASSED_FILE" <<'PYEOF'
import json, struct, sys
from pathlib import Path
def read_empty_ev(p: str) -> float:
    with open(p, "rb") as f:
        raw = f.read(80)
    assert len(raw) == 80 and raw[:8] == b"SRTBN002", f"Bad TB header in {p}"
    # NnbTablebaseHeader (80B): magic(8s), numBoards(Q), 10x uint32, gamma(d), emptyBoardValue(d), bellmanResidual(d)
    vals = struct.unpack_from("<Q10I3d", raw, 8)
    return float(vals[12])

e_r1 = read_empty_ev(sys.argv[1])
recs = json.load(open(sys.argv[2]))
e_bound = float(recs[0]["ood_probes"]["empty"])
out_dir = sys.argv[3]
passed_path = Path(sys.argv[4])
tags = [t.strip() for t in passed_path.read_text().splitlines() if t.strip()]
m_map = {"m150": 0.15, "m200": 0.20, "m250": 0.25, "m300": 0.30, "m400": 0.40, "m500": 0.50}
print(f"[lag-audit] TB_R1 E[V(0)]={e_r1:.4f} | G980_CKPT empty={e_bound:.4f}")
kept = []
for t in tags:
    e_r2 = read_empty_ev(f"{out_dir}/tb_g980_r2_{t}.nnb.tb.bin")
    m = m_map[t]
    lag = e_r2 - e_r1
    headroom = e_r2 - (e_bound - m)
    status = "PASS"
    if headroom < -1e-6:
        status = "FAIL_CEILING"
        print(f"  WARNING: {t} violates E_bound - m <= E_r2 (headroom={headroom:+.4f}); excluding from Stage 50", file=sys.stderr)
    else:
        kept.append(t)
    if lag < 0.0:
        print(f"  WARNING: {t} has negative Pass-2 lag ({lag:+.4f} < 0)!", file=sys.stderr)
    print(f"  {t}: E_r2={e_r2:.4f} | lag(r2-r1)={lag:+.4f} | E_r2-(E_bound-m)={headroom:+.4f} | {status}")
passed_path.write_text("\n".join(kept) + ("\n" if kept else ""))
if not kept:
    print("FATAL: ZERO Pass-2 margins passed two-sided boundary ceiling check!", file=sys.stderr)
    sys.exit(1)
PYEOF
fi

# ------------------------------------------------------------------
# STAGE 50 (~21.5m): Paired 2,000g full-hybrid (fp32, seed=30M) + 500g standalone
# ------------------------------------------------------------------
if (( START_STAGE <= 50 )); then
  if [[ ! -s "$PASSED_FILE" ]]; then
    echo "FATAL: missing $PASSED_FILE — run Stage 41 first!" >&2
    exit 1
  fi
  PASSED_MTAGS=( ${(f)"$(<"$PASSED_FILE")"} )
  echo ""
  echo "=== [Stage 50] Paired 2,000g full-hybrid (fp32, seed=30M, no mixedpolish) on (${PASSED_MTAGS[*]}) + 500g standalone ==="
  for mtag in "${PASSED_MTAGS[@]}"; do
    echo "--- 2,000g full-hybrid (fp32): tb_g980_r2_${mtag} + ${G980_STEM} ---"
    date
    "$PY" -u experimental/dig_arch_lab/eval_server.py \
      --bin build/nnb_batched_bench \
      --checkpoint "$G980_CKPT" \
      --max-batch 4096 -- \
      --tb="$OUT/tb_g980_r2_${mtag}.nnb.tb.bin" \
      --games=2000 \
      --seed=30000000 \
      --wave=256 \
      --out-margin=0.05
  done

  echo "--- 500g standalone zero-TB (fp32): ${G980_STEM} (gamma=0.980) ---"
  date
  "$PY" -u experimental/dig_arch_lab/eval_server.py \
    --bin build/nnb_batched_bench \
    --checkpoint "$G980_CKPT" \
    --max-batch 4096 -- \
    --standalone \
    --gamma=0.980 \
    --games=500 \
    --seed=30000000 \
    --wave=256
fi

echo ""
echo "=================================================================="
echo "G980_SPATIAL_PIPELINE_DONE"
date
echo "=================================================================="
