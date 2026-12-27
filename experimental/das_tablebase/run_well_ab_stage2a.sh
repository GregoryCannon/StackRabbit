#!/usr/bin/env zsh
# Stage 2A: Cold Mixed Clean Distillation (85% pl_r1 TB + 15% calibrated ood2 out-of-TB fringe
# & tall OOD slabs) on BOTH RW and LW, followed by oracle stick, paired bench, and mirror control.
#
# Run wrapped in caffeinate -ims from repo root:
#   caffeinate -ims zsh experimental/das_tablebase/run_well_ab_stage2a.sh
set -euo pipefail

OUT_DIR="experimental/das_tablebase/data/l18_nnb_well_ab"
LOG_DIR="${OUT_DIR}/logs"
SCRATCH="/Users/gregcannon/.gemini/antigravity/brain/8c4cbad4-5bf4-4064-b5a7-a5fa45c62b26/scratch"
THREADS=10

clang++ -O3 -march=native -std=c++17 -I. -Isrc \
  "${SCRATCH}/build_nnb_fringe_tsv.cpp" -o "${SCRATCH}/build_nnb_fringe_tsv"

t_start=$(date +%s)
for pair in "rw:right:31000000" "lw:left:32000000"; do
  arm="${pair%%:*}"
  rest="${pair#*:}"
  wside="${rest%%:*}"
  seed="${rest#*:}"

  tb="${OUT_DIR}/${arm}_pl_r1.nnb.tb.bin"
  ood2="${OUT_DIR}/${arm}_gen975_fv5_ood2.nn.bin"
  fringe="${OUT_DIR}/${arm}_pl_r1_fringe_ood2.tsv"
  out_nn="${OUT_DIR}/${arm}_pl_r1_mixedclean_fv5.nn.bin"

  echo "================================================================"
  echo "[$(date '+%H:%M:%S')] Building ${arm} pl_r1 out-of-TB fringe + tall OOD TSV (ood2 plain reads)"
  echo "================================================================"
  "${SCRATCH}/build_nnb_fringe_tsv" \
    --tb="${tb}" \
    --nn="${ood2}" \
    --supp-a="${OUT_DIR}/tall_ood_supp_2400.states.bin" \
    --supp-b="${OUT_DIR}/clean_tall_supp_3000.states.bin" \
    --target-fringe=60000 \
    --seed="${seed}" \
    --out="${fringe}" \
    2>&1 | tee "${LOG_DIR}/${arm}_pl_r1_fringe_build.log"

  echo "[$(date '+%H:%M:%S')] Training ${arm} Cold Mixed Clean Distillation (fv5 192x64, 600k TB + 15% fringe, 35 ep)"
  ./build/nnb_label_trainer \
    --tb="${tb}" \
    --labels="${fringe}" \
    --guide-nn="${ood2}" \
    --rollout-margin=0.55 \
    --fringe-frac=0.15 \
    --feature-version=5 \
    --h1=192 \
    --h2=64 \
    --games=20000 \
    --max-decisions=600000 \
    --val-decisions=15000 \
    --danger-frac=0.15 \
    --danger-eps=0.50 \
    --epochs=35 \
    --lr=2e-3 \
    --bs=256 \
    --seed="$((seed + 500))" \
    --threads="${THREADS}" \
    --out="${out_nn}" \
    2>&1 | tee "${LOG_DIR}/${arm}_pl_r1_mixedclean_train.log"

  echo "[$(date '+%H:%M:%S')] Running ${arm} Hybrid oracle stick check (well=${wside}, M=400)"
  ./build/nnb_oracle_prober \
    --tb="${tb}" \
    --oracle-nn="${out_nn}" \
    --nn="pl1_mc:${out_nn}" \
    --well-side="${wside}" \
    --plays=400 \
    --seed=777 \
    --threads="${THREADS}" \
    2>&1 | tee "${LOG_DIR}/${arm}_pl_r1_mixedclean_stick.log"
done

echo "================================================================"
echo "[$(date '+%H:%M:%S')] Stage 2A Paired Shootout (pl_r1 + pl_r1_mixedclean, seed=30,000,000)"
echo "================================================================"
for arm in rw lw; do
  tb="${OUT_DIR}/${arm}_pl_r1.nnb.tb.bin"
  nn="${OUT_DIR}/${arm}_pl_r1_mixedclean_fv5.nn.bin"
  echo "--- ${arm} 1-ply 2000g m=0.05 ---"
  ./build/benchmark_20row --play-mode=nnb --mode=l18 --agent=tbnn \
    --tb="${tb}" --nn="${nn}" --out-margin=0.05 \
    --games=2000 --seed=30000000 --threads="${THREADS}" \
    --dump-games="${LOG_DIR}/${arm}_pl_r1_mc_1ply_2k.csv" \
    2>&1 | tee "${LOG_DIR}/${arm}_pl_r1_mc_1ply_2k.log"
  echo "--- ${arm} Standalone NN-only 500g ---"
  ./build/benchmark_20row --play-mode=nnb --mode=l18 --agent=tbnn \
    --nn="${nn}" --gamma=0.975 --discount-mode=line \
    --games=500 --seed=30000000 --threads="${THREADS}" \
    --dump-games="${LOG_DIR}/${arm}_pl_r1_mc_nnonly_500g.csv" \
    2>&1 | tee "${LOG_DIR}/${arm}_pl_r1_mc_nnonly_500g.log"
done

python3 - "${LOG_DIR}" <<'PY'
import csv, math, os, sys
log_dir = sys.argv[1]
def load(p):
    d = {}
    with open(p) as f:
        for r in csv.DictReader(f):
            d[int(r["game_idx"])] = (float(r["score"]), int(r["lines"]), int(r["tetris_lines"]), int(r["reached_goal"]))
    return d
for label, suf in [("1-ply 2000g m=0.05", "1ply_2k.csv"), ("NN-only 500g", "nnonly_500g.csv")]:
    rw = load(os.path.join(log_dir, f"rw_pl_r1_mc_{suf}"))
    lw = load(os.path.join(log_dir, f"lw_pl_r1_mc_{suf}"))
    idxs = sorted(set(rw) & set(lw))
    n = len(idxs)
    diffs = [lw[i][0] - rw[i][0] for i in idxs]
    md = sum(diffs) / n
    se = math.sqrt(sum((x - md) ** 2 for x in diffs) / max(1, n - 1) / n)
    rw_m = sum(rw[i][0] for i in idxs) / n
    lw_m = sum(lw[i][0] for i in idxs) / n
    rw_g = 100.0 * sum(rw[i][3] for i in idxs) / n
    lw_g = 100.0 * sum(lw[i][3] for i in idxs) / n
    print(f"{label:20s} | RW={rw_m:8.1f} (Goal {rw_g:5.1f}%) | LW={lw_m:8.1f} (Goal {lw_g:5.1f}%) | LW-RW={md:+8.1f} +/- {se:6.1f} (z={md/se:+5.2f})")
PY

t_end=$(date +%s)
echo "DONE Stage 2A in $((t_end - t_start))s"
