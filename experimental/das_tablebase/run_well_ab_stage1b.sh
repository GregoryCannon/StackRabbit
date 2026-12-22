#!/usr/bin/env zsh
# Stage 1B: Symmetric PerLine (gamma=0.975) Step B0 bridge (pl_r0) + identical fresh 5M on-policy
# state regeneration (100% washing out both dec10_r5core and lw_r0_mirrored) + 1-shot Imitation-Rank
# PPI value grounding (h=120, M=48) + dual Hybrid & NN-only oracle stick audit.
# Pauses cleanly before grounded pl_r1 solve so we inspect stick bias/maxpos and size exact margins.
#
# Run wrapped in caffeinate -ims from repo root:
#   caffeinate -ims zsh experimental/das_tablebase/run_well_ab_stage1b.sh
# Optional env: START_ARM=both|rw|lw SKIP_EXISTING=0|1

set -euo pipefail

OUT_DIR="experimental/das_tablebase/data/l18_nnb_well_ab"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

THREADS=10
START_ARM="${START_ARM:-both}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
case "${START_ARM}" in
  both|rw|lw) ;;
  *)
    echo "ERROR: invalid START_ARM='${START_ARM}' (expected both, rw, or lw)" >&2
    exit 1
    ;;
esac

RW_SEED_STATES="experimental/das_tablebase/data/l18_nnb/dec10_r5core.states.bin"
LW_SEED_STATES="${OUT_DIR}/lw_r0_mirrored.states.bin"

for bin in build/solve_20row build/train_nn_20row build/generate_20row build/mirror_states_20row build/nnb_playout_labeler build/nnb_label_trainer build/nnb_oracle_prober build/benchmark_20row; do
  if [[ ! -x "${bin}" ]]; then
    echo "ERROR: missing executable ${bin}" >&2
    exit 1
  fi
done

check_solve_gate() {
  local log_file="$1"
  local min_steps="$2"
  local min_ev0="$3"
  local label="$4"
  python3 - "$log_file" "$min_steps" "$min_ev0" "$label" <<'PY'
import re, sys

log_path, min_steps_s, min_ev0_s, label = sys.argv[1:5]
min_steps = float(min_steps_s)
min_ev0 = float(min_ev0_s)
txt = open(log_path, "r", encoding="utf-8", errors="replace").read()

m_conv = re.search(r"Converged:\s*(YES|NO)", txt)
if not m_conv or m_conv.group(1) != "YES":
    sys.exit(f"GATE FAIL [{label}]: solver did not converge cleanly in {log_path}")

m_mv = re.search(r"maxVBoard:.*?H=(\d+)\s+holes=(\d+).*?\b(ok|EXCEEDS_THEORETICAL_MAX!)", txt)
if not m_mv:
    sys.exit(f"GATE FAIL [{label}]: missing maxVBoard line in {log_path}")
h, holes, status = int(m_mv.group(1)), int(m_mv.group(2)), m_mv.group(3)
if status != "ok":
    sys.exit(f"GATE FAIL [{label}]: maxV exceeded theoreticalMax (H={h}, holes={holes})")
if holes != 0:
    sys.exit(f"GATE FAIL [{label}]: maxVBoard has holes={holes} != 0 (H={h})")

m_mc = re.search(
    r"Soft-MC\s+\(\d+g,\s*seed=\d+\):\s*mean=([0-9.]+)\s*\+/-\s*([0-9.]+)\s+vs\s+E\[V\(0\)\]=([0-9.]+)\s+\(z=([0-9.]+)\s+(PASS|FAIL)\)\s+steps=([0-9.]+)",
    txt,
)
if not m_mc:
    sys.exit(f"GATE FAIL [{label}]: missing Soft-MC line in {log_path}")
mc_mean, mc_se, ev0, z, z_status, steps = (
    float(m_mc.group(1)),
    float(m_mc.group(2)),
    float(m_mc.group(3)),
    float(m_mc.group(4)),
    m_mc.group(5),
    float(m_mc.group(6)),
)
if z_status != "PASS" or z > 3.5:
    sys.exit(f"GATE FAIL [{label}]: Soft-MC z={z:.2f} ({z_status}) > 3.5")
if steps < min_steps:
    sys.exit(f"GATE FAIL [{label}]: Soft-MC steps={steps:.2f} < min_steps={min_steps:.2f}")
if ev0 < min_ev0:
    sys.exit(f"GATE FAIL [{label}]: E[V(0)]={ev0:.6f} < min_ev0={min_ev0:.6f}")

print(
    f"[GATE PASS] {label}: Converged=YES, E[V(0)]={ev0:.6f}, maxVBoard(H={h}, holes={holes}), "
    f"Soft-MC={mc_mean:.4f}+/-{mc_se:.4f}, z={z:.2f}, steps={steps:.2f}",
    file=sys.stderr,
)
print(f"{ev0:.6f} {steps:.4f}")
PY
}

check_nn_ood_gate() {
  local log_file="$1"
  local well_side="$2"
  local label="$3"
  python3 - "$log_file" "$well_side" "$label" <<'PY'
import re, sys

log_path, well_side, label = sys.argv[1:4]
txt = open(log_path, "r", encoding="utf-8", errors="replace").read()

m_val = re.search(r"Final val:\s*MAE=([0-9.]+)\s*\|\s*RMSE=([0-9.]+)\s*\|\s*top1=([0-9.]+)%", txt)
if not m_val:
    sys.exit(f"GATE FAIL [{label}]: missing Final val line in {log_path}")
val_mae, top1 = float(m_val.group(1)), float(m_val.group(3))

m_messy = re.search(r"Cal Messy[^\n]*p95=([+-]?[0-9.]+)\s+p99=([+-]?[0-9.]+)", txt)
if not m_messy:
    sys.exit(f"GATE FAIL [{label}]: missing Cal Messy line in {log_path}")
messy_p95, messy_p99 = float(m_messy.group(1)), float(m_messy.group(2))

m_rw = re.search(
    r"OOD probes \(E\[V_nn\]\):\s*empty=([+-]?[0-9.]+)\s+clean_H12=([+-]?[0-9.]+)\s+clean_H14=([+-]?[0-9.]+)\s+clean_H16=([+-]?[0-9.]+)\s+3hole_H12=([+-]?[0-9.]+)\s+spire_H18=([+-]?[0-9.]+)",
    txt,
)
m_lw = re.search(
    r"OOD probes LW \(E\[V_nn\]\):\s*lw_H12=([+-]?[0-9.]+)\s+lw_H14=([+-]?[0-9.]+)\s+lw_H16=([+-]?[0-9.]+)\s+lw_3hole_H12=([+-]?[0-9.]+)",
    txt,
)
if not m_rw or not m_lw:
    sys.exit(f"GATE FAIL [{label}]: missing RW or LW OOD probe lines in {log_path}")

empty_v = float(m_rw.group(1))
spire_v = float(m_rw.group(6))
if well_side == "right":
    h12, h14, h16, hole3 = float(m_rw.group(2)), float(m_rw.group(3)), float(m_rw.group(4)), float(m_rw.group(5))
elif well_side == "left":
    h12, h14, h16, hole3 = float(m_lw.group(1)), float(m_lw.group(2)), float(m_lw.group(3)), float(m_lw.group(4))
else:
    sys.exit(f"GATE FAIL [{label}]: invalid well_side '{well_side}'")

# Clamp negative dead-stack predictions at 0.0 (matching solver max(0, V_nn)); on 10 Hz L18 LW,
# max5TapHeight=10 makes flat 9-col H12/H14/H16 slabs physically unreachable (true value 0).
h12_c = max(0.0, h12)
h14_c = max(0.0, h14)
h16_c = max(0.0, h16)
h12_ge_h14 = (h12_c > h14_c) or (h12_c <= 0.10 and h14_c <= h12_c + 0.02)
h14_ge_h16 = (h14_c >= h16_c) or (h14_c <= 0.10 and h16_c <= h14_c + 0.02)
if not (empty_v > h12_c and h12_ge_h14 and h14_ge_h16 and h16 <= 0.50 and hole3 < empty_v and spire_v <= 0.50):
    sys.exit(
        f"GATE FAIL [{label}] ({well_side}-well OOD): empty={empty_v:.4f} H12={h12:.4f} "
        f"H14={h14:.4f} H16={h16:.4f} 3hole_H12={hole3:.4f} spire_H18={spire_v:.4f}"
    )

print(
    f"[GATE PASS] {label}: valMAE={val_mae:.4f}, top1={top1:.2f}%, Messy_p95={messy_p95:+.4f}, "
    f"p99={messy_p99:+.4f}, OOD({well_side}): empty={empty_v:.3f} H12={h12:.3f} H14={h14:.3f} "
    f"H16={h16:.3f} 3h12={hole3:.3f} spire={spire_v:.3f}",
    file=sys.stderr,
)
PY
}

run_arm_stage1b() {
  local arm="$1"         # rw or lw
  local well_side="$2"   # right or left
  local seed_states="$3"
  local bridge_margin="$4"
  local seed_base="$5"

  local pp_tb="${OUT_DIR}/${arm}_pp_r1.nnb.tb.bin"
  local pp_nn="${OUT_DIR}/${arm}_pp_r1_fv5.nn.bin"
  local pl0_tb="${OUT_DIR}/${arm}_pl_r0.nnb.tb.bin"
  local pl0_nn="${OUT_DIR}/${arm}_pl_r0_fv5.nn.bin"
  local r1_states="${OUT_DIR}/${arm}_r1_onpol.states.bin"
  local ppi_labels="${OUT_DIR}/${arm}_ppi_labels.tsv"
  local ppi_rank="${OUT_DIR}/${arm}_ppi_rank.tsv"
  local ppi_nn="${OUT_DIR}/${arm}_gen975_fv5.nn.bin"

  # 1. Step B0 downward bridge into PerLine gamma=0.975 (E_pp1 ~ 3.02-3.12, m=0.28 -> E_bound-m ~ 2.75-2.84 << 6.5).
  if [[ "${SKIP_EXISTING}" == "1" && -f "${pl0_tb}" && -f "${LOG_DIR}/${arm}_pl_r0_solve.log" ]]; then
    echo "[$(date '+%H:%M:%S')] Reusing existing ${pl0_tb}"
  else
    echo "================================================================"
    echo "[$(date '+%H:%M:%S')] Starting ${arm} pl_r0 PerLine bridge (gamma=0.975, boundary=pp_r1, m=${bridge_margin})"
    echo "================================================================"
    ./build/solve_20row \
      --play-mode=nnb \
      --in="${seed_states}" \
      --init="${pp_tb}" \
      --out="${pl0_tb}" \
      --level=18 \
      --rng=nes \
      --discount-mode=line \
      --gamma=0.975 \
      --boundary-nn="${pp_nn}" \
      --boundary-margin="${bridge_margin}" \
      --boundary-scale=1.0 \
      --tol=1e-5 \
      --mc-games=10000 \
      --mc-seed=90000000 \
      --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_pl_r0_solve.log"
  fi
  check_solve_gate "${LOG_DIR}/${arm}_pl_r0_solve.log" 30.0 2.85 "${arm}_pl_r0_solve" >/dev/null

  # 2. Cold fv5 192x64 distill of pl_r0 (NO --guide-nn per tablebase_hard_rules.md on bridged TBs).
  if [[ "${SKIP_EXISTING}" == "1" && -f "${pl0_nn}" && -f "${LOG_DIR}/${arm}_pl_r0_train.log" ]]; then
    echo "[$(date '+%H:%M:%S')] Reusing existing ${pl0_nn}"
  else
    echo "[$(date '+%H:%M:%S')] Starting ${arm} pl_r0 cold fv5 192x64 distill (600k dec, 35 ep, no guide)"
    ./build/train_nn_20row \
      --tb="${pl0_tb}" \
      --out="${pl0_nn}" \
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
      --min-lr=1e-4 \
      --val-weight=3.0 \
      --child-val-weight=3.0 \
      --rank-weight=1.5 \
      --huber-delta=0.25 \
      --seed="${seed_base}" \
      --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_pl_r0_train.log"
  fi
  check_nn_ood_gate "${LOG_DIR}/${arm}_pl_r0_train.log" "${well_side}" "${arm}_pl_r0_train"

  # 3. Identical fresh 5M pure visits>=2 on-policy state regeneration (NO --merge: washes out seed completely on BOTH arms).
  if [[ "${SKIP_EXISTING}" == "1" && -f "${r1_states}" && -f "${LOG_DIR}/${arm}_r1_onpol_gen.log" ]] && grep -q "^DONE generate_20row" "${LOG_DIR}/${arm}_r1_onpol_gen.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${r1_states}"
  else
    echo "================================================================"
    echo "[$(date '+%H:%M:%S')] Starting ${arm} fresh 5M on-policy state generation (pure visits>=2, no merge)"
    echo "================================================================"
    ./build/generate_20row \
      --play-mode=nnb \
      --tb="${pl0_tb}" \
      --nn="${pl0_nn}" \
      --out="${r1_states}" \
      --level=18 \
      --rng=nes \
      --out-margin=0.10 \
      --games=2500000 \
      --max-lines=130 \
      --max-pieces=500 \
      --epsilon=0.08 \
      --top-k=6 \
      --min-visits=2 \
      --sibling-min-visits=0 \
      --priority-mode=visits \
      --target-boards=5000000 \
      --min-boards=5000000 \
      --max-boards=5000000 \
      --seed="$((seed_base + 1000))" \
      --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_r1_onpol_gen.log"
  fi
  ./build/mirror_states_20row --stats="${r1_states}" --threads="${THREADS}" \
    2>&1 | tee "${LOG_DIR}/${arm}_r1_onpol_stats.log"

  # 4. 1-shot Imitation-Rank PPI value grounding (12k stratified boards on fresh on-policy states, h=120, M=48).
  if [[ "${SKIP_EXISTING}" == "1" && -s "${ppi_labels}" && -s "${ppi_rank}" && -f "${LOG_DIR}/${arm}_ppi_label.log" ]] && grep -q "Per-board labels written to:" "${LOG_DIR}/${arm}_ppi_label.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${ppi_labels}"
  else
    echo "================================================================"
    echo "[$(date '+%H:%M:%S')] Starting ${arm} Imitation-Rank PPI labeling (12k boards, M=48, h=120, gamma=0.975)"
    echo "================================================================"
    ./build/nnb_playout_labeler \
      --nn="${pl0_nn}" \
      --states="${r1_states}" \
      --out="${ppi_labels}" \
      --rank-out="${ppi_rank}" \
      --rank-source=net \
      --rank-cands=8 \
      --per-stratum=2000 \
      --m=48 \
      --h=120 \
      --gamma=0.975 \
      --disc-mode=line \
      --seed="$((seed_base + 2000))" \
      --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_ppi_label.log"
  fi

  if [[ "${SKIP_EXISTING}" == "1" && -f "${ppi_nn}" && -f "${LOG_DIR}/${arm}_ppi_train.log" ]] && grep -q "Saved" "${LOG_DIR}/${arm}_ppi_train.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${ppi_nn}"
  else
    echo "[$(date '+%H:%M:%S')] Training ${arm} Imitation-Rank PPI boundary net (warm from pl_r0_fv5, 80 ep)"
    ./build/nnb_label_trainer \
      --labels="${ppi_labels}" \
      --rank="${ppi_rank}" \
      --rank-weight=4.0 \
      --init-nn="${pl0_nn}" \
      --out="${ppi_nn}" \
      --feature-version=5 \
      --h1=192 \
      --h2=64 \
      --epochs=80 \
      --lr=1e-3 \
      --bs=256 \
      --seed="$((seed_base + 3000))" \
      --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_ppi_train.log"
  fi

  # 5. Dual oracle stick calibration audit (Hybrid + own-policy NN-only, active well side, M=400)
  #    + quick 1000g pl_r0 checkpoint bench.
  echo "[$(date '+%H:%M:%S')] Running ${arm} Hybrid oracle stick audit (well=${well_side}, M=400)"
  ./build/nnb_oracle_prober \
    --tb="${pl0_tb}" \
    --oracle-nn="${pl0_nn}" \
    --nn="pl0:${pl0_nn}" \
    --nn="ppi:${ppi_nn}" \
    --well-side="${well_side}" \
    --plays=400 \
    --seed=777 \
    --threads="${THREADS}" \
    2>&1 | tee "${LOG_DIR}/${arm}_ppi_oracle_stick_hybrid.log"

  echo "[$(date '+%H:%M:%S')] Running ${arm} NN-only own-policy oracle stick audit (well=${well_side}, M=400)"
  ./build/nnb_oracle_prober \
    --tb="${pl0_tb}" \
    --oracle-nn="${ppi_nn}" \
    --oracle-nn-only \
    --nn="pl0:${pl0_nn}" \
    --nn="ppi:${ppi_nn}" \
    --well-side="${well_side}" \
    --plays=400 \
    --seed=777 \
    --threads="${THREADS}" \
    2>&1 | tee "${LOG_DIR}/${arm}_ppi_oracle_stick_nnonly.log"

  echo "[$(date '+%H:%M:%S')] Running ${arm} 1000g pl_r0 checkpoint bench (seed=30M)"
  ./build/benchmark_20row \
    --play-mode=nnb \
    --mode=l18 \
    --agent=tbnn \
    --tb="${pl0_tb}" \
    --nn="${pl0_nn}" \
    --out-margin=0.05 \
    --games=1000 \
    --seed=30000000 \
    --threads="${THREADS}" \
    2>&1 | tee "${LOG_DIR}/${arm}_pl_r0_bench1k.log"
}

t_start=$(date +%s)
if [[ "${START_ARM}" == "both" || "${START_ARM}" == "rw" ]]; then
  run_arm_stage1b "rw" "right" "${RW_SEED_STATES}" "0.28" 23000000
fi
if [[ "${START_ARM}" == "both" || "${START_ARM}" == "lw" ]]; then
  run_arm_stage1b "lw" "left"  "${LW_SEED_STATES}" "0.28" 24000000
fi
t_end=$(date +%s)
echo "================================================================"
echo "DONE Stage 1B (RW + LW PerLine bridge + fresh 5M on-policy + PPI grounding + dual oracle audit) in $((t_end - t_start))s"
echo "================================================================"
