#!/usr/bin/env zsh
# Stage 1A: Symmetric Step B0 PerPiece (gamma=0.995) bootstrap (pp_r0 + pp_r1) for
# NNB Level 18 10 Hz Right-Well (RW) vs. Left-Well (LW) using fv5 192x64 NNUEs.
#
# Run wrapped in caffeinate -ims from repo root:
#   caffeinate -ims zsh experimental/das_tablebase/run_well_ab_stage1a.sh
# Optional env: START_ARM=both|rw|lw (default: both)

set -euo pipefail

OUT_DIR="experimental/das_tablebase/data/l18_nnb_well_ab"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

THREADS=10
START_ARM="${START_ARM:-both}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
RW_SEED_STATES="experimental/das_tablebase/data/l18_nnb/dec10_r5core.states.bin"
LW_SEED_STATES="${OUT_DIR}/lw_r0_mirrored.states.bin"

for bin in build/solve_20row build/train_nn_20row; do
  if [[ ! -x "${bin}" ]]; then
    echo "ERROR: missing executable ${bin}" >&2
    exit 1
  fi
done
for st in "${RW_SEED_STATES}" "${LW_SEED_STATES}"; do
  if [[ ! -f "${st}" ]]; then
    echo "ERROR: missing state set ${st}" >&2
    exit 1
  fi
done

# Verifies solve gates and prints "EV0 STEPS" on stdout (summary to stderr).
check_solve_gate() {
  local log_file="$1"
  local min_steps="$2"
  local min_ev0="$3"
  local label="$4"
  python3 - "$log_file" "$min_steps" "$min_ev0" "$label" <<'PY'
import re, sys

log_path, min_steps_s, min_ev0_s, label = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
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
    sys.exit(f"GATE FAIL [{label}]: Soft-MC steps={steps:.2f} < min_steps={min_steps:.2f} (cash-out / collapse)")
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

# Verifies NNUE calibration + active-well OOD + two-sided ceiling (E_bound - m <= max_target_ev)
# and prints the dynamic solver margin on stdout.
check_nn_gate_and_margin() {
  local log_file="$1"
  local well_side="$2"
  local min_margin="$3"
  local max_bound_ev="$4"
  local label="$5"
  python3 - "$log_file" "$well_side" "$min_margin" "$max_bound_ev" "$label" <<'PY'
import math, re, sys

log_path, well_side, min_margin_s, max_bound_s, label = sys.argv[1:6]
min_margin = float(min_margin_s)
max_bound_ev = float(max_bound_s)
txt = open(log_path, "r", encoding="utf-8", errors="replace").read()

m_val = re.search(r"Final val:\s*MAE=([0-9.]+)\s*\|\s*RMSE=([0-9.]+)\s*\|\s*top1=([0-9.]+)%", txt)
if not m_val:
    sys.exit(f"GATE FAIL [{label}]: missing Final val line in {log_path}")
val_mae, val_rmse, top1 = float(m_val.group(1)), float(m_val.group(2)), float(m_val.group(3))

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

# Active-well OOD monotonicity check: clamp negative dead-stack reads at 0.0 (matching solver
# max(0, V_nn)) and allow a 0.02 dead-ReLU tolerance only near zero.
h14_c = max(0.0, h14)
h16_c = max(0.0, h16)
h14_ge_h16 = (h14_c >= h16_c) or (h14_c <= 0.10 and h16_c <= h14_c + 0.02)
if not (empty_v > h12 and h12 > h14 and h14_ge_h16 and h16 <= 0.50 and hole3 < empty_v and spire_v <= 0.50):
    sys.exit(
        f"GATE FAIL [{label}] ({well_side}-well OOD): empty={empty_v:.4f} H12={h12:.4f} "
        f"H14={h14:.4f} H16={h16:.4f} 3hole_H12={hole3:.4f} spire_H18={spire_v:.4f}"
    )

def ceil_01(x):
    return math.ceil(max(0.0, x) * 100.0 - 1e-9) / 100.0

margin = max(min_margin, ceil_01(3.0 * val_mae), ceil_01(messy_p95))
if max_bound_ev > 0.0 and (empty_v - margin) > max_bound_ev:
    sys.exit(
        f"GATE FAIL [{label}]: two-sided ceiling violated: "
        f"E_bound({empty_v:.4f}) - m({margin:.2f}) = {empty_v - margin:.4f} > E_target({max_bound_ev:.4f})"
    )

print(
    f"[GATE PASS] {label}: valMAE={val_mae:.4f}, top1={top1:.2f}%, Messy_p95={messy_p95:+.4f}, "
    f"p99={messy_p99:+.4f}, OOD({well_side}): empty={empty_v:.3f} H12={h12:.3f} H14={h14:.3f} "
    f"H16={h16:.3f} 3h12={hole3:.3f} spire={spire_v:.3f} | E_bound-m={empty_v - margin:.3f} <= {max_bound_ev:.3f} -> next_m={margin:.2f}",
    file=sys.stderr,
)
print(f"{margin:.2f}")
PY
}

run_arm_pp_bootstrap() {
  local arm="$1"         # rw or lw
  local well_side="$2"   # right or left
  local seed_states="$3"
  local seed_base="$4"   # distinct seed namespace per arm

  local tb0="${OUT_DIR}/${arm}_pp_r0.nnb.tb.bin"
  local nn0="${OUT_DIR}/${arm}_pp_r0_fv5.nn.bin"
  local tb1="${OUT_DIR}/${arm}_pp_r1.nnb.tb.bin"
  local nn1="${OUT_DIR}/${arm}_pp_r1_fv5.nn.bin"

  if [[ "${SKIP_EXISTING}" == "1" && -f "${tb0}" && -f "${LOG_DIR}/${arm}_pp_r0_solve.log" ]]; then
    echo "[$(date '+%H:%M:%S')] Reusing existing ${tb0}"
  else
    echo "================================================================"
    echo "[$(date '+%H:%M:%S')] Starting ${arm} pp_r0 Hard V_out=0 PerPiece (gamma=0.995)"
    echo "================================================================"
    ./build/solve_20row \
      --play-mode=nnb \
      --in="${seed_states}" \
      --out="${tb0}" \
      --level=18 \
      --rng=nes \
      --discount-mode=piece \
      --gamma=0.995 \
      --tol=1e-5 \
      --mc-games=10000 \
      --mc-seed=90000000 \
      --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_pp_r0_solve.log"
  fi
  local r0_stats
  r0_stats=$(check_solve_gate "${LOG_DIR}/${arm}_pp_r0_solve.log" 20.0 0.0 "${arm}_pp_r0_solve")
  local r0_ev0 r0_steps
  read -r r0_ev0 r0_steps <<< "${r0_stats}"

  if [[ "${SKIP_EXISTING}" == "1" && -f "${nn0}" && -f "${LOG_DIR}/${arm}_pp_r0_train.log" ]]; then
    echo "[$(date '+%H:%M:%S')] Reusing existing ${nn0}"
  else
    echo "[$(date '+%H:%M:%S')] Starting ${arm} pp_r0 cold fv5 192x64 distill (600k dec, 35 ep)"
    ./build/train_nn_20row \
      --tb="${tb0}" \
      --out="${nn0}" \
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
      2>&1 | tee "${LOG_DIR}/${arm}_pp_r0_train.log"
  fi
  local m1
  m1=$(check_nn_gate_and_margin "${LOG_DIR}/${arm}_pp_r0_train.log" "${well_side}" 0.60 "${r0_ev0}" "${arm}_pp_r0_train")

  local r1_min_steps r1_min_ev0
  r1_min_steps=$(python3 -c "print(f'{max(20.0, 0.5 * float(${r0_steps})):.4f}')")
  r1_min_ev0=$(python3 -c "print(f'{max(0.0, float(${r0_ev0}) - 1e-3):.6f}')")

  echo "================================================================"
  echo "[$(date '+%H:%M:%S')] Starting ${arm} pp_r1 Soft MPI PerPiece (gamma=0.995, m=${m1})"
  echo "================================================================"
  ./build/solve_20row \
    --play-mode=nnb \
    --in="${seed_states}" \
    --init="${tb0}" \
    --out="${tb1}" \
    --level=18 \
    --rng=nes \
    --discount-mode=piece \
    --gamma=0.995 \
    --boundary-nn="${nn0}" \
    --boundary-margin="${m1}" \
    --tol=1e-5 \
    --mc-games=10000 \
    --mc-seed=90000000 \
    --threads="${THREADS}" \
    2>&1 | tee "${LOG_DIR}/${arm}_pp_r1_solve.log"
  local r1_stats
  r1_stats=$(check_solve_gate "${LOG_DIR}/${arm}_pp_r1_solve.log" "${r1_min_steps}" "${r1_min_ev0}" "${arm}_pp_r1_solve")
  local r1_ev0 r1_steps
  read -r r1_ev0 r1_steps <<< "${r1_stats}"

  echo "[$(date '+%H:%M:%S')] Starting ${arm} pp_r1 cold fv5 192x64 distill (600k dec, 35 ep)"
  ./build/train_nn_20row \
    --tb="${tb1}" \
    --out="${nn1}" \
    --guide-nn="${nn0}" \
    --rollout-margin="${m1}" \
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
    --seed="$((seed_base + 100))" \
    --threads="${THREADS}" \
    2>&1 | tee "${LOG_DIR}/${arm}_pp_r1_train.log"
  local m2
  m2=$(check_nn_gate_and_margin "${LOG_DIR}/${arm}_pp_r1_train.log" "${well_side}" 0.60 "${r1_ev0}" "${arm}_pp_r1_train")
  echo "[$(date '+%H:%M:%S')] Completed ${arm} Stage 1A: E[V_pp1(0)]=${r1_ev0}, steps=${r1_steps}, next_m=${m2}"
}

t_start=$(date +%s)
if [[ "${START_ARM}" == "both" || "${START_ARM}" == "rw" ]]; then
  run_arm_pp_bootstrap "rw" "right" "${RW_SEED_STATES}" 21000000
fi
if [[ "${START_ARM}" == "both" || "${START_ARM}" == "lw" ]]; then
  run_arm_pp_bootstrap "lw" "left"  "${LW_SEED_STATES}" 22000000
fi
t_end=$(date +%s)
echo "================================================================"
echo "DONE Stage 1A (RW + LW PerPiece bootstrap) in $((t_end - t_start))s"
echo "================================================================"
