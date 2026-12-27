#!/usr/bin/env zsh
# Stage 1C: Grounded PerLine (gamma=0.975) pl_r1 solves on fresh 5M on-policy states +
# cold fv5 192x64 distillations + paired RW vs. LW apples-to-apples shootout.
#
# Run wrapped in caffeinate -ims from repo root:
#   caffeinate -ims zsh experimental/das_tablebase/run_well_ab_stage1c.sh
# Optional env: START_ARM=both|rw|lw SKIP_EXISTING=0|1

set -euo pipefail

OUT_DIR="experimental/das_tablebase/data/l18_nnb_well_ab"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

THREADS=10
START_ARM="${START_ARM:-both}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
SOLVE_MARGIN="0.55"

case "${START_ARM}" in
  both|rw|lw) ;;
  *)
    echo "ERROR: invalid START_ARM='${START_ARM}' (expected both, rw, or lw)" >&2
    exit 1
    ;;
esac

for bin in build/solve_20row build/train_nn_20row build/benchmark_20row build/nnb_oracle_prober; do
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
min_steps, min_ev0 = float(min_steps_s), float(min_ev0_s)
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

m_train = re.search(r"train=(\d+)\s+dec\s*\([^\n]*parentInTb=(\d+)", txt)
if not m_train:
    sys.exit(f"GATE FAIL [{label}]: missing train parentInTb line in {log_path}")
train_dec, parent_in_tb = int(m_train.group(1)), int(m_train.group(2))
parent_in_tb_pct = 100.0 * parent_in_tb / max(1, train_dec)

m_messy = re.search(r"Cal Messy[^\n]*p95=([+-]?[0-9.]+)\s+p99=([+-]?[0-9.]+)", txt)
if not m_messy:
    sys.exit(f"GATE FAIL [{label}]: missing Cal Messy line in {log_path}")
messy_p95, messy_p99 = float(m_messy.group(1)), float(m_messy.group(2))

if val_mae > 0.12:
    sys.exit(f"GATE FAIL [{label}]: valMAE={val_mae:.4f} > 0.12")
if messy_p95 > 0.35:
    sys.exit(f"GATE FAIL [{label}]: Messy_p95={messy_p95:+.4f} > +0.35")
if parent_in_tb_pct < 50.0:
    sys.exit(f"GATE FAIL [{label}]: parentInTb={parent_in_tb_pct:.1f}% < 50.0%")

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

h12_c, h14_c, h16_c = max(0.0, h12), max(0.0, h14), max(0.0, h16)
h12_ge_h14 = (h12_c > h14_c) or (h12_c <= 0.10 and h14_c <= h12_c + 0.02)
h14_ge_h16 = (h14_c >= h16_c) or (h14_c <= 0.10 and h16_c <= h14_c + 0.02)
if not (empty_v > h12_c and h12_ge_h14 and h14_ge_h16 and h16 <= 0.50 and hole3 <= 0.80 and spire_v <= 0.50):
    sys.exit(
        f"GATE FAIL [{label}] ({well_side}-well OOD): empty={empty_v:.4f} H12={h12:.4f} "
        f"H14={h14:.4f} H16={h16:.4f} 3hole_H12={hole3:.4f} spire_H18={spire_v:.4f}"
    )

print(
    f"[GATE PASS] {label}: valMAE={val_mae:.4f}, top1={top1:.2f}%, parentInTb={parent_in_tb_pct:.1f}%, "
    f"Messy_p95={messy_p95:+.4f}, p99={messy_p99:+.4f}, OOD({well_side}): empty={empty_v:.3f} "
    f"H12={h12:.3f} H14={h14:.3f} H16={h16:.3f} 3h12={hole3:.3f} spire={spire_v:.3f}",
    file=sys.stderr,
)
PY
}

check_oracle_stick_gate() {
  local log_file="$1"
  local label="$2"
  python3 - "$log_file" "$label" <<'PY'
import re, sys

log_path, label = sys.argv[1:3]
txt = open(log_path, "r", encoding="utf-8", errors="replace").read()
m = re.search(
    r"clean_H0\s+tb=\s*([+-]?[0-9.]+)\s+pl1=\s*([+-]?[0-9.]+)\s+oracle=\s*([+-]?[0-9.]+)(?:±|\+/-)([0-9.]+)",
    txt,
)
if not m:
    sys.exit(f"GATE FAIL [{label}]: missing clean_H0 oracle stick line in {log_path}")
tb_v, nn_v, orc_v, orc_se = float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
gap = orc_v - tb_v
# Fail on anchor inflation (TB > oracle + 0.35) or catastrophic depression (oracle < 4.5).
# Log oracle - TB gap prominently so RW vs. LW Pass-1 grounding balance is audited alongside the shootout.
if tb_v > orc_v + 0.35:
    sys.exit(
        f"GATE FAIL [{label}]: anchor INFLATED tb={tb_v:.3f} > oracle={orc_v:.3f}+/-{orc_se:.3f} + 0.35"
    )
if orc_v < 4.50:
    sys.exit(
        f"GATE FAIL [{label}]: oracle collapsed ({orc_v:.3f} < 4.50)"
    )
status = "GROUNDED" if gap < 0.65 else "PASS1_GAP_REMAINING"
print(
    f"[GATE PASS/{status}] {label}: clean_H0 tb={tb_v:.3f}, pl1_nn={nn_v:.3f}, "
    f"oracle={orc_v:.3f}+/-{orc_se:.3f}, oracle-tb={gap:+.3f}",
    file=sys.stderr,
)
PY
}

run_arm_stage1c() {
  local arm="$1"
  local well_side="$2"
  local seed_base="$3"

  local r1_states="${OUT_DIR}/${arm}_r1_onpol.states.bin"
  local pl0_tb="${OUT_DIR}/${arm}_pl_r0.nnb.tb.bin"
  local ppi_nn="${OUT_DIR}/${arm}_gen975_fv5_ood2.nn.bin"
  local pl1_tb="${OUT_DIR}/${arm}_pl_r1.nnb.tb.bin"
  local pl1_nn="${OUT_DIR}/${arm}_pl_r1_fv5.nn.bin"

  # 1. Grounded PerLine gamma=0.975 solve on fresh 5M on-policy states (m=0.55).
  if [[ "${SKIP_EXISTING}" == "1" && -f "${pl1_tb}" && -f "${LOG_DIR}/${arm}_pl_r1_solve.log" ]] && grep -q "^DONE solve_20row" "${LOG_DIR}/${arm}_pl_r1_solve.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${pl1_tb}"
  else
    echo "================================================================"
    echo "[$(date '+%H:%M:%S')] Starting ${arm} pl_r1 grounded PerLine solve (gamma=0.975, fresh 5M, m=${SOLVE_MARGIN})"
    echo "================================================================"
    ./build/solve_20row \
      --play-mode=nnb \
      --in="${r1_states}" \
      --init="${pl0_tb}" \
      --out="${pl1_tb}" \
      --level=18 \
      --rng=nes \
      --discount-mode=line \
      --gamma=0.975 \
      --boundary-nn="${ppi_nn}" \
      --boundary-margin="${SOLVE_MARGIN}" \
      --boundary-scale=1.0 \
      --tol=1e-5 \
      --mc-games=10000 \
      --mc-seed=90000000 \
      --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_pl_r1_solve.log"
  fi
  check_solve_gate "${LOG_DIR}/${arm}_pl_r1_solve.log" 36.0 4.20 "${arm}_pl_r1_solve"

  # 2. Cold fv5 192x64 distillation of grounded pl_r1 (NO --guide-nn per tablebase_hard_rules.md).
  if [[ "${SKIP_EXISTING}" == "1" && -f "${pl1_nn}" && -f "${LOG_DIR}/${arm}_pl_r1_train.log" ]] && grep -q "^DONE train_nn_20row" "${LOG_DIR}/${arm}_pl_r1_train.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${pl1_nn}"
  else
    echo "[$(date '+%H:%M:%S')] Starting ${arm} pl_r1 cold fv5 192x64 distill (600k dec, 35 ep, no guide)"
    ./build/train_nn_20row \
      --tb="${pl1_tb}" \
      --out="${pl1_nn}" \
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
      2>&1 | tee "${LOG_DIR}/${arm}_pl_r1_train.log"
  fi
  check_nn_ood_gate "${LOG_DIR}/${arm}_pl_r1_train.log" "${well_side}" "${arm}_pl_r1_train"

  # 3. Post-solve Hybrid oracle stick check (verify anchor grounding on pl_r1 — neither inflated nor collapsed).
  if [[ "${SKIP_EXISTING}" == "1" && -s "${LOG_DIR}/${arm}_pl_r1_oracle_stick.log" ]] && grep -q "oracle = realized discounted return" "${LOG_DIR}/${arm}_pl_r1_oracle_stick.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${LOG_DIR}/${arm}_pl_r1_oracle_stick.log"
  else
    echo "[$(date '+%H:%M:%S')] Running ${arm} pl_r1 Hybrid oracle stick check (well=${well_side}, M=400)"
    ./build/nnb_oracle_prober \
      --tb="${pl1_tb}" \
      --oracle-nn="${pl1_nn}" \
      --nn="pl1:${pl1_nn}" \
      --well-side="${well_side}" \
      --plays=400 \
      --seed=777 \
      --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_pl_r1_oracle_stick.log"
  fi
  check_oracle_stick_gate "${LOG_DIR}/${arm}_pl_r1_oracle_stick.log" "${arm}_pl_r1_oracle_stick"
}

run_shootout() {
  echo "================================================================"
  echo "[$(date '+%H:%M:%S')] Starting Paired RW vs. LW Shootout (seed=30,000,000)"
  echo "================================================================"
  for arm in rw lw; do
    local tb="${OUT_DIR}/${arm}_pl_r1.nnb.tb.bin"
    local nn="${OUT_DIR}/${arm}_pl_r1_fv5.nn.bin"
    for m in 0.05 0.10 0.15; do
      local mtag="${m/./}"
      echo "--- ${arm} 1-ply 2000g m=${m} ---"
      ./build/benchmark_20row \
        --play-mode=nnb --mode=l18 --agent=tbnn \
        --tb="${tb}" --nn="${nn}" --out-margin="${m}" \
        --games=2000 --seed=30000000 --threads="${THREADS}" \
        --dump-games="${LOG_DIR}/${arm}_pl_r1_1ply_m${mtag}_2k.csv" \
        2>&1 | tee "${LOG_DIR}/${arm}_pl_r1_1ply_m${mtag}_2k.log"
    done
    echo "--- ${arm} 2-ply ALL 500g m=0.05 ---"
    ./build/benchmark_20row \
      --play-mode=nnb --mode=l18 --agent=tbnn \
      --tb="${tb}" --nn="${nn}" --out-margin=0.05 \
      --allout-ply2-top-k=all \
      --games=500 --seed=30000000 --threads="${THREADS}" \
      --dump-games="${LOG_DIR}/${arm}_pl_r1_2ply_m005_500g.csv" \
      2>&1 | tee "${LOG_DIR}/${arm}_pl_r1_2ply_m005_500g.log"
    echo "--- ${arm} Standalone NN-only 500g ---"
    ./build/benchmark_20row \
      --play-mode=nnb --mode=l18 --agent=tbnn \
      --nn="${nn}" --gamma=0.975 --discount-mode=line \
      --games=500 --seed=30000000 --threads="${THREADS}" \
      --dump-games="${LOG_DIR}/${arm}_pl_r1_nnonly_500g.csv" \
      2>&1 | tee "${LOG_DIR}/${arm}_pl_r1_nnonly_500g.log"
    echo "--- ${arm} Uncapped L18 Endurance 200g 1-ply m=0.05 ---"
    ./build/benchmark_20row \
      --play-mode=nnb --mode=l18 --agent=tbnn \
      --tb="${tb}" --nn="${nn}" --out-margin=0.05 \
      --max-lines=0 --max-pieces=10000 \
      --games=200 --seed=30000000 --threads="${THREADS}" \
      --dump-games="${LOG_DIR}/${arm}_pl_r1_uncapped_200g.csv" \
      2>&1 | tee "${LOG_DIR}/${arm}_pl_r1_uncapped_200g.log"
  done

  # Paired statistical comparison (LW - RW) across all shootout arms.
  python3 - "${LOG_DIR}" <<'PY'
import csv, math, os, sys

log_dir = sys.argv[1]
pairs = [
    ("1-ply 2000g m=0.05", "1ply_m005_2k.csv"),
    ("1-ply 2000g m=0.10", "1ply_m010_2k.csv"),
    ("1-ply 2000g m=0.15", "1ply_m015_2k.csv"),
    ("2-ply ALL 500g m=0.05", "2ply_m005_500g.csv"),
    ("NN-only 500g", "nnonly_500g.csv"),
    ("Uncapped L18 200g", "uncapped_200g.csv"),
]

def load_csv(path):
    rows = {}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[int(r["game_idx"])] = (
                float(r["score"]),
                int(r["lines"]),
                int(r["tetris_lines"]),
                int(r["reached_goal"]),
                int(r["pieces"]),
            )
    return rows

print("\n==================== PAIRED RW vs. LW SUMMARY (LW - RW) ====================")
for label, suffix in pairs:
    rw_p = os.path.join(log_dir, f"rw_pl_r1_{suffix}")
    lw_p = os.path.join(log_dir, f"lw_pl_r1_{suffix}")
    if not (os.path.exists(rw_p) and os.path.exists(lw_p)):
        continue
    rw = load_csv(rw_p)
    lw = load_csv(lw_p)
    idxs = sorted(set(rw.keys()) & set(lw.keys()))
    n = len(idxs)
    if n == 0:
        continue
    diffs = [lw[i][0] - rw[i][0] for i in idxs]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1)
    se_d = math.sqrt(var_d / n)
    z = mean_d / se_d if se_d > 0 else 0.0
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    ties = n - wins - losses
    rw_mean = sum(rw[i][0] for i in idxs) / n
    lw_mean = sum(lw[i][0] for i in idxs) / n
    rw_goal = 100.0 * sum(rw[i][3] for i in idxs) / n
    lw_goal = 100.0 * sum(lw[i][3] for i in idxs) / n
    rw_trt = 100.0 * sum(rw[i][2] for i in idxs) / max(1, sum(rw[i][1] for i in idxs))
    lw_trt = 100.0 * sum(lw[i][2] for i in idxs) / max(1, sum(lw[i][1] for i in idxs))
    extra = ""
    if "Uncapped" in label:
        rw_lines = sum(rw[i][1] for i in idxs) / n
        lw_lines = sum(lw[i][1] for i in idxs) / n
        rw_pcs = sum(rw[i][4] for i in idxs) / n
        lw_pcs = sum(lw[i][4] for i in idxs) / n
        extra = f" | lines={rw_lines:.1f} vs {lw_lines:.1f}, pcs={rw_pcs:.0f} vs {lw_pcs:.0f}"
    print(
        f"{label:24s} | RW={rw_mean:9.1f} (Goal {rw_goal:5.1f}%, TRT {rw_trt:4.1f}%) "
        f"| LW={lw_mean:9.1f} (Goal {lw_goal:5.1f}%, TRT {lw_trt:4.1f}%) "
        f"| LW-RW={mean_d:+8.1f} +/- {se_d:6.1f} (z={z:+5.2f}, W/L/T={wins}/{losses}/{ties}){extra}"
    )
PY
}

t_start=$(date +%s)
if [[ "${START_ARM}" == "both" || "${START_ARM}" == "rw" ]]; then
  run_arm_stage1c "rw" "right" 27000000
fi
if [[ "${START_ARM}" == "both" || "${START_ARM}" == "lw" ]]; then
  run_arm_stage1c "lw" "left"  28000000
fi
if [[ "${START_ARM}" == "both" ]]; then
  run_shootout
fi
t_end=$(date +%s)
echo "================================================================"
echo "DONE Stage 1C (RW + LW grounded pl_r1 + paired shootout) in $((t_end - t_start))s"
echo "================================================================"
