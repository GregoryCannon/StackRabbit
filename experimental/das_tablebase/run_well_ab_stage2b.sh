#!/usr/bin/env zsh
# Stage 2B (Clean Anchor-Gate-First): Equilibrium Grounding for RW vs. LW NNB L18 10 Hz
# (gamma=0.975 [line], fv5 192x64, strictly identical hyperparameters on both arms).
#
# Per arm (rw, lw):
#   1. Round-2 Imitation-Rank PPI (12k r1_onpol @ M=24, h=200 [low ~0.14 bootstrap drag] +
#      5.4k probe-disjoint mirror-symmetric tall OOD @ M=48, h=120) from clean-OOD pl_r1_mixedclean
#      + warm g2_ppi_fv5 train (80 ep, rank-weight=4.0) + flat-slab OOD & dual Hybrid/NN-only gate
#   2. Grounded equilibrium pl_r2 solve on 5M r1_onpol (m=0.35, scale=1.0, gated on steps>=40, z<=3.5)
#   3. Cold fv5 192x64 distillation (train_nn_20row, no --guide-nn, wd=1.5e-4, 600k dec, 35 ep)
#      + strict valMAE / Messy_p95 / parentInTb / active-well OOD gate
#   4. Post-pl_r2 Hybrid oracle stick + full paired RW vs. LW shootout + mirror-eval control
#
# Run wrapped in caffeinate -ims from repo root:
#   caffeinate -ims zsh experimental/das_tablebase/run_well_ab_stage2b.sh
# Optional env: START_ARM=both|rw|lw SKIP_EXISTING=0|1
set -euo pipefail

OUT_DIR="experimental/das_tablebase/data/l18_nnb_well_ab"
LOG_DIR="${OUT_DIR}/logs"
SCRATCH="/Users/gregcannon/.gemini/antigravity/brain/8c4cbad4-5bf4-4064-b5a7-a5fa45c62b26/scratch"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

THREADS=10
START_ARM="${START_ARM:-both}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
PL2_MARGIN="0.35"

case "${START_ARM}" in
  both|rw|lw) ;;
  *)
    echo "ERROR: invalid START_ARM='${START_ARM}' (expected both, rw, or lw)" >&2
    exit 1
    ;;
esac

for bin in build/train_nn_20row build/nnb_playout_labeler build/nnb_label_trainer \
           build/solve_20row build/nnb_oracle_prober build/benchmark_20row \
           "${SCRATCH}/check_flat_ood" "${SCRATCH}/diag_well_mirror"; do
  if [[ ! -x "${bin}" ]]; then
    echo "ERROR: missing executable ${bin}" >&2
    exit 1
  fi
done

check_flat_ood_gate() {
  local ood_log="$1"
  local well_side="$2"
  local max_h16="$3"
  local max_3h="$4"
  local label="$5"
  python3 - "$ood_log" "$well_side" "$max_h16" "$max_3h" "$label" <<'PY'
import re, sys

log_path, well_side, max_h16_s, max_3h_s, label = sys.argv[1:6]
max_h16, max_3h = float(max_h16_s), float(max_3h_s)
txt = open(log_path, "r", encoding="utf-8", errors="replace").read()
m_rw = re.search(
    r"OOD probes \(E\[V_nn\]\):\s*empty=([+-]?[0-9.]+)\s+clean_H12=([+-]?[0-9.]+)\s+clean_H14=([+-]?[0-9.]+)\s+clean_H16=([+-]?[0-9.]+)\s+3hole_H12=([+-]?[0-9.]+)\s+spire_H18=([+-]?[0-9.]+)",
    txt,
)
m_lw = re.search(
    r"OOD probes LW \(E\[V_nn\]\):\s*lw_H12=([+-]?[0-9.]+)\s+lw_H14=([+-]?[0-9.]+)\s+lw_H16=([+-]?[0-9.]+)\s+lw_3hole_H12=([+-]?[0-9.]+)",
    txt,
)
if not m_rw or not m_lw:
    sys.exit(f"GATE FAIL [{label}]: missing flat OOD lines in {log_path}")
empty_v, spire_v = float(m_rw.group(1)), float(m_rw.group(6))
if well_side == "right":
    h12, h14, h16, hole3 = float(m_rw.group(2)), float(m_rw.group(3)), float(m_rw.group(4)), float(m_rw.group(5))
else:
    h12, h14, h16, hole3 = float(m_lw.group(1)), float(m_lw.group(2)), float(m_lw.group(3)), float(m_lw.group(4))
h12_c, h14_c, h16_c = max(0.0, h12), max(0.0, h14), max(0.0, h16)
h12_ge_h14 = (h12_c > h14_c) or (h12_c <= 0.15 and h14_c <= 0.15)
h14_ge_h16 = (h14_c >= h16_c) or (h14_c <= 0.15 and h16_c <= 0.20)
if not (empty_v > h12_c and h12_ge_h14 and h14_ge_h16 and h16 <= max_h16 and hole3 <= max_3h and spire_v <= 0.45):
    sys.exit(
        f"GATE FAIL [{label}] (flat OOD {well_side}): empty={empty_v:.3f} H12={h12:.3f} "
        f"H14={h14:.3f} H16={h16:.3f} 3h12={hole3:.3f} spire={spire_v:.3f}"
    )
print(
    f"[GATE PASS] {label} (flat OOD {well_side}): empty={empty_v:.3f} H12={h12:.3f} "
    f"H14={h14:.3f} H16={h16:.3f} 3h12={hole3:.3f} spire={spire_v:.3f}",
    file=sys.stderr,
)
PY
}

check_ppi_stick_gate() {
  local hyb_log="$1"
  local nn_log="$2"
  local margin="$3"
  local label="$4"
  python3 - "$hyb_log" "$nn_log" "$margin" "$label" <<'PY'
import re, sys

hyb_path, nn_path, margin_s, label = sys.argv[1:5]
margin = float(margin_s)
hyb_txt = open(hyb_path, "r", encoding="utf-8", errors="replace").read()
nn_txt = open(nn_path, "r", encoding="utf-8", errors="replace").read()

def parse_row(txt, name):
    m = re.search(
        rf"^\s*{re.escape(name)}\s+tb=\s*(?:\(miss\)|[+-]?[0-9.]+)\s+g2=\s*([+-]?[0-9.]+)\s+oracle=\s*([+-]?[0-9.]+)(?:±|\+/-)([0-9.]+)",
        txt,
        re.M,
    )
    if not m:
        sys.exit(f"GATE FAIL [{label}]: missing {name} row")
    return float(m.group(1)), float(m.group(2)), float(m.group(3))

g2_h0, hyb_h0, se_h0 = parse_row(hyb_txt, "clean_H0")
_, nn_h0, _ = parse_row(nn_txt, "clean_H0")
g2_3h, hyb_3h, _ = parse_row(hyb_txt, "3hole_H12")
g2_sp, _, _ = parse_row(hyb_txt, "spire_H18")

# 1. Two-sided ceiling at H0 against BOTH Hybrid and Own-policy NN-only oracles.
if g2_h0 - margin > hyb_h0:
    sys.exit(f"GATE FAIL [{label}]: E_bound-m={g2_h0-margin:.3f} > hybrid_oracle={hyb_h0:.3f}")
if g2_h0 - margin > nn_h0 + 0.15:
    sys.exit(f"GATE FAIL [{label}]: E_bound-m={g2_h0-margin:.3f} > nnonly_oracle={nn_h0:.3f}+0.15")

# 2. Core positive-bias-flip check across clean_H0..12 + f7_* (rejects gen975b/gen965b positive flip).
core_boards = [f"clean_H{h}" for h in range(13)] + ["f7_4well_H5", "f7_8well_H9", "f7_10well_H11", "f7_low1hole_H5"]
hyb_diffs = []
nn_diffs = []
max_alive_over = -999.0
for b in core_boards:
    v, ho, _ = parse_row(hyb_txt, b)
    _, no, _ = parse_row(nn_txt, b)
    hyb_diffs.append(v - ho)
    nn_diffs.append(v - no)
    if v - ho > max_alive_over:
        max_alive_over = v - ho
mean_hyb_bias = sum(hyb_diffs) / len(hyb_diffs)
mean_nn_bias = sum(nn_diffs) / len(nn_diffs)
if mean_hyb_bias > 0.15:
    sys.exit(f"GATE FAIL [{label}]: positive core bias vs Hybrid oracle ({mean_hyb_bias:+.3f} > +0.15)")
if mean_nn_bias > 0.55:
    sys.exit(f"GATE FAIL [{label}]: positive core bias vs NN-only oracle ({mean_nn_bias:+.3f} > +0.55)")
if max_alive_over > margin + 0.20:
    sys.exit(f"GATE FAIL [{label}]: alive frontier overest {max_alive_over:+.3f} > m+0.20 ({margin+0.20:.2f})")

# 3. Symmetrically check ALL dead heights clean_H12..H20 (cliff-adjacent = within 2 rows of last alive height).
max_dead = -999.0
last_alive_h = 11
for h in range(12, 21):
    b = f"clean_H{h}"
    v, ho, _ = parse_row(hyb_txt, b)
    if ho > 0.05:
        last_alive_h = h
    else:
        if v > max_dead:
            max_dead = v
        is_cliff = (h <= last_alive_h + 2)
        cap = margin + (0.50 if is_cliff else 0.25)
        if v > cap:
            sys.exit(f"GATE FAIL [{label}]: dead tall {b} g2={v:.3f} > cap={cap:.2f} (m={margin:.2f}, lastAlive=H{last_alive_h})")
if g2_sp > 0.45:
    sys.exit(f"GATE FAIL [{label}]: spire_H18 g2={g2_sp:.3f} > 0.45")
if g2_3h > max(0.85, hyb_3h + 0.40):
    sys.exit(f"GATE FAIL [{label}]: 3hole_H12 g2={g2_3h:.3f} vs hybrid_oracle={hyb_3h:.3f}")

print(
    f"[GATE PASS] {label}: g2_H0={g2_h0:.3f} (E-m={g2_h0-margin:.3f}) vs hyb={hyb_h0:.3f}+/-{se_h0:.3f} / "
    f"nn={nn_h0:.3f}, coreBias(hyb/nn)={mean_hyb_bias:+.3f}/{mean_nn_bias:+.3f}, "
    f"maxAliveOver={max_alive_over:+.3f}, maxDead={max_dead:.3f}, 3h12={g2_3h:.3f}, spire={g2_sp:.3f}",
    file=sys.stderr,
)
PY
}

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
if status != "ok" or holes != 0:
    sys.exit(f"GATE FAIL [{label}]: bad maxVBoard H={h} holes={holes} status={status}")

m_mc = re.search(
    r"Soft-MC\s+\(\d+g,\s*seed=\d+\):\s*mean=([0-9.]+)\s*\+/-\s*([0-9.]+)\s+vs\s+E\[V\(0\)\]=([0-9.]+)\s+\(z=([0-9.]+)\s+(PASS|FAIL)\)\s+steps=([0-9.]+)",
    txt,
)
if not m_mc:
    sys.exit(f"GATE FAIL [{label}]: missing Soft-MC line in {log_path}")
mc_mean, mc_se, ev0, z, z_status, steps = (
    float(m_mc.group(1)), float(m_mc.group(2)), float(m_mc.group(3)),
    float(m_mc.group(4)), m_mc.group(5), float(m_mc.group(6)),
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

check_nn_train_gate() {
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
parent_pct = 100.0 * int(m_train.group(2)) / max(1, int(m_train.group(1)))

m_messy = re.search(r"Cal Messy[^\n]*p95=([+-]?[0-9.]+)\s+p99=([+-]?[0-9.]+)", txt)
if not m_messy:
    sys.exit(f"GATE FAIL [{label}]: missing Cal Messy line in {log_path}")
messy_p95, messy_p99 = float(m_messy.group(1)), float(m_messy.group(2))

if val_mae > 0.10:
    sys.exit(f"GATE FAIL [{label}]: valMAE={val_mae:.4f} > 0.10")
if messy_p95 > 0.30:
    sys.exit(f"GATE FAIL [{label}]: Messy_p95={messy_p95:+.4f} > +0.30")
if parent_pct < 70.0:
    sys.exit(f"GATE FAIL [{label}]: parentInTb={parent_pct:.1f}% < 70.0%")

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

empty_v, spire_v = float(m_rw.group(1)), float(m_rw.group(6))
if well_side == "right":
    h12, h14, h16, hole3 = float(m_rw.group(2)), float(m_rw.group(3)), float(m_rw.group(4)), float(m_rw.group(5))
else:
    h12, h14, h16, hole3 = float(m_lw.group(1)), float(m_lw.group(2)), float(m_lw.group(3)), float(m_lw.group(4))

h12_c, h14_c, h16_c = max(0.0, h12), max(0.0, h14), max(0.0, h16)
h12_ge_h14 = (h12_c > h14_c) or (h12_c <= 0.15 and h14_c <= 0.15)
h14_ge_h16 = (h14_c >= h16_c) or (h14_c <= 0.15 and h16_c <= 0.20)
if not (empty_v > h12_c and h12_ge_h14 and h14_ge_h16 and h16 <= 0.55 and hole3 <= 0.85 and spire_v <= 0.50):
    sys.exit(
        f"GATE FAIL [{label}] ({well_side}-well OOD): empty={empty_v:.4f} H12={h12:.4f} "
        f"H14={h14:.4f} H16={h16:.4f} 3hole_H12={hole3:.4f} spire_H18={spire_v:.4f}"
    )

print(
    f"[GATE PASS] {label}: valMAE={val_mae:.4f}, top1={top1:.2f}%, parentInTb={parent_pct:.1f}%, "
    f"Messy_p95={messy_p95:+.4f}, p99={messy_p99:+.4f}, OOD({well_side}): empty={empty_v:.3f} "
    f"H12={h12:.3f} H14={h14:.3f} H16={h16:.3f} 3h12={hole3:.3f} spire={spire_v:.3f}",
    file=sys.stderr,
)
PY
}

check_pl2_stick_gate() {
  local stick_log="$1"
  local label="$2"
  python3 - "$stick_log" "$label" <<'PY'
import re, sys

st_path, label = sys.argv[1:3]
st_txt = open(st_path, "r", encoding="utf-8", errors="replace").read()
m = re.search(
    r"clean_H0\s+tb=\s*([+-]?[0-9.]+)\s+pl2=\s*([+-]?[0-9.]+)\s+oracle=\s*([+-]?[0-9.]+)(?:±|\+/-)([0-9.]+)",
    st_txt,
)
if not m:
    sys.exit(f"GATE FAIL [{label}]: missing clean_H0 oracle stick line in {st_path}")
tb_v, nn_v, orc_v, orc_se = float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
gap = orc_v - tb_v
if abs(nn_v - tb_v) > 0.15:
    sys.exit(f"GATE FAIL [{label}]: fidelity |pl2_nn-tb|={abs(nn_v-tb_v):.3f} > 0.15")
if tb_v > orc_v + 0.35:
    sys.exit(f"GATE FAIL [{label}]: anchor INFLATED tb={tb_v:.3f} > oracle={orc_v:.3f}+/-{orc_se:.3f}+0.35")

status = "ANCHOR_GATE_PASS" if gap < 0.60 else "ANCHOR_GAP_REMAINING"
print(
    f"[GATE PASS/{status}] {label}: clean_H0 tb={tb_v:.3f}, pl2_nn={nn_v:.3f}, "
    f"oracle={orc_v:.3f}+/-{orc_se:.3f}, oracle-tb={gap:+.3f}",
    file=sys.stderr,
)
PY
}

run_arm_stage2b() {
  local arm="$1"
  local well_side="$2"
  local seed_base="$3"

  local r1_states="${OUT_DIR}/${arm}_r1_onpol.states.bin"
  local pl1_tb="${OUT_DIR}/${arm}_pl_r1.nnb.tb.bin"
  local pl1_mc="${OUT_DIR}/${arm}_pl_r1_mixedclean_fv5.nn.bin"
  local g2_lbl="${OUT_DIR}/${arm}_g2_ppi_labels.tsv"
  local g2_rk="${OUT_DIR}/${arm}_g2_ppi_rank.tsv"
  local g2_t1="${OUT_DIR}/${arm}_g2_tall_ood_2400.tsv"
  local g2_t2="${OUT_DIR}/${arm}_g2_clean_tall_3000.tsv"
  local g2_all="${OUT_DIR}/${arm}_g2_ppi_plus_ood2.tsv"
  local g2_nn="${OUT_DIR}/${arm}_g2_ppi_fv5.nn.bin"
  local pl2_tb="${OUT_DIR}/${arm}_pl_r2.nnb.tb.bin"
  local pl2_nn="${OUT_DIR}/${arm}_pl_r2_fv5.nn.bin"

  # 1. Round-2 Imitation-Rank PPI (g2) from clean-OOD pl_r1_mixedclean: 12k @ M=24,h=200 + 5.4k tall OOD.
  if [[ "${SKIP_EXISTING}" == "1" && -s "${g2_lbl}" && -s "${g2_rk}" && -f "${LOG_DIR}/${arm}_g2_ppi_label.log" ]] && grep -q "Per-board labels written to:" "${LOG_DIR}/${arm}_g2_ppi_label.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${g2_lbl}"
  else
    echo "================================================================"
    echo "[$(date '+%H:%M:%S')] Starting ${arm} Round-2 Imitation-Rank PPI labeling (12k r1_onpol @ M=24, h=200)"
    echo "================================================================"
    ./build/nnb_playout_labeler \
      --nn="${pl1_mc}" \
      --states="${r1_states}" \
      --out="${g2_lbl}" \
      --rank-out="${g2_rk}" \
      --rank-source=net \
      --rank-cands=8 \
      --per-stratum=2000 \
      --m=24 \
      --h=200 \
      --gamma=0.975 \
      --disc-mode=line \
      --seed="$((seed_base + 300))" \
      --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_g2_ppi_label.log"
  fi

  if [[ "${SKIP_EXISTING}" == "1" && -s "${g2_t1}" && -f "${LOG_DIR}/${arm}_g2_tall1_label.log" ]] && grep -q "Per-board labels written to:" "${LOG_DIR}/${arm}_g2_tall1_label.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${g2_t1}"
  else
    ./build/nnb_playout_labeler \
      --nn="${pl1_mc}" \
      --states="${OUT_DIR}/tall_ood_supp_2400.states.bin" \
      --out="${g2_t1}" \
      --per-stratum=3000 --m=48 --h=120 --gamma=0.975 --disc-mode=line \
      --seed="$((seed_base + 350))" --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_g2_tall1_label.log"
  fi

  if [[ "${SKIP_EXISTING}" == "1" && -s "${g2_t2}" && -f "${LOG_DIR}/${arm}_g2_tall2_label.log" ]] && grep -q "Per-board labels written to:" "${LOG_DIR}/${arm}_g2_tall2_label.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${g2_t2}"
  else
    ./build/nnb_playout_labeler \
      --nn="${pl1_mc}" \
      --states="${OUT_DIR}/clean_tall_supp_3000.states.bin" \
      --out="${g2_t2}" \
      --per-stratum=3000 --m=48 --h=120 --gamma=0.975 --disc-mode=line \
      --seed="$((seed_base + 360))" --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_g2_tall2_label.log"
  fi

  if [[ "${SKIP_EXISTING}" == "1" && -s "${g2_all}" && -s "${g2_nn}" && -f "${LOG_DIR}/${arm}_g2_ppi_train.log" ]] && grep -q "^Saved " "${LOG_DIR}/${arm}_g2_ppi_train.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${g2_nn}"
  else
    python3 - "${g2_lbl}" "${g2_t1}" "${g2_t2}" "${g2_all}" <<'PY'
import sys
base_p, t1_p, t2_p, out_p = sys.argv[1:5]
base = open(base_p, "r", encoding="utf-8").readlines()
def data_rows(p):
    return [l for l in open(p, "r", encoding="utf-8") if l.strip() and not l.startswith("#") and not l.startswith("stratum\t")]
r1, r2 = data_rows(t1_p), data_rows(t2_p)
with open(out_p, "w", encoding="utf-8") as f:
    f.writelines(base)
    f.writelines(r1)
    f.writelines(r2)
print(f"Merged g2 PPI labels: {len(base)} + {len(r1)} + {len(r2)} -> {len(base)+len(r1)+len(r2)} lines in {out_p}")
PY

    echo "[$(date '+%H:%M:%S')] Training ${arm}_g2_ppi_fv5.nn.bin (warm from pl1_mc, rank-weight=4.0, 80 ep)"
    ./build/nnb_label_trainer \
      --labels="${g2_all}" \
      --rank="${g2_rk}" \
      --rank-weight=4.0 \
      --init-nn="${pl1_mc}" \
      --out="${g2_nn}" \
      --feature-version=5 \
      --h1=192 \
      --h2=64 \
      --epochs=80 \
      --lr=1e-3 \
      --bs=256 \
      --seed="$((seed_base + 400))" \
      --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_g2_ppi_train.log"
  fi

  # Flat-slab OOD + Dual (Hybrid + Own-policy NN-only) Post-PPI Verification Gate.
  "${SCRATCH}/check_flat_ood" "${g2_nn}" 2>&1 | tee "${LOG_DIR}/${arm}_g2_ppi_flat_ood.log"
  check_flat_ood_gate "${LOG_DIR}/${arm}_g2_ppi_flat_ood.log" "${well_side}" 0.30 0.70 "${arm}_g2_ppi_flat_ood"

  if [[ "${SKIP_EXISTING}" == "1" && -s "${LOG_DIR}/${arm}_g2_ppi_stick_hybrid.log" ]] && grep -q "oracle = realized discounted return" "${LOG_DIR}/${arm}_g2_ppi_stick_hybrid.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${arm}_g2_ppi_stick_hybrid.log"
  else
    echo "[$(date '+%H:%M:%S')] Auditing ${arm}_g2_ppi_fv5 Hybrid oracle stick (well=${well_side}, M=400)"
    ./build/nnb_oracle_prober \
      --tb="${pl1_tb}" --oracle-nn="${pl1_mc}" --nn="g2:${g2_nn}" \
      --well-side="${well_side}" --plays=400 --seed=777 --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_g2_ppi_stick_hybrid.log"
  fi
  if [[ "${SKIP_EXISTING}" == "1" && -s "${LOG_DIR}/${arm}_g2_ppi_stick_nnonly.log" ]] && grep -q "oracle = realized discounted return" "${LOG_DIR}/${arm}_g2_ppi_stick_nnonly.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${arm}_g2_ppi_stick_nnonly.log"
  else
    echo "[$(date '+%H:%M:%S')] Auditing ${arm}_g2_ppi_fv5 Own-policy NN-only oracle stick (well=${well_side}, M=400)"
    ./build/nnb_oracle_prober \
      --tb="${pl1_tb}" --oracle-nn="${g2_nn}" --oracle-nn-only --nn="g2:${g2_nn}" \
      --well-side="${well_side}" --plays=400 --seed=777 --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_g2_ppi_stick_nnonly.log"
  fi
  check_ppi_stick_gate "${LOG_DIR}/${arm}_g2_ppi_stick_hybrid.log" "${LOG_DIR}/${arm}_g2_ppi_stick_nnonly.log" "${PL2_MARGIN}" "${arm}_g2_ppi_stick"

  # 2. Grounded equilibrium pl_r2 Solve on 5M r1_onpol (m=0.35, scale=1.0).
  if [[ "${SKIP_EXISTING}" == "1" && -s "${pl2_tb}" && -f "${LOG_DIR}/${arm}_pl_r2_solve.log" ]] && grep -q "^DONE solve_20row" "${LOG_DIR}/${arm}_pl_r2_solve.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${pl2_tb}"
  else
    echo "================================================================"
    echo "[$(date '+%H:%M:%S')] Starting ${arm} pl_r2 grounded PerLine solve (gamma=0.975, 5M, m=${PL2_MARGIN})"
    echo "================================================================"
    ./build/solve_20row \
      --play-mode=nnb \
      --in="${r1_states}" \
      --init="${pl1_tb}" \
      --out="${pl2_tb}" \
      --level=18 \
      --rng=nes \
      --discount-mode=line \
      --gamma=0.975 \
      --boundary-nn="${g2_nn}" \
      --boundary-margin="${PL2_MARGIN}" \
      --boundary-scale=1.0 \
      --tol=1e-5 \
      --mc-games=10000 \
      --mc-seed=90000000 \
      --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_pl_r2_solve.log"
  fi
  check_solve_gate "${LOG_DIR}/${arm}_pl_r2_solve.log" 36.0 4.75 "${arm}_pl_r2_solve"

  # 3. Cold fv5 192x64 Distillation of pl_r2 (pure train_nn_20row, no --guide-nn, wd=1.5e-4, 600k, 35 ep).
  if [[ "${SKIP_EXISTING}" == "1" && -s "${pl2_nn}" && -f "${LOG_DIR}/${arm}_pl_r2_train.log" ]] && grep -q "^DONE train_nn_20row" "${LOG_DIR}/${arm}_pl_r2_train.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${pl2_nn}"
  else
    echo "[$(date '+%H:%M:%S')] Training ${arm} pl_r2 Cold fv5 192x64 distill (600k dec, no guide, wd=1.5e-4, 35 ep)"
    ./build/train_nn_20row \
      --tb="${pl2_tb}" \
      --out="${pl2_nn}" \
      --feature-version=5 \
      --h1=192 \
      --h2=64 \
      --games=20000 \
      --max-decisions=600000 \
      --val-decisions=15000 \
      --danger-frac=0.15 \
      --danger-eps=0.50 \
      --weight-decay=1.5e-4 \
      --epochs=35 \
      --lr=2e-3 \
      --min-lr=1e-4 \
      --val-weight=3.0 \
      --child-val-weight=3.0 \
      --rank-weight=1.5 \
      --huber-delta=0.25 \
      --seed="$((seed_base + 600))" \
      --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_pl_r2_train.log"
  fi
  check_nn_train_gate "${LOG_DIR}/${arm}_pl_r2_train.log" "${well_side}" "${arm}_pl_r2_train"

  # 4. Post-pl_r2 Hybrid oracle stick check.
  if [[ "${SKIP_EXISTING}" == "1" && -s "${LOG_DIR}/${arm}_pl_r2_oracle_stick.log" ]] && grep -q "oracle = realized discounted return" "${LOG_DIR}/${arm}_pl_r2_oracle_stick.log"; then
    echo "[$(date '+%H:%M:%S')] Reusing completed ${arm}_pl_r2_oracle_stick.log"
  else
    echo "[$(date '+%H:%M:%S')] Running ${arm} pl_r2 Hybrid oracle stick check (well=${well_side}, M=400)"
    ./build/nnb_oracle_prober \
      --tb="${pl2_tb}" --oracle-nn="${pl2_nn}" --nn="pl2:${pl2_nn}" \
      --well-side="${well_side}" --plays=400 --seed=777 --threads="${THREADS}" \
      2>&1 | tee "${LOG_DIR}/${arm}_pl_r2_oracle_stick.log"
  fi
  check_pl2_stick_gate "${LOG_DIR}/${arm}_pl_r2_oracle_stick.log" "${arm}_pl_r2_oracle_stick"
}

run_pl2_shootout() {
  echo "================================================================"
  echo "[$(date '+%H:%M:%S')] Stage 2B Paired Shootout + Mirror Control (pl_r2 + pl_r2_fv5, seed=30,000,000)"
  echo "================================================================"
  for arm in rw lw; do
    local tb="${OUT_DIR}/${arm}_pl_r2.nnb.tb.bin"
    local nn="${OUT_DIR}/${arm}_pl_r2_fv5.nn.bin"
    for m in 0.05 0.10 0.15; do
      local mtag="${m/./}"
      local csv="${LOG_DIR}/${arm}_pl_r2_1ply_m${mtag}_2k.csv"
      if [[ "${SKIP_EXISTING}" == "1" && -s "${csv}" ]]; then
        echo "[$(date '+%H:%M:%S')] Reusing ${csv}"
      else
        echo "--- ${arm} pl_r2 1-ply 2000g m=${m} ---"
        ./build/benchmark_20row --play-mode=nnb --mode=l18 --agent=tbnn \
          --tb="${tb}" --nn="${nn}" --out-margin="${m}" \
          --games=2000 --seed=30000000 --threads="${THREADS}" \
          --dump-games="${csv}" \
          2>&1 | tee "${LOG_DIR}/${arm}_pl_r2_1ply_m${mtag}_2k.log"
      fi
    done
    local csv2="${LOG_DIR}/${arm}_pl_r2_2ply_m005_500g.csv"
    if [[ "${SKIP_EXISTING}" == "1" && -s "${csv2}" ]]; then
      echo "[$(date '+%H:%M:%S')] Reusing ${csv2}"
    else
      echo "--- ${arm} pl_r2 2-ply ALL 500g m=0.05 ---"
      ./build/benchmark_20row --play-mode=nnb --mode=l18 --agent=tbnn \
        --tb="${tb}" --nn="${nn}" --out-margin=0.05 \
        --allout-ply2-top-k=all \
        --games=500 --seed=30000000 --threads="${THREADS}" \
        --dump-games="${csv2}" \
        2>&1 | tee "${LOG_DIR}/${arm}_pl_r2_2ply_m005_500g.log"
    fi
    local csvn="${LOG_DIR}/${arm}_pl_r2_nnonly_500g.csv"
    if [[ "${SKIP_EXISTING}" == "1" && -s "${csvn}" ]]; then
      echo "[$(date '+%H:%M:%S')] Reusing ${csvn}"
    else
      echo "--- ${arm} pl_r2 Standalone NN-only 500g ---"
      ./build/benchmark_20row --play-mode=nnb --mode=l18 --agent=tbnn \
        --nn="${nn}" --gamma=0.975 --discount-mode=line \
        --games=500 --seed=30000000 --threads="${THREADS}" \
        --dump-games="${csvn}" \
        2>&1 | tee "${LOG_DIR}/${arm}_pl_r2_nnonly_500g.log"
    fi
  done

  python3 - "${LOG_DIR}" <<'PY'
import csv, math, os, sys
log_dir = sys.argv[1]
pairs = [
    ("1-ply 2000g m=0.05", "1ply_m005_2k.csv"),
    ("1-ply 2000g m=0.10", "1ply_m010_2k.csv"),
    ("1-ply 2000g m=0.15", "1ply_m015_2k.csv"),
    ("2-ply ALL 500g m=0.05", "2ply_m005_500g.csv"),
    ("NN-only 500g", "nnonly_500g.csv"),
]
def load(p):
    d = {}
    with open(p) as f:
        for r in csv.DictReader(f):
            d[int(r["game_idx"])] = (float(r["score"]), int(r["lines"]), int(r["tetris_lines"]), int(r["reached_goal"]))
    return d
print("\n==================== STAGE 2B PAIRED RW vs. LW SUMMARY (LW - RW) ====================")
for label, suf in pairs:
    rw_p = os.path.join(log_dir, f"rw_pl_r2_{suf}")
    lw_p = os.path.join(log_dir, f"lw_pl_r2_{suf}")
    if not (os.path.exists(rw_p) and os.path.exists(lw_p)):
        continue
    rw, lw = load(rw_p), load(lw_p)
    idxs = sorted(set(rw) & set(lw))
    n = len(idxs)
    if n == 0:
        continue
    diffs = [lw[i][0] - rw[i][0] for i in idxs]
    md = sum(diffs) / n
    se = math.sqrt(sum((x - md) ** 2 for x in diffs) / max(1, n - 1) / n)
    z = md / se if se > 0 else 0.0
    wins = sum(1 for x in diffs if x > 0)
    losses = sum(1 for x in diffs if x < 0)
    ties = n - wins - losses
    rw_m = sum(rw[i][0] for i in idxs) / n
    lw_m = sum(lw[i][0] for i in idxs) / n
    rw_g = 100.0 * sum(rw[i][3] for i in idxs) / n
    lw_g = 100.0 * sum(lw[i][3] for i in idxs) / n
    rw_t = 100.0 * sum(rw[i][2] for i in idxs) / max(1, sum(rw[i][1] for i in idxs))
    lw_t = 100.0 * sum(lw[i][2] for i in idxs) / max(1, sum(lw[i][1] for i in idxs))
    print(
        f"{label:24s} | RW={rw_m:9.1f} (Goal {rw_g:5.1f}%, TRT {rw_t:4.1f}%) "
        f"| LW={lw_m:9.1f} (Goal {lw_g:5.1f}%, TRT {lw_t:4.1f}%) "
        f"| LW-RW={md:+8.1f} +/- {se:6.1f} (z={z:+5.2f}, W/L/T={wins}/{losses}/{ties})"
    )
PY

  echo "[$(date '+%H:%M:%S')] Running Stage 2B Mirror-Evaluation Control (500g, 10Hz)"
  "${SCRATCH}/diag_well_mirror" \
    "${OUT_DIR}/rw_pl_r2.nnb.tb.bin" "${OUT_DIR}/rw_pl_r2_fv5.nn.bin" \
    "${OUT_DIR}/lw_pl_r2.nnb.tb.bin" "${OUT_DIR}/lw_pl_r2_fv5.nn.bin" \
    2>&1 | tee "${LOG_DIR}/stage2b_mirror_control.log"
}

t_start=$(date +%s)
if [[ "${START_ARM}" == "both" || "${START_ARM}" == "rw" ]]; then
  run_arm_stage2b "rw" "right" 60000000
fi
if [[ "${START_ARM}" == "both" || "${START_ARM}" == "lw" ]]; then
  run_arm_stage2b "lw" "left"  61000000
fi
if [[ "${START_ARM}" == "both" ]]; then
  run_pl2_shootout
fi
t_end=$(date +%s)
echo "================================================================"
echo "DONE Stage 2B (RW + LW g2 PPI + pl_r2 + cold fv5 + shootout + mirror) in $((t_end - t_start))s"
echo "================================================================"
