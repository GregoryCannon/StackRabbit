#!/usr/bin/env bash
# Exploratory Level 19 Stationary 3.64M Gamma Sweep (0.975 -> 0.9775 -> 0.980)
#
# Human-approved upward alpha = 1.0 bridging sweep per docs/gamma_transfer_guide.md Section 6,
# using --relabel-from on dig_teacher_l19_r3.bin so all three gamma points share the exact same
# 16k crisis boards, identical v3 256x64 recipe, identical base convergence loop (r1 -> c1 -> r2),
# identical margin rule (m = max(ceil(3*valMAE, 0.01), ceil(Messy_p95, 0.01))), and identical
# convergence tolerance (|E_final - E_prev| <= 0.06, ~0.5c).
#
# Resumable: every completed & gate-verified stage writes a .done marker and atomic .meta.json.
# Never overwrites production artifacts in experimental/das_tablebase/data/l19/.
# Self-enforces caffeinate -ims on macOS so idle sleep cannot stall overnight runs.

set -Eeuo pipefail

if [ -z "${IN_CAFFEINATE:-}" ] && command -v caffeinate >/dev/null 2>&1; then
  exec env IN_CAFFEINATE=1 caffeinate -ims bash "$0" "$@"
fi

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT_DIR"

THREADS="${THREADS:-10}"
OUT_DIR="experimental/das_tablebase/data/l19/gamma_sweep_3m64"
LOG_DIR="$OUT_DIR/logs"
mkdir -p "$OUT_DIR" "$LOG_DIR"

STATES="experimental/das_tablebase/data/l19/rt2_r2.states.bin"
SEED_TB_15M="experimental/das_tablebase/data/l19/rt2_15m_v3.tb.bin"
SEED_NN_15M="experimental/das_tablebase/data/l19/rt2_15m_v3_256_d10.nn.bin"
SRC_TEACHER="experimental/das_tablebase/data/l19/dig_teacher_l19_r3.bin"
DIG_SUITE="experimental/das_tablebase/data/l19/dig_suite_l19_500.dig.bin"

SOLVE_BIN="./build/solve_rt_20row"
TRAIN_BIN="./build/train_nn_20row"
RELABEL_BIN="./build/harvest_out_of_tb_teacher_20row"
DIG_BIN="./build/dig_benchmark_20row"
BENCH_BIN="./build/benchmark_20row"

CURRENT_LOG=""
on_error() {
  local exit_code="$?"
  local line_no="$1"
  echo "FATAL: sweep aborted at line $line_no (exit=$exit_code)" >&2
  if [ -n "$CURRENT_LOG" ] && [ -f "$CURRENT_LOG" ]; then
    echo "--- tail -n 20 $CURRENT_LOG ---" >&2
    tail -n 20 "$CURRENT_LOG" >&2 || true
  fi
  exit "$exit_code"
}
trap 'on_error $LINENO' ERR

for req in "$STATES" "$SEED_TB_15M" "$SEED_NN_15M" "$SRC_TEACHER" "$DIG_SUITE" \
           "$SOLVE_BIN" "$TRAIN_BIN" "$RELABEL_BIN" "$DIG_BIN" "$BENCH_BIN"; do
  if [ ! -e "$req" ]; then
    echo "FATAL: missing required input/binary: $req" >&2
    exit 1
  fi
done

log_msg() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

json_field() {
  python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d[sys.argv[2]])' "$1" "$2"
}

# Pre-solve sanity guard: E_bound - m must be <= expected E_target before launching solver.
check_presolve_payout() {
  local tag="$1"
  local payout="$2"
  local expected_e="$3"
  python3 - "$tag" "$payout" "$expected_e" <<'PY'
import sys
tag, payout, expected_e = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
if payout > expected_e:
    sys.stderr.write(
        f"PRE-SOLVE GATE FAIL ({tag}): E_bound - m ({payout:.4f}) > expected E_target ({expected_e:.4f})\n"
    )
    sys.exit(1)
PY
}

# Parse and gate a solve_rt_20row log; atomically writes JSON metadata to $2 even on gate fail.
# Args: <log_path> <meta_json> <min_steps> <min_E_or_none> <bound_payout_or_none>
gate_solve_log() {
  local log_path="$1"
  local meta_json="$2"
  local min_steps="$3"
  local min_e="$4"
  local bound_payout="$5"
  python3 - "$log_path" "$meta_json" "$min_steps" "$min_e" "$bound_payout" <<'PY'
import json, math, os, re, sys

log_path, meta_json, min_steps_s, min_e_s, bound_payout_s = sys.argv[1:6]
min_steps = float(min_steps_s)
min_e = None if min_e_s == "none" else float(min_e_s)
bound_payout = None if bound_payout_s == "none" else float(bound_payout_s)

text = open(log_path, "r", encoding="utf-8", errors="replace").read()

m_conv = re.search(r"Converged:\s*(\w+)\s*\|\s*outer=(\d+)\s+inner=(\d+)", text)
m_e = re.search(r"E\[V\(0,full\)\]:\s*([+-]?[0-9.]+)\s*\|\s*maxV:\s*([+-]?[0-9.]+)\s*\|\s*residual:\s*([0-9eE.+-]+)", text)
m_maxb = re.search(r"maxVBoard:\s*H=(\d+)\s+holes=(\d+)\s+.*?\(theoreticalMax=([0-9.]+)\)", text)
m_mc = re.search(r"RT Soft-MC\s*\(\d+\s+games\):\s*mean=([+-]?[0-9.]+)\s*\+/-\s*([0-9.]+)\s*\|\s*E\[V\(0,full\)\]=([+-]?[0-9.]+)\s*\|\s*z=([+-]?[0-9.]+)\s*\|\s*steps=([0-9.]+)", text)

if not (m_conv and m_e and m_maxb and m_mc):
    sys.stderr.write(f"GATE FAIL ({log_path}): missing expected summary lines in solver log\n")
    sys.exit(1)

converged = (m_conv.group(1) == "YES")
outer = int(m_conv.group(2))
inner = int(m_conv.group(3))
e_val = float(m_e.group(1))
max_v = float(m_e.group(2))
residual = float(m_e.group(3))
max_h = int(m_maxb.group(1))
holes = int(m_maxb.group(2))
theo_max = float(m_maxb.group(3))
mc_mean = float(m_mc.group(1))
mc_se = float(m_mc.group(2))
mc_z = float(m_mc.group(4))
mc_steps = float(m_mc.group(5))

meta = {
    "converged": converged,
    "outer": outer,
    "inner": inner,
    "E": e_val,
    "maxV": max_v,
    "residual": residual,
    "maxV_H": max_h,
    "maxV_holes": holes,
    "theoreticalMax": theo_max,
    "mc_mean": mc_mean,
    "mc_se": mc_se,
    "mc_z": mc_z,
    "mc_steps": mc_steps,
}
tmp_path = meta_json + ".tmp"
with open(tmp_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
os.replace(tmp_path, meta_json)

errors = []
if not converged:
    errors.append("Converged != YES")
if holes != 0:
    errors.append(f"maxVBoard has holes={holes} (expected 0)")
if not (max_v < theo_max):
    errors.append(f"maxV={max_v:.4f} >= theoreticalMax={theo_max:.4f} (spire)")
if abs(mc_z) > 3.5:
    errors.append(f"Soft-MC |z|={abs(mc_z):.2f} > 3.5")
if mc_steps < min_steps:
    errors.append(f"Soft-MC steps={mc_steps:.1f} < min_steps={min_steps:.1f} (exit collapse)")
if min_e is not None and e_val < min_e:
    errors.append(f"E={e_val:.5f} < required min_E={min_e:.5f} (unexpected drop / overshoot)")
if bound_payout is not None and bound_payout > e_val:
    errors.append(f"E_bound - m ({bound_payout:.4f}) > E_target ({e_val:.4f})")

if errors:
    sys.stderr.write(f"SOLVE GATE FAIL ({log_path}): " + "; ".join(errors) + "\n")
    sys.exit(1)

print(f"SOLVE GATE PASS: E={e_val:.5f} maxV={max_v:.4f} (H={max_h},0h < {theo_max:.3f}) z={mc_z:.2f} steps={mc_steps:.1f}")
PY
}

# Parse and gate a train_nn_20row log; atomically writes JSON metadata to $2.
# Scale-aware gates adapt cleanly from gamma=0.975 (E~6.35) to gamma=0.980 (E~7.8).
# Args: <log_path> <meta_json> <hard_p99_gate: 0|1>
# Exits 0 on pass, 10 on OOD-only failure (eligible for --danger-eps=0.50 retry), 1 on fatal error.
gate_nn_log() {
  local log_path="$1"
  local meta_json="$2"
  local hard_p99="$3"
  python3 - "$log_path" "$meta_json" "$hard_p99" <<'PY'
import json, math, os, re, sys

log_path, meta_json, hard_p99_s = sys.argv[1:4]
hard_p99 = (hard_p99_s == "1")
text = open(log_path, "r", encoding="utf-8", errors="replace").read()

m_val = re.search(r"Final val:\s*MAE=([0-9.]+)\s*\|\s*RMSE=([0-9.]+)\s*\|\s*top1=([0-9.]+)%\s*\|\s*regret=([0-9.]+)", text)
m_clean = re.search(r"Cal Clean \(0h,H<=8\)\s*\(n=\s*\d+\):\s*bias=([+-]?[0-9.]+)\s+MAE=([0-9.]+).*?p95=([+-]?[0-9.]+)\s+p99=([+-]?[0-9.]+)", text)
m_messy = re.search(r"Cal Messy \(h>0\|H>8\)\s*\(n=\s*\d+\):\s*bias=([+-]?[0-9.]+)\s+MAE=([0-9.]+).*?p95=([+-]?[0-9.]+)\s+p99=([+-]?[0-9.]+)", text)
m_ood = re.search(r"OOD probes \(E\[V_nn\]\):\s*empty=([+-]?[0-9.]+)\s+clean_H12=([+-]?[0-9.]+)\s+clean_H14=([+-]?[0-9.]+)\s+clean_H16=([+-]?[0-9.]+)", text)

if not (m_val and m_clean and m_messy and m_ood):
    sys.stderr.write(f"NN GATE FAIL ({log_path}): missing expected summary lines in train_nn log\n")
    sys.exit(1)

val_mae = float(m_val.group(1))
val_rmse = float(m_val.group(2))
top1 = float(m_val.group(3))
regret = float(m_val.group(4))
clean_mae = float(m_clean.group(2))
messy_mae = float(m_messy.group(2))
messy_p95 = float(m_messy.group(3))
messy_p99 = float(m_messy.group(4))
empty_v = float(m_ood.group(1))
h12 = float(m_ood.group(2))
h14 = float(m_ood.group(3))
h16 = float(m_ood.group(4))

def ceil_cent(x):
    return math.ceil(x * 100.0 - 1e-9) / 100.0

solver_margin = max(ceil_cent(3.0 * val_mae), ceil_cent(messy_p95))
max_mae = max(0.15, 0.024 * max(empty_v, 1.0))
max_p99 = max(1.25, 0.20 * max(empty_v, 1.0))
max_h16 = max(0.50, 0.08 * max(empty_v, 1.0))
ood_ok = (
    (empty_v > h12)
    and (h12 > h14)
    and ((h14 >= h16) or (h14 <= 0.0 and h16 <= 0.0))
    and (h16 <= max_h16)
)

meta = {
    "valMAE": val_mae,
    "valRMSE": val_rmse,
    "top1": top1,
    "regret": regret,
    "cleanMAE": clean_mae,
    "messyMAE": messy_mae,
    "messyP95": messy_p95,
    "messyP99": messy_p99,
    "empty": empty_v,
    "clean_H12": h12,
    "clean_H14": h14,
    "clean_H16": h16,
    "ood_ok": ood_ok,
    "solver_margin": round(solver_margin, 2),
}
tmp_path = meta_json + ".tmp"
with open(tmp_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
os.replace(tmp_path, meta_json)

if not (math.isfinite(val_mae) and empty_v > 1.0 and val_mae < max_mae):
    sys.stderr.write(f"NN GATE FAIL ({log_path}): valMAE={val_mae:.4f} >= {max_mae:.4f} (empty={empty_v:.4f})\n")
    sys.exit(1)
if messy_p99 > max_p99:
    if hard_p99:
        sys.stderr.write(f"NN GATE FAIL ({log_path}): messyP99={messy_p99:.4f} > {max_p99:.4f} (extreme tail)\n")
        sys.exit(1)
    else:
        sys.stderr.write(f"NN GATE WARN ({log_path}): non-boundary messyP99={messy_p99:.4f} > {max_p99:.4f}\n")
if not ood_ok:
    sys.stderr.write(f"NN OOD FAIL ({log_path}): empty={empty_v:.4f} H12={h12:.4f} H14={h14:.4f} H16={h16:.4f} (maxH16={max_h16:.3f})\n")
    sys.exit(10)

print(f"NN GATE PASS: valMAE={val_mae:.4f} cleanMAE={clean_mae:.4f} messyP95={messy_p95:+.4f} messyP99={messy_p99:+.4f} empty={empty_v:.4f} OOD=({empty_v:.2f}>{h12:.3f}>{h14:.3f}>={h16:.3f}) -> m={solver_margin:.2f}")
PY
}

# Args: tag gamma tol init_tb bound_nn margin out_tb min_steps min_e bound_payout expected_e
run_solve_stage() {
  local tag="$1"
  local gamma="$2"
  local tol="$3"
  local init_tb="$4"
  local bound_nn="$5"
  local margin="$6"
  local out_tb="$7"
  local min_steps="$8"
  local min_e="$9"
  local bound_payout="${10}"
  local expected_e="${11}"
  local log_path="$LOG_DIR/${tag}.log"
  local meta_json="$OUT_DIR/${tag}.meta.json"
  local done_flag="$OUT_DIR/${tag}.done"

  if [ -f "$done_flag" ] && [ -f "$out_tb" ] && [ -f "$meta_json" ]; then
    log_msg "SKIP $tag (already verified: E=$(json_field "$meta_json" E), steps=$(json_field "$meta_json" mc_steps))"
    return 0
  fi

  check_presolve_payout "$tag" "$bound_payout" "$expected_e"
  CURRENT_LOG="$log_path"
  log_msg "START $tag (gamma=$gamma, tol=$tol, m=$margin, payout=$bound_payout, init=$(basename "$init_tb"), bound=$(basename "$bound_nn"))"

  local solve_rc=0
  "$SOLVE_BIN" \
    --in="$STATES" \
    --init="$init_tb" \
    --out="$out_tb" \
    --das-buckets=2 --rt=18 --level=19 --rng=nes --gamma="$gamma" --discount-mode=line \
    --boundary-nn="$bound_nn" \
    --boundary-margin="$margin" \
    --tol="$tol" --dirty-tol-ratio=0.25 --exact-residual=0 --inner-stop-ratio=5e-4 \
    --policy-cache=disk --mc-games=4000 --threads="$THREADS" \
    > "$log_path" 2>&1 || solve_rc=$?

  # Persist .meta.json even if solve_rt_20row exited non-zero (e.g. exit 2/3 Soft-MC or non-convergence).
  local gate_rc=0
  gate_solve_log "$log_path" "$meta_json" "$min_steps" "$min_e" "$bound_payout" || gate_rc=$?
  if [ "$solve_rc" -ne 0 ] || [ "$gate_rc" -ne 0 ]; then
    echo "FATAL: $tag failed (solve_rc=$solve_rc, gate_rc=$gate_rc)" >&2
    return 1
  fi
  touch "$done_flag"
}

# Args: tag tb_path out_nn epochs lr min_lr seed guide_nn init_nn teacher_path teacher_frac hard_p99
run_train_stage() {
  local tag="$1"
  local tb_path="$2"
  local out_nn="$3"
  local epochs="$4"
  local lr="$5"
  local min_lr="$6"
  local seed="$7"
  local guide_nn="$8"
  local init_nn="$9"
  local teacher_path="${10}"
  local teacher_frac="${11}"
  local hard_p99="${12}"
  local log_path="$LOG_DIR/${tag}.log"
  local meta_json="$OUT_DIR/${tag}.meta.json"
  local done_flag="$OUT_DIR/${tag}.done"

  if [ -f "$done_flag" ] && [ -f "$out_nn" ] && [ -f "$meta_json" ]; then
    log_msg "SKIP $tag (already verified: valMAE=$(json_field "$meta_json" valMAE), m=$(json_field "$meta_json" solver_margin))"
    return 0
  fi

  local danger_eps=""
  for attempt in 1 2; do
    local -a cmd=(
      "$TRAIN_BIN"
      --tb="$tb_path"
      --out="$out_nn"
      --feature-version=3 --h1=256 --h2=64
      --games=50000 --max-decisions=1000000 --val-decisions=15000
      --epochs="$epochs" --lr="$lr" --min-lr="$min_lr"
      --val-weight=3.0 --child-val-weight=3.0 --rank-weight=1.5 --huber-delta=0.25
      --seed="$seed" --threads="$THREADS"
    )
    if [ "$guide_nn" != "none" ]; then
      cmd+=(--guide-nn="$guide_nn")
    fi
    if [ "$init_nn" != "none" ]; then
      cmd+=(--init-nn="$init_nn")
    fi
    if [ "$teacher_path" != "none" ]; then
      cmd+=(--out-of-tb-teacher="$teacher_path" --out-of-tb-frac="$teacher_frac" --out-of-tb-rank-source=bellman --out-of-tb-val-mod=12)
    fi
    if [ -n "$danger_eps" ]; then
      cmd+=(--danger-eps="$danger_eps")
    fi

    CURRENT_LOG="$log_path"
    log_msg "START $tag (attempt=$attempt, ep=$epochs, lr=$lr->$min_lr, frac=$teacher_frac, guide=$(basename "$guide_nn"), init=$(basename "$init_nn")${danger_eps:+, danger_eps=$danger_eps})"
    "${cmd[@]}" > "$log_path" 2>&1

    local rc=0
    gate_nn_log "$log_path" "$meta_json" "$hard_p99" || rc=$?
    if [ "$rc" -eq 0 ]; then
      touch "$done_flag"
      return 0
    elif [ "$rc" -eq 10 ] && [ "$attempt" -eq 1 ]; then
      log_msg "WARN $tag failed OOD monotonicity at default danger_eps; retrying once with --danger-eps=0.50"
      danger_eps="0.50"
      mv "$log_path" "${log_path%.log}_attempt1.log"
    else
      echo "FATAL: $tag failed NN gate (rc=$rc)" >&2
      return 1
    fi
  done
}

# Args: tag tb_path nn_path out_teacher tb_max_v prev_t3_mean_or_none max_t3_jump
run_relabel_stage() {
  local tag="$1"
  local tb_path="$2"
  local nn_path="$3"
  local out_teacher="$4"
  local tb_max_v="$5"
  local prev_t3_mean="$6"
  local max_t3_jump="$7"
  local log_path="$LOG_DIR/${tag}.log"
  local meta_json="$OUT_DIR/${tag}.meta.json"
  local done_flag="$OUT_DIR/${tag}.done"

  if [ -f "$done_flag" ] && [ -f "$out_teacher" ]; then
    log_msg "SKIP $tag (already relabeled)"
    return 0
  fi

  CURRENT_LOG="$log_path"
  log_msg "START $tag (tb=$(basename "$tb_path"), nn=$(basename "$nn_path"), allout_m=0.10)"
  "$RELABEL_BIN" \
    --tb="$tb_path" \
    --nn="$nn_path" \
    --relabel-from="$SRC_TEACHER" \
    --out="$out_teacher" \
    --out-margin=0.10 --allout-margin=0.10 --tier2-ply3-k2=3 --allout-ply3-beam=4x4 \
    --threads="$THREADS" \
    > "$log_path" 2>&1
  cat "$log_path"

  # Hard unmasked teacher sanity gate: catches OOD leaf spikes (> maxV + 0.25) and T3 drift.
  python3 - "$log_path" "$meta_json" "$tb_max_v" "$prev_t3_mean" "$max_t3_jump" <<'PY'
import json, os, re, sys
log_path, meta_json, tb_max_v_s, prev_t3_s, max_jump_s = sys.argv[1:6]
tb_max_v = float(tb_max_v_s)
prev_t3 = None if prev_t3_s == "none" else float(prev_t3_s)
max_jump = float(max_jump_s)
text = open(log_path, "r", encoding="utf-8", errors="replace").read()
m = re.search(
    r"labels:\s*T1_mean=([0-9.]+)\s*\|\s*T2_mean=([0-9.]+)\s*\|\s*T3_mean=([0-9.]+)\s*\|\s*maxVp=([0-9.]+)\s*\|\s*maxCont=([0-9.]+)",
    text,
)
if not m:
    sys.stderr.write(f"RELABEL GATE FAIL ({log_path}): missing labels summary line\n")
    sys.exit(1)
t1, t2, t3, max_vp, max_cont = map(float, m.groups())
meta = {"T1_mean": t1, "T2_mean": t2, "T3_mean": t3, "maxVp": max_vp, "maxCont": max_cont}
tmp = meta_json + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
os.replace(tmp, meta_json)

errors = []
max_allowed_cont = tb_max_v + 0.25
if max_cont > max_allowed_cont:
    errors.append(f"maxCont={max_cont:.3f} > maxV+0.25={max_allowed_cont:.3f} (unmasked OOD spike)")
if prev_t3 is not None and (t3 - prev_t3) > max_jump:
    errors.append(f"T3_mean jumped +{t3 - prev_t3:.3f} ({prev_t3:.3f} -> {t3:.3f} > +{max_jump:.3f} runaway)")
if errors:
    sys.stderr.write(f"RELABEL GATE FAIL ({log_path}): " + "; ".join(errors) + "\n")
    sys.exit(1)
print(f"RELABEL GATE PASS: T1={t1:.3f} T2={t2:.3f} T3={t3:.3f} maxCont={max_cont:.3f} <= {max_allowed_cont:.3f}")
PY
  touch "$done_flag"
}

run_dig_eval() {
  local tag="$1"
  local tb_path="$2"
  local nn_path="$3"
  local tb_e="$4"
  local log_path="$LOG_DIR/${tag}.log"
  local meta_json="$OUT_DIR/${tag}.meta.json"
  local done_flag="$OUT_DIR/${tag}.done"

  if [ -f "$done_flag" ] && [ -f "$log_path" ]; then
    log_msg "SKIP $tag"
    grep -E 'Recovered|RecoveryVal|---' "$log_path" || true
    return 0
  fi

  local thr
  thr="$(python3 -c 'import sys; print(f"{round(0.72 * float(sys.argv[1]), 1):.1f}")' "$tb_e")"
  CURRENT_LOG="$log_path"
  log_msg "START $tag (thr=$thr)"
  {
    echo "--- nn-only ---"
    "$DIG_BIN" --mode=eval --dig="$DIG_SUITE" --tb="$tb_path" --nn="$nn_path" \
      --nn-only --out-ply=1 --rollouts-per-state=4 --recovery-threshold="$thr" \
      --seed=50000000 --threads="$THREADS"
    echo "--- 2-ply (m=0.10) ---"
    "$DIG_BIN" --mode=eval --dig="$DIG_SUITE" --tb="$tb_path" --nn="$nn_path" \
      --out-margin=0.10 --out-ply=2 --rollouts-per-state=4 --recovery-threshold="$thr" \
      --seed=50000000 --threads="$THREADS"
  } > "$log_path" 2>&1
  grep -E 'Recovered|RecoveryVal|---' "$log_path" || true

  # Hard Dig Suite floor gate: catches poisoned/collapsed digout NNs before wasting a final solve.
  python3 - "$log_path" "$meta_json" <<'PY'
import json, os, re, sys
log_path, meta_json = sys.argv[1:3]
text = open(log_path, "r", encoding="utf-8", errors="replace").read()
recs = [float(x) for x in re.findall(r"Recovered\(V>=[0-9.]+\):\s*([0-9.]+)%", text)]
if len(recs) < 2:
    sys.stderr.write(f"DIG GATE FAIL ({log_path}): expected nn-only and 2-ply Recovered lines\n")
    sys.exit(1)
nn_only_rec, ply2_rec = recs[0], recs[1]
meta = {"nn_only_rec": nn_only_rec, "ply2_rec": ply2_rec}
tmp = meta_json + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
os.replace(tmp, meta_json)

errors = []
if nn_only_rec < 50.0:
    errors.append(f"nn-only recovery {nn_only_rec:.2f}% < 50.0%")
if ply2_rec < 68.0:
    errors.append(f"2-ply recovery {ply2_rec:.2f}% < 68.0%")
if errors:
    sys.stderr.write(f"DIG GATE FAIL ({log_path}): " + "; ".join(errors) + "\n")
    sys.exit(1)
print(f"DIG GATE PASS: nn-only={nn_only_rec:.2f}% (>=50%) | 2-ply={ply2_rec:.2f}% (>=68%)")
PY
  touch "$done_flag"
}

run_bench_arm() {
  local tag="$1"
  local gamma="$2"
  local tb_path="$3"
  local nn_path="$4"
  local out_margin="$5"
  local games="$6"
  local log_path="$LOG_DIR/${tag}.log"
  local csv_path="$OUT_DIR/${tag}.games.csv"
  local done_flag="$OUT_DIR/${tag}.done"

  if [ -f "$done_flag" ] && [ -f "$log_path" ]; then
    log_msg "SKIP $tag"
    grep -E 'BENCH|Score:|NormTetris:|Rates:|TB Stats:|Speed:' "$log_path" || true
    return 0
  fi

  CURRENT_LOG="$log_path"
  log_msg "START $tag (gamma=$gamma, m=$out_margin, games=$games)"
  "$BENCH_BIN" \
    --play-mode=nb --mode=l19 --agent=tbnn-precompute --rt=18 --das=1 \
    --gamma="$gamma" --discount-mode=line \
    --tb="$tb_path" --nn="$nn_path" \
    --out-margin="$out_margin" --out-ply=3 --out-ply3-mode=allout --out-topk=6 \
    --games="$games" --seed=30000000 --threads="$THREADS" \
    --dump-games="$csv_path" \
    > "$log_path" 2>&1
  grep -E 'BENCH|Score:|NormTetris:|Rates:|TB Stats:|Speed:' "$log_path" || true
  touch "$done_flag"
}

calc_payout() {
  python3 -c 'import sys; print(f"{float(sys.argv[1]) - float(sys.argv[2]):.4f}")' "$1" "$2"
}

# Margin-aware monotone E floor: e_prev - 0.02 - 0.8 * max(0.0, prev_payout - cur_payout).
# Prevents false-fails if Messy_p95 nudges m up between rounds while still catching real drops.
calc_min_e() {
  python3 -c 'import sys; e, pp, cp = map(float, sys.argv[1:4]); print(f"{e - 0.02 - 0.8 * max(0.0, pp - cp):.5f}")' "$1" "$2" "$3"
}

calc_min_steps() {
  python3 -c 'import sys; print(f"{max(35.0, 0.60 * float(sys.argv[1])):.1f}")' "$1"
}

# Run one complete gamma point with identical pipeline depth & gates across all 3 gammas:
#   - Base convergence: r1 (@2e-4) -> c1 -> r2 (@2e-4) [-> c2 -> r3 (@2e-4) if |E_r2 - E_r1| > 0.15]
#   - 2-pass --relabel-from teacher + polish: T1 -> dig1_d25 -> T2 -> pol_d05 (+ Dig eval)
#   - Final matched solve (@1e-5) with hard |E_final - E_prev| <= 0.06 gate (up to 3 extra matched rounds)
#   - Final matched d10 runtime & bridge NN (reusing t2 / t_ext per Strategy §3 Step 8 since |dE| <= 0.06)
#   - Dig Suite eval + immediate paired benchmark (m=0.10, seed=30000000, --dump-games CSV)
#
# Args: prefix gamma seed_base init_tb bridge_nn bridge_margin bridge_nn_empty prev_tb_e prev_steps is_upward_bridge bench_games
run_gamma_point() {
  local pfx="$1"
  local gamma="$2"
  local sb="$3"
  local init_tb="$4"
  local bridge_nn="$5"
  local bridge_m="$6"
  local bridge_nn_empty="$7"
  local prev_tb_e="$8"
  local prev_steps="$9"
  local is_upward="${10}"
  local bench_games="${11}"

  log_msg "========================================================================"
  log_msg "GAMMA POINT $pfx (gamma=$gamma, is_upward=$is_upward, bridge_m=$bridge_m)"
  log_msg "========================================================================"

  local bridge_payout
  bridge_payout="$(calc_payout "$bridge_nn_empty" "$bridge_m")"
  local r1_min_e="none"
  local r1_expected_e="$prev_tb_e"
  local r1_min_steps="35.0"
  if [ "$is_upward" = "1" ]; then
    r1_min_e="$prev_tb_e"
    r1_min_steps="$(calc_min_steps "$prev_steps")"
  fi

  local tb_r1="$OUT_DIR/${pfx}_r1.tb.bin"
  run_solve_stage "${pfx}_r1" "$gamma" "2e-4" "$init_tb" "$bridge_nn" "$bridge_m" "$tb_r1" "$r1_min_steps" "$r1_min_e" "$bridge_payout" "$r1_expected_e"
  local e_r1 steps_r1
  e_r1="$(json_field "$OUT_DIR/${pfx}_r1.meta.json" E)"
  steps_r1="$(json_field "$OUT_DIR/${pfx}_r1.meta.json" mc_steps)"

  # Bridge distillation: cold v3 256x64, omit --guide-nn to avoid any cross-gamma/cross-scale guide bias.
  local nn_c1="$OUT_DIR/${pfx}_c1.nn.bin"
  run_train_stage "${pfx}_c1" "$tb_r1" "$nn_c1" 45 2e-3 5e-5 "$((sb + 0))" "none" "none" "none" "0" "1"
  local m_c1 e_c1 payout_c1
  m_c1="$(json_field "$OUT_DIR/${pfx}_c1.meta.json" solver_margin)"
  e_c1="$(json_field "$OUT_DIR/${pfx}_c1.meta.json" empty)"
  payout_c1="$(calc_payout "$e_c1" "$m_c1")"

  # Identical matched base solve r2 across ALL three gamma points for strict bracket symmetry.
  local tb_r2="$OUT_DIR/${pfx}_r2.tb.bin"
  local r2_min_e r2_min_steps
  r2_min_e="$(calc_min_e "$e_r1" "$bridge_payout" "$payout_c1")"
  r2_min_steps="$(calc_min_steps "$steps_r1")"
  run_solve_stage "${pfx}_r2" "$gamma" "2e-4" "$tb_r1" "$nn_c1" "$m_c1" "$tb_r2" "$r2_min_steps" "$r2_min_e" "$payout_c1" "$e_r1"
  local e_r2 steps_r2
  e_r2="$(json_field "$OUT_DIR/${pfx}_r2.meta.json" E)"
  steps_r2="$(json_field "$OUT_DIR/${pfx}_r2.meta.json" mc_steps)"

  local base_tb="$tb_r2"
  local base_nn="$nn_c1"
  local e_base="$e_r2"
  local maxv_base
  maxv_base="$(json_field "$OUT_DIR/${pfx}_r2.meta.json" maxV)"
  local steps_base="$steps_r2"
  local payout_base="$payout_c1"

  local need_r3
  need_r3="$(python3 -c 'import sys; print(1 if abs(float(sys.argv[2]) - float(sys.argv[1])) > 0.15 else 0)' "$e_r1" "$e_r2")"
  if [ "$need_r3" = "1" ]; then
    log_msg "$pfx: |E_r2 - E_r1| > 0.15 ($e_r1 -> $e_r2); running extra clean round c2 -> r3"
    local nn_c2="$OUT_DIR/${pfx}_c2.nn.bin"
    run_train_stage "${pfx}_c2" "$tb_r2" "$nn_c2" 45 2e-3 5e-5 "$((sb + 50000))" "$nn_c1" "none" "none" "0" "1"
    local m_c2 e_c2 payout_c2
    m_c2="$(json_field "$OUT_DIR/${pfx}_c2.meta.json" solver_margin)"
    e_c2="$(json_field "$OUT_DIR/${pfx}_c2.meta.json" empty)"
    payout_c2="$(calc_payout "$e_c2" "$m_c2")"
    local tb_r3="$OUT_DIR/${pfx}_r3.tb.bin"
    local r3_min_e r3_min_steps
    r3_min_e="$(calc_min_e "$e_r2" "$payout_c1" "$payout_c2")"
    r3_min_steps="$(calc_min_steps "$steps_r2")"
    run_solve_stage "${pfx}_r3" "$gamma" "2e-4" "$tb_r2" "$nn_c2" "$m_c2" "$tb_r3" "$r3_min_steps" "$r3_min_e" "$payout_c2" "$e_r2"
    base_tb="$tb_r3"
    base_nn="$nn_c2"
    e_base="$(json_field "$OUT_DIR/${pfx}_r3.meta.json" E)"
    maxv_base="$(json_field "$OUT_DIR/${pfx}_r3.meta.json" maxV)"
    steps_base="$(json_field "$OUT_DIR/${pfx}_r3.meta.json" mc_steps)"
    payout_base="$payout_c2"
  fi

  # Identical 2-pass --relabel-from teacher + calibration polish at every gamma point.
  # Use verified teachered bridge_nn as T1 leaf evaluator (zero OOD spire hallucinations)
  # rather than blind clean-only c1, then native dig1_d25 for T2.
  local t1="$OUT_DIR/${pfx}_t1.srdigt02.bin"
  run_relabel_stage "${pfx}_relabel_t1" "$base_tb" "$bridge_nn" "$t1" "$maxv_base" "none" "0.20"
  local t1_t3="none"
  if [ -f "$OUT_DIR/${pfx}_relabel_t1.meta.json" ]; then
    t1_t3="$(json_field "$OUT_DIR/${pfx}_relabel_t1.meta.json" T3_mean)"
  fi

  local nn_dig1="$OUT_DIR/${pfx}_dig1_d25.nn.bin"
  run_train_stage "${pfx}_dig1_d25" "$base_tb" "$nn_dig1" 40 2e-3 1e-4 "$((sb + 100000))" "$base_nn" "none" "$t1" "0.25" "0"

  # Allow cross-gamma scale shift + d10->d25 shift on T1->T2 when bridging upward.
  local t2_max_jump="0.25"
  if [ "$is_upward" = "1" ]; then
    t2_max_jump="$(python3 -c 'import sys; print(f"{0.25 + 0.60 * max(0.0, float(sys.argv[1]) - float(sys.argv[2])):.3f}")' "$e_base" "$prev_tb_e")"
  fi
  local t2="$OUT_DIR/${pfx}_t2.srdigt02.bin"
  run_relabel_stage "${pfx}_relabel_t2" "$base_tb" "$nn_dig1" "$t2" "$maxv_base" "$t1_t3" "$t2_max_jump"
  local t2_t3="none"
  if [ -f "$OUT_DIR/${pfx}_relabel_t2.meta.json" ]; then
    t2_t3="$(json_field "$OUT_DIR/${pfx}_relabel_t2.meta.json" T3_mean)"
  fi

  local nn_pol="$OUT_DIR/${pfx}_pol_d05.nn.bin"
  run_train_stage "${pfx}_pol_d05" "$base_tb" "$nn_pol" 30 3.5e-4 1.5e-5 "$((sb + 200000))" "$nn_dig1" "$nn_dig1" "$t2" "0.05" "1"
  run_dig_eval "${pfx}_dig_pol" "$base_tb" "$nn_pol" "$e_base"

  # Final matched re-solve (@1e-5) with hard |E_cur - E_prev| <= 0.06 convergence gate.
  local m_pol e_pol payout_pol
  m_pol="$(json_field "$OUT_DIR/${pfx}_pol_d05.meta.json" solver_margin)"
  e_pol="$(json_field "$OUT_DIR/${pfx}_pol_d05.meta.json" empty)"
  payout_pol="$(calc_payout "$e_pol" "$m_pol")"

  local tb_final="$OUT_DIR/${pfx}_final.tb.bin"
  local final_min_e final_min_steps
  final_min_e="$(calc_min_e "$e_base" "$payout_base" "$payout_pol")"
  final_min_steps="$(calc_min_steps "$steps_base")"
  run_solve_stage "${pfx}_final" "$gamma" "1e-5" "$base_tb" "$nn_pol" "$m_pol" "$tb_final" "$final_min_steps" "$final_min_e" "$payout_pol" "$e_base"
  local e_final maxv_final steps_final
  e_final="$(json_field "$OUT_DIR/${pfx}_final.meta.json" E)"
  maxv_final="$(json_field "$OUT_DIR/${pfx}_final.meta.json" maxV)"
  steps_final="$(json_field "$OUT_DIR/${pfx}_final.meta.json" mc_steps)"

  local active_tb="$tb_final"
  local active_pol="$nn_pol"
  local active_teacher="$t2"
  local active_t3="$t2_t3"
  local active_e="$e_final"
  local active_maxv="$maxv_final"
  local active_steps="$steps_final"
  local active_payout="$payout_pol"
  local prev_e="$e_base"

  local converged_e
  converged_e="$(python3 -c 'import sys; d=abs(float(sys.argv[2])-float(sys.argv[1])); print(f"{d:.5f} {1 if d <= 0.06 else 0}")' "$prev_e" "$active_e")"
  local delta_e="${converged_e% *}"
  local is_conv="${converged_e#* }"
  log_msg "$pfx: E_base=$prev_e -> E_final=$active_e (|dE|=$delta_e, tol=0.06)"

  local extra_idx=1
  while [ "$is_conv" != "1" ] && [ "$extra_idx" -le 3 ]; do
    log_msg "$pfx: |dE|=$delta_e > 0.06; running extra matched round $extra_idx/3 to close lag <= 0.06"
    local t_ext="$OUT_DIR/${pfx}_t_extra${extra_idx}.srdigt02.bin"
    run_relabel_stage "${pfx}_relabel_extra${extra_idx}" "$active_tb" "$active_pol" "$t_ext" "$active_maxv" "$active_t3" "0.20"
    if [ -f "$OUT_DIR/${pfx}_relabel_extra${extra_idx}.meta.json" ]; then
      active_t3="$(json_field "$OUT_DIR/${pfx}_relabel_extra${extra_idx}.meta.json" T3_mean)"
    fi

    local nn_pol_ext="$OUT_DIR/${pfx}_pol_extra${extra_idx}_d05.nn.bin"
    local ext_seed="$((sb + 300000 + extra_idx * 100000))"
    run_train_stage "${pfx}_pol_extra${extra_idx}_d05" "$active_tb" "$nn_pol_ext" 25 3.0e-4 1.5e-5 "$ext_seed" "$active_pol" "$active_pol" "$t_ext" "0.05" "1"
    run_dig_eval "${pfx}_dig_pol_extra${extra_idx}" "$active_tb" "$nn_pol_ext" "$active_e"

    local m_ext e_ext_nn payout_ext
    m_ext="$(json_field "$OUT_DIR/${pfx}_pol_extra${extra_idx}_d05.meta.json" solver_margin)"
    e_ext_nn="$(json_field "$OUT_DIR/${pfx}_pol_extra${extra_idx}_d05.meta.json" empty)"
    payout_ext="$(calc_payout "$e_ext_nn" "$m_ext")"

    local tb_next="$OUT_DIR/${pfx}_final$((extra_idx + 1)).tb.bin"
    local next_min_e next_min_steps
    next_min_e="$(calc_min_e "$active_e" "$active_payout" "$payout_ext")"
    next_min_steps="$(calc_min_steps "$active_steps")"
    run_solve_stage "${pfx}_final$((extra_idx + 1))" "$gamma" "1e-5" "$active_tb" "$nn_pol_ext" "$m_ext" "$tb_next" "$next_min_steps" "$next_min_e" "$payout_ext" "$active_e"

    prev_e="$active_e"
    active_tb="$tb_next"
    active_pol="$nn_pol_ext"
    active_teacher="$t_ext"
    active_e="$(json_field "$OUT_DIR/${pfx}_final$((extra_idx + 1)).meta.json" E)"
    active_maxv="$(json_field "$OUT_DIR/${pfx}_final$((extra_idx + 1)).meta.json" maxV)"
    active_steps="$(json_field "$OUT_DIR/${pfx}_final$((extra_idx + 1)).meta.json" mc_steps)"
    active_payout="$payout_ext"

    converged_e="$(python3 -c 'import sys; d=abs(float(sys.argv[2])-float(sys.argv[1])); print(f"{d:.5f} {1 if d <= 0.06 else 0}")' "$prev_e" "$active_e")"
    delta_e="${converged_e% *}"
    is_conv="${converged_e#* }"
    log_msg "$pfx: extra round $extra_idx: E=$prev_e -> $active_e (|dE|=$delta_e, tol=0.06)"
    extra_idx=$((extra_idx + 1))
  done

  if [ "$is_conv" != "1" ]; then
    echo "FATAL: $pfx failed convergence gate after 3 extra rounds (|dE|=$delta_e > 0.06; all intermediate outputs persisted)" >&2
    return 1
  fi

  # Final matched d10 runtime & bridge NN aligned to active_tb.
  # Reuses active_teacher (|dE| <= 0.06 <= 0.10) per universal_tb_training_strategy.md §3 Step 8.
  local nn_d10="$OUT_DIR/${pfx}_final_d10.nn.bin"
  run_train_stage "${pfx}_final_d10" "$active_tb" "$nn_d10" 20 3.0e-4 1.5e-5 "$((sb + 300000))" "$active_pol" "$active_pol" "$active_teacher" "0.10" "1"
  run_dig_eval "${pfx}_dig_final" "$active_tb" "$nn_d10" "$active_e"

  # Record canonical final artifact paths atomically for downstream bridge & summary.
  python3 - "$OUT_DIR/${pfx}_champion.json" "$gamma" "$active_tb" "$nn_d10" "$active_e" "$active_steps" "$delta_e" "$OUT_DIR/${pfx}_final_d10.meta.json" <<'PY'
import json, os, sys
out_path, gamma, tb, nn, e_val, steps, delta_e, nn_meta = sys.argv[1:9]
nm = json.load(open(nn_meta))
data = {
    "gamma": float(gamma),
    "tb": tb,
    "nn": nn,
    "E": float(e_val),
    "steps": float(steps),
    "final_delta_E": float(delta_e),
    "nn_empty": nm["empty"],
    "nn_valMAE": nm["valMAE"],
    "nn_messyP95": nm["messyP95"],
    "nn_solver_margin": nm["solver_margin"],
}
tmp_path = out_path + ".tmp"
with open(tmp_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
os.replace(tmp_path, out_path)
PY

  # Benchmark this gamma point immediately per gamma_transfer_guide.md §6.3 Step 5.
  local bench_tag="bench_${pfx}_m10_$((bench_games / 1000))k"
  run_bench_arm "$bench_tag" "$gamma" "$active_tb" "$nn_d10" "0.10" "$bench_games"
}

# ==============================================================================
# Stage 1: gamma = 0.975 (3.64M Anchor)
# Seeded from same-gamma (NB, L19, 0.975) 15M TB/NN with widened m=0.60 so
# E_bound - m = 6.6736 - 0.60 = 6.0736 << E_target(3.64M ~6.35), accounting for
# both the ~0.30 15M->3.64M offset and 15M Messy_p95 (+0.29), then converged
# identically to g9775 and g980 (r1 -> c1 -> r2 -> T1/dig1/T2/pol -> final -> d10).
# ==============================================================================
run_gamma_point "g975" "0.975" 71000000 "$SEED_TB_15M" "$SEED_NN_15M" "0.60" "6.6736" "6.3500" "57.0" "0" 2000

# ==============================================================================
# Stage 2: gamma = 0.9775 (Approved upward alpha = 1.0 bridge from 0.975)
# ==============================================================================
G975_TB="$(json_field "$OUT_DIR/g975_champion.json" tb)"
G975_NN="$(json_field "$OUT_DIR/g975_champion.json" nn)"
G975_M="$(json_field "$OUT_DIR/g975_champion.json" nn_solver_margin)"
G975_NN_E="$(json_field "$OUT_DIR/g975_champion.json" nn_empty)"
G975_TB_E="$(json_field "$OUT_DIR/g975_champion.json" E)"
G975_STEPS="$(json_field "$OUT_DIR/g975_champion.json" steps)"
run_gamma_point "g9775" "0.9775" 72000000 "$G975_TB" "$G975_NN" "$G975_M" "$G975_NN_E" "$G975_TB_E" "$G975_STEPS" "1" 1000

# ==============================================================================
# Stage 3: gamma = 0.980 (Approved upward alpha = 1.0 bridge from 0.9775)
# ==============================================================================
G9775_TB="$(json_field "$OUT_DIR/g9775_champion.json" tb)"
G9775_NN="$(json_field "$OUT_DIR/g9775_champion.json" nn)"
G9775_M="$(json_field "$OUT_DIR/g9775_champion.json" nn_solver_margin)"
G9775_NN_E="$(json_field "$OUT_DIR/g9775_champion.json" nn_empty)"
G9775_TB_E="$(json_field "$OUT_DIR/g9775_champion.json" E)"
G9775_STEPS="$(json_field "$OUT_DIR/g9775_champion.json" steps)"
run_gamma_point "g980" "0.980" 73000000 "$G9775_TB" "$G9775_NN" "$G9775_M" "$G9775_NN_E" "$G9775_TB_E" "$G9775_STEPS" "1" 1000

# ==============================================================================
# Final Summary Report
# ==============================================================================
log_msg "========================================================================"
log_msg "ALL STAGES COMPLETE — 3.64M L19 GAMMA SWEEP SUMMARY"
log_msg "========================================================================"
python3 - "$OUT_DIR" "$LOG_DIR" <<'PY'
import json, math, os, re, sys
out_dir, log_dir = sys.argv[1:3]
rows = []
for pfx in ("g975", "g9775", "g980"):
    c = json.load(open(os.path.join(out_dir, f"{pfx}_champion.json")))
    blog_path = os.path.join(log_dir, f"bench_{pfx}_m10_2k.log")
    if not os.path.exists(blog_path):
        blog_path = os.path.join(log_dir, f"bench_{pfx}_m10_1k.log")
    blog = open(blog_path, encoding="utf-8", errors="replace").read()
    m_sc = re.search(r"Score:\s*(.+)", blog)
    m_rt = re.search(r"Rates:\s*(.+)", blog)
    m_tb = re.search(r"TB Stats:\s*(.+)", blog)
    rows.append((pfx, c, m_sc.group(0) if m_sc else "n/a", m_rt.group(1) if m_rt else "n/a", m_tb.group(1) if m_tb else "n/a"))

prev = None
for pfx, c, sc, rt, tb in rows:
    beta_s = "-"
    if prev is not None:
        g0, e0 = prev
        g1, e1 = c["gamma"], c["E"]
        beta = math.log(e1 / e0) / math.log((1.0 - g0) / (1.0 - g1))
        beta_s = f"{beta:.3f}"
    print(f"{pfx:5s} gamma={c['gamma']:.4f} E={c['E']:.5f} (|dE|={c['final_delta_E']:.4f}, beta={beta_s}) steps={c['steps']:.1f} MAE={c['nn_valMAE']:.4f} p95={c['nn_messyP95']:+.4f} m={c['nn_solver_margin']:.2f}")
    print(f"      {sc} | {rt} | {tb}")
    prev = (c["gamma"], c["E"])
PY
