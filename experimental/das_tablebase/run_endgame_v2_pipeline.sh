#!/usr/bin/env bash
# run_endgame_v2_pipeline.sh — Resumable, gate-asserted CCX43 runbook for Endgame TB v2
# (Next-Box Level 19-29 finite-horizon L=200..229, term=230, K=2, 18f RT, SRNNF002 K=3 ensemble).
#
# Implements Section 9 of docs/plans/completed_2026-12-07_endgame_tb_investigation_plan.md with Section 0 pre-flight invariants.
# Intended to run inside a remote tmux session on CCX43 (16T, 61 GB RAM, 338 GB NVMe) after
# binaries are built via `./experimental/das_tablebase/remote_tb.sh build`.
# Note: keep optional Phase E9 baseline TBs (OLD_210_TB, STEP53F_TB, STAT_L18_TB) off the VM
# during Phases E5-E8 (upload before Phase E9) so 338 GB NVMe retains full 6-slice headroom.
#
# Usage:
#   ./experimental/das_tablebase/run_endgame_v2_pipeline.sh [--dry-run] <phase>
#   Phases: e5 | e6 | e7 | e8 | e9 | all  (legacy aliases r1..r5 also accepted)
#
# Environment overrides:
#   DATA_DIR              Default: experimental/das_tablebase/data (matches remote_tb.sh layout)
#   FH_DIR                Default: $DATA_DIR/fh
#   LOG_DIR               Default: $FH_DIR/logs_eg200_v2
#   BUILD_DIR             Default: build
#   THREADS               Default: auto (nproc / sysctl hw.ncpu)
#   R1_DANGER_EPS         Default: 0.35 (set 0.50 if R1 OOD gate fails)
#   TEACHER_DANGER_EPS    Default: 0.35 (set 0.50 if any cold teacher NN fails 3-line OOD)
#   R2_BOUNDARY_MARGIN    Default: 0.00 (SRNNF002 36k-pt units; <= 0.04 if probe shows +bias)
#   R3_BOUNDARY_MARGIN    Default: 0.00
#   R4_BOUNDARY_MARGIN    Default: 0.00
#   FINAL_BOUNDARY_MARGIN Default: 0.00
#   MIN_SOFTMC_STEPS           Default: 45.0 (Section 0 in-TB run-length collapse floor)
#   MAX_PARTA_P99_OVER         Default: 40000.0 (Part A per-slice .graph.bin p99 tail cap in game pts)
#   SKIP_R3_SOLVE              Default: 1 (skip redundant unrefreshed TB_R3 solve; set 0 to run it)
#   ALLOW_UNCONVERGED_R3       Default: 0 (set 1 to proceed past |E3-E2|/E3 > 1.0% when SKIP_R3_SOLVE=0)
#   REQUIRE_E7_REVIEW          Default: 1 (halt before Phase E7 state refresh until APPROVE_E7=1 or SKIP_STATE_REFRESH=1)
#   APPROVE_E7                 Default: 0 (set 1 to approve running Phase E7 15M state refresh)
#   SKIP_STATE_REFRESH         Default: 0 (set 1 to skip Phase E7 and reuse STATES_R2 + GRAPH_CLIMB in Phase E8)
#   REQUIRE_FINAL_SOLVE_REVIEW Default: 1 (halt before optional final solve until FORCE/SKIP_FINAL_SOLVE=1)
#   FORCE_FINAL_SOLVE          Default: 0 (set 1 to run extra final solve on r4_nn_{a,b,c})
#   SKIP_FINAL_SOLVE           Default: 0 (set 1 to promote TB_R4 directly without extra final solve)
#   R5_BEST_FH_MARGIN          Default: 0.030 (override after reviewing R5 margin sweep)
#   R5_BEST_FH_MIN_LINE        Default: 200 (override after reviewing R5 switch-line sweep)
#   SKIP_CLEANUP               Default: 0 (set 1 only on >= 400 GiB free disks)

set -euo pipefail

DRY_RUN=0
PHASE=""
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      awk 'NR>=2 && /^#/ { sub(/^# ?/, ""); print; next } NR>=2 { exit }' "$0"
      exit 0
      ;;
    e5|e6|e7|e8|e9|r1|r2|r3|r4|r5|all)
      if [[ -n "$PHASE" ]]; then
        echo "Error: multiple phases specified ('$PHASE' and '$arg')" >&2
        exit 1
      fi
      case "$arg" in
        r1) PHASE="e5" ;;
        r2) PHASE="e6" ;;
        r3) PHASE="e7" ;;
        r4) PHASE="e8" ;;
        r5) PHASE="e9" ;;
        *)  PHASE="$arg" ;;
      esac
      ;;
    *)
      echo "Error: unknown argument '$arg' (use --help)" >&2
      exit 1
      ;;
  esac
done

if [[ -z "$PHASE" ]]; then
  echo "Error: phase required (e5 | e6 | e7 | e8 | e9 | all)" >&2
  exit 1
fi

DATA_DIR="${DATA_DIR:-experimental/das_tablebase/data}"
FH_DIR="${FH_DIR:-${DATA_DIR}/fh}"
LOG_DIR="${LOG_DIR:-${FH_DIR}/logs_eg200_v2}"
STAMP_DIR="${LOG_DIR}/stamps"
BUILD_DIR="${BUILD_DIR:-build}"
THREADS="${THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 16)}"

R1_DANGER_EPS="${R1_DANGER_EPS:-0.35}"
TEACHER_DANGER_EPS="${TEACHER_DANGER_EPS:-0.35}"
R2_BOUNDARY_MARGIN="${R2_BOUNDARY_MARGIN:-0.00}"
R3_BOUNDARY_MARGIN="${R3_BOUNDARY_MARGIN:-0.00}"
R4_BOUNDARY_MARGIN="${R4_BOUNDARY_MARGIN:-0.00}"
FINAL_BOUNDARY_MARGIN="${FINAL_BOUNDARY_MARGIN:-0.00}"
MIN_SOFTMC_STEPS="${MIN_SOFTMC_STEPS:-45.0}"
MAX_PARTA_P99_OVER="${MAX_PARTA_P99_OVER:-40000.0}"
SKIP_R3_SOLVE="${SKIP_R3_SOLVE:-1}"
ALLOW_UNCONVERGED_R3="${ALLOW_UNCONVERGED_R3:-0}"
REQUIRE_E7_REVIEW="${REQUIRE_E7_REVIEW:-1}"
APPROVE_E7="${APPROVE_E7:-0}"
SKIP_STATE_REFRESH="${SKIP_STATE_REFRESH:-0}"
REQUIRE_FINAL_SOLVE_REVIEW="${REQUIRE_FINAL_SOLVE_REVIEW:-1}"
FORCE_FINAL_SOLVE="${FORCE_FINAL_SOLVE:-0}"
SKIP_FINAL_SOLVE="${SKIP_FINAL_SOLVE:-0}"
R5_BEST_FH_MARGIN="${R5_BEST_FH_MARGIN:-0.030}"
R5_BEST_FH_MIN_LINE="${R5_BEST_FH_MIN_LINE:-200}"
SKIP_CLEANUP="${SKIP_CLEANUP:-0}"

resolve_default_path() {
  local primary="$1"
  local legacy="$2"
  if [[ ! -f "$primary" && -f "$legacy" ]]; then
    printf '%s\n' "$legacy"
  else
    printf '%s\n' "$primary"
  fi
}

# Fixed stationary Level 19/18 inputs matching canonical `remote_tb.sh` paths (with automatic
# fallback to pre-rename filenames on already-provisioned VMs so existing `.done` stamps match).
# Stationary L19 is used ONLY for --prefix-tb/--prefix-nn warm-up and E9 evaluation — NEVER as
# solver --boundary-nn, --init-nn, or --guide-nn.
STAT_L19_TB="${STAT_L19_TB:-$(resolve_default_path "${DATA_DIR}/l19/nov26_19stat_nb_g975_15m.tb.bin" "${DATA_DIR}/l19/rt2_15m.tb.bin")}"
STAT_L19_NN="${STAT_L19_NN:-$(resolve_default_path "${DATA_DIR}/l19/dec4_19stat_nb_dig_r3_d05.nn.bin" "${DATA_DIR}/l19/l19_dig_r3_v3_256_d05.nn.bin")}"
STAT_L18_TB="${STAT_L18_TB:-$(resolve_default_path "${DATA_DIR}/l18/dec3_18stat_nb_g975_15m.tb.bin" "${DATA_DIR}/l18/l18_rt2_15m_v3.tb.bin")}"
STAT_L18_NN="${STAT_L18_NN:-$(resolve_default_path "${DATA_DIR}/l18/dec3_18stat_nb_g975_15m_d10.nn.bin" "${DATA_DIR}/l18/l18_rt2_15m_v3_256_d10.nn.bin")}"

# Starting 15M state set and produced FH artifacts under $FH_DIR.
STATES_R2="${STATES_R2:-$(resolve_default_path "${FH_DIR}/dec5_19fh_nb_endgame200_229_15m_r2.states.bin" "${FH_DIR}/eg200_15m_r2.states.bin")}"
STATES_CLEAN="${FH_DIR}/eg200_15m_clean.states.bin"

GRAPH_CLIMB="${FH_DIR}/eg200_geom_climb.srfhgr02.bin"
GRAPH_CLEAN="${FH_DIR}/eg200_geom_clean.srfhgr02.bin"

TB_R1="${FH_DIR}/fh_l19_eg200_r1.tbs.bin"
TB_R2="${FH_DIR}/fh_l19_eg200_v2_r2.tbs.bin"
TB_R3="${FH_DIR}/fh_l19_eg200_v2_r3.tbs.bin"
TB_R4="${FH_DIR}/fh_l19_eg200_v2_r4.tbs.bin"
TB_FINAL="${FH_DIR}/fh_l19_eg200_v2_final.tbs.bin"
NN_FINAL_RUNTIME="${FH_DIR}/fh_l19_eg200_v2_final_256.nn.bin"

# Optional baseline comparison TBs for Phase E9 cross-swap (canonical repo names with pre-rename fallback).
OLD_210_TB="${OLD_210_TB:-$(resolve_default_path "${FH_DIR}/dec2_19fh_nb_endgame210_229_15m_r3.tbs.bin" "${FH_DIR}/fh_l19_eg_15m_r3.tbs.bin")}"
OLD_210_NN="${OLD_210_NN:-$(resolve_default_path "${FH_DIR}/dec5_19fh_nb_endgame210_229_15m_r3_polish.nn.bin" "${FH_DIR}/fh_l19_eg_r3_polish_v3_256.nn.bin")}"
STEP53F_TB="${STEP53F_TB:-$(resolve_default_path "${FH_DIR}/dec5_19fh_nb_endgame200_229_15m_final.tbs.bin" "${FH_DIR}/fh_l19_eg200_final.tbs.bin")}"
STEP53F_NN="${STEP53F_NN:-$(resolve_default_path "${FH_DIR}/dec5_19fh_nb_endgame200_229_15m_final.nn.bin" "${FH_DIR}/fh_l19_eg200_final_v3_256.nn.bin")}"

# Binaries.
BIN_GEN="${BUILD_DIR}/generate_20row"
BIN_SOLVE="${BUILD_DIR}/solve_fh_20row"
BIN_TRAIN="${BUILD_DIR}/train_nn_20row"
BIN_HARVEST="${BUILD_DIR}/harvest_out_of_tb_teacher_20row"
BIN_PROBE="${BUILD_DIR}/probe_fh_frontier_20row"
BIN_SHOOTOUT="${BUILD_DIR}/fh_shootout_20row"
BIN_BENCH="${BUILD_DIR}/benchmark_20row"

if [[ "$FORCE_FINAL_SOLVE" -eq 1 && "$SKIP_FINAL_SOLVE" -eq 1 ]]; then
  echo "Error: FORCE_FINAL_SOLVE=1 and SKIP_FINAL_SOLVE=1 are mutually exclusive" >&2
  exit 1
fi
if [[ "$APPROVE_E7" -eq 1 && "$SKIP_STATE_REFRESH" -eq 1 ]]; then
  echo "Error: APPROVE_E7=1 and SKIP_STATE_REFRESH=1 are mutually exclusive" >&2
  exit 1
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p "$FH_DIR" "$LOG_DIR" "$STAMP_DIR"
  if [[ "$SKIP_CLEANUP" -eq 1 && ( "$PHASE" == "e8" || "$PHASE" == "all" ) ]]; then
    avail_gib="$(df -Pk "$FH_DIR" | awk 'NR==2 { printf "%d", $4 / 1048576 }')"
    if [[ "$avail_gib" -lt 400 ]]; then
      echo "Error: SKIP_CLEANUP=1 requires >= 400 GiB free (have ${avail_gib} GiB; retaining both 94 GiB graphs + sidecar risks ENOSPC)" >&2
      exit 1
    fi
  fi
fi

log_step() {
  printf '\n[%s] === %s ===\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$1"
}

run_logged() {
  local log_name="$1"
  shift
  local log_path="${LOG_DIR}/${log_name}.log"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[DRY-RUN] %s > %s\n' "$(printf '%q ' "$@")" "$log_path"
    return 0
  fi
  printf '[%s] CMD: %s\n' "$(date '+%H:%M:%S')" "$(printf '%q ' "$@")" | tee -a "$log_path"
  "$@" 2>&1 | tee -a "$log_path"
}

# Durable stamp helpers: record step signature ONLY after exit-0 + post-step health checks pass.
# Skipping on stamp + signature prevents silently accepting saved-on-fail artifacts and safely
# re-runs steps when key overrides (danger_eps, margin, FORCE_FINAL_SOLVE) change.
stamp_matches() {
  local name="$1"
  local sig="$2"
  local sp="${STAMP_DIR}/${name}.done"
  [[ "$DRY_RUN" -eq 0 && -f "$sp" && "$(cat "$sp")" == "$sig" ]]
}

write_stamp() {
  local name="$1"
  local sig="$2"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    printf '%s\n' "$sig" > "${STAMP_DIR}/${name}.done"
  fi
}

require_stamp() {
  local name="$1"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    return 0
  fi
  if [[ ! -f "${STAMP_DIR}/${name}.done" ]]; then
    echo "Error: upstream gate/step '${name}' has not passed (${STAMP_DIR}/${name}.done missing)" >&2
    exit 1
  fi
}

require_bins() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    return 0
  fi
  local b
  for b in "$@"; do
    if [[ ! -x "$b" ]]; then
      echo "Error: required binary missing or not executable: $b" >&2
      exit 1
    fi
  done
}

require_files() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    return 0
  fi
  local f
  for f in "$@"; do
    if [[ ! -s "$f" ]]; then
      echo "Error: required input file missing or empty: $f" >&2
      exit 1
    fi
  done
}

# Extracts the portion of a log starting at the most recent `CMD:` marker.
latest_log_slice() {
  local log_path="$1"
  awk '/\] CMD:/ { buf = "" } { buf = buf $0 "\n" } END { printf "%s", buf }' "$log_path"
}

# Section 0 solve health check: 0 spires (`EXCEED!`), Soft-MC `z <= max_z`, AND `steps` collapse
# gate (absolute floor MIN_SOFTMC_STEPS + optional >= 70% of prior round's steps).
check_solve_log_health() {
  local log_name="$1"
  local max_z="$2"
  local prev_log_name="${3:-}"
  local log_path="${LOG_DIR}/${log_name}.log"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] check_solve_log_health ${log_path} (0 spires, z<=${max_z}, steps>=${MIN_SOFTMC_STEPS})"
    return 0
  fi
  local slice
  slice="$(latest_log_slice "$log_path")"
  if grep -q 'EXCEED!' <<< "$slice"; then
    echo "Error: spire detected ('EXCEED!') in ${log_path}" >&2
    exit 1
  fi
  local z_line
  z_line="$(printf '%s\n' "$slice" | grep -E 'FH RT Soft-MC' | tail -n 1 || true)"
  if [[ -z "$z_line" ]]; then
    echo "Error: missing Soft-MC summary in ${log_path}" >&2
    exit 1
  fi
  echo "  Soft-MC check (${log_name}): ${z_line}"
  local z_val steps_val
  z_val="$(printf '%s\n' "$z_line" | sed -n 's/.*z=\([0-9][0-9.]*\).*/\1/p')"
  steps_val="$(printf '%s\n' "$z_line" | sed -n 's/.*steps=\([0-9][0-9.]*\).*/\1/p')"
  if [[ -z "$z_val" || -z "$steps_val" ]]; then
    echo "Error: failed parsing Soft-MC z/steps from: ${z_line}" >&2
    exit 1
  fi
  if ! awk -v z="$z_val" -v mz="$max_z" 'BEGIN { exit !(z <= mz) }'; then
    echo "Error: Soft-MC z=${z_val} exceeded ${max_z} gate in ${log_path}" >&2
    exit 1
  fi
  if ! awk -v s="$steps_val" -v ms="$MIN_SOFTMC_STEPS" 'BEGIN { exit !(s >= ms) }'; then
    echo "Error: Soft-MC steps=${steps_val} fell below floor ${MIN_SOFTMC_STEPS} in ${log_path}" >&2
    exit 1
  fi
  if [[ -n "$prev_log_name" && -f "${LOG_DIR}/${prev_log_name}.log" ]]; then
    local prev_steps
    prev_steps="$(latest_log_slice "${LOG_DIR}/${prev_log_name}.log" | grep -E 'FH RT Soft-MC' | tail -n 1 | sed -n 's/.*steps=\([0-9][0-9.]*\).*/\1/p' || true)"
    if [[ -n "$prev_steps" ]]; then
      if ! awk -v s="$steps_val" -v p="$prev_steps" 'BEGIN { exit !(s >= 0.70 * p) }'; then
        echo "Error: Soft-MC steps collapsed (${prev_steps} -> ${steps_val}, >30% drop) in ${log_path}" >&2
        exit 1
      fi
    fi
  fi
}

check_state_gen_log_health() {
  local log_name="$1"
  local log_path="${LOG_DIR}/${log_name}.log"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] check_state_gen_log_health ${log_path} (output==15000000, sibFill==0, rawUnique<94000000)"
    return 0
  fi
  local slice summary
  slice="$(latest_log_slice "$log_path")"
  summary="$(printf '%s\n' "$slice" | grep -E 'rawUnique:' | tail -n 1 || true)"
  if [[ -z "$summary" ]]; then
    echo "Error: missing generate_20row summary in ${log_path}" >&2
    exit 1
  fi
  echo "  State-gen check (${log_name}): ${summary}"
  local raw_u sib_fill out_n
  raw_u="$(printf '%s\n' "$summary" | sed -n 's/.*rawUnique: *\([0-9][0-9]*\).*/\1/p')"
  sib_fill="$(printf '%s\n' "$summary" | sed -n 's/.*sibFill: *\([0-9][0-9]*\).*/\1/p')"
  out_n="$(printf '%s\n' "$summary" | sed -n 's/.*output: *\([0-9][0-9]*\).*/\1/p')"
  if [[ -z "$raw_u" || -z "$sib_fill" || -z "$out_n" ]]; then
    echo "Error: failed parsing generate_20row counts from: ${summary}" >&2
    exit 1
  fi
  if [[ "$out_n" -ne 15000000 || "$sib_fill" -ne 0 || "$raw_u" -ge 94000000 ]]; then
    echo "Error: state-set gate failed (output=${out_n}, sibFill=${sib_fill}, rawUnique=${raw_u})" >&2
    exit 1
  fi
}

extract_empty_l200() {
  local log_path="${LOG_DIR}/$1.log"
  if [[ ! -f "$log_path" ]]; then
    return 0
  fi
  latest_log_slice "$log_path" | awk '
    /\[FH L=200\]/ {
      if (match($0, /E\[V\(0,full\)\]= *[0-9][0-9.]*/)) {
        s = substr($0, RSTART, RLENGTH)
        sub(/.*= */, "", s)
        val = s
      }
    }
    END { print val }
  '
}

extract_pooled_bias() {
  local log_path="${LOG_DIR}/$1.log"
  if [[ ! -f "$log_path" ]]; then
    return 0
  fi
  latest_log_slice "$log_path" | awk '
    /\[POOLED\]/ {
      if (match($0, /bias= *[+-]?[0-9][0-9.]*/)) {
        s = substr($0, RSTART, RLENGTH)
        sub(/bias= */, "", s)
        val = s
      }
    }
    END { print val }
  '
}

run_frontier_gate() {
  local log_tag="$1"
  local tb_path="$2"
  local nn_csv="$3"
  local graph_path="$4"
  local excl_teacher="$5"
  local val_teacher="$6"
  local margin="$7"
  local extra_sig="${8:-}"
  local use_graph=0
  if [[ -n "$graph_path" && -s "$graph_path" ]]; then
    use_graph=1
  fi
  local sig="tb=${tb_path}|nn=${nn_csv}|ug=${use_graph}|g=${graph_path}|ex=${excl_teacher}|v=${val_teacher}|m=${margin}|r1eps=${R1_DANGER_EPS}|teps=${TEACHER_DANGER_EPS}"
  if [[ -n "$extra_sig" ]]; then
    sig="${sig}|${extra_sig}"
  fi

  if stamp_matches "$log_tag" "$sig"; then
    echo "[SKIP] ${log_tag} already passed"
    return 0
  fi

  local cmd=(
    "$BIN_PROBE"
    --tb="$tb_path"
    --nn="$nn_csv"
    --margin="$margin"
    --max-empty-over=1500.0
    --threads="$THREADS"
  )
  if [[ -n "$val_teacher" ]]; then
    cmd+=(--val-teacher="$val_teacher")
  fi
  if [[ -n "$graph_path" ]]; then
    if [[ "$use_graph" -eq 1 ]]; then
      cmd+=(--graph="$graph_path" --num-keys=5000 --max-p99-over="$MAX_PARTA_P99_OVER" --seed=91000000)
      if [[ -n "$excl_teacher" ]]; then
        cmd+=(--exclude-teacher="$excl_teacher")
      fi
    elif [[ "$DRY_RUN" -eq 1 ]]; then
      echo "[DRY-RUN NOTE] ${log_tag}: ${graph_path} not yet on disk (Part A runs once graph is built)"
    fi
  fi
  run_logged "$log_tag" "${cmd[@]}"
  write_stamp "$log_tag" "$sig"
}

# Section 0: verify cold checkpoint passes 3-line OOD monotonicity before passing to --init-nn.
check_cold_nn_ood() {
  local log_tag="$1"
  local tb_path="$2"
  local cold_nn="$3"
  local extra_sig="${4:-}"
  local sig="tb=${tb_path}|nn=${cold_nn}|eps=${TEACHER_DANGER_EPS}"
  if [[ -n "$extra_sig" ]]; then
    sig="${sig}|${extra_sig}"
  fi
  if stamp_matches "$log_tag" "$sig"; then
    return 0
  fi
  run_logged "$log_tag" \
    "$BIN_PROBE" \
    --tb="$tb_path" \
    --nn="$cold_nn" \
    --margin=0.0 \
    --max-empty-over=1000000.0 \
    --threads="$THREADS"
  write_stamp "$log_tag" "$sig"
}

train_k3_teacher_ensemble() {
  local round_tag="$1"
  local tb_path="$2"
  local train_teacher="$3"
  local val_teacher="$4"
  local seed_a="$5"
  local seed_b="$6"
  local seed_c="$7"
  local extra_sig="${8:-}"
  local seeds=("$seed_a" "$seed_b" "$seed_c")
  local tags=("a" "b" "c")

  local i
  for i in 0 1 2; do
    local tag="${tags[$i]}"
    local cold_seed="${seeds[$i]}"
    local polish_seed=$((cold_seed + 50000))
    local cold_nn="${FH_DIR}/${round_tag}_nn_cold_${tag}.nn.bin"
    local final_nn="${FH_DIR}/${round_tag}_nn_${tag}.nn.bin"
    local cold_sig="tb=${tb_path}|tr=${train_teacher}|va=${val_teacher}|eps=${TEACHER_DANGER_EPS}|seed=${cold_seed}"
    local pol_sig="tb=${tb_path}|tr=${train_teacher}|va=${val_teacher}|eps=${TEACHER_DANGER_EPS}|seed=${polish_seed}"
    if [[ -n "$extra_sig" ]]; then
      cold_sig="${cold_sig}|${extra_sig}"
      pol_sig="${pol_sig}|${extra_sig}"
    fi

    if stamp_matches "${round_tag}_train_polish_${tag}" "$pol_sig" && [[ -s "$final_nn" ]]; then
      echo "[SKIP] ${final_nn} already trained & polished"
      continue
    fi

    if ! (stamp_matches "${round_tag}_train_cold_${tag}" "$cold_sig" && [[ -s "$cold_nn" ]]); then
      run_logged "${round_tag}_train_cold_${tag}" \
        "$BIN_TRAIN" \
        --tb="$tb_path" \
        --out="$cold_nn" \
        --nn-format=srnnf002 \
        --h1=256 --h2=64 \
        --games=50000 --max-decisions=1000000 --val-decisions=15000 \
        --danger-frac=0.15 --danger-eps="$TEACHER_DANGER_EPS" \
        --epochs=35 --lr=2e-3 --min-lr=1e-4 --overest-weight=1.0 \
        --out-of-tb-teacher="$train_teacher" \
        --out-of-tb-val-teacher="$val_teacher" \
        --out-of-tb-frac=0.25 \
        --prefix-tb="$STAT_L19_TB" --prefix-nn="$STAT_L19_NN" --prefix-lines=20 \
        --seed="$cold_seed" --threads="$THREADS"
      write_stamp "${round_tag}_train_cold_${tag}" "$cold_sig"
    else
      echo "[SKIP] ${cold_nn} already trained"
    fi

    # Section 0: never warm-start --init-nn from an OOD-failing cold checkpoint.
    check_cold_nn_ood "${round_tag}_cold_ood_${tag}" "$tb_path" "$cold_nn" "$extra_sig"

    run_logged "${round_tag}_train_polish_${tag}" \
      "$BIN_TRAIN" \
      --tb="$tb_path" \
      --out="$final_nn" \
      --nn-format=srnnf002 \
      --init-nn="$cold_nn" \
      --h1=256 --h2=64 \
      --games=50000 --max-decisions=1000000 --val-decisions=15000 \
      --danger-frac=0.15 --danger-eps="$TEACHER_DANGER_EPS" \
      --epochs=15 --lr=3e-4 --min-lr=1.5e-5 --overest-weight=1.0 \
      --out-of-tb-teacher="$train_teacher" \
      --out-of-tb-val-teacher="$val_teacher" \
      --out-of-tb-frac=0.08 \
      --prefix-tb="$STAT_L19_TB" --prefix-nn="$STAT_L19_NN" --prefix-lines=20 \
      --seed="$polish_seed" --threads="$THREADS"
    write_stamp "${round_tag}_train_polish_${tag}" "$pol_sig"
  done
}

harvest_train_and_val() {
  local tag="$1"
  local tb_path="$2"
  local nn_csv="$3"
  local train_out="$4"
  local val_out="$5"
  local train_seed="$6"
  local val_seed="$7"
  local extra_sig="${8:-}"
  local tr_sig="tb=${tb_path}|nn=${nn_csv}|seed=${train_seed}"
  local va_sig="tb=${tb_path}|nn=${nn_csv}|ex=${train_out}|seed=${val_seed}"
  if [[ -n "$extra_sig" ]]; then
    tr_sig="${tr_sig}|${extra_sig}"
    va_sig="${va_sig}|${extra_sig}"
  fi

  if ! (stamp_matches "${tag}_harvest_train" "$tr_sig" && [[ -s "$train_out" ]]); then
    run_logged "${tag}_harvest_train" \
      "$BIN_HARVEST" \
      --tb="$tb_path" \
      --nn="$nn_csv" \
      --out="$train_out" \
      --num-decisions=16000 \
      --max-games=100000 \
      --max-per-band=2 \
      --off-policy-frac=0.15 \
      --out-margin=0.03 \
      --allout-margin=0.0 \
      --prefix-tb="$STAT_L19_TB" --prefix-nn="$STAT_L19_NN" --prefix-lines=20 \
      --seed="$train_seed" --threads="$THREADS"
    write_stamp "${tag}_harvest_train" "$tr_sig"
  else
    echo "[SKIP] ${train_out} already harvested"
  fi

  if ! (stamp_matches "${tag}_harvest_val" "$va_sig" && [[ -s "$val_out" ]]); then
    run_logged "${tag}_harvest_val" \
      "$BIN_HARVEST" \
      --tb="$tb_path" \
      --nn="$nn_csv" \
      --out="$val_out" \
      --exclude-keys-from="$train_out" \
      --num-decisions=2400 \
      --max-games=50000 \
      --max-per-band=2 \
      --off-policy-frac=0.15 \
      --out-margin=0.03 \
      --allout-margin=0.0 \
      --prefix-tb="$STAT_L19_TB" --prefix-nn="$STAT_L19_NN" --prefix-lines=20 \
      --seed="$val_seed" --threads="$THREADS"
    write_stamp "${tag}_harvest_val" "$va_sig"
  else
    echo "[SKIP] ${val_out} already harvested"
  fi
}

phase_e5() {
  log_step "Phase E5: Round 1 V_out=0 Solve + Cold K=3 Clean SRNNF002 Ensemble"
  require_bins "$BIN_SOLVE" "$BIN_TRAIN" "$BIN_PROBE"
  require_files "$STATES_R2" "$STAT_L19_TB" "$STAT_L19_NN"

  # Skip entire Phase R1 if already completed (even if TB_R1 was later cleaned up after R2).
  if stamp_matches "phase_r1_complete" "eps=${R1_DANGER_EPS}"; then
    echo "[SKIP] Phase R1 already completed"
    return 0
  fi

  local r1_solve_sig="in=${STATES_R2}|vout=0"
  if ! (stamp_matches "r1_solve" "$r1_solve_sig" && [[ -s "$TB_R1" ]]); then
    run_logged "r1_solve" \
      "$BIN_SOLVE" \
      --in="$STATES_R2" \
      --out="$TB_R1" \
      --level=19 --min-lines=200 --max-lines=229 --terminal-lines=230 \
      --das-buckets=2 --rt=18 \
      --mc-games=4000 --mc-seed=90000000 --threads="$THREADS"
    check_solve_log_health "r1_solve" "3.5"
    write_stamp "r1_solve" "$r1_solve_sig"
  else
    echo "[SKIP] ${TB_R1} already solved & verified"
  fi

  local tags=("a" "b" "c")
  local seeds=(40000000 40100000 40200000)
  local i
  for i in 0 1 2; do
    local tag="${tags[$i]}"
    local out_nn="${FH_DIR}/r1_nn_${tag}.nn.bin"
    local sig="tb=${TB_R1}|eps=${R1_DANGER_EPS}|seed=${seeds[$i]}"
    if ! (stamp_matches "r1_train_${tag}" "$sig" && [[ -s "$out_nn" ]]); then
      run_logged "r1_train_${tag}" \
        "$BIN_TRAIN" \
        --tb="$TB_R1" \
        --out="$out_nn" \
        --nn-format=srnnf002 \
        --h1=256 --h2=64 \
        --games=50000 --max-decisions=1000000 --val-decisions=15000 \
        --danger-frac=0.15 --danger-eps="$R1_DANGER_EPS" \
        --epochs=50 --lr=2e-3 --min-lr=1e-4 --overest-weight=1.0 \
        --prefix-tb="$STAT_L19_TB" --prefix-nn="$STAT_L19_NN" --prefix-lines=20 \
        --seed="${seeds[$i]}" --threads="$THREADS"
      write_stamp "r1_train_${tag}" "$sig"
    else
      echo "[SKIP] ${out_nn} already trained"
    fi
  done

  local r1_csv="${FH_DIR}/r1_nn_a.nn.bin,${FH_DIR}/r1_nn_b.nn.bin,${FH_DIR}/r1_nn_c.nn.bin"
  run_frontier_gate "r1_probe_ood" "$TB_R1" "$r1_csv" "" "" "" "0.0"
  write_stamp "phase_r1_complete" "eps=${R1_DANGER_EPS}"
}

phase_e6() {
  log_step "Phase E6: Unbiased Interleaved Climb (Rounds 2 & 3, Reusing 1st SRFHGR02 Graph)"
  require_bins "$BIN_HARVEST" "$BIN_TRAIN" "$BIN_PROBE" "$BIN_SOLVE" "$BIN_SHOOTOUT"
  require_stamp "phase_r1_complete"
  require_files "$STATES_R2" "$STAT_L19_TB" "$STAT_L19_NN"

  local r2_phase_sig="m2=${R2_BOUNDARY_MARGIN}|m3=${R3_BOUNDARY_MARGIN}|r1eps=${R1_DANGER_EPS}|teps=${TEACHER_DANGER_EPS}|skipR3=${SKIP_R3_SOLVE}"
  if stamp_matches "phase_r2_complete" "$r2_phase_sig"; then
    echo "[SKIP] Phase E6 already completed"
    return 0
  fi

  local r1_csv="${FH_DIR}/r1_nn_a.nn.bin,${FH_DIR}/r1_nn_b.nn.bin,${FH_DIR}/r1_nn_c.nn.bin"
  local r2_csv="${FH_DIR}/r2_nn_a.nn.bin,${FH_DIR}/r2_nn_b.nn.bin,${FH_DIR}/r2_nn_c.nn.bin"
  local t2_train="${FH_DIR}/t2_train.srdigt03.bin"
  local t2_val="${FH_DIR}/t2_val.srdigt03.bin"
  local r2_round_sig="m2=${R2_BOUNDARY_MARGIN}|eps=${TEACHER_DANGER_EPS}"

  if ! stamp_matches "r2_round_complete" "$r2_round_sig"; then
    require_files "$TB_R1" "${FH_DIR}/r1_nn_a.nn.bin" "${FH_DIR}/r1_nn_b.nn.bin" "${FH_DIR}/r1_nn_c.nn.bin"
    harvest_train_and_val "r2" "$TB_R1" "$r1_csv" "$t2_train" "$t2_val" 70000000 75000000
    train_k3_teacher_ensemble "r2" "$TB_R1" "$t2_train" "$t2_val" 41000000 41100000 41200000

    local had_graph_before=0
    if [[ -s "$GRAPH_CLIMB" ]]; then
      had_graph_before=1
    fi
    run_frontier_gate "r2_probe_presolve" "$TB_R1" "$r2_csv" "$GRAPH_CLIMB" "$t2_train" "$t2_val" "$R2_BOUNDARY_MARGIN"

    local r2_solve_sig="in=${STATES_R2}|m=${R2_BOUNDARY_MARGIN}|eps=${TEACHER_DANGER_EPS}"
    if ! (stamp_matches "r2_solve" "$r2_solve_sig" && [[ -s "$TB_R2" ]]); then
      run_logged "r2_solve" \
        "$BIN_SOLVE" \
        --in="$STATES_R2" \
        --out="$TB_R2" \
        --level=19 --min-lines=200 --max-lines=229 --terminal-lines=230 \
        --das-buckets=2 --rt=18 \
        --boundary-nn="$r2_csv" \
        --boundary-bands=0 \
        --boundary-margin="$R2_BOUNDARY_MARGIN" \
        --graph-cache="$GRAPH_CLIMB" \
        --mc-games=4000 --mc-seed=90000000 --threads="$THREADS"
      check_solve_log_health "r2_solve" "2.5" "r1_solve"
      write_stamp "r2_solve" "$r2_solve_sig"
    else
      echo "[SKIP] ${TB_R2} already solved & verified"
    fi

    # Run post-graph Part A audit only if GRAPH_CLIMB was newly created by r2_solve.
    if [[ "$had_graph_before" -eq 0 ]]; then
      run_frontier_gate "r2_probe_postgraph" "$TB_R1" "$r2_csv" "$GRAPH_CLIMB" "$t2_train" "$t2_val" "$R2_BOUNDARY_MARGIN"
    fi
    write_stamp "r2_round_complete" "$r2_round_sig"

    if [[ "$SKIP_CLEANUP" -eq 0 && "$DRY_RUN" -eq 0 && -f "$TB_R1" ]]; then
      rm -f "$TB_R1"
      echo "[CLEANUP] Removed superseded ${TB_R1} (reclaimed ~12.0 GiB)"
    fi
  else
    echo "[SKIP] Round 2 already completed"
  fi

  # --- Round 3 ---
  require_files "$TB_R2" "$GRAPH_CLIMB" \
    "${FH_DIR}/r2_nn_a.nn.bin" "${FH_DIR}/r2_nn_b.nn.bin" "${FH_DIR}/r2_nn_c.nn.bin"

  # Diagnostic Shootout #1 (right after r2_solve): paired 1,000g L=200->230 check on TB_R2 + r2_nn_a
  # (also caches stat_only baseline scores so Shootout #2 reuses them in 0s).
  local diag_base_scores="${LOG_DIR}/r2_diag_base_scores.bin"
  local r2_shoot_sig="tb=${TB_R2}|nn=${FH_DIR}/r2_nn_a.nn.bin|in=${STATES_R2}|m2=${R2_BOUNDARY_MARGIN}|eps=${TEACHER_DANGER_EPS}|seed=31000000"
  if ! (stamp_matches "r2_shootout_r2nn" "$r2_shoot_sig" && [[ -s "$diag_base_scores" ]]); then
    run_logged "r2_shootout_r2nn" \
      "$BIN_SHOOTOUT" \
      --stat-tb="$STAT_L19_TB" --stat-nn="$STAT_L19_NN" \
      --start-line=200 --terminal-lines=230 --prefix-lines=20 \
      --games=1000 --seed=31000000 --threads="$THREADS" \
      --save-base-scores="$diag_base_scores" \
      --arm="stat_only|none|none|200|0.0" \
      --arm="r2tb_r2nn_l200_m030|${TB_R2}|${FH_DIR}/r2_nn_a.nn.bin|200|0.030" \
      --arm="r2tb_r2nn_l210_m030|${TB_R2}|${FH_DIR}/r2_nn_a.nn.bin|210|0.030"
    write_stamp "r2_shootout_r2nn" "$r2_shoot_sig"
  else
    echo "[SKIP] r2_shootout_r2nn already completed"
  fi

  local t3_train="${FH_DIR}/t3_train.srdigt03.bin"
  local t3_val="${FH_DIR}/t3_val.srdigt03.bin"
  harvest_train_and_val "r3" "$TB_R2" "$r2_csv" "$t3_train" "$t3_val" 71000000 76000000
  train_k3_teacher_ensemble "r3" "$TB_R2" "$t3_train" "$t3_val" 42000000 42100000 42200000

  local r3_csv="${FH_DIR}/r3_nn_a.nn.bin,${FH_DIR}/r3_nn_b.nn.bin,${FH_DIR}/r3_nn_c.nn.bin"
  run_frontier_gate "r3_probe_presolve" "$TB_R2" "$r3_csv" "$GRAPH_CLIMB" "$t3_train" "$t3_val" "$R3_BOUNDARY_MARGIN"

  # Diagnostic Shootout #2 (right after r3_nn trains off TB_R2): paired 1,000g L=200->230 check on
  # TB_R2 + matched r3_nn_a to measure hit rates (hit200/hit210/hit220) and gameplay score before E7.
  local r3_shoot_sig="tb=${TB_R2}|nn=${FH_DIR}/r3_nn_a.nn.bin|in=${STATES_R2}|m2=${R2_BOUNDARY_MARGIN}|eps=${TEACHER_DANGER_EPS}|seed=31000000"
  if ! stamp_matches "r3_shootout_r3nn" "$r3_shoot_sig"; then
    require_files "$diag_base_scores" "${FH_DIR}/r3_nn_a.nn.bin"
    run_logged "r3_shootout_r3nn" \
      "$BIN_SHOOTOUT" \
      --stat-tb="$STAT_L19_TB" --stat-nn="$STAT_L19_NN" \
      --start-line=200 --terminal-lines=230 --prefix-lines=20 \
      --games=1000 --seed=31000000 --threads="$THREADS" \
      --load-base-scores="$diag_base_scores" \
      --arm="r2tb_r3nn_l200_m030|${TB_R2}|${FH_DIR}/r3_nn_a.nn.bin|200|0.030" \
      --arm="r2tb_r3nn_l210_m030|${TB_R2}|${FH_DIR}/r3_nn_a.nn.bin|210|0.030"
    write_stamp "r3_shootout_r3nn" "$r3_shoot_sig"
  else
    echo "[SKIP] r3_shootout_r3nn already completed"
  fi

  if [[ "$SKIP_R3_SOLVE" -eq 1 ]]; then
    echo "[SKIP] Skipping redundant unrefreshed r3_solve (SKIP_R3_SOLVE=1); retaining ${TB_R2} for Phase E7 state refresh."
    if [[ "$DRY_RUN" -eq 0 && -f "${LOG_DIR}/r2_probe_presolve.log" && -f "${LOG_DIR}/r3_probe_presolve.log" ]]; then
      echo "  R2 canonical boards:"
      latest_log_slice "${LOG_DIR}/r2_probe_presolve.log" | grep -E '10-Well H=11|Low 1-Hole H=5' || true
      echo "  R3 canonical boards:"
      latest_log_slice "${LOG_DIR}/r3_probe_presolve.log" | grep -E '10-Well H=11|Low 1-Hole H=5' || true
    fi
    write_stamp "phase_r2_complete" "$r2_phase_sig"
    return 0
  fi

  local r3_solve_sig="in=${STATES_R2}|m=${R3_BOUNDARY_MARGIN}|eps=${TEACHER_DANGER_EPS}"
  if ! (stamp_matches "r3_solve" "$r3_solve_sig" && [[ -s "$TB_R3" ]]); then
    run_logged "r3_solve" \
      "$BIN_SOLVE" \
      --in="$STATES_R2" \
      --out="$TB_R3" \
      --level=19 --min-lines=200 --max-lines=229 --terminal-lines=230 \
      --das-buckets=2 --rt=18 \
      --boundary-nn="$r3_csv" \
      --boundary-bands=0 \
      --boundary-margin="$R3_BOUNDARY_MARGIN" \
      --graph-cache="$GRAPH_CLIMB" \
      --mc-games=4000 --mc-seed=90000000 --threads="$THREADS"
    check_solve_log_health "r3_solve" "2.5" "r2_solve"
    write_stamp "r3_solve" "$r3_solve_sig"
  else
    echo "[SKIP] ${TB_R3} already solved & verified"
  fi

  # Section 9.3 convergence gate (when SKIP_R3_SOLVE=0): verify |E3(200) - E2(200)| / E3(200) <= 1.0%
  # before Phase E7 deletes GRAPH_CLIMB (94.3 GiB). Halt non-zero unless ALLOW_UNCONVERGED_R3=1.
  if [[ "$DRY_RUN" -eq 0 ]]; then
    local e2 e3 rel
    e2="$(extract_empty_l200 "r2_solve")"
    e3="$(extract_empty_l200 "r3_solve")"
    if [[ -z "$e2" || -z "$e3" ]]; then
      echo "Error: missing [FH L=200] E[V(0,full)] in r2_solve.log or r3_solve.log for convergence check" >&2
      exit 1
    fi
    rel="$(awk -v a="$e2" -v b="$e3" 'BEGIN { d = b - a; if (d < 0) d = -d; printf "%.3f", (b > 0 ? 100.0 * d / b : 999.0) }')"
    echo "  Convergence check: E2(200)=${e2}, E3(200)=${e3}, |dE|/E3=${rel}% (limit <= 1.0%)"
    if [[ -f "${LOG_DIR}/r2_probe_presolve.log" && -f "${LOG_DIR}/r3_probe_presolve.log" ]]; then
      echo "  R2 canonical boards:"
      latest_log_slice "${LOG_DIR}/r2_probe_presolve.log" | grep -E '10-Well H=11|Low 1-Hole H=5' || true
      echo "  R3 canonical boards:"
      latest_log_slice "${LOG_DIR}/r3_probe_presolve.log" | grep -E '10-Well H=11|Low 1-Hole H=5' || true
    fi
    if ! awk -v r="$rel" 'BEGIN { exit !(r <= 1.0) }'; then
      if [[ "$ALLOW_UNCONVERGED_R3" -ne 1 ]]; then
        echo "Error: |E3(200)-E2(200)|/E3(200) = ${rel}% > 1.0% (run an extra climb round reusing ${GRAPH_CLIMB}, or set ALLOW_UNCONVERGED_R3=1)" >&2
        exit 1
      fi
      echo "  [WARN] Proceeding with ALLOW_UNCONVERGED_R3=1 (|dE|/E3=${rel}%)"
    fi
  fi

  write_stamp "phase_r2_complete" "$r2_phase_sig"
  if [[ "$SKIP_CLEANUP" -eq 0 && "$DRY_RUN" -eq 0 && -f "$TB_R2" ]]; then
    rm -f "$TB_R2"
    echo "[CLEANUP] Removed superseded ${TB_R2} (reclaimed ~12.0 GiB)"
  fi
}

phase_e7() {
  log_step "Phase E7: Single On-Policy 15M State-Set Refresh (--merge-mode=compete)"
  require_bins "$BIN_GEN"
  require_stamp "phase_r2_complete"

  local climb_tb="$TB_R3"
  if [[ "$SKIP_R3_SOLVE" -eq 1 ]]; then
    climb_tb="$TB_R2"
  fi

  local r3_skip_sig="skip_refresh=1|states=${STATES_R2}|tb=${climb_tb}"
  if [[ "$SKIP_STATE_REFRESH" -eq 0 && "$APPROVE_E7" -eq 0 ]] && stamp_matches "phase_r3_complete" "$r3_skip_sig"; then
    SKIP_STATE_REFRESH=1
    echo "[SKIP] Phase E7 state refresh previously skipped (${STATES_R2})"
    return 0
  fi
  if [[ "$SKIP_STATE_REFRESH" -eq 1 ]]; then
    if stamp_matches "phase_r3_complete" "$r3_skip_sig"; then
      echo "[SKIP] Phase E7 state refresh skipped (${STATES_R2})"
      return 0
    fi
    require_files "$STATES_R2" "$climb_tb" "$GRAPH_CLIMB"
    echo "[SKIP] Skipping Phase E7 state refresh (SKIP_STATE_REFRESH=1); reusing ${STATES_R2} and ${GRAPH_CLIMB} in Phase E8."
    write_stamp "phase_r3_complete" "$r3_skip_sig"
    return 0
  fi

  local r3_gen_sig="tb=${climb_tb}|nn=${FH_DIR}/r3_nn_a.nn.bin|seed=12000000"
  if stamp_matches "phase_r3_complete" "$r3_gen_sig" && [[ -s "$STATES_CLEAN" ]]; then
    echo "[SKIP] Phase E7 already completed (${STATES_CLEAN})"
    return 0
  fi

  if [[ "$DRY_RUN" -eq 0 && "$APPROVE_E7" -eq 1 && ! -s "$climb_tb" ]]; then
    echo "Error: cannot run Phase E7 state refresh because ${climb_tb} was already cleaned up by a prior Phase E8 solve" >&2
    exit 1
  fi

  if [[ "$DRY_RUN" -eq 0 && "$REQUIRE_E7_REVIEW" -eq 1 && "$APPROVE_E7" -ne 1 ]]; then
    echo "  --- Shootout #1 (TB_R2 + r2_nn_a, L=200->230, 1,000g seed=31000000) ---"
    if [[ -f "${LOG_DIR}/r2_shootout_r2nn.log" ]]; then
      latest_log_slice "${LOG_DIR}/r2_shootout_r2nn.log" | grep -E '^(stat_only|r2tb_r2nn)' || true
    fi
    echo "  --- Shootout #2 (TB_R2 + r3_nn_a, L=200->230, 1,000g seed=31000000) ---"
    if [[ -f "${LOG_DIR}/r3_shootout_r3nn.log" ]]; then
      latest_log_slice "${LOG_DIR}/r3_shootout_r3nn.log" | grep -E '^(Loaded cached baseline|r2tb_r3nn)' || true
    fi
    local r2_p_log="${LOG_DIR}/r2_probe_postgraph.log"
    if [[ ! -f "$r2_p_log" ]]; then
      r2_p_log="${LOG_DIR}/r2_probe_presolve.log"
    fi
    if [[ -f "$r2_p_log" && -f "${LOG_DIR}/r3_probe_presolve.log" ]]; then
      echo "  --- r2_nn frontier & canonical boards ---"
      latest_log_slice "$r2_p_log" | grep -E '\[POOLED\]|10-Well H=11|Low 1-Hole H=5' || true
      echo "  --- r3_nn frontier & canonical boards ---"
      latest_log_slice "${LOG_DIR}/r3_probe_presolve.log" | grep -E '\[POOLED\]|10-Well H=11|Low 1-Hole H=5' || true
    fi
    echo ""
    echo "[HUMAN REVIEW REQUIRED] Pausing before Phase E7 15M state-set refresh."
    echo "  All Phase E6 artifacts (${climb_tb}, ${GRAPH_CLIMB}, r3_nn_{a,b,c}, shootout logs) are persisted and stamped."
    echo "  (Preserve any non-default env overrides used on this run when resuming below.)"
    echo "  - To run Phase E7 15M state refresh + Phase E8 r4_solve:"
    echo "      APPROVE_E7=1 ./experimental/das_tablebase/run_endgame_v2_pipeline.sh all"
    echo "  - To skip Phase E7 and reuse ${STATES_R2} + ${GRAPH_CLIMB} (0s graph rebuild) in Phase E8 r4_solve:"
    echo "      SKIP_STATE_REFRESH=1 ./experimental/das_tablebase/run_endgame_v2_pipeline.sh all"
    exit 3
  elif [[ "$DRY_RUN" -eq 1 && "$REQUIRE_E7_REVIEW" -eq 1 && "$APPROVE_E7" -eq 0 && "$SKIP_STATE_REFRESH" -eq 0 ]]; then
    echo "[DRY-RUN NOTE] REQUIRE_E7_REVIEW=1: live run will pause before Phase E7 for human sign-off (APPROVE_E7=1 vs SKIP_STATE_REFRESH=1)"
  fi

  require_files "$STATES_R2" "$climb_tb" "${FH_DIR}/r3_nn_a.nn.bin" "$STAT_L19_TB" "$STAT_L19_NN"
  run_logged "r3_state_refresh" \
    "$BIN_GEN" \
    --tb-fh="$climb_tb" \
    --nn="${FH_DIR}/r3_nn_a.nn.bin" \
    --prefix-tb="$STAT_L19_TB" --prefix-nn="$STAT_L19_NN" --prefix-lines=20 \
    --merge="$STATES_R2" \
    --merge-mode=compete \
    --games=2000000 \
    --epsilon=0.05 \
    --min-visits=2 \
    --sibling-min-visits=0 \
    --max-boards=15000000 \
    --min-boards=15000000 \
    --seed=12000000 \
    --threads="$THREADS" \
    --out="$STATES_CLEAN"

  check_state_gen_log_health "r3_state_refresh"
  write_stamp "phase_r3_complete" "$r3_gen_sig"

  if [[ "$SKIP_CLEANUP" -eq 0 && "$DRY_RUN" -eq 0 && -f "$GRAPH_CLIMB" ]]; then
    rm -f "$GRAPH_CLIMB"
    echo "[CLEANUP] Removed ${GRAPH_CLIMB} (reclaimed ~94.3 GiB NVMe before Phase E8)"
  fi
}

phase_e8() {
  log_step "Phase E8: Final Frontier Lock on 15M States + Matched Runtime NN"
  require_bins "$BIN_SOLVE" "$BIN_HARVEST" "$BIN_TRAIN" "$BIN_PROBE"
  require_stamp "phase_r3_complete"

  if [[ "$DRY_RUN" -eq 0 && -f "${STAMP_DIR}/phase_r3_complete.done" ]]; then
    local r3_stamp_val
    r3_stamp_val="$(cat "${STAMP_DIR}/phase_r3_complete.done")"
    if [[ "$r3_stamp_val" == skip_refresh=1\|* ]]; then
      SKIP_STATE_REFRESH=1
    elif [[ "$SKIP_STATE_REFRESH" -eq 1 ]]; then
      echo "Error: SKIP_STATE_REFRESH=1 passed to Phase E8, but Phase E7 already ran state refresh (and cleaned up ${GRAPH_CLIMB})" >&2
      exit 1
    fi
  fi

  local e8_states="$STATES_CLEAN"
  local e8_graph="$GRAPH_CLEAN"
  if [[ "$SKIP_STATE_REFRESH" -eq 1 ]]; then
    e8_states="$STATES_R2"
    e8_graph="$GRAPH_CLIMB"
  fi

  require_files "$e8_states" "$STAT_L19_TB" "$STAT_L19_NN" \
    "${FH_DIR}/r3_nn_a.nn.bin" "${FH_DIR}/r3_nn_b.nn.bin" "${FH_DIR}/r3_nn_c.nn.bin"

  local r4_phase_base="in=${e8_states}|m4=${R4_BOUNDARY_MARGIN}|mf=${FINAL_BOUNDARY_MARGIN}|teps=${TEACHER_DANGER_EPS}|skipR3=${SKIP_R3_SOLVE}"
  local r4_phase_sig="${r4_phase_base}|force=${FORCE_FINAL_SOLVE}|skip=${SKIP_FINAL_SOLVE}"
  if stamp_matches "phase_r4_complete" "$r4_phase_sig" && [[ -s "$TB_FINAL" && -s "$NN_FINAL_RUNTIME" ]]; then
    echo "[SKIP] Phase E8 already completed (${TB_FINAL}, ${NN_FINAL_RUNTIME})"
    return 0
  fi
  # Preserve an already-completed TB_FINAL (solved or human-approved promotion) when re-running `all`
  # with default FORCE_FINAL_SOLVE=0 / SKIP_FINAL_SOLVE=0 (e.g., to re-run Phase E9), provided none
  # of the upstream state/margin/eps/skipR3 flags changed.
  local r4_fin_sig="in=${e8_states}|m4=${R4_BOUNDARY_MARGIN}|m=${FINAL_BOUNDARY_MARGIN}|teps=${TEACHER_DANGER_EPS}|skipR3=${SKIP_R3_SOLVE}|solved=1"
  local r4_prom_sig="src=${TB_R4}|in=${e8_states}|m4=${R4_BOUNDARY_MARGIN}|teps=${TEACHER_DANGER_EPS}|skipR3=${SKIP_R3_SOLVE}|promoted=1"
  if [[ "$FORCE_FINAL_SOLVE" -eq 0 && "$SKIP_FINAL_SOLVE" -eq 0 && -s "$TB_FINAL" && -s "$NN_FINAL_RUNTIME" ]]; then
    if (stamp_matches "phase_r4_complete" "${r4_phase_base}|force=1|skip=0" && stamp_matches "r4_final_tb" "$r4_fin_sig") \
      || (stamp_matches "phase_r4_complete" "${r4_phase_base}|force=0|skip=1" && stamp_matches "r4_final_tb" "$r4_prom_sig"); then
      echo "[SKIP] Phase E8 already completed (${TB_FINAL}, ${NN_FINAL_RUNTIME})"
      return 0
    fi
  fi

  local climb_tb="$TB_R3"
  local prev_solve_tag="r3_solve"
  if [[ "$SKIP_R3_SOLVE" -eq 1 ]]; then
    climb_tb="$TB_R2"
    prev_solve_tag="r2_solve"
  fi

  local r3_csv="${FH_DIR}/r3_nn_a.nn.bin,${FH_DIR}/r3_nn_b.nn.bin,${FH_DIR}/r3_nn_c.nn.bin"
  local t3_train="${FH_DIR}/t3_train.srdigt03.bin"
  local t3_val="${FH_DIR}/t3_val.srdigt03.bin"
  local r4_upstream_sig="in=${e8_states}|m4=${R4_BOUNDARY_MARGIN}|skipR3=${SKIP_R3_SOLVE}"
  local r4_solve_sig="in=${e8_states}|m=${R4_BOUNDARY_MARGIN}|teps=${TEACHER_DANGER_EPS}|skipR3=${SKIP_R3_SOLVE}"

  if ! (stamp_matches "r4_solve" "$r4_solve_sig" && [[ -s "$TB_R4" ]]); then
    require_files "$climb_tb" "$t3_train" "$t3_val"
    run_frontier_gate "r4_probe_r3nn_presolve" "$climb_tb" "$r3_csv" "$e8_graph" "$t3_train" "$t3_val" "$R4_BOUNDARY_MARGIN" "$r4_upstream_sig"
    run_logged "r4_solve" \
      "$BIN_SOLVE" \
      --in="$e8_states" \
      --out="$TB_R4" \
      --level=19 --min-lines=200 --max-lines=229 --terminal-lines=230 \
      --das-buckets=2 --rt=18 \
      --boundary-nn="$r3_csv" \
      --boundary-bands=0 \
      --boundary-margin="$R4_BOUNDARY_MARGIN" \
      --graph-cache="$e8_graph" \
      --mc-games=4000 --mc-seed=90000000 --threads="$THREADS"
    check_solve_log_health "r4_solve" "2.5" "$prev_solve_tag"
    write_stamp "r4_solve" "$r4_solve_sig"

    # Reclaim superseded climb TB (TB_R2 / TB_R3, 12.0 GiB) immediately so peak NVMe stays well within 325 GiB f_bavail.
    if [[ "$SKIP_CLEANUP" -eq 0 && "$DRY_RUN" -eq 0 ]]; then
      local sup_tb
      for sup_tb in "$TB_R2" "$TB_R3"; do
        if [[ -f "$sup_tb" ]]; then
          rm -f "$sup_tb"
          echo "[CLEANUP] Removed superseded ${sup_tb} (reclaimed ~12.0 GiB)"
        fi
      done
    fi
  else
    echo "[SKIP] ${TB_R4} already solved & verified"
  fi

  local tf_train="${FH_DIR}/t_final_train.srdigt03.bin"
  local tf_val="${FH_DIR}/t_final_val.srdigt03.bin"
  harvest_train_and_val "r4_final" "$TB_R4" "$r3_csv" "$tf_train" "$tf_val" 72000000 77000000 "$r4_upstream_sig"

  train_k3_teacher_ensemble "r4" "$TB_R4" "$tf_train" "$tf_val" 43000000 43100000 43200000 "$r4_upstream_sig"
  local r4_csv="${FH_DIR}/r4_nn_a.nn.bin,${FH_DIR}/r4_nn_b.nn.bin,${FH_DIR}/r4_nn_c.nn.bin"

  # Apples-to-apples paired frontier comparison on TB_R4 + e8_graph + tf_val using identical
  # exclusion keys so both probes draw the exact same 5,000-key reservoir.
  local paired_excl="$tf_train"
  if [[ -s "$t3_train" ]]; then
    paired_excl="${t3_train},${tf_train}"
  fi
  run_frontier_gate "r4_probe_r3nn_on_clean" "$TB_R4" "$r3_csv" "$e8_graph" "$paired_excl" "$tf_val" "$FINAL_BOUNDARY_MARGIN" "$r4_upstream_sig"
  run_frontier_gate "r4_probe_r4nn" "$TB_R4" "$r4_csv" "$e8_graph" "$paired_excl" "$tf_val" "$FINAL_BOUNDARY_MARGIN" "$r4_upstream_sig"

  local need_final_solve="$FORCE_FINAL_SOLVE"
  if [[ "$DRY_RUN" -eq 0 && "$SKIP_FINAL_SOLVE" -ne 1 && "$need_final_solve" -eq 0 ]]; then
    local b3 b4 shift_pts
    b3="$(extract_pooled_bias "r4_probe_r3nn_on_clean")"
    b4="$(extract_pooled_bias "r4_probe_r4nn")"
    if [[ -z "$b3" || -z "$b4" ]]; then
      echo "Error: failed parsing Part A [POOLED] bias from r4_probe_r3nn_on_clean.log or r4_probe_r4nn.log" >&2
      exit 1
    fi
    shift_pts="$(awk -v a="$b3" -v b="$b4" 'BEGIN { d = b - a; if (d < 0) d = -d; printf "%.1f", d }')"
    echo "  Frontier shift check (Part A pooled bias): r3_nn=${b3} pts, r4_nn=${b4} pts, |shift|=${shift_pts} pts (advisory threshold > 750.0 pts)"
    if [[ "$REQUIRE_FINAL_SOLVE_REVIEW" -eq 1 ]]; then
      local resume_prefix=""
      if [[ "$SKIP_STATE_REFRESH" -eq 1 ]]; then
        resume_prefix="SKIP_STATE_REFRESH=1 "
      fi
      echo "  --- r3_nn Part B summary on frontier ---"
      latest_log_slice "${LOG_DIR}/r4_probe_r3nn_on_clean.log" \
        | awk '/\[ENS_MIN\] ALL/ { f=1; print; next } /^  \[MEMBER_/ { f=0 } f && /Tier 4 / { print }' || true
      echo "  --- r4_nn Part B summary on frontier ---"
      latest_log_slice "${LOG_DIR}/r4_probe_r4nn.log" \
        | awk '/\[ENS_MIN\] ALL/ { f=1; print; next } /^  \[MEMBER_/ { f=0 } f && /Tier 4 / { print }' || true
      echo ""
      echo "[HUMAN REVIEW REQUIRED] Pausing before optional final solve (r4_final_solve)."
      echo "  All completed artifacts (${TB_R4}, ${tf_train}, ${tf_val}, r4_nn_{a,b,c}) are persisted and stamped."
      echo "  (Preserve any non-default env overrides used on this run when resuming below.)"
      echo "  - To promote ${TB_R4} directly (0s solve) and finish runtime NN + Phase E9 shootouts:"
      echo "      ${resume_prefix}SKIP_FINAL_SOLVE=1 ./experimental/das_tablebase/run_endgame_v2_pipeline.sh all"
      echo "  - To approve running the extra r4_final_solve on r4_nn_{a,b,c}:"
      echo "      ${resume_prefix}FORCE_FINAL_SOLVE=1 ./experimental/das_tablebase/run_endgame_v2_pipeline.sh all"
      exit 3
    fi
    if awk -v s="$shift_pts" 'BEGIN { exit !(s > 750.0) }'; then
      need_final_solve=1
      echo "  -> Triggering conditional final solve (0-second graph rebuild via ${e8_graph})"
    fi
  elif [[ "$DRY_RUN" -eq 1 && "$REQUIRE_FINAL_SOLVE_REVIEW" -eq 1 && "$FORCE_FINAL_SOLVE" -eq 0 && "$SKIP_FINAL_SOLVE" -eq 0 ]]; then
    echo "[DRY-RUN NOTE] REQUIRE_FINAL_SOLVE_REVIEW=1: live run will pause after r4_probe_r4nn for human sign-off (SKIP_FINAL_SOLVE=1 vs FORCE_FINAL_SOLVE=1)"
  fi

  local ran_final_solve=0
  if [[ "$need_final_solve" -eq 1 && "$SKIP_FINAL_SOLVE" -ne 1 ]]; then
    if ! (stamp_matches "r4_final_tb" "$r4_fin_sig" && [[ -s "$TB_FINAL" ]]); then
      if [[ "$DRY_RUN" -eq 0 ]]; then
        rm -f "$TB_FINAL"
      fi
      run_logged "r4_final_solve" \
        "$BIN_SOLVE" \
        --in="$e8_states" \
        --out="$TB_FINAL" \
        --level=19 --min-lines=200 --max-lines=229 --terminal-lines=230 \
        --das-buckets=2 --rt=18 \
        --boundary-nn="$r4_csv" \
        --boundary-bands=0 \
        --boundary-margin="$FINAL_BOUNDARY_MARGIN" \
        --graph-cache="$e8_graph" \
        --mc-games=4000 --mc-seed=90000000 --threads="$THREADS"
      check_solve_log_health "r4_final_solve" "2.5" "r4_solve"
      write_stamp "r4_final_tb" "$r4_fin_sig"
    else
      echo "[SKIP] ${TB_FINAL} already solved & verified"
    fi
    ran_final_solve=1
  else
    if ! (stamp_matches "r4_final_tb" "$r4_prom_sig" && [[ -s "$TB_FINAL" ]]); then
      if [[ "$DRY_RUN" -eq 0 ]]; then
        ln -f "$TB_R4" "$TB_FINAL"
        echo "[PROMOTE] Hard-linked ${TB_R4} -> ${TB_FINAL} (0 extra bytes; set FORCE_FINAL_SOLVE=1 to force 4th solve)"
      else
        echo "[DRY-RUN] ln -f ${TB_R4} ${TB_FINAL} (or r4_final_solve if |shift| > 750 pts or FORCE_FINAL_SOLVE=1)"
      fi
      write_stamp "r4_final_tb" "$r4_prom_sig"
    fi
  fi

  # Matched 256x64 runtime SRNNF002 polish:
  # - If TB_FINAL == TB_R4 (promoted), start from r4_nn_cold_a (single clean 20-ep polish; avoids
  #   double-polishing on a frozen teacher per Section 0).
  # - If r4_final_solve ran (TB_FINAL != TB_R4), polish 20 epochs from r4_nn_a against TB_FINAL.
  local rt_init_nn="${FH_DIR}/r4_nn_cold_a.nn.bin"
  if [[ "$ran_final_solve" -eq 1 ]]; then
    rt_init_nn="${FH_DIR}/r4_nn_a.nn.bin"
  fi
  local rt_sig="tb=${TB_FINAL}|in=${e8_states}|init=${rt_init_nn}|solved=${ran_final_solve}|m4=${R4_BOUNDARY_MARGIN}|mf=${FINAL_BOUNDARY_MARGIN}|eps=${TEACHER_DANGER_EPS}|skipR3=${SKIP_R3_SOLVE}"
  if ! (stamp_matches "r4_runtime_nn_polish" "$rt_sig" && [[ -s "$NN_FINAL_RUNTIME" ]]); then
    run_logged "r4_runtime_nn_polish" \
      "$BIN_TRAIN" \
      --tb="$TB_FINAL" \
      --out="$NN_FINAL_RUNTIME" \
      --nn-format=srnnf002 \
      --init-nn="$rt_init_nn" \
      --h1=256 --h2=64 \
      --games=50000 --max-decisions=1000000 --val-decisions=15000 \
      --danger-frac=0.15 --danger-eps="$TEACHER_DANGER_EPS" \
      --epochs=20 --lr=3e-4 --min-lr=1.5e-5 --overest-weight=1.0 \
      --out-of-tb-teacher="$tf_train" \
      --out-of-tb-val-teacher="$tf_val" \
      --out-of-tb-frac=0.08 \
      --prefix-tb="$STAT_L19_TB" --prefix-nn="$STAT_L19_NN" --prefix-lines=20 \
      --seed=43900000 --threads="$THREADS"
    write_stamp "r4_runtime_nn_polish" "$rt_sig"
  else
    echo "[SKIP] ${NN_FINAL_RUNTIME} already trained"
  fi

  # Runtime NN audit: Part B decade/tier MAE/bias/regret + Ceiling + 3-line OOD (no Part A
  # K=3 ensemble solver p99 ceiling on a single symmetric runtime model).
  run_frontier_gate "r4_probe_runtime_nn" "$TB_FINAL" "$NN_FINAL_RUNTIME" "" "" "$tf_val" "0.0" "$rt_sig"
  write_stamp "phase_r4_complete" "$r4_phase_sig"

  if [[ "$SKIP_CLEANUP" -eq 0 && "$DRY_RUN" -eq 0 && -f "$e8_graph" ]]; then
    rm -f "$e8_graph"
    echo "[CLEANUP] Removed ${e8_graph} after final verification"
  fi
}

phase_e9() {
  log_step "Phase E9: Paired Lines 200->230 Shootouts + Full 18->29 Validation"
  require_bins "$BIN_SHOOTOUT" "$BIN_BENCH"
  require_stamp "phase_r4_complete"
  require_files "$STAT_L19_TB" "$STAT_L19_NN" "$TB_FINAL" "$NN_FINAL_RUNTIME"

  local final_tb_tag="pending"
  if [[ -f "${STAMP_DIR}/r4_final_tb.done" ]]; then
    final_tb_tag="$(cat "${STAMP_DIR}/r4_final_tb.done")"
  fi

  # Combined margin + switch-line sweep in one process (1 TB load, 1 warmup, zero duplicate arms).
  local base_scores="${LOG_DIR}/r5_base_scores.bin"
  local sweep_sig="tb=${TB_FINAL}|nn=${NN_FINAL_RUNTIME}|seed=31000000|ftb=${final_tb_tag}"
  if ! (stamp_matches "r5_shootout_sweep" "$sweep_sig" && [[ -s "$base_scores" ]]); then
    run_logged "r5_shootout_sweep" \
      "$BIN_SHOOTOUT" \
      --stat-tb="$STAT_L19_TB" --stat-nn="$STAT_L19_NN" \
      --start-line=200 --terminal-lines=230 --prefix-lines=20 \
      --games=1000 --seed=31000000 --threads="$THREADS" \
      --save-base-scores="$base_scores" \
      --arm="stat_only|none|none|200|0.0" \
      --arm="v2_l200_m000|${TB_FINAL}|${NN_FINAL_RUNTIME}|200|0.000" \
      --arm="v2_l200_m015|${TB_FINAL}|${NN_FINAL_RUNTIME}|200|0.015" \
      --arm="v2_l200_m030|${TB_FINAL}|${NN_FINAL_RUNTIME}|200|0.030" \
      --arm="v2_l200_m050|${TB_FINAL}|${NN_FINAL_RUNTIME}|200|0.050" \
      --arm="v2_l200_m080|${TB_FINAL}|${NN_FINAL_RUNTIME}|200|0.080" \
      --arm="v2_l205_m030|${TB_FINAL}|${NN_FINAL_RUNTIME}|205|0.030" \
      --arm="v2_l210_m030|${TB_FINAL}|${NN_FINAL_RUNTIME}|210|0.030" \
      --arm="v2_l214_m030|${TB_FINAL}|${NN_FINAL_RUNTIME}|214|0.030"
    write_stamp "r5_shootout_sweep" "$sweep_sig"
  else
    echo "[SKIP] r5_shootout_sweep already completed"
  fi

  # 3-TB head-to-head + cross-swap using each prior TB's champion operating point, grouped by TB
  # path so each 12.0 GiB tablebase is loaded at most once.
  if [[ ( -s "$OLD_210_TB" && -s "$OLD_210_NN" && -s "$STEP53F_TB" && -s "$STEP53F_NN" ) || "$DRY_RUN" -eq 1 ]]; then
    local xswap_sig="tb=${TB_FINAL}|nn=${NN_FINAL_RUNTIME}|m=${R5_BEST_FH_MARGIN}|l=${R5_BEST_FH_MIN_LINE}|ftb=${final_tb_tag}"
    if ! stamp_matches "r5_shootout_cross_swap" "$xswap_sig"; then
      run_logged "r5_shootout_cross_swap" \
        "$BIN_SHOOTOUT" \
        --stat-tb="$STAT_L19_TB" --stat-nn="$STAT_L19_NN" \
        --start-line=200 --terminal-lines=230 --prefix-lines=20 \
        --games=1000 --seed=31000000 --threads="$THREADS" \
        --load-base-scores="$base_scores" \
        --arm="old210_champ|${OLD_210_TB}|${OLD_210_NN}|210|0.050" \
        --arm="step53f_champ|${STEP53F_TB}|${STEP53F_NN}|210|0.150" \
        --arm="old_tb_v2_nn|${STEP53F_TB}|${NN_FINAL_RUNTIME}|210|${R5_BEST_FH_MARGIN}" \
        --arm="v2_tb_old_nn|${TB_FINAL}|${STEP53F_NN}|210|0.150" \
        --arm="v2_best|${TB_FINAL}|${NN_FINAL_RUNTIME}|${R5_BEST_FH_MIN_LINE}|${R5_BEST_FH_MARGIN}"
      write_stamp "r5_shootout_cross_swap" "$xswap_sig"
    else
      echo "[SKIP] r5_shootout_cross_swap already completed"
    fi
  else
    echo "[SKIP] r5_shootout_cross_swap: optional baseline TBs/NNs not present on VM (${OLD_210_TB}, ${STEP53F_TB})"
  fi

  # Paired Full 18->29 validation benchmark matching the 1,179,570 +/- 4,863 baseline verbatim
  # (agent=tbnn-precompute, rt=18, das=1, m=0.10, transBlend=124->130[full], seed=30,000,000;
  # held-out seed 700,000 remains untouched).
  if [[ ( -s "$STAT_L18_TB" && -s "$STAT_L18_NN" ) || "$DRY_RUN" -eq 1 ]]; then
    local f18_sig="tb=${TB_FINAL}|nn=${NN_FINAL_RUNTIME}|m=${R5_BEST_FH_MARGIN}|l=${R5_BEST_FH_MIN_LINE}|ftb=${final_tb_tag}"
    if ! stamp_matches "r5_full18_500g_v2" "$f18_sig"; then
      run_logged "r5_full18_500g_v2" \
        "$BIN_BENCH" \
        --play-mode=nb --mode=full18 --agent=tbnn-precompute --rt=18 --das=1 \
        --tb-l18="$STAT_L18_TB" --nn-l18="$STAT_L18_NN" \
        --tb-l19="$STAT_L19_TB" --nn-l19="$STAT_L19_NN" \
        --tb-fh-l19="$TB_FINAL" --nn-fh-l19="$NN_FINAL_RUNTIME" \
        --trans-blend-start=124 --trans-blend-mode=full \
        --fh-min-line="$R5_BEST_FH_MIN_LINE" \
        --out-margin=0.10 --out-margin-fh="$R5_BEST_FH_MARGIN" \
        --out-ply=3 --out-topk=6 --out-ply3-mode=allout \
        --games=500 --seed=30000000 --threads="$THREADS"
      write_stamp "r5_full18_500g_v2" "$f18_sig"
    else
      echo "[SKIP] r5_full18_500g_v2 already completed"
    fi
  else
    echo "[SKIP] r5_full18_500g_v2: L18 stationary TB/NN not present on VM (${STAT_L18_TB}, ${STAT_L18_NN})"
  fi
}

case "$PHASE" in
  e5) phase_e5 ;;
  e6) phase_e6 ;;
  e7) phase_e7 ;;
  e8) phase_e8 ;;
  e9) phase_e9 ;;
  all)
    phase_e5
    phase_e6
    phase_e7
    phase_e8
    phase_e9
    ;;
esac

log_step "Completed phase '${PHASE}' successfully"
