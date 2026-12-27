#!/usr/bin/env bash
# Dec10 biased-seed pilot: 5M NNB L18 (gamma=0.955 line) seeded with the frozen
# NNB L19 champion boundary, then loop {clean distill -> dig teacher -> dig
# train + polish -> re-solve}. Recreates the Step 4.1 first-attempt bias in
# NNB to test whether the dig-teacher loop heals it faster than clean-only
# matched iteration (control arm tb1c). States0 is FROZEN across all solves
# so E[V(0)] stays comparable round-over-round.
#
# Usage: bash run_dec10_l19bound_nnb_l18_pilot.sh <stage>
# Stages: prep tb0 clean0 digsuite harvest0 dig0 polish0 eval0
#         tb1c eval1c tb1 eval1 clean1 harvest1 dig1 polish1 tb2 eval2
# Margins for tb1c/tb1/tb2 come from the prior train log:
#   m = max(3*valMAE, Messy p95), each rounded up to the nearest 0.01
# Pass them explicitly, e.g. MARGIN_TB1C=0.15 bash ... tb1c
# Env overrides: DANGER_EPS (clean stages, default 0.35), OUT_MARGIN (harvest, default 0.05),
# MARGIN_TB1C / MARGIN_TB1 / MARGIN_TB2 (solve stages).
# Each stage is resumable via a .done sentinel in $D/logs. FORCE=1 re-runs a stage and
# invalidates the stamps of all downstream stages (mixed-generation artifacts must not chain).

set -Eeuo pipefail

if [ -z "${IN_CAFFEINATE:-}" ] && command -v caffeinate >/dev/null 2>&1; then
  exec env IN_CAFFEINATE=1 caffeinate -ims bash "$0" "$@"
fi

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

D=experimental/das_tablebase/data/l18_nnb
mkdir -p "$D/logs"
L="$D/logs"

STATES0=experimental/das_tablebase/data/l18/nov28_18stat_nb_g975_5m_r2.states.bin
BND=experimental/das_tablebase/data/l19_nnb/dec4_19stat_nnb_g955_15m_r2_d10.nn.bin
BND_TB=experimental/das_tablebase/data/l19_nnb/dec4_19stat_nnb_g955_15m_r2.nnb.tb.bin

TB0=$D/dec10_18stat_nnb_l19bound_g955_5m_r0.nnb.tb.bin
CLEAN0=$D/dec10_18stat_nnb_l19bound_g955_5m_r0_clean.nn.bin
DIG_SUITE=$D/dec10_18stat_nnb_g955_5m_dig_suite_500.dig.bin
TEACHER0=$D/dec10_18stat_nnb_l19bound_g955_5m_r0_teacher.bin
DIG_TRAINED0=$D/dec10_18stat_nnb_l19bound_g955_5m_r0_dig.nn.bin
NN0=$D/dec10_18stat_nnb_l19bound_g955_5m_r0_polish.nn.bin
TB1C=$D/dec10_18stat_nnb_l19bound_g955_5m_r1c.nnb.tb.bin
TB1=$D/dec10_18stat_nnb_l19bound_g955_5m_r1.nnb.tb.bin
CLEAN1=$D/dec10_18stat_nnb_l19bound_g955_5m_r1_clean.nn.bin
TEACHER1=$D/dec10_18stat_nnb_l19bound_g955_5m_r1_teacher.bin
DIG_TRAINED1=$D/dec10_18stat_nnb_l19bound_g955_5m_r1_dig.nn.bin
NN1=$D/dec10_18stat_nnb_l19bound_g955_5m_r1_polish.nn.bin
TB2=$D/dec10_18stat_nnb_l19bound_g955_5m_r2.nnb.tb.bin

done_stamp() { [ -f "$L/$1.done" ] && [ "${FORCE:-0}" != "1" ]; }
mark_done() { touch "$L/$1.done"; }

STAGE_ORDER="prep tb0 clean0 digsuite harvest0 dig0 polish0 eval0 tb1c eval1c tb1 eval1 clean1 harvest1 dig1 polish1 tb2 eval2"
invalidate_downstream() { # <stage>: drop stamps of later stages (FORCE re-runs only)
  local past=0 s
  for s in $STAGE_ORDER; do
    if [ "$past" = "1" ]; then rm -f "$L/$s.done"; fi
    [ "$s" = "$1" ] && past=1
  done
  rm -f "$L"/dig_eval*.done "$L"/bench_*.done
}

# run_logged <stage> <logfile> <cmd...> — halt on any nonzero (solve rc 2/3
# included: TB is saved but downstream must not proceed).
run_logged() {
  local stage="$1" log="$2"; shift 2
  if done_stamp "$stage"; then echo "skip $stage (done)"; return 0; fi
  [ "${FORCE:-0}" = "1" ] && invalidate_downstream "$stage"
  echo "=== $stage -> $log ==="
  local rc=0
  "$@" >"$log" 2>&1 || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "FAIL $stage rc=$rc (see $log)" >&2
    exit "$rc"
  fi
  mark_done "$stage"
  echo "ok $stage"
}

TRAIN_COMMON=(--feature-version=3 --h1=192 --h2=64 --games=12000
  --max-decisions=600000 --val-decisions=15000 --val-weight=3.0
  --child-val-weight=3.0 --rank-weight=1.5 --huber-delta=0.25 --threads=8)
SOLVE_COMMON=(--play-mode=nnb --level=18 --rng=nes --gamma=0.955
  --discount-mode=line --policy-cache=disk --threads=8)

solve_stage() { # <stage> <out> <log> <extra solve args...>
  local stage="$1" out="$2" log="$3"; shift 3
  run_logged "$stage" "$log" ./build/solve_20row "${SOLVE_COMMON[@]}" \
    --in="$STATES0" --out="$out" "$@"
}

bench() { # <stage> <tb> <nn> <ply2:0|all>
  local stage="$1" tb="$2" nn="$3" ply2="${4:-0}"
  local ply2flag=""
  [ "$ply2" = "all" ] && ply2flag="--allout-ply2-top-k=all"
  # shellcheck disable=SC2086
  run_logged "$stage" "$L/$stage.log" ./build/benchmark_20row \
    --play-mode=nnb --mode=l18 --agent=tbnn --rng=nes --tb="$tb" --nn="$nn" \
    --games=2000 --seed=30000000 --max-lines=130 --out-margin=0.05 $ply2flag
}

dig_eval() { # <stage> <tb-scorer> <nn> <nn-only:0|1>
  local stage="$1" tb="$2" nn="$3" only="${4:-0}"
  # NN-only mode forbids --out-margin/ply2 flags (CLI rejects them), hence the swap.
  local extra=(--out-margin=0.05 --allout-ply2-top-k=all)
  [ "$only" = "1" ] && extra=(--nn-only)
  run_logged "$stage" "$L/$stage.log" ./build/dig_benchmark_20row \
    --mode=eval --dig="$DIG_SUITE" --tb="$tb" --nn="$nn" --seed=50000000 "${extra[@]}"
}

train_clean() { # <stage> <tb> <out> <seed>
  run_logged "$1" "$L/$1.log" ./build/train_nn_20row --tb="$2" --out="$3" \
    "${TRAIN_COMMON[@]}" --epochs=35 --lr=2e-3 --min-lr=1e-4 \
    --danger-eps="${DANGER_EPS:-0.35}" --seed="$4"
}

train_dig() { # <stage> <tb> <clean/guide+init> <teacher> <out> <epochs> <lr> <minlr> <frac> <seed>
  run_logged "$1" "$L/$1.log" ./build/train_nn_20row --tb="$2" \
    --init-nn="$3" --guide-nn="$3" --rollout-margin=0.05 \
    --out-of-tb-teacher="$4" --out-of-tb-frac="$9" \
    --out-of-tb-rank-source=bellman --out-of-tb-val-mod=12 \
    --out="$5" "${TRAIN_COMMON[@]}" --epochs="$6" --lr="$7" --min-lr="$8" \
    --seed="${10}"
}

harvest_stage() { # <stage> <tb> <nn> <out> <seed>
  run_logged "$1" "$L/$1.log" ./build/harvest_out_of_tb_teacher_20row \
    --tb="$2" --nn="$3" --out="$4" --num-decisions=12000 --seed="$5" \
    --tier2-ply3-k2=3 --out-margin="${OUT_MARGIN:-0.05}" --threads=8
}

case "${1:-}" in
  prep)
    run_logged prep "$L/prep.log" ./build/nnb_distill_check \
      --tb="$BND_TB" --nn="$BND" --n=20000
    ;;
  tb0)
    solve_stage tb0 "$TB0" "$L/solve_r0.log" \
      --boundary-nn="$BND" --boundary-margin=0.11 --boundary-scale=1.0 \
      --boundary-allow-cross-level
    ;;
  clean0) train_clean clean0 "$TB0" "$CLEAN0" 20000000 ;;
  digsuite)
    run_logged digsuite "$L/digsuite.log" ./build/dig_benchmark_20row \
      --mode=harvest --tb="$TB0" --nn="$CLEAN0" --out="$DIG_SUITE" \
      --num-positions=500 --seed=40000000 --out-margin=0.05 \
      --allout-ply2-top-k=all --allout-ply3-beam=4x4
    ;;
  harvest0) harvest_stage harvest0 "$TB0" "$CLEAN0" "$TEACHER0" 60000000 ;;
  # train_dig args: <stage> <tb> <init/guide> <teacher> <out> <epochs> <lr> <minlr> <frac> <seed>
  dig0) train_dig dig0 "$TB0" "$CLEAN0" "$TEACHER0" "$DIG_TRAINED0" 20 8e-4 4e-5 0.30 21000000 ;;
  polish0) train_dig polish0 "$TB0" "$DIG_TRAINED0" "$TEACHER0" "$NN0" 10 3.5e-4 1.5e-5 0.10 22000000 ;;
  eval0)
    dig_eval dig_eval0_nnonly "$TB0" "$NN0" 1
    dig_eval dig_eval0_hybrid "$TB0" "$NN0" 0
    bench bench_r0_clean1ply "$TB0" "$CLEAN0" 0
    bench bench_r0_1ply "$TB0" "$NN0" 0
    bench bench_r0_2ply "$TB0" "$NN0" all
    ;;
  tb1c)
    if ! done_stamp tb1c; then : "${MARGIN_TB1C:?set MARGIN_TB1C from clean0 train log}"; fi
    solve_stage tb1c "$TB1C" "$L/solve_r1c.log" --init="$TB0" \
      --boundary-nn="$CLEAN0" --boundary-margin="$MARGIN_TB1C" \
      --boundary-scale=1.0
    ;;
  eval1c)
    bench bench_r1c_1ply "$TB1C" "$CLEAN0" 0
    bench bench_r1c_2ply "$TB1C" "$CLEAN0" all
    ;;
  tb1)
    if ! done_stamp tb1; then : "${MARGIN_TB1:?set MARGIN_TB1 from nn0 polish log}"; fi
    solve_stage tb1 "$TB1" "$L/solve_r1.log" --init="$TB0" \
      --boundary-nn="$NN0" --boundary-margin="$MARGIN_TB1" \
      --boundary-scale=1.0
    ;;
  eval1)
    dig_eval dig_eval1_nnonly "$TB0" "$NN0" 1
    dig_eval dig_eval1_hybrid "$TB0" "$NN0" 0
    bench bench_r1_1ply "$TB1" "$NN0" 0
    bench bench_r1_2ply "$TB1" "$NN0" all
    ;;
  clean1) train_clean clean1 "$TB1" "$CLEAN1" 23000000 ;;
  harvest1) harvest_stage harvest1 "$TB1" "$CLEAN1" "$TEACHER1" 61000000 ;;
  dig1) train_dig dig1 "$TB1" "$CLEAN1" "$TEACHER1" "$DIG_TRAINED1" 20 4e-4 2e-5 0.15 24000000 ;;
  polish1) train_dig polish1 "$TB1" "$DIG_TRAINED1" "$TEACHER1" "$NN1" 20 3.5e-4 1.5e-5 0.10 25000000 ;;
  tb2)
    if ! done_stamp tb2; then : "${MARGIN_TB2:?set MARGIN_TB2 from nn1 polish log}"; fi
    solve_stage tb2 "$TB2" "$L/solve_r2.log" --init="$TB1" \
      --boundary-nn="$NN1" --boundary-margin="$MARGIN_TB2" \
      --boundary-scale=1.0
    ;;
  eval2)
    bench bench_r2_1ply "$TB2" "$NN1" 0
    bench bench_r2_2ply "$TB2" "$NN1" all
    ;;
  *)
    echo "usage: $0 <prep|tb0|clean0|digsuite|harvest0|dig0|polish0|eval0|tb1c|eval1c|tb1|clean1|harvest1|dig1|polish1|tb2|eval2>" >&2
    exit 2
    ;;
esac
