# DAS + QuickTap 18-Frame Real-Time (`das_qt_rt18`) Unified `u230` Plan

**Date:** December 30, 2026  
**Status:** Paused after Phase 5 regression & strict A/B audit (live server reverted to Phase 4 `P4_EI1 + dd_v2`; future NN iteration governed by [nn_hard_rules.md](../nn_hard_rules.md))  
**Target Regime:** Unified 0 → 230 lines (`start_level = 18`, progressive NES levels 18 → 28, `max_lines = 230`) + stationary Level 29 killscreen seam (`l29_dasqt_rc_s_seam_xgrav/free/latest.pt`), under 18-frame reaction-time DAS + QuickTap physics (`das_qt_rt18`).  
**Target Backbone:** `rc_s` (`ConvRowTransformer`, 623,496 parameters, `global_dim = 6`, `--das-encoding none`, 256 HL-Gauss bins over [−16.35, 83.49]) paired with a frozen `18f` `DeltaDasNet` (`xs2`, 141,070 parameters).  
**Target Hardware:** Apple Silicon MPS float32 (MacBook Air M5 16 GB), C++ `.dylib` via `ctypes`.

**Glossary & Companion References:**
- [shared_glossary.md](../shared_glossary.md) — Shared NES Tetris, neural network, and RL terms (DAS, NNB, NB, TRT, OOD, SE).
- [nn_universal_strategy.md](../nn_universal_strategy.md) — Universal zero-tablebase training strategy (Route 4A offline `V2_diff` distillation remains primary).
- [mistakes_and_learnings.md](../mistakes_and_learnings.md) — Prior training, boundary, and measurement failure modes.
- [completed_2026-12-30_dasqt_north_stars_1_2_3_plan.md](completed_2026-12-30_dasqt_north_stars_1_2_3_plan.md) — Completed DAS + QuickTap NNB foundation (`V_full`, `DeltaDasNet` `mix24k` tuning, `--actor-fp16-trunk`).
- [time_estimation.md](../time_estimation.md) — Same-host throughput reference and ±25% ETA scoreboard.

**Local Abbreviations:** **QT** (QuickTap); **RT** (Reaction Time, specifically 18-frame reaction time); **CRN** (Common Random Numbers paired-differential rollouts); **Teq** (Tetris-equivalent score units at Level 18: 22,800 points per Tetris).

---

## 1. Core Design Premises

1. **`18f` RT is strictly 2-ply (shelve 1-ply per-piece sibling supervision):**
   - Prior tests showed that learning the consequences of move search at 1-ply (distinguishing sibling lock `c_S` vs. `c_Z` per next piece) is too much for a 1-ply network — even with direct per-piece sibling supervision (`--piece-diff-weight`), 1-ply only captured ~10–20% of true sibling differences.
   - Therefore, we do **not** run a `--piece-diff-weight` 1-ply A/B or blind 1-ply `18f` RL. Anytime 18-frame reaction time needs to matter (benchmarking, capturing real `18f` low-DAS states, or generating `18f` training data), we use **2-ply search** so ply 2 explicitly resolves how each revealed `p_1` fits each candidate lock!
2. **Zero 1-ply pruning (`k1 = 0` unpruned `2ply_all_nnb` is canonical):**
   - Because the winning frame-18 move is frequently an unintuitive temporary overhang, floating setup, or tuck that is immediately cleared/resolved by the revealed next piece, **any** 1-ply pruning drops real frame-18 winners before ply 2 sees them. Phase 2.3A/2.3B empirically confirmed this on 32 paired games: `k1 = 8` (−27.1k), `k1 = 12` (−19.0k), and even `k1 = 20` (−26.0k) all trailed unpruned `k1 = 0` (**1,279,659 ± 11,462**, 79.92% TRT).
   - Meanwhile, **`ply2_mode = "nnb"`** (expanding ~22 `das_qt` locks for `p_1` at ply 2) statistically tied `ply2_mode = "rt18"` (+3.0k ± 12.2k, z = +0.24 at `k1 = 12`) at **~2× the speed**, making **exact unpruned `k1 = 0` with `ply2_mode = "nnb"` (`2ply_all_nnb`, ~48 ms/move, ~48 min / 100 games on Air M5 `--fp16-trunk`)** our canonical `18f` 2-ply search, harvest, and shootout policy — with zero 1-ply pruning.
3. **Strong converged starting net already on disk:**
   - **NNB Goal 2 `V_full`** (`experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/c9/latest.pt`): `rc_s`, 623,496 parameters, `global_dim = 6`, `das_encoding = "none"`, 256 bins [−16.35, 83.49], `seam_ckpt = l29_dasqt_rc_s_seam_xgrav/free/latest.pt` (`seam_max_teq = 15.789`). Already converged on NNB (**1,155,820 ± 10,111** `2ply_k5`, stitched with Level 29+ on seed 91,020,014) and DAS-aware through `FactorizedDasModel` — a strong starting baseline for immediate zero-shot `18f` 2-ply evaluation!
   - **Prior `u230` `das_qt_rt18` 1-ply reference** (`u230_rt18_warm_rc_m_c9/c9/latest.pt`): `rc_m`, `scalar1`, 160 bins, no seam — **1,056,476 ± 6,323** raw 0 → 230 (500-game 1-ply, seed 91,000,000; `surv230 = 76.6%`, TRT 67.25%, `lowD = 12.38%`).
4. **Level 29 killscreen seam physics check:**
   - Direct probe of `selfplay_env.cpp` confirmed that at Level 29 (1G = 1 row/frame), every board with stack height H ≥ 2 locks within 18 frames with zero post-RT branching — `das_qt_rt18` generates the **exact same** candidate and plan counts as NNB `das_qt` (25.1 / 25.1 / 21.4 moves at H = 2, 4, 8). Stationary Level 29 `das_qt` seam `l29_dasqt_rc_s_seam_xgrav/free/latest.pt` is physically compatible with `das_qt_rt18` (verified empirically in Phase 2).
   - *Telemetry note:* `das::AdjEdge` does not store quicktap/wall-charge move flags, so `emitCand` passes `0U` for `moveFlags` in `das_qt_rt18` mode (`qt_move_pct` / `wall_charge_pct` print `0.0%` while quicktaps remain fully active in `searchRt`).

---

## 2. Four-Phase Execution Plan

### Phase 1 — `das_qt_rt18` Shared & 2-Ply Plumbing, Unit Tests & 3-Reviewer Code Audit

**Phase 1A — Shared `das_qt_rt18` + `V_full` + `fp16` + CRN Plumbing *(drafted in working tree)*:**
1. `experimental/tabula_rasa_pilot/selfplay_env.cpp`: Add read-only `tr_env_get_cur_pieces` so `18f` CRN rollouts bootstrap surviving arms on the exact realized `nextPiece` reacted to at frame 18.
2. `experimental/tabula_rasa_pilot/train_pilot.py`: Bind `get_cur_pieces()`, and allow stationary Level 29+ `das_qt` seams on `das_qt_rt18` callers via `SeamPayoutEvaluator.is_compatible_input_speed()`.
3. `experimental/tabula_rasa_pilot/run_multi_arm.py`: Unify `search_model` selection in `step_tick` and lift `das_qt_rt18` guards for `--das-encoding none` + `--delta-das-ckpt`, `--actor-fp16-trunk`, `--frozen-actor-ckpt`, and live `--dead-cand-max-per-tick`.
4. `experimental/tabula_rasa_pilot/harvest_crn_das_anchor.py`: Add `das_qt_rt18`, `V_full` / `FactorizedDasModel` (plus zero-penalty Pass-0 wrapper), `--eval-input-speed`, `--allow-cross-speed-delta-das`, and `--fp16-trunk` support.

**Phase 1B — Exact `18f` RT 2-Ply Search & Harvesting:**
1. **C++ engine (`experimental/tabula_rasa_pilot/selfplay_env.cpp`):**
   - Add batched ply-2 RT-18 expansion & reduction (`tr_env_expand_2ply_rt18`, `tr_env_reduce_2ply_rt18`) taking an explicit list of `(game_idx, cand_idx, next_piece)` triples — supporting both **`ply2_mode = "nnb"`** (fast NNB ply-2 placement of `p_1`, ~22 moves/pair) and **`ply2_mode = "rt18"`** (exact RT-18 ply-2 plans for `p_1`, ~43 locks/pair):
     $$V_{\text{2ply,rt18}}(b', d', p_1) = \max_{\pi_2 \in \text{Plans}_{\text{rt18}}(b', p_1, d')} \mathbb{E}_{p_2 \mid p_1} \left[ \max_{c_2 \in E(\pi_2)} \left( r(c_2) + V(b''(c_2), p_2, d''(c_2)) \right) \right]$$
   - Plugging the resulting `V_2ply(c_1, p_1)` table back into ply-1 `tr_env_score_rt_plans` scores every pre-RT plan `π_1` with exact 2-ply lookahead on every frame-18 adjustment branch!
2. **Python search & harvesting (`deep_search.py`, `harvest_2ply_7head.py`, `harvest_crn_das_anchor.py`):**
   - Wire `das_qt_rt18` 2-ply evaluation into `deep_search.py` (with exact `(rows, lines, level, das)` dedup, `--fp16-trunk`, `FactorizedDasModel`, Level 29 seam, `ply2_mode ∈ {"nnb", "rt18"}`, and **wide `k1` / per-piece top-`k_p` union** + unpruned `k1 = 0` mode).
   - Wire `das_qt_rt18` 2-ply into `harvest_2ply_7head.py` (saving exact 7-head `V_2ply(b', d', p_1)` targets + optional `--save-low-das-npz` capture of real `18f` 2-ply `d < 15` states).
   - Wire optional `--search-mode 2ply` into `harvest_crn_das_anchor.py` so Phase 3 can compare 1-ply vs. 2-ply `18f` CRN rollouts cleanly.
3. **Compile, Unit Tests & 3-Reviewer Code Panel:**
   - Compile cleanly (`-Wall -Wextra -Werror`) and run `selfplay_env_test.cpp` (including brute-force parity tests for `tr_env_expand_2ply_rt18` / `tr_env_reduce_2ply_rt18`).
   - Run Python unit tests (`test_das_free_vfull.py`, `test_crn_das_anchor.py`, `test_deep_search.py`, `test_multi_arm.py`, `test_train_pilot.py`).
   - Pass mandatory 3-reviewer read-only code panel (**Logic**, **Perf & Scale**, **Readability**) and resolve all HIGH/MEDIUM findings before Phase 2.

### Phase 2 — Zero-Shot `18f` 2-Ply Benchmark, Pruning / `ply2_mode` Calibration & Real `18f` Capture
1. **L29 Seam Parity Check (~1 minute):** Paired 500-game stationary Level 29 eval (`das_qt` vs. `das_qt_rt18`) on `l29_dasqt_rc_s_seam_xgrav/free/latest.pt`.
2. **Air M5 Throughput & `--fp16-trunk` Parity Slices (~3–5 minutes):** Measure `rc_s` `das_qt_rt18` speeds across `ply2_mode ∈ {"nnb", "rt18"}` and pruning widths (`k1 = 0` unpruned vs. `k_p` / `k1`), and record exact rates in [time_estimation.md](../time_estimation.md).
3. **Zero-Shot `u230` `18f` 2-Ply Evaluation of Converged NNB Goal 2 `V_full` (+ NNB `DeltaDasNet` temporary baseline, stitched with Level 29+):**
   - Measure pruning regret (`k_p` / `k1` vs. unpruned `k1 = 0`) and `ply2_mode = "nnb"` vs. `"rt18"` on paired games to lock in the best zero-regret `18f` 2-ply search config.
   - Run 100-game paired `u230` `18f` 2-ply baseline (comparing against NNB `2ply_k5` ~1,156k and `18f` 1-ply), recording `surv130/220/229/230`, TRT, `lowD%`, and the exact **NNB → `18f` value-scale gap** (`realized 18f 2-ply return − V_NN(L0)`).
4. **Capture Real `18f` 2-Ply `d < 15` States:** Collect ≥ 12,000 unique real `d < 15` boards from `18f` 2-ply gameplay for Phase 3.

### Phase 3 — `18f` `mix24k` `DeltaDasNet` (MSE vs. Huber β = 1.0)
1. **Quick 500-Base 1-Ply vs. 2-Ply CRN Spot-Check (~2–3 minutes):** Verify whether 2-ply `18f` CRN rollouts materially differ from 1-ply `18f` CRN rollouts on `d = 5 / d = 10` low-DAS penalty targets, and pick the best fidelity/speed rollout mode.
2. **3-Reviewer Pre-Flight Audit** before launching the full `mix24k` harvest.
3. **Harvest 50/50 `mix24k` CRN Dataset:** 12,000 height-weighted + 12,000 real `18f` 2-ply `d < 15` boards (`5, 10 vs 15`, M = 28, K = 12, `--fp16-trunk`, Level 29 seam attached; anchor ETA on a 1% slice first).
4. **Train & Promote `18f` `DeltaDasNet`:** Winning NNB recipe (`xs2`, 141k params, `beta = 4.0`, `bias_init = -2.0`, `lr = 1.5e-3`, `wd = 2e-2`, 25 epochs, batch size 256), comparing **Plain MSE** vs. **Huber β = 1.0** on base-disjoint held-out val (height-weighted + real `18f` slices) and paired `18f` 2-ply evaluation against the temporary NNB `DeltaDasNet`.

### Phase 4 — Adapt `V_full` to `18f` 2-Ply Play & Final Held-Out Shootout
Use Phase 2's measured value-scale gap and Phase 3's promoted `18f` `DeltaDasNet` to adapt `rc_s` `V_full` (`global_dim = 6`, `--das-encoding none`, stitched with Level 29 seam) directly to `18f` 2-ply board values and trajectories (no `--piece-diff-weight` 1-ply experiment):
1. **Route 4A `18f` 2-Ply Harvest + `V2_diff` Distillation (`diff_weight = 3.0`, `piece_diff_weight = 0.0`):**
   - After 3-reviewer pre-flight, harvest 320 clean + danger games (`200 clean + 120 danger`, unpruned `k1 = 0`, `ply2_mode = "nnb"`, `--max-record-cands 12`, `--fp16-trunk`, saving pure `k1 = 0` real `d < 15` states via `--save-low-das-npz`) from NNB Goal 2 `V_full` + promoted `18f` `DeltaDasNet` v1.
   - Distill `rc_s` `V_full` via `distill_2ply.py` warm-started from NNB Goal 2 `V_full` (`--init-ckpt .../c9/latest.pt --allow-cross-speed-init`, `--k-pad 12`, 10 epochs / ~37k–40k optimizer steps, `lr = 1.0e-4 → 1.0e-5`, `--anchor-weight 0.10` with a strictly physics-invariant 100%-instant-spawn-death dead anchor) so `V_full` adapts cleanly to `18f` 2-ply board distributions and sibling ranking (`V2_diff`) while preserving 0.0% DAS inversions via `DeltaDasNet`.
2. **Scale-Alignment Pass & `DeltaDasNet` Retune (Required Given Phase 2's +10.15 Teq NNB → `18f` Scale Gap):**
   - Phase 2 measured a **+10.15 Teq** (+231k) gap between NNB `V_NN(L0)` (45.98 Teq) and realized `18f` 2-ply return (56.13 Teq). Because a fatal low-DAS drop has true penalty equal to `V_full(b, d=15)`, shifting `V_full` upward by ~10 Teq shifts fatal low-DAS deltas upward by the same amount!
   - Therefore: (a) run Phase 3 `18f` `DeltaDasNet` on the current NNB `V_full` scale first so Phase 4's `18f` 2-ply harvests/trajectories are `18f`-DAS-aware, (b) adapt `V_full` to `18f` 2-ply play & close the +10 Teq value-scale gap (via Route 4A `k1 = 0` `V2_diff` distillation + multi-step scale alignment / iterative `k1 = 0` `18f` returns), and (c) **re-harvest and retune `18f` `DeltaDasNet`** against the scale-aligned `18f` `V_full` (on `k1 = 0` real `d < 15` states) so fatal low-DAS penalties match the shifted `18f` value scale cleanly.
3. **Final Held-Out Paired Confirmation (Strictly `latest.pt`):**
   - Paired 100-game (expanding to 300-game once in champion range) `18f` 2-ply shootout stitched with Level 29+ on fresh held-out seeds (vs. zero-shot NNB `V_full` + NNB `DeltaDasNet` and vs. zero-shot NNB `V_full` + `18f` `DeltaDasNet`), plus full OOD/dead/Seam-Honesty audits.

---

## 3. Master Progress Checklist

- [x] Finalize 4-phase **2-ply-only** `das_qt_rt18` plan (`rc_s`, unified `u230` + Level 29 seam, starting from converged NNB Goal 2 `V_full`)
- [x] **Phase 1A:** Complete shared `das_qt_rt18` plumbing (`selfplay_env.cpp`, `train_pilot.py`, `run_multi_arm.py`, `harvest_crn_das_anchor.py`)
- [x] **Phase 1B:** Implement `18f` RT 2-ply expansion & reduction (`ply2_mode ∈ {"nnb", "rt18"}`, per-piece `k_p` / `k1` / `k1 = 0` unpruned) in `selfplay_env.cpp`, `deep_search.py`, `harvest_2ply_7head.py`, `distill_2ply.py`, and optional 2-ply CRN + C++/Python parity tests
- [x] **Phase 1 Review:** 3-reviewer code panel (**Logic**, **Perf & Scale**, **Readability**) + fresh confirmation panel & final sign-off (**PASS**, 0 HIGH / 0 MEDIUM); `selfplay_env_test` (`-Wall -Wextra -Werror`) and all 9 Python test suites passing
- [x] **Phase 2:** L29 seam parity check, Air M5 2-ply throughput & `fp16` parity slices (`time_estimation.md`), zero-shot NNB Goal 2 `V_full` `18f` 2-ply benchmark (`k1 = 0` vs. pruned, `"nnb"` vs. `"rt18"` ply-2, scale-gap measurement), and real `18f` 2-ply `d < 15` capture (14,938 unique disjoint boards on seed 81,000,000)
- [x] **Phase 3:** 1-ply vs. 2-ply CRN spot-check + 3-reviewer pre-flight + `18f` `mix24k` CRN harvest (`hw12k` 8.9m + `real12k` 8.8m) + `DeltaDasNet` v1 training (`delta_das_18f_v1_xs2_huber1_mix24k_ep25.pt` promoted over MSE on held-out base-disjoint val)
- [x] **Phase 4:** 3-reviewer pre-flight + fresh Stage 4B review + Route 4A unpruned `k1 = 0` 320-game `18f` 2-ply harvest + warm-start `EI1` `V_full` distillation (`latest.pt`, 10/10 OOD pass) + `DeltaDasNet` v2 (`mix24k` on pure `k1 = 0` states) + 150-game paired unpruned `k1 = 0` shootout (Baseline vs. Phase 4 Champion)

---

## 4. Phase Logs & Quantitative Results

### Phase 1 — Shared & 2-Ply `das_qt_rt18` Plumbing & Code Review Sign-Off

- Implemented batched C++ RT-18 2-ply expansion (`tr_expand_boards_all7_rt18`), CSR plan reduction (`tr_reduce_rt18_slots`), masked plan scoring (`tr_env_score_rt_plans_masked` with `-1e9` sentinel and non-negative continuation clamping), `tr_env_get_cur_pieces`, `tr_env_get_rt_plan_best_cands`, and `tr_env_mark_done` in `experimental/tabula_rasa_pilot/selfplay_env.cpp`.
- Added board-only deduplicated inference (`infer_all7_values_dedup` with static CPU bucket-padding and pipelined base + `DeltaDasNet` execution), `FactorizedDasModel` / `ZeroPenaltyDasWrapper` / `--fp16-trunk` / L29 seam compatibility, exact `das_qt_rt18` 2-ply search (`ply2_mode ∈ {"nnb", "rt18"}`, min-regret per-piece pruning + `k1 = 0` unpruned), joint Arm A/B 1-ply CRN dedup with realized-`nextPiece` bootstrapping, RT-18 2-ply harvesting (`--max-record-cands`, `--save-low-das-npz`), and `distill_2ply.py` full-DAS validation subsetting.
- **Verification & Review Sign-Off:** Clean `-Wall -Wextra -Werror` compilation of `selfplay_env.cpp` + `selfplay_env_test`, full 9-suite Python verification (including brute-force `rt18`/`nnb` + Level 29 seam parity and CLI E2E subprocess smokes in `test_rt18_2ply.py`), and independent 3-reviewer code audit (**Logic**, **Perf & Scale**, **Readability**) plus fresh confirmation & final sign-off (**PASS**, 0 HIGH, 0 MEDIUM). Committed as `8151383`.

### Phase 2 — Seam Parity, Air M5 Throughput Slices & Zero-Shot `18f` 2-Ply Calibration

- **Step 2.1 — Stationary Level 29 Seam Parity (500 paired games, seed 91,029,000):**
  - `das_qt`: **44,275 ± 1,279** (median 42,600, 17.98 lines, 14.11% TRT, 30.01% lowD, 13.7s).
  - `das_qt_rt18`: **43,313 ± 1,267** (median 40,800, 18.20 lines, 12.92% TRT, 30.53% lowD, 13.5s).
  - Paired Δ (`rt18 − nnb`): **−962 ± 1,155** (z = −0.83), with 293/500 exact identical games — confirming `l29_dasqt_rc_s_seam_xgrav/free/latest.pt` is fully compatible with `das_qt_rt18`.
- **Step 2.2 — `--fp16-trunk` Parity & Air M5 Throughput Slices (8 games × 150 pieces, `u230` + L29 seam):**
  - `V_NN(L0, empty, d=16)` on NNB Goal 2 `V_full`: **45.982 Teq** (**1,048,396** points).
  - `fp32` vs. `--fp16-trunk` across 480 `das_qt_rt18` decisions: V7 `max_abs = 0.06727` (`mean_abs = 0.002715` Teq), PlanQ `max_abs = 0.01798`, **99.79% top-1 plan agreement**, mean regret **0.000000 Teq** (`max = 0.00001` Teq).
  - Measured Air M5 throughput (flat 3.2–3.3 GB MPS driver RAM; recorded in [time_estimation.md](../time_estimation.md)):
    - `1ply_fp16`: 0.74 ms/move (31.2k uniq boards/s, dedup 2.37×, ~0.7 min / 100 games)
    - `2ply_k8_nnb`: 9.65 ms/move (79.2k uniq boards/s, 765 uniq/move, ~9.0 min / 100 games)
    - `2ply_k12_nnb`: 14.70 ms/move (71.2k uniq boards/s, 1,046 uniq/move, ~13.7 min / 100 games)
    - `2ply_k16_nnb`: 18.64 ms/move (70.1k uniq boards/s, 1,307 uniq/move, ~17.4 min / 100 games)
    - `2ply_all_nnb` (`k1 = 0`): 48.65 ms/move (78.4k uniq boards/s, 3,813 uniq/move, ~45.4 min / 100 games)
    - `2ply_k8_rt18`: 19.07 ms/move (40.3k uniq boards/s, 769 uniq/move, dedup 3.94×, ~17.8 min / 100 games)
    - `2ply_k12_rt18`: 26.18 ms/move (40.0k uniq boards/s, 1,048 uniq/move, dedup 4.31×, ~24.4 min / 100 games)
    - `2ply_all_rt18` (`k1 = 0`): 120.10 ms/move (35.0k uniq boards/s, 4,208 uniq/move, dedup 5.00×, ~112 min / 100 games)
  - *Key finding:* `ply2_mode = "rt18"` produces almost identical unique board counts to `"nnb"` (769 vs. 765 at `k1 = 8`, 1,048 vs. 1,046 at `k1 = 12`) thanks to board-only dedup (3.94×–5.00×), yet runs ~2× slower because C++ `searchRt` is single-threaded and RT-18 adjustment locks trigger `DeltaDasNet` on ~58% of unique boards vs. ~8% for NNB.
- **Step 2.3A — 32-Game Paired Zero-Shot `18f` 2-Ply Calibration (seed 91,020,014, NNB Goal 2 `V_full` + temporary NNB `DeltaDasNet` + L29 seam, `--fp16-trunk`):**

  | Config (32 paired games) | Full Proxy Mean ± SE *(Median)* | Raw 0 → 230 | `surv230` | TRT | `lowD` | Scale Gap (`− V_NN(L0)`) | Paired Δ vs. `1ply` | Paired Δ vs. `2ply_all_nnb` | Wall Time |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | `1ply` *(100g ref: 1,077,116 ± 12,860)* | 1,070,262 ± 24,983 *(1,074,543)* | 1,045,814 | 87.5% | 66.56% | 5.86% | +0.96 Teq | — | −209,398 ± 26,338 | 0.21m |
  | `2ply_k8_nnb` | 1,252,535 ± 13,854 *(1,256,748)* | 1,225,412 | **96.9%** | 79.14% | 15.93% | +8.96 Teq | +182,273 ± 25,664 (z = +7.10, 29/3) | −27,125 ± 12,675 (z = −2.14) | 3.24m |
  | `2ply_k12_nnb` | 1,260,648 ± 14,713 *(1,265,524)* | 1,228,049 | **96.9%** | 79.05% | 16.53% | +9.31 Teq | +190,387 ± 25,892 (z = +7.35, 31/1) | −19,011 ± 10,415 (z = −1.83) | 4.60m |
  | `2ply_k12_rt18` | 1,263,624 ± 14,589 *(1,274,307)* | 1,230,194 | **96.9%** | 78.91% | 16.64% | +9.44 Teq | +193,362 ± 29,023 (z = +6.66, 30/2) | −16,035 ± 10,458 (z = −1.53) | 8.91m |
  | **`2ply_all_nnb` (`k1 = 0`)** | **1,279,659 ± 11,462** *(**1,287,011**)* | **1,246,396** | **96.9%** | **79.92%** | 16.77% | **+10.15 Teq** | **+209,398 ± 26,338** (z = +7.95, **32/0**) | **LEADER** | 23.93m *(~16.3m active)* |

  - **Key takeaways:**
    1. **2-ply unlocks +209,398 points (32–0 sweep, z = +7.95)** over 1-ply on the exact same zero-shot NNB `V_full` model, jumping TRT from 66.56% to **79.92%** and `surv230` from 87.5% to **96.9%** (exceeding NNB `2ply_k5` 1,155.8k by +124k!).
    2. **Ply-1 pruning matters much more than `ply2_mode`:** `2ply_k12_rt18` vs. `2ply_k12_nnb` is only **+2,976 ± 12,150** (z = +0.24) at ~2× cost, whereas widening ply-1 from `k1 = 8` → `k1 = 12` → `k1 = 0` (`ALL`) under fast `ply2_mode = "nnb"` recovers **+27,125** points (confirming that 1-ply Q cannot reliably rank frame-18 specialist locks before ply 2).
    3. **Huge NNB → `18f` value-scale gap (+10.15 Teq / +231k points)** and **3× higher `lowD` exposure (16.77% vs. ~4.5% in NNB)** — strongly motivating both Phase 3 (`18f` `DeltaDasNet` on real `18f` 2-ply `d < 15` states) and Phase 4 (`V_full` adaptation + multi-step scale alignment + post-shift `DeltaDasNet` retune).
- **Step 2.3B & 2.4 — 100-Game Zero-Shot `2ply_k20_nnb` Baseline & Disjoint Real `18f` 2-Ply Capture (50.9 min total):**
  - **100-game `2ply_k20_nnb` (seed 91,020,014, 25.85 min, 26.37 ms/move, 60.3k uniq boards/s):** **1,243,853 ± 9,058** full proxy (median 1,254,959, raw 0 → 230 1,210,805), `surv230 = 93.0%`, TRT 77.78%, `lowD = 17.15%`, scale gap +8.57 Teq. First-32 slice scored 1,253,647 ± 23,221 (still −26.0k below unpruned `k1 = 0` 1,279,659, confirming **zero 1-ply pruning (`k1 = 0`) is mandatory** for NB/RT formats).
  - **150-game disjoint `d < 15` capture (seed 81,000,000, `2ply_k12_nnb`, 25.04 min, 16.96 ms/move):** Scored 1,258,021 ± 5,437 (`surv230 = 94.7%`, TRT 78.48%, `lowD = 16.91%`) and saved **14,969** (**14,938 unique**) real `18f` 2-ply `d < 15` boards to `experimental/tabula_rasa_pilot/runs/2026-12-31_rt18_phase2/real_18f_2ply_lowdas_s81m.npz` (`d ≤ 5`: 11,073 / 74.0%, `6 ≤ d ≤ 9`: 737 / 4.9%, `10 ≤ d ≤ 14`: 3,159 / 21.1%; L18: 7,564, L19–28: 7,405).

### Phase 3 — `18f` `mix24k` `DeltaDasNet` v1

- **Step 3.1 — 1-Ply vs. Unpruned 2-Ply (`k1 = 0`, `nnb`) `18f` CRN Spot-Check (80 `H ≥ 10` real `18f` boards, M = 8):**
  - `d = 10` (399 heads): 1-ply 0.0332 vs. 2-ply 0.0336 Teq (diff +0.0004, MAE 0.0121, r = 0.929).
  - `d = 5` (399 heads): 1-ply 0.0523 vs. 2-ply 0.0535 Teq (diff +0.0012, MAE 0.0179, r = 0.882).
  - 1-ply ran 83× faster (20.8s per 500 bases at M = 28) with 3–6× fewer positive-delta inversions; locked `--search-mode 1ply --eval-input-speed das_qt_rt18 --fp16-trunk` after 3-reviewer pre-flight sign-off (0 HIGH).
- **Step 3.2 — Full 50/50 `mix24k` `18f` CRN Harvest (`5, 10 vs 15`, M = 28, K = 12, L29 seam):**
  - `hw12k` (`crn_18f_u230_vfull_hw12k_5_10_15_m28_k12.npz`): 8.9 min (24,000 rows, 98.7% obs, 82.2% merge, 93.4% rec, 0.0% trunc, `deadA = 11,495`).
  - `real12k` (`crn_18f_u230_vfull_real12k_5_10_15_m28_k12.npz`): 8.8 min (24,000 rows, 98.6% obs, 93.1% merge, 96.8% rec, 0.0% trunc, `deadA = 517`).
  - Merged base-disjoint `mix24k` (`crn_18f_u230_vfull_mix24k_5_10_15_m28_k12.npz`): 23,998 unique bases (47,996 rows; 2 overlap bases dropped).
- **Step 3.3 — `xs2` `DeltaDasNet` v1 Training (25 ep, bs 256, lr 1.5e-3, wd 2e-2, held-out base-disjoint val 3,599 bases):**
  - **Plain MSE (`delta_das_18f_v1_xs2_mse_mix24k_ep25.pt`, 21.3s):** `d = 10` MAE 0.0703, RMSE 0.4444, bias −0.0055, FP 11.1%, inv 0.0%; `d = 5` MAE 0.1231, RMSE 0.6207, bias −0.0236, FP 14.8%, inv 0.0% (`real18f` `d = 5` MAE 0.0227, RMSE 0.2003, FP 6.8%).
  - **Huber β = 1.0 (`delta_das_18f_v1_xs2_huber1_mix24k_ep25.pt`, 20.3s — PROMOTED):** `d = 10` **MAE 0.0615** (−12.5%), **RMSE 0.4369**, bias −0.0187, **FP 9.0%**, inv 0.0%; `d = 5` **MAE 0.1141** (−7.3%), **RMSE 0.5946** (−4.2%), bias −0.0346, FP 16.8%, inv 0.0% (`real18f` `d = 5` MAE 0.0250, **RMSE 0.1899**, FP 10.3% vs. NNB `DeltaDasNet` MAE 0.0253, RMSE 0.1932, FP 13.3%).

### Phase 4 — Unpruned `k1 = 0` `EI1` Distillation, `DeltaDasNet` v2 & 150-Game Paired Shootout

- **Pre-Flight Review & Dead-Anchor Remediation:**
  - Three independent read-only pre-flight reviewers caught two high-impact issues before launch:
    1. Reusing `merged_crn_plus_dead_ood_u230.npz` under `--anchor-dead-only` + full-DAS filtering collapsed to 790 rows containing 251 noisy NNB burst-rollout boards (860 genuinely alive heads, including clean-well L18 boards with `init_vfull` up to 29.80 Teq stamped 0.0). We built a strictly C++-physics-verified instant-spawn-death anchor (`experimental/tabula_rasa_pilot/runs/2026-12-31_rt18_phase4/clean_instant_dead_anchor_rt18_u230.npz`: 582 unique boards, 3,920 heads — 3,911 immediate spawn collisions and 9 guaranteed 1-move deaths, 0 alive or reward-bearing heads in either `das_qt_rt18` or `das_qt`, 0 overlap with the 347 held-out OOD val boards) and lowered `--anchor-weight` to 0.10.
    2. With `--k-pad 12`, 16 epochs would run ~60k optimizer steps (~47 min soaked); we adjusted Stage 4B to 10 epochs (~41.6k steps, ~30 min soaked). A fresh independent reviewer signed off **PASS** (0 HIGH) on the revised anchor and Stage 4B command.
- **Stage 4A — 320-Game Unpruned `k1 = 0` `EI1` Harvest (`h_rt18_u230_ei1_k0_nnb_320g.npz`, 218.2 MB, 163.3 min):**
  - Harvested 200 clean + 120 danger games from NNB Goal 2 `V_full` (`c9/latest.pt`) + Phase 3 `delta_das_18f_v1_xs2_huber1_mix24k_ep25.pt` + Level 29 seam under exact unpruned `k1 = 0`, `ply2_mode = "nnb"`, `--max-record-cands 12`, `--fp16-trunk`, `seed = 20261260`.
  - Evaluated 666.1M unique boards (1.606B raw, 2.412× dedup) at a sustained 67,978 unique boards/s, recording 2,223,055 boards across 185,484 decisions (`disagree = 6.72%`, H ≥ 12: 20.68%, H ≥ 14: 6.54%).
  - Clean 200-game teacher score: **1,245,925 ± 9,574** full proxy (raw 0 → 230 1,212,963 ± 9,178, `surv230 = 94.0%`, TRT 78.92%).
  - Simultaneously saved **35,296** (**35,212 unique**) pure `k1 = 0` real `18f` `d < 15` states (`real_18f_k0_lowdas_ei1.npz`: L18 17,421, L19+ 17,875, H ≥ 10: 14,656) at zero extra wall-clock cost.
- **Stage 4B — Warm-Start `EI1` `V_full` Distillation (`2026-12-31_rt18_u230_ei1_k0_v2diff_vfull/latest.pt`, 27.9 min):**
  - Warm-started `rc_s` (`global_dim = 6`, `--das-encoding none`) from NNB Goal 2 `V_full` (`--allow-cross-speed-init`) for 10 epochs (41,630 steps @ 36.7–38.1 ms/opt, `diff_weight = 3.0`, `piece_diff_weight = 0.0`, `lr = 1.0e-4 → 1.0e-5`, `clean_instant_dead_anchor_rt18_u230.npz` at `w = 0.10, b = 32`).
  - Clean monotonic convergence through epoch 10 (`latest.pt`): `val_v7` 0.1353 → **0.1268** (−6.3%), `sib_mae` 0.0482 → **0.0400** (−17.0%), `close_sib` 0.0232 → **0.0210**, `top1` 92.94% → **93.35%**, 2-ply disagreement recovery `dis` 12.74% → **31.24%** (+18.5 percentage points), mean regret 0.00200 → **0.00178**, `val_anc = 0.0144`.
  - **OOD, Held-Out Dead & Scale Audits (PASS):** 10/10 epochs passed canonical OOD probes across L0, L60, L130, and L190; on 455 completely unseen held-out instant-dead heads (67 boards), `latest.pt` scored mean 0.0158 and p95 **0.0234** (tighter p95 than init's 0.0257). Empty-board `V_full(L0)` stayed at **46.019 Teq** (+0.037 Teq vs. init 45.982 Teq), confirming 1-step offline Bellman leaves the +9.3 Teq NNB → `18f` scale gap intact.
  - 100-game 1-ply `das_qt_rt18` eval (`seed = 91,025,000`): **1,094,604** full proxy (raw 1,066,471 ± 15,397, median 1,103,100, max 1,306,640, `surv230 = 88.0%`, TRT 68.6% — +17.5k and +2.0 percentage points TRT over zero-shot NNB 1-ply).
- **Stage 4C — `18f` `DeltaDasNet` v2 Retune on `EI1` `V_full` + Pure `k1 = 0` States (17.1 min total):**
  - Harvested `hw12k` (490.6s, 98.6% obs, 82.0% merge, 0.0% trunc) and pure `k1 = 0` `real12k` (494.0s, 98.7% obs, 91.8% merge, 0.0% trunc) against `EI1` `latest.pt`, merged to 23,998 base-disjoint boards (`crn_18f_ei1_vfull_mix24k_5_10_15_m28_k12.npz`), and trained `xs2` Plain MSE vs. Huber β = 1.0 (25 epochs, 20s each).
  - **Promoted Plain MSE (`delta_das_18f_v2_xs2_mse_mix24k_ep25.pt`):** Beat Huber β = 1.0 across overall, `hw`, and `real` slices (`d = 10` RMSE 0.4319 vs. 0.4770, FP 10.6% vs. 14.9%; `d = 5` RMSE 0.5600 vs. 0.5694, bias −0.0155 vs. −0.0341, 0.0% inversions). On 2,094 strictly unseen boards under `EI1` targets, `v2_mse` beat Phase 3 `v1_hub1` on `d = 10` RMSE across every slice (0.2067 vs. 0.2190 overall; 0.0753 vs. 0.0795 on `real_k0`), `real_k0` `d = 5` RMSE (0.1104 vs. 0.1157), and cut bias 2–3×.
- **Stage 4D — 150-Game Paired Unpruned `k1 = 0` (`2ply_all_nnb`) Final Shootout (Strictly `latest.pt`, Fresh Seeds 91,030,014 [100g] + 91,030,114 [50g], 151.7 min total):**

  | Arm (150 paired `k1 = 0` games) | Full Proxy Mean ± SE *(Median)* | p25 / p75 | Raw 0 → 230 | `surv230` | TRT | `lowD` | ≥ 1.25M | ≥ 1.30M | `V_L0` *(Scale Gap)* |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | **Zero-Shot Baseline** (`c9/latest.pt` + NNB `DeltaDasNet`) | 1,257,480 ± 6,120 *(1,262,990)* | 1,215.2k / 1,300.1k | 1,224,882 | **96.0%** (144/150) | 78.76% | 17.19% | 58.7% | 25.3% | 45.980 Teq *(+9.17 Teq)* |
  | **Phase 4 Champion** (`EI1` `V_full` `latest.pt` + `18f` `DeltaDasNet` v2) | **1,260,502 ± 6,934** *(**1,274,737**)* | **1,227.6k / 1,311.2k** | **1,226,446** | 94.0% (141/150) | **79.04%** | 17.32% | **64.0%** | **32.7%** | 46.018 Teq *(+9.27 Teq)* |
  | **Paired Δ (Champion − Baseline)** | **+3,022 ± 7,383** *(z = +0.41, W/L 76/74)* | **+12.4k / +11.1k** | +1,564 ± 6,852 | −2.0 pp *(−3 games)* | +0.28 pp | +0.13 pp | **+5.3 pp** | **+7.4 pp** | Median **+11,747** |

  - *Per-batch breakdown:* Batch 1 (`100g`, seed 91,030,014): Champion 1,266,407 ± 6,644 (97.0% surv, med 1,279.3k) vs. Baseline 1,253,611 ± 7,777 (95.0% surv, med 1,263.0k), paired **+12,797 ± 7,740** (z = +1.65, W/L 54/46). Batch 2 (`50g`, seed 91,030,114): Champion 1,248,692 ± 16,001 (88.0% surv, med 1,269.8k) vs. Baseline 1,265,219 ± 9,772 (98.0% surv, med 1,262.9k), paired −16,527 ± 15,603 (z = −1.06, W/L 22/28), driven by 3 early top-outs (`817k`, `913k`, `979k`).
  - **Key Scientific Takeaway & Next Step (Phase 5 — Online `18f` 2-Ply RL):**
    - Offline 1-step `V2_diff` distillation (`EI1`) substantially sharpened 1-ply play (+17.5k, 1,094.6k, 2-ply disagreement recovery 12.7% → 31.2%) and lifted the entire surviving 2-ply scoring distribution (+11,747 median, +12.4k p25, +11.1k p75, games ≥ 1.30M jumping from 25.3% → 32.7%) while remaining spotless on OOD/dead audits.
    - However, because 1-step offline distillation keeps `V_full(L0)` stuck at **46.02 Teq** against a **55.29 Teq** realized `18f` 2-ply return (**+9.27 Teq / +211k undervaluation of survival**), the 2-ply search systematically underprices survival relative to immediate Tetris scoring — causing 3 extra top-outs out of 150 games that offset most of the +12k surviving-game gain on unconditional mean (+3,022 ± 7,383, z = +0.41).
    - **Top-Out Autopsy (Batch 2, `g = 6, 14, 17, 24, 35, 39`):** Replaying all 6 Batch-2 Champion top-outs showed zero OOD hallucinations and zero `DeltaDasNet` failures — all 6 were high-gravity (Levels 22–28) right-well Tetris holds pushed to `H = 13–15` because NNB-scale `V_full` undervalues remaining survival by ~35–40% at Levels 22–28 (13.5 Teq predicted vs. ~18.7 Teq realized at L182; 46.02 Teq vs. 55.29 Teq at L0).

---

## Phase 5 — Scale-Aligned Online `k1 = 0` `full_2ply` RL (Route 4B) & `DeltaDasNet` v3

### Why Route 4B (Offline Decoupled Head-Reset Calibration → Live Unfrozen `Retrace`)
Direct checkpoint probing of `2026-12-31_rt18_u230_ei1_k0_v2diff_vfull/latest.pt` shows a razor-sharp HL-Gauss distribution across the entire 0 → 230 horizon (`bin_width = 0.390 Teq`, `sigma = 0.293 Teq`, `std = 0.34–0.36 Teq` across L0..L220; cross-entropy jumps from 1.21 at 0 shift to 12–160 at +9.3 Teq shift). Dropping that converged narrow head directly into online `Retrace(λ = 0.95)` across a **+9.27 Teq** scale gap (34% wider than the +6.92 Teq gap that broke Gen-1 `u230_online_2ply`) repeats a `[DISPROVEN]` failure mode in [nn_universal_strategy.md](../nn_universal_strategy.md) §2.4 (uneven traveling mid-horizon TD hump at moderate λ, bimodal cross-entropy shock at high λ, plus ~2,500–3,000 steps needed to propagate +9.27 Teq 230 lines backward through EMA lag).

A 3-reviewer pre-launch DAG & compliance audit additionally revealed a **2.5-hour efficiency win**: `h_rt18_u230_ei1_k0_nnb_320g.npz` (already paid 163.3 min in Stage 4A) already contains **200 clean unpruned `k1 = 0` exact-MC games** (`95,964` full-DAS transitions spanning `L0 = 54.22 ± 0.09`, `L60 = 41.78 ± 0.11`, `L130 = 27.11 ± 0.08`, `L160 = 20.70 ± 0.06`, `L190 = 13.36 ± 0.05`, `L220 = 5.08 ± 0.03` Teq — closing **93.1%** of the +9.27 Teq NNB → `18f` scale gap, including 10,752 H ≥ 12 and 2,359 H ≥ 14 boards) plus **185,484 `V2_diff` decisions** (including 120 danger games). Running **Stage 5A-1 Offline Decoupled Head-Reset Calibration** directly in `distill_2ply.py` replaces ~2.5 hours of redundant online frozen-actor re-harvesting with an **~2-minute** calibration pass carrying **4.2× more clean games** and **2× lower MC SE**, feeding directly into Stage 5A-2 unfrozen online `full_2ply` `Retrace(λ = 0.95)`.

- **Stage 5A-1 — Offline Decoupled Head-Reset Scale Calibration (`distill_2ply.py`, ~1.4 min on Air M5 MPS @ 15.75 ms/opt):**
  - Load `EI1` `V_full` (`2026-12-31_rt18_u230_ei1_k0_v2diff_vfull/latest.pt`), reset only the value head (`--reset-value-head`, activating `cold_start_ramp = True`), freeze the `rc_s` trunk (`--freeze-trunk`, preserving all trunk weights and BatchNorm stats via `eval()` + `torch.no_grad()` + `update_bn_ema = False`).
  - Train the 264k-param head for **1,200 steps** (`--batch-size 768 --mc-batch 512 --anchor-batch 64 --k-pad 12`, giving `192 = 16 × 12` exact `V2_diff` slots with zero padding, 100% 128-aligned on MPS):
    - `--v7-weight 0.0 --mc-weight 1.0`: exact realized full-game MC returns on all 86.2k train full-DAS clean `k1 = 0` transitions (~7.13 full passes over 180 train games; zero 46-Teq Bellman drag).
    - `--diff-weight 1.0 --diff-delta 0.05 --piece-diff-weight 0.0`: keeps sibling ranking sharp (`~94%` top-1) as scaffolding while noting that `V2_diff` against frozen 46-Teq `EI1` targets retains ~18% compressed burn/risk slopes until Stage 5A-2 computes `V2_diff` from the lifted ~55-Teq live EMA.
    - `--anchor-npz clean_instant_dead_anchor_rt18_u230.npz --anchor-dead-only --anchor-weight 0.50 --anchor-batch 64`: fixes prior `r4b1_head_cal`'s dead-board collapse.
    - `--lr 2.5e-3 --lr-min 2.5e-4 --warmup-steps 40 --ema-decay 0.99`: calibrated head-only LR schedule (verified empirically to converge `anc_val` to ≤ 0.12 Teq vs. 4.51 Teq at `5e-4`).
  - **Stage 5A-1 Verification Results (Strictly `latest.pt` — ALL GATES PASSED):**
    - *v1 (`2026-12-31_rt18_u230_p5a1_offline_headcal`, 1.31 min, `1,200` steps @ `17.9 ms/opt`, `mc_batch = 512`, `diff_weight = 1.0`, `lr = 2.5e-3 → 2.5e-4`):* Aligned `L0 = 54.37` Teq (`val_mc = 1.6275`, bias `−0.333`, `val_anc = 0.0799`, 4/4 OOD pass), but 1-ply dipped to 972,799 (74.0% surv, `sib = 0.0632`, `top1 = 90.02%`) because `MC` overwhelmed `V2_diff` (~15:1, `gn95 = 24.91`) and noisy 1-piece MC inflated low-stack `7head_std` 2.6× (0.058 → 0.150), dropping same-line val top-1 from 92.95% → 89.91%.
    - *v2 (`2026-12-31_rt18_u230_p5a1_offline_headcal_v2`, 1.72 min, `2,400` steps @ `17.1 ms/opt`, `32 × 12` `V2_diff` slots, `mc_batch = 320`, `diff_weight = 4.0`, `anchor_weight = 0.50`, `lr = 2.0e-3 → 5.0e-5`, `ema = 0.995`):* Fixed `V2_diff` (`sib = 0.0524`, `top1 = 91.39%`, 1-ply `1,048,254`, `87.0% surv230`, `L0 = 54.52`, `hl_std = 5.74 → 0.91`), **but** fresh Logic & Compliance review caught a hidden L18 dead-anchor tail outside the 58-board `val` split across all 582 instant-dead boards (`mean = 0.0973`, `p95 = 0.3757`, `p99 = 1.9175`, `max = 10.535`; L18 `p95 = 0.5178`). Aborted the in-flight `v2` CRN harvest (`~7.5m`) and re-ran `v3` with 6× stronger anchor weight.
    - **Promoted v3 (`2026-12-31_rt18_u230_p5a1_offline_headcal_v3/latest.pt`, 2.13 min, `3,600` steps @ `17.7 ms/opt`, `32 × 12` `V2_diff` slots, `mc_batch = 320`, `diff_weight = 4.0`, `anchor_weight = 3.0`, `lr = 2.5e-3 → 5.0e-5`, `ema = 0.995`):**
      - **Horizon scale & calibrated HL-Gauss width (zero TD hump):** `L0 = 54.54` (`hl_std = 5.72` vs. `EI1`'s 0.36 Teq), `L30 = 48.56`, `L60 = 42.16`, `L90 = 35.70`, `L130 = 27.11`, `L160 = 20.77`, `L190 = 13.41`, `L210 = 8.11`, `L220 = 5.34`, `L229 = 2.74` (`hl_std = 0.84`). Held-out `val_mc = 1.6227` (bias `−0.301` Teq).
      - **ALL-582 instant-dead & OOD grounding (PASS):** `ALL (3,920h)`: mean **0.0156**, **p95 = 0.0465** (8.1× tighter than `v2`!), p99 = 0.3074, **max = 1.4288** (7.4× tighter than `v2`, tighter than `EI1`'s 2.0311). `L18 (<130)`: p95 = 0.0667; `L19+ (≥130)`: p95 = 0.0057, max = 0.1990 (0/923 > 0.25). `val_anc_dead_mae = 0.0121`. Full ladder monotonic: `L0` (`54.54 > H12=50.55 > H16=8.45`), `L60` (`42.16 > H12=39.96 > H16=10.74`), `L130` (`27.11 > H12=19.47 > H16=3.22`), `L190` (`13.41 > H12=5.91 > H16=0.01`).
      - **Ranking & 1-ply sanity:** `sib = 0.0531`, `close_sib = 0.0278`, `top1 = 91.16%`, `regret = 0.00266`; 100-game 1-ply `das_qt_rt18` (`seed = 91,027,000`, paired with 46-Teq `DeltaDasNet` v2) jumped to **1,061,337** full proxy (**+13.1k** over `v2`, raw 1,033,600 ± 12,462, **surv230 = 88.0%**, TRT 64.8%).
- **Updated Phase 5 Execution Order (Approved 2026-12-31):**
  - [x] **5.0** Wire `das_qt_rt18` `full_2ply` (`k1 = 0`, `nnb`/`rt18`) + `pack_rt18_siblings` + `DeadLeafChunkCollector` into `run_multi_arm.py` / `deep_search.py` / `train_pilot.py` with full unit/E2E tests & 3+1 independent code review sign-off (`9c1cf01`).
  - [x] **5A-1** Add `--v7-weight`, `--mc-weight`, `--mc-batch`, `--reset-value-head`, `--freeze-trunk` to `distill_2ply.py` (`12838c0`, 3-reviewer verified), execute Offline Stage 5A-1 Head-Reset Calibration (`2026-12-31_rt18_u230_p5a1_offline_headcal_v3/latest.pt`, 2.13 min), and pass all horizon, HL-Gauss width, OOD, ALL-582 dead-anchor, and 1-ply gates.
  - [x] **5B-pre** Lift `18f` `DeltaDasNet` v3 *before* online RL (**19.9 min**, `task-1232`): re-harvested `hw12k` (`556.5s`, `98.7%` obs, `81.9%` merge, `92.9%` rec, `0.0%` trunc) + pure `k1 = 0` `real12k` (`589.1s`, `98.7%` obs, `91.5%` merge, `95.0%` rec, `0.0%` trunc) directly on `5A-1 v3/latest.pt` (54.54-Teq scale; `L18 H[0,6)` `v_ref` `36.82 → 43.81`, +19.0%), merged to **23,999** base-disjoint boards (`crn_18f_p5a1v3_mix24k_5_10_15_m28_k12.npz`), and trained `xs2` Plain MSE vs. Huber β = 1.0 (25 ep, 22.5s ea). **Promoted Plain MSE (`delta_das_18f_v3_xs2_mse_mix24k_ep25.pt`):** `d = 10` MAE 0.0782, RMSE 0.5262, bias **−0.0064** (vs. Huber −0.0176), inv 0.0%, FP 11.6%; `d = 5` MAE 0.1353, RMSE 0.6689, bias **−0.0206** (vs. Huber −0.0312), inv 0.0%, FP **16.7%** (vs. Huber 24.1%, and Huber underpredicted `L18 H[14,20]` by 43%: 0.1959 vs. 0.3413 truth; MSE hit 0.2869). Paired `100g` 1-ply sanity (`seed = 91,027,000`): **1,066,353** proxy (**+5.0k** mean, **+16.7k** median over `dd_v2`, raw `1,039,599 ± 11,473`, `surv = 88.0%`, `TRT = 65.02%`, `lowD = 9.12%`).
  - [x] **5A-2** Unfrozen live online `das_qt_rt18` `full_2ply` (`k1 = 0`, `ply2_mode = "nnb"`) **`Retrace(λ = 0.92)`** (`2026-12-31_rt18_u230_p5a2_k0_online_2ply_l92/c9/latest.pt`, **141.1 min**, `task-1255`, **1,200 / 1,200** opt steps, `236` games, `56.3k b/s`, flat `3.36 GB` MPS, `p2_dead = 51,377`, `27,208` pure `k1 = 0` low-DAS boards saved in `collected_low_das_k0_s5a2.npz`):
    - **ALL-582 instant-dead anchors (3,920 heads — best of entire project):** mean **0.00186** (4.4× tighter than `EI1`'s 0.00810), **p95 = 0.00603** (4.0× tighter than `EI1`), **p99 = 0.01110** (11.7× tighter than `EI1`), **max = 0.9608** (2.1× tighter than `EI1`'s 2.0311; only **1 / 3,920** > 0.25 vs. `EI1`'s 12; `L19+` `p95 = 0.00651`, **0 / 923** > 0.25, max 0.0902).
    - **Strictly monotonic horizon curve (zero TD hump, `n_up = 0`, `max_up = −0.0660`):** `L0 = 54.33` (`hl_std = 1.43`, `7h_std = 0.112`), `L30 = 48.38`, `L60 = 42.24`, `L90 = 35.70`, `L130 = 26.27`, `L160 = 20.80`, `L190 = 13.66`, `L210 = 8.17`, `L220 = 5.39`, `L229 = 2.83` (`hl_std = 0.72`).
    - **Losses & 1-ply proxy (`100g`, `seed = 91,032,000`):** `ret 2.1847 → 1.8583`, `diff 0.0445 → 0.0340`, `val_anc 0.01212 → 0.00147`; `EmaProxy` `1,021,532 → 1,083,679 (opt400) → 1,073,111 (opt800) → 1,059,995 (opt1200)` (`TRT 62.6% → 66.4%`, `handoff DAS 15.6 → 16.0`, `surv230 = 78%` with L229 sell-outs).
    - **Mild watch item:** `L0 sp18` drifted `48.97 → 51.30`, `L60 H16` nudged `10.74 → 11.60` (monotonic `H12=39.7 > H14=34.5 > H16=11.6`). On held-out 46-Teq `EI1` val, `dis` rose `31.24% → 38.51%` (`sib = 0.0679` vs. `EI1` 46-Teq targets, reflecting lifted 54.3-Teq burn/survival slopes).
  - [x] **5A-2b** General OOD-grounding continuation from `5A-2` (`2026-12-31_rt18_u230_p5a2b_k0_grounding/c9/latest.pt`, **36.0 min**, `task-1477`, 300 / 300 optimizer steps, 71 games, 64.2k boards/s, flat 3.32 GB MPS, `--lr 3e-5 → 3e-6`, commit `77fc992`):
    - **Why:** Stage 5C was aborted at ~20 min (`task-1297`) after live `5A-1 v3` games showed spire hallucinations and CPU stress probes confirmed `5A-2` amplified H = 15..18 spire optimism because `OrganicBurstTracker` was blocked on `das_qt_rt18` and `reach_u230_dasqt_6k.npz` had 60.2% `das <= 14` (leaving only 10.8% full-DAS tall boards).
    - **Mechanisms wired (general solutions only, no spire-specific hacks):**
      - Fresh full-DAS reachability pool `reach_u230_fulldas_6k.npz` (6,000 boards, 0.0% `das <= 14`, 46.1% H in [15, 19], 34.3% clean 0-hole H >= 15) at `--start-pool-frac 0.25`.
      - Exact 3-style `OrganicBurstTracker` candidate overrides (`tr_env_step_rt_with_overrides`) in `selfplay_env.cpp` / `train_pilot.py` / `run_multi_arm.py` with `BURST_REGRET_SENTINEL` Retrace trace cutting, guarded to `--rt18-ply2-k1 0` (`77fc992`, 3-reviewer verified).
      - Replay bands tightened per reviewer overfitting audit to `--replay-bands endgame=0.20,burst=0.06,reach=0.04` (final ring sizes: main 26,622, endgame 4,473, burst 249 across 20 triggered episodes / 176 moves, reach 348; plus 115 dead candidates and 17,039 ply-2 dead leaves).
    - **1-ply `EmaProxy` (100 games, fresh disjoint `seed = 91,034,000`):** jumped **1,060,311 → 1,099,099** (**+38,788**; raw 1,036,916 → 1,071,178, survival 83.0% → 86.0%, `Sm10/m1/Cap` 93/89/83 → 97/94/86, TRT 65.9% → 66.7%, handoff height/holes 8.2/49% → 7.3/42%, handoff DAS 15.2 → 15.8) — **all-time 1-ply proxy record**.
    - **ALL-582 instant-dead anchors (3,920 heads):** mean 0.00207, p95 0.00732, p99 0.01221, **max cut in half 0.9608 → 0.4482** (1 / 3,920 > 0.25); L19+ p95 0.00912, **max 0.0902 → 0.0656** (0 / 923 > 0.25).
    - **L0..L229 empty-stack monotonicity:** strictly monotonic (`n_up = 0`, `max_up = −0.0592`): L0 54.34, L60 42.24, L130 26.26, L190 13.71, L220 5.37, L229 2.82.
    - **Spire & tall-slab stress probes (Teq, `EI1 / 5A-1 v3 / 5A-2 / 5A-2b`):** pulled monotonically downward across nearly every tall-wall/spire cell, though L0/L60/L130 single spires still sit well above `EI1` after only 249 burst + 348 reach transitions:
      - L0: `flat_H16` 6.71 / 8.45 / 10.99 / 10.33; `flat_H17` 0.30 / 2.39 / 4.07 / 3.41; `sp1_c7_H17` 6.19 / 44.31 / 49.10 / 49.27; `sp1_c7_H18` 0.51 / 6.39 / 19.24 / 17.94; `sp1_c4_H18` 16.46 / 47.58 / 51.50 / 50.55; `sp1_c2_H18` 19.30 / 47.90 / 52.07 / 51.48; `wall3_c345_H18` 18.34 / 35.67 / 44.02 / 41.26.
      - L60: `flat_H17` 0.45 / 3.06 / 5.27 / 4.50; `sp1_c4_H18` 33.49 / 39.10 / 38.63 / 38.11; `sp1_c2_H18` 31.56 / 37.32 / 37.41 / 36.82; `wall3_c345_H18` 23.34 / 32.50 / 30.77 / 27.99.
      - L130: `flat_H16` 0.54 / 3.22 / 4.38 / 3.39; `flat_H17` 0.15 / 0.61 / 0.92 / 0.53; `sp1_c7_H18` 0.07 / 0.04 / 4.75 / 3.67; `sp1_c4_H18` 15.75 / 20.14 / 19.75 / 19.24; `sp1_c2_H18` 16.68 / 20.42 / 21.68 / 21.03; `wall3_c345_H18` 6.22 / 13.93 / 13.20 / 12.18.
      - L190: `flat_H12` 6.06 / 5.91 / 5.46 / 4.03; `flat_H14` 1.25 / 0.83 / 0.73 / 0.28; `wall3_c345_H18` 2.63 / 0.86 / 1.11 / 0.34; `sp1_c4_H18` 7.41 / 7.91 / 7.94 / 7.15.
    - **MC ground-truth spire check (91.0s, `M = 32` 1-ply greedy `5A-2b` per probe, `das = 16`, L29 seam):**
      - `EI1` was wildly pessimistic on slow-gravity L0 spires: `L0 sp1_c7_H17` (`MC = 39.85 ± 2.88`, 68.8% surv vs. `EI1 = 6.19`, `5A-2b = 49.27`), `L0 sp1_c4_H18` (`MC = 41.87 ± 1.92`, 75.0% surv vs. `EI1 = 16.46`, `5A-2b = 50.55`), `L0 wall3_c345_H18` (`MC = 31.98 ± 3.68`, 56.2% surv vs. `EI1 = 18.34`, `5A-2b = 41.26`) — excess bias above `empty` (`+7.51` @ L0, `+2.87` @ L130) was only +1.2 to +1.9 Teq.
      - Real delayed-death optimism remains on tall walls and edge/L130 spires (all 0% die in ≤ 3 moves, dying ~15–20 moves later): `L0 flat_H15` (`MC = 0.88`, excess +19.5 Teq), `L0 sp1_c2_H18` (`MC = 22.21`, excess +21.8 Teq), `L0 sp1_c7_H18` (`MC = 0.00`, excess +10.4 Teq), `L130 sp1_c7_H17` (`MC = 0.00`, excess +13.1 Teq), `L130 sp1_c2_H18` (`MC = 7.42`, excess +10.7 Teq), `L130 sp1_c4_H18` (`MC = 7.51`, excess +8.9 Teq), `L130 wall3_c345_H18` (`MC = 3.50`, excess +5.8 Teq), `L130 flat_H15` (`MC = 0.00`, excess +5.8 Teq).
  - [~] **5A-2c** Extended OOD-grounding continuation from `5A-2b/c9/latest.pt` (`2026-12-31_rt18_u230_p5a2c_k0_grounding_1200`, 1,200 opt target, **sleep-truncated at `opt388`**, `task-1556`):
    - **What happened:** Ran cleanly at 60.7k boards/s (9.2 opt/min, flat 3.32 GB MPS) for **42.3 min** through `opt388` (87 games, 38,794 transitions, 37 burst episodes / 311 moves, 22,555 ply-2 dead leaves, replay bands `main=32,241 / endgame=5,629 / burst=411 / reach=513`, 9,209 low-DAS boards saved to `collected_low_das_k0_s5a2c.npz`). Then `Clamshell Sleep` on battery (`17:14:27 → 19:32:22 EST`, ~2h 18m) tripped `--max-wall-sec 9600`; the run cleanly synced, evaluated, and saved `latest.pt` (`182.1m` total wall) with zero corruption.
    - **Diagnostic audit on `opt388` (mid-cosine `lr = 2.34e-5` — NOT a final-checkpoint promotion candidate):**
      - **ALL-582 instant-dead anchors (3,920 heads):** mean 0.00175, p95 0.00643, p99 0.01117, **max 0.1475** (**0 / 3,920 > 0.25**, down from 1 on `5A-2b`, 12 on `EI1`, 48 on `5A-1 v3`).
      - **L0..L229 monotonicity:** strictly monotonic (`n_up = 0`, `max_up = −0.0756`), L0 54.37, L60 42.28, L130 26.46 (+0.20 vs. `5A-2b`), L190 13.71, L220 5.45, L229 2.87.
      - **Tall walls crushed downward toward MC truth:** `L0 flat_H15` 27.91 → **20.98** (−6.93), `flat_H16` 10.33 → **8.30** (−2.03), `flat_H17` 3.41 → **1.10** (−2.31); `L60 flat_H14` 34.00 → **31.85** (−2.15), `flat_H15` 19.15 → **16.94** (−2.21), `flat_H16` 11.62 → **9.66** (−1.96), `flat_H17` 4.50 → **1.59** (−2.91); `L130 flat_H15` 8.62 → **6.79** (−1.83), `flat_H16` 3.39 → **1.50** (−1.89), `flat_H17` 0.53 → **0.09** (−0.44). Watch item: `sp1_c7_H18` rose slightly (`L0`: 17.94 → 20.38; `L130`: 3.67 → 7.19).
      - **100g 1-ply proxy (`seed = 91,036,000`):** online 1,060,034 (83.0% surv), EMA dipped mid-cosine to 1,020,474 (73.0% surv; noisy mid-run snapshot at `lr = 2.34e-5`). **Next:** continue cleanly for 800 steps in `5A-2d`.
  - [x] **5A-2d** Clean continuation from `5A-2c/c9/latest.pt` (`2026-12-31_rt18_u230_p5a2d_k0_grounding_800/c9/latest.pt`, **90.3 min**, `task-1598`, 800 / 800 opt steps, 171 games, 53.6k boards/s, flat 3.31 GB MPS, `--lr 2.3e-5 → 2e-6`, 51 burst ep / 399 moves, 30,762 ply-2 dead leaves, replay bands `main=43,800 / endgame=10,641 / burst=680 / reach=908`, 16,749 low-DAS boards saved to `collected_low_das_k0_s5a2d.npz`):
    - **ALL-582 instant-dead anchors (3,920 heads — best of project by 50× vs. `EI1`):** mean 0.00136, p95 0.00547, p99 0.00960, **max 0.0407** (down from 2.0311 `EI1`, 0.9608 `5A-2`, 0.4482 `5A-2b`, 0.1475 `5A-2c`), **0 / 3,920 > 0.25**; L19+ p95 0.00569, max 0.0336.
    - **L0..L229 empty-stack monotonicity:** strictly monotonic (`n_up = 0`, `max_up = −0.0701`): L0 54.39, L60 42.26, L130 26.59 (−1.9% vs. `5A-1 v3` teacher, closer than `5A-2b`'s −3.1%), L190 13.78, L220 5.48, L229 2.87.
    - **Losses & 100g 1-ply proxy (`seed = 91,038,000`):** `ret 1.885 → 1.7688`, `diff 0.0569 → 0.0371`, `val_anc 0.00176 → 0.00146`; `EmaProxy` 1,034,053 → 1,041,432 (survival 72.0% → 84.0%, `Sm10/m1/Cap` 85/80/72 → 91/90/84, TRT 65.2%, handoff DAS 15.6).
    - **Tall-wall & slab grounding (`5A-2 → 5A-2d`):** `L0 flat_H15` 28.22 → **19.26**, `flat_H16` 10.99 → **7.35**, `flat_H17` 4.07 → **0.59**, `sp1_c2_H18` 52.07 → **49.02**, `wall3_c345_H18` 44.02 → **35.94**; `L60 flat_H17` 5.27 → **0.88**, `sp1_c2_H18` 37.41 → **34.87**; `L130 flat_H15` 8.97 → **5.79**, `flat_H16` 4.38 → **0.96**, `flat_H17` 0.92 → **0.06**; `L190 wall3_c345_H18` 1.11 → **0.19**.
    - **MC ground-truth spire check (105.5s, `M = 32` 1-ply greedy `5A-2d`, `das = 16`, L29 seam):**
      - Clean/mid-spire survival surged vs. `5A-2b`: `L0 empty` 46.84 (68.8%) → **47.09 (81.2%)**, `L0 sp1_c7_H17` 39.85 (68.8%) → **42.18 (78.1%, excess +0.52)**, `L0 sp1_c4_H18` 41.87 (75.0%) → **44.75 (87.5%, excess −1.14)**, `L0 wall3_c345_H18` 31.98 (56.2%) → **31.73 (68.8%, excess −3.09)**.
      - `flat_H15..H17` excess bias vs. `empty` collapsed: `L0 flat_H15` +19.52 → **+11.95**, `L0 flat_H16` +2.82 → **+0.05**, `L130 flat_H15` +5.75 → **+1.51**, `L130 flat_H16` +0.52 → **−3.32**, `L130 wall3_c345_H18` +5.80 → **+3.16**.
      - Only remaining outliers are delayed 16–18 move 1-column edge spires: `L0 sp1_c2_H18` (+19.46), `L0 sp1_c7_H18` (+12.57), `L130 sp1_c7_H17` (+11.98), `L130 sp1_c2_H18` (+9.49), `L130 sp1_c4_H18` (+7.48).
    - **Ready for Stage 5C:** `5A-2d/c9/latest.pt` is the cleanest Phase 5 model across every objective gate (dead anchors, monotonicity, tall-wall MC calibration, `L0` survival).
  - [-] **5B-post** Skipped for now; note `L130` drifted −3.14% (`27.11 → 26.26`) and `L190` drifted +2.25% (`13.41 → 13.71`) from `5A-1 v3 → 5A-2b` (while `L0/L60/L160/L220` shifted < 0.7%). Re-check after `5A-2c` using saved `collected_low_das_k0_s5a2c.npz`.
  - [x] **5C (100g, `s = 91,030,014`, `k1 = 0` `2ply_all_nnb` — REGRESSED, autonomous queue halted for diagnosis)** (`phase5c_5a2d_100g_s91030014_summary.json`, `task-1645`):
    - **Zero-Shot `NS3`:** 1,253,611 proxy (`raw = 1,221,118`), `surv230 = 95.0%`, `TRT = 78.55%`, `lowD = 17.24%`, `V_L0 = 45.98`, `gap = +9.00`.
    - **Phase 4 `EI1`:** **1,266,407 proxy** (`raw = 1,231,627`), **`surv230 = 97.0%`**, **`TRT = 78.98%`**, `lowD = 17.39%`, `V_L0 = 46.02`, `gap = +9.53`.
    - **Phase 5 `5A-2d`:** 1,237,497 ± 8,771 proxy (`raw = 1,204,361`), `surv230 = 94.0%`, `TRT = 77.33%`, `lowD = 18.27%`, **`V_L0 = 54.39`, `gap = −0.11 Teq`** (0.2% scale calibration!).
    - **Paired deltas:** `5A-2d − ZeroShot = −16,114 ± 9,712 (z = −1.66, 43/57)`; **`5A-2d − P4 EI1 = −28,910 ± 9,290 (z = −3.11, 42/58)`** — systematic **−20,119 mean / −20,068 median** even across the 87 games where both scored > 1.1M (plus 8 vs. 2 games < 1.1M).
    - **Causal diagnosis (`h_rt18_u230_ei1_k0_nnb_320g.npz` full-DAS val, 18,915 decisions):**
      - `ZeroShot` / `P4_EI1` matched `EI1 2-ply` burn rate (`burn>0%` 10.25% / 10.42% vs. 9.51% / 8.83%, `meanΔH = −0.136 / −0.162`).
      - `5A-1 v3` (head-reset to 54.54 Teq) swung too greedy (`burn>0% = 5.92%` vs. 14.58%, `tet_net = −24`, `meanΔH = +0.255`) — explaining live spire optimism.
      - `5A-2` (`1,200` online `λ = 0.92`, no bursts) returned to near equilibrium (`burn>0% = 11.82%` vs. 11.10%, `meanΔH = −0.011`).
      - `5A-2b` (`+300` grounding) tipped toward over-burning (`13.36%` vs. 9.80%, `L130+ b% = +7.83%`, `meanΔH = −0.106`).
      - **`5A-2d` (`+1,188` more heavy `burst=0.35, reach=0.30` grounding) severely over-corrected into scared burning:** **`burn>0% = 19.12%` vs. 6.63% (2.9×!)**, `L<130 b% = +9.76%`, `L130+ b% = +16.05%`, `meanΔH = −0.334` (`L130+ ΔH = −0.442`), `sib_mae` `0.0400 (EI1) → 0.0531 (5A1) → 0.0679 (5A2) → 0.0712 (5A2b) → 0.0819 (5A2d)`, `regret_mean` `0.0018 → 0.0041`.
    - **Next decision (awaiting user):** stop stacking heavy `burst`/`reach` continuation on `5A-2d`; either (1) run the 50-min `s = 91,030,014` 2-ply check on **`5A-2` or `5A-2b`** (which sat right near equilibrium!), (2) run a fresh **unbiased low-LR `5A-2` / `EI1` continuation** (no heavy `burst=0.35, reach=0.30` — e.g. `burst=0.10, reach=0.05, rr=5.0` keeping clean `main >= 75%` and **without** throwing away `EI1`'s crisp `V2_diff` via head-reset!), or (3) return to `EI1` (`1,266.4k`) as the live/training base and do **longer `k1 = 0` online 2-ply RL directly on `EI1`** (`--v7-weight 0.0`, mild `burst = 0.10–0.15`).
  - [x] **5C Follow-up (`5A-2_l92`, 100g, `s = 91,030,014`, `k1 = 0` `2ply_all_nnb` — FALSIFIED `burst`/`reach`-only hypothesis)** (`phase5c_5a2_l92_100g_s91030014_summary.json`, `task-1746`, **58.2m**):
    - **`5A-2_l92` (`NO bursts`, `reach = 0.08`):** **1,233,469 ± 7,425 proxy** (`med = 1,246,396`, `raw = 1,201,018`), `surv230 = 95.0%`, `lines = 231.6`, **`TRT = 76.41%` (−2.57 pp vs. `EI1`!)**, **`lowD = 18.30%` (+0.91 pp vs. `EI1`!)**, `V_L0 = 54.33`, `gap = −0.23 Teq`.
    - **Paired deltas:** `5A-2_l92 − ZeroShot = −20,142 ± 7,914 (z = −2.55, 45/55)`; **`5A-2_l92 − P4 EI1 = −32,939 ± 8,192 (z = −4.02, 31/69)`**; `5A-2d − 5A-2_l92` = **+4,028** (`5A-2d` actually beat `5A-2_l92` slightly with `+0.92 pp` higher TRT).
    - **Decisive takeaway:** Because `5A-2_l92` (zero bursts) scored even worse than `5A-2d` (+4,028 ± 8,603, z = +0.47), the `burst`/`reach` grounding chain (`5A-2b/c/d`) was **not** the cause of the Phase 5 regression (and did not fix it).
  - [x] **Check A — 200-Game Paired 1-Ply 2×2 `V_full × DeltaDasNet` Cross-Swap (`seed = 91,030,014`, `task-1768`, 4.6m):**
    - `P4_EI1 + dd_v2`: **1,137,588 ± 8,335** (raw 1,108,622, 89.0% surv, 70.10% TRT, 6.08% lowD).
    - `P4_EI1 + dd_v3`: 1,127,160 ± 8,737 (raw 1,098,896, 89.5% surv, 69.59% TRT, 6.86% lowD).
    - `5A-2_l92 + dd_v2`: 1,070,514 ± 11,151 (raw 1,048,133, 77.5% surv, 67.42% TRT, 6.77% lowD).
    - `5A-2_l92 + dd_v3`: 1,063,932 ± 12,452 (raw 1,040,340, 76.0% surv, 67.48% TRT, 7.29% lowD).
    - **Paired deltas:** `5A-2_l92 − P4_EI1` = **−67,074 ± 13,346 (z = −5.03, W/L 54/146)** on fixed `dd_v2`, and **−63,228 ± 14,647 (z = −4.32, W/L 74/126)** on fixed `dd_v3`. Holding `V_full` fixed, `dd_v3 − dd_v2` was −10,428 ± 10,176 (z = −1.02) on `P4_EI1` and −6,582 ± 12,976 (z = −0.51) on `5A-2_l92` (not significant individually, with `lowD` higher by +0.52 to +0.78 pp on both).
    - **Phase 5 Postmortem & Closeout:** Check A proved `V_full` drove the regression, not `DeltaDasNet` or `5A-2b/c/d`. However, `5A-1 v3 → 5A-2_l92` changed ~15 knobs simultaneously vs. `NS3_vfull` (head-reset init, `num_games` 64 → 16, replay 250k → 60k, `replay_ratio` 2.5 → 5.0, `td_lambda` 0.95 → 0.92, `sharp` temp, 582-board dead anchor at weight 0.50, `sib_v7 = 0`, `sib_piece_diff = 0`, etc.), and `B2` vs. `NS3_a3b` was likewise 6-way confounded — so **no single knob is isolated as the root cause**. Reverted `nn_live_server_config.json` to `P4_EI1 + dd_v2` and codified [nn_hard_rules.md](../nn_hard_rules.md) (1-variable diff budget, frozen partner, Gate Before Stack, ban on patch continuations, 3-zone sequential Tier 2 rule, uniform-start CRN micro-episodes, periodic fresh-seed Champion re-certification, and mandatory **Science Reviewer** subagent gate) before starting new work.
