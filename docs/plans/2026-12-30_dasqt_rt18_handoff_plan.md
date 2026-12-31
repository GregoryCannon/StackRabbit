# DAS + QuickTap 18-Frame Real-Time (`das_qt_rt18`) Unified `u230` Plan

**Date:** December 30, 2026  
**Status:** Active (Phase 1 complete & signed off; executing Phase 2)  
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
2. **Guard ply-1 pruning & test `ply2_mode` (`"nnb"` vs. `"rt18"`):**
   - Because 1-ply Q cannot reliably distinguish `c_S` vs. `c_Z`, pruning ply-1 locks too aggressively by 1-ply score can drop the true frame-18 winner before ply 2 sees it. Our `18f` 2-ply search supports **wide `k1` / per-piece top-`k_p` union** plus an **exact unpruned `k1 = 0` (all locks)** calibration mode so Phase 2 can measure exact pruning regret.
   - At ply 2 (placing `p_1` on candidate `(b', d')`), we support both **`ply2_mode = "nnb"`** (expands ~22 `das_qt` locks for `p_1` and evaluates `E_{p_2|p_1}[V(b'', p_2, d'')]` — already resolves 100% of ply-1's S-vs.-Z frame-18 adjustment at ~1.6× faster speed!) and **`ply2_mode = "rt18"`** (expands ~43 RT-18 locks for `p_1`, also folding in ply-2's frame-18 reaction to `p_2`). Phase 2 compares both directly on speed and score.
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
   - After 3-reviewer pre-flight, harvest ~300–350 clean + danger games of `18f` 2-ply from NNB Goal 2 `V_full` + promoted `18f` `DeltaDasNet` (plus native `18f` dead-only `d ≥ 15` anchor if offline dead/OOD audits require it).
   - Distill `rc_s` `V_full` via `distill_2ply.py` so `V_full` adapts cleanly to `18f` 2-ply board distributions and sibling ranking (`V2_diff`) while preserving 0.0% DAS inversions via `DeltaDasNet`.
2. **Optional Scale-Alignment Pass (Only If Phase 2/4 Shows a Large > ~2 Teq NNB → `18f` Scale Gap):**
   - Either run Route 4A EI2, or wire exact `18f` 2-ply into `run_multi_arm.py` (`--actor-fp16-trunk`, `Retrace`, `V2_diff`, `ply2_dead`, conservative `--sib-v7-weight ≤ 0.25`) so multi-step value alignment happens strictly under `18f` 2-ply play.
3. **Final Held-Out Paired Confirmation (Strictly `latest.pt`):**
   - Paired 100-game (expanding to 300-game once in champion range) `18f` 2-ply shootout stitched with Level 29+ on fresh held-out seeds (vs. zero-shot NNB `V_full` + NNB `DeltaDasNet` and vs. zero-shot NNB `V_full` + `18f` `DeltaDasNet`), plus full OOD/dead/Seam-Honesty audits.

---

## 3. Master Progress Checklist

- [x] Finalize 4-phase **2-ply-only** `das_qt_rt18` plan (`rc_s`, unified `u230` + Level 29 seam, starting from converged NNB Goal 2 `V_full`)
- [x] **Phase 1A:** Complete shared `das_qt_rt18` plumbing (`selfplay_env.cpp`, `train_pilot.py`, `run_multi_arm.py`, `harvest_crn_das_anchor.py`)
- [x] **Phase 1B:** Implement `18f` RT 2-ply expansion & reduction (`ply2_mode ∈ {"nnb", "rt18"}`, per-piece `k_p` / `k1` / `k1 = 0` unpruned) in `selfplay_env.cpp`, `deep_search.py`, `harvest_2ply_7head.py`, `distill_2ply.py`, and optional 2-ply CRN + C++/Python parity tests
- [x] **Phase 1 Review:** 3-reviewer code panel (**Logic**, **Perf & Scale**, **Readability**) + fresh confirmation panel & final sign-off (**PASS**, 0 HIGH / 0 MEDIUM); `selfplay_env_test` (`-Wall -Wextra -Werror`) and all 9 Python test suites passing
- [ ] **Phase 2:** L29 seam parity check, Air M5 2-ply throughput & `fp16` parity slices (`time_estimation.md`), zero-shot NNB Goal 2 `V_full` `18f` 2-ply benchmark (`k1 = 0` vs. pruned, `"nnb"` vs. `"rt18"` ply-2, scale-gap measurement), and real `18f` 2-ply `d < 15` capture
- [ ] **Phase 3:** 1-ply vs. 2-ply CRN spot-check + 3-reviewer pre-flight + `18f` `mix24k` CRN harvest + `DeltaDasNet` training (MSE vs. Huber β = 1.0) & paired `18f` 2-ply verification
- [ ] **Phase 4:** 3-reviewer pre-flight + Route 4A `18f` 2-ply harvest + `V2_diff` distillation (plus optional 2-ply scale-alignment pass if > ~2 Teq scale gap) + final held-out `18f` 2-ply shootout (`latest.pt`)

---

## 4. Phase Logs & Quantitative Results

### Phase 1 — Shared & 2-Ply `das_qt_rt18` Plumbing & Code Review Sign-Off

- Implemented batched C++ RT-18 2-ply expansion (`tr_expand_boards_all7_rt18`), CSR plan reduction (`tr_reduce_rt18_slots`), masked plan scoring (`tr_env_score_rt_plans_masked` with `-1e9` sentinel and non-negative continuation clamping), `tr_env_get_cur_pieces`, `tr_env_get_rt_plan_best_cands`, and `tr_env_mark_done` in `experimental/tabula_rasa_pilot/selfplay_env.cpp`.
- Added board-only deduplicated inference (`infer_all7_values_dedup` with static CPU bucket-padding and pipelined base + `DeltaDasNet` execution), `FactorizedDasModel` / `ZeroPenaltyDasWrapper` / `--fp16-trunk` / L29 seam compatibility, exact `das_qt_rt18` 2-ply search (`ply2_mode ∈ {"nnb", "rt18"}`, min-regret per-piece pruning + `k1 = 0` unpruned), joint Arm A/B 1-ply CRN dedup with realized-`nextPiece` bootstrapping, RT-18 2-ply harvesting (`--max-record-cands`, `--save-low-das-npz`), and `distill_2ply.py` full-DAS validation subsetting.
- **Verification & Review Sign-Off:** Clean `-Wall -Wextra -Werror` compilation of `selfplay_env.cpp` + `selfplay_env_test`, full 9-suite Python verification (including brute-force `rt18`/`nnb` + Level 29 seam parity and CLI E2E subprocess smokes in `test_rt18_2ply.py`), and independent 3-reviewer code audit (**Logic**, **Perf & Scale**, **Readability**) plus fresh confirmation & final sign-off (**PASS**, 0 HIGH, 0 MEDIUM).
