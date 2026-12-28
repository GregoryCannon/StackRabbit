# Level 19 DAS + QuickTap (NNB) Left-Well (`c0`) vs. Right-Well (`c9`) A/B Plan

**Date:** December 27, 2026  
**Status:** Complete — **Verdict: `c9` (Right Well) Ties/Edges `c0` on General L19 Stacking (+4.0k, +0.80σ) → Clear End-to-End Winner for L19 → 29+ DAS+QT**  
**Regime:** 20-row NES Tetris, No-Next-Box (NNB), fixed **Level 19** (gravity = 2 frames/row), **100-line cap** (`max_lines = 100`, γ = 1.0, authentic Level 19 scoring), under frame-exact **DAS + QuickTap (`das_qt`)** physics (`reactionTime = 0`, 10 Hz DAS hold, 7.5 Hz slow-taps, `X.X` quicktaps, wall charges, pole vaults, tucks, exact `dasCharge ∈ 0..16`).  
**Hardware:** Apple MacBook Air M5 (16 GB unified memory, PyTorch MPS float32, C++ `.dylib` via `ctypes`).  
**Companion References:**
- [shared_glossary.md](../shared_glossary.md) — Definitions of shared NES Tetris, RL, and evaluation terms (DAS, NNB, TRT, OOD, SE).
- [2026-12-23_nn_only_rl_plan.md](2026-12-23_nn_only_rl_plan.md) — Prior 10 Hz NNB Level 19 `c0` vs. `c9` study (`c0` won by +13.9k 1-ply / +13.1k `2ply_k5` / +11.2k `3ply_sel_k2` due to 10 Hz height caps `{5, 5}` left vs. `{8, 8}` right).
- [2026-12-27_l26_29_das_qt_seam_plan.md](2026-12-27_l26_29_das_qt_seam_plan.md) — Pre-killscreen L26 → 29 DAS+QT prototype (pivoted to `c9` under L29 seam payout).
- [2026-12-27_l18_29_das_qt_plan.md](2026-12-27_l18_29_das_qt_plan.md) — Full L18 → 29+ DAS+QT roadmap (blocked on this well-side decision).
- [time_estimation.md](../time_estimation.md) — Same-host Air M5 MPS throughput reference and ±25% ETA accountability scoreboard.

**Local Abbreviations:** **QT** (QuickTap `X.X` final-shift tap resetting DAS charge to 0); **WC** (Wall Charge restoring `das = 16`); **Teq** (Level 19 Tetris equivalent = 24,000 NES points).

---

## 1. Scientific Question & Measured L19 DAS + QT Physics

On pure 10 Hz Level 19 (no QT, no slow-taps), `c0` beat `c9` by +11k–14k (~3%) because 10 Hz height caps are `{5, 5}` on columns 0–1 vs. `{8, 8}` on columns 8–9 — leaving `c0` empty frees the taller right edge as a drought buffer.

Direct probing of `das_rt_move_gen.hpp` (`start_level = 19, input_speed = das_qt`) shows that **DAS + QT dramatically raises both edge cliffs while preserving a strong left-vs-right asymmetry**, especially after a QuickTap (`das = 0`):

| Flat 9-Col Shelf Height | `c0` Vertical-I Tetris `maxDasAfter` (`d16` / `d10` / `d0`) | `c9` Vertical-I Tetris `maxDasAfter` (`d16` / `d10` / `d0`) |
|---:|---|---|
| H = 4 | 16 / 16 / 16 | 16 / 16 / 16 |
| H = 5–6 | 16 / 16 / 0 (QT) | 16 / 16 / 16 |
| H = 7 | 16 / 16 / **unreachable** | 16 / 16 / 16 |
| H = 8–9 | 16 / 0 (QT) / unreachable | 16 / 16 / 0 (QT) |
| H = 10 | 0 (QT) / unreachable / unreachable | 16 / 16 / 0 (QT) |
| H = 11 | 0 (QT) / unreachable / unreachable | 16 / 0 (QT) / unreachable |
| H = 12 | **unreachable** / unreachable / unreachable | 16 / 0 (QT) / unreachable |

**Key trade-off to settle empirically:**
- **`c0` (Left Well):** Keeps the shorter/harder-to-reach left column (`c0`, unreachable at H = 12 even with full DAS and at H = 7 when cold) empty, and uses the deep H = 12+ right side for drought stacking and easy wall-charges.
- **`c9` (Right Well):** Can score Tetrises up to H = 12 with full DAS (and up to H = 10 even from `das = 0`), and aligns seamlessly with the Level 29 transition (`c9` H4 = 46.5k vs. `c0` H4 = 5.1k at gravity 1), at the cost of stacking the left edge.

**Decision impact for full L18 → 29+ DAS + QT:**
- If `c9` ties or beats `c0` on general 100-line L19 stacking, **`c9` wins end-to-end** (stacking + L29 transition).
- Only if `c0` beats `c9` by > ~15k–20k on general L19 stacking could a `c0`-then-convert-at-L220 strategy outweigh the L29 transition tax.

---

## 2. Experimental Design & Upfront Falsification Controls

### Zero-Bias Matched Lockstep Protocol
Both arms run in **single-process round-robin lockstep** via `experimental/tabula_rasa_pilot/run_multi_arm.py` (`--arms c0:0,c9:9`):
- **Architecture:** `rc_s` (`conv_rowcol_s`, ~525k params, 31 tokens: 20 rows + 10 columns + 1 DAS global, `num_bins = 160` spanning `[-5.0, 26.75]` Teq, `value_mode = next_piece`, `global_dim = 10`). Uses **exact raw 3 binary/coordinate planes** (`filled`, `coord_row`, `coord_col`) — zero hand-crafted well features.
- **Two-phase scaffold (zero permanent shaping):**
  - **Phase 1 (`0 → 4,000` opt steps):** Temporary 0-hole starting well (`--phase1-seed-frac 0.50`, `--seed-max-h 6`, `--off-target-tet-mult 0.35`) so each arm cleanly enters its assigned well basin (`c0` vs. `c9`).
  - **Phase 2 (`4,000 → max_opt_steps`):** Reward shaping **100% OFF** (`1.0×` raw NES score on every column, `phase2_seed_frac = 0.0`, replay buffer and in-flight episodes flushed, cosine LR decay). All reported checkpoints (`best.pt`, `best_ema.pt`, `latest.pt`) and evaluations are strictly from unshaped Phase 2 on unseeded `L = 0` games.
- **Exact equal compute & paired evaluation:** Both arms train for identical optimizer step counts on the same Air M5 MPS process, evaluated on the exact same held-out piece seeds (`eval_seed = 90,000,000` dev, `final_eval_seed = 91,000,000` 500-game paired shootout).

### Upfront Falsification Controls (Mandatory Before Declaring a Verdict)
Per [AGENTS.md](../../AGENTS.md), we will not declare a winner from an under-converged 1-ply score alone:
1. **Convergence & Well-Purity Gate (Stage 1 → Stage 2):** Inspect the `eval_every_opt = 4000` curve at 16k steps (`4k` scaffold + `12k` unshaped). Run Stage 2 (`16k → 32k` unshaped continuation) if **either** arm is `< 360k` 1-ply EMA **or** gained `> +5k` over the last 4k steps (benchmarking against 10 Hz L19 `S1b`'s 350k–364k band, noting DAS+QT is strictly *more* capable than pure 10 Hz). At both Stage 1 and Stage 2 closeout, verify assigned-well Tetris purity (`≥ 85%` in `c0` / `c9` from `tetris_well_hist`) so neither arm silently abandoned its basin in Phase 2, and compare `latest.pt` vs. `best_ema.pt` to confirm zero dev-seed selection bias.
2. **Level 19 DAS+QT OOD Probe Gate (Before `2ply_k5`):** Run a fast (< 10s) OOD check on both converged arms verifying reachable alive `clean_H6 > 3hole_H6` for both `c0` and `c9` at `das = 16` and `das = 0`, plus a bounded symmetric dead-stack `spire_H18` cap before trusting `2ply_k5` rankings.
3. **200-game Paired `2ply_k5` Shootout (`seed = 91,000,000`, `--max-parents-chunk 1024`):** Verify whether the `c0` vs. `c9` gap persists, widens, or narrows under exact 2-ply DAS+QT search (eliminating 1-ply tactical slack confounders).
4. **500-game Horizontal Mirror Counterfactual Control (`seed = 91,000,000`):** Evaluate both converged `c0` and `c9` checkpoints natively and horizontally mirrored under true DAS+QT physics. Exact `next_piece` + `das_qt` mirror contract: bit-reverse `rows` (`col c ↔ 9 − c`), swap chiral output heads `L ↔ J` (`2 ↔ 3`) and `S ↔ Z` (`5 ↔ 6`) **before** multiplying by un-mirrored `NES_TRANSITION_PROB[prev_piece, q]`, and keep `das_u8` unchanged. **2×2 Falsification Rule:** a genuine physics-driven win requires the mirrored opponent to flip signs under true DAS+QT physics (for example, if `c9` beats `c0` natively, `c0_mirrored` playing right-well must also beat `c9_mirrored` playing left-well; otherwise the gap is a training/convergence artifact). The mirror script will be unit-tested and reviewed before Stage 3 runs.
5. **Survival & Behavioral Autopsy:** Always report `surv90` (`surv_m10_pct`), `surv99` (`surv_m1_pct`), and `surv100` from `final_shootout.json` / `metrics.jsonl` (preventing line-99 sell-out confusion), TRT%, well purity, QT% / WC% / LowD% / AvgD, and column height profiles `AvgH[0..9]`.

---

## 3. Exact Commands & Same-Host Air M5 Time Budget

All Air M5 MPS rates are anchored directly on [time_estimation.md](file:///Users/gregcannon/Documents/StackRabbit/docs/time_estimation.md) and gravity-2 `das_qt` `rc_s` logs (`l26_29_{bootstrap_rc_s_12k,bootstrap_rc_s_cont24k,myopic_ctrl}`): pure training throughput is **~405 agg_opt/min** thermally soaked (`32,000 ÷ 405 = 79.0 min`), gravity-2 branching is **22.75 boards/move**, 100-line L19 1-ply eval runs at **~40.3k boards/s** (`28.2s` per 200g model → `1.88 min` per 2-arm `online + ema` milestone; `72.0s` per 500g eval), and gravity-2 `2ply_k5` runs at **`16.8 ms/mv`** with `--max-parents-chunk 1024` (`1.33×` L29's `12.6 ms/mv`). Peak unified memory for 2 lockstep `rc_s` arms is **~4.1–4.3 GB / 16 GB** (verified safe).

### Stage 1 — Lockstep `c0` vs. `c9` Pilot (`0 → 16k` opt/arm, `4k` scaffold + `12k` unshaped)
- **Suite:** `l19_100l_dasqt_rc_s_c0_c9_16k`
- **Command:**
  ```bash
  .venv_dig/bin/python3 -u experimental/tabula_rasa_pilot/run_multi_arm.py \
    --suite-name l19_100l_dasqt_rc_s_c0_c9_16k \
    --arms c0:0,c9:9 \
    --input-speed das_qt \
    --start-level 19 --fixed-level --max-lines 100 \
    --model-size rc_s --value-mode next_piece \
    --num-bins 160 --num-games 256 --batch-size 512 \
    --replay-ratio 2.5 --replay-capacity 250000 \
    --seed-max-h 6 --phase1-seed-frac 0.50 --phase2-seed-frac 0.0 \
    --off-target-tet-mult 0.35 \
    --scaffold-opt-steps 4000 --max-opt-steps 16000 \
    --lr 3e-4 --lr-min 3e-5 --td-lambda 0.90 --regret-scale 0.15 \
    --min-tau 0.02 --max-tau 0.30 --late-temp-scale 0.50 \
    --max-pieces 600 --eval-max-pieces 500 \
    --eval-every-opt 4000 --eval-games 200 --final-eval-games 500 \
    --seed 192901 --eval-seed 90000000 --final-eval-seed 91000000 \
    --overwrite
  ```
- **Air M5 ETA (single point estimate):** **91.2 min** (`79.0m` train + `1.6m` Phase-2 warmup + `7.0m` 4×200g evals + `3.6m` 500g final shootout).

### Stage 2 — Lockstep Unshaped Continuation (`16k → 32k` opt/arm, if Stage 1 gate triggers)
- **Suite:** `l19_100l_dasqt_rc_s_c0_c9_cont32k`
- **Command:**
  ```bash
  .venv_dig/bin/python3 -u experimental/tabula_rasa_pilot/run_multi_arm.py \
    --suite-name l19_100l_dasqt_rc_s_c0_c9_cont32k \
    --arms c0:0,c9:9 \
    --init-ckpts c0:experimental/tabula_rasa_pilot/runs/l19_100l_dasqt_rc_s_c0_c9_16k/c0/latest.pt,c9:experimental/tabula_rasa_pilot/runs/l19_100l_dasqt_rc_s_c0_c9_16k/c9/latest.pt \
    --input-speed das_qt \
    --start-level 19 --fixed-level --max-lines 100 \
    --model-size rc_s --value-mode next_piece \
    --num-bins 160 --num-games 256 --batch-size 512 \
    --replay-ratio 2.5 --replay-capacity 300000 \
    --phase2-seed-frac 0.0 \
    --scaffold-opt-steps 0 --max-opt-steps 16000 \
    --lr 1.5e-4 --lr-min 1.5e-5 --td-lambda 0.92 --regret-scale 0.15 \
    --min-tau 0.02 --max-tau 0.25 --late-temp-scale 0.35 \
    --max-pieces 600 --eval-max-pieces 500 \
    --eval-every-opt 4000 --eval-games 200 --final-eval-games 500 \
    --seed 192902 --eval-seed 90000000 --final-eval-seed 91000000 \
    --overwrite
  ```
- **Air M5 ETA (single point estimate):** **93.6 min** (`79.0m` train + `1.6m` warmup + `9.4m` `init` + 4×200g evals + `3.6m` 500g final shootout).

### Stage 3 — Falsification Controls: OOD Probe + 200g Paired `2ply_k5` + 500g Mirror Counterfactual
- **Level 19 DAS+QT OOD probe:** `< 10s`.
- **200-game paired `2ply_k5` (`seed = 91,000,000`, `--max-parents-chunk 1024`):** **29.1 min** (`2 arms × 200g × ~260 mv/g × 16.8 ms/mv`; **14.6 min** for 100g if gap is already ≥ 4σ).
- **500-game 2×2 Mirror Counterfactual + behavioral autopsy (`seed = 91,000,000`):** **4.8 min** (`4 × 72.0s`).
- **Total Stage 3 ETA:** **34.0 min** (200g 2-ply) / **19.5 min** (100g 2-ply).
- **Total S1 + S2 + S3 Project ETA:** **~3h 39m** (~219 min).

---

## 4. Progress Checklist
- [x] **Pre-Launch Gate:** 3-reviewer audit complete — Script & CLI (**PASS**, 0 HIGH, 0 MEDIUM), Logic & Compliance (**PASS**, 0 HIGH, 3 MEDIUM plan tightenings applied), Efficiency & ETA (4 HIGH ETA underestimates fixed + `--eval-every-opt 4000` + `--max-parents-chunk 1024` applied; 4.1–4.3 GB RAM verified safe).
- [x] **Stage 1:** Run `l19_100l_dasqt_rc_s_c0_c9_16k` (16k opt/arm, **90.0m actual** vs. 91.2m est, −1.3% Merit) and logged to `time_estimation.md`.
- [x] **Stage 2:** Run `l19_100l_dasqt_rc_s_c0_c9_cont32k` (+16k opt/arm, **89.9m actual** vs. 93.6m est, −4.0% Merit) and logged to `time_estimation.md`.
- [x] **Stage 3:** Ran OOD/reachability probes + 500g 2×2 horizontal mirror counterfactual + `AvgH[0..9]` autopsy (3.75m actual vs. 4.8m est; skipped 30m `2ply_k5` by user decision since 1-ply is clearly tied); recorded final verdict below and updated [2026-12-27_l18_29_das_qt_plan.md](2026-12-27_l18_29_das_qt_plan.md).

---

## 5. Experimental Results Log

### Stage 1 Results (`l19_100l_dasqt_rc_s_c0_c9_16k`, 90.0m actual vs. 91.2m est, −1.3% Merit)
- **Throughput & Memory:** Sustained `381–394 agg_opt/min` (`29.8–30.9k b/s`, flat `3.20 GB` MPS RAM, ~42k games/arm).
- **Dev Progression (200g `seed = 90M`, Online / EMA):**
  - `opt 4,000` (end of scaffold): `c0` 171.6k / 178.7k (`c0:100%`) vs. `c9` 214.9k / 209.3k (`c9:100%`)
  - `opt 8,000`: `c0` 281.2k / 311.9k (`51.5%` surv) vs. `c9` 305.4k / 315.2k (`46.5%` surv)
  - `opt 12,000`: `c0` 352.5k / 364.7k (`64.5%` surv) vs. `c9` 355.8k / 374.3k (`71.0%` surv)
  - `opt 16,000`: `c0` **376.2k** / 361.9k (`71.5%` surv) vs. `c9` **371.2k** / 364.6k (`71.0%` surv)
- **Held-Out 500-Game Paired Shootout (`seed = 91,000,000`, 1-ply, zero selection bias `latest.pt` EMA):**

| Arm | `latest.pt` EMA Mean ± SE (Med / Max) | `surv90` / `surv99` / `surv100` | TRT% | Well Purity | QT% / WC% / LowD% / AvgD | Paired `c0 − c9` |
|---|---|---:|---:|---:|---|---:|
| **`c0` (Left)** | **369,851 ± 3,868** (385.2k / 503.2k) | **87.6% / 81.2% / 72.8%** | 56.9% | **99.74%** | **2.8% / 86.6% / 3.8% / 15.60** | LEADER |
| **`c9` (Right)** | 361,309 ± 4,401 (384.4k / 519.6k) | 84.2% / 74.8% / 69.0% | 57.0% | **99.72%** | 4.2% / 84.1% / 7.0% / 15.19 | **−8,542 ± 5,200 (−1.64σ)** |

*(Best-checkpoint shootout matched: `c0 best.pt@16k` 364,670 ± 4,215 [`surv90/99/100 = 84.4/76.6/70.0%`] vs. `c9 best_ema.pt@12k` 355,976 ± 4,499 [`81.4/70.2/63.2%`], paired `c0 − c9 = +8,694 ± 5,647` [`+1.54σ`]. Both arms passed ≥ 85% well purity at 99.7%+ and were still surging online in `12k → 16k`, triggering Stage 2 continuation.)*

### Stage 2 Results (`l19_100l_dasqt_rc_s_c0_c9_cont32k`, 89.9m actual vs. 93.6m est, −4.0% Merit)
- **Throughput & Memory:** Sustained `373 agg_opt/min` (`29.6k b/s`, flat `3.20 GB` MPS RAM, ~16.1k additional games/arm).
- **Dev Progression (200g `seed = 90M`, EMA / Online):**
  - `init` (16k): `c0` 361.9k vs. `c9` 364.6k
  - `+4k` (20k): `c0` 375.2k / 379.2k vs. `c9` 365.6k / 369.4k
  - `+8k` (24k): `c0` **390.1k** / 389.4k vs. `c9` **389.9k** / 376.4k
  - `+12k` (28k): `c0` 381.8k / 389.5k vs. `c9` 389.5k / 381.3k
  - `+16k` (32k): `c0` **391.6k** / 388.9k (76.0% surv, 60% TRT) vs. `c9` **396.1k** / 382.0k (80.0% surv, 60% TRT)
- **Held-Out 500-Game Paired Shootout (`seed = 91,000,000`, 1-ply, `latest.pt == best_ema.pt` on both arms):**

| Arm | Mean ± SE (Med / Max) | `surv90` / `surv99` / `surv100` | TRT% | Well Purity | QT% / WC% / LowD% / AvgD | Paired `c9 − c0` |
|---|---|---:|---:|---:|---|---:|
| **`c9` (Right)** | **385,751 ± 3,687** (400.8k / **561.6k**) | **90.2%** / 80.2% / 74.2% | 59.2% | **99.76%** | 3.8% / 84.5% / 6.0% / 15.29 | LEADER |
| **`c0` (Left)** | 381,746 ± 4,015 (**401.8k** / 540.4k) | 88.2% / **80.4%** / **74.4%** | **59.5%** | **99.79%** | **2.6% / 86.5% / 3.5% / 15.63** | **−4,006 ± 5,011 (−0.80σ)** |

### Stage 3 Autopsy — OOD Probes, Column Profiles & Mirror Control (`3.75m` actual vs. `4.8m` est)
- **Learned DAS+QT reachability cliffs (`L = 20`, mean over 7 pieces, Teq):**
  - `c0`: `empty = 12.46`, `c0_H4/H6/H8/H10/H12(d16) = 12.70 / 12.71 / 12.32 / 3.39 / 0.20`, `3hH6 = 8.87`, `spire_H18 = 3.41`.
  - `c9`: `empty = 12.31`, `c9_H4/H6/H8/H10/H12(d16) = 12.72 / 12.76 / 12.58 / 11.77 / 7.93`, `3hH6 = 9.52`, `spire_H18 = 10.86`.
- **Native Stack Profiles (`AvgH[0..9]`):**
  - `c0_native`: `[1.05, 3.95, 4.55, 5.14, 5.71, 6.16, 6.53, 6.76, 7.16, 7.48]` (mean maxH 8.61).
  - `c9_native`: `[6.82, 6.35, 6.01, 5.96, 5.96, 5.90, 5.57, 5.02, 4.14, 1.08]` (mean maxH 8.11 — 0.50 rows lower).
- **500-game 2×2 Mirror Counterfactual:** Mirroring crashed both converged arms (`c0_mirr_as_c9 = 278.8k` [−102.9k, 36.2% surv] vs. `c9_mirr_as_c0 = 272.6k` [−113.1k, 18.4% surv], paired `+6.2k ± 8.2k`), confirming both specialized tightly to the true asymmetric DAS+QT cliffs.
- **Final Verdict (NNB):** Unlike pure 10 Hz L19 (where `c0` beat `c9` by +13.9k), under **NNB DAS+QT Level 19**, QuickTaps + slow-taps completely erase `c0`'s edge: `c9` and `c0` are statistically tied at **385.8k vs. 381.7k** (`+4.0k ± 5.0k`, `+0.80σ`). Combined with `c9`'s massive Level 29 transition advantage, **`c9` (right well) is the clear end-to-end winner for NNB L19 → 29+ DAS+QT**.

---

## 6. Phase 2: 18-Frame Reaction Time Next-Box (`das_qt_rt18`) Warm-Started A/B

Following the NNB tie, the user approved extending the study to **18-frame Reaction Time Next-Box (`das_qt_rt18`)** (`reactionTime = 18`, `enableQuicktaps = true`, `DasRtMoveTables::searchRt` two-stage decision policy), warm-started from the converged `cont32k` NNB checkpoints.

### Implementation & Verification Summary
- **C++ engine (`experimental/tabula_rasa_pilot/selfplay_env.cpp`):** Added `PilotInputMode::DasQtRt18 = 4`, `tr_env_score_rt_plans`, `tr_env_step_rt`, `deadPieceMask` with top-row `0x078U` fast path, `clearRtPlans()`, and NaN/inf pre-validation.
- **Python RL loop (`train_pilot.py`, `run_multi_arm.py`):** Wired `das_qt_rt18`, `compute_rt18_plan_q_values`, exact zero-bias `rt_mode=True` Retrace(λ) (zeroing `v_cur_next[-1]` on partial-`deadPieceMask` top-outs), and `--allow-cross-regime-init` warm-start.
- **Code review & tests:** Passed mandatory 3-reviewer audit (**Logic & Physics**, **Perf & Scale**, **Readability & API**); fixed all HIGH & MEDIUM findings; recompiled cleanly (`-Wall -Wextra -Werror`) and passed all 4 full test suites (`selfplay_env_test`, `test_train_pilot`, `test_multi_arm`, `test_deep_search`).
- **Rule-5 Timing Slice (`slice_rt18_400`, 6.7m):**
  - Measured Air M5 steady-state throughput: **`212 agg_opt/min`** (`40.8k boards/s`, flat **`4.23 GB`** MPS RAM, ~43.2 unique `(cellIdx, dasAfter)` candidates/move vs. 22.3 in NNB).
  - Day-One NNB weights started at `c0` 73.5k / `c9` 85.5k (`LowD = 34–35%`, OOD on suboptimal-DAS paths `das = 1..9` exposed by `searchRt`); within just **400 opt steps**, `c0` online already healed to **330,044** (`c9` online **183,119**).

### Stage 4 — Lockstep 18f RT Warm-Started A/B (`0 → 12k` opt/arm, unshaped)
- **Suite:** `l19_100l_dasqt_rt18_rc_s_c0_c9_12k`
- **Warm-start:** `c0` & `c9` from `l19_100l_dasqt_rc_s_c0_c9_cont32k/{c0,c9}/latest.pt` (`--allow-cross-regime-init`, `--scaffold-opt-steps 0`).
- **Command:**
  ```bash
  .venv_dig/bin/python3 -u experimental/tabula_rasa_pilot/run_multi_arm.py \
    --suite-name l19_100l_dasqt_rt18_rc_s_c0_c9_12k \
    --arms c0:0,c9:9 \
    --init-ckpts c0:experimental/tabula_rasa_pilot/runs/l19_100l_dasqt_rc_s_c0_c9_cont32k/c0/latest.pt,c9:experimental/tabula_rasa_pilot/runs/l19_100l_dasqt_rc_s_c0_c9_cont32k/c9/latest.pt \
    --allow-cross-regime-init \
    --input-speed das_qt_rt18 \
    --start-level 19 --fixed-level --max-lines 100 \
    --model-size rc_s --value-mode next_piece \
    --num-bins 160 --num-games 256 --batch-size 512 \
    --replay-ratio 2.5 --replay-capacity 250000 \
    --phase2-seed-frac 0.0 \
    --scaffold-opt-steps 0 --max-opt-steps 12000 \
    --lr 1.5e-4 --lr-min 1.5e-5 --td-lambda 0.90 --regret-scale 0.15 \
    --min-tau 0.02 --max-tau 0.25 --late-temp-scale 0.35 \
    --max-pieces 600 --eval-max-pieces 500 \
    --eval-every-opt 4000 --eval-games 200 --final-eval-games 500 \
    --seed 191801 --eval-seed 90000000 --final-eval-seed 91000000 \
    --overwrite
  ```
- **Air M5 ETA (single point estimate):** **135.1 min (~2h 15m)** (`24,000 agg_opt ÷ 205 agg_opt/min = 117.1m` thermally soaked train + `1.8m` warmup + `10.2m` `init` & 3×200g evals @ `48.3s`/200g + `6.0m` 500g final shootout @ `2.0m`/500g).

### Phase 2 Checklist
- [x] Implement `das_qt_rt18` in C++ & Python, pass 3-reviewer code audit & all 4 full test suites.
- [x] Run Rule-5 400-step timing slice (`slice_rt18_400`, 6.7m) and log measured rate to `time_estimation.md`.
- [x] **Stage 4:** Run `l19_100l_dasqt_rt18_rc_s_c0_c9_12k` (12k opt/arm, **135.8m actual** vs. 135.1m est, **+0.5% Merit**) and logged to `time_estimation.md`.
- [x] **Stage 5:** Single-arm `c9` 18f RT continuation `l19_100l_dasqt_rt18_rc_s_c9_cont24k` (`12k → 24k` opt, **72.0m actual** vs. 70.0m est, **+2.9% Merit**) and logged to `time_estimation.md`.

### Stage 4 Results (`l19_100l_dasqt_rt18_rc_s_c0_c9_12k`, 135.8m actual vs. 135.1m est, +0.5% Merit)
- **Throughput & Memory:** Sustained `197–227 agg_opt/min` (`35.7k b/s` overall, flat `3.20–4.23 GB` MPS RAM, ~10.4k games/arm).
- **Dev Progression (200g `seed = 90,000,000`, Online / EMA):**
  - `init` (0 steps, Day-One NNB weights): `c0` 73.7k / 73.7k (`c0:96%`, LowD 35.3%) vs. `c9` 90.0k / 90.0k (`c9:99%`, LowD 34.7%)
  - `opt 4,000`: `c0` 381.7k / 394.8k (`75.5%` surv, `c0:100%`, LowD 6.2%) vs. `c9` 383.0k / 374.0k (`71.5%` surv, `c9:100%`, LowD 13.4%)
  - `opt 8,000`: `c0` 390.0k / **407.1k** (`81.5%` surv, `c0:100%`, LowD 8.6%) vs. `c9` 389.2k / 389.3k (`72.0%` surv, `c9:100%`, LowD 13.3%)
  - `opt 12,000`: `c0` 394.3k / 402.6k (`74.0%` surv, `c0:100%`, LowD 8.3%) vs. `c9` **395.0k / 403.8k** (`82.5%` surv, `c9:100%`, LowD 12.4%)
- **Held-Out 500-Game Paired Shootout (`seed = 91,000,000`, 1-ply, zero selection bias `latest.pt` EMA @ `opt 12,000`):**

| Arm | Mean ± SE (Med / Max) | `surv90` / `surv99` / `surv100` | TRT% | Well Purity | LowD% / AvgD | Paired `c9 − c0` |
|---|---|---:|---:|---:|---:|---:|
| **`c9` (Right)** | **397,399 ± 3,961** (**417.8k** / 526.8k) | **90.6% / 81.4% / 73.8%** | **62.0%** | **99.80%** (`7483/7498`) | 12.8% / 14.25 | LEADER |
| **`c0` (Left)** | 394,684 ± 3,893 (410.4k / **540.8k**) | 88.4% / 78.8% / 72.4% | 61.8% | **99.79%** (`7430/7446`) | **8.5% / 14.85** | **−2,715 ± 5,168 (−0.53σ)** |

*(Best-checkpoint shootout also tied: `c9 best_ema@12k` 397,399 ± 3,961 vs. `c0 best_ema@8k` 392,717 ± 3,938 [`surv90/99/100 = 89.4/82.6/76.6%`], paired `c9 − c0 = +4,682 ± 5,168` [`+0.91σ`]. Note: `QT%` and `WC%` telemetry currently report `0.0%` under `das_qt_rt18`.)*
- **Phase 2 Takeaway:** Just like NNB DAS+QT, **18-frame RT Next-Box DAS+QT shows a dead statistical tie** on general 100-line Level 19 stacking (**397.4k vs. 394.7k**, `+2.7k ± 5.2k`, `+0.53σ`), and both arms gained **+11.6k–12.9k** over their converged NNB warm-starts (`385.8k` / `381.7k`). Combined with `c9`'s huge Level 29 transition advantage, **`c9` (right well) is the clear end-to-end winner for 18f RT L19 → 29+ DAS+QT as well**.

### Stage 5 Results (`l19_100l_dasqt_rt18_rc_s_c9_cont24k`, 72.0m actual vs. 70.0m est, +2.9% Merit)
- **Throughput & Memory:** Sustained `177–229 opt/min` (`32.8k b/s` overall, flat `3.19–4.22 GB` MPS RAM, ~10.1k additional games).
- **Dev Progression (200g `seed = 90,000,000`, Online / EMA):**
  - `init` (12k): `395.0k / 403.8k` (`82.5%` surv, `62%` TRT, LowD 12.4%)
  - `+4k` (16k): `354.0k / 379.1k` (`73.0%` surv, `60%` TRT, LowD 13.7% — transient restart dip)
  - `+8k` (20k): `375.7k / 390.2k` (`76.0%` surv, `61%` TRT, LowD 11.7%)
  - `+12k` (24k): **`399.3k / 404.4k`** (`80.5%` surv, `61%` TRT, LowD **`11.3%`**, 99.3L)
- **Held-Out 500-Game Evaluation (`seed = 91,000,000`, 1-ply, `latest.pt == best_ema.pt` @ `opt 24,000`):**
  - **`c9` @ `24k`:** **`398,724 ± 3,655`** (med `415,600`, max **`543,600`**, **`98.0L`**, **`surv90/99/100 = 92.8% / 83.6% / 78.0%`**, `61.4%` TRT, `c9:99.68%` [`7492/7516`], **`LowD = 11.73%`**, `AvgD = 14.44`, `handoff_das_ge15 = 97.9%`).
  - vs. `c9` @ `12k`: **+1,325 mean**, **+16.8k max**, **+4.2pp `surv100`** (`73.8% → 78.0%`), **+2.2pp `surv90/99`**, and **−1.1pp `LowD`** (`12.8% → 11.73%`).
- **Takeaway:** `c9` 18f RT `rc_s` 1-ply is now **much safer and cleaner** (`92.8/83.6/78.0%` survival, `98.0L`, `11.7%` LowD, `404.4k` dev EMA / `398.7k` held-out) and effectively saturated for 1-ply `rc_s`. Next major levers for both NNB and 18f RT champions are `rc_m` capacity and/or 2-ply search (`2ply_k5` / `V2_diff` distillation), followed by the full L18 → 29+ pipeline.
