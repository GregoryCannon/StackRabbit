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

---

## Phase 3: L26→29 Center-Well Pre-Seeding, 10 Hz Seam, 2-Ply Shootouts & `V2_diff` Distillation

### Checklist
- [x] **DAS+QT center-well pre-seeding** (`l26_29_seam_aware_center`, `l26_29_seam_aware_c9_center` warm, `l26_29_seam_aware_c9_center_cold`).
- [x] **10 Hz NNB L26→29 seam pipeline** (`l29_10hz_s_empty_16k`, `l26_29_10hz_bootstrap_s_16k`, `l29_10hz_s_seam_grounded`, `l26_29_10hz_myopic_ctrl`, `l26_29_10hz_seam_center`, `l26_29_10hz_c0_center`).
- [x] **Step 2A:** 2-ply (`k1 = 5`) shootout of all 3 DAS+QT `c9` variants (`c9,empty`, n = 175).
- [x] **Step 2B:** `1ply` vs. `2ply_k5` vs. `2ply_k10` shootout on winning DAS+QT and 10 Hz pairs.
- [x] **Pipeline & Audit:** Extended `harvest_2ply_7head.py` and `distill_2ply.py` for `das_qt`, `stationary`, and `start_level=26`; passed `test_distill_2ply.py`, 4-regime smoke test, and 3-reviewer read-only audit panel.
- [x] **Step 3:** Harvested four `k1 = 5` datasets, distilled with `V2_diff` (`diff_weight=3.0`, `lr=2e-4`, 16 epochs for L26–28; `diff_weight=1.0`, `lr=1e-4`, 6 epochs for L29), verified on full 500-game stitched `200 → topout` evaluations, and wired winners into `inspector_server.py`.

### Center-Well Pre-Seeding (DAS+QT L26→29)
Pre-seeding center wells (`c3..c7` at lines 210–226) tested whether an agent that starts in an edge well (`c0` or `c9`) learns to pivot into a center well before Level 29:
- `l26_29_seam_aware_center` (12k cold, 35.8m, `c0`: 63%): 500-game empty 208,129; stitched 205,067 (L29 unconditional 32.8k, 188 `c2..c7` handoffs, 74 `c0 → c2..c4` switches — 2× baseline, `c9`: 9, seam bias −2,663).
- `l26_29_seam_aware_c9_center` (8k warm from `bootstrap_cont24k`, 24.1m, `c9`: 93%): 500-game empty 212,137 (1-ply record); stitched `c9` stratum 217,588 (`c0` 199,097, messy 186,406, empty 204,010; seam bias −2,418).
- `l26_29_seam_aware_c9_center_cold` (12k cold, 30.0m, `c9`: 91%): 500-game empty 208,535 (90.4% surv230); stitched `c9` stratum 216,789 (L29 conditional 35,579, 99.8% DAS ≥ 15, max height 7.64, holes 1.92, seam bias −4,149).

**Why `c0` pivots harder than `c9`:** On DAS+QT Level 29, `c0` at H = 4 is worth 5.1k (a +57k gap to `c3`, driving strong pivot urgency), whereas `c9` at H = 4 is worth 46.7k (only a +15k gap to `c3`, so `c9` models still hold right well cleanly while improving stack shape and DAS charge).

### 10 Hz NNB L26→29 Seam Pipeline
At 10 Hz on Level 29 (`gravity=1`), reachability collapses sharply: `c0` and `c1` are dead even at H = 4, `c2` and `c8` reach H = 6, `c3..c8` reach H = 12, and `c4..c7` reach H = 14.
- `l29_10hz_s_empty_16k` (21.3m): 500-game empty 8,986 ± 421 (4.4 lines, 7.9% TRT, `c4`: 100%).
- `l26_29_10hz_bootstrap_s_16k` (26.3m): 500-game empty 162,828 ± 2,030 (76.6% surv230, 55.4% TRT, `c2`: 80%).
- `l29_10hz_s_seam_grounded` (15.2m, 12k polish on 11,997-board `l29_10hz_handoff_train_pool.npz` at 50%): 500-game empty 10,376 ± 504 (13.5% TRT, `c4`: 99%). Value matrix peaks cleanly at H = 8 two-Tetris setups (`c3..c7`: 47.8k–50.4k) vs. 33k–36k at H = 4 and 8.3k empty.
- `l26_29_10hz_myopic_ctrl` (16k, 26.5m): 500-game empty 176,296; stitched 170,525 ± 2,572 (surv230 69.8%, L29 unconditional 2,576, 5.1% TRT, 6.44 holes).
- `l26_29_10hz_seam_center` (16k, 27.1m, `c9`: 76%): 500-game empty 181,138; stitched 176,205 ± 2,506 (surv230 78.8%, L29 unconditional 7,436 [2.89×], 22.3% TRT, 4.31 holes, paired +5,681 ± 2,827; L29+ = +4,860 ± 621, z = +7.82).
- `l26_29_10hz_c0_center` (16k, 27.2m, `c0`: 40%): 500-game empty **186,250 ± 2,384** (new 10 Hz 1-ply record, 81.6% surv230, 62.6% TRT); stitched 500-game **176,698 ± 2,604** (L29 unconditional 9,380, L29 conditional 11,904, 27.7% L29 TRT) vs. `c9`-dominant `l26_29_10hz_seam_center` 176,351 ± 2,508 (L29 unconditional 7,582, 23.2% TRT).

### Step 2A: DAS+QT `c9` Variants `2ply_k5` Shootout (`c9,empty`, n = 175)

| L26 Model | TOTAL | L26 | L29u | L29c | surv230 | TRT29 | L26 / L29 ms/mv |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`c9_center_cold`** | **238,005 ± 4,138** | 197,702 | **40,303** | **42,488** | 94.9% | **15.8%** | 16.3 / 12.4 |
| `c9_center_warm` | 237,890 ± 4,100 | **203,467** | 34,423 | 36,072 | **95.4%** | 14.6% | 16.4 / 12.2 |
| `seam_aware` | 235,603 ± 4,270 | 197,711 | 37,893 | 40,933 | 92.6% | **15.8%** | 16.0 / 12.3 |

`c9_center_cold` was selected as the DAS+QT teacher because it tied for highest total score while achieving the strongest Level 29 handoff payout (+5.9k unconditional / +6.4k conditional over `c9_center_warm`).

### Step 2B: `1ply` vs. `2ply_k5` vs. `2ply_k10` Shootout

| Regime (Strata, n) | Search | TOTAL | L26 | L29u | L29c | surv230 | TRT29 | L26 / L29 ms/mv |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DAS+QT (`c9,empty`, n = 175) | 1-ply | 213,642 ± 4,923 | 180,636 | 33,007 | 36,558 | 90.3% | 14.7% | 0.5 / 0.4 |
| DAS+QT (`c9,empty`, n = 175) | **`2ply_k5`** | **238,005 ± 4,138** | **197,702** | 40,303 | 42,488 | **94.9%** | 15.8% | 16.3 / 12.4 |
| DAS+QT (`c9,empty`, n = 175) | `2ply_k10` | 238,120 ± 4,151 | 197,611 | **40,509** | **42,705** | **94.9%** | **16.2%** | 35.4 / 23.1 |
| 10 Hz (`c0,empty`, n = 300) | 1-ply | 186,409 ± 3,154 | 177,301 | 9,108 | 11,244 | 81.0% | 27.4% | 0.4 / 0.2 |
| 10 Hz (`c0,empty`, n = 300) | **`2ply_k5`** | **209,239 ± 2,673** | **194,615** | **14,624** | **16,012** | 91.3% | **33.7%** | 11.5 / 6.0 |
| 10 Hz (`c0,empty`, n = 300) | `2ply_k10` | 207,973 ± 2,611 | 194,487 | 13,486 | 14,712 | **91.7%** | 29.5% | 21.9 / 10.6 |

**Verdict:** `k1 = 5` is the unambiguous winner across both regimes (+24,363 on DAS+QT, +22,830 on 10 Hz, with **zero** marginal gain from `k1 = 10` at ~2× runtime).

### Step 2C: Exact `2ply_k5` Seam-Aware vs. Myopic Control Comparison

Both controls and both champions are **undistilled** cold-starts with identical architecture, step budget, LR schedule (`3e-4 → 3e-5`), `td_lambda=0.9`, `off_target_tet_mult=1.0`, and `start_pool_frac=0.6` (`rc_s`, 12k steps for DAS+QT; `s`, 16k steps for 10 Hz); the only differences are `seam_ckpt` (none vs. Level 29 oracle) and start-pool well distribution. In `eval_l26_29_2ply_shootout.py`, `L26` runs until line 230 **including** the final line clear/Tetris that crosses 230, and `L29u` counts strictly points scored **after** that crossing clear (0 on pre-230 top-outs), so `TOTAL = L26 + L29u`.

| Regime (`2ply_k5`) | Myopic Control | Seam-Aware Champion | Paired Total Delta | Paired L26 Delta *(incl. crossing clear)* | Paired L29u Delta *(after 230)* | surv230 | Handoff Holes | TRT29 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DAS+QT** (`c9,empty`, n = 175) | 214,414 ± 3,920 *(L26 192.2k / L29u 22.2k)* | **238,005 ± 4,138** *(L26 197.7k / L29u 40.3k)* | **+23,591 ± 4,837** *(z = +4.88)* | +5,471 ± 3,330 *(z = +1.64, n.s.)* | **+18,120 ± 3,135** *(z = +5.78, 1.82×)* | 88.0% → **94.9%** | 2.58 → **1.39** | 12.2% → **15.8%** |
| **10 Hz** (`c0,empty`, n = 300) | 198,984 ± 2,475 *(L26 191.7k / L29u 7.3k)* | **209,239 ± 2,673** *(L26 194.6k / L29u 14.6k)* | **+10,255 ± 2,938** *(z = +3.49)* | +2,923 ± 2,565 *(z = +1.14, n.s.)* | **+7,332 ± 1,205** *(z = +6.08, 2.01×)* | 86.0% → **91.3%** | 4.83 → **3.98** | 15.1% → **33.7%** |

**Why the `L26` delta is slightly positive instead of negative:** Mathematically, a globally optimal myopic agent maximizing $E[\text{L26}]$ must satisfy $\text{L26}(\text{myopic}) \ge \text{L26}(\text{seam\_aware})$, since selling out is only optimal when it increases expected points into line 230. The slightly positive point estimates observed here reflect three factors rather than selling out being inherently suboptimal:
1. **Sampling noise (neither delta is significant):** 95% CIs are [−1,056, +11,998] on DAS+QT (`z = +1.64`) and [−2,104, +7,950] on 10 Hz (`z = +1.14`), so both still include zero and negative values.
2. **Start-pool mismatch on the evaluated strata:** `c9_center_cold` trained on `l26_train_start_pool_c9_center.npz` while `myopic_ctrl` trained on `l26_train_start_pool.npz` (evaluated on `c9,empty`), and 10 Hz `c0_center` trained on `l26_10hz_train_start_pool_c0_center.npz` while `myopic_ctrl` trained on `l26_10hz_train_start_pool_center.npz` (evaluated on `c0,empty`).
3. **Harder `V_terminal = 0` cliff & 1-ply → 2-ply shift:** With identical step budgets (12k / 16k), the myopic critic faces a sharp drop to 0 at line 230 (noisier backups near lines 220–229 about board health, and fewer clues about keeping the stack clean under `2ply_k5`), whereas the seam-aware value surface stays smooth straight through the seam (leaving fewer handoff holes: 1.39 vs. 2.58 on DAS+QT, 3.98 vs. 4.83 on 10 Hz, and higher `surv230`).

The unambiguous signal is the post-230 gain (`L29u`: **+18,120 ± 3,135**, `z = +5.78` on DAS+QT; **+7,332 ± 1,205**, `z = +6.08` on 10 Hz), which comfortably outweighs any realistic pre-230 sellout edge a perfectly converged myopic control could achieve. Notably, the **1-ply distilled DAS+QT champion** (220,824 on `c9,empty`) outperforms even the `2ply_k5` myopic control (214,414) by **+6,410** at ~30× lower latency.

### Step 3: `k1 = 5` Harvests & `V2_diff` 2-Ply Self-Distillation
- **Harvests** (`runs/distill_l26_29_harvests/`, 50% handoff/start pools, `batch_games=64`):

| Harvest | Games (clean + danger) | Boards / Decisions | Disagree% | H ≥ 14% | `v7` All-Zero% | Wall Time | Rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| `h_10hz_l29_k5.npz` | 800 + 400 | 130,641 / 26,471 | 22.92% | 41.00% | 5.53% | 2.9m | 70.1k uniq b/s |
| `h_dqt_l29_k5.npz` | 500 + 250 | 157,973 / 31,825 | 15.12% | 19.94% | 2.80% | 6.7m | 47.1k uniq b/s |
| `h_10hz_l26_k5.npz` | 600 + 300 | 329,091 / 65,850 | 12.13% | 10.75% | 0.34% | 12.6m | 67.6k uniq b/s |
| `h_dqt_l26_k5.npz` | 500 + 300 | 285,554 / 57,132 | 12.45% | 5.69% | 0.17% | 15.8m | 47.7k uniq b/s |

- **Distillation Training Summary** (`batch_size=512`, `k_pad=5`, `diff_delta=0.05`, warm-started from each teacher):

| Run | Recipe | Wall Time | `val_v7` (ep 0 → end) | `val_dis_top1` (best / end) | `val_regret` (ep 0 → best / end) | Selected Ckpt |
|---|---|---:|---:|---:|---:|---|
| `d_10hz_l29_k5_v2diff` | `diff_w=1.0`, `lr=1e-4`, 6 ep | 0.62m | 0.0121 → 0.0111 | 13.18% / 17.42% | 0.00100 → 0.00073 / 0.00074 | `latest.pt` |
| `d_dqt_l29_k5_v2diff` | `diff_w=1.0`, `lr=1e-4`, 6 ep | 1.01m | 0.0310 → 0.0302 | 10.64% / 16.06% | 0.00163 → 0.00157 / 0.00166 | `latest.pt` |
| `d_10hz_l26_k5_v2diff` | `diff_w=1.0`, `lr=1e-4`, 6 ep | 1.57m | 0.1083 → 0.1059 | — / 20.36% | 0.00387 → — / 0.00360 | *(underfit, superseded)* |
| `d_dqt_l26_k5_v2diff` | `diff_w=1.0`, `lr=1e-4`, 6 ep | 1.94m | 0.1187 → 0.1135 | 28.89% / 29.19% | 0.00494 → 0.00362 / 0.00367 | *(underfit, superseded)* |
| `d_10hz_l26_k5_v2diff_w3_e16` | `diff_w=3.0`, `lr=2e-4`, 16 ep | 4.25m | 0.1083 → 0.1040 | 26.11% / 30.81% | 0.00387 → 0.00345 / 0.00329 | `best_ema.pt` (ep 3) |
| `d_dqt_l26_k5_v2diff_w3_e16` | `diff_w=3.0`, `lr=2e-4`, 16 ep | 5.08m | 0.1187 → 0.1108 | 28.64% / 38.25% | 0.00494 → 0.00345 / 0.00361 | `latest.pt` (ep 16) |

- **Stitched `200 → topout` 1-Ply Verification (0.2–0.5 ms/move, ~30× faster than `2ply_k5`):**

| Regime | Eval Pool | Orig 1-ply | Distilled 1-ply (`V2_diff`) | Delta | surv230 | L29u / L29c | TRT29 |
|---|---|---:|---:|---:|---:|---:|---:|
| **DAS+QT** | **500g all strata** | 198,945 ± 3,011 | **213,646 ± 2,606** | **+14,701** | **87.8% → 94.2%** | 30.7k → 34.0k / 35.0k → 36.1k | 15.4% → 13.5% |
| **DAS+QT** | `c9,empty` (n = 175) | 213,642 ± 4,923 | **220,824 ± 4,601** | **+7,182** | 90.3% → 90.3% | 33.0k → 34.6k / 36.6k → 38.4k | 14.7% → 16.2% |
| **10 Hz** | **500g all strata** | 176,698 ± 2,604 | **180,676 ± 2,584** | **+3,978** | **78.8% → 80.4%** | 9.4k → 10.6k / 11.9k → 13.2k | 27.7% → 30.9% |
| **10 Hz** | `c0,empty` (n = 300) | 186,409 ± 3,154 | **188,070 ± 3,240** | **+1,661** | **81.0% → 81.7%** | 9.1k → 11.7k / 11.2k → 14.3k | 27.4% → 34.1% |

- **Takeaways:**
  - The stronger `diff_weight=3.0`, `lr=2e-4`, 16-epoch recipe was decisive: conservative `diff_weight=1.0`, 6 epochs was nearly flat (+1.4k DAS+QT / +0.2k 10 Hz), whereas `w3_e16` captured +14.7k on 500-game DAS+QT (+6.4 pp survival!) and +4.0k on 500-game 10 Hz at full 1-ply speed.
  - On `10hz_l26`, the `L0 H16 ≤ 1.0` OOD gate caught real late-epoch drift: `best_ema.pt` (ep 3, `H16=0.95`) beat `latest.pt` (ep 16, `H16=1.15`) by **+2,407** points and **+4.0 pp** survival.
  - Both distilled Level 29 value matrices remained calibrated (`10hz_l29` fixed `c2` H = 8 from 17.8k → 38.3k; `dqt_l29` lifted reachable center cells, e.g. `c3` H = 12 from 36.6k → 43.4k).
  - All four distilled winners are wired into `inspector_server.py` (`http://127.0.0.1:3030`) alongside the original baselines.

### Step 4: Transition-Horizon Divergence Analysis (When to Seam In)
To find the earliest line where the seam-aware agents meaningfully diverge from their myopic controls (for future `stationary → transition specialist → L29` stitching), we ran two complementary tests:

1. **Single-trajectory counterfactual scan** (300 shared empty-board games driven by the seam-aware policy, scoring identical legal moves with both `seam_aware` and `myopic_ctrl`):

| Regime | Lines | Disag% | SeamReg | MyopReg | Big ≥2k% | p90 Regret | `dH` | `dHole` | `dClr` | `dDAS` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DAS+QT** | `201–221` *(baseline)* | ~20–24% | ~550–850 | ~550–850 | ~7–11% | ~1.3k–2.1k | +0.08 | +0.04 | −0.03 | −0.16 |
| **DAS+QT** | `222–225` *(ramp)* | 26 → 34% | 668 → 1,230 | 491 → 1,234 | 11 → 18% | 2.2k → 4.1k | +0.07 | +0.02 | +0.00 | −0.46 |
| **DAS+QT** | **`226–229`** *(break)* | **42–49%** | **1,721–2,350** | 564–1,296 | **25–32%** | **6.0k–8.0k** | **+0.21** | **−0.15** | **−0.08** | **−0.56** |
| **10 Hz** | `200–221` *(baseline)* | ~15–20% | ~280–480 | ~280–480 | ~4–8% | ~0.6k–1.5k | +0.01 | +0.03 | +0.00 | — |
| **10 Hz** | `222–225` *(ramp)* | 23 → 30% | 404 → 594 | 401 → 629 | 6 → 11% | 1.1k → 2.1k | +0.04 | +0.04 | −0.01 | — |
| **10 Hz** | **`226–229`** *(break)* | **32–41%** | **630–1,035** | 379–781 | **12–16%** | **2.3k–3.2k** | **+0.18** | −0.06 *(−0.13 @229)* | **−0.09** | — |

On lines 226–229, DAS+QT holds back early clears (`dClr = −0.20` at 226), avoids holes (`dHole = −0.11 → −0.27`), stays taller (`dH = +0.39` at 226), and spends extra DAS (`dDAS = −0.32 → −0.90`); 10 Hz holds back clears (`dClr = −0.10 → −0.15` on 226–227) and builds taller (`dH = +0.12 → +0.26`) to stage H = 8 two-Tetris setups before cleaning holes at line 229.

2. **Fake-line horizon ablation vs. myopic controls** (holding fixed synthetic boards constant and sweeping only `lines = 200..229` to isolate pure horizon sensitivity):

| Global Line | **DAS+QT `SEAM`** `c4 − c9 @ H=8` | DAS+QT `MYOPIC` `c4 − c9 @ H=8` | **10 Hz `SEAM`** `c4 − c0 @ H=6` | 10 Hz `MYOPIC` `c4 − c0 @ H=6` |
|---:|---:|---:|---:|---:|
| **200** | −12.9k | −16.2k | −7.4k | −2.6k |
| **205** | −16.6k | −15.5k | **−1.7k** *(+5.7k)* | −1.0k |
| **210** | −11.3k | −13.2k | **+0.3k** *(+7.7k)* | +0.7k |
| **215** | **−4.3k** *(+8.6k)* | −7.8k | **+3.1k** *(+10.5k)* | +1.3k |
| **218** | **−1.0k** *(+12.0k)* | −5.7k | **+6.7k** *(+14.1k)* | +0.9k |
| **220** | **+1.9k** *(+14.8k)* | −2.6k | **+8.0k** *(+15.4k)* | +2.0k |
| **222** | **+6.4k** *(+19.3k)* | −0.6k | **+9.6k** *(+17.0k)* | −0.1k |
| **226** | **+18.1k** *(+31.0k)* | +0.1k | **+20.8k** *(+28.2k)* | +0.7k |
| **229** | **+22.2k** *(+35.2k)* | +2.0k | **+22.6k** *(+30.0k)* | +1.5k |

- **Takeaway & seam-line recommendation:** Although the large tactical break happens at lines **222–226**, the fake-line ablation proves both seam-aware agents **subtly shift well preferences much earlier**: **line 205–210** on 10 Hz (`c4 − c0 @ H=6` crosses zero at 210, +30.0k total shift vs. +4.1k myopic) and **line 210–215** on DAS+QT (`c4 − c9 @ H=8` bends upward by 215 and crosses zero at 220, +35.2k total shift vs. myopic decaying toward 0). For stitching a strong stationary agent into a transition specialist: **line 220** suffices for late burn/cleanup/DAS management, while **line 210** (20 lines out) gives full runway for a low-stress edge-to-center well pivot.
