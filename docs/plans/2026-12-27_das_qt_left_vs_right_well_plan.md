# Level 19 DAS + QuickTap (NNB) Left-Well (`c0`) vs. Right-Well (`c9`) A/B Plan

**Date:** December 27, 2026  
**Status:** Stage 1 Launching (Pre-Launch 3-Reviewer Audit Complete)  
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
- [ ] **Stage 1:** Run `l19_100l_dasqt_rc_s_c0_c9_16k` (16k opt/arm, Est. 91.2m) and log to `time_estimation.md`.
- [ ] **Stage 2:** Run `l19_100l_dasqt_rc_s_c0_c9_cont32k` (+16k opt/arm, Est. 93.6m) if Stage 1 gate triggers, and log to `time_estimation.md`.
- [ ] **Stage 3:** Run OOD probe, paired `2ply_k5` shootout, 500g horizontal mirror counterfactual, and `surv90`/`surv99`/DAS behavioral autopsy; record final verdict here and update [2026-12-27_l18_29_das_qt_plan.md](2026-12-27_l18_29_das_qt_plan.md).
