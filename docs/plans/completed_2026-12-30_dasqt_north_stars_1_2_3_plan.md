# DAS + QuickTap Unified `u230` Plan: North Stars 1, 2 & 3 (Completed)

**Date:** December 30, 2026  
**Status:** **Complete** (North Stars 1 & 2 complete; North Star 3 tentatively validated — follow-on work handed off to [2026-12-30_dasqt_rt18_handoff_plan.md](2026-12-30_dasqt_rt18_handoff_plan.md))  
**Scope:** Consolidated record of **North Stars 1, 2, and 3** on unified 0 → 230 line No-Next-Box (NNB) DAS + QuickTap play (paired with `L29+` killscreen oracle `d_dqt_l29_s07_k5_v2diff/latest.pt` via `l29_dasqt_rc_s_seam_xgrav/free/latest.pt`).  
**Target Hardware:** Apple Silicon MPS float32 (MacBook Air M5 16 GB), C++ `.dylib` via `ctypes`.  
**Glossary & Living References:**
- [shared_glossary.md](../shared_glossary.md) — Definitions of shared NES Tetris, neural network, and RL terms (DAS, NNB, NB, TRT, OOD, SE).
- [project_overview.md](../project_overview.md) — Current champions and active North Star dashboard.
- [time_estimation.md](../time_estimation.md) — Same-host throughput reference and ±25% ETA accountability scoreboard.
- [2026-12-27_l18_29_das_qt_plan.md](2026-12-27_l18_29_das_qt_plan.md) — Prior 3-expert stitched DAS + QuickTap chain (1,156,409 ± 5,200 over 500 games at `2ply_k5`).
- [completed_2026-12-29_online_2ply_retrace_plan.md](completed_2026-12-29_online_2ply_retrace_plan.md) — Closed Gen-1 10 Hz NNB online 2-ply pilot (mid-horizon TD hump, alive-anchor scale war, and HL-Gauss out-of-support shock).

**Local Abbreviations:** **NS1–NS3** (North Stars 1–3); **QT** (QuickTap); **CRN** (Common Random Numbers paired-differential rollouts); **Teq** (Tetris-equivalent score units at Level 18: 22,800 points per Tetris).

---

## North Star Summary

| # | North Star | Status | Key Result / Next Step |
|---|---|---|---|
| **NS1** | **Unified 0 → 230 DAS + QT NNB champion** *(paired with `L29+`)* | **Complete** | `A3b` (`2026-12-30_dqt_u230_p1_k5_v2diff_crn_dead/latest.pt`) scored **1,158,764 ± 5,492** (`2ply_k5`, 500 games pooled), matching the 3-expert stitched chain (1,156,409 ± 5,200; Δ = +2,355 ± 7,563, z = +0.31 unpaired). |
| **NS2** | **Trustworthy, inversion-free low-DAS values** | **Complete** | Promoted factorized step-function wrapper (`delta_das.py`, `train_delta_das.py`, commit `6cc6ee0`): `V_full(d=15) − DeltaDasNet(floor(d))` over discrete buckets 5 / 10 / 15 with 0.0% inversions guaranteed. `FactorizedA3b` scored **1,158,581 ± 11,339** (`2ply_k5`, 100 games, Δ = +2,464 vs. raw `A3b`, querying `DeltaDasNet` on 4.55% of `u230` boards). |
| **NS3** | **Proof-of-concept online `full_2ply` learning** | **Complete** *(Tentatively Validated)* | Four opt-in fixes landed (`277ff27`; `--actor-fp16-trunk` **1.97×** faster search) plus DAS-free `global_dim = 6` `V_full` decoupling (`795fd63`, `6c65ee7`). `A3b` pilot (`NS3 @1500`) cured `B2`'s collapse modes (dead error 0.058 vs. 2.942) but dipped slightly vs. `A3b` (−15.8k 1-ply / −7.7k `2ply_k5`). On DAS-free `V_full`, Goal 2 `@1500` (68.7m, 665g, 2,302 MB MPS) ran stably with zero horizon hump and nudged upward on fresh seed **91,020,014**: **1,094,409 ± 6,226** 1-ply (+4.6k vs. Goal 1, +11.2k vs. `A3b`) and **1,155,820 ± 10,111** `2ply_k5` (+2.1k vs. Goal 1, +4.6k vs. `A3b`) — all inside ~1.3σ, so Route 4A remains primary. Follow-on `18f` RT work handed off to [2026-12-30_dasqt_rt18_handoff_plan.md](2026-12-30_dasqt_rt18_handoff_plan.md). |

---

## 1. North Star 1 — Unified 0 → 230 DAS + QT Champion (`A3b`)

### Problem & Why It Matters
The 3-expert stitched chain ([2026-12-27_l18_29_das_qt_plan.md](2026-12-27_l18_29_das_qt_plan.md)) reached **1,156,409 ± 5,200** (`2ply_k5`, 500 games, seed 91,000,000; L18 = 600,000, surv130 = 99.6%, L19–28 = 518,700 uncond / 520,784 cond, surv230 = 91.4%, L29+ = 37,709 uncond / 41,257 cond, handoff DAS = 16.00). Maintaining separate L18 and L19–28 models doubles every future distillation, MCTS intervention, and seam-calibration pass. Replacing both with one unified 0 → 230 `rc_s` (`scalar1`, 7 globals, 623,576 parameters, HL-Gauss [−16.35, 83.49] × 256) network unlocks single-pipeline iteration.

### Actions Taken & Champion Recipe (`A3b`)
- Harvested `h_dqt_u230_p1_k5_320g.npz` (320 games of `2ply_k5`, 913,210 board rows) from the unified band-stratified 1-ply RL model.
- Distilled `A3b` (`2026-12-30_dqt_u230_p1_k5_v2diff_crn_dead/latest.pt`) cold via `distill_2ply.py` (16 epochs, batch 512, `k_pad = 6`, `diff_weight = 3.0`, `piece_diff_weight = 3.0`, `diff_delta = 0.05`, `lr = 4e-4 → 2e-5`, `ema_decay = 0.995`) with `merged_crn_plus_dead_ood_u230.npz` (`anchor_batch = 64`, `anchor_weight = 0.1`, `anchor_dead_only = false`).

### Verified 500-Game `2ply_k5` Result (`a3b_crn_dead_2ply_500g_pooled.json`)

| Metric | 3-Expert Stitched (500g, seed 91M) | `A3b` Prior 100g (seed 91M) | `A3b` Extra 400g (seeds 91.01M–91.04M) | **`A3b` Pooled 500g** |
|---|---:|---:|---:|---:|
| **Total Score (mean ± SE)** | 1,156,409 ± 5,200 | 1,156,117 ± 11,148 | 1,159,426 ± 6,279 | **1,158,764 ± 5,492** |
| Median / p90 / Max | 1,169,200 / 1,277,672 / 1,417,400 | 1,172,230 / — / — | 1,174,980 / 1,276,330 / 1,421,840 | — |
| `u230` raw / `L29+` uncond (cond) | 1,118,700 / 37,709 (41,257) | 1,118,725 / 37,392 (40,643) | 1,120,101 / 39,326 (43,695) | **1,119,826 / 38,939 (43,074)** |
| surv130 / surv230 | 99.6% / 91.4% | 99.0% / 92.0% | 99.5% / 90.0% | **99.4% / 90.4%** |
| TRT / Handoff DAS | — / 16.00 (100.0% ≥ 15) | 70.82% / — | 71.16% / 15.90 (99.2% ≥ 15) | **71.09% / —** |
| Unpaired Δ vs. Stitched | — | — | — | **+2,355 ± 7,563 (z = +0.31)** |

### Key Negative Results Recorded During NS1 Follow-Ups
- **`r4b1_head_cal` (`reset_value_head = true`, `freeze_trunk = true`, `frozen_actor_ckpt = A3b`, no bursts/dead anchor, `td_lambda = 1.0`, 2,227 opt / 412 games):** Stopping without burst or dead-anchor supervision collapsed dead-board calibration to mean **+6.826 Teq** (`p95 = +23.146`, `max = +33.996`; L < 100 mean +11.519; `H16@L60 = 14.751` vs. `A3b`'s 0.238) and lowered `online` / `ema` 400-piece evals to 657,083 / 667,171 (from `A3b`'s baseline).
- **`B2` (`2026-12-30_dqt_u230_r4b2_online_2ply`, 181.5 min, 2,562 opt / 1,130 games, `fp32` actor, no `sib_v7`, no `sib_pdiff`, no ply-2 dead harvest):** Warm-started from `r4b1_head_cal`, `B2` regressed to **1,140.0k** `2ply_k5` (−18.8k vs. `A3b`, surv230 = 85%, TRT = 69.21%; 1-ply = 1,067,548 ± 7,196, surv230 = 80.8%), left `all_dead` (1,171b) at mean **2.942** (`p95 = 10.917`, `max = 39.58`), and produced a non-uniform horizon tilt (`L0`: 45.43 → 45.11, `L160`: 17.80 → 18.59, `L190`: 12.03 → 12.49).
- **Eval-truncation lesson:** Both `r4b1_head_cal` and `r4b2_online_2ply` used `--eval-max-pieces 400`, which capped 97.5–99.5% of games near line 155 and yielded `surv_pct = 0.0%` on every milestone. NS3 switched to `--eval-max-pieces 800`.

---

## 2. North Star 2 — Trustworthy Low-DAS Values (`DeltaDasNet`)

### Problem & Empirical Distribution
Across all 913,210 real `u230` boards in `h_dqt_u230_p1_k5_320g.npz`:
- DAS 15–16: **873,254 (95.625%)** — `d=16`: 743,835 (81.453%), `d=15`: 129,419 (14.172%)
- DAS 10–14: **13,516 (1.480%)** — `d=14`: 108 (0.012%), `d=13`: 727 (0.080%), `d=12`: 4,553 (0.499%), `d=11`: 8,128 (0.890%), `d=10`: 0 (0.000%)
- DAS 6–9: **58 (0.006%)**
- DAS 0–5: **26,382 (2.889%)**

Because `d ≥ 15` receives ~95.6% of all supervision and true low-DAS penalties are zero-inflated step functions (0 whenever every next piece still reaches its preferred placement), forcing one network to predict both the full 0–46 Teq value and tiny `d < 15` deltas causes inversions (on `A3b`: 0.22% `d=10` / 1.81% `d=5` inversions below −0.02 Teq on the 12k CRN set; and 7.9% / 14.1% under the stricter > 0.0001 Teq counterfactual check on 2,000 `d=5` rows — drifting further to 20.0% / 30.2% after `NS3 @1500`).

### Solution — Factorized Monotonic Floor Step Function (`6cc6ee0`)
Promoted regime-agnostic `delta_das.py`, `train_delta_das.py`, and `test_delta_das.py` (passed full 3-reviewer panel + fresh confirmation review, 0 HIGH / 0 MEDIUM):
- Decomposes value into `V(s, p, d) = max(0, V_full(s, p) − Delta_DAS(s, p, floor(d)))` using discrete buckets `{5, 10, 15}` matching `dasBucket3` in `das_rt_move_gen.hpp` (`0..9 → 5`, `10..14 → 10`, `15..16 → 15`; **zero linear interpolation**).
- `DeltaDasNet` predicts two non-negative increments `[d10, d5_extra]` (`softplus`), guaranteeing `0.0%` inversions by construction. Penalty net is never queried when `d ≥ 15`.
- Harvested 12,000 H-weighted `5, 10 vs 15` CRN paired-differential boards (`crn_das_u230_a3b_hweighted12k_5_10_15_m28_k12.npz`, `M = 28, K = 12`, 13.9 min, 98.6% obs, 82.0% merge, 94.2% rec, 0.0% trunc; commit `b7613a6`).

### Loss Ablation (`xs2`, 141,070 params, 10,200 train / 1,800 val bases)

| Variant | Bucket | MAE | RMSE | Bias | Inv (< −0.02) | FP (> +0.02 on 0) |
|---|---|---:|---:|---:|---:|---:|
| Raw `A3b` | `d=10` / `d=5` | 0.1338 / 0.2496 | 0.6308 / 0.8363 | −0.0233 / −0.0511 | 0.22% / 1.81% | 44.6% / 54.2% |
| **Plain MSE (`ep25`, 9.7s, kept)** | `d=10` / `d=5` | **0.1321 / 0.2173** | **0.6232 / 0.7594** | **−0.0059 / −0.0179** | **0.0% / 0.0%** | **22.3% / 31.7%** |
| Huber | `d=10` / `d=5` | 0.1014 / 0.1792 | 0.6210 / 0.7309 | −0.0407 / −0.0863 | 0.0% / 0.0% | 4.8% / 11.2% |
| MAE | `d=10` / `d=5` | 0.0962 / 0.2086 | 0.6742 / 0.9490 | −0.0962 / −0.2086 | 0.0% / 0.0% | 0.0% / 0.0% |

Plain MSE won cleanly on calibration bias (zero-inflated MAE collapsed identically to 0.0000; Huber achieved lower RMSE and false-positive rate but severely under-predicted the skewed `H[14,20]` penalty tail).

### Verified 100-Game `2ply_k5` Result (`factorized_a3b_2ply_100g.json`, seed 91M)
- `FactorizedA3b` (`A3b(d=15) − xs2_mse12k_ep25`): **1,158,581 ± 11,339** (median 1,175,430, raw 1,119,131, L29+ 39,450 / 45,345, surv130 = 100.0%, surv230 = 87.0%, TRT = 70.75%, handoff DAS = 16.00 [100.0% ≥ 15]).
- Δ vs. raw `A3b` 100g (1,156,117 ± 11,148): **+2,464**, querying `DeltaDasNet` on only **2,204,084 / 48,395,968 (4.55%)** of `u230` boards (wall time 21.8 min).

### Design Note — Fresh DAS-Free `V_full` (`global_dim = 6`)
`FactorizedDasModel` already supports a pure DAS-free base net (`global_dim = 6`, `das_encoding = "none"`) via `forward_with_das()`. When training a future DAS-free base net from scratch, **future quicktap taxes (`d → 0`) must remain inside `V_full(s, p)`** — exact `das_qt` physics and `FactorizedDasModel` stay active throughout all rollouts/backups, and only the *entering* state's `d < 15` penalty is excluded from `V_full` supervision (masking the ~4.4% `d < 15` boards or compensating targets by `+Δ_DAS(s, p, floor(d))`).

---

## 3. North Star 3 — Fixing Online `full_2ply` & `A3b` 1,500-Step Pilot

### Root Causes in `B2` & Implemented Fixes (`277ff27`)
`B2` discarded ~95% of its already-computed `k × 7` backed-up `v7` targets, harvested zero ply-2 terminal dead leaves (~444M ply-2 boards scanned, only 5,609 ply-1 `dead_cand` kept in 3 hours), had no per-piece sibling-difference loss, and ran search in `fp32`. Commit `277ff27` added four opt-in, default-OFF fixes (passed 3-reviewer panel + fresh confirmation reviewer `APPROVE`, 0 HIGH; compiled with `-Wall -Wextra -Werror`; passed `test_online_2ply_v7`, `test_train_pilot`, `test_multi_arm`, `test_distill_2ply`):
1. **All `k × 7` backed-up `v7` targets:** `tr_env_reduce_2ply_v7` in `selfplay_env.cpp`, `store_v7` in `SibDiffReplayBuffer`, and `--sib-v7-weight`.
2. **Per-piece sibling differences:** Extracted shared `compute_piece_diff_loss` in `train_pilot.py`, reused by both `train_step_v2diff` (`--sib-piece-diff-weight`) and `distill_2ply.py`.
3. **Exact ply-2 dead-leaf harvest:** `DeadLeafReplayBuffer` (`--ply2-dead-max-per-tick`, `--dead-replay-capacity`, `--dead-batch`, `--dead-weight`) collecting `term2 == 1 & hit_cap2 == 0` leaves with chunk water-filling (preventing greedy/low-temp slot bias) plus all-7-head ply-1 `dead_cand` routing and a broadcasted `tp_zero` fast path.
4. **`fp16` trunk actor shadow copy:** `--actor-fp16-trunk` (MPS/CUDA only, verified before `--overwrite`, refreshes skipped when `opt_steps` is unchanged).

### Air M5 Throughput Slices (`task-2929`, 5.1 min, 150.3s cap each, `981d9a5`)

| Metric (`rc_s`, `u230` DAS+QT, 64 games, `k1 = 5`) | `fp32` actor | `--actor-fp16-trunk` | Ratio |
|---|---:|---:|---:|
| Search throughput (`t = 2.0m`) | 45,557 boards/s | **89,736 boards/s** | **1.97×** |
| Decisions added (`sib_replay_size`) | 8,320 (55.4 moves/s) | **16,256 (108.2 moves/s)** | **1.95×** |
| Ply-2 dead leaves (`ply2_dead_added`) | 5,085 | **9,818** | **1.93×** |
| MPS driver RAM (`t = 2.0m`) | 3,143 MB | **2,288 MB** | **−855 MB** |
| Completed games in 2.5m *(early ramp)* | 7 | **16** | **2.29×** |

### Pre-Flight 3-Reviewer Panel (Saved the Pilot)
Before launching the 60-minute pilot, the 3-reviewer panel issued **HOLD** (Logic & Compliance: 3 HIGH) on the initial `r4b1_head_cal` draft:
1. `r4b1_head_cal` carried mean **+6.83 Teq** dead-board hallucination (`+11.52` at L < 100, `H16@L60 = 14.75`).
2. Under `grad_clip = 1.0`, `diff (w=2.0)` + `dead (w=0.5)` overwhelmed `Retrace` (`20.82` and `7.66` vs. `5.81` trunk grad norm on `r4b1`).
3. `sib_v7_weight = 1.0` acted as a strong 1-step lagged `ema_fp16` anchor fighting multi-step `Retrace(λ = 0.95)`.

**Revised & Approved Config** (fresh confirmation auditor `APPROVE`, 0 HIGH): started from **`A3b`**, rebalanced weights (`ret = 1.0`, `diff = 1.0` [δ = 0.05], `sib_v7 = 0.25`, `sib_pdiff = 0.5`, `dead_live = 0.25` [`p2 = 64/tick`, `b = 32`]), added dead-only OOD anchor (`merged_crn_plus_dead_ood_u230.npz`, `--anchor-dead-only`, `w = 0.2`, `b = 32`; 1,841 boards / 10,058 exact V = 0 heads, zero alive targets), set `--eval-max-pieces 800 --eval-every-opt 500 --max-opt-steps 1500 --actor-fp16-trunk`.

### 1,500-Step Pilot Results (`task-2984` 62.3m + `task-3009` 16.5m, 739 games total)
- `task-2984` (`2026-12-30_dqt_u230_ns3_a3b_online_2ply_60m`): hit 60-minute soft wall cap at `opt = 1,302` (`lr = 5.53e-6`, 607 games, 71.5k boards/s incl. evals, flat 2.32 GB MPS, 144,419 `p2_dead`).
- `task-3009` (`2026-12-30_dqt_u230_ns3_a3b_online_2ply_tail198`): finished exact remaining 198 cosine-tail steps (`lr = 5.53e-6 → 4.0e-6`, `tau = 0.01..0.15`, seed 4202, 132 games, 74.5k boards/s, flat 2.29 GB MPS).

| Diagnostic Metric | `A3b` (start) | `NS3 @1302` | **`NS3 @1500`** (final) | `B2` (prior online 2-ply) |
|---|---:|---:|---:|---:|
| `all_dead` (1,171b) mean / p95 / max | 0.198 / 0.459 / 19.63 | 0.055 / 0.095 / 6.54 | **0.058 / 0.094 / 7.52** | 2.942 / 10.917 / 39.58 |
| `anc_val` held-out dead MAE *(unseen 10%)* | 0.500 | 0.295 | **0.285 (−43.0%)** | n/a |
| `anc_val` held-out burst MAE *(unseen 10%)* | 0.289 | 0.229 | **0.221 (−23.5%)** | n/a |
| `alive_anc` (V > 1) MAE / bias | 0.179 / +0.037 | 0.310 / +0.205 | **0.352 / +0.254** | 0.751 / +0.635 |
| `p1_harvest_val` `v7` MAE / bias *(13.7k dec)*† | 0.420 / +0.007 | 0.481 / +0.234 | **0.506 / +0.283** | 0.841 / +0.584 |
| `p1_harvest_val` `sibMAE` / top-1 / regret† | 0.1650 / 89.17% / 0.0130 | 0.2077 / 88.37% / 0.0141 | **0.2083 / 88.45% / 0.0143** | 0.2705 / 87.40% / 0.0176 |
| Empty `L0 / L60 / L130 / L160 / L190 / L220` | 45.91 / 35.24 / 22.64 / 17.60 / 11.71 / 4.78 | 45.99 / 35.40 / 22.82 / 17.77 / 11.85 / 4.95 | **46.02 / 35.46 / 22.89 / 17.82 / 11.89 / 4.96** | 45.11 / 35.72 / 23.60 / 18.59 / 12.48 / 5.09 |
| Raw low-DAS `d10−d15` mean (inv > 1e-4) / `d5−d15` | −0.083 (7.9%) / −0.181 (14.1%) | — | −0.080 (20.0%) / −0.178 (30.2%) | — |

*†`A3b` was distilled directly on `h_dqt_u230_p1_k5_320g.npz`, giving it a home-court advantage on that validation set. Losses across `opt500 → opt1000 → opt1302 → opt1500`: `ret` 1.855 → 1.831 → 1.825 → 1.734; `diff` 0.096 → 0.090 → 0.084 → 0.053; `sib_v7` 1.589 → 1.596 → 1.577 → 1.484; `sib_pdiff` 0.265 → 0.269 → 0.252 → 0.169; `dead_live` 1.205 → 1.203 → 1.203 → 1.203; `anc_dead` 1.266 → 1.251 → 1.246 → 1.248.*

### Paired Benchmark (`task-3054`, 23.4 min, seed 91,010,007, stitched with `L29+`)

| Mode (Games) | `A3b` | `NS3 @1500` | Paired Δ (`NS3 − A3b`) | surv130 / surv230 | TRT | Wins (`NS3/A3b`) |
|---|---:|---:|---:|---|---|---:|
| **1-ply** (500g) | 1,089,602 ± 6,847 *(med 1,112,950)* | 1,073,773 ± 6,668 *(med 1,099,050)* | −15,829 ± 9,189 (z = −1.72) | 99.4% / **85.4%** *(vs. 99.0% / 84.8%)* | 66.99% *(vs. 67.27%)* | 222 / 278 |
| **`2ply_k5`** (100g) | 1,156,602 ± 11,673 *(med 1,174,440)* | **1,148,943 ± 14,214** *(med **1,181,710**)* | −7,659 ± 14,405 (z = −0.53) | **100.0%** / 89.0% *(vs. 100.0% / 90.0%)* | **71.33%** *(vs. 71.22%)* | 47 / 53 |

### Honest Assessment of NS3 So Far
- **Collapse modes cured:** Eliminated `B2`'s −1.80 Teq horizon tilt (moved uniformly +0.11 to +0.25 Teq), cut dead-board mean error **50×** (2.942 → 0.058), lifted `2ply_k5` **+9k** over `B2` (1,148.9k vs. 1,140.0k), improved surv230 **+4 pp**, and kept **100%** `D = 16.00` handoffs.
- **Not yet beating `A3b` (on embedded `scalar1`):** Statistically tied at `2ply_k5` (higher median + TRT), mildly behind at 1-ply (−1.4%, higher survival) after 739 games — consistent with mild `sibMAE` softening from noisy `Retrace(λ = 0.95)` at `1.0` weight against `diff_batch_dec = 16`.
- **`--sib-v7-weight` self-distillation optimism caveat:** Supervising absolute values on all `k × 7` backed-up heads against a **live** actor is safe for frozen-teacher offline distillation, but risks upward drift online (especially under MCTS `backup_mode = MAX` at weight 2.0, where `L60 H14` drifted 7.16 → 12.63). Even at `0.25` with exact Expectimax `full_2ply`, `Goal 2 @1500` showed mild drift on starved high-stack bands (`L60 H14`: 24.7 → 26.9, `H16`: 2.3 → 4.3, `L0 sp18`: 4.7 → 8.8). Documented in [nn_universal_strategy.md](../nn_universal_strategy.md).

---

## 4. Follow-Up Complete: Goal 1 (`V_full`), Goal 2 (Online `full_2ply`), & `DeltaDasNet` `mix24k` Tuning

### Goal 1 — DAS-Free `V_full` (`global_dim = 6`, `--das-encoding none`, `795fd63` / `6c65ee7`)
- Implemented pure DAS-free `V_full` base training/masking (strictly excluding entering `d < 15` boards from all `V_full` losses while keeping exact `das_qt` physics and `FactorizedDasModel` in rollouts/backups/eval), sync-free CPU `low_idx_cpu` dispatch, `BatchNorm2d` cached-wrapper eval guard, and `LowDasBoardBuffer` (`--save-low-das-npz`). Passed 3-reviewer panel + fresh confirmation reviews and all 6 pilot test suites.
- Cold-distilled exact twin of `A3b` (`2026-12-30_dqt_u230_p1_k5_v2diff_vfull_nodas/latest.pt`, 623,496 params, 16 epochs, **24.80 min**, 790 pure `d ≥ 15` dead/OOD anchor boards): on `500g` 1-ply (`seed = 90,000,000`, wrapped with `delta_das_a3b_xs2_mse12k_ep25.pt`), scored **1,085,405 ± 6,404** proxy (med **1,111,001**, raw 1,057,473, `surv230` 84.6%, TRT 67.23%, handoff holes 39.5%, left>5 58.6%) vs. `A3b` **1,078,920 ± 6,333** (med 1,100,708, raw 1,051,185, `surv230` 83.4%, TRT 66.86%, handoff holes 42.0%, left>5 66.7%).

### Goal 2 — Online `full_2ply` 1,500 Steps on `V_full` (`2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500`)
- Passed 3-reviewer pre-flight panel (3/3 `APPROVE`). Completed full 1,500-step cosine decay (`lr = 4e-5 → 4e-6`, no tail needed) in **68.7 min** (vs. 75.0 min est, −8.4% Merit), **665** games, **29.0** opt/min steady-state, flat **2,302 MB** MPS RAM, `p2_dead = 88,114`, `dead_c = 1,643`, `burst = 165 ep / 1,338 mv`.
- Captured **21,247** real gameplay `d < 15` boards in `collected_low_das.npz` (`d ≤ 5`: 12,276 / 57.8%, `6 ≤ d ≤ 9`: 41 / 0.2%, `10 ≤ d ≤ 14`: 8,930 / 42.0%; L18: 9,804, L19–28: 11,443; 21,166 unique valid).
- Unseen `anc_val` (`79b` `d ≥ 15` dead/OOD): `0.0927 → 0.0666` (−28.2%). Smooth `H0` curve (`L0`: 45.92 → 45.98, `L160`: 17.60 → 17.71, `L220`: 4.75 → 4.85). `p1_harvest_val` (`d ≥ 15`): `dis_top1` 41.37% → **42.95%**, `v7_mae` 0.1915 → 0.2689 (distribution shift).

### Paired Held-Out Benchmark (Fresh Seed **91,020,014**, Stitched with `L29+`, **46.4 min**)
| Arm | `500g` 1-ply Mean ± SE *(med)* | `s130` / `s230` / TRT | `100g` `2ply_k5` Mean ± SE *(med)* | `s130` / `s230` / TRT / `D≥15` | `DeltaDasNet` Q |
|---|---:|---|---:|---|---:|
| `A3b` (`scalar1`) | 1,083,249 ± 6,524 *(1,105,020)* | 98.8% / **87.0%** / 66.77% | 1,151,179 ± 9,487 *(1,163,830)* *(saved)* | 100.0% / 93.0% / 69.78% / — | — |
| **Goal 1 `V_full`** | 1,089,771 ± 6,552 *(1,113,610)* | 98.6% / 84.4% / 67.19% | 1,153,764 ± 11,341 *(1,163,340)* | 100.0% / **94.0%** / **70.78%** / **94/94** | 3.54% / 4.42% |
| **Goal 2 `@1500`** | **1,094,409 ± 6,226** *(1,117,220)* | **99.8%** / 83.2% / **67.71%** | **1,155,820 ± 10,111** *(1,166,400)* | 100.0% / 92.0% / 70.66% / 91/92 | 3.74% / 4.67% |

- **1-ply paired deltas:** `G1 − A3b` = +6,522 ± 8,468 (`z = +0.77`, W/L 266/234); `G2 − A3b` = **+11,160 ± 8,373** (`z = +1.33`, W/L 280/220); `G2 − G1` = +4,638 ± 8,279 (`z = +0.56`, W/L 255/245). 1-ply wall time overhead: only **+1.2–1.7%** (162.1s / 164.0s / 164.9s).
- **`2ply_k5` paired deltas:** `G1 − A3b` = +2,585 ± 13,425 (`z = +0.19`, W/L 55/45); `G2 − A3b` = **+4,641 ± 13,097** (`z = +0.35`, W/L 51/49); `G2 − G1` = +2,056 ± 13,773 (`z = +0.15`, W/L 49/51). `2ply_k5` wall time: 1,135.8s / 1,151.5s (faster than `A3b`'s earlier 1,250.6s).
- **Verdict:** Online `full_2ply` on `V_full` is **tentatively validated** (stable, slightly positive on both 1-ply and 2-ply, unlike `scalar1`), but inside ~1.3σ — not yet strong enough to displace Route 4A (offline `V2_diff` distillation) as primary.

### `DeltaDasNet` Tuning on **50/50 `mix24k`** (Before `18f` RT)
- Harvested **12,000** real gameplay `d < 15` CRN bases (`crn_das_u230_a3b_real12k_5_10_15_m28_k12.npz`, **13.7 min**, 98.6% obs, 86.3% merge, 94.8% rec, 0.0% trunc, 15,856 `deadA`) and merged with `hweighted12k` into `crn_das_u230_a3b_mix24k_5_10_15_m28_k12.npz` (48,000 rows / 24,000 unique bases).
- Across a 25-config sweep (`hw12k` vs. `real12k` vs. `mix24k`, `tiny`/`xs2`, `beta ∈ {2,4,8}`, `epochs ∈ {12..60}`, `lr`, `wd`, `bias_init`, MSE vs. Huber): **50/50 `mix24k`** beat both pure pools simultaneously on **both** held-out real gameplay AND held-out H-weighted val (`ep = 25, beta = 4.0, bias_init = -2.0, lr = 1.5e-3, wd = 2e-2, xs2` is the sweet spot; `ep = 40–60` overfits CRN noise; `beta = 8` + `bias_init = -3` collapses).
- **Promoted `mix24k` checkpoints** (`train_delta_das.py`, 3,599-base val, 0.0% inversions, 22.5s each):
  - **MSE (default):** `delta_das_a3b_xs2_mse_mix24k_ep25.pt` (`d=10`: MAE 0.0881, RMSE **0.4925**, bias **−0.0205**, FP **12.4%**; `d=5`: MAE 0.1637, RMSE 0.6473, bias **−0.0259**, FP **29.2%**).
  - **Huber (β = 1.0):** `delta_das_a3b_xs2_huber1_mix24k_ep25.pt` (`d=10`: MAE **0.0862**, RMSE 0.5163, bias −0.0280, FP 15.4%; `d=5`: MAE **0.1538**, RMSE **0.6427**, bias −0.0456, FP 34.4%).

### Closeout Checklist
- [x] Decouple fresh DAS-free `V_full` (`global_dim = 6`, `das_encoding = "none"`) + `DeltaDasNet` (`795fd63`, `6c65ee7`).
- [x] Run full 1,500-step online `full_2ply` on `V_full` with `collected_low_das.npz` capture and paired held-out `91,020,014` benchmark.
- [x] Tune and promote 50/50 `mix24k` `DeltaDasNet` checkpoints (`MSE` + `Huber β = 1.0`).
- [x] Update [nn_universal_strategy.md](../nn_universal_strategy.md) (tentative validation + `--sib-v7-weight` & OOD-band caveats) and hand off `18f` RT to [2026-12-30_dasqt_rt18_handoff_plan.md](2026-12-30_dasqt_rt18_handoff_plan.md).

---

## 5. Key Commits & Artifacts

| Artifact / Commit | Path / Hash | Role |
|---|---|---|
| NS2 CRN 3-bucket default | `b7613a6` | `harvest_crn_das_anchor.py` defaults to `5, 10 vs 15` |
| NS2 factorized `DeltaDasNet` | `6cc6ee0` | `delta_das.py`, `train_delta_das.py`, `test_delta_das.py` |
| NS3 online `full_2ply` fixes | `277ff27` | `selfplay_env.cpp`, `train_pilot.py`, `distill_2ply.py`, `run_multi_arm.py`, `test_online_2ply_v7.py` |
| DAS-free `V_full` & fix | `795fd63`, `6c65ee7` | `global_dim = 6` masking, `LowDasBoardBuffer`, sync-free `low_idx_cpu`, BN guard, `accepts_das` fix |
| Docs & timing commits | `49e1ead`, `981d9a5`, `2ab560b`, `ca020f8`, `b2bbd95` | North Star status + `time_estimation.md` scoreboard |
| `A3b` champion *(NS1)* | `experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_p1_k5_v2diff_crn_dead/latest.pt` | 1,158,764 ± 5,492 (500g `2ply_k5`) |
| Goal 1 `V_full` & Goal 2 `@1500` | `experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_{p1_k5_v2diff_vfull_nodas,ns3_vfull_online_2ply_1500/c9}/latest.pt` | DAS-free `global_dim = 6` base models |
| Promoted `DeltaDasNet` (`mix24k`) | `experimental/tabula_rasa_pilot/runs/2026-12-30_delta_das_promoted/delta_das_a3b_xs2_{mse,huber1}_mix24k_ep25.pt` | 141k params, complete metadata, 0.0% inv |
| `mix24k` CRN dataset | `experimental/tabula_rasa_pilot/runs/2026-12-30_crn_das_anchors/crn_das_u230_a3b_mix24k_5_10_15_m28_k12.npz` | 48,000 rows / 24,000 unique bases (`5, 10 vs 15`) |
| Real `d < 15` capture | `experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/collected_low_das.npz` | 21,247 real gameplay boards |
| Dead-only OOD anchor | `experimental/tabula_rasa_pilot/runs/2026-12-30_crn_das_anchors/merged_crn_plus_dead_ood_u230.npz` | 1,841 dead boards (790 at `d ≥ 15`) |
| `NS3 @1302` / `NS3 @1500` | `experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_ns3_a3b_online_2ply_{60m,tail198}/c9/latest.pt` | 1,500-step `scalar1` online `full_2ply` pilot |
| Raw eval JSONs *(session scratch)* | `a3b_crn_dead_2ply_500g_pooled.json`, `factorized_a3b_2ply_100g.json`, `ns3_vs_a3b_paired_eval.json`, `vfull_goal2_paired_eval.json`, `delta_das_sweep{,2}.json` | Under conversation scratch directory |
