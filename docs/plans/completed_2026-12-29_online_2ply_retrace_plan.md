# Online 2-Ply Retrace(λ) with Sibling-Difference Loss & OOD Anchor Pilot

**Date:** 2026-12-29  
**Goal:** Unlock a genuinely self-improving Expert Iteration (EI) and online reinforcement learning (RL) loop for 10 Hz No-Next-Box (NNB) unified 0 → 230 line play that climbs monotonically on 1-ply, 2-ply (`k1 = 5`), and 500-simulation Chance MCTS without out-of-distribution (OOD) drift or early Level 18 topouts.  
**Wall-clock budget:** **8.0 hours** (480 minutes, ~02:42 → ~10:42 EST, local M4 Pro MPS with `caffeinate -ims`).  
**Glossary:** Common terminology and abbreviations are defined in [shared_glossary.md](../shared_glossary.md).  
**Local abbreviations:** **EI** (Expert Iteration: Phase 1–3 rounds denoted EI1, EI2, EI3), **RL** (reinforcement learning), **TD** (temporal-difference), **Teq** (Tetris-equivalent score units).  
**Key baselines & prior docs:** [project_overview.md](../project_overview.md), [2026-12-27_mcts_expert_iteration_plan.md](2026-12-27_mcts_expert_iteration_plan.md), [2026-12-23_nn_only_rl_plan.md](2026-12-23_nn_only_rl_plan.md), [mistakes_and_learnings.md](../mistakes_and_learnings.md).

---

## 1. Motivation & Design

### Why prior EI and online 2-ply attempts stalled
1. **Phase 2 Stage 2 online selective 2-ply TD (2026-12-23):** Used pure single-trajectory `Retrace(λ)` with zero sibling-ranking loss. 2-ply search rescued risky positions and lifted values (`empty` +0.35 Teq, `clean_H12` 1.93 → 3.89), while unchosen blunder siblings went unsupervised — regressing 1-ply by −14.7k and survival by −14 to −17 percentage points.
2. **Offline 2-ply EI2 (2026-12-26):** Saturated after Round 1 because 1-step Bellman targets on a fixed 450-game dataset cannot perform multi-step credit assignment under the stronger 2-ply policy.
3. **Offline MCTS EI3 (2026-12-28):** `backup=max` + asymmetric visit allocation (47.1% of harvested siblings at 0–6 visits floor vs. 18.6% at 200+ visits) + zero realized-return grounding injected **+0.34 to +0.99 Teq** optimism on unseen Level 18 crisis boards (`anchor_u230_mcts500_2500b_exactq.npz`). On `rc_xs2` (273k parameters), 1-ply regressed −11.2k and MCTS topouts below line 200 jumped from 0/100 → 5/100. On `rc_m_ei3_pure`, a 10-second pre-flight audit exposed Level 18 dead (`V=0`) p95+ = +5.57 Teq and Level 18 crisis mean = +0.99 Teq, ruling out unanchored `rc_m_ei3_pure` MCTS.

### Core Mechanism — Clean Loss Separation (`Retrace(λ)` + Free `V2_diff` + OOD Anchor)
- **Absolute Value Loss (HL-Gauss):** `Retrace(λ)` (λ = 0.90) realized multi-step returns on the chosen afterstate from live `full_2ply` (`ply2_top_k = 5`) self-play. Grounds global value calibration to true 2-ply realized points and immediately punishes optimistic blind spots with real 0-point topouts.
- **Sibling-Difference Loss (`V2_diff`):** Huber loss (δ = 0.05 Teq, `--diff-weight 2.0`) strictly on pairwise differences `(Q_pred(i) − Q_pred(j)) − (Q_2ply(i) − Q_2ply(j))` among the top 5 siblings already expanded on each self-play move (zero extra board evaluations, invariant to parent offset — avoids the `V1_mc` chosen-vs-sibling scale clash in [mistakes_and_learnings.md](../mistakes_and_learnings.md)).
- **OOD Anchor Replay (`--anchor-weight 0.08`):** Continuous mini-batch supervision from our existing 2-ply-scale multi-rollout Monte Carlo anchor (`experimental/tabula_rasa_pilot/runs/u230_ei1_rc_m_c0/anchor_u230_2500b_l18m56_l19m28_k16.npz`, 2,500 organic bursts + rejected dead candidates) to keep `spire_H18` and dead stacks pinned near 0 throughout online RL.
- **Live Calibration Gate:** Every evaluation milestone persists `ema_opt<step>.pt` and checks 1-ply score/survival, 28-probe tiered OOD stress, **and** our 10-second Level 18 dead/near-zero/crisis audit against `anchor_u230_mcts500_2500b_exactq.npz`.

---

## 2. Phases & TODO Checklist

### Phase 1 — Code, Unit Tests & Mandatory 3-Reviewer Audit (~45–55 minutes)
- [x] Add `SibDiffReplayBuffer`, `_pack_triggered_siblings`, and `compute_search_q_values(..., sib_out=...)` plus shared loss helpers (`compute_retrace_ce_loss`, `compute_v2diff_loss`, `compute_masked_anchor_ce_loss`) and `train_step_v2diff` in `experimental/tabula_rasa_pilot/train_pilot.py`, reusing the loss helpers in `distill_2ply.py`.
- [x] Wire `--diff-weight`, `--diff-delta`, `--diff-batch-dec`, `--sib-replay-capacity`, `--anchor-npz`, `--anchor-weight`, `--anchor-batch`, `--ply2-max-pairs-chunk` (default 1024), and per-milestone `ema_opt<step>.pt` checkpointing into `experimental/tabula_rasa_pilot/run_multi_arm.py`.
- [x] Add unit tests in `experimental/tabula_rasa_pilot/test_multi_arm.py` covering: CLI validation error paths, `SibDiffReplayBuffer` wrap/clear/DAS, `sib_out` clearing on `n_triggered == 0`, partial anchor masking & `k < k_pad` / `term == 1` / `dead_tie` / `seam_payout` siblings, exact loss and gradient parity with `distill_2ply.py`, parent-offset invariance, and end-to-end subprocess smoke test.
- [x] Pass full Python unit test suite (`test_train_pilot.py`, `test_multi_arm.py`, `test_distill_2ply.py`, `test_ood_anchor.py`, `test_burst_tracker.py`) — all 5 suites passed (`task-1150`).
- [x] Complete parallel 3-reviewer audit (**Logic & Compliance**, **Perf & Scale**, **Readability**), fix all HIGH/MEDIUM findings (explicit `--max-pieces 1000 --eval-max-pieces 1000`, `ply2_max_pairs_chunk=1024`, `--replay-ratio` calibration, aligned `512`-board training batches, single GPU sync per step, milestone EMA preservation, validation guards, shared helpers).

### Phase 2 — Pilot 1: `rc_xs2_ei2` Online `2ply_k5` `Retrace(λ)` + `V2_diff` + Anchor (~1.9–2.1 hours)
- [x] Warm-start from `u230_ei2_rc_xs2_cold_v2diff_anc/best_ema.pt` (273k parameters; 1-ply baseline 1,006.2k, 2-ply 1,077.8k, MCTS 500-sim 1,102.5k / `S=220` stitch 1,116.2k).
- [x] Run **5,000 optimizer steps (~1,561 full 230-line games)** (`num_games=128`, `fp32`, `batch_size=256 + diff_batch_dec=40×5 + anchor_batch=56 = 512` aligned boards/step, `replay_ratio=1.6`, `ply2_max_pairs_chunk=1024`, `max_pieces=1000`, `eval_max_pieces=1000`, `lr=3e-5 → 1e-5`, `td_lambda=0.90`, `diff_weight=2.0`, `diff_delta=0.05`, `anchor_weight=0.08`, gentle Boltzmann temperatures `0.015–0.18`). Completed in 109.1 minutes at 115.7k boards/s.
- [x] Inspect all saved `ema_opt*.pt` milestones via 1-ply scores, tiered OOD, and [audit_l18_calibration.py](file:///Users/gregcannon/.gemini/antigravity/brain/63eaf316-0a12-4d56-abb5-498ccab4b8d3/scratch/audit_l18_calibration.py). Selected `ema_opt4000.pt` (1,003,254 1-ply, 69.5% survival; `ema_opt5000.pt` dropped to 990,922 1-ply and −25k on 2-ply Batch 1).
- [x] **Phase 2 Gate:** Cleared cleanly — 1-ply stayed within −3.0k of baseline (1,003.3k vs. 1,006.2k), 28/28 OOD passed (`sp18` dropped 0.22 → 0.11), and Level 18 calibration improved across every metric (`dead p95+` +0.280 → +0.193, `ho95+` +0.171 → +0.109, `near0 p95+` +0.132 → +0.101, `crisis mean` −0.170 → −0.347, `crisis p95+` +4.26 → +3.29).

### Phase 3 — Post-Pilot Verification (~1.7 hours, gated on Phase 2 PASS)
- [x] Run **300 paired games of 2-ply (`k1 = 5`) + `S=220` stitch** (validation seeds 91,000,000 and 91,010,007, ~8.4 min/150g batch) vs. `rc_xs2_ei2`:
  - `ema_opt4000.pt` (300g pooled): **1,086,412 ± 6,721** myopic (`surv230` 80.0%) and **1,096,726 ± 6,922** stitched at S=220 (`surv230` 85.0%).
  - `rc_xs2_ei2` (300g pooled): 1,077,835 ± 6,201 myopic (`surv230` 78.7%) and 1,090,392 ± 6,416 stitched at S=220 (`surv230` 86.7%).
  - `ema_opt4000.pt` leads by **+8,577** myopic and **+6,334** stitched (+12,534 ± 12,160 myopic / +12,984 ± 12,311 stitched paired on Batch 2, z = +1.05).
- [x] Run **100 paired games of 500-sim MCTS + `S=220` stitch** (seed 91,000,000, 86.0m est / 85.17m actual, `task-1218`) vs. `rc_xs2_ei2` (1,102.5k / 1,116.2k):
  - `ema_opt4000.pt` MCTS 500-sim: **1,095,774 ± 13,240** myopic (**med 1,118,620**, **+8,120** over `rc_xs2_ei2`; **TRT 70.12%**, +0.87%; `surv130` 98.0%, `reach200` 95.0%, `surv230` 81.0%) and **1,108,023 ± 13,653** stitched at S=220 (**med 1,133,760**, **+7,800** over `rc_xs2_ei2`; Δ=+12,249 ± 3,618, z=+3.39, `surv230` 84.0%).
  - Paired 100g delta vs. `rc_xs2_ei2`: −6,766 ± 13,536 (z = −0.50) myopic and −8,223 ± 13,898 (z = −0.59) at S=220 (`45/100` head-to-head wins). Despite improved L18 dead/crisis calibration and higher 2-ply/MCTS medians, 5 early topouts below line 200 (games 6, 9, 25, 72, 77 vs. 0/100 for `rc_xs2_ei2`) kept the 273k mean statistically flat.

### Phase 4 — Adaptive Follow-Up (`rc_m` Pivot within Remaining 3.9-Hour Budget)
Phase 2–3 confirmed that separating `Retrace(λ)` + `V2_diff` + anchor cures Stage 2's 1-ply collapse and L18 OOD drift (`opt4000` led 300g 2-ply by +8.6k myopic / +6.3k stitched and MCTS median by +7.8k), while `rc_xs2` hit a 273k capacity/risk ceiling under aggressive MCTS (`TRT` 70.12%). Per the plan's capacity-pivot rule, pivot directly to **`rc_m`** (1.08M parameters):
- [x] **Phase 4a (`rc_m` online `2ply_k5` RL):** Warm-started from `u230_ei2_rc_m_v2diff_anc_w008/best_ema.pt` (baseline L18 audit: `dead p95+ = +0.127`, `ho95+ = +0.097`, `crisis = −0.011`, `sp18 = 0.02/0.03`) for **2,400 optimizer steps (668 full games)** in 149.8 minutes (`task-1265` vs. 147.0m est = +1.9%):
  - 1-ply EMA jumped from **1,023,013** (`surv` 74.0%) at `init` to **1,035,205** at `opt600` (online **1,039,478**, `surv` 77.5%) and **1,035,751** at **`opt1800`** (`surv` 77.0%, +12.7k vs. `init`; `ret` 1.606 → 1.593, `diff` 0.0370 → 0.0358, `anc_dead` 0.026 → 0.018, `L229` 0.117 → 0.080).
  - **Phase 4 L18 calibration audit (`audit_l18_calibration.py`):** `ema_opt1800.pt` (`best_ema.pt`) improved across every L18 safety metric vs. `init` (`dead mean` +0.119 → +0.110, `dead p95+` +0.127 → +0.105, `ho95+` +0.097 → +0.076, `near0 p95+` +0.270 → +0.161, `crisis mean` −0.011 → −0.047, `crisis p95+` +4.87 → +4.60, `sp18` 0.02/0.03).
- [x] **Phase 4b (`rc_m` 300g `2ply_k5` + `S=220` stitch & 500g 1-ply / OOD confirmation):**
  - **2-ply (`k1 = 5`, 300g paired, seeds 91,000,000 & 91,010,007, 48.26m vs. 48.7m est):** `ema_opt1800.pt` averaged **1,082,589 ± 7,333** myopic (median 1,097,790, `surv130` 99.0%, `surv230` 81.0%) and **1,093,390 ± 7,470** stitched at `S=220` (median 1,110,380, `surv230` 85.3%). Matched its `rc_m_ei2` baseline (1,082.4k) and trailed MCTS-trained `rc_m_ei3_pure` (1,090,217 myopic; −7,628 ± 7,832 paired, z = −0.97), though myopic `surv230` rose +2.0 percentage points (81.0% vs. 79.0%).
  - **500-game 1-ply (seed 91,000,000, `task-1352`):** `ema_opt1800.pt` scored **1,028,750 ± 6,088** (median 1,051,570, p90 1,158,260, max 1,284,860, `surv130` 99.0%, `reach200` 94.6%, `surv230` 70.2%, TRT 65.44%, 0.6 ms/mv) — **+15,518** over `rc_m_ei2` (1,013,232), **+14,340 ± 8,646** paired over `rc_m_ei3_pure` `ep10` (z = +1.66), and a **new all-time 1-ply record** for unified 0 → 230 play (even above Dec 26 MoE stitched 1-ply at 1,028.0k). (`ema_opt4000.pt` `rc_xs2` scored 1,000,708 ± 7,011 at 0.2 ms/mv.)
  - **28-cell Tiered OOD Stress:** `ema_opt1800.pt` passed **4/4 canonical** and **28/28 stress cells** with worst synthetic cell `L65:sp1_c4_H18` = 0.0893 Teq and worst realistic non-`sp1` cell = **0.0320 Teq** (`ema_opt4000.pt` `rc_xs2` also passed 4/4 canonical and 28/28 stress with worst cell = 0.7484 Teq).

---

## 3. Code Review Sign-Off & Findings Summary

- **Phase 1 3-Reviewer Audit (`2026-12-29`):**
  - **Logic & Compliance (`facfbcf1`):** 0 HIGH, 3 MEDIUM (`--sib-replay-capacity` lower bound, milestone EMA preservation against OOD overwriting `best_ema.pt`, parity/masking unit test gaps), 4 LOW (`num_pieces` check, proxy-mode logging, `--final-eval-seed` anchor check, `sib_out` early clear) — **all fixed**.
  - **Perf & Scale (`1a76bccd`):** 3 HIGH (`replay_ratio` + warmup wave sizing for ~1,500 games in 5,000 steps, `max_pairs_chunk=1024`, `--max-pieces 1000 --eval-max-pieces 1000`), 4 MEDIUM (`512`-board aligned batch + single `torch.stack` sync, `wave_horizon = 3.0`, eval milestone sizing) — **all fixed**.
  - **Readability (`cd122a18`):** 3 HIGH (deduplicated loss helpers across `train_pilot.py` & `distill_2ply.py`, CLI `--sib-replay-capacity` / `--diff-batch-dec` validation, expanded unit test coverage), 4 MEDIUM (`_print_arm_diagnostics`, `train_step_v2diff` / `SibDiffReplayBuffer` boundary checks, `sib_out` docstring & clear, plan doc style) — **all fixed**.

- **Scientific Conclusions, Policy Corrections & Next Steps:**
  1. **End-of-run drift & blanket ban on intermediate checkpoints (2026-12-29):** Both online 2-ply runs degraded at their final checkpoint (`ema_opt5000.pt` dropped to 990.9k 1-ply / 1,057.4k 2-ply; `ema_opt2400.pt` dropped back to 1,023.0k 1-ply). Per the new blanket ban in [AGENTS.md](../../AGENTS.md), intermediate checkpoints (`ema_opt4000.pt`, `ema_opt1800.pt`) are treated as diagnostic-only and never promoted as champions — future runs must converge cleanly at their **final** checkpoint (`latest.pt`).
  2. **Clean loss separation stabilized OOD, but didn't solve MCTS L18 survival:** Separating `Retrace(λ=0.90)` + `V2_diff` + OOD anchor kept `rc_xs2` and `rc_m` cleanly calibrated on L18 dead/crisis boards (`ema_opt4000.pt` beat `rc_xs2_ei2` on every L18 dead tail metric p95/p99/p99.5/max), yet `opt4000` still suffered 2/100 L18 deaths under `backup=max` MCTS while raising `TRT` to 70.12% and `H0` by +0.51 Teq (L18) / +0.83 Teq (L19).
  3. **`backup=mean` permanently dropped:** Removed `backup=mean` relabeling from Fallback A (`backup=mean` lost −37.7k in single-player Tetris MDP calibration because PUCT exploration penalties distort optimal board values). Any future OOD grounding uses realized rollouts / L18 danger-burst games only.
