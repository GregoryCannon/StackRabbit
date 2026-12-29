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
- [ ] Warm-start from `u230_ei2_rc_xs2_cold_v2diff_anc/best_ema.pt` (273k parameters; 1-ply baseline 1,006.2k, 2-ply 1,077.8k, MCTS 500-sim 1,102.5k / `S=220` stitch 1,116.2k).
- [ ] Run **5,000 optimizer steps (~1,500 full 230-line games)** (`num_games=128`, `fp32`, `batch_size=256 + diff_batch_dec=40×5 + anchor_batch=56 = 512` aligned boards/step, `replay_ratio=1.6`, `ply2_max_pairs_chunk=1024`, `max_pieces=1000`, `eval_max_pieces=1000`, `lr=3e-5 → 1e-5`, `td_lambda=0.90`, `diff_weight=2.0`, `diff_delta=0.05`, `anchor_weight=0.08`, gentle Boltzmann temperatures `0.015–0.18`).
- [ ] Inspect all saved `ema_opt*.pt` milestones via 1-ply scores, tiered OOD, and [audit_l18_calibration.py](file:///Users/gregcannon/.gemini/antigravity/brain/63eaf316-0a12-4d56-abb5-498ccab4b8d3/scratch/audit_l18_calibration.py).
- [ ] **Phase 2 Gate:** Proceed to Phase 3 MCTS **only** if the selected checkpoint preserves/improves 1-ply (no regression > 5k vs. 1,006.2k), passes canonical OOD, and keeps Level 18 dead p95+ ≤ 0.35 Teq and Level 18 crisis mean ≤ +0.15 Teq.

### Phase 3 — Post-Pilot Verification (~1.7 hours, gated on Phase 2 PASS)
- [ ] Run **300 paired games of 2-ply (`k1 = 5`) + `S=220` stitch** (validation seeds 91,000,000 and 91,010,007, ~16 minutes) vs. `rc_xs2_ei2` (1,077.8k / 1,091.5k).
- [ ] Run **100 paired games of 500-sim MCTS + `S=220` stitch** (seed 91,000,000, ~86 minutes) vs. `rc_xs2_ei2` (1,102.5k / 1,116.2k).

### Phase 4 — Adaptive Follow-Up or Approved Fallback Order (A → B → C)
- **If Phase 2–3 climbs cleanly:** Run online 2-ply RL (`Retrace(λ)` + `V2_diff` + anchor) on **`rc_m`** (`u230_ei2_rc_m`, ~1,000 games in ~2.5 hours + 300-game 2-ply evaluation in ~45 minutes) or run a second `rc_xs2` leg to test continued improvement.
- **If Phase 2 calibration passes cleanly but `rc_xs2` finishes flat (273k capacity ceiling):** Pivot directly to **`rc_m`** online 2-ply RL.
- **If online 2-ply hits our 2-failure stop-loss:** Halt online 2-ply training and execute user-approved fallback order **A → B → C** inside remaining budget:
  - [ ] **Fallback A (OOD Calibration Strategies 1 + 2 on `rc_m_ei3`):**
    1. **Strategy 1:** Relabel the 2,500 Option-3 burst boards with `backup=mean` 500-sim MCTS (~18 minutes) — eliminating `backup=max` crisis optimism while matching MCTS value scale (keeping exact-zero dead candidates).
    2. **Strategy 2:** Harvest 150 dedicated Level 18 danger-burst games (2-ply via `rc_m_ei3`, ~15–20 minutes) to eliminate the 0.03% Level 18 dead-board sparsity.
    3. Train `rc_m_ei3_cal_anc` (10 epochs, ~17 minutes) and run the **10-second calibration gate** (Level 18 dead p95+ ≤ 0.30 Teq and crisis mean ≤ +0.20 Teq). Evaluate 2-ply (~25 minutes) and, only if calibration clears and time permits, 500-sim MCTS.
  - [ ] **Fallback B (`L=64` live-play simulation scaling on `rc_xs2_ei2`):** 30–50 paired games at 1,000 simulations (~180 ms per move) and/or 1,500 simulations (~270 ms per move) inside a 300 ms per move live budget.
  - [ ] **Fallback C (Tighten official champion SE):** 100–200 additional games (seeds 91,010,007 and 91,020,014) on `rc_xs2_ei2` 500-sim MCTS + `S=220` stitch.

---

## 3. Code Review Sign-Off & Execution Log

- **Phase 1 3-Reviewer Audit (`2026-12-29`):**
  - **Logic & Compliance (`facfbcf1`):** 0 HIGH, 3 MEDIUM (`--sib-replay-capacity` lower bound, milestone EMA preservation against OOD overwriting `best_ema.pt`, parity/masking unit test gaps), 4 LOW (`num_pieces` check, proxy-mode logging, `--final-eval-seed` anchor check, `sib_out` early clear) — **all fixed**.
  - **Perf & Scale (`1a76bccd`):** 3 HIGH (`replay_ratio` + warmup wave sizing for ~1,500 games in 5,000 steps, `max_pairs_chunk=1024`, `--max-pieces 1000 --eval-max-pieces 1000`), 4 MEDIUM (`512`-board aligned batch + single `torch.stack` sync, `wave_horizon = 3.0`, eval milestone sizing) — **all fixed**.
  - **Readability (`cd122a18`):** 3 HIGH (deduplicated loss helpers across `train_pilot.py` & `distill_2ply.py`, CLI `--sib-replay-capacity` / `--diff-batch-dec` validation, expanded unit test coverage), 4 MEDIUM (`_print_arm_diagnostics`, `train_step_v2diff` / `SibDiffReplayBuffer` boundary checks, `sib_out` docstring & clear, plan doc style) — **all fixed**.
