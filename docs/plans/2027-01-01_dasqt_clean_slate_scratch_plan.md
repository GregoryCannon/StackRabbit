# DAS + QuickTap Clean-Slate From-Scratch Plan (Minimal Staged Regimen)

**Date:** January 1, 2027  
**Status:** Ready for Fresh Thread Handoff (governed strictly by [nn_hard_rules.md](../nn_hard_rules.md))  
**Target End-State:** A clean, fully grounded, non-soupy DAS + QuickTap stack culminating in strong **18-frame RT (`das_qt_rt18`)** full-game `18 → 29+` play (exact unpruned `k1 = 0`, `ply2_mode = "nnb"`), built literally from random weights (`0`) with **zero inherited mystery-meat soup**.  
**Target Hardware:** Apple Silicon MPS float32 (`--fp16-trunk` inference) on local MacBook Air M5 (16 GB).

**Glossary & Companion References:**
- [shared_glossary.md](../shared_glossary.md) — Repo-wide NES Tetris, neural network, and evaluation terminology.
- [nn_hard_rules.md](../nn_hard_rules.md) — Mandatory experiment invariants (1-variable diff budget, frozen partner, Gate Before Stack, Promote or Revert, 3-zone sequential Tier 2 rule, and **Science Reviewer** gate).
- [project_overview.md](../project_overview.md) — Current champions and full DAS + QT 18f RT reference scoreboard.
- [time_estimation.md](../time_estimation.md) — Same-host throughput reference and ±25% ETA accountability scoreboard.
- [2027-01-01_dasqt_rt18_scientific_iteration_plan.md](2027-01-01_dasqt_rt18_scientific_iteration_plan.md) — Prior session record (CRN microbenchmark validation, Champion `N = 300` `S_dev` certification, `dd_v1` promotion, and `FL-A`/`FL-B` fast-lab findings).
- [2027-01-01_dasqt_sa_factored_value_plan.md](2027-01-01_dasqt_sa_factored_value_plan.md) — Factored Survival & Advantage `(S, A, λ_root)` + `(Δlogit_S, ΔA)` `DeltaDasNet` proposal (to be tested directly in Stage 2).
- [mistakes_and_learnings.md](../mistakes_and_learnings.md) — Historical training, boundary, and measurement failure catalogue.

**Local Abbreviations:** **QT** (QuickTap); **RT** (Reaction Time, specifically 18-frame); **CRN** (Common Random Numbers paired micro-episodes); **Teq** (Tetris-equivalent score units at Level 18: 22,800 points per Tetris).

---

## 1. Core Philosophy & Motivation

Prior DAS + QT `u230` models accumulated layers of un-ablated complexity across multiple lineages (`l18`/`l19` specialists → anchored `piece_diff` distill → band-stratified `reach` + `burst` RL → `A3b` → DAS-free `V_full` → `NS3` with `sib_v7`, `sib_pdiff`, `ply2_dead`, and a corrupted static anchor file). When transferred to `das_qt_rt18`, nobody could isolate which mechanisms were genuinely load-bearing versus dead weight or active harm.

**The Clean-Slate Rule:**
1. **Start each stage literally from random weights (`init_ckpts = ""`)** with the **absolute simplest training recipe** — pure HL-Gauss `Retrace(λ = 0.92)`, **zero** `replay_bands`, **zero** static anchor files, **zero** `sib_v7`/`sib_pdiff`, **zero** `ply2_dead`, **zero** `reach` pool, and **zero** bursts or dead candidates unless proven necessary.
2. **Measure against known ceilings & Tier 0 audits.**
3. **Escalate strictly one variable at a time ([nn_hard_rules.md](../nn_hard_rules.md)):** Only add a grounding mechanism (or 2-ply upgrade) if the minimal run demonstrably lags the known ceiling or fails a concrete Tier 0 / seam-honesty / OOD / survival check. Every addition requires a 5-line Hypothesis Card, a mechanical `config.json` diff against the stage's `control_run`, a pre-launch **Science Reviewer** audit, and strict **Promote or Revert**.

---

## 2. Current Champion & Known Stage Ceilings (Benchmarks to Match / Beat)

- **Official `das_qt_rt18` Champion (`nn_live_server_config.json`):**
  - `V_full`: `experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/c9/latest.pt` (`rc_s`, 623k, `--das-encoding none`, `ema_state_dict`)
  - `DeltaDasNet`: `experimental/tabula_rasa_pilot/runs/2026-12-31_rt18_phase3/delta_das_18f_v1_xs2_huber1_mix24k_ep25.pt` (`NS3_vfull`-native `18f`, `xs2`, 141k)
  - Level 29 seam: `experimental/tabula_rasa_pilot/runs/l29_dasqt_rc_s_seam_xgrav/free/latest.pt`
  - **Reference Scores (exact `k1 = 0`, `2ply_all_nnb`, `--fp16-trunk`, L29 seam proxy):**
    - `NS3_vfull + NNB_dd` pooled 450g (`300g` `S_dev` 92.2M + `150g` P4D 91.03M): **1,257,845 ± 3,858** (med 1,263,785, raw 0 → 230 **1,225,435**, `surv230` **95.6%**, TRT **78.90%**, `lowD` **17.34%**). Cached `S_dev` shards: `runs/2027-01-01_rt18_sci/tier2_sdev/champ_ns3_nnb_n100_s92200{000,100,200}.json`.
    - `NS3_vfull + dd_v1` paired `N = 300, H = 60` CRN vs. `NNB_dd`: **+409 ± 504** (`z = +0.81`, `W/L/T = 21/14/265`, 0/300 top-outs, `lowD` −0.11 pp).
- **Known Per-Stage Reference Ceilings (DAS + QT `rc_s`, 1-ply / 2-ply):**
  - **Level 29 (stationary, empty start, 1-ply, `seed = 91,029,000`, 500g):** `l29_dasqt_rc_s_seam_xgrav/free/latest.pt` scored **44,275 ± 1,279** (`das_qt`) / **43,313 ± 1,267** (`das_qt_rt18`, med 40,800, 18.2 lines, 12.9% TRT, 30.5% lowD). *(Note: also verify Seam-Honesty on real L28→L29 handoffs!)*
  - **Level 19 → 28 (100 lines, progressive `base_lines = 130`, `das_qt`):** Prior clean 3-expert chain scored ~518.7k (`2ply_k5`, 500g, `surv230` 91.4%).
  - **Level 18 (130 lines, `das_qt`):** Prior clean 3-expert chain scored ~600.0k (`2ply_k5`, 500g, `surv130` 99.6%).
  - **Unified `0 → 230` (`das_qt` NNB):** `A3b` **1,158,764 ± 5,492** (500g `2ply_k5`, stitched with L29+); `NS3_vfull` **1,155,820 ± 10,111** (100g `2ply_k5`).
  - **True End-to-End Champion Validation Requirement (User Directive):** Before promoting any final full-game `18 → 29+` Champion, run **live Level 29 playout (`230 → topout`)** rather than relying solely on the deterministic `SeamPayoutEvaluator` proxy (keep the proxy for low-variance dev iteration and raw `0 → 230` tracking, and add stitched live L29 playout for true champion confirmation).

---

## 3. Staged Clean-Slate Roadmap (1-Variable Escalation Per Stage)

### Locked Architectural Decisions (User-Confirmed)
1. **Start with `das_qt` (NNB) first:** Build and validate the clean minimal pipeline in NNB `das_qt` across Stage 1 (Level 29) and Stage 2 (Level 19 → 28) before transitioning to `das_qt_rt18` 2-ply.
2. **Factorized DAS everywhere (`V_full + DeltaDasNet`):** All new DAS models across every stage use DAS-free `V_full` (`--das-encoding none`) paired with a monotonic `DeltaDasNet` (zero embedded `scalar1`/`legacy4` DAS globals). *(Implementation check in Stage 1: verify `SeamPayoutEvaluator` supports wrapping a DAS-free L29 `V_full` with its L29 `DeltaDasNet` so line-230 handoffs still price `(board, das)` cleanly.)*
3. **Incorporate Factored `(S, A, λ_root)` testing in Stage 2 (Level 19 → 28):** Use Stage 2's clean 100-line uniform-gravity horizon as the first A/B testbed for [2027-01-01_dasqt_sa_factored_value_plan.md](2027-01-01_dasqt_sa_factored_value_plan.md) (comparing `(S, A, λ_root)` + `(Δlogit_S, ΔA)` `DeltaDasNet` directly against the minimal scalar `V_full` scratch control `L19-0`) before scaling to Level 18 / unified `0 → 230` / `das_qt_rt18` (where `(S, A, λ_root)` eliminates both the `L18 → L19` transition cliff and the +9.2 Teq global scale gap by construction).

---

### Stage 1 — Level 29 Stationary Killscreen Seam (`start_level = 29, stationary = true`)

- **Minimal Scratch Baseline (`L29-0`, `control_run`):**
  - Architecture: `rc_s` (`next_piece`, **DAS-free `V_full` `--das-encoding none`**, `arms = "free:-1"`, `num_bins = 128` or `256`) + paired L29 `DeltaDasNet` (`xs2`, trained on L29 CRN paired-DAS rollouts once `V_full` converges; note that during bootstrap `V_full` training we can start with zero-penalty wrapper then iterate `DeltaDasNet` cleanly, or test `ZeroPenaltyDasWrapper` → `DeltaDasNet` → `V_full`).
  - Physics: `das_qt` (verified physically identical to `das_qt_rt18` at 1G: −962 ± 1,155 over 500g, 293/500 exact identical games).
  - Algorithm: Pure 1-ply **`Retrace(λ = 0.92)`** (for cross-stage consistency), `diverse` Boltzmann exploration, `ema_decay = 0.995`, `batch_size = 512`, `replay_ratio = 2.5`, cosine LR.
  - **Zero soup:** `burst_game_frac = 0.0`, `dead_cand_max_per_tick = 0`, `start_pool_frac = 0.0`, `replay_bands = ""`, `anchor_weight = 0.0`.
  - **ETA (Air M5 `rc_s` L29 chart rate ~460 opt/min):** ~26 min for 12k steps / ~52 min for 24k steps (pre-register exact budget + Hypothesis Card + pass Science Reviewer before launch).
- **Stage 1 Gate (strictly on `latest.pt` EMA):**
  1. **Empty-start L29 score** (`500g` paired on `seed = 91,029,000`, both `das_qt` and `das_qt_rt18`) vs. reference **44.3k / 43.3k**.
  2. **Seam-Honesty Gate (critical for `--seam-ckpt`):** Evaluate predicted `V(handoff)` vs. realized L29 rollout score across realistic Level 28 handoff boards (including deep right-well, low-DAS, and messy/tall handoffs; check `|mean_pred − mean_realized|` and high-stack positive bias).
  3. **Tier 0 OOD & dead-board sanity** on L29 + verify `SeamPayoutEvaluator` supports `V_full + DeltaDasNet`.
- **1-Variable Escalation Ladder (ONLY if `L29-0` fails a gate):**
  - *If empty-start score lags:* increase step budget / tune cosine LR schedule.
  - *If Seam-Honesty fails (optimistic bias on deep-well / messy L28 handoffs):* test **1-variable** start-pool addition — either **all-possible-wells exploring starts** or a **real L28→L29 handoff pool** (`start_pool_frac`), verifying Seam-Honesty improves without hurting empty-start play.

---

### Stage 2 — Level 19 → 28 (`start_level = 19, base_lines = 130, max_lines = 100`, `das_qt` NNB, `--seam-ckpt` = Stage 1 Clean L29)

- **Minimal Scratch Scalar Control (`L19-0`, `control_run`):**
  - Pure 1-ply **`Retrace(λ = 0.92)`** from random weights (`init_ckpts = ""`), **DAS-free `V_full` (`--das-encoding none`)** + L19 `DeltaDasNet`, using Stage 1's clean L29 as `--seam-ckpt`, **zero** bursts (`0.0`), **zero** `dead_cand` (`0`), **zero** `start_pool` (`0.0`), **zero** `replay_bands` (`""`), **zero** static anchors (`0.0`).
  - *(Note: optional brief Phase-1 right-well scaffold `c9` can be decided up front or tested as a clean 1-variable check if `free:-1` converges slowly or splits wells.)*
- **Stage 2 Evaluation:**
  - Tier 0 audit (held-out val, exhaustive dead anchors, empty-board monotonicity `L130..L229`, canonical/stress OOD probes).
  - Locked paired 1-ply (`300g–500g`) and 2-ply (`2ply_k5` / `k1 = 0`) evals with **live L29 continuation** (and seam proxy tracked alongside).
- **Stage 2A — 1-Variable Scalar Escalation Ladder (add ONLY what Tier 0 / eval exposes as broken):**
  1. **+ Organic 3-style bursts** (mild `burst_game_frac = 0.10–0.15`, zero `replay_bands`) — test if tall-stack OOD / crisis survival lags.
  2. **+ Live dead labels** (`dead_cand_max_per_tick = 4` — zero static anchor file) — test if exhaustive dead-anchor `p95` / `max` fails.
  3. **+ 2-ply upgrade (`V2_diff`)** — once 1-ply is cleanly grounded, upgrade to 2-ply via clean `V2_diff` (offline 2-ply harvest + `distill_2ply.py`, OR clean online 2-ply `Retrace + V2_diff`), strictly testing 1 variable at a time. *(Note: `V2_diff` requires 2-ply sibling targets; it does not apply to 1-ply `Retrace`.)*
- **Stage 2B — Factored `(S, A, λ_root)` Head & `(Δlogit_S, ΔA)` `DeltaDasNet` A/B (Per [2027-01-01_dasqt_sa_factored_value_plan.md](2027-01-01_dasqt_sa_factored_value_plan.md)):**
  - **Why test right here on Level 19 → 28:** Uniform 2-frame gravity makes neutral-board definition, equilibrium Tetris rate `ρ_root`, and local horizon `T` clean and fast to calibrate (~30–40 min runs) before scaling to mixed-gravity `0 → 230` and `das_qt_rt18`.
  - **Exact matched A/B vs. scalar `L19` control:**
    1. Implement minimal opt-in `(S, A)` head (`train_pilot.py`), `combineSA` + `clearRewardTeq` (`deep_search.py`), and `(Δlogit_S, ΔA)` `DeltaDasNet` mode (`delta_das.py`) with unit tests + 3-reviewer code audit.
    2. Train `L19-SA` from random weights under the exact same minimal scratch budget and grounding settings as the locked scalar `L19` control (`latest.pt` EMA only).
    3. Compare paired 1-ply and 2-ply Level 19 → 29+ (live L29 continuation) scores, height/survival monotonicity, OOD probes, and `λ_root` sensitivity (`RemExact` vs. tuned `λ_root`) — plus verify `(Δlogit_S, ΔA)` scale invariance across differently scaled checkpoints.
    4. **Decision Gate:** Promote `(S, A, λ_root)` into Stage 3 (`L18` / `0 → 230` / `das_qt_rt18`) if it matches or beats scalar `V_full` on Level 19 → 29+ while keeping clean survival/OOD calibration; otherwise keep scalar `V_full` and document the exact failure mode.

---

### Stage 3 — Level 18 (`0 → 130`) & Unified `0 → 230` (`das_qt_rt18` `k1 = 0`)

- Carry forward **only** the mechanisms that survived Stage 2's 1-variable Promote-or-Revert filter.
- Decide after Stage 2 whether to:
  - Train a clean Level 18 (`0 → 130`) specialist with Stage 2 as `--seam-ckpt` (building a clean zero-soup 3-stage stack first, then unifying without `replay_bands`), **or**
  - Train unified `0 → 230` directly using Stage 1's clean L29 seam.
- Upgrade to exact `k1 = 0` `das_qt_rt18` using our locked CRN Tier 1B (`eval_crn_micro.py`) + Tier 2 `S_dev` (`92,200,000`) 3-zone sequential harness, and verify final Champion promotion with **live Level 29 playout (`230 → topout`)**!

---

## 4. Checklist for the New Thread

- [ ] Re-read [nn_hard_rules.md](../nn_hard_rules.md) and [2027-01-01_dasqt_sa_factored_value_plan.md](2027-01-01_dasqt_sa_factored_value_plan.md).
- [ ] Verify `SeamPayoutEvaluator` supports DAS-free `V_full + DeltaDasNet` for Level 29 seam handoffs (add minimal support + unit test if needed).
- [ ] Pre-register the 5-line Hypothesis Card for **`L29-0`** (minimal scratch Level 29 `Retrace(0.92)`, DAS-free `V_full` + L29 `DeltaDasNet`), verify Air M5 ETA against [time_estimation.md](../time_estimation.md), and pass an independent **Science Reviewer** pre-launch audit.
- [ ] Run `L29-0`, evaluate empty-start 500g score + **Seam-Honesty Gate** on realistic L28 handoffs + Tier 0 OOD, and log compute in [time_estimation.md](../time_estimation.md).
- [ ] Only if `L29-0` fails a gate, run a single-variable fix (`L29-1`: all-wells vs. handoff pool); otherwise lock `L29-0` and move to **`L19-0`**.
- [ ] Execute Stage 2A (`L19-0` minimal scratch scalar `V_full + DeltaDasNet` in `das_qt` NNB → 1-by-1 escalation only as needed: bursts, dead labels, `V2_diff` 2-ply).
- [ ] Execute Stage 2B (**Factored `(S, A, λ_root)` + `(Δlogit_S, ΔA)` `DeltaDasNet` A/B** vs. locked scalar `L19` control on Level 19 → 28).
- [ ] Execute Stage 3 (`L18` / unified `0 → 230` → `das_qt_rt18` `k1 = 0` using the winning value parameterization + live Level 29 end-to-end validation).
