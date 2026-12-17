# Universal Tablebase & Neural Network Training Strategy (`NB` & `NNB`)

This document defines the **standard training strategy** for all stationary 20-row NES Tetris tablebase (`TB`) and neural network (`NN`) projects — covering both **Next-Box (`NB`)** and **No-Next-Box (`NNB`)**, all levels (Level 18, Level 19, and future levels), and all discount factors (`γ`).

> **Revision 2 (December 8, 2026):** Rewritten after the endgame Step 5.3f F7 investigation ([completed_2026-12-07_endgame_tb_investigation_plan.md](plans/completed_2026-12-07_endgame_tb_investigation_plan.md)) disproved several Revision 1 prescriptions — most notably the cold `V_out = 0` finite-horizon climb and pessimism mechanisms applied during iterative climbs. Every claim now carries an **evidence tier**:
> - **[VALIDATED]** — survived paired testing or repeated gate-checked use.
> - **[DISPROVEN]** — falsified with quantitative evidence; do not re-run without a new mechanism that addresses the specific failure.
> - **[PROPOSED]** — plausible but unvalidated; each lists the cheap experiment that would upgrade it.
>
> Revision 1 read as more self-assured than the evidence justified; this revision corrects that. The PROPOSED items are hypotheses, not prescriptions — promote them only after their upgrade experiments pass, and treat this document's FH section (Section 6) as an honest record of what is and is not solved.
> **Revision 3 (December 10, 2026):** Re-allows the one-time `PerPiece (γ=0.995) → PerLine (target γ)` bridge as the default cold-start for absolute-scratch stationary models in both NB and NNB (Section 3, Step B0). All other cross-`(mode,level,γ)` reuse remains retired. This aligns the strategy with [tablebase_hard_rules.md](tablebase_hard_rules.md) ("No cold PerLine from V=0") and [completed_2026-11-30_tetris_20row_nnb_plan.md](plans/completed_2026-11-30_tetris_20row_nnb_plan.md) Section 0 ("No cold PerLine from V=0").
> **Revision 4 (December 14, 2026):** Integrates the **Frontier Alignment Audit (v2)**, **Playout Policy Iteration (PPI)** value-grounding escape (including the `gen975g` imitation-rank safeguard for strong walkers), and **Mixed Clean Distillation (fringe persistence)** validated in the Dec 10–12 NNB L18 grounded-loop pilot ([completed_2026-12-10_nnb_l18_grounded_loop_retrospective.md](plans/completed_2026-12-10_nnb_l18_grounded_loop_retrospective.md)) and [completed_2026-12-08_playout_policy_iteration_plan.md](plans/completed_2026-12-08_playout_policy_iteration_plan.md), plus the NB mode-conditioning rules surfaced by the 30 Hz NB frontier audit ([completed_2026-12-13_tetris_20row_30hz_retrospective.md](plans/completed_2026-12-13_tetris_20row_30hz_retrospective.md)).

For the underlying solver and data-hygiene invariants, read alongside [tablebase_hard_rules.md](tablebase_hard_rules.md); for cost-model rules, read alongside [time_estimation.md](time_estimation.md) (especially Mandatory Rule 5); for PPI/grounding primary records, read alongside [completed_2026-12-10_nnb_l18_grounded_loop_retrospective.md](plans/completed_2026-12-10_nnb_l18_grounded_loop_retrospective.md) and [completed_2026-12-08_playout_policy_iteration_plan.md](plans/completed_2026-12-08_playout_policy_iteration_plan.md).

---

## 1. Glossary

| Term | Plain-English Definition |
|---|---|
| **Tablebase (`TB`)** | Lookup table storing exact solved continuation values (`V`) for millions of common 20-row board states (typically `15M` pure `visits >= 2` states). |
| **Neural Network (`NN`)** | Compact `v3` (`335` input features) `256×64` network distilled from a `TB` to score boards *outside* the `TB`. |
| **Next-Box (`NB`) & No-Next-Box (`NNB`)** | Our two game modes: `NB` sees the next piece preview and solves live 18-frame reaction time (`RT`) via `solve_rt_20row`; `NNB` plays without next-piece preview via `solve_20row --play-mode=nnb`. |
| **Reaction Time (`RT`)** | 18-frame human reaction delay simulated in live `NB` play (`solve_rt_20row`). |
| **Discount Factor (`γ`)** | Per-line discount factor governing aggression vs. survival (higher `γ` raises equilibrium value `E[V(0)]` and favors survival). |
| **PerPiece vs PerLine Discounting** | PerPiece multiplies future value by `γ` once per piece placement. PerLine multiplies by `γ^lines_cleared`, charging an opportunity cost per line. They are different regimes even at the same numeric `γ`. |
| **PerPiece Bootstrap (B0)** | One-time scratch procedure: converge `PerPiece γ=0.995` from `V_out=0` from below in the *same* `(mode,level)`, then downward-bridge (`α≤1.0`) once into the target PerLine `γ` to seed PerLine Universal Base Convergence (U1). Never repeated for later γ changes. |
| **Boundary `NN` & Safety Margin (`m`)** | Out-of-TB exits inside a solver are scored as `max(0, V_NN − m)`. The margin `m` guards against positive `NN` estimation errors causing spires or premature exits. |
| **Mean Absolute Error (`MAE`) & Tail `p95` / `p99`** | `MAE` is average `NN` error on held-out boards; `Messy p95` and `Messy p99` are the 95th and 99th percentile *signed* positive errors (`pred − target`) on messy (`holes > 0` or `H > 8`) boards. |
| **Out-of-TB Teacher Fraction (`--out-of-tb-frac`)** | Gradient weight given to pure-Bellman out-of-TB teacher decisions relative to clean on-policy decisions during `NN` training. |
| **Out-of-Distribution (`OOD`) Probes** | Sanity checks measuring `V_NN` on synthetic tall/dead stacks (`H = 12, 14, 16`) to confirm values decrease monotonically toward zero. |
| **Soft Monte Carlo (`Soft-MC`) `z` & `steps`** | Post-solve 4,000-game check verifying solver self-consistency (`z <= 3.5`) and healthy in-TB run length (`steps` has not collapsed). |
| **Universal Base Convergence (U1)** | First stage of the universal pipeline: monotonic same-regime `TB ↔ NN` convergence starting from hard `V_out = 0` and climbing from below. Spell out in prose; use `U1` only where conciseness is needed. |
| **Universal Out-of-TB Curriculum (U2)** | Second stage of the universal pipeline: full 8-step, 3-round pure-Bellman out-of-TB teacher curriculum, calibration polish, and final `TB` re-solve + matched polish. Spell out in prose; use `U2` only where conciseness is needed. |
| **Deficit Mechanism** | Any mechanism that subtracts value from boards for reasons *other than their true quality*: `V_out = 0` (deficit by exit probability), asymmetric LCB (deficit by outcome variance), flat margins (deficit by fiat). See Principle 4. |
| **Evidence Tier** | The **[VALIDATED] / [DISPROVEN] / [PROPOSED]** tag marking how firmly each claim in this document is supported. |
| **Pilot-First Scaling** | Running every new or modified pipeline end-to-end at `5M` states to measure per-round healing rate and per-stage cost before any `15M` commitment (Principle 5). |
| **Healing Rate** | Round-over-round recovery speed of misvalued board classes (measured, e.g., ×1.3–2 per round in the endgame v2 run) — the convergence-rate measurement Principle 5 requires before scaling. |
| **Frontier Alignment Audit (v2)** | Fast (~3–5 min) stratified rollout diagnostic measuring TB anchor depression (A: clean in-TB) and NN boundary bias / positive-error tail p95pos on actual solver exits (B: 1-step-out / double-miss frontier; C: deep dig crisis) against both Hybrid and NN-only realized oracles. Gates whether PPI grounding is needed and sizes solver margin m. |
| **Playout Policy Iteration (PPI)** | Value-grounding escape that labels boards with long-horizon realized playout returns under the current policy (minimal bootstrap echo) to break TB/teacher value depression that 2–3 ply Bellman loops cannot heal. Used as a *value-grounding operator* for the solver boundary, not a standalone policy-refinement operator. |
| **Imitation-Rank PPI** | PPI variant (`gen975g` pattern) that pairs long-horizon playout value labels with Boltzmann ranking contrasts imitating the strong walker's own move orderings, preventing noisy value regression from destroying sibling ordering and causing positive bias flips. |
| **Mixed Clean Distillation** | Cold distillation that mixes standard TB decisions (~85% gradient weight) with a fixed stratified out-of-TB fringe pool (~15% weight) labeled by the calibrated prior/PPI net's plain reads, preserving frontier competence through the TB distillation bottleneck without spending TB slots on fringe boards. |

---

## 2. Operating Principles

> **Operating Mantra (revised):** Don't improvise mid-run, don't skip steps, and **don't launch a pipeline whose per-round healing rate and per-stage cost you haven't measured at pilot scale.** Improvised shortcuts to shave minutes have cost hours every time — and so has launching an unmeasured pipeline (the endgame v2 run spent 11.6 hours discovering a healing rate and cost a 5M pilot would have measured in ~1.5). Boring execution is necessary but not sufficient: boringly executing a wrong or unaffordable pipeline is still a loss.

> **Why these principles are strict (provenance).** The clean start-to-finish pipeline with no cross-run dependencies was not a stylistic preference — each rule below was earned by a specific failure. A scannable catalogue of those failures and the lesson each one bought lives in [mistakes_and_learnings.md](mistakes_and_learnings.md) (boundary cliffs baked into final artifacts while gates passed, cash-out spirals Soft-MC couldn't see, legacy-loss spires, OOD-net inheritance, state-set shrinkage, teacher pollution, unpriced cloud costs, and the ad-hoc per-run pipelines that Step 5.3e RC4 called *"confusing and fragile"* — the sentence that created this document). Deeper primary sources: the 19-attempt boundary-transfer ledger in [gamma_transfer_guide.md](gamma_transfer_guide.md), the incident anatomy in [completed_2026-12-05_step_5_3e_g980_postmortem.md](plans/completed_2026-12-05_step_5_3e_g980_postmortem.md), and the sampling/boundary/`V(0)`-coupling discoveries in retrospective Section 7. Read the PROPOSED items below as attempts to *extend* this playbook safely — never as license to improvise around it.

1. **Strict Regime Isolation (`(mode, level, γ)`)** **[VALIDATED]:**
   - Never pass a `TB`, `NN`, or digout teacher trained for a *different* `(mode, level, γ)` into any solver or trainer.
   - **Retired permanently:** `0-frame → RT` boundary handoffs, cross-level/mode boundaries, cross-`γ` `PerLine→PerLine` boundaries, `--init-scale` / cross-`γ` `--guide-nn` for γ changes, and resuming a training curriculum midway from another regime's checkpoints.
   - **Exactly one exception — one-time scratch bootstrap:** a `PerPiece γ=0.995 → PerLine (target γ)` bridge **within the same `(mode,level)` at absolute scratch only** (Section 3 Step B0), downward-only (`α≤1.0`), followed immediately by matched unscaled PerLine rounds. This is the default cold-start; it is not a γ-sweep tool and is never reused for bracketing, boundary upgrades, or history.
   - **Only other allowed cross-regime reuse:** an unlabeled board state set (`.states.bin`) from the same `(mode, level)`, because board keys carry no `V` and no `γ`.
2. **One Network Architecture & Loss Everywhere** **[VALIDATED for stationary]:**
   - Always train **`v3 256×64`** (`--feature-version=3 --h1=256 --h2=64`) using value-focused Huber + mild ranking:
     ```text
     --val-weight=3.0 --child-val-weight=3.0 --rank-weight=1.5 --huber-delta=0.25
     --max-decisions=1000000 --val-decisions=15000
     ```
   - Leave `--danger-frac` at the unified built-in default (0.15 for both NB and NNB) unless an OOD probe fails monotonicity (in which case raise `--danger-eps=0.50`).
   - **Cold-start by default; warm-start (`--init-nn`) only when quality requires it.** The default applies to **stationary** distillations, where it is validated (Steps 5.3c/5.3d). For iterative finite-horizon climbs, the deficit-based cold `V_out = 0` Round 1 is **[DISPROVEN]** — see Section 6.
     - **Warm-start (`--init-nn`) validated uses:** (1) asymmetric / tilted losses from a converged symmetric checkpoint on the same TB — **but note the scope: LCB fine-tunes are validated as *one-shot frozen solver boundaries*** (Steps 5.2b/5.3a) *and* **[DISPROVEN] when re-applied on every round of a climb** (endgame Cause 1); and (2) multi-stage curriculum continuation & low-weight calibration polish (U2 Steps 4, 6, 7, 8a, 8d).
     - **Never inherit or guide from an OOD-failing net:** never pass a net that failed its OOD gate as `--init-nn` or `--guide-nn`. If a prior symmetric net failed OOD, guide the next round's rollouts with that round's clean-OOD solver boundary net (or omit `--guide-nn`). **[VALIDATED]**
   - **Retired permanently:** `v2`, `128×64` solver shortcuts, and legacy `vw=1, rw=4, delta=0.50` 30-epoch runs.
3. **Always Run the Full End-to-End Curriculum** **[VALIDATED for stationary]:**
   - Every production stationary `TB + NN` runs the complete **Universal Out-of-TB Curriculum** (3-round teacher + calibration polish) from start to finish on its own converged `TB`. Never patch together half-finished checkpoints or borrow intermediate teachers from another run.
   - *Scope note:* this principle is validated for the stationary pipeline (Section 3). The finite-horizon variant of the curriculum is **under revision** — see Section 6; do not assume the stationary curriculum transfers.
4. **No Value-Deficit Mechanisms on Iterative Climbs** **[VALIDATED as a diagnosis; replacement mechanisms PROPOSED]:**
   - A *deficit mechanism* subtracts value from boards for reasons other than their true quality: `V_out = 0` (deficit by exit probability), asymmetric LCB (deficit by outcome variance), flat margins (deficit by fiat — proportionally brutal on low-value boards, e.g., a constant margin nearly halves a board worth 0.2 normalized units while barely touching one worth 2.0).
   - Inside an iterative `TB ↔ NN` climb, every deficit lands hardest on exactly the boards the climb is trying to heal, persists into the solved `TB`, and is then distilled into the next `NN` — so healing stalls. Endgame evidence: with a fully *unbiased* boundary (symmetric ensemble-min, `m = 0`), buried-hole board classes still healed only ~1.3×/round because the *teacher labels* carried the deficit forward (2-ply labels bottoming out at the prior round's depressed values); boundary-side deficits (Steps 5.3f's LCB + `--allout-margin=0.10`) made it far worse (Cause 1: 2.45× multi-exit amplification at `γ = 1.0`).
   - **Applies to:** the solver boundary, teacher margins (`--out-margin` / `--allout-margin`), and any training-time value clamp — during any multi-round climb.
   - **Where deficit mechanisms remain acceptable:** (a) a *stationary* solve with `V_out = 0` Round 1 — the solver iterates internally to convergence within a single invocation, so the deficit never persists into a distilled artifact; (b) *runtime* margins — they never feed back into training; tune them freely by paired sweep after training completes. (c) LCB as a one-shot frozen boundary on a converged TB (validated in Steps 5.2b/5.3a) — but never re-applied per climb round.
5. **Pilot-First Scaling** **[VALIDATED retroactively]:**
   - Run every new (or newly modified) pipeline end-to-end at `5M` states and **measure** (a) the per-round healing rate on the value classes that matter and (b) per-stage wall cost, before committing `15M` (or cloud) compute.
   - Evidence: Gen 4's cheap 5M pilots caught two game-saving bugs (`796600f` sibling eviction, `de05b5c` `lc = 0` overshoot) and measured a +8,588-point fix for ~1 hour of compute; the endgame v2 run skipped this, went straight to 15M on cloud, and spent 11.6 hours to learn a healing rate and cost a pilot would have measured for ~10% of that. Section 5's `γ` bracketing is pilot-first applied to `γ` — this principle generalizes it to whole pipelines.

---

## 3. The Universal Pipeline (Stationary — Validated)

Every **stationary** training task — whether `NB` or `NNB`, changing `γ`, upgrading a boundary, or starting a brand-new level — uses this exact pipeline (**Universal Base Convergence (U1)** → **Universal Out-of-TB Curriculum (U2)**). *(Validated end-to-end in Steps 5.3c/5.3d: Level 18 `643.5k / 99.6%` goal, Level 19 `430.1k / 96.5%` goal.)*

### Universal Base Convergence (U1) — Monotonic Same-Regime `TB` Convergence
*(Skip straight to **Universal Out-of-TB Curriculum** if you already have a converged PerLine `TB` and clean `NN` at this exact `(mode, level, γ)` — e.g., Steps `5.3c` and `5.3d`.)*
**For absolute scratch (no converged PerLine `TB` at target γ exists), run Step B0 first. Never run PerLine Round 1 cold from `V_out=0`.**

- **State Set Setup:**
  - If a `15M` pure `visits >= 2` `.states.bin` already exists for this `(mode, level)`, reuse it directly.
  - For a brand-new level/mode with no `.states.bin`, start at `5M` pure `visits >= 2` states via `generate_20row`, refresh with `--merge-mode=compete` between rounds, and scale to `15M` via `--merge-mode=pin` (`< 94M` raw uniques/pass) once converged.
- **Step B0 — PerPiece Bootstrap (one-time, same `(mode,level)` only):**
  1. Converge `PerPiece γ=0.995` from below: `r0` Hard `V_out=0` → `r1..r2` Soft MPI (`m≥max(3×valMAE, Messy_p95)`, `v3 256×64` [NNB may use locked `192×64` exception], cold distill per round, no cross-regime inputs) until `E[V_pp(0)]` is near/above the target PerLine equilibrium (NB rule of thumb `≥~7.5`; NNB rule: `≥` pilot-measured PerLine target estimate). Do not bridge while `E_pp` is still depressed — continue PerPiece rounds.
  2. **Downward bridge once:** solve the target PerLine `γ` with `--boundary-scale=α≤1.0` (and `--init-scale≤1.0`, scaled `--guide-nn` only) using the converged PerPiece NNUE as the frozen boundary. Guardrails (from `gamma_transfer_guide.md` ledger #2/#7/#12 worked, #11/#13 failed):
     - `α>1.0` **never**; never use the bridge to lift a depressed fixed point — lift via TB capacity instead.
     - Pre-solve gate still applies: `E_bound − m ≤ E_target_est` and `m≥max(3×valMAE, Messy_p95)`; if `E_pp < E_target_est` choose `α<1.0` or abort and add PerPiece rounds rather than forcing `α=1.0`.
  3. **Matched PerLine convergence (mandatory):** run ≥1–2 unscaled (`α=1.0`) same-regime PerLine rounds (`--init` from bridged TB, boundary = distilled PerLine NNUE) until `|E_k−E_{k-1}|≤0.15`. The bridged solve is scaffolding — **the benchmarked TB must never be the bridged solve itself.**
  4. **B0 health gates:** `maxVBoard` `holes==0` & `maxV<theoreticalMax`, Soft-MC `z≤3.5`, `steps` not collapsed vs PerPiece baseline, monotonic OOD. Any failure → halt, do not enter U2.
- **Round 1 — Clean Hard-Boundary Seed (`V_out = 0`):**
  1. Solve directly in the target regime (`solve_rt_20row` for `NB`, `solve_20row --play-mode=nnb` for `NNB`) with **no `--boundary-nn`** (`V_out = 0`).
     - Zero `NN` evaluations (fast), zero spire risk, zero boundary cash-out risk.
     - *Why this is affordable here and not in finite-horizon climbs (Principle 4):* the stationary solver iterates internally to convergence within this single invocation, so the Round-1 deficit never persists into a distilled artifact. (For PerLine scratch runs this Round 1 is the *PerPiece-internal* Round 1 inside Step B0; the PerLine Round 1 is the bridged solve + first matched round above. If B0 is skipped because a converged PerLine TB already exists, this Round 1 text applies verbatim.)
  2. Distill clean `NN_1` (`v3 256×64`, cold `50 ep`, `lr = 2e-3 → 5e-5`, standard loss, no digout teacher yet, no `--guide-nn`).
- **Round `k >= 2` — Monotone Climb From Below:**
  1. Solve `TB_k` in the exact same regime using `--init = TB_{k-1}` and `--boundary-nn = NN_{k-1}` with safety margin:
     ```text
     m = max(ceil(3.0 * valMAE, 0.01), ceil(Messy_p95, 0.01))
     ```
  2. Distill clean `NN_k` (`v3` 256×64, **cold** 50 ep, `lr = 2e-3 → 5e-5`, standard loss, `--guide-nn` = prior round's clean-OOD net — or omit `--guide-nn` if none passed OOD).
- **Universal Base Convergence Stopping Rule:** Stop Universal Base Convergence once `|E_k − E_{k-1}| <= 0.15`.
  - Because `0 < E_1 < E_2 < ... → E*` climbs monotonically from below, `E_bound − m <= E_target` holds **automatically by construction** on every round, eliminating premature boundary exits and `0-frame → RT` reachability cliffs.

### Frontier Alignment Audit, PPI Value Grounding & Mixed Clean Distillation (Gate Before U2 & Boundary Re-Solves)

> **Why this stage exists ([completed_2026-12-10_nnb_l18_grounded_loop_retrospective.md](plans/completed_2026-12-10_nnb_l18_grounded_loop_retrospective.md), [completed_2026-12-08_playout_policy_iteration_plan.md](plans/completed_2026-12-08_playout_policy_iteration_plan.md)):** Standard solver gates (`Soft-MC` z, `steps`, `maxVBoard`) verify *self-consistency*, not *anchor honesty*. A TB whose boundary undervalues exits can pass every standard gate while uniformly undervaluing all boards by 0.5–0.7 Teq (and double-miss exits by 1.5–3.1 Teq). Looping U2's 2–3 ply Bellman teacher on a depressed anchor cannot heal it — over 90% of each short-horizon label echoes the depressed leaf values, and Bellman max amplifies positive noise on holed-tall boards (in Dec 10, U2 *hurt* runtime −22k and dig recovery −11.7pp on a depressed anchor, reversing to +31k / +4.6pp only after PPI grounding).

#### 1. Frontier Alignment Audit (v2) **[VALIDATED for both NB and NNB]**
Run the audit before entering U2, before promoting any new/re-grounded boundary NN into a solve, and after training any PPI student:

- **Strata (disjoint from held-out Dig Suite and test seeds):**
  - **A (clean in-TB):** clean boards inside the TB — measures distillation fidelity (`NN − TB`) and anchor depression (`TB − Oracle`).
  - **B (solver-exit frontier):** 1-step-out children of in-TB boards — the exact distribution the solver margin faces. For NB `--out-tb2=1` solves, split B into **B_tb2** (1-out with ply-2 TB re-entry) and **B_dm** (double-miss exits — the solver's actual NN boundary).
  - **C (deep dig crisis):** multi-miss crisis boards — calibration tail for dig recovery and out-of-TB play.
- **Oracles:** Run paired rollouts under both the **Hybrid policy** (primary for accuracy, matching deployed play; requires a near-true or long-horizon low-echo tail, e.g., min 80–120 lines/pieces) and the **Own-policy / NN-only** walker (conservative TB-independent stability bound, since V* ≥ V^π pointwise).
- **Mandatory Decision Gates:**
  - **Anchor Gate (before U2):** If A-stratum depression (`Oracle − TB` vs. Hybrid oracle) is **≥ 0.60 Teq**, stop and ground the TB via PPI + re-solve *before* running U2 dig training.
  - **Pre-PPI Necessity Gate:** Run PPI if and only if `|bias|` > 0.20 Teq on B/C or anchor depression > 0.20 Teq on A. If the walker is already calibrated, skip PPI — from a calibrated walker it can only erode sibling ordering.
  - **Margin Sizing & Stability Gate (before solving):** Size solver margin `m = clamp(ceil(p95pos_B, 0.05), 0.15, 0.80)` (using B_dm for `--out-tb2=1` solves). Require Fidelity `|NN − TB| ≤ 0.15` on A, `p95pos_B ≤ max(m, 0.50)`, and `|bias_B| ≤ 0.80`, alongside `E_bound − m ≤ E_target`.
  - **Post-PPI Verification Gate:** Re-audit on the exact same board set before any re-solve. Require `|bias|` and `p95pos_B` to shrink; reject any student whose bias grows or flips sign positive (`gen975b` pattern) regardless of label valMAE.

#### 2. Playout Policy Iteration (PPI) — Value-Grounding Escape **[VALIDATED for both NB and NNB]**
When the Frontier Alignment Audit fires the Anchor or Pre-PPI gate:

1. **Role discipline (Dec 10 Conclusion 8):** Treat PPI strictly as a **value-grounding operator** to produce a calibrated solver boundary — *not* as a standalone policy-refinement operator. PPI's fixed point (self-consistent greedy NN policy) differs from the TB Bellman-optimal fixed point, so judge a PPI student by its Frontier Audit calibration and downstream TB solve lift, never by standalone score alone; refine the policy itself via exact TB re-solves + U2 dig training.
2. **Long-horizon realized labels + OOD slab coverage (break the echo):** Label a stratified pool spanning A, B (especially B_dm for `--out-tb2=1`), C (fresh disjoint-seed crises — **never** include the held-out Dig Suite), and high-stack danger boards (`H = 12..20` with real topouts). Include both low-height clean anchors (`H = 0..6` + empty) and diverse probe-disjoint flat tall-slab/well boards (`H = 13..19`), because rollout-collected danger trajectories generate jagged spires but almost no flat 0-hole tall slabs (`clean_H18` OOD catch in EZ-6). Truncate deep enough that tail bootstrap weight is small (e.g., h = 80–120 pieces in NNB, or 100 lines in 30 Hz NB where γ^100 ≈ 0.080 gives 92% pure realized reward).
3. **Strong-walker safeguard (Imitation-Rank PPI, `gen975g` pattern):** Value-only regression on noisy playout returns works from weak walkers (level headroom ≫ ordering noise) but erodes strong walkers, flipping bias positive (+0.56 in `gen975b`). When warm-starting PPI from an already-strong walker, combine the long-horizon playout value loss with **scale-consistent walker imitation rank contrasts** (Boltzmann CE over sibling moves strictly within grounded or `allOut` sets, scored by the walker) — because Boltzmann CE is shift-invariant, value targets lift levels to realized returns while rank targets preserve sibling ordering.
4. **Mode fidelity (NB ≠ NNB, [completed_2026-12-08_playout_policy_iteration_plan.md](plans/completed_2026-12-08_playout_policy_iteration_plan.md) §4.1 S6):**
   - **NNB (`SRNNN002`, `nnb_playout_labeler` + `nnb_label_trainer`):** Piece-agnostic; supervising all 7 output slots to the board's playout return is validated.
   - **NB (`SRNNV001`, `nb_playout_labeler` + `nb_label_trainer`):** Strictly piece-conditioned (`V(b, curPiece)` spreads 1.0–1.5 Teq between `I` and `S/Z`). NB PPI labels and supervises exact `(board, curPiece)` slots individually (never average across pieces) and uses NB-faithful playouts.
5. **Re-solve on the audit-gated boundary:** Once the PPI student passes the Post-PPI Audit Gate, re-solve the TB (`--init` from the prior TB, `--boundary-nn` = PPI student, `--boundary-margin` = audit-sized m), verify Post-Solve Gates (Section 4) plus a post-solve Frontier Audit confirming A-stratum depression collapsed.

#### 3. Mixed Clean Distillation (Fringe Persistence) **[VALIDATED for both NB and NNB]**
- When cold-distilling a newly grounded TB prior to U2, plain TB-only distillation discards out-of-TB calibration through the TB bottleneck (and pinning fringe boards inside the TB wastes core slots for minimal gain — Dec 10 Phase 4).
- Instead, mix standard TB-distillation decisions (~85% gradient weight) with a **fixed stratified out-of-TB fringe pool** (~15% weight, Dig Suite excluded) labeled by the calibrated prior/PPI net's **plain reads** (never 2-ply max, which injects max-bias inflation). In Dec 10 Phase 5 (NNB, `nnb_label_trainer --tb=... --fringe-frac=0.15`), this preserved frontier skill at the clean stage alone (+27k runtime, +7.7pp dig recovery over a distill-only control).
- **NB Validation (Phase EZ-6, [completed_2026-12-13_tetris_20row_30hz_retrospective.md](plans/completed_2026-12-13_tetris_20row_30hz_retrospective.md) §8):** On 30 Hz Level 19 NB (`pl975_tb2_r6`), per-piece Imitation-Rank PPI collapsed B_dm bias 25× (−3.145 → −0.126), lifting the exact same 5M TB by **+0.577 Teq** (`8.258 → 8.835`) and **+55,042 ± 2,279** held-out `seed = 700,000` points (500g paired, z = +24.15, W/L = 433/67, +4.1 pp TRT, 500/500 goal), while Mixed Clean Distillation cut `valMAE` another −41% (`0.0701 → 0.0413`) and held 98.6% Dig Suite recovery (0.10% TopOut). Subsequent scaling to 8.77M strict-popularity states reached **1,398,439 ± 3,099** (89.5% TRT, +77.3k vs. pre-PPI `r6`, z = +25.52; standalone 402 KB NN 1,365.1k).
- **Sign-safety caveat:** Fringe rows inherit the labeler net's bias sign. Only label fringe rows with a net that **passed the Frontier Alignment Audit** (zero positive-bias flip — using the overvaluing `gen975b` collapsed `mixedp2` to 259k).

### Universal Out-of-TB Curriculum (U2) — Full 3-Round Pure-Bellman Teacher + Final Re-Solve
Starting from the converged `TB` and its clean baseline `NN_0` (same exact `(mode, level, γ)`), run all 8 steps end-to-end (never resuming midway from another regime). All training steps below use `--feature-version=3 --h1=256 --h2=64 --max-decisions=1000000 --val-decisions=15000 --val-weight=3.0 --child-val-weight=3.0 --rank-weight=1.5 --huber-delta=0.25 --out-of-tb-rank-source=bellman --out-of-tb-val-mod=12`:

| Step | Tool & Inputs | Exact Schedule / Settings | Purpose |
|---|---|---|---|
| **1. R1 Harvest (`T1`)** | `harvest_out_of_tb_teacher_20row` (`TB + NN_0`) | `12k` decisions, `seed = 60M`, `--tier2-ply3-k2=3`, `--out-margin=0.10` | Collects out-of-TB boards and labels exact 2–3 ply pure-Bellman values & moves. |
| **2. R1 Train (`NN_1`)** | **Cold** `train_nn_20row` (`--guide-nn=NN_0`, no `--init-nn`) | `40 ep`, `lr = 2e-3 → 1e-4`, `T1`, **`--out-of-tb-frac=0.30`** | Cold start wires hidden units cleanly into `v3` surface/hole/reach features; high `--out-of-tb-frac` builds strong out-of-TB skill. |
| **3. R2 Harvest (`T2`)** | `harvest_out_of_tb_teacher_20row` (`TB + NN_1`) | `12k` decisions, **disjoint `seed = 61M`** | Stronger `NN_1` leaves yield much more accurate out-of-TB teacher targets. |
| **4. R2 Train (`NN_2`)** | **Warm** `train_nn_20row` (`--init-nn=NN_1`, `--guide-nn=NN_1`) | `25 ep`, `lr = 8e-4 → 4e-5`, `T2`, **`--out-of-tb-frac=0.30`** | Deepens out-of-TB recovery/play on sharper R2 labels. |
| **5. R3 Harvest (`T3`)** | `harvest_out_of_tb_teacher_20row` (`TB + NN_2`) | **`16k`** decisions, **disjoint `seed = 62M`** | Largest, highest-accuracy final out-of-TB teacher dataset. |
| **6. R3 Train (`NN_3`)** | **Warm** `train_nn_20row` (`--init-nn=NN_2`, `--guide-nn=NN_2`) | `25 ep`, `lr = 6e-4 → 3e-5`, `T3`, **`--out-of-tb-frac=0.25`** | Peaks raw out-of-TB skill (`nn-only` and `2-ply` recovery). |
| **7. Calibration Polish (`NN_pol`)** | **Warm** `train_nn_20row` (`--init-nn=NN_3`, `--guide-nn=NN_3`) | `30–35 ep`, low `lr = 3.5e-4 → 1.5e-5`, `T3`, **`--out-of-tb-frac=0.05` (or `0.10`)** | Preserves out-of-TB skill while tightening clean/overall `valMAE` and `Messy p95` so one `NN` excels at both runtime play and solver boundary duties. |
| **8. Final Re-Solve & Matched Polish** | `solve_*` (`--init=TB`, `--boundary-nn=NN_pol`) → `train_nn_20row` (`NN_final`) | Solver `m = max(ceil(3*valMAE), ceil(Messy_p95))`; then `20 ep`, `lr = 3e-4 → 1.5e-5`, **`--out-of-tb-frac=0.10`** (`T3` if `|ΔE| <= 0.10`, else fresh `16k` harvest `seed = 63M` on `TB_final`) | Propagates the upgraded `v3` boundary back into the `TB` and aligns the final `NN` to `TB_final`. |

- After each training step (`2`, `4`, `6`, `7`, `8`), run `dig_benchmark_20row` on that regime's held-out 500-state Dig Suite (`seed = 50M`) and check `OOD` monotonicity.
- **State-Set Refresh Check:** After Step 8, evaluate paired full-game benchmarks (`seed = 30,000,000`). If in-TB hit rate drops below `94.5%`, refresh `.states.bin` via `generate_20row --merge-mode=compete` and re-run Step 8 once.
- *Two honest caveats carried forward:* (1) the Step-1 `--out-margin=0.10` teacher margin is a mild deficit mechanism (Principle 4) — tolerated in the validated stationary runs, but treat it as suspect if a stationary curriculum ever shows the endgame-style healing stall; (2) the 2–3-ply teacher depth is sufficient when recovery takes 1–2 moves; regimes where correct valuation requires longer multi-move digs (deep buried holes) hit a label-accuracy ceiling — see Sections 6.4.1 and 7.

---

## 4. Universal Health Gates (Mandatory on Every Run)

1. **Pre-Solve Gate (before any `solve_*` uses `--boundary-nn`):** **[VALIDATED]**
   - Exact same `(mode, level, γ)` as the solver — with the sole exception of the one-time Step B0 `PerPiece → PerLine` bridge (same `(mode,level)`, downward-only, §3), whose boundary is the converged PerPiece NNUE.
   - `E_bound − m <= E_target` (never pay more to exit the `TB` than to stay inside it). The B0 bridge boundary is subject to the same check; `α≤1.0` does not substitute for it (`gamma_transfer_guide.md` #9 `α=1.0` still failed at +11c).
   - `m >= max(3 × valMAE, Messy_p95)` and no extreme `Messy p99` tail spike (stationary solves; endgame solves follow Section 6.3 instead).
   - **Frontier Alignment Audit Gate (Section 3):** Before trusting a new or PPI-grounded boundary net (and before starting U2 on a freshly seeded TB), run the v2 Frontier Alignment Audit (A/B/C strata, Hybrid + NN-only oracles) to check Anchor Depression (`< 0.60` before U2), verify `|bias_B|` and `p95pos_B` stability (rejecting any positive-bias flip), and size solver margin `m = clamp(ceil(p95pos_B, 0.05), 0.15, 0.80)`.
   - Strictly monotonic `OOD` probes on alive-vs-dead board classes (with regime-appropriate dead-stack caps and inversion tolerance — see item 4 below).
2. **Post-Solve Gate (after every `solve_*`):** **[VALIDATED]**
   - `maxVBoard` has `holes == 0` and `maxV < theoreticalMax` (no spires). *(Endgame note: legitimate `holes = 4` overhang-uncover setups can be optimal on `L >= 224` well below `theoreticalMax`.)*
   - `Soft-MC` `z <= 3.5`.
   - `Soft-MC` `steps` has not collapsed compared to prior/expected in-TB length.
3. **Pre-Launch Autonomous / Cloud Gate ([AGENTS.md](../AGENTS.md)):** **[VALIDATED]**
   - Before launching any multi-step cloud or autonomous run, run **3 parallel independent read-only review subagents** covering (1) Logic & compliance with this strategy + [tablebase_hard_rules.md](tablebase_hard_rules.md), (2) Time & compute efficiency — including the DAG/FLOP audit — and (3) Script & command-line correctness.
4. **Gate Thresholds Are Regime-Dependent:** **[VALIDATED as a lesson]**
   - A gate failure means *"first check whether this threshold is meaningful in this regime"* before *"the model is broken."* The endgame v2 run required two mid-run threshold recalibrations that were both unmeasured defaults, not model failures (Part-A pooled p99 default vs. forced-death tails; dead-ReLU floor inversion tolerance at `L = terminalLines − 1`). New gates must ship with regime-calibrated defaults measured on a pilot, never guesses.

---

## 5. Sweeping & Bracketing `γ` **[VALIDATED]**

Never guess a single `γ` and jump straight into an expensive `15M` run — whether on a brand-new regime or when re-bracketing after a major boundary upgrade (e.g., guessing `0.980` when the true peak could be `0.978` or `0.982`).

- **Always bracket `γ` at `5M` first using the exact same Universal Strategy** (`~3×` faster per solve than `15M`, reusing the same `5M` `.states.bin` across candidates, with zero `0-frame` or `v2` proxies). Bracketing is PerLine→PerLine and **never** via B0 or α-bridging. After B0 converges one target `γ`, bracket alternatives at 5M with fresh same-regime U1 (`V_out=0` PerPiece history does not transfer across PerLine `γ` candidates).
- **Test a 3-point bracket** spanning the plausible range (e.g., `0.975 / 0.980 / 0.985`) on paired `1,000g–2,000g` validation (`seed = 30,000,000`). If the peak lands on an endpoint, extend one step; if two adjacent points are far apart in Tetris rate/survival, bisect between them (e.g., `0.978` or `0.982`) while still at `5M`.
- **Promote only the proven winner to `15M`:** Because `15M` has slightly higher TB hit rate than `5M` (`~95–97%` vs. `~92–94%`), `15M` experiences slightly less boundary margin drag and plays marginally more aggressively — break close ties at `5M` slightly toward the higher (safer) `γ` when scaling to `15M`.

*(This section is pilot-first scaling applied to `γ`; Principle 5 generalizes it to whole pipelines.)*

---

## 6. Finite-Horizon Endgame Solves (`solve_fh_20row`) — **Under Revision After the F7 Investigation**

> **Status:** Revision 1 prescribed a cold `V_out = 0` climb (§6.1) with warm-fine-tuned LCB pessimism (§6.2). The endgame v2 run followed that prescription exactly and produced: the Cause-1 value warp (open tall wells and 1-hole boards crushed to 4–25% of empty-board value at Round 1 and frozen halfway out by repeated pessimism), warp-healing rates of only ~1.3–2× per round that had not reached the *previous* run's final values after two full teacher rounds, a 426-minute solve against a 68-minute estimate (boundary-eval cost unpriced), and an interim best score still trailing the previous champion — at which point Phases E7–E9 were **discontinued**. Full record: [completed_2026-12-07_endgame_tb_investigation_plan.md](plans/completed_2026-12-07_endgame_tb_investigation_plan.md) Sections 9.4–9.6. This section is now an honest account of what is validated, what is disproven, and what is proposed — not a pipeline prescription.

### 6.1 What Remains Validated for Finite-Horizon Work

| Component | Tier | Evidence |
|---|---|---|
| Single-pass popcount-descending `solve_fh_20row` + `SRTBS001` + self-consistent `lc = 0` secant refinement | **[VALIDATED]** | Every Gen 1–6 solve passed spire/Soft-MC gates; the solver itself was never the failure |
| `SRFHGR01` frozen stationary boundary for windows where out-of-TB share is modest (`L = 210..229`) | **[VALIDATED]** | The old champion: `134,232 ± 861` paired (1,897g, +2.88σ) and 1,147,246 full-game, from 45.8-minute solves |
| On-policy FH state generation + stationary prefix warm-up | **[VALIDATED]** | Gen 4 state quality (3.9× tall-board coverage vs. stationary 5M) |
| `SRNNF002` constant-point targets (1.0 = 36,000 pts, zero `E(L)` scaling, constant-point margins) | **[VALIDATED mechanics / UNVALIDATED end-to-end]** | Kills Cause 3's loss-scaling and the proportional-margin trap by construction; all gates passed; end-to-end score superiority never demonstrated (run discontinued mid-climb) |
| 2D-stratified Tier-4 frontier teacher quotas + strict board-disjoint holdout | **[VALIDATED as a data mechanism]** | Balanced decade/tier coverage (vs. 17.3% starvation before); boundary-net top1 60.2% → 65.5% round-over-round |
| Exact per-slice `--boundary-bands=0` | **[VALIDATED correctness]** | Eliminates band-seam artifacts (the 13-line `217 → 218` jump); **but its cost must be budgeted first** — see 6.5 |

### 6.2 What Is Disproven for Finite-Horizon Work

| Disproven Prescription | Evidence |
|---|---|
| **Cold `V_out = 0` Round 1 for an FH climb** | Cause 1: exit-probability deficit crushes high-variance boards (wells/holes to 4–25% of empty) and the warp persists; canonical-board ratios still below the prior run's final values after two full teacher rounds |
| **Asymmetric LCB pessimism re-applied on every climb round** | Cause 1 primary: quantile loss = variance-proportional deficit; multi-exit fixed point amplifies it ~2.45× at `γ = 1.0` (matching the 9,180-pt `E(200)` gap) |
| **Flat or deficit margins anywhere inside the climb loop** | Margined values persist into the `TB` → next `NN`; proportionally brutal on near-zero boards (Principle 4) |
| **2-ply-only teacher labels for deep dig regimes** | A 4–6-piece buried-hole dig is unreachable in 2 plies; buried-hole classes healed only ~1.3×/round vs. ~1.6–2×/round for shallow classes |
| **Unpriced boundary-eval costs** | Measured sweep ladder 48 → 185 → 850 s/slice across generations; 426m vs. 68m estimate (+526%); forced skipping a climb round ([time_estimation.md](time_estimation.md) Rule 5) |
| **"Run it boringly end-to-end" without pilot measurement** | The meta-lesson: 11.6 hours spent discovering what a 5M pilot would have measured for ~1.5 |

### 6.3 Pessimism Rules for Finite-Horizon Solves (Replacing Revision 1 §6.2)

- **During any climb: zero deficit.** Solver margin `m = 0` with an unbiased boundary (symmetric net, or ensemble-min where its cost is budgeted); teacher margins `0`; spire risk is managed by the unbiased boundary plus gates (Section 4), not by subtracting value.
- **The Proportional Boundary-Margin Trap remains real** — a baked-in 2.86% proportional margin cost −3.9k points once a window started at `L <= 210` — but Revision 1's remedy (swap margin for LCB) traded it for Cause 1. The current direction: *no deficit during the climb*; handle tail risk with unbiased mechanisms and gates.
- **After training completes, runtime margins are a free post-training tweak** — they never feed back into training. Tune `--out-margin-fh` by paired sweep, and with constant-point units span a full order of magnitude in the grid: the previous champion's optimum was a ~20,600-point normalized margin at `L = 210`, so do not assume small constants are optimal. Switch-line (`--fh-min-line`) is likewise a post-training paired-shootout decision, not a strategy input.

### 6.4 Open Directions — **[PROPOSED, UNVALIDATED]** (each with its upgrade experiment)

1. **Playout-based deep teacher oracle / PPI boundary grounding.** Exact 1–2-ply Bellman labels where the continuation stays in-TB; beyond the frontier, truncated greedy rollouts in the legacy StackRabbit style (current policy, TB hits where possible, ~10–20 lines, bootstrap at the cutoff), optionally 3–5-ply beam backups on frontier strata only — or full PPI value grounding (validated for stationary NNB in Section 3 and [completed_2026-12-10_nnb_l18_grounded_loop_retrospective.md](plans/completed_2026-12-10_nnb_l18_grounded_loop_retrospective.md); still **[PROPOSED]** for FH). *Why:* removes the 2-ply label ceiling that keeps deep digs misvalued, and playout outcome distributions yield **honest aleatoric quantiles for free** (mean = value; low quantile = true game-variance pessimism with zero epistemic tax) — a principled replacement should pessimism ever be needed. *Upgrade experiment:* on a fixed 16k decision set, compare label accuracy vs. deep ground truth (e.g., 8-ply exhaustive on a small subset) for 2-ply vs. playout labels; then one 5M FH climb round measuring canonical-board healing rate against the measured 1.3–2×/round baseline.
2. **Safe warm-start from a quality-gated prior.** *Mechanism clarification (corrects the original phrasing of this proposal):* in finite-horizon single-pass backward induction there are no outer iterations, so `--init` is a no-op and the **boundary is the only lever** — "warm-starting the climb from a prior TB" therefore means *shaping the boundary* (seeding it from a prior TB's distilled net or values), which is structurally the same pattern as the γ-transfer bridges in [gamma_transfer_guide.md](gamma_transfer_guide.md) — including the hazards. The guide's conclusion carries over unchanged: bridging is never a *quality* improvement over climbing from below; its only benefit is compute (starting near the top of the climb instead of from `V_out = 0`), which is exactly the motivation when rounds are expensive (Section 6.5). Its safety spec is inherited from the ledger's two explaining conditions (guide §2.3): a prior-seeded boundary is legitimate only as **scaffolding** — either the seeded payout sits within ~1–2 single-burn costs of the new fixed point (`|Δ| ≲ 1–2c`), **or** matched rounds from a net distilled on the new TB follow before anything is benchmarked — and every production artifact must end on a matched re-solve. Like the γ guide's §6 tool, prior-seeded boundaries **require explicit human approval** and are never agent-initiated. Protocol sketch (unvalidated): run full prior-quality gates first (canonical reference boards, OOD, ceiling, per-slice scale verification); clip/bridge the seed where the prior violates gates; first re-solve at `m = 0` with an unbiased boundary; per-round `.done` stamps with rollback; paired Soft-MC/canonical checkpoints each round. *Caution:* warm-starts have historically caused divergence, spiraling, and (sometimes) large wins — see [gamma_transfer_guide.md](gamma_transfer_guide.md); the constant-point `SRNNF002` format removes the `E(L)` rescaling hazard that made cross-`γ` transfers fragile, which is reason for optimism but not proof. *Upgrade experiment:* 5M prior-seeded scaffolding + matched rounds vs. pure from-below climb, same total round count, compare healing-to-target and cost. *Note the coupling:* a seeded boundary only pays off if the following rounds heal faster than the measured 1.3–2×/round baseline — a teacher-quality property (6.4.1), which is why the γ guide's top mitigation for from-below lag (targeted pessimism, guide §4.3.1) converges with Principle 4 and playout-derived aleatoric quantiles.
3. **Solve at the end, not every round.** If labels come from a deep oracle (item 1), `NN` quality depends mostly on the teacher rather than `TB` freshness — so iterate *cheap* teacher+`NN` rounds against a frozen (warm-started) `TB`, and run exactly one full solve when val-teacher metrics plateau (optionally one verify solve). Converts `N × solve` into `1–2 × solve`. *Upgrade experiment:* 5M A/B against the per-round-solve climb.
4. **Multi-resolution climb.** Intermediate rounds at `5M` (cheap, fast iteration), final lock at `15M`. *Tier:* **[VALIDATED in practice]** by Gen 4's pilots; **[PROPOSED as a formal rule]**.
5. **Advantage / Survival decomposition** (`V = p_surv · E[V(0,L)] + ΔV`) to kill multiplicative error scaling at the boundary. Long-standing future-work item (retro §14); unchanged in its goal, though note `SRNNF002`'s constant-point targets already remove the `1/E(L)` loss-scaling and proportional-margin halves of the problem — the remaining benefit is separating survival probability (bimodal risk) from local board advantage for calibration on clean boards.

### 6.5 Mandatory Boundary-Evaluation Cost Budget

Before any finite-horizon solve: count the unique boundary evaluations the sweep will perform — `Σ over sweep passes of (unique out-of-TB cells × horizons touched × ensemble members)` — multiply by the *measured* per-eval cost, and quote the total per [time_estimation.md](time_estimation.md) Rule 5. The measured historical ladder for 15M boards: **48 s/slice** (frozen boundary, zero sweep NN work) → **185 s/slice** (boundary-agnostic graph, M = 1, banded horizons) → **850 s/slice** (M = 3 × exact per-slice horizons). If a pipeline needs many climb rounds, this budget — not preference — decides the loop structure (see 6.4.3), and a pipeline whose per-round cost × required rounds exceeds the compute envelope must be restructured, not funded.

---

## 7. Known Open Problems (Honest List)

1. **No from-scratch finite-horizon pipeline has yet beaten the one-shot frozen-boundary approach end-to-end.** The old champion (one-pass solve + clean distillation, 45.8m solves) still leads on score-per-compute; the from-scratch same-regime climb is validated as *diagnosis* (Section 6.2) but has no validated *replacement pipeline*.
2. **Finite-horizon for `NNB` is unattempted** and should not start until the Section 6.4 experiments pick a winning loop structure.
3. **Teacher depth-vs-cost curve is unmeasured** (2-ply vs. 3-ply vs. playout labels; the deep-oracle experiment in 6.4.1 would fix this).
4. **Warm-start safety in finite-horizon climbs is unvalidated** (protocol sketch in 6.4.2; a full gamma-transfer-style deep-dive document should be written only if that route is pursued).
5. **Gate thresholds still need regime-calibrated defaults** (Section 4 item 4).
6. **Every PROPOSED item in Section 6.4 is a hypothesis.** This document should not regain unearned confidence: promote items only after their upgrade experiments pass, and add new DISPROVEN entries whenever evidence contradicts anything above.
