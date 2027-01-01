# Neural Network Hard Rules & Experiment Protocol

**Audience:** Agents and humans designing, launching, auditing, or interpreting pure neural-network runs under `experimental/tabula_rasa_pilot/`.
**Mandatory gate ([AGENTS.md](../AGENTS.md)):** Re-read the Core Rules below before proposing or launching any run > 5 minutes — never verify from memory — and pass the **Science Reviewer** gate. *(Historical postmortems live in [mistakes_and_learnings.md](mistakes_and_learnings.md); see [shared_glossary.md](shared_glossary.md), [nn_universal_strategy.md](nn_universal_strategy.md), and [time_estimation.md](time_estimation.md).)*

---

## Core Rules (Scannable Checklist)

### 1. Experiment Design (Anti-Model-Soup)
- **1-Variable Diff Budget:** Inherit from a versioned golden recipe or named `control_run` (no hand-typed 30-flag launches), print a mechanical `config.json` diff before launch, and change **1 experimental variable** per run. Hardware/memory scaling changes require a parity control run first (or explicit user sign-off).
- **Freeze Partners:** Never swap two coupled models (primary net + auxiliary net or killscreen seam) in the same eval or promotion.
- **Gate Before Stack:** Never launch Stage N + 1 or train a dependent model on Stage N until Stage N clears Tier 0 + Tier 1/2 against the Champion.
- **No Patch Continuations:** Never bolt ad-hoc rescue runs onto a flawed checkpoint — discard it, fix the recipe, and re-run from the last clean Champion.
- **Promote or Revert:** Advance a golden recipe only after a single-variable A/B clears Tier 2 and Tier 0. Otherwise **revert the override immediately**.
- **Pre-Register & Fast Lab First:** Publish the 5-line Hypothesis Card (Appendix C) before any run > 5 minutes. Validate general algorithmic/loss ideas in a 10–20 minute proxy regime before heavy production runs.
- **Final Checkpoint Only & No Self-Waivers:** Evaluate and promote `latest.pt` EMA only (never cherry-pick mid-run snapshots). Never waive a rule, tripped gate, or **Science Reviewer HIGH / HOLD** without explicit user approval.

### 2. Evaluation & Statistical Power
- **Locked Tiered Harness:** Fix seeds, game counts, partners, and one canonical Scoreboard Table per project (details in Appendix A):
  - **Tier 0 (< 30s, every run):** Held-out validation (ranking + height-bucketed burn/ΔH), exhaustive dead-anchor audit, horizon monotonicity, OOD probes.
  - **Tier 1A (300g paired 1-ply, ~2–3 min):** Efficacy screen for 1-ply regimes; **collapse alarm only (`z ≤ −3.0`)** for 2-ply/RT regimes — never reject a 2-ply model for flat 1-ply.
  - **Tier 1B (fast exact-depth screen, ~15–25 min):** Never use pruned 1-ply to screen next-box or RT models. Use **uniform-start paired CRN micro-episodes** at exact production depth with `Δ_VA` / `Δ_VB` sign agreement.
  - **Tier 2 (full-game canonical depth, contiguous `S_dev`):** Official promotion gate with zero terminal value adjudication.
- **3-Zone Sequential Rule (`N1 → N_max`):** Pre-declare `N1` and `N_max` on one contiguous seed stream `S_dev`.
  - **At `N1`:** `z < +0.5` → reject & revert *(or `< 0.0` if pre-registered for a high-conviction structural change)*; `+0.5 ≤ z < +2.5` → **extend** to `N_max` on the same seed stream; `z ≥ +2.5` (+ Tier 0) → early promote.
  - **At `N_max` (pooled):** `z ≥ +2.0` (+ Tier 0) → promote; `+1.0 ≤ z < +2.0` → gray zone (ask user to extend or park); `z < +1.0` → reject & revert.
- **Periodic Fresh-Seed Re-Certification:** Every ~10–15 evaluated candidates (or ~5 consecutive failed challenges, or at the start of a new major phase), re-test Champion on fresh `S_fresh`, replace its headline number, and rotate `S_dev ← S_fresh`. Keep vault seed 700,000 untouched until ship confirmation.

### 3. Diagnosis, Evidence & Science Reviewer
- **Ground Truth Before Fixing:** Run a < 2-minute MC rollout or frozen-eval replay autopsy before coding a fix for an observed symptom.
- **Mechanical Diff & Disk-Verified Citations:** On any regression, run a mechanical `config.json` diff first and list all differing fields. Never cite a prior run as proof for a knob without verifying on disk it was a single-variable A/B (otherwise label it *"confounded — not usable as evidence"*).
- **Mandatory Science Reviewer (`research` subagent):** Launch independently **pre-launch** (any run > 5 min or multi-stage plan) and **post-experiment** (before promoting a recipe, declaring a learning, or following up a regression). Pass raw disk paths (no pre-baked summaries); any **HIGH / HOLD** blocks until redesigned and signed off by a **fresh** Science Reviewer (Appendix B).

---

## Appendix A: Tiered Evaluation Details

- **Tier 0 — Fast Diagnostic Gate (< 30 seconds, mandatory after every run):**
  - Fixed held-out validation `.npz`: sibling MAE, top-1 agreement, mean regret, plus height-bucketed burn rate and mean ΔH.
  - Exhaustive dead-board anchor audit across **all** dead anchors (not just a small validation subset) to catch narrow optimism tails.
  - Full-horizon empty-board monotonicity and domain-calibrated canonical/stress OOD probes.
- **Tier 1A — Catastrophic-Collapse 1-Ply Sanity Check (300 paired games, locked seed, frozen partner):**
  - Replaces noisy 100-game rotating-seed 1-ply evals.
  - In 2-ply-only or reaction-time regimes (where 1-ply cannot exploit the revealed next piece), Tier 1A is strictly a collapse alarm (`z ≤ −3.0` halts for diagnosis) and full mechanism diagnostic — never an efficacy rejection gate.
- **Tier 1B — Exact-Depth Uniform-Start Paired CRN Micro-Episodes (for expensive search regimes):**
  - *Why no 1-ply pruning on NB/RT:* Pruning ply-1 asymmetrically rewards 1-ply-clean boards and suppresses temporary setups, overhangs, and tucks.
  - *Protocol:* Run 300–500 paired Common Random Numbers (CRN) episodes of fixed length (for example, 60–100 pieces, ~6–10× faster per episode than full games) at **exact production search depth/width**.
  - *Unbiased start bank:* Draw starting boards **uniformly across the entire game horizon** from a fixed neutral bank of real production-search games (never late-game-only, which biases toward greedy play).
  - *Symmetrized terminal adjudication:* Score top-outs as 0 and cap hits via the seam payout; score surviving final boards with the **50/50 blend** `0.5 × (V_A + V_B)` **while reporting `Δ_VA` (graded by Champion) and `Δ_VB` (graded by Candidate) separately**. Require `Δ_VA` and `Δ_VB` to agree in sign for a clean screen — disagreement flags OOD optimism or value-scale mismatch and defers to full-game Tier 2.
- **Tier 2 — Sequential Power & `S_dev` Rotation:**
  - *Why 3-zone sequential:* Under high per-game paired variance, moderate real gains often sit at `+0.8σ` to `+1.5σ` at `N1 = 100`. The `+0.5σ` futility gate stops ~69% of true nulls early while preserving real winners for `N_max`, keeping overall one-sided false-positive rate ≈ 2.1% at pooled `z ≥ +2.0` (provided `N1`, `N_max`, and the contiguous seed stream `S_dev + N1 .. S_dev + N_max − 1` are pre-declared).
  - *Why rotate `S_dev`:* Repeated selection on one fixed seed creates winner's-curse inflation, causing future runs to chase a phantom Champion score. Rotating `S_dev ← S_fresh` and re-anchoring the Champion on fresh seeds prevents long-term dev-seed overfitting.
- **Full Mechanism Telemetry (every Tier 1/2 eval):** Always log unconditional paired full-proxy mean ± SE, median, W/L, raw score, Tetris Rate (TRT), relevant controller-state metrics (for example, low-DAS rate), and pre-sellout survival milestones (for example, `surv130`, `surv220`, `surv229`) alongside cap survival.

---

## Appendix B: Science Reviewer Charter & Prompt Hygiene

### Mandatory **HIGH / HOLD** Triggers
The Science Reviewer **must** issue **HIGH / HOLD** (blocking launch or verdict promotion — never offering an agent-selectable waiver) if any of the following fails:
1. **Multi-knob confound:** Mechanical diff against the declared `control_run`'s `config.json` on disk shows > 1 experimental variable changed (or an unisolated hardware/partner swap) without explicit user approval.
2. **Unverified chaining / patch soup:** Initializes from or trains a dependent model on a checkpoint that has not passed Tier 0 + Tier 1/2 vs. Champion, or bolts a patch continuation onto a flawed checkpoint.
3. **Recipe drift / un-reverted overrides:** Hand-assembled flags with drifting defaults vs. the golden recipe, or an unproven override carried forward from a prior losing/inconclusive run.
4. **Defective Hypothesis Card / Eval Harness:** Missing Hypothesis Card, rotating seeds within a batch, overdue fresh-seed Champion re-certification, pruned 1-ply screening on NB/RT, swapped partner model, underpowered screening (for example, 100-game 1-ply), missing Tier 0 audit, promoting on unextended `z < +2.0`, or extending onto cherry-picked fresh seeds instead of contiguous `N1 → N_max`.
5. **Unverified premise or confounded citation:** Cited prior run, metric, or observed defect does not hold up on disk (missing ground-truth verification, or citing a multi-knob run as proof for one knob).
6. **Heavy-regime misuse:** Launching a multi-hour heavy-regime run to test an unvalidated general RL/loss idea that should be isolated in a 10–20 minute proxy first (**MEDIUM** if genuinely regime-specific and justified; **HIGH / HOLD** if an unvalidated general idea).

### Prompt Hygiene & Lifecycle
- **Anti-poisoning:** Never pass persuasive summaries or unverified prior claims as settled "Context". Pass exact disk paths to: (a) `docs/nn_hard_rules.md`, (b) control run `config.json` + eval summary JSON, (c) proposed command/recipe + Hypothesis Card, and (d) every cited prior run's `config.json` + summary JSON.
- **Verify from scratch:** Instruct the reviewer to compute the config diff and audit compliance on disk from scratch, and never run recursive `grep`/`find` over `experimental/das_tablebase/data/`.
- **Fresh re-review & cleanup:** After any **HIGH / HOLD** redesign, audit with a **fresh** independent Science Reviewer. Record sign-off in the plan doc checklist and terminate completed one-shot `research` subagents via `manage_subagents`.

---

## Appendix C: Pre-Registered Hypothesis Card Template

Copy into the plan doc (and pre-launch prompt) before any run > 5 minutes:

```markdown
### Hypothesis Card — <Run Name>
1. **Control run / Golden recipe:** `<exact path to control run or recipe JSON>`
2. **Exact diff (1 variable):** `<param>: <old_value> -> <new_value>` *(Partner frozen: `<partner model / seam>`)*
3. **Hypothesis & expected signal:** Changing `<param>` will improve `<target metric>` by ≥ `<Δ>` without degrading `<Tier 0 guardrails>`.
4. **Promotion / extend / discard rule:** Tier 0 + Tier 1A (300g paired 1-ply, seed `<S1>`, collapse alarm `z ≤ -3.0`) [+ Tier 1B uniform-start CRN micro-episodes if heavy regime, `Δ_VA`/`Δ_VB` sign agreement], then Tier 2 (full-game `<depth>`, contiguous `<S_dev>`, `N1 = <100>` → `N_max = <250/300>`): reject `< +0.5σ` at `N1`, extend `+0.5σ..+2.5σ`, early-promote `≥ +2.5σ` (+ Tier 0); at `N_max`, promote `≥ +2.0σ` (+ Tier 0), escalate `+1.0σ..+2.0σ`, revert `< +1.0σ`.
5. **Abort / kill criteria:** Halt early if `<NaN / OOD collapse / dead p95 > X / throughput anomaly>`.
```
