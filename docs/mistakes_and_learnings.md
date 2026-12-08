# Mistakes & Learnings Index

A scannable catalogue of the training-run failures, bugs, and measurement traps we have already paid for — and the rule each one bought. The full stories live in the linked sources (plan doc, retrospectives, postmortems, guides); this document is the **index**: one row per incident, what happened, what it taught, and where to read more.

**How to use:**
- *For humans:* scan a section before revisiting a decision that touches it; the "Learning" column is the durable takeaway.
- *For agents:* check this index before proposing any mechanism that touches boundaries, warm-starts, training data, gates, or cloud costs — most proposed ideas here have already been tried and paid for. When a new incident occurs, **add a row** (and link the postmortem or investigation section where the full story is recorded).

---

## 1. Boundary & Transfer Failures (Warm-Starts, Cross-γ, Guides)

| Incident | What happened | Learning (rule it bought) | Source |
|---|---|---|---|
| **`l18_975_r1/r2`** — L19 net reused as L18 boundary, unscaled | Exits paid ~3.5 single-burns *less* than staying in-TB → solver burned and holed at low heights to stay inside; the cliff was baked into the **final artifact** (4.4× more burns, −22k) while **every gate passed** | Boundary cliffs (`Δ < 0`) are chronic and gate-invisible — only paired benchmarks and burn histograms reveal them; a mismatched boundary must never reach the final artifact | [γ guide #6](gamma_transfer_guide.md) |
| **`of_15m_g980` Run 1** (Step 5.3e) — unscaled higher-γ net as lower-γ boundary | Exits paid ~11 burns *more* than staying → games raced into messy exits (`steps` 533.6 → 31.8), `E` inflated above the source — and **Soft-MC `z = 0.15` still passed** | `Δ > 0` is acute: the Bellman `max` cashes out NN positive tails on messy boards. Two-sided ceiling `E_bound − m ≤ E_target`; **`--init` is a starting guess (safe), `--boundary-nn` is a frozen terminal payout (dangerous)** — never conflate them | [postmortem RC1](postmortem_step_5_3e_g980.md), [γ guide #9](gamma_transfer_guide.md) |
| **`bp5m_pl_lift`** (α = 1.40 "lift") | Deliberate multiplicative boost to cancel margin drag → `Δ ≈ +21c`, `steps` collapsed 3.2×, −7.8k | Never lift a boundary with `α > 1`; fix margin drag by shrinking the margin (targeted pessimism), not by boosting payouts | [γ guide #13](gamma_transfer_guide.md) |
| **`perline985_r1`** | Worst point of a γ sweep (−28k) was blamed on γ — but the run was single-round with a boundary far below target and high MAE | Don't attribute outcomes to a knob when boundary mismatch and unmatched rounds confound it | [γ guide #3](gamma_transfer_guide.md) |
| **`pl96_v3r2`** (γ sweep point) | TRT fell 2.2% where the γ slope predicts ~0.8% — pass-1 boundary sat ~6c below target | Bracketing requires identical net recipes and convergence tolerance per point, or you are comparing boundary quality, not γ | [γ guide #18](gamma_transfer_guide.md) |
| **Shape error (theory, confirmed by ledger)** | Even an *exactly* scaled α misprices boards by ≈ `k·\|Δγ\|·E` on k-line cleanup boards — landing on precisely the messy/dig boards most likely to exit | Bridges are only safe for small γ steps; **the ledger's two conditions**: `\|Δ\| ≲ 1–2c` *or* matched rounds follow; production artifacts always end on a matched re-solve | [γ guide §2–3](gamma_transfer_guide.md) |
| **The warm-starts that worked** (`l18_0f_r1` 0.78× bridge; γ = 0.98 from `r5`) | Worked because the source happened to sit near the target scale **and** matched unscaled rounds followed — the scaled boundary was scaffolding only | Warm-starts can be a large *compute* win (curing the `V(0)`-coupling creep), but bridging is never a *quality* improvement over climbing from below — and requires human approval | [γ guide #7, §4–5](gamma_transfer_guide.md) |
| **Unscaled higher-value `--guide-nn`** | Starved `parentInTb` from 84% → 12.6% while distilling a downward-bridged TB; a latent recurrence was caught in Step 5.3e Stage 2A | Guide nets must be scale-matched to the TB being distilled — or omitted | [plan §0](tetris_20row_tablebase_plan.md), [postmortem RC4](postmortem_step_5_3e_g980.md) |

## 2. Training-Data & Sampling Pitfalls

| Incident | What happened | Learning (rule it bought) | Source |
|---|---|---|---|
| **High-stack blind spot** (Discovery 1) | Clean rollouts contained **0.00%** of `H ≥ 12` boards, and pure-terminal topouts were discarded by the ranking-signal filter → the NN predicted **+3.19 on a nearly dead stack** (−123.8k NN-only) | Training data must contain the states whose values matter: danger-zone rollouts + `hasRankingSignal` (a topout has value signal even with no ranking signal) | [retro §7 Disc. 1](tetris_20row_tablebase_retrospective.md) |
| **`!fitsKey` reward-hacking sink** (Discovery 2) | ≥ 10-hole boards can never enter the TB, so NN overestimations there became an **uncorrectable** exploit: `maxV` migrated onto 7-hole garbage, one board's value exploding 6.3 → 10.4 across rounds | Gate boundary continuation on `fitsKey`; any state class the TB can never absorb must be hard-clamped to 0 | [retro §7 Disc. 2](tetris_20row_tablebase_retrospective.md) |
| **`perline_c2/c3` state shrink** | Omitting `--merge` shrank the set 5M → 1.38M → 1.50M, evicting the H = 10 recovery boards | State-set evolution needs explicit modes: `--merge-mode=compete` (same cap) / `pin` (growing) on every round ≥ 2 | [retro §7](tetris_20row_tablebase_retrospective.md), [plan §0](tetris_20row_tablebase_plan.md) |
| **`l18_0f_r2` pin freeze** | `pin` at prior == max-boards froze 100% of slots and discarded every new board (`warmMatched = 5M`) | The modes have preconditions — watch `warmMatched` / `sibFill` counters, not just board counts | [plan §0](tetris_20row_tablebase_plan.md) |
| **eg200 teacher wreck bias** | Random-exploration games died into 7-hole wrecks inside 200–208 and terminated at a global 8-capture cap → 23% of the teacher dataset was unusable wreckage; lines 210–219 got 17.3% | Harvest quotas must be 2D (line-decade × tier) with per-band caps; exploration must be staged and mild, never continuous uniform spam | [endgame inv. Cause 2](endgame_tb_investigation.md) |
| **`!anyPly1InTb` capture dead zone** | The teacher skipped exactly the 1-step frontier boards the solver boundary scores (clean tall wells where a burn re-enters the TB) | Capture rules must cover the boundary's actual operating set (Tier-4 Direct Frontier) | [endgame inv. Cause 2](endgame_tb_investigation.md) |
| **`--endgame-start=215` + `--midgame-stride=4`** | Silently skipped **75% of clean in-TB training steps on lines 200–214** — across multiple runs — until discovered by audit | Flag defaults interact; verify *sampling coverage per slice*, not just dataset size | [endgame inv. §7.1](endgame_tb_investigation.md) |
| **Sibling-eviction bug** (`eg_5m_r1`) | Unvisited 1-ply siblings outscored real visited boards (a `max(1, visits)` clamp gave them a 3.0× priority) and evicted clean boards from the 5M cap | Priority tiers must strictly separate visited vs. unvisited boards; track `sibFill` | [retro §11](tetris_20row_tablebase_retrospective.md) |
| **SRNNF001 v1 44× gradient bug** | Normalizing targets by `1/S` shrank Huber gradients `1/S` while ranking gradients grew `S` → **S² ≈ 44×** imbalance → −38.7k; `--midgame-stride` also dropped 75% of danger steps | When targets are rescaled, Huber weights must scale `S²`; derive loss balance in backprop terms, never from flag values (recurred as the `6.0` vs `10.5` val-weight error in the endgame run) | [retro §11](tetris_20row_tablebase_retrospective.md) |
| **Step 5.3e Run 2 legacy loss + blind margin** | Cold `vw=1, rw=4, 30-ep` net with `Messy p99 = +1.59` against `m = 3×valMAE = 0.39` → spire (`maxV = 9.438`) | One standardized architecture/loss everywhere; margins must cover `max(3×valMAE, Messy_p95)` and tail gates must be explicit | [postmortem RC2/RC3](postmortem_step_5_3e_g980.md) |
| **OOD-failing net inheritance** | Zero-padded `v2 → v3` inertia; `eg200` `R1_NN → R2_NN` inherited `clean_H16 = 0.1598 > clean_H14 = 0.0971` and failed OOD | Cold-start by default; **never pass an OOD-failing net as `--init-nn` or `--guide-nn`** | [plan §0](tetris_20row_tablebase_plan.md) |
| **`eg200_15m_r2` stale inheritance** | 98.24% of boards pre-dated the curriculum; no refresh after gameplay jumped +23k → boundary queries shifted onto under-covered tall/dig states | Refresh state sets when the policy materially changes; watch hit rate **by board class**, not just overall | [endgame inv. §9.6](endgame_tb_investigation.md) |

## 3. Measurement & Gate Traps

| Incident | What happened | Learning (rule it bought) | Source |
|---|---|---|---|
| **Soft-MC blind spot** | Run 1 passed `z = 0.15` while the solver was cashing out early (`steps` collapsed 17×) — Soft-MC verifies *self-consistency*, not boundary honesty | Gate on `steps` alongside `z`; enforce two-sided boundary ceilings | [postmortem RC1](postmortem_step_5_3e_g980.md) |
| **Conditional `scoreAt220` deception** | A +1,260 "gain" was survivorship bias (4 fewer survivors) plus line-crossing snapshot phase (Tetrises crossing 219 → 223 book points into the wrong bucket) | Judge on **unconditional paired** scores + low-variance mechanism metrics (`reach220`, `surv220→230`, `hit220-229`, TRT) — never conditional milestone averages alone | [retro §11](tetris_20row_tablebase_retrospective.md) |
| **Empty-start luck masking** | Sandbox (empty-start) arms looked good on mean via +18 empty-start survivals that vanished in real games (median −7k) | Sandbox results need real-game confirmation; a mean/median divergence is a red flag | [retro §11](tetris_20row_tablebase_retrospective.md) |
| **Gate thresholds guessed, recalibrated mid-run twice** (endgame v2) | Part-A pooled p99 default (12k) fired on forced-death tails at 23k; the dead-floor OOD inversion tolerance fired on a 0.0092-unit dead-ReLU artifact at L = 229 | Gate thresholds are **regime-dependent**: calibrate defaults on a pilot; a failed gate means *"is this threshold meaningful in this regime?"* before *"is the model broken?"* | [endgame inv. §9.5](endgame_tb_investigation.md) |
| **Physically unreachable OOD probe boards** | The canonical H = 12/14/16 shelves cannot be reached by an `I` piece within input-speed limits → their true value is 0 and strict monotonicity on them is meaningless | Probe boards must be reachable and meaningful in the exact physics being tested (alive-vs-dead monotonicity + dead-stack caps) | [endgame inv. §9.3](endgame_tb_investigation.md) |

## 4. Compute-Cost & Process Failures

| Incident | What happened | Learning (rule it bought) | Source |
|---|---|---|---|
| **Step 5.3e "fast v2 pass-1" premise** | The throwaway v2 boundary was assumed 2.5–3× faster; measurement showed ~18% saving (80% of solve time is move-gen/lookups, not NN) — while causing a spire **and** an extra 2.5h pass-2 | Premise-check speed claims by measuring the actual phase breakdown before trading quality for them | [postmortem RC3](postmortem_step_5_3e_g980.md) |
| **Endgame v2 +526% solve-time miss** | 68m estimated vs. 426m measured (11.5× boundary-pass expansion stacked on a guessed 65–70% cache hit rate that measured 9.5%) | **Rule 5**: FLOP-count and time a ~30s batch slice before quoting any multi-hour job; boundary-eval cost is a first-class budget item | [time_estimation.md](time_estimation.md), [endgame inv. §9.2.1](endgame_tb_investigation.md) |
| **No pilot before full-scale** (endgame v2) | 11.6 hours of cloud pipeline to learn a healing rate (~1.3–2×/round) and cost a 5M pilot would have measured for ~10% of that | **Pilot-first scaling**: run every new/modified pipeline end-to-end at 5M and measure per-round healing rate + per-stage cost before 15M/cloud | [universal strategy Principle 5](universal_tb_training_strategy.md) |
| **Step 5.3e governance gaps** | The reviewer that proposed a redesign signed off on it; Run 2 relaunched without a pre-launch audit; ad-hoc per-run pipelines made the workflow *"confusing and fragile"* | Fresh independent reviewer after redesigns; mandatory 3-reviewer pre-launch audit; **one unified playbook** (this document's reason to exist) | [postmortem RC4](postmortem_step_5_3e_g980.md) |
| **Gen 4's counter-example (what went right)** | A cheap 279-game 2×2 causal diagnosis caught two game-saving bugs and measured an +8,588-point fix in ~1 hour | Pause-and-decompose beats scale-up-and-hope: cheap causal diagnostics on pilots are the highest-ROI tool we have | [retro §11](tetris_20row_tablebase_retrospective.md) |

## 5. Structural Game-Math Traps

| Incident | What happened | Learning (rule it bought) | Source |
|---|---|---|---|
| **Proportional Boundary-Margin Trap** | A baked-in 2.86% proportional margin was healthy at L = 220–229 (933–2,658 pts) but inflated to 14,347 pts at L = 130 (~3× a burn) → −3.9k once the window started ≤ 210 | Margins must be constant-point or targeted, **never proportional to `E(L)`** | [retro §11](tetris_20row_tablebase_retrospective.md) |
| **`V(0)`-coupling** (Discovery 3) | Cold PerLine from `V = 0` has a burn penalty ~5× weaker than equilibrium until `V(0)` creeps up over 10+ rounds | From-below climbs have structural lag; either start near equilibrium (scaffolding + matched rounds) or budget the lag explicitly | [retro §7 Disc. 3](tetris_20row_tablebase_retrospective.md) |
| **Deficit mechanisms on climbs** (endgame Cause 1 + constant-margin observation) | `V_out = 0`, LCB, and flat margins all subtract value from exactly the boards a climb is healing; the deficit persists into the TB → next NN (wells/holes frozen at 19–41% of empty; buried holes healing only ~1.3×/round even with an unbiased boundary) | **No value-deficit mechanisms on iterative climbs**; pessimism must be targeted/aleatoric (e.g., playout quantiles), never blanket | [universal strategy Principle 4](universal_tb_training_strategy.md), [endgame inv. §9.5](endgame_tb_investigation.md) |
| **Teacher-label depth ceiling** | 2-ply Bellman labels bottom out at the prior round's depressed values; a 4–6-piece buried-hole dig is unreachable in 2 plies | Teacher oracle depth must exceed the recovery depth of the states it labels (4-ply+ or legacy-style playouts) | [endgame inv. §9.4.3](endgame_tb_investigation.md) |
| **Band-seam artifacts** (`--boundary-bands=3`) | A 13-line horizon jump across the 217 → 218 seam halved the mod-4 alignment premium (+9,328 exact → +5,156 banded) and *flipped* a 1-hole board's preference by +7,481 | Horizon approximations create value cliffs at seams; exactness first, kernel speed second (with the 6.5 cost budget) | [endgame inv. Cause 4](endgame_tb_investigation.md) |

---

## The rules this index bought (map)

- **[plan §0 invariants](tetris_20row_tablebase_plan.md)** — two-sided boundary ceiling, `steps` gate, merge modes, danger-zone + OOD gate, cold-start default, `fitsKey` guard, regime isolation, paired-metric discipline.
- **[universal_tb_training_strategy.md](universal_tb_training_strategy.md) principles** — regime isolation, one architecture/loss, full end-to-end curriculum, no-deficit-on-climbs (P4), pilot-first scaling (P5); FH section records what is validated/disproven/proposed.
- **[gamma_transfer_guide.md](gamma_transfer_guide.md)** — the 19-attempt transfer ledger, the two explaining conditions, the α-bridging approval gate.
- **[time_estimation.md](time_estimation.md)** — measured-throughput anchors, merits/demerits scoreboard, Rule 5 (FLOP + batch-slice measurement before quoting).

*Add a row to this index whenever an incident produces a durable rule; the row should link to wherever the full story is persisted.*
