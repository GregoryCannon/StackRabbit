# γ Transfer: History, Theory & Guidance for Re-Using a Prior NN Across a γ Change

> [!IMPORTANT]
> **Default guidance & approval gate:** for every production training run at a new γ, follow the [universal training strategy](universal_tb_training_strategy.md): same-regime solve from below (**Universal Base Convergence** from V_out = 0, then **Universal Out-of-TB Curriculum**). **All usages of γ transfer (reusing or scaling a prior NN/TB across a γ change) require explicit human approval.** Agents must never invoke γ transfer or best-guess α bridging (§6) on their own — it is an optional, human-approved tool for small exploratory γ shifts only, never the default, and never used to produce a production artifact. This doc lives separately from the main plan and retrospective docs on purpose.

**Contents:** §1 ledger of every attempt · §2 what the ledger shows · §3 theory · §4 the from-below method and how to mitigate its lag · §5 α bridging vs. from-below · §6 the exploratory γ-sweep tool · §7 future work.

Sources scanned: [completed_2026-11-25_tetris_20row_tablebase_plan.md](plans/completed_2026-11-25_tetris_20row_tablebase_plan.md), [completed_2026-11-25_tetris_20row_tablebase_retrospective.md](plans/completed_2026-11-25_tetris_20row_tablebase_retrospective.md), [completed_2026-11-30_tetris_20row_nnb_plan.md](plans/completed_2026-11-30_tetris_20row_nnb_plan.md), [completed_2026-11-30_tetris_20row_nnb_retrospective.md](plans/completed_2026-11-30_tetris_20row_nnb_retrospective.md), plus [completed_2026-12-05_step_5_3e_g980_postmortem.md](plans/completed_2026-12-05_step_5_3e_g980_postmortem.md) and [universal_tb_training_strategy.md](universal_tb_training_strategy.md) (the latter two cover the most recent incident and the rule now in force).

## Glossary

- **TB / NN**: tablebase and neural network.
- **Universal Base Convergence (U1) / Universal Out-of-TB Curriculum (U2)**: the two stages of [universal_tb_training_strategy.md](universal_tb_training_strategy.md) — monotonic same-regime convergence from V_out = 0, followed by the 3-round pure-Bellman out-of-TB teacher + final re-solve.
- **NB / NNB**: Next-Box mode (with next-piece preview, live 18-frame reaction time) and No-Next-Box mode (without next-piece preview).
- **TRT**: Tetris rate (share of cleared lines scored via 4-line Tetrises).
- **Boundary NN**: the frozen network the solver uses to value a move that leaves the tablebase. Its value minus the margin, V_NN − m, is a *final payout*. It is not a starting guess.
- **α (boundary scale)**: a multiplier applied to the boundary NN (`--boundary-scale`, a manual `W3+b3` edit, or `--init-scale` when training an NN).
- **Exit offset Δ**: how far the boundary payout sits from the value the target-γ solve actually settles at:
  $$\Delta = (\alpha \cdot E_{\text{src}} - m) - E_{\text{target}}$$
  Δ > 0 means leaving the tablebase pays more than staying in. Δ < 0 means leaving costs something.
- **Single-burn cost c**: the net penalty for clearing a Single under per-line discounting, c = (1 − γ) · E[V(0)] − 1/30 (from Discovery 3 in [completed_2026-11-25_tetris_20row_tablebase_retrospective.md](plans/completed_2026-11-25_tetris_20row_tablebase_retrospective.md#L399-L418)). It is the natural yardstick for Δ, because the solver compares exits against exactly this kind of small in-tablebase trade-off.
- **Soft-MC `z` & `steps`**: post-solve Soft Monte Carlo verification. `z` checks whether simulated average return matches the solver's E[V(0)]; `steps` is the average number of moves games stay inside the tablebase before exiting.
- **Margin drag**: the depression of E[V(0)] caused by subtracting m on every exit, compounded over the discount horizon (e.g., the 5M γ = 0.975 NNB solve sat at 3.85 against a true Monte Carlo return of 5.43).
- **Lag**: in an iterative from-below scheme, the gap E_k − E_{k−1} between the current solve and the previous round whose net is the boundary.
- **Shape error**: the board-dependent error left over from multiplicative scaling, even when α is exactly right at the empty board (§3.4).
- **Elasticity β**: how much of the idealized horizon ratio actually appears in measured E. Defined by ln(α_actual) = β · ln(α_ideal), with α_ideal = (1 − γ_old) / (1 − γ_new).

### How the "Δ in c units" column is measured
- **Δ** = (α · E_src − m) − E_target.
  - E_src stands in for the boundary net's empty-board value, using the source tablebase's E[V(0)]. A distilled net predicts nearly the same value (e.g., `bp5m_pp_r5`: tablebase 3.739, net empty probe 3.744).
  - α and m are as recorded in the docs.
  - E_target is the next honest same-γ solve's E[V(0)], so it is known only **after the fact**.
- **c** = (1 − γ) · E_target − 1/30. This assumes per-line discounting with a Single worth 1/30. For PerPiece → PerLine bridges, the target's γ and E are used.
- The column is **Δ / c**: how many Single-burns an exit is mispriced by.
- **Worked example (#9):**
  - Δ = (1.0 × 10.445 − 0.44) − 8.456 = +1.55
  - c = 0.02 × 8.456 − 0.033 = 0.136
  - Δ / c ≈ **+11**
- **Exceptions:**
  - #6 is quoted directly from the retrospective (in-tablebase 7.295 vs boundary 6.930 − 0.15).
  - Rows marked *(inferred)* depend on which boundary net was used, and the docs don't say.
  - Pass-2 rows use the pass-1 tablebase's E as E_src.
- **Limits:** Δ is measured at the empty board only. Real exits happen on non-empty boards, where the shape error (§3.4) and the net's own errors stack on top. Treat the ratios as ballpark (±30%).

---

## 1. Complete ledger (chronological within each track)

### Next-Box (NB) track: L19 / L18

| # | Run | Transition | How the boundary was set | Δ (≈ in c units) | Outcome |
|---|---|---|---|---|---|
| 1 | `perline_c1..c3` ([retro L399](plans/completed_2026-11-25_tetris_20row_tablebase_retrospective.md#L399-L418)) | PerLine γ = 0.99 from `perline_hard` (E = 3.86) | unscaled | far below (target V∞ ≈ 17.5) | **Slow / stuck.** E climbed only 4.99 → 5.85 and TRT stayed at 49%. This is the "V(0) coupling" finding (Discovery 3): with V(0) depressed, burning is barely penalized. |
| 2 | `perline98_r1` ([retro L426](plans/completed_2026-11-25_tetris_20row_tablebase_retrospective.md#L426-L435)) | PerPiece 0.995 (r5, E = 6.95) → PerLine 0.98 | unscaled, m = 0.30 | −0.20 (≈ −1.9c) | **Worked.** +29k on round 1, and later matched rounds added another +16k. The source already happened to sit about 90% of the way to the target scale. |
| 3 | `perline985_r1` ([plan L250](plans/completed_2026-11-25_tetris_20row_tablebase_plan.md#L250)) | 0.98 → 0.985 (one-round sweep) | unscaled *(inferred)* | ≤ −0.7 (≈ −9c) | **Worst point in the sweep** (378.9k, −28k vs 0.98). The result was blamed on γ, but the run is confounded: one round, a boundary well below target, and mean absolute error 0.109. |
| 4 | `perline975_m12` ([plan L252](plans/completed_2026-11-25_tetris_20row_tablebase_plan.md#L252)) | 0.98 → 0.975 | unscaled *(inferred)*, m = 0.12 | +0.26 (≈ +2c) | **OK but symptomatic.** `steps` = 18.4 (low). Matched rounds r2/r3 then added +18k. |
| 5 | `perline97_r1` ([plan L264](plans/completed_2026-11-25_tetris_20row_tablebase_plan.md#L264)) | 0.975 → 0.970 | unscaled *(inferred)*, m = 0.15 | +0.18 (≈ +1.2c) | **Overshoot signature.** E = 6.363 with `steps` = 14.6, and r2 then fell back to 6.212. |
| 6 | `l18_975_r1/r2` ([retro L620](plans/completed_2026-11-25_tetris_20row_tablebase_retrospective.md#L620)) | L19 NN used as the L18 boundary (cross-**level**, same γ) | unscaled | **−0.515 (≈ −3.5c)** | **FAILED (chronic).** 4.4× more burns and 1.8× more holes at H = 4–6, −22k vs prod. The cliff ended up in the final artifact. |
| 7 | `l18_0f_r1` ([retro L659](plans/completed_2026-11-25_tetris_20row_tablebase_retrospective.md#L659)) | L18 PerPiece 0.995 (E = 10.35) → PerLine 0.975 | **0.78×** `W3+b3`, m = 0.65 | −0.61 (≈ −3.6c) | **Worked.** 576k on round 1, then unscaled matched rounds r2–r4 reached 629k. |
| 8 | `l18_970_r1` ([retro L676](plans/completed_2026-11-25_tetris_20row_tablebase_retrospective.md#L676)) | 0.975 → 0.970 | **0.86×** | ≈ −0.14 (≈ −0.8c) | **Neutral** (+2.6k, within noise; 3× more topouts). Only one round was run. |
| 9 | `of_15m_g980` Run 1 ([postmortem](plans/completed_2026-12-05_step_5_3e_g980_postmortem.md)) | 0.985 → 0.980 | **unscaled (α = 1.0)**, m = 0.44 | **+1.55 (≈ +11c)** | **FAILED (acute).** `steps` went 533.6 → 31.8 and E inflated to 10.93 > 10.45, yet Soft-MC `z` = 0.15 still passed. |
| 10 | `of_15m_g980_clean` Run 2, stage 0.5B | 0.985 NN (E = 7.42) → 0.980 0-frame | unscaled, m = 0.35 | −1.39 (≈ −10c) | **Health OK** (`steps` 411, clean `maxV`) but never benchmarked. Run 2 then died in Stage 1 for an unrelated reason: a weak NN whose error tails were 4× wider than m, plus the 0-frame → reaction-time gap. |

### No-Next-Box (NNB) track: L19

| # | Run | Transition | How the boundary was set | Δ (≈ in c units) | Outcome |
|---|---|---|---|---|---|
| 11 | `vb_pl_r1` ([nnb plan L139](plans/completed_2026-11-30_tetris_20row_nnb_plan.md#L139)) | scalar PerPiece → PerLine 0.975 (1M) | **α = 2.945** | ≥ +0.38 (huge in c units, since c ≈ 0.014) | **Mild damage.** `steps` 23.6 → 14.1 and hit 71.4% → 65.2%, for only +4.8k. Called an "early bridge check". |
| 12 | `bp5m_pl_r1` ([nnb plan L201](plans/completed_2026-11-30_tetris_20row_nnb_plan.md#L201)) | PerPiece 0.995 (E = 3.74) → PerLine 0.975 | **α = 1.143 (upward!)** | +0.15 (≈ +2.3c) | **Worked.** +9.4k, `steps` 24 (vs 33 → 52 later). E overshot to 4.04, then r2 corrected it to 3.86 for +30k more. |
| 13 | `bp5m_pl_lift` ([nnb plan L220](plans/completed_2026-11-30_tetris_20row_nnb_plan.md#L220)) | 0.975 → 0.975 (deliberate lift to cancel margin drag) | **α = 1.40** | **+1.32 (≈ +21c)** | **FAILED (acute).** `steps` 51.9 → 16.2, −7.8k. **This run produced the "α ≤ 1 only" rule.** |
| 14 | `bp5m_pl95_r1` ([nnb plan L221](plans/completed_2026-11-30_tetris_20row_nnb_plan.md#L221)) | 0.975 → 0.950 | **α = 0.72** | ≈ 0 to +0.03 | **Big win** (+15.9k). α was picked so that α · E − m ≈ target. The naive E ratio would have given 0.69. |
| 15 | `bp5m_pl935_r1` ([nnb plan L227](plans/completed_2026-11-30_tetris_20row_nnb_plan.md#L227)) | 0.950 → 0.935 | **α = 0.78** | −0.15 (≈ −1.4c) | Healthy. −16.5k, blamed on γ. TRT went *up*, which doesn't look like a cliff. |
| 16 | `bp15m_pl96_r1` ([nnb plan L341](plans/completed_2026-11-30_tetris_20row_nnb_plan.md#L341)) | 5M 0.975 → 15M 0.960 | **0.88×** | ≈ 0 | Healthy. −4k vs 0.95 at 100 lines, but won uncapped. |
| 17 | `bp15m_pl94_r1` ([nnb plan L342](plans/completed_2026-11-30_tetris_20row_nnb_plan.md#L342)) | 0.950 → 0.940 | **0.83×** | −0.22 (≈ −2c) | Healthy. −7k. Mild confound possible, though TRT rose. |
| 18 | `pl96_v3r2` ([nnb plan L700](plans/completed_2026-11-30_tetris_20row_nnb_plan.md#L700-L704)) | 0.950 v3 NN → 0.960 | **α = 1.0** pass 1. Pass 2 used an NN boot-scaled by `--init-scale=1.129` | pass 1: **−0.57 (≈ −6c)**; pass 2: −0.23 (≈ −2.3c) | **Underperformed.** 357.2k, −11k vs 0.955. TRT fell 2.2% where the γ slope predicts only about 0.8%. **Possible residual cliff.** |
| 19 | `pl955_v3r2` ([nnb plan L705](plans/completed_2026-11-30_tetris_20row_nnb_plan.md#L705-L709)) | 0.960 → 0.955 | **0.927×** boundary + init. NN boot-scaled by 0.937 | pass 1: −0.20; pass 2: −0.16 (≈ −1.5c) | **All-time champion** (368.3k, 86.15% held-out goal). |

Related scaling mistakes (not a boundary α, but the same kind of error):
- An unscaled higher-value `--guide-nn` used while distilling a downward-bridged TB starved `parentInTb` from 84% to 12.6% ([tablebase_hard_rules.md](tablebase_hard_rules.md)).
- The Step 5.3e Stage 2A plan had a latent unscaled γ = 0.975 `--guide-nn` onto a γ = 0.980 TB ([completed_2026-12-05_step_5_3e_g980_postmortem.md](plans/completed_2026-12-05_step_5_3e_g980_postmortem.md) RC4).

The production rule ([universal strategy §2](universal_tb_training_strategy.md#L30-L33)) **retires every cross-γ boundary, `--init-scale`, and cross-γ guide**. The only artifact reused across γ is `.states.bin`.

---

## 2. What the ledger actually says

### 2.1 "Direction" got conflated
The earlier stored rule was about the direction of **α** (≤ 1). What actually decides the outcome is the sign and size of **Δ**, meaning where the payout lands relative to the target fixed point. The two are not the same thing:

- Run #9 used **α = 1.0**, which complied with the rule, and still had Δ = +11c. It failed exactly like the α = 1.40 lift. The two-sided rule in [tablebase_hard_rules.md](tablebase_hard_rules.md) (E_bound − m ≤ E_target) was added afterwards to close that hole.
- Run #12 used **α = 1.14**, which broke the rule, but Δ was only +2.3c. It worked.
- Every clearly successful bridge (#2, #7, #14, #19) was immediately followed by **matched, unscaled rounds**. In each case the scaled boundary was only scaffolding.

### 2.2 Both signs of Δ fail, in different ways

| | Δ > 0 (exits overpay) | Δ < 0 (exits underpay: the "cliff") |
|---|---|---|
| Speed | Acute, within one solve | Chronic, baked into values |
| Signature | `steps` collapse; E rises above source/expected; `maxV` can jump onto holed boards | more burns and low-height holes, lower TRT, lower stacks; `steps` can look fine |
| Health gates | Soft-MC `z` **still passes** (it only checks self-consistency) | All pass. Only benchmarks or burn histograms reveal it |
| Clear failures | #13 lift (+21c), #9 g980 (+11c) | #6 l18_975 (−3.5c, final artifact) |
| Tolerated | #4, #5, #12 at +1 to +2c, when the next round was matched | #7 at −3.6c, when the next round was matched |
| Suspicious | #11 | #3, #18 (and maybe #17) |

Both directions have gone wrong. "Downward only" really meant "stay a little pessimistic", and it was never a guarantee.

### 2.3 Two conditions explain nearly every outcome
1. **|Δ| ≲ 1–2c**, or
2. **the mismatched boundary is not the one the final benchmarked artifact was solved against** (a matched round follows).

Every success meets at least one. Every failure misses both: #6 kept its cliff in the final TB, and #9 and #13 had huge |Δ|. The suspicious cases (#3, #18) only partly meet them.

---

## 3. Theory: why proportional scaling is fragile

### 3.1 The yardstick is tiny
The quantity the boundary competes against is the single-burn cost, c ≈ 0.06–0.17 in every regime trained so far. With E ≈ 3–10, **a 3% mis-estimate of α already costs about one burn.** The ratio E_new / E_old is not known precisely before the solve. It also carries each regime's own *margin-drag depression*: margins compound over the horizon, so a γ = 0.975 solve sat at 3.85 against a true Monte Carlo return of 5.43. Bridging precision is therefore limited by things that have nothing to do with γ.

### 3.2 Why Δ > 0 blows up: the max picks the positive errors
The solver takes a **max over ~22 placements × 7 pieces**, across millions of boards. A uniform upward shift does more than raise exits by Δ. It also brings the NN's positive tail into play: once more exits come close to the in-TB values, the max picks the ones with the largest *positive* errors. Those concentrate on messy and out-of-distribution boards. In #9 the net had messy p99 = +2.9, so games headed for messy exits within about 32 moves. Because exits are terminal within a solve, nothing inside the TB can correct them. In-TB values rise to meet the inflated payouts and E inflates, which is why "E_target > E_source on a downward γ step" is a reliable alarm.

### 3.3 Why Δ < 0 is quiet: the solver pays to avoid exits
If every exit costs |Δ| > c, then burning a line or taking a hole to stay inside the TB is the "rational" choice. `l18_975_r2` is the clean example: a cliff of 0.515 against a burn cost of 0.149 gave 4.4× more burns. Nothing spirals, so no gate fires. Note that **the margin m is itself a built-in negative Δ**. That frontier drag is what tempted the α = 1.40 lift: trying to cancel a pessimistic offset with a multiplicative boost overshot by 21c.

### 3.4 Multiplicative scaling gets the *shape* wrong, even when E[V(0)] is exact
Toy model: a board that needs k cleared lines (collecting reward R) to get back to an "empty-equivalent" state has

$$V_\gamma(b) \approx R + \gamma^{k} E_\gamma .$$

Scaling the old-γ value by α = E_new / E_old gives

$$\text{error} = \alpha V_{\gamma_{old}} - V_{\gamma_{new}} = (\alpha - 1) R + (\gamma_{old}^{k} - \gamma_{new}^{k}) E_{new}.$$

The second term grows with k, and in the direction of the γ change. Numbers using real E values from our runs:

| Board | **0.985 → 0.980** (α = 0.81, c = 0.136) | **0.960 → 0.955** (α = 0.95, c = 0.107) | **0.950 → 0.960** (α = 1.16, c = 0.097) |
|---|---:|---:|---:|
| clean / doomed (pure survival term) | 0 | 0 | 0 |
| Tetris-ready (4 lines, R = 1) | −0.03 | +0.01 | +0.05 |
| needs 4 singles | **+0.14 (1.0c)** | +0.05 (0.4c) | **−0.09 (0.9c)** |
| needs 8 singles | **+0.25 (1.8c)** | +0.08 (0.7c) | **−0.15 (1.5c)** |
| needs 12 singles | **+0.34 (2.5c)** | +0.10 (0.9c) | **−0.17 (1.8c)** |

What this means:
- **Scaling down (to a lower γ) overvalues messy cleanup boards.** Those are exactly the boards most likely to be out of the TB. So even a "perfect" downward α hides a Δ > 0 on messy exits, and the NN's messy tail sits on top of it. A big γ step like #9 (0.985 → 0.980) would have carried +1–2.5c of shape error even after correct scaling.
- **Scaling up overvalues Tetris-ready boards and undervalues messy ones.** The result is a greedy-but-afraid-to-dig shape distortion: a cliff on exactly the recovery boards.
- **Small γ steps keep the shape error small.** This is why 0.96 → 0.955 (#19) worked, and why the margin m usually absorbs it on downward steps. Downward steps also stack two pessimistic pushes (α < 1 plus subtracting m) against the shape optimism, which is the real reason "downward only" looked safe.
- On top of all this, the policy itself changes with γ: lower γ plays riskier and shifts survival probability p_surv for the same board. That makes per-board ratios vary even more.

**Rule of thumb:** shape error ≈ k · |Δγ| · E[V(0)] on a board needing k lines of cleanup. It is driven by the γ step, not by α, and it slightly overestimates because of the γ^(k−1) factor.

**Sign summary** (this runs opposite to the old "downward only" intuition):

| | Messy / dig boards | Tetris-ready boards |
|---|---|---|
| **α < 1** (to lower γ) | **too high**: dangerous, since net tails are biggest here and the max exploits them | slightly too low |
| **α > 1** (to higher γ) | too low: a mild cliff on recovery boards | slightly too high, but these boards are clean and well predicted |

### 3.5 Why upward bridges looked worse in practice
Scaling up multiplies the net's error spread σ by α > 1. It also tends to be used for "lifting" a depressed fixed point (#13), where the true target is at or below the source, which makes Δ large and positive. Scaling down shrinks σ, and the target usually *is* below the source. The asymmetry is real, but it is about Δ and σ. The scaling direction itself is incidental.

---

## 4. The from-below method: its built-in lag and how to mitigate it

### 4.1 The exit offset has two parts
When round k solves against the previous round's net:

$$\Delta_k \approx -\,m \;-\; \underbrace{(E_k - E_{k-1})}_{\text{lag}}$$

- **Margin (−m):** every method pays this, α bridging included, because it protects against the max picking the net's positive errors. At convergence it is usually around 1c (m ≈ 0.10–0.15 vs c ≈ 0.10–0.15). It is the source of margin drag.
- **Lag:** specific to iterating, and it shrinks every round. Under today's stop rule (|ΔE| ≤ 0.15) it is at most about 1–1.5c, and usually less after Universal Out-of-TB Curriculum's final re-solve.

### 4.2 Direction of approach matters more than the method
Any iterative scheme has a lag. What changes is its **sign**:
- **From below:** the lag *adds* to the margin's pessimism. The worst case is extra burning; it never spirals, and it fades each round.
- **From above** (a bridge that lands high, then matched rounds settle downward): the lag *subtracts* from the margin. Once the lag exceeds m, exits overpay and the max exploits net errors. This is the failure mode behind #9 and #13.

Per unit of error, from below is clearly the lesser evil.

### 4.3 Mitigations (in order of value)
1. **Shrink the margin with targeted pessimism.** This is the biggest lever, because the margin is the larger, shared part. Replace the uniform m with pessimism applied board by board: either asymmetric lower-confidence nets (`--overest-weight`, as the endgame plan does with m = 0) or a margin tied to each board's uncertainty. Clean low boards, where the net is accurate, then carry almost no cliff. That's where burn-to-stay-in bias shows up (#6 burned at H = 4–6). Messy boards keep their spire protection.
2. **Stop rule in burn units.** Stop when |E_k − E_{k−1}| ≤ about 0.5c (roughly 0.05 for NNB, 0.07 for L19 NB) instead of a fixed 0.15. The lag shrinks roughly geometrically, so this costs about 1–2 extra rounds. Remaining lag ≈ ΔE_k · ρ / (1 − ρ), with ρ = ΔE_k / ΔE_{k−1}.
3. **Always end on a matched re-solve.** Universal Out-of-TB Curriculum already does this. The benchmarked TB must be solved against a net distilled from the round right before it.
4. **Bigger TB / higher hit rate.** Fewer exits mean less drag, with diminishing returns.
5. **Avoid** additive lag extrapolation (pushing the boundary up by the predicted remaining lag) and dynamic self-referential scaling (scaling exits by the current round's E_k). Both are upward corrections, and the second creates feedback. The universal strategy already rejects it for endgame work.

---

## 5. α bridging vs. from-below

A scaled boundary carries three errors that climbing from below does not:

| Error | From below | α bridge |
|---|---|---|
| Empty-board miss | none (the lag has a known, safe sign) | α estimation error. E_target is unknown beforehand; the ledger shows misses of 0 to 0.6 (up to about 6c) with unknown sign |
| Shape error | none from scaling | ≈ k · \|Δγ\| · E. Over α ≈ 0.85–1.2 that is about 1–1.8 burns on 8–12-line cleanup boards, landing on the boards most likely to exit |
| Net noise | unchanged | multiplied by α (raise m by α when α > 1) |

**Conclusion:** bridging is never a *quality* improvement over from-below. Its only benefit is compute: it starts near the top of the climb instead of from V_out = 0. That benefit is real only for **small** γ steps, roughly |α − 1| ≲ 0.05–0.12 (about one 0.0025 step near γ ≈ 0.975). A range like 0.85–1.2 is too wide: shape error alone uses up the whole budget.

---

## 6. Optional tool: best-guess α bridging for exploratory γ sweeps

> [!NOTE]
> **Requires explicit human approval.** This is a judgement-call tool for *ranking* nearby γ values cheaply, e.g. 0.975 → 0.9775 → 0.98. Agents must not use it autonomously; it never replaces the universal strategy for building the production TB at the chosen γ.

### 6.1 Sweep upward in γ, bridging with α = 1.0
- **Safe sign by construction.** E rises with γ, so the unscaled old net minus m always sits below the new target. The bridge solve is simply the first round of a from-below climb that starts very close to the top. At L19 NB scale (E ≈ 6.66), the starting gap is about 0.2–0.7, roughly 1.7–5.5c.
- **Shape error is also on the safe side.** For a 0.0025 step, messy 8–12-line boards come out about 0.8–1.1c *too low*, whatever the true α is. Matched rounds remove it.
- **No accumulation along the chain.** Each point converges against its own matched net before the next step, and the fixed point doesn't depend on the warm start.
- **Avoid downward sweeps.** Going down needs α < 1, which puts *positive* shape error on messy boards (the exploitable direction).

### 6.2 Expected α per step

| Step | Ideal α = (1 − γ_old) / (1 − γ_new) | Plausible actual (β ≈ 0.25 → 1.0) |
|---|---:|---:|
| 0.975 → 0.9775 | 1.111 | 1.03 – 1.11 |
| 0.9775 → 0.98 | 1.125 | 1.03 – 1.125 |

Past brackets put β anywhere from about 0.2 (L19 NB 5M, 0.975 → 0.98 → 0.985) to about 1.0 (NNB 0.95 → 0.955). That is ±4% of E, about ±2 burns, which is why α = 1.0 is the default bridge rather than a guessed value.

**Calibrating later steps:** once the first step converges, the measured ratio gives the real β. The next step's α can then be predicted as roughly (measured ratio)^(ln α_ideal,next / ln α_ideal,prev), about (measured)^1.11 here. A bridge partway between 1.0 and that prediction is reasonable, but keep aiming low.

### 6.3 Recipe per γ point
1. **Bridge solve:** same `.states.bin`, `--init` from the previous point's TB (harmless), boundary = previous point's net at α = 1.0 (or a calibrated α aimed low), standard m.
2. **Distill** a net from that TB.
3. **Run matched rounds** until |E_k − E_{k−1}| ≤ about 0.5c (≈ 0.06 at L19 NB scale). Expect about 1–2 rounds, versus about 4 climbing from V_out = 0.
4. **Gates:**
   - E rises on every matched round. A drop means the bridge landed above target, so stop.
   - `steps` does not collapse.
   - `maxV` stays on a 0-hole board.
   - Soft-MC `z` ≤ 3.5.
5. **Benchmark** this point, then step to the next γ.

### 6.4 Caveats
- **Ranking only.** Every point needs the same net recipe and convergence tolerance, or boundary quality will distort the bracket (the suspected #18 problem).
- **States are on-policy for the starting γ only.** Small steps are fine, but the far end sees slightly off-policy states. Refresh states (`compete`) for the winning γ.
- **Margin drag is untouched.** Section 4.3 item 1 is still the fix for that.
- **The winning γ gets rebuilt** with the universal strategy (**Universal Base Convergence** + **Universal Out-of-TB Curriculum**) before it becomes a production artifact.

---

## 7. Future work (re-tests deferred)

1. **#18, γ = 0.960 in NNB-6, may be under-credited.** Pass 1's boundary sat about 6c below target and pass 2's about 2.3c below. TRT fell more than the γ slope predicts. The 0.955 vs 0.960 bracket may partly be a boundary-quality comparison.
2. **#3, `perline985_r1`, was never re-tested cleanly.** It was single-round, with a boundary far below target.
3. **Possible tooling:**
   - A two-sided Δ gate (−1c ≤ Δ ≤ 0) checked at the empty board and on a messy-board probe set.
   - Scaling only the survival term (V = p_surv · E[V(0)] + ΔV) instead of the whole value.
   - Prototyping targeted per-board pessimism (§4.3 item 1).
