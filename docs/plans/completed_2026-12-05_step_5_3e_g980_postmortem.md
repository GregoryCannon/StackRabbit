# Postmortem: Aborted Step 5.3e Cloud Run (Level 19 `γ = 0.980` Re-Bracketing)

- **Date:** December 4–5, 2026
- **Outcome:** Aborted and discarded after two consecutive solver failures; Hetzner CCX43 virtual machine deleted cleanly.
- **Cost & Time Spent:** ~3 hours 25 minutes of CCX43 uptime (~€1.20), zero usable tablebase artifacts kept, all verbatim logs preserved in [l19_g980_aborted_ccx43_logs.txt](file:///Users/gregcannon/Documents/StackRabbit/experimental/das_tablebase/data/l19/l19_g980_aborted_ccx43_logs.txt).
- **Silver Lining:** Uncovered four systemic technical and process weaknesses — all four now have permanent guardrails in [AGENTS.md](file:///Users/gregcannon/Documents/StackRabbit/AGENTS.md) and Section 0 of [completed_2026-11-25_tetris_20row_tablebase_plan.md](file:///Users/gregcannon/Documents/StackRabbit/docs/plans/completed_2026-11-25_tetris_20row_tablebase_plan.md).

---

## 1. Glossary

| Term | Plain-English Definition |
|---|---|
| **Tablebase (`TB`)** | A lookup table storing the exact solved expected score (`V`) for 15 million common Tetris board states. |
| **Neural Network (`NN`)** | A compact neural network distilled from a `TB` to estimate values for rare boards *outside* the `TB`. |
| **Boundary `NN` & Margin (`m`)** | When the solver considers a move that leaves the 15-million-board `TB`, it scores that exit as `V_NN − m`. The margin `m` penalizes exits so positive estimation errors in `V_NN` cannot trick the solver into leaving the `TB`. |
| **Discount Factor (`γ`)** | Per-line discount factor controlling aggression versus survival. Higher `γ` (e.g., `0.980` vs. `0.975`) puts more weight on future lines, raising the equilibrium value `E[V(0)]` and encouraging safer play. |
| **0-Frame vs. Reaction Time (`RT`)** | **0-frame** (`solve_20row`) assumes instant piece reaction (fast to solve, higher values). **Live `RT`** (`solve_rt_20row`) simulates an 18-frame human reaction delay during which a Level 19 piece drops 9 rows (slower to solve, lower values because tall overhangs become unreachable). |
| **Next-Box (`NB`) & No-Next-Box (`NNB`)** | Our two game-mode tracks: `NB` sees the upcoming piece preview (our main desktop/tournament mode); `NNB` plays blind without next-piece preview. |
| **Warm-Start (`--init`)** | Starting values loaded into the solver before iteration 1. Because Modified Policy Iteration converges to a unique fixed point, `--init` only affects convergence speed — never the final answer. |
| **Spire** | A solver value-inflation bug where the Bellman `max` latches onto an overestimated out-of-TB board and propagates artificially high values back across the tablebase (`maxV` climbs above physically possible values). |
| **Soft Monte Carlo (`Soft-MC`) `z` & `steps`** | Post-solve self-check simulating 4,000 games under the solved policy. `z` checks whether simulated average score matches `E[V(0)]`; `steps` measures how many moves games stay inside the `TB` before exiting to the boundary `NN`. |
| **Mean Absolute Error (`MAE`) & Tail Percentiles (`p95`, `p99`)** | `MAE` measures average prediction error of an `NN` on held-out boards. `p95` and `p99` measure the 95th and 99th percentile *signed* positive error (`pred − target`) — critical because the solver's `max` hunts for extreme positive outliers, not average errors. |

---

## 2. Executive Summary

After completing the Level 19 `γ = 0.975` `v3` `NN` upgrade (Step `5.3d`), we saw a mild over-aggression effect (`+0.2%` Tetris rate, `−0.7%` 100-line survival) and launched a ~6-hour multi-stage cloud run on a Hetzner CCX43 machine to re-bracket the 15-million-board Level 19 `TB` to a slightly more survival-focused discount factor (`γ = 0.980`).

The run failed twice before completing even Stage 1:
1. **Run 1 (`l19-g980-full`) failed after 44 minutes** when our Stage `0.5B` solver fed an unscaled `γ = 0.985` boundary `NN` into a `γ = 0.980` solve. Because leaving the `TB` paid more than staying inside it, the solver learned to cash out immediately — collapsing average in-TB run length (`steps`) by `16.8×` (`533.6 → 31.8`) and inflating empty-board value `E[V(0)]` from `10.445` to `10.931`.
2. **Run 2 (`l19-g980-v2`) was manually killed after 100 minutes** when Stage 1 (`solve_rt_20row`) spiraled to `maxV = 9.438`, exceeding even the 0-frame `TB`'s ceiling (`8.993`). That spire was caused by trying to save wall-clock time with a cheap, cold 30-epoch legacy `v2` boundary `NN` whose messy-board 99th-percentile overestimation (`+1.593`) was `4×` wider than the solver's safety margin (`0.39`), compounded by Level 19's steep 0-frame-to-`RT` reachability gap.

The overarching root cause of both failures was **process drift**: instead of following one consistent, battle-tested training recipe across `NB` and `NNB`, we improvised bespoke shortcuts to shave minutes off a cloud run, skipped independent review on the redesigned plan, and later discovered from the timing logs that the "fast" shortcut only saved ~18% (~20 minutes) anyway.

---

## 3. Incident Timeline

All timestamps are taken verbatim from [l19_g980_aborted_ccx43_logs.txt](file:///Users/gregcannon/Documents/StackRabbit/experimental/das_tablebase/data/l19/l19_g980_aborted_ccx43_logs.txt) (server time in UTC, with Pacific local time in parentheses).

| Time (UTC / Local) | Event | Key Observed Metrics |
|---|---|---|
| `03:37Z` (`7:37 PM`) | **Run 1 (`l19-g980-full`) starts.** Launches Stage `0.5A`: 0-frame `γ = 0.985` solve (`of_15m_g985.tb.bin`) using legacy `perline985_r1` (`m = 0.35`). | Converges cleanly in `24.6 min` (`1,477.6s`): `E[V(0)] = 10.445`, `maxV = 11.069` (`0` holes), `Soft-MC` `z = 0.34`, `steps = 533.6`. |
| `04:02Z` (`8:02 PM`) | Stage `0.5A` distills cold 30-epoch legacy `v2` `NN` (`of_15m_g985_v2_128.nn.bin`, `vw=1, rw=4, delta=0.50`, `600k` decisions). | `valMAE = 0.1466`, `Clean MAE = 0.1138`, **`Messy MAE = 0.2355`, `p95 = +0.878`, `p99 = +2.897`**. Gate auto-sets `m = 0.44`. |
| `04:04Z` (`8:04 PM`) | Stage `0.5B` runs 0-frame `γ = 0.980` (`of_15m_g980.tb.bin`) with `--init=of_15m_g985` and **unscaled** `--boundary-nn=of_15m_g985_v2_128` (`m = 0.44`). | Converges in `16.8 min` (`1,008.0s`): **`E[V(0)] = 10.931`** (`> 10.445`!), `maxV = 12.199`, `Soft-MC` `z = 0.15`, **`steps = 31.8`** (`16.8×` collapse). |
| `04:21Z` (`8:21 PM`) | **Run 1 halts (`rc = 1`).** Automated gate catches `E_05B (10.931) >= E_05A (10.445)`. | Prevented wasting hours in Stage 1. |
| `04:44Z` (`8:44 PM`) | **Run 2 (`l19-g980-v2`) starts.** Drops Stage `0.5A`; solves 0-frame `γ = 0.980` (`of_15m_g980_clean.tb.bin`) directly with `perline985_r1` (`E = 7.42`, `m = 0.35`). | Converges spotlessly in `24.3 min` (`1,457.1s`): **`E[V(0)] = 8.456`**, **`maxV = 8.993`** (`0` holes), `Soft-MC` `z = 0.19`, **`steps = 411.5`**. |
| `05:08Z` (`9:08 PM`) | Run 2 distills cold 30-epoch legacy `v2` `NN` (`of_15m_g980_clean_v2_128.nn.bin`, same `vw=1, rw=4, delta=0.50`, `600k` decisions). | `valMAE = 0.1271`, `Clean MAE = 0.1031`, **`Messy MAE = 0.1910`, `p95 = +0.512`, `p99 = +1.593`**. Gate auto-sets `m = 0.39`. |
| `05:10Z` (`9:10 PM`) | Stage 1 starts live-`RT` `solve_rt_20row` (`γ = 0.980`, `m = 0.39`, `--init=of_15m_g980_clean`). | `outer 1`: `E = 7.063, maxV = 8.638` (`20.5m`) → `outer 2`: `maxV = 9.033 > 8.993` → `outer 5`: `E = 8.249`, **`maxV = 9.438`** (`maxV − E = +1.19`). |
| `06:24Z` (`10:24 PM`) | **Run 2 manually killed** after `74 min` in Stage 1 upon inspecting `outer 5` spire. | `maxV` was still climbing `+0.11/outer` above the 0-frame ceiling. |
| `06:47Z` (`10:47 PM`) | **Run 3 (`l19-g980-nncheck`) diagnostic started**, then cancelled at `06:52Z` (`10:52 PM`) to pause and reassess overall strategy. | Even by epoch 45/50, switching to `vw=3, delta=0.25` + `1.0M` decisions dropped `valMAE` from `0.1271 → 0.0910` and root mean squared error `0.2272 → 0.1915`. |
| `06:56Z` (`10:56 PM`) | All 3 logs pulled to Mac (`44 KB`, `717` lines); cloud machine cleared for deletion. | Clean shutdown, zero stray jobs. |

---

## 4. Root Cause Analysis

### Root Cause 1: Conflating Warm-Start (`--init`) With Boundary Payout (`--boundary-nn`)

In Modified Policy Iteration, `--init` is just the starting table of values before iteration 1, whereas `--boundary-nn` is a *frozen terminal reward* paid whenever a policy leaves the `TB`.

In Run 1, we wanted Stage `0.5B` (`γ = 0.980`, true equilibrium `~8.45`) to "settle downward from above" instead of climbing upward from `γ = 0.975`. Warm-starting `--init` from `γ = 0.985` (`E = 10.445`) is completely harmless. Passing the **unscaled `γ = 0.985` `NN`** as `--boundary-nn` was fatal:
- An out-of-TB move paid `V_NN − m ≈ 10.445 − 0.44 = 10.00`, while staying inside the `TB` at `γ = 0.980` was only worth `~8.45`.
- Mathematically, that was identical to setting `--boundary-scale ≈ 1.24 > 1.0` (which Section 0 already banned).
- Worse, the cold 30-epoch `0.985` `NN` had `Messy p99 = +2.897`, so the solver actively steered games into messy boundary exits within `31.8` moves (down from `533.6` moves) to collect up to `~12.2` in fake exit payout.
- Notably, **`Soft-MC` `z = 0.15` still looked spotless**, because `Soft-MC` checks whether the simulated policy matches the solver's equations — *not* whether the solver is cheating by exiting the `TB` early. Only `steps` (`31.8`) and `E_05B > E_05A` exposed the cash-out.

### Root Cause 2: Legacy Value-Diluted Shortcut `NN` + Blind `3 × valMAE` Margin on a Steep `0f → RT` Gap

After fixing Root Cause 1, Run 2 solved `of_15m_g980_clean.tb.bin` cleanly (`E = 8.456`, `maxV = 8.993`, `steps = 411.5`) — and then immediately sabotaged Stage 1 with a weak boundary `NN`:

| Boundary `NN` | Training Recipe | `valMAE` | `Messy MAE` | `Messy p95` | `Messy p99` | Solver `m` | Outcome |
|---|---|---|---|---|---|---|---|
| **L18 Phase 4 (`l18_0f_r4`)** | 4 warm rounds (`120+` ep), `5M` boards | `0.0504` | — | — | — | `0.16` | Clean (`−0.020` settle) |
| **L18 Step `5.3c` (`v3 256×64`)** | `100` ep, `vw=3, delta=0.25`, digout teacher | `0.0571` | `0.0707` | `+0.124` | `+0.369` | `0.18` | Clean (`z = 1.85`) |
| **L19 Step `5.3d` (`v3 256×64`)** | `150` ep, `vw=3, delta=0.25`, digout teacher | `0.0705` | `0.1007` | `+0.159` | — | `0.22` | Clean (`z = 0.08`) |
| **Tonight Run 2 (`of_15m_g980_clean_v2_128`)** | **Cold `30` ep, `vw=1, rw=4, delta=0.50`, `600k` on `15M`** | **`0.1271`** | **`0.1910`** | **`+0.512`** | **`+1.593`** | **`0.39`** | **Spired (`maxV = 9.438`)** |

Three factors combined to guarantee a spire:
1. **Tail errors overwhelmed `m = 0.39`:** We relied on `m = ceil(3 × valMAE) = 0.39`, which works when `valMAE ≈ 0.05–0.07` and tails are tight, but on a cold 30-epoch `vw=1` net, `0.39` was *below* `Messy p95` (`+0.512`) and `4×` below `Messy p99` (`+1.593`). Across 15 million boards, the Bellman `max` cherry-picked those `+1.6` spikes (`V_NN − 0.39 ≈ 9.44+`).
2. **Level 19's `0-frame → 18-frame RT` reachability cliff:** On Level 18 (`gravity = 3`), pieces drop only `6` rows during 18 frames of `RT`, so live `RT` reaches nearly every 0-frame tuck (`l18_0f_r4 → l18_rt2_r1` dropped just `−0.020`). On Level 19 (`gravity = 2`), pieces drop **`9` rows** during `RT`, making many survivable 0-frame overhangs unreachable or fatal under live `RT`. That adds structural positive bias to any 0-frame `NN` evaluated on live-`RT` fringe boards.
3. **`γ = 0.980` value scale (`+24%`):** Every error is `~1.24×` larger in absolute units than at `γ = 0.975` (`8.46` vs. `6.68`).

### Root Cause 3: The `v2 128×64` "Fast Pass-1" Premise Was Wrong

The entire reason we introduced a throwaway `v2 128×64` Pass-1 boundary in Step `5.3e` was our assumption that it would run "`~2.5–3×` faster" and save `~1 hour` on CCX43. Comparing tonight's `solve_rt_20row` logs against Step `5.3d`'s `v3 256×64` logs disproved that assumption completely:

| `solve_rt_20row` Run (CCX43 `16T`, `15M` boards) | Boundary `NN` | `outer 1` Improve | `outer 2+` Improve | Est. 9-Outer Wall Time |
|---|---|---|---|---|
| **Step `5.3d` (`rt2_15m_v3`)** | `v3 256×64` (`14`-out) | `1,454s` (`24.2m`) | `845–951s` (`15.4m`) | `2h 32m` (actual) |
| **Tonight Run 2 (`l19-g980-v2`)** | `v2 128×64` (`7`-out) | `1,190s` (`19.8m`) | `780–785s` (`13.0m`) | `~2h 12m` (projected) |

Because `~80%` of `solve_rt_20row`'s `improve` phase is spent in `RT` move generation and tablebase lookups rather than `NN` forward passes, downgrading to `v2 128×64` only saved **~18% (~20 minutes)** — while causing the spire *and* locking us into an extra ~2.5-hour Pass-2 solve.

### Root Cause 4: Governance, Review, and Consistency Gaps

- **No fresh independent review after a redesign:** The same reviewer that proposed the `0.5A → 0.5B` bridge signed off on it, missing the unscaled higher-`γ` boundary bug.
- **Relaunching Run 2 without a pre-launch audit:** After fixing Run 1, we launched Run 2 directly without running a script and plan review. A 3-reviewer audit would have caught (a) the legacy `vw=1, rw=4, 30 ep` defaults, (b) missing `Messy p95/p99` and `maxV <= 0f_maxV` gates in `/tmp/g980_gate.py`, and (c) a latent Stage `2A` bug passing an unscaled `γ = 0.975` `--guide-nn` onto a `γ = 0.980` `TB` (`line 541` of the log).
- **Ad-hoc per-run pipelines:** Improvising different bridges and loss configs for every step made the training workflow confusing and fragile compared to maintaining a single unified playbook for both `NB` and `NNB`.

---

## 5. What Went Well

- **Fail-fast gate on Run 1:** Checking `E_05B < E_05A` stopped `l19-g980-full` immediately after `44 min`, avoiding 4+ hours of downstream work on a poisoned 0-frame `TB`.
- **Live spire detection on Run 2:** Inspecting `outer 5` caught `maxV = 9.438 > 8.993` early and halted the job cleanly rather than letting an unattended 6-hour run finish.
- **Clean remote tooling (`remote_tb.sh`):** All logs were preserved verbatim in `44 KB`, job termination and idle verification worked cleanly, and zero local repository or data files were corrupted.
- **Fast root-cause confirmation (Run 3):** Even the 45-epoch partial run confirmed our diagnosis immediately (`valMAE` dropped `0.1271 → 0.0910` purely from switching back to our standard `vw=3, delta=0.25` loss).

---

## 6. Corrective Actions

### Already Completed & Committed
1. **Two-sided boundary scale ceiling & `steps` collapse gate** ([completed_2026-11-25_tetris_20row_tablebase_plan.md](file:///Users/gregcannon/Documents/StackRabbit/docs/plans/completed_2026-11-25_tetris_20row_tablebase_plan.md#L22-L30), commit `ea57f09`): Explicitly bans leaving any boundary `NN` with `E_bound − m > E_target`, and requires gating every solve on `Soft-MC` `steps` alongside `z`.
2. **Fresh independent reviewer after redesigns** ([AGENTS.md](file:///Users/gregcannon/Documents/StackRabbit/AGENTS.md#L60-L63), commit `c48400a`): Never ask the reviewer that proposed a major redesign to sign off on its own work.
3. **Mandatory 3 parallel read-only reviewers before long/compute-heavy autonomous runs** ([AGENTS.md](file:///Users/gregcannon/Documents/StackRabbit/AGENTS.md#L142), commit `7c2f77c`): Every multi-step cloud or autonomous pipeline must pass parallel review for (1) Logic & compliance, (2) Efficiency, and (3) Script & command-line correctness before launch.
4. **Dedicated Universal Training Strategy (`NB` & `NNB`)** ([universal_tb_training_strategy.md](../universal_tb_training_strategy.md), linked from both plan docs and the retrospective): Enforces strict `(mode, level, γ)` isolation (zero cross-`γ`, `0-frame → RT`, or `--init-scale` mixing; only `.states.bin` may be reused), standardizes `v3 256×64` with `vw=3, cvw=3, rw=1.5, delta=0.25` and the unified `--danger-frac=0.15` default (commit `f7d7f17`), and locks one universal pipeline (**Universal Base Convergence** monotonic convergence from `V_out = 0` → **Universal Out-of-TB Curriculum** full end-to-end 3-round pure-Bellman digout curriculum + final re-solve).

### Open Follow-Ups Before Our Next Cloud Run
1. **Reassess Step `5.3e` scope & return on investment before re-running:** Our current `300g` Full `18 → 29` frontier (`l18_rt2_15m_v3` + `rt2_15m` with `l19_dig_r3_v3_256_d05` + `fh_l19_eg_15m_r3`) is already at **`1,183,439 ± 5,864`** (`96.7%` maxout, `<= 7/296` deaths across lines `140–219`, while `59/289` deaths occur in the `220–229` killscreen endgame). Decide whether Level 19 `γ = 0.980` re-bracketing or upgrading the endgame `fh_l19_eg_15m_r3` `NN` to `v3` (`256×64`) has higher expected return.
2. **If we do run `γ = 0.980` later, follow the Unified Standard Training Playbook:** Drop the fake-fast `v2 128×64` Pass-1 shortcut completely, check `Messy p95/p99` and `E_bound − m <= E_target` before every solve, fix the Stage `2A` `--guide-nn` scale mismatch, and pass all 3 pre-launch reviewers before spinning up the cloud machine.
3. **Optional small tooling hardening (later):** Consider adding a non-blocking warning in `solve_rt_20row` whenever `maxV` exceeds the warm-start `--init` `maxV` during a downward-settling solve, so spires are flagged on `outer 2` automatically.
