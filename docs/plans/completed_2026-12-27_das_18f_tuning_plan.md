# DAS + Quicktap 18-Frame RT Autopsy & Runtime Optimization Plan (6-Hour Autonomous Session)

**Date:** December 27, 2026  
**Status:** Completed — 6-Hour Autonomous Execution (01:50–07:45 PST; `src/backend/` left clean at `HEAD` after no runtime knob cleared 200-game anti-overfit validation)  
**Commit Tag Prefix:** `CPP-6:`  
**Hardware:** Apple M4 Pro (14-core CPU, 48 GB unified memory, C++ via `run_cpp.py`)  
**Scope:** Strictly **no new NN training tonight**. Find and validate *any and all* autopsy-driven optimizations to `das_qt8_18f` (and `das_noqt_18f` / production `PRECOMPUTE`) using frozen `leafValue_1`: $\lambda$, static & 1-ply `exp1` DAS penalties, search breadth / per-`firstPlacement` diversity / stage-shift interactions, deadline/budget utilization, and any crucial-position blind spots uncovered by the autopsy.  
**Glossary:** Common NES Tetris, tablebase, neural network, and evaluation terms (DAS, NB, NNB, RT, TRT, TB, NN, OOD, CRN, MAE, SE, Teq) are defined in [shared_glossary.md](../shared_glossary.md).

**Companion References:**
- [AGENTS.md](../../AGENTS.md) — Verification matrix, thread-safety contract, reviewer gates, and autonomous circuit breakers.
- [2026-12-24_cpp_agent_distillation_plan.md](2026-12-24_cpp_agent_distillation_plan.md) — `leafValue_1` training, pure expectimax port (`CPP-4`), and Phase 5 (`CPP-5`) production `PRECOMPUTE` baselines.
- [2026-12-22_10hz_18f_rt_improvement_plan.md](2026-12-22_10hz_18f_rt_improvement_plan.md) — Prior 10 Hz 18-frame RT TB+NN baseline (Arm B: 1,180,984 ± 5,040, 92.6% killscreen).
- [mistakes_and_learnings.md](../mistakes_and_learnings.md) — Catalogue of prior search, OOD, and measurement pitfalls.
- [time_estimation.md](../time_estimation.md) — Same-host throughput anchors and ±25% ETA accountability scoreboard.

---

## 1. Framing, Targets & Verified Starting Baselines

- **Target calibration:** Even **+10,000 points** from pure search/runtime tuning is a meaningful win; **+20,000+ points** would be huge.
- **Explicit non-goals tonight:** Zero new NN training (dedicated DAS+QT 18f RL NN waits for tomorrow after the parallel DAS-charge-handling thread completes); keep DAS-equivalent timeline hacks retired (do not downgrade `"X.."` to 11 Hz).
- **Core research questions to answer with hard numbers:**
  1. In every crucial / pre-death position on `das_qt8_18f`, **what is the true best move** (verified by wide deep search + ground-truth real-DAS CRN playouts)?
  2. **What would it have taken for `leafValue_1` to find and choose it?** Categorize every blunder into:
     - **Breadth / pruning / `firstPlacement` diversity starvation** (e.g., one `firstPlacement` hogging `b1=12` / `b2=4` / `b3=2` slots, or `stageShift` artificially penalizing an unpromoted `firstPlacement` that a phantom needs)
     - **DAS penalty inaccuracy** (static `thirdPieceDasPenalty` too small at −0.07 Teq, Stage-0 `eval0` DAS loss map blind to piece-3 crises, or `lockValue` ignoring DAS charge on piece 2)
     - **$\lambda$ / survival-vs-TRT calibration** (Level 18 vs. Level 19–28, transition/endgame behavior)
     - **Budget / depth under-utilization** (`PRECOMPUTE` using only 70 ms / p95 80.5 ms of its 160 ms budget)
     - **Irreducible `leafValue_1` evaluation error** (where even wide deep search with exact DAS tracking still picks the wrong move — quantifying the exact ceiling left for a future dedicated DAS+QT 18f NN!)

### Verified Starting Baselines (`18 → 29`, 230 Lines)

| Discipline / Baseline | Games | Overall Mean ± SE | Median | Survivor-Only Mean | Goal % | TRT | Deaths `[<130 / 130–169 / 170–199 / 200–226 / 227+]` | Move Latency (`mean / p95`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| TB+NN Arm B (`rt18`, seed 30M) | 500 | 1,180,984 ± 5,040 | ~1,193k | ~1,200k | 92.6% | ~75% | mostly L220–229 | ~4–5 ms (10T) |
| Prod `das_qt8_18f` (`CPP-5`, `depth=4, 160ms`) | 100 | 1,179,223 ± 21,255 | **1,224,580** | **1,241,888** | 86.0% | **80.1%** | **`[5 / 2 / 2 / 3 / 2]`** | 70.0 / 80.5 ms |
| Prod `das_noqt_18f` (`CPP-5`, `depth=4, 160ms`) | 100 | 1,126,648 ± 20,906 | 1,183,950 | 1,193,355 | 88.0% | 76.5% | **`[6 / 2 / 3 / 1 / 0]`** | 68.5 / 78.8 ms |
| Prod `das_noqt_nnb` (`CPP-5`, `depth=4, 160ms`) | 100 | 1,038,682 ± 10,641 | 1,060,990 | 1,056,520 | 94.0% | 65.7% | **`[0 / 2 / 3 / 1 / 0]`** | 65.7 / 75.6 ms |
| Fast iteration anchor (`depth=1, b1=12`, `task-122`) | 100 | 1,181,454 ± 14,611 | 1,212,400 | 1,217,170 | 90.0% | 77.9% | **`[2 / 1 / 2 / 5 / 0]`** | 16.3 ms (`7.88m / 100g`) |

---

## 2. Measured Throughput & Seed Hygiene (Apple M4 Pro, 14 Cores)

| Harness / Mode | Measured Rate | Wall Time per 100 Games |
|---|---:|---:|
| `bench_das_tuning` (`depth=1, b1=12`, `exp1K=0`, 2 workers) | 4.73 s/game (16.3 ms/move) | **7.9 min** |
| `bench_das_tuning` (`depth=1, b1=12`, `exp1K=1`, 2 workers) | 7.31 s/game (24.9 ms/move) | **12.2 min** |
| `bench_das_tuning` (`depth=1, b1=12`, `exp1K=2`, 2 workers) | ~12.6 s/game (41.9 ms/move) | **~21.0 min** |
| `bench_das_tuning` (`depth=2, b1=12x4`, `exp1K=0`, 2 workers) | 11.13 s/game (37.9 ms/move) | **18.6 min** |
| `bench_das_tuning` (`depth=2, b1=12x4`, `exp1K=1`, 2 workers) | 13.22 s/game (45.8 ms/move) | **22.0 min** |
| `bench_disciplines` prod `PRECOMPUTE` (`depth=4, 160ms`, sequential 7T) | ~39.6 s/game (70.0 ms/move) | **~66.0 min** (~33.0 min / 50g) |

### Disjoint Seed Map
- **Primary Autopsy & Tuning Sweeps (100 games):** Seeds `800,000–800,099` (exact `CPP-5` seeds).
- **Anti-Overfit Fresh Validation (100 games):** Seeds `810,000–810,099` (strictly untouched during tuning; used for Gate 3 & Phase 5 confirmation).
- **Held-Out Ship Gate:** Seed `700,000` remains strictly untouched.

---

## 3. Six-Hour Autonomous Plan (~340 min planned inside 360 min budget)

### Phase 1 — Finish Sweep 1A & Run Deep Crucial-Position Autopsy (~45 min; Cumulative: ~45 min)
- [x] **Step 1.1 (~8 min left):** Finish `task-122` (`base`, `lam_14_10`, `lam_20_12`, `das_035`, `das_055` on 100g `das_qt8_18f` @ `depth=1, b1=12`).
- [x] **Step 1.2 (~35 min):** Build and run `autopsy_das_18f.cpp` (archived in session scratch) on all 10 death games at `depth=1, b1=12` (`task-166`) and all 14/14 death games at `depth=2, 12x4` (`task-247` + `task-324`), using seeds `800,000–800,099`:
  - For every death game, inspect the last 24 moves leading up to top-out, plus the first slide below `S = 0.95`.
  - On each crucial position, compare **Production Chosen Move** against **Oracle / Ground-Truth Best Move** (wide deep `wide_d2_32x8` / `wide_d3_32x8x4` + 12-stream 25-piece CRN real-DAS survival playouts over distinct candidate moves).
  - Run counterfactual diagnosis across breadth/diversity, `stageShift`, static/`exp1` DAS penalties, and $\lambda$, and log the complete blunder-taxonomy table in Section 5.2.

### Phase 2 — Test Autopsy-Driven Search, Breadth, $\lambda$, & DAS Penalty Hypotheses (~95 min; Cumulative: ~140 min)
*(All screened on 100 paired games `seeds 800,000–800,099` at `depth=1, b1=12` [~7.9m/arm] or `depth=2, b1=12x4` [~18.6m/arm] as appropriate.)*
- [x] **Step 2.1 (~35 min): $\lambda$ & Static DAS Penalty Refinement:** Tested L18-only higher $\lambda$ (`14/7` at `d1` and `d2`), height-gated high-stack DAS penalty (`−0.030@H10`), and full U-curve (`0.000`, `−0.007`, `−0.035`, `−0.055`).
- [x] **Step 2.2 (~35 min): Search Breadth, Per-`firstPlacement` Diversity Cap, & `exp1` DAS Loss Map:** Tested `mpf1 ∈ {1, 2}`, `b1=24 mpf1=2`, `disableStageShift`, and `exp1K=1`.
- [x] **Step 2.3 (~25 min): Autopsy-Discovered Mechanisms:** Tested isolated `alignNnbDasPenaltyLambda`, smooth quadratic/cubic concave risk curves (`cExtra=10, p=2` and `cExtra=18, p=3`), and Level 18→19 transition physics blending (`trans=8`).

### Phase 3 — Anti-Overfit Fresh-Seed Validation at `depth=2, b1=12x4` + Depth Scaling Check (~75 min; Cumulative: ~215 min)
- [x] **Step 3.1 (~40 min):** Paired 100-game shootout on **fresh unseen seeds `810,000–810,099`** at `depth=2, b1=12x4` (`d2_base` vs. `d2_c10p2_t8`, `task-313`), plus `d1_base` 100-game fresh-seed control (`task-324`).
- [x] **Step 3.2 (Skipped — no runtime winner cleared Step 3.1):** Cross-discipline regression sweep skipped after `d2_c10p2_t8` failed to beat baseline on fresh seeds (`−16.8k`; 200-game combined `+3.7k ± 16.0k`, tie).

### Phase 4 — Clean Closeout (~15 min)
- [x] **Step 4.1:** Reverted all experimental `LeafSearchTuning` edits from `src/backend/` back to pristine `HEAD`, archived harnesses/patch in session scratch, verified `-Wall -Wextra -Werror` and full 98/98 unit tests (136,219 assertions).
- [x] **Step 4.2 (N/A — no production diff to ship):** Mandatory 3-reviewer gate & `depth=4, 160ms` ship confirmation not needed with zero `src/backend/` diff.
- [x] **Step 4.4:** Recorded all 7 jobs ≥ 5 min on [time_estimation.md](../time_estimation.md), finalized Section 5 blunder taxonomy & pivot recommendation, and stopped `caffeinate`.

---

## 4. Experiment Log & Autopsy Findings

*(Populated continuously as each phase completes.)*

### Phase 1.1 — Sweep 1A (`das_qt8_18f`, `depth=1, b1=12`, 100 Paired Games, Seeds `800,000–800,099`, `task-122`, 39.8m vs. 39.3m est — Merit)

| Arm | `λ_L18 / λ_L19` | `dasPen` (max @ ch ≤ 5) | `exp1K` | Mean ± SE | Median | SurvMean | Goal % | TRT | Deaths `[<130/130–169/170–199/200–226/227+]` | Paired vs. `base` | Move ms / Wall |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `base` | 7.0 / 7.0 | −0.07 Teq | 0 | **1,181,454 ± 14,611** | **1,212,400** | **1,217,170** | 90.0% | 77.9% | `[2/1/2/5/0]` | *(baseline)* | 16.3 ms / 472.5s |
| `lam_14_10` | 14.0 / 10.0 | −0.07 Teq | 0 | 1,165,335 ± 13,520 | 1,192,710 | 1,200,542 | 90.0% | 76.8% | `[1/2/5/1/1]` | −16,118 ± 15,880 (`z = −1.02`, 45/55) | 16.8 ms / 486.0s |
| `lam_20_12` | 20.0 / 12.0 | −0.07 Teq | 0 | 1,165,362 ± 12,983 | 1,195,200 | 1,199,071 | **91.0%** | 76.4% | `[0/5/2/2/0]` | −16,091 ± 16,278 (`z = −0.99`, 42/58) | 16.8 ms / 483.5s |
| `das_035` | 7.0 / 7.0 | −0.35 Teq | 0 | 1,160,009 ± 20,764 | 1,210,730 | 1,213,334 | 89.0% | 78.1% | `[3/3/1/4/0]` | −21,445 ± 23,934 (`z = −0.90`, 48/49/3) | 16.7 ms / 474.7s |
| `das_055` | 7.0 / 7.0 | −0.55 Teq | 0 | 1,136,447 ± 22,367 | 1,200,690 | 1,207,060 | 84.0% | 77.6% | `[3/6/2/5/0]` | −45,007 ± 23,783 (`z = −1.89`, 39/60/1) | 16.7 ms / 470.5s |

*Takeaway from Sweep 1A:* Every naive global increase hurt score (−16k to −45k). Raising `λ_L18` eliminated Level 18 deaths (`2 → 1 → 0`), whereas raising `λ_L19` burned TRT without helping L19 survival; raising flat `thirdPieceDasPenalty` everywhere (`−0.07 → −0.35 → −0.55`) *increased* deaths (`10 → 11 → 16`) by distorting low/safe board placements to chase wall-charging. Proceeding directly to crucial-position autopsy (`autopsy_das_18f.cpp`).

### Phase 1.2 — Crucial-Position Autopsy on All 10 Death Games (`task-166`, 8.4m vs. 8.0m est — Merit)

Autopsied all 10 death games of `das_qt8_18f` (`depth=1, b1=12`, seeds `800,000–800,099`: `800010` L18 98L, `800011` L25 194L, `800021` L26 203L, `800022` L23 175L, `800027` L26 207L, `800042` L27 219L, `800049` L19 133L, `800065` L26 205L, `800069` L18 123L, `800081` L28 224L). Three concrete structural mechanisms surfaced immediately:

1. **Severe `firstPlacement` Diversity Starvation in `evaluatePossibilitiesExpectimax`:** Across almost every pivotal death move, a single `firstPlacement` hogged **4 to 10 out of the `b1 = 12` Stage-1 slots**, leaving only **3–6 distinct `firstPlacement` keys** (out of 16–34 legal keys!) evaluated at Stage 1 — starving the rest at Stage 0 (`eval0`) + `stageShift` penalty. Concrete rescue example: on `seed=800081 mv=584` (L28 224L, `H=15, 4 holes`, `keys@stg>=1 = 5/33, maxShare = 5`), `base` picked `2|-1|8` (`das=0`, **0.0% CRN survival, 2.0 pcs**), whereas wider search (`wide_d2_32x8` / `wide_d3_32x8x4`) and higher/exp1 DAS penalties all immediately picked `1|0|7` (`das=15`, **41.7% CRN survival, 5.0 pcs**!).
2. **`usedNoNextBoxPath` (`phAdj == 0`) 2×–3.57× $\lambda$ Mismatch Between `lockValues` and `dasPenalty`:** On high stacks (`H = 12–18`), 30%–50% of moves have **zero adjustable phantoms** (`phAdj = 0/N`, e.g., `800069 mv=334` L18 `lock = 20.66`, `800042 mv=570` L27 `lock = 9.66`). In that branch, `getLockValueLookupNoNextBoxWithFirstMoves` evaluates `lockValues` at NNB `λ` (**25.0** on L18, **14.0** on L19), while `getDasPenaltyMapsWithFirstMoves` hardcoded `hasNextBox = true` (`λ = 7.0`), under-scaling survival-driven DAS penalties by **3.57× on L18** and **2.0× on L19**.
3. **Late-Crisis Irreducibility vs. Earlier Onset:** Once games reached `H >= 15` with `2–4 holes` (`S <= 0.30`), most moves were already forced/unrecoverable under every counterfactual (`CRN_surv25 = 0%`). Conversely, at `H = 11–14` (`S = 0.45–0.85`), wide alternatives (`wideAlt`) sometimes achieved higher real-DAS CRN survival (`800022 mv=462`: 33.3% vs 16.7%; `800081 mv=583`: 41.7% vs 16.7%) even when every `leafValue_1` counterfactual agreed with `base` — quantifying a genuine tapper-vs-DAS `leafValue_1` evaluation gap alongside the fixable search/diversity/DAS bugs.

### Phase 2 — Autopsy-Driven Search, Breadth, Diversity & DAS Sweeps

#### Sweep 2A (`das_qt8_18f`, `depth=1, b1=12`, 100 Paired Games, Seeds `800,000–800,099`, `task-197`, 56.7m vs. 47.7m est — +18.9% Merit)

| Arm | Setting | Mean ± SE | Median | SurvMean | Goal % | TRT | Deaths `[<130/130–169/170–199/200–226/227+]` | Paired vs. `base` | Move ms / Wall |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| `base` | prod defaults (`7/7`, `−0.07`, `mpf=0`) | **1,181,454 ± 14,611** | 1,212,400 | 1,217,170 | **90.0%** | 77.9% | `[2/1/2/5/0]` | *(baseline)* | 15.5 ms / 447.3s |
| `mpf1_1` | `mpf1 = 1` (max 1 slot / `firstPlacement`) | 1,173,621 ± 18,370 | **1,217,670** | **1,222,250** | **90.0%** | **78.5%** | `[2/3/3/2/0]` | −7,832 ± 18,493 (`z = −0.42`, **56/43/1**) | 15.7 ms / 448.8s |
| `mpf1_2` | `mpf1 = 2` | 1,159,883 ± 17,797 | 1,209,310 | 1,222,408 | 84.0% | 78.2% | `[2/5/2/7/0]` | −21,571 ± 13,526 (`z = −1.59`, 25/37/38) | 15.6 ms / 442.2s |
| `noshift` | disable `stageShift` | 1,169,995 ± 18,209 | 1,212,750 | 1,219,832 | 88.0% | 78.1% | `[3/1/4/4/0]` | −11,459 ± 12,070 (`z = −0.95`, 4/5/91) | 15.5 ms / 444.0s |
| `l18_14_align` | `L18=14, L19=7, align=1` | 1,178,097 ± 12,658 | 1,200,730 | 1,211,805 | 89.0% | 77.4% | `[1/1/5/2/2]` | −3,357 ± 16,166 (`z = −0.21`, 51/49/0) | 25.8 ms* / 751.2s |
| `hiDas_030` | `hiDas = −0.030@H10, align=1` | 1,144,497 ± 22,463 | 1,199,730 | 1,212,819 | 86.0% | 78.0% | `[4/3/3/4/0]` | −36,957 ± 24,636 (`z = −1.50`, 47/48/5) | 30.7 ms* / 861.1s |

*\*Arms 5–6 experienced external concurrent CPU load on the shared Mac, roughly doubling wall time.*

*Takeaways from Sweep 2A:*
- **Every static `thirdPieceDasPenalty` increase hurt (`−21k`, `−45k`, `−37k`), even when height-gated at `H >= 10`:** Real piece-2 reachability losses are already captured by `min(eval) - full(eval)` (−0.47 to −1.15 Teq in our autopsy); adding large static piece-3 penalties forces ugly board distortions on 8-high quicktap where low DAS is often still recoverable. Worth testing **zero/smaller** static `thirdPieceDasPenalty` (`0.0`) AND **`exp1` in the DAS loss map** (real piece-3 consequences without a flat hack!).
- **`stageShift` helps (+11.5k):** Keep `stageShift` ON.
- **`mpf1_1` boosted median (+5.3k), survivor mean (+5.1k), TRT (+0.6%), and head-to-head wins (56–43–1)** at zero latency cost — suggesting Stage-1 diversity genuinely helps move quality, while `b1 = 12` was too narrow to hold both multiple first placements and backup second placements.
- **Crucial depth anomaly:** `depth=1, b1=12` (15.5 ms/mv) already matched/beat `CPP-5`'s `depth=4, 160ms` (70 ms/mv: 1,179.2k, 86% goal, **5 L18 deaths**) on the exact same 100 seeds! Next: test **depth & breadth scaling** (`depth=1 b1=24`, `depth=2 b1=12x4`, `depth=2 b1=24x6 + mpf`, `exp1K=1`, and `dasPen=0.0`) plus **autopsy the `depth=2`/`depth=4` L18 deaths**.

#### Sweep 2B (`das_qt8_18f`, 100 Paired Games, Seeds `800,000–800,099`, `task-217`, 103.6m vs. 76.9m est — +34.7% Demerit due to external CPU load on Arm 6)

| Arm | Depth / Breadth | Setting | Mean ± SE | Median | SurvMean | Goal % | TRT | Deaths `[<130/130–169/170–199/200–226/227+]` | Paired vs. `d1_base` | Move ms / Wall |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| `d1_base` | `d=1, 12` | `7/7, −0.007` | **1,181,454 ± 14,611** | 1,212,400 | 1,217,170 | **90.0%** | 77.9% | `[2/1/2/5/0]` | *(baseline)* | 16.9 ms / 488.6s |
| `d1_das0` | `d=1, 12` | `dasPen = 0.000` | 1,169,738 ± 15,973 | 1,209,730 | 1,227,097 | 82.0% | 78.8% | `[1/6/3/8/0]` | −11,715 ± 18,527 (`z = −0.63`, 51/48/1) | 16.1 ms / 458.6s |
| `d1_exp1k1` | `d=1, 12` | `exp1K = 1` | 1,175,009 ± 15,346 | 1,210,000 | 1,217,245 | 88.0% | 78.1% | `[2/3/4/3/0]` | −6,444 ± 16,129 (`z = −0.40`, 42/38/20) | 26.8 ms / 770.7s |
| `d1_b24_mpf2` | `d=1, 24` | `mpf1 = 2` | 1,151,281 ± 19,955 | 1,210,390 | 1,225,319 | 82.0% | 78.2% | `[2/5/3/8/0]` | −30,173 ± 16,189 (`z = −1.86`, 30/34/36) | 29.5 ms / 837.2s |
| `d2_base` | `d=2, 12x4` | `7/7, −0.007` | 1,172,054 ± 20,801 | **1,226,980** | **1,239,886** | 86.0% | **79.9%** | `[4/3/5/2/0]` | −9,400 ± 20,992 (`z = −0.45`, **59/41/0**) | 40.8 ms / 1,157.5s |
| `d2_l18_14` | `d=2, 12x4` | `L18=14, L19=7, align=1` | 1,168,722 ± 17,178 | 1,209,210 | 1,223,217 | 87.0% | 78.4% | `[1/5/5/1/1]` | −12,731 ± 18,886 (`z = −0.67`, 53/47/0) | 87.3 ms* / 2,493.1s |

*Key scientific synthesis after 15 arms:*
1. **Static `thirdPieceDasPenalty` is U-shaped right around `−0.007`:** Both `0.000` (82% goal, −11.7k) and `−0.035 / −0.055` (89%/84% goal, −21.4k/−45.0k) lose to `−0.007` (90% goal, 1,181.5k).
2. **Deeper/wider search raises survivor scoring (+22.7k to +24.7k!) while *eroding* survival (`90% → 86%` at `d2`/`d4`, `90% → 82%` at `b1=24 mpf1=2`):** `d2_base` beats `d1_base` 59–41 head-to-head with **1,239.9k** survivor mean (79.9% TRT), yet drops overall mean because its deeper tapper-optimistic tree takes greedy risks that double Level 18 deaths (`2 → 4`) and early L19 deaths.
3. **Linear $\lambda$ cannot fix this without taxing safe boards:** Raising linear $\lambda$ on L18 (`7 → 14`) cut `d2` L18 deaths `4 → 1` but taxed safe boards (`S >= 0.95`) by −16.7k on survivor mean. A **concave / two-slope risk curve** (keeping slope `7.0` for safe `S >= S_thresh` so zero safe-board TRT is lost, and steepening the survival penalty strictly when `S < S_thresh`!) directly targets this tradeoff — next, run an early-onset (`n-25..n-1`) autopsy on `d2_base`'s deaths to verify exact onset `S` and test concave risk + finer `dasPen`!

#### Early-Onset `d2_base` Autopsy (`das_qt8_18f`, `depth=2 12x4`, 50 Games `800,000–800,049`, `task-247`, 10.75m vs. 11.0m est — −2.3% Merit)

Autopsied all 6 deaths (`800028` L22 169L, `800035` L18 119L, `800040` L20 144L, `800042` L23 175L, `800046` L24 186L, `800049` L19 135L) back to the first slide below `S = 0.95` (up to 24 moves before top-out). Three concrete, fixable smoking guns surfaced directly in the counterfactuals:

1. **Smoking Gun #1 — `usedNoNextBoxPath` (`phAdj == 0`) 2×–3.57× DAS-Penalty $\lambda$ Scale Bug (`src/backend/precompute.cpp:645`):**
   - Caught red-handed on **Death #5 (`seed=800046 mv=489`, L24 186L, `phAdj=0/8`)**: `base` chose `0|-1|9` (`das=0`, **16.7% CRN survival**) with `lock=12.990` (evaluated at NNB `λ=14`) and `dasPen=−2.562` (hardcoded at NB `λ=7` → half scale!) over THREE `das=15` moves (`0|3|4`, `0|4|4`, `0|1|5`, values `9.18 / 8.43 / 7.55`) that ALL had **100.0% CRN survival**! Fixing the scale (`dasPen ≈ −5.12`) drops `0|-1|9` to `~7.87 < 9.18` and immediately chooses the 100%-survivable wall-charged move.
   - Caught again on **Death #1 (`seed=800028 mv=438`, `phAdj=0/8`)**: `0|-1|6` (`das=0`, `12.210`, half-scaled `dasPen=−0.568`) beat `0|2|6` (`das=15`, `11.69`, 19.2 vs. 15.5 pcs) by only 0.52 — exact `λ=14` alignment flips it immediately.
   - Crucially, `alignNnbDasPenaltyLambda = true` (`align=1`) was never tested in isolation (previously bundled with linear `L18=14` or `hiDas=−0.030`).
2. **Smoking Gun #2 — Smooth Concave Risk Curve (`V(S,A) = λ·S + cExtra·(1 − (1−S)^p) + A`) Targets Risk Onset Without Taxing Safe Boards:**
   - On **Death #1 (`seed=800028 mv=437`, `S=0.915`, first slide below 0.95)**, `base` picked `1|5|9` (**66.7% CRN survival**), whereas higher $\lambda$ picked `1|6|10` (**100.0% CRN survival**).
   - Smooth concave utility preserves `U'(1.0) = λ` (zero TRT tax on clean boards where `S ≈ 1.0`), exact `V(0) = 0`, exact continuity at `postLines >= 230`, and steeper survival slope + Jensen variance aversion strictly when boards slip below `S ≈ 0.92`.
3. **Smoking Gun #3 — Level 18 → 19 Transition Blindness (`seed=800049 mv=338..349` at lines 127–129):**
   - `leafValue_1` uses Level 18 physics (`max5TapHeight = 11`) until a clear actually crosses line 130, so at line 127 it built to `H = 16` thinking `S = 0.91` right before gravity dropped to Level 19 (`max5TapHeight = 8`), dying 6 lines later. Smoothly blending L18/L19 physics over lines `[130 − N, 129]` (`transitionBlendLines = 8`) warns the engine before the transition cliff.

#### Sweep 3A — Concave Risk, Transition Blend & NNB-DAS Alignment (`das_qt8_18f`, `depth=2 12x4`, 100 Paired Games, Seeds `800,000–800,099`, `task-296`, 82.9m vs. 77.5m est — +7.0% Merit)

| Arm | Setting | Mean ± SE | Median | SurvMean | Goal % | TRT | Deaths `[<130/130–169/170–199/200–226/227+]` | Paired vs. `d2_base` | Move ms / Wall |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| `d2_base` | prod defaults (`7/7, −0.007`) | 1,172,054 ± 20,801 | 1,226,980 | **1,239,886** | 86.0% | **79.9%** | `[4/3/5/2/0]` | *(baseline)* | 37.0 ms / 1,049.5s |
| `d2_align` | `align = 1` only | 1,169,051 ± 20,833 | 1,224,970 | 1,236,650 | 86.0% | 79.7% | `[4/3/5/2/0]` | −3,003 ± 5,305 (`z = −0.57`, 1/5/94) | 41.0 ms / 1,164.0s |
| **`d2_c10p2`** | **`align=1, trans=8, cExtra=10, p=2`** | **1,196,213 ± 16,231** | **1,228,570** | 1,229,639 | **93.0%** | 79.1% | **`[1/3/1/2/0]`** | **+24,159 ± 25,153** (`z = +0.96`, 43/47/10) | 42.9 ms / 1,238.1s |
| `d2_c18p3` | `align=1, trans=8, cExtra=18, p=3` | 1,174,849 ± 21,387 | 1,222,950 | 1,231,824 | 90.0% | 79.4% | `[2/6/1/1/0]` | +2,796 ± 19,797 (`z = +0.14`, 42/33/25) | 53.0 ms / 1,515.1s |

*Takeaways from Sweep 3A:*
- **Breakthrough on `d2_c10p2`:** Halved deaths (`14 → 7`, **93.0% goal** vs. 86.0% base — matching/exceeding TB+NN Arm B's 92.6%), lifted overall mean **+24,159** to **1,196,213** (+17k above `CPP-5 d4_160ms`, +15.2k above TB+NN Arm B), raised **Median** (`1,227.0k → 1,228.6k`), and retained **79.1% TRT** and **1,229.6k** survivor mean.
- **Why quadratic (`p = 2, cExtra = 10`) beat cubic (`p = 3, cExtra = 18`):** Early-onset risk starts in `S ∈ [0.80, 0.95]`. Quadratic `p = 2` already raises slope from `7.0 → 9.0–11.0` in that onset window (catching trouble early), whereas cubic `p = 3` stays nearly flat (`7.1–7.5`) until `S < 0.75`, reacting too late (`[2/6/1/1/0]`).
- **Isolated `align = 1` had negligible/slightly negative impact** (`1/5/94`, −3,003), so we drop `align = 1` and validate clean `trans=8, cExtra=10, cPow=2` on 100 completely fresh unseen seeds (`810,000–810,099`) next.

#### Sweep 3B — Anti-Overfit Fresh-Seed Validation (`das_qt8_18f`, `depth=2 12x4`, 100 Paired Games, Seeds `810,000–810,099`, `task-313`, 40.1m vs. 39.0m est — +2.9% Merit)

| Arm | Setting | Mean ± SE | Median | SurvMean | Goal % | TRT | Deaths `[<130/130–169/170–199/200–226/227+]` | Paired vs. `d2_base` | Move ms / Wall |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| `d2_base` | prod defaults (`7/7, −0.007`) | **1,183,614 ± 17,644** | **1,232,860** | **1,237,505** | 86.0% | **79.8%** | `[1/4/5/4/0]` | *(baseline)* | 41.9 ms / 1,197.5s |
| `d2_c10p2_t8` | `trans=8, cExtra=10, p=2` | 1,166,843 ± 20,418 | 1,215,380 | 1,229,425 | **88.0%** | 79.1% | `[2/4/5/1/0]` | −16,771 ± 19,695 (`z = −0.85`, 42/52/6) | 42.6 ms / 1,210.3s |

*200-Game Combined Verdict (`800,000–800,099` + `810,000–810,099`):*
- `d2_base` (200g): **1,177,834 ± 13,640** | **86.0% goal** (86% & 86%) | **1,238.7k** SurvMean | **79.9% TRT**
- `d2_c10p2` (200g): **1,181,528 ± 13,040** (**+3,694 ± 16,000**, `z = +0.23`, statistical tie) | **90.5% goal** (93% & 88%, deaths cut `28 → 19`) | **1,229.5k** SurvMean (−9.2k) | **79.1% TRT**
- **Crucial Lesson (Why Fresh-Seed Validation Saved Us):** The `+24.2k` jump on `800k` did not replicate on `810k` (`−16.8k`). Across 200 games, quadratic concave risk (`cExtra=10, p=2`) genuinely raised killscreen survival (`86.0% → 90.5%`, −32% deaths), but its consistent `−8k to −10k` survivor-mean tax (`−0.75%` TRT) almost completely canceled the extra survival points, leaving overall score essentially unchanged (`+3.7k`, well inside noise). Do **not** ship unvalidated concave risk into production defaults!

---

## 5. Final 200-Game Depth Check, Complete 14/14 `d2_base` Blunder Taxonomy & Synthesis (`task-324`, 23.4m vs. 20.0m est — +16.9% Merit)

### 5.1 200-Game Paired Depth Comparison (`das_qt8_18f`, `800,000–800,099` + `810,000–810,099`)

| Depth / Config | `800k` (100g) | `810k` (100g) | **200-Game Combined Mean ± SE** | Combined Goal % | Combined SurvMean | Combined TRT |
|---|---:|---:|---:|---:|---:|---:|
| `d1_base` (`d=1, b1=12`, ~16.6 ms/mv) | 1,181,454 (90%) | 1,157,838 (86%) | **1,169,646 ± 12,800** | 88.0% (176/200) | 1,221.4k | 78.3% |
| `d2_base` (`d=2, 12x4`, ~39.5 ms/mv) | 1,172,054 (86%) | 1,183,614 (86%) | **1,177,834 ± 13,640** (+8.2k vs. `d1`) | 86.0% (172/200) | **1,238.7k** | **79.9%** |
| `d2_c10p2` (`cExtra=10, p=2, trans=8`) | 1,196,213 (93%) | 1,166,843 (88%) | **1,181,528 ± 13,040** (+3.7k vs. `d2`) | **90.5%** (181/200) | 1,229.5k | 79.1% |
| `CPP-5 d4_160ms` (`800k` only, 70 ms/mv) | 1,179,223 (86%) | *(not run)* | — | 86.0% (86/100) | 1,241.9k | 80.1% |

### 5.2 Complete 14/14 `d2_base` Death Blunder Taxonomy (`800,000–800,099`, `task-247` + `task-324`)

Across all 14 deaths of `d2_base` (`800028`, `800035`, `800040`, `800042`, `800046`, `800049`, `800056`, `800058`, `800065`, `800069`, `800070`, `800074`, `800076`, `800080`), the early-onset counterfactual + 12-stream 25-piece real-DAS CRN audit answers the core question (*"What is the true best move, and what would it have taken for `leafValue_1` to find and choose it?"*):

| Failure Mechanism | Share of Preventable Onset Blunders | Concrete Verified Examples (Real-DAS CRN Survival) | Could Any Runtime Knob Fix It Globally? |
|---|---:|---|---|
| **1. Irreducible tapper-vs-DAS `leafValue_1` eval gap (dominant cause)** | **~65% (majority of preventable deaths)** | `800080 mv=426` (`H=12, das=1→11`): all 7 counterfactuals picked `0|5|7` (**58.3%**) over `0|2|5` (**100.0%**, −0.47 Teq) & `0|3|9` (`das=16`, **91.7%**, −0.12 Teq). `800074 mv=34` (L18 3L): all 7 picked `0|-1|5` (**66.7%**) over `1|1|5` (`das=16`, **91.7%**, −0.18 Teq). `800058 mv=353` (`H=11, das=0`): all 7 picked `1|-2|9` (**75.0%**) over `0|1|9` (`das=16`, **91.7%**, −0.10 Teq). `800069 mv=318` (`H=14`): all 7 picked `1|1|4` (**16.7%**) over `0|2|3` (**58.3%**, −1.01 Teq). `800070 mv=252` (`H=15`): all 7 picked `1|6|7` (**75.0%**) over `0|3|3` (**91.7%**, −0.84 Teq). | **No.** Even `32x8x4` deep search, `exp1_k2` DAS maps, `−0.55` DAS penalties, and `λ=18/12` all agree with `BASE`. `leafValue_1` lacks DAS-charge awareness and overrates high-stack tapper-safe shapes (`S=0.91–0.96`) whose real DAS+QT 18f adjustability (`phAdj`) has collapsed. |
| **2. Survival-vs-TRT aggressiveness onset (`S ∈ [0.85, 0.95]`)** | **~20%** | `800028 mv=437` (`S=0.915`): `BASE` 66.7% vs. `lam_18_12` **100.0%**. `800069 mv=317` (L18 `H=15`): `BASE` 75.0% vs. `lam_18_12` **100.0%**. | **Pareto-neutral.** Concave risk (`cExtra=10, p=2`) cut 200g deaths `28 → 19` (**90.5% vs. 86.0%**), but its −9.2k survivor TRT tax canceled the gain (**+3.7k ± 16k**, tie). |
| **3. High-stack DAS penalty / search breadth rescues** | **~10%** | `800056 mv=451` (`H=13`): `BASE` (`das=0`, 41.7%) vs. `wide/lam` (50.0%) vs. `dasPen/exp1` (66.7%) vs. `wideAlt#1` (`das=15`, **75.0%**). `800080 mv=425`: `BASE` (`das=1`, 75.0%) vs. `dasPen/exp1` (`das=16`, **91.7%**). `800046 mv=489` (`phAdj=0`): `BASE` (`das=0`, 16.7%) vs. `das=15` (**100.0%**). | **No net gain globally.** Larger static `dasPen` (`−0.035/−0.055/−0.030@H10`) hurt −21k to −45k; `exp1K=1` hurt −6.4k; `align=1` was −3.0k (`1/5/94`); `b1=24 mpf1=2` hurt −30.2k. |
| **4. L18 → 19 transition cliff (`lines 125–129`)** | **~5% (1/14)** | `800049 mv=338..349` (stacked to `H=16` at line 127 under L18 physics, died 6 lines after L19 drop). | Marginal (<1 death/100g); bundled `trans=8` did not beat baseline on fresh seeds. |

### 5.3 Bottom Line for Morning Handoff
1. **Production `src/backend/` is already at the Pareto frontier for frozen `leafValue_1` on `das_qt8_18f` (~1,178k–1,182k across `d2`/`d4`, 79.9%–80.1% TRT, 1,240k survivor mean).** Across **20 tested runtime configurations (~2,200 paired games)** covering $\lambda$, concave risk curves, static & height-gated & `exp1` DAS penalties, NNB-DAS $\lambda$ alignment, L18→19 transition blending, per-`firstPlacement` diversity caps, `stageShift`, and search breadth/depth, **no runtime change cleared +10k (or even +5k) on 200-game fresh-seed validation**.
2. **All experimental `LeafSearchTuning` edits were cleanly reverted from `src/backend/`** (98/98 unit tests, 136,219 assertions passing; harness files and diff archived in the session `scratch/` directory).
3. **Clear recommendation — Pivot to a dedicated DAS+QT 18f RL NN tomorrow:** The autopsy proves that ~65% of preventable deaths stem directly from `leafValue_1` mis-ranking DAS-fragile high-stack states (`H = 11–15`, `S_tapper ≈ 0.91–0.96` vs. `S_DAS_real ≈ 0.58–0.75`) where the true 92–100% survivable move is already in the top 3–4 candidates and only needs accurate DAS-aware `(S, A)` evaluation (informed by the parallel thread's DAS-charge handling experiment). Once a DAS-aware NN lifts `das_qt8_18f` survival from 86% toward 94–96% without taxing its existing 1,240k survivor scoring, overall mean jumps into the **1,210k–1,225k+** tier (+30k–45k above both prod and TB+NN Arm B).
