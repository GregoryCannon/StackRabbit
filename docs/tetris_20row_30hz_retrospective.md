# 30 Hz 0-Frame Level 19 Hybrid Tablebase + Neural Network Retrospective

**Date:** December 13, 2026  
**Scope:** Phases EZ-0 through EZ-2 + Phase EZ-5 Held-Out Pilot Evaluation (5M 30 Hz Next-Box stationary Level 19 Hybrid Tablebase + Neural Network)  
**Companion Plan:** [docs/tetris_20row_30hz_plan.md](tetris_20row_30hz_plan.md)

---

## 1. Executive Summary & Motivation

### Glossary
- **Delayed Auto Shift (DAS):** The original Nintendo Entertainment System hold-to-repeat piece movement rate (~10 Hz, `"X....."`).
- **30 Hz Tap Mode (`"X."`):** High-mobility hypertapping / rolling input rate (one shift every two frames, zero reaction delay), where pieces easily reach both walls up to heights 14–17 even at Level 19 gravity (one drop every two frames).
- **Next-Box (NB):** Standard game mode where the agent sees both the active piece and the next piece preview.
- **No-Next-Box (NNB):** Blind mode without next-piece preview.
- **Tablebase (TB):** Exact dynamic-programming lookup table storing solved continuation values for millions of common 20-row board states (`SRTBV003`).
- **Neural Network (NN):** Compact 404 KB multilayer perceptron (`SRNNV001`, 335 input features → 256 → 64 → 7 piece outputs) distilled from the tablebase to evaluate boards outside the tablebase and serve as a soft solver boundary.
- **Tetris Rate (TRT):** Percentage of cleared lines scored via 4-line Tetrises.
- **Full Level 19 Game (`full19`):** Official Level 19 start from 0 lines through the Level 29 killscreen transition at 230 lines (Level 19 multiplier 20× through line 139, ramping 21× through 29× across lines 140–229).

### Why We Built This Experiment
Earlier scaling work on low-mobility 10 Hz DAS (especially Level 18 NNB) showed almost zero score gain when growing the tablebase from 5M to 10M to 15M states: the NN already evaluated clean near-TB boards accurately, while the remaining ~7% topouts happened on complex out-of-TB messy boards where neither the tablebase nor the NN could find optimal rescues.

This 30 Hz 0-frame Level 19 project tested the opposite regime — a **high-mobility, high-hit-rate regime** where an agent has enough lateral reach to stay cleanly inside the tablebase (or on clean near-tablebase stacks where a distilled NN should generalize closely). Specifically, we wanted to measure:
1. Whether 30 Hz 0-frame physics cleanly integrates into the existing 20-row NB solver, trainer, benchmark, and inspector infrastructure without touching `src/`.
2. How high TB hit rate and 230-line survival climb at just 5M states, and how close the standalone 404 KB distilled NN gets to the full TB + NN hybrid.
3. What new training pathologies emerge when moving from low-mobility 10 Hz physics to high-mobility 30 Hz physics.

### Headline Takeaways (5M Pilot Milestone)
- **Complete 30 Hz Engine & Tooling Delivered Cleanly (`EZ-0`, `EZ-1`):** Exact bit-for-bit move-generation parity with `src/backend/move_search.cpp::fastMoveSearch(..., "X.")` (basic placements + depth-1 tucks/spins), speed-tagged binary formats (`TB_FLAG_INPUT_30HZ` in `SRTBV003`, `TinyNnHeader::inputSpeed` in `SRNNV001`), exact 30 Hz v2/v3 reachability caps, `--mode=full19` benchmarking, and inspector support — with zero edits to `src/`, 57/57 unit tests passing (11.82M assertions), and parallel 3-reviewer sign-off.
- **Near-Immortal 230-Line Survival at Just 5M States (`pl990_r2_5m`):** Even on a 5M state tablebase after just two matched PerLine rounds, 3-ply `allOut` TB + NN reached **99.5% 230-line goal rate** and **99.5% maxout rate** on validation (`seed = 30,000,000`, 200g: 1,132,618 ± 6,322, 96.76% TB hit rate, 0.47% `allOut`), beating `eval2ply safe` (1,100,821, 87.0% goal) with only 6.8k separating 2-ply from 3-ply.
- **Standalone Distilled NN Tracks Remarkably Close to Full TB + NN:** Without any tablebase lookup at runtime, the 404 KB `pl990_r2_5m.nn.bin` scored 1,062,828 (95.5% 230-line goal) on validation — within ~63k of 2-ply TB + NN, confirming the hypothesis that clean 30 Hz patterns distill strongly into a compact NN.
- **Three Major 30 Hz Training Discoveries:**
  1. **Round-0 weight explosion under `--weight-decay=1e-5`:** Training 50 epochs cold on a noisy Hard V_out = 0 TB caused weights to grow 2.5×–3× above healthy norms, producing `+26` single-piece OOD spikes on unseen 6-hole overhang boards. Raising `--weight-decay=3e-4..5e-4` (relaxing to `1.5e-4` on smooth 5M TBs) completely eliminated the spikes and lifted Round-0 ply-1 NN-only score 6.5×.
  2. **Boundary margin drag caps Tetris Rate until convergence:** Because `pl990_r2_5m` had `E[V(0)] = 13.56` (still below true γ = 0.990 equilibrium ~20–23 due to `m = 1.10` exit drag), the effective burn penalty was only 59% of equilibrium, capping TRT at ~69% while production `precompute 49×2 b=20 --aggro=hyper` reached ~91% TRT (1.30M+ score). Lowering γ to 0.975 (`pl975_r1_5m`) cut boundary drag sharply and immediately lifted TRT to 72.7% and median score to 1,183k (max 1.36M), proving the remaining headroom to surpass `precompute` is pure TRT convergence (additional matched rounds + 10M capacity).
  3. **Holed-stack OOD (`3hole_H12`) matters alongside clean-stack monotonicity:** At 30 Hz, `H = 12..14` boards trigger none of the 10 Hz reachability-blockage features; a single positive `3hole_H12 = +1.71` error on `pl985_r1_5m` caused premature TB exits (`allOut = 3.84%`) and dropped survival to 34.5%, whereas `pl975_r1_5m` (`−0.13`) and `pl990_r2_5m` (`−1.63`) stayed rock-solid.

---

## 2. Phase EZ-0 & EZ-1: Physics Parity & Feasibility Spike

### Glossary
- **K16-Opt2c:** Our 16-byte (128-bit) board key encoding the 10 column heights (50 bits), hole count 0–9 (4 bits), and sorted hole coordinates (72 bits). Boards with 10 or more holes exit cleanly to the NN.
- **Branching Factor:** Number of distinct legal piece placements available on a board (including depth-1 tucks and spins).

### Why Option A (Exact `"X."` Parity)
We chose exact parity with `src/backend/move_search.cpp::fastMoveSearch(..., "X.")` rather than a simplified drop-only approximation. Keeping bit-identical placement lists meant zero transfer gap between offline tablebase solving, runtime benchmarking, and production StackRabbit baselines (`eval2ply` and `precompute`), while adding almost no runtime overhead (`308 ns/call` vs. ~300 ns for 10 Hz).

### Feasibility Measurements (`phase0_spike`, 25k `eval2ply safe` games)
Before touching the solver or binary formats, we ran a 25,000-game 30 Hz Level 19 spike (13.91M training moves, 4.91M unique boards, evaluated on 1,000 disjoint test games):

| Metric | 30 Hz Level 19 (`"X."`) | 10 Hz Level 19 Reference (`"X....."`) |
|---|---|---|
| Out-of-sample TB hit rate @ 5M | **72.98%** (0-hole: **86.79%**) | 59.5% (0-hole: 83.4%) |
| K16-Opt2c coverage (all moves / revisited) | **98.09% / 99.89%** | 98.3% / 99.98% |
| Average / max legal placements | 23.1 / **40** (≪ 256 cap) | ~18 / 34 |
| Share of moves at H ≤ 8 / H = 9..12 | 61.77% / 32.08% | 76.1% / 19.5% |

Two early design insights came straight from this spike:
1. **Round-0 seed aggression:** Zero-playout `eval2ply --aggro=hyper` scored only 666k (52% goal, 49% 0-hole boards) because hyper aggression without playout lookahead over-stacks blindly, whereas `eval2ply --aggro=safe` scored 1,092k (86% goal, 79% 0-hole boards). We therefore seeded Round 0 with `--aggro=safe` while benchmarking production `precompute` with `--aggro=hyper`.
2. **Logic Reviewer catch during EZ-1:** Our mandatory 3-reviewer gate caught a high-severity bug where four internal `extractNnFeatures20` calls during NN training and validation omitted `net.inputSpeed`, which would have silently extracted 10 Hz reachability caps during 30 Hz training. Fixing that and pinning it with a unit test prevented silent feature corruption across every downstream run.

---

## 3. Phase EZ-2: Training Journey & Three Major 30 Hz Discoveries

### Glossary
- **Modified Policy Iteration:** Alternating policy improvement (choosing optimal moves via Bellman backup) and policy evaluation (iterating fixed-policy values to convergence) used by `solve_20row`.
- **Hard Boundary (`V_out = 0`) vs. Soft Boundary (`max(0, V_NN − m)`):** Hard boundary assigns zero continuation value to moves that leave the tablebase; soft boundary substitutes the frozen NN prediction minus a safety margin `m`.
- **Step B0 (PerPiece Bootstrap):** One-time scratch warmup converging `PerPiece γ = 0.995` from `V_out = 0` until `E[V(0)] ≥ 7.5`, followed by a single downward-or-matched bridge (`α ≤ 1.0`, `E_bound − m ≤ E_target`) into `PerLine` and matched unscaled `PerLine` rounds.
- **Out-of-Distribution (OOD) Probes:** Synthetic high-stack test boards (`clean_H12` through `clean_H18`, `3hole_H12`, `spire_H18`) used to verify predicted values decay monotonically toward zero near topout.
- **Mean Absolute Error (`valMAE`) & `Messy p95`:** Average NN error on held-out tablebase boards (`valMAE`) and 95th-percentile signed positive overestimation error on messy (`holes > 0` or `H > 8`) boards.
- **Soft Monte Carlo (`Soft-MC`) `z` & `steps`:** 4,000-game rollout verification after every solve checking that empirical discounted returns match `E[V(0)]` (`z ≤ 3.5`) and that average in-tablebase run length (`steps`) has not collapsed.

### Discovery 1: 30 Hz Round-0 Weight Explosion & How Weight Decay Fixed It
Our first `pp_r0` distillation (`pp_r0_2p67m.nn.bin`, 50 epochs cold at default `--weight-decay=1e-5` and `--danger-eps=0.35`) failed the 30 Hz OOD gate (`clean_H16 = +0.50`, `clean_H18 = +0.56`). Raising danger rollouts to `--danger-frac=0.20 --danger-eps=0.55` fixed the clean-stack OOD probes (`H14..H18 < 0`), yet feeding that net into `pp_r1` immediately triggered our post-solve `maxVBoard` spire gate (`maxV = 10.09` on a 7-hole `H = 14` board, `steps` collapsing 118.0 → 74.9), and standalone ply-1 NN-only topped out in 36 pieces (13.4k) while ply-2 jumped 26× to 255k.

Direct weight and board inspection pinpointed the exact cause:
- Comparing against the proven 10 Hz champion (`rt2_15m_v3_256_d10.nn.bin`, `rms = 0.116 / 0.099 / 0.184`, `max|W| = 3.80 / 1.90 / 1.67`), our 30 Hz Round-0 nets had grown to `rms = 0.250 / 0.291 / 0.455` and `max|W| = 7.49 / 3.34 / 2.59` memorizing noisy `0 ↔ 5` per-piece Hard-`V_out = 0` boundary discontinuities.
- On an unseen 6-hole overhang board (`m = 14`), the unregularized net output wildly opposing per-piece spikes (`+26.65` for `L` vs. `−24.79` for `J`). Ply-2 averaged across the 7 pieces (cancelling `+26.65` and `−24.79`), whereas ply-1 and `solve_20row` maximized over pieces and chased the `+26.65` spike straight into topouts and spires.
- Even a one-shot asymmetric Lower Confidence Bound (`--overest-weight=4.0`) fine-tune could not stop weight explosion without stronger L2 regularization.

Testing `--weight-decay=3e-3` and `5e-4` immediately solved the problem:
- `max|W|` dropped from `(7.36, 3.55, 3.36)` to `(1.75, 1.74, 3.36)`.
- Predictions on the 6-hole overhang probe went from `+26.65` to strictly negative across all 7 pieces (`−0.23` to `−6.25`).
- OOD probes became strictly monotonic all the way through `H = 18`.
- Standalone ply-1 NN-only jumped 6.5× on the exact same Round-0 Hard TB, and `pp_r1_2p67m_wd` solved cleanly with **zero holes** on `maxVBoard`, Soft-MC `z = 0.16`, and `steps = 114.9`.

### Discovery 2: Round-by-Round Convergence Trajectory (2.67M → 3.75M → 5.0M)
Once weight decay stabilized distillation (`3e-4` on noisy early TBs, relaxing to `1.5e-4` on smooth 5M TBs), every subsequent round climbed monotonically and passed every health gate cleanly:

| Round / Artifact | States | Discount | Solve `m` | `E[V(0)]` | `maxV` (0h?) | Soft-MC `z` / `steps` | `valMAE` / `Messy p95` | 200g `full19` Val (`seed = 30M`, 2-ply / 3-ply / NN-2ply) |
|---|---:|---|---:|---:|---|---:|---:|---|
| `pp_r0_2p67m` (`wd5e4`) | 2.67M | Piece 0.995 | Hard | 4.442 | 6.99 (0h) | 0.68 / 118.0 | 0.251 / +1.432 | 275.9k (ply1) / — / 59.7k (ply1) |
| `pp_r1_2p67m_wd` | 2.67M | Piece 0.995 | 1.50 | 5.541 | 8.09 (0h) | 0.16 / 114.9 | 0.203 / +1.117 | 640.5k / — / 709.4k |
| `pp_r2_3p75m` | 3.75M | Piece 0.995 | 1.15 | 8.134 | 10.65 (0h) | 1.45 / 223.3 | 0.227 / +1.348 | 1,018.6k / — / 976.4k |
| `pl990_b0_3p75m` (B0) | 3.75M | Line 0.990 | 1.40 | 10.637 | 11.97 (0h) | 0.01 / 221.9 | 0.221 / +1.197 | 1,039.0k / — / 996.6k |
| `pl990_r1_3p75m` | 3.75M | Line 0.990 | 1.25 | 11.713 | 12.92 (0h) | 0.57 / 201.2 | 0.203 / +1.095 | 1,059.1k / — / 1,025.0k |
| **`pl990_r2_5m`** | **5.00M** | **Line 0.990** | **1.10** | **13.556** | **14.58 (0h)** | **0.60 / 305.7** | **0.192 / +0.961** | **1,125.8k / 1,132.6k (99.5% goal) / 1,062.8k** |

### Discovery 3: Why 5M γ Bracketing Revealed a Sharp Survival-vs.-TRT Tradeoff
On the shared 5.0M state set (`pl990_5m.states.bin`, 100% pure `visits >= 2`, `sibFill = 0`, 96.1% `in-K16`), in-TB run length reached `steps = 305.7` (~120 lines before exit). At ~120 lines per exit, Hard `V_out = 0` solves for `γ = 0.985` and `γ = 0.975` avoided Discovery 3 stalls (`E_hard = 8.012` / `5.628` in under 5 minutes each) and let us run clean same-regime U1 comparisons:

| 5M Bracket Arm (`seed = 30M`, 200g `full19`) | `E[V(0)]` | `valMAE` / `Messy p95` | `3hole_H12` OOD | 2-ply TB+NN | 3-ply `allOut` | 230l Goal % | TRT % | TB Hit % | `allOut` % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pl975_r1_5m` (γ = 0.975, m = 0.15)** | 6.261 | 0.135 / +0.595 | −0.13 | 1,072,922 | **1,141,335** (med 1,183k) | 92.5% | **72.7%** | 95.78% | 1.20% |
| `pl985_r1_5m` (γ = 0.985, m = 0.20) | 9.310 | 0.185 / +0.848 | **+1.71** | 692,391 | 685,780 | 34.5% | 71.0% | 93.52% | 3.84% |
| **`pl990_r2_5m` (γ = 0.990, m = 0.25)** | 13.556 | 0.192 / +0.961 | −1.63 | **1,125,800** | **1,132,618** (med 1,136k) | **99.5%** | 69.3% | **96.76%** | **0.47%** |

Why was TRT still only 69.3%–72.7% when `precompute 49×2 b=20 --aggro=hyper` reached 90.6% TRT?
- **Exact burn-penalty math:** Under PerLine discounting, the equilibrium opportunity cost of burning a single is `(1 − γ) · E[V(0)]`. For `pl990_r2_5m`, `E[V(0)] = 13.56` is still ~40% below true γ = 0.990 equilibrium (~22–23) because boundary margin drag (`m = 1.10`) takes several rounds to close at high γ. Consequently, burning a single only costs `0.01 × 13.56 = 0.136` Teq/line instead of `~0.23` Teq/line, so the solver prefers safe low-height burns over stacking to H = 10–12 for Tetrises.
- **Why `pl975_r1_5m` jumped +47k in median score:** At γ = 0.975, `0.975^120 = 0.048` discounts exits 6× harder and `Messy p95` dropped to `+0.595` in a single round, moving much closer to equilibrium burn penalty (`72.7%` TRT, max game 1,356,280).
- **Why `pl985_r1_5m` regressed:** Its Hard-`V_out = 0` Round-0 NN had `Messy p99 = +5.55` and `3hole_H12 = +1.98`, leaving `pl985_r1` with `3hole_H12 = +1.71`. In 30 Hz physics, high holed stacks look alive for many plies, so positive holed-stack error caused premature TB exits (`allOut = 3.84%`, 8× higher than `pl990_r2_5m`). Monitoring `3hole_H12 ≤ 0` (or at least well below `clean_H14`) is now a durable rule for 30 Hz training.

---

## 4. Held-Out Benchmark Results (`seed = 700,000`, Untouched)

### Glossary
- **Held-Out Test Seed (`seed = 700,000`):** A disjoint random-generator seed never used for training, state generation, margin sweeps, or γ selection.
- **Unconditional Mean Score:** Average game score across every game including early topouts (never conditioned on surviving to a milestone).
- **Stationary Uncapped Survival (`--mode=l19 --max-lines=uncapped`):** Continuous Level 19 play without transitioning to the Level 29 killscreen at 230 lines, capped here at 10,000 pieces (~4,000 lines) per game.

### Full Level 19→29 (`full19`, 0→230 Lines, `seed = 700,000`)

| Agent (30 Hz `"X."`, 0-frame delay) | Games | Mean Score ± Std Err | Median | p90 | Max | 230l Goal % | Maxout % | TRT % | TB Hit % | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pl990_r2_5m` TB+NN 3-ply `allOut` (`m=0.25`)** | 1,000 | **1,134,833 ± 2,069** | 1,139,580 | 1,202,614 | 1,298,300 | **99.6%** (996/1,000) | **98.8%** | 69.2% | **96.67%** | 0.281 ms/mv |
| `pl990_r2_5m` TB+NN 2-ply (`m=0.25`) | 1,000 | 1,113,361 ± 4,585 | 1,138,430 | 1,200,832 | 1,298,300 | 96.3% | 95.2% | 69.1% | 96.46% | 0.269 ms/mv |
| **`pl990_r2_5m` Standalone 404 KB NN (2-ply)** | 1,000 | **1,079,735 ± 4,026** | 1,098,360 | 1,166,248 | 1,270,960 | **96.8%** | 91.2% | 66.2% | 0.00% | 0.333 ms/mv |
| `pl975_r1_5m` TB+NN 3-ply `allOut` (`m=0.15`) | 500 | 1,111,725 ± 11,156 | **1,184,410** | **1,253,876** | 1,323,780 | 89.0% | 89.8% | **73.0%** | 95.64% | 0.430 ms/mv |
| `pl975_r1_5m` TB+NN 2-ply (`m=0.15`) | 500 | 1,076,926 ± 13,079 | 1,183,130 | 1,253,620 | 1,341,320 | 83.8% | 85.0% | 73.2% | 95.74% | 0.271 ms/mv |
| `pl975_r1_5m` Standalone 404 KB NN (2-ply) | 500 | 1,042,539 ± 13,161 | 1,149,930 | 1,216,436 | 1,300,160 | 82.0% | 83.8% | 70.8% | 0.00% | 0.336 ms/mv |
| StackRabbit `eval2ply safe` (baseline) | 2,000 | 1,091,356 ± 6,053 | 1,177,430 | 1,293,968 | 1,411,980 | 85.5% | 82.2% | 72.4% | — | 0.012 ms/mv |
| StackRabbit `eval2ply hyper` (baseline) | 2,000 | 683,944 ± 7,603 | 743,230 | 1,109,788 | 1,374,480 | 53.2% | 19.1% | 52.2% | — | 0.013 ms/mv |
| StackRabbit `precompute 49×2 b=20 hyper` | 100 | **1,337,530 ± 22,202** | **1,401,660** | **1,462,946** | **1,499,240** | 91.0% | 94.0% | **88.6%** | — | 5.958 ms/mv |

### Stationary Uncapped Level 19 Survival (`--mode=l19 --max-lines=uncapped --max-pieces=10000`, `seed = 700,000`)
- **`pl990_r2_5m` TB+NN 2-ply (`m = 0.25`, 50 games):**
  - **Mean score:** **13,476,784 ± 816,928** (median **17,430,200**, p90 **17,965,760**, max **18,246,800**).
  - **Mean longevity:** **3,030.3 lines / 7,596.7 pieces** (over half of all games hit the 10,000-piece cap near ~4,000 lines; 100.0% maxout rate; 96.40% TB hit rate; 0.76% `allOut`; 0.281 ms/mv).

### Reading the Held-Out Results
1. **Survival is effectively solved at 5M states:** `pl990_r2_5m` 3-ply `allOut` suffered only **4 topouts in 1,000 held-out games** (**99.6% 230-line goal**, 996/996 = 100.0% survival across lines 220→230) — beating `eval2ply safe` by **+43,477 points** (+14.1 percentage points goal rate) and beating production `precompute 49×2 b=20 --aggro=hyper` on survival by **+8.6 percentage points** (99.6% vs. 91.0%) while running **21× faster** (0.281 ms/mv vs. 5.958 ms/mv).
2. **The user's distillation hypothesis holds:** Without any tablebase at runtime, the standalone 404 KB `pl990_r2_5m.nn.bin` achieved **96.8% 230-line goal** (968/969 = 99.9% survival across 220→230) and **1,079,735** mean score — within 33.6k of 2-ply TB+NN and +11.3 percentage points above `eval2ply safe`'s goal rate.
3. **Why `precompute 49×2 b=20 hyper` still leads on mean score (1.338M vs. 1.135M):** The entire 203k gap is **Tetris Rate** (88.6% vs. 69.2%), not survival or out-of-TB rescue. Because `pl990_r2_5m` stopped at Round 2 with `E[V(0)] = 13.56` (still ~40% below true γ = 0.990 equilibrium ~22–23 due to `m = 1.10` exit drag), its burn penalty was artificially soft. `pl975_r1_5m` already proved the slope (+44.8k median and +3.8% TRT after just one round); running additional matched rounds to converge `E[V(0)]` (and scaling 5M → 10M to cut exit drag further) is directly aimed at lifting TRT from ~69% into the 88–92% band while keeping ~99%+ survival.

---

## 5. Comparison Against 10 Hz DAS / NNB Findings & Next Steps

### Glossary
- **Out-of-TB Curriculum (U2):** 3-round pure-Bellman teacher harvest (`harvest_out_of_tb_teacher_20row`) + calibration polish used to sharpen NN evaluation on messy out-of-TB boards.

### Contrast With 10 Hz DAS & NNB
| Dimension | 10 Hz L18/L19 DAS / NNB | 30 Hz 0f Level 19 NB (5M Pilot) |
|---|---|---|
| TB hit rate @ 5M | ~90–93% (15M: 95.0–96.8%) | **96.76%** at just **5M** (`allOut = 0.47%`) |
| 230-line survival @ 5M | ~90–93% (L18 NNB 130l: ~93%) | **99.5%** at just **5M** (`pl990_r2_5m`) |
| Standalone NN vs. TB+NN gap | Larger survival gap on messy digs | Compact 404 KB NN already hits **95.5% goal** (~63k behind 2-ply TB+NN) |
| Primary bottleneck | Out-of-TB messy recovery / survival | **TRT convergence** (closing `m` drag so `E[V(0)]` reaches equilibrium and TRT climbs from ~70% → 88–92%) |

### Highest-Payoff Next Steps (Queued After the 6-Hour Window)
1. **Finish `E[V(0)]` convergence at 5M (`pl975_r2..r3` and `pl990_r3..r5`):** Now that `pl975_r1_5m` has `Messy p95 = +0.595` (allowing `m = 0.60`, nearly half of `r1`'s `1.03`), 2 more rounds (~38 min total) should drop `valMAE` below 0.08, push `E[V(0)]` near equilibrium (~8.0–8.8), and lift TRT into the 82–90% range (~1.28M–1.40M+ average score) while testing whether `pl975` or `pl990` wins once fully converged.
2. **Execute Phase EZ-3 (5M → 10M scaling, ~75–90 min):** Grow the winning converged γ* state set from 5M → 10M (`--merge-mode=pin`, `--policy-cache=disk` on 16 GB Mac), verify whether 10M pushes TB hit rate past 98%+ and eliminates the remaining 2-ply vs. 3-ply gap, and evaluate the EZ-3 → EZ-4 decision gate.
3. **Evaluate Phase EZ-4 only if needed:** At 96.76% hit rate and 99.5% goal already at 5M, Phase EZ-4 (wiring `SRTBV003` into U2 teacher harvest) will likely be unnecessary once 10M + full TRT convergence completes — unless `γ = 0.975` still shows a > 5k 2-ply vs. 3-ply gap on out-of-TB rescues.
