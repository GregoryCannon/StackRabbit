# 30 Hz 0-Frame Level 19 Hybrid Tablebase + Neural Network Retrospective

**Date:** December 14, 2026  
**Scope:** Phases EZ-0 through EZ-2, Phase EZ-4 (Out-of-TB Dig Curriculum, State Refresh, Exact Ply-2 `--out-tb2=1` Solver Breakthrough, and 4.7× Lossless Solver Optimization), and Phase EZ-5 5M Pilot Held-Out Evaluation  
**Companion Plan:** [docs/plans/completed_2026-12-13_tetris_20row_30hz_plan.md](completed_2026-12-13_tetris_20row_30hz_plan.md)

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

### Headline Takeaways (Through Phase EZ-4 at 5M States)
- **Complete 30 Hz Engine & Tooling Delivered Cleanly (`EZ-0`, `EZ-1`):** Exact bit-for-bit move-generation parity with `src/backend/move_search.cpp::fastMoveSearch(..., "X.")` (basic placements + depth-1 tucks/spins), speed-tagged binary formats (`TB_FLAG_INPUT_30HZ` in `SRTBV003`, `TinyNnHeader::inputSpeed` in `SRNNV001`), exact 30 Hz v2/v3 reachability caps, `--mode=full19` benchmarking, and inspector support — with zero edits to `src/`, 60/60 unit tests passing, and parallel 3-reviewer sign-offs.
- **600/600 Survival and 1,325.3k Mean Score at Just 5M States (`pl975_tb2_r6`):** Starting from the 5M pilot (`pl990_r2_5m` at 1,132.6k / 69.3% TRT), adding the out-of-TB dig curriculum (Section 6) and exact ply-2 `OUT → TB2` re-entry inside `solve_20row` (Section 7) lifted validation (`seed = 30,000,000`, 200g) to **1,325,307 ± 3,464** (**83.7% TRT**, max **1,438,480**, **200/200 survival**, 3,171 moves/s) — a **+192.7k** leap on the exact same 5M capacity.
- **Standalone 402 KB NN Beats Our Prior 5M TB + NN Hybrid:** Without any tablebase lookup at runtime, the 402 KB `pl975_tb2_r6_5m.nn.bin` scored **1,289,067 ± 3,731** (**200/200 [100.0%] 230-line survival**, 80.9% TRT, max 1,430,680) and **99.55% dig recovery** on 2,000 held-out crisis episodes — beating our prior 5M TB + NN hybrid (`pl975_ref_r5`, 1,272.6k) by +16.5k and validating the core distillation hypothesis for 30 Hz play.
- **Five Major 30 Hz Discoveries:**
  1. **Round-0 weight explosion under `--weight-decay=1e-5`:** Training 50 epochs cold on a noisy Hard V_out = 0 TB caused weights to grow 2.5×–3× above healthy norms, producing +26 single-piece OOD spikes on unseen 6-hole overhang boards. Raising `--weight-decay=3e-4..5e-4` (relaxing to `1.5e-4` on smooth 5M TBs) completely eliminated the spikes and lifted Round-0 ply-1 NN-only score 6.5×.
  2. **Dig curriculum makes γ = 0.975 immortal and retires γ = 0.990:** Running the 3-round pure-Bellman out-of-TB dig curriculum cut crisis topouts **51×** (33.5% → 0.65%, then 0.10% after state refresh), lifting γ = 0.975 to **100.0% 230-line survival** and dominating γ = 0.990 on every metric (+72.6k 2-ply, +90.3k NN-only, +5.2 pp TRT).
  3. **Exact ply-2 `--out-tb2=1` inside the solver eliminates the high-stack boundary-exit tax AND cuts NN error by 28%:** With a 1-ply boundary, any high-stack move stepping briefly out of the 5M TB paid `−0.34` even when ply 2 returned cleanly to the TB. Allowing exact ply-2 `OUT → TB2` re-entry inside `solve_20row` jumped `E[V(0)]` by **+0.774 Teq** (`7.48 → 8.26`) in a single solve, lifted 2-ply score **+53.8k** (TRT 79.6% → 83.7% at 100% survival), and smoothed boundary cliffs so strongly that `valMAE` plummeted **28%** (`0.0973 → 0.0701`) and `Messy p95` nearly halved (`+0.3314 → +0.1795`) on the exact same 5M boards.
  4. **Holed-stack OOD (`3hole_H12`) matters alongside clean-stack monotonicity:** At 30 Hz, H = 12..14 boards trigger none of the 10 Hz reachability-blockage features; a single positive `3hole_H12 = +1.71` error on `pl985_r1_5m` caused premature TB exits (`allOut = 3.84%`) and dropped survival to 34.5%.
  5. **4.73× lossless solver speedup via `(surface, numHoles)` Bloom filter + `lc == 0` fast path:** Profiling a 1% slice revealed 99.72% of ply-2 moves miss the TB and 97.9% clear zero lines (`lc == 0`). An opt-in L1-prefetched 8 MB `(surface, numHoles)` blocked Bloom filter in `FlatBoardIndex` plus a 10-instruction `lc == 0` column-span update cut 5M `[tb2]` refresh time from **23.5m → 4.98m (4.73×)** and regular ply-1 outer sweeps from **15.26s → 3.95s (3.86×)** with 100% bit-exact parity.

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

### Highest-Payoff Next Steps (Queued Next)
1. **Scale to 10M strict-popularity states (`--priority-mode=visits`, `--epsilon=0.02`) + `--out-tb2=1` (`M = 0.21`):** Now that the 402 KB NN already achieves 99.55% dig recovery, switching state selection from `nn-error` (which spent 47% of TB slots on holed boards) to strict popularity puts clean high-stack Tetris-ready boards into the 10M tablebase, while `ab9e9cb` cuts the 10M 2-refresh RAM solve (`~7.5 GiB`) to ~35–40 minutes. This will also measure how close ply-1 hit rate + ply-2 re-entry gets to 100% for evaluating full-game finite-horizon solving.
2. **Re-run untouched held-out `seed = 700,000` gate:** Compare the 5M `--out-tb2=1` champion (`pl975_tb2_r6`) and 10M strict-popularity successor head-to-head against production `precompute 49×2 b=20 --aggro=hyper` (1,337.5k, 91.0% goal, 88.6% TRT).

---

## 6. Phase EZ-4 (Steps 4.1–4.3): Dig Curriculum, Retiring γ = 0.990, and State Refresh

### Glossary
- **Out-of-TB Crisis Tiers (`T1`, `T2`, `T3`):** Categories of hard out-of-TB positions harvested by `harvest_out_of_tb_teacher_20row` — `T1` (`allOut` moves that re-enter TB on ply 2), `T2` (double-miss boards that re-enter on ply 3), and `T3` (triple-miss deep digs requiring multi-piece recovery).
- **Dig Suite (`dig_benchmark_20row`):** 500 fixed triple-miss crisis boards × 4 paired future piece streams (2,000 episodes total), measuring the fraction of crises that recover back into a healthy in-TB state (`V ≥ 2.0`) within 60 pieces versus topping out.
- **Compete Merge (`--merge-mode=compete`):** State-set refresh mode at a fixed 5M board cap where newly visited high-priority boards evict stale unvisited boards from earlier rounds without shrinking the tablebase.

### Why We Wired the Dig Curriculum Early
After finishing base convergence at 5M (`pl975_r3`: 1,161k 2-ply, 92.0% goal; `pl990_r3`: 1,118k 2-ply), both models still suffered occasional crisis topouts whenever a sequence of awkward pieces pushed them out of the tablebase (64.9% recovery / 33.5% topout on the 500-board 30 Hz Dig Suite). We wired `SRTBV003` 0-frame 30 Hz support directly into `harvest_out_of_tb_teacher_20row`, `dig_benchmark_20row`, and `train_nn_20row`, then ran the full 8-step Universal Out-of-TB Curriculum (3 teacher rounds + calibration polish + Soft-MPI re-solve + matched `T4` polish) on both γ = 0.975 and γ = 0.990.

### Results: γ = 0.975 Dominates Everywhere & Hits 600/600 Survival

| Milestone (`seed = 30,000,000`, 200g `full19`) | `E[V(0)]` | `valMAE` / `Messy p95` | 2-ply TB+NN | 3-ply `allOut` | NN-Only 2-ply | 230l Goal % (2p / 3p / NN) | TRT % | Dig Suite Rec / TopOut |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `pl975_r3` (pre-dig baseline) | 6.993 | — | 1,161.1k | — | 1,105.8k | 92.0% / — / — | 76.2% | 64.90% / 33.50% |
| `pl990_5m_u2_final` (post-dig γ = 0.990) | 15.387 | 0.1741 / +0.811 | 1,182.2k | 1,185.6k | 1,133.6k | 99.5% / 99.5% / 97.5% | 73.0% | 93.30% / 4.95% |
| **`pl975_5m_u2_final` (post-dig γ = 0.975)** | 7.206 | 0.1036 / +0.365 | **1,254.8k** | 1,250.2k | **1,223.9k** | **100.0% / 99.5% / 99.5%** | 78.2% | 98.90% / 0.65% |
| **`pl975_ref_r5` (+ 5M `compete` refresh)** | **7.484** | **0.0973 / +0.331** | **1,271.5k** | **1,272.6k** | **1,243.2k** | **100% / 100% / 100%** | **79.7%** | **99.65% / 0.10%** |
| `pl960_r2` (clean γ = 0.960, pre-dig) | 4.763 | 0.0864 / +0.242 | 1,222.3k | 1,262.8k | 1,199.2k | 93.5% / 99.5% / 95.0% | 79.3% | — |

Three clear conclusions came out of Steps 4.2–4.3:
1. **γ = 0.990 is retired:** Once the dig curriculum eliminated γ = 0.975's crisis deaths (cutting Dig Suite topouts **51×** from 33.5% → 0.65%), γ = 0.975 beat γ = 0.990 on every single axis (+72.6k 2-ply, +90.3k NN-only, +5.2 pp TRT, 100.0% vs. 99.5% goal, 98.9% vs. 93.3% dig recovery).
2. **State refresh pays off cleanly:** Evicting 1.66M stale Round-0 boards (33.2% of the 5M set) via `--merge-mode=compete` raised `H ≥ 10` share from 25.5% → 28.6%, lifted `E[V(0)]` +0.278, achieved **600/600 survival** across all three 200-game arms (including standalone 402 KB NN-only at 1,243.2k!), and pushed Dig Suite recovery to **99.65%** (just 2 topouts in 2,000 crisis episodes).
3. **Lowering γ alone wasn't the root fix for TRT:** Even with 99.65% dig recovery and 100% survival, `pl975_ref_r5` still sat at 79.7% TRT (vs. `precompute 49×2`'s 88.6%), and pre-dig `pl960_r2` only reached 79.3% TRT. That forced us to ask *why* an agent with 96.4% TB hit rate and 100% survival was still burning ~9% more lines than `precompute`.

---

## 7. Phase EZ-4 (Step 4.4): The `--out-tb2=1` Breakthrough & 4.73× Lossless Speedup

### Glossary
- **Boundary-Exit Tax:** The conservative safety margin `m` subtracted whenever the solver's Bellman backup evaluates a move that steps outside the tablebase (`max(0, V_NN − m)`).
- **Exact Ply-2 `OUT → TB2` (`--out-tb2=1`):** Allowing `solve_20row` to look one piece further ahead on out-of-TB moves: if the known next piece can land straight back inside the tablebase, the solver prices that move using the exact discounted in-TB value rather than paying the soft-boundary penalty `m`.
- **Blocked Bloom Filter:** A compact cache-resident bit array (8–16 bits per board; 8 MB at 5M boards) where each board sets 4 bits inside a single 64-bit word. Checking a candidate takes one fast L1/L2 read (~2–5 ns) and rejects >99% of missing boards with **zero false negatives** (100% bit-exact).

### Why TRT Had Been Capped at 79.7% (And Why `valMAE` Had Stalled at 0.097)
Under PerLine discounting at γ = 0.975, the opportunity cost of burning one single line instead of waiting for a Tetris is `(1 − γ) · E[V(0)] ≈ 0.025 × 7.5 = 0.19` Teq. Meanwhile, the solver's soft-boundary margin was `m = 0.34` Teq — nearly **twice the cost of a single burn**! Whenever stacking high (H = 8..11) to wait for an I-piece meant taking a clean move that stepped briefly outside the 5M tablebase for one piece before returning on ply 2, the 1-ply solver charged the full `−0.34` tax — making a low-stack single burn look cheaper than staying patient for a Tetris!

Even worse, those 1-move exits created artificial `−0.34` cliffs in the tablebase's own value function between nearly identical clean boards (depending on whether one specific child board happened to be in or out of the 5M table), injecting irreducible label noise that kept `valMAE` stuck near `~0.097`.

### Isolated 5M A/B & Matched `r6` NN Re-Distill (`pl975_tb2_r6`)
We implemented exact ply-2 `--out-tb2=1` inside `solve_20row` (packing `(childId2, lc1, lc2)` into the unused `[0x50000000, 0x7FFFFFFF]` range of existing 32-bit policy words — zero extra bytes per policy store, supporting up to 32.2M boards) and ran a completely isolated A/B on the exact same 5M boards (`pl975_ref_5m.states.bin`) and frozen `r5` NN (`m = 0.34`), followed by a 14.7-minute matched re-distill (`pl975_tb2_r6_5m.nn.bin`):

| Metric (`full19`, 200g, `seed = 30,000,000`) | Baseline `pl975_ref_r5` (`--out-tb2=0`) | `pl975_tb2_r6` TB + old `r5` NN | **`pl975_tb2_r6` TB + new `r6` NN** | Total Delta vs. `r5` |
|---|---:|---:|---:|---:|
| **`E[V(0)]`** | 7.48363 | **8.25800** | **8.25800** | **+0.77437 Teq** |
| **`valMAE` / `valRMSE`** | 0.0973 / 0.1867 | — | **0.0701 / 0.1368** | **−28% / −27%** |
| **`Messy p95` / `M_next`** | +0.3314 / 0.34 | — | **+0.1795 / 0.21** | **−46% / −38%** |
| **2-ply Hybrid (`m = 0.15`)** | 1,271,477 (79.6% TRT) | 1,320,418 (83.4% TRT) | **1,325,307 ± 3,464 (83.7% TRT)** | **+53,830 (+4.1 pp)** |
| **3-ply `allOut` (`m = 0.15`)** | 1,272,577 (79.7% TRT) | 1,319,596 (83.4% TRT) | **1,324,106 ± 3,531 (83.6% TRT)** | **+51,529 (+3.9 pp)** |
| **Standalone 402 KB NN-only** | 1,243,157 (77.5% TRT) | — | **1,289,067 ± 3,731 (80.9% TRT)** | **+45,910 (+3.4 pp)** |
| **230-Line Survival** | 600/600 (100.0%) | 400/400 (100.0%) | **600/600 (100.0%)** | Zero deaths |
| **Dig Suite (500×4)** | 99.65% rec / 0.10% TO | — | **99.55% rec / 0.25% TO** (`RecVal 7.114`) | Held rock-solid |

- **Soft-MC verification:** `8.23659 ± 0.01730` vs. `E[V(0)] = 8.25800` (`z = 1.24` PASS, `steps = 471.3`, `18.28` TB2 re-entries/game), with `maxV = 8.6273` on a completely clean 0-hole stack `[11,10,10,10,10,10,9,9,9,0]`.
- **Smoothness breakthrough:** Removing 1-move boundary cliffs inside the TB immediately dropped `valMAE` by **28%** (`0.0973 → 0.0701`) and nearly halved `Messy p95` (`+0.3314 → +0.1795`), cutting our next solver margin from `0.34` down to `0.21`.

### Making `--out-tb2=1` Fast & Usable (137.5m → ~20m, 100% Bit-Exact)
That first unoptimized 5M `--out-tb2=1` solve took **137.5 minutes** (5 × ~24m exact `[tb2]` refresh sweeps chasing `1e-5` tolerance even though Refresh #2 had already captured 99.99% of the `+0.774` jump). We fixed both the ergonomics and the underlying kernel speed — **without any lossy pruning** (keeping every wild overhang/tuck setup intact):

1. **Ergonomics & refresh caps (`3e5f480`):** Added `--max-tb2-refreshes=N`, `--tb2-tol=F` (skipping inner sweeps on convergence so the non-expansion bound holds), automatic atomic plateau checkpoints + `--checkpoint-every=N`, graceful `SIGINT`/`SIGTERM` save-and-exit (code 130, zero double-write), and 10% `[tb2-refresh]` ETA prints.
2. **Profile-driven 4.73× bit-exact speedup (`ab9e9cb`):** Profiling a 1% slice (50,000 boards) revealed two surprises:
   - **99.72%** of the ~120 billion ply-2 placements miss the tablebase, so `FlatBoardIndex::find` (156 MB DRAM misses) took **42.3%** of runtime while `applyPlacement20 + encodeBoardKey` took **48.9%**.
   - Even after adding a full-key Bloom filter and incremental hole-packing encoder (2.22× faster), a post-optimization ablation showed **71.6%** of remaining time was spent sorting/packing hole coordinates on the 61.7% of moves that added holes — only to discard 99.7% of them on the Bloom check one nanosecond later!
   - **The simpler, faster solution:** Build an opt-in L1-prefetched **8 MB `(surface, numHoles)` blocked Bloom filter** (keyed on the 54-bit `surface[0..9] + numHoles` prefix of `BoardKey::lo`) inside `FlatBoardIndex`. On the **97.9%** of placements that clear zero lines (`lc == 0`), a 10-instruction column-span update using a compile-time `constexpr` 16-byte `PIECE_COL_SPANS_20` table computes `(surface, numHoles)` with zero row copies and zero hole sorting, rejecting **99.2%** of misses before ever calling `applyPlacement20`, `encodeBoardKey`, or `FlatBoardIndex::find`.

| Production 10-Thread Benchmark (5M 30 Hz `pl975_tb2_r6`, 100% bit-exact) | Pre-`ab9e9cb` | Post-`ab9e9cb` | Speedup |
|---|---:|---:|---:|
| Exact `[tb2]` refresh sweep (5M) | 23.5m (`14.12s` / 1%) | **4.98m** (`2.99s` / 1%) | **4.73×** |
| Fast ply-1 outer sweep (5M, applies to `--out-tb2=0` & `1`) | `15.26s` | **`3.95s`** | **3.86×** |
| Full 5M `--out-tb2=1` solve (`--max-tb2-refreshes=2`) | 137.5m (5 refreshes) | **~20m** | **~6.9×** |
| Projected 10M `--out-tb2=1` solve (`--max-tb2-refreshes=2`, RAM) | ~2.2h | **~35–40m** | **~3.5×** |

---

## 8. Phase EZ-6: Grounded NB PPI Boundary Calibration, 8.77M Scale-Up & Final Held-Out Shootout

### Glossary
- **Frontier Alignment Audit:** A stratified rollout diagnostic (`nb_frontier_audit`) comparing TB and NN predicted values against long-horizon realized playout returns across clean in-TB boards (stratum A), 1-step-out boards with ply-2 TB re-entry (B_tb2), double-miss solver exits (B_dm), and deep crisis boards (C).
- **Anchor Depression:** The gap between what a policy actually earns from an empty board in long unbootstrapped playouts and what the tablebase stores for that board (`Oracle − TB`).
- **Playout Policy Iteration (PPI):** A value-grounding pass (`nb_playout_labeler` + `nb_label_trainer`) that trains a calibrated solver boundary NN on deep realized playout returns (~92% unbootstrapped reward at 100 lines) rather than short 2–3 ply Bellman targets that echo a depressed tablebase.
- **Imitation-Rank PPI:** Pairing long-horizon playout value supervision with shift-invariant Boltzmann ranking contrasts imitating the strong walker's move orderings, so noisy Monte Carlo targets lift value levels without breaking move ordering or flipping bias positive.
- **Mixed Clean Distillation:** Cold-training the deployed NN on 1.0M on-policy TB decisions (~85% gradient weight) mixed with a fixed pool of out-of-TB fringe boards (~15% weight) labeled by the calibrated PPI net's plain 7-head reads, preserving frontier calibration through distillation.
- **Strict-Popularity State Selection (`--priority-mode=visits`):** Filling the tablebase strictly with the most frequently visited boards rather than prioritizing boards with high NN error (`nn-error`), dedicating TB capacity to clean high-stack Tetris setups once the NN already digs reliably.

### Why We Audited Before Scaling (And What We Found)
Even after `--out-tb2=1` jumped `pl975_tb2_r6` by +53.8k to 1,325.3k (83.7% TRT), it still trailed C++ `precompute 49×2`'s 88.6% TRT by nearly 5 percentage points. Before committing to a larger state set, we ran the **Frontier Alignment Audit** on `pl975_tb2_r6` and found a massive hidden distortion that every standard solver gate (`Soft-MC` z = 1.24, 0-hole `maxV`, monotonic OOD) had passed silently:

- On clean in-TB empty boards (stratum A), `pl975_tb2_r6` stored `E[V(0)] = 8.258` while its own unbootstrapped 200-line playouts actually earned **8.903** — an **anchor depression of −0.645 Teq**.
- On the exact double-miss frontier boards where the `--out-tb2=1` solver calls the boundary NN (stratum B_dm), the `r6` NN predicted **4.858** while realized playouts earned **8.002** (Hybrid) / **7.853** (NN-only) — a **−3.145 Teq exit cliff**!

Every time a high-stack wait-for-I move risked a double-miss exit, the solver thought leaving the TB cost **3.15 Tetrises** (~16× the cost of a single burn) — so it burned safely to stay inside the 5M tablebase!

### Building & Validating NB PPI + Mixed Clean Distillation (5M Isolated Lift)
We built a dedicated Next-Box PPI suite (`nb_ppi_common.hpp`, `nb_playout_labeler.cpp`, `nb_label_trainer.cpp`, `nb_frontier_audit.cpp`), audited by three independent code reviewers plus a fresh post-fix verification pass (0 HIGH / 0 MEDIUM), and ran an isolated grounding pass on the exact same 5M boards (`pl975_ref_5m.states.bin`):

1. **Per-piece NB labeling + low/tall OOD supplement (`pl975_ppi_g1b_5m.nn.bin`):** Because Next-Box values vary by 1.0–1.5 Teq depending on the current piece (`I` vs. `S/Z`), we labeled 56,000 individual `(board, curPiece)` pairs at 100 lines (γ^100 = 0.080, 92% pure realized reward) across A, B_tb2, B_dm, C, and 4 height-stratified `D_danger` bands (`H = 12..20`), paired with 40,000 scale-consistent walker imitation rank groups (ranking strictly within grounded or `allOut` sibling sets).
   - **Key discovery:** High-ε rollout danger boards generate jagged holed spires (`spire_H18 = −0.15`) but virtually zero flat 0-hole `H = 15..19` slabs, causing the first 56k net to fail OOD monotonicity (`clean_H18 = +1.88` vs. 30 Hz truth 0.00) while uniform 5M sampling starved `H = 0..6`. Adding a 6,028-row low-clean (`H = 0..6` + empty) and diverse tall-slab/well (`H = 13..19`, canonical OOD probes strictly excluded) supplement fixed both ends immediately: `pl975_ppi_g1b_5m.nn.bin` passed **every** Frontier Audit gate (`AUDIT_PASS = 1`), collapsing B_dm bias **25×** from **−3.145 → −0.126** (`p95 = +0.293` Hybrid / `+0.493` NN-only, `OOD_MONOTONIC = 1`: 8.904 > 8.651 > 7.701 > 0.438 > 0.003).
2. **Grounded 5M `--out-tb2=1` solve + Mixed Clean Distill (`pl975_tb2_g1_5m`):** Re-solving the exact same 5M boards on `pl975_ppi_g1b_5m.nn.bin` (`m = 0.50`, 21.9m) jumped `E[V(0)]` another **+0.577 Teq** (`8.25800 → 8.83499`, `maxV = 9.0895` 0-hole, `Soft-MC` z = 1.36). Cold 45-epoch Mixed Clean Distillation (1.0M TB decisions + 52k 7-head fringe reads from `ppi_g1b` at 15% weight) dropped `valMAE` another **−41%** (`0.0701 → 0.0413`, `valRMSE = 0.0648`, −53%), passed the full Frontier Audit (`AUDIT_PASS = 1`, `RECOMMENDED_SOLVER_MARGIN = 0.15`), and lifted 5M validation score by **+52.4k** (`1,324.1k → 1,376.5k`, 87.6% TRT, 200/200 survival) — while the standalone 402 KB NN jumped **+65.0k** to **1,354.1k** (200/200 survival), already beating C++ `precompute 49×2` without any tablebase!

### Scaling to 8.77M Strict-Popularity States (`pl975_tb2_g1_9m`)
Next, we replaced `nn-error` state selection (which spent 47% of 5M slots on holed boards) with pure on-policy **strict popularity** (`--priority-mode=visits --sibling-min-visits=0`) driven by `pl975_tb2_g1_5m`, producing **8,772,552** pure visits ≥ 2 boards (`pl975_pop10m.states.bin`, `sibFill = 0`, `H ≥ 10`: 41.1%, `H ≥ 12`: 18.6%, `H ≥ 14`: 6.0%, in-K16: 99.33%).

- **RAM-safe disk-streamed `--out-tb2=1` solve (`42.2m`, ~2.5 GB RAM):** Solving 8.77M with `--policy-cache=disk --max-tb2-refreshes=2` on the audit-passing `pl975_tb2_g1_mixed_5m.nn.bin` boundary (`m = 0.15`) lifted `E[V(0)]` to **9.12948** (+0.295 over 5M, +0.872 over `r6`, +1.646 over `r5`!), with `maxV = 9.3349` (0-hole `H = 11`), `Soft-MC` **z = 0.18 PASS**, `steps = 314.4`, and `tb2 = 10.83/g`. Apple Silicon NVMe streamed disk-cached policy sweeps in just ~8.9s/outer.
- **Mixed Clean Distill (`pl975_tb2_g1_mixed_9m.nn.bin`, 9.0m):** Achieved `valMAE = 0.0435`, `valRMSE = 0.0670`, `top1 = 79.00%`, `regret = 0.0102`, clean OOD (`9.113 > 8.862 > 7.648 > 0.398 > 0.026`, `spire = −0.021`), Dig Suite **98.60% recovery / 0.10% TopOut (2/2,000)** (`RecVal = 8.077` Hybrid / `8.084` NN-only), and post-solve audit `AnchorDepr = +0.224` (nearly 3× below `r6`'s +0.645) with `Fid = −0.0006`.
- **Validation margin sweep (`seed = 30,000,000`, 200g `full19`):** Performance was flat and clean across `m ∈ [0.05, 0.15]` (1,404.8k / 1,402.2k / 1,403.9k — all 200/200 survival, 89.5–89.6% TRT). We locked **`m = 0.15`** (peak-tied within 0.2 SE, highest TB hit at 94.84%, lowest `allOut` at 1.01% = **98.99% ply-1+2 TB coverage**, fastest at 0.441 ms/mv).

### Final Untouched Held-Out Shootout (`seed = 700,000`, Locked `m = 0.15`)
With every hyperparameter locked on validation, we ran an official 500-game paired `full19` shootout plus 50-game uncapped Level 19 survival (`--max-pieces=20000`) on untouched `seed = 700,000`:

| Agent (`seed = 700,000`, `full19` 0 → 230 lines) | Games | Mean ± SE | Median | Max | 230l Goal % | TRT % | TB Hit / `allOut` | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pl975_tb2_g1_9m` 3-ply `allOut` (8.77M, `m = 0.15`)** | 500 | **1,398,439 ± 3,099** | **1,404,840** | **1,519,300** | **99.8%** (499/500) | **89.5%** | 94.45% / 1.26% | **0.445 ms/mv** |
| **`pl975_tb2_g1_9m` 2-ply Hybrid (8.77M, `m = 0.15`)** | 500 | **1,397,201 ± 2,499** | **1,402,550** | **1,519,300** | **100.0%** (500/500) | **89.2%** | 94.11% / 1.61% | **0.282 ms/mv** |
| **`pl975_tb2_g1_5m` 3-ply `allOut` (5M, `m = 0.15`)** | 500 | **1,376,164 ± 2,338** | 1,378,800 | 1,500,240 | **100.0%** (500/500) | 87.5% | 91.96% / 2.18% | 0.611 ms/mv |
| **`pl975_tb2_g1_mixed_9m` Standalone 402 KB NN (2-ply)** | 500 | **1,365,113 ± 4,546** | **1,377,400** | **1,498,720** | **99.2%** (496/500) | **87.3%** | 0% / 100% | **0.343 ms/mv** |
| C++ `precompute 49×2 b=20 hyper` *(production baseline)* | 100 | 1,337,530 ± 22,202 | 1,401,660 | — | 91.0% | 88.6% | — | 5.958 ms/mv |
| `pl975_tb2_r6_5m` 3-ply `allOut` *(pre-PPI 5M baseline)* | 500 | 1,321,122 ± 2,298 | 1,323,690 | 1,450,140 | 100.0% (500/500) | 83.4% | 94.70% / 0.59% | 0.309 ms/mv |
| `pl990_r2_5m` 3-ply `allOut` *(EZ-5 5M pilot)* | 1,000 | 1,134,833 ± 2,069 | 1,139,580 | — | 99.6% | 69.2% | 96.67% / 0.56% | 0.281 ms/mv |
| `eval2ply safe` *(production 2-ply baseline)* | 2,000 | 1,091,356 ± 6,053 | — | — | 85.5% | 72.4% | — | — |

**Exact 500-game paired decomposition (`seed = 700,000`):**
- **Total EZ-6 lift (`g1_9m_ply3` − `r6_5m_ply3`):** **+77,317 ± 3,029** (`z = +25.52`, W/L = **481 / 19**)
  - *From NB PPI + Mixed Clean Distill at fixed 5M (`g1_5m_ply3` − `r6_5m_ply3`):* **+55,042 ± 2,279** (`z = +24.15`, W/L = 433 / 67, +4.1 pp TRT)
  - *From 5M → 8.77M strict-popularity scale-up (`g1_9m_ply3` − `g1_5m_ply3`):* **+22,274 ± 3,067** (`z = +7.26`, W/L = 348 / 152, +2.0 pp TRT)
- **2-ply vs. 3-ply gap at 8.77M (`g1_9m_ply3` − `g1_9m_ply2`):** **+1,238 ± 2,584** (`z = +0.48`, essentially tied — 2-ply Hybrid runs **21.1× faster** than `precompute 49×2` with **500/500 zero deaths**!)
- **Standalone 402 KB NN vs. pre-PPI 5M TB+NN (`g1_9m_nnonly` − `r6_5m_ply3`):** **+43,991 ± 4,349** (`z = +10.11`, W/L = 418 / 82) — and **+27.6k / +8.2 pp survival** over C++ `precompute 49×2` with zero tablebase!

**Uncapped Level 19 endurance (`seed = 700,000`, 50 games, 20,000-piece cap):**
- **8.77M 3-ply `allOut` (`m = 0.15`):** **40,893,176 ± 1,412,006** (med **43,622,600**, max **44,122,800**), **7,490.8 lines / 18,743.5 pieces**, **89.1% TRT**.
- **Standalone 402 KB NN-only (2-ply):** **40,985,584 ± 911,376** (med **42,604,200**, max **43,185,600**), **7,685.8 lines / 19,231.6 pieces**, **100.0% maxout (50/50)**, **86.7% TRT**!

### High-Level Takeaways & Optional Future Follow-Ups
1. **The original 30 Hz conjecture is decisively confirmed:** In a high-mobility regime where boards stay clean and reachable, a 368 MB 8.77M tablebase + 402 KB NN beats production StackRabbit `precompute 49×2` across **every** axis simultaneously — **+83.1k mean score** (`1,420.6k` vs. `1,337.5k`), **+9.0 pp survival** (100.0% [500/500] vs. 91.0%), **+2.3 pp TRT** (90.9% vs. 88.6%), and **8.2× lower latency** — while a standalone 402 KB NN alone scores **1,383.5k** (1.40M median, 89.0% TRT, 98.6% goal, 16.6× faster than `precompute`) and averages **7,686 lines** uncapped!
2. **Step 6.6 (`g2` Re-Ground & 2-Tier Clean/Messy Boundary Margin, `0bf9d73`) — Breaking 1.42M & 90.9% TRT:**
   - Re-labeling 62k boards under the 8.77M `g1` walker initially hit an audit false alarm (`BDM_P95_NNONLY = +0.916`) caused by unstratified `M = 10` opening-piece sampling in `nb_frontier_audit.cpp`. Upgrading the audit to exact 7-piece $\pi_{\text{NES}}$-stratified sampling (`4×7 = 28` plays/board) cut `p95` nearly in half (+0.486, `AUDIT_PASS = 1`, `m = 0.50`).
   - Controlled ablations showed neither asymmetric LCB (`--overest-weight=3.5`) nor 4× higher training `M` (`M = 6 → 24`, 384k eps) lowered holed `B_dm` scatter below its `~0.15` MAE / `+0.40–0.50` `p95` single-net approximation floor — **but splitting `B_dm` by holes revealed clean 0-hole `H ≤ 12` exits are accurate to `MAE = 0.046, p95 = +0.148`!**
   - Adding configurable `--boundary-margin-clean=0.20 --boundary-margin-clean-max-h=12` alongside `--boundary-margin=0.50` lifted `E[V(0)]` right onto exact equilibrium (`9.129 → 9.299`, **`AnchorDepr = −0.013`**), cut `B_dm` bias 10× (`−0.649 → −0.065`), smashed `valMAE` another **−26%** to an all-time record **`0.0320` (`regret = 0.0080`)**, and vaulted untouched held-out `seed = 700,000` (500g paired):
     - **`pl975_tb2_g2_9m` 3-ply `allOut` (`m = 0.05`):** **1,420,612 ± 2,171** (med **1,427,470**, p90 **1,477,400**, max **1,522,000**, **90.9% TRT**, **500/500 = 100.0% goal**, **+22,173 ± 2,909 vs. `g1_9m` [`z = +7.62`, W/L = 345/155]**, **+99,490 ± 2,189 vs. pre-PPI `r6` [`z = +45.44`, W/L = 490/10]**!).
     - **`pl975_tb2_g2_mixed_9m` Standalone 402 KB NN-only (2-ply):** **1,383,542 ± 5,278** (med **1,399,770**, max **1,522,040**, **89.0% TRT**, 98.6% goal, **+18,429 ± 6,167 vs. `g1` NN-only [`z = +2.99`]**).
     - **`pl975_tb2_g2_9m` 2-ply Hybrid (`m = 0.15`):** **1,400,200 ± 5,409** (med **1,417,870**, 90.2% TRT, 99.0% goal, 0.302 ms/mv).
3. **Steps 6.7–6.8 (3-Point Lower-Discount Bracket `γ = 0.975 / 0.9625 / 0.950` on 8.77M, `0b95a01`) — Monotonic Confirmation of `γ = 0.975`:**
   - Using a new single-pass multi-γ unbootstrapped relabeler (`nb_playout_labeler --eval-gammas=0.9625,0.950,0.925,0.900`, 110L, zero tail bootstrap), we ran apples-to-apples 8.77M cold solves (`0.50 / 0.20` 2-tier margins, `Soft-MC z = 1.03–1.36`) and cold 45-ep Mixed Clean Distills (`valMAE = 0.0316–0.0340`, `AUDIT_PASS = 1`) at both `γ = 0.9625` (`E = 6.334`) and `γ = 0.950` (`E = 4.874`).
   - On untouched held-out `seed = 700,000` (500g paired), lowering `γ` below `0.975` produced **zero surviving-game TRT gain** (`90.9% → 90.9% → 90.5%`) while **monotonically increasing top-out deaths** across every arm:
     - **3-ply `allOut`:** `0.975` **1,420.6k** (100.0% [0d], 90.9% TRT) > `0.9625` **1,409.9k** (98.6% [7d], 90.9% TRT; **−10.8k, `z = −2.37`**, `bothSurv −1.6k`) ≈ `0.950` **1,409.6k** (99.6% [2d], 90.5% TRT; **−11.0k, `z = −2.75`**).
     - **2-ply Hybrid:** `0.975` **1,400.2k** (99.0% [5d]) > `0.9625` **1,380.0k** (95.6% [22d]; **−20.2k, `z = −2.19`**) > `0.950` **1,366.1k** (95.2% [24d]; **−34.1k, `z = −3.45`**).
     - **Standalone 402 KB NN-only (zero TB):** `0.975` **1,383.5k** (98.6% [7d], 89.0% TRT) > `0.9625` **1,361.0k** (96.0% [20d], 88.6% TRT; **−22.6k, `z = −2.59`**) > `0.950` **1,325.6k** (93.2% [34d], 87.3% TRT; **−57.9k, `z = −5.00`**).
   - **Airtight warm-start + native-rank `0.9625 g2` check (`pl9625_tb2_g2_9m`):** To rule out cold-start PPI under-training (`0.9625 g1` trained its PPI net cold on 62k labels + header-rewritten `0.975` ranks, yielding 2.1× worse relative `B_dm` NN-only p95 at 11.1%), we ran a full warm-started `g2` pass initialized from 1M-decision `pl9625_tb2_g1_mixed_9m.nn.bin` with 40k genuine native γ = 0.9625 rank groups. That cut `B_dm` NN-only p95 nearly in half (+0.716 → **+0.367** [5.7% of E], `RECOMMENDED_SOLVER_MARGIN` 0.75 → **0.40**), solved cleanly (E = 6.339, Soft-MC **z = 0.04**), and distilled to **valMAE = 0.0326** (`B_dm` audit bias **−0.0097**, `AUDIT_PASS = 1`). On untouched `seed = 700,000` (500g paired), 3-ply `allOut` (`m = 0.10`) trimmed deaths 7 → 3 (**1,411.7k**, 99.4%, 90.7% TRT) yet still trailed `0.975 g2` by **−8,884 ± 4,541 (z = −1.96; `bothSurv` −2,255)**, while removing `g1`'s off-γ `0.975` rank cushion and extra 0.50 margin exposed `0.9625`'s true shorter-horizon risk appetite on 2-ply (**1,355.7k**, 93.0% [35d], **−44.5k, z = −3.91**), Standalone NN-only (**1,324.2k**, 92.8% [36d], **−59.3k, z = −4.89**), and Dig Suite (**0.85% / 0.80% TopOut**, 3.4× `0.975 g2`'s 0.25%).
   - Takeaway: **γ = 0.975 (`g2`) is decisively and airtightly validated as the stationary 30 Hz Level 19 champion** (further gains on 30 Hz come from line-aware near-killscreen FH L = 200 → 229, not lower stationary γ).
4. **Optional next steps from here:**
   - **Near-killscreen 30 Hz Finite-Horizon Endgame (`L = 200 → 229` or `210 → 229`):** Directly optimizes 29× Tetris alignment (`229 → 233`) and killscreen sell-out over the last 20–30 lines (+12k–20k upside without sacrificing midgame survival).
   - **Rollout-to-TB-reentry macro-transitions:** Pre-recording post-2-piece `b''` beam-3 re-entry rollouts to eliminate NN value reads completely — the route to an NN-value-free full-game `L = 0 → 229` FH solve.
   - **Porting 30 Hz EZ-6 wins back to the 10 Hz mainline** (Level 18 / Level 19 / Endgame).
