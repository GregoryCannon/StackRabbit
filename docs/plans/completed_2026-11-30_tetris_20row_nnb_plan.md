# 20-Row Level 19 No-Next-Box (NNB) Hybrid Tablebase + NNUE (`V(b, prev)`)

**Date:** November 30 – December 10, 2026  
**Status:** Level 19 NNB completed through Phase NNB-6 (**champion:** `bp15m_pl955_v3r2.nnb.tb.bin` + `bp15m_pl955_v3r2_192_d10.nn.bin`, **367,699 ± 2,087** held-out 100-line score, **1,782,236** uncapped 2-ply). Level 18 NNB Steps 6.1–6.4 deferred (see Section 8; note that the standalone `experimental/das_tablebase/nnb/` directory referenced during NNB-0..5B was subsequently unified into `experimental/das_tablebase/`).  
**Goal:** Build, train, and scale a **Level 19 (10 Hz pure DAS, zero mid-air adjustments) No-Next-Box Hybrid Tablebase + NNUE** engine targeting 350k–400k+ average NES score at 100 lines. *(Originally scoped as a 1M `V(b)` vs. `V(b, cur)` proof-of-concept; pivoted to 5M after 1M proved horizon-limited, migrated `V(b, cur) → V(b, prev)` for a 10.7× target-spread / −51% MAE win, retired the 4-arm randomizer comparison by user decision, scaled to 15M on Hetzner CCX43, and solved messy-board starvation via iterative Bellman digout distillation + `featureVersion = 3` dig features.)*

**Companion References:**
- [shared_glossary.md](../shared_glossary.md) — shared NES Tetris, tablebase, NNUE, and evaluation terminology (DAS, NB, NNB, TB, NN/NNUE, TRT, MPI, OOD, LCB, p95(+), `K16-Opt2c`, `!fitsKey`, `allOut`, MAE, SE, MC, z-score, etc.)
- [tablebase_hard_rules.md](../tablebase_hard_rules.md) — non-negotiable tablebase invariants and pre-flight checklist
- [universal_tb_training_strategy.md](../universal_tb_training_strategy.md) — unified NB & NNB training strategy
- [remote_vm_compute.md](../remote_vm_compute.md) — Hetzner CCX ephemeral virtual machine provisioning, bootstrap, `tmux` orchestration, and checkpoint sync
- [completed_2026-11-25_tetris_20row_tablebase_plan.md](completed_2026-11-25_tetris_20row_tablebase_plan.md) — `K16-Opt2c`, `PerPiece → PerLine` mechanics, danger-zone NNUE distillation
- [completed_2026-11-23_tablebase_retrospective.md](../low-lineout/completed_2026-11-23_tablebase_retrospective.md) — 4×10 NES vs. Uniform 2×2 cross-evaluation & NNB/NB findings
- [AGENTS.md](../../AGENTS.md) — verification matrix, boundary validation, mandatory 3-reviewer gate

---

## 1. Executive Summary & Headline Results

### Local Glossary
- **100-Line Goal Rate:** The percentage of Level 19 games that survive all 100 lines (lines 130 to 229, representing the entire Level 19–28 phase before the Level 29 killscreen).
- **Held-Out Test Set (seed = 700,000):** 2,000 fixed games never looked at during training, tuning, or model selection, run once at the end of each major milestone to verify gains are real and not overfit to our validation games (seed = 30,000,000).

### Why We Built a Dedicated No-Next-Box Engine
Playing NES Tetris without a next-piece preview is fundamentally different from normal Next-Box play. In normal play, seeing the next piece lets you safely build temporary overhangs or awkward shapes because you already know the next piece will resolve them. Without a preview, every move is a bet against all 7 possible next pieces under the real NES randomizer (which strongly penalizes immediate piece repeats).

Simply taking our existing 20-million-board Next-Box tablebase and averaging over the 7 possible next pieces performed poorly (241.7k at 1-ply and 301.8k at 2-ply on validation), because Next-Box tablebases are filled with boards that only make sense when you already know what comes next. Solving the true No-Next-Box Bellman equation directly — pairing a 15-million-board `V(b, prev)` tablebase with an iterative Bellman-distilled, dig-feature-enhanced 302 KB NNUE (`featureVersion = 3`, 192×64) and selective 2-ply / 3-ply rescue search — produced a massive leap across every speed tier:

### Headline Results on Untouched Held-Out Games (seed = 700,000, 2,000 Paired Games, Level 19 NES)

| Engine & Search Configuration | Mean Score (± SE) | Median / 90th Percentile | 100-Line Goal | Avg Lines | TRT | TB Hit Rate | Wall Time per Move |
|---|---:|---|---:|---:|---:|---:|---:|
| Production StackRabbit 1-ply heuristic (`eval1ply`, no TB) | 102,811 ± 2,106 | 77.6k / 236.8k | 2.60% | 29.3 | 50.31% | — | 0.0006 ms (16 cores) |
| Prior Standalone 171 KB NNUE (v2, zero TB, 1-ply) | 277,316 ± 3,118 | 332.8k / 422.0k | 48.80% | 73.0 | 56.15% | — | 0.0033 ms (16 cores) |
| Prior Standalone 302 KB NNUE (v3 R4, zero TB, 1-ply) | 316,507 ± 2,576 | 357.6k / 420.8k | 71.45% | 85.9 | 53.76% | — | 0.0084 ms (8 threads) |
| **Champion Standalone 302 KB NNUE (γ = 0.955, zero TB, 1-ply)** | **334,847 ± 2,509** | **373.6k / 437.2k** | **75.40%** | **88.2** | 56.07% | — | **0.0086 ms** (8 threads) |
| Prior 15M TB + v2 NNUE, 1-ply | 298,142 ± 3,125 | 357.6k / 438.0k | 55.85% | 76.7 | 57.89% | 90.30% | 0.0028 ms (16 cores) |
| Prior 15M v2-TB + v3 R4 NNUE, 1-ply | 345,021 ± 2,488 | 380.0k / 440.0k | 77.55% | 89.1 | 57.49% | 88.98% | 0.0070 ms (8 threads) |
| **Champion 15M v3-TB (γ = 0.955) + NNUE, 1-ply** | **353,716 ± 2,410** | **382.8k / 444.4k** | **79.80%** | **90.6** | 58.15% | 90.34% | **0.0072 ms** (8 threads) |
| Prior 15M TB + v2 NNUE, 2-ply on `allOut` turns (`all`) | 340,425 ± 2,546 | 379.2k / 440.4k | 75.05% | 88.1 | 57.39% | 90.67% | 0.0459 ms (16 cores) |
| Prior 15M v2-TB + v3 R4 NNUE, 2-ply (`all`) | 362,628 ± 2,131 | 385.2k / 441.2k | 84.45% | 93.2 | 57.88% | 89.91% | 0.1541 ms (8 threads) |
| **Champion 15M v3-TB (γ = 0.955) + NNUE, 2-ply (`all`)** | **367,065 ± 2,086** | **386.4k / 444.4k** | **86.10%** | **93.9** | 58.22% | 90.82% | **0.1455 ms** (8 threads) |
| Prior 15M TB + v2 NNUE, 3-ply selective beam (4×4) | 351,817 ± 2,320 | 380.8k / 440.4k | 80.60% | 91.1 | 57.29% | 91.01% | 0.1409 ms (16 cores) |
| Prior 15M v2-TB + v3 R4 NNUE (192×64), 3-ply (4×4) | 364,701 ± 2,083 | 386.4k / 441.2k | 85.35% | 93.6 | 57.94% | 90.06% | 0.5898 ms (8 threads) |
| **Champion 15M v3-TB (γ = 0.955) + NNUE (192×64), 3-ply (4×4)** | **367,699 ± 2,087** | **391.6k / 444.4k** | **86.15%** | **94.0** | **58.30%** | **90.88%** | **0.5066 ms** (8 threads) |
| Prior 15M TB + v2 NNUE, Uncapped 1-ply (2,000 games) | 656,095 ± 14,313 | 451.2k / 1.57M | 55.85% | 168.8 | 57.83% | 89.79% | 0.0028 ms (16 cores) |
| **Champion 15M v3-TB (γ = 0.955), Uncapped 1-ply (2,000 games)** | **1,370,243 ± 22,939** | **1.11M / 3.06M** | 79.80% | **353.4** | 57.62% | 89.39% | **0.0086 ms** (8 threads) |
| Prior 15M TB + v2 NNUE, Uncapped 2-ply (200 games) | 1,213,090 ± 66,809 | 971.6k / 2.94M | 79.50% | 316.9 | 56.63% | 90.09% | 0.0525 ms (16 cores) |
| **Champion 15M v3-TB (γ = 0.955), Uncapped 2-ply (200 games)** | **1,782,236 ± 75,612** | **1.75M / 3.16M** | **90.50%** | **458.2** | **57.85%** | 90.11% | **0.1791 ms** (8 threads) |

*(16-core times were measured on a 16-core Hetzner CCX43 server; 8-thread times are on a local Mac.)*

**Key headlines:**
- **3.58× higher score than production `eval1ply`** (367,699 vs. 102,811, +264,888 points) and **+15,882 points (+5.55 percentage points goal rate) over our original v2 15M champion** (351,817) on the exact same 2,000 untouched held-out games — with zero overfitting compared to validation (368,258) and zero `eval.cpp` heuristics anywhere in training or play.
- **Crushes production StackRabbit *with* Next-Box preview:** On the same Level 19 benchmark, full production StackRabbit (200 ms/move, `b = -2`, with Next-Box preview) averages 338.3k (55.1% TRT). Even our **1-ply** No-Next-Box engine (0.007 ms/move, over 25,000× faster) beats it by **+15.4k at 353.7k (58.15% TRT)** — and pure **2-ply** (0.15 ms/move) averages **367.1k (86.10% goal)**, within 634 points of 3-ply (367.7k, 391.6k median) at 3.5× faster speed.
- **Over 1.78 million average score uncapped (458.2 lines):** Without the 100-line cap, our 2-ply engine averages **1,782,236 points (458.2 lines, median 1.75M, 90.5% 100-line survival)** — +569k above our v2 champion (1.21M), while pure **1-ply** more than doubled (**2.09×**, 656k → 1,370k, 353.4 lines) at 0.0086 ms/move.
- **Even the standalone 302 KB NNUE alone** (zero tablebase, zero search, ~9 microseconds per move) jumped **+57,531 points and +26.6 percentage points goal rate** (277.3k / 48.8% → 334.8k / 75.4%), nearly matching full 200 ms Next-Box StackRabbit (338.3k) with no preview and no tablebase at all.

---

## 2. Pre-Flight Rules & Locked Technical Design

### Local Glossary
- **NES Piece Randomizer (Markov Transition):** Unlike modern bag-randomizer Tetris, the NES randomizer rolls a piece at random and, if it matches the *previous* piece, re-rolls once — creating a 7×7 Markov transition matrix where repeats occur roughly 2/64 to 4/64 of the time instead of 1/7 (~9.1/64).
- **Exact Bijection:** A one-to-one mathematical equivalence — two formulations that compute the exact same optimal strategy and exact same expected game values with zero approximation loss.
- **Target Spread:** The difference between the highest and lowest of the 7 output values for the same board. A huge spread forces a small neural network to memorize sharp, jagged jumps between pieces.
- **Boundary Scaling (α):** A multiplier (`--boundary-scale`) applied to a frozen boundary NNUE when bridging downward from a higher-equilibrium discount regime (must always satisfy α ≤ 1.0).
- **Expectimax & Beam Search (K1 × K2):** Game-tree search against the random NES piece generator (taking the maximum over placements and the expectation over the 7 next pieces weighted by exact NES transition probabilities). A K1 × K2 3-ply beam keeps the top K1 ply-1 placements and, per next piece, the top K2 ply-2 replies before evaluating all ply-3 leaves unpruned.

### 2.1 NNB-Specific Pre-Flight Rules
Every `generate_nnb_20row`, `solve_nnb_20row`, `train_nn_nnb_20row`, `benchmark_nnb_20row`, and unified `*_20row` run obeys [tablebase_hard_rules.md](../tablebase_hard_rules.md) and [universal_tb_training_strategy.md](../universal_tb_training_strategy.md), with these NNB-specific enforcement points:
1. **Boundary margin & downward-only scaling (α ≤ 1.0):** Keep solver `--boundary-margin >= 3×` boundary NNUE validation MAE (valMAE: 0.50–0.60 while valMAE ≥ 0.15; tighten to 0.09–0.18 once valMAE ≤ 0.06). **Never use `--boundary-scale > 1.0`**: scaling a frozen boundary NNUE upward structurally incentivizes the Bellman maximum to leap out of the TB onto inflated frontier/OOD states (`bp5m_pl_lift` at α = 1.40 cut steps 3.2× and lost −7.8k / −2.0 percentage points TRT). Only bridge downward (α ≤ 1.0).
2. **No cold `PerLine` from V = 0:** Always warm up `PerPiece` γ = 0.995 first (`r0` Hard MPI → `r1..r2` Soft MPI) until E[V_pp(0)] is near/above target `PerLine` equilibrium so bridging uses α ≤ 1.0, then run unscaled `PerLine` rounds; lift depressed fixed points honestly via TB capacity, never via α > 1.0.
3. **`!fitsKey -> 0.0` & no silent clamping:** Keep ≥ 10-hole continuation strictly 0.0 in solver & state generation; inspect unmasked `maxVBoard` (`holes == 0`, `maxV < theoreticalMax`) and NNB Soft-MC (z ≤ 3.5, healthy ≤ 1.7) after every round.
4. **State-set hygiene:** Pure visits ≥ 2 only (never `--min-visits=1`), drop Round-0 seed after Round 0, pass `--merge=<prior> --merge-mode=compete` on same-cap rounds (5M → 5M, 15M → 15M) and `--merge-mode=pin` when growing (5M → 15M). Watch `sibFillers` (`--games=1200000 --sibling-min-visits=60` gave `sibFillers = 0` at 5M; use `--sibling-min-visits=0` on multi-pass growth rounds).
5. **NNUE hygiene & OOD health gate:** Active danger-zone rollouts, `hasRankingSignal` pure-terminal (0.0) supervision, no 0.0 labels on stranded `fitsKey == true` OUT boards, and never pass an unscaled higher-value `--guide-nn` when distilling a downward-bridged TB. Post-training gate: verify high-stack OOD probes decay monotonically (clean_H12 > clean_H14 ≥ clean_H16, near/below 0).
6. **Isolation, seeds & macOS sleep:** Original NNB implementation lived strictly isolated under `experimental/das_tablebase/nnb/` with dedicated `./build/*_nnb_20row` binaries `#include`-ing parent headers read-only (`core_20row.hpp`, `board_key.hpp`, `tablebase_io_20row.hpp`, `solver_20row.hpp`, `nnue_20row.hpp`, `state_gen_20row.hpp`, `eval_adapter.hpp` — zero edits to `src/`, `experimental/four_row_tablebase/`, or parent `experimental/das_tablebase/*.{hpp,cpp}` during NNB-0..5B). Data stored under gitignored `experimental/das_tablebase/data/l19_nnb/`. Disjoint seeds: train 10,000,000+, clean distill 20,000,000, validation 30,000,000, Dig Suite harvest 40,000,000, Dig Suite eval 50,000,000, Digout Teacher harvest 60,000,000+, held-out 700,000 (strictly untouched until final gate). Wrap chained macOS runs in `caffeinate -ims zsh -c '...'`.

### 2.2 Physics, Scope & Capacity Scaling
- **Player model ("NNB" = no mid-air adjustments):** The player has the full spawn delay to see and plan the current piece `c` before it begins falling, commits to a single placement for `c` without mid-air adjustments when the next piece `n` appears, and plays pure 10 Hz DAS without quicktaps. There is no reaction-time concept, no phantom adjustment tree, and no DAS bucket state — full 10 Hz reachability (`findPlacements10Hz` in `core_20row.hpp`, 133 ns/call) is the exact target physics.
- **Level / horizon:** Stationary Level 19 (`gravity = 2`), 100-line stationary evaluation cap (matching main Phase 2A/2B), plus uncapped (`maxLines = 0`) diagnostics.
- **Capacity scaling:**
  - **1M:** Proved too small (Soft-MC steps ~23, heavy margin drag).
  - **5M (completed on 10-core 16 GB laptop):** `PolicyActionStore20` (7 actions/board, not 49) = 140 MB RAM; `.nnb.tb.bin` = 210 MB (44 bytes/board, `SRTBN002`); `.states.bin` = 76 MB (`SRSTV002`); `.nn.bin` = 171 KB (`SRNNN002`); total solve RAM ~1.0 GB; ~15–20 min/round.
  - **15M–30M (Phase NNB-4 target on Hetzner CCX43):** 15M = 660 MB TB, ~3.2 GB solver RAM; 30M = 1.32 GB TB, ~6.4 GB solver RAM (use `--policy-cache=ram` with ≥ 32 GB RAM or `--policy-cache=disk` on 16 GB).

### 2.3 The Biggest Mathematical Breakthrough: `V(b, prev)` vs. `V(b, cur)` & `V(b)`
Our earliest pilot stored a single scalar number per board (`V(b)`, `--mode=scalar --rng=uniform`, 20 bytes/board), which implicitly assumes independent uniform piece draws and cannot represent the NES randomizer's anti-repeat effect (after placing an I-piece, the chance of another I-piece drops from 10/64 to 2/64).

The standard textbook way to include Markov piece memory is storing 7 values per board indexed by the *current* piece waiting to be placed: `V(b, cur)` (`SRTBN001`/`SRNNN001`). We built and solved 5M tablebases this way first — and hit a wall when distilling them into our 171 KB NNUE:
- On a high right-well stack ready for a Tetris, holding an I-piece is worth **+2.0 full Tetrises more** than holding an S or Z piece on the exact same board (median 7-output target spread **2.056** per board!).
- Evaluating any move required predicting all 7 outputs of the landing board and computing a 7-element $P_{\text{NES}}(n \mid c)$ dot product on every child lookup.

**The `V(b, prev)` Reparameterization (`--mode=piece --rng=nes`, `SRTBN002`/`SRNNN002` — Locked Production Model):**
We shifted the value index by one half-step — storing **`V(b, prev)`**, the expected future score *immediately after locking* `prev` to leave board `b`, *before* the next piece spawns:

$$V_{\text{prev}}(b, \text{prev}) = \sum_{c=0}^{6} P_{\text{NES}}(c \mid \text{prev}) \max_{a \in \text{Moves}(b, c)} \Big[\, r(\text{lc}_a) + \delta(\text{lc}_a)\, V_{\text{prev}}(b'_a, c) \,\Big]$$

This is an **exact algebraic bijection** with `V(b, cur)` ($V_{\text{prev}}(b, \text{prev}) = \sum_c P_{\text{NES}}(c \mid \text{prev})\, V_{\text{cur}}(b, c)$; lossless conversion via `--convert-vcur-to-vprev`: $V_{\text{prev}}(b, p) = (10 \sum_c V_{\text{cur}}(b, c) - 6 V_{\text{cur}}(b, p)) / 64$; identical empty-board value $E[V(0)] = \sum_p \pi_{\text{NES}}(p)\, V_{\text{prev}}(0, p)$ and exact NES anti-repeat, e.g. $V_{\text{prev}}(b, I) < V_{\text{prev}}(b, Z)$ on a Tetris-ready board; verified to < 1e-9 in unit tests). Out-of-TB `fitsKey == true` children after placing `c` receive:
$$\text{cont}_{\text{NN}}(b'_a, c) = \max\!\big(0,\; \alpha \cdot \max(0, \hat{V}_{\text{NN}}(b'_a, c)) - m\big), \quad \alpha \le 1.0$$

**Why it transformed NNUE accuracy and speed on the exact same 5M tablebase (`bp5m_pp_r4`):** The 7 outputs of `V(b, prev)` only differ by the small anti-repeat shift in the next piece's distribution (2/64–4/64 vs. 10/64), not by whether you literally hold an I-piece right now. All 7 outputs become smooth, tightly correlated functions of board quality, eliminating the bias that previously forced awkward asymmetric LCB boundary losses:

| Metric (Same 5M Tablebase, `PerPiece` γ = 0.995) | Legacy `V(b, cur)` (`SRTBN001`) | **Production `V(b, prev)` (`SRTBN002`)** | Improvement |
|---|---:|---:|---:|
| Median 7-output target spread per board (mean / median / 90th %) | 1.958 / 2.056 / 2.974 | **0.184 / 0.193 / 0.279** | **10.7× smoother** |
| NNUE validation MAE / root-mean-square error (RMSE, cold 30 epochs, 400k decisions) | 0.1605 / 0.2731 | **0.0779 / 0.1231** | **−51% MAE / −55% RMSE** |
| 95th-percentile overestimation (clean / messy p95) | +0.367 (legacy `V(b, cur)`) | **+0.1252 clean / +0.2628 messy** (+0.135 overall) | **−63% overestimation tail** |
| Runtime NNUE inference cost per candidate move | All 7 outputs + dot product | **Single output slot `out[c]` (`forwardFeaturesSlot`)** | **1.8–1.9× faster** |
| 1-ply / 2-ply `top-6` / 2-ply `all` validation (2,000 games, m = 0.15) | 210.9k / 249.8k / 262.3k | **216.2k / 264.9k / 269.8k** | **+5.3k / +15.1k / +7.5k** |

### 2.4 Binary Formats & 4-Part Multi-Task NNUE Loss
- **Tablebase (`nnb_io_20row.hpp`, current magic `SRTBN002`; rejects legacy `SRTBN001`):** Header `NnbTablebaseHeader` (`magic = "SRTBN002"`, `numBoards`, `K16-Opt2c` geometry, `rngMode`, `level`, `discountMode`, `valuesPerBoard ∈ {1, 7}`, `gamma`, `emptyBoardValue`, `bellmanResidual`). Compact records: 20 bytes/board (scalar) and 44 bytes/board (`V(b, prev)`), reusing `FlatBoardIndex` and `SRSTV002` `.states.bin`. Cross-contamination safety: all Next-Box / RT / FH binaries reject `SRTBN002` on magic check; NNB binaries require `SRTBN002` (except `--convert-vcur-to-vprev`) and enforce `valuesPerBoard == outDim`.
- **NNUE (`nnb_nnue_20row.hpp`, current magic `SRNNN002`; rejects legacy `SRNNN001`):** `NnbDasNet` (`outDim ∈ {1, 7}`), initially 272-input `featureVersion = 2` (128×64, ~171 KB), later upgraded to 335-input `featureVersion = 3` (192×64, ~302 KB — Section 7), reusing `extractNnFeatures20` and `detail::dotProduct4` / `detail::huberLossAndGrad`, plus `forwardFeaturesSlot` for fast single-slot evaluation.
- **4-part multi-task loss:** Parent Huber (`--val-weight=2.0` initially to counteract 1/7 per-output parent gradient dilution; later `--val-weight=3.0 --child-val-weight=3.0 --rank-weight=1.5 --huber-delta=0.20` during value-calibrated polish), candidate-child Huber on single slot `out[c]`, Boltzmann move-ranking cross-entropy (temperature T = 0.35) on single slot `out[c]` (verified via 6-block central finite-difference gradient tests), active danger-zone rollouts (20%–35%), and `hasRankingSignal` pure-terminal (0.0) supervision strictly on `!anyPieceCanSpawn(b')` or `!fitsKey(b')` (never labeling stranded playable `fitsKey == true` OUT boards as 0.0).

### 2.5 Runtime Search Architecture (`chooseHybridNnbMove20`)
Forensics (Section 4) proved **100% of deaths occur after 20–25 consecutive `allOut` turns** (zero direct in-TB deaths) and that searching **strictly on `allOut` turns captures ~92% of full 2-ply gain at ~10× lower cost**. That led to our two-stage iterative-deepening runtime design (zero TB/NNUE format changes):

1. **1-Ply Hybrid (default, `--allout-ply2-top-k=0`, `--out-margin=F`):** In-TB child uses exact single-float `r + δ · V_tb(b', c)`; mixed IN/OUT turns price OUT children at `r + δ · max(0, estCont − outMargin)` (in-TB wins ties; runtime m = 0.05 is optimal once valMAE ≤ 0.05); `allOut` turns rank raw `r + δ · estCont` without margin/clamping (~0.05 ms/move 1-thread). Standalone NNUE (`--nn` only, optional `--project-scalar-nn`) evaluates raw 1-ply `r + δ · V_nn(b', c)`.
2. **Stage 1 — 2-Ply Expectimax on `allOut` Turns (`--allout-ply2-top-k=K|all`):** Fires strictly when `allOut == true` (skipped on `explore` steps and `expandCoreSiblingsNnb20` in `generate_nnb_20row`). Expands top K (or `all` = `MAX_PLACEMENTS`) ply-1 placements over all 7 next pieces `n` weighted by $P_{\text{NES}}(n \mid c)$, checking the TB first at ply 2 (`ply2AnyTB2` succeeds on ~53%–56% of `allOut` turns; mixed IN/OUT at ply 2 applies `outMargin`; sets `ply2HasTbBranch = true` iff any next-piece branch of the chosen ply-1 move hits TB). Outlined `detail::refineAllOutMovePly2Impl<EnablePly3>` (`DAS_NN_NOINLINE`), < 4 KB stack frame (960 bytes when `EnablePly3 == false`, 2,880 bytes when `true`), zero `___chkstk_darwin`, zero heap allocations.
3. **Stage 2 — Selective 3-Ply Beam on Double-Miss Turns (`--allout-ply3-beam=K1xK2`):** Runs strictly *after* Stage 1 (CLI rejects when `--allout-ply2-top-k=0` or `K1 > allOutPly2TopK`), triggering **only** on double-miss turns (`allOut && !ply2HasTbBranch` — ~5.5% of moves at 5M, ~3.7% at 15M). Reuses Stage 1's already-computed Depth-2 expectimax scores via strict weak ordering (`insertTopK20`, pinning Stage 1's exact winner at slot 0) to pick top K1 (≤ `MAX_PLY3_BEAM_K1 = 32`) ply-1 moves; per next piece `n`, screens legal replies via 1-ply NNUE to keep top K2 (≤ `MAX_PLY3_BEAM_K2 = 32`, skipping the screen buffer when `M <= K2`) ply-2 boards `b2`; evaluates full **unpruned** 1-ply expectimax over all 7 third pieces `n2` ($P_{\text{NES}}(n_2 \mid n)$) × all legal placements `b3` (TB lookup first to spot 3-move digs back into the TB, NNUE fallback otherwise). Evaluates $K_1 \cdot 49 \cdot K_2 \cdot M$ ply-3 leaves (15,680 at 4×4, M = 20 vs. 392,000 exhaustive — 25× reduction). Outlined `DAS_NN_NOINLINE` `detail::refineAllOutMovePly3Beam` (2,432-byte frame, zero `___chkstk_darwin`, zero heap allocs, register args via `HybridSearchCtx20`, strict unsigned CLI parsing in `nnb_cli_utils.hpp`).
- **Deferred / Not Needed:** 2-ply OUT → TB2 on mixed turns and 2-ply every move (captured only ~8% more gain at ~10× higher cost).
- **Standard validation suite:** 2,000 paired games, seed = 30,000,000, `1009ULL` per-game pseudo-random number generator (PRNG) stride, Level 19 100-line cap + uncapped `maxLines = 0`, reporting `empPerLine975` / `empPerLine985`.

---

## 3. Phases NNB-0, NNB-1 & NNB-2: Isolated Implementation, Baselines & Naive Scalar `V(b)`

### Phase NNB-0: Zero-Edit Isolated Implementation & Unit Verification
- [x] **Format & I/O (`nnb_io_20row.hpp`):** Implemented `SRTBN001` (`NnbTablebaseHeaderV1`, `MappedNnbTablebase`, `IndexedNnbTablebase`, `writeNnbTablebaseV1`) supporting native 20 bytes/board (scalar) and 44 bytes/board (piece), reusing `FlatBoardIndex` and `SRSTV002`, with full overflow/hostile-file validation and atomic writes.
- [x] **NNB Soft-Boundary MPI Solver (`nnb_solver_20row.hpp`, `solve_nnb_20row.cpp`):** Implemented `solve20NnbMPI` (`--mode=scalar|piece`, `--boundary-scale=F`, `--init`, `PolicyActionStore20` & `bestOutStore` with `wordsPerBoard = 7`, `!fitsKey -> 0.0`, unmasked `maxVBoard`, exact NNB Soft-MC `evaluateSoftBoundaryMcNnb20`, and `--project-scalar-from` projected scalar export $\bar{V}_{\text{NES}}(b) = \sum_c \pi_{\text{NES}}(c)\, V_{\text{NNB}}(b, c)$).
- [x] **NNB NNUE Distillation (`nnb_nnue_20row.hpp`, `train_nn_nnb_20row.cpp`):** Implemented `NnbDasNet` (`SRNNN001`, `outDim ∈ {1, 7}`), `sampleDistillDatasetNnb20` (greedy + 25% recovery + 15%–20% danger-zone rollouts, `hasRankingSignal` pure-terminal 0.0 supervision), and `trainNnbDasNet` (`PersistentWorkerPool`).
- [x] **State Generation & Benchmark (`nnb_eval_20row.hpp`, `generate_nnb_20row.cpp`, `benchmark_nnb_20row.cpp`):** Implemented `chooseEval1PlyMove10Hz`, `generate_nnb_20row` (`--seed-eval-nnb`, on-policy rollouts, `ShardedVisitCounter20`, `LiveStateGenProgress20`, `--merge-mode=pin|compete`, `nn-error` eviction, core sibling expansion, `--min-boards`), and `benchmark_nnb_20row` (`--agent=eval1ply|tbnn-nnb`, `--project-scalar-nn`, `empPerLine975`).
- [x] **Unit Tests & 3-Reviewer Sign-Off (`nnb_tb_test.cpp`):** All 5 suites passed (10,225 assertions), `npm run cpp_test_unit` (80/80), `npm run precompute_static_lint` (0 warnings), zero-edit isolation verified. **Logic** (PASS after H1–H3/M1–M5/L1–L6 fixes), **Perf & Scale** (PASS WITH FIXES, H1–H4/M1–M6/L1–L3 fixed), **Readability** (PASS WITH FIXES, M1–M4/L1–L4 fixed).

### Phase NNB-1: Baselines & Shared Neutral 1M Seed (~2 min)
- [x] **Production StackRabbit `eval1ply` (`benchmark_nnb_20row`, 2,000 games, seed = 30,000,000, 100-line cap, `1009ULL` streams):** **NES** 98,880.8 ± 2,122.5 (Goal = 2.85%, Lines = 28.17, TRT = 50.36%), **Uniform** 77,481.0 ± 1,756.9 (Goal = 1.40%, Lines = 23.34, TRT = 46.67%).
- [x] **Shared neutral 1M seed (`seed_1m.states.bin`):** seed = 10,000,000, `eval1ply` ε = 0.10, 12.81s, 320,917 games, exact 1,000,000 pure visits ≥ 2 boards (average max height 7.12, H ≥ 10 = 11.2%, boards with holes 15.4%).
- [x] **250k solver micro-benchmark:** Scalar 3.63s (8 outer), Piece 5.03s (11 outer), healthy 0-hole Tetris `maxVBoard`s.

### Phase NNB-2: Naive Scalar `V(b)` Exploration (1M Pilot + 5M Scale-Up)

#### 1M Pilot Results (`vb_pp_r0..r3` + `vb_pl_r1`, before `1009ULL` PRNG stride fix)

| Round (1M Scalar Uniform) | Mode / Margin | E[V(0)] | maxV (`maxVBoard`) | Soft-MC steps | valMAE / top-1 move accuracy (`top1`) | Uniform 100-Line Score | NES 100-Line Score | NES Goal / TB Hit |
|---|---|---:|---|---:|---|---:|---:|---|
| `vb_pp_r0` | Hard V = 0 on `seed_1m` | 0.4506 | 1.337 (H = 9, 0-hole) | 17.6 | 0.0323 / 92.1% | ~60.0k *(500 games)* | — | — / 55.0% *(Uni)* |
| `vb_pp_r1` | Soft m = 0.20 (on-policy 1M) | 0.6720 | 1.627 (H = 9, 0-hole) | 21.7 | 0.0418 / 91.2% | — | — | — |
| `vb_pp_r2` | Soft m = 0.18 (`compete`) | 0.8006 | 1.794 (H = 9, 0-hole) | 22.8 | 0.0390 / 91.8% | 88,703 ± 1,914 | 98,338 ± 2,014 | 2.65% / 69.4% |
| `vb_pp_r3` | Soft m = 0.15 (`compete`) | 0.9282 | 1.963 (H = 9, 0-hole) | 23.6 | 0.0398 / 91.6% | 102,625 ± 2,093 | 114,312 ± 2,242 | 5.40% / 71.4% |
| `vb_pl_r1` *(early bridge check)* | `PerLine` 0.975, α = 2.945, m = 0.45 | 1.8960 | 4.287 (H = 9, 0-hole) | 14.1 | 0.0529 / 92.7% | 104,301 ± 2,134 | 119,077 ± 2,321 | 8.35% / 65.2% |

#### 5M Scalar `V(b)` Results (`vb5m_pp_r0..r5`, Clean Independent `1009ULL`, 2,000 Games, seed = 30,000,000)

| Round (5M Scalar Uniform `PerPiece` 0.995) | State-Gen (`sibFillers`) | Solver Margin | E[V_pp(0)] | maxV (`maxVBoard`) | Soft-MC z (steps) | valMAE / top1 | Uniform 100-Line Score | NES 100-Line Score | NES Goal (100-line) | NES TRT / TB Hit |
|---|---|---|---:|---|---|---|---:|---:|---:|---|
| `eval1ply` (`aggro` baseline) | — | — | — | — | — | — | 77,481 ± 1,757 | 98,881 ± 2,123 | 2.85% | 50.4% / — |
| `vb5m_pp_r0` | `r5.states.bin` (5M read-only) | Hard V = 0 | 0.6142 | 1.673 (H = 10, 0-hole) | 1.55 (23.1)* | 0.0327 / 91.7% | — | — | — | — |
| `vb5m_pp_r1` | 600k games (2.05M sibling fillers) | Soft m = 0.15 | 1.3690 | 2.480 (H = 11, 0-hole) | — (42.1)* | 0.0534 / 90.8% | 111,388 ± 2,196 | 152,421 ± 2,644 | 16.30% | 45.3% / 83.8% |
| `vb5m_pp_r2` | 400k games (2.59M sibling fillers) | Soft m = 0.20 | 1.6309 | 2.764 (H = 11, 0-hole) | 1.21 (40.4) | 0.0518 / 90.9% | 129,690 ± 2,414 | 173,580 ± 2,749 | 23.95% | 45.3% / 85.8% |
| `vb5m_pp_r3` | 400k games ε = 0.06 (3.20M sibling fillers) | Soft m = 0.18 | 1.9321 | 3.114 (H = 11, 0-hole) | 1.59 (45.7) | 0.0539 / 91.5% | 142,655 ± 2,521 | 193,781 ± 2,796 | 30.40% | 45.5% / 87.4% |
| `vb5m_pp_r4` | 400k games ε = 0.06 (3.18M sibling fillers) | Soft m = 0.18 | 1.9839 | 3.172 (H = 11, 0-hole) | 0.90 (34.7) | 0.0485 / 92.3% | 162,678 ± 2,613 | 208,373 ± 2,799 | 35.90% | 45.5% / 85.8% |
| **`vb5m_pp_r5`** | **1.2M games `sibMin=20` (487k sibling fillers)** | **Soft m = 0.15** | **2.4262** | **3.640 (H = 12, 0-hole)** | **1.18 (53.3)** | **0.0539 / 90.7%** | **166,772 ± 2,642** | **221,277 ± 2,804** | **41.50%** | **45.8% / 89.5%** |
| `vb5m_pp_r5` *(Standalone NNUE)* | 171 KB, zero TB | — | — | — | — | — | — | 199,603 ± 2,712 | 34.10% | 43.9% / — |

*\*`r0`/`r1` Soft-MC ran before the `1009ULL` PRNG fix; all `r2..r5` Soft-MC and all `r1..r5` benchmark rows use true independent `1009ULL` streams. Uncapped Uniform `vb5m_pp_r5` reached 218,389 ± 5,056 (max = 1,744,400, `empPerLine975` [uncapped] = 3.3584).*

**Seven key learnings from scalar `V(b)` exploration:**
1. **1M boards is too small for NNB `PerPiece` γ = 0.995 bootstrapping; 5M is the laptop sweet spot:** At 1M, Soft-MC steps stalled around ~23 ($0.995^{23} = 0.89$), so even m = 0.15 pulled the fixed point down ~1.35 Tetrises and capped per-round climbs at +0.13. At 5M (~12 min/round), steps hit 53.3, NES TB Hit hit 89.5%, and NES 100-line score reached 221.3k (2.24× `eval1ply`) even *before* `PerLine`.
2. **Watch `sibFillers` on `--merge-mode=compete` rounds (`--sibling-min-visits=20` + `--games=1200000`):** With `--sibling-min-visits=4` and 400k games, unvisited core-sibling fillers (`TIER_SIBLING`, visits < 2) flooded 3.2M / 5M (64%) of slots, capping steps at 35–45. Raising `--sibling-min-visits=20` and running 1.2M games (76.7M moves) cut `sibFillers` to 487k (90%+ genuinely visited NNB boards), immediately jumping steps 34.7 → 53.3 (+54%), E[V_pp(0)] 1.98 → 2.43 (+22%), and NES TB Hit to 89.5%.
3. **NNB Level 19 needs gentler exploration (`--epsilon=0.06`, not 0.12):** Without mid-air adjustments on gravity-2 Level 19, ε = 0.12 cut rollout length in half (~70 → 32 moves) and drove holes above 30%; ε = 0.06 raised `inK16` to 91.8% and produced much deeper, cleaner trajectories.
4. **The NES randomizer is dramatically easier than Uniform 1/7 for NNB (+28%–33% score gap):** Even for `eval1ply`, NES beats Uniform 98.9k vs. 77.5k; for `vb5m_pp_r5`, NES beats Uniform 221.3k (41.5% goal) vs. 166.8k (24.0% goal).
5. **Reusing `vb5m_pp_r5.states.bin` gave `V(b, cur)` a massive head start:** Starting `V(b)` Round 0 on Next-Box `r5.states.bin` yielded only 67.6% hit / E[V(0)] = 0.61 because Next-Box avoids boards that NNB must handle; starting `bc5m_pp_r0` on `vb5m_pp_r5.states.bin` started immediately at ~89.5% NES TB Hit.
6. **Bug caught & fixed — per-game PRNG stride:** Seeding games with `seed + g * 0x9E3779B97F4A7C15ULL` matched `splitmix64`'s internal step increment, correlating adjacent games and inflating Soft-MC z. Switching all 5 NNB sites to `seed + g * 1009ULL` restored clean unbiased Soft-MC (z = 0.90–1.59) and independent benchmark SEs.
7. **`PerPiece` γ = 0.995 caps NNB TRT around ~45%–46%:** Even standalone 171 KB NNUE `vb5m_pp_r5.nn.bin` already hit 199.6k NES (2.0× `eval1ply`), confirming the 4-part multi-task NNB NNUE distilled cleanly; reaching 350k+ required bridging into `PerLine` to push TRT above 50%.

---

## 4. Phase NNB-3: Exact NES `V(b, cur) → V(b, prev)` Flywheel, `PerLine` γ Bracket & Forensics (5M)

Pivoted directly to **5M exact NES** (`data/l19_nnb/bc5m_*` → `bp5m_*`, `--mode=piece --rng=nes`, 44 bytes/board, ~1.0 GB RAM, ~13–20 min/round), seeding Round 0 from `vb5m_pp_r5.states.bin` and keeping `--games=1200000 --epsilon=0.06` (`sibMin = 20 → 60`, reaching `sibFillers = 0`) so 96%–100% of slots stayed genuinely visited NNB boards.

### Step 3A — Round-by-Round Training Log (`bc5m_pp_r0` → `bp5m_pl935_r1`)
- [x] **Round 0 (`bc5m_pp_r0`):** Hard MPI (V = 0) on `vb5m_pp_r5.states.bin` (5M), `PerPiece` γ = 0.995 → 338.9s (18 outer, residual 1.44e-6), **E[V_pp(0)] = 2.4414**, maxV = 4.4263 (`piece=I`, H = 11, 0 holes), Soft-MC **z = 0.32 PASS (steps = 73.76)**, 128×64 `outDim = 7` NNUE (`bc5m_pp_r0.nn.bin`, 157.0s, valMAE = 0.1918, top1 = 88.74%, p95 = +0.4519, OOD empty = 2.4540 / spire = −0.5494), 2,000 games (m = 0.15): **NES 173,202 ± 2,744** (Goal = 23.95%, TRT = 44.84%, TB Hit = 87.80%), Uniform 124,140 ± 2,351, Standalone NNUE NES 139,496 ± 2,581.
- [x] **Round 1 (`bc5m_pp_r1`):** State-gen (900k games, 212.4s, priorRetained = 3.21M, new = 1.79M, sibFillers = 1.35M) → Soft MPI (485.8s, m = 0.60 ≥ 3× valMAE, 16 outer, residual 2.49e-6) → **E[V_pp(0)] = 2.5969**, maxV = 4.5748 (`piece=I`, H = 12, 0 holes), Soft-MC **z = 0.19 PASS (steps = 65.31)** → warm 128×64 NNUE (118.0s, valMAE = 0.1944, top1 = 89.42%, regret = 0.0116, p95 = +0.4874, OOD empty = 2.6036 / spire = −0.3045) → 2,000 games (m = 0.25): **NES 178,795 ± 2,757** (Goal = 25.65%, TRT = 44.75%, TB Hit = 87.99%, uncapped NES 243,413 ± 5,652, `empPerLine975` [uncapped] = 3.5558), Uniform 132,083 ± 2,430, Standalone NNUE NES 157,789 ± 2,616 (+18.3k over `r0`). *(Diagnosis: m = 0.60 clipped frontier exits near 0.0, keeping `r0`'s Hard-TB cliff alive [median spread 2.06, +0.155 climb]; tested `--val-weight=4.0` + warm LCB `--overest-weight=4.0` boundary net to safely tighten solver margin.)*
- [x] **Round 2 (`bc5m_pp_r2`):** State-gen (1.2M games, 324.1s, 67.4M moves, in-K16 91.46%, priorRetained = 3.01M, new = 1.99M, sibFillers = 1.15M) → Soft MPI (533.7s, warm LCB4 `bc5m_pp_r1_lcb4.nn.bin` [overestimation rate 24.7%, p95 = +0.257], m = 0.25, 15 outer, residual 1.93e-6) → **E[V_pp(0)] = 2.8557** (+0.259), maxV = 4.8408 (`piece=I`, H = 11, 0 holes), Soft-MC **z = 1.70 PASS (steps = 66.33)** → warm symmetric NNUE (`--val-weight=4.0`, 129.2s, valMAE = 0.1699, top1 = 90.15%, regret = 0.0096, p95 = +0.3893) + warm LCB4 (85.5s, bias = −0.1165, overestimation rate 24.2%, 90th percentile = +0.1037, p95 = +0.2319, spire = −1.6544) → 2,000 games (m = 0.15): **NES 189,928 ± 2,786** (+11.1k, Goal = 29.85%, TRT = 44.82%, TB Hit = 88.52%, uncapped NES 266,580 ± 6,029, `empPerLine975` = 3.6696), Uniform 135,942 ± 2,485, Standalone NNUE NES 164,438 ± 2,712.
- [x] **Round 3 (`bc5m_pp_r3`):** State-gen (1.2M games, 303.4s, 68.5M moves, in-K16 89.71%, priorRetained = 3.34M, new = 1.66M, sibFillers = 757k) → Soft MPI (518.2s, warm LCB4 `bc5m_pp_r2_lcb4.nn.bin`, m = 0.15, 16 outer, residual 2.93e-6) → **E[V_pp(0)] = 3.1115** (+0.256), maxV = 5.0909 (`piece=I`, H = 12, 0 holes), Soft-MC **z = 0.70 PASS (steps = 68.56)** → warm symmetric NNUE (`--val-weight=4.0`, 132.3s, **valMAE = 0.1603**, Cal CLEAN MAE = 0.1295, top1 = 89.89%, regret = 0.0095) + warm LCB4 (88.5s, bias = −0.1153, overestimation rate 24.4%, 90th percentile = +0.1054, p95 = +0.2340, spire = −0.7009) → 2,000 games (m = 0.15): **NES 198,493 ± 2,770** (+8.6k, Goal = 32.55%, Lines = 61.43, TRT = 44.54%, TB Hit = 88.71%, **uncapped NES 295,438 ± 6,749**, max = 2,523,600, `empPerLine975` = 3.8025, `empPerLine985` = 5.2225), Uniform 146,536 ± 2,567 (+10.6k), Standalone NNUE NES 172,944 ± 2,787 (+8.5k).
- [x] **Round 4 (`bc5m_pp_r4`):** State-gen (1.2M games, 416.5s, 73.1M moves, in-K16 90.99%, priorRetained = 3.28M, new = 1.72M, sibFillers = 673k) → Soft MPI (658.7s, warm LCB4 `bc5m_pp_r3_lcb4.nn.bin`, m = 0.08, 15 outer, residual 2.80e-6) → **E[V_pp(0)] = 3.3774** (+0.266), maxV = 5.3624 (`piece=I`, H = 11, 0 holes), Soft-MC **z = 1.12 PASS (steps = 67.65)** → warm symmetric NNUE (`--val-weight=4.0`, valMAE = 0.1605, **top1 = 90.52%**, **regret = 0.0089**) + warm LCB4 (bias = −0.1071, overestimation rate 24.5%, p95 = +0.2361) → 2,000 games (m = 0.15): **NES 210,878 ± 2,808** (+12.4k, **Goal = 38.75%**, Lines = 64.89, TRT = 44.91%, TB Hit = 89.43%, `allOut` = 9.93%, **uncapped NES 334,674 ± 7,464**, Lines = 102.80, max = 2,734,400, `empPerLine975` = 3.9504), Uniform 156,177 ± 2,604, Standalone NNUE NES **187,161 ± 2,804** (+14.2k, Goal = 27.10%).
- [x] **2-Ply Expectimax on `allOut` Turns (`--allout-ply2-top-k=K|all`):** Implemented zero-alloc, < 4 KB stack `detail::refineAllOutMovePly2` in `nnb_nnue_20row.hpp` + dynamic-scheduled `benchmark_nnb_20row.cpp` + `testAllOutPly2Expectimax` in `nnb_tb_test.cpp`. Verified `nnb_tb_test` 6/6 (27,261 assertions), `cpp_test_unit` 80/80, `precompute_static_lint` 0 warnings, zero edits outside `nnb/`. **3-Reviewer Sign-Off:** Logic (PASS on re-verification), Perf & Scale (PASS on re-verification; `0xa30`/`0x860` stack frames, zero `___chkstk_darwin`, zero heap allocs), Readability (PASS WITH FIXES).
  - **`bc5m_pp_r4` (`PerPiece` 0.995, TRT ≈ 44.5%, 2,000 games paired NES 100-line, seed = 30,000,000, m = 0.15):**
    - `top-k = 0` (1-ply): 210,878 ± 2,808 (Goal = 38.75%, Lines = 64.89, 0.011 ms/move)
    - `top-k = 4`: 243,872 ± 2,605 (+33.0k, Goal = 54.35%, Lines = 75.42, `ply2AnyTB2` = 44.5%, 0.042 ms/move)
    - `top-k = 6`: 249,794 ± 2,571 (+38.9k, Goal = 57.60%, Lines = 77.17, `ply2AnyTB2` = 46.1%, 0.057 ms/move)
    - `top-k = 8`: 251,982 ± 2,538 (+41.1k, Goal = 58.05%, Lines = 77.89, `ply2AnyTB2` = 46.4%, 0.073 ms/move)
    - `top-k = 12`: 254,470 ± 2,517 (+43.6k, Goal = 59.25%, Lines = 78.69, `ply2AnyTB2` = 47.2%, 0.109 ms/move)
    - **`top-k = all`**: **262,278 ± 2,439** (**+51.4k**, **Goal = 64.10%** [+25.4 percentage points], Lines = 81.32, `ply2AnyTB2` = 49.8%, 0.180 ms/move)
- [x] **`V(b, cur) → V(b, prev)` Migration (`SRTBN002`/`SRNNN002`) & Instant A/B on `bc5m_pp_r4`:** Verified `nnb_tb_test` 7/7 (28,805 assertions, exact < 1e-9 bijection, `V_prev(tet, I) < V_prev(tet, Z)`), `precompute_static_lint` 0 warnings, 3-Reviewer Sign-Off (Logic, Perf & Scale, Readability: 0 HIGH, all fixed). Lossless conversion `bc5m_pp_r4` → `bp5m_pp_r4` (5,000,000 boards in < 1s, exact E[V(0)] = 3.377353). Cold 30-epoch `V(b, prev)` 128×64×7 NNUE (`bp5m_pp_r4.nn.bin`, 400k decisions, `--val-weight=2.0`, 175s): **valMAE = 0.0779** (−51%), **valRMSE = 0.1231** (−55%), Cal CLEAN MAE = 0.0640 (p95 = +0.1252), Cal MESSY MAE = 0.1247 (p95 = +0.2628, −63%), strictly monotonic OOD (empty = 3.377 > H12 = 0.354 > H14 = 0.300 > H16 = 0.281 > 3-hole = 0.040 > spire = −0.372). Apples-to-apples 2,000-game paired NES 100-line (m = 0.15, identical 5M TB): 1-ply **216,201 ± 2,752** (+5.3k, Goal 42.00%, 0.0056 ms/move [1.9× faster]); 2-ply `top-6` **264,914 ± 2,354** (+15.1k, Goal 65.50%, 0.0326 ms/move [1.8× faster]); 2-ply `all` **269,751 ± 2,290** (+7.5k, Goal 69.00%, Lines 84.51, 0.1022 ms/move [1.8× faster]).
- [x] **Round 5 (`bp5m_pp_r5`, `V(b, prev)` `PerPiece` γ = 0.995):** State-gen (1.2M games, 441.2s, 89.5M moves, in-K16 94.64%, priorRetained = 3.20M, new = 1.80M, sibFillers = 200k [96% visits ≥ 2]) → Soft MPI (473.0s, symmetric `bp5m_pp_r4.nn.bin`, m = 0.24 ≥ 3× valMAE, 12 outer, residual 4.72e-6) → **E[V_pp(0)] = 3.7393** (+0.362), maxV = 5.0328 (`prev=T`, H = 12, 0 holes), Soft-MC **z = 0.55 PASS (steps = 71.98)** → warm symmetric NNUE (121.0s, **valMAE = 0.0758**, **valRMSE = 0.1184**, top1 = 89.07%, regret = 0.0107, Cal CLEAN MAE = 0.0621, OOD empty = 3.744 > H12 = 0.494 > H14 = 0.328 > H16 = 0.253 > 3-hole = 0.056 > spire = −0.922) → 2,000 games (m = 0.15): 1-ply **236,641 ± 2,669** (+20.4k, Goal 51.90%, Lines 73.81, TRT 44.13%, TB Hit 90.06%, 0.0056 ms/move); 2-ply `top-6` **273,728 ± 2,292** (Goal 71.85%, Lines 85.47, `ply2AnyTB2` = 51.6%, 0.032 ms/move); 2-ply `all` **282,153 ± 2,144** (Goal 76.00%, Lines 88.09, `ply2AnyTB2` = 52.3%, 0.101 ms/move); Uncapped 1-ply **470,915 ± 10,415** (Lines 146.18, max 2,795,200, `empPerLine975` = 4.2752, `empPerLine985` = 6.1882); Standalone 171 KB NNUE **203,457 ± 2,788** (+22.1k, Goal 34.80%).
- [x] **Round 1 (`bp5m_pl_r1`, 1-time `PerLine` γ = 0.975 bridge on `bp5m_pp_r5.states.bin`):** Soft MPI (421.1s, α = 1.1433, m = 0.28 ≥ 3× α·valMAE, 10 outer, residual 2.01e-6) → **E[V_pl(0)] = 4.0402**, maxV = 5.1990 < 10.3829 (`prev=I`, H = 10, 0 holes), Soft-MC **z = 0.20 PASS (steps = 24.12, off-policy low-stack states)** → warm-scaled NNUE (103.7s, valMAE = 0.0595, valRMSE = 0.0914, top1 = 90.10%, regret = 0.0070, Cal CLEAN MAE = 0.0477, Cal MESSY MAE = 0.0827, strictly monotonic OOD 4.039 > 0.286 > 0.110 > 0.078 > 0.010 > −0.419) → 2,000 games (m = 0.15): 1-ply **246,006 ± 2,632** (+9.4k, Goal 54.10%, TRT 44.91%, TB Hit 86.22%, avgMaxH = 7.32, 0.0053 ms/move); 2-ply `top-6` **282,649 ± 2,214** (Goal 72.90%, Lines 86.95, `ply2AnyTB2` = 58.8%, 0.036 ms/move); 2-ply `all` **288,621 ± 2,078** (Goal 76.70%, Lines 89.13, `ply2AnyTB2` = 59.1%, 0.114 ms/move); Uncapped 1-ply **524,288 ± 11,515** (Lines 160.89, 90th percentile 1.27M, max 2.82M, `empPerLine975` = 4.4328); Standalone NNUE **225,868 ± 2,687** (+22.4k, Goal 47.45%).
- [x] **Round 2 (`bp5m_pl_r2`, first on-policy `PerLine` γ = 0.975 round, m = 0.18):** State-gen (1.2M games, 677.1s, 111.5M moves, in-K16 95.25%, priorRetained = 2.11M, new = 2.89M, `sibFillers` = 0 [100% visits ≥ 2]) → Soft MPI (498.2s, unscaled `bp5m_pl_r1.nn.bin`, m = 0.18, 12 outer, residual 9.19e-7) → **E[V_pl(0)] = 3.8611**, maxV = 4.5658 (`prev=Z`, H = 12, 0 holes), Soft-MC **z = 1.22 PASS (steps = 32.98, +37%)** → warm symmetric NNUE (105.4s, valMAE = 0.0484, valRMSE = 0.0762, top1 = 90.44%, regret = 0.0053, Cal CLEAN MAE = 0.0394 [p95 = +0.0883], Cal MESSY MAE = 0.0664 [p95 = +0.1490], OOD 3.867 > 0.463 > 0.157 > 0.121 > 0.063 > −1.020) → 2,000 games (m = 0.15): 1-ply **276,295 ± 2,672** (+30.3k, Goal 60.45%, Lines 79.65, **TRT 49.43%** [+4.5 percentage points], TB Hit 88.42%, 0.0066 ms/move); 2-ply `top-6` **309,466 ± 2,248** (+26.8k, Goal 77.10%, Lines 89.06, TRT 49.51%, `ply2AnyTB2` = 60.96%, 0.042 ms/move); 2-ply `all` **317,026 ± 2,075** (+28.4k, Goal 81.05%, Lines 91.35, median 341.6k, 90th percentile 398.4k, `ply2AnyTB2` = 61.17%, 0.131 ms/move); Uncapped 1-ply **661,234 ± 14,120** (+137k, Lines 191.22, 90th percentile 1.56M, max 2.95M, `empPerLine975` = 4.9119, `empPerLine985` = 7.2502); Standalone NNUE **254,020 ± 2,785** (+28.2k, Goal 52.15%, TRT 47.94%).
- [x] **Round 3 (`bp5m_pl_r3`, unscaled `PerLine` γ = 0.975, m = 0.15):** State-gen (1.2M games, 804.7s, 124.5M moves, in-K16 95.93%, rawUnique = 39.85M, priorRetained = 2.15M, new = 2.85M, `sibFillers` = 0) → Soft MPI (438.7s, unscaled `bp5m_pl_r2.nn.bin`, m = 0.15, 11 outer, residual 2.82e-6) → **E[V_pl(0)] = 3.8496**, maxV = 4.4399 (`prev=Z`, H = 9, 0 holes), Soft-MC **z = 0.44 PASS (steps = 51.91, +57%)** → warm symmetric NNUE (99.4s, valMAE = 0.0467, valRMSE = 0.0721, top1 = 90.44%, regret = 0.0052, Cal CLEAN MAE = 0.0376 [p95 = +0.0752], Cal MESSY MAE = 0.0659 [p95 = +0.1544]) → 2,000 games (m = 0.15): 1-ply **279,668 ± 2,706** (+3.4k, Goal 60.25%, Lines 79.72, TRT 50.22%, TB Hit 88.68%, avgMaxH = 7.03, 0.0060 ms/move); 2-ply `top-6` **311,184 ± 2,297** (+1.7k, Goal 76.75%, Lines 88.62, TRT 50.27%, `ply2AnyTB2` = 59.35%, 0.035 ms/move); 2-ply `all` **321,268 ± 2,066** (+4.2k, **Goal 82.50%**, Lines 91.79, TRT 50.04%, median 344.4k, 90th percentile 402.0k, max 477.2k, 0.112 ms/move); Uncapped 1-ply **681,430 ± 14,714** (+20.2k, Lines 193.87, 90th percentile 1.59M, max 3.15M, `empPerLine975` = 4.9859, `empPerLine985` = 7.3629); Standalone NNUE **260,983 ± 2,843** (+7.0k, Goal 55.65%, TRT 48.95%).
- [x] **Negative Result — Diagnostic `bp5m_pl_lift` (5M α = 1.40 upward boundary rescale test on `bp5m_pl_r3.states.bin`, m = 0.22 ≥ 3× 1.40 × 0.0467):** To test whether scaling the frozen boundary NNUE upward could cancel `bp5m_pl_r3`'s −1.58 fixed-point depression, we ran Soft MPI at α = 1.40 (395.2s, 11 outer, residual 1.24e-6) → E[V(0)] = 4.9881, maxV = 5.7540 (`prev=Z`, H = 10, 0 holes), Soft-MC z = 0.30 PASS, **steps = 16.15 (collapsed 3.2× from 51.9!)** → warm-scaled NNUE (93.3s, valMAE = 0.0480, top1 = 90.69%, regret = 0.0051, non-monotonic OOD H16 = 0.213 > H14 = 0.174) → 2,000 games (m = 0.05): 1-ply **275,163 ± 2,628** (−7.8k vs. `r3`, 61.2% goal, TRT 48.50%, avgMaxH = 7.59, TB Hit 83.7%, `allOut` = 13.3%), 2-ply `top-6` 306,532 (−6.0k), 2-ply `all` 315,714 (−5.6k, 82.85% goal), Uncapped 657,842 (`empPerLine975` = 4.881 < E[V(0)] = 4.988). **Permanent invariant established:** Scaling boundary predictions upward (α > 1.0) is structurally broken in Soft-Boundary MPI — it makes stepping *outside* the TB look strictly more profitable than staying *inside* it, causing the Bellman maximum to leap out prematurely.
- [x] **Round 1 (`bp5m_pl95_r1`, `PerLine` γ = 0.950, downward α = 0.72, m = 0.12 on `bp5m_pl_r3.states.bin`):** Soft MPI (377.7s, 10 outer, residual 7.14e-7) → **E[V_95(0)] = 2.6428**, maxV = 3.0568 < 5.3910 (`prev=Z`, H = 9, 0 holes), Soft-MC **z = 0.14 PASS (steps = 29.47)**.
  - **High-danger NNUE (`bp5m_pl95_r1.nn.bin`, 51.6k H ≥ 12, 1.59M `termChild`, OOD H14 = −0.059 / H16 = −0.039):** 2,000 games (m = 0.05): 1-ply **286,230 ± 2,986** (56.6% goal, TRT 54.2%), 2-ply `top-6` **327,508 ± 2,521** (+15.0k, 74.8% goal, TRT 54.8%), 2-ply `all` **337,171 ± 2,305** (**+15.9k**, median 364.4k, 90th percentile 425.2k, max 503.2k, 79.8% goal, **TRT 54.5%**), Uncapped 1-ply 630,107 (170.2 lines, `empPerLine975` = 5.165 > `r3`'s 4.986), Standalone NNUE 264,676.
  - **Clean matched-guide NNUE (`bp5m_pl95_r1_clean.nn.bin`, 335k `parentInTb`, 15.2k H ≥ 12, 459k `termChild`, valMAE = 0.0317, top1 = 91.18%, regret = 0.0033, Cal MESSY p95 = +0.0885, OOD H14 = +0.109, H16 = +0.170):** 1-ply 281,697 (54.3% goal, TRT 55.5%), 2-ply `top-6` 321,314 (69.9% goal), 2-ply `all` 333,954 (median 370.0k, 76.3% goal, TRT 55.1%), Standalone NNUE **267,308 ± 2,783**.
- [x] **Round 2 (`bp5m_pl95_r2`, on-policy `PerLine` γ = 0.950, m = 0.11):** State-gen (1.2M games, 781.3s, 125.6M moves, in-K16 95.48%, rawUnique = 42.5M, priorRetained = 2.23M, new = 2.77M, `sibFillers` = 0, H ≥ 10 = 15.4%, H ≥ 12 = 2.1%) → Soft MPI (442.4s, unscaled `bp5m_pl95_r1_clean.nn.bin`, m = 0.11 ≥ 3.47× valMAE, 10 outer, residual 1.53e-6) → **E[V_95(0)] = 2.6146**, maxV = 3.0283 < 5.3910 (`prev=S`, H = 7, 0 holes), Soft-MC **z = 0.13 PASS (steps = 39.85, +35%)** → warm symmetric NNUE (146.1s, 600k decisions, `--danger-frac=0.35`, `--recover-frac=0.20`, H ≥ 12 = 29.3k, `termChild` = 908k, **valMAE = 0.0313**, **top1 = 91.36%**, **regret = 0.0031**, **Cal MESSY p95 = +0.0723**, OOD clean_H12 = +0.24, clean_H14 = +0.086, clean_H16 = +0.174):
  - **Paired 2,000 games with `r2.nn` (m = 0.05):** 1-ply 284,414 (m = 0.10: 284,803, 53.5% goal, **TRT 56.0%**), 2-ply `top-6` 323,945 (median 366.8k, 69.8% goal, TRT 56.0%), 2-ply `all` **334,298 ± 2,481** (median 374.0k, 90th percentile 428.0k, 75.7% goal, **TRT 55.6%**), Uncapped 1-ply 585,960 (154.3 lines, max 3.21M, `empPerLine975` = 5.188), Standalone NNUE 263,607 (54.0% goal, TRT 50.3%).
  - **Cross-check `r2.tb` + `r1.nn` (5M champion):** 1-ply jumped **+4.7k** to **289,125** (Goal 57.5%, +5.3 percentage points), 2-ply `top-6` jumped **+6.2k** to **330,134** (median 372.0k, 90th percentile 436.4k, TRT 56.3%, Goal 72.3%), 2-ply `all` jumped **+3.9k** to **338,178 ± 2,419** (**median 375.2k, 90th percentile 436.4k**, max 500.0k, Goal 76.8%, TRT 55.9%, `allOut` = 13.1%, 0.154 ms/move — matching production StackRabbit 200 ms `b = -2` *with* next box [338.3k, 55.1% TRT] at 1,270× faster speed and zero next box).
- [x] **Round 1 (`bp5m_pl935_r1`, `PerLine` γ = 0.935, downward α = 0.78, m = 0.09 on `bp5m_pl95_r2.states.bin` — Bracketing Check):** Soft MPI (375.5s, 9 outer, residual 2.93e-6) → **E[V_935(0)] = 2.1026**, maxV = 2.4995 < 4.2421 (`prev=S`, H = 7, 0 holes), Soft-MC **z = 0.56 PASS (steps = 42.51)** → warm-scaled high-danger NNUE (161.2s, `--danger-frac=0.35 --danger-eps=0.50`, no unscaled guide: 328.5k `parentInTb`, **56.5k H ≥ 12**, **2.01M `termChild`**, **valMAE = 0.0252**, **top1 = 91.69%**, **regret = 0.0027**, **clean OOD H14 = −0.051, H16 = −0.009**) → 2,000 games (m = 0.05): 1-ply 266,890 ± 3,281 (−22.2k vs. 0.950, Goal 42.5%, TRT 58.0%, `allOut` = 15.2%), 2-ply `top-6` 314,627 ± 2,881 (−15.5k, Goal 63.0%, TRT 56.9%, 90th percentile 439.2k), 2-ply `all` 321,641 ± 2,788 (−16.5k, median 365.6k, 90th percentile 439.2k, Goal 67.3%, TRT 56.5%, `allOut` = 15.6%), Uncapped 1-ply 441,090 ± 9,759 (113.8 lines, `empPerLine975` = 5.025), Standalone NNUE 232,551 ± 3,019 (Goal 39.4%, TRT 49.9%). Cleanly bracketed **γ = 0.950** as the 5M 100-line peak (0.975: 321.3k → **0.950: 338.2k** → 0.935: 321.6k).

### Step 3B — Consolidated 5M γ Comparison Chart (2,000 Paired NES 100-Line Games, seed = 30,000,000)

| Discount Regime (Checkpoint) | Runtime m | 1-Ply (Goal) | 2-Ply `top-6` (Goal) | 2-Ply `all` (Goal) | Median / 90th % (`all`) | TRT (`all`) | `allOut` (`all`) | Uncapped 1-Ply (Lines) | Standalone NNUE |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `eval1ply` (`aggro`, zero TB) | — | 98,881 (2.9%) | — | — | — | 50.4% | — | — | — |
| `PerPiece` γ = 0.995 (`bp5m_pp_r5`) | 0.15 | 236,641 (51.9%) | 273,728 (71.9%) | 282,153 (76.0%) | — | 44.1% *(1-ply)* | ~9.5% | 470,915 (146.2) | 203,457 (34.8%) |
| `PerLine` γ = 0.975 (`bp5m_pl_r3`) | 0.05 / 0.15* | 283,002 (61.0%) | 312,494 (75.5%) | 321,268* (82.5%) | 344k / 402k | 50.0% | **9.7%** | **681,430 (193.9)**† | 260,983 (55.7%) |
| **`PerLine` γ = 0.950** (`bp5m_pl95_r2 + r2.nn`) | 0.05 | 284,414 (52.2%) | 323,945 (69.8%) | 334,298 (75.7%) | 374k / 428k | 55.6% | 13.2% | 585,960 (154.3) | 263,607 (54.0%) |
| **`PerLine` γ = 0.950** (`bp5m_pl95_r2 + r1.nn`) | 0.05 | **289,125 (57.5%)** | **330,134 (72.3%)** | **338,178 (76.8%)** | **375k / 436k** | 55.9% | 13.1% | — | **264,676 (57.8%)** |
| `PerLine` γ = 0.935 (`bp5m_pl935_r1`) | 0.05 | 266,890 (42.5%) | 314,627 (63.0%) | 321,641 (67.3%) | 366k / 439k | **56.5%** | 15.6% | 441,090 (113.8) | 232,551 (39.4%) |

*\*`bp5m_pl_r3`: 1-ply and `top-6` shown at m = 0.05; 2-ply `all` measured at m = 0.15 (~322.5k at m = 0.05). †On 200 paired games, `bp5m_pl_r3` **2-ply `allOut` Uncapped** reached **1,347,346 ± 67,419** (382.9 avg lines, 50.4% TRT).*

| Discount Regime (Solver Health) | Effective Horizon | On-Policy Rounds | E[V(0)] | Soft-MC steps (z) | NNUE valMAE / top1 | Uncapped `empPerLine975` |
|---|---|---:|---:|---|---|---:|
| `PerPiece` γ = 0.995 (`bp5m_pp_r5`) | 200 pieces | r5 | 3.7393 | 72.0 (0.55) | 0.0758 / 89.1% | 4.275 |
| `PerLine` γ = 0.975 (`bp5m_pl_r3`) | 40 lines | r3 | 3.8496 | **51.9** (0.44) | 0.0467 / 90.4% | 4.986 |
| `PerLine` γ = 0.950 (`bp5m_pl95_r2`) | 20 lines | r2 | 2.6146 | 39.9 (0.13) | 0.0313 / 91.4% | **5.188** |
| `PerLine` γ = 0.935 (`bp5m_pl935_r1`) | 15.4 lines | r1 | 2.1026 | 42.5 (0.56) | **0.0252 / 91.7%** | 5.025 |

### Step 3C — Deep Forensics & Search-Depth Verification (`bp5m_pl_r3`)
1. **Runtime `--out-margin` sweep (2,000 paired NES 100-line games, seed = 30,000,000):**
   - 1-ply: m = 0.00: 282,896 (TRT 50.8%) | m = 0.05: 283,002 | m = 0.08: 281,583 | m = 0.10: 281,059 | m = 0.15: 279,668.
   - 2-ply `top-6`: m = 0.00: 312,661 | m = 0.05: 312,494 | m = 0.10: 309,527 | m = 0.15: 311,184.
   - Because `V(b, prev)` `PerLine` NNUEs are cleanly calibrated (valMAE ≤ 0.047), runtime m = 0.05 beats m = 0.15 by +1.3k–3.3k.
2. **True NNB MC (400 games/board, `allOutPly2=top6`) vs. Stored 5M `bp5m_pl_r3` & Next-Box 5M:**

| Probe Board | `bp5m_pl_r3` (TB/NN, `childHit`) | **True NNB MC** (`bp5m_pl_r3` policy) | Distortion | Next-Box 5M |
|---|---:|---:|---:|---:|
| `empty` | 3.850 (TB, 58.6%) | **5.434** | −1.584 (−29%) | 6.540 (TB) |
| `flat_well_H4` / `H6` / `H8` | 4.304 (77.2%) / 4.214 (58.6%) / 3.791 (25.0%) | 5.761 / 5.736 / 5.243 | −1.45 to −1.52 | 6.773 / 6.670 / 6.133 |
| `flat_well_H10` *(dead flat wall)* | 1.537 (NN, OUT) | **0.489** | **+1.048 (overest)** | 2.903 (TB) |
| `slope_well_H6` / `H8` / `H10` | 4.340 (68.5%) / 4.338 (46.2%) / 4.319 (32.9%) | 5.682 / 5.697 / **5.763** | **slope inverted!** | 6.766 / 6.684 / 6.589 |
| `slope_well_H12` | 3.852 (NN, OUT) | **5.445** | −1.593 | 5.837 (NN) |
| `flat_well_H4_1hole` | 2.616 (NN, OUT) | **4.501** | **−1.885 (−42%)** | 5.428 (NN) |

3. **Soft-MC exit & margin-depression audit (4,000 games):** 4,000/4,000 games exited the 5M TB at average exit length 52.4 steps (16.1 lines, average discount factor 0.7154), earning 1.7995 in-TB reward (implied infinite-horizon value 6.32) and exiting at average max height 7.84, 1.43 holes, where average V_nn = 3.0496 (−0.15 = 2.900, immediate margin tax 0.1073) vs. true continuation 5.080 (−2.18 gap). Subtracting −m across rounds compounded into a depressed fixed point (3.85 vs. 5.43), weakening `PerLine` 0.975's Single burn penalty $0.033 - 0.025 \cdot V(0)$ by 1.63× (−0.063 vs. −0.103) and inverting `slope_H6 > H8 > H10`.
4. **Death & burn autopsy (`bp5m_pl_r3`, m = 0.15):**
   - **Deaths (0 direct in-TB deaths):** 1-ply (2,000 games): **795/795 (100%)** after an average of 20.2 consecutive `allOut` moves (≥ 5: 99.7%, 40.8% started clean 0-hole at average height 8.61, 1.90 holes). 2-ply `allOut` (500 games): **92/92 (100%)** after an average of 24.6 `allOut` moves (≥ 5: 98.9%, 38.0% started clean 0-hole at average height 9.15, 2.13 holes).
   - **Burns:** 86.1% in-TB, 0.5% mixedOut, 13.4% `allOut`; 55.5% clean 0-hole (H ≤ 7: 21.5% [87.2% open col-9 well, 74.8% had an in-TB stack], H = 8..9: 21.5%, H ≥ 10: 12.5%). Internal-hole breakdown (200 games 2-ply, 7,110 burns): **53.2% clean 0-hole + 30.4% col-9 skim overhang only = 83.6% zero internal holes** (only 16.4% dug a real internal hole).
5. **2-ply scope, selective 3-ply, & Next-Box strict-NNB comparisons (seed = 30,000,000, m = 0.05):**
   - **2-ply search scope (500 paired games):** 1-ply 276,873 (59.8% goal, 50.6% TRT, 0.5s) → 2-ply `allOut` only (`all`) **318,860** (80.2% goal, 50.5% TRT, 10.2s) → 2-ply OUT → TB2 mixed + `allOut` 322,213 (81.8% goal, 51.1% TRT, 97.8s) → 2-ply EVERY move (`top-12`) 322,767 (79.2% goal, 51.7% TRT, 70.2s). (2-ply `allOut` captures ~92% of full 2-ply gain at ~10× lower cost.)
   - **Selective 3-ply on `allOut` ply-2 TB-miss & uncapped 2-ply (200 paired games):** 2-ply `allOut` (100-line) 322,820 ± 6,244 (83.0% goal, 92.6 lines, 49.7% TRT, 0.75 ms/move) → **3-ply `allOut`-ply2-miss (4×4) 332,254 ± 5,980** (+9.4k, **85.5% goal**, 93.7 lines, 50.9% TRT, fires 3.57% of moves, 2.34 ms/move) → **2-ply `allOut` UNCAPPED 1,347,346 ± 67,419** (**382.9 avg lines**, 50.4% TRT, 0.86 ms/move).
   - **Next-Box 5M/20M playing strict NNB via $E_n[V_{\text{nb}}(b', n)]$ (500 paired games):** `NB-5M` (`perline975_r3`): 1-ply 230,848 (36.8% goal, 51.1% TRT, 29.4% `allOut`), 2-ply `allOut` 312,602 (72.6% goal, 52.2% TRT, 25.1% `allOut`). `NB-20M` (`perline975_20m`): 1-ply 241,688 (38.0% goal, 52.4% TRT, 19.8% `allOut`), 2-ply `allOut` 301,759 (68.2% goal, 52.3% TRT, 16.5% `allOut`). Dedicated 5M NNB beat `NB-20M` by **+41k 1-ply / +19.5k 2-ply (γ = 0.975)** and **+47k 1-ply / +36.4k 2-ply (γ = 0.950)**.

### Step 3D — Controlled High-Stack Calibration A/B (`bp5m_pl95_r2_deps50.nn.bin`)
- [x] **Controlled A/B (`--danger-frac=0.35 --danger-eps=0.50` vs. `r2.nn` 0.35/0.35, identical TB/guide/init/seed):**

| NNUE paired with **`bp5m_pl95_r2.nnb.tb.bin`** (2,000 paired games, m = 0.05) | `parentInTb` / `termChild` / H ≥ 12 | valMAE / top1 | OOD H12 / H14 / H16 | **1-Ply (Goal)** | **2-Ply `top-6` (Goal)** | **2-Ply `all` (Goal)** | **Standalone (Goal / TRT)** |
|---|---|---|---:|---:|---:|---:|---:|
| `r2.nn` (0.35 / 0.35, control) | 490k / 908k / 29.3k | 0.0313 / 91.4% | +0.24 / +0.086 / +0.174 *(inverted)* | 284.4k (52.2%) | 323.9k (69.8%) | 334.3k (75.7%) | 263.6k (54.0% / 50.3%) |
| `r2_deps50.nn` (0.35 / 0.50, test) | 491k / 939k / 29.8k | **0.0303** / 91.4% | **+0.32 / +0.057 / +0.036** *(monotonic)* | 282.1k (52.3%) | 321.3k (68.6%) | 334.1k (75.0%) | 259.4k (51.1% / 50.5%) |
| `r1.nn` (0.20 / 0.35, 87% OUT!) | 50k / **1,588k** / **51.6k** | 0.0470 / 95.4% | **+0.46 / −0.059 / −0.039** *(monotonic)* | **289.1k (57.5%)** | **330.1k (72.3%)** | **338.2k (76.8%)** | **264.7k (57.8% / 47.1%)** |

**Takeaway (falsified simple H16 > H14 explanation & decoupling insight):** Raising `--danger-eps` 0.35 → 0.50 with `--guide-nn` active barely changed H ≥ 12 volume (29.3k → 29.8k, because higher danger-eps tops out danger games faster); it fixed OOD monotonicity cleanly and tightened valMAE (0.0313 → 0.0303), **but did NOT capture `r1.nn`'s +4k–6k Hybrid gain** (Uncapped 576,790 vs. `r2.nn`'s 585,960). Instead, `r1.nn`'s edge came from its out-of-TB-heavy / high-terminal training mix (87.4% `!parentInTb`, 1.59M `termChild`, overestimation rate 35.9%, H14/H16 < 0), making it a survival-focused `allOut` rescue net (Standalone Goal = 57.8%, TRT = 47.1% vs. `r2_deps50`'s 51.1% / 50.5%). This motivated decoupling the **solver boundary NNUE** (clean, matched-guide, symmetric, valMAE ≈ 0.030, monotonic OOD — never passing an unscaled higher-value `--guide-nn` on downward bridges) from the **runtime `allOut` rescue NNUE** (where pairing an aggressive 56%-TRT TB with a survival-biased out-of-TB rescue net added +4k–6k / +3–5 percentage points Goal at 5M, motivating later LCB and out-of-TB digout supervision at 15M).

**Why `PerLine` γ = 0.950 peaked at 5M & memoryless drought hazard math:** Under γ = 0.975, `bp5m_pl_r3` (2-ply `allOut`) survived **382.9 uncapped lines (1.35M average score)** — its 83% 100-line goal is pure memoryless drought hazard ($e^{-100/383} \approx 77\%$; reaching 90%+ goal requires ~700–1,000 uncapped lines). At 5M, γ = 0.975 also compounded frontier margin drag (−1.58 fixed-point depression); dropping to γ = 0.950 cut horizon compounding > 2×, lifted TRT 50.0% → 55.9%, won 100-line by +16.9k (338.2k), AND beat 0.975 on 0.975's own uncapped metric (`empPerLine975` = 5.188 vs. 4.986).

---

## 5. Phase NNB-4: Scaling to 15M Boards on Hetzner CCX43 (`bp15m_pl95_r1..r2` & γ Bracket)

### Local Glossary
- **Pin vs. Compete Merge Modes:** When *growing* a tablebase (5M → 15M), `pin` keeps all 5M existing boards and adds 10M newly visited boards. When *refining* at a fixed cap (15M → 15M), `compete` lets newly discovered boards evict stale unvisited prior boards.
- **NNUE-Error Eviction Priority (`nn-error`):** When more candidate boards qualify than fit in the 15M cap, boards where the NNUE disagrees most with the tablebase (plus newly discovered frontier boards) take priority over boards the NNUE already predicts accurately.

### Why We Added 2-Ply `allOut` Rollouts to State Generation & Cloud Workflow
In normal Next-Box Tetris, 1-ply play already survived ~94% of games, so 1-ply state generation matched runtime play closely. In No-Next-Box Tetris, 1-ply died on almost half of all games (52%–57% survival vs. 77%–81% at 2-ply/3-ply), filling state sets with 1-ply blunder trajectories instead of the high-stack recovery bridges that 2-ply/3-ply actually use. Adding `--allout-ply2-top-k=4` to `generate_nnb_20row` (verified in a timing probe to capture 98% of `top-6`'s move-length and visits ≥ 2 board yield at 1.43× higher speed, +28% longer games and +38% more qualified boards/game than 1-ply) let us run two clean 15M rounds plus γ bracketing and final held-out testing on a single 16-core, 64 GB RAM Hetzner CCX43 virtual machine in Helsinki (with CCX53 as the larger sizing option; ~€0.18/hour, ~6 hours ≈ **€1.10 total**).

**Cloud workflow engineering lesson:** Routing all cloud operations through a single wrapper script (`remote_nnb.sh` backed by `hetzner_cloud_init.yaml`, later generalized to `remote_tb.sh` in [remote_vm_compute.md](../remote_vm_compute.md)) — covering ~90-second bootstrap, remote login config management, one-way code sync protecting remote `data/` and `build/`, detached `tmux` jobs with exit-code sentinels, resumable transfers, and an `init-vm` fallback if Cloud Config is forgotten — prevented manual SSH mistakes and made spinning up ephemeral virtual machines routine. Minimal seed bundle (~287 MB): `bp5m_pl95_r2.states.bin` (76 MB), `bp5m_pl95_r2.nnb.tb.bin` (210 MB), `bp5m_pl95_r2.nn.bin` (171 KB), and `bp5m_pl95_r1.nn.bin` (171 KB), plus an optional 286 MB `bp5m_pl_r3.{states,nnb.tb,nn}.bin` reference bundle for probing γ = 0.955–0.960.

### Phase NNB-4 Implementation & Execution Checklist
- [x] **Step 4.1 — Local code upgrades & 3-reviewer sign-off before cloud launch:**
  - Added `--allout-ply2-top-k=K|all` to `generate_nnb_20row.cpp` (greedy moves only; skips `explore` steps and `expandCoreSiblingsNnb20`; rejected with `--seed-eval-nnb`; logs `allOutPly2`).
  - Added selective Stage-2 `--allout-ply3-beam=K1xK2` to `nnb_nnue_20row.hpp`, `benchmark_nnb_20row.cpp`, and `nnb_cli_utils.hpp`, plus Test 6 unit tests in `nnb_tb_test.cpp` (CLI parsers, transitive `insertTopK20`, trigger guards, exact 3-ply TB3 re-entry + K1/K2 pruning, asymmetric NES Markov `P(n2|n)` & `prev=n2` slot lookup, non-vacuous ply-3 spawn-death avoidance).
  - **Verification & 3-Reviewer Sign-Off:** `./build/nnb_tb_test` 8/8 (28,877 assertions), `cpp_test_unit` 80/80, `precompute_static_lint` 0 warnings, `-Wall -Wextra -Werror` & `-DNDEBUG` clean, zero `___chkstk_darwin` / zero heap allocs (`chooseHybridNnbMove20`: 2,640 bytes, `evalPostLockExpectimax1Ply`: 1,200 bytes, `refineAllOutMovePly2Impl<false>`: 960 bytes [shrank 70% from 3,200 bytes after review], `<true>`: 2,880 bytes, `refineAllOutMovePly3Beam`: 2,432 bytes). **Logic, Perf & Scale, Readability: PASS (0 HIGH / 0 MEDIUM / 0 LOW on re-audit)** — caught a subtle non-transitive epsilon-tie bug in top-K insertion and eliminated ~320 dead stack-prologue stores.
  - **Paired 200-game beam-shape smoke on `bp5m_pl95_r2` + `r1.nn` (seed = 30,000,000, m = 0.15, `allOutPly2=all`, 7 threads):** 2-ply `all` (0×0): 332,558 ± 7,866 (median 367.2k, Goal 75.5%, 0.150 ms/move) → +3-ply 4×4: **340,360 ± 7,258** (+7.8k, median 375.6k, Goal 80.5% [+5.0 percentage points], `ply3` 5.54%, `ply3AnyTB3` 46.14%, 0.507 ms/move) | 8×2: **340,754 ± 7,324** (+8.2k, median 376.4k, Goal 81.0% [+5.5 percentage points], `ply3` 5.55%, `ply3AnyTB3` 45.27%, 0.522 ms/move) | 6×3: **339,886 ± 7,223** (+7.3k, median 375.6k, Goal 79.5% [+4.0 percentage points], `ply3` 5.52%, `ply3AnyTB3` 45.05%, 0.593 ms/move) | 3×5: **341,074 ± 7,208** (+8.5k, median 375.6k, Goal 80.5% [+5.0 percentage points], `ply3` 5.59%, `ply3AnyTB3` 46.05%, 0.506 ms/move).
- [x] **Step 4.2 — Scaled γ = 0.950 to 15M pure visits ≥ 2 boards on Hetzner CCX43 (`bp15m_pl95_r1..r2`):**
  - **Round 1 (`bp15m_pl95_r1`, `pin` 5M → 15M, `--allout-ply2-top-k=4`):** `r1-gen` (120 min, `--epsilon=0.08 --out-margin=0.08 --nn=bp5m_pl95_r2_deps50.nn.bin`, exact 15M [5M prior + 10M new], `sibFillers` = 0, in-K16 94.93%) → `r1-solve` (15 min in RAM, m = 0.10 ≥ 3.30× valMAE, α = 1.0): **E[V_95(0)] = 2.708246** (+0.094 vs. 5M), maxV = 3.1011 < 5.3910 (H = 7, 0 holes), Soft-MC **z = 0.05 PASS, steps = 70.06 (+76% vs. 5M's 39.85)** → `r1-nn` (1.7 min, warm 128×64×7, 600k decisions, `--danger-frac=0.35`, `--danger-eps=0.50`, `--val-weight=2.0`): valMAE = 0.0347, top1 = 90.95%, regret = 0.0037, MESSY p95 = +0.1010, monotonic OOD (H12 = +0.0025 > H14 = −0.1674 > H16 = −0.2113).
  - **Round 2 (`bp15m_pl95_r2`, `compete` 15M → 15M, `--allout-ply2-top-k=4`):** `r2-gen` (87 min, 2.16M games, m = 0.09, `--target-boards=20000000`, exact 15M [9.995M retained + 5.005M new], `sibFillers` = 0, in-K16 94.61%) → `r2-solve` (13.6 min in RAM, m = 0.12 ≥ 3.46× valMAE, 11 outer, residual 1.96e-6): **E[V_95(0)] = 2.740294** (+0.032 vs. R1, +0.126 vs. 5M), maxV = 3.1253 (H = 7, 0 holes), Soft-MC **z = 2.29 PASS, steps = 69.78** → `r2-nn` (1.7 min): valMAE = 0.0341, top1 = 91.48%, regret = 0.0034, Cal ALL bias = +0.0005 / p95 = +0.0767, MESSY p95 = +0.1081, strictly monotonic OOD (H12 = +0.1667 > H14 = −0.3088 ≥ H16 = −0.3181, 3-hole = −0.0994, spire = −0.8076).
  - **Matched NNUE beat old 5M rescue net:** Cross-checking `r2.tb` + `5M_r1.nn` lost −2.7k on 2-ply `all` (339.4k) and −3.0k on 3-ply 3×5 (347.0k) — once 15M `r2.nn` achieved clean negative OOD monotonicity with `--danger-frac=0.35 --danger-eps=0.50`, the matched NNUE cleanly won across every tier.
  - **Local persistence:** Archived `bp15m_pl95_r1.{states,nnb.tb,nn}.bin` (859 MB), `bp15m_pl95_r2.{states,nnb.tb,nn}.bin` (859 MB), `bp15m_pl96_r1.nn.bin`, `bp15m_pl94_r1.nn.bin`, and full verbatim CCX43 logs (`phase_nnb4_ccx43_raw_logs.txt`, 15/15 jobs, 1,137 lines, 85 KB) locally before deleting the virtual machine.
- [x] **Step 4.3 — 15M γ = 0.940 / 0.950 / 0.960 bracketing probes (reusing `bp15m_pl95_r2.states.bin`, zero new state-gen, downward bridges α ≤ 1.0):**
  - **`bp15m_pl96_r1` (γ = 0.960, downward `bp5m_pl_r3` × 0.88, m = 0.14):** 855.4s solve (12 outer / 190 inner, residual 1.20e-6, `warmMatched` = 3,811,968, E[V(0)] = 3.256435, maxV = 3.6716 < 6.6378 [H = 9, 0 holes], Soft-MC 3.2709 ± 0.0089, z = 1.63 PASS, steps = 53.35), NNUE (134.4s, 600k decisions, valMAE = 0.0356, RMSE = 0.0583, top1 = 90.61%, regret = 0.0044, Cal ALL bias = −0.0010 / 90th percentile = +0.0490 / p95 = +0.0810, MESSY p95 = +0.1211, strictly monotonic OOD empty = 3.259, H12 = +0.421 > H14 = −0.126 > H16 = −0.191, 3-hole = +0.015, spire = −1.086).
  - **`bp15m_pl94_r1` (γ = 0.940, downward `bp15m_pl95_r2` × 0.83, m = 0.10):** 731.8s solve (9 outer / 159 inner, residual 7.10e-6, `warmMatched` = 15,000,000, E[V(0)] = 2.393125, maxV = 2.7606 < 4.5610 [H = 6, 0 holes], Soft-MC 2.3906 ± 0.0076, z = 0.33 PASS, steps = 68.61), NNUE (128.8s, 595.5k decisions, valMAE = 0.0279, RMSE = 0.0428, top1 = 91.13%, regret = 0.0033, Cal ALL bias = +0.0021 / 90th percentile = +0.0432 / p95 = +0.0643, MESSY p95 = +0.0899, OOD empty = 2.394, H12 = +0.217, H14 = −0.176, H16 = −0.099, 3-hole = −0.110, spire = −0.718).
  - **15M v2-boundary γ bracket conclusion:** **γ = 0.950 (`bp15m_pl95_r2`)** won the 100-line objective at 15M too (0.940: 344.1k [58.6% TRT, 75.0% goal] → **0.950: 351.1k [57.4% TRT, 80.3% goal]** → 0.960: 347.1k [55.7% TRT, 82.5% goal]), while 0.960 won Uncapped (1.35M, 359 lines) and Standalone NNUE (277.1k).
- [x] **Step 4.4 — Phase NNB-4 Held-Out Gate (seed = 700,000, 2,000 paired games, 16 threads):** Passed with zero overfitting — 15M `bp15m_pl95_r2` 3-ply 4×4 hit **351,817 ± 2,320** (3.42× / +249.0k over `eval1ply`'s 102,811; 1.64× faster than 5M 3-ply 6×3's 349,119), Uncapped 2-ply `all` hit **1,213,090** (316.9 lines), Standalone 171 KB NNUE hit **277,316**.

**Honest takeaway on 5M → 15M scaling with 3-ply search:** Comparing held-out 5M + 3-ply 6×3 (**349,119 ± 2,227**, 82.25% goal, 56.09% TRT, 0.231 ms/move) against 15M + 3-ply 4×4 (**351,817 ± 2,320**, 80.60% goal, 57.29% TRT, **0.141 ms/move**) proved that **selective 3-ply search + a calibrated 0.034-error NNUE substitutes for a surprising amount of tablebase capacity**. Scaling 5M → 15M delivered big gains at shallow depths (+17k at 1-ply, +88k uncapped 1-ply, +1.2 percentage points TRT) and cut 3-ply latency **1.64×** (`allOut` 12.5% → 8.1%, `ply3` trigger 5.25% → 3.68%), while showing 30M+ for 100-line Level 19 would have clear diminishing returns compared to improving messy-board evaluation (Phases NNB-5 / 5B).

### Complete Phase NNB-4 Metrics Archive (16-Thread Hetzner CCX43, Level 19 NES, 2,000 Games unless noted)

#### Table A. CCX43 State-Gen Timing Probe (2,000 Games, ε = 0.08, m = 0.08, seed = 19,000,000) & Full State-Gen Runs

| Run | `--allout-ply2-top-k` | Wall | Games | Moves (moves/game) | `inK16` | `rawUnique` | `allOutPly2 %` | Output (`prior + new`, `sibFill`) | `avgMaxH` / H ≥ 10 / H ≥ 12 / `withHoles` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `timing-probe` | 0 | 0.53s | 2,000 | 166,816 (83.4) | 94.08% | 140,557 | 0% | 8,057 (0 + 8,057, 0) | 5.90 / 2.8% / 0.0% / 7.5% |
| `timing-probe` | 4 | 6.41s | 2,000 | 213,368 (106.7) | 94.87% | 180,915 | 39.13% | 11,156 (0 + 11,156, 0) | 6.06 / 3.1% / 0.0% / 7.4% |
| `timing-probe` | 6 | 9.16s | 2,000 | 218,248 (109.1) | 94.67% | 184,489 | 39.30% | 11,495 (0 + 11,495, 0) | 6.06 / 3.1% / 0.0% / 7.4% |
| `r1-gen` (`pin`) | 4 | 7,184s (120 min) | 2,275,318 | 245.97M (108.1) | 94.93% | 86.09M | 38.72% | 15.0M (5.0M + 10.0M, 0) | 7.32 / 14.4% / 2.1% / 66.5% |
| `r2-gen` (`compete`) | 4 | 5,221s (87 min) | 2,162,785 | 216.78M (100.2) | 94.61% | 81.04M | 34.04% | 15.0M (9.995M + 5.005M, 0) | 7.18 / 12.7% / 1.8% / 67.7% |

#### Table B. `bp15m_pl95_r1` Validation (seed = 30,000,000, γ = 0.950, m = 0.05)

| Config | Score (Mean ± SE) | Median / 90th % / Max | Goal (100-line) | Lines | TRT | TB Hit | `allOut` (`ply2TB2`) | `ply3` (`ply3TB3`) | `empPL975` | ms/move |
|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|
| 1-ply | 295,672 ± 3,079 | 353.6k / 436.8k / 518.4k | 54.90% | 76.64 | 57.25% | 90.10% | 9.09% | — | 5.141 | 0.0028 |
| 2-ply `top-6` | 330,316 ± 2,705 | 377.2k / 439.6k / 519.2k | 70.85% | 85.58 | 57.27% | 90.79% | 8.42% (50.5%) | — | 5.486 | 0.0148 |
| 2-ply `all` | 337,069 ± 2,583 | 378.0k / 439.2k / 519.2k | 74.20% | 87.70 | 56.95% | 90.50% | 8.71% (49.8%) | — | 5.547 | 0.0468 |
| 3-ply 3×5 | 347,521 ± 2,374 | 379.6k / 439.6k / 502.4k | 79.25% | 90.37 | 56.99% | 90.95% | 8.25% (53.1%) | 3.87% (40.1%) | 5.648 | 0.1368 |
| 3-ply 4×4 | 348,821 ± 2,335 | 380.0k / 439.6k / 502.4k | 79.70% | 90.73 | 56.96% | 90.99% | 8.22% (53.5%) | 3.82% (41.0%) | 5.661 | 0.1424 |
| Uncapped 1-ply | 631,840 ± 13,832 | 428.0k / 1.51M / 3.34M | 54.90% | 164.34 | 56.98% | 89.60% | 9.57% | — | 5.354 | 0.0028 |
| Standalone NNUE | 274,650 ± 3,124 | 324.8k / 422.0k / 518.4k | 48.85% | 72.67 | 55.75% | — | — | — | 4.888 | 0.0032 |

#### Table C. `bp15m_pl95_r2` Validation (seed = 30,000,000, γ = 0.950 — Full Margin, Ply, Beam-Shape & Cross-Check Matrix)

| Config | m | Score (Mean ± SE) | Median / 90th % / Max | Goal (100-line) | Lines | TRT | TB Hit | `allOut` (`ply2TB2`) | `ply3` (`ply3TB3`) | `empPL975` | ms/move |
|---|---:|---:|---|---:|---:|---:|---:|---|---|---:|---:|
| 1-ply | 0.03 | 301,066 ± 3,091 | 359.6k / 439.6k / 520.4k | 56.75% | 77.28 | 57.99% | 90.20% | 8.77% | — | 5.217 | 0.0028 |
| 1-ply | 0.05 | 301,367 ± 3,095 | 360.0k / 439.6k / 520.4k | 57.35% | 77.43 | 57.93% | 90.50% | 8.64% | — | 5.218 | 0.0028 |
| 1-ply | 0.08 | 300,929 ± 3,088 | 359.6k / 439.2k / 520.4k | 57.35% | 77.36 | 57.90% | 90.75% | 8.56% | — | 5.209 | 0.0028 |
| 1-ply | 0.10 | 301,796 ± 3,088 | 359.6k / 439.6k / 520.4k | 57.60% | 77.59 | 57.90% | 90.89% | 8.49% | — | 5.213 | 0.0028 |
| 2-ply `top-6` | 0.05 | 335,651 ± 2,664 | 379.2k / 441.2k / 520.4k | 72.60% | 86.50 | 57.68% | 91.01% | 8.11% (52.9%) | — | 5.556 | 0.0146 |
| 2-ply `top-6` | 0.10 | 331,092 ± 2,717 | 378.0k / 440.0k / 520.4k | 70.85% | 85.53 | 57.52% | 91.21% | 8.20% (51.6%) | — | 5.507 | 0.0146 |
| 2-ply `all` | 0.05 | 342,121 ± 2,534 | 380.0k / 441.2k / 520.4k | 75.85% | 88.44 | 57.45% | 90.85% | 8.27% (52.6%) | — | 5.614 | 0.0448 |
| 2-ply `all` | 0.10 | 338,376 ± 2,584 | 379.2k / 440.0k / 520.4k | 74.40% | 87.65 | 57.32% | 91.12% | 8.28% (51.7%) | — | 5.573 | 0.0445 |
| 3-ply 3×5 | 0.05 | 349,942 ± 2,362 | 380.8k / 441.6k / 520.4k | 79.85% | 90.48 | 57.42% | 91.01% | 8.11% (54.1%) | 3.72% (40.7%) | 5.693 | 0.1336 |
| 3-ply 3×5 | 0.10 | 347,684 ± 2,402 | 380.4k / 440.0k / 520.4k | 78.40% | 89.91 | 57.43% | 91.31% | 8.08% (53.8%) | 3.74% (39.1%) | 5.670 | 0.1317 |
| 3-ply 4×4 | 0.05 | 350,770 ± 2,343 | 380.8k / 441.6k / 520.4k | 80.25% | 90.69 | 57.42% | 91.06% | 8.05% (54.3%) | 3.68% (41.3%) | 5.702 | 0.1386 |
| 3-ply 4×4 | 0.10 | 349,345 ± 2,360 | 380.8k / 440.0k / 520.4k | 79.10% | 90.39 | 57.39% | 91.33% | 8.06% (53.9%) | 3.71% (39.6%) | 5.685 | 0.1383 |
| 3-ply 8×2 | 0.05 | 350,321 ± 2,362 | 380.8k / 441.2k / 520.4k | 79.75% | 90.57 | 57.42% | 90.93% | 8.18% (54.1%) | 3.76% (40.7%) | 5.693 | 0.1444 |
| 3-ply 8×2 | 0.10 | 349,263 ± 2,361 | 380.8k / 440.0k / 520.4k | 79.25% | 90.46 | 57.31% | 91.24% | 8.15% (53.9%) | 3.75% (39.4%) | 5.679 | 0.1435 |
| **3-ply 6×3** | **0.05** | **351,127 ± 2,342** | **381.2k / 441.6k / 520.4k** | **80.25%** | **90.75** | **57.44%** | **91.05%** | **8.06% (53.9%)** | **3.71% (40.3%)** | **5.702** | **0.1528** |
| 3-ply 6×3 | 0.10 | 350,067 ± 2,341 | 380.8k / 440.0k / 520.4k | 79.50% | 90.60 | 57.35% | 91.37% | 8.02% (54.2%) | 3.67% (39.3%) | 5.689 | 0.1508 |
| **3-ply 6×4** | **0.05** | **351,104 ± 2,334** | **381.2k / 441.6k / 520.4k** | **80.35%** | **90.81** | **57.39%** | **91.04%** | **8.07% (54.1%)** | **3.71% (40.9%)** | **5.705** | **0.1865** |
| 3-ply 6×4 | 0.10 | 349,823 ± 2,348 | 380.8k / 440.0k / 520.4k | 79.20% | 90.53 | 57.38% | 91.32% | 8.06% (53.9%) | 3.72% (39.3%) | 5.689 | 0.1845 |
| Uncapped 1-ply | 0.05 | 674,263 ± 14,454 | 472.4k / 1.57M / 3.26M | 57.35% | 173.86 | 57.65% | 90.01% | 9.11% | — | 5.448 | 0.0028 |
| Uncapped 1-ply | 0.10 | 664,458 ± 14,098 | 490.0k / 1.49M / 3.33M | 57.60% | 171.09 | 57.77% | 90.34% | 9.04% | — | 5.445 | 0.0028 |
| Uncapped 2-ply `all` (200 games) | 0.05 | 1,181,634 ± 66,962 | 985.2k / 2.97M / 3.26M | 75.50% | 308.12 | 56.75% | 89.90% | 9.16% (52.0%) | — | 5.846 | 0.0514 |
| Uncapped 2-ply `all` (200 games) | 0.10 | 1,146,546 ± 64,872 | 920.8k / 2.69M / 3.47M | 77.50% | 299.50 | 56.63% | 90.09% | 9.29% (48.1%) | — | 5.831 | 0.0514 |
| Standalone NNUE | — | 271,911 ± 3,179 | 324.0k / 422.4k / 498.4k | 47.80% | 71.56 | 56.13% | — | — | — | 4.876 | 0.0033 |
| Cross `r2 TB + 5M_r1 NN` 2-ply `all` | 0.05 | 339,383 ± 2,502 | 377.2k / 439.2k / 520.4k | 76.05% | 88.60 | 56.70% | 90.77% | 8.71% (51.7%) | — | 5.577 | 0.0477 |
| Cross `r2 TB + 5M_r1 NN` 2-ply `all` | 0.10 | 339,837 ± 2,492 | 377.6k / 439.2k / 520.4k | 75.85% | 88.63 | 56.79% | 90.90% | 8.72% (51.5%) | — | 5.584 | 0.0478 |
| Cross `r2 TB + 5M_r1 NN` 3-ply 3×5 | 0.05 | 346,977 ± 2,362 | 378.8k / 439.6k / 520.4k | 79.15% | 90.31 | 56.93% | 91.13% | 8.36% (53.8%) | 3.86% (41.3%) | 5.652 | 0.1387 |
| Cross `r2 TB + 5M_r1 NN` 3-ply 3×5 | 0.10 | 345,897 ± 2,386 | 378.4k / 439.6k / 520.4k | 78.55% | 90.01 | 56.94% | 91.34% | 8.28% (54.1%) | 3.80% (41.1%) | 5.647 | 0.1348 |

#### Table D. `bp15m_pl96_r1` (γ = 0.960) & `bp15m_pl94_r1` (γ = 0.940) Full Bracketing Matrix (seed = 30,000,000)

| Probe & Config | m | Score (Mean ± SE) | Median / 90th % / Max | Goal (100-line) | Lines | TRT | TB Hit | `allOut` (`ply2TB2`) | `ply3` (`ply3TB3`) | `empPL975` | ms/move |
|---|---:|---:|---|---:|---:|---:|---:|---|---|---:|---:|
| `pl96` 1-ply | 0.05 | 296,709 ± 2,979 | 354.0k / 423.6k / 497.6k | 59.30% | 78.61 | 55.52% | 90.00% | 8.75% | — | 5.100 | 0.0028 |
| `pl96` 2-ply `all` | 0.05 | 337,580 ± 2,389 | 370.0k / 435.6k / 486.4k | 78.35% | 89.58 | 55.38% | 90.54% | 8.19% (53.1%) | — | 5.507 | 0.0444 |
| `pl96` 3-ply 4×4 | 0.05 | 344,524 ± 2,264 | 375.2k / 436.4k / 498.8k | 81.40% | 91.28 | 55.51% | 90.96% | 7.78% (56.1%) | 3.42% (43.7%) | 5.572 | 0.1294 |
| `pl96` 3-ply 6×3 | 0.05 | 344,686 ± 2,259 | 375.2k / 436.4k / 498.8k | 81.40% | 91.30 | 55.53% | 90.99% | 7.74% (56.2%) | 3.39% (43.9%) | 5.572 | 0.1396 |
| `pl96` 1-ply | 0.08 | 298,510 ± 2,960 | 354.0k / 424.0k / 497.6k | 59.55% | 78.98 | 55.64% | 90.47% | 8.54% | — | 5.126 | 0.0028 |
| `pl96` 2-ply `all` | 0.08 | 338,078 ± 2,378 | 373.6k / 426.8k / 485.2k | 78.40% | 89.74 | 55.39% | 91.00% | 7.98% (53.1%) | — | 5.519 | 0.0433 |
| **`pl96` 3-ply 4×4** | **0.08** | **347,050 ± 2,229** | 377.2k / 435.6k / 518.8k | **82.45%** | 91.76 | 55.69% | 91.51% | 7.48% (56.9%) | 3.22% (43.8%) | 5.598 | 0.1231 |
| `pl96` 3-ply 6×3 | 0.08 | 346,682 ± 2,237 | 376.8k / 435.6k / 518.8k | 82.50% | 91.72 | 55.65% | 91.50% | 7.48% (56.9%) | 3.22% (43.8%) | 5.593 | 0.1339 |
| `pl96` Uncapped 1-ply | 0.05 | 698,956 ± 15,027 | 495.2k / 1.67M / 3.22M | 59.30% | 185.35 | 55.48% | 89.65% | 9.09% | — | 5.335 | 0.0028 |
| `pl96` Uncapped 2-ply (200 games) | 0.05 | 1,351,232 ± 72,307 | 1.13M / 3.01M / 3.24M | 78.00% | 359.24 | 55.26% | 90.31% | 8.42% (53.2%) | — | 5.865 | 0.0490 |
| `pl96` Standalone NNUE | — | 277,148 ± 2,975 | 325.6k / 418.4k / 501.2k | 51.50% | 75.43 | 53.60% | — | — | — | 4.864 | 0.0033 |
| `pl94` 1-ply | 0.03 | 287,893 ± 3,249 | 344.0k / 440.4k / 524.0k | 50.35% | 72.99 | 58.99% | 89.39% | 9.56% | — | 5.122 | 0.0028 |
| `pl94` 2-ply `all` | 0.03 | 330,917 ± 2,844 | 378.8k / 443.2k / 538.8k | 69.10% | 84.34 | 58.55% | 89.58% | 9.36% (48.8%) | — | 5.547 | 0.0501 |
| `pl94` 3-ply 4×4 | 0.03 | 343,071 ± 2,651 | 382.0k / 444.4k / 538.8k | 74.85% | 87.46 | 58.52% | 89.93% | 9.01% (51.0%) | 4.42% (38.3%) | 5.660 | 0.1617 |
| `pl94` 3-ply 6×3 | 0.03 | 342,234 ± 2,676 | 382.4k / 444.0k / 538.8k | 74.15% | 87.19 | 58.58% | 89.96% | 8.98% (50.9%) | 4.41% (37.9%) | 5.651 | 0.1755 |
| `pl94` 1-ply | 0.05 | 288,638 ± 3,244 | 343.6k / 441.6k / 524.0k | 50.20% | 73.10 | 59.06% | 89.56% | 9.57% | — | 5.135 | 0.0028 |
| `pl94` 2-ply `all` | 0.05 | 332,558 ± 2,801 | 378.8k / 442.8k / 539.6k | 69.45% | 84.71 | 58.59% | 89.94% | 9.16% (49.5%) | — | 5.575 | 0.0491 |
| **`pl94` 3-ply 4×4** | **0.05** | **344,052 ± 2,624** | **382.4k / 443.6k / 539.6k** | 74.95% | 87.60 | **58.62%** | 90.31% | 8.78% (51.5%) | 4.26% (37.9%) | 5.676 | 0.1548 |
| `pl94` 3-ply 6×3 | 0.05 | 343,162 ± 2,642 | 382.4k / 443.2k / 539.6k | 74.20% | 87.37 | 58.63% | 90.29% | 8.81% (51.4%) | 4.28% (37.2%) | 5.668 | 0.1698 |
| `pl94` Uncapped 1-ply | 0.05 | 548,579 ± 11,974 | 387.2k / 1.29M / 3.35M | 50.20% | 138.90 | 59.09% | 89.11% | 10.00% | — | 5.329 | 0.0028 |
| `pl94` Uncapped 2-ply (200 games) | 0.05 | 879,142 ± 60,729 | 612.8k / 2.24M / 3.39M | 63.00% | 225.70 | 58.00% | 88.43% | 10.69% (45.4%) | — | 5.665 | 0.0624 |
| `pl94` Standalone NNUE | — | 266,029 ± 3,301 | 307.6k / 436.0k / 520.8k | 43.85% | 68.71 | 57.58% | — | — | — | 4.824 | 0.0033 |

#### Table E. Phase NNB-4 Untouched Held-Out Gate (seed = 700,000, Level 19 NES, 2,000 Paired Games, m = 0.05, 16-Thread CCX43)

| Model & Config | Score (Mean ± SE) | Median / 90th % / Max | Goal (100-line) | Lines | TRT | TB Hit | `allOut` (`ply2TB2`) | `ply3` (`ply3TB3`) | `empPL975` | ms/move |
|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|
| `eval1ply` (`aggro`, zero TB) | 102,811 ± 2,106 | 77.6k / 236.8k / 482.0k | 2.60% | 29.32 | 50.31% | — | — | — | 2.721 | 0.0006 |
| 5M `bp5m_pl95_r2` 2-ply `all` | 337,080 ± 2,456 | 375.2k / 436.4k / 502.0k | 75.90% | 88.84 | 55.97% | 85.80% | 13.03% (55.4%) | — | 5.544 | 0.0712 |
| 5M `bp5m_pl95_r2` 3-ply 6×3 | 349,119 ± 2,227 | 378.0k / 436.8k / 502.0k | **82.25%** | 91.84 | 56.09% | 86.29% | 12.54% (58.2%) | 5.25% (46.7%) | 5.656 | 0.2312 |
| 15M `bp15m_pl95_r2` 1-ply | 298,142 ± 3,125 | 357.6k / 438.0k / 505.6k | 55.85% | 76.68 | 57.89% | 90.30% | 8.81% | — | 5.184 | 0.0028 |
| 15M `bp15m_pl95_r2` 2-ply `top-6` | 334,975 ± 2,660 | 378.4k / 440.4k / 505.6k | 72.15% | 86.34 | 57.69% | 90.93% | 8.18% (51.9%) | — | 5.565 | 0.0146 |
| 15M `bp15m_pl95_r2` 2-ply `all` | 340,425 ± 2,546 | 379.2k / 440.4k / 505.6k | 75.05% | 88.08 | 57.39% | 90.67% | 8.43% (51.8%) | — | 5.612 | 0.0459 |
| **15M `bp15m_pl95_r2` 3-ply 4×4** | **351,817 ± 2,320** | **380.8k / 440.4k / 505.6k** | 80.60% | 91.14 | 57.29% | 91.01% | 8.08% (54.5%) | 3.68% (41.8%) | **5.718** | **0.1409** |
| **15M `bp15m_pl95_r2` 3-ply 6×3** | **351,469 ± 2,333** | **380.8k / 440.8k / 505.6k** | 80.50% | 91.02 | 57.33% | 91.03% | 8.07% (54.7%) | 3.66% (42.0%) | 5.712 | 0.1526 |
| 15M Uncapped 1-ply (2,000 games) | 656,095 ± 14,313 | 451.2k / 1.57M / 3.33M | 55.85% | 168.84 | 57.83% | 89.79% | 9.31% | — | 5.408 | 0.0028 |
| 15M Uncapped 2-ply `all` (200 games) | **1,213,090 ± 66,809** | 971.6k / 2.94M / 3.28M | 79.50% | 316.92 | 56.63% | 90.09% | 8.97% (51.7%) | — | 6.015 | 0.0525 |
| 15M Standalone 171 KB NNUE | **277,316 ± 3,118** | 332.8k / 422.0k / 540.4k | 48.80% | 73.00 | 56.15% | — | — | — | 4.924 | 0.0033 |

---

## 6. Phase NNB-5: Dig Crisis Benchmark Suite (`SRDIG001`) & Crisis Search Investigation

### Local Glossary
- **Triple-Miss Turn:** A crisis turn where ply 1, all 2-ply replies, and the 3-ply beam search all fail to find any path back into the 15M tablebase.
- **Dig Crisis Benchmark Suite (`SRDIG001`):** 500 independent, objectively playable triple-miss positions (`dig_suite_l19_500.dig.bin`), harvested on disjoint seed = 40,000,000 and evaluated on paired future piece streams (seed = 50,000,000), concentrating crisis turns > 20×.
- **Healthy Recovery (V_TB ≥ 2.00) & Recovery Value:** An episode counts as *recovered* only upon reaching an authoritative TB board with V_TB ≥ 2.00 (~73% of empty board 2.74) within 60 pieces. *Recovery Value* (`RecoveryVal`) is the exact discounted Bellman return `earnedNorm + discSoFar * V_TB` (0.0 continuation on top-out or unrecovered timeout — zero self-grading), with cluster-robust SE across the 500 boards.
- **Transposition Table:** A cache avoiding re-evaluation of identical boards reached via different piece orders (e.g., S then Z vs. Z then S).
- **Paired Monte Carlo Rollouts:** Simulating multi-piece continuations (8–14 pieces deep) from each candidate first placement using identical random NES piece sequences across candidates so piece luck cancels out.
- **Zero-Diff Game Subset:** Games in a paired benchmark that never trigger a specialized component (here, games that never hit a triple-miss turn), yielding identically zero score delta.

### Pre-Suite Diagnostic Probes & Building the Suite
- [x] **Pre-suite diagnostic probes (`scratch/tt_probe.cpp`, `scratch/ply3_trigger_ab.cpp`):**
  1. **Transposition tables aren't worth the complexity at 3-ply:** Across 50 real 15M double-miss turns, duplicate rate was only 2.2% at `b2`, 11.7% at `b3` OUT leaves (1.13× theoretical speedup cap), and 21.3% at 4-ply K3 = 3 `b3` nodes (1.27× cap).
  2. **0/7 double-miss 3-ply trigger already captures ~94% of full `allOut` 3-ply gain at half the cost:** Histogram of ply-2 TB-hitting next pieces on `allOut` turns (n = 7,662): 0/7: 45.5%, 1/7: 14.6%, 2/7: 14.2%, 3/7: 11.3%, 4/7: 8.7%, 5/7: 3.9%, 6/7: 1.5%, 7/7: 0.3%. On 400 paired games (seed = 30,000,000, `bp15m_pl95_r2`, m = 0.05, 4×4): 0/7 trigger 352,451 (81.75% goal, 0.226 ms/move) vs. all-`allOut` missing pieces 352,981 (+530, 82.25%, 0.415 ms/move) vs. all-`allOut` all OUT ply-2 353,194 (+743, 82.25%, 0.472 ms/move).
- [x] **Built Dig Crisis Benchmark Suite (`SRDIG001`, commit `75dc648`):** `nnb_dig_suite_20row.hpp`, `dig_benchmark_nnb_20row.cpp`, Test 8 in `nnb_tb_test.cpp`. Verified 9/9 suites (28,924 assertions), `cpp_test_unit` 80/80, `precompute_static_lint` 0, 1-thread == 4-thread bit-identical harvest & eval, zero `___chkstk_darwin`, and **3-Reviewer Sign-Off** (removed `Timeout` self-grading NNUE fallback, unified physical `sampleNextPiece`, dynamic work-stealing, symmetric `SRDIG001` hostile-file tests).
- **Harvested suite (`dig_suite_l19_500.dig.bin`):** 500 independent triple-miss positions (≤ 1/game, objective `isPlayableDigState20` filter) from 1,020 games (49.0% yield, 22.27s on 8 threads, seed = 40,000,000). Not hopeless ruins: average max height 10.71 (H ≥ 10: 69.2%, H ≥ 12: 39.8%, H ≥ 14: 13.2%), average holes 2.57, **100.0% `fitsK16`** (≥ 10 holes: 0.0%).

### Dig Suite Search Ladder (`dig_suite_l19_500.dig.bin`, `bp15m_pl95_r2`, m = 0.05, seed = 50,000,000)

#### Table A. Full 500 × 4 = 2,000 Paired Episodes (Expectimax Depth/Width Ladder + Legacy `eval1ply`)

| Agent | `RecoveryVal` (± cluster-SE) | Recovered (V ≥ 2.0) | Top-Out | Timeout | AnyTB | Cond. Pieces / Lines | ms/move (8 threads) |
|---|---:|---:|---:|---:|---:|---|---:|
| `tb-only` (1-ply, no NN) | 0.1396 ± 0.0088 | 0.15% ± 0.09% | 99.85% | 0.00% | 0.80% | 4.7 / 3.3 | 0.0003 |
| Legacy `eval1ply (AGGRO)` | 0.7940 ± 0.0276 | 27.70% ± 1.30% | 70.30% | 2.00% | 30.75% | 14.9 / 7.7 | 0.001 |
| Legacy `eval1ply (SAFE)` | 0.7937 ± 0.0275 | 28.70% ± 1.32% | 68.70% | 2.60% | 31.75% | 15.1 / 7.9 | 0.001 |
| Standalone 171 KB NNUE (`--nn-only`, 1-ply) | 0.7789 ± 0.0283 | 29.05% ± 1.35% | 70.70% | 0.25% | 31.65% | 11.4 / 6.3 | 0.0053 |
| Hybrid 1-ply | 0.7782 ± 0.0284 | 28.95% ± 1.35% | 70.85% | 0.20% | 31.60% | 11.2 / 6.2 | 0.0055 |
| Hybrid 2-ply `all` | 1.3178 ± 0.0288 | 52.50% ± 1.53% | 46.70% | 0.80% | 53.70% | 14.1 / 7.7 | 0.7788 |
| Hybrid 3-ply 4×4 (champ) | 1.4788 ± 0.0281 | 59.45% ± 1.54% | 39.50% | 1.05% | 60.45% | 14.2 / 7.8 | 4.4709 |
| Hybrid 3-ply 6×6 | 1.4982 ± 0.0273 | 60.50% ± 1.51% | 38.40% | 1.10% | 61.50% | 14.3 / 7.8 | 10.1889 |
| Hybrid 3-ply 8×6 | 1.5009 ± 0.0272 | 60.65% ± 1.51% | 38.10% | 1.25% | 61.70% | 14.4 / 7.8 | 13.3641 |
| 3-ply 4×4 + 4-ply 2×2×1 *(reverted)* | 1.4897 ± 0.0273 | 59.90% ± 1.53% | 39.30% | 0.80% | 60.75% | 14.3 / 7.8 | 10.5693 |
| 3-ply 4×4 + 4-ply 3×2×1 *(reverted)* | 1.4968 ± 0.0271 | 60.45% ± 1.53% | 38.70% | 0.85% | 61.30% | 14.3 / 7.9 | 13.8156 |

#### Table B. Paired 500 × 1 = 500 Episodes (Legacy StackRabbit 200 ms `b = -2` NNB vs. TB-Grounded Paired Rollouts)

| Agent (500 × 1 identical paired futures) | `RecoveryVal` | Recovered (V ≥ 2.0) | Top-Out | Timeout | AnyTB | Cond. Pieces / Lines | Wall / Speed |
|---|---:|---:|---:|---:|---:|---|---:|
| Hybrid 3-ply 4×4 (reference) | 1.4527 ± 0.0439 | 58.80% ± 2.20% | 40.40% | 0.80% | 60.20% | 13.9 / 7.7 | 33.8s (8 threads, 4.09 ms/move) |
| Legacy StackRabbit 200 ms `b = -2` (depth = 8, `AGGRO`, NNB `rt = 60`) | 1.4629 ± 0.0402 | **64.40% ± 2.14%** | **31.60%** | 4.00% | **65.40%** | 19.3 / 10.2 | 517.1s (4 threads, 193.5 ms/move 1-thread) |
| `[1]` `Eval-AGGRO` rollouts (`TripleMiss`, `all→top6`, 32+96, L = 10, TB+NN) | **1.5516 ± 0.0420** | 62.80% ± 2.16% | 34.40% | 2.80% | 64.40% | 15.2 / 8.1 | 69.0s (8 threads, 8.60 ms/move) |
| `[2]` `Eval-SAFE` rollouts (`TripleMiss`, `all→top6`, 32+96, L = 10, TB+NN) | 1.5407 ± 0.0418 | 62.20% ± 2.17% | 35.40% | 2.40% | 63.80% | 15.2 / 8.2 | 73.8s (8 threads) |
| `[3]` `Eval-AGGRO` rollouts (`TripleMiss`, `all→top6`, 32+96, L = 14, TB+NN) | 1.5216 ± 0.0415 | 62.60% ± 2.17% | 34.80% | 2.60% | 64.00% | 16.5 / 8.8 | 95.6s (8 threads) |
| `[4]` `Eval-AGGRO` rollouts (`DoubleMiss` no 3-ply, `all→top6`, 32+96, L = 10, TB+NN) | 1.5462 ± 0.0421 | 61.60% ± 2.18% | 35.20% | 3.20% | 62.80% | 15.7 / 8.4 | 66.7s (8 threads) |
| `[5]` `Hybrid-1ply NNUE` rollouts (`TripleMiss`, `top8→top4`, 16+48, L = 10, TB+NN) | 1.4566 ± 0.0426 | 58.40% ± 2.21% | 41.20% | 0.40% | 59.80% | 14.2 / 7.7 | 135.3s (8 threads, 16.83 ms/move) |

**Three core insights from the Dig Suite ladder:**
1. **Full-tree 4-ply beam hit a wall (reverted):** Cleanly verified (10/10 suites, 28,965 assertions, Logic & Perf PASS), then reverted after 4-ply 3×2×1 (60.45%, 13.8 ms/move) failed to beat 3-ply 6×6 (60.50%, 10.2 ms/move). Recovering from a triple-miss takes ~14 pieces (~8 lines), so 75.7% of ply-4 turns still miss the TB (`ply4AnyTB4` = 24.33%), and aggressive 1-ply NNUE interior screening (K2 = 2, K3 = 1) prunes away valid digs.
2. **Legacy StackRabbit 200 ms beat 3-ply 4×4 by +5.6 percentage points recovery (64.4% vs. 58.8%, −8.8 percentage points top-outs)** because paired Monte Carlo rollouts bypass the $7^d$ branching wall, looking 8–10 pieces deep (~4 µs/step) — its only weakness was burning 10.2 lines vs. 7.7 (keeping `RecoveryVal` flat at 1.463).
3. **TB-grounded `eval.cpp` rollouts (`[1]`) hit 1.5516 `RecoveryVal` (−6.0 percentage points top-outs, 8.1 lines)** by combining deep rollout survival with exact TB line-value awareness — whereas rolling out with our own 1-ply NNUE (`[5]`, 1.4566, 58.4%) gave zero gain in twice the time, proving our clean-stack NNUE had correlated OOD blind spots on messy 2–5-hole boards.

### Full-Game Paired Validation (1,000 Games, seed = 30,000,000, Level 19 100-Line, 8 Threads) & 54.7% Zero-Diff Split

| Arm (`bp15m_pl95_r2`, m = 0.05) | Mean Score | Paired ΔScore vs. Base | Goal % (ΔGoal) | TRT % | `RollTurns` | ms/move (8 threads) |
|---|---:|---:|---:|---:|---:|---:|
| `[Base]` Hybrid 3-ply 4×4 | 350,702 ± 3,299 | — | 80.80% | 57.20% | 0.00% | 0.236 |
| **`[1A]` `TripleMiss` `Eval-AGGRO` (32+96, L = 10, TB+NN)** | **352,427 ± 3,227** | **+1,725 ± 2,085 (z = +0.83)** | **82.40% (+1.60%)** | 56.88% | 2.08% | 0.415 |
| `[1B]` `TripleMiss` `Eval-AGGRO` FAST (16+48, L = 10, TB+NN) | 350,850 ± 3,238 | +147 ± 2,209 (z = +0.07) | 81.50% (+0.70%) | 56.84% | 2.19% | 0.378 |
| `[1C]` `DoubleMiss` NO-3PLY (32+96, L = 10, TB+NN) | 351,354 ± 3,236 | +651 ± 2,589 (z = +0.25) | 81.60% (+0.80%) | 56.89% | 4.21% | 0.461 |
| `[1D]` `TripleMiss` `Eval-AGGRO` (32+96, L = 8, Legacy `fastEval` leaf) | 347,576 ± 3,354 | −3,126 ± 2,201 (z = −1.42) | 81.90% (+1.10%) | 56.68% | 1.77% | 0.427 |

- **Why `RecoveryVal` beat raw survival:** `[1D]` (scoring leaves with legacy `fastEval`) raised goal +1.1 percentage points yet *lost* −3,126 points by burning Tetris lines (56.68% TRT); `[1A]` (TB+NN leaf) beat `[1D]` by +4,851 points.
- **Game-level crisis exposure & 54.7% zero-diff split:** Across all 1,000 baseline games, Any `allOut` = 98.2% (982/1,000), Any `DoubleMiss` = 74.3% (743/1,000), and Any `TripleMiss` = 45.3% (453/1,000). All **547/1,000 (54.7%)** games with zero triple-miss reached 100 lines (100.0% goal, 400,631 mean — identically zero-diff for any triple-miss specialist). Conditional on the **453/1,000** active triple-miss games (57.62% goal, 290,413 mean, containing all 192 losses), `[1A]` delivered **+3,808 points/game** and **+3.53 percentage points goal** (57.62% → 61.15%).
- **Strategic takeaway:** Pure search tweaks on triple-miss turns hit a ~+2k–4k full-game ceiling because both 1-ply evaluators were weak on messy boards — motivating Phase NNB-5B to fix the neural value function directly.

---

## 7. Phase NNB-5B: Solving Messy-Board Starvation — Iterative Bellman Distillation (`SRDIGT01`) & `featureVersion = 3` Dig Features

### Local Glossary
- **Digout Teacher Dataset (`SRDIGT01`):** A frozen binary dataset of real out-of-TB crisis decisions harvested on disjoint seeds (60,000,000+), storing exact raw 20×10 boards (preserving `!fitsKey` boards) and supervised multi-ply target values for every legal candidate move, split strictly by `sourceGame` so train and validation never share correlated boards.
- **Iterative Bellman Bootstrapping:** Repeatedly using the newly trained NNUE at the leaves of 2-ply/3-ply expectimax searches to generate deeper, sharper messy-board training targets for the next round — propagating exact TB values 4–8 plies outward without any `eval.cpp` heuristics.
- **Hole-Weight Rows (`holeWeight` / `isHoleWeightRow`):** Distinct rows containing at least one filled block sitting strictly above a sealed (non-tuckable) hole — the minimum number of line clears needed to uncover all holes.
- **Swiss Cheese / Alternating Burn Shelves (`holeCapRows`, `holeCapCount`, `diagAdjHoles1`, `diagAdjHoles2`):** Messy stacks where holes sit misaligned on consecutive rows so clearing one row uncovers only the top hole while deeper holes remain buried. Diagonal shifts by 1 column (`diagAdjHoles1`) are especially punishing because almost every tetromino placed to fill the upper hole overhangs the lower hole; shifts by 2 columns (`diagAdjHoles2`) collide with 3-wide pieces while still allowing 2-wide placements.
- **Warm-Start Inertia:** When expanding a pre-trained NNUE with new input features (zero-initializing the new weights), existing hidden units remain specialized to old inputs and under-utilize the new features compared to training from scratch.
- **Value-Calibrated Polish:** A short, low-learning-rate warm fine-tuning pass shifting weight back toward clean TB value accuracy (lower `--dig-frac`, higher value weight than ranking weight, tighter Huber threshold) so one unified network excels at both clean calibration and crisis digging.

### Root Cause & Shared Teacher Architecture (`SRDIGT01`)
In `sampleNnbDistillDataset20`, every playable out-of-TB child (`fitsKey == true`, `cid == INVALID_BOARD_ID`, next piece can spawn) had been **dropped from supervision** — leaving `bp15m_pl95_r2.nn.bin` with zero non-zero targets anywhere on the messy H = 9–15, 2–6-hole digout manifold. We built one shared frozen teacher format (`SRDIGT01`) to cleanly separate **data starvation (5B.1)** from **dig feature engineering (5B.2)** and **spatial architecture (5B.3)**:
- **Binary format (`nnb_dig_teacher_20row.hpp`, `harvest_dig_teacher_nnb_20row.cpp`, commit `dcb236e`, atomic `.tmp.<pid>` + `rename` writes, ~87 MB budget for 60k decisions):**
  - `DigTeacherHeader` (64 bytes): `magic = "SRDIGT01"`, `version = 1`, `numDecisions`, `totalMoves`, `level`, `rngMode`, `discountMode`, `nnbMode`, `reserved0 = 0`, `gamma`, `harvestSeed`, `rolloutHorizon`, `rolloutCount`.
  - `DigTeacherDecisionRec[numDecisions]` (56 bytes each): raw `uint16_t rows[20]` (preserves `!fitsKey` boards), `moveOffset`, `moveCount`, `curPiece`, `crisisTier` (1 = `allOut`/`ply2TB2`, 2 = `DoubleMiss`/`ply3TB3`, 3 = `TripleMiss`), `hasRolloutQ`, `sourceGame`, `vParentBellman`.
  - `DigTeacherMoveRec[totalMoves]` (56 bytes each): raw `uint16_t afterRows[20]`, `linesCleared`, `flags` (`inTb`, `isTerminal`, `childSupervised`), `contBellman`, `qBellman`, `qRollout`.
- **Harvest policy & exact dual teacher targets:** Play `bp15m_pl95_r2` (`allOutPly2=all`, `allOutPly3=4x4`, m = 0.05) on seed = 60,000,000 (80% greedy + 20% recovery/danger at ε = 0.15 across H = 8..16, 1–8 holes; capped at ≤ 8 captured decisions per game so 60k decisions span ~15,000–25,000 independent games with low autocorrelation; balanced quotas: 30% Tier 1, 30% Tier 2, 40% Tier 3; validation split `sourceGame % 12 == 0`). Per legal move:
  1. **Bellman multi-ply continuation (`contBellman`, `qBellman = rew + dFac * contBellman`):** `inTb` → exact `tb.continuationById(cid, curPiece)`; `isTerminal` (`!fitsKey || !anyPieceHasLegalMove10Hz`) → exact 0.0; playable OUT child → exact `evalPostLockExpectimax1Ply(b1, curPiece, ctx)` (`expGrounded` if `anyBestTb` else `expNonNeg`) on Tier 1 and lower-ranked moves, and 2-ply post-lock beam (3-ply total depth, K1 = 6, k2 = 4 in design; consistent `tier2K2 = 3` in harvest) on Tier 2 and Tier 3 — strictly on V_TB's scale with zero `eval.cpp` dependency.
  2. **Long-horizon rollout ranking (`qRollout`, Tier 3 `TripleMiss`):** Paired `Eval-AGGRO` TB-grounded rollouts (N = 64 in design / N = 32 in Round-1 harvest, L = 10, early-stop on TB hit with exact V_TB, 0 on top-out, `max(0, V_nn − 0.05)` at horizon L = 10), used strictly for shift-invariant Boltzmann move-ranking cross-entropy (`--dig-rank-source=rollout`).
- **Training integration (`train_nn_nnb_20row.cpp`):** Added `sampleWeight` (default 1.0) to `NnbLabeledDecision20`, mixing `--dig-teacher=PATH` with `--dig-frac=F` (0.0..0.9) and `--dig-rank-source=bellman|rollout` so clean TB decisions (300k–600k) and digout decisions receive total gradient shares 1 − digFrac and digFrac, with strict header validation against `--tb` (rejecting `--dig-frac` / `--dig-rank-source` without `--dig-teacher`) and per-tier validation logging. Verified with Test 9 in `nnb_tb_test.cpp` (10/10 suites, 33,658 assertions), `cpp_test_unit` 80/80, `precompute_static_lint` 0, 1-thread == 4-thread bit-identical harvest, zero `___chkstk_darwin`, and **3-Reviewer Sign-Off** (fixed playable `!fitsKey` labeling, decision-wide TB-margin grounding, consistent Tier-2 depth, 2-phase work-stealing, hoisted `tmpBuf`, `--dig-val-mod=1` guard).

### Experiment 5B.1 — Pure Data Control & Iterative Bellman Bootstrapping (Rounds 1 → 3)
- [x] **Round 1 (`dig_teacher_l19.bin`, seed = 60,000,000, 12,000 decisions / 244,194 moves across 2,331 games, 209.8s on 8 threads; 11,061 train / 939 val; 3,600 T1 / 3,600 T2 / 4,800 T3 [N = 32, L = 10]):** 6-arm mix & ranking sweep (warm-started from `bp15m_pl95_r2.nn.bin`, 20 epochs, lr = 1e-3 → 5e-5, 300k clean + 11,061 dig, seed = 20,000,000, ~59s/arm):

| Arm (128×64, 272 features) | Clean valMAE / top1 | OOD H12 / H14 / H16 / spire18 | Dig Suite `nn-only` (0.18s) | Dig Suite 2-ply `all` (28–30s) | Dig Suite 3-ply 4×4 (150–168s) |
|---|---:|---|---:|---:|---:|
| **Baseline `bp15m_pl95_r2`** | 0.036 / 90.4% | clean monotonic | 0.7789 (29.05% rec, 70.7% top-out) | 1.3178 (52.50%, 46.7% top-out) | 1.4788 (59.45%, 39.5% top-out) |
| `dig5b1_bellman_25` (`eval.cpp`-free) | 0.0376 / 90.37% | +0.044 / −0.034 / −0.031 / −0.384 | 1.1763 (44.85%, 54.2% top-out) | 1.4718 (60.50%, 37.2% top-out) | — |
| **`dig5b1_bellman_50.nn.bin` (`eval.cpp`-free)** | 0.0413 / 89.75% | **+0.073 / −0.033 / −0.021 / −0.280** | 1.1860 (45.35%, 53.1% top-out) | 1.4818 (61.45%, 37.4% top-out) | **1.5994 (66.90%, 32.0% top-out)** |
| `dig5b1_bellman_70` (`eval.cpp`-free) | 0.0454 / 88.96% | +0.109 / +0.017 / +0.030 / −0.190 | 1.1921 (46.00%, 52.7% top-out) | 1.4927 (61.10%, 36.9% top-out) | — |
| **`dig5b1_rollout_25`** | **0.0385 / 90.31%** | **+0.132 / −0.035 / −0.030 / −0.447** | 1.1938 (44.30%, 53.7% top-out) | 1.5018 (61.50%, 36.6% top-out) | **1.6048 (65.60%, 33.1% top-out)** |
| `dig5b1_rollout_50` | 0.0424 / 89.30% | +0.110 / −0.002 / +0.586! / +0.084 | 1.2163 (45.80%, 52.0% top-out) | 1.5010 (61.40%, 37.3% top-out) | — |
| `dig5b1_rollout_70` | 0.0467 / 88.56% | +0.075 / +0.050 / +0.928! / +0.031 | **1.2432 (47.45%, 50.0% top-out)** | **1.5128 (61.35%, 37.0% top-out)** | — |

#### Full-Game Level 19 100-Line Paired Validation (1,000 Games, seed = 30,000,000, m = 0.05, 8 Threads)

| Model & Search Mode | Score ± SE | Goal (100-line) | Lines | TRT | TB Hit | `allOut` / `ply3` | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline `bp15m_pl95_r2` 2-ply `all` (2,000-game ref) | 342,121 | ~77.5% | — | — | — | — | 0.10 ms/move |
| Baseline `bp15m_pl95_r2` 3-ply 4×4 (1,000-game paired) | 350,702 ± 3,299 | 80.80% | 91.02 | 57.20% | 91.07% | 8.04% / 3.74% | 0.33 ms/move |
| `dig5b1_bellman_50` 2-ply `all` (`eval.cpp`-free) | 344,353 ± 3,509 | 79.40% | 89.63 | 56.88% | 90.26% | 8.68% / — | 0.104 ms/move |
| `dig5b1_rollout_25` 2-ply `all` | 347,002 ± 3,405 | 80.60% | 90.29 | 56.89% | 90.46% | 8.56% / — | 0.095 ms/move |
| **`dig5b1_rollout_70` 2-ply `all`** | **350,427 ± 3,392** | **81.10%** | 90.72 | 57.29% | 90.17% | 8.66% / — | **0.103 ms/move** |
| **`dig5b1_bellman_50` 3-ply 4×4 (`eval.cpp`-free)** | **353,091 ± 3,191** | **83.10%** | **91.95** | 56.84% | 90.41% | 8.52% / 4.01% | 0.338 ms/move |
| **`dig5b1_rollout_25` 3-ply 4×4** | **353,589 ± 3,199** | **83.00%** | 91.83 | 57.01% | 90.64% | 8.39% / 3.90% | 0.322 ms/move |

**Key 5B.1 surprises:** On the exact same 128×64 (272-feature) NNUE, `nn-only` Dig recovery jumped +18.4 percentage points (29.05% → 47.45%), 2-ply `all` beat baseline 3-ply 4×4 at 5× faster speed, and 3-ply 4×4 hit **66.90%** recovery (surpassing both Legacy 200 ms depth-8 [64.4%] and `Eval-AGGRO` rollouts [62.8%]) — lifting full-game Level 19 by +2,887 unconditionally (~+6.4k / +5.1 percentage points goal on active Triple-Miss games). Pure `eval.cpp`-free Bellman (`dig5b1_bellman_50.nn.bin`) matched/beat `rollout_25` with spotless OOD (H16 = −0.021), whereas `rollout` at dig-frac ≥ 0.50 spiked `clean_H16` (+0.586 / +0.928).

- [x] **Rounds 2 & 3 Pure-Bellman Bootstrapping (100% `eval.cpp`-free, `--rollout-n=0`):**
  - **Round 2 (`dig_teacher_l19_r2.bin`, seed = 61,000,000, 16,000 decisions / 328,039 children across 3,022 games, 271.5s on 8 threads; 4,800 T1 / 4,800 T2 `tier2K2=3` / 6,400 T3; 14,601 train / 1,399 val; leaves = `dig5b1_bellman_50.nn.bin`):**

| Model (128×64, 272 features, `eval.cpp`-free) | Clean valMAE / OOD H12 / H14 / H16 / spire18 | Dig Suite `nn-only` | Dig Suite 2-ply `all` | Dig Suite 3-ply 4×4 | 2,000-Game Level 19 2-ply `all` | 2,000-Game Level 19 3-ply 4×4 |
|---|---|---|---|---|---|---|
| **Baseline `bp15m_pl95_r2`** | 0.036 / clean | 0.7789 (29.05%) | 1.3178 (52.50%) | 1.4788 (59.45%) | 342,121 (~77.5%) | 350,770 (80.25%) |
| Round-1 `dig5b1_bellman_50` | 0.0413 / +0.07 / −0.03 / −0.02 / −0.28 | 1.1860 (45.35%) | 1.4818 (61.45%) | 1.5994 (66.90%) | 344,353* (79.4%*) | 353,091* (83.1%*) |
| **`dig5b1_r2_bell50_warm.nn.bin`** | **0.0430 / +0.06 / −0.03 / −0.08 / −0.29** | 1.3114 (51.90%) | 1.5534 (64.10%) | **1.6355 (67.70%, 31.5% top-out)** | **354,065 (82.90%)** | **360,083 ± 2,116 (84.75%, 93.22 lines, 57.29% TRT)** |
| `dig5b1_r2_bell65_warm` | 0.0453 / +0.05 / +0.00 / +0.02 / −0.20 | 1.3129 (51.15%) | 1.5587 (63.95%) | — | — | — |
| `dig5b1_r2_bell50_cold` (25 epochs) | 0.0552 / +0.17 / +0.03 / +0.02 / +0.15 | **1.3458 (54.05%)** | **1.5628 (64.80%)** | — | 351,649 (81.55%) | — |

  *\*Round-1 full-game rows were 1,000-game paired; Baseline and Round-2 are 2,000-game paired on seed = 30,000,000. `dig5b1_r2_bell50_warm.nn.bin` shattered 360k (+9,313 unconditionally / ~+20.6k on active Triple-Miss), and its 2-ply `all` (0.115 ms/move) beat baseline 3-ply at 3× faster speed; warm beat cold by +2,416 on full games via +0.80 percentage points higher TB Hit (90.23% vs. 89.43%).*
  - **Round 3 (`dig_teacher_l19_r3.bin`, seed = 62,000,000, 20,000 decisions / 415,014 children across 3,863 games, 397.2s on 8 threads; 6,000 T1 / 6,000 T2 / 8,000 T3; 18,397 train / 1,603 val; leaves = `dig5b1_r2_bell50_warm.nn.bin`; warm 20 epochs lr = 8e-4 → 4e-5):**
    - `dig5b1_r3_bell40_warm` (valMAE 0.0407, DigVal top1 78.12%, OOD +0.025 / −0.034 / −0.0003 / +0.007): Dig `nn-only` 1.3690 (53.35%), 2-ply 1.5842 (64.80%), **3-ply 4×4 1.6666 ± 0.0260 (68.40%, 30.15% top-out)**; 2,000-game 2-ply 353,526 (82.00%), 3-ply 359,060 (84.45%, 57.43% TRT).
    - **`dig5b1_r3_bell50_warm`** (valMAE 0.0418, DigVal top1 77.94%, OOD +0.074 / −0.008 / +0.004 / +0.018): Dig `nn-only` **1.3841 (54.20%)**, 2-ply 1.5838 (64.90%), 3-ply 1.6603 (67.85%, 30.40% top-out); 2,000-game 2-ply 354,013 (81.65%), **3-ply 4×4 361,086 ± 2,119** (normT 15.045, Goal 85.05%, 93.24 lines, 57.47% TRT, `empPerLine975` = 5.7950, `empPerLine985` = 7.9892).
    - **Saturation & margin-drift diagnostic:** Full-game 3-ply 4×4 gain narrowed from +7.0k (R1 → R2) to +1.0k (R2 → R3), while TB Hit drifted −0.45 percentage points (90.56% → 90.11%) as positive-tail overestimation crept up (p95: +0.089 → +0.100, overestimation rate: 41% → 49%). Pure data bootstrapping on the 272-feature v2 representation was hitting diminishing returns.
    - **Margin check (m = 0.08 vs. 0.05 on `r3_bell50_warm`):** Raising m to 0.08 restored TB Hit 90.11% → 90.60% (`allOut` = 8.38%, `ply3` = 3.86%, 0.300 ms/move) yet *lost* −1,992 points (359,094 ± 2,150, 84.70% goal, 57.34% TRT; 2-ply 353,600 [82.35%]), proving borderline out-of-TB exits at m = 0.05 were genuinely profitable. *(Optional deferred split-net check: `bp15m_pl95_r2.nn` mixed + `r3_bell` `allOut`.)*

### Experiment 5B.2 — Objective `featureVersion = 3` Dig Features (335 Inputs) & Round-4 Bootstrap
- [x] **Implementation & 3-Reviewer Sign-Off (commit `1f0eaa1`):** Rather than porting prescriptive `eval.cpp` rules, we exposed **63 purely objective geometry & physics floats** (`featureVersion = 3`, `inDim = 335`, preserving `[0..271]` bit-identically, zero-padded `expandV2ToV3()`, outlined `DAS_NN_NOINLINE extractNnbV3Suffix20`, single bottom-up `buriedCols` pass, `computeHiddenFixed<192, 64>`):
  - **Hole burial & Swiss cheese (37):** `holeWeight` (/20), `perColBurial[10]` (/20, all filled rows above lowest true hole), `isHoleWeightRow[20]`, `trueHoles` vs. sky-open `openOverhangs`, `holeCapRows` & `holeCapCount`, and mutually-exclusive consecutive-row diagonal shift counts `diagAdjHoles1` (|Δc| = 1) & `diagAdjHoles2` (|Δc| = 2).
  - **Surface geometry (20):** `colDiff[9]` (signed clamped [−6, 6]), `colWellDepth[10]`, `flatSpotCount` (all heights 0..20 — unlike `eval.cpp`'s `safeFlatPairs`, which ignored stacks above height 10).
  - **Exact Level 19 10 Hz physics reachability (6, from `piece_ranges.cpp`):** `left5Excess` + `isLeft5Blocked`, `leftLExcess` + `isLeftLBlocked`, `right4Excess` + `isRight4Blocked`.
  - Verified by **Logic / Perf & Scale / Readability** (all HIGH/MEDIUM fixed), 11/11 NNB test suites (33,993 assertions including Test 10 smooth finite-difference grads & `<128,64>`/`<192,64>` fast-path parity), `cpp_test_unit` 80/80, `precompute_static_lint` 0, zero `___chkstk_darwin`.
- [x] **Round-4 Teacher (`dig_teacher_l19_r4.bin`):** Harvested 16,000 pure-Bellman decisions (328,692 moves across 2,987 games, seed = 63,000,000, 621.6s on 8 threads, `--tier2-ply3-k2=3 --rollout-n=0`) using `dig5b2_v3_192_cold.nn.bin` at the leaves; warm-fine-tuned `dig5b2_r4_v3_192_warm.nn.bin` and `dig5b2_r4_v3_128_warm.nn.bin` (`--dig-frac=0.45`, 20 epochs, lr = 8e-4 → 4e-5):

| Model (`eval.cpp`-free, Same 15M TB) | Teacher | Clean valMAE / top1 | Dig `nn-only` | Dig 2-ply `all` | Dig 3-ply 4×4 | 2,000-Game Level 19 2-ply `all` | 2,000-Game Level 19 3-ply 4×4 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline v2 `bp15m_pl95_r2`** | clean TB | 0.036 / 90.4% | 0.7789 (29.05%) | 1.3178 (52.50%) | 1.4788 (59.45%, 39.5% top-out) | 342,121 (~77.5%) | 350,770 (80.25%) |
| v2 `r3_bell50_warm` (272×128×64) | R3 | 0.0418 / 89.57% | 1.3841 (54.20%) | 1.5838 (64.90%) | 1.6603 (67.85%, 30.4% top-out) | 354,013 (81.65%) | 361,086 (85.05%, 57.47% TRT) |
| v3 `dig5b2_v3_128_warmR2` (335×128×64) | R3 | 0.0411 / 89.65% | 1.4117 (55.90%) | 1.6095 (65.65%) | 1.6689 (68.65%, 30.3% top-out) | 356,374 (82.85%) | 360,919 (85.05%, 57.48% TRT) |
| v3 `dig5b2_v3_128_warmR3` (335×128×64) | R3 | **0.0406 / 90.00%** | 1.4279 (56.65%) | 1.6146 (66.15%) | 1.6761 (68.95%, 30.0% top-out) | 356,246 (82.85%) | 360,723 (85.10%, 57.51% TRT) |
| v3 `dig5b2_v3_128_cold` (35 epochs) | R3 | 0.0509 / 87.99% | 1.4258 (57.05%) | 1.6279 (67.05%) | — | 357,062 (83.60%, 57.55% TRT) | — |
| v3 `dig5b2_v3_192_cold` (335×192×64, 35 epochs) | R3 | 0.0488 / 88.62% | 1.4408 (58.25%) | 1.6253 (67.45%) | 1.6786 (69.55%, 29.6% top-out) | 360,126 (84.10%, 57.67% TRT) | 363,429 (85.20%, 57.73% TRT) |
| **v3 `dig5b2_r4_v3_128_warm` (335×128×64)** | **R4** | 0.0472 / 88.00% | 1.4863 (**59.90%**) | 1.6442 (67.25%) | **1.7058 ± 0.0257 (70.30% ± 1.43%, 28.25% top-out)** | — | 363,248 (85.50%, 57.66% TRT, 0.424 ms/move) |
| **v3 `dig5b2_r4_v3_192_warm.nn.bin` (335×192×64)** | **R4** | 0.0461 / 88.45% | **1.4962 (59.55%)** | **1.6532 (68.10%, 30.3% top-out)** | 1.6916 (69.75%, 29.15% top-out) | **361,531 (85.20%, 57.55% TRT)** | **364,488 ± 2,033 (normT 15.187, 85.80%, 93.94 lines, 57.61% TRT, `empPL985` 8.0493, 0.65 ms/move)** |

- **Why v3 + cold-start + 192×64 + Round 4 clicked:** Zero-padded warm-starts from v2 hit warm-start inertia at 3-ply; training v3 cold (35 epochs) broke that inertia (+3.0k at 128×64 2-ply), widening to 192×64 added +3.1k (363.4k 3-ply), and Round 4 hit **364,488** (+13,718 unconditionally / ~+30.3k on active Triple-Miss). Every search tier jumped a full rung: 1-ply `nn-only` (59.90% / 1.486, 0.24s) beat original 15M-TB 3-ply 4×4 (59.45% / 1.479, 149s), pure 2-ply `all` (361.5k) beat v2 R3 3-ply 4×4 at 2× faster speed, and `r4_v3_128_warm` became the first model past **70% Dig recovery (70.30%, −11.25 percentage points top-outs)**.
- [~] **Experiment 5B.3 (2D Convolutional Neural Network on raw 20×10 cells) skipped:** Sub-millisecond v3 NNUE already hit 70.3% Dig recovery, 364.7k held-out, and 1.71M uncapped completely `eval.cpp`-free.
- [x] **Phase 5B Held-Out Promotion Gate (seed = 700,000, Level 19 NES, m = 0.05, local Mac 8 threads) — PASSED with zero overfitting (matched or beat validation on every tier):**

| Model & Config (seed = 700,000, Level 19 NES, m = 0.05) | Games | Score (Mean ± SE) | Median / 90th % / Max | Goal (100-line) | Lines | TRT | TB Hit | `allOut` (`ply2TB2`) | `ply3` (`ply3TB3`) | `empPL975` / 985 | ms/move (8 threads) |
|---|---:|---:|---|---:|---:|---:|---:|---|---|---|---:|
| *Prior* v2 Standalone 171 KB NNUE | 2,000 | 277,316 ± 3,118 | 332.8k / 422.0k / 540.4k | 48.80% | 73.00 | 56.15% | — | — | — | 4.924 / — | 0.0033* |
| **v3 `r4_v3_128_warm` Standalone 202 KB NNUE** | 2,000 | 316,238 ± 2,560 | 356.8k / 422.0k / 499.6k | 70.70% | 85.94 | 53.64% | — | — | — | 5.289 / 7.187 | 0.0060 |
| **v3 `r4_v3_192_warm` Standalone 302 KB NNUE** | 2,000 | **316,507 ± 2,576** | 357.6k / 420.8k / 501.6k | **71.45%** | 85.90 | 53.76% | — | — | — | 5.273 / 7.174 | 0.0084 |
| *Prior* 15M v2 1-ply | 2,000 | 298,142 ± 3,125 | 357.6k / 438.0k / 505.6k | 55.85% | 76.68 | 57.89% | 90.30% | 8.81% | — | 5.184 / — | 0.0028* |
| **15M `r4_v3_128_warm` 1-ply** | 2,000 | 345,012 ± 2,431 | 378.8k / 441.6k / 505.6k | 76.80% | 89.48 | 57.16% | 88.57% | 9.97% | — | 5.670 / 7.752 | 0.0051 |
| **15M `r4_v3_192_warm` 1-ply** | 2,000 | **345,021 ± 2,488** | 380.0k / 440.0k / 517.6k | **77.55%** | 89.10 | 57.49% | 88.98% | 9.61% | — | 5.665 / 7.747 | 0.0070 |
| *Prior* 15M v2 2-ply `all` | 2,000 | 340,425 ± 2,546 | 379.2k / 440.4k / 505.6k | 75.05% | 88.08 | 57.39% | 90.67% | 8.43% (51.8%) | — | 5.612 / — | 0.0459* |
| **15M `r4_v3_128_warm` 2-ply `all`** | 2,000 | 360,884 ± 2,114 | 383.6k / 441.2k / 505.6k | 82.80% | 92.88 | 57.73% | 89.75% | 8.80% (51.7%) | — | 5.829 / 8.021 | 0.1159 |
| **15M `r4_v3_192_warm` 2-ply `all`** | 2,000 | **362,628 ± 2,131** | 385.2k / 441.2k / 517.6k | **84.45%** | 93.16 | 57.88% | 89.91% | 8.67% (52.3%) | — | 5.840 / 8.042 | 0.1541 |
| *Prior* 15M v2 3-ply 4×4 | 2,000 | 351,817 ± 2,320 | 380.8k / 440.4k / 505.6k | 80.60% | 91.14 | 57.29% | 91.01% | 8.08% (54.5%) | 3.68% (41.8%) | 5.718 / — | 0.1409* |
| **15M `r4_v3_128_warm` 3-ply 4×4** | 2,000 | 363,605 ± 2,070 | 384.8k / 441.6k / 505.6k | 85.00% | 93.53 | 57.77% | 89.95% | 8.59% (52.6%) | 4.07% (44.2%) | 5.853 / 8.062 | 1.1809† |
| **15M `r4_v3_192_warm` 3-ply 4×4** | 2,000 | **364,701 ± 2,083** | **386.4k / 441.2k / 517.6k** | **85.35%** | **93.64** | **57.94%** | 90.06% | 8.52% (53.2%) | 3.99% (44.5%) | **5.860 / 8.076** | 0.5898 |
| *Prior* 15M Uncapped v2 1-ply | 2,000 | 656,095 ± 14,313 | 451.2k / 1.57M / 3.33M | 55.85% | 168.84 | 57.83% | 89.79% | 9.31% | — | 5.408 / — | 0.0028* |
| **15M Uncapped `r4_v3_192_warm` 1-ply** | 2,000 | **1,249,237 ± 22,126** | **963.2k / 2.97M / 3.39M** | 77.55% | **324.39** | 57.06% | 88.19% | 10.36% | — | **6.007 / 9.220** | **0.0085** |
| *Prior* 15M Uncapped v2 2-ply `all` | 200 | 1,213,090 ± 66,809 | 971.6k / 2.94M / 3.28M | 79.50% | 316.92 | 56.63% | 90.09% | 8.97% (51.7%) | — | 6.015 / — | 0.0525* |
| **15M Uncapped `r4_v3_192_warm` 2-ply `all`** | 200 | **1,711,172 ± 73,954** | **1.64M / 3.13M / 3.37M** | **87.50%** | **441.51** | **57.58%** | 89.13% | 9.43% (51.6%) | — | **6.275 / 9.930** | 0.1847 |

*\*Prior v2 wall times were measured on 16-thread CCX43; v3 rows ran on local Mac 8 threads. †`r4_v3_128_warm` 3-ply ran during brief macOS thermal/idle scheduling; clean 2,000-game seed = 30M measured 0.424 ms/move.*

### Post-5B Sizing (256×64 vs. 192×64), Value-Calibrated Polish & 15M v3-Boundary Re-Solve (Arm A / B / C)
- [x] **Post-5B sizing & polish check (validation seed = 30M / 50M, unified binaries, `bp15m_pl95_r2.nnb.tb.bin` + `dig_teacher_l19_r4.bin`, `--games=8000 --max-decisions=600000 --danger-frac=0.15 --danger-eps=0.50 --guide-nn=bp15m_pl95_r2.nn.bin --rollout-margin=0.05`):**
  - `dig5b2_r4_v3_256_cold.nn.bin` (402 KB, 102,919 params, cold 45 epochs, lr = 2e-3 → 4e-5, `--dig-frac=0.45`, per-example dig-to-clean weight ratio 33.4×, 537s) → Stage-2 polish `dig5b2_r4_v3_256_polish.nn.bin` (25 epochs, lr = 6e-4 → 2e-5, `--dig-frac=0.15`, `--val-weight=3.0 --child-val-weight=3.0 --rank-weight=1.5 --huber-delta=0.20`, dig-to-clean weight ratio 7.2×, 362s) vs. identical polish on `192_warm` (`dig5b2_r4_v3_192_polish.nn.bin`, 310s):

| Model (v3, `eval.cpp`-free, R4 teacher) | Clean valMAE / top1 | OOD H12 / H14 / H16 / spire18 | DigVal MAE / top1 | Dig `nn-only` (500×4) | Dig 2-ply `all` (500×4) | Val 2,000-Game Standalone (γ = 0.95 line) | Val 2,000-Game 1-ply (m = 0.05) | Val 2,000-Game 2-ply `all` (m = 0.05) | 2-ply ms/move |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `r4_v3_192_warm` (192×64, 302 KB) | 0.0461 / 88.45% | 0.139 / 0.012 / 0.059 / 0.140 | **0.0649 / 79.22%** | **1.4962** (59.55%, 38.2% top-out) | 1.6532 (68.10%, 30.25% top-out) | 318,525 (71.25%, 54.3% TRT) | 339,526 (75.30%, 88.7% hit) | **361,531** (85.20%, 93.24 lines) | 0.197–0.260 |
| `r4_v3_256_cold` (256×64, 402 KB, `--dig-frac=0.45`) | 0.0453 / 88.35% | 0.048 / 0.020 / 0.064 / 0.197 | 0.0711 / 77.13% | 1.4848 (59.20%, 38.0% top-out) | 1.6455 (68.05%, 30.90% top-out) | — | 343,499 (77.25%, 88.9% hit) | 358,705 (83.60%, 92.40 lines) | 0.297 |
| `r4_v3_256_polish` (256×64, 402 KB, `--dig-frac=0.15`) | 0.0391 / 89.37% | 0.095 / 0.008 / 0.081 / 0.139 | 0.0762 / 75.97% | 1.4747 (59.20%, 38.3% top-out) | 1.6346 (67.00%, 31.55% top-out) | 323,694 (72.95%, 54.8% TRT) | **346,334** (79.70%, 89.5% hit) | 360,988 (85.00%, 93.15 lines) | 0.318 |
| **`r4_v3_192_polish`** (192×64, 302 KB, `--dig-frac=0.15`) | **0.0382 / 89.75%** | **0.050 > 0.023 > 0.012 / 0.110** | 0.0729 / 77.52% | 1.4667 (58.80%, 39.3% top-out) | **1.6630 (68.70%, 29.80% top-out)** | **329,310 (75.75%, 54.7% TRT)** | 344,592 (78.95%, 89.3% hit) | 359,890 (84.65%, 92.94 lines) | **0.260** |

  - **Why 192×64 beat 256×64 on NNB (connecting back to Section 2.3):** Unlike Next-Box `V_RT` (14 genuinely distinct piece × DAS outputs where 256×64 shines), NNB's 7 `V(b, prev)` outputs are tiny NES repeat nudges (~0.02) around one smooth scalar board value. Apples-to-apples after identical polish, `192_polish` beat `256_polish` on valMAE (0.0382 vs. 0.0391; Clean MAE 0.0306 vs. 0.0311), strict OOD monotonicity (vs. 256's H16 = 0.081), DigVal (77.52% vs. 75.97%), Dig 2-ply (68.70% vs. 67.00%), standalone (+5.6k), and speed (~22% faster). Meanwhile, polish tightened `192`'s overestimation rate to 45.1%, boosted standalone +10,785 (329.3k), 1-ply +5,066 (344.6k), Dig 2-ply to 68.70%, and tied 3-ply 4×4 (Dig 1.6961 ± 0.0256 [69.65%, 28.80% top-out]; 2,000-game 362,989 ± 2,066 [85.95% goal, 93.68 lines, 57.50% TRT, 90.25% hit, 0.774 ms/move]). *(CLI note: for unified `benchmark_20row` standalone NNB runs without `--tb`, always pass `--gamma=0.95 --discount-mode=line` explicitly.)*

- [x] **Post-5B 15M TB Re-Solve with Polished v3 Boundary (`bp15m_pl95_v3r1.nnb.tb.bin`, Arm A/B/C Validation):**
  - Warm-started `solve_20row` (local Mac 8 threads, 2,318s / 38.6 min, `--boundary-nn=dig5b2_r4_v3_192_polish.nn.bin --boundary-margin=0.12 --boundary-scale=1.0 --policy-cache=disk`; outer 1 `bestOutStore` 1,600s, outers 2..10 65–82s, inner 175, residual 3.76e-6): E[V(0)] = **2.804694** (+0.06440 / +2.35% vs. 2.74029), maxV = 3.177223 < 5.3910 (H = 6, 0 holes, `surf = [6,5,5,4,4,4,4,4,4,0]`), Soft-MC (10,000 games, seed = 90M): 2.8104 ± 0.0080 (**z = 0.71 PASS**, steps = 70.49, `outTerm` = 100%).
  - Arm C matched NNUE (`bp15m_pl95_v3r1_192_d10.nn.bin`, 179s, 600k clean + R4 dig at `--dig-frac=0.10`, dig-to-clean weight ratio 4.5×, 20 epochs, lr = 3e-4 → 1.5e-5): valMAE = **0.0357** (Clean 0.0284, Messy 0.0487, RMSE 0.0530, top1 90.13%, regret 0.0045, p95 = +0.0761, overestimation rate 46.5%), spotless OOD (empty = 2.8081, H12 = 0.0349 > H14 = 0.0034 > H16 = 0.0002, 3-hole H12 = −0.0012, spire18 = 0.0850), Dig Suite `nn-only` 1.4686 (59.00%), 2-ply `all` 1.6832 ± 0.0261 (68.60%, 29.10% top-out):

| Arm (2,000-Game Level 19 100-Line, seed = 30M, m = 0.05) | TB + NNUE | Standalone (γ = 0.95 line) | 1-ply | 2-ply `all` | 3-ply 4×4 (Median) | 3-ply TRT | 3-ply Goal | 3-ply TB Hit | 3-ply `empPL975` |
|---|---|---|---|---|---|---:|---:|---:|---:|
| **Arm A (Baseline)** | `pl95_r2` + `192_polish` | 329,310 (75.75%, 54.66% TRT) | 344,592 (78.95%) | **359,890** (84.65%) | **362,989** (384.8k) | 57.50% | **85.95%** | 90.25% | 5.8176 |
| **Arm B (New TB, Old NNUE)** | `pl95_v3r1` + `192_polish` | — | 343,221 (76.65%) | 358,608 (82.10%) | 361,472 (384.8k) | 58.08% | 83.45% | 91.07% | **5.8259** |
| **Arm C (New TB, Matched NNUE)** | `pl95_v3r1` + `v3r1_192_d10` | 328,216 (73.25%, **55.48% TRT**) | **345,285** (76.80%) | 358,069 (82.10%) | 360,987 (**385.6k**) | **58.24%** | 83.55% | 90.38% | 5.8223 |

  - **Enduring strategic lesson — discount factor γ and boundary accuracy are coupled:** Arm C eliminated scale mismatch (TB Hit 91.07% → 90.38%) and lifted 1-ply, yet the exact same **+0.74–0.82 percentage points TRT / −2.4 percentage points Goal** shift persisted across *every* tier (even standalone NNUE). Upgrading from weak v2 (29% Dig recovery) to accurate v3 (69% Dig recovery) taught the solver risky setups were survivable — producing the exact same +0.8 percentage points TRT shift that lifted Next-Box Level 18's TRT 82.5% → 83.3% (Goal −0.4%, +4,627 points) on its flat 99.6% survival ceiling, but pushing Level 19 NNB's steep 85% cliff over the edge at γ = 0.950 (even while improving `empPL975`, median 384.8k → 385.6k, and 90th percentile +1.2k). Prior γ slopes (~1.6 percentage points TRT drop per +0.010 of γ) predicted the honest v3 peak would shift upward to **γ = 0.955–0.960**.

---

## 8. Phase NNB-6: Honest v3-Boundary γ = 0.955 Champion & Deferred Level 18 NNB Roadmap

### Step 6.0 — Validating the Prediction: 2-Pass v3-Boundary Bracket (γ = 0.960 & γ = 0.955)
- [x] **γ = 0.960 (`bp15m_pl96_v3r2.nnb.tb.bin` + `bp15m_pl96_v3r2_192_d10.nn.bin`):**
  - Pass-1 `solve_20row` (1,845s, m = 0.12, α = 1.0, boundary `pl95_v3r1_192_d10`): E[V(0)] = 3.1675, maxV = 3.5923 < 6.6378 (H = 9, 0 holes), Soft-MC z = 0.68 PASS, steps = 81.17.
  - 1-round warm-scaled v3 dig transfer (18.3 min): 60s scale-boot (`--init-scale=1.12935`) → 16k pure-Bellman harvest (`dig_teacher_l19_pl96_r1.bin`, seed = 64M, 620s) → 20 epochs `--dig-frac=0.30` + 20 epochs `--dig-frac=0.15` polish (`bp15m_pl96_v3r1_192_polish.nn.bin`, valMAE 0.0418, monotonic OOD 0.024 > −0.016 > −0.029, Dig `nn-only` 60.65%).
  - Pass-2 `solve_20row` (1,951s, m = 0.13, α = 1.0): E[V(0)] = 3.2630, maxV = 3.6705 (H = 7, 0 holes), Soft-MC z = 0.69 PASS, steps = 77.53.
  - Arm C matched NNUE (199s, `--dig-frac=0.10`): valMAE = 0.0389 (Clean 0.0303, top1 90.20%, monotonic OOD 0.021 > −0.005 > −0.014), Dig `nn-only` 60.45% / 2-ply 71.35% (27.40% top-out).
- [x] **γ = 0.955 (`bp15m_pl955_v3r2.nnb.tb.bin` + `bp15m_pl955_v3r2_192_d10.nn.bin` — ALL-TIME NNB CHAMPION):**
  - Pass-1 `solve_20row` (1,810s, downward-bridged from `pl96_v3r2` with `--init-scale=0.927 --boundary-scale=0.927 --boundary-margin=0.12`): E[V(0)] = 3.0584, maxV = 3.4377 < 5.9449 (H = 7, 0 holes), Soft-MC z = 0.72 PASS, steps = 71.40.
  - 1-round warm-scaled v3 dig transfer (18.6 min): 61s scale-boot (`--init-nn=pl96_v3r2_192_d10 --init-scale=0.9373`, lower-scale `--guide-nn=pl95_v3r1_192_d10`) → 16k pure-Bellman harvest (`dig_teacher_l19_pl955_r1.bin`, seed = 65M, 637s) → 20 epochs `--dig-frac=0.30` + 20 epochs `--dig-frac=0.15` polish (`bp15m_pl955_v3r1_192_polish.nn.bin`, valMAE 0.0347, top1 90.52%, DigVal 79.95%, all OOD near/below 0, Dig `nn-only` 62.10% / 35.55% top-out).
  - Pass-2 `solve_20row` (1,832s, m = 0.11, α = 1.0): **E[V(0)] = 3.1076**, maxV = 3.4776 (H = 6, 0 holes), Soft-MC **z = 0.11 PASS**, steps = 69.89.
  - Arm C matched NNUE (198s, `--dig-frac=0.10`): **all-time record valMAE = 0.0337 (Clean 0.0274, RMSE 0.0500, top1 90.95%, regret 0.0037)**, Dig `nn-only` 61.60% / 2-ply 70.20% (28.10% top-out).

#### Phase NNB-6 Validation Bracket (2,000 Games, Level 19 100-Line, seed = 30M, m = 0.05)

| Model | E[V(0)] | valMAE / top1 | Standalone | 1-ply | 2-ply `all` | 3-ply 4×4 (Median / 90th %) | 3-ply Goal | 3-ply TRT | 3-ply TB Hit | `empPL985` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| *Prior* `pl95_r2` (v2 TB) + `192_warm` | 2.7403 | 0.0461 / 88.45% | 318,525 | 339,526 | 361,531 | 364,488 (— / —) | 85.80% | 57.61% | 89.99% | 8.0493 |
| *Prior* `pl95_r2` (v2 TB) + `192_polish` | 2.7403 | 0.0382 / 89.75% | 329,310 | 344,592 | 359,890 | 362,989 (384.8k / 442.0k) | 85.95% | 57.50% | 90.25% | 8.0245 |
| γ = 0.950 (`pl95_v3r1` Arm C, 1-pass) | 2.8047 | 0.0357 / 90.13% | 328,216 | 345,285 | 358,069 | 360,987 (385.6k / 442.8k) | 83.55% | 58.24% | 90.38% | 8.0121 |
| **γ = 0.955 (`pl955_v3r2` Arm C, 2-pass)** | **3.1076** | **0.0337 / 90.95%** | **337,397 (76.25%)** | **352,615 (80.00%)** | **364,666 (84.60%)** | **368,258 ± 2,099 (395.2k / 444.4k)** | **86.80%** | **58.45%** | **90.73%** | **8.1335** |
| γ = 0.960 (`pl96_v3r2` Arm C, 2-pass) | 3.2630 | 0.0389 / 90.20% | 327,827 (75.75%) | 343,042 (79.60%) | 354,091 (84.00%) | 357,224 (380.4k / 439.2k) | 86.40% | 56.25% | 91.18% | 7.9037 |

- **Extra `pl955_v3r2` validation wrap-up checks (seed = 30M):** Runtime margin m = 0.08 (2-ply `all`): 364,442 ± 2,182 (median 394.0k, 84.75% goal, 58.50% TRT, 91.06% hit, 0.164 ms/move — flat plateau vs. m = 0.05's 364,666 at 0.195 ms/move; 3-ply 4×4 ran at 0.624 ms/move). Uncapped 1-ply (2,000 games, m = 0.05, 0.0095 ms/move): **1,350,239 ± 22,902** (median 1.06M, 90th percentile 3.05M, 348.4 lines, 57.56% TRT, `empPL985` = 9.4270). Uncapped 2-ply `all` (200 games, 0.209 ms/move): **1,735,562 ± 79,878** (median 1.68M, 90th percentile 3.15M, 446.9 lines, 57.67% TRT, `empPL985` = 9.7401).
- [x] **Final Untouched Held-Out Gate (seed = 700,000, `bp15m_pl955_v3r2.nnb.tb.bin` + `bp15m_pl955_v3r2_192_d10.nn.bin`, m = 0.05, 8-thread Mac) — PASSED WITH ZERO OVERFITTING (beat validation on 4 of 6 tiers):**

| Held-Out Config (seed = 700,000, Level 19 NES, m = 0.05) | Games | Score (Mean ± SE) | Median / 90th % / Max | Goal (100-line) | Lines | TRT | TB Hit | `allOut` (`ply2TB2`) | `ply3` (`ply3TB3`) | `empPL975` / 985 | ms/move (8 threads) |
|---|---:|---:|---|---:|---:|---:|---:|---|---|---|---:|
| **Standalone 302 KB NNUE (γ = 0.955 line)** | 2,000 | **334,847 ± 2,509** | 373.6k / 437.2k / 521.6k | **75.40%** | 88.21 | 56.07% | — | — | — | 5.517 / 7.537 | 0.0086 |
| **Hybrid 1-ply** | 2,000 | **353,716 ± 2,410** | 382.8k / 444.4k / 519.6k | **79.80%** | 90.59 | 58.15% | 90.34% | 8.74% | — | 5.765 / 7.905 | 0.0072 |
| **Hybrid 2-ply `all`** | 2,000 | **367,065 ± 2,086** | 386.4k / 444.4k / 519.6k | **86.10%** | 93.91 | 58.22% | 90.82% | 8.25% (55.8%) | — | 5.900 / 8.130 | 0.1455 |
| **Hybrid 3-ply 4×4** | 2,000 | **367,699 ± 2,087** | **391.6k / 444.4k / 519.6k** | **86.15%** | **93.97** | **58.30%** | **90.88%** | 8.20% (56.3%) | 3.58% (45.8%) | **5.909 / 8.144** | 0.5066 |
| **Uncapped 1-ply** | 2,000 | **1,370,243 ± 22,939** | **1.11M / 3.06M / 3.52M** | 79.80% | **353.38** | 57.62% | 89.39% | 9.66% | — | 6.126 / 9.471 | 0.0086 |
| **Uncapped 2-ply `all`** | 200 | **1,782,236 ± 75,612** | **1.75M / 3.16M / 3.32M** | **90.50%** | **458.18** | **57.85%** | 90.11% | 8.94% (54.9%) | — | **6.421 / 10.170** | 0.1791 |

### Deferred Roadmap — Streamlined Level 18 NNB (0 → 130 Lines, Gravity = 3, 10 Hz)
*(Note: Before executing, align Steps 6.1–6.3 with Revision 4–5 of [universal_tb_training_strategy.md](../universal_tb_training_strategy.md) — including the Frontier Alignment Audit / PPI grounding check validated in [completed_2026-12-10_nnb_l18_grounded_loop_retrospective.md](completed_2026-12-10_nnb_l18_grounded_loop_retrospective.md).)*
- [ ] **Step 6.1 — 5M Warmup (`PerPiece → PerLine`):** Run 5M `PerPiece` γ = 0.995 (`r0` Hard MPI → `r1..r2` Soft MPI, straight to v3 192×64 with Level 18 gravity caps — skip v2) until equilibrium scale, then downward-bridge (α ≤ 1.0) into `PerLine` γ = 0.975 (high survival on Level 18 makes 0.975 the right starting point).
- [ ] **Step 6.2 — Early 5M v3 Dig Specialist + Polish:** Harvest Level 18 NNB Dig Crisis Suite (500 boards, seed = 40M), run 2 pure-Bellman digout rounds (12k → 16k decisions) + value-calibrated polish (`--dig-frac` 0.35 → 0.15, `--val-weight=3.0 --child-val-weight=3.0 --rank-weight=1.5`) so we have a strong, monotonic, low-MAE v3 Level 18 boundary *before* scaling to 15M.
- [ ] **Step 6.3 — Scale to 15M + Honest γ Bracket (0.975 / 0.980 / 0.985):** Grow 5M → 15M (`--merge-mode=pin`, pure visits ≥ 2, `allOut` 2-ply state-gen using the v3 NNUE), bracket γ ∈ {0.975, 0.980, 0.985} directly against the accurate v3 boundary, run 1 `compete` flywheel round + final 16k dig harvest + polished 192×64 NNUE.
- [ ] **Step 6.4 — Dual-Regime 18 → 29 Validation & Held-Out Gate:** Pair Level 18 NNB TB (0..129) + Level 19 NNB TB (130..229) in `das_engine_20row.hpp` / `benchmark_20row` (optionally testing transition blending around L = 120..129), validate on seed = 30M, then run once on untouched held-out seed = 700,000.
