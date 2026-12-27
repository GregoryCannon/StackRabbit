# Policy-Closed MDP via Rollout-to-TB-Reentry Macro-Transitions (MAC)

**Date:** December 15–16, 2026  
**Status:** Phases MAC-1, MAC-2, MAC-2b, MAC-3, and Step 4.0 completed; Phase MAC-4 (2M–4M scaling & Two-Regime endgame rollouts) scoped for future work.  
**Goal:** Eliminate neural-network **value** reads from the Bellman equation completely by closing out-of-TB exits with pre-recorded, executable rollout macro-transitions back into a compact clean core tablebase — producing a **100% NN-value-free, mathematically realizable lower bound** for both stationary γ = 0.975 and exact undiscounted full-game Finite-Horizon (L = 0 → 229) 30 Hz Level 19 Next-Box play.

**Companion References:**
- [shared_glossary.md](../shared_glossary.md) — definitions of shared NES Tetris, tablebase, NN, and evaluation terminology (TB, NN, TRT, FH, OOD, PPI, `allOut`, `!fitsKey`, etc.)
- [tablebase_hard_rules.md](../tablebase_hard_rules.md) — non-negotiable tablebase invariants and pre-flight checklist
- [completed_2026-12-13_tetris_20row_30hz_plan.md](completed_2026-12-13_tetris_20row_30hz_plan.md) — prior EZ-6 30 Hz generation-2 champion (1,420.6k held-out, 500/500, 90.9% TRT)
- [time_estimation.md](../time_estimation.md) — same-host Mac 10-thread rates and accountability scoreboard
- [AGENTS.md](../../AGENTS.md)

---

## 1. Executive Summary & Motivation

### Project-Specific Glossary
*(Common terms like TB, NN, TRT, `full19`, FH, OOD, `allOut`, `!fitsKey`, and Soft-Boundary solving are defined in [shared_glossary.md](../shared_glossary.md).)*
- **Policy-Closed MDP:** The approach built and validated in this project: out-of-TB moves are closed by pre-recorded, executable rollout trajectories back into the TB core rather than NN value reads. The NN is used only to pick moves during rollouts, never to supply terminal values to the Bellman equation.
- **Opt 1 (`allOut`-only) vs. Opt 2 (TB-competitive):** Two ways to offer macro-transitions inside the solver. Opt 1 offers a rollout exit only on `allOut` turns; Opt 2 also offers the guide NN's top double-miss exit whenever the NN prefers leaving the core over staying inside it.
- **Rollout Count (M):** Total number of independent simulated rollouts averaged per macro-node (each rollout pass runs 1 piece-stratified rollout for each of the 7 possible next pieces, so 1 pass = M = 7 and 2 passes = M = 14).
- **Double-Q Evaluation:** Solving a policy on Pass 0 (M = 7), freezing that policy, and evaluating it with no maximization on an independent Pass 1 (M = 7) to measure exact upward selection bias.

### Why We Built This Project
In [completed_2026-12-13_tetris_20row_30hz_plan.md](completed_2026-12-13_tetris_20row_30hz_plan.md), our 8.77M-state Soft-Boundary 30 Hz Level 19 generation-2 champion (`pl975_tb2_g2_9m`) reached **1,420.6k** on held-out seed 700,000 (500/500 survival, 90.9% TRT; **1,422.8k** on validation seed 30,000,000). However, Soft-Boundary solving has two fundamental drawbacks when aiming to genuinely *solve* a Tetris regime:

1. **Pessimistic boundary-exit tax:** Because any NN has positive overestimation tails on messy out-of-TB boards, Soft-Boundary solvers must subtract a large safety margin (m = 0.20–0.50) on every boundary exit to prevent OOD value blowups. That penalty scares the solver away from risky-looking moves near the boundary, distorting in-TB relative values toward extra line burning.
2. **No self-contained guarantee:** Because NN values sit directly inside the Bellman backup, the solved value E[V(0)] depends on the NN's calibration rather than representing a standalone, mathematically realizable policy. This becomes even harder in full-game FH (L = 0 → 229), where stationary boundary margins do not transfer cleanly across changing line multipliers and killscreen horizons.

**Core hypothesis:** Instead of asking an NN *"how much is this out-of-TB board worth?"*, we ask an NN *"play out from this out-of-TB board until you naturally re-enter the TB core (or top out), and record the exact points earned and re-entry state."* Every out-of-TB exit becomes an ordinary MDP transition back into the core. Solving the resulting **Policy-Closed MDP** reads **zero NN values** and produces a mathematically valid, executable **lower bound** on optimal play.

### Headline Results (500k Clean Core — 17.5× Smaller Than 8.77M Champion)
Testing on a compact **500,000-board clean core** (`clean_500k.states.bin`, validation seed 30,000,000, 200 paired `full19` games, stationary per-line γ = 0.975):

- **Beats Soft-NN apples-to-apples on the exact same 500k core on both 2-ply and 3-ply `allOut`:**
  - **2-ply hybrid (`benchmark_20row`):** Closed-MDP M = 14 Opt 1 (margin 0.0) scored **1,402,279 ± 4,022** (**200/200 = 100.0% goal**, **89.6% TRT**, median **1,411.0k**) and Opt 2 (margin 0.05) scored **1,401,845 ± 4,648** (**200/200**, **89.5% TRT**, median **1,414.2k**) — beating the paired 500k Soft-NN baseline (**1,392,986**, 199/200, median 1,403.3k, 89.4% TRT; earlier old-NN peak 1,401,179) on every metric.
  - **3-ply `allOut` (`benchmark_20row`, 600/600 zero deaths):** Closed-MDP M = 14 Opt 2 (margin 0.05) reached **1,417,162 ± 3,388** (**median 1,419,250**, **90th percentile 1,475,142**, **200/200 = 100.0% goal**, **90.7% TRT**, 2.39 ms/move), beating the paired 500k Soft-NN anchor (**1,408,006**, median 1,408.6k, 90.1% TRT, 2.70 ms/move) by **+9.2k mean, +10.7k median, +0.6 percentage points TRT, and faster speed** — and coming within **5.7k** of our 17.5× larger 8.77M Soft-NN champion (**1,422.8k**, 91.0% TRT) using zero NN values during solving.
- **Pure NN-value-free live executable play (fixed beam = 3, 0.011–0.012 ms/move):** Reached **1,385,670 ± 4,922** (Pass 0 M = 7, **199/200 = 99.5% goal**, 88.5% TRT) and **1,384,109 ± 8,651** (M = 14, median **1,398.6k**, **89.1% TRT**) — beating standalone 2-ply NN (1,383.1k) at ~30× the speed with zero NN value reads.
- **Verified strict lower bound matching 8.77M equilibrium:** Opt 2 (margin 0.05) solved to E[V(0)] = **9.1886** while realizing **9.2686 ± 0.0272** in live play (+0.080 above its solved value) and **9.3007** in exact split-sample Double-Q evaluation — essentially matching the 8.77M Soft-NN champion's stationary value (9.2991) on 17.5× fewer boards.
- **Exact Full-Game Finite-Horizon & Stitched Endgame (Phase MAC-3, zero new rollouts):** Reusing the exact same 500k `SRMAC002` graph and Pass 0 + Pass 1 rollouts (`SRMFH001`, 51–56s solve, z = 0.59 Graph-Exact Monte Carlo parity) added **+9.1k to +11.2k** in the final 10 lines (points in lines 220→230 up from +82.2k to +91.3k / +93.4k, average killscreen end line 232.60) and lifted pure NN-value-free live beam = 3 to **1,391,625 ± 4,120 (200/200)**. Stitching Stationary Closed-MDP (L < 210) + Exact FH Closed-MDP (L ≥ 210) under 3-ply `allOut` set a **new all-time record on both validation seed 30,000,000 (1,423,325 ± 3,358, 200/200, median 1,427,620) and 500 untouched held-out games on seed 700,000 (1,424,334 ± 2,235, median 1,431,200, 90th percentile 1,479,360, max 1,543,000)** — beating our 17.5× larger 8.77M Soft-NN champion (**1,420,612 ± 2,171**, median 1,427,470) by **+3,722 mean and +3,730 median** with zero NN values in either tablebase solve.
- **Three high-leverage engineering discoveries along the way:** (1) catching and fixing a silent `!fitsKey` blindfolding bug that zeroed out 36.8% of moves in the rollout walker, (2) empirically proving why Soft-Boundary solvers must keep `!fitsKey` zeroing on NN payouts while hardening our guide NN on ≥ 10-hole boards via real playouts, and (3) identifying the two-regime split needed for full-game FH (L = 0..223 stationary re-entry vs. L = 224..229 killscreen sell-out).

---

## 2. Mapping the State Space: The 100k-Game Census & Baseline Audit

### Local Glossary
- **State-Space Census (`nb_state_census`):** A large-scale visit-frequency survey measuring how often distinct board states actually appear in real gameplay, sorted from most common to rarest.
- **Incremental Ring:** A slice of board states ranked by visit popularity (for example, ranks 0–100k vs. 250k–500k).

### What the 100k-Game Census Revealed
Before choosing a core size for Closed-MDP, we ran `nb_state_census` for 100,000 games (`experimental/das_tablebase/data/l19_30hz/census_g2/chunk_{00,01}.bin`, 57.44M moves, ε = 0.02 top-4 exploration, 27.1 min on a 10-core Mac) using our 8.77M generation-2 champion. Split-half visit correlation across two independent 50k-game chunks was **0.9959**, confirming that the popularity ranking of common boards is rock-solid.

Two striking findings immediately shaped our design:
1. **54.8% of our existing 8.77M TB was dead weight:** 4.81M of the 8.77M boards were never visited even once in 100,000 games — including **69.4%** of 1-hole boards and **80.4%** of 2+-hole boards.
2. **Clean boards dominate real play:** Across 2,000 pure ε = 0 validation games (1.17M moves), a tiny set of the most popular 0-hole boards already captured most of gameplay:

| Core Size (0-Hole Only) | Min Visits (100k Games) | Pure ε = 0 State Hit | Any Ply-1 Hit | Ply-1+2 (`!allOut`) Coverage |
|---|---:|---:|---:|---:|
| **100k clean** | 85 | 49.02% | 57.81% | 71.05% |
| **250k clean** | 33 | 63.33% | 71.70% | 81.77% |
| **500k clean** *(chosen pilot)* | **15** | **72.96%** | **80.26%** | **87.66%** |
| **1.0M clean** | 6 | 80.61% | 86.66% | 91.66% |
| **2.0M clean** | 2 | 85.81% | 90.76% | 94.06% |
| *Ref: 8.77M all-boards TB* | — | *92.35%* | — | *97.09%* |

A qualitative ring audit confirmed that even rings 4–5 (up to ~2M–2.5M clean boards already available with visits ≥ 2 in the 100k-game census — 2,526,304 total — and up to 4M clean if collecting extra census chunks) remain realistic high-level boards, making **500k clean** (`clean_500k.states.bin`, visits ≥ 15, **100.0%** open right well) the ideal fast proving ground on a 16 GB laptop before scaling to 2M–4M on a cloud virtual machine.

### Pre-Implementation Valuation Audit (`probe_clean_macro_frontier` & `probe_macro_vs_ppi_vs_nn`)
Before writing the full solver, we ran an exact full-TB frontier probe (`probe_clean_macro_frontier`) and audited 1,500 real out-of-TB exits against an unbiased M = 28 stratified PPI oracle (`probe_macro_vs_ppi_vs_nn`) on 30 Hz Level 19 generation-2 to settle three design questions upfront:

- **Natural core-hit termination (NoSnap) beat forced ply-1 Snap on bias and mean absolute error across all 3 suites:** Letting the R3_beam3 rollout walker play naturally until it lands in the core achieved **99.0% re-entry** (0.71% died, 0.25% timeout, mean 6.84 pieces) with **Bias = −0.086 Tetris-equivalents** (−0.94% of 9.12 — smaller than raw NN bias of −0.097 before solver margins). On 3.0M real-game `allOut` exits (98.0% re-entry), NoSnap achieved Bias = −0.143 Tetris-equivalents at M = 21 (95th-percentile positive overestimation = +0.268 vs. raw NN +0.281; on holed exits Macro M = 70 cut 95th-percentile overestimation from raw NN +0.503 down to +0.349). Forcing an immediate snap back into the core created suboptimal moves that hurt both bias and mean absolute error.
- **Rollout count saturates around M = 14–21:** On 500k clean exits, mean absolute error against the PPI oracle dropped cleanly through M = 14–21 (0.186 at M = 21 vs. pure Monte Carlo standard error 0.174) and barely budged at M = 70 (0.176). That proved we do *not* need M = 100+ rollouts per exit.
- **Exact frontier size fits a laptop build budget:** Across all 500k clean boards × 49 piece pairs, exact raw Opt 1 `allOut` tuples (3.36M) deduplicated 1.64× into **2.05M** unique post-2-piece macro-nodes (adding Opt 2 competitive exits adds ~25–35% into the same shared table), requiring ~6–7 minutes for dual-flag frontier discovery plus **~100–110 minutes** per M = 7 R3_beam3 (NoSnap, `hMax` = 80) rollout pass on a 10-thread 16 GB Mac (218.9 MB on disk per M = 7 pass). Scaling later to 2M–4M clean uses the exact same `SRMAC002`/`SRMRO002`/`SRMFH001` binary formats and solver code.

---

## 3. Architecture & Locked Design Decisions

### Local Glossary
- **Macro-Node (b''):** The board state resulting after placing both `curPiece` and `nextPiece` on an out-of-core exit, from which M = 7 piece-stratified rollouts are simulated back into the core.
- **`RawBoard25`:** Our lossless 25-byte (200-bit) raw board encoding representing arbitrary 20×10 boards with 0–200 holes (used for macro-nodes so `!fitsKey` exit states are never lost).

### Exact Closed-MDP Bellman Operator (Dual Opt 1 + Opt 2 via One Shared Graph)
For every core board b ∈ S and piece pair (p, n), the solver evaluates three edge classes:

1. **Ply-1 in-core moves:** b →(p)→ b1 ∈ S priced directly via exact V(b1, n).
2. **Ply-2 OUT → TB2 moves:** b →(p)→ b1 ∉ S →(n)→ b2 ∈ S (including temporary `!fitsKey` ply-1 overhangs cleared on ply-2) priced directly via exact E_{n2|n}[V(b2, n2)].
3. **Macro-transition edges (shared `SRMAC002` topology tagged with `flags = isAllOut`):**
   - **`isAllOut = 1` (Opt 1):** Emitted whenever (b, p, n) has zero ply-1 and zero ply-2 hits in S (1 canonical post-2-piece exit `(lc1, lc2, macroId)` proposed once at graph-build time by beam-3 2-ply NN; zero NN values stored or queried at solve time).
   - **`isAllOut = 0` (Opt 2 competitive exit):** Emitted when (b, p, n) *does* have an in-core hit, **and** the guide NN's top-1 move is a double-miss (b1 ∉ S and b2 ∉ S) whose 2-ply NN Q-value beats the best in-core ply-1/2 move. Both edge types deduplicate into one shared b'' table (`macroBoards[]`), so expensive `SRMRO002` rollouts are built **once** and reused by both `--macro-allout-only=1` (Opt 1) and `--macro-allout-only=0` (Opt 2, ~3 minutes per 500k stationary solve, ~51–56 seconds per 230-slice FH solve).
   - Each macro-node `macroId` is evaluated across all loaded additive M = 7 passes k ∈ {0..K−1} with exact 1st-order Markov NES piece weighting P(n2 | n) and optional `--macro-margin` (default 0.0 for Opt 1; swept at 0.0 / 0.05 / 0.10 on Opt 2):
     - **Stationary (PerLine / PerPiece):**
       $$V_{\text{macro}}(b'', n) = \max\!\left(0,\;\sum_{n_2=0}^{6} P(n_2 \mid n) \cdot \frac{1}{K} \sum_{k=0}^{K-1} \left( R^{\text{disc}}_{n_2, k} + \text{stepDisc}(dL, dP) \cdot V_{\text{TB}}\!\left(\text{id}_{n_2, k},\, c^{\text{re}}_{n_2, k}\right) \right) - m_{\text{macro}}\right)$$
       where `stepDisc(dL, dP) = PER_LINE_STEP_TIEBREAK^dP * gamma^dL` for PerLine (exact) and `gamma^dP` for PerPiece, and `id == MACRO_DEAD_ID` contributes 0.0 continuation.
     - **Undiscounted Finite-Horizon (L = 229 → 0, `evalMacroFhEndpoint` in `nb_macro_fh.hpp`):**
       - Starting at post-2-piece line count `linesPost2 = L + lc1 + lc2 < terminalLines`, compute conservative base points `rawBasePts = rawNormReward60 * 20 * (full19LevelAtLines(linesPost2) + 1)` (exact for intra-level rollouts, conservative lower bound across level-ups).
       - If `linesPost2 + dLines < terminalLines`: `rawBasePts + PER_LINE_STEP_TIEBREAK^dPieces * V_FH(reentryBoardId, reentryCurPiece, linesPost2 + dLines)` (0.0 continuation on `MACRO_DEAD_ID`).
       - If `linesPost2 + dLines >= terminalLines` (rollout crosses killscreen): terminal continuation 0.0, reward scaled pro-rata by `(terminalLines - linesPost2) / dLines` (plus exact ply-1/ply-2 out-of-core terminal clear envelopes).
   - **Exact winner's-curse measurement (Split-Sample / Double-Q):** Solving on Pass 0 (M = 7), freezing the greedy policy π*, and evaluating π* with **no max** on independent Pass 1 (M = 7) via `--eval-macro-rollouts` measures exact selection bias (E_solve − E_eval) to 4 decimal places.

### Binary Formats (Additive, Zero-Copy, Reusable Across Stationary & FH)
We separated the closed-MDP code into strictly NN-free graph/solver headers ([nb_macro_graph.hpp](../../experimental/das_tablebase/nb_macro_graph.hpp)) and NN-guided rollout builders ([nb_macro_rollout.hpp](../../experimental/das_tablebase/nb_macro_rollout.hpp), [build_macro_graph_20row.cpp](../../experimental/das_tablebase/build_macro_graph_20row.cpp)). Upgrading `SRMAC001` → `SRMAC002` replaced 16-byte `BoardKey` with lossless 25-byte `RawBoard25` for macro-nodes (+9 bytes/node, only +24 MB on disk at 2.66M nodes) while keeping core `SRSTV002`/`SRTBV003` untouched — eliminating any loss of ≥ 10-hole (`!fitsKey`) exit states.

1. **`SRMAC002` (Macro-Graph Topology — `*.mac.bin`, 107.9 MB at 500k clean):**
   - Fixed 96-byte `MacroGraphHeader` (`magic = "SRMAC002"`, `level`, `inputSpeed`, `rngMode`, `discountMode`, `gamma`, `beamWidth`, `flags`, `numCoreBoards`, `numEdges`, `numAllOutEdges`, `numMacroNodes`, `coreStateHash64`, `guideNnHash64`, `graphHash64`).
   - `uint32_t rowPtr[numCoreBoards + 1]` (CSR offsets into `edges`, 2.0 MB at 500k).
   - `MacroEdge edges[numEdges]` (8 bytes each: `uint32_t macroId`, `uint8_t pn` [0..48], `uint8_t lc1`, `uint8_t lc2`, `uint8_t flags` [bit 0 = `MACRO_EDGE_FLAG_ALLOUT`]).
   - `RawBoard25 macroBoards[numMacroNodes]` (lossless 25-byte 200-bit raw board encoding supporting 0–200 holes).
2. **`SRMRO002` (Additive M = 7 Rollout Layer — `*.pass{k}.mro.bin`, 218.9 MB at 500k clean):**
   - Fixed 120-byte `MacroRolloutHeader` (`magic = "SRMRO002"`, `level`, `inputSpeed`, `rngMode`, `discountMode`, `gamma`, `hMax`, `beamWidth`, `flags`, `crisisBeam`, `crisisMinH`, `graphHash64`, `guideNnHash64`, `numCoreBoards`, `numMacroNodes`, `completedNodes`, `passSeed`, `reenteredCount`, `diedCount`, `timeoutCount`).
   - `MacroEndpoint12 endpoints[numMacroNodes * 7]` (12 bytes each, indexed `[macroId * 7 + n2]`):
     - `uint32_t reentryBoardId` (0..numCoreBoards−1, or `MACRO_DEAD_ID = 0xFFFFFFFF` for died/timeout)
     - `float statDiscReward` (exact discounted intermediate reward for header γ / discountMode)
     - `uint16_t rawNormReward60` (exact undiscounted intermediate reward in 1/60 Tetris-equivalents = NES base points / 20)
     - `uint16_t metaPacked` (bits 0..2: `reentryCurPiece` [0..6]; bits 3..8: `dLines` [0..63]; bits 9..15: `dPieces` [0..127])
   - Multiple `SRMRO002` passes (`pass0`, `pass1`, `pass2`) load additively for M = 7 → 14 → 21 and enable unbiased split-sample (Double-Q) evaluation and FH backward induction without re-running rollouts.
3. **`SRMFH001` (Full-Game Finite-Horizon Tablebase — `*.fh.bin`, 1.62 GB at 500k clean × 230 slices):**
   - Streaming uint16-quantized per-slice value table (L = 0..229, 7 pieces/board) written atomically by `solve_macro_fh_20row` and memory-mapped for runtime evaluation.

### Shared Executable Rollout Policy (`pickMacroRolloutStep` / `runMacroRollout`)
The exact same C++ function in `nb_macro_rollout.hpp` is used by **both** `build_macro_graph_20row` and live Closed-MDP verification (`--mode=verify`, `solve_macro_fh_20row --mode=verify`):
1. Rank all legal placements of `curP` by 1-ply guide NN (`evalNnPiece`, with **no** `!fitsKey -> 0.0` zeroing), keep top `beamWidth` (default 3; widens to `crisisBeam` when `holes > 0 || maxH >= crisisMinH`), and expand those candidates to full 2-ply with `nextP` using guide NN only (no guide TB).
2. Apply the chosen move of `curP`; if the resulting board lands in `core` (NoSnap), **terminate the rollout immediately** and record `(reentryBoardId, reentryCurPiece = nextP, dLines, dPieces, statDiscReward, rawNormReward60)`.
3. Repeat up to `hMax` pieces (80 in MAC-2b; up to `MACRO_MAX_HMAX = 100` supported natively in `SRMRO002`; `MACRO_DEAD_ID` on top-out or timeout).

### Non-Negotiable Constraints
- Zero edits to `src/`, `experimental/four_row_tablebase/`, `tablebase_fh_20row.hpp`, `solve_fh_20row.cpp`, `benchmark_20row.cpp`, or pre-existing dirty `docs/plans/completed_2026-12-08_playout_policy_iteration_plan.md`.
- `--macro-graph` and `--boundary-nn` are **strictly mutually exclusive** in `solve_20row` (enforced at both the CLI parser and C++ template level via `NoOpBoundaryEval20`, making NN value leakage physically impossible).
- All rollout builders support atomic saves (`writeFileAtomically`) and graceful `SIGINT`/`SIGTERM` 600-second resumable `.partial` checkpoints (never discard completed compute).
- Mandatory 3-reviewer gate (Logic, Perf & Scale, Readability) + unit tests + full verification matrix before launching compute.

---

## 4. Phases MAC-1 & MAC-2: Core Implementation, 500k Baseline & Initial Pilot

### Local Glossary
- **Graph-MC vs. Live Closed-MC:** *Graph-MC* follows the pre-recorded `SRMRO002` macro-edges inside the closed graph (checking solver math); *Live Closed-MC* executes the actual live rollout walker on out-of-core exits (checking real-world realizability and selection bias).

### Phase MAC-1: Core Library, Graph Builder, Stationary Solver & Unit Tests
- [x] **Step 1.1 — Extract canonical 500k clean core (`clean_500k.states.bin`) + run 500k Soft-NN baseline:**
  - Extracted top 500,000 0-hole boards from the 100k census (`clean_500k.states.bin`, 8.00 MB). Hard V_out = 0 (`clean_500k_hard.tb.bin`) solved to E[V(0)] = 3.6066 (its `full19` benchmark was skipped per user preference).
  - Solved invariant-compliant `clean_500k_soft_g2_clean.tb.bin` in 2.0 minutes (`pl975_tb2_g2_mixed_9m.nn.bin`, E_bound = 9.291, `--boundary-margin=0.45 --boundary-margin-clean=0.30 --out-tb2=1`): **E[V(0)] = 8.99879**, maxV = 9.2553 (H = 11, 0 holes), residual = 1.37e-6, **Soft-MC z = 0.95, steps = 31.6** (ply-2 TB re-entries = 2.43/game).
  - 200-game `full19` validation margin sweep (seed = 30,000,000, paired with `pl975_tb2_g2_mixed_9m.nn.bin`):
    - 2-ply m = 0.15: 1,304,088 ± 8,565 (98.5% goal, 82.8% TRT, 27.2% hit, 39.2% `allOut` — NN outbids TB by +0.14)
    - **2-ply m = 0.25 (peak):** **1,401,179 ± 4,499** (median 1,405,200, 90th percentile 1,472,760, **99.5% goal [199/200]**, **89.5% TRT**, 71.6% hit, 14.4% `allOut`, 0.345 ms/move)
    - 2-ply m = 0.30: 1,388,510 ± 7,161 (median 1,406,000, 98.5% goal, 89.3% TRT, 74.4% hit, 13.2% `allOut`)
    - 2-ply m = 0.35: 1,379,708 ± 8,550 (median 1,401,040, 98.0% goal, 88.8% TRT, 76.1% hit, 12.3% `allOut`)
    - 2-ply m = 0.40 (matched relative margin E_NN − m = E_TB − 0.11): 1,386,454 ± 7,598 (median 1,401,860, 99.0% goal, 88.9% TRT, 77.7% hit, 11.1% `allOut`)
    - 3-ply `allOut` m = 0.20: 1,392,276 ± 5,295 (median 1,399,090, 99.5% goal, 89.2% TRT, 58.2% hit, 20.4% `allOut`)
- [x] **Step 1.2 — Implement `nb_macro_graph.hpp`, `nb_macro_rollout.hpp` & `build_macro_graph_20row.cpp`:**
  - Separated strictly NN-free `nb_macro_graph.hpp` (atomic I/O via `writeFileAtomically`, strict header/hash/endpoint validation, `guideNnHash64`, `MacroDiscountPowers`, active-node `computeMacroEndpointMeans`) from NN-guided `nb_macro_rollout.hpp` (shared rollout walker with per-thread `MacroNnCache`, deterministic 1-thread == multi-thread dual Opt 1 + Opt 2 discovery).
  - Implemented `build_macro_graph_20row.cpp` (`--mode=discover|rollout|verify`) with per-mode CLI allowlists, time-based `--checkpoint-secs` resumable `.partial` persistence, and `SIGINT`/`SIGTERM` safety.
- [x] **Step 1.3 — Wire Closed-MDP mode into `solve_20row.cpp` / `solver_20row.hpp` & add live Closed-MDP verifier:**
  - Added `--macro-graph=PATH --macro-rollouts=P0[,P1,...] --macro-allout-only=0|1 --macro-margin=F --eval-macro-rollouts=P[,...]` to `solve_20row` (strictly mutually exclusive with `--boundary-nn` / `--boundary-*`; auto-enables `--out-tb2=1`; active-node inner & Double-Q sweeps; on-the-fly Graph-Exact Monte Carlo verifier `evaluateMacroGraphMC20`).
  - Shared `chooseClosedMdpCoreAction20` between `evaluateMacroGraphMC20` and `build_macro_graph_20row --mode=verify` (live stationary Closed-MDP Monte Carlo + paired `full19` gameplay).
- [x] **Step 1.4 — Unit tests, verification matrix & 3-reviewer sign-off:**
  - Added comprehensive tiny-core tests in `das_tb_test.cpp` (595 assertions: round-trip & corruption/partial rejection, analytical rollout verification, 1-thread == 4-thread determinism, RAM == Disk, warm-start == cold-start, PerLine & PerPiece, Opt 1 & Opt 2 monotonicity, exact Double-Q identities, Graph-Exact MC parity, mutual-exclusion & cross-layer consistency guards).
  - Verification matrix passed: `clang-format --dry-run --Werror` clean, `-Wall -Wextra -Werror` & `-DNDEBUG` clean, `das_tb_test` 63/63 (11,902,810 assertions), `cpp_test_unit` 85/85, `precompute_static_lint` 0 warnings, `git diff --stat -- src/` empty.
  - Independent 3-way review (**Logic**, **Perf & Scale**, **Readability**) completed; all HIGH & MEDIUM findings fixed; **Fresh Verification Reviewer SIGN-OFF (0 HIGH, 0 MEDIUM)**.

### Phase MAC-2: Initial 500k Proof-of-Concept (Pre-Fix `SRMAC001` Pilot)
- [x] **Step 2.1 — Built initial 500k clean dual `SRMAC001` + Pass 0 M = 7 `SRMRO001`:**
  - Discovery ran in 6.3 minutes: 5.15M edges (3.39M `allOut`, 1.76M Opt 2), 2.66M unique b'' (1.94× deduplication).
  - Pass 0 M = 7 rollouts ran in 98.0 minutes (18.59M rollouts at 3,163 rollouts/s): 99.00% re-entry, 0.70% died, 0.31% timeout, mean 7.09 pieces / 2.63 lines.
- [x] **Step 2.2 — Initial Pass 0 Stationary Solves (cold start from V = 0, ~3.0 min/solve, residual 1.4–1.9e-6, 0-hole `maxVBoard`, ZERO NN values in solve):**
  1. `clean_500k_macro_opt1_m7.tb.bin` (Opt 1, m = 0.0): E[V(0)] = **9.152**, Graph-MC 9.164 ± 0.015 (z = 0.82, 2,176 steps, 99.36% re-entry), Live Closed-MC 9.091 ± 0.050 (diff −0.062, z = 1.24), Live `full19` 1,310.5k (median 1,378.3k, 91.0% goal, 87.1% TRT), 2-ply `benchmark_20row` (m = 0.25) **1,381.6k** (median 1,397.5k, 99.0% goal, 88.3% TRT).
  2. `clean_500k_macro_opt2_m7_m00.tb.bin` (Opt 2, m = 0.0): E[V(0)] = **9.347**, Graph-MC 9.358 ± 0.013 (z = 0.82, 2,312 steps, 99.66% re-entry), Live Closed-MC **9.281 ± 0.047** (diff −0.066, z = 1.39), Live `full19` **1,361.5k** (median **1,400.6k**, 93.5% goal, **89.4% TRT**), 2-ply `benchmark_20row` (m = 0.25) 1,358.7k (98.5% goal, 86.8% TRT — over-penalized by E_TB > E_NN + M = 7 selection noise).
  3. `clean_500k_macro_opt2_m7_m05.tb.bin` (Opt 2, m = 0.05): E[V(0)] = **9.156**, Graph-MC 9.359 ± 0.013 (+0.204 above E[V(0)]), Live Closed-MC **9.233 ± 0.045** (+0.077 above E[V(0)] — **verified realizable lower bound**), Live `full19` 1,335.0k (median 1,396.1k, 92.0% goal, 89.0% TRT), 2-ply `benchmark_20row` (m = 0.25) **1,388.0k** (median 1,393.8k, **99.5% goal [199/200]**, 88.6% TRT — already beat Soft-NN 500k at matched relative margin E_NN − m ≈ E_TB − 0.11, which scored 1,386.5k).

Although Pass 0 proved the Closed-MDP mathematics worked (Live Closed-MC z = 1.24–1.39 and a verified strict lower bound on Opt 2 margin 0.05), live `full19` survival stalled at 91.0%–93.5% (13–18 deaths in 200 games). Investigating those deaths triggered the three major discoveries of Phase MAC-2b below.

---

## 5. Three Major Discoveries & Phase MAC-2b Hardening

### Local Glossary
- **Adaptive Crisis Beam:** Expanding the rollout walker's ply-1 candidate width from 3 on clean low boards to a wider beam (for example, 8 or full 2-ply) whenever holes > 0 or stack height H ≥ 12.

### Discovery 1: The `!fitsKey` Blindfolding Bug (100% of Pass 0's Early Deaths)
A live walker death autopsy uncovered the exact culprit behind Pass 0's 91.0%–93.5% live survival: `pickBeam3Step` (later renamed `pickMacroRolloutStep` in commit `8082af4`) in `nb_macro_rollout.hpp` had carried over Soft-Boundary's `!fitsKey -> 0.0` gate — assigning value **0.0** to any move whose resulting board had ≥ 10 empty cells under the surface. Because placing a temporary overhang over a 10-deep right well creates 10 empty cells under the surface, **36.8% of all moves** had a `!fitsKey` candidate that the walker was blindfolded from considering.

Controlled ablation (seed 30,000,000, 200 games `full19`) proved **100%** of the survival gap came from this single bug:
- **Standalone guide NN (beam = 3):** Removing `!fitsKey` zeroing jumped **1,306.9k (90.5% goal) → 1,377.0k ± 4.9k (98.5% goal, 0.038 ms/move)** — a **+70,034-point (+8.0 percentage points survival)** leap! Fixed full 2-ply matched `benchmark_20row --out-ply=2` identically (**1,375,271 ± 7,877**, 197/200 = 98.5%).
- **Live Closed-MDP Opt 2 (m = 0.0, even on the old buggy Pass-0 TB):** Swapping only the live walker jumped fixed beam = 3 from 1,361.5k (93.5%, 13 deaths) → **1,370.7k (97.0%, 6 deaths: 5 Opt1_AllOut, 1 Opt2_Comp, 0.013 ms/move)**; fixed beam = 6 hit **1,377.6k (98.0%, 0.024 ms/move)**; fixed adaptive crisis beam (beam = 3 clean low, full 2-ply on holes > 0 or H ≥ 10..12) hit **1,392.7k (200/200 = 100.0%, 0.050 ms/move)** at H ≥ 12 and **1,393.8k ± 4.9k (199/200 = 99.5%, median 1,405.5k, 89.1% TRT, 0.062 ms/move)** at H ≥ 10 — beating Opt 1 by +35k mean / +1.7% TRT and nearly matching the 500k Soft-NN peak (1,401.2k) at ~6× the speed with zero NN value reads.

### Discovery 2: Why Soft-Boundary Must Keep `!fitsKey` Zeroing — and How PPI Hardening Fixed the Guide NN
That bug raised an obvious question: should we also remove `!fitsKey` zeroing from our Soft-Boundary solvers (`solve_20row`, `solve_rt_20row`, `solve_fh_20row`)? Before changing anything, we ran an empirical extrapolation audit (`audit_nonfits_extrap`, 50 boards/stratum × M = 14 100-line Monte Carlo playouts) across our 30 Hz Level 19, 10 Hz Level 18, and 10 Hz Level 19 champion nets.

The audit answered decisively **no for Soft-Boundary NN payouts**: even on clean 1-run covered wells (S1, 10–15 holes, average height 11.7–13.1), all three nets exhibited **+1.89 to +3.04 Tetris-equivalents p95(+)** overestimation tails (up to +4.73 max), and on 6–8 vertical hole runs (S4) 30 Hz Level 19 hit **+0.86 bias / +2.70 p95(+) / +5.21 max(+)** (S5 garbage: +1.87 bias / +4.34 p95(+)). Because ≥ 10-hole boards can never enter `K16-Opt2c`, relaxing the NN payout gate in Soft-Boundary would recreate permanent OOD reward-hacking sinks (Discovery 2 in [mistakes_and_learnings.md](../mistakes_and_learnings.md)).

Instead, we locked and executed a surgical three-part upgrade (Phase MAC-2b, committed in `8082af4`):
- [x] **Step 2b.1 — PPI `!fitsKey` Supplement (`supp_nonfits_6k.tsv` → `pl975_tb2_g2_mixed_nonfits_9m.nn.bin`):**
  - Added 50-character raw 200-bit hex board support and `--n-nonfits=6000` mode to `nb_playout_labeler` and `nb_label_trainer` (never Bellman `SRDIGT02`, which would echo NN leaf tails).
  - Labeled 6,000 `!fitsKey` boards across S1–S5 via real M = 10 100-line playouts (13.2 minutes with build contention): 1,200 1-run low, 1,200 1-run tall, 1,200 2–3-run, 1,500 4–8-run, 900 garbage (mean return 6.8216, survival 88.3%, TB bootstrap 85.0%).
  - Cold-distilled `pl975_tb2_g2_mixed_nonfits_9m.nn.bin` (10.8 minutes total: 31s PPI stage 1 on 52k labels + 45-epoch cold Mixed Clean Distill on 1.0M TB + 58k fringe): validation mean absolute error = **0.0332**, top-1 accuracy = 78.54%, regret = 0.0087, strictly monotonic OOD probes (9.299 > 9.058 > 7.742 > 0.369 > 0.035), double-miss fringe `B_dm` p95(+) improved +0.4105 → **+0.3430** (−16.4%).
  - Standalone 2-ply `full19` (seed 30,000,000, 200 games) jumped **+7,827 points** (1,375,271 ± 7,877 [197/200 = 98.5%, 88.2% TRT] → **1,383,098 ± 7,780** [median 1,398,520, **198/200 = 99.0% goal**, **88.7% TRT**, 198/198 lines 220→230 survival]).

**`!fitsKey` Extrapolation Re-Audit (old `pl975_tb2_g2_mixed_9m` → hardened `pl975_tb2_g2_mixed_nonfits_9m`, 50 boards/stratum × M = 14):**

| Stratum | Avg. Height | Holes / Runs | Bias (Old → New) | Mean Abs. Error (Old → New) | p95(+) (Old → New) | Max Overest. (Old → New) | Realized Return (Old → New) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **S0:** 7–9 holes, 1–3 runs (`fitsKey` anchor) | 10.5 | 8.1 / 2.6 | +0.45 → **+0.37** | 0.57 → **0.50** | +1.75 → **+1.42** | +2.00 → +2.10 | 7.54 → **7.62** |
| **S1:** 10–15 holes, 1 run (covered well) | 13.5 | 10.3 / 1.0 | +0.27 → **+0.08** | 0.47 → **0.30** | +1.51 → **+0.57 (−62%)** | +2.94 → **+1.41** | 8.08 → **8.16** |
| **S2:** 10–15 holes, 2–3 runs | 11.2 | 11.2 / 2.7 | +0.31 → **+0.08** | 0.52 → **0.33** | +1.38 → **+0.63 (−54%)** | +2.00 → **+1.37** | 7.31 → **7.50** |
| **S3:** 10–15 holes, 4–5 runs | 12.0 | 11.4 / 4.6 | +0.20 → +0.24 | 0.40 → 0.40 | +1.04 → **+0.92** | +1.52 → +2.00 | 6.77 → 6.73 |
| **S4:** 10–16 holes, 6–8 runs (messy) | 11.0 | 12.1 / 7.1 | +0.51 → **+0.30** | 0.58 → **0.47** | +1.06 → **+1.04** | +4.36 → **+1.24 (−72%)** | 5.94 → **5.99** |
| **S5:** 16+ holes or 9+ runs (garbage) | 13.0 | 19.8 / 10.9 | +1.50 → **−0.09** | 1.50 → **0.60 (−60%)** | +4.16 → **+0.96 (−77%)** | +5.04 → **+2.20** | 3.73 → **4.20 (+0.47!)** |

- [x] **Step 2b.2 — Implement ply-2 overhang re-entry (`--out-tb2=1` `!fitsKey` ply-1 fix) + lossless `SRMAC002`/`SRMRO002` upgrade:**
  - **Soft-Boundary ply-2 overhang re-entry fix ([solver_20row.hpp](../../experimental/das_tablebase/solver_20row.hpp)):** Keep `!fitsKey -> 0.0` strictly enforced on Soft-Boundary NN terminal payouts, while removing `&& fitsKey` from `--out-tb2=1` so temporary `!fitsKey` ply-1 overhangs cleared on ply-2 still re-enter the TB cleanly (100% safe, zero NN values read; guarded by O(20) `canPly2ReachFitsKey`, `BoardSurfHoles20::initFromBoard`, and `noexcept` `OutTb2Cache20::storeRaw` raw cache).
  - **Closed-MDP lossless upgrade (`SRMAC002` / `SRMRO002`):** Upgraded macro-nodes to lossless 25-byte `RawBoard25`, dropped `fits1` skips in OUT → TB2 discovery & `chooseClosedMdpCoreAction20`, removed `!fitsKey -> 0.0` blindfolding from both `pickMacroRolloutStep` (per-piece E[max(0, V)]) and `discoverBoardMacroEdges`, added optional adaptive crisis beam (`--crisis-beam`, `--crisis-min-h`), and implemented open-addressed `RawBoard25` discovery deduplication + parallel CSR remap.
  - Verified with 64/64 `das_tb_test` (11.9M assertions), 85/85 `cpp_test_unit`, and full 3-way review (**Logic**, **Perf & Scale**, **Readability**) + **Fresh Verification Reviewers SIGN-OFF (0 HIGH, 0 MEDIUM)**.

### Discovery 3: Paired Dig-Suite Walker Shootout (`pl975_5m_dig500.dig.bin`)
To pick the best offline rollout walker before committing multi-hour compute, we ran a paired shootout across **500 real triple-miss crisis dig states × 4 piece streams = 2,000 episodes** on our hardened NN (scoring both authoritative dig recovery value against the 8.77M generation-2 TB and `clean_500k` core re-entry):

| Rollout Walker (Hardened NN) | Dig Value ± Error | Recovery | Top-Out | Timeout | 500k Core Re-entry | Core Avg. Pieces | ms/move (10 threads) | Projected Pass (M = 7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: old NN, full 2-ply* | 8.2488 ± 0.0370 | 97.90% | 0.25% | 1.85% | — | — | 0.303 | — |
| **Fixed beam = 3** *(selected offline)* | 8.2467 ± 0.0312 | 98.45% | **0.10%** | 1.45% | 98.45% | 16.0 | **0.096** | **~1.8h** |
| **Fixed beam = 6** | 8.2744 ± 0.0320 | 98.30% | 0.15% | 1.55% | 98.35% | 15.0 | 0.218 | — |
| **adapt(3 / 8, H ≥ 12)** | **8.2915 ± 0.0304** | **98.65%** | **0.10%** | 1.25% | **98.50%** | 15.1 | 0.246 | ~2.6–3.0h |
| **adapt(3 / 12, H ≥ 12)** | 8.2842 ± 0.0312 | 98.55% | 0.10% | 1.35% | 98.45% | 15.0 | 0.351 | — |
| **adapt(3 / full, H ≥ 12)** | 8.2857 ± 0.0315 | **98.65%** | 0.20% | 1.15% | 98.45% | 15.1 | 0.682 | ~5.5–6.5h |
| **Full 2-ply (all)** *(exact `dig_benchmark_20row` match)* | 8.2837 ± 0.0318 | 98.60% | 0.20% | 1.20% | 98.55% | 15.1 | 0.776 | — |
| *Ref: Full 3-ply (top-10)* | *8.4402 ± 0.0198* | *99.75%* | *0.10%* | *0.15%* | — | — | *30.44* | *(~100h+ — runtime only)* |

**Takeaway:** Once `!fitsKey` blindfolding was removed and the NN hardened, **adapt(3 / 8) completely saturated full 2-ply** at 2.8× the speed of adapt(3 / full), and even **fixed beam = 3** matched the old NN's full 2-ply (98.45% recovery, 0.10% top-out) while running ~1.6× faster per rollout pass — making fixed beam = 3 the clear throughput choice for the 500k Pass 0 + Pass 1 (M = 14) pilot.

---

## 6. Phase MAC-2b Empirical Results: Rollouts, Double-Q, M = 14 & Beating Soft-NN

### Local Glossary
- **Realized Return:** Empirical discounted Tetris-equivalents achieved when running the actual executable policy in Monte Carlo gameplay from an empty board (1,000 games).
- **Scale-Matched Runtime Margin:** Setting the hybrid runtime margin m so E_NN(0) − m sits near the tablebase's E_TB(0) (for Soft-NN E_TB = 9.00 vs. E_NN = 9.30, peak is m = 0.25; for Closed-MDP E_TB = 9.19–9.21 vs. E_NN = 9.30, the matched margin is m = 0.10).

### Step 2b.3 — Clean 500k `SRMAC002` Graph, Rollout Reliability & Exact Double-Q Audit
- [x] **Rebuilt 500k `SRMAC002` topology (`clean_500k_dual_v2.mac.bin`, 7.1 minutes, 107.9 MB):** 5,087,365 edges (3,357,686 `allOut`, 1,729,679 Opt 2), **2,606,163 unique b''** (1.95× deduplication — ~50k fewer macro-nodes than `SRMAC001` thanks to the `!fitsKey` OUT → TB2 ply-2 re-entry fix).
- [x] **Ran two independent M = 7 fixed beam = 3 rollout passes (`clean_500k_dual_v2_pass{0,1}.mro.bin`, 218.9 MB each, 18.24M rollouts each):** `pass0` finished in 110.8 minutes (2,745 rollouts/s) and `pass1` in 108.7 minutes (2,798 rollouts/s) — stopped at 2 passes (M = 14) to fit the overnight window, already inside the M = 14–21 saturation zone. Deaths dropped **4.1×** and timeouts **2×** relative to pre-fix MAC-2:
  - **Pre-fix (MAC-2):** 99.00% re-entry | 0.70% died | 0.31% timeout | 7.09 mean pieces
  - **Post-fix (MAC-2b, Pass 0 & Pass 1 identical):** **99.68% re-entry | 0.17% died | 0.15–0.16% timeout | 6.72 mean pieces**

Evaluating each Pass-0 (M = 7) frozen greedy policy with zero maximization on independent Pass 1 quantified exact selection bias to 4 decimal places:

| Arm (M = 7 Pass 0 Policy) | E_solve (Pass 0) | E_eval (Pass 1, true margin 0) | Selection Bias (solve − eval) | Interpretation |
|---|---:|---:|---:|---|
| **Opt 1 (margin 0.0)** | 9.22573 | **9.17786** | +0.0479 | Mild routing selection bias (in-core moves still steer toward lucky `allOut` exits); matches Live Closed-MDP Monte Carlo (9.1816) within 0.004. |
| **Opt 2 (margin 0.0)** | 9.39514 | **9.29618** | +0.0990 | Textbook M = 7 winner's curse from max competition against in-core moves. |
| **Opt 2 (margin 0.05)** | 9.20734 | **9.30069** | **−0.0934** | **Strict verified lower bound** and highest true unpenalized policy value (9.301 > 9.296). |

### Combined M = 14 Stationary Solves & Complete `full19` Progression
Doubling from **M = 7 → M = 14** (Pass 0 + Pass 1, all converged with 0-hole `maxVBoard` and ZERO NN values in the solve) cut Opt 2 (margin 0.0)'s live overestimation gap nearly in half (**−0.1255 → −0.0747**, z: 4.51 → 2.92):
- `clean_500k_v2_opt1_m14.tb.bin` (Opt 1, m = 0.0): E[V(0)] = **9.2148**, Live Closed-MC 9.1758 ± 0.0279 (z = 1.40, 99.72% re-entry).
- `clean_500k_v2_opt2_m14_m00.tb.bin` (Opt 2, m = 0.0): E[V(0)] = **9.3725**, Live Closed-MC **9.2978 ± 0.0256** (diff −0.0747, z = 2.92, 99.79% re-entry).
- `clean_500k_v2_opt2_m14_m05.tb.bin` (Opt 2, m = 0.05): E[V(0)] = **9.1886**, Live Closed-MC **9.2686 ± 0.0272** (diff **+0.0801** — **strict realizable lower bound**).

**Complete Stationary `full19` Progression Table (seed 30,000,000, 200 Paired Games):**

| Evaluator & Agent (500k Clean Core unless noted) | Runtime m | Mean ± Standard Error | Median | 90th % | Goal (230 Lines) | TRT | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Live Closed-MDP (beam = 3, zero NN values):** | | | | | | | |
| [Live beam=3] Pre-fix MAC-2 Pass 0 Opt 1 (margin 0.0) | — | 1,310,519 ± 16,873 | 1,378,340 | 1,446,920 | 182/200 (91.0%) | 87.1% | 0.009 ms/move |
| [Live beam=3] Pre-fix MAC-2 Pass 0 Opt 2 (margin 0.0) | — | 1,361,500 ± 13,090 | 1,400,600 | 1,461,020 | 187/200 (93.5%) | 89.4% | 0.011 ms/move |
| [Live beam=3] Post-fix MAC-2b Pass 0 Opt 1 (margin 0.0, M = 7) | — | 1,368,990 ± 5,985 | 1,382,500 | 1,441,120 | **199/200 (99.5%)** | 87.3% | 0.010 ms/move |
| [Live beam=3] Post-fix MAC-2b Pass 0 Opt 2 (margin 0.0, M = 7) | — | **1,385,670 ± 4,922** | 1,389,760 | 1,456,380 | **199/200 (99.5%)** | 88.5% | 0.012 ms/move |
| [Live beam=3] Post-fix MAC-2b M = 14 Opt 1 (margin 0.0) | — | 1,369,364 ± 9,082 | 1,383,360 | 1,457,160 | 197/200 (98.5%) | 88.0% | 0.010 ms/move |
| [Live beam=3] Post-fix MAC-2b M = 14 Opt 2 (margin 0.0) | — | 1,384,109 ± 8,651 | 1,398,620 | 1,463,200 | 197/200 (98.5%) | 89.1% | 0.012 ms/move |
| [Live beam=3] Post-fix MAC-2b M = 14 Opt 2 (margin 0.05) *(max 1,522.4k)* | — | 1,373,348 ± 9,969 | 1,401,960 | 1,458,880 | 196/200 (98.0%) | 88.4% | 0.011 ms/move |
| **Paired 2-Ply Hybrid (`benchmark_20row`, hardened NN):** | | | | | | | |
| [2-ply] Anchor: 500k Soft-NN (`clean_500k_soft_g2_clean`) | 0.25 | 1,392,986 ± 7,685 | 1,403,320 | 1,466,752 | 199/200 (99.5%) | 89.4% | 0.341 ms/move |
| *[2-ply] Ref: 500k Soft-NN peak on old NN* | *0.25* | *1,401,179 ± 4,499* | *1,405,200* | *1,472,760* | *199/200 (99.5%)* | *89.5%* | *0.345 ms/move* |
| **[2-ply] Closed-MDP M = 14 Opt 1 (margin 0.0)** *(m = 0.25: 1,394,908 [99.5%])* | **0.10** | **1,402,279 ± 4,022** | **1,411,020** | **1,470,770** | **200/200 (100.0%)** | **89.6%** | 0.343 ms/move |
| **[2-ply] Closed-MDP M = 14 Opt 2 (margin 0.05)** *(max 1,522.4k; m = 0.25: 1,388,482 [99.0%])* | **0.10** | **1,401,845 ± 4,648** | **1,414,230** | **1,472,750** | **200/200 (100.0%)** | **89.5%** | 0.343 ms/move |
| [2-ply] Closed-MDP M = 14 Opt 2 (margin 0.00) *(m = 0.05: 1,388,636 [99.0%]; m = 0.25: 1,374,926 [98.5%])* | 0.00 | 1,390,749 | — | — | 197/200 (98.5%) | 89.3% | — |
| **Paired 3-Ply `allOut` (k = 6, hardened NN — 600/600 zero deaths, 14.9 min):** | | | | | | | |
| [3-ply `allOut`] Anchor: 500k Soft-NN (`clean_500k_soft_g2_clean`, 70.89% hit, 14.22% `allOut`) | 0.25 | 1,408,006 ± 3,547 | 1,408,560 | 1,467,236 | 200/200 (100.0%) | 90.1% | 2.695 ms/move |
| **[3-ply `allOut`] Closed-MDP M = 14 Opt 1 (margin 0.0, 72.07% hit)** | **0.10** | **1,411,975 ± 3,347** | **1,416,810** | **1,470,890** | **200/200 (100.0%)** | **90.3%** | 2.517 ms/move |
| **[3-ply `allOut`] Closed-MDP M = 14 Opt 2 (margin 0.05, 72.46% hit, 13.49% `allOut`)** | **0.10** | **1,417,162 ± 3,388** | **1,419,250** | **1,475,142** | **200/200 (100.0%)** | **90.7%** | **2.387 ms/move** |
| *[3-ply `allOut`] Ref: 8.77M Soft-NN Champion (`pl975_tb2_g2_9m`)* | *0.05* | *1,422,826 ± 3,037* | *1,427,300* | — | *200/200 (100.0%)* | *91.0%* | *0.725 ms/move* |

- [x] **Step 2.3 — Decision Gate for Phase MAC-3 & Scaling:** Passed decisively — M = 14 Closed-MDP Opt 2 (m = 0.05) beat paired 500k Soft-NN on both 2-ply (+8.9k) and 3-ply `allOut` (+9.2k mean / +10.7k median / +0.6 percentage points TRT) while holding a verified strict lower bound.

---

## 7. Phase MAC-3: Exact Full-Game Finite-Horizon (L = 0 → 229) & Stitched Endgame

### Local Glossary
- **Exact Cell-Count Directed Acyclic Graph (DAG) Dynamic Programming:** Because every zero-line-clear move strictly increases the number of filled cells on the board (by +4 for standard placements, or +2/+3 for clipped row-0 locks), sweeping all boards within a line slice in descending order of filled cell count solves every slice to **0.0 exact residual in one pass** instead of 25–35 Value Iteration sweeps.
- **Two-Piece FH-to-Stationary Scale Mapping (and the −0.70 Kink):** Converts a stationary NN value (V_stat, in discounted Tetris-equivalents, anchored at the NN's empty-board value E_NN(0) ≈ 9.30) into remaining finite-horizon NES points (V_FH(b, L)) using a piecewise-linear curve with a bend ("kink") at 0.70 Tetris-equivalents below an empty board (V_stat ≈ 8.60). Empirically across all 500k solved boards, two distinct physical regimes meet right around that point:
  - *Above the kink (V_stat ≥ E_NN(0) − 0.70):* Survival is still ~100%; score differences just reflect minor burns or Tetris readiness, so V_FH changes gently at the local Tetris rate of 1,200 × (level + 1) points per Tetris (24k at L = 0, 34.8k at L = 220).
  - *Below the kink (V_stat < E_NN(0) − 0.70):* Buried holes and high stacks introduce genuine top-out risk, which puts the *entire* remaining game at stake — so the slope abruptly steepens (to ~152k points per Tetris at L = 0: 151.6k for macro margin 0.05, 154.2k for macro margin 0.00) and scales proportionally straight down to 0.0 at V_stat = 0.
- **Stitched Stationary + FH Policy:** Uses the stationary γ = 0.975 Closed-MDP tablebase in early/midgame (L < 210) and switches cleanly to the exact finite-horizon Closed-MDP tablebase for the final 20 lines (L ≥ 210). Both tablebases are solved with zero NN values; at runtime, both share the same 3-ply `allOut` hybrid evaluator for out-of-TB moves.
- **Rollout Horizon Cap (`hMax`) & Macro Margin (`mTeq`):** `hMax` is the maximum number of pieces a rollout may play before being cut off as a timeout (priced as 0.0 continuation; 80 in MAC-2b, up to 100 in `SRMRO002`). The FH macro margin (`mTeq`) subtracts a small safety penalty (0.05 or 0.00 Tetris-equivalents, scaled by local level and remaining horizon) on macro exits to control winner's curse.
- **Walker Bias vs. Rollout Variance:** Raising the rollout count M reduces *variance* (finite-sample noise and winner's curse), whereas improving the rollout policy (adaptive crisis beam, higher `hMax`, selective 3-ply crisis) and enlarging the clean core reduces *systematic bias* (the gap between the offline walker's failure rate and the stronger runtime player's failure rate).

### Implementation & Solve Checklist (Steps 3.1–3.2)
- [x] **Step 3.1 — Implement exact backward-induction FH solver reusing `SRMAC002` + `SRMRO002`** (`nb_macro_fh.hpp`, `solve_macro_fh_20row.cpp`, 562 `MacroFh` unit-test assertions, 3-way + fresh verification review SIGN-OFF):
  - Precomputes exact 0-frame Ply-1 + Ply-2 OUT → TB2 compact CSR (`CoreTransitionGraph20`, 33s once in RAM) including `!fitsKey` overhangs and exact out-of-core ply-1/ply-2 terminal clear envelopes.
  - Solves all 230 slices L = 229 → 0 backward in **51–56 seconds** (residual 0.000e+00) via exact 1-pass 201-bucket cell-count DAG dynamic programming (handling clipped row-0 +2/+3 locks) + compact `macroValRing` (135 MB) + dynamic exact ring buffer (`ringSlices = maxSpan + 1`) + atomic streaming `SRMFH001` writer (1.62 GB on disk, ~2.3 GB peak RAM).
- [x] **Step 3.2 — Solve full-game L = 0 → 229 (Pass 0 + Pass 1, M = 14, zero new rollouts, zero NN values in Bellman):**
  - `clean_500k_v2_fh_opt2_m14_m05.fh.bin` (Opt 2, `mTeq` = 0.05, 51.0s): E[V_FH(0, 0)] = **1,320,519**, E[V_FH(0, 140)] = 614,635, E[V_FH(0, 220)] = 96,705; Graph-Exact 4k MC = 1,343,971 ± 1,675 (re-entry = 99.13%); Live beam = 3 (zero NN values, 0.018 ms/move) = **1,391,625 ± 4,120** (**+7.5k** vs. stationary live beam = 3, **200/200 = 100% goal**, points in lines 220→230 = +85,655, avgKsEndLines = 232.21).
  - `clean_500k_v2_fh_opt2_m14_m00.fh.bin` (Opt 2, `mTeq` = 0.00, 56.4s): E[V_FH(0, 0)] = **1,342,736**, Graph-Exact 4k MC = **1,343,735 ± 1,682 (z = 0.59)**; Live beam = 3 = 1,389,690 ± 6,175 (median **1,403,870**, 199/200, points in lines 220→230 = +86,681, avgKsEndLines = 232.34).

### Six Key Findings From Phase MAC-3

1. **Exact 1-pass full-game solving in under a minute:** Reusing the exact same 500k `SRMAC002` graph and Pass 0 + Pass 1 rollouts (M = 14) with **zero new rollouts** and **zero NN values**, `solve_macro_fh_20row` (`SRMFH001`) solved all 230 slices backward in **51–56 seconds** (residual 0.0, 1.62 GB on disk, ~2.3 GB peak RAM) with Graph-Exact 4,000-game FH Monte Carlo parity of **z = 0.59**.

2. **Naive proportional NN scaling fails catastrophically on full-game FH (6.4× mean absolute error fix):** Scaling a stationary NN by E_FH(0, L) / E_NN(0) multiplies local stack-quality differences (V_stat − E_NN(0)) by **6.0×** at L = 0 (143.7k instead of 24.0k per Tetris) and overestimates weak boards at L = 220..229 by +18k–22k, collapsing 2-ply hybrid to 1,367.6k (26.3% lines 220–229 core hit rate). Measuring the empirical 500k V_FH vs. V_stat curve discovered the two-piece physical mapping (`FhHybridScaleTable`, −0.70 kink anchored at E_NN(0) ≈ 9.30 → kink ≈ 8.60), cutting out-of-TB mapping mean absolute error **6.4×** (11.8k → 1.9k at L = 0, 4.1k → 640 at L = 140) and jumping 2-ply hybrid by **+25.2k** (1,367.6k → 1,392.8k) immediately.

3. **Why Stationary Closed-MDP beats Pure FH before L ≈ 200 (exact same states, exact same rollouts):**
   Even though both solves use the exact same 500k core and exact same Pass 0 + Pass 1 rollouts, undiscounted γ = 1.0 puts **6.0× more Tetrises at stake** on every move at L = 0 than stationary γ = 0.975:

   | Line L | Remaining FH Value (E_FH / Local Tetris Pts) | Stationary Value (γ = 0.975) | FH Death Penalty vs. Stationary |
   |---|---:|---:|---:|
   | L = 0 | **55.0 Tetrises** (1.32M / 24k) | 9.19 Tetrises | **6.0× harsher** |
   | L = 140 | **24.4 Tetrises** (615k / 25.2k) | 9.19 Tetrises | **2.7× harsher** |
   | L = 192 | **~9.2 Tetrises** | 9.19 Tetrises | **1.0× (crossover)** |
   | L = 210 | **5.0 Tetrises** (166k / 33.6k) | 9.19 Tetrises | **0.5×** |

   - Across visited macro exits in Graph-Exact FH Monte Carlo, our beam = 3 (`hMax` = 80) walker had a **0.87% failure rate** (roughly half true top-outs, half `hMax` timeouts priced as 0.0). At L = 0, that costs 0.0087 × 55.0 = **0.48 Tetrises (~11.5k points) per macro exit** (vs. only 0.08 Tetrises = ~1.9k points in stationary), and a single unlucky failure in M = 14 drops a macro edge by **−94k points** (−3.9 Tetrises).
   - When the runtime player *actually is* beam = 3 (`--mode=verify`), that conservatism pays off: FH beat stationary live beam = 3 (**1,391.6k, 200/200 survival** vs. 1,384.1k, 197/200).
   - Under **3-ply `allOut`** runtime (which survives 200/200 with 0% deaths), beam = 3's 0.87% offline failure rate is overly pessimistic — causing pure FH to burn extra early singles and doubles (score at line 140 of 772.4k vs. 786.0k = **−13.6k**, TRT 89.4% vs. 90.7%). Around the L ≈ 192–210 crossover, FH's stakes drop below stationary's, eliminating the over-conservatism and unlocking exact endgame overshoot.

4. **Bias vs. variance — why high M alone cannot fix early-game FH:**
   - Raising M from 14 → 100+ crushes *variance* (single-sample cliffs shrink ~7× and winner's curse disappears), **but** even at M = ∞ a beam = 3 (`hMax` = 80) walker still has a true mean ~0.87% failure rate baked into every exit at L = 0.
   - Making pure early-game FH beat stationary under 3-ply runtime requires fixing the **walker bias** first (larger 2M–4M core, `hMax` = 100, and a stronger crisis walker), then raising M (or adaptively resampling only the < 0.5% of nodes that fail in Pass 0).

5. **Exact FH unlocks +9.1k to +11.2k in the final 10 lines (L = 220 → 230) — and why early-game FH upside is small in 30 Hz 0-frame:**
   - On 3-ply `allOut`, pure FH jumped points scored across lines 220→230 from stationary **+82,153** (average killscreen end line 231.37) to **+91,262 / +93,360** (average killscreen end line **232.54–232.60**, +1.23 extra overshoot lines at 30×) by deliberately burning singles, doubles, or triples at L = 225..229 to set up a 229 → 233 30× Tetris — even with line-agnostic stationary rollouts.
   - By contrast, early-game FH timing in 30 Hz 0-frame has modest upside (~a few hundred to ~1–2k points total): 30 Hz 0-frame is already pinned at ~99.5%–100% survival and ~91% TRT (compressing the risk-reward ramp that will matter much more in 10 Hz 18-frame DAS-aware real-time play), and midgame level-up boundary timing (such as burning 1 single at line 145, 155, …, 225 so a Tetris crosses into the higher multiplier for +1,100–1,160 points) only triggers on surface or overhang skims above the well or mild droughts without an I-piece.

6. **Stitching Stationary Closed-MDP (L < 210) + Exact FH Closed-MDP (L ≥ 210) sets a new all-time record on both validation and untouched held-out seeds:**
   - On validation seed 30,000,000 (200 games), combining Stationary Opt 2 (margin 0.05, runtime m = 0.10) for L < 210 (score at line 140 = 785,978) with Exact FH Opt 2 (macro margin 0.00, runtime m = 0.05) for L ≥ 210 (points in lines 220→230 = +90,430, average killscreen end line = 232.53) achieved **1,423,325 ± 3,358** (median **1,427,620**, 90th percentile **1,478,520**, **200/200 = 100.0% survival**, 90.5% TRT, 2.35 ms/move) — **+6,163** above 500k Stationary 1,417.2k and **+499** above the 8.77M Soft-NN champion 1,422.8k.
   - **Step 4.0 Held-Out Confirmation (500 untouched games, seed = 700,000, 11.7 minutes / 701.5s on local Mac):** The exact same locked 500k stitched champion (`clean_500k_v2_opt2_m14_m05.tb.bin` + `clean_500k_v2_fh_opt2_m14_m00.fh.bin`, 3-ply `allOut` k = 6, `pl975_tb2_g2_mixed_nonfits_9m.nn.bin`, ZERO NN values in either TB solve, 17.5× smaller TB) scored **1,424,334 ± 2,235** (median **1,431,200**, 90th percentile **1,479,360**, max **1,543,000**, 90.7% TRT, score at line 140 = 787,678, points in lines 220→230 = +90,265 [survivors +91,055], average killscreen end line = 232.58, hit = 72.50%, `allOut` = 13.09%, 2.369 ms/move) — beating our 17.5× larger 8.77M Soft-NN champion (**1,420,612 ± 2,171**, median **1,427,470**, 90th percentile 1,477,400, max 1,522,000, 500/500, 90.9% TRT) by **+3,722 mean, +3,730 median, +1,960 90th percentile, and +21,000 max**. All 500 games survived cleanly through the stationary prefix (L < 210, 100.0% maxout ≥ 1M); all 6 top-outs (494/500 = 98.8% goal; survivors mean 1,426,032) occurred at lines 212–228 during aggressive killscreen sell-out on the 500k core (lines 220–229 core hit rate 71.89%), directly motivating scaling the clean core to 2M–4M in Phase MAC-4.

### Phase MAC-3 `full19` Results Table (seed 30,000,000, 200 Paired Games & Held-Out Seed 700,000)

| Evaluator & Agent (500k Clean Core, M = 14) | Runtime m | Mean ± Standard Error | Median | Goal (230 Lines) | Score at L = 140 | Points L = 220→230 | Avg. Killscreen End Line | TRT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Live NN-Value-Free (beam = 3, seed 30M):** | | | | | | | | |
| [Live beam=3] Stationary Opt 2 (margin 0.05 / 0.00) | — | 1,373.3k / 1,384.1k | 1,402.0k / 1,398.6k | 98.0% / 98.5% | — | — | — | 88.4% / 89.1% |
| **[Live beam=3] Exact FH Opt 2 (macro margin 0.05)** | — | **1,391,625 ± 4,120** | 1,396,250 | **200/200 (100%)** | 769,970 | **+85,655** | 232.21 | 88.3% |
| [Live beam=3] Exact FH Opt 2 (macro margin 0.00) | — | 1,389,690 ± 6,175 | **1,403,870** | 199/200 (99.5%) | 767,995 | **+86,681** | 232.34 | 88.4% |
| **Paired 3-Ply `allOut` (k = 6, hardened NN, seed 30M):** | | | | | | | | |
| [3-ply `allOut`] Stationary Opt 2 (margin 0.05) baseline | 0.10 | 1,417,162 ± 3,388 | 1,419,250 | 200/200 (100%) | **785,978** | +82,153 | 231.37 | 90.7% |
| [3-ply `allOut`] Pure FH Opt 2 (macro margin 0.05) | 0.05 | 1,409,843 ± 3,307 | 1,412,460 | 200/200 (100%) | 772,408 | +91,262 | 232.54 | 89.4% |
| [3-ply `allOut`] Pure FH Opt 2 (macro margin 0.05) | 0.00 | 1,412,978 ± 3,349 | 1,413,460 | 198/200 (99.0%) | 777,729 | +91,134 | 232.52 | 89.7% |
| [3-ply `allOut`] Pure FH Opt 2 (macro margin 0.00) | 0.10 | 1,401,832 ± 3,191 | 1,401,460 | 199/200 (99.5%) | 765,883 | **+93,360** | **232.60** | 88.7% |
| [3-ply `allOut`] Stitched Stationary (L < 200) + FH (margin 0.05, L ≥ 200) | 0.10 / 0.05 | 1,421,649 ± 3,464 | 1,424,550 | 199/200 (99.5%) | 785,978 | +89,014 | 232.41 | 90.5% |
| [3-ply `allOut`] Stitched Stationary (L < 210) + FH (margin 0.05, L ≥ 210) | 0.10 / 0.05 | 1,422,734 ± 3,382 | 1,426,940 | 199/200 (99.5%) | 785,978 | +90,124 | 232.52 | 90.5% |
| **[3-ply `allOut`] Stitched Stationary (L < 210) + FH (margin 0.00, L ≥ 210)** | **0.10 / 0.05** | **1,423,325 ± 3,358** | **1,427,620** | **200/200 (100%)** | **785,978** | **+90,430** | **232.53** | **90.5%** |
| *[3-ply `allOut`] Ref: 8.77M Soft-NN Champion (`pl975_tb2_g2_9m`)* | *0.05* | *1,422,826 ± 3,037* | *1,427,300* | *200/200 (100%)* | — | — | — | *91.0%* |
| **Untouched Held-Out Confirmation (seed 700,000, 500 Paired Games):** | | | | | | | | |
| **[3-ply `allOut`] 500k Stitched Stationary (L < 210) + FH (margin 0.00, L ≥ 210)** | **0.10 / 0.05** | **1,424,334 ± 2,235** | **1,431,200** | **494/500 (98.8%)** | **787,678** | **+90,265** | **232.58** | **90.7%** |
| *[3-ply `allOut`] Ref: 8.77M Soft-NN Champion (`pl975_tb2_g2_9m`)* | *0.05* | *1,420,612 ± 2,171* | *1,427,470* | *500/500 (100%)* | — | — | — | *90.9%* |

### Follow-Up Probe: 500k-Core Crisis Walker & `hMax` Sensitivity (`pl975_5m_dig500.dig.bin`)
To design the next rollout pass rigorously, we ran a paired probe directly into the 500k clean core measuring 500k core re-entry rate, top-outs, timeouts, average pieces and lines cleared on recovered digs, and discounted 500k core return:

| Walker (500k Core Target, Hardened NN) | Episodes | 500k Core Re-entry | Top-Out | Timeout | Avg. Pieces | Avg. Lines | Core Return ± Error | 3-Ply Rate | Speed (10 threads) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| beam = 3 (`hMax` = 60) | 2,000 | 96.55% | 0.25% | 3.20% | 15.14 | 6.04 | 8.1645 ± 0.0324 | 0.0% | 0.040 ms/move |
| beam = 3 (`hMax` = 100) | 2,000 | 98.45% | 0.25% | 1.30% | 16.34 | 6.53 | 8.2555 ± 0.0246 | 0.0% | 0.040 ms/move |
| adapt(3/8, H ≥ 12) (`hMax` = 60) | 2,000 | 97.40% | **0.10%** | 2.50% | **15.00** | **5.99** | 8.2275 ± 0.0289 | 0.0% | 0.095 ms/move |
| **adapt(3/8, H ≥ 12) (`hMax` = 100)** | 2,000 | **99.15%** | **0.10%** | **0.75%** | 16.06 | 6.40 | **8.3117 ± 0.0207** | 0.0% | **0.096 ms/move** |
| adapt(3/full, H ≥ 12) (`hMax` = 60) | 2,000 | 97.50% | **0.05%** | 2.45% | **15.00** | **5.99** | 8.2405 ± 0.0281 | 0.0% | 0.266 ms/move |
| *Paired 3-ply subset (`hMax` = 60):* | | | | | | | | | |
| beam = 3 | 300 | 97.33% | 0.33% | 2.33% | 15.77 | 6.32 | 8.1963 ± 0.0767 | 0.0% | 0.043 ms/move |
| adapt(3/8, H ≥ 12) | 300 | 96.33% | **0.00%** | 3.67% | **14.91** | **6.01** | 8.1560 ± 0.0851 | 0.0% | 0.107 ms/move |
| **selective 3-ply (H ≥ 13 or holes ≥ 3)** | 300 | **99.33%** | **0.00%** | **0.67%** | 15.25 | 6.07 | **8.3807 ± 0.0486** | 61.4% | 9.950 ms/move |
| full 3-ply (k = 6) | 300 | 98.67% | **0.00%** | 1.33% | 15.15 | 6.09 | **8.3991 ± 0.0546** | 100.0% | 16.448 ms/move |

**Walker takeaways for the next run:**
1. **Average pieces and lines are nearly flat across walkers** (~15.0–15.8 pieces / ~6.0–6.3 lines on recovered crisis digs); the real separation is in **not dying or timing out** and in core return quality.
2. **adapt(3/8, H ≥ 12) + `hMax` = 100 is the clear default rollout walker:** Cuts crisis failure rate **4.1×** (3.45% → 0.85%), cuts true top-outs **2.5×** (0.25% → 0.10%), and captures over half the gap to full 3-ply on core return (8.165 → 8.312 vs. 3-ply 8.399) — while `hMax` = 100 already fits natively in `SRMRO002` (`MACRO_MAX_HMAX` = 100) at < 0.5% extra compute, and H ≥ 12 fires far less often on full rollout passes (~1.3×–1.6× wall time vs. 2.4× on the crisis suite).
3. **Selective 3-ply (H ≥ 13 or holes ≥ 3) matches full 3-ply completely** (0.00% top-outs, core return 8.38 vs. 8.40) and is a viable optional upgrade if we later want pure FH to match 3-ply runtime even at L = 0.

---

## 8. Strategic Takeaways, Limitations & Phase MAC-4 Roadmap

### Local Glossary
- **Two-Regime FH Closure:** Reusing a single stationary rollout layer across midgame lines (L = 0..223, where returning to a clean stack is near-optimal) while switching to short line-aware terminal rollouts for the final sell-out window (L = 224..229).

### Four High-Level Strategic Takeaways
1. **Closed-MDP beats Soft-NN at matched scale — and does so with zero NN values in the solver:** On the exact same 500k clean core, Opt 2 (margin 0.05) beat Soft-NN by **+8.9k** on 2-ply and **+9.2k mean / +10.7k median / +0.6 percentage points TRT** on 3-ply `allOut` (**1,417.2k**, 200/200, 90.7% TRT) — getting within **5.7k** of a 17.5× larger 8.77M Soft-NN TB. Removing Soft-NN's m = 0.30/0.45 boundary penalty eliminated boundary-tax distortion and produced strictly cleaner in-TB relative values without any OOD blowup risk.
2. **The 500k runtime-search irony (why core size still matters for pure solving):** While the 500k Closed-MDP TB values are strong enough to drive **1,417.2k** stationary and **1,423.3k** stitched on validation seed 30,000,000 (**1,424.3k** on held-out seed 700,000) with 3-ply `allOut`, the pure executable beam = 3 lower bound at 500k on seed 30,000,000 sits at **1,384.1k** (stationary) / **1,391.6k** (FH) — a ~33k gap caused by 500k only covering ~73% of moves (~18 exits/game, delegating ~27% of play to beam = 3). Scaling the clean core from **500k → 2M–4M** raises core hit rate from 73% → **86%–92%+**, cuts macro exits **~2.5×–3×**, shrinks rollout lengths (~4.5–5.5 pieces), and pushes both the pure executable lower bound and the 3-ply ceiling well past our 8.77M Soft-NN champion.
3. **Lower bound vs. upper bound:** Closed-MDP strictly pushes the realizable *lower bound* upward (9.27–9.30 stationary vs. the impossible drought-free ceiling of 10.383). If we later want a formal *upper bound* bracketing optimal play from both sides, we can reuse the exact same `SRMAC002` core with an admissible optimistic exit relaxation (tightening as core size grows from 500k → 4M+).
4. **Exact full-game FH reuses stationary rollouts for free and unlocks the endgame:** Because `SRMRO002` already records undiscounted base points (`rawNormReward60`), lines cleared, and pieces elapsed, backward-inducing all 230 line slices costs zero extra rollouts and under 1 minute on a laptop — immediately unlocking +9k–11k in the killscreen approach.

### Phase MAC-4 (Deferred Blueprint — Not Yet Launched): Scaled Closed-MDP (2M–4M Clean Core, adapt(3/8) + `hMax` = 100 & Optional Two-Regime Endgame)

#### Step 4.0 — Held-Out Confirmation (Completed, 11.7 min on Local Mac)
- [x] **Confirmed 500k Stitched Closed-MDP Champion on 500 untouched games (seed = 700,000):** Scored **1,424,334 ± 2,235** (+3,722 over 8.77M Soft-NN champion 1,420,612 ± 2,171; full breakdown in Section 7 Finding 6 and table above).

#### Step 4.1 — Engineering Prep Before Scaling to 2M–4M
- [ ] **Extract 2M (up to 2.5M) top-popularity clean core** directly from the existing 100k-game census (`experimental/das_tablebase/data/l19_30hz/census_g2/chunk_{00,01}.bin`, which holds **2,526,304** pure visits ≥ 2 0-hole boards; verify 0-hole purity and exact min-visits threshold). For Track B (**4M clean**), first collect additional `nb_state_census --mode=collect` chunks (e.g., +100k–200k games) so all 4M clean states have visits ≥ 2.
- [ ] **Optional `build_macro_graph_20row` upgrades (keep `SRMRO002` format compatible):**
  1. Lock rollout CLI flags for fresh passes to **`--beam=3 --crisis-beam=8 --crisis-min-h=12 --h-max=100`** (already implemented and tested in `SRMRO002`, zero format change).
  2. *(Optional, for pure early-game FH)* Add `--crisis-ply3-k=6 --crisis-ply3-min-h=13 --crisis-ply3-min-holes=3` (selective 3-ply only on deep crisis states) and time a 1% slice to verify real full-pass trigger rate (< 2–5% of moves).
  3. *(Optional, cheap variance killer)* Add an **adaptive failure-resampling** mode (`--resample-failed-from=pass0.mro.bin --extra-layers=K`) on the < 0.5% of nodes with Pass-0 failures, or run M = 21–28 (3–4 independent M = 7 passes) on a cloud virtual machine so single-sample failure variance at L = 0 drops 2×–4×.
- [ ] **Scale-hardening `solve_macro_fh_20row` for 2M–4M:**
  - At **2M** on 16 GB Mac, `buildCoreTransitionGraph20` + `solveMacroFh20` (~8.5–11 GB peak) fits in RAM, while at **4M** a 64+ GB cloud virtual machine (Hetzner CCX63, 48 vCPU / 192 GB RAM) keeps everything resident with zero disk spill (or add optional temp-file chunk spill in `buildCoreTransitionGraph20` if running 4M locally).
  - Verify `macroValRing` stays within RAM budget (auto-falls back to inline gather above `MACRO_FH_VAL_RING_BUDGET_BYTES`; expose `--macro-val-ring-mb` for 192 GB cloud hosts).
  - *(Optional, for compact stitched downloads)* If downloading only endgame slices L = 190..229 (~1.12 GB at 2M instead of full ~6.47 GB), add `--min-lines` support to `solve_macro_fh_20row` and relax `validateMacroFhHeader` to allow partial slice ranges.
- [ ] **Mandatory 3-reviewer gate (Logic, Perf & Scale, Readability) + unit tests + verification matrix** on all Step 4.1 code changes before launching cloud or local compute.

#### Step 4.2 — Two Compute Track Options (Unmeasured on CCX63 — Time a 1% Slice First per `docs/time_estimation.md` Rules 2 & 5)
> [!IMPORTANT]
> **Per [time_estimation.md](../time_estimation.md) Rules 2 & 5:** All CCX63 durations below are **unmeasured rough projections** extrapolated from local 10-thread Mac rates (2,745–2,798 rollouts/s on 500k beam = 3; 51–56s for 500k 230-slice FH). Before committing full passes on CCX63, always run a ~30–60s **1% rollout slice** with the real target `coreIndex` and `--crisis-beam=8 --crisis-min-h=12 --h-max=100` loaded and recompute exact units × measured rate.

- **Track A — 2M Clean Core, adapt(3/8, H ≥ 12), `hMax` = 100, M = 14 (or M = 21) on Hetzner CCX63 (48 vCPU / 192 GB RAM, ~€1.20/hr):**
  1. `build_macro_graph_20row --mode=discover` (2M dual Opt 1 + Opt 2): projected ~8–10M unique b'' → roughly 5–10 min on 48 vCPU (unmeasured on CCX63; verify on 1% slice).
  2. Rollout passes `pass0`, `pass1` (and optional `pass2` for M = 21) with `--beam=3 --crisis-beam=8 --crisis-min-h=12 --h-max=100`: at ~9M unique b'' × 7 = 63M rollouts/pass × 2 passes = 126M rollouts; assuming unmeasured ~8,000–14,000 rollouts/s on 48 vCPU → roughly **2.5–4.5 hr total (~€3–€5.50)** (re-estimate from 1% slice).
  3. Exact Double-Q check (Pass 0 vs. Pass 1) + Stationary M = 14/21 Opt 2 solves (m = 0.0, 0.05) + Full-Game 230-slice Exact FH solves (`solve_macro_fh_20row`, roughly ~2–5 min each on 48 vCPU, unmeasured).
  4. Pull solved `.tb.bin` (~88.0 MB) + `.fh.bin` (~6.47 GB full, or ~1.12 GB for L = 190..229 if `--min-lines` is implemented in Step 4.1).
- **Track B — 4M Clean Core (CCX63, 48 vCPU / 192 GB RAM; requires extra census chunks first):**
  - Roughly ~2× Track A (~5–9 hr total unmeasured projection, **~€6–€11**), targeting **90%–92%+** core hit rate, **~1,410k+ pure NN-value-free live executable lower bound**, and **~1,430k+ 3-ply `allOut`** (both pure FH and stitched).

#### Step 4.3 — Evaluation & Decision Gates
- [ ] **Exact Bellman & Double-Q gates:** Stationary Live Closed-MC lower bound (m = 0.05), Graph-Exact FH MC z ≤ 3.5 on `mTeq` = 0.0, zero-residual 1-pass cell-DAG dynamic programming (residual = 0.0).
- [ ] **Paired seed = 30,000,000 (200 games) & untouched held-out seed = 700,000 (500 games) comparisons:** Compare **Live NN-value-free** (`--mode=verify`, pure executable lower bound), **Pure Full-Game FH** (L = 0 → 230, testing whether 2M–4M + adapt(3/8) + `hMax` = 100 eliminates the early-game gap outright), and **Stitched Stationary (L < 210) + FH (L ≥ 210)** on 2-ply and 3-ply `allOut`.
- [ ] **Decision gate for Two-Regime FH Endgame Rollouts (L = 224..229):** Inspect lines 220–229 core hit rate, points scored in lines 220→230, and average killscreen end line at 2M–4M before investing in line-aware sell-out rollouts (higher core hit rate at 2M–4M may already capture most of the remaining endgame gap; if `allOut` at L = 224..229 still leaves points on the table, run the 6-slice Two-Regime closure below).
- [ ] **Transfer to 10 Hz 18-frame DAS-aware real-time play (primary StackRabbit target):** Once 2M–4M 30 Hz confirms the full-game FH recipe, port `SRMAC002`/`SRMRO002`/`SRMFH001` to 10 Hz 18-frame real-time play (2-bucket DAS value table, K = 2), where genuine midgame top-out risk (~5%–15%) gives full-game FH a much steeper risk-reward advantage across the entire L = 130 → 230 band.

#### Deferred Follow-Up: Two-Regime FH Endgame Rollouts (L = 224..229)
- **Why stationary rollouts are suboptimal near killscreen:** Fixed stationary `SRMRO002` re-entry paths are line-count-blind (for example, at L = 228 a stationary walker may burn 2 singles to dig back to the clean core and end the game at L = 230 instead of selling out for a killscreen Tetris), and a clean 0-hole core misses high/messy killscreen sell-out boards. Reusing stationary `SRMRO002` across L = 0 → 229 already captured **+9k–11k** in L = 220 → 230 (pushing avgKsEndLines to 232.60), while leaving residual upside on out-of-core boards in the final ~6 lines.
- **Two-regime closure design (still 100% NN-value-free):**
  1. Reuse the single stationary `SRMRO002` layer across L = 0..223 (0× extra rollout work).
  2. For the short killscreen sell-out window (L = 224..229 = ~6 slices, optionally on a dedicated endgame sell-out core), run short **line-aware terminal rollouts** guided by an `SRNNF001` policy that terminate at L ≥ 230 (or core hit / top-out) and score only exact realized NES points (zero NN values in the Bellman equation). Because average remaining horizon at L = 224..229 is only 3.5 lines (~3–5 pieces/rollout vs. ~6.7 pieces stationary), 6 slices cost ~2.5–3× of a single stationary pass (~4.5–5h on local Mac, ~1.5h unmeasured projection on CCX43/CCX63).
