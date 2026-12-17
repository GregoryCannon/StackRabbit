# Plan: Policy-Closed MDP via Rollout-to-TB-Reentry Macro-Transitions (MAC)

**Audience:** Engineering agents implementing and verifying the Policy-Closed MDP prototype.
**Goal:** Eliminate neural-network **value** reads from the Bellman equation completely by closing out-of-TB exits with pre-recorded, executable R3_beam3 (NoSnap) rollout macro-transitions back into a compact clean core tablebase — producing a **100% NN-value-free, realizable lower bound** for both stationary γ = 0.975 and exact undiscounted full-game Finite-Horizon (L = 0 → 229) 30 Hz Level 19 Next-Box play.

Companion references:
- [docs/plans/completed_2026-11-25_tetris_20row_tablebase_plan.md](completed_2026-11-25_tetris_20row_tablebase_plan.md) (Section 0 non-negotiable invariants)
- [docs/plans/completed_2026-12-13_tetris_20row_30hz_retrospective.md](completed_2026-12-13_tetris_20row_30hz_retrospective.md) (EZ-6 30 Hz g2 champion: 1,420.6k, 500/500, 90.9% TRT)
- [docs/plans/completed_2026-12-15_macro_reentry_mdp_retrospective.md](completed_2026-12-15_macro_reentry_mdp_retrospective.md) (MAC-1 through MAC-3 results & takeaways)
- [docs/time_estimation.md](../time_estimation.md) (same-host Mac 10-thread rates & scoreboard)
- [AGENTS.md](../../AGENTS.md)

---

## 1. Locked Design Decisions

### Why Start on the 500k Clean Hyper-Hypercore (Validated by Baseline Valuation Audit)
Empirical 100k-game census (`experimental/das_tablebase/data/l19_30hz/census_g2/chunk_{00,01}.bin`), exact full-TB frontier probe (`probe_clean_macro_frontier`), and 1,500-exit baseline valuation audit (`probe_macro_vs_ppi_vs_nn`) on 30 Hz Level 19 g2:
- **Clean 500k core** (0 holes, top 500,000 census boards, 100.0% open right well, visits ≥ 15 in 100k games): **72.96%** pure ε = 0 state hit, **87.66%** ply-1+2 (!allOut) coverage, **3.36M** exact raw Opt 1 `allOut` tuples, **2.05M** exact deduplicated post-2-piece b'' macro-nodes (1.64× dedup; Opt 2 adds ~25–35% competitive exits into the same shared b'' table).
- **Baseline valuation audit vs. M = 28 stratified PPI oracle (`probe_macro_vs_ppi_vs_nn`):**
  - **NoSnap (R3_beam3 natural core-hit termination) beat forced Snap on Bias and MAE across all 3 suites:** on 500k clean exits (99.0% re-entry, 0.71% died, 0.25% timeout, mean pieces 6.84), **NoSnap Bias = −0.086 Teq** (−0.94% of 9.12 — smaller than raw NN bias of −0.097 before solver margins), MAE = 0.186 at M = 21 (pure Monte Carlo SE = 0.174), saturating right at **M = 14–21** (M = 70 only moves MAE 0.186 → 0.176).
  - On 3.0M real-game `allOut` exits (98.0% re-entry), NoSnap Bias = −0.143 Teq (M = 21, p95 = +0.268 vs. raw NN +0.281; on holed exits Macro M = 70 cut p95 from raw NN +0.503 down to +0.349).
- **Build budget (16 GB Mac, 10 threads):** ~6–7m frontier discovery (Opt 1 + Opt 2 dual-flag) + **~100–110m** per M = 7 (1 × 7 piece-stratified) R3_beam3 (NoSnap) rollout pass (hMax = 80), 218.9 MB on disk per M = 7 pass.
- Scaling later to **2.0M–4.0M clean** (with adaptive crisis beam and/or cloud compute) uses the exact same `SRMAC002`/`SRMRO002`/`SRMFH001` binary formats and solver code.

### Exact Closed-MDP Bellman Operator (Dual Opt 1 + Opt 2 via One Shared Graph)
For every core board b ∈ S and piece pair (p, n):
1. **Ply-1 in-core moves:** b →(p)→ b1 ∈ S priced directly via exact V(b1, n).
2. **Ply-2 OUT → TB2 moves:** b →(p)→ b1 ∉ S →(n)→ b2 ∈ S (including temporary `!fitsKey` ply-1 overhangs cleared on ply-2) priced directly via exact E_{n2|n}[V(b2, n2)].
3. **Macro-transition edges (shared `SRMAC002` topology tagged with `flags = isAllOut`):**
   - **`isAllOut = 1` (Opt 1):** Emitted whenever (b, p, n) has zero ply-1 and zero ply-2 hits in S (1 canonical post-2-piece exit `(lc1, lc2, macroId)` proposed once at graph-build time by beam-3 2-ply NN; zero NN values stored or queried at solve time).
   - **`isAllOut = 0` (Opt 2 competitive exit):** Emitted when (b, p, n) *does* have an in-core hit, **and** the guide NN's top-1 move is a double-miss (b1 ∉ S and b2 ∉ S) whose 2-ply NN Q-value beats the best in-core ply-1/2 move. Both edge types deduplicate into one shared b'' table (`macroBoards[]`), so expensive `SRMRO002` rollouts are built **once** and reused by both `--macro-allout-only=1` (Opt 1) and `--macro-allout-only=0` (Opt 2, ~3 min per 500k stationary solve, ~51–56s per 230-slice FH solve).
   - Evaluate macro-node `macroId` across all loaded additive M = 7 passes k ∈ {0..K−1} with exact 1st-order Markov NES piece weighting P(n2 | n) and optional `--macro-margin` (default 0.0 for Opt 1; sweep 0.0 / 0.05 / 0.10 on Opt 2):
     - **Stationary (PerLine / PerPiece):**
       $$V_{\text{macro}}(b'', n) = \max\!\left(0,\;\sum_{n_2=0}^{6} P(n_2 \mid n) \cdot \frac{1}{K} \sum_{k=0}^{K-1} \left( R^{\text{disc}}_{n_2, k} + \text{stepDisc}(dL, dP) \cdot V_{\text{TB}}\!\left(\text{id}_{n_2, k},\, c^{\text{re}}_{n_2, k}\right) \right) - m_{\text{macro}}\right)$$
       where `stepDisc(dL, dP) = PER_LINE_STEP_TIEBREAK^dP * gamma^dL` for PerLine (exact) and `gamma^dP` for PerPiece, and `id == MACRO_DEAD_ID` contributes 0.0 continuation.
     - **Undiscounted Finite-Horizon (L = 229 → 0, `evalMacroFhEndpoint` in `nb_macro_fh.hpp`):**
       - Starting at post-2-piece line count `linesPost2 = L + lc1 + lc2 < terminalLines`, compute conservative base points `rawBasePts = rawNormReward60 * 20 * (full19LevelAtLines(linesPost2) + 1)` (exact for intra-level rollouts, conservative lower bound across level-ups).
       - If `linesPost2 + dLines < terminalLines`: `rawBasePts + PER_LINE_STEP_TIEBREAK^dPieces * V_FH(reentryBoardId, reentryCurPiece, linesPost2 + dLines)` (0.0 continuation on `MACRO_DEAD_ID`).
       - If `linesPost2 + dLines >= terminalLines` (rollout crosses killscreen): terminal continuation 0.0, reward scaled pro-rata by `(terminalLines - linesPost2) / dLines` (plus exact ply-1/ply-2 out-of-core terminal clear envelopes).
   - **Exact winner's-curse measurement (Split-Sample / Double-Q):** Solving on Pass 0 (M = 7), freezing the greedy policy π*, and evaluating π* with **no max** on independent Pass 1 (M = 7) measures exact selection bias (E_solve − E_eval) to 4 decimal places.

### Binary Formats (Additive, Zero-Copy, Reusable Across Stationary & FH)
1. **`SRMAC002` (Macro-Graph Topology — `*.mac.bin`, 107.9 MB at 500k clean):**
   - Fixed 96-byte `MacroGraphHeader` (`magic = "SRMAC002"`, `level`, `inputSpeed`, `rngMode`, `discountMode`, `gamma`, `beamWidth`, `flags`, `numCoreBoards`, `numEdges`, `numAllOutEdges`, `numMacroNodes`, `coreStateHash64`, `guideNnHash64`, `graphHash64`).
   - `uint32_t rowPtr[numCoreBoards + 1]` (CSR offsets into `edges`, 2.0 MB at 500k).
   - `MacroEdge edges[numEdges]` (8 B each: `uint32_t macroId`, `uint8_t pn` [0..48], `uint8_t lc1`, `uint8_t lc2`, `uint8_t flags` [bit 0 = `MACRO_EDGE_FLAG_ALLOUT`]).
   - `RawBoard25 macroBoards[numMacroNodes]` (lossless 25-byte 200-bit raw board encoding supporting 0–200 holes).
2. **`SRMRO002` (Additive M = 7 Rollout Layer — `*.pass{k}.mro.bin`, 218.9 MB at 500k clean):**
   - Fixed 120-byte `MacroRolloutHeader` (`magic = "SRMRO002"`, `level`, `inputSpeed`, `rngMode`, `discountMode`, `gamma`, `hMax`, `beamWidth`, `flags`, `crisisBeam`, `crisisMinH`, `graphHash64`, `guideNnHash64`, `numCoreBoards`, `numMacroNodes`, `completedNodes`, `passSeed`, `reenteredCount`, `diedCount`, `timeoutCount`).
   - `MacroEndpoint12 endpoints[numMacroNodes * 7]` (12 B each, indexed `[macroId * 7 + n2]`):
     - `uint32_t reentryBoardId` (0..numCoreBoards−1, or `MACRO_DEAD_ID = 0xFFFFFFFF` for died/timeout)
     - `float statDiscReward` (exact discounted intermediate reward for header gamma / discountMode)
     - `uint16_t rawNormReward60` (exact undiscounted intermediate reward in 1/60 Teq = NES base points / 20)
     - `uint16_t metaPacked` (bits 0..2: `reentryCurPiece` [0..6]; bits 3..8: `dLines` [0..63]; bits 9..15: `dPieces` [0..127])
   - Multiple `SRMRO002` passes (`pass0`, `pass1`, `pass2`) load additively for M = 7 → 14 → 21 and enable unbiased split-sample (Double-Q) evaluation (`--eval-macro-rollouts`).
3. **`SRMFH001` (Full-Game Finite-Horizon Tablebase — `*.fh.bin`, 1.62 GB at 500k clean × 230 slices):**
   - Streaming uint16-quantized per-slice value table (`L = 0..229`, 7 pieces/board) written atomically by `solve_macro_fh_20row` and memory-mapped for runtime evaluation.

### Shared Executable Rollout Policy (`pickMacroRolloutStep` / `runMacroRollout`)
- Identical C++ function in `nb_macro_rollout.hpp` used by **both** `build_macro_graph_20row` and live Closed-MDP verification (`--mode=verify`, `solve_macro_fh_20row --mode=verify`):
  1. Rank all legal placements of `curP` by 1-ply guide NN (`evalNnPiece`, with **no** `!fitsKey -> 0.0` zeroing), keep top `beamWidth` (default 3; widens to `crisisBeam` when `holes > 0 || maxH >= crisisMinH`), and expand those candidates to full 2-ply with `nextP` using guide NN only (no guide TB).
  2. Apply the chosen move of `curP`; if the resulting board lands in `core` (NoSnap), **terminate the rollout immediately** and record `(reentryBoardId, reentryCurPiece = nextP, dLines, dPieces, statDiscReward, rawNormReward60)`.
  3. Repeat up to `hMax` pieces (80 in MAC-2b; up to `MACRO_MAX_HMAX = 100` supported natively in `SRMRO002`; `MACRO_DEAD_ID` on top-out or timeout).

### Non-Negotiable Constraints
- Zero edits to `src/`, `experimental/four_row_tablebase/`, `tablebase_fh_20row.hpp`, `solve_fh_20row.cpp`, `benchmark_20row.cpp`, or pre-existing dirty `docs/plans/completed_2026-12-08_playout_policy_iteration_plan.md`.
- `--macro-graph` and `--boundary-nn` are **strictly mutually exclusive** in `solve_20row` (physically preventing NN values from leaking into a Closed-MDP solve via `NoOpBoundaryEval20`).
- All rollout builders support atomic saves (`writeFileAtomically`) and graceful `SIGINT`/`SIGTERM` partial-progress persistence (never discard completed compute).
- Mandatory 3-reviewer gate (Logic, Perf & Scale, Readability) + unit tests + full verification matrix before launching compute.

---

## 2. Phased Implementation & Experiment Roadmap

### Phase MAC-1: Core Library, Graph Builder, Stationary Closed-MDP Solver & Unit Tests (MAC-1)
- [x] **Step 1.1 — Extract canonical 500k clean core (`clean_500k.states.bin`) + run 500k Soft-NN baseline:**
  - Extracted top 500,000 0-hole boards from our 100k census (`clean_500k.states.bin`, 8.00 MB). Hard V_out = 0 (`clean_500k_hard.tb.bin`) solved (E[V(0)] = 3.6066); its `full19` benchmark was skipped per user preference.
  - Solved Section-0-compliant `clean_500k_soft_g2_clean.tb.bin` in 2.0m (`pl975_tb2_g2_mixed_9m.nn.bin`, E_bound = 9.291, `--boundary-margin=0.45 --boundary-margin-clean=0.30 --out-tb2=1`): **E[V(0)] = 8.99879**, maxV = 9.2553 (H = 11, 0 holes), residual = 1.37e-6, **Soft-MC z = 0.95, steps = 31.6** (tb2 = 2.43/g).
  - 200-game `full19` val (seed = 30,000,000, paired with `pl975_tb2_g2_mixed_9m.nn.bin`):
    - 2-ply m = 0.15: 1,304,088 ± 8,565 (98.5% goal, 82.8% TRT, 27.2% hit, 39.2% `allOut` — NN outbids TB by +0.14)
    - **2-ply m = 0.25 (peak):** **1,401,179 ± 4,499** (med 1,405,200, **99.5% goal [199/200]**, **89.5% TRT**, 71.6% hit, 14.4% `allOut`, 0.35 ms/mv)
    - 2-ply m = 0.30: 1,388,510 ± 7,161 (med 1,406,000, 98.5% goal, 89.3% TRT, 74.4% hit, 13.2% `allOut`)
    - 2-ply m = 0.35: 1,379,708 ± 8,550 (med 1,401,040, 98.0% goal, 88.8% TRT, 76.1% hit, 12.3% `allOut`)
    - 2-ply m = 0.40: 1,386,454 ± 7,598 (med 1,401,860, 99.0% goal, 88.9% TRT, 77.7% hit, 11.1% `allOut`)
    - 3-ply `allOut` m = 0.20: 1,392,276 ± 5,295 (med 1,399,090, 99.5% goal, 89.2% TRT, 58.2% hit, 20.4% `allOut`)
- [x] **Step 1.2 — Implement `nb_macro_graph.hpp`, `nb_macro_rollout.hpp` & `build_macro_graph_20row.cpp`:**
  - Separated strictly NN-free `nb_macro_graph.hpp` (atomic I/O via `writeFileAtomically`, strict header/hash/endpoint validation, `guideNnHash64`, `MacroDiscountPowers`, active-node `computeMacroEndpointMeans`) from NN-guided `nb_macro_rollout.hpp` (shared rollout walker with per-thread `MacroNnCache`, deterministic 1-thread == multi-thread dual Opt 1 + Opt 2 discovery).
  - Implemented `build_macro_graph_20row.cpp` (`--mode=discover|rollout|verify`) with per-mode CLI allowlists, time-based `--checkpoint-secs` resumable `.partial` persistence, and `SIGINT`/`SIGTERM` safety.
- [x] **Step 1.3 — Wire Closed-MDP mode into `solve_20row.cpp` / `solver_20row.hpp` & add live Closed-MDP verifier:**
  - Added `--macro-graph=PATH --macro-rollouts=P0[,P1,...] --macro-allout-only=0|1 --macro-margin=F --eval-macro-rollouts=P[,...]` to `solve_20row` (strictly mutually exclusive with `--boundary-nn` / `--boundary-*`; auto-enables `--out-tb2=1`; active-node inner & Double-Q sweeps; on-the-fly Graph-Exact MC verifier `evaluateMacroGraphMC20`).
  - Shared `chooseClosedMdpCoreAction20` between `evaluateMacroGraphMC20` and `build_macro_graph_20row --mode=verify` (live stationary Closed-MDP MC + paired `full19` gameplay).
- [x] **Step 1.4 — Unit tests, verification matrix & 3-reviewer sign-off:**
  - Added comprehensive tiny-core tests in `das_tb_test.cpp` (595 assertions: round-trip & corruption/partial rejection, analytical rollout verification, 1T == 4T, RAM == Disk, warm-start == cold-start, PerLine & PerPiece, Opt 1 & Opt 2 monotonicity, exact Double-Q identities, Graph-Exact MC parity, mutual-exclusion & cross-layer consistency guards).
  - Verification matrix passed: `clang-format --dry-run --Werror` clean, `-Wall -Wextra -Werror` & `-DNDEBUG` clean, `das_tb_test` 63/63 (11,902,810 assertions), `cpp_test_unit` 85/85, `precompute_static_lint` 0 warnings, `git diff --stat -- src/` empty.
  - Independent 3-way review (**Logic**, **Perf & Scale**, **Readability**) completed; all HIGH & MEDIUM findings fixed; **Fresh Verification Reviewer SIGN-OFF (0 HIGH, 0 MEDIUM)**.

### Phase MAC-2: 500k Clean Hyper-Hypercore Closed-MDP Proof-of-Concept (MAC-2)
- [x] **Step 2.1 — Built initial 500k clean dual `SRMAC001` (6.3m, 5.15M edges [3.39M `allOut`, 1.76M Opt 2], 2.66M unique b'', 1.94× dedup) + Pass 0 M = 7 `SRMRO001` (98.0m, 18.59M rollouts, 99.00% re-entry, 0.70% died, 0.31% timeout, mean 7.09 pieces / 2.63 lines, 3,163 rollouts/s).**
- [x] **Step 2.2 — Controlled Stationary γ = 0.975 Comparison on the EXACT same 500k clean core (Pass 0 M = 7 pilot + death autopsy + `!fitsKey` audit; clean Pass 0+1 Double-Q & scale-matched sweeps completed in Phase MAC-2b):**
  - **Pass 0 (M = 7, ZERO NN values in solve, cold start from V = 0, ~3.0m/solve, residual 1.4–1.9e-6, 0-hole `maxVBoard`):**
    1. **`clean_500k_macro_opt1_m7.tb.bin`** (Opt 1, m = 0.0): E[V(0)] = **9.152**, Graph-MC 9.164 ± 0.015 (z = 0.82, 2,176 steps, 99.36% re), **Live Closed-MC** 9.091 ± 0.050 (diff −0.062, z = 1.24), Live `full19` 1,310.5k (med 1,378.3k, 91.0% goal, 87.1% TRT), 2-ply `benchmark_20row` (m = 0.25) **1,381.6k** (med 1,397.5k, 99.0% goal, 88.3% TRT).
    2. **`clean_500k_macro_opt2_m7_m00.tb.bin`** (Opt 2, m = 0.0): E[V(0)] = **9.347**, Graph-MC 9.358 ± 0.013 (z = 0.82, 2,312 steps, 99.66% re), **Live Closed-MC** **9.281 ± 0.047** (diff −0.066, z = 1.39), Live `full19` **1,361.5k** (med **1,400.6k**, 93.5% goal, **89.4% TRT**), 2-ply `benchmark_20row` (m = 0.25) 1,358.7k (98.5% goal, 86.8% TRT — over-penalized by E_TB > E_NN + M = 7 selection noise).
    3. **`clean_500k_macro_opt2_m7_m05.tb.bin`** (Opt 2, m = 0.05): E[V(0)] = **9.156**, Graph-MC 9.359 ± 0.013 (+0.204 above E[V(0)]), **Live Closed-MC** **9.233 ± 0.045** (+0.077 above E[V(0)] — **verified realizable lower bound**), Live `full19` 1,335.0k (med 1,396.1k, 92.0% goal, 89.0% TRT), 2-ply `benchmark_20row` (m = 0.25) **1,388.0k** (med 1,393.8k, **99.5% goal [199/200]**, 88.6% TRT — already beats Soft-NN 500k at matched relative margin E_NN − m ≈ E_TB − 0.11).
    4. Anchor: `clean_500k_soft_g2_clean.tb.bin` (Soft-NN m = 0.45/0.30): E[V(0)] = 8.999, 2-ply m = 0.25 = 1,401.2k (99.5% goal, 89.5% TRT); at matched relative margin m = 0.40 (E_NN − m = E_TB − 0.11) = 1,386.5k (99.0% goal, 88.9% TRT).
  - **Walker Death Autopsy & `!fitsKey` Extrapolation Audit (200 games `full19`, seed = 30,000,000):**
    - **Root cause of Pass 0's 93.5% live survival (`pickBeam3Step` blindfolding bug, later renamed `pickMacroRolloutStep` in `8082af4`):** `nb_macro_rollout.hpp` had carried over the Soft-Boundary `!fitsKey -> 0.0` gate into `pickBeam3Step`, zeroing out NN evaluation whenever a move had ≥ 10 empty cells under the surface (which occurs on **36.8% of moves** via temporary overhangs over deep right wells). Ablation proved **100% of the +70,034-pt / +8.0% standalone survival gain** came from removing `!fitsKey -> 0.0`:
      - Standalone guide NN beam = 3: **1,306.9k (90.5%) → 1,377.0k ± 4.9k (98.5% goal, 0.038 ms/mv)**; fixed full 2-ply matched `benchmark_20row --out-ply=2` identically (**1,375,271 ± 7,877**, 197/200 = 98.5%).
      - Live Closed-MDP Opt 2 (m = 0.0, even on the *old* buggy Pass-0 TB) swapping only the live walker: fixed beam = 3 jumped 1,361.5k (93.5%, 13 deaths) → **1,370.7k (97.0%, 6 deaths: 5 Opt1_AllOut, 1 Opt2_Comp, 0.013 ms/mv)**; fixed beam = 6 hit **1,377.6k (98.0%, 0.024 ms/mv)**; fixed adaptive crisis beam (beam = 3 clean low, full 2-ply on holes > 0 or H ≥ 10..12) hit **1,392.7k (200/200 = 100.0%, 0.050 ms/mv)** at H ≥ 12 and **1,393.8k ± 4.9k (199/200 = 99.5%, med 1,405.5k, 89.1% TRT, 0.062 ms/mv)** at H ≥ 10 — beating Opt 1 by +35k mean / +1.7% TRT and nearly matching the 500k Soft-NN peak (1,401.2k) at ~6× the speed with **zero NN value reads**.
    - **`!fitsKey` extrapolation audit (`audit_nonfits_extrap`, 50 boards/stratum × M = 14 100-line MC across 30 Hz L19, 10 Hz L18, 10 Hz L19):**
      - Even on 1-run covered wells (S1, 10–15 holes, avgH = 11.7–13.1), all three nets exhibit **+1.89 to +3.04 Teq p95(+)** positive overestimation tails (up to +4.73 max), and on 6–8 vertical hole runs (S4) 30 Hz L19 hits **+0.86 bias / +2.70 p95(+) / +5.21 max(+)** (S5 garbage: +1.87 bias / +4.34 p95(+)).
      - **Locked architectural decisions:**
        1. **Soft-Boundary solvers:** **Keep `!fitsKey -> 0.0`** on Soft-NN terminal payouts (reject relaxing the NN gate — would recreate Discovery 2). Apply **A1 only**: remove `&& fitsKey` from `--out-tb2=1` (`solver_20row.hpp`) so temporary `!fitsKey` ply-1 overhangs cleared on ply-2 still re-enter the TB cleanly (100% safe, zero NN values read).
        2. **Guide NN hardening (PPI `!fitsKey` supplement):** Add 50-char raw 200-bit board support + `--n-nonfits` mode to `nb_playout_labeler` / `nb_label_trainer`, label ~6k `!fitsKey` boards across S1–S5 via real 100-line playouts (~10–12m), and cold-distill `pl975_tb2_g2_mixed_nonfits_9m.nn.bin` (~9m) so the rollout walker is directly supervised on covered wells and ≥ 10-hole digouts (never Bellman `SRDIGT02`, which would echo NN leaf tails).
        3. **Closed-MDP Tier B upgrade (`SRMAC002` / `SRMRO002`):** Store exact **25-byte lossless 200-bit `RawBoard25`** for macro-nodes (+24 MB at 2.66M nodes, zero change to core `SRSTV002` / `SRTBV003`), drop `fits1` skips in OUT → TB2 discovery & `chooseClosedMdpCoreAction20`, fix `pickMacroRolloutStep` (no `!fitsKey -> 0.0`, per-piece E[max(0, V)]), and add optional adaptive crisis beam (timed via 1% slice before launching full passes).

### Phase MAC-2b: `!fitsKey` Hardening, Lossless 200-bit `SRMAC002` & Clean 500k Pass 0/1 (MAC-2b)
- [x] **Step 2b.1 — Add 50-char raw 200-bit board support + `--n-nonfits` to `nb_playout_labeler` & `nb_label_trainer`; label 6k `!fitsKey` boards, cold-distill `pl975_tb2_g2_mixed_nonfits_9m.nn.bin`, and re-audit S0–S5 extrapolation + 200-game `full19`:**
  - Labeled 6,000 `!fitsKey` boards (`supp_nonfits_6k.tsv`, M = 10, 13.2m w/ build contention): 1,200 1-run low, 1,200 1-run tall, 1,200 2–3-run, 1,500 4–8-run, 900 garbage (meanRet 6.8216, surv 88.3%, tbBoot 85.0%).
  - Distilled `pl975_tb2_g2_mixed_nonfits_9m.nn.bin` (10.8m total: 31s PPI stage 1 on 52k labels + 45-epoch cold Mixed Clean Distill on 1.0M TB + 58k fringe): valMAE = 0.0332, top-1 = 78.54%, regret = 0.0087, strictly monotonic OOD (9.299 > 9.058 > 7.742 > 0.369 > 0.035), `B_dm` p95(+) improved +0.4105 → **+0.3430** (−16.4%).
  - **`!fitsKey` extrapolation re-audit (OLD `pl975_tb2_g2_mixed_9m` → NEW `pl975_tb2_g2_mixed_nonfits_9m`, 50 boards/stratum × M = 14):**
    - S0 (7–9h, `fitsKey` anchor): Bias +0.45 → **+0.37**, MAE 0.57 → **0.50**, p95(+) +1.75 → **+1.42**.
    - S1 (10–15h, 1 run — covered well): Bias +0.27 → **+0.08**, MAE 0.47 → **0.30**, p95(+) +1.51 → **+0.57** (−62%), max(+) +2.94 → **+1.41**.
    - S2 (10–15h, 2–3 runs): Bias +0.31 → **+0.08**, MAE 0.52 → **0.33**, p95(+) +1.38 → **+0.63** (−54%), max(+) +2.00 → **+1.37**.
    - S3 (10–15h, 4–5 runs): Bias +0.20 → +0.24, MAE 0.40 → 0.40, p95(+) +1.04 → **+0.92**.
    - S4 (10–16h, 6–8 runs — messy): Bias +0.51 → **+0.30**, MAE 0.58 → **0.47**, max(+) +4.36 → **+1.24** (−72%).
    - S5 (16+h or 9+ runs — garbage): Bias +1.50 → **−0.09**, MAE 1.50 → **0.60** (−60%), p95(+) +4.16 → **+0.96** (−77%), E_Real **3.73 → 4.20** (+0.47 Teq stronger digging).
  - **200-game `full19` standalone 2-ply (seed = 30,000,000):** 1,375,271 ± 7,877 (197/200 = 98.5%, 88.2% TRT) → **1,383,098 ± 7,780** (+7,827 pts, med 1,398,520, **198/200 = 99.0% goal**, **88.7% TRT**, 198/198 surv220→230).
- [x] **Step 2b.2 — Implement A1 (`--out-tb2=1` `!fitsKey` ply-1 fix in `solver_20row.hpp`) + Closed-MDP Tier B (`SRMAC002`/`SRMRO002` lossless 25-byte `RawBoard25` macro nodes, fixed `pickMacroRolloutStep` + adaptive crisis beam `--crisis-beam`/`--crisis-min-h`, unit tests, 3-way + fresh verification review SIGN-OFF):**
  - Soft-Boundary keeps `!fitsKey -> 0.0` on NN terminal payouts while allowing `--out-tb2=1` ply-2 TB re-entry through `!fitsKey` ply-1 overhangs (`BoardSurfHoles20::initFromBoard`, `canPly2ReachFitsKey`, `noexcept` `OutTb2Cache20::storeRaw` raw cache).
  - Closed-MDP upgraded to lossless 25-byte `RawBoard25` `SRMAC002` / `SRMRO002`, removed `!fitsKey -> 0.0` blindfolding from `pickMacroRolloutStep` & `discoverBoardMacroEdges`, added optional adaptive crisis beam (`--crisis-beam`, `--crisis-min-h`), open-addressed `RawBoard25` discovery dedup + parallel CSR remap.
  - Full 3-way review (**Logic**, **Perf & Scale**, **Readability**) + Fresh Verification Reviewers (**0 HIGH, 0 MEDIUM — SIGN-OFF**).
- [x] **Step 2b.3 — Time 1% rollout slice (beam = 3 vs. adapt(3/8) vs. adapt(3/full)), rebuild 500k `SRMAC002` + Pass 0 & Pass 1 (M = 14 + exact Double-Q check), and verify stationary Closed-MDP lower bound + 200-game `full19`:**
  - **500k `SRMAC002` discovery (`clean_500k_dual_v2.mac.bin`, 7.1m, 107.9 MB):** 5,087,365 edges (3,357,686 `allOut`, 1,729,679 Opt 2), **2,606,163 unique b''** (1.95× dedup; ~50k fewer macro nodes than `SRMAC001` thanks to A1 `!fitsKey` OUT → TB2).
  - **Paired `pl975_5m_dig500.dig.bin` walker shootout (500 × 4 = 2,000 crisis episodes on `pl975_tb2_g2_mixed_nonfits_9m.nn.bin`):** fixed beam = 3 (8.2467 ± 0.0312, 98.45% recov, 0.10% top, 98.45% 500k core re-entry, 0.096 ms/mv) vs. adapt(3/8, H ≥ 12) (8.2915 ± 0.0304, 98.65% recov, 0.246 ms/mv — saturates full 2-ply 8.2837 at 2.8× speed of adapt(3/full)). Selected fixed beam = 3 for fast Pass 0 + Pass 1 (M = 14).
  - **Two independent M = 7 rollout passes (`clean_500k_dual_v2_pass{0,1}.mro.bin`, 218.9 MB ea, 18.24M rollouts ea, 110.8m / 108.7m, 2,745 / 2,798 rollouts/s):** **re = 99.68% | died = 0.17% (4.1× fewer deaths than pre-fix 0.70%) | timeout = 0.15–0.16% | meanPieces = 6.72**.
  - **Exact Double-Q split-sample audit (Pass 0 frozen M = 7 policy evaluated on independent Pass 1, m = 0.0 true value):**
    - Opt 1 (m = 0.0): E_solve = 9.22573 → E_eval = 9.17786 (selection bias = +0.0479, matches Live Closed-MC 9.1816 to 0.004).
    - Opt 2 (m = 0.0): E_solve = 9.39514 → E_eval = 9.29618 (selection bias = +0.0990).
    - Opt 2 (m = 0.05): E_solve = 9.20734 → **E_eval = 9.30069** (selection bias = −0.0934 — **verified strict lower bound** with higher true policy value than m = 0.0).
  - **Combined M = 14 (Pass 0 + Pass 1) Closed-MDP solves (Converged: YES, 0-hole `maxVBoard`, ZERO NN values in solve):**
    - `clean_500k_v2_opt1_m14.tb.bin` (Opt 1, m = 0.0): E[V(0)] = 9.2148, Live Closed-MC 9.1758 ± 0.0279 (z = 1.40, 99.72% re), Live `full19` (beam = 3, 0.010 ms/mv) 1,369.4k (med 1,383.4k, 98.5% goal, 88.0% TRT).
    - `clean_500k_v2_opt2_m14_m00.tb.bin` (Opt 2, m = 0.0): E[V(0)] = 9.3725, Live Closed-MC **9.2978 ± 0.0256** (diff −0.0747, z = 2.92, 99.79% re — M = 7 → 14 cut winner's-curse gap from −0.1255 to −0.0747), Live `full19` (beam = 3, 0.012 ms/mv) **1,384.1k** (med **1,398.6k**, p90 1,463.2k, 98.5% goal, **89.1% TRT**; Pass 0 M = 7 hit 1,385.7k, 99.5% goal).
    - `clean_500k_v2_opt2_m14_m05.tb.bin` (Opt 2, m = 0.05): E[V(0)] = 9.1886, Live Closed-MC **9.2686 ± 0.0272** (diff +0.0801 — **strict realizable lower bound**), Live `full19` (beam = 3, 0.011 ms/mv) 1,373.3k (med **1,402.0k**, max 1,522.4k, 98.0% goal, 88.4% TRT).
  - **Paired 200-game 2-ply `benchmark_20row` (seed = 30,000,000, ALL paired with `pl975_tb2_g2_mixed_nonfits_9m.nn.bin` — 500k Closed-MDP BEATS 500k Soft-NN):**
    - Anchor `clean_500k_soft_g2_clean.tb.bin` (m = 0.25): 1,392,986 ± 7,685 (med 1,403.3k, p90 1,466.8k, 199/200 = 99.5% goal, 89.4% TRT; earlier old-NN peak 1,401,179).
    - **`clean_500k_v2_opt1_m14.tb.bin` (scale-matched m = 0.10):** **1,402,279 ± 4,022** (**+9.3k vs. paired Soft-NN**, med **1,411.0k**, p90 **1,470.8k**, **200/200 = 100.0% goal**, **89.6% TRT**; m = 0.25: 1,394,908 [99.5%]).
    - **`clean_500k_v2_opt2_m14_m05.tb.bin` (scale-matched m = 0.10):** **1,401,845 ± 4,648** (**+8.9k vs. paired Soft-NN**, med **1,414.2k**, p90 **1,472.8k**, max **1,522.4k**, **200/200 = 100.0% goal**, **89.5% TRT**; m = 0.25: 1,388,482 [99.0%]).
    - `clean_500k_v2_opt2_m14_m00.tb.bin`: m = 0.00 1,390,749 (98.5%, 89.3% TRT), m = 0.05 1,388,636 (99.0%), m = 0.25 1,374,926 (98.5%).
  - **Paired 200-game 3-ply `allOut` (k = 6) ceiling check (seed = 30,000,000, ALL paired with `pl975_tb2_g2_mixed_nonfits_9m.nn.bin`, 600/600 zero deaths, 14.9m):**
    - Anchor `clean_500k_soft_g2_clean.tb.bin` (m = 0.25): 1,408,006 ± 3,547 (med 1,408.6k, p90 1,467.2k, 200/200 = 100.0% goal, 90.1% TRT, 70.89% hit, 14.22% `allOut`, 2.70 ms/mv).
    - **`clean_500k_v2_opt1_m14.tb.bin` (m = 0.10):** **1,411,975 ± 3,347** (+4.0k vs. Soft-NN, med **1,416.8k**, p90 1,470.9k, 200/200, **90.3% TRT**, 72.07% hit, 2.52 ms/mv).
    - **`clean_500k_v2_opt2_m14_m05.tb.bin` (m = 0.10):** **1,417,162 ± 3,388** (**+9.2k vs. Soft-NN**, med **1,419.3k** [+10.7k], p90 **1,475.1k**, **200/200 = 100.0% goal**, **90.7% TRT [+0.6 pp]**, 72.46% hit, 13.49% `allOut`, **2.39 ms/mv** — within 5.7k of 8.77M Soft-NN 3-ply champion 1,422.8k on a 17.5× smaller TB solved with ZERO NN values).
- [x] **Step 2.3 — Decision Gate for Phase MAC-3 (Full-Game FH L = 0 → 229) & Scaling (2M / 4M clean):**
  - Passed decisively: M = 14 Closed-MDP Opt 2 (m = 0.05) beat paired 500k Soft-NN on both 2-ply and 3-ply `allOut`, held a verified strict lower bound, and retrospective written at [docs/plans/completed_2026-12-15_macro_reentry_mdp_retrospective.md](completed_2026-12-15_macro_reentry_mdp_retrospective.md).

### Phase MAC-3 (Completed): NN-Value-Free Full-Game 30 Hz Finite-Horizon (L = 0 → 229) (MAC-3)
- [x] **Step 3.1 — Implement exact backward-induction FH solver reusing `SRMAC002` + `SRMRO002`** (`nb_macro_fh.hpp`, `solve_macro_fh_20row.cpp`, 562 `MacroFh` unit-test assertions, 3-way + fresh verification review SIGN-OFF):
  - Precomputes exact 0-frame Ply-1 + Ply-2 OUT → TB2 compact CSR (`CoreTransitionGraph20`, 33s once in RAM) including `!fitsKey` overhangs and exact out-of-core ply-1/ply-2 terminal clear envelopes.
  - Solves all 230 slices L = 229 → 0 backward in **51–56 seconds** (res = 0.000e+00) via exact 1-pass 201-bucket cell-count DAG DP (handling clipped row-0 +2/+3 locks) + compact `macroValRing` (135 MB) + dynamic exact ring buffer (`ringSlices = maxSpan + 1`) + atomic streaming `SRMFH001` writer (1.62 GB on disk, ~2.3 GB peak RAM).
  - Empirical 500k V_FH vs. V_stat calibration discovered a 2-piece physical mapping for `FhHybridScaleTable` (local Tetris slope 1,200 × (level + 1) above the −0.70 kink anchored at E_NN(0) ≈ 9.30 → kink ≈ 8.60, proportional survival below it), cutting out-of-TB mapping MAE **6.4×** (11.8k → 1.9k at L = 0, 4.1k → 640 at L = 140) and jumping 2-ply FH hybrid by **+25.2k** (1,367.6k → 1,392.8k).
- [x] **Step 3.2 — Solve full-game L = 0 → 229, verify E[V_FH(0, L = 0)] vs. realized 230-line `full19`, and benchmark pure FH & stitched Stationary + FH vs. 1,417.2k winner:**
  - **500k M = 14 exact FH solves (Pass 0 + Pass 1, zero NN values in Bellman):**
    - `clean_500k_v2_fh_opt2_m14_m05.fh.bin` (Opt 2, mTeq = 0.05, 51.0s): E[V_FH(0, 0)] = **1,320,519**, E[V_FH(0, 140)] = 614,635, E[V_FH(0, 220)] = 96,705; Graph-Exact 4k MC = 1,343,971 ± 1,675 (re = 99.13%); Live beam = 3 (zero NN values, 0.018 ms/mv) = **1,391,625 ± 4,120** (**+7.5k** vs. stationary live beam = 3, **200/200 = 100% goal**, dScore(220→230) = +85,655, avgKsEndLines = 232.21).
    - `clean_500k_v2_fh_opt2_m14_m00.fh.bin` (Opt 2, mTeq = 0.00, 56.4s): E[V_FH(0, 0)] = **1,342,736**, Graph-Exact 4k MC = **1,343,735 ± 1,682 (z = 0.59)**; Live beam = 3 = 1,389,690 ± 6,175 (med **1,403,870**, 199/200, dScore(220→230) = +86,681, avgKsEndLines = 232.34).
  - **Paired 3-ply `allOut` (k = 6, 200 games seed = 30,000,000, `pl975_tb2_g2_mixed_nonfits_9m.nn.bin`):**
    - **Pure Full-Game FH (L = 0 → 230, mTeq = 0.05, runtime m = 0.05 / 0.00):** 1,409,843 ± 3,307 (200/200) / **1,412,978 ± 3,349** (198/200) — **+9.1k to +11.2k gain in L = 220 → 230** (dScore(220→230) = +91,262 / +93,360 on mTeq = 0.00, avgKsEndLines = 232.54–232.60 vs. stationary +82,153 / 231.37), offset by **−13.6k in L = 0 → 140** because undiscounted γ = 1.0 prices beam = 3's 0.87% rollout death rate 6× harsher at L = 0 than γ = 0.975.
    - **Stitched 500k Stationary (L < 210, m = 0.10) + 500k Exact FH (L ≥ 210, m = 0.05):**
      - With FH mTeq = 0.05: **1,422,734 ± 3,382** (med 1,426.9k, 199/200, dScore(220→230) = +90,124, avgKsEndLines = 232.52).
      - **With FH mTeq = 0.00 (NEW ALL-TIME CHAMPION on seed 30M):** **1,423,325 ± 3,358** (**+6,163** above 500k Stationary 1,417.2k, **+499** above 8.77M Soft-NN champion 1,422.8k on a 17.5× smaller zero-NN-value TB, med **1,427,620**, p90 **1,478,520**, **200/200 = 100.0% survival**, scoreAt140 = 785,978, dScore(220→230) = +90,430, avgKsEndLines = 232.53, 2.35 ms/mv).
- [x] **Step 3.3 — Write retrospective (`docs/plans/completed_2026-12-15_macro_reentry_mdp_retrospective.md`) & update living docs.**

---

### Phase MAC-4 (Planned — Not Yet Launched): Scaled Closed-MDP (2M–4M Clean Core, adapt(3/8) + hMax = 100, & Optional Two-Regime Endgame) (MAC-4)

**Motivation:** Phase MAC-3 proved that even a 500k zero-NN-value Closed-MDP beats the 8.77M Soft-NN champion when stitching Stationary (L < 210) + Exact FH (L ≥ 210) (**1,423.3k**, 200/200 on seed 30M), while exposing the two exact bottlenecks holding back pure full-game FH and live NN-value-free play:
1. **Walker failure bias** (beam = 3, hMax = 80 had 0.87% failure on visited exits → priced at ~11.5k pts/exit at L = 0). Our `pl975_5m_dig500.dig.bin` probe proved **adapt(3/8, H ≥ 12) + hMax = 100** cuts crisis failures **4.1×** (3.45% → 0.85%) and top-outs **2.5×** (0.25% → 0.10%) at only ~1.3×–1.6× full-pass cost, and selective 3-ply (H ≥ 13 or holes ≥ 3) matches full 3-ply (0.00% top-outs).
2. **Core coverage (500k = 72.96% state hit, ~18 exits/game):** Scaling to a **2M–4M clean core** lifts core hit rate to **85.8%–91%+**, cuts macro exits **~2.5×–3×**, shrinks rollout length (~4.5–5.5 pieces), and simultaneously tightens both the pure NN-value-free executable lower bound and the 3-ply hybrid ceiling.

#### Step 4.0 — Quick Pre-Run Check (Completed, 11.7m on Local Mac)
- [x] **Held-out confirmation (seed = 700,000, 500 untouched games):** Confirmed our existing 500k Stitched Stat(L < 210, m = 0.10) + FH_m00(L ≥ 210, m = 0.05) (`clean_500k_v2_opt2_m14_m05.tb.bin` + `clean_500k_v2_fh_opt2_m14_m00.fh.bin`, 3-ply `allOut` k = 6, `pl975_tb2_g2_mixed_nonfits_9m.nn.bin`, ZERO NN values in either TB solve, 17.5× smaller TB) directly against the 8.77M Soft-NN champion:
  - **500k Stitched Closed-MDP Champion:** **1,424,334 ± 2,235** (**+3,722** vs. 8.77M Soft-NN **1,420,612 ± 2,171**), median **1,431,200** (+3,730 vs. 1,427,470), p90 **1,479,360** (+1,960 vs. 1,477,400), max **1,543,000** (+21,000 vs. 1,522,000), 494/500 = 98.8% goal (500/500 = 100.0% survival through L < 210 and 100.0% maxout ≥ 1M; all 6 top-outs occurred during L = 212..228 killscreen sell-out; survivors mean 1,426,032), 90.7% TRT, scoreAt140 = 787,678, dScore(220→230) = +90,265 (surv +91,055), avgKsEndLines = 232.58, hit = 72.50%, `allOut` = 13.09%, 2.369 ms/mv (701.5s total).

#### Step 4.1 — Engineering Prep Before Scaling to 2M–4M (MAC-4)
- [ ] **Extract 2M (up to 2.5M) top-popularity clean core** directly from the existing 100k-game census (`experimental/das_tablebase/data/l19_30hz/census_g2/chunk_{00,01}.bin`, which holds **2,526,304** pure `visits >= 2` 0-hole boards; verify 0-hole purity and exact min-visits threshold). For Track B (**4M clean**), first collect additional `nb_state_census --mode=collect` chunks (e.g., +100k–200k games) so all 4M clean states have visits ≥ 2.
- [ ] **Optional `build_macro_graph_20row` upgrades (keep `SRMRO002` format compatible):**
  1. Lock rollout CLI flags for fresh passes to **`--beam=3 --crisis-beam=8 --crisis-min-h=12 --h-max=100`** (already implemented and tested in `SRMRO002`, zero format change).
  2. *(Optional, for pure early-game FH)* Add `--crisis-ply3-k=6 --crisis-ply3-min-h=13 --crisis-ply3-min-holes=3` (selective 3-ply only on deep crisis states) and time a 1% slice to verify real full-pass trigger rate (< 2–5% of moves).
  3. *(Optional, cheap variance killer)* Add an **adaptive failure-resampling** mode (`--resample-failed-from=pass0.mro.bin --extra-layers=K`) or run M = 21–28 (3–4 independent M = 7 passes) on a cloud VM so single-sample failure variance at L = 0 drops 2×–4×.
- [ ] **Scale-hardening `solve_macro_fh_20row` for 2M–4M:**
  - At **2M** on 16 GB Mac, `buildCoreTransitionGraph20` + `solveMacroFh20` (~8.5–11 GB peak) fits in RAM, while at **4M** a 64+ GB cloud VM (Hetzner CCX63, 48 vCPU / 192 GB RAM) keeps everything resident with zero disk spill (or add optional temp-file chunk spill in `buildCoreTransitionGraph20` if running 4M locally).
  - Verify `macroValRing` stays within RAM budget (auto-falls back to inline gather above `MACRO_FH_VAL_RING_BUDGET_BYTES`; expose `--macro-val-ring-mb` for 192 GB cloud hosts).
  - *(Optional, for compact stitched downloads)* If downloading only endgame slices L = 190..229 (~1.1 GB at 2M instead of full ~6.47 GB), add `--min-lines` support to `solve_macro_fh_20row` and relax `validateMacroFhHeader` to allow partial slice ranges.
- [ ] **Mandatory 3-reviewer gate (Logic, Perf & Scale, Readability) + unit tests + verification matrix** on all Step 4.1 code changes before launching cloud or local compute.

#### Step 4.2 — Two Compute Track Options (Unmeasured on CCX63 — Time a 1% Slice First per `docs/time_estimation.md` Rules 2 & 5!)
> **Important (`docs/time_estimation.md` Rules 2 & 5):** All CCX63 durations below are **unmeasured rough projections** extrapolated from local 10-thread Mac rates (2,745–2,798 rollouts/s on 500k beam = 3; 51–56s for 500k 230-slice FH). Before committing full passes on CCX63, always run a ~30–60s **1% rollout slice** with the real target `coreIndex` and `--crisis-beam=8 --crisis-min-h=12 --h-max=100` loaded and recompute exact `units × measured_rate`.

- **Track A — 2M Clean Core, adapt(3/8, H ≥ 12), hMax = 100, M = 14 (or M = 21) on Hetzner CCX63 (48 vCPU / 192 GB RAM, ~€1.20/hr):**
  1. `build_macro_graph_20row --mode=discover` (2M dual Opt 1 + Opt 2): projected ~8–10M unique b'' → roughly 5–10m on 48 vCPU (unmeasured on CCX63; verify on 1% slice).
  2. Rollout passes `pass0`, `pass1` (and optional `pass2` for M = 21) with `--beam=3 --crisis-beam=8 --crisis-min-h=12 --h-max=100`: at ~9M unique b'' × 7 = 63M rollouts/pass × 2 passes = 126M rollouts; assuming unmeasured ~8,000–14,000 rollouts/s on 48 vCPU → roughly **2.5–4.5 hr total (~€3–€5.50)** (re-estimate from 1% slice).
  3. Exact Double-Q check (Pass 0 vs. Pass 1) + Stationary M = 14/21 Opt 2 solves (m = 0.0, 0.05) + Full-Game 230-slice Exact FH solves (`solve_macro_fh_20row`, roughly ~2–5m each on 48 vCPU, unmeasured).
  4. Pull solved `.tb.bin` (~88.0 MB) + `.fh.bin` (~6.47 GB full, or ~1.12 GB for L = 190..229 if `--min-lines` is implemented in Step 4.1).
- **Track B — 4M Clean Core (CCX63, 48 vCPU / 192 GB RAM; requires extra census chunks first):**
  - Roughly ~2× Track A (~5–9 hr total unmeasured projection, **~€6–€11**), targeting **90%–92%+** core hit rate, **~1,410k+ pure NN-value-free live executable lower bound**, and **~1,430k+ 3-ply `allOut`** (both pure FH and stitched).

#### Step 4.3 — Evaluation & Decision Gates
- [ ] **Exact Bellman & Double-Q gates:** Stationary Live Closed-MC lower bound (m = 0.05), Graph-Exact FH MC z ≤ 3.5 on mTeq = 0.0, zero-residual 1-pass cell-DAG DP (res = 0.0).
- [ ] **Paired seed = 30,000,000 (200 games) & untouched held-out seed = 700,000 (500 games) comparisons:**
  - Compare **Live NN-value-free** (`--mode=verify`, pure executable lower bound), **Pure Full-Game FH** (L = 0 → 230, testing whether 2M–4M + adapt(3/8) + hMax = 100 eliminates the early-game gap outright), and **Stitched Stat(L < 210) + FH(L ≥ 210)** on 2-ply and 3-ply `allOut`.
- [ ] **Decision gate for Two-Regime FH Endgame Rollouts (L = 224..229):** Inspect `hit220-229`, dScore(220→230), and avgKsEndLines at 2M–4M before investing in line-aware sell-out rollouts (higher core hit rate at 2M–4M may already capture most of the remaining endgame gap; if `allOut` at L = 224..229 still leaves points on the table, run the 6-slice Two-Regime closure below).
- [ ] **Transfer to 10 Hz 18f RT (primary StackRabbit target):** Once 2M–4M 30 Hz confirms the full-game FH recipe, port `SRMAC002`/`SRMRO002`/`SRMFH001` to 10 Hz 18f RT (V_RT, K = 2 DAS buckets), where genuine midgame top-out risk (~5%–15%) gives full-game FH a much steeper risk-reward advantage across the entire L = 130 → 230 band.

---

### Future Work (Deferred): Two-Regime FH Endgame Rollouts (L = 224..229)
- **Why stationary rollouts are suboptimal near killscreen:** Fixed stationary `SRMRO002` re-entry paths are line-count-blind (for example, at L = 228 a stationary walker may burn 2 singles to dig back to the clean core and end the game at L = 230 instead of selling out for a killscreen Tetris), and a clean 0-hole core misses high/messy killscreen sell-out boards. Reusing stationary `SRMRO002` across L = 0 → 229 already captured **+9k–11k** in L = 220 → 230 (pushing avgKsEndLines to 232.60), while leaving residual upside on out-of-core boards in the final ~6 lines.
- **Two-regime closure design (still 100% NN-value-free):**
  1. Reuse the single stationary `SRMRO002` layer across L = 0..223 (0× extra rollout work).
  2. For the short killscreen sell-out window (L = 224..229 = ~6 slices, optionally on a dedicated endgame sell-out core), run short **line-aware terminal rollouts** guided by an `SRNNF001` policy that terminate at L ≥ 230 (or core hit / top-out) and score only exact realized NES points (zero NN values in the Bellman equation). Because average remaining horizon at L = 224..229 is only 3.5 lines (~3–5 pieces/rollout vs. ~6.7 pieces stationary), 6 slices cost ~2.5–3× of a single stationary pass (~4.5–5h on local Mac, ~1.5h unmeasured projection on CCX43/CCX63).
