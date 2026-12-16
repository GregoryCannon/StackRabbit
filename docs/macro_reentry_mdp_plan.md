# Plan: Policy-Closed MDP via Rollout-to-TB-Reentry Macro-Transitions (`MAC-`)

**Audience:** Engineering agents implementing and verifying the Policy-Closed MDP prototype.
**Goal:** Eliminate neural-network **value** reads from the Bellman equation completely by closing out-of-TB exits with pre-recorded, executable `R3_beam3` (`NoSnap`) rollout macro-transitions back into a compact clean core tablebase — producing a **100% NN-value-free, realizable lower bound** for both stationary `γ = 0.975` and exact undiscounted full-game Finite-Horizon (`L = 0 → 229`) 30 Hz Level 19 Next-Box play.

Companion references:
- [docs/tetris_20row_tablebase_plan.md](tetris_20row_tablebase_plan.md) (Section 0 non-negotiable invariants)
- [docs/tetris_20row_30hz_retrospective.md](tetris_20row_30hz_retrospective.md) (EZ-6 30 Hz `g2` champion: 1,420.6k, 500/500, 90.9% TRT)
- [docs/time_estimation.md](time_estimation.md) (same-host Mac 10T rates & scoreboard)
- [AGENTS.md](../AGENTS.md)

---

## 1. Locked Design Decisions

### Why Start on the 500k Clean Hyper-Hypercore (Validated by Baseline Valuation Audit)
Empirical census (`census_100k_eps002_report.txt`), exact full-TB frontier probe (`probe_clean_macro_frontier`), and 1,500-exit baseline valuation audit (`probe_macro_vs_ppi_vs_nn`) on 30 Hz Level 19 `g2`:
- **Clean 500k core** (`holes == 0`, top 500,000 census boards, 99.9% open right well, `visits ≥ 15` in 100k games): **73.1%** pure `ε = 0` state hit, **87.6%** ply-1+2 (`!allOut`) coverage, **3.36M** exact raw `Opt 1` `allOut` tuples, **2.05M** exact deduplicated post-2-piece `b''` macro-nodes (`1.64×` dedup; `Opt 2` adds ~25–35% competitive exits into the same shared `b''` table).
- **Baseline valuation audit vs. `M = 28` stratified PPI oracle (`probe_macro_vs_ppi_vs_nn`):**
  - **`NoSnap` (`R3_beam3` natural core-hit termination) beat forced `Snap` on Bias and MAE across all 3 suites:** on 500k clean exits (`99.0%` re-entry, `0.71%` died, `0.25%` tout, `meanTau = 6.84`), **`NoSnap` Bias = −0.086 Teq** (`−0.94%` of `9.12` — actually smaller than raw `V_NN`'s `−0.097` before solver margins!), `MAE = 0.186` at `M = 21` (`Pure_MC_SE = 0.174`), saturating right at **`M = 14–21`** (`M = 70` only moves `MAE` `0.186 → 0.176`).
  - On 3.0M real-game `allOut` exits (`98.0%` re-entry), `NoSnap` Bias = `−0.143 Teq` (`M = 21`, `p95 = +0.268` vs. raw `V_NN`'s `+0.281`; on holed exits `Macro M = 70` cut `p95` from `V_NN`'s `+0.503` down to `+0.349`).
- **Build budget (16 GB Mac, 10T):** ~3–4m frontier discovery (`Opt 1 + Opt 2` dual-flag) + **~60–70m** per `M = 7` (`1 × 7` stratified) `R3_beam3` (`NoSnap`) rollout pass (`H_max = 80`), ~220 MB on disk per `M = 7` pass.
- Scaling later to **1.0M–4.0M clean** (with adaptive `M` or CCX43) uses the exact same binary formats and solver code.

### Exact Closed-MDP Bellman Operator (Dual `Opt 1` + `Opt 2` via One Shared Graph)
For every core board `b ∈ S` and piece pair `(p, n)`:
1. **Ply-1 in-core moves:** `b --(p)--> b1 ∈ S` priced directly via exact `V(b1, n)`.
2. **Ply-2 `OUT → TB2` moves:** `b --(p)--> b1 ∉ S --(n)--> b2 ∈ S` priced directly via exact `E_{n2|n}[V(b2, n2)]`.
3. **Macro-transition edges (shared `SRMAC001` topology tagged with `flags = isAllOut`):**
   - **`isAllOut = 1` (`Opt 1`):** Emitted whenever `(b, p, n)` has zero ply-1 and zero ply-2 hits in `S` (1 canonical post-2-piece exit `(lc1, lc2, macroId)` proposed once at graph-build time by beam-3 2-ply NN; zero NN values stored or queried at solve time).
   - **`isAllOut = 0` (`Opt 2` competitive exit):** Emitted when `(b, p, n)` *does* have an in-core hit, **and** the guide NN's top-1 move is a double-miss (`b1 ∉ S` and `b2 ∉ S`) whose 2-ply NN Q-value beats the best in-core ply-1/2 move (`Q_NN_out > Q_core`). Both edge types deduplicate into one shared `b''` table (`macroKeys[]`), so expensive `SRMRO001` rollouts are built **once** and reused by both `--macro-allout-only=1` (`Opt 1`) and `--macro-allout-only=0` (`Opt 2`, ~2 min per 500k solve!).
   - Evaluate macro-node `macroId` across all loaded additive `M = 7` passes $k \in \{0..K-1\}$ with exact 1st-order Markov NES piece weighting $P(n_2 \mid n)$ and optional `--macro-margin` (default `0.0` for `Opt 1`; sweep `0.0 / 0.05 / 0.10` on `Opt 2`):
     - **Stationary (`PerLine` / `PerPiece`):**
       $$V_{\text{macro}}(b'', n) = \max\!\left(0,\;\sum_{n_2=0}^{6} P(n_2 \mid n) \cdot \frac{1}{K} \sum_{k=0}^{K-1} \left( R^{\text{disc}}_{n_2, k} + \text{stepDisc}(dL, dP) \cdot V_{\text{TB}}\!\left(\text{id}_{n_2, k},\, c^{\text{re}}_{n_2, k}\right) \right) - m_{\text{macro}}\right)$$
       where `stepDisc(dL, dP) = PER_LINE_STEP_TIEBREAK^dP * gamma^dL` for `PerLine` (exact!) and `gamma^dP` for `PerPiece`, and `id == MACRO_DEAD_ID` contributes `0.0` continuation.
     - **Undiscounted Finite-Horizon (`L = 229 → 0`):**
       - If `L + dL < terminalLines`: `rawNormReward60 * 20 * (levelAfter(L + dL) + 1) + V_FH(id, c_re, L + dL)`.
       - If `L + dL >= terminalLines` (rollout crosses killscreen): terminal continuation `0.0`, reward scaled conservatively by `max(0, terminalLines - L) / dL` (verified against live runtime).
   - **Exact winner's-curse measurement (Split-Sample / Double-Q):** Under `Opt 1`, `m = 0` has zero winner's curse (each `allOut` tuple has 1 edge, never competing in `max`). Under `Opt 2`, solving on Passes `0+1` (`M = 14`), freezing the greedy policy $\pi^*$, and evaluating $\pi^*$ with **no `max`** on independent Pass `2` (`M = 7`) measures exact selection bias (`E_solve − E_eval`) to 3 decimal places.

### Binary Formats (Additive, Zero-Copy, Reusable Across Stationary & FH)
1. **`SRMAC001` (Macro-Graph Topology — `*.mac.bin`, ~100–125 MB at 500k clean):**
   - Fixed header (`magic = "SRMAC001"`, `level`, `inputSpeed`, `rngMode`, `numCoreBoards`, `numEdges`, `numAllOutEdges`, `numMacroNodes`, `coreStateHash64`, `guideNnHash64`).
   - `uint32_t rowPtr[numCoreBoards + 1]` (CSR offsets into `edges`, 2 MB at 500k).
   - `MacroEdge edges[numEdges]` (8 B each: `uint32_t macroId`, `uint8_t pn` [0..48], `uint8_t lc1`, `uint8_t lc2`, `uint8_t flags` [bit 0 = `isAllOut`]).
   - `BoardKey macroKeys[numMacroNodes]` (16 B each).
2. **`SRMRO001` (Additive `M = 7` Rollout Layer — `*.pass{k}.mro.bin`, ~172–220 MB at 500k clean):**
   - Fixed header (`magic = "SRMRO001"`, `graphHash64`, `numMacroNodes`, `gamma`, `discountMode`, `hMax`, `beamWidth`, `forceSnap`, `passSeed`, `reenteredCount`, `diedCount`, `timeoutCount`).
   - `MacroEndpoint12 endpoints[numMacroNodes * 7]` (12 B each, indexed `[macroId * 7 + n2]`):
     - `uint32_t reentryBoardId` (`0..numCoreBoards-1`, or `0xFFFFFFFF` for died/timeout)
     - `float statDiscReward` (exact discounted intermediate reward for header `gamma`/`discountMode`)
     - `uint16_t rawNormReward60` (exact undiscounted intermediate reward in `1/60` Teq = NES base points / 20)
     - `uint16_t metaPacked` (bits `0..2`: `reentryCurPiece` [0..6]; bits `3..8`: `dLines` [0..63]; bits `9..15`: `dPieces` [0..127])
   - Multiple `SRMRO001` passes (`pass0`, `pass1`, `pass2`) load additively for `M = 7 → 14 → 21` and enable unbiased split-sample (Double-Q) evaluation (`solve` on `pass0+1`, evaluate fixed policy on independent `pass2`).

### Shared Executable Rollout Policy (`R3_beam3` `NoSnap`)
- Identical C++ function in `nb_macro_graph.hpp` used by **both** `build_macro_graph_20row` and runtime evaluation:
  1. Rank all legal placements of `curP` by 1-ply NN (`evalNnPiece`), keep top `beamWidth = 3`, and expand those 3 to full 2-ply with `nextP` (checking core values when ply-2 lands in `core` if guide TB is provided, else NN).
  2. Apply the chosen move of `curP`; if the resulting board lands in `core`, **terminate the rollout immediately** and record `(reentryBoardId, reentryCurPiece = nextP, dLines, dPieces, statDiscReward, rawNormReward60)`.
  3. Repeat up to `H_max = 80` pieces (`MACRO_DEAD_ID` on top-out or timeout).

### Non-Negotiable Constraints
- Zero edits to `src/`, `experimental/four_row_tablebase/`, or pre-existing dirty `docs/playout_policy_iteration_plan.md`.
- `--macro-graph` and `--boundary-nn` are **strictly mutually exclusive** in `solve_20row` (physically preventing NN values from leaking into a Closed-MDP solve).
- All rollout builders support atomic saves and graceful `SIGINT`/`SIGTERM` partial-progress persistence (never discard completed compute).
- Mandatory 3-reviewer gate (Logic, Perf & Scale, Readability) + unit tests + full verification matrix before launching compute.

---

## 2. Phased Implementation & Experiment Roadmap

### Phase MAC-1: Core Library, Graph Builder, Stationary Closed-MDP Solver & Unit Tests (`MAC-1:`)
- [x] **Step 1.1 — Extract canonical 500k clean core (`clean_500k.states.bin`) + run 500k Soft-NN baseline:**
  - Extracted top 500,000 `holes == 0` boards from our 100k census (`clean_500k.states.bin`, 7.6 MB). Hard `V_out = 0` solve skipped per user preference.
  - Solved Section-0-compliant `clean_500k_soft_g2_clean.tb.bin` in 2.0m (`pl975_tb2_g2_mixed_9m.nn.bin`, `E_bound = 9.291`, `--boundary-margin=0.45 --boundary-margin-clean=0.30 --out-tb2=1`): **E[V(0)] = 8.99879**, maxV = 9.2553 (`H = 11`, `holes = 0`), residual = 1.37e-6, **Soft-MC z = 0.95, steps = 31.6** (`tb2 = 2.43/g`).
  - 200-game `full19` val (`seed = 30,000,000`, paired with `pl975_tb2_g2_mixed_9m.nn.bin`):
    - 2-ply `m = 0.15`: 1,304,088 ± 8,565 (98.5% goal, 82.8% TRT, 27.2% hit, 39.2% `allOut` — NN outbids TB by +0.14)
    - **2-ply `m = 0.25` (peak):** **1,401,179 ± 4,499** (med 1,405,200, **99.5% goal [199/200]**, **89.5% TRT**, 71.6% hit, 14.4% `allOut`, 0.35 ms/mv)
    - 2-ply `m = 0.30`: 1,388,510 ± 7,161 (med 1,406,000, 98.5% goal, 89.3% TRT, 74.4% hit, 13.2% `allOut`)
    - 2-ply `m = 0.35`: 1,379,708 ± 8,550 (med 1,401,040, 98.0% goal, 88.8% TRT, 76.1% hit, 12.3% `allOut`)
    - 2-ply `m = 0.40`: 1,386,454 ± 7,598 (med 1,401,860, 99.0% goal, 88.9% TRT, 77.7% hit, 11.1% `allOut`)
    - 3-ply `allOut` `m = 0.20`: 1,392,276 ± 5,295 (med 1,399,090, 99.5% goal, 89.2% TRT, 58.2% hit, 20.4% `allOut`)
- [x] **Step 1.2 — Implement `nb_macro_graph.hpp`, `nb_macro_rollout.hpp` & `build_macro_graph_20row.cpp`:**
  - Separated strictly NN-free `nb_macro_graph.hpp` (`SRMAC001` + `SRMRO001` atomic I/O via `writeFileAtomically`, strict header/hash/endpoint validation, `guideNnHash64`, `MacroDiscountPowers`, active-node `computeMacroEndpointMeans`) from NN-guided `nb_macro_rollout.hpp` (shared `pickBeam3Step`/`runBeam3Rollout` with per-thread `MacroNnCache`, deterministic `1T == MT` dual `Opt 1 + Opt 2` discovery).
  - Implemented `build_macro_graph_20row.cpp` (`--mode=discover|rollout|verify`) with per-mode CLI allowlists, time-based `--checkpoint-secs` resumable `.partial` persistence, and `SIGINT`/`SIGTERM` safety.
- [x] **Step 1.3 — Wire Closed-MDP mode into `solve_20row.cpp` / `solver_20row.hpp` & add live Closed-MDP verifier:**
  - Added `--macro-graph=PATH --macro-rollouts=P0[,P1,...] --macro-allout-only=0|1 --macro-margin=F --eval-macro-rollouts=P[,...]` to `solve_20row` (strictly mutually exclusive with `--boundary-nn` / `--boundary-*`; auto-enables `--out-tb2=1`; active-node inner & Double-Q sweeps; on-the-fly Graph-Exact MC verifier `evaluateMacroGraphMC20`).
  - Shared `chooseClosedMdpCoreAction20` between `evaluateMacroGraphMC20` and `build_macro_graph_20row --mode=verify` (live stationary Closed-MDP MC + paired `full19` gameplay).
- [x] **Step 1.4 — Unit tests, verification matrix & 3-reviewer sign-off:**
  - Added comprehensive tiny-core tests in `das_tb_test.cpp` (595 assertions: `SRMAC001`/`SRMRO001` round-trip & corruption/partial rejection, analytical `runBeam3Rollout`, `1T == 4T`, `RAM == Disk`, warm-start == cold-start, `PerLine` & `PerPiece`, Opt 1 & Opt 2 monotonicity, exact Double-Q identities, Graph-Exact MC parity, mutual-exclusion & cross-layer consistency guards).
  - Verification matrix passed: `clang-format --dry-run --Werror` clean, `-Wall -Wextra -Werror` & `-DNDEBUG` clean, `das_tb_test` 63/63 (11,902,810 assertions), `cpp_test_unit` 85/85, `precompute_static_lint` 0 warnings, `git diff --stat -- src/` empty.
  - Independent 3-way review (**Logic**, **Perf & Scale**, **Readability**) completed; all HIGH & MEDIUM findings fixed; **Fresh Verification Reviewer SIGN-OFF (0 HIGH, 0 MEDIUM)**.

### Phase MAC-2: 500k Clean Hyper-Hypercore Closed-MDP Proof-of-Concept (`MAC-2:`)
- [ ] **Step 2.1 — Build 500k clean `SRMAC001` (~3m) + Pass 0 `M = 7` `SRMRO001` (~52m) + Pass 1 `M = 14` (~52m, optional / split-sample verification).**
- [ ] **Step 2.2 — Controlled Stationary γ = 0.975 Comparison on the EXACT same 500k clean core:**
  1. **`clean_500k_macro_opt1`** (`--macro-allout-only=1 --macro-margin=0.0`, `M = 7 / 14 / 21` — zero NN values, zero winner's curse)
  2. **`clean_500k_macro_opt2`** (`--macro-allout-only=0`, sweep `--macro-margin=0.0 / 0.05 / 0.10`, Double-Q split-sample verified — zero NN values!)
  3. `clean_500k_soft_g2_clean.tb.bin` (Soft-Boundary `pl975_tb2_g2_mixed_9m` NN at `m = 0.45 / clean = 0.30`, E[V(0)] = 8.999, 2-ply `m = 0.25` = 1,401.2k — traditional NN-boundary anchor on same 500k core)
  - Verify: (a) E[V_closed(0)] vs. realized unbootstrapped 200L EMPTY return (and Double-Q split-sample E_eval on independent Pass 2), (b) paired `full19` (`seed = 30,000,000` validation) score, survival %, and TRT % vs. Soft-NN 500k baseline and full 8.77M `g2` champion.
- [ ] **Step 2.3 — Decision Gate for Phase MAC-3 (Full-Game FH `L = 0 → 229`) & Scaling (1M / 2M clean):**
  - If `clean_500k_macro` valuations are well-calibrated (`|E[V_closed(0)] − realized| < 0.10`, healthy `full19` survival & TRT, clean lower-bound proof), proceed immediately to **Phase MAC-3** (NN-value-free full-game `L = 0 → 229` FH backward induction on the exact same 500k macro-graph, ~15m!) and/or scale to **1.0M–2.0M clean**.

### Phase MAC-3 (Gated): NN-Value-Free Full-Game 30 Hz Finite-Horizon (`L = 0 → 229`) (`MAC-3:`)
- [ ] **Step 3.1 — Implement exact backward-induction FH solver reusing `SRMAC001` + `SRMRO001`** (`L = 229 → 0`, undiscounted exact NES points, 5-slice sliding RAM window = 70 MB at 500k).
- [ ] **Step 3.2 — Solve full-game `L = 0 → 229` (~15m at 500k), verify `E[V_FH(0, L=0)]` vs. realized 230-line `full19` mean score!**
- [ ] **Step 3.3 — Write retrospective (`docs/macro_reentry_mdp_retrospective.md`) & update living docs.**
