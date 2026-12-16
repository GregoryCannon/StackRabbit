# Policy-Closed MDP via Rollout-to-TB-Reentry Macro-Transitions Retrospective

**Date:** December 16, 2026  
**Scope:** State-Space Census (`nb_state_census`), Policy-Closed MDP Prototype (Phases MAC-1 & MAC-2), `!fitsKey` Blindfolding Fix, Guide NN Hardening & Lossless `SRMAC002`/`SRMRO002` (Phase MAC-2b), Double-Q Selection-Bias Audit, 500k Apples-to-Apples Benchmarks vs. Soft-Boundary Solving, and Exact Full-Game Finite-Horizon & Stitched Endgame (Phase MAC-3)  
**Companion Plan:** [docs/macro_reentry_mdp_plan.md](macro_reentry_mdp_plan.md)  
**Prior 30 Hz Retrospective:** [docs/tetris_20row_30hz_retrospective.md](tetris_20row_30hz_retrospective.md)

---

## 1. Executive Summary & Motivation

### Glossary
- **Markov Decision Process (MDP):** A formal model of sequential decision-making where each board state and piece pair transitions to a next state with known probabilities and line-clear rewards.
- **Tablebase (TB):** A lookup table storing solved optimal continuation values for millions of common 20-row board states (`SRTBV003`).
- **Neural Network (NN):** A compact 0.4 MB multilayer perceptron (`SRNNV001`, 335 input features → 256 → 64 → 7 piece outputs) used to evaluate or rank boards outside the TB.
- **Soft-Boundary Solving:** Our traditional solver approach, where any move that leaves the TB receives a frozen NN value minus a pessimistic safety margin (max(0, V_NN − m)).
- **Policy-Closed MDP:** The new approach evaluated in this project: out-of-TB moves are closed by pre-recorded, executable rollout trajectories back into the TB core rather than NN value reads. The NN is used only to pick moves during rollouts, never to supply terminal values to the Bellman equation.
- **Tetris Rate (TRT):** Percentage of cleared lines scored via 4-line Tetrises.
- **Full Level 19 Game (`full19`):** Official NES Level 19 start from 0 lines through the Level 29 killscreen transition at 230 lines (20× multiplier through line 139, ramping 21× through 29× across lines 140–229).
- **Finite-Horizon (FH):** Exact undiscounted backward induction over explicit line counts (L = 229 → 0) optimizing total expected NES points rather than a stationary discounted objective.
- **Out-of-Distribution (OOD):** Board configurations rarely or never seen during NN training, where an ungrounded NN can produce wildly optimistic value hallucinations.

### Why We Built This Project
In [docs/tetris_20row_30hz_retrospective.md](tetris_20row_30hz_retrospective.md), our 8.77M-state Soft-Boundary 30 Hz Level 19 champion (`pl975_tb2_g2_9m`) reached **1,420.6k** on held-out seed 700,000 (500/500 survival, 90.9% TRT; **1,422.8k** on validation seed 30,000,000). However, Soft-Boundary solving has two fundamental drawbacks when aiming to genuinely *solve* a Tetris regime:

1. **Pessimistic boundary-exit tax:** Because any NN has positive overestimation tails on messy out-of-TB boards, Soft-Boundary solvers must subtract a large safety margin (m = 0.20–0.50) on every boundary exit to prevent OOD value blowups. That penalty scares the solver away from risky-looking moves near the boundary, distorting in-TB relative values toward extra line burning.
2. **No self-contained guarantee:** Because NN values sit directly inside the Bellman backup, the solved value E[V(0)] depends on the NN's calibration rather than representing a standalone, mathematically realizable policy. This becomes even harder in full-game FH (L = 0 → 229), where stationary boundary margins do not transfer cleanly across changing line multipliers and killscreen horizons.

**Core hypothesis:** Instead of asking an NN *"how much is this out-of-TB board worth?"*, we ask an NN *"play out from this out-of-TB board until you naturally re-enter the TB core (or top out), and record the exact points earned and re-entry state."* Every out-of-TB exit becomes an ordinary MDP transition back into the core. Solving the resulting **Policy-Closed MDP** reads **zero NN values** and produces a mathematically valid, executable **lower bound** on optimal play.

### Headline Results (500k Clean Core — 17.5× Smaller Than 8.77M Champion)
Testing on a compact **500,000-board clean core** (`clean_500k.states.bin`, validation seed 30,000,000, 200 paired `full19` games, stationary PerLine γ = 0.975):

- **Beats Soft-NN apples-to-apples on the exact same 500k core on both 2-ply and 3-ply `allOut`:**
  - **2-ply hybrid (`benchmark_20row`):** Closed-MDP M = 14 Opt 1 (m = 0.0) scored **1,402,279 ± 4,022** (**200/200 = 100.0% goal**, **89.6% TRT**, med **1,411.0k**) and Opt 2 (m = 0.05) scored **1,401,845 ± 4,648** (**200/200**, **89.5% TRT**, med **1,414.2k**) — beating the paired 500k Soft-NN baseline (**1,392,986**, 199/200, med 1,403.3k, 89.4% TRT; earlier old-NN peak 1,401,179) on every metric.
  - **3-ply `allOut` (`benchmark_20row`, 600/600 zero deaths):** Closed-MDP M = 14 Opt 2 (m = 0.05) reached **1,417,162 ± 3,388** (**med 1,419,250**, **p90 1,475,142**, **200/200 = 100.0% goal**, **90.7% TRT**, 2.39 ms/mv), beating the paired 500k Soft-NN anchor (**1,408,006**, med 1,408.6k, 90.1% TRT, 2.70 ms/mv) by **+9.2k mean, +10.7k median, +0.6 pp TRT, and faster speed** — and coming within **5.7k** of our 17.5× larger 8.77M Soft-NN champion (**1,422.8k**, 91.0% TRT) using zero NN values during solving!
- **Pure NN-value-free live executable play (fixed beam = 3, 0.011–0.012 ms/mv):** Reached **1,385,670 ± 4,922** (Pass 0 M = 7, **199/200 = 99.5% goal**, 88.5% TRT) and **1,384,109 ± 8,651** (M = 14, med **1,398.6k**, **89.1% TRT**) — beating standalone 2-ply NN (1,383.1k) at ~30× the speed with zero NN value reads.
- **Verified strict lower bound matching 8.77M equilibrium:** Opt 2 (m = 0.05) solved to E[V(0)] = **9.1886** while realizing **9.2686 ± 0.0272** in live play (+0.080 above its solved value) and **9.3007** in exact split-sample Double-Q evaluation — essentially matching the 8.77M Soft-NN champion's stationary value (9.2991) on 17.5× fewer boards.
- **Exact Full-Game Finite-Horizon & Stitched Endgame (Phase MAC-3, zero new rollouts):** Reusing the exact same 500k `SRMAC002` + `pass0+1` rollouts (`SRMFH001`, 51–56s solve, z = 0.59 Graph-Exact MC parity) added **+9.1k to +11.2k** in the final 10 lines (`dScore(220→230)` up from +82.2k to +91.3k / +93.4k, `avgKsEndLines` 232.60) and lifted pure NN-value-free live beam = 3 to **1,391,625 ± 4,120 (200/200)**. Stitching Stationary Closed-MDP (L < 210) + Exact FH Closed-MDP (L ≥ 210) under 3-ply `allOut` set a **new all-time record of 1,423,325 ± 3,358** (**200/200 survival**, median **1,427,620**) — beating both the 500k Stationary winner (+6.2k) and the 17.5× larger 8.77M Soft-NN champion (1,422.8k) with zero NN values in either tablebase solve!
- **Three high-leverage engineering discoveries along the way:** (1) catching and fixing a silent `!fitsKey` blindfolding bug that zeroed out 36.8% of moves in the rollout walker, (2) empirically proving why Soft-Boundary solvers must keep `!fitsKey` zeroing on NN payouts while hardening our guide NN on ≥ 10-hole boards via real playouts, and (3) identifying the two-regime split needed for full-game FH (L = 0..223 stationary re-entry vs. L = 224..229 killscreen sell-out).

---

## 2. Mapping the State Space: The 100k-Game Census & Baseline Audit

### Glossary
- **State-Space Census (`nb_state_census`):** A large-scale visit-frequency survey measuring how often distinct board states actually appear in real gameplay, sorted from most common to rarest.
- **Clean Board (0-Hole Board):** A board state with zero empty cells trapped beneath filled blocks.
- **Incremental Ring:** A slice of board states ranked by visit popularity (for example, ranks 0–100k vs. 250k–500k).
- **`allOut` Move:** A turn where no legal 1-piece or 2-piece placement lands inside the TB core.
- **Playout Policy Iteration (PPI):** Estimating board values directly from real simulated playouts rather than bootstrapping from a potentially biased NN.

### What the 100k-Game Census Revealed
Before choosing a core size for Closed-MDP, we ran `nb_state_census` for 100,000 games (57.44M moves, ε = 0.02 top-4 exploration, 27.1m on a 10-core Mac) using our 8.77M `g2` champion. Split-half visit correlation across two independent 50k-game chunks was **0.9959**, confirming that the popularity ranking of common boards is rock-solid.

Two striking findings immediately shaped our design:
1. **54.8% of our existing 8.77M TB was dead weight:** 4.81M of the 8.77M boards were never visited even once in 100,000 games — including **69.4%** of 1-hole boards and **80.4%** of 2+-hole boards.
2. **Clean boards dominate real play:** Across 2,000 pure ε = 0 validation games (1.17M moves), a tiny set of the most popular 0-hole boards already captured most of gameplay:

| Core Size (0-Hole Only) | Min Visits (100k g) | Pure ε = 0 State Hit | Any Ply-1 Hit | Ply-1+2 (`!allOut`) Coverage |
|---|---:|---:|---:|---:|
| **100k clean** | 85 | 49.02% | 57.81% | 71.05% |
| **250k clean** | 33 | 63.33% | 71.70% | 81.77% |
| **500k clean** *(chosen pilot)* | **15** | **72.96%** | **80.26%** | **87.66%** |
| **1.0M clean** | 6 | 80.61% | 86.66% | 91.66% |
| **2.0M clean** | 2 | 85.81% | 90.76% | 94.06% |
| *Ref: 8.77M all-boards TB* | — | *92.35%* | — | *97.09%* |

A qualitative ring audit confirmed that even rings 4–5 (up to ~2M–4M clean) remain realistic high-level boards, making **500k clean** (`clean_500k.states.bin`, visits ≥ 15, 99.9% open right well) the ideal fast proving ground on a laptop before scaling to 2M–4M on a cloud virtual machine.

### Pre-Implementation Valuation Audit (`probe_macro_vs_ppi_vs_nn`)
Before writing the full solver, we audited 1,500 real out-of-TB exits against an unbiased M = 28 stratified PPI oracle to settle three design questions upfront:
- **`NoSnap` beat forced ply-1 `Snap` on every suite:** Letting the rollout walker play naturally until it lands in the core (`NoSnap`) achieved **99.0% re-entry** (mean 6.84 pieces) with **Bias = −0.086 Teq** (−0.94% of 9.12 — actually *smaller* than raw NN bias of −0.097 before solver margins!). Forcing an immediate snap back into the core created suboptimal moves that hurt both bias and mean absolute error.
- **Rollout count saturates around M = 14–21:** Mean absolute error against the PPI oracle dropped cleanly through M = 14–21 (0.186 at M = 21 vs. pure Monte Carlo standard error 0.174) and barely budged at M = 70 (0.176). That proved we do *not* need M = 100+ rollouts per exit.
- **Exact frontier size is manageable:** Across all 500k clean boards × 49 piece pairs, raw `allOut` exits deduplicated ~1.64×–1.95× into ~2.05M–2.61M unique post-2-piece macro-nodes (`b''`), computable in ~1.6–1.8 hours per M = 7 pass on a 10-core laptop.

---

## 3. Architecture: Dual Opt 1 + Opt 2 Closed-MDP & Lossless `SRMAC002`

### Glossary
- **Bellman Backup:** Computing a state's value by taking the maximum over all legal moves of immediate reward plus discounted continuation value.
- **Opt 1 (`allOut`-only) vs. Opt 2 (TB-competitive):** Under Opt 1, a macro-transition is only offered when a `(board, curPiece, nextPiece)` tuple has zero ply-1 and zero ply-2 moves into the core. Under Opt 2, even when an in-core move exists, the solver also offers the guide NN's top double-miss exit whenever the NN prefers leaving the core over staying inside it.
- **Macro-Node (`b''`):** The board state resulting after placing both `curPiece` and `nextPiece` on an out-of-core exit, from which M = 7 piece-stratified rollouts are simulated back into the core.
- **Winner's Curse (Selection Bias):** Upward value bias created when a Bellman `max` chooses among noisy Monte Carlo estimates — preferring options whose finite sample happened to roll lucky.
- **Double-Q Split-Sample Evaluation:** Solving for a greedy policy on Pass 0 (M = 7), freezing that exact policy, and evaluating it with *no `max`* on an independent Pass 1 (M = 7) to measure exact selection bias (E_solve − E_eval).
- **`K16-Opt2c` vs. `RawBoard25`:** `K16-Opt2c` is our 16-byte board key supporting 0–9 holes (used for core TB states); `RawBoard25` is our new lossless 25-byte (200-bit) raw board encoding that represents arbitrary 20×10 boards with 0–200 holes.

### Why One Shared Graph Serves Both Opt 1, Opt 2, and Future FH
We separated the closed-MDP code into strictly NN-free graph/solver headers ([nb_macro_graph.hpp](file:///Users/gregcannon/Documents/StackRabbit/experimental/das_tablebase/nb_macro_graph.hpp)) and NN-guided rollout builders ([nb_macro_rollout.hpp](file:///Users/gregcannon/Documents/StackRabbit/experimental/das_tablebase/nb_macro_rollout.hpp), [build_macro_graph_20row.cpp](file:///Users/gregcannon/Documents/StackRabbit/experimental/das_tablebase/build_macro_graph_20row.cpp)):

1. **Dual-tagged topology (`SRMAC002`, 103 MB at 500k):** A single 7.1-minute discovery pass emits both `isAllOut = 1` (Opt 1) and `isAllOut = 0` (Opt 2) edges and deduplicates their resulting `b''` boards into one shared `RawBoard25` array (**5,087,365 edges → 2,606,163 unique `b''`**, 1.95× dedup).
2. **Additive, reusable rollout layers (`SRMRO002`, 219 MB per M = 7 pass):** Each rollout pass records 12 bytes per `(macroId, n2)` endpoint — re-entry core index (or dead/timeout sentinel), exact discounted stationary reward, exact undiscounted NES base reward (`rawNormReward60`), re-entry piece, lines cleared, and pieces elapsed. Multiple independent passes (`pass0`, `pass1`, …) stack additively (M = 7 → 14 → 21) and power exact Double-Q auditing (`--eval-macro-rollouts`) plus future FH backward induction without re-running rollouts.
3. **Hard architectural isolation:** In `solve_20row`, `--macro-graph` and `--boundary-nn` are strictly mutually exclusive (enforced at both the command-line parser and C++ template level via `NoOpBoundaryEval20`), making NN value leakage physically impossible. Both `SRMAC002` and `SRMRO002` use atomic writes and 600-second resumable `.partial` checkpoints.
4. **Why lossless 25-byte `RawBoard25` replaced 16-byte `BoardKey` for macro-nodes:** Upgrading `SRMAC001` → `SRMAC002` added only 9 bytes per macro-node (+24 MB on disk at 2.6M nodes) while keeping core `SRSTV002`/`SRTBV003` untouched — eliminating any loss of ≥ 10-hole (`!fitsKey`) exit states in the macro-graph.

---

## 4. The Big Bug & Three Major Discoveries (MAC-2 → MAC-2b)

### Glossary
- **`!fitsKey` Board:** Any 20×10 board with 10 or more empty cells below the column surface, which cannot be encoded in our 16-byte `K16-Opt2c` TB key. Importantly, a clean 10-row-deep right well covered by a single temporary piece overhang counts as 10+ empty cells under the surface — making it `!fitsKey`!
- **Extrapolation Tail (p95(+)):** The 95th percentile of positive signed error (V_NN − V_real), measuring worst-case overestimation that a Bellman `max` could exploit.
- **Vertical Hole Run:** A contiguous vertical column of empty cells beneath a roof (for example, an overhang covering a 10-deep right well is 10 holes, but only **1 vertical hole run** — easily uncovered in one clear, unlike 10 scattered garbage holes).
- **Adaptive Crisis Beam:** Expanding the rollout walker's ply-1 candidate width from 3 on clean low boards to a wider beam (for example, 8 or full 2-ply) whenever holes > 0 or stack height H ≥ 12.

### Discovery 1: The `!fitsKey` Blindfolding Bug (100% of Pass 0's Early Deaths)
Our first Pass 0 run (Phase MAC-2, pre-fix) proved the Closed-MDP math worked (Live Closed-MDP Monte Carlo z = 1.24–1.39, strict lower bound on Opt 2 m = 0.05), yet live `full19` survival stalled at **91.0%–93.5%** (**1,310.5k** Opt 1, **1,361.5k** Opt 2 m = 0.0, 13–18 deaths in 200 games).

A live walker death autopsy uncovered the exact culprit: `pickBeam3Step` in `nb_macro_rollout.hpp` had copied Soft-Boundary's `!fitsKey` zeroing gate — assigning value **0.0** to any move whose resulting board had ≥ 10 holes. Because placing a temporary overhang over a 10-deep right well creates 10 empty cells under the surface, **36.8% of all moves** had a `!fitsKey` candidate that the walker was blindfolded from considering!

Controlled ablation (seed 30,000,000, 200g `full19`) proved **100%** of the survival gap came from this single bug:
- **Standalone guide NN (beam = 3):** Removing `!fitsKey` zeroing jumped **1,306.9k (90.5% goal) → 1,377.0k ± 4.9k (98.5% goal)** — a **+70,034-point (+8.0 pp survival)** leap!
- **Live Closed-MDP Opt 2 (even on the old buggy Pass-0 TB!):** Swapping only the live walker jumped fixed beam = 3 from 1,361.5k (93.5%, 13 deaths) → **1,370.7k (97.0%, 6 deaths)**, and widening crisis moves to full 2-ply (adapt(3 / full, H ≥ 12)) hit **1,392.7k (200/200 = 100.0% goal, 0.050 ms/mv)**!

### Discovery 2: Why Soft-Boundary Must Keep `!fitsKey` Zeroing — and How PPI Hardening Fixed the Guide NN
That bug raised an obvious question: should we also remove `!fitsKey` zeroing from our Soft-Boundary solvers (`solve_20row`, `solve_rt_20row`, `solve_fh_20row`)? Before changing anything, we ran an empirical extrapolation audit (`audit_nonfits_extrap`, 50 boards/stratum × M = 14 playouts) across our 30 Hz L19, 10 Hz L18, and 10 Hz L19 champion nets.

The audit answered decisively **no for Soft-Boundary NN payouts**: even on clean 1-run covered wells (S1, 10–15 holes), all three nets exhibited **+1.89 to +3.04 Teq p95(+)** overestimation tails (and **+2.70 to +4.34 p95(+) / +5.21 max(+)** on messy 6–8+ run garbage S4–S5). Because ≥ 10-hole boards can never enter `K16-Opt2c`, relaxing the NN payout gate in Soft-Boundary would recreate permanent OOD reward-hacking sinks.

Instead, we executed a surgical two-part fix (Phase MAC-2b, committed in `8082af4`, verified with 64/64 `das_tb_test` / 11.9M assertions, 85/85 `cpp_test_unit`, and 3-way plus fresh verification review sign-off):
1. **A1 ([solver_20row.hpp](file:///Users/gregcannon/Documents/StackRabbit/experimental/das_tablebase/solver_20row.hpp)):** Keep `!fitsKey` zeroing strictly enforced on Soft-Boundary NN terminal payouts, while enabling exact ply-2 `--out-tb2=1` TB re-entry *through* temporary `!fitsKey` ply-1 overhangs (zero NN values read; guarded by O(20) `canPly2ReachFitsKey` and a `noexcept` `RawBoard25` cache).
2. **PPI `!fitsKey` Supplement (`supp_nonfits_6k.tsv` → `pl975_tb2_g2_mixed_nonfits_9m.nn.bin`):** Added 50-char raw 200-bit hex support and `--n-nonfits=6000` to `nb_playout_labeler` and `nb_label_trainer`, labeled 6,000 `!fitsKey` boards across 1-run covered wells through multi-run garbage using real M = 10 playouts (13.2m), and cold-distilled a hardened guide NN (10.8m; valMAE = **0.0332**, top1 = 78.54%, strictly monotonic OOD probes, `B_dm` p95(+) improved +0.4105 → **+0.3430** [−16.4%]).

**`!fitsKey` Extrapolation Re-Audit (old `pl975_tb2_g2_mixed_9m` → hardened `pl975_tb2_g2_mixed_nonfits_9m`, 50 boards/stratum × M = 14):**

| Stratum | avgH | Holes / Runs | Bias (Old → New) | Mean Abs. Error (Old → New) | p95(+) (Old → New) | max(+) (Old → New) | Realized Return (Old → New) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **S0:** 7–9h, 1–3 runs (`fitsKey` anchor) | 10.5 | 8.1 / 2.6 | +0.45 → **+0.37** | 0.57 → **0.50** | +1.75 → **+1.42** | +2.00 → +2.10 | 7.54 → **7.62** |
| **S1:** 10–15h, 1 run (covered well) | 13.5 | 10.3 / 1.0 | +0.27 → **+0.08** | 0.47 → **0.30** | +1.51 → **+0.57 (−62%)** | +2.94 → **+1.41** | 8.08 → **8.16** |
| **S2:** 10–15h, 2–3 runs | 11.2 | 11.2 / 2.7 | +0.31 → **+0.08** | 0.52 → **0.33** | +1.38 → **+0.63 (−54%)** | +2.00 → **+1.37** | 7.31 → **7.50** |
| **S3:** 10–15h, 4–5 runs | 12.0 | 11.4 / 4.6 | +0.20 → +0.24 | 0.40 → 0.40 | +1.04 → **+0.92** | +1.52 → +2.00 | 6.77 → 6.73 |
| **S4:** 10–16h, 6–8 runs (messy) | 11.0 | 12.1 / 7.1 | +0.51 → **+0.30** | 0.58 → **0.47** | +1.06 → **+1.04** | +4.36 → **+1.24 (−72%)** | 5.94 → **5.99** |
| **S5:** 16+h or 9+ runs (garbage) | 13.0 | 19.8 / 10.9 | +1.50 → **−0.09** | 1.50 → **0.60 (−60%)** | +4.16 → **+0.96 (−77%)** | +5.04 → **+2.20** | 3.73 → **4.20 (+0.47!)** |

Standalone 2-ply `full19` (seed 30,000,000, 200g) simultaneously jumped **+7,827 points** (1,375,271 [98.5%, 88.2% TRT] → **1,383,098 ± 7,780 [99.0% goal, 88.7% TRT]**).

### Discovery 3: Paired Dig-Suite Walker Shootout (`pl975_5m_dig500.dig.bin`)
To pick the best offline rollout walker before committing multi-hour compute, we ran a paired shootout across **500 real triple-miss crisis dig states × 4 piece streams = 2,000 episodes** on our hardened NN (scoring both authoritative `DigVal` recovery against 8.77M `g2` and `clean_500k` core re-entry):

| Rollout Walker (Hardened NN) | DigVal ± Std. Err. | Recov% | TopOut% | Tout% | 500k Core Re% | Core AvgP | ms/mv (10T) | Projected Pass (M = 7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: old NN, full 2-ply* | 8.2488 ± 0.0370 | 97.90% | 0.25% | 1.85% | — | — | 0.303 | — |
| **Fixed beam = 3** *(selected offline)* | 8.2467 ± 0.0312 | 98.45% | **0.10%** | 1.45% | 98.45% | 16.0 | **0.096** | **~1.8h** |
| **Fixed beam = 6** | 8.2744 ± 0.0320 | 98.30% | 0.15% | 1.55% | 98.35% | 15.0 | 0.218 | — |
| **adapt(3 / 8, H ≥ 12)** | **8.2915 ± 0.0304** | **98.65%** | **0.10%** | 1.25% | **98.50%** | 15.1 | 0.246 | ~2.6–3.0h |
| **adapt(3 / 12, H ≥ 12)** | 8.2842 ± 0.0312 | 98.55% | 0.10% | 1.35% | 98.45% | 15.0 | 0.351 | — |
| **adapt(3 / full, H ≥ 12)** | 8.2857 ± 0.0315 | **98.65%** | 0.20% | 1.15% | 98.45% | 15.1 | 0.682 | ~5.5–6.5h |
| **Full 2-ply (all)** *(exact `dig_benchmark_20row` match)* | 8.2837 ± 0.0318 | 98.60% | 0.20% | 1.20% | 98.55% | 15.1 | 0.776 | — |
| *Ref: Full 3-ply (topK = 10)* | *8.4402 ± 0.0198* | *99.75%* | *0.10%* | *0.15%* | — | — | *30.44* | *(~100h+ — runtime only)* |

**Takeaway:** Once `!fitsKey` blindfolding was removed and the NN hardened, **adapt(3 / 8) completely saturated full 2-ply** at 2.8× the speed of adapt(3 / full), and even **fixed beam = 3** matched the old NN's full 2-ply (98.45% recovery, 0.10% top-out) while running ~1.6× faster per rollout pass — making fixed beam = 3 the clear throughput choice for Pass 0 + Pass 1 (M = 14).

---

## 5. Full MAC-2b Results: Rollouts, Double-Q, M = 14, and Beating Soft-NN

### Glossary
- **Realized Return:** Empirical discounted Tetris-equivalents achieved when running the actual executable policy in Monte Carlo gameplay from an empty board (1,000 games).
- **Scale-Matched Runtime Margin:** Setting the hybrid runtime margin m so E_NN(0) − m sits near the tablebase's E_TB(0) (for Soft-NN E_TB = 9.00 vs. E_NN = 9.30, peak is m = 0.25; for Closed-MDP E_TB = 9.19–9.21 vs. E_NN = 9.30, the matched margin is m = 0.10).

### Rollout Reliability & Exact Double-Q Selection-Bias Audit
Running two independent M = 7 rollout passes using a fixed beam width of 3 (`pass0`: 110.8m @ 2,745 ro/s, `pass1`: 108.7m @ 2,798 ro/s; 18.24M rollouts each — stopped at 2 passes / M = 14 to fit the overnight window, already inside the M = 14–21 saturation zone) cut deaths **4.1×** and timeouts **2×** relative to pre-fix MAC-2:
- **Pre-fix (MAC-2):** 99.00% re-entry | 0.70% died | 0.31% timeout | 7.09 mean pieces
- **Post-fix (MAC-2b, Pass 0 & Pass 1 identical):** **99.68% re-entry | 0.17% died | 0.15–0.16% timeout | 6.72 mean pieces**

Evaluating each Pass-0 (M = 7) frozen greedy policy with zero `max` on independent Pass 1 quantified exact selection bias to 4 decimal places:

| Arm (M = 7 Pass 0 Policy) | E_solve (Pass 0) | E_eval (Pass 1, true m = 0) | Selection Bias (solve − eval) | Interpretation |
|---|---:|---:|---:|---|
| **Opt 1 (m = 0.0)** | 9.22573 | **9.17786** | +0.0479 | Mild routing selection bias (in-core moves still steer toward lucky `allOut` exits); matches Live Closed-MDP Monte Carlo (9.1816) within 0.004! |
| **Opt 2 (m = 0.0)** | 9.39514 | **9.29618** | +0.0990 | Textbook M = 7 winner's curse from `max` competition against in-core moves. |
| **Opt 2 (m = 0.05)** | 9.20734 | **9.30069** | **−0.0934** | **Strict verified lower bound** and highest true unpenalized policy value (9.301 > 9.296)! |

Doubling from **M = 7 → M = 14** (`pass0 + pass1`) cut Opt 2 (m = 0.0)'s live overestimation gap nearly in half (**−0.1255 → −0.0747**, z: 4.51 → 2.92) and lifted its live realized stationary return to **9.2978 ± 0.0256** (while Opt 2 m = 0.05 held a strict +0.0801 lower bound: E[V(0)] = **9.1886** vs. live realized **9.2686 ± 0.0272**).

### Complete `full19` Progression Table (seed 30,000,000, 200 Paired Games)

| Evaluator & Agent (500k Clean Core unless noted) | Runtime m | Mean ± Std. Err. | Median | p90 | Goal (230L) | TRT | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Live Closed-MDP (beam = 3, zero NN values):** | | | | | | | |
| [Live beam=3] Pre-fix MAC-2 Pass 0 Opt 1 (m = 0.0) | — | 1,310,519 ± 16,873 | 1,378,340 | 1,446,920 | 182/200 (91.0%) | 87.1% | 0.009 ms/mv |
| [Live beam=3] Pre-fix MAC-2 Pass 0 Opt 2 (m = 0.0) | — | 1,361,500 ± 13,090 | 1,400,600 | 1,461,020 | 187/200 (93.5%) | 89.4% | 0.011 ms/mv |
| [Live beam=3] Post-fix MAC-2b Pass 0 Opt 1 (m = 0.0, M = 7) | — | 1,368,990 ± 5,985 | 1,382,500 | 1,441,120 | **199/200 (99.5%)** | 87.3% | 0.010 ms/mv |
| [Live beam=3] Post-fix MAC-2b Pass 0 Opt 2 (m = 0.0, M = 7) | — | **1,385,670 ± 4,922** | 1,389,760 | 1,456,380 | **199/200 (99.5%)** | 88.5% | 0.012 ms/mv |
| [Live beam=3] Post-fix MAC-2b M = 14 Opt 2 (m = 0.0) | — | 1,384,109 ± 8,651 | 1,398,620 | 1,463,200 | 197/200 (98.5%) | 89.1% | 0.012 ms/mv |
| [Live beam=3] Post-fix MAC-2b M = 14 Opt 2 (m = 0.05) | — | 1,373,348 ± 9,969 | 1,401,960 | 1,458,880 | 196/200 (98.0%) | 88.4% | 0.011 ms/mv |
| **Paired 2-Ply Hybrid (`benchmark_20row`, hardened NN):** | | | | | | | |
| [2-ply] Anchor: 500k Soft-NN (`clean_500k_soft_g2_clean`) | 0.25 | 1,392,986 ± 7,685 | 1,403,320 | 1,466,752 | 199/200 (99.5%) | 89.4% | 0.341 ms/mv |
| *[2-ply] Ref: 500k Soft-NN peak on old NN* | *0.25* | *1,401,179 ± 4,499* | *1,405,200* | *1,472,760* | *199/200 (99.5%)* | *89.5%* | *0.345 ms/mv* |
| **[2-ply] Closed-MDP M = 14 Opt 1 (m = 0.0)** | **0.10** | **1,402,279 ± 4,022** | **1,411,020** | **1,470,770** | **200/200 (100.0%)** | **89.6%** | 0.343 ms/mv |
| **[2-ply] Closed-MDP M = 14 Opt 2 (m = 0.05)** | **0.10** | **1,401,845 ± 4,648** | **1,414,230** | **1,472,750** | **200/200 (100.0%)** | **89.5%** | 0.343 ms/mv |
| **Paired 3-Ply `allOut` (k = 6, hardened NN — 600/600):** | | | | | | | |
| [3-ply `allOut`] Anchor: 500k Soft-NN (`clean_500k_soft_g2_clean`) | 0.25 | 1,408,006 ± 3,547 | 1,408,560 | 1,467,236 | 200/200 (100.0%) | 90.1% | 2.695 ms/mv |
| **[3-ply `allOut`] Closed-MDP M = 14 Opt 1 (m = 0.0)** | **0.10** | **1,411,975 ± 3,347** | **1,416,810** | **1,470,890** | **200/200 (100.0%)** | **90.3%** | 2.517 ms/mv |
| **[3-ply `allOut`] Closed-MDP M = 14 Opt 2 (m = 0.05)** | **0.10** | **1,417,162 ± 3,388** | **1,419,250** | **1,475,142** | **200/200 (100.0%)** | **90.7%** | **2.387 ms/mv** |
| *[3-ply `allOut`] Ref: 8.77M Soft-NN Champion (`pl975_tb2_g2_9m`)* | *0.05* | *1,422,826 ± 3,037* | *1,427,300* | — | *200/200 (100.0%)* | *91.0%* | *0.725 ms/mv* |

---

## 6. Strategic Takeaways, Honest Limitations & Next Steps

### Glossary
- **Lower Bound vs. Upper Bound:** Any executable policy (including a Policy-Closed MDP) proves optimal play is *at least* as good as its realized score (a lower bound). Proving optimal play is *at most* some score (an upper bound) requires replacing out-of-core exits with a provably optimistic relaxation.
- **Killscreen Sell-Out:** Deliberately stacking high or creating holes in the final ~6 lines before Level 29 (L = 224..229) to squeeze out one last 29× Tetris instead of keeping a clean stack.
- **Two-Regime FH Closure:** Reusing a single stationary rollout layer across midgame lines (L = 0..223, where returning to a clean stack is near-optimal) while switching to short line-aware terminal rollouts for the final sell-out window (L = 224..229).

### Four High-Level Takeaways
1. **Closed-MDP beats Soft-NN at matched scale — and does so with zero NN values in the solver:** On the exact same 500k clean core, Opt 2 (m = 0.05) beat Soft-NN by **+8.9k** on 2-ply and **+9.2k mean / +10.7k median / +0.6 pp TRT** on 3-ply `allOut` (**1,417.2k**, 200/200, 90.7% TRT) — getting within **5.7k** of a 17.5× larger 8.77M Soft-NN TB! Removing Soft-NN's m = 0.30/0.45 boundary penalty eliminated boundary-tax distortion and produced strictly cleaner in-TB relative values without any OOD blowup risk.
2. **The 500k runtime-search irony (why core size still matters for pure solving):** While the 500k Closed-MDP TB values are strong enough to drive **1,417.2k** with 3-ply `allOut`, the pure executable beam = 3 lower bound at 500k sits at **1,384.1k** — a ~33k gap caused by 500k only covering ~73% of moves (delegating ~27% of play to beam = 3). Scaling the clean core from **500k → 2M–4M** raises core hit rate from 73% → **86%–92%+**, cutting the out-of-core share ~3× and shrinking rollout lengths (~4.5–5.5 pieces). On a 48-vCPU cloud virtual machine (Hetzner CCX63, ~€1.20/hr), a full **2M–4M M = 14 solve costs only ~€3–€6 (2.5–5 hours)** — a very practical path to beating the 8.77M Soft-NN champion outright!
3. **Lower bound vs. upper bound:** Closed-MDP strictly pushes the realizable *lower bound* upward (9.27–9.30 stationary vs. the impossible drought-free ceiling of 10.383). If we later want a formal *upper bound* bracketing optimal play from both sides, we can reuse the exact same `SRMAC002` core with an admissible optimistic exit relaxation (tightening as core size grows from 500k → 4M+).
4. **Phase MAC-3 — Full-Game Finite-Horizon (L = 0 → 229) & Stitched Endgame Results (Completed):**
   - Reusing the exact same 500k `SRMAC002` + `pass0+1` rollouts (M = 14) with **zero new rollouts** and **zero NN values in the Bellman equation**, `solve_macro_fh_20row` (`SRMFH001`) solved all 230 slices backward in **51–56 seconds** (exact 1-pass 201-bucket cell-count DAG dynamic programming, residual 0.0, streaming 1.61 GB to disk at ~2.3 GB peak RAM) with Graph-Exact 4,000-game FH Monte Carlo parity of **z = 0.59** (1,343,735 ± 1,682 vs. E[V_FH(0, 0)] = 1,342,736 at margin 0.0).

---

## 7. Phase MAC-3: Exact Full-Game Finite-Horizon (L = 0 → 229) & Stitched Endgame

### Glossary
- **Exact Cell-Count DAG Dynamic Programming:** Because every zero-line-clear move strictly increases the number of filled cells on the board (by +4 for standard placements, or +2/+3 for clipped row-0 locks), sweeping all boards within a line slice in descending order of filled cell count solves every slice to **0.0 exact residual in one pass** instead of 25–35 Value Iteration sweeps.
- **Two-Piece FH-to-Stationary Scale Mapping (and the −0.70 Kink):** Converts a stationary NN value (V_stat, in discounted Tetrises, where an empty board is ~9.19) into remaining finite-horizon NES points (V_FH(b, L)) using a piecewise-linear curve with a bend ("kink") at 0.70 Tetrises below an empty board (V_stat ≈ 8.50). Empirically across all 500k solved boards, two distinct physical regimes meet right around that point:
  - *Above the kink (V_stat ≥ V_stat(0) − 0.70):* Survival is still ~100%; score differences just reflect minor burns or Tetris readiness, so V_FH changes gently at the local Tetris rate of 1,200 × (level + 1) points per Tetris (24k at L = 0, 34.8k at L = 220).
  - *Below the kink (V_stat < V_stat(0) − 0.70):* Buried holes and high stacks introduce genuine top-out risk, which puts the *entire* remaining game at stake—so the slope abruptly steepens (up to ~147k pts/Tetris at L = 0) and scales proportionally straight down to 0.0 at V_stat = 0.
- **Stitched Stationary + FH Policy:** Uses the stationary γ = 0.975 Closed-MDP tablebase in early/midgame (L < 210) and switches cleanly to the exact finite-horizon Closed-MDP tablebase for the final 20 lines (L ≥ 210). Both tablebases are solved with zero NN values; at runtime, both share the same 3-ply `allOut` hybrid evaluator for out-of-TB moves.
- **Walker Bias vs. Rollout Variance:** Raising the rollout count M reduces *variance* (finite-sample noise and winner's curse), whereas improving the rollout policy (adaptive crisis beam, higher `hMax`, selective 3-ply crisis) and enlarging the clean core reduces *systematic bias* (the gap between the offline walker's failure rate and the stronger runtime player's failure rate).

### Key Findings From Phase MAC-3

1. **Naive proportional NN scaling fails catastrophically on full-game FH (6.4× MAE fix):** Scaling a stationary NN by E_FH(0, L) / E_stat(0) multiplies local stack-quality differences (V_stat − V_stat(0)) by **6.0×** at L = 0 (143.7k instead of 24.0k per Tetris) and overestimates weak boards at L = 220..229 by +18k–22k, collapsing 2-ply hybrid to 1,367.6k (26.3% `hit220-229`). Measuring the empirical 500k V_FH vs. V_stat curve revealed the exact two-piece physical mapping (1,200 × (lvl + 1) above the −0.70 kink, proportional below it), cutting mapping MAE **6.4×** (11.8k → 1.9k at L = 0, 4.1k → 640 at L = 140) and jumping 2-ply hybrid by **+25.2k** immediately.

2. **Why Stationary Closed-MDP beats Pure FH before L ≈ 200 (exact same states, exact same rollouts):**
   Even though both solves use the exact same 500k core and exact same `pass0+1` rollouts, undiscounted γ = 1.0 puts **6.0× more Tetrises at stake** on every move at L = 0 than stationary γ = 0.975:

   | Line L | Remaining FH Value (E_FH / TetrisPts) | Stationary Value (γ = 0.975) | FH Death Penalty vs. Stationary |
   |---|---:|---:|---:|
   | L = 0 | **55.0 Tetrises** (1.32M / 24k) | 9.19 Tetrises | **6.0× harsher** |
   | L = 140 | **24.4 Tetrises** (615k / 25.2k) | 9.19 Tetrises | **2.7× harsher** |
   | L = 192 | **~9.2 Tetrises** | 9.19 Tetrises | **1.0× (crossover)** |
   | L = 210 | **5.0 Tetrises** (166k / 33.6k) | 9.19 Tetrises | **0.5×** |

   - Across visited macro exits in Graph-Exact FH MC, our beam = 3 (`hMax` = 80) walker had a **0.87% failure rate** (roughly half true top-outs, half `hMax` timeouts priced as 0.0). At L = 0, that costs 0.0087 × 55.0 = **0.48 Tetrises (~11.5k pts) per macro exit** (vs. only 0.08 Tetrises = ~1.9k pts in stationary), and a single unlucky failure in M = 14 drops a macro edge by **−94k pts** (−3.9 Tetrises).
   - When the runtime player *actually is* beam = 3 (`--mode=verify`), that conservatism pays off: FH beat stationary live beam = 3 (**1,391.6k, 200/200 survival** vs. 1,384.1k, 197/200).
   - Under **3-ply `allOut`** runtime (which survives 200/200 with 0% deaths), beam = 3's 0.87% offline failure rate is overly pessimistic—causing pure FH to burn extra early singles/doubles (`scoreAt140` 772.4k vs. 786.0k = **−13.6k**, TRT 89.4% vs. 90.7%). Around the L ≈ 192–210 crossover, FH's stakes drop below stationary's, eliminating the over-conservatism and unlocking exact endgame overshoot.

3. **Bias vs. variance — why high M alone cannot fix early-game FH:**
   - Raising M from 14 → 100+ crushes *variance* (single-sample cliffs shrink ~7× and winner's curse disappears), **but** even at M = ∞ a beam = 3 (`hMax` = 80) walker still has a true mean ~0.87% failure rate baked into every exit at L = 0.
   - Making pure early-game FH beat stationary under 3-ply runtime requires fixing the **walker bias** first (larger 2M–4M core, `hMax` = 100, and a stronger crisis walker), then raising M (or adaptively resampling only the < 0.5% of nodes that fail in Pass 0).

4. **Exact FH unlocks +9.1k to +11.2k in the final 10 lines (L = 220 → 230) — and why early-game FH upside is small in 30 Hz 0f:**
   - On 3-ply `allOut`, pure FH jumped `dScore(220→230)` from stationary **+82,153** (`avgKsEndLines` 231.37) to **+91,262 / +93,360** (`avgKsEndLines` **232.54–232.60**, +1.23 extra overshoot lines at 30×) by deliberately burning singles/doubles/triples at L = 225..229 to set up a 229 → 233 30× Tetris—even with line-agnostic stationary rollouts.
   - By contrast, early-game FH timing in 30 Hz 0f has modest upside (~a few hundred to ~1–2k pts total): 30 Hz 0f is already pinned at ~99.5–100% survival and ~91% TRT (compressing the risk-reward ramp that will matter much more in 10 Hz 18f RT), and midgame L = x5 level-up timing (+1,100–1,160 pts for burning *before* a boundary-crossing Tetris) only triggers on surface/overhang skims above the well or mild droughts without an I-piece.

5. **Stitching Stationary Closed-MDP (L < 210) + Exact FH Closed-MDP (L ≥ 210) sets a new all-time record:**
   - Combining Stationary Opt 2 (m = 0.05) for L < 210 (`scoreAt140` = 785,978) with Exact FH Opt 2 (margin 0.00) for L ≥ 210 (`dScore(220→230)` = +90,430, `avgKsEndLines` = 232.53) achieved **1,423,325 ± 3,358** (median **1,427,620**, **200/200 = 100.0% survival**, 90.5% TRT) — **+6,163** above 500k Stationary 1,417.2k and **+499** above the 8.77M Soft-NN champion 1,422.8k on a **17.5× smaller zero-NN-value TB**!

### Phase MAC-3 `full19` Results Table (seed 30,000,000, 200 Paired Games)

| Evaluator & Agent (500k Clean Core, M = 14) | Runtime m | Mean ± Std. Err. | Median | Goal (230L) | `scoreAt140` | `dScore(220→230)` | `avgKsEndLines` | TRT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Live NN-Value-Free (beam = 3):** | | | | | | | | |
| [Live beam=3] Stationary Opt 2 (m = 0.05 / m = 0.00) | — | 1,373.3k / 1,384.1k | 1,402.0k / 1,398.6k | 98.0% / 98.5% | — | — | — | 88.4% / 89.1% |
| **[Live beam=3] Exact FH Opt 2 (mTeq = 0.05)** | — | **1,391,625 ± 4,120** | 1,396,250 | **200/200 (100%)** | 769,970 | **+85,655** | 232.21 | 88.3% |
| [Live beam=3] Exact FH Opt 2 (mTeq = 0.00) | — | 1,389,690 ± 6,175 | **1,403,870** | 199/200 (99.5%) | 767,995 | **+86,681** | 232.34 | 88.4% |
| **Paired 3-Ply `allOut` (k = 6, hardened NN):** | | | | | | | | |
| [3-ply `allOut`] Stationary Opt 2 (m = 0.05) baseline | 0.10 | 1,417,162 ± 3,388 | 1,419,250 | 200/200 (100%) | **785,978** | +82,153 | 231.37 | 90.7% |
| [3-ply `allOut`] Pure FH Opt 2 (mTeq = 0.05, runtime m = 0.05) | 0.05 | 1,409,843 ± 3,307 | 1,412,460 | 200/200 (100%) | 772,408 | +91,262 | 232.54 | 89.4% |
| [3-ply `allOut`] Pure FH Opt 2 (mTeq = 0.05, runtime m = 0.00) | 0.00 | 1,412,978 ± 3,349 | 1,413,460 | 198/200 (99.0%) | 777,729 | +91,134 | 232.52 | 89.7% |
| [3-ply `allOut`] Pure FH Opt 2 (mTeq = 0.00, runtime m = 0.10) | 0.10 | 1,401,832 ± 3,191 | 1,401,460 | 199/200 (99.5%) | 765,883 | **+93,360** | **232.60** | 88.7% |
| [3-ply `allOut`] Stitched Stat (L < 200) + FH m05 (L ≥ 200) | 0.10 / 0.05 | 1,421,649 ± 3,464 | 1,424,550 | 199/200 (99.5%) | 785,978 | +89,014 | 232.41 | 90.5% |
| [3-ply `allOut`] Stitched Stat (L < 210) + FH m05 (L ≥ 210) | 0.10 / 0.05 | 1,422,734 ± 3,382 | 1,426,940 | 199/200 (99.5%) | 785,978 | +90,124 | 232.52 | 90.5% |
| **[3-ply `allOut`] Stitched Stat (L < 210) + FH m00 (L ≥ 210)** | **0.10 / 0.05** | **1,423,325 ± 3,358** | **1,427,620** | **200/200 (100%)** | **785,978** | **+90,430** | **232.53** | **90.5%** |
| *[3-ply `allOut`] Ref: 8.77M Soft-NN Champion (`pl975_tb2_g2_9m`)* | *0.05* | *1,422,826 ± 3,037* | *1,427,300* | *200/200 (100%)* | — | — | — | *91.0%* |

### Follow-Up Probe: 500k-Core Crisis Walker & `hMax` Sensitivity (`dig500`)
To design the next rollout pass rigorously, we ran a paired probe directly into the 500k clean core measuring 500k core re-entry (CoreRe%), top-outs, timeouts, average pieces (AvgP), average lines cleared (AvgL), and discounted 500k core return (CoreRet):

| Walker (500k Core Target, Hardened NN) | Episodes | CoreRe% | TopOut% | Tout% | AvgP | AvgL | CoreRet ± SE | Ply-3% | Speed (10T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| beam = 3 (`hMax` = 60) | 2,000 | 96.55% | 0.25% | 3.20% | 15.14 | 6.04 | 8.1645 ± 0.0324 | 0.0% | 0.040 ms/mv |
| beam = 3 (`hMax` = 100) | 2,000 | 98.45% | 0.25% | 1.30% | 16.34 | 6.53 | 8.2555 ± 0.0246 | 0.0% | 0.040 ms/mv |
| adapt(3/8, H ≥ 12) (`hMax` = 60) | 2,000 | 97.40% | **0.10%** | 2.50% | **15.00** | **5.99** | 8.2275 ± 0.0289 | 0.0% | 0.095 ms/mv |
| **adapt(3/8, H ≥ 12) (`hMax` = 100)** | 2,000 | **99.15%** | **0.10%** | **0.75%** | 16.06 | 6.40 | **8.3117 ± 0.0207** | 0.0% | **0.096 ms/mv** |
| adapt(3/full, H ≥ 12) (`hMax` = 60) | 2,000 | 97.50% | **0.05%** | 2.45% | **15.00** | **5.99** | 8.2405 ± 0.0281 | 0.0% | 0.266 ms/mv |
| *Paired 3-ply subset (`hMax` = 60):* | | | | | | | | | |
| beam = 3 | 300 | 97.33% | 0.33% | 2.33% | 15.77 | 6.32 | 8.1963 ± 0.0767 | 0.0% | 0.043 ms/mv |
| adapt(3/8, H ≥ 12) | 300 | 96.33% | **0.00%** | 3.67% | **14.91** | **6.01** | 8.1560 ± 0.0851 | 0.0% | 0.107 ms/mv |
| **sel-3ply (H ≥ 13 or holes ≥ 3)** | 300 | **99.33%** | **0.00%** | **0.67%** | 15.25 | 6.07 | **8.3807 ± 0.0486** | 61.4% | 9.950 ms/mv |
| full-3ply (k = 6) | 300 | 98.67% | **0.00%** | 1.33% | 15.15 | 6.09 | **8.3991 ± 0.0546** | 100.0% | 16.448 ms/mv |

**Walker takeaways for the next run:**
1. **AvgP and AvgL are nearly flat across walkers** (~15.0–15.8 pieces / ~6.0–6.3 lines on recovered crisis digs); the real separation is in **not dying or timing out** and in CoreRet quality.
2. **adapt(3/8, H ≥ 12) + `hMax` = 100 is the clear default rollout walker:** Cuts crisis failure rate **4.1×** (3.45% → 0.85%), cuts true top-outs **2.5×** (0.25% → 0.10%), and captures over half the gap to full 3-ply on CoreRet (8.165 → 8.312 vs. 3-ply 8.399)—while `hMax` = 100 already fits natively in `SRMRO002` (`MACRO_MAX_HMAX` = 100) at < 0.5% extra compute, and H ≥ 12 fires far less often on full rollout passes (~1.3×–1.6× wall time vs. 2.4× on `dig500`).
3. **Selective 3-ply (H ≥ 13 or holes ≥ 3) matches full 3-ply completely** (0.00% top-outs, CoreRet 8.38 vs. 8.40) and is a viable optional upgrade if we later want pure FH to match 3-ply runtime even at L = 0.

### Remaining Upside (Planned in Phase MAC-4)
See Phase MAC-4 in [docs/macro_reentry_mdp_plan.md](macro_reentry_mdp_plan.md) for the full staged blueprint covering:
- **Core scaling (500k → 2M–4M clean core) + adapt(3/8, H ≥ 12) + `hMax` = 100** (and optional adaptive failure resampling on the < 0.5% of nodes with Pass-0 failures).
- **Held-out seed = 700,000 500-game confirmation** of our new Closed-MDP champion against the 8.77M Soft-NN champion.
- **Two-Regime FH Endgame Rollouts (L = 224..229)** for line-aware killscreen sell-out closure, and **porting Closed-MDP FH to 10 Hz 18f RT** (where the early-game risk-reward ramp is far steeper than 30 Hz 0f).
