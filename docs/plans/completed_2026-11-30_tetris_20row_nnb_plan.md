# Plan: 20-Row Level 19 No-Adjustments (NNB) Hybrid TB + NNUE (`V(b, prev)`)

**Audience:** Engineering agents executing Phases NNB-0 through NNB-4 (current handoff: **Phase NNB-4**, scaling from `5M` → `15M–30M` on faster hardware).
**Goal:** Build, train, and scale a **Level 19 (10 Hz pure DAS, no mid-air adjustments) Hybrid Tablebase + NNUE** engine under `experimental/das_tablebase/nnb/`, targeting **`350k–400k+` average NES score at `100` lines**.
**Current Status (`5M` Champion):** **`bp5m_pl95_r2.nnb.tb.bin + bp5m_pl95_r1.nn.bin`** (`V(b, prev)`, `SRTBN002`/`SRNNN002`, `PerLine γ = 0.950`) reaches **`338,178 ± 2,419`** (`med 375.2k`, `p90 436.4k`, `76.8%` Goal, `55.9%` TRT, `0.154 ms/mv`) on `2,000` paired NES `100l` games — matching production StackRabbit `200 ms b=-2` *with* next box (`338.3k`, `55.1%` TRT) at `1,270×` faster speed and zero next box. *(Originally scoped as a `1M` `V(b)` vs. `V(b, cur)` PoC; pivoted to `5M` after `1M` proved horizon-limited, migrated `V(b, cur) → V(b, prev)` for a `10.7×` target-spread / `-51%` MAE win, and retired the 4-arm randomizer comparison by user decision.)*

Companion references:
- [docs/universal_tb_training_strategy.md](../universal_tb_training_strategy.md) — **Universal Tablebase & NNUE Training Strategy (`NB` & `NNB`)** (single authoritative workflow: strict `(mode, level, γ)` isolation, `v3 256×64` standard loss, **Universal Base Convergence** + **Universal Out-of-TB Curriculum**).
- [docs/plans/completed_2026-11-25_tetris_20row_tablebase_plan.md](completed_2026-11-25_tetris_20row_tablebase_plan.md) — **Section 0 Non-Negotiable Invariants & Pre-Flight Checklist** (mandatory before every CLI run), `K16-Opt2c`, `SRTBV003`, `SRNNV001`, Phase 2A/2B & Phase 4.1b recipes.
- [docs/plans/completed_2026-11-25_tetris_20row_tablebase_retrospective.md](completed_2026-11-25_tetris_20row_tablebase_retrospective.md) — PerPiece → PerLine (`γ = 0.975`) mechanics, `!fitsKey -> 0.0` guard, danger-zone NNUE distillation, runtime budgets.
- [docs/low-lineout/completed_2026-11-23_tablebase_retrospective.md](../low-lineout/completed_2026-11-23_tablebase_retrospective.md) — 4×10 NES vs. Uniform 2×2 cross-evaluation & NNB/NB findings.
- [docs/remote_vm_compute.md](../remote_vm_compute.md) — Hetzner CCX ephemeral-VM provisioning, one-command bootstrap, `tmux` orchestration, and checkpoint sync workflow.
- [AGENTS.md](../../AGENTS.md) — verification matrix, boundary validation, mandatory 3-reviewer gate.

---

## 0. Mandatory Pre-Flight Checklist

Every `generate_nnb_20row`, `solve_nnb_20row`, `train_nn_nnb_20row`, and `benchmark_nnb_20row` (and unified `*_20row`) invocation in this project MUST obey **Section 0 of [docs/plans/completed_2026-11-25_tetris_20row_tablebase_plan.md](completed_2026-11-25_tetris_20row_tablebase_plan.md#L13-L65)** and follow **[docs/universal_tb_training_strategy.md](../universal_tb_training_strategy.md)** for all new training runs. Key NNB-specific enforcement points:
1. **Boundary margin & downward-only scaling (`α <= 1.0`)**: Solver `--boundary-margin >= 3×` boundary NNUE `valMAE` (start at `0.50–0.60` while `valMAE >= 0.15`; tighten to `0.09–0.18` once `valMAE <= 0.06`). **Never use `--boundary-scale > 1.0`**: scaling a frozen boundary NNUE upward structurally incentivizes the Bellman `max` to leap out of the TB onto inflated frontier/OOD states (`bp5m_pl_lift` at `α = 1.40` cut `steps` `3.2×` and lost `-7.8k` / `-2.0%` TRT). Only bridge **downward** (`α <= 1.0`, from a higher-equilibrium model).
2. **No cold `PerLine` from `V = 0`**: Always warm up `PerPiece γ = 0.995` first (`r0` Hard MPI → `r1..r2` Soft MPI) until `E[V_pp(0)]` is near/above the target `PerLine` equilibrium (so bridging uses `α <= 1.0`), then run unscaled `PerLine` rounds; lift depressed fixed points honestly via TB capacity, never via `α > 1.0`.
3. **`!fitsKey -> 0.0` & no silent clamping**: Keep `>= 10`-hole continuation strictly `0.0` in solver & state gen; inspect unmasked `maxVBoard` (`holes == 0`, `maxV < theoreticalMax`) and NNB Soft-MC (`z <= 3.5`, healthy `<= 1.7`) after **every** round before chaining.
4. **State-set hygiene**: Pure `visits >= 2` only (never `--min-visits=1`), drop Round-0 seed after Round 0, pass `--merge=<prior> --merge-mode=compete` on same-cap rounds (`5M → 5M`, `15M → 15M`) and `--merge-mode=pin` when growing (`5M → 15M`). Watch `sibFillers` (`--games=1200000 --sibling-min-visits=60` gave `sibFillers = 0` at `5M`; use `--sibling-min-visits=0` on multi-pass growth rounds).
5. **NNUE hygiene & OOD health gate**: Warm-started `128×64`, active danger-zone rollouts, `hasRankingSignal` pure-terminal (`0.0`) supervision, no `0.0` labels on stranded `fitsKey == true` OUT boards, and never pass an unscaled higher-value `--guide-nn` when distilling a downward-bridged TB. **Post-training gate:** verify high-stack OOD probes decay monotonically (`clean_H12 > clean_H14 >= clean_H16`, near/below `0`). *(Note: controlled `bp5m_pl95_r2_deps50` A/B proved raising `--danger-eps` `0.35 → 0.50` fixes `H16` monotonicity without raising `H >= 12` volume [faster danger topouts], and `r1.nn`'s `+4k–6k` Hybrid gain came from its survival-biased out-of-TB/terminal-heavy training mix rather than `H16` monotonicity alone.)*
6. **Strict zero-edit isolation, seeds & macOS sleep**: Put **all** new code in `experimental/das_tablebase/nnb/` with dedicated binaries (`./build/*_nnb_20row`, `./build/nnb_tb_test`) that `#include` existing `experimental/das_tablebase/*.hpp` headers **read-only**. Keep `git diff --stat -- src/ experimental/four_row_tablebase/ experimental/das_tablebase/*.hpp experimental/das_tablebase/*.cpp` **completely empty** so ongoing main 20-row work is 100% unaffected. Store data in gitignored `experimental/das_tablebase/data/l19_nnb/`. Disjoint seeds: train `10,000,000+`, val `30,000,000`, held-out `700,000` (untouched until final gate). Wrap chained shell runs in `caffeinate -ims zsh -c '...'` (and use a bounded session-level `caffeinate -ims -t <secs>` during unattended multi-round macOS runs to prevent inter-round idle sleeps).

---

## 1. Locked Technical Design Decisions

### 1.1 Physics & Scope (Level 19 Only, 10 Hz Pure DAS, No Mid-Air Adjustments)
- **Player model ("NNB" = no mid-air adjustments):** The player has the full spawn delay to see and plan the current piece `c` before it begins falling, commits to a single placement for `c` without mid-air adjustments when the next piece `n` appears, and plays pure 10 Hz DAS without quicktaps. There is no reaction-time concept, no phantom adjustment tree, and no DAS bucket state — full 10 Hz reachability (`findPlacements10Hz` in `core_20row.hpp`, `133 ns/call`) is the exact target physics.
- **Level / horizon**: Stationary Level 19 (`gravity = 2`), `100`-line stationary evaluation cap (matching Phase 2A/2B), plus uncapped (`maxLines = 0`) diagnostics.
- **Capacity scaling**:
  - `1M` proved too small (`Soft-MC steps ~ 23`, heavy margin drag).
  - **`5M` (completed on 10-core 16 GB laptop):** `PolicyActionStore20` (`7` actions/board, NOT `49`) = `140 MB` RAM; `.nnb.tb.bin` = `210 MB` (`44 B/board`, `SRTBN002`); `.states.bin` = `76 MB` (`SRSTV002`); `.nn.bin` = `171 KB` (`SRNNN002`); total solve RAM `~1.0 GB`; `~15–20 min/round`.
  - **`15M–30M` (Phase NNB-4 target on faster machine):** `15M` = `660 MB` TB, `~3.2 GB` solver RAM; `30M` = `1.32 GB` TB, `~6.4 GB` solver RAM (use `--policy-cache=ram` with `>= 32 GB` RAM or `--policy-cache=disk` on `16 GB`).

### 1.2 Exact Bellman Equations (`V(b, prev)` Current Production vs. Retired `V(b)` / `V(b, cur)`)
All NNB modes commit to a placement for current piece `c` without adjusting for the next piece `n`:

1. **Locked Production Model — Exact NES-RNG `V(b, prev)` (`--mode=piece --rng=nes`, `SRTBN002`/`SRNNN002`):**
   Stores value indexed by the **previous** piece `prev` placed to reach board `b` (exact algebraic bijection $V_{\text{prev}}(b, \text{prev}) = \sum_c P_{\text{NES}}(c \mid \text{prev})\, V_{\text{cur}}(b, c)$):
   $$V_{\text{prev}}(b, \text{prev}) = \sum_{c=0}^{6} P_{\text{NES}}(c \mid \text{prev}) \max_{a \in \text{Moves}(b, c)} \Big[\, r(\text{lc}_a) + \delta(\text{lc}_a)\, V_{\text{prev}}(b'_a, c) \,\Big]$$
   - **Why `V(b, prev)` decisively beat legacy `V(b, cur)`:** Identical optimal policy and exact NES anti-repeat (`4/64` repeat vs. `10/64` non-repeat; on a Tetris-ready board `V_prev(b, I) < V_prev(b, Z)`), but **`10.7×` smoother targets** (`bc5m_pp_r3` spread: `V_cur` `mean=1.958, p50=2.056, p90=2.974` vs. `V_prev` `mean=0.184, p50=0.193, p90=0.279`), **single-float** TB child lookup `V_prev(b'_a, c)`, **single-row** NNUE inference (`forwardFeaturesSlot`, `1.8–1.9×` faster), and **`-51%` NNUE `valMAE`** (`0.1605 → 0.0779`).
   - Soft-boundary payoff for out-of-TB `fitsKey == true` child `b'_a` after placing `c`:
     $$\text{cont}_{\text{NN}}(b'_a, c) = \max\!\big(0,\; \alpha \cdot \max(0, \hat{V}_{\text{NN}}(b'_a, c)) - m\big), \quad \alpha \le 1.0$$
   - Empty-board headline metric (stationary opening): $E[V(0)] = \sum_{p=0}^{6} \pi_{\text{NES}}(p)\, V_{\text{prev}}(0, p)$ (identical to $\sum_c \pi_{\text{NES}}(c)\, V_{\text{cur}}(0, c)$ since $\pi_{\text{NES}} P_{\text{NES}} = \pi_{\text{NES}}$).
   - Lossless conversion from legacy `SRTBN001` `V(b, cur)` → `SRTBN002` `V(b, prev)` via `--convert-vcur-to-vprev`: $V_{\text{prev}}(b, p) = (10 \sum_c V_{\text{cur}}(b, c) - 6 V_{\text{cur}}(b, p)) / 64$.

2. **Historical Baselines (Phases NNB-2 & early NNB-3):**
   - **Naive Scalar `V(b)` (`--mode=scalar --rng=uniform`, `valuesPerBoard == 1`, `20 B/board`):** $V(b) = \frac{1}{7} \sum_c \max_a [r + \delta V(b'_a)]$. Validated pipeline through `vb5m_pp_r5` (`221.3k` NES); retired after proving `V(b, prev)` NES is strictly superior.
   - **Legacy `V(b, cur)` (`SRTBN001`/`SRNNN001`, retired after `bc5m_pp_r4`):** Indexed by current piece `c`, requiring a 7-element $P_{\text{NES}}(n \mid c)$ dot product on every child lookup and suffering `~2.1`-Tetris per-board target cliffs that doubled NNUE `valMAE`.

### 1.3 Zero-Edit Isolation, Binary Formats & Boundary Validation
All new headers and CLIs live in **`experimental/das_tablebase/nnb/`** and `#include` existing `../board_key.hpp`, `../core_20row.hpp`, `../tablebase_io_20row.hpp`, `../solver_20row.hpp`, `../nnue_20row.hpp`, `../state_gen_20row.hpp`, and `../eval_adapter.hpp` strictly **read-only** — zero lines changed in any existing `.hpp` or `.cpp` file, and separate `./build/*_nnb_20row` binaries so active main-project workflows are never touched.

- **Tablebase (`experimental/das_tablebase/nnb/nnb_io_20row.hpp`, current magic `SRTBN002`; rejects legacy `SRTBN001`):**
  - Header `NnbTablebaseHeader` (`magic = "SRTBN002"`, `numBoards`, `K16-Opt2c` geometry, `rngMode`, `level`, `discountMode`, `valuesPerBoard ∈ {1, 7}`, `gamma`, `emptyBoardValue`, `bellmanResidual`).
  - Native compact records: **`20 B/board`** (`16 B` `BoardKey` + `1 float`) for `V(b)` and **`44 B/board`** (`16 B` `BoardKey` + `7 floats`) for `V(b, prev)`, reusing `FlatBoardIndex` and `SRSTV002` `.states.bin` read-only from `../tablebase_io_20row.hpp`.
  - **Cross-contamination safety:** Every existing Next-Box / `V_RT` / FH binary rejects `SRTBN002` on byte-0 magic check; all NNB binaries strictly require `SRTBN002` (except `--convert-vcur-to-vprev`, which accepts `SRTBN001` input only) and enforce `valuesPerBoard == outDim`.
- **NNUE (`experimental/das_tablebase/nnb/nnb_nnue_20row.hpp`, current magic `SRNNN002`; rejects legacy `SRNNN001`):**
  - `NnbDasNet` (`magic = "SRNNN002"`, `outDim ∈ {1, 7}`), reusing `extractNnFeatures20` (272 inputs, `featureVersion = 2`) and `detail::dotProduct4` / `detail::huberLossAndGrad` read-only from `../nnue_20row.hpp`, plus `forwardFeaturesSlot` for fast single-slot `V(b, prev)` evaluation.
  - **NNB 4-part multi-task NNUE loss (`nnb_nnue_20row.hpp`):**
    - Same `128×64` (`~171 KB`), `huberDelta = 0.5`, `T = 0.35`, `rankWeight = 4.0`, `childValWeight = 1.0`, `--val-weight=2.0` (counteracting `1/7` per-output parent gradient dilution for `outDim = 7`), active danger-zone rollouts (`20%–35%`), and `hasRankingSignal` pure-terminal (`0.0`) supervision.
    - **Direct single-slot child & ranking supervision (`V(b, prev)`):** For candidate move `m` placing current piece `c` to child `b'_m`, both child-value Huber and Boltzmann ranking CE use single output slot `out[c]` directly (aligning all 4 loss terms on the same smooth `V(b, prev)` target; verified via 6-block central finite-difference gradient test in `nnb_tb_test.cpp`).
    - **Top-out & out-of-TB child labeling (Section 0):** For `b'` in-TB, target is `V_tb(b', c)`. For `b'` out-of-TB, supervise `0.0` strictly when `!anyPieceCanSpawn(b')` (guaranteed top-out) or `!fitsKey(b')` (`>= 10` holes); never assign `0.0` to stranded `fitsKey == true` playable OUT boards.

### 1.4 Historical Seed Progression
- Generated shared neutral `1M` pure `visits >= 2` seed (`seed_1m.states.bin`, `eval1ply` `ε=0.10`, `12.8s`) for the `1M` `V(b)` pilot, then pivoted to `5M` seeding `vb5m_pp_r0` read-only from main-project `data/l19/r5.states.bin` → `vb5m_pp_r5.states.bin` (`89.5%` NES hit) → `bc5m_pp_r1..r4` → `bp5m_pp_r5` → `bp5m_pl_r2..r3` → `bp5m_pl95_r2.states.bin` (`0` sibFillers, `100%` genuine on-policy `visits >= 2`).

### 1.5 Runtime Move Selection Configurations & Evaluation Metrics (`benchmark_nnb_20row`)
All runtime search modes live in `chooseHybridNnbMove20` (`nnb_nnue_20row.hpp`) and require zero TB/NNUE format changes:

- **1-Ply Hybrid (default, `--allout-ply2-top-k=0`, `--out-margin=F`):**
  - In-TB child `b'`: `r + δ · V_tb(b', c)` (single float lookup).
  - Mixed IN/OUT turn: OUT child priced at `r + δ · max(0, estCont − outMargin)` (in-TB wins ties; tune runtime `--out-margin` separately from solver margin — `0.05` is optimal when `valMAE <= 0.05`).
  - `allOut` turn (`0` in-TB children): rank raw `r + δ · estCont` without margin/clamping (`~0.05 ms/mv` 1T).
- **Standalone NNUE (`--nn` only, zero TB):** Evaluates every placement via raw 1-ply `r + δ · V_nn(b', c)` (`171 KB` model; optional `--project-scalar-nn` averages across $\pi_{\text{NES}}$).
- **Stage 1 — 2-Ply Expectimax on `allOut` Turns (`--allout-ply2-top-k=K|all`, implemented in `benchmark_nnb_20row` & `generate_nnb_20row`):**
  - Fires **only** when `allOut == true` (`0` in-TB ply-1 children; skipped on `explore` steps and `expandCoreSiblingsNnb20` in `generate_nnb_20row`).
  - Ranks ply-1 placements by 1-ply `qAllOut` and expands the top `K` (or `all` = `MAX_PLACEMENTS`) moves over all `7` next pieces `n` weighted by $P_{\text{NES}}(n \mid c)$ (`~6–8 ms` 1T per `allOut` turn at `all`; amortized `0.03–0.04 ms/mv` 8T wall at `top-6`, `0.10–0.15 ms/mv` at `all`).
  - Ply-2 replies check the TB first (mixed IN/OUT at ply 2 applies `outMargin`; all-OUT ply-2 ranks raw) and set `ply2HasTbBranch = true` iff at least one next-piece branch of the chosen ply-1 move hit the TB.
  - Perf contract: outlined `detail::refineAllOutMovePly2Impl<EnablePly3>` (`DAS_NN_NOINLINE`), `< 4 KB` stack frame (`960 B` total when `EnablePly3 == false`, `2,880 B` when `true`), zero `___chkstk_darwin`, zero heap allocations (`std::partial_sort` on fixed stack arrays).
- **Stage 2 — Selective 3-Ply Beam on `allOut` Ply-2 Misses (`--allout-ply3-beam=K1xK2`, implemented in `nnb_nnue_20row.hpp` & `benchmark_nnb_20row`):**
  - **Two-stage iterative deepening & trigger:** Runs strictly *after* Stage 1 (`--allout-ply2-top-k` must be `> 0`; CLI rejects `--allout-ply3-beam` when `--allout-ply2-top-k=0` or when `K1 > allOutPly2TopK`). Triggers **only** on double-miss turns where `allOut == true && !ply2HasTbBranch` (`~5.5%` of moves on `bp5m_pl95_r2`, projected `~1.5%–2%` at `15M`; zero cost on all other turns).
  - **Score reuse (no redundant 2-ply pass):** Selects the top `K1` (`<= MAX_PLY3_BEAM_K1 = 32`) ply-1 moves using Stage 1's **already-computed Depth-2 expectimax scores** via strict weak ordering (`insertTopK20`), pinning Stage 1's exact winner at slot `0`.
  - **Ply-2 beam (`K2`) & unpruned Ply-3 leaves:** For each of the `K1` ply-1 boards `b1` and each of the `7` next pieces `n` (weighted by $P_{\text{NES}}(n \mid c)$), screens all `M` legal replies via 1-ply NNUE and expands only the top `K2` (`<= MAX_PLY3_BEAM_K2 = 32`, skipping the screen buffer when `M <= K2`) ply-2 boards `b2`. Each `b2` evaluates full **unpruned** 1-ply expectimax over all `7` third pieces `n2` (weighted by $P_{\text{NES}}(n_2 \mid n)$) × all `M` legal placements `b3` (TB lookup first to find 3-move digs back into the TB, NNUE fallback otherwise).
  - **Complexity & latency:** Each ply-1 move evaluates $7 \cdot K_2 \cdot 7 \cdot M$ ply-3 leaves (`+ 7·M` ply-2 screens); full turn evaluates $K_1 \cdot 49 \cdot K_2 \cdot M$ leaves (`15,680` at `4×4, M=20` vs. `392,000` exhaustive — `25×` reduction). Measured `7T` wall latency on `bp5m_pl95_r2` (`5.5%` trigger): `0.506–0.593 ms/mv` (`4×4`/`3×5`/`8×2`/`6×3`).
  - **Asymmetric ranker nuance & beam-shape sweep:** Because `K1` is ranked by Stage 1's 2-ply expectimax while `K2` is ranked only by noisy 1-ply NNUE, compare equal-cost shapes (`8×2`, `6×3`, `4×4`, `3×5`) on full `2,000g` paired benchmarks at `15M`.
  - **Perf & test contract (verified):** Outlined `DAS_NN_NOINLINE` `detail::refineAllOutMovePly3Beam` (`2,432 B` frame, zero `___chkstk_darwin`, zero heap allocs, all register args via `HybridSearchCtx20`), default off (`0x0`), strict unsigned CLI validation (`nnb_cli_utils.hpp`), and full unit tests in `nnb_tb_test.cpp` (Test 6).
- **Deferred / Not Needed Runtime Modes:** `2-ply OUT->TB2` on mixed turns and `2-ply EVERY move` (Step 3C forensics showed `2-ply allOut` already captures `~92%` of full 2-ply gain at `~10×` lower cost).
- **Standard validation suite (`2,000` paired games, `seed = 30,000,000`, `1009ULL` per-game PRNG stride, L19 `100l` cap + uncapped `maxLines = 0`):**
  - Report Hybrid 1-ply, 2-ply `top-6`, 2-ply `all`, 3-ply `allOut-miss`, Uncapped 1-ply, and Standalone 171 KB NNUE (`Mean ± SE`, `Median / p90 / Max`, `Goal (100l)`, `Mean Lines`, `TRT`, `TB Hit %`, `allOut %`, `ply2AnyTB2 %`, `ply3 %`, `avgMaxH`, `Wall ms/mv`, and `empPerLine975` / `empPerLine985`).
  - Keep held-out **`seed = 700,000`** strictly untouched until the final Phase NNB-4 gate.

---

## 2. Phased Execution Plan

### Phase NNB-0: Zero-Edit Isolated Implementation & Unit Verification Gate
Build all NNB primitives and CLIs inside **`experimental/das_tablebase/nnb/`** (`#include`-ing parent headers read-only; zero edits to any existing `.hpp`/`.cpp` file).

- [x] **Format & I/O (`nnb/nnb_io_20row.hpp`):**
  - Implement `SRTBN001` (`NnbTablebaseHeaderV1`, `MappedNnbTablebase`, `IndexedNnbTablebase`, `writeNnbTablebaseV1`) supporting native `20 B/board` (`valuesPerBoard == 1`) and `44 B/board` (`valuesPerBoard == 7`), reusing `FlatBoardIndex` and `SRSTV002` read-only from `../tablebase_io_20row.hpp`, with full overflow/hostile-file validation and atomic write guards.
- [x] **NNB Soft-Boundary MPI Solver (`nnb/nnb_solver_20row.hpp`, `nnb/solve_nnb_20row.cpp` → `./build/solve_nnb_20row`):**
  - Implement `solve20NnbMPI` (`--mode=scalar|piece`, `--boundary-scale=F`, `--init`, `PolicyActionStore20` & `bestOutStore` with `wordsPerBoard = 7`, `!fitsKey -> 0.0` gate, unmasked `maxVBoard` check, and exact NNB Soft-MC verifier `evaluateSoftBoundaryMcNnb20`).
  - Support `--project-scalar-from=NNB_PIECE_TB` to emit exact projected scalar $\bar{V}_{\text{NES}}(b) = \sum_c \pi_{\text{NES}}(c)\, V_{\text{NNB}}(b, c)$ as a `valuesPerBoard == 1` `SRTBN001` tablebase.
- [x] **NNB NNUE Distillation & Training (`nnb/nnb_nnue_20row.hpp`, `nnb/train_nn_nnb_20row.cpp` → `./build/train_nn_nnb_20row`):**
  - Implement `NnbDasNet` (`SRNNN001`, `outDim ∈ {1, 7}`), `sampleDistillDatasetNnb20` (greedy + `25%` recovery + `15%`–`20%` danger-zone rollouts, `hasRankingSignal` pure-terminal `0.0` supervision), and `trainNnbDasNet` (reusing `extractNnFeatures20`, `detail::dotProduct4`, `detail::huberLossAndGrad`, `PersistentWorkerPool` read-only; `P_NES(n | c)` linear-combination forward/backward for `outDim = 7`).
- [x] **NNB State Generation & Benchmark (`nnb/nnb_eval_20row.hpp`, `nnb/generate_nnb_20row.cpp` → `./build/generate_nnb_20row`, `nnb/benchmark_nnb_20row.cpp` → `./build/benchmark_nnb_20row`):**
  - Implement `chooseEval1PlyMove10Hz` in `nnb_eval_20row.hpp` (including `../eval_adapter.hpp` read-only).
  - Implement `generate_nnb_20row` (`--seed-eval-nnb` + on-policy NNB TB+NNUE rollouts, `ShardedVisitCounter20` & `LiveStateGenProgress20` reused read-only, `--merge-mode=pin|compete`, `nn-error` eviction, core sibling expansion, save-on-fail `--min-boards`).
  - Implement `benchmark_nnb_20row` (`--agent=eval1ply` and `--agent=tbnn-nnb`, supporting Hybrid TB+NNUE, Standalone NNUE, and `--project-scalar-nn` for the Phase NNB-4 ablation, plus `empPerLine975` reporting).
- [x] **Unit Tests & Mandatory 3-Reviewer Sign-Off (`nnb/nnb_tb_test.cpp` → `./build/nnb_tb_test`):**
  - All 5 suites passed (`10,225` assertions), `npm run cpp_test_unit` (`80/80`), `npm run precompute_static_lint` (`0` warnings), zero-edit isolation verified.
  - **3-Reviewer Sign-Off:** Logic (`PASS` after re-verification of H1–H3/M1–M5/L1–L6 fixes), Perf & Scale (`PASS WITH FIXES`, all H1–H4/M1–M6/L1–L3 fixed), Readability (`PASS WITH FIXES`, all M1–M4/L1–L4 fixed).

---

### Phase NNB-1: Baselines & Shared Neutral 1M Seed (`~2 min`)
- [x] Benchmark production StackRabbit **`eval1ply`** via `./build/benchmark_nnb_20row` on Stationary L19 (`2,000g`, `seed = 30,000,000`, `100l` cap, independent `1009ULL` streams): **NES** `98,880.8 ± 2,122.5` (`Goal=2.85%`, `Lines=28.17`, `TRT=50.36%`), **Uniform** `77,481.0 ± 1,756.9` (`Goal=1.40%`, `Lines=23.34`, `TRT=46.67%`).
- [x] Generate shared neutral 1M pure `visits >= 2` seed (`data/l19_nnb/seed_1m.states.bin`, `seed = 10,000,000`, `12.81s`, `320,917` games, exact `1,000,000` boards, `avgMaxH=7.12`, `H>=10=11.2%`, `withHoles=15.4%`).
- [x] Run `250k` micro-benchmark of `./build/solve_nnb_20row`: Scalar `3.63s` (`8` outer), Piece `5.03s` (`11` outer), healthy `0`-hole Tetris `maxVBoard`s.

---

### Phase NNB-2: Naive Scalar `V(b)` Exploration (`1M` Pilot + `5M` Scale-Up — Stopped After `vb5m_pp_r5` to Pivot to `V(b, c)`)

#### 2.1 `1M` Pilot Results (`vb_pp_r0..r3` + `vb_pl_r1`, Stopped After Diagnosing `1M` Horizon Bottleneck)
*(Note: `1M` benchmarks below were recorded before the `1009ULL` per-game PRNG stride fix; exact relative trends & solver `E[V(0)]` values are unaffected since MPI is deterministic.)*

| Round (`1M` Scalar Uniform) | Mode / Margin | `E[V(0)]` | `maxV` (`maxVBoard`) | Soft-MC `steps` | `valMAE` / `top1` | Uniform `100l` Score | NES `100l` Score | NES Goal / TB Hit |
|---|---|---:|---|---:|---|---:|---:|---|
| `vb_pp_r0` | Hard `V=0` on `seed_1m` | `0.4506` | `1.337` (`H=9, 0h`) | `17.6` | `0.0323` / `92.1%` | `~60.0k` *(500g)* | — | — / `55.0%` *(Uni)* |
| `vb_pp_r1` | Soft `m=0.20` (on-policy `1M`) | `0.6720` | `1.627` (`H=9, 0h`) | `21.7` | `0.0418` / `91.2%` | — | — | — |
| `vb_pp_r2` | Soft `m=0.18` (`compete`) | `0.8006` | `1.794` (`H=9, 0h`) | `22.8` | `0.0390` / `91.8%` | `88,703 ± 1,914` | `98,338 ± 2,014` | `2.65%` / `69.4%` |
| `vb_pp_r3` | Soft `m=0.15` (`compete`) | `0.9282` | `1.963` (`H=9, 0h`) | `23.6` | `0.0398` / `91.6%` | `102,625 ± 2,093` | `114,312 ± 2,242` | `5.40%` / `71.4%` |
| `vb_pl_r1` *(early bridge check)* | `PerLine 0.975`, `α=2.945`, `m=0.45` | `1.8960` | `4.287` (`H=9, 0h`) | `14.1` | `0.0529` / `92.7%` | `104,301 ± 2,134` | `119,077 ± 2,321` | `8.35%` / `65.2%` |

- **Takeaway from `1M`:** At `1M` boards, in-TB run length stalled at `~23` pieces (`0.995^23 = 0.89`), so even a conservative `m = 0.15` exit margin depressed the `PerPiece` fixed point by `~1.35` Tetrises and limited per-round climbs to `+0.13`. Pivoted to **`5M` boards** reusing main-project `experimental/das_tablebase/data/l19/r5.states.bin` read-only for Round 0.

#### 2.2 `5M` Scalar `V(b)` Results (`vb5m_pp_r0..r5`, Clean Independent `1009ULL` `2,000g` `seed = 30,000,000`)

| Round (`5M` Scalar Uniform `PerPiece 0.995`) | State-Gen (`sibFillers`) | Solver Margin | `E[V_pp(0)]` | `maxV` (`maxVBoard`) | Soft-MC `z` (`steps`) | `valMAE` / `top1` | Uniform `100l` Score | NES `100l` Score | NES Goal (`100l`) | NES TRT / TB Hit |
|---|---|---|---:|---|---|---|---:|---:|---:|---|
| `eval1ply` (`aggro` baseline) | — | — | — | — | — | — | `77,481 ± 1,757` | `98,881 ± 2,123` | `2.85%` | `50.4%` / — |
| `vb5m_pp_r0` | `r5.states.bin` (`5M` RO) | Hard `V=0` | `0.6142` | `1.673` (`H=10, 0h`) | `1.55` (`23.1`)* | `0.0327` / `91.7%` | — | — | — | — |
| `vb5m_pp_r1` | `600k`g (`2.05M` sib) | Soft `m=0.15` | `1.3690` | `2.480` (`H=11, 0h`) | — (`42.1`)* | `0.0534` / `90.8%` | `111,388 ± 2,196` | `152,421 ± 2,644` | `16.30%` | `45.3%` / `83.8%` |
| `vb5m_pp_r2` | `400k`g (`2.59M` sib) | Soft `m=0.20` | `1.6309` | `2.764` (`H=11, 0h`) | `1.21` (`40.4`) | `0.0518` / `90.9%` | `129,690 ± 2,414` | `173,580 ± 2,749` | `23.95%` | `45.3%` / `85.8%` |
| `vb5m_pp_r3` | `400k`g `ε=0.06` (`3.20M` sib) | Soft `m=0.18` | `1.9321` | `3.114` (`H=11, 0h`) | `1.59` (`45.7`) | `0.0539` / `91.5%` | `142,655 ± 2,521` | `193,781 ± 2,796` | `30.40%` | `45.5%` / `87.4%` |
| `vb5m_pp_r4` | `400k`g `ε=0.06` (`3.18M` sib) | Soft `m=0.18` | `1.9839` | `3.172` (`H=11, 0h`) | `0.90` (`34.7`) | `0.0485` / `92.3%` | `162,678 ± 2,613` | `208,373 ± 2,799` | `35.90%` | `45.5%` / `85.8%` |
| **`vb5m_pp_r5`** | **`1.2M`g `sibMin=20` (`487k` sib)** | **Soft `m=0.15`** | **`2.4262`** | **`3.640` (`H=12, 0h`)** | **`1.18` (`53.3`)** | **`0.0539` / `90.7%`** | **`166,772 ± 2,642`** | **`221,277 ± 2,804`** | **`41.50%`** | **`45.8%` / `89.5%`** |
| `vb5m_pp_r5` *(Standalone NNUE)* | `171 KB`, zero TB | — | — | — | — | — | — | `199,603 ± 2,712` | `34.10%` | `43.9%` / — |

*\*`r0`/`r1` Soft-MC ran before the `1009ULL` PRNG fix; all `r2..r5` Soft-MC & all `r1..r5` benchmark rows use true independent `1009ULL` streams. Uncapped Uniform `vb5m_pp_r5` reached `218,389 ± 5,056` (`max = 1,744,400`, `empPerLine975 [uncapped] = 3.3584`).*

- [x] `vb5m_pp_r0..r5` completed and saved as clean stopping point (`vb5m_pp_r5.states.bin` provides an `89.5%`-NES-hit `5M` NNB seed for Phase NNB-3 `V(b, c)`).

#### Key Learnings From `V(b)` Exploration (Applied Directly to `5M V(b, c)`)
1. **`1M` boards is too small for NNB `PerPiece γ = 0.995` bootstrapping; `5M` is the sweet spot.** At `1M`, Soft-MC `steps` stalled around `~23` (`0.995^23 = 0.89`), so even `m = 0.15` pulled the fixed point down `~1.35` Tetrises and capped each round's gain at `+0.13`. At `5M` (`~12 min/round`), `steps` hit `53.3`, NES TB Hit hit `89.5%`, and NES `100l` score reached `221.3k` (`2.24× eval1ply`) even *before* `PerLine`!
2. **Watch `sibFillers` on `--merge-mode=compete` rounds (`--sibling-min-visits=20` + `--games=1200000` is critical at `5M`).** With `--sibling-min-visits=4` and `400k` games, 1-ply core-sibling fillers (`TIER_SIBLING`, `visits < 2`) flooded `3.2M / 5M` (`64%`) of the state set, capping `steps` at `35–45`. Raising `--sibling-min-visits=20` and running `1.2M` games (`76.7M` moves) cut `sibFillers` to `487k` (`90%+` genuinely visited `visits >= 2` NNB boards), immediately jumping `steps` `34.7 → 53.3` (`+54%`), `E[V_pp(0)]` `1.98 → 2.43` (`+22%`), and NES TB Hit to `89.5%`.
3. **NNB L19 needs gentler exploration (`--epsilon=0.06`, not `0.12`).** Without mid-air adjustments on gravity-2 Level 19, `ε = 0.12` cut rollout length in half (`~70 → 32` moves) and drove holes above `30%`; `ε = 0.06` raised `inK16` to `91.8%` and produced much deeper, cleaner trajectories.
4. **NES RNG is dramatically easier than Uniform `1/7` for NNB (+`28%–33%` score gap).** Even for `eval1ply`, NES beats Uniform `98.9k` vs. `77.5k`; for `vb5m_pp_r5`, NES beats Uniform `221.3k` (`41.5%` goal) vs. `166.8k` (`24.0%` goal). Training `V(b, c)` directly on NES RNG should therefore have higher survival, longer in-TB runs, and faster `E[V(0)]` convergence than Uniform `V(b)` did.
5. **Reusing `vb5m_pp_r5.states.bin` gives `V(b, c)` a massive head start.** Starting `V(b)` Round 0 on Next-Box `r5.states.bin` yielded only `67.6%` hit / `E[V(0)] = 0.61` because Next-Box avoids boards that NNB must handle; starting `bc5m_pp_r0` on `vb5m_pp_r5.states.bin` starts immediately at `~89.5%` NES TB Hit.
6. **Bug caught & fixed: per-game PRNG stride.** Seeding games with `seed + g * 0x9E3779B97F4A7C15ULL` matched `splitmix64`'s internal step increment, correlating adjacent games and inflating Soft-MC `z`. Switching all 5 NNB sites to `seed + g * 1009ULL` (matching parent `experimental/das_tablebase/`) restored clean unbiased Soft-MC (`z = 0.90–1.59`) and independent benchmark SEs.
7. **`PerPiece γ = 0.995` caps NNB `TRT` around `~45%–46%` (matching main 20-row `Discovery 3`).** Even standalone 171 KB NNUE `vb5m_pp_r5.nn.bin` already hits `199.6k` NES (`2.0× eval1ply`), confirming the 4-part multi-task NNB NNUE distills cleanly (`valMAE ~ 0.05`, `top1 ~ 91%`, monotonic OOD probes); reaching the `350k–400k` NES `100l` target will come from bridging a mature `V(b, c)` `PerPiece` model into `PerLine γ = 0.975` to push `TRT` from `~45%` toward `70%–85%`.

---

### Phase NNB-3: Exact NES `V(b, cur)` → `V(b, prev)` Flywheel & `PerLine γ` Sweep (`5M` cap, Target `350k–400k` NES @ `100l`)
Pivoted directly to **`5M` exact NES** (`data/l19_nnb/bc5m_*` → `bp5m_*`, `--mode=piece --rng=nes`, `44 B/board`, `~1.0 GB` RAM, `~13–20 min/round`), seeding Round 0 directly from **`vb5m_pp_r5.states.bin`** (`89.5%` NES TB hit, only `487k` `sibFillers`) and keeping `--games=1200000 --epsilon=0.06` (`sibMin = 20 → 60`, reaching `sibFillers = 0`) on state-gen rounds so `96%–100%` of slots remain genuinely visited (`visits >= 2`) NNB boards.

#### Step 3A — Round-by-Round Training Log (`bc5m_pp_r0` → `bp5m_pl935_r1`)
- [x] **Round 0 (`bc5m_pp_r0`)**: Hard MPI (`V = 0`) on `vb5m_pp_r5.states.bin` (`5M`), `γ = 0.995 [piece]`, `--mode=piece --rng=nes` → `338.9s` (`18` outer, `residual = 1.44e-6`), **`E[V_pp(0)] = 2.4414`**, `maxV = 4.4263` (`piece=I, H=11, holes=0`), Soft-MC **`z = 0.32 PASS` (`steps = 73.76`!)**, `128×64` `outDim = 7` NNUE (`157.0s`, `valMAE = 0.1918`, `top1 = 88.74%`, `p95 = +0.4519`, `OOD empty = 2.4540` / `spire = -0.5494`), `2,000g` (`m = 0.15`): **NES `173,202 ± 2,744`** (`Goal = 23.95%`, `TRT = 44.84%`, `TB Hit = 87.80%`), Uniform `124,140 ± 2,351`, Standalone NNUE NES `139,496 ± 2,581`. *(Note for `bc5m_pp_r1`: enforce Section 0 `--boundary-margin >= 0.60` since `bc5m_pp_r0.nn.bin` has `valMAE = 0.1918`.)*
- [x] **Round 1 (`bc5m_pp_r1`)**: State-gen (`900k`g, `212.4s`, `priorRetained=3.21M, new=1.79M, sibFillers=1.35M`) → Soft MPI (`485.8s`, `m=0.60`, `16` outer, `residual=2.49e-6`) → **`E[V_pp(0)] = 2.5969`**, `maxV = 4.5748` (`piece=I, H=12, holes=0`), Soft-MC **`z = 0.19 PASS` (`steps = 65.31`)** → warm `128×64` `outDim = 7` NNUE (`118.0s`, `valMAE = 0.1944`, `top1 = 89.42%`, `regret = 0.0116`, `p95 = +0.4874`, `OOD empty = 2.6036` / `spire = -0.3045`) → `2,000g` (`m = 0.25`): **NES `178,795 ± 2,757`** (`Goal = 25.65%`, `TRT = 44.75%`, `TB Hit = 87.99%`, uncapped NES `243,413 ± 5,652`, `empPerLine975 [uncapped] = 3.5558`), Uniform `132,083 ± 2,430`, Standalone NNUE NES `157,789 ± 2,616` (`+18.3k` over `r0`). *(Diagnosis: `m = 0.60` clipped frontier exits near `0.0`, keeping `bc5m_pp_r0`'s Hard-TB cliff alive (`spread_p50 = 2.06`, `+0.155` climb); testing `--val-weight=4.0` + warm LCB `--overest-weight=4.0` boundary net to safely tighten solver `m` without OOD blowup.)*
- [x] **Round 2 (`bc5m_pp_r2`)**: State-gen (`1.2M`g, `324.1s`, `67.4M` moves, `inK16=91.46%`, `priorRetained=3.01M, new=1.99M, sibFillers=1.15M`) → Soft MPI (`533.7s`, warm LCB4 boundary net `bc5m_pp_r1_lcb4.nn.bin` [`overest=24.7%, p95=+0.257`], `m=0.25`, `15` outer, `residual=1.93e-6`) → **`E[V_pp(0)] = 2.8557`** (`+0.259`), `maxV = 4.8408` (`piece=I, H=11, holes=0`), Soft-MC **`z = 1.70 PASS` (`steps = 66.33`)** → warm symmetric `128×64` `outDim = 7` NNUE (`--val-weight=4.0`, `129.2s`, `valMAE = 0.1699`, `top1 = 90.15%`, `regret = 0.0096`, `p95 = +0.3893`) + warm LCB4 (`85.5s`, `bias = -0.1165`, `overest = 24.2%`, `p90 = +0.1037`, `p95 = +0.2319`, `spire = -1.6544`) → `2,000g` (`m = 0.15`): **NES `189,928 ± 2,786`** (`+11.1k`, `Goal = 29.85%`, `TRT = 44.82%`, `TB Hit = 88.52%`, uncapped NES `266,580 ± 6,029`, `empPerLine975 [uncapped] = 3.6696`), Uniform `135,942 ± 2,485`, Standalone NNUE NES `164,438 ± 2,712`.
- [x] **Round 3 (`bc5m_pp_r3`)**: State-gen (`1.2M`g, `303.4s`, `68.5M` moves, `inK16=89.71%`, `priorRetained=3.34M, new=1.66M, sibFillers=757k`) → Soft MPI (`518.2s`, warm LCB4 `bc5m_pp_r2_lcb4.nn.bin`, `m=0.15`, `16` outer, `residual=2.93e-6`) → **`E[V_pp(0)] = 3.1115`** (`+0.256`), `maxV = 5.0909` (`piece=I, H=12, holes=0`), Soft-MC **`z = 0.70 PASS` (`steps = 68.56`)** → warm symmetric `128×64` `outDim = 7` NNUE (`--val-weight=4.0`, `132.3s`, **`valMAE = 0.1603`**, `Cal CLEAN MAE = 0.1295`, `top1 = 89.89%`, `regret = 0.0095`) + warm LCB4 (`88.5s`, `bias = -0.1153`, `overest = 24.4%`, `p90 = +0.1054`, `p95 = +0.2340`, `spire = -0.7009`) → `2,000g` (`m = 0.15`): **NES `198,493 ± 2,770`** (`+8.6k`, `Goal = 32.55%`, `Lines = 61.43`, `TRT = 44.54%`, `TB Hit = 88.71%`, **uncapped NES `295,438 ± 6,749`**, `max = 2,523,600`, `empPerLine975 [uncapped] = 3.8025`, `empPerLine985 [uncapped] = 5.2225`), Uniform `146,536 ± 2,567` (`+10.6k`), Standalone NNUE NES `172,944 ± 2,787` (`+8.5k`).
- [x] **Round 4 (`bc5m_pp_r4`)**: State-gen (`1.2M`g, `416.5s`, `73.1M` moves, `inK16=90.99%`, `priorRetained=3.28M, new=1.72M, sibFillers=673k`) → Soft MPI (`658.7s`, warm LCB4 `bc5m_pp_r3_lcb4.nn.bin`, `m=0.08`, `15` outer, `residual=2.80e-6`) → **`E[V_pp(0)] = 3.3774`** (`+0.266`), `maxV = 5.3624` (`piece=I, H=11, holes=0`), Soft-MC **`z = 1.12 PASS` (`steps = 67.65`)** → warm symmetric `128×64` `outDim = 7` NNUE (`--val-weight=4.0`, `valMAE = 0.1605`, **`top1 = 90.52%`**, **`regret = 0.0089`**) + warm LCB4 (`bias = -0.1071`, `overest = 24.5%`, `p95 = +0.2361`) → `2,000g` (`m = 0.15`): **NES `210,878 ± 2,808`** (`+12.4k`, **`Goal = 38.75%`**, `Lines = 64.89`, `TRT = 44.91%`, `TB Hit = 89.43%`, `allOut = 9.93%`, **uncapped NES `334,674 ± 7,464`**, `Lines = 102.80`, `max = 2,734,400`, `empPerLine975 [uncapped] = 3.9504`), Uniform `156,177 ± 2,604`, Standalone NNUE NES **`187,161 ± 2,804`** (`+14.2k`, `Goal = 27.10%`).
- [x] **2-Ply Expectimax on `allOut` Turns (`--allout-ply2-top-k=K|all`):** Implemented zero-alloc, `< 4 KB` stack `detail::refineAllOutMovePly2` in [nnb_nnue_20row.hpp](file:///Users/gregcannon/Documents/StackRabbit/experimental/das_tablebase/nnb/nnb_nnue_20row.hpp) + dynamic-scheduled [benchmark_nnb_20row.cpp](file:///Users/gregcannon/Documents/StackRabbit/experimental/das_tablebase/nnb/benchmark_nnb_20row.cpp) + `testAllOutPly2Expectimax` in [nnb_tb_test.cpp](file:///Users/gregcannon/Documents/StackRabbit/experimental/das_tablebase/nnb/nnb_tb_test.cpp). **Verified:** `nnb_tb_test` 6/6 (`27,261` assertions), `cpp_test_unit` 80/80, `precompute_static_lint` 0 warnings, zero edits outside `nnb/`. **3-Reviewer Sign-Off:** Logic (`PASS` on re-verification), Perf & Scale (`PASS` on re-verification, verified `0xa30`/`0x860` stack frames, zero `___chkstk_darwin`, zero heap allocs), Readability (`PASS WITH FIXES`, all fixed).
  - **`bc5m_pp_r4` (`PerPiece 0.995`, `TRT ≈ 44.5%`, `2,000g` paired NES `100l`, `seed = 30,000,000`, `m = 0.15`):**
    - `top-k = 0` (1-ply): `210,878 ± 2,808` (`Goal = 38.75%`, `Lines = 64.89`, `0.011 ms/mv`)
    - `top-k = 4`: `243,872 ± 2,605` (`+33.0k`, `Goal = 54.35%`, `Lines = 75.42`, `ply2AnyTB2 = 44.5%`, `0.042 ms/mv`)
    - `top-k = 6`: `249,794 ± 2,571` (`+38.9k`, `Goal = 57.60%`, `Lines = 77.17`, `ply2AnyTB2 = 46.1%`, `0.057 ms/mv`)
    - `top-k = 8`: `251,982 ± 2,538` (`+41.1k`, `Goal = 58.05%`, `Lines = 77.89`, `ply2AnyTB2 = 46.4%`, `0.073 ms/mv`)
    - `top-k = 12`: `254,470 ± 2,517` (`+43.6k`, `Goal = 59.25%`, `Lines = 78.69`, `ply2AnyTB2 = 47.2%`, `0.109 ms/mv`)
    - **`top-k = all`**: **`262,278 ± 2,439`** (**`+51.4k`**, **`Goal = 64.10%`** [`+25.4%`], `Lines = 81.32`, `ply2AnyTB2 = 49.8%`, `0.180 ms/mv`)
- [x] **`V(b, cur)` → `V(b, prev)` Migration (`SRTBN002` / `SRNNN002`) & Instant A/B on `bc5m_pp_r4`:** Migrated `NnbMode::Piece` to store/solve/distill $V_{\text{prev}}(b, \text{prev}) = \sum_c P(c \mid \text{prev}) \max_a [r + \delta V_{\text{prev}}(b', c)]$ with versioned magics `SRTBN002`/`SRNNN002` (rejecting legacy `SRTBN001`/`SRNNN001`), O(1)-RAM streaming `--convert-vcur-to-vprev`, single-float TB child lookup, and `forwardFeaturesSlot` single-row NNUE inference. **Verified:** `nnb_tb_test` 7/7 (`28,805` assertions, exact `< 1e-9` bijection `V_prev = P · V_cur`, `V_prev(tet, I) < V_prev(tet, Z)`), `precompute_static_lint` 0 warnings, zero edits outside `nnb/`. **3-Reviewer Sign-Off:** Logic (`PASS WITH FIXES`, 0 HIGH, all fixed), Perf & Scale (`PASS WITH FIXES`, 0 HIGH, all fixed; verified zero `___chkstk_darwin`), Readability (`PASS WITH FIXES`, all fixed).
  - **Lossless conversion `bc5m_pp_r4` (`SRTBN001`) → `bp5m_pp_r4` (`SRTBN002`):** `5,000,000` boards in `< 1s`, exact `E[V(0)] = 3.377353`.
  - **Cold 30-epoch `V(b, prev)` `128×64×7` NNUE (`bp5m_pp_r4.nn.bin`, `400k` dec, `vw=2.0`, `175s`):** **`valMAE = 0.0779`** (`-51%` vs `V(b, cur)`'s `0.1605`!), **`valRMSE = 0.1231`** (`-55%` vs `0.2731`!), `Cal CLEAN MAE = 0.0640` (`p95 = +0.1252`), `Cal MESSY MAE = 0.1247` (`p95 = +0.2628`, `-63%`!), strictly monotonic OOD probes (`empty=3.377 > H12=0.354 > H14=0.300 > H16=0.281 > 3h=0.040 > spire=-0.372`).
  - **Apples-to-apples `2,000g` paired NES `100l` (`seed = 30,000,000`, `m = 0.15`, identical `5M` TB):**
    - Hybrid 1-ply: **`216,201 ± 2,752`** (`+5.3k`, `Goal = 42.00%` [`+3.25%`], **`0.0056 ms/mv`** [`1.9×` faster])
    - Hybrid 2-ply `allOut` `top-6`: **`264,914 ± 2,354`** (**`+15.1k`**, **`Goal = 65.50%`** [`+7.9%`], **`0.0326 ms/mv`** [`1.8×` faster])
    - Hybrid 2-ply `allOut` `all`: **`269,751 ± 2,290`** (**`+7.5k`**, **`Goal = 69.00%`** [`+4.9%`], `Lines = 84.51`, **`0.1022 ms/mv`** [`1.8×` faster])
- [x] **Round 5 (`bp5m_pp_r5`, `V(b, prev)` `PerPiece γ = 0.995`):** State-gen (`1.2M`g, `441.2s`, `89.5M` moves, `inK16=94.64%`, `priorRetained=3.20M, new=1.80M, sibFillers=200k` [`96%` `visits >= 2`!]) → Soft MPI (`473.0s`, symmetric `bp5m_pp_r4.nn.bin`, `m=0.24 >= 3× valMAE`, `12` outer, `residual=4.72e-6`) → **`E[V_pp(0)] = 3.7393`** (**`+0.362`**), `maxV = 5.0328` (`prev=T, H=12, holes=0`), Soft-MC **`z = 0.55 PASS` (`steps = 71.98`)** → warm symmetric `128×64×7` NNUE (`121.0s`, **`valMAE = 0.0758`**, **`valRMSE = 0.1184`**, `top1 = 89.07%`, `regret = 0.0107`, `Cal CLEAN MAE = 0.0621`, `OOD empty=3.744 > H12=0.494 > H14=0.328 > H16=0.253 > 3h=0.056 > spire=-0.922`) → `2,000g` paired NES `100l` (`seed = 30,000,000`, `m = 0.15`):
  - **Hybrid 1-ply:** **`236,641 ± 2,669`** (`+20.4k`, **`Goal = 51.90%`**, `Lines = 73.81`, `TRT = 44.13%`, `TB Hit = 90.06%`, `0.0056 ms/mv`)
  - **Hybrid 2-ply `allOut` `top-6`:** **`273,728 ± 2,292`** (**`Goal = 71.85%`**, `Lines = 85.47`, `ply2AnyTB2 = 51.6%`, `0.032 ms/mv`)
  - **Hybrid 2-ply `allOut` `all`:** **`282,153 ± 2,144`** (**`Goal = 76.00%`**, `Lines = 88.09`, `ply2AnyTB2 = 52.3%`, `0.101 ms/mv`)
  - **Hybrid 1-ply Uncapped (`maxLines = 0`):** **`470,915 ± 10,415`** (`Lines = 146.18`, `max = 2,795,200`, **`empPerLine975 [uncapped] = 4.2752`**, `empPerLine985 [uncapped] = 6.1882`)
  - **Standalone 171 KB NNUE (1-ply):** **`203,457 ± 2,788`** (`+22.1k`, `Goal = 34.80%`)
- [x] **Round 1 (`bp5m_pl_r1`, 1-time `PerLine γ = 0.975` bridge on `bp5m_pp_r5.states.bin`):** Soft MPI (`421.1s`, `α = 1.1433`, `m = 0.28 >= 3× α·valMAE`, `10` outer, `residual = 2.01e-6`) → **`E[V_pl(0)] = 4.0402`**, `maxV = 5.1990 < 10.3829` (`prev=I, H=10, holes=0`), Soft-MC **`z = 0.20 PASS` (`steps = 24.12`, off-policy low-stack states)** → warm-scaled `128×64×7` NNUE (`103.7s`, **`valMAE = 0.0595`**, **`valRMSE = 0.0914`**, **`top1 = 90.10%`**, **`regret = 0.0070`**, `Cal CLEAN MAE = 0.0477`, `Cal MESSY MAE = 0.0827`, strictly monotonic OOD `empty=4.039 > H12=0.286 > H14=0.110 > H16=0.078 > 3h=0.010 > spire=-0.419`) → `2,000g` paired NES `100l` (`seed = 30,000,000`, `m = 0.15`):
  - **Hybrid 1-ply:** **`246,006 ± 2,632`** (`+9.4k`, `Goal = 54.10%`, `TRT = 44.91%`, `TB Hit = 86.22%`, `avgMaxH = 7.32`, `0.0053 ms/mv`)
  - **Hybrid 2-ply `allOut` `top-6`:** **`282,649 ± 2,214`** (`Goal = 72.90%`, `Lines = 86.95`, `ply2AnyTB2 = 58.8%`, `0.036 ms/mv`)
  - **Hybrid 2-ply `allOut` `all`:** **`288,621 ± 2,078`** (`Goal = 76.70%`, `Lines = 89.13`, `ply2AnyTB2 = 59.1%`, `0.114 ms/mv`)
  - **Hybrid 1-ply Uncapped (`maxLines = 0`):** **`524,288 ± 11,515`** (`Lines = 160.89`, `p90 = 1.27M`, `max = 2.82M`, `empPerLine975 = 4.4328`)
  - **Standalone 171 KB NNUE (1-ply):** **`225,868 ± 2,687`** (`+22.4k`, `Goal = 47.45%`)
- [x] **Round 2 (`bp5m_pl_r2`, first on-policy `PerLine γ = 0.975` round, `m = 0.18`):** State-gen (`1.2M`g, `677.1s`, `111.5M` moves, `inK16=95.25%`, `priorRetained=2.11M, new=2.89M, sibFillers=0` [`100%` `visits >= 2`!]) → Soft MPI (`498.2s`, unscaled `bp5m_pl_r1.nn.bin`, `m = 0.18 >= 3× 0.0595`, `12` outer, `residual = 9.19e-7`) → **`E[V_pl(0)] = 3.8611`**, `maxV = 4.5658 < 10.3829` (`prev=Z, H=12, holes=0`), Soft-MC **`z = 1.22 PASS` (`steps = 32.98`, `+37%`!)** → warm symmetric `128×64×7` NNUE (`105.4s`, **`valMAE = 0.0484`**, **`valRMSE = 0.0762`**, **`top1 = 90.44%`**, **`regret = 0.0053`**, `Cal CLEAN MAE = 0.0394` [`p95 = +0.0883`], `Cal MESSY MAE = 0.0664` [`p95 = +0.1490`], strictly monotonic OOD `empty=3.867 > H12=0.463 > H14=0.157 > H16=0.121 > 3h=0.063 > spire=-1.020`) → `2,000g` paired NES `100l` (`seed = 30,000,000`, `m = 0.15`):
  - **Hybrid 1-ply:** **`276,295 ± 2,672`** (**`+30.3k`**!), `Goal = 60.45%`, `Lines = 79.65`, **`TRT = 49.43%`** (`+4.5%`), `TB Hit = 88.42%`, `0.0066 ms/mv`
  - **Hybrid 2-ply `allOut` `top-6`:** **`309,466 ± 2,248`** (**`+26.8k`**, `Goal = 77.10%`, `Lines = 89.06`, `TRT = 49.51%`, `ply2AnyTB2 = 60.96%`, `0.042 ms/mv`)
  - **Hybrid 2-ply `allOut` `all`:** **`317,026 ± 2,075`** (**`+28.4k`**, **`Goal = 81.05%`**, `Lines = 91.35`, `med = 341.6k`, `p90 = 398.4k`, `ply2AnyTB2 = 61.17%`, `0.131 ms/mv`)
  - **Hybrid 1-ply Uncapped (`maxLines = 0`):** **`661,234 ± 14,120`** (**`+137k`**!, `Lines = 191.22`, `p90 = 1.56M`, `max = 2.95M`, **`empPerLine975 = 4.9119`**, `empPerLine985 = 7.2502`)
  - **Standalone 171 KB NNUE (1-ply):** **`254,020 ± 2,785`** (**`+28.2k`**!, `Goal = 52.15%`, `TRT = 47.94%`)
- [x] **Round 3 (`bp5m_pl_r3`, unscaled `PerLine γ = 0.975`, `m = 0.15`):** State-gen (`1.2M`g, `804.7s`, `124.5M` moves, `inK16=95.93%`, `rawUnique=39.85M`, `priorRetained=2.15M, new=2.85M, sibFillers=0`) → Soft MPI (`438.7s`, unscaled `bp5m_pl_r2.nn.bin`, `m = 0.15 >= 3× 0.0484`, `11` outer, `residual = 2.82e-6`) → **`E[V_pl(0)] = 3.8496`**, `maxV = 4.4399 < 10.3829` (`prev=Z, H=9, holes=0`), Soft-MC **`z = 0.44 PASS` (`steps = 51.91`, `+57%`!)** → warm symmetric `128×64×7` NNUE (`99.4s`, **`valMAE = 0.0467`**, **`valRMSE = 0.0721`**, **`top1 = 90.44%`**, **`regret = 0.0052`**, `Cal CLEAN MAE = 0.0376` [`p95 = +0.0752`], `Cal MESSY MAE = 0.0659` [`p95 = +0.1544`]) → `2,000g` paired NES `100l` (`seed = 30,000,000`, `m = 0.15`):
  - **Hybrid 1-ply:** **`279,668 ± 2,706`** (`+3.4k`, `Goal = 60.25%`, `Lines = 79.72`, `TRT = 50.22%`, `TB Hit = 88.68%`, `avgMaxH = 7.03`, `0.0060 ms/mv`)
  - **Hybrid 2-ply `allOut` `top-6`:** **`311,184 ± 2,297`** (`+1.7k`, `Goal = 76.75%`, `Lines = 88.62`, `TRT = 50.27%`, `ply2AnyTB2 = 59.35%`, `0.035 ms/mv`)
  - **Hybrid 2-ply `allOut` `all`:** **`321,268 ± 2,066`** (`+4.2k`, **`Goal = 82.50%`**, `Lines = 91.79`, `TRT = 50.04%`, `med = 344.4k`, `p90 = 402.0k`, `max = 477.2k`, `0.112 ms/mv`)
  - **Hybrid 1-ply Uncapped (`maxLines = 0`):** **`681,430 ± 14,714`** (`+20.2k`, `Lines = 193.87`, `p90 = 1.59M`, `max = 3.15M`, `empPerLine975 = 4.9859`, `empPerLine985 = 7.3629`)
  - **Standalone 171 KB NNUE (1-ply):** **`260,983 ± 2,843`** (`+7.0k`, `Goal = 55.65%`, `TRT = 48.95%`)
  - *(Diagnosis: `bp5m_pl_r3` converged on `γ = 0.975` at `5M` (`E[V(0)] = 3.85`, `TRT = 50.2%`, `194` uncapped lines; runtime `--out-margin=0.05` gave `283.0k` 1-ply / `312.5k` 2-ply `top-6`). Forensics showed two bottlenecks: (1) `100%` of deaths [`795/795` 1-ply, `92/92` 2-ply] happen after `20–25` consecutive `allOut` moves, `~40%` starting from clean 0-hole stacks at `H = 8.6–9.2`; (2) `E[V_tb(0)] = 3.85` trailed `TRUE_NNB_MC = 5.43` by `-1.58` due to `5M` frontier margin compounding. Meanwhile, even `20M` Next-Box `perline975_20m` playing strict NNB scored only `241.7k` 1-ply / `301.8k` 2-ply `allOut` [`52.3%` TRT, `68.2%` goal], confirming `bp5m_pl_r3` already beats `20M` Next-Box by `+41k` 1-ply and `+19.5k` 2-ply `allOut`.)*
- [x] **Diagnostic `bp5m_pl_lift` (5M `α = 1.40` boundary rescale test on `bp5m_pl_r3.states.bin`, `m = 0.22 >= 3× 1.40 × 0.0467`):** Soft MPI (`395.2s`, `11` outer, `residual = 1.24e-6`) → `E[V(0)] = 4.9881`, `maxV = 5.7540` (`prev=Z, H=10, 0h`), Soft-MC `z = 0.30 PASS`, **`steps = 16.15` (dropped `3.2×` from `51.9`!)** → warm-scaled NNUE (`93.3s`, `valMAE = 0.0480`, `top1 = 90.69%`, `regret = 0.0051`, non-monotonic OOD `H16=0.213 > H14=0.174`) → `2,000g` paired NES `100l` (`m = 0.05`): 1-ply **`275,163 ± 2,628`** (`-7.8k` vs `r3`, `61.2%` goal, `TRT = 48.50%`, `avgMaxH = 7.59`, `TB Hit = 83.7%`, `allOut = 13.3%`), 2-ply `top-6` `306,532` (`-6.0k`), 2-ply `all` `315,714` (`-5.6k`, `82.85%` goal), Uncapped `657,842` (`empPerLine975 = 4.881 < E[V(0)] = 4.988`). *(Key negative result persisted in Section 0 of both plans: `α > 1.0` structurally incentivizes leaping out of the TB.)*
- [x] **Round 1 (`bp5m_pl95_r1`, `PerLine γ = 0.950`, downward `α = 0.72`, `m = 0.12` on `bp5m_pl_r3.states.bin`):** Soft MPI (`377.7s`, `10` outer, `residual = 7.14e-7`) → **`E[V_95(0)] = 2.6428`**, `maxV = 3.0568 < 5.3910` (`prev=Z, H=9, 0h`), Soft-MC **`z = 0.14 PASS` (`steps = 29.47`)**.
  - **High-danger NNUE (`bp5m_pl95_r1.nn.bin`, `51.6k` `H>=12`, `1.59M` `termChild`, OOD `H14=-0.059 / H16=-0.039`):** `2,000g` paired NES `100l` (`m = 0.05`): 1-ply **`286,230 ± 2,986`** (`56.6%` goal, `TRT 54.2%`), 2-ply `top-6` **`327,508 ± 2,521`** (`+15.0k`, `74.8%` goal, `TRT 54.8%`), 2-ply `all` **`337,171 ± 2,305`** (**`+15.9k`**, `med = 364.4k`, `p90 = 425.2k`, `max = 503.2k`, `79.8%` goal, **`TRT 54.5%`**), Uncapped 1-ply `630,107` (`170.2l`, `empPerLine975 = 5.165` > `r3`'s `4.986`!), Standalone NNUE `264,676`.
  - **Clean matched-guide NNUE (`bp5m_pl95_r1_clean.nn.bin`, `335k` `parentInTb`, `15.2k` `H>=12`, `459k` `termChild`, `valMAE = 0.0317`, `top1 = 91.18%`, `regret = 0.0033`, `Cal MESSY p95 = +0.0885`, OOD `H14=+0.109, H16=+0.170`):** 1-ply `281,697` (`54.3%` goal, `TRT 55.5%`), 2-ply `top-6` `321,314` (`69.9%` goal), 2-ply `all` `333,954` (`med = 370.0k`, `76.3%` goal, `TRT 55.1%`), Standalone NNUE **`267,308 ± 2,783`** (new Standalone record). *(See the controlled `deps50` A/B below: `r1.nn`'s `+3.2k–6.2k` Hybrid edge came from its survival-biased out-of-TB/terminal-heavy training mix rather than `H16` monotonicity alone.)*
- [x] **Round 2 (`bp5m_pl95_r2`, on-policy `PerLine γ = 0.950`, `m = 0.11`):** State-gen (`1.2M`g, `781.3s`, `125.6M` moves, `inK16=95.48%`, `rawUnique=42.5M`, `priorRetained=2.23M, new=2.77M, sibFillers=0`, `H>=10=15.4%, H>=12=2.1%`) → Soft MPI (`442.4s`, unscaled `bp5m_pl95_r1_clean.nn.bin`, `m = 0.11 >= 3.47× valMAE`, `10` outer, `residual = 1.53e-6`) → **`E[V_95(0)] = 2.6146`**, `maxV = 3.0283 < 5.3910` (`prev=S, H=7, 0h`), Soft-MC **`z = 0.13 PASS` (`steps = 39.85`, `+35%`!)** → warm symmetric NNUE (`146.1s`, `600k` dec, `danger-frac=0.35`, `recover-frac=0.20`, `H>=12=29.3k`, `termChild=908k`, **`valMAE = 0.0313`**, **`top1 = 91.36%`**, **`regret = 0.0031`**, **`Cal MESSY p95 = +0.0723`**, OOD `clean_H12=+0.24, clean_H14=+0.086, clean_H16=+0.174`):
  - **Paired `2,000g` with `r2.nn` (`m = 0.05`):** 1-ply `284,414` (`m=0.10`: `284,803`, `53.5%` goal, **`TRT 56.0%`**), 2-ply `top-6` `323,945` (`med 366.8k`, `69.8%` goal, `TRT 56.0%`), 2-ply `all` **`334,298 ± 2,481`** (`med 374.0k`, `p90 428.0k`, `75.7%` goal, **`TRT 55.6%`**), Uncapped 1-ply `585,960` (`154.3l`, `max 3.21M`, `empPerLine975 = 5.188`), Standalone NNUE `263,607` (`54.0%` goal, `TRT 50.3%`).
  - **Cross-check `r2.tb + r1.nn` (high-danger `51.6k` `H>=12`, `1.59M` `termChild`, OOD `H16=-0.039`):** 1-ply jumped **`+4.7k`** to **`289,125`** (`Goal 57.5%`, `+5.3%`!), 2-ply `top-6` jumped **`+6.2k`** to **`330,134`** (`med 372.0k`, `p90 436.4k`, `TRT 56.3%`, `Goal 72.3%`), 2-ply `all` jumped **`+3.9k`** to **`338,178 ± 2,419`** (**`med 375.2k`**, **`p90 436.4k`**, `max 500.0k`, `Goal 76.8%`, `TRT 55.9%`, `allOut 13.1%`, `0.154 ms/mv` — matching production StackRabbit `200 ms b=-2` WITH next box [`338.3k`, `55.1%` TRT] at `1,270×` faster speed and ZERO next box!). *(Confirms `bp5m_pl95_r2.tb` improved clearly over `r1.tb`; see the controlled `deps50` A/B below isolating why `r1.nn` added `+4k–6k` on `allOut` rescue.)*
- [x] **Round 1 (`bp5m_pl935_r1`, `PerLine γ = 0.935`, downward `α = 0.78`, `m = 0.09` on `bp5m_pl95_r2.states.bin` — Bracketing Check):** Soft MPI (`375.5s`, `9` outer, `residual = 2.93e-6`) → **`E[V_935(0)] = 2.1026`**, `maxV = 2.4995 < 4.2421` (`prev=S, H=7, 0h`), Soft-MC **`z = 0.56 PASS` (`steps = 42.51`)** → warm-scaled high-danger NNUE (`161.2s`, `--danger-frac=0.35 --danger-eps=0.50`, no unscaled guide: `328.5k` `parentInTb`, **`56.5k` `H>=12`**, **`2.01M` `termChild`**, **`valMAE = 0.0252`**, **`top1 = 91.69%`**, **`regret = 0.0027`**, **clean OOD `H14=-0.051, H16=-0.009`**) → `2,000g` paired NES `100l` (`m = 0.05`):
  - **Hybrid 1-ply:** `266,890 ± 3,281` (`-22.2k` vs `0.950`, `Goal = 42.5%`, `TRT = 58.0%`, `allOut = 15.2%`)
  - **Hybrid 2-ply `top-6`:** `314,627 ± 2,881` (`-15.5k`, `Goal = 63.0%`, `TRT = 56.9%`, `p90 = 439.2k`)
  - **Hybrid 2-ply `all`:** `321,641 ± 2,788` (`-16.5k`, `med = 365.6k`, `p90 = 439.2k`, `Goal = 67.3%`, `TRT = 56.5%`, `allOut = 15.6%`)
  - **Hybrid 1-ply Uncapped:** `441,090 ± 9,759` (`113.8l`, `empPerLine975 = 5.025`)
  - **Standalone 171 KB NNUE:** `232,551 ± 3,019` (`Goal = 39.4%`, `TRT = 49.9%`)
  - *(Conclusion: **`PerLine γ = 0.950` is cleanly bracketed as the `100l` peak** (`0.975: 321.3k` → **`0.950: 338.2k`** → `0.935: 321.6k`). Skipping `0.935` Round 2 and stopping cleanly here to transfer `15M–30M` scaling to a faster machine.)*

#### Step 3B — Consolidated `γ` Comparison Chart (`5M` `V(b, prev)`, `2,000g` Paired NES `100l`, `seed = 30,000,000`)

| Discount Regime (Checkpoint) | Runtime `m` | 1-Ply (`Goal`) | 2-Ply `top-6` (`Goal`) | 2-Ply `all` (`Goal`) | Median / p90 (`all`) | TRT (`all`) | `allOut` (`all`) | Uncapped 1-Ply (`Lines`) | Standalone NNUE |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `eval1ply` (`aggro`, zero TB) | — | `98,881` (`2.9%`) | — | — | — | `50.4%` | — | — | — |
| `PerPiece γ = 0.995` (`bp5m_pp_r5`) | `0.15` | `236,641` (`51.9%`) | `273,728` (`71.9%`) | `282,153` (`76.0%`) | — | `44.1%` *(1-ply)* | `~9.5%` | `470,915` (`146.2l`) | `203,457` (`34.8%`) |
| `PerLine γ = 0.975` (`bp5m_pl_r3`) | `0.05` / `0.15`* | `283,002` (`61.0%`) | `312,494` (`75.5%`) | `321,268`* (`82.5%`) | `344k / 402k` | `50.0%` | **`9.7%`** | **`681,430` (`193.9l`)**† | `260,983` (`55.7%`) |
| **`PerLine γ = 0.950`** (`bp5m_pl95_r2 + r2.nn`) | `0.05` | `284,414` (`52.2%`) | `323,945` (`69.8%`) | `334,298` (`75.7%`) | `374k / 428k` | `55.6%` | `13.2%` | `585,960` (`154.3l`) | `263,607` (`54.0%`) |
| **`PerLine γ = 0.950`** (`bp5m_pl95_r2 + r1.nn`) | `0.05` | **`289,125` (`57.5%`)** | **`330,134` (`72.3%`)** | **`338,178` (`76.8%`)** | **`375k / 436k`** | `55.9%` | `13.1%` | — | **`264,676` (`57.8%`)** |
| `PerLine γ = 0.935` (`bp5m_pl935_r1`) | `0.05` | `266,890` (`42.5%`) | `314,627` (`63.0%`) | `321,641` (`67.3%`) | `366k / 439k` | **`56.5%`** | `15.6%` | `441,090` (`113.8l`) | `232,551` (`39.4%`) |

*\*`bp5m_pl_r3`: `1-ply` and `top-6` shown at `m = 0.05`; `2-ply all` measured at `m = 0.15` (`~322.5k` at `m = 0.05`). †On `200g` paired, `bp5m_pl_r3` **2-ply `allOut` Uncapped** reached **`1,347,346 ± 67,419`** (`382.9` avg lines, `50.4%` TRT).*

| Discount Regime (Solver Health) | Effective Horizon | On-Policy Rounds | `E[V(0)]` | Soft-MC `steps` (`z`) | NNUE `valMAE` / `top1` | Uncapped `empPerLine975` |
|---|---|---:|---:|---|---|---:|
| `PerPiece γ = 0.995` (`bp5m_pp_r5`) | `200` pieces | `r5` | `3.7393` | `72.0` (`0.55`) | `0.0758` / `89.1%` | `4.275` |
| `PerLine γ = 0.975` (`bp5m_pl_r3`) | `40` lines | `r3` | `3.8496` | **`51.9`** (`0.44`) | `0.0467` / `90.4%` | `4.986` |
| `PerLine γ = 0.950` (`bp5m_pl95_r2`) | `20` lines | `r2` | `2.6146` | `39.9` (`0.13`) | `0.0313` / `91.4%` | **`5.188`** |
| `PerLine γ = 0.935` (`bp5m_pl935_r1`) | `15.4` lines | `r1` | `2.1026` | `42.5` (`0.56`) | **`0.0252` / `91.7%`** | `5.025` |

#### Step 3C — Deep Forensics & Search-Depth Verification (`bp5m_pl_r3`)
All forensic probes ran via temporary scratch harnesses (zero repo edits) on `bp5m_pl_r3`:
1. **Runtime `--out-margin` sweep (`2,000g` paired NES `100l`, `seed = 30,000,000`):**
   - `1-ply`: `m=0.00: 282,896 (TRT 50.8%)` | `m=0.05: 283,002` | `m=0.08: 281,583` | `m=0.10: 281,059` | `m=0.15: 279,668`.
   - `2-ply top-6`: `m=0.00: 312,661` | `m=0.05: 312,494` | `m=0.10: 309,527` | `m=0.15: 311,184`.
   - Because `V(b, prev)` `PerLine` NNUEs are cleanly calibrated (`valMAE <= 0.047`), runtime `m = 0.05` beats `m = 0.15` by `+1.3k–3.3k`.
2. **True NNB MC (`400g`/board, `allOutPly2=top6`) vs. Stored `5M` `bp5m_pl_r3` & `NextBox 5M`:**
   | Probe Board | `bp5m_pl_r3` (`TB`/`NN`, `childHit`) | **True NNB MC** (`bp5m_pl_r3` policy) | Distortion | `NextBox 5M` |
   |---|---:|---:|---:|---:|
   | `empty` | `3.850` (TB, `58.6%`) | **`5.434`** | `-1.584` (`-29%`) | `6.540` (TB) |
   | `flat_well_H4` / `H6` / `H8` | `4.304` (`77.2%`) / `4.214` (`58.6%`) / `3.791` (`25.0%`) | `5.761` / `5.736` / `5.243` | `-1.45` to `-1.52` | `6.773` / `6.670` / `6.133` |
   | `flat_well_H10` *(dead flat wall)* | `1.537` (NN, OUT) | **`0.489`** | **`+1.048` (overest)** | `2.903` (TB) |
   | `slope_well_H6` / `H8` / `H10` | `4.340` (`68.5%`) / `4.338` (`46.2%`) / `4.319` (`32.9%`) | `5.682` / `5.697` / **`5.763`** | **slope inverted!** | `6.766` / `6.684` / `6.589` |
   | `slope_well_H12` | `3.852` (NN, OUT) | **`5.445`** | `-1.593` | `5.837` (NN) |
   | `flat_well_H4_1hole` | `2.616` (NN, OUT) | **`4.501`** | **`-1.885` (`-42%`)** | `5.428` (NN) |
3. **Soft-MC exit & margin-depression audit (`4,000g`):** `4,000/4,000` games exit the `5M` TB at `avgExitSteps = 52.4` (`avgExitLines = 16.1`, `avgDisc = 0.7154`), earning `inTbRew = 1.7995` (implied infinite-horizon value `6.32`) and exiting at `avgH = 7.84, avgHoles = 1.43`, where `avgVnn = 3.0496` (`-0.15 = 2.900`, `immediateMarginTax = 0.1073`) vs. true continuation `5.080` (`-2.18` gap). Subtracting `-m` across rounds compounded into a depressed fixed point (`3.85` vs `5.43`), weakening `PerLine 0.975`'s Single burn penalty `0.033 − 0.025·V(0)` by `1.63×` (`-0.063` vs `-0.103`) and inverting `slope_H6 > H8 > H10`.
4. **Death & burn autopsy (`bp5m_pl_r3`, `m = 0.15`):**
   - **Deaths (`0` direct in-TB deaths):** 1-ply (`2,000g`): **`795/795` (`100%`)** after `avgConsec = 20.2` consecutive `allOut` moves (`>=5: 99.7%`, `40.8%` started clean `0h` at `avgH = 8.61, avgHoles = 1.90`). 2-ply `allOut` (`500g`): **`92/92` (`100%`)** after `avgConsec = 24.6` `allOut` moves (`>=5: 98.9%`, `38.0%` started clean `0h` at `avgH = 9.15, avgHoles = 2.13`).
   - **Burns:** `86.1%` in-TB, `0.5%` mixedOut, `13.4%` allOut; `55.5%` clean `0h` (`H<=7: 21.5%` [`87.2%` open col-9 well, `74.8%` had an in-TB stack], `H=8..9: 21.5%`, `H>=10: 12.5%`). Internal-hole breakdown (`200g` 2-ply, `7,110` burns): **`53.2%` clean `0h` + `30.4%` col-9 skim overhang only = `83.6%` zero internal holes** (only `16.4%` dig a real internal hole).
5. **2-ply scope, selective 3-ply, & Next-Box strict-NNB comparisons (`seed = 30,000,000`, `m = 0.05`):**
   - **2-ply search scope (`500g` paired):** `1-ply` `276,873 (59.8% goal, 50.6% TRT, 0.5s)` → `2-ply allOut only (all)` **`318,860`** (`80.2%` goal, `50.5%` TRT, `10.2s`) → `2-ply OUT->TB2 mixed+allOut` `322,213` (`81.8%` goal, `51.1%` TRT, `97.8s`) → `2-ply EVERY move (top-12)` `322,767` (`79.2%` goal, `51.7%` TRT, `70.2s`). (`2-ply allOut` captures `~92%` of full 2-ply gain at `~10×` lower cost.)
   - **Selective 3-ply on `allOut` ply-2 TB-miss & uncapped 2-ply (`200g` paired):** `2-ply allOut (100l)` `322,820 ± 6,244 (83.0% goal, 92.6l, 49.7% TRT, 0.75 ms/mv)` → **`3-ply allOut-ply2-miss (4×4)` `332,254 ± 5,980`** (`+9.4k`, **`85.5%` goal**, `93.7l`, `50.9%` TRT, fires `3.57%` of moves, `2.34 ms/mv`) → **`2-ply allOut UNCAPPED` `1,347,346 ± 67,419`** (**`382.9` avg lines**, `50.4%` TRT, `0.86 ms/mv`).
   - **Next-Box `5M`/`20M` playing strict NNB via $E_n[V_{\text{nb}}(b', n)]$ (`500g` paired):** `NB-5M` (`perline975_r3`): 1-ply `230,848` (`36.8%` goal, `51.1%` TRT, `29.4%` `allOut`), 2-ply `allOut` `312,602` (`72.6%` goal, `52.2%` TRT, `25.1%` `allOut`). `NB-20M` (`perline975_20m`): 1-ply `241,688` (`38.0%` goal, `52.4%` TRT, `19.8%` `allOut`), 2-ply `allOut` `301,759` (`68.2%` goal, `52.3%` TRT, `16.5%` `allOut`). Dedicated `5M` NNB beats `NB-20M` by **`+41k` 1-ply / `+19.5k` 2-ply (`γ=0.975`)** and **`+47k` 1-ply / `+36.4k` 2-ply (`γ=0.950`)**.

#### Step 3D — Closed Hypothesis A/B (NNB-3 NNUE High-Stack Calibration)
- [x] **Controlled A/B (`bp5m_pl95_r2_deps50.nn.bin`: `--danger-frac=0.35 --danger-eps=0.50` vs. `r2.nn` `0.35/0.35`, identical TB/guide/init/seed):**

| NNUE paired with **`bp5m_pl95_r2.nnb.tb.bin`** (`2,000g` paired, `m = 0.05`) | `parentInTb` / `termChild` / `H>=12` | `valMAE` / `top1` | OOD `H12 / H14 / H16` | **1-Ply (`Goal`)** | **2-Ply `top-6` (`Goal`)** | **2-Ply `all` (`Goal`)** | **Standalone (`Goal` / `TRT`)** |
|---|---|---|---:|---:|---:|---:|---:|
| `r2.nn` (`0.35 / 0.35`, control) | `490k` / `908k` / `29.3k` | `0.0313` / `91.4%` | `+0.24 / +0.086 / +0.174` *(inv)* | `284.4k` (`52.2%`) | `323.9k` (`69.8%`) | `334.3k` (`75.7%`) | `263.6k` (`54.0%` / `50.3%`) |
| `r2_deps50.nn` (`0.35 / 0.50`, test) | `491k` / `939k` / `29.8k` | **`0.0303`** / `91.4%` | **`+0.32 / +0.057 / +0.036`** *(mono)* | `282.1k` (`52.3%`) | `321.3k` (`68.6%`) | `334.1k` (`75.0%`) | `259.4k` (`51.1%` / `50.5%`) |
| `r1.nn` (`0.20 / 0.35`, `87%` OUT!) | `50k` / **`1,588k`** / **`51.6k`** | `0.0470` / `95.4%` | **`+0.46 / -0.059 / -0.039`** *(mono)* | **`289.1k` (`57.5%`)** | **`330.1k` (`72.3%`)** | **`338.2k` (`76.8%`)** | **`264.7k` (`57.8%` / `47.1%`)** |

  - **Takeaway (Falsified simple `H16 > H14` explanation):** Raising `--danger-eps` `0.35 → 0.50` with `--guide-nn` active barely changed `H >= 12` volume (`29.3k → 29.8k`, because higher `danger-eps` tops out danger games faster); it **did** fix OOD monotonicity cleanly and tighten `valMAE` (`0.0313 → 0.0303`), **but did NOT capture `r1.nn`'s `+4k–6k` Hybrid gain** (Uncapped `576,790` vs `r2.nn`'s `585,960`). Instead, `r1.nn`'s edge came from its **out-of-TB-heavy / high-terminal training mix** (`87.4%` `!parentInTb`, `1.59M` `termChild`, `overest = 35.9%`, `H14/H16 < 0`), which made `r1.nn` a survival-focused `allOut` rescue net (`Standalone Goal = 57.8%`, `TRT = 47.1%` vs. `r2_deps50`'s `51.1%` / `50.5%`) — pairing `r2.tb`'s aggressive `56%`-TRT in-TB play with conservative `allOut` rescue.

#### Key Learnings From Phase NNB-3 (Must-Read Before Phase NNB-4 Scaling)
1. **`V(b, prev)` beats `V(b, cur)` on every axis.** Exact mathematical bijection, `10.7×` smoother targets (`spread p50: 2.056 → 0.193`), `-51%` NNUE `valMAE` (`0.1605 → 0.0779`), `-63%` messy `p95`, `1.8–1.9×` faster inference, eliminates LCB boundary bias drag, and adds `+15.1k` on `2-ply top-6` on the exact same TB. Also use `--val-weight=2.0` for `outDim = 7` to counteract `1/7` per-output parent gradient dilution.
2. **Search compute belongs strictly on `allOut` turns.** `100%` of deaths occur after `20–25` consecutive `allOut` moves (`0` direct in-TB deaths). `2-ply allOut` captures `~92%` of full 2-ply value at `~10×` lower cost (`0.03–0.15 ms/mv`), and selective `3-ply` on `allOut` ply-2 TB-misses (`3.57%` trigger) adds another **`+9.4k` / `+2.5%` Goal**.
3. **Never use upward boundary scaling (`α > 1.0`).** Structurally broken in Soft-Boundary MPI: scaling frozen frontier NNUE payoffs by `α > 1` amplifies OOD errors and makes TB exits look strictly better than staying inside the TB (`bp5m_pl_lift` at `α = 1.40` collapsed `steps` `3.2×` `51.9 → 16.2` and lost `-7.8k`). Always bridge downward (`α <= 1.0`) and lift depressed fixed points honestly via TB capacity.
4. **Why `PerLine γ = 0.950` peaks at `5M` (`100l`) & memoryless drought hazard math.** Under `γ = 0.975`, `bp5m_pl_r3` (`2-ply allOut`) actually survives **`382.9` uncapped lines (`1.35M` avg score)** — its `83%` `100l` Goal is pure memoryless drought hazard ($e^{-100/383} \approx 77\%$; reaching `90%+` Goal requires `~700–1,000` uncapped lines). At `5M`, `γ = 0.975` also compounds frontier margin drag (`-1.58` fixed-point depression, inverting `slope_H6 > H8 > H10`). Dropping to `γ = 0.950` cuts horizon compounding `>2×`, lifts TRT `50.0% → 55.9%`, wins `100l` by **`+16.9k`** (`338.2k`, `med 375k`), AND beats `0.975` on `0.975`'s own uncapped metric (`empPerLine975 = 5.188` vs `4.986`), while `γ = 0.935` drops `-16.5k` on survival.
5. **Decouple solver boundary NNUE from runtime `allOut` rescue NNUE.** Keep a clean matched-guide symmetric NNUE (`valMAE ~ 0.030`, monotonic OOD) for Soft MPI boundaries (never pass an unscaled higher-value `--guide-nn` on downward bridges). At runtime, pairing an aggressive `56%`-TRT TB (`r2.tb`) with a survival-biased out-of-TB/terminal-heavy rescue NNUE (`r1.nn`) added `+4k–6k` / `+3%–5%` Goal — test explicit out-of-TB / LCB (`--overest-weight`) or higher-`γ` runtime rescue nets at `15M`.
6. **Dedicated NNB beats `20M` Next-Box, and `15M–30M` capacity + `2-ply allOut` state-gen is the #1 scaling lever.** Even `NB-20M` playing strict NNB via $E_n[V_{\text{nb}}]$ only hits `241.7k` 1-ply / `301.8k` 2-ply (`+47k` / `+36.4k` behind our `5M` NNB champion!). Because NNB cannot dodge awkward pieces, `5M` has `10%–13%` `allOut` (`~40%` of fatal streaks start clean `0h` at `H = 8.6–9.2` and `flat_well_H4_1hole` is OUT). Scaling to `15M–30M` with `--allout-ply2-top-k=6` inside `generate_nnb_20row` directly attacks both `allOut` survival and frontier margin compounding.

---

### Phase NNB-4: Cloud Scale-Up & Next Steps (`15M–30M` on Hetzner CCX)

*(Note: The 4-arm randomizer comparison was retired by user decision — `V(b, prev)` with true NES RNG is clearly the right model.)*

#### Remote Compute & Transfer Workflow
- Full Hetzner CCX provisioning, sizing (`CCX43`/`CCX53`), one-command bootstrap (`~90s`), `tmux` job orchestration, and teardown runbook live in **[docs/remote_vm_compute.md](../remote_vm_compute.md)** (backed by [`hetzner_cloud_init.yaml`](../experimental/das_tablebase/nnb/hetzner_cloud_init.yaml) and [`remote_nnb.sh`](../experimental/das_tablebase/nnb/remote_nnb.sh)).
- **Minimal Phase NNB-4 seed bundle (`~287 MB`, pushed automatically by `remote_nnb.sh push-seed` / `bootstrap`):**
  - `bp5m_pl95_r2.states.bin` (`76 MB`), `bp5m_pl95_r2.nnb.tb.bin` (`210 MB`), `bp5m_pl95_r2.nn.bin` (`171 KB`), and `bp5m_pl95_r1.nn.bin` (`171 KB`).
  - *(Optional baseline reference: `bp5m_pl_r3.{states,nnb.tb,nn}.bin`, `286 MB`, if also probing `γ = 0.955–0.960` at `15M`.)*

#### Recommended Execution Order on the Faster Machine
1. **[x] Code upgrades (completed & verified locally before `15M` scale-up):**
   - Added `--allout-ply2-top-k=K|all` to `generate_nnb_20row.cpp` (greedy moves only; skips `explore` steps and `expandCoreSiblingsNnb20`; rejected with `--seed-eval-nnb`; logs `allOutPly2=...(%moves)`).
   - Added selective Stage-2 `--allout-ply3-beam=K1xK2` to `nnb_nnue_20row.hpp` + `benchmark_nnb_20row.cpp` + shared strict unsigned CLI helpers in `nnb_cli_utils.hpp`, plus comprehensive unit tests (Test 6: CLI parsers, transitive `insertTopK20`, trigger guards, exact 3-ply TB3 re-entry + `K1`/`K2` pruning, asymmetric NES Markov `P(n2|n)` & `prev=n2` slot lookup, non-vacuous ply-3 spawn-death avoidance) in `nnb_tb_test.cpp`.
   - **Verification & 3-Reviewer Sign-Off:** `./build/nnb_tb_test` (`8/8` suites, `28,877` assertions PASS), `npm run cpp_test_unit` (`80/80` PASS), `npm run precompute_static_lint` (`0` offenses), `-Wall -Wextra -Werror` & `-DNDEBUG` clean, zero `___chkstk_darwin` / zero heap allocs (`chooseHybridNnbMove20`: `2,640 B`, `evalPostLockExpectimax1Ply`: `1,200 B`, `refineAllOutMovePly2Impl<false>`: `960 B`, `<true>`: `2,880 B`, `refineAllOutMovePly3Beam`: `2,432 B`), zero edits outside `experimental/das_tablebase/nnb/`. **Logic (`PASS`), Perf & Scale (`PASS`), Readability (`PASS`)** — `0` HIGH / `0` MEDIUM / `0` LOW across all three re-audits.
   - **Paired `200g` beam-shape smoke on `bp5m_pl95_r2 + r1.nn` (`seed = 30,000,000`, `m = 0.15`, `allOutPly2=all`, `7T`):**
     - `2-ply all` (`0x0`): `332,558 ± 7,866` (`med 367.2k`, `Goal 75.5%`, `0.150 ms/mv`)
     - `+ 3-ply 4×4`: **`340,360 ± 7,258` (`+7.8k`)**, `med 375.6k`, `Goal 80.5% (+5.0%)`, `ply3 5.54%`, `ply3AnyTB3 46.14%`, `0.507 ms/mv`
     - `+ 3-ply 8×2`: **`340,754 ± 7,324` (`+8.2k`)**, `med 376.4k`, `Goal 81.0% (+5.5%)`, `ply3 5.55%`, `ply3AnyTB3 45.27%`, `0.522 ms/mv`
     - `+ 3-ply 6×3`: **`339,886 ± 7,223` (`+7.3k`)**, `med 375.6k`, `Goal 79.5% (+4.0%)`, `ply3 5.52%`, `ply3AnyTB3 45.05%`, `0.593 ms/mv`
     - `+ 3-ply 3×5`: **`341,074 ± 7,208` (`+8.5k`)**, `med 375.6k`, `Goal 80.5% (+5.0%)`, `ply3 5.59%`, `ply3AnyTB3 46.05%`, `0.506 ms/mv`
2. **[x] Scale `γ = 0.950` to `15M` pure `visits >= 2` boards on Hetzner `CCX43` (`16` vCPU, `64 GB` RAM, `bp15m_pl95_r1..r2`):**
   - **Round 1 (`bp15m_pl95_r1`, `5M → 15M`, `--merge-mode=pin`, `--allout-ply2-top-k=4`):**
     - `r1-gen` (`120m`, `--epsilon=0.08 --out-margin=0.08 --nn=bp5m_pl95_r2_deps50.nn.bin`): exact `15,000,000` (`5M` prior + `10M` new, `sibFillers=0`, `inK16=94.93%`).
     - `r1-solve` (`15m`, `--policy-cache=ram`, `m=0.10 >= 3.30× valMAE`, `--boundary-scale=1.0`): **`E[V_95(0)] = 2.708246`** (`+0.094` vs `5M`), `maxV = 3.1011 < 5.3910` (`H=7, 0h`), Soft-MC **`z = 0.05 PASS`, `steps = 70.06`** (`+76%` vs `5M`'s `39.85`).
     - `r1-nn` (`1.7m`, warm `128×64×7`, `600k` dec, `danger-frac=0.35`, `danger-eps=0.50`, `val-weight=2.0`): `valMAE = 0.0347`, `top1 = 90.95%`, `regret = 0.0037`, `MESSY p95 = +0.1010`, monotonic OOD (`H12=+0.0025 > H14=-0.1674 > H16=-0.2113`).
     - `r1-bench` (`2,000g` paired, `seed=30,000,000`, `m=0.05`): 1-ply `295,672` (`54.9%`, `TB 90.1%`), 2-ply `top-6` `330,316` (`70.9%`), 2-ply `all` `337,069` (`74.2%`), 3-ply `3×5` `347,521` (`79.3%`), 3-ply `4×4` `348,821` (`79.7%`), Uncapped 1-ply `631,840` (`164.3l`), Standalone NNUE `274,650` (`48.9%`).
   - **Round 2 (`bp15m_pl95_r2`, `15M → 15M`, `--merge-mode=compete`, `--allout-ply2-top-k=4`):**
     - `r2-gen` (`87m`, `2.16M` games, `m=0.09`, `--target-boards=20000000`): exact `15,000,000` (`9.995M` retained + `5.005M` new, `sibFillers=0`, `inK16=94.61%`).
     - `r2-solve` (`13.6m`, `--policy-cache=ram`, `m=0.12 >= 3.46× valMAE`, `11` outer, `residual=1.96e-6`): **`E[V_95(0)] = 2.740294`** (`+0.032` vs R1, `+0.126` vs `5M`), `maxV = 3.1253` (`H=7, 0h`), Soft-MC **`z = 2.29 PASS`, `steps = 69.78`**.
     - `r2-nn` (`1.7m`): `valMAE = 0.0341`, `top1 = 91.48%`, `regret = 0.0034`, `Cal ALL bias=+0.0005 p95=+0.0767`, `MESSY p95=+0.1081`, strictly monotonic OOD (`H12=+0.1667 > H14=-0.3088 >= H16=-0.3181`, `3hole=-0.0994`, `spire=-0.8076`).
     - **Full `2,000g` paired validation (`seed = 30,000,000`, `16T`, `m = 0.05` clearly beats `m = 0.10` on all 2-ply/3-ply/uncapped):**
       - **1-ply:** **`301,367 ± 3,095`** (`57.35%` Goal, `TB 90.50%`, `0.0028 ms/mv`; `m=0.10: 301,796`)
       - **2-ply `top-6`:** **`335,651 ± 2,664`** (`72.60%` Goal, `TB 91.01%`, `0.0146 ms/mv`)
       - **2-ply `all`:** **`342,121 ± 2,534`** (`75.85%` Goal, `TB 90.85%`, `0.0448 ms/mv`)
       - **3-ply beam sweep (`allOutPly2=all`, `m=0.05`):** `3×5: 349,942` (`79.85%`, `0.134 ms/mv`) | `8×2: 350,321` (`79.75%`, `0.144 ms/mv`) | `4×4: 350,770` (`80.25%`, `0.139 ms/mv`) | **`6×3: 351,127 ± 2,342`** (`80.25%` Goal, `TB 91.05%`, `0.153 ms/mv`) | **`6×4: 351,104 ± 2,334`** (`80.35%`, `0.187 ms/mv`).
       - **Uncapped:** 1-ply (`2,000g`) **`674,263 ± 14,454`** (`173.9l`, **`TRT 57.65%`**); 2-ply `all` (`200g`) **`1,181,634 ± 66,962`** (`308.1l`, `med 985k`, **`p90 2.97M`, `max 3.47M`**).
       - **Standalone 171 KB NNUE:** `271,911 ± 3,179` (`47.80%` Goal, `71.6l`, `TRT 56.13%`).
       - **Cross-check (`r2.tb + 5M_r1.nn`):** Lost `-2.7k` on 2-ply `all` (`339.4k`) and `-3.0k` on 3-ply `3×5` (`347.0k`) — matched monotonic `bp15m_pl95_r2.nn` cleanly beats the old `5M` rescue net.
       - **Local persistence:** `bp15m_pl95_r1.{states,nnb.tb,nn}.bin` (`859 MB`), `bp15m_pl95_r2.{states,nnb.tb,nn}.bin` (`859 MB`), `bp15m_pl96_r1.nn.bin`, `bp15m_pl94_r1.nn.bin`, and full verbatim VM logs (`phase_nnb4_ccx43_raw_logs.txt`, `15/15` jobs, `1,137` lines) saved under `experimental/das_tablebase/data/l19_nnb/`.
   - **[x] `15M` `γ = 0.940` / `0.950` / `0.960` bracketing probes (reusing `bp15m_pl95_r2.states.bin`, zero new state-gen, downward bridges `α <= 1.0`):**
     - **`bp15m_pl96_r1` (`γ = 0.960`, downward `bp5m_pl_r3 × 0.88`, `m = 0.14`):** `855.4s` solve (`12` outer / `190` inner, `residual=1.20e-6`, `warmMatched=3,811,968`, `E[V(0)] = 3.256435`, `maxV = 3.6716 < 6.6378` `H=9 0h`, Soft-MC `3.2709 ± 0.0089`, `z = 1.63 PASS`, `steps = 53.35`), NNUE (`134.4s`, `600k` dec, `valMAE = 0.0356`, `RMSE = 0.0583`, `top1 = 90.61%`, `regret = 0.0044`, `Cal ALL bias=-0.0010 p90=+0.0490 p95=+0.0810`, `MESSY p95=+0.1211`, strictly monotonic OOD `empty=3.259 H12=+0.421 > H14=-0.126 > H16=-0.191`, `3hole=+0.015`, `spire=-1.086`).
     - **`bp15m_pl94_r1` (`γ = 0.940`, downward `bp15m_pl95_r2 × 0.83`, `m = 0.10`):** `731.8s` solve (`9` outer / `159` inner, `residual=7.10e-6`, `warmMatched=15,000,000`, `E[V(0)] = 2.393125`, `maxV = 2.7606 < 4.5610` `H=6 0h`, Soft-MC `2.3906 ± 0.0076`, `z = 0.33 PASS`, `steps = 68.61`), NNUE (`128.8s`, `595.5k` dec, `valMAE = 0.0279`, `RMSE = 0.0428`, `top1 = 91.13%`, `regret = 0.0033`, `Cal ALL bias=+0.0021 p90=+0.0432 p95=+0.0643`, `MESSY p95=+0.0899`, OOD `empty=2.394 H12=+0.217`, `H14=-0.176`, `H16=-0.099`, `3hole=-0.110`, `spire=-0.718`).
     - **Conclusion:** **`PerLine γ = 0.950` (`bp15m_pl95_r2`) is cleanly bracketed as the `100l` peak at `15M` too** (`0.940: 344.1k` → **`0.950: 351.1k`** → `0.960: 347.1k`; `0.960` wins Uncapped `1.35M` + Standalone `277.1k`). Both `bp15m_pl96_r1.nn.bin` and `bp15m_pl94_r1.nn.bin` pulled locally (`0.94`/`0.96` TBs discarded per user decision).
3. **[x] Final Untouched Held-Out Gate (`seed = 700,000`, `2,000g` paired, `16T`):** PASSED with zero overfitting (`15M` `bp15m_pl95_r2` `3-ply 4×4` hit **`351,817 ± 2,320`**, `3.42×` / `+249.0k` over `eval1ply`'s `102,811`, `1.64×` faster than `5M` `3-ply 6×3` at `349,119`; Uncapped 2-ply `all` hit **`1,213,090`** / `316.9` lines; Standalone 171 KB NNUE hit **`277,316`**). Hetzner `CCX43` VM deleted cleanly.
4. **[x] Human-Readable Retrospective Doc:** Written in [docs/plans/completed_2026-11-30_tetris_20row_nnb_retrospective.md](completed_2026-11-30_tetris_20row_nnb_retrospective.md).

---

#### Complete Phase NNB-4 Metrics Archive (`16T` Hetzner `CCX43`, L19 NES, `2,000g` unless noted)

##### A. `CCX43` State-Gen Timing Probe (`2,000g`, `--epsilon=0.08`, `--out-margin=0.08`, `seed = 19,000,000`) & Full State-Gen Runs
| Run | `--allout-ply2-top-k` | Wall | Games | Moves (`moves/g`) | `inK16` | `rawUnique` | `allOutPly2 %` | Output (`prior + new`, `sibFill`) | `avgMaxH` / `H>=10` / `H>=12` / `withHoles` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `timing-probe` | `0` | `0.53s` | `2,000` | `166,816` (`83.4`) | `94.08%` | `140,557` | `0%` | `8,057` (`0 + 8,057`, `0`) | `5.90` / `2.8%` / `0.0%` / `7.5%` |
| `timing-probe` | `4` | `6.41s` | `2,000` | `213,368` (`106.7`) | `94.87%` | `180,915` | `39.13%` | `11,156` (`0 + 11,156`, `0`) | `6.06` / `3.1%` / `0.0%` / `7.4%` |
| `timing-probe` | `6` | `9.16s` | `2,000` | `218,248` (`109.1`) | `94.67%` | `184,489` | `39.30%` | `11,495` (`0 + 11,495`, `0`) | `6.06` / `3.1%` / `0.0%` / `7.4%` |
| `r1-gen` (`pin`) | `4` | `7,184s` (`120m`) | `2,275,318` | `245.97M` (`108.1`) | `94.93%` | `86.09M` | `38.72%` | `15.0M` (`5.0M + 10.0M`, `0`) | `7.32` / `14.4%` / `2.1%` / `66.5%` |
| `r2-gen` (`compete`) | `4` | `5,221s` (`87m`) | `2,162,785` | `216.78M` (`100.2`) | `94.61%` | `81.04M` | `34.04%` | `15.0M` (`9.995M + 5.005M`, `0`) | `7.18` / `12.7%` / `1.8%` / `67.7%` |

##### B. `bp15m_pl95_r1` Validation (`seed = 30,000,000`, `γ = 0.950`, `m = 0.05`)
| Config | Score (Mean ± SE) | Med / p90 / Max | `Goal(100l)` | Lines | TRT | TB Hit | `allOut` (`ply2TB2`) | `ply3` (`ply3TB3`) | `empPL975` | `ms/mv` |
|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|
| 1-ply | `295,672 ± 3,079` | `353.6k / 436.8k / 518.4k` | `54.90%` | `76.64` | `57.25%` | `90.10%` | `9.09%` | — | `5.141` | `0.0028` |
| 2-ply `top-6` | `330,316 ± 2,705` | `377.2k / 439.6k / 519.2k` | `70.85%` | `85.58` | `57.27%` | `90.79%` | `8.42% (50.5%)` | — | `5.486` | `0.0148` |
| 2-ply `all` | `337,069 ± 2,583` | `378.0k / 439.2k / 519.2k` | `74.20%` | `87.70` | `56.95%` | `90.50%` | `8.71% (49.8%)` | — | `5.547` | `0.0468` |
| 3-ply `3×5` | `347,521 ± 2,374` | `379.6k / 439.6k / 502.4k` | `79.25%` | `90.37` | `56.99%` | `90.95%` | `8.25% (53.1%)` | `3.87% (40.1%)` | `5.648` | `0.1368` |
| 3-ply `4×4` | `348,821 ± 2,335` | `380.0k / 439.6k / 502.4k` | `79.70%` | `90.73` | `56.96%` | `90.99%` | `8.22% (53.5%)` | `3.82% (41.0%)` | `5.661` | `0.1424` |
| Uncapped 1-ply | `631,840 ± 13,832` | `428.0k / 1.51M / 3.34M` | `54.90%` | `164.34` | `56.98%` | `89.60%` | `9.57%` | — | `5.354` | `0.0028` |
| Standalone NNUE | `274,650 ± 3,124` | `324.8k / 422.0k / 518.4k` | `48.85%` | `72.67` | `55.75%` | — | — | — | `4.888` | `0.0032` |

##### C. `bp15m_pl95_r2` Validation (`seed = 30,000,000`, `γ = 0.950` Champion — Full Margin, Ply, Beam-Shape & Cross-Check Matrix)
| Config | `m` | Score (Mean ± SE) | Med / p90 / Max | `Goal(100l)` | Lines | TRT | TB Hit | `allOut` (`ply2TB2`) | `ply3` (`ply3TB3`) | `empPL975` | `ms/mv` |
|---|---:|---:|---|---:|---:|---:|---:|---|---|---:|---:|
| 1-ply | `0.03` | `301,066 ± 3,091` | `359.6k / 439.6k / 520.4k` | `56.75%` | `77.28` | `57.99%` | `90.20%` | `8.77%` | — | `5.217` | `0.0028` |
| 1-ply | `0.05` | `301,367 ± 3,095` | `360.0k / 439.6k / 520.4k` | `57.35%` | `77.43` | `57.93%` | `90.50%` | `8.64%` | — | `5.218` | `0.0028` |
| 1-ply | `0.08` | `300,929 ± 3,088` | `359.6k / 439.2k / 520.4k` | `57.35%` | `77.36` | `57.90%` | `90.75%` | `8.56%` | — | `5.209` | `0.0028` |
| 1-ply | `0.10` | `301,796 ± 3,088` | `359.6k / 439.6k / 520.4k` | `57.60%` | `77.59` | `57.90%` | `90.89%` | `8.49%` | — | `5.213` | `0.0028` |
| 2-ply `top-6` | `0.05` | `335,651 ± 2,664` | `379.2k / 441.2k / 520.4k` | `72.60%` | `86.50` | `57.68%` | `91.01%` | `8.11% (52.9%)` | — | `5.556` | `0.0146` |
| 2-ply `top-6` | `0.10` | `331,092 ± 2,717` | `378.0k / 440.0k / 520.4k` | `70.85%` | `85.53` | `57.52%` | `91.21%` | `8.20% (51.6%)` | — | `5.507` | `0.0146` |
| 2-ply `all` | `0.05` | `342,121 ± 2,534` | `380.0k / 441.2k / 520.4k` | `75.85%` | `88.44` | `57.45%` | `90.85%` | `8.27% (52.6%)` | — | `5.614` | `0.0448` |
| 2-ply `all` | `0.10` | `338,376 ± 2,584` | `379.2k / 440.0k / 520.4k` | `74.40%` | `87.65` | `57.32%` | `91.12%` | `8.28% (51.7%)` | — | `5.573` | `0.0445` |
| 3-ply `3×5` | `0.05` | `349,942 ± 2,362` | `380.8k / 441.6k / 520.4k` | `79.85%` | `90.48` | `57.42%` | `91.01%` | `8.11% (54.1%)` | `3.72% (40.7%)` | `5.693` | `0.1336` |
| 3-ply `3×5` | `0.10` | `347,684 ± 2,402` | `380.4k / 440.0k / 520.4k` | `78.40%` | `89.91` | `57.43%` | `91.31%` | `8.08% (53.8%)` | `3.74% (39.1%)` | `5.670` | `0.1317` |
| 3-ply `4×4` | `0.05` | `350,770 ± 2,343` | `380.8k / 441.6k / 520.4k` | `80.25%` | `90.69` | `57.42%` | `91.06%` | `8.05% (54.3%)` | `3.68% (41.3%)` | `5.702` | `0.1386` |
| 3-ply `4×4` | `0.10` | `349,345 ± 2,360` | `380.8k / 440.0k / 520.4k` | `79.10%` | `90.39` | `57.39%` | `91.33%` | `8.06% (53.9%)` | `3.71% (39.6%)` | `5.685` | `0.1383` |
| 3-ply `8×2` | `0.05` | `350,321 ± 2,362` | `380.8k / 441.2k / 520.4k` | `79.75%` | `90.57` | `57.42%` | `90.93%` | `8.18% (54.1%)` | `3.76% (40.7%)` | `5.693` | `0.1444` |
| 3-ply `8×2` | `0.10` | `349,263 ± 2,361` | `380.8k / 440.0k / 520.4k` | `79.25%` | `90.46` | `57.31%` | `91.24%` | `8.15% (53.9%)` | `3.75% (39.4%)` | `5.679` | `0.1435` |
| **3-ply `6×3`** | **`0.05`** | **`351,127 ± 2,342`** | **`381.2k / 441.6k / 520.4k`** | **`80.25%`** | **`90.75`** | **`57.44%`** | **`91.05%`** | **`8.06% (53.9%)`** | **`3.71% (40.3%)`** | **`5.702`** | **`0.1528`** |
| 3-ply `6×3` | `0.10` | `350,067 ± 2,341` | `380.8k / 440.0k / 520.4k` | `79.50%` | `90.60` | `57.35%` | `91.37%` | `8.02% (54.2%)` | `3.67% (39.3%)` | `5.689` | `0.1508` |
| **3-ply `6×4`** | **`0.05`** | **`351,104 ± 2,334`** | **`381.2k / 441.6k / 520.4k`** | **`80.35%`** | **`90.81`** | **`57.39%`** | **`91.04%`** | **`8.07% (54.1%)`** | **`3.71% (40.9%)`** | **`5.705`** | **`0.1865`** |
| 3-ply `6×4` | `0.10` | `349,823 ± 2,348` | `380.8k / 440.0k / 520.4k` | `79.20%` | `90.53` | `57.38%` | `91.32%` | `8.06% (53.9%)` | `3.72% (39.3%)` | `5.689` | `0.1845` |
| Uncapped 1-ply | `0.05` | `674,263 ± 14,454` | `472.4k / 1.57M / 3.26M` | `57.35%` | `173.86` | `57.65%` | `90.01%` | `9.11%` | — | `5.448` | `0.0028` |
| Uncapped 1-ply | `0.10` | `664,458 ± 14,098` | `490.0k / 1.49M / 3.33M` | `57.60%` | `171.09` | `57.77%` | `90.34%` | `9.04%` | — | `5.445` | `0.0028` |
| Uncapped 2-ply `all` (`200g`) | `0.05` | `1,181,634 ± 66,962` | `985.2k / 2.97M / 3.26M` | `75.50%` | `308.12` | `56.75%` | `89.90%` | `9.16% (52.0%)` | — | `5.846` | `0.0514` |
| Uncapped 2-ply `all` (`200g`) | `0.10` | `1,146,546 ± 64,872` | `920.8k / 2.69M / 3.47M` | `77.50%` | `299.50` | `56.63%` | `90.09%` | `9.29% (48.1%)` | — | `5.831` | `0.0514` |
| Standalone NNUE | — | `271,911 ± 3,179` | `324.0k / 422.4k / 498.4k` | `47.80%` | `71.56` | `56.13%` | — | — | — | `4.876` | `0.0033` |
| Cross `r2 TB + 5M_r1 NN` 2p all | `0.05` | `339,383 ± 2,502` | `377.2k / 439.2k / 520.4k` | `76.05%` | `88.60` | `56.70%` | `90.77%` | `8.71% (51.7%)` | — | `5.577` | `0.0477` |
| Cross `r2 TB + 5M_r1 NN` 2p all | `0.10` | `339,837 ± 2,492` | `377.6k / 439.2k / 520.4k` | `75.85%` | `88.63` | `56.79%` | `90.90%` | `8.72% (51.5%)` | — | `5.584` | `0.0478` |
| Cross `r2 TB + 5M_r1 NN` 3p `3×5` | `0.05` | `346,977 ± 2,362` | `378.8k / 439.6k / 520.4k` | `79.15%` | `90.31` | `56.93%` | `91.13%` | `8.36% (53.8%)` | `3.86% (41.3%)` | `5.652` | `0.1387` |
| Cross `r2 TB + 5M_r1 NN` 3p `3×5` | `0.10` | `345,897 ± 2,386` | `378.4k / 439.6k / 520.4k` | `78.55%` | `90.01` | `56.94%` | `91.34%` | `8.28% (54.1%)` | `3.80% (41.1%)` | `5.647` | `0.1348` |

##### D. `bp15m_pl96_r1` (`γ = 0.960`) & `bp15m_pl94_r1` (`γ = 0.940`) Full Bracketing Matrix (`seed = 30,000,000`)
| Probe & Config | `m` | Score (Mean ± SE) | Med / p90 / Max | `Goal(100l)` | Lines | TRT | TB Hit | `allOut` (`ply2TB2`) | `ply3` (`ply3TB3`) | `empPL975` | `ms/mv` |
|---|---:|---:|---|---:|---:|---:|---:|---|---|---:|---:|
| `pl96` 1-ply | `0.05` | `296,709 ± 2,979` | `354.0k / 423.6k / 497.6k` | `59.30%` | `78.61` | `55.52%` | `90.00%` | `8.75%` | — | `5.100` | `0.0028` |
| `pl96` 2-ply `all` | `0.05` | `337,580 ± 2,389` | `370.0k / 435.6k / 486.4k` | `78.35%` | `89.58` | `55.38%` | `90.54%` | `8.19% (53.1%)` | — | `5.507` | `0.0444` |
| `pl96` 3-ply `4×4` | `0.05` | `344,524 ± 2,264` | `375.2k / 436.4k / 498.8k` | `81.40%` | `91.28` | `55.51%` | `90.96%` | `7.78% (56.1%)` | `3.42% (43.7%)` | `5.572` | `0.1294` |
| `pl96` 3-ply `6×3` | `0.05` | `344,686 ± 2,259` | `375.2k / 436.4k / 498.8k` | `81.40%` | `91.30` | `55.53%` | `90.99%` | `7.74% (56.2%)` | `3.39% (43.9%)` | `5.572` | `0.1396` |
| `pl96` 1-ply | `0.08` | `298,510 ± 2,960` | `354.0k / 424.0k / 497.6k` | `59.55%` | `78.98` | `55.64%` | `90.47%` | `8.54%` | — | `5.126` | `0.0028` |
| `pl96` 2-ply `all` | `0.08` | `338,078 ± 2,378` | `373.6k / 426.8k / 485.2k` | `78.40%` | `89.74` | `55.39%` | `91.00%` | `7.98% (53.1%)` | — | `5.519` | `0.0433` |
| **`pl96` 3-ply `4×4`** | **`0.08`** | **`347,050 ± 2,229`** | `377.2k / 435.6k / 518.8k` | **`82.45%`** | `91.76` | `55.69%` | `91.51%` | `7.48% (56.9%)` | `3.22% (43.8%)` | `5.598` | `0.1231` |
| `pl96` 3-ply `6×3` | `0.08` | `346,682 ± 2,237` | `376.8k / 435.6k / 518.8k` | `82.50%` | `91.72` | `55.65%` | `91.50%` | `7.48% (56.9%)` | `3.22% (43.8%)` | `5.593` | `0.1339` |
| `pl96` Uncapped 1-ply | `0.05` | `698,956 ± 15,027` | `495.2k / 1.67M / 3.22M` | `59.30%` | `185.35` | `55.48%` | `89.65%` | `9.09%` | — | `5.335` | `0.0028` |
| `pl96` Uncapped 2p (`200g`) | `0.05` | `1,351,232 ± 72,307` | `1.13M / 3.01M / 3.24M` | `78.00%` | `359.24` | `55.26%` | `90.31%` | `8.42% (53.2%)` | — | `5.865` | `0.0490` |
| `pl96` Standalone NNUE | — | `277,148 ± 2,975` | `325.6k / 418.4k / 501.2k` | `51.50%` | `75.43` | `53.60%` | — | — | — | `4.864` | `0.0033` |
| `pl94` 1-ply | `0.03` | `287,893 ± 3,249` | `344.0k / 440.4k / 524.0k` | `50.35%` | `72.99` | `58.99%` | `89.39%` | `9.56%` | — | `5.122` | `0.0028` |
| `pl94` 2-ply `all` | `0.03` | `330,917 ± 2,844` | `378.8k / 443.2k / 538.8k` | `69.10%` | `84.34` | `58.55%` | `89.58%` | `9.36% (48.8%)` | — | `5.547` | `0.0501` |
| `pl94` 3-ply `4×4` | `0.03` | `343,071 ± 2,651` | `382.0k / 444.4k / 538.8k` | `74.85%` | `87.46` | `58.52%` | `89.93%` | `9.01% (51.0%)` | `4.42% (38.3%)` | `5.660` | `0.1617` |
| `pl94` 3-ply `6×3` | `0.03` | `342,234 ± 2,676` | `382.4k / 444.0k / 538.8k` | `74.15%` | `87.19` | `58.58%` | `89.96%` | `8.98% (50.9%)` | `4.41% (37.9%)` | `5.651` | `0.1755` |
| `pl94` 1-ply | `0.05` | `288,638 ± 3,244` | `343.6k / 441.6k / 524.0k` | `50.20%` | `73.10` | `59.06%` | `89.56%` | `9.57%` | — | `5.135` | `0.0028` |
| `pl94` 2-ply `all` | `0.05` | `332,558 ± 2,801` | `378.8k / 442.8k / 539.6k` | `69.45%` | `84.71` | `58.59%` | `89.94%` | `9.16% (49.5%)` | — | `5.575` | `0.0491` |
| **`pl94` 3-ply `4×4`** | **`0.05`** | **`344,052 ± 2,624`** | **`382.4k / 443.6k / 539.6k`** | `74.95%` | `87.60` | **`58.62%`** | `90.31%` | `8.78% (51.5%)` | `4.26% (37.9%)` | `5.676` | `0.1548` |
| `pl94` 3-ply `6×3` | `0.05` | `343,162 ± 2,642` | `382.4k / 443.2k / 539.6k` | `74.20%` | `87.37` | `58.63%` | `90.29%` | `8.81% (51.4%)` | `4.28% (37.2%)` | `5.668` | `0.1698` |
| `pl94` Uncapped 1-ply | `0.05` | `548,579 ± 11,974` | `387.2k / 1.29M / 3.35M` | `50.20%` | `138.90` | `59.09%` | `89.11%` | `10.00%` | — | `5.329` | `0.0028` |
| `pl94` Uncapped 2p (`200g`) | `0.05` | `879,142 ± 60,729` | `612.8k / 2.24M / 3.39M` | `63.00%` | `225.70` | `58.00%` | `88.43%` | `10.69% (45.4%)` | — | `5.665` | `0.0624` |
| `pl94` Standalone NNUE | — | `266,029 ± 3,301` | `307.6k / 436.0k / 520.8k` | `43.85%` | `68.71` | `57.58%` | — | — | — | `4.824` | `0.0033` |

##### E. Final Untouched Held-Out Gate (`seed = 700,000`, L19 NES, `2,000g` paired, `m = 0.05`, `16T` CCX43)
| Model & Config | Score (Mean ± SE) | Med / p90 / Max | `Goal(100l)` | Lines | TRT | TB Hit | `allOut` (`ply2TB2`) | `ply3` (`ply3TB3`) | `empPL975` | `ms/mv` |
|---|---:|---|---:|---:|---:|---:|---|---|---:|---:|
| `eval1ply` (`aggro`, zero TB) | `102,811 ± 2,106` | `77.6k / 236.8k / 482.0k` | `2.60%` | `29.32` | `50.31%` | — | — | — | `2.721` | `0.0006` |
| `5M` `bp5m_pl95_r2` 2-ply `all` | `337,080 ± 2,456` | `375.2k / 436.4k / 502.0k` | `75.90%` | `88.84` | `55.97%` | `85.80%` | `13.03% (55.4%)` | — | `5.544` | `0.0712` |
| `5M` `bp5m_pl95_r2` 3-ply `6×3` | `349,119 ± 2,227` | `378.0k / 436.8k / 502.0k` | **`82.25%`** | `91.84` | `56.09%` | `86.29%` | `12.54% (58.2%)` | `5.25% (46.7%)` | `5.656` | `0.2312` |
| `15M` `bp15m_pl95_r2` 1-ply | `298,142 ± 3,125` | `357.6k / 438.0k / 505.6k` | `55.85%` | `76.68` | `57.89%` | `90.30%` | `8.81%` | — | `5.184` | `0.0028` |
| `15M` `bp15m_pl95_r2` 2-ply `top-6` | `334,975 ± 2,660` | `378.4k / 440.4k / 505.6k` | `72.15%` | `86.34` | `57.69%` | `90.93%` | `8.18% (51.9%)` | — | `5.565` | `0.0146` |
| `15M` `bp15m_pl95_r2` 2-ply `all` | `340,425 ± 2,546` | `379.2k / 440.4k / 505.6k` | `75.05%` | `88.08` | `57.39%` | `90.67%` | `8.43% (51.8%)` | — | `5.612` | `0.0459` |
| **`15M` `bp15m_pl95_r2` 3-ply `4×4`** | **`351,817 ± 2,320`** | **`380.8k / 440.4k / 505.6k`** | `80.60%` | `91.14` | `57.29%` | `91.01%` | `8.08% (54.5%)` | `3.68% (41.8%)` | **`5.718`** | **`0.1409`** |
| **`15M` `bp15m_pl95_r2` 3-ply `6×3`** | **`351,469 ± 2,333`** | **`380.8k / 440.8k / 505.6k`** | `80.50%` | `91.02` | `57.33%` | `91.03%` | `8.07% (54.7%)` | `3.66% (42.0%)` | `5.712` | `0.1526` |
| `15M` Uncapped 1-ply (`2,000g`) | `656,095 ± 14,313` | `451.2k / 1.57M / 3.33M` | `55.85%` | `168.84` | `57.83%` | `89.79%` | `9.31%` | — | `5.408` | `0.0028` |
| `15M` Uncapped 2-ply `all` (`200g`) | **`1,213,090 ± 66,809`** | `971.6k / 2.94M / 3.28M` | `79.50%` | `316.92` | `56.63%` | `90.09%` | `8.97% (51.7%)` | — | `6.015` | `0.0525` |
| `15M` Standalone 171 KB NNUE | **`277,316 ± 3,118`** | `332.8k / 422.0k / 540.4k` | `48.80%` | `73.00` | `56.15%` | — | — | — | `4.924` | `0.0033` |

---

### Phase NNB-5 — Dig Crisis Benchmark Suite & Crisis Search Investigation (Local Mac, `8T` / `4` P-cores)

**Objective:** Diagnose why `bp15m_pl95_r2` (`351.8k`, `80.6%` Goal) plateaus despite `1-ply → 2-ply → 3-ply` still showing big jumps, build a fast isolated triple-miss **Dig Crisis Benchmark Suite** (`SRDIG001`), and systematically benchmark pure-search crisis specialists before designing neural-evaluator upgrades. Held-out **`seed = 700,000`** remains strictly untouched.

#### 1. [x] Pre-Suite Diagnostic Probes (`scratch/tt_probe.cpp`, `scratch/ply3_trigger_ab.cpp`)
- **Transposition duplicate rate on 50 real `15M` double-miss turns:** `b2` nodes `2.2%`, `b3` OUT leaves `11.7%` (`1.13×` theoretical speedup cap), `4-ply K3=3` `b3` nodes `21.3%` (`1.27×` cap). Conclusion: transposition tables are NOT worth the complexity at 3-ply.
- **Ply-3 trigger scope A/B (`400g` paired, `seed = 30,000,000`, `bp15m_pl95_r2`, `m = 0.05`, `4×4`):**
  - Histogram of ply-2 TB-hitting next pieces on `allOut` turns (`n = 7,662`): `0/7: 45.5%`, `1/7: 14.6%`, `2/7: 14.2%`, `3/7: 11.3%`, `4/7: 8.7%`, `5/7: 3.9%`, `6/7: 1.5%`, `7/7: 0.3%`.
  - Current `0/7` double-miss trigger: `352,451` (`81.75%` Goal, `0.226 ms/mv`) vs. all-`allOut` missing pieces: `352,981` (`+530`, `82.25%`, `0.415 ms/mv`) vs. all-`allOut` all OUT ply-2: `353,194` (`+743`, `82.25%`, `0.472 ms/mv`). Current `0/7` trigger already captures `~94%` of full `allOut` 3-ply gain at half the cost.

#### 2. [x] Dig Crisis Benchmark Suite (`SRDIG001`, commit `75dc648`)
- **Files:** `experimental/das_tablebase/nnb/nnb_dig_suite_20row.hpp`, `experimental/das_tablebase/nnb/dig_benchmark_nnb_20row.cpp`, Test 8 in `experimental/das_tablebase/nnb/nnb_tb_test.cpp`.
- **Verification & 3-Reviewer Sign-Off:** `nnb_tb_test` (`9/9` suites, `28,924` assertions PASS), `npm run cpp_test_unit` (`80/80` PASS), `npm run precompute_static_lint` (`0` offenses), `-Wall -Wextra -Werror` & `-DNDEBUG` clean, `1T == 4T` harvest bit-identical & eval identical, zero `___chkstk_darwin`. **Logic**, **Perf & Scale**, **Readability** findings all fixed (removed `Timeout` self-grading NNUE fallback, unified physical `sampleNextPiece` environment transitions, dynamic atomic work-stealing + adaptive harvest batching, symmetric `SRDIG001` record validation & hostile-file tests).
- **Harvested Suite (`experimental/das_tablebase/data/l19_nnb/dig_suite_l19_500.dig.bin`, gitignored):**
  - `500` independent triple-miss positions (`<= 1` per game, objective `isPlayableDigState20` filter) harvested from `1,020` games (`49.0%` yield, `22.27s` on `8T`) on disjoint `seed = 40,000,000` using `bp15m_pl95_r2` (`allOutPly2=all`, `allOutPly3=4x4`, `m=0.05`).
  - Distribution: `avgMaxH = 10.71` (`H>=10: 69.2%`, `H>=12: 39.8%`, `H>=14: 13.2%`), `avgHoles = 2.57`, **`fitsK16 = 100.0%`** (`>=10h: 0.0%`).
- **Scoring Contract:** Paired futures on disjoint `seed = 50,000,000` (domain-XOR + `splitmix64`), `maxPieces = 60`, authoritative `bp15m_pl95_r2.nnb.tb.bin` healthy recovery floor `V_TB(b', cur) >= 2.00`, exact discounted Bellman return `RecoveryVal = earnedNorm + discSoFar * V_TB` (`0.0` continuation on `TopOut` or unrecovered `Timeout` — zero self-grading), cluster-robust SE across the `500` independent boards.

#### 3. [x] Dig Suite Search Ladder (`dig_suite_l19_500.dig.bin`, `bp15m_pl95_r2`, `m = 0.05`, `seed = 50,000,000`)

##### A. Full `500 × 4 = 2,000` Paired Episodes (Expectimax Depth/Width Ladder + Legacy `eval1ply`)
| Agent | `RecoveryVal` (± cluster-SE) | `Recovered (V≥2.0)` | `TopOut` | `Timeout` | `AnyTB` | `Cond. Pieces / Lines` | `ms/mv` (`8T` wall) |
|---|---:|---:|---:|---:|---:|---|---:|
| `tb-only` (1-ply, no NN) | `0.1396 ± 0.0088` | `0.15% ± 0.09%` | `99.85%` | `0.00%` | `0.80%` | `4.7 / 3.3` | `0.0003` |
| Legacy `eval1ply (AGGRO)` | `0.7940 ± 0.0276` | `27.70% ± 1.30%` | `70.30%` | `2.00%` | `30.75%` | `14.9 / 7.7` | `0.001` |
| Legacy `eval1ply (SAFE)` | `0.7937 ± 0.0275` | `28.70% ± 1.32%` | `68.70%` | `2.60%` | `31.75%` | `15.1 / 7.9` | `0.001` |
| Standalone `171 KB NNUE` (`--nn-only`, 1-ply) | `0.7789 ± 0.0283` | `29.05% ± 1.35%` | `70.70%` | `0.25%` | `31.65%` | `11.4 / 6.3` | `0.0053` |
| Hybrid `1-ply` | `0.7782 ± 0.0284` | `28.95% ± 1.35%` | `70.85%` | `0.20%` | `31.60%` | `11.2 / 6.2` | `0.0055` |
| Hybrid `2-ply all` | `1.3178 ± 0.0288` | `52.50% ± 1.53%` | `46.70%` | `0.80%` | `53.70%` | `14.1 / 7.7` | `0.7788` |
| Hybrid `3-ply 4×4` (champ) | `1.4788 ± 0.0281` | `59.45% ± 1.54%` | `39.50%` | `1.05%` | `60.45%` | `14.2 / 7.8` | `4.4709` |
| Hybrid `3-ply 6×6` | `1.4982 ± 0.0273` | `60.50% ± 1.51%` | `38.40%` | `1.10%` | `61.50%` | `14.3 / 7.8` | `10.1889` |
| Hybrid `3-ply 8×6` | `1.5009 ± 0.0272` | `60.65% ± 1.51%` | `38.10%` | `1.25%` | `61.70%` | `14.4 / 7.8` | `13.3641` |
| `3-ply 4×4 + 4-ply 2×2×1` *(reverted)* | `1.4897 ± 0.0273` | `59.90% ± 1.53%` | `39.30%` | `0.80%` | `60.75%` | `14.3 / 7.8` | `10.5693` |
| `3-ply 4×4 + 4-ply 3×2×1` *(reverted)* | `1.4968 ± 0.0271` | `60.45% ± 1.53%` | `38.70%` | `0.85%` | `61.30%` | `14.3 / 7.9` | `13.8156` |

*Note on Stage-3 4-ply beam:* Cleanly verified (`10/10` suites, `28,965` assertions, Logic PASS, Perf & Scale PASS, zero `___chkstk_darwin`), then **reverted** after `4-ply 3×2×1` (`60.45%`, `13.8 ms/mv`) failed to beat `3-ply 6×6` (`60.50%`, `10.2 ms/mv`) due to 1-ply NNUE interior screening blindness (`K2=2, K3=1`) and `75.7%` of ply-4 turns still missing the TB (`ply4AnyTB4 = 24.33%`).

##### B. Paired `500 × 1 = 500` Episodes (Legacy StackRabbit `200ms b=-2` NNB vs. TB-Grounded Paired Rollouts)
| Agent (`500 × 1` identical paired futures) | `RecoveryVal` | `Recovered (V≥2.0)` | `TopOut` | `Timeout` | `AnyTB` | `Cond. P / L` | Wall |
|---|---:|---:|---:|---:|---:|---|---:|
| Hybrid `3-ply 4×4` (reference) | `1.4527 ± 0.0439` | `58.80% ± 2.20%` | `40.40%` | `0.80%` | `60.20%` | `13.9 / 7.7` | `33.8s` (`8T`) |
| Legacy SR `200ms b=-2` (`len=8`, `AGGRO`, NNB `rt=60` path) | `1.4629 ± 0.0402` | **`64.40% ± 2.14%`** | **`31.60%`** | `4.00%` | **`65.40%`** | `19.3 / 10.2` | `517.1s` (`4T`, `193.5 ms/mv` 1T) |
| `[1]` `Eval-AGGRO` rollouts (`TripleMiss`, `all→top6`, `32+96`, `L=10`, `TB+NN`) | **`1.5516 ± 0.0420`** | `62.80% ± 2.16%` | `34.40%` | `2.80%` | `64.40%` | `15.2 / 8.1` | `69.0s` (`8T`) |
| `[2]` `Eval-SAFE` rollouts (`TripleMiss`, `all→top6`, `32+96`, `L=10`, `TB+NN`) | `1.5407 ± 0.0418` | `62.20% ± 2.17%` | `35.40%` | `2.40%` | `63.80%` | `15.2 / 8.2` | `73.8s` (`8T`) |
| `[3]` `Eval-AGGRO` rollouts (`TripleMiss`, `all→top6`, `32+96`, `L=14`, `TB+NN`) | `1.5216 ± 0.0415` | `62.60% ± 2.17%` | `34.80%` | `2.60%` | `64.00%` | `16.5 / 8.8` | `95.6s` (`8T`) |
| `[4]` `Eval-AGGRO` rollouts (`DoubleMiss` no 3-ply, `all→top6`, `32+96`, `L=10`, `TB+NN`) | `1.5462 ± 0.0421` | `61.60% ± 2.18%` | `35.20%` | `3.20%` | `62.80%` | `15.7 / 8.4` | `66.7s` (`8T`) |
| `[5]` `Hybrid-1ply NNUE` rollouts (`TripleMiss`, `top8→top4`, `16+48`, `L=10`, `TB+NN`) | `1.4566 ± 0.0426` | `58.40% ± 2.21%` | `41.20%` | `0.40%` | `59.80%` | `14.2 / 7.7` | `135.3s` (`8T`) |

#### 4. [x] Full-Game Paired Validation (`1,000g`, `seed = 30,000,000`, L19 `100l`, `8T`) & Zero-Diff Game Split
| Arm (`bp15m_pl95_r2`, `m = 0.05`) | Mean Score | Paired `ΔScore` vs Base | Goal % (`ΔGoal`) | TRT % | `RollTurns` | `ms/mv` (`8T`) |
|---|---:|---:|---:|---:|---:|---:|
| `[Base]` Hybrid `3-ply 4×4` | `350,702 ± 3,299` | — | `80.80%` | `57.20%` | `0.00%` | `0.236` |
| **`[1A]` `TripleMiss` `Eval-AGGRO` (`32+96`, `L=10`, `TB+NN`)** | **`352,427 ± 3,227`** | **`+1,725 ± 2,085` (`z=+0.83`)** | **`82.40%` (`+1.60%`)** | `56.88%` | `2.08%` | `0.415` |
| `[1B]` `TripleMiss` `Eval-AGGRO` FAST (`16+48`, `L=10`, `TB+NN`) | `350,850 ± 3,238` | `+147 ± 2,209` (`z=+0.07`) | `81.50%` (`+0.70%`) | `56.84%` | `2.19%` | `0.378` |
| `[1C]` `DoubleMiss` NO-3PLY (`32+96`, `L=10`, `TB+NN`) | `351,354 ± 3,236` | `+651 ± 2,589` (`z=+0.25`) | `81.60%` (`+0.80%`) | `56.89%` | `4.21%` | `0.461` |
| `[1D]` `TripleMiss` `Eval-AGGRO` (`32+96`, `L=8`, Legacy `fastEval` leaf) | `347,576 ± 3,354` | `-3,126 ± 2,201` (`z=-1.42`) | `81.90%` (`+1.10%`) | `56.68%` | `1.77%` | `0.427` |

- **Game-level crisis exposure breakdown (`seed = 30,000,000`, `1,000g` `[Base]` `3-ply 4×4`):**
  - `Any allOut`: **`98.2%`** (`982/1000`) | `Any DoubleMiss`: **`74.3%`** (`743/1000`) | `Any TripleMiss`: **`45.3%`** (`453/1000`).
  - **NO Triple-Miss (`547/1000 = 54.7%`):** **`Goal = 100.00%` (`547/547`)**, `MeanScore = 400,631` — **100% zero-diff for any triple-miss-only specialist!**
  - **HIT Triple-Miss (`453/1000 = 45.3%`):** `Goal = 57.62%` (`261/453`), `MeanScore = 290,413` (`192/192` losses). Conditional on these `453` active games, `[1A]` delivered **`+3,808` pts/game** and **`+3.53%` Goal** (`57.62% → 61.15%`).
- **Benchmarking rule going forward:** Because `54.7%` of 100-line games never hit a triple-miss, screen crisis/dig improvements first on `dig_suite_l19_500.dig.bin` (`100%` active signal, `±1.5%` SE at `500×4`), and when validating on full games report both unconditional paired `ΔScore` and conditional `ΔScore` on the active/diverged game subset (plus `allOut`/`DoubleMiss` incidence when changing the neural evaluator).

---

### Phase NNB-5B — Digout Teacher Distillation & Data vs. Architecture (Detailed Design)

**Root Cause Targeted:** In `experimental/das_tablebase/nnb/nnb_nnue_20row.hpp` (`sampleNnbDistillDataset20`), every playable out-of-TB child (`fitsKey == true`, `cid == INVALID_BOARD_ID`, next piece can spawn) is currently **dropped from supervision** (only in-TB boards get `V_TB` and dead/`>=10`-hole boards get `0.0`). Consequently, `bp15m_pl95_r2.nn.bin` has **zero supervised value or ranking targets anywhere on the messy `H = 9–15`, `2–6`-hole digout manifold**.

**Core Experimental Principle:** Freeze **one shared digout teacher dataset (`SRDIGT01`)** on disk so Experiments **5B.1 (Data Control)**, **5B.2 (NNUE Dig Features)**, and **5B.3 (2D CNN)** train on identical boards and targets, cleanly decoupling **data starvation** from **feature engineering** and **spatial architecture**.

#### 0. Seed Hygiene & Evaluation Contract (Non-Negotiable)
- **Disjoint seeds:** Clean TB distillation `20,000,000` | Full validation `30,000,000` | Dig Suite harvest `40,000,000` | Dig Suite eval `50,000,000` | **Digout Teacher harvest `60,000,000`** | **Held-out gate `700,000` (STRICTLY UNTOUCHED)**.
- **Standard evaluation ladder for every trained checkpoint:**
  1. Offline calibration: Clean TB `valMAE` / `top1` / `regret`, Digout Teacher held-out `digValMAE` / `digTop1` (by Tier 1/2/3), and strict OOD monotonicity (`clean_H12 > clean_H14 >= clean_H16`, near/below `0`).
  2. Fast Dig Suite screen (`dig_suite_l19_500.dig.bin`, `500×4 = 2,000` paired episodes, `seed = 50,000,000`): `nn-only` (`0.15s`), `2-ply all` (`26s`), and `3-ply 4×4` (`2.5m` on top candidates).
  3. Full `2,000g` Level 19 `100l` paired validation (`seed = 30,000,000`, `m = 0.05` + `m` sweep if needed): report unconditional ΔScore/Goal/TRT **and** conditional ΔScore/Goal on active `allOut` / `DoubleMiss` / `TripleMiss` subsets (accounting for the `54.7%` zero-diff triple-miss split).

#### 1. Shared Frozen Digout Teacher Dataset (`SRDIGT01`)
- **Files:** `experimental/das_tablebase/nnb/nnb_dig_teacher_20row.hpp` (binary format, strict symmetric write/load validation, atomic `.tmp.<pid>` + `rename`) and `experimental/das_tablebase/nnb/harvest_dig_teacher_nnb_20row.cpp` (deterministic batched `1T == MT` parallel harvester).
- **Binary layout (`experimental/das_tablebase/data/l19_nnb/dig_teacher_l19.bin`, gitignored, `~87 MB` for `60k` decisions):**
  - `DigTeacherHeader` (`64 B`): `magic="SRDIGT01"`, `version=1`, `numDecisions`, `totalMoves`, `level`, `rngMode`, `discountMode`, `nnbMode`, `reserved0=0`, `gamma`, `harvestSeed`, `rolloutHorizon`, `rolloutCount`.
  - `DigTeacherDecisionRec[numDecisions]` (`56 B` each): raw `uint16_t rows[20]` (preserves `!fitsKey` boards), `moveOffset`, `moveCount`, `curPiece`, `crisisTier` (`1 = allOut/ply2TB2`, `2 = DoubleMiss/ply3TB3`, `3 = TripleMiss`), `hasRolloutQ`, `sourceGame` (enables exact game-level train/val split with zero board correlation leakage!), `vParentBellman`.
  - `DigTeacherMoveRec[totalMoves]` (`56 B` each): raw `uint16_t afterRows[20]`, `linesCleared`, `flags` (`inTb`, `isTerminal`, `childSupervised`), `contBellman` (`float`), `qBellman` (`float`), `qRollout` (`float`).
- **Harvest policy (`~60,000` decisions = `~1.5M` labeled child boards, `~4–5 min` one-time on Mac `8T`):**
  - Play `bp15m_pl95_r2` (`allOutPly2=all`, `allOutPly3=4x4`, `m=0.05`) on `seed = 60,000,000` (`80%` greedy + `20%` recovery/danger `ε = 0.15` for broad `H = 8..16`, `1..8`-hole coverage).
  - Cap `<= 8` captured decisions per game (spaced along digout streaks) so `60k` decisions span `~15,000–25,000` independent games with low autocorrelation.
  - Balanced tier quotas: **`~30%` Tier 1 (`allOut` with `ply2TB2`)**, **`~30%` Tier 2 (`DoubleMiss` with `ply3TB3`)**, **`~40%` Tier 3 (`TripleMiss`)**.
  - Reserve `sourceGame % 12 == 0` (`~5,000` decisions from disjoint games) as the held-out Digout validation split.
- **Exact dual teacher targets stored per legal move `m = 0..pl.count-1`:**
  1. **Bellman multi-ply continuation (`contBellman`, `qBellman = rew + dFac * contBellman`):**
     - `inTb` → exact `tb.continuationById(cid, curPiece)`.
     - `isTerminal` (`!fitsKey || !anyPieceHasLegalMove10Hz`) → exact `0.0`.
     - Playable OUT child → exact `evalPostLockExpectimax1Ply(b1, curPiece, ctx)` (`expGrounded` if `anyBestTb` else `expNonNeg`) on Tier 1 and lower-ranked moves, and **2-ply post-lock beam (`3-ply` total depth, `k2 = 4`)** on top-`K1` (`K1 = 6`) moves of Tier 2 & Tier 3. Strictly on `V_TB`'s scale (`[0, theoreticalMax]`), zero `eval.cpp` dependency, iteratable across rounds.
  2. **Long-horizon rollout ranking (`qRollout`, Tier 3 `TripleMiss`):**
     - `N = 64` paired `Eval-AGGRO` TB-grounded rollouts (`L = 10`, early-stop on TB hit with exact `V_TB`, `0` on top-out, `max(0, V_nn - 0.05)` at horizon `L = 10`, deterministic board-hashed paired NES sequences) on every legal move.
     - Used **strictly for shift-invariant Boltzmann move-ranking CE** (`--dig-rank-source=rollout`), transferring `10`-piece digout instincts without depressing absolute value calibration on mixed IN/OUT turns.

#### 2. Training Integration (`train_nn_nnb_20row.cpp` + `nnb_nnue_20row.hpp`)
- Add `float sampleWeight = 1.0f` to `NnbLabeledDecision20` (default `1.0f` for 100% backward compatibility) and support mixing `--dig-teacher=PATH` with `--dig-frac=F` (`0.0..0.9`) and `--dig-rank-source=bellman|rollout`:
  - Keep full clean TB distillation set (`~300k` decisions) AND all `~55k` unique training digout decisions in memory simultaneously; normalize per-decision weights so total clean gradient share = `1 - digFrac` and total digout gradient share = `digFrac` (zero duplicate-struct RAM bloat).
  - Validate `--dig-teacher` header (`level`, `rngMode`, `discountMode`, `nnbMode`, `gamma`) strictly against `--tb`; reject `--dig-frac` / `--dig-rank-source` without `--dig-teacher`.
  - Log separate clean-TB and digout-teacher (Tier 1/2/3) validation metrics every run.
- **Verification & 3-Reviewer Gate (before training):** Add Test 9 in `nnb_tb_test.cpp` (`SRDIGT01` symmetric I/O & hostile-file rejection, `sampleWeight` finite-difference gradient check, teacher Bellman/rollout invariants), verify `1T == 4T` harvest determinism, zero `___chkstk_darwin`, `cpp_test_unit` (`80/80`), `precompute_static_lint` (`0`), and **Logic / Perf & Scale / Readability** reviewer sign-off.

#### 3. Step-by-Step Experiment Ladder
1. **[x] Experiment 5B.1 — Pure Data Control (Existing `128×64` NNUE, `272` features, `SRNNN002`):**
   - **Infrastructure & 3-Reviewer Gate (commit `dcb236e`):** Built `nnb_dig_teacher_20row.hpp`, `harvest_dig_teacher_nnb_20row.cpp`, `evalPostLockExpectimax2PlyBeam`, weighted `--dig-teacher` training in `train_nn_nnb_20row.cpp`, and Test 9 in `nnb_tb_test.cpp`. Independent **Logic / Perf & Scale / Readability** review passed after fixing all HIGH/MEDIUM findings (playable `!fitsKey` labeling, decision-wide TB-margin grounding, consistent Tier-2 depth across moves, 2-phase work-stealing batching, hoisted `tmpBuf` for zero `___chkstk_darwin`, upfront teacher validation & `--dig-val-mod=1` guard). Verified `10/10` NNB tests (`33,658` assertions), `80/80` `cpp_test_unit`, `0` `precompute_static_lint`, and `1T == 4T` bit-identical harvest parity.
   - **Frozen Shared Teacher (`experimental/das_tablebase/data/l19_nnb/dig_teacher_l19.bin`, gitignored):** Harvested **`12,000` decisions (`244,194` labeled messy child boards)** across `2,331` disjoint games (`seed = 60,000,000`, `209.8s` on `8T`): exact `3,600` Tier 1 (`allOut/TB2`), `3,600` Tier 2 (`DoubleMiss`, consistent 3-ply `tier2K2 = 3`), `4,800` Tier 3 (`TripleMiss`, `N = 32, L = 10` paired `Eval-AGGRO` TB-grounded rollouts). Disjoint game-level val split `sourceGame % 12 == 0` (`11,061` train / `939` val).
   - **6-Arm Mix & Ranking Sweep (warm-started from `bp15m_pl95_r2.nn.bin`, `20` epochs, `lr = 1e-3 -> 5e-5`, `300k` clean + `11,061` dig, `seed = 20,000,000`, `~59s/arm`):**

| Arm (`128×64`, `272` feat) | Clean `valMAE` / `top1` | OOD `H12 / H14 / H16 / spire18` | Dig Suite `nn-only` (`0.18s`) | Dig Suite `2-ply all` (`28–30s`) | Dig Suite `3-ply 4×4` (`150–168s`) |
|---|---:|---|---:|---:|---:|
| **Baseline `bp15m_pl95_r2`** | `0.036 / 90.4%` | clean monotonic | `0.7789` (`29.05%` rec, `70.7%` TO) | `1.3178` (`52.50%`, `46.7%` TO) | `1.4788` (`59.45%`, `39.5%` TO) |
| `dig5b1_bellman_25` (`eval.cpp`-free) | `0.0376 / 90.37%` | `+0.044 / -0.034 / -0.031 / -0.384` | `1.1763` (`44.85%`, `54.2%` TO) | `1.4718` (`60.50%`, `37.2%` TO) | — |
| **`dig5b1_bellman_50` (`eval.cpp`-free)** | `0.0413 / 89.75%` | **`+0.073 / -0.033 / -0.021 / -0.280`** | `1.1860` (`45.35%`, `53.1%` TO) | `1.4818` (`61.45%`, `37.4%` TO) | **`1.5994` (`66.90%`, `32.0%` TO!)** |
| `dig5b1_bellman_70` (`eval.cpp`-free) | `0.0454 / 88.96%` | `+0.109 / +0.017 / +0.030 / -0.190` | `1.1921` (`46.00%`, `52.7%` TO) | `1.4927` (`61.10%`, `36.9%` TO) | — |
| **`dig5b1_rollout_25`** | **`0.0385 / 90.31%`** | **`+0.132 / -0.035 / -0.030 / -0.447`** | `1.1938` (`44.30%`, `53.7%` TO) | `1.5018` (`61.50%`, `36.6%` TO) | **`1.6048` (`65.60%`, `33.1%` TO!)** |
| `dig5b1_rollout_50` | `0.0424 / 89.30%` | `+0.110 / -0.002 / +0.586! / +0.084` | `1.2163` (`45.80%`, `52.0%` TO) | `1.5010` (`61.40%`, `37.3%` TO) | — |
| `dig5b1_rollout_70` | `0.0467 / 88.56%` | `+0.075 / +0.050 / +0.928! / +0.031` | **`1.2432` (`47.45%`, `50.0%` TO)** | **`1.5128` (`61.35%`, `37.0%` TO)** | — |

   - **Full-Game Level 19 `100l` Paired Validation (`1,000g`, `seed = 30,000,000`, `m = 0.05`, `8T`):**

| Model & Search Mode | Score ± SE | Goal (`100l`) | Lines | TRT | TB Hit | `allOut` / `ply3` | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline `bp15m_pl95_r2` `2-ply all` (`2,000g` ref) | `342,121` | `~77.5%` | — | — | — | — | `0.10 ms/mv` |
| Baseline `bp15m_pl95_r2` `3-ply 4×4` (`1,000g` paired) | `350,702 ± 3,299` | `80.80%` | `91.02` | `57.20%` | `91.07%` | `8.04% / 3.74%` | `0.33 ms/mv` |
| `dig5b1_bellman_50` `2-ply all` (`eval.cpp`-free) | `344,353 ± 3,509` | `79.40%` | `89.63` | `56.88%` | `90.26%` | `8.68% / —` | `0.104 ms/mv` |
| `dig5b1_rollout_25` `2-ply all` | `347,002 ± 3,405` | `80.60%` | `90.29` | `56.89%` | `90.46%` | `8.56% / —` | `0.095 ms/mv` |
| **`dig5b1_rollout_70` `2-ply all`** | **`350,427 ± 3,392`** | **`81.10%`** | `90.72` | `57.29%` | `90.17%` | `8.66% / —` | **`0.103 ms/mv`** |
| **`dig5b1_bellman_50` `3-ply 4×4` (`eval.cpp`-free)** | **`353,091 ± 3,191`** | **`83.10%`** | **`91.95`** | `56.84%` | `90.41%` | `8.52% / 4.01%` | `0.338 ms/mv` |
| **`dig5b1_rollout_25` `3-ply 4×4`** | **`353,589 ± 3,199`** | **`83.00%`** | `91.83` | `57.01%` | `90.64%` | `8.39% / 3.90%` | `0.322 ms/mv` |

   - **Key 5B.1 Findings:**
     - **Data starvation confirmed as a huge bottleneck:** On the exact same `128×64` NNUE (`272` features), `nn-only` jumped `+18.4%` recovery (`29.05% -> 47.45%`), `2-ply all` jumped `+9.0%` (`52.50% -> 61.50%`, beating baseline `3-ply 4×4` at `5×` faster speed), and `3-ply 4×4` jumped **`+7.45%` recovery (`59.45% -> 66.90%` on `bellman_50`, `TopOut 39.5% -> 32.0%`; `1.6048` RecoveryVal on `rollout_25`)** — surpassing **both** Legacy StackRabbit `200ms depth=8` (`64.4%` on 500×1) and Scratch `Eval-AGGRO` Rollouts (`62.8% / 1.552`) at `4.5–5.1 ms/mv`!
     - **Full-game Level 19 `100l` jumped `+2,887` Score and `+2.30%` Goal (`80.80% -> 83.10%`)** unconditionally (equivalent to **`~+5.1%` Goal and `+6.4k` Score on the `45.3%` active Triple-Miss game subset**!).
     - **Pure `eval.cpp`-free Bellman (`bellman_50`) matched/beat `rollout_25` at `3-ply 4×4`** (`66.90%` vs `65.60%` Dig Suite recovery; `83.10%` vs `83.00%` full-game Goal) with spotless OOD (`H16 = -0.021`). Meanwhile `rollout` at `digFrac >= 0.50` spiked `clean_H16` (`+0.586` / `+0.928`) because high-weight Tier-3 rollout ranking loosened the `H >= 12` terminal boundary, whereas `digFrac = 0.25` kept `clean_H16 = -0.030`.
   - **Round-2 Iterative Bellman Bootstrapping (`dig_teacher_l19_r2.bin`, `100% eval.cpp`-free):**
     - Harvested `16,000` pure-Bellman decisions (`328,039` labeled messy children across `3,022` disjoint games on `seed = 61,000,000`, `271.5s` on `8T`: `4,800` T1 / `4,800` T2 `tier2K2=3` / `6,400` T3, `--rollout-n=0`) using `dig5b1_bellman_50.nn.bin` at the leaves (`14,601` train / `1,399` val via `sourceGame % 12 == 0`).
     - **Dig Suite (`500×4 = 2,000` ep, `seed = 50,000,000`) & Full-Game Level 19 `100l` (`2,000g`, `seed = 30,000,000`, `m = 0.05`):**

| Model (`128×64`, `272` feat, `eval.cpp`-free) | Clean `valMAE` / OOD `H12/H14/H16/s18` | Dig Suite `nn-only` | Dig Suite `2-ply all` | Dig Suite `3-ply 4×4` | `2,000g` L19 `2-ply all` | `2,000g` L19 `3-ply 4×4` |
|---|---|---|---|---|---|---|
| **Baseline `bp15m_pl95_r2`** | `0.036` / clean | `0.7789` (`29.05%`) | `1.3178` (`52.50%`) | `1.4788` (`59.45%`) | `342,121` (`~77.5%`) | `350,770` (`80.25%`) |
| Round-1 `dig5b1_bellman_50` | `0.0413` / `+0.07/-0.03/-0.02/-0.28` | `1.1860` (`45.35%`) | `1.4818` (`61.45%`) | `1.5994` (`66.90%`) | `344,353`* (`79.4%`*) | `353,091`* (`83.1%`*) |
| **`dig5b1_r2_bell50_warm`** | **`0.0430` / `+0.06/-0.03/-0.08/-0.29`** | `1.3114` (`51.90%`) | `1.5534` (`64.10%`) | **`1.6355` (`67.70%`, `31.5%` TO)** | **`354,065` (`82.90%`)** | **`360,083` (`84.75%`, `93.22l`, `57.29%` TRT)** |
| `dig5b1_r2_bell65_warm` | `0.0453` / `+0.05/+0.00/+0.02/-0.20` | `1.3129` (`51.15%`) | `1.5587` (`63.95%`) | — | — | — |
| `dig5b1_r2_bell50_cold` (`25` ep) | `0.0552` / `+0.17/+0.03/+0.02/+0.15` | **`1.3458` (`54.05%`)** | **`1.5628` (`64.80%`)** | — | `351,649` (`81.55%`) | — |

     - *(`*` Round-1 full-game rows were `1,000g` paired; Baseline & Round-2 are `2,000g` paired on `seed = 30,000,000`.)*
     - **Round-2 Takeaways:**
       - **`dig5b1_r2_bell50_warm` `3-ply 4×4` shattered the `360k` barrier (`360,083 ± 2,116`, `Goal = 84.75%`, `TRT = 57.29%`)** — **`+9,313` Score and `+4.50%` Goal unconditionally (`~+20.6k` Score / `~+9.9%` Goal on the `45.3%` active Triple-Miss game subset!)**, with `100%` pure Bellman bootstrapping and zero `eval.cpp` heuristics.
       - **`dig5b1_r2_bell50_warm` `2-ply all` (`0.115 ms/mv`) scored `354,065` / `82.90%` Goal** — beating baseline `3-ply 4×4` (`350,770` / `80.25%`) by `+3,295` score and `+2.65%` Goal at `3×` faster speed.
       - **Warm vs. cold insight:** Despite `r2_bell50_cold` edging `warm` slightly on Dig Suite (`64.80%` vs `64.10%` `2-ply`), `warm` won full `2,000g` games by `+2,416` (`354,065` vs `351,649`) because tighter clean-TB calibration (`valMAE = 0.0430` vs `0.0552`, spotless OOD `H16 = -0.079`) preserved `+0.80%` higher TB Hit (`90.23%` vs `89.43%`).
   - **Round-3 Iterative Bellman Bootstrapping (`dig_teacher_l19_r3.bin`, `100% eval.cpp`-free):**
     - Harvested `20,000` pure-Bellman decisions (`415,014` labeled messy children across `3,863` disjoint games on `seed = 62,000,000`, `397.2s` on `8T`: `6,000` T1 / `6,000` T2 `tier2K2=3` / `8,000` T3, `--rollout-n=0`) using `dig5b1_r2_bell50_warm.nn.bin` at the leaves (`18,397` train / `1,603` val).
     - Warm-started from `dig5b1_r2_bell50_warm.nn.bin` (`20` ep, `lr = 8e-4 -> 4e-5`):
       - `dig5b1_r3_bell40_warm` (`valMAE = 0.0407`, `DigVal top1 = 78.12%`, OOD `H12=+0.025, H14=-0.034, H16=-0.0003, s18=+0.007`): Dig Suite `nn-only = 1.3690 (53.35%)`, `2-ply all = 1.5842 (64.80%)`, **`3-ply 4×4 = 1.6666 ± 0.0260 (68.40%, TopOut = 30.15%)`**; `2,000g` L19 `100l` (`seed = 30,000,000`, `m = 0.05`): `2-ply = 353,526 (82.00% Goal)`, `3-ply 4×4 = 359,060 (84.45% Goal, 57.43% TRT)`.
       - **`dig5b1_r3_bell50_warm`** (`valMAE = 0.0418`, `DigVal top1 = 77.94%`, OOD `H12=+0.074, H14=-0.008, H16=+0.004, s18=+0.018`): Dig Suite **`nn-only = 1.3841 (54.20%)`**, `2-ply all = 1.5838 (64.90%)`, `3-ply 4×4 = 1.6603 (67.85%, TopOut = 30.40%)`; `2,000g` L19 `100l`: `2-ply = 354,013 (81.65% Goal)`, **`3-ply 4×4 = 361,086 ± 2,119 (normT = 15.045, Goal = 85.05%, Lines = 93.24, TRT = 57.47%, empPerLine975 = 5.7950, empPerLine985 = 7.9892)`**!
     - **Round-3 Takeaways:**
       - New all-time record: **`+10,316` unconditional Score and `+4.80%` unconditional Goal** over baseline `bp15m_pl95_r2` (`350,770` / `80.25%`) — roughly **`+22.8k` Score and `+10.6%` Goal on active Triple-Miss crisis games**, plus **`+8.95%` Dig Suite recovery (`59.45% -> 68.40%`)** and **`-9.35%` TopOut (`39.50% -> 30.15%`)**, 100% `eval.cpp`-free.
       - **Saturation & margin-drift diagnostic:** Full-game `3-ply 4×4` gain narrowed from `+7.0k` (R1→R2) to `+1.0k` (R2→R3), while `TB Hit` drifted down `-0.45%` (`90.56% -> 90.11%`) as positive-tail overestimation crept up (`p95: +0.089 -> +0.100`, `overest: 41% -> 49%`). Pure data bootstrapping on the current `272` features is nearing diminishing returns — making `m = 0.08` margin check + **5B.2 (dig features)** / **5B.3 (2D CNN)** trained on `dig_teacher_l19_r3.bin` the next high-leverage steps.
     - **Margin check (`m = 0.08` vs `0.05` on `dig5b1_r3_bell50_warm`, `2,000g`, `seed = 30,000,000`):** Raising `m` to `0.08` restored `TB Hit` to `90.60%` (`allOut = 8.38%`, `ply3 = 3.86%`) and sped up `3-ply 4×4` (`0.300 ms/mv`), but dropped `3-ply 4×4` to `359,094 ± 2,150` (`Goal = 84.70%`, `TRT = 57.34%`; `2-ply all = 353,600`, `Goal = 82.35%`) vs `m = 0.05`'s `361,086` (`85.05%` Goal, `57.47%` TRT). Conclusion: `r3_bell50_warm` is accurate enough that the extra `~0.5%` out-of-TB exits at `m = 0.05` are genuinely profitable; keep `m = 0.05` as standard going into 5B.2/5B.3.
   - **Immediate Next Follow-ups:**
     - **[ ]** Optional **Split-Net Check** (`bp15m_pl95_r2.nn` mixed IN/OUT + `r3_bell` `allOut`).
2. **[x] Experiment 5B.2 — Option 1: `eval.cpp`-Inspired Dig Features in NNUE (`featureVersion = 3`, `inDim = 335`):**
   - **Implementation & 3-Reviewer Gate (commit `1f0eaa1`):** Added `featureVersion = 3` (`272` v2 base + `63` purely objective dig/surface/reachability floats, 100% `eval.cpp`-free, backward-compatible with `v2` `SRNNN002`, zero-padded `expandV2ToV3()`, outlined `DAS_NN_NOINLINE extractNnbV3Suffix20` for zero `v2` overhead, single bottom-up `buriedCols` pass, `computeHiddenFixed<192, 64>`):
     - **Hole burial & Swiss cheese (`37`):** `holeWeight` (`/20`), `perColBurial[10]` (`/20`, scanning all filled rows above lowest true hole), `isHoleWeightRow[20]`, `trueHoles` vs `openOverhangs` (exact sky-open adjacent-col check), `holeCapRows` & `holeCapCount`, and mutually-exclusive consecutive-row diagonal shift counts `diagAdjHoles1` (`|Δc|=1`) & `diagAdjHoles2` (`|Δc|=2`).
     - **Surface geometry (`20`):** `colDiff[9]` (signed clamped `[-6, 6]`), `colWellDepth[10]`, `flatSpotCount` (all heights `0..20`).
     - **Exact L19 10 Hz trajectory reachability (`6`, from `piece_ranges.cpp`):** `left5Excess` + `isLeft5Blocked`, `leftLExcess` + `isLeftLBlocked`, `right4Excess` + `isRight4Blocked`.
     - Verified by **Logic / Perf & Scale / Readability** reviewers (all HIGH/MEDIUM findings fixed), `11/11` NNB test suites (`33,993` assertions including Test 10 strict active smooth FD grads & `<128,64>`/`<192,64>` fast-path parity), `80/80` `cpp_test_unit`, `0` `precompute_static_lint`, and zero hot `___chkstk_darwin`.
   - **Head-to-Head on Frozen `dig_teacher_l19_r3.bin` (`20,000` pure-Bellman dec, `digFrac = 0.50`, `seed = 20,000,000`):**

| Model (`eval.cpp`-free) | Teacher | Clean `valMAE` / `top1` | Dig `nn-only` | Dig `2-ply all` | Dig `3-ply 4×4` | `2,000g` L19 `2-ply all` | `2,000g` L19 `3-ply 4×4` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline `v2` `bp15m_pl95_r2`** | clean TB | `0.036 / 90.4%` | `0.7789` (`29.05%`) | `1.3178` (`52.50%`) | `1.4788` (`59.45%`, `39.5%` TO) | `342,121` (`~77.5%`) | `350,770` (`80.25%`) |
| `v2` `r3_bell50_warm` (`272×128×64`) | R3 | `0.0418 / 89.57%` | `1.3841` (`54.20%`) | `1.5838` (`64.90%`) | `1.6603` (`67.85%`, `30.4%` TO) | `354,013` (`81.65%`) | `361,086` (`85.05%`, `57.47%` TRT) |
| `v3` `dig5b2_v3_128_warmR2` (`335×128×64`) | R3 | `0.0411 / 89.65%` | `1.4117` (`55.90%`) | `1.6095` (`65.65%`) | `1.6689` (`68.65%`, `30.3%` TO) | `356,374` (`82.85%`) | `360,919` (`85.05%`, `57.48%` TRT) |
| `v3` `dig5b2_v3_128_warmR3` (`335×128×64`) | R3 | **`0.0406 / 90.00%`** | `1.4279` (`56.65%`) | `1.6146` (`66.15%`) | `1.6761` (`68.95%`, `30.0%` TO) | `356,246` (`82.85%`) | `360,723` (`85.10%`, `57.51%` TRT) |
| `v3` `dig5b2_v3_128_cold` (`335×128×64`, `35`ep) | R3 | `0.0509 / 87.99%` | `1.4258` (`57.05%`) | `1.6279` (`67.05%`) | — | `357,062` (`83.60%`, `57.55%` TRT) | — |
| `v3` `dig5b2_v3_192_cold` (`335×192×64`, `35`ep) | R3 | `0.0488 / 88.62%` | `1.4408` (`58.25%`) | `1.6253` (`67.45%`) | `1.6786` (`69.55%`, `29.6%` TO) | `360,126` (`84.10%`, `57.67%` TRT) | `363,429` (`85.20%`, `57.73%` TRT) |
| **`v3` `dig5b2_r4_v3_128_warm` (`335×128×64`)** | **R4** | `0.0472 / 88.00%` | `1.4863` (**`59.90%`**) | `1.6442` (`67.25%`) | **`1.7058` (`70.30%`, `28.25%` TO!!)** | — | `363,248` (`85.50%`, `57.66%` TRT) |
| **`v3` `dig5b2_r4_v3_192_warm` (`335×192×64`)** | **R4** | `0.0461 / 88.45%` | **`1.4962` (`59.55%`!)** | **`1.6532` (`68.10%`, `30.3%` TO!)** | `1.6916` (`69.75%`, `29.15%` TO) | **`361,531` (`85.20%`, `57.55%` TRT!)** | **`364,488 ± 2,033` (`85.80%`, `93.94l`, `57.61%` TRT!!)** |

   - **Round-4 Teacher (`dig_teacher_l19_r4.bin`):** Harvested `16,000` pure-Bellman decisions (`328,692` moves across `2,987` disjoint games on `seed = 63,000,000`, `621.6s` on `8T`, `--tier2-ply3-k2=3 --rollout-n=0`) using `dig5b2_v3_192_cold.nn.bin` at the leaves; warm-fine-tuned both `r4_v3_192_warm` and `r4_v3_128_warm` at `digFrac = 0.45`, `20` ep, `lr = 8e-4 -> 4e-5`.
   - **Key 5B.2 + Round-4 Takeaways:**
     - **Cold-start + `v3` + `h1 = 192` + Round-4 Bellman all stacked cleanly:** `dig5b2_r4_v3_192_warm` (`3-ply 4×4`, `0.65 ms/mv`) hit **`364,488 ± 2,033` (`normT = 15.187`), `85.80%` Goal, `93.94` avg lines, `empPerLine985 = 8.0493`** — **`+13,718` unconditional Score (`~+30.3k` on active Triple-Miss games!) and `+5.55%` unconditional Goal (`~+12.3%` on active Triple-Miss games!)** over baseline `bp15m_pl95_r2`, 100% `eval.cpp`-free!
     - **1-ply `nn-only` (`0.24–0.36s`) beat baseline `3-ply 4×4` (`149s`):** `r4_v3_128_warm` (`59.90%` / `1.4863`) and `r4_v3_192_warm` (`59.55%` / `1.4962`) both surpassed original `15M`-TB `3-ply 4×4` (`59.45%` / `1.4788`) with zero lookahead and zero TB!
     - **Pure `2-ply all` (`0.20 ms/mv`) beat `v2` R3 `3-ply 4×4`:** `r4_v3_192_warm` `2-ply all` scored `361,531` / `85.20%` Goal (vs `v2` R3 `3-ply 4×4`'s `361,086` / `85.05%`) at `2×` faster speed.
     - **First model past `70%` / `1.70` on the Dig Crisis Suite:** `r4_v3_128_warm` `3-ply 4×4` (`0.42 ms/mv` full-game) reached **`70.30% ± 1.43%` recovery / `1.7058 ± 0.0257` RecoveryVal / `28.25%` TopOut** (`-11.25%` fewer top-outs than baseline `39.50%`), alongside `363,248` / `85.50%` Goal on `2,000g` Level 19 `100l`.
3. **[~] Experiment 5B.3 — Option 2: 2D CNN on Raw `20×10` Board Cells:** *(Skipped — 5B.1 + 5B.2 + Round-4 Bellman already broke `70.3%` Dig Suite recovery and `364.7k` / `1.71M` uncapped held-out at sub-millisecond speed; deferred unless future regimes need spatial models.)*
4. **[x] Promotion Gate — Final Untouched Held-Out Verification (`seed = 700,000`, L19 NES, `m = 0.05`, local Mac `8T`):**
   - **PASSED with zero overfitting** — held-out matched or beat `seed = 30,000,000` validation across every single tier!

| Model & Config (`seed = 700,000`, L19 NES, `m = 0.05`) | Games | Score (Mean ± SE) | Med / p90 / Max | `Goal(100l)` | Lines | TRT | TB Hit | `allOut` (`ply2TB2`) | `ply3` (`ply3TB3`) | `empPL975` / `985` | `ms/mv` (`8T`) |
|---|---:|---:|---|---:|---:|---:|---:|---|---|---|---:|
| *Prior* `v2` Standalone 171 KB NNUE | `2,000` | `277,316 ± 3,118` | `332.8k / 422.0k / 540.4k` | `48.80%` | `73.00` | `56.15%` | — | — | — | `4.924 / —` | `0.0033`* |
| **`v3` `r4_v3_128_warm` Standalone 202 KB NNUE** | `2,000` | `316,238 ± 2,560` | `356.8k / 422.0k / 499.6k` | `70.70%` | `85.94` | `53.64%` | — | — | — | `5.289 / 7.187` | `0.0060` |
| **`v3` `r4_v3_192_warm` Standalone 302 KB NNUE** | `2,000` | **`316,507 ± 2,576`** | `357.6k / 420.8k / 501.6k` | **`71.45%`** | `85.90` | `53.76%` | — | — | — | `5.273 / 7.174` | `0.0084` |
| *Prior* `15M` `v2` `1-ply` | `2,000` | `298,142 ± 3,125` | `357.6k / 438.0k / 505.6k` | `55.85%` | `76.68` | `57.89%` | `90.30%` | `8.81%` | — | `5.184 / —` | `0.0028`* |
| **`15M` `r4_v3_128_warm` `1-ply`** | `2,000` | `345,012 ± 2,431` | `378.8k / 441.6k / 505.6k` | `76.80%` | `89.48` | `57.16%` | `88.57%` | `9.97%` | — | `5.670 / 7.752` | `0.0051` |
| **`15M` `r4_v3_192_warm` `1-ply`** | `2,000` | **`345,021 ± 2,488`** | `380.0k / 440.0k / 517.6k` | **`77.55%`** | `89.10` | `57.49%` | `88.98%` | `9.61%` | — | `5.665 / 7.747` | `0.0070` |
| *Prior* `15M` `v2` `2-ply all` | `2,000` | `340,425 ± 2,546` | `379.2k / 440.4k / 505.6k` | `75.05%` | `88.08` | `57.39%` | `90.67%` | `8.43% (51.8%)` | — | `5.612 / —` | `0.0459`* |
| **`15M` `r4_v3_128_warm` `2-ply all`** | `2,000` | `360,884 ± 2,114` | `383.6k / 441.2k / 505.6k` | `82.80%` | `92.88` | `57.73%` | `89.75%` | `8.80% (51.7%)` | — | `5.829 / 8.021` | `0.1159` |
| **`15M` `r4_v3_192_warm` `2-ply all`** | `2,000` | **`362,628 ± 2,131`** | `385.2k / 441.2k / 517.6k` | **`84.45%`** | `93.16` | `57.88%` | `89.91%` | `8.67% (52.3%)` | — | `5.840 / 8.042` | `0.1541` |
| *Prior* `15M` `v2` `3-ply 4×4` | `2,000` | `351,817 ± 2,320` | `380.8k / 440.4k / 505.6k` | `80.60%` | `91.14` | `57.29%` | `91.01%` | `8.08% (54.5%)` | `3.68% (41.8%)` | `5.718 / —` | `0.1409`* |
| **`15M` `r4_v3_128_warm` `3-ply 4×4`** | `2,000` | `363,605 ± 2,070` | `384.8k / 441.6k / 505.6k` | `85.00%` | `93.53` | `57.77%` | `89.95%` | `8.59% (52.6%)` | `4.07% (44.2%)` | `5.853 / 8.062` | `1.1809`† |
| **`15M` `r4_v3_192_warm` `3-ply 4×4`** | `2,000` | **`364,701 ± 2,083`** | **`386.4k / 441.2k / 517.6k`** | **`85.35%`** | **`93.64`** | **`57.94%`** | `90.06%` | `8.52% (53.2%)` | `3.99% (44.5%)` | **`5.860 / 8.076`** | `0.5898` |
| *Prior* `15M` Uncapped `v2` `1-ply` | `2,000` | `656,095 ± 14,313` | `451.2k / 1.57M / 3.33M` | `55.85%` | `168.84` | `57.83%` | `89.79%` | `9.31%` | — | `5.408 / —` | `0.0028`* |
| **`15M` Uncapped `r4_v3_192_warm` `1-ply`** | `2,000` | **`1,249,237 ± 22,126`** | **`963.2k / 2.97M / 3.39M`** | `77.55%` | **`324.39`** | `57.06%` | `88.19%` | `10.36%` | — | **`6.007 / 9.220`** | **`0.0085`** |
| *Prior* `15M` Uncapped `v2` `2-ply all` | `200` | `1,213,090 ± 66,809` | `971.6k / 2.94M / 3.28M` | `79.50%` | `316.92` | `56.63%` | `90.09%` | `8.97% (51.7%)` | — | `6.015 / —` | `0.0525`* |
| **`15M` Uncapped `r4_v3_192_warm` `2-ply all`** | `200` | **`1,711,172 ± 73,954`** | **`1.64M / 3.13M / 3.37M`** | **`87.50%`** | **`441.51`** | **`57.58%`** | `89.13%` | `9.43% (51.6%)` | — | **`6.275 / 9.930`** | `0.1847` |

   - *(`*` Prior `v2` wall times were measured on `16T` CCX43; new `v3` rows ran on local Mac `8T`. `†` `r4_v3_128_warm` `3-ply` ran during brief macOS thermal/idle scheduling; clean `2,000g` `seed = 30M` measured `0.424 ms/mv`.)*

5. **[x] Post-5B Sizing & Value-Calibrated Polish Check (`256×64` vs. `192×64`, Unified Binaries, Validation Only — `seed = 700,000` Untouched):**
   - **Motivation:** After porting `v3` + iterative Bellman digout to Next-Box `V_RT` (`T-5.3c`), `256×64` + a value-focused calibration polish (`--val-weight=3.0 --child-val-weight=3.0 --rank-weight=1.5`, tightened Huber `delta`, low `digFrac`) beat `192×64` across every axis. Tested whether widening to `256×64` (`402 KB`, `102,919` params) and/or applying the same low-LR polish transfers to NNB on `bp15m_pl95_r2.nnb.tb.bin` + `dig_teacher_l19_r4.bin` (`--games=8000 --max-decisions=600000`, `--danger-frac=0.15 --danger-eps=0.50`, `--guide-nn=bp15m_pl95_r2.nn.bin --rollout-margin=0.05`, obeying the Section 0 `h1 >= 256` `>= 600k / >= 40ep` cold-start invariant):
     - `dig5b2_r4_v3_256_cold.nn.bin`: cold `335×256×64` (`45` ep, `lr = 2e-3 -> 4e-5`, `--dig-frac=0.45`, default `vw=1, cvw=1, rw=4, delta=0.50`; `w_dig/w_clean = 33.4×`, `537s` on `8T`).
     - `dig5b2_r4_v3_256_polish.nn.bin`: warm-start from `256_cold` (`25` ep, `lr = 6e-4 -> 2e-5`, `--dig-frac=0.15`, `--val-weight=3.0 --child-val-weight=3.0 --rank-weight=1.5 --huber-delta=0.20`; `w_dig/w_clean = 7.2×`, `362s` on `8T`).
     - `dig5b2_r4_v3_192_polish.nn.bin`: exact same Stage-2 polish warm-started from `dig5b2_r4_v3_192_warm.nn.bin` (`310s` on `8T`).

| Model (`v3`, `eval.cpp`-free, R4 teacher) | Clean `valMAE` / `top1` | OOD `H12 / H14 / H16 / s18` | `DigVal` `MAE` / `top1` | Dig `nn-only` (`500×4`) | Dig `2-ply all` (`500×4`) | Val `2,000g` Standalone (`γ=0.95` line) | Val `2,000g` `1-ply` (`m=0.05`) | Val `2,000g` `2-ply all` (`m=0.05`) | `2-ply` `ms/mv` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `r4_v3_192_warm` (`192×64`, `302 KB`) | `0.0461 / 88.45%` | `0.139 / 0.012 / 0.059 / 0.140` | **`0.0649 / 79.22%`** | **`1.4962`** (`59.55%`, `38.2%` TO) | `1.6532` (`68.10%`, `30.25%` TO) | `318,525` (`71.25%`, `54.3%` TRT) | `339,526` (`75.30%`, `88.7%` hit) | **`361,531`** (`85.20%`, `93.24l`) | `0.197–0.260` |
| `r4_v3_256_cold` (`256×64`, `402 KB`, `d45`) | `0.0453 / 88.35%` | `0.048 / 0.020 / 0.064 / 0.197` | `0.0711 / 77.13%` | `1.4848` (`59.20%`, `38.0%` TO) | `1.6455` (`68.05%`, `30.90%` TO) | — | `343,499` (`77.25%`, `88.9%` hit) | `358,705` (`83.60%`, `92.40l`) | `0.297` |
| `r4_v3_256_polish` (`256×64`, `402 KB`, `d15`) | `0.0391 / 89.37%` | `0.095 / 0.008 / 0.081 / 0.139` | `0.0762 / 75.97%` | `1.4747` (`59.20%`, `38.3%` TO) | `1.6346` (`67.00%`, `31.55%` TO) | `323,694` (`72.95%`, `54.8%` TRT) | **`346,334`** (`79.70%`, `89.5%` hit) | `360,988` (`85.00%`, `93.15l`) | `0.318` |
| **`r4_v3_192_polish`** (`192×64`, `302 KB`, `d15`) | **`0.0382 / 89.75%`** | **`0.050 > 0.023 > 0.012 / 0.110`** | `0.0729 / 77.52%` | `1.4667` (`58.80%`, `39.3%` TO) | **`1.6630` (`68.70%`, `29.80%` TO)** | **`329,310` (`75.75%`, `54.7%` TRT)** | `344,592` (`78.95%`, `89.3%` hit) | `359,890` (`84.65%`, `92.94l`) | **`0.260`** |

   - **Takeaways & Locked Decisions:**
     - **Lock `192×64` (`302 KB`) for NNB `V(b, prev)` — do NOT widen to `256×64`:** Apples-to-apples after the exact same polish, `192_polish` beat `256_polish` on `valMAE` (`0.0382` vs. `0.0391`, `Clean MAE = 0.0306` vs. `0.0311`), strict OOD monotonicity (`0.050 > 0.023 > 0.012` vs. `256`'s non-monotonic `H16 = 0.081`), `DigVal` (`77.52%` vs. `75.97%`), Dig Suite `2-ply` (`68.70%` vs. `67.00%`), standalone NNUE (`+5.6k`), and speed (`~22%` faster), while full-game `1-ply` / `2-ply` were within `~0.5σ` noise. Unlike Next-Box `V_RT` (`14` distinct piece × DAS outputs), NNB's 7 `prev`-indexed outputs are tiny NES repeat perturbations (`~0.02`) around one scalar `V(b)`, so `192×64` already saturates capacity.
     - **Value-calibrated polish (`dig5b2_r4_v3_192_polish.nn.bin`) is a major calibration, standalone, `1-ply`, and Dig `2-ply` win:** Compared to `r4_v3_192_warm`, it tightened `valMAE` `0.0461 -> 0.0382` with strictly monotonic OOD (`overest = 45.1%`), boosted standalone NNUE **`+10,785` (`329,310`, `75.75%` Goal)** and `1-ply` **`+5,066` (`344,592`, `78.95%` Goal)**, and set a **new all-time NNB Dig Suite `2-ply` record (`1.6630`, `68.70%` recovered, `29.80%` TO)**. Follow-up `3-ply 4×4` validation essentially tied `r4_v3_192_warm`: Dig Suite `3-ply 4×4` = **`1.6961 ± 0.0256`** (`69.65%` recovered, **`28.80%` TO** vs. `192_warm`'s `1.6916 / 69.75% / 29.15%` TO) and `2,000g` L19 `100l` `3-ply 4×4` = `362,989 ± 2,066` (**`85.95%` Goal**, `93.68l`, `57.50%` TRT, `90.25%` TB Hit, `0.774 ms/mv` vs. `192_warm`'s `364,488 / 85.80%` Goal). Keep `r4_v3_192_warm` as the slight `2-ply`/`3-ply` score champion on the frozen `v2`-boundary TB, and use `r4_v3_192_polish` for standalone NNUE, `1-ply`, and as the recommended solver boundary (`--boundary-margin=0.12`, `3.1× valMAE`) if the 15M NNB tablebase is ever retrained.
     - **CLI note for unified `benchmark_20row` standalone NNB runs:** When `--tb` is omitted, always pass `--gamma=0.95 --discount-mode=line` explicitly so standalone NNUE uses the trained `PerLine γ = 0.95` discount rather than the default.

6. **[x] Post-5B `15M` TB Re-Solve with Polished `v3` Boundary (`bp15m_pl95_v3r1`, Arm A/B/C Validation — `seed = 700,000` Untouched):**
   - **Solve (`bp15m_pl95_v3r1.nnb.tb.bin`, local Mac `8T`, `2,318s` / `38.6 min`):** Warm-started `solve_20row` from `bp15m_pl95_r2.nnb.tb.bin` on `bp15m_pl95_r2.states.bin` with `--boundary-nn=dig5b2_r4_v3_192_polish.nn.bin --boundary-margin=0.12 --boundary-scale=1.0 --policy-cache=disk` (`outer = 1` one-time `bestOutStore` precompute = `1,600s`; `outer = 2..10` = `65–82s`/iter, `inner = 175`, `residual = 3.76e-6`).
     - **Health gates:** `E[V(0)] = 2.804694` (`+0.06440` / `+2.35%` vs. `pl95_r2`'s `2.74029`), `maxV = 3.177223 < 5.3910` (`H=6, holes=0, surf=[6,5,5,4,4,4,4,4,4,0]`), Soft-MC (`10,000g`, `seed = 90M`): `2.8104 ± 0.0080` (**`z = 0.71 PASS`**, `steps = 70.49`, `outTerm = 100.00%`).
   - **Arm C Matched NNUE (`bp15m_pl95_v3r1_192_d10.nn.bin`, `179s` on `8T`, mirror of NB L18 Step A):** Warm-started from `dig5b2_r4_v3_192_polish.nn.bin` onto `bp15m_pl95_v3r1.nnb.tb.bin` (`600k` clean + existing `dig_teacher_l19_r4.bin` at `--dig-frac=0.10`, `w_dig/w_clean = 4.5×`, `20` ep, `lr = 3e-4 -> 1.5e-5`, `--val-weight=3.0 --child-val-weight=3.0 --rank-weight=1.5 --huber-delta=0.20`).
     - **Calibration (all-time NNB best):** `valMAE = 0.0357` (`Clean MAE = 0.0284`, `Messy = 0.0487`, `RMSE = 0.0530`, `top1 = 90.13%`, `regret = 0.0045`, `p95 = +0.0761`, `overest = 46.5%`), spotless monotonic OOD (`empty = 2.8081`, `H12 = 0.0349 > H14 = 0.0034 > H16 = 0.0002`, `3h_H12 = -0.0012`, `s18 = 0.0850`); Dig Suite (`500×4`, `seed = 50M`): `nn-only = 1.4686` (`59.00%`), `2-ply all = 1.6832 ± 0.0261` (`68.60%`, `29.10%` TO).

| Arm (`2,000g` L19 `100l`, `seed = 30M`, `m = 0.05`) | TB + NNUE | Standalone (`γ=0.95` line) | `1-ply` | `2-ply all` | `3-ply 4×4` | `3-ply` `TRT` | `3-ply` `Goal` | `3-ply` `TB Hit` | `3-ply` `empPL975` |
|---|---|---|---|---|---|---:|---:|---:|---:|
| **Arm A** | `pl95_r2` + `192_polish` | `329,310` (`75.75%`, `54.66%` TRT) | `344,592` (`78.95%`) | **`359,890`** (`84.65%`) | **`362,989`** (`384.8k` med) | `57.50%` | **`85.95%`** | `90.25%` | `5.8176` |
| **Arm B** | `pl95_v3r1` + `192_polish` | — | `343,221` (`76.65%`) | `358,608` (`82.10%`) | `361,472` (`384.8k` med) | `58.08%` | `83.45%` | `91.07%` | **`5.8259`** |
| **Arm C** | `pl95_v3r1` + `v3r1_192_d10` | `328,216` (`73.25%`, **`55.48%` TRT**) | **`345,285`** (`76.80%`) | `358,069` (`82.10%`) | `360,987` (**`385.6k` med**) | **`58.24%`** | `83.55%` | `90.38%` | `5.8223` |

   - **Conclusive Diagnosis (Comparing Against NB L18 `v3` Re-Solve):**
     - **Arm C eliminated NNUE scale mismatch:** Matching `v3r1_192_d10` to `pl95_v3r1` completely removed Arm B's `+0.82%` TB-hit inflation (`91.07% -> 90.38%` vs. Arm A `90.25%`) and lifted `1-ply` (`345.3k` vs. `344.6k`), yet the exact same **`+0.74%–0.82%` TRT / `-2.4%` Goal** shift persisted across *every* tier (including standalone NNUE with zero TB!).
     - **`γ = 0.950` became too aggressive once the weak `v2` boundary stopped masking it:** Both NB L18 (`v3` re-solve: `TRT +0.8%`, `Goal -0.4%`, **`+4,627`**) and NNB L19 (`TRT +0.74%`, `Goal -2.4%`, `-2,002`) exhibited the exact same `+0.7%–0.8%` TRT shift when upgrading `v2 → v3` boundaries. On NB L18's flat `99.6%` survival ceiling (`γ = 0.975`), `+0.8%` TRT is huge net upside; on NNB L19's steep `85%` survival cliff (`γ = 0.950`, `~20`-line horizon), `v3r1` genuinely improved its discounted objective (`empPL975 5.818 -> 5.822`, `med 384.8k -> 385.6k`, `p90 +1.2k`) by pushing into the over-aggressive `58.2%` TRT band (like old `γ = 0.94`).
     - **Optimal `v3`-boundary `γ` for L19 NNB is `0.955–0.960` (NOT `0.975`):** Prior NNB `γ` sweeps showed `~1.6%` TRT drop per `+0.010` of `γ` (`0.94: 58.6% -> 0.95: 57.4% -> 0.96: 55.7% -> 0.975: 50.0%`, where `0.975` suffered `2×` horizon margin compounding and lost `-16.9k`). With `v3` lifting TRT `+0.74%`, **`γ = 0.960`** (projected `~56.6%` TRT, `88%+` Goal) and **`γ = 0.955`** (projected `~57.4%` TRT) bracket the honest `v3` peak.

---

### Phase NNB-6 — Honest `v3`-Boundary Horizon (`L19 γ = 0.960/0.955`) & Streamlined Level 18 NNB Gameplan

1. **[x] Level 19 NNB `γ = 0.960` & `γ = 0.955` `v3`-Boundary Bracket (Validation Only — `seed = 700,000` Untouched):**
   - **`γ = 0.960` (`bp15m_pl96_v3r2.nnb.tb.bin` + `bp15m_pl96_v3r2_192_d10.nn.bin`):**
     - Pass-1 `solve_20row` (`1,845s`, `m = 0.12`, `α = 1.0`, boundary `pl95_v3r1_192_d10`): `E[V(0)] = 3.1675`, `maxV = 3.5923 < 6.6378` (`H=9 0h`), Soft-MC `z = 0.68 PASS`, `steps = 81.17`.
     - 1-round warm-scaled `v3` dig transfer (`18.3m`): `60s` scale-boot (`--init-scale=1.12935`) → `16k` pure-Bellman harvest (`dig_teacher_l19_pl96_r1.bin`, `seed = 64M`, `620s`) → `20` ep `d30` + `20` ep `d15` polish (`bp15m_pl96_v3r1_192_polish.nn.bin`, `valMAE = 0.0418`, monotonic OOD `0.024 > -0.016 > -0.029`, Dig `nn-only = 60.65%`).
     - Pass-2 `solve_20row` (`1,951s`, `m = 0.13`, `α = 1.0`): `E[V(0)] = 3.2630`, `maxV = 3.6705` (`H=7 0h`), Soft-MC `z = 0.69 PASS`, `steps = 77.53`.
     - Arm C matched NNUE (`199s`, `d10`): `valMAE = 0.0389` (`Clean = 0.0303`, `top1 = 90.20%`, monotonic OOD `0.021 > -0.005 > -0.014`), Dig `nn-only = 60.45%` / `2-ply = 71.35%` (`27.40%` TO).
   - **`γ = 0.955` (`bp15m_pl955_v3r2.nnb.tb.bin` + `bp15m_pl955_v3r2_192_d10.nn.bin` — NEW ALL-TIME CHAMPION!):**
     - Pass-1 `solve_20row` (`1,810s`, downward-bridged from `pl96_v3r2` with `--init-scale=0.927 --boundary-scale=0.927 --boundary-margin=0.12`): `E[V(0)] = 3.0584`, `maxV = 3.4377 < 5.9449` (`H=7 0h`), Soft-MC `z = 0.72 PASS`, `steps = 71.40`.
     - 1-round warm-scaled `v3` dig transfer (`18.6m`): `61s` scale-boot (`--init-nn=pl96_v3r2_192_d10 --init-scale=0.9373`, lower-scale `--guide-nn=pl95_v3r1_192_d10`) → `16k` pure-Bellman harvest (`dig_teacher_l19_pl955_r1.bin`, `seed = 65M`, `637s`) → `20` ep `d30` + `20` ep `d15` polish (`bp15m_pl955_v3r1_192_polish.nn.bin`, `valMAE = 0.0347`, `top1 = 90.52%`, `DigVal = 79.95%`, all OOD probes near/below `0`, Dig `nn-only = 62.10%` / `35.55%` TO!).
     - Pass-2 `solve_20row` (`1,832s`, `m = 0.11`, `α = 1.0`): **`E[V(0)] = 3.1076`**, `maxV = 3.4776` (`H=6 0h`), Soft-MC **`z = 0.11 PASS`**, `steps = 69.89`.
     - Arm C matched NNUE (`198s`, `d10`): **all-time record `valMAE = 0.0337` (`Clean = 0.0274`, `RMSE = 0.0500`, `top1 = 90.95%`, `regret = 0.0037`)**, Dig `nn-only = 61.60%` / `2-ply = 70.20%` (`28.10%` TO).

| Model (`2,000g` L19 `100l`, `seed = 30M`, `m = 0.05`) | `E[V(0)]` | `valMAE` / `top1` | Standalone | `1-ply` | `2-ply all` | `3-ply 4×4` (`med / p90`) | `3-ply` `Goal` | `3-ply` `TRT` | `3-ply` `TB Hit` | `empPL985` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| *Prior* `pl95_r2` (`v2` TB) + `192_warm` | `2.7403` | `0.0461 / 88.45%` | `318,525` | `339,526` | `361,531` | `364,488` (`— / —`) | `85.80%` | `57.61%` | `89.99%` | `8.0493` |
| *Prior* `pl95_r2` (`v2` TB) + `192_polish` | `2.7403` | `0.0382 / 89.75%` | `329,310` | `344,592` | `359,890` | `362,989` (`384.8k / 442.0k`) | `85.95%` | `57.50%` | `90.25%` | `8.0245` |
| `γ = 0.950` (`pl95_v3r1` Arm C, 1-pass) | `2.8047` | `0.0357 / 90.13%` | `328,216` | `345,285` | `358,069` | `360,987` (`385.6k / 442.8k`) | `83.55%` | `58.24%` | `90.38%` | `8.0121` |
| **`γ = 0.955` (`pl955_v3r2` Arm C, 2-pass)** | **`3.1076`** | **`0.0337 / 90.95%`** | **`337,397`** | **`352,615`** | **`364,666`** | **`368,258` (`395.2k / 444.4k`)** | **`86.80%`** | **`58.45%`** | **`90.73%`** | **`8.1335`** |
| `γ = 0.960` (`pl96_v3r2` Arm C, 2-pass) | `3.2630` | `0.0389 / 90.20%` | `327,827` | `343,042` | `354,091` | `357,224` (`380.4k / 439.2k`) | `86.40%` | `56.25%` | `91.18%` | `7.9037` |

   - **Extra `pl955_v3r2` Wrap-Up Checks (`seed = 30M`):**
     - Runtime margin `m = 0.08` (`2-ply all`): `364,442 ± 2,182` (`med = 394.0k`, `84.75%` Goal, `58.50%` TRT, `91.06%` hit, `0.164 ms/mv`) — flat plateau vs. `m = 0.05` (`364,666`, `0.195 ms/mv`). Keep `m = 0.05` default (`m = 0.08` for `16%` lower latency).
     - Uncapped `1-ply` (`2,000g`, `m = 0.05`, `0.0095 ms/mv`): **`1,350,239 ± 22,902`** (`med = 1.06M`, `p90 = 3.05M`, `348.4` lines, `57.56%` TRT, `empPL985 = 9.4270`)!
     - Uncapped `2-ply all` (`200g`, `m = 0.05`, `0.209 ms/mv`): **`1,735,562 ± 79,878`** (`med = 1.68M`, `p90 = 3.15M`, `446.9` lines, `57.67%` TRT, `empPL985 = 9.7401`)!
   - **[x] Final Untouched Held-Out Gate (`seed = 700,000`, `bp15m_pl955_v3r2.nnb.tb.bin + bp15m_pl955_v3r2_192_d10.nn.bin`, `m = 0.05`, `8T` Mac) — PASSED WITH ZERO OVERFITTING (beat validation on 4 of 6 tiers!):**

| Held-Out Config (`seed = 700,000`, L19 NES, `m = 0.05`) | Games | Score (Mean ± SE) | Med / p90 / Max | `Goal(100l)` | Lines | TRT | TB Hit | `allOut` (`ply2TB2`) | `ply3` (`ply3TB3`) | `empPL975` / `985` | `ms/mv` (`8T`) |
|---|---:|---:|---|---:|---:|---:|---:|---|---|---|---:|
| **Standalone 302 KB NNUE (`γ=0.955` line)** | `2,000` | **`334,847 ± 2,509`** | `373.6k / 437.2k / 521.6k` | **`75.40%`** | `88.21` | `56.07%` | — | — | — | `5.517 / 7.537` | `0.0086` |
| **Hybrid `1-ply`** | `2,000` | **`353,716 ± 2,410`** | `382.8k / 444.4k / 519.6k` | **`79.80%`** | `90.59` | `58.15%` | `90.34%` | `8.74%` | — | `5.765 / 7.905` | `0.0072` |
| **Hybrid `2-ply all`** | `2,000` | **`367,065 ± 2,086`** | `386.4k / 444.4k / 519.6k` | **`86.10%`** | `93.91` | `58.22%` | `90.82%` | `8.25% (55.8%)` | — | `5.900 / 8.130` | `0.1455` |
| **Hybrid `3-ply 4×4`** | `2,000` | **`367,699 ± 2,087`** | **`391.6k / 444.4k / 519.6k`** | **`86.15%`** | **`93.97`** | **`58.30%`** | **`90.88%`** | `8.20% (56.3%)` | `3.58% (45.8%)` | **`5.909 / 8.144`** | `0.5066` |
| **Uncapped `1-ply`** | `2,000` | **`1,370,243 ± 22,939`** | **`1.11M / 3.06M / 3.52M`** | `79.80%` | **`353.38`** | `57.62%` | `89.39%` | `9.66%` | — | `6.126 / 9.471` | `0.0086` |
| **Uncapped `2-ply all`** | `200` | **`1,782,236 ± 75,612`** | **`1.75M / 3.16M / 3.32M`** | **`90.50%`** | **`458.18`** | **`57.85%`** | `90.11%` | `8.94% (54.9%)` | — | **`6.421 / 10.170`** | `0.1791` |

2. **[ ] Streamlined Level 18 NNB (`0 → 130` lines, `gravity = 3`, `10 Hz`) — Skip `v2`, Build `v3` Boundary at `5M`:**
   - **Step 6.1 — `5M` Warmup (`PerPiece -> PerLine`):** Run `5M` `PerPiece γ = 0.995` (`r0` Hard MPI → `r1..r2` Soft MPI, straight to **`v3` `192×64`** with L18 gravity caps — skip `v2`!) until equilibrium scale, then downward-bridge (`α <= 1.0`) into `PerLine γ = 0.975` (high survival on L18 makes `0.975` the right starting point).
   - **Step 6.2 — Early `5M` `v3` Dig Specialist + Polish:** Harvest L18 NNB Dig Crisis Suite (`500` boards, `seed = 40M`), run 2 pure-Bellman digout rounds (`12k -> 16k` dec) + value-calibrated polish (`digFrac: 0.35 -> 0.15`, `vw=3, cvw=3, rw=1.5`) so we have a strong, monotonic, low-MAE `v3` L18 boundary *before* scaling to `15M`.
   - **Step 6.3 — Scale to `15M` + Honest `γ` Bracket (`0.975 / 0.980 / 0.985`):** Grow `5M -> 15M` (`--merge-mode=pin`, pure `visits >= 2`, `allOut` 2-ply state-gen using the `v3` NNUE so the state set is on-policy for `v3`), bracket `γ ∈ {0.975, 0.980, 0.985}` directly against the accurate `v3` boundary (never letting a weak boundary distort `γ`), run 1 `compete` flywheel round + final `16k` dig harvest + polished `192×64` NNUE.
   - **Step 6.4 — Dual-Regime `18 → 29` Validation & Held-Out Gate:** Pair L18 NNB TB (`0..129`) + L19 NNB TB (`130..229`) in `das_engine_20row.hpp` / `benchmark_20row` (optionally testing transition blending around `L = 120..129`), validate on `seed = 30M`, then run once on untouched held-out `seed = 700,000`.
