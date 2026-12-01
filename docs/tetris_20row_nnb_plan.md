# Plan: 20-Row Level 19 No-Adjustments (NNB) Hybrid TB + NNUE (`V(b, prev)`)

**Audience:** Engineering agents executing Phases NNB-0 through NNB-4 (current handoff: **Phase NNB-4**, scaling from `5M` → `15M–30M` on faster hardware).
**Goal:** Build, train, and scale a **Level 19 (10 Hz pure DAS, no mid-air adjustments) Hybrid Tablebase + NNUE** engine under `experimental/das_tablebase/nnb/`, targeting **`350k–400k+` average NES score at `100` lines**.
**Current Status (`5M` Champion):** **`bp5m_pl95_r2.nnb.tb.bin + bp5m_pl95_r1.nn.bin`** (`V(b, prev)`, `SRTBN002`/`SRNNN002`, `PerLine γ = 0.950`) reaches **`338,178 ± 2,419`** (`med 375.2k`, `p90 436.4k`, `76.8%` Goal, `55.9%` TRT, `0.154 ms/mv`) on `2,000` paired NES `100l` games — matching production StackRabbit `200 ms b=-2` *with* next box (`338.3k`, `55.1%` TRT) at `1,270×` faster speed and zero next box. *(Originally scoped as a `1M` `V(b)` vs. `V(b, cur)` PoC; pivoted to `5M` after `1M` proved horizon-limited, migrated `V(b, cur) → V(b, prev)` for a `10.7×` target-spread / `-51%` MAE win, and retired the 4-arm randomizer comparison by user decision.)*

Companion references:
- [docs/tetris_20row_tablebase_plan.md](tetris_20row_tablebase_plan.md) — **Section 0 Non-Negotiable Invariants & Pre-Flight Checklist** (mandatory before every CLI run), `K16-Opt2c`, `SRTBV003`, `SRNNV001`, Phase 2A/2B & Phase 4.1b recipes.
- [docs/tetris_20row_tablebase_retrospective.md](tetris_20row_tablebase_retrospective.md) — PerPiece → PerLine (`γ = 0.975`) mechanics, `!fitsKey -> 0.0` guard, danger-zone NNUE distillation, runtime budgets.
- [docs/tablebase_retrospective.md](tablebase_retrospective.md) — 4×10 NES vs. Uniform 2×2 cross-evaluation & NNB/NB findings.
- [AGENTS.md](../AGENTS.md) — verification matrix, boundary validation, mandatory 3-reviewer gate.

---

## 0. Mandatory Pre-Flight Checklist

Every `generate_nnb_20row`, `solve_nnb_20row`, `train_nn_nnb_20row`, and `benchmark_nnb_20row` invocation in this project MUST obey **Section 0 of [docs/tetris_20row_tablebase_plan.md](tetris_20row_tablebase_plan.md#L13-L52)**. Key NNB-specific enforcement points:
1. **Boundary margin & downward-only scaling (`α <= 1.0`)**: Solver `--boundary-margin >= 3×` boundary NNUE `valMAE` (start at `0.50–0.60` while `valMAE >= 0.15`; tighten to `0.09–0.18` once `valMAE <= 0.06`). **Never use `--boundary-scale > 1.0`**: scaling a frozen boundary NNUE upward structurally incentivizes the Bellman `max` to leap out of the TB onto inflated frontier/OOD states (`bp5m_pl_lift` at `α = 1.40` cut `steps` `3.2×` and lost `-7.8k` / `-2.0%` TRT). Only bridge **downward** (`α <= 1.0`, from a higher-equilibrium model).
2. **No cold `PerLine` from `V = 0`**: Always warm up `PerPiece γ = 0.995` first (`r0` Hard MPI → `r1..r2` Soft MPI) until `E[V_pp(0)]` is near/above the target `PerLine` equilibrium (so bridging uses `α <= 1.0`), then run unscaled `PerLine` rounds; lift depressed fixed points honestly via TB capacity, never via `α > 1.0`.
3. **`!fitsKey -> 0.0` & no silent clamping**: Keep `>= 10`-hole continuation strictly `0.0` in solver & state gen; inspect unmasked `maxVBoard` (`holes == 0`, `maxV < theoreticalMax`) and NNB Soft-MC (`z <= 3.5`, healthy `<= 1.7`) after **every** round before chaining.
4. **State-set hygiene**: Pure `visits >= 2` only (never `--min-visits=1`), drop Round-0 seed after Round 0, pass `--merge=<prior> --merge-mode=compete` on same-cap rounds (`5M → 5M`, `15M → 15M`) and `--merge-mode=pin` when growing (`5M → 15M`). Watch `sibFillers` (`--games=1200000 --sibling-min-visits=60` gave `sibFillers = 0` at `5M`; use `--sibling-min-visits=0` on multi-pass growth rounds).
5. **NNUE hygiene & OOD health gate**: Warm-started `128×64`, active danger-zone rollouts, `hasRankingSignal` pure-terminal (`0.0`) supervision, no `0.0` labels on stranded `fitsKey == true` OUT boards, and never pass an unscaled higher-value `--guide-nn` when distilling a downward-bridged TB. **Post-training gate:** verify high-stack OOD probes decay monotonically (`clean_H12 > clean_H14 >= clean_H16`, near/below `0`). *(Note: controlled `bp5m_pl95_r2_deps50` A/B proved raising `--danger-eps` `0.35 → 0.50` fixes `H16` monotonicity without raising `H >= 12` volume [faster danger topouts], and `r1.nn`'s `+4k–6k` Hybrid gain came from its survival-biased out-of-TB/terminal-heavy training mix rather than `H16` monotonicity alone.)*
6. **Strict zero-edit isolation, seeds & macOS sleep**: Put **all** new code in `experimental/das_tablebase/nnb/` with dedicated binaries (`./build/*_nnb_20row`, `./build/nnb_tb_test`) that `#include` existing `experimental/das_tablebase/*.hpp` headers **read-only**. Keep `git diff --stat -- src/ experimental/tablebase/ experimental/das_tablebase/*.hpp experimental/das_tablebase/*.cpp` **completely empty** so ongoing main 20-row work is 100% unaffected. Store data in gitignored `experimental/das_tablebase/data/l19_nnb/`. Disjoint seeds: train `10,000,000+`, val `30,000,000`, held-out `700,000` (untouched until final gate). Wrap chained shell runs in `caffeinate -ims zsh -c '...'` (and use a bounded session-level `caffeinate -ims -t <secs>` during unattended multi-round macOS runs to prevent inter-round idle sleeps).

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

### 1.5 Runtime Move Selection & Evaluation Metrics (`benchmark_nnb_20row`)
- **Hybrid 1-ply + Selective 2-Ply Expectimax on `allOut` Turns (`--allout-ply2-top-k=K|all`):**
  - In-TB child `b'`: `r + δ * V_tb(b', c)` (single float lookup).
  - Mixed IN/OUT turn: OUT child priced at `r + δ * max(0, estCont - outMargin)` (in-TB wins ties).
  - `allOut` turn (`0` in-TB children):
    - `top-k = 0` (1-ply): rank raw `r + δ * estCont` without margin/clamping.
    - `top-k = K | all` (2-ply expectimax, `detail::refineAllOutMovePly2`, `DAS_NN_NOINLINE`, `< 4 KB` stack, zero `___chkstk_darwin`, zero heap allocs): takes the top-`K` (or all) 1-ply candidates and evaluates the exact 7-piece NES expectation over `nextPiece`'s best reply (hitting the TB on ply 2 whenever possible; `top-6` at `0.03–0.04 ms/mv`, `all` at `0.10–0.15 ms/mv`).
- **Standard validation suite (`2,000` paired games, `seed = 30,000,000`, `1009ULL` per-game PRNG stride, L19 `100l` cap + uncapped `maxLines = 0`):**
  - Report Hybrid 1-ply, 2-ply `top-6`, 2-ply `all`, Uncapped 1-ply, and Standalone 171 KB NNUE (`Mean ± SE`, `Median / p90 / Max`, `Goal (100l)`, `Mean Lines`, `TRT`, `TB Hit %`, `allOut %`, `ply2AnyTB2 %`, `avgMaxH`, `Wall ms/mv`, and `empPerLine975` / `empPerLine985`).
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

### Phase NNB-4: Machine-Transfer Handoff & Next Steps (`15M–30M` Scale-Up on Faster Hardware)

*(Note: The 4-arm randomizer comparison was retired by user decision — `V(b, prev)` with true NES RNG is clearly the right model.)*

#### Target Hardware Profile (For Cloud VM / Faster Machine Selection)
- **Pure multi-threaded CPU — no GPU needed:** `128×64` NNUE (`171 KB`) fits in L2 cache and trains in `~2 min` on CPU; a GPU sits idle.
- **Cores & SIMD (#1 speedup):** `16–32` dedicated non-burstable vCPUs (AMD EPYC Genoa/Turin, Intel Emerald Rapids AVX-512, or ARM64 Graviton4 / Google Axion; compile with **`-march=native`** on Linux). Scales near-linearly to `~32` threads (`5M` rounds drop `~15–20 min → ~3–5 min`).
- **RAM & Memory Bandwidth:** **`32 GB`** keeps `5M–20M` fully in RAM (`--policy-cache=ram`, generous OS page cache); **`64 GB`** handles `30M–50M` cleanly. Large L3 cache + DDR5 bandwidth speed up `FlatBoardIndex` and inner policy-eval sweeps.
- **Storage:** `100–250 GB` NVMe SSD (`15M` NNB TB is `660 MB`, `.states.bin` is `240 MB`; Spot/Preemptible instances work well since every round writes atomic checkpoints).

#### Transfer Checklist (Exact Files to Copy Over)
1. **Git code:** Commit or sync `experimental/das_tablebase/nnb/`, `docs/tetris_20row_nnb_plan.md`, and `docs/tetris_20row_tablebase_plan.md` (zero edits to any existing `src/` or parent `experimental/das_tablebase/*.{hpp,cpp}` files).
2. **Minimal data checkpoints (`~287 MB` total) from gitignored `experimental/das_tablebase/data/l19_nnb/`:**
   - `bp5m_pl95_r2.states.bin` (`76 MB`) — best pure `visits >= 2` (`0` sibFillers) on-policy `γ = 0.950` `5M` state set
   - `bp5m_pl95_r2.nnb.tb.bin` (`210 MB`) — best `5M` `V(b, prev)` `γ = 0.950` TB (`E[V(0)] = 2.6146`)
   - `bp5m_pl95_r2.nn.bin` (`171 KB`) — low-MAE (`0.0313`) solver boundary net
   - `bp5m_pl95_r1.nn.bin` (`171 KB`) — survival-biased high-danger (`H16 = -0.039`) runtime net (`338.2k` paired with `r2.tb`)
   - *(Optional baseline reference: `bp5m_pl_r3.{states,nnb.tb,nn}.bin`, `286 MB`, if also probing `γ = 0.955–0.960` at `15M`.)*
3. **Rebuild & verify all 5 NNB binaries on target machine (add `-march=native` on Linux/x86_64/Graviton):**
   ```bash
   for f in solve_nnb_20row train_nn_nnb_20row generate_nnb_20row benchmark_nnb_20row nnb_tb_test; do
     clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. \
       experimental/das_tablebase/nnb/$f.cpp -o build/$f
   done
   ./build/nnb_tb_test   # expect 7/7 suites (28,805 assertions)
   ```

#### Recommended Execution Order on the Faster Machine
1. **Code upgrades (with unit tests + parallel 3-reviewer sign-off):**
   - Add `--allout-ply2-top-k=K` to `generate_nnb_20row` so state-gen rollouts survive droughts (`80%+` Goal) and pack clean `H = 8..12` + `1-hole` boards into `15M–30M`.
   - Add selective `--allout-ply3-beam=K1xK2` (fires only on `allOut` turns where ply-2 has zero TB hits; already proved **`+9.4k / +2.5%` Goal** on `bp5m_pl_r3` at `3.57%` trigger rate) to `nnb_nnue_20row.hpp` + `benchmark_nnb_20row.cpp`.
2. **Scale `γ = 0.950` (and optionally check `γ = 0.955–0.960` at `15M`, where less margin compounding may shift the peak slightly upward) to `15M–30M` pure `visits >= 2` boards:**
   - Enforce Section 0 invariants: `--merge-mode=pin` when growing (`5M → 15M`, `--sibling-min-visits=0` on multi-pass growth), `--merge-mode=compete` on same-cap rounds, `--policy-cache=disk` above `6M` if RAM-constrained (or `--policy-cache=ram` with `>= 32 GB` RAM), `--boundary-margin >= 3× valMAE`, **never `--boundary-scale > 1.0`**, verify `maxVBoard` (`holes == 0`), OOD monotonicity, & Soft-MC `z <= 3.5`.
3. **Optional runtime rescue NNUE test at `15M`:** Test pairing the converged `γ = 0.950` TB with a dedicated survival-biased / out-of-TB-heavy, warm LCB (`--overest-weight`), or higher-`γ` runtime rescue NNUE (building on the `r2.tb + r1.nn` `+4k–6k` finding), cleanly separated from the low-MAE symmetric solver boundary NNUE.
4. **Final Held-Out Gate & Retrospective Doc:**
   - Run the final champion **once** on untouched held-out **`seed = 700,000`** (`2,000g` paired) and write the human-readable retrospective doc per `AGENTS.md`.
