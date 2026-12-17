# Plan: 20-Row Level 19 30 Hz 0-Frame Next-Box Hybrid TB + NNUE (V(b, c))

**Audience:** Engineering agents executing Phases EZ-0 through EZ-5.
**Commit Tag Prefix:** `EZ-<phase>:` (e.g., `EZ-0:`, `EZ-1:`). Qualitative changes only — never put benchmark numbers in commit messages.
**Goal:** Build, train, and evaluate a **30 Hz (`"X."`), 0-frame reaction time, stationary Level 19 Next-Box (NB)** Hybrid Tablebase + NNUE engine under `experimental/das_tablebase/`, testing the hypothesis that high-mobility clean-board play is an "easy" regime where the agent stays almost entirely in-TB or on clean near-TB boards that the distilled NNUE evaluates accurately (achieving near-optimal 0→230 play without the out-of-TB crisis bottleneck seen in 10 Hz DAS / NNB).

Companion references:
- [docs/universal_tb_training_strategy.md](../universal_tb_training_strategy.md) — **Universal Tablebase & NNUE Training Strategy** (strict regime isolation, Step B0 scratch bootstrap, v3 256×64 standard loss, Universal Base Convergence U1, optional Universal Out-of-TB Curriculum U2, Pilot-First Scaling, Health Gates).
- [docs/plans/completed_2026-11-25_tetris_20row_tablebase_plan.md](completed_2026-11-25_tetris_20row_tablebase_plan.md) — **Section 0 Non-Negotiable Tablebase Training Invariants & Pre-Flight Checklist** (mandatory re-read before every CLI run).
- [docs/mistakes_and_learnings.md](../mistakes_and_learnings.md) — failure catalogue (margins, boundary cliffs, OOD probes, sampling traps, cost estimation).
- [docs/time_estimation.md](../time_estimation.md) — same-host throughput anchors, Rule 5 slice timing, and ±25% Merits/Demerits scoreboard.
- [AGENTS.md](../../AGENTS.md) — change discipline, verification matrix, mandatory 3-reviewer gate.

---

## 0. Mandatory Pre-Flight Checklist & 30 Hz Invariants

Before proposing or launching any `generate_20row`, `solve_20row`, `train_nn_20row`, `harvest_out_of_tb_teacher_20row`, or `benchmark_20row` run, re-read **Section 0 of [docs/plans/completed_2026-11-25_tetris_20row_tablebase_plan.md](completed_2026-11-25_tetris_20row_tablebase_plan.md#L13-L68)** and verify every applicable invariant plus the 30 Hz-specific rules below:

1. **Strict `(inputSpeed, mode, level, γ)` isolation:** Never mix 10 Hz and 30 Hz tablebases, NNUEs, state sets (except noting that `.states.bin` is unlabeled — do **not** seed 30 Hz from 10 Hz states because height/mobility distributions differ sharply), or dig teachers. Binary headers must enforce `InputSpeed` equality at every load boundary.
2. **No cold PerLine from V = 0 (always approach from below):** Start absolute-scratch PerLine training via Step B0 (converge same-regime PerPiece γ = 0.995 from V_out = 0, bridge once with α ≤ 1.0 such that the boundary payout lands **below** the target equilibrium — α · E_src − m ≤ E_target, i.e., Δ ≤ 0 — then converge unscaled matched PerLine rounds until |E_k − E_{k−1}| ≤ 0.15). Never benchmark a bridged TB; never use α > 1.0. *(Per [gamma_transfer_guide.md](../gamma_transfer_guide.md) §2.1 & §6.1: α = 1.0 is ideal whenever E_src already sits slightly below E_target; α < 1.0 is used only when E_src > E_target so exits never overpay.)*
3. **High-γ margin vs. burn-cost discipline:** At near-100% TRT, equilibrium value grows as $E[V(0)] \approx \frac{1}{1 - \gamma^4}$ (~17 Teq at γ = 0.985, ~25 at 0.990, ~50 at 0.995) while single-burn cost stays roughly constant at $c \approx 0.22$ Teq. Keep stationary solver margin $m \ge \max(\lceil 3 \times \text{valMAE} \rceil_{0.01}, \lceil \text{Messy p95} \rceil_{0.01})$ and enforce E_bound − m ≤ E_target, **and** explicitly inspect m / c, Soft-MC `steps`, and burn rate so proportional NNUE error scaling does not silently turn solver margin into a multi-burn cliff.
4. **30 Hz-calibrated OOD probes:** At 30 Hz on Level 19, column-0 reachability extends to height 14 and column-9 to height 15 — so `clean_H12` and `clean_H14` are genuinely alive (unlike 10 Hz L19 where they are dead). Gate OOD monotonicity on the 30 Hz alive-to-dead ladder (`clean_H12` > `clean_H14` > `clean_H16` ≥ `clean_H18`, with `clean_H18` and `spire_H18` near/below 0).
5. **`!fitsKey -> 0.0`, no silent clamping, and full post-solve gates:** Keep ≥ 10-hole continuation strictly 0.0 in solvers and state gen. After every solve verify unmasked `maxVBoard` (`holes == 0`, `maxV < theoreticalMax`), Soft-MC z ≤ 3.5, and non-collapsed Soft-MC `steps`.
6. **Pilot-first & measured timings:** Never quote unmeasured 30 Hz solve/harvest/bench wall times without timing a small representative slice first ([docs/time_estimation.md](../time_estimation.md) Rule 5), and log every ≥ 5m run on the Merits/Demerits scoreboard.
7. **Strict `src/` isolation & seed hygiene:** Keep `git diff --stat -- src/` and `experimental/four_row_tablebase/` completely empty. Store all data under gitignored `experimental/das_tablebase/data/l19_30hz/`. Disjoint seeds: train 10,000,000+, validation 30,000,000, held-out test 700,000 (strictly untouched until Phase EZ-5). Wrap chained macOS runs in `caffeinate -ims zsh -c '...'`.

---

## 1. Locked Technical Design Decisions

### 1.1 Scope, Hypothesis & Ruleset
- **Play mode:** Next-Box (`PlayMode::NextBox`) only. Both current piece `c` and next piece `n` are known at spawn (frame 0). No-Next-Box 30 Hz is out of scope for this plan (though parameterizing `core_20row.hpp` makes it trivial later).
- **Input speed & reaction time:** 30 Hz periodic tap timeline (`"X."`, period 2 frames, `dasCharge = -1`), **0-frame reaction time** (`reactionTime = 0`). No DAS charge state (K = 1), no mid-air reaction-time adjustment tree, no `solve_rt_20row`.
- **Gravity & horizon:** Stationary Level 19 (`gravity = 2`, drops on odd frames `frameIndex & 1`).
  - Note: in NTSC NES Tetris, starting on Level 19 stays on Level 19 through line 139 (`lines < 136` transition check in `getLevelAfterLineClears20`), increments level every 10 lines from 140..229 (20× through line 139, ramping 21×..29× across lines 140..229), and hits the Level 29 killscreen at line 230.
  - This plan solves **stationary Level 19** only (no finite-horizon multi-slice solver) and evaluates it on:
    1. **Headline metric:** Unconditional paired average NES score on **full NTSC Level 19 start 0→230 lines** (`--mode=full19`, exact 20×..29× scoring, stopping at 230 lines), alongside 230-line Goal %, TRT, TB Hit %, and `allOut` %.
    2. **Secondary metrics:** Stationary Level 19 0→230 (flat 20×) and uncapped stationary survival (`--mode=l19 --max-lines=uncapped --max-pieces=20000`) to quantify long-run death rate and true equilibrium score.
- **Core hypothesis under test:** In high-mobility 30 Hz 0f NB play, does a 5M → 10M (→ 15M) TB + clean distilled NNUE stay almost entirely on clean in-TB / near-TB boards—yielding near-optimal 0→230 play with both a small 5M→10M/15M scaling tail *and* a small TB+NN vs. standalone-NN gap (unlike 10 Hz DAS NNB, where 5M→15M was flat because out-of-TB NN errors capped survival at ~93%)?

### 1.2 Move Generation Spec (Option A — `fastMoveSearch("X.")` Parity)
- **Locked fidelity:** Exact bit-for-bit parity with `src/backend/move_search.cpp::fastMoveSearch(gs, piece, "X.", moves)` (identical lock set to `src/backend/full_move_search.cpp` tap mode `dasCharge = -1, reactionTime = 0, timeline = "X."` for basic placements + depth-1 tucks/spins under `CAN_TUCK == 1`).
  - Full frame-exact multi-tuck / delayed-spin BFS (Option B) is explicitly deferred; on clean 0-hole stacks Option A and Option B are virtually identical, and Option A preserves exact parity with StackRabbit's production `"X."` engine and tap playback.
  - Soft-drop adds zero extra placements on Level 19 because Level 19 gravity is already 1 row every 2 frames.
- **Parameterization (`core_20row.hpp`):**
  - Introduce `enum class InputSpeed : uint8_t { Hz10 = 0U, Hz30 = 1U };` with helpers `inputSpeedName`, `parseInputSpeed`, `inputTimelinePeriod(InputSpeed)` (6 vs. 2), and `inputTimelineStr(InputSpeed)` (`"X....."` vs. `"X."`).
  - Generalize `SHIFT_Y` lookup table to `SHIFT_Y_TABLE[2][4][2]` indexed by `[speed][gravity][initialY == -2]`.
    - Check for `Hz30, gravity = 2`: `initialY = -1` gives `{0, -1, 0, 1, 2, 3, 4}`; `initialY = -2` (I-piece) gives `{0, -2, -1, 0, 1, 2, 3}`.
  - Generalize `exploreHorizontally` / `runBasicSearch` / `findPlacements` / `hasAnyLegalMove` / `generateTransitions`:
    - Keep existing `findPlacements10Hz` / `hasAnyLegalMove10Hz` / `generateTransitions10Hz` as thin inline wrappers delegating to `InputSpeed::Hz10` so all existing 10 Hz callers and tests remain unaffected and zero-overhead.
    - **Cycle specialization correctness note:**
      - For `Hz30` (`period = 2`) with `Gravity = 2` (L19): frame 0 = input only, frame 1 = gravity only — uniform 2-frame cycle with `DROPS_AFTER_INPUT = 1`.
      - For `Hz30` with `Gravity = 1` (L29): frame 0 = input + 1 drop (before `emitDroppedPlacement`), frame 1 = 1 drop (`DROPS_AFTER_INPUT = 1`).
      - For `Hz30` with `Gravity = 3` (L18): `lcm(2, 3) = 6`, so input and gravity collide on frame 2 (`isGravityFrame` varies per input step). **Do not** use a constant `DROPS_AFTER_INPUT` for `(Hz30, Gravity = 3)` — use a frame-exact loop matching `src/backend/move_search.cpp::exploreHorizontally` so all gravities `{1, 2, 3}` maintain 100% bit-exact parity.
  - Verify `MAX_PLACEMENTS = 256` never truncates at 30 Hz (assert in debug builds and audit peak placement count in Phase EZ-0 & unit tests).

### 1.3 Bellman Formulation & High-γ Dynamics
- **Exact stationary Next-Box V(b, c) (`SRTBV003`, 7 floats/board):**
  $$V(b, c) = \sum_{n=0}^{6} P_{\text{NES}}(n \mid c) \max_{a \in \text{Moves}_{30\text{Hz}}(b, c)} \Big[\, r(\text{lc}_a) + \delta(\text{lc}_a)\, V(b'_a, n) \,\Big]$$
  - Reward: normalized NES Tetris-equivalents $r(0..4) = \{0, 1/30, 1/12, 1/4, 1.0\}$.
  - Discount $\delta(\text{lc})$: PerPiece (γ) during Step B0 warmup; PerLine (`PER_LINE_STEP_TIEBREAK` $\cdot \gamma^{\text{lc}}$, with `PER_LINE_STEP_TIEBREAK = 0.9999`) for production solves.
  - Out-of-TB boundary payoff (`fitsKey == true` only; ≥ 10 holes strictly 0.0):
    $$B(b', n) = \max\!\big(0,\; \alpha \cdot \max(0, \hat{V}_{\text{NN}}(b', n)) - m\big), \quad \alpha \le 1.0$$
  - Empty-board metric: $E[V(0)] = \sum_{c=0}^{6} \pi_{\text{NES}}(c)\, V(0, c)$.
- **Solver adjustments (`solve_20row.cpp`, `solver_20row.hpp`):**
  - Thread `InputSpeed` into `SolveConfig20`, `SoftBoundaryEval20`, `computeBellmanBackup20`, `solveTablebase20`, and `evaluateSoftBoundaryMc20`.
  - Enable `--boundary-scale=F` in (0, 1.0] for Next-Box `SRTBV003` solves (currently restricted to NNB at [solve_20row.cpp](file:///Users/gregcannon/Documents/StackRabbit/experimental/das_tablebase/solve_20row.cpp#L448)) so Step B0's one-time downward PerPiece → PerLine bridge is supported natively.
  - **High-γ convergence headroom:** At PerLine γ = 0.990–0.995, effective per-piece contraction is $\approx \gamma^{0.4} \approx 0.996\text{–}0.998$. Allow `--inner-sweeps` up to 400–600 (and confirm `--max-v-guard=500.0` stays well above E[V(0)] ≈ 50 Teq; `TERMINAL_MAX_PAYOFF = 2047.0` in `solver_20row.hpp` has >40× headroom).
  - **Loss hyperparameter check at high γ:** Standard Universal Strategy loss (`--val-weight=3.0 --child-val-weight=3.0 --rank-weight=1.5 --huber-delta=0.25 --temp=0.35`) was calibrated at E ≈ 6–10 Teq. Keep defaults for the initial pilot, and inspect valMAE, Messy p95, and move-ranking top1 at γ ≥ 0.990 before changing any loss knob (if E = 25–50 makes Huber linear over almost all errors while burn advantage remains ~0.22 Teq, record empirically and A/B before modifying).

### 1.4 Binary Format Tagging & Backwards Compatibility
All existing 10 Hz artifacts must remain 100% loadable without re-generation, while any 10 Hz ↔ 30 Hz cross-pairing must fail loudly:

| Format | Struct & Existing Reserved Field | 30 Hz Encoding | Validation Contract |
|---|---|---|---|
| `SRSTV002` (`.states.bin`) | Unchanged (`StatesHeaderV2`) | Unlabeled `BoardKey` set (stored in `data/l19_30hz/`) | Mode/speed-neutral; never reuse 10 Hz state sets for 30 Hz by convention. |
| `SRTBV003` (`.tb.bin`) | `TablebaseHeaderV3::flags` (`uint32_t`, bit 0 = PerLine, bits 1..31 currently 0) | Add `TB_FLAG_INPUT_30HZ = 1U << 1`; helper `tbInputSpeed(hdr)` returns `Hz30` iff set, else `Hz10`. | Update `validateTbHeaderV3` mask to `TB_FLAG_DISCOUNT_PER_LINE \| TB_FLAG_INPUT_30HZ`. Every loader/CLI enforces `tb.inputSpeed() == expectedSpeed` (and `--init` / `--boundary-nn` / `--tb` speed match). |
| `SRNNV001` (`.nn.bin`) | `TinyNnHeader::reserved` (`uint16_t` at offset 30, currently must be 0) | Split into `uint8_t inputSpeed` (offset 30: 0 = `Hz10`, 1 = `Hz30`) + `uint8_t reserved` (offset 31: must be 0). Preserves `sizeof(TinyNnHeader) == 32` and endian-safe zero-byte compatibility with all existing 10 Hz `.nn.bin` files. | `TinyDasNet::inputSpeed` populated on load/save; reject `inputSpeed > 1` or `reserved != 0`; update `offsetof` static asserts. Enforce `net.inputSpeed == tb.inputSpeed()` in `solve_20row`, `train_nn_20row` (`--guide-nn` / `--init-nn`), `generate_20row`, and `benchmark_20row`. |
| `SRDIGT02` *(Tier B only)* | `OutOfTbTeacherHeader` flags/reserved | Tag `inputSpeed` only if Phase EZ-4 is triggered. | Reject cross-speed teacher datasets in `train_nn_20row`. |

### 1.5 NNUE Architecture, 30 Hz Feature Caps & OOD Probes (`nnue_20row.hpp`)
- **Architecture:** Standard Universal Strategy v3 256×64 (`--feature-version=3 --h1=256 --h2=64`, 335 inputs, 7 outputs, ~404 KB), cold-started on each U1 round, 1.0M clean decisions / 15k val decisions, 50 epochs (lr = 2e-3 → 5e-5), unified `--danger-frac=0.15`.
- **Exact 30 Hz reachability caps:** Dispatch both v2 globals (`inaccLeft` / `inaccRight` at lines 537–541) and v3 suffix (`NN_V3_LEFT5_*`, `NN_V3_LEFTL_*`, `NN_V3_RIGHT4_*` at lines 223–233, 364–392) on `(inputSpeed, gravity)`:
  - `V3_30HZ_L19_LEFT5_CAP[10]  = {14, 14, 15, 16, 17, 18, 19, 20, 20, 20}`
  - `V3_30HZ_L19_LEFTL_CAP[10]  = {14, 15, 15, 16, 17, 18, 19, 20, 20, 20}`
  - `V3_30HZ_L19_RIGHT4_CAP[10] = {20, 20, 20, 20, 20, 18, 17, 16, 15, 15}`
  - For v2 globals `[240..268]`: when `inputSpeed == InputSpeed::Hz30`, derive `L19_30HZ_LEFT_CAP[5] = {14, 14, 15, 16, 17}` and `L19_30HZ_RIGHT_CAP[4] = {17, 16, 15, 15}` (preserving bit-exact 10 Hz values when `inputSpeed == InputSpeed::Hz10`).
  - Also add 30 Hz caps for `GRAVITY_L18` and `GRAVITY_L29` computed directly from `src/backend/piece_ranges.cpp::getPieceRangeContext("X.", g, false)` and pin them in a unit test!
  - `TinyDasNet::extractInputFeatures` passes `this->inputSpeed` automatically alongside `this->effectiveGravity()`.
- **OOD probes (`printOodProbes`):**
  - Keep existing 6 probes (`empty`, `clean_H12`, `clean_H14`, `clean_H16`, `3hole_H12`, `spire_H18`) and add `clean_H18` when `net.inputSpeed == InputSpeed::Hz30` (or unconditionally as a 7th probe), since at 30 Hz L19 `clean_H12` and `clean_H14` are alive while `clean_H16` is marginal and `clean_H18` is dead.

### 1.6 Runtime Search, Benchmark Modes & Baselines (`benchmark_20row.cpp`, `eval_adapter.hpp`)
- **Fast 0-frame TB+NNUE path:** `benchmark_20row.cpp` lines 423–455 already routes `SRTBV003` through `chooseHybridMove20` (pure `Board20`, zero `GameState` rebuild overhead). Thread `InputSpeed` into `chooseHybridMove20` and `UnifiedEngineConfig` / `TbNnPrecomputeOptions`.
- **New `BenchMode::Full19` (`--mode=full19`):**
  - Starts at `level = 19, lines = 0`, non-stationary (`stationary = false`), default `maxLines = 230` (killscreen stop at 230), using exact `getLevelAfterLineClears20` (stays L19 until line 140, increments 20..28 every 10 lines, hits L29 at 230) and exact `nesRawScore`.
  - Records unconditional `scoreAt140`, `scoreAt220`, `scoreAt230`, 230-line Goal %, TRT, TB Hit %, `allOut` %, `ply3` %, `avgMaxH`, and wall ms/move.
- **Apples-to-apples StackRabbit 30 Hz 0f baselines:**
  - Parameterize `chooseEval2PlyMove` and `chooseProductionPrecomputeMove` in `eval_adapter.hpp` on `InputSpeed` (passing `"X."` into `BackendContexts`, `fastMoveSearch`, and `preparePrecomputeState`).
  - Standard baselines on `full19` (seed 30,000,000, `--input-speed=30hz`, `--aggro=hyper`; `precompute` also passes `--das=0 --rt=0`):
    1. `eval2ply` (`--agent=eval2ply`, fast 2-ply heuristic, 0 playouts, HYPER burnCoef = −30; also `safe` for comparison),
    2. `precompute` 49×2 b=20 (`--agent=precompute --das=0 --rt=0 --playouts=49 --playout-len=2 --breadth=20 --aggro=hyper`),
    3. `precompute` 200 ms b=-2 (`--agent=precompute --das=0 --rt=0 --playouts=200 --breadth=-2 --aggro=hyper`, after 7T calibration at `"X."`).
- **Search depth diagnostics (`--agent=tbnn`):** Evaluate each TB+NNUE pairing at:
  - 1-ply / 2-ply OUT → TB2 (`--out-ply=2`),
  - 3-ply allOut (`--out-ply=3 --out-ply3-mode=allout --out-topk=6`),
  - Standalone NNUE (`--agent=tbnn --nn=... --discount-mode=line --gamma=<γ>`, no TB).

### 1.7 Data Layout, Footprint & Compute Budget
- **Artifact directory:** `experimental/das_tablebase/data/l19_30hz/` (gitignored).
- **Per-board memory/disk (`SRTBV003`, K16-Opt2c):**
  - Solver RAM: ~161 B/board base + `PolicyActionStore20` (196 B/board Hard / 392 B/board Soft) -> **1.78 GB** Hard / **3.17 GB** Soft at 5M (`--policy-cache=ram` safe), and **2.27 GB** Soft at 10M with `--policy-cache=disk` (`> 6M` disk rule).
  - Disk: `.states.bin` = 16 B/board (80 MB @ 5M, 240 MB @ 15M), `.tb.bin` = 44 B/board (220 MB @ 5M, 660 MB @ 15M), `.nn.bin` = 404 KB (v3 256×64).
- **Wall-time discipline:** Exact 30 Hz throughput is **unmeasured** on this host (expect moderately slower per-board solve times than 10 Hz `solve_20row`'s 8–10m @ 5M local Mac due to higher branching factor and higher-γ inner-sweep counts). Measure a representative 1% slice / Phase EZ-0 microbench before quoting multi-stage schedules, and record measured 30 Hz rates in [docs/time_estimation.md](../time_estimation.md).

---

## 2. Phased Implementation & Execution Plan

### Phase EZ-0: 30 Hz Feasibility & Revisit-Rate Spike (`EZ-0:`)
Measure real 30 Hz Level 19 revisit rates, height/hole distribution, K16-Opt2c coverage, and branching factor *before* modifying solver/trainer code.

- [x] **Parameterize `phase0_spike.cpp` with `--timeline=STR` (default `"X....."`) and `--start-lines=N`:**
  - Keep read-only against `src/backend/`. Added `--timeline=X.` validation, `goalGames`, `tetrisLines`, and `maxBranch` reporting. Compiled cleanly with `-O3 -std=c++17 -pthread -Wall -Wextra -Werror`.
- [x] **Run 30 Hz Level 19 spike (`--timeline=X. --level=19 --start-lines=0 --max-lines=230 --stationary=0`):**
  - 2k-game aggression screen (`eval2ply`, 0 playouts): `hyper` = 665,946 (52.2% goal, 49.1% 0h — over-greedy without playouts), `aggro` = 1,014,772 (79.4% goal, 74.3% 0h), `safe` = **1,091,829** (86.0% goal, 72.1% TRT, 79.2% 0h). Note: `eval2ply` Round-0 seed will use `--aggro=safe` (much cleaner seed states), while `precompute` baselines use `--aggro=hyper`.
  - Full 25k-game spike (`safe`, 13.91M train moves / 4.91M unique boards, 1,000 disjoint test games, `data/l19_30hz/logs/ez0_spike.log`):
    - Out-of-sample TB Hit Rate: 100k = 40.49% | 500k = 59.52% | 1M = 65.46% | 2.5M = 69.83% | 5M/ALL = **72.98%** (0-hole: **86.79%**; vs. 10 Hz L19 59.5% / L18 63.7%).
    - Height stratification: H ≤ 8 = 61.77% (hit 82.09%), H = 9..12 = 32.08% (hit 65.56%), H = 13..15 = 5.22% (hit 23.53%), H ≥ 16 = 0.92%.
    - Hole stratification: 0h = 79.49%, 1h = 5.60%, 2..4h = 6.20%, 5..9h = 6.79%, 10+h = 1.91%.
    - K16-Opt2c coverage: **98.09%** of ALL moves, **99.89%** of revisited moves (99.92% @ 2.5M).
    - `fastMoveSearch("X.")`: 308 ns/call, `avgBranch` = 23.1, `maxBranch` = 40 (< 256).
- [x] **Phase EZ-0 Gate:** PASS — K16-Opt2c covers 98.09% of all / 99.89% of revisited moves, `maxBranch` = 40 ≪ 256, and 72.98% hit rate from heuristic play alone strongly supports 5M → 10M scaling.

---

### Phase EZ-1: Tier-A 30 Hz Engine, Format Tagging, Features & Verification (`EZ-1:`)
Wire `InputSpeed` cleanly across the 0-frame NB pipeline in small, independently revertible steps.

- [x] **Step 1.1 — Core 30 Hz physics (`core_20row.hpp`, `eval_adapter.hpp`):**
  - Add `InputSpeed` enum (`Hz10`, `Hz30`), generalized `SHIFT_Y_TABLE`, `findPlacements(..., InputSpeed)`, `hasAnyLegalMove(..., InputSpeed)`, and `generateTransitions(..., InputSpeed)` (keeping `*10Hz` inline wrappers).
  - Implement uniform fast path for `(Hz30, Gravity ∈ {1, 2})` and frame-exact loop for `(Hz30, Gravity = 3)`.
  - Parameterize `BackendContexts::make(InputSpeed)`, `chooseEval2PlyMove`, `chooseEval1PlyMove`, and `chooseProductionPrecomputeMove` in `eval_adapter.hpp`.
- [x] **Step 1.2 — Binary format tagging & NNUE features (`tablebase_io_20row.hpp`, `nnue_20row.hpp`):**
  - Add `TB_FLAG_INPUT_30HZ` to `TablebaseHeaderV3::flags`, update `validateTbHeaderV3` / `writeTablebaseV3`, and expose `inputSpeed()` on `MappedDasTablebase` & `IndexedDasTablebase`.
  - Split `TinyNnHeader::reserved` into `uint8_t inputSpeed` + `uint8_t reserved`; update `TinyDasNet::save` / `loadImpl` and validate `inputSpeed <= 1 && reserved == 0` (rejecting 30 Hz on NNB/FH/multi-bucket formats).
  - Add exact 30 Hz L18/L19/L29 reachability caps to `nnue_20row.hpp` (both v2 globals and v3 suffix), thread `InputSpeed` through `extractNnFeatures20`, `computeBatchSliceLossAndGrad`, `evaluateNnOnDecisions*`, `anyPieceHasLegalMove`, `bestReplyNn*`, `chooseHybridMove20`, `sampleDistillDataset20`, and add `clean_H18` to `printOodProbes`.
- [x] **Step 1.3 — Solver, state-gen, trainer & benchmark CLIs:**
  - `solver_20row.hpp` + `solve_20row.cpp`: add `--input-speed=10hz|30hz` (auto-inherited via shared `das::cli::InputSpeedResolver` from `--init` / `--boundary-nn` / `--in`, erroring on any mismatch), stamp `TB_FLAG_INPUT_30HZ`, thread into `NnSoftBoundaryEval20` & `evaluateSoftBoundaryMC20`, and enable `--boundary-scale` (≤ 1.0, mutually exclusive with `--boundary-ply=2`) for NB `SRTBV003`.
  - `state_gen_20row.hpp` + `generate_20row.cpp`: add `--input-speed=10hz|30hz` (validated against `--tb`, `--nn`, and `--merge`), thread into `--seed-eval` and on-policy `SRTBV003` rollouts.
  - `train_nn_20row.cpp`: inherit `inputSpeed` from `SRTBV003` `--tb`, enforce match on `--guide-nn` / `--init-nn`, stamp `TinyDasNet::inputSpeed`, and pass `inputSpeed` into `sampleDistillDataset20` and `trainTinyDasNet`.
  - `das_engine_20row.hpp`, `tbnn_precompute_adapter.hpp`, `benchmark_20row.cpp`: add `--input-speed=10hz|30hz` (auto-detected & mismatch-checked against `--tb`/`--nn`), add `BenchMode::Full19` (`--mode=full19`, `level=19, startLines=0, default maxLines=230`), wire `"X."` + `dasCharge = -1, reactionTime = 0` defaults into `eval2ply` / `precompute` / `tbnn-precompute`, and optimize `rt=0` in `tbnn_precompute_adapter.hpp`.
  - `inspector_routes.hpp`, `inspector_server.cpp`: auto-detect `InputSpeed` from loaded `SRTBV003`/`SRNNV001` (rejecting cross-speed pairings), initialize `BackendContexts::make(inputSpeed)`, thread `inputSpeed` through `findPlacements`, `chooseEval2PlyMove`, and `UnifiedEngineConfig`, and display input speed in the startup log, `/ping`, `/state-info`, and `/moves`.
- [x] **Step 1.4 — Unit tests, verification matrix & mandatory 3-reviewer gate:**
  - Added 30 Hz parity, v3 cap parity, header/cross-speed rejection, H1 train/eval feature-speed parity, tiny 30 Hz MPI 1T==4T + Soft-MC + `--boundary-scale` + NNUE distill + Inspector + `Full19` tests in `das_tb_test.cpp` (57/57 test cases, 11,821,017/11,821,017 assertions PASS).
  - Full verification passed: `npm run format_cpp` (drift reverted), `-Wall -Wextra -Werror` + `-DNDEBUG -fsyntax-only` on all modified binaries, `./build/das_tb_test`, `npm run cpp_test_unit` (85/85), `npm run precompute_static_lint` (0), `git diff --stat -- src/` empty.
  - **Parallel 3-Reviewer Sign-Off (Logic, Perf & Scale, Readability):** all HIGH/MEDIUM findings fixed and re-verified before Phase EZ-2.
    - [x] Logic Reviewer: **SIGNED OFF** (caught H1 `extractNnFeatures20` missing `net.inputSpeed` in 4 train/val calls, M1 `--merge` speed check, M2 NNB `inputSpeed` guard, L1–L5 — all fixed + H1/M2 pinned by unit tests).
    - [x] Perf & Scale Reviewer: **SIGNED OFF** (0 HIGH; fixed M1 `rt=0` duplicate `fullMoveSearch` & 7× redundant ply-2/3 work in `tbnn_precompute_adapter.hpp`; verified 0-byte struct widening and branchless ARM64 codegen).
    - [x] Readability Reviewer: **SIGNED OFF** (0 HIGH; fixed M1 `chooseEval2PlyMove`/`chooseEval1PlyMove` naming, M2 `NnSoftBoundaryEval20` mutual-exclusion guard/comments, M3 shared `InputSpeedResolver` in `cli_utils_20row.hpp`, M4 `phase0_spike.cpp` `--help` & strict parsing, M5 `benchmark_20row.cpp` `--help` docs, L1–L5).

---

### Phase EZ-2: 5M Pilot, Step B0 Bootstrap & γ Bracket (`EZ-2:`)
Run the full stationary pipeline at 5M locally on the 16 GB Mac, measure real 30 Hz timings, and bracket γ empirically on 230-line `full19` games.

- [x] **Step 2.1 — Benchmark 30 Hz 0f StackRabbit baselines (seed 30,000,000, `full19` 0→230, `--aggro=hyper`):**
  - `eval2ply --aggro=hyper` (2,000g): 668,279 ± 7,708 (50.1% goal, 52.5% TRT, 10.6s).
  - `eval2ply --aggro=safe` (2,000g): **1,100,821 ± 5,767** (87.0% goal, 72.5% TRT, 83.6% maxout, 12.8s).
  - `precompute 49×2 b=20 --aggro=hyper` (20g probe, 8T): **1,296,806** (med 1,403,220, p90 1,449,660, max 1,502,040, 90.6% TRT, 90.0% goal, 3.0s/g).
- [x] **Step 2.2 — Round 0 seed state set (`r0_2p67m.states.bin` → `r1_3p75m.states.bin` → `pl990_5m.states.bin`):**
  - Generated 2,672,590 pure visits ≥ 2 states via `eval2ply safe` (250k games, 62.1M moves, 34.3M raw uniques, `sibFill = 0`, 14.1m), then dropped `eval.cpp` completely and grew on-policy to 3,747,880 (`r1_3p75m.states.bin`, 22.4m) and **5,000,000 pure visits ≥ 2** (`pl990_5m.states.bin`, 569,730 games, 85.7M moves, 96.1% in-K16, 14.1M raw uniques, `sibFill = 0`, 14.5m).
  - Measured local Mac 10T 30 Hz rates and logged all ≥ 5m jobs in [docs/time_estimation.md](../time_estimation.md).
- [x] **Step 2.3 — Step B0 (PerPiece γ = 0.995 warmup → one-time bridge from below into PerLine γ = 0.990):**
  - Diagnosed and fixed a 30 Hz Round-0 weight-explosion failure mode: default `--weight-decay=1e-5` on the noisy Hard V_out = 0 `pp_r0` TB drove `v3 256×64` weights to `max|W| = 7.5–9.7` (`rms = 0.25–0.45`), producing `+26` single-piece OOD spikes on 6-hole overhangs (`pp_r1` spire caught by our `maxVBoard holes == 0` gate; 26× ply-1 vs. ply-2 NN-only gap). Raising `--weight-decay=3e-4..5e-4` (with `--danger-frac=0.20 --danger-eps=0.55`) eliminated weight explosion completely and produced strictly monotonic OOD through H = 18.
  - Converged `pp_r0` (E = 4.442) → `pp_r1_2p67m_wd` (E = 5.541, z = 0.16, steps = 114.9, 0h maxV = 8.09) → `pp_r2_3p75m` (E = 8.134 ≥ 7.5, z = 1.45, steps = 223.3, 0h maxV = 10.65; 200g `full19` TB+NN 2-ply = 1,018,630, NN-only 2-ply = 976,414).
  - Bridged once from below (`α = 1.0`, `m = 1.40`, `E_bound − m = 6.74 ≪ E_target`, no `--init`, no PerPiece `--guide-nn`) into `pl990_b0_3p75m` (E = 10.637, z = 0.01, steps = 221.9, 0h maxV = 11.97) → matched unscaled `pl990_r1_3p75m` (E = 11.713, z = 0.57, steps = 201.2, 200g 2-ply = 1,059,093) → 5M matched unscaled `pl990_r2_5m` (E = 13.556, z = 0.60, steps = 305.7, valMAE = 0.1924, Messy p95 = +0.9613, strictly monotonic OOD through H = 18; 200g `full19` 3-ply allOut = **1,132,618 ± 6,322**, **99.5% goal**, **99.5% maxout**, **96.76% TB hit**, 0.47% allOut, 69.3% TRT; 2-ply = 1,125,800; NN-only 2-ply = 1,062,828).
- [x] **Step 2.4 — 5M γ bracket (0.975 / 0.985 / 0.990 on shared `pl990_5m.states.bin`, pure same-regime U1):**
  - **`γ = 0.975` (`pl975_r0_5m` → `pl975_r1_5m`, `m = 1.03`):** Hard r0 solved in 4.2m (E = 5.628, steps = 302.3, 69.4% TRT TB-only); r1 Soft MPI converged cleanly (E = 6.261, 0h maxV = 7.05, valMAE = 0.1351, Messy p95 = +0.5953, strictly monotonic OOD through H = 18). 200g `full19` (`seed = 30000000`, `m = 0.15`): 3-ply allOut = **1,141,335 ± 13,241** (med **1,182,990**, max **1,356,280**, **72.7% TRT**, 92.5% goal, 95.8% hit), 2-ply = 1,072,922, NN-only 2-ply = 1,055,474.
  - **`γ = 0.985` (`pl985_r0_5m` → `pl985_r1_5m`, `m = 1.15`):** Hard r0 solved in 4.9m (E = 8.012, steps = 356.1); r1 reached E = 9.310 (valMAE = 0.1848, Messy p95 = +0.848) but inherited positive holed-stack OOD error (`3hole_H12 = +1.71` vs. −0.13 / −1.63 on 0.975 / 0.990), causing premature TB exits (`allOut = 3.84%`) and regressing 200g `full19` to 692,391 (34.5% goal) — demonstrating that 1-round Hard-seed U1 at high γ needs a second matched round (or tighter OOD gate on `3hole_H12`) before comparing fairly.
  - **`γ = 0.990` (`pl990_r2_5m`, `m = 0.25`):** Highest survival and lowest variance (**99.5% goal**, **99.5% maxout**, **96.76% hit**, 1,132,618 3-ply / 1,125,800 2-ply / 1,062,828 NN-only 2-ply), with further TRT headroom via additional matched rounds (`r3..r5`) to close the boundary margin drag (`E = 13.56` vs. equilibrium ~20–23).
- [x] **Phase EZ-2 Gate:** Both `pl990_r2_5m` (99.5% goal, lowest 2-ply/3-ply gap at +6.8k) and `pl975_r1_5m` (higher TRT 72.7%, higher median 1,183k, faster margin convergence at `Messy p95 = +0.595`) beat `eval2ply safe` (1,100.8k) on validation and proceed to untouched held-out `seed = 700,000` evaluation before the 6-hour autonomous window closes. *(Follow-up queued: additional matched rounds on `pl975`/`pl990` to drive TRT toward 85–90%, plus Phase EZ-3 5M → 10M scaling.)*

---

### Phase EZ-3: Capacity Scaling (5M → 10M → 15M) & Hypothesis Test (`EZ-3:`)
Directly test whether scaling TB capacity (5M → 10M, and optionally 15M) improves score/survival in high-mobility 30 Hz NB play, and quantify how close the distilled NN alone gets to the full TB+NN hybrid.

- [x] **Step 3.1 — Grow/build 10M-class strict-popularity state set (`--priority-mode=visits`) + `--out-tb2=1` solve (executed in EZ-6 Step 6.4):**
  - Generated 8,772,552 pure visits ≥ 2 strict-popularity boards (`pl975_pop10m.states.bin`, `--priority-mode=visits --sibling-min-visits=0`, 650k + 750k games, `< 49M` raw uniques/pass, `sibFill = 0`, `H ≥ 10`: 41.1%, `H ≥ 12`: 18.6%, `H ≥ 14`: 6.0%, in-K16: 99.33%).
  - Solved at 8.77M with `γ = 0.975 [line]`, `--out-tb2=1 --max-tb2-refreshes=2 --boundary-margin=0.15 --policy-cache=disk` using the audit-passing `pl975_tb2_g1_mixed_5m.nn.bin` boundary (42.2m, ~2.5 GB RAM): `E[V(0)] = 9.12948`, `maxV = 9.3349` (`H = 11, holes = 0`), Soft-MC `z = 0.18` PASS, `steps = 314.4`, `tb2 = 10.83/g`.
- [x] **Step 3.2 — Controlled 5M vs. 8.77M paired readout (`seed = 30,000,000` validation & untouched `seed = 700,000` held-out):**
  - On validation (`seed = 30M`, 200g, `m = 0.15`): 5M `g1` 3-ply `allOut` **1,376,543** (87.6% TRT, 92.20% hit, 2.02% `allOut`) → 8.77M `g1` 3-ply `allOut` **1,403,889** (**+27.3k**, 89.6% TRT, 94.84% hit, **1.01% `allOut`** — 98.99% ply-1+2 TB coverage!).
  - Confirmed on untouched held-out `seed = 700,000` (500g paired): 8.77M `g1` 3-ply `allOut` beat 5M `g1` 3-ply `allOut` by **+22,274.2 ± 3,067.2 (`z = +7.26`, W/L = 348/152)** (`1,398,439` vs. `1,376,164`).
- [ ] **Step 3.3 — Optional 15M scaling probe (gated):**
  - 5M → 8.77M delivered a strong +22.3k held-out lift (94.45% hit / 1.26% `allOut`, 99.8–100.0% goal, 89.5% TRT), already beating C++ `precompute 49×2` by +60.9k; 15M strict-popularity scaling (and/or re-labeling the 52k fringe pool from the 8.77M walker to close the residual `B_dm` −0.65 underestimation) remains an optional high-ROI follow-up.
- [x] **Phase EZ-3 Decision Gate for Phase EZ-4:** Phase EZ-4 was already completed early at 5M, then superseded/complemented by grounded PPI + Mixed Clean Distillation in Phase EZ-6.

---

### Phase EZ-4 (Conditional): Tier-B `SRTBV003` Out-of-TB Dig Curriculum (`EZ-4:`)
*Execute only if triggered by the Phase EZ-3 gate.*

- [x] **Step 4.1 — Wire `SRTBV003` + `InputSpeed` into U2 teacher tooling:**
  - `out_of_tb_teacher_20row.hpp` & `dig_benchmark_dataset_20row.hpp`: carved `inputSpeed` (byte 60) from `OutOfTbTeacherHeaderV2::reserved0`, added disjoint `DIG_V3_MOVE_FLAG_INPUT_30HZ` bit for 0-frame `SRDIG002`, and implemented exact 0-frame `SRTBV003` 1-step / depth-consistent 2-step beam pure-Bellman labeler (`labelDecisionV3Bellman20`), crisis classifier (`classifyOutOfTbCrisisTierV3_20`), and 1T == MT relabeler (`relabelOutOfTbTeacherV3_20`).
  - `harvest_out_of_tb_teacher_20row.cpp`, `dig_benchmark_20row.cpp`, `train_nn_20row.cpp`, `nnue_20row.hpp`, `rt_nn_boundary_20row.hpp`: lifted `SRTBV003` rejection, added 0-frame 10 Hz / 30 Hz harvesting, relabeling, dig suite harvesting/eval, and `--out-of-tb-teacher` / `--out-of-tb-val-teacher` mixing with strict `inputSpeed` validation (including `--prefix-nn` 10 Hz guard).
  - Verified with full 58-test `das_tb_test` suite (including brute-force 2-ply/3-ply parity, mixed-margin flip, 5-outcome tier classification, 10 Hz vs. 30 Hz divergence, and 1T == 4T live 30 Hz CLI smoke), `cpp_test_unit`, `precompute_static_lint`, `-Wall -Wextra -Werror` + `-DNDEBUG` across all 12 `das_tablebase` binaries, and **3-reviewer sign-off** (Readability, Perf & Scale, plus fresh post-fix Logic sign-off with zero HIGH/MEDIUM/LOW findings).
- [x] **Step 4.2 — Run full Universal Out-of-TB Curriculum (U2, Steps 0–8) at 5M (`pl975_5m` & `pl990_5m`):**
  - Executed all 8 steps end-to-end (`--weight-decay=1.5e-4`, 500-state held-out 30 Hz Dig Suite + R1 12k cold 40 ep `frac=0.30` → R2 12k warm 25 ep `frac=0.30` → R3 16k warm 25 ep `frac=0.25` → Calibration Polish 35 ep `frac=0.10` → Step 8a Soft-MPI re-solve → Step 8b fresh `T4` 16k + 20 ep matched polish → 200g `full19` `seed = 30,000,000` validation) on both regimes:
  - **`pl975_5m` (`γ = 0.975`, 73.4m total — BREAKTHROUGH):**
    - 500-state Dig Suite (`V ≥ 2.0`, 2,000 ep): base **64.90% rec / 33.50% TopOut** → `NN_1` 91.20% → `NN_2` 97.05% → `NN_3` 98.00% → `NN_pol` 98.05% (`M = 0.47`) → **Final Hybrid 98.90% rec / 0.65% TopOut (51× fewer crisis deaths!)**, **NN-only 98.95% rec / 0.65% TopOut**.
    - Step 8a Re-Solve (`pl975_5m_u2_r4.tb.bin`): converged in 11.0m, `E[V(0)] = 7.2057` (+0.213 over `6.993`), `maxV = 7.780` (`H = 12, holes = 0`), Soft-MC `z = 0.08`, `steps = 176.1`.
    - `NN_final` (`pl975_5m_u2_final.nn.bin`): `valMAE = 0.1036`, `Messy p95 = +0.3651`, `p99 = +1.0677`, clean monotonic OOD (`empty=7.21 > H12=5.62 > H14=4.43 > H16=2.20 > H18=-0.10`, `3h12=+1.70`, `spire=+0.32`), healthy weights (`W1 rms=0.047, max=1.79`).
    - **200g `full19` (`seed = 30,000,000`):** 2-ply TB+NN (`m = 0.15`) **1,254,777 ± 3,534** (**100.0% goal [200/200]**, **100.0% maxout**, **78.2% TRT**, 95.82% TB hit, +93.7k vs pre-dig `r3`); 3-ply `allOut` **1,250,193** (99.5% goal, 78.3% TRT, 95.92% hit); **Standalone 402 KB NN-only 2-ply** **1,223,940 ± 4,666** (**99.5% goal [199/200]**, **76.1% TRT**, **+118.1k** vs pre-dig `r3`!).
  - **`pl990_5m` (`γ = 0.990`, 75.6m total — scientifically retired):**
    - 500-state Dig Suite (`V ≥ 4.0`): base **69.45% rec / 30.45% TopOut** → **Final Hybrid 93.30% rec / 4.95% TopOut**, **NN-only 93.45% rec**.
    - Step 8a Re-Solve (`pl990_5m_u2_r4.tb.bin`, `M = 1.05`): converged in 11.7m, `E[V(0)] = 15.3874` (+0.923 over `14.464`), `maxV = 16.214` (`H = 13, holes = 0`), Soft-MC `z = 2.31`, `steps = 253.8`.
    - `NN_final`: `valMAE = 0.1741`, `Messy p95 = +0.8111`, `p99 = +2.4216`, clean monotonic OOD (`empty=15.39 > H12=10.97 > H14=7.31 > H16=2.40 > H18=0.09`, `3h12=+1.08`, `spire=+0.50`).
    - **200g `full19` (`seed = 30,000,000`):** 2-ply **1,182,173 ± 6,367** (99.5% goal, 73.0% TRT, +63.7k vs `r3`); 3-ply `allOut` **1,185,584** (99.5% goal, 73.0% TRT, +51.2k); NN-only **1,133,634** (97.5% goal, 69.8% TRT, +75.0k).
  - **Decision:** `γ = 0.975` dominates `γ = 0.990` on every metric (+72.6k 2-ply, +90.3k NN-only, +5.2 pp TRT, 100.0% vs 99.5% goal, 98.9% vs 93.3% dig recovery). **Retire `γ = 0.990`.**
- [x] **Step 4.3 — State-set refresh + lower-γ (`0.960`) bracket at 5M (101.7m actual vs 99.4m est, +2.3% Merit):**
  - **Stage 1 (`pl975_ref_5m.states.bin`, 17.2m):** Refreshed 5M states from `pl975_5m_u2_r4` + `pl975_5m_u2_final` via `--merge-mode=compete --sibling-min-visits=0` (450k games / 97.2M moves, `in-K16 = 99.07%`, evicted **1,658,182 stale Round-0 boards [33.2%]**, `sibFill = 0`, `H ≥ 10`: 25.5% → 28.6%, `H ≥ 12`: 8.1% → 9.7%).
  - **Stage 2 — Refreshed `γ = 0.975` (`pl975_ref_r5_5m`, 25.5m — 600/600 survival!):**
    - Soft MPI (`M = 0.37`): `E[V(0)] = 7.4836` (+0.278 over `7.206`), `maxV = 8.013` (`H = 12, holes = 0`), Soft-MC `z = 0.67`, `steps = 195.9` (+11.2%).
    - Fresh `T5` (16k, 7.4m) + 20-ep polish (`NN975_R5`): `valMAE = 0.0973` (first sub-0.10!), `RMSE = 0.1867`, `Messy p95 = +0.3314` (`M_next = 0.34`), `DigVal MAE = 0.2563`, `clean_H18 = -0.14`, `W1 rms = 0.046`.
    - **500-State Dig Suite (2,000 ep):** Hybrid **99.65% rec / 0.10% TopOut** (2 deaths in 2,000!), NN-only **99.65% rec / 0.10% TopOut**!
    - **200g `full19` (`seed = 30,000,000`):** 3-ply `allOut` **1,272,577 ± 3,413** (**100.0% goal**, **79.7% TRT**, max **1,402,840**, 96.38% hit); 2-ply **1,271,477 ± 3,499** (**100.0% goal**, **79.6% TRT**, 96.34% hit); **Standalone 402 KB NN-only** **1,243,157 ± 3,581** (**100.0% goal [200/200!]**, **77.5% TRT**).
  - **Stage 3 — Clean U1 `γ = 0.960` climb on refreshed 5M (`pl960_r0..r2_5m`, 59.0m — pre-dig already ~1.263M!):**
    - `r0` (Hard `V_out=0`, `wd=5e-4`): `E = 4.149`, `steps = 293.6`, `valMAE = 0.1469`, `M_r1 = 0.58`, `rawOodClean = 1`.
    - `r1` (Soft `M = 0.58`): `E = 4.538` (+0.389), `z = 0.20`, `steps = 227.7`, `valMAE = 0.0947`, `M_r2 = 0.35`, 200g 3-ply = 1,193,169 (92.5% goal, 77.6% TRT).
    - `r2` (Soft `M = 0.35`, **pre-dig!**): `E = 4.763` (+0.225), `z = 1.21`, `steps = 184.5`, **`valMAE = 0.0864`, `RMSE = 0.1678`, `Messy p95 = +0.2419`, `M_r3 = 0.26`**, `rawOodClean = 1`.
    - **200g `full19` (`pl960_r2`, pre-dig!):** 3-ply `allOut` **1,262,761 ± 6,876** (**99.5% goal [199/200]**, **79.3% TRT**, p90 **1,334,228**); 2-ply 1,222,310 (93.5% goal, 79.2% TRT, p90 **1,337,326**); NN-only 1,199,204 (95.0% goal, 77.3% TRT — +93.4k vs pre-dig `pl975_r3` NN-only!).
- [x] **Step 4.4 — Exact ply-2 `--out-tb2=1` inside `solve_20row`, isolated 5M A/B, `r6` NN re-distill, solver usability & 4.7× bit-exact speedup (`ec3afaf`, `3e5f480`, `ab9e9cb`):**
  - **Theoretical diagnosis:** Confirmed that the TRT gap vs. C++ `precompute 49×2` (79.7% vs. 88.6%) at `γ = 0.975` was NOT death fear, but the high-stack 1-move **boundary-exit tax** (`M / SingleBurnCost ≈ rel_p95 / (1 − γ)`): any high-stack move stepping briefly out of the 5M TB paid `−0.34` even when ply 2 returned cleanly to TB.
  - **Exact ply-2 `--out-tb2=1` (`ec3afaf`):** Packed `(childId2, lc1, lc2)` into unused `[0x50000000, 0x7FFFFFFF]` of existing 32-bit policy words (0 extra bytes in `PolicyActionStore20`, up to 32,212,254 boards), exact cached-TB2 MPI loop + `SoftMcTb2Cache20` inside `evaluateSoftBoundaryMC20`. Verified with 701/701 TB2 assertions, 59/59 `das_tb_test`, 85/85 `cpp_test_unit`, 0 `precompute_static_lint`, and **3-reviewer sign-off** (Logic, Perf & Scale, Readability: 0 HIGH, all MEDIUM/LOW fixed).
  - **Isolated 5M `--out-tb2=1` A/B (`pl975_tb2_r6_5m.tb.bin`, same 5M boards + frozen `r5` NN at `M = 0.34`):**
    - Converged cleanly to `residual = 1.423e-6` (`tb2Refreshes = 5`, 137.5m pre-optimization; Refresh #2 already captured 99.99% of value): **`E[V(0)]` jumped `7.48363 → 8.25800` (+0.774 Teq in ONE solve!)**, `maxV = 8.6273` on 0-hole clean stack `[11,10,10,10,10,10,9,9,9,0]`, Soft-MC `z = 1.24` PASS (`steps = 471.3`, `tb2 = 18.28/g`).
    - 200g `full19` (`seed = 30,000,000`, old `r5` NN): 2-ply jumped **+48,941** (`1,271,477 → 1,320,418 ± 3,575`, **83.4% TRT [+3.7 pp]**, **200/200 survival**, `allOut = 0.48%`); 3-ply `allOut` **1,319,596** (200/200 survival).
  - **Matched `r6` NN Re-Distill (`pl975_tb2_r6_5m.nn.bin`, 14.7m actual vs. 14.9m est, −1.3% Merit):**
    - Fresh 16k `T6` teacher (`T1_mean` jumped `6.602 → 7.645`) + 25-ep U2 calibration polish (`outOfTbFrac = 0.10`, `lr = 5e-4 → 3e-5`, `wd = 1.5e-4`): **`valMAE` plummeted 28% (`0.0973 → 0.0701`)**, `valRMSE` `0.1867 → 0.1368`, **`Messy p95` nearly halved (`+0.3314 → +0.1795`, `M_next = 0.21`)** — proving that smoothing 1-move boundary cliffs inside the TB removes irreducible label noise for the NN! Clean monotonic OOD (`8.26 > 6.99 > 5.76 > 2.84 > -0.22`).
    - **200g `full19` (`seed = 30,000,000`, 600/600 survival!):** 2-ply Hybrid **1,325,307 ± 3,464** (**83.7% TRT**, med 1,325.5k, p90 1,384.2k, max **1,438,480**, 3,171 mv/s); 3-ply `allOut` **1,324,106 ± 3,531** (83.6% TRT); **Standalone 402 KB NN-only** **1,289,067 ± 3,731** (**200/200 survival**, **80.9% TRT**, max **1,430,680** — beating prior 5M TB+NN hybrid by +16.5k!). Dig Suite (500×4): **99.55% rec / 0.25% TopOut** (`RecVal 7.114`).
  - **Solver Usability & Checkpointing (`3e5f480`):** Added `--tb2-tol=F`, `--max-tb2-refreshes=N`, automatic atomic plateau checkpointing + `--checkpoint-every=N`, graceful `SIGINT`/`SIGTERM` save-and-exit (exit 130, zero double-write, interruptible across 1T/MT improvement sweeps, inner loops, and residual scans), and 10% `[tb2-refresh]` ETA prints. Verified with 1,030/1,030 TB2 assertions, 59/59 `das_tb_test` (11.82M assertions), 85/85 `cpp_test_unit`, 0 `precompute_static_lint`, and **3-reviewer + fresh verification sign-off** (fixed Logic HIGH skipping inner sweeps when `--tb2-tol` converges + all MEDIUM/LOW).
  - **4.73× Bit-Exact Solver Speedup (`ab9e9cb`):** Profiled 1% slice of 5M (`99.72%` ply-2 miss rate; `FlatBoardIndex` 42%, `applyPlacement20 + encodeBoardKey` 49%; 97.9% `lc == 0`), implemented opt-in L1-prefetched `(surface, numHoles)` blocked Bloom filter in `FlatBoardIndex` (8 MB at 5M, 16 MB at 10M) + `inline constexpr` 16-byte `PIECE_COL_SPANS_20` `lc == 0` fast path unified via `forEachBloomFilteredPlacement20` for both `evalOutTb2ForBoard20` and ply-1 `fastSkipLc0Out` sweeps. Verified **100% bit-exact** (`80,938` Bloom+TB2 assertions, 85/85 `cpp_test_unit`, 0 `precompute_static_lint`, **3-reviewer + fresh verification sign-off: 0 HIGH, 0 MEDIUM**): 5M `[tb2]` refresh dropped **23.5m → 4.98m (4.73×)** and 5M ply-1 outers dropped **15.26s → 3.95s (3.86×)**.
- [ ] **Step 4.5 (Optional, after EZ-3 10M):** Evaluate whether `γ = 0.960` with `--out-tb2=1` is still needed once 10M strict-popularity `γ = 0.975` `--out-tb2=1` (`M = 0.21`) completes.

---

### Phase EZ-5: Held-Out Verification & Retrospective (`EZ-5:`)
- [x] **Untouched held-out benchmark (seed 700,000, never tuned on — 5M pilot milestone):**
  - `pl990_r2_5m` 3-ply `allOut` (`m=0.25`, 1,000g): **1,134,833 ± 2,069** (med 1,139,580, **99.6% goal [996/1,000]**, **98.8% maxout**, 69.2% TRT, **96.67% TB hit**, 0.56% `allOut`, 0.281 ms/mv — 21× faster than `precompute`).
  - `pl990_r2_5m` 2-ply (`m=0.25`, 1,000g): 1,113,361 ± 4,585 (96.3% goal, 96.46% hit).
  - `pl990_r2_5m` Standalone 404 KB NN 2-ply (1,000g): **1,079,735 ± 4,026** (**96.8% goal**, 99.9% surv 220→230, 66.2% TRT).
  - `pl990_r2_5m` Uncapped L19 survival (`--mode=l19 --max-lines=uncapped --max-pieces=10000`, 50g): **13,476,784 ± 816,928** (med **17,430,200**, **3,030.3 lines / 7,596.7 pieces**, 100% maxout, 96.40% hit).
  - `pl975_r1_5m` (`m=0.15`, 500g): 3-ply `allOut` = 1,111,725 ± 11,156 (med **1,184,410**, **73.0% TRT**, 89.0% goal); 2-ply = 1,076,926; NN-only 2-ply = 1,042,539.
  - Baselines (`seed = 700,000`): `eval2ply safe` (2,000g) = 1,091,356 ± 6,053 (85.5% goal, 72.4% TRT); `eval2ply hyper` (2,000g) = 683,944 ± 7,603 (53.2% goal); `precompute 49×2 b=20 hyper` (100g) = **1,337,530 ± 22,202** (med 1,401,660, 88.6% TRT, 91.0% goal, 5.958 ms/mv).
- [x] **Write human-facing retrospective (`docs/plans/completed_2026-12-13_tetris_20row_30hz_retrospective.md`):**
  - Written with glossaries per major section, full validation + held-out tables, 30 Hz discoveries (weight decay, TRT boundary drag, `3hole_H12` OOD), and direct 10 Hz DAS / NNB contrast.
- [x] **Update living project docs:** Updated [docs/project_overview.md](../project_overview.md), [docs/time_estimation.md](../time_estimation.md), and [docs/mistakes_and_learnings.md](../mistakes_and_learnings.md). *(Re-run EZ-5 held-out table after full TRT convergence + Phase EZ-3 10M scaling.)*

---

### Phase EZ-6: Grounded 30 Hz NB PPI Boundary Calibration & 10M Strict-Popularity Scale-Up (`EZ-6:`)
Motivated by the Dec 14 v2 Frontier Alignment Audit on `pl975_tb2_r6` (`A` anchor depression −0.645 Teq [8.258 vs. 8.903 exact unbootstrapped], `B_tb2` bias −1.749, **`B_dm` bias −3.145 [4.858 vs. 8.002 Hybrid / 7.853 NN-only]**, `C` bias −2.387), execute a grounded NB PPI pass (`universal_tb_training_strategy.md` §3 Revision 4) before scaling to 10M strict-popularity states.

- [x] **Step 6.1 — Build NB PPI & Audit Tooling (`nb_ppi_common.hpp`, `nb_playout_labeler.cpp`, `nb_label_trainer.cpp`, `nb_frontier_audit.cpp`, commit `6783295`):**
  - Built Bloom-accelerated (`index_.findFiltered`) TB2-exact Hybrid walker `W2`, 5-stratum per-piece `(board, curPiece)` labeler (`A / B_tb2 / B_dm / C / 4-band D_danger`, strict `dig500` exclusion, disjoint-seed C val, scale-consistent imitation rank groups, `SIGINT`/`SIGTERM` exit 130 partial save, tab-delimited `%.17g` provenance), dual-mode trainer (PPI Imitation-Rank & Mixed Clean Distillation with 7-head `--fringe-nn` plain reads), and Stratified Frontier Alignment Audit (unbootstrapped 200L EMPTY, Hybrid + TB-independent NN-only oracles, canonical right-well `0x3FEU` OOD probes, positive sign-flip guards).
  - Verified with `-Wall -Wextra -Werror`, `-DNDEBUG -fsyntax-only`, 85/85 `cpp_test_unit`, 0 `precompute_static_lint`, 1% timing slice (`7.36 ms/ep`), and **3-reviewer + fresh post-fix verification sign-off (0 HIGH, 0 MEDIUM)**.
- [x] **Step 6.2 — High-Precision 5M Grounded PPI Labeling + Low/Tall Supplement + Boundary Training (`pl975_ppi_g1b_5m.nn.bin`):**
  - Generated 56,000 train `(b, c)` pairs (`8k A, 8k B_tb2, 20k B_dm, 12k C, 8k D [2k/band]`, `M = 6/10`, 100L, 46.7m actual vs. 47.0m est = −0.7% Merit) + 800×7 val (`M = 12`) + 40k scale-consistent rank groups, then added a 6,028-row low-clean (`H = 0..6` + EMPTY) and diverse tall-slab/well (`H = 13..19`, canonical OOD probes strictly excluded) supplement (`train_62k.tsv`, 10.9m) after the initial 56k net caught `clean_H18 = +1.88` on rollout-only `D_danger`.
  - Trained `pl975_ppi_g1b_5m.nn.bin` (33.2s, 40 ep, `lr = 4e-4 → 3e-5`, `wd = 2.5e-4`, `δ = 1.0`). Full Frontier Alignment Audit (`plays-hybrid = 24`, `plays-nnonly = 12`, 12.1m): **`AUDIT_PASS = 1`** across every gate — `OOD_MONOTONIC = 1` (`8.904 > 8.651 > 7.701 > 0.438 > 0.003 ≤ 0.50`, `spire = −0.193`), `B_dm` Hybrid bias collapsed **25×** (`−3.145 → −0.1263`, `MAE = 0.2396`, `p95 = +0.2928`), `B_dm` NN-only `Bias = −0.0467, p95 = +0.4926`, `NO_SIGN_FLIP = 1`, `CEILING_OK = 1`, `RECOMMENDED_SOLVER_MARGIN = 0.50`.
- [x] **Step 6.3 — Grounded 5M `--out-tb2=1` Solve + Mixed Clean Distill (`pl975_tb2_g1_5m`, 36.7m vs. 34.5m est = +6.2% Merit):**
  - Solved exact same 5M `pl975_ref_5m.states.bin` (`--out-tb2=1 --max-tb2-refreshes=2 --policy-cache=ram`, `m = 0.50`, 21.9m): **`E[V(0)] = 8.83499`** (**+0.577 Teq** over `r6`'s `8.25800`), `maxV = 9.0895` (`H = 11, holes = 0`), Soft-MC `z = 1.36` PASS, `steps = 210.0`.
  - Cold 45-ep Mixed Clean Distill (`1.0M` TB + `52k` 7-head plain reads from `ppi_g1b`, `fringe-frac = 0.15`, 8.6m) → `pl975_tb2_g1_mixed_5m.nn.bin`: **`valMAE = 0.0413`** (**−41% vs. `r6`'s `0.0701`**), **`valRMSE = 0.0648` (−53%)**, `top1 = 79.88%`, `regret = 0.0103`, clean OOD (`8.83 > 8.34 > 7.56 > 0.39 > 0.09`), Dig Suite `RecVal = 7.765` (96.80% rec, 0.35% TopOut). Full Frontier Audit (8.8m): **`AUDIT_PASS = 1`**, NN-only EMPTY `9.1004 ± 0.0514` (100/100), `B_dm` Hybrid `p95 = −0.0422`, NN-only `p95 = +0.1263` → **`RECOMMENDED_SOLVER_MARGIN = 0.15`**.
  - 200g `full19` (`seed = 30M`, `m = 0.15`): 3-ply `allOut` **1,376,543 ± 3,458** (+52.4k vs. `r6`, 87.6% TRT, 200/200); 2-ply **1,365,807** (87.5% TRT, 99.0%); Standalone 402 KB NN-only **1,354,106** (+65.0k vs. `r6`, 85.9% TRT, 200/200).
- [x] **Step 6.4 — Follow-Up A: 8.77M Strict-Popularity Grounded `--out-tb2=1` Scale-Up (`pl975_tb2_g1_9m`, NEW > 1.40M RECORD):**
  - Generated 8,772,552 pure `visits ≥ 2` strict-popularity states (`pl975_pop10m.states.bin`, 60.6m across 2 passes, `sibFill = 0`, `H ≥ 10: 41.1%`, `H ≥ 12: 18.6%`, `H ≥ 14: 6.0%`).
  - Solved at 8.77M (`--out-tb2=1 --max-tb2-refreshes=2 --policy-cache=disk`, boundary = `pl975_tb2_g1_mixed_5m.nn.bin`, `m = 0.15`, 42.2m vs. 37.0m est = +14.1% Merit): **`E[V(0)] = 9.12948`** (**+0.295** over 5M, **+0.872** over `r6`, **+1.646** over `r5`), `maxV = 9.3349` (`H = 11, holes = 0`), Soft-MC **`z = 0.18` PASS**, `steps = 314.4`, `tb2 = 10.83/g`.
  - Cold 45-ep Mixed Clean Distill (9.0m, 1.0M TB + 52k 7-head reads from `mixed_5m`) → `pl975_tb2_g1_mixed_9m.nn.bin`: **`valMAE = 0.0435`**, `valRMSE = 0.0670`, `top1 = 79.00%`, `regret = 0.0102`, clean OOD (`9.113 > 8.862 > 7.648 > 0.398 > 0.026`), Dig Suite **`RecVal = 8.077` Hybrid / `8.084` NN-only (98.60% rec, 0.10% TopOut [2/2,000])**. Post-solve Frontier Audit: `infEst = 9.3536`, `AnchorDepr = +0.224` (nearly 3× below `r6`'s `+0.645`), `Fid = −0.0006`, `OOD_MONOTONIC = 1`, `NO_SIGN_FLIP = 1`.
  - Validation margin sweep (`seed = 30M`, 200g `full19`, `m ∈ {0.05, 0.10, 0.15, 0.25}`): flat peak across `[0.05, 0.15]`; locked **`m = 0.15`** (3-ply `allOut` **1,403,889 ± 3,335**, 200/200 goal, **89.6% TRT**, med 1,410.3k, `hit = 94.84%`, `allOut = 1.01%`, 0.441 ms/mv; 2-ply 1,394,516 [99.5%]; NN-only 1,362,944 [99.5%, 87.0% TRT]).
- [x] **Step 6.5 — Follow-Up B: Official Untouched Held-Out `seed = 700,000` Shootout (23.1m vs. 23.8m est = −2.9% Merit) & Doc Closeout:**
  - **500g paired `full19` (`seed = 700,000`, locked `m = 0.15`):**
    - **`pl975_tb2_g1_9m` 3-ply `allOut`:** **1,398,439 ± 3,099** (med **1,404,840**, p90 **1,459,906**, max **1,519,300**, **89.5% TRT**, **99.8% goal [499/500]**, 94.45% hit, 1.26% `allOut`, **0.445 ms/mv**) — beats C++ `precompute 49×2` (1,337.5k, 88.6% TRT, 91.0% goal, 5.958 ms/mv) by **+60.9k**, **+8.8 pp survival**, **+0.9 pp TRT**, and **13.4× faster**!
    - **`pl975_tb2_g1_9m` 2-ply Hybrid:** **1,397,201 ± 2,499** (med **1,402,550**, max **1,519,300**, **89.2% TRT**, **100.0% goal [500/500]**, **0.282 ms/mv** — **21.1× faster** than `precompute`).
    - **`pl975_tb2_g1_mixed_9m` Standalone 402 KB NN-only 2-ply:** **1,365,113 ± 4,546** (med **1,377,400**, max **1,498,720**, **87.3% TRT**, **99.2% goal [496/500]**, 0.343 ms/mv) — beats `precompute 49×2` (+27.6k) and pre-PPI 5M TB+NN (+44.0k, `z = +10.11`) with zero TB!
    - **Paired 500g decomposition:** Pre-PPI 5M `r6` (`1,321,122`) → Grounded 5M `g1` (`1,376,164`, **+55,042 ± 2,279, `z = +24.15`, W/L = 433/67**, 500/500) → Grounded 8.77M `g1` (`1,398,439`, **+22,274 ± 3,067, `z = +7.26`, W/L = 348/152**; total **+77,317 ± 3,029, `z = +25.52`, W/L = 481/19**).
  - **50g Uncapped L19 survival (`seed = 700,000`, `--max-pieces=20000`):** 8.77M 3-ply `allOut` **40,893,176 ± 1,412,006** (med **43,622,600**, max **44,122,800**, **7,490.8 lines / 18,743.5 pieces**, **89.1% TRT**); Standalone 402 KB NN-only **40,985,584 ± 911,376** (med **42,604,200**, **7,685.8 lines / 19,231.6 pieces**, **100% maxout [50/50]**, **86.7% TRT**).
  - Updated `docs/time_estimation.md`, `docs/plans/completed_2026-12-13_tetris_20row_30hz_retrospective.md`, `docs/project_overview.md`, `docs/universal_tb_training_strategy.md`, and `docs/mistakes_and_learnings.md`.
- [x] **Step 6.6 — 8.77M Fringe Re-Ground (`g2`), Stratified Audit Fix & 2-Tier Clean/Messy Solver Margin (`0bf9d73`):**
  - Re-labeled 62k boards under the 8.77M `g1` walker (`ppi_g2_9m/train_62k.tsv`, realized returns +0.47 to +1.04 Teq across strata). Diagnosed unstratified `M = 10` audit noise inflating `BDM_P95_NNONLY` to +0.916, upgraded `nb_frontier_audit.cpp` to exact 7-piece $\pi_{\text{NES}}$-stratified sampling (`4×7 = 28` plays/board, `B_dm`-focused Part 3), cutting `pl975_ppi_g2_9m.nn.bin`'s `BDM_P95_NNONLY` nearly in half (+0.916 → +0.486, `AUDIT_PASS = 1`, `m = 0.50`).
  - Controlled ablations on `B_dm` scatter: (a) one-shot asymmetric LCB (`--overest-weight=3.5`) gave no effective-floor win (7.52 vs. 7.82 audit floor), (b) raising training `M` from 6 → 24 on 12k `B_dm` + 4k `C` (384k eps, 52.1m) confirmed `~0.15` MAE / `+0.40–0.50` `p95pos` is the true single-net approximation floor on holed `B_dm` boards, whereas (c) stratifying `B_dm` by holes revealed **clean 0-hole `H ≤ 12` `B_dm` exits have `MAE = 0.046, p95 = +0.148`** vs. `p95 = +0.32–0.49` on holed exits!
  - Added configurable `--boundary-margin-clean=F` + `--boundary-margin-clean-max-h=N` (default 12, `[0, 20]`) to `NnSoftBoundaryEval20` / `solve_20row.cpp` (verified with 135 unit assertions, 85/85 `cpp_test_unit`, 0 `precompute_static_lint`, 3-reviewer sign-off, commit `0bf9d73`).
  - Solved 8.77M `pl975_tb2_g2_9m.tb.bin` (`--boundary-margin=0.50 --boundary-margin-clean=0.20 --boundary-margin-clean-max-h=12`, 41.9m): **`E[V(0)] = 9.29912`** (+0.170 vs. `g1`), `maxV = 9.4606` (0-hole `H = 10`), Soft-MC `z = 0.87` (`steps = 141.2`). Cold 45-ep Mixed Clean Distill (`pl975_tb2_g2_mixed_9m.nn.bin`, 9.3m) hit **all-time record `valMAE = 0.0320` (`valRMSE = 0.0527`, `top1 = 79.58%`, `regret = 0.0080`)**, eliminating anchor depression (**`AnchorDepr = −0.013`**) and cutting `B_dm` bias 10× (−0.649 → **−0.065**, `C_crisis = −0.011`, `AUDIT_PASS = 1`).
  - Validation margin sweep (`seed = 30M`, 200g, `m ∈ {0.05..0.30}`): 1,200/1,200 zero deaths across all 6 3-ply runs, peaking at **`m = 0.05`** (**1,422,826 ± 3,037**, med 1,427.3k, **91.0% TRT**, 200/200).
  - **Held-out `seed = 700,000` 500g paired confirmation (locked `m = 0.05` 3-ply / `m = 0.15` 2-ply):**
    - **`pl975_tb2_g2_9m` 3-ply `allOut` (`m = 0.05`):** **1,420,612 ± 2,171** (med **1,427,470**, p90 **1,477,400**, max **1,522,000**, **90.9% TRT**, **100.0% goal [500/500]**, 0.725 ms/mv) — **+22,173 ± 2,909 vs. `g1_9m` (`z = +7.62`, W/L = 345/155)**, **+99,490 ± 2,189 vs. pre-PPI `r6` (`z = +45.44`, W/L = 490/10)**, and **+83.1k / +9.0 pp survival / +2.3 pp TRT / 8.2× faster** vs. C++ `precompute 49×2`!
    - **`pl975_tb2_g2_mixed_9m` Standalone 402 KB NN-only (2-ply):** **1,383,542 ± 5,278** (med **1,399,770**, max **1,522,040**, **89.0% TRT**, 98.6% goal, 0.360 ms/mv) — **+18,429 ± 6,167 vs. `g1` NN-only (`z = +2.99`)**, beating `precompute 49×2` on score (+46.0k), survival (+7.6 pp), TRT (+0.4 pp), and speed (16.6×) with zero tablebase!
    - **`pl975_tb2_g2_9m` 2-ply Hybrid (`m = 0.15`):** **1,400,200 ± 5,409** (med **1,417,870**, 90.2% TRT, 99.0% goal, 0.302 ms/mv).
- [x] **Step 6.7 — Multi-γ Unbootstrapped Relabeling Tooling (`0b95a01`) & Apples-to-Apples `γ = 0.950` 8.77M Bracket (`pl950_tb2_g1_9m`):**
  - Added single-pass multi-γ unbootstrapped relabeling (`--relabel-train`, `--relabel-val`, `--eval-gammas`, `--out-dir` in `nb_playout_labeler.cpp` / `runNbPlayoutEpisodeMultiGamma` in `nb_ppi_common.hpp`) and cross-γ stratified auditing (`--eval-gamma`, `--walker-nn`, clean `B_dm` split in `nb_frontier_audit.cpp`), verified with 30 unit assertions, 85/85 `cpp_test_unit`, 0 `precompute_static_lint`, and 3-reviewer sign-off (`0b95a01`).
  - Relabeled the exact curated 62,028-row + 800×7 `g2` pool across 4 gammas simultaneously (`0.9625, 0.950, 0.925, 0.900`, 110L strictly unbootstrapped, `tbBoot = 0.0%`, `pieceCappedEps = 0`, saved in `ppi_gamma_sweep/`).
  - Trained cold `pl950_ppi_g1_9m.nn.bin` (with 40k shift-invariant imitation rank groups — without `--rank`, standalone 2-ply NN-only survival dropped to 64/100; adding `--rank` immediately restored 98/100 EMPTY survival and passed every gate: `AUDIT_PASS = 1`, `OOD_MONOTONIC = 1`, `B_dm` Hybrid `Bias = +0.003, p95 = +0.374`, clean `p95 = +0.156`, NN-only `Bias = +0.069, p95 = +0.496`).
  - Solved 8.77M `pl950_tb2_g1_9m.tb.bin` cold (`--boundary-margin=0.50 --boundary-margin-clean=0.20 --boundary-margin-clean-max-h=12`, `--out-tb2=1 --max-tb2-refreshes=2 --policy-cache=disk`, 44.2m): `E[V(0)] = 4.873755` (matching audit oracle 4.8744 to 0.0006), `maxV = 5.0241` (`H = 10, holes = 0`), Soft-MC `z = 1.36`, `steps = 151.1`. Cold 45-ep Mixed Clean Distill (`pl950_tb2_g1_mixed_9m.nn.bin`, 9.0m) hit **`valMAE = 0.0316`** (`top1 = 78.82%`, `regret = 0.0082`, `AUDIT_PASS = 1`, `AnchorDepr = +0.043`).
  - Validation sweep (`seed = 30M`, 200g, `m ∈ {0.02, 0.05, 0.10, 0.15}`) locked `m = 0.10` for 3-ply and 2-ply.
  - **Held-out `seed = 700,000` 500g paired confirmation vs. `g2` (`γ = 0.975`, 1,420.6k):**
    - **`pl950_tb2_g1_9m` 3-ply `allOut` (`m = 0.10`):** **1,409,577 ± 4,144** (med 1,425,710, p90 1,478,826, max 1,523,160, 90.5% TRT, 99.6% goal [498/500], 89.09% hit, 5.14% `allOut`, 1.105 ms/mv) — **paired −11,035 ± 4,006 (`z = −2.75`, W/L = 238/262)** vs. `g2` `0.975`.
    - **`pl950_tb2_g1_9m` 2-ply Hybrid (`m = 0.10`):** **1,366,134 ± 9,378** (med 1,416,710, 89.5% TRT, 95.2% goal) — **paired −34,066 ± 9,882 (`z = −3.45`, W/L = 244/256)**.
    - **`pl950_tb2_g1_mixed_9m` Standalone 402 KB NN-only (2-ply):** **1,325,608 ± 10,633** (med **1,400,920**, p90 **1,468,212** [+10.2k over `g2`!], 87.3% TRT, **93.2% goal [34 deaths vs. 7]**, W/L = 250/250) — **paired −57,934 ± 11,592 (`z = −5.00`)**, proving `γ = 0.950` (~20-burn death cost) is already past the risk/reward optimum (extra top-outs outweigh the slightly higher p90 ceiling; `γ = 0.975 g2` remains champion, and `0.9625` labels remain cached on disk if ever testing the fine midpoint).
- [x] **Step 6.8 — Fine Midpoint `γ = 0.9625` 8.77M Bracket (`pl9625_tb2_g1_9m`) — Monotonic Confirmation of `γ = 0.975`:**
  - Trained cold `pl9625_ppi_g1_9m.nn.bin` (with 40k shift-invariant imitation rank groups) on cached `ppi_gamma_sweep/{train,val}_g09625.tsv` (41.7s); stratified `M = 28` 140L cross-γ audit passed every gate (`AUDIT_PASS = 1`, `OOD_MONOTONIC = 1`, Hybrid `B_dm Bias = −0.045, p95 = +0.454`, EMPTY `6.4536`).
  - Solved 8.77M `pl9625_tb2_g1_9m.tb.bin` cold (`--boundary-margin=0.50 --boundary-margin-clean=0.20 --boundary-margin-clean-max-h=12`, 44.9m): `E[V(0)] = 6.33435`, `maxV = 6.4981` (`H = 10, holes = 0`), Soft-MC `z = 1.03`, `steps = 171.4`. Cold 45-ep Mixed Clean Distill (`pl9625_tb2_g1_mixed_9m.nn.bin`, 9.3m) hit `valMAE = 0.0340` (`top1 = 78.98%`, `AUDIT_PASS = 1`, `AnchorDepr = +0.059`).
  - Validation sweep (`seed = 30M`, 200g) achieved 800/800 zero deaths across all 4 3-ply margins, locking `m = 0.05` 3-ply (`1,418.9k`, med 1,428.2k, 90.7% TRT) and `m = 0.15` 2-ply (`1,395.6k`, 99.0% goal).
  - **Held-out `seed = 700,000` 500g paired confirmation (completes monotonic 3-point bracket `0.975 → 0.9625 → 0.950`):**
    - **3-ply `allOut` (`m = 0.05`):** **1,409,853 ± 4,873** (med 1,426,700, 90.9% TRT, **98.6% goal [7 deaths]**) — **paired −10,759 ± 4,532 (`z = −2.37`)** vs. `g2` `0.975` (`bothSurv n = 493: −1,594 ± 2,189`, tied on survivors; all loss from the 7 extra deaths).
    - **2-ply Hybrid (`m = 0.15`):** **1,379,981 ± 8,270** (med 1,421,310, 90.2% TRT, **95.6% goal [22 deaths]**) — **paired −20,219 ± 9,230 (`z = −2.19`)** vs. `g2` `0.975`.
    - **Standalone 402 KB NN-only (2-ply):** **1,360,952 ± 7,833** (med 1,398,700, 88.6% TRT, **96.0% goal [20 deaths]**) — **paired −22,590 ± 8,724 (`z = −2.59`)** vs. `g2` `0.975`, **+35,344 ± 12,587 (`z = +2.81`)** vs. `0.950`.
    - Monotonic decay across every arm (`NN-only: 1,383.5k [7d] → 1,361.0k [20d] → 1,325.6k [34d]`; `2-ply: 1,400.2k [5d] → 1,380.0k [22d] → 1,366.1k [24d]`; `3-ply: 1,420.6k [0d] → 1,409.9k [7d] → 1,409.6k [2d]`) with zero survivor TRT upside (`90.9% → 90.9% → 90.5%`) locks **`γ = 0.975` (`g2`)** as the stationary 30 Hz champion.
  - **Step 6.8b — Airtight Warm-Start + Native-Rank `γ = 0.9625 g2` Pass (`pl9625_tb2_g2_9m`):** Eliminated the cold-start PPI confound (warm-starting `pl9625_ppi_g2_9m.nn.bin` from 1M-decision `pl9625_tb2_g1_mixed_9m.nn.bin` + 40k genuine native `γ = 0.9625` rank groups instead of header-rewritten `0.975` ranks):
    - PPI audit tail error was nearly halved (`BDM_P95_NNONLY` +0.716 → **+0.367** [5.7% of E, matching `0.975 g2`'s 5.2%], clean `B_dm p95` +0.384 → **+0.188**, NN-only EMPTY 93/100 → **98/100**, `RECOMMENDED_SOLVER_MARGIN` 0.75 → **0.40**).
    - Warm-started 8.77M solve (`m = 0.40 / clean = 0.20`, 37.0m): `E[V(0)] = 6.33922`, `maxV = 6.5021` (0-hole H = 10), Soft-MC **z = 0.04**, `steps = 176.2`; cold 45-ep Mixed Clean Distill (`pl9625_tb2_g2_mixed_9m.nn.bin`, 9.0m) hit **`valMAE = 0.0326`**, `top1 = 79.32%`, `B_dm` audit bias **−0.0097**, `AUDIT_PASS = 1`.
    - **Held-out `seed = 700,000` (500g paired, validation-locked `m = 0.10` 3-ply / `m = 0.05` 2-ply):** 3-ply `allOut` **1,411,728 ± 4,741** (99.4% [3d], 90.7% TRT — **−8,884 ± 4,541 [`z = −1.96`], `bothSurv −2,255 ± 2,427`** vs. `0.975 g2`, +1,875 vs. `g1`); 2-ply Hybrid **1,355,665 ± 10,349** (93.0% [35d], 89.9% TRT — **−44,534 ± 11,403 [`z = −3.91`]** vs. `0.975 g2`); Standalone 402 KB NN-only **1,324,244 ± 11,307** (92.8% [36d], 88.2% TRT — **−59,298 ± 12,120 [`z = −4.89`]** vs. `0.975 g2`); 500-state Dig Suite **0.85% / 0.80% TopOut** (3.4× `0.975 g2`'s 0.25%). Removing `g1`'s off-γ `0.975` rank cushion + wider 0.50 margin exposed `γ = 0.9625`'s true shorter-horizon risk appetite (top-out costs only 6.34 vs. 9.30 Tetrises) — **100% airtight confirmation of `γ = 0.975 g2` as stationary 30 Hz champion**.

---

## 3. File Touch Map & Verification Matrix

| Scope | Files Touched | Required Checks |
|---|---|---|
| **Phase EZ-0** | `experimental/das_tablebase/phase0_spike.cpp` | `-Wall -Wextra -Werror`, verify `git diff --stat -- src/` empty |
| **Phase EZ-1** | `core_20row.hpp`, `tablebase_io_20row.hpp`, `nnue_20row.hpp`, `eval_adapter.hpp`, `solver_20row.hpp`, `solve_20row.cpp`, `state_gen_20row.hpp`, `generate_20row.cpp`, `train_nn_20row.cpp`, `das_engine_20row.hpp`, `tbnn_precompute_adapter.hpp`, `benchmark_20row.cpp`, `inspector_routes.hpp`, `inspector_server.cpp`, `das_tb_test.cpp` *(all under `experimental/das_tablebase/`)* | `npm run format_cpp` (revert drift), `-Wall -Wextra -Werror`, `-DNDEBUG -fsyntax-only`, `./build/das_tb_test` (incl. 30 Hz parity & cross-speed guards), `npm run cpp_test_unit`, `npm run precompute_static_lint`, `git diff --stat -- src/` empty, parallel 3-reviewer sign-off |
| **Phase EZ-4** *(conditional)* | `out_of_tb_teacher_20row.hpp`, `harvest_out_of_tb_teacher_20row.cpp`, `dig_benchmark_20row.cpp`, `train_nn_20row.cpp`, `das_tb_test.cpp` | Same verification matrix + 1T == MT harvest determinism + parallel 3-reviewer sign-off |
| **Untouched** | `src/**`, `experimental/four_row_tablebase/**`, `solve_rt_20row*`, `solve_fh_20row*`, `das_rt_move_gen*` | Verify clean `git status` |
