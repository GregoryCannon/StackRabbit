# 20-Row Level 19 30 Hz 0-Frame Next-Box Hybrid Tablebase + NNUE (EZ)

**Date:** December 13–15, 2026  
**Status:** Phases EZ-0 through EZ-6 completed (optional Step 3.3 15M strict-popularity scaling & Step 4.5 γ = 0.960 `--out-tb2=1` check deferred; follow-up Policy-Closed MDP & full-game Finite-Horizon completed in [completed_2026-12-15_macro_reentry_mdp_plan.md](completed_2026-12-15_macro_reentry_mdp_plan.md)).  
**Commit Tag Prefix:** `EZ-<phase>:` (e.g., `EZ-0:`, `EZ-1:`). Qualitative changes only — never put benchmark numbers in commit messages.  
**Goal:** Build, train, and evaluate a **30 Hz (`"X."`), 0-frame reaction time, stationary Level 19 Next-Box (NB)** Hybrid Tablebase + NNUE (V(b, c)) engine under `experimental/das_tablebase/`, testing the hypothesis that high-mobility clean-board play is a high-hit-rate regime where the agent stays almost entirely in-TB or on clean near-TB boards that a distilled NN evaluates accurately (achieving near-optimal 0→230 play without the out-of-TB crisis bottleneck seen in 10 Hz DAS / NNB).

**Companion References:**
- [shared_glossary.md](../shared_glossary.md) — shared NES Tetris, tablebase, NN, and evaluation terminology (DAS, NB, NNB, TB, NN/NNUE, TRT, `full19`, MPI, OOD, PPI, LCB, p95(+), `K16-Opt2c`, `!fitsKey`, `allOut`, `OUT → TB2`, MAE, SE, MC, z-score, etc.)
- [tablebase_hard_rules.md](../tablebase_hard_rules.md) — non-negotiable tablebase training invariants and pre-flight checklist
- [universal_tb_training_strategy.md](../universal_tb_training_strategy.md) — unified NB & NNB training strategy (strict regime isolation, Step B0 scratch bootstrap, v3 256×64 standard loss, Universal Base Convergence U1, Universal Out-of-TB Curriculum U2, Frontier Alignment Audit, PPI, Mixed Clean Distillation, Health Gates)
- [mistakes_and_learnings.md](../mistakes_and_learnings.md) — failure catalogue (margins, boundary cliffs, OOD probes, sampling traps, cost estimation)
- [time_estimation.md](../time_estimation.md) — same-host throughput anchors, Rule 5 slice timing, and ±25% Merits/Demerits scoreboard
- [gamma_transfer_guide.md](../gamma_transfer_guide.md) — history, theory, and approval gates for cross-γ transfers
- [AGENTS.md](../../AGENTS.md) — change discipline, verification matrix, mandatory 3-reviewer gate

---

## 1. Executive Summary & Motivation

### Why We Built This Experiment
Earlier scaling work on low-mobility 10 Hz DAS (especially Level 18 NNB) showed almost zero score gain when growing the tablebase from 5M to 10M to 15M states: the NN already evaluated clean near-TB boards accurately, while the remaining ~7% top-outs happened on complex out-of-TB messy boards where neither the tablebase nor the NN could find optimal rescues.

This 30 Hz 0-frame Level 19 project tested the opposite regime — a **high-mobility, high-hit-rate regime** (`"X."`, one shift every two frames, zero reaction delay, where pieces easily reach both walls up to heights 14–17 even at Level 19 gravity) where an agent has enough lateral reach to stay cleanly inside the tablebase or on clean near-tablebase stacks. Specifically, we wanted to measure:
1. Whether 30 Hz 0-frame physics cleanly integrates into the existing 20-row NB solver, trainer, benchmark, and inspector infrastructure without touching `src/`.
2. How high TB hit rate and 230-line survival climb at 5M → 10M states, whether 5M → 10M scaling pays off, and how close a standalone 402–404 KB distilled NN gets to the full TB + NN hybrid.
3. What new training pathologies emerge when moving from low-mobility 10 Hz physics to high-mobility 30 Hz physics.

### Headline Results (Through Phase EZ-6 `g2` Champion)
The original 30 Hz hypothesis was **decisively confirmed** — and the breakthroughs developed along the way (exact ply-2 `--out-tb2=1` inside `solve_20row`, 4.73× bit-exact Bloom speedup, NB Imitation-Rank PPI, Mixed Clean Distillation, and 2-tier clean/messy boundary margins) drove our 8.77M stationary champion past every production baseline on **untouched held-out seed 700,000** (500 paired `full19` games):

- **Complete 30 Hz Engine & Tooling Delivered Cleanly (EZ-0, EZ-1):** Exact bit-for-bit move-generation parity with `src/backend/move_search.cpp::fastMoveSearch(..., "X.")` (basic placements + depth-1 tucks/spins), speed-tagged binary formats (`TB_FLAG_INPUT_30HZ` in `SRTBV003`, `TinyNnHeader::inputSpeed` in `SRNNV001`), exact 30 Hz v2/v3 reachability caps, `--mode=full19` benchmarking, and inspector support — with zero edits to `src/`, all unit tests passing, and parallel 3-reviewer sign-offs.
- **8.77M `g2` Stationary Champion (`pl975_tb2_g2_9m`, γ = 0.975, m = 0.05 3-ply `allOut`):** Reached **1,420,612 ± 2,171** (median **1,427,470**, 90th percentile **1,477,400**, max **1,522,000**, **500/500 = 100.0% 230-line survival**, **90.9% TRT**, 0.725 ms/move; validation seed 30M: **1,422,826 ± 3,037**, 91.0% TRT, 200/200) — beating production C++ StackRabbit `precompute 49×2 b=20 --aggro=hyper` (1,337,530 ± 22,202, 91.0% goal, 88.6% TRT, 5.958 ms/move) across **every** axis simultaneously: **+83.1k mean score, +9.0 percentage points survival, +2.3 percentage points TRT, and 8.2× lower latency**.
- **Standalone 402 KB NN Beats Production `precompute 49×2` With Zero Tablebase:** Without any tablebase lookup at runtime, `pl975_tb2_g2_mixed_9m.nn.bin` (2-ply) scored **1,383,542 ± 5,278** (median **1,399,770**, max **1,522,040**, **98.6% goal**, **89.0% TRT**, 0.360 ms/move) — beating `precompute 49×2` by **+46.0k mean, +7.6 percentage points survival, +0.4 percentage points TRT, and 16.6× lower latency** (and averaging **7,685.8 lines / 40.99M points** on uncapped Level 19 with `g1` standalone NN!).
- **Six Major 30 Hz Engineering & Scientific Discoveries:**
  1. **Round-0 weight explosion under `--weight-decay=1e-5` (Section 4):** Training 50 epochs cold on a noisy Hard V_out = 0 TB drove weights 2.5×–3× above healthy norms, producing +26 single-piece OOD spikes on unseen 6-hole overhangs. Raising `--weight-decay=3e-4..5e-4` (relaxing to 1.5e-4 on smooth 5M+ TBs) eliminated spikes completely and lifted Round-0 ply-1 NN-only score 6.5×.
  2. **Holed-stack OOD (`3hole_H12`) & flat tall-slab gaps (Sections 4 & 7):** At 30 Hz, H = 12..14 boards trigger none of the 10 Hz reachability-blockage features; a positive 3hole_H12 = +1.71 error on `pl985_r1_5m` dropped survival to 34.5%, and rollout-only danger states missed flat 0-hole H = 15..19 slabs until supplemented with a probe-disjoint low/tall pool.
  3. **Dig curriculum makes γ = 0.975 immortal and retires γ = 0.990 (Section 5):** Running the 3-round pure-Bellman out-of-TB dig curriculum cut crisis top-outs **51×** (33.5% → 0.65%, then 0.10% after state refresh), lifting γ = 0.975 to **600/600 survival** and dominating γ = 0.990 on every axis (+72.6k 2-ply, +90.3k NN-only, +5.2 percentage points TRT).
  4. **Exact ply-2 `--out-tb2=1` inside `solve_20row` eliminates the boundary-exit tax AND cuts NN error 28% (Section 6):** Allowing exact ply-2 `OUT → TB2` re-entry inside the solver jumped E[V(0)] by **+0.774 Tetris-equivalents** (7.48 → 8.26) in one solve, lifted 5M 2-ply score **+53.8k** (TRT 79.6% → 83.7% at 100% survival), and cut `valMAE` **−28%** (0.0973 → 0.0701) and `Messy p95` **−46%** (+0.3314 → +0.1795) on the exact same 5M boards.
  5. **4.73× lossless solver speedup via `(surface, numHoles)` blocked Bloom filter + `lc == 0` fast path (Section 6):** Profiling a 1% slice revealed 99.72% of ply-2 moves miss the TB and 97.9% clear zero lines (`lc == 0`). An opt-in L1-prefetched 8 MB `(surface, numHoles)` blocked Bloom filter in `FlatBoardIndex` plus a 10-instruction `lc == 0` column-span update cut 5M `[tb2]` refresh time from **23.5 min → 4.98 min (4.73×)** and regular ply-1 outers from **15.26s → 3.95s (3.86×)** with 100% bit-exact parity.
  6. **NB Imitation-Rank PPI + Mixed Clean Distillation + 2-Tier Clean/Messy Margin eliminates anchor depression & locks γ = 0.975 (Section 7):** Frontier Alignment Auditing uncovered a hidden −3.145 Tetris-equivalents double-miss exit cliff and −0.645 anchor depression behind `r6`'s passing Soft-MC gate. Grounding the boundary via per-piece Imitation-Rank PPI + Mixed Clean Distillation lifted 5M by **+55.0k** (z = +24.15), strict-popularity 8.77M scaling added **+22.3k** (z = +7.26), and `g2` re-grounding with a 2-tier clean/messy solver margin (0.20 on 0-hole H ≤ 12 vs. 0.50 messy) added another **+22.2k** (z = +7.62) to **1,420.6k** (valMAE **0.0320**, anchor depression **−0.013**). A full monotonic 3-point bracket (0.975 → 0.9625 → 0.950, plus an airtight warm-start + native-rank `0.9625 g2` pass) confirmed **γ = 0.975 (`g2`)** as the stationary 30 Hz optimum.

---

## 2. 30 Hz Invariants & Locked Technical Design

### 2.1 Mandatory 30 Hz Pre-Flight Rules
Before proposing or launching any `generate_20row`, `solve_20row`, `train_nn_20row`, `harvest_out_of_tb_teacher_20row`, or `benchmark_20row` run, verify every applicable invariant in [tablebase_hard_rules.md](../tablebase_hard_rules.md) plus these 30 Hz-specific rules:

1. **Strict `(inputSpeed, mode, level, γ)` isolation:** Never mix 10 Hz and 30 Hz tablebases, NNUEs, state sets (do **not** seed 30 Hz from 10 Hz `.states.bin` because height/mobility distributions differ sharply), or dig teachers. Binary headers enforce `InputSpeed` equality at every load boundary.
2. **No cold `PerLine` from V = 0 (always approach from below):** Start absolute-scratch `PerLine` training via Step B0 (converge same-regime `PerPiece` γ = 0.995 from V_out = 0, bridge once with α ≤ 1.0 such that the boundary payout lands **below** target equilibrium — α · E_src − m ≤ E_target, i.e., Δ ≤ 0 — then converge unscaled matched `PerLine` rounds until |E_k − E_{k−1}| ≤ 0.15). Never benchmark a bridged TB; never use α > 1.0. *(Per [gamma_transfer_guide.md](../gamma_transfer_guide.md) §2.1 & §6.1: α = 1.0 is ideal whenever E_src already sits slightly below E_target; α < 1.0 is used only when E_src > E_target so exits never overpay.)*
3. **High-γ margin vs. burn-cost discipline:** At near-100% TRT, equilibrium value grows as $E[V(0)] \approx \frac{1}{1 - \gamma^4}$ (~17 Tetris-equivalents at γ = 0.985, ~25 at γ = 0.990, ~50 at γ = 0.995) while single-burn cost stays roughly constant at $c \approx 0.22$ Tetris-equivalents. Keep stationary solver margin $m \ge \max(\lceil 3 \times \text{valMAE} \rceil_{0.01}, \lceil \text{Messy p95} \rceil_{0.01})$ and enforce E_bound − m ≤ E_target, **and** inspect m / c, Soft-MC `steps`, and burn rate so proportional NNUE error scaling does not silently turn solver margin into a multi-burn cliff.
4. **30 Hz-calibrated OOD probes:** At 30 Hz on Level 19, column-0 reachability extends to height 14 and column-9 to height 15 — so `clean_H12` and `clean_H14` are genuinely alive (unlike 10 Hz Level 19 where they are dead). Gate OOD monotonicity on the 30 Hz alive-to-dead ladder (clean_H12 > clean_H14 > clean_H16 ≥ clean_H18, with `clean_H18` and `spire_H18` near/below 0) and monitor `3hole_H12` alongside clean probes.
5. **`!fitsKey -> 0.0`, no silent clamping, and full post-solve gates:** Keep ≥ 10-hole continuation strictly 0.0 in Soft-Boundary solvers and state generation. After every solve verify unmasked `maxVBoard` (`holes == 0`, `maxV < theoreticalMax`), Soft-MC z ≤ 3.5, and non-collapsed Soft-MC `steps`.
6. **Pilot-first & measured timings:** Never quote unmeasured 30 Hz solve/harvest/bench wall times without timing a small representative slice first ([time_estimation.md](../time_estimation.md) Rule 5), and log every ≥ 5 min run on the Merits/Demerits scoreboard.
7. **Strict `src/` isolation & seed hygiene:** Keep `git diff --stat -- src/` and `experimental/four_row_tablebase/` completely empty. Store all data under gitignored `experimental/das_tablebase/data/l19_30hz/`. Disjoint seeds: train 10,000,000+, validation 30,000,000, held-out test 700,000 (strictly untouched until held-out confirmation). Wrap chained macOS runs in `caffeinate -ims zsh -c '...'`.

### 2.2 Scope, Ruleset & Evaluation Modes
- **Play mode & input speed:** Next-Box (`PlayMode::NextBox`) only, 30 Hz periodic tap timeline (`"X."`, period 2 frames, `dasCharge = -1`), **0-frame reaction time** (`reactionTime = 0`). No DAS charge state (K = 1), no mid-air reaction-time adjustment tree, no `solve_rt_20row`.
- **Gravity & horizon:** Stationary Level 19 (`gravity = 2`, drops on odd frames `frameIndex & 1`). In NTSC NES Tetris, starting on Level 19 stays on Level 19 through line 139 (`lines < 136` transition check in `getLevelAfterLineClears20`), increments level every 10 lines across 140..229 (20× through line 139, ramping 21×..29× across 140..229), and hits the Level 29 killscreen at line 230.
- **Metrics evaluated:**
  1. **Headline metric (`--mode=full19`):** Unconditional paired average NES score on full NTSC Level 19 start 0→230 lines (exact 20×..29× scoring, stopping at 230 lines), recording `scoreAt140`, `scoreAt220`, `scoreAt230`, 230-line Goal %, TRT, TB Hit %, `allOut` %, `ply3` %, `avgMaxH`, and wall ms/move.
  2. **Secondary metrics:** Stationary Level 19 0→230 (flat 20×) and uncapped stationary survival (`--mode=l19 --max-lines=uncapped --max-pieces=10000..20000`) to quantify long-run death rate and true equilibrium score.
- **Apples-to-apples StackRabbit 30 Hz 0-frame baselines (`eval_adapter.hpp`):**
  1. `eval2ply` (`--agent=eval2ply --input-speed=30hz`, fast 2-ply heuristic, 0 playouts, both `--aggro=hyper` [burnCoef = −30] and `--aggro=safe`).
  2. `precompute 49×2 b=20` (`--agent=precompute --input-speed=30hz --das=0 --rt=0 --playouts=49 --playout-len=2 --breadth=20 --aggro=hyper`).
  3. `precompute 200 ms b=-2` (`--agent=precompute --input-speed=30hz --das=0 --rt=0 --playouts=200 --breadth=-2 --aggro=hyper`, after 7-thread calibration at `"X."`).
- **Search depth diagnostics (`--agent=tbnn`):** 1-ply / 2-ply `OUT → TB2` (`--out-ply=2`), 3-ply `allOut` (`--out-ply=3 --out-ply3-mode=allout --out-topk=6`), and standalone NNUE (`--agent=tbnn --nn=... --discount-mode=line --gamma=<γ>`, no TB).

### 2.3 Move Generation Spec (Option A — Exact `fastMoveSearch("X.")` Parity)
We chose exact bit-for-bit parity with `src/backend/move_search.cpp::fastMoveSearch(gs, piece, "X.", moves)` (identical lock set to `src/backend/full_move_search.cpp` tap mode `dasCharge = -1, reactionTime = 0, timeline = "X."` for basic placements + depth-1 tucks/spins under `CAN_TUCK == 1`). Keeping bit-identical placement lists meant zero transfer gap between offline tablebase solving, runtime benchmarking, and production StackRabbit baselines while adding almost no runtime overhead (308 ns/call vs. ~300 ns for 10 Hz). Full frame-exact multi-tuck / delayed-spin breadth-first search (Option B) was explicitly deferred (on clean 0-hole stacks Option A and Option B are virtually identical); soft-drop adds zero extra placements on Level 19 because Level 19 gravity is already 1 row every 2 frames.

- **Parameterization (`core_20row.hpp`):**
  - `enum class InputSpeed : uint8_t { Hz10 = 0U, Hz30 = 1U };` with helpers `inputSpeedName`, `parseInputSpeed`, `inputTimelinePeriod(InputSpeed)` (6 vs. 2), and `inputTimelineStr(InputSpeed)` (`"X....."` vs. `"X."`).
  - Generalized `SHIFT_Y_TABLE[2][4][2]` indexed by `[speed][gravity][initialY == -2]`. For `Hz30, gravity = 2`: `initialY = -1` gives `{0, -1, 0, 1, 2, 3, 4}`; `initialY = -2` (I-piece) gives `{0, -2, -1, 0, 1, 2, 3}`.
  - Generalized `exploreHorizontally` / `runBasicSearch` / `findPlacements` / `hasAnyLegalMove` / `generateTransitions`, keeping `*10Hz` thin inline wrappers so all existing 10 Hz callers remain unaffected and zero-overhead.
  - **Cycle specialization correctness:** `(Hz30, Gravity = 2)` (Level 19) has a uniform 2-frame cycle (`DROPS_AFTER_INPUT = 1`: frame 0 input only, frame 1 gravity only); `(Hz30, Gravity = 1)` (Level 29) has frame 0 input + 1 drop before `emitDroppedPlacement`, frame 1 drop (`DROPS_AFTER_INPUT = 1`); `(Hz30, Gravity = 3)` (Level 18) has `lcm(2, 3) = 6`, where input and gravity collide on frame 2, so it uses a frame-exact loop matching `src/backend/move_search.cpp::exploreHorizontally` rather than a constant `DROPS_AFTER_INPUT`.
  - Verified `MAX_PLACEMENTS = 256` never truncates at 30 Hz (peak observed branching factor = 40).

### 2.4 Bellman Formulation & High-γ Dynamics
- **Exact stationary Next-Box V(b, c) (`SRTBV003`, 7 floats/board):**
  $$V(b, c) = \sum_{n=0}^{6} P_{\text{NES}}(n \mid c) \max_{a \in \text{Moves}_{30\text{Hz}}(b, c)} \Big[\, r(\text{lc}_a) + \delta(\text{lc}_a)\, V(b'_a, n) \,\Big]$$
  - Reward: normalized NES Tetris-equivalents $r(0..4) = \{0, 1/30, 1/12, 1/4, 1.0\}$.
  - Discount $\delta(\text{lc})$: `PerPiece` (γ) during Step B0 warmup; `PerLine` (`PER_LINE_STEP_TIEBREAK` $\cdot \gamma^{\text{lc}}$, with `PER_LINE_STEP_TIEBREAK = 0.9999`) for production solves.
  - Out-of-TB boundary payoff (`fitsKey == true` only; ≥ 10 holes strictly 0.0):
    $$B(b', n) = \max\!\big(0,\; \alpha \cdot \max(0, \hat{V}_{\text{NN}}(b', n)) - m\big), \quad \alpha \le 1.0$$
  - Empty-board metric: $E[V(0)] = \sum_{c=0}^{6} \pi_{\text{NES}}(c)\, V(0, c)$.
- **Solver & loss adjustments (`solve_20row.cpp`, `solver_20row.hpp`):**
  - Threaded `InputSpeed` into `SolveConfig20`, `SoftBoundaryEval20`, `computeBellmanBackup20`, `solveTablebase20`, and `evaluateSoftBoundaryMC20`, and enabled `--boundary-scale=F` in (0, 1.0] for NB `SRTBV003` solves (previously restricted to NNB at [solve_20row.cpp](../../experimental/das_tablebase/solve_20row.cpp#L448)).
  - **High-γ convergence headroom:** At `PerLine` γ = 0.990–0.995, effective per-piece contraction is $\approx \gamma^{0.4} \approx 0.996\text{–}0.998$; allowed `--inner-sweeps` up to 400–600 (`--max-v-guard=500.0`, `TERMINAL_MAX_PAYOFF = 2047.0`).
  - Kept Universal Strategy loss defaults (`--val-weight=3.0 --child-val-weight=3.0 --rank-weight=1.5 --huber-delta=0.25 --temp=0.35`, originally calibrated at E ≈ 6–10 Tetris-equivalents; noting that at E = 25–50 Huber becomes linear over most errors while single-burn advantage stays ~0.22 Tetris-equivalents), adjusting `--weight-decay` empirically (Section 4).

### 2.5 Binary Format Tagging, NNUE Reachability Caps & Footprint
All existing 10 Hz artifacts remained 100% loadable without re-generation, while any 10 Hz ↔ 30 Hz cross-pairing fails loudly:

| Format | Struct & Existing Reserved Field | 30 Hz Encoding | Validation Contract |
|---|---|---|---|
| `SRSTV002` (`.states.bin`) | Unchanged (`StatesHeaderV2`) | Unlabeled `BoardKey` set (stored in `data/l19_30hz/`) | Mode/speed-neutral; never reuse 10 Hz state sets for 30 Hz by convention. |
| `SRTBV003` (`.tb.bin`) | `TablebaseHeaderV3::flags` (`uint32_t`, bit 0 = PerLine, bits 1..31 previously 0) | Added `TB_FLAG_INPUT_30HZ = 1U << 1`; `tbInputSpeed(hdr)` returns `Hz30` iff set, else `Hz10`. | Updated `validateTbHeaderV3` mask to `TB_FLAG_DISCOUNT_PER_LINE \| TB_FLAG_INPUT_30HZ`. Every loader/CLI enforces `tb.inputSpeed() == expectedSpeed`. |
| `SRNNV001` (`.nn.bin`) | `TinyNnHeader::reserved` (`uint16_t` at offset 30, previously 0) | Split into `uint8_t inputSpeed` (offset 30: 0 = `Hz10`, 1 = `Hz30`) + `uint8_t reserved` (offset 31: must be 0); preserves `sizeof(TinyNnHeader) == 32`. | `TinyDasNet::inputSpeed` populated on load/save; rejects `inputSpeed > 1` or `reserved != 0` and rejects 30 Hz on NNB/FH/multi-bucket formats. |
| `SRDIGT02` / `SRDIG002` | `OutOfTbTeacherHeaderV2::reserved0` (byte 60) / `DIG_V3_MOVE_FLAG_INPUT_30HZ` | Carved `inputSpeed` byte & disjoint 30 Hz flag bit (Phase EZ-4). | Rejects cross-speed teacher/dig datasets in `train_nn_20row` and `dig_benchmark_20row`. |

- **NNUE architecture (`nnue_20row.hpp`):** Standard Universal Strategy v3 256×64 (`--feature-version=3 --h1=256 --h2=64`, 335 inputs, 7 outputs, ~402–404 KB), 1.0M clean decisions / 15k validation decisions, 45–50 epochs (lr = 2e-3 → 5e-5), unified `--danger-frac=0.15` (raised to 0.20 with `--danger-eps=0.55` on early Round-0 Hard TBs).
- **Exact 30 Hz reachability caps:** Dispatched both v2 globals (`inaccLeft` / `inaccRight`) and v3 suffix (`NN_V3_LEFT5_*`, `NN_V3_LEFTL_*`, `NN_V3_RIGHT4_*`) on `(inputSpeed, gravity)` (derived from `src/backend/piece_ranges.cpp::getPieceRangeContext("X.", g, false)` for `GRAVITY_L18`, `GRAVITY_L19`, and `GRAVITY_L29`, pinned by unit tests):
  - `V3_30HZ_L19_LEFT5_CAP[10]  = {14, 14, 15, 16, 17, 18, 19, 20, 20, 20}`
  - `V3_30HZ_L19_LEFTL_CAP[10]  = {14, 15, 15, 16, 17, 18, 19, 20, 20, 20}`
  - `V3_30HZ_L19_RIGHT4_CAP[10] = {20, 20, 20, 20, 20, 18, 17, 16, 15, 15}`
  - v2 globals `[240..268]`: `L19_30HZ_LEFT_CAP[5] = {14, 14, 15, 16, 17}`, `L19_30HZ_RIGHT_CAP[4] = {17, 16, 15, 15}` (bit-exact 10 Hz values preserved when `inputSpeed == InputSpeed::Hz10`).
  - Added `clean_H18` as a 7th OOD probe in `printOodProbes` alongside `empty`, `clean_H12`, `clean_H14`, `clean_H16`, `3hole_H12`, and `spire_H18`.
- **Memory & disk footprint (`SRTBV003`, `K16-Opt2c`, under `experimental/das_tablebase/data/l19_30hz/`):**
  - Solver RAM: ~161 bytes/board base + `PolicyActionStore20` (196 bytes/board Hard / 392 bytes/board Soft) → **1.78 GB** Hard / **3.17 GB** Soft at 5M (`--policy-cache=ram` safe), and **2.27–2.5 GB** Soft at 8.77M–10M with `--policy-cache=disk` (> 6M disk rule).
  - Disk: `.states.bin` = 16 bytes/board (80 MB @ 5M, 240 MB @ 15M), `.tb.bin` = 44 bytes/board (220 MB @ 5M, 368 MB @ 8.77M, 660 MB @ 15M), `.nn.bin` = 402–404 KB.

---

## 3. Phases EZ-0 & EZ-1: Feasibility Spike, Engine Parity & Verification

### Local Glossary
- **Branching Factor:** Number of distinct legal piece placements available on a board (including depth-1 tucks and spins).

### Phase EZ-0: 30 Hz Feasibility & Revisit-Rate Spike
- [x] **Parameterized `phase0_spike.cpp`** with `--timeline=STR` (default `"X....."`) and `--start-lines=N`, plus `--timeline=X.` validation, `goalGames`, `tetrisLines`, and `maxBranch` reporting (read-only against `src/backend/`, clean under `-O3 -std=c++17 -pthread -Wall -Wextra -Werror`).
- [x] **2,000-game aggression screen (`eval2ply`, 0 playouts):** `hyper` = 665,946 (52.2% goal, 49.1% 0-hole — over-stacks blindly without playout lookahead), `aggro` = 1,014,772 (79.4% goal, 74.3% 0-hole), `safe` = **1,091,829** (86.0% goal, 72.1% TRT, 79.2% 0-hole). Therefore we seeded Round 0 with `eval2ply --aggro=safe` while benchmarking production `precompute` with `--aggro=hyper`.
- [x] **Full 25,000-game 30 Hz Level 19 spike** (`--timeline=X. --level=19 --start-lines=0 --max-lines=230 --stationary=0`, `safe`, 13.91M train moves / 4.91M unique boards, 1,000 disjoint test games, `data/l19_30hz/logs/ez0_spike.log`):

| Metric | 30 Hz Level 19 (`"X."`) | 10 Hz Level 19 Reference (`"X....."`) |
|---|---|---|
| Out-of-sample TB hit rate @ 100k / 500k / 1M / 2.5M / 5M | 40.49% / 59.52% / 65.46% / 69.83% / **72.98%** (0-hole: **86.79%**) | 59.5% @ 5M (0-hole: 83.4%; Level 18: 63.7%) |
| `K16-Opt2c` coverage (all moves / revisited / @ 2.5M) | **98.09% / 99.89%** / 99.92% | 98.3% / 99.98% |
| Average / max legal placements (`fastMoveSearch("X.")`, 308 ns/call) | 23.1 / **40** (≪ 256 cap) | ~18 / 34 |
| Height share (H ≤ 8 / H = 9..12 / H = 13..15 / H ≥ 16) | 61.77% (82.09% hit) / 32.08% (65.56% hit) / 5.22% (23.53% hit) / 0.92% | 76.1% / 19.5% / — / — |
| Hole share (0-hole / 1-hole / 2..4-hole / 5..9-hole / 10+-hole) | 79.49% / 5.60% / 6.20% / 6.79% / 1.91% | — |

- [x] **Phase EZ-0 Gate:** PASS — 98.09% all-move / 99.89% revisited `K16-Opt2c` coverage, `maxBranch = 40`, and 72.98% hit rate from heuristic play alone strongly supported 5M → 10M scaling.

### Phase EZ-1: Tier-A 30 Hz Engine, Format Tagging, Features & Verification
- [x] **Step 1.1 — Core 30 Hz physics (`core_20row.hpp`, `eval_adapter.hpp`):** Added `InputSpeed` enum, generalized `SHIFT_Y_TABLE`, uniform fast path for `(Hz30, Gravity ∈ {1, 2})` and frame-exact loop for `(Hz30, Gravity = 3)`, `*10Hz` inline wrappers, and parameterized `BackendContexts::make(InputSpeed)`, `chooseEval2PlyMove`, `chooseEval1PlyMove`, and `chooseProductionPrecomputeMove`.
- [x] **Step 1.2 — Binary format tagging & NNUE features (`tablebase_io_20row.hpp`, `nnue_20row.hpp`):** Added `TB_FLAG_INPUT_30HZ`, split `TinyNnHeader::reserved` into `inputSpeed + reserved`, wired 30 Hz Level 18/Level 19/Level 29 reachability caps into `extractNnFeatures20`, `computeBatchSliceLossAndGrad`, `evaluateNnOnDecisions*`, `anyPieceHasLegalMove`, `bestReplyNn*`, `chooseHybridMove20`, `sampleDistillDataset20`, and added `clean_H18` to `printOodProbes`.
- [x] **Step 1.3 — Solver, state-gen, trainer, benchmark & inspector CLIs:**
  - `solver_20row.hpp`, `solve_20row.cpp`: `--input-speed=10hz|30hz` (auto-inherited via shared `das::cli::InputSpeedResolver` from `--init` / `--boundary-nn` / `--in`), `TB_FLAG_INPUT_30HZ`, `NnSoftBoundaryEval20` / `evaluateSoftBoundaryMC20`, and `--boundary-scale` (≤ 1.0, mutually exclusive with `--boundary-ply=2`) for NB `SRTBV003`.
  - `state_gen_20row.hpp`, `generate_20row.cpp`: `--input-speed` validated against `--tb`, `--nn`, `--merge`; threaded into `--seed-eval` and on-policy `SRTBV003` rollouts.
  - `train_nn_20row.cpp`: inherited `inputSpeed` from `--tb`, enforced match on `--guide-nn` / `--init-nn`, stamped `TinyDasNet::inputSpeed`.
  - `das_engine_20row.hpp`, `tbnn_precompute_adapter.hpp`, `benchmark_20row.cpp`: `--input-speed`, `BenchMode::Full19` (`--mode=full19`), fast `chooseHybridMove20` 0-frame path, `"X."` + `dasCharge = -1, reactionTime = 0` defaults, and `rt=0` optimization in `tbnn_precompute_adapter.hpp`.
  - `inspector_routes.hpp`, `inspector_server.cpp`: auto-detected `InputSpeed` from loaded `SRTBV003`/`SRNNV001`, rejected cross-speed pairings, displayed input speed in startup log, `/ping`, `/state-info`, and `/moves`.
- [x] **Step 1.4 — Unit tests, verification matrix & mandatory 3-reviewer sign-off:**
  - `das_tb_test.cpp`: 57/57 test cases (11,821,017 assertions PASS) covering 30 Hz move parity, v3 cap parity, header/cross-speed rejection, train/eval feature-speed parity, tiny 30 Hz MPI 1-thread == 4-thread + Soft-MC + `--boundary-scale` + NNUE distill + Inspector + `Full19`.
  - Full verification passed: `npm run format_cpp` (drift reverted), `-Wall -Wextra -Werror` + `-DNDEBUG -fsyntax-only`, `npm run cpp_test_unit` (85/85), `npm run precompute_static_lint` (0 warnings), `git diff --stat -- src/` empty.
  - **Parallel 3-Reviewer Sign-Off:**
    - [x] **Logic Reviewer — SIGNED OFF:** Caught high-severity bug H1 where four internal `extractNnFeatures20` calls during NN training/validation omitted `net.inputSpeed` (would have silently extracted 10 Hz reachability caps during 30 Hz training), plus M1 `--merge` speed check, M2 NNB `inputSpeed` guard, and L1–L5 — all fixed and H1/M2 pinned by unit tests.
    - [x] **Perf & Scale Reviewer — SIGNED OFF:** 0 HIGH; fixed M1 `rt=0` duplicate `fullMoveSearch` & 7× redundant ply-2/3 work in `tbnn_precompute_adapter.hpp`; verified 0-byte struct widening and branchless ARM64 codegen.
    - [x] **Readability Reviewer — SIGNED OFF:** 0 HIGH; fixed M1 `chooseEval2PlyMove`/`chooseEval1PlyMove` naming, M2 `NnSoftBoundaryEval20` mutual-exclusion guard/comments, M3 shared `InputSpeedResolver` in `cli_utils_20row.hpp`, M4 `phase0_spike.cpp` `--help` & strict parsing, M5 `benchmark_20row.cpp` `--help` docs, L1–L5.

### File Touch Map & Verification Matrix

| Scope | Files Touched (all under `experimental/das_tablebase/`) | Required Checks |
|---|---|---|
| **Phase EZ-0** | `phase0_spike.cpp` | `-Wall -Wextra -Werror`, `git diff --stat -- src/` empty |
| **Phase EZ-1** | `core_20row.hpp`, `tablebase_io_20row.hpp`, `nnue_20row.hpp`, `eval_adapter.hpp`, `solver_20row.hpp`, `solve_20row.cpp`, `state_gen_20row.hpp`, `generate_20row.cpp`, `train_nn_20row.cpp`, `das_engine_20row.hpp`, `tbnn_precompute_adapter.hpp`, `benchmark_20row.cpp`, `inspector_routes.hpp`, `inspector_server.cpp`, `das_tb_test.cpp` | `npm run format_cpp`, `-Wall -Wextra -Werror`, `-DNDEBUG -fsyntax-only`, `./build/das_tb_test`, `npm run cpp_test_unit`, `npm run precompute_static_lint`, `git diff --stat -- src/` empty, 3-reviewer sign-off |
| **Phase EZ-4 / EZ-6** | `out_of_tb_teacher_20row.hpp`, `dig_benchmark_dataset_20row.hpp`, `harvest_out_of_tb_teacher_20row.cpp`, `dig_benchmark_20row.cpp`, `train_nn_20row.cpp`, `rt_nn_boundary_20row.hpp`, `nb_ppi_common.hpp`, `nb_playout_labeler.cpp`, `nb_label_trainer.cpp`, `nb_frontier_audit.cpp`, `solver_20row.hpp`, `solve_20row.cpp`, `das_tb_test.cpp` | Same verification matrix + 1-thread == multi-thread determinism + 3-reviewer + fresh verification sign-offs |
| **Untouched** | `src/**`, `experimental/four_row_tablebase/**`, `solve_rt_20row*`, `solve_fh_20row*`, `das_rt_move_gen*` | Verify clean `git status` |

---

## 4. Phases EZ-2 & EZ-5 (5M Pilot): Step B0 Bootstrap, Weight Explosion & Initial Held-Out Readout

### Local Glossary
- **Step B0 (`PerPiece` Bootstrap):** One-time scratch warmup converging `PerPiece` γ = 0.995 from V_out = 0 until E[V(0)] ≥ 7.5, followed by a single downward-or-matched bridge (α ≤ 1.0, E_bound − m ≤ E_target) into `PerLine` and matched unscaled `PerLine` rounds.
- **Stationary Uncapped Survival (`--mode=l19 --max-lines=uncapped`):** Continuous Level 19 play without transitioning to the Level 29 killscreen at 230 lines, capped at 10,000 or 20,000 pieces per game.

### Baselines & Round-0 → 5M State Generation (Steps 2.1–2.2)
- [x] **Step 2.1 — 30 Hz 0-frame StackRabbit baselines (seed = 30,000,000, `full19` 0→230):**
  - `eval2ply --aggro=hyper` (2,000 games): 668,279 ± 7,708 (50.1% goal, 52.5% TRT, 10.6s).
  - `eval2ply --aggro=safe` (2,000 games): **1,100,821 ± 5,767** (87.0% goal, 72.5% TRT, 83.6% maxout, 12.8s).
  - `precompute 49×2 b=20 --aggro=hyper` (20-game probe, 8 threads): **1,296,806** (median 1,403,220, 90th percentile 1,449,660, max 1,502,040, 90.6% TRT, 90.0% goal, 3.0s/game).
- [x] **Step 2.2 — Round-0 seed → 5.0M pure visits ≥ 2 state set (`r0_2p67m.states.bin` → `r1_3p75m.states.bin` → `pl990_5m.states.bin`):**
  - Generated 2,672,590 pure visits ≥ 2 states via `eval2ply safe` (250k games, 62.1M moves, 34.3M raw uniques, `sibFill = 0`, 14.1 min), then dropped `eval.cpp` completely and grew on-policy to 3,747,880 (`r1_3p75m.states.bin`, 22.4 min) and **5,000,000 pure visits ≥ 2** (`pl990_5m.states.bin`, 569,730 games, 85.7M moves, 96.1% `in-K16`, 14.1M raw uniques, `sibFill = 0`, 14.5 min). Measured local Mac 10-thread 30 Hz rates and logged all ≥ 5 min jobs in [time_estimation.md](../time_estimation.md).

### Discovery 1: 30 Hz Round-0 Weight Explosion & How Weight Decay Fixed It (Step 2.3)
Our first `pp_r0` distillation (`pp_r0_2p67m.nn.bin`, 50 epochs cold at default `--weight-decay=1e-5` and `--danger-eps=0.35`) failed the 30 Hz OOD gate (clean_H16 = +0.50, clean_H18 = +0.56). Raising danger rollouts to `--danger-frac=0.20 --danger-eps=0.55` fixed clean-stack OOD (H14..H18 < 0), yet feeding that net into `pp_r1` immediately triggered our post-solve `maxVBoard` spire gate (maxV = 10.09 on a 7-hole H = 14 board, `steps` collapsing 118.0 → 74.9), and standalone ply-1 NN-only topped out in 36 pieces (13.4k) while ply-2 jumped 26× to 255k.

Direct weight and board inspection pinpointed the exact cause:
- Compared against the proven 10 Hz champion (`rt2_15m_v3_256_d10.nn.bin`, `rms = 0.116 / 0.099 / 0.184`, `max|W| = 3.80 / 1.90 / 1.67`), our 30 Hz Round-0 nets had grown to `rms = 0.250 / 0.291 / 0.455` and `max|W| = 7.49 / 3.34 / 2.59` (up to 9.7 across trials) memorizing noisy 0 ↔ 5 per-piece Hard V_out = 0 boundary discontinuities.
- On an unseen 6-hole overhang board (m = 14), the unregularized net output wildly opposing per-piece spikes (+26.65 for L vs. −24.79 for J). Ply-2 averaged across the 7 pieces (cancelling +26.65 and −24.79), whereas ply-1 and `solve_20row` maximized over pieces and chased the +26.65 spike straight into top-outs and spires.
- Even a one-shot asymmetric LCB (`--overest-weight=4.0`) fine-tune could not stop weight explosion without stronger L2 regularization.

Raising `--weight-decay=3e-4..5e-4` (tested at 3e-3 and 5e-4, later relaxing to 1.5e-4 on smooth 5M+ TBs) immediately solved the problem: `max|W|` dropped from (7.36, 3.55, 3.36) to (1.75, 1.74, 3.36), predictions on the 6-hole overhang probe turned strictly negative across all 7 pieces (−0.23 to −6.25), OOD probes became strictly monotonic through H = 18, standalone ply-1 NN-only jumped 6.5×, and `pp_r1_2p67m_wd` solved cleanly with **0 holes** on `maxVBoard` (Soft-MC z = 0.16, steps = 114.9).

### Step B0 Convergence Trajectory (2.67M → 3.75M → 5.0M)
- [x] **Step 2.3 — Converged Step B0 (`PerPiece` γ = 0.995 → one-time bridge from below α = 1.0, m = 1.40, E_bound − m = 6.74 ≪ E_target, no `--init`, no PerPiece `--guide-nn` → matched unscaled `PerLine` γ = 0.990):**

| Round / Artifact | States | Discount | Solve m | E[V(0)] | maxV (0-hole?) | Soft-MC z / steps | valMAE / Messy p95 | 200-game `full19` Val (seed = 30M, 2-ply / 3-ply / NN-2ply) |
|---|---:|---|---:|---:|---|---:|---:|---|
| `pp_r0_2p67m` (`wd5e4`) | 2.67M | Piece 0.995 | Hard | 4.442 | 6.99 (0-hole) | 0.68 / 118.0 | 0.251 / +1.432 | 275.9k (ply1) / — / 59.7k (ply1) |
| `pp_r1_2p67m_wd` | 2.67M | Piece 0.995 | 1.50 | 5.541 | 8.09 (0-hole) | 0.16 / 114.9 | 0.203 / +1.117 | 640.5k / — / 709.4k |
| `pp_r2_3p75m` | 3.75M | Piece 0.995 | 1.15 | 8.134 | 10.65 (0-hole) | 1.45 / 223.3 | 0.227 / +1.348 | 1,018,630 / — / 976,414 |
| `pl990_b0_3p75m` (B0) | 3.75M | Line 0.990 | 1.40 | 10.637 | 11.97 (0-hole) | 0.01 / 221.9 | 0.221 / +1.197 | 1,039.0k / — / 996.6k |
| `pl990_r1_3p75m` | 3.75M | Line 0.990 | 1.25 | 11.713 | 12.92 (0-hole) | 0.57 / 201.2 | 0.203 / +1.095 | 1,059,093 / — / 1,025.0k |
| **`pl990_r2_5m`** | **5.00M** | **Line 0.990** | **1.10** | **13.556** | **14.58 (0-hole)** | **0.60 / 305.7** | **0.1924 / +0.9613** | **1,125.8k / 1,132.6k ± 6.3k (99.5% goal, 99.5% maxout, 96.76% hit, 0.47% `allOut`, 69.3% TRT) / 1,062.8k** |

### Discovery 2: Initial 5M γ Bracket & Survival-vs.-TRT Tradeoff (Step 2.4)
- [x] **Step 2.4 — 5M γ bracket (0.975 / 0.985 / 0.990 on shared `pl990_5m.states.bin`, pure same-regime U1):** Because `pl990_5m.states.bin` achieved steps = 305.7 (~120 lines before exit), Hard V_out = 0 solves for γ = 0.975 (4.2 min, E = 5.628, steps = 302.3, 69.4% TRT TB-only) and γ = 0.985 (4.9 min, E = 8.012, steps = 356.1) avoided Discovery 3 stalls and enabled clean Round-1 comparisons:

| 5M Bracket Arm (seed = 30M, 200-game `full19`) | Solve m | E[V(0)] | maxV (0-hole) | valMAE / Messy p95 | `3hole_H12` OOD | 2-ply TB+NN | 3-ply `allOut` | NN-Only 2-ply | 230-Line Goal % | TRT % | TB Hit % | `allOut` % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pl975_r1_5m` (γ = 0.975, runtime m = 0.15)** | 1.03 | 6.261 | 7.05 | 0.1351 / +0.5953 | −0.13 | 1,072,922 | **1,141,335 ± 13,241** (median 1,182,990, max 1,356,280) | 1,055,474 | 92.5% | **72.7%** | 95.78% | 1.20% |
| `pl985_r1_5m` (γ = 0.985, runtime m = 0.20) | 1.15 | 9.310 | — | 0.1848 / +0.848 | **+1.71** | 692,391 | 685,780 | — | 34.5% | 71.0% | 93.52% | 3.84% |
| **`pl990_r2_5m` (γ = 0.990, runtime m = 0.25)** | 1.10 | 13.556 | 14.58 | 0.1924 / +0.9613 | −1.63 | **1,125,800** | **1,132,618 ± 6,322** (median 1,136k) | **1,062,828** | **99.5%** | 69.3% | **96.76%** | **0.47%** |

Why was TRT still only 69.3%–72.7% when `precompute 49×2` reached 90.6% TRT?
- **Exact burn-penalty math:** Under `PerLine` discounting, the equilibrium opportunity cost of burning one single line is (1 − γ) · E[V(0)]. For `pl990_r2_5m`, E[V(0)] = 13.56 sat ~40% below true γ = 0.990 equilibrium (~22–23) due to boundary margin drag (m = 1.10), so burning a single cost only 0.01 × 13.56 = 0.136 Tetris-equivalents instead of ~0.23 — encouraging safe low-height burns over stacking to H = 10–12. At γ = 0.975, 0.975^120 = 0.048 discounted exits 6× harder and `Messy p95` dropped to +0.595 in one round (+47k median, 72.7% TRT).
- **Why `pl985_r1_5m` regressed:** Its Hard V_out = 0 Round-0 NN had `Messy p99 = +5.55` and 3hole_H12 = +1.98, leaving `pl985_r1` with 3hole_H12 = +1.71. In 30 Hz physics, high holed stacks look alive for many plies, so positive holed-stack error caused premature TB exits (allOut = 3.84%, 8× higher than `pl990_r2_5m`). Monitoring 3hole_H12 ≤ 0 (or well below `clean_H14`) became a durable 30 Hz rule.

### Phase EZ-5 (5M Pilot Milestone): Initial Held-Out Readout (seed = 700,000) & 10 Hz Contrast
- [x] **Untouched 5M pilot held-out benchmark (seed = 700,000, `full19` 0→230):**

| Agent (30 Hz `"X."`, 0-frame delay — 5M Pilot Milestone) | Games | Mean Score ± SE | Median | 90th % | Max | 230-Line Goal % | Maxout % | TRT % | TB Hit % | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pl990_r2_5m` TB+NN 3-ply `allOut` (m=0.25, 0.56% `allOut`)** | 1,000 | **1,134,833 ± 2,069** | 1,139,580 | 1,202,614 | 1,298,300 | **99.6%** (996/1,000) | **98.8%** | 69.2% | **96.67%** | 0.281 ms/move |
| `pl990_r2_5m` TB+NN 2-ply (m=0.25) | 1,000 | 1,113,361 ± 4,585 | 1,138,430 | 1,200,832 | 1,298,300 | 96.3% | 95.2% | 69.1% | 96.46% | 0.269 ms/move |
| **`pl990_r2_5m` Standalone 404 KB NN (2-ply)** | 1,000 | **1,079,735 ± 4,026** | 1,098,360 | 1,166,248 | 1,270,960 | **96.8%** (968/969 = 99.9% 220→230) | 91.2% | 66.2% | 0.00% | 0.333 ms/move |
| `pl975_r1_5m` TB+NN 3-ply `allOut` (m=0.15) | 500 | 1,111,725 ± 11,156 | **1,184,410** | **1,253,876** | 1,323,780 | 89.0% | 89.8% | **73.0%** | 95.64% | 0.430 ms/move |
| `pl975_r1_5m` TB+NN 2-ply (m=0.15) | 500 | 1,076,926 ± 13,079 | 1,183,130 | 1,253,620 | 1,341,320 | 83.8% | 85.0% | 73.2% | 95.74% | 0.271 ms/move |
| `pl975_r1_5m` Standalone 404 KB NN (2-ply) | 500 | 1,042,539 ± 13,161 | 1,149,930 | 1,216,436 | 1,300,160 | 82.0% | 83.8% | 70.8% | 0.00% | 0.336 ms/move |
| StackRabbit `eval2ply safe` (baseline) | 2,000 | 1,091,356 ± 6,053 | 1,177,430 | 1,293,968 | 1,411,980 | 85.5% | 82.2% | 72.4% | — | 0.012 ms/move |
| StackRabbit `eval2ply hyper` (baseline) | 2,000 | 683,944 ± 7,603 | 743,230 | 1,109,788 | 1,374,480 | 53.2% | 19.1% | 52.2% | — | 0.013 ms/move |
| StackRabbit `precompute 49×2 b=20 hyper` | 100 | **1,337,530 ± 22,202** | **1,401,660** | **1,462,946** | **1,499,240** | 91.0% | 94.0% | **88.6%** | — | 5.958 ms/move |

- **5M pilot uncapped Level 19 survival (`--mode=l19 --max-lines=uncapped --max-pieces=10000`, seed = 700,000, 50 games, `pl990_r2_5m` 2-ply m = 0.25):** Mean **13,476,784 ± 816,928** (median **17,430,200**, 90th percentile **17,965,760**, max **18,246,800**), **3,030.3 lines / 7,596.7 pieces** (over half hit the 10,000-piece cap near ~4,000 lines; 100.0% maxout, 96.40% TB hit, 0.76% `allOut`, 0.281 ms/move).
- **Early contrast against 10 Hz DAS / NNB (at the 5M pilot stage):**

| Dimension | 10 Hz Level 18/Level 19 DAS / NNB | 30 Hz 0-Frame Level 19 NB (5M Pilot) |
|---|---|---|
| TB hit rate @ 5M | ~90–93% (15M: 95.0–96.8%) | **96.76%** at just **5M** (allOut = 0.47%) |
| 230-line survival @ 5M | ~90–93% (Level 18 NNB 130-line: ~93%) | **99.5% validation / 99.6% held-out** (only 4 top-outs in 1,000 games; 996/996 across 220→230; 21× faster than `precompute`) |
| Standalone NN vs. TB+NN gap | Larger survival gap on messy digs | Compact 404 KB NN already hit **96.8% held-out goal** (1,079.7k, within 33.6k of 2-ply TB+NN; +11.3 percentage points goal over `eval2ply safe`) |
| Primary bottleneck | Out-of-TB messy recovery / survival | **TRT convergence** (closing `m` drag so E[V(0)] reaches equilibrium and TRT climbs from ~69% → 88–92%) |

---

## 5. Phase EZ-4 (Steps 4.1–4.3): Dig Curriculum, Retiring γ = 0.990 & State Refresh

### Local Glossary
- **Out-of-TB Crisis Tiers (`T1`, `T2`, `T3`):** Categories of hard out-of-TB positions harvested by `harvest_out_of_tb_teacher_20row` — `T1` (`allOut` moves that re-enter TB on ply 2), `T2` (double-miss boards that re-enter on ply 3), and `T3` (triple-miss deep digs requiring multi-piece recovery).
- **Dig Suite (`dig_benchmark_20row`):** 500 fixed triple-miss crisis boards × 4 paired future piece streams (2,000 episodes total), measuring the fraction of crises that recover back into a healthy in-TB state (V ≥ 2.0 for γ = 0.975, V ≥ 4.0 for γ = 0.990) within 60 pieces versus topping out.
- **Compete Merge (`--merge-mode=compete`):** State-set refresh mode at a fixed 5M board cap where newly visited high-priority boards evict stale unvisited boards from earlier rounds without shrinking the tablebase.

### Why We Wired the Dig Curriculum Early & What We Built
After finishing base convergence at 5M (`pl975_r3`: 1,161.1k 2-ply, 92.0% goal; `pl990_r3`: 1,118.5k 2-ply), both models still suffered occasional crisis top-outs whenever an awkward piece sequence pushed them out of the tablebase (64.9% recovery / 33.5% top-out on the 500-board 30 Hz Dig Suite).

- [x] **Step 4.1 — Wired `SRTBV003` + `InputSpeed` into U2 teacher tooling:**
  - `out_of_tb_teacher_20row.hpp` & `dig_benchmark_dataset_20row.hpp`: carved `inputSpeed` (byte 60) from `OutOfTbTeacherHeaderV2::reserved0`, added disjoint `DIG_V3_MOVE_FLAG_INPUT_30HZ` bit for 0-frame `SRDIG002`, and implemented exact 0-frame `SRTBV003` 1-step / depth-consistent 2-step beam pure-Bellman labeler (`labelDecisionV3Bellman20`), crisis classifier (`classifyOutOfTbCrisisTierV3_20`), and 1-thread == multi-thread relabeler (`relabelOutOfTbTeacherV3_20`).
  - `harvest_out_of_tb_teacher_20row.cpp`, `dig_benchmark_20row.cpp`, `train_nn_20row.cpp`, `nnue_20row.hpp`, `rt_nn_boundary_20row.hpp`: lifted `SRTBV003` rejection, added 0-frame 10 Hz / 30 Hz harvesting, relabeling, dig suite harvesting/eval, and `--out-of-tb-teacher` / `--out-of-tb-val-teacher` mixing with strict `inputSpeed` validation (including `--prefix-nn` 10 Hz guard).
  - Verified with 58-test `das_tb_test` suite (brute-force 2-ply/3-ply parity, mixed-margin flip, 5-outcome tier classification, 10 Hz vs. 30 Hz divergence, 1-thread == 4-thread live 30 Hz CLI smoke), `cpp_test_unit`, `precompute_static_lint`, `-Wall -Wextra -Werror` + `-DNDEBUG` across all 12 `das_tablebase` binaries, and **3-reviewer sign-off** (Readability, Perf & Scale, plus fresh post-fix Logic sign-off: 0 HIGH/MEDIUM/LOW).
- [x] **Step 4.2 — Ran full 8-step Universal Out-of-TB Curriculum (U2) at 5M on both `pl975_5m` (73.4 min) and `pl990_5m` (75.6 min):** (`--weight-decay=1.5e-4`, 500-state held-out 30 Hz Dig Suite + Round 1 12k cold 40 epochs out-of-TB fraction 0.30 → Round 2 12k warm 25 epochs out-of-TB fraction 0.30 → Round 3 16k warm 25 epochs out-of-TB fraction 0.25 → Calibration Polish 35 epochs out-of-TB fraction 0.10 → Step 8a Soft-MPI re-solve → Step 8b fresh Round-4 teacher (16k) + 20 epochs matched polish).
  - **`pl975_5m` breakthrough:** Dig Suite recovery jumped base 64.90% (33.50% top-out) → `NN_1` 91.20% → `NN_2` 97.05% → `NN_3` 98.00% → `NN_pol` 98.05% (M = 0.47) → **Final Hybrid 98.90% / 0.65% top-out (51× fewer crisis deaths!)**, **NN-only 98.95% / 0.65% top-out**. Step 8a re-solve (`pl975_5m_u2_r4.tb.bin`, 11.0 min): E[V(0)] = 7.2057 (+0.213 over 6.993), maxV = 7.780 (H = 12, 0 holes), Soft-MC z = 0.08, steps = 176.1. `pl975_5m_u2_final.nn.bin`: valMAE = 0.1036, Messy p95 = +0.3651, p99 = +1.0677, clean monotonic OOD (empty=7.21 > H12=5.62 > H14=4.43 > H16=2.20 > H18=-0.10, 3h12=+1.70, spire=+0.32), healthy weights (W1 rms=0.047, max=1.79). 200-game `full19` (m = 0.15): 2-ply **1,254,777 ± 3,534** (100.0% goal [200/200], 100.0% maxout, 78.2% TRT, 95.82% hit, +93.7k vs. `r3`), 3-ply `allOut` **1,250,193** (99.5% goal, 78.3% TRT, 95.92% hit), standalone 402 KB NN-only **1,223,940 ± 4,666** (99.5% goal [199/200], 76.1% TRT, +118.1k vs. `r3`).
  - **`pl990_5m` (retired):** Dig Suite base 69.45% (30.45% top-out) → Final Hybrid 93.30% / 4.95% top-out (NN-only 93.45%). Step 8a re-solve (`pl990_5m_u2_r4.tb.bin`, M = 1.05, 11.7 min): E[V(0)] = 15.3874 (+0.923 over 14.464), maxV = 16.214 (H = 13, 0 holes), Soft-MC z = 2.31, steps = 253.8. `NN_final`: valMAE = 0.1741, Messy p95 = +0.8111, p99 = +2.4216, clean OOD (15.39 > 10.97 > 7.31 > 2.40 > 0.09, 3h12=+1.08, spire=+0.50). 200-game `full19`: 2-ply 1,182,173 ± 6,367 (99.5% goal, 73.0% TRT, +63.7k vs. `r3`), 3-ply `allOut` 1,185,584 (99.5% goal, 73.0% TRT, +51.2k), NN-only 1,133,634 (97.5% goal, 69.8% TRT, +75.0k).
- [x] **Step 4.3 — State-set refresh + lower-γ (0.960) bracket at 5M (101.7 min actual vs. 99.4 min estimated, +2.3% Merit):**
  - **Stage 1 (`pl975_ref_5m.states.bin`, 17.2 min):** Refreshed 5M states from `pl975_5m_u2_r4` + `pl975_5m_u2_final` via `--merge-mode=compete --sibling-min-visits=0` (450k games / 97.2M moves, `in-K16 = 99.07%`, evicted **1,658,182 stale Round-0 boards [33.2%]**, `sibFill = 0`, H ≥ 10: 25.5% → 28.6%, H ≥ 12: 8.1% → 9.7%).
  - **Stage 2 — Refreshed γ = 0.975 (`pl975_ref_r5_5m`, 25.5 min — 600/600 survival!):** Soft MPI (M = 0.37): E[V(0)] = 7.4836 (+0.278 over 7.206), maxV = 8.013 (H = 12, 0 holes), Soft-MC z = 0.67, steps = 195.9 (+11.2%). Fresh Round-5 teacher (16k, 7.4 min) + 20-epoch polish (`NN975_R5`): valMAE = **0.0973** (first sub-0.10), root mean square error (RMSE) = 0.1867, Messy p95 = +0.3314 (M_next = 0.34), DigVal MAE = 0.2563, clean_H18 = -0.14, W1 rms = 0.046. Dig Suite: **99.65% recovery / 0.10% top-out** (2 deaths in 2,000) on both Hybrid and NN-only. 200-game `full19`: 3-ply `allOut` **1,272,577 ± 3,413** (100.0% goal, 79.7% TRT, max 1,402,840, 96.38% hit); 2-ply **1,271,477 ± 3,499** (100.0% goal, 79.6% TRT, 96.34% hit); standalone 402 KB NN-only **1,243,157 ± 3,581** (100.0% goal [200/200], 77.5% TRT).
  - **Stage 3 — Clean U1 γ = 0.960 climb on refreshed 5M (`pl960_r0..r2_5m`, 59.0 min — pre-dig):** `r0` (Hard V_out = 0, wd=5e-4): E = 4.149, steps = 293.6, valMAE = 0.1469, M_r1 = 0.58, `rawOodClean = 1`; `r1` (Soft M = 0.58): E = 4.538 (+0.389), z = 0.20, steps = 227.7, valMAE = 0.0947, M_r2 = 0.35, 200-game 3-ply = 1,193,169 (92.5% goal, 77.6% TRT); `r2` (Soft M = 0.35, pre-dig): E = 4.763 (+0.225), z = 1.21, steps = 184.5, valMAE = 0.0864, RMSE = 0.1678, Messy p95 = +0.2419, M_r3 = 0.26, `rawOodClean = 1`; 200-game `full19`: 3-ply `allOut` **1,262,761 ± 6,876** (99.5% goal [199/200], 79.3% TRT, 90th percentile 1,334,228), 2-ply 1,222,310 (93.5% goal, 79.2% TRT, 90th percentile 1,337,326), NN-only 1,199,204 (95.0% goal, 77.3% TRT, +93.4k vs. pre-dig `pl975_r3` NN-only).

### Steps 4.2–4.3 Summary Table (seed = 30,000,000, 200-game `full19`)

| Milestone | E[V(0)] | valMAE / Messy p95 | 2-ply TB+NN | 3-ply `allOut` | NN-Only 2-ply | 230-Line Goal % (2-ply / 3-ply / NN) | TRT % | Dig Suite Recovery / Top-Out |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `pl975_r3` (pre-dig baseline) | 6.993 | — | 1,161.1k | — | 1,105.8k | 92.0% / — / — | 76.2% | 64.90% / 33.50% |
| `pl990_5m_u2_final` (post-dig γ = 0.990, retired) | 15.387 | 0.1741 / +0.811 | 1,182.2k | 1,185.6k | 1,133.6k | 99.5% / 99.5% / 97.5% | 73.0% | 93.30% / 4.95% |
| **`pl975_5m_u2_final` (post-dig γ = 0.975)** | 7.206 | 0.1036 / +0.365 | **1,254.8k** | 1,250.2k | **1,223.9k** | **100.0% / 99.5% / 99.5%** | 78.2% | 98.90% / 0.65% |
| **`pl975_ref_r5` (+ 5M `compete` refresh)** | **7.484** | **0.0973 / +0.331** | **1,271.5k** | **1,272.6k** | **1,243.2k** | **100% / 100% / 100%** | **79.7%** | **99.65% / 0.10%** |
| `pl960_r2` (clean γ = 0.960, pre-dig) | 4.763 | 0.0864 / +0.242 | 1,222.3k | 1,262.8k | 1,199.2k | 93.5% / 99.5% / 95.0% | 79.3% | — |

**Key conclusions:** γ = 0.975 dominated γ = 0.990 on every axis (+72.6k 2-ply, +90.3k NN-only, +5.2 percentage points TRT, 100.0% vs. 99.5% goal, 98.9% vs. 93.3% dig recovery), retiring γ = 0.990. Yet even with 99.65% dig recovery and 600/600 survival, `pl975_ref_r5` stayed capped at 79.7% TRT (and pre-dig `pl960_r2` at 79.3%) versus `precompute 49×2`'s 88.6% — prompting the theoretical diagnosis behind Step 4.4.

---

## 6. Phase EZ-4 (Step 4.4): The Exact Ply-2 `--out-tb2=1` Breakthrough & 4.73× Lossless Speedup

### Local Glossary
- **Boundary-Exit Tax:** The conservative safety margin `m` subtracted whenever the solver's Bellman backup evaluates a move that steps outside the tablebase (`max(0, V_NN − m)`).
- **Blocked Bloom Filter:** A compact cache-resident bit array (8–16 bits per board; 8 MB at 5M boards, 16 MB at 10M) where each board sets 4 bits inside a single 64-bit word. Checking a candidate takes one fast L1/L2 read (~2–5 ns) and rejects >99% of missing boards with **zero false negatives** (100% bit-exact).

### Why TRT Had Been Capped at 79.7% (And Why `valMAE` Had Stalled at 0.097)
Under `PerLine` discounting at γ = 0.975, the opportunity cost of burning one single line instead of waiting for a Tetris is `(1 − γ) · E[V(0)] ≈ 0.025 × 7.5 = 0.19` Tetris-equivalents. Meanwhile, the solver's soft-boundary margin was m = 0.34 (`M / SingleBurnCost ≈ rel_p95 / (1 − γ)`) — nearly **twice the cost of a single burn**! Whenever stacking high (H = 8..11) to wait for an I-piece meant taking a clean move that stepped briefly outside the 5M TB for one piece before returning on ply 2, the 1-ply solver charged the full −0.34 tax — making a low-stack single burn look cheaper than staying patient for a Tetris. Worse, those 1-move exits created artificial −0.34 value cliffs between nearly identical clean boards, injecting irreducible label noise that kept `valMAE` stuck near 0.097.

### Exact Ply-2 `--out-tb2=1` Implementation, Isolated 5M A/B & Matched `r6` NN Re-Distill (`ec3afaf`)
- [x] **Step 4.4 — Implemented exact ply-2 `--out-tb2=1` inside `solve_20row` (`ec3afaf`):** Packed `(childId2, lc1, lc2)` into the unused `[0x50000000, 0x7FFFFFFF]` range of existing 32-bit policy words (0 extra bytes in `PolicyActionStore20`, supporting up to 32,212,254 boards), exact cached-TB2 MPI loop, and `SoftMcTb2Cache20` inside `evaluateSoftBoundaryMC20`. Verified with 701/701 TB2 assertions, 59/59 `das_tb_test`, 85/85 `cpp_test_unit`, 0 `precompute_static_lint`, and **3-reviewer sign-off** (Logic, Perf & Scale, Readability: 0 HIGH, all MEDIUM/LOW fixed).
- **Isolated 5M A/B (`pl975_tb2_r6_5m.tb.bin`, exact same 5M boards `pl975_ref_5m.states.bin` + frozen `r5` NN at M = 0.34):** Converged cleanly to `residual = 1.423e-6` (`tb2Refreshes = 5`, 137.5 min pre-optimization; Refresh #2 already captured 99.99% of value), jumping E[V(0)] by **+0.77437 Tetris-equivalents** in one solve (maxV = 8.6273 on 0-hole clean stack `[11,10,10,10,10,10,9,9,9,0]`, Soft-MC 8.23659 ± 0.01730 vs. 8.25800, z = 1.24 PASS, steps = 471.3, 18.28 TB2 re-entries/game, allOut = 0.48%).
- **Matched `r6` NN Re-Distill (`pl975_tb2_r6_5m.nn.bin`, 14.7 min actual vs. 14.9 min estimated, −1.3% Merit):** Fresh 16k Round-6 teacher (`T1_mean` jumped 6.602 → 7.645) + 25-epoch U2 calibration polish (outOfTbFrac = 0.10, lr = 5e-4 → 3e-5, wd = 1.5e-4). Smoothing 1-move boundary cliffs dropped `valMAE` **−28%** and nearly halved `Messy p95` (M_next = 0.21), with clean monotonic OOD (8.26 > 6.99 > 5.76 > 2.84 > -0.22):

| Metric (`full19`, 200-game, seed = 30,000,000) | Baseline `pl975_ref_r5` (`--out-tb2=0`) | `pl975_tb2_r6` TB + old `r5` NN | **`pl975_tb2_r6` TB + new `r6` NN** | Total Delta vs. `r5` |
|---|---:|---:|---:|---:|
| **E[V(0)]** | 7.48363 | **8.25800** | **8.25800** | **+0.77437** |
| **valMAE / validation RMSE** | 0.0973 / 0.1867 | — | **0.0701 / 0.1368** | **−28% / −27%** |
| **Messy p95 / M_next** | +0.3314 / 0.34 | — | **+0.1795 / 0.21** | **−46% / −38%** |
| **2-ply Hybrid (m = 0.15)** | 1,271,477 (79.6% TRT) | 1,320,418 ± 3,575 (83.4% TRT) | **1,325,307 ± 3,464 (83.7% TRT, median 1,325.5k, 90th percentile 1,384.2k, max 1,438,480, 3,171 moves/s)** | **+53,830 (+4.1 percentage points)** |
| **3-ply `allOut` (m = 0.15)** | 1,272,577 (79.7% TRT) | 1,319,596 (83.4% TRT) | **1,324,106 ± 3,531 (83.6% TRT)** | **+51,529 (+3.9 percentage points)** |
| **Standalone 402 KB NN-only** | 1,243,157 (77.5% TRT) | — | **1,289,067 ± 3,731 (80.9% TRT, max 1,430,680)** | **+45,910 (+3.4 percentage points; beats prior 5M hybrid by +16.5k!)** |
| **230-Line Survival** | 600/600 (100.0%) | 400/400 (100.0%) | **600/600 (100.0%)** | Zero deaths |
| **Dig Suite (500×4)** | 99.65% recovery / 0.10% top-out | — | **99.55% recovery / 0.25% top-out** (RecVal 7.114) | Held rock-solid |

### Solver Ergonomics (`3e5f480`) & Profile-Driven 4.73× Bit-Exact Speedup (`ab9e9cb`)
That first unoptimized 5M `--out-tb2=1` solve took **137.5 minutes** (5 × ~24 min exact `[tb2]` refresh sweeps chasing 1e-5 tolerance). We fixed both ergonomics and kernel speed with **zero lossy pruning** (keeping every wild overhang/tuck setup intact):

1. **Usability & checkpointing (`3e5f480`):** Added `--tb2-tol=F` (skipping inner sweeps on convergence so the non-expansion bound holds), `--max-tb2-refreshes=N`, automatic atomic plateau checkpoints + `--checkpoint-every=N`, graceful `SIGINT`/`SIGTERM` save-and-exit (exit 130, zero double-write, interruptible across 1-thread/multi-thread improvement sweeps, inner loops, and residual scans), and 10% `[tb2-refresh]` ETA prints. Verified with 1,030/1,030 TB2 assertions, 59/59 `das_tb_test` (11.82M assertions), 85/85 `cpp_test_unit`, 0 `precompute_static_lint`, and **3-reviewer + fresh verification sign-off** (fixed Logic HIGH skipping inner sweeps when `--tb2-tol` converges + all MEDIUM/LOW).
2. **Profile-driven 4.73× bit-exact speedup (`ab9e9cb`):** Profiling a 1% slice (50,000 boards) revealed two surprises:
   - **99.72%** of the ~120 billion ply-2 placements miss the tablebase, so `FlatBoardIndex::find` (156 MB DRAM misses) took **42.3%** of runtime while `applyPlacement20 + encodeBoardKey` took **48.9%**.
   - Even after adding a full-key Bloom filter and incremental hole-packing encoder (2.22× faster), a post-optimization ablation showed **71.6%** of remaining time was spent sorting/packing hole coordinates on the 61.7% of moves that added holes — only to discard 99.7% of them on the Bloom check one nanosecond later.
   - **Solution:** Opt-in L1-prefetched **8 MB `(surface, numHoles)` blocked Bloom filter** (16 MB at 10M; keyed on the 54-bit `surface[0..9] + numHoles` prefix of `BoardKey::lo`) inside `FlatBoardIndex`, plus a 10-instruction `inline constexpr` 16-byte `PIECE_COL_SPANS_20` `lc == 0` fast path unified via `forEachBloomFilteredPlacement20` for both `evalOutTb2ForBoard20` and ply-1 `fastSkipLc0Out` sweeps. On the **97.9%** of placements that clear zero lines, it rejects **99.2%** of misses with zero row copies and zero hole sorting before ever calling `applyPlacement20`, `encodeBoardKey`, or `FlatBoardIndex::find`. Verified **100% bit-exact** (80,938 Bloom+TB2 assertions, 85/85 `cpp_test_unit`, 0 `precompute_static_lint`, **3-reviewer + fresh verification sign-off: 0 HIGH, 0 MEDIUM**):

| Production 10-Thread Benchmark (5M 30 Hz `pl975_tb2_r6`, 100% bit-exact) | Pre-`ab9e9cb` | Post-`ab9e9cb` | Speedup |
|---|---:|---:|---:|
| Exact `[tb2]` refresh sweep (5M) | 23.5 min (14.12s / 1%) | **4.98 min** (2.99s / 1%) | **4.73×** |
| Fast ply-1 outer sweep (5M, applies to `--out-tb2=0` & 1) | 15.26s | **3.95s** | **3.86×** |
| Full 5M `--out-tb2=1` solve (`--max-tb2-refreshes=2`) | 137.5 min (5 refreshes) | **~20 min** | **~6.9×** |
| Projected 10M `--out-tb2=1` solve (`--max-tb2-refreshes=2`, RAM) | ~2.2h | **~35–40 min** | **~3.5×** |

- [ ] **Step 4.5 (Deferred / Superseded by Steps 6.7–6.8b):** Evaluating γ = 0.960 with `--out-tb2=1` was superseded by the full 8.77M grounded multi-γ bracket (`0.975 / 0.9625 / 0.950`) in Section 7.

---

## 7. Phases EZ-6 & EZ-3: Grounded NB PPI Calibration, 8.77M Scale-Up, 2-Tier Clean/Messy Margin & Final γ Bracket

### Local Glossary
- **Frontier Alignment Audit:** A stratified rollout diagnostic (`nb_frontier_audit`) comparing TB and NN predicted values against long-horizon realized playout returns across clean in-TB boards (stratum A), 1-step-out boards with ply-2 TB re-entry (`B_tb2`), double-miss solver exits (`B_dm`), deep crisis boards (C / `C_crisis`), and height-stratified high-ε danger boards (`D_danger`, H = 12..20).
- **Anchor Depression (`AnchorDepr`):** The gap between what a policy actually earns from an empty board in long unbootstrapped playouts and what the tablebase stores for that board (Oracle − TB).
- **Imitation-Rank PPI:** Pairing long-horizon playout value supervision (`nb_playout_labeler` + `nb_label_trainer`, ~92% unbootstrapped reward at 100 lines) with shift-invariant Boltzmann ranking contrasts imitating the strong walker's move orderings, so noisy Monte Carlo targets lift value levels without breaking move ordering or flipping bias positive.
- **Mixed Clean Distillation:** Cold-training the deployed NN on 1.0M on-policy TB decisions (~85% gradient weight) mixed with a fixed pool of out-of-TB fringe boards (~15% weight) labeled by the calibrated PPI net's plain 7-head reads (`--fringe-nn`), preserving frontier calibration through distillation.
- **Strict-Popularity State Selection (`--priority-mode=visits`):** Filling the tablebase strictly with the most frequently visited boards rather than prioritizing boards with high NN error (`nn-error`), dedicating TB capacity to clean high-stack Tetris setups once the NN already digs reliably.

### Why We Audited Before Scaling (And What We Found)
Even after `--out-tb2=1` jumped `pl975_tb2_r6` to 1,325.3k (83.7% TRT), it still trailed `precompute 49×2`'s 88.6% TRT by nearly 5 percentage points. Running the **Frontier Alignment Audit** on `pl975_tb2_r6` uncovered a massive hidden distortion that every standard solver gate (Soft-MC z = 1.24, 0-hole `maxV`, monotonic OOD) had passed silently:
- **Stratum A (clean in-TB empty):** `pl975_tb2_r6` stored E[V(0)] = 8.258 while its own exact unbootstrapped 200-line playouts earned **8.903** — an **anchor depression of −0.645 Tetris-equivalents**.
- **Strata `B_tb2` / `B_dm` / C:** `B_tb2` bias was −1.749, C bias was −2.387, and on the exact double-miss frontier boards where the `--out-tb2=1` solver calls the boundary NN (`B_dm`), the `r6` NN predicted **4.858** while realized playouts earned **8.002** (Hybrid) / **7.853** (NN-only) — a **−3.145 Tetris-equivalents exit cliff** (~16× the cost of a single burn)!

### Steps 6.1–6.3: Building NB PPI + 5M Grounded Lift (`pl975_tb2_g1_5m`)
- [x] **Step 6.1 — Built NB PPI & Audit Tooling (`nb_ppi_common.hpp`, `nb_playout_labeler.cpp`, `nb_label_trainer.cpp`, `nb_frontier_audit.cpp`, commit 6783295):**
  - Bloom-accelerated (`index_.findFiltered`) TB2-exact Hybrid walker `W2`, 5-stratum per-piece `(board, curPiece)` labeler (`A / B_tb2 / B_dm / C / 4-band D_danger`, strict `dig500` exclusion, disjoint-seed C validation, scale-consistent imitation rank groups ranking strictly within grounded or `allOut` sibling sets, `SIGINT`/`SIGTERM` exit 130 partial save, tab-delimited `%.17g` provenance), dual-mode trainer (PPI Imitation-Rank & Mixed Clean Distillation with 7-head `--fringe-nn` plain reads), and Stratified Frontier Alignment Audit (unbootstrapped 200-line EMPTY, Hybrid + TB-independent NN-only oracles, canonical right-well `0x3FEU` OOD probes, positive sign-flip guards).
  - Verified with `-Wall -Wextra -Werror`, `-DNDEBUG -fsyntax-only`, 85/85 `cpp_test_unit`, 0 `precompute_static_lint`, 1% timing slice (`7.36 ms/episode`), and **3-reviewer + fresh post-fix verification sign-off (0 HIGH, 0 MEDIUM)**.
- [x] **Step 6.2 — 5M Grounded Per-Piece PPI Labeling + Low/Tall OOD Supplement (`pl975_ppi_g1b_5m.nn.bin`):**
  - Because Next-Box values vary by 1.0–1.5 Tetris-equivalents depending on the current piece (I vs. `S/Z`), labeled 56,000 train `(board, curPiece)` pairs (`8k A, 8k B_tb2, 20k B_dm, 12k C, 8k D [2k/band]`, M = 6/10, 100 lines [γ^100 = 0.080, 92% pure realized reward], 46.7 min actual vs. 47.0 min estimated = −0.7% Merit) + 800×7 validation (M = 12) + 40,000 scale-consistent imitation rank groups.
  - **Key discovery:** High-ε rollout `D_danger` boards generated jagged holed spires (spire_H18 = −0.15) but virtually zero flat 0-hole H = 15..19 slabs, causing the first 56k net to fail OOD monotonicity (clean_H18 = +1.88 vs. 30 Hz truth 0.00) while uniform 5M TB sampling starved H = 0..6. Adding a 6,028-row low-clean (H = 0..6 + EMPTY) and diverse tall-slab/well (H = 13..19, canonical OOD probes strictly excluded) supplement (`train_62k.tsv`, 10.9 min) fixed both ends immediately.
  - Trained `pl975_ppi_g1b_5m.nn.bin` (33.2s, 40 epochs, lr = 4e-4 → 3e-5, wd = 2.5e-4, δ = 1.0). Full Frontier Alignment Audit (`plays-hybrid = 24`, `plays-nnonly = 12`, 12.1 min): **`AUDIT_PASS = 1`** across every gate — `OOD_MONOTONIC = 1` (8.904 > 8.651 > 7.701 > 0.438 > 0.003 ≤ 0.50, spire = −0.193), `B_dm` Hybrid bias collapsed **25×** (−3.145 → −0.1263, MAE = 0.2396, p95 = +0.2928), `B_dm` NN-only Bias = −0.0467, p95 = +0.4926, `NO_SIGN_FLIP = 1`, `CEILING_OK = 1`, `RECOMMENDED_SOLVER_MARGIN = 0.50`.
- [x] **Step 6.3 — Grounded 5M `--out-tb2=1` Solve + Mixed Clean Distill (`pl975_tb2_g1_5m`, 36.7 min vs. 34.5 min estimated = +6.2% Merit):**
  - Re-solved exact same 5M `pl975_ref_5m.states.bin` (`--out-tb2=1 --max-tb2-refreshes=2 --policy-cache=ram`, m = 0.50, 21.9 min): **E[V(0)] = 8.83499** (**+0.577** over `r6`'s 8.25800), maxV = 9.0895 (H = 11, 0 holes), Soft-MC z = 1.36 PASS, steps = 210.0.
  - Cold 45-epoch Mixed Clean Distill (1.0M TB + 52k 7-head plain reads from `ppi_g1b`, fringe-frac = 0.15, 8.6 min) → `pl975_tb2_g1_mixed_5m.nn.bin`: **valMAE = 0.0413** (**−41%** vs. `r6`'s 0.0701), **validation RMSE = 0.0648 (−53%)**, top1 = 79.88%, regret = 0.0103, clean OOD (8.83 > 8.34 > 7.56 > 0.39 > 0.09), Dig Suite RecVal = 7.765 (96.80% recovery, 0.35% top-out). Full Frontier Audit (8.8 min): **`AUDIT_PASS = 1`**, NN-only EMPTY 9.1004 ± 0.0514 (100/100), `B_dm` Hybrid p95 = −0.0422, NN-only p95 = +0.1263 → **`RECOMMENDED_SOLVER_MARGIN = 0.15`**.
  - 200-game `full19` (seed = 30M, m = 0.15): 3-ply `allOut` **1,376,543 ± 3,458** (+52.4k vs. `r6`, 87.6% TRT, 92.20% hit, 2.02% `allOut`, 200/200); 2-ply **1,365,807** (87.5% TRT, 99.0%); standalone 402 KB NN-only **1,354,106** (+65.0k vs. `r6`, 85.9% TRT, 200/200 — already beating C++ `precompute 49×2` without any TB!).

### Steps 6.4–6.5 (Executing Phase EZ-3): 8.77M Strict-Popularity Scale-Up & `g1` Held-Out Shootout
- [x] **Step 6.4 / EZ-3 Steps 3.1–3.2 — 8.77M strict-popularity state set + grounded `--out-tb2=1` solve (`pl975_tb2_g1_9m`):**
  - Replaced `nn-error` state selection (which had spent 47% of 5M slots on holed boards) with pure on-policy strict popularity (`--priority-mode=visits --sibling-min-visits=0`, 650k + 750k games, `< 49M` raw uniques/pass, 60.6 min across 2 passes), yielding **8,772,552** pure visits ≥ 2 boards (`pl975_pop10m.states.bin`, `sibFill = 0`, H ≥ 10: 41.1%, H ≥ 12: 18.6%, H ≥ 14: 6.0%, `in-K16`: 99.33%).
  - Solved at 8.77M (`--out-tb2=1 --max-tb2-refreshes=2 --policy-cache=disk`, boundary = `pl975_tb2_g1_mixed_5m.nn.bin`, m = 0.15, 42.2 min vs. 37.0 min estimated = +14.1% Merit, ~2.5 GB RAM; Apple Silicon NVMe streamed disk-cached policy sweeps in ~8.9s/outer): **E[V(0)] = 9.12948** (+0.295 over 5M, +0.872 over `r6`, +1.646 over `r5`), maxV = 9.3349 (0-hole H = 11), Soft-MC **z = 0.18 PASS**, steps = 314.4, `tb2 = 10.83/game`.
  - Cold 45-epoch Mixed Clean Distill (9.0 min, 1.0M TB + 52k 7-head reads from `mixed_5m`) → `pl975_tb2_g1_mixed_9m.nn.bin`: valMAE = 0.0435, validation RMSE = 0.0670, top1 = 79.00%, regret = 0.0102, clean OOD (9.113 > 8.862 > 7.648 > 0.398 > 0.026, spire = −0.021), Dig Suite **RecVal = 8.077 Hybrid / 8.084 NN-only (98.60% recovery, 0.10% top-out [2/2,000])**. Post-solve Frontier Audit: infEst = 9.3536, AnchorDepr = +0.224 (nearly 3× below `r6`'s +0.645), Fid = −0.0006, `OOD_MONOTONIC = 1`, `NO_SIGN_FLIP = 1`.
  - Validation margin sweep (seed = 30M, 200-game `full19`, m ∈ {0.05, 0.10, 0.15, 0.25}): flat peak across [0.05, 0.15] (1,404.8k / 1,402.2k / 1,403.9k — all 200/200, 89.5–89.6% TRT). Locked **m = 0.15** (peak-tied within 0.2 SE; 3-ply `allOut` **1,403,889 ± 3,335**, median 1,410.3k, 200/200, 89.6% TRT, **94.84% hit**, **1.01% `allOut` = 98.99% ply-1+2 TB coverage**, 0.441 ms/move; 2-ply 1,394,516 [99.5%]; NN-only 1,362,944 [99.5%, 87.0% TRT]).
- [x] **Step 6.5 — Official Untouched Held-Out seed = 700,000 Shootout (23.1 min vs. 23.8 min estimated = −2.9% Merit):**
  - **500-game paired decomposition (seed = 700,000, locked m = 0.15):**
    - Total EZ-6 `g1` lift (`g1_9m_ply3` − `r6_5m_ply3`): **+77,317 ± 3,029** (z = +25.52, wins/losses = **481 / 19**).
    - From NB PPI + Mixed Clean Distill at fixed 5M (`g1_5m_ply3` − `r6_5m_ply3`): **+55,042 ± 2,279** (z = +24.15, wins/losses = 433 / 67, +4.1 percentage points TRT).
    - From 5M → 8.77M strict-popularity scale-up (`g1_9m_ply3` − `g1_5m_ply3`): **+22,274 ± 3,067** (z = +7.26, wins/losses = 348 / 152, +2.0 percentage points TRT).
    - 2-ply vs. 3-ply gap at 8.77M (`g1_9m_ply3` − `g1_9m_ply2`): **+1,238 ± 2,584** (z = +0.48, essentially tied — 2-ply Hybrid ran **21.1× faster** than `precompute 49×2` with **500/500 zero deaths**).
    - Standalone 402 KB NN vs. pre-PPI 5M TB+NN (`g1_9m_nnonly` − `r6_5m_ply3`): **+43,991 ± 4,349** (z = +10.11, wins/losses = 418 / 82) — and **+27.6k / +8.2 percentage points survival** over C++ `precompute 49×2` with zero tablebase.
  - **50-game uncapped Level 19 endurance (seed = 700,000, `--max-pieces=20000`):**
    - 8.77M `g1` 3-ply `allOut` (m = 0.15): **40,893,176 ± 1,412,006** (median **43,622,600**, max **44,122,800**), **7,490.8 lines / 18,743.5 pieces**, **89.1% TRT**.
    - Standalone 402 KB `g1` NN-only (2-ply): **40,985,584 ± 911,376** (median **42,604,200**, max **43,185,600**), **7,685.8 lines / 19,231.6 pieces**, **100.0% maxout (50/50)**, **86.7% TRT**.

### Step 6.6: 8.77M Fringe Re-Ground (`g2`), Stratified Audit Fix & 2-Tier Clean/Messy Margin (`0bf9d73`) — Breaking 1.42M & 90.9% TRT
- [x] **Re-labeled 62k boards under the 8.77M `g1` walker** (`ppi_g2_9m/train_62k.tsv`, realized returns +0.47 to +1.04 Tetris-equivalents across strata).
- **Stratified audit fix:** Diagnosed unstratified M = 10 opening-piece sampling noise inflating `BDM_P95_NNONLY` to +0.916; upgraded `nb_frontier_audit.cpp` to exact 7-piece $\pi_{\text{NES}}$-stratified sampling (4×7 = 28 plays/board, `B_dm`-focused Part 3), cutting `pl975_ppi_g2_9m.nn.bin`'s `BDM_P95_NNONLY` nearly in half (+0.916 → +0.486, `AUDIT_PASS = 1`, m = 0.50).
- **Controlled ablations on `B_dm` scatter:**
  1. One-shot asymmetric LCB (`--overest-weight=3.5`) gave no effective-floor win (7.52 vs. 7.82 audit floor).
  2. Raising training M from 6 → 24 on 12k `B_dm` + 4k C (384k episodes, 52.1 min) confirmed ~0.15 MAE / +0.40–0.50 p95(+) is the true single-net approximation floor on holed `B_dm` boards.
  3. **Breakthrough split:** Stratifying `B_dm` by holes revealed **clean 0-hole H ≤ 12 `B_dm` exits are accurate to MAE = 0.046, p95(+) = +0.148** versus p95(+) = +0.32–0.49 on holed exits!
- **2-Tier Clean/Messy Solver Margin (`0bf9d73`):** Added configurable `--boundary-margin-clean=F` + `--boundary-margin-clean-max-h=N` (default 12, [0, 20]) to `NnSoftBoundaryEval20` / `solve_20row.cpp` (verified with 135 unit assertions, 85/85 `cpp_test_unit`, 0 `precompute_static_lint`, 3-reviewer sign-off).
- **8.77M `g2` solve & Mixed Clean Distill:** Solved `pl975_tb2_g2_9m.tb.bin` (`--boundary-margin=0.50 --boundary-margin-clean=0.20 --boundary-margin-clean-max-h=12`, 41.9 min): **E[V(0)] = 9.29912** (+0.170 vs. `g1`), maxV = 9.4606 (0-hole H = 10), Soft-MC z = 0.87 (steps = 141.2). Cold 45-epoch Mixed Clean Distill (`pl975_tb2_g2_mixed_9m.nn.bin`, 9.3 min) hit **all-time record valMAE = 0.0320** (−26% vs. `g1`, validation RMSE = 0.0527, top1 = 79.58%, regret = 0.0080), eliminating anchor depression (**AnchorDepr = −0.013**) and cutting `B_dm` bias 10× (−0.649 → **−0.065**, C_crisis = −0.011, `AUDIT_PASS = 1`).
- **Validation sweep (seed = 30M, 200-game, m ∈ {0.05..0.30}):** 1,200/1,200 zero deaths across all 6 3-ply runs, peaking at **m = 0.05** (**1,422,826 ± 3,037**, median 1,427.3k, **91.0% TRT**, 200/200).
- **Held-out seed = 700,000 500-game paired confirmation (locked m = 0.05 3-ply / m = 0.15 2-ply):**
  - 3-ply `allOut`: **1,420,612 ± 2,171** (**+22,173 ± 2,909 vs. `g1_9m` [z = +7.62, wins/losses = 345/155]**, **+99,490 ± 2,189 vs. pre-PPI `r6` [z = +45.44, wins/losses = 490/10]**).
  - Standalone 402 KB NN-only (2-ply): **1,383,542 ± 5,278** (**+18,429 ± 6,167 vs. `g1` NN-only [z = +2.99]**).
  - 2-ply Hybrid (m = 0.15): **1,400,200 ± 5,409** (median 1,417,870, 90.2% TRT, 99.0% goal, 0.302 ms/move).

### Steps 6.7–6.8b: Multi-γ Unbootstrapped Relabeling (`0b95a01`) & Airtight Confirmation of γ = 0.975
- [x] **Step 6.7 — Multi-γ tooling & γ = 0.950 8.77M bracket (`pl950_tb2_g1_9m`):**
  - Added single-pass multi-γ unbootstrapped relabeling (`--relabel-train`, `--relabel-val`, `--eval-gammas`, `--out-dir` in `nb_playout_labeler.cpp` / `runNbPlayoutEpisodeMultiGamma` in `nb_ppi_common.hpp`) and cross-γ stratified auditing (`--eval-gamma`, `--walker-nn`, clean `B_dm` split in `nb_frontier_audit.cpp`), verified with 30 unit assertions, 85/85 `cpp_test_unit`, 0 `precompute_static_lint`, and 3-reviewer sign-off (`0b95a01`).
  - Relabeled the exact curated 62,028-row + 800×7 `g2` pool across 4 gammas simultaneously (0.9625, 0.950, 0.925, 0.900, 110 lines strictly unbootstrapped, `tbBoot = 0.0%`, `pieceCappedEps = 0`, saved in `ppi_gamma_sweep/`).
  - Trained cold `pl950_ppi_g1_9m.nn.bin` with 40k shift-invariant imitation rank groups (without `--rank`, standalone 2-ply NN-only survival dropped to 64/100; adding `--rank` restored 98/100 EMPTY survival and passed every gate: `AUDIT_PASS = 1`, `OOD_MONOTONIC = 1`, `B_dm` Hybrid Bias = +0.003, p95 = +0.374, clean p95 = +0.156, NN-only Bias = +0.069, p95 = +0.496).
  - Solved 8.77M `pl950_tb2_g1_9m.tb.bin` cold (`0.50 / 0.20` 2-tier margins, 44.2 min): E[V(0)] = **4.873755** (matching audit oracle 4.8744 to 0.0006), maxV = 5.0241 (H = 10, 0 holes), Soft-MC z = 1.36, steps = 151.1. Cold 45-epoch Mixed Clean Distill (`pl950_tb2_g1_mixed_9m.nn.bin`, 9.0 min): valMAE = 0.0316, top1 = 78.82%, regret = 0.0082, `AUDIT_PASS = 1`, AnchorDepr = +0.043. Validation sweep (seed = 30M, 200-game, m ∈ {0.02, 0.05, 0.10, 0.15}) locked m = 0.10.
  - Held-out seed = 700,000 (500-game paired vs. `0.975 g2`): 3-ply `allOut` **1,409,577 ± 4,144** (median 1,425,710, 90th percentile 1,478,826, max 1,523,160, 90.5% TRT, 99.6% [498/500], 89.09% hit, 5.14% `allOut`, 1.105 ms/move; **−11,035 ± 4,006, z = −2.75, wins/losses = 238/262**); 2-ply **1,366,134 ± 9,378** (median 1,416,710, 89.5% TRT, 95.2%; **−34,066 ± 9,882, z = −3.45, wins/losses = 244/256**); standalone NN-only **1,325,608 ± 10,633** (median 1,400,920, 90th percentile 1,468,212 [+10.2k over `g2`], 87.3% TRT, 93.2% [34 deaths vs. 7], wins/losses = 250/250; **−57,934 ± 11,592, z = −5.00**) — proving γ = 0.950 (~20-burn death cost) is past the risk/reward optimum.
- [x] **Step 6.8 — Fine Midpoint γ = 0.9625 8.77M bracket (`pl9625_tb2_g1_9m`):**
  - Cold `pl9625_ppi_g1_9m.nn.bin` trained on cached `ppi_gamma_sweep/{train,val}_g09625.tsv` (41.7s, M = 28 140-line audit: `AUDIT_PASS = 1`, `OOD_MONOTONIC = 1`, Hybrid `B_dm` Bias = −0.045, p95 = +0.454, EMPTY 6.4536), cold 8.77M solve (44.9 min, E[V(0)] = 6.33435, maxV = 6.4981 [0-hole H = 10], Soft-MC z = 1.03, steps = 171.4), cold 45-epoch Mixed Clean Distill (9.3 min, valMAE = 0.0340, top1 = 78.98%, `AUDIT_PASS = 1`, AnchorDepr = +0.059). Validation sweep (seed = 30M, 200-game): 800/800 zero deaths across 4 3-ply margins, locking m = 0.05 3-ply (1,418.9k, median 1,428.2k, 90.7% TRT) and m = 0.15 2-ply (1,395.6k, 99.0% goal).
  - Held-out seed = 700,000 (500-game paired vs. `0.975 g2`): 3-ply `allOut` **1,409,853 ± 4,873** (median 1,426,700, 90.9% TRT, 98.6% [7 deaths]; **−10,759 ± 4,532, z = −2.37**; `bothSurv` n = 493: −1,594 ± 2,189); 2-ply **1,379,981 ± 8,270** (median 1,421,310, 90.2% TRT, 95.6% [22 deaths]; **−20,219 ± 9,230, z = −2.19**); standalone NN-only **1,360,952 ± 7,833** (median 1,398,700, 88.6% TRT, 96.0% [20 deaths]; **−22,590 ± 8,724, z = −2.59** vs. 0.975, **+35,344 ± 12,587, z = +2.81** vs. 0.950).
- [x] **Step 6.8b — Airtight Warm-Start + Native-Rank `γ = 0.9625 g2` Check (`pl9625_tb2_g2_9m`):**
  - To rule out cold-start PPI under-training (`0.9625 g1` trained cold on 62k labels + header-rewritten 0.975 rank groups, leaving 2.1× worse relative `B_dm` NN-only p95 at 11.1% of E), we ran a full warm-started `g2` pass initialized from 1M-decision `pl9625_tb2_g1_mixed_9m.nn.bin` + 40k genuine native γ = 0.9625 rank groups.
  - PPI audit tail error was nearly halved (`BDM_P95_NNONLY` +0.716 → **+0.367** [5.7% of E, matching `0.975 g2`'s 5.2%], clean `B_dm p95` +0.384 → **+0.188**, NN-only EMPTY 93/100 → **98/100**, `RECOMMENDED_SOLVER_MARGIN` 0.75 → **0.40**).
  - Warm-started 8.77M solve (`m = 0.40 / clean = 0.20`, 37.0 min): E[V(0)] = 6.33922, maxV = 6.5021 (0-hole H = 10), Soft-MC **z = 0.04**, steps = 176.2; cold 45-epoch Mixed Clean Distill (`pl9625_tb2_g2_mixed_9m.nn.bin`, 9.0 min): **valMAE = 0.0326**, top1 = 79.32%, `B_dm` audit bias **−0.0097**, `AUDIT_PASS = 1`.
  - Held-out seed = 700,000 (500-game paired, validation-locked m = 0.10 3-ply / m = 0.05 2-ply): 3-ply `allOut` **1,411,728 ± 4,741** (99.4% [3 deaths], 90.7% TRT; **−8,884 ± 4,541, z = −1.96**, `bothSurv` −2,255 ± 2,427 vs. `0.975 g2`, +1,875 vs. `g1`); 2-ply **1,355,665 ± 10,349** (93.0% [35 deaths], 89.9% TRT; **−44,534 ± 11,403, z = −3.91**); standalone NN-only **1,324,244 ± 11,307** (92.8% [36 deaths], 88.2% TRT; **−59,298 ± 12,120, z = −4.89**); Dig Suite **0.85% / 0.80% top-out** (3.4× `0.975 g2`'s 0.25%). Removing `g1`'s off-γ 0.975 rank cushion + wider 0.50 margin exposed γ = 0.9625's true shorter-horizon risk appetite (top-out costs only 6.34 vs. 9.30 Tetrises) — **100% airtight confirmation of γ = 0.975 (`g2`) as the stationary 30 Hz champion**.

### Complete Untouched Held-Out Shootout (seed = 700,000, `full19` 0→230 Lines)

| Agent (seed = 700,000, `full19` 0 → 230 lines) | Games | Mean ± SE | Median | Max | 230-Line Goal % | TRT % | TB Hit / `allOut` | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pl975_tb2_g2_9m` 3-ply `allOut` (8.77M, γ = 0.975, m = 0.05)** *(CHAMPION)* | 500 | **1,420,612 ± 2,171** | **1,427,470** *(90th percentile 1,477,400)* | **1,522,000** | **100.0%** (500/500) | **90.9%** | — | **0.725 ms/move** |
| **`pl975_tb2_g2_9m` 2-ply Hybrid (8.77M, m = 0.15)** | 500 | **1,400,200 ± 5,409** | 1,417,870 | — | 99.0% (495/500) | 90.2% | — | **0.302 ms/move** |
| **`pl975_tb2_g2_mixed_9m` Standalone 402 KB NN (2-ply)** | 500 | **1,383,542 ± 5,278** | **1,399,770** | **1,522,040** | 98.6% (493/500) | **89.0%** | 0% / 100% | **0.360 ms/move** |
| `pl9625_tb2_g2_9m` 3-ply `allOut` (8.77M, γ = 0.9625, m = 0.10) | 500 | 1,411,728 ± 4,741 | — | — | 99.4% (497/500) | 90.7% | — | — |
| `pl9625_tb2_g1_9m` 3-ply `allOut` (8.77M, γ = 0.9625, m = 0.05) | 500 | 1,409,853 ± 4,873 | 1,426,700 | — | 98.6% (493/500) | 90.9% | — | — |
| `pl950_tb2_g1_9m` 3-ply `allOut` (8.77M, γ = 0.950, m = 0.10) | 500 | 1,409,577 ± 4,144 | 1,425,710 | 1,523,160 | 99.6% (498/500) | 90.5% | 89.09% / 5.14% | 1.105 ms/move |
| `pl975_tb2_g1_9m` 3-ply `allOut` (8.77M, γ = 0.975, m = 0.15) | 500 | 1,398,439 ± 3,099 | 1,404,840 *(90th percentile 1,459,906)* | 1,519,300 | 99.8% (499/500) | 89.5% | 94.45% / 1.26% | 0.445 ms/move |
| `pl975_tb2_g1_9m` 2-ply Hybrid (8.77M, m = 0.15) | 500 | 1,397,201 ± 2,499 | 1,402,550 | 1,519,300 | **100.0%** (500/500) | 89.2% | 94.11% / 1.61% | **0.282 ms/move** |
| `pl975_tb2_g1_5m` 3-ply `allOut` (5M, m = 0.15) | 500 | 1,376,164 ± 2,338 | 1,378,800 | 1,500,240 | **100.0%** (500/500) | 87.5% | 91.96% / 2.18% | 0.611 ms/move |
| `pl975_tb2_g1_mixed_9m` Standalone 402 KB NN (2-ply) | 500 | 1,365,113 ± 4,546 | 1,377,400 | 1,498,720 | 99.2% (496/500) | 87.3% | 0% / 100% | 0.343 ms/move |
| C++ `precompute 49×2 b=20 hyper` *(production baseline)* | 100 | 1,337,530 ± 22,202 | 1,401,660 | 1,499,240 | 91.0% | 88.6% | — | 5.958 ms/move |
| `pl975_tb2_r6_5m` 3-ply `allOut` *(pre-PPI 5M baseline)* | 500 | 1,321,122 ± 2,298 | 1,323,690 | 1,450,140 | 100.0% (500/500) | 83.4% | 94.70% / 0.59% | 0.309 ms/move |
| `pl990_r2_5m` 3-ply `allOut` *(EZ-5 5M pilot)* | 1,000 | 1,134,833 ± 2,069 | 1,139,580 | 1,298,300 | 99.6% | 69.2% | 96.67% / 0.56% | 0.281 ms/move |
| `eval2ply safe` *(production 2-ply baseline)* | 2,000 | 1,091,356 ± 6,053 | 1,177,430 | 1,411,980 | 85.5% | 72.4% | — | 0.012 ms/move |

### Deferred & Follow-Up Directions
- [ ] **Step 3.3 (Optional 15M scaling probe):** 5M → 8.77M delivered +22.3k held-out lift; 15M strict-popularity scaling remains an optional follow-up.
- **Near-killscreen 30 Hz Finite-Horizon Endgame (L = 200→229 / 210→229) & Rollout-to-TB-Reentry Macro-Transitions:** Directly optimizing 29×/30× killscreen Tetris alignment (229 → 233) and eliminating NN value reads via pre-recorded post-2-piece `b''` beam-3 re-entry rollouts — subsequently built and proven in [completed_2026-12-15_macro_reentry_mdp_plan.md](completed_2026-12-15_macro_reentry_mdp_plan.md) (reaching 1,424.3k on held-out seed 700,000 on just a 500k clean core!).
- **Porting 30 Hz EZ-6 wins back to the 10 Hz mainline** (Level 18 / Level 19 / Endgame): exact ply-2 `--out-tb2=1`, 4.73× `(surface, numHoles)` Bloom speedup, NB Imitation-Rank PPI, Mixed Clean Distillation, and 2-tier clean/messy margins.
