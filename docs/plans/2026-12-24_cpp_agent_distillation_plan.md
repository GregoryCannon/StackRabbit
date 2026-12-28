# Distilling Neural Network & Closed-MDP Gains into the Production C++ Agent

**Date:** December 24, 2026  
**Status:** Phase 4 Complete & Phase 5 (`CPP-5`) Production `PRECOMPUTE` Discipline Baselines Recorded (All 10 Verification Gates & Untouched `seed = 700,000` Ship Gate Passed; Phase 3 Skipped)  
**Commit Tag Prefix:** `CPP-<phase>:` (for example, `CPP-2:`, `CPP-4:`)  
**Glossary:** Common NES Tetris, tablebase, neural network, and evaluation terms (DAS, NB, NNB, RT, TRT, MDP, TB, FH, NN, NNUE, OOD, PPI, LCB, MAE, SE, MC, `allOut`, `!fitsKey`) are defined in [shared_glossary.md](../shared_glossary.md).

**Companion References:**
- [AGENTS.md](../../AGENTS.md) — Change-scoped verification matrix, thread-safety contract, and reviewer gates.
- [engine_endpoints.md](../engine_endpoints.md) — Production C++ pipe format, `live_game_server` HTTP routes, and DAS precompute contracts.
- [mistakes_and_learnings.md](../mistakes_and_learnings.md) — Index of prior OOD, scale-mismatch, and measurement pitfalls to avoid.
- [strategic_reassessment.md](../strategic_reassessment.md) — Validation of the Advantage / Survival `(A, S)` decomposition and Option A vs. Option B takeaways.
- [time_estimation.md](../time_estimation.md) — Same-host throughput anchors and ±25% ETA accountability scoreboard.
- [completed_2026-12-15_macro_reentry_mdp_plan.md](completed_2026-12-15_macro_reentry_mdp_plan.md) — 30 Hz Level 19 Closed-MDP teacher (1,424.3k held-out).
- [2026-12-17_nnb_l18_dig_architecture_plan.md](2026-12-17_nnb_l18_dig_architecture_plan.md) — 10 Hz Level 18 NNB spatial teacher (564.1k, 99.2% Goal).
- [2026-12-22_10hz_18f_rt_improvement_plan.md](2026-12-22_10hz_18f_rt_improvement_plan.md) — 10 Hz 18-frame RT Level 19 Phase 2A Closed-MDP teacher.

### Local Terms
- **Advantage / Survival Decomposition ((A, S)):** Splitting a board's value relative to a neutral clean low stack into survival probability S(b) ∈ [0, 1] (chance of reaching neutral before topping out) and net scoring advantage A(b) (in Tetris-equivalents along the way back to neutral), combined via V(b) = max(0, λ · S(b) + A(b)) with an explicit death price λ.
- **Common Random Numbers (CRN):** Evaluating sibling candidate moves or comparative arms on identical piece-sequence streams so Monte Carlo variance cancels out in pairwise differences.
- **Rollout Policy (`fastPolicy`):** The ultra-fast sub-microsecond 1-ply evaluator run inside [playout.cpp](../../src/backend/playout.cpp) (`pickLockPlacement`) at every playout ply (roughly 150–250 calls per playout).
- **Leaf Value Network (`leafValue`):** The compact (~400 KB `fp32`, or ~100 KB `int8`-quantized) sparse-input multilayer perceptron run once per playout leaf (and on root candidate screening / zero-playout queries) to output calibrated `(S, A)` values.

---

## 1. Motivation & Core Design Decisions

Production StackRabbit ([src/backend/](../../src/backend/)) runs on public web sites via single-threaded WebAssembly ([compiledWasmRabbit.wasm](../../src/wasm/sample_client/compiledWasmRabbit.wasm), currently 11 MB) and natively via [live_game_server.cpp](../../src/backend/live_game_server.cpp) across arbitrary user tapping/rolling speeds (10 Hz through 30 Hz, plus DAS) and levels (18, 19–28, and 29 killscreen). Meanwhile, our experimental models have pulled far ahead on individual regimes:
- **10 Hz Level 19 NNB (right-well):** `tabula_rasa_pilot` `c9` (`l19_100l_s1_m_c0_c9/c9/best.pt`) scores **389.2k** at 2-ply (`k5`) and **395.6k** at 3-ply selective (and **405.6k** / 85.3% survival in its `sd1` harvest), vs. ~103k for production 1-ply NNB and 338.3k for production 200 ms *with* Next-Box.
- **10 Hz Level 18 NNB & NB:** Spatial NNB champion scores **564.1k** (99.2% Goal) and NB 15M TB+NN scores **643.5k** (+48.6k over production 200 ms).
- **30 Hz Level 19 NB:** Closed-MDP 500k + exact FH hits **1,424.3k** held-out (98.8% survival, 90.7% TRT) — +86.8k over production `precompute 49×2` (1,337.5k), and even a standalone 402 KB MLP hits **1,383.5k** (+46.0k over production).

We cannot ship multi-GB tablebases or a 14M-MAC `ConvRowTransformer` inside a browser playout loop, **but** we can distill the bulk of those gains back into `src/backend/` while fixing two long-standing structural flaws:

### Decision 1: Decouple Fast Linear `fastPolicy` from a ~400 KB Calibrated `leafValue` MLP
Inside [playout.cpp](../../src/backend/playout.cpp), `pickLockPlacement` evaluates ~25 legal moves on every ply of a 6- to 8-ply playout (~150–200 evaluations per playout), whereas leaf evaluation runs **once per playout**. That ~150×–250× call asymmetry lets us split the two jobs cleanly:

1. **Inner playout policy (`fastPolicy`):** Stays ultra-fast linear + surface lookup table (`surfaceRanksChunked`), keeping playout body speed unchanged (~5.5 µs/ply native at 180 moves/ms; ~10 µs/ply WASM at 100 moves/ms). Its linear weights are computed **once per `EvalContext`** via smooth piecewise-linear interpolation over `max5TapHeight` (`6 → 10 → 14`), adding zero runtime overhead inside the playout loop, and trained specifically with **ListNet / Q-regret move-ordering loss** against 2-ply teacher action rankings (not value MSE).
2. **Calibrated leaf & root value network (`leafValue`):** A `TinyDasNet`-style sparse-input MLP (`inDim → 256 → 64 → out`, ~400 KB `fp32` or ~100 KB `int8`, embedded as read-only `const` C++ weights with zero mutable file-scope statics so 7-thread `/precompute` remains TSan-clean).
   - Skipping zero board cells in Layer 1 brings each leaf call to ~55,000 fused multiply-adds (**3.23 µs** single-threaded native, **0.73 µs** wall-equivalent across 7 threads, and **3.33 µs** in WebAssembly with `-msimd128`, verified in Phase 0).
   - At depth 6–8 playouts, a single 424 KB `256×64 fp32` leaf call is only **~4%–10%** of total playout time — preserving full playout depth and existing `playout1..playout7` UI traces while adding raw 200-cell spatial vision at every leaf, strong `playoutLength == 0` / backup play, and better root continuation sorting before tournament Round 1 (reducing "trapped `cont#0` eliminated at Cut 1" bugs).
   - **Right-well only for `STANDARD` / `DIG`:** Uses the `c9` right-well `tabula_rasa_pilot` model and right-well TBs/NNs so all existing right-well infrastructure (`ranks_base_7`, `formatBoard`, right-well features) stays aligned. **`LINEOUT` (`max5TapHeight < 4`, e.g., 10 Hz Level 29) and `SHOULD_PLAY_PERFECT` remain strictly isolated** so right-well Tetris weights never corrupt killscreen lineout play.

### Decision 2: Replace the Arbitrary Eval Scale with Calibrated `(A, S)` Units
Currently [eval.cpp](../../src/backend/eval.cpp) and [params.hpp](../../src/backend/params.hpp) use an arbitrary scale (`deathCoef = -2000`, `tetrisCoef = +50`, `burnCoef = -9 / -15 / -30` in `STANDARD` vs. `-1` in `DIG`) that has no physical meaning for web users, breaks Bellman additivity across playout depths, and requires [playout.cpp](../../src/backend/playout.cpp#L111-L118) to hack `aiMode` overrides at playout leaves.

`leafValue` instead predicts two physically meaningful, bounded quantities (optionally with tiny 7-row factored `prevPiece` delta heads — ~450 extra parameters, negligible FLOPs — to capture NES 1/28 repeat suppression):
- **$S(b) \in [0, 1]$ (sigmoid):** Probability of recovering to a safe neutral clean low stack (`0 holes`, `maxHeight <= neutralMaxH(max5TapHeight)`) before topping out.
- **$A(b)$ (in Tetris-equivalents, where 1.0 = one 4-line Tetris):** Expected net scoring advantage / burn debt relative to an empty neutral board along the way back to neutral.

At runtime, board value combines via:
$$V(b) = \max\!\left(0,\; \lambda \cdot S(b) + A(b)\right)$$
- **Meaningful playout returns:** Intermediate playout clears add exact net Tetris-equivalent reward (`R(lc) - (ρ / 4) · lc`, where `ρ` is the regime's equilibrium Tetris-equivalents per 4 lines so clean neutral play is zero-drift); a mid-playout top-out returns `0` continuation; a surviving leaf adds $V(b_{\text{leaf}})$. Every `RATE_MOVE` and `GET_TOP_MOVES` delta now translates directly into expected Tetrises (or expected NES points at the current level multiplier), and we can expose `survivalProb` and `advantageTeq` alongside the scalar score for public sites (user confirmed downstream thresholds are easy to port and worth updating).
- **Unified `SAFE / AGGRO / HYPER` & `STANDARD / DIG`:** Aggression modes and remaining-line pressure map cleanly to the death price $\lambda$ (higher $\lambda$ for `SAFE` / early game, lower $\lambda$ for `AGGRO` / `HYPER` / approaching line 230 killscreen), eliminating the `STANDARD` vs. `DIG` value cliff completely.
- **Lockstep rescaling of scale-sensitive engine constants:** External outputs use **raw Tetris-equivalents (`Teq`) anchored to `rootLevel`** (matching all tablebase and NN models; 1.00 = one Tetris at `rootLevel`, intermediate levelup clears priced as `nesPoints(lc, postLevel) / (1200 × (rootLevel + 1)) - (ρ / 4) · lc`, `λ` anchored to `rootLevel`/`rootLines`, and leaf evaluated at the leaf's actual post-transition `PieceRangeContext`). `RATE_MOVE` and `GET_TOP_MOVES` will also expose `survivalChance` and `advantageTeq`. In Phase 4, we will rescale in lockstep:
  - `SHIFT_INPUT_COST`, `ROT_INPUT_COST`, `COMBINED_SHIFT_ROT_INPUT_COST`, and `roundForConsumer` (e.g., `%.3f` so 0.001–0.003 Teq input tiebreaks are preserved cleanly) in [precompute.cpp](../../src/backend/precompute.cpp#L179-L181).
  - `thirdPieceDasPenalty` and `MAP_OFFSET` in [high_level_search.cpp](../../src/backend/high_level_search.cpp#L687-L693).
  - `INTERMEDIATE_EVAL_TIEBREAK_WEIGHT` and `INTERMEDIATE_EVAL_TIEBREAK_FLOOR` in [config.hpp](../../src/backend/config.hpp#L69-L70).
  - `KILLSCREEN_PENALTY` and `deathCoef` in [params.hpp](../../src/backend/params.hpp#L114).
  - Widen `scoreBuffer[10]` in [formatting.hpp](../../src/backend/formatting.hpp#L179-L181) (currently truncates values ≥ 1,000,000.00).

### Decision 3: Unified Cross-Speed Conditioning via Physics-Relative Clearance Features & 3 Evenly Spaced Anchors
Exact `PieceRangeContext` ceilings from [piece_ranges.cpp](../../src/backend/piece_ranges.cpp) show that our existing local right-well teachers already form **three evenly spaced anchors (`max5TapHeight = 6, 10, 14`)** covering the entire non-lineout spectrum:

| Regime | Gravity | `max5TapHeight` | `max4TapHeight` | Local Right-Well Teacher Verified on Disk |
|---|---:|---:|---:|---|
| **10 Hz L19** *(identical ceilings to **20 Hz L29**)* | 2 *(1)* | **6** | **9** | **Primary NNB:** `experimental/tabula_rasa_pilot/runs/l19_100l_s1_m_c0_c9/c9/best.pt` (389.2k 2-ply `k5` / 395.6k 3-ply; verified strict load, 854,424 params) + already-harvested `l19_100l_sd1_2ply_c0_c9/c9/harvest_data.npz` (78,003 2-ply `k5` decisions / 1.75M candidates).<br>**Secondary NB cross-check:** `experimental/das_tablebase/data/rt18/phase2/rt18_closed_1p5m_p0_opt2_m005.tb.bin`. |
| **12 Hz L19** | 2 | **8** | **11** | Interior interpolation + Phase 3 Gen-1 self-distillation. |
| **10 Hz L18** *(identical ceilings to **15 Hz L19** & **30 Hz L29**)* | 3 *(2, 1)* | **10** | **12** | **Primary NNB:** `experimental/das_tablebase/data/l18_nnb/dig_arch_lab/tb_spatial_g980_v3_m250.nnb.tb.bin` + `conv_row_M_universal_g980_v3.pt` (564.1k, 99.2% Goal).<br>**Secondary NB cross-check:** `experimental/das_tablebase/data/l18/dec3_18stat_nb_g975_15m.tb.bin` + `dec3_18stat_nb_g975_15m_d10.nn.bin` (643.5k). |
| **20 Hz L19** | 2 | **12** | **14** | Interior interpolation + Phase 3 Gen-1 self-distillation. |
| **30 Hz L19** | 2 | **14** | **15** | **Primary:** `experimental/das_tablebase/data/l19_30hz/macro_500k/clean_500k_v2_opt2_m14_m05.tb.bin` (Closed-MDP 500k, 1,424.3k) + `pl975_tb2_g2_9m.tb.bin` + `pl975_tb2_g2_mixed_nonfits_9m.nn.bin` (8.77M TB + 402 KB NN). |

**Physics-relative feature vector for `leafValue` (~355 inputs):**
Rather than feeding hardcoded 10 Hz accessibility thresholds (as `nnue_20row.hpp` v3 currently does), `leafValue` consumes:
1. **200 raw binary board cells** (`0..199`, sparse zero-skipping in Layer 1).
2. **Board geometry & dig features** (~130 features adapted from [nnue_20row.hpp](../../experimental/das_tablebase/nnue_20row.hpp#L44-L112)): column heights, per-column holes, row fill fractions, true sealed holes vs. open overhangs, hole weight / burial depth per column, hole-weight row mask, hole cap rows/counts, cover-row fill fractions, diagonal misaligned holes (`|dc| = 1, 2`), adjacent column diffs, well depths, flat-spot count, clean Tetris-ready row count (`0..16`), and center peak height (`max(h[3..6])`).
3. **Exact `PieceRangeContext` clearance margins (~25 dynamic features):**
   - Per-column signed clearance headroom `clamp(maxAccessibleLeft5Surface[c] - h[c], -6, 8) / 8` for columns 0..6 and `clamp(maxAccessibleRightSurface[c] - h[c], -6, 8) / 8` for columns 5..9.
   - Minimum left-5 clearance, minimum right-4 clearance, flat-L left clearance margin, blocked-column counts, and max excess above left/right ceilings.
   - Regime descriptors: `max5TapHeight / 20`, `max4TapHeight / 20`, `1.0 / gravity` (captures tuck timing ease at gravity 3 vs. 2 vs. 1), and `maxAccessibleLeft5Surface[0] / 20` vs. `maxAccessibleRightSurface[9] / 20` (distinguishes non-uniform DAS timelines).

**Why we unify teacher targets via stop-at-neutral `(A, S)` CRN rollouts (never raw scalar pooling):**
`c9/best.pt` outputs undiscounted 100-line remaining score (`score_unit = 24,000`), `l18_nnb` outputs γ = 0.980 Tetris-equivalents, and `l19_30hz` outputs γ = 0.975 Tetris-equivalents. Furthermore, `l19_100l_sd1_2ply_c0_c9`'s OOD audit revealed that raw `c9` over-predicts synthetic spires (`spire_H18 = 9.35`). Running short stop-at-neutral CRN rollouts under each regime's strong teacher policy (querying `c9` at a fixed early line count such as `lines = 10` well away from the 100-line cap, verified for horizon invariance in Phase 0) solves **both** issues at once:
1. Every regime produces `(S, A)` targets in the **exact same physical units**.
2. Synthetic tall slabs, spires, and extreme crisis wrecks get **ground-truth realized survival (`S ≈ 0`)** instead of inheriting any teacher OOD hallucination.

---

## 2. Disjoint Seed Map, Safety Invariants & Upfront Controls

### Non-Negotiable Constraints
- **Production `src/` remains frozen through Phase 3:** All new training, harvesting, evaluation, and A/B harnesses live strictly under `experimental/cpp_distill/` until Phase 4 explicit user approval.
- **No `LockPlacement` widening:** Never add feature data to `LockPlacement` ([AGENTS.md](../../AGENTS.md)).
- **Thread-safety contract:** All embedded `leafValue` and `fastPolicy` weights must be immutable `const` data with zero mutable file-scope statics (`npm run precompute_static_lint` and `npm run precompute_tsan` must pass with 0 warnings).
- **Mandatory OOD monotonicity gate across all 5 mobility points (`max5TapHeight ∈ {6, 8, 10, 12, 14}`):** Every trained `leafValue` candidate must pass `S(empty) > S(clean_H8) > S(clean_H12) > S(clean_H14) > S(clean_H16) ≈ 0`, `S(3hole_H12) < S(clean_H12)`, and `S(spire_H18) ≈ 0` at every speed before benchmarking or integration.
- **Upfront 2×2 causal ablation (no confounded verdicts):** Before moving from Phase 2 to Phase 3 (or Phase 3 to Phase 4), run a paired 2×2 factorial matrix across `(Old fastEval Policy vs. New fastPolicy) × (Old fastEval Leaf vs. New leafValue MLP)` plus a playout-depth sweep (`playoutLength ∈ {0, 2, 4, 6, 8}`) so we know the exact contribution of each component.
- **Mandatory 3-reviewer gate & 1% Rule 5 timing slices:** Every non-trivial harvester, trainer, or C++ runtime integration passes compilation (`-Wall -Wextra -Werror`), unit tests, a 1% timing slice before multi-hour compute, and the 3-reviewer panel (**Logic**, **Perf & Scale**, **Readability**).

### Disjoint Seed Map & Exclusion Contract
All training datasets enforce `RowsOnlyKey` exclusion against held-out Dig Suites, validation sets, and `src/benchmark/data/*.jsonl` positions.

| Purpose | Seed Range | Notes |
|---|---|---|
| Phase 1 anchor teacher harvests (`max5 ∈ {6, 10, 14}`) | 120,000,000 – 129,999,999 | Training + OOD/tall-slab CRN rollouts |
| Phase 3 Gen-1 self-distillation (`max5 ∈ {8, 12}` + L29 + on-policy) | 130,000,000 – 139,999,999 | Intermediate speeds, killscreen, & on-policy refresh |
| Offline validation & hyperparameter tuning | 140,000,000 – 144,999,999 | Disjoint from all training seeds |
| **Primary Paired Gameplay Validation** | **30,000,000** (and **91,000,000** for `tabula_rasa_pilot` parity) | Paired full-game A/B across all speeds/levels |
| **Final Held-Out Ship Gate (Untouched until Phase 4)** | **700,000** | Strictly untouched during training and tuning |

---

## 3. Phased Execution Roadmap (JIT Checklist)

### Phase 0: Cheap Diagnostics, Baselines & Micro-Benchmarks *(Execute First — ~1–2 Hours, Zero `src/` Edits)*
**Goal:** Establish exact ground-truth baselines, verify `c9/best.pt` inference & horizon invariance, measure real native and WASM `-msimd128` leaf MLP latency, and test whether `ranks_base_7` is worth re-baking.

- [x] **Step 0.1 — `c9/best.pt` Local Parity Check (~2 minutes):**
  - Verified `c9/best.pt` (`experimental/cpp_distill/verify_c9_parity.py`) loads with `strict=True` (854,424 parameters) into local `ConvRowTransformer` without modifying `experimental/dig_arch_lab/models.py` and runs cleanly via `selfplay_env.cpp` on Apple M5 MPS.
  - 200-game 1-ply check (`seed = 91,000,000`): mean **340,384** / median **361,200** / survival **68.0%** / TRT **52.97%** (vs. recorded `343,350` / `366,000` / `70.0%` / `53.31%` — minor cross-device fp32 tiebreak drift on a few 1-ply moves).
  - **Key stationary-query catch:** Evaluating afterstates at a fixed line count without adding `linesCleared` distorts burn pricing because `rem` fails to decrement; when querying `c9` stationary (anchored at `parentLines = 20`, well below line 60 where mod-4 and endgame risk stay flat), always pass `childLines = parentLines + linesCleared`.
- [x] **Step 0.2 — Native & WASM Leaf-MLP Micro-Benchmark (~15 minutes):**
  - Built and ran `experimental/cpp_distill/bench_leaf_mlp.cpp` (`355` physics-relative features → `256×64` and `192×64`, `fp32` vs. `int8`) natively on Apple M5 (10 cores, 16 GB) and in Emscripten 6.0.9 WASM on Node v26.15.0 (`-O3` scalar vs. `-O3 -msimd128`).
  - **Locked `256×64 fp32` + WASM `-msimd128`:** Feature extraction takes **0.20 µs** native / **0.32 µs** WASM SIMD128; full `256×64 fp32` (424.3 KB) takes **3.23 µs/board** single-threaded native (**0.73 µs** wall-equivalent across 7 threads = **1.37M boards/second**) and **3.33 µs/board** (**300.6k boards/second**) in WASM SIMD128 (10.13 µs scalar WASM). That is only **~4%–10%** of a depth-6 to depth-8 playout (~33–44 µs native, ~60–80 µs WASM), and `fp32` is faster than `int8` dequantization in WASM with zero quantization loss.
- [x] **Step 0.3 — Audit Existing `ranks_base_7.cpp` Surface Table (~15 minutes):**
  - Built and ran `experimental/cpp_distill/audit_ranks_base7.cpp` against 30 Hz L19 Closed-MDP (500k), 10 Hz L18 NNB Spatial TB (5M), and 10 Hz L19 18f RT Closed-MDP (1.5M) across equal-height Tetris-ready strata and 1-ply equal-height clean sibling decisions.
  - **Key finding:** `surfaceRanksChunked` correlates well at 30 Hz low height (Spearman **0.857**), drops to **0.740 / 0.695** at 30 Hz mid/high height, and collapses at 10 Hz L19 (**0.323** mid height, **0.047** high height; 0.178 on shared avgH ≈ 6 shapes!) because it systematically **prefers right-high stacks** (`h = [5..7, ..., 9..10|0]`: 96–99th percentile in `ranks_base_7`, 0.6–3.3rd percentile in all 3 TBs!) and **penalizes left-high slopes** (`h = [9..11, 9..11, 5..7, ..., 4..5|0]`: 4–9th percentile in `ranks_base_7`, 94–98th percentile in all 3 TBs!).
  - **Architectural takeaway:** Keep `ranks_base_7` in `fastPolicy` as a fast local-fit feature (down-weighted at high stack / low `max5TapHeight`), while adding explicit left-to-right slope, center height, and continuous clearance-margin features — and consider re-baking `ranks_base_7` only as an optional Phase 2 ablation if linear slope features don't already absorb the bias.
- [x] **Step 0.4 — Production C++ Multi-Regime Baseline Harness (~30 minutes):**
  - Built and ran `experimental/cpp_distill/bench_cpp_agent.cpp` across all 11 speed/level regimes (`seed = 30,000,000`, 200 games each for `eval0` and `fast49`, 20-game timing/score slice for `tmt6`), plus `npm run speed_benchmark` (**5.75 ms** mean across 23 cases) and `npm run benchmark_run_agent -- GET_MOVE 49 2 20 hard`. Full baseline table logged in Section 4 below.
  - **Striking baseline finding:** Moving from `fast49` (depth 2) to `tmt6` (depth 6) raises survival toward 90–100% **but drops TRT by 2.4–4.8 percentage points and actually lowers mean score on 30 Hz L19 (1,328.0k → 1,320.6k), 10 Hz L18 NB (622.1k → 609.3k), and 10 Hz 18 → 29 (1,121.2k → 1,086.6k)** — a direct symptom of uncalibrated `deathCoef = -2000` (40 Tetrises!) combined with LCB pessimism on depth-6 1-ply playout deaths.
- [x] **Step 0.5 — Lock Output Scale Contract for Public Sites:**
  - **Locked (user approved):** External scalar eval is **raw `Teq`** (Tetris-equivalents anchored to `rootLevel`, consistent with all tablebase and NN models), with `RATE_MOVE` and `GET_TOP_MOVES` also exposing **`survivalChance`** and **`advantageTeq`**. Levelup clears inside playouts are priced relative to `rootLevel`, `λ` stays root-anchored (smoothly tapering toward line 230 when `lineoutAt29`), and `leafValue` evaluates the leaf under its actual post-transition `PieceRangeContext`.

---

### Phase 1: Unified Multi-Regime Teacher Dataset in Common `(A, S)` Units *(Detail Upon Phase 0 Completion)*
**Goal:** Build one clean, leak-free training and offline validation dataset spanning all three anchor mobilities (`max5TapHeight = 6, 10, 14`) with both calibrated `(S, A)` value targets and 2-ply teacher sibling Q-rankings.

- [x] **Step 1.1 — Define Neutral Stopping Sets & Verify `(A, S)` Equilibrium Consistency:**
  - Verified clean flat open-well neutral sets $\mathcal{N}_r = \{\text{numHoles} = 0,\; h[9] = 0,\; \max(h[0..8]) \le H^{\text{neut}}_r,\; \max_{0 \le c \le 7}|h[c+1] - h[c]| \le 2\}$ across all three anchors (`H_neut = 4 / 5 / 8`, `rho_emp = 0.5534 / 0.7560 / 0.8507` Teq/4L for `max5 = 6 / 10 / 14`).
  - Confirmed near-zero boundary discontinuity on every anchor (`S_rollout = 1.0000 / 0.9976 / 0.9969`, mean `A` bias `−0.0128 / −0.0011 / +0.0365` Teq) and strong correlation with native teacher values (`Spearman = 0.942 / 0.924 / 0.964`, `Pearson = 0.980 / 0.956 / 0.923` at $\lambda = V_0$). Confirmed `ConvRowM v3` + 5M TB is dramatically stronger than C++ `mixedpolish_g980_g1.nn.bin` on Anchor 2 dig boards (`3hole_H10` survival 93.8% vs. 21.9%). Full table logged in Section 4.
- [x] **Step 1.2 — Harvest `(A, S)` Value + 2-Ply Q-Rank Datasets (1% Timing Slice First):**
  - Built and unit-tested `experimental/cpp_distill/{distill_common.hpp,distill_env_lib.cpp,harvest_anchor30hz.cpp,harvest_anchors_py.py,test_distill_harvester.cpp,test_distill_py.py}` (`-Wall -Wextra -Werror`, 5,239 repo exclusion keys across all 13 Dig Suites, 5 benchmark JSONLs, and 11 non-empty OOD probes).
  - Passed 3-reviewer initial panel + 2 fresh independent audits (resolving all HIGH/MEDIUM findings including SplitMix64 Weyl-stride trial seeding, `fp32` `FactoredNnbHead`, Wave 2 full-range striding, spawn-collision `aliveMask` gating, and strict 6-file cross-anchor `val → train` exclusion).
  - Ran 1% Rule 5 timing slice (42 s → 42 min projected) and completed full harvest in **42.9 minutes** (+2.2% Merit on [time_estimation.md](../time_estimation.md)): **52,000** training boards + **2,500** (`K = 32`) val boards + **69,496** training decisions (1.59M candidates) + **5,000** val decisions (115k candidates) in `build/cpp_distill/data/phase1/`.
- [x] **Step 1.3 — Data Balance & Sanity Audit:**
  - Verified (`experimental/cpp_distill/audit_phase1_data.py`): **0 repo leaks**, **0 cross-anchor val→train leaks** across 116,759 unique val boards, 100% finite valid targets, rich near-death (`S < 0.5`: 14.9%–18.4% across all 3 anchors) and dig coverage (`hole >= 1`: 47.8%–50.1%). Full audit table logged in Section 4.

---

### Phase 2: Train & Gate Gen-1 `leafValue` MLP + Speed-Conditioned Linear `fastPolicy`
**Goal:** Train the first unified cross-speed C++ models and prove decisive full-game improvements on all three anchor regimes *and* zero-shot interpolation on unseen intermediate speeds.

- [x] **Step 2.1 — Train `leafValue_1` (~400 KB `256×64` Physics-Relative `(S, A)` MLP):**
  - Built single-source-of-truth C++ model & sparse bitmask extractor (`experimental/cpp_distill/leaf_value_model.hpp`, `leaf_features_lib.cpp`, `340 → 256 → 64 → 16 fp32`, 409.3 KB `SRLV0001`, pre-folded 8-slot Layer 3, zero mutable statics) and MPS trainer (`experimental/cpp_distill/train_leaf_value.py`).
  - Trained on combined `(max5 = 6, 10, 14)` dataset (+ 800 genuine CRN-labeled probe-disjoint 30 Hz empty-wing spires via `harvest_a14_spires.cpp`) with `BCE + 2×Brier` on $S(b)$, unconditional Huber on $A(b)$ (`w_S = 5.0, w_A = 4.0`, keeping $S$ and $A$ completely independent so doomed boards can still score desperation Tetrises/burns), quadratic dead-weighted factored `prevPiece` delta regularization (`delta_reg = 0.5`), ListNet Boltzmann Q-ranking (`w_rank = 0.6`), and EMA (`0.995`).
  - **Mandatory 5-Speed OOD Gate PASSED 100%** across `max5 = 6, 8, 10, 12, 14` (including all 7 factored `prevPiece` heads, per-regime `λ` dead-stack `V` caps, and cross-speed monotonicity; `spire_H18` `S = 0.000, p7V = 0.01–0.04`; `clean_H18` `S = 0.000, p7V = 0.02`), with C++ ↔ PyTorch parity `2.38e-7` (`S`) / `1.43e-6` (`A`). Passed 3-reviewer initial panel + 2 fresh independent audits.
- [x] **Step 2.2 — Train Speed-Conditioned Linear `fastPolicy_1`:**
  - Built single-source-of-truth 56-feature ultra-fast linear rollout policy (`experimental/cpp_distill/fast_policy_model.hpp`, `fast_policy_lib.cpp`, `train_fast_policy.py`, 704 bytes `SRFP0001`): zero-hole fast path, zero hot-path divisions (`kRankLowPenLut`, `kInvRowScaleLut`, precomputed `invScareH`), explicit left-to-right slope / right-high features, exact `PieceRangeContext` clearance margins, unified dig/burial features, 4 O(1) spawn-zone occupancy features, and `RowT` template reading `GameState::board` with zero copy and zero `LockPlacement` widening.
  - Trained in 4.7 seconds on CPU via pure ListNet KL (zero oracle terminal skew) with smoothness regularization across `max5 ∈ {6, 10, 14}`: beat production `fastEval` on held-out 2-ply decisions across all 3 anchors by **+7.90% / +8.20% / +4.05% Top-1** and **−53.5% / −47.9% / −35.2% Mean Q-Regret**, with 5-speed C++ ↔ PyTorch parity `1.43e-6`. Passed 3-reviewer initial panel + fresh independent audit (0 HIGH, 0 MEDIUM).
- [x] **Step 2.3 — Upfront 2×2 Factorial Ablation, Depth Sweep & $\lambda$ Calibration:**
  - Built and audited `experimental/cpp_distill/bench_distill_ablation.cpp` (passed Logic & Bellman review + fresh independent audit: 0 HIGH, 0 MEDIUM; exact ply-1 + ply-2 non-linear clear pricing, unified `firstPlacement`-grouped tournament, strict `LINEOUT` L28 isolation across line 230).
  - Ran full paired `seed = 30,000,000` suite: `eval0` (200 games × all 11 regimes), full 2×2 factorial `fast49` (100 games × 5 anchors), monotone sign-constrained `fastPolicy_1` + `--screen-cap=80` latency optimization, `λ` calibration (`0.70 / 1.00 / 1.35`), unseen-speed `fast49` (100 games × 6 unseen/levelup regimes), and depth sweep (`d4, d6, d8, tmt3, tmt6`).
  - **Decision Gate 2 — PASSED DECISIVELY:** Gen-1 (`both`, depth 2–3) crushed production across all 11 regimes — anchors **and** all 6 unseen speeds/killscreen/18→29 (100% goal on all 5 unseen speeds; `30 Hz L19`: **1,380.5k**; `10 Hz L18 NB`: **639.7k**; `10 Hz L19 NNB`: **365.7k**; `10 Hz 18→29`: **1,201.4k**). Also discovered a key depth-scaling law: with calibrated infinite-horizon `leafValue_1`, optimal playout depth is **depth 2–3** (`fast49` / `tmt3`), whereas depth 6–8 loses 30k–40k due to 1-ply rollout-policy cowardice. Full tables logged in Section 4.

---

### Phase 3: Gen-1 Self-Distillation Across Intermediate Speeds, Killscreen & On-Policy States *(Skipped — Frozen `leafValue_1` + Pure Expectimax Already Cleared All Targets)*
**Goal:** Close any interpolation error on unseen speeds (12 Hz, 20 Hz, 20 Hz L29, 30 Hz L29), ground `leafValue` on Gen-1's *own* on-policy state distribution, and sharpen `fastPolicy_2`.

*(Decision: Skipped with user agreement after Phase 2 Step 2.4 proved that pure `leafValue_1` deduplicated exact expectimax eliminates `fastPolicy` completely, achieves 98–100% survival and +19k to +69k gains across all unseen speeds zero-shot, and breaks 1,000k+ on full 10 Hz 18 → 29 NNB without needing a Gen-2 retrain.)*

---

### Phase 4: Production `src/backend/` Integration, Verification & Untouched Held-Out Ship Gate
**Goal:** Port `leafValue_1` and pure deduplicated exact expectimax (`exp1`–`exp4`) cleanly into `src/backend/`, preserve all wire contracts (with intentional documented Teq scale migration and flat `survivalChance` / `advantageTeq` fields), and pass the full verification matrix plus the untouched held-out ship gate (`seed = 700,000`).

- [x] **Step 4.1 — Production Code Port:**
  - Exported immutable read-only `leafValue_1` weights via `experimental/cpp_distill/export_leaf_weights_hpp.py` to [src/data/leaf_value_1_weights.hpp](../../src/data/leaf_value_1_weights.hpp) (409.3 KiB `.rodata`, pre-folded Layer-3 heads, zero runtime initialization, zero mutable statics) and added portable sparse+dense MLP inference in [src/backend/leaf_value.hpp](../../src/backend/leaf_value.hpp) / [src/backend/leaf_value.cpp](../../src/backend/leaf_value.cpp).
  - Implemented pure `leafValue_1` deduplicated exact expectimax (`Stages 0–4`, flat intrusive Stage-0 hash dedup, lossless extended `Exp1MemoEntry` transposition table staying active across Stages 2–4, top-down stage monotonicity preservation, lock-free stack-local 7-thread `runSevenSlices` with RAII thread join guard, calibrated `computeProductionLambda` with NB flat 7.0 and NNB L18 = 25 / L19 = 14, `clearRewardTeq` post-230 fix, and step-0-memoized `buildLeafPreviewPlayouts` for `GET_TOP_MOVES`) in [src/backend/expectimax_search.hpp](../../src/backend/expectimax_search.hpp) / [src/backend/expectimax_search.cpp](../../src/backend/expectimax_search.cpp).
  - Wired into `playOneMove`, `rateMove`, `getTopMoveList`, `getLockValueLookup*`, `getLockValueLookupNoNextBoxWithFirstMoves` (7-thread native NNB `/precompute`), `getDasPenaltyMapsWithFirstMoves`, and `runPrecomputeBackup` while keeping `LINEOUT` and `SHOULD_PLAY_PERFECT` strictly isolated on legacy `fastEval` + playouts and `LockPlacement` untouched.
  - Added flat sibling `survivalChance` and `advantageTeq` JSON fields to `GET_TOP_MOVES`, `GET_TOP_MOVES_HYBRID`, and `RATE_MOVE` in [src/backend/formatting.hpp](../../src/backend/formatting.hpp); rescaled input costs (`TEQ_INPUT_COST_SCALE = 1/200`) and `thirdPieceDasPenalty` (−0.007 Teq/charge) with 4-decimal formatting in Teq mode; enabled `-msimd128` in WASM builds (`package.json`, `.github/workflows/wasm.yml`); and retired `GET_MOVE_AB_TEST` / `/get-move-ab-test`.
- [x] **Step 4.2 — Full Verification Matrix & Mandatory Reviewer Code Gates:**
  - Completed mandatory 3-reviewer code panel (**Logic** `a266b010`, **Perf & Scale** `70ff483a`, **Readability** `00e87fa9`) — fixed all HIGH, MEDIUM, and minor LOW findings — followed by a **fresh independent re-review** (`d60ff3be`: 0 HIGH, 2 MEDIUM, 3 LOW; all resolved).
  - Passed all 10 verification checks in [AGENTS.md](../../AGENTS.md): `npm run format_cpp`, `-Wall -Wextra -Werror` native & Emscripten SIMD128 compile, `npm run precompute_static_lint` (0 warnings across 13 audited files), `npm run cpp_test_unit` (94/94 test cases, 134,935/134,935 assertions), `npm run fuzz_verify_sequences` (2,783/2,783), `npm run precompute_verify` (re-baselined 3,457/3,457 byte-identical), `npm run precompute_tsan` (6/6 + timed NB/NNB, 0 TSan warnings), `npm run live_server_check`, `npm run wasm_build` (`f32x4` SIMD128 verified), and `npm run speed_benchmark` (17.52 ms mean across 23 cases).
- [x] **Step 4.3 — Final Untouched Held-Out Gate (`seed = 700,000`):**
  - Built and ran paired production ship-gate harness (`experimental/cpp_distill/bench_prod_ship_gate.cpp`) comparing committed `HEAD` (`2fa4db7` `tmt6`) against the compiled Phase 4 `src/backend/` engine across 9 regimes (100 paired games per regime for `exp2`, plus 100-game `exp3` on 10 Hz L19 NNB & 18 → 29 NNB and 30-game 7-thread NNB `/precompute` `exp4` on 10 Hz 18 → 29 NNB). Full results logged in Section 4 below.

---

## 4. Phase Results & Experiment Log

*(Recorded inline as each phase completes.)*

### Phase 0 Results (Completed December 24, 2026 — Apple M5, 10 Cores, 16 GB RAM)

#### Step 0.2 — Leaf-MLP Micro-Benchmark (`bench_leaf_mlp.cpp`, 355 Physics-Relative Inputs)

| Architecture | Weight Size | Native 1-Thread | Native 7-Thread (Wall-Equiv) | WASM Scalar (`-O3`) | WASM SIMD128 (`-O3 -msimd128`) |
|---|---:|---:|---:|---:|---:|
| Feature extract only | — | 0.20 µs | — | 0.34 µs | 0.32 µs |
| **`256×64 fp32` *(locked)*** | **424.3 KB** | **3.23 µs** (310k/s) | **0.73 µs** (1.37M/s) | 10.13 µs (98.8k/s) | **3.33 µs** (300.6k/s) |
| `256×64 int8` (MAE 0.0021) | 112.5 KB | 3.05 µs (328k/s) | 0.64 µs (1.57M/s) | 12.14 µs (82.4k/s) | 3.92 µs (255.3k/s) |
| `192×64 fp32` | 319.3 KB | 2.70 µs (370k/s) | 0.64 µs (1.57M/s) | 7.56 µs (132.3k/s) | 2.54 µs (393.2k/s) |
| `192×64 int8` | 85.8 KB | 4.23 µs (237k/s) | 0.79 µs (1.27M/s) | 9.06 µs (110.4k/s) | 3.01 µs (332.0k/s) |

#### Step 0.3 — `ranks_base_7` Surface Table Audit (`audit_ranks_base7.cpp`)

| Teacher Regime | Low Height (`avgH` 4–5) Spearman | Mid Height (`avgH` 6–7) Spearman | High Height (`avgH` 8–9) Spearman | Clean Sibling Top-1 (`rateSurface` / `fastEval`) | Clean Sibling Regret (`rateSurface` / `fastEval` / Random) |
|---|---:|---:|---:|---:|---:|
| **30 Hz L19 Closed-MDP (`max5 = 14`)** | **0.8568** | 0.7397 | 0.6952 | 74.1% / 75.4% | 0.0059 / 0.0046 / 0.0454 Teq |
| **10 Hz L18 NNB Spatial (`max5 = 10`)** | 0.8046 | 0.6950 | 0.5463 | 63.9% / 70.0% | 0.0535 / 0.0255 / 0.2057 Teq |
| **10 Hz L19 RT Closed-MDP (`max5 = 6`)** | 0.6763 | **0.3228** | **0.0474** | 59.9% / 70.2% | 0.0519 / 0.0236 / 0.1307 Teq |

Cross-regime Spearman on shared `avgH ≈ 6` clean shapes: `30 Hz L19` vs. `10 Hz L18 NNB` = 0.7566 (28,437 shapes), `10 Hz L18` vs. `10 Hz L19` = 0.7984 (57,656 shapes), `30 Hz L19` vs. `10 Hz L19` = 0.5565 (24,263 shapes; vs. `ranks_base_7`: 0.7966 for 30 Hz vs. **0.1775** for 10 Hz L19).

#### Step 0.4 — Production C++ Multi-Regime Baselines (`bench_cpp_agent.cpp`, `seed = 30,000,000`, `AGGRO`)

| Regime | `eval0` (200 games, 0 playouts) | `fast49` (200 games, 49 × depth 2, breadth 20) | `tmt6` (20 games, 1,200 × depth 6 tournament) |
|---|---|---|---|
| **10 Hz L19 NNB (`0 → 100`)** | 110,270 ± 7,188 (4.0% goal, 50.8% TRT) | 246,196 ± 9,797 (38.5% goal, 54.2% TRT, 13.3 ms/move) | 333,200 ± 22,390 (65.0% goal, 54.5% TRT, 44.9 ms/move) |
| **10 Hz L19 NB (`0 → 100`)** | 315,548 ± 10,925 (54.0% goal, 63.1% TRT) | 412,280 ± 6,861 (88.0% goal, 67.6% TRT, 9.6 ms/move) | 424,740 ± 8,575 (100.0% goal, 64.2% TRT, 68.7 ms/move) |
| **10 Hz L18 NNB (`0 → 130`)** | 218,485 ± 12,745 (13.0% goal, 62.2% TRT) | 459,682 ± 12,272 (70.5% goal, 68.0% TRT, 7.9 ms/move) | 550,620 ± 11,709 (100.0% goal, 68.8% TRT, 45.9 ms/move) |
| **10 Hz L18 NB (`0 → 130`)** | 541,559 ± 10,709 (82.5% goal, 75.9% TRT) | 622,087 ± 4,073 (99.0% goal, 80.2% TRT, 8.5 ms/move) | 609,273 ± 10,593 (100.0% goal, 77.8% TRT, 101.5 ms/move) |
| **12 Hz L19 NB (`0 → 100`)** | 393,418 ± 9,562 (73.0% goal, 70.8% TRT) | 458,134 ± 6,709 (93.0% goal, 74.6% TRT, 8.7 ms/move) | 472,500 ± 6,733 (100.0% goal, 73.6% TRT, 68.4 ms/move) |
| **15 Hz L19 NB (`0 → 100`)** | 450,744 ± 8,057 (86.0% goal, 76.0% TRT) | 503,372 ± 3,520 (99.5% goal, 80.0% TRT, 8.5 ms/move) | 495,600 ± 9,809 (100.0% goal, 78.0% TRT, 68.8 ms/move) |
| **20 Hz L19 NB (`0 → 100`)** | 487,168 ± 7,192 (91.5% goal, 80.7% TRT) | 520,636 ± 3,445 (99.5% goal, 83.5% TRT) | 529,960 ± 7,581 (100.0% goal, 85.1% TRT, 77.7 ms/move) |
| **30 Hz L19 NB (`full19`)** | 1,188,491 ± 22,404 (81.5% goal, 82.6% TRT) | 1,328,048 ± 13,021 (96.0% goal, 86.4% TRT, 7.7 ms/move) | 1,320,615 ± 15,778 (100.0% goal, 83.5% TRT, 78.0 ms/move) |
| **20 Hz L29 NB (`0 → 100`)** | 473,322 ± 16,388 (54.0% goal, 63.1% TRT) | 618,420 ± 10,291 (88.0% goal, 67.6% TRT, 8.4 ms/move) | 637,110 ± 12,863 (100.0% goal, 64.2% TRT, 85.9 ms/move) |
| **30 Hz L29 NB (`0 → 100`)** | 676,116 ± 12,085 (86.0% goal, 76.0% TRT) | 755,058 ± 5,279 (99.5% goal, 80.0% TRT, 8.3 ms/move) | 743,400 ± 14,713 (100.0% goal, 78.0% TRT, 88.5 ms/move) |
| **10 Hz 18 → 29 (`0 → 230`)** | 847,280 ± 23,754 (42.5% goal, 71.2% TRT) | 1,121,166 ± 11,682 (83.5% goal, 74.9% TRT, 9.1 ms/move) | 1,086,631 ± 26,976 (90.0% goal, 70.1% TRT, 87.3 ms/move) |

Reference `npm run speed_benchmark`: **5.75 ms** mean across 23 cases (fastest 1.25 ms, slowest 9.18 ms).  
Reference `npm run benchmark_run_agent -- GET_MOVE 49 2 20 hard` (200 positions): **56.0% match rate** (`level18` = 53.0%, `level19` = 59.0%), 37 inaccuracies / 14 mistakes / 37 blunders, median nonzero delta 5.57, mean delta 23.65, mean rank 2.35, median time 8 ms (p90 = 11 ms, max = 18 ms).

*(Note: `20 Hz L19 NB` `fast49` hit a brief macOS idle sleep during its wall timing, so its single-threaded latency is omitted above; its score and survival are deterministic and unaffected.)*

### Phase 0 Pre-Flight Notes (Verified Dec 24, 2026)
- `experimental/tabula_rasa_pilot/runs/l19_100l_s1_m_c0_c9/c9/best.pt` loads with `strict=True` into local `ConvRowTransformer` (`in_channels=3, stem_channels=32, d_model=128, nhead=4, ffn_dim=256, num_layers=4, global_dim=6, use_hlgauss=True, hl_num_bins=160, hl_v_min=-5.0, hl_v_max=26.75, num_heads=7`, 854,424 parameters). Exact 6-element global vector from `train_pilot.py:1061-1084`: `[clamp((max_lines - lines) / max_lines, 0, 1), one_hot(lines % 4), 0.5 * ((level > 18) + (level >= 29))]`; `value_mode = "next_piece"` clamps each of the 7 heads to `[0, v_max]` and averages via `NES_TRANSITION_PROB[prevPiece]`.
- `experimental/tabula_rasa_pilot/runs/l19_100l_sd1_2ply_c0_c9/c9/harvest_data.npz` (101 MB) is already on disk with 78,003 `s1_c9` 2-ply `k5` decisions (1,754,283 candidates; greedy mean 405,563, 85.3% survival, 61.5% TRT) plus 65,721 realized MC transitions, ready to accelerate Phase 1.
- Local `experimental/dig_arch_lab/models.py` does not yet define the `use_col_tokens` keyword argument referenced by `train_pilot.py:934` (`rc_m` / `rc_l`), though `c9/best.pt` uses `model_size = "m"` (`use_col_tokens = False`).

---

### Phase 1 Results (Started December 24, 2026)

#### Step 1.1 — Neutral Stopping Sets & `(A, S)` Calibration (`step1_1_calibrate_cpp`, `step1_1_calibrate_py.py`)

Neutral stopping set $\mathcal{N}_r$: `numHoles == 0`, `h[9] == 0`, `max(h[0..8]) <= hNeut`, `max(|h[c+1] - h[c]|) <= 2` (`c ∈ 0..7`). Inside $\mathcal{N}_r$, $S = 1.0$ and $A(b) = V_{\text{teacher}}(b) - V_{\text{teacher}}(\text{empty})$; outside $\mathcal{N}_r$, CRN rollouts accumulate $A = E[\mathbf{1}_{\text{alive}}(R_\tau - (\rho/4)L_\tau + \Delta V_{\text{neut}}(b_\tau)) + \mathbf{1}_{\text{dead}} R_\tau]$, making $V = \max(0, \lambda S + A)$ exact and linear in $\lambda$.

| Anchor Teacher | `hNeut` | `rho_emp` (Teq/4L) | Boundary `S_roll` | Boundary `A` Bias / MAE | Non-Neutral Spearman / Pearson ($\lambda = V_0$) | `clean_H8` `S` | `clean_H10` `S` | `clean_H12` `S` | `clean_H14` `S` | `clean_H16` `S` | `spire_H18` `S` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Anchor 1: 10 Hz L19** (`max5 = 6`, `c9/best.pt` @ `lines = 20`) | **4** | **0.5534** | 1.0000 | −0.0128 / 0.0626 Teq | 0.9421 / 0.9795 | 0.562 | 0.062 | 0.000 | 0.000 | 0.000 | 0.000 |
| **Anchor 2: 10 Hz L18** (`max5 = 10`, 5M TB + `ConvRowM v3`) | **5** | **0.7560** | 0.9976 | −0.0011 / 0.1046 Teq | 0.9242 / 0.9561 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 0.000 |
| **Anchor 3: 30 Hz L19** (`max5 = 14`, 9M TB + NN, `outMargin = 0.15`) | **8** | **0.8507** | 0.9969 | +0.0365 / 0.0704 Teq | 0.9636 / 0.9228 | 1.000 | 1.000 | 1.000 | 0.688 | 0.031 | 0.000 |

Key calibration observations:
- The survival cliff shifts cleanly by +4 rows across the three anchors (`H ≈ 8 / 12 / 14–15`), aligning directly with `max5TapHeight + 1..2`.
- Matched 30 Hz (`pl975_tb2_g2_9m.tb.bin` + `pl975_tb2_g2_mixed_nonfits_9m.nn.bin` with `outMargin = 0.15`) eliminated a cross-TB exit-scale mismatch found in an initial `tb500k + tb9m` test (lifting TRT from 74.1% → 82.0% and Spearman from 0.934 → 0.964), and raising `hNeut = 6 → 8` cut 30 Hz rollout timeouts from 23.3% → 5.5%.
- On Anchor 2 (`10 Hz L18`), `ConvRowM v3` + 5M TB dramatically outperformed pure-C++ `mixedpolish_g980_g1.nn.bin` on dig boards (`3hole_H10` survival 93.8% vs. 21.9%, `3hole_H12` 43.8% vs. 15.6%) and grounded `clean_H14`/`H16` at `S = 0.000` (where the C++ NNUE hallucinated `V = 4.10 / 2.93`).

#### Steps 1.2 & 1.3 — Full Phase 1 Harvest & Data Audit (`build/cpp_distill/data/phase1/`, 42.9 min total, 0 leaks)

| Split / File | Records (or Decisions / Cands) | Strata `[neut, clean, dig, high, synth]` | `S` Mean (`S == 0` / `S < 0.5` / `0 < S < 1`) | `H >= 12` / `hole >= 1` | `A` `[p5, p50, p95]` (or `Q`) | Repo / Val Leaks |
|---|---:|---|---|---|---|---|
| `val_a6_train.bin` (`max5 = 6`) | 12,000 | `[3000, 2400, 3300, 1650, 1650]` | 0.801 (15.6% / 17.9% / 14.5%) | 15.6% / 49.0% | `[−1.80, +0.00, +0.38]` | 0 / 0 |
| `val_a10_train.bin` (`max5 = 10`) | 12,000 | `[3000, 2400, 3300, 1650, 1650]` | 0.806 (16.0% / 18.4% / 9.4%) | 23.1% / 50.1% | `[−2.67, −0.03, +0.24]` | 0 / 0 |
| `val_a14_train.bin` (`max5 = 14`) | 28,000 | `[7000, 6000, 8000, 3500, 3500]` | 0.835 (10.2% / 14.9% / 23.3%) | 31.9% / 47.8% | `[−6.14, −0.11, +0.08]` | 0 / 0 |
| `val_a{6,10,14}_val.bin` (`K = 32`) | 650 / 650 / 1,200 | Balanced 5-stratum | 0.856 / 0.804 / 0.859 | 11.5% / 20.5% / 34.5% | Matched to train | 0 / — |
| `dec_a6_{train,val}.bin` (`sd1`) | 27,496 (616k) / 2,000 (45k) | Wave 0+1 train vs. Wave 2 val | — | — | `Q`: `[5.31, 9.09, 12.41]` vs. `[5.56, 9.27, 12.52]` | 0 / 0 |
| `dec_a10_{train,val}.bin` (2-ply `k5`) | 12,000 (276k) / 1,000 (24k) | Balanced 4-stratum | — | — | `Q`: `[0.07, 6.54, 7.72]` vs. `[0.01, 6.63, 7.72]` | 0 / 0 |
| `dec_a14_{train,val}.bin` (2-ply NNB) | 30,000 (694k) / 2,000 (46k) | Balanced 4-stratum | — | — | `Q`: `[2.28, 8.06, 9.13]` vs. `[2.67, 8.18, 9.18]` | 0 / 0 |

---

### Phase 2 Results (Completed December 24, 2026)

#### Step 2.1 — `leafValue_1` Offline Validation & 5-Speed Monotonic OOD Gate (`leaf_value_1.srlv.bin`, 409.3 KB)

Trained for 60 epochs (155 s on M5 MPS, best EMA checkpoint epoch 24) on combined Phase 1 anchor datasets plus 800 genuine CRN-labeled probe-disjoint 30 Hz empty-wing spires (`val_a14_spires_train.bin`, 0 leaks, verified by fresh independent audit). Keeps $S$ and $A$ completely independent (preserving desperation Tetrises/burns with $S = 0, A > 0$). C++ ↔ PyTorch parity: `max_abs_diff(S) = 2.38e-7`, `max_abs_diff(A) = 1.43e-6`.

- **10 Hz L19 (`max5 = 6`):** `S_MAE = 0.0253` (Brier 0.0060), `A_MAE = 0.1503`, **Dec Top-1 = 86.10%**, **Mean Q-Regret = 0.0074 Teq**
- **10 Hz L18 (`max5 = 10`):** `S_MAE = 0.0206` (Brier 0.0065), `A_MAE = 0.1780`, **Dec Top-1 = 77.10%**, **Mean Q-Regret = 0.0369 Teq**
- **30 Hz L19 (`max5 = 14`):** `S_MAE = 0.0220` (Brier 0.0022), `A_MAE = 0.3297`, **Dec Top-1 = 80.80%**, **Mean Q-Regret = 0.0206 Teq**

| Speed Regime | `empty` | `clean_H8` | `clean_H10` | `clean_H12` | `clean_H14` | `clean_H16` | `clean_H18` (`p7V`) | `3hole_H12` | `spire_H18` (`p7` / `p7V`) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `10 Hz L19 (max5 = 6)` | (0.999, +0.06) | (0.939, +0.37) | (0.009, +0.25) | (0.000, −0.09) | (0.000, −0.02) | (0.000, +0.02) | (0.000, +0.01 / 0.02) | (0.000, −0.05) | (0.000, +0.01 / 0.000 / 0.03) | **PASS** |
| `12 Hz L19 (max5 = 8, unseen)` | (1.000, −0.01) | (0.988, +0.35) | (0.928, +0.39) | (0.060, +0.18) | (0.000, −0.04) | (0.000, +0.02) | (0.000, +0.01 / 0.02) | (0.003, +0.00) | (0.000, −0.01 / 0.000 / 0.01) | **PASS** |
| `10 Hz L18 (max5 = 10)` | (1.000, −0.05) | (0.993, +0.31) | (0.974, +0.24) | (0.882, +0.32) | (0.000, −0.04) | (0.000, +0.02) | (0.000, +0.01 / 0.02) | (0.664, −2.38) | (0.000, −0.00 / 0.000 / 0.01) | **PASS** |
| `20 Hz L19 (max5 = 12, unseen)` | (1.000, −0.10) | (0.995, +0.25) | (0.985, +0.19) | (0.951, +0.15) | (0.553, −0.02) | (0.000, +0.01) | (0.000, +0.02 / 0.02) | (0.858, −4.41) | (0.000, +0.03 / 0.000 / 0.04) | **PASS** |
| `30 Hz L19 (max5 = 14)` | (1.000, −0.14) | (0.995, +0.12) | (0.986, +0.13) | (0.962, +0.02) | (0.745, +0.23) | (0.000, −0.01) | (0.000, +0.02 / 0.02) | (0.923, −5.68) | (0.000, +0.02 / 0.000 / 0.03) | **PASS** |

#### Step 2.2 — `fastPolicy_1` Offline Validation (`fast_policy_1.srfp.bin`, 704 bytes)

56-feature right-well speed-conditioned linear policy (zero-hole fast path, zero hot-path divisions, 4 O(1) spawn-zone features, monotone sign projection on quadratic/spawn blowup terms, 5-speed C++ ↔ PyTorch parity `2.38e-7`, 4.8 s CPU train):
- **10 Hz L19 (`max5 = 6`):** Prod `fastEval` Top-1 70.35% (Regret 0.0443 Teq) → **`fastPolicy_1` 77.55% (+7.20%)**, Regret **0.0210 Teq** (−52.6%)
- **10 Hz L18 (`max5 = 10`):** Prod `fastEval` Top-1 68.80% (Regret 0.0704 Teq) → **`fastPolicy_1` 75.90% (+7.10%)**, Regret **0.0395 Teq** (−43.9%)
- **30 Hz L19 (`max5 = 14`):** Prod `fastEval` Top-1 72.35% (Regret 0.0500 Teq) → **`fastPolicy_1` 76.05% (+3.70%)**, Regret **0.0376 Teq** (−24.8%)

#### Step 2.3 — Paired Gameplay Shootouts (`seed = 30,000,000`, `AGGRO`, `bench_distill_ablation`)

**1. Zero-Playout (`eval0`, 200 paired games) & Depth-2 (`fast49`, 100 paired games, `--screen-cap=80` on refined `both`):**

| Regime | Prod `eval0` | **Gen-1 `eval0`** (Δ vs. Prod) | Prod `fast49` | `oldfp_mlp` (`fast49`) | **Gen-1 `both` (`fast49`)** | `both` Goal / TRT |
|---|---:|---:|---:|---:|---:|---|
| **10 Hz L19 NNB** | 110,270 | **268,978** (+158.7k, 60%) | 262,516 | 350,604 (+88.1k) | **359,316** (**+96.8k**) | **91.0%** / 54.9% |
| **10 Hz L19 NB** | 315,548 | **436,580** (+121.0k, 98%) | 429,076 | 451,408 (+22.3k) | **452,876** (**+23.8k**) | **100.0%** / 69.3% |
| **10 Hz L18 NNB** | 218,485 | **432,655** (+214.2k, 72%) | 465,739 | 541,519 (+75.8k) | **547,006** (**+81.3k**) | **91.0%** / 71.8% |
| **10 Hz L18 NB** | 541,559 | **621,083** (+79.5k, 99.5%) | 627,832 | 639,559 (+11.7k) | **639,741** (**+11.9k**) | **100.0%** / 82.6% |
| **30 Hz L19 NB (`full19`)** | 1,188,491 | **1,350,113** (+161.6k, 99.5%) | 1,328,631 | 1,377,959 (+49.3k) | **1,378,623** (**+50.0k**) | **100.0%** / 87.9% |
| **12 Hz L19 NB *(unseen)*** | 393,418 | **476,052** (+82.6k, 98.5%) | 463,868 | — | **499,904** (**+36.0k**) | **100.0%** / 78.6% |
| **15 Hz L19 NB *(unseen)*** | 450,744 | **503,074** (+52.3k, 100%) | 508,224 | — | **519,860** (**+11.6k**) | **100.0%** / 82.7% |
| **20 Hz L19 NB *(unseen)*** | 487,168 | **521,008** (+33.8k, 100%) | 522,376 | — | **539,804** (**+17.4k**) | **100.0%** / 86.5% |
| **20 Hz L29 NB *(unseen)*** | 473,322 | **654,870** (+181.5k, 98%) | 643,614 | — | **684,174** (**+40.6k**) | **100.0%** / 70.0% |
| **30 Hz L29 NB *(unseen)*** | 676,116 | **754,611** (+78.5k, 100%) | 762,336 | — | **779,790** (**+17.5k**) | **100.0%** / 82.7% |
| **10 Hz 18 → 29 (`0 → 230`)** | 847,280 | **1,149,148** (+301.9k, 90%) | 1,135,471 | — | **1,201,391** (**+65.9k**) | **97.0%** / 77.1% |

*(Note: Full 2×2 factorial `task-697` initially flagged a collinear quadratic sign-flip bug in unconstrained `fastPolicy_1` that hurt `10 Hz L18` (`−26.4k` NNB / `−5.3k` NB); monotone sign constraints on quadratic/spawn blowup terms flipped `both` ahead of `oldfp_mlp` on every tested regime while running faster via `getNewBoardAndLinesCleared`.)*

**2. Playout Depth Sweep & Latency Overhead (`depth3`, `--screen-cap=80`, `seed = 30,000,000`):**

| Mode | `10 Hz L19 NNB` (`prod` → `both`) | `10 Hz L18 NB` (`prod` → `both`) | `30 Hz L19 NB` (`prod` → `both`) | Single-Thread Latency (`prod` → `both`) |
|---|---|---|---|---|
| **`eval0`** (200g, 0 playouts) | 110.3k → **269.0k** | 541.6k → **622.3k** | 1,188.5k → **1,355.4k** | 0.2 ms → **0.85–0.91 ms** |
| **`fast49`** (100g, depth 2) | 262.5k → **359.3k** (54.9% TRT) | 627.8k → **639.7k** (82.6% TRT) | 1,328.6k → **1,378.6k** (87.9% TRT) | 7.4–9.4 ms → **12.6–16.9 ms** |
| **`tmt3`** (40g, depth 3, 1,200 po) | — → **365.7k** (95% goal, 53.7% TRT) | — → **635.4k** (100% goal, 81.8% TRT) | — → **1,380.5k** (100% goal, 88.0% TRT) | **25.8–27.4 ms** *(1.5× faster than `prod tmt6`!)* |
| **`d4`** (30g, depth 4, 49 po) | 304.5k → 336.6k (49.0% TRT) | 628.7k → 624.1k (80.5% TRT) | 1,314.4k → 1,363.5k (86.9% TRT) | 14.4–15.2 ms → 19.5–22.1 ms |
| **`d6`** (30g, depth 6, 49 po) | 299.5k → 309.8k (44.4% TRT) | 620.9k → 601.1k (76.7% TRT) | 1,361.0k → 1,332.4k (84.4% TRT) | 17.8–20.0 ms → 24.2–25.0 ms |
| **`d8`** (30g, depth 8, 49 po) | 234.4k → 254.2k (33.6% TRT) | 602.9k → 587.6k (74.4% TRT) | 1,305.7k → 1,315.5k (83.3% TRT) | 21.0–23.5 ms → 26.2–27.8 ms |
| **`tmt6`** (40g, depth 6, 1,200 po) | 349.8k → 326.1k (`oldfp_mlp`: 320.6k) | 626.5k → 605.0k (`oldfp_mlp`: 630.2k) | 1,347.3k → 1,348.7k (`oldfp_mlp`: 1,343.8k) | 37.4–39.9 ms → **45.3–48.5 ms (+21%)** |

**Key Phase 2 Architectural Takeaway (Confirmed by Fair Playout-Scaled Depth Ladder `task-810` / `task-817`):**
- **The earlier depth-6 "collapse" (`309.8k`) was under-sampled Monte Carlo variance (`49` playouts):** When given fair playout counts on `10 Hz L19 NNB` (fixed breadth 12, 30 paired games), `both` (`fastPolicy_1` rollout + `leafValue_1` leaf) scales cleanly with **zero collapse**:
  - `eval0` (0 po): `269.0k` (`60.0%` goal, `49.2%` TRT, `0.13 ms`)
  - `49×2` (exhaustive): `348.1k` (`83.3%` goal, `54.1%` TRT, `7.3 ms`)
  - **`343×3` (exhaustive):** **`373.5k`** (**93.3% goal**, **56.1% TRT**, `69.9 ms`)
  - `300×4`: `361.9k` (`96.7%` goal, `53.7%` TRT, `91.4 ms`)
  - `400×5`: `366.5k` (`96.7%` goal, `55.4%` TRT, `167.0 ms`)
  - `500×6`: `366.1k` (`93.3%` goal, `55.0%` TRT, `247.8 ms`)
- **Depth 2–3 is the bias-variance & compute sweet spot:** Exhaustive `343×3` (`373.5k`, `70 ms`) and `tmt3` (`365.7k`, `26 ms`) match or beat `500×6` (`366.1k`, `248 ms`) at **3.5×–10× lower compute** because `leafValue_1` already provides calibrated infinite-horizon lookahead at the leaf.
- **Extraordinary `mlp_rollout` ceiling (`leafValue_1` inside rollouts):** At `49×2` exhaustive (`b12_49x2`, 20 paired games, `231 ms/move`), `mlp_rollout` hit **`395,940 ± 10,476`** (**95.0% goal**, **59.5% TRT** — matching the 854k-param 3-ply `ConvRowTransformer` teacher `395.6k` using a 409 KB CPU MLP, and beating `fastPolicy_1` `500×6` by **+29.8k / +4.5% TRT** at the *same* wall-clock time!). `100×3` hit `388,780` (`95.0%` goal, `57.7%` TRT, `701 ms/move`).
- **Architectural Breakthrough — Pure `leafValue_1` Deduplicated Exact Expectimax (Zero `fastPolicy`, Zero MC Noise, `task-838`):** Deduplicating root `(board, lines, level)` transpositions, reusing exact ply-1 argmax moves across the 7 ply-2 pieces, and weighting by exact NES `1/28` vs. `9/56` transition probabilities completely eliminates the need for `fastPolicy` while smashing every production and experimental milestone at **lower** latency than production `tmt6`:

| Mode (Pure `leafValue_1`, Zero `fastPolicy`) | `10 Hz L19 NNB` (40g) | `10 Hz L18 NB` (40g) | `30 Hz L19 NB` (40g) | 1-Thread Latency |
|---|---|---|---|---|
| **`exp1_b12`** (exact `7`-piece expectimax, top 12) | **337,020** (77.5% goal, 55.1% TRT) | **644,442** (100% goal, 83.4% TRT) | **1,384,388** (100% goal, 88.5% TRT) | **10.4–14.1 ms** *(~2 ms 7T)* |
| **`exp2_top4`** (2-stage `12 → 4` exact `7×7`) | **388,320** (**97.5% goal**, **58.0% TRT**) | **649,895** (**100% goal**, **84.1% TRT**) | **1,397,988** (**100% goal**, **89.5% TRT**) | **46.2–50.4 ms** *(~7–8 ms 7T)* |
| **`exp2_b12`** (unpruned `12` × `7×7`, 30g) | 385,480 (96.7% goal, 57.8% TRT) | — | — | 121.0 ms |
| *Ref: Prod `fast49` (`8–10 ms`)* | 262,516 (46.0% goal, 54.9% TRT) | 627,832 (100% goal, 80.8% TRT) | 1,328,631 (95.0% goal, 86.8% TRT) | 7.4–9.4 ms |
| *Ref: Prod `tmt6` (Step 0.4, `45–102 ms`)* | 333,200 (65.0% goal, 54.5% TRT) | 609,273 (100% goal, 77.8% TRT) | 1,320,615 (100% goal, 83.5% TRT) | 44.9–101.5 ms |

**100% Pure `leafValue_1` (`--screen-cap=0`, hash-deduped Stage 0, zero `fastEval` / zero `fastPolicy`) Across Unseen Speeds & `10 Hz 18 → 29` (40 paired games, `task-854`):**
- Dropping `--screen-cap=80` in favor of exact board-hash memoization (`evalLeafMlpMemo`) added only **+1.7 ms/move** on `30 Hz L19 NB` (`52.1 ms` vs. `50.4 ms`, scoring **1,393,415**, 100% goal, 89.4% TRT) while scoring 100% of legal root moves with `leafValue_1`.
- **12 Hz L19 NB *(unseen `max5 = 8`)***: `exp1_b12` **493.3k** (100%, 77.3%, `15.2 ms`) → `exp2_top4` **510,490** (**100% goal**, **80.6% TRT**, `41.8 ms`, **+38.0k** vs. Prod `tmt6`).
- **15 Hz L19 NB *(unseen `max5 = 10`)***: `exp1_b12` **525,990** (**100% goal**, **83.7% TRT**, `16.7 ms`, **+30.4k** vs. Prod `tmt6`).
- **20 Hz L19 NB *(unseen `max5 = 12`)***: `exp1_b12` **543.9k** (100%, 87.4%, `17.6 ms`) → `exp2_top4` **549,030** (**100% goal**, **88.6% TRT**, `46.9 ms`, **+19.1k** vs. Prod `tmt6`).
- **20 Hz L29 NB *(unseen `max5 = 6`)***: `exp1_b12` **656.4k** (95%, 69.1%, `16.3 ms`) → `exp2_top4` **697,860** (**100% goal**, **71.5% TRT**, `44.9 ms`, **+60.8k** vs. Prod `tmt6`).
- **30 Hz L29 NB *(unseen `max5 = 10`)***: `exp1_b12` **788,985** (**100% goal**, **83.7% TRT**, `17.8 ms`, **+45.6k** vs. Prod `tmt6`).
- **10 Hz 18 → 29 (`0 → 230` full game, NB):** `exp1_b12` **1,193.0k** (97.5%, 77.3%) → `exp2_top4` **1,205,322** (**97.5% goal**, **77.5% TRT**, `47.6 ms`, **+118.7k** vs. Prod `tmt6`).
- **10 Hz 18 → 29 NNB (`0 → 230` full game, `task-867` / `task-917` / `task-921`, `seed = 30,000,000`):**
  - `eval0` (100g): Prod `fastEval` `249,371` (1.0% goal, 61.3% TRT) → Pure `leafValue_1` **`610,741`** (**+361.4k**, **22.0% goal**, 59.6% TRT, `0.13 ms`).
  - Fast search (100g): Prod `fast49` `681,469` (28.0% goal, 64.6% TRT, `7.6 ms`) → Pure `leafValue_1` `exp1_b12` **`923,720`** (**+242.3k**, **66.0% goal**, 64.0% TRT, `13.5 ms`).
  - **Key `λ` & `remCap` discovery on 50 paired games:** With the initial `lineoutAt29` taper (`remCap` slashing `λ` from `10.87` down to `1.64` across lines `162..229`) and discounted Anchor-2 Level 18 `λ = 7.78`, `exp1_b12` suffered 5 deaths in lines `227–229` alone (`66.0%` goal, `930.7k`) and `exp2_top4` suffered 9 deaths in lines `170–226` (`68.0%` goal, `927.7k`, `67.3%` TRT vs. Prod `tmt6` `934,338`, `76.0%` goal, `63.7%` TRT, `37.3 ms`). Removing the taper (`--no-taper`) immediately eliminated all line-`227–229` deaths (`66% → 80%` goal on `exp1_b12`), and unifying `λ = 10.87` across Level 18 and Level 19–28 (`--no-taper --lambda-override=10.87`) pushed:
    - **`exp1_b12`** (`14.2 ms`, 2.6× faster than Prod `tmt6`): **`966,804 ± 23,019`** (**+32.5k** vs. Prod `tmt6`, **82.0% goal**, 64.0% TRT, **0 deaths on Level 18**, `deaths[0/5/3/1/0]`).
    - **`exp2_top4`** (`62.5 ms`): **`945,942 ± 39,299`** (**+11.6k** vs. Prod `tmt6`, **80.0% goal**, **66.7% TRT**, `deaths[4/4/1/1/0]` — late-game `170..229` deaths dropped `9 → 2`, with 4 early Level-18 deaths driving the high SE on 50 games).
  - **Production `λ` lesson for Phase 4:** Do **not** mix discounted $\gamma$-horizon `V0` (`7.78` at `max5 = 10`, `9.30` at `max5 = 14`) with undiscounted 100-line `V0` (`10.87` at `max5 = 6`), and do **not** taper `λ` down to `1.6` Teq near line 230 — keep `λ` monotonic / undiscounted (around `10.5–12+`, and higher on early Level 18 when `18 → 29` has 150–230 lines left) so `A`-head noise never overrides survival near transition or killscreen.

**3. $\lambda$ Calibration (`eval0`, `--screen-cap=80`, 200 games):**
- `HYPER` (`λ × 0.70`): maximizes TRT (`68.4% / 80.0% / 86.5%`), trades ~2–5% survival.
- `AGGRO` (`λ × 1.00`): peaks mean score on 4 of 5 anchors (`10 Hz L19 NNB`: 269.0k, `10 Hz L19 NB`: 433.8k, `10 Hz L18 NB`: 622.3k, `30 Hz L19 NB`: 1,355.4k).
- `SAFE` (`λ × 1.35`): maximizes survival across all 5 anchors (`61.0% / 98.5% / 78.5% / 99.5% / 99.5%`) and lifts 1-ply `10 Hz L18 NNB` to 457.0k.

---

#### Step 2.4 — Overnight Deep Dive: Optimal $\lambda$ Law, Expectimax Depth Scaling (`exp1`/`exp2`/`exp3`, `p95 < 200 ms`), and High-N Validation (Dec 25, 2026, Frozen `leafValue_1`, `seed = 30,000,000`)

**Harness upgrades & code audit:** Added exact 3-ply expectimax (`exp3_top2`, `B1 = 12, B2 = 4, B3 = 2`), lossless full-32-bit transposition table (`Exp1MemoEntry` keyed on cell + tuck-setup bits + lines + level, bit-exact parity verified at `382,160` on `task-970`, shaving 20% off `exp3_top2` latency), deferred `getEvalContext` + lazy `Ply2Cache`, `--fix-230-clear` (zero stationary line-budget opportunity cost on lines cleared past 230, stopping leaf value at `λ` on post-230 clears), and per-move `p50`/`p95` latency reporting. Passed independent Logic & Bellman (`55cacb62`) and Perf & CLI (`08819436`) audits with all HIGH/MEDIUM findings fixed prior to compute.

**1. Unified Law for Optimal $\lambda$ (2,800-game 7-Regime × 4-$\lambda$ Matrix `task-1019` + 25-arm `18 → 29 NNB` Sweeps `task-982` / `task-988` / `task-997`):**

| Regime (`exp1_b12`, 100 paired games per cell, `--fix-230-clear`) | `λ = 7.0` | `λ = 10.5` | `λ = 15.0` | `λ = 25.0` | Optimal Regime Rule |
|---|---:|---:|---:|---:|---|
| **10 Hz L19 NB (`0 → 100`)** | **458,812** (98%, 71.5% TRT) | 453,384 (99%, 70.1%) | 449,852 (99%, 69.3%) | 432,060 (100%, 65.5%) | **NB peaks low (`λ ≈ 7`)** |
| **10 Hz L18 NB (`0 → 130`)** | **638,898** (100%, 82.4% TRT) | 638,328 (99%, 82.3%) | 630,504 (100%, 81.0%) | 625,567 (100%, 80.1%) | **NB peaks low (`λ ≈ 7–8`)** |
| **30 Hz L19 NB (`full19`)** | **1,393,463** (100%, 89.2% TRT) | 1,377,420 (100%, 87.8%) | 1,367,893 (100%, 87.0%) | 1,344,651 (100%, 85.2%) | **NB peaks low (`λ ≈ 7–8`)** |
| **10 Hz 18 → 29 NB (`0 → 230`)** | **1,203,341** (98%, 77.6% TRT) | 1,181,138 (97%, 76.4%) | 1,162,091 (96%, 75.3%) | 1,140,548 (99%, 72.9%) | **NB peaks low (`λ ≈ 7`)** |
| **10 Hz L19 NNB (`0 → 100`)** | **359,796** (87%, 57.1% TRT) | 340,632 (84%, 54.4%) | 335,804 (86%, 52.4%) | 334,876 (92%, 49.0%) | Short 100L NNB: `λ ≈ 7–11` |
| **10 Hz L18 NNB (`0 → 130`)** | 540,102 (90%, 71.4% TRT) | **554,751** (94%, 70.6% TRT) | 551,665 (95%, 70.6%) | 547,272 (99%, 68.0%) | Medium 130L NNB: `λ ≈ 10.5–15` |
| **10 Hz 18 → 29 NNB (`0 → 230`)** | 886,065 (59%, 66.1% TRT) | 940,473 (78%, 64.5% TRT) | 908,798 (75%, 62.9%) | 903,384 (79%, 60.1%) | **Long 230L NNB: `L18 = 25, L19 = 14`** |

Key mechanisms proven across 25+ `λ` schedules:
- **NB vs. NNB split:** Because `leafValue_1`'s `S(b)` is trained on NNB risk for the 10 Hz anchors, true NB death risk `(1 − S_NB)` is roughly 3×–5× lower than `(1 − S_NNB)`. Multiplying `S(b)` by NNB's high `λ` (`25–35`) causes NB to over-burn (`−3.9%` TRT, `−34.3k` on `18 → 29 NB`). Using **`λ ≈ 7.0`** in NB boosts every single NB regime (`10 Hz 18 → 29 NB` jumped to **1,218.4k** on 150 games!). A dedicated 5-arm NB two-regime sweep (`task-1063`, `100g` `exp1_b12` on `10 Hz 18 → 29 NB`) also confirmed **flat `(7, 7)` (`1,203.3k`, 98% goal, `deaths[0/1/1/0/0]`) beats every scaled `(L18, L19)` pair** (`(5, 5)` `1,198.7k`, `(10, 5)` `1,172.8k`, `(10, 6)` `1,179.5k`, `(12, 6)` `1,185.3k`, `(14, 6)` `1,188.4k`): in NB, Level 18 is already pinned at `100%` survival at `λ = 7.0` (`0/100` L18 deaths, vs. `12/100` in NNB), so raising `λ_L18` buys zero extra survival while costing TRT, whereas lowering `λ_L19` to `5–6` drops L19–28 survival (`98% → 93%`).
- **How $\lambda$ varies over a full `18 → 29` NNB game:**
  - **Level 18 (`lines 0..129`):** Dying forfeits the entire Level 19–28 game (`~42` Level-18 Teq total remaining value). Setting `λ_L18 = 25–35` slashes Level-18 deaths from `10–11%` down to **`0–1%`** (`99.0%` L18 survival on 300 games of `exp2_top4`: only 3 deaths in 300 games!).
  - **Level 19–28 (`lines 130..229`):** Peaks cleanly at **`λ_L19 = 14`** (higher `λ = 22–35` over-burns TRT down to 56.7%–62.5%; lower `λ = 12` increases deaths).
  - **Never taper $\lambda$ below `~11–14` near line 230:** Tapering `λ` down to `1.5–4.0` amplifies `A`-head estimation noise (`±0.15` Teq) relative to `λ · S`, causing suicidal late-game gambling deaths (10 deaths in lines `200–226` at `floor = 4`, 5–7 deaths in `227–229` under legacy taper). Keeping `λ_L19 = 14` flat plus `--fix-230-clear` produced **0 deaths in lines `227–229` across all 550 high-N `exp2`/`exp3` games** (`300g` `exp2_top4` + `250g` `exp3_top2`).
  - **Why two-regime `(L18 = 25, L19 = 14)` beat smooth `rem_exact`:** Under `rem_exact`, `λ` already drops to `~15` by line 125 right before the 18 → 19 speed jump (causing 8–11 deaths right after transition in lines `130–169`), whereas keeping `λ = 25–35` through line 129 enters Level 19 cleanly and low.

**2. Expectimax Depth, Breadth & Adaptive Pruning Scaling (`100` paired games on `10 Hz 18 → 29 NNB`, `L18 = 25, L19 = 14`, `--fix-230-clear`, `task-997` / `task-1003`):**

| Pure `leafValue_1` Search Config | Mean Score (100g) | Goal % | TRT | 1T Latency (`mean / p50 / p95`) | Deaths `[<130 / 130–169 / 170–199 / 200–226 / 227–229]` |
|---|---:|---:|---:|---:|---|
| `exp1_all` (`B1 = 64`) | 940,045 ± 15,957 | 82.0% | 61.6% | `27.4 / 23.0 / 47.1 ms` | `[3 / 6 / 6 / 3 / 0]` |
| **`exp2_top4`** (`B1 = 12, B2 = 4`, `< 50 ms`) | **1,004,244 ± 12,246** | 90.0% | 64.1% | **`45.7 / 45.9 / 55.6 ms`** | **`[0 / 3 / 6 / 1 / 0]`** *(100/100 L18!)* |
| `exp2_top8` (`B1 = 12, B2 = 8`) | 1,008,823 ± 12,249 | 90.0% | 64.3% | `84.3 / 84.6 / 98.5 ms` | `[0 / 3 / 5 / 1 / 1]` |
| `exp2_b12` (`B1 = 12, B2 = 12`) | 1,008,823 ± 12,249 | 90.0% | 64.3% | `116.2 / 119.0 / 138.8 ms` | *(bit-exact identical to `exp2_top8`!)* |
| `exp2_b20_top8` (`B1 = 20, B2 = 8`) | 1,009,021 ± 12,216 | 91.0% | 64.3% | `91.0 / 91.6 / 107.5 ms` | `[0 / 3 / 5 / 1 / 0]` |
| `exp3_adapt` (`12/6/3`, `m2 = 0.35, m3 = 0.20`) | 990,600 ± 17,669 | 89.0% | 64.9% | `126.1 / 143.8 / 211.7 ms` | `[5 / 3 / 2 / 1 / 0]` *(hurt by early margin skip & >200 ms p95)* |
| **`exp3_top2`** (`B1 = 12, B2 = 4, B3 = 2`, **`p95 < 200 ms`**) | **`1,017,513 ± 14,412`** | **94.0%** | **64.6%** | **`136.9 / 137.2 / 162.1 ms`** | **`[2 / 1 / 2 / 1 / 0]`** *(95.9% L19–28 survival!)* |

*(Depth beats breadth once `B1 = 12, B2 = 4`: widening `B2` from 8 → 12 changed 0 moves across 100 games, widening `B1` from 12 → 20 added only +0.2k, while adding exact 3rd-ply `exp3_top2` jumped +13.3k / +4% goal inside `p95 = 162 ms`!)*

**3. High-N Paired Validation Summary (`150–300` Paired Games, `seed = 30,000,000`, `task-1030` / `task-1038`, 100% Pure `leafValue_1`, Zero `fastPolicy` / Zero `fastEval`):**

| Regime | Games | Arm / Setting | Mean Score | Δ vs. Prod `tmt6` | Survival to Goal | TRT | 1-Thread Latency (`mean / p95`) |
|---|---:|---|---:|---:|---:|---:|---:|
| **10 Hz 18 → 29 NNB (`0 → 230`)** | 200 | Prod `tmt6` (`1,200×6`) | 873,038 ± 18,510 | *(baseline)* | 63.5% | 62.8% | `36.9 / 47.6 ms` |
| **10 Hz 18 → 29 NNB (`0 → 230`)** | 300 | Pure `leafValue_1` `exp1_b12` (`L18=25, L19=14`) | **932,391 ± 10,958** | **+59.4k** | 80.3% | 61.5% | **`15.2 / 19.2 ms`** |
| **10 Hz 18 → 29 NNB (`0 → 230`)** | 300 | Pure `leafValue_1` `exp2_top4` (`< 50 ms`) | **986,791 ± 8,503** | **+113.8k** | **87.0%** | 63.6% | **`48.9 / 58.0 ms`** |
| **10 Hz 18 → 29 NNB (`0 → 230`)** | 250 | **Pure `leafValue_1` `exp3_top2` (`p95 < 200 ms`)** | **`1,002,878 ± 10,772`** | **+129.8k** | **91.2%** | **64.2%** | **`137.0 / 162.7 ms`** |
| **10 Hz L19 NNB (`0 → 100`)** | 150 | Prod `tmt6` (`1,200×6`) | 316,531 ± 9,723 | *(baseline)* | 74.7% | 53.4% | `34.7 / 44.9 ms` |
| **10 Hz L19 NNB (`0 → 100`)** | 200 | Pure `leafValue_1` `exp2_top4` (`λ = 10.5`) | **369,734 ± 6,062** | **+53.2k** | 89.0% | 57.1% | `47.4 / 55.6 ms` |
| **10 Hz L19 NNB (`0 → 100`)** | 150 | **Pure `leafValue_1` `exp3_top2` (`λ = 10.5`)** | **`385,693 ± 5,328`** | **+69.2k** | **94.7%** | **58.3%** | **`133.1 / 156.6 ms`** |
| **10 Hz L18 NB (`0 → 130`)** | 200 | Pure `leafValue_1` `exp2_top4` (`λ = 7.0`) | **`650,550 ± 2,666`** | **+41.3k** | **99.5%** | **84.2%** | `52.9 / 63.0 ms` |
| **12 Hz L19 NB *(unseen)*** | 150 | Pure `leafValue_1` `exp2_top4` (`λ = 7.0`) | **`503,749 ± 3,747`** | **+31.2k** | **98.7%** | **79.8%** | `51.9 / 61.5 ms` |
| **20 Hz L19 NB *(unseen)*** | 150 | Pure `leafValue_1` `exp2_top4` (`λ = 7.0`) | **`548,656 ± 2,360`** | **+18.7k** | **100.0%** | **88.1%** | `54.2 / 65.2 ms` |
| **20 Hz L29 NB *(unseen)*** | 150 | Pure `leafValue_1` `exp2_top4` (`λ = 7.0`) | **`690,536 ± 6,499`** | **+53.4k** | **98.0%** | **71.8%** | `50.0 / 59.0 ms` |
| **10 Hz 18 → 29 NB (`0 → 230`)** | 150 | Pure `leafValue_1` `exp2_top4` (`λ = 7.0`) | **`1,218,413 ± 7,159`** | **+131.8k** | **98.0%** | **78.8%** | `51.8 / 62.1 ms` |
| **30 Hz L19 NB (`full19`)** | 150 | Pure `leafValue_1` `exp2_top4` (`λ = 7.0`) | **`1,389,950 ± 8,835`** | **+69.3k** | **98.7%** | **89.4%** | `57.0 / 69.8 ms` |

*(Note: High-N validation confirmed every single headline win cleanly and tightened noisy 20–50g baselines: e.g., Prod `tmt6` settled from 934k → **873.0k** on `18 → 29 NNB` and 333k → **316.5k** on `L19 NNB`, showing the true gain of pure `leafValue_1` expectimax is **+114k–130k** on `18 → 29 NNB`, **+53k–69k** on `L19 NNB`, and **+132k** on `18 → 29 NB`. `leafValue_2` was unnecessary to clear 1M+ — frozen `leafValue_1` cleared `1,002.9k` on 250 games at `p95 = 162.7 ms`.)*

**4. 7-Thread Exact 4-Ply Expectimax (`exp4`, `MoveThreadPool7`, `task-1084` / `task-1102`, `10 Hz 18 → 29 NNB`, `L18 = 25, L19 = 14`, `--fix-230-clear`):**
- Parallelizing the 7 future `p1` branches lock-free across 7 threads with thread-private lossless 32-bit TTs passed independent Thread-Safety & Bellman audit (`fa3b11c2`, 0 HIGH, 0 MEDIUM), verified **100% bit-exact parity** with single-threaded `--no-exp-tt` (`372,267 == 372,267`), and delivered a real **5.62× wall-clock speedup** (`524.0 ms → 93.3 ms` on `10 Hz L19 NNB`).

| Funnel (`10 Hz 18 → 29 NNB`, 50 paired games) | Mean Score | Survival to 230 | TRT | 7T Wall Latency (`mean / p95`) | Deaths `[<130 / 130–169 / 170–199 / 200–226 / 227–229]` |
|---|---:|---:|---:|---:|---|
| Paired anchor: `exp3_top2` (`12 → 4 → 2`) | 1,001,946 ± 23,743 | 90.0% | 64.6% | `~23 / ~30 ms` | `[1 / 1 / 2 / 1 / 0]` |
| **`exp4` `12 → 6 → 3 → 2`** | **`1,032,845 ± 15,773`** | **92.0%** | **65.9%** | **`100.5 / 124.8 ms`** | **`[0 / 2 / 2 / 0 / 0]`** |
| **`exp4` `12 → 6 → 4 → 2`** | **`1,018,032 ± 24,951`** | 90.0% | **66.1%** | **`97.2 / 124.6 ms`** | `[1 / 2 / 1 / 1 / 0]` |
| `exp4` `12 → 8 → 6 → 3` *(near-oracle)* | 997,560 ± 28,005 | 82.0% | **66.5%** | **`152.7 / 196.1 ms`** | `[2 / 2 / 3 / 2 / 0]` |

Takeaway: **`exp4` `12 → 6 → 3 → 2`** is the clear 7-thread `< 200 ms` sweet spot (`+30.9k` over `exp3_top2`, **1,032.8k**, 92% goal, 65.9% TRT, `p95 = 124.8 ms` — 75 ms of safety margin). Widening further to `12 → 8 → 6 → 3` pushed TRT even higher (`66.5%`) via 4-ply `max` optimism but gave back survival (`82%` at `L18=25, L19=14`) while sitting right on the 200 ms ceiling (`p95 = 196.1 ms`).
- **Width-isolation falsification test (`task-1144`, `150` paired games on `10 Hz L19 NNB`, `λ = 10.5`):** To verify whether widening itself degrades the rollout evaluator or Option B Arm 3 was 50-game variance (`z ≈ 1.1–1.5`), we widened `exp3` from `12 → 4 → 2` (`385,693 ± 5,328`, 94.7% goal, 58.3% TRT, 8 deaths) to **`12 → 8 → 6`**: score **rose +6,259 to `391,952 ± 5,503`** (beating the 854k-param `c9/best.pt` 2-ply `k5` teacher `389.2k`!), TRT jumped **+1.1% (`58.3% → 59.4%`)**, and survival held steady at **94.0%** (9 vs. 8 deaths out of 150 games; `316.0 ms` 1T ≈ **~56 ms / p95 ~66 ms on 7 threads**). This confirms the rollout evaluator is healthy and Option B's `12 → 8 → 6 → 3` dip was 50-game noise (amplified slightly by higher TRT at fixed `λ`).

---

### Phase 4 Results: Production `src/backend/` Port, Full Verification & Untouched Held-Out Ship Gate (Completed December 25, 2026)

#### 1. Verification Matrix & Code Review Sign-Off

- **Code reviews:** Initial 3-reviewer panel — **Logic** (`a266b010`: 2 HIGH, 2 MEDIUM, 2 LOW), **Perf & Scale** (`70ff483a`: 2 HIGH, 4 MEDIUM, 4 LOW), and **Readability** (`00e87fa9`: 4 HIGH, 6 MEDIUM, 4 LOW) — fixed all HIGH/MEDIUM and cleanup LOW findings (including lossless extended `Exp1MemoEntry` keeping TT active across Stages 2–4, Stage-0 memo reuse in `rateMove`/`getTopMoveList`/`getDasPenaltyMapsWithFirstMoves`, stack-local 7-thread buffers eliminating false sharing, top-down per-stage monotonicity shift, RAII `ThreadJoinGuard`, pure `Possibility::tiebreakBias` for commuting `I → I` ties without polluting `advantageTeq`, and `LINEOUT` isolation). Followed by a **fresh independent re-review** (`d60ff3be`: 0 HIGH, 2 MEDIUM, 3 LOW) — both MEDIUM findings and LOW cleanups resolved.
- **Verification checks (all green after final edits):**
  - `npm run format_cpp`: PASS
  - `clang++ -fsyntax-only -std=c++17 -Wall -Wextra -Werror` (`live_game_server.cpp`, `precompute_cli.cpp`, `stackrabbit_test.cpp`) and `em++ -fsyntax-only -std=c++17 -msimd128 -Wall -Wextra -Werror` (`wasm.cpp`): PASS (0 warnings, 0 errors)
  - `npm run precompute_static_lint`: PASS (0 non-const file-scope statics across 13 audited files)
  - `npm run cpp_test_unit`: PASS (**94/94** test cases, **134,935/134,935** assertions — including 6 golden `leafValue_1` parity pins, 7-thread vs. 1-thread exact parity across depths 1–3, per-stage monotonicity, `forcedEvalIndices`, cancellation, numeric `RATE_MOVE` / `GET_TOP_MOVES` / `GET_TOP_MOVES_HYBRID` breakdown pins, `I → I` tiebreak, and `LINEOUT` isolation)
  - `npm run fuzz_verify_sequences`: PASS (**2,783/2,783** character-exact)
  - `npm run precompute_fixture_generate && npm run precompute_verify`: PASS (**3,457/3,457** byte-identical in 20.7 seconds)
  - `npm run precompute_tsan`: PASS (**6/6** byte-identical plus timed `-2` NB and timed `-2` NNB, **0 TSan warnings**)
  - `npm run live_server_check`: PASS (all routes, 3/3 HTTP byte-identical, backup 0.06–0.21 ms, halt cancellation 1.1 ms, 503 Busy)
  - `npm run wasm_build`: PASS (`-O3 -std=c++17 -msimd128`, verified `f32x4` SIMD vectorization on all 5 core MLP loops)
  - `npm run speed_benchmark`: PASS (23 cases, **17.52 ms** mean, 1.01 ms fastest, 51.69 ms slowest)

#### 2. Untouched Held-Out Production Ship Gate (`seed = 700,000`, `AGGRO`, Compiled `src/backend/`)

Paired comparison between committed baseline `HEAD` (`2fa4db7` tournament depth 6, `tmt6`) and the new production `src/backend/` engine (`experimental/cpp_distill/bench_prod_ship_gate.cpp`, `task-1472`, 1 hour 58 minutes total runtime).

**A. 9-Regime Paired Shootout (100 games per regime, `HEAD tmt6` vs. Phase 4 `exp2` `playoutLength = 2`):**

| Regime | Baseline `HEAD tmt6` Score | **Phase 4 `exp2` Score** | **Score Gain** | Goal % (`HEAD` → New) | TRT (`HEAD` → New) | Latency mean / p95 (`HEAD` → New) |
|---|---:|---:|---:|---:|---:|---:|
| **10 Hz L19 NNB** | 305,860 ± 11,532 | **360,528 ± 9,518** | **+54,668** | 73.0% → **90.0%** | 50.9% → **56.0%** | 36.6 / 48.7 ms → **36.8 / 43.4 ms** |
| **10 Hz L18 NNB** | 521,656 ± 9,984 | **555,902 ± 7,064** | **+34,246** | 91.0% → **96.0%** | 66.8% → **70.4%** | 38.4 / 50.9 ms → **39.1 / 46.7 ms** |
| **10 Hz L18 NB** | 604,196 ± 4,295 | **647,425 ± 4,884** | **+43,229** | 100.0% → 99.0% | 77.0% → **84.0%** | 57.7 / 74.4 ms → **41.9 / 50.5 ms** |
| **12 Hz L19 NB *(unseen)*** | 449,440 ± 5,296 | **500,712 ± 3,932** | **+51,272** | 98.0% → **100.0%** | 69.9% → **78.6%** | 58.1 / 75.4 ms → **40.9 / 49.1 ms** |
| **20 Hz L19 NB *(unseen)*** | 513,700 ± 3,597 | **544,936 ± 3,076** | **+31,236** | 100.0% → **100.0%** | 81.7% → **87.3%** | 63.4 / 83.3 ms → **42.7 / 52.3 ms** |
| **20 Hz L29 NB *(unseen)*** | 603,720 ± 10,296 | **701,544 ± 5,511** | **+97,824** | 96.0% → **100.0%** | 62.1% → **72.0%** | 65.0 / 84.2 ms → **39.4 / 46.8 ms** |
| **30 Hz L19 NB (230 lines)** | 1,214,028 ± 5,753 | **1,269,092 ± 4,563** | **+55,064** | 100.0% → **100.0%** | 85.1% → **89.5%** | 62.0 / 82.2 ms → **43.6 / 54.2 ms** |
| **10 Hz 18 → 29 NB** | 1,092,625 ± 10,583 | **1,214,668 ± 12,042** | **+122,043** | 94.0% → **98.0%** | 70.3% → **78.9%** | 60.6 / 78.3 ms → **41.1 / 49.9 ms** |
| **10 Hz 18 → 29 NNB** | 847,042 ± 24,359 | **982,935 ± 17,620** | **+135,893** | 65.0% → **88.0%** | 59.8% → **64.0%** | 40.4 / 53.9 ms → **38.9 / 46.6 ms** |

**B. Deeper Search Tiers on Untouched `seed = 700,000` (1-Thread `exp3` & 7-Thread NNB `/precompute` `exp4`):**

| Tier & Regime | Games | **Mean Score** | **Gain vs. `HEAD tmt6`** | **Goal %** | **TRT** | **Wall Latency (mean / p95)** |
|---|---:|---:|---:|---:|---:|---:|
| **Phase 4 `exp3`** (`playoutLength = 3`, 1 thread) — 10 Hz L19 NNB | 100 | **383,692 ± 7,968** | **+77,832** | **94.0%** | **58.5%** | **116.1 / 138.6 ms** |
| **Phase 4 `exp3`** (`playoutLength = 3`, 1 thread) — 10 Hz 18 → 29 NNB | 100 | **999,134 ± 16,478** | **+152,092** | **89.0%** | **64.5%** | **119.0 / 144.7 ms** |
| **Phase 4 7-Thread NNB `/precompute` `exp4`** (`12 → 6 → 3 → 2`) — 10 Hz 18 → 29 NNB | 30 | **1,079,097 ± 11,280** | **+232,055** | **100.0% (30/30)** | **67.2%** | **96.8 / 112.6 ms** |

Key Phase 4 takeaways:
- **Decisive win on every single regime — and faster than old `tmt6`:** Production `exp2` beat `HEAD tmt6` by **+31k to +136k** across all 9 regimes (including all three unseen speeds at 100% goal!) while running **~30% faster** on every NB regime (39–44 ms mean vs. 58–65 ms) and cutting p95 latency below 55 ms everywhere.
- **Production engineering paid an extra ~15–20% speedup over the Phase 2 prototype:** Keeping the extended lossless TT active across Stages 2–4, eliminating double Stage-0 evaluations, and removing per-thread false sharing lowered `exp2` from ~49–57 ms down to ~39–44 ms, `exp3` from ~137 ms (p95 163 ms) down to ~116–119 ms (p95 139–145 ms), and 7-thread NNB `/precompute` `exp4` to **96.8 ms mean / 112.6 ms p95** while clearing **1,079,097** with **30/30 (100%) survival to Level 29**.

---

### Phase 5 (`CPP-5`) Production `PRECOMPUTE` Live-Play Discipline Baselines (Completed December 26, 2026)

Full-game end-to-end production `PRECOMPUTE` benchmark ([bench_disciplines.cpp](../../experimental/cpp_distill/bench_disciplines.cpp), commit `e0a125b`) calling `mainProcess(..., PRECOMPUTE)` directly on every move with sequential games (uncontended 7-thread precompute per move) across the 4 live-play disciplines from Level 18 to 230 lines (`expectimaxDepth = 4`, default stage breadths, `timeBudgetMs = 160`, `aggro = aggro`) on Apple M4 Pro (14-core CPU, run via [run_cpp.py](../../run_cpp.py)).

Batch 1 (`task-34`, 130.9 minutes) ran 50 paired games (seeds 800,000–800,049) across all 4 disciplines; Batch 2 (`task-84`, 98.8 minutes) ran 50 additional disjoint paired games (seeds 800,050–800,099) across the 3 DAS disciplines to tighten their standard errors.

#### 1. Combined Full-Game Summary (100 Games for DAS Disciplines, 50 Games for 30 Hz)

| Discipline | Label | Games | Mean Score | Median Score | Survivor-Only Mean | Goal (>= 230 Lines) | Mean Lines | TRT | Adjustment Rate | Move Latency (mean / p50 / p95 / max ms) | Over Budget (> 160 ms) | Deaths `[<130 / 130–169 / 170–199 / 200–226 / 227+]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `das_noqt_nnb` | DAS, no quicktap, NNB (`X.....`, 60-frame RT) | 100 | **1,038,682 ± 10,641** | 1,060,990 | 1,056,520 ± 6,751 | 94/100 (94.0%) | 227.9 | 65.7% | 0.0% | 68.0* / 65.7 / 75.6 / 115.1* | 0.00%* | `[0 / 2 / 3 / 1 / 0]` |
| `das_noqt_18f` | DAS, no quicktap, 18-frame RT (`X.....`) | 100 | **1,126,648 ± 20,906** | 1,183,950 | 1,193,355 ± 5,967 | 88/100 (88.0%) | 219.9 | 76.5% | 29.0% | 68.5 / 68.5 / 78.8 / 130.9 | 0.00% | `[6 / 2 / 3 / 1 / 0]` |
| `das_qt8_18f` | DAS + 8-high quicktap, 18-frame RT (`X..`) | 100 | **1,179,223 ± 21,255** | 1,224,580 | 1,241,888 ± 6,128 | 86/100 (86.0%) | 221.1 | 80.1% | 28.6% | 70.0 / 70.0 / 80.5 / 126.5 | 0.00% | `[5 / 2 / 2 / 3 / 2]` |
| `hz30_18f` | 30 Hz tap/roll, 18-frame RT (`X.`) | 50 | **1,348,954 ± 6,627** | 1,352,800 | 1,350,701 ± 6,525 | 49/50 (98.0%) | 231.1 | 88.2% | 23.8% | 69.8 / 68.9 / 83.5 / 110.5 | 0.00% | `[0 / 0 / 0 / 0 / 1]` |

*\*`das_noqt_nnb` Batch 2 experienced a single 131-second OS pause on 1 of ~57,000 moves (Batch 1 mean was 65.7 ms, max 115.1 ms, 0.00% over budget; Batch 2 p50 was 65.8 ms, p95 75.7 ms). The p50/p95 columns report the 50/50 batch averages and max excludes that single OS pause.*

#### 2. Paired Differences Across 100 Identical Seeds (800,000–800,099)

| Comparison | Paired Mean Score Delta | Significance | Head-to-Head Wins |
|---|---:|---:|---:|
| `das_noqt_18f` − `das_noqt_nnb` | **+87,966 ± 21,371** | **+4.12σ** | 87/100 |
| `das_qt8_18f` − `das_noqt_18f` | **+52,574 ± 28,639** | **+1.84σ** | 73/100 |
| `das_qt8_18f` − `das_noqt_nnb` | **+140,540 ± 22,741** | **+6.18σ** | 90/100 |

#### 3. Key Takeaways
- **Live-game latency has comfortable headroom:** Across all 350 games (~200,000 production `PRECOMPUTE` calls), mean latency stayed at **66–70 ms** with p95 at **76–84 ms** and max normal move time at **110–131 ms** — well inside the 160 ms budget (0.00% normal over-budget rate).
- **Early top-outs drive nearly all of the DAS 18-frame RT score variance:** Under `aggro = aggro`, both 18-frame RT DAS disciplines traded survival (86–88% goal vs. 94.0% for `das_noqt_nnb` and 98.0% for `hz30_18f`) for large TRT gains (+10.8% and +14.4% over NNB), with 5–6 top-outs occurring before Level 19 transition (< 130 lines). Conditioning on games that reach 230 lines collapses the standard error from ~±21k down to **±6.0k–6.1k**, revealing clean monotonic scaling: **1,056.5k** (`das_noqt_nnb`) → **1,193.4k** (`das_noqt_18f`) → **1,241.9k** (`das_qt8_18f`) → **1,350.7k** (`hz30_18f`).
- **Mid-air adjustment rate (~24–29%) reflects realized deviations from the winning phantom's default placement:** `PRECOMPUTE` still runs full optimal phantom selection over all reachable mid-air adjustments across all 7 next pieces, and the winning phantom's `Default` placement naturally aligns with the modal next-piece branch (`continue` pays zero `adjustmentInputCost`), so only non-default branches increment the realized adjustment counter.
