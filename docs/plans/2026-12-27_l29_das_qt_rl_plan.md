# Level 29 Killscreen Pure-RL Plan — DAS + QuickTap (NNB)

**Date:** December 27, 2026  
**Status:** Planned — Ready for Phase 0 Implementation  
**Hardware:** Apple MacBook Air M5 (16 GB unified memory, PyTorch MPS float32, C++ `.dylib` via `ctypes`).  
**Companion References:**
- [shared_glossary.md](../shared_glossary.md) — Definitions of shared NES Tetris, neural network, and RL terms (DAS, NNB, NB, TRT, MDP, OOD, SE).
- [DAS_explainer.md](../DAS_explainer.md) — Frame-exact NES DAS charge rules, wall charges, holding through fall, and quicktap mechanics.
- [completed_2026-12-26_12hz_killscreen_rl_plan.md](completed_2026-12-26_12hz_killscreen_rl_plan.md) — Completed 12 Hz Level 29 upper-bound experiment (78.3k–79.7k 1-ply, 90.9k 2-ply, 43.5 mean lines, 5.3% TRT, left-biased `c3`/`c2` wells).
- [time_estimation.md](../time_estimation.md) — Same-host Air M5 MPS throughput reference and ±25% ETA accountability scoreboard.

**Local Abbreviations:** **QT** (QuickTap — releasing D-pad after the second-to-last DAS shift and tapping on the 2nd frame, `X.X`, to reach one extra column at the cost of resetting DAS charge to 0); **Teq** (Level 29 Tetris equivalent = 36,000 NES points = 30 Singles = 12 Doubles = 4 Triples).

---

## 1. Scientific Questions & Regime

**Regime:** Empty-board stationary fixed **Level 29** (gravity = 1 row/frame), **NNB** (no reaction-time next-box branching), uncapped (`max_lines = 0`, γ = 1.0, authentic Level 29 NES scoring), under **frame-exact NES DAS + QT physics** from [das_rt_move_gen.hpp](../../experimental/das_tablebase/das_rt_move_gen.hpp):
- **Move rules:** Continuous 10 Hz DAS hold, 7.5 Hz independent-thumb slow-taps (`dpadGapFrames = 7`, `rotGapFrames = 7`), `X.X` final-shift quicktaps (`enableQuicktaps = true`, `quicktapDelayFrames = 2`), pole vaults (`enablePoleVaults = true`), overhang tucks (`enableTucks = true`), and exact frame-level wall-charge / hold-through-fall charge recovery (`dasCharge ∈ 0..16`).
- **Why NNB (`reactionTime = 0`) instead of 18-frame reaction time:** Measured on 2,000 realistic Level 29 boards (height ≤ 7) with `das_rt_move_gen.hpp`, 97% of legal placements lock strictly before frame 18 (16.3 of 16.8 moves) because pieces drop 1 row/frame. Treating Level 29 as NNB captures authentic human killscreen play cleanly while keeping all cross-piece DAS charge dynamics intact.
- **Starting DAS charge on empty board:** Start every new game at full charge (`dasCharge = 16`, matching holding through ARE into piece 0; configurable if we ever want to probe cold `das = 0` starts).

**Core Scientific Questions:**
1. **How close does DAS + QT come to the 12 Hz upper bound?** On 12 Hz, `conv_row_s` converged to 78.3k–79.7k (43.5 mean lines, 5.3% TRT) at 1-ply and 90.9k (48.8 mean lines) at 2-ply. How much does losing independent 12 Hz taps cost when the agent can still quicktap and wall-charge?
2. **Does DAS charge management reshape strategy?** Does the agent actively seek wall-charge surfaces (for example, keeping a slight right-wall or mid-stack step to recover `das = 16` after quicktaps), and do Tetrises remain viable (~5% TRT) or collapse under DAS + QT constraints?
3. **Can a 1-ply neural network learn sharp DAS reachability cliffs, or does it need explicit physics help?** On Level 29, one row of height difference in a blocking column can flip a `das = 10` or `das = 0` placement from playable to dead. Comparing 1-ply predictions against exact 2-ply C++ DAS reachability will quantify whether raw DAS inputs learn a fuzzy boundary and whether exact reachability input planes or selective 2-ply on `dasAfter < 15` close the gap.

---

## 2. Core Architectural Insight & Measured Cost

In tablebase solves (`solve_rt_20row`), `das_rt_move_gen.hpp` was the primary wall-time bottleneck because table lookups cost ~5 ns. In pure-RL NN training, MPS forward and backward passes cost ~400 µs per game-step (~100 ms per 256-game tick), whereas single-threaded `das_rt_move_gen.hpp` at Level 29 (`gravity = 1`, `reactionTime = 0`, `enableQuicktaps = true`) was directly measured on Air M5 at:
- **1.86–2.08 µs per call** (~0.5 ms per 256-game tick — under 0.5% of wall time).
- **16.8–18.9 unique placements per move** (slightly fewer boards per MPS tick than 12 Hz's ~19.5).

Because higher ending DAS charge strictly dominates lower ending DAS charge for the same `(rot, x, y)` placement in NES Tetris (a player can always release/tap to reset charge to 0 on demand), `das_rt_move_gen.hpp` at `reactionTime = 0` maps every legal candidate move to **one unique `(afterBoard b', max dasAfter d')` pair** (`d' ∈ 0..16`). This gives two major advantages over tablebases:
1. **Exact `0..16` DAS tracking with zero extra trunk passes:** Feeding `dasAfter` directly into Layer 0 of `ConvRowTransformer` (via dedicated DAS global features rather than reusing zeroed line-cap slots) lets every convolutional and Transformer layer attend directly to stack-height vs. DAS-charge interactions at 1.00× the MPS cost of 12 Hz.
2. **Same `next_piece` Retrace(λ) formulation:** The Markov state at piece spawn is `(board b, curPiece c, startDas d)`, and the 7-head network predicts `V(b, d, q)` for each possible next piece `q ∈ 0..6`, with only 1 extra `uint8` byte (`start_das`) stored per replay transition.

---

## 3. Ordered Experiment Plan

### Phase 0 — C++ DAS + QT Move-Gen Wiring, Exact Charge Bookkeeping & Tests
**Goal:** Add an explicit `das_qt` input mode to the `tabula_rasa_pilot` C++ environment, replay buffer, model globals, and `deep_search.py` while keeping all existing `10hz` / `12hz` / `30hz` paths 100% backwards-compatible.

**What's involved:**
- **`experimental/tabula_rasa_pilot/selfplay_env.cpp`:**
  - Include `experimental/das_tablebase/das_rt_move_gen.hpp` and hold a cached `das::DasRtMoveTables` instance when DAS mode is enabled (`gravity = getGravity20(startLevel)`, `reactionTime = 0`, `enableQuicktaps = true`, `enableSlowTaps = true`, `enablePoleVaults = true`, `enableTucks = true`).
  - Add `int dasCharge = 16;` to `GameState` (initialized to 16 on reset, updated to `ce.dasAfter` on `tr_env_step`), and expose `uint8_t *out_das` alongside `out_rows` / `out_piece` / `out_lines` / `out_level` in a clean `_ex` expand API (`tr_env_expand_das`, `tr_env_expand_2ply_das`, `tr_expand_boards_all7_das`), plus tracking per-episode quicktap / low-DAS counts (`qtMoves`, `lowDasMoves`, `wallChargeMoves`) in diagnostics.
  - Ensure terminal dead-spawn checks (`anyPieceHasLegalMove`) and 2-ply expansions use exact `dasAfter` (`d'`) rather than assuming full DAS.
- **`experimental/tabula_rasa_pilot/train_pilot.py`, `run_multi_arm.py`, `deep_search.py`:**
  - Add explicit `--input-speed das_qt` (plus explicit `--das-qt` metadata in checkpoints so `validate_init_ckpt_payload` rejects cross-speed mismatches).
  - Extend `ReplayBuffer` and `PendingEpisodeQueue` to store `das` (`uint8`, defaulting to 16 when unused) and pass explicit DAS globals into `ConvRowTransformer` via dedicated global inputs: `[das / 16.0, 1[das <= 5], 1[das >= 10], 1[das >= 15]]` (cleanly separated from line-cap globals so parameters never overload meanings).
  - Verify `seed_max_h = 5` uniform well seeding (`c2..c8`) has zero dead starts and playable vertical-I reachability under DAS + QT at `das = 16`.
- **Verification & Gate:**
  - Compile cleanly (`-Wall -Wextra -Werror`) and add unit tests in `selfplay_env_test.cpp`, `test_multi_arm.py`, and `test_deep_search.py` verifying: (1) 0-mismatch parity of `tr_env_expand_das` vs. `DasRtMoveTables::searchRt` across `das ∈ {0, 5, 10, 14, 15, 16}`, (2) exact `dasCharge` propagation across `tr_env_step` and `tr_env_expand_2ply_das`, (3) exact quicktap (`dasAfter = 0`) vs. wall-charge (`dasAfter = 16`) transitions, and (4) full existing test suite still passes.
  - Mandatory 3-reviewer code audit (**Logic**, **Perf & Scale**, **Readability**) before launching training.

**Estimated effort / compute:** ~1–2 min compile + unit tests (zero training compute).

---

### Phase 1 — Zero-Prior Baseline Pilot (`0 → 12k` Steps) & DAS-Cliff Fuzziness Diagnostic
**Goal:** Establish the first pure-RL DAS + QT baseline (`conv_row_s`, 411k params) and **empirically measure** whether raw DAS globals produce a fuzzy 1-ply DAS reachability boundary before adding any extra physics features or search complexity.

**What's involved:**
- **Experiment 1A — Cold 12k Pilot (`l29_dasqt_s_12k`):**
  - Train `conv_row_s` (`next_piece`, stationary Level 29, `hl = [-1.5, 10.0] × 128`, `td_lambda = 0.85`, `regret_scale = 0.06`, `min_tau = 0.01`, `max_tau = 0.10`, `replay_ratio = 2.5`, `batch_size = 512`, `num_games = 256`, `lr = 3e-4 → 3e-5`, `seed = 2912`, `eval_seed = 90M`, `final_eval_seed = 91M`).
  - Use our proven 12 Hz recipe upfront: **30% persistent uniform random-well exploring starts across physically Tetris-capable columns** (verify exact Tetris-capable column range for DAS + QT at `das = 16` in Phase 0 — likely `c2..c8` or `c3..c7` depending on quicktap reach!).
  - **Air M5 ETA (isolated, anchored on `l29_12hz_free_s_12k` 18.7m in [time_estimation.md](../time_estimation.md)):** **~19.5 min** (~18–21 min isolated).
- **Experiment 1B — DAS-Cliff Fuzziness & Strategy Diagnostic (~2–3 min):**
  - Run a paired **100-game 1-ply vs. `full_2ply` (`k1 = 5`)** eval on `l29_dasqt_s_12k` (`seed = 91M`) and compare the 2-ply gain against 12 Hz's +8k–11k jump.
  - Run a **direct DAS-penalty calibration probe** on 500 real self-play boards where quicktaps or non-wall placements drop `das` from 15 → 10 or 15 → 0:
    - Measure correlation, MAE, and sign agreement between the 1-ply NN's predicted penalty `V_1ply(b', 15) − V_1ply(b', d')` and exact 2-ply C++ physics `V_2ply(b', 15) − V_2ply(b', d')`.
    - Log move-level behavior: quicktap frequency (`MOVE_FLAG_QUICKTAP`), wall-charge frequency (`MOVE_FLAG_WALL_CHARGE`), average incoming `dasCharge` distribution, stack profile `AvgH[0..9]`, and `V(c_w_H4, I)` across viable wells.

**Decision Gate after Phase 1:**
- Inspect the Phase 1B fuzziness probe before choosing between proceeding straight to Phase 2 convergence vs. running Phase 3 physics-upgrade A/Bs first.

---

### Phase 2 — Convergence Run (`12k → 36k` Seeded + `36k → 48k` Unseeded Polish)
**Goal:** Bring the baseline DAS + QT `conv_row_s` model to full 1-ply convergence on the exact same schedule validated in the 12 Hz study, so any Phase 3 upgrade is judged against a converged baseline (never an under-converged 12k model).

**What's involved:**
- **Experiment 2A — Continuation (`12k → 36k`, `l29_dasqt_s_cont36k`):**
  - Matched to `l29_12hz_randwell_s_cont36k` (`lr = 1.5e-4 → 1.5e-5`, `td_lambda = 0.88`, `replay_capacity = 200,000`, 30% random-well starts).
  - **Air M5 ETA (isolated, anchored on `free_s_cont36k` 43.6m):** **~43.5 min** (~40–47 min isolated).
- **Experiment 2B — Unseeded Polish (`36k → 48k`, `l29_dasqt_s_polish48k`):**
  - Matched to `l29_12hz_randwell_s_polish48k` (`phase2_seed_frac = 0.0`, `lr = 1.0e-4 → 1.0e-5`, `td_lambda = 0.90`, `replay_capacity = 250,000`).
  - **Air M5 ETA (isolated, anchored on `polish48k` 22.5m):** **~22.0 min** (~20–24 min isolated).
- **Experiment 2C — Converged 1-Ply vs. 2-Ply & DAS-Cliff Re-Probe (~5 min):**
  - 500-game 1-ply held-out evaluation (`seed = 91M`), 100-game `full_2ply` (`k1 = 5`) evaluation, and repeat of the Phase 1B `V_1ply` vs. `V_2ply` DAS-penalty calibration probe at full convergence.

---

### Phase 3 — Crisp-Physics Upgrades *(Conditional on Phase 1–2 Fuzziness Diagnostic)*
Only run if Phase 1B / 2C shows a meaningful 1-ply DAS-cliff blur (large `V_1ply` vs. `V_2ply` DAS-penalty MAE or an outsized 2-ply jump specifically on `dasAfter < 15` decisions). Every upgrade is tested as a clean **1-variable A/B** against the Phase 2 baseline on `seed = 91M`.

- **Experiment 3A — Exact C++ DAS-Reachability Input Plane(s) (Zero Search Overhead):**
  - **Idea:** Compute an exact, fast (~0.5–1 µs) C++ spatial reachability representation for `(b', d')` — for example, a 20×10 binary mask of cells reachable by a reference piece / column-reachability profile (or per-column reachable ceiling under `d'`, plus whether each column is legally reachable without a hole/collision) — and feed it directly as an extra input channel alongside `filled`, `coord_row`, `coord_col`.
  - **Why test this first:** Keeps 1-ply inference at full speed (~1.00× MPS cost, ~20 min for 12k / ~43 min for 24k) while removing the burden of mentally simulating DAS frame timelines inside conv weights.
  - **Falsification check:** Compare both 1-ply score AND `V_1ply` vs. `V_2ply` DAS-penalty MAE against the raw-`das`-globals baseline at equal step budget.

- **Experiment 3B — Selective 2-Ply on DAS Loss (`dasAfter < 15`) & 2-Ply Self-Distillation:**
  - **Idea:** The exact RL counterpart to production's `lossDasPenalty` — extend `selective_2ply` with a `--ply2-on-das-loss` trigger so exact 2-ply C++ DAS search automatically fires whenever any top-`k1` candidate drops DAS below 15 (evaluating the exact next-piece reachability and wall-charge recovery for all 7 next pieces).
  - **Two ways to use it:**
    1. **Runtime inference:** Fast selective 2-ply at play time (fires only when a quicktap or DAS-losing move is genuinely in contention, keeping average latency low).
    2. **Training / distillation:** Harvest exact 2-ply Q-values on DAS-loss decisions (reusing `harvest_2ply_7head.py` / `distill_2ply.py` extended for `das_qt`) and distill those crisp physics targets back into the 1-ply network.
  - **Air M5 ETA:** Time a 30-second slice first before quoting (Rule 5), since wall time depends directly on the empirical trigger rate of `dasAfter < 15` moves.

---

### Phase 4 — Optional Capacity Upgrade (`rc_m`) & Live Inspector Integration
**Goal:** Once the best DAS + QT training recipe is locked on `conv_row_s` (411k), see how much higher DAS + QT killscreen play goes with column-aware attention and wire it into the live browser viewer.
- **Experiment 4A — `conv_rowcol_m` (`rc_m`, 979k params with explicit column tokens):** Column tokens are especially natural for DAS + QT because reachability is inherently per-column (blocking spikes in column `c` cut off everything outside `c`). Time a 30-second Air M5 slice first before quoting full 24k–36k training time.
- **Experiment 4B — Live Inspector Wiring:** Extend `inspector_moves_lib.cpp` and `inspector_server.py` with `das_qt` support (showing incoming `dasCharge`, per-move `dasAfter`, and `[QT]` / `[WC]` move tags in `inspector.html`) so we can watch the DAS + QT policy play and inspect its wall-charge vs. quicktap trade-offs live.

---

## 4. Progress Checklist
- [ ] **Phase 0:** Wire `das_rt_move_gen.hpp` (`rt = 0`, `enableQuicktaps = true`, exact `das ∈ 0..16`) into `selfplay_env.cpp`, `train_pilot.py`, `run_multi_arm.py`, `deep_search.py` + full unit/parity tests + 3-reviewer code audit
- [ ] **Phase 1:** Run `l29_dasqt_s_12k` (Est. 19.5m isolated) + DAS-cliff fuzziness diagnostic (`V_1ply` vs. `V_2ply` penalty probe + 100g 2-ply eval)
- [ ] **Phase 2:** Converge baseline (`12k → 36k` Est. 43.5m + `36k → 48k` unseeded polish Est. 22.0m) + converged DAS-cliff probe
- [ ] **Phase 3 (conditional):** A/B test exact C++ DAS-reachability input plane (3A) and/or `selective_2ply` on `dasAfter < 15` + 2-ply distillation (3B)
- [ ] **Phase 4 (optional):** Scale winning recipe to `rc_m` (979k) + wire `das_qt` into the live NN Inspector
