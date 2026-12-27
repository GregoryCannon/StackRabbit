# Level 29 Killscreen Pure-RL Plan — DAS + QuickTap (NNB)

**Date:** December 27, 2026  
**Status:** Complete — Phases 0–4 Implemented, Verified, and Documented (`rc_s` Champion + `rc_m` Scaling + Selective 2-Ply on DAS Loss + Live NN Inspector)  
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

**Phase 0 Verification Results:**
- **Exact Level 29 DAS + QT vertical-I well reachability (`das = 16`):**
  - Empty board: cols `1..9` reachable (`c1`/`c9` end at `das = 10`, `c2..c8` at `das = 15..16`).
  - Height-4 solid shelf: `c0` unreachable; `c1` and `c9` Tetris-capable via QuickTap (`dasAfter = 0`); `c2..c8` Tetris-capable with `dasAfter = 16`.
  - Height-5 solid shelf: **exactly `c2..c8` remain Tetris-capable** (all ending at `dasAfter = 16`; `c0`, `c1`, `c9` unreachable). Verified across 2,800 sampled `seed_well_range = 2:8` (`seed_max_h = 5`) boards: zero holes, all 7 pieces legal, 100% vertical-I well reachability.
- **Model choice (`rc_s` from the start):** Directly benchmarked on Air M5 MPS (`fp32`, `global_dim = 10`, `infer(5120)` / `train(512)`):
  - `s` (411k, 21 tokens): `75.8 ms` infer / `24.2 ms` train (`1.00×` → ~19.5m / 12k, ~85m / 48k).
  - **`rc_s` (492k, 31 tokens: 20 rows + 10 columns + 1 DAS global):** `106.1 ms` infer / `34.2 ms` train (**1.40×** → **~27.5m / 12k**, **~119m / 48k**). Selected as the primary architecture from step 0 because DAS + QT reachability is fundamentally per-column blocking + wall height, while leaving ~3.5 hours inside the 6-hour autonomous budget for Phase 3/4.
  - `rc_m` (946k, 31 tokens): `208.0 ms` infer / `63.6 ms` train (`2.71×` → ~53m / 12k, ~230m / 48k).
- **Tests & 3-Reviewer Code Audit:** Compiled cleanly (`-Wall -Wextra -Werror`) and passed full `selfplay_env_test`, `test_train_pilot.py`, `test_deep_search.py`, and `test_multi_arm.py`. Independent 3-reviewer audit (**Logic & Physics**, **Perf & Scale**, **Readability & API**) returned **0 HIGH** findings; all MEDIUM findings (precomputed `(17, 4)` CPU DAS LUT in `build_raw_inputs`, legacy `tr_env_expand`/`tr_env_expand_2ply`/`expand_2ply` `DasQt` rejection, `checked_int_array` mod-256 narrowing guards, `das_qt` + `seam_ckpt` mutual exclusion, `model_uses_das_globals` centralization, Python expand/stats deduplication, and fail-fast guards in sibling loaders) were fixed and re-verified on the full test suite.

**Estimated effort / compute:** ~1–2 min compile + unit tests (zero training compute).

---

### Phase 1 — Zero-Prior Baseline Pilot (`0 → 12k` Steps, `rc_s`) & DAS-Cliff Fuzziness Diagnostic
**Goal:** Establish the first pure-RL DAS + QT baseline (`rc_s`, 491,720 params, row+column tokens) and **empirically measure** whether raw DAS globals + column tokens produce a crisp or fuzzy 1-ply DAS reachability boundary before adding extra physics features or search complexity.

**What's involved:**
- **Experiment 1A — Cold 12k Pilot (`l29_dasqt_rc_s_12k`):**
  - Train `rc_s` (`next_piece`, stationary Level 29, `hl = [-1.5, 10.0] × 128`, `td_lambda = 0.85`, `regret_scale = 0.06`, `min_tau = 0.01`, `max_tau = 0.10`, `replay_ratio = 2.5`, `batch_size = 512`, `num_games = 256`, `lr = 3e-4 → 3e-5`, `seed = 2912`, `eval_seed = 90M`, `final_eval_seed = 91M`, 30% persistent uniform `c2..c8` starts at `seed_max_h = 5`).
  - **Air M5 ETA (isolated, anchored on `l29_12hz_free_s_12k` 18.7m × measured 1.40× `rc_s`/`s` ratio):** **~27.5 min** (~25–30 min isolated).
- **Experiment 1B — DAS-Cliff Fuzziness & Strategy Diagnostic (~3.5 min):**
  - Run `probe_das_cliff.py` on `l29_dasqt_rc_s_12k/free/latest.pt`: paired 100g 1-ply vs. `full_2ply` (`k1 = 5`) on `seed = 91M`, 500-board `V_1ply(b', 15) − V_1ply(b', d')` vs. exact `V_2ply(b', 15) − V_2ply(b', d')` calibration probe, QT%/WC%/LowD%/incoming-DAS histogram, stack profile `AvgH[0..9]`, and `V(c_w_H4, I)` at `das ∈ {16, 10, 0}`.

**Phase 1 Results (`l29_dasqt_rc_s_12k`, 26.2m train + 1.4m probe = 27.6m actual vs. 31.0m est, −11.0% Merit):**
- **Air M5 MPS throughput (`rc_s`, 491,720 params):** Rock-solid `467–470 opt/min` (`28k boards/s`, flat 2.15 GB MPS driver RAM, zero thermal dip across 26m).
- **500-game held-out empty-board eval (`seed = 91,000,000`, 1-ply, `latest.pt` EMA):**
  - **Mean score:** **37,979 ± 1,197** (median 39,600, max 163,200), **13.1 mean lines**, **19.7% TRT** (`best.pt` online: 36,419 ± 1,196, 12.3L, 20.4% TRT).
  - **Emergent DAS + QT mechanics (zero priors):** **20.0% QuickTaps**, **62.9% Wall-Charges**, **30.5% Low-DAS endings (`d' < 15`)**, mean incoming DAS **11.88** (`d = 16`: 69.0%, `d = 0`: 21.8%, `d = 10..14`: 5.9%, `d = 15`: 2.2%, `d = 1..9`: 1.1%).
  - **Stack profile (`AvgH[0..9]`):** `[3.00, 3.38, 3.31, 3.41, 5.26, 6.13, 6.59, 6.14, 5.69, 4.35]` — organic left-side `c3`/`c2` well (`c3: 40%` of Tetrises) paired with a taller right-side wall-charge pyramid (`c5..c8`).
- **Paired 100g 1-ply vs. `2ply_k5` (`seed = 91,000,000`):**
  - 1-ply: 40,056 ± 2,660 (12.9L, 22.7% TRT) vs. `2ply_k5`: 42,564 ± 2,672 (15.0L, 18.4% TRT, 12.57 ms/mv, 47.8k uniq b/s, dedup 1.05×) → **+2,508 ± 3,203 (+0.8σ, +6.3%)**.
- **500-board reservoir-sampled DAS-cliff calibration probe (`mean maxH = 9.36`, `p90 = 16`, `mean piece = 29.6`):**
  - All `d' < 15` (`n = 500`): `mean_1ply = 0.0419 Teq` (1,507 pts) vs. `mean_2ply = 0.0397 Teq` (1,430 pts), **Pearson r = 0.811**, **MAE = 0.0168 Teq** (605 pts), **100.0% sign agreement** (`149/149` boards with `|delta_2ply| ≥ 0.05`).
  - QuickTap moves (`n = 263`): `r = 0.822`, `MAE = 0.0169 Teq`, `100.0%` sign agreement (`88/88`). Mid-DAS `1..14` (`n = 142`): `r = 0.786`, `MAE = 0.0144 Teq`, `100.0%` (`32/32`).
- **Exact H4-shelf cliff learning (`V(c_w_H4, I)` in Teq):**
  - `das = 16`: `c0 = 0.152`, `c1 = 0.908`, `c2..c8 = 1.833–1.909`, `c9 = 1.429` (razor-flat across all 7 wall-charge Tetris wells; exact QT penalty on `c1`/`c9`).
  - `das = 10`: `c2..c8 = 1.743–1.891`, `c1 = 0.784`, `c9 = 1.163`.
  - `das = 0`: `c3..c7 = 1.870–1.903`, while `c2` drops sharply to `1.450` and `c8` drops to `1.387` — `rc_s` learned the exact 1-column `das = 0` reachability cliff purely from RL!

---

### Phase 2 — Convergence Run (`12k → 36k` Seeded + `36k → 48k` Unseeded Polish)
**Goal:** Bring the baseline DAS + QT `rc_s` model to full 1-ply convergence on the exact same schedule validated in the 12 Hz study, so any Phase 3/4 upgrade is judged against a converged baseline (never an under-converged 12k model).

**What's involved:**
- **Experiment 2A — Continuation (`12k → 36k`, `l29_dasqt_rc_s_cont36k`):**
  - Matched to `l29_12hz_randwell_s_cont36k` (`lr = 1.5e-4 → 1.5e-5`, `td_lambda = 0.88`, `replay_capacity = 200,000`, `max_pieces = 600`, 30% `c2..c8` starts).
  - **Air M5 ETA (isolated, re-anchored on Phase 1A `468 opt/min` with ~5% soak → `~445 opt/min`):** **~55.5 min** (`52–59 min`).
- **Experiment 2B — Unseeded Polish (`36k → 48k`, `l29_dasqt_rc_s_polish48k`):**
  - Matched to `l29_12hz_randwell_s_polish48k` (`phase2_seed_frac = 0.0`, `lr = 1.0e-4 → 1.0e-5`, `td_lambda = 0.90`, `replay_capacity = 250,000`, `max_pieces = 800`, `eval_max_pieces = 1600`).
  - **Air M5 ETA (isolated, soaked `~440 opt/min`):** **~29.0 min** (`27–31 min`).
- **Experiment 2C — Converged 1-Ply vs. 2-Ply & DAS-Cliff Re-Probe (~3.5 min):**
  - 500-game 1-ply held-out evaluation (`seed = 91M`), 100-game `full_2ply` (`k1 = 5`) evaluation, and repeat of the Phase 1B `V_1ply` vs. `V_2ply` DAS-penalty calibration probe at full convergence. **Combined Phase 2 ETA: 88.0 min.**

**Phase 2 Results (`83.2m` actual vs. `88.0m` est, −5.5% Merit):**
- **Stage 2A (`l29_dasqt_rc_s_cont36k`, `12k → 36k`, 53.2m actual vs. 55.5m est):**
  - Sustained `457 opt/min` (`28.5k b/s`, flat 2.15 GB MPS).
  - 500g held-out (`seed = 91M`, `latest.pt` EMA): **41,573 ± 1,304** (med 40,200, max **231,000**, **16.9 mean lines**, 14.1% TRT, 20.0% QT, 62.7% WC, 30.6% LowD, 11.85 AvgD).
- **Stage 2B (`l29_dasqt_rc_s_polish48k`, `36k → 48k` unseeded polish, 28.0m actual vs. 29.0m est):**
  - Sustained `439 opt/min` incl. 6×200g dev evals (dev EMA peaked at **47,679** / 19.3L at `opt10000`, 46,626 at `opt12000`, flat 2.16 GB MPS).
  - 500g held-out (`seed = 91M`, `latest.pt` EMA): **42,236 ± 1,245** (med **41,400**, max 170,400, **17.4 mean lines**, 13.5% TRT, 20.1% QT, 62.8% WC, 30.5% LowD, 11.83 AvgD; `best.pt` online: 40,734 ± 1,213, 16.7L).
- **Stage 2C Converged DAS-Cliff Fuzziness Diagnostic (`das_cliff_probe_48k.json`, 2.0m):**
  - **Paired 100g 1-ply vs. `2ply_k5` (`seed = 91M`):** 1-ply `46,974` vs. `2ply_k5` **48,114 ± 3,476** (med 44.1k, max **252,600**, **19.8 mean lines**, 13.5% TRT, 21.5% QT, 61.9% WC, 13.46 ms/mv, dedup 1.04×) → **+1,140 ± 4,023 (+0.3σ, +2.4%)**.
  - **500-board reservoir-sampled DAS-penalty calibration (`mean maxH = 9.45`, `p90 = 17`, `mean piece = 37.2`):**
    - All `d' < 15` (`n = 500`): `mean_1ply = 0.0430 Teq` (1,548 pts) vs. `mean_2ply = 0.0427 Teq` (1,536 pts, **mean bias 12 NES pts**), **Pearson r = 0.849**, **MAE = 0.0158 Teq** (569 pts), **100.0% sign agreement (`167/167`)**.
    - `d' == 0` (`n = 353`): `r = 0.866`, `MAE = 0.0163 Teq`, `100.0%` (`136/136`). QuickTaps (`n = 249`): `r = 0.856`, `MAE = 0.0167 Teq`, `100.0%` (`105/105`). Mid-DAS `1..14` (`n = 147`): `r = 0.714`, `MAE = 0.0145 Teq`, `100.0%` (`31/31`).
  - **H4-shelf exact cliff learning (`V(c_w_H4, I)` in Teq):**
    - `das = 16`: `c0 = 0.190`, `c1 = 1.168`, `c2..c8 = 2.009–2.063`, `c9 = 1.892`.
    - `das = 0`: `c0 = 0.118`, `c1 = 0.785`, `c2 = 1.476`, **`c3..c7 = 2.069–2.099`**, `c8 = 1.591`, `c9 = 0.880`.
  - **Stack profile (`AvgH[0..9]`):** `[2.91, 3.11, 2.86, 3.16, 5.12, 6.00, 6.13, 5.63, 5.42, 4.63]` — clean left-side `c2/c3` well paired with right-side wall-charge shelf (`d = 16`: 68.0%, `d = 0`: 23.3%, `d = 10..14`: 5.5%).
- **Phase 2C Decision Gate Verdict → Branch B:** `rc_s` with raw 4-slot DAS globals + column tokens already achieves razor-sharp 1-ply DAS-cliff calibration (`MAE = 0.0158 Teq` vs. `0.15` threshold, `100.0%` sign agreement, `12 pts` mean bias). Follow-up ceiling probe (`task-355`, `seed = 91M`) confirmed:
  - `1ply` (200g): **42,858 ± 1,908** (17.9L, 13.1% TRT, `0.43 ms/mv`)
  - `2ply_k5` (200g): **45,825 ± 2,265** (19.4L, 12.7% TRT, `12.55 ms/mv`, **+2,967 ± 2,583** vs. 1-ply)
  - `2ply_all` (`k1 = 0`, 100g): **48,684 ± 3,506** (19.8L, 13.9% TRT, `47.67 ms/mv`, only +570 over `2ply_k5` on the same 100 games — confirming `k1 = 5` captures nearly all of full 2-ply and 1-ply value ordering is tight).
  - Phase 3A extra reachability input planes are skipped; proceed to **Branch B**: **Phase 4A (`rc_m`, 946k params)** capacity scaling (45s Air M5 slice measured `171 opt` in `0.75m` → ~235–245 opt/min soaked; `0 → 24k` Est. 104.5m + 4.5m probe = 109.0m, followed by `24k → 36k` unseeded polish Est. 54.5m), then **Phase 3B (`--ply2-on-das-loss` Pareto benchmark)** and **Phase 4B (live NN Inspector wiring)**.

---

### Phase 3 — Crisp-Physics Upgrades *(Branch B: 3A Skipped, 3B Pareto Measured)*
Because Phase 2C showed razor-sharp 1-ply DAS-cliff calibration (`r = 0.849`, `MAE = 0.0158 Teq`, `100.0%` sign agreement on `167/167` boards, `12 pts` mean bias), **Experiment 3A** (extra C++ DAS-reachability input planes) was skipped in favor of **Branch B** (Phase 4A `rc_m` scaling + Phase 3B selective 2-ply Pareto + Phase 4B Inspector).

- **Experiment 3B — Selective 2-Ply on DAS Loss (`--ply2-on-das-loss` / `selective_das_loss_2ply`):**
  - Implemented `selective_das_loss_2ply`, `selective_das_thresh`, and `selective_das_top_n` in `deep_search.py` and matching `ply2_on_das_loss`, `ply2_das_thresh`, and `ply2_das_top_n` in `train_pilot.py`, with full unit tests (`test_deep_search.py`, `test_train_pilot.py`) and 3-reviewer audit (0 HIGH; all MEDIUM findings fixed & re-tested).
  - **Paired 200-game Pareto curve (`seed = 91M`, `l29_dasqt_rc_s_polish48k/free/latest.pt` EMA, `7.9m` actual vs. `9.3m` est, −15.4% Merit):**

| Search Config | 200g Mean ± SE | Paired Δ vs. 1-ply | Mean Lines | TRT% | Trigger% | ms / move | Dedup | QT% / WC% / AvgD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1ply` | 42,858 ± 1,908 | +0 | 17.9 | 13.1% | 0.0% | 0.44 | 1.04× | 20.1% / 63.0% / 11.82 |
| `sel_das_top1_k5` (top-1 drops DAS < 15) | 42,123 ± 2,026 | −735 ± 1,528 | 17.6 | 12.8% | 31.0% | 4.12 | 1.06× | 19.6% / 64.1% / 12.08 |
| `sel_das_top2_k5` (any top-2 drops DAS < 15) | 42,180 ± 1,939 | −678 ± 1,945 | 17.6 | 13.0% | 48.0% | 5.95 | 1.05× | 20.4% / 62.8% / 11.82 |
| `sel_das_top5_k5` (any top-5 drops DAS < 15) | **45,150 ± 2,153** | **+2,292 ± 2,492** | **19.0** | 12.6% | 77.5% | **9.90** | 1.05× | 20.6% / 61.9% / 11.67 |
| `2ply_k5` (100% 2-ply, `k1 = 5`) | **45,825 ± 2,265** | **+2,967 ± 2,583** | **19.4** | 12.7% | 100.0% | 13.06 | 1.05× | 20.8% / 62.0% / 11.68 |

  - **Takeaway:** Firing 2-ply solely when the 1-ply top-1 or top-2 candidate sacrifices DAS (`31–48%` of moves) gives zero gain (`−735` / `−678`), independently confirming Phase 2C: 1-ply `rc_s` has already calibrated DAS-loss moves accurately (`MAE = 0.0158 Teq`). The +3k 2-ply gain comes from general next-piece lookahead and rescuing non-obvious QuickTap/board candidates ranked #3–#5 (`sel_das_top5_k5` captures 77% of the gain at 76% of the latency).

---

### Phase 4 — Capacity Upgrade (`rc_m`) & Live Inspector Integration
**Goal:** Once the best DAS + QT training recipe is locked on `rc_s` (492k), see how much higher DAS + QT killscreen play goes with deeper column-aware attention (`rc_m`) and wire it into the live browser viewer.
- **Experiment 4A — `conv_rowcol_m` (`rc_m`, 946,200 params with 31 tokens: 20 rows + 10 columns + 1 DAS global):**
  - **Stage 4A-1 (`l29_dasqt_rc_m_24k`, `0 → 24k` cold, 103.8m actual vs. 104.5m est, −0.7% Merit):**
    - Sustained rock-steady `234–236 agg_opt/min` (`14.3k b/s`, flat 3.2–4.2 GB MPS, zero thermal fade).
    - 100g dev EMA climb: `30.3k` (`4k`) → `35.0k` (`8k`) → `36.3k` (`12k`) → `38.6k` (`16k`) → `42.7k` (`20k`) → **44,154 EMA / 44,478 online** (`24k`, 16.4L, `c3:42%`).
    - 500g held-out (`seed = 91M`): `best.pt` (`p2@24000`) **42,466 ± 1,243** (med 40,800, max 164,400, 16.4L, 15.7% TRT, 20.0% QT, 62.3% WC, 30.8% LowD, 11.82 AvgD); `latest.pt` EMA **40,430 ± 1,160** (15.4L, 16.2% TRT).
  - **Stage 4A-2 (`l29_dasqt_rc_m_polish36k`, `24k → 36k` unseeded polish + 36k DAS-cliff probe, 58.6m actual vs. 59.6m est, −1.6% Merit):**
    - Sustained `222 agg_opt/min` incl. 6×200g dev evals (`55.3m` polish + `3.3m` probe, flat 3.2–4.2 GB MPS).
    - 500g held-out (`seed = 91M`): `latest.pt` EMA **41,052 ± 1,319** (med 39,000, max 156,000, 16.5L, 14.3% TRT, 19.7% QT, 62.6% WC, 30.2% LowD, 11.92 AvgD); `best_ema.pt` (`p2@10000`) **40,583 ± 1,289** (16.8L, 13.5% TRT).
    - 36k DAS-cliff probe (`das_cliff_probe_36k.json`): 100g `2ply_k5` **46,620 ± 3,181** (med 42,900, max 178,200, 17.7L, 16.1% TRT, `26.66 ms/mv`, `+6,438 ± 3,784` over 1-ply's `40,182`); 500-board calibration `r = 0.855` (`r = 0.878` on QuickTaps with 100.0% sign agree, `r = 0.819` on mid-DAS `1..14`), `MAE = 0.0158 Teq`, `98.9%` sign agreement (`n_sig = 180`), and sharp H4 `das = 0` (`c2 = 1.422`, `c3..c7 = 2.040–2.047`, `c8 = 1.351`) and `das = 10` (`c1 = 1.230`, `c2..c7 = 2.033–2.070`, `c8 = 1.938`, `c9 = 1.431`) cliffs.
  - **Scaling Verdict:** Doubling parameters from `rc_s` (492k) to `rc_m` (946k) improves mid-DAS calibration correlation (`0.714 → 0.819`) but converges to the **exact same ~41–42.5k 1-ply / ~46–48k 2-ply score band** and identical `0.0158 Teq` overall DAS-cliff MAE while running 2.0× slower (`26.7` vs. `12.6 ms/mv` in `2ply_k5`). **`rc_s` (`l29_dasqt_rc_s_polish48k`) is the recommended champion** (42.2k 500g 1-ply / 45.8k 200g `2ply_k5` at 2× speed).
- **Experiment 4B — Live Inspector Wiring (DONE, TESTED, & 3-REVIEWER AUDITED):**
  - Extended `inspector_moves_lib.cpp` (`nn_insp_list_moves_das`), `inspector_server.py` (exact DAS+QT move generation, `das` query param, per-move `afterDas` / `isQuicktap` / `isWallCharge`, cross-speed `(rot, x, y)` comparison alignment, 2-ply/3-ply `par_das`, optional `DEFAULT_MODELS` entries for our trained checkpoints), and `inspector.html` (HUD/sidebar/input `DAS`, `DAS'` column, `[QT]` / `[WC]` move badges).
  - Compiled `-Wall -Wextra -Werror`, verified bit-exact parity vs. `tr_expand_boards_all7_das` in `test_inspector_das_qt.py`, passed 3-reviewer audit (0 HIGH; all MEDIUM findings fixed & re-tested), and verified live against the trained `rc_s` and `rc_m` checkpoints.
  - **Launch command:** `.venv_dig/bin/python3 experimental/tabula_rasa_pilot/inspector_server.py --port 3030 --device cpu --model "rc_s:L29 DAS+QT rc_s (48k)=experimental/tabula_rasa_pilot/runs/l29_dasqt_rc_s_polish48k/free/latest.pt" --model "rc_m:L29 DAS+QT rc_m (36k)=experimental/tabula_rasa_pilot/runs/l29_dasqt_rc_m_polish36k/free/latest.pt"`

---

## 4. Final Results Summary & Progress Checklist

| Model / Regime (Level 29 Uncapped NNB, `seed = 91M`) | Search | Games | Mean Score ± SE | Median | Max | Mean Lines | TRT% | QT% / WC% / AvgD | ms / move |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| 12 Hz periodic reference (`conv_row_s`, 411k, 36k) | 1-ply | 500 | 89,930 ± 2,674 | — | — | 43.3 | — | n/a (periodic) | ~0.3 |
| **DAS+QT `rc_s` (492k, `polish48k` EMA) — Champion** | **1-ply** | **500** | **42,236 ± 1,245** | **41,400** | 170,400 | **17.4** | 13.5% | 20.1% / 62.8% / 11.83 | **0.44** |
| DAS+QT `rc_m` (946k, `24k` `best.pt`) | 1-ply | 500 | 42,466 ± 1,243 | 40,800 | 164,400 | 16.4 | 15.7% | 20.0% / 62.3% / 11.82 | ~0.9 |
| DAS+QT `rc_m` (946k, `polish36k` EMA) | 1-ply | 500 | 41,052 ± 1,319 | 39,000 | 156,000 | 16.5 | 14.3% | 19.7% / 62.6% / 11.92 | 0.90 |
| DAS+QT `rc_s` (`polish48k` EMA) | `sel_das_top5_k5` (77.5% trig) | 200 | 45,150 ± 2,153 | — | — | 19.0 | 12.6% | 20.6% / 61.9% / 11.67 | 9.90 |
| **DAS+QT `rc_s` (`polish48k` EMA)** | **`2ply_k5`** | **200** | **45,825 ± 2,265** | — | — | **19.4** | 12.7% | 20.8% / 62.0% / 11.68 | **13.06** |
| DAS+QT `rc_s` (`polish48k` EMA) | `2ply_k5` / `2ply_all` | 100 | 48,114 / 48,684 | 44,100 | 252,600 | 19.8 | 13.5–13.9% | 21.5% / 61.9% / 11.6 | 13.5 / 47.7 |
| DAS+QT `rc_m` (`polish36k` EMA) | `2ply_k5` | 100 | 46,620 ± 3,181 | 42,900 | 178,200 | 17.7 | 16.1% | 20.3% / 61.6% / 11.60 | 26.66 |

- [x] **Phase 0:** Wire `das_rt_move_gen.hpp` (`rt = 0`, `enableQuicktaps = true`, exact `das ∈ 0..16`) into `selfplay_env.cpp`, `train_pilot.py`, `run_multi_arm.py`, `deep_search.py` + `rc_s` dual-token model + full unit/parity tests + 3-reviewer code audit (0 HIGH; all MEDIUM fixes applied & verified)
- [x] **Phase 1:** Run `l29_dasqt_rc_s_12k` (26.2m actual vs. 27.5m est) + DAS-cliff fuzziness diagnostic (1.4m; 38.0k 500g EMA, `r = 0.811`, `MAE = 0.0168 Teq`, `100.0%` sign agree)
- [x] **Phase 2:** Converge baseline (`12k → 36k` 53.2m + `36k → 48k` unseeded polish 28.0m + converged DAS-cliff probe 2.0m = **83.2m actual vs. 88.0m est, −5.5% Merit**; 42.2k 500g 1-ply, 48.1k 100g 2-ply, `r = 0.849`, `MAE = 0.0158 Teq`, `100.0%` sign agree → **Branch B**)
- [x] **Phase 3 (Branch B):** Skipped 3A reachability planes per 2C gate; implemented, audited, & Pareto-benchmarked 3B `--ply2-on-das-loss` (200g `seed = 91M` in 7.9m vs. 9.3m est, −15.4% Merit)
- [x] **Phase 4:** Scaled to `rc_m` (946k; `0 → 24k` in 103.8m + `24k → 36k` polish & probe in 58.6m, confirming `rc_s` saturates 1-ply capacity at 2× speed) + wired `das_qt` into the live NN Inspector (4B compiled, parity-tested, 3-reviewer audited, & live-verified)
