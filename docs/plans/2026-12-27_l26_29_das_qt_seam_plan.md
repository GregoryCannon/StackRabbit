# Level 26–29 Pre-Killscreen Seam Prototype Plan — DAS + QuickTap (NNB)

**Date:** December 27, 2026  
**Status:** Proposed — Ready for Phase 0 Implementation  
**Hardware:** Apple MacBook Air M5 (16 GB unified memory, PyTorch MPS float32, C++ `.dylib` via `ctypes`).  
**Companion References:**
- [shared_glossary.md](../shared_glossary.md) — Definitions of shared NES Tetris, neural network, and RL terms (DAS, NNB, NB, TRT, MDP, OOD, SE).
- [DAS_explainer.md](../DAS_explainer.md) — Frame-exact NES DAS charge rules, wall charges, holding through fall, and quicktap mechanics.
- [2026-12-27_l29_das_qt_rl_plan.md](2026-12-27_l29_das_qt_rl_plan.md) — Completed Level 29 stationary DAS + QT champion (`l29_dasqt_rc_s_polish48k`: 42,236 1-ply / 45,825 200g 2-ply, `r = 0.849`, MAE = 0.0158 Teq).
- [2026-12-24_nn_only_l18_plan.md](2026-12-24_nn_only_l18_plan.md) — Prior `SeamPayoutEvaluator` L18 → L19 backward-induction design and OOD seam-honesty lessons.
- [mistakes_and_learnings.md](../mistakes_and_learnings.md) — Boundary reward-hacking, OOD optimism, and measurement traps to prevent upfront.
- [time_estimation.md](../time_estimation.md) — Same-host Air M5 MPS throughput reference and ±25% ETA accountability scoreboard.

**Local Abbreviations:** **QT** (QuickTap `X.X` final-shift tap resetting DAS charge to 0); **Teq** (Tetris equivalent in the active regime's start-level units: 32,400 NES points on Level 26 vs. 36,000 NES points on Level 29).

---

## 1. Motivation & Core Hypothesis

In authentic NES Tetris 18 → 29 play under DAS + QT, optimal strategy changes sharply at the line-230 killscreen boundary:
- **Before Level 29 (Levels 18–28, gravity = 3 or 2):** An outer left (`c0`) or right (`c9`) well maximizes clean Tetris rate and survival because pieces fall slowly enough for full 10 Hz DAS shifts to reach the edges.
- **On Level 29+ (gravity = 1):** Outer columns `c0`, `c1`, and `c9` become unreachable or require DAS-resetting QuickTaps even at height 4. Our converged Level 29 DAS + QT policy (`l29_dasqt_rc_s_polish48k`) instead relies on a **center-left well (`c2`/`c3`)** paired with a **right-side wall-charge pyramid (`c4..c9`)** to fire one killscreen Tetris and survive.

When an L19 → 29 agent is trained with a hard cap at line 230 (`V_terminal = 0`), it rationally **sells out on Level 28**: it stacks high for a final `c0`/`c9` Tetris right at line 229, ignores holes/height, and ignores ending DAS charge — handing Level 29 a dead or unplayable board. By contrast, our Level 29 model shows a massive value gradient at line-230 entry:
- Clean height-4 `c2`/`c3` well entering Level 29 at `das = 16`: **~74,000 points** (~2.06 L29 Teq — an immediate 36,000-point killscreen Tetris plus ~38,000 continuation).
- Empty board at `das = 16`: **~39,000 points**.
- Tall/dirty `c0` well or height 10+ stack: **~10,000–15,000 points**.

That **+55,000 to +65,000 point swing** is worth nearly **two extra Level 28 Tetrises** (34,800 each). Rather than hard-coding a brittle heuristic ("switch to `c3` at line 215"), attaching a frozen, handoff-calibrated Level 29 value network `V_L29(board, nextPiece, dasCharge)` as the **exact terminal seam payout at line 230** lets TD(λ) discover the exact Bellman-optimal transition automatically: when to switch from `c0` to `c2`/`c3` on Level 27 or 28, when to simply burn low, and when to wall-charge (`das = 16`) on the crossing piece.

### Why Prototype on Level 26–29 (30 Lines) Before Retraining Full 18 → 29?
Retraining a full L18 → 29 DAS + QT stack (L18 130 lines + L19 → 29 100 lines) takes several hours of MPS compute and adds midgame confounders. Prototyping on a **30-line Pre-Killscreen Transition window (`lines 200..229` → Level 29, Levels 26–28, gravity = 2)** with `rc_s` (492k params, 457–470 opt/min on Air M5):
1. **Answers the core scientific questions in ~1.5–2 hours total** on this MacBook Air M5 with zero external checkpoint dependencies.
2. **Gives a clean 1-variable A/B:** `Seam-Aware L26 → 29` (trained with grounded `V_L29` terminal payout at line 230) vs. `Myopic L26 → 29 Control` (trained identically with `V_terminal = 0` at line 230), both stitched into the exact same Level 29 policy at line 230 and evaluated on the exact same 500-game realistic Line-200 start pool (`seed = 91,000,000`).
3. **De-risks seam grounding & exploring-start recipes** before we ever scale up to full L19 → 29 (`lines 130..230`) and L18 → 29 (`lines 0..230`).

---

## 2. Key Technical Decisions & Anti-Trap Safeguards

### 2.1 Modular Stitched Architecture (Why Not One Monolithic `0 → ∞` Net)
We keep **Level 29+ as a dedicated specialist network** (`M_l29`, `rc_s`, 492k) and switch models at `lines >= 230`:
- **HL-Gauss bin resolution:** Pre-29 values span up to 1.1M+ points on L18 (or ~330k points on L26–29), while Level 29 DAS + QT choices turn on 500–1,000 point (0.015 Teq) QuickTap cliffs. Keeping `M_l29` separate preserves razor-sharp 128-bin resolution across `[-1.5, 10.0]` L29 Teq.
- **Zero sample starvation:** Pre-29 episodes spend ~85–90% of pieces before killscreen; decoupling guarantees `M_l29` trains 100% on Level 29 physics.
- **Exact stationary seam:** Because `M_l29` is stationary (`max_lines = 0`), a line-229 single (landing on 230) and a line-229 Tetris (landing on 233) both enter the exact same stationary `V_L29(board, nextPiece, das)` with zero line-overshoot bookkeeping.

### 2.2 Grounding `V_L29` on Actual L28 Handoffs (Preventing Seam Reward-Hacking)
Per [mistakes_and_learnings.md](../mistakes_and_learnings.md) §1–2 (`of_15m_g980` Run 1 and the L18 → L19 seam audit), **a frozen terminal seam payout is dangerous if it has OOD optimism on boards the upstream agent visits**. Our current `l29_dasqt_rc_s_polish48k` trained from empty boards and `c2..c8` seeds, so it rarely experienced deep `c0`/`c9` wells, height 8–14 messy boards, or cold `das = 0` entries at move 0.
- **Mitigation:** Before freezing `V_L29` as the seam oracle, run a short **handoff-calibrated polish** (Phase 2) starting ~40% of episodes from a diverse **L28 Handoff Pool** (real line-230 boards from the Phase 1 myopic L26–28 agent + synthetic `c0`/`c9` wells and height 4–12 danger boards) with randomized `startDas ∈ {0, 10, 16}`.
- **Mandatory Seam-Honesty Gate (upfront counterfactual control):** Before and after Phase 3 training, compare `mean predicted V_L29(board @ 230)` against **actual realized L29+ rollout score** from the exact same line-230 handoff boards across both `Myopic` and `Seam-Aware` handoffs. Require `|predicted − realized| ≤ 2,500 pts` (~5%) with no positive-bias spike on tall/dirty `c0` boards.

### 2.3 Authentic Line-200 Starting Distribution & L27–28 Exploring Starts
In a real 18 → 29 game, a player entering Level 26 (`lines = 200`) is mid-stacking with an active `c0` or `c9` well — not on an empty board. Conversely, during `Seam-Aware` training, a `c0`-locked policy might take thousands of steps to stumble into building a clean `c2`/`c3` well on Level 27–28 via Boltzmann noise alone.
- **Fixed Evaluation Benchmark (`line200_eval_pool_500.npz`, deterministic `seed = 91,000,000`):** 500 realistic Level 26 entry boards (`local_lines = 0`, `level = 26`), composed of:
  - 50% (250 boards) real midgame `c0`-well boards harvested from Phase 1 self-play (clean + mild burn states, height 1–7, authentic `das`),
  - 25% (125 boards) horizontal mirrors (`c9`-well equivalents, verifying well-switch generality from either side!),
  - 15% (75 boards) messy 1–2 hole / height 6–10 recovery states,
  - 10% (50 boards) empty boards (`das = 16`).
- **Training Start-Pool Mix for Phase 3 (`Seam-Aware` vs. `Myopic`):**
  - **50%** realistic `local_lines = 0` (`lines = 200`) boards (same distribution as eval, disjoint seed),
  - **25%** real on-policy mid-window (`local_lines = 8..22`, `lines = 208..222`) `c0`/`c9` boards (concentrating gradient updates on the L27–28 decision window),
  - **25%** clean low (`H = 0..5`) **random-well `c0..c9` exploring starts** at `local_lines = 6..24` (`lines = 206..224`) with `das ∈ {0, 10, 16}` (so the value net immediately experiences how lucrative a `c2`/`c3` H4 well is at lines 220–229 via the `V_L29` seam, and TD(λ) back-propagates that gradient into earlier L26–28 moves).
  - **Both arms** (`Myopic Control` and `Seam-Aware`) receive the **exact same start pool, seed schedule, hyperparameters, and `off_target_tet_mult = 1.0` (free well)** so the *only* difference is `seam_ckpt = None` vs. `seam_ckpt = l29_dasqt_grounded.pt`.

### 2.4 Authentic NES Line/Level Progression on `base_lines = 200`
For `start_level = 26, fixed_level = False, base_lines = 200, max_lines = 30`:
- `local_lines ∈ 0..9` (`lines 200..209`) → **Level 26** (gravity = 2, Tetris = 32,400, `score_unit = 32,400`).
- `local_lines ∈ 10..19` (`lines 210..219`) → **Level 27** (gravity = 2, Tetris = 33,600).
- `local_lines ∈ 20..29` (`lines 220..229`) → **Level 28** (gravity = 2, Tetris = 34,800).
- Crossing `local_lines >= 30` (`lines >= 230`, e.g., a 229 → 233 Tetris pays Level 29 score `36,000` on the crossing clear!) → `hitLineCap = 1`, `terminal = 1`, plus terminal `SeamPayoutEvaluator` payout `V_L29(afterBoard, prevPiece, dasAfter) × (36,000 / 32,400)`!
- **Gravity note:** Every move inside `lines 200..229` runs at `gravity = 2` (`GRAVITY_L19`), which is already pre-warmed in `selfplay_env.cpp::getDasQtTables(2)`!

---

## 3. Ordered Execution Plan & Air M5 Time Budget

All Air M5 MPS estimates are anchored on our measured `rc_s` (`492k`, `das_qt`) rates in [time_estimation.md](../time_estimation.md): **457–470 opt/min** isolated (`26.2m` per 12k, `53.2m` per 24k, `12.6 ms/mv` in `2ply_k5`).

### Phase 0 — Code Plumbing, Unit Tests, & 3-Reviewer Audit (~15 min, CPU/tests only)
**Touchpoints:**
1. **Support `start_level = 26, base_lines = 200`:**
   - `experimental/tabula_rasa_pilot/selfplay_env.cpp`: update `isSupportedStartLevel` (allow `26`), `isValidBaseLines` (allow `startLevel == 26 && !fixedLevelMode && baseLines == 200`), and `levelForLines` (`26 + lines / 10` for `startLevel == 26 && baseLines == 200`).
   - `experimental/tabula_rasa_pilot/train_pilot.py`: update `validate_base_lines` and `level_for_lines` in lockstep.
   - `experimental/tabula_rasa_pilot/inspector_moves_lib.cpp`: allow `base_lines == 200` alongside `130` for non-fixed line-cap mode.
2. **Optional `das` column + stationary support in `StartPoolEntry` & `load_and_validate_start_pool`:**
   - `experimental/tabula_rasa_pilot/selfplay_env.cpp`: add `uint8_t das = 16;` to `StartPoolEntry`, add `tr_env_set_start_pool_das(...)` (keeping `tr_env_set_start_pool` backwards-compatible at `das = 16`), and apply `g.dasCharge = entry.das` on pool reset in `DasQt` mode.
   - `experimental/tabula_rasa_pilot/train_pilot.py`: allow optional `das` (`uint8 ∈ 0..16`) in `load_and_validate_start_pool` and allow `lines == 0` when `stationary = True` (`max_lines == 0`).
3. **Extend `SeamPayoutEvaluator` for Stationary `das_qt`:**
   - `experimental/tabula_rasa_pilot/train_pilot.py`: allow `stationary = True` and `input_speed == "das_qt"` in `SeamPayoutEvaluator.__init__` and `eval_handoffs(..., das_u8=None)`. When `self.stationary` is True, evaluate at `local_lines = 0, level = self.start_level` (no line-cap subtraction or upper-bound clip on overshoot), enforce `use_das` parity between caller and seam, pass `das_u8` into `infer_all7_values`, and scale by `self.score_unit / caller_score_unit`.
   - `experimental/tabula_rasa_pilot/run_multi_arm.py` & `deep_search.py`: remove the temporary `das_qt + seam_ckpt` rejection (replacing it with `seam_eval.input_speed == input_speed` and `seam_eval.use_das_globals == use_das`), and thread `das_u8 = env.das[cap_idx]` / `cat_das[fi]` into every `seam_eval.eval_handoffs(...)` call!
   - `experimental/tabula_rasa_pilot/inspector_server.py`: thread `das_after[cap_idx]` when a loaded `das_qt` model has a `seam_eval`.
4. **Verification & Mandatory 3-Reviewer Audit:**
   - Compile `libtabula_rasa_env.dylib` and `libnn_inspector_moves.dylib` cleanly (`-Wall -Wextra -Werror`).
   - Add unit tests in `selfplay_env_test.cpp`, `test_train_pilot.py`, `test_deep_search.py`, and `test_multi_arm.py` covering: (a) `start_level = 26, base_lines = 200` authentic level/score progression including `229 → 233` crossing at Level 29 score, (b) `StartPoolEntry` custom `das` reset in both stationary and finite-horizon modes, (c) `SeamPayoutEvaluator` stationary `das_qt` payout math (`unit_ratio = 36000 / 32400`, spawn-dead zeroing, `das = 0` vs `das = 16` sensitivity), and (d) smoke run of `run_multi_arm.py` with `das_qt` + `seam_ckpt`.
   - Launch 3 independent read-only reviewers (**Logic**, **Perf & Scale**, **Readability**) on the Phase 0 diff; fix all HIGH/MEDIUM findings before Phase 1.

---

### Phase 1 — Bootstrap Myopic L26–28 Baseline & Harvest Authentic Handoff Pools (~28 min Air M5)
**Goal:** Produce (a) a converged `Myopic L26 → 28` control model (`V_terminal = 0` at line 230) and (b) authentic line-200 midgame boards and line-230 handoff boards — completely self-contained on Air M5.
- **Run 1A (`l26_29_bootstrap_rc_s_12k`, ~26m):**
  - `rc_s` (492k), `input_speed = das_qt`, `start_level = 26`, `base_lines = 200`, `max_lines = 30`, `fixed_level = False`, `seam_ckpt = None`, `--arms free:-1`, `max_opt_steps = 12,000`, `--phase2-seed-frac 0.30 --seed-well-range 0:9 --seed-max-h 6`.
  - **Why 12k is plenty for bootstrap:** A 30-line gravity-2 horizon is ~3× shorter than 100-line L19, and `rc_s` at 465 opt/min runs 12k steps in ~26 minutes (~100k+ episodes!).
- **Script 1B (`build_l26_29_pools.py`, ~1.5m):**
  - Roll out 3,000 games from `l26_29_bootstrap_rc_s_12k` (mix of greedy + mild exploration `tau = 0.04` + `c0`-focused starts) to construct three deterministic, disjoint `.npz` pools:
    1. **`l29_handoff_train_pool.npz` (~5,000 boards, `lines = 0`):** ~3,000 authentic line-230 handoff boards (`c0`/`c9` wells, mid-burns, varied `das`), ~1,000 synthetic clean `c0`/`c9`/`c1`/`c8` height 2–8 wells, and ~1,000 height 6–12 messy danger boards — with `das` balanced across authentic values and `{0, 10, 16}`.
    2. **`l26_train_start_pool.npz` (~6,000 boards):** 50% `local_lines = 0` realistic L26 starts (`c0`/`c9`/messy/empty), 25% `local_lines = 8..22` on-policy `c0`/`c9` starts, 25% `local_lines = 6..24` clean `H = 0..5` random-well `c0..c9` exploring starts (`das ∈ {0, 10, 16}`).
    3. **`l26_eval_pool_500.npz` (500 boards, disjoint seed):** Fixed benchmark suite for all paired `200 → topout` evaluations (250 `c0` + 125 `c9` + 75 messy + 50 empty).

---

### Phase 2 — Ground `V_L29` on L28 Handoff Boards & Verify Seam Honesty (~20 min Air M5)
**Goal:** Eliminate any OOD optimism in `l29_dasqt_rc_s_polish48k` on `c0`/`c9` wells and tall/dirty line-230 entries before freezing it as a Bellman terminal payout.
- **Run 2A (`l29_dasqt_rc_s_seam_grounded`, ~18m):**
  - Initialize from `l29_dasqt_rc_s_polish48k/free/latest.pt` (`ema_state_dict`).
  - Train `8,000` opt steps (`lr = 8e-5 → 1e-5`, `td_lambda = 0.90`, `replay_capacity = 250,000`) with `--start-pool-npz l29_handoff_train_pool.npz --start-pool-frac 0.40` (60% pure unseeded empty-board L29 games so empty-board killscreen strength never regresses!).
- **Gate 2B — Seam Honesty & Empty-Board Non-Regression Check (~2m):**
  - **Empty-board non-regression:** 500g held-out empty-board L29 (`seed = 91M`) stays within ±1,500 points of 42,236.
  - **Handoff calibration check (300 held-out boards from `l29_handoff_train_pool` disjoint split across `c0`, `c9`, `c2`/`c3`, and messy H6–10):** Compare `predicted V_L29(b, next, das)` vs. actual realized 1-ply L29 rollout returns.
  - **Pass criteria:** Mean bias `|pred − real| ≤ 2,000 pts` overall AND `pred − real ≤ +2,500 pts` on the `c0`/`c9` tall-well slice (no positive OOD tail for L28 to exploit!), while preserving `V_L29(c2/c3 H4, das=16) > V_L29(empty) + 25k` and `V_L29(c2/c3 H4, das=16) > V_L29(c0 H6, das=16) + 30k`.

---

### Phase 3 — Paired 1-Variable A/B: `Seam-Aware` vs. `Myopic` L26 → 29 (~58 min Air M5)
**Goal:** Run a strictly matched 2-arm comparison (`Seam-Aware` vs. `Myopic Control`) on the exact same `l26_train_start_pool.npz` and step budget (`12,000` opt steps each — or `16,000` if still climbing cleanly — plus `4,000` unseeded/line-200-only polish):
- **Arm A (`l26_29_myopic_ctrl`, `V_terminal = 0` at line 230, ~26m):**
  - `rc_s`, `das_qt`, `start_level = 26`, `base_lines = 200`, `max_lines = 30`, `seam_ckpt = None`, `--start-pool-npz l26_train_start_pool.npz --start-pool-frac 0.60`, `max_opt_steps = 12,000` (`lr = 2.0e-4 → 2.0e-5`, `td_lambda = 0.90`, `off_target_tet_mult = 1.0`).
- **Arm B (`l26_29_seam_aware`, `V_terminal = V_L29_grounded` at line 230, ~28m):**
  - Identical flags to Arm A, except `--seam-ckpt experimental/tabula_rasa_pilot/runs/l29_dasqt_rc_s_seam_grounded/free/latest.pt` (note: `compute_hlgauss_bounds` automatically widens `v_max` by `seam_max_teq = 10.0 × 36,000 / 32,400 = 11.11` L26 Teq; use `--num-bins 160` on both arms for fine bin resolution!).
  - *Tiny MPS overhead check:* `seam_eval.eval_handoffs` only fires on `hit_line_cap == 1` moves (~3–4% of candidates in a 30-line game), adding < 5% wall time (~1–2m).
- **Phase 3B — Stitched `200 → Topout` Paired Shootout & Mechanism Autopsy (~4m):**
  - Write `eval_stitched_l26_29.py` to play **500 paired games** from `l26_eval_pool_500.npz` (`seed = 91,000,000`) through lines `200..229` using Arm A vs. Arm B, and on every game that crosses line 230, immediately continue from the exact `(afterBoard, prevPiece, dasAfter)` using frozen `l29_dasqt_rc_s_seam_grounded` (at both **1-ply** and **`2ply_k5`** on L29!) until topout.
  - **Metrics reported (all paired across the same 500 starts, plus broken down by start stratum: `c0`, `c9`, messy, empty):**
    1. **Unconditional total `200 → topout` score** (`Mean ± SE`, `Median`, `Max`, paired `Δ ± SE`, `z`-score).
    2. **Component split:** `L26–28 score` vs. `L29+ score` (did Arm B sacrifice e.g. −5k on L28 to gain +25k on L29, or gain on both?) and `surv230%` / `surv229%` (checking pre-sellout survival per `mistakes_and_learnings.md` §3).
    3. **Line-230 Handoff Mechanism Autopsy:**
       - Mean `maxH @ 230` and `holes @ 230`
       - Mean `dasCharge @ 230` and `% arriving with das >= 15`
       - **Well-column histogram at line 230 (`c0..c9`)** and `% arriving with a clean H3–H5 c2..c4 Tetris well ready`
       - **Well-switch timing histogram:** on `c0`-start games that arrive at line 230 with a `c2..c4` well, at what exact line (`200..229`) did the switch occur?
    4. **Post-training Seam Honesty Audit:** Compare Arm B's `mean predicted V_L29 @ 230` vs. `actual realized L29+ score`! If `pred − real > +3,000 pts`, flag seam exploitation and diagnose which handoff board shapes were overvalued before scaling up.

---

### Phase 4 — Decision Gate: Scale to Full L18 → 29 DAS + QT or Refine Seam
Based on the Phase 3B paired readout:
- **Green light (paired `200 → topout` gain ≥ +10,000 pts, z ≥ +3.0, seam bias `|pred − real| ≤ 3,000 pts`):**
  - Inspect the emergent transition behavior live in `inspector_server.py` (showing `L26–28` playing into `L29` with live `DAS'` and `[QT]`/`[WC]` tags).
  - Write the follow-up plan to scale the exact validated recipe to **full `L19 → 29` (`lines 130..230`, `das_qt`, `rc_m` or `rc_s`)** attached to `V_L29_grounded`, and then stitch **L18 (`lines 0..130`)** on top — producing a complete, end-to-end **Level 18 → 29+ DAS + QT** agent!
- **Yellow light (seam exploitation detected: `pred − real > +3,000 pts`):**
  - Harvest Arm B's exploited line-230 handoff boards into `l29_handoff_train_pool.npz`, run one 15-minute Round-2 `V_L29` grounding polish, and re-run Arm B (1-round adversarial seam closure).
- **Red light (gain < +5,000 pts despite honest seam):**
  - Diagnose from the autopsy whether `c0 → c2/c3` switching is simply rare/too risky under gravity-2 NNB vs. whether burning low (`maxH @ 230`) + preserving `das = 16` already captures the full theoretical gain.

---

## 4. Total Air M5 Time Budget Summary

| Phase | Workload | Air M5 Est. |
|---|---|---:|
| **Phase 0** | Code plumbing (`base_lines=200`, `StartPoolEntry.das`, stationary `das_qt` `SeamPayoutEvaluator`), tests, 3-reviewer audit | ~15m (CPU) |
| **Phase 1** | Bootstrap myopic L26–28 `rc_s` (12k) + harvest 3 pools (`l29_handoff`, `l26_train`, `l26_eval_500`) | ~28m |
| **Phase 2** | Ground `V_L29` on L28 handoffs (8k polish from `polish48k`) + 300-board honesty gate | ~20m |
| **Phase 3** | Matched 1-variable A/B (`Myopic` 12k + `Seam-Aware` 12k) + 500g stitched `200 → topout` autopsy | ~58m |
| **Total** | **End-to-end prototype & verdict** | **~2h 00m** |

---

## 5. Progress Checklist
- [ ] **Phase 0:** Wire `start_level=26 / base_lines=200`, `StartPoolEntry.das`, and stationary `das_qt` `SeamPayoutEvaluator` across `selfplay_env.cpp`, `train_pilot.py`, `deep_search.py`, `run_multi_arm.py`, `inspector_moves_lib.cpp`, `inspector_server.py` + unit tests + 3-reviewer audit
- [ ] **Phase 1:** Run `l26_29_bootstrap_rc_s_12k` + build `l29_handoff_train_pool.npz`, `l26_train_start_pool.npz`, and `l26_eval_pool_500.npz`
- [ ] **Phase 2:** Run `l29_dasqt_rc_s_seam_grounded` (8k polish) + pass empty-board non-regression & 300-board handoff seam-honesty gate
- [ ] **Phase 3:** Run matched 1-variable A/B (`l26_29_myopic_ctrl` vs. `l26_29_seam_aware`) + 500g stitched `200 → topout` shootout, well-switch autopsy, and post-training seam-honesty audit
- [ ] **Phase 4:** Live Inspector walkthrough & go/no-go decision on scaling to full L18 → 29+ DAS + QT
