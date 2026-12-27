# 12 Hz Killscreen Pure-RL Science Experiment Plan

**Date:** December 26–27, 2026  
**Status:** Completed  
**Hardware:** Apple MacBook Air M5 (16 GB unified memory, PyTorch MPS float32, C++ `.dylib` via `ctypes`).  
**Glossary:** Common NES Tetris and neural network terms (NN, NNB, TRT, MDP, OOD, SE) are defined in [shared_glossary.md](../shared_glossary.md); RL-specific terms (TD, Retrace(λ), HL-Gauss, Teq, EMA, MPS) are defined in [2026-12-23_nn_only_rl_plan.md](2026-12-23_nn_only_rl_plan.md).

---

## 1. Scientific Questions & Regime

**Regime:** Empty-board stationary fixed **Level 29 (1G)**, **12 Hz** periodic tapping (`"X...."`, period 5), **NNB**, uncapped (`max_lines = 0`, γ = 1.0, authentic Level 29 NES score where 1 Teq = 36,000 points = 30 Singles = 12 Doubles = 4 Triples).

**Exact 12 Hz Level 29 vertical-I Tetris geometry (verified bit-exact against `fastMoveSearch`):**
- **Columns 0, 1, 9:** Physically impossible to score a Tetris (col 0 is unreachable even on an empty board; cols 1 and 9 require 4 shifts at frame 15 / `y = 13`, locking on frame 14 against any adjacent height ≥ 4 stack).
- **Columns 2 & 8:** 3 shifts (clear up to height 8).
- **Columns 3 & 7:** 2 shifts (clear up to height 13).
- **Columns 4, 5, 6:** 0–1 shifts (clear up to height 19).

**Core Questions:**
1. Where does 1-ply `conv_row_s` (411k params) converge when trained unguided (`free`) on stationary 12 Hz Level 29? Does TRT keep drifting toward ~0% or stabilize at a non-trivial ~5%+ opportunistic Tetris share?
2. Can the three height-19 center wells (`c4`, `c5`, `c6`) cleanly lock onto their assigned wells under `--seed-max-h 5` scaffolding and retain their wells during pure unshaped Phase-2 NES play (generating warm-startable seeds for future convergence runs)?

---

## 2. Completed Baseline Results (0 → 36k Steps)

- [x] **Code & Tests:** Added `InputSpeed::Hz12` (`"X...."`) to [core_20row.hpp](../../experimental/das_tablebase/core_20row.hpp) and stationary uncapped mode to [selfplay_env.cpp](../../experimental/tabula_rasa_pilot/selfplay_env.cpp), [train_pilot.py](../../experimental/tabula_rasa_pilot/train_pilot.py), and [run_multi_arm.py](../../experimental/tabula_rasa_pilot/run_multi_arm.py). Verified 14,700/14,700 bit-exact parity vs. `fastMoveSearch`, full C++ & Python unit tests, and 3-reviewer diff audit (0 HIGH findings; all MEDIUM findings fixed).
- [x] **Pilot 1 (`l29_12hz_free_s_12k`, 0 → 12k steps, 18.7 min, 63,656 games):**
  - Emergent 3-phase discovery: naive lineout at 2k (19.4k, 13.7 lines, 1% TRT) → spontaneous `c3` quick-Tetris peak at 6k (42.1k, 11.7 lines, 28% TRT, `c3: 80%`) → survival pivot at 12k (58.7k dev / **55,541 ± 1,838** 500g held-out, 21.2 lines, 15.4% TRT, `c3: 74%`).
- [x] **Continuation 1 (`l29_12hz_free_s_cont36k`, 12k → 36k steps, 43.6 min, 75,680 games):**
  - 500-game held-out (`seed = 91,000,000`, 1-ply): **`best.pt` (online@36k) = 79,734 ± 2,984** (60.0k med, **532.8k max**, **43.5 mean lines**, 35 med, 85.1 p90, 259 max, 58.3/29.9/6.3/5.5% S/D/T/Tet, `c3: 57%`); **`latest.pt` (EMA@36k) = 78,425 ± 2,814** (60.0k med, 456.0k max, 43.5 mean lines, **334 max lines**, 5.2% TRT, `c3: 64%`).
- [x] **100-Game 2-Ply Eval (`k1 = 5`, 5.8 min):**
  - `best.pt`: 82,662 → **90,930 ± 8,324** (+8,268, med 69.6k, **48.8 mean lines**, 5.9% TRT).
  - `latest.pt`: 75,042 → **86,580 ± 7,380** (+11,538, med 69.6k, **46.3 mean lines**, 5.7% TRT).

---

## 3. 60-Minute Autonomous Session Plan (`18:23–19:23 PST`)

**Measured Air M5 Throughput Anchor ([time_estimation.md](../time_estimation.md)):**
- `conv_row_s` (`num_games = 256`, `bs = 512`, `rr = 2.5`): **~574 opt/min** thermally-soaked pure training on fanless Air M5 (`cont36k` blocks 2–6); `200g` eval ≈ `21–24s` (online + EMA), `500g` shootout ≈ `25–27s/ckpt` at ~135–150 pcs/g.

### Stage 1 — Converge `conv_row_s` `free` 1-Ply (`36k → 48k` Steps, Est. **23.5 min**)
- **Init:** `experimental/tabula_rasa_pilot/runs/l29_12hz_free_s_cont36k/free/latest.pt` (`ema_state_dict@36k`, zero dev-selection bias, 78,425 ± 2,814 held-out, 43.5 mean lines).
- **Verified Command (`l29_12hz_free_s_cont48k`):**
  ```bash
  .venv_dig/bin/python -u experimental/tabula_rasa_pilot/run_multi_arm.py \
    --suite-name l29_12hz_free_s_cont48k \
    --out-dir experimental/tabula_rasa_pilot/runs \
    --arms free:-1 --model-size s --value-mode next_piece \
    --init-ckpts free:experimental/tabula_rasa_pilot/runs/l29_12hz_free_s_cont36k/free/latest.pt \
    --start-level 29 --input-speed 12hz --fixed-level --stationary \
    --hl-v-min -1.5 --hl-v-max 10.0 --num-bins 128 \
    --num-games 256 --max-pieces 800 --eval-max-pieces 1600 \
    --scaffold-opt-steps 0 --max-opt-steps 12000 --max-wall-sec 1440 \
    --eval-every-opt 4000 --eval-games 200 --final-eval-games 500 \
    --replay-capacity 250000 --min-replay 4096 --batch-size 512 --replay-ratio 2.5 \
    --temp-profile diverse --late-temp-scale 0.35 --min-tau 0.01 --max-tau 0.10 --boltz-top-k 5 \
    --td-lambda 0.90 --regret-scale 0.06 --ema-decay 0.995 \
    --lr 1.0e-4 --lr-min 1.0e-5 --weight-decay 1e-4 --grad-clip 1.0 \
    --seed 29123 --eval-seed 90000000 --final-eval-seed 91000000
  ```
- **Verified Timing Math:** `0.5m` (init + 90%-slot warmup) + `20.9m` (`12,000 / 575 opt/min`) + `1.15m` (`3 × 200g` dev evals) + `0.90m` (500g shootout) = **23.5 min** (hard-capped at `1440s` = 24.0m safety cap).

### Stage 2 (Audited) — Height-19 Center-Well Viability & Basin-Lock Seed: `c4`, `c5`, `c6` (Est. **23.5 min**)
- **Execution Order:** Run immediately after Stage 1 (`~18:53 PST`) so Stage 2 completes 100% untruncated with clean budget headroom before `19:23 PST`; run the ~1.0m Stage 3 Horizontal Mirror Control immediately after Stage 2.
- **Design Rationale (incorporating user feedback to include `c4`/`c5` + Fresh 3-Reviewer Audit):**
  - `c4`, `c5`, and `c6` are the **only three height-19 clearance Tetris columns** at 12 Hz Level 29 (0–1 shifts; `c6` is also the exact spatial board mirror of `free`'s `c3`).
  - **Scope & Honesty Guard (Known-Baseline Ceiling Check):** This 4,000-step cold run (`2,000` Phase-1 scaffold + `2,000` Phase-2 pure NES) is strictly a **Phase-1 basin-lock + initial Phase-2 viability seed** — we will **not** declare a converged score winner either against the 48k `free` (`c3`) champion *or* among `c4`, `c5`, and `c6` themselves while all three sit below the ~80k+ baseline tier. It measures Phase-1 lock-in purity (`opt1000`, `opt2000`), early Phase-2 retention vs. drift (`opt3000`, `opt4000`; noting that drift after 2k P1 indicates 2k scaffold was insufficient to lock rather than proving a column unviable), and saves warm-startable checkpoints ready to continue to convergence.
  - **Playable Tetris-Ready Seeding:** Uses `--seed-max-h 5` (verified across 4,096 boards/well: 0 dead boards, `min_cands = 7`, ~15.5–17.5% immediate Tetris-ready on `I`-starts across all 3 arms) + `scaffold_opt_steps = 2000`.
- **Command (`l29_12hz_wells_c4_c5_c6_4k`):**
  ```bash
  .venv_dig/bin/python -u experimental/tabula_rasa_pilot/run_multi_arm.py \
    --suite-name l29_12hz_wells_c4_c5_c6_4k \
    --out-dir experimental/tabula_rasa_pilot/runs \
    --arms c4:4,c5:5,c6:6 --model-size s --value-mode next_piece \
    --start-level 29 --input-speed 12hz --fixed-level --stationary \
    --hl-v-min -1.5 --hl-v-max 10.0 --num-bins 128 \
    --num-games 256 --max-pieces 500 --eval-max-pieces 800 \
    --scaffold-opt-steps 2000 --max-opt-steps 4000 --max-wall-sec 1500 \
    --eval-every-opt 1000 --eval-games 128 --final-eval-games 500 \
    --seed-max-h 5 --phase1-seed-frac 0.50 --off-target-tet-mult 0.25 \
    --replay-capacity 150000 --min-replay 4096 --batch-size 512 --replay-ratio 2.5 \
    --temp-profile diverse --late-temp-scale 0.35 --min-tau 0.01 --max-tau 0.10 --boltz-top-k 5 \
    --td-lambda 0.85 --regret-scale 0.06 --ema-decay 0.995 \
    --lr 3.0e-4 --lr-min 3.0e-5 --weight-decay 1e-4 --grad-clip 1.0 \
    --seed 29124 --eval-seed 90000000 --final-eval-seed 91000000
  ```
- **Verified Timing Math (thermally soaked Air M5):** `3 × 4,000 = 12,000` agg opt steps ÷ `~575 agg_opt/min` = `20.9m` pure train + `0.9m` init/P1/P2 warmups + `1.0m` dev evals (`opt1000, opt2000, opt3000, opt4000`) + `0.75m` 500g shootout = **23.5m** (100% untruncated with full cosine LR & temp anneal; `--max-wall-sec 1500` [25.0m] safety cap).
- **Peak RAM (3 arms on 16 GB Air M5):** `~2.5–2.7 GB` (<17% of unified memory).

### Stage 3 — Horizontal Mirror Counterfactual Control on Converged `free` (Est. **1.0 min**)
- Evaluate converged 48k `free` natively vs. horizontally mirrored (`c ↔ 9 − c`, permuting the 7 `next_piece` output heads `L ↔ J, S ↔ Z` while weighting by authentic unmirrored `P_NES(q | prevPiece)`) over 500 paired games (`seed = 91,000,000`).
- **Interpretation Bound:** Tests/falsifies exact left-right mirror isomorphism of 12 Hz Level 29 physics and quantifies the OOD reflection penalty when reflecting a policy trained on right-side height-8/9 reachability onto the left-side height-3/4 edge (`c3 → c6`, `c2 → c7`); does not isolate the true native `c3` vs. `c6` optimal-policy gap (which requires a 2×2 control once a natively converged `c6` policy exists).

### Checklist
- [x] Initial 3-reviewer pre-launch audit completed (Stage 1 signed off; Stage 2 redesigned per H1/H2/M2 + user's `c4`/`c5` request)
- [x] Fresh 3-reviewer audit sign-off on redesigned Stage 2 (CLI: 0 H/M; Efficiency: resolved H1/M1/M2 via `4k` + `eval_every=1000` + DAG order; Logic: resolved M1/M2/M3 via `4k` alignment, exact `P_NES` mirror guard, and ceiling-check scope guard)
- [x] Stage 1 completed (`l29_12hz_free_s_cont48k`, 21.2m vs. 23.5m est, Merit) + logged on `time_estimation.md`
- [x] Stage 2 completed (`l29_12hz_wells_c4_c5_c6_4k`, 18.3m vs. 23.5m est, Merit) + logged on `time_estimation.md`
- [x] Stage 3 completed (horizontal mirror counterfactual control on 48k & 36k `free`, 53s) + stack-profile diagnostic (12s)
- [x] Results & takeaways recorded below before 19:23 PST

---

## 4. Autonomous Session Results & Takeaways

### 4.1 Stage 1 — `conv_row_s` `free` 1-Ply Convergence (`l29_12hz_free_s_cont48k`, 21.2 min)

Continuing from `cont36k/free/latest.pt` (EMA@36k) for +12,000 steps (`36k → 48k` total, 32,486 additional games, `tclip = 0/0`, `0.0% Cap%`) confirmed that 411k `conv_row_s` has reached its 1-ply plateau:

| Total Steps | Dev 200g Online / EMA (Lines) | Held-Out 500g (`seed = 91M`) Mean ± SE (Med / Max) | Held-Out Lines (Med / p90 / Max) | S / D / T / Tet % | Dominant Wells |
|---:|---|---|---|---:|---|
| 12k | 56.3k / 58.7k (22.7L) | 55,541 ± 1,838 (48.0k / 247.8k) | 21.2 (18 / 44 / 119) | 51.3 / 25.8 / 7.6 / **15.4%** | `c3: 74%`, `c2: 19%` |
| 36k (`best.pt` online) | 80.6k / — (43.4L) | **79,734 ± 2,984** (60.0k / **532.8k**) | **43.5** (35 / 85 / 259) | 58.3 / 29.9 / 6.3 / **5.5%** | `c3: 57%`, `c2: 31%` |
| 36k (`latest.pt` EMA) | — / 76.9k (42.2L) | 78,425 ± 2,814 (60.0k / 456.0k) | 43.5 (35 / 86 / **334**) | 58.9 / 29.7 / 6.2 / **5.2%** | `c3: 64%`, `c2: 26%` |
| 48k (`latest.pt` EMA) | 81.1k / **81.6k** (**47.6L**) | 75,577 ± 2,829 (57.6k / 457.2k) | **43.9** (34 / 85 / 228) | 59.8 / 29.9 / 6.2 / **4.1%** | `c3: 63%`, `c2: 31%` |

- **Takeaway 1 (Convergence):** 48k EMA matches 36k EMA within −0.7σ on 500 held-out games (43.9 vs. 43.5 mean lines), confirming 411k `conv_row_s` 1-ply has plateaued at **~76k–80k / ~43.5–44 mean lines**.
- **Takeaway 2 (Tetrises still carry ~21%–27% of total score!):** Although TRT settles to **4.1%–5.5% of lines**, a Tetris pays 9,000 points/line (7.5× a Single), so that 5.5% TRT generates **~27% of all points** (495 of 1,833 pts/line; 50.0% of games score ≥ 1 Tetris).
- **Takeaway 3 (Emergent stack geometry across 26,580 moves on 36k `best.pt`):**
  - Average column heights `c0..c9`: **`2.49, 2.59, 2.04, 1.97, 3.16, 4.30, 4.67, 4.53, 4.72, 4.55`** (`avg_maxH = 6.39`, `avg_holes = 1.99`).
  - `P(H ≥ 8)` on `c0` is **0.4%** (respecting the height-3–4 left-edge reachability cliff) vs. **10.5%–17.8%** on `c5–c9`. Columns `c2–c3` sit naturally as a shallow valley (avg height ~2.0, `P(H ≥ 4) = 16%`) between the low left flank and tall right shelf — serving simultaneously as a burn trench and an opportunistic Tetris well.

### 4.2 Stage 2 — Height-19 Center-Well Viability Seed: `c4`, `c5`, `c6` (`l29_12hz_wells_c4_c5_c6_4k`, 18.3 min)

All three height-19 center wells (`c4, c5, c6`) locked cleanly under `--seed-max-h 5` (2,000 Phase-1 scaffold + 2,000 pure unshaped Phase-2 NES steps, `tclip = 0/0`, `0.0% Cap%`):

| Arm (Left \| Right) | `opt2000` (End P1) EMA / TRT / Purity | `opt4000` (End P2) EMA / TRT / Purity | 500g Held-Out EMA Mean ± SE (Med / Max) | Held-Out Lines (p90 / Max) | Held-Out S/D/T/Tet% (Purity) |
|---|---|---|---:|---|---:|
| **`c4`** (4 \| 5) | 18.2k / 33% / 100% | 32.6k / 57% / 100% | **32,473 ± 934** (37.2k / 118.8k) | 6.3 (11 / 25) | 34.5 / 10.5 / 6.7 / **48.3%** (`c4: 383/383`) |
| **`c5`** (5 \| 4) | 17.3k / 33% / 100% | 27.5k / 49% / 100% | 28,224 ± 884 (36.0k / 115.8k) | 5.7 (10 / 20) | 36.2 / 10.7 / 6.8 / **46.3%** (`c5: 329/329`) |
| **`c6`** (6 \| 3) | 19.0k / 42% / 100% | 23.5k / 43% / 100% | 25,742 ± 835 (36.0k / 81.0k) | 4.9 (9 / 21) | 31.9 / 9.5 / 9.2 / **49.4%** (`c6: 303/303`) |

- **Honesty Guard (Known-Baseline Ceiling Check):** All three arms sit ~45k–55k below the converged ~80k baseline and are still inside the early quick-Tetris phase (just like `free` at step 4k was 34.0k / 11.7L), so this is strictly an **early viability & basin-lock seed**, not a converged ranking.
- **Key Takeaways:**
  1. **100% Phase-2 retention on all three height-19 wells:** Every single Tetris across 1,500 held-out EMA games landed in the assigned well (`383/383 c4`, `329/329 c5`, `303/303 c6`) with median score already at 36.0k–37.2k (1 full Tetris in ~5–6 lines).
  2. **Consistent left-flank physics gradient:** Even with identical height-19 vertical-I clearance, shifting the well rightward (`c4 → c5 → c6`, expanding the hard-to-reach left flank from 4 → 5 → 6 columns) reduced early-basin score and survival monotonically (`32.5k / 6.3L → 28.2k / 5.7L → 25.7k / 4.9L`). All three checkpoints are saved and ready to continue to convergence if desired.

### 4.3 Stage 3 — Horizontal Mirror Counterfactual Control (500 Paired Games, `seed = 91,000,000`)

Evaluating converged `free` natively vs. horizontally mirrored (`c ↔ 9 − c`, permuting `next_piece` output heads `L ↔ J, S ↔ Z`, weighted by authentic unmirrored `P_NES`):

| Checkpoint | Native 500g Mean ± SE (Med / Lines) | Mirrored 500g Mean ± SE (Med / Lines) | Paired `Mirrored − Native` |
|---|---:|---:|---:|
| `cont36k/free/best.pt` (online) | **79,734 ± 2,984** (60.0k / 43.5L) | **6,613 ± 289** (4.8k / 4.7L) | **−73,121 ± 2,988 (−24.47σ, −91.7%)** |
| `cont48k/free/latest.pt` (EMA) | **75,577 ± 2,829** (57.6k / 43.9L) | **6,419 ± 302** (4.8k / 4.8L) | **−69,158 ± 2,840 (−24.35σ, −91.5%)** |

- **Takeaway:** 12 Hz Level 29 is **massively left-right asymmetric** — far more extreme than 10 Hz Level 19 (−92% collapse vs. −44% on L19). Because 5 of 7 pieces spawn centered at col 5.0 and drop 5 rows per tap, `c0` caps at height 3–4 while `c8–c9` reach height 8–13; reflecting `free`'s right-heavy shelf (`AvgH 4.5–4.7` on `c5–c9`) onto the left edge kills the game in 4.7 lines. (Note: this 1-way control falsifies mirror isomorphism and measures OOD reflection penalty; isolating the true native `c3` vs. `c6` optimal-policy gap requires continuing `c6` to convergence.)

---

## 5. Follow-Up Experiment — Persistent Uniform Random-Well Exploring Starts (`c2..c8`)

### Hypothesis & Design
In `l29_12hz_free_s_12k` → `cont48k`, unguided self-play collapsed into a single `c3/c2` well echo chamber (`c3: 57–74%`, `c2: 19–31%`, `<5%` across `c4..c8`). Because TD(λ) + `next_piece` Retrace at γ = 1.0 on stationary Level 29 solves a state-distribution-independent Bellman equation, adding **persistent 30% uniform random-well 0-hole exploring starts across `c2..c8`** (`--phase2-seed-frac 0.30 --seed-well-range 2:8 --seed-max-h 5`, zero reward shaping, 1.0× authentic NES score, 70% empty-board training starts, 100% empty-board greedy evaluation) continuously grounds value estimates for every physically viable Tetris column `c2..c8` without biasing optimal `V*(s)`.

**Single-variable A/B parity vs. `l29_12hz_free_s_12k`:** Matches `suite_config.json` identically (`replay_capacity = 150,000`, `max_pieces = 400`, `seed = 2912`, `eval_seed = 90M`, `final_eval_seed = 91M`, `lr = 3e-4 → 3e-5`, `td_lambda = 0.85`, `regret_scale = 0.06`, `min_tau = 0.01`, `max_tau = 0.10`, `replay_ratio = 2.5`), changing only `--phase2-seed-frac 0.30 --seed-well-range 2:8 --seed-max-h 5` (plus generous `--eval-max-pieces 1200`, which had 0.0% Cap% at 600 on `free_s_12k`).

**Command (`l29_12hz_randwell_s_12k`, Est. 19.5 min on Air M5 MPS):**
```bash
.venv_dig/bin/python -u experimental/tabula_rasa_pilot/run_multi_arm.py \
  --suite-name l29_12hz_randwell_s_12k \
  --out-dir experimental/tabula_rasa_pilot/runs \
  --arms free:-1 --model-size s --value-mode next_piece \
  --start-level 29 --input-speed 12hz --fixed-level --stationary \
  --hl-v-min -1.5 --hl-v-max 10.0 --num-bins 128 \
  --num-games 256 --max-pieces 400 --eval-max-pieces 1200 \
  --scaffold-opt-steps 0 --max-opt-steps 12000 \
  --phase2-seed-frac 0.30 --seed-well-range 2:8 --seed-max-h 5 \
  --eval-every-opt 2000 --eval-games 200 --final-eval-games 500 \
  --replay-capacity 150000 --min-replay 4096 --batch-size 512 --replay-ratio 2.5 \
  --temp-profile diverse --late-temp-scale 0.35 --min-tau 0.01 --max-tau 0.10 --boltz-top-k 5 \
  --td-lambda 0.85 --regret-scale 0.06 --ema-decay 0.995 \
  --lr 3.0e-4 --lr-min 3.0e-5 --weight-decay 1e-4 --grad-clip 1.0 \
  --seed 2912 --eval-seed 90000000 --final-eval-seed 91000000
```

**Checklist:**
- [x] Implemented `tr_env_set_seed_well_range`, `--phase2-seed-frac`, `--seed-well-range` + full C++/Python tests
- [x] 3-reviewer code & command audit (Logic PASS on code, Perf & Scale PASS, Readability HOLD on test gaps/command record — all MEDIUM & LOW items fixed and re-tested)
- [x] Ran `l29_12hz_randwell_s_12k` (0 → 12k, 26.7m incl. ~3m lid pause & GPU contention; logged on `time_estimation.md`)
- [x] Ran paired 500g shootout, `V(c_w_H4, I)` well-valuation probe, and empirical per-well rollouts (`w = 2..8`) vs. `free_s_12k` and `cont36k`

### Results & Scientific Findings (`l29_12hz_randwell_s_12k` vs. `l29_12hz_free_s_12k`)

**1. 500-Game Held-Out Empty-Board Evaluation (`seed = 91,000,000`, 1-ply):**
| Run (12k Steps, Same Seed & Config) | Held-Out Mean ± SE (Med / Max) | Mean Lines (p90 / Max) | TRT% (Tetrises) | Empty-Board Tetris Wells (`c2, c3, c4, c5, c6, c7, c8`) |
|---|---:|---:|---:|---|
| `free_s_12k` (EMA, 0% seeded) | 55,541 ± 1,838 (48.0k / 247.8k) | 21.2 (44 / 119) | 15.4% (409) | `78, 304, 19, 4, 2, 2, 0` (`c3: 74%`, `c2: 19%`, `c4..c8: 6.6%`) |
| `randwell_s_12k` (EMA, 30% `c2..c8`) | **57,196 ± 1,974** (48.6k / 288.6k) | **21.3** (41 / 119) | **16.4% (435)** | `126, 262, 26, 8, 6, 4, 3` (`c3: 60%`, `c2: 29%`, `c4..c8: 10.8%`) |
| `randwell_s_12k` (online `best.pt`) | **57,457 ± 1,985** (47.4k / **343.2k**) | **21.5** (41 / 106) | **16.1% (433)** | `140, 249, 26, 7, 5, 2, 4` (`c3: 58%`, `c2: 32%`, `c4..c8: 10.2%`) |

- Paired 500-game EMA delta (`randwell_12k − free_12k`): **+1,655 ± 2,555 (+0.65σ)** — zero empty-board score penalty from spending 30% of training episodes on uniform `c2..c8` exploring starts (and slight positive edge with 1.7× more `c4..c8` opportunistic Tetrises). Note both 12k models remain below the converged 36k–48k tier (~76k–80k).
- **Learning trajectory (200g dev EMA):** At `opt2000`, `randwell` scored uniformly across all 7 columns (`7, 3, 6, 4, 7, 8, 7`; max column `c7: 19%`), and at `opt4000` still placed 44% of Tetrises outside `c2/c3` (`39, 57, 11, 26, 10, 7, 2`). As survival climbed from 9L → 21L (`opt6k → 12k`), empty-board play **organically** shifted toward `c3` (60%) + `c2` (29%) + `c4..c8` (11%) even while 30% uniform `c2..c8` seeding stayed active every step.

**2. Smoking-Gun Well-Valuation & Rollout Probe on Clean Height-4 Well Boards (`c_w_H4`, 1 Teq = 36,000 pts):**
- On a clean height-4 board with unique open well `w ∈ 2..8`, exact Bellman truth for `V(c_w_H4 | I)` is `1.000 + V(empty)` (clearing all 4 rows back to empty: **2.255 Teq** for 12k models, **2.900 Teq** for `free_36k`).

| Model | Probe | Empty | `c2` | `c3` | `c4` | `c5` | `c6` | `c7` | `c8` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `free_12k` (EMA) | `V(c_w_H4 \| I)` (truth ≈ 2.255) | 1.245 | 2.193 | 2.225 | 2.126 | 2.011 | **1.720** | **1.731** | **1.499** |
| **`randwell_12k` (EMA)** | **`V(c_w_H4 \| I)` (truth ≈ 2.255)** | 1.250 | **2.207** | **2.221** | **2.226** | **2.213** | **2.231** | **2.166** | **2.147** |
| `free_36k` (online) | `V(c_w_H4 \| I)` (truth ≈ 2.900) | 1.900 | 2.824 | 2.796 | 2.790 | 2.581 | **2.387** | 2.693 | **2.093** |
| `free_12k` (EMA) | `E[V(c_w_H4)]` (all 7 pieces) | 1.256 | 1.771 | 1.856 | 1.687 | 1.593 | 1.281 | 1.247 | 1.090 |
| **`randwell_12k` (EMA)** | **`E[V(c_w_H4)]` (all 7 pieces)** | 1.255 | **1.789** | **1.800** | **1.777** | **1.745** | **1.710** | **1.676** | **1.646** |
| `free_12k` (EMA) | Empirical 100g rollout Teq (% Tet) | — | 2.13 (89%) | 2.18 (94%) | 2.03 (94%) | 1.89 (90%) | 1.61 (74%) | 1.68 (83%) | 1.81 (70%) |
| **`randwell_12k` (EMA)** | **Empirical 100g rollout Teq (% Tet)** | — | 1.97 (91%) | **2.23 (92%)** | 2.08 (92%) | **2.13 (97%)** | **1.89 (89%)** | **2.01 (95%)** | 1.79 (82%) |

- **Takeaways:**
  1. **The echo chamber in unguided self-play was real — and 30% persistent exploring starts eliminated it completely.** Unguided `free_12k` (and even converged `free_36k`) suffered −0.51 to −0.81 Teq OOD value depression on `c6–c8` clean wells. With 30% persistent uniform `c2..c8` starts, `randwell_12k` calibrated `V(c_w_H4 | I)` razor-flat across every single column (`2.15–2.23 Teq` vs. exact `2.255`), boosting live Tetris conversion from clean `c5/c6/c7` wells to **97% / 89% / 95%** (vs. `free_12k`'s 90% / 74% / 83%).
  2. **The left-side (`c3`/`c2`/`c4`) preference is real 12 Hz Level 29 physics, not a training artifact.** Even after full cross-column calibration, expected holding value `E[V(c_w_H4)]` slopes monotonically downward from `c3 (1.800)` → `c2 (1.789)` → `c4 (1.777)` → `c5 (1.745)` → `c6 (1.710)` → `c7 (1.676)` → `c8 (1.646)` because holding a rightward well forces taller stacking on the height-3–4 left edge. From an empty board, a properly calibrated agent naturally uses `c3` (60%) + `c2` (29%) as its primary wells while taking ~11% opportunistic Tetrises across `c4..c8` whenever piece RNG opens them cleanly.

### Continuation to Convergence (`12k → 36k` Steps: `l29_12hz_randwell_s_cont36k`, Est. 43.5 min)
Exact 1-variable continuation A/B vs. `l29_12hz_free_s_cont36k` (79,734 online / 78,425 EMA, 43.5 mean lines, 5.5% TRT): matches `l29_12hz_free_s_cont36k/suite_config.json` identically (`replay_capacity = 200,000`, `max_pieces = 600`, `td_lambda = 0.88`, `lr = 1.5e-4 → 1.5e-5`, `seed = 29122`, `eval_seed = 90M`, `final_eval_seed = 91M`, plus generous `--eval-max-pieces 1200`), keeping persistent `--phase2-seed-frac 0.30 --seed-well-range 2:8 --seed-max-h 5` active throughout.

```bash
.venv_dig/bin/python -u experimental/tabula_rasa_pilot/run_multi_arm.py \
  --suite-name l29_12hz_randwell_s_cont36k \
  --out-dir experimental/tabula_rasa_pilot/runs \
  --arms free:-1 --model-size s --value-mode next_piece \
  --init-ckpts free:experimental/tabula_rasa_pilot/runs/l29_12hz_randwell_s_12k/free/latest.pt \
  --start-level 29 --input-speed 12hz --fixed-level --stationary \
  --hl-v-min -1.5 --hl-v-max 10.0 --num-bins 128 \
  --num-games 256 --max-pieces 600 --eval-max-pieces 1200 \
  --scaffold-opt-steps 0 --max-opt-steps 24000 \
  --phase2-seed-frac 0.30 --seed-well-range 2:8 --seed-max-h 5 \
  --eval-every-opt 4000 --eval-games 200 --final-eval-games 500 \
  --replay-capacity 200000 --min-replay 4096 --batch-size 512 --replay-ratio 2.5 \
  --temp-profile diverse --late-temp-scale 0.35 --min-tau 0.01 --max-tau 0.10 --boltz-top-k 5 \
  --td-lambda 0.88 --regret-scale 0.06 --ema-decay 0.995 \
  --lr 1.5e-4 --lr-min 1.5e-5 --weight-decay 1e-4 --grad-clip 1.0 \
  --seed 29122 --eval-seed 90000000 --final-eval-seed 91000000
```

- **Timing Math (Air M5 MPS, isolated, anchored on `l29_12hz_free_s_cont36k` in `time_estimation.md`):** `~40.9m` train + 90%-slot warmup (`24,000 / 587 opt/min` all-block avg; `41.8m` thermally soaked) + `~2.7m` init / `6 × 200g` dev evals / `500g` shootout = **43.5 min** (tight range **40–47 min** isolated; ~60 min if GPU is shared with foreground 3D apps).
- [x] Pre-launch 3-reviewer audit sign-off (Logic PASS, Efficiency PASS, CLI PASS — 0 HIGH, 0 MEDIUM)
- [x] Run `l29_12hz_randwell_s_cont36k` (`12k → 36k`, 67.3m under GPU contention/thermal soak) & log on `time_estimation.md`
- [x] Run 500g paired comparison vs. `free_s_cont36k`, `V(c_w_H4, I)` calibration probe, and per-well rollout analysis

#### Converged 36k Comparison (`l29_12hz_randwell_s_cont36k` vs. `l29_12hz_free_s_cont36k`)

**1. 500-Game Held-Out Empty-Board Evaluation (`seed = 91,000,000`, `eval_max_pieces = 1200`, 1-ply, 0.0% Cap%):**
| Model (36k Total Steps) | Held-Out Mean ± SE (Med / Max) | Mean Lines | TRT% (Tetrises) | Empty-Board Tetris Wells (`c2, c3, c4, c5, c6, c7, c8`) |
|---|---:|---:|---:|---|
| `free_s_cont36k` (EMA) | **78,425 ± 2,814** (60.0k / 456.0k) | **43.5** | 5.2% (281) | `73, 179, 21, 5, 1, 2, 0` (`c3: 64%`, `c2: 26%`, `c4..c8: 10.3%`, `c6..c8: 1.1%`) |
| `free_s_cont36k` (online `best.pt`) | **79,734 ± 2,984** (60.0k / 532.8k) | **43.5** | **5.5%** (301) | `94, 173, 24, 7, 1, 2, 0` (`c3: 57%`, `c2: 31%`, `c4..c8: 11.3%`, `c6..c8: 1.0%`) |
| `randwell_s_cont36k` (EMA) | 73,939 ± 2,659 (60.0k / **535.2k**) | 40.8 | 5.3% (271) | `93, 142, 17, 7, 2, 7, 3` (`c3: 52%`, `c2: 34%`, `c4..c8: 13.3%`, `c6..c8: 4.4%`) |

- Paired 500-game delta: `randwell_36k(EMA) − free_36k(EMA) = −4,486 ± 3,693 (−1.21σ)` (identical 60.0k median; new 535.2k max; −2.7 mean lines).

**2. Converged 36k Calibration & Rollout Probe on Clean Height-4 Well Boards (`c_w_H4`, 1 Teq = 36,000 pts):**
| Model (36k EMA) | Probe | Empty | `c2` | `c3` | `c4` | `c5` | `c6` | `c7` | `c8` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `free_36k` | `V(c_w_H4 \| I)` (truth ≈ 2.899) | 1.899 | 2.830 | 2.789 | 2.786 | 2.572 | **2.376** | 2.692 | **2.090** |
| **`randwell_36k`** | **`V(c_w_H4 \| I)` (truth ≈ 2.884)** | 1.884 | **2.821** | **2.857** | **2.834** | **2.819** | **2.825** | **2.817** | **2.780** |
| `free_36k` | `E[V(c_w_H4)]` (all 7 pieces) | 1.891 | 2.262 | 2.336 | 2.213 | 2.054 | 1.930 | 1.983 | 1.732 |
| **`randwell_36k`** | **`E[V(c_w_H4)]` (all 7 pieces)** | 1.852 | **2.246** | **2.282** | **2.230** | **2.152** | **2.129** | **2.121** | **2.082** |
| `free_36k` | Empirical 100g rollout Teq (% Tet) | — | 2.35 (91%) | 2.42 (90%) | 2.39 (85%) | 2.51 (92%) | 1.99 (76%) | 2.11 (84%) | 1.98 (67%) |
| **`randwell_36k`** | **Empirical 100g rollout Teq (% Tet)** | — | 2.37 (91%) | **2.50 (94%)** | 2.36 (90%) | 2.41 (95%) | **2.12 (88%)** | **2.28 (96%)** | **2.33 (86%)** |

- **Final Verdict on the Scientific Question:**
  1. **Calibration persisted all the way to 36k:** `randwell_36k` stayed razor-flat across all 7 columns (`V(c_w_H4 | I) = 2.78–2.86 Teq` vs. exact `2.884`), boosting clean-well conversion on `c6/c7/c8` from `76% / 84% / 67%` → **`88% / 96% / 86%`** (and `c8` empirical return `1.98 → 2.33 Teq`).
  2. **Both runs independently converged to the exact same 12 Hz Level 29 macro-strategy:** ~**5.2%–5.5% TRT** (~25% of total score), primary well in **`c3` (52%–64%) + `c2` (26%–34%)**, and ~10%–13% opportunistic Tetrises in `c4..c8` (`randwell` quadrupled `c6..c8` opportunistic Tetrises from `1.1% → 4.4%`). The left-side well preference (`c3 > c2 > c4 > c5 > c6 > c7 > c8`) is confirmed as genuine 12 Hz Level 29 physics, not a training artifact.
  3. **Capacity/replay trade-off of keeping 30% seeding all the way to 36k:** Holding `phase2_seed_frac = 0.30` through step 36k kept 30% of replay transitions on fresh height-5 0-hole starts instead of deep 40–100 line scrambles, costing ~2.7 lines / −4.5k (−1.2σ, within noise) on empty-board survival for the 411k `conv_row_s` net.

### Unseeded Polish (`36k → 48k`: `l29_12hz_randwell_s_polish48k`, 22.5 min vs. 21.5m Est, Merit)
Polished `l29_12hz_randwell_s_cont36k/free/latest.pt` for +12,000 pure unseeded steps (`phase2_seed_frac = 0.0`, matched identically to `l29_12hz_free_s_cont48k`: `lr = 1.0e-4 → 1.0e-5`, `td_lambda = 0.90`, `replay_capacity = 250,000`, `max_pieces = 800`, `eval_max_pieces = 1600`, `seed = 29123`).

| Model (500g Held-Out `seed = 91M`, 1-ply) | Mean ± SE (Med / Max) | Mean Lines | TRT% | Empty-Board Tetris Wells (`c2..c8`) | Paired vs. `polish_48k(EMA)` |
|---|---:|---:|---:|---|---:|
| `free_36k` (EMA) | 78,425 ± 2,814 (60.0k / 456.0k) | 43.5 | 5.2% | `73, 179, 21, 5, 1, 2, 0` | −82 ± 3,769 (−0.02σ) |
| `free_48k` (EMA) | 75,577 ± 2,829 (57.6k / 457.2k) | 43.9 | 4.1% | `69, 142, 8, 1, 2, 4, 0` | +2,766 ± 3,833 (+0.72σ) |
| **`polish_48k` (EMA)** | **78,343 ± 2,765** (**61.8k** / 456.6k) | **43.5** | **5.3%** | `94, 160, 24, 3, 0, 4, 1` (`c3: 56%`, `c2: 33%`, `c4..c8: 11.2%`) | — |
| **`polish_48k` (online)** | **78,536 ± 2,831** (61.2k / 345.6k) | 43.2 | **5.5%** | `92, 165, 29, 2, 0, 5, 2` | — |

- **Calibration Retained 100% After Unseeded Polish (`V(c_w_H4 | I)`, exact truth `1 + V(empty) ≈ 2.996 Teq`):**
  - `free_48k(EMA)`: `2.952, 2.898, 2.878, 2.623, 2.603, 2.739, 2.202` (−0.39 to −0.81 Teq OOD collapse on `c5..c8`).
  - **`polish_48k(EMA)`:** **`2.968, 2.973, 2.947, 2.934, 2.939, 2.921, 2.922`** (within 0.02–0.07 Teq of exact Bellman truth across every single column `c2..c8`; `E[V(c_w_H4)] = 2.357, 2.407, 2.343, 2.250, 2.234, 2.204, 2.196`).
- **Takeaway:** Two completely different training histories (unguided `free` vs. 36k 30%-random-well + 12k unseeded polish) independently converged to the **exact same 12 Hz Level 29 policy tier** (~78.4k, 43.5 mean lines, 5.3% TRT, `c3`/`c2` primary wells + ~11% `c4..c8` opportunistic Tetrises), while the seeded-then-polished recipe preserved full cross-column value calibration with zero empty-board score penalty.

### Live Interactive Viewer
- Wired 12 Hz stationary Level 29 support into [inspector_moves_lib.cpp](../../experimental/tabula_rasa_pilot/inspector_moves_lib.cpp), [deep_search.py](../../experimental/tabula_rasa_pilot/deep_search.py), [inspector_server.py](../../experimental/tabula_rasa_pilot/inspector_server.py), and [inspector.html](../../experimental/das_tablebase/inspector.html) (`nn_insp_list_moves_ex`, `tr_expand_boards_all7_ex`, uncapped stationary HUD/autoplay). Runs on CPU (~15 ms/move 1-ply, ~81 ms/move `2ply_k5`) with zero MPS training contention.
