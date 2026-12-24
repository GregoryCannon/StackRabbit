# NN-Only RL Plan for 10 Hz NNB NES Tetris

**Date:** December 23, 2026
**Status:** Phases 0–5 completed & ready for Level 18 → 29 handoff (**386.9k** pure 1-ply / **412.3k** `2ply_k5` fixed L19, and **509.8k ± 4.3k** under authentic progressive NES L19 → 29 `20×–30×` scoring on 350 unseen `2ply_k5` games — +44.6k fixed / ~+60k scaled above our prior 15M tablebase+NN agent, using `rc_m` 979k params on exact raw 3 planes). Phase 5 overnight Expert Iteration solved Phase 4's HL-Gauss signal-to-noise wall via **Exact 7-Head 2-Ply Bellman + Direct Sibling-Difference Huber Loss (`V2_diff`)**, proved `rc_m` (979k) decisively beats `rc_l` (2.12M) on performance-per-millisecond, and a top-out autopsy revealed **95.7% survival to 90 lines** and **91.4% to 99 lines** (49.2% of all top-outs are optimal line-99 sell-outs gambling for a 99→103 overflow Tetris).
**Hardware:** Apple M4 Pro MacBook Pro (48 GB unified memory, PyTorch MPS float32, C++ `.dylib` via `ctypes`).
**Glossary:** Common NES Tetris, tablebase, and neural network terms (TB, NN, NB, NNB, RT, TRT, MDP, OOD, PPI, MAE, SE, MC, γ) are defined in [shared_glossary.md](../shared_glossary.md).
**Origin:** Executes **Option A** from [strategic_reassessment.md](../strategic_reassessment.md). Hardware throughput rates and ±25% ETA logs are tracked in [time_estimation.md](../time_estimation.md).

### Project-Specific Terms
- **Reinforcement Learning (RL):** Training the neural network directly from self-play games and exact undiscounted NES Tetris score (γ = 1.0) with no tablebase.
- **Temporal-Difference (TD) & Retrace(λ):** Value learning that blends multi-step realized game rewards with future network value estimates; Retrace(λ) dynamically cuts eligibility traces when exploratory moves deviate from greedy play.
- **Histogram Loss Gaussian (HL-Gauss):** Distributional value head predicting a categorical probability distribution over binned expected remaining scores (in Tetris-equivalents) rather than a single scalar mean, improving gradient stability across high-variance games.
- **Tetris-Equivalent (Teq):** One 4-line Tetris score at the active level (22,800 points on Level 18; 24,000 points on fixed Level 19).
- **Kullback-Leibler Divergence (KL):** Distribution-matching loss used here to transfer a teacher's softmax move-ranking probabilities over all legal placements into the student network.
- **Exponential Moving Average (EMA):** Smoothly averaged copy of network weights (decay 0.995) used for stable target valuation and evaluation.
- **Metal Performance Shaders (MPS):** Apple Silicon GPU backend used by PyTorch on macOS.
- **Expectimax:** Exact lookahead search over deterministic piece placements (`max` nodes) and the exact 7×7 NES Markov piece-transition matrix (`chance` nodes).

---

## 1. Goal & Design Principles

The goal of this project is to build the **strongest possible 10 Hz NNB NES Tetris agent** using neural-only RL — without tablebases, discount-factor surrogates, hand-engineered feature priors, or fragile boundary-margin patches. (We dropped the "tabula rasa" label after Phase 0 showed that completely unguided self-play locks into suboptimal interior wells within 30 minutes and benefits from explicit, temporary Phase-1 well scaffolding to explore edge-well basins before switching to pure unshaped NES score.)

1. **Zero strategic priors in the network inputs or objective:**
   - **Inputs:** Only 3 raw spatial planes (binary filled cells, normalized row coordinate, normalized column coordinate) plus 6 raw game-state scalars (remaining lines fraction, one-hot lines modulo 4, gravity regime). No hole counts, bumpiness, well indicators, or column-9 features.
   - **Objective:** Exact undiscounted remaining NES score until top-out or line cap (γ = 1.0), measured in Tetris-equivalents.
   - **Physics:** Exact NES 10 Hz movement/lock generation and exact 7×7 NES Markov piece-transition probabilities (`selfplay_env.cpp`).
2. **Spatial architecture:** `ConvRowTransformer` (2D convolutional stem + row-level self-attention transformer + 7-head HL-Gauss value output), originally validated in [2026-12-17_nnb_l18_dig_architecture_plan.md](2026-12-17_nnb_l18_dig_architecture_plan.md):
   - `conv_row_s`: 411k–444k parameters (used in early pilots and 30-line scouts).
   - `conv_row_m`: 854,424 parameters (160 HL-Gauss bins spanning −5.0 to +26.75 Teq, 21 tokens: 20 rows + 1 global; used for Phases 2–4).
   - `rc_m` (`conv_row_m` with `use_col_tokens=True`): 978,712 parameters (31 tokens: 20 rows + 10 full-height columns + 1 global, still on the exact raw 3 planes; introduced in Phase 5 to give direct vertical column visibility without hand-engineered features).
   - `rc_l` (`stem=48, d_model=192, nhead=6, ffn=384, layers=5, use_col_tokens=True`): 2,121,812 parameters (tested in Phase 5 Step 4/7c/8a; 2.5× slower than `rc_m` at runtime with no score win, confirming `rc_m` is the live-play Pareto winner).
3. **Value representation upgrade (`next_piece` mode):**
   - Early pilots predicted V(b', previousPiece) — forcing the 7 output heads to implicitly average over the unknown next piece.
   - Starting in Phase 2, we upgraded to **V(b', nextPiece)** — predicting the continuation value *conditioned on the next piece that actually spawns* — and computing the exact expected value of an afterstate via the 7×7 NES piece-transition matrix:
     $$V_{\text{exp}}(b', p_{\text{prev}}) = \sum_{q=0}^{6} P_{\text{NES}}(q \mid p_{\text{prev}})\, V(b', q)$$
   - **Why this matters even in NNB:** Even though the player does not see the next piece when committing a move, the *environment* reveals which piece actually spawned one step later. Training the exact spawned head with Rao-Blackwellized Retrace(λ) eliminates piece-randomness variance from the TD target and gives the network explicit per-piece sensitivity (for example, distinguishing whether a board survives an S/Z/O drought versus needing an I-piece).
4. **Apple Silicon MPS performance findings:**
   - On M4 Pro MPS, **float32 is strictly faster than bfloat16** (bfloat16 was 10% slower on inference and 74% slower on training).
   - **Static shape bucketing is mandatory on MPS:** Padding inference and training batches to fixed buckets (multiples of 128 boards and 16 candidates, padded with real dataset boards to preserve authentic BatchNorm statistics) eliminated a **3.4× MPSGraph recompilation slowdown** (210 → 62 ms/optimizer step).
   - Native standalone C++ binaries are blocked on this MacBook Pro; C++ engine modules are compiled as `-shared -fPIC` dynamic libraries in `build/py_dylibs/` and called from Python via `ctypes`.

---

## 2. Phase Checklist & Roadmap

- [x] **Phase 0 — Cold-Start Proof of Concept (Level 18, 130-line, `conv_row_s`):** Verified pure zero-shaping RL learns Tetrises from random weights on a laptop (374k vanilla / 422k–436k with 50% seeded starting boards in 30 minutes) and identified local-basin lock-in (spontaneous column-6 and column-7 wells).
- [x] **Phase 1 — Multi-Arm Well Exploration (Level 19, 30-line, 4 arms `c0`, `c6`, `c7`, `c9`):** Tested 4 well columns simultaneously under a harder speed regime (fixed Level 19, 10 Hz NNB) using a temporary Phase-1 well scaffold followed by pure unshaped NES-score Phase 2. Established `c0` (left well) and `c9` (right well) as the clear top two stacking strategies over interior wells `c6` and `c7`.
- [x] **Phase 2 — 100-Line Level 19 Autonomous Training (`conv_row_m`, `next_piece` mode, `c0` & `c9`):** Warm-started 100-line `conv_row_m` from the 30-line teachers (fixing an initial MC-only OOD collapse via Decision-Level Teacher Q-KL distillation), trained Stage 1 (28,000 optimizer steps per arm, 1-ply Retrace(λ)), tested Stage 2 (5,000 steps of online selective 2-ply TD), and ran a 500-game held-out 2×2 shootout. Beat our prior best tablebase agent (~360–370k) by reaching **390.5k (`c0`)** and **384.4k (`c9`)** with selective 2-ply.
- [x] **Phase 3 — Deeper Runtime Search Scaling (`deep_search.py`, Full 2-Ply / Pruned 3-Ply / Pruned 4-Ply):** Built general batched N-ply expectimax with bit-exact board deduplication (`tr_expand_boards_all7`, `tr_dedup_boards`), proved `2ply_k5` matches true full 2-ply on 99.92% of moves at 4.2× speed, and ran a 200-game paired `c0` vs. `c9` comparison up through pruned 3-ply (**406.8k `c0`** / **395.6k `c9`**, narrowing the gap from +24.2k to +11.2k / 1.73σ).
- [x] **Phase 4 — 2-Ply Self-Distillation, Continuation Ceiling (`S1b`), Symmetry Audit, & Policy-Head Diagnostics:**
  - [x] Step A: Extended `bootstrap_warmstart.py` with `2ply_k5` teacher search, safe 2-ply/1-ply Q-stitching, disagreement-balanced KL sampling, `--init-student-from-teacher`, atomic `harvest_data.npz` persistence/reuse, and Level-19-calibrated OOD probes; passed 3-reviewer audit + post-fix sign-off.
  - [x] Step B: Harvested 300 complete `2ply_k5` games per arm (~78k full decisions, ~7.7k disagreements per arm, teacher playing at 403.6k `c0` / 405.6k `c9`) and ran initial warm-start distillation (`l19_100l_sd1_2ply_c0_c9`), then ran 3 controlled diagnostics (`diag_2ply_sharp_kl.py`, `diag_2ply_ablation.py`, `diag_policy_head.py`) confirming a signal-to-noise wall inside 3-plane `conv_row_m` (median 2-ply Q-gap = 0.0163 Teq vs. ~0.045 Teq per-board MAE).
  - [x] Step C: Ran `S1b` 1-ply continuation (+20k steps/arm → 48k total: 363.9k `c0` / 350.0k `c9` 1-ply, flat 398.8k / 385.7k `2ply_k5`), confirming `conv_row_m` reached its 1-ply RL plateau; ran the 2×2 horizontal mirror counterfactual control proving `c0` vs. `c9` asymmetry comes from NES 10 Hz Level 19 reachability caps (height 5 left edge vs. height 8 right edge); audited 1-ply blunders showing the biggest −17k to −41k errors are vertical trench-capping on messy `H = 11–13` boards.
- [x] **Phase 5 — Row + Column Dual-Token Transformer (`rc_m`) & Value-First 2-Ply Self-Distillation (Completed):**
  - [x] Step 1: Added `use_col_tokens=True` to `ConvRowTransformer` (`models.py`) and wired `rc_m` & `rc_l` across `train_pilot.py`, `run_multi_arm.py`, `bootstrap_warmstart.py`, and `test_multi_arm.py`; passed full unit test suite and independent code review.
  - [x] Step 2: Cold warm-started `rc_m` on `c0` from `S1b c0` (`l19_100l_ws_rc_m_c0`, 4,000 steps, 21.5 min) → **334,294 ± 8,136 EMA** (+45.6k ahead of `conv_row_m`'s `warmstart_v2`).
  - [x] Step 3: Ran 40k steps of 1-ply Retrace(λ) RL on `rc_m c0` (`20k + 20k`, `59.3m + 60.9m`) → new 1-ply RL record **369,122 ± 3,919** (73.4% surv, spotless OOD `spH18 = 0.87`, +5.2k over `S1b`, +7.1k over `S1`) and new `2ply_k5` record **410,486 ± 4,259** (87.5% surv, 421.6k med).
  - [x] Step 4 (6-Hour Overnight Value-First Self-Distillation Suite, 5h 50m actual, 12/12 ETA Merits): Built and 3-reviewer+fresh-audited `harvest_2ply_7head.py` and `distill_2ply.py`, harvested 600 exact 7-head `2ply_k5` games (450 clean + 150 danger), and benchmarked `V1` (pure 7-head Bellman: **377.6k**), `V1_mc` (Bellman + 25% chosen MC: 320.1k scale-clash failure), **`V2_diff` (7-head Bellman + Direct Sibling-Difference Huber `δ = 0.05`: 386,913 / 386,430 1-ply, 400.8k med, 78.4% surv, 412,254 `2ply_k5` record, spotless OOD `spH18 = 0.59`)**, `rc_l` 2.12M (386.7k 1-ply / 406.4k `2ply_k5` at 2.5× slower latency), Policy-Iteration RL polish (`ei1_rl`: 385.5k 1-ply / 406.5k `2ply_k5`), and Round-2 Expert Iteration (`ei2_rc_m`: 386.9k 1-ply / 403.5k `2ply_k5`, confirming Round-1 `V2_diff_w6` saturation).

---

## 3. Phase 0: Cold-Start Proof of Concept (Level 18, 130-Line)

**Question:** Can pure tabula rasa RL with zero reward shaping escape the early Singles local optimum and learn to stack Tetrises on a single laptop?

We built the lockstep C++ self-play engine (`selfplay_env.cpp`) and `train_pilot.py` (top-K Boltzmann exploration + backward Retrace(λ) + uniform replay + HL-Gauss) and ran two 30-minute `conv_row_s` pilots on Level 18, 130-line 10 Hz NNB (0% seeded vanilla vs. 50% seeded diverse midgame starting boards, 256 concurrent games, ~20,000–21,000 optimizer steps):

| Pilot Run | Optimizer Steps | Final Mean Score | Final Median | Peak Mean (Step) | Survival | TRT | Dominant Emergent Well |
|---|---:|---:|---:|---:|---:|---:|---|
| `vanilla_s_l18_30m` (0% seeded) | 20,902 | **374,043** | 405,130 | 374,043 (20,902) | 66.4% | 46.9% | Column 6 (98.6% of Tetrises) |
| `seeded50_s_l18_30m` (50% seeded) | 20,185 | **421,617** | 455,200 | **435,871** (16,945) | 60.9% (peak 75.0%) | 54.2% | Column 7 (98.7% of Tetrises) |

### Key Takeaways from Phase 0
1. **Tabula rasa RL works cleanly on a laptop:** Even from 100% empty boards with zero reward shaping, the network climbed from 65 points at step 0 to 104k by step 4,300, 277k by step 11,000, and **374k** in 30 minutes. Seeding 50% of starting boards accelerated learning sharply, reaching **435.9k** (75% survival, 52% TRT) within 25 minutes.
2. **Spontaneous basin lock-in is real:** Both runs spontaneously locked onto interior wells (column 6 in the vanilla run, column 7 in the seeded run) because early in training, any open well is vastly better than no well, and once the replay buffer fills with one column's shapes, gradient updates reinforce that single basin. Because a center well is much easier to discover early than an edge well — yet unlikely to be optimal on fast levels — comparing candidate strategies required explicitly guiding parallel arms into distinct well basins during early exploration and then removing the scaffold completely.

---

## 4. Phase 1: Four-Arm Well Comparison (Level 19, 30-Line)

**Motivation:** Level 18 over 130 lines was forgiving enough that survival and efficiency took long games to differentiate. We moved to a sharper testbed — **fixed Level 19 (2 frames per row), 10 Hz NNB, 30-line cap** — and ran four `conv_row_s` arms simultaneously (`run_multi_arm.py`, `l19_30l_c0_c6_c7_c9`): **column 0** (left well), **column 6**, **column 7**, and **column 9** (right well).

**Two-phase scaffold protocol (zero permanent bias):**
- **Phase 1 (steps 0–4,000):** Mild temporary well scaffold encouraging each arm to discover its assigned well column.
- **Phase 2 (steps 4,001–16,000):** Scaffold completely removed (pure unshaped NES score, replay flushed, cosine learning rate decay). Every reported checkpoint and score is strictly from unshaped Phase 2.

### 1,000-Game Held-Out Paired Shootout (Seed 91,000,000)

| Rank | Arm (Well) | Checkpoint | Mean ± SE | Median | Max | Survival | TRT | Paired vs. Leader | Well Purity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| #1 | **`c0` (Left)** | `best_ema.pt` (step 14,000) | **123,908 ± 1,097** | 130,800 | 192,800 | **78.8%** | **62.0%** | Leader | 99.9% |
| #2 | **`c9` (Right)** | `best.pt` (step 14,000) | **120,613 ± 1,128** | 129,600 | 192,800 | 76.0% | 61.1% | −3,296 ± 1,317 (−2.50σ) | 99.9% |
| #3 | `c7` (Interior) | `best_ema.pt` (step 16,000) | 115,440 ± 1,120 | 127,200 | 192,800 | 72.7% | 58.2% | −8,469 ± 1,360 (−6.23σ) | 99.8% |
| #4 | `c6` (Interior) | `best.pt` (step 14,000) | 112,443 ± 1,086 | 114,400 | 172,800 | 70.9% | 56.5% | −11,465 ± 1,326 (−8.65σ) | 99.9% |

*(Theoretical maximum on fixed Level 19, 30 lines is 192,800 points: 7 Tetrises + 1 Single + 1 overflow Tetris at line 29→33. Three of the four arms achieved exact theoretical-maximum games.)*

### Key Takeaways from Phase 1
- **Edge wells (`c0` and `c9`) decisively beat interior wells (`c6` and `c7`)** by +5.2k to +11.5k (+6.2σ to +8.6σ) even on a 30-line horizon. We shelved `c6` and `c7` as primary stacking strategies (noting they remain useful later as backup/dependency-conversion skills) and focused full compute on scaling **`c0` and `c9`**.
- Because these 30-line `conv_row_s` models were still undertrained, we treated the small `c0` vs. `c9` gap (−3.3k) as preliminary rather than settled, and upgraded the target regime to **fixed Level 19, 100-line cap, 10 Hz NNB** with **`conv_row_m`** (854k parameters, `next_piece` mode).

---

## 5. Phase 2: 100-Line Level 19 Overnight Run (`conv_row_m`, `c0` & `c9`)

During a 5 hour 33 minute autonomous run (02:19–07:52 PST), we executed a non-monolithic five-step plan, evaluating every stage before deciding how to run the next.

### 5.1 Step 1 — Horizon Warm-Start (30-Line `conv_row_s` → 100-Line `conv_row_m`)

Rather than spending compute re-learning basic stacking from scratch, we built `bootstrap_warmstart.py` to roll out 2,560 complete unseeded 100-line games per arm (50% pure greedy + 50% exploring-prefix with strictly greedy suffix, ensuring zero survivorship bias) using the 30-line teachers with pre-move-anchored line mapping (`map_lines_for_teacher`).

- **Attempt 1 (MC-only value regression, `l19_100l_warmstart_c0_c9`, 9.6 minutes):** **Failed completely** — students scored **15,556 (`c0`)** and **4,069 (`c9`)** with 0.0% survival even though the teachers themselves played 100-line games at 336.1k (`c0`) and 306.8k (`c9`).
  - *Root cause:* Pure single-trajectory MC regression only labels the *chosen* afterstate, never the ~22 rejected bad placements. On unseen messy/blunder moves, the cold-initialized student predicted optimistic values and immediately walked off a cliff.
- **Attempt 2 (MC + Decision-Level Teacher Q-Softmax KL distillation + static MPS bucketing, `l19_100l_warmstart_v2_c0_c9`, 12.3 minutes):** Adding 24,000 Algorithm-R reservoir-sampled teacher decisions with full-candidate Q-softmax KL loss (distill weight 2.0, teacher temperature 0.08 Teq, student temperature 0.12 Teq), per-head [−0.25, v_max] clamping before NES weighting, and static 128-board / 16-candidate MPS bucketing (cutting step time 3.4× from 210 to 61.3–63.3 ms/step) immediately lifted cold `conv_row_m` students to:
  - **`c0`:** **288,741 ± 11,560** EMA (298,072 online, 341.6k median, 37.5% survival, 50.3% TRT, 100% column-0 purity)
  - **`c9`:** **282,656 ± 10,832** EMA (273,688 online, 333.8k median, 35.2% survival, 49.9% TRT, 100% column-9 purity)

### 5.2 Step 2 — Stage 1: 1-Ply Retrace(λ) Self-Play (`l19_100l_s1_m_c0_c9`)

We trained both warm-started `conv_row_m` arms in lockstep for **28,000 optimizer steps per arm** (97.4 minutes total, sustained 580 aggregate steps/minute, flat 3.2 GB MPS memory, replay ratio 3.0, `diverse` Boltzmann exploration tapering via `late_temp_scale = 0.35`, ~30,233 games / 4.83M transitions on `c0` and ~33,914 games / 4.83M transitions on `c9`).

Dev-seed (90,000,000, 128-game) EMA progression during Stage 1:

| Milestone | Wall Time | `c0` Games | `c0` EMA Mean (Surv / TRT) | `c9` Games | `c9` EMA Mean (Surv / TRT) |
|---|---:|---:|---|---:|---|
| `init` | 0.4 minutes | 0 | 288,741 (37.5% / 50.3%) | 0 | 282,656 (35.2% / 49.9%) |
| `opt4000` | 14.9 minutes | 5,664 | 303,291 (64.1% / 49.6%) | 7,346 | 299,778 (60.2% / 45.7%) |
| `opt8000` | 28.6 minutes | 10,258 | 343,341 (69.5% / 53.2%) | 12,934 | 319,594 (59.4% / 50.6%) |
| `opt16000` | 56.0 minutes | 19,422 | 344,250 (66.4% / 53.7%) | 22,843 | 331,088 (67.2% / 52.1%) |
| `opt20000` | 69.7 minutes | 23,594 | 366,722 (78.1% / 55.8%) | 27,223 | 341,200 (68.0% / 52.5%) |
| `opt28000` | 97.4 minutes | 30,233 | **359,150** (75.0% / 55.8%) | 33,914 | **342,681** (63.3% / 53.6%) |

### 5.3 Steps 3–5 — Stage 2 (Online Selective 2-Ply TD) & 500-Game Held-Out 2×2 Shootout

Before Stage 2, a 6.2-minute calibration (`step3_calibrate_2ply.py`) tuned a selective 2-ply trigger (top-3 ply-1 candidates, triggering on holes > 0, height ≥ 12, or top-2 1-ply Q-gap < 0.015 Teq → ~37–38% trigger rate). We then trained Stage 2 (`l19_100l_s2_2ply_c0_c9`) for **5,000 optimizer steps per arm** (104.5 minutes, ~2,730 games / 700k transitions per arm, replay ratio 4.0) using pure value-target Retrace(λ) over selective 2-ply self-play (no policy-ranking KL loss).

Finally, we ran a **500-game paired held-out 2×2 shootout** (seed 91,000,000, `final_2x2_shootout_500g.json`, 31.7 minutes) comparing Stage 1 (`S1`) vs. Stage 2 (`S2`) under both `1ply` and `selective_2ply` (top-3, ~37–44% trigger):

| Model & Search | Mean ± SE | Median | 90th Pct | Survival | TRT | 0-Hole Tetrises | Move-10 Holes |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`S1 c0` (1-ply)** | **362,029 ± 4,077** | 383,200 | 444,840 | 72.0% | 56.5% | **88.8%** | **7.4%** |
| `S2 c0` (1-ply) | 347,316 ± 4,705 | 376,000 | 448,480 | 54.6% | 56.3% | 83.0% | 13.0% |
| `S1 c9` (1-ply) | **342,091 ± 4,177** | 364,000 | 426,480 | 67.4% | 53.3% | 82.2% | 17.4% |
| `S2 c9` (1-ply) | 328,426 ± 4,932 | 355,600 | 441,240 | 53.6% | 53.3% | 77.8% | 21.8% |
| **`S1 c0` (selective 2-ply)** | **390,460 ± 3,479** | **403,000** | 461,600 | **81.4%** | 59.6% | 87.9% | 8.0% |
| `S2 c0` (selective 2-ply) | 388,590 ± 3,665 | 402,800 | **465,640** | 74.2% | **59.9%** | 83.6% | 12.2% |
| `S1 c9` (selective 2-ply) | 379,534 ± 3,242 | 396,000 | 456,840 | **80.6%** | 57.5% | 83.0% | 14.2% |
| **`S2 c9` (selective 2-ply)** | **384,364 ± 3,150** | 395,400 | 459,200 | 72.2% | 58.2% | 78.3% | 19.4% |

### Key Takeaways from Phase 2
1. **Milestone surpassed:** Both `S1 c0` (**390.5k**) and `S2 c9` (**384.4k**) decisively beat our prior best tablebase agent (~360–370k on Level 19 100-line 10 Hz NNB) using zero tablebases and zero hand-crafted heuristics.
2. **Stage 2 pure-value 2-ply TD regressed `1ply` and survival:** Without policy-ranking supervision and with 11× fewer games (2.7k vs. 30k), Stage 2 lifted value estimates (`empty` rose +0.28 to +0.35 Teq; `c9` `clean_H12` jumped from 1.93 to 3.89 Teq) without tightening 1-ply move precision, causing **−14.7k (`c0`) / −13.7k (`c9`)** on 1-ply (survival down −14% to −17%), +4–5% more move-10 opening holes, −4.5% fewer 0-hole Tetrises, and −7% to −8% survival even under 2-ply. **`S1` remained our strongest overall checkpoint on both arms.**
3. **Behavioral audit of the `c0` vs. `c9` gap:** At move 10 (heights 2–4, well below any 10 Hz reachability constraint), `S1 c9` created more than double the opening holes of `S1 c0` (17.4% vs. 7.4% at 1-ply; 14.2% vs. 8.0% at 2-ply) and had lower 0-hole Tetris cleanliness (82.2% vs. 88.8%). This strongly indicated that `c9` was simply further behind in training (having started from a weaker 30-line teacher) rather than facing an intrinsic right-well ceiling penalty.

---

## 6. Phase 3: Deeper Runtime Search Scaling (`deep_search.py`)

To measure how far the existing `S1` models scale with deeper expectimax search — and to identify the best teacher search for Expert Iteration — we added general batched board expansion (`tr_expand_boards_all7`) and exact `(rows[20], lines, level)` deduplication (`tr_dedup_boards`) in `selfplay_env.cpp`, along with `deep_search.py` (audited with zero HIGH findings and verified against a brute-force multi-ply reference in `test_deep_search.py`).

### 6.1 Ply-1 Pruning Audit & Depth Scaling Sweep on `S1 c0` (`deep_search_scaling.json`, 44.0 minutes)

Across 1,280 real game decisions compared against exact **Full 2-ply** (expanding all ~23 legal ply-1 moves):

| Ply-1 Beam Width (`k1`) | Agreement with Full 2-Ply | Mean Regret (Teq) |
|---|---:|---:|
| `k1 = 1` (1-ply) | 91.02% | 0.00263 |
| `k1 = 3` | 99.84% | 0.00001 |
| **`k1 = 5` (`2ply_k5`)** | **99.92% (1,279 / 1,280)** | **0.00000** |
| `k1 = 8` | 99.92% | 0.00000 |

Paired depth-scaling ladder on `S1 c0` (seed 91,000,000):

| Search Config | Games | Mean ± SE | Median | Survival | TRT | ms/move | Trigger | Dedup | Paired Contrast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1ply` | 100 | 368,552 ± 7,857 | 384,800 | 73.0% | 56.0% | 0.44 | 0.0% | 1.01× | Baseline |
| `2ply_sel_k3` (37% trig) | 100 | 384,928 ± 8,209 | 400,200 | 79.0% | 59.6% | ~4.5 | ~38% | — | +16,376 vs. `1ply` (+1.44σ) |
| **`2ply_k5`** (k1 = 5, 100%) | 100 | **402,968 ± 6,890** | 412,800 | 83.0% | 60.7% | **13.47** | 100.0% | 1.03× | **+34,416 vs. `1ply` (+3.70σ)** |
| `2ply_full` (all ply-1) | 50 | 397,600 ± 11,884 | 409,200 | 82.0% | 60.6% | 57.04 | 100.0% | 1.07× | −360 ± 325 vs. `2ply_k5` (−1.11σ) |
| **`3ply_sel_k2`** (k1 = 5→2, k2 = 2) | 50 | **415,608 ± 7,417** | 427,200 | **90.0%** | **62.3%** | 44.47 | 47.1% | 1.08× | +33,768 vs. `1ply` (+4.10σ) |
| `4ply_sel` (k1 = 5→2, k2 = 1, k3 = 1) | 32 | 403,325 ± 10,717 | 418,000 | 78.1% | 60.9% | 93.44 | 38.5% | 1.31× | −15,075 vs. `3ply_sel_k2` (−1.59σ) |

*(Takeaway: `2ply_k5` is statistically indistinguishable from full 2-ply at **4.2× speed**. And k2 = 2 tactical ply-2 branching in `3ply_sel_k2` outperformed k2 = 1, k3 = 1 deeper greedy rollout in `4ply_sel` at half the latency.)*

### 6.2 200-Game Paired Search Scaling: `S1 c0` vs. `S1 c9` (`deep_search_3ply_c0_c9_200g.json`, 115.4 minutes)

| Search Mode | `S1 c0` Mean ± SE | `c0` Median / Surv / TRT | `S1 c9` Mean ± SE | `c9` Median / Surv / TRT | Paired `c0 − c9` |
|---|---:|---|---:|---|---:|
| **`1ply`** | **367,580 ± 5,942** | 382.8k / 72.5% / 56.7% | **343,350 ± 6,840** | 366.0k / 70.0% / 53.3% | +24,230 ± 8,389 (+2.89σ) |
| **`2ply_k5`** | **404,912 ± 4,808** | 415.4k / 85.0% / 61.2% | **389,162 ± 4,794** | 396.8k / 80.0% / 58.5% | +15,750 ± 5,929 (+2.66σ) |
| **`3ply_sel_k2`** | **406,790 ± 4,954** | 420.8k / **88.5%** / 61.5% | **395,598 ± 5,286** | 406.2k / 80.0% / 60.0% | **+11,192 ± 6,475 (+1.73σ)** |

### Key Takeaways from Phase 3
1. **Deeper search halved the `c0 − c9` gap:** As search depth increased (`1ply` → `2ply_k5` → `3ply_sel_k2`), `c0 − c9` shrank from **+24.2k (+2.89σ)** → **+15.8k (+2.66σ)** → **+11.2k (+1.73σ, ~2.8%)**. `c9` gained **+52,248** from 1-ply to 3-ply (+45.8k from 2-ply alone) versus `c0`'s **+39,210** (+37.3k from 2-ply), corroborating that `c9` simply had more tactical slack from being more undertrained.
2. **`2ply_k5` captures 88%–95% of the 3-ply lift at ~3× speed:** At 100-game batch size (500 ply-1 parents ≤ 768 single-chunk limit), `2ply_k5` runs at 13.5 ms/move (~5.9 minutes per 100 games, ~20% faster per game than 200-game batches that split into `[768, 232]`), making it the ideal search teacher for self-distillation.
3. **Emergent discovery of NES 10 Hz Level 19 spawn-reachability physics:** Probing `S1 c0` and `S1 c9` across flat clean stacks (lines = 20, averaged over all 7 pieces) revealed that the zero-prior networks independently discovered NES Tetris's 5-tap left vs. 4-tap right reachability cliff at 10 Hz Level 19:
   - `S1 c0` (left well): `empty = 11.38`, `clean_H6 = 11.69` (`3hole_H6 = 9.22`), **`clean_H8 = 0.26`**, `clean_H10 = 0.00`, `clean_H12 = 0.00`, `spire_H18 = 1.38`.
   - `S1 c9` (right well): `empty = 10.83`, `clean_H6 = 11.14` (`3hole_H6 = 8.40`), **`clean_H8 = 10.54`**, `clean_H10 = 7.07`, `clean_H12 = 1.90`, `clean_H14 = 0.14`, `clean_H16 = 0.01`, `spire_H18 = 1.33`.
   - Because an I-piece spawning at column 5 needs 5 taps (30 frames = 15 rows of fall) to reach column 0 versus 4 taps (24 frames = 12 rows) to reach column 9, a flat height-8 stack is already unreachable for a left-well I-piece while remaining playable for a right-well I-piece. OOD probes were calibrated accordingly (`clean_H6 > 3hole_H6` and `clean_H6 > clean_H12 ≥ clean_H14 ≥ clean_H16` with symmetric center spire `{4, 5}`).

---

## 7. Phase 4: First 2-Ply Self-Distillation Attempt (`SD1`) & Root-Cause Diagnosis

### 7.1 Implementation & Step B Harvest (`l19_100l_sd1_2ply_c0_c9`, 37.9 minutes)

We extended `bootstrap_warmstart.py` with `--teacher-search-mode 2ply`, safe 2-ply/1-ply Q-stitching (`stitch_2ply_distill_targets` — uniform shift-down of rejected moves strictly below healthy top-5 contenders while flooring surviving moves at 0.0 > `DEAD_SPAWN_TIEBREAK`), disagreement-balanced KL sampling (`--distill-disagree-frac 0.5`), warm-starting from the `S1` teacher (`--init-student-from-teacher`, `cold_start_ramp = False`), `--mc-weight 0.25`, Level-19-calibrated OOD probes, and atomic `harvest_data.npz` persistence/reuse (passing a full 3-reviewer audit plus fresh post-fix verification).

Step B harvested **300 complete `2ply_k5` games per arm** (3 batches of 100 games: 150 pure greedy + 150 exploring-prefix/greedy-suffix) and trained 1,500 warm-start steps per arm (learning rate 1e-4 → 1.5e-5, MC weight 0.25, distill weight 2.0, T = 0.08 for both teacher and student, 50% disagreement KL batches):

- **Saved 2-ply harvests (persisted on disk for reuse):**
  - `c0`: Teacher greedy 150 games = **403,576** (416.8k median, 82.7% survival, 61.4% TRT); 67,457 MC transitions; 78,326 full decisions; **7,708 disagreements (9.84%)**; harvested in 17.2 minutes.
  - `c9`: Teacher greedy 150 games = **405,563** (407.6k median, 85.3% survival, 61.5% TRT); 65,721 MC transitions; 78,003 full decisions; **7,766 disagreements (9.96%)**; harvested in 16.1 minutes.

### 7.2 Step B Results (Seed 90,000,000, 200 Games 1-Ply) & OOD Gate Trip

| Arm / Model | Mean ± SE | Median | Survival | TRT | `empty` | `clean_H8` | `clean_H16` | `spire_H18` | OOD Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `c0` `S1` EMA (baseline) | **367,532 ± 6,006** | 383,200 | **77.5%** | 56.6% | 11.38 | 0.26 | 0.00 | 1.38 | **PASS** |
| `c0` `SD1` online / EMA | 363,558 / 356,944 | **390,600** / 375,600 | 67.5% / 70.0% | **58.7%** / 56.5% | 13.51 | **8.69** | 0.01 | **9.09** | **FAIL** |
| `c9` `S1` EMA (baseline) | 346,622 ± 6,364 | 362,400 | 68.0% | 53.4% | 10.83 | 10.54 | 0.01 | 1.33 | **PASS** |
| `c9` `SD1` online / EMA | **362,466** / **358,924** | **380,600** / **380,600** | **71.5%** / **71.5%** | **55.2%** / **55.1%** | 13.66 | 13.35 | 0.01 | **9.35** | **FAIL** |

Even with the tripped OOD gate, `c9` jumped **+15.8k online (+12.3k EMA)** and `c0`'s online median jumped **+7.4k (+2.1% TRT)**, while `c0` lost −10.0% survival. We halted before RL polish and ran read-only diagnostics on the saved harvests.

### 7.3 Root-Cause Diagnosis of `SD1` (Why It Tripped OOD & Barely Moved Disagreement Accuracy)

Inspecting the saved `harvest_data.npz` files identified **three interacting distillation defects** (none of which imply that 2-ply's true values are inherently incompatible with 1-ply — by Bellman's equation in NNB Tetris, optimal 1-ply and optimal 2-ply are mathematically identical):

1. **Temperature T = 0.08 was ~5× too soft to transfer 2-ply's move choices:**
   - Across the ~7,700 disagreement decisions per arm, median Q_2ply(best) − Q_2ply(2nd) was only **0.0144 Teq (`c0`) / 0.0172 Teq (`c9`)** (75th percentile 0.032–0.036, 90th percentile 0.059–0.066, only 3.6%–4.5% above 0.10 Teq).
   - At T = 0.08, exp(−0.015 / 0.08) = 0.83 — almost a 50/50 flat target! As a result, `disagree_top1` barely moved (32.9% → 33.9% on `c0`, 30.6% → 35.0% on `c9`). The student kept ~66% of its old 1-ply tactical errors while raising its value estimates.
2. **Severe OOD forgetting from a tiny, clean 300-game harvest (zero-return rate 0.8%–0.9%):**
   - `2ply_k5` survived 83%–85% of games, leaving **< 1% zero-return top-outs** and almost no dead spires or unreachable flat height-8 left-well boards in the 300-game dataset.
   - Across every visited height band H = 0..15, 2-ply MC returns sat **+1.0 to +1.75 Teq higher** than `S1` (`c0`: H 0–5 +1.48, H 8–9 +1.27, H 12–14 +1.02; `c9`: H 0–5 +1.75, H 8–9 +1.54, H 12–14 +0.99).
   - Training 1,500 steps of MC regression without high-stack/death anchors shifted shared weights and BatchNorm upward, dragging unseen dead stacks to absurd values (**`spire_H18`: 1.35 → 9.09–9.35**; **`c0 clean_H8`: 0.26 → 8.69**).
3. **Noisy single-trajectory (M = 1) MC returns vs. exact 7-head 2-ply Bellman values:**
   - Supervising the value head on single-game MC returns (std ±4–5 Teq, only 1 of 7 piece heads trained per board) over just 300 games adds huge variance compared to **2-ply's exact 7-head backed-up values** $V_{2\text{ply}}(b', p_1) = \max_{a_1} Q_1(b', p_1, a_1)$, which have zero MC rollout variance and supervise all 7 next-piece heads simultaneously on every afterstate.

### 7.4 Follow-Up Diagnostic: Frozen-`S1` Anchor + Sharp T = 0.02 KL (`diag_2ply_sharp_kl.py`, 6.0 minutes)

To test our initial hypothesis (2-ply MC optimism + soft T = 0.08) and check train vs. validation generalization on the saved 300-game harvests, we ran a 90/10 contiguous-split diagnostic anchoring the value distribution directly to frozen `S1` (anchor weight 0.5, KL weight 2.0, T = 0.02, 1,500 steps, learning rate 1e-4 → 1.5e-5):

| Arm | Step 0 Train / Val `dis_top1` | Step 500 Train / Val `dis_top1` | Step 1,500 Train / Val `dis_top1` | Val `all_top1` (Step 0 → 1,500) | OOD `empty` / `H8` / `spH18` (EMA) | 200-Game 1-Ply EMA (vs. `S1`) |
|---|---:|---:|---:|---:|---|---:|
| `c0` | 0.0% / 0.0% | 35.4% / 35.1% | **35.9% / 35.4%** | 88.5% → **87.5%** (−1.0%) | 11.53 / **6.40** / **5.10** (FAIL) | 364,008 (−3.5k; surv 75.0%) |
| `c9` | 0.0% / 0.0% | 34.9% / 32.7% | **38.2% / 31.8%** | 88.6% → **87.8%** (−0.8%) | 10.95 / 10.64 / **9.03** (FAIL) | 350,416 (+3.8k; surv 71.5%) |

**What this falsified and revealed (three major takeaways):**
1. **Overall 2-ply top-1 agreement actually *dropped* (88.5% → 87.5% on `c0`, 88.6% → 87.8% on `c9`):** Fixing ~35% of the 11.5% disagreed moves broke ~5.7% of previously correct agreements (net negative overall top-1 agreement!). That explains why 1-ply scores stayed flat/slightly down despite sharper T = 0.02.
2. **Train `dis_top1` hit a flat wall at 35%–38% from step 500 through step 1,500 (almost zero train-val gap on `c0`):** Two competing hypotheses remain for why even the *training* set stalled at 35%–38%:
   - **Anchor tug-of-war:** Anchoring to frozen `S1` directly pulls disagreed afterstates *back* toward `S1`'s wrong 1-ply values, fighting the KL loss to an exact stalemate by step 500.
   - **Model capacity / `ConvRowTransformer` representation limit:** Subtle 2-step S/Z/O/I piece-compatibility differences (0.014 Teq median gap) may exceed what an 854k `conv_row_m` backbone (or single-step Q-KL without explicit 7-head 2-ply value targets) can separate cleanly.
3. **`spire_H18` (5.10 / 9.03) and `c0 clean_H8` (6.40) STILL blew up even with `empty` pinned at 11.53 / 10.95:** This rules out global MC optimism as the sole cause — either **BatchNorm2d running-stats drift** on the clean 300-game 2-ply distribution or unanchored KL updates on boards absent from the 300-game set are scrambling unseen high stacks.

### 7.5 4-Arm Ablation on `c0` (`diag_2ply_ablation.py`, 6.7 minutes) & Core Bottleneck Discovery

Running the 4-arm ablation on `c0`'s cached 90/10 split ruled out every remaining "training-tweak" explanation and exposed the structural bottleneck:

| Arm | Config (All T = 0.02, Anchor = 0) | Train `dis_top1` | Val `dis_top1` (EMA) | Val `all_top1` (vs. 88.5% `S1`) | OOD `empty` / `H8` / `spH18` | 200-Game 1-Ply (Seed 90M) |
|---|---|---:|---:|---:|---|---:|
| 1 | `conv_row_m` warm, **frozen BN**, 50% dis | 34.9% | 34.6% | 86.8% (−1.7%) | 11.01 / 8.46 / **9.72** (FAIL) | 351,340 (66.0% surv) |
| 2 | `conv_row_m` warm, **unfrozen BN**, 50% dis | 33.9% | 34.9% | 87.3% (−1.2%) | 10.94 / 8.37 / **9.30** (FAIL) | 353,086 (66.0% surv) |
| 3 | `conv_row_m` warm, frozen BN, **natural mix** | 28.0% | 28.8% | 87.8% (−0.7%) | 11.47 / 7.82 / **6.98** (FAIL) | 355,406 (68.0% surv) |
| 4 | **`conv_row_l`** (2.19M) cold, natural mix + 0.5 Huber | 35.8% | 39.1% | 80.5% (−8.0%) | 10.54 / 10.80 / 9.30 (FAIL) | 195,738 (7.0% surv) |

**Root cause confirmed by direct Q-gap & gradient inspection:**
1. **Not BatchNorm drift, not anchor tug-of-war, not 5× disagreement oversampling:** Freezing BatchNorm produced identical OOD drift (`spH18 = 9.72` vs. `9.30` — pure KL updates without dead-board supervision drift unseen high stacks), removing the `S1` anchor still stalled at 34.9% train / 34.6% val, and natural sampling still reduced overall 2-ply top-1 agreement (`88.5% → 87.8%`).
2. **Signal-to-noise wall inside a single-board HL-Gauss value head:** Measuring `S1 c0` vs. `2ply_k5` across 200 disagreements showed:
   - Median `Q_2ply(best2) − Q_2ply(best1)` = **0.0163 Teq** (391 points out of 405,000 = **0.097% of the game value**; 90th percentile = 0.0599 Teq).
   - Meanwhile, the HL-Gauss value head spans 31.75 Teq (`0.20 Teq` bin width — **12× wider** than the median decision gap!) with an irreducible per-board value MAE of ~0.045 Teq (**~3× larger** than the median gap).
   - Why 2-ply gains +37k to +46k on the *exact same* network: expanding 7 next pieces × ~20 placements combines exact 1-step physics with ~√7 = 2.6× variance reduction over per-board evaluation jitter.
   - Forcing a `0–20 Teq` single-board value head to flip `0.016 Teq` gaps via `T = 0.02` KL produces **62–65× gradient spikes** (clipped at 1.0) and perturbs neighboring boards by ±0.03 Teq — breaking ~5–6% of previously correct close decisions for every ~35% of disagreements fixed.

### 7.6 Continuation Baseline: `S1b` 1-Ply RL Extension (`l19_100l_s1b_m_c0_c9`, 77.4 minutes)

Before redesigning architectures or distillation, we tested whether the existing `conv_row_m` 1-ply models were still climbing by continuing both `c0` and `c9` from `S1` (step 28,000) for another **20,000 optimizer steps per arm** (48,000 total steps, +18,568 games on `c0` / +19,373 games on `c9`, warm-restarted cosine learning rate 1.2e-4 → 1.5e-5, `max_tau = 0.30`, `min_tau = 0.02`, `late_temp_scale = 0.35`, `replay_capacity = 600,000`, `eval_games = 200`):

- **Dev progression (seed 90,000,000, 200 games 1-ply EMA):**
  - `c0`: 367,532 (`init`) → 351,788 (`opt4000`) → 362,424 (`opt8000`) → 368,128 (`opt12000`) → 373,952 (`opt16000`) → **376,584** (`opt20000`, +9,052, 76.5% survival, 57.3% TRT).
  - `c9`: 346,622 (`init`) → 346,802 (`opt4000`) → 345,044 (`opt8000`) → 356,670 (`opt12000`) → 354,654 (`opt16000`) → **363,744** (`opt20000`, +17,122, 72.0% survival, 55.5% TRT).
- **Zero-selection-bias held-out 500-game paired shootout (seed 91,000,000, `latest.pt` EMA, 1-ply):**

| Arm | `S1` (28k steps) Mean ± SE (Med / Surv / TRT) | `S1b` (48k steps) Mean ± SE (Med / Surv / TRT) | Held-Out Delta | OOD `empty` / `H8` / `H16` / `spH18` |
|---|---|---|---|---|
| **`c0`** | 362,029 ± 4,077 (383.2k / 72.0% / 56.5%) | **363,906 ± 4,450** (383.2k / 72.0% / **57.4%**) | +1,877 (+0.9% TRT) | 11.67 / 0.21 / 0.00 / **0.30** (PASS) |
| **`c9`** | 342,091 ± 4,177 (364.0k / 67.4% / 53.3%) | **350,024 ± 4,375** (**375.2k** / **69.4%** / **54.9%**) | **+7,933** (+11.2k med, +2.0% surv, +1.6% TRT) | 11.20 / 10.89 / 0.04 / 2.31 |

- **Paired `c0 − c9` at 500 games (1-ply):** shrank from +19,938 ± 5,444 (+3.66σ) to **+13,882 ± 5,730 (+2.42σ)**.
- **200-Game `2ply_k5` check on `S1b` (`deep_search_2ply_k5_200g.json`, seed 91,000,000, 22.3 minutes, `max_parents_chunk = 1024` at 12.3–12.7 ms/move):**
  - `S1b c0` `2ply_k5`: **398,754 ± 5,371** (median **416.8k**, max **560,000**, 83.5% survival, 60.9% TRT) vs. `S1 c0` **404,912 ± 4,808** (median 415.4k, 85.0% survival, 61.2% TRT) — statistically flat (−6.2k, ~1 SE).
  - `S1b c9` `2ply_k5`: **385,660 ± 5,628** (median **400.6k**, max 520,400, **81.5%** survival, **58.7%** TRT) vs. `S1 c9` **389,162 ± 4,794** (median 396.8k, 80.0% survival, 58.5% TRT) — statistically flat (−3.5k, ~0.6 SE).
  - Paired `c0 − c9` at `2ply_k5`: **+13,094 ± 6,968 (+1.88σ)** (narrowed from +15,750 / +2.66σ on `S1`).
- **2×2 Horizontal Mirror Counterfactual Control (`task-1275`, 500 games 1-ply, seed 91,000,000, 5.1 minutes):**
  - Mirroring columns `c ↔ 9 − c` and chiral piece heads (`L ↔ J`, `S ↔ Z`) proved that **`c0` and `c9` are NOT mirror-symmetric games at 10 Hz Level 19**:
    - `S1b c0` native (`c0`): **363,906** (72.0% surv) → mirrored to play `c9`: **201,976** (**17.8% surv**, −161.9k)
    - `S1b c9` native (`c9`): **350,024** (69.4% surv) → mirrored to play `c0`: **152,565** (**1.6% surv**, −197.5k)
  - **Physical cause (`nnue_20row.hpp` exact 10 Hz Level 19 reachability caps):** `L19_LEFT_CAP_10HZ = {5, 5, 8, 11, 14}` (cols 0–4) vs. `L19_RIGHT_CAP_10HZ = {14, 11, 8, 8}` (cols 6–9). Both outer left columns (`c0, c1`) cap at **height 5**, while both outer right columns (`c8, c9`) cap at **height 8** (+3 rows / +6 safe cells).
  - Putting the empty well on **`c0`** places the empty column on the height-5-capped left edge (`avg col heights: 0.9, 3.5, 4.1, ..., 7.1, 7.4`) and uses the height-8-capped right side as a tall drought buffer (`H ≥ 10` on 32.9% of moves). Putting the well on **`c9`** wastes a height-8 column on an empty well and forces the stack onto the height-5-capped left edge (`avg col heights: 6.3, 5.8, ..., 3.8, 1.0`; `H ≥ 10` on only 18.9% of moves). That 3-row edge asymmetry explains why `c0` holds a persistent ~2.8%–3.5% (+11k–14k) advantage on fixed Level 19 10 Hz NNB even after `S1b` training saturation and 2-ply/3-ply search.
- **Takeaway:** `conv_row_m` (854k parameters) under 1-ply Retrace(λ) has **reached its ceiling** around ~364–368k (1-ply) / ~399–405k (`2ply_k5`). Doubling training from 28k → 48k steps let `c9` catch up +7.9k on 500-game 1-ply, sharpened `c0`'s TRT (+0.9%) and OOD spire probe (`spH18: 1.38 → 0.30`), and produced a 560,000 single-game max, but delivered zero further lift in `2ply_k5` mean score. Breaking cleanly past ~405k requires structural upgrades rather than more 1-ply steps on `conv_row_m`: testing a **decoupled unit-scale Policy Head** (to cleanly absorb 2-ply's +35k–45k lift and enable policy-guided search) and/or **scaling backbone capacity to `conv_row_l` (~2.19M parameters)** to lower per-board value MAE.

### 7.7 Decoupled Policy-Head Diagnostic on `c0` (`diag_policy_head.py`, 6.7 minutes)

To test whether decoupling move selection from the 31.75-Teq HL-Gauss value head breaks past `S1`'s 88.5% overall 2-ply top-1 agreement wall, we ran three unit-scale (`T_student = 1.0`, `T_teacher = 0.02`, 1,500 steps, `b_dec = 24` = 0.51 epochs over 70.5k decisions) policy heads on the exact same contiguous 90/10 split of `c0`'s cached 300-game 2-ply harvest:

| Arm | Architecture (Trainable Params) | Avg Grad Norm | Val `dis_top1` | Val `all_top1` (vs. 88.5% `S1`) | 200-Game 1-Ply (`seed 90M` / `91M`) | Latency |
|---|---|---:|---:|---:|---|---:|
| `P1_FrozenBB_CrossCandRes` | Frozen `S1` backbone + Cross-Cand Residual (151k) | 0.09 | 17.1% | **88.6%** (+0.1%) | 361.7k / **367.6k** (**76.0%** surv) | 0.65 ms/move |
| `P2_Unfrozen_IndepPolicy` | Unfrozen `conv_row_m` + Indep MLP Policy (872k) | 6.27 | 38.2% | 86.5% (−2.0%) | 353.5k / 356.5k (69.0% surv) | 0.56 ms/move |
| `P3_Unfrozen_CrossCandPol` | Unfrozen `conv_row_m` + Cross-Cand Attn Policy (1.01M) | 8.13 | **40.1%** | 86.3% (−2.2%) | **370.5k** (med **393.6k**) / 359.2k (69.5% surv) | 0.49 ms/move |

**Key findings:**
1. Decoupling the policy head cleanly eliminated HL-Gauss's 65× gradient spikes (`avg_gn = 0.09–8.13`) and pushed `VAL dis_top1` up to **40.1%** (`P3`, Cross-Candidate Attention at 0.49 ms/move), while `P1`'s `q1` residual skip preserved zero OOD drift and lifted `91M` survival from 72.5% → **76.0%** (first arm to stay above 88.5% `VAL all_top1`).
2. However, **none of the three policy heads on the 3-plane `conv_row_m` backbone closed the +37k 1-ply → `2ply_k5` gap** on held-out `91M` (at 0.51 epochs from 300 games, `P2`/`P3` without a `q1` residual skip still trailed 88.5% overall agreement, and `P1`'s frozen 3-plane features only captured 17.1% of disagreements).
3. Combined with our board-level blunder inspection (Section 7.8 below), this points squarely at **two root bottlenecks**: (a) **3-plane vertical occlusion blindness** (sealing an 8-deep vertical trench at height 11–12 changes only 4 of 200 pixels in raw binary input, causing −17k to −41k blunders), and (b) **model capacity + data volume** (`conv_row_m` 854k + 300 games is too small to absorb 2-ply's precision without richer physics-exact vertical geometry planes and/or scaling to `conv_row_l`).

### 7.8 Blunder Audit: Where 1-Ply Actually Loses +35k–45k to `2ply_k5`

Inspecting 1,767 clean low-stack (`prev_holes = 0, H ≤ 6`) moves on `S1b c0` plus the largest 1-ply vs. `2ply_k5` regrets across 1,000 disagreements showed:
- **Clean low-stack play is already sharp:** Only 1.53%/move were unforced enclosed holes (0.85%/move were open side-tucks/overhangs), and `2ply_k5` agreed with **81.0%** of all unforced low-stack "holes" (choosing clean open tucks over vertical spires). Only **0.45%** of clean low-stack moves were genuine low-stack mistakes that 2-ply avoided.
- **The big losses (−17k to −41k per move) happen on messy `H = 11–13` boards:** 3 of the top 4 blunders were identical — 1-ply capping an open 8-to-10-deep vertical trench (`cols 8–9`, enclosed holes jumping 3 → 11–13) just to save 1–2 rows of height, plus plugging center spawn columns (`cols 5–6`) at `H = 11`.

### 7.9 Phase 4 Synthesis & Path Selected

Comparing the three candidate structural upgrades — (a) adding hand-crafted vertical board feature planes, (b) decoupling a policy head on top of 3-plane `conv_row_m`, and (c) giving the Transformer native vertical visibility without changing the raw 3-plane input — we chose **(c) first**:
- We explicitly rejected hand-engineered board features (such as `true_hole`, `open_overhang`, `burial_cell`, or `reach_margin`) because even "geometric" heuristics bake human strategic opinions into the representation (for example, conflating a benign 1-clear covered well with 7 scattered holes).
- Instead, we upgraded the architecture itself — adding **10 full-height column tokens** alongside the 20 row tokens inside `ConvRowTransformer` — so the network can read vertical trenches, roofs, column heights, and reachability ceilings directly from the exact raw 3 planes (`filled`, `coord_row`, `coord_col`) in a single attention hop.

---

## 8. Phase 5: Row + Column Dual-Token Transformer (`rc_m`)

### 8.1 Architecture & Code Review (`models.py`, `use_col_tokens=True`)

In standard `ConvRowTransformer` (`conv_row_m`), a 2D convolutional stem (`3 × 3` kernels, receptive field ~5×5) feeds 20 row tokens (each collapsing all 10 columns of one row) + 1 global token into a 4-layer Transformer. Because each token only represents a single horizontal slice, tracking an 8-to-12-row vertical trench or column overhang requires chaining information across multiple row tokens.

**Dual-token upgrade (`rc_m`):**
- Keeps the **exact raw 3 input planes** (`filled`, `coord_row`, `coord_col`) and 6 game-state scalars — zero engineered features.
- Adds `col_proj = Linear(stem_channels * 20, d_model)` (plus learned column positional embeddings) to produce **10 full-height column tokens** directly from the convolutional stem feature map.
- Concatenates `[global_token (1), row_tokens (20), col_tokens (10)]` = **31 tokens** into the shared Transformer encoder, allowing direct row↔column and column↔column self-attention in layer 1.
- **Parameter count:** 978,712 (+14.5% parameters, +47.2% MACs vs. `conv_row_m`'s 854,424).
- **Backward compatibility & verification:** `use_col_tokens` defaults to `False` so all existing `s`/`m` checkpoints load identically; wired `rc_m` across `train_pilot.py`, `run_multi_arm.py`, `bootstrap_warmstart.py`, and `test_multi_arm.py`. Passed full `test_multi_arm.py` + `test_deep_search.py` and independent read-only code review (**PASS**, 0 HIGH, 0 MEDIUM; added explicit `ValueError` guard in `export_conv_row_tx_srspn001` for `use_col_tokens=True`).

**Measured M4 Pro MPS throughput (`fp32`):**
- Inference: **40.4k boards/s** at full batch (`33.2k–34.4k boards/s` on 200-game greedy eval, ~32.5s per 200 games).
- Training (`bs = 512`, standard RL step): **47.7 ms/optimizer step** (~1.47× `conv_row_m`).
- Combined KL-bucketed warm-start (`bs = 1024..1152`): **240.5 ms/optimizer step** (non-linear 31-token attention memory-bandwidth jump above `bs = 512`).

### 8.2 Step 2: Cold Warm-Start on `c0` (`l19_100l_ws_rc_m_c0`, 21.5 minutes)

Rather than paying for a cold Phase-1 well scaffold, we cold-distilled `rc_m` on `c0` from our converged `S1b c0` teacher (2,560 rollout games → 558,743 MC transitions + 32,000 full-candidate Q-KL decisions, 4,000 optimizer steps):

| Metric | `conv_row_m` `warmstart_v2` (`c0` baseline) | **`rc_m` `l19_100l_ws_rc_m_c0`** | Delta |
|---|---:|---:|---:|
| Teacher greedy (1,280 games) | 30-line `conv_row_s` | `S1b c0` **373,924** (74.6% surv, 57.6% TRT) | — |
| Train MC loss / KL / Top-1 agree | — | `5.53 → 3.38` / `1.006 → 0.097` / **88.0%** | — |
| 200-game 1-ply **EMA** (seed 90M) | 288,700 | **334,294 ± 8,136** (med **364.4k**, max 499.6k) | **+45,594** |
| 200-game 1-ply Online (seed 90M) | — | 331,276 ± 8,115 (med 367.6k, max 503.2k) | — |
| Survival / TRT / `c0` well purity | — | **51.5%** / **54.5%** / **99.9%** (2,438 / 2,441) | — |
| Pre-RL OOD (`H6` / `3hH6` / `H8` / `H12` / `H14` / `H16` / `spH18`) | — | `12.92 / 10.91 / 11.62 / 8.52 / 5.62 / 1.47 / 10.12` | Monotonic height & hole ordering |

- **Takeaway:** `rc_m` absorbed the `c0` stacking basin cleanly from random weights in 4,000 steps, landing +45.6k ahead of where `conv_row_m` began RL (`334.3k` vs. `288.7k`) with 99.9% well purity and monotonic height/hole ordering (the elevated `spH18 = 10.12` reflects offline training with only 1.39% terminal zeros and is expected to ground immediately once on-policy RL begins).

### 8.3 Step 3: 40k 1-Ply RL on `rc_m c0` (`l19_100l_rc_m_c0` + `_s2`, 120.2 minutes)

Running 40,000 optimizer steps (`20k` + `20k` warm continuation, `scaffold = 0`, pure unshaped NES score, `replay_capacity = 600,000`) cleanly beat `conv_row_m` across both 1-ply and `2ply_k5` with spotless OOD:

| Checkpoint (`c0`, seed 91,000,000) | Total RL Steps | 500g 1-Ply Mean ± SE (Med / Surv / TRT) | 200g `2ply_k5` Mean ± SE (Med / Surv / TRT) | OOD `H12 / H16 / spH18` |
|---|---:|---|---|---|
| `S1 c0` (`conv_row_m`, 854k) | 28k | 362,029 ± 4,077 (383.2k / 72.0% / 56.5%) | 404,912 ± 4,808 (415.4k / 85.0% / 61.2%) | `0.00 / 0.00 / 1.38` |
| `S1b c0` (`conv_row_m`, 854k) | 48k | 363,906 ± 4,450 (383.2k / 72.0% / 57.4%) | 398,754 ± 5,371 (416.8k / 83.5% / 60.9%) | `0.00 / 0.00 / 0.30` (PASS) |
| `rc_m c0` 20k (`l19_100l_rc_m_c0`) | 20k | 362,870 ± 4,124 (382.2k / 71.4% / 56.4%) | — | `0.03 / 0.00 / 2.66` |
| **`rc_m c0` 40k (`l19_100l_rc_m_c0_s2`)** | **40k** | **369,122 ± 3,919** (384.2k / **73.4%** / 57.0%) | **410,486 ± 4,259** (**421.6k** / **87.5%** / **61.3%**) | `0.02 / 0.01 / 0.87` (**PASS**) |

- Both `best_ema.pt` (36k: 369,120) and `latest.pt` (40k: 369,122) matched within 2 points on 500-game 1-ply (+5.2k over `S1b`, +7.1k over `S1`), and `2ply_k5` jumped **+5.6k** above `S1 c0` (surpassing even `S1`'s `3ply_sel_k2` 406.8k!).

### 8.4 Overnight Value-First 2-Ply Self-Distillation & Expert Iteration Suite (5h 50m, 12/12 ETA Merits)

**Key mathematical insight (`harvest_2ply_7head.py` + `distill_2ply.py`):**
1. **Free Exact 7-Head 2-Ply Bellman Targets:** During normal `2ply_k5` gameplay, expanding the top-5 ply-1 moves across all 7 next pieces already computes the exact 1-step Bellman target `V_2ply(b', q)` for all 7 heads `q ∈ {0..6}` (with exact `0.0` on spawn-deaths and terminal boards) at zero extra MPS cost. Mixing **75% clean greedy games + 25% danger-zone exploratory games** (with short suboptimal bursts producing 73% top-outs and 16.2% `H ≥ 12` boards) completely eliminated Phase 4's OOD forgetting.
2. **Solving the Huge-Range / Tiny-Sibling-Gap Problem (`V2_diff`):** HL-Gauss spans 31.75 Teq (`0.20 Teq` bins), giving flat curvature for `0.016 Teq` sibling move gaps, while Phase 4's sharp `T = 0.02` softmax KL (`1/T = 50×`) caused 65× gradient spikes. Packing 102 top-5 sibling decisions into a single static `bs = 512` forward pass and pairing exact 7-head Bellman HL-Gauss with **Direct Sibling-Difference Huber Loss (`δ = 0.05` Teq)** on continuous expected values `ΔQ_pred = Q_pred(j) − Q_pred(j*)` cancels the shared ~15 Teq parent baseline with strictly bounded gradients and correlates sibling errors.
3. **Engineering & Review Gate:** Passed 3-reviewer audit (Logic/Math, Perf/Scale, CLI/Compliance — catching a critical local-vs-global candidate index bug in danger bursts/MC tracking, `V1_mc` step-count alignment, and per-step MPS syncs) plus a fresh independent post-fix audit (**PASS**, 0 HIGH, 0 unfixed MEDIUMs) and unit tests (`test_distill_2ply.py` + `test_multi_arm.py`). Zero-sync training accelerated `rc_m` 7-head steps to **43.3–44.8 ms/opt** and `rc_l` (2.12M) to **89.2–91.1 ms/opt** (`bs = 512`, zero MPS cliff).

**Full Controlled Head-to-Head Results (Held-Out `seed = 91,000,000`, 500g 1-Ply & 200g `2ply_k5`):**

| Arm / Model | Params | Training Recipe (Time) | Val `v7` / `sib` MAE | Val `top1` / `reg` | OOD `spH18` | **500g 1-Ply Mean ± SE (Med / Surv / TRT)** | **200g `2ply_k5` Mean ± SE (Surv / TRT / ms/mv)** |
|---|---:|---|---:|---:|---:|---|---|
| `rc_m 40k` (baseline) | 979k | 40k 1-ply RL (120m) | 0.1405 / 0.0546 | 89.95% / 0.00349 | 0.87 (PASS) | 369,122 ± 3,919 (384.2k / 73.4% / 57.0%) | 410,486 ± 4,259 (87.5% / 61.3% / 20.8) |
| `V1` (R1) | 979k | Pure 7-head Bellman (6.1m) | **0.1331** / 0.0518 | 90.02% / 0.00340 | 0.96 (PASS) | **377,601 ± 3,787** (+8.5k; 399.0k / 76.0% / 58.1%) | — |
| `V1_mc` (R1) | 979k | 75% Bell + 25% chosen MC (7.8m) | 0.3371 / 0.2874 | 82.02% / 0.01123 | 1.58 (PASS) | 320,074 ± 4,171 (−49.0k; 341.2k / 66.2% / 48.4%) | — |
| **`V2_diff` (R1, `w=2`)** | **979k** | 7-head + Sib-Diff `w=2` (6.3m) | 0.1353 / 0.0489 | 90.65% / **0.00307** | 0.99 (PASS) | **386,913 ± 3,247** (**+17.8k**; 399.0k / 75.0% / 58.8%) | 407,660 ± 5,080 (85.0% / 61.7% / 19.1) |
| **`V2_diff_w6` (R1, `w=6`)** | **979k** | 7-head + Sib-Diff `w=6` (7.3m) | 0.1364 / **0.0479** | **90.67%** / 0.00312 | **0.59** (PASS) | **386,430 ± 3,430** (**+17.3k**; **400.8k** / **78.4%** / **58.9%**) | **412,254 ± 4,455** (84.5% / **62.2%** / **19.1**) |
| `ei1_rl` (`best.pt`) | 979k | +20k 1-ply RL from `w6` (57.9m) | — | — | 0.65 (PASS) | 385,478 ± 3,666 (**400.8k** / 77.0% / **59.3%**) | 406,462 ± 4,857 (82.5% / 62.0% / 19.2) |
| `ei2_rc_m` (R2, `w=3`) | 979k | R2 450g harvest + `V2_diff` (5.2m) | **0.1257** / **0.0432** | **91.17%** / **0.00277** | **0.32** (PASS) | **386,899 ± 3,340** (400.2k / 77.2% / **58.9%**) | 403,532 ± 5,096 (85.5% / 61.2% / 20.9) |
| `rc_l` cold (R1) | 2.12M | Cold `V2_diff` 10 ep (22.5m) | 0.1424 / 0.0555 | 89.55% / 0.00411 | 1.97 (PASS) | 381,573 ± 3,585 (394.4k / 78.8% / 58.2%) | — |
| `rc_l` warm (R2) | 2.12M | R2 warm `V2_diff` 8 ep (15.3m) | 0.1269 / 0.0471 | 91.02% / 0.00291 | 1.43 (PASS) | **386,675 ± 3,430** (398.6k / **79.6%** / 58.8%, **541.2k max**) | 406,434 ± 4,549 (87.5% / 61.1% / **47.8**) |

*(R1 harvest `harvest_600g.npz`: 450 clean 407.7k / 84.4% surv + 150 danger 183.2k / 73.3% top-out = 733.7k boards, 46.9m. R2 harvest `harvest_450g.npz` from `V2_diff_w6`: 350 clean 409.0k / 83.1% surv + 100 danger 203.3k / 72.0% top-out = 563.9k boards, `disagree = 8.97%`, 38.0m. Wide `3ply_sel` check on `V2_diff_w6` — `k1_deep = 3, k2 = 2, gap = 0.12, min_h = 8`, 89.0% trigger, 276.4M unique ply-3 boards, 129.0m / 147.7 ms/mv — scored **410,268 ± 4,988** [420.2k med, **482.8k p90**, **540.8k max**, **86.0% surv**, **62.3% TRT**], paired **−1,986 ± 5,687 / −0.35σ** vs. `V2_diff_w6` `2ply_k5` 412,254 — confirming explicit 3-ply adds zero further mean gain once 2-ply lookahead is distilled into `V2_diff_w6`.)*

### 8.5 Phase 5 Scientific Takeaways & What Actually Limits ~412k Now

1. **1-ply self-distillation is SOLVED (`+24.9k` over `S1 c0`, `+17.8k` over `rc_m 40k` in 6 minutes!):** Exact 7-head 2-ply Bellman + 25% danger coverage + Direct Sibling-Difference Huber (`δ = 0.05`) lifted pure 1-ply from **362.0k (`S1`) → 369.1k (`rc_m 40k`) → 386.9k (`V2_diff` / `V2_diff_w6` / `ei2_rc_m`)** with **400.8k median**, **78.4%–79.6% survival**, **58.9% TRT**, and spotless OOD (`spH18 = 0.32–0.59`) — closing ~45% of the entire 1-ply → 2-ply gap at **0.5 ms/move**.
2. **Chosen-move MC + 1-step Bellman is a scale-clash trap (`V1_mc` = 320.1k):** Full-game 2-ply MC returns (~17.0 Teq) applied only to chosen boards clashed against 1-step Bellman backups (~15.4 Teq leaf scale) on non-chosen siblings, blowing up `sib_mae` 5.5× (`0.052 → 0.287`).
3. **`rc_m` (979k) decisively beats `rc_l` (2.12M) on performance-per-size:** `rc_l` matched `rc_m` on 1-ply (386.7k, record 79.6% surv & 541.2k max with zero RL!) and trailed slightly on `2ply_k5` (406.4k vs. 412.3k) while running **2.5× slower** (`47.8 vs. 19.1 ms/mv`). We are **not** hitting a 979k-param capacity wall — in fact, testing a **smaller, faster `rc_s`** (~450k params, 2× faster than `rc_m` → enabling real-time 3-ply!) via `V2_diff` distillation from `rc_m` is now an exciting live-play Pareto option!
4. **Why `2ply_k5` plateaued around ~410–412k across Round 1, RL polish, and Round 2:** All three 1-step `2ply_k5` backups (`rc_m 40k` 410.5k, `V2_diff_w6` **412.3k**, `ei2_rc_m` 403.5k) and 1-ply RL (`ei1_rl` 406.5k) share the same **~410k ceiling** because 1-step `2ply_k5` backups + 1-ply Retrace(λ) never provide an unbiased **multi-step (4–20 piece) long-horizon target** on all siblings equally (as seen in `V1_mc` vs. `V1`). In addition, `1 → 2` ply is the major tactical inflection point (+25k–37k), whereas `2 → 3` ply adds negligible mean gain once 2-ply lookahead is distilled (`V2_diff_w6` wide `3ply_sel` 410.3k vs. `2ply_k5` 412.3k, −0.35σ at 7.7× compute). Breaking cleanly from **412k → 430k–450k+** on Level 19 requires either:
   - **True deeper-horizon / rollout targets on all top-K siblings** (e.g., CRN short-horizon `2ply` playout labels or `3ply`/`4ply` teacher backups on high-height/dig states), **and/or**
   - **Online `2ply_k5` self-play RL with `V2_diff` auxiliary loss** (so long-horizon Retrace(λ) returns come from 412k `2ply_k5` games while `V2_diff` keeps sibling precision razor-sharp), **and/or**
   - **Distilling `rc_m V2_diff_w6` down into a fast `rc_s` (~450k)** for deeper live-play search (2× more plies per millisecond) + running `rc_m` on `c9`.

### 8.6 Top-Out Autopsy & Optimal Line-99 Sell-Out Analysis

Auditing the 350 clean `2ply_k5` games from `V2_diff_w6` (`harvest_450g.npz`, mean **408,998**) against the 450 clean `2ply_k5` games from `rc_m 40k` (`harvest_600g.npz`, mean **407,740**) revealed that raw 100-line survival (~83%–85%) severely understates the agent's true midgame survival:

| Survival Milestone | `V2_diff_w6` `2ply_k5` (350g) | `rc_m 40k` `2ply_k5` (450g) |
|---|---:|---:|
| Reach ≥ 50 lines | **98.86%** (346 / 350) | 98.67% (444 / 450) |
| Reach ≥ 80 lines | **97.14%** (340 / 350) | 95.78% (431 / 450) |
| **Reach ≥ 90 lines (`surv90`)** | **95.71%** (335 / 350) | **94.22%** (424 / 450) |
| Reach ≥ 96 lines | **93.71%** (328 / 350) | 92.22% (415 / 450) |
| **Reach ≥ 99 lines (`surv99`)** | **91.43%** (320 / 350) | **90.44%** (407 / 450) |
| Survive 100 lines (`surv100`) | **83.14%** (291 / 350) | 84.44% (380 / 450) |

Breakdown of all 350 `V2_diff_w6` games by final line count:

| Outcome Bucket (`V2_diff_w6`, N = 350) | Games (% of all) | % of Top-Outs | Mean Score | Med Max I-Drought (last 35 pc) | Med `H` @ T−10 | Med Holes @ T−10 |
|---|---:|---:|---:|---:|---:|---:|
| **Midgame deaths (`L < 90`)** | **15 (4.29%)** | 25.4% | 243,840 | 16.0 | 13.0 | 8.0 |
| — `L < 30` / `L 30–59` / `L 60–79` / `L 80–89` | 0 / 5 / 5 / 5 | 0% / 8.5% / 8.5% / 8.5% | — / 161.1k / 253.1k / 317.3k | — / 18.0 / 13.0 / 12.0 | — / 12.0 / 13.0 / 13.0 | — / 8.0 / 8.0 / 5.0 |
| **Late endgame deaths (`L 90–98`)** | **15 (4.29%)** | 25.4% | 372,853 | 18.0 | 13.0 | 3.0 |
| **Exact Line-99 deaths (`L == 99`)** | **29 (8.29%)** | **49.2%** | **400,648** | 17.0 | 13.0 | 4.0 |
| **Survivors (`L ≥ 100`)** | **291 (83.14%)** | — | 420,206 | 12.0 | 10.0 | 0.0 |

**Key findings from the autopsy:**
1. **Optimal finite-horizon line-99 sell-out accounts for 49.2% of all top-outs:** At line 99, burning a Single pays +800 points and ends the game, while holding out for a **99 → 103 overflow Tetris** pays **+24,000 points** (30:1 payout — mathematically worth risking top-out whenever I-piece survival probability exceeds ~3.3%). Among the 291 survivors, **59.8% (174 / 291)** finish at exact **line 103** (vs. 52.9% on `rc_m 40k`), with only 6.9% at line 100, 14.4% at line 101, and 18.9% at line 102. `V2_diff_w6` actually improved true survival (`surv90` +1.5%, `surv99` +1.0%) over `rc_m 40k` while selling out harder at line 99.
2. **True midgame failure rate (`L < 90`) is only 4.29% (0.0% before line 30):** Across all 59 top-outs, **76.3%** (45 / 59) spent ≥ 15 of their last 30 moves digging with holes (only 8.5% were sudden < 10-move collapses from a clean stack), **62.7%** (37 / 59) hit a ≥ 15-piece I-drought in the last 35 pieces (30.5% ≥ 20 pieces), and **30.5%** had `col 0` plugged (`h[0] ≥ 4`) by T−10.
3. **Evaluation rule going forward:** Never judge finite-horizon agents on raw cap survival (`surv100` / `surv230`) alone — always report **`surv90` and `surv99`** (or **`surv220` and `surv229`** on full 18→29 games) so optimal last-line sell-out is never mistaken for fragile midgame survival.

#### Authentic NES Progressive Level 19 → 29 (`20× → 30×`) Re-Scoring

Because Levels 19–28 share identical 2-frame gravity (`grav_regime = 0.5`), the fixed-Level-19 `V2_diff_w6` policy produces identical moves under progressive scoring. Re-scoring every clear move-by-move on those exact **350 unseen `V2_diff_w6` `2ply_k5` games** (`seed = 220001`) and **450 unseen `rc_m 40k` `2ply_k5` games** (`seed = 120001`) with authentic NES progression (`getLevelAfterLineClears20` + `nesRawScore`, `L = 130 → 230`, `20×` at L19 through `29×` at L28 and `30×` / 36,000 pts on the L29 crossing clear):

| Model (`2ply_k5`, unseen games) | N | Fixed L19 (`20×`) Mean ± SE | **Scaled L19→29 (`20×–30×`) Mean ± SE** | Scaled Median | Scaled p90 | Scaled Max | Survivors Only Mean (Med) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`V2_diff_w6` (Champion)** | 350 | 408,998 ± 3,255 | **509,832 ± 4,258** | **522,080** | **595,110** | **682,040** | 525,578 (531,840) |
| `rc_m 40k` (Baseline) | 450 | 407,740 ± 3,268 | **507,638 ± 4,256** | 527,590 | 598,056 | 656,060 | 527,165 (530,370) |

- **Ratio & late-level ramp (`V2_diff_w6`):** Scaled / fixed ratio is **1.2465×** (exact line-99 top-outs alone still average **497,639**). Because finite-horizon aggression aligns naturally with rising NES multipliers, TRT climbs from ~59–60% on L20–26 → **63.1% on L27 (`28×`, 56.3k)** → **71.0% on L28 (`29×`, 66.6k)** → **93.2% on L29 overflow clears (`30×`, 26.9k)** — even *before* training directly on progressive `20× → 30×` rewards.
- **Full-game implication:** **509.8k** sits ~+60k above the 450k Level 19→29 proxy assumed in [project_overview.md](../project_overview.md) (implying ~1,070k back-of-the-envelope alongside a 564k Level 18 agent, before progressive L19→29 training or an NN-only L18 model; true stitched 18→29 transition handoff remains to be measured).

### 8.7 Exact Model I/O Contract & Handoff Notes for Level 18 → 29

For the upcoming Level 18 → 29 planning thread, here is the exact I/O contract of the current champion (`rc_m`, 979k params) and how it extends to full 18-start games (lines 0 → 230):

- **Inputs (zero hand-crafted board features):**
  - 3 spatial planes `(3, 20, 10)`: `filled` (binary `0/1`, row 0 = top, col `c` = bit `1 << (9 - c)`), `coord_row` (`r / 19`), `coord_col` (`c / 9`).
  - 6 raw game scalars: `rem = clamp((max_lines - lines) / max_lines, 0, 1)`, `one_hot(lines % 4)` (4 dims — captures exact Tetris overflow phase), and `grav_regime` (`0.0` for Level 18 / 3f, `0.5` for Level 19–28 / 2f, `1.0` for Level 29+ / 1f).
- **Outputs & objective:**
  - `7 × 160` HL-Gauss logits spanning `[−5.0, +26.75]` Teq (`0.20 Teq` bin width) predicting exact undiscounted (**γ = 1.0**) remaining score `V(b', nextPiece)` in fixed-level Teq, combined via exact 7×7 NES Markov piece-transition probabilities.
- **Two clean architectural paths for adding Level 18 (`0 → 230` lines, progressive level multiplier):**
  1. **Path 1 — Two-Stage Progressive Stitch (lowest risk, fastest warm-start):**
     - *Stage A (Progressive Level 19 → 29, lines 130–230):* Same 100-line `rem` horizon as today, updating `selfplay_env.cpp` for authentic NES progressive scoring (`level = 19 + (lines - 130) // 10`, multipliers 20..29, 24k → 34.8k per Tetris) with one added `level_norm` scalar (and slightly wider HL-Gauss `v_max` for higher late-level multipliers). Directly warm-startable from `V2_diff_w6`.
     - *Stage B (Level 18, lines 0–130):* Dedicated 130-line Level 18 model whose terminal value at `lines ≥ 130` is the **exact frozen Level 19→29 model evaluation** `V_L19(b', nextPiece, L = 130)` (preserving exact transition board valuation, including clean-stack handoff and transition overflow Tetrises at `129 → 133`, while keeping `num_bins = 160` bin resolution tight on both regimes).
  2. **Path 2 — Unified Single-Network `0 → 230` Model:**
     - Single network trained across all 230 lines, adding `rem_to_130` alongside `rem_to_230` and `level_norm`, and expanding HL-Gauss support to ~`[−5, +60]` Teq (`num_bins = 256` to preserve ~0.25 Teq bin width). Shares representations across levels natively, at the cost of wider HL-Gauss value range and longer episodes from scratch.
- **Proven recipe to carry over verbatim:** `rc_m` dual row+column tokens (979k, `fp32` static-bucketed MPS), `V(b', nextPiece)` with Rao-Blackwellized Retrace(λ), temporary Phase-1 well scaffolding (if cold-starting a well basin) followed by unshaped Phase 2, and **Exact 7-Head 2-Ply Bellman + 25% Danger-Zone Harvest + Direct Sibling-Difference Huber Loss (`V2_diff`, `δ = 0.05`)** for +17k–25k 1-ply self-distillation without OOD drift.

---

## 9. Key Artifacts & Code Inventory

| Path | Role |
|---|---|
| `experimental/dig_arch_lab/models.py` | `ConvRowTransformer` backbone including `use_col_tokens=True` dual row+column token mode (`rc_m`, `rc_l`) and `SRSPN001` export guard. |
| `experimental/tabula_rasa_pilot/selfplay_env.cpp` | Lockstep C++ 10 Hz NNB NES Tetris engine, `V(b', nextPiece)`, `tr_expand_boards_all7`, exact `tr_dedup_boards`, `tr_env_reduce_2ply`. |
| `experimental/tabula_rasa_pilot/train_pilot.py` | `ConvRowTransformer` (`s`/`m`/`rc_m`/`rc_l`) + HL-Gauss + Rao-Blackwellized Retrace(λ) + static MPS batch bucketing. |
| `experimental/tabula_rasa_pilot/run_multi_arm.py` | Lockstep multi-arm RL runner (2-phase scaffold, `--init-ckpts`, `--max-wall-sec`, paired shootout). |
| `experimental/tabula_rasa_pilot/bootstrap_warmstart.py` | Complete-batch MC + Teacher Q-KL warm-starter & Level-19 OOD probes (`evaluate_ood_probes`). |
| `experimental/tabula_rasa_pilot/harvest_2ply_7head.py` | Exact 7-head 2-ply Bellman + unbiased clean MC + top-K sibling harvester with danger-zone bursts & atomic `.npz` persistence. |
| `experimental/tabula_rasa_pilot/distill_2ply.py` | Value-first 7-head 2-ply self-distillation trainer (`V1`, `V1_mc`, `V2_diff` Direct Sibling-Difference Huber, `rc_m`/`rc_l`) with zero-sync MPS loop, game-level 90/10 split, and OOD-gated checkpointing. |
| `experimental/tabula_rasa_pilot/test_distill_2ply.py` | Unit tests covering `rc_l`, exact 7-head parity vs. `deep_search.py`, danger bursts, MC conservation, tie-averaging, all distill modes, and `run_multi_arm.py` compatibility. |
| `experimental/tabula_rasa_pilot/deep_search.py` | General batched N-ply expectimax engine (`1ply`, `2ply_k5`, `2ply_full`, `3ply_sel_k2`, `4ply_sel`) with 60-second progress heartbeat. |
| `experimental/tabula_rasa_pilot/inspector_server.py` & `inspector_moves_lib.cpp` | PyTorch MPS live inspector server & C++ move-generation bridge for visualizing NN-only model valuations and move rankings in the StackRabbit inspector UI. |
| `experimental/tabula_rasa_pilot/runs/l19_100l_ei1_rc_m_v2diff_w6/best_ema.pt` | **Current overall champion (`rc_m`, 979k):** **412,254 ± 4,455** `2ply_k5` (422k med, 480k p90, 62.2% TRT, **95.7% `surv90`**, **91.4% `surv99`**, 19.1 ms/mv) & **386,430 ± 3,430** 1-ply (**400.8k med**, **78.4% surv**, **58.9% TRT**, `spH18 = 0.59`). |
| `experimental/tabula_rasa_pilot/runs/l19_100l_ei1_rc_m_v2diff/best_ema.pt` | Tied 1-ply champion (`rc_m`, 979k): **386,913 ± 3,247** 1-ply (399k med, 75.0% surv, 58.8% TRT, `spH18 = 0.99`). |
| `experimental/tabula_rasa_pilot/runs/l19_100l_ei2_rc_l_v2diff/best_ema.pt` | Largest tested model (`rc_l`, 2.12M, zero RL): **386,675 ± 3,430** 1-ply (**79.6% surv record**, **541.2k max**), 406,434 `2ply_k5` (47.8 ms/mv — 2.5× slower than `rc_m`). |
| `experimental/tabula_rasa_pilot/runs/l19_100l_rc_m_c0_s2/c0/latest.pt` | Pure 1-ply RL `rc_m` 40k baseline: **369,122 ± 3,919** 1-ply (73.4% surv, `spH18 = 0.87`) & **410,486 ± 4,259** `2ply_k5` (87.5% surv). |
| `experimental/tabula_rasa_pilot/runs/l19_100l_ei1_rc_m_c0/harvest_600g.npz` | Cached 600-game (450 clean + 150 danger) exact 7-head `2ply_k5` harvest (733.7k boards, 69.4 MB) ready for instant `rc_s` or ablation experiments. |
| `experimental/tabula_rasa_pilot/runs/l19_100l_ei2_rc_m_c0/harvest_450g.npz` | Cached Round-2 450-game (350 clean + 100 danger) exact 7-head `2ply_k5` harvest from `V2_diff_w6` (563.9k boards, 53.4 MB). |

---

## 10. Appendix: Exact Reproducible Commands (Champion Lineage)

Every run directory also saves its complete parsed arguments automatically (`config.json`, `suite_config.json`, `warmstart_summary.json`, `harvest_*.meta.json`, `distill_summary.json`). Below are the exact verified CLI commands reconstructing the full champion lineage from Phase 0 through Phase 5 `V2_diff_w6` and Round 2 (run from repo root with `.venv_dig/bin/python3`):

<details>
<summary>Click to expand exact CLI commands for Phases 0–5</summary>

```bash
# Phase 0 — Cold-start 30-min Level 18 130L pilots (vanilla & 50% seeded)
.venv_dig/bin/python3 experimental/tabula_rasa_pilot/train_pilot.py \
  --run-name vanilla_s_l18_30m --model-size s --max-lines 130 --num-bins 256 \
  --seed-frac 0.0 --duration-sec 1800 --eval-every-sec 180 --eval-games 128 --seed 1001

.venv_dig/bin/python3 experimental/tabula_rasa_pilot/train_pilot.py \
  --run-name seeded50_s_l18_30m --model-size s --max-lines 130 --num-bins 256 \
  --seed-frac 0.5 --duration-sec 1800 --eval-every-sec 180 --eval-games 128 --seed 1001

# Phase 1 — 4-arm Level 19 30L well comparison (c0, c6, c7, c9)
.venv_dig/bin/python3 experimental/tabula_rasa_pilot/run_multi_arm.py \
  --suite-name l19_30l_c0_c6_c7_c9 --arms c0:0,c6:6,c7:7,c9:9 --model-size s \
  --start-level 19 --fixed-level --max-lines 30 --max-pieces 600 --eval-max-pieces 400 \
  --num-bins 128 --scaffold-opt-steps 4000 --max-opt-steps 16000 --eval-every-opt 2000 \
  --eval-games 128 --final-eval-games 1000 --replay-capacity 200000 --replay-ratio 2.0 \
  --lr 3e-4 --lr-min 3e-5 --seed 1001 --eval-seed 90000000 --final-eval-seed 91000000

# Phase 2 Step 1 — Horizon warm-start v2 (30L conv_row_s -> 100L conv_row_m, next_piece)
.venv_dig/bin/python3 experimental/tabula_rasa_pilot/bootstrap_warmstart.py \
  --suite-name l19_100l_warmstart_v2_c0_c9 \
  --teacher-arms c0:0:experimental/tabula_rasa_pilot/runs/l19_30l_c0_c6_c7_c9/c0/latest.pt,c9:9:experimental/tabula_rasa_pilot/runs/l19_30l_c0_c6_c7_c9/c9/latest.pt \
  --target-model-size m --value-mode next_piece --start-level 19 --fixed-level \
  --max-lines 100 --num-bins 160 --rollout-games 2560 --train-steps 3500 \
  --distill-decisions 24000 --distill-batch-decisions 20 --distill-weight 1.5 \
  --distill-temp-teacher 0.08 --distill-temp-student 0.12 --lr 3e-4 --lr-min 3e-5 \
  --eval-games 128 --seed 2001 --eval-seed 90000000

# Phase 2 Step 2 — Stage 1 1-ply RL (28k opt/arm, conv_row_m c0 & c9)
.venv_dig/bin/python3 experimental/tabula_rasa_pilot/run_multi_arm.py \
  --suite-name l19_100l_s1_m_c0_c9 --arms c0:0,c9:9 --model-size m --value-mode next_piece \
  --init-ckpts c0:experimental/tabula_rasa_pilot/runs/l19_100l_warmstart_v2_c0_c9/c0/init_warmstart.pt,c9:experimental/tabula_rasa_pilot/runs/l19_100l_warmstart_v2_c0_c9/c9/init_warmstart.pt \
  --start-level 19 --fixed-level --max-lines 100 --num-bins 160 --scaffold-opt-steps 0 \
  --max-opt-steps 28000 --eval-every-opt 4000 --eval-games 128 --skip-final-shootout \
  --late-temp-scale 0.4 --replay-capacity 400000 --replay-ratio 3.0 \
  --lr 2.5e-4 --lr-min 2.5e-5 --max-infer-batch 6144 --seed 3001 --eval-seed 90000000

# Phase 4 Step C — S1b continuation (+20k opt/arm -> 48k total, conv_row_m c0 & c9)
.venv_dig/bin/python3 experimental/tabula_rasa_pilot/run_multi_arm.py \
  --suite-name l19_100l_s1b_m_c0_c9 --arms c0:0,c9:9 --model-size m --value-mode next_piece \
  --init-ckpts c0:experimental/tabula_rasa_pilot/runs/l19_100l_s1_m_c0_c9/c0/latest.pt,c9:experimental/tabula_rasa_pilot/runs/l19_100l_s1_m_c0_c9/c9/latest.pt \
  --start-level 19 --fixed-level --max-lines 100 --num-bins 160 --scaffold-opt-steps 0 \
  --max-opt-steps 20000 --eval-every-opt 4000 --eval-games 200 --final-eval-games 500 \
  --late-temp-scale 0.35 --min-tau 0.02 --max-tau 0.30 --replay-capacity 600000 \
  --replay-ratio 3.0 --lr 1.2e-4 --lr-min 1.5e-5 --max-infer-batch 6144 \
  --seed 5001 --eval-seed 90000000 --final-eval-seed 91000000

# Phase 5 Step 2 — Cold warm-start rc_m c0 from S1b c0
.venv_dig/bin/python3 experimental/tabula_rasa_pilot/bootstrap_warmstart.py \
  --suite-name l19_100l_ws_rc_m_c0 \
  --teacher-arms c0:0:experimental/tabula_rasa_pilot/runs/l19_100l_s1b_m_c0_c9/c0/latest.pt \
  --target-model-size rc_m --value-mode next_piece --start-level 19 --fixed-level \
  --max-lines 100 --num-bins 160 --rollout-games 2560 --train-steps 4000 \
  --mc-weight 1.0 --distill-decisions 32000 --distill-batch-decisions 20 \
  --distill-weight 2.0 --distill-temp-teacher 0.06 --distill-temp-student 0.06 \
  --lr 3e-4 --lr-min 3e-5 --eval-games 200 --seed 6001 --eval-seed 90000000

# Phase 5 Step 3 — 40k 1-ply RL on rc_m c0 (20k + 20k continuation)
.venv_dig/bin/python3 experimental/tabula_rasa_pilot/run_multi_arm.py \
  --suite-name l19_100l_rc_m_c0 --arms c0:0 --model-size rc_m --value-mode next_piece \
  --init-ckpts c0:experimental/tabula_rasa_pilot/runs/l19_100l_ws_rc_m_c0/c0/init_warmstart.pt \
  --start-level 19 --fixed-level --max-lines 100 --num-bins 160 --scaffold-opt-steps 0 \
  --max-opt-steps 20000 --eval-every-opt 4000 --eval-games 200 --final-eval-games 500 \
  --late-temp-scale 0.35 --min-tau 0.02 --max-tau 0.35 --replay-capacity 600000 \
  --replay-ratio 3.0 --lr 2e-4 --lr-min 2e-5 --max-infer-batch 6144 \
  --seed 7001 --eval-seed 90000000 --final-eval-seed 91000000

.venv_dig/bin/python3 experimental/tabula_rasa_pilot/run_multi_arm.py \
  --suite-name l19_100l_rc_m_c0_s2 --arms c0:0 --model-size rc_m --value-mode next_piece \
  --init-ckpts c0:experimental/tabula_rasa_pilot/runs/l19_100l_rc_m_c0/c0/latest.pt \
  --start-level 19 --fixed-level --max-lines 100 --num-bins 160 --scaffold-opt-steps 0 \
  --max-opt-steps 20000 --eval-every-opt 4000 --eval-games 200 --final-eval-games 500 \
  --late-temp-scale 0.35 --min-tau 0.02 --max-tau 0.30 --replay-capacity 600000 \
  --replay-ratio 3.0 --lr 1.2e-4 --lr-min 1.5e-5 --max-infer-batch 6144 \
  --seed 8001 --eval-seed 90000000 --final-eval-seed 91000000

# Phase 5 Step 4 — R1 600g exact 7-head 2-ply harvest + Champion V2_diff_w6 distillation
.venv_dig/bin/python3 experimental/tabula_rasa_pilot/harvest_2ply_7head.py \
  --teacher-ckpt experimental/tabula_rasa_pilot/runs/l19_100l_rc_m_c0_s2/c0/latest.pt \
  --teacher-model-size rc_m --weights-kind ema \
  --out-path experimental/tabula_rasa_pilot/runs/l19_100l_ei1_rc_m_c0/harvest_600g.npz \
  --clean-games 450 --danger-games 150 --batch-games 150 --k1 5 \
  --start-level 19 --fixed-level --max-lines 100 --num-bins 160 \
  --max-infer-batch 6144 --max-parents-chunk 1024 --seed 120001

.venv_dig/bin/python3 experimental/tabula_rasa_pilot/distill_2ply.py \
  --run-name l19_100l_ei1_rc_m_v2diff_w6 \
  --harvest-path experimental/tabula_rasa_pilot/runs/l19_100l_ei1_rc_m_c0/harvest_600g.npz \
  --model-size rc_m --init-ckpt experimental/tabula_rasa_pilot/runs/l19_100l_rc_m_c0_s2/c0/latest.pt \
  --epochs 6 --batch-size 512 --k-pad 5 --mc-weight 0.0 --diff-weight 6.0 --diff-delta 0.05 \
  --lr 1e-4 --lr-min 1e-5 --warmup-steps 200 --eval-games 500 --eval-seed 91000000 \
  --eval-best-only --seed 2029

# Phase 5 Step 7 — R2 450g harvest from V2_diff_w6 + R2 rc_m & rc_l distillation
.venv_dig/bin/python3 experimental/tabula_rasa_pilot/harvest_2ply_7head.py \
  --teacher-ckpt experimental/tabula_rasa_pilot/runs/l19_100l_ei1_rc_m_v2diff_w6/best_ema.pt \
  --teacher-model-size rc_m --weights-kind ema \
  --out-path experimental/tabula_rasa_pilot/runs/l19_100l_ei2_rc_m_c0/harvest_450g.npz \
  --clean-games 350 --danger-games 100 --batch-games 150 --k1 5 \
  --start-level 19 --fixed-level --max-lines 100 --num-bins 160 \
  --max-infer-batch 6144 --max-parents-chunk 1024 --seed 220001

.venv_dig/bin/python3 experimental/tabula_rasa_pilot/distill_2ply.py \
  --run-name l19_100l_ei2_rc_m_v2diff \
  --harvest-path experimental/tabula_rasa_pilot/runs/l19_100l_ei2_rc_m_c0/harvest_450g.npz \
  --model-size rc_m --init-ckpt experimental/tabula_rasa_pilot/runs/l19_100l_ei1_rc_m_v2diff_w6/best_ema.pt \
  --epochs 5 --batch-size 512 --k-pad 5 --mc-weight 0.0 --diff-weight 3.0 --diff-delta 0.05 \
  --lr 6e-5 --lr-min 8e-6 --warmup-steps 150 --eval-games 500 --eval-seed 91000000 \
  --eval-best-only --seed 3026
```

</details>
