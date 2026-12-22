# Plan: NNB Level 18 Dig Architecture Exploration (Accuracy-First)

Common repo-wide terminology is defined in [shared_glossary.md](../shared_glossary.md).

## 1. Motivation & Problem Statement

In [completed_2026-12-10_nnb_l18_grounded_loop_plan.md](completed_2026-12-10_nnb_l18_grounded_loop_plan.md), clean in-TB play at NNB Level 18 (10 Hz, NES RNG, γ = 0.975 PerLine, 5M boards) converged cleanly: expanding the tablebase from 5M to 15M boards raised TB hit rate from 85.5% to 91.5% but added only +1,461 score and +0.0% Goal rate at 50,000 games. Meanwhile, **2-ply search on `allOut` turns** using the exact same tablebase and `fv3` 192×64 NNUE (`tb_g975r5 + final975d`) jumped from **532,610 (93.16% Goal)** to **551,613 (97.2% Goal)** at virtually identical Tetris rate (~69–70%).

Because `fv3` already includes all 200 raw binary board cells (`[0..199]`) alongside 135 hand-engineered summary features (`[200..334]`), the input is not strictly information-lossy. Rather, the 2-layer flat ReLU MLP (`335 → 192 → 64 → 7`, ~77k parameters) lacks both **spatial weight sharing** and **depth** needed to extract multi-step dig geometry (local 2D piece fit, full-width cover-row clearability, vertical burial rays, and 10 Hz L18 column reachability) from 200 raw cells, forcing it back onto the lossy summary scalars.

**Goal (short term):** Find the highest-accuracy neural architecture, spatial input representation, and training objective for NNB Level 18 out-of-TB dig evaluation — prioritizing **accuracy first** while logging parameter count, MACs, and batched throughput so we map the full Pareto frontier before optimizing for `solve_20row` and live-play latency later.

## 2. Scientific Methodology & Evaluation Protocol

### Regime & Frozen Anchor
- **Regime:** Stationary NNB Level 18, 10 Hz, NES RNG, γ = 0.975 PerLine.
- **Anchor TB:** `experimental/das_tablebase/data/l18_nnb/dec10_18stat_nnb_l19bound_g955_5m_g975r5.nnb.tb.bin` (5M boards, E[V(0)] = 6.519).
- **Incumbent NNs:** `final975d` (`..._g975r5_mixedpolish.nn.bin`, 532,610 / 93.16% Goal @ 50k games) and `bigfracB` (`..._g975r5_bigfracB.nn.bin`, 535,986 / 93.73% Goal @ 50k games).
- **Training set (Phase 1):** Existing `teacherBig` (`..._g975r5_teacherBig.bin`, 48,000 `SRDIGT02` decisions / 1,040,516 moves; T1 30% / T2 30% / T3 40%).
- **Held-out validation set (Phase 0):** Fresh 8,000-decision `SRDIGT02` harvest (`..._g975r5_val8k.bin`) from `(tb_g975r5, final975d)` with `--exclude-keys-from=teacherBig.bin` and disjoint `--seed=85000000` (zero root-board or game overlap).

### Offline Metrics (Primary Screening)
Every candidate is scored on the identical `val8k` set, overall and per Crisis Tier (T1 = allOut/TB2, T2 = DoubleMiss/TB3, T3 = TripleMiss):
1. **Mean Q-regret (Teq):** `E[max_a Q_teacher(s, a) − Q_teacher(s, argmax_a Q_model(s, a))]` where `Q_model(s, a) = rew(lc) + γ^lc · V_model(b', curPiece)` (with exact TB lookup if an in-TB move exists, matching runtime).
2. **Blunder rates:** Fraction of decisions with `Q-regret > 0.25 Teq`, `> 0.50 Teq`, and `> 1.00 Teq`.
3. **Top-1 agreement:** Exact argmax match rate with `qBellman`.
4. **Calibration & Safety:** Continuation `valMAE` (`|V_model − contBellman|`), signed bias, and **Messy p95 positive overestimation** (95th percentile of `V_model − contBellman` on holed/tall moves).
5. **Compute footprint:** Parameter count, approximate MACs per board, and Apple M5 MPS batched throughput.

### Online Gameplay Metrics (Ground Truth — Phase 3)
Top architectures from offline screening must be validated in **real gameplay** via a batched C++ ↔ Python/MPS evaluation bridge:
- **Held-out 500-board Dig Suite** (`dec10_18stat_nnb_g975_5m_dig_suite_500.dig.bin`, seed 50,000,000).
- **Paired 2,000–5,000 full NNB L18 games** (seed 30,000,000, 130-line cap, 1-ply hybrid with `tb_g975r5` at margin 0.05), directly measuring closure of the 532.6k (93.2% Goal) → 551.6k (97.2% Goal) 1→2-ply gap.

---

## 3. Phases & Checklist

### Phase 0 — Environment, Disjoint Validation Set & Baselines
- [x] Set up isolated Python 3.12 + PyTorch (MPS) + NumPy venv (`.venv_dig`, gitignored).
- [x] Harvest board-disjoint 8,000-decision held-out validation set (`..._g975r5_val8k.bin`) with pre-flight hard-rule verification (6m17s, 173,745 moves, 47,917 root boards excluded).
- [x] Implement fast `SRDIGT02` binary loader, exact `fv3` feature extractor (verified bit-exact `0.00e+00` against C++ `TinyDasNet`), and multi-channel `20×10` spatial plane extractor in Python (`experimental/dig_arch_lab/`).
- [x] Evaluate C++ champions (`final975d`, `bigfracB`, `frac85`, `big256cont`, `mixedclean_r5`) directly on `val8k` to establish the incumbent bar.
- [x] Train OOB-only `fv3 192×64` MLP control in PyTorch on `teacherBig` (isolates in-TB loss dilution from architecture capacity).

### Phase 1 — Offline 6-Architecture Bake-Off (Fixed Data & Loss)
Train all 6 distinct families on `teacherBig` (identical optimizer, cosine LR, Huber value + Boltzmann listwise ranking loss, factored `V_base(b') + Δ_prev(b')` head where applicable):
- [x] **Control:** `fv3 192×64` MLP (OOB-only) — Q-regret 0.0197 (ties `bigfracB`, proving capacity/architecture bottleneck rather than in-TB dilution)
- [x] **NNUE++:** `fv3` + hole/surface-anchored local window + 4-layer Residual MLP (SiLU + LayerNorm) — Q-regret **0.0162** (−18% vs control, blunder > 0.5 cut 2.3× vs `bigfracB`)
- [x] **Conv-Stem + 20-Row Transformer:** 2-layer local 2D conv stem → 20 row tokens → multi-head self-attention across rows — Q-regret **0.0129** (−35% vs `bigfracB`, **0.05–0.06%** blunders > 0.5 Teq, 6×–7× reduction!)
- [x] **Tetris 2D ResNet:** Multi-channel `20×10` planes + CoordConv + Row/Column Squeeze-and-Excitation + anisotropic (`3×3` + `1×5` + `5×1`) blocks — Q-regret **0.0124** (new #1! −37% vs `bigfracB`, T2 **0.0118**, Top-1 **84.13%**)
- [x] **Conv-Axial Mixer:** Alternating 10-column row mix + 20-row column mix + depthwise `3×3` conv — Q-regret 0.0150 (beats `nnue_pp` 0.0162, trails `tetris_resnet` 0.0124 / `conv_row_tx` 0.0129 because depthwise 3×3 lacks joint cross-channel spatial mixing)
- [x] **ResNet + 20-Row Transformer Hybrid (`resnet_row_tx`):** Replaces `recurrent_axial` (whose `ConvAxialBlock` trailed dense 2D convs) by pairing 2 anisotropic `TetrisResBlock`s directly with the 4-layer 20-Row Transformer — **#1 across every metric:** Q-regret **0.0121** (−39% vs `bigfracB`), T3 **0.0161**, Top-1 **84.42%**, Blunder > 0.5 **0.04%** (0.03% @ ep 13), Cont MAE **0.1240**, Messy p95 **+0.2374**
- [x] Compare all 6 on `val8k` (Mean Q-regret, blunder rates, Top-1, contMAE, Messy p95, params, MACs/board).

### Phase 2 — Representation, Head & Loss Ablations (Completed on `conv_row_tx` / `train_crn12k`)
- [x] Input ablation: 12 base spatial planes vs. 16 spatial planes (`+ hole_burial_depth`, `well_cell`, `parity_checkerboard`, `tuck_corridor`) + 43-dim `fv3` global 21st token — **improved `val_crn1k` (`0.0361 → 0.0342`, best T1 `0.0178`) and lifted 1-ply TRT to 70.19%**, though extra global-token weights overfit 12k decisions after ep 5.
- [x] Head ablation: Scalar Huber vs. **HL-Gauss distributional value head (51 bins)** — virtually tied in gameplay (`551.4k / 96.85%` vs `552.4k / 97.20%`) with tighter `Messy p95` (`+0.465` vs `+0.662`) and slightly better MAE (`0.214` vs `0.228`).
- [x] Loss ablation: `T = 0.35 / rw = 1.5` vs. sharper `T = 0.15 / rw = 3.0` — **rejected** (`−4.4k`, Goal `−1.3pp`): sharper temperature overfits `M = 64` MC label jitter.
- [x] Scale-up check (`conv_row_tx_large`, 1.99M params, 3× capacity, cold on 12k CRN vs. 671k `conv_row_tx_crn_cold`) — **clear win**: T3 Q-regret `0.0564 → 0.0484` (−14%), 2,000g **546,643 / 96.50% Goal (+0.90pp, +5.6k Adjusted)** even cold on only 12k decisions.

### Phase 3 — Real Gameplay Verification (Batched C++ ↔ Python/MPS Bridge)
- [x] Build lightweight batched NNB hybrid evaluator (`experimental/dig_arch_lab/nnb_batched_bench.cpp` + `eval_server.py`, lockstep 256-game waves over stdin/stdout binary RPC).
- [x] Verify exact score parity on `final975d` vs. `benchmark_20row` (**531,585.0 / 93.20% Goal** — bit-exact to the last point in 27.4s).
- [x] Benchmark all 6 Phase 1 architectures + both C++ incumbents on the 500-board Dig Suite (NN-only) and 2,000 paired NNB L18 games (`tb_g975r5` + `final975d` mixed IN/OUT + candidate model on `allOut`, 1-ply, margin 0.05).

### Phase 4 — Deeper CRN-Playout Hard-Dig Dataset & 2-Ply Self-Bootstrapping
- [x] **Harder deep-horizon CRN-playout dataset (PPI-style, ordering-safe):** Built 10-thread C++ `crn_dig_harvester.cpp` (exact 64-stream NES ply-1 stratification + shared CRN streams up to `H = 40` pieces under `tb_g975r5 + bigfracB`, stopping with exact TB value on re-entry or 0 on topout). Harvested disjoint `val_crn1k_m128_h40.bin` (1,000 dec, `M = 128`) and `train_crn12k_m64_h40.bin` (12,000 dec / 260k moves, `M = 64`).
- [x] Compare models trained on 2/3-ply `teacherBig` vs. the deeper CRN-playout dataset in real paired NNB L18 gameplay and the 500-board Dig Suite — **`conv_row_tx_crn_warm` reached 552,447 (97.20% Goal, 70.02% TRT)** and **`resnet_row_tx_crn_warm` reached 551,875 (97.35% Goal, 989,950 Adjusted)** in pure 1-ply play, **surpassing `final975d`'s 2-ply ceiling (551,613 / 97.20% Goal)**!
- [ ] Next options: scale CRN dataset (12k → 48k+ with even stronger spatial walker), add clean-TB calibration mix for full-hybrid / `solve_20row` boundary use, test Phase 2 head/loss ablations (HL-Gauss, auxiliary survival), and measure **2-ply** gameplay of `conv_row_tx_crn_warm` to find the new upper bound beyond 552k.

---

## 4. Experiment Log & Results

### Phase 0 & Phase 1 (In Progress) — Disjoint `val8k` Bake-Off (8,000 decisions, 173,745 moves)

All trained models use `teacherBig` (48,000 OOB decisions / 1,040,516 moves), AdamW (`weight_decay = 1e-4`), cosine LR, `batch_decisions = 64`, `childValWeight = 3.0` (Huber δ = 0.25), `rankWeight = 1.5` (Boltzmann T = 0.35), seed 42. Best checkpoint selected by `val8k` Mean Q-regret.

| Model | Params | MACs/board | Best Ep | Mean Q-regret | T1 | T2 | T3 | Top-1 | Blunder >0.5 | Cont MAE | Messy p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cpp:mixedclean_r5` (519.6k) | 77,319 | 77,056 | — | 0.0332 | 0.0136 | 0.0343 | 0.0471 | 77.47% | 0.91% | 0.3767 | +0.1271 |
| `cpp:final975d` (532.6k) | 77,319 | 77,056 | — | 0.0205 | 0.0100 | 0.0255 | 0.0246 | 82.65% | 0.41% | 0.2494 | +0.1180 |
| `cpp:bigfracB` (536.0k) | 77,319 | 77,056 | — | 0.0197 | 0.0111 | 0.0228 | 0.0239 | 81.97% | 0.34% | 0.1974 | +0.2482 |
| `cpp:frac85` (535.7k) | 77,319 | 77,056 | — | 0.0217 | 0.0119 | 0.0240 | 0.0272 | 81.25% | 0.45% | 0.1729 | +0.2850 |
| `cpp:big256cont` (536.3k) | 102,919 | 102,592 | — | 0.0198 | 0.0102 | 0.0222 | 0.0251 | 81.62% | 0.40% | 0.1896 | +0.2517 |
| `fv3_mlp` (OOB-only control) | 77,319 | 77,056 | 20/25 | 0.0197 | 0.0138 | 0.0224 | 0.0221 | 81.05% | 0.21% | 0.1609 | +0.3268 |
| `nnue_pp` (4-blk ResMLP + win) | 721,544 | 717,120 | 17/25 | 0.0162 | 0.0100 | 0.0182 | 0.0194 | 82.40% | 0.15% | 0.1453 | +0.3143 |
| `conv_row_tx` (2D stem + 20-Row Tx) | 670,648 | 12,469,504 | 13/15 | 0.0129 | 0.0073 | 0.0129 | 0.0171 | 83.86% | **0.06%** | **0.1290** | +0.2504 |
| `tetris_resnet` (4-blk aniso + SE) | 489,448 | 14,434,304 | 10/12 | **0.0124** | **0.0068** | **0.0118** | **0.0170** | **84.13%** | **0.06%** | 0.1741 | +0.1570 |
| `conv_axial` (4-blk DW+row/col mix) | 454,288 | 10,241,024 | 12/12 | 0.0150 | 0.0082 | 0.0158 | 0.0195 | 82.76% | 0.10% | 0.1470 | +0.3089 |
| `resnet_row_tx` (2 ResBlks + 20-Row Tx) | 701,864 | 17,874,944 | 14/14 | **0.0121** | **0.0068** | 0.0119 | **0.0161** | **84.42%** | **0.04%** | **0.1240** | +0.2374 |

**Phase 1 Synthesis (6-Architecture Offline Bake-Off Complete):**
1. **In-TB loss dilution was NOT the binding constraint:** Training `fv3 192×64` on 100% OOB `teacherBig` flatlined at Q-regret 0.0197 — dead tied with C++ `bigfracB` (0.0197).
2. **Every spatial upgrade beats flat `fv3`, with a clear hierarchy:**
   - Flat `fv3 192×64` (77k): **0.0197**
   - `nnue_pp` (ResMLP + hole-anchored window, 722k): **0.0162** (−18%)
   - `conv_axial` (depthwise 3×3 + separate row/col mix, 454k): **0.0150** (−24%) — depthwise convs lack joint cross-channel 2D spatial correlation needed for piece-fit/overhang geometry
   - `conv_row_tx` (2D conv stem + 20-Row Transformer, 671k): **0.0129** (−35%)
   - `tetris_resnet` (4 anisotropic ResBlocks + Row/Col SE, 489k): **0.0124** (−37%)
   - **`resnet_row_tx` (2 anisotropic ResBlocks + 4-layer 20-Row Transformer, 702k): 0.0121 (−39%)** — combines both winning inductive biases to sweep Q-regret, T3 deep-dig regret (0.0161), Top-1 (84.42%), severe blunder rate (**0.04%**, down 8.5×–10× vs incumbents!), and Cont MAE (**0.1240**), with zero `fv3` summary features.

### Phase 3 — Real Gameplay Shootout (2,000 Paired NNB L18 Games + 500-Board Dig Suite)

Exact parity check (`final975d` full-hybrid via `build/nnb_batched_bench` + `eval_server.py` vs. `benchmark_20row`, 2,000 games, seed 30,000,000, margin 0.05): **531,585.0 ± 2,251.7 (Goal 93.20%, TRT 68.79%, Hit 85.57%)** — exact match to the last point in 27.4s.

Two-tier hybrid (`tb_g975r5` + `final975d` mixed IN/OUT + candidate model on `allOut`, 1-ply, margin 0.05, 2,000 paired games, seed 30,000,000) and standalone NN-only 500-board Dig Suite (4 trials/state, horizon 40, scorer `tb_g975r5`, threshold V ≥ 2.0):

| Model (1-ply) | 2,000g Score ± SE | Goal% | TRT | TB Hit | emp975 | Adjusted | Dig RecVal (NN-only) | Dig Rec% | Dig Surv% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cpp:final975d` (incumbent) | 531,585 ± 2,252 | 93.20% | 68.79% | 85.57% | 7.1285 | 950,985 | 4.9282 | 78.10% | 95.25% |
| `fv3_mlp` (OOB-only 77k) | 536,690 ± 2,040 | 94.60% | 68.81% | 85.59% | 7.1681 | 962,390 | 4.9033 | 79.40% | 95.45% |
| `cpp:bigfracB` (two-tier) | 538,196 ± 1,952 | 94.15% | 68.89% | 85.79% | 7.1921 | 961,871 | 5.0065 | 79.55% | 96.25% |
| `nnue_pp` (ResMLP + win) | 538,317 ± 2,019 | 94.85% | 69.01% | 85.98% | 7.1799 | 965,142 | 4.9484 | 78.95% | 96.35% |
| `conv_axial` (DW + axial) | 543,928 ± 1,843 | 95.30% | **69.47%** | 86.30% | 7.2300 | 972,778 | 5.0266 | 79.90% | 96.05% |
| **`conv_row_tx`** (2D + 20-Row Tx) | 544,021 ± 1,820 | **95.65%** | 69.44% | 86.39% | 7.2399 | **974,446** | 5.1343 | 81.45% | 96.45% |
| **`tetris_resnet`** (aniso + SE) | **544,467 ± 1,771** | 95.40% | 69.44% | **86.59%** | 7.2391 | 973,767 | **5.2053** | **82.80%** | 96.50% |
| **`resnet_row_tx`** (2 Res + Tx) | 544,261 ± 1,819 | 95.10% | 69.46% | 86.28% | **7.2489** | 972,211 | 5.1158 | 82.00% | **96.65%** |
| *Ref: `final975d` 2-ply (500g)* | *551,613 ± 3,105* | *97.20%* | *69.90%* | *86.70%* | — | *~989,000* | — | — | — |

**Phase 3 Key Takeaways:**
1. **Real 1-ply gameplay jumps +12,882 score (+2.45pp Goal, +23,461 Adjusted)** over `final975d` (**+6,271 score / +12,575 Adjusted** even over two-tier `bigfracB`), closing **~65% of the entire 1→2-ply gap** in pure 1-ply play using only the existing 48k `teacherBig` dataset.
2. **Spatial models saturate the shallow `final975d`-leaf teacher:** All four spatial architectures cluster tightly at 543.9k–544.5k in 2,000-game play even though `tetris_resnet` / `conv_row_tx` / `resnet_row_tx` pull far ahead on NN-only Dig Suite recovery (**82.80%** / 5.205 RecVal vs. `final975d`'s 78.10% / 4.928). Because `teacherBig` terminates its 2/3-ply Bellman backups at `final975d`'s weak leaves, the teacher itself is now the ceiling — motivating Phase 4's deeper CRN-playout teacher dataset.

### Phase 4 — Deep-Horizon CRN-Playout Dataset (`H = 40`, Exact 64-Stream NES Stratification)

**Dataset statistics (`crn_dig_harvester.cpp`, walker = `tb_g975r5 + bigfracB`, `outMargin = 0.05`):**
- `val_crn1k_m128_h40.bin`: 1,000 disjoint decisions from `val8k` (21,707 moves), `M = 128`, `H = 40` — avg 18.54 steps, 65.6% TB re-entry, 23.4% topout, 11.0% horizon cap (10.6m).
- `train_crn12k_m64_h40.bin`: 12,000 strided decisions from `teacherBig` (260,268 moves), `M = 64`, `H = 40` — avg 18.30 steps, 64.6% TB re-entry, 24.9% topout, 10.6% horizon cap (64.4m).
- Split-half noise floor (`M = 64` seed A vs B on 50 decisions): single-move SE = 0.110 Teq, Q-regret noise floor = 0.0310 Teq, blunder > 0.5 Teq = **0.00%**.

#### Offline Results on Disjoint `val_crn1k` (`M = 128, H = 40`)

| Model | `val_crn1k` Q-regret | T1 | T2 | T3 (Deep Dig) | Top-1 | Blunder >0.5 | Cont MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cpp:final975d` | 0.0596 | 0.0199 | 0.0501 | 0.0967 | 64.16% | 2.21% | 1.1047 |
| `cpp:bigfracB` | 0.0551 | 0.0214 | 0.0523 | 0.0828 | 65.56% | 1.61% | 0.9941 |
| `tetris_resnet` (Phase 1 shallow) | 0.0500 | 0.0214 | 0.0377 | 0.0809 | 66.37% | 1.51% | 1.0183 |
| `conv_row_tx` (Phase 1 shallow) | 0.0429 | 0.0218 | 0.0404 | 0.0607 | 66.77% | 1.00% | 0.9239 |
| `resnet_row_tx` (Phase 1 shallow) | 0.0394 | 0.0208 | 0.0352 | 0.0566 | 68.67% | 0.90% | 0.9167 |
| `conv_row_tx_crn_cold` (12k cold) | 0.0394 | 0.0216 | 0.0348 | 0.0564 | 68.07% | 0.70% | 0.2490 |
| `conv_row_tx_crn_warm` (P1 → 12k) | 0.0361 | 0.0219 | 0.0321 | 0.0498 | 68.98% | **0.40%** | 0.2280 |
| `tetris_resnet_crn_warm` (P1 → 12k) | 0.0318 | **0.0201** | **0.0244** | 0.0461 | 69.28% | 0.60% | **0.2221** |
| **`resnet_row_tx_crn_warm`** (P1 → 12k) | **0.0316** | 0.0202 | 0.0312 | **0.0405** | **69.98%** | 0.50% | 0.2606 *(0.206 @ ep12)* |

#### Real Gameplay Results (2,000 Paired NNB L18 Games, Two-Tier 1-Ply + 500-Board Dig Suite)

| Model (1-ply, seed 30,000,000) | 2,000g Score ± SE | Median | Goal% | TRT | emp975 | Adjusted | Dig Surv% (NN-only) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cpp:final975d` (baseline) | 531,585 ± 2,252 | 555,940 | 93.20% | 68.79% | 7.1285 | 950,985 | 95.25% |
| `conv_row_tx` (Phase 1 shallow) | 544,021 ± 1,820 | 558,980 | 95.65% | 69.44% | 7.2399 | 974,446 | 96.45% |
| `tetris_resnet` (Phase 1 shallow) | 544,467 ± 1,771 | 558,980 | 95.40% | 69.44% | 7.2391 | 973,767 | 96.50% |
| *Ref: `final975d` **2-ply allOut** (500g)* | *551,613 ± 3,105* | — | *97.20%* | *69.90%* | — | *~989,013* | — |
| `conv_row_tx_crn_cold` (12k cold) | 545,070 ± 1,789 | 559,740 | 95.60% | 69.39% | 7.2857 | 975,270 | 97.40% |
| `tetris_resnet_crn_warm` (P1 → 12k) | 549,663 ± 1,698 | 561,260 | 96.35% | 69.90% | 7.3223 | 983,238 | 97.85% |
| **`resnet_row_tx_crn_warm`** (P1 → 12k) | **551,875 ± 1,536** | 560,120 | **97.35%** | 69.82% | **7.3380** | **989,950** | **97.90%** |
| **`conv_row_tx_crn_warm`** (P1 → 12k) | **552,447 ± 1,619** | **562,780** | **97.20%** | **70.02%** | 7.3347 | **989,847** | 97.55% |

**Phase 4 Key Takeaways:**
1. **Pure 1-ply surpassed `final975d`'s 2-ply ceiling:** Warm-starting our 20-Row Transformer architectures from Phase 1 (`teacherBig` 48k) onto deep `H = 40` CRN labels (`train_crn12k`) added **+8,426 score and +1.55–2.25pp Goal** on top of Phase 1's already huge +12.9k jump — reaching **552,447 / 97.20% Goal (70.02% TRT)** for `conv_row_tx_crn_warm` and **551,875 / 97.35% Goal (989,950 Adjusted)** for `resnet_row_tx_crn_warm`, cutting topouts from 6.80% down to **2.65%** (2.6× reduction!).
2. **Global 20-Row Attention wins on deep 18-piece digs:** Once given deep `H = 40` CRN labels, both 20-Row Transformer models (`552.4k / 97.20%`, `551.9k / 97.35%`) clearly beat the pure 4-block ResNet (`549.7k / 96.35%`) — and `conv_row_tx` runs nearly **2× faster** (`43k boards/s` vs `24k` on M5 MPS, 12.5M MACs vs 17.9M).
3. **Warm-starting from 48k shallow → 12k deep CRN beats cold 12k CRN by +7.4k:** Phase 1's 48k boards build strong spatial filters, and 4–5 epochs of deep CRN fine-tuning lock in true 18-piece recovery values without losing board diversity.
4. **Why NN-only Dig Suite `Recovered` dropped while `Survived` hit 97.90%:** Because `train_crn12k` contains exclusively `allOut` boards (+0.85 Teq higher scale than `teacherBig`), the fine-tuned nets aren't calibrated on clean in-TB boards when TB is disabled. In hybrid play `tb_g975r5` handles clean boards immediately; for future standalone / `solve_20row` boundary use, mixing clean TB boards alongside deep CRN labels will preserve both clean calibration and 552k+ dig play.

### Phase 4b — Batched 2-Ply `allOut` Ceiling Check (500 Paired Games, Seed 30,000,000)

Exact 2-ply parity check (`build/nnb_batched_bench --allout-ply2-topk=256` on `final975d` vs. `benchmark_20row`): **551,613.3 ± 3,101.5 (Goal 97.20%, TRT 69.94%, Hit 86.74%)** — bit-exact to `benchmark_20row`'s 551,613 / 97.2%.

| Model (500 paired games, exact ALL 2-ply `allOut`, m = 0.05) | Score ± SE | Median | Goal% | TRT | TB Hit | emp975 | Adjusted |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cpp:final975d` (2-ply reference) | 551,613 ± 3,102 | 560,120 | 97.20% | 69.94% | 86.74% | 7.2856 | 989,013 |
| **`conv_row_tx_crn_warm`** (2-ply exact ALL) | **558,650 ± 3,117** | **574,180** | 97.00% | **71.12%** | 84.99% | **7.4075** | **995,150** |

**Takeaway:** Substantial headroom still exists above 552.4k: 2-ply `conv_row_tx_crn_warm` pushed mean score up **+7,037** over `final975d` 2-ply (+6,203 over its own 1-ply), lifted **median score +14,060 (560,120 → 574,180)**, lifted TRT to **71.12%**, and raised Adjusted to **995,150** (`emp975 = 7.4075`). Note also that because `conv_row_tx_crn_warm` sits ~+0.85 Teq above `tb_g975r5` on `allOut` boards, ply-2 mixed IN/OUT choices at margin 0.05 aggressively prefer Tetris setups over TB re-entry (Hit 84.99% vs 86.74%, Goal 97.00%) — re-solving the TB with a grounded spatial boundary (or widening ply-2 margin) should convert even more of that +0.122 `emp975` into Goal%.

### Phase 2 — Controlled 1-Variable-at-a-Time Ablations on `conv_row_tx` (`train_crn12k` + 2,000 Paired Games)

| Arm (all 1-ply two-tier, 2,000 paired games, seed 30,000,000) | Params | `val_crn1k` Qreg | T1 / T2 / T3 | `val_crn1k` MAE / p95 | 2,000g Score ± SE | Goal% | TRT | Adjusted |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| *Ref: `conv_row_tx_crn_warm` (Huber, T=0.35, 12pl)* | 671k | 0.0361 | .0219 / .0321 / .0498 | 0.228 / +0.662 | **552,447 ± 1,619** | **97.20%** | 70.02% | **989,847** |
| A. `conv_row_tx_hlgauss` (51 bins, warm) | 722k | 0.0370 | .0200 / .0309 / .0544 | **0.221 / +0.465** | 551,358 ± 1,642 | 96.85% | 69.98% | 987,183 |
| B. `conv_row_tx_sharpt` (T=0.15, rw=3.0, warm) | 671k | 0.0374 | .0211 / .0323 / .0534 | 0.325 / +1.036 | 548,090 ± 1,851 | 95.90% | 69.93% | 979,640 |
| C. `conv_row_tx_p16_glob` (16pl + 43g token, warm) | 698k | **0.0342** | **.0178** / .0302 / .0495 | 0.229 / +0.609 | 550,435 ± 1,786 | 96.25% | **70.19%** | 983,560 |
| *Ref: `conv_row_tx_crn_cold` (671k, cold 12k)* | 671k | 0.0394 | .0216 / .0348 / .0564 | 0.249 / +0.697 | 545,070 ± 1,789 | 95.60% | 69.39% | 975,270 |
| D. `conv_row_tx_large` (1.99M, cold 12k) | 1.99M | **0.0374** | .0231 / .0371 / **.0484** | 0.269 / +0.759 | **546,643 ± 1,691** | **96.50%** | 69.28% | **980,893** |

**Phase 2 Ablation Takeaways:**
1. **Keep `T = 0.35 / rw = 1.5`:** Sharper `T = 0.15` overfit `M = 64` MC label jitter (−4.4k, −1.3pp Goal).
2. **HL-Gauss is roughly tied in 1-ply play** (−1.1k / −0.35pp, within 0.5 SE) while tightening `Messy p95` (+0.662 → +0.465) — useful if we later train a solver boundary, not required for 1-ply `allOut`.
3. **16 spatial planes + global `fv3` token won offline `val_crn1k` (0.0342, best T1 0.0178) and highest 1-ply TRT (70.19%)**, but peaked at epoch 5 on 12k decisions — worth re-testing on 24k–48k CRN data.
4. **3× larger `conv_row_tx_large` (1.99M) clearly beat matched cold 671k** (−14% T3 deep-dig regret, +0.90pp Goal, +5.6k Adjusted) even on only 12k CRN decisions, confirming **data scale + model scale** are the primary remaining levers.

### Phase 4c — Doubling `bigfracB`-Walked CRN Data (`12k → 24k` Disjoint Decisions)

Harvested disjoint Shard 1 (`train_crn12k_p1_m64_h40.bin`, `phase = 1`, `seed = 95,000,000`, 12,000 dec / 261,784 moves + `.surv.bin` survival/TB-re-entry sidecar, 67.4m), merged with Shard 0 into `train_crn24k_m64_h40.bin` (24,000 dec / 522,052 moves), and warm-fine-tuned `conv_row_tx` (14 ep, 11.9m):

| Model (1-ply two-tier, 2,000 paired games, seed 30,000,000) | CRN Data | `val_crn1k` Qreg | Top-1 | `val_crn1k` MAE | 2,000g Score ± SE | Median | Goal% | TRT | emp975 | Adjusted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `conv_row_tx_crn_warm` | 12k | 0.0361 | 68.98% | 0.2280 | **552,447 ± 1,619** | 562,780 | **97.20%** | 70.02% | 7.3347 | **989,847** |
| `conv_row_tx_crn24k_warm` | 24k | **0.0325** | **70.58%** *(ep 9)* | **0.2035** *(ep 13)* | 552,314 ± 1,669 | 562,780 | 96.95% | **70.17%** | **7.3369** | 988,589 |

**Key Diagnostic Finding — The Third Ceiling Identified:**
Doubling `bigfracB`-walked CRN data from 12k → 24k cut offline `val_crn1k` Q-regret by another −10% (`0.0361 → 0.0325`, Top-1 past 70.5%, MAE `0.228 → 0.204`), yet 1-ply gameplay held **dead flat at 552.3k–552.4k** (`emp975` 7.335 vs 7.337, identical median 562,780). This cleanly proves `conv_row_tx` has now saturated the **`bigfracB` rollout walker** (`538k` / 79.5% Dig Rec) — fitting `bigfracB`'s rollouts even tighter cannot teach moves stronger than `bigfracB` itself can execute.

**Clear Path Beyond 552.4k → 560k+ (Executed Overnight in Phase 5):**
1. **Round-2 Bootstrapping (stronger teacher/walker):** Use `conv_row_tx_crn_warm` / unified spatial model to generate Round-2 exact 2-ply teacher labels.
2. **Unify clean + dig & prep TB re-solve:** Mix clean in-TB boards, danger rollouts, and probe-disjoint tall-slab OOD boards alongside deep dig labels, measure standalone zero-TB play, and run a 1% unique-exit probe on `tb_g975r5`.
3. **Speed / C++ deployment:** Once the accuracy ceiling settles, map the size-vs-accuracy Pareto curve for `conv_row_tx` for live play and `solve_20row`.

---

### Phase 5 — Overnight Option A: Unified Full-Board Calibration, Round-2 Exact 2-Ply Self-Distillation, & Scale Ceiling (2026-12-18)

**Pre-launch 3-Reviewer Audit Sign-Off:** Before launching compute, 3 independent read-only subagents (**Logic & Compliance**, **Perf/Scale & DAG**, **Code Quality**) audited all new/modified files (`extract_clean_ood_srdigt02.cpp`, `nnb_r2_2ply_harvester.cpp`, `audit_spatial_net.py`, `data.py`, `models.py`, `train_eval.py`, `eval_server.py`) and caught & fixed 7 HIGH/MEDIUM issues:
- Fixed right-well column-bit orientation (`1 << (9 - col)` → `0x3FE` matching `board_key.hpp` and `nnue_20row.hpp::printOodProbes`) plus exact C++ `3hole_H12` and `spire_H18` (`0x070`) probes and `afterRows` probe exclusion.
- Enforced strict 20-row board-only disjointness (`RowsOnlyKey`, matching `OutOfTbBoardKeySet`) across all train/val sets and `--exclude-keys-from`.
- Padded `HlGaussNnbHead` (`conv_row_tx_hlgauss_v2`) to `[-0.5, 9.5]` across 60 bins, eliminating the +0.115 Teq truncation floor at 0.0.
- Fused `BoardFeatureExtractor.extract_planes16_and_glob` to share a single `_base_masks` pass (+41% inference throughput on `conv_row_tx_p16_glob`: 27.9k → 39.5k boards/s on M5 MPS).
- Added `SIGPIPE` ignore, `proc.stdout.close()`, `deadSpawn` play-step penalty (`SPAWN_DEATH_RAW_PENALTY`), stationary `SRDIGT02` schema validity (`lines = 0`, `hasRolloutQ = 0`, `crisisTier` in 1..3), allowlisted partial warm-init expansion, and explicit `--batch-decisions=64` for 2.04M models.

#### Stage 1 — Unified Full-Board Calibration (`train_clean_ood.bin` + `train_crn24k` = 38k dec / 832k moves)

Extracted strictly board-disjoint clean/danger/OOD calibration datasets anchored on `tb_g975r5` + `bigfracB` (`build/extract_clean_ood_srdigt02`, M = 16 ply-1 stratified, H = 36, 5.2% horizon caps):
- `train_clean_ood.bin`: 14,000 decisions / 309,607 moves (10,000 height-stratified clean across H = 0..3, 4..6, 7..9, 10+; 2,500 high-ε danger; 1,500 probe-disjoint synthetic tall slabs H = 12..18; meanCont 4.4131, maxCont 7.0164).
- `val_clean_ood.bin`: 2,500 strictly board-disjoint decisions / 58,615 moves (meanCont 4.6534, maxCont 6.8743).

| Model (Stage 1 Unified, 38k dec / 832k moves) | `val_crn1k` Qreg / Top-1 / b>0.5 | `val_crn1k` MAE / bias / p95 | `val_clean` inTB MAE / term MAE | OOD Clean (`empty` / H12 / H14 / H16 / H18) & `spire_H18` | OOD Gate | 2,000g Full-Hybrid (m = 0.05) | 500g **Standalone NN-Only (0% TB)** | Dig Suite (Hyb / NN-Only) |
|---|---|---|---|---|---|---:|---:|---|
| `cpp:bigfracB` (ref) | 0.0551 / 65.56% / 1.61% | 0.994 / −0.899 / +0.207 | 0.0463 / 0.0838 | 6.52 / 4.74 / 1.91 / 1.61 / −0.01 & 0.70 | FAIL | 538,196 (two-tier) | — | 5.01 / — |
| `conv_row_tx_crn24k_warm` (ref) | 0.0325 / 69.78% / 0.60% | 0.218 / +0.035 / +0.556 | 0.1132 / 0.0196 | 6.48 / 4.85 / 0.35 / −0.14 / −0.21 & 0.28 | PASS | 552,314 (two-tier) | — | — |
| **`conv_row_tx_unified`** (671k, warm from `crn24k`) | **0.0303 / 71.29% / 0.40%** | **0.201 / +0.009 / +0.513** | **0.0731 / 0.0086** | 6.45 / 4.75 / 0.11 / −0.02 / −0.03 & 0.15 | **PASS** | **549,863 ± 1,823** (96.35% Goal) | **542,366 ± 3,630** (96.20% Goal, Adj 975,266) | **5.133 (80.3%)** / 4.814 (76.1%) |
| `conv_row_tx_hlgauss_v2_unified` (732k, 60-bin cold) | 0.0345 / 69.98% / 0.50% | 0.227 / +0.075 / +0.698 | 0.0762 / **0.0035** | 6.51 / 5.31 / 0.01 / −0.01 / −0.12 & 0.03 | **PASS** | 547,000 ± 1,876 (95.80% Goal) | 539,116 ± 3,186 (**97.40% Goal**, Adj 977,416) | 4.989 (78.3%) / 4.816 (76.0%) |

**Stage 1 Breakthrough:** First pure standalone spatial neural networks (zero tablebase!) beat the 5M-TB + `bigfracB` hybrid (538,196 / 94.15% Goal) by +4.2k score and +2.0 to +3.25pp Goal. `conv_row_tx_unified` set all-time offline records across every `val_crn1k` and calibration metric (`Qreg = 0.0303`, `bias = +0.0093`, `OOD_PASS = 1`) and was selected as the Stage 2 leaf evaluator.

#### Stage 2 — Round-2 Exact 2-Ply Spatial Teacher Harvest (`conv_row_tx_unified` Leaves)

A 200-decision `ply2OutMargin` sweep on `val_crn1k` (`build/nnb_r2_2ply_harvester --relabel-in`) confirmed **`ply2OutMargin = 0.05`** as the unbiased optimum (`m = 0.00`: bias +0.0742, MAE 0.1542; **`m = 0.05`**: bias +0.0266, lowest MAE 0.1539, maxCont 6.617 vs `val_crn1k` 6.636; `m = 0.10`: bias −0.0205, MAE 0.1673).

Harvested 144M exact 2-ply boards at 38.9k boards/s on M5 MPS (62.8m total):
- `train_r2_rel8k.bin`: 8,000 hard crisis decisions relabeled from `train_crn24k` (173,473 moves; T1 3,603 / T2 1,204 / T3 3,193; meanCont 4.2491, maxCont 6.6932).
- `train_r2_live22k.bin`: 22,000 strictly board-disjoint live on-policy crisis decisions (501,716 moves; T1 9,892 / T2 5,644 / T3 6,464, zero dropped T1; meanCont 4.7076, maxCont 6.6585).
- Merged into `train_r2_2ply_30k.bin` (30,000 decisions / 675,189 moves; 45.0% T1, 22.8% T2, 32.2% T3).
- `val_r2_2ply_2k.bin`: 2,000 strictly board-disjoint live validation decisions (46,413 moves; 70,441 prior train/val boards excluded; meanCont 4.7199, maxCont 6.5940).

#### Stage 3 — Four Round-2 Spatial Champions Shootout (2,000 Paired Games + Standalone NN-Only)

| Model (Round-2 Champions, seed 30,000,000) | Params / Data | `val_r2_2k` Qreg / Top-1 / b>0.5 | `val_clean` inTB / term MAE | OOD | 2,000g Two-Tier 1-Ply (m = 0.05) | 2,000g Full-Hybrid 1-Ply (m = 0.05) | 500g **Standalone NN-Only (0% TB)** | Dig Suite (Hyb / NN-Only) |
|---|---|---|---|---|---:|---:|---:|---|
| *Ref: `conv_row_tx_crn_warm`* | 671k / R1 12k | — | — | PASS | 552,447 ± 1,619 (97.20%, Adj 989,847) | — | — | — |
| 3A. `conv_row_tx_r2_dig` (warm `crn24k`) | 671k / R2 30k | 0.0033 / 89.70% / **0.00%** | 0.0841 / 0.0339 | PASS | 552,595 ± 1,634 (**97.40%**, Adj 990,895) | — | — | — |
| 3B. **`conv_row_tx_p16_glob_r2_dig`** (cold) | 698k / R2 30k | 0.0063 / 86.75% / 0.05% | 0.0943 / 0.0196 | PASS | **554,264 ± 1,566** (97.30%, **Adj 992,114**) | — | — | — |
| 3C. `conv_row_tx_r2_unified` (warm `unified`) | 671k / R2 30k + Cln 14k | **0.0031 / 89.80% / 0.00%** | 0.0748 / 0.0149 | PASS | 552,026 ± 1,723 (96.45%, Adj 986,051) | 553,052 ± 1,773 (70.55% TRT) | 544,586 ± 3,370 (96.40%, Adj 978,386) | 5.187 (81.4%, **98.05% Surv**) / 4.916 (77.1%) |
| 3D. **`conv_row_tx_large_p16_r2_unified`** (cold, b=64) | 2.04M / R2 30k + Cln 14k | 0.0048 / 87.30% / **0.00%** | **0.0717 / 0.0065** | PASS | 551,989 ± 1,706 (96.95%, Adj 988,264) | **553,059 ± 1,789** (**70.58% TRT**) | **550,523 ± 2,774 (97.20%, Adj 987,923)** | **5.212 (81.7%)** / **5.006 (79.0%)** |

#### Stage 4 — 5,000-Game Paired 1-Ply Confirmation, Round-2 Exact 2-Ply Ceiling, & 5M TB Exit Probe

| Arm (seed 30,000,000, two-tier m = 0.05) | Games | Search | Score ± SE | Median | Goal% | TRT | TB Hit | emp975 | Adjusted |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `conv_row_tx_crn_warm` (Round-1 champion) | 5,000 | 1-ply | 550,750 ± 1,036 | 561,640 | 97.14% | 69.79% | 84.00% | 7.3243 | 987,880 |
| **`conv_row_tx_r2_dig`** (Round-2 671k) | 5,000 | 1-ply | **552,463 ± 1,018** | **562,020** | **97.36%** | 70.02% | 84.22% | 7.3368 | **990,583** |
| **`conv_row_tx_p16_glob_r2_dig`** (Round-2 698k) | 5,000 | 1-ply | 552,268 ± 1,043 | **562,020** | 97.16% | **70.05%** | 83.98% | **7.3386** | 989,488 |
| *Ref: `cpp:final975d` (old 2-ply ceiling)* | *500* | *2-ply ALL* | *551,613 ± 3,102* | *560,120* | *97.20%* | *69.94%* | *86.74%* | *7.2856* | *989,013* |
| *Ref: `conv_row_tx_crn_warm` (Round-1 2-ply)* | *500* | *2-ply ALL* | *558,650 ± 3,117* | *574,180* | *97.00%* | *71.12%* | *84.99%* | *7.4075* | *995,150* |
| **`conv_row_tx_p16_glob_r2_dig` (Round-2 2-ply)** | **500** | **2-ply ALL** | **565,701 ± 2,514** | **574,560** | **98.40%** | **71.48%** | **85.39%** | **7.4600** | **1,008,501** |

- **1% Unique Exit Probe on 5M `tb_g975r5` (`build/probe_tb_exits`, 50,000 strided boards in 2.68s):** 412,411 raw in-TB moves, 7,393,454 raw `fitsKey` out-of-TB exits, 295,000 `!fitsKey` exits; **7,374,478 unique `fitsKey` out-of-TB boards (147.49/board → 737.4M linear upper bound on 5M TB)**. Even after ~3× global deduplication across all 5M boards (~200–300M unique boards), scoring all 5M exits once via MPS takes ~1.5–2h with a 40k/s net, or ~20–30m after distilling a compact ~3M-MAC spatial student.

**Phase 5 Key Takeaways:**
1. **558k was NOT the ceiling — the AlphaZero self-distillation flywheel is still climbing steeply:** Exact 2-ply jumped another **+7,051 points and +1.40pp Goal** from Round-1 (558,650 / 97.00% Goal / 995,150 Adj) to Round-2 (**565,701 / 98.40% Goal / 71.48% TRT / 1,008,501 Adj** — smashing 1,000,000 Adjusted and cutting topouts nearly in half from 3.00% → 1.60%!) on the *exact same* depressed 5M `tb_g975r5`.
2. **Confirmed 1-ply gain on 5,000 paired games:** Round-2 1-ply (`conv_row_tx_r2_dig` **552,463 ± 1,018**, 97.36% Goal, 990,583 Adj) beat Round-1 (`550,750 ± 1,036`, 97.14% Goal, 987,880 Adj) by **+1,713 score / +2,703 Adjusted**, with 0.00% severe blunders on 2,000 held-out Round-2 crisis decisions.
3. **Standalone zero-TB neural network matches the old 5M-TB + 2-ply ceiling:** Scaling to 2.04M params (`conv_row_tx_large_p16_r2_unified`) added +5,937 pts over 671k in standalone play, hitting **550,523 ± 2,774 / 97.20% Goal / 987,923 Adj with ZERO tablebase** — matching the pre-project 5M-TB + 2-ply `final975d` ceiling (551.6k / 97.20% Goal / 989.0k Adj) in pure 1-ply inference, plus all-time record Dig Suite (**5.212 / 81.70% hybrid**, **5.006 / 78.95% NN-only**) and clean `OOD_PASS = 1` (`inTB MAE = 0.0717`, `term MAE = 0.0065`).

**Next Steps (Phase 6 — Executed 2026-12-18):**
1. **Round-3 Exact 2-Ply Self-Distillation** (completed below).
2. **Re-solve 5M `tb_g975r5`** with a grounded spatial boundary (closing the ~0.94 Teq TB depression and testing γ re-bracketing at 98.6% Goal).
3. **Speed / C++ deployment:** Map the size-vs-accuracy Pareto curve (`d = 64–96`, 2–3 layers, ~2–4M MACs) and build a zero-dependency C++ Accelerate/NEON inference engine for live play and fast `solve_20row`.

---

### Phase 6 — Round-3 Exact 2-Ply Self-Distillation & 2-Ply Convergence on `tb_g975r5` (2026-12-18)

**Pre-launch 3-Reviewer Audit Sign-Off:** Three independent read-only reviewers (**Logic & Compliance**, **Perf/Scale & DAG**, **Script & CLI**) audited the Round-3 plan and caught 3 high-value improvements before launching:
- Switched the Round-3 leaf teacher from `conv_row_tx_p16_glob_r2_dig` to **`conv_row_tx_r2_unified`** (half the positive tail `p95 = +0.183` vs +0.284, lower bias, anchored full-hybrid `inTB MAE = 0.0748`, `spire_H18 = 0.169`, and 18% faster at 37.9k–39.1k boards/s).
- Kept `ply2OutMargin = 0.05` (matching runtime and avoiding near-death survival clamping at `m >= 0.15`), added `--relabel-offset=8000` so Round-3 relabels fresh hard crisis roots (`8000..15999` of `train_crn24k`), and excluded `teacherBig` (118,281 total excluded boards) from `val_r3_2ply_2k.bin`.
- Mixed **`train_danger_ood_4k.bin`** (2,500 danger + 1,500 synthetic tall-slab OOD sliced from `train_clean_ood.bin`, zero clean-board dilution) alongside `train_r3_2ply_30k.bin` (34,000 dec / 756,618 moves) and lowered `conv_row_tx_large_p16_r3_dig` to 10 ep @ `lr = 2.5e-4, batch = 64`.

**Harvest Summary (`task-653`, 63.4m vs 63.0m est, +0.6%):**
- `train_r3_rel8k.bin` (8,000 fresh `train_crn24k` relabels, offset 8000; 173,551 moves; T1 3,314 / T2 1,272 / T3 3,414; maxCont 6.7478) + `train_r3_live22k.bin` (22,000 live on-policy, seed 91,000,000; 505,892 moves; T1 9,900 / T2 5,488 / T3 6,612; maxCont 6.6785) → merged into `train_r3_2ply_30k.bin` (30,000 dec / 679,443 moves; 44.0% T1, 22.5% T2, 33.4% T3).
- `val_r3_2ply_2k.bin` (2,000 strictly board-disjoint live val, seed 92,000,000; 45,505 moves; 118,281 boards excluded; maxCont 6.6166).

#### Round-3 Results Across Generations (Paired Seed 30,000,000, Two-Tier m = 0.05 on `tb_g975r5`)

| Model | Params | Games | Search | `val_r3_2k` Qreg / Top-1 / b>0.5 | `term MAE` / `spire_H18` / OOD | Score ± SE | Median | Goal% | TRT | emp975 | Adjusted |
|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| *R1 `conv_row_tx_crn_warm`* | 671k | 5,000 | 1-ply | — | PASS | 550,750 ± 1,036 | 561,640 | 97.14% | 69.79% | 7.3243 | 987,880 |
| *R2 `conv_row_tx_r2_dig`* | 671k | 5,000 | 1-ply | — | 0.0339 / 0.242 / PASS | 552,463 ± 1,018 | 562,020 | 97.36% | 70.02% | 7.3368 | 990,583 |
| *R2 `conv_row_tx_p16_glob_r2_dig`* | 698k | 5,000 | 1-ply | — | 0.0196 / 0.237 / PASS | 552,268 ± 1,043 | 562,020 | 97.16% | 70.05% | 7.3386 | 989,488 |
| **R3 `conv_row_tx_r3_dig`** | 671k | 5,000 | 1-ply | **0.0035 / 89.60% / 0.00%** | 0.0076 / 0.065 / **PASS** | **553,542 ± 998** | **562,400** | 97.08% | **70.16%** | 7.3520 | 990,402 |
| **R3 `conv_row_tx_large_p16_r3_dig`** | **2.04M** | 5,000 | 1-ply | 0.0043 / 88.55% / **0.00%** | **0.0063 / 0.010** / **PASS** | 553,084 ± 1,009 | 562,020 | **97.48%** | 70.09% | **7.3535** | **991,744** |
| R3 `conv_row_tx_p16_glob_r3_dig` | 698k | 5,000 | 1-ply | 0.0051 / 87.60% / **0.00%** | 0.0116 / 0.038 / **PASS** | 551,394 ± 1,054 | 561,640 | 96.92% | 70.00% | 7.3394 | 987,534 |
| *Ref: `cpp:final975d` (old ceiling)* | *77k* | *500* | *2-ply ALL* | — | — | *551,613 ± 3,102* | *560,120* | *97.20%* | *69.94%* | *7.2856* | *989,013* |
| *R1 `conv_row_tx_crn_warm`* | *671k* | *500* | *2-ply ALL* | — | — | *558,650 ± 3,117* | *574,180* | *97.00%* | *71.12%* | *7.4075* | *995,150* |
| *R2 `conv_row_tx_p16_glob_r2_dig`* | *698k* | *500* | *2-ply ALL* | — | — | **565,701 ± 2,514** | 574,560 | 98.40% | **71.48%** | **7.4600** | 1,008,501 |
| **R3 `conv_row_tx_r3_dig`** | **671k** | **500** | **2-ply ALL** | **0.0035 / 89.60% / 0.00%** | **0.0076 / 0.065 / PASS** | 565,408 ± 2,775 | **576,840** | **98.60%** | **71.48%** | 7.4509 | **1,009,108** |

**Phase 6 Key Takeaways:**
1. **1-ply set new all-time 5,000-game records across every metric:** `conv_row_tx_r3_dig` (671k) reached **553,542 ± 998** (+2,792 over R1, +1,079 over R2) with 70.16% TRT, and `conv_row_tx_large_p16_r3_dig` (2.04M) reached **553,084 ± 1,009 / 97.48% Goal / 7.3535 emp975 / 991,744 Adjusted** (+3,864 Adj over R1, +1,161 Adj over R2), while `train_danger_ood_4k.bin` eliminated all OOD drift (`spire_H18` down 3.7×–24× to 0.010–0.065, `term MAE` down to 0.0063–0.0116, `OOD_PASS = 1` on all 3 models, 0.00% severe blunders).
2. **Exact 2-ply converged at ~565.5k / 98.60% Goal / 1,009.1k Adjusted on frozen `tb_g975r5`:** Round-1 → Round-2 2-ply jumped +7,051 pts / +1.40pp Goal, while Round-2 → Round-3 2-ply settled at **565,408 / 98.60% Goal (only 7 topouts in 500 games!) / 576,840 median (+2,280) / 1,009,108 Adjusted**. Because `tb_g975r5` still controls 85.3% of all moves and sits ~0.94 Teq below empirical play (`E = 6.519` vs `emp975 = 7.46`), out-of-TB 2-ply self-distillation alone has reached its ceiling on the frozen TB.
3. **Clear Next Phase (Phase 7):**
   - **Re-solve 5M `tb_g975r5`** using a grounded spatial boundary (executed below).
   - **Speed / C++ deployment:** Map the compact `conv_row_tx` Pareto curve (~2–4M MACs) and build a zero-dependency C++ Accelerate/NEON inference engine for both fast `solve_20row` and live play.

---

### Phase 7 — First Full 5M Spatial-Boundary Tablebase Re-Solve on `r5core` (2026-12-18)

**Goal:** Replace the `bigfracB` (`fv3`) boundary on the 5M NNB Level 18 tablebase (`tb_g975r5`, 5,000,000 `r5core` boards) with a grounded Round-3 spatial boundary while keeping `r5core` fixed for a clean apples-to-apples A/B.

#### 7.1 Exit Census, Architecture Design, & Mandatory 4-Reviewer Audit
- **Full 5M exit census (`build/probe_tb_exits_full`, 22.3s on 10 threads):** 41.1M raw in-TB moves, 739.2M raw `fitsKey` out-of-TB moves, 29.6M `!fitsKey` moves; exact global unique `fitsKey` out-of-TB boards (±0.1%) = **653.60M** (only 1.13× global dedup; 64k-chunk streaming = 693.80M, 1.07× dedup).
- **Pre-filter + `bf16` + `--all7` double-buffered pipeline:** Because global dedup is only 1.13×, exhaustive 653.6M scoring at 38k/s `fp32` would take ~5h. Three lossless/near-lossless engineering wins cut this to **46.2 minutes**:
  1. **`bigfracB` top-5 pre-filter (`prescore_nnb_bestout.cpp`):** Offline recall audit against exact ALL `conv_row_tx_r3_dig` showed top-5 keeps ~22–24% of OUT moves with 99.05% exact-max / 0.00088 Teq mean loss (p99 = 0.0000) on `val_r3_2ply_2k` and 88.72% exact-max / 0.00324 Teq mean loss (p95 = 0.0065) on `val_clean_ood`, and is strictly conservative (underestimate-only, zero spire risk).
  2. **Board-only `--all7` protocol + flat open-addressed `BoardKey` dedup + double-buffered CPU/MPS overlap:** Because `conv_row_tx` computes all 7 piece heads in a single forward pass, returning (B, 7) over `--all7` and overlapping 10-thread CPU move-gen/pre-filtering with MPS inference hid 100% of CPU time (~7–8 minutes saved).
  3. **MPS `bf16` autocast (`eval_server.py --bf16`):** 1.53× speedup (37.9k → 58.7k boards/s on 1% slice); 16,384 × 7 slot parity check vs `fp32` showed 100% `is_term` agreement, mean diff +0.0036 Teq, MAE 0.0105 Teq, p99 0.0314 Teq, max 0.0438 Teq, zero NaNs, zero overflows.
- **Reviewer Sign-Off (3 parallel reviewers + 1 fresh redesign reviewer):** Audited `prescore_nnb_bestout.cpp`, `solve_nnb_from_bestout.cpp`, and `eval_server.py` against [tablebase_hard_rules.md](../tablebase_hard_rules.md). Key fixes landed prior to launch: guaranteed immediate line-clear lower bound (`bestZeroContQ >= REWARD_NORM_TETRIS[lc]`) across all OUT moves, `proxyRaw` tie-breaking for zero-clamped tall stacks, `write_all` loop on unbuffered `proc.stdin`, hard abort on `NaN`/`Inf` or `TERMINAL_MAX_PAYOFF` overflow, 56-byte `SRNBO001` header including `discountMode`, reloaded `float32` Soft-MC verification with two-pass variance and `NaN`/`+inf` `z`-score guards, and a HIGH dangling-reference fix (`nextCnt` capture-by-value in `prepThread`) caught by the fresh redesign reviewer.

#### 7.2 Spatial Boundary Model Calibration (`conv_row_tx_r3_unified`)
- Warm-polished `conv_row_tx_r3_dig_best.pt` (671k) for 8 epochs on `train_r3_2ply_30k.bin` + `train_clean_ood.bin` (44,000 decisions / 989,050 moves, value-focused `vw = 4.0, rw = 1.0, huber = 0.20, lr = 4e-4`, 14.0m in `task-729`).
- **Audit results (`conv_row_tx_r3_unified_best.pt`, `OOD_PASS = 1`):**
  - `val_r3_2ply_2k`: Qreg 0.0037 (T1 0.0028, T2 0.0036, T3 0.0051), Top-1 89.10%, severe blunders 0.00%, MAE 0.0642, bias −0.0059, Messy p95 +0.1276, p99 +0.2796.
  - `val_clean_ood`: inTB (n = 7,949) MAE 0.0755, bias +0.0111, p95 +0.2239; term (n = 51) MAE 0.0054, p95 +0.0107; **outAlive (n = 50,615) MAE 0.1516, bias +0.0104, p95 +0.4300**.
  - OOD probes: empty = 6.397 (< E_target = 6.519, strictly satisfying E_bound − m ≤ E_target for all m ≥ 0), H14 = 0.041, H16 = −0.025, H18 = −0.024, spire_H18 = 0.071 (`mono_clean = 1, dead_cap = 1, messy_ok = 1`).

#### 7.3 Full 5M Pre-Score & Multi-Margin Stationary MPI Solves (`task-823`, 55.65m total)
- **Stage 1 (`prescore_nnb_bestout` + `eval_server.py --all7 --bf16 --chunk=32768 --top-k=5`):** Scored all 5,000,000 boards (154,378,560 unique OUT boards, 30.9/TB, 1.13× chunk dedup) in **46.2 minutes** (1,804 TB/s, 56,248 MPS boards/s, zero NaNs, zero overflows), simultaneously writing 6 `SRNBO001` files (m = 0.15, 0.20, 0.25, 0.30, 0.40, 0.50) in one pass.
- **Stage 2 (`solve_nnb_from_bestout`, warm-started from `tb_g975r5`, 10 threads, 4,000-game Soft-MC):** Every margin converged in 6–8 outer iterations (96–126s each) and passed **all** hard-rule health gates with clean 0-hole right-well `maxVBoard` and **higher Soft-MC steps than `tb_g975r5` (40.4)**:

| Tablebase | Margin m | Outer / Inner | Time | E[V(0)] | maxV | `maxVBoard` | Residual | Soft-MC (4,000g) | Soft-MC Steps |
|---|---:|---|---:|---:|---:|---|---:|---|---:|
| *Ref: `tb_g975r5`* | *`bigfracB`* | — | — | *6.519* | — | *0 holes* | — | *PASS* | *40.4* |
| `tb_spatial_r1_m400` | 0.400 | 7 / 232 | 112.7s | 6.386587 | 6.7787 | H=8, 0 holes, [8,7,7,7,7,6,6,6,6,0] | 8.57e-7 | 6.374 ± 0.011 (z = 1.15 PASS) | 44.03 |
| **`tb_spatial_r1_m300`** | **0.300** | 7 / 217 | 112.5s | **6.463891** | 6.8451 | H=8, 0 holes, [8,7,7,7,7,6,6,6,6,0] | 5.19e-7 | 6.450 ± 0.010 (z = 1.31 PASS) | **43.12** |
| **`tb_spatial_r1_m250`** | **0.250** | 6 / 118 | 96.3s | **6.502702** | 6.8785 | H=8, 0 holes, [8,7,7,7,7,6,6,6,6,0] | 5.68e-7 | 6.495 ± 0.010 (z = 0.77 PASS) | **43.23** |
| `tb_spatial_r1_m200` | 0.200 | 7 / 210 | 112.2s | 6.541599 | 6.9120 | H=8, 0 holes, [8,7,7,7,7,6,6,6,6,0] | 1.09e-6 | 6.535 ± 0.010 (z = 0.62 PASS) | 42.87 |
| `tb_spatial_r1_m150` | 0.150 | 8 / 252 | 126.4s | 6.580635 | 6.9457 | H=8, 0 holes, [8,7,7,7,7,6,6,6,6,0] | 3.45e-7 | 6.576 ± 0.010 (z = 0.42 PASS) | 42.64 |

#### 7.4 Paired 2,000-Game Margin Sweep & 5,000-Game Confirmation (Seed 30,000,000, `fp32`)

| Tablebase | Runtime Mode & Model | Games | Score ± SE | Median | Goal% | TRT | TB Hit | avgMaxH | emp975 | Adjusted |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *`tb_g975r5` (baseline)* | *2-tier `r3_dig` (m = 0.05)* | *2,000* | *554,915 ± 1,575* | *562,780* | ***97.15%*** | *70.37%* | *84.23%* | *7.93* | *7.3673* | ***992,090*** |
| `tb_spatial_r1_m400` | 2-tier `r3_dig` (m = 0.05) | 2,000 | 552,321 ± 1,607 | 561,640 | 96.75% | 70.15% | 77.90% | 8.11 | 7.3420 | 987,696 |
| `tb_spatial_r1_m300` | 2-tier `r3_dig` (m = 0.05) | 2,000 | **556,156 ± 1,674** | 564,680 | 96.50% | **70.88%** | 82.99% | 7.99 | **7.3983** | 990,406 |
| `tb_spatial_r1_m250` | 2-tier `r3_dig` (m = 0.05) | 2,000 | 555,524 ± 1,692 | **565,440** | 96.80% | 70.79% | 84.04% | 7.96 | 7.3854 | 991,124 |
| `tb_spatial_r1_m200` | 2-tier `r3_dig` (m = 0.05) | 2,000 | 554,882 ± 1,701 | 563,920 | 96.70% | 70.68% | 84.34% | 7.97 | 7.3711 | 990,032 |
| `tb_spatial_r1_m150` | 2-tier `r3_dig` (m = 0.05) | 2,000 | 553,406 ± 1,718 | 562,400 | 96.80% | 70.43% | 84.54% | 7.96 | 7.3475 | 989,006 |
| `tb_spatial_r1_m250` | full-hybrid `r3_unified` (m = 0.05) | 2,000 | 554,923 ± 1,836 | **566,580** | 96.15% | **70.95%** | 79.87% | 8.11 | **7.3983** | 987,598 |
| `tb_spatial_r1_m250` | full-hybrid `r3_unified` (m = 0.15) | 2,000 | 553,143 ± 1,867 | 565,060 | 95.95% | 70.69% | 83.46% | 8.00 | 7.3523 | 984,918 |
| `tb_spatial_r1_m250` | 2-tier `r3_dig` (m = 0.10) | 2,000 | 554,257 ± 1,666 | 563,540 | 96.65% | 70.53% | 84.65% | 7.95 | 7.3627 | 989,182 |
| `tb_spatial_r1_m250` | 2-tier `r3_dig` (m = 0.15) | 2,000 | 553,096 ± 1,687 | 562,780 | 96.95% | 70.34% | 84.81% | 7.94 | 7.3359 | 989,371 |
| *`tb_g975r5` (baseline)* | *2-tier `r3_dig` (m = 0.05)* | ***5,000*** | *553,542 ± 998* | *562,400* | *97.08%* | *70.16%* | *84.2%* | *7.93* | *7.3520* | *990,402* |
| *`tb_g975r5` (baseline)* | *2-tier `large_p16_r3_dig` (m = 0.05)* | ***5,000*** | *553,084 ± 1,009* | *562,020* | ***97.48%*** | *70.09%* | *84.2%* | *7.93* | *7.3535* | ***991,744*** |
| **`tb_spatial_r1_m300`** | **2-tier `r3_dig` (m = 0.05)** | **5,000** | **554,131 ± 1,086** | **563,540** | 96.56% | **70.62%** | 82.69% | 8.01 | **7.3799** | 988,651 |
| **`tb_spatial_r1_m250`** | **2-tier `r3_dig` (m = 0.05)** | **5,000** | 554,038 ± 1,082 | **563,540** | 96.70% | 70.55% | 83.75% | 7.99 | 7.3679 | 989,188 |
| **`tb_spatial_r1_m250`** | **2-tier `large_p16_r3_dig` (m = 0.05)** | **5,000** | **554,279 ± 1,096** | **563,540** | 96.48% | **70.66%** | 83.87% | 7.99 | **7.3729** | 988,439 |

**Phase 7 Key Takeaways & Root-Cause Diagnosis:**
1. **The spatial-boundary TB pipeline works end-to-end and set new all-time 5,000-game 1-ply Mean Score, Median, TRT%, and emp975 records:** All 5 margins converged cleanly in under 2 minutes each with 0-hole `maxVBoard` and healthy Soft-MC (steps = 42.6–44.0 vs 40.4 baseline). On 5,000 paired games, `tb_spatial_r1_m300` / `m250` beat `tb_g975r5` on **exact Bellman return (emp975: 7.3799 vs 7.3520, +0.0279 Teq)**, **Mean Score (554,279 / 554,131 vs 553,084 / 553,542, +589 to +1,195)**, **Median (563,540 vs 562,400, +1,140)**, and **TRT% (70.66% vs 70.09%, +0.57pp)**.
2. **Why Goal% dipped −0.38 to −1.00pp (pulling Adjusted down by −1.2k to −3.3k):** Two clear, separable mechanisms:
   - **Clean-OUT boundary noise in `conv_row_tx_r3_unified`:** Because `r3_unified` only trained on 10,000 clean boards (`val_clean` outAlive MAE = 0.1516, p95 = +0.4300) vs `mixedpolish` (5,000,000 TB boards, MAE ~0.04), scoring clean 0-hole OUT boards with `r3_unified` added noise on tall right-well transitions — directly confirmed by full-hybrid losing −0.65pp Goal / −3,526 Adjusted vs two-tier on the exact same `tb_spatial_r1_m250`.
   - **γ = 0.975 horizon mismatch once the `bigfracB` blindfold comes off:** Under `tb_g975r5`, `bigfracB`'s −0.90 Teq pessimism on messy boards acted as an accidental risk-aversion penalty (keeping avgMaxH = 7.93 and boosting Goal%). Once the 5M TB knows its spatial agent can actually dig, γ = 0.975 PerLine (effective horizon ~40 lines, far shorter than the 130-line Level 18→19 goal) rationally stacks higher (avgMaxH = 7.99–8.01) to harvest **+0.57pp TRT and +0.028 emp975** at the cost of −0.5pp survival.
3. **Outcome & Follow-Up:** Replaced by the architectural simplification and direct 0-hole TB clean stream in Phase 8 below.

---

### Phase 8 — Direct Clean-TB Joint Training, Master → Student Architecture, & Naming Convention (2026-12-18)

#### 8.1 Direct 0-Hole TB Clean Stream & `conv_row_M_universal_v0-2` Pilot
To eliminate the clean-OUT noise seen in Phase 7 without relying on `mixedpolish`, we built `extract_clean_tb_boards.cpp` (format `SRCTB001`, 72 bytes/board) and wired a height-stratified direct clean-TB stream into `train_eval.py`:
- **Clean pool (`clean_tb_r5_0h.bin`, 223 MB):** Extracted **3,250,994 strictly 0-hole boards** from `tb_g975r5` (excluding all 175,560 root + child board shapes from `val_clean_ood.bin`, `val_r3_2ply_2k.bin`, `val_r2_2ply_2k.bin`, `val_crn1k_m128_h40.bin`, and canonical OOD probes). Strictly filtering to 0 holes avoids re-injecting `bigfracB`'s −0.90 Teq pessimism on holed TB boards, while capturing over **1.04M tall clean stacks at H = 10–15** (H10 = 410k, H11 = 290k, H12 = 210k, H13 = 97k, H14 = 29k, H15 = 3k).
- **Code review catch (HIGH):** Independent review caught that `ConvRowTransformer.stem` uses two `BatchNorm2d` layers, so running dig and clean boards in two separate gradient-accumulation passes would corrupt running statistics across domains. Fixed by concatenating dig and clean TB rows into a **single mixed forward pass** per optimizer step.
- **Pilot run (`conv_row_M_universal_v0-2`, 671k, `task-936`, 23.3 min):** Trained 10 epochs (300k/ep fresh 0-hole TB boards with clean TB weight 3.0, height alpha 0.5 + 30k R3 digs + 14k `train_clean_ood.bin`, `OOD_PASS = 1`).
- **Diagnostic & paired gameplay results (seed 30,000,000, `task-946`, 9.3 min):**
  - **Clean calibration jump (`val_clean_ood` breakdown):** Unseen 0-hole in-TB (n = 5,876) MAE dropped **0.0606 → 0.0480** (−21%) and p95 dropped **+0.1317 → +0.0874** (−34%, virtually matching `mixedpolish`'s +0.0841). Unseen 0-hole out-of-TB alive (n = 3,496) positive tail p95 dropped **+0.2532 → +0.1686** (−33%).
  - **`mixedpolish` no longer needed on the same net (2,000g on `tb_g975r5`):** Full-hybrid (no `mixedpolish`) scored **552,582 ± 1,641 / 97.00% Goal / 989,082 Adjusted**, beating two-tier (with `mixedpolish`) on the exact same net (551,897 ± 1,605 / 97.10% Goal / 988,847 Adjusted).
  - **Standalone zero-TB survival jump (500g, 0% TB):** **544,411 ± 2,853 / 97.60% Goal / 983,611 Adjusted** (+1.20pp Goal and +5,225 Adjusted over 671k `r2_unified`'s 96.40% / 978,386).
  - **Capacity / weight trade-off at 671k:** Heavy clean value weight (clean TB weight 3.0, child value weight 4.0) vs light rank weight 1.0 softened 671k messy dig Q-regret from **0.0035 → 0.0050** (Top-1 89.60% → 87.45%), so `conv_row_M_universal_v0-2` still trailed pure `conv_row_M_digonly_v0` + `mixedpolish` on `tb_g975r5` (552.6k / 989.1k Adj vs 554.9k / 992.1k Adj on 2,000g).

#### 8.2 Architectural Decisions Going Forward
To avoid the operational complexity and cross-model scale seams of a 3-specialist system (TB + C++ `mixedpolish` + Spatial dig), we are standardizing on a **2-model Master → Distilled Student architecture** and retiring `mixedpolish`:
1. **Standard architecture (`conv_row` = `ConvRowTransformer` with 16 spatial planes):** Works strongly on both messy digs and clean boards — the 2D conv stem + column-preserving row projection capture horizontal surface shape, while row-wise self-attention across rows 0..19 captures vertical stack height, well depth, spawn-ceiling distance, and 4-row Tetris drops in one hop. It beat `tetris_resnet`, `conv_axial`, `resnet_row_tx`, and `p16_glob` on both accuracy and throughput, and already reaches 97.6% Goal standalone with zero TB.
2. **Master unified net (`L`, 2.04M params):** One single unified spatial network handles both clean and messy play, trained jointly on direct 0-hole TB boards (from the 3.25M pool) + exact 2-ply messy dig decisions + 4k danger/tall-slab OOD (dropping the noisy 10k clean CRN decisions) with balanced value/rank weights (clean TB weight 1.5, child value weight 3.0, rank weight 1.5). Using 2.04M eliminates the 671k capacity pinch while keeping one clean training loop whenever iterating γ or TB rounds.
3. **Fast distilled student (`S`, ~200–350k params / ~3–3.6M MACs):** Distilled directly from the Master's noise-free 7-head outputs (~5–10 min) across clean TB + messy dig + OOD boards. Runs ~2× faster than 671k on M5 MPS `bf16` (107k–130k boards/s → **~19–23 min** for a full 5M TB pre-score) and serves as the eventual target for zero-dependency C++ Accelerate/NEON deployment. *(The legacy `bigfracB` C++ net remains only as a frozen top-5 pre-filter inside `prescore_nnb_bestout`, never needing retraining.)*
4. **Test γ = 0.975 first with a clean-calibrated spatial boundary:** Before testing higher γ, re-solve the 5M TB at γ = 0.975 using the clean-calibrated distilled student to test directly whether eliminating Phase 7's clean-OUT noise lets γ = 0.975 sustain both higher TRT% and 97.5%+ Goal%.

#### 8.3 Model Naming Convention
All new spatial checkpoints use a single flat, readable convention:

**`conv_row_<S|M|L>_<digonly|universal>_v<N[-sub]>.pt`**

- **Stem:** `conv_row` (16-plane `ConvRowTransformer` is the default; only add an architecture suffix if testing a brand-new architecture family).
- **Size:** `S` = distilled compact student (~200–350k), `M` = 671k (d = 128, 4 layers), `L` = 2.04M (d = 192, 6 layers).
- **Dataset mix:** `digonly` (messy digs + 4k danger/OOD) or `universal` (clean TB + messy digs + OOD).
- **Version:** `v0`, `v1`, `v2`, ... with optional sub-versions `v1-1`, `v1-2` for variants/sub-rounds.
- **No training-artifact suffixes:** Promoted model filenames never carry `warm`, `cold`, `best`, or `last`.

**Mapping of Active Historical Champions to New Names:**

| Canonical Name | Historical Filename | Role / Best Result (seed 30,000,000) |
|---|---|---|
| `conv_row_L_digonly_v0` | `conv_row_tx_large_p16_r3_dig_best.pt` | Current 1-ply hybrid champion (553,084 / 97.48% Goal / 991,744 Adj on `tb_g975r5`, 5,000g) |
| `conv_row_M_digonly_v0` | `conv_row_tx_r3_dig_best.pt` | Current 2-ply champion (565,408 / 98.60% Goal / 1,009,108 Adj on `tb_g975r5`, 500g) |
| `conv_row_L_universal_v0` | `conv_row_tx_large_p16_r2_unified_best.pt` | Current standalone zero-TB champion (550,523 / 97.20% Goal / 987,923 Adj, 500g; 10k clean) |
| `conv_row_M_universal_v0-1` | `conv_row_tx_r3_unified_best.pt` | Phase 7 5M TB boundary net (10k clean) |
| `conv_row_M_universal_v0-2` | `conv_row_tx_r3_unified_v2_last.pt` | Phase 8 3.25M clean-pool pilot (97.60% standalone Goal; beat `mixedpolish` in full-hybrid) |

#### 8.4 `conv_row_L_universal_v1` Master Results (`task-987`, 64.1 min)
Trained `conv_row_L_universal_v1.pt` (2.04M params, warm-started from `conv_row_L_digonly_v0`, 10 epochs on 30k Round-3 messy digs + 4k danger/OOD + 250k/ep fresh 0-hole TB boards from `clean_tb_r5_0h.bin`, balanced weights: clean TB 1.5, child value 3.0, rank 1.5, single mixed BN pass):
- **Offline calibration & OOD (`OOD_PASS = 1`):**
  - Unseen 0-hole in-TB (n = 5,876): **MAE 0.0408, bias +0.0008, p95 +0.0948** (essentially matching `mixedpolish`'s 0.0361 / +0.0841 with a single spatial net).
  - Unseen 0-hole out-of-TB (n = 3,496): **p95 +0.1603** (−37% vs Phase 7's +0.2532).
  - Terminal (n = 51): **MAE 0.0046, p95 +0.0093**; OOD probes: empty 6.461 (< E_target 6.519), **spire_H18 = 0.011** (`mono_clean = 1, dead_cap = 1, messy_ok = 1`).
  - Messy dig (`val_r3_2ply_2k`): Q-regret **0.0047** (improving monotonically to epoch 10), Top-1 **87.85%**, severe blunders **0.00%**, MAE 0.0757, bias −0.0123, Messy p95 +0.1681.
- **Paired Gameplay on `tb_g975r5` (seed 30,000,000, `fp32`, 1-ply):**
  - **2,000g full-hybrid (NO `mixedpolish`):** **556,355 ± 1,526 | med 562,780 | 97.60% Goal | 70.46% TRT | emp975 7.3691 | 995,555 Adjusted** — beating our prior two-tier `conv_row_M_digonly_v0` + `mixedpolish` baseline (554,915 / 97.15% Goal / 992,090 Adjusted) by **+1,440 score, +0.45pp Goal, +0.09pp TRT, and +3,465 Adjusted** on the exact same 2,000 games, officially retiring `mixedpolish`!
  - **500g standalone zero-TB (0% TB):** 547,091 ± 3,145 | med 559,360 | 96.80% Goal | 69.22% TRT | 982,691 Adjusted (within ~1 SE of `conv_row_L_universal_v0`'s 550.5k / 97.20% Goal).

#### 8.5 Master → Student Distillation (`conv_row_S_universal_v1` & `conv_row_M_universal_v1`)
Built `distill_student.py` (audited by an independent read-only reviewer; fixes applied for deduplicating + height-stratifying `aux_train` boards and exact TB handling on `IN_TB` moves). Pre-scored all 7 heads of `conv_row_L_universal_v1` in `fp32` (~72s for 988k dig + clean-fringe/OOD boards) and distilled two student sizes in a single mixed `BatchNorm2d` pass:
- **`conv_row_S_universal_v1` (`conv_row_s`, 272k params, 5.13M MACs, 15 ep cold, `task-1037`, 24.6 min):** Very fast (67,606 boards/s `fp32`), clean OOD (`OOD_PASS = 1`, `spire_H18 = 0.006`, `out_0h` p95 +0.1565), **but capacity-limited for the full universal task** — plateaued across epochs 12–15 at `val_r3_2ply_2k` Q-regret 0.0083 / MAE 0.1213 / vsMaster 0.100, scoring 551,496 / 96.95% Goal / 987,771 Adjusted (2,000g full-hybrid) and 531,719 / 96.40% Goal (500g standalone). Rejected as the 5M TB boundary because `3 × valMAE = 0.364` would force overly conservative margins.
- **`conv_row_M_universal_v1` (`conv_row_tx`, 671k params, 12.5M MACs, warm from `conv_row_M_digonly_v0`, 10 ep distilled from `conv_row_L_universal_v1`, `task-1048`, 31.9 min):**
  - **Audits (`OOD_PASS = 1`):** `val_r3_2ply_2k` Q-regret **0.0041**, Top-1 **88.75%**, severe blunders **0.00%**, MAE **0.0632**, Messy p95 **+0.1215**, vsMaster **0.0586**; `val_crn1k` Q-regret **0.0305** / Top-1 **71.59%** / blunders > 0.5 **0.30%**; unseen 0-hole in-TB MAE **0.0458** (p95 +0.1012), `out_0h` p95 **+0.1609**, `term` MAE **0.0071**, `empty = 6.426` (< E_target 6.519), **`spire_H18 = 0.017`**.
  - **2,000g full-hybrid on `tb_g975r5` (no `mixedpolish`, seed 30,000,000):** **555,184 ± 1,490 | med 561,260 | 97.85% Goal | 70.15% TRT | emp975 7.3664 | 995,509 Adjusted** — effectively matching 2.04M Master (995,555 Adjusted) at ~3× higher throughput (37.6k vs 13.8k boards/s `fp32`).
  - **500g standalone zero-TB (0% TB, seed 30,000,000):** **543,323 ± 2,839 | 98.00% Goal (10 topouts/500g) | 984,323 Adjusted**.

#### 8.6 Clean-Calibrated 5M Spatial TB Re-Solve (`tb_spatial_v1`, `task-1060`, 76.8 min)
Pre-scored all 5,000,000 `r5core` boards with `conv_row_M_universal_v1` (`--all7 --bf16 --top-k=5 --chunk=32768`, 50.8 min at 1,639 TB/s / 51.1k MPS boards/s, zero NaNs/overflows), solved 4 margins (`m300, m250, m200, m150`, 114.6–115.6s each, all 7 outers, residual ≤ 1.29e-6, clean 0-hole `maxVBoard`, Soft-MC `z = 0.44–1.02 PASS`, steps 42.91–43.73 vs `tb_g975r5`'s 40.4), and ran paired 2,000-game full-hybrid benchmarks (seed 30,000,000, `conv_row_M_universal_v1`, no `mixedpolish`, `out-margin = 0.05`):

| Tablebase (2,000g Paired Full-Hybrid) | TB E[V(0)] | Soft-MC (z / steps) | Score ± SE | Median | Goal% | TRT | TB Hit | avgMaxH | emp975 | Adjusted |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tb_g975r5` (baseline) | 6.519 | PASS / 40.4 | 555,184 ± 1,490 | 561,260 | **97.85%** | 70.15% | 82.57% | 7.95 | 7.3664 | **995,509** |
| `tb_spatial_v1_m300` | 6.425 | 0.99 / 43.73 | 554,227 ± 1,597 | 562,020 | 97.15% | 70.18% | 77.32% | 8.11 | 7.3642 | 991,402 |
| **`tb_spatial_v1_m250`** | 6.464 | 1.02 / 43.38 | **556,773 ± 1,631** | **564,680** | 97.40% | **70.72%** | 80.67% | 8.03 | 7.3829 | 995,073 |
| **`tb_spatial_v1_m200`** | 6.502 | 0.44 / 43.31 | 556,484 ± 1,587 | 563,920 | 97.35% | 70.68% | **82.57%** | 7.99 | **7.3890** | 994,559 |
| *Ref: Phase 7 `tb_spatial_r1_m250` + `v0-1`* | *6.503* | *0.77 / 43.23* | *554,923 ± 1,836* | *566,580* | *96.15%* | *70.95%* | *79.87%* | *8.11* | *7.3983* | *987,598* |

**Key Takeaways:**
1. **Clean-OUT calibration worked:** Compared to Phase 7's `tb_spatial_r1_m250` full-hybrid (554,923 / 96.15% Goal / 987,598 Adjusted), `tb_spatial_v1_m250` + `conv_row_M_universal_v1` jumped **+1,850 score, +1.25pp Goal (97.40%), and +7,475 Adjusted (995,073)** — bringing Adjusted to a statistical tie with `tb_g975r5` (995,509) while beating `tb_g975r5` on Mean Score (+1,589), Median (+3,420), TRT (+0.57pp), and emp975 (+0.017 to +0.023).
2. **Remaining −0.45 to −0.50pp Goal difference is genuine γ = 0.975 behavior:** Even at identical TB Hit% (82.57% on `tb_spatial_v1_m200`) and 0.0458 unseen 0-hole in-TB MAE, removing `bigfracB`'s artificial −0.90 Teq pessimism causes the γ = 0.975 Bellman optimum to stack slightly higher (`avgMaxH` 7.99–8.03 vs 7.95) to farm +0.53–0.57pp TRT and +0.023 emp975 at a ~0.45pp survival trade-off. Raising γ slightly (e.g. γ = 0.980–0.985) is now the clean next lever if we want both the +0.57pp TRT lift and ≥ 97.85% Goal%.

#### 8.7 Paired 500-Game Exact 2-Ply ALL Confirmation (`fp32`, `task-1107`, 94.0 min)
Evaluated the retired-`mixedpolish` 2-model stack at exact 2-ply `allOut` (`allout-ply2-topk = 99`, `out-margin = 0.05`, `fp32`, seed 30,000,000, 500 games):

| Arm (500g Exact 2-Ply ALL, `fp32`, seed 30,000,000) | Score ± SE | Median | Goal% | TRT | TB Hit | `allOut` | avgMaxH | emp975 | Adjusted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: Phase 6 3-specialist (`tb_g975r5` + `mixedpolish` + `M_digonly_v0`)* | *565,408 ± 2,775* | *576,840* | ***98.60%*** | *71.48%* | — | — | — | *7.4509* | *1,009,108* |
| **`tb_g975r5` + `conv_row_M_universal_v1`** (no `mixedpolish`) | 565,505 ± 2,467 | **575,320** | **98.60%** | 71.35% | **83.88%** | 14.39% | 7.88 | 7.4491 | **1,009,205** |
| **`tb_spatial_v1_m250` + `conv_row_M_universal_v1`** (no `mixedpolish`) | **566,062 ± 2,798** | 574,940 | 98.00% | **71.83%** | 81.76% | 15.31% | 7.96 | **7.4948** | 1,007,062 |

- Removing `mixedpolish` is completely lossless at exact 2-ply (`+97` Score / `+97` Adjusted, identical 493/500 Goal).
- `tb_spatial_v1_m250` reproduces the exact same 1-ply pattern at 2-ply: higher `emp975` (+0.0457), TRT (+0.48pp), and Score (+557), paired with 3 extra topouts (−0.60pp Goal) — confirming the boundary-upgrade γ re-bracketing trigger (`tablebase_hard_rules.md`) to test γ = 0.980.

#### 8.8 Phase 8 Checklist
- [x] Build `extract_clean_tb_boards.cpp` (`SRCTB001`) and extract 3.25M strictly val-disjoint 0-hole boards from `tb_g975r5`.
- [x] Wire single-mixed-BN direct clean-TB stream into `train_eval.py` and validate on `conv_row_M_universal_v0-2` (code-reviewed).
- [x] Add `--save-name` / `--save-policy` support to `train_eval.py` so promoted checkpoints write directly to `conv_row_<S|M|L>_<digonly|universal>_v<N>.pt`.
- [x] Train and audit **`conv_row_L_universal_v1`** (2.04M Master, `OOD_PASS = 1`, unseen 0-hole in-TB MAE 0.0408 / bias +0.0008, `spire_H18 = 0.011`).
- [x] Benchmark **`conv_row_L_universal_v1`** in paired full-hybrid (556,355 / 97.60% Goal / 995,555 Adjusted — retires `mixedpolish`) and standalone zero-TB play.
- [x] Build 7-head Master → Student distillation harness (`distill_student.py`, code-reviewed) and test both **`conv_row_S_universal_v1`** (272k, capacity-limited) and **`conv_row_M_universal_v1`** (671k, matched Master at 97.85% Goal / 995,509 Adjusted in full-hybrid, 98.00% Goal standalone).
- [x] Re-solve 5M `r5core` TB at γ = 0.975 using **`conv_row_M_universal_v1`** (`tb_spatial_v1_m{300,250,200,150}`, all Soft-MC PASS) and run paired 2,000g 1-ply + 500g exact 2-ply ALL (`fp32`) comparisons against `tb_g975r5`.

---

### Phase 9: Exploratory γ = 0.980 Spatial Re-Bracket (Complete)

**Goal:** Test whether shifting from γ = 0.975 → γ = 0.980 with a clean-calibrated spatial universal boundary recovers the ~0.45–0.60pp Goal trade-off while preserving the spatial TB's TRT and score advantage.

**Approved Bridge & Native Pipeline (`experimental/dig_arch_lab/run_g980_spatial.sh`, ~3.7 hours):**
- **Human-approved `α = 1.0` upward bridge (`docs/gamma_transfer_guide.md §6`):** Stage 0 seeds a native γ = 0.980 `SRTBN002` header on `dec10_r5core.states.bin` (1-outer fast solve, ~20 s); Stage 10–11 solves Pass-1 (`tb_g980_r1_m250.nnb.tb.bin`) from below using unscaled `conv_row_M_universal_v1.pt` (`empty = 6.426`, `m = 0.25`, `E_bound − m = 6.176 << E_target`) gated on 4,000g Soft-MC (`z ≤ 3.5`, `steps ≥ 35`, 0-hole `maxVBoard`).
- **100% Native γ = 0.980 Dataset Bootstrap (Stage 20–26):** Trains a universal-loss native γ = 0.980 C++ walker (`256×64`, 600k dec, 25 ep) → extracts native danger/OOD (4k) + clean/danger val (2.5k) + native H = 40 CRN val (`val_crn1k_g980`, M = 64) + CRN seed train (`train_crn3k_g980`, M = 32) → calibrates an interim native leaf net (`conv_row_M_g980_seed_tmp.pt`, gated on `OOD_PASS` and `|bias| ≤ 0.25`) → harvests 20k native 2-ply messy decisions + 2k disjoint 2-ply val with zero cross-γ ply-2 cliff → extracts 3.25M 0-hole native clean TB pool excluding all validation roots and child `afterRows`.
- **Cold Universal Spatial Training & Dynamic-Margin Pass-2 Solve (Stage 30–50):** Trains `conv_row_M_universal_g980_v1.pt` **cold** (14 ep, 27k messy/danger/OOD + 300k/ep clean TB), runs dual CRN + 2-ply + clean/OOD audits with pre-Stage-40 margin feasibility check (`min_safe = max(3 × inTB_MAE, 2ply_Messy_p95, out0h_p95, 0.15) ≤ 0.50`), runs Pass-2 5M prescore (`m = 0.15..0.50`) + safe-margin solves enforcing `E_r2 ≥ E_bound − m` and logging `E(r2) − E(r1)` convergence lag, and runs paired 2,000g full-hybrid + 500g standalone (`fp32`, seed 30,000,000).
- **Review Sign-Off:** Audited by 3 parallel independent read-only reviewers (Logic & Compliance, Perf/Scale & DAG, Script & CLI) + 1 fresh redesign audit reviewer (`7907be1d`); all HIGH/MEDIUM findings fixed prior to launch (`task-1293`).

#### 9.1 Exploratory γ = 0.980 Pass-1 & Pass-2 Results (`task-1293` + `task-1338`)

1. **Pass-1 (`tb_g980_r1_m250`, `α = 1.0` bridge with `conv_row_M_universal_v1`, 54.6 min):**
   - Stage 0 1-outer header seed: 28.1 s. Stage 10 5M prescore (`--all7 --bf16`): 50.7 min (1,642 TB/s, 51.2k boards/s, 0 overflows).
   - Stage 11 solve (`m = 0.25`): converged in 13 outers (202 s, residual 9.95e-7), **E[V(0)] = 6.7922**, clean 0-hole `maxV = 7.3313`, **Soft-MC (4,000g): 6.7658 ± 0.0152 (z = 1.74 PASS), steps = 50.31** (up +16% from γ = 0.975's 43.4).
2. **Lesson from aborted CRN seed (`task-1293`, Stages 20–24):**
   - Training a clean-only C++ walker (`train_nn_20row`, 600k / 25 ep, zero digout data) failed OOD (`clean_H16 = +2.07`, `spire_H18 = +3.00`, `3hole_H12 = 0.021`). Rolling out CRN dig/clean datasets with that walker caused 55% topouts and 14–20% horizon caps, collapsing `conv_row_M_g980_seed_tmp` (`3h_H10 = 0.341`, `b > 0.5 = 10.22%`, `out0h_p95 = +0.8582`).
   - Halted `task-1293` 3 minutes into Stage 25a (preserving `tb_g980_r1_m250`), added a dig-collapse lower bound (`3hole_H10 ≥ 0.70`) and `--max-blunder-050=0.02` gate to `audit_spatial_net.py`, and replaced the walker CRN path with exact 2-ply relabeling on `tb_g980_r1_m250` + `conv_row_M_universal_v1` (measuring `17.42 dec/s` / `58.4k boards/s` at `--bf16 --max-batch 8192`).
3. **Pass-2 Cold Net & Dynamic-Margin Solve (`task-1338`, 115.2 min):**
   - `conv_row_M_universal_g980_v1` (671k, **cold 14 epochs = 1,316 steps** on 24k 2-ply + 300k/ep 0-hole `TB_R1`): passed all OOD/bias/blunder gates (`OOD_PASS = 1`, `empty = 6.806`, `3h_H10 = 2.192`, `spire_H18 = 0.005`, `b > 0.5 = 0.00%`), **but was clearly under-converged** relative to Master-distilled `conv_row_M_universal_v1`: `inTB` MAE **0.1083** (vs. 0.0458), `val_dig` Q-regret **0.0133** / Top-1 **80.75%** (vs. 0.0041 / 88.75%), and **500g standalone zero-TB = 491,285 / 60.86% TRT / 96.40% Goal** (vs. 543,323 / 69.2% TRT / 98.00% Goal — a −52k net-quality deficit).
   - Because `3 × inTB_MAE = 0.3250`, the dynamic safety gate properly excluded `m300`/`m250`/`m200` and solved `m500` and `m400` (both Soft-MC PASS, 0-hole `maxV`, `steps = 51.39 / 50.19`):

| Arm (γ = 0.980 Pass-2, `fp32`, seed 30,000,000) | TB E[V(0)] | Lag (r2−r1) | Soft-MC (z / steps) | Score ± SE | Median | Goal% | TRT | TB Hit | empG (0.980) | Adjusted |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `tb_g980_r2_m500` + `M_universal_g980_v1` (2,000g) | 6.646 | −0.147 | 0.75 / 51.39 | 522,979 ± 1,731 | 538,080 | 96.30% | 65.77% | 82.16% | 8.2802 | 956,329 |
| `tb_g980_r2_m400` + `M_universal_g980_v1` (2,000g) | 6.723 | −0.070 | 1.56 / 50.19 | 527,345 ± 1,680 | 539,980 | 96.25% | 66.44% | 85.19% | 8.3438 | 960,470 |
| `M_universal_g980_v1` standalone (500g, 0% TB) | — | — | — | 491,285 ± 3,489 | 503,500 | 96.40% | 60.86% | 0.00% | 7.7540 | 925,085 |
| *Ref: γ = 0.975 `tb_spatial_v1_m250` + `M_universal_v1`* | *6.464* | — | *1.02 / 43.38* | *556,773 ± 1,631* | *564,680* | *97.40%* | *70.72%* | *80.67%* | *(7.3829)* | *995,073* |

**Root-Cause Diagnosis (Confounded Pass-2 — Does NOT Falsify γ = 0.980):**
1. **Under-trained cold student (−52k standalone, 2.4× higher `inTB` MAE):** Cold 14 epochs (1,316 optimizer steps) on 24k decisions + 300k/ep clean boards severely under-trained `conv_row_M_universal_g980_v1` (`inTB` MAE 0.1083 vs. 0.0458; standalone 491k vs. 543k), forcing `m = 0.40–0.50`.
2. **Compounded Margin Drag & `V(0)` Coupling Collapse (Discovery 3):** True empirical γ = 0.980 return is **8.34**, yet `m = 0.40–0.50` pulled Pass-2 **downward** (`6.792 → 6.723` / `6.646`, negative lag), leaving `E[V(0)]` ~1.6 Teq below equilibrium. At `E = 6.723`, the per-line single-burn cost `c = 0.02 × 6.723 − 0.0333 = 0.101` is 22% below γ = 0.975's `0.128`, while the `m = 0.40` exit cliff (+3.1 single burns) induced chronic burning (TRT 66.4%, Hit 85.2%). Tightening margin just 0.10 (`0.50 → 0.40`) immediately recovered +4,366 score and +0.67pp TRT.
3. **What an unconfounded γ = 0.980 test requires:** Train `conv_row_M_universal_g980_v1` to `inTB` MAE ≤ 0.055 and standalone ≥ 540k (warm-starting from `conv_row_M_universal_v1` for 15–20 epochs on the already-harvested 24k 2-ply + 3.24M clean pool, ~25 min, so `m = 0.20–0.25` is safe), then run matched solves until `|E_k − E_{k−1}| ≤ 0.10` (`E` climbing cleanly toward ~7.5–7.9 at `m = 0.20–0.25`).

4. **Stage A Warm-Start Re-Train & Frontier-Alignment Gate (`task-1370` + `task-1375`, 20.5 min total — Halted Before Pass-2 Prescore):**
   - Trained `conv_row_M_universal_g980_v2` warm from `conv_row_M_universal_v1` (14 ep, `bs=128`, `lr=5e-4`, 350k/ep 0-hole `TB_R1` at weight 2.0 + 24k 2-ply).
   - **Dig accuracy matched γ = 0.975 champion:** `val_dig` Q-regret **0.0042**, Top-1 **88.15%**, **0.00% blunders**, MAE **0.0581**, `Messy_p95 = +0.1014`, `OOD_PASS = 1` (`spire_H18 = 0.053`).
   - **Frontier-alignment gates halted before Pass-2 prescore (saving 50 min):**
     - `inTB` MAE = **0.0873** (`inTB_0h` MAE 0.0752 / bias −0.0392; `inTB_holed` MAE 0.1096 / bias +0.0450; `out0h` bias **−0.0715**).
     - `empty` probe = **6.629** vs. `TB_R1 = 6.792` (**−0.163** tug-of-war from `SRC_CKPT` 6.426 ply-2 leaves pulling against `TB_R1` clean boards).
     - 1% (50k-board) frontier probe: `meanBestOut(m = 0.25) = 6.0055` vs. Pass-1 `5.8926` (+0.113 only — under `0.980^20 ≈ 0.67` contraction, Pass-2 would only crawl from `6.792 → ~6.87`, still ~1.5 Teq below equilibrium).
     - **500g standalone (`seed = 30,000,000`):** 516,108 ± 3,106 | **97.60% Goal** | 64.22% TRT | `empG = 8.1299` | 955,308 Adjusted.
     - **500g full-hybrid `tb_g980_r1_m250` + `conv_row_M_universal_g980_v2`:** **544,317 ± 2,077** | **98.80% Goal (494/500 — highest 1-ply Goal recorded)** | 67.80% TRT | **87.89% Hit** | `allOut = 11.13%` | `avgMaxH = 7.68` | **`empG = 8.5669`** | 988,917 Adjusted.
   - **Core Takeaway:** Even with an 88.15% Top-1 / 0.0042 Q-regret net, `TB_R1` (`E = 6.792`) sits **1.77 Teq below true γ = 0.980 `empG = 8.57`**, depressing its burn cost to `c = 0.1025` (vs. true ~0.130) and making it play overly safe (98.80% Goal, 67.80% TRT). Climbing 1.5+ Teq via 50-min spatial prescore rounds would take 3–4 more rounds (~5–7 hours); instead, running fast C++ Universal Base Convergence (`solve_20row` + `train_nn_20row`, ~6–8 min/round × 4–5 rounds = **~35 min**) brings `E[V(0)]` all the way to native γ = 0.980 equilibrium (~7.7–8.0) before spending **one** spatial harvest + re-solve pass.

5. **Native γ = 0.980 Imitation-Rank PPI Grounding & Equilibrium TB (`task-1404` + `task-1411`):**
   - Clean-only C++ walker (`clean_g980_r1_192`, `task-1404`, 14.1 min) failed OOD (`3hole_H12 = 4.78`, `clean_H16 = 3.57`) and value-only PPI tripped the pre-solve stick gate (`mean_bias = +3.28`, halted cleanly before `solve_20row`).
   - Switched to the validated **Imitation-Rank PPI (`gen975g`)** protocol (`task-1411`, 36.5 min):
     - Trained OOD-clean dig walker `dig_g980_r1_192.nn.bin` (`train_nn_20row` on `tb_g980_r1_m250` + 24k native γ = 0.980 2-ply/danger teacher at `out-of-tb-frac = 0.20`, 35 ep, `valMAE = 0.0409`, `clean_H16 = −0.063`, `3hole_H12 = 0.285`).
     - Ran `nnb_playout_labeler` (`12,000` stratified boards, dig suite excluded, M = 48, h = 100, `--gamma=0.980 --rank-source=net`: **97.2% survival** on clean_low, `mean_ret = 7.64–7.70`) + `nnb_label_trainer --rank-weight=4.0` → `gen980_ppi_imit.nn.bin`.
     - **Pre-solve stick gate (M = 1,000, 17 core boards):** **`mean_bias = −0.2271`**, **`maxpos = −0.0640`** (strictly conservative on all 17 boards; `clean_H0 read = 7.977` vs. own-policy `oracle = 8.391`, ~1,264 pieces; `3hole_H12 read = 4.467` vs. `oracle = 4.601`, ~1,103 pieces).
     - **Grounded 5M solve (`tb_g980_grounded_r1.nnb.tb.bin`, `m = 0.15`, 15 outers, 10.2 min, residual 1.89e-6):** **`E[V(0)] = 7.847058`** (**+1.055 Teq** jump in one solve; single-burn cost `c = 0.1236`), clean 0-hole `maxV = 8.2465` (`H = 8`), **Soft-MC (10,000g): 7.8443 ± 0.0072 (`z = 0.39 PASS`, `steps = 41.10`)**.
     - **Post-solve stick verification:** `oracle − TB` anchor depression collapsed from +1.60 down to **+0.31 to +0.54** across H0–H12 (`H0: 7.847 vs. 8.391`, `H8: 8.106 vs. 8.420`, `H12: 7.846 vs. 8.278`, `f7_10well_H11: 7.661 vs. 8.053`).

#### 9.2 Grounded Spatial γ = 0.980 Pass (`conv_row_M_universal_g980_v3` + `tb_spatial_g980_v3`, `task-1485`..`task-1572`)

With `tb_g980_grounded_r1.nnb.tb.bin` at native equilibrium (E[V(0)] = 7.8471, uniformly 1.204× above `tb_g975r5` across all quantiles), we ran a single gated, step-by-step spatial pass (inspecting every stage's output before launching the next):

1. **Scale-aligned leaf init & proof-of-health (`task-1485`, 1.5 min):** Scaled all four `PieceValueHead` tensors (`head.v_base.{weight,bias}` and `head.v_delta.{weight,bias}`) of `conv_row_M_universal_v1.pt` by 7.847058 / 6.518839 = 1.20375 into `conv_row_M_g980g1_leaf_init_tmp.pt` (verified empty = 7.7349, spire_H18 = 0.020, 0.00% blunders). Before any native γ = 0.980 training, a 500-game `fp32` probe with `tb_g980_grounded_r1` immediately jumped to **550,036 ± 3,266 | 97.00% Goal | 69.94% TRT | 986,536 Adjusted**, confirming `tb_g980_grounded_r1` was healthy and previously masked only by `mixedclean_g980_g1`'s spire (clean_H16 = +2.93, spire_H18 = +2.49 from unguarded noisy playout TSV rows).
2. **Native 7.85-scale exact 2-ply harvest + 0-hole clean pool (`task-1491`, 29.7 min):** Harvested 100% native `tb_g980_grounded_r1` datasets (`bf16`, 55.9–56.7k boards/s across 97.7M boards): `val_clean_2ply_g980g1.bin` (2.5k dec, meanCont = 5.6507, maxCont = 8.2344), `train_danger_2ply_g980g1_4k.bin` (4k dec, meanCont = 0.2032), `train_g980g1_2ply_16k.bin` (6k relabel + 10k live = 16k dec, 360,108 moves, meanCont = 5.7606 live, maxCont = 8.0152), `val_g980g1_2ply_2k.bin` (2k disjoint live val, meanCont = 5.7295), and `clean_tb_g980g1_0h.bin` (3,244,386 strictly val-disjoint 0-hole boards from `tb_g980_grounded_r1`).
3. **Training, audit, and frontier alignment of `conv_row_M_universal_g980_v3.pt` (`task-1511` + `task-1527`, 23.4 min):**
   - Trained 14 epochs warm from `conv_row_M_g980g1_leaf_init_tmp.pt` (batch 128, lr 5e-4, 350k/epoch 0-hole TB at weight 2.0, `bf16`, 15.2 min).
   - **Audit (`fp32`, all gates PASS):**
     - `val_dig` (2k exact 2-ply): Q-regret **0.0048** (T1 0.0032 / T2 0.0026 / T3 0.0086), **Top-1 = 89.75%**, **0.00% blunders > 0.5**, MAE 0.0659, bias −0.0173, Messy p95 +0.1311.
     - `val_clean`: 0-hole in-TB (n = 6,313) **MAE = 0.0504** (bias −0.0171, p95 +0.0957); 0-hole out-of-TB (n = 3,132) MAE = 0.0610 (bias −0.0479, p95 +0.0448); terminal MAE = 0.0071.
     - OOD (`OOD_PASS = 1`): empty = 7.729 (−0.118 below `tb_g980_grounded_r1` 7.8471), H14 = 0.107, H16 = −0.004, H18 = −0.007, 3-hole H10 = 1.620, 3-hole H12 = 0.456, **spire_H18 = 0.066**.
     - Safe margin floor: min_safe = max(3 × 0.0504, 0.1311, 0.0448, 0.15) = 0.1512.
   - **1% (50k-board) frontier probe:** 1,884 TB/s (59.2k boards/s), maxBestOut = 7.7867 < 7.8471 even at margin 0.150, zero overflows — cleared the gate for a single 5M spatial re-solve.
   - **500-game standalone zero-TB (`fp32`, seed 30,000,000):** **540,005 ± 2,858** (median 544,160) | **97.40% Goal** | 67.85% TRT | empG 8.5030 | 978,305 Adjusted (compared to Master-distilled Round-3 `conv_row_M_universal_v1` at 543,323 / 98.00% Goal / 984,323 Adjusted).
4. **5M Spatial Re-Solve & Paired 2,000-Game 1-Ply + 500-Game Exact 2-Ply ALL Shootout (`task-1534` + `task-1550` + `task-1555` + `task-1572`, 108.9 min total):**
   - Full 5M `prescore_nnb_bestout` (`--all7 --bf16 --top-k=5 --chunk=32768`, 47.9 min, 1,740 TB/s, 154.41M boards, zero overflows across margins 0.15–0.40).
   - Four safe-margin solves (`tb_spatial_g980_v3_m{400,300,250,200}`, 8.6 min total): all 4 converged cleanly (residual ≤ 1.01e-6), **0-hole `maxVBoard`** (H = 8–9), **Soft-MC (4,000 games) z = 0.67–1.17 PASS**, and healthy steps = 43.85–45.11 (up from `tb_g980_grounded_r1`'s 41.10):
     - `m400`: E[V(0)] = 7.6621, maxV = 8.0868, Soft-MC z = 0.67, steps = 45.11
     - `m300`: E[V(0)] = 7.7422, maxV = 8.1574, Soft-MC z = 1.17, steps = 44.29
     - `m250`: E[V(0)] = 7.7823, maxV = 8.1929, Soft-MC z = 1.15, steps = 44.18
     - `m200`: E[V(0)] = 7.8225, maxV = 8.2284, Soft-MC z = 0.95, steps = 43.85

| Arm (1-Ply Full-Hybrid `fp32`, 2,000 games, seed 30,000,000, margin 0.05, no `mixedpolish`) | TB E[V(0)] | Score ± SE | Median | Goal% | TRT | TB Hit | `allOut` | avgMaxH | Adjusted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: γ = 0.975 `tb_g975r5` + `conv_row_M_universal_v1`* | *6.519* | *555,184 ± 1,490* | *561,260* | *97.85%* | *70.15%* | *82.57%* | — | *7.95* | *995,509* |
| *Ref: γ = 0.975 `tb_spatial_v1_m250` + `conv_row_M_universal_v1`* | *6.464* | ***556,773 ± 1,631*** | ***564,680*** | *97.40%* | ***70.72%*** | *80.67%* | — | *8.03* | *995,073* |
| γ = 0.980 `tb_g980_grounded_r1` + `conv_row_M_universal_g980_v3` | 7.847 | 552,937 ± 1,512 | 560,880 | 97.60% | 69.98% | 85.46% | 13.29% | 7.88 | 992,137 |
| γ = 0.980 `tb_spatial_g980_v3_m300` + `conv_row_M_universal_g980_v3` | 7.742 | 552,894 ± 1,425 | 559,740 | 98.20% | 69.70% | 81.84% | 14.75% | 7.95 | 994,794 |
| **γ = 0.980 `tb_spatial_g980_v3_m250` + `conv_row_M_universal_g980_v3`** | **7.782** | **556,555 ± 1,410** | **562,400** | **98.35%** | **70.29%** | **84.49%** | **13.30%** | **7.89** | **999,130** |
| γ = 0.980 `tb_spatial_g980_v3_m200` + `conv_row_M_universal_g980_v3` | 7.823 | 553,038 ± 1,550 | 561,260 | 97.80% | 70.00% | **85.58%** | 12.97% | 7.89 | 993,138 |

| Arm (500-Game Exact 2-Ply ALL `fp32`, seed 30,000,000, `ply2k = 99`, margin 0.05, no `mixedpolish`) | Score ± SE | Median | Goal% (Topouts) | TRT | TB Hit | `allOut` | avgMaxH | Adjusted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: γ = 0.975 `tb_g975r5` + `conv_row_M_universal_v1`* | *565,505 ± 2,467* | *575,320* | *98.60% (7)* | *71.35%* | *83.88%* | *14.39%* | *7.88* | *1,009,205* |
| *Ref: γ = 0.975 `tb_spatial_v1_m250` + `conv_row_M_universal_v1`* | ***566,062 ± 2,798*** | *574,940* | *98.00% (10)* | ***71.83%*** | *81.76%* | *15.31%* | *7.96* | *1,007,062* |
| **γ = 0.980 `tb_spatial_g980_v3_m250` + `conv_row_M_universal_g980_v3`** | **564,092 ± 2,434** | **576,460** | **99.20% (4)** | **71.11%** | **85.25%** | **12.50%** | **7.86** | **1,010,492** |

**Key Takeaways from Phase 9:**
1. **γ = 0.980 resolved the spatial TB survival trade-off cleanly:** Compared to γ = 0.975 `tb_spatial_v1_m250`, `tb_spatial_g980_v3_m250` lifted 1-ply Goal by **+0.95pp (97.40% → 98.35%, cutting topouts from 52 → 33 in 2,000 games)** while keeping 1-ply mean score statistically tied (**556,555** vs. 556,773) and lifting 1-ply Adjusted by **+4,057** (**999,130** vs. 995,073; +3,621 over `tb_g975r5`).
2. **Exact 2-ply ALL confirmed the same trade-off:** `tb_spatial_g980_v3_m250` hit **99.20% Goal (only 4 topouts in 500 games)**, **576,460 Median**, **85.25% TB Hit** (12.50% `allOut`, making 2-ply ~23% faster than γ = 0.975 `tb_spatial_v1_m250`), and **1,010,492 Adjusted** (+1,287 over `tb_g975r5`, +3,430 over `tb_spatial_v1_m250`), trading ~0.72pp TRT (~1.97k raw score, ~0.5 SE) for 60% fewer topouts.
3. **Still has unharvested headroom:** `conv_row_M_universal_g980_v3` is only a Round-1 2-ply (16k decisions) 671k net — it has not yet received a 2.04M Master distillation (`conv_row_L`) or a Round-2 2-ply self-distillation pass (which lifted γ = 0.975 standalone from ~536k → 543k), nor has the 5M state set been refreshed on-policy for γ = 0.980.
4. **Durable process lesson:** Never climb > 0.5 Teq upward across γ regimes via 50-minute spatial prescores — ground the target γ's base TB to equilibrium first in fast C++ Imitation-Rank PPI (~35 min), then run one clean spatial harvest + train + re-solve pass.

#### Phase 9 Checklist
- [x] Patch dynamic `gamma`, `discountMode`, `level`, `gravity`, and root+child `afterRows` exclusion across `crn_dig_harvester.cpp`, `extract_clean_ood_srdigt02.cpp`, `nnb_r2_2ply_harvester.cpp`, `nnb_batched_bench.cpp`, `merge_srdigt02.py`, `train_eval.py`, and `audit_spatial_net.py`.
- [x] Complete 3 parallel pre-launch reviews + 1 fresh redesign audit and resolve all HIGH/MEDIUM findings.
- [x] Run `run_g980_spatial.sh` Pass-1 + Pass-2 (`task-1293` + `task-1338`), diagnose cold-net undertraining + `m = 0.40` margin-drag confound, and harden `audit_spatial_net.py` with dig-collapse + blunder gates.
- [x] Run Stage A warm-start re-train (`conv_row_M_universal_g980_v2`, `task-1370` + `task-1375`) and halt cleanly before Pass-2 prescore on frontier-alignment gates; confirm `tb_g980_r1_m250` hits 98.80% 1-ply Goal (`empG = 8.57`) but is held at 67.8% TRT by depressed `E = 6.792`.
- [x] Converge native γ = 0.980 base TB to equilibrium via Imitation-Rank PPI grounding (`tb_g980_grounded_r1.nnb.tb.bin`: E[V(0)] = 7.8471, z = 0.39 PASS, steps = 41.10, post-solve stick gap +0.31 to +0.54 across H0–H12).
- [x] Run a single matched spatial pass on grounded `tb_g980_grounded_r1.nnb.tb.bin`: harvested native 7.85-scale 2-ply + 3.24M 0-hole pool, trained/audited `conv_row_M_universal_g980_v3.pt` (Top-1 = 89.75%, 0-hole in-TB MAE = 0.0504, `OOD_PASS = 1`), re-solved `tb_spatial_g980_v3_m{400,300,250,200}`, and benchmarked paired 2,000-game 1-ply (**556,555 / 98.35% Goal / 999,130 Adj**) + 500-game exact 2-ply ALL (**564,092 / 99.20% Goal / 1,010,492 Adj**) vs. γ = 0.975.
- [x] **Section 9.3 — Round-2 30k Polish + 2.04M Master → 671k Student Distillation (`task-1604`..`task-1641`, 121.9 min total):**
  - Harvested 30k Round-2 native 2-ply decisions (`train_g980r2_2ply_30k.bin`, 8k relabel + 22k live) + 4k danger + 2.5k clean val + 2k dig val + 3.24M 0-hole clean TB (`clean_tb_g980r2_0h.bin`) on `tb_spatial_g980_v3_m250` using `conv_row_M_universal_g980_v3` as leaf (58.7 min).
  - Trained 2.04M Master `conv_row_L_universal_g980_v1.pt` (10 ep warm from 1.1938× head-scaled `L_universal_v1`, 29.5 min): Round-2 val T3 Q-regret 0.0064, 0-hole in-TB MAE **0.0441**, `out_0h` p95 +0.0116, `spire_H18 = 0.020`, `OOD_PASS = 1`.
  - Distilled 7-head `fp32` into 671k `conv_row_M_universal_g980_v4.pt` (10 ep warm from `g980_v3`, 25.8 min): Round-2 val Q-regret **0.0047** (T3 **0.0049** vs. `v3`'s 0.0061), **0.00% blunders**, MAE **0.0606** (bias −0.0025), 0-hole in-TB MAE **0.0460** (bias −0.0022), `out_0h` bias **−0.0595** (p95 +0.0200), `empty = 7.667`, `spire_H18 = 0.035`, `OOD_PASS = 1`.
  - **Benchmarks (`fp32`, seed 30,000,000):**
    - **500-game standalone zero-TB:** **540,117 ± 2,847 (med 546,060) | 98.40% Goal (only 8 topouts/500g — highest standalone Goal recorded, +1.00pp over `v3` and +0.40pp over γ = 0.975 `v1`) | 67.79% TRT | empG 8.5289 (+0.026) | 982,917 Adjusted (+4,612 over `v3`)**.
    - **2,000-game 1-ply full-hybrid (`tb_spatial_g980_v3_m250`, `out-margin = 0.05`):** 552,755 ± 1,384 (med 559,360) | 97.90% Goal | 69.73% TRT | 85.52% Hit | 12.88% `allOut` | 993,305 Adjusted (−3,800 score / −5,825 Adjusted vs. `v3` at `m = 0.05`).
  - **Root-Cause Diagnosis (Double-Pessimism & Margin-Drift Ratchet):** `v4` is clearly stronger standalone (+1.00pp Goal, +4,612 Adjusted), but training on `tb_spatial_g980_v3_m250` (whose E[V(0)] = 7.782 sits −0.065 below `tb_g980_grounded_r1` = 7.847) pulled `v4`'s 1% frontier down by −0.066 (`meanBestOut(m = 0.25) = 7.1841` vs. `v3`'s 7.2502) and left `out_0h` bias = −0.060. Pairing `out_0h` bias −0.060 with runtime `--out-margin = 0.05` created a −0.11 Teq exit cliff (pushing Hit up 84.49% → 85.52% and dropping TRT 70.29% → 69.73%), whereas `v3`'s +0.051 clean offset canceled the 0.05 runtime margin cleanly. **Actionable takeaway:** Do NOT re-solve the 5M TB at `m = 0.25` from `v4` (that would ratchet E[V(0)] down another ~0.06); instead test `v4` at runtime `--out-margin = 0.00` (and 500-game exact 2-ply ALL) against `v3`, and keep `tb_spatial_g980_v3_m250 + conv_row_M_universal_g980_v3` as current 1-ply full-hybrid champion pending that check.
- [ ] Optional next: test `conv_row_M_universal_g980_v4` at `--out-margin = 0.00` (6 min 1-ply + 34 min 2-ply), and/or untouched `seed = 700,000` holdout confirmation between γ = 0.975 and γ = 0.980.
- [ ] Port winning universal spatial student to zero-dependency C++ Accelerate/NEON for live play and fast native `solve_20row`.
