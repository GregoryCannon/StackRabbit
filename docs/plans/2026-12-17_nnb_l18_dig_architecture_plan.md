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

**Clear Path Beyond 552.4k → 560k+ (Next Session):**
1. **Round-2 Bootstrapping (stronger teacher/walker):** Use `conv_row_tx_crn_warm` itself (whose 2-ply already reaches **558.7k / 574.2k median / 71.12% TRT / 995.2k Adj**) to generate Round-2 teacher labels (either 2-ply `conv_row_tx` Bellman targets or MPS-batched CRN rollouts walked by `conv_row_tx`).
2. **Unify clean + dig & re-solve the TB:** Mix clean in-TB boards with deep dig labels so a single spatial net can serve as a grounded `solve_20row` boundary (eliminating `tb_g975r5`'s −0.85 Teq depression and fixing the ply-2 mixed IN/OUT cash-out drag).
3. **Speed / C++ deployment:** Once the accuracy ceiling settles, map the size-vs-accuracy Pareto curve for `conv_row_tx` (currently 12.5M MACs / 43k boards/s batched on M5 MPS) for live play and `solve_20row`.
