# 10 Hz NNB 18 → 29: Row+Column Network Shrink & 3-Way Deep-Search Plan

**Date:** 2026-12-27  
**Status:** Completed — Phase 4 3-way shootout complete; MCTS selected and handed off to [completed_2026-12-27_mcts_expert_iteration_plan.md](completed_2026-12-27_mcts_expert_iteration_plan.md)  
**Regime:** Pure neural-network 10 Hz No-Next-Box (NNB) NES Tetris, Level 18 → Level 29 killscreen (lines 0 → 230, zero tablebases)  
**Target:** Push pure neural-network 10 Hz NNB 18 → 29 past **1,100,000+** average score (rival benchmark recently crossed 1.1M via deeper runtime search)  
**Shared Terminology:** Common NES Tetris, tablebase, neural network, and evaluation terms are defined in [shared_glossary.md](../shared_glossary.md).  
**Related Plans:** Predecessor pure-NN exploration and unified champion training live in [2026-12-24_nn_only_l18_plan.md](2026-12-24_nn_only_l18_plan.md); earlier spatial-architecture and tablebase comparisons live in [2026-12-17_nnb_l18_dig_architecture_plan.md](2026-12-17_nnb_l18_dig_architecture_plan.md).

### Project-Specific Glossary

- **CRN (Common Random Numbers):** Evaluating multiple candidate moves against the exact same pre-sampled future piece sequences so piece-RNG variance cancels out when comparing candidates.
- **HL-Gauss (Histogram Loss with Gaussian targets):** Distributional scalar value head that predicts a probability distribution over discrete value bins (e.g., 128 or 256 bins) and outputs its expected value.
- **MCTS (Monte Carlo Tree Search):** Best-first simulation-based tree search that selectively expands promising branches while maintaining value estimates and visit counts at internal nodes.
- **MPS (Metal Performance Shaders):** Apple Silicon GPU backend used by PyTorch on this M4 Pro workstation.
- **PUCT (Predictor Upper Confidence Bound for Trees):** Selection rule balancing estimated action quality against an exploration bonus weighted by a prior policy and inversely by visit count.
- **Teq (Level-18 Tetris equivalents):** Score normalized by one Level-18 Tetris (22,800 points; 1,000,000 points ≈ 43.86 Teq).

---

## 1. Strategic Context & Why This Direction

### 1.1 Verified Starting Baselines (`seed = 91,000,000`, 300 Paired Games, `2ply_k5`)

Three-way paired 300-game evaluation on identical piece sequences established our clean starting point:

| Agent | Architecture & Params | 300g Mean ± SE | Median | Surv 130 | Surv 230 | Paired Delta vs. Unified | OOD 28-Probe Worst Error |
|---|---|---:|---:|---:|---:|---:|---:|
| **Unified Champion (`u230_ei2`)** | Single `rc_m` (256-bin HL-Gauss, 1.08M) | **1,082,367 ± 6,796** | **1,097,450** | 99.3% | 84.0% | baseline | **≤ 0.05 Teq (28/28)** |
| OG Stitched Pair | Two `rc_m` (`l18_v2diff_v3` + `l19_prog_v2diff`) | 1,083,545 ± 5,967 | 1,092,410 | 99.7% | 85.3% | +1,178 ± 8,006 (+0.15σ) | 17.95 / 9.37 Teq |
| Dec 26 MoE Pair | Two `rc_m` (`L18_EI2` + `L19_EI2`) | 1,078,313 ± 7,274 | 1,097,840 | 99.3% | 79.7% | −4,053 ± 8,585 (−0.47σ) | 0.73 / 3.48 Teq |

Reference paired slices of `u230_ei2` on `seed = 91,000,000` (`2ply_k5`, `batch_games = 150`):
- **Batch 1 (games 0–149, 150g):** 1,076,609 ± 11,302 (OG Pair: 1,079,539 ± 7,322)
- **First 100 games (games 0–99, 100g):** 1,068,015 ± 16,027 (OG Pair: 1,075,374 ± 8,802)
- **Untouched held-out confirmation seed:** `seed = 700,000` (strictly reserved until final ship confirmation).

**Base Champion:** `experimental/tabula_rasa_pilot/runs/u230_ei2_rc_m_v2diff_anc_w008/best_ema.pt` is our sole base champion — statistically tied with the OG Stitched Pair unconditionally, zero seam complexity, and spotless 28/28 out-of-distribution calibration.

### 1.2 Why Shrink + Deep Search (and What We Explicitly Ruled Out)

1. **1-ply RL and offline 2-ply distillation on 1M `rc_m` hit diminishing returns at `2ply_k5`.** The Dec 26 MoE upgrade improved both specialists at 1-ply (+6.8k on Level 18, +11.4k on Level 19+), yet produced 0k to −4k at `2ply_k5`. Offline distillation compresses 1-ply toward its 2-ply teacher without surpassing the teacher, and `rc_m` appears to be near its ~0.14–0.20 Teq function-approximation residual.
2. **We are not capacity-constrained, so growing the network is the wrong axis.** A single 1.08M `rc_m` network matched two dedicated 1.08M specialists (2.16M combined) across the entire 0 → 230 game. Rather than making the network larger and slower, shrinking the Row+Column Transformer unlocks 2×–5× higher evaluation throughput for substantially deeper runtime search.
3. **Why we keep both row and column tokens (and skip a tiny C++ MLP repeat).** Prior work (`leafValue_1`) already proved that deep search on a tiny C++ MLP reaches ~1,079k. Here we specifically want to preserve the superior spatial inductive bias of `ConvRowTransformer` with both row and column tokens (`use_col_tokens=True`) while trimming unnecessary parameter and head bloat.
4. **Why we search uniformly on every move (including clean low stacks).** Tablebase experiments previously proved that +16.5k to +20k of scoring power lives on clean-stack precision (knowing exact well-building, burn timing, and piece-dependency tradeoffs before holes appear). Skipping deep search on clean stacks leaves a large share of the theoretical gain on the table.
5. **Why we ruled out soft-boundary tablebases with `u230_ei2`.** Three quantitative barriers block that route: (a) `u230_ei2` carries a severe on-policy TD-vs-greedy value gap (−7.7 Teq at line 0, −4.3 Teq at line 130, −0.85 Teq at line 190), which creates a large downward boundary cliff inside exact Bellman backups; (b) finite-horizon MPS prescoring across 30–230 line slices would cost 22 hours to 7 days; and (c) our grounded 5M stationary spatial tablebase on Level 18 (564.1k exact 2-ply ALL) already trailed pure NN `u230_ei2` (577.8k) on Level 18.
6. **Why we test a big, matched-compute deep-search treatment.** Earlier 2-ply vs. pruned 3-ply tests differed by too little compute to separate cleanly from Monte Carlo noise. Scaling to **~12k–15k neural-network evaluations per move** (~15× `2ply_k5`, corresponding to 3×–4× faster student × ~4×–5× runtime budget) ensures we do not write off deep search prematurely.

---

## 2. Core Technical Design

### 2.1 Shrink-vs-Depth Tradeoff & Architectural Bottlenecks

In `experimental/dig_arch_lab/models.py`, `ConvRowTransformer` currently has two structural bottlenecks that bloat small configurations:
- **Hardcoded stem floor:** `mid_channels = max(24, stem_channels * 3 // 4)` prevents `stem_channels < 24` from shrinking the first convolution layer.
- **389k-parameter fixed readout head:** `row_down` (`d_model → 32`), `fc` (`n_tokens × 32 → 128`), and 256-bin × 7-piece `HlGaussNnbHead` consume ~389k parameters regardless of trunk size.

Phase 1 profiles actual M4 Pro MPS `fp32` batched throughput (`batch = 4096` and `batch = 1024`, including `BoardFeatureExtractor` and host-device transfer overhead) across smaller Row+Column Transformer trunks (`rc_s`, `rc_xs`, `rc_nano`, plus depth `L = 2` vs `L = 3` and readout head variants: 256-bin HL-Gauss, 128-bin HL-Gauss, and scalar `FactoredNnbHead`). Any edits to `ConvRowTransformer` must preserve 100% backwards compatibility with all existing `rc_m` checkpoints.

### 2.2 Cold Distillation Dataset (Zero Harvest Recompute)

Phase 2 distills the top 2–3 speed-Pareto Row+Column students cold directly from existing validated artifacts on disk:
- **Teacher 2-ply harvest:** `experimental/tabula_rasa_pilot/runs/u230_ei2_rc_m/harvest_u230_ei2_450g.npz` (450 games: 300 clean + 150 danger, 1,251,809 boards, 233,893 decisions).
- **Out-of-distribution anchor:** `experimental/tabula_rasa_pilot/runs/u230_ei1_rc_m_c0/anchor_u230_2500b_l18m56_l19m28_k16.npz` (3,440 boards: 2,500 organic danger-burst boards at L18 M = 56 / L19+ M = 28 plus 940 dead candidates).
- **Objective:** Direct Sibling-Difference Huber loss (`V2_diff`, `--diff-weight 2.0 --diff-delta 0.05`) + absolute 7-head value loss + OOD anchor supervision (`--anchor-weight 0.08`, `--anchor-batch 32`), keeping identical data and split hygiene across all student sizes so accuracy vs. speed is strictly apples-to-apples.

### 2.3 Three Deep-Search Algorithms for the Equal-Compute Shootout

All three engines run **uniformly on every move** (clean and messy stacks alike) inside `benchmark_stitched_18to29.py`, saving full 23-milestone `.npz` telemetry (every 10 lines from 10 → 230, line-clear distributions, and handoff snapshots) for deep post-hoc slicing:

1. **Uniform Expectimax (Pruned 3-Ply / 4-Ply):** Uses existing `experimental/tabula_rasa_pilot/deep_search.py` with `selective_gap_2ply = 0.0` (100% uniform expansion), exact C++ `tr_expand_boards_all7_ex` + `tr_dedup_boards` bit-identical board deduplication, and exact NES piece-transition reductions (`tr_env_reduce_2ply`). Budget matched via `(k1, k1_deep, k2, k3)` to ~12k–15k unique neural evaluations per move.
2. **Exact-Root + Deep CRN Rollouts:** Evaluates top `K` root placements by running exact 7-piece stratified (`M = 7 × r` rollouts per candidate, matching NES transition probabilities on ply 2) deep greedy rollouts of horizon `D = 6..10` using Common Random Numbers across all `K` candidates at a decision, terminating in the student's 7-head value function. Batched synchronously across 100–150 concurrent games so MPS receives full ~3,000–4,200-board batches.
3. **C++ Batched Expectimax Chance MCTS:** Compact C++ tree engine (loaded via `ctypes` alongside `selfplay_env.cpp`) built around four NES-Tetris-specific design pillars:
   - **7-Head Chance Initialization:** Expanding a decision node evaluates all legal afterstates once to get their 7-piece value vectors `V(b', q)` and initializes all 7 chance edges immediately with zero wasted rollout simulations.
   - **Quasi-Stratified Chance Descent:** At chance nodes, pick the next piece deterministically via `argmax_p pi_NES(p | prev) / (1 + n_p)` instead of i.i.d. sampling, eliminating piece-frequency sampling noise inside the tree.
   - **Scale-Normalized PUCT + Softmax-Q Prior:** At decision nodes, normalize child `Q` values by the local spread `(Q_max − Q_min + eps)` (so exploration does not collapse against a ~40 Teq baseline) and use a softmax over 1-ply `Q` values at temperature `T_P` as the PUCT prior.
   - **Exact Chance Backup + Calibrated Decision Backup:** Chance nodes back up exact `sum_p pi_NES(p | prev) * V_p`; decision nodes support both exact `max` and visit-weighted mean backup (calibrated on a 30-game pilot alongside `c_puct` and `T_P`). Multi-game lockstep expansion across 100–150 concurrent games sends 1 leaf per game per iteration (~28 legal children × 120 games ≈ 3,360 boards/MPS call) with **zero virtual-loss staleness**.

### 2.4 Gate & Autonomy Philosophy

- **Hard halts only on fatal errors:** Corrupted/NaN artifacts, catastrophic out-of-distribution blowups (spire/dead-stack error > 2.0 Teq), or survival collapse. Log mild threshold deviations as soft warnings rather than discarding hours of compute.
- **Unconditional paired metrics only:** All verdicts are decided on unconditional paired full-game mean score (with mechanism diagnostics like survival-to-130/230, Level 18 score, Level 200–230 score, and Tetris rate). Never promote an arm on survivorship-biased conditional averages.

---

## 3. Execution Phases & Checklists

### Phase 1 — M4 Pro MPS Speed Micro-Probe (Zero Training)

Measure true end-to-end `fp32` MPS throughput (including `BoardFeatureExtractor.extract_planes3`, host-to-device transfer, forward pass, and device-to-host sync) across candidate Row+Column Transformer shrinks to locate the MPS kernel-launch floor before writing any production model code.

- [x] Create living plan doc `docs/plans/2026-12-27_nn_shrink_and_deep_search_plan.md`
- [x] Run 30-second MPS speed micro-probe (`probe_rc_speed.py`) across `rc_m`, `rc_s`, `rc_xs`, `rc_nano`, `rc_pico`, depth `L = 2` vs `L = 3`, and 256-bin / 128-bin / scalar heads at `batch = 4096` and `batch = 1024`
- [x] Record exact params, boards/sec, speedup vs. `rc_m`, and `BoardFeatureExtractor` overhead share below and in [time_estimation.md](../time_estimation.md)
- [x] **Decision Gate 1:** Select the top 3 Metal-aligned speed-Pareto Row+Column student architectures (`rc_xs3`, `rc_xs2`, `rc_pico`) for Phase 2 distillation

#### Phase 1 Results (M4 Pro MPS, End-to-End `build_raw_inputs` + Forward + `.cpu().numpy()`)

1. **Irreducible input-extraction overhead is negligible:** `BoardFeatureExtractor.extract_planes3` + H2D transfer + MPS sync takes **1.98 ms** at batch 4096 (**2,071k boards/s ceiling**) and **1.48 ms** at batch 1024 (**694k boards/s ceiling**).
2. **HL-Gauss distributional head costs little on MPS:** Switching `rc_m`, `rc_s`, or `rc_nano` from 256-bin HL-Gauss → 128-bin HL-Gauss → scalar `FactoredNnbHead` gave **0% speedup** in fp32 (on tiny `rc_xs2` / `rc_pico` fp32, scalar saved +22.7% / +16.4%, while in fp16 128-bin vs. 256-bin differed by < 2% on `rc_xs` and 128-bin saved +23% on `rc_pico` at batch 6144 due to logits buffer size). Keeping HL-Gauss preserves distributional calibration and requires zero loss-function rewrite in `distill_2ply.py`.
3. **Fused Conv+BN fp16 trunk + fp32 HL-Gauss head (`enable_fp16_trunk_inference()`) delivers +26% to +48% free inference speedup with negligible error:** Folding `Conv2d + BatchNorm2d` in fp32 before converting trunk weights to fp16 (leaving `self.head` untouched in original fp32) eliminates both fp16 BatchNorm subnormal `eps` risk and two stem GPU kernel launches. Verified directly on champion `u230_ei2`: **max absolute error < 0.0002 Teq** (~4 NES points out of 1,082k). PyTorch `torch.autocast("mps", dtype=torch.float16)` gave 0% speedup (or slowed small models down) due to cast overhead.
4. **Metal 16-wide SIMD alignment (d_model ∈ {32, 64}, head_dim ≥ 16, stem = 16) creates sharp Pareto cliffs:** Non-power-of-2 widths (d = 80, d = 48) and head_dim = 8 (d = 32, nhead = 4) are strictly Pareto-dominated (`rc_pico` with nhead = 2, head_dim = 16 runs **+35% faster** than nhead = 4, head_dim = 8 at the exact same 112k parameter count).

**Uncontended Production `ConvRowTransformer` Throughput (Fused Conv+BN `fp16_trunk`, Verified on Exact Classes):**

| Model | Architecture (stem/mid, d, h, ffn, L, rd, fc, bins) | Params | B = 4096 fp32 | B = 4096 fp16 trunk | vs. `rc_m` fp32 | B = 6144 fp32 | B = 6144 fp16 trunk | vs. `rc_m` fp32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rc_m` (incumbent) | 32/24, d=128, h=4, ffn=256, L=4, rd=32, fc=128, 256b | 1,077,784 | 38.1k/s | 47.9k/s | 1.26× | 37.7k/s | 49.7k/s | 1.32× |
| **`rc_xs3`** *(Tier 1)* | 16/16, d=64, h=4, ffn=128, L=3, rd=16, fc=64, 256b | **306,752** | **85.0k/s** | **116.9k/s** | **3.07×** | **95.8k/s** | **114.4k/s** | **3.04×** |
| **`rc_xs2`** *(Tier 2)* | 16/16, d=64, h=4, ffn=128, L=2, rd=16, fc=64, 256b | **273,280** | **122.3k/s** | **157.9k/s** | **4.15×** | **113.1k/s** | **151.1k/s** | **4.01×** |
| **`rc_pico`** *(Tier 3)* | 16/16, d=32, h=2, ffn=64, L=2, rd=16, fc=48, 128b | **112,208** | **204.0k/s** | **257.7k/s** | **6.77×** | **189.7k/s** | **245.8k/s** | **6.52×** |

*(Exploratory unaligned candidates ruled out in Phase 1: `rc_s` d=80 L=3 [401k, 70.0k/s fp32], `rc_s96` d=96 L=3 [484k, 64.3k/s fp32 / 77.7k/s fp16 — backup only if `rc_xs3` underfits], `rc_nano` d=48 L=2 [136k, 126.7k/s fp32 / 136.6k/s fp16 — slower than `rc_xs2` in fp16], and `rc_pico` h=4 head_dim=8 [148.9k/s fp32 — 35% slower than h=2].)*

**Gate 1 Selection for Phase 2:**
1. **`rc_xs3`** (307k params, 256-bin HL-Gauss, 3 Transformer layers, **3.04–3.07×** speedup over `rc_m` fp32 / **2.30–2.44×** over `rc_m` fp16) — highest capacity retention.
2. **`rc_xs2`** (273k params, 256-bin HL-Gauss, 2 Transformer layers, **4.01–4.15×** over `rc_m` fp32 / **3.04–3.30×** over `rc_m` fp16) — main compute-vs-capacity sweet spot (~155k boards/s → 15k evals/move in ~97 ms/move).
3. **`rc_pico`** (112k params, 128-bin HL-Gauss, 16-ch conv stem + 2 layers d=32, nhead=2, **6.52–6.77×** over `rc_m` fp32 / **4.95–5.38×** over `rc_m` fp16) — ultra-fast lower bound (~250k boards/s → 15k evals/move in ~60 ms/move).

---

### Phase 2 — Distillation Pareto Curve (Speed vs. Accuracy)

Distill the selected Row+Column students cold from `harvest_u230_ei2_450g.npz` + `anchor_u230_2500b_l18m56_l19m28_k16.npz` using `V2_diff`, and map the exact `(throughput, 1-ply, 2ply_k5, OOD)` Pareto frontier against `u230_ei2`.

- [x] Wire selected student sizes (`rc_xs3`, `rc_xs2`, `rc_pico` + fused Conv+BN `enable_fp16_trunk_inference()`) cleanly into `experimental/dig_arch_lab/models.py`, `train_pilot.py`, `distill_2ply.py`, and `benchmark_stitched_18to29.py` with 100% backwards compatibility for existing `rc_m` checkpoints
- [x] Add targeted unit tests (`test_shrunk_rc_models.py`, `test_benchmark_prefix.py`) covering new model sizes, fused Conv+BN fp16 parity, checkpoint round-trip loading, `--compare-npz` prefix guards, and backwards compatibility
- [x] Complete mandatory 3-reviewer code gate (**Logic**, **Perf & DAG**, **Readability & Script**) plus fresh independent re-audit on all Phase 2 fixes — all HIGH and MEDIUM findings resolved and verified
- [x] Time uncontended 1-epoch slices on MPS before launching full distillation runs (Rule 5: `rc_xs3` 63.6s/ep [24.1 ms/opt], `rc_xs2` 51.5s/ep [19.5 ms/opt], `rc_pico` 42.4s/ep [16.1 ms/opt]; single-point Phase 2 ETA = **75.3 min** [47.4m Stage A + 27.9m Stage B/C])
- [x] Distill top 3 speed-Pareto students cold on `harvest_u230_ei2_450g.npz` + OOD anchor (16 epochs, lr = 4e-4 → 2e-5)
- [x] Benchmark each student on: (a) 28-probe OOD stress suite, (b) 500-game 1-ply evaluation, and (c) paired 150-game `2ply_k5` (`seed = 91,000,000` Batch 1 vs. `u230_ei2` 1,076,609)
- [x] Record Pareto table & scoreboard entries in [time_estimation.md](../time_estimation.md)
- [x] **Decision Gate 2:** Selected **`rc_xs2`** (273k params, 3.94× faster at 153.9k b/s, 1,077.8k paired 150g `2ply_k5`, 100% L18 survival, 1,094.0k median) as primary Phase 3/4 leaf evaluator (`rc_xs3` kept as compatible drop-in backup).

#### Phase 2 Results (Complete — 3-Student Pareto Frontier vs. `u230_ei2`)

| Model | Params | `val_v7` | `val_reg` | 28-Probe Worst (Non-`sp1` Worst) | Val `fp16` `p99` / Top-1 | 500g 1-Ply (`seed = 91M`) | 150g Paired `2ply_k5` (`--fp16-trunk`) | Paired Delta vs. `u230_ei2` (1,076,609) | `ms/mv` (Speedup vs. `u230` fp32) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `u230_ei2` (`rc_m` ref) | 1,077,784 | 0.2040 | 0.00434 | ≤ 0.05 (≤ 0.05) | 0.0126 / — | 1,013,232 ± 7,377 (72.6% surv) | 1,076,609 ± 11,302 *(fp32)* | baseline | 20.77 ms/mv (1.00×) |
| **`rc_xs3`** (3L, d=64, 256b) | **306,752** | **0.2231** | **0.00729** | 0.572 (`L65:sp1`) / **0.383** | 0.0138 / 99.48% | 998,047 ± 6,866 *(fp16: 1,008,692)* | **1,083,942 ± 6,691** (100% surv130, 75.3% surv230) | **+7,333 ± 12,121 (+0.60σ)** | **6.89 ms/mv (3.01×)** |
| **`rc_xs2`** (2L, d=64, 256b) | **273,280** | **0.2261** | **0.00799** | 2.689 (`L65:sp1`) / **0.734** | 0.0136 / 99.74% | **1,006,208 ± 6,996** (69.6% surv, 1,034.4k med) | **1,077,771 ± 7,852** (100% surv130, 73.3% surv230, 1,094.0k med) | **+1,162 ± 12,749 (+0.09σ)** | **5.27 ms/mv (3.94×)** |
| **`rc_pico`** (2L, d=32, 128b) | **112,208** | 0.2340 | 0.00876 | 5.155 (`L65:sp1`) / 1.249 | 0.0134 / 99.48% | 962,054 ± 9,409 (58.2% surv, 1,017.0k med) | **1,041,688 ± 10,415** (99.3% surv130, 66.0% surv230) | **−34,921 ± 14,822 (−2.36σ)** | **3.33 ms/mv (6.24×)** |

**Phase 2 Key Findings:**
1. **Clean Pareto knee at `d = 64`:** Both **`rc_xs3`** (307k, 3.01× faster) and **`rc_xs2`** (273k, 3.94× faster) sit on the **zero-loss plateau** vs. 1.08M `u230_ei2` at `2ply_k5` (+7.3k and +1.2k paired, 100.0% [150/150] L18 survival on both, zero topouts before Level 23/24).
2. **Capacity cliff cleanly located at `d = 32` (`rc_pico`):** Shrinking to 112k / d = 32 pushes speed to **243.3k uniq boards/s** (6.24× faster, 3.33 ms/mv), but drops −51k at 1-ply and −34.9k (−2.36σ) at `2ply_k5` (L18 −16.4k, TRT 65.4% vs. 67.8%).
3. **Zero-loss `fp16_trunk` live-play validation:** Confirmed on `rc_xs3` 500g paired 1-ply (+10.6k ± 7.9k, +31.6% live speed) and 99.48%–99.74% validation top-1 agreement across all three students.
4. **Total Phase 2 compute:** 66.56 minutes actual across all 5 runs (`task-2636` 17.88m + `task-2677` 24.22m + `task-2703` 7.77m + `task-2714` 11.78m + `task-2725` 4.91m — all 5 Merits) vs. 75.3m single-point Rule-5 estimate (−11.6% overall).

---

### Phase 3 — Build, Unit-Test, Calibrate & Audit All 3 Deep-Search Engines

Implement all 3 uniform deep-search engines cleanly into the benchmark harness with identical telemetry and verified correctness.

- [x] **Engine 1 (Uniform Expectimax):** Wire `deep_search.py` (`depth = 3` and `depth = 4`, `selective_gap_2ply = 0.0`, full deduplication stats) into `benchmark_stitched_18to29.py` with full 23-milestone `.npz` telemetry
- [x] **Engine 2 (Exact-Root + Deep CRN Rollouts / Zero-Variance `49×2`):** Implemented C++ `tr_expand_boards_single_piece` + `crn_rollout_search.py` (exact 7-piece stratified ply-2 + shared CRN rollouts), plus verified zero-variance exhaustive `49×2` greedy playouts (`exp3_u --exp-k2 1`) directly in `deep_search.py`
- [x] **Engine 3 (C++ Batched Expectimax Chance MCTS):** Implemented `chance_mcts.cpp` (`libchance_mcts.dylib`, `-Wall -Wextra -Werror`) + `chance_mcts_search.py` (7-head init, unvisited-first + quasi-stratified chance descent, scale-normalized PUCT + softmax-Q prior, exact chance backup, configurable `max` vs. visit-weighted current-`actionQ` `mean` decision backup)
- [x] Pass unit tests: MCTS 7-visit exact-2ply equivalence (< 1e-5 error), CRN `D=1, r=1` exact-2ply equivalence & 1-game vs. 4-game batch invariance, Expectimax dedup parity, CLI cross-mode flag rejection, and full `tabula_rasa_pilot` unit test suite
- [x] Complete mandatory 3-reviewer code gate (**Logic**, **Perf & Scale**, **Readability & CLI**) on all Phase 3 C++ and Python search code and fix all HIGH/MEDIUM/LOW findings (re-verified via full test suite)
- [x] Run Rule-5 throughput timing (`B = 100` on `rc_xs2 --fp16-trunk`) and 30-game MCTS hyperparameter calibration pilot (`seed = 90,000,500`, `sims = 120, k_root = 12`) comparing `max` vs. `mean` backup and `c_puct` / `prior_temp`
- [x] **Decision Gate 3:** Locked matched per-move compute budgets and exact single-point ETAs for Phase 4 (`49×2` `12/8/1` ~68m → `exp3_u` `12/5/2` ~81m → `mcts` `500/k12/max/c1.0/t0.20` ~85m; total ~3.9h)

#### Phase 3 Results

**1. Rule-5 Throughput Slice (`rc_xs2`, `--fp16-trunk`, `B = 100`, 5 mid-game moves):**

| Engine Config | Batch | ms/move | Raw / Uniq Evals/move | Dedup | Throughput | 100g ETA |
|---|---:|---:|---:|---:|---:|---:|
| `exp3_u` (`6/5/2`) | 100 | 77.11 | 12,456 / 11,360 | 1.10× | 147,318 b/s | ~75.8 min |
| `exp4_u` (`5/2/1/1` = `343×3` top-2) | 100 | 95.82 | 18,986 / 14,039 | 1.35× | 146,509 b/s | ~94.2 min |
| `crn` (`k4, r2, d8`) | 100 | 73.32 | 10,414 / 9,312 | 1.12× | 127,002 b/s | ~72.1 min |
| `mcts` (`450 sims`) | 100 | 83.43 | 10,385 / 10,379 | 1.00× | 124,403 b/s | ~82.0 min |
| `mcts` (`120 sims`, cal) | 30 | 33.35 | 2,792 / 2,790 | 1.00× | 83,678 b/s | ~9.8 min (30g) |

**2. 30-Game MCTS Hyperparameter Calibration Pilot (`seed = 90,000,500`, `rc_xs2 --fp16-trunk`, `sims = 120, k_root = 12`):**

| Arm | Config (`backup / c_puct / prior_temp`) | Full Mean ± SE | Paired Delta vs. `2ply_k5` | L18 Mean | L19+ Mean | `seg_200_230` | surv230 | Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ref | `2ply_k5` (814 uniq/mv) | 1,108,848 ± 18,625 | — | 607,125 | 501,723 | 175,599 | 76.7% | 1.7m |
| **Cal 1** | **`max` / 1.25 / 0.25** | **1,098,271 ± 25,607** | −10,577 ± 27,433 | 594,199 | **504,073** | 179,779 | 80.0% | 9.7m |
| Cal 2 | `mean` / 1.25 / 0.25 | 1,060,614 ± 21,476 | −48,234 ± 28,712 | 593,218 | 467,396 | 155,372 | 76.7% | 9.7m |
| **Cal 3** | **`max` / 0.50 / 0.12** | **1,094,546 ± 16,999** | −14,302 ± 24,463 | **595,322** | 499,224 | **183,205** | **83.3%** | 9.6m |
| Cal 4 | `max` / 2.50 / 0.40 | 1,076,047 ± 24,288 | −32,801 ± 20,562 | 580,797 | 495,249 | 168,338 | 73.3% | 9.4m |

**Phase 3 Calibration Takeaways:**
- **`max` backup decisively beats `mean` backup (+37.7k):** Consistent with single-player NES Tetris being an MDP (`max` decision nodes); `mean` backup penalizes lines whenever exploration visits weaker sub-moves (TRT dropped 70.8% → 68.7%, `seg_200_230` dropped 179.8k → 155.4k).
- **Broader exploration (`c_puct = 2.5, prior_temp = 0.40`) hurts (−22.2k vs. Cal 1):** Wastes visits on dominated root moves.
- **Locked MCTS params for Phase 4 (`sims = 500, k_root = 12`):** **`backup = max, c_puct = 1.0, prior_temp = 0.20`** (midpoint between Cal 1's peak scoring/p90 and Cal 3's 83.3% survival / 93.3% reach229).

---

### Phase 4 — Equal-Compute 3-Way Deep-Search Shootout & Confirmation

Head-to-head paired evaluation of all 3 deep-search engines at matched ~10.2k–12.3k unique NN evals/move (~13–15× `2ply_k5`) uniformly on every move:

1. **Engine 1 — Uniform 3-Ply Expectimax (`exp3_u`):** `k1 = 12, k1_deep = 5, k2 = 2` (~12.3k uniq/mv, **~81 min / 100g**).
2. **Engine 2 — Zero-Variance `49×2` Exhaustive Greedy Playouts (`exp3_u --exp-k2 1`):** `k1 = 12, k1_deep = 8, k2 = 1` (~10.2k uniq/mv, **~68 min / 100g**).
3. **Engine 3 — C++ Batched Expectimax Chance MCTS (`mcts`):** `sims = 500, k_root = 12, backup = max, c_puct = 1.0, prior_temp = 0.20` (~11.5k uniq/mv, **~85 min / 100g**).

- [x] Run 100-game paired 3-way shootout (`seed = 91,000,000`, games 0–99, actual wall **3.66 hours** = 63.1m + 73.1m + 83.3m vs. 3.9h est — 3/3 Merits!) comparing against paired `u230_ei2` `2ply_k5` (1,068,015 on games 0–99) and `rc_xs2` `2ply_k5` (1,071,996 on games 0–99)
- [x] Analyze full 23-milestone `.npz` telemetry — **Chance MCTS (`sims = 500, k_root = 12, max, c = 1.0, t = 0.20`)** broke **1,102,540 ± 9,162** (**+30,544 ± 10,138 [+3.01σ]** vs. `rc_xs2` `2ply_k5`, **+34,525 [+1.95σ]** vs. `u230_ei2` `2ply_k5`, **100/100 reach200**, zero deaths before Level 26!)
- [ ] *(Handed off to [completed_2026-12-27_mcts_expert_iteration_plan.md](completed_2026-12-27_mcts_expert_iteration_plan.md))* Scale the winning engine (**Chance MCTS**) to full 300 paired games on `seed = 91,000,000` (and/or harvest 300 clean MCTS games directly on `seed = 92,000,000`)
- [ ] *(Handed off to [completed_2026-12-27_mcts_expert_iteration_plan.md](completed_2026-12-27_mcts_expert_iteration_plan.md))* Run final untouched held-out confirmation on `seed = 700,000` (300–500 paired games) against `u230_ei2` `2ply_k5`
- [x] Log all ≥ 5-minute Phase 4 100g shootout runs in [time_estimation.md](../time_estimation.md)

#### Phase 4 Results (100-Game Equal-Compute Paired Shootout, `seed = 91,000,000`, Games 0–99)

| Arm | Eval Budget (Uniq/mv) | Full Mean ± SE | Median / p90 / Max | Paired Δ vs. `rc_xs2` `2ply` | Paired Δ vs. `u230` `2ply` | L18 Mean | L19+ Cond | surv130 / reach200 / surv230 | Wall (100g) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `u230_ei2` `2ply_k5` (fp32) | 812 | 1,068,015 ± 16,027 | 1,101.1k / — / — | −3,981 | baseline | 573,556 | — | 98% / 97% / 81% | ~20.3m |
| `rc_xs2` `2ply_k5` (fp16) | 812 | 1,071,996 ± 9,822 | 1,092.8k / — / — | baseline | +3,981 | 571,911 | — | 100% / 98% / 73% | ~5.2m |
| **Arm 1: `49×2` (`12/8/1`)** | 10,231 | 1,082,317 ± 11,652 | 1,101.4k / 1,204.4k / 1,242.6k | +10,321 ± 12,807 (+0.81σ) | +14,302 ± 18,315 (+0.78σ) | 579,772 | 502,546 | 100% / 96% / 78% | 63.1m |
| **Arm 2: `exp3_u` (`12/5/2`)** | 11,934 | 1,084,211 ± 11,945 | 1,097.5k / 1,187.9k / 1,285.8k | +12,215 ± 12,834 (+0.95σ) | +16,196 ± 19,124 (+0.85σ) | 580,613 | 508,686 | 99% / 96% / 79% | 73.1m |
| **Arm 3: `mcts` (`500, max`)** | **11,349** | **1,102,540 ± 9,162** | **1,110.5k / 1,207.0k / 1,320.8k** | **+30,544 ± 10,138 (+3.01σ)** | **+34,525 ± 17,673 (+1.95σ)** | **590,217** | **512,323** | **100% / 100% / 80%** | **83.3m** |

**Key Takeaways:**
1. **Chance MCTS decisively wins the equal-compute 3-way shootout:** At virtually identical ~11.3k unique evals/move, `mcts` beats `rc_xs2` `2ply_k5` by **+30,544 (+3.01σ)** (L18 alone **+18,306, z = +3.70**!), beats `49×2` by **+20,223 (+1.64σ)**, and beats `exp3_u` by **+18,329 (+1.53σ)** (L18 **+9,605, z = +1.96**).
2. **100/100 survival through Level 25 (200 lines):** Zero topouts before Level 26 (`L26: 3, L27: 1, L28: 16`, with 11/20 topouts at L229 aggressive burns), lifting `seg_130_200` to **329,731** (+9.4k over `exp3_u`).
3. **Why adaptive MCTS crushed uniform 3-ply:** Adaptive PUCT with `max` backup digs 4–7+ plies deep along contested stacking and survival lines instead of spending uniform 3-ply compute on every dominated branch.
4. **Batched vs. single-game latency (`B = 1`):** While batched `B = 100` Chance MCTS runs at 84.35 ms/move (134.5k uniq b/s), sequential 1-leaf-per-iteration `B = 1` on M4 Pro measures **1,904 ms/move** on MPS (`--fp16-trunk`, ~3.8 ms dispatch overhead × 501 calls) and **1,567 ms/move** on CPU (`fp32`). Real-time `B = 1` MCTS requires multi-leaf batching with virtual loss (or distilling MCTS back into a fast 1-ply/2-ply NN, pursued next in [completed_2026-12-27_mcts_expert_iteration_plan.md](completed_2026-12-27_mcts_expert_iteration_plan.md)).
