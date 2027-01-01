# Universal Neural-Network Training Strategy (Zero Tablebases, 0 → 2-Ply)

**Status:** Draft v1 (2026-12-29) — living companion to [universal_tb_training_strategy.md](universal_tb_training_strategy.md) for pure neural-network (zero-tablebase) NES Tetris training.  
**Scope:** Domain-agnostic end-to-end training playbook for taking a neural network from scratch (or from a clean initial distillation followed immediately by warm-start 1-ply RL) to strong, fully out-of-distribution (OOD)-aligned full-game **2-ply** play (excluding the killscreen itself, with optional killscreen seam handoff) — with **zero Monte Carlo Tree Search (MCTS) training data**. Designed to work across input speeds (10 Hz, 12 Hz, 30 Hz, DAS + QuickTap), play modes (NNB, NB, 18-frame RT), model sizes, and pre-killscreen level horizons.

**Shared Glossary & Companion References:**
- [shared_glossary.md](shared_glossary.md) — Repo-wide NES Tetris, neural network, and evaluation terminology.
- [mistakes_and_learnings.md](mistakes_and_learnings.md) — Incident index of training failures, bugs, and measurement traps we have already paid for.
- [time_estimation.md](time_estimation.md) — Same-host throughput reference and ETA accountability scoreboard.
- [2026-12-29_gen2_clean_slate_2ply_plan.md](plans/2026-12-29_gen2_clean_slate_2ply_plan.md) — Active Gen-2 clean-slate pilot validating the `[PROPOSED]` components below.

### Evidence Tiers Used in This Document

Every design claim carries an explicit status tag (matching [universal_tb_training_strategy.md](universal_tb_training_strategy.md)):
- **[VALIDATED]** — Survived paired testing or repeated gate-checked use across runs.
- **[REGIME-VALIDATED]** — Proven cleanly in at least one regime (for example, 10 Hz NNB or DAS + QuickTap), not yet confirmed across all domains.
- **[PROPOSED / UNVALIDATED]** — Plausible mechanism addressing a known failure mode; lists the exact pilot gate required before promoting to `[VALIDATED]`.
- **[DISPROVEN]** — Falsified with quantitative evidence; do not repeat without a new mechanism that fixes the documented failure mode.

### Project-Specific Glossary

- **EI (Expert Iteration):** Iterative search-harvest and neural network distillation rounds (Gen-1 rounds denoted EI1, EI2, EI3).
- **EMA (Exponential Moving Average):** Smoothed shadow weights updated during training and saved in `latest.pt` for evaluation and promotion.
- **HL-Gauss (Histogram Loss with Gaussian targets):** Distributional value head predicting a probability distribution over scalar value bins and outputting its expected value.
- **MCTS (Monte Carlo Tree Search):** Best-first Expectimax tree search (`chance_mcts.cpp`). Excluded from all training data in this playbook until a clean 2-ply base is established.
- **MPS (Metal Performance Shaders):** Apple Silicon GPU backend used by PyTorch on local Mac workstations.
- **QT (QuickTap):** Final-shift tap mechanic in DAS + QT play that resets DAS charge to 0.
- **RL (Reinforcement Learning):** Online self-play value training via `run_multi_arm.py` (`Retrace(λ)`).
- **TD (Temporal-Difference):** Multi-step bootstrapping update (`Retrace(λ)`).
- **Teq (Tetris equivalents):** Score normalized by one Tetris in the active regime's starting-level units (for example, 22,800 points at Level 18).

---

## 1. Universal Architecture, Representation & Hardware Rules

1. **Row+Column Transformer (`ConvRowTransformer`, `rc_*`) family** **[VALIDATED]:**
   - Uses 3-plane board representation plus domain-exact global scalars (`global_dim=6` for standard 10 Hz/30 Hz without DAS globals; `global_dim=7` `scalar1` [`max(0, min(1, (d − 5)/10))`] as the current DAS + QT default, with `global_dim=10` `legacy4` retained only for legacy/Level-29 checkpoints) fed through a convolutional stem and dual row + column Transformer encoder tokens.
   - The training strategy is **architecture-agnostic** across capacity tiers (256 HL-Gauss bins on unified 0 → 230):
     - `rc_xs2` (2 layers, `d_model=64`, 273k parameters): fastest inference and deepest runtime search budget, lower raw 1-ply/2-ply ceiling.
     - `rc_s` (3 layers, `d_model=80`, 623k parameters): balanced speed/capacity middle tier.
     - `rc_m` (4 layers, `d_model=128`, 1.08M parameters): highest 1-ply/2-ply capacity tested so far, slowest per-board inference.
2. **7-Head `next_piece` HL-Gauss Value Head with Neutral Zero-Prior Init** **[VALIDATED]:**
   - Factorized `base_logits + delta_logits[piece]` predicts expected continuation value conditioned on each of the 7 possible next pieces.
   - Cold models initialize `base_logits` centered at 0.0 rather than the bin midpoint so early TD targets never inherit massive phantom optimism from the EMA target network.
   - Keep HL-Gauss bin bounds `[v_min, v_max]` identical across stages whenever possible (for example, `[-13.19, 67.70]` with 256 bins on 0 → 230, leaving ~20 Teq headroom for Level 29 seam payouts). Never apply naive constant multiplicative value rescaling (`--warm-hl-scale > 1.0`) across board states **[DISPROVEN]** — safe and near-death boards do not scale uniformly.
3. **Modular Pre-Killscreen + Separate Killscreen Seam** **[REGIME-VALIDATED on Level 26–29 DAS + QT & 10 Hz NNB; PROPOSED for full unified 0 → 230]:**
   - Train the main full-game model over the pre-killscreen horizon (for example, lines 0 → 230) and keep stationary Level 29+ killscreen play in a dedicated specialist oracle attached via `--seam-ckpt` at the line-230 boundary.
   - *Why:* Keeps HL-Gauss bin resolution sharp for killscreen micro-decisions (500–1,000 point cliffs), avoids starving Level 29 training samples (~90% of full-game moves occur before line 230), and lets the pre-killscreen model learn Bellman-optimal transition setups automatically instead of selling out blindly at line 229.
4. **Apple Silicon MPS Training & Inference Rules** **[VALIDATED]:**
   - Train in float32 with **static shape bucketing** (padding batches to fixed multiples of 128 boards / 16 candidates using real boards so BatchNorm statistics stay clean); bfloat16 is 74% slower in training on MPS and unbucketed dynamic shapes cause ~3.4× MPSGraph recompilation stalls.
   - At inference time, fold Conv + BatchNorm in float32 and run the trunk in float16 while keeping the HL-Gauss head in float32 (`--fp16-trunk`): **+26% to +48% free speedup** with max absolute error < 0.0002 Teq.

---

## 2. Core Operating Principles (Earned Rules)

1. **Final-checkpoint-only promotion (`latest.pt` EMA) & `latest > initial` gate** **[VALIDATED as policy]:**
   - Never evaluate, promote, or cherry-pick intermediate training snapshots on noisy mid-run evaluations. Always evaluate and promote `latest.pt` (EMA weights).
   - Intermediate evaluation milestones are noisy and can dip transiently while values adjust; the gameplay promotion gate is **`latest.pt` > initial checkpoint**. However, **hard OOD and calibration gates still override promotion**: never ship a `latest.pt` that fails canonical/stress OOD or dead/crisis calibration (we have seen epochs fail `sp1` while passing canonical 4/4, and vice versa). If `latest.pt` regresses or fails OOD at the end of a run, diagnose and fix the schedule or recipe rather than reverting to an earlier snapshot.
   - **Naming & harness hygiene:** Prefix new run/model directories with the date (`YYYY-MM-DD_...`) for clear provenance, and compare models strictly via **same-seed paired deltas within one identical evaluation harness** (different batch seed layouts across two 500-game 1-ply harnesses swung the exact same checkpoint by 12.9k).
2. **Domain-native live OOD grounding (live RL default) vs. domain-native anchors for standalone offline distillation** **[VALIDATED for banning stale alive anchors & offline anchor necessity; PROPOSED as zero-static-file live RL default]:**
   - Never supervise *alive* (V > 0) boards labeled by a weaker or different-depth search inside a stronger search loop **[DISPROVEN]** (old 1-ply alive anchors pinned Level 18 down 3.9× harder than Level 19 during Gen-1 online 2-ply RL).
   - **Live RL (Stages 2–4B) — zero static anchor files:** Avoid static `.npz` anchor files during live RL because a board that is dead in one domain (for example, 10 Hz NNB) can be genuinely survivable in another (for example, 30 Hz or NB), and the live C++ engine already generates fresh domain-exact ground truth for free via bursts, dead-spawn candidates, and domain-native start pools.
   - **Standalone offline distillation (Route 4A) — fresh in-domain anchors allowed when audits require them:** Empirical evidence contradicts dropping anchors unconditionally in standalone offline distillation without follow-up live RL (`rc_xs2_ei3` trained with `--anchor-weight 0.0` on an OOD-clean teacher + 100 danger-burst games still blew up `L65:sp1` to 12.85 — 4.8× its teacher's 2.69 — and `d_dqt_u230_c9_s1_rc_m_v2diff` with 30.6% 3-style danger boards still overestimated `pure_dead_0pct` by +1.95 Teq mean / +5.57 Teq p90). When running standalone offline distillation (not immediately followed by live RL grounding), explicitly allow freshly generated in-domain **(a)** scale-invariant exact-zero dead anchors (`0.0`, `--anchor-dead-only`) and **(b)** same-teacher / in-domain K-step anchors (`harvest_ood_anchor.py`) whenever dead/crisis audits fail.
3. **Separate absolute scale calibration from relative sibling ranking (`V2_diff`)** **[VALIDATED]:**
   - Sharp softmax policy KL (`T = 0.02`) over sub-0.02 Teq 2-ply sibling gaps causes 62× gradient spikes and OOD blowups **[DISPROVEN]**.
   - Mixing chosen-move full-game Monte Carlo returns with lower-scale 1-step Bellman values on non-chosen siblings (`V1_mc`) creates a chosen-vs-sibling scale clash that inflates sibling MAE 5.5× and crashes 1-ply score by −57.5k **[DISPROVEN]**.
   - Pairing absolute value supervision (HL-Gauss cross-entropy) with **Direct Sibling-Difference Huber loss (`V2_diff`, δ = 0.05 Teq)** strictly on pairwise sibling differences `(Q_pred(i) − Q_pred(j)) − (Q_2ply(i) − Q_2ply(j))` cancels parent scale offsets cleanly with bounded gradients **[VALIDATED]**.
   - **Known open issue for NB / 18-frame RT (piece-specific head sharpness — does not affect NNB):** Because candidate-level `V2_diff` averages over all 7 next pieces, piece-specific head distinctions (`L` vs. `J`, `S` vs. `Z`) remain softer than piece-averaged board quality. *Hypothesis (`--piece-diff-weight`)* **[PROPOSED / UNVALIDATED]:** Adding per-piece sibling-difference supervision showed early proxy correlation gains on DAS + QT (`corr_debiased` +0.207 → +0.489), but has not yet reached a solid enough end-to-end validation state to recommend as part of the standard recipe (and is irrelevant for NNB play, which always averages over the unknown next piece).
4. **Respect the cross-depth value-scale gap when moving from 1-ply to online 2-ply RL** **[VALIDATED as diagnosis]:**
   - A converged, low-entropy HL-Gauss network trained under exploratory 1-ply RL settles well below true greedy 2-ply returns (for example, −6.92 Teq / ~158k low at line 0 on 0 → 230).
   - Dropping that converged narrow head directly into online 2-ply `Retrace` fails in both directions **[DISPROVEN]**:
     - Low `td_lambda` (0.90) + slow EMA propagates the gap backward unevenly from the cap, carving a transient **mid-horizon TD mountain** (lines 150–170) that distorts burn-vs-Tetris slopes and degrades sibling ranking from step 1.
     - Jumping straight to high `td_lambda` (0.99) hits the narrow head outside its learned bin support, triggering a **bimodal cross-entropy shock** that wrecks trunk features and sibling differences.
   - Transitioning into online 2-ply RL therefore requires an explicit scale-alignment mechanism (Stage 4B below).
5. **Lazy official benchmarking & full survival/aggression metrics** **[VALIDATED]:**
   - Screen stages with fast checks (200-game 1-ply ~1–2 minutes, lightweight 50-game `2ply_k5` ~3–5 minutes, 10-second OOD and calibration audits). Only launch expensive 300-game paired `2ply_k5` (or deeper search) champion shootouts once quick scores visually sit in target range.
   - Always report **Tetris Rate (TRT)**, **low-DAS rate (`lowD`, when DAS globals are active)**, and **pre-sellout survival milestones** (`surv130`, `surv220`, `surv229`) alongside cap survival (`surv230`) so survival-vs-aggression trade-offs and mathematically optimal line-229 overflow-Tetris sellouts are immediately visible.
6. **Zero MCTS training data while building the 2-ply base** **[VALIDATED as isolation discipline]:**
   - Never use `backup=mean` in single-player Tetris MCTS **[DISPROVEN, −37.7k]**.
   - Keep ungrounded `backup=max` MCTS harvests out of training until the 2-ply base is cleanly grounded and OOD-aligned (ungrounded MCTS `max` backup injected +0.34 to +0.99 Teq Level 18 crisis optimism and +5.57 Teq dead p95(+) on Gen-1 `rc_m_ei3`).

---

## 3. Universal 0 → 2-Ply Training Pipeline

### Stage 0 — Domain Setup, Throughput Anchor & Optional Killscreen Seam Oracle

1. **Physics & unit tests:** Verify `CppBatchEnv` domain rules (`input_speed`, `start_level`, `fixed_level`, `das_encoding`, `max_lines`) and run all Python unit test suites. **[VALIDATED]**
2. **Rule-5 host timing slice:** Measure exact on-host rates (distill seconds/epoch, 1-ply RL optimizer steps/minute, `full_2ply` RL optimizer steps/minute, `2ply_k5` milliseconds/move) and record them in [time_estimation.md](time_estimation.md) before quoting multi-hour ETAs. **[VALIDATED]**
3. **Killscreen seam oracle (optional, recommended for full-game 18 → 29):**
   - Train or reuse a stationary killscreen specialist (`start_level=29`, `stationary=True`).
   - **Mandatory Seam-Honesty Gate:** Ground the seam oracle on realistic Level 28 handoff boards (including deep outer wells and messy stacks) and verify `|mean predicted − mean realized|` is small (≤ ~5%, no optimistic positive tail on dirty handoffs) before freezing it as `--seam-ckpt` **[REGIME-VALIDATED on Level 26–29 DAS + QT]**.

### Stage 1 — Trunk Bootstrap (Choose One Entry Path)

The goal of Stage 1 is simply to produce a clean, un-tainted trunk that already knows how to stack Tetrises and survive across the domain — avoiding wasted 2-ply compute on random early play.

- **Path 1A — Cold 1-Ply RL from Random Weights (True Zero-Artifact Scratch):**
  - Run `run_multi_arm.py` (`--search-mode 1ply`, neutral zero-prior HL-Gauss head, diverse Boltzmann exploration, live organic bursts + live dead-spawn candidates).
  - In domains with a known strong well side (for example, `c0` in 10 Hz NNB), an optional brief Phase-1 well scaffold (3k–4k steps, then removed and replay flushed) accelerates convergence without biasing the final unshaped policy; otherwise run unconstrained `free:-1`.
  - **Status:** **[VALIDATED]** on 100-line Level 19, 130-line Level 18, stationary Level 29, and 30-line Level 26–29; **[PROPOSED / UNVALIDATED]** for direct single-stage 0 → 230 from random weights.
- **Path 1B — Clean Initial Distillation → Immediate Warm-Start 1-Ply RL (Fast Trunk Bootstrap):**
  - When a clean, non-MCTS 2-ply dataset already exists for the domain (or when bringing up a new model size like `rc_s`), cold-distill once via `distill_2ply.py` (`V2_diff`, `--anchor-weight 0.0`, 12–16 epochs, ~10–20 minutes) and immediately feed its `latest.pt` into Stage 2 warm-start 1-ply RL.
  - *Why:* Saves ~1.5–2.5 hours of redundant basic-stacking 1-ply RL while keeping zero MCTS taint and zero static-anchor baggage (Stage 2's live online RL grounds all OOD and seam behavior natively).
  - **Status:** **[REGIME-VALIDATED]** for trunk transfer across sizes/regimes; **[PROPOSED / UNVALIDATED]** as the standard Gen-2 clean-slate entry point into Stage 2 with native Level 29 seam.
- *(Note: Path 1C — Cold online `full_2ply` RL directly from random weights — remains **[PROPOSED / UNVALIDATED]** and secondary because it pays 2-ply search cost while re-learning basic stacking.)*

### Stage 2 — Domain-Native 1-Ply `Retrace(λ)` Grounding (Full Horizon + Optional Seam)

Run tried-and-true 1-ply `Retrace(λ)` in `run_multi_arm.py` from Stage 1's `latest.pt`, with `--seam-ckpt` active (if using a killscreen seam), exact matching HL-Gauss bounds, cosine learning rate decay, and **zero static anchor files**. Ground OOD and upper-row reachability strictly through three live domain-native streams:

1. **Live 3-style organic bursts (`--burst-game-frac 0.20`):** Clean Up-Stack, Clean Height-Push, and Uniform-Random bursts across the full line horizon so 20% of games experience realistic messy recovery and real topouts. **[VALIDATED]**
2. **Live unchosen dead-spawn candidates (`--dead-cand-max-per-tick 4`):** Immediate spawn-collision candidates (`terminal == 1 & hit_line_cap == 0`) pulled from `self.env` on every tick and added to replay with exact target 0.0. **[VALIDATED]**
3. **Unbiased physics-native random-`(columns, target_height)` + domain-state start pool (`--start-pool-frac 0.03–0.05`):**
   - *Board-shape root problem:* In normal play and ordinary bursts, upper-row cells (`H = 14..19`) are almost only filled when the whole board is tall, so the network learns *"high average height = dead"* instead of the true per-cell reachability funnel. Deep search can then exploit isolated high cells on low bases (for example, `L65:sp1_c4_H18` = +12.85 Teq).
   - *Non-board state-space OOD:* Organic bursts also fail to diversify non-board controller state on clean/low boards (for example, low DAS charge `das ∈ 0..14` at `H < 12`), which left Level 18 `H[0, 6)` inverted (`d0 > d16` on 84.9% of boards) and crippled zero-shot 18-frame RT (`lowD` = 37.1%).
   - *Zero-bias solution:* Procedurally build physically reachable boards in `CppBatchEnv` by stacking real pieces onto uniformly random 1–2 columns across **all** columns `0..9` up to uniformly random target heights `H = 10..19` (covering **both** survivable cases like column 7 at height 15 or edge column 9 at height 18 **and** fatal barriers like column 7 at height 17 or column 4 at height 18, strictly excluding exact canonical/stress OOD probes) across lines `0..max_lines-1`, **and explicitly diversify non-board domain state variables** (such as DAS charge across both low and high stacks whenever `use_das_globals` is active), then **play them out live in the target domain**. The engine itself assigns exact survival and return — zero "spire = bad" human bias and zero cross-domain dead-label assumptions.
   - **Status:** **[PROPOSED / UNVALIDATED]** — upgrade experiment: verify Stage 2 `latest.pt` passes canonical OOD, 28-cell stress (especially `sp1_c4_H18` and non-`sp1` max), and DAS monotonicity (when applicable) with zero static anchor and zero degradation in clean 1-ply score.

- **Stage 2 Gate (strictly on `latest.pt`):** `latest > initial` on quick 200-game 1-ply (+ seam continuation), clean canonical + 28-cell stress OOD, clean dead/crisis calibration, and smooth `l18_empty_lines`.

### Stage 3 — Endgame / Pre-Seam Density Fine-Tune (Conditional)

Run if Stage 2's full-game episodes do not visit the final 20–30 lines before the cap/seam densely enough (for example, lines 210–230) to master seam transitions:

- Collect clean on-policy pre-endgame boards (lines 195–225) from Stage 2 rollouts on a disjoint training seed, and blend ~5% of the Stage 2 physics-native reachability pool into the start pool so upper-row calibration stays locked.
- Run a focused low learning rate 1-ply `Retrace(λ)` fine-tune via `--start-pool-npz` + `--start-pool-frac 0.50–0.65` (keeping `--seam-ckpt`, live organic bursts, and live dead candidates active).
- **Status:** **[REGIME-VALIDATED]** for endgame start-pool focusing on Level 19 → 29 and Level 26–29 seam; **[PROPOSED / UNVALIDATED]** with the 5% reachability blend on full unified 0 → 230.
- **Stage 3 Gate (strictly on `latest.pt`):** `latest > initial` (Stage 2) on quick 200-game 1-ply + seam continuation without regressing early-game survival or 28-cell OOD stress.

### Stage 4 — Upgrading from 1-Ply Base to a Strong, Scale-Aligned 2-Ply Agent (Zero MCTS)

Two routes are tracked here — a validated offline baseline and a proposed decoupled-head online 2-ply upgrade designed to remove the 1-ply value-scale depression and break past offline 1-step saturation:

#### Route 4A — Offline 2-Ply Harvest + `V2_diff` Distillation *(Validated Baseline)*
- Harvest 300–450 clean + danger games of `2ply_k5` from Stage 2/3, then distill with exact 7-head 2-ply Bellman HL-Gauss + `V2_diff` (`δ = 0.05`, `diff_weight = 2.0`).
- **Reachability-in-harvest OOD grounding *(Proposed Upgrade — `[PROPOSED / UNVALIDATED]`)*:** When harvesting from an already OOD-clean teacher (e.g., Stage 2/3 `latest.pt` passing 28/28 stress), include a short reachability-start shard (`--start-pool-npz <reachability_pool> --start-pool-frac 1.0`, ~150–250 short games, ~3–4 minutes) alongside the clean + danger harvest so the student learns exact 2-ply Bellman values on upper-row reachability and dead-spawn boards directly during `V2_diff` distillation — preserving both sibling tightness and `28/28` OOD calibration without static anchor files or post-distill 1-ply RL blurring. Fall back to fresh in-domain exact-zero dead anchors (`--anchor-dead-only`) or same-teacher K-step anchors (`harvest_ood_anchor.py`) only if standalone dead/crisis audits still fail.
- **Status:** **[VALIDATED]** — reliably lifts 1-ply (+15k to +20k) and produces strong `2ply_k5` play (Gen-1 `1,078k–1,082k` on 10 Hz NNB) with spotless OOD when paired with danger coverage and in-domain anchoring; reachability-in-harvest shard is **[PROPOSED / UNVALIDATED]**.
- **Known limitation:** 1-step offline Bellman targets preserve the 1-ply teacher's depressed absolute value scale (~−6.9 Teq at line 0) and saturate after 1–2 rounds without multi-step online credit assignment.

#### Route 4B — Decoupled Head-Reset Calibration → Live Online 2-Ply `Retrace` + `V2_diff` *(Proposed Primary Upgrade)*
- **Step 4B-1 — Decoupled Head Scale Calibration:**
  - Load Stage 2/3 `latest.pt` trunk, **reset only `model.head`** to neutral zero-prior (`--reset-value-head`), and **freeze the trunk** (`--freeze-trunk`).
  - Pass a frozen copy of Stage 2/3 `latest.pt` as `--frozen-actor-ckpt` playing `full_2ply` (`k1 = 5`) with `--seam-ckpt`, so every episode from step 0 is strong 2-ply Tetris play and every `V2_diff` group has crisp 2-ply sibling differences.
  - Train the fresh head using **pure realized Monte Carlo returns (`--td-lambda 1.0`)** + **`V2_diff`** (`--diff-weight 2.0 --diff-delta 0.05`) + live organic bursts + live dead-spawn candidates + physics-native reachability/state start pool (zero static anchor).
  - *Why this avoids both Gen-1 failure modes:* `td_lambda = 1.0` removes backward-EMA lag (zero L150–170 traveling TD mountain); fresh head + frozen trunk removes the narrow 1-ply peak (zero bimodal cross-entropy shock or trunk damage); `V2_diff` uses only sibling differences (zero `V1_mc` chosen-vs-sibling scale clash).
  - *Variance & convergence gate before unfreezing into Step 4B-2:* Pure full-game Monte Carlo returns (`td_lambda = 1.0`) over ~580-piece games carry substantial variance (piece droughts and late topouts). Budget enough episodes rather than assuming a very short run will settle, and require **smooth, stable `l18_empty_lines` across consecutive milestones** plus **stabilized held-out `val_v7` / `sibMAE`** before unfreezing the trunk into Step 4B-2.
- **Step 4B-2 — Live Unfrozen Online 2-Ply `Retrace`:**
  - Initialize from Step 4B-1's `latest.pt` (now already aligned to true 2-ply returns — ~0 Teq scale gap instead of −6.92 Teq), **unfreeze the trunk**, drop `--frozen-actor-ckpt` so the learner's live EMA plays `full_2ply` (`k1 = 5`) directly, and train with `Retrace(λ=0.95)` + `V2_diff` + `--seam-ckpt` + live bursts + live dead candidates + physics-native reachability/state pool.
- **Alternative — Online `full_2ply` with Full `k × 7` Backed-Up Targets + `ply2_dead` Harvest *(Tentatively Validated — Not Yet Primary)*:**
  - On DAS + QuickTap (`rc_s`, 1,500 steps, `--actor-fp16-trunk`, `2,302 MB` MPS RAM, ~69 min), warm-starting from a scale-aligned base (`A3b` or DAS-free `V_full`) with full `k × 7` backed-up `v7` targets (`sib_v7_weight=0.25`, `sib_piece_diff_weight=0.5`, `diff_weight=1.0`), free ply-2 exact-0.0 dead-leaf harvest (`ply2_dead_max_per_tick=64`, ~88k dead boards in 69 min), balanced `grad_clip=1.0` weights (`dead_weight=0.25`, `anchor_weight=0.2`), `--anchor-dead-only` (`V = 0.0` only), replay bands (`endgame=0.25, burst=0.10, reach=0.04`), and `reach` start pool (`0.08`) ran **cleanly and stably** with zero traveling TD hump and strong dead-board calibration (`anc_val dead_mae` `0.0927 → 0.0666`).
  - On DAS-free `V_full` (masking `d < 15`), Goal 2 `@1500` nudged upward vs. Goal 1 `V_full` on both 500-game 1-ply (+4.6k, `z = +0.56`, `s130` 98.6% → 99.8%, `TRT` 67.19% → 67.71%) and 100-game `2ply_k5` (+2.1k, `z = +0.15`, median 1,163.3k → 1,166.4k), vs. embedded `scalar1` where `NS3 @1500` dipped slightly (−15.8k 1-ply / −7.7k 2-ply). All deltas remain inside ~1.3σ, so there is **not yet strong enough evidence to supplant Route 4A (offline `V2_diff` distillation)** as the primary strategy.
  - **Stability caveats & untested band dependency:**
    - Earlier online 2-ply without full `v7` + `pdiff` + `ply2_dead` (`B2`) threw away ~95% of computed supervision and collapsed dead calibration (`all_dead` mean 2.942, `H16@L60` = 10.1); omitting `--anchor-dead-only` risks alive-anchor scale war; and starting from a depressed 1-ply head still risks the traveling TD hump.
    - **Self-distillation optimism caveat (`--sib-v7-weight`):** Supervising absolute values on all `k × 7` backed-up heads against a **live** actor creates an un-anchored self-distillation loop — safe for frozen-teacher offline distillation, but dangerous online at high weight (especially under MCTS `backup_mode = MAX`, where Jensen's optimism amplified at `sib_v7_weight = 2.0`: `L60 H14` drifted `7.16 → 12.63`). Even at `0.25` with exact Expectimax `full_2ply`, `Goal 2 @1500` still showed mild upward drift on starved high-stack bands (`L60 H14`: `24.7 → 26.9`, `H16`: `2.3 → 4.3`, `sp18(L0)`: `4.7 → 8.8`). Keep `--sib-v7-weight` conservative (≤ 0.25) online, or rely on relative `sib_pdiff` / `V2_diff` + `Retrace` for absolute scale.
    - Embedded DAS globals drifted into more low-DAS inversions during online 2-ply (`NS3 @1500`: 7.9% → 20.0% at `d = 10`, 14.1% → 30.2% at `d = 5`); DAS-free `V_full` + `DeltaDasNet` eliminates that drift structurally.
    - **OOD bands (`replay_bands`, `reach` pool, `bursts`) were kept active in both stable runs and have not yet been ablated individually.** Even with them active, `H16@L60` nudged up slightly (2.3 → 4.3) and `sp18@L0` rose (4.7 → 8.8) in Goal 2, so keeping dead/OOD coverage active is prudent until an ablation isolates which components are strictly required.
- **Status:** Decoupled head-reset Route 4B remains **[PROPOSED / UNVALIDATED]**; online `full_2ply` with backed-up `v7` + `ply2_dead` is **[REGIME-VALIDATED — TENTATIVE]** (stable runtime, insufficient evidence to replace Route 4A). Upgrade criteria to promote to primary **[VALIDATED]**:
  1. Clear statistically meaningful gains over Route 4A on paired held-out `2ply_k5` (not just stability/parity).
  2. Confirm whether gentle OOD bands (`replay_bands`, `reach` pool) are strictly necessary via an ablation.
  3. Keep `H16@L60`, `sp18`, and held-out `sibMAE` flat or improving alongside 28-cell OOD stress.

### Stage 5 — Two-Tier Evaluation & Cross-Size Rollout

1. **Fast screening (after every stage):** 200-game 1-ply (disjoint validation seed, e.g., `90,000,000`), lightweight 50-game `2ply_k5`, full-horizon `l18_empty_lines`, 4-line canonical + 28-cell stress OOD, and 10-second dead/crisis calibration audit. **[VALIDATED]**
2. **Official paired confirmation (only once visually in target/champion range):** 500-game 1-ply and 300-game paired `2ply_k5` (+ seam continuation) on `seed = 91,000,000` (+ Batch 2 `91,010,007`), reserving `seed = 700,000` strictly untouched for final ship confirmation. **[VALIDATED]**
3. **Cross-size rollout:** Once validated on the initial testbed architecture (`rc_s`), run the identical recipe on smaller (`rc_xs2`) or larger (`rc_m`) capacity tiers as latency vs. score goals dictate. **[PROPOSED / UNVALIDATED]**

---

## 4. Universal OOD & Calibration Diagnostics Matrix

Run these cheap (< 15-second) checks on `latest.pt` at every stage boundary. Remember that OOD thresholds and reachable probe heights are **domain-dependent** (for example, flat `clean_H8` on left well `c0` is already near-dead on 10 Hz Level 19 while alive on 30 Hz Level 18 — calibrate probes to the active domain's physics).

| Diagnostic | What It Catches | Healthy Signal |
|---|---|---|
| **Full-horizon empty-board curve (`l18_empty_lines`)** | Traveling mid-horizon TD humps (L150–170), value depression, or seam-payout drift at `L220` | Smoothly decreasing across lines `0 → 220`, aligned to active policy scale, clean lift near `L220` when `--seam-ckpt` is active |
| **Canonical multi-line OOD probes** | Gross high-stack optimism or hole-ordering inversion (`clean_H6 > 3hole_H6`, domain-calibrated dead thresholds — note: on Level 18 DAS + QT, `spire_H18` is genuinely ~42 Teq at line 0, never assume 0 across domains) | 4/4 line checkpoints PASS under domain-calibrated thresholds |
| **28-cell 7-shape stress suite (`sp1` + non-`sp1`)** | Upper-row reachability blind spots on low-base spires, pyramids, and flat tall slabs | Domain-calibrated pass rate (on 10 Hz NNB: ≥ 26/28 ≤ 2.0 Teq, all non-`sp1` ≤ 2.0 Teq, low `sp1` worst error) |
| **Dead & crisis calibration audit** | Positive optimism tails on dead (`V = 0`) and crisis boards that deeper search can exploit | Low `dead p95(+)` (≤ ~0.25 Teq), non-optimistic `crisis mean` |
| **DAS monotonicity *(when `use_das_globals` active)*** | Non-board state-space OOD inversions (`d0 > d16` on low/mid clean boards) | `d0 − d16` ≤ 0 consistently across height buckets and gravity levels |
| **Per-piece calibration (`corr_debiased`, `ORACLE(NN)` vs. `ORACLE(2ply)`)** | Washed-out piece-specific heads (`L` vs. `J`, `S` vs. `Z`). Always evaluate via `expand_2ply_das` (not `reset_from_boards(..., prev_piece=...)`, which silently draws random pieces) | Strong positive `corr_debiased` and `ORACLE(NN)` tracking `ORACLE(2ply)` |
| **Survival, aggression & controller telemetry** | Hidden survival-vs-aggression shifts or low-DAS fragility | Report TRT, `lowD` (when DAS active), and `surv130` / `surv220` / `surv229` alongside `surv230` using same-seed paired deltas within one harness |
| **Seam-Honesty check *(when `--seam-ckpt` active)*** | Upstream policy exploiting optimistic seam-oracle blind spots at line 230 | `|mean predicted − mean realized|` ≤ ~5% on real handoff boards |
| **Held-out 2-ply `sibMAE` & top-1 agreement** | Subtle sibling-ranking erosion masked by noisy game scores | Flat or improving across online 2-ply stages |

---

## 5. Summary Evidence Ledger

| Component / Mechanism | Status | Notes / Upgrade Experiment |
|---|---|---|
| `ConvRowTransformer` (`rc_xs2`, `rc_s`, `rc_m`) + 7-head zero-prior HL-Gauss | **[VALIDATED]** | Proven across 10 Hz NNB, 12 Hz, and DAS + QT. |
| MPS float32 + static shape bucketing + `--fp16-trunk` inference | **[VALIDATED]** | +26%–48% free inference speedup (< 0.0002 Teq error). |
| Final-checkpoint-only (`latest.pt`) + `latest > initial` promotion gate | **[VALIDATED]** | Prevents overfitting to noisy mid-run evaluation spikes. |
| Live 3-style organic bursts + live unchosen dead-spawn candidates | **[VALIDATED]** | Domain-native OOD grounding inside `run_multi_arm.py`. |
| `V2_diff` Direct Sibling-Difference Huber loss (`δ = 0.05`) | **[VALIDATED]** | Replaces exploded softmax KL (`T = 0.02`) and clashing `V1_mc`. |
| Per-piece sibling supervision (`--piece-diff-weight`) — NB / 18-frame RT only | **[PROPOSED / UNVALIDATED]** | Known open issue: candidate-level `V2_diff` averages across 7 pieces (irrelevant for NNB). Early proxy gains on DAS + QT, not yet validated end-to-end — do not enable by default. |
| Offline 2-ply harvest + `V2_diff` distillation + in-domain anchors (Route 4A) | **[VALIDATED]** | Strong baseline (use fresh in-domain dead/K-step anchors when standalone offline audits fail); saturates on 1-ply scale after 1–2 rounds. |
| Reachability-start harvest shard inside offline 2-ply / MCTS distillation | **[PROPOSED / UNVALIDATED]** | Include ~150–250 short `--start-pool-npz <reachability_pool>` games from an OOD-clean teacher in the harvest to preserve both `V2_diff` sharpness and `28/28` OOD with zero static anchor; validate on 10 Hz NNB. |
| Modular stationary killscreen `--seam-ckpt` + Seam-Honesty audit | **[VALIDATED]** | Validated on Level 26–29 DAS + QT (+14.3k, z = +4.44) and full 0 → 230 10 Hz NNB (Gen-2 Steps 2–3: `L29u` 885 → 2,922, `L29trt` 0% → 8.1%, `2ply_k5` 1,071.4k). |
| Endgame start-pool focusing (`--start-pool-npz` + `--start-pool-frac`) | **[VALIDATED]** | Validated on Level 19 → 29, Level 26–29, and Gen-2 Step 3 (+24.8k 1-ply, flipped L228–229 center wells +9.6k above `c0`); keep early-game reachability density undiluted so L65 `sp1` stays ≤ 2.0. |
| Clean initial distill → immediate warm-start 1-ply RL (Path 1B) | **[REGIME-VALIDATED]** | Validated on 10 Hz NNB (`rc_s`, Gen-2 Phases 1–3): 17.7m cold distill + 34.4m warm 1-ply RL + 26.3m seam polish reached 1,016.8k 1-ply / 1,071.4k `2ply_k5` with zero MCTS data and zero static anchor. |
| Physics-native random-`(columns, target_height)` + domain-state start pool | **[REGIME-VALIDATED]** | Validated on 10 Hz NNB (Gen-2 Step 2): crushed `sp1_max` 20.53 → 0.927, `non_sp1_max` 12.13 → 0.212, `stress` 20/28 → 28/28, L18 `dead p95(+)` +15.26 → +0.070 (`ho95 +0.032`) with zero static anchor; still validate DAS monotonicity on DAS + QT. |
| Decoupled head-reset (`td_lambda=1.0`, frozen trunk/actor, variance-gated) → live online 2-ply `Retrace` (Route 4B) | **[PROPOSED / UNVALIDATED]** | Validate in Gen-2 Phase 4: smooth converged `l18_empty_lines` (zero hump, zero cross-entropy shock) + `latest > initial` on 1-ply and `2ply_k5`. |
| Online `full_2ply` with backed-up `v7` + `pdiff` + `ply2_dead` + `dead_only` anchor (`NS3`, Goal 2 `V_full`) | **[REGIME-VALIDATED — TENTATIVE]** | Runs stably on DAS + QT (zero TD hump, flat 2.3 GB MPS, `anc_val` 0.093 → 0.067) with small positive nudge on DAS-free `V_full` (+4.6k 1-ply, +2.1k `2ply_k5`, inside noise). Not strong enough yet to supplant Route 4A; gentle OOD band necessity (`replay_bands`, `reach` pool) remains unablated. |
| Direct online 2-ply `Retrace` from converged narrow 1-ply head (no head reset) | **[DISPROVEN]** | Low λ carves L150–170 TD mountain; high λ triggers bimodal cross-entropy shock. |
| Static cross-depth alive (`V > 0`) anchor replay inside deeper search | **[DISPROVEN]** | Stale 1-ply alive heads pinned Level 18 down 3.9× harder than Level 19. |
| Naive constant value rescaling (`--warm-hl-scale > 1.0`), sharp softmax KL (`T = 0.02`), `V1_mc`, MCTS `backup=mean` | **[DISPROVEN]** | Documented with quantitative postmortems in [mistakes_and_learnings.md](mistakes_and_learnings.md). |
