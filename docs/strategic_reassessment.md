# Strategic Reassessment: Simplifying 20-Row Training & Eliminating Prescriptive Bias

**Date:** December 21, 2026
**Status:** Active — **Option A (Neural-Only RL)** selected and piloted on M4 Pro MPS; see [2026-12-23_nn_only_rl_plan.md](plans/2026-12-23_nn_only_rl_plan.md) for full architecture, results (**406.8k** `c0` / **395.6k** `c9` on Level 19 100-line 10 Hz NNB), and next steps.
**Glossary:** Common NES Tetris, tablebase, and neural network terms (TB, NN, NB, NNB, RT, TRT, MDP, MPI, FH, OOD, PPI, LCB, MAE, SE, MC, `allOut`, `!fitsKey`, E[V(0)], γ, Soft-Boundary, Policy-Closed MDP) are defined in [shared_glossary.md](shared_glossary.md).
**Key References:** [universal_tb_training_strategy.md](universal_tb_training_strategy.md), [tablebase_hard_rules.md](tablebase_hard_rules.md), [mistakes_and_learnings.md](mistakes_and_learnings.md), [gamma_transfer_guide.md](gamma_transfer_guide.md), [project_overview.md](project_overview.md), [2026-12-21_nnb_l18_left_vs_right_well_plan.md](plans/2026-12-21_nnb_l18_left_vs_right_well_plan.md), [2026-12-17_nnb_l18_dig_architecture_plan.md](plans/2026-12-17_nnb_l18_dig_architecture_plan.md), [completed_2026-12-15_macro_reentry_mdp_plan.md](plans/completed_2026-12-15_macro_reentry_mdp_plan.md), [completed_2026-12-10_nnb_l18_grounded_loop_plan.md](plans/completed_2026-12-10_nnb_l18_grounded_loop_plan.md), [completed_2026-12-07_endgame_tb_investigation_plan.md](plans/completed_2026-12-07_endgame_tb_investigation_plan.md).

### Local Terms
- **Reinforcement Learning (RL):** Training an agent directly from simulated gameplay experience and game rewards rather than solving an offline tablebase.
- **Monte Carlo Tree Search (MCTS):** Simulation-based lookahead search (as used in AlphaZero-style bots) that builds a selective search tree guided by neural network value and policy predictions.
- **Temporal-Difference Learning with Eligibility Trace (TD(λ)):** A value target that blends multi-step realized gameplay rewards with a bootstrapped network estimate at future steps (interpolating between 1-step bootstrapping at λ = 0 and full-episode Monte Carlo return at λ = 1).
- **Advantage / Survival Decomposition ((A, S)):** Splitting a board's value into S(s) (probability of reaching a neutral board before topping out) and A(s) (expected net burn debt along the way), combined via V_N(s) = R(N) · S(s) + A(s) with an explicit death price λ = R(N) instead of a stationary discount factor γ.
- **Feature Version 3 (fv3):** Our 335-input tabular feature vector (200 raw cells plus 135 hand-engineered surface, hole, well, and reachability features) used by legacy CPU multilayer perceptrons.

---

## 1. Why This Reassessment Is Happening

We have built very strong models across several regimes — especially 30 Hz NB (likely close to optimal because play stays almost entirely inside the TB) and competitive 10 Hz NB/NNB agents. However, the training strategy has grown extraordinarily complicated and fragile:

- Roughly 170 KB of defensive policy documentation ([universal_tb_training_strategy.md](universal_tb_training_strategy.md), [tablebase_hard_rules.md](tablebase_hard_rules.md), [mistakes_and_learnings.md](mistakes_and_learnings.md), [gamma_transfer_guide.md](gamma_transfer_guide.md)) is now required just to keep training runs from silently degenerating.
- On December 21, a fresh cold-start NNB Level 18 experiment ([2026-12-21_nnb_l18_left_vs_right_well_plan.md](plans/2026-12-21_nnb_l18_left_vs_right_well_plan.md)) burned 5.5 hours without producing a valid verdict after hitting interacting failures across Step B0, state-set near-death washout, OOD blowups, Mixed Clean Distillation scale mismatch, and labeler policy weakness.
- Similar fragility has repeatedly surfaced in other 10 Hz NNB and Finite-Horizon endgame experiments, even when following the Universal Strategy closely (for example, Endgame v2 was discontinued after 11.6 hours in [completed_2026-12-07_endgame_tb_investigation_plan.md](plans/completed_2026-12-07_endgame_tb_investigation_plan.md)).
- Meanwhile, an external AlphaZero-style 10 Hz NNB bot trained via GPU self-play and MCTS reports ~1,071k full-game mean at 8,192 simulations per move (and 1,130k at 100k simulations on 50 seeds; [project_overview.md](project_overview.md)) without tablebases, discount factors, dig datasets, or right-well assumptions — raising Rich Sutton's *Bitter Lesson* question: **is our current training framework over-engineered around workarounds for a brittle underlying algorithm?**

---

## 2. Root-Cause Diagnosis: Where the Complexity Actually Comes From

Nearly every painful requirement in the current workflow — state-set management, safety margins, OOD flat-slab supplements, dig datasets, Frontier Alignment Audits, PPI grounding escapes, Mixed Clean Distillation, and γ transfer rules — cascades from **two structural coupling points**.

### 2.1 Coupling Point 1: Frozen Approximate NN Values Inside an Exact Global Bellman `max` (Soft-Boundary TBs)

A 5M-board NNB Level 18 tablebase has **653.6M unique out-of-TB exit boards** ([2026-12-17_nnb_l18_dig_architecture_plan.md](plans/2026-12-17_nnb_l18_dig_architecture_plan.md)). Putting an approximate neural network inside a global Bellman maximization over hundreds of millions of unvisited exits turns the solver into an adversarial search for the network's worst positive error tails (p95/p99):

- **Positive error tails → mandatory safety margins (m)** → **margin drag**, **exit cliffs (Δ < 0)**, and **deficit persistence across rounds** (which stalled Endgame v2's buried-hole healing at ~1.3× per round and caused the Phase 9.3 `v4` margin-drift ratchet).
- **Depressed anchors (E[V(0)] sitting below reality)** → **Frontier Alignment Audits**, **Imitation-Rank PPI grounding escapes**, and **Mixed Clean Distillation** (which itself breaks unless bias sign, `--target-offset` scale alignment, and labeler dig competence all hold simultaneously).
- **Zero tolerance for unvisited OOD shapes** → prescriptive data patches (danger-zone rollouts, `clean_tall_supp_3000`, `fringe150k`, 2D harvest quotas, `!fitsKey` zeroing) and **strict in-TB near-death coverage requirements** (the December 21 washout stripped `rw_pl_r2` down to 907 boards with V < 1.0 versus `dec10_g975r1`'s 140,212, exploding cold distillation to `clean_H16` = +1.69 even though the TB itself scored 475.5k).

**Why 30 Hz NB worked cleanly while 10 Hz NNB and FH Endgame turned chaotic:** At 30 Hz NB, play stays inside the TB 95%–97% of the time and exits recover in 1–2 moves, so the boundary is a tiny perturbation. On 10 Hz NNB, 5M → 15M TB scaling added only **+1,461 points and +0.0% Goal** across 50,000 games ([completed_2026-12-10_nnb_l18_grounded_loop_plan.md](plans/completed_2026-12-10_nnb_l18_grounded_loop_plan.md)) because 100% of deaths occur during 20–25 consecutive `allOut` moves. In 10 Hz and endgame regimes, the out-of-TB frontier *is* where the game is decided — meaning we spend most of our engineering complexity patching the boundary seam of a tablebase whose interior is no longer the bottleneck.

### 2.2 Coupling Point 2: Stationary PerLine γ as a Surrogate for Finite-Horizon Play

Using a stationary per-line discount factor γ to approximate a finite 130- or 230-line game introduces V(0)-coupling (single-burn cost c = (1 − γ) · E[V(0)] − 1/30). That surrogate choice creates:

- **Step B0 (PerPiece → PerLine bootstrapping)**, which broke on December 21 when PerPiece γ = 0.995 physically saturated at E = 3.12 against a ~6.5 PerLine equilibrium on 5M NNB Level 18.
- **Cross-γ shape errors** (k · |Δγ| · E on cleanup boards, documented in [gamma_transfer_guide.md](gamma_transfer_guide.md)) and repeated γ re-bracketing whenever boundary quality improves.
- **3–4 separate stitched regime models** (Level 18 stationary, lines 124–129 transition blend, Level 19 stationary, lines 200–229 finite-horizon endgame) rather than one end-to-end 18 → 29 model.

### 2.3 Evidence Already Observed in Our Spatial NN Experiments

Our own spatial network results in [2026-12-17_nnb_l18_dig_architecture_plan.md](plans/2026-12-17_nnb_l18_dig_architecture_plan.md) reinforce this diagnosis:

- A **standalone zero-TB** spatial `ConvRowTransformer` (2.04M parameters) hit **550,523 / 97.20% Goal** in pure 1-ply play — matching our pre-spatial 5M-TB + 2-ply `final975d` ceiling (551.6k / 97.20% Goal) with no tablebase at all.
- The 671k `conv_row_M_universal_g980_v4` model reached **98.40% Goal standalone (0% TB)** — yet regressed −5,825 Adjusted in hybrid play because of the TB margin-drift ratchet.
- Almost every setback in Phases 7–9 happened specifically when trying to feed a strong spatial network back into a Soft-Boundary TB solve.

---

## 3. The Bitter Lesson, "Unknown Unknowns," and Seed Bias

Sutton's *Bitter Lesson* applies here not just to hand-engineered features (though fv3 *did* embed right-well bias via column-9 well and Tetris-ready features, and even the spatial pipeline's 16 planes include strategy-tinted planes like `well_cell`, `parity_checkerboard`, and `hole_burial_depth`), but even more strongly to **human-engineered training scaffolding and curated data patches**.

The progression of world-best NES Tetris bots mirrors this exact arc:
1. **Original StackRabbit (former world #1):** An opinionated hand-crafted linear evaluation model paired with MCTS / playout search.
2. **BetaTetris (former world #1, still maintained and very strong):** Neural RL that proved neural agents could reach world-champion strength, though guided by a large swath of hardcoded mini-rewards that bake human priors into training.
3. **New AlphaZero-style bot (current world #1):** Pure self-play and MCTS without those hardcoded mini-rewards or well priors, surpassing BetaTetris and questioning decades of right-well dogma.

### 3.1 The Epistemic Risk of Unknown Unknowns

Any human guidance added to accelerate training quietly restricts what strategies the agent can discover — often in ways we fail to notice until an external result challenges our assumptions:

- **Well-side dogma:** Human NES Tetris players have stacked right-well for decades, so our initial features, probes, and state sets took right-well optimality for granted. The rival multi-task bot's mixed-well play calls that assumption into question (though it remains open whether mixed-well is truly optimal or simply the local basin that bot converged into).
- **Curated patch blind spots:** Adding "high clean sample packs" or dig datasets only fixes defects we already know to look for. Even starting from a well-agnostic linear heuristic that "avoids holes and stacks flat for Tetrises" could hide unconventional optimal play (such as 2-wide wells, steep slopes, or intentional temporary overhangs).
- **Even defining "neutral" carries mild assumptions:** Splitting values via a stopping time at a "neutral" board set is mathematically clean, but hand-defining neutrality (for instance, 0 holes and height ≤ 6) still assumes what healthy midgame stacks look like.

### 3.2 Two Distinct Kinds of Seed Bias

Our experience in [completed_2026-12-10_nnb_l18_grounded_loop_plan.md](plans/completed_2026-12-10_nnb_l18_grounded_loop_plan.md) highlighted a genuine risk with warm-starting or seeding a model. It is important to separate two different mechanisms:

1. **Value-echo bias (what actually trapped `dec10` Phase 1):** The 2-ply Bellman teacher never escaped `tb0`'s depressed values because the seed was never discarded — over 90% of every 2-ply target echoed frozen depressed TB/NN leaf values. The moment `dec10` switched to **realized playout returns** (`gen1`), it escaped that value bias in a single generation (409k → 495k), because realized survival and points are physical facts rather than seed opinions.
2. **Policy-basin / state-visitation lock-in (the real residual risk of seeding):** Even with 100% reality-grounded returns, starting generation 0 inside a strong opinionated policy (for example, a converged right-well model) fills the replay buffer exclusively with that policy's trajectories. Unvisited strategy basins (left-well, center-well, sloped stacks) receive noisy or pessimistic evaluations, so search never enters them and the agent can stay permanently locked in a local optimum.

### 3.3 What Is Truly Assumption-Free

Only three elements come strictly from the rules of NES Tetris without smuggling in strategic priors:

1. **Raw & physics-exact inputs:** The raw 20×10 binary grid, raw game state (current piece, previous piece, lines, level — plus next piece and DAS charge for NB), and optionally exact two-sided NES reachability physics for the active input speed and gravity (which is a fact of the game's movement rules, not a strategic prior).
2. **Raw objective:** Exact undiscounted remaining NES score until top-out (γ = 1.0).
3. **Exact game physics and chance probabilities:** The exact deterministic legal-placement generator and the exact 7×7 NES Markov piece transition matrix.

---

## 4. Key Trade-Offs & Reality Checks

Before choosing a direction, four grounded constraints from our own data must be kept in view.

### 4.1 Tablebase + NN Still Outperforms Standalone NN Today

In every direct comparison so far, TB + NN has beaten standalone NN play:

- **NNB Level 18 (spatial 671k, 1-ply):** Hybrid **556.6k** (70.3% TRT, 98.35% Goal) vs. standalone `v4` **540.1k** (67.8% TRT, **98.40% Goal**). Survival was actually slightly better standalone; the entire score gap came from clean-stack TRT precision. Scaling standalone capacity from 671k → 2.04M cut the gap in half (**550.5k** vs. 556.4k).
- **30 Hz NB Level 19 (2-ply):** 8.77M TB + 402 KB NN **1,400.2k** vs. standalone 402 KB NN **1,383.5k**.

A compact NN (~0.04–0.05 MAE on clean boards) still flips subtle clean stacking tie-breaks at 1-ply, whereas a TB provides **0.0000 MAE infinite-ply exactness** on clean boards in microseconds. Crucially, the TB's value does *not* require Soft-Boundary solving: in [completed_2026-12-15_macro_reentry_mdp_plan.md](plans/completed_2026-12-15_macro_reentry_mdp_plan.md), a 500k **Policy-Closed MDP** (reading zero NN values during the solve) beat our 17.5× larger 8.77M Soft-NN champion (**1,424.3k vs. 1,420.6k** held-out) and solved all 230 exact finite-horizon slices in 51 seconds.

### 4.2 Cold-Start RL Risk & Reward Shaping vs. Finite-Horizon NES Structure

- **The real risk:** Pure cold-start RL from random weights on Tetris faces a steep early exploration cliff: random policies top out in ~15–20 pieces, and clearing Singles immediately is an easy local optimum compared to stacking 4+ rows high with an open well. Even world-class RL agents like **BetaTetris** (the world #1 bot until recently, and still a very strong maintained agent) used a large swath of hardcoded mini-rewards to guide learning past this barrier — which works remarkably well, at the cost of baking human priors into training.
- **A Level 0 mobility curriculum does not fix this:** Level 18 at 10 Hz already has ample mobility (height 10 on column 0, height 12 on column 9, 15–20 in the center). The early Tetris barrier is credit assignment and exploration, not gravity. (Multi-level training is only useful for sharing one network across the actual 18 → 29 levels: Levels 18, 19, and 29.)
- **Why finite-horizon NES Tetris is still friendlier than classic infinite discounted Tetris:**
  1. On a finite line budget (130 or 230 lines), NES scoring is a strictly superlinear staircase per line cleared: Single = 40 → Double = 50 → Triple = 100 → Tetris = 300. There is no discount penalty for waiting a few pieces to complete a Tetris, and burning singles permanently spends finite line budget.
  2. Early cold-start games are very short (~15–50 pieces, or ~350–1,100 afterstate evaluations per game). At our measured Apple M5 MPS throughput (~56k–59k boards/second in bfloat16 for 671k `conv_row`, and faster for smaller nets), early self-play can run at **tens to hundreds of thousands of games per hour** locally.
- Whether pure zero-shaping cold-start escapes Singles → Doubles → Triples → Tetrises cleanly in hours on local hardware remains an **untested empirical question**, not a guarantee.

### 4.3 What the Two-Valued (A, S) Decomposition Solves — and Doesn't Solve

In a prior investigation (conversation `c4e08c94-420c-4c02-9c0a-2cabac288670`), we tested replacing γ with V_N(s) = R(N) · S(s) + A(s), defined by stopping trajectories at the first neutral board or top-out:

- **Strong empirical validation:**
  - On the 500k 30 Hz Closed-MDP sweep, extracting (A₀, S₀) from a **single γ = 0.975 solve** predicted all 3.5M state values across a **7.6× swing in death price λ** (γ = 0.93 → 0.992, E = 3.64 → 27.67) to **0.0013–0.0072 Tetris-equivalents MAE (≤ 0.038 burns)**, with whole-game policy suboptimality of just **0.01–0.02 burns** across γ = 0.93 → 0.985, and extrapolated cleanly to the exact L = 0 FH tablebase up to line ~180–190.
  - On NNB Level 18 messy digs, cross-γ move flips between γ = 0.975 and 0.980 (**6.8%–7.5%**) were smaller than same-γ training noise (**7.6%–9.5%**).
- **What (A, S) genuinely improves:** Eliminates γ sweeps, cross-γ shape error, and V(0)-coupling / Step B0; enables dynamic risk pricing λ(N) across the game from one stationary model; and dramatically cuts rollout label variance by stopping at neutral instead of absorbing unrelated late-game piece randomness.
- **What (A, S) does *not* fix on its own:**
  1. Inside a **Soft-Boundary TB solver**, positive estimation tails on S get multiplied by λ (at early-game λ ≈ 24, a +0.02 error in S equals +0.48 Tetris-equivalents, or ~4 burns), forcing per-board uncertainty margins m_A + λ · k · σ_S(b), neutral consistency checks, and a multi-exit prescore format — leaving Soft-Boundary fragility intact.
  2. Hand-defining the neutral stopping set introduces a mild assumption about what safe boards look like.
- **Where (A, S) shines:** Outside Soft-Boundary solving — either as a low-variance NN training target or paired with a NN-value-free Policy-Closed MDP (note that NNB's state distribution is flatter than 30 Hz NB — 500k visits capture 32.5% under ε = 0.08 vs. 73.0% on 30 Hz clean — though NNB also has 7× fewer `(board, piece)` pairs per board than NB, so a 2M–3M NNB core has a comparable edge count to a 500k NB core).

### 4.4 Competing Against Better GPU Hardware (Don't Just Copy Vanilla AlphaZero)

Mimicking vanilla AlphaZero on an Apple M5 Mac against a developer with substantially larger GPU compute is a losing hardware race. Two realities keep us competitive:

1. **Much of the current ~1,010k proxy vs. ~1,071k rival gap is unharvested low-hanging fruit, not a paradigm ceiling:**
   - Our ~1,010k figure is still an unmeasured proxy whose Level 19 component uses the old flat fv3 multilayer perceptron (86.2% survival, 14% top-outs — no spatial upgrade yet).
   - We have zero NNB lines 200–229 endgame model (+10k–15k missing).
   - Our proxy runs ~500 evaluations on `allOut` turns only, whereas the rival uses **8,192 simulations per move** (and gained another +39k scaling from 8k → 100k simulations).
2. **Genuine non-prescriptive algorithmic edges over black-box AlphaZero:**
   - **Exact afterstates + exact 7-piece NES chance math:** Evaluating all ~22–30 deterministic afterstates in one batched GPU call and computing exact 7-way P_NES(next | cur) expectations eliminates massive chance-sampling waste on early plies — with zero strategic assumptions baked in.
   - **Optional post-discovery Closed-MDP clean core:** After unbiased learning discovers the strategy, a NN-value-free Closed-MDP tablebase built from that agent's own visit census can supply 0.0000-MAE exact clean play, exact 230-slice finite-horizon endgame dynamic programming in minutes, and instant leaf termination during runtime search so search compute concentrates on messy tactical branches.

---

## 5. Game Plan Option A: Tabula Rasa (Draft Outline)

*(High-level blueprint from this discussion; exact hyperparameters, architecture details, and compute commitments remain open pending further discussion.)*

### Core Design (Zero Prescriptive Priors)
- **Inputs:** Raw 20×10 binary grid, two constant coordinate planes (`coord_row` ramping 0 → 1 from top to bottom and `coord_col` ramping 0 → 1 from left to right, so translation-invariant 2D convolutions immediately know absolute board position), raw game state (`lines`, `level`, `prevPiece`; plus `nextPiece`/`dasCharge` for NB), and optionally exact two-sided NES reachability caps/planes for the active input speed and gravity (pure game physics, zero strategic bias). Zero fv3 features and zero well/hole/parity heuristic planes.
- **Model:** Spatial `ConvRowTransformer` with a distributional **HL-Gauss** value head ([models.py](../experimental/dig_arch_lab/models.py)) predicting the distribution of **undiscounted remaining NES score** until top-out (γ = 1.0, scaled cleanly across fixed score bins).
- **Loop (3 repeating steps):**
  1. **Parallel self-play:** Run hundreds of lockstep games in C++. Score all legal deterministic afterstates in batched MPS inference (fast 1-ply afterstate mode during early discovery, transitioning to 2-ply exact expectimax or exact-chance Gumbel MCTS as skill emerges). Sample moves with exploration (Boltzmann temperature scaled to Q spread or root Dirichlet noise) and push trajectories to a rolling replay buffer.
  2. **Reality-grounded targets:** Walk backward from top-out to compute TD(λ) remaining-score targets (λ ≈ 0.90–0.95 with a slow exponential-moving-average target network, exact 0 at top-out). When searching ≥ 2 plies, also record the search Q-ordering as a policy/ranking target.
  3. **Uniform replay training:** Train on random mini-batches from the rolling buffer (clean boards, messy digs, tall stacks, and top-outs appear automatically in their true on-policy proportions), sync weights to self-play workers, and repeat.

### Key Risks & Built-In Safeguards
*(Important framing: tabula rasa does **not** guarantee global optimality — in a single-player MDP with no adversary to punish suboptimal habits, it replaces human strategic bias with **reachability / stumble-upon bias**, reinforcing whichever coherent strategy is easiest to discover first. Its real value is vastly simpler training machinery plus an independent bias profile compared to human-seeded TB play.)*

- **Multi-step deep-exploration barrier (stalling on height-4 Singles/Doubles):** Standard 1-step ε-greedy exploration fails here because a single non-greedy move that stacks above height 4 is immediately undone by the greedy burning policy on the very next piece; discovering a Tetris requires ~6–10 coherent non-greedy placements in a row. Pure 1-ply self-play therefore carries a real risk of stalling on Singles/Doubles unless paired with **multi-step search** (MCTS / multi-ply expectimax that discovers multi-piece Triples/Tetrises inside the search tree) and/or **temporally extended exploration** (per-episode weight perturbation or high early entropy proportional to Q-value spread rather than greedy early annealing).
- **Deep strategic basin lock-in (e.g., Center-Well vs. Right-Well vs. Mixed-Well):** Center-well Tetrises are easier to stumble onto randomly (pieces spawn centrally with symmetric mobility). Once a single run locks into decent Center-Well play (~800k–900k), its value net treats other open columns as unfamiliar errors, and even 8,192-simulation MCTS cannot reorganize into a foreign 200-piece stacking architecture in 6–8 moves. Two zero-prior safeguards counter this:
  1. **Multi-seed diversity + pooled replay:** Run 3–4 independent early seeds from random weights to check whether they converge to the same stacking geometry — and if they find distinct basins, pool their trajectories into one replay buffer so a shared network compares them head-to-head.
  2. **Minimal-prior starting-board seeding (preventing both cold-start stalls and value-net blindness):** Keep ~75%–80% of training games starting normally from an empty board at line 0 (and evaluate true benchmark score strictly on those unseeded games so seeded starts never distort progress tracking). Seed the remaining ~20%–25% at random starting lines `L ~ Uniform(0, L_cap − 15)` (covering early, midgame, and killscreen-approach budgets) using three zero-prior mechanisms phased naturally by training maturity:
     - **Immediate cold-start (until clean play emerges) — pure-math random 0-hole column profiles (~20% → anneal to 0%):** Generate 0-hole boards from a mixture of **random-walk surfaces** (`h[i+1] = clamp(h[i] + δ)`, δ ∈ {−2..+2}) and **random sparse deficits** (random base height H ∈ [2, 7] minus random depths on k ~ Uniform(1, 5) random columns), enforcing exact NES board invariants: `min(h_i) == 0` (no un-cleared full rows), H ≤ 7 (ample spawn clearance), and `total_filled_cells % 2 == 0` (every tetromino adds 4 cells and every clear removes 10, so odd cell counts are unreachable). Seeding this *immediately* at Step 0 acts as zero-prior reverse-curriculum discovery: even a clumsy early policy stumbles into accidental Doubles, Triples, and Tetrises across all 10 columns and shapes (1-wide, 2-wide, 3-wide, slopes, valleys) on Epoch 1 without any hardcoded reward shaping, while keeping H ≤ 7 so random weights survive ~10–20 pieces instead of dying immediately.
     - **Once clean play emerges (~100+ pieces / > 150k) — Go-Explore self-play archive (~10%–15%):** Bucket genuinely visited self-play boards by raw, value-neutral geometry descriptors such as `(arg_min_col ∈ 0..9, mean_height_bucket, hole_count_bucket)` (or horizontal center-of-mass × height × holes), keeping a small **rolling FIFO ring buffer** (e.g., 16–32 most recent boards per bucket) so slots stay fresh with current play instead of freezing on clumsy early boards, and sample uniformly across occupied buckets. Every board is 100% reachable under authentic NES physics, zero human templates are named, and uniform sampling over hole/height buckets automatically supplies digout and high-stack training data without hand-crafted "dig datasets." *(Hold off until clean play emerges — turning this on while self-play only produces Swiss cheese just replays doomed wreckage.)*
     - **Once clean play emerges — horizontally mirrored real starts (~10%):** Take archived self-play boards, flip **only the starting board** left-to-right (`col → 9 − col`, never copying value labels because NES piece spawns and 10 Hz DAS reachability are asymmetric), reset `prevPiece` from the stationary NES piece distribution at a fresh random line `L`, and play them out under authentic NES physics. Any stacking structure discovered on one side is automatically stress-tested on the opposite side, killing one-sided well lock-in with zero directional prior.
- **Moving-target / replay-window instability:** Use a rolling replay window to evict stale low-score games, a slow exponential-moving-average target network for TD(λ) bootstrapping, and distributional HL-Gauss cross-entropy loss so gradients stay bounded as scores scale 100×.

### Minimal Falsification Probe (Before Any Large Commitment)
- Run a small, isolated local M5 MPS pilot on NNB Level 18 (or full 18 → 29) from random weights with raw inputs and raw NES score for a few hours.
- **Success criteria:** Does it organically climb past random → Singles → Doubles → Triples → Tetrises without any shaping, TB, or seed policy? What well and stack geometry does it invent on its own?
- **Later composition (optional):** Once tabula-rasa self-play discovers a strong unbiased policy, scale runtime search (exact-chance expectimax / MCTS) and optionally run a single post-hoc Policy-Closed MDP pass over the agent's own visit census to capture exact clean-stack precision and exact 230-line finite-horizon endgame play.

---

## 6. Game Plan Option B: Iterative Policy-Closed MDP + (A, S) Spatial NN (Draft Outline)

### Why We Reject "Super-Minimal Vague Boundary Net + Many Cold Soft-Boundary Rounds"

An intuitive first attempt at simplifying TB training is replacing the heavy boundary NN with a super-minimal, fast model (e.g., linear or tiny network) so we can run dozens of cheap cold-start Soft-Boundary rounds without Step B0 or PPI. Our own repo measurements show why that hits a hard mathematical wall:

- **Speed gain is modest:** Shrinking v3 256×64 → v2 128×64 saved only 18% on `solve_rt_20row` (~80% is move generation and TB lookup; [completed_2026-12-05_step_5_3e_g980_postmortem.md](plans/completed_2026-12-05_step_5_3e_g980_postmortem.md)). On 5M 0-frame NNB `solve_20row`, Hard V_out = 0 (zero NN calls) still takes ~4–4.8 minutes vs. ~9–10 minutes for fv3 (~2–3 minutes/round with a cached transition graph).
- **The Soft-Boundary Margin Catch-22:** Across 5M boards (~739M exits), Bellman `max` ruthlessly exploits positive error tails (`dec10` Phase 2's ridge linear model had alive MAE = 0.184 with wild messy extrapolation; Step 5.3e's v2 128×64 had valMAE = 0.127, Messy p95 = +0.51, p99 = +1.59 and spired at m = 0.39). A vague boundary net either spires at small margins or forces m = 0.50–0.80 (= 4–7 single-burns), heavily discounting slightly malformed exits.
- **Running many rounds does not cure margin drag:** Compounded exit margins lock E[V(0)] permanently below equilibrium regardless of round count (`dig_architecture_plan.md` Phase 9.1 showed m = 0.40–0.50 dragged E downward by ~1.7 Tetris-equivalents below γ = 0.980 equilibrium). PPI was therefore a *correctness escape*, not merely a speedup trick ([completed_2026-12-08_playout_policy_iteration_plan.md](plans/completed_2026-12-08_playout_policy_iteration_plan.md)).
- *(Note: adding exact ply-2 `--out-tb2=1` to NNB eliminates 1-move excursion taxes cleanly, but multi-move digs still hit Soft-Boundary margin drag — whereas Policy-Closed MDP already includes `--out-tb2=1` and closes multi-move digs with zero NN values.)*

### Core Design: Retire Soft-Boundary Solving Completely

Instead of feeding NN *values* into the TB solver, Option B uses **Policy-Closed MDP** (validated on 30 Hz NB in [completed_2026-12-15_macro_reentry_mdp_plan.md](plans/completed_2026-12-15_macro_reentry_mdp_plan.md)) paired with the γ-free **(A, S)** decomposition (validated in conversation `c4e08c94-420c-4c02-9c0a-2cabac288670`). Because the solver never reads NN values, a weak early rollout policy cannot cause spires, margins drop to m = 0, and the (A, S) λ · σ_S Soft-Boundary amplification hazard disappears completely.

**Zero Soft-Boundary TBs are needed even for cold start:**

- **Round 0 — Crude Seed Without Soft-Boundary (~5–15 minutes):**
  1. Obtain an initial core state set S_0 (e.g., 1M–2M boards) and run a single **Hard V_out = 0** solve (zero NN, zero margins, zero OOD checks — ideally Finite-Horizon over 0 → 130 or 0 → 230 rather than stationary PerLine, avoiding Discovery 3's V(0)-coupling burn collapse because every burned line spends finite line budget).
  2. Cold-distill a crude initial rollout policy π_0 from that Hard TB. Poor calibration or weak play (~250k) is harmless because Closed-MDP never reads π_0's values — it only executes its moves.

- **Round k ≥ 1 — The 3-Step Monotonic Policy-Iteration Loop:**
  1. **Closed-MDP Core Solve (Zero NN Values, m = 0):** Run M = 7 rollouts under π_{k-1} from each out-of-core exit until natural re-entry into S_{k-1} (or top-out), then solve TB_k (stationary or exact 230-slice FH in ~1 minute). Because macro-edges connect exits directly to live V_{TB_k}(reentry) inside the same Bellman system rather than frozen terminal scalars, **Round 1 jumps straight to the true equilibrium of (Core + π_0) in a single solve** — eliminating Step B0, multi-round climb lag, PPI grounding escapes, OOD slab patches, and Mixed Clean Distillation.
  2. **Extract (A, S) and Train One γ-Free Spatial NN π_k:**
     - Extract (A_core, S_core) directly from one Closed-MDP solve (in `c4e08c94`, single-solve (A₀, S₀) predicted across a 7.6× λ range to ≤ 0.038 burns MAE; `--macro-allow-gamma-override=1` can also re-solve any γ or exact 230-slice FH in minutes from the exact same rollout pass).
     - Train a single γ-free spatial (A, S) `ConvRowTransformer` on clean boards sampled directly from honest TB_k plus out-of-core crisis decisions labeled by common-random-numbers rollouts-to-core (`crn_dig_harvester.cpp`, stopping at core re-entry or top-out — which *is* the (A, S) stopping time τ!). On later rounds, exact 2-ply expectimax (`nnb_r2_2ply_harvester.cpp`) anchored on honest TB_k + π_k sharpens ordering further without echoing a depressed anchor.
     - *(Practical throughput step for NNB:* distill a compact fast C++ rollout student of π_k strictly to run the next round's millions of Closed-MDP rollouts quickly on CPU, while keeping the full spatial π_k for runtime `allOut` play.)*
  3. **Core Refresh & Dynamic Runtime Risk Pricing (2–3 Rounds Total):**
     - Refresh the clean core S_k from TB_k + π_k's visit census and repeat Steps 1–2. Every round is strict Policy Iteration (stronger digger π_k → higher core re-entry rate → strictly higher exact Closed-MDP lower bound TB_{k+1} → sharper re-entry targets for π_{k+1}).
     - At runtime, score moves with dynamic λ(N) = min(R(N), λ_max). This turns risk-appetite tuning into a 5-minute benchmark sweep (zero retraining) and smoothly caps early-game λ against rollout-walker failure bias while gliding into exact FH killscreen play (lines 200–229) without MAC-3's arbitrary stitch boundary (`fhMin = 210`).

### How Option B Handles Out-of-TB Play — and Why the Format Spectrum Matters

Option B does **not** expect the tablebase to solve chaotic out-of-TB digging. In 10 Hz NNB (where 100% of deaths occur during 20–25 consecutive `allOut` turns), the **spatial NN plus runtime search** still does all the out-of-TB tactical work. Instead, the Closed-MDP clean core plays three supporting roles:

1. **Honest, low-variance stopping table for training the out-of-TB NN:** Because Closed-MDP has zero margin drag (m = 0), dig rollouts only simulate ~10–18 pieces until core re-entry and read exact, un-depressed (A_core, S_core) — avoiding the anchor depression that broke dig training in `dec10` and Phase 9.
2. **Exact 0.0000-MAE clean-stack precision and exact 230-line FH endgame:** Captures the subtle clean-stack TRT edge (+6k–16k) and killscreen sell-out math where standalone NNs wobble.
3. **Instant leaf cache during runtime search:** When 2-ply, 3-ply, or MCTS searches a hard crisis, any branch that recovers to the core terminates immediately with an exact TB value, focusing search compute on unresolved branches.

**The honest catch on chaotic formats vs. the broader NES Tetris spectrum:**
- Closed-MDP does not improve digging on its own — Phase 4c of [2026-12-17_nnb_l18_dig_architecture_plan.md](plans/2026-12-17_nnb_l18_dig_architecture_plan.md) proved that rollouts under a fixed walker saturate at that walker's ceiling until iterative spatial search/self-distillation takes over. On an extreme survival/dig-limited format like **10 Hz NNB**, running 1–3 hour Closed-MDP rollout passes on every round risks being heavy TB machinery just to maintain a clean-stack anchor and stopping table.
- **However, 10 Hz NNB and 30 Hz NB are opposite poles of a wider spectrum — not the only formats in NES Tetris:**
  - **Precision-dominated pole (30 Hz 0-frame NB):** Survival is nearly trivial (~99%–100%), play stays clean almost all game, and 0.01 Tetris-equivalent micro-precision per move decides final score. TB methods (especially Policy-Closed MDP) dominate cleanly here.
  - **In-between formats (10 Hz 18-frame RT NB, 12 Hz 18-frame RT NB):** Already achieve **95.1%–96.8% TB hit rates** and **96.5%–99.6% survival** in our Level 18 and Level 19 benchmarks ([project_overview.md](project_overview.md)), with higher mobility at 12 Hz pushing hit rates even higher. These formats sit right in the sweet spot where Policy-Closed MDP + (A, S) + a strong spatial out-of-TB NN still offer huge leverage.
  - **Chaos-dominated pole (10 Hz NNB):** Agents are frequently thrown out of their comfort zone and must improvise 20+ moves on the fly. Here, Option A (pure unbiased spatial self-play + search, optionally followed by a single post-hoc Closed-MDP pass) has the strongest case.

### Honest Limitations & Engineering Prerequisites
- **Initial state-set symmetry / unknown unknowns:** Pure random play visits very few clean tall stacks, so bootstrapping S_0 from absolute zero still takes 2–3 on-policy state-growth passes (and can break symmetry into whichever well side populates first unless explicitly seeded symmetrically — unlike Option A's tabula rasa).
- **NNB rollout compute & tooling ports:** Because NNB's visit distribution is flatter than 30 Hz NB, an NNB core likely needs ~1M–2M clean boards (offset by NNB having 7× fewer `(board, piece)` tuples per board than NB: 7 vs. 49, keeping macro-edge counts comparable to 500k NB). With a fast C++ rollout student, expect ~1–3 hours per M = 7 pass on Mac CPU (~30–60 minutes on CCX43). Also requires extending `build_macro_graph_20row` and `solve_macro_fh_20row` to NNB (and 2-bucket RT for 10 Hz / 12 Hz 18-frame NB).

### Minimal Falsification Probes (Before Building Full NNB Closed-MDP Infrastructure)
1. **Gate 1 — Spatial (A, S) NN ΔS Precision Check (~1 hour, zero new TB code):** Adapt `crn_dig_harvester.cpp` on existing `tb_g975r5` to emit stop-at-core (A, S) targets, train one spatial (A, S) `ConvRowTransformer`, and test whether sibling-move ΔS precision is tight enough to support dynamic λ(N) > 6.5 (outperforming fixed γ = 0.975 / 0.980) in real paired gameplay.
2. **Gate 2 — NNB Clean-Core Sizing & 1% Rollout Slice:** Measure exact macro-edge counts and a 1% rollout timing slice on a 1M–2M NNB Level 18 clean core before committing to full Closed-MDP rollout passes.

---

## 7. Independent Experiment: Testing Deep Runtime Compute & Policy-Head Pruning

Independent of choosing Option A vs. Option B, a core open hypothesis is whether **substantially deeper runtime search unlocks major strength gains** on our existing spatial networks — mirroring the rival AlphaZero-style bot's +39,000-point jump scaling from 8,192 → 100,000 Monte Carlo Tree Search (MCTS) simulations per move.

### Why Earlier "+1 Ply" Checks Were Not a Fair Test
- Our NNB Level 19 3-ply `4×4` beam (+634 points over 2-ply) used the legacy flat v3 192×64 network and a rigid fixed-width beam across all 7 chance pieces. Fixed-width expectimax spends identical compute on forced obvious moves and dead branches as on razor-thin tactical digs, stops 1 ply short of where 4–8 piece buried-hole digs actually resolve, and takes raw `max` over thousands of noisy leaves (amplifying positive NN tails).
- By contrast, on NNB Level 18 with our spatial `ConvRowTransformer`, moving from 1-ply → exact 2-ply already jumped +7.5k and halved top-outs (556.6k / 98.35% → 564.1k / 99.20%).

### Role of a Policy Head in Tetris (Speed Multiplier, Not a Prerequisite)
Each Tetris board + piece has ~20–30 deterministic legal afterstates, creating a sharp FLOP contrast at internal search nodes:

- **Without a policy head (afterstate value pruning):** Expanding one internal `(board, piece)` node requires evaluating all ~25 legal afterstates just to rank which 3–4 moves to search deeper. A budget of 10,000 NN evaluations therefore expands only ~400 internal tree nodes (~depth 2–3).
- **With a shared-trunk policy head `π(rot, col | b', nextPiece)`:** When evaluating an afterstate `b'` once for its 7 next-piece value heads, a tiny linear head (7 pieces × 40 `(rotation, column)` slots = 280 logits, < 1% extra FLOPs; rare under-overhang tucks sharing a `(rotation, column)` can be included alongside top-k) emits move priors for all 7 possible next pieces **for free**. Internal node expansion then costs **0 extra NN calls**, and MCTS only evaluates the child it actually visits — turning 10,000 NN evaluations into 10,000 tree nodes (~10×–25× deeper trees per FLOP, reaching depth 6–12 on forced dig lines).

**Crucial ordering:** Do **not** train a policy head first. Test deep search with our existing value network first (using `softmax(V(b') / τ)` across the ~25 afterstates as a free pseudo-policy). Only if deeper search proves real score/survival gains should we add a shared-trunk policy head distilled from search visits as a ~15× speed multiplier.

### Minimal Zero-Training Pilot Design (~1–2 Hours on Local M5 MPS)
- **Testbed:** Existing NNB Level 18 spatial champion (`tb_spatial_g980_v3_m250` + `conv_row_M_universal_g980_v3` / `v4` at runtime margin 0.00), already running lockstep-batched on Apple M5 MPS at ~45k boards/second (`experimental/dig_arch_lab/nnb_batched_bench.cpp` + `eval_server.py`) with zero phantom/DAS-bucket complexity.
- **Search algorithm:** **Exact-Chance PUCT MCTS** — exact 7-way `P_NES(next | prev)` chance nodes, exact 0.0000-MAE TB leaf termination whenever a branch re-enters the 5M TB, `softmax(V(b') / τ)` expansion prior, and lockstep leaf batching across 64–128 parallel games to keep MPS saturated. (Unlike raw expectimax, PUCT invests asymmetric depth into promising dig corridors and averages across subtree visits rather than cherry-picking isolated leaf hallucinations.)
- **Two diagnostic tracks** on 100–200 paired Level 18 games plus the 500-board Dig Suite (including inspecting the exact ~20 seeds where 1-ply/2-ply topped out):
  - **Track A — Hybrid (TB + Spatial NN, deep search on `allOut` turns only, ~45 turns/game):** 1-ply (~25 evals) → exact 2-ply (~750 evals) → Chance-MCTS 4,000 evals (~6 minutes / 100 games) → 20,000 evals (~30 minutes / 100 games) → 50,000 evals (~75 minutes / 100 games). Tests whether deep search eliminates remaining crisis deaths and lifts score past 564k.
  - **Track B — Standalone Zero-TB (`v4` alone on all ~320 moves/game, 50–100 games):** 1-ply (540.1k) → exact 2-ply → Chance-MCTS 4,000 evals (~25–45 minutes) → 16,000 evals (~1.5–2 hours on 50 games). Tests whether pure NN + deep search closes or surpasses the +16k–24k clean-stacking gap to our TB + NN hybrid.

### Interpreting Either Outcome
- **Score & survival keep climbing at 4k → 20k → 50k evals:** Hypothesis confirmed. Distilling a shared-trunk 7 × 40 policy head from search visits immediately unlocks ~10×–25× faster deep search for live play across both Option A and Option B.
- **Score flattens or drops past 2-ply:** Inspect depth-5+ principal variations — if deep MCTS exploits positive `V_NN` hallucinations on unfamiliar boards, that proves deep runtime compute requires **search-grounded value training** (an AlphaZero self-play loop) rather than bolting deep MCTS onto a 2-ply-trained value network.

---

## 8. Choosing Between Option A and Option B

| Format / Goal | Best Primary Fit | Why |
|---|---|---|
| **10 Hz NNB** *(chaotic, survival/dig-dominated, testing unknown unknowns like well strategy)* | **Option A (Tabula Rasa)** *(with optional single post-hoc Closed-MDP pass)* | Eliminates TB rollout overhead and state-set priors where out-of-TB spatial NN + search does the real heavy lifting. |
| **10 Hz / 12 Hz 18-frame RT NB** *(in-between: 95%–97% TB hit, mix of precision and recovery)* | **Option B (Policy-Closed MDP + (A, S) + Spatial NN)** *(or Option A NN → Option B TB)* | High clean-stack residency gives Closed-MDP strong leverage, while an (A, S) spatial NN handles crises and killscreen approach cleanly. |
| **30 Hz 0-frame NB** *(precision-dominated, ~99%–100% survival, 0.01 Tetris-equivalent edges)* | **Option B (Policy-Closed MDP)** | Already proven to beat 8.77M Soft-NN with a 17.5× smaller core (1,424.3k) and 51-second exact 230-slice FH solves. |

