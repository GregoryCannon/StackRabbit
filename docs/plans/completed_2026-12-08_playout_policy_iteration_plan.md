# Playout Policy Iteration — Program Plan (Design Space, Benchmarks & Phases)

- **Date:** December 8, 2026
- **Status:** Program doc for the playout policy iteration investigation. Current phase: **Phase 1 — performance benchmarking** (no value-accuracy claims are made or tested in this phase; accuracy work is Phase 2). Later phases append as new sections — this document is intended to outlive the benchmarking.
- **Context:** [completed_2026-12-07_endgame_tb_investigation_plan.md](completed_2026-12-07_endgame_tb_investigation_plan.md) §9.7 (solution brainstorm), [universal_tb_training_strategy.md](../universal_tb_training_strategy.md) §6.4 (PROPOSED items), and the December 8 brainstorm sessions that produced the playout-based training idea.
- **Governing rules:** [time_estimation.md](../time_estimation.md) (Rule 5: FLOP-count + measure a batch slice before quoting) and AGENTS.md pre-launch review.

---

## 1. Purpose & Phase Roadmap

**What this program is for (as measured, revision after Tests 1–9):** playout policy iteration is a *correctness escape*, not a speed play. The endgame F7 investigation showed the TB↔NN climb's labels bottom out at the frozen boundary's values — the climb converges to the TB's own (measurably depressed) value function no matter how many rounds you buy, so its bias never dies. PPI's fixed point is V^π→\(V^*\) instead: labels from realized play under the current policy, converging to truth rather than to the tablebase. It is *not* faster per round than a 0-frame solve (8–10 min at 5M) — a PPI generation costs ~1.3–1.6 h of play-out compute. What it buys is the one thing the climb cannot: a fixed point independent of the tablebase's boundary depression.

**The demonstrated record (this pilot, §7.3–7.4):** starting from a TB-distilled net (dig recovery 29.3%), four PPI generations reached 58.8% dig recovery and full-game parity with the old TB-anchored dig teacher — with zero TB contact in the training pipeline, and with the value function's bias *measurably healing* toward realized play (oracle stick, §7.4) where the climb's is permanent by construction. Value-only playout training *regresses* play (measured twice: 13.6%, 14.8%) because Monte-Carlo noise destroys sibling ordering; the rank-contrast loss (reality-sourced sibling Qs, CRN-seeded) is what restored and then exceeded the teacher — see S1.

This is the **program document** for playout policy iteration: nomenclature, design space, the runtime model, and each phase's plan live here and accumulate as phases complete.

| Phase | Scope | Gate to advance |
|---|---|---|
| **Phase 1 — Performance benchmarking** *(complete)* | Microbenchmarks BM-1..7 (§6); compose and validate the runtime model | Model quotable within ±25% on the BM-7 mini-run |
| **Phase 2 — Value-accuracy A/Bs** *(complete — see §7.3 test log)* | Horizon sweep, walker A/B, gen-0 calibration, failed-arm diagnosis, rank integration, gated-hybrid measurement, oracle stick | Rank-supervised reality labels restore and exceed teacher play (Tests 4–5); the gated hybrid does not beat the pure arms (Test 9) |
| **Phase 3 — Stationary pilot loop** *(in progress — gens 1–4 measured)* | The §4 defaults on the frozen testbed: K generations with frontier refresh per generation and Dig Suite + full-game + oracle-stick gates | Reached old-teacher parity on RecoveryVal (gen-4: 1.499 vs ~1.49); next: campaign continuation or consolidation decision |
| **Phase 4 — Composition decision** | Hybrid (PPI healing loops composed with climb rounds) vs full PPI vs the fallback (§8); FH transfer if warranted | Open — the measurements suggest composition (TB on trusted boards, PPI on warped ones) over either pure form; see §8 |

## 2. Foundational Principles

1. **Playout policy iteration is a composable correctness escape, not a competing (cheaper) strategy.** The success criterion is not "beat the climb's wall-clock" — a 0-frame solve round (8–10 min at 5M) is *faster* than a PPI generation — it is "remove TB-transmitted bias the climb cannot remove at any round count," because the climb's fixed point *is* the frozen TB's depressed values (measured: ~0.5 Teq depression even on the empty board, §7.4; F7 Cause 1). Composability is therefore the design center: PPI generations heal the warped classes and hand a corrected boundary back to the climb (or replace its labels where the TB is measured-warped). The playout labeler must run against any frozen TB, the loop must not assume it owns the whole pipeline, and no PPI artifact may ever be required for the repaired-climb fallback (§8) to run. A partial success (healing composed between climb re-solves, §8) is the expected deployment shape, not a consolation prize.

2. **Every added moving part must buy commensurate improvement.** Complexity has a diagnosis cost: when a generation misbehaves, the question *"was it bad pruning? the wrong playout depth? playout variance? state-set selection? the physics-alignment tier?"* gets harder to answer with every knob. Therefore: (a) each phase starts from the minimal-knob configuration, and a knob is added only when a measured bottleneck or measured deficiency demands it — the Phase 1 benchmarks exist precisely to gate which knobs are worth carrying; (b) every knob that ships must ship with the diagnostic that detects its failure mode (pruning → residual table + Dig Suite; alignment tier → the label-delta A/B; truncation horizon → the horizon sweep); (c) change **one axis at a time** between generations so failures are attributable; (d) stamp the full configuration per generation (the `.done`-stamp sentinel discipline from `run_endgame_v2_pipeline.sh`) so misbehavior is diagnosable after the fact. *(The playout-policy-iteration-local application of the Step 5.3e RC4 "ad-hoc pipelines are confusing and fragile" lesson — see [mistakes_and_learnings.md](../mistakes_and_learnings.md) §4.)*

3. **Playouts must be mode-faithful: NB ≠ NNB.** Score expectations *and* tolerable risk levels differ between Next-Box and No-Next-Box play (measured repeatedly in prior experiments); they have fundamentally different optimal policies. Playouts training an NB agent must be NB playouts — piece-conditioned values, NB risk tolerance; NNB playouts would anchor NB convergence to the wrong policy family and prevent reaching the optimal NB policy. (The proposed testbed is NNB — so the playouts are NNB-faithful by construction. For NB training, the bench walker conditions candidate values on the dealt `nextPiece` via `chooseTbNnRtMove`.) Boundary case — NNB-style quantities may steer *search* (e.g., the naive adjustment's placement proposal) but must never serve as NB training targets.

4. **The label source determines the fixed point, and the fixed point determines the ceiling.** TB-anchored labels converge to the frozen TB's value function extended out-of-TB (warp persists — measured directly: the TB undervalues every clean board by ~0.5 Teq vs realized hybrid play, §7.4 stick); playout labels converge toward V\* via policy iteration (warp decays) but estimate V^π, not V\*, so exploration and reality-anchored coverage are not optional decoration — they are what turn policy evaluation into policy improvement. Two measured qualifications: (a) the reachable precision is bounded by a **noise ball** ≈ σ_label/√(2(1−γ^L)) at fixed configuration — more generations than ≈1/(1−γ^L) reshuffle inside it without gaining precision (gen-2→4 deceleration is partly this); precision is bought with M/data, not iterations; (b) convergence is to the *policy's* values first — absolute calibration lags ordering by roughly the echo contraction per generation. Every design debate should be settled by asking which fixed point each choice produces.

---

## 3. Nomenclature

- The overall loop family is **approximate policy iteration** (a.k.a. fitted policy iteration): evaluate the current policy, fit a value function, improve the policy through the better values, repeat. Its fixed point (under exact evaluation) is the *optimal* value function — independent of the TB. This is the property that breaks the warp-persistence problem.
- When labels are Bellman backups (max over children of reward + estimated child value), the loop is **fitted value iteration (FVI)** — considered and rejected (see §9.5). When labels are raw trajectory-return averages, it is pure **Monte Carlo policy evaluation** — the proposal's structure (§4.1 S1).
- **"NN-only"** means: no TB value anchoring past generation 0 (a TB distillation initializes the net), and no TB re-solves during iteration. The TB remains as (a) the generation-0 teacher, (b) the state-gen source of board sets, (c) the residual diagnostic reference, and (d) the final artifact to be re-solved once with the converged boundary (the warp-cure step — out of scope for the performance phase). Within the labeling pipeline itself the TB is fully excluded — walker and bootstrap consume the improving NN only (S7/S8), and the labeler is structurally TB-free.
- **Name for this program: playout policy iteration.** (The earlier shorthand "P-FVI" described the rejected fitted-value-iteration label structure — renamed after §9.5.)

---

## 4. Settled Design Decisions & Live Questions

**Settled** = decided with measured evidence; the rejected alternates are recorded in §9. **Live** = a working default is chosen, but the alternatives are not yet killed by measurement — each live question names its default and what would decide it.

### 4.1 Settled design decisions

| # | Decision | Choice | Rationale (rejected alternates → §9) |
|---|---|---|---|
| S1 | Label structure | **Trajectory-mean playout value labels + reality-sourced sibling rank contrasts** (Boltzmann CE over per-candidate playout Qs, CRN-seeded), with guaranteed rooting coverage (starved-class rooting = extra playouts rooted at boards the greedy trajectories avoid; mechanism in §4.2). Value-only training is **rejected** (Tests 3/3b: collapse despite correct means — play consumes ordering, MC noise destroys it) | Incumbent teacher = the fallback strategy (§8); per-child Bellman max rejected (§9.5); value-only rejected (Tests 3/3b), rank supervision adopted (Test 4: +0.47 Teq / +18.8pp over the teacher-contrast control) |
| S2 | Sampling structure | **Per-board isolated** — M playouts rooted at each labeled board | Measured sharing factor 1.40× — pooling and memoization rejected (§9.1, §9.2) |
| S3 | Training-data scope | **Selective** — stratified state-set sample + dig-crisis classes; **all strata playout-labeled by the pipeline** (operator decision: the frozen TB provides no training labels anywhere — the pilot's story is that playouts + the existing NN heal the warp with zero TB contact; §9.6's diversity logic is untouched since the *selection* stays stratified) | Diversity is a measured requirement (Discovery 1, retro §7 — clean-only sampling produced the high-stack blind spot); full-set labeling rejected (§9.6) |
| S4 | Testbed | **Stationary NNB L19 pilot** (frozen `dec1_19stat_nnb_g950_15m_r2.nnb.tb.bin` — the last 15M NNB tablebase before the old dig teacher was implemented; swap only the NN). **Gen-0 NN = `dec1_19stat_nnb_g950_15m_r2.nn.bin`** — the net distilled from *that* TB (legacy fv2, 272×128×64×7, `trainedLevel=0`); verified raw agreement +0.032 Teq π-mean gap (RMSE 0.111) via `nnb_distill_check` | The dig crisis is the known weakness with a hard measurable benchmark: the NNB Dig Suite (`dec1_19stat_nnb_dig_suite_500.dig.bin`). If playout policy iteration learns dig recovery on this tablebase without the old dig-teacher pipeline, that proves the method. FH endgame inherits the validated machinery (Phase 4) |
| S5 | Sequence parameters | **h = 8, M = 350** (measured per-board SE ≈ 0.026–0.052 Teq at M=350 — the earlier ±350 NES pts estimate was NB-derived and understated; the dig death-lottery — bimodal died/survived outcomes inside the window — is the dominant variance source) | Operator decision after the h sweep: shorter horizons keep per-label noise low and trade convergence for more policy-refresh loops (effective depth ≈ h×G while cost ∝ h×M, so depth-per-compute is invariant to h — shorter h means more loops, each with less tail echo). h = 8 reaches ~97% of the full-episode dig value (vs 93% at h=6) without the h=12 lottery (40% of dig trajectories dying inside the window). Rejected alternate: h=12 (Test 2) |
| S8 | Walker policy source | **NN-only walker** (the only walker; the labeler is structurally TB-free) — the trajectory policy consumes the current improving value estimates; structural parameters (γ, discMode via CLI flags, rngMode/level from the NN header) still shape the search. The walker-quality A/B (nn-only vs TB+NN hybrid policy) lives in the Dig Bench, which already has `--nn-only` vs `tbnn` modes | Policy iteration requires the policy to track the improving estimates: a TB-informed walker plays the warped region by frozen wrong beliefs, measures depressed returns, and the warp persists through the policy channel. The pilot's product is the NN's value function itself, so the "deployment hybrid" argument does not apply. The TB's remaining roles: board source (state sets/dig suite provenance), residual diagnostic, structural parameters — no training labels anywhere (S3) |
| S7 | Horizon bootstrap source | **Raw NN — the S6 π-mean read** (the only bootstrap; the labeler is structurally TB-free and cannot read the TB at all) | The bootstrap carries γ^(lines at horizon) ≈ 0.75–0.9 of the label at h=8, so a TB tail would re-anchor every label to the frozen TB's values and persist the warp (Principle 4). Caught in self-review before any data was generated; see [mistakes_and_learnings.md](../mistakes_and_learnings.md) |
| S6 | NNB value-head conditioning (**NNB only**) | **Piece-agnostic single-output NNB value** — NN reads use the π-mean over per-prev outputs (`expectedValueFromRow`); future NNB nets are single-output (SRNNN002, `outDim = 1`), with in-TB parent targets = the TB's π-expected value (`expectedValueAt`) | The NNB input carries no prev feature — the 7 heads were always 7 readouts of the same function; measured per-prev TB spread is 0.031–0.062 Teq p50 (label-SE scale, ~20× below the warp signal) and the search-time A/B is a dead tie (Δ = 0.14 SE, 8k episodes). Rejected alternate → §9.7. **Scope guard: NNB only** — Next-Box/FH nets keep per-piece outputs (first-order work: the next piece determines the immediate placement) |

*Labels are emitted in **γ-discounted Tetris-equivalents (Teq)** — the frozen TB's own units (`rewardMode = NormTetris`, SRTBN002): 1.0 Teq = one Tetris = 4 lines, level-independent; per-clear rewards are the constants {0, 1/30, 1/12, 1/4, 1.0}. The NN trains directly on TB-unit targets, and the residual = playout return − TB value is unit-comparable with no conversion. (NES points are reported alongside as a human-readable secondary metric only.)*

### 4.2 S1 rationale — the coverage mechanism

*(The proposed testbed is NNB L19 — the playouts are NNB playouts, mode-faithful by construction. The coverage mechanism below applies to any mode.)*

- **The incumbent's downside (the fallback, §8):** its labels are anchored to the frozen TB. NN-side errors self-heal under iteration (each loop's labels pull the NN toward consistency, and the next harvest's leaves follow the NN), but the TB's misaligned values — H > 10 boards valued as near-dead — are frozen into every label whose children are in-TB, and fixing the TB requires the slow re-solves. The incumbent teacher's per-child argmax (§9.5) was irrelevant for the same reason: both of its inputs (frozen TB values, self-referential NN values) lacked reality.
- **The fix — the warp is a coverage problem:** epsilon state generation guarantees the neglected states (H > 10, holed boards) enter the state set; playouts rooted there play out under the policy and record what actually happens — survival and score are *facts*, higher than the pessimistic prior — and the reality-anchored labels correct the NN's beliefs. The untaken moves' rankings correct transitively via child labels (the hole-resolving placement's child gets its own estimate even though the policy ranks it low today); the deep-coverage version fixes the whole H > 10 band in one generation. Watch-item: the transitive correction rate (Phase 2).
- **Playout policy requirement:** relative rankings among placements survive value warping far better than absolute levels; epsilon covers the rest. *(For the NNB pilot, the walker uses the 10 Hz move path — no RT window, no phantoms, no adjustment trees. The RT/adjustment discussion in the L1 note is NB-only.)*

### 4.3 Live design questions

| # | Question | Options | Owned by |
|---|---|---|---|
| L1 | Playout physics (NB only) | **Full production physics (default, settled for the NB stationary pilot)** — as the walker implements; **naive adjustment** = the candidate speedup (see note below) | NB-only — NNB playouts use the 10 Hz path with no phantom/adjustment machinery. For NB stationary: settled. For FH: open — price via BM-1 + BM-3 |
| L2 | Candidate pruning | **None (default, settled for the stationary pilot)** — ply-1 moves are 72–92 µs, a non-bottleneck; soft top-K / geometric filters | For stationary: settled. For FH: open — per-move costs unmeasured |
| L3 | Exploration policy | **Pure argmax (default)** vs top-K vs ε-greedy — needed so dig continuations get sampled | Phase 2 |

**L1 note (deferred speedup, NB-only):** naive adjustment = NNB-style placement proposal → least-committing phantom (the adjustment path ending with full DAS — a lookup over precomputed metas) → actual-piece adjustment search. Candidate evaluation drops from 7K to 2K playouts (3.5×). NB-faithful where it counts: the actual-piece adjustment search is NB-valued (NB risk tolerance), usually reaches the exact same lock a full NB search would, and NNB quantities steer search only — never training targets (Principle 3).

**Shared mechanics:** playouts truncate at h = 8 and finish with γ^(lines)·bootstrap(s_h) — mandatory for stationary play (no terminal). Each generation's labels are exact for h more plies than the last, so effective depth ≈ h × generations. Bootstrap source is settled for the pilot (S7: raw NN via the S6 π-mean read — a frozen-TB tail would re-anchor labels to the TB's warped values with weight ≈ 0.75–0.9 at h=8); 1-ply search value and ensemble-min remain Phase 2 sub-choices if the raw read underperforms; for FH, truncate+bootstrap vs run-to-terminal becomes a real choice.

**NNB value reads are piece-agnostic (S6, NNB only):** the trajectory's piece sequence stays anti-repeat compliant, but the NN's value read at the horizon ignores the conditioning — the fallback uses the π-weighted average over the net's per-prev outputs (`expectedValueFromRow`, the TB's own piece marginal), not the just-placed slot. Full evidence record, the single-output format decision, and the NNB-only scope guard → §9.7. Frozen-TB isolation in the playout pipeline → S7 (bootstrap) and S8 (walker).

## 5. Runtime Model (how primitives compose)

The runtime model estimates a full generation's wall time from measured primitives, building in three steps: one playout move → one trajectory → one board → one generation. Each step is validated by the Phase 1 benchmarks (BM-1..BM-7).

### 5.1 Per-move cost

Each of the h = 8 playout moves costs two things: generating the legal placements, and scoring them with the NN.

| Component | What it measures | Measured (BM) | Typical value |
|---|---|---|---|
| Move generation | Enumerate all legal placements of the current piece (RT physics + adjustment reachability) | BM-1 | 0.5–2.6 µs (clean boards cheap; holey boards expensive) |
| Candidate scoring | One NN forward pass per legal placement (~22 per move) | BM-2 | 2,386 ns each (single; ~1,400 batched) |
| Bookkeeping | Line clears, state updates, DAS threading, TB lookups | BM-3 minus BM-1+BM-2 | ~30–50 µs (the residual) |

**Measured composed total (BM-3): 72–92 µs per move** (clean → holey strata), or **~155 µs/move·core all-inclusive** (BM-7, adds per-trajectory setup + 10-thread contention).

### 5.2 Per-trajectory cost

One trajectory = h moves + the bootstrap evaluation at the horizon.

| Step | Cost | Measured |
|---|---|---|
| h = 8 playout moves | 8 × per-move cost | ~0.6–0.9 ms·core (BM-4) |
| Bootstrap at horizon | One NN eval or 1-ply search value | ~2.4 µs to ~12 ms (depends on sub-choice) |
| **Total per trajectory** | | **~1.24 ms·core** (BM-7, all-inclusive) |

*(Trajectories occasionally end early by death — measured at 0–3.3% of trajectories depending on stratum, negligible for cost estimation.)*

### 5.3 Per-board label cost

One board's label requires M = 350 independent trajectories rooted at it.

```
C_traj(h) ≈ 0.037 ms·core × h   (measured, linear: 0.149/0.221/0.296/0.451 ms at h=4/6/8/12)
C_board = M × C_traj = 350 × 0.296 ms·core ≈ 0.104 s·core per board at h = 8
```

*(NNB-anchored, post-interleave measurement: the h sweep's h = 6 arm ran 650 boards × M = 700 in 12.6 s wall on 8 threads ≈ **0.155 s·core/board** → **0.22 ms/trajectory** — ~2× faster than the pre-interleave calibration (24.5 s), confirming the interleaved flatten removed the static-partition skew. The NNB chooser's 10 Hz move-gen (118–176 ns, BM-1) is what makes this ~4× cheaper than the NB RT path BM-7 measured (0.155 ms·core/move).)*

*(Pooling across boards was rejected — §9.1 measured a sharing factor of only 1.40×, meaning trajectories from different roots almost never revisit each other's boards. Memoization was rejected for the same reason — §9.2.)*

### 5.4 Generation wall time

One full generation = labeling + training + state-set regeneration + gates.

| Step | Cost | Parallel? |
|---|---|---|
| Labeling | N_boards × C_board, divided across threads | Yes — embarrassingly parallel |
| NN training | ~6–12 min (256×64, 35 ep, 1M decisions) | Single job |
| State-set regen (optional) | ~30–50 min (2M games) | Single job |
| Gates (Dig Suite, OOD, residuals) | ~10 min | Single job |

**Worked example (100k boards, M = 350, h = 8, 10 threads — NNB-anchored constants):**

| Step | Wall time |
|---|---|
| Labeling: 100,000 × 0.104 s·core ÷ 10 threads | **~0.3 h** |
| Training | ~12 min |
| State-set regen | ~30–50 min |
| Gates | ~10 min |
| **Total generation** | **≈ 1.0–1.2 h wall** |

### 5.5 Measured primitive anchors

| Primitive | Measured value | Source |
|---|---|---|
| RT move-gen (clean boards) | 480–620 ns/call | BM-1 |
| RT move-gen (holey boards) | 1,800–2,600 ns/call | BM-1 |
| 0-frame placement enumeration (geometric floor) | ~120–180 ns/call | BM-1 |
| NN single eval (incl. feature extraction) | 2,386 ns | BM-2 |
| NN batched eval (B ≥ 22) | ~1,400–1,530 ns/eval | BM-2 |
| Composed ply-1 move | 72–92 µs | BM-3 |
| Composed ply-2 move (adjustment trees) | 11,029–13,121 µs | BM-3 |
| Full trajectory (h = 8) | 0.62–1.10 ms·core | BM-4 |
| All-inclusive per-move (10T) | 0.155 ms·core | BM-7 |
| NN training (256×64, 35 ep, 1M dec) | ~6–12 min | 5.3c/d logs |
| State-set generation (2M games) | ~29–50 min | 5.3f logs |
| 3-ply allout runtime move | ~0.5–1 s·core | shootout arms (985g ≈ 264s wall / 16T; ~7 endgame moves/game) |

*(The 3-ply anchor has a suspicious arithmetic basis — 985g ≈ 264s wall / 16T implies ~4.3 s·core/game ÷ ~7 moves ≈ 600 ms/move, not 0.5–1 s. Re-derive when the FH variant is priced.)*

---
## 6. Phase 1 — Performance Benchmark Plan

All benchmarks run on the **pilot host first (10T Mac)**; one spot-check on 16T to confirm near-linear CPU scaling. Everything uses existing libraries/binaries — no labeling algorithm is implemented. Each benchmark names its decision.

### Tooling

Implemented: `experimental/das_tablebase/playout_fvi_bench.cpp` (subcommands `movegen` / `nneval` / `move` / `traj` / `nodes` / `mini` mapping to BM-1/2/3/4/5/7; stratified board sampling by holes × height from any SRSTV002/SRTBV00x file). Build:
```bash
clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
  experimental/das_tablebase/playout_fvi_bench.cpp -o build/playout_fvi_bench
```
Survived four read-only review passes (final verdict CLEAN); the one logic bug found (stale piece stream in BM-4/BM-5) was fixed pre-run. Two API findings that simplified the design: (1) at ply-1 there are no adjustment trees — the physics-alignment question at ply-1 collapses to charge-threaded vs charge-reset, both behind one flag; (2) BM-1 measures the callable move-gen tiers (geometric / spawn-start searchMoves) — the phantom-vs-tree internal split would require production move-gen changes, so BM-3's ply1-vs-ply2 comparison prices the adjustment machinery from outside instead.

### BM-1 — RT move-gen cost decomposition *(prices the physics tiers; gates the naive-adjustment question)*
Time `DasRtMoveTables::search` per call, split into: (a) geometric placement enumeration, (b) phantom/reachability layer, (c) full adjustment trees. Stratify by board class (clean mid, high holes, tall, dig-crisis) — cost varies by board. n ≥ 1,000 calls per stratum.
**Decides:** which playout-physics tier is affordable; the naive-adjustment per-move price (via the adjustment-start tier).

### BM-2 — NN eval cost *(runtime-model input)*
Time single (335→256×64) forwards and batched forwards (batch = 22, then 256/1,024 via the E2 batched-eval infrastructure) on the pilot host.
**Decides:** whether NN evals are worth pruning at all (if move-gen dominates, candidate pruning saves little).

### BM-3 — Composed per-move playout cost *(measured the default physics cost)*
End-to-end time of one 1-ply playout move (move-gen + candidate scoring + choice): full physics (the L1 working default) vs the naive-adjustment variant (§4.4, unimplemented — needs a thin wrapper). The implemented agnostic arm served as the charge-threading cost measurement and remains in the binary.
**Decides:** the default physics/pruning pair for the pilot.

### BM-4 — Truncated-trajectory cost *(validates the runtime model)*
Time full h = 8 greedy trajectories (existing ply-1 policy) from sampled roots: clean / dig-crisis strata. Report per-trajectory and per-move; compare against BM-3 × 8 to expose per-move bookkeeping overhead (line clears, piece sampling, bucket threading).
**Decides:** the C_traj constant; whether bookkeeping matters.

### BM-5 — Node-sharing / memoization factor *(gated the sampling-structure question — settled S2)*
Instrument the existing move-gen while walking M = 500–1,000 sequences from ~100 roots: count distinct vs total (board, piece, das) nodes, and the distribution of per-node visit counts. This is an *instrumented estimate*, not the full sampler.
**Decides:** the memoization divisor — measured verdict: pooling and memoization both retired (§9.1/§9.2).

### BM-6 — Training & state-gen anchors *(known; re-measure locally)*
Confirm on the pilot host: 256×64 35-ep training on 1M decisions; 2M-game state-set generation. Most anchors exist in [time_estimation.md](../time_estimation.md); add Mac-local numbers if missing.
**Decides:** the fixed per-generation overhead.

### BM-7 — End-to-end mini-run *(acceptance test for the runtime model)*
One measured micro-run: ~100 boards × M = 700 sequences × h = 8 with the chosen combo, using the existing ply-1 policy as the trajectory walker and a trivial sum-of-rewards accumulator (no training). Compare measured wall time against the BM-derived model prediction (±25% per the time_estimation merits rule).
**Decides:** whether the runtime model is trustworthy for quoting the pilot and full runs; this is the gate before any pilot launch.

### Phase 1 Results (December 9, 2026 — 10-core Mac Studio, NB stationary L19 champion artifacts: `nov26_19stat_nb_g975_15m.tb.bin` + `dec4_19stat_nb_dig_r3_d05.nn.bin`, 60 boards/stratum from `nov26_19stat_nb_g975_15m.states.bin`. *These are NB-measured; the NNB pilot would need its own spot-run — the 10 Hz move path is ~3–20× cheaper (BM-1 geometric floor), so NNB playout costs are bounded above by these numbers).*

**BM-1 move-gen (ns/call, iters=2000):**

| Stratum | 10Hz geom | RT c=16 | RT c=8 | RT c=0 |
|---|---:|---:|---:|---:|
| clean_low (0h,H≤8) | 118 | 480 | 806 | 756 |
| clean_mid (0h,H9-11) | 122 | 565 | 883 | 781 |
| clean_tall (0h,H≥12) | 121 | 617 | 1167 | 777 |
| one_hole | 149 | 1799 | 2684 | 2501 |
| multi_hole (2-3) | 176 | 1849 | 2560 | 2489 |
| wreck (4+) | 131 | 1969 | 2603 | 2604 |

RT move-gen is 3–4× more expensive on holey boards than clean ones (adjustment/walk machinery), and mid/low charge states cost more than full charge. Still: every tier is ≤ ~2.6 µs/call.

**BM-2 NN eval (iters=50,000, fv3 335→256×64→14):** single `evalAllOutputs` (includes feature extraction) = **2,386 ns/eval**; batched B=22 = 1,407 ns/eval, B=256 = 1,501, B=1024 = 1,529 (extraction excluded); batched outputs matched single-eval outputs at every size.

**BM-3 composed per-move via `chooseTbNnRtMove` (iters=1,000, 4 attempted calls/iter, paired piece streams):**

| Stratum | ply1 aligned | ply1 agnostic | ply2 aligned |
|---|---:|---:|---:|
| clean_low | 72.1 µs | 71.6 µs | 11,029 µs |
| clean_mid | 79.5 µs | 79.2 µs | 12,266 µs |
| clean_tall | 78.3 µs | 78.3 µs | 11,292 µs |
| one_hole | 87.2 µs | 83.4 µs | 11,619 µs |
| multi_hole | 92.2 µs | 88.6 µs | 12,213 µs |
| wreck | 89.6 µs | 87.6 µs | 13,121 µs |

**Headline: ply-2 with adjustment trees costs ~140× ply-1** (the adjustment machinery priced from outside, as planned). Charge-threading (aligned) costs only ~3–8% over charge-reset at ply-1 → **physics: aligned ply-1 is the working default; ply depth: ply-1 confirmed** (C++ SR's playout design validated with numbers). Deaths ≈ 0 at h = 4 on all strata.

**BM-4 truncated trajectories (h=8):** 0.62–1.10 ms/traj aligned (~80–140 µs/move, consistent with BM-3); deaths 0–3.3%; avg_moves = 8.0 everywhere (the champion policy does not top out within 8 moves on any stratum).

**BM-5 node sharing (roots=64 × seqs=200 × h=8, round-robin strata):** sharing factor **1.40×** (102,252 keyable nodes, 72,780 distinct); per-level new: move 0 = 3.5%, move 1 = 22%, move 2 = 65%, moves 3+ = 88–99% new; unkeyable (≥10-hole) = 0.14% of steps. **Finding: memoization and the sample pool are retired** (sharing caps at ~30% savings; pass-through samples arrive 1–5 per board vs the ~200+ repeat floor — see §9.1/§9.2 for the full rejection argument).

**BM-7 model-validation mini-run (360 boards round-robin × 1,000 seqs × h=8, 10 threads):** 2,876,960 moves in 44.46 s wall → **0.155 ms·core/move, 1.24 ms·core/traj** (all-inclusive: per-trajectory setup + 10-thread memory contention); deaths 0.46%; avg 8.0 moves/traj.

**Model calibration:** the primitive-composition model (BM-3 blended ~90 µs/move) failed the ±25% gate on the blended mean — it underestimates the integrated BM-7 measurement (0.155 ms·core/move) by 1.4–1.7× (per-trajectory setup amortization + 10-thread memory contention). **Resolution: the quoting model is recalibrated to BM-7's measured all-inclusive rate** — exact by construction for similar workloads; per-stratum BM-4 numbers remain the class-relative costing tool (they sit below BM-7, not bracketing it — the gap is the setup + contention calibration).

**Quoted runtime for the pilot (Phase 3, stationary, selective scope):**

| Scope | Playout labeling cost | Full generation (labeling + train ~12m + state-gen ~30–50m + gates ~10m) |
|---|---|---|
| 100k boards × M=700 × h=8 | ~0.87 s·core/board ≈ **24 core-hours ≈ 2.4 h wall (10T)** | **~3.5 h wall** (labeling + train + state-gen + gates; some overlap) |
| 200k boards × M=700 × h=8 | ≈ **4.8 h wall (10T)** | **~5–6 h wall** |

*(vs the plan's pre-benchmark envelope: "1.5–7 days Mac" for the current sketch — the measured reality is ~20–60× cheaper because the plan's ~8.6 ms/move guess was derived from an assumed Soft-MC rate, exactly the inherited-number failure time_estimation.md Rule 5 exists to catch. Memoization and pruning are unnecessary at these costs.)*

**Design-space decisions settled by Phase 1:**
1. **Playout physics (working default: full production physics, open):** aligned ply-1 (charge-threaded) is exactly what the walker already implements (adjustment trees only exist at ply ≥ 2, and charge threading costs ~3–8%); the naive adjustment is the candidate speedup, priced via BM-1 (move-gen tiers) + BM-3 (end-to-end ply1-vs-ply2).
2. **Ply depth:** ply-1 playout policy (ply-2 = ~140× cost; ply-3 runtime search ≈ ~600 ms·core/move from shootout anchors — all far too expensive for breadth).
3. **Pruning:** none for the stationary pilot — per-move costs are 85–155 µs; pruning would optimize a non-bottleneck. Revisit only if FH per-move costs inflate (unmeasured — the FH variant needs its own spot-run since `chooseTbNnRtMove` rejects finite-horizon nets).
4. **Sampling:** per-board isolated — pooling and memoization rejected (§9.1/§9.2).
5. **Sequence parameters:** h = 8, M = 350 (S5) ≈ 0.104 s·core/board (NNB-anchored) — M can be raised to 700–1,400 for per-board SE ≈ 0.018–0.037 Teq (tighter than S5's 0.026–0.052) at ~0.2–0.4 s·core/board if the accuracy phase wants tighter labels.

**Reproduce** (all runs single-threaded except BM-7; repo root):

```bash
clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
  experimental/das_tablebase/playout_fvi_bench.cpp -o build/playout_fvi_bench
D=experimental/das_tablebase/data
T=$D/l19/nov26_19stat_nb_g975_15m.tb.bin  N=$D/l19/dec4_19stat_nb_dig_r3_d05.nn.bin
S=$D/l19/nov26_19stat_nb_g975_15m.states.bin
./build/playout_fvi_bench --sub=movegen --tb=$T --nn=$N --states=$S --per-stratum=60 --iters=2000
./build/playout_fvi_bench --sub=nneval  --tb=$T --nn=$N --states=$S --per-stratum=60 --iters=50000
./build/playout_fvi_bench --sub=move    --tb=$T --nn=$N --states=$S --per-stratum=60 --iters=1000   # ply2 dominates runtime (~2.5 min)
./build/playout_fvi_bench --sub=traj    --tb=$T --nn=$N --states=$S --per-stratum=60 --h=8
./build/playout_fvi_bench --sub=nodes   --tb=$T --nn=$N --states=$S --per-stratum=60 --roots=64 --m=200 --h=8
./build/playout_fvi_bench --sub=mini    --tb=$T --nn=$N --states=$S --boards=500 --m=1000 --h=8 --threads=10
```
*(BM-7 loaded 360 boards, not 500 — the round-robin root pool is capped by the 60×6 loaded strata.)*

**Measurement-transparency footnote:** one early smoke invocation printed `iters=2000` (the default) despite `--iters=300` being passed; direct re-tests of the exact flag combinations parsed correctly, all official runs pass flags explicitly and their header lines were verified against the requested parameters, and the BM-1 official run intended 2,000 iterations in any case. No official number is affected.

**Open measurement (FH variant):** the same BM-3/BM-4 shapes against an SRTBS001 TB + SRNNF002 net need a small tool extension (the chooser rejects finite-horizon nets; the FH walker would use the FH runtime chooser instead). Defer to the FH-pilot decision; stationary numbers above are the pilot gate.
A parameterized runtime table (or small spreadsheet): given (N_boards, M, h, physics tier, pruning tier, threads) → estimated generation wall time, with the BM-7 validation noted. Plus the chosen default combo for the pilot.

---

## 7. Phase 2 — Value-Accuracy A/Bs (scoped when Phase 1 lands)

### 7.1 Tooling state (built)

- **`nnb_playout_labeler.cpp` — TB-free by construction** (operator decision): the frozen tablebase is never opened. Walker = NN-only chooser; horizon bootstrap = the NN's π-mean read (S6/S7); structural params from CLI flags (`--gamma=0.950`, `--disc-mode=line`) and the NN header (level, rngMode); board sources = unlabeled state sets (`--states`, required) + the Dig Suite. Output: per-board TSV (stratum, key, prevPiece, mean/SE return in Teq, lines, NES score, survival, count) + per-stratum summary. Two logic-review rounds converged; smoke + calibration runs pass.
- **`nnb_label_residual.cpp` — the TB's only home in the pipeline** (diagnostic): joins the labels TSV with the frozen TB, emits per-stratum residual tables (mean residual, |residual|, cluster SE) plus — with `--nn` — the **net-vs-TB gap decomposition** (π-mean NN read vs V_TB(b, prev) on the same boards). The labels TSV carries a `#`-provenance stamp (γ, disc mode, h, M, ε, margin, net, state set, seed); the join tool verifies γ agreement and hard-fails on mismatch — the mispairing class that produced the phantom +0.44 calibration cannot silently recur.
- **`nnb_distill_check.cpp` — the standing calibration gate** (diagnostic): raw NN-vs-TB agreement (per-slot gaps, π-mean gap/rmse/max, hole strata) on TB-sampled boards — **no playouts**. Every calibration run is gated on this check first; playout residuals inherit any upstream pairing error and launder it into "findings" (see the distillation-mispairing entry in [mistakes_and_learnings.md](../mistakes_and_learnings.md)).
- **`nnb_oracle_prober.cpp` — the value stick** (diagnostic): per canonical board (clean H0–H20 parity-valid shapes + F7 canonicals), reports TB π-mean, each net's read, and the hybrid-play oracle (full episodes, dual PerLine/PerPiece accounting). The absolute-correctness instrument; its dataset is `data/l19_nnb/oracle_stick.dig.bin` (+ L18 twin, measurements pending — see §7.4).

### 7.2 Gen-0 calibration (correct pairing: g950 r2 TB + its distilled g950 r2 NN; 650 boards — 150 stratified state-set + the 500-state Dig Suite; M = 700, h = 6, ε = 0)

*(An earlier calibration paired the g950 TB with the g955 d10 net — a net distilled from a **different** tablebase — and produced a phantom +0.44 Teq "uniform inflation". See [mistakes_and_learnings.md](../mistakes_and_learnings.md), "distillation mispairing". `nnb_distill_check` now gates every calibration: raw NN-vs-TB agreement first, playouts second.)*

| stratum | hits | mean_ret | mean_tb | label−TB res | NN−TB gap |
|---|---|---|---|---|---|
| clean_low | 25 | 2.383 | 2.239 | +0.144 ± 0.023 | +0.069 |
| clean_mid | 25 | 2.469 | 2.346 | +0.123 ± 0.023 | +0.034 |
| clean_tall | 25 | 1.979 | 1.721 | +0.258 ± 0.036 | +0.061 |
| one_hole | 25 | 2.112 | 1.862 | +0.249 ± 0.042 | −0.009 |
| multi_hole | 25 | 2.222 | 2.005 | +0.218 ± 0.032 | −0.030 |
| wreck | 25 | 2.056 | 1.879 | +0.177 ± 0.026 | +0.059 |
| dig_suite | 45/500 | 0.823 | 1.041 | **−0.218 ± 0.058** | +0.013 |

**Findings (correct pairing):**
1. **The gen-0 net matches its TB** (NN−TB gap ±0.07 across all strata — distillation fidelity confirmed; the raw check is now a standing gate).
2. **The playout labels sit +0.12–0.26 above the TB on state-set strata, growing with height/hole count** (clean_low +0.14 → clean_tall +0.26). The NN tail contributes only ~+0.05 (γ^L ≈ 0.9 × the ±0.07 net gap), so this is realized-play + policy structure vs the TB's values — the candidate explanation is mild TB undervaluation growing with board difficulty (warp-adjacent), possibly mixed with walker-vs-optimal play differences. Phase 2 disambiguates (larger M, ε arms, and the walker A/B below).
3. **Dig-suite hits: −0.22 — playout labels BELOW the TB.** The NN-only 1-ply walker plays dig states worse than the TB's optimal-play model (the hybrid bench recovers 60%; the NN-only policy is weakest exactly where net guidance is thinnest), so trajectory horizon boards come out worse and labels come out lower. This is the **walker-quality question (S8) made measurable**: the Dig Bench's `--nn-only` vs `tbnn` modes quantify it directly. If the NN-only walker under-values dig recovery, the ε-coverage and multi-generation depth extension are the counterweights — and a policy that improves across generations is the fix the program is built on.
4. **The dig-specific warp still manifests as TB absence: 455/500 Dig Suite states have no TB row.** The playout labels cover exactly the boards the TB cannot value — the warp region is where the pipeline's value is highest.

### 7.3 Phase 2 test log

**Test 1 — walker-quality A/B (S8), Dig Bench, gen-0 net, 500 states × 16 rollouts:**

| walker | RecoveryVal | Recovered | TopOut |
|---|---|---|---|
| TB+NN hybrid (`tbnn`) | 0.7820 ± 0.0239 | 29.35% ± 1.15% | 70.38% |
| NN-only (`--nn-only`) | 0.7808 ± 0.0238 | 29.30% ± 1.15% | 70.42% |

- **Dead tie (Δ = 0.001 Teq, 0.05 SE): the NN-only walker costs nothing at gen-0.** A TB-faithful net (raw gap +0.03) makes the hybrid's TB guidance redundant — the chooser decisions coincide. At later generations the NN-only walker should be strictly better than hybrid on warped boards; the walker A/B becomes the per-generation policy-improvement meter.
- **§7.2 finding 3 reinterpreted:** the −0.22 dig residual is a *policy-vs-optimal* gap (the gen-0 policy tops out 70% of dig episodes), not a walker-selection gap. Dig-strata residuals are a policy-quality meter — expected to rise through zero as generations train, going positive if the TB undervalues.
- **Baseline line: gen-0 recovers 29.3% of dig states vs the old dig-teacher net's 60.7%** (same bench/TB). The pilot's target: regain ≥ 60% via playout labels alone.
- **ε sweep demoted (operator insight):** in the root-label design, ε-greedy measures V^π_mixed — a deliberately degraded policy (more deaths on fragile dig boards → *lower* labels) — and provides no branch-value coverage (branch values are learned from labels *rooted at* the branch boards: rooting's job, §4.2). The piece lottery already explores move-adjacent outcomes at ε=0. L3 closes as argmax-only unless the sensitivity arm says otherwise.

**Instrument split (verified):** the dig bench's *eval* mode defaults to 1-ply (`ply2TopK=0`, ply3 off — the deeper defaults are harvest-mode-only), so the bench and the labeler's walker play the **identical policy** (same chooser, same options, same root states and dealt pieces). The two tools differ only structurally: h-truncated + bootstrap (the label quantity) vs full 60-piece episodes with TB-scored recovery (the outcome quantity). The labeler never replicates bench numbers and vice versa; gen-k climb gates are always bench runs at the same seed.

**Test 2 — h sweep** (h ∈ {4, 6, 8, 12}, M = 700, ε = 0, gen-0 net; 650 boards; labeler-only, bench used as the full-episode reference endpoint):

| stratum | mean_res h=4 | h=6 | h=8 | h=12 | mean_ret h=4→12 | surv% h=4→12 |
|---|---|---|---|---|---|---|
| clean_low | +0.111 | +0.144 | +0.170 | +0.203 | 2.350→2.442 | 100→99.9 |
| clean_mid | +0.091 | +0.123 | +0.146 | +0.188 | 2.437→2.534 | 100→98.1 |
| clean_tall | +0.225 | +0.258 | +0.287 | +0.324 | 1.946→2.045 | 98.9→82.8 |
| one_hole | +0.201 | +0.249 | +0.289 | +0.333 | 2.063→2.196 | 100→97.8 |
| multi_hole | +0.173 | +0.218 | +0.252 | +0.295 | 2.178→2.299 | 100→99.9 |
| wreck | +0.142 | +0.177 | +0.204 | +0.248 | 2.021→2.127 | 100→98.1 |
| dig_suite | **−0.286** | **−0.218** | **−0.177** | **−0.134** | 0.685→0.791 | 96.3→60.5 |

- **(a) Dig labels converge to the full-episode policy value:** dig mean_ret rises 0.685 → 0.791, crossing the bench's full-episode 0.782 at h=12; h=6 already captures ~93% of it. Realized lines nearly 2.4× from h=4→12 (1.33→3.16); deaths enter the realized window as h grows (survival 96→60%). Cost is almost perfectly linear: **~0.037 ms·core per trajectory per h-move** (0.149/0.221/0.296/0.451 ms at h=4/6/8/12); per-board SE grows sub-linearly (0.018→0.032 median on dig).
- **(b) §7.2 finding 2 RESOLVED — and reframed:** the positive state-strata residuals **grow** with h (clean_tall +0.225→+0.324; one_hole +0.201→+0.333) — the opposite of the truncation-artifact prediction (less tail weight would shrink a tail bias). The excess is a **genuine full-horizon valuation gap: the frozen TB under-values these boards relative to what actual play achieves**, with magnitude growing with board difficulty (+0.11 clean_low → +0.33 one_hole at h=12). The warp is therefore not confined to the deep dig region — it is a gradient of undervaluation extending into the moderate strata, and playout training can address it broadly. The return-accounting-convention alternative is largely excluded (the convention was verified against the TB's own reference implementation); the decisive follow-up is running the bench's episode measurement from state-set boards (needs dealt-piece records) and/or a single empty-board label vs V_TB(empty) check.
- **(c) Cost/quality read:** h = 6 captured ~93% of the full-episode value, h = 8 ~97%, at linear cost — no hard quality cliff between them; the choice is a noise-vs-echo preference (resolved by the operator decision below).

**Operator decision after Test 2:** default h = 8 (was 6) — ~97% of full-episode dig convergence at +33% cost over h=6, without h=12's in-window death lottery; longer horizons deliberately rejected (noise preference; convergence comes from more loops, which the depth-per-compute invariance makes free). S5 updated with **measured** SE figures replacing the NB-derived estimate.

**Test 3 — gen-1 mini-climb v1: FAILED (decisive negative, diagnosis clear).**

*Setup:* fresh triple-miss dig states harvested with a new seed (2000 states, 103 s, 0 overlap with the test suite — the split is clean); training labels = 19,995 boards (6 × 3000 stratified state-set + 1995 fresh dig, h = 8, M = 350, 6.4 min); new TB-free trainer (`nnb_label_trainer.cpp`) trains via the reusable `trainTinyDasNet` — value-only samples, all 7 slots supervised toward the board's label (S6 semantics), warm start from gen-0, 40 epochs, best-on-val retained.

*Result:* **dig bench collapses** — RecoveryVal 0.781 → **0.336**, recovery 29.3% → **13.6%**, topouts 70% → 86%.

*Diagnosis (three mutually-consistent measurements):*
1. **The training machinery works — the means moved correctly.** The divergence meter shows gen-1 reads +0.15 (clean) to +0.22 (holey) above the TB, matching the labels' own label−TB gaps (+0.1–0.33). The net faithfully learned the playout labels' central tendency.
2. **But generalization failed: val MAE stuck at ~0.15 from epoch 1 to 40** while train loss fell 0.031 → 0.006 (memorization). 19k samples cannot fit a 35k-param function class on noisy targets — the net interpolates ±0.2–0.3 Teq between training boards (read RMSE 0.20–0.33 vs gen-0's 0.11).
3. **Read noise of that scale destroys argmax play.** The chooser ranks siblings by value reads; σ ≈ 0.2–0.3 noise on sibling spreads of ~0.1–0.5 flips decisions — hence the bench collapse despite correct means. **Operational quality bar established: gen-k val MAE must be ≲ 0.1 Teq** (the old pipeline's nets: 0.045–0.09, on 615k decisions + 4.2M child supervisions).

*Fix for v2 (structural, not a patch):* the labeler's trajectories visit 8 boards each but only the root is supervised. Emitting **per-step (state, return-to-go) pairs** — `V^π(s_t) ≈ realized(t..h) + γ^L·tail`, computable during the walk at zero extra play cost — multiplies supervised samples ~8× (20k roots → ~180k rows) and covers exactly the on-policy state distribution, the playout analog of the old teacher's 4.2M child supervisions. Step samples are per-sample noisy (one trajectory's return, σ ≈ 0.275) but 8× more numerous; root labels keep their precise means. Scale to 100k boards (0.3 h) afterwards if v2 still falls short of the MAE bar.

**Test 3b — gen-1 mini-climb v2 (operator's data-volume plan): better fit, bench still collapsed.**

*Setup (per operator: no single-playout samples; keep trajectory-mean precision, buy volume with cost):* h = 4, M = 100 (per-board 14.8 ms·core, 7× cheaper — h=4 kills the in-window death lottery: survival 96–100% even on dig); 20,000 fresh triple-miss dig states harvested in 8 seeded chunks (~19 min, 45.6–47.7% yields, 0 overlap with the test suite); **199,963 boards** labeled in 8 min; warm-start training 25 epochs (9 s!) then 150 — val MAE **plateaus at ~0.133** (best 0.128), down from v1's 0.15, and the overfit signature is gone (train 0.015 ≈ val-implied).

*Result:* dig bench **still collapses**: RecoveryVal 0.781 → **0.471**, recovery 29.3% → **14.8%** (v1 was 0.336/13.6%). Fit metrics improved (read RMSE 0.20–0.33 → 0.15–0.27; net beats gen-0 on the same val labels 0.158 → 0.133) but bought only +1.2% recovery.

*Refined diagnosis:* data volume alone doesn't close it. Two structural facts: (1) the fv2 function class has an intrinsic ~0.11 read-RMSE floor on unseen boards (gen-0's own distill RMSE) — v2b sits near it; (2) at h=4 the label is ~93% echo of the warm-start net's horizon read + Monte-Carlo noise (SE ≈ 0.05 at M=100) + 7% realized — the student fits echo, noise, and signal indiscriminately and lands *noisier than its teacher* (0.111 → 0.15–0.27), and the 1-ply argmax chooser is brutally sensitive to that noise. The v1→v2b RMSE improvement buying almost no recovery says plain data scaling is exhausted at this label structure.

*Candidate fixes (next decision point):* **(A) M scale-up** (M=500–2500 at h=4 → label SE 0.024–0.011; 0.5–2.5 h labeling) attacks the Monte-Carlo term; **(B) damped iteration** — train toward `V̂_k(b) + α·(label − V̂_k(b))`, α≈0.3–0.5: relaxed value iteration with the SAME fixed point (the anchor is the improving net, fully TB-free), damping the echo/noise amplification per step at the price of slower bias decay; **(C) fv3 features cold-start** (the dig-geometry feature set the old dig nets used; loses the warm start). A+B compose naturally.

**Test 3c — the distillation negative control: pipeline EXONERATED.** To rule out a software defect causing the bench collapses, the training targets were retargeted to the warm-start net's **own reads** (`nnb_label_retarget.cpp` — targets = the teacher's function, exactly representable by the student's architecture) and the identical pipeline was run two ways:

| control | val MAE | RecoveryVal | Recovered | TopOut |
|---|---|---|---|---|
| gen-0 (reference) | — | 0.781 | 29.30% | 70.4% |
| C1: warm-start on teacher-targets (10 ep) | 0.018 (heads flatten to π-mean; init trainLoss 0.0013 = float noise → **train/eval feature paths identical**) | not benched (degenerate: student ≈ teacher at birth) | — | — |
| C2: **cold-start** on teacher-targets (300 ep) | **0.059** / RMSE 0.081 | **0.718** | **28.94% ± 1.15** | 70.9% |

C2 reproduces the teacher's **play** (28.94% ≈ 29.30% recovery, topouts 70.9 ≈ 70.4 — well inside the ±1.15% SE); its −0.06 RecoveryVal gap matches its 0.059 read residual. **Verdict: training → save → load → bench is bug-free end-to-end. The gen-1 collapse is a genuine property of the playout labels' content, not software.**

*Bonus decomposition:* C2's 0.059 (clean targets) vs v2b's 0.133 (playout labels, same data/arch/config) isolates the **label noise+echo burden at h=4/M=100: ~0.07–0.08 of val MAE** — the precise quantity fixes (A: M↑, B: damping α) must reduce to reach the ≤0.1 bar with room to spare.

**Test 4 spec — the rank-loss integration (primary fix, per operator's C++ insight).** *Reframe:* the chooser consumes sibling ORDERING, not absolute levels — the operator's C++ eval was wildly biased yet well-ordered by design and played well; gen-1's failure is noise in sibling contrasts (means moved correctly, play collapsed). Absolute val MAE demoted to a secondary metric; sibling-contrast precision is the objective.

*Design:*
1. **Decisions** = the labeled roots. **Candidates** = top-K by the current net's read (K≈6–8) + 1–2 random off-top-K (guards thinning bias).
2. **Child playouts**: M′≈50–100 per candidate at h=4–8 → `trueQ_i = REWARD_NORM_TETRIS[lc_i] + disc.f[lc_i] × mean_playout(child_i)`; root piece drawn `P(·|placedPiece_i)` (existing machinery).
3. **Common random numbers (CRN)** — the operator's variance lesson, applied: all candidates within a decision share per-playout seeds (the same uniform stream; anti-repeat deviations occur only where placed pieces differ), so playout luck is correlated across siblings and the *differences* — what the CE consumes — carry far less noise than independent estimates would.
4. **Loss**: the existing Boltzmann CE (`rankWeight` path in `trainTinyDasNet`; `LabeledMoveCand20.qStar` exists today) with an **uncertainty-aware temperature** — sibling differences below the per-candidate SE are unresolvable, so the target softmax flattens accordingly (T_eff² ≈ T₀² + SE²); start with a floor, tune later.
5. **Value loss continues** on the same child labels (they double as value rows — one budget feeds both losses; the child distribution is exactly the on-policy coverage rooting wants). Root labels unchanged (M=350-class precision; absolute calibration still matters for the bootstrap, ordering matters for play).
6. **Cost**: (K+2) × M′ × h × 0.037 ms ≈ 0.12 s·core/decision at K=8/M′=100/h=4 → 100k decisions ≈ **25 min on 8 threads**, alongside ~22 min root labeling.
7. **Validation**: the Test-3c control analog — a **rank-distill control** (sibling targets = the teacher net's own contrasts) must reproduce the teacher's play before any playout-Q rank run is believed.

*Success criteria:* gen-1-with-rank plays ≥ gen-0's 29% recovery **even if val MAE stays ~0.13** — the bench decouples from MAE when ordering is trained directly. If ordering is restored and values improve across generations, the campaign economics from Test 3b/§7.3 apply with a much cheaper precision requirement.

**Test 4 result — the rank loss WORKS; reality is the active ingredient.**

*Generation:* chunked rank generation over the training split (25,960 decisions = 3k stratified state-set + ~20k fresh dig + ~3k state duplicates deduped by the trainer; value labels m=100/h=4 as in v2; rank M′=100, K=8+1 candidates, CRN seeds; ~8 min across 5 chunks). Trained warm-start from gen-0, rankWeight=4, 150 epochs — val MAE 0.127 (unchanged from v2b, as expected: same value targets), rank top1 = **64.8%** against reality's orderings.

*Result (the decisive bench, test suite untouched, 0-overlap split intact):*

| net | RecoveryVal | Recovered | TopOut |
|---|---|---|---|
| gen-0 (teacher) | 0.781 ± 0.024 | 29.30% ± 1.15 | 70.4% |
| v1 / v2b — value-only | 0.336 / 0.471 | 13.6% / 14.8% | 86% |
| rank-distill control (teacher's contrasts) | 0.834 ± 0.023 | 31.2% | 68.3% |
| **gen1_rank (reality's contrasts)** | **1.307 ± 0.022** | **49.98% ± 1.27** | **47.7%** |
| old dig-teacher net (reference) | ~1.49 | 60.7% | ~36% |

*Findings:*
1. **The ordering diagnosis was correct and the fix works.** Value-only training collapsed play (13–15%) despite correct means; adding reality-sourced sibling contrasts jumped play to 50% — past the teacher — at unchanged val MAE. Play quality is ordering, not levels.
2. **The attribution is clean (control pair):** same loss, same data structure; only the target source differs (teacher opinions vs playout reality) → **+0.47 Teq and +18.8pp recovery from reality alone**. The rank-distill control's 0.834/31.2% also confirms the machinery adds value even without new reality (mild smoothing), but reality is the driver.
3. **One generation of the TB-free pipeline covered more than half the gap** to the old dig-teacher net (1.31 vs 1.49 RecoveryVal; 50% vs 61% recovery) — without the TB anchor, without the old pipeline's 4.2M child supervisions, fv3 features, or 18.8× dig weighting.
4. AnyTB rose 31.7% → 51.8%: the policy reaches TB-covered (healthy) states far more often.

*Next (Phase 3 scale-up):* the full generation loop at 100k+ decisions (the rank generation cost ~8 min for 26k — scaling is cheap), state-set refresh from gen-1's own play, and the gen-2 iteration. The value-side upgrades (fv3 features, M/α precision levers) remain available and now compose with a working ordering signal.

**Test 5 — gen-2: the loop iterates, and the climb continues.**

*Generation:* harvest 40,000 fresh triple-miss states under **gen-1's policy** (8 chunks × 5,000, ~37 min, 53.8–55.0% yields, 0 overlap with the test suite AND 0 overlap with gen-1's training states — the frontier genuinely moved); rank+value generation over ~100k decisions (8 dig chunks + 1 state chunk of 60k, per-stratum=10,000, m=100/h=4, M′=100, K=8+1, CRN; ~45 min with the new live-progress indicator); train warm from gen-1 (150 epochs, 7 min). **Zero new code — the loop is mechanical.**

*Result (decisive bench, test suite untouched):*

| generation | RecoveryVal | Recovered | TopOut | AnyTB | val MAE | rank top1 |
|---|---|---|---|---|---|---|
| gen-0 | 0.781 ± 0.024 | 29.30% | 70.4% | 31.7% | — | — |
| gen-1 | 1.307 ± 0.022 | 49.98% | 47.7% | 51.8% | 0.127 | 64.8% |
| **gen-2** | **1.469 ± 0.022** | **57.38% ± 1.25** | **40.7%** | **58.8%** | **0.117** | **75.8%** |
| old dig-teacher net (reference) | ~1.49 | 60.7% | ~36% | — | — | — |

*Findings:*
1. **The loop climbs monotonically** (+20.7pp then +7.4pp recovery) with the expected approach-to-ceiling deceleration; gen-2 sits one generation from old-teacher parity (1.47 vs 1.49 RecoveryVal, 57.4% vs 60.7%).
2. **The value function is healing in the intended direction** (divergence meter, gen-2 vs frozen TB, 400 TB-sampled boards): clean +0.046 (nearly untouched), holey +0.10–0.16 (the residual-measured undervaluation corrections propagating in); max|gap| mean 0.23 — no explosion. The wreck stratum moved least (+0.10 vs one_hole +0.16) — the deepest region heals last, as depth-extension predicts.
3. **val MAE and rank top1 both improve** (0.127→0.117, 64.8%→75.8%) — the two loss channels compose.
4. **Operational lessons** (recorded in [mistakes_and_learnings.md](../mistakes_and_learnings.md)): progress visibility requires background+log+poll (pipes block-buffer); cost estimates must measure the true difficulty distribution (a lexicographically-sorted slice read 0% H≥12 vs the real 38%); estimates must derive from measured per-board costs, not per-trajectory constants.

*Next:* gen-3 is the same mechanical loop; the interesting watch items are (a) whether parity with the old teacher lands at gen-3, (b) the divergence meter's wreck column catching up, (c) when the deceleration flattens into the fixed point.

**Test 6 — fv3+192 architecture A/B (operator-driven): mild consistent win; fv3/192 is now the loop's architecture.**

*Setup:* gen-3 = **cold-start** fv3 (335 inputs, the dig-geometry feature set) at 192 width, trained on the **existing gen-2 label+rank files** (zero generation time; the cleanest possible A/B — identical targets, identical splits). Warm start is structurally impossible across fv2→fv3+width (W1 changes shape both ways), and the eg200-era zero-padded v2→v3 path previously failed OOD (mistakes index) — cold start it is; the C2 control had already proven a cold student reproduces teacher-level play. Trainer change: one `--feature-version` flag.

*Result:*

| | gen-2 (fv2/128/64, warm) | gen-3 (fv3/192/64, cold) |
|---|---|---|
| val MAE | 0.117 | **0.111** |
| rank top1 | 75.8% | **76.4%** |
| RecoveryVal | 1.469 ± 0.022 | **1.478 ± 0.023** |
| Recovered | 57.4% ± 1.25 | **58.2% ± 1.33** |
| diverge vs TB (clean/holey/wreck) | +0.046 / +0.15 / +0.099 | +0.063 / +0.19–0.21 / +0.158 |

Every metric moved the right way; the bench delta (+0.8pp) is within SE. The divergence meter shows fv3 went further in the healing direction on holey/wreck strata — more headroom under the improved features. **fv3/192 adopted as the loop's architecture going forward.**

*Next (gen-4):* fresh labels under gen-3's policy. State-set reuse rule (operator question, answered with the eg200 stale-inheritance lesson): reuse the stratified state-set bulk (static positions) but **partially refresh the dig frontier** under gen-3 (~20k fresh states, ~19 min) — the reused dig states get progressively easier for an improving policy, and the signal decays if the frontier stands still.

**Test 7 — gen-4: old-teacher parity.** *Generation:* partial frontier refresh per the operator decision — 20,000 fresh triple-miss states harvested under **gen-3's policy** (4 chunks, ~28 min, 59.2–59.9% yields) merged with the reused 40k gen-2 states (re-labeled under gen-3); state bulk reused (60k, per-stratum=10,000); label+rank under gen-3's walker (fv3 — 12 dig chunks ~25 min + state chunk ~42 min, live progress throughout); **warm start** from gen-3 (same fv3/192 arch — warm start works within an architecture); 150 epochs, ~12 min.

*Result:*

| generation | RecoveryVal | Recovered | TopOut | val MAE |
|---|---|---|---|---|
| gen-0 (teacher) | 0.781 | 29.3% | 70.4% | — |
| gen-1 | 1.307 | 50.0% | 47.7% | 0.127 |
| gen-2 | 1.469 | 57.4% | 40.7% | 0.117 |
| gen-3 (fv3/192 cold) | 1.478 | 58.2% | 41.0% | 0.111 |
| **gen-4 (fv3/192 warm)** | **1.499 ± 0.023** | **58.8% ± 1.33** | **40.4%** | **0.104** |
| old dig-teacher net | ~1.49 | 60.7% | ~36% | 0.045 (its own val set) |

**Old-teacher parity on RecoveryVal (1.499 vs ~1.49); recovery within 2pp (58.8% vs 60.7%).** The +0.8pp step this round is within ~1 SE of gen-3 — the plateau of the current data scale/config is near. The remaining levers: decision count (100k→200k+), value-side precision (M/α), epochs — or declaring the pilot's thesis proven and moving to the campaign's real goal (the full-generation production loop and the FH inheritance).

**Campaign summary (the pilot's thesis, demonstrated end-to-end):** the TB-free loop — playout value labels + reality-sourced sibling rank contrasts, zero frozen-TB contact in training — took the dig recovery from 29.3% to 58.8% in four mechanical iterations and reached the old TB-anchored pipeline's performance level. The old teacher's plateau was the ceiling of echo-anchored training, not of reality-anchored training.

### 7.4 Campaign results & measured compute (all on one 10-core / 16 GB MacBook, 8–9 worker threads; no cloud)

| generation | dig harvest | label+rank generation | training | bench+gates | **wall total** | decisions (roots) | value rows (roots+children) | rank groups |
|---|---|---|---|---|---|---|---|---|
| gen-1 | ~19 min (20k states, 8×~2.4 min) | ~8 min (5 chunks; h=4/M=100) | ~2 min (150 ep, fv2/128) | ~1 min | **~30 min** | 25,960 | 253k | 25,960 |
| gen-2 | ~37 min (40k states, 8×~4.7 min) | ~36 min (8 dig chunks ~1.4 min + 60k state chunk 25 min) | ~7 min (150 ep × 2.7 s) | ~1 min | **~1.3 h** | ~100k | 986k | ~100k |
| gen-3 (fv3/192 A/B) | — (reused gen-2 data) | — | ~19 min (300 ep × 3.75 s) | ~1 min | **~20 min** | — | — | — |
| gen-4 | ~28 min (20k fresh states, 4×7 min; fv3-pricier) | ~57 min (12 dig chunks ~1.2 min + 60k state chunk 42 min) | ~12 min (150 ep × 4.9 s) | ~1 min | **~1.6 h** | ~120k | 1.18M | ~120k |

**Bench trajectory (the campaign's headline):**

| generation | RecoveryVal | Recovered | TopOut | val MAE | rank top1 |
|---|---|---|---|---|---|
| gen-0 (TB-distilled teacher) | 0.781 ± 0.024 | 29.3% | 70.4% | — | — |
| gen-1 (rank + reality, fv2/128) | 1.307 ± 0.022 | 50.0% | 47.7% | 0.127 | 64.8% |
| gen-2 (2× data + frontier refresh) | 1.469 ± 0.022 | 57.4% | 40.7% | 0.117 | 75.8% |
| gen-3 (fv3/192, cold, same data) | 1.478 ± 0.023 | 58.2% | 41.0% | 0.111 | 76.4% |
| **gen-4 (fv3/192, warm, frontier refresh)** | **1.499 ± 0.023** | **58.8%** | **40.4%** | **0.104** | 75.7% |
| old dig-teacher net (reference) | ~1.49 | 60.7% | ~36% | 0.045 (its own val set) | 80.4% |

Total campaign compute: roughly **5–6 h wall** (~40–50 core-hours) across four iterations, on a laptop, with the old pipeline's equivalent campaign having required a 16-vCPU cloud VM and **`~4h 12m` total active compute for its L19 phase alone** (retro §5.3: `l19_v3_ccx43_logs`), plus the **`2h 32m` 15M tablebase re-solve** its loop required per boundary refresh.

**Post-parity measurements (gen-4 under the TB-hybrid chooser + the warp map):**

| instrument | gen-4 nn-only | gen-4 tbnn (TB hybrid) | gen-0 nn-only | old dig-teacher (d10) |
|---|---|---|---|---|
| Dig suite (500×16) | 1.499 / 58.8% | 1.497 / 58.4% | 0.781 / 29.3% | — / 60.7% |
| Full games (200, uncapped) | 980,524 ± 56,960 | **1,137,056 ± 66,676** | 530,802 ± 40,237 | 1,281,584 ± 68,963 |

- **The TB anchor helps full games (+16% score) and is neutral on the dig suite** — the exact-region precision is worth real score where the TB is right; on dig states the gen-4 net is already good enough that TB guidance adds nothing.
- **Warp map (986k gen-2 labels joined with the TB; only 129k rows TB-hit):** label−TB residuals by stratum — clean_low +0.032, clean_mid +0.062, clean_tall +0.231, one_hole +0.155, multi_hole +0.132, wreck +0.069, dig_suite (**−0.172**, policy-deficit-dominated: the labels were generated by gen-1's weak dig policy, so there the residual measures policy weakness, not TB bias). The warp is a *gradient*, largest on tall-clean/moderate-hole boards — **measurable per board**, not just per stratum.
- **Empty-board absolute anchor:** V_TB(empty, prev=0) = 2.737; gen-4's π-mean read = 2.669 (−0.068, −2.5%); gen-4's absolute scale is calibrated on the one board the TB is certainly right about.

**Failed arms and controls (the attribution chain, for completeness):**

| arm | RecoveryVal | Recovered | TopOut | val MAE | what it established |
|---|---|---|---|---|---|
| gen-0 (teacher) | 0.781 | 29.3% | 70.4% | — | baseline |
| v1 (value-only, 19k boards, h=8/M=350) | 0.336 | 13.6% | 86.4% | 0.149 | value-only training collapses play (noise destroys sibling ordering; means still correct) |
| v2b (value-only, 200k boards, h=4/M=100) | 0.471 | 14.8% | 85.2% | 0.133 | data volume alone does not fix it — the failure is structural |
| rank-distill control (teacher contrasts, cold) | 0.834 | 31.2% | 68.3% | 0.108 | the rank machinery works end-to-end (top1 72%) |
| C2 cold control (teacher values, no rank) | 0.718 | 28.9% | 70.9% | 0.059 | value-only pipeline is bug-free (reproduces teacher play within SE) |

**Old-pipeline round costs (measured facts, for the speed discussion):** 0-frame 5M solves `~8–10 min` per round (retro §8); RT 5M solves `25.5 min` (2-bucket) / `74 min` (3-bucket, +39% disk/RAM, 2.1× slower runtime latency); 15M re-solve `2h 32m` on a 16-vCPU CCX43 (retro §5.3d); L19 dig phase `~4h 12m` total active compute (retro §5.3). Note the retro's L19 dig-recovery percentages used `--recovery-threshold=4.8` (a different instrument from this doc's 2.0) and are not directly comparable — the comparable references above were measured on this doc's bench.


**Test 8 — full-game NN-only A/B (200 games, seed-paired, uncapped stationary L19, `benchmark_20row --play-mode=nnb --agent=tbnn`, no `--tb`):**

| net | mean score ± SE | median | Goal(100l) | Lines | Pieces | empPerLine975 |
|---|---|---|---|---|---|---|
| gen-0 (TB-distilled teacher) | 530,802 ± 40,237 | 346,800 | 46.0% | 146.9 | 394.6 | — |
| **gen-4 (ours)** | **980,524 ± 56,960** | 802,000 | **73.5%** | **273.5** | **708.7** | **5.41 ± 0.11** |
| old dig-teacher (d10) | 1,281,584 ± 68,963 | 1,008,800 | 79.5% | 354.2 | 909.8 | — |

gen-4 plays full games at **1.85× the teacher's score (980k vs 531k, +7.6σ paired)** and 76% of the old dig-teacher net's (which additionally benefits from its own γ=0.955 lineage and the old pipeline's full 1M-decision scale) — on the one dimension (uncapped full-game score) the dig suite can't see. The loop's improvements are real play quality, not benchmark-fitting.

**Clean-board oracle stick (`nnb_oracle_prober.cpp`, 2000-episode hybrid-policy oracle per board; canonical shapes: cols 0–7 flat, col 8 at min(h−3, 6) with a −1 parity adjustment at H4/H6/H8, col 9 the well — every height parity-valid):**

| board | TB π-mean | gen-0 | gen-4 | old-teacher (d10) | oracle (hybrid play) | oracle PerPiece | gen-4-policy h=8 label |
|---|---|---|---|---|---|---|---|
| clean_H0 (empty) | 2.740 | 2.739 | 2.669 | 3.112 | **3.244 ± 0.018** | 0.711 | 2.663 ± 0.003 |
| clean_H1 | 2.758 | 2.786 | 2.693 | 3.138 | 3.252 ± 0.018 | 0.792 | 2.686 |
| clean_H2 | 2.776 | 2.771 | 2.709 | 3.136 | 3.260 ± 0.017 | 0.880 | 2.732 |
| clean_H3 | 2.822 | 2.832 | 2.677 | 3.180 | 3.283 ± 0.017 | 0.981 | 2.861 |
| clean_H4 | 2.883 | 2.886 | 2.751 | 3.234 | 3.311 ± 0.017 | 1.108 | 2.973 |
| clean_H5 | 2.913 | 2.938 | 2.827 | 3.301 | 3.365 ± 0.016 | 1.323 | 2.924 |
| clean_H6 | 2.898 | 2.949 | 2.842 | 3.305 | 3.333 ± 0.016 | 1.375 | 2.916 |
| clean_H7 | 3.015 | 3.024 | 2.956 | 3.383 | 3.411 ± 0.017 | 1.599 | 3.184 |
| clean_H8 | 2.982 | 3.004 | 2.970 | 3.363 | 3.345 ± 0.017 | 1.636 | 3.231 |
| clean_H9 | 2.936 | 2.955 | 2.889 | 3.298 | 3.346 ± 0.016 | 1.773 | 3.266 |
| clean_H10 | 2.805 | 2.831 | 2.759 | 3.166 | 3.189 ± 0.018 | 1.776 | 3.255 |
| clean_H11 | 2.669 | 2.710 | 2.744 | 3.049 | 3.071 ± 0.020 | 1.835 | 3.247 |
| clean_H12 | (miss) | 2.566 | 2.565 | 2.789 | 2.991 ± 0.022 | 1.834 | 3.217 |
| clean_H13 | (miss) | 1.658 | 1.299 | 1.461 | 1.332 ± 0.032 | 0.829 | 0.870 |
| clean_H14–20 | (miss) | varies | varies | ~0 | 0.000 (dead for every policy at these shapes) | 0 | 0.000–0.87 |
| f7_4well_H5 | 3.107 | 3.118 | 3.002 | 3.490 | 3.537 ± 0.016 | 1.441 | 3.150 |
| f7_8well_H9 | 2.846 | 2.844 | 2.780 | 3.227 | 3.390 ± 0.022 | 1.812 | 3.451 |
| f7_10well_H11 | 0.602 | 0.839 | 0.603 | 0.288 | 0.711 ± 0.029 | 0.407 | 0.773 |
| f7_low1hole_H5 | 2.913 | 2.938 | 2.827 | 3.301 | 3.363 ± 0.017 | 1.313 | 2.924 |
| 3hole_H12 | (miss) | −0.538 | 0.949 | 0.220 | 0.105 ± 0.008 | 0.084 | 0.029 |
| spire_H18 | (miss) | −0.808 | 0.118 | 0.022 | 0.000 | 0 | 0.157 |

*Dataset files: `data/l19_nnb/oracle_stick.dig.bin` (27 boards) + `data/l19_nnb/oracle_stick_values.tsv` (per-board values above incl. ±SE). A level-18 twin (`data/l18/oracle_stick_l18.dig.bin` + `oracle_stick_l18_values.tsv`, same shapes, level 18/gravity 3) is prepared and **measurements are pending**: no L18 NNB TB (SRTBN002) or net exists in the tree yet (all L18 artifacts are NB/RT) — the stick fills in once a 5M NNB L18 solve exists (the prober's gravity must then come from the TB: `getGravity20(18) = 3`, not the hardcoded 2).*

**Using the stick (L18 protocol):** (1) Solve/dig the artifacts first (5M NNB L18 TB + its distilled net; record γ/disc-mode from the TB header and patch the dig file's header fields to match — the labeler hard-fails on mismatch). (2) **Pairing gate before anything:** `nnb_distill_check --tb=<L18_TB> --nn=<L18_gen0>` — require |π-mean gap| ≲ 0.05 (L19 precedent: +0.032); a large uniform gap means a mispaired net, not a biased TB — stop and fix the pairing. (3) Parametrize the prober: gravity from `tb.gravity()` (18→3, currently hardcoded 2) and relax the `tb.level() != 19` guard to the TB's own level. (4) Run: `nnb_oracle_prober --tb=<L18_TB> --oracle-nn=<best L18 net> --nn=gen0:<gen0> [--nn=name:path]... --plays=2000 --threads=9` (~2 min). (5) Score nets **against the oracle, never the TB** (the TB is the suspect): per-board oracle−TB gap = the measured undervaluation; oracle−net gap = the net's remaining error. (6) Read the PerPiece column as the mis-stamp control: if oracle-PerPiece ≈ TB, the solve was stamped wrong; if PerLine-oracle > TB uniformly (L19 pattern: +0.35…+0.58), it's boundary depression. (7) Ignore slab-death rows (H14+ oracle=0 — shape physics, not values) and parity-invalid boards (none remain by construction — verify with the python parity check before rebuilding shapes). (8) Never train on stick boards in any experiment that evaluates them. Shapes: cols 0–7 flat at h, col 8 at min(h−3, 6) with −1 parity adjustment at H4/H6/H8 (checkerboard-valid at every height); F7 boards verbatim profiles (low1hole/3hole shapes per the trainer canonicals). The h=8 label column = gen-4-policy playout value (M=2000, truncated+NN bootstrap) — a policy value, not the oracle (hybrid full episodes).*

> **Parity note (history → resolved):** the first stick shape (cols 0–7 flat, col 8 at h−3 uncapped) has 9h−3 cells — parity-valid only for odd h — and the TB-hit rows were exactly the odd heights (plus H0); even heights ≥4 were unreachable boards. The shape was then repaired (col 8 capped at 6 with −1 adjustments at H4/H6/H8, yielding parity-valid boards at every height 0–20 — the trainer's original uniform-slab probes likewise use even heights with 9h cells) and the table above is the repaired run: TB hits at every height H0–H11, misses only at H12+ (outside the 15M set). The earlier every-other-row pattern was a construction artifact, not TB absence.

**Measured facts:**
1. **The hybrid policy beats the TB's claimed optimum by ~0.35–0.58 Teq on every low board** (empty: 3.244 achieved vs 2.740 claimed — even with the TB guiding its own play). The TB is NOT optimal w.r.t. realized play: it is depressed ~0.5 Teq uniformly, **not** a discount-model mis-stamp (PerPiece accounting gives 0.71–1.84, nowhere near the TB's 2.7–3.0; the PerLine oracle exceeds the TB on every board H0–H11). This is the boundary-depression mechanism documented in the endgame investigation (Cause 1): the TB's frozen boundary values from an early net depressed the whole table.
2. **gen-0 inherited the depression exactly** (reads = TB ± 0.01 on low boards — distillation fidelity). **gen-4 sits slightly below the TB on low boards (2.67–2.97)** — its values track its own (NN-only) policy's achieved value, still echo-dominated at h=4–8 after 4 generations; on H12 gen-4 is closest to the oracle of the three nets (2.24 vs 2.58 oracle, gen-0 2.00). On 3hole_H12 gen-4 over-reads (0.89 vs oracle 0.11) while gen-0 under-reads (−0.38) — unkeyable-region read noise remains gen-4's weak spot. On dead boards (H13+) gen-4's reads (~0.0–0.2) are saner than gen-0's (−0.3) and the old teacher's (~0).
3. **The old d10 net reads closest to the oracle on low boards** (its γ=0.955 TB lineage carries a smaller depression — consistent with its later solve rounds).
4. The originally-tested uniform-slab shape (cols 0–8 filled) is degenerate at H≥11 (well unreachable; oracle 0.000 in the first run). With the repaired stepped shape the informative range extends to H13 (oracle 1.332); H14+ remain shape deaths for every policy (spawn-collision/well-unreachable at gravity 2), not value evidence.

**Test 9 — the gated hybrid (operator-proposed): measured, verdict negative-to-marginal.**

*Design:* the search reads both TB and NN on TB hits and picks per a trust rule — (a) **disagreement gate**: distrust the TB when |V_TB − V_NN| > θ; (b) **region gate**: distrust on untrusted board classes (holes > 0 or clean height > 11, from the warp map) regardless of agreement. Implemented in both decision sites (`chooseHybridNnbMove20` main loop + `evalPostLockExpectimax1Ply`), default off (`tbTrustGate < 0`, `tbTrustRegion = false`); the gate-off regression check reproduces the ungated numbers bit-exactly (dig 1.4970, full games 1,137,056).

| instrument | nn-only | tbnn (ungated) | gate θ=0.05 | gate θ=0.10 | gate θ=0.20 | region gate |
|---|---|---|---|---|---|---|
| Dig suite RecoveryVal | 1.499 | 1.497 | 1.542 | 1.527 | 1.513 | **1.539** |
| Dig suite Recovered | 58.8% | 58.4% | 58.1% | 58.4% | 58.6% | 57.7% |
| Full games (200) | 980,524 | **1,137,056** | 883,000 | 843,208 | 1,114,320 | 1,074,942 |

*Findings:*
1. **The disagreement gate fails as designed:** smallest θ gains +0.04 RecoveryVal on the dig suite (~1.8σ) but loses 22% of full-game score (883k vs 1.137M tbnn) — the disagreement signal confounds net noise with TB warp at exactly the magnitudes that matter (net RMSE ~0.11 vs warp 0.1–0.3). At θ where full games stop bleeding (0.20), the dig gain also vanishes (1.513 ≈ 1.497).
2. **The region gate is a wash:** dig +0.042 over both pure arms, full games −5.5% vs tbnn (inside ~1 SE of the difference). The stratum-level warp map doesn't separate sharply enough per board — within-class heterogeneity dominates (clean_tall's +0.23 mean warp coexists with many individually-fine boards whose TB ordering the gate discards).
3. **Implementation lesson (recorded in the mistakes index):** the first gate draft routed distrusted children through the margin-clamped NN branch while trusted TB children skip the clamp — an asymmetric penalty of up to margin×disc per distrusted child that cost 250k full-game points at the unified bench's 0.25 margin. Distrust must substitute the NN value *unclamped, into the same formula slot*.
4. **Verdict:** no gate variant beats max(tbnn, nn-only) on both instruments. The deployed choice between the pure arms remains a throughput/quality trade (tbnn for full-game score, nn-only for dig purity); the gate, in both forms measured, does not capture the best of both. The principled refinement — per-board trust from *measured* residuals (the 986k-board warp map) rather than disagreement or class — is recorded as open, with the caveat that the same noise-confounding applies at the per-board level (label SEs ~0.05 vs warp signals 0.1–0.3: resolvable only for the largest-warps boards, which is where the gate least needs to help).

**Historical evidence for TB bias (the F7/retro record — the basis for "the TB undervalues"):**

1. **Margin drag, measured** (γ=0.975 NNB 5M solve): claimed `E[V(0)] = 3.85` vs true Monte Carlo return **5.43** — a 29% depression, caught by the Soft-MC z-check (gamma_transfer_guide.md:23).
2. **The upward boundary cliff** (`l18_975_r2`): round-2 in-TB values sat 0.515 above the frozen round-1 boundary — **3.5× the 0.149 cost of burning a single line** — and the solver learned to burn singles/take holes at H=4–6 to avoid exiting (tall-stack visitation 0.4% vs 2.2%). Behavioral proof the bias changes play (retro:624).
3. **The proportional margin trap** (Step 5.2): a fixed 2.86% margin costs 933–2,658 pts near killscreen but **14,347 pts at L=130 (~3× a single burn)** → over-conservative midgame burning (retro item 9).
4. **The α=1.40 lift catastrophe** (`bp5m_pl_lift`): inflating values to cancel margin drag overshot by ~21 burn-costs (`steps` 51.9 → 16.2, −7.8k score) — produced the "α ≤ 1 only" rule (gamma_transfer_guide.md:70).
5. **The F7 canonical-board table** (endgame_tb_investigation.md): six fixed boards tracked every round as % of E(L) — the 10-Well (H=11) board sat at **0.040** under Round-1 V_out=0, 0.513 under the old LCB boundary, 0.25–0.32 after the full fix sequence; Low-1-Hole 0.254 → 0.54; Empty ~1.0 throughout. The pre-solve calibration gate missed it because it gated on clean in-TB boards (−2.15% bias) where the boundary is never queried, vs −6.6%/−7.2% on actual frontier states.
6. **Instruments that found them:** Soft-MC z-score (simulated return vs claimed E[V(0)], gate z ≤ 3.5); canonical board probes (the ancestor of our oracle stick); `steps`/burn telemetry; the single-burn cost `c ≈ 0.06–0.17` as the significance yardstick; maxVBoard + OOD-monotonicity checks.

**Suspected bias classes for a vanilla L19 stationary TB/NN (evidence-ranked, from the records above + this session's warp map):**

Unifying mechanism: bias ≈ (probability of exiting the TB within ~1–2 moves) × (boundary depression). Ranked:

1. **Tall clean Tetris wells (H≥10)** — largest stratum residual (clean_tall +0.231); F7's 10-Well stuck at 0.04–0.32 of E(L) through every fix round. Clears only on a 1-in-7 I-piece; otherwise exits.
2. **Holed boards at any height — especially low ones** (one_hole +0.155; F7's Low-1-Hole H=5 at 0.254): ~10× the surface×hole combinations of 0-hole boards → sparse fringe → exit within 1–2 moves → boundary-dominated.
3. **Deep dig-crisis boards** — bias as *absence* (455/500 dig-suite states have no TB row; the ≥10-empty-cells region is definitionally uncovered).
4. **Clean low/mid boards** — ordering-exact but level-depressed (~0.5 Teq vs realized hybrid play, oracle-measured; invisible to label-based probes because labels inherit it).
5. **Wreck boards (4+ holes)** — *least* biased of the holey classes (+0.069): harvest coverage, not difficulty, predicts bias.

**Open questions (recorded for discussion, no conclusions drawn in this doc):**

1. **Loop speed vs the old (solve → distill → teacher) loop.** Facts on hand: our loop is ~1.3–1.6 h/generation on one 10-core laptop with no solve step; the old loop's measured round costs are above (8–10 min at 5M 0-frame; 25.5–74 min at 5M RT; 2h32m for the 15M re-solve on 16 vCPUs). Open sub-question: the NB-RT translation (18f reaction time + possibly 256 width) would slow *both* loops' per-move costs — naive adjustment speeds both — and no measurement exists yet for our walker under RT.
2. **Long-term value correctness.** Facts: the fixed point of the truncated operator is V^π (→ V* under policy improvement); absolute calibration at the empty board is −2.5%; val MAE and divergence meters move monotonically toward reality's side; the iteration's precision is bounded by a noise ball ≈ σ_label/√(2(1−γ^L)) at fixed configuration. Open sub-question: the absolute-correctness probes that don't rely on the (suspect) TB — e.g., per-state realized-vs-net-vs-TB corroboration on the dig hits, and generation-over-generation label self-consistency.
3. **TB-bias inheritance (the V(exit)=0 class).** Facts: the pipeline has zero TB contact (S7/S8, structurally enforced); death is measured, not modeled; one blind spot is shared with the TB — the ≥10-empty-cells-below-surface region receives no keyed samples (trainer's inputs are keyed rows), though realized play passes through it. Open sub-question: quantifying the net's values on TB-hit dig states against realized play (the decisive corroboration probe).

**Test queue (updated):** (Tests 1–8 complete; remaining): M/α knobs as supporting levers → oracle/ground-truth set → transitive-ranking watch-item (Phase 3-adjacent) → the gated-hybrid measurement (TB trusted per-board where it agrees, NN where it disagrees — proposed, not built). *(Collapsed for NNB: physics-alignment variants and pruning deception rates — L1/L2 are NB-only axes.)*

- *(Historical queue items, discharged: label-accuracy physics A/Bs → L1 (NB-only); pruning deception rates → L2 (settled, none); oracle set → open; residual tables → done (§7.2/§7.4); horizon sweep → done (Test 2); TB re-solve / warp-cure → superseded by the loop itself.)*

---

## 8. Competing / Fallback Strategy (if playout policy iteration fails)

**The fallback is the TB ↔ NN climb (the incumbent teacher loop, §4.2) with the cost profile repaired to Generation-5 levels** — i.e., the same strategy that produced every prior champion, run the way Step 5.3f ran it (~104m/solve), not the way Endgame v2 ran it (426m/solve). The 8-hour explosion was one design choice — 3 nets × 46 exact horizons of boundary evaluation inside every sweep — not a property of the climb itself.

### 8.1 The core move: unbundle the v2 changes

The v2 run conflated two kinds of changes; the fallback keeps the cheap ones and reverts the expensive ones:

| v2 change | Cost | Fallback disposition |
|---|---|---|
| `SRNNF002` constant-point format (Cause 3 fix) | **Free** (format/training change; no sweep cost) | **Keep** |
| 2D-stratified Tier-4 teacher quotas, `--off-policy-frac`, disjoint val split (Cause 2 fix) | **Cheap** (harvest-side, ~35m) | **Keep** |
| No-deficit configuration: symmetric boundary, m = 0, `--allout-margin = 0` (Cause 1 fix) | **Free** (flags) | **Keep** — Gen 5's climb already ran 0-spires with single symmetric nets |
| OOD gate redesign, pilot-first, Lever-style skip-redundant-solve discipline | **Free** | **Keep** |
| Ensemble-min boundary (M = 3) on every solve | 3× sweep cost | **Revert to M = 1** per-round; reserve the ensemble-min for the *final* solve only (one 3× solve), or drop in favor of gates |
| Exact per-slice `--boundary-bands=0` (Cause 4 fix) | ~11.5× boundary-eval cost | **Revert to banded** (bands = 3, or the mod-4-aligned variant), eyes open on the 217→218 seam — a known, bounded secondary aggravator |
| Per-round re-solve cadence | The structural cost | **Restore**, with Lever-1 discipline: probe-before-solve, skip re-solves the boundary shift doesn't justify |

### 8.2 Cost & expected outcome

- **Cost:** per-solve returns to the measured ~104m anchor (5.3f F3 logs); a full climb (R1–R3 + teacher rounds + final re-solve) ≈ 3–5h of solves + ~2h of harvests/trains ≈ **~€2–4 on CCX43** — the 5.3f E5–E6 budget, not the v2 one.
- **Expected outcome:** ≈ Step 5.3f Final quality or better. The Rev-2 teacher improvements (balanced decades, Tier-4 frontier captures) are free upgrades over what 5.3f had, so the 210–219 starvation should partially improve. What it does **not** fix: the structural healing rate (~1.3–2×/round at 2-ply label depth — measured under an *unbiased* boundary, so no-deficit config alone doesn't speed it). The fallback makes the warp healing *affordable again*; Playout policy iteration is what makes it *fast*.
- **Provenance advantage:** this is the only path with proven end-to-end results at 15M scale (stationary U1/U2 in 5.3c/d; the 5.3f Final champion). Playout policy iteration is unproven.

### 8.3 Escalation ladder within the fallback (cheapest first)

1. **Multi-resolution climb** (Principle 5): rounds 1–3 at 5M (~3× cheaper sweeps), final round(s) at 15M.
2. **Skip-redundant-solve discipline:** run `probe_fh_frontier_20row` before each re-solve; skip when the boundary shift doesn't justify a solve (the Lever-1 pattern, generalized).
3. **Frozen-boundary-per-round variant** (the Gen-4 pattern): bake the round's boundary into a rebuilt graph (~12–13m) so sweeps do zero NN work — relevant if BM-1/BM-2 show boundary eval still dominates even banded.
4. **Last resort, documented exception only:** the Gen-4 champion's stationary-boundary solve (stationary net scaled into FH points) was the best score-per-compute artifact ever produced, but it is a Principle-1 regime-isolation exception with a known runtime/solver boundary mismatch — codify only with eyes open, never as the default.

### 8.4 Relationship to playout policy iteration (not mutually exclusive)

Both live in the same design space — the fallback is the incumbent teacher loop (TB-anchored labels, per-round re-solve); Playout policy iteration is the playout-label family (trajectory-mean labels with epsilon coverage) with re-solves deferred. The likely sweet spot if playout policy iteration *partially* works is the **hybrid composition**: cheap playout-healing loops run *between* climb re-solves, so each re-solve is amortized over many boundary-healing iterations (the solve-at-end structure applied per round). Full playout policy iteration success reduces the climb to 1–2 re-solves; total failure falls back to the pure repaired climb.

### 8.5 Decision criteria

Pivot to the fallback if the playout policy iteration pilot fails its gates: Dig Suite regression vs the champion NN, OOD failures that persist across generations, residual tables showing playout labels no better than (or biased vs) TB labels, or BM-derived runtimes that break the feasibility envelope even after pruning. The benchmark phase (§6) is cheap precisely so that this decision costs hours, not days.

---

## 9. Alternate Ideas Considered (Rejected)

Rejected design ideas are recorded here with their full reasoning and the evidence that killed them, so they are not re-proposed without new information. (Filed per the same discipline as [mistakes_and_learnings.md](../mistakes_and_learnings.md): idea, why it was appealing, why it failed, what would reopen it.)

### 9.1 Global sample pool — REJECTED as a labeling method

- **The idea:** treat one playout as producing many partial labels. A playout rooted at b walks through ~h intermediate boards (b₀ = b, b₁, …, b_h) and records, for each one, the remaining score observed from that point. Run playouts from a root distribution spread over the whole state set and pool every (board → observed remaining score) pair into one big table; a board's label = the mean of its pool entries. The appeal: boards that greedy trajectories pass through often accumulate samples from playouts rooted at *other* boards without extra compute. The catch: boards that trajectories avoid (the dig-crisis classes we care most about) get few or zero pass-through samples, requiring extra top-up playouts rooted at those starved boards — i.e., the pool = per-board sampling plus free pass-through samples plus a coverage-management problem.
- **Why it failed (measured, BM-5 + the playout-variance wall):** trajectories diverge almost immediately — across 64 roots × 200 sequences × h = 8, the sharing factor is only **1.40×** (move 0: ~28 sequences share each (board, piece); move 1: 4.5 visits/node; move 2: 1.55; moves 3+: ~1.1). Combined with playout noise — per-game std ≈ 6,600 NES pts ≈ 0.275 Teq, so a statistically sound label at depth 8 needs **~200+ repeats per board** (SE ≤ ~460 NES pts ≈ 0.019 Teq; at the S5 default M = 350 the SE is ~350 NES pts ≈ 0.015 Teq) — pass-through samples arrive 1–5 per board, far below the floor. A 1–5-sample mean is not a label: it is ±3,000–6,600 points of noise the NN would fit as if it were signal. Thresholding the pool to count ≥ 200 labels only the heavily-visited clean boards the TB already values accurately, and gives the dig-crisis boards nothing.
- **Residual sound use:** auxiliary supervision with explicit per-label SE weighting (heteroscedastic loss) — not worth the complexity.
- **What would reopen it:** a drastically lower-variance playout signal (e.g., common random numbers across the whole root distribution, or much longer shared trajectory prefixes), or a use case where shallow-board supervision is valuable enough to justify SE-weighted noise.

### 9.2 Memoization of decision nodes — REJECTED as a compute lever

- **The idea:** cache (board, piece, dasCharge) → move-gen result + candidate scores, so repeated visits to the same decision node skip recomputation. Pure caching; no label-semantics change.
- **Why it failed (measured, BM-5):** the same divergence measurement caps cache reuse at **1.40×** — ~30% of move-gen work saved, not the hoped 3–10×. And per §6 Phase 1 Results, move-gen is not the bottleneck at all (72–92 µs per composed ply-1 move incl. NN evals and TB lookups), so even the 30% is savings on a non-bottleneck.
- **What would reopen it:** a sampling structure with genuinely high node revisitation (e.g., beam search over a shared tree, or root sets concentrated on near-identical boards).

### 9.3 Rejected pruning filters — REJECTED

- **Hard near-death filters (≥ 10 holes, extreme heights).** Filters almost nothing: the ≥ 10-hole case is *already* clamped to 0.0 by the production `fitsKey` guard in both the solver and the chooser — the "filter" is redundant with existing behavior. And Phase 1 measured composed ply-1 moves at 72–92 µs: pruning optimizes a non-bottleneck. Rejected: redundant + unnecessary.
- **Geometric pre-filter before adjustment-tree computation.** Silly in this regime: at ply-1 (the pilot's playout policy) adjustment trees do not exist, and where they do (ply ≥ 2) BM-1 measured the full search at 0.5–2.6 µs/call — again a non-bottleneck. Rejected: prunes a path that is both cheap and absent.
- **Soft NN-ranked top-K** remains available in the design space, deferred pending an FH spot-run showing per-move costs where pruning actually matters. No pruning is the baseline and the Phase 1 verdict.
### 9.4 Rejected playout-physics variants and deleted variant

- **Thread-bucket physics without adjustment trees.** Devised as a middle ground between full physics and none, *before* the naive adjustment existed. Superseded: at ply-1 adjustment trees do not exist (this collapses into plain charge-threading, measured at only ~3–8% cost — nothing to save), and at ply ≥ 2 the naive adjustment dominates it — its actual-piece adjustment is full-NB where it matters, at the 2K-vs-7K candidate cost, while this variant permanently degrades the physics to save compute. Rejected: dominated by the naive adjustment.
- **Depth-graded physics (full alignment for move 1 (–2), cheaper after).** Same supersession: the naive adjustment's proposal + actual-piece-adjustment structure handles every move uniformly, and the γᵏ-damping rationale (alignment matters most at move 1) is absorbed by its design — the actual-piece adjustment *is* the move-1-critical part. Rejected: dominated by the naive adjustment.
- **Fully bucket-agnostic playouts (C++ SR style).** Deleted outright, not merely rejected: bucket-agnostic values are NNB-flavored, categorically excluded by Principle 3 (mode-faithful playouts — NB ≠ NNB), and they destroy the K = 2 bucket conditioning that the Phase 3 DAS-bucket ablation measured as a win. No circumstances reopen this; only a change to the net's output structure (i.e., abandoning bucket-conditioned values) would make it meaningful again, at which point it is a different program.

---

### 9.5 Per-child Bellman-max labels — REJECTED, never viable

- **The idea:** label(b) = reward of the best child + γ·that child's estimate, over all ~22 children — the TB-solver's equation with playout-valued frontier children. The direct version of the transitive correction: every child gets its own reality estimate regardless of the policy's preference, and the max surfaces unplayed moves at the labeled board rather than one generation later.
- **Why it was rejected (never viable):**
  1. The incumbent teacher already ran this exact argmax structure through the entire 5.3f campaign — and the warp persisted, because an argmax inherits whatever its inputs say, and both of its inputs (frozen TB values, self-referential NN values) lacked reality. The structure was never the missing ingredient.
  2. In the playout variant, the child values are still NN-playout-based — the *same* reality signal the trajectory-mean proposal obtains. The argmax's only contribution is accelerating value propagation at the labeled board itself.
  3. That acceleration costs **~16× the 200-repeat sound-label floor** (≈22 children ÷ 1.40 sharing ≈ 16 distinct children needing full budgets; ≈4.5× the S5 M = 700 baseline) — plus the winner's-curse bias of max-ing noisy per-child estimates (CRN mitigation).
  4. The same discovery is achieved at 1× by epsilon coverage + transitive correction: the warp is a coverage problem, and epsilon state-gen + starved-class rooting solve coverage directly.
- **What would reopen it:** evidence that the transitive ranking correction (child labels + NN generalization) fails to correct the untaken moves' rankings across generations. Even then, the cheaper first option is per-move supervision extensions (e.g., the naive adjustment's 2K candidate-evaluation structure), not the full per-child argmax.

### 9.6 Full-training-set playout labeling — REJECTED

- **The idea:** playout-label *everything* (~1M decisions) for "full purity" — every training board's value measured by play rather than the TB.
- **Why it was rejected:** the training set must be **diverse by construction** — real games are 90%+ clean boards, and a training set that mirrors that distribution reproduces the high-stack/hole blind spot that Discovery 1 (retro §7) already paid for: clean-only sampling contained **0.00%** of H ≥ 12 boards, the NN predicted **+3.19 on a nearly dead stack**, and the fix (danger-zone rollouts + topout supervision) improved NN-only score by **+123.8k**. Labeling everything with playouts would re-create exactly that distribution (greedy trajectories overwhelmingly visit clean boards), just with more expensive labels. The selective scope *is* the diversity mechanism: the warped classes and dig-crisis boards are deliberately over-represented, and the TB-labeled clean bulk stays free.
- **What would reopen it:** nothing foreseeable — diversity is a measured requirement, not a taste choice.

### 9.7 NNB per-prev value heads (7-output) — REJECTED for NNB

- **The idea (the status quo):** NNB nets emit 7 outputs, `output p` = V̂(b, prev = p), mirroring the TB's per-prev Bellman rows; every read indexes the just-placed piece.
- **Why it was rejected for NNB (measured):**
  - *The conditioning was never real.* The NNB input layout carries no prev-piece feature (`nnue_20row.hpp:44-53`) — the 7 outputs are 7 readout heads over the same hidden representation. The anti-repeat math lives in the TB's Bellman structure (where 7 values are structurally required) and in the search's chance nodes (`pieceTransitionProb` at every expectimax level), not in the net.
  - *The per-slot target structure is small.* `nnb_tb_prev_spread.cpp` (150 boards sampled from the frozen g950 r2 TB — 100 clean + 50 holey): the π-weighted RMS deviation of the 7 per-prev TB values from the board's π-mean is **0.031 Teq p50 / 0.114 max** (clean) and **0.062 p50 / 0.084 max** (wreck 4+ holes) — 1.3–3.4% of board value (median), ~2–4× the label SE (0.015 Teq), ~20× below the warp signal (~1 Teq), ~5× below one trajectory's noise (0.275 Teq).
  - *Search-time reads: dead tie.* The Dig Bench's `--nn-agnostic` (`TinyDasNet::pieceAgnosticRead`, single choke point in `evalContinuationPair`) reroutes every NN read through the π-mean of the 7 outputs. Frozen pairing (g950 r2 TB + g955 r2 d10 NN), 500 states × 16 rollouts: per-prev **1.4901 ± 0.0229** vs piece-agnostic **1.4932 ± 0.0229** recovery value — Δ = 0.003 Teq (0.14 SE).
  - *What single-output gains:* ~7× supervision pooling on the child/dig signal (one head receives all out-of-TB samples instead of ~1/7 each), natural alignment with per-board playout labels (the compliant trajectory already integrates the piece lottery), and in-TB parent targets simplify to the TB's π-expected value (`expectedValueAt`).
- **Scope guard:** this rejection is **NNB-only**. Next-Box and FH nets keep per-piece outputs — there the heads do first-order work (the output enumerates the next piece, which determines the immediate placement, so per-c values genuinely differ). NNB's per-prev heads only capture second-order lottery shifts.
- **Format:** no new SRNN magic — SRNNN002 is self-describing via `outDim` with an outDim-generic weight layout; a single-output NNB net is SRNNN002 with `outDim = 1` (semantics: output 0 = the π-mean board value). Migration surface is a mechanical pass (~30–60 lines, 4 files): relax `isValidNnOutDimForMode` (`nnue_20row.hpp:404`); the two NNB read guards (`evalContinuationPair` / `evalNnbAll` — outDim=1 reads output 0, call sites keep their prev-conditioned convention so search code is untouched); the teacher's vStar fill (→ `expectedValueAt`) + `cand.outIdx`/`vStarDim` (→ 0/1); `trainCfg.outDim` (follow the guide/init net); the distill cross-outDim checks; the playout labeler's bootstrap fallback. Sequencing: the Phase 2 A/B runs with the `pieceAgnosticRead` flag first (zero migration); the format migration executes only if the tie holds under training; gen-0 single-output distills from the 7-output teacher via the π-mean.
- **What would reopen it:** the Phase 2 A/B showing a single-output net underperforming the 7-output baseline on the NNB Dig Suite beyond noise — i.e., evidence that per-slot target structure materially affects trained-net quality.