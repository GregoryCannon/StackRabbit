# 20-Row Level 19 No-Next-Box Tablebase + Neural Network Retrospective

**Audience:** Humans reading about what we built, what worked, what failed, and why each design decision mattered.  
**Scope:** Isolated Level 19 No-Next-Box engine (`experimental/das_tablebase/nnb/`, pure Delayed Auto Shift at 10 Hz, zero mid-air adjustments).  
**Companion technical log:** [docs/tetris_20row_nnb_plan.md](tetris_20row_nnb_plan.md) (complete experiment ledger and exact command parameters) and [docs/remote_vm_compute.md](remote_vm_compute.md) (ephemeral cloud workflow).

---

## 1. Executive Summary & Headline Results

### Glossary for Section 1
- **No-Next-Box Tetris:** Playing Nintendo Entertainment System (**NES**) Tetris without seeing the upcoming piece in the preview box. Every piece must be placed using only the current board and the current falling piece.
- **Delayed Auto Shift:** The classic NES sideways auto-repeat mechanic (holding left or right charges a counter and then shifts at 10 Hz, once every 6 frames). Here we model pure 10 Hz placement reachability with zero mid-air adjustments.
- **Tablebase (TB):** A large lookup table storing precomputed optimal expected future scores for millions of reachable Tetris boards, solved offline via dynamic programming.
- **NNUE (Efficiently Updatable Neural Network):** A compact, fast neural network (here `128 × 64` hidden units, 171 KB on disk) trained via supervised learning to approximate the tablebase's values whenever a game steps onto a board outside the tablebase.
- **Tetris Rate:** The percentage of all cleared lines scored via 4-line Tetrises (higher means cleaner stacking and far more points per line).
- **100-Line Goal Rate:** The percentage of Level 19 games that survive all 100 lines (lines 130 to 229, representing the entire Level 19–28 phase before the Level 29 killscreen).
- **Held-Out Test Set (`seed = 700,000`):** 2,000 fixed games never looked at during training, tuning, or model selection, run once at the very end to verify that gains are real and not overfit to our validation games (`seed = 30,000,000`).

### Why We Built a Dedicated No-Next-Box Engine
Playing NES Tetris without a next-piece preview is fundamentally different from normal Next-Box play. In normal play, seeing the next piece lets you safely build temporary overhangs or awkward shapes because you already know the next piece will resolve them. Without a preview, every move is a bet against all 7 possible next pieces under the real NES randomizer (which strongly penalizes immediate piece repeats).

Simply taking our existing 20-million-board Next-Box tablebase and averaging over the 7 possible next pieces performed poorly (`241.7k` at 1-ply and `301.8k` at 2-ply on validation), because Next-Box tablebases are filled with boards that only make sense when you already know what comes next. Solving the true No-Next-Box Bellman equation directly — and pairing a 15-million-board tablebase with a 171 KB NNUE and selective 2-ply / 3-ply rescue search — produced a massive leap:

### Headline Results on Untouched Held-Out Games (`seed = 700,000`, 2,000 Paired Games, Level 19 NES)

| Engine & Search Configuration | Mean Score (± Standard Error) | Median / 90th Percentile | 100-Line Goal | Avg Lines | Tetris Rate | TB Hit Rate | Wall Time per Move (16 Cores) |
|---|---:|---|---:|---:|---:|---:|---:|
| Production StackRabbit 1-ply heuristic (`eval1ply`, no TB) | `102,811 ± 2,106` | `77.6k / 236.8k` | `2.60%` | `29.3` | `50.31%` | — | `0.0006 ms` |
| Standalone 171 KB NNUE (zero TB, 1-ply) | `277,316 ± 3,118` | `332.8k / 422.0k` | `48.80%` | `73.0` | `56.15%` | — | `0.0033 ms` |
| 15M TB + NNUE, 1-ply | `298,142 ± 3,125` | `357.6k / 438.0k` | `55.85%` | `76.7` | `57.89%` | `90.30%` | `0.0028 ms` |
| 15M TB + NNUE, 2-ply on all-out turns (`top-6`) | `334,975 ± 2,660` | `378.4k / 440.4k` | `72.15%` | `86.3` | `57.69%` | `90.93%` | `0.0146 ms` |
| 15M TB + NNUE, 2-ply on all-out turns (`all`) | `340,425 ± 2,546` | `379.2k / 440.4k` | `75.05%` | `88.1` | `57.39%` | `90.67%` | `0.0459 ms` |
| 5M TB + NNUE, 3-ply selective beam (`6×3`) | `349,119 ± 2,227` | `378.0k / 436.8k` | `82.25%` | `91.8` | `56.09%` | `86.29%` | `0.2312 ms` |
| **15M TB + NNUE, 3-ply selective beam (`4×4`)** | **`351,817 ± 2,320`** | **`380.8k / 440.4k`** | **`80.60%`** | **`91.1`** | **`57.29%`** | **`91.01%`** | **`0.1409 ms`** |
| **15M TB + NNUE, Uncapped 2-ply (`200` games)** | **`1,213,090 ± 66,809`** | **`971.6k / 2.94M`** | `79.50%` | **`316.9`** | `56.63%` | `90.09%` | `0.0525 ms` |

**Key headlines:**
- **3.42× higher score than production `eval1ply`** (`351,817` vs. `102,811`, `+249,005` points) on the exact same 2,000 held-out games, with zero overfitting compared to validation (`351,127`).
- **Beats production StackRabbit *with* Next-Box preview:** On the same Level 19 benchmark, full production StackRabbit (`200 ms/move`, with Next-Box preview) averages `338.3k` (`55.1%` Tetris rate). Our No-Next-Box engine averages **`351.8k` (`57.3%` Tetris rate)** with zero piece preview while running over 1,000× faster.
- **Over 1.2 million average score uncapped:** Without the 100-line cap, our 15-million-board model averages **`1,213,090` points (`316.9` lines)** on held-out games (and the more survival-focused `γ = 0.960` variant averages **`1,351,232` points / `359.2` lines** on validation).
- **Even the tiny 171 KB NNUE alone** (zero tablebase, ~3 microseconds per move) reaches **`277,316`** on held-out games (`2.70×` `eval1ply`).

---

## 2. The Biggest Mathematical Breakthrough: Storing `V(board, previousPiece)` Instead of `V(board, currentPiece)`

### Glossary for Section 2
- **NES Piece Randomizer (Markov Transition):** Unlike modern bag-randomizer Tetris, the NES randomizer rolls a piece at random and, if it matches the *previous* piece, re-rolls once. That creates a 7×7 Markov transition matrix where repeats occur roughly 2/64 to 4/64 of the time instead of 1/7 (~9.1/64).
- **Exact Bijection:** A one-to-one mathematical equivalence — two formulations that compute the exact same optimal strategy and exact same expected game values, with zero approximation loss.
- **Target Spread:** The difference between the highest and lowest of the 7 output values for the same board. A huge spread forces a small neural network to memorize sharp, jagged jumps between pieces.
- **Mean Absolute Error:** The average size of the prediction error between the NNUE and the ground-truth tablebase (lower is better).

### Why Naive Scalar `V(board)` Failed First
Our earliest pilot stored a single scalar number per board (`V(board)`), which implicitly assumes every piece draw is independent of the last piece. Under the true NES randomizer, knowing what piece you just placed matters enormously: after placing an `I` piece, your chance of immediately getting another `I` drops from `10/64` to `2/64`. Storing only one value per board cannot represent that anti-repeat effect.

### Why `V(board, currentPiece)` Hurt Neural Network Learning
The standard textbook way to include Markov piece memory is storing 7 values per board indexed by the *current* piece waiting to be placed: `V(board, currentPiece)`. We built and solved 5-million-board tablebases this way first — and hit a wall when distilling them into our 171 KB NNUE:
- On a high right-well stack ready for a Tetris, holding an `I` piece is worth **+2.0 full Tetrises more** than holding an `S` or `Z` piece on the exact same board!
- Every board therefore had a massive median target spread of **`2.056`** across its 7 outputs.
- On top of that, evaluating any move at runtime required calling the NNUE to predict all 7 outputs of the landing board and then taking a weighted average over the 7 next pieces.

### The `V(board, previousPiece)` Reparameterization
We realized we could shift the value index by one half-step — storing **`V(board, previousPiece)`**, the expected future score *immediately after locking* `previousPiece` to leave `board`, *before* the next piece spawns:

$$V(b, p_{\text{prev}}) = \sum_{c=0}^{6} P_{\text{NES}}(c \mid p_{\text{prev}}) \max_{m \in \text{Moves}(b, c)} \Big[ r(\text{lines}_m) + \delta(\text{lines}_m) \cdot V(b'_m, c) \Big]$$

This is an **exact mathematical bijection** with `V(board, currentPiece)` — the Bellman solution and optimal policy are 100% identical down to floating-point precision (verified in unit tests). Yet switching to `V(board, previousPiece)` transformed neural network accuracy and speed on the exact same 5-million-board tablebase (`bp5m_pp_r4`):

| Metric (Same 5M Tablebase, `PerPiece γ = 0.995`) | `V(board, currentPiece)` | **`V(board, previousPiece)`** | Improvement |
|---|---:|---:|---:|
| Median 7-output target spread per board | `2.056` | **`0.193`** | **10.7× smoother** |
| NNUE validation Mean Absolute Error | `0.1605` | **`0.0779`** | **−51% error** |
| Messy-board 95th-percentile overestimation | `+0.367` | **`+0.135`** | **−63% error** |
| Runtime NNUE inference cost per candidate move | All 7 outputs + sum | **Single output slot `out[c]`** | **1.8–1.9× faster** |
| 2-ply `top-6` validation score (`2,000` games) | `258,287` | **`273,413`** | **`+15,126` points** |

**Why it worked so well:** The 7 outputs of `V(board, previousPiece)` only differ by the small anti-repeat shift in the next piece's distribution (`2/64` vs. `10/64`), not by whether you literally hold an `I` piece right now. All 7 outputs become smooth, tightly correlated functions of board quality, making the NNUE dramatically easier to train and naturally eliminating the bias that previously forced awkward asymmetric losses.

---

## 3. Choosing the Right Objective: Why Per-Line Discounting at `γ = 0.950` Wins

### Glossary for Section 3
- **Per-Piece vs. Per-Line Discounting:** In infinite-horizon dynamic programming, a discount factor `γ < 1` weights near-term points higher than distant points. *Per-piece* discounting multiplies future value by `γ` on every placement (whether lines clear or not), which under-penalizes wasteful single-line burns. *Per-line* discounting multiplies future value by `γ` raised to the number of lines cleared (`γ^lines`), directly charging an opportunity cost for every line spent out of a 100-line budget.
- **Soft-Boundary Modified Policy Iteration:** Our offline tablebase solver. Whenever a move lands on a board *inside* the tablebase, it uses the exact tablebase value. Whenever a move lands *outside* the tablebase, it queries a frozen NNUE minus a conservative safety margin `m` (so the solver never exploits neural network overestimation).
- **Boundary Scaling (`α`):** A multiplier applied to the frozen boundary NNUE when transferring from one discount regime to another (for example, scaling a higher-value `γ = 0.975` network *downward* by `α = 0.72` to warm-start `γ = 0.950`).
- **Soft Monte Carlo Verification (`z`-score):** Simulating 10,000 live games under the solved tablebase policy (stopping whenever a game leaves the tablebase and collecting the boundary payoff) to confirm the simulated average matches the solver's `E[V(empty)]` within statistical noise (`z <= 3.5`).

### Why Per-Line Discounting Beat Per-Piece (+56k Points)
At 5 million boards, our converged Per-Piece model (`γ = 0.995`) plateaued at `282.2k` (`44.1%` Tetris rate) because burning safe singles had almost no penalty. Switching to Per-Line discounting immediately lifted Tetris rate above `50%` and jumped 5M 2-ply scores from `282.2k` → `321.3k` (`γ = 0.975`) → **`338.2k` (`γ = 0.950`)**.

### Negative Result Worth Remembering: Never Scale Boundaries Upward (`α > 1.0`)
During forensics on our 5M `γ = 0.975` tablebase, we noticed that subtracting the conservative safety margin `m` on out-of-tablebase exits compounded over its long 40-line horizon, depressing the stored empty-board value (`3.85` vs. `5.43` true Monte Carlo return). We tested whether scaling the frozen boundary NNUE *upward* (`α = 1.40`) could cancel that depression.

It failed cleanly and taught us a permanent invariant: **scaling boundary predictions upward (`α > 1.0`) is structurally broken in Soft-Boundary solvers.** Amplifying boundary values makes stepping *outside* the tablebase look strictly more profitable than staying *inside* it, causing the Bellman maximum to actively leap out of the tablebase prematurely. Average in-tablebase run length collapsed 3.2× (`51.9 → 16.2` moves), out-of-tablebase rate jumped (`10.5% → 13.3%`), and score dropped `-7.8k`. We locked **`α <= 1.0` (downward bridges only)** into our permanent pre-flight rules.

### Bracketing `γ` at Both 5 Million and 15 Million Boards
Because `γ = 0.975` suffered horizon compounding at 5M, we bracketed lower discount factors (`0.975 → 0.950 → 0.935`) at 5M, and later re-bracketed (`0.940 ← 0.950 → 0.960`) on our final 15M state set. Across **both** scales, **`PerLine γ = 0.950`** cleanly won the 100-line objective:

| 15M Discount Bracket (Validation, `seed = 30,000,000`, 2,000 Games) | Effective Horizon | 1-Ply Score | 2-Ply `all` Score | **Best 3-Ply Score** | 100-Line Goal | Tetris Rate | Uncapped 2-Ply (`200`g) | Standalone NNUE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`γ = 0.940`** (`bp15m_pl94_r1`) | 16.7 lines | `288,638` | `332,558` | `344,052` | `74.95%` | **`58.62%`** | `879,142` (`226`l) | `266,029` |
| **`γ = 0.950`** (`bp15m_pl95_r2`) | **20.0 lines** | **`301,367`** | **`342,121`** | **`351,127`** | `80.25%` | `57.44%` | `1,181,634` (`308`l) | `271,911` |
| **`γ = 0.960`** (`bp15m_pl96_r1`) | 25.0 lines | `298,510` | `338,078` | `347,050` | **`82.45%`** | `55.69%` | **`1,351,232` (`359`l)** | **`277,148`** |

The tradeoff is completely intuitive:
- **`γ = 0.940`** chases Tetrises aggressively (`58.6%` Tetris rate, highest 3-ply median at `382.4k`), but dies too often before line 100 (`75.0%` goal).
- **`γ = 0.960`** plays safer (`82.5%` goal) and dominates **uncapped endurance** (`1.35M` average, `359` lines) and **standalone NNUE play** (`277.1k`), at the cost of `-1.8%` Tetris rate.
- **`γ = 0.950`** sits right at the 100-line sweet spot (`351.1k` validation, `351.8k` held-out).

---

## 4. Runtime Search Architecture: Why Compute Belongs Strictly on `allOut` Turns

### Glossary for Section 4
- **`allOut` Turn:** A move where **zero** legal placements of the current piece land inside the tablebase, forcing the engine to rely on its NNUE or deeper lookahead.
- **Ply:** One single piece placement. A 2-ply search looks at the current piece plus all 7 possible next pieces; a 3-ply search looks one piece further.
- **Expectimax:** Game-tree search against a random opponent (here the NES piece randomizer): the player chooses the *maximum*-scoring placement (`max`), and nature averages over all 7 possible pieces weighted by their exact NES transition probabilities (`expect`).
- **Beam Search (`K1 × K2`):** A pruned search that caps how many candidate moves are expanded at each depth — keeping only the top `K1` placements of the current piece (ply 1) and, for each of the 7 next pieces, keeping only the top `K2` replies (ply 2) before evaluating all legal placements of the third piece (ply 3) unpruned.
- **Out-of-Distribution Calibration:** Checking what the NNUE predicts on extreme high or messy stacks (`H = 12, 14, 16` and center spires) that rarely occur in clean games. Healthy networks predict strictly decreasing values near or below zero as the stack approaches top-out (`H12 > H14 >= H16`).

### The Forensics Finding That Shaped Everything
Autopsying hundreds of top-outs revealed a striking pattern: **100% of deaths (795 out of 795 at 1-ply, 92 out of 92 at 2-ply) occurred after long streaks of 20–25 consecutive `allOut` turns, with zero direct in-tablebase deaths.**

Meanwhile, testing search scope on paired games showed that searching **only on `allOut` turns** captured **~92% of the total gain of searching every single move, at ~10× lower cost**! That led directly to our two-stage iterative-deepening runtime design:

1. **Stage 1 — 2-Ply Expectimax on `allOut` Turns (`--allout-ply2-top-k=K|all`):**
   - Fires only when all ply-1 placements miss the tablebase (`~8%` of moves at 15M, `~13%` at 5M).
   - Evaluates the top `K` (or all) ply-1 placements over all 7 next pieces, checking the tablebase first at ply 2 to spot 2-move recoveries back into memorized territory (`ply2AnyTB2` succeeds on **~53–55%** of `allOut` turns!) and explicitly avoiding forced ply-2 spawn deaths.
   - Adds **`+34k to +42k` points** over 1-ply (`298.1k → 340.4k` held-out) at just **`0.046 ms/move`**.

2. **Stage 2 — Selective 3-Ply Beam on Double-Miss Turns (`--allout-ply3-beam=K1×K2`):**
   - Fires **strictly when Stage 1 also fails to find any ply-2 tablebase re-entry** (`allOut && !ply2HasTbBranch`) — only **`3.68%` of all moves** at 15M!
   - Reuses Stage 1's already-computed 2-ply scores to pick the top `K1` ply-1 moves (zero redundant work, pinning Stage 1's exact winner at slot 0), screens the top `K2` ply-2 replies per next piece via 1-ply NNUE, and evaluates all ply-3 leaves unpruned (checking the tablebase first).
   - On **~42% of double-miss turns**, Stage 2 discovers a genuine 3-move path back into the tablebase (`ply3AnyTB3 = 41.8%`) that both 1-ply and 2-ply were blind to!
   - Adds another **`+9k to +12k` points** (`340.4k → 351.8k` held-out, lifting 100-line survival from `75.1% → 80.6%`) at just **`0.141 ms/move`** (over 7,000 moves/second across 16 cores, zero heap allocations, all stack frames under 3 KB).
   - Sweeping equal-cost beam shapes on 2,000 validation games (`3×5: 349.9k`, `8×2: 350.3k`, `4×4: 350.8k`, `6×3: 351.1k`, `6×4: 351.1k`) confirmed that `4×4` and `6×3` sit right on the speed-accuracy frontier.

---

## 5. Scaling From 5 Million to 15 Million Boards on Ephemeral Cloud Hardware

### Glossary for Section 5
- **State Generation (`generate_nnb_20row`):** Simulating millions of games with controlled exploration to collect the most valuable reachable boards (`visits >= 2`) to include in the next tablebase.
- **Pin vs. Compete Merge Modes:** When *growing* a tablebase (`5M → 15M`), `pin` mode keeps all 5M existing boards and adds 10M newly visited boards. When *refining* at a fixed size (`15M → 15M`), `compete` mode lets newly discovered boards evict stale, unvisited boards from the prior round.
- **NNUE-Error Eviction Priority:** When more candidate boards qualify than fit in the 15M cap, boards where the NNUE disagrees most with the tablebase (plus newly discovered frontier boards) get priority over boards the NNUE already predicts accurately.
- **Virtual Machine (VM) & RAM (Random-Access Memory):** An on-demand cloud Linux server rented by the hour (here a 16-core, 64-gigabyte RAM Hetzner `CCX43` in Helsinki, ~€0.18/hour) used for burst training and then deleted as soon as final files are downloaded. Holding the solver's policy cache in RAM instead of streaming from disk keeps 15M solves under 15 minutes.

### Why We Added 2-Ply `allOut` Rollouts to State Generation
In normal Next-Box Tetris, 1-ply play already survived ~94% of games, so 1-ply state generation matched runtime play closely. In No-Next-Box Tetris, 1-ply died on almost half of all games (`52%–57%` survival vs. `77%–81%` at 2-ply/3-ply), filling state sets with 1-ply blunder trajectories instead of the high-stack recovery bridges that 2-ply/3-ply actually use.

Adding `--allout-ply2-top-k=4` to `generate_nnb_20row` (verified in a timing probe to capture `98%` of `top-6`'s move-length and `visits >= 2` board yield at `1.43×` higher speed, `+28%` longer games and `+38%` more qualified boards per game than 1-ply) let us run two clean 15M rounds on a single Helsinki `CCX43` VM for roughly **€1.10 total** (~6 hours total including bracketing probes and final held-out testing):

- **Round 1 (`bp15m_pl95_r1`, `pin` `5M → 15M`):** `2.28M` games (`246M` moves, `120 min`) → `15M` solve in RAM (`15 min`, `E[V(0)] = 2.7082`, Soft Monte Carlo `z = 0.05`, in-TB run length jumped `+76%` from `39.9 → 70.1` steps) → NNUE (`1.7 min`, strictly monotonic out-of-distribution probes) → 3-ply `4×4` hit `348.8k` validation.
- **Round 2 (`bp15m_pl95_r2`, `compete` `15M → 15M`):** `2.16M` games (`217M` moves, `87 min`, replacing `5.0M` stale 5M-era boards with fresh 15M-policy states) → `15M` solve in RAM (`13.6 min`, `E[V(0)] = 2.7403`, `z = 2.29`) → NNUE (`1.7 min`, `valMAE = 0.0341`, `91.48%` top-1 move accuracy, strictly monotonic negative out-of-distribution probes `H12 = +0.167 > H14 = -0.309 >= H16 = -0.318`, `spire = -0.808`) → **1-ply broke `301k`**, **2-ply `all` hit `342.1k`**, **3-ply `6×3` hit `351.1k`** (`351.8k` held-out).

### Honest Takeaway on `5M → 15M` Scaling With 3-Ply Search
One of the most interesting results came from running `5M` with our brand-new **3-ply `6×3` beam** on the held-out test set alongside `15M`:
- **`5M` + 3-ply `6×3`:** **`349,119 ± 2,227`** (`82.25%` goal, `56.09%` Tetris rate, `0.231 ms/move`)
- **`15M` + 3-ply `4×4`:** **`351,817 ± 2,320`** (`80.60%` goal, `57.29%` Tetris rate, **`0.141 ms/move`**)

Just as we saw in our Next-Box `5M → 20M` scaling, **selective 3-ply search + a well-calibrated `0.034`-error NNUE substitutes for a surprising amount of tablebase capacity.** Moving from 5M to 15M gave huge gains at shallow depths (`+17k` at 1-ply, `+88k` uncapped 1-ply, `+1.2%` higher Tetris rate), cut 3-ply runtime latency by **`1.64×`** (because `allOut` dropped from `12.5%` to `8.1%` and `ply3` trigger dropped from `5.25%` to `3.68%`), and pushed held-out peak score to **`351,817`**. At the same time, it also proves that **5M (`210 MB`) + selective 3-ply is already an extraordinarily strong compact deployment point (`349.1k`)**, and pushing further to 30M+ for 100-line Level 19 would have clear diminishing returns compared to tackling new regimes (such as finite-horizon endgame play or Level 18).

### Engineering & Cloud Workflow Lessons
- **One wrapper script prevents cloud footguns:** Routing every remote action through [remote_nnb.sh](../experimental/das_tablebase/nnb/remote_nnb.sh) (remote login config management, one-way code sync protecting `data/` and `build/`, detached `tmux` jobs with exit-code sentinels, resumable transfers, and an `init-vm` fallback if Cloud Config is forgotten) let us run a 6-hour burst sprint cleanly with zero lost artifacts (`1.7 GB` of checkpoints + `85 KB` of verbatim logs archived locally before deleting the VM).
- **Mandatory parallel code reviews paid off immediately:** Running independent Logic, Performance, and Readability reviews before launching our 15M sprint caught a subtle non-transitive epsilon-tie bug in top-K beam insertion, eliminated ~320 dead stack-prologue stores, and shrank the 2-ply-only stack frame by 70% (`3,200 B → 960 B`) with zero stack-probe overhead.
- **Matched calibrated NNUEs beat mismatched rescue nets once scaled:** At 5M, pairing `r2`'s tablebase with `r1`'s noisier survival-biased NNUE gave `+4k–6k` because `r2`'s NNUE had an inverted `H16 > H14` out-of-distribution bump. Once 15M `r2`'s matched NNUE achieved clean negative monotonicity (`H14 = -0.309`, `H16 = -0.318`) with `--danger-frac=0.35 --danger-eps=0.50`, it beat the old 5M rescue net by `+2.7k–3.0k` across every configuration.
