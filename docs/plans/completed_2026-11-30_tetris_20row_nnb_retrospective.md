# 20-Row Level 19 No-Next-Box Tablebase + Neural Network Retrospective

**Audience:** Humans reading about what we built, what worked, what failed, and why each design decision mattered.  
**Scope:** Isolated Level 19 No-Next-Box engine (`experimental/das_tablebase/nnb/`, pure Delayed Auto Shift at 10 Hz, zero mid-air adjustments).  
**Companion technical log:** [docs/plans/completed_2026-11-30_tetris_20row_nnb_plan.md](completed_2026-11-30_tetris_20row_nnb_plan.md) (complete experiment ledger and exact command parameters), [docs/universal_tb_training_strategy.md](../universal_tb_training_strategy.md) (unified Next-Box & No-Next-Box training strategy), and [docs/remote_vm_compute.md](../remote_vm_compute.md) (ephemeral cloud workflow).

---

## 1. Executive Summary & Headline Results

### Glossary for Section 1
- **No-Next-Box Tetris:** Playing Nintendo Entertainment System (**NES**) Tetris without seeing the upcoming piece in the preview box. Every piece must be placed using only the current board and the current falling piece.
- **Delayed Auto Shift:** The classic NES sideways auto-repeat mechanic (holding left or right charges a counter and then shifts at 10 Hz, once every 6 frames). Here we model pure 10 Hz placement reachability with zero mid-air adjustments.
- **Tablebase (TB):** A large lookup table storing precomputed optimal expected future scores for millions of reachable Tetris boards, solved offline via dynamic programming.
- **NNUE (Efficiently Updatable Neural Network):** A compact, fast neural network (`128 × 64` or `192 × 64` hidden units, 171–302 KB on disk) trained via supervised learning to approximate the tablebase's values whenever a game steps onto a board outside the tablebase.
- **Tetris Rate:** The percentage of all cleared lines scored via 4-line Tetrises (higher means cleaner stacking and far more points per line).
- **100-Line Goal Rate:** The percentage of Level 19 games that survive all 100 lines (lines 130 to 229, representing the entire Level 19–28 phase before the Level 29 killscreen).
- **Held-Out Test Set (`seed = 700,000`):** 2,000 fixed games never looked at during training, tuning, or model selection, run once at the end of each major milestone to verify that gains are real and not overfit to our validation games (`seed = 30,000,000`).

### Why We Built a Dedicated No-Next-Box Engine
Playing NES Tetris without a next-piece preview is fundamentally different from normal Next-Box play. In normal play, seeing the next piece lets you safely build temporary overhangs or awkward shapes because you already know the next piece will resolve them. Without a preview, every move is a bet against all 7 possible next pieces under the real NES randomizer (which strongly penalizes immediate piece repeats).

Simply taking our existing 20-million-board Next-Box tablebase and averaging over the 7 possible next pieces performed poorly (`241.7k` at 1-ply and `301.8k` at 2-ply on validation), because Next-Box tablebases are filled with boards that only make sense when you already know what comes next. Solving the true No-Next-Box Bellman equation directly — pairing a 15-million-board tablebase with an iterative Bellman-distilled, dig-feature-enhanced 302 KB NNUE (`featureVersion = 3`, `192 × 64`) and selective 2-ply / 3-ply rescue search — produced a massive leap across every speed tier:

### Headline Results on Untouched Held-Out Games (`seed = 700,000`, 2,000 Paired Games, Level 19 NES)

| Engine & Search Configuration | Mean Score (± Standard Error) | Median / 90th Percentile | 100-Line Goal | Avg Lines | Tetris Rate | TB Hit Rate | Wall Time per Move |
|---|---:|---|---:|---:|---:|---:|---:|
| Production StackRabbit 1-ply heuristic (`eval1ply`, no TB) | `102,811 ± 2,106` | `77.6k / 236.8k` | `2.60%` | `29.3` | `50.31%` | — | `0.0006 ms` (16 cores) |
| Prior Standalone 171 KB NNUE (`v2`, zero TB, 1-ply) | `277,316 ± 3,118` | `332.8k / 422.0k` | `48.80%` | `73.0` | `56.15%` | — | `0.0033 ms` (16 cores) |
| Prior Standalone 302 KB NNUE (`v3` R4, zero TB, 1-ply) | `316,507 ± 2,576` | `357.6k / 420.8k` | `71.45%` | `85.9` | `53.76%` | — | `0.0084 ms` (8 threads) |
| **Champion Standalone 302 KB NNUE (`γ=0.955`, zero TB, 1-ply)** | **`334,847 ± 2,509`** | **`373.6k / 437.2k`** | **`75.40%`** | **`88.2`** | `56.07%` | — | **`0.0086 ms`** (8 threads) |
| Prior 15M TB + `v2` NNUE, 1-ply | `298,142 ± 3,125` | `357.6k / 438.0k` | `55.85%` | `76.7` | `57.89%` | `90.30%` | `0.0028 ms` (16 cores) |
| Prior 15M `v2`-TB + `v3` R4 NNUE, 1-ply | `345,021 ± 2,488` | `380.0k / 440.0k` | `77.55%` | `89.1` | `57.49%` | `88.98%` | `0.0070 ms` (8 threads) |
| **Champion 15M `v3`-TB (`γ=0.955`) + NNUE, 1-ply** | **`353,716 ± 2,410`** | **`382.8k / 444.4k`** | **`79.80%`** | **`90.6`** | `58.15%` | `90.34%` | **`0.0072 ms`** (8 threads) |
| Prior 15M TB + `v2` NNUE, 2-ply on all-out turns (`all`) | `340,425 ± 2,546` | `379.2k / 440.4k` | `75.05%` | `88.1` | `57.39%` | `90.67%` | `0.0459 ms` (16 cores) |
| Prior 15M `v2`-TB + `v3` R4 NNUE, 2-ply (`all`) | `362,628 ± 2,131` | `385.2k / 441.2k` | `84.45%` | `93.2` | `57.88%` | `89.91%` | `0.1541 ms` (8 threads) |
| **Champion 15M `v3`-TB (`γ=0.955`) + NNUE, 2-ply (`all`)** | **`367,065 ± 2,086`** | **`386.4k / 444.4k`** | **`86.10%`** | **`93.9`** | `58.22%` | `90.82%` | **`0.1455 ms`** (8 threads) |
| Prior 15M TB + `v2` NNUE, 3-ply selective beam (`4×4`) | `351,817 ± 2,320` | `380.8k / 440.4k` | `80.60%` | `91.1` | `57.29%` | `91.01%` | `0.1409 ms` (16 cores) |
| Prior 15M `v2`-TB + `v3` R4 NNUE (`192×64`), 3-ply (`4×4`) | `364,701 ± 2,083` | `386.4k / 441.2k` | `85.35%` | `93.6` | `57.94%` | `90.06%` | `0.5898 ms` (8 threads) |
| **Champion 15M `v3`-TB (`γ=0.955`) + NNUE (`192×64`), 3-ply (`4×4`)** | **`367,699 ± 2,087`** | **`391.6k / 444.4k`** | **`86.15%`** | **`94.0`** | **`58.30%`** | **`90.88%`** | **`0.5066 ms`** (8 threads) |
| Prior 15M TB + `v2` NNUE, Uncapped 1-ply (`2,000` games) | `656,095 ± 14,313` | `451.2k / 1.57M` | `55.85%` | `168.8` | `57.83%` | `89.79%` | `0.0028 ms` (16 cores) |
| **Champion 15M `v3`-TB (`γ=0.955`), Uncapped 1-ply (`2,000` games)** | **`1,370,243 ± 22,939`** | **`1.11M / 3.06M`** | `79.80%` | **`353.4`** | `57.62%` | `89.39%` | **`0.0086 ms`** (8 threads) |
| Prior 15M TB + `v2` NNUE, Uncapped 2-ply (`200` games) | `1,213,090 ± 66,809` | `971.6k / 2.94M` | `79.50%` | `316.9` | `56.63%` | `90.09%` | `0.0525 ms` (16 cores) |
| **Champion 15M `v3`-TB (`γ=0.955`), Uncapped 2-ply (`200` games)** | **`1,782,236 ± 75,612`** | **`1.75M / 3.16M`** | **`90.50%`** | **`458.2`** | **`57.85%`** | `90.11%` | **`0.1791 ms`** (8 threads) |

*(Note: 16-core times were measured on a 16-core cloud server; 8-thread times are on a local Mac.)*

**Key headlines:**
- **3.58× higher score than production `eval1ply`** (`367,699` vs. `102,811`, `+264,888` points) and **`+15,882` points (`+5.55%` goal rate) over our original `v2` 15M champion** (`351,817`) on the exact same 2,000 untouched held-out games — with zero overfitting compared to validation (`368,258`) and zero `eval.cpp` heuristics anywhere in training or play.
- **Crushes production StackRabbit *with* Next-Box preview:** On the same Level 19 benchmark, full production StackRabbit (`200 ms/move`, with Next-Box preview) averages `338.3k` (`55.1%` Tetris rate). Even our **1-ply** No-Next-Box engine (`0.007 ms/move`, over 25,000× faster) now beats it by **`+15.4k` at `353.7k` (`58.15%` Tetris rate)** — and pure **2-ply** (`0.15 ms/move`) averages **`367.1k` (`86.10%` goal)**, within 634 points of 3-ply (`367.7k`, `391.6k` median) at 3.5× faster speed!
- **Over 1.78 million average score uncapped (`458.2` lines):** Without the 100-line cap, our new 2-ply engine averages **`1,782,236` points (`458.2` lines, median `1.75M`, `90.5%` 100-line survival)** — `+569k` above our `v2` champion (`1.21M`), while pure **1-ply** more than doubled (**2.09×**, `656k → 1,370k`, `353.4` lines) at `0.0086 ms/move`.
- **Even the standalone 302 KB NNUE alone** (zero tablebase, zero search, ~9 microseconds per move) jumped **`+57,531` points and `+26.6%` goal rate** (`277.3k / 48.8% → 334.8k / 75.4%`), nearly matching full 200 ms Next-Box StackRabbit (`338.3k`) with no preview and no tablebase at all!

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

---

## 6. Breaking the Plateau: The Dig Crisis Benchmark Suite & Why Long-Horizon Digging Matters

### Glossary for Section 6
- **Triple-Miss Turn:** A crisis turn where the current move (`ply 1`), all 2-ply replies (`ply 2`), and the 3-ply beam search (`ply 3`) all fail to find a single path back into the 15-million-board tablebase.
- **Dig Crisis Benchmark Suite (`SRDIG001`):** A dedicated benchmark of 500 independent, objectively playable triple-miss positions (`dig_suite_l19_500.dig.bin`), harvested from real games on a separate random seed (`40,000,000`) and evaluated on paired future piece streams (`seed = 50,000,000`). It concentrates crisis turns by more than 20× so "dig specialist" ideas can be tested in seconds to minutes instead of running thousands of full games.
- **Healthy Recovery (`V_TB ≥ 2.00`) & Recovery Value:** Rather than rewarding any accidental touch of the tablebase (even a nearly dead board), an episode counts as *recovered* only when it reaches a tablebase board whose optimal expected value is at least `2.00` (~73% of an empty board's value `2.74`). *Recovery Value* is the exact discounted Bellman score earned along the dig plus the discounted tablebase value upon recovery (`0` continuation on top-out or timeout, graded strictly by the authoritative tablebase — never by the evaluated agent's own NNUE).
- **Transposition Table:** A cache that avoids re-evaluating identical boards reached via different piece orders (for example, placing `S` then `Z` versus `Z` then `S`).
- **Paired Monte Carlo Rollouts:** Simulating dozens of complete multi-piece continuations (`8–14` pieces deep) from each candidate first placement using the *exact same* random NES piece sequences across all candidates, so random piece luck cancels out when comparing moves.
- **Zero-Diff Game Subset:** Games in a paired benchmark that never trigger a specialized component (here, games that never hit a triple-miss turn), producing identically zero score difference between baseline and experimental arms.

### Why We Built an Isolated Dig Benchmark
After reaching `351.8k` (`80.6%` 100-line goal) at 15M boards, adding more tablebase states or tweaking solver margins showed clear diminishing returns — yet jumping from 1-ply (`298k`) → 2-ply (`340k`) → 3-ply (`352k`) still produced large gains. That proved the game was nowhere near solved; our bottleneck was specifically **how the engine plays messy digout crises far outside the tablebase**.

Two quick diagnostic probes narrowed the design space before we built the benchmark:
1. **Transposition tables aren't worth the complexity at 3-ply:** Measuring exact board duplicates across 50 real 15M double-miss turns showed only `2.2%` duplication at ply 2, `11.7%` at ply-3 leaves (`1.13×` theoretical speedup cap), and `21.3%` even at 4-ply (`1.27×` cap).
2. **Our `0/7` double-miss 3-ply trigger already captures ~94% of the full gain:** On `allOut` turns, `45.5%` have zero ply-2 tablebase hits (`0/7`), `14.6%` have `1/7`, and `14.2%` have `2/7`. Expanding 3-ply to *every* `allOut` turn doubled latency (`0.226 → 0.472 ms/move`) for only `+743` points on 400 paired games.

We then harvested **500 independent triple-miss boards** (`dig_suite_l19_500.dig.bin`, at most 1 per game from 1,020 games = `49.0%` yield). Importantly, these are **not** hopeless ruins: average stack height is `10.71` rows (`39.8%` at height `≥ 12`), average holes is `2.57`, and **100.0% of all 500 boards fit inside our compact tablebase key format** (`< 10` holes). They are genuine mid-game messes that simply lie more than 2 moves away from our 15M memorized states.

### What the 500-Board Dig Suite Revealed: Search Depth, Width, and Legacy StackRabbit
Evaluating the full baseline ladder (`500 × 4 = 2,000` paired dig episodes) alongside a head-to-head comparison against legacy StackRabbit (`500 × 1` identical paired futures, forcing No-Next-Box play via `reactionTime = 60` / `depth = 8` / `200 ms` tournament search) produced three eye-opening discoveries:

| Agent on `dig_suite_l19_500.dig.bin` | Paired Set | Recovery Value | Recovered (`V_TB ≥ 2.0`) | Top-Out Rate | Lines to Recover | Compute / Move |
|---|---|---:|---:|---:|---:|---:|
| Tablebase-only (1-ply, no NNUE) | `500 × 4` | `0.1396 ± 0.0088` | `0.15%` | `99.85%` | `3.3` | `0.0003 ms` (8 threads) |
| Legacy StackRabbit `eval1ply` (`aggro`) | `500 × 4` | `0.7940 ± 0.0276` | `27.70%` | `70.30%` | `7.7` | `0.001 ms` (8 threads) |
| Standalone 171 KB NNUE (1-ply) | `500 × 4` | `0.7789 ± 0.0283` | `29.05%` | `70.70%` | `6.3` | `0.0053 ms` (8 threads) |
| Hybrid 2-ply `all` | `500 × 4` | `1.3178 ± 0.0288` | `52.50%` | `46.70%` | `7.7` | `0.78 ms` (8 threads) |
| Hybrid 3-ply `4×4` (current champ) | `500 × 4` | `1.4788 ± 0.0281` | `59.45%` | `39.50%` | `7.8` | `4.47 ms` (8 threads) |
| Hybrid 3-ply `6×6` / `8×6` | `500 × 4` | `1.4982` / `1.5009` | `60.50%` / `60.65%` | `38.4%` / `38.1%` | `7.8` | `10.2` / `13.4 ms` (8 threads) |
| Hybrid 3-ply `4×4` + 4-ply `3×2×1` *(reverted)* | `500 × 4` | `1.4968 ± 0.0271` | `60.45%` | `38.70%` | `7.9` | `13.82 ms` (8 threads) |
| *Head-to-head subset:* Hybrid 3-ply `4×4` | `500 × 1` | `1.4527 ± 0.0439` | `58.80%` | `40.40%` | `7.7` | `4.09 ms` (8 threads) |
| **Legacy StackRabbit `200 ms` (`depth = 8`, No-Next-Box)** | `500 × 1` | `1.4629 ± 0.0402` | **`64.40%`** | **`31.60%`** | `10.2` | `193.5 ms` (1 thread) |
| **TB-Grounded `eval.cpp` Rollouts (`TripleMiss`, `L = 10`)** | `500 × 1` | **`1.5516 ± 0.0420`** | **`62.80%`** | **`34.40%`** | **`8.1`** | `8.60 ms` (8 threads) |
| Pure NNUE 1-ply Rollouts (`TripleMiss`, `L = 10`) | `500 × 1` | `1.4566 ± 0.0426` | `58.40%` | `41.20%` | `7.7` | `16.83 ms` (8 threads) |

**The three core insights from this table:**

1. **Full-tree 4-ply beam search hit a wall (`60.45%` vs. `60.50%` for 3-ply `6×6`):** Because recovering from a triple-miss crisis takes **`14` pieces (`~8` lines)** on average, `75.7%` of 4-ply turns still end without touching the tablebase. Worse, keeping 4-ply within a ~13 ms budget forces aggressive interior pruning (`K2 = 2, K3 = 1`) guided by our 1-ply NNUE — which only recovers `29.1%` of these messy boards on its own — so noisy 1-ply screening prunes away genuine digout lines before ply 4 ever sees them. We reverted the 4-ply code to keep the engine lean.
2. **Legacy StackRabbit `200 ms` (`depth = 8` Monte Carlo rollouts) beat 3-ply `4×4` by `+5.6%` recovery (`64.4%` vs. `58.8%`) and cut top-outs by `-8.8%` (`31.6%` vs. `40.4%`)** — despite starting from a weaker 1-ply heuristic (`27.7%` vs. `29.1%`) and having zero tablebase! Why? Because **paired Monte Carlo rollouts bypass the `7^d` expectimax branching wall**, looking `8–10` pieces deep at `~4 microseconds` per step to directly see which moves survive into clean shapes vs. suffocate at pieces 5–8. Legacy StackRabbit's only weakness was ignoring line-clear opportunity cost (burning `10.2` lines to recover vs. `7.7`, which kept its Recovery Value flat at `1.463`).
3. **Combining both worlds — TB-Grounded `eval.cpp` Paired Rollouts strictly on triple-miss turns — shattered the Recovery Value record (`1.5516`, `+0.099` over 3-ply `4×4`, `-6.0%` top-outs, only `8.1` lines burned):**
   - Rolling out with legacy `eval.cpp` (`DIG` mode) while terminating immediately on any hit to our 15M tablebase (`earned + disc × V_TB`, falling back to `V_nn` at depth `L = 10`) achieved true ensemble complementarity — cutting top-outs sharply without over-burning.
   - By contrast, rolling out with our **own** 1-ply NNUE (`1.4566`, `58.4%`) gave zero gain in twice the time, proving that our current clean-stack-trained NNUE has correlated out-of-distribution blind spots on messy `2–5`-hole boards.

### Full-Game Validation & The 54.7% Zero-Diff Split
Cross-checking our best rollout variants on `1,000` paired full Level 19 games (`seed = 30,000,000`, `100` lines) confirmed both the Dig Suite's predictive accuracy and an important benchmarking insight:

| Full-Game Arm (`1,000` Paired Games, `seed = 30,000,000`) | Mean Score | Paired ΔScore vs. Base | 100-Line Goal | Tetris Rate | `ms/move` (8 threads) |
|---|---:|---:|---:|---:|---:|
| `[Base]` Hybrid 3-ply `4×4` | `350,702 ± 3,299` | — | `80.80%` | `57.20%` | `0.236 ms` |
| **`[1A]` `TripleMiss` `eval.cpp` Rollouts (`32+96`, `L = 10`, TB + NNUE leaf)** | **`352,427 ± 3,227`** | **`+1,725 ± 2,085`** | **`82.40%` (`+1.60%`)** | `56.88%` | `0.415 ms` |
| `[1B]` Faster `TripleMiss` (`16+48`, `L = 10`, TB + NNUE leaf) | `350,850 ± 3,238` | `+147 ± 2,209` | `81.50%` (`+0.70%`) | `56.84%` | `0.378 ms` |
| `[1C]` `DoubleMiss` (no 3-ply, `32+96`, `L = 10`, TB + NNUE leaf) | `351,354 ± 3,236` | `+651 ± 2,589` | `81.60%` (`+0.80%`) | `56.89%` | `0.461 ms` |
| `[1D]` `TripleMiss` (`32+96`, `L = 8`, Legacy `fastEval` leaf) | `347,576 ± 3,354` | `-3,126 ± 2,201` | `81.90%` (`+1.10%`) | `56.68%` | `0.427 ms` |

- **Why Recovery Value beat raw survival:** Arm `[1D]` (scoring rollout leaves with legacy `fastEval` instead of our tablebase + NNUE) boosted Goal rate by `+1.1%` yet *lost* `-3,126` points because it burned away Tetris lines (`56.68%` Tetris rate). Arm `[1A]` (tablebase + NNUE leaf) beat `[1D]` by `+4,851` points and delivered `+1.60%` Goal (`+1,725` overall).
- **The 54.7% Zero-Diff Split (important for future benchmarks):** Measuring crisis exposure across all `1,000` baseline games showed:
  - **`547 / 1,000` (`54.7%`) never hit a single triple-miss turn** — all `547` reached 100 lines (`100.0%` goal, `400,631` average score) and are identically zero-diff for any triple-miss specialist.
  - **`453 / 1,000` (`45.3%`) hit at least one triple-miss turn** (`57.6%` goal, `290,413` average score — containing all `192` losses). Conditional on these `453` active games, `[1A]` actually added **`+3,808` points/game** and **`+3.53%` goal** (`57.6% → 61.2%`).
  - Meanwhile, **`98.2%`** of games hit at least one `allOut` turn and **`74.3%`** hit a double-miss turn.

### Strategic Conclusion & Next Frontier (Entering Phase 5B)
Pure search tweaks on triple-miss turns alone are bounded by a `~+2k` to `+4k` full-game ceiling because **both** available 1-ply evaluators (`eval.cpp` at `27.7%` and our clean-stack `128×64` NNUE at `29.1%`) were still weak on messy boards. The biggest breakthrough waiting on the table was **upgrading the neural value function itself on messy digout boards** — first separating **data starvation** from **feature engineering** on a shared frozen teacher dataset, and then testing whether objective dig/surface/reachability features could push the NNUE far enough to make a heavier 2D convolutional architecture unnecessary.

---

## 7. Solving Messy-Board Starvation: Iterative Bellman Distillation & `featureVersion = 3` Dig Features (`351.8k → 364.7k`, `1.21M → 1.71M` Uncapped)

### Glossary for Section 7
- **Digout Teacher Dataset (`SRDIGT01`):** A frozen binary dataset of real out-of-tablebase crisis decisions harvested on separate random seeds (`60,000,000+`), storing exact raw `20 × 10` boards (even boards with 10 or more holes) and supervised multi-ply target values for *every* legal candidate move, split strictly by source game so training and validation never share correlated boards.
- **Iterative Bellman Bootstrapping:** Repeatedly using our newly trained NNUE at the leaves of 2-ply and 3-ply expectimax searches to generate deeper, more accurate messy-board training targets for the next round — propagating exact tablebase values 4 to 8 plies outward into messy territory without any hand-crafted `eval.cpp` heuristics.
- **Hole-Weight Rows (`holeWeight` / `isHoleWeightRow`):** Distinct rows that contain at least one filled block sitting strictly above a sealed (non-tuckable) hole — representing the minimum number of line clears required to uncover all holes.
- **Swiss Cheese / Alternating Burn Shelves (`holeCapRows`, `holeCapCount`, `diagAdjHoles1`, `diagAdjHoles2`):** Messy stacks where single holes sit misaligned on consecutive rows so clearing one row uncovers only the top hole while leaving deeper holes buried underneath. Adjacent diagonal holes (shifted by 1 column, `diagAdjHoles1`) are especially punishing because almost every tetromino placed to fill the upper hole overhangs and re-buries the lower hole; holes shifted by 2 columns (`diagAdjHoles2`) collide with 3-wide pieces while still allowing 2-wide placements.
- **Warm-Start Inertia:** When expanding a pre-trained neural network with new input features (zero-initializing the new weights), the existing hidden units are already specialized to approximate patterns from the old inputs and can under-utilize the new features compared to training a wider network from scratch.
- **Value-Calibrated Polish:** A short, low-learning-rate warm fine-tuning pass that shifts training weight back toward clean tablebase value accuracy (lower digout share, higher value loss weight than move-ranking weight, and a tighter Huber error threshold) so one unified network achieves both sharp clean-board calibration and strong crisis digout instincts.

### Step 1: Finding the Real Root Cause — Data Starvation on Messy Boards
Inspecting our original distillation sampler revealed a striking gap: whenever a move landed on a playable board *outside* the 15-million-board tablebase, **the sampler dropped that move from value supervision completely**. The network only ever received targets on clean in-tablebase boards (`V_TB`) and instant top-outs (`0.0`). Consequently, our prior 171 KB NNUE had **never seen a single non-zero training target anywhere on the messy `height = 9–15`, `2–6`-hole digout manifold**.

Before touching a single feature or changing the neural architecture, we ran **Experiment 5B.1 (Pure Data Control)** on the exact same `272`-input, `128 × 64` NNUE:
- We built a deterministic, multi-threaded teacher harvester (`harvest_dig_teacher_nnb_20row`) that captures balanced quotas of **`30%` Tier 1** (`allOut` with ply-2 TB hits), **`30%` Tier 2** (`DoubleMiss`, evaluated with consistent 3-ply beam search across all legal moves), and **`40%` Tier 3** (`TripleMiss`, labeled with both 2-ply Bellman values and 32 paired 10-piece `eval.cpp` rollouts).
- We mixed this frozen `12,000`-decision (`244,194`-move) teacher dataset into clean-tablebase training via per-decision gradient weighting (`--dig-frac`), sweeping clean/dirty balance (`25%`, `50%`, `70%` dirty gradient share) across both **pure Bellman ranking** (zero `eval.cpp`) and **Tier-3 rollout ranking**.

**Two major surprises emerged immediately:**
1. **Data starvation was massive:** With zero architecture or feature changes, 1-ply `nn-only` Dig Suite recovery leapt from **`29.05% → 47.45%`**, `2-ply all` leapt from **`52.50% → 61.50%`** (beating baseline `3-ply 4×4` at 5× faster speed), and `3-ply 4×4` jumped to **`66.90%`** recovery (`353.1k–353.6k` / `83.1%` goal on full games).
2. **Pure `eval.cpp`-free Bellman (`digFrac = 0.50`) matched or beat rollout distillation** (`66.90%` vs. `65.60%` Dig Suite `3-ply` recovery; `83.10%` vs. `83.00%` full-game goal) while preserving spotless monotonic out-of-distribution calibration (`H12 = +0.073 > H14 = -0.033 >= H16 = -0.021`). By contrast, high-weight (`≥ 50%`) rollout ranking pushed `H16` upward (`+0.59` to `+0.93`) because rollout ranking loosened the high-stack boundary anchor.

### Step 2: Iterative Bellman Bootstrapping (Rounds 1 → 2 → 3)
Because pure Bellman needed zero `eval.cpp` rollouts (making harvesting ~5× faster per decision), we ran two additional bootstrapping rounds on fresh disjoint seeds (`61,000,000` and `62,000,000`), each time placing the previous round's best NNUE at the 2-ply and 3-ply teacher leaves so exact tablebase values propagated progressively deeper into messy territory:
- **Round 1 (`12k` dec):** Dig `3-ply` `66.90%` | Full `2,000g` `3-ply`: `353.1k` (`83.1%` goal)
- **Round 2 (`16k` dec):** Dig `3-ply` `67.70%` | Full `2,000g` `3-ply`: **`360,083` (`84.75%` goal)** — breaking the `360k` barrier, with `2-ply` alone (`354.1k`) beating baseline `3-ply` (`350.8k`) at 3× faster speed!
- **Round 3 (`20k` dec):** Dig `3-ply` `68.40%` (`30.15%` top-out) | Full `2,000g` `3-ply`: **`361,086` (`85.05%` goal, `57.47%` Tetris rate)**!

Two practical lessons stood out from Rounds 2 and 3:
- **Tight clean-tablebase calibration still wins full games:** In Round 2, a cold-start net edged warm-start slightly on pure crisis recovery (`64.8%` vs. `64.1%` `2-ply`), yet warm-start won full 2,000-game matches by `+2,416` points because its tighter clean-board calibration (`0.0430` vs. `0.0552` Mean Absolute Error) preserved `+0.80%` higher tablebase hit rate.
- **Keeping `m = 0.05` beat raising the safety margin:** When Round 3's tablebase hit rate dipped slightly (`90.56% → 90.11%`), we tested raising the mixed safety margin to `m = 0.08`. That restored tablebase hit rate (`90.60%`) yet *lost* `-1,992` points (`359.1k` vs. `361.1k`) and `-0.35%` goal — proving the improved NNUE was accurate enough that stepping briefly outside the tablebase on borderline turns was genuinely profitable.

### Step 3: Non-Opinionated `featureVersion = 3` Dig Features (`335` Inputs) & Round-4 Bootstrap
By Round 3, full-game gains on the original `272` features were tapering (`+7.0k` from Round 1 to Round 2, down to `+1.0k` from Round 2 to Round 3). Rather than porting prescriptive `eval.cpp` policy rules (like hard-coded `scareHeight`, `builtOutLeft`, or `unableToBurn` formulas), we followed one strict design principle: **expose objective geometry and physics facts that are neuron-expensive for a shallow ReLU network to compute from raw cells, and let the network learn how to weigh them.**

We appended **63 purely objective floats** (`featureVersion = 3`, `inDim = 335`, preserving `[0..271]` bit-identically for full backward compatibility and zero overhead on `v2` nets):
1. **Hole burial & Swiss cheese (`37` floats):** `holeWeight` (distinct rows with a filled cell above a true hole), `perColBurial[10]` (scanning all filled rows above the lowest true hole in each column), `isHoleWeightRow[20]` (binary per-row mask pairing directly with `rowFill[20]`), exact sky-open `openOverhangs` vs. sealed `trueHoles`, `holeCapRows` and `holeCapCount` (roof-to-hole shelf stages), and mutually-exclusive consecutive-row diagonal shift counts `diagAdjHoles1` (`|Δcol| = 1`) and `diagAdjHoles2` (`|Δcol| = 2`).
2. **Surface geometry (`20` floats):** signed column height differences `colDiff[9]` (clamped to `[-6, 6]`), per-column well/dependency depth `colWellDepth[10]`, and `flatSpotCount` across *all* heights (the old `safeFlatPairs` ignored stacks above height 10).
3. **Exact Level 19 `10 Hz` physics reachability (`6` floats):** rows of excess above the exact `piece_ranges.cpp` 10 Hz envelopes (`left5`, `leftL`, `right4`) plus binary blocked indicators — zero opinion about whether the edge is "needed", leaving that interaction to the network.

Training on the exact same frozen Round-3 teacher (`dig_teacher_l19_r3.bin`) and then running one final **Round-4 Bellman bootstrap** (`dig_teacher_l19_r4.bin`, `16,000` decisions on `seed = 63,000,000` using our `v3` `192 × 64` net at the leaves) unlocked another huge jump:

| Milestone (`eval.cpp`-Free, Same 15M Tablebase) | Dig `nn-only` (`0.2–0.4s`) | Dig `2-ply all` | Dig `3-ply 4×4` | Validation `2,000`g `2-ply` | Validation `2,000`g `3-ply 4×4` |
|---|---:|---:|---:|---:|---:|
| Baseline `v2` `bp15m_pl95_r2` (`272×128×64`) | `29.05%` (`0.779`) | `52.50%` (`1.318`) | `59.45%` (`1.479`, `39.5%` top-out) | `342,121` (`~77.5%`) | `350,770` (`80.25%`) |
| `v2` Round 3 `r3_bell50_warm` (`272×128×64`) | `54.20%` (`1.384`) | `64.90%` (`1.584`) | `67.85%` (`1.660`, `30.4%` top-out) | `354,013` (`81.65%`) | `361,086` (`85.05%`) |
| `v3` Round 3 `v3_128_warmR3` (`335×128×64`, warm from `v2`) | `56.65%` (`1.428`) | `66.15%` (`1.615`) | `68.95%` (`1.676`, `30.0%` top-out) | `356,246` (`82.85%`) | `360,723` (`85.10%`) |
| `v3` Round 3 `v3_128_cold` (`335×128×64`, cold `35` ep) | `57.05%` (`1.426`) | `67.05%` (`1.628`) | — | `357,062` (`83.60%`) | — |
| `v3` Round 3 `v3_192_cold` (`335×192×64`, cold `35` ep) | `58.25%` (`1.441`) | `67.45%` (`1.625`) | `69.55%` (`1.679`, `29.6%` top-out) | `360,126` (`84.10%`) | `363,429` (`85.20%`) |
| **`v3` Round 4 `r4_v3_128_warm` (`335×128×64`)** | **`59.90%`** (`1.486`) | `67.25%` (`1.644`) | **`70.30%` (`1.706`, `28.25%` top-out)** | — | `363,248` (`85.50%`) |
| **`v3` Round 4 `r4_v3_192_warm` (`335×192×64`)** | `59.55%` (**`1.496`**) | **`68.10%` (`1.653`)** | `69.75%` (`1.692`, `29.15%` top-out) | **`361,531` (`85.20%`)** | **`364,488` (`85.80%`)** |

**What made `v3` + Round 4 click:**
- **Breaking warm-start inertia + widening `h1` to `192`:** Zero-padded warm-starts from `v2` gained `+2.4k` at `2-ply` but plateaued at `3-ply` because the existing 128 hidden units stayed wired to raw pixels. Training `v3` from scratch (`35` epochs) broke that inertia (`+3.0k` at `128×64` `2-ply`), widening to `192×64` added another `+3.1k` (`360.1k` at pure `2-ply`, `363.4k` at `3-ply`), and warm-fine-tuning on Round-4 `v3` targets tightened clean calibration while pushing `3-ply 4×4` to **`364,488` (`85.80%` goal)**!
- **Every search tier leaped an entire rung:** On the Dig Crisis Suite, 1-ply `nn-only` (`59.90%` / `1.486`, `0.24s`, zero search and zero tablebase) beat our original 15M-tablebase `3-ply 4×4` baseline (`59.45%` / `1.479`, `149s`), and `r4_v3_128_warm` `3-ply 4×4` became the first model ever past **`70%` recovery (`70.30%`, `1.7058` Recovery Value, `28.25%` top-out — `-11.25%` fewer top-outs than baseline)**.

### Final Untouched Held-Out Gate (`seed = 700,000`) & Why We Stopped Before a 2D Convolutional Neural Network
Running our final Round-4 `v3` champions once on the strictly untouched `2,000`-game held-out test set (`seed = 700,000`) confirmed **zero overfitting** — in fact, every held-out score matched or slightly exceeded validation:
- **100-line `3-ply 4×4` (`r4_v3_192_warm`):** **`364,701 ± 2,083` (`85.35%` goal, `93.64` avg lines, `57.94%` Tetris rate, median `386.4k`)** — **`+12,884` unconditional points (`~+28.4k` on active triple-miss games!)** over our prior `351,817` champion. Fast `r4_v3_128_warm` nearly matched it at **`363,605` (`85.00%` goal)**.
- **100-line `2-ply all` (`0.15 ms/move`):** **`362,628 ± 2,131` (`84.45%` goal, `+22,203` over prior `2-ply`)** — beating prior `3-ply 4×4` (`351.8k`) by `+10.8k`!
- **100-line `1-ply` (`0.007 ms/move`):** **`345,021 ± 2,488` (`77.55%` goal, `+46,879` over prior `1-ply`)** — beating production StackRabbit *with* Next-Box preview (`338.3k`) at 1-ply with zero lookahead!
- **Standalone 302 KB NNUE (zero tablebase, `0.008 ms/move`):** **`316,507 ± 2,576` (`71.45%` goal, `+39,191` and `+22.65%` goal over prior standalone NNUE)**.
- **Uncapped Level 19:** Pure **`1-ply`** nearly doubled (`656k → 1,249,237`, `324.4` lines at `0.0085 ms/move`), and **`2-ply all`** reached **`1,711,172 ± 73,954` (`441.5` average lines, median `1.64M`)**!

With sub-millisecond `v3` NNUE models already achieving `70.3%` triple-miss crisis recovery, `85.4%` held-out 100-line survival, `364.7k` average 100-line score, and `1.71M` uncapped endurance completely free of `eval.cpp` heuristics, we concluded that the heavier 2D Convolutional Neural Network experiment (`5B.3`) was unnecessary for Level 19 No-Next-Box play and cleanly closed out Phase 5B.

### Post-5B Follow-Up: Why `256 × 64` Won on Next-Box but `192 × 64` Still Wins on No-Next-Box (Plus the Calibration Polish Bonus)
After we ported this exact `v3` iterative Bellman digout pipeline into the main **Next-Box** Level 18 engine, two upgrades stood out there: widening the NNUE from `192 × 64` to `256 × 64` and running a low-learning-rate **Value-Calibrated Polish** pass (`15%` digout share, value weight larger than ranking weight, and a tighter Huber threshold). We ran a controlled validation test (`seed = 30,000,000` and `seed = 50,000,000`, keeping held-out `seed = 700,000` untouched) on our Round-4 teacher (`dig_teacher_l19_r4.bin`, `600,000` clean decisions) to see if either upgrade transferred back to No-Next-Box:

| Model (`v3` Round 4, Validation) | Clean Mean Absolute Error / Top-1 | Out-of-Distribution (`H12 / H14 / H16`) | Dig `2-ply all` (`500×4`) | Standalone NNUE (`2,000`g) | Hybrid `1-ply` (`2,000`g) | Hybrid `2-ply all` (`2,000`g) | `2-ply` Speed (`8` threads) |
|---|---:|---|---:|---:|---:|---:|---:|
| `r4_v3_192_warm` (`192×64`, `302 KB`, prior champ) | `0.0461 / 88.45%` | `0.139 / 0.012 / 0.059` | `68.10%` (`1.653`, `30.3%` top-out) | `318,525` (`71.25%`) | `339,526` (`75.30%`) | **`361,531`** (`85.20%`) | `0.20–0.26 ms` |
| `r4_v3_256_cold` (`256×64`, `402 KB`, `45` ep cold) | `0.0453 / 88.35%` | `0.048 / 0.020 / 0.064` | `68.05%` (`1.646`, `30.9%` top-out) | — | `343,499` (`77.25%`) | `358,705` (`83.60%`) | `0.30 ms` |
| `r4_v3_256_polish` (`256×64`, `402 KB`, `25` ep polish) | `0.0391 / 89.37%` | `0.095 / 0.008 / 0.081` | `67.00%` (`1.635`, `31.6%` top-out) | `323,694` (`72.95%`) | **`346,334`** (`79.70%`) | `360,988` (`85.00%`) | `0.32 ms` |
| **`r4_v3_192_polish`** (`192×64`, `302 KB`, `25` ep polish) | **`0.0382 / 89.75%`** | **`0.050 > 0.023 > 0.012`** *(monotonic)* | **`68.70%` (`1.663`, `29.8%` top-out)** | **`329,310` (`75.75%`)** | `344,592` (`78.95%`) | `359,890` (`84.65%`) | **`0.26 ms`** |

Two crisp lessons emerged:
1. **Why `256 × 64` helped Next-Box but *not* No-Next-Box (connecting directly back to Section 2):** In Next-Box play with live Delayed Auto Shift buckets, the NNUE predicts **14 genuinely distinct outputs** (7 current pieces × 2 charge states) with huge gaps between pieces on dependent boards — so extra first-layer capacity (`256` units) pays off directly. By contrast, thanks to our Section 2 `V(board, previousPiece)` bijection, No-Next-Box's 7 outputs are tiny NES repeat-probability nudges (`~0.02`) around **one smooth scalar board value**. Consequently, `192 × 64` (`302 KB`) already saturates No-Next-Box capacity: apples-to-apples after the exact same polish, `192 × 64` beat `256 × 64` on clean error (`0.0382` vs. `0.0391`), monotonic out-of-distribution decay, Dig Suite `2-ply` recovery (`68.70%` vs. `67.00%`), standalone NNUE (`+5.6k`), and speed (`~22%` faster), while full-game `1-ply` and `2-ply` scores were within noise (`~0.5` standard errors). We therefore kept **`192 × 64` locked** for No-Next-Box.
2. **Value-Calibrated Polish *did* transfer cleanly to `192 × 64`:** Polishing `r4_v3_192_warm` (`dig5b2_r4_v3_192_polish.nn.bin`) cut clean Mean Absolute Error from `0.0461` down to **`0.0382`** (`0.0306` on clean low boards) with strictly monotonic high-stack decay (`0.050 > 0.023 > 0.012`), boosted **standalone NNUE by `+10,785` points (`329.3k`, `75.75%` goal)** and **Hybrid `1-ply` by `+5,066` (`344.6k`, `78.95%` goal)**, and set a **new all-time No-Next-Box `2-ply` Dig Crisis Suite record (`68.70%` recovery, `1.663` Recovery Value, `29.80%` top-out)**. At `3-ply 4×4` on validation it essentially matched `r4_v3_192_warm` (`1.696` Recovery Value / `69.65%` recovery / `28.80%` top-out on the Dig Suite; `362,989` score with a new validation-high `85.95%` goal and `90.25%` tablebase hit rate on `2,000` full games vs. `192_warm`'s `364,488` / `85.80%` goal). Thus `r4_v3_192_warm` remains the slight `2-ply`/`3-ply` runtime score champion on our frozen tablebase, while `r4_v3_192_polish` is strictly better for standalone NNUE, `1-ply`, and as the solver boundary network (`0.12` safety margin at `3.1×` Mean Absolute Error) if we ever retrain the 15-million-board No-Next-Box tablebase.

### Retraining the 15M Tablebase with the `v3` Boundary: Why `γ = 0.950` Became Too Aggressive (Arm A / B / C)
With `r4_v3_192_polish` providing a clean, strictly monotonic `0.0382`-error boundary, we immediately tested re-solving our 15-million-board Level 19 `γ = 0.950` tablebase (`bp15m_pl95_v3r1.nnb.tb.bin`, safety margin `0.12`, 38.6 minutes locally on 8 threads). Every solver health gate passed cleanly: empty-board value `E[V(0)]` climbed **`+2.35%`** (`2.7403 → 2.8047`), the peak board was a clean 0-hole Tetris-ready stack (`height = 6`, value `3.177`), and 10,000-game Soft Monte Carlo verification passed tightly (`z = 0.71`, `70.5` average in-tablebase steps).

We then ran a clean 3-arm validation experiment (`2,000` paired games on `seed = 30,000,000`, margin `0.05`, keeping held-out `seed = 700,000` untouched) to separate the effect of the new tablebase from scale-matching the NNUE — mirroring the exact same 3-minute warm re-distillation (`20` low-learning-rate epochs on the new tablebase with `10%` frozen Round-4 digout anchor, zero new harvesting) that had just produced a `+4,627`-point jump on Next-Box Level 18:

| Arm (`2,000`g Level 19 `100`l Validation) | Tablebase + NNUE Pair | Standalone NNUE | Hybrid `1-ply` | Hybrid `2-ply all` | Hybrid `3-ply 4×4` | `3-ply` Tetris Rate | `3-ply` Goal | `3-ply` TB Hit |
|---|---|---|---|---|---|---:|---:|---:|
| **Arm A (Baseline)** | Old `pl95_r2` + `192_polish` | `329,310` (`75.75%`, `54.66%` Tetris) | `344,592` (`78.95%`) | **`359,890`** (`84.65%`) | **`362,989`** (`384.8k` med) | `57.50%` | **`85.95%`** | `90.25%` |
| **Arm B (New TB, Old NNUE)** | New `pl95_v3r1` + `192_polish` | — | `343,221` (`76.65%`) | `358,608` (`82.10%`) | `361,472` (`384.8k` med) | `58.08%` | `83.45%` | `91.07%` |
| **Arm C (New TB, Matched NNUE)** | New `pl95_v3r1` + `v3r1_192_d10` | `328,216` (`73.25%`, **`55.48%` Tetris**) | **`345,285`** (`76.80%`) | `358,069` (`82.10%`) | `360,987` (**`385.6k` med**) | **`58.24%`** | `83.55%` | `90.38%` |

**Why the exact same `v3` re-solve gained `+4.6k` on Next-Box Level 18 yet lost `-2.0k` on No-Next-Box Level 19:**
1. **Arm C ruled out NNUE scale mismatch:** Matching `v3r1_192_d10` in 3 minutes produced our cleanest No-Next-Box NNUE ever (**`0.0357` Mean Absolute Error**, `0.0284` on clean boards, `90.13%` top-1, spotless monotonic out-of-distribution decay `0.035 > 0.003 > 0.0002`, and `1.683` Dig Suite `2-ply`), completely eliminated Arm B's `+0.82%` tablebase hit distortion (`91.07% → 90.38%`), and beat Arm A at `1-ply` (`345.3k` vs. `344.6k`).
2. **Both regimes shifted in the exact same direction — `+0.7%–0.8%` higher Tetris rate, slightly lower goal — with opposite score signs because of where each sits on the survival curve:**
   - Upgrading from a weak `v2` boundary (`29%` dig recovery) to an accurate `v3` boundary (`69%` dig recovery) taught the Bellman solver that risky high-stack Tetris setups are now genuinely survivable. Both Next-Box Level 18 (`82.5% → 83.3%` Tetris rate) and No-Next-Box Level 19 (`57.50% → 58.24%` Tetris rate across *every* tier, even standalone NNUE!) responded by playing more aggressively for Tetrises.
   - On Next-Box Level 18's flat `99.6%` survival ceiling (`γ = 0.975`), trading `-0.4%` goal for `+0.8%` Tetris rate is a huge `+4.6k` win. On No-Next-Box Level 19's steep `85%` survival cliff (`γ = 0.950`, a ~20-line effective horizon), trading `-2.4%` goal (~50 extra early deaths) for `+0.74%` Tetris rate lost `-2.0k` on 100-line games — even though `v3r1` genuinely improved its own discounted objective (`empPerLine975` rose `5.818 → 5.822` and median score rose `384.8k → 385.6k`).
3. **Enduring strategic lesson for both Level 19 and Level 18:** **Discount factor `γ` and boundary accuracy are coupled.** On Level 19 No-Next-Box, `γ = 0.950` had previously peaked only because the weak `v2` boundary accidentally frightened the solver into playing `0.7%` safer. With an accurate `v3` boundary, the true 100-line sweet spot shifts upward to **`γ = 0.955–0.960`** (not `0.975`, which drops Level 19 No-Next-Box Tetris rate down near `52%–53%` due to long-horizon margin compounding). And moving forward into **Level 18 No-Next-Box**, we will skip `v2` entirely and build our `v3` `192 × 64` dig-specialist boundary *at `5M`* before scaling to `15M` and sweeping `γ` (`0.975 / 0.980 / 0.985`), so every tablebase is tuned honestly against true recovery odds from the start.

### Validating the Prediction: Re-Bracketing `γ` to `0.955` Shatters Every Level 19 Record (`368.3k` Validation, `395.2k` Median, `337.4k` Standalone!)
To verify this diagnosis cleanly without redoing 4 rounds of digout harvesting, we ran a 2-pass `v3`-boundary bracket at **`γ = 0.960`** and **`γ = 0.955`** on our `15M` tablebase (`seed = 30,000,000` validation; held-out `seed = 700,000` left untouched for final sign-off), transferring our `v3` `192 × 64` weights via a single warm-scaled pure-Bellman digout harvest (`16,000` decisions) and value-calibrated polish per `γ`:

| Model (`2,000`g Level 19 `100`l Validation, `m = 0.05`) | Clean Error / Top-1 | Standalone 302 KB NNUE | Hybrid `1-ply` | Hybrid `2-ply all` | Hybrid `3-ply 4×4` (Median) | `3-ply` Goal | `3-ply` Tetris Rate |
|---|---:|---:|---:|---:|---|---:|---:|
| Prior `pl95_r2` (`v2` TB) + `192_warm` | `0.0461 / 88.45%` | `318,525` | `339,526` | `361,531` | `364,488` (`—`) | `85.80%` | `57.61%` |
| Prior `pl95_r2` (`v2` TB) + `192_polish` | `0.0382 / 89.75%` | `329,310` | `344,592` | `359,890` | `362,989` (`384.8k`) | `85.95%` | `57.50%` |
| `γ = 0.950` (`pl95_v3r1` Arm C, 1-pass) | `0.0357 / 90.13%` | `328,216` | `345,285` | `358,069` | `360,987` (`385.6k`) | `83.55%` | `58.24%` |
| **`γ = 0.955` (`pl955_v3r2` Arm C, 2-pass)** | **`0.0337 / 90.95%`** | **`337,397`** (`76.25%`) | **`352,615`** (`80.00%`) | **`364,666`** (`84.60%`) | **`368,258` (`395.2k`)** | **`86.80%`** | **`58.45%`** |
| `γ = 0.960` (`pl96_v3r2` Arm C, 2-pass) | `0.0389 / 90.20%` | `327,827` (`75.75%`) | `343,042` (`79.60%`) | `354,091` (`84.00%`) | `357,224` (`380.4k`) | `86.40%` | `56.25%` |

**Why `γ = 0.955` (`bp15m_pl955_v3r2`) broke open every single tier at once:**
- **`γ = 0.960` confirmed the upper edge of the bracket:** It lifted 100-line goal to `86.40%` and cut `2-ply` Dig Crisis Suite top-outs to `27.40%` (`71.35%` recovery), but dropped Tetris rate `-2.2%` to `56.25%`, costing `-11.0k` vs. `γ = 0.955`.
- **`γ = 0.955` landed directly on the honest `v3` peak:** Combining an exact `v3`-boundary solve (`z = 0.11`, safety margin `0.11`) with a fresh Round-5-equivalent pure-Bellman digout harvest pushed clean Mean Absolute Error to an all-time best **`0.0337` (`0.0274` clean, `90.95%` top-1)** and standalone Dig Suite recovery to **`61.6%–62.1%`** (`70.20%` at `2-ply`), unlocking simultaneous gains on **both** survival (`86.80%` goal) **and** scoring efficiency (`58.45%` Tetris rate):
  - **Standalone 302 KB NNUE (zero tablebase, zero search):** **`337,397`** (`+18.9k` over `192_warm`, virtually matching full `200 ms` Next-Box StackRabbit's `338.3k` with zero preview and zero tablebase!).
  - **Hybrid `1-ply` (`0.010 ms/move`):** **`352,615`** (`80.00%` goal, `+13.1k` over `192_warm`, beating our entire Phase 4 `v2` `3-ply 4×4` champion at pure `1-ply`!).
  - **Hybrid `2-ply all` (`0.195 ms/move`):** **`364,666`** — beating our prior all-time `3-ply 4×4` champion (`364,488`) at pure `2-ply`!
  - **Hybrid `3-ply 4×4` (`0.624 ms/move`):** **`368,258 ± 2,099` (`395.2k` median, `444.4k` 90th percentile, `86.80%` goal, `58.45%` Tetris rate)** — **`+3,770` over `192_warm` and `+17,488` over our original `v2` champion**, alongside **`1,350,239` uncapped `1-ply` (`348.4` lines)** and **`1,735,562` uncapped `2-ply` (`446.9` lines)** on validation!
- **Untouched Held-Out Confirmation (`seed = 700,000`):** Running `bp15m_pl955_v3r2` + `bp15m_pl955_v3r2_192_d10.nn.bin` once on our 2,000 untouched held-out games confirmed **zero overfitting** — matching or *beating* validation on 4 of 6 tiers (**`334,847`** standalone NNUE, **`353,716`** `1-ply`, **`367,065`** `2-ply all` [`86.10%` goal], **`367,699`** `3-ply 4×4` [`391.6k` median, `86.15%` goal, `58.30%` Tetris rate], **`1,370,243`** uncapped `1-ply` [`353.4` lines], and **`1,782,236`** uncapped `2-ply` [`458.2` lines, `1.75M` median, `90.50%` 100-line goal]), now promoted to the official Section 1 headline table.
