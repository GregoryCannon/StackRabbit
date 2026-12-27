# Shared Glossary

Common StackRabbit, NES Tetris, tablebase, and neural network terminology shared across documentation in `docs/`. Individual project docs link here instead of redefining these terms and only include glossaries for project-specific concepts.

---

## NES Tetris & Playstyle Terms

- **Delayed Auto-Shift (DAS):** NES Tetris's built-in piece auto-repeat mechanic when holding Left or Right on the D-pad. At classic 10 Hz DAS speed, charge state carries across pieces and limits horizontal reach; see [DAS_explainer.md](DAS_explainer.md).
- **Next-Box (NB) vs. No-Next-Box (NNB):** NB play sees and plans with both the current piece and the upcoming next-box piece; NNB (blind / no-adjustments) play commits the current piece without knowing the next piece.
- **30 Hz 0-Frame vs. 10 Hz 18-Frame Real-Time (RT):** 30 Hz 0-frame is fast instant-shift tapping with zero reaction delay (where expert play reaches ~99.5%–100% survival to Level 29). 10 Hz 18-frame RT is classic human-speed DAS play with an 18-frame reaction delay before horizontal adjustment, creating genuine midgame top-out risk.
- **Full Level 19 Game (`full19`):** Official NTSC Level 19 start from 0 lines through the Level 29 killscreen transition at 230 lines (20× scoring multiplier through line 139, ramping 21× through 29× across lines 140–229, and 30× on a killscreen-crossing clear).
- **Tetris Rate (TRT):** Percentage of cleared lines scored via 4-line Tetrises.
- **Clean Board (0-Hole Board):** A board state with zero empty cells trapped beneath filled blocks.
- **Vertical Hole Run:** A contiguous vertical column of empty cells beneath a roof (for example, an overhang covering a 10-deep right well is 10 holes, but only 1 vertical hole run — easily uncovered in one clear, unlike 10 scattered garbage holes).
- **Killscreen Sell-Out:** Deliberately stacking high or creating holes in the final lines before Level 29 (L = 224..229) to squeeze out one last 30× killscreen-crossing Tetris instead of keeping a clean stack.

---

## Tablebase & Solver Concepts

- **Markov Decision Process (MDP):** The math framework behind all of our tablebase solvers: a Markov chain where the player chooses each move to maximize expected score (unlike original StackRabbit's hand-tuned heuristic search, which doesn't solve an MDP). Soft-Boundary tablebases approximate out-of-TB exits with NN value guesses, whereas a *Policy-Closed MDP* closes them with real rollouts back into the TB so the solver stays a self-contained, playable game.
- **Tablebase (TB):** A lookup table storing solved optimal continuation values for millions of common 20-row board states (`SRTBV003` for 0-frame stationary, `SRTBV004` for 18-frame RT stationary, `SRTBS001` / `SRMFH001` for finite-horizon).
- **Bellman Backup:** Computing a state's value by taking the maximum over all legal moves of immediate reward plus discounted continuation value.
- **Modified Policy Iteration (MPI):** Our core iterative tablebase solver algorithm, alternating full greedy policy updates with multiple fast fixed-policy value-evaluation sweeps.
- **Stationary Objective (`PerLine` / `PerPiece`), Discount Factor (γ), & E[V(0)]:** Infinite-horizon discounted objectives measured in discounted Tetris-equivalents (1.0 = one 4-line Tetris). `PerLine` discounts future rewards by γ on every cleared line (naturally discouraging wasteful burns); `PerPiece` discounts by γ on every piece placed. E[V(0)] is the solved expected value of an empty board.
- **Finite-Horizon (FH):** Exact undiscounted (γ = 1.0) backward induction over explicit line counts (for example, L = 229 → 0) optimizing total expected NES points rather than a stationary discounted objective.
- **Hard Boundary (V_out = 0) vs. Soft-Boundary Solving:** A hard boundary assigns 0.0 continuation value to any move that leaves the TB. Soft-Boundary solving instead prices out-of-TB exits with a frozen NN value minus a pessimistic safety margin: max(0, V_NN − m), where E_bound is the boundary NN's empty-board value.
- **`K16-Opt2c` & `!fitsKey` Board:** `K16-Opt2c` is our compact 16-byte TB board key supporting up to 9 empty cells beneath the column surface. Any 20×10 board with 10 or more empty cells beneath the surface is `!fitsKey` and cannot be stored in the core TB (notably, a single temporary overhang covering a 10-deep right well is `!fitsKey`).
- **`allOut` Move:** A turn where no legal 1-piece or 2-piece placement lands inside the TB core.
- **Ply-2 TB Re-Entry (`OUT → TB2` / `--out-tb2=1`):** Allowing a ply-1 placement that leaves the TB to re-enter the TB on ply-2 using the known next piece, priced via exact TB lookup rather than an out-of-TB boundary payout.
- **`maxVBoard` (maxV):** The single board with the highest solved value in a tablebase — checked after every solve to verify healthy 0-hole stacks without out-of-distribution value blowups.
- **Compressed Sparse Row (CSR):** A flat offset-plus-array layout (`rowPtr[]` + `edges[]`) for storing variable-length transition lists compactly in memory and on disk.

---

## Neural Network & Training Concepts

- **Neural Network (NN) / NNUE:** Our compact multilayer perceptron (`SRNNV001` stationary, `SRNNF001` finite-horizon; standard v3 architecture: 335 input features → 256 → 64 → 7 or 14 outputs, ~0.4 MB) used to evaluate or rank boards outside the TB.
- **Out-of-Distribution (OOD):** Board configurations rarely or never seen during NN training (such as tall dead stacks or messy multi-hole boards), where an ungrounded NN can produce wildly optimistic value hallucinations.
- **Playout Policy Iteration (PPI):** Estimating out-of-TB board values directly from real simulated playouts rather than bootstrapping from a potentially biased NN.
- **Lower Confidence Bound (LCB):** Training an NN with asymmetric overestimation weight (`--overest-weight > 1`) or subtracting an uncertainty margin so positive prediction errors are penalized harder than negative errors, preventing Bellman maximization from exploiting optimistic NN tails.
- **95th-Percentile Overestimation Tail (p95(+)):** The 95th percentile of positive signed error (V_NN − V_real), measuring worst-case overestimation that a Bellman maximum could exploit.
- **Winner's Curse (Selection Bias):** Upward value bias created when a Bellman maximum chooses among noisy estimates — preferring options whose finite-sample or NN error happened to roll lucky.

---

## Runtime Search & Evaluation Metrics

- **2-Ply vs. 3-Ply `allOut` (k = 6) Runtime Search:** At gameplay time, a 2-ply hybrid agent searches the current and next piece (looking up in-TB landings and evaluating out-of-TB landings with the NN minus a runtime margin m). On `allOut` turns, 3-ply `allOut` (k = 6) expands the top 6 second-piece candidates one extra piece deeper across all 7 random follow-ups.
- **Monte Carlo (MC) Verification & z-Score:** Running thousands of simulated games from an empty board under the solved policy to check that empirical returns match E[V(0)] (for example, *Soft-MC* terminates on out-of-TB exits with the Soft-Boundary NN payout). The z-score measures how many standard errors an observed Monte Carlo mean lies away from the solved value (|z| ≤ 2–3 indicates close agreement within sampling noise).
- **Mean Absolute Error (MAE) & Standard Error (SE):** MAE measures average unsigned prediction error against ground-truth values; SE measures uncertainty (± 1 SE) in a benchmark sample mean across games.
- **Lower Bound vs. Upper Bound:** Any executable policy proves optimal play is *at least* as good as its realized score (a lower bound). Proving optimal play is *at most* some score (an upper bound) requires replacing out-of-core exits with a provably optimistic relaxation.
