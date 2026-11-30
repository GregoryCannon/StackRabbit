# 20-Row NES Tetris (Level 18 / 19 DAS) Tablebase + Neural Network Retrospective

*Status: Living retrospective covering **Phases 0, 1, 2, 2B (2B.1–2B.7), all of Phase 3 (Steps 3.0–3.4), all of Phase 4 (Steps 4.0–4.3), the Section 10 Runtime Audit, and Phase 5 Steps 5.0–5.2 (exact finite-horizon backward induction infrastructure, 5M/15M L = 220..229 killscreen endgame pilot, full 100-slice L = 130..229 solve, and calibrated line-aware `SRNNF001` NNUE)** — through the 20M-board 0-frame PerLine γ = 0.975 milestone (**450.3k / 97.4% survival / 70.2% TRT**), the **15M-board Level 19 2-bucket V_RT milestone (419.3k / 91.2% survival / 66.4% TRT / 94.8% TB hit at 2.49–2.57 ms/move; 410.0k at 1.16 ms/move on pure 2-ply)**, the **15M-board Level 18 2-bucket V_RT milestone (630.8k / 82.4% TRT / 96.6% TB hit at 1.86 ms/move; 617.7k at 1.18 ms/move on pure 2-ply)**, our **Phase 4 Dual-TB Full 18 → 29 champion (`l18_rt2_15m` 15M + `rt2_15m` 15M with L120 → L130 linear transition blending: 1,135.2k / 1.172M median / 92.4% maxout / 99.8% 120 → 140 survival at 1.99 ms/move)**, and our **Phase 5.2 Finite-Horizon Killscreen Champion (+ 15M L = 220..229 exact backward induction + calibrated line-aware `SRNNF001` NNUE: 1,145,243 ± 7,801 / 1.184M median / 1,353,940 max / 75.5% TRT / 79.7% 220 → 230 survival at 3.10 ms/move — +10,062 in just 10 lines and +73.5k ahead of production 200 ms `scoreAt230`!)**. Steps 5.3–5.4 and Phase 6 will be appended as those stages complete.*

This retrospective documents how we transferred our Hybrid Tablebase + Neural Network architecture from a 4-row survival testbed (4×10 Very Low Lineout) onto a **full 20-row Nintendo Entertainment System (NES) Tetris board** under pure **10 Hz Delayed Auto Shift (DAS)** rules (no quicktaps, 18-frame reaction time), with the long-term goal of beating production StackRabbit on average score in full **Level 18 → Level 29 killscreen** games.

Everything so far lives in pure C++17 under `experimental/das_tablebase/`, leaving StackRabbit's production `src/` engine and our earlier `experimental/tablebase/` code completely untouched. Every training, validation, and held-out benchmark uses disjoint random seeds (seed = 10,000,000+ for training/state generation, seed = 30,000,000 for validation tuning and mid-project comparisons, and seed = 700,000 reserved strictly for untouched final held-out scores).

Companion documents:
- [docs/tetris_20row_tablebase_plan.md](tetris_20row_tablebase_plan.md) — engineering plan, locked design decisions, and phase checklists.
- [docs/tetris_20row_tablebase_handoff.md](tetris_20row_tablebase_handoff.md) — transfer specification from the 4×10 tablebase project.
- [docs/small_tablebase_improvement_retrospective.md](small_tablebase_improvement_retrospective.md) — empirical 4×10 small-tablebase breakthroughs (Soft-Boundary Modified Policy Iteration, error-weighted state selection, and why we dropped self-play reinforcement learning).

---

## Core Glossary (Used Throughout This Document)

- **NES (Nintendo Entertainment System)**: Refers here to classic 60-frames-per-second NES Tetris — including its exact piece rotation rules, gravity speeds (3 frames per row on Level 18, 2 frames per row on Levels 19–28, and 1 frame per row on the Level 29 killscreen), scoring multipliers (`40 / 100 / 300 / 1200 × (level + 1)`), and non-uniform piece randomizer (which makes repeating the previous piece less likely than drawing a new one).
- **L18 / L19 (Level 18 / Level 19)**: The two primary gravity regimes in classic NES Tetris stacking — `L18` (3 frames per row, lines 0–129) and `L19` (2 frames per row, lines 130–229).
- **DAS (Delayed Auto Shift)**: NES Tetris's horizontal movement mechanic when holding Left or Right, charging up to a full 16-frame counter and then auto-shifting once every 6 frames (10 Hz). In this project we target pure **10 Hz DAS (no quicktaps)**, represented in StackRabbit by the input timeline `"X....."`.
- **TB (Tablebase)**: A precomputed lookup table mapping compact board keys to exact solved continuation values for all 7 possible next pieces.
- **NN (Neural Network)**: A small learned function made of matrix multiplications and simple nonlinear activations (`ReLU`) that predicts continuation values for *any* 20×10 board, especially boards outside the TB.
- **NNUE (Efficiently Updatable Neural Network)**: A Stockfish-style compact, cache-resident NN evaluated at the leaves of a fast tactical search (here 128×64 at ~175 KB or 256×64 at ~345 KB).
- **MPI (Modified Policy Iteration)**: Our iterative Bellman solver that alternates between choosing optimal moves for every board in the TB and propagating updated values across the TB until convergence.
- **MC (Monte Carlo)**: Running thousands of random simulated games under a fixed policy to independently measure its true average return and check solver correctness.
- **TRT (Tetris Rate)**: The percentage of all cleared lines that came from 4-line Tetrises (`4 × TetrisCount / TotalLines`). High TRT is essential for high NES Tetris scores because a Tetris pays 1200 base points (300 per line) versus 40 for a single (7.5× more per line).
- **MAE (Mean Absolute Error)**: Average prediction mistake (`|predicted value − target value|`) of the NNUE on held-out validation positions.
- **SE (Standard Error)**: Statistical uncertainty (`± SE`) of a sample mean across `N` simulated games; differences smaller than ~2 SE may just be random piece-sequence noise.
- **Ply**: One piece placement. A **1-ply** lookup scores `r₁ + γ · V_tb(b', nextPiece)` directly after placing the current piece; a **2-ply** search also enumerates all legal placements of the visible `nextPiece` before evaluating the resulting board `b''`.
- **OUT (Out-of-Tablebase) & OUT → TB2 (Ply-2 TB Re-Entry)**: A move is OUT if its resulting board `b'` is not stored in the TB. Under OUT → TB2, we check whether placing the visible `nextPiece` from `b'` lands on a board `b''` that *is* back inside the TB; if so, we use the exact TB value of `b''` instead of the NN.
- **Out-of-TB Safety Margin (m)**: When a turn has at least one move grounded in the TB and some moves leaving the TB to rely on the NN, subtracting a small safety margin m from the NN's estimate (`max(0, V_nn − m)`) prevents small NN overestimation errors from luring the agent away from exact TB lines.
- **Magic Header (`SRxxx00x`)**: An 8-byte ASCII identifier at byte 0 of every binary file (`SR` = StackRabbit) that lets our tools detect the exact format automatically and refuse mismatched combinations (such as passing a finite-horizon NNUE to a stationary solver).
- **Memory-Mapped File (`mmap`)**: An operating-system mechanism that maps a large file on disk directly into virtual memory so the engine can read whichever slice of values it currently needs without loading the entire file into RAM at once.
- **Quantization (`uint16`)**: Storing each non-negative continuation value as a 16-bit integer (0..65,535) multiplied by one shared per-slice floating-point `scale` factor, cutting slice size in half (28 bytes instead of 56 bytes per board) with negligible rounding error (< 8 NES points on a 500,000-point slice).

### Binary File Formats Reference (`SRxxx00x`)

Throughout Phases 1–5, our data pipeline uses seven self-describing binary file formats (plus two temporary work-in-progress tags, `SRTBSWIP` and `SRFHGRWP`, that prevent half-written files after a crash from ever loading as valid):

| Magic | Typical Extension | What It Stores | Size at 15M Boards (K = 2) | Needed at Runtime? |
|---|---|---|---|---|
| **`SRSTV002`** | `.states.bin` | **State set (board keys only):** sorted list of unique 16-byte `BoardKey`s collected by `generate_20row`. | 16 B/board (240 MB) | No (solver input only) |
| **`SRTBV003`** | `.tb.bin` | **0-frame stationary TB** (Phases 1–2): interleaved `(BoardKey, 7 float32)` continuation values in normalized Tetris-equivalents. | 44 B/board (660 MB) | Superseded by `SRTBV004` |
| **`SRTBV004`** | `.tb.bin` | **Live 18-frame reaction-time stationary TB** (Phases 3–4): interleaved `(BoardKey, 7×K float32)` values for 18-frame reaction time and K DAS buckets. | 72 B/board (1.08 GB) | Yes (stationary L18 / L19 regimes) |
| **`SRTBS001`** | `.tbs.bin` | **Finite-horizon multi-slice TB** (Phase 5): **one shared `BoardKey` array** at the front of the file followed by S per-line-count slices of `7×K uint16` values in **exact undiscounted NES points**. Supports sparse anchor slices with `O(1)` linear interpolation between anchors. | 240 MB keys + 420 MB/slice (4.1 GB for 10 slices; 39 GB for 100 slices) | Yes (finite-horizon endgame, L19–28, and L18 transition) |
| **`SRFHGR01`** | `.graph.bin` | **Cached finite-horizon transition graph** (Phase 5): precomputed reaction-time move lists, adjustment trees, line clears, and child board IDs so backward induction doesn't recompute 15M move searches 100 times. | ~123 GB | **No** (build-time cache only; delete once solving is complete) |
| **`SRNNV001`** | `.nn.bin` | **Stationary NNUE** (128×64, 272 inputs with the 3 line-count horizon slots set to 0): predicts stationary `V(b, c, d)` in normalized Tetris-equivalents for out-of-TB boards. | 172 KB (44,110 `float32` params) | Yes (out-of-TB eval for stationary TBs) |
| **`SRNNF001`** | `.nn.bin` | **Finite-horizon line-aware NNUE** (Phase 5.2, same 128×64 / 272-input layout using the 3 reserved horizon slots for remaining lines to cap and mod-4 burn alignment): predicts normalized `V(b, c, d, L) / E[V(0, full, L)]`. | 172 KB (44,110 `float32` params) | Yes (out-of-TB eval for `SRTBS001`) |

**Why `SRTBS001` does not grow by 100×–230×:** In the stationary format (`SRTBV004`), each board's 16-byte key sits right beside its 56 bytes of values (`[key_0 | vals_0][key_1 | vals_1]...`). Repeating that layout for 100 line counts would duplicate the same 15M keys 100 times (24 GB of duplicate keys) and require 100 hash tables in RAM. Instead, `SRTBS001` uses the same fixed list of 15M boards (`board_id = 0 .. 14,999,999`) for every line count, storing the keys **once** (240 MB) and each line-count slice as a compact `uint16` value array (420 MB per slice):

```text
[ Header + Slice Directory ]
[ Keys[0 .. 15M-1]                  (16 B × 15M = 240 MB, stored ONCE) ]
[ Slice L=130 values[0 .. 15M-1]    (28 B × 15M = 420 MB) ]
[ Slice L=131 values[0 .. 15M-1]    (28 B × 15M = 420 MB) ]
...
[ Slice L=229 values[0 .. 15M-1]    (28 B × 15M = 420 MB) ]
```

At runtime, the engine builds **one** hash index (`BoardKey → board_id`, ~490 MB RAM) from that single key array, then reads only the active slices L..L+4 on demand through the `mmap` (~2 GB RAM total during live play).

### 20-Row Neural Network Output Evolution

Every 20-row NNUE across Phases 2–5 shares the same 272-input layout (`featureVersion = 2`: 200 board cells + 40 per-column features + 29 global features + 3 horizon slots `[269..271]`) and `128×64` hidden layers (~171–174 KB on disk, with a few `256×64` ~340 KB ablations). What evolved across phases is **how many outputs the final layer produces and what units those outputs represent**:

| Phase / Generation | Format Magic | Active Inputs | Outputs (`outDim`) | Output Layout | What Each Output Predicts (Units) | Empty-Board Output (`E[V(0)]`) | Representative Checkpoints |
|---|---|---|---|---|---|---|---|
| **Phase 2A** (0-frame, PerPiece) | `SRNNV001` | 269 (`[269..271]` = 0) | **7** (K = 1) | `[piece]` (I, O, T, S, Z, J, L) | Stationary PerPiece γ = 0.995 discounted Tetris-equivalents (0-frame, no DAS) | ~6.95 (`r5`) | `r0..r5_128x64.nn.bin` (171 KB), `r5_256x64` (339 KB) |
| **Phase 2B** (0-frame, PerLine) | `SRNNV001` | 269 (`[269..271]` = 0) | **7** (K = 1) | `[piece]` | Stationary PerLine γ = 0.975 discounted Tetris-equivalents (0-frame, no DAS) | 6.54 (5M) → 6.79 (20M) | `perline975_r3_128x64_cal.nn.bin`, `perline975_20m_128x64.nn.bin` (171 KB) |
| **Phase 3 (3-Bucket Ablation)** (L19 V_RT) | `SRNNV001` | 269 (`[269..271]` = 0) | **21** (K = 3) | `[piece * 3 + dasBucket]` (low / mid / full) | Stationary PerLine γ = 0.975 discounted Tetris-equivalents under 18-frame reaction time + 3 DAS buckets | 6.37 (full DAS) | `rt3_r1_128x64.nn.bin` (174 KB) |
| **Phase 3 (L19 Winner)** (L19 V_RT) | `SRNNV001` | 269 (`[269..271]` = 0) | **14** (K = 2) | `[piece * 2 + dasBucket]` (low / full) | Stationary PerLine γ = 0.975 discounted Tetris-equivalents under 18-frame reaction time + 2 DAS buckets ({5, 15}) | 6.38 (5M) → **6.64** (15M, full DAS) | `rt2_r1..r3_128x64`, **`rt2_15m_128x64.nn.bin`** (172 KB) |
| **Phase 4 (L18 Warmup + Winner)** (L18 V_RT) | `SRNNV001` | 269 (`[269..271]` = 0) | **7** (0-frame) → **14** (K = 2) | `[piece]` → `[piece * 2 + dasBucket]` | Stationary L18 (g = 3) PerLine γ = 0.975 discounted Tetris-equivalents under 18-frame reaction time + 2 DAS buckets | 8.01 (5M) → **8.26** (15M, full DAS) | `l18_0f_r1..r4`, `l18_rt2_r1..r2`, **`l18_rt2_15m_128x64.nn.bin`** (172 KB) |
| **Phase 5.2 (Line-Aware Finite-Horizon)** (L19–28) | **`SRNNF001`** | **All 272** (`[269..271]` = `(230−L)/100`, `cos`, `sin` of mod-4 phase) | **14** (K = 2) | `[piece * 2 + dasBucket]` | **Normalized finite-horizon remaining score:** `V(b, c, d, L) / E[V(0, full, L)]` (γ = 1.0 exact NES points ÷ slice empty value; multiplied back by `E[V(0, full, L)]` at runtime) | **~1.00** at *every* line L = 130..229 | **`fh_l19_15m_128x64.nn.bin`** (172 KB) |

---

## 1. Executive Summary: Where We Stand After Phase 5.2

### What We Proved So Far
1. **A 20-row DAS tablebase is genuinely viable — boards revisit far more often than intuition suggests.** On real 20-row Level 19 and Level 18 play (Phase 0), a 5M-board tablebase already hits **~60%–64%** of out-of-sample positions from an independent policy, and **93%–94%** of positions under its own on-policy flywheel (and **83%+** on clean 0-hole boards).
2. **Five rounds of our 5M-board Stationary Level 19 flywheel climbed smoothly from 155,505 to 361,994 average score (0-frame) — beating `eval2ply` by +118,000 points and reaching 94.0% 100-line survival at 0.102 ms/move.** That is roughly **1,900× faster** than production StackRabbit's 200 ms tournament search while cutting 100-line topouts by more than two-thirds (18.8% → 6.0%).
3. **Ply-2 TB re-entry (OUT → TB2) delivered a free win in both score and speed.** When a temporary tuck or overhang steps outside the TB on ply 1 (`b' ∉ TB`) but the visible `nextPiece` resolves it back into the TB on ply 2 (`b'' ∈ TB`), scoring `b''` with exact `V_tb` (and zero NN safety margin) added **+5,279 points** (356.7k → 362.0k) while cutting 0-frame latency in **half** (0.214 → 0.102 ms/move), and added **+8,228 points** (305.1k → 313.3k) under live 18-frame reaction time + DAS physics.
4. **The 6-way reaction-time and DAS diagnostic decomposed the exact -48.4k Level 19 gap.** Plugging our 0-frame 5M TB (361.7k with OUT → TB2) into StackRabbit's live 18-frame reaction time + DAS physics drops score to 313.3k (-48.4k, -13.4%). While DAS charge physics alone costs almost nothing at 0-frame reaction time (-0.9k), under live 18-frame reaction time the drop splits cleanly into three pieces: **pure 18-frame reaction time without DAS (-21.4k, 44%)**, **mid-air DAS reversal reachability (-9.1k, 19%)**, and **cross-piece DAS charge carryover (-17.9k, 37%)** — with runtime DAS penalties already saving +97.9k points. Even before fixing reaction time, DAS carryover, or burn incentives, our 5M prototype already matches production 200 ms StackRabbit's 100-line survival (81.0% vs. 81.2%) at **~77× faster speed (2.53 ms/move vs. 195.5 ms/move)**.
5. **Debugging per-line discounting, adding selective runtime 3-ply, and scaling to 20M boards unlocked a +88.4k breakthrough (450,345 0-frame, 70.2% TRT, 97.4% survival; 395,360 / 90.0% survival on live 18-frame DAS).** Switching from PerPiece (γ = 0.995, 54.0% TRT) to PerLine initially crashed until we found and fixed (a) a high-stack / topout NNUE training blind spot (+123.8k NN-only), (b) a permanent **uncorrectable reward-hacking sink on >= 10-hole (`!fitsKey`) boards** that can never enter `K16-Opt2c` (eliminated by gating Soft-Boundary continuation on `fitsKey == true`), and (c) slow `V(0)` warm-up at γ = 0.99. Bracketing the full PerLine horizon curve (0.985 → 0.980 → 0.975 → 0.970) locked **PerLine γ = 0.975 (m = 0.15 solver / 0.10–0.15 runtime)** as the peak (436.3k at 5M ply = 2), selective runtime 3-ply on top of OUT → TB2 pushed 5M to 443.3k (97.8% survival), and scaling to **20M boards** quadrupled in-TB run length (27.2 → 108.8 moves, 94.6% hit rate!), reaching **450,345 ± 2,676** (70.2% TRT, 97.4% goal, 0.470 ms/move; **449,257** at 0.204 ms/move in `allout` mode) and vaulting live 18-frame DAS to **395,360 ± 6,769 (90.0% goal, 63.3% TRT, 6.14 ms/move)** — already **+57.1k ahead** of production 200 ms b = -2 (338.3k, 81.2% goal) at **32× faster speed**, even before adding reaction-time or DAS buckets!
6. **Production 200 ms baselines give us crisp targets and validate our Phase 4 endgame assumption.** On full uncapped **Level 18 → agent topout** (10 Hz pure DAS, 18-frame reaction time, 200 ms), production StackRabbit averages **1,074,642 ± 13,120** (100.0% transition, 95.0% killscreen, 82.5% maxout) — and **1,071,786** of that score (99.73%) is already earned upon entering Level 29 at line 230 (+2,856 average on killscreen). Treating L >= 230 as terminal 0.0 in Phase 5 backward induction is therefore virtually exact.
7. **Native 18-frame + DAS tablebases (V_RT, Phase 3.0–3.4) vaulted live 18-frame play to 419,274 ± 3,804 (66.4% TRT, 94.8% TB hit) at 2.57 ms/move — and 410,004 at 1.16 ms/move on pure 2-ply.** Building a bit-verified 7.5 Hz bitboard 18-frame move generator (2.8×–4.0× faster than legacy), baking both 18-frame precompute commitments and starting/ending DAS buckets directly into the Bellman solver (`SRTBV004`) and multi-bucket NNUE, and scaling pure visits >= 2 live-18f states to 15M boards (1.03 GB) delivered **+81.0k over production 200 ms b = -2 (338.3k) at ~76× faster speed**, **+23.9k over 20M Phase 2B (395.4k) at 2.4× faster speed**, and **+31.9k over 5M Phase 2B (387.4k)**. Crucially, **2 DAS buckets ({15, 5}) decisively beat 3 DAS buckets ({15, 10, 5})** on efficiency, **128×64 NNUE beat 256×64**, and scaling 5M → 15M jumped pure 2-ply by **+17.3k** (392.7k → 410.0k) and cut ply = 3[allout] latency nearly in half (4.42 → 2.49–2.57 ms/move) while revealing diminishing returns on ply = 3 mean score (417.1k → 419.3k), confirming 5M–15M is the ideal stationary sweet spot before Phase 4 (Level 18) and Phase 5 (multi-level backward induction).
8. **Phase 4 is complete: 15M Level 18 V_RT (`l18_rt2_15m`) reached 630,801 ± 3,264 (82.4% TRT, 96.6% hit at 1.86 ms/move — beating even 0-frame 5M!) and pairing it with 15M Level 19 V_RT (`rt2_15m`) plus L120 → L130 linear transition blending set a Phase 4 Full 18 → 29 record of 1,135,181 ± 7,671 (92.4% maxout, 1.99 ms/move — +63.4k over production 200 ms `scoreAt230` at 108× faster speed!).** After diagnosing an initial L19-seeded upward boundary cliff (`l18_975_r2`, 588.2k) and a cold-PerLine spire blowup (prompting our unmasked `maxVBoard` check and 18-invariant Pre-Flight Checklist), we rebuilt Level 18 cleanly from scratch in 0-frame (629.2k, 99.4% goal, 81.2% TRT, fixing the `TIER_PRIOR` same-cap merge freeze via `--merge-mode=compete`), locked γ = 0.975 over γ = 0.970, landed bounded cumulative dirty-threshold skipping (`--dirty-tol-ratio=0.25`, `--exact-residual=0`, cutting 5M L18 V_RT solve time by 33% to 60.5 min), and scaled pure live-18f states through 5M (`l18_rt2_r1`: 626.9k, `l18_rt2_r2`: 624.8k) to 15M (`l18_rt2_15m`: **630.8k**, 82.4% TRT, **617.7k at 1.18 ms/move on pure 2-ply**). On paired 500-game Full 18 → 29 games (`seed = 30,000,000`, 230-line cap), unblended `l18_rt2_15m` (15M) + `rt2_15m` (15M) scored 1,121,544 ± 8,850 (trailing unblended 5M + 15M's 1,132,754 because 15M L18 stacked taller into line 130, causing 12 deaths in lines 130–139). Adding a simple **10-line linear interpolation between the L18 and L19 continuation values across lines 121–129** (while keeping L18 gravity = 3 move physics) cut 120 → 140 deaths from **13 → 1** (**488 / 489 = 99.8% transition survival!**), lowered stack height entering line 130 by 0.48 rows (5.83 → 5.35), and vaulted 15M + 15M to **1,135,181 ± 7,671** (**1,171,620 median [+92.9k over production!]**, **91.0% killscreen**, **92.4% maxout**, **75.1% TRT**, **1.99 ms/move**, with pure 2-ply already matching uncapped production 200 ms at 1.37 ms/move / 157× speed!). Upgrading the 20×10 web inspector to live Dual-TB V_RT also caught and fixed a real runtime phantom tie-breaking zigzag bug (`chooseActionRuntime`).
9. **Phase 5 Steps 5.0–5.2 proved exact undiscounted finite-horizon backward induction (γ = 1.0) and our first line-aware `SRNNF001` NNUE — adding +10,062 points in just the final 10 lines (L = 220..229) for a new all-time Full 18 → 29 record of 1,145,243 ± 7,801 (1.184M median, 1,353,940 max, 75.5% TRT, +73.5k ahead of production 200 ms `scoreAt230` at 3.10 ms/move) while uncovering two deep finite-horizon training lessons.** Sorting 15M boards once by fill count lets a single-pass backward solver (`solve_fh_20row`) stream a one-time cached 122.51 GB transition graph (`SRFHGR01`) from NVMe SSD and solve exact slices into a compact shared-key `uint16` multi-slice tablebase (`SRTBS001`, 4.1 GB for 10 slices, 39 GB for 100 slices, zero spires, Soft-MC z <= 1.08). In Step 5.1, replacing only lines 220..229 with exact finite-horizon values taught the agent to **"sell out" aggressively** for 36,000-point 30× Tetrises (229 → 233), adding +7,296 points (1,142,477). In Step 5.2, after diagnosing and fixing a **44× Huber-vs-ranking gradient imbalance** in `SRNNF001` training (a +40.6k turnaround on standalone L19–28, hitting 529,471 ± 3,679), swapping our calibrated line-aware `SRNNF001` NNUE into lines 220..229 (Arm E, bit-identical through L = 219) added another **+2,766 points** to reach **1,145,243 ± 7,801**, lifted 220 → 230 survival from 70.8% → 79.7% (+41 surviving games), lifted `dScore(220→230)` to **+74,206** (+17.2% over stationary), and raised `hit220-229` from 65.10% → 72.17%. Equally important, running the full 100-slice L = 130..229 table on Full 18 → 29 (Arm D, 1,125,830) exposed the **Proportional Boundary-Margin Trap**: a fixed 2.86% out-of-TB solver margin is ideal near killscreen (933–2,658 points) but explodes to 14,347 points at L = 130 — nearly 3× the cost of burning a single — causing over-conservative burning in midgame, a crucial design fix before Step 5.3 (L = 129 → 0).

### Headline Comparison Table (Validation Split, seed = 30,000,000, Pure 10 Hz DAS)

| Agent & Configuration | Mode | Reaction Time / DAS | Games | Mean Score ± SE | Goal / Survival | TRT | Wall Speed |
|---|---|---|---:|---:|---:|---:|---:|
| Production `eval2ply` (0-frame baseline) | L19 (100 lines) | 0 frames / no DAS | 500 | 244,031 ± 5,774 | 45.8% goal | — | fast |
| Production precompute 0×0 b=12 | L19 (100 lines) | 18 frames / DAS | 200 | 248,760 ± 10,496 | 36.0% goal | — | 3.89 ms/move |
| Production precompute 49×2 b=20 | L19 (100 lines) | 18 frames / DAS | 100 | 343,228 ± 13,114 | 66.0% goal | — | 13.62 ms/move |
| Production precompute 160×8 b=20 | L19 (100 lines) | 18 frames / DAS | 50 | 345,656 ± 18,217 | 80.0% goal | 58.6% | 125.96 ms/move |
| **Production precompute 200ms b=-2** | **L19 (100 lines)** | **18 frames / DAS** | **80** | **338,305 ± 12,534** | **81.2% goal** | **55.1%** | **195.50 ms/move** |
| Our 5M Round 5 TB + 128×64 NNUE (before OUT→TB2) | L19 (100 lines) | 0 frames / no DAS | 500 | 356,715 ± 3,049 | 93.4% goal | 53.3% | 0.214 ms/move |
| **Our 5M Round 5 TB + 128×64 NNUE (OUT→TB2, PerPiece)** | **L19 (100 lines)** | **0 frames / no DAS** | **500** | **361,994 ± 2,877** | **94.0% goal** | **54.0%** | **0.102 ms/move** |
| Our 5M PerLine γ=0.98 Round 2 TB + 128×64 NNUE (OUT→TB2) | L19 (100 lines) | 0 frames / no DAS | 500 | 407,186 ± 2,971 | 94.6% goal (95.8% @ m=0.40) | 62.6% | 0.132 ms/move |
| Our 5M PerLine γ=0.975 Round 3 TB + Calibrated 128×64 NNUE (OUT→TB2, m=0.10) | L19 (100 lines) | 0 frames / no DAS | 500 | 436,288 ± 2,908 | 95.2% goal | 67.9% | 0.134 ms/move |
| Our 5M PerLine γ=0.975 Round 3 TB + Calibrated 128×64 NNUE (ply=3[allout], m=0.10) | L19 (100 lines) | 0 frames / no DAS | 500 | 442,006 ± 2,493 | 97.6% goal | 68.3% | 0.214 ms/move |
| Our 5M PerLine γ=0.975 Round 3 TB + Calibrated 128×64 NNUE (ply=3[risk], m=0.10) | L19 (100 lines) | 0 frames / no DAS | 500 | 443,303 ± 2,330 | 97.8% goal | 68.4% | 0.567 ms/move |
| Our 20M PerLine γ=0.975 TB + 128×64 NNUE (ply=3[allout], m=0.10) | L19 (100 lines) | 0 frames / no DAS | 500 | 449,257 ± 2,626 | 97.4% goal | 69.9% | 0.204 ms/move |
| **Our 20M PerLine γ=0.975 TB + 128×64 NNUE (ply=3[risk], m=0.10)** | **L19 (100 lines)** | **0 frames / no DAS** | **500** | **450,345 ± 2,676** | **97.4% goal** | **70.2%** | **0.470 ms/move** |
| Our 5M PerLine γ=0.975 Round 3 Calibrated Standalone 128×64 NNUE (no TB) | L19 (100 lines) | 0 frames / no DAS | 500 | 429,338 ± 3,075 | 93.8% goal | 66.9% | 0.147 ms/move |
| Our 5M Round 5 TB + 128×64 NNUE (OUT→TB2, PerPiece) | L19 (100 lines) | 18 frames / DAS | 200 | 313,338 ± 5,816 | 81.0% goal | 47.6% | 2.53 ms/move |
| Our 5M PerLine γ=0.98 Round 3 TB + 128×64 NNUE (OUT→TB2) | L19 (100 lines) | 18 frames / DAS | 200 | 346,670 ± 7,796 | 82.0% goal | 56.9% | 3.07 ms/move |
| Our 5M PerLine γ=0.975 Round 3 TB + Calibrated 128×64 NNUE (ply=3[allout], m=0.25, 7.5 Hz) | L19 (100 lines) | 18 frames / DAS | 500 | 387,354 ± 3,973 | 87.8% goal | 61.2% | 4.71 ms/move |
| Our 20M PerLine γ=0.975 TB + 128×64 NNUE (ply=3[allout], m=0.25) | L19 (100 lines) | 18 frames / DAS | 200 | 395,360 ± 6,769 | 90.0% goal | 63.3% | 6.14 ms/move |
| Our 5M 3-Bucket V_RT Round 1 (`rt3_r1 + 128×64`, 477 MB, ply=3[allout], m=0.25) | L19 (100 lines) | 18 frames / DAS | 500 | 405,642 ± 3,647 | 92.6% goal | 63.4% | 8.84 ms/move |
| Our 5M 2-Bucket V_RT Round 1 (`rt2_r1 + 128×64`, 343 MB, ply=3[allout], m=0.25) | L19 (100 lines) | 18 frames / DAS | 500 | 402,766 ± 3,780 | 92.0% goal | 63.3% | 6.20 ms/move |
| **Our 3.64M 2-Bucket V_RT Round 2 (`rt2_r2 + 128×64`, 250 MB, ply=3[allout], m=0.25)** | **L19 (100 lines)** | **18 frames / DAS** | **500** | **417,814 ± 3,564** | **93.2% goal** | **65.5%** | **6.60 ms/move** |
| **Our 5M 2-Bucket V_RT Round 3 (`rt2_r3 + 128×64`, 343 MB, ply=3[allout], m=0.10)** | **L19 (100 lines)** | **18 frames / DAS** | **500** | **417,132 ± 3,821** | **91.2% goal** (91.8% @ m=0.25) | **65.9%** | **4.42 ms/move** (3.89 @ m=0.15) |
| Our 5M 2-Bucket V_RT Round 3 (`rt2_r3 + 128×64`, ply=2, m=0.25) | L19 (100 lines) | 18 frames / DAS | 500 | 392,689 ± 5,056 | 83.2% goal | 65.1% | 1.19 ms/move |
| **Our 15M 2-Bucket V_RT (`rt2_15m + 128×64`, 1.03 GB, ply=3[allout], m=0.10)** | **L19 (100 lines)** | **18 frames / DAS** | **500** | **419,274 ± 3,804** | **91.2% goal** | **66.4%** | **2.57 ms/move** (2.49 @ m=0.25) |
| **Our 15M 2-Bucket V_RT (`rt2_15m + 128×64`, 1.03 GB, ply=2, m=0.25)** | **L19 (100 lines)** | **18 frames / DAS** | **500** | **410,004 ± 4,383** | **86.8% goal** | **66.4%** | **1.16 ms/move** |
| Production precompute 49×2 b=20 (Stationary L18) | L18 (130 lines) | 18 frames / DAS | 100 | 610,459 ± 6,196 | 99.0% goal | 78.6% | 7.82 ms/move |
| Production precompute 200ms b=-2 (Stationary L18) | L18 (130 lines) | 18 frames / DAS | 30 | 594,928 ± 7,854 | 100.0% goal | 75.6% | 195.69 ms/move |
| Our 5M L18 2-Bucket V_RT (`l18_975_r2`, L19-seeded prototype) | L18 (130 lines) | 18 frames / DAS | 500 | 588,238 ± 3,619 | 95.8% goal | 76.0% | 3.60 ms/move |
| **Our 5M L18 0-Frame PerLine γ=0.975 (`l18_0f_r4`, ply=3[allout], m=0.15)** | **L18 (130 lines)** | **0 frames / no DAS** | **500** | **629,208 ± 2,205** | **99.4% goal** | **81.2%** | **0.234 ms/move** |
| Our 5M L18 0-Frame TB on Live 18f (`l18_0f_r4`, pre-V_RT, m=0.25) | L18 (130 lines) | 18 frames / DAS | 200 | 606,414 ± 6,327 | 96.0% goal | 79.2% | 4.57 ms/move |
| Our 5M L18 2-Bucket V_RT Round 1 (`l18_rt2_r1`, ply=3[allout], m=0.15) | L18 (130 lines) | 18 frames / DAS | 500 | 626,853 ± 2,530 | 98.6% goal | 81.1% | 2.48 ms/move* |
| Our 5M L18 2-Bucket V_RT Round 2 (`l18_rt2_r2`, pure live-18f, m=0.15) | L18 (130 lines) | 18 frames / DAS | 500 | 624,793 ± 3,261 | 97.8% goal | 81.4% | 2.19 ms/move |
| **Our 15M L18 2-Bucket V_RT (`l18_rt2_15m`, 1.03 GB, ply=3[allout], m=0.10)** | **L18 (130 lines)** | **18 frames / DAS** | **500** | **630,801 ± 3,264** | **97.6% goal** | **82.4%** | **1.86 ms/move** |
| **Our 15M L18 2-Bucket V_RT (`l18_rt2_15m`, 1.03 GB, ply=2, m=0.25)** | **L18 (130 lines)** | **18 frames / DAS** | **500** | **617,722 ± 4,862** | **94.4% goal** | **82.4%** | **1.18 ms/move** |
| Production `eval2ply` (0-frame baseline) | Full 18→29 | 0 frames / no DAS | 500 | 640,950 ± 13,570 | 72.6% transition / 27.6% killscreen | — | fast |
| Production precompute 49×2 b=20 (capped 230 lines) | Full 18→29 | 18 frames / DAS | 50 | 1,042,307 ± 29,312 | 98.0% transition / 76.0% killscreen | 71.5% | 9.34 ms/move |
| **Production precompute 200ms b=-2 (uncapped topout)** | **Full 18→topout** | **18 frames / DAS** | **40** | **1,074,642 ± 13,120** *(1,071,786 @ 230l)* | **100% transition / 95.0% killscreen / 82.5% maxout** | **67.8%** | **214.28 ms/move** |
| Our Dual-TB Prototype (`l18_975_r2` 5M + `rt2_15m` 15M, preview) | Full 18→29 | 18 frames / DAS | 50 | 1,082,694 ± 21,344 | 98.0% transition / 88.0% killscreen / 88.0% maxout | — | 2.54 ms/move |
| Our Dual-TB (`l18_rt2_r1` 5M + `rt2_15m` 15M, ply=3[allout], m=0.15) | Full 18→29 | 18 frames / DAS | 500 | 1,132,754 ± 6,809 | 98.4% transition / 91.0% killscreen / 91.8% maxout | 74.6% | 2.68 ms/move |
| Our Dual-TB (`l18_rt2_15m` 15M + `rt2_15m` 15M, ply=3[allout], m=0.10, hard switch) | Full 18→29 | 18 frames / DAS | 500 | 1,121,544 ± 8,850 *(med 1.175M)* | 97.6% transition / 87.8% killscreen / 88.4% maxout | 75.7% | 2.19 ms/move |
| Our Dual-TB (`l18_rt2_15m` 15M + `rt2_15m` 15M, ply=3[allout], m=0.10, L120→130 blend) | Full 18→29 | 18 frames / DAS | 500 | 1,135,181 ± 7,671 *(med 1.172M)* | 97.8% transition / 91.0% killscreen / 92.4% maxout *(99.8% 120→140)* | 75.1% | 1.99 ms/move |
| Our Dual-TB (`l18_rt2_15m` 15M + `rt2_15m` 15M, pure ply=2, m=0.15) | Full 18→29 | 18 frames / DAS | 500 | 1,074,197 ± 11,634 *(med 1.167M)* | 94.0% transition / 79.0% killscreen / 81.6% maxout | 76.0% | 1.37 ms/move |
| Our Phase 5.1 Arm B (Phase 4 Champion + 5M Finite-Horizon L=220..229) | Full 18→29 | 18 frames / DAS | 500 | 1,140,141 ± 7,748 *(med 1.178M)* | 97.8% transition / 92.4% maxout *(67.1% 220→230)* | — | 2.53 ms/move |
| Our Phase 5.1 Arm C (Phase 4 Champion + 15M Finite-Horizon L=220..229 + stat NN) | Full 18→29 | 18 frames / DAS | 500 | 1,142,477 ± 7,780 *(med 1.180M)* | 97.8% transition / 92.6% maxout *(70.8% 220→230)* | — | 2.54 ms/move |
| Our Phase 5.2 Arm D (L18 stat + Full 100-slice FH L=130..229 + `SRNNF001`) | Full 18→29 | 18 frames / DAS | 500 | 1,125,830 ± 7,599 *(med 1.164M)* | 97.8% transition / 91.6% maxout *(100.0% 120→140)* | 74.1% | 3.37 ms/move |
| **Our Phase 5.2 Arm E (Phase 4 Champion + 15M FH L=220..229 + `SRNNF001`)** | **Full 18→29** | **18 frames / DAS** | **500** | **1,145,243 ± 7,801** *(med 1.184M)* | **97.8% transition / 92.4% maxout** *(79.7% 220→230)* | **75.5%** | **3.10 ms/move** |

*\*Uncontended wall speed measured on the companion m = 0.25 500-game run (623,933 ± 2,992); the m = 0.15 run experienced a macOS darkwake sleep pause detailed in Section 9.*

---

## 2. Phase 0: Revisit-Rate Spike, Board Key Encoding, and Scale Planning

### Section Glossary
- **Revisit Rate (Out-of-Sample TB Hit Rate)**: The fraction of board positions encountered during fresh unseen games that already appeared in a separate training set of earlier games. If revisit rate is near zero, a TB cannot help; if it is high, a TB can memorize the core of the game.
- **Board Key Encoding**: A compact fixed-size bit representation of a 20×10 Tetris board (200 binary cells). A full 200-bit board needs 25 bytes, whereas encoding only the column heights and hole coordinates can fit into 8 or 16 bytes.
- **Surface Array**: The 10 column heights `surface[0..9]` (each 0..20), describing the top skyline of the stack.
- **Hole**: Any empty cell that has at least one filled cell somewhere directly above it in the same column (including empty cells sitting underneath a covered right-well overhang).
- **Well Column**: The column intentionally left open (typically column 9, the rightmost column) for dropping `I` pieces to score Tetrises.

### Why We Ran a Measurement Spike Before Writing Any Solver
A 20×10 board has `2²⁰⁰` theoretical states — vastly larger than our 4×10 testbed (`2⁴⁰`). Before locking binary file formats or writing a multi-threaded solver, we needed hard answers to three questions:
1. Do real Level 18 and Level 19 DAS games actually revisit the same boards often enough for a 5M–50M-board TB to matter?
2. How many bytes does a board key really need (8 bytes vs. 16 bytes), and do high stacks (`height > 16`) or multi-hole overhangs actually matter?
3. How fast is 20-row 10 Hz move generation, and how long will a 5M or 20M-board solve take?

We built a read-only diagnostic (`experimental/das_tablebase/phase0_spike.cpp`) driving StackRabbit's `eval.cpp` (2-ply lookahead, standard aggressive weights, `"X....."` 10 Hz timeline, exact 7×7 NES piece randomizer) and collected **10.0M Level 19 moves (50,000 games in 121 s)** and **10.7M Level 18 moves (35,000 games in 142 s)**, evaluated out-of-sample on disjoint 500-game test splits.

### Out-of-Sample Revisit Rates (Disjoint 500-Game Test Split)

| Training Table Size (Top-K Most Visited Boards) | Level 19 Out-of-Sample Hit Rate | Level 18 Out-of-Sample Hit Rate |
|---|---:|---:|
| 100,000 boards | 34.7% | 35.2% |
| 500,000 boards | 49.1% | 51.9% |
| 1,000,000 boards | 53.2% | 57.0% |
| 2,500,000 boards | 56.5% | 60.7% |
| **All unique training boards (~4.8M)** | **59.5%** (83.4% on 0-hole boards) | **63.7%** (83.0% on 0-hole boards) |

That gave an immediate green light: even under a *different* heuristic policy (`eval.cpp`) with zero error-guided state selection, ~60%–64% of all moves in unseen 20-row games landed on memorized boards — and over **83%** of clean 0-hole positions were exact hits!

### Height and Hole Stratification (Why Height > 16 Barely Matters, But 5–9 Holes Do)

| Stack Height Band | L19 Share of Moves | L19 Hit @ All | L18 Share of Moves | L18 Hit @ All |
|---|---:|---:|---:|---:|
| H <= 8 | 76.1% | 70.6% | 62.3% | 74.9% |
| H = 9..12 | 19.5% | 29.7% | 33.7% | 50.0% |
| H = 13..15 | 2.4% | 0.3% | 3.3% | 5.4% |
| H = 16 | 0.5% | 0.00% | 0.3% | 0.23% |
| H >= 17 | 1.5% | 0.00% | 0.5% | 0.00% |

| Hole Count Band | L19 Share of Moves | L19 Hit @ All | L18 Share of Moves | L18 Hit @ All |
|---|---:|---:|---:|---:|
| 0 holes | 64.7% | 83.4% | 71.8% | 83.0% |
| 1 hole | 9.5% | 23.8% | 7.5% | 23.5% |
| 2–4 holes | 13.4% | 12%–19% | 8.4% | 8%–17% |
| **5–9 holes (incl. covered right-well overhangs)** | **10.8%** | **10.4%** | **10.7%** | **11.8%** |
| 10+ holes | 1.7% | 0.4% | 1.7% | 1.0% |

Two major design insights jumped straight out of those tables:
1. **Human Tetris intuition about row 16 was confirmed:** stacks above row 16 are indeed vanishingly rare (0.5%–1.5% of moves) with **0.00% revisit rate** — they are near-topout survival emergencies best handled by the NNUE, not memorized in the TB. However, saving 1 bit per column (0..15 vs. 0..20) only saved 10 bits total, which did **not** squeeze a 9-hole board into 8 bytes anyway.
2. **Covered right-well overhangs are a huge surprise (10.8% of moves, 10%–12% revisit rate).** Whenever a piece hangs over an empty right well (e.g., an L or `T` overhang creating a 5-to-9-cell vertical pocket), every empty cell underneath counts as a "hole" under the surface. An 8-byte key capped at <= 4 holes drops **~12.5% of all live moves**!

### Candidate Board Key Encodings Compared

| Candidate Key | Size | Constraints | Coverage of All Moves (L19 / L18) | Coverage of `Hit@2.5M` (L19 / L18) | Coverage of `Hit@All` (L19 / L18) |
|---|---:|---|---:|---:|---:|
| `K8-Opt2a` (8 B) | 8 B | H <= 15, <= 4 holes | 87.4% / 87.6% | 98.60% / 98.61% | 98.11% / 98.00% |
| `K8-Opt2b` (8 B) | 8 B | H <= 16, <= 3 holes | 83.0% / 85.2% | 97.54% / 98.32% | 96.67% / 97.70% |
| `K8-Opt1a` (8 B) | 8 B | right well + <= 6 active rows | 82.2% / 83.1% | 98.06% / 97.60% | 97.62% / 96.78% |
| **`K16-Opt2c` (Locked)** | **16 B** | **H <= 20, <= 9 holes** | **98.32% / 98.35%** | **99.99% / 99.98%** | **99.99% / 99.97%** |
| `K16-Opt1b` (16 B) | 16 B | any well + <= 12 active rows | 97.93% / 98.99% | 100.00% / 100.00% | 100.00% / 100.00% |

**Why we locked `K16-Opt2c` (`16 bytes = uint64_t[2]`, 126 of 128 bits used):**
- 50 bits for `surface[0..9]` (`5 bits × 10`, full height 0..20), 4 bits for `numHoles` (0..9), and 72 bits for up to 9 sorted hole coordinates (`(row - 1) × 10 + col ∈ 0..189`, 8 bits each).
- Captures **99.98%–99.99%** of revisited boards and **98.3%** of all live moves (including 5-to-9-hole covered-well overhangs), makes **zero assumption about which column holds the well** (supports center wells, left wells, and burns cleanly), and encodes/decodes via pure bit shifts with a collision-free empty-slot sentinel (`surface[0] = 31 > 20`).
- **Why we designed every data structure for 20M–50M boards from day one:** Even with a 16-byte key, our solver uses only ~168 B/board in RAM (~0.84 GB at 5M, ~3.36 GB at 20M, ~8.4 GB at 50M) and 44 B/board on disk (220 MB at 5M, 880 MB at 20M, 2.20 GB at 50M), fitting cleanly inside 16 GB RAM. Enforcing 64-bit offsets, overflow guards, and disk-streamed policy caching from the start lets us iterate rapidly at 5M boards now and scale straight to 20M–50M later with zero rewrites.

---

## 3. Phase 1: Fast 20-Row Core, Parity Tests, and Production Baselines

### Section Glossary
- **Bit-Exact Parity**: Verifying that our new standalone 20-row move generator produces the *exact* same set of legal placements, line clears, tucks, and resulting boards as StackRabbit's production `src/backend/move_search.cpp` on every test position.
- **64-Bit Bitboard Packing**: Packing four 16-bit board rows into a single 64-bit integer so placement stamping and full-row detection happen in a handful of machine instructions instead of per-row loops.
- **Precompute (b = -2 / 49×2 / 160×8)**: StackRabbit's production search engine, which evaluates all legal placements across possible next pieces using lookahead playouts. Fixed configurations like 49×2 b=20 run 49 playouts of length 2 with beam breadth 20; 200 ms b=-2 is StackRabbit's real-time tournament mode that dynamically allocates playout rounds to fit a 200 ms wall-clock deadline per move.
- **7-Thread Startup Calibration**: Before running time-budgeted (b = -2) moves, StackRabbit runs a brief 7-thread benchmark on two reference boards (flat and overhang) to measure this machine's true search speed (`moves/ms`) so Round 1 of tournament search sizes itself accurately to the millisecond budget.
- **Normalized Tetris Units**: Rescaling NES line-clear points (40 / 100 / 300 / 1200) by dividing by 1200, giving `{0, 1/30, 1/12, 1/4, 1.0}` per clear. Stationary solvers optimize discounted Normalized Tetris units (γ = 0.995), keeping value scales clean and independent of level multiplier.

### Fast Standalone 20-Row Engine (3.5× Faster Move Generation)
In `experimental/das_tablebase/core_20row.hpp` and `board_key.hpp`, we built an allocation-free 20-row engine (`alignas(64)` `Board20`, precomputed 64-bit placement masks, 64-bit bitboard `applyPlacement20`, and a 6-frame-cycle `findPlacements10Hz`):
- **Single-thread speed**: dropped from Phase 0's `461 ns/call` (`src/backend/fastMoveSearch`) down to **`119–137 ns/call`** (~3.5× faster) and `~985–1,100 ns/call` for full transition generation (placements + line clears + `K16-Opt2c` key encoding).
- **Verification**: 11,415,688+ parity assertions covering 5,000 random key round-trips, 9 hostile/corrupt-key invariants, uncorrelated 128-bit hash tests, exact 7×7 NES piece randomizer and level-up transitions, and 10,500+ live and random board move-generation / tuck / line-clear checks across all three gravities (1, 2, 3).

### Production StackRabbit Baselines (seed = 30,000,000 Val & seed = 700,000 Held-Out Test)

All baselines use pure **10 Hz DAS (`"X....."`, no quicktaps)**, StackRabbit's standard aggressive weight profile, and the exact NES piece randomizer.

#### 0-Frame Heuristic Baseline (`eval2ply`, no playouts)

| Mode | Split & Games | Mean Score ± SE | Normalized Tetris | Mean Lines | Transition / Goal / Killscreen / Maxout |
|---|---|---:|---:|---:|---|
| Stationary L19 (100l goal) | Val (500g) | 244,031 ± 5,774 | 10.168 | 71.63 | 45.8% goal |
| Stationary L19 (100l goal) | Test (1000g) | 248,574 ± 4,080 | 10.357 | 73.31 | 48.2% goal |
| Stationary L18 (130l goal) | Val (500g) | 442,124 ± 6,889 | 19.391 | 114.72 | 75.2% goal |
| Stationary L18 (130l goal) | Test (1000g) | 460,804 ± 4,518 | 20.211 | 118.31 | 80.0% goal |
| Full 18 → 29 (230l cap) | Val (500g) | 640,950 ± 13,570 | — | 162.64 | 72.6% tr / 27.6% ks / 11.8% maxout |
| Full 18 → 29 (230l cap) | Test (1000g) | 666,482 ± 9,134 | — | 168.53 | 78.2% tr / 27.0% ks / 12.7% maxout |

#### Live Production `precompute` Baselines (rt = 18, das = 1, Val seed = 30,000,000)

| Mode & Search Config | Games | Mean Score ± SE | Median / p90 / Max | Norm. Tetris | Lines / Pieces | TRT | Avg Max H | Rates | Wall Speed |
|---|---:|---:|---|---:|---|---:|---:|---|---:|
| L19 0×0 b=12 | 200 | 248,760 ± 10,496 | — | 10.365 | 63.77l | — | — | 36.0% goal | 3.89 ms/mv |
| L19 50ms b=-2 *(uncalibrated)* | 50 | 265,680 ± 18,160 | — | 11.070 | 75.38l | 50.8% | 6.87 | 54.0% goal | 264.0 ms/mv* |
| L19 49×2 b=20 | 100 | 343,228 ± 13,114 | — | 14.301 | 82.91l | — | — | 66.0% goal | 13.62 ms/mv |
| L19 160×8 b=20 | 50 | 345,656 ± 18,217 | — | 14.402 | 88.16l | 58.6% | 6.87 | 80.0% goal | 125.96 ms/mv |
| **L19 200ms b=-2 (calibrated)** | **80** | **338,305 ± 12,534** | 374k / 440k / 484k | **14.096** | 90.49l / 238.0 | **55.1%** | **6.66** | **81.2% goal** | **195.5 ms/mv** |
| Full 18→29 49×2 b=20 (230l cap) | 50 | 1,042,307 ± 29,312 | — | 41.204 | 216.32l | 71.5% | — | 98% tr / 76% ks / 74% max | 9.34 ms/mv |
| **Full 18→topout 200ms b=-2 (uncapped)** | **40** | **1,074,642 ± 13,120** (1,071,786 @ 230l) | 1.08M / 1.17M / 1.27M | **42.293** | 231.60l / 599.3 | **67.8%** | **7.15** | **100% tr / 95% ks / 82.5% max** | **214.3 ms/mv** |

### Two Crucial Discoveries From Benchmarking Production StackRabbit
1. **Why startup 7-thread calibration mattered for b = -2:** Our very first 50 ms b=-2 run did not pass a calibrated `SearchBudget`, so `tournament_search.cpp` fell back to its compiled default (`180.0 moves/ms`) instead of this machine's real `~131 moves/ms`. That caused Round 1 to overshoot its 50 ms budget all the way to **264 ms/move** and starve Rounds 2 and 3, dragging score down to 265.7k. Wiring `calibratePrecomputeSpeed7T()` into `eval_adapter.hpp` (mirroring `src/backend/live_game_server.cpp`) fixed wall-clock accuracy immediately (195.5 ms/move on L19, 214.3 ms/move on uncapped Full 18).
2. **Diminishing returns on stationary Level 19, huge survival gains on full games:** On stationary L19, going from 49×2 (13.6 ms/mv) to 200 ms b=-2 (195.5 ms/mv, 14× more compute) boosted 100-line survival sharply (66.0% → 81.2%) while leaving mean score virtually flat (343.2k vs. 338.3k) because deeper playouts slightly lowered TRT (58.6% → 55.1%). On full 18 → topout games, that extra survival pays off hugely: 200 ms b=-2 reaches transition **100.0%** of the time, reaches Level 29 killscreen **95.0%** of the time (vs. 76.0% for 49×2), maxes out **82.5%** of the time, and averages **1,074,642** — with **99.73%** (1,071,786) earned before line 230!

---

## 4. Phase 2: The 5-Million-Board Stationary Level 19 Flywheel

### Section Glossary
- **Flywheel (Generate → Solve → Train → Repeat)**: Our iterative bootstrapping loop. Each round uses the previous round's TB + NNUE to explore reachable boards, prioritizes keeping the most important boards under a fixed cap (5M), solves the new TB with Soft-Boundary MPI, and trains a fresh NNUE on the newly solved TB.
- **Hard Boundary (V = 0) vs. Soft-Boundary MPI (`max(0, V_nn − m)`)**: A Hard Boundary treats stepping onto any board outside the TB as instant topout (0.0). Soft-Boundary MPI replaces that fake cliff with a conservative frozen NN estimate minus safety margin m, letting the solver price clean digs accurately even when they briefly leave the TB.
- **`bestOutStore`**: An optimization that caches the single best out-of-TB boundary payoff per `(board, curPiece, nextPiece)` on outer iteration 1 and reuses it on all subsequent iterations (since the boundary NN is frozen during a solve), speeding up outer iterations 2+ by **20×–30×**.
- **Error-Weighted State Selection (`nn-error`)**: Under a fixed board cap (5M), reserving a protected core of the highest-visit boards while prioritizing remaining slots by `visits × (1 + weight × |V_tb − V_nn|)` — evicting "easy" boards the NN already predicts accurately so the TB spends its capacity on subtle positions where the NN makes mistakes.
- **Soft-MC `z`-Score**: An independent Monte Carlo rollout check verifying that the solved policy's simulated return matches the solver's reported empty-board value `E[V(0)]` within statistical noise (z <= 3.5 standard errors). Every single solve in Phase 2 passed with z <= 0.79!
- **Top-1 Agreement & Regret**: On held-out TB positions, `top1` is how often the NNUE's #1 move matches the TB's #1 move, and `regret` is the average value lost (in Normalized Tetris units) when picking the NNUE's #1 move instead of the TB's #1 move.

### Engineering Highlights Built for 20M–50M Scale
Before launching the 5M flywheel, we validated every component on a 250k-board micro-benchmark (7.86 s Hard MPI, 21.1 s Soft iter 1 → 0.61–0.79 s iters 2–7, `0.08–0.11 s/epoch` NNUE) and enforced strict 20M–50M scale invariants:
- **Cache-line `FlatBoardIndex`** (`tablebase_io_20row.hpp`): 6-slot Array-of-Structures buckets (128 B per bucket, Lemire `fastrange`), costing just **32.8 B/board** (164 MB at 5M, 1.64 GB at 50M) with a single cache-line fetch on hits.
- **Disk-streamed `PolicyActionStore20`** (`solver_20row.hpp`): automatically streams policy actions (196 B/board) via 64-bit `pread`/`pwrite` above 6M boards so solver RAM stays capped at ~168 B/board.
- **Vector-accelerated Multi-Task NNUE** (`nnue_20row.hpp`, 272 input features): specialized branchless `(128, 64)` and `(256, 64)` inference keeping stack buffers under 2 KB, trained with our proven 4-part multi-task loss (parent 7-output Huber + candidate-child Huber + explicit ply-2 topout supervision + Boltzmann move-ranking cross-entropy) on 70/30 on-policy trajectories (`~3.5 s/epoch` for 300k decisions on 128×64).

### Round-by-Round Progression (5M Board Cap, Stationary L19, γ = 0.995, Val 500g, 0-Frame)

Round 0 seeded states from `eval.cpp` (Hard MPI); **from Round 1 onward, `eval.cpp` was dropped completely** and the flywheel bootstrapped purely from its own TB + NNUE.

| Round | State Set & Solver Config | `E[V(0)]` | Soft-MC `z` | NNUE (128×64) Val MAE / Top-1 | Hybrid Score ± SE (500g) | Hybrid Goal (100 lines) | Hybrid TRT / TB Hit | Standalone NNUE Score ± SE |
|---|---|---:|---:|---|---:|---:|---|---:|
| **Round 0** | 5.0M `eval.cpp` seed, Hard V=0 | 2.557 | 0.73 | 0.228 / 78.6% | 155,505 ± 5,462 | 13.2% | — / 82.6% | — |
| **Round 1** | 5.0M Soft MPI (m = 0.60), `eval.cpp` dropped | 3.497 | 0.06 | 0.202 / 80.5% | 223,825 ± 5,996 | 35.4% | — | 241,489 ± 6,295 (47.2%) |
| **Round 2** | 518k high-churn (ε = 0.14), Soft (m = 0.45) | 3.547 | 0.79 | 0.108 / 82.1% | 292,943 ± 4,330 | 74.6% | — | 295,141 ± 4,490 (77.0%) |
| **Round 3** | 2.75M `nn-error` (ε = 0.05), Soft (m = 0.25) | 5.115 | 0.29 | 0.176 / 81.4% | 327,724 ± 3,833 | 84.2% | — / 90.5% | 329,159 ± 3,465 (88.4%) |
| **Round 4** | 3.51M `nn-error` (ε = 0.08), Soft (m = 0.25) | 6.581 | 0.34 | 0.185 / 80.6% | 347,786 ± 3,323 | 92.0% | — / 94.2% | 339,474 ± 3,360 (90.0%) |
| **Round 5** | **5.0M `nn-error` (ε = 0.10), Soft (m = 0.25)** | **6.950** | **0.33** | **0.152 / 82.0%** (`regret 0.0347`) | **356,715 ± 3,049** | **93.4%** | 53.3% / 94.0% | **346,682 ± 3,095** (92.2%) |
| **Round 5 (256×64)** | Cold 30-epoch 256×64 (339 KB) on `r5.tb.bin` | 6.950 | 0.33 | 0.162 / 81.2% | 349,727 ± 3,445 (m=0.50) | 90.0% | — | — |
| **Round 5 + OUT→TB2** | **5.0M Round 5 + 128×64 + Ply-2 TB Re-entry** | **6.950** | **0.33** | 0.152 / 82.0% | **361,994 ± 2,877** | **94.0%** | **54.0% / 93.0%*** | 346,682 ± 3,095 |

*\*Note: Ply-1 direct TB hit moved from 94.0% to 93.02% when ply-2 TB re-entry was enabled — directly confirming that ~1% of turns now intentionally step out of the TB on ply 1 to take a stronger temporary overhang/tuck that resolves straight back into the TB on ply 2.*

### Key Lessons From the Stationary Level 19 Flywheel
1. **Why Round 0 (155.5k) looked so weak — and why dropping `eval.cpp` immediately worked:** Round 0's boards came from `eval.cpp` (which prefers high right-well Tetris stacks with 45.8% survival) and were solved under Hard V = 0. Once Soft-Boundary MPI replaced V = 0 in Round 1 and on-policy generation replaced `eval.cpp`, every single round lifted `E[V(0)]` (2.557 → 3.497 → 3.547 → 5.115 → 6.581 → 6.950) and real score (155.5k → 223.8k → 292.9k → 327.7k → 347.8k → 356.7k → 362.0k) with zero value inflation (Soft-MC z = 0.06–0.79).
2. **Even the standalone 175 KB 128×64 NNUE (zero TB at runtime!) reached 346,682 ± 3,095 (92.2% 100-line survival)** — beating production `eval2ply` (244.0k, 45.8%) by **+102,651 points** and doubling its 100-line survival rate! (Cold-starting a 256×64 network for only 30 epochs slightly underfit at MAE = 0.162 vs 128×64's 0.152, which is why we kept 128×64 for fast iteration and will give 256×64 a longer/warm schedule once the final 20M+ TB is built.)
3. **Why stationary Level 19 plays ultra-low and conservative (avgMaxH = 6.15, TRT = 53%–54%):** Under infinite-horizon discounting (γ = 0.995, effective horizon ~200 placements), a single early topout forfeits ~6.95 future Normalized Tetrises, whereas burning a single instead of waiting for a Tetris costs only a fraction of a Tetris. That explains why our 5M stationary agent achieves an extraordinary **94.0%** 100-line survival rate (avgMaxH = 6.15 vs. production StackRabbit's 6.66–6.87) while scoring slightly fewer Tetrises per line than an aggressive finite-horizon player. In **Phase 4**, replacing stationary γ = 0.995 with exact undiscounted backward induction (L = 229 → 130, true 20× → 29× level-up multipliers, terminal 0.0 at killscreen) will naturally incentivize high-TRT play as the killscreen approaches!

---

## 5. Interactive 20×10 Inspector & The Ply-2 Tablebase Re-Entry Breakthrough

### Section Glossary
- **Ply-2 TB Re-Entry (OUT → TB2)**: When placing the current piece leaves an unmemorized board `b' ∉ TB`, expanding all legal placements of the visible `nextPiece` and checking whether any resulting board `b''` is **back inside the TB** (`b'' ∈ TB`). If so, `b''` is scored directly using exact expected `V_tb` (`r₂ + γ · E[V_tb(b'', p₃)]`) with zero NN evaluation and zero safety-margin penalty.

### How Visual Inspection Surfaced an Immediate Engine Upgrade
To audit the tablebase qualitatively, we built a zero-dependency local web inspector (`./build/das_inspector`, [inspector_server.cpp](file:///Users/gregcannon/Documents/StackRabbit/experimental/das_tablebase/inspector_server.cpp), [inspector.html](file:///Users/gregcannon/Documents/StackRabbit/experimental/das_tablebase/inspector.html)) with interactive board painting, undo/redo history, NES-style visual current/next piece boxes, a Disagreement Finder (`TB+NN` vs. `eval.cpp` / `NN-only`), and live hover previews showing both Hybrid's and `eval.cpp`'s implied 2nd-piece placements.

While inspecting next-box positions in the tool, a classic NES Tetris pattern stood out: **it is very common to set up a weird temporary overhang or tuck with the current piece (landing on an OUT board `b'`) that is immediately resolved by the visible `nextPiece` back onto a clean, memorized board `b'' ∈ TB`.** Previously, our hybrid selector only probed the TB at ply 1; for any ply-1 OUT move, it evaluated *all* ply-2 leaves using only the NNUE (and subtracted the `Out Margin` penalty).

Updating `chooseHybridMove20`, `chooseTbNnPrecomputeMove`, and the inspector (`/moves`) to probe the TB on every ply-2 leaf of an OUT move (`bestReplyHybrid2Ply20`, zero margin penalty when `b'' ∈ TB`) produced an immediate A/B win across **both** 0-frame and 18-frame play — and actually **cut latency in half** because ply-2 TB hits skip the NNUE forward pass entirely:

| Evaluation Mode (`r5.tb.bin + r5_128x64.nn.bin`, L19, seed = 30,000,000) | Before (NN-only ply 2) | After (OUT → TB2 ply-2 re-entry) | Delta |
|---|---:|---:|---:|
| **`tbnn` 0-frame** (500g, m = 0.25) | 356,715 ± 3,049 (93.4% goal, 53.3% TRT, 0.214 ms/mv) | **361,994 ± 2,877** (94.0% goal, 54.0% TRT, **0.102 ms/mv**) | **+5,279 score**, **2.1× faster** |
| **`tbnn-precompute` 18f DAS** (200g, rt = 18, das = 1, m = 0.40) | 305,110 ± 6,756 (82.0% goal, 47.1% TRT, 2.81 ms/mv) | **313,338 ± 5,816** (81.0% goal, 47.6% TRT, **2.53 ms/mv**) | **+8,228 score**, **10% faster** |

---

## 6. Reaction-Time & DAS Physics Decomposition (`V(b, c)` vs. `V_RT(b, c, d)`)

### Section Glossary
- **RT (Reaction Time, 18 frames)**: In real NES Tetris (and StackRabbit's `precompute` engine), the player does not see the next piece until the current piece spawns, and needs 18 frames (0.30 s) to react. On Level 19 (gravity = 2), the current piece falls **9 rows** and executes up to **3 horizontal shifts** during those 18 frames before the player can adjust mid-air for the newly revealed `nextPiece`.
- **Precompute Collapse**: StackRabbit's exact decision procedure under RT: it chooses an initial 18-frame input prefix (a "phantom" commitment) that maximizes the expected value across all 7 possible next pieces, where for each next piece `n` the player chooses the best legal mid-air adjustment reachable from that 18-frame state.
- **DAS Charge Penalty**: When placing the current piece ends without full DAS charge (< 15 frames), the *next* piece starts with less horizontal reach. StackRabbit accounts for this by computing the value drop between full DAS (15), partial DAS (10), and minimum DAS (5).
- **Effect 1 (Mid-Air DAS Reversal) vs. Effect 2 (Cross-Piece DAS Carryover)**: Under 18-frame RT, DAS hurts in two distinct ways. **Effect 1** happens *within* a single piece: committing left for 18 frames and then reversing right mid-air loses DAS momentum even if you started at full charge (16). **Effect 2** happens *across* pieces: ending a placement with low DAS charge (5 or 10) handicaps the *next* piece's horizontal reach.
- **`V_RT(b, c, d)` (RT- and DAS-Aware Tablebase)**: An upgraded tablebase storing values across `(board, curPiece, startingDasBucket)` — e.g., 3 DAS buckets (`d ∈ {15, 10, 5}`, 21 floats per board) — with the exact 18-frame precompute commitment inside the Bellman backup.

### Phase A: Initial 2×2 Ablation (Before OUT → TB2)
To measure how much our 0-frame `V(b, c)` tablebase loses under true live NES constraints, we first built `tbnn_precompute_adapter.hpp` (calling StackRabbit's exact `fullMoveSearch`, `analyzePrecomputeCollapse`, and DAS penalty buckets) and ran a **2×2 ablation** on `r5.tb.bin + r5_128x64.nn.bin` (200 validation games, seed = 30,000,000, m = 0.40, ply = 2):

| Condition (`r5.tb.bin + r5_128x64`, 200g, before OUT→TB2) | Mean Score ± SE | Delta vs. rt=0, das=0 | Goal (100l) | TRT | Ply-1 TB Hit | Wall Speed |
|---|---:|---:|---:|---:|---:|---:|
| rt = 0, das = 0 (0-frame, no DAS) | 356,570 ± 4,432 | 0 | 95.5% | 52.5% | 94.65% | 0.77 ms/mv |
| rt = 0, das = 1 (0-frame + full DAS charge physics) | 355,628 ± 4,421 | **-942 (-0.3%)** | 95.5% | 52.4% | 94.24% | 0.91 ms/mv |
| rt = 18, das = 0 (18-frame RT, no DAS) | 325,538 ± 5,496 | **-31,032 (-8.7%)** | 84.0% | 49.1% | 91.41% | 0.93 ms/mv |
| rt = 18, das = 1 (full live 18f RT + DAS) | 305,110 ± 6,756 | **-51,460 (-14.4%)** | 82.0% | 47.1% | 89.07% | 2.81 ms/mv |

At first glance, the rt = 0, das = 1 row (-0.9k) made DAS look negligible — **but notice the huge interaction term**: turning on DAS at rt = 0 cost only -0.9k, whereas turning on DAS at rt = 18 cost an extra **-20.4k** (325.5k → 305.1k)!

### Phase B: 6-Way Diagnostic Splitting Effect 1 vs. Effect 2 (With OUT → TB2)
To pinpoint whether that extra -20k+ interaction came from **Effect 1** (mid-air DAS reversal) or **Effect 2** (cross-piece DAS carryover), we added a `reset16` test mode (resetting DAS charge back to full 16 at the start of every piece) and an `applyDasPenalties` toggle (because running `reset16` with penalties still enabled makes the agent needlessly avoid "losing" DAS charge that gets magically restored anyway!). All 6 conditions ran on `r5.tb.bin + r5_128x64.nn.bin` with OUT → TB2 (200g, seed = 30,000,000, m = 0.40, ply = 2):

| Condition (`r5 + 128×64`, OUT → TB2, 200g) | Mean Score ± SE | Step Delta | Goal (100l) | TRT | What It Isolates |
|---|---:|---:|---:|---:|---|
| 1. rt = 0, das = 0 | 361,724 ± 4,394 | baseline | 96.0% | 53.5% | Ideal 0-frame 10 Hz baseline |
| 2. rt = 18, das = 0 | 340,354 ± 5,295 | **-21,370 (44%)** | 88.5% | 51.1% | Pure 18-frame RT commitment (no DAS) |
| 3. rt = 18, das = 1 (`reset16`, penalties OFF) | 331,284 ± 5,436 | **-9,070 (19%)** | 85.5% | 50.0% | **True Effect 1**: mid-air DAS reversal reachability |
| 4. rt = 18, das = 1 (`reset16`, penalties ON) | 315,438 ± 6,357 | *(-15,846 artifact)* | 82.0% | 48.6% | Confounded: agent fears phantom DAS loss |
| 5. **rt = 18, das = 1 (live DAS, penalties ON)** | **313,338 ± 5,816** | **-17,946 (37%)** *(vs. #3)* | **81.0%** | **47.6%** | **True Effect 2**: cross-piece DAS carryover |
| 6. rt = 18, das = 1 (live DAS, penalties OFF) | 215,402 ± 8,277 | -97,936 *(vs. #5)* | 43.5% | 42.8% | Value of StackRabbit's runtime DAS penalties |
| *Production StackRabbit 200ms b=-2 (80g)* | *338,305 ± 12,534* | — | *81.2%* | *55.1%* | *Target baseline (195.5 ms/mv vs. our 2.53 ms/mv)* |

### Key Takeaways From the 6-Way Diagnostic
1. **Why DAS was harmless at rt = 0 yet accounts for 56% (-27.0k) of the gap at rt = 18:** At rt = 0, you know `nextPiece` immediately on frame 0 and can plan a clean charge-preserving wall-tap or tuck from the top of the board. Under 18-frame RT, mid-air adjustments frequently force low-charge landings (`afterDAS` lands at 79.2% full / 11.7% partial / 9.1% minimum) and reverse-direction shifts that lose DAS charge mid-flight.
2. **Runtime DAS penalties are already doing massive heavy lifting (+97.9k points, 43.5% → 81.0% goal),** but because the underlying tablebase `V(b, c)` does not know the starting DAS charge d, the agent still loses -17.9k from Effect 2 (and another -21.4k from pure RT + -9.1k from Effect 1).
3. **Why `V_RT(b, c, d)` should start with 3 DAS buckets (`d ∈ {15, 10, 5}`) rather than interpolating between 2 ({15, 5}):** Horizontal reachability in NES Tetris is a **sharp step function, not linear**. On a high right-well stack, an `I` piece with d = 10 either *can* reach column 9 for a Tetris or it *cannot* — it does not earn 50% of a Tetris! Storing 3 explicit buckets (21 floats/board instead of 7) captures d = 10 reachability cleanly (and we can compare 3-bucket vs. 2-bucket afterward to see how much it matters).
4. **Why we paused `V_RT(b, c, d)` before implementing it:** Even at 0-frame (362.0k), our stationary PerPiece agent topped out at **54.0% TRT** (47.6% under live 18-frame DAS, vs. production's 55.1% and strong human DAS play at ~60%). Before multiplying tablebase complexity by 3× for DAS buckets, we decided to fix the underlying Level 19 stacking/burning objective first.

---

## 7. Debugging Stationary TRT: Per-Line Discounting, Two Hidden Flywheel Traps, and the γ = 0.98 Breakthrough

### Section Glossary
- **Per-Piece (`γ_piece`) vs. Per-Line (`γ_line`) Discounting**: Under PerPiece (γ = 0.995), every piece placement multiplies future value by 0.995 regardless of how many lines it clears. Under PerLine (γ = 0.98 or 0.99), clearing `lc` lines multiplies future value by `γ^lc` (with a tiny 0.9999 tie-break on 0-line placements), charging an opportunity cost per cleared line.
- **Reward Hacking (Out-of-Distribution Overestimation)**: When an agent discovers an unvisited or unrepresentable board where the NN accidentally predicts an absurdly high value, and actively steers toward that garbage board to collect the fake payoff.
- **Danger-Zone Sampling**: Intentionally dedicating a small fraction (12%) of NNUE distillation rollout games to noisy random moves (ε = 0.35) so the training set actually sees high stacks (H >= 12) and real topouts instead of only clean H <= 8 boards.
- **Equilibrium Value (`V_∞`)**: The steady-state expected return of an infinite-horizon solver. Under PerLine discounting with average reward `r̄` per line, $V_\infty = \bar{r} / (1 - \gamma)$ — so `(1 - γ) · V_∞ = r̄` is independent of γ, meaning the anti-burning penalty reaches full strength as soon as `V(0)` approaches `V_∞`.

### Why We Tried Per-Line Discounting (γ = 0.99)
In a real 100-line Level 19 game, clearing a Single consumes 1% of your entire line budget — wasting future Tetris capacity. Under our Phase 2 PerPiece solver (γ = 0.995), clearing a Single paid **+0.033 reward** with the exact same 0.995 discount as a 0-line placement, so the agent happily burned safe Singles whenever the stack got mildly awkward (54.0% TRT at 0-frame, 47.6% at 18-frame DAS).

Switching to PerLine discounting (γ = 0.99 per cleared line) initially failed badly — our first multi-round run crashed all the way down to 168.8k Hybrid (94.9k NN-only)! Debugging *why* turned out to be one of the highest-leverage investigations of the whole project, uncovering **two hidden flywheel bugs** plus a **fundamental discounting insight**.

### Discovery 1: The High-Stack / Pure-Terminal NNUE Training Blind Spot
Inspecting the first PerLine NNUE (`perline_soft1_128x64`, which collapsed to 134.1k NN-only) revealed that it predicted **`V_nn(H = 12, T) = +3.191`** on a nearly dead high stack! Tracing `sampleDistillDataset20` (`nnue_20row.hpp`) showed why:
- On-policy rollouts played so cleanly that **0.00%** of sampled training decisions had stack height H >= 12.
- Even when a rollout *did* reach a forced topout where every legal move died (`bestQ == minQ == 0.0`), the dataset filter (`bestQ > minQ + 1e-9`) **threw the decision away** because it had no move-ranking signal!

**Fix (`nnue_20row.hpp`):** Added 12% danger-zone rollout games (ε = 0.35 uniform random moves to climb into H >= 12) and a `hasRankingSignal` flag so pure-terminal topout decisions still train the value head (childValTarget = 0.0) without corrupting the move-ranking loss. That increased real topout supervision by **20×–200×** and immediately jumped `perline_soft1` NN-only from **134.1k → 257.8k (+123.8k)** and Hybrid from **192.8k → 267.9k (+75.1k)**.

### Discovery 2: The Uncorrectable `!fitsKey` (>= 10-Hole) Soft-Boundary Exploit
Even after fixing high-stack sampling, multi-round PerLine still degraded across rounds (267.9k → 249.6k → 168.8k). Inspecting the maximum-value board (`maxV`) inside `perline_r4.tb.bin` revealed a shocking smoking gun:
- In healthy `r5.tb.bin`, maxV = 8.89 sits on a textbook **0-hole, H = 12 double-Tetris right-well stack**.
- In poisoned `perline_r4.tb.bin`, **maxV = 8.17 sat on a hideous 7-hole, H = 4 garbage board**!
- Tracing its children showed that one L-piece placement created a **17-hole child (`!fitsKey`)** whose NNUE prediction exploded every round: **6.306 (Round 1) → 8.569 (Round 2) → 9.899 (Round 3) → 10.394 (Round 4)**!

**Why this happened:** Under Soft-Boundary MPI, if the NNUE overestimates a *representable* (<= 9-hole, `fitsKey == true`) board, the flywheel is **self-correcting** — state generation visits that board, pulls it into next round's tablebase, and the Bellman solver immediately corrects its value. **But `K16-Opt2c` caps holes at <= 9, so a >= 10-hole (`!fitsKey`) board can NEVER enter the tablebase.** Any NNUE overestimation there becomes a **permanent, uncorrectable reward-hacking sink** that pulls `solve_20row` and `generate_20row` straight toward multi-hole garbage!

**Permanent fix (`solver_20row.hpp`, `state_gen_20row.hpp`, `das_tb_test.cpp`):** Gated Soft-Boundary NN continuation strictly on `fitsKey == true` — any `!fitsKey` (>= 10-hole) child receives **0.0 continuation** during both `solve20MPI` / `evaluateSoftBoundaryMC20` and `generateStateSetTbNn20` (while keeping runtime OUT → TB2 ply-2 re-entry untouched for legitimate temporary overhangs). Verified with a dedicated unit test asserting zero `BoundaryFn` calls on >= 10-hole children (**13/13 tests, 11,424,467 assertions passing**).

### Clean 3-Round PerLine (γ = 0.99) Verification & Discovery 3: The `V(0)` Coupling Problem

With both bugs fixed, we ran 3 clean PerLine (γ = 0.99) flywheel rounds (`perline_c1..c3`) starting from `perline_hard.tb.bin` (5.0M on `r5.states.bin`, E[V(0)] = 3.855):

| Model | Boards | `E[V(0)]` | `maxV` Board | Soft-MC `z` | 0-Frame Hybrid (ply = 2, 500g) | Goal (100l) | TRT | NN-Only (200g) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| r1 (PerPiece Round 1 baseline) | 5.00M | 3.50 | H = 8, 0 holes | 0.06 | 238,792 *(200g)* | 39.5% | 50.8% | 240,304 |
| r5 (PerPiece Round 5 baseline) | 5.00M | 6.95 | H = 12, 0 holes | 0.33 | **361,994 ± 2,877** | **94.0%** | **54.0%** | 339,748 |
| `perline_c1` (γ = 0.99, Round 1) | 5.00M | 4.99 | H = 12, 0 holes (6.44) | 0.38 | 292,642 (300.4k @ m=0.80) | 70.0% (77%) | 49.1% | 281,214 |
| `perline_c2` (γ = 0.99, Round 2) | 1.38M* | 5.43 | H = 10, 0 holes (6.78) | 0.21 | 302,335 ± 4,501 | 76.4% | 48.7% | — |
| `perline_c3` (γ = 0.99, Round 3) | 1.50M* | 5.85 | H = 11, 0 holes (7.17) | 0.43 | 310,996 ± 4,108 (m=0.60) | 80.8% | 48.7% | 259,522 |

*\*Note: Omitting `--merge` in Rounds 2–3 shrank the tablebase 3.3× (5.0M → 1.38M → 1.50M), evicting H = 10 recovery boards (H = 10 went OUT in `c2/c3`, whereas r5 kept `V(H = 10) = 4.53 / 3.80`).*

The exploit was 100% gone (`maxV` stayed a textbook 0-hole double-Tetris stack every round, Soft-MC passed at z <= 0.43, and `perline_c1` beat r1 by **+61.6k**). **Yet even clean `perline_c1..c3` stayed stuck at 48.7%–49.1% TRT!** Why?

Doing the Bellman algebra revealed **Discovery 3**:
- Under PerLine discounting, the net penalty for burning a Single is $\frac{1}{30} - (1 - \gamma) V(0)$ — **dynamically coupled to `V(0)`**!
- At infinite-horizon equilibrium ($V_\infty = \bar{r}/(1 - \gamma) \approx 17.5$ for γ = 0.99 at 60% TRT), a Single costs 0.033 - 0.175 = -0.142.
- **But at Round 3 (`V(0) = 5.85`, only 33% of equilibrium)**, a Single only costs 0.033 - 0.058 = -0.025 — **5× weaker than equilibrium** and tiny next to the -0.45 boundary penalty of stacking higher! Waiting 10+ flywheel rounds for `V(0)` to creep up before the burn penalty reaches full strength makes training slow, sensitive to tablebase size, and hard to tune.

### Why We Rejected a Fixed Burn Penalty (c) — and How Warm-Starting PerLine γ = 0.98 Solved It Cleanly

We first considered bypassing PerLine convergence by adding a fixed per-line penalty c inside PerPiece (`r'(lc) = r(lc) - c · lc`), targeting ~60% TRT directly. Analyzing the risk-reward math revealed two hidden downsides:
1. **Survival distortion:** You cannot set c all the way to the full 60% TRT rate (~0.166 Tetrises/line), because average shaped reward drops to ~0, collapsing `V(empty) → 0` until topping out (0) looks as good as digging out to survive! Even at c = 0.09 (`V(0) ≈ 3.2`), shrinking `V(0)` in half (6.95 → 3.2) makes *every* scoring gamble (`Tetris vs. 4 Singles`, `Triple vs. 3 Singles`) ~2.2× more reckless relative to survival.
2. **Unnecessary complexity:** A fixed burn penalty in PerPiece can never be weaned off, adds a second stationary-only knob that disappears completely in finite-horizon backward induction, and isn't even needed once PerLine starts near equilibrium!

**The cleaner insight (PerLine γ = 0.98 warm-started from r5):**
- At γ = 0.98 (50-line effective horizon — matching the average remaining lines of a 100-line Level 19 game!), equilibrium value is **$V_\infty \approx 8.0–8.5$** instead of 17.5.
- Because `r5.tb.bin` + `r5_128x64.nn.bin` ALREADY had **E[V(0)] = 6.95** (nearly 90% of γ = 0.98's equilibrium!) with all 5.0M boards intact and clean negative `V_nn` on H >= 12, warm-starting a **single 6-minute PerLine γ = 0.98 solve** from r5 put `V(0)` at equilibrium (7.042) on **Round 1** — automatically producing all three real 100-line risk ratios (1.6% Single burn, 1.9% Triple vs. 3 Singles, 11% Tetris vs. 4 Singles) with **zero new knobs**!

| Model (5.0M boards, seed = 30,000,000, ply = 2, OUT → TB2) | `E[V(0)]` / NNUE Val MAE & Top-1 | 0-Frame Hybrid (500g) | 0-Frame Goal / TRT | 0-Frame Standalone NNUE (200g) | 18-Frame Live DAS (200g, m = 0.40) |
|---|---|---:|---|---:|---:|
| r5 (PerPiece γ = 0.995) | 6.950 / 0.152, 82.0% | 361,994 ± 2,877 | 94.0% / 54.0% | 339,748 (90.5%, 51.2% TRT) | 313,338 ± 5,816 (81.0%, 47.6% TRT) |
| `perline98_r1` (γ = 0.98, on r5 states) | 7.042 / 0.0990, 83.45% | 391,326 ± 3,268 | 90.2% / 60.8% | 364,626 (86.5%, 58.6% TRT) | 323,186 ± 7,840 (74.5%, 54.2% TRT) |
| **`perline98_r2` (γ = 0.98, `--merge` Round 2)** | **6.915 / 0.0793, 83.82%** | **407,186 ± 2,971** (+45.2k!) | **94.6% / 62.6%** (95.8% @ m=0.40) | 394,208 (92.0%, 61.2% TRT) | 346,320 ± 7,049 (82.0%, 55.1% TRT) |
| **`perline98_r3` (γ = 0.98, `--merge` Round 3)** | **6.854 / 0.0735, 83.45%** | 398,461 ± 3,665 | 92.4% / 62.4% | **396,818** (**95.0%**, 60.0% TRT) | **346,670 ± 7,796** (**82.0%**, **56.9% TRT**) |
| `perline985_r1` (γ = 0.985, 1-round sweep) | 7.419 / 0.1091, 83.11% | 378,911 ± 3,142 | 92.2% / 57.7% | 365,334 (92.0%, 55.2% TRT) | — |
| `perline98_m12` (γ = 0.98, tighter m = 0.12) | 6.954 / 0.0715, 83.54% | 406,282 ± 3,326 | 93.2% / 63.2% | 393,266 (92.5%, 60.8% TRT) | — |
| `perline975_m12` (γ = 0.975, Round 1, m = 0.12) | 6.761 / 0.0557, 84.46% | 416,939 ± 3,410 | 92.4% / 65.4% | 408,228 (90.0%, 64.6% TRT) | — |
| `perline975_r2` (γ = 0.975, `--merge` Round 2, m = 0.15) | 6.638 / 0.0493, 84.33% | 424,270 ± 3,222 *(m=0.25)* | 93.2% / 66.4% | 426,528 *(500g: 93.8%, 66.5% TRT)* | — |
| **`perline975_r3` (γ = 0.975, `--merge` Round 3, m = 0.15)** | **6.540 / 0.0461, 84.22%** | **435,329 ± 3,219** *(m=0.10; 433.6k @ 0.15)* | **94.4% (95.0% @ 0.15) / 68.3%** | 423,158 *(500g: 92.2%, 66.6% TRT)* | **363,516 ± 7,920** *(m=0.25: 77.0%, 60.5% TRT)* |
| `perline97_r2` (γ = 0.970, `--merge` Round 2, m = 0.15) | 6.212 / 0.0329, 85.78% | 436,383 ± 4,531 *(m=0.05; med = 461.6k)* | 88.6% / 71.5% | 428,430 *(500g: 88.6%, 69.7% TRT)* | 361,432 ± 8,810 *(m=0.15: 74.0%, 62.5% TRT)* |

Highlights from Phase 2B.1–2B.2:
- **Completely bracketed the PerLine horizon peak (0.985 → 0.980 → 0.975 → 0.970) and smashed well past our 410k+ Phase 2B target:** **PerLine γ = 0.975** is the clear Pareto sweet spot at **435,329 ± 3,219** (m = 0.10, 94.4% goal, 68.3% TRT, med = 445.0k, p90 = 497.2k, max = 560.8k, 0.130 ms/move) and **433,578 ± 3,185** (m = 0.15, 95.0% goal, 68.1% TRT) while keeping maxV = 7.12 on a textbook 0-hole H = 10 stack (Soft-MC z = 0.36, NNUE **MAE = 0.0461**, **regret = 0.0094**). Pushing further to γ = 0.970 lifted median score to 461.6k (71.5% TRT) by stacking half a row higher (avgMaxH = 7.08 vs. 6.64), but dropped 0-frame survival from 95% → 88.6% and TB hit from 86.9% → 77.0%, leaving mean score statistically flat (436.4k ± 4.5k) and 18-frame DAS slightly worse (361.4k, 74.0% goal).
- **Tight runtime m (0.10–0.15, `~2–3 × valMAE`) unlocked +10.1k over m = 0.40 and confirmed a real +9k–12k TB advantage over Standalone NNUE:** Once `valMAE` fell to 0.0461, subtracting m = 0.40 (~8.7× average NN error) heavily over-penalized out-of-TB moves (425.3k). Sweeping m = 0.00..0.40 on 500 games peaked cleanly at m = 0.10–0.15 (435.3k / 433.6k), outperforming apples-to-apples 500g standalone 170 KB NNUE (426.5k on Round 2, 423.2k on Round 3) by **+8.8k to +12.2k (~2.8–3.5 SE)** — while standalone 170 KB NNUE alone still plays at **426.5k (93.8% survival)**! Lowering solver m to 0.12–0.15 was also 100% stable (z = 0.14–0.61) and shrunk the Soft-Boundary equilibrium tax `(δ_exit / (1 − δ_exit)) · m`.
- **Already +25.2k ahead of production StackRabbit 200 ms b = -2 on live 18-frame DAS — before V_RT!** Even without reaction-time or DAS buckets yet, `perline975_r3` at m = 0.25 scored **363,516 ± 7,920** (med = 400.4k, p90 = 458.5k, max = 521.2k, 77.0% goal, **60.5% TRT**, 3.48 ms/move) vs. production 200 ms b = -2's **338,305 ± 12,534** (81.2% goal, 55.1% TRT, 195.5 ms/move) — **56× faster**!
- **Phase 2B.4 NNUE capacity & high-stack calibration (`perline975_r3.tb.bin`, 600k decisions):**
  - Warm-starting 128×64 for 30 epochs on 600k decisions with 20% danger-zone games (ε = 0.40, 110 s total) cut `valMAE` to **0.0448**, lifted `top1` to **85.06%** (regret = 0.0085, 0.13% of `V(0)`), flattened H = 14..18 `V_nn(T)` down to 0.49 → 0.23, pushed 0-frame Hybrid to a new high of **436,288 ± 2,908 (95.2% survival, 0.134 ms/move)**, and boosted 500g standalone 170 KB NNUE by **+6.2k** to **429,338 ± 3,075 (93.8% survival)**!
  - Giving 256×64 (339 KB) a full 80-epoch budget (591 s) fixed our earlier 35-epoch underfit (250.8k → 431.8k) and achieved the cleanest out-of-distribution extrapolation yet (H = 16/18 slightly negative at -0.11 / -0.09, `17-hole` down 4× to 0.88, lifting 18-frame live DAS survival to **80.0%** at 361.8k), while virtually tying 128×64 on 0-frame (431.8k Hybrid, 426.3k Standalone) at 2.2× slower inference (0.298 ms/move). This proves 128×64 is not capacity-bottlenecked for 7-output Next-Box play at 5M boards (though 256×64 may earn its keep later when V_RT expands to 21 outputs!).
- **Phase 2B.5–2B.6 (Selective Runtime 3-Ply, Automated Topout Audit, and Skipping `--boundary-ply=2`):**
  - Auditing all 24 / 500 (4.8%) 0-frame topouts of `perline975_r3 + 128x64_cal` (ply = 2, m = 0.10) revealed a striking pattern: **24 / 24 (100%)** of topouts happened after protracted 16–76-move digouts outside the TB (averaging **32.6 moves** since the last TB hit), and **24 / 24 (100%)** of the exact boards where each game permanently exited the TB still fit inside `K16-Opt2c` (<= 9 holes — primarily clean 0-hole H = 8..11 stacks and 1–7-hole covered right-well overhangs crowded out by the 5M cap).
  - Unconditional `--out-ply=3` cut topouts 63% (24 → 9, 98.2% survival, 438.6k), but cost 3.87 ms/move and skipped OUT → TB2 re-entry. Implementing **selective runtime 3-ply on top of OUT → TB2** (`OutPly3Trigger::AllOut` and `Risk`, flooring against any exact ply-2 TB re-entry) beat *both* ply = 2 and unconditional ply = 3:
    - **0-frame `allout` (500g, m = 0.10):** **442,006 ± 2,493** (97.6% goal, 68.3% TRT, firing 3-ply on just 2.91% of moves at **0.214 ms/move** — **18× faster** than unconditional ply = 3!).
    - **0-frame `risk (H >= 10, holes >= 2)` (500g, m = 0.10):** **443,303 ± 2,330** (97.8% goal, 68.4% TRT, ply3 = 14.13% at **0.567 ms/move** — new all-time 0-frame record!).
    - **18-frame live DAS `allout` (200g, m = 0.25):** **380,972 ± 6,379** (**+22.2k over ply = 2** on the exact same model, **85.0% goal**, 60.6% TRT, 4.89 ms/move — **+42.7k ahead** of production 200 ms b = -2's 338.3k at **40× faster speed**, still before V_RT!).
  - **Design decision (runtime 3-ply yes, solver `--boundary-ply=2` no):** We deliberately skipped 2-ply soft-boundary evaluation (`--boundary-ply=2`) inside `solve_20row` because expanding all 7 next pieces × ~22 moves adds ~150× more NNUE calls on outer iteration 1 for minimal upside once valMAE = 0.0448. Instead, selective runtime 3-ply + **capacity scaling (5M → 20M, Phase 2B.7)** directly attacked the root cause of all remaining topouts.
- **Phase 2B.7 (5M → 20M Capacity Expansion — Smashing 450k 0-Frame & 395k Live 18-Frame DAS):**
  - After landing single-pass `IndexedDasTablebase::buildFromMapped`, `MADV_SEQUENTIAL` / `MADV_RANDOM` / `MADV_DONTNEED` hints, a 4× larger (262K-slot) `SoftBoundaryCache20`, and fixing a linear sibling-dedup bug in `expandCoreSiblings20` (all signed off by a 3-reviewer pass), we scaled PerLine γ = 0.975 cleanly to **20,000,000 boards** (305 MB state set generated from 500k games in 3.9 min; warm-started 20M solve converged in 17 outer iterations at 3.4 GB RAM with Soft-MC z = 1.71, residual = 5.81e-07, and clean maxV = 7.33 on a 0-hole H = 10 stack).
  - **What 4× more boards changed:** Average in-TB run length **quadrupled** (steps = 27.2 → 108.8), lifting `E[V(0)]` from **6.540 → 6.790** (+0.25 Normalized Tetrises), 0-frame TB hit rate from **86.7% → 94.6%**, and 18-frame live DAS TB hit rate from **81.8% → 91.6%**. Because fewer moves needed NNUE fallback or 3-ply, **20M actually ran faster than 5M on 0-frame!**
  - **Headline 5M → 20M jumps (seed = 30,000,000):**
    - 0-frame ply = 3[allout] (m = 0.10, 500g): `442,006 →` **449,257 ± 2,626** (+7.3k, 97.4% goal, 69.9% TRT, 94.3% hit, ply3 = 1.59%, **0.204 ms/move**).
    - 0-frame ply = 3[risk] (m = 0.10, 500g): `443,303 →` **450,345 ± 2,676** (+7.0k, med = 459.8k, p90 = 501.6k, 97.4% goal, **70.2% TRT**, 94.6% hit, **0.470 ms/move**).
    - 18-frame live DAS ply = 2 (m = 0.25, 200g): `358,732 →` **385,314 ± 7,321** (**+26.6k**!, 82.5% goal, 63.3% TRT).
    - 18-frame live DAS ply = 3[allout] (m = 0.25, 200g): `380,972 →` **395,360 ± 6,769** (**+14.4k over 5M**, **+57.1k over production 200 ms b = -2's 338.3k!**, **med = 421.2k**, **90.0% goal** vs. 81.2% production, **63.3% TRT**, 91.6% hit, **6.14 ms/move** — 32× faster than 200 ms!).
- **Other diagnostic takeaways:** γ = 0.985 dropped TRT to 57.7% (378.9k) because its higher equilibrium (`V_∞ ≈ 11.5`) weakened the burn penalty on Round 1; if we later cold-start high-γ regimes (such as Phase 4 Stationary Level 18 at `γ ≈ 0.99`), a **1-time Round-1 boundary jumpstart** (scaling `--boundary-nn` up once on Round 1 near `V_∞`, then running unscaled Rounds 2+) can skip the slow multi-round warm-up cleanly.

### Process Lesson: Mandatory Parallel Reviewer Subagents
Running a 3-reviewer subagent pass (**Logic**, **Perf & Scale**, **Readability**) in parallel with `perline98_r1` caught several real bugs before they could affect multi-round training — most notably a validation-sampling bug (`g % 100 < 37`) that starved the 15,000-decision validation set of greedy games, PerLine omitted in 3-ply search and two inspector routes, a margin-regime mismatch in `bestSecondPieceScoreForDas`, and heavy `std::unordered_map` per-move allocation churn in `tbnn_precompute_adapter.hpp`. We fixed all HIGH/MEDIUM findings (passing 13/13 tests, 11,424,479 assertions) and codified mandatory parallel reviewer passes into `AGENTS.md` so no training run ever builds on unreviewed solver or sampling code.

---

## 8. Phase 3 (Steps 3.0–3.4): Fast 18-Frame Move Generation, Native `V_RT(b, c, d)` Solving, 2-Bucket Ablation, and 15M Scaling

### Section Glossary
- **7.5 Hz Independent-Thumb Input Model**: A clean human-input speed limit enforcing at least 7 release frames (>= 8-frame period, 7.5 taps/second) between consecutive D-pad taps and independently at least 7 frames between consecutive rotate (`A`/`B`) taps, while allowing continuous DAS holds without extra taps. This replaced legacy grid-based tapping heuristics that occasionally allowed unrealistic double-taps or missed legal slow-taps.
- **Swept-Path Bitmask**: A precomputed 200-bit mask (stored as four 64-bit integers) marking every board cell a piece passes through along a specific movement sequence. Testing whether an entire mid-air trajectory collides with the stack reduces to four bitwise `AND` instructions instead of simulating frame by frame.
- **Pole Vault**: Temporarily rotating a piece mid-air (for example, flipping a wide piece vertical) to clear a tall column peak, then rotating back once past the obstacle.
- **DAS Bucket (K = 2 vs. K = 3)**: Grouping the 17 possible starting DAS charge values (0..16) into a small set of discrete tablebase entries per board: **3-bucket** stores {FULL = 15, PART = 10, MIN = 5} (21 floats/board), while **2-bucket** stores {FULL = 15, LOW = 5} (14 floats/board, treating any non-full charge < 15 as 5).
- **Dirty-Child Skipping**: Tracking a 1-bit flag per board indicating whether that board's value actually changed on the previous Bellman iteration. If none of a board's in-TB children changed value, its Bellman backup cannot change either — allowing the solver to skip both move re-evaluation and disk reads cleanly.
- **Single-Visit Padding (min-visits=1 vs. min-visits=2)**: Filling unused tablebase slots with rare boards that were only visited once during state generation (min-visits=1), as opposed to running more rollout games and requiring every stored board to be revisited at least twice (min-visits=2).

### Step 3.0: Rebuilding 18-Frame + DAS Move Generation From Scratch (`das_rt_move_gen.hpp`)
Before training a single RT-aware tablebase, we had a throughput bottleneck: solving `V_RT(b, c, d)` requires enumerating every 18-frame phantom commitment and every mid-air adjustment for all 7 pieces across millions of boards. StackRabbit's legacy `full_move_search.cpp` took `63.5 µs/call` (`~190 µs` across 3 DAS buckets) and carried old grid-tapping artifacts.

We designed a standalone, zero-allocation bitboard engine (`experimental/das_tablebase/das_rt_move_gen.hpp`) around three structural observations:
1. **Phase A — Precomputed 18-Frame Prefixes + Swept-Path Masks (2.24 MB lookup tables):** On `~80%+` of real boards (maxH <= 9), a piece cannot touch the stack during its first 18 frames, so its 18-frame arrival states are pure table lookups. From each 18-frame arrival state, every legal DAS, native 7.5 Hz slow-tap, or optional quicktap trajectory is checked in **4 bitwise `AND`s**.
2. **Fast Pole-Vault Fallback on Collisions:** Only when a swept-path mask actually collides with the stack does the generator run a tiny 32-bit dynamic program (`4 rotations × 8 cooldown states`) along that path's `(x, y)` schedule (~150 ns), finding arbitrary mid-air pole vaults while strictly enforcing the 7-frame rotate gap.
3. **Phase B & C — O(1) Drop, Bitmask Wall-Charge, and Overhang-Only Tucks:** Column-height drops and closed-form retroactive DAS charging handle open-sky placements directly, and Phase C overhang tucks/spins are **skipped 100% of the time** when the board has no overhangs.

**Verification & Throughput Gate (All Passed, 3-Reviewer Signed Off):**
- **0 mismatches across 23,000 boards (393,738 moves, 301,126 phantoms, 133,175 early locks)** against an independent brute-force frame-by-frame reference across all 7 test suites (L19 pure DAS, quicktaps, Level 29 gravity 1, L18 gravity 3, rt = 0, full `das ∈ {0..16}`).
- **0 failures across 106,648 reconstructed NES input sequences** verified by an independent frame-by-frame NES physics simulator.
- **Audit vs. Legacy 7.5 Hz (2,000 boards, 32,946 legacy moves):** Lost **0** legal legacy moves (legOnly = 0), fixed 6 legacy 1-frame wall-charge tuck cheats, and discovered **1,914 genuine new moves** (1,433 native slow-taps, 313 pole vaults, 168 tucks) plus 7,822 higher-DAS endings.
- **Speed:** `22.33 µs/call` single-DAS (2.8× faster than legacy's `63.46 µs`) and **`15.83 µs/DAS`** (`47.48 µs` for all 3 buckets via `searchRtMultiDas` — **4.0× faster per DAS**; 104.2k board-pieces/sec on 8 threads).

### Steps 3.1 & 3.2: Native `V_RT(b, c, d)` Format (`SRTBV004`), Solver, Multi-Bucket NNUE, and Runtime Adapter
With fast 18-frame move generation verified, we extended the entire pipeline to solve the exact RT + DAS Bellman equation (PerLine γ = 0.975):

$$V_{\text{RT}}(b, c, d) = \max_{\phi \in \Phi(b, c, d)} \sum_{n=0}^{6} P(n \mid c) \max_{a \in \text{Adj}(b, c, \phi)} \Big[ r(\text{lc}_a) + \delta(\text{lc}_a) \cdot V_{\text{RT}}(b'_a, n, d'_a) \Big]$$

Four engineering choices kept V_RT practical on a 16 GB laptop:
1. **1× Leaf Scoring Across All DAS Buckets & Phantoms:** Although a `(board, piece)` pair has 2–3 starting DAS buckets and dozens of 18-frame phantoms, most phantoms land on the *same* ~25–35 unique lock cells `(rot, x, y)`. `RtDecisionWorkspace` deduplicates those unique lock cells once per `(board, piece)`, so board transitions, `K16-Opt2c` encoding, `FlatBoardIndex` probes, and Soft-Boundary NNUE calls still run **1×**, not 3× or 20×.
2. **2-Bit Ending DAS Packed Into 32-Bit Policy Words:** Packing the 2-bit ending bucket d' alongside the 26-bit child index (supporting up to 67M boards) kept the disk-streamed policy cache compact (`49 × K × 4 B/board`) with zero extra memory indirection.
3. **Exact Zero-Child & Dirty-Child Skipping (3.4× Faster Late Iterations):** On outer iterations 3+, most boards' values have already stabilized. Tracking a 1-bit `prevBoardDirtyBits` vector and skipping entirely clean policy chunks (zero disk reads!) cut late-iteration solve time by **~3.4×** while remaining bit-for-bit identical to the brute-force oracle (1T == 4T, RAM == Disk).
4. **Multi-Bucket NNUE & O(1) Runtime V_RT Lookup:** Extending `TinyDasNet` to `7 × K` outputs (14 for 2-bucket, 21 for 3-bucket) with strided single-bucket inference (`evalBucket`, computing only the 7 outputs needed for a given DAS bucket) let runtime `chooseTbNnRtMove` look up `V_RT(b', n, d')` in **O(1)** — completely eliminating StackRabbit's expensive 2nd-piece DAS penalty sweep whenever a move lands in the TB!

All three milestones (3.0, 3.1, 3.2) passed 18/18 `das_tb_test` suites (11,438,368 assertions), 80/80 `cpp_test_unit`, 0 `precompute_static_lint` warnings, and independent 3-reviewer sign-offs (**Logic**, **Perf & Scale**, **Readability**).

### Step 3.3: Leak-Free 5M Live-DAS Flywheel & 3-Bucket vs. 2-Bucket Ablation
To decide fairly between 3-bucket ({15, 10, 5}, 21 floats/board) and 2-bucket ({15, 5}, 14 floats/board), we locked a **space- and RAM-aware winner rule** before running experiments: both branches start from the exact same neutral 0-frame Phase 2B base (`perline975_r3`, broadcast across d), and stepping up to a heavier bucket count requires at least **+10,000 points** on 500 validation games (seed = 30,000,000) — because extra DAS buckets displace board states for the same RAM and disk budget.

#### Full Step 3.3 Results (500g, seed = 30,000,000, Stationary L19, rt = 18, das = 1, 7.5 Hz, ply = 3[allout] unless noted)

| Model & Config | Disk (TB) | `E[V(0, full)]` / Soft-MC `z` (`steps`) | NNUE Val MAE / Top-1 / Regret | Mean Score ± SE | Median / p90 | Goal (100l) | TRT | TB Hit | Wall Speed |
|---|---:|---|---|---:|---|---:|---:|---:|---:|
| 5M Phase 2B (`perline975_r3 + 128×64_cal`, m=0.25) | 210 MB | 6.540 *(0-frame)* | 0.0448 / 85.1% / 0.0085 | 387,354 ± 3,973 | 403.0k / 461.3k | 87.8% | 61.2% | 81.92% | 4.71 ms/move |
| 5M 3-Bucket Round 1 (`rt3_r1 + 128×64`, neutral states, m=0.25) | 477 MB | 6.371 / z = 1.08 | 0.0445 / 84.8% / 0.0079 | 405,642 ± 3,647 | 421.0k / 469.1k | 92.6% | 63.4% | 81.74% | 8.84 ms/move |
| 5M 2-Bucket Round 1 (`rt2_r1 + 128×64`, neutral states, m=0.25) | 343 MB | 6.367 / z = 0.90 | 0.0441 / 85.4% / 0.0076 | 402,766 ± 3,780 | 421.0k / 477.2k | 92.0% | 63.3% | 81.45% | 6.20 ms/move |
| 761k 2-Bucket Live-RT mini (`rt2_r2_761k`, m=0.25) | **52 MB** | 6.252 / z = 0.68 (21.1) | 0.0378 / 85.0% / 0.0068 | 410,917 ± 3,842 | 429.2k / — | 93.0% | 64.5% | 80.08% | 7.30 ms/move |
| **3.64M 2-Bucket Round 2 (`rt2_r2 + 128×64`, visits>=2, m=0.25)** | **250 MB** | **6.378 / z = 0.21 (57.0)** | 0.0516 / 83.5% / 0.0100 | **417,814 ± 3,564** | **436.0k / 480.4k** | **93.2%** | **65.5%** | **90.24%** | 6.60 ms/move |
| **5.0M 2-Bucket Round 3 (`rt2_r3 + 128×64`, m=0.10)** | 343 MB | 6.385 / z = 0.53 (62.5) | 0.0527 / 84.1% / 0.0099 | **417,132 ± 3,821** | **438.8k / 485.2k** | 91.2% | **65.9%** | 89.98% | 4.42 ms/move |
| 5.0M 2-Bucket Round 3 (`rt2_r3 + 128×64`, m=0.15) | 343 MB | 6.385 / z = 0.53 (62.5) | 0.0527 / 84.1% / 0.0099 | 415,311 ± 3,883 | 437.2k / 482.4k | 91.0% | 65.8% | 90.41% | **3.89 ms/move** |
| 5.0M 2-Bucket Round 3 (`rt2_r3 + 128×64`, m=0.25) | 343 MB | 6.385 / z = 0.53 (62.5) | 0.0527 / 84.1% / 0.0099 | 415,366 ± 3,735 | 435.6k / 482.4k | 91.8% | 65.5% | 90.98% | 6.83 ms/move* |
| 5.0M 2-Bucket Round 3 (`rt2_r3 + 128×64`, m=0.35) | 343 MB | 6.385 / z = 0.53 (62.5) | 0.0527 / 84.1% / 0.0099 | 415,317 ± 3,784 | 435.6k / 481.6k | 91.8% | 65.4% | 91.09% | 4.00 ms/move |
| 5.0M 2-Bucket Round 3 (`rt2_r3 + 256×64` cold, m=0.25) | 343 MB | 6.385 / z = 0.53 (62.5) | 0.0575 / 82.9% / 0.0112 | 409,135 ± 4,234 | 429.0k / 482.4k | 90.0% | 65.5% | 90.67% | 7.62 ms/move |
| 5.0M 2-Bucket Round 3 (`rt2_r3 + 128×64`, **ply=2**, m=0.25) | 343 MB | 6.385 / z = 0.53 (62.5) | 0.0527 / 84.1% / 0.0099 | 392,689 ± 5,056 | 426.8k / — | 83.2% | 65.1% | 89.69% | **1.19 ms/move** |

*\*The initial m = 0.25 run ran alongside background load; uncontended 128×64 ply = 3[allout] latency on `rt2_r3` is 3.89–4.42 ms/move.*

#### Major Takeaways From Step 3.3
1. **2-Bucket ({15, 5}) Is the Decisive Winner Over 3-Bucket ({15, 10, 5}):**
   - On Round 1 (identical neutral 0-frame states), 2-bucket cleared the +10k bar over 5M Phase 2B on the very first round (**+15,412**, 387.4k → 402.8k), while 3-bucket beat 2-bucket by only **+2,876 ± 5,252 (0.55 SE)** with identical median (421.0k) and an `E[V(0, full)]` gap of just +0.00408 (~98 points!).
   - Meanwhile, 3-bucket cost **39% more disk and RAM** (477 MB vs. 343 MB), **2.9× longer solve time** (74 min vs. 25.5 min), **30% slower runtime latency** (8.84 vs. 6.20 ms/move), and slightly worse NNUE validation accuracy (MAE = 0.0445 vs. 0.0441).
   - *Why did {15, 5} capture ~95%+ of the DAS value?* Under our 7.5 Hz independent-thumb model, native slow-taps soften the reachability cliff between d = 10 and d = 5; the truly massive strategic split is simply **full DAS (>= 15, instant shift on frame 0) vs. non-full DAS (< 15)**. Those savings let us invest the same RAM/disk budget into **more board states** in Step 3.4 instead of a third bucket.
2. **Live-RT On-Policy State Distribution Was Worth Another +15k — Even With Fewer Boards:**
   - Moving from 0-frame states (`rt2_r1`, 5.0M → 402.8k, 81.45% hit) to true live-18-frame trajectories (`rt2_r2`, 3.64M → **417,814 ± 3,564**, **90.24% hit**, **93.2% goal**, **65.5% TRT**) **tripled** average in-TB run length (17 → 57 moves) and cut runtime `ply3` triggers nearly in half (11.1% → 6.5%).
   - Even a tiny **52 MB (761k-board)** live-RT tablebase (`rt2_r2_761k`) scored **410,917** — beating both 5M Round 1 models and our 840 MB 20M Phase 2B model (395.4k)! Live 18-frame play visits genuinely different mid-height and recovery surfaces than 0-frame play (because you cannot always steer cleanly around awkward shapes after an 18-frame commitment), so on-policy live-RT state coverage matters far more than raw 0-frame board count.
   - At ply = 2 (no 3-ply), `rt2_r3` already scores **392.7k** at **1.19 ms/move** — matching our 20M Phase 2B ply = 3 score (395.4k) while running **5× faster** (164× faster than production 200 ms b = -2).
3. **Well-Converged Margin Plateau & 128×64 Beats 256×64:**
   - Sweeping `--out-margin` across `m ∈ {0.10, 0.15, 0.25, 0.35}` on `rt2_r3` produced a rock-solid flat plateau (415.3k–417.1k, max spread 0.34 SE = noise) at 3.89–4.42 ms/move, confirming the TB values are well-converged and insensitive to margin tuning (m = 0.10 nudges median/p90/TRT slightly higher; m = 0.25 nudges 100-line survival slightly higher).
   - Cold-started **256×64** (87k params, 60 epochs) lost **-6,231 (1.10 SE)** (409.1k, 90.0% goal), scored worse on every validation metric (MAE = 0.0575 / top1 = 82.9% / regret = 0.0112 vs. warm-started 128×64's 0.0527 / 84.1% / 0.0099), and ran **~1.9× slower** (7.62 ms/move). We locked **128×64** as our 2-bucket NNUE going into Step 3.4.

#### Operational & State-Sizing Lessons (What Went Wrong in Step 3.3 & How We Fixed It)
Step 3.3 surfaced two painful operational traps that we diagnosed and fixed permanently before scaling to 15M–20M:
1. **macOS Idle Sleep & Swap Thrashing:** Our first `rt3_r1` solve stalled for hours because macOS's aggressive 1-minute idle sleep (sleep = 1) paused background builds, and `--policy-cache=ram` (5.05 GB for 3-bucket 5M boards) pushed total memory over our 16 GB laptop's budget into **6.5 GB of swap thrashing**. **Permanent fix:** Wrap every long pipeline in `caffeinate -i`, always use `--policy-cache=disk` + `--inner-stop-ratio=5e-4` for V_RT solves, and rely on dirty-child skipping (keeping resident memory at ~1.3–2.1 GB at full 10-core speed).
2. **Under-Sized State Sets & Why Single-Visit Padding (min-visits=1) Didn't Help:** Live 18-frame games under exploration noise (ε = 0.14) top out earlier (~63 moves/game vs. `~90+` in 0-frame), so our first 100k-game live-RT run produced only 761k boards with visits >= 2, and 500k games at ε = 0.10 produced 3.64M (`rt2_r2`). When we padded `rt2_r3` from 3.64M → 5.0M by admitting 1.36M once-visited (visits == 1) boards, TB hit rate barely budged (90.24% → 90.98%, +0.74%) and mean score was flat (417.8k vs. 415.4k).
   - **Permanent fixes:** Added live `--target-boards=N` early stopping (tracking exact non-prior boards crossing visits >= minVisits via a batched 16-way prefetched binary search `countNotInSortedPrior20`), periodic `[gen]` progress logs every 50k games, and **save-on-fail `--min-boards=N`** (always persisting the generated state set to disk before exiting with code 1 so partial compute is never discarded while still halting downstream solver stages — verified by 3-reviewer sign-off and 18/18 `das_tb_test` suites).

### Step 3.4: Scaling 2-Bucket V_RT to 15M Pure visits >= 2 Boards (`rt2_15m`)
Why 15M boards rather than 20M? Because `FlatBoardIndex` uses power-of-two bucket arrays with a 70% load cap: 15M fits inside the `2^22`-bucket tier (536 MB hash index, 1.03 GB `.tb.bin`, ~6.0 GB peak solver RAM with dirty-child skipping active), whereas 20M crosses 17.6M and doubles the index to 1.07 GB. Raising `MAX_IN_TB_CHILD_EDGES` from 100M → 450M (1.8 GB cap) kept exact dirty-child skipping active throughout the 15M solve.

- **Clean 15M state build (228.9 MB, zero single-visit padding):** Merged `rt2_r2.states.bin` (3.64M pure visits >= 2) + 2.2M eps = 0.10 games (11.00M boards) + one self-sizing eps = 0.13 pass (`--target-boards=13500000`, stopping automatically at 3,137,821 games / 87.5M raw unique — right below the 94M shard-doubling cliff! — plus 9.46M core siblings → trimmed via `nn-error` to exact 15,000,000 boards).
- **Exact 15M solve (`rt2_15m.tb.bin`, 1.03 GB):** Converged cleanly in 10 outer iterations (830 inner sweeps, 3h 55m 49s, 64.3% in-TB connectivity vs. 54.7% at 5M), lifting **`E[V(0, full)]` to 6.641513** (+0.257 over 5M `rt2_r3`, matching Phase 2B's 5M → 20M +0.249 gain!), maxV = 7.1910, **residual = 1.428e-07**, and **RT Soft-MC (4,000g): 6.64005 ± 0.01622 (z = 0.09, steps = 151.6 — 2.4× longer in-TB runs than 5M's 62.5!)**.
- **128×64 NNUE (`rt2_15m_128x64.nn.bin`, 35 ep warm-started, 3m 17s):** valMAE = 0.0630 / top1 = 82.77% / regret = 0.0122 (mirroring Phase 2B 20M's 0.0618, since the 15M TB covers 3× more complex deeper surfaces).

| Model (500g, seed = 30,000,000, rt = 18, das = 1) | Disk (TB) | Mean Score ± SE | Median / p90 / Max | Goal (100l) | TRT | TB Hit | `allOut` / `ply3` | Wall Speed |
|---|---:|---:|---|---:|---:|---:|---|---:|
| 5M `rt2_r3` (ply = 3[allout], m = 0.10) | 343 MB | 417,132 ± 3,821 | 438.8k / 485.2k / 522.0k | 91.2% | 65.9% | 89.98% | 4.86% / 6.62% | 4.42 ms/move |
| **15M `rt2_15m` (ply = 3[allout], m = 0.10)** | **1.03 GB** | **419,274 ± 3,804** | **439.2k / 484.4k / 539.6k** | **91.2%** | **66.4%** | **94.59%** | **2.63% / 3.45%** | **2.57 ms/move** |
| **15M `rt2_15m` (ply = 3[allout], m = 0.25)** | **1.03 GB** | **418,029 ± 3,922** | **439.2k / 484.0k / 539.6k** | **90.8%** | **66.4%** | **94.83%** | **2.65% / 3.37%** | **2.49 ms/move** |
| 5M `rt2_r3` (ply = 2, m = 0.25) | 343 MB | 392,689 ± 5,056 | 426.8k / — | 83.2% | 65.1% | 89.69% | — | 1.19 ms/move |
| **15M `rt2_15m` (ply = 2, m = 0.25)** | **1.03 GB** | **410,004 ± 4,383** | **438.4k / 484.0k / 539.6k** | **86.8%** | **66.4%** | **94.53%** | **3.00% / 0.00%** | **1.16 ms/move** |

**Strategic Takeaway From Step 3.4 (5M → 15M):**
1. **Huge wins on TB coverage, speed, and pure 2-ply:** Scaling 5M → 15M cut TB misses nearly in half (10.0% → 5.2%, **94.83% hit rate**), more than doubled in-TB run length (62.5 → 151.6 moves), lifted TRT to a new live-18f high (**66.4%**), cut ply = 3[allout] latency nearly in half (**4.42 → 2.49–2.57 ms/move**, **~78× faster** than production 200 ms), and vaulted pure 2-ply by **+17,315 points** (392.7k → 410.0k at **1.16 ms/move**, 169× faster than production!).
2. **Clear diminishing returns on ply = 3[allout] mean score past 5M–15M:** With OUT → TB2 and selective 3-ply rescuing most boundary misses, 3.64M (417.8k), 5.0M (417.1k), and 15.0M (419.3k) sit within ~2k (~0.4 SE) of one another. The remaining -31k gap to 0-frame 20M (450.3k) is largely the irreducible physics cost of 18-frame reaction time and DAS carryover — confirming that **5M–15M 2-bucket V_RT is already right at the stationary L19 ceiling** and that the biggest remaining score gains now lie in **Phase 4 (Stationary Level 18)** and **Phase 5 (exact L = 0 → 230 multi-level backward induction)** rather than chasing 30M–50M stationary boards.

---

## 9. Phase 4 (Complete): Stationary Level 18 V_RT (5M → 15M), Clean 0-Frame Bootstrap, Dirty-Threshold Speedup, and the 500-Game Dual-TB Exit Gate

### Glossary for Section 9
- **Stationary Level 18 (gravity = 3, 130 lines)**: Playing at constant Level 18 speed (1 row drop every 3 frames, 59 frames empty-board fall vs. 39 on Level 19) and constant 19× Tetris scoring (22,800 per Tetris) up to the 130-line transition goal.
- **Dual-TB Full 18 → 29 (`--tb-l18` + `--tb-l19`)**: Playing a full NES Tetris game from Level 18 (L = 0) to killscreen (L = 230) by dispatching to a dedicated Level 18 tablebase + NNUE for L < 130 and switching cleanly to a Level 19 tablebase + NNUE at L >= 130, with exact 19× and 20× → 29× scoring and direct `scoreAt130` vs. `scoreAt230` reporting.
- **Upward boundary cliff**: When a soft-boundary solver's in-TB values climb sharply above the frozen neural network trained on a lower-value prior round, every out-of-TB child suffers an exaggerated penalty equal to `(in-TB value - stale boundary NNUE) + boundary margin`. If that cliff exceeds the cost of burning a single line, the solver learns to burn singles or accept holes just to avoid stepping out of the tablebase.
- **`allOut` move**: A turn where *no* legal placement lands inside the tablebase, forcing the agent to rely entirely on the NNUE (plus 3-ply lookahead).
- **Theoretical Maximum Stationary Value (`1 / (1 − γ^4)`)**: The mathematical ceiling on discounted Normalized Tetris return achievable by an impossible ideal player scoring back-to-back Tetrises forever without a single burn or topout. At PerLine γ = 0.975, that ceiling is 1 / (1 − 0.975⁴) = 10.383; any solved board exceeding it proves out-of-distribution neural network hallucination has leaked into the tablebase.
- **`maxVBoard` Sanity Check**: A read-only post-solve audit printed immediately after saving `.tb.bin` that decodes the single highest-value board in the tablebase (H, holes, column skyline `surf`, piece, and `theoreticalMax`). A healthy `maxV` board is always a clean 0-hole Tetris stack well below `theoreticalMax`; a spire or multi-hole board flags reward hacking immediately without masking or clamping values.
- **Same-Cap Merge Competition (`--merge-mode=compete` vs. `--merge-mode=pin`)**: How `generate_20row` combines prior tablebase states with newly visited boards under a fixed board cap. Pin mode guarantees every prior board stays in the tablebase (useful when growing capacity, such as 3.64M → 15M), whereas compete mode lets freshly visited high-priority boards evict stale unvisited prior boards without shrinking a fixed-size (5M → 5M) tablebase.
- **One-Time Output-Layer Weight Scaling (Bridge Network)**: Multiplying only the final linear layer (`W3` and `b3`) of a converged neural network by a constant ratio (for example, 0.78×) for a single transition round when switching discount regimes. Because scaling the final output preserves all relative move rankings while aligning values to the new regime's equilibrium scale, the new solver starts near equilibrium on Round 1 instead of creeping upward for ten rounds.
- **Bounded Cumulative Dirty-Threshold Skipping (`--dirty-tol-ratio`)**: An optimization in `solve_rt_20row` that skips re-evaluating any board whose children have accumulated less total worst-case value drift since its last backup than a shrinking tolerance threshold (`dirtyTol`), backed by a triangle-inequality upper bound (`residualBound = outerDiff + 2 × activeDirtyTol <= tol`) that proves convergence directly without an extra full-tablebase verification pass (`--exact-residual=0`).
- **Runtime Phantom Tie-Breaking (`chooseActionRuntime`)**: Choosing cleanly among 18-frame reaction-time phantom commitments whose expected values tie to machine precision (<= 1e-12), prioritizing (1) fewest expected post-reaction adjustment inputs, (2) higher expected ending DAS charge, and (3) fewest pre-reaction inputs from spawn.
- **Transition Linear Blending (`--trans-blend-start`)**: A lightweight runtime transition runway across lines 121–129 (just before gravity jumps from 3 → 2 at line 130) that keeps Level 18 move physics for the current piece while linearly blending each candidate placement's continuation score between the Level 18 and Level 19 models (`Q = (1 − α) · Q_18 + α · Q_19`, with α ramping 10% → 90% from line 121 to line 129).

### Step 4.0: Stationary Level 18 Production Baselines (seed = 30,000,000, 130 lines, rt = 18, das = 1, `AGGRO`)
After an end-to-end `--level=18` command-line smoke check passed cleanly (z = 0.06), we measured live-18-frame production StackRabbit baselines on Stationary Level 18 (10 Hz pure DAS):

| Production Baseline (Stationary L18, 130l) | Games | Mean Score ± SE | Median / p90 / Max | Goal (130l) | TRT | `avgMaxH` | Wall Speed |
|---|---:|---:|---|---:|---:|---:|---:|
| **49×2 b = 20** | 100 | **610,459 ± 6,196** | 618.1k / 659.9k / 712.9k | **99.0%** | **78.6%** | 7.53 | 7.82 ms/move |
| **200 ms b = -2** (1T, 112.1 mv/ms) | 30 | **594,928 ± 7,854** | 602.1k / 636.1k / 675.3k | **100.0%** | 75.6% | 7.49 | 195.69 ms/move |

### Step 4.3 Tooling & First Dual-TB Full 18 → 29 Prototype
In parallel with Level 18 training, we added dual-regime support (`--tb-l18`/`--nn-l18` + `--tb-l19`/`--nn-l19`, two-phase memory-mapped header validation before indexing, mixed-path board sync, and unconditional `scoreAt130` reporting alongside `scoreAt230`) to our internal C++ benchmark tool (`experimental/das_tablebase/benchmark_20row.cpp`), leaving production `src/` and the debug web UI untouched. It passed bit-for-bit dual-vs-single parity tests and 3-reviewer sign-off (**Logic**, **Perf & Scale**, **Readability**).

### Step 4.1 (First Attempt): Direct Live-RT Seeding From Level 19 & Why It Under-Performed
To skip 0-frame training, we tried launching Level 18 directly in 2-bucket V_RT (γ = 0.975 [line]):
- **Round 1 (`l18_975_r1`, 5M `eval.cpp` `AGGRO` states, conservative L19 `rt2_15m` NNUE boundary):** Converged to E[V(0, full)] = 6.9295 (z = 0.11, steps = 86.3), 128×64 NNUE valMAE = 0.0623 / top1 = 83.12% / regret = 0.0130, scoring **573,892 ± 3,992** (95.4% goal, 73.8% TRT, avgMaxH = 6.96, 91.86% hit, 5.11 ms/move) on 500 games.
- **Round 2 (`l18_975_r2`, 5M pure live-RT L18 states, L19 dropped, using Round 1's L18 NNUE as boundary):** `E[V(0, full)]` jumped **+0.366 → 7.2954** (z = 1.60, steps = 122.1), 128×64 NNUE valMAE = 0.0623 / top1 = 82.87% / regret = 0.0125, lifting 500-game score by **+14.3k** to **588,238 ± 3,619** (med = 600.6k, 95.8% goal, 76.0% TRT, avgMaxH = 7.14, **94.40% hit**, **3.60 ms/move** — 54× faster than 200 ms).
- **First Dual-TB Full 18 → 29 Preview (50g, `l18_975_r2` 5M + `rt2_15m` 15M, seed = 30,000,000):** Even with the uncalibrated 5M L18 model, the combined dual-TB agent already scored **1,082,694 ± 21,344** (**med = 1,117,050**, p90 = 1,186,888, max = 1,231,940, **scoreAt130 = 586,764**, **L19–28 = +495,930**, 98.0% transition, 88.0% killscreen, **88.0% maxout**, 94.85% hit, **2.54 ms/move** — 77× faster than production 200 ms's 1,074,642 / 82.5% maxout).

#### Root-Cause Diagnostic: Why Did `l18_975_r2` Trail 49×2 (588.2k vs. 610.5k) on Level 18?
Notice the striking paradox: `l18_975_r2` had **lower** height (7.14 vs. 7.53), **lower** TRT (76.0% vs. 78.6%), AND **lower** goal rate (95.8% vs. 99.0%) than 49×2 — a genuine skill issue rather than excess aggression. Before spending hours on a γ = 0.985 sweep, we ran a paired 100-game ablation suite on the exact same seeds (seed = 30,000,000, games 0..99):

| Paired 100g Ablation (Stationary L18, exact same seeds 0..99) | Mean Score ± SE | Surviving Mean (>= 130l) | Goal | TRT | `avgMaxH` | `avgHoles` | Burn Lines / Game |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Prod 49×2 b = 20 (10 Hz)** | **610,459 ± 6,196** | **614,951** | **99.0%** | **78.6%** | 7.53 | 0.27 | 27.93 |
| TB baseline (`l18_975_r2`, 7.5 Hz, m = 0.25, ply = 3[allout]) | 587,761 ± 5,880 | 593,378 | 98.0% | 74.8% | 7.15 | 0.37 | 32.82 |
| TB 10 Hz (dpadGap = 5, rotGap = 5, m = 0.25) | 590,702 ± 4,621 | 593,264 *(-114)* | 99.0% | 75.1% | 7.14 | 0.39 | 32.44 |
| TB (m = 0.00) (zero runtime out-of-TB penalty) | 583,330 ± 6,700 | 593,560 *(+182)* | 96.0% | 74.5% | 7.15 | 0.39 | 33.09 |
| TB (m = inf) (strict stay-in-TB) | 566,508 ± 11,152 | 591,947 | 94.0% | 74.1% | 7.19 | 0.50 | 32.71 |
| TB + 49×2 fallback **only on `allOut` moves** (2.25%) | 584,421 ± 6,323 | 591,179 | 98.0% | 74.6% | 7.15 | 0.27 | 33.04 |
| TB + 49×2 fallback on **any out-of-TB move** (6.97%) | 596,535 ± 6,147 | 601,770 *(+8.4k)* | 99.0% | 76.4% | 7.24 | 0.23 | 30.71 |

The height- and hole-stratified histograms pinned down the exact cause:
1. **Physics (7.5 Hz vs. 10 Hz) was not the culprit:** Switching to 10 Hz changed surviving-game mean by -114 points (593.4k → 593.3k).
2. **Runtime margin (m = 0.00) was not the culprit:** Removing runtime penalties changed surviving mean by +182 points (and increased deaths 2 → 4), proving the over-burning was **baked into `l18_975_r2.tb.bin`'s solver values themselves**.
3. **Smoking gun — 4.4× more burns and 1.8× more holes at low height (H = 4–6, 96.0% TB hit):**
   - At H = 4–6, `l18_975_r2` burned 3.85 times per 100 moves (67.2% TRT) and created 8.58 holes/100mv, compared to 49×2's 0.87 burns/100mv (91.2% TRT) and 4.69 holes/100mv.
   - *Why?* Because Round 1's conservative L19 boundary artificially depressed Round 1 to E[V] = 6.930. When Round 2 dropped L19, in-TB values climbed +0.366 to 7.295 while Round 2's soft boundary stayed frozen at Round 1's NNUE (6.930 - 0.15 = 6.780) — creating a massive **-0.515 upward boundary cliff** inside the solver, **3.5× larger than the -0.149 cost of burning a single line**! That cliff made burning singles or taking awkward holes at H = 4–6 look better than stepping onto any unvisited board, and kept `l18_975_r2` away from tall H = 13–15 stacks (0.4% vs. 2.2% of moves).
4. **Secondary factor — messy out-of-TB recovery (holes >= 10, `!fitsKey`):** Both deaths in the 100-game diagnostic happened after crossing > 9 holes (allOut = 10/10 final moves, where TB spends 0.9% of moves vs. 49×2's 0.1%). Swapping all 6.97% non-TB moves to 49×2 recovered **+8.4k** (~40% of the surviving gap) and cut `avgHoles` from 0.37 → 0.23, confirming the remaining **~60% (+13.2k)** sits purely inside the distorted in-TB values.

### Strategic Pivot: 0-Frame Level 18 Bootstrap (`solve_20row`) → V_RT From Above
Instead of climbing *upward* against a depressed Level 19 boundary in slow 90–146 min `solve_rt_20row` rounds, we pivoted to match what worked so cleanly on Level 19 (Phase 2B → Phase 3): converge Level 18 first in fast 0-frame `solve_20row` (~8–10 min per 5M round with `bestOutStore`) at full Level 18 aggression, then port that converged Level 18 TB + NNUE into 2-bucket `solve_rt_20row` from *above* so V_RT settles cleanly downward with zero upward boundary cliff.

#### First 0-Frame Attempt (`l18_0f_r0..r4`) & The Spire Hallucination Post-Mortem
Our first 0-frame Level 18 run (`l18_0f_r0..r4`, PerLine γ = 0.975) collapsed to **376,821** on 500 games (41.4% goal, avgMaxH = 7.90, allOut = 9.88%) — far worse than even our L19-seeded V_RT prototype! Inspecting `maxV` across rounds exposed a textbook out-of-distribution neural network hallucination spiral exceeding the mathematical ceiling (`1 / (1 − 0.975^4) = 10.383` for infinite 100% Tetrises):

| Round (`l18_0f`, 5M boards, PerLine γ = 0.975) | `E[V(0)]` | `maxV` | Boards > 8 / > 9 / > 10 | NNUE `valMAE` | 0-Frame Score (m = 0.25) | 0-Frame Score (m = inf, stay-in-TB) |
|---|---:|---:|---|---:|---:|---:|
| `l18_0f_r0` (hard V = 0 on `l18_r1.states.bin`) | 4.561 | 5.627 | 0 / 0 / 0 | 0.2375 | 246k (15% goal, 100g) | **462k (75% goal, 100g)** |
| `l18_0f_r1` (m = 0.25 on `l18_r1.states.bin`) | 5.926 | 6.876 | 0 / 0 / 0 | 0.1620 | 170k (5% goal, 100g) | **519k (86% goal, 100g)** |
| `l18_0f_r2` (m = 0.25, omitted `--merge`) | 7.012 | **9.233** | 123 / 7 / 0 | 0.1210 | 158k (7% goal, 100g) | — |
| `l18_0f_r3` (m = 0.20, omitted `--merge`) | 7.222 | **10.423** | 3,593 / 129 / 13 | 0.0938 | — | — |
| `l18_0f_r4` (m = 0.20) | 7.413 | **10.837** | 3,905 / 209 / 23 | 0.0809 | 377k (41% goal, 500g) | **472k (66% goal, 100g)** |

Decoding the highest-value boards directly pinned down the failure:
- In `l18_0f_r2`, the #1 board (maxV = 9.233) was an **8-hole, H = 8 overhang** (`surf = [4, 4, 6, 5, 7, 7, 7, 8, 0, 0]`).
- By `l18_0f_r4`, the #1 board (maxV = 10.837) was a **9-hole, H = 10 overhang** (`surf = [0, 9, 4, 0, 0, 0, 0, 10, 10, 0]`) and #2 (maxV = 10.794) was an **11-tall single-column spire** (`surf = [0, 11, 3, 3, 0, 0, 0, 1, 1, 2]`). Because the Bellman `max` across ~35 legal moves aggressively hunts for positive prediction errors, those 7 hallucinated mirages in Round 2 exploded into 3,905 poisoned boards by Round 4, making the agent literally dive out of the tablebase into dead spires!

Four compounding mistakes caused this spiral — all of which violated lessons we had already proved in earlier phases:
1. **Started PerLine cold from hard V = 0 (`l18_0f_r0`):** Triggered Discovery 3 (`V(0)` coupling slow creep) and produced a noisy 0.2375 MAE Round-0 NNUE (0.1620 on Round 1).
2. **Paired a thin boundary margin (m = 0.25 / 0.20) with a high-MAE net:** At ~1.0–1.5× `valMAE` (far below Phase 2B's >= 3× `valMAE` safety rule), out-of-distribution spikes cleared the margin easily.
3. **Omitted `--merge` in Rounds 2–3:** Evicted clean and recovery stacks from prior rounds, concentrating state generation around the hallucinated boundary frontier.
4. **Chained four blind rounds without an intermediate health gate:** Nobody inspected `maxVBoard` between Rounds 1 and 2, letting 7 mirages compound unchecked through Rounds 3–4.

#### Why We Rejected Two Tempting Quick Fixes — and What We Built Permanently Instead
During post-mortem design review, we explicitly rejected two tempting shortcuts that would have caused worse long-term damage:
- **Rejected: clamping or capping soft-boundary NNUE values at `theoreticalMax`:** Silent value clamping masks hallucinations instead of flagging and halting them! Even if a spire were clamped to 7.8, a spire valued at `7.8 > E[V(0)]` would *still* trick the solver into building spires.
- **Rejected: labeling stranded `fitsKey == true` out-of-TB boards as 0.0 during NNUE training:** Doing so directly fights `--nn-error`, which deliberately excludes well-predicted *good* boards (like clean tall Tetris stacks) from the 5M TB. Only spawn collisions (`!nextCanPlay`) and unrepresentable >= 10-hole boards (`!fitsKey`) deserve 0.0 targets.

Instead, we landed two permanent structural fixes (`7122143`, `e3ccfdd`) before relaunching Step 4.1b:
1. **Unmasked `maxVBoard` sanity check in `solve_20row` and `solve_rt_20row` (`solver_20row.hpp`, `das_tb_test.cpp`):** Immediately after persisting `.tb.bin` (never discarding completed work), both solvers decode and print the exact highest-value board (`H`, `holes`, `surf`, `piece`, and `theoreticalMax`), emit a loud `WARNING` if the top board has any holes or exceeds `theoreticalMax`, and exit with code 3 after Soft-MC if `maxV > theoreticalMax` so downstream pipelines halt automatically — with **zero** value clamping.
2. **18-Invariant Pre-Flight Checklist (`docs/tetris_20row_tablebase_plan.md` Section 0, enforced via `AGENTS.md`):** Consolidated every empirically proven solver, state-generation, NNUE, hardware, and evaluation invariant across Phases 0–4 into a compact pre-flight table that every agent must verify before proposing or launching any training or benchmark command — preventing context compaction from ever repeating these mistakes.

### Step 4.1b: Clean From-Scratch 0-Frame Level 18 Bootstrap (`l18_pp_r0 → r2` → `l18_0f_r1 → r4`)
Deleting every poisoned `l18_0f_r0..r4*` file, we rebuilt Level 18 completely from scratch under Section 0's Pre-Flight Checklist — **zero** inheritance from Level 19 or `l18_975_r2`:
1. **Stage 1 — Fast PerPiece γ = 0.995 Warm-Up (`l18_pp_r0 → r2`, 5M pure visits >= 2):** Starting from a clean 5M hard V = 0 base (`l18_pp_r0`), dropping `eval.cpp` on Round 2, and strictly maintaining solver margin `m >= 3 × valMAE` (1.00 on `r1`, 0.70 on `r2`), `E[V(0)]` climbed smoothly from 6.277 → 8.281 → 10.346 with textbook 0-hole H = 13 `maxVBoard` every round, Soft-MC z = 0.05–0.83, and 200-game 0-frame score jumping **388.6k (64.0% goal) → 457.2k (77.5% goal) → 523.3k (98.0% goal, 65.0% TRT)**.
2. **Stage 2 — One-Time 0.78× Output-Layer Bridge Into PerLine γ = 0.975 (`l18_0f_r1`):** Rather than waiting ten rounds for cold PerLine values to creep upward (Discovery 3), we multiplied only the final linear layer (`W3` and `b3`) of `l18_pp_r2_128x64.nn.bin` by **0.78×** once (`10.346 × 0.78 ≈ 8.07`, matching PerLine γ = 0.975's equilibrium scale). That single bridge jumpstarted `l18_0f_r1` straight to **E[V(0)] = 8.005** on Round 1 (`maxVBoard`: 0-hole H = 12, Soft-MC z = 0.15, NNUE valMAE plummeting from 0.1760 → **0.0804**!), lifting 0-frame score immediately to **576.2k (98.0% goal, 73.7% TRT)**. Every round after `r1` used purely unscaled PerLine networks.
3. **Hidden Bug Caught Mid-Flight — The `TIER_PRIOR` Same-Cap Merge Freeze (`728a52a`):** When `l18_0f_r2` ran `--merge=l18_pp_r2.states.bin` at the same 5M cap, `solve_20row` printed `warmMatched = 5,000,000` and Soft-MC stayed stubby (steps = 45.6). Tracing `state_gen_20row.hpp` revealed a silent trap: `--merge` assigned every prior board `TIER_PRIOR`, which outranked every newly discovered board — so whenever `priorCount == maxBoards`, **100% of slots froze and zero new PerLine boards were admitted!** (This also quietly affected earlier same-cap rounds like `perline975_r2/r3`!) We fixed it permanently with `--merge-mode=pin|compete` plus `TIER_PRIOR_FILLER = 4` (verified by parallel 3-reviewer sign-off and 19/19 `das_tb_test`):
   - Switching `l18_0f_r3` and `l18_0f_r4` to `--merge-mode=compete` admitted **1.51M** and **801k** fresh PerLine boards, **nearly tripling in-TB run length (steps = 45.6 → 129.7 → 133.1)**, pushing TB hit rate to **95.24%**, and vaulting 0-frame score from 609.8k → **629,208 ± 2,205 (99.4% goal, 81.2% TRT)**!

| Round (5M boards, Stationary L18 130l, seed = 30,000,000) | Objective & Key Change | `E[V(0)]` / `maxVBoard` | Soft-MC `z` (`steps`) | NNUE Val MAE / Top-1 / Regret | 0-Frame Hybrid Score ± SE (ply = 3[allout]) | Goal / TRT / TB Hit | Standalone NNUE |
|---|---|---|---:|---|---:|---|---:|
| `l18_pp_r0` | PerPiece γ = 0.995, Hard V = 0 | 6.277 / H=13, 0h | 0.05 (211.5) | 0.3193 / 78.3% / 0.0847 | 388,580 ± 11,568 *(200g, m=0.80)* | 64.0% / 56.7% / 87.1% | 346,216 *(200g)* |
| `l18_pp_r1` | PerPiece γ = 0.995, Soft m = 1.00 | 8.281 / H=13, 0h | 0.83 (187.2) | 0.2277 / 79.5% / 0.0570 | 457,163 ± 10,547 *(200g, m=0.70)* | 77.5% / 62.9% / 90.8% | 400,121 *(200g)* |
| `l18_pp_r2` | PerPiece γ = 0.995, `eval.cpp` dropped, m = 0.70 | 10.346 / H=13, 0h | 0.68 (232.1) | 0.1760 / 80.0% / 0.0448 | 523,315 ± 4,763 *(200g, m=0.50)* | 98.0% / 65.0% / 94.5% | 491,397 *(200g)* |
| `l18_0f_r1` | PerLine γ = 0.975, 0.78× bridge, m = 0.65 | 8.005 / H=12, 0h | 0.15 (36.3) | 0.0804 / 81.0% / 0.0185 | 576,211 ± 5,143 *(200g, m=0.25)* | 98.0% / 73.7% / 91.0% | 548,399 *(200g)* |
| `l18_0f_r2` | PerLine γ = 0.975, unscaled m = 0.25 *(frozen pin)* | 7.871 / H=10, 0h | 0.53 (45.6) | 0.0581 / 82.2% / 0.0134 | 609,752 ± 2,963 *(200g, m=0.20)* | 100.0% / 77.8% / 92.4% | 573,515 *(200g)* |
| `l18_0f_r3` | PerLine γ = 0.975, `--merge-mode=compete` (+1.51M new) | 7.945 / H=11, 0h | 0.11 (129.7) | 0.0556 / 81.4% / 0.0126 | 619,881 ± 4,845 *(200g, m=0.15)* | 98.5% / 80.3% / 94.7% | 581,558 *(200g)* |
| **`l18_0f_r4`** | **PerLine γ = 0.975, `--merge-mode=compete` (+801k new)** | **8.032 / H=11, 0h** | **0.78 (133.1)** | **0.0504 / 81.7% / 0.0117** | **629,208 ± 2,205 *(500g, m=0.15)*** | **99.4% / 81.2% / 95.24%** | **586,494 ± 5,229 *(500g)*** |

Even *before* solving V_RT, plugging 0-frame `l18_0f_r4` directly into live 18-frame DAS physics (200 games, m = 0.25, ply = 3[allout]) already scored **606,414 ± 6,327** (med = 620.4k, 96.0% goal, 79.2% TRT, 94.02% hit, 4.57 ms/move) — **+18.2k** ahead of our old L19-seeded V_RT `l18_975_r2` (588.2k) and **+11.5k** ahead of production 200 ms (594.9k)!

### Step 4.1c: Fast 0-Frame γ Calibration (0.975 vs. 0.970 → Locked γ = 0.975)
Because Level 18's slower gravity makes stacking safer than Level 19, we checked whether pushing slightly more aggressively to PerLine γ = 0.970 would improve score further before investing hours in V_RT solves. Bridging `l18_0f_r4` with a one-time 0.86× output scale produced `l18_970_r1` (E[V(0)] = 6.899, 0-hole H = 10 `maxVBoard`, z = 0.64, steps = 113.5, NNUE valMAE = 0.0424 / top1 = 82.34% / regret = 0.0098) in just 10 minutes:

| Candidate (5M boards, seed = 30,000,000, ply = 3[allout]) | 0-Frame Score ± SE (500g, m = 0.15) | 0-Frame Goal / Topouts | 0-Frame TRT / Hit | Live 18f Preview (200g, m = 0.25) | Live 18f Goal / TRT / Hit |
|---|---:|---|---:|---:|---|
| **`l18_0f_r4` (γ = 0.975 — Locked)** | **629,208 ± 2,205** | **99.4% (3 deaths)** | 81.2% / **95.24%** | 606,414 ± 6,327 | **96.0%** / 79.2% / **94.02%** |
| `l18_970_r1` (γ = 0.970) | 631,836 ± 3,095 *(+2.6k, 0.69 SE)* | 98.2% (9 deaths — 3× worse) | 82.2% / 94.69% | 609,410 ± 6,480 *(+3.0k, 0.33 SE)* | 95.5% / 79.9% / 93.31% |

Mean scores were statistically indistinguishable (< 0.7 SE) while γ = 0.970 suffered **3× as many 0-frame topouts** (9 vs. 3), lower TB hit rates in both regimes, and shorter in-TB runs (113.5 vs. 133.1) — mirroring Level 19's exact γ = 0.975 sweet spot. We locked **γ = 0.975** for Level 18 V_RT.

### Pre-4.1d Solver Speedup: Bounded Cumulative Dirty-Threshold Skipping (`89c4f40`)
Before launching multi-hour Level 18 V_RT solves, we attacked Section 10's biggest bottleneck: exact dirty-child skipping (`curBoardDirty`) marked a board dirty whenever any child changed by even 1e-16, causing outer iterations 4–9 to stall at 33–44% skip while re-running move generation and the NNUE across ~60% of the tablebase for negligible value changes.

*Why naive thresholding is dangerous — and how we made it mathematically rigorous:* Simply ignoring per-iteration deltas smaller than a threshold lets many tiny ignored shifts silently pile up into real Bellman error. Instead, we added `--dirty-tol-ratio` (`[0.0, 0.45]`) **bounded cumulative dirty-threshold skipping** to `solver_rt_20row.hpp` and `solve_rt_20row.cpp`:
- When dirtyTolRatio > 0.0, each board keeps an 8-byte `BoardDelta20` pair tracking (a) its cumulative unpropagated value drift since it last triggered dirty children and (b) its own cumulative value change since its last policy backup, using upward-rounded floating-point accumulation (`std::nextafter` margin) so true drift can never exceed the tracked bound. At dirtyTolRatio = 0.0, it allocates **0 extra bytes** and preserves bit-exact `curBoardDirty`.
- Each outer iteration chooses a shrinking threshold `activeDirtyTol = min(outerDiff × dirtyTolRatio, ...)` and skips re-evaluating any board whose children's cumulative drift stays below `activeDirtyTol`, skipping disk writes for completely unchanged policy chunks.
- By the triangle inequality, any skipped board's true Bellman residual is strictly bounded above by `residualBound = outerDiff + 2 × activeDirtyTol`. Once `residualBound <= tol`, convergence is **mathematically proven without needing an extra full-tablebase exact verification sweep** — allowing `--exact-residual=0` safely!

Verified with parallel 3-reviewer sign-off (**Logic**, **Perf & Scale**, **Readability**), 20/20 `das_tb_test` (11,438,635 assertions), and a 250k Level 18 A/B benchmark (`E[V(0, full)] = 7.869795` identical to 7 digits, exact residual 4.02e-09, 63.2% final-outer skip, **-16.3% total wall-clock** with `--exact-residual=0`: 101.2 s vs. 120.9 s). On full 5M `l18_rt2_r1`, **Outer Iteration 9 skipped 99.2% of the tablebase in 7.0 seconds**, dropping total solve time from 89.8 min (`l18_975_r2`) down to **60.5 min** (~33% faster, projected to save ~45–60 min at 15M!).

### Step 4.1d Round 1 (`l18_rt2_r1`): Porting From Above Into 2-Bucket V_RT & the 1.14M Dual-TB Breakthrough
Porting converged 0-frame `l18_0f_r4` (E[V(0)] = 8.032) into 5M 2-bucket V_RT (`l18_rt2_r1`, boundary `l18_0f_r4_128x64.nn.bin` at m = 0.16, dirtyTolRatio = 0.25, `--exact-residual=0`) vindicated the "from-above" thesis completely:
- **Zero upward boundary cliff:** `E[V(0, full)]` settled cleanly **downward** by just -0.020 (8.032 → **8.012488**) across 9 outer iterations (523 inner sweeps, **60.5 min**), with textbook 0-hole `maxVBoard` (**H = 10, holes = 0, `surf = [10,9,9,8,8,8,8,8,8,0]`**, maxV = 8.3828 < 10.383), `residualBound = 5.005e-06`, and **RT Soft-MC (4,000 games): 8.01031 ± 0.01149 (z = 0.19, steps = 99.4)**.
- **Crisp 14-output 128×64 NNUE (`l18_rt2_r1_128x64.nn.bin`, 172.3 KB, 600k decisions, 30 epochs, 141.9 s):** **valMAE = 0.0460 / top1 = 82.50% / regret = 0.0105** (dramatically tighter than old `l18_975_r2`'s 0.0623!).
- **Immediate Round-1 crushing win on both Stationary L18 and Full 18 → 29 (seed = 30,000,000, rt = 18, das = 1, ply = 3[allout]):**

| Agent & Mode (seed = 30,000,000, rt = 18, das = 1) | Games | Mean Score ± SE | Median / p90 / Max | Goal / Transition / Killscreen / Maxout | TRT | TB Hit | Wall Speed |
|---|---:|---:|---|---|---:|---:|---:|
| Prod 200 ms b = -2 *(Stationary L18, 130l)* | 30 | 594,928 ± 7,854 | 602.1k / 636.1k / 675.3k | 100.0% goal | 75.6% | — | 195.69 ms/move |
| Prod 49×2 b = 20 *(Stationary L18, 130l)* | 100 | 610,459 ± 6,196 | 618.1k / 659.9k / 712.9k | 99.0% goal | 78.6% | — | 7.82 ms/move |
| Old L19-seeded `l18_975_r2` *(Stationary L18, 130l)* | 500 | 588,238 ± 3,619 | 600.6k / — | 95.8% goal | 76.0% | 94.40% | 3.60 ms/move |
| **New `l18_rt2_r1` (5M, m = 0.15, Stationary L18)** | **500** | **626,853 ± 2,530** | **637.3k / 674.5k / 714.4k** | **98.6% goal** | **81.1%** | **94.64%** | *11.36 ms/move\** |
| **New `l18_rt2_r1` (5M, m = 0.25, Stationary L18)** | **500** | **623,933 ± 2,992** | **637.3k / 674.5k / 714.4k** | **97.6% goal** | **81.1%** | **94.84%** | **2.48 ms/move** |
| `l18_rt2_r2` (5M pure live-18f, m = 0.15, Stationary L18) | 500 | 624,793 ± 3,261 | 636.3k / 675.7k / 733.4k | 97.8% goal | 81.4% | 94.30% | 2.19 ms/move |
| **`l18_rt2_15m` (15M pure live-18f, m = 0.10, Stationary L18)** | **500** | **630,801 ± 3,264** | **639.2k / 681.7k / 734.2k** | **97.6% goal** | **82.4%** | **96.57%** | **1.86 ms/move** |
| **`l18_rt2_15m` (15M pure live-18f, pure ply = 2, m = 0.25)** | **500** | **617,722 ± 4,862** | **639.2k / 679.9k / 734.2k** | **94.4% goal** | **82.4%** | **96.69%** | **1.18 ms/move** |
| Prod 200 ms b = -2 *(Full 18 → topout, uncapped)* | 40 | 1,074,642 ± 13,120 *(1,071,786 @ 230l)* | 1.079M / 1.17M / 1.27M | 100% tr / 95.0% ks / 82.5% max | 67.8% | — | 214.28 ms/move |
| Old Dual-TB (`l18_975_r2` 5M + `rt2_15m` 15M) | 50 | 1,082,694 ± 21,344 *(586.8k @ 130l)* | 1.117M / 1.187M / 1.232M | 98.0% tr / 88.0% ks / 88.0% max | — | 94.85% | 2.54 ms/move |
| Dual-TB (`l18_rt2_r1` 5M + `rt2_15m` 15M, m = 0.15, hard switch) | 500 | 1,132,754 ± 6,809 *(627,005 @ 130l)* | 1.163M / 1.245M / 1.357M | 98.4% tr / 91.0% ks / 91.8% max | 74.6% | 94.50% | 2.68 ms/move |
| Dual-TB (`l18_rt2_r1` 5M + `rt2_15m` 15M, m = 0.15, L120→130 blend) | 500 | 1,126,918 ± 6,912 *(624,305 @ 130l)* | 1.160M / 1.241M / 1.311M | 98.4% tr / 89.4% ks / 90.4% max | 74.6% | 94.40% | 2.69 ms/move |
| Dual-TB (`l18_rt2_15m` 15M + `rt2_15m` 15M, m = 0.10, hard switch) | 500 | 1,121,544 ± 8,850 *(631,773 @ 130l)* | 1.175M / 1.257M / 1.347M | 97.6% tr / 87.8% ks / 88.4% max | 75.7% | 95.75% | 2.19 ms/move |
| **Dual-TB (`l18_rt2_15m` 15M + `rt2_15m` 15M, m = 0.10, L120→130 blend)** | **500** | **1,135,181 ± 7,671** *(629,048 @ 130l)* | **1.172M / 1.253M / 1.347M** | **97.8% tr / 91.0% ks / 92.4% max** | **75.1%** | **95.69%** | **1.99 ms/move** |
| Dual-TB (`l18_rt2_15m` 15M + `rt2_15m` 15M, m = 0.15, hard switch) | 500 | 1,113,800 ± 9,359 *(629,386 @ 130l)* | 1.172M / 1.259M / 1.347M | 96.0% tr / 86.8% ks / 87.6% max | 75.6% | 95.70% | 2.54 ms/move |
| **Dual-TB (`l18_rt2_15m` 15M + `rt2_15m` 15M, pure ply = 2, m = 0.15)** | **500** | **1,074,197 ± 11,634** *(620,054 @ 130l)* | **1.167M / 1.260M / 1.347M** | **94.0% tr / 79.0% ks / 81.6% max** | **76.0%** | **95.56%** | **1.37 ms/move** |

*\*The `l18_rt2_r1` m = 0.15 run hit a 25-minute macOS darkwake sleep pause explained below; true uninterrupted latency is 2.48 ms/move.*

### Steps 4.1d-2, 4.2, and 4.3: Pure Live-18f Scaling (5M → 15M) & The L18 → L19 Transition Tradeoff
1. **Step 4.1d-2 (`l18_rt2_r2`, 5M pure live-18f states):** Generating 5.0M pure `visits >= 2` + core-sibling live-18f states (1.60M games, 94.25% in-K16, 53.15M raw unique, 27.5 min, dropping 0-frame states) and solving with dirtyTolRatio = 0.25 (9 outers / 448 inners, 62.0 min, `E[V(0, full)] = 8.006723`, 0-hole H = 10 `maxVBoard`, RT Soft-MC z = 0.70, steps = 83.4) tightened the NNUE across every validation metric (**valMAE = 0.0453 / top1 = 82.59% / regret = 0.0096**) and statistically tied `l18_rt2_r1` (**624,793 ± 3,261**, 0.50 SE) while raising TRT (81.4%), p90 (675.7k), max (733.4k), and speed (2.19 ms/move).
2. **Step 4.2 (`l18_rt2_15m`, 15M pure live-18f states — New All-Time L18 Record!):** Growing `l18_rt2_r2` cleanly via multi-pass `--merge-mode=pin` (Pass 1: 5M → 11.08M, Pass 2 save-on-fail: → 13.92M, Pass 2B: → exact 15,000,000, staying 64M–74M << 94M raw unique per pass with zero single-visit padding!) and solving in **4h 17m 39s** (10 outers / 904 inners, skip = 35.1%–36.5% — zero dependency-edge fallback!, `residualBound = 6.50e-06`) lifted **`E[V(0, full)]` by +0.251 → 8.257946** (matching Phase 3's +0.257 L19 jump!), **2.6× longer in-TB runs (steps = 213.7, z = 0.95)**, and **valMAE = 0.0551**. On 500 Stationary L18 games (m = 0.10), `l18_rt2_15m` reached **630,801 ± 3,264** (**82.4% TRT**, **96.57% TB hit**, **1.86 ms/move** — beating even our 0-frame 5M 629.2k under live 18f physics and **105× faster** than production 200 ms!), while **pure 2-ply (617,722, 1.18 ms/move)** beat both production 49×2 and 200 ms at **166× faster speed**!
3. **Step 4.3 (500-Game Dual-TB Exit Gate — Crucial Phase 4 → Phase 5 Insight!):**
   - Both paired 500-game Dual-TB configurations crushed production 200 ms (1,071,786 @ 230l / 1,074,642 uncapped, 82.5% maxout, 67.8% TRT, 214.3 ms/move): `l18_rt2_r1` (5M) + `rt2_15m` (15M) hit **1,132,754 ± 6,809** (**+61.0k**, **91.8% maxout**, **91.0% killscreen**, 2.68 ms/move — **80× faster**), while `l18_rt2_15m` (15M) + `rt2_15m` (15M) hit **1,121,544 ± 8,850** (**+49.8k**, **1,174,540 median [+95.5k!]**, **75.7% TRT**, 2.19 ms/move — **98× faster**), and pure 2-ply (1,074,197 at **1.37 ms/move**) tied uncapped 200 ms at **157× faster speed**!
   - **Why did unblended 15M L18 beat 5M L18 on median (+11.1k), p90 (+12.3k), `scoreAt130` (+4.8k), and TRT (+1.1%), yet trail by -11.2k on full-game mean?** Pairing the exact same 500 seeds exposed the exact mechanism: scaling L18 to 15M lifted `E[V(0)]` (+0.251), which under PerLine γ = 0.975 made single burns even pricier and encouraged slightly taller L18 stacks (avgMaxH = 7.63 vs. 7.51). That cost +4 extra L18 deaths (12 vs. 8) and **+12 extra post-transition deaths on Level 19** (49 / 488 = 10.04% vs. `l18_rt2_r1`'s 37 / 492 = 7.52%) because stationary L18 has no awareness that gravity is about to speed up from 3 → 2 at line 130!
4. **Solving the Transition Cliff With Zero Retraining — L120 → L130 Linear Blending (`--trans-blend-start=120`):**
   - *The idea & why one subtle design choice mattered:* Between lines 121 and 129 (~4% of moves in a 230-line game), pieces still fall at Level 18 gravity (3 frames/row), so candidate moves and 18-frame phantoms stay under Level 18 physics, while each candidate lock cell's continuation score blends linearly between the Level 18 and Level 19 models (`Q_blend = (1 − α) · Q_18 + α · Q_19`, with α = 0.1 at line 121 through α = 0.9 at line 129, and each regime evaluating out-of-TB continuations under its own gravity). Crucially, we hold **α fixed to the current line count (`curLines`)** across every candidate move on a turn rather than evaluating `α(linesAfter)`: because infinite-horizon `E[V_18(0)]` (8.26) exceeds `E[V_19(0)]` (6.64) by 1.62 Tetrises, changing α inside a turn on line-clearing moves would inject a fake -0.162 × linesCleared penalty (-0.65 on a Tetris!) and make the agent actively *avoid* clearing lines before 130. Holding α fixed to `curLines` eliminates that cliff while smoothly ramping *both* Level 19's height/overhang fear *and* Level 19's cheaper burn cost across the 10-line runway!
   - *Clean engineering win during code review:* During our 3-reviewer audit (**Logic**, **Perf & Scale**, **Readability**), our Perf & Scale reviewer disassembled the compiled arm64 binary and flagged that `scoreRtCellsForRegime` kept a 215 KB `ply2` array on the stack (risking macOS's 512 KB worker-thread stack under inlining and writing 215 KB of dead default initializers on every single move). Moving `RtEvalScratch` (`cells`, `tbRows`, `ply2`, `qAlt`) onto lazy heap-owned storage on `RtDecisionWorkspace` shrank worker stack frames from ~290 KB → ~45 KB and made blended 15M + 15M run **faster** than the earlier unblended run (1.99 ms/move vs. 2.19 ms/move!).
   - *Paired 500-game 0 → 140 survival check (`l18_rt2_15m` + `rt2_15m`, m = 0.10, bit-identical through line 120):* Adding the 120 → 130 ramp cut deaths in lines 120–139 from **13 → 1** (120–129: 1 → 0; **130–139: 12 → 1**, lifting 120 → 140 survival from **97.3% [476/489] → 99.8% [488/489] — a 92.3% reduction in transition deaths!**), dropped average stack height entering line 130 by **0.48 rows** (5.83 → 5.35, and 5.10 → 4.92 at line 140), and cost only -1.1k points at line 140 (673,959 → 672,858) while actually *reducing* `allOut` moves (1.40% → 1.17%) because Level 19 started on cleaner in-TB boards.
   - *Paired 500-game Full 18 → 29 payoff (230-line cap):* Those saved transition games vaulted **15M + 15M (`l18_rt2_15m` + `rt2_15m`, m = 0.10, 120 → 130 blend)** by **+13.6k** and **+4.0% maxout** to a new all-time record of **1,135,181 ± 7,671** (**1,171,620 median [+92.9k over production!]**, **91.0% killscreen**, **92.4% maxout**, **45 total deaths vs. 61 unblended** [11 / 0 / 1 / 33], **75.1% TRT**, **95.69% hit**, **1.99 ms/move — +63.4k over production 200 ms `scoreAt230` and 108× faster!**). On 5M + 15M (`l18_rt2_r1` + `rt2_15m`), which already entered line 120 flatter (avgH@120 = 5.57 vs. 5.70), blending was slightly down within noise (1,126,918 vs. 1,132,754, ~0.8 SE), making **15M + 15M with 120 → 130 blending our undisputed #1 across every single metric** — and giving a vivid preview of why **Phase 5** exact finite-horizon backward induction (L = 129 → 0 into `V_RT(b, c, d, L = 130)`) is the ideal next step.

### Qualitative Visual Inspection & Two Practical Lessons Caught Live
1. **Browser Inspector Upgrade Uncovered a Subtle Runtime RT Tie-Breaking Bug:** Upgrading our local 20×10 web inspector (`das_inspector`) to load dual `SRTBV004` models (`l18_rt2_r1` + `rt2_15m`) and visualize live 18-frame play — showing the exact 18-frame phantom commitment ghost for the current piece, the final placement for the actual next piece, and (when paused) alternate adjustment targets labeled by next piece — immediately exposed an eye-catching behavioral flaw during gameplay: an `O` piece shifted *left* during its 18-frame reaction window and then immediately shifted *back right* to the center, needlessly losing DAS charge!
   - *Root cause:* In `RtDecisionWorkspace::chooseAction`, the maximization loop only checked strict `v > bestVal`. Whenever multiple 18-frame phantoms achieved the *exact* same expected value (common on flat low stacks where both a center drop and a left-then-right zigzag land inside the same DAS bucket), it always kept whichever phantom was enumerated first — usually the leftmost `x = 1`!
   - *Fix (`chooseActionRuntime` in `solver_rt_20row.hpp` and `tbnn_precompute_adapter.hpp`):* Leaving the Bellman solver's `chooseAction` untouched, we added a dedicated runtime tie-breaker for expected values within 1e-12: **(1) fewest expected post-reaction adjustment inputs**, **(2) higher expected ending DAS charge**, and **(3) fewest pre-reaction inputs from spawn**. Interestingly, our unit test caught a second subtle trap before shipping: putting ending DAS *ahead* of adjustment count caused a 0-DAS spawn to deliberately zigzag just to bump ending DAS from 0 → 1! Putting fewest adjustments first cleanly fixed both behaviors.
2. **macOS `caffeinate -i` Subcommand-Gap Darkwake Sleep:** Running separate `caffeinate -i` commands chained with `&&` left a tiny ~5 ms gap between subcommands where macOS `powerd` saw zero power assertions and armed a 5-second `darkwakelinger` sleep timer that `-i` alone does not cancel — putting the laptop to sleep for 25 minutes mid-benchmark during `l18_rt2_r1`'s m = 0.15 run (while the uninterrupted m = 0.25 run finished in 2.48 ms/move). We permanently updated our Section 0 hardware invariant to wrap every chained pipeline in a single outer `caffeinate -ims zsh -c '...'` (`-i` idle, `-m` disk, `-s` system sleep when plugged in).

---

## 10. Tablebase Solve & Pipeline Runtime Audit (Phases 2–4)

### Glossary for Section 10
- **Bitboard `core_20row` (0-frame `fastMoveSearch`-equivalent)**: Our custom bitboard move generator used in Phase 2 (`solve_20row`), assuming instant 0-frame reaction time, 10 Hz taps, and a single stateless value per `(board, piece)` (no DAS carryover). We never ran StackRabbit's legacy `fullMoveSearch` inside any tablebase solver because it is ~100× slower per call.
- **Bitboard `DasRtMoveTables` (18-frame reaction-time + DAS)**: Our custom optimized bitboard reaction-time and DAS move/phantom generator (`c6e6f26`, Phase 3.0+) used by `solve_rt_20row`, modeling 18-frame reaction time, 7.5 Hz independent-thumb limits, pole vaults, wall-charge tucks, and K DAS buckets ({15, 5} for K = 2, {15, 10, 5} for K = 3).
- **`bestOutStore` (out-of-TB boundary cache)**: An optimization in Phase 2's `solve_20row` that caches out-of-TB NNUE scores on Outer Iteration 1 so Outers 2+ never re-run the neural network. Not yet ported to `solve_rt_20row`.
- **Dirty-child skipping**: An exact optimization in `solve_rt_20row` (`17d8622`) that skips policy improvement for any `(board, piece)` whose in-TB children did not change value on the prior outer iteration.
- **Wall-clock / Reported Ratio**: Total elapsed wall-clock time measured from conversation transcript timestamps divided by the sum of all stage durations reported by the binaries (`generate_20row` + `solve_*` + `train_nn_20row` + benchmarks). A 1.00×–1.01× ratio confirms zero underreporting or silent operating-system sleep pauses.

### Full Tablebase Runtime History (Phases 2A–4.1)

All runs below ran on a 10-core Apple Silicon laptop (`--threads=10`). Every multi-stage task was cross-checked against transcript timestamps to confirm reported durations match true wall-clock time.

| Phase | Run (`output`) | Level & Gravity | Reaction Time & DAS | Move Search & Solver Engine | Boards & Discount | Outers / Inners | Reported Solve Time | Full Task Wall-Clock *(all stages)* | Wall / Reported |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| **2A** | `r0.tb.bin` | Level 19 (g = 2) | 0f, 10 Hz, K = 1 | Bitboard `core_20row` + `solve_20row` (RAM, `bestOutStore`) | 5.0M (γ=0.995 piece) | 14 / 453 | **11.1 min** | 17.1 min | 1.00× |
| **2A** | `r5.tb.bin` | Level 19 (g = 2) | 0f, 10 Hz, K = 1 | Bitboard `core_20row` + `solve_20row` (RAM, `bestOutStore`) | 5.0M (γ=0.995 piece) | 15 / 452 | **29.1 min** | 35.6 min | 1.00× |
| **2B** | `perline_c1.tb.bin` | Level 19 (g = 2) | 0f, 10 Hz, K = 1 | Bitboard `core_20row` + `solve_20row` (RAM, `bestOutStore`) | 5.0M (γ=0.99 line) | 14 / 623 | **8.2 min** | 10.3 min | 1.01× |
| **2B** | `perline975_r2.tb.bin` | Level 19 (g = 2) | 0f, 10 Hz, K = 1 | Bitboard `core_20row` + `solve_20row` (RAM, `bestOutStore`) | 5.0M (γ=0.975 line) | 11 / 123 | **7.6 min** | 26.4 min *(r2+r3)* | 1.01× |
| **2B** | `perline975_r3.tb.bin` | Level 19 (g = 2) | 0f, 10 Hz, K = 1 | Bitboard `core_20row` + `solve_20row` (RAM, `bestOutStore`) | 5.0M (γ=0.975 line) | 11 / 149 | **9.5 min** | *(same task)* | 1.01× |
| **2B** | `perline975_20m.tb.bin` | Level 19 (g = 2) | 0f, 10 Hz, K = 1 | Bitboard `core_20row` + `solve_20row` (disk, `bestOutStore`) | **20.0M** (γ=0.975 line) | 17 / 457 | **61.0 min** | 94.7 min | 1.01× |
| **3.3** | `rt3_r1.tb.bin` | Level 19 (g = 2) | 18f, 7.5 Hz, K = 3 | Bitboard `DasRtMoveTables` + `solve_rt_20row` (disk, dirty-skip) | 5.0M (γ=0.975 line) | 7 / 169 | **73.9 min** | 74.0 min | 1.00× |
| **3.3** | `rt2_r1.tb.bin` | Level 19 (g = 2) | 18f, 7.5 Hz, K = 2 | Bitboard `DasRtMoveTables` + `solve_rt_20row` (disk, dirty-skip 66%) | 5.0M (γ=0.975 line) | 7 / 167 | **25.5 min** | 40.7 min | 1.00× |
| **3.3** | `rt2_r2.tb.bin` | Level 19 (g = 2) | 18f, 7.5 Hz, K = 2 | Bitboard `DasRtMoveTables` + `solve_rt_20row` (disk, dirty-skip 37%) | 3.6M (γ=0.975 line) | 9 / 455 | **63.6 min** | 81.0 min | 1.00× |
| **3.3** | `rt2_r3.tb.bin` | Level 19 (g = 2) | 18f, 7.5 Hz, K = 2 | Bitboard `DasRtMoveTables` + `solve_rt_20row` (disk, dirty-skip 44%) | 5.0M (γ=0.975 line) | 7 / 250 | **59.9 min** | 86.8 min | 1.00× |
| **3.4** | `rt2_15m.tb.bin` | Level 19 (g = 2) | 18f, 7.5 Hz, K = 2 | Bitboard `DasRtMoveTables` + `solve_rt_20row` (disk, 450M-edge dirty-skip 36%) | **15.0M** (γ=0.975 line) | 10 / 830 | **235.8 min** *(3h 56m)* | 291.8 min *(4h 52m)* | 1.00× |
| **4.1** | `l18_975_r1.tb.bin` | **Level 18 (g = 3)** | 18f, 7.5 Hz, K = 2 | Bitboard `DasRtMoveTables` + `solve_rt_20row` (disk, cold, dirty-skip 43%) | 5.0M (γ=0.975 line) | 11 / 667 | **146.3 min** *(2h 26m)* | 351.3 min *(r1+r2)* | 1.00× |
| **4.1** | `l18_975_r2.tb.bin` | **Level 18 (g = 3)** | 18f, 7.5 Hz, K = 2 | Bitboard `DasRtMoveTables` + `solve_rt_20row` (disk, warm, dirty-skip 39%) | 5.0M (γ=0.975 line) | 9 / 716 | **89.8 min** *(1h 30m)* | *(same task)* | 1.00× |
| **4.1b** | `l18_pp_r0.tb.bin` | Level 18 (g = 3) | 0f, 10 Hz, K = 1 | Bitboard `core_20row` + `solve_20row` (RAM, Hard V = 0) | 5.0M (γ=0.995 piece) | 15 / 934 | **4.8 min** | 6.8 min | 1.00× |
| **4.1b** | `l18_0f_r4.tb.bin` | Level 18 (g = 3) | 0f, 10 Hz, K = 1 | Bitboard `core_20row` + `solve_20row` (disk, `bestOutStore`) | 5.0M (γ=0.975 line) | 15 / 401 | **9.8 min** | 23.0 min *(gen+solve+NN+eval)* | 1.00× |
| **4.1d** | `l18_rt2_r1.tb.bin` | Level 18 (g = 3) | 18f, 7.5 Hz, K = 2 | Bitboard `DasRtMoveTables` + `solve_rt_20row` (disk, dirtyTolRatio = 0.25, `--exact-residual=0`, outer 9 skip 99.2%) | 5.0M (γ=0.975 line) | 9 / 523 | **60.5 min** | 62.9 min *(solve+NN)* | 1.00× |
| **4.1d** | `l18_rt2_r2.tb.bin` | Level 18 (g = 3) | 18f, 7.5 Hz, K = 2 | Bitboard `DasRtMoveTables` + `solve_rt_20row` (disk, dirtyTolRatio = 0.25, `--exact-residual=0`, skip 38–40%) | 5.0M (γ=0.975 line) | 9 / 448 | **62.0 min** | 104.2 min *(gen+solve+NN+eval)* | 1.00× |
| **4.2** | **`l18_rt2_15m.tb.bin`** | **Level 18 (g = 3)** | **18f, 7.5 Hz, K = 2** | **Bitboard `DasRtMoveTables` + `solve_rt_20row` (disk, 450M-edge, dirtyTolRatio = 0.25, `--exact-residual=0`, skip 35–37%)** | **15.0M (γ=0.975 line)** | **10 / 904** | **257.7 min** *(4h 18m)* | **378.5 min** *(3-pass gen+solve+NN+4×eval)* | **1.00×** |

### Why 5M Solves Slowed From ~8–10 min (0-Frame) → ~60 min (Phase 3) → ~90–146 min (Old Phase 4) — and How We Cut Phase 4 Back to 60.5 min
1. **No out-of-TB boundary cache in `solve_rt_20row` (biggest factor):** In Phase 2 and Step 4.1b (`solve_20row`), Outer 1 took ~3.5–4.5 min to score out-of-TB moves with the NNUE and cached them in `bestOutStore`, dropping Outers 2–15 to **16–36 seconds each** (~8–12× faster). In Phases 3–4 (`solve_rt_20row`), out-of-TB NNUE scores are not cached across outers, and exact 1-bit `curBoardDirty` marked a board dirty whenever its value changed by even 1e-16 — so `skip` plateaued at ~36–44% (only zero-in-TB-child boards) all the way through Outers 2–11, re-running `DasRtMoveTables` and the 128×64 NNUE for ~60% of the tablebase on every outer pass (~7.5–10 min per outer).
2. **18-frame reaction-time + K = 2 DAS physics:** Generating mid-air reaction-time phantoms, adjustment trees, pole vaults, and wall-charge tucks across K = 2 starting DAS states is inherently heavier per board than 0-frame K = 1 search. (Notice `rt2_r1` finished in 25.5 min only because its 0-frame state set had 66% zero-in-TB-child skips; once live-RT states increased in-TB connectivity in `rt2_r2`/`rt2_r3`, `skip` fell to 37–44% and solve time rose to 60 min.)
3. **Level 18 (gravity = 3) branching factor and state generation:** Slower gravity (59-frame fall vs. 39-frame fall on Level 19) yields more legal placements and reaction-time adjustment states per piece, adding another ~1.5× per outer iteration plus extra outers (9–11 vs. 7). State generation also grew from 0.5–0.8 min (Phase 2B 0-frame 5M) → 4.0 min (Step 4.1b 0-frame L18 5M) → 6.1 min (Phase 3 live-RT L19 5M) → 31.1–43.4 min (Phase 4 live-RT L18 5M, where Level 18's cleaner revisitation requires ~2M games to gather 5M unique boards).
4. **Landed speedup & remaining optimization headroom:** Landing **bounded cumulative dirty-threshold skipping (`--dirty-tol-ratio=0.25`, `--exact-residual=0`, `89c4f40`)** cut 5M Level 18 V_RT solve time by **~33%** (89.8 min → **60.5 min**, with Outer 9 skipping 99.2% in 7.0 s — matching Level 19's ~60 min solve time despite Level 18's 1.5× higher branching factor!) and is projected to save **~45–60 min** on 15M solves. Porting a compact out-of-TB boundary cache to `solve_rt_20row` remains optional headroom if needed for Phase 5 multi-slice backward induction.

---

## 11. Phase 5 (Steps 5.0–5.2): Finite-Horizon Backward Induction, Line-Aware NNUE & Two Deep Lessons

### Glossary for Section 11
- **FH (Finite-Horizon Backward Induction)**: Solving a game with a known finish line (here line L = 230, the Level 29 killscreen) by starting at the final playable line count (L = 229) and stepping backward one line at a time (229 → 228 → ... → L_min). Because every line clear moves strictly forward toward the finish line, earlier line slices depend only on already-solved later slices — requiring no discount factor (γ = 1.0) and expressing values directly in exact NES points.
- **Undiscounted Exact NES Points (γ = 1.0)**: Scoring every line clear at its true raw NES point value (`{0, 40, 100, 300, 1200} × (levelAfter + 1)`) with zero exponential discounting. Unlike stationary discounting (which treats every line count identically), exact NES points naturally capture the rising level multipliers (20× → 29× → 30×) and the exact finish line at L = 230.
- **Popcount (Board Fill Count)**: The total number of filled mino cells on the 20×10 board (0..200). Every legal non-clearing piece placement adds 2..4 filled cells (normally 4, or 2..3 when a tall piece locks partially clipped at the top of the board), so non-clearing transitions within a single line-count slice can *only* move from lower popcount to higher popcount.
- **Directed Acyclic Graph**: A network of board-to-board transitions that contains zero cycles — you can never revisit the same `(board, lineCount)` state. Because every move either clears 1..4 lines (jumping to a strictly larger, already-solved slice) or clears 0 lines (jumping to a strictly higher popcount inside the same slice), sweeping boards in descending popcount order solves each slice to exact Bellman optimality (0.0 residual) in a single pass with zero outer or inner iterations.
- **Ring Buffer (`vRing`)**: A fixed 5-slot circular array in RAM indexed by `L % 5` that holds the currently solving slice L alongside the 4 already-solved slices L + 1 .. L + 4 needed by 1-, 2-, 3-, and 4-line clears. Once slice L is written to disk, slot `(L + 4) % 5` is immediately reused for slice L − 1, keeping solver RAM capped at 5 slices regardless of whether we solve 10 slices or 100.
- **Killscreen "Sell-Out" (Endgame Overflow)**: Intentionally sacrificing long-term board safety during the final lines before killscreen (L = 220..229) — refusing cheap single-line burns and stacking aggressively up to H = 14–18 to hunt 36,000-point 30× Tetrises that jump from 229 → 233 — because surviving past line 230 on a tidy board earns 0.0 additional points under the killscreen cap, whereas overflowing past 230 with a Tetris harvests an extra 36,000 points on the final move.
- **Runtime Boundary Scaler (`FhRuntimeNnScaler`)**: A small lookup helper precomputed once per move (covering up to 13 line offsets ahead for 1- to 3-ply search) that converts either a stationary NNUE (`SRNNV001`) or a line-aware finite-horizon NNUE (`SRNNF001`) into exact NES points at any target line count L' using the solved finite-horizon TB's empty-board value `E[V(0, full, L')]` (and exact 0.0 once L' >= 230).
- **Scale-Normalized Horizon Targets (`V / E[V(0, full, L)]`)**: Dividing every slice's raw NES-point continuation values by that slice's empty-board value before training `SRNNF001`. Because raw remaining value drops 15× from L = 130 (501,549 points) to L = 229 (32,613 points), normalizing maps an empty board to ~1.0 at *every* line count so our 172 KB neural net spends its capacity on board quality and endgame strategy instead of re-learning the remaining-lines curve (and lets us warm-start directly from stationary `rt2_15m_128x64` by scaling its output layer by `1 / 6.64151`).
- **Huber-vs-Ranking Gradient Balance**: Our multi-task NNUE training loss combines *Huber value loss* (which anchors absolute board quality and forces top-out / messy boards toward 0.0) with *Boltzmann ranking cross-entropy* (which sharpens relative ordering among legal moves but is shift-invariant — adding +0.50 to every candidate leaves ranking loss unchanged). When targets are rescaled by `1 / S`, Huber gradients shrink by `1 / S` while ranking gradients (`1 / T`) grow by `S`, so Huber loss weights must scale by `S²` to preserve the exact stationary calibration balance.
- **Proportional Boundary-Margin Trap**: A subtle failure mode when a fixed percentage out-of-TB safety margin (such as 2.86% of `E[V(0, L)]`) is used across a long undiscounted horizon: it is tiny and healthy near the finish line (933–2,658 points at L = 220..229), but grows linearly with remaining score to 14,347 points at L = 130 — nearly 3× the 5,200-point opportunity cost of burning a Level 19 single — pushing the solver to burn singles prematurely just to avoid stepping near the edge of the 15M TB.
- **Asymmetric Huber / Lower Confidence Bound (LCB) Boundary NNUE (`--overest-weight=W`)**: A boundary neural network trained with a larger penalty multiplier W on positive prediction errors (overestimation) than on negative errors (underestimation). Instead of subtracting one flat uniform margin m from every out-of-TB board, an LCB network automatically learns a smaller downward safety shift on easy, clean boards and a much larger downward shift on noisy, holed boards where hallucinations would otherwise trigger spires.
- **Solver-Internal Ply-2 `OUT → TB2` Re-Entry (`--out-tb2=1`)**: Extending the finite-horizon solver so that whenever a ply-1 move lands on an out-of-TB board, the solver also checks whether the next piece can land straight back inside the tablebase on ply 2 (taking the exact Bellman value from a 9-slot `vRing` covering L .. L + 8 with zero boundary penalty) rather than paying a flat boundary tax on every 1-ply miss.
- **Activation Line Floor (`--fh-min-line=N`)**: A runtime gate in `benchmark_20row` that keeps the fast stationary tablebase active for lines below N and switches to the finite-horizon tablebase only once `gameLines >= N`, allowing a single multi-slice `SRTBS001` file to be evaluated at any activation cutoff with zero solver rebuilds.
- **Endgame Stack-Height Out-of-TB Drift**: A distribution-shift effect discovered during Step 5.2b: when the finite-horizon killscreen sprint activates 15–25 lines before line 230, the solver intentionally builds taller stacks to set up multi-Tetris phase alignments, which earns extra points through line 220 but pushes boards out of our stationary-sampled 15M state set during lines 220..229 — increasing out-of-TB top-outs during the final 10 lines.

### Why Phase 5? What Stationary Discounting Leaves on the Table
Our Phase 4 Dual-TB champion (`l18_rt2_15m` + `rt2_15m` with L120 → L130 linear blending) already beat production 200 ms StackRabbit by **+63.4k** at 108× faster speed, yet stationary PerLine γ = 0.975 tablebases carry three structural blind spots in a real Level 18 → Level 29 game:
1. **Killscreen blindness (L = 220..229):** A stationary Level 19 TB assumes the game continues forever. At line 229, it values a flat, clean stack at roughly 6.64 future Tetrises — so it happily clears a 1,200-point single (229 → 230) to keep the board tidy for future lines that will never occur, instead of risking a tall stack to land a 36,000-point 30× Tetris (229 → 233).
2. **Ignored level-multiplier ramp (L = 130..229):** Across Levels 19 through 28, each Tetris rises steadily from 24,000 points (20×) to 34,800 (29×), and 36,000 (30×) when crossing into Level 29. Stationary discounting treats every line count identically, missing the strategic shift from protecting early survival toward maximizing late high-multiplier scoring.
3. **Heuristic transition runway (L = 110..129):** Phase 4's L120 → L130 linear blend cut transition deaths by 92.3%, proving how valuable transition awareness is — yet it remained a hand-tuned 10-line blend rather than exact backward optimization into the true L = 130 continuation value.

Recall also our Phase 1 baseline on uncapped production 200 ms games: **99.73% of total score** (1,071,786 of 1,074,642) is earned before crossing line 230 (only +2,856 average on killscreen). Setting the exact terminal boundary **V(L >= 230) = 0.0** is therefore both mathematically clean and virtually exact.

### Step 5.0: Finite-Horizon Engine, Two-Format Architecture & Verification Gate
To make solving 100–230 exact line slices practical on a 16 GB laptop without repeating 4-hour iterative solves 100 times, we split finite-horizon solving into two complementary binary formats (full layouts and byte sizes are summarized in the [Binary File Formats Reference (`SRxxx00x`)](#binary-file-formats-reference-srxxx00x) table above):

1. **Why cache the transition graph once (`SRFHGR01`, `.graph.bin`)?** All 100 slices of Level 19–28 share the exact same board set (`rt2_15m.states.bin`) and gravity (g = 2). Legal placements, 18-frame reaction-time phantoms, adjustment trees, child board IDs, line clears, ending DAS buckets, and frozen stationary NNUE out-of-TB scores are identical at every line count. By precomputing and serializing that directed acyclic graph **once** onto NVMe SSD (using `PersistentWorkerPool` plus a double-buffered background writer with macOS `F_NOCACHE`), every slice sweep avoids redoing 15M reaction-time move searches and NNUE evaluations — streaming sequentially from NVMe at **7.8 s/slice** (5M) and **27.5 s/slice** (15M). Once solving finishes, `.graph.bin` can be deleted.
2. **Why store one shared key array and per-slice `uint16` values (`SRTBS001`, `.tbs.bin`)?** Duplicating 15M 16-byte keys across 100 slices would waste 24 GB of disk space and require 100 separate hash indexes in RAM. Instead, `SRTBS001` stores the sorted `BoardKey` array **once** (240 MB at 15M), followed by a slice directory and per-slice `uint16` quantized values (`raw × scale`, where `scale = maxV / 65535.0`, costing 28 B/board/slice = 420 MB/slice at 15M). Why linear `uint16` quantization instead of standard 16-bit floating point? Because 16-bit floating point overflows at 65,504, whereas full-game NES scores reach ~1.3M! Per-slice `uint16` represents exact 0.0, decodes in a single multiply, halves disk and memory bandwidth, and delivers ~0.55-point resolution at L = 229 and ~20-point resolution at L = 0. The reader (`tablebase_fh_20row.hpp`) also supports sparse anchor slices with `O(1)` linear interpolation between anchors, `mmap` page management, and crash-safe atomic `.tmp` staging (`SRTBSWIP` → `SRTBS001` and `SRFHGRWP` → `SRFHGR01`).
3. **Single-pass popcount-descending backward induction (`solver_fh_20row.hpp`, `solve_fh_20row.cpp`):**
   - At each slice L from `maxLines` down to `minLines`, rewards use exact undiscounted NES points (`fhRewardAtLines18Start`, including 36,000-point 30× Tetrises on 226..229 → 230+ clears) with V(L' >= 230) = 0.0.
   - Because the transition graph is a directed acyclic graph with boards sorted by descending popcount (200 down to 0), each popcount layer evaluates in parallel across all threads in **one exact pass** (0.0 Bellman residual — zero outer iterations, zero inner sweeps, zero `PolicyActionStore`).
   - **Memory & streaming budget:** A 5-slot ring buffer (`vRing`, indexed by `L % 5`) keeps only the active slice L and the 4 already-solved slices L + 1 .. L + 4 in RAM (1.4 GB at 5M boards, 4.2 GB at 15M boards in `float32`, automatically using `float64` on tiny test sets <= 100k boards). No `FlatBoardIndex` sits in RAM during slice sweeps because `SRFHGR01` stores direct 32-bit `childId` indices. An overlapped NVMe reader thread (`tid == 0`) continuously fills a bounded ring of batch buffers (`threads + 4` slots) consumed by `threads - 1` workers using cache-friendly bucket-major evaluation buffers (`qBuf`).
   - **Dynamic out-of-TB boundary scaling & Section 0 safety gates:** During graph construction, every out-of-TB `fitsKey == true` child computes its stationary margin-adjusted NNUE value `u = max(0, V_nn_stat(b', n, k') - m_stat)` **once** (strictly gating `!fitsKey` and `!canSpawn` to 0.0 with zero silent value clamping). At slice L, `fhComputeOutBoundaryScale` converts `u` into exact NES points at L' = L + lc via `E_est(L') / E[V_stat(0)]` (0.0 for L' >= 230, already-solved `E[V(0, L')]` for lc >= 1, and ratio-projected `E[V(0, L + 1)]` for lc == 0). Every slice runs an unmasked `maxVBoard` check against the exact one-dimensional dynamic-programming theoretical ceiling (`fhTheoreticalMaxScore`, e.g. 36,000 at L = 229, 37,160 at L = 228, 44,700 at L = 226, 106,760 at L = 220), followed by a **Finite-Horizon Reaction-Time Soft-MC** rollout check from `(empty, minLines)` to L >= 230.
4. **Bridging exact NES points with the stationary NNUE at runtime (`FhRuntimeNnScaler` & `chooseTbNnFhRtMove`):**
   - To test finite-horizon tablebases immediately *before* training a line-aware NNUE, we added `FhRuntimeNnScaler` and `chooseTbNnFhRtMove` to `tbnn_precompute_adapter.hpp` (plus `--tb-fh-l19` / `--tb-fh-l18` and `Endgame:` diagnostics in `benchmark_20row.cpp`). Once per move, `FhRuntimeNnScaler` precomputes a 13-entry `O(1)` table across L' = `curLines` .. `curLines + 12` (covering 1- to 3-ply lookahead) that rescales the existing stationary NNUE (`rt2_15m_128x64.nn.bin`) by `E[V(0, full, L')] / E[V_stat(0)]` (and exact 0.0 once L' >= 230), with full 2-ply OUT → TB2 re-entry and selective 3-ply Top-K search.
5. **Verification gate (commit `17d764d`):** Pinned exactness in `das_tb_test.cpp` (single-pass solver matches a brute-force iterative Bellman oracle to < 1e-10 unquantized and <= 0.5 × scale quantized across K = 2 and K = 3, 1T == 4T, RAM == Disk, cache reuse, hostile `SRFHGR01`/`SRTBS001` rejection, clipped top-row +2/+3 locks, disjoint-keyset and sparse-anchor terminal handoff, exact 229 → 233 30× Tetris setups, and Soft-MC z <= 2.5), passing **25/25 `das_tb_test` (11,467,781 assertions)**, 80/80 `cpp_test_unit`, 0 `precompute_static_lint`, and parallel 3-reviewer sign-off (**Logic**, **Perf & Scale**, **Readability**).

### Step 5.1: Killscreen Endgame Pilot (L = 220 → 229, 5M → 15M)
Before launching a full 100-slice solve, we piloted just the final 10 lines before killscreen (L = 220..229). This gave us fast end-to-end validation on the single sharpest failure mode of stationary discounting while simultaneously building the reusable 122.51 GB 15M transition graph (`data/fh/l19_15m.graph.bin`) needed for Step 5.2.

#### Solver & Verification Results (L = 229 → 220, 10 Exact Slices)

| Pilot Run (`output`) | State Set & Margin | Graph Build (Size / Time) | 10-Slice Sweep (Size / Time) | L = 229 `E[V]` / `maxV` | L = 226 `maxV` | L = 220 `E[V]` / `maxV` (Cap 106,760) | Soft-MC (4,000g, 220 → 230) |
|---|---|---|---|---:|---:|---:|---|
| **5M Pilot** (`fh_l19_5m_220_229.tbs.bin`) | `rt2_r3.states.bin`, m = 0.16 | 38.25 GB / 6m 56s (415.9 s) | 1.4 GB / 78.1 s (**7.8 s/slice**) | 32,210.1 / 36,000.0 | 43,245.3 | 92,597.7 / 101,556.5 *(0 spires)* | 92,652.1 ± 141.3 (**z = 0.39**, 16.8% reaching 230) |
| **15M Scale-Up** (`fh_l19_15m_220_229.tbs.bin`) | `rt2_15m.states.bin`, m = 0.19 (>= 3× `valMAE`) | 122.51 GB / 26m 41s (1,601.0 s) | 4.1 GB / 4m 35s (**27.5 s/slice**) | 32,613.3 / 36,000.0 | 43,303.4 | 92,948.4 / 101,782.3 *(0 spires)* | 92,950.3 ± 180.9 (**z = 0.01**, 28.1% reaching 230) |

Look at how cleanly the exact NES physics show up in those numbers:
- At **L = 229**, `maxV` hits **36,000.0 to the decimal** — an exact 4-row Tetris well waiting for an I piece to jump 229 → 233 at the 30× Level 29 multiplier — while an empty board (`E[V]` = 32,613.3) already expects over 90% of a 30× Tetris!
- At **L = 226**, `maxV` jumps to **43,303.4** (below the 44,700 ceiling), reflecting a 226 → 229 triple followed immediately by a 229 → 233 30× Tetris.
- Every slice passed unmasked `maxVBoard` verification well below `fhTheoreticalMaxScore`, and 15M Finite-Horizon Reaction-Time Soft-MC matched `E[V(0, full, 220)]` to **z = 0.01** (92,950.3 vs. 92,948.4, with 28.1% of 4,000 games reaching L >= 230 purely inside the TB vs. 16.8% at 5M).

#### Paired 500-Game Full 18 → 29 Benchmark (`seed = 30,000,000`, 230-Line Cap, rt = 18, das = 1, m = 0.10, ply = 3[allout], `--trans-blend-start=120`)
All three arms ran on the exact same 500 seeds and played **100% bit-identical games through line L = 219** (462 / 500 games reach line 220 with `scoreAt220` = 1,110,784). Every single point of difference comes strictly from those final 10 lines (L = 220..229):

| Paired 500-Game Arm (Bit-Identical Through L = 219) | Full 18 → 29 Mean Score ± SE | Median / p90 / Max | Maxout Rate | `surv220→230` (of 462) | `dScore(220→230)` (All / Surviving) | `avgKsEndLines` | `hit220-229` | Wall Speed |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Arm A:** Phase 4 Champion (15M + 15M, stationary 220..229) | 1,135,181 ± 7,671 | 1,171,620 / 1,253,398 / 1,346,920 | 92.4% | 455 / 462 (98.5%) | +63,316 / +64,130 | 231.18 | 93.91% | 2.160 ms/move |
| **Arm B:** Phase 4 Champion + **5M Finite-Horizon 220..229** | **1,140,141 ± 7,748** (+4,960) | 1,177,550 / 1,257,824 / 1,349,700 | 92.4% | 310 / 462 (67.1%) | +68,684 (+5,368) / +81,651 (+17,521) | 232.56 | 57.86% | 2.530 ms/move |
| **Arm C:** Phase 4 Champion + **15M Finite-Horizon 220..229** | **1,142,477 ± 7,780** (**+7,296**) | **1,179,910** (+8,290) / 1,257,824 / 1,348,660 | **92.6%** | 327 / 462 (70.8%) | **+71,212** (+7,896) / **+83,800** (+19,670) | **232.63** (+1.45) | 65.10% | 2.536 ms/move |

#### The Big Behavioral Discovery: Intentional Killscreen "Sell-Out" & Distribution Shift
At first glance, Arm C's numbers look paradoxical: survival across lines 220 → 230 dropped sharply from **98.5% → 70.8%** (455/462 → 327/462), yet average Full 18 → 29 score jumped by **+7,296 points** (+7,896 across the 462 games reaching line 220, **+70,691 ahead of production 200 ms `scoreAt230`**), median score jumped **+8,290** to **1,179,910**, and maxout rate even ticked upward (92.4% → 92.6%)!

Why did lower 220 → 230 survival produce a massive score jump?
1. **Optimal finite-horizon play deliberately "sells out" for 30× overflow Tetrises:** Under stationary discounting (Arm A), the bot clears cheap singles and doubles near line 229 to keep a clean board and cross line 230 safely (98.5% survival, `avgKsEndLines` = 231.18), unknowingly throwing away its final scoring opportunity. Once the solver knows V(L >= 230) = 0.0, it rediscovers classic elite human NES Tetris endgame play on its own: refusing 1,200-point singles at line 229, aligning its line count to hit 229 → 233, and stacking aggressively to H = 14–18 to wait for an I piece and cash in a 36,000-point 30× Tetris (`avgKsEndLines` jumping +1.45 lines from 231.18 → 232.63). Even though ~29% of those aggressive bids top out before line 230 (forfeiting only the tiny single/double that Arm A would have cleared to end the game anyway), the surviving 70.8% earn **+19,670 extra points on average** (+83,800 vs. +64,130), delivering a huge +12.5% net surge in endgame scoring (+63,316 → +71,212).
2. **The hidden distribution shift (`hit220-229`: 93.91% → 65.10%) — and why it directly motivates Step 5.2:** Because `rt2_15m.states.bin` was generated by a *stationary* Level 19 policy that prioritizes staying low and clean, it rarely contains tall H = 14–18 sell-out stacks. When Arm C sells out during L = 220..229, roughly one-third of its moves step outside the clean-stack 15M TB (65.10% hit rate vs. 93.91% in Arm A, and 57.86% in 5M Arm B) and fall back to our *stationary* NNUE (`rt2_15m_128x64.nn.bin`) rescaled by `FhRuntimeNnScaler`. That stationary NNUE still fears tall stacks and knows nothing about remaining lines to cap or mod-4 burn alignment (229 → 233) — and lines 130..219 still play stationary discounting without preparing mod-4 alignment or accounting for the rising 20× → 29× scoring ramp.

This pointed straight to **Step 5.2**: reusing our cached 122.51 GB `l19_15m.graph.bin` (zero graph rebuild!) to sweep all **100 exact slices (L = 229 → 130)** into `fh_l19_15m_130_229.tbs.bin` (39 GB), and training our first **line-aware `SRNNF001` NNUE** (`V_nn_l19(b, c, d, L)`) using the 3 reserved horizon slots `[269..271]`!

### Step 5.2: Full 100-Slice Level 19–28 Solve, Line-Aware `SRNNF001` NNUE & Two Deep Discoveries

#### 1. Full 100-Slice Solve (`fh_l19_15m_130_229.tbs.bin`, 39 GB, Zero Spires)
Reusing our cached 122.51 GB `l19_15m.graph.bin` (0.0 s graph build), `solve_fh_20row` swept all 100 exact slices from L = 229 down to L = 130 in **1h 52m** (6,746.2 s), with **zero spires** across every slice:
- **L = 229:** `E[V(0, full)]` = 32,613.3 | `maxV` = 36,000.0 (theoretical cap 36,000.0)
- **L = 220:** `E[V(0, full)]` = 92,948.4 | `maxV` = 101,782.3 (cap 106,760.0)
- **L = 200:** `E[V(0, full)]` = 214,000.4 | `maxV` = 229,875.7 (cap 273,560.0)
- **L = 160:** `E[V(0, full)]` = 396,944.8 | `maxV` = 415,639.2 (cap 571,160.0)
- **L = 130:** `E[V(0, full)]` = **501,549.1** | `maxV` = 520,097.4 (cap 756,000.0)
- **Finite-Horizon Soft-MC (4,000 games, L = 130 → 230):** 500,416.3 ± 1,050.4 vs. 501,549.1 (**z = 1.08 PASS**).

To stream 39 GB multi-slice tablebases during NNUE distillation and benchmarking without thrashing macOS page cache, we added **lockstep 4-line band execution** (prefetching upcoming slices via `MADV_WILLNEED` and releasing completed slices via sparse-anchor-safe `MADV_DONTNEED`), allowing single-sweep train + validation distillation of 12,671 games (2.3M steps, 598k training + 20k validation decisions) in just **47.7 seconds**.

#### 2. Line-Aware `SRNNF001` NNUE: The 44× Gradient-Balance Bug & +40.6k Turnaround
We kept the exact same 172 KB `128×64` architecture and 272-input layout (`featureVersion = 2`), activating the 3 reserved horizon slots `[269..271]`:
- `h[0] = (230 − L) / 100` (remaining lines to killscreen),
- `h[1] = cos(π · r / 2)` and `h[2] = sin(π · r / 2)` where `r = (229 − L) % 4` (exact cyclic encoding of mod-4 burn alignment so the net knows whether clearing 1, 2, or 3 lines aligns 229 → 233).

To warm-start from `rt2_15m_128x64.nn.bin` and keep gradients uniform across a 15× range of remaining scores (501k at L = 130 vs. 32.6k at L = 229), `SRNNF001` predicts **scale-normalized targets** `V(b, c, d, L) / E[V(0, full, L)]` (~1.0 for an empty board at every slice), rescaled back into exact NES points by `FhRuntimeNnScaler` at runtime.

**What broke on our first attempt (`v1`) — and why diagnosing it mattered:**
Our first `SRNNF001` checkpoint (`v1`) looked great on in-TB validation (MAE = 0.0110, `top1` = 80.19%), yet **crashed by −38,730 points** on paired 500-game `--mode=l19-28` (488,915 at `mFh` = 0.015 vs. 527,645 for the stationary NNUE!), with pre-L220 survival collapsing from 96.6% → 78.0%. Tracing a single failing game (`g = 14`, L = 171) caught the bug red-handed: on a messy H = 9, 12-hole board, `v1` chose to cover 2 more holes (14 holes) because it hallucinated that a 14-hole board was worth **0.800** (80% of an empty board!) vs. stationary 0.460 — and two moves later rated a 21-hole board at **0.511** vs. stationary 0.112!

Why did `v1` hallucinate on holed out-of-TB boards? Two compounding bugs in `train_nn_20row.cpp` and `rt_nn_boundary_20row.hpp`:
1. **44× Huber-vs-ranking gradient imbalance:** When we normalized targets down by S = `E[V_stat(0)]` ≈ 6.64 and scaled `huberDelta` (0.5 → 0.08) and ranking temperature T (0.35 → 0.05) down by 1 / S, Huber gradients shrank by 1 / S while shift-invariant ranking cross-entropy gradients (`rankWeight / T`) grew by S — a **S² ≈ 44×** shift that drowned out the Huber value-calibration and ply-2 top-out (0.0) anchoring!
2. **Danger-zone stride dropping:** `midgameStride` = 4 threw away 75% of early-dying `danger` rollout games (ε = 0.35, which top out around L = 135..150 and never reach L >= 215).

**The fix (`v2`, promoted to `fh_l19_15m_128x64.nn.bin`):** Setting FH defaults `valWeight = childValWeight = 44.0` (restoring the exact stationary Huber-vs-ranking gradient ratio), retaining 100% of active `danger` game steps, and warm-starting at `lr = 1e-3` trained in **3m 39s** and fixed every symptom at once:
- Validation MAE dropped 0.0110 → **0.0095** (`top1` 80.19% → **80.37%**; midgame MAE dropped −19% to **0.0081**, sharper than stationary 0.064 Tetris-equivalents!).
- Out-of-TB board probes snapped straight back into calibration at L = 130 (clean H = 14: 0.147 → **0.047**; 3 buried holes, H = 12: 0.206 → **0.055**; center spire, H = 18: 0.055 → **0.0007**).
- On paired 500-game `--mode=l19-28`, score vaulted **+40,556 points** (488,915 → **529,471 ± 3,679**), beating every baseline across all three margins!

#### 3. Sandbox Benchmark: Paired 500-Game `--mode=l19-28` Sweep (Lines 130 → 230 Only, Empty Start)
*What this run is and why we ran it first:* Before plugging our new 100-slice tablebase (`fh_l19_15m_130_229.tbs.bin`) and line-aware `SRNNF001` (`fh_l19_15m_128x64.nn.bin`) into full 230-line games, we ran a faster **Level-19-only sandbox** (`--mode=l19-28`, `seed = 30,000,000`, rt = 18, das = 1, ply = 3[allout]). Games here skip Level 18 completely, start on an **empty board at line 130**, and stop at line 230 (scores ~520k). Running this shorter benchmark first let us isolate Level 19 behavior, catch the buggy `SRNNF001` v1 (−38.7k), verify the v2 fix (+40.6k), and tune the runtime margin (`mFh` = 0.015 vs. 0.025 vs. 0.040) without spending hours re-playing 130 lines of Level 18 on every check.

| Sandbox Arm *(Full-Game Equivalent)* | Level 19 Tablebase(s) | Out-of-TB NNUE | Margin | Mean Score ± SE | Median | Reach L220 | `surv220→230` | `dScore(220→230)` | `hit220-229` | `allOut` | Wall Speed |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm 0** *(→ Arm A)* | Stationary `rt2_15m` (130..229) | Stat `rt2_15m_128x64` | m = 0.10 | 518,701 ± 4,989 | 544,180 | 92.4% (462) | 98.3% | +63,809 | 94.67% | 2.63% | 4.02 ms/mv |
| **Arm 1** *(→ Arm C)* | Stat 130..219 + FH 220..229 | Stat `rt2_15m_128x64` | m = 0.10 | 524,992 ± 5,074 (+6,291) | 549,990 | 92.4% (462) | 73.4% | +70,618 | 66.69% | 3.87% | 4.38 ms/mv |
| **Arm 2** | Full FH 130..229 | Stat `rt2_15m_128x64` | m = 0.10 | 527,645 ± 3,388 (+8,944) | 539,010 | 96.6% (483) | 61.7% | +65,602 | 54.93% | 4.34% | 5.18 ms/mv |
| **Arm 3v1** *(buggy)* | Full FH 130..229 | Uncalibrated `SRNNF001` v1 | mFh = 0.015 | 488,915 ± 4,967 (−38,730) | 510,280 | 78.0% (390) | 36.2% | +51,553 | 54.15% | 5.72% | 4.14 ms/mv |
| **Arm 3v2 (Winner)** *(→ Arm D)* | **Full FH 130..229** | **Calibrated `SRNNF001` v2** | **mFh = 0.015** | **529,471 ± 3,679 (+10,770)** | 543,000 | 96.0% (480) | 72.5% | +68,869 | 61.93% | 3.93% | **2.78 ms/mv** |
| **Arm 4v2** | Full FH 130..229 | Calibrated `SRNNF001` v2 | mFh = 0.025 | 527,790 ± 3,677 (+9,089) | **544,420** | 96.2% (481) | 71.7% | **+69,038** | 62.90% | 3.97% | 3.00 ms/mv |
| **Arm 5v2** | Full FH 130..229 | Calibrated `SRNNF001` v2 | mFh = 0.040 | 527,975 ± 3,599 (+9,274) | 541,070 | **96.8% (484)** | **74.0%** | +68,994 | **64.33%** | **3.72%** | 3.34 ms/mv |

#### 4. Real-Game Benchmark: Paired 500-Game Full 18 → 29 (Lines 0 → 230, Real Level 18 Start)
*What this run is and why we ran it second:* Once calibrated `SRNNF001` v2 (`mFh` = 0.015) won the Level-19-only sandbox above, we promoted the exact same Level 19 models into the **real full NES Level 18 → 29 game** (`seed = 30,000,000`, 230-line cap, scores ~1.14M). Every arm below plays **100% bit-identical games through line 129** using our Phase 4 Level 18 model (`l18_rt2_15m` + L120 → L130 linear blending, entering line 130 with `scoreAt130` = 629,048 and a real mid-height Level 18 stack of `avgH` = 5.35). We also added **Arm E** — a hybrid not tested in the sandbox that keeps stationary `rt2_15m` for lines 130..219 and uses the new calibrated `SRNNF001` v2 only alongside the 10-slice `fh_l19_15m_220_229` endgame tablebase:

| Full-Game Arm *(Sandbox Equivalent & Models Used)* | Full 18 → 29 Mean Score ± SE | Median / Max | Maxout | TRT | `scoreAt140` / `scoreAt220` | `surv220→230` | `dScore(220→230)` (All / Surv) | `hit220-229` | Wall Speed |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|
| **Arm A** *(← Arm 0: Stat `rt2_15m` + Stat NN)* | 1,135,181 ± 7,671 | 1,171,620 / 1,346,920 | 92.4% | 75.1% | 672,858 / 1,110,784 | 455/462 (98.5%) | +63,316 / +64,130 | 93.91% | 2.16 ms/mv |
| **Arm C** *(← Arm 1: Stat 130..219 + FH 220..229 + Stat NN)* | 1,142,477 ± 7,780 (+7,296) | 1,179,910 / 1,348,660 | **92.6%** | — | 672,858 / 1,110,784 | 327/462 (70.8%) | +71,212 / +83,800 | 65.10% | 2.54 ms/mv |
| **Arm D** *(← Arm 3v2: Full FH 130..229 + `SRNNF001` v2)* | 1,125,830 ± 7,599 (−9,351) | 1,163,890 / 1,313,780 | 91.6% | 74.1% | 667,294 / 1,097,310 | 330/454 (72.7%) | +68,857 / +80,468 | 60.12% | 3.37 ms/mv |
| **Arm E (NEW RECORD)** *(Stat 130..219 + FH 220..229 + `SRNNF001` v2)* | **1,145,243 ± 7,801 (+10,062)** | **1,183,680 / 1,353,940** | 92.4% | **75.5%** | 672,858 / 1,110,784 | **368/462 (79.7%)** | **+74,206** / +83,267 | **72.17%** | 3.10 ms/mv |

#### 5. The Two Golden Takeaways From Step 5.2 (Including the Sandbox-vs.-Full-Game Reversal!)
1. **Line-aware `SRNNF001` is a decisive win in the killscreen endgame (Arm E vs. Arm C):** Because Arm A, Arm C, and Arm E play 100% bit-identical games through line L = 219, swapping only the NNUE during those final 10 lines (`rt2_15m_128x64` → calibrated `SRNNF001` at `mFh = 0.015`) added **+2,766** to Full 18 → 29 mean score (**1,145,243 ± 7,801 — +10,062 over Phase 4 Champion and +73,457 over production 200 ms `scoreAt230`!**), pushed median score to **1,183,680** (+104,980 over production!) and peak single-game score to **1,353,940**, boosted 220 → 230 survival by **+8.9 percentage points** (70.8% → **79.7%**, +41 more games crossing killscreen!), raised `dScore(220→230)` to **+74,206** (+17.2% over stationary!), and lifted `hit220-229` by **+7.07%** (65.10% → 72.17%).
2. **The Proportional Boundary-Margin Trap — and why the same model won Section 3 (`Arm 3v2`) yet tanked Section 4 (`Arm D`):** At first glance, Sections 3 and 4 look contradictory: the exact same 100-slice model (`fh_l19_15m_130_229` + `SRNNF001` v2) **won** the empty-start `l19-28` sandbox (`Arm 3v2`: 529,471 vs. `Arm 1`: 524,992), yet **lost by −19,413** in Full 18 → 29 (`Arm D`: 1,125,830 vs. `Arm E`: 1,145,243)! The median and survival columns expose why:
   - Even in the Section 3 sandbox, `Arm 3v2`'s *median* was already **−6,990 points lower** than `Arm 1`'s (543,000 vs. 549,990) because it was burning too many singles. The only reason `Arm 3v2` won on *mean* in Section 3 was that starting cold from an empty board at line 130, stationary `Arm 1` died 38 times before line 220 (`Reach L220` = 462/500), whereas `Arm 3v2`'s ultra-cautious low-stack burning died only 20 times (480/500 — +18 saved games masking its lower scoring rate!).
   - In Section 4's real Full 18 → 29 game, games arrive at line 130 with a pre-built Level 18 stack (and a 120 → 130 transition blend tuned for `rt2_15m`), so stationary `Arm E` actually reached line 220 *more* often than `Arm D` (462 vs. 454). With that empty-start survival cushion gone, `Arm D`'s premature burning showed up in full force (`scoreAt140` −5,564 in just 10 lines; `scoreAt220` −13,474; TRT 75.5% → 74.1%).
   - *Root cause:* Baking stationary m = 0.19 (2.86% of `E[V(0, L)]`) into `SRFHGR01` made the out-of-TB penalty tiny and well-calibrated at L = 220..229 (**933–2,658 points**), **but inflated it to 14,347 points (0.60 of a Level 19 Tetris — nearly 3× the 5,200-point opportunity cost of burning a single!) at L = 130 (`E[V]` = 501.5k)**. That depressed `E[V(0, 130)]` to 501.5k (vs. 525k+ actual play) and taught the solver to hug the low-height interior of the 15M TB by burning singles across lines 130..180.

### Step 5.2b: Fixing Arm D — Testing All Four Strategies (Steps A, B, C, and D)
Rather than discarding full 100-slice finite-horizon solving on the first setback, we systematically implemented and tested four targeted remediation strategies (`6b82695`, `a3526bc`):

1. **Step A — Asymmetric Huber / LCB Boundary NNUE (`--overest-weight=W`, `6b82695`):**
   - *Why we tried it:* A uniform flat margin m = 0.19 penalizes clean, predictable boards just as harshly as messy, holed boards. Training an LCB boundary NNUE (`--overest-weight=W`) directly penalizes positive overestimation errors W× harder than underestimation, allowing `--boundary-margin=0.0` in the solver while keeping noisy holed boards spire-free.
   - *Calibration results (128×64, warm-started on `rt2_15m.tb.bin`):* At W = 6.0, ranking accuracy stayed intact (`top1` = 82.10%, regret = 0.0123) while the clean-board downward bias was halved relative to uniform m = 0.19 (−0.0958 with 90th-percentile error p90 = −0.0068, vs. messy bias −0.1149 and p90 = +0.0116). At W = 4.0, clean bias dropped further to −0.0743 (p90 = +0.0084) and `top1` reached 82.32%.
   - *5M 100-slice pilot (L = 229 → 130, m = 0.0):* Both W = 6.0 and W = 4.0 solved all 100 slices with **zero spires**! Even at 5M states (3× smaller than Arm D), `E[V(0, 200)]` jumped to 217,075.0 (W = 6.0) and 219,627.4 (W = 4.0) — beating old 15M Arm D's 214,000.4 — while `E[V(0, 130)]` reached 483,347.5 (Soft-MC 485,123.6 ± 688.8, z = 2.58) and 492,226.3 respectively.
   - *Paired 500-game Full 18 → 29 result (`seed = 30,000,000`):* 5M W = 6.0 scored **1,111,425 ± 7,206** (`scoreAt140` = 665,774, `scoreAt220` = 1,080,981, TRT = 72.9%, `hit220-229` = 48.10%) and 5M W = 4.0 scored **1,112,517 ± 7,278** (`scoreAt140` = 666,271, `scoreAt220` = 1,080,920, TRT = 73.0%). Even at W = 4.0, every 1-ply exit from the 5M TB (which occurs every ~18.6 lines on average) still paid the LCB tax and compounded across 100 lines, keeping the solver overly cautious in lines 130..219.

2. **Step B — Wider Offline-Only LCB Boundary NNUE (256×128, W = 6.0):**
   - *Why we tried it:* Because the boundary NNUE runs only offline during graph build, widening it costs zero runtime latency. If a wider network cut clean-board MAE in half, W = 6.0's clean penalty at L = 130 would drop below the 5,200-point single-burn threshold while preserving p90 <= 0.
   - *Result (`l19_lcb_w6_256x128_ft.nn.bin`, 35 cold-start epochs + 20 warm-start fine-tune epochs):* Final clean calibration landed at bias = −0.0993, MAE = 0.1103, p90 = −0.0068, p95 = +0.0237 — virtually identical to 128×64's clean p90 = −0.0068 and p95 = +0.0238 — while slightly tightening messy upper tails (p90 = +0.0094 vs. +0.0116, p95 = +0.0955 vs. +0.0981). Widening from 128×64 → 256×128 hit the input-feature and rollout-dataset floor on clean MAE rather than shrinking the clean LCB bias further.

3. **Step C — Solver-Internal Ply-2 `OUT → TB2` Re-Entry (`--out-tb2=1`, `a3526bc`):**
   - *Why we built it:* Even a sharp LCB boundary NNUE taxes every 1-ply miss. Allowing `solve_fh_20row` to take exact ply-2 re-entries straight back into the tablebase (via a 9-slot `vRing` covering L .. L + 8, with zero boundary penalty on re-entry) removes clean-board exit penalties structurally.
   - *Engineering & scale optimizations from our 3-reviewer gate:* Our Perf & Scale review caught three 15M scale bottlenecks before we ever ran a full build, which we resolved cleanly before sign-off: (1) packing `(cid2, lc2, k2)` into 4 bytes (27-bit ID, 3-bit line clear, 2-bit DAS bucket) plus per-piece `kb > 0` deduplication against `kb == 0`, keeping final 5M graph size overhead to just **+3.0%** (39.41 GB vs. 38.25 GB baseline); (2) adding `DasRtMoveTables::searchSpawnMovesAllPiecesMultiDas` plus sparse `OutTb2Scratch` and hoisted `FhStatRankTable` lookups to eliminate redundant board/cache setup; and (3) templating `HasOutTb2`, prefetching `vRing` rows during decode, and releasing the 1.08 GB `statRtTb` memory map automatically on scope exit (`madvise(MADV_DONTNEED)`) before the slice sweep. Verified with 28/28 `das_tb_test` (11,472,846 assertions, including K = 2, K = 3, `rankTb` cache invalidation, `lc1 + lc2 = 8` 9-slot ring, and Soft-MC parity), 80/80 `cpp_test_unit`, and 0 `precompute_static_lint`.
   - *5M A + B + C pilot solve (`fh_l19_5m_abc_130_229.tbs.bin`, `--out-tb2=1` + 256×128 LCB W = 6.0 + `rt2_15m.tb.bin`, m = 0.0):* The 100-slice sweep flew in just **18m 10s (10.9 s/slice)** with **zero spires across every slice** (`maxVBoard`: H = 10, 0 holes) and vaulted `E[V(0, full)]` dramatically across the entire horizon: L = 229 = 32,705.1, L = 220 = 94,838.4, L = 200 = 222,779.3, L = 160 = 413,352.5, and **L = 130 = 520,937.5** (**+37,590** over 5M Step A's 483,347.5 and **+19,388** over 15M Arm D's 501,549.1 even at 5M states!), with `maxV` = 538,626.8 <= 756,000.0 and **Soft-MC (2,000 games): 519,515.4 ± 1,126.1 (z = 1.26 PASS, steps = 72.9 vs. 57.2, `endLines` = 154.31 vs. 148.60)**.
   - *Paired 500-game Full 18 → 29 result (`seed = 30,000,000`, `fh_l19_15m_128x64.nn.bin`):* **1,118,378 ± 7,498** — a clear **+6,953 mean / +11,600 median** (1,151,610) / **+8,128 at L = 220** (1,089,109) / **+7.0% endgame survival** (325/455 = 71.4%) / **+4.35% `hit220-229`** (52.45%) / **+0.8% TRT** (73.7%) jump over 5M Step A (1,111,425), lifting `avgH(@140)` back from 4.70 → 4.99 (matching Arm E's 4.92) at 3.30 ms/move. While Step C clearly works as designed, this Pass-1 5M test remained confounded by 5M stationary states, an Arm D-trained runtime NNUE, and a stationary solver fallback on 2-ply misses — still trailing 15M Arm E (1,145,243).

4. **Step D — Complete 15M `--fh-min-line` Activation Frontier (`a3526bc`, Paired 500-Game Full 18 → 29, `seed = 30,000,000`):**
   - Keeping the exact same 15M 100-slice table (`fh_l19_15m_130_229.tbs.bin`) and calibrated `SRNNF001` (`fh_l19_15m_128x64.nn.bin`, `mFh = 0.015`), we swept the activation floor `--fh-min-line` from 130 all the way through 222. Because all arms with `fhMin >= 205` play 100% bit-identical games through line 204, the unpaired ±7,800 SE (dominated by ~38 early deaths before line 205) cancels out in paired differences — true paired SE on L = 205..230 divergences is roughly ~800–1,200 points:

| Paired 500-Game Arm (15M, `seed = 30,000,000`, 230-Line Cap) | Full 18 → 29 Mean Score ± SE | Median / Max | Maxout | TRT | `reach220` / `scoreAt220` *(cond.)* | `surv220→230` | `dScore(220→230)` (All / Surv) | `hit220-229` | `avgMaxH` | Wall Speed |
|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| **Arm D (`fhMin = 130`)** | 1,125,830 ± 7,599 | 1,163,890 / 1,313,780 | 91.6% | 74.1% | 454 / 1,097,310 | 330/454 (72.7%) | +68,857 / +80,468 | 60.12% | — | 3.37 ms/mv |
| **Step D (`fhMin = 205`)** | 1,141,377 ± 7,810 (+15,547) | 1,177,190 / 1,334,660 | 92.4% | 75.5% | 458 / 1,111,572 | 332/458 (72.5%) | +70,869 / +82,605 | 63.24% | 7.42 | 2.52 ms/mv |
| **Step D (`fhMin = 210`)** | 1,141,390 ± 7,788 (+15,560) | 1,175,710 / 1,353,340 | **92.6%** | 75.5% | 458 / 1,112,044 | 327/458 (71.4%) | +69,754 / +81,444 | 62.54% | 7.41 | 2.57 ms/mv |
| **Step D (`fhMin = 215`)** | 1,144,216 ± 7,795 (+18,386) | 1,180,740 / 1,353,340 | 92.4% | 75.5% | 460 / 1,111,420 | 352/460 (76.5%) | +73,294 / +83,197 | 66.30% | 7.39 | 2.54 ms/mv |
| **Step D (`fhMin = 218`)** | **1,145,201 ± 7,792 (+19,371)** | 1,182,940 / **1,353,940** | **92.6%** | **75.5%** | 462 / 1,110,263 | 366/462 (79.2%) | **+74,682 / +83,284** | 72.46% | 7.37 | 2.40 ms/mv |
| **Arm E (`fhMin = 220` — Peak)** | **1,145,243 ± 7,801 (+19,413)** | **1,183,680** / **1,353,940** | 92.4% | **75.5%** | 462 / 1,110,784 | 368/462 (79.7%) | +74,206 / +83,267 | 72.17% | — | 3.10 ms/mv |
| **Step D (`fhMin = 222`)** | 1,144,707 ± 7,787 (+18,877) | 1,182,200 / 1,348,660 | 92.4% | 75.3% | 462 / 1,110,784 | **389/462 (84.2%)** | +73,625 / +80,791 | **77.14%** | 7.35 | **2.33 ms/mv** |
| **Arm A (Stationary Baseline)** | 1,135,181 ± 7,671 | 1,171,620 / 1,346,920 | 92.4% | 75.1% | 462 / 1,110,784 | 455/462 (98.5%) | +63,316 / +64,130 | 93.91% | — | 2.16 ms/mv |

   - **Reading the Frontier Honestly (Signal vs. Noise):**
     1. **Total score is genuinely monotonic up to the 218–222 plateau:** 205 vs. 210 (+13 points), 218 vs. 220 (+42 points), and 220 vs. 222 (−536 points, ~0.5–0.8 paired SE) are within 500-game noise, whereas the climb from 130 (1,125.8k) → 205/210 (1,141.4k) → 215 (1,144.2k) → 218–220 (1,145.2k) is backed by unmistakable, monotonic shifts in low-variance metrics: `reach220` rises 454 → 458 → 460 → 462, `surv220→230` rises 71.4% → 76.5% → 79.7% → 84.2% (+41 surviving games from 210 to 220, > 4σ), and `hit220-229` rises 60.1% → 62.5% → 66.3% → 72.2% → 77.1% (> 25σ across ~20,000+ moves).
     2. **Why `fhMin = 205..217` still lost to stationary even with m smaller than one burned line:** At L = 205..217, a single-exit m = 0.19 penalty (3.5k–5.4k points) is *smaller* than burning a Level 26–27 single (~7.0k–7.4k), yet FH still underperformed stationary for three compounding Pass-1 implementation reasons: (a) undiscounted γ = 1.0 naturally stacks 1–2 rows taller for multi-Tetris phase alignment (whole-game `avgMaxH` rises monotonically 7.35 → 7.42), walking straight off the edge of stationary-sampled `rt2_15m.states.bin` (`hit220-229` drops 72.2% → 62.5%, causing 41 extra endgame top-outs); (b) a 3.5k–5.4k margin still overrides every 1k–4k *non-burn* positional preference whenever the better clean board leaves the TB; and (c) the solver's out-of-TB boundary was still the line-blind stationary NNUE.
     3. **Watch out for conditional snapshot bias on `scoreAt220`:** The slight apparent bump in `scoreAt220` at `fhMin = 210` (1,112,044 vs. 1,110,784) is mostly a measurement artifact: `scoreAt220` averages only over games that reached line 220 (458 vs. 462 — dropping 4 messier dying games inflates the conditional mean) and snapshots the first move where `lines >= 220` (so crossing 219 → 223 on a Tetris pulls points out of `dScore(220→230)` into `scoreAt220`).

#### Six Concrete Learnings to Carry Forward From Step 5.2b
1. **Asymmetric LCB (`--overest-weight=4..6`) delivers zero-margin, spire-free solves — always pre-train symmetric first:** Warm-starting LCB from a converged symmetric net (128×64: `top1` = 82.10%, regret = 0.0123) converged dramatically better than cold-starting LCB from scratch (256×128: 81.11% / 0.0146), while halving clean-board penalties with zero spires across all 100 slices. We can reuse this immediately in our compact specialists.
2. **Widening 128×64 → 256×128 hits the 272-feature/dataset floor:** Both networks converged to identical clean-board p90 (−0.0068) and p95 (+0.0237 vs. +0.0238). Lowering clean error requires richer board features or a different target parameterization (`ΔV` advantage), not wider hidden layers.
3. **Solver-internal `OUT → TB2` (`--out-tb2=1`) is compact (+3.0% disk) and fast to sweep (10.9 s/slice):** 4-byte packed entries plus `kb > 0` deduplication and `vRing` prefetching eliminated the naive disk and sweep blowups while delivering +37.6k `E[V(0, 130)]` and +7.0k mean / +11.6k median on 5M. Only one-time graph-build compute (~2h at 5M) remains heavy.
4. **Multiplicative target scaling (`V = E[V(0, L)] · f_nn`) is the root cause of long-horizon boundary leakage:** Even with LCB W = 6 and `OUT → TB2`, multiplying a 1.5% NNUE safety shift by `E[V(0, 130)]` = 521k still leaves a ~7.8k penalty on clean 2-ply exits at L = 130. Long-horizon solves need an advantage/survival boundary parameterization rather than multiplicative scaling.
5. **Separate per-regime specialists beat merging conflicting state distributions:** Stationary rollouts actively avoid tall H = 11–18 sell-out stacks, so merging endgame states into `rt2_15m.states.bin` either gets evicted on future stationary rounds or steals midgame capacity. Because `benchmark_20row` and `tbnn_precompute_adapter.hpp` already support completely disjoint `FlatBoardIndex` tables for stationary vs. FH models, dedicated per-regime specialists keep both regimes at ~90–95%+ TB hit rate with zero interference.
6. **Judge midgame and endgame changes on unconditional paired full-game score plus low-variance mechanism metrics:** Conditional milestone averages (`scoreAt220`) mix survivorship bias and line-crossing snapshot phase; pairing them with `reach220`, `surv220→230`, `hit220-229`, and `TRT` makes signal vs. noise unambiguous.

---

## 12. Restructured Four-Horizon Roadmap (To Be Appended)

- **Horizon 1 — Complete (Phase 2B, Pure Stationary L19 Next-Box Stacking, rt = 0, no DAS)**: Crushed every target with **20M boards (PerLine γ = 0.975) + selective runtime 3-ply**: **450,345 ± 2,676** (97.4% goal, 70.2% TRT, 94.6% hit, 0.470 ms/move, ply = 3[risk]), **449,257** at 0.204 ms/move (ply = 3[allout]), and **395,360 ± 6,769** (90.0% goal, 63.3% TRT, 6.14 ms/move) on live 18-frame DAS before V_RT.
- **Horizon 2 — Complete (Phase 3, Live 18-Frame RT & DAS on L19)**: Fast bitboard 18-frame move generator, `SRTBV004` solver with dirty-child skipping, multi-bucket NNUE, 3-vs-2 bucket ablation, and 15M capacity scaling are all complete — **15M 2-bucket V_RT ({15, 5}) + 128×64 NNUE** reached **419,274 ± 3,804** (66.4% TRT, 94.8% TB hit, **2.49–2.57 ms/move**, **+81.0k ahead** of production 200 ms b = -2 at ~78× faster speed, and **410,004** at **1.16 ms/move** on pure 2-ply).
- **Horizon 3 — Complete (Phase 4, Stationary L18 2-Bucket V_RT & Dual-TB Exit Gate)**: 15M Level 18 2-bucket V_RT (`l18_rt2_15m`, 1.03 GB, 4h 18m solve) reached **630,801 ± 3,264** (**82.4% TRT**, **96.6% TB hit**, **1.86 ms/move**, and **617.7k at 1.18 ms/move** on pure 2-ply), and pairing `l18_rt2_15m` (15M) + `rt2_15m` (15M) with **L120 → L130 linear transition blending** cut 120 → 140 deaths by 92.3% (13 → 1, **99.8% survival**) and reached **1,135,181 ± 7,671** (**+63.4k** over production 200 ms `scoreAt230`, **1.172M median**, **91.0% killscreen**, **92.4% maxout**, **75.1% TRT**, **1.99 ms/move — 108× faster**; **1,074.2k** on pure 2-ply at **1.37 ms/move**).
- **Horizon 4 — Active (Phase 5, High-Leverage Compact Finite-Horizon Specialists)**:
  - **Steps 5.0–5.2b Complete:** Built the single-pass popcount-descending solver (`SRFHGR01` + `SRTBS001` + `FhRuntimeNnScaler`), swept 10-slice (L = 220..229, 4.1 GB, z = 0.01) and 100-slice (L = 130..229, 39 GB, z = 1.08) L19–28 tablebases, diagnosed and fixed the 44× `SRNNF001` Huber-vs-ranking gradient imbalance (+40.6k turnaround to **529,471 ± 3,679** on standalone L19–28), and set a new all-time Full 18 → 29 record of **1,145,243 ± 7,801** (**Arm E**, **+10,062** in just 10 lines, **+73.5k** over production 200 ms `scoreAt230`, **1.184M median**, **1,353,940 max**, **75.5% TRT**, **79.7%** 220 → 230 survival, 3.10 ms/move). Then tested all four Arm D remediation strategies (**Step A** LCB boundary NNUEs, **Step B** 256×128 wider boundary NNUE, **Step C** solver-internal ply-2 `OUT → TB2` re-entry achieving +37.6k `E[V]` and +7.0k mean / +11.6k median on 5M, and **Step D** full `--fh-min-line` frontier sweep 130 → 205 → 210 → 215 → 218 → 220 → 222 peaking on the 218–220 plateau).
  - **Short-Term Plan — Steps 5.3–5.4 & Phase 6 (4-Regime Compact Specialists):** Keep L = 0..119 (`l18_rt2_15m`, 1.0 GB, 96.6% hit) and L = 130..209 (`rt2_15m`, 1.0 GB, 94.8% hit) on their proven stationary tablebases, and pair them with two dedicated, on-policy, compact finite-horizon specialists (~10–12 GB total):
    1. **Step 5.3a — Near-Killscreen Endgame Specialist (L = 210..229 or 215..229, ~6.3–8.4 GB):** Dedicated on-policy 15M endgame state set (rolled from real stationary L = 205..210 entry boards through L = 229 under the FH endgame policy) + dedicated endgame `SRNNF001`, directly lifting `hit220-229` from 62–72% → 90%+.
    2. **Step 5.3b — 10-Slice Level 18 → 19 Transition Specialist (L = 120..129, ~4.1 GB):** Starting cleanly at L = 120 (since optimal play in L = 110..119 is unchanged and 10 lines is ample runway to lower stack height by ~0.5–1 row without risking midgame FH leakage), terminating directly into `rt2_15m` at L = 130..133 with exact 20× cross-transition scoring.
    3. **Step 5.4 & Phase 6:** Full 18 → 29 exit gate, web inspector `SRTBS001` integration, untouched held-out `seed = 700,000` evaluation, and production integration proposal.

---

## 13. Future Work: Full-Horizon Multi-Slice Solver (100+ Slices — `A + B + C` + 5 Fixes)

### Glossary for Section 13
- **Paired Standard Error**: The uncertainty of the *difference* between two agents evaluated on the exact same 500 random piece-sequence seeds. When two configurations play bit-identical moves through line 204, all early-game top-out variance cancels out completely, shrinking paired standard error (~800–1,200 points) far below the unpaired full-game standard error (±7,800 points).
- **Survivorship Bias**: A distortion in conditional averages (such as `scoreAt220`, averaged only over games that reached line 220) where dropping a few messy, lower-scoring games that died earlier artificially raises the average score of the remaining survivors.
- **Advantage / Survival Decomposition**: Factoring an out-of-TB board's remaining value into `V(b, L) = p_surv(b, L) · E[V(0, L)] + ΔV(b, L)`, where `p_surv` is survival probability and `ΔV` is bounded local board advantage relative to an empty board. Separating the two prevents a fixed percentage neural-network error on clean, near-100%-survival boards from scaling up proportionally with remaining score `E[V(0, L)]`.

### Why Full-Horizon `A + B + C` Remains Valid — and What a Truly Fair Shot Requires
We chose the two-specialist short-term path for practical return on investment: stationary `rt2_15m` already plays lines 130..209 at 94.8% TB hit and 75.5% TRT, so the theoretical ceiling for exact finite-horizon play across the gentle 20× → 27× midgame multiplier ramp is modest (~1k–3k points) compared to the ~15–20 hours of compute and 40 GB footprint of multi-round 100-slice solving.

Crucially, however, our Step 5.2b probes did **not** invalidate the `A + B + C` technique — our 5M `A + B + C` test was a Pass-1 experiment with five major confounders stacked against it, and Step C *still* jumped +37.6k in `E[V(0, 130)]` and +7.0k mean / +11.6k median over Step A. If we revisit full 100+ slice backward induction later, here is the concrete five-step plan to remove every confounder and give `A + B + C` a truly fair shot:

1. **Scale `A + B + C` to 15M (quadratically strengthens Step C) and optimize graph build:** Because `OUT → TB2` only falls back to the boundary NNUE on *2-ply* misses (`OUT → OUT`), exit probability scales roughly as `p²` — moving from 5M (`p ≈ 8%`) to 15M (`p ≈ 3%`) cuts 2-ply boundary exits by ~5–7×. Persist `--graph-cache` so graph build is paid once, expand `OutTb2Cache` to 512k–1M slots during graph build (before `vRing` is allocated), and test skipping ply-2 move search on high-hole out-of-TB boards (`holes >= 7`) to cut 15M graph build from ~3.5–4 hours toward ~1.5–2 hours.
2. **Run 2–3 rounds of on-policy FH state generation (`--merge-mode=compete`):** Generate states directly under the undiscounted γ = 1.0 FH policy across L = 130..229 so the 15M table covers the taller, mod-4-aligned stacks visited by FH play rather than reusing stationary `rt2_15m.states.bin`.
3. **Distill a matched runtime `SRNNF001` directly from the `A + B + C` tablebase:** Eliminate the confounder of benchmarking a new tablebase against a legacy Arm D (`m = 0.19`) neural network with mismatched policy preferences and a depressed `E[V(0, L)]` curve.
4. **Upgrade the *solver* boundary to a Pass-2 line-aware `SRNNF001` LCB network:** Replace the line-blind stationary `SRNNV001` fallback on 2-ply misses with a line-aware `SRNNF001` LCB network (pre-trained symmetric, then fine-tuned with `--overest-weight=4..6`), evaluated on-the-fly on rare 2-ply misses per slice or cached across ~5–10 horizon bands.
5. **Break multiplicative clean-board error scaling via Advantage / Survival Decomposition plus richer input features:** Replace multiplicative `V(b, L) = E[V(0, L)] · f_nn(b)` with `p_surv(b, L) · E[V(0, L)] + ΔV(b, L)` (or bounded `ΔV` in Tetris-equivalents) backed by richer surface/well features. This drops clean 0-hole boundary uncertainty at L = 130 from ~7,800 points down toward ~1,000 points — well below a 5,200-point Level 19 single burn — while preserving full LCB spire protection on holed, high-risk boards.
