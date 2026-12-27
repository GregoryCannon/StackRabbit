# TetrisTrainer Migration Handoff: Distilled `leafValue_1` Engine & Parameter Hard-Fork

Handoff guide for updating [TetrisTrainer](https://github.com/GregoryCannon/TetrisTrainer) to the new StackRabbit WASM engine (`leafValue_1` neural leaf evaluator + exact deduplicated expectimax + hard-forked search parameters). See [shared_glossary.md](shared_glossary.md) for common NES Tetris and evaluation terminology, and [engine_endpoints.md](engine_endpoints.md) for the authoritative C++ pipe wire specification.

---

## 1. Executive Summary of What Changed

StackRabbit's production engine underwent two coordinated changes:

1. **New Search & Evaluation Engine (`STANDARD` and `DIG` modes):**
   - Replaces legacy heuristic `fastEval` + Monte Carlo random playouts with an embedded 400 KB dual-head MLP (`leafValue_1`) and **exact, zero-variance deduplicated expectimax** over the NES piece transition distribution.
   - Outputs are now **physically calibrated** instead of arbitrary heuristic points: every evaluated move reports both a **survival probability** (`survivalChance` in 0–1) and an **expected Tetris-equivalent advantage** (`advantageTeq`, in `Teq`), combined into a Teq-scaled `playoutScore`.
   - **`LINEOUT` isolation:** Slow-input killscreen regimes (`max5TapHeight < 4`, e.g., 10 Hz tapping on level 29) remain on the legacy `fastEval` + playout path. In `LINEOUT` mode, `survivalChance` and `advantageTeq` are **omitted** from JSON responses and scores remain in legacy eval points.
   - `SHOULD_PLAY_PERFECT` has been removed from the engine.

2. **Hard-Forked Search Parameters (Breaking Wire & Worker Change):**
   - Retired: `playoutCount`, `playoutLength`, `pruningBreadth`.
   - Replaced with:
     - `expectimaxDepth` (mandatory integer `0..4`)
     - `stageBreadths` (optional per-stage pruning widths; omit for calibrated defaults)
     - `timeBudgetMs` (optional positive millisecond deadline; omit for fixed depth; **`0` is rejected**)
   - [wasmRabbit-worker.js](../src/wasm/sample_client/wasmRabbit-worker.js) now **throws an explicit error** if a caller passes any of the retired keys (`playoutCount`, `playoutLength`, `pruningBreadth`), so silent misconfigurations fail loudly during migration.

---

## 2. Syncing WASM Artifacts & Browser Requirements

From the StackRabbit repository root, build and copy the compiled WASM files into TetrisTrainer:

```bash
npm run wasm_build_trainer
```

This runs:
- `em++ -O3 -std=c++17 -msimd128 src/backend/wasm.cpp --bind -lembind -g0 -o compiledWasmRabbit.js -sALLOW_MEMORY_GROWTH=1 -sINITIAL_MEMORY=64MB -sMAXIMUM_MEMORY=2GB`
- Copies `compiledWasmRabbit.js` (~29 KB) and `compiledWasmRabbit.wasm` (~11 MB) to `TetrisTrainer/docs/wasm/`.

**Notes for the TetrisTrainer agent:**
- **Worker glue sync:** Compare TetrisTrainer's copy of `wasmRabbit-worker.js` against StackRabbit's canonical [src/wasm/sample_client/wasmRabbit-worker.js](../src/wasm/sample_client/wasmRabbit-worker.js) and port all parameter-encoding and validation updates.
- **WASM SIMD128:** The binary is compiled with `-msimd128` for fast MLP inference (supported in Chrome 91+, Firefox 89+, Safari 16.4+, Edge 91+). No SharedArrayBuffer / COOP / COEP headers are required because the WASM build is single-threaded.
- **Memory & binary size:** Initial WASM memory is 64 MB (`ALLOW_MEMORY_GROWTH=1`), and the `.wasm` artifact is ~11 MB uncompressed (compresses significantly with Brotli/gzip on GitHub Pages / CDNs).
- **Exported Embind functions (unchanged names):** `getLockValueLookup`, `getMove`, `getTopMoves`, `getTopMovesHybrid`, `rateMove`, `precomputeJson`, `bfsMoveSearch`.

---

## 3. Breaking Changes: Search Parameters & Wire Format

### 3.1 Parameter Migration Table

| Legacy JS / Wire Field | Status | New JS / Wire Field | Valid Values & Behavior |
|---|---|---|---|
| `playoutLength` | **Retired (throws)** | `expectimaxDepth` | Mandatory integer `0..4` (worker defaults to `2` if omitted). `0` = Stage-0 `leafValue_1` only; `1..4` = 1-ply to 4-ply exact deduplicated expectimax. |
| `pruningBreadth` | **Retired (throws)** | `stageBreadths` | **Optional** (omit / `null` / `""` for calibrated defaults `[12, 4, 2, 2]` on 1T WASM). When passed as a JS array (e.g., `[12, 4, 2]`) or wire string (`"12x4x2"`), length **must equal `expectimaxDepth`**, values must be non-increasing positive integers within per-stage caps `{64, 16, 8, 4}`, and must be omitted or `[]` when `expectimaxDepth === 0`. |
| `playoutCount` | **Retired (throws)** | `timeBudgetMs` | **Optional** (omit / `null` / `""` for fixed-depth mode). When provided, must be a positive integer `1..600000` (**`0` is rejected**) and requires `expectimaxDepth >= 1`. Enables iterative-deepening deadline mode capped at `expectimaxDepth`. |

### 3.2 Exact C++ Pipe Wire Format

If TetrisTrainer builds pipe strings directly anywhere (outside `wasmRabbit-worker.js`), the exact slot order is:

```text
[board1 (200 chars 0/1)] | [optional board2 (200 chars 0/1)] | level | lines |
currentPieceIdx | nextPieceIdx | inputFrameTimeline | expectimaxDepth |
stageBreadths | timeBudgetMs | aggressionLevel | dasCharge | [reactionTime (PRECOMPUTE only)] |
```

- Every slot is strictly validated by `main.cpp` (overflow-safe integer parsing, no silent `atoi` fallback to `0`).
- `stageBreadths` and `timeBudgetMs` are empty-capable slots (e.g., `...|2|||safe|-1|` means `expectimaxDepth = 2`, default breadths, fixed depth with no deadline).
- Do not include `|` inside any field value; `wasmRabbit-worker.js` rejects `|` injection upfront.

### 3.3 How `LINEOUT` Maps `expectimaxDepth`

When the engine enters `LINEOUT` mode (`max5TapHeight < 4`), `expectimaxDepth` automatically maps to legacy playout tiers:

| `expectimaxDepth` | Legacy `LINEOUT` Playout Tier |
|---|---|
| `0` | Eval-only (`0 × 0`, returns valid non-empty move list) |
| `1` | `49 × 2` |
| `2` | `49 × 4` |
| `3` | `300 × 6` |
| `4` | `600 × 6` |

If `stageBreadths` is provided, `stageBreadths[0]` sets the legacy candidate breadth (default 12). If `timeBudgetMs` is set, `getLockValueLookup` and `precomputeJson` use timed tournament mode at playout length 6, while `getMove`/`getTopMoves`/`rateMove` run a bounded `49 × 6` legacy search.

### 3.4 Recommended Presets & Measured 1T WASM Latency

Measured directly against `compiledWasmRabbit.wasm` (`-msimd128`, Node/V8 on Apple Silicon; slower x86/mobile browsers will be ~1.5–2.5× slower):

#### Move List (`getTopMoves` / `getTopMovesHybrid`)

Because `getTopMoves` returns 8 Default Moves while default 1T `stageBreadths` is `[12, 4, 2, 2]`, ranks #5–#8 stay at Stage 1 under defaults at Depth 2. Passing **`stageBreadths: [12, 8]`** at Depth 2 costs only **~+11 ms** (~32 ms vs. ~21 ms) and evaluates all 8 returned moves apples-to-apples at Stage 2 with zero `stageShift` distortion and full 2-ply previews:

| Preset Label | `expectimaxDepth` | Recommended `stageBreadths` | `timeBudgetMs` | Measured 1T WASM (`getTopMoves` NB) | Notes |
|---|---|---|---|---:|---|
| **Instant (Depth 0)** | `0` | omit | omit | ~3 ms | Pure `leafValue_1` static evaluation; great for scrubbing/drawing. |
| **Fast (Depth 1)** | `1` | omit (`[12]`) | omit | ~9 ms | 1-ply exact expectation over 7 next pieces. |
| **Standard (Depth 2)** *(recommended default)* | `2` | **`[12, 8]`** (or omit for `[12, 4]`) | omit | ~32 ms (`[12, 8]`) / ~21 ms (`[12, 4]`) | `[12, 8]` evaluates all 8 moves at Stage 2 with no `stageShift` between #4 and #5. |
| **Deep (Depth 3)** | `3` | omit (`[12, 4, 2]`) or `[16, 8, 8]` | omit | ~44 ms (`[12, 4, 2]`) / ~135 ms (`[16, 8, 8]`) | Omit for snappy speed; `[16, 8, 8]` gives uniform Stage 3 across all 8 moves. |
| **Max (Depth 4)** | `4` | **`[12, 8, 4, 2]`** | omit | ~265 ms (`getTopMoves`) / ~564 ms (`Hybrid`) | Wider `[12, 8, 4, 2]` costs only ~+27 ms over `[12, 4, 2, 2]` in 1T WASM, eliminating the Stage-2/Stage-1 cliff across all 8 moves while keeping top 2 at Stage 4 and #3–#4 at Stage 3. |

#### Adjustment Path (`precomputeJson`)

In 1T WASM, `precomputeJson` runs all 7 next-piece lookups sequentially. **Replace Thinking Time (`1s / 3s / 10s`) with deterministic fixed-depth + fixed-`stageBreadths` presets** (omit `timeBudgetMs` in `STANDARD`/`DIG`):
- Timed budgets like `1000 ms` at `expectimaxDepth: 4` can cause different next pieces to stop at different stages (`Stage 3` vs. `Stage 4`), introducing non-uniform `stageShift` offsets and machine-dependent results.
- Even **max Stage 2–4 widths `[32, 16, 8, 4]` at Depth 4** (`b1 = 32`, engine cap `64`) finish in **3.2–4.3 s** on Apple Silicon WASM (well under 10 s), and wider `b3`/`b4` prevents the winning phantom's #3–#4 adjustments on tall boards from being stage-shifted below Stage 4's floor.
- Only pass `timeBudgetMs` if you want an optional safety cap on very slow mobile devices or timed tournament scaling in `LINEOUT`.

| Adjustment Path Tier | `expectimaxDepth` | Recommended `stageBreadths` | `timeBudgetMs` | Measured 1T WASM (L19 DAS, jagged / tall) | Notes |
|---|---|---|---|---:|---|
| **Fast (~1 s)** | `3` | **`[24, 8, 4]`** | omit | 0.65 s / 0.78 s | Uniform Stage 3 across all 7 pieces; avoids Stage-4 truncation on #3–#4 adjustments. |
| **Medium (~2–3 s)** | `4` | **`[16, 6, 3, 2]`** or **`[24, 10, 4, 2]`** | omit | 1.47–1.66 s / 2.06–2.35 s | Uniform Stage 4 with solid adjustment width. |
| **Deep / Max (~3–5 s)** | `4` | **`[32, 16, 8, 4]`** | omit | 3.17 s / 4.31 s | Saturates max Stage 2–4 caps (`16, 8, 4`) with `b1 = 32` (engine `b1` cap is `64`). |

#### Auto-Pause Move Rating (`rateMove`)

`rateMove` runs both No-Next-Box (D1) and Next-Box (D2), forcing the player's move (and top 2 NB siblings) to the same deepest stage as `bestMove` so `player` vs. `best` is always apples-to-apples (`stageShift == 0`). Measured 1T WASM timings: `d=2` ~41 ms, `d=3` ~152 ms, `d=4` ~741 ms, and **`d=4` + `timeBudgetMs: 160`** ~87 ms (completing Stage 3 NNB + Stage 2 NB cleanly within the 50/50 deadline split while adapting automatically on slower hardware).

> [!IMPORTANT]
> **`rateMove` and `getTopMovesHybrid` run two searches** (No-Next-Box + Next-Box), so fixed-depth calls take ~2× single-search time. When `timeBudgetMs` is supplied, the engine automatically splits remaining wall-clock time 50/50 between NNB and NB (rolling any unused NNB time over into NB).

### 3.5 `localStorage` / Saved Settings Migration Gotcha

If TetrisTrainer persists user settings (or URL query parameters) containing legacy `playoutCount`, `playoutLength`, or `pruningBreadth`:
- Strip those keys before calling the worker RPC so returning users do not hit `wasmRabbit-worker.js`'s retired-key error.
- Optionally map old saved `playoutLength` values once on load (e.g., `0 → 0`, `1–2 → 1`, `3–4 → 2`, `5–6 → 3`, `7+ → 4`) and drop `playoutCount`/`pruningBreadth`.

---

## 4. Response Schema Changes

### 4.1 `getTopMoves` and `getTopMovesHybrid`

Each element in the returned move array (`getTopMoves`) — and inside both `noNextBox` and `nextBox` arrays (`getTopMovesHybrid`) — has this shape in **`STANDARD`/`DIG` mode**:

```json
{
  "firstPlacement": [0, -4, 18],
  "secondPlacement": [1, 4, 20],
  "playoutScore": 9.8142,
  "shallowEvalScore": 9.7510,
  "survivalChance": 0.9912,
  "advantageTeq": 0.4474,
  "resultingBoard": "...",
  "evalExplanation": "S=99.12%;A=+0.447Teq;rew=+0.000Teq;lambda=9.45",
  "isPlayerMove": true,
  "playout1": { "pieceSequence": "...", "placements": [...], "resultingBoard": "...", "score": 9.8210 },
  "playout2": { ... },
  "playout3": { ... },
  "playout4": { ... },
  "playout5": { ... },
  "playout6": { ... },
  "playout7": { ... }
}
```

Key differences vs. the previous engine:
- **New fields (`STANDARD`/`DIG` only):**
  - `survivalChance`: calibrated survival probability `S` in `[0, 1]` (4 decimal places).
  - `advantageTeq`: calibrated expected advantage `A` in Tetrises (`Teq`), including immediate line-clear reward from this move (4 decimal places).
- **Mode detection:** In `LINEOUT` mode, `survivalChance` and `advantageTeq` are **omitted** (`move.survivalChance === undefined`), and `playoutScore`/`shallowEvalScore` revert to legacy eval points (2 decimal places). Use `const isLeafTeqMode = typeof move.survivalChance === "number";` to choose units and formatting cleanly.
- **`evalExplanation`:** Formatted as `S=99.12%;A=+0.447Teq;rew=+0.000Teq;lambda=9.45` in `STANDARD`/`DIG`, and legacy factor strings in `LINEOUT`.
- **`playout1`..`playout7`:** Greedy `leafValue_1` preview continuations up to `evaluatedStage` plies (0 plies when `expectimaxDepth === 0` or if a tight `timeBudgetMs` deadline expired during Stage 0), with `score` in Teq (4 decimals).

### 4.2 `rateMove`

In **`STANDARD`/`DIG` mode**, `rateMove` returns:

```json
{
  "playerMoveNoAdjustment": 33.4120,
  "bestMoveNoAdjustment": 33.8950,
  "playerSurvivalNoAdjustment": 0.9885,
  "bestSurvivalNoAdjustment": 0.9960,
  "playerAdvantageNoAdjustment": 0.0501,
  "bestAdvantageNoAdjustment": 0.2800,
  "playerMoveAfterAdjustment": 9.3105,
  "bestMoveAfterAdjustment": 9.7640,
  "playerSurvivalAfterAdjustment": 0.9852,
  "bestSurvivalAfterAdjustment": 0.9958,
  "playerAdvantageAfterAdjustment": 0.0004,
  "bestAdvantageAfterAdjustment": 0.3537
}
```

- The `*AfterAdjustment` keys are only present when `nextPiece` is provided (same as before).
- The 4 (NNB) or 8 (NB) `*Survival*` and `*Advantage*` keys are present in `STANDARD`/`DIG` and **omitted in `LINEOUT`**.
- Use `const isLeafTeqMode = typeof res.playerSurvivalNoAdjustment === "number";` to switch between Teq grading/formatting and legacy `LINEOUT` grading/formatting.

### 4.3 `precomputeJson` and `getLockValueLookup`

- `precomputeJson` emits a top-level boolean **`"useTeqUnits": true | false`** (on normal, `noLegalMoves: true`, and cancelled responses) so Adjustment Path can detect `Teq` vs. legacy `LINEOUT` points directly without re-implementing `max5TapHeight < 4` in JS.
- When `useTeqUnits` is `true` (`STANDARD`/`DIG`), `precomputeJson` also exposes calibrated **`(S, A)` decompositions** directly on every phantom (`phantoms[]` and `bestNoAdj`) and every `byPiece[p]` entry:

```json
{
  "noLegalMoves": false,
  "reactionTime": 18,
  "useDas": true,
  "usedNoNextBoxPath": false,
  "useTeqUnits": true,
  "totalPhantoms": 12,
  "bestNoAdj": { ... },
  "phantoms": [
    {
      "phantomIndex": 0,
      "isWinner": true,
      "weightedAvg": 7.1693,
      "noAdjWeightedAvg": 7.1540,
      "survivalChance": 0.9926,
      "advantageTeq": 0.2213,
      "noAdjSurvivalChance": 0.9925,
      "noAdjAdvantageTeq": 0.2063,
      "midair": { ... },
      "default": { ... },
      "byPiece": {
        "I": {
          "key": "0|4|16",
          "rot": 0,
          "x": 4,
          "y": 16,
          "isContinue": false,
          "totalValue": 7.3902,
          "rawLockValue": 7.3902,
          "dasPenalty": 0.0000,
          "inputCost": 0.0000,
          "survivalChance": 0.9982,
          "advantageTeq": 0.4031,
          "dasChargeAfter": 15,
          "dasBucket": "full",
          "linesCleared": 0,
          "inputSequence": "..."
        }
      }
    }
  ]
}
```

- **How `(S, A)` handles DAS penalties & input cost:**
  - In DAS mode, `partialPenalty` and `minPenalty` are decomposed into `(ΔS, ΔA)` directly from the same `leafValue_1` `(S, A)` neural network (with third-piece DAS penalties folded into `ΔA`).
  - `inputCost` (scaled in Teq) is added directly into `advantageTeq`.
  - Per-piece `survivalChance` is clamped to `[0, 1]`, and each phantom's `survivalChance`, `advantageTeq`, `noAdjSurvivalChance`, and `noAdjAdvantageTeq` are NES-transition-weighted averages over the 7 next pieces (`noAdjSurvivalChance` and `noAdjAdvantageTeq` are `null` when `noAdjWeightedAvg` is `null`, e.g., at `reactionTime === 0`).
- **In `LINEOUT` mode (`useTeqUnits: false`):** All value fields remain in legacy eval points (2 decimals), and `survivalChance` / `advantageTeq` / `noAdjSurvivalChance` / `noAdjAdvantageTeq` are **omitted**.
- `getLockValueLookup` JSON structure is unchanged (4-decimal Teq in `STANDARD`/`DIG`, 2-decimal legacy points in `LINEOUT`).

### 4.4 `getMove` and `bfsMoveSearch`

- Unchanged output formats (`[rot, xOffset, yOffset]` and BFS move JSON).

### 4.5 Legacy Level 28 Hotfix Removal

- **Remove** TetrisTrainer's legacy `level == 28 → level = 27, lines -= 10` rewrite for valid 18- and 19-start games (`lines` in `220..229`). The new engine explicitly models `lineoutAt29` and the 230-line transition (zero line opportunity cost past line 230 with clean `{S = 1.0, A = 0.0}` terminal handling on slow inputs, and native Level 29 killscreen evaluation on 20–30 Hz inputs). Keeping the hotfix hides the 230-line transition and degrades Level 28 recommendations.
- **One editor caveat:** Only guard against synthetic custom-editor states where `level == 28` and `lines >= 230` (impossible in real 18/19-start games, where Level 28 is always lines `220..229`), because `lineoutAt29 && state.lines >= 230` treats any post-230 board as already past the lineout transition.

---

## 5. Exact Score Semantics (What Every Number Means)

Understanding the exact math avoids the biggest pitfalls when designing UI displays and grading rubrics:

### 5.1 What is `Teq` (Tetris-equivalent)?

One `Teq` equals the NES point value of **1 Tetris (4 lines) at the current starting level**:

$$\text{1 Teq} = 1200 \times (\text{level} + 1) \text{ NES points}$$

(22,800 points on level 18; 24,000 points on level 19; 36,000 points on level 29).

Immediate line clears on a move are scored **net of line opportunity cost** (since every line cleared consumes lines toward the level 29 transition):

$$\text{clearRewardTeq} = \frac{\text{NESClearPoints}(\text{linesCleared}, \text{postLevel})}{1200 \cdot (\text{rootLevel} + 1)} - \frac{\rho}{4} \cdot \text{opportunityLines}$$

where $\rho \in [0.5534, 0.8507]$ is the equilibrium Tetris-equivalent rate per 4 lines for the player's tap speed (`max5TapHeight`). Practically:
- Clearing a **Tetris** earns roughly `+0.15` to `+0.45 Teq` above equilibrium.
- **Burning a Single** costs roughly `-0.16` to `-0.21 Teq` (you earned 40 pts/level instead of saving that line toward a 1,200-pt Tetris).

### 5.2 What are `survivalChance` (`S`) and `advantageTeq` (`A`)?

- **`survivalChance` (`S` ∈ [0, 1]):** Calibrated probability that optimal play recovers from this board back to a safe, clean low stack before topping out.
  - Note: A clean mid-stack board is typically `99.0%–99.9%`. A dangerous high/holed board may be `85%–95%`. A board on the brink of topping out drops toward `0%–50%`.
- **`advantageTeq` (`A` ∈ ℝ):** Expected Tetris-equivalents gained or lost from this position along the trajectory to recovery (or top-out), **including** any immediate line-clear reward earned on this move.
  - Positive `A` (e.g., `+0.3` to `+1.2 Teq`) means the stack is clean and poised to score Tetrises efficiently.
  - Negative `A` (e.g., `-0.3` to `-1.5 Teq`) means the stack has holes, cover, or height that will cost burns to clean up.

### 5.3 How `playoutScore` (`V`) Combines `S` and `A`

$$V = \text{immediateReward} + \max(0,\; \lambda \cdot S + A_{\text{leaf}})$$

where $A_{\text{leaf}}$ is the post-move leaf advantage and the exposed JSON field is $\text{advantageTeq} = \text{immediateReward} + A_{\text{leaf}}$ (so in normal non-clipped positions where $\lambda \cdot S + A_{\text{leaf}} \ge 0$, $V = \lambda \cdot S + \text{advantageTeq}$). Here $\lambda$ is the **death price** (how many Tetrises avoiding a top-out is worth), determined by `(level, hasNextBox, aggressionLevel)`:

| Regime | `safe` (1.35×) | `aggro` (1.00×) | `hyper` (0.70×) |
|---|---:|---:|---:|
| **Next-Box (`NB`)**, all levels | `9.45` | `7.00` | `4.90` |
| **No-Next-Box (`NNB`)**, level 18 | `33.75` | `25.00` | `17.50` |
| **No-Next-Box (`NNB`)**, level 19+ | `18.90` | `14.00` | `9.80` |

### 5.4 Three Critical Traps to Avoid in the UI

1. **Do NOT display raw `playoutScore` (`9.81`, `33.89`) as an unexplained absolute "board quality score."**
   Because $\lambda \cdot S$ adds a baseline offset of `~lambda` whenever survival is near 100%, a healthy level 18 board has `playoutScore ≈ 9.8` with Next-Box and `≈ 34.0` without Next-Box — and changes when toggling `aggressionLevel` (`safe` vs `aggro` vs `hyper`)! Users will find raw `playoutScore` baffling unless framed properly.
2. **Do NOT compare raw `noNextBox[0].playoutScore` directly against `nextBox[0].playoutScore` in `getTopMovesHybrid` or `rateMove`.**
   Because NNB uses a much larger $\lambda$ (`25` on L18 vs `7` in NB), raw NNB `playoutScore` is numerically larger than NB `playoutScore` even though having the next box is strictly better! Compare **within-list deltas (`ΔV`)** or compare **`survivalChance` and `advantageTeq` directly** (those two share the exact same physical units across NNB and NB).
3. **Stage-monotonicity shift on unpromoted moves:**
   In expectimax, candidates that were pruned at an earlier stage (e.g., Stage 0) receive a small downward shift on `playoutScore` if needed so shallower optimism can never outrank a deeper-stage finalist. Their `survivalChance` and `advantageTeq` values remain unshifted calibrated numbers. This means `playoutScore` is always the authoritative ranking order, while `(S, A)` explains each move's physical meaning.

---

## 6. Recommended UX: How to Communicate Scores to Users

The biggest opportunity of this upgrade is turning StackRabbit's numbers from opaque heuristic points (`-14.2` vs `-18.7`) into **immediately understandable Tetris coaching**.

### 6.1 Move List (`getTopMoves` / `getTopMovesHybrid`)

For each move row in `STANDARD`/`DIG` mode, lead with **relative value loss vs. best move** and **decomposed `(Survival, Advantage)`**:

| Column / Pill | Recommended Display | Example | Formatting Rules |
|---|---|---|---|
| **Score / Diff (Primary)** | Delta vs. top move in Teq | `Best` / `-0.08 Teq` / `-0.62 Teq` | `const loss = bestMove.playoutScore - move.playoutScore;` Display `Best` (or `0.00`) for `#1`, and `-${loss.toFixed(2)} Teq` for others. Clamp tiny negative/zero values (`Math.abs(v) < 0.005`) to `0.00`. |
| **Survival (`S`)** | Percentage | `99.4%` / `94.2%` / `61.0%` | Show 1 decimal normally (`(S * 100).toFixed(1) + "%"`). When `0.999 <= S < 1.0`, show 2 decimals (`99.94%`) or `>99.9%` so near-perfect survival differences remain visible instead of collapsing to `100.0%`. Color hint: green `>= 98%`, amber `90%–98%`, red `< 90%`. |
| **Position / Advantage (`A`)** | Signed Teq | `+0.45 Teq` / `-0.31 Teq` | Signed 2 decimals (`(A >= 0 ? "+" : "") + A.toFixed(2) + " Teq"`). Tells the user whether the board is ahead or behind equilibrium in Tetris-equivalents. |
| **Raw Score (Tooltip / Secondary)** | Combined `playoutScore` + `evalExplanation` | `Combined: 9.81 Teq (λ = 9.45)` | Keep available on hover or in an expandable details drawer for power users and debugging. |

**Optional NES Points helper:** In a `?` info tooltip (or user-toggleable display mode), translate `Teq` into familiar NES score points for the active level:
> *"1.00 Teq = 1 Tetris (22,800 pts at Level 18). Survival % is the chance of recovering to a clean low stack; Advantage is expected Tetrises gained or lost along the way."*

### 6.2 Move Rating & Coaching Feedback (`rateMove`)

When rating a user's move against the engine's best move:

1. **Compute the total loss (`lossTeq`) and its two physical components:**
   ```js
   const lossTeq = Math.max(0, bestScore - playerScore);
   const survivalDropPct = (bestSurvival - playerSurvival) * 100; // positive = player is riskier
   const advantageDropTeq = bestAdvantage - playerAdvantage;      // positive = player is less efficient
   ```
2. **Replace legacy point grading thresholds with calibrated Teq thresholds** (gated on `isLeafTeqMode` so `LINEOUT` keeps legacy thresholds):

   | Grade | `lossTeq` (`best - player`) | Intuition for Players |
   |---|---|---|
   | **Best** | `<= 0.02 Teq` | Effectively optimal (tied within search precision) |
   | **Good / Excellent** | `0.02 – 0.10 Teq` | Within a tenth of a Tetris of optimal |
   | **Inaccuracy** | `0.10 – 0.30 Teq` | Roughly 1 unnecessary burn or minor setup loss |
   | **Mistake** | `0.30 – 0.75 Teq` | Significant burn/dig cost or noticeable survival drop |
   | **Blunder** | `> 0.75 Teq` | Major risk spike or giving up ~1+ Tetris of value |

   *(Note on `λ` asymmetry between NNB and NB: **Do NOT divide `lossTeq` by `λ`**, because `advantageTeq` burn losses are already in exact Teq independent of `λ` — dividing by `λ` would erase efficiency blunders in NNB. The flat thresholds above are intentionally calibrated across regimes: on Level 18 NNB with 130–230 lines left, a 2% survival drop genuinely costs ~15k–20k expected points ≈ 0.65–0.85 Teq, whereas in NB `leafValue_1`'s NNB-trained `S` head overstates NB death risk so `λ_NB = 7.0–9.45` maps it back to real NB Teq. Moreover, TetrisTrainer's `Math.min(lossNoAdj, lossAfterAdj)` automatically picks the lower NB loss whenever the move is viable with the next box. If playtesting ever feels too strict in pure L18 `safe` NNB or you want auto-pause grading independent of `aggressionLevel`, compute the grading loss directly from the exposed fields using a fixed grading `λ` — e.g., `Math.max(0, λ_grade * (bestS - playerS) + (bestA - playerA))` — rather than dividing `lossTeq`.)*

   *(Note on accuracy bars: If TetrisTrainer uses a 0–100% accuracy bar, map `lossTeq` smoothly instead of dividing `playerScore / bestScore` — dividing raw `playoutScore` breaks because of the `lambda` baseline offset. For example, `accuracy = 100 * Math.exp(-lossTeq / 0.50)` maps `0.00 → 100%`, `0.10 → 82%`, `0.30 → 55%`, `0.75 → 22%`, `1.50 → 5%` cleanly across all levels, NB/NNB, and aggression settings.)*

3. **Generate one-line "Why?" coaching tags from `(survivalDropPct, advantageDropTeq)`:**
   Because `S` and `A` are exposed directly, TetrisTrainer can tell the user *why* a mistake was bad:
   - **Risk-driven mistake** (`survivalDropPct >= 1.5` and `advantageDropTeq < 0.20`):
     *"Too risky — lowers survival chance by X.X%."*
   - **Efficiency-driven mistake** (`advantageDropTeq >= 0.20` and `survivalDropPct < 1.5`):
     *"Safe, but inefficient — costs ~X.XX Tetrises in burns or setup."*
   - **Both** (`survivalDropPct >= 1.5` and `advantageDropTeq >= 0.20`):
     *"Costs both safety (-X.X% survival) and efficiency (-X.XX Teq)."*
   - **Too passive / over-burning** (`survivalDropPct < -0.5` and `advantageDropTeq >= 0.25`):
     *"Overly conservative — slightly safer (+X.X% survival), but gives up X.XX Tetrises."*

### 6.3 `LINEOUT` Fallback Display

When `survivalChance === undefined` (i.e., `LINEOUT` mode, triggered when `max5TapHeight < 4`):
- Do **not** label `playoutScore` as `Teq` and do **not** show `NaN%` survival.
- Display a subtle **`Lineout Mode`** badge and fall back to TetrisTrainer's existing legacy point formatting (`playoutScore.toFixed(1)` / legacy `rateMove` thresholds).

---

## 7. Implementation Checklist for the TetrisTrainer Agent

- [ ] **Sync WASM binary & glue:** Run `npm run wasm_build_trainer` in StackRabbit (or copy `compiledWasmRabbit.js` and `compiledWasmRabbit.wasm` into `TetrisTrainer/docs/wasm/`), and sync `wasmRabbit-worker.js` with [src/wasm/sample_client/wasmRabbit-worker.js](../src/wasm/sample_client/wasmRabbit-worker.js).
- [ ] **Remove all retired parameters:** Search the TetrisTrainer codebase for `playoutCount`, `playoutLength`, `pruningBreadth`, and `SHOULD_PLAY_PERFECT`. Replace request args with `expectimaxDepth` (default `2`), optional `stageBreadths`, and optional `timeBudgetMs` (omit for fixed depth; never pass `0`).
- [ ] **Migrate persisted user settings:** Ensure saved `localStorage` configs or URL params containing old `playoutCount`/`playoutLength`/`pruningBreadth` keys are migrated or stripped before calling the worker.
- [ ] **Update Search Settings UI:** Replace legacy Playout Count / Playout Length controls with a single `expectimaxDepth` (`0..4`) selector (with optional advanced `stageBreadths` / `timeBudgetMs` overrides if desired).
- [ ] **Update response types & parsers:** Add optional `survivalChance` and `advantageTeq` to move objects (`getTopMoves` / `getTopMovesHybrid`), `*Survival*` / `*Advantage*` fields to `rateMove` results, and `useTeqUnits` + optional `survivalChance` / `advantageTeq` / `noAdjSurvivalChance` / `noAdjAdvantageTeq` to `precomputeJson` phantoms and `byPiece` entries.
- [ ] **Update Move List UI:** Display `Best` / `-X.XX Teq` delta, `Survival %`, and `Advantage (Teq)` in `STANDARD`/`DIG`, with raw `playoutScore` + `evalExplanation` in tooltip/details and clean fallback in `LINEOUT`.
- [ ] **Update `rateMove` grading & accuracy bars:** Replace legacy eval-point thresholds with Teq-delta thresholds (gated on `typeof res.playerSurvivalNoAdjustment === "number"`), avoid dividing raw `playoutScore` ratios, and optionally surface Risk vs. Efficiency coaching tags.
- [ ] **Audit `getTopMovesHybrid` display:** Ensure NNB and NB raw `playoutScore` values are never compared directly against each other (compare within-list `ΔV` or cross-compare `survivalChance` / `advantageTeq`).
- [ ] **Verify end-to-end in browser:**
  - Level 18 NB & NNB (`getTopMoves`, `getTopMovesHybrid`, `rateMove`, `getMove`) — verify `survivalChance` & `advantageTeq` render cleanly and latencies feel snappy at `expectimaxDepth = 2`.
  - Level 19 DAS (`precomputeJson` if used, plus `getTopMoves`) — verify `dasCharge` works and scores format to Teq.
  - Level 29 10 Hz (`inputFrameTimeline: "X....."`) — verify `LINEOUT` fallback renders cleanly without `NaN` or Teq labels, including at `expectimaxDepth = 0`.
  - Depth 0 (`expectimaxDepth: 0`) — verify instant eval works and `stageBreadths` / `timeBudgetMs` are omitted.
  - Returning-user test — seed old `localStorage` keys (`playoutCount`, `playoutLength`, `pruningBreadth`) and verify the app migrates cleanly without worker errors.
