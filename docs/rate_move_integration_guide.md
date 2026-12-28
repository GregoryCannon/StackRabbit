# `RATE_MOVE` Integration Guide

Quick migration guide for clients upgrading from the legacy C++ `RATE_MOVE` API to the `leafValue_1` engine for real-time accuracy analysis. Full wire spec: [engine_endpoints.md](engine_endpoints.md).

---

## 1. Key Changes

- **Breaking pipe change:** `playoutCount | playoutLength | pruningBreadth` are replaced by `expectimaxDepth | stageBreadths | timeBudgetMs`.
- **New `STANDARD`/`DIG` outputs:** Scores are now in Tetris-equivalents (Teq), plus explicit `survivalChance` (0–1) and `advantageTeq` fields.
- **`LINEOUT` fallback:** Slow killscreen regimes (`max5TapHeight < 4`, e.g., 10 Hz L29) stay on legacy eval points and omit `*Survival*` / `*Advantage*`.
- **Self-contained binary:** `leafValue_1` weights are compiled into C++ ([leaf_value_1_weights.hpp](../src/data/leaf_value_1_weights.hpp)); no external weight files to deploy.
- **Strict validation:** Every pipe slot is validated; errors return plain text starting with `"Error:"`.

---

## 2. Request Format

`RATE_MOVE` requires **both** boards (`board1` before, `board2` after) plus 10 `|`-delimited slots (trailing `|` required):

```text
<board1_200>|<board2_200>|level|lines|currentPiece|nextPiece|inputFrameTimeline|expectimaxDepth|stageBreadths|timeBudgetMs|aggressionLevel|dasCharge|
```

Changed slots (slots 0–4, 8, and 9 are unchanged):

| Slot | Old | New | Valid Values |
|---|---|---|---|
| 5 | `playoutCount` | `expectimaxDepth` | Integer `0..4` (`0` = static eval, `1..4` = expectimax depth) |
| 6 | `playoutLength` | `stageBreadths` | Empty `""` for defaults (`[12, 4, 2, 2]` 1T), or e.g. `12x4` (length = `expectimaxDepth`, non-increasing, caps `{64, 16, 8, 4}`, empty if depth is 0) |
| 7 | `pruningBreadth` | `timeBudgetMs` | Empty `""` for fixed depth, or `1..600000` ms (**0 rejected**, requires depth ≥ 1); splits 50/50 between NNB and NB |

Examples:

```text
# Recommended (fixed depth 2, deterministic, Next-Box):
<b1>|<b2>|19|40|0|1|X..|2|||safe|-1|

# Hardware-adaptive (depth 4 capped at 160 ms):
<b1>|<b2>|19|40|0|1|X..|4||160|safe|-1|

# No-Next-Box (nextPiece = -1):
<b1>|<b2>|18|0|0|-1|X..|2|||safe|-1|
```

In `LINEOUT` mode, `expectimaxDepth` 0–4 maps to legacy playout tiers `0×0`, `49×2`, `49×4`, `300×6`, `600×6` (or `49×6` if `timeBudgetMs` is set).

**Entry points:** `mainProcess(pipe, RATE_MOVE)` in C++ or `Module.rateMove(pipe)` in WASM (`-msimd128`). Note that `live_game_server.cpp` does not expose a `/rate-move` HTTP route.

---

## 3. Response Format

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

- `*AfterAdjustment` keys are omitted when `nextPiece == -1`.
- `*Survival*` and `*Advantage*` keys are omitted in `LINEOUT`. Detect mode with `typeof res.playerSurvivalNoAdjustment === "number"`.
- Always check `out.startsWith("Error:")` before `JSON.parse()`.
- The engine forces the player's move (and top 2 NB siblings) to the same deepest stage as `bestMove`, so `best - player` has no stage-shift bias.

---

## 4. Real-Time Latency (1T WASM, Apple Silicon)

| Config | Typical Latency (NB + NNB) | Use Case |
|---|---|---|
| `expectimaxDepth = 0` | ~6 ms | Instant feedback |
| `expectimaxDepth = 1` | ~18 ms | Lowest-latency 1-ply |
| **`expectimaxDepth = 2`** *(default)* | **~41 ms** | Deterministic real-time accuracy |
| `expectimaxDepth = 3` | ~152 ms | Deeper real-time grading |
| `expectimaxDepth = 4`, `timeBudgetMs = 160` | ~87 ms | Hardware-adaptive |
| `expectimaxDepth = 4`, fixed | ~741 ms | Offline replay analysis |

---

## 5. Computing Accuracy (Teq Mode)

1 Teq = 1200 × (level + 1) points. Combined score is $V = \text{immediateReward} + \max(0,\; \lambda \cdot S + A_{\text{leaf}})$, where $\lambda$ is the death price (`safe` / `aggro` / `hyper`):

- **NB (all levels):** 9.45 / 7.00 / 4.90
- **NNB L18:** 33.75 / 25.00 / 17.50
- **NNB L19+:** 18.90 / 14.00 / 9.80

```js
const lossNoAdj = Math.max(0, res.bestMoveNoAdjustment - res.playerMoveNoAdjustment);
const hasNb = typeof res.playerMoveAfterAdjustment === "number";
const lossAfterAdj = hasNb
  ? Math.max(0, res.bestMoveAfterAdjustment - res.playerMoveAfterAdjustment)
  : Infinity;
const lossTeq = hasNb ? Math.min(lossNoAdj, lossAfterAdj) : lossNoAdj;
const accuracyPct = 100 * Math.exp(-lossTeq / 0.50); // 0 -> 100%, 0.10 -> 82%, 0.30 -> 55%, 0.75 -> 22%
```

| Grade | `lossTeq` |
|---|---|
| Best | ≤ 0.02 |
| Good | 0.02 – 0.10 |
| Inaccuracy | 0.10 – 0.30 |
| Mistake | 0.30 – 0.75 |
| Blunder | > 0.75 |

For coaching tags, compare `bestSurvival - playerSurvival` (risk) and `bestAdvantage - playerAdvantage` (burn/efficiency).

**Three traps to avoid:**
1. **Do not divide `player / best`:** the $\lambda \cdot S$ offset makes even blunders look like 90%+.
2. **Do not divide `lossTeq` by $\lambda$:** `advantageTeq` is already in exact Teq. To grade independently of `aggressionLevel`, compute `Math.max(0, lambdaGrade * (bestS - playerS) + (bestA - playerA))`.
3. **Do not compare raw `*NoAdjustment` vs. `*AfterAdjustment` scores:** they use different $\lambda$ values.

---

## 6. Migration Checklist

- [ ] Replace `playoutCount|playoutLength|pruningBreadth` with `expectimaxDepth|stageBreadths|timeBudgetMs` (`2|||` default).
- [ ] Check `"Error:"` prefix before parsing JSON.
- [ ] Gate Teq accuracy logic on `typeof res.playerSurvivalNoAdjustment === "number"` (legacy fallback for `LINEOUT`).
- [ ] Remove any `level == 28 → level = 27, lines -= 10` hotfix (the engine models the 230-line transition natively).
- [ ] Smoke-test L18 NB, L18 NNB (`nextPiece = -1`), and L29 10 Hz (`X.....`).
