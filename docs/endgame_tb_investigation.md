# Investigation: Lines 200–220 Endgame Tablebase Regression (Step 5.3f)

- **Date:** December 7, 2026
- **Context:** Step 5.3f of [tetris_20row_tablebase_plan.md](tetris_20row_tablebase_plan.md#L661-L711) and Section 6 of [universal_tb_training_strategy.md](universal_tb_training_strategy.md#L121-L138)
- **Artifacts Analyzed:** Old 210–229 endgame tablebase (`fh_l19_eg_15m_r3.tbs.bin`), New 200–229 Round 1 & Final tablebases (`fh_l19_eg200_r1.tbs.bin`, `fh_l19_eg200_final.tbs.bin`), all 13 intermediate and final neural network checkpoints, and the Round 3 Bellman teacher dataset (`eg200_teacher_r3.srdigt03.bin`).

---

## 1. Glossary

| Term | Plain-English Definition |
|---|---|
| **Tablebase (TB)** | Lookup table storing solved expected remaining scores (in raw game points) for 15 million board states across endgame line counts (`SRTBS001` format). |
| **Neural Network (NN)** | Compact 256×64 network (`SRNNF001` format) trained to predict normalized board values V / E(L) for states outside the 15-million-board TB. |
| **Empty-Board Expected Value, E(L)** | Solved expected remaining score starting from an empty board at line count L before the game terminates at line 230 (e.g., ~187k points at line 200, ~137k at line 210, ~32k at line 229). |
| **Lower Confidence Bound (LCB)** | Pessimistic boundary NN trained with asymmetric Huber loss (`--overest-weight`), which penalizes overestimation harder than underestimation so positive NN errors do not create solver value blowups (spires). |
| **Mean Absolute Error (MAE)** | Average unsigned prediction error \|pred − target\| of an NN on held-out boards, measured either as a fraction of E(L) or in raw game points. |
| **Mod-4 Alignment** | Matching the remaining line count to multiples of 4 below line 229 (aligned lines: **201, 205, 209, 213, 217, 221, 225, 229**) so the player can finish with a final Level 29 (30×, 36,000-point) Tetris from line 229 → 233 without wasting lines on low-scoring burns. |

---

## 2. Executive Summary

Step 5.3f was our first full cold-training run of a finite-horizon endgame TB (lines 200–229, terminal 0.0 at line 230) under the new Universal Strategy — replacing Old 210–229 TB's regime-violating stationary Level 19 solver boundary with same-regime endgame (`SRNNF001`) boundaries starting from a hard zero boundary (V_out = 0).

In aggregate, the new TB + NN pair beat every prior endgame combination by **+3,991 to +4,004 points** on paired 985-game line 200 → 230 shootouts (196,346 ± 1,313 vs. 192,355 ± 1,408) and set a new full-game Level 18 → 29 record. However, breaking the score down by decade exposed a sharp split:

- **Lines 220–230 (Killscreen Approach):** Solidly outperformed all prior combinations by **+4,075 to +5,239 unconditional points**, lifting 220 → 230 survival from 74.9%–89.5% up to **93.8%**.
- **Lines 210–220 (Mid-Endgame):** Unexpectedly **regressed by −784 to −1,789 points** under every NN in a 2×3 TB × NN cross-swap (where all arms entered line 210 from identical stationary play). Activating the new TB earlier at line 205 or line 200 lost another −1,238 to −3,413 points relative to staying on the stationary Level 19 TB through line 209.

Direct forensic queries against the binary TBs, all 13 NN checkpoints, and the 16,000-decision teacher dataset isolated **four confirmed root causes** in how we cold-trained, supervised, normalized, and bucketed the finite-horizon boundary.

---

## 3. Observed Gameplay Symptoms in Lines 210–219

With a 94.4% in-TB hit rate across lines 210–219, roughly 19 out of 20 moves in that decade are chosen directly by 1-ply TB lookup — confirming the regression lives in the solved TB evaluations themselves rather than in runtime margin settings or line-220 snapshot timing.

Comparing Old TB and New TB move-by-move on identical real 210–219 positions (seed 31,000,000) shows three consistent disagreement patterns, all driven by New TB trying to escape open tall Tetris wells early:

1. **Premature defensive line burns:** On clean 0-hole boards at height 6–10 with an open column-9 Tetris well, New TB repeatedly burns singles, doubles, or triples while Old TB stacks cleanly for a Tetris.
2. **Broken Mod-4 Alignment at lines 213 and 217:** New TB willingly burns *off* Mod-4 Alignment slices (e.g., burning a double from 217 → 219 on a clean 0-hole height-10 4-row well, or burning a triple from 217 → 220 on a height-8 well), throwing away an entire endgame Tetris slot.
3. **Deliberate well-roofing and horizontal overhangs (0 lines cleared) to force next-piece burns:** On clean 0-hole boards as low as height 4–8, New TB intentionally caps an open 4–5 row column-9 Tetris well with an O or T piece (creating 4–6 temporary covered cells) when the upcoming piece in the next-box can immediately clear 1–2 rows over that roof and flatten the board back to height 4–6. *(Tactically, setting up a roof-burn to lower the stack works as intended — the pathology is that New TB's evaluations are so terrified of open height 7–10 wells that it triggers emergency bailouts on completely healthy mid-endgame boards.)*

---

## 4. The Four Confirmed Root Causes

### Cause 1: The Cold-Start + Pessimistic-Loop Trap (Primary Driver)

Cold-starting an undiscounted (γ = 1.0), 1-ply-boundary (`--out-tb2=0`) endgame TB from V_out = 0 and applying an LCB boundary on every re-solve created a severe structural warp between **easy-to-burn stacks** and **states that must wait or dig**:

1. **Round 1 (V_out = 0) punishes *TB exit probability*, not true board badness.**
   - A **tall stack with no Tetris well** (e.g., staircase [10,10,9,9,9,8,8,8,7,6]) can immediately burn singles or doubles on almost any piece, dropping back into dense low-height TB states. Even when leaving the TB pays 0 in Round 1, it scores **88.7%** of E(L).
   - An **open Tetris well at height 10–11** ([11,11,10,10,10,10,10,10,10,0], 0 holes) *cannot* clear lines unless a 1-in-7 I-piece arrives (or the player roofs over the well); on the other 6/7 pieces, stacking one piece higher steps outside the 15M state set. Similarly, **1-hole boards** (even at height 5!) have ~10× more surface×hole combinations than 0-hole boards, so they sit near the sparse outer fringe of the 15M set and exit within 1–2 moves. Under V_out = 0, Round 1 crushed them to **4.0%** and **25.4%** of E(L) — pricing them like near-certain top-outs.

2. **Repeated LCB training + additive teacher margins froze those states halfway out of the V_out = 0 hole.**
   - Later solver rounds are meant to heal Round 1's V_out = 0 depression from below. Instead, before every re-solve we trained an asymmetric LCB boundary (`--overest-weight` set to 4.5, 2.8, and 3.8, targeting roughly the 18th–26th outcome percentile) and subtracted an additive `--allout-margin=0.10` in the Phase 2 teacher.
   - Because quantile LCB loss shifts predictions downward in proportion to **local outcome variance**, low-variance burnable staircases received almost zero penalty (climbing above **100%** of E(L)), whereas high-variance states — open Tetris wells gambling on 1-in-7 I-piece arrivals, and 1-hole dig states — were docked **12%–24% on every LCB pass**, arresting their upward climb:

| Checkpoint (Evaluated at Line 213, Aligned) | Empty Board | 4-Well (H = 5) [5,5,4..4,0] | 8-Well (H = 9) [9,9,8..8,0] | **10-Well (H = 11)** [11,11,10..10,0] | **Flat H = 10 (no well)** [10,10,9..7,6] | **Low 1-Hole (H = 5)** | 4-Well + 1-Hole (H = 7) |
|---|---|---|---|---|---|---|---|
| Old LCB stationary (Old solver boundary) | 0.992 | 1.017 | 0.943 | **0.513** | 0.926 | **0.805** | **0.840** |
| Old v3 256×64 (Old runtime NN) | 0.999 | 1.055 | 0.960 | **0.517** | 0.943 | **0.789** | **0.830** |
| Round 1 symmetric (V_out = 0) | 0.992 | 1.094 | 0.910 | **0.040** | 0.887 | **0.254** | 0.357 |
| Round 1 LCB (`--overest-weight=4.5`) | 0.985 | 1.077 | 0.882 | **−0.021** | 0.934 | **0.019** | 0.102 |
| Round 2 LCB (`--overest-weight=2.8`) | 0.998 | 1.071 | 0.907 | **0.100** | **1.169** | **0.360** | 0.304 |
| Round 3 symmetric | 1.005 | 1.066 | 0.935 | 0.182 | **1.129** | 0.519 | 0.546 |
| Phase 2 Round 1 (Teacher Round 1) | 1.031 | 1.069 | 0.929 | **0.323** | 0.893 | 0.421 | 0.561 |
| Phase 2 Polish | 1.016 | 1.058 | 0.921 | 0.255 | 0.994 | 0.539 | 0.519 |
| **Phase 2 LCB (New Final solver boundary)** | **0.995** | **1.042** | **0.898** | **0.192** | **1.018** | **0.408** | **0.398** |
| New Final (New runtime NN) | 1.015 | 1.069 | 0.939 | 0.252 | 0.970 | 0.544 | 0.545 |

   - Notice also why our pre-solve calibration gate missed this: Section 6.2 gated solver pessimism on clean (0-hole, H <= 8) **in-TB** boards (Phase 2 LCB bias = −2.15%), where the solver *never* queries `--boundary-nn`. On actual out-of-TB frontier states (`OutOfTbVal` Tier 1 and Tier 2), wider variance pushed Phase 2 LCB's 21st-percentile bias to **−6.61% and −7.18%** (−9.1k to −9.9k points per exit at line 210), and iterative self-distillation across 71%-exit trajectories amplified that penalty ~2.45× at the fixed point (matching the 9,180-point gap between E(200) = 187,166 and 196,346 actual gameplay).

3. **Why this exact warp won 220–230, lost 210–220, and washed out Mod-4 Alignment:**
   - **In 220–230 (1–10 lines left):** A hole or a non-finishing tall stack *genuinely* ruins the endgame because line 230 arrives before you can dig out and still score a Tetris. Old TB's stationary boundary (0.805 on 1-hole boards) hallucinated that infinite lines remained to dig, whereas New TB's harsh penalties matched late-endgame reality.
   - **In 210–220 (11–20 lines left):** Digging 1 hole at height <= 7 only costs 1–2 burns (~8k–10k points, matching Old TB's **−9,558** in-TB delta across 9,832 matched boards), yet New TB baked in a **−22,859** penalty on in-TB 1-hole (H <= 7) boards (−29,778 at H = 8–10) and faced an **80,000-point boundary cliff** between a height-10 burnable stack (98.8k) and an open height-11 Tetris well (19.3k).
   - **Downstream loss of Mod-4 Alignment:** Because New TB expects to bail out into 1–3 line burns whenever an open well climbs to height 8–10, those anticipated burns randomize the line count modulo 4 over 8–12 lines — washing out the Mod-4 Alignment step on tall 2-Tetris wells (0 holes, H = 9–11, well >= 4) from **+8,895 → +2,179** at line 217 vs. 218 and from **+6,023 → +1,838** at line 213 vs. 214.

---

### Cause 2: Out-of-TB Teacher Wreck Bias & Lines 210–219 Starvation

Phase 2's 3-round out-of-TB Bellman teacher (`SRDIGT03`) was supposed to give the NN exact multi-ply continuation labels outside the TB so tall wells and 1-hole boards could escape Cause 1's V_out = 0 hole. Inspecting all 16,000 decisions inside `eg200_teacher_r3.srdigt03.bin` shows why it failed to rescue lines 210–219:

| Decade & Tier in `eg200_teacher_r3.srdigt03.bin` | Decisions (% of 16,000) | Avg Height | Avg Holes | 0-Hole Share | **Clean Tall (0h, H >= 10) Count** | 4+ Hole Share |
|---|---|---|---|---|---|---|
| **200–209 All** | 6,749 (42.2%) | 8.75 | 5.17 | 10.0% | 199 | 54.1% |
| ↳ *200–209 Tier 3 (Triple-Miss)* | **3,728 (23.3%)** | 9.58 | **7.18** | 2.3% | 51 | **69.3%** |
| **210–219 All** | **2,766 (17.3%)** | 8.79 | 3.82 | 18.7% | **169 (1.05%)** | 41.0% |
| ↳ *210–219 Tier 1 / Tier 2 / Tier 3* | 804 / **717** / 1,245 | 8.0 / 8.4 / 9.6 | 2.1 / 2.5 / 5.7 | 34% / 25% / 5% | 75 / 58 / 36 | 26% / 31% / 56% |
| **220–229 All** | 6,485 (40.5%) | 10.59 | 3.87 | 17.5% | 539 | 38.8% |

- **Exact mechanism in [harvest_out_of_tb_teacher_20row.cpp](../experimental/das_tablebase/harvest_out_of_tb_teacher_20row.cpp#L1189-L1192):** During harvesting, 20% of games run random exploration (`exploreEps` = 0.15, 15% uniform random placements) starting right at line 200, and every game terminates immediately once it captures `maxPerGame` = 8 decisions. Those random-explore games immediately trash their stacks into unrecoverable **7-hole garbage wrecks inside lines 200–208**, fill their 8-capture limit, and exit before ever reaching line 210 — consuming nearly a quarter of the entire teacher dataset (3,728 decisions).
- Meanwhile, the 80% greedy games stay ~93% in-TB through lines 210–219 and mostly exit during lines 220–229 sellouts.
- **Net effect:** Lines 210–219 were caught in a dead zone with only **17.3%** of teacher decisions, just **169 clean tall (0-hole, H >= 10) examples** (~17 per slice), and **401 1-hole examples** (~40 per slice) — starving the NN of the exact recoverable states that Cause 1 had crushed.

---

### Cause 3: 1 / E(L) Value-Loss Point Scaling Across Slices

In `SRNNF001` training ([rt_nn_boundary_20row.hpp](../experimental/das_tablebase/rt_nn_boundary_20row.hpp#L1541), [out_of_tb_teacher_20row.hpp](../experimental/das_tablebase/out_of_tb_teacher_20row.hpp#L2386), [nnue_20row.hpp](../experimental/das_tablebase/nnue_20row.hpp#L3119-L3213)), every value target at line count L is divided by E(L) so targets sit in 0 to ~1.1, while Huber value loss (`--val-weight=132`, `--child-val-weight=132`, `--huber-delta=0.04`) treats a 0.04 normalized error identically at every line count.

Because E(200) = 187,166 is **5.8× larger** than E(229) = 32,165, dividing residuals by E(L) shrinks a 3,000-point error at line 200 by **5.8× in magnitude** (and up to **34× in quadratic Huber loss**) compared to the exact same 3,000-point error at line 229. Consequently, the NN allocates capacity to achieve **flat percentage MAE across every decade** — which balloons into **3×–4× larger point errors, move regret, and LCB bias** at earlier lines, while the cost of burning a single (~6,000 points) stays fixed:

| Decade (Held-Out `OutOfTbVal`) | Representative E(L) | New Final Child MAE (Norm → **Points**) | New Final Move Regret (Norm → **Points**) | Phase 2 LCB Solver MAE / **Bias in Points** |
|---|---|---|---|---|
| **Lines 220–229** | ~54,562 | 0.0476 → **2,595 pts** | 0.0179 → **977 pts/move** | 3,624 pts MAE / **−2,367 pts bias** |
| **Lines 210–219** | ~110,841 | 0.0447 → **4,955 pts** | 0.0235 → **2,603 pts/move** *(2.7×)* | 7,229 pts MAE / **−5,792 pts bias** |
| **Lines 200–209** | ~162,779 | 0.0457 → **7,441 pts** | 0.0215 → **3,494 pts/move** *(3.6×)* | 10,663 pts MAE / **−8,838 pts bias** |

The same scaling appears on clean in-TB moves, where New Final's average move regret triples backward from **483 points** at line 228 to **1,103 points** at line 214 and **1,504 points** at line 202. Normalizing by E(L) tells the trainer that a 7,500-point mistake at line 205 costs the same loss as a 1,400-point mistake at line 228 — keeping error and LCB bias safely below the ~6,000-point burn threshold in 220–229, crossing it in 210–219, and exceeding it in 200–209.

*(Note on Boltzmann ranking temperature: we also tested whether 1 / E(L) normalization blurred the Boltzmann move-ranking targets at `--temp=0.05`. Empirically that effect was minor — top-move target probability mass on clean boards only shifted from 61% at line 224 to 54%–56% at lines 202–214, and Huber value weights dominate ranking loss ~88:1.)*

---

### Cause 4: Coarse `--boundary-bands=3` Solver Horizon Bucketing

To avoid evaluating the 256×64 boundary NN separately across all 30 slices, `buildFhBoundaryBands` in [solver_fh_20row.hpp](../experimental/das_tablebase/solver_fh_20row.hpp#L264-L331) defaulted to `--boundary-bands=3`, partitioning lines 200–229 into three cached distance bands (saving ~80 minutes of cloud compute per solve):

- **Band 0 (lines 226–229, 4 slices):** NN evaluated at exact lines (229, 228, 227, 226).
- **Band 1 (lines 218–225, 8 slices):** NN evaluated at midpoint lines (221, 220, 223, 222).
- **Band 2 (lines 200–217, 18 slices):** NN evaluated at midpoint lines (209, 208, 207, 210).

Although each band stores 4 representative lines (one for each L mod 4 remainder), lumping 18 slices (200–217) into Band 2 distorted boundary evaluations in two ways:

1. **Frozen (distance-to-230 × Mod-4 × board) coupling across 18 slices:** How strongly a ready Tetris well values Mod-4 Alignment — and how recoverable a hole or tall stack is — changes steeply between line 200 (30 lines left) and line 217 (13 lines left). Evaluating every slice in 200–217 around line 209 forces mid-endgame distance features onto line 217 and near-endgame features onto line 200.
2. **Non-monotonic horizon jumps on line clears (including a 13-line cliff at 217 → 218):**
   - Clearing 1 line *inside* Band 2 from 214 → 215 moves the NN's evaluated line count **backward** by 3 lines (210 → 207).
   - Clearing 1 line across the Band 2 → Band 1 seam from 217 → 218 jumps the NN's evaluated line count **forward by 13 lines** (209 → 222). Direct measurement on Phase 2 LCB (scaled by Round 3 E(L)) showed that 217 → 218 seam jump alone cut the boundary's 217-vs-218 Mod-4 Alignment step on an empty board from +9,328 (exact) to +5,156 (banded), shaved −2,324 points off a 4-row Tetris well, and flipped a low 1-hole board from −2,808 to +4,673.
   - Exact per-slice 4-line blocks (`repLineFor(L) == L` for every slice, zero seams) are already supported via `--boundary-bands=0`.

---

## 5. Summary of Ruled-Out or Downstream Hypotheses

To keep future solution design focused, several initial candidates were tested and either ruled out or identified as downstream symptoms:

| Candidate Hypothesis | Verdict |
|---|---|
| **Line-220 crossing-snapshot metric artifact** | **Ruled out as primary explanation.** Real move-by-move evaluations in 210–219 show clear value distortions (e.g., −23k 1-hole penalties at height <= 7 and +4.4k preference for roofing over an open 4-row Tetris well on aligned line 217). |
| **Runtime `--out-margin-fh` tuning** | **Secondary runtime tax, not root cause.** Varying `--out-margin-fh` across 0.010 → 0.200 on New TB kept 200 → 220 pinned around 119.2k–119.7k because 94.4% of 210–219 moves are direct in-TB hits. (A single flat 0.150 runtime margin does impose a 20.6k-point exit penalty at line 210, costing ~600 points even on Old TB, which reflects Cause 3's proportional scaling.) |
| **Loss of Mod-4 Alignment at lines 213 & 217** | **Confirmed downstream symptom** of Causes 1 and 4 (anticipated defensive burns randomize L mod 4, reinforced locally at 217 → 218 by the Band 2 / Band 1 seam). |
| **1 / E(L) × E(L) solver rescaling** | **Algebraically cancels** when evaluated at the exact slice ((V / E) × E = V); the real 1 / E(L) issue is Cause 3's value-loss weighting across slices (plus Cause 4 when the NN is evaluated at a band midpoint != L). |
| **Boltzmann `--temp=0.05` ranking softmax blur** | **Minor.** Empirically shifts clean top-move target mass only slightly (61% → 54%) and is outweighed ~88:1 by Huber value loss. |
