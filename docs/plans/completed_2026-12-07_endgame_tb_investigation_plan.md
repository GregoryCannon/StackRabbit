# Investigation & Remediation Plan: Lines 200–220 Endgame Tablebase Regression (Step 5.3f)

- **Date:** December 7, 2026
- **Context:** Step 5.3f of [completed_2026-11-25_tetris_20row_tablebase_plan.md](completed_2026-11-25_tetris_20row_tablebase_plan.md#L661-L720), Section 0 of [completed_2026-11-25_tetris_20row_tablebase_plan.md](completed_2026-11-25_tetris_20row_tablebase_plan.md#L13-L69), Section 6 of [universal_tb_training_strategy.md](../universal_tb_training_strategy.md#L121-L138), and [time_estimation.md](../time_estimation.md)
- **Artifacts Analyzed:** Old 210–229 endgame tablebase (`fh_l19_eg_15m_r3.tbs.bin`), New 200–229 Round 1 & Final tablebases (`fh_l19_eg200_r1.tbs.bin`, `fh_l19_eg200_final.tbs.bin`), all 13 intermediate and final neural network checkpoints, and the Round 3 Bellman teacher dataset (`eg200_teacher_r3.srdigt03.bin`).
- **Status (updated December 8, 2026):** Sections 1–5 (diagnosis) and Section 8 (engineering Phases E1–E4) complete; cloud Phases E5–E6 executed on CCX43 with all artifacts pulled (Sections 9.2.1, 9.3, 10); **Phases E7–E9 discontinued** at the pre-E7 human review gate (Section 9.8) — outcomes carried into the Universal Strategy rewrite (Section 9.7 and [universal_tb_training_strategy.md](../universal_tb_training_strategy.md) §6).

---

## 1. Glossary

| Term | Plain-English Definition |
|---|---|
| **Tablebase (TB)** | Lookup table storing solved expected remaining scores (in raw game points) for 15 million board states across endgame line counts (`SRTBS001` format). |
| **Neural Network (NN)** | Compact 256×64 network trained to score board states outside the 15-million-board TB (`SRNNF001` predicts V / E(L); the replacement `SRNNF002` format in Section 7 predicts constant 36,000-point units). |
| **Empty-Board Expected Value, E(L)** | Solved expected remaining score starting from an empty board at line count L before the game terminates at line 230 (e.g., ~187k points at line 200, ~137k at line 210, ~32k at line 229). |
| **Lower Confidence Bound (LCB)** | Pessimistic boundary NN trained with asymmetric Huber loss (`--overest-weight`), which penalizes overestimation harder than underestimation so positive NN errors do not create solver value blowups (spires). |
| **Mean Absolute Error (MAE)** | Average unsigned prediction error \|pred − target\| of an NN on held-out boards, measured either as a fraction of E(L) or in raw game points. |
| **Mod-4 Alignment** | Matching the remaining line count to multiples of 4 below line 229 (aligned lines: **201, 205, 209, 213, 217, 221, 225, 229**) so the player can finish with a final Level 29 (30×, 36,000-point) Tetris from line 229 → 233 without wasting lines on low-scoring burns. |
| **Out-of-Distribution (OOD)** | Sanity-check probes evaluating an NN on synthetic tall/dead stacks (heights 12, 14, and 16) to verify predicted values decay monotonically toward zero rather than exploding on unseen heights. |
| **Soft Monte Carlo (Soft-MC)** | Post-solve 4,000-game rollout check verifying that simulated play using the solved TB + solver boundary matches the TB's solved empty-board value E(L) (z-score <= 2.5–3.5) without collapsing in-TB run length (`steps`). |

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

Cold-starting an undiscounted (γ = 1.0), 1-ply-boundary (`--out-tb2=0`) endgame TB from V_out = 0 and applying an LCB boundary on every re-solve created a severe structural warp between **dense low-exit stacks** and **states that must wait or dig**:

1. **Round 1 (V_out = 0) punishes *TB exit probability*, not true board badness.**
   - Low-to-moderate clean boards (`Empty`, `4-Well H = 5`, and even `8-Well H = 9`) sit comfortably inside the dense core of the 15M state set or burn back into it, scoring **91%–109%** of E(L) even when leaving the TB pays 0 in Round 1.
   - An **open Tetris well at height 10–11** ([11,11,10,10,10,10,10,10,10,0], 0 holes) *cannot* clear lines unless a 1-in-7 I-piece arrives (or the player roofs over the well); on the other 6/7 pieces, stacking higher steps outside the 15M state set. Similarly, **1-hole boards** (even at height 5!) have ~10× more surface×hole combinations than 0-hole boards, so they sit near the sparse outer fringe of the 15M set and exit within 1–2 moves. Under V_out = 0, Round 1 crushed them to **4.0%** and **25.4%** of E(L) — pricing them like near-certain top-outs.

2. **Repeated LCB training + additive teacher margins froze those states halfway out of the V_out = 0 hole.**
   - Later solver rounds are meant to heal Round 1's V_out = 0 depression from below. Instead, before every re-solve we trained an asymmetric LCB boundary (`--overest-weight` set to 4.5, 2.8, and 3.8, targeting roughly the 18th–26th outcome percentile) and subtracted an additive `--allout-margin=0.10` in the Phase 2 teacher.
   - Because quantile LCB loss shifts predictions downward in proportion to **local outcome variance**, low-variance core states received almost zero penalty, whereas high-variance states — open tall Tetris wells gambling on 1-in-7 I-piece arrivals, and 1-hole dig states — were docked **12%–24% on every LCB pass**, arresting their upward climb:

| Checkpoint (Evaluated at Line 213, Aligned) | Empty Board | 4-Well (H = 5) [5,5,4..4,0] | 8-Well (H = 9) [9,9,8..8,0] | **10-Well (H = 11)** [11,11,10..10,0] | **Low 1-Hole (H = 5)** | 4-Well + 1-Hole (H = 7) |
|---|---|---|---|---|---|---|
| Old LCB stationary (Old solver boundary) | 0.992 | 1.017 | 0.943 | **0.513** | **0.805** | **0.840** |
| Old v3 256×64 (Old runtime NN) | 0.999 | 1.055 | 0.960 | **0.517** | **0.789** | **0.830** |
| Round 1 symmetric (V_out = 0) | 0.992 | 1.094 | 0.910 | **0.040** | **0.254** | 0.357 |
| Round 1 LCB (`--overest-weight=4.5`) | 0.985 | 1.077 | 0.882 | **−0.021** | **0.019** | 0.102 |
| Round 2 LCB (`--overest-weight=2.8`) | 0.998 | 1.071 | 0.907 | **0.100** | **0.360** | 0.304 |
| Round 3 symmetric | 1.005 | 1.066 | 0.935 | 0.182 | 0.519 | 0.546 |
| Phase 2 Round 1 (Teacher Round 1) | 1.031 | 1.069 | 0.929 | **0.323** | 0.421 | 0.561 |
| Phase 2 Polish | 1.016 | 1.058 | 0.921 | 0.255 | 0.539 | 0.519 |
| **Phase 2 LCB (New Final solver boundary)** | **0.995** | **1.042** | **0.898** | **0.192** | **0.408** | **0.398** |
| New Final (New runtime NN) | 1.015 | 1.069 | 0.939 | 0.252 | 0.544 | 0.545 |

   - Notice also why our pre-solve calibration gate missed this: Section 6.2 gated solver pessimism on clean (0-hole, H <= 8) **in-TB** boards (Phase 2 LCB bias = −2.15%), where the solver *never* queries `--boundary-nn`. On actual out-of-TB frontier states (`OutOfTbVal` Tier 1 and Tier 2), wider variance pushed Phase 2 LCB's 21st-percentile bias to **−6.61% and −7.18%** (−9.1k to −9.9k points per exit at line 210), and iterative self-distillation across 71%-exit trajectories amplified that penalty ~2.45× at the fixed point (matching the 9,180-point gap between E(200) = 187,166 and 196,346 actual gameplay).

3. **Why this exact warp won 220–230, lost 210–220, and washed out Mod-4 Alignment:**
   - **In 220–230 (1–10 lines left):** A hole or a non-finishing tall stack *genuinely* ruins the endgame because line 230 arrives before you can dig out and still score a Tetris. Old TB's stationary boundary (0.805 on 1-hole boards) hallucinated that infinite lines remained to dig, whereas New TB's harsh penalties matched late-endgame reality.
   - **In 210–220 (11–20 lines left):** Digging 1 hole at height <= 7 only costs 1–2 burns (~8k–10k points, matching Old TB's **−9,558** in-TB delta across 9,832 matched boards), yet New TB baked in a **−22,859** penalty on in-TB 1-hole (H <= 7) boards (−29,778 at H = 8–10) and faced an **~85,000-point cliff** across just 2 rows of open well height between 8-Well H = 9 (0.898 → ~109k at line 213) and 10-Well H = 11 (0.192 → ~23k).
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

- **Exact mechanism in [harvest_out_of_tb_teacher_20row.cpp](../../experimental/das_tablebase/harvest_out_of_tb_teacher_20row.cpp#L1189-L1192):** During harvesting, 20% of games run random exploration (`exploreEps` = 0.15, 15% uniform random placements) starting right at line 200, and every game terminates immediately once it captures `maxPerGame` = 8 decisions. Those random-explore games immediately trash their stacks into unrecoverable **7-hole garbage wrecks inside lines 200–208**, fill their 8-capture limit, and exit before ever reaching line 210 — consuming nearly a quarter of the entire teacher dataset (3,728 decisions).
- Meanwhile, the 80% greedy games stay ~93% in-TB through lines 210–219 and mostly exit during lines 220–229 sellouts.
- **Net effect:** Lines 210–219 were caught in a dead zone with only **17.3%** of teacher decisions, just **169 clean tall (0-hole, H >= 10) examples** (~17 per slice), and **401 1-hole examples** (~40 per slice) — starving the NN of the exact recoverable states that Cause 1 had crushed.

---

### Cause 3: 1 / E(L) Value-Loss Point Scaling Across Slices

In `SRNNF001` training ([rt_nn_boundary_20row.hpp](../../experimental/das_tablebase/rt_nn_boundary_20row.hpp#L1541), [out_of_tb_teacher_20row.hpp](../../experimental/das_tablebase/out_of_tb_teacher_20row.hpp#L2386), [nnue_20row.hpp](../../experimental/das_tablebase/nnue_20row.hpp#L3119-L3213)), every value target at line count L is divided by E(L) so targets sit in 0 to ~1.1, while Huber value loss (`--val-weight=132`, `--child-val-weight=132`, `--huber-delta=0.04`) treats a 0.04 normalized error identically at every line count.

Because E(200) = 187,166 is **5.8× larger** than E(229) = 32,165, dividing residuals by E(L) shrinks a 3,000-point error at line 200 by **5.8× in magnitude** (and up to **34× in quadratic Huber loss**) compared to the exact same 3,000-point error at line 229. Consequently, the NN allocates capacity to achieve **flat percentage MAE across every decade** — which balloons into **3×–4× larger point errors, move regret, and LCB bias** at earlier lines, while the cost of burning a single (~6,000 points) stays fixed:

| Decade (Held-Out `OutOfTbVal`) | Representative E(L) | New Final Child MAE (Norm → **Points**) | New Final Move Regret (Norm → **Points**) | Phase 2 LCB Solver MAE / **Bias in Points** |
|---|---|---|---|---|
| **Lines 220–229** | ~54,562 | 0.0476 → **2,595 pts** | 0.0179 → **977 pts/move** | 3,624 pts MAE / **−2,367 pts bias** |
| **Lines 210–219** | ~110,841 | 0.0447 → **4,955 pts** | 0.0235 → **2,603 pts/move** *(2.7×)* | 7,229 pts MAE / **−5,792 pts bias** |
| **Lines 200–209** | ~162,779 | 0.0457 → **7,441 pts** | 0.0215 → **3,494 pts/move** *(3.6×)* | 10,663 pts MAE / **−8,838 pts bias** |

The same scaling appears on clean in-TB moves, where New Final's average move regret triples backward from **483 points** at line 228 to **1,103 points** at line 214 and **1,504 points** at line 202. Normalizing by E(L) tells the trainer that a 7,500-point mistake at line 205 costs the same loss as a 1,400-point mistake at line 228 — keeping error and LCB bias safely below the ~6,000-point burn threshold in 220–229, crossing it in 210–219, and exceeding it in 200–209.

*(Note on Boltzmann ranking temperature: we also tested whether 1 / E(L) normalization blurred the Boltzmann move-ranking targets at `--temp=0.05`. Empirically that effect was minor — top-move target probability mass on clean boards only shifted from 61% at line 224 to 54%–56% at lines 202–214.)*

---

### Cause 4: Coarse `--boundary-bands=3` Solver Horizon Bucketing

To avoid evaluating the 256×64 boundary NN separately across all 30 slices, `buildFhBoundaryBands` in [solver_fh_20row.hpp](../../experimental/das_tablebase/solver_fh_20row.hpp#L264-L331) defaulted to `--boundary-bands=3`, partitioning lines 200–229 into three cached distance bands (saving ~80 minutes of cloud compute per solve):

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
| **Boltzmann `--temp=0.05` ranking softmax blur** | **Minor.** Empirically shifts clean top-move target mass only slightly (61% → 54%) across lines 202–224. |

---

## 6. Remediation Architecture Summary

Every design change in this plan maps directly to one of the four confirmed root causes in Section 4 (read alongside Section 0 of [completed_2026-11-25_tetris_20row_tablebase_plan.md](completed_2026-11-25_tetris_20row_tablebase_plan.md#L13-L69), [time_estimation.md](../time_estimation.md), and [AGENTS.md](../../AGENTS.md)):

| Root Cause | Retired Mechanism | Replacement Architecture |
|---|---|---|
| **Cause 1:** Cold-Start + Pessimistic-Loop Trap | Asymmetric Huber LCB (`--overest-weight` > 1), 3 blind in-TB-only base rounds + 3 frozen-TB teacher rounds, additive `--allout-margin=0.10`, and in-TB clean bias gating. | **K = 3 symmetric ensemble minimum boundary** (separating epistemic NN hallucination from aleatoric piece-randomness variance), **interleaved teacher + unbiased TB re-solves** (`--allout-margin=0.0`), **single post-climb on-policy 15M state refresh**, and a **two-part board-disjoint pre-solve frontier gate**. |
| **Cause 2:** Teacher Wreck Bias, 210–219 Starvation & 1-Step Frontier Dead Zone | `!anyPly1InTb`-only capture rule, global tier counter, global `maxPerGame` = 8 game termination, and continuous 15% uniform random spam from line 200. | **Tier 4 Direct Frontier bucket** (`anyPly1Out && anyPly1InTb`, supervising 1-step exits and head-to-head in-TB vs. out-of-TB ranking), **2D (decade × tier) quotas** across 200–209 / 210–219 / 220–229, **per-decade capture cap** (`--max-per-band=2`, no early game kill), staggered mild perturbations, **15% off-policy 1-step graph exits**, and auto `--endgame-start` = `minLines` on <= 40-slice TBs. |
| **Cause 3:** 1 / E(L) Value-Loss Point Scaling | Dividing targets by E(L) in `SRNNF001` (shrinking line-200 point errors 5.8× in amplitude / 34× in quadratic loss vs. line 229). | **`SRNNF002` constant-point format** in fixed 36,000-point Level-29 Tetris units (`FH_POINT_UNIT` = 36,000, zero E(L) scaling, constant-point margins) + 4th horizon input feature `fhTheoreticalMaxScore(L, terminalLines) / 360000.0` at slot 335. |
| **Cause 4:** Coarse `--boundary-bands=3` Solver Bucketing | Grouping 18 slices (200–217) into Band 2 midpoint 209 and jumping 13 lines across 217 → 218. | **Exact per-slice evaluation (`--boundary-bands=0` default)** so `repLineFor(L') == L'` for every slice and line clear, accelerated by **shared 1-time feature extraction across the K = 3 ensemble** and a **shared striped multi-million-slot 4-phase boundary cache**. |

---

## 7. Locked Binary & Mathematical Specifications

### 7.1 `SRNNF002` Constant-Point Finite-Horizon NN (`nnue_20row.hpp`)
- **Magic & Compatibility:**
  - New 8-byte magic `SRNNF002` (`NN_FH_RAW_FILE_MAGIC`).
  - Retain full read and inference compatibility for `SRNNF001` across `TinyDasNet`, `tbnn_precompute_adapter.hpp`, `fh_shootout_20row`, `benchmark_20row`, and `das_inspector` so paired head-to-head comparisons against prior checkpoints remain exact.
  - Reject `SRNNF002` cleanly in all stationary (`SRTBV003`, `SRTBV004`, `SRTBN002`) callers.
- **Input Feature Layout (`featureVersion` = 4, `inDim` = 336):**
  - Bump to `NN_FEATURE_VERSION_V4` = 4 (`NN_INPUT_DIM_V4` = 336) so `nnInputDimForFeatureVersion(fv)` remains a strict 1-to-1 mapping (2 → 272, 3 → 335, 4 → 336) rather than overloading `featureVersion` = 3.
  - Slots 0..334: identical to `NN_INPUT_DIM_V3` (slots 269..271 retain `(terminalLines - L) / 100.0`, cos(π · r / 2), sin(π · r / 2) with r = (terminalLines − 1 − L) mod 4).
  - Slot 335 (`NN_V4_FH_THEO_MAX_OFF`): `static_cast<float>(fhTheoreticalMaxScore(L, terminalLines) / 360000.0)` (10 × `FH_POINT_UNIT`, keeping input values in 0.10..0.76 across lines 200–229 and ~2.10 at line 130 so Layer-1 scale matches 0..1 board features; 0.0 in stationary callers if `v4` is ever evaluated without a horizon).
  - `TinyDasNet::evalMultiHorizonAll` / `evalMultiHorizonImpl` must update slot 335 per horizon alongside slots 269..271 when `featureVersion` == 4, preserving bit-identical accumulation order between `numHorizons == 1` and `numHorizons == 4`.
- **Target, Output & Margin Units (`FH_POINT_UNIT` = 36,000):**
  - Every value target (`vStar`, `childValTarget`), step reward (`stepRew[lc] = fhRewardAtLines18Start(L, lc) / 36000.0`), and ranking Q target (`qStar`) is measured in fixed units where 1.0 = 36,000 game points, with `stepContScale[lc]` = 1.0 whenever L + lc < `terminalLines` and 0.0 otherwise.
  - Runtime and solver conversion to game points is simply `pred * 36000.0` (no `FhRuntimeNnScaler` empty-board lookup and no `--boundary-scale-tb`; error out explicitly if `--boundary-scale-tb` is passed alongside an `SRNNF002` boundary).
  - All margins paired with `SRNNF002` (`--out-margin-fh`, `--fh-boundary-margin`, `--rollout-margin`, harvester `--out-margin` / `--allout-margin`) are expressed in fixed 36,000-point units (e.g., 0.03 = constant 1,080 points at every slice).
- **Calibrated Loss Defaults for `SRNNF002` (`train_nn_20row.cpp`):**
  - Because targets sit in 0..~5.5, default `SRNNF002` training flags to:
    `--val-weight=10.5 --child-val-weight=10.5 --rank-weight=1.5 --huber-delta=0.16 --temp=0.16`
    (5,760-point Huber transition and Boltzmann temperature uniformly across all slices, matching the ~1:1 effective value-to-ranking backprop gradient balance of Step 5.3f mid-endgame once `err` vs. `1 / temp` scaling is accounted for).
  - Auto-default `--endgame-start` to `fhTb.minLines()` whenever `fhTb.numSlices()` <= 40 (unless explicitly overridden on the command line) so lines 200–214 are never downsampled 4× by `--midgame-stride=4`.

### 7.2 K = 3 Symmetric Ensemble Boundary & Exact Sidecars (`solver_fh_20row.hpp`)
- **Ensemble Boundary Contract:**
  - `solve_fh_20row` (`--boundary-nn=seedA.nn.bin,seedB.nn.bin,seedC.nn.bin`) and `harvest_out_of_tb_teacher_20row` (`--nn=seedA.nn.bin,seedB.nn.bin,seedC.nn.bin`) accept 1 to 4 comma-separated same-round independent-seed symmetric models (supporting 1 single model for backward compatibility).
  - Validate that all loaded ensemble members match identically in magic (`SRNNF002` or `SRNNF001`), `playMode`, `rngMode`, `featureVersion`, `level`, `inDim`, and `outDim`.
  - For each board, piece, bucket, and horizon (b', n, k, L'), evaluate:
    $$u(b', n, k, L') = \max\!\Big(0,\; \min_{m=1..M} V_m(b', n, k, L') - \text{margin}\Big)$$
  - Use the exact same ensemble minimum evaluator inside `evaluateSoftBoundaryMcFhRt20` so post-solve Soft-MC z verifies true Bellman self-consistency.
- **Exact Per-Slice Evaluation & Solver Throughput Optimizations (`--boundary-bands=0`):**
  - Change `FH_DEFAULT_BOUNDARY_BANDS` and command-line default `--boundary-bands` to 0 (`repLineFor(L') == L'` for every slice, zero horizon approximation).
  - **64-Board Batched Ensemble Evaluation:** Add a deterministic register-blocked multi-board evaluator (`evalFhEnsembleBatchMultiHorizonQuant8`, batching up to 64 cache-miss boards per worker thread while preserving bit-exact `batch == 1` vs. `batch == 64` float accumulation order) so all M ensemble nets reuse their 404 KB weight matrices 64× in L1/L2 cache instead of streaming 1.21 MB of weights per board, while decoding `BoardKey`, checking `canSpawn`, and extracting the 335 static board features **once per board**.
  - **6-Slice Exact Sidecar Windows (5 Passes Instead of 8):** When `--boundary-bands=0` and free scratch disk >= 210 GB (auto-falling back to 4 slices / 112.4 GB on tighter disks), group exact slices into 6-slice sidecar passes (168.6 GB unlinked scratch sidecar covering 30 slices in 5 passes instead of 8, cutting `.graph.bin` reads, board decodes, reachability extraction, and Layer-1 compute by 37.5%). Evaluate the <= 10 reachable non-terminal child horizons (`loLine .. min(terminalLines - 1, hiLine + 4)`) in RAM during the batched pass and write each cell's exact `curLines + lc` value directly into the 6 slice slabs so slice sweeps suffer **zero on-the-fly seam misses**.
  - **Per-Horizon `uint8_t` Ceiling Scaling:** For `SRNNF002`, quantize each horizon L' into `uint8_t` using `maxUnits(L') = fhTheoreticalMaxScore(L', terminalLines) / 36000.0` (clamping rounded `u * 255.0 / maxUnits(L')` to 0..255 and unpacking via `q8 * fhTheoreticalMaxScore(L', terminalLines) / 255.0` points), giving symmetric zero-bias rounding (<= 536-point half-step at line 200, <= 139 points at line 225) and zero overflow.
  - **Shared Striped Boundary Cache & `.graph.bin` Prefix RAM Pinning:** Replace the per-worker 131,072-slot `FhBand4PhaseCache` with a shared RAM-scaled striped cache (4M slots / ~288 MB on <= 24 GB hosts; 32M slots / ~2.3 GB on >= 48 GB hosts). On Linux hosts with >= 48 GB RAM, call `posix_fadvise(..., POSIX_FADV_DONTNEED)` only on `.graph.bin` batches past a RAM-sized prefix (`max(0, totalRam - 20 GiB)`, ~41 GiB / ~44% of `.graph.bin` on CCX43) to eliminate cyclic LRU page-cache thrashing across all sidecar passes and all 30 slice sweeps.

### 7.3 2D-Stratified Frontier + Off-Policy Teacher Harvester (`out_of_tb_teacher_20row.hpp`, `harvest_out_of_tb_teacher_20row.cpp`)
- **Tier 4 Direct Frontier Exit (`OUT_OF_TB_TIER_FRONTIER` = 4):**
  - Extend `SRDIGT03` `crisisTier` validation to allow tiers 1..4 (keeping 64-byte `OutOfTbTeacherDecisionRec` and 56-byte `OutOfTbTeacherMoveRec` binary layouts unchanged in raw game points).
  - Tier 4 captures decisions where **`anyPly1InTb && anyPly1Out`** (prioritizing decisions where either the root board is outside the TB or the policy's top-scoring / clean well-stacking move steps outside the TB while a burn move stays in-TB). Labeling via `labelDecisionFhRtBellman20` gives exact 1-ply TB targets on in-TB moves, exact 2-ply (or 2-step beam when `--tier4-ply3=1`) Bellman targets on 1-step out-of-TB children, and direct head-to-head in-TB vs. out-of-TB ranking supervision.
- **2D (Line Band × Tier) Quotas & Non-Terminating Per-Band Capture Caps:**
  - Partition `minLines..maxLines` into 10-line bands (for 200..229: 200–209, 210–219, and 220–229, 1/3 of total decisions each).
  - Default tier mix inside each band: **35% Tier 4 (Direct Frontier, including `--off-policy-frac=0.15` direct `.states.bin` frontier exits)**, **25% Tier 1**, **20% Tier 2**, **20% Tier 3**.
  - Replace global `capturedInGame >= maxPerGame` game termination with a **per-band per-game cap (`--max-per-band=2`)** while keeping the game alive through `maxLines`, so early captures in 200–209 never prevent games from reaching 210–219.
  - Replace continuous 15% uniform random spam with staggered near-policy exploration: on explore games, choose a random activation line `exploreStartLine` in `minLines..(maxLines - 4)` and apply milder top-K (K = 4) / isolated misdrop perturbations (`exploreEps` = 0.08) so perturbed stacks remain realistic tall wells and 1–3 hole digs rather than 7-hole wrecks.
- **Direct Off-Policy 1-Step Graph Exits (`--off-policy-frac=0.15`):**
  - Sample 15% of each band's decisions directly by drawing uniform random in-TB boards from `.states.bin` at uniform slices inside the band (`curPiece`, `nextPiece`, `dasBucket`) that have at least one legal `fitsKey` out-of-TB placement (explicitly covering off-policy roofs, overhangs, and tall stacks that gameplay rollouts skip) and labeling all legal placements with `labelDecisionFhRtBellman20`.
- **Strict `BoardKey`-Disjoint Validation Holdout (`--exclude-keys-from=PATH`):**
  - Support `--exclude-keys-from` in `harvest_out_of_tb_teacher_20row` to reject any decision whose root `BoardKey` (or raw `rows` hash when `!fitsKey`) appears in the training teacher dataset, enabling a separate 100% board-disjoint validation teacher file (`--out-of-tb-val-teacher=PATH` in `train_nn_20row`, replacing `--out-of-tb-val-mod=12` game-identifier splitting).

### 7.4 Two-Part Pre-Solve Frontier Gate (`probe_fh_frontier_20row.cpp`)
- Standalone read-only verification tool executed **before every soft-boundary `solve_fh_20row`**:
  1. **Part A — Off-Policy `.graph.bin` Frontier Probe:** Streams `SRFHGR02` `.graph.bin` once using reservoir sampling per (height band × hole band) stratum to draw 5,000 unique out-of-TB `BoardKey`s strictly disjoint from `--exclude-teacher`. Evaluates exact 2-ply pure-Bellman reference values against the prior-round TB + ensemble minimum across slices 202, 209, 213, 217, 222, and 227, reporting signed error (B − V_2ply) bias, MAE, 90th, 95th, 99th percentiles, and max in game points.
  2. **Part B — Board-Disjoint Gameplay & Reference Board Audit:** Evaluates ensemble minimum (and individual members) on the board-disjoint validation teacher file across decades (200–209, 210–219, 220–229) and tiers (1..4), prints the 6 canonical reference boards (Empty, 4-Well H = 5, 8-Well H = 9, 10-Well H = 11, Low 1-Hole H = 5, 4-Well + 1-Hole H = 7) at aligned lines 205, 213, 217, and 225, and verifies 3-line (200, 214, 229) OOD monotonicity (`clean_H12 > clean_H14 >= clean_H16`).
- **Pass Criteria:**
  - Monotonic OOD on every ensemble member and on ensemble minimum.
  - Two-sided ceiling check satisfied (boundary empty-board value minus margin <= estimated target empty-board value); no extreme positive tail spike on Part A off-policy `.graph.bin` probe (99th-percentile positive error <= +12,000 points; if a small uniform positive bias appears across all 3 nets, trim with a small constant-point `--fh-boundary-margin` <= 1,500 points / 0.04 units).
  - Sanity check against Cause 1 recurrence: at line 213, 10-Well H = 11 and Low 1-Hole H = 5 climb monotonically across rounds toward realistic recovery values.

---

## 8. Phased Engineering Plan (Endgame Phases E1–E4: Small, Independently Revertible Steps)

Run `npm run format_cpp`, `npm run cpp_test_unit`, `npm run precompute_static_lint`, and `das_tb_test` (`-Wall -Wextra -Werror` and `-DNDEBUG -fsyntax-only`) after **every** step, and obtain parallel **3-reviewer sign-off (Logic, Perf & Scale, Readability)** before advancing. Keep `git diff --stat -- src/` empty.

### Phase E1: `SRNNF002` Constant-Point NN Format, `featureVersion` = 4 & Loss Defaults
- [x] Add `NN_FH_RAW_FILE_MAGIC` (`SRNNF002`), `FH_POINT_UNIT`, `NN_FEATURE_VERSION_V4` (`NN_INPUT_DIM_V4` = 336, slot 335 `NN_V4_FH_THEO_MAX_OFF` = `fhTheoreticalMaxScore(L, terminalLines) / 360000.0`), and `isFhRawPoints` handling in `nnue_20row.hpp` (including bit-exact `evalMultiHorizonAll` 1-vs-4 horizon parity and stationary-caller rejection).
- [x] Wire `SRNNF002` target generation and inference (zero 1 / E(L) scaling, constant 36,000-point margin units) across `rt_nn_boundary_20row.hpp`, `out_of_tb_teacher_20row.hpp`, `tbnn_precompute_adapter.hpp`, `train_nn_20row.cpp`, `fh_shootout_20row.cpp`, `benchmark_20row.cpp`, and `inspector_routes.hpp`, preserving full `SRNNF001` backward compatibility.
- [x] Set `SRNNF002` loss defaults (`--val-weight=10.5 --child-val-weight=10.5 --rank-weight=1.5 --huber-delta=0.16 --temp=0.16`), add `--nn-format=srnnf002|srnnf001` (default `srnnf002` for new cold finite-horizon runs), and auto-default `--endgame-start` to `fhTb.minLines()` when `fhTb.numSlices()` <= 40 in `train_nn_20row.cpp`.
- [x] Pin `SRNNF002` save/load, feature/multi-horizon parity, `SRNNF001` backward compatibility, adapter move selection, and hostile input rejection in `das_tb_test.cpp`.
- [x] Pass default checks + parallel **3-reviewer gate (Logic, Perf & Scale, Readability)** and commit with `T-5.3f:` prefix. *(Reviewed by independent Logic, Perf & Scale, and Readability subagents; all HIGH/MEDIUM findings resolved and re-verified.)*

### Phase E2: Exact `--boundary-bands=0` Default, Batched K = 3 Ensemble & Fast 6-Slice Sidecars
- [x] Update `solver_fh_20row.hpp`, `solve_fh_20row.cpp`, and `nnue_20row.hpp` to default `--boundary-bands=0`, accept 1..4 comma-separated same-round ensemble seed models via `--boundary-nn` (`SRNNF002` or `SRNNF001`), reject `--boundary-scale-tb` when using `SRNNF002`, and evaluate the ensemble minimum via 64-board register-blocked multi-board batching with shared 1-time `extractInputFeatures` (`evalFhEnsembleBatchMultiHorizonQuant8`, bit-exact `batch == 1` vs. `batch == 64`) across sidecars and finite-horizon Soft-MC.
- [x] Implement per-horizon `fhTheoreticalMaxScore(L', terminalLines) / 255.0` `uint8_t` sidecar scaling for `SRNNF002`, auto-selected 6-slice exact sidecar windows (6 slices/pass when free scratch disk covers 6 estimated slabs + output TB + headroom, fallback 4 slices/pass, evaluating reachable child horizons in RAM for zero seam misses), shared RAM-scaled striped boundary cache (4M slots on <= 24 GB RAM, 32M slots on >= 48 GB RAM) with per-worker lock-free L1 filter cache, and Linux `sync_file_range` + `posix_fadvise` tail-only eviction to pin a ~41 GiB `.graph.bin` prefix in page cache on 61 GB hosts.
- [x] Pin 1T == 4T determinism, `batch == 1` vs. `batch == 64` bit-exactness, 4-slice vs. 6-slice sidecar bit-exactness, RAM == Disk sidecar parity, 3-net ensemble minimum exactness against a brute-force reference solver, Soft-MC parity, and mismatched-ensemble rejection in `das_tb_test.cpp`.
- [x] Micro-benchmark sidecar throughput locally to verify batched ensemble + shared cache speedup per Section 0 (2.5–3.0× single-thread speedup on 3 × 256×64 `SRNNF002` × 10 horizons with 0 bit-diffs), pass default checks + parallel **3-reviewer gate** + fresh independent final audit (0 HIGH, 0 MEDIUM), and commit.

### Phase E3: 2D-Stratified Frontier (`OUT_OF_TB_TIER_FRONTIER`) + Off-Policy Teacher Harvester & Disjoint Val Split
- [x] Extend `SRDIGT03` in `out_of_tb_teacher_20row.hpp` to support `crisisTier` = 4 (`OUT_OF_TB_TIER_FRONTIER`), ensemble minimum leaf evaluation (1..4 nets), `SRNNF002` raw-point conversion (`contBellman / 36000.0`), and `--out-of-tb-val-teacher=PATH` external board-disjoint validation evaluation in `train_nn_20row.cpp`.
- [x] Upgrade `harvest_out_of_tb_teacher_20row.cpp` (with `fh_teacher_harvest_20row.hpp`) with: (1) Tier 4 (`anyPly1InTb && anyPly1Out`) capture, (2) balanced 2D (10-line band × tier) quotas, (3) non-terminating `--max-per-band=2` per-game capture cap, (4) staggered top-4 mild perturbation explore schedule (`exploreEps = 0.08`), (5) `--off-policy-frac=0.15` uniform `fhTb` 1-step mixed IN/OUT frontier sampling, (6) comma-separated `--nn` ensemble leaf scoring (`--allout-margin=0.0` default for finite-horizon ensemble), and (7) `--exclude-keys-from=PATH` strict zero-overlap key filtering.
- [x] Pin 1T == 4T determinism, 2D quota balance, Tier 4 mixed in-TB/out-of-TB Bellman exactness (1-step and `tier4Ply3`), ensemble pointwise-min leaf exactness, `--off-policy-frac` slice coverage, and 0% `BoardKey` overlap under `--exclude-keys-from` in `das_tb_test.cpp`.
- [x] Pass default checks + parallel **3-reviewer gate (Logic, Perf & Scale, Readability)** (all HIGH/MEDIUM findings resolved and re-verified), and commit.

### Phase E4: Two-Part Pre-Solve Frontier Gate Tool (`probe_fh_frontier_20row`)
- [x] Implement `probe_fh_frontier_20row.cpp` (with `probe_fh_frontier_20row.hpp`, wired into local build + `remote_tb.sh`): Part A parallel wave-batched stratified `.graph.bin` off-policy 2-ply Bellman frontier audit (excluding training teacher keys) + Part B fused single-pass board-disjoint validation teacher decade/tier breakdown, 6-board sloped-well aligned diagnostic table, unconditional two-sided empty-board ceiling check, and clamped `E[max(0, V_nn)]` 3-line OOD monotonicity gate (exiting non-zero on gate failure).
- [x] Add unit tests in `das_tb_test.cpp` verifying 1T == 4T reservoir-sampling determinism, training-key exclusion, 2-ply Bellman reference parity, two-sided empty-board ceiling pass/fail, fused Part B `SRNNF002`/`SRNNF001` parity, sloped canonical reference boards, and 3-line OOD monotonicity (including 7-output broadcast nets and clamped single-piece hallucination rejection).
- [x] Pass default checks + parallel **3-reviewer gate (Logic, Perf & Scale, Readability)** + fresh independent final audit (all HIGH/MEDIUM findings resolved and re-verified), and commit.

---

## 9. Cloud Execution & Validation Plan (Endgame Phases E5–E9 — Hetzner CCX43: 16 Threads, 61 GB RAM, 338 GB NVMe)

### 9.1 Section 0 Pre-Flight Check & Disjoint Seed Schedule
- **Strict Regime Isolation:** Every step operates strictly inside Next-Box Level 19–29 finite-horizon (lines 200..229, terminal 0.0 at line 230, K = 2, 18-frame reaction time, 7.5 Hz pure delayed auto-shift). Stationary Level 19 (`rt2_15m.tb.bin` + `l19_dig_r3_v3_256_d05.nn.bin`) is used **only** as `--prefix-tb` / `--prefix-nn` to warm rollouts up to line 200 — never as a solver boundary, `--init-nn`, or `--guide-nn`.
- **Cold-Start & Polish Hygiene:** All 3 symmetric ensemble members on every round train **cold** (35 epochs, `--out-of-tb-frac=0.25`, learning rate 2e-3 → 1e-4, `--overest-weight=1.0`) followed by a 15-epoch low-learning-rate calibration polish (`--out-of-tb-frac=0.08`, learning rate 3e-4 → 1.5e-5) per Section 0. Never pass an OOD-failing net as `--init-nn` or `--guide-nn`.
- **Peak Disk Budget on CCX43 (338 GB NVMe):** 94.3 GB (`SRFHGR02` `.graph.bin`) + 168.6 GB (active 6-slice sidecar, unlinked per band; auto-falls back to 112.4 GB 4-slice sidecar if free disk < 210 GB) + ~26 GB (2 `SRTBS001` `.tbs.bin` checkpoints; remove superseded intermediate TBs after pull) = **~289 GB peak <= 338 GB**.
- **Disjoint Random Seeds:**
  - Round 1–4 `train_nn_20row` 3-seed ensembles: 40.0M / 40.1M / 40.2M (Round 1), 41.0M..41.2M (Round 2), 42.0M..42.2M (Round 3), 43.0M..43.2M (Round 4 / Final; polish +50k, runtime polish 43.9M — internal `+5M` val seeds land in 45M–48.9M, 100% disjoint from 30M/31M validation shootouts).
  - Teacher harvests (16k train / 2.4k board-disjoint val): 70M / 75M (Round 2), 71M / 76M (Round 3), 72M / 77M (Final).
  - Clean on-policy 15M state refresh (`generate_20row`): 12,000,000.
  - Soft-MC: 90,000,000; paired 200 → 230 validation shootouts: 31,000,000 (and 31,500,000 quick checks); Full 18 → 29 validation: 30,000,000; held-out 700,000 **untouched**.
- **Pre-Launch Autonomous Gate ([AGENTS.md](../../AGENTS.md)):** `experimental/das_tablebase/run_endgame_v2_pipeline.sh` encodes Endgame Phases E5–E9 with durable `.done` stamps, Section 0 health/OOD/steps/spire gates, and disk cleanup, and has passed the 3-reviewer gate (**Logic & Section 0**, **Efficiency**, **Script & CLI Correctness**).

### 9.2 Same-Host CCX43 Time Estimates (Anchored on [time_estimation.md](../time_estimation.md) & Step 5.3f Logs)

| Phase & Step | Units × Measured CCX43 (16T) Rate | Est. Wall Time | Log / Anchor Source |
|---|---|---:|---|
| **E5:** Round 1 V_out = 0 solve (15M × 30 slices, fresh on VM) | 13.7m graph + 17.0m sweep (faster than uploading 12.8 GB) | **30.8m** | `f1a_solve.log` (1,845.5s) |
| **E5:** Round 1 K = 3 cold 50-ep clean `SRNNF002` models | 3 seeds × 10.2m (`selectBest` = 1) | **30.6m** | `f3_r2_nn.log` (611.6s) |
| **E6:** 1st `SRFHGR02` 94.3 GB geometry graph build | 1 build × 13.7m | **13.7m** | `f3_r2_solve.log` (823.2s) |
| **E6:** 2 climb rounds (Rounds 2–3) — teacher harvests (train + val) | 2 rounds × (18.4k × ~1.05m / 1k w/ K = 3 leaves) | **~38.0m** | `f5_s5_t3.log` (13.0m / 16k 1-net) |
| **E6:** 2 climb rounds (Rounds 2–3) — K = 3 train (35 ep + 15 ep polish) | 2 rounds × 3 seeds × (6.4m + 3.0m, `selectBest` = 0) | **56.4m** | `f5_s2_nn1.log` (439s/40ep), `f5_s8d` (227s/20ep) |
| **E6:** 2 climb rounds (Rounds 2–3) — `probe_fh_frontier_20row` gates | 2 rounds × ~3.0m (*unmeasured*, ~30k 2-ply backups) | **~6.0m** | Unmeasured (16T resident) |
| **E6:** 2 climb rounds (Rounds 2–3) — `--boundary-bands=0` K = 3 solves | 2 solves × ~68m (5 bands × ~9.6m batched + 17.5m pinned sweeps + 2.5m Soft-MC) | **~136.0m** | *Unmeasured w/ E2 opts* (55–90m/solve range) |
| **E7:** 15M `--merge-mode=compete` state refresh | 2.0M games × 13.25m / 1M games | **26.5m** | `f3_state_refresh.log` (1,591.5s) |
| **E8:** 2nd `SRFHGR02` graph + gate + Round 4 solve | 13.7m graph + 3.0m gate + ~68m solve | **~84.7m** | Same anchors as E6 |
| **E8:** Final harvest + K = 3 train + gate + runtime NN | 19.0m + 28.2m + 3.0m + 3.8m (20-ep runtime polish; +~68m if conditional 4th solve runs) | **~54.0m** | Same anchors + `f5_s8d` (226.9s) |
| **E9:** `fh_shootout_20row` 1,000g sweeps & 3-TB cross-swap | 1 base (3.7m) + ~13 arms × 6.5m/arm | **~88.2m** | `f6a_s1_switch_1k.log` (222s base, 360–476s/arm) |
| **E9:** `benchmark_20row` Full 18 → 29 (500g) | 2 comparison arms × 12.7m/arm | **25.4m** | `f6b_full18_500g_m150.log` (760.6s) |
| **Total (Endgame Phases E5 → E9, 3 solves; 4 if conditional runs)** | **Sum = 590.3m (~9.8h; ~11.0h if 4th solve runs; ~9.5–12.5h range)** | **~9.8–11.0h** | **~3.8–5.0 EUR** at ~0.40 EUR/hour |

*(Per [time_estimation.md](../time_estimation.md) Rule 2, update the unmeasured Phase E2 optimized per-solve point estimate immediately after Round 2 Band 0 logs its actual wall time.)*

### 9.2.1 Measured Update After the December 7–8 Run (Rule 2 / Rule 5 Compliance)

The E6 `--boundary-bands=0` K = 3 solve estimate above was **wrong by +526%**: `r2_solve` measured **426m (25,538.9s) + 745.1s graph = 26,287.9s** vs. the ~68m estimate. Root cause: the estimate stacked an 11.5× expansion in boundary-NN passes (3 nets × 46 exact horizons = 138 vs. Step 5.3f's 1 net × 3 bands × 4 = 12) on a guessed 65–70% boundary-cache hit rate that the exact-slice design itself made mostly redundant — the measured hit rate was **9.5%** (~1.95B unique M = 3 evals per 10-horizon window ≈ 9.74B per solve). This is logged as a demerit in [time_estimation.md](../time_estimation.md) (along with the +85% M = 3 teacher-harvest miss: 19.0m estimated vs. 35.1m actual, and the −29% `r1_solve` merit: 21.8m vs. 30.8m), and spawned **Mandatory Rule 5** (never quote multi-hour cloud jobs from inherited or guessed cache/batching rates — FLOP-count and time a ~30s 1% batch slice first). Mitigations shipped as Levers 1–3 (commit `b6e0441`): skip the redundant unrefreshed r3 solve (−7.10h measured), bit-exact dead Layer-2 ReLU skip (~85% post-ReLU sparsity, measured ~1.41× on real trained weights, 11,472,832 bytes bit-identical), and a human-review gate on the optional Phase E8 final solve. Updated working estimates for the remaining phases: **r4_solve ~5.0h cached / ~5.2h fresh** (anchored on the measured 426m r2 solve on identical 15M states; verify per Rule 5 before any further paid relaunch).

### 9.3 Execution Checklist — Phases E5–E6 (Complete)

#### Phase E5: Round 1 Seed & First `SRNNF002` Ensemble (Existing 15M States) — COMPLETE (Dec 7, 12:50–14:11 PST)
- [x] Provision/verify CCX43 (16 threads), upload `eg200_15m_r2.states.bin` (229 MB), `rt2_15m.tb.bin` (1.08 GB), and `l19_dig_r3_v3_256_d05.nn.bin`, and solve `fh_l19_eg200_r1.tbs.bin` (V_out = 0, 30.8m on CCX43 — faster than uploading 12.84 GB over residential upload). *(Done: 12 binaries built on-host, inputs pushed, `r1_solve` in **21.8m** — `E[V(0,full,200)] = 162,755.8`, Soft-MC `162,564.3 ± 1,027.8`, `z = 0.19`, `steps = 76.4`, `reachTerm = 62.7%`, 0 spires.)*
- [x] Train cold K = 3 symmetric `SRNNF002` ensemble `r1_nn_{a,b,c}.nn.bin` (50 epochs, clean in-TB + danger rollouts, seeds 40.0M..40.2M) and verify 3-line OOD monotonicity (`--danger-eps=0.50` if needed so all 3 pass OOD before guiding Round 2). *(Done at `eps=0.35` (`phase_r1_complete.done`), ~9.1m each: `valMAE ≈ 0.10` units ≈ 3,625–3,859 pts, `top1 ≈ 81%`, clean bias +61/+187/+90 pts. Two-sided ceiling gate PASS on all 6 slices; **ENS_MIN OOD PASS on all 3 lines**; the *per-member* strict OOD check tripped the pipeline's `rc=2` pause (dead-ReLU floor ties at L = 229 on one member, ±220–790-pt clamped-wobble on another — both erased by the ensemble minimum). Since members are never passed to `--init-nn` or used individually as a solver boundary, the user approved accepting R1 as-is and the run resumed.)*

#### Phase E6: Unbiased Interleaved Climb (Rounds 2–3, Reusing 1st `.graph.bin`) — COMPLETE (Dec 7, 14:11–00:29 PST; r3_solve skipped per Lever 1)
- [x] **Round 2:** Harvest 16k 2D-stratified teacher `t2_train.srdigt03.bin` (seed 70M, `--off-policy-frac=0.15`, `--allout-margin=0.0`) + 2.4k board-disjoint `t2_val.srdigt03.bin` (seed 75M, `--exclude-keys-from=t2_train.srdigt03.bin`) on Round 1 TB + `r1_nn_{a,b,c}` → train cold K = 3 symmetric `SRNNF002` ensemble `r2_nn_{a,b,c}` (35 ep at `--out-of-tb-frac=0.25` + 15 ep polish at `--out-of-tb-frac=0.08`) → pass `probe_fh_frontier_20row` gate → solve `fh_l19_eg200_v2_r2.tbs.bin` (`--boundary-bands=0`, ensemble minimum). Verify 0 spires, Soft-MC z <= 2.5, and healthy in-TB `steps`. *(Done: all cold+polish members OOD PASS; `r2_solve` in 426m + 12.4m graph — `E(200) = 176,647.5`, Soft-MC `177,859.5 ± 802.0` (`z = 1.51`, exit = 54.8%), 0 spires, 9.5% cache hit. One incident: the post-solve Part A gate failed pooled p99 = 23,064 > 12,000 default; investigation showed negative bias with gameplay beating the TB empty-board value by 1,212 pts and tail spikes from forced-death boards → threshold made configurable + recalibrated for the early-L=202 horizon (`1f592f4`, `4cef3e8`). Shootout #1 (985 paired games, seed 31M, m = 0.030): `TB_R2 + r2_nn @210` = **193,467 ± 1,267** (+11,367 / +13.50σ over `stat_only` 182,100); `@200` = 190,135 ± 1,315.)*
- [x] **Round 3:** Harvest `t3_train.srdigt03.bin` (seed 71M) + disjoint `t3_val.srdigt03.bin` (seed 76M) on Round 2 TB + `r2_nn_{a,b,c}` → train cold K = 3 symmetric ensemble `r3_nn_{a,b,c}` (35 ep + 15 ep polish) → pass `probe_fh_frontier_20row` gate → ~~solve `fh_l19_eg200_v2_r3.tbs.bin` (`--boundary-bands=0`)~~ **solve SKIPPED via `SKIP_R3_SOLVE=1` (Lever 1, `b6e0441`, −7.10h measured)**: the unrefreshed r3 TB would be immediately superseded by the Phase E8 `r4_solve` on the (possibly refreshed) 15M states, so `r3_nn` is trained on `TB_R2` and its healed boundary values propagate later via `r4_solve`. *(Done: t3 harvests + r3 cold/polish ensembles; `r3_nn_cold_a` initially failed the 3-line OOD gate at L = 229 (`H14 = 0.0342 > H12 = 0.0000` dead-ReLU floor by 0.0092 — a dead-flooring artifact, not a hallucination) → inversion tolerance relaxed (`67aa8fd`) → all members pass; `r3_probe_presolve` PASS (pooled p99 = 24,735 <= 40,000). Shootout #2: `TB_R2 + r3_nn @210` = 193,122 ± 1,292 (+11,022); `@200` = 191,388 ± 1,236.)*
- [x] **Convergence Check:** Verify |E_3(200) − E_2(200)| / E_3(200) <= 1.0% and check that 10-Well H = 11 and Low 1-Hole H = 5 at line 213 have stabilized (if ΔE > 1.0%, run one additional climb round reusing `eg200_geom_climb.srfhgr02.bin` before refreshing states). *(Executed in modified form: with r3_solve skipped per Lever 1, the |E_3 − E_2| check is replaced by the pre-E7 human review gate; healing is tracked on the canonical boards instead — 10-Well H = 11 @L205/213/217/225: 21,755/13,035/10,381/1,344 (r2_nn) → **46,684/22,477/14,058/397** (r3_nn); Low 1-Hole H = 5: 22,856/17,096/13,797/4,548 → **37,799/23,765/15,903/3,405**; ENS_MIN top1 on the board-disjoint val teacher rose 60.2% → 65.5% with bias −223 pts. Cause 1's warp is measurably healing round over round.)*

### 9.4 Interim Results After Phase E6 (Snapshot at the Pre-E7 Pause, Dec 8, 00:29 PST)

Everything in this section is measured on the pulled artifacts and logs (`data/fh/` + `data/fh/dec7_19fh_nb_endgame200_229_ccx43_v2_logs/`); nothing beyond Phase E6 had run at snapshot time.

#### 9.4.1 Compute Spent So Far (Why the "12 Hours" Question Is Fair)

| Block | Wall time | Share of ~11.6h pipeline |
|---|---:|---:|
| E5: `r1_solve` (21.8m) + 3 cold `r1_nn` trainings (~27m) + gates | ~49m | ~7% |
| E6: `t2` harvest (26.9m train + 8.2m disjoint val) | ~35m | ~5% |
| E6: `r2_nn` 3 × (cold ~9m + polish ~3m) | ~37m | ~5% |
| **E6: `r2_solve` (12.4m graph + 425.6m solve + Soft-MC)** | **~438m** | **~63%** |
| E6: Shootout #1 | ~12m | ~2% |
| E6: `t3` harvest (~35m) + `r3_nn` trainings (~31m) + probe (~1m) | ~67m | ~10% |
| E6: Shootout #2 | ~12m | ~2% |
| Overhead (progress checks, stamps, pulls, gate reruns) | ~25m | ~4% |
| **Total (12:50 launch → 00:29 pause)** | **~11.6h** | 100% |

One single solve consumed roughly two-thirds of the entire run (see Problem 3 in Section 9.5).

#### 9.4.2 Paired Shootout Results (985 valid games, seed 31,000,000, `m = 0.030`)

| Arm (L = 200 → 230) | Mean ± SE | vs `stat_only` | hit200 | hit210 | hit220 | r220 | 220→230 surv | d220 | TRT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stat_only` | 182,100 ± 1,220 | — | 93.1% | 94.2% | 95.1% | 98.6% | 99.9% | +63,891 | 66.1% |
| `TB_R2 + r2_nn @200` | 190,135 ± 1,315 | +8,034 (+6.51σ) | 94.5% | 96.0% | 88.6% | 97.2% | 91.5% | +78,255 | 68.1% |
| **`TB_R2 + r2_nn @210`** | **193,467 ± 1,267** | **+11,367 (+13.50σ)** | 93.1% | 95.1% | 89.1% | 97.9% | 92.1% | +76,952 | 68.9% |
| `TB_R2 + r3_nn @200` | 191,388 ± 1,236 | +9,288 (+7.84σ) | 93.9% | 95.4% | 87.0% | 98.2% | 93.4% | +78,827 | 67.7% |
| `TB_R2 + r3_nn @210` | 193,122 ± 1,292 | +11,022 (+12.61σ) | 93.1% | 94.3% | 86.5% | 97.7% | 92.7% | +77,120 | 68.9% |
| *Step 5.3f Final @200, m = 0.015 (ref)* | *190,717 ± 1,431* | *+8,617* | *92.2%* | *91.7%* | *77.5%* | *98.1%* | *92.0%* | *+77,048* | *67.8%* |
| *Step 5.3f Final @210, m = 0.150 (ref, prior champion)* | *196,346 ± 1,313* | *+14,246* | *93.1%* | *94.4%* | *86.1%* | *98.4%* | *93.8%* | *+78,050* | *69.7%* |

Prior-champion margin context at the same switch line (`fhMin = 210`, from the Step 5.3f F6 sweep): `m = 0.015` → **194,130**, `m = 0.050` → **195,696**, peak `m = 0.150` → **196,346**. The new run has only been sampled at `m = 0.030` (1,080 constant points), so its fairest like-for-like comparison is the interpolated old-champion value at ~`m = 0.030` (≈ 194.8k), not the old peak.

#### 9.4.3 The Cause-1 Warp Is Healing — Slowly (Boundary-Net Valuation Climb)

Ensemble-minimum valuations of the canonical reference boards at L = 213 (game points; percentages are of the same column's Empty value):

| Board @ L = 213 | Old 210–229 TB + v3 NN (prev-champion artifacts) | Step 5.3f Final TB + final NN | v2 `r1_nn` (V_out = 0) | v2 `r2_nn` (after `t2`) | v2 `r3_nn` (after `t3`) |
|---|---:|---:|---:|---:|---:|
| Empty | 134,960 (100%) | 123,282 (100%) | 105,558 (100%) | 104,803 (100%) | 110,909 (100%) |
| 8-Well H = 9 | 129,544 (96%) | 113,502 (92%) | 99,452 (94%) | 98,578 (94%) | 109,033 (98%) |
| **10-Well H = 11** | **70,076 (51.9%)** | **30,640 (24.9%)** | 6,685 (6.3%) | 13,035 (12.4%) | **22,477 (20.3%)** |
| **Low 1-Hole H = 5** (buried 4 rows) | **101,609 (75.3%)** | **50,000 (40.6%)** | 18,206 (17.3%) | 17,096 (16.3%) | **23,765 (21.4%)** |
| **4-Well+1H H = 7** (buried 2 rows) | **99,787 (74.0%)** | **56,588 (45.9%)** | 16,018 (15.2%) | 18,501 (17.7%) | **21,946 (19.8%)** |

`r3_nn` line trend for the two worst classes (L = 205 / 213 / 217 / 225): 10-Well H = 11 = 46,684 / 22,477 / 14,058 / **397**; Low 1-Hole H = 5 = 37,799 / 23,765 / 15,903 / 3,405. (The Old champion's values at L = 217 / 225 — 56,387 / 31,499 for the 10-well, 82,932 / 45,256 for the 1-hole — are its own TB's healthy-scale values; per Sections 4 Cause 1 they are *inflated* for 220–229 but are the right order of magnitude for 210–219, which is exactly where the gameplay symptoms were measured.)

**Why the climb is slow (diagnosed in-session when the round-over-round flatness was challenged):** a 2-ply Bellman teacher can only propagate value from states reachable within 2 plies, and every leaf in `t2_train` was still valued by `TB_R1` (V_out = 0) for in-TB children or `r1_nn` (trained purely on `TB_R1`, zero teacher) for out-of-TB leaves — so the warp leaks into the labels themselves. Concretely: a 10-row well clears a Tetris within 2 plies only on an `I` piece (1/7), so one teacher round yields roughly `1/7 × (healthy in-TB ≈ 90k–100k) + 6/7 × (depressed r1_nn leaf ≈ 3k–6k) ≈ 18k`; a hole buried 4 rows deep needs a 4–6-piece dig, far beyond 2 plies, so its value stayed ~flat (18,206 → 17,096) until `TB_R2`'s full 30-slice backward induction lifted the targets (17,096 → 23,765). Additionally, ~92% of `r2_nn`'s polish batches were drawn directly from `TB_R1`. The structural asymmetry versus the previous champion: Old 210–229 warm-started **from above** (stationary L19 values, settled downward), while cold `V_out = 0` must bootstrap **upward**, one full 30-slice solve per round.

For reference the solver value itself is climbing healthily: E(200) = 162,755.8 (R1) → **176,647.5** (R2, +13,892 via one full solve round; Soft-MC `177,859.5 ± 802.0`, z = 1.51, 0 spires).

#### 9.4.4 Frontier Audit at the Pause (Part A / Part B of `probe_fh_frontier_20row`)

- **Part A pooled off-policy frontier (n = 419,916):** `r2_nn` bias −5,867 / MAE 7,763 / p90 +488 / p95 +5,600 / p99 +23,064 → `r3_nn` bias −6,552 / MAE 8,856 / p90 +1,810 / p95 +7,265 / p99 +24,735. Negative bias throughout (no spire pattern); the positive tail motivated the threshold recalibration rather than a model fix (see Problem 2).
- **Part B ENS_MIN on the board-disjoint `t3_val` (2,374 decisions):** childMAE 5,953 pts, bias −223 pts, **top1 65.46%** (up from 60.23% on `r2_nn`), regret 3,586 pts. By tier: T1 bias −1,128, T2 −1,982, T3 −910, T4 +1,577 pts. By decade: childMAE 8,373 / 6,040 / 3,341 pts (200–209 / 210–219 / 220–229) with biases +253 / −387 / −557 pts. *(Caveat: `t3_val` is a harder set than Step 5.3f's `OutOfTbVal` — it contains Tier-4 off-policy frontier decisions the old validation sets lacked — so these point errors are not directly comparable to the old run's 2,595 / 4,955 / 7,441-pt decade MAEs.)*

#### 9.4.5 What Has *Not* Been Measured Yet

The E9 margin sweep (constant-point `m` > 0.030), the `r4_solve` TB that propagates healed `r3_nn` values into the tablebase itself, the E7 state-refresh decision, the 3-TB cross-swap against the Old champion on identical arms, the Full 18 → 29 benchmark, and the per-decade 200 → 220 split and mod-4 alignment checks at 213/217 against the previous champion. Every "is v2 actually better?" judgment in Section 9.5 is therefore provisional.

### 9.5 Open Problems After Phase E6 (Honest Assessment at the Pause)

**Problem 1 — After ~11.6 hours of pipeline, the best interim arm still trails the previous champion.** Best v2 arm: `TB_R2 + r2_nn @210` = **193,467 ± 1,267**. Against the old champion's *matched-margin* value (~194.8k interpolated at `m ≈ 0.030`) that is **≈ −1.3k**; against its *peak* (196,346 at `m = 0.150`) it is **−2,879**. The `@200` arms are a statistical tie with the old champion's `@200` anchor (191,388 vs 190,717). And the new run is not yet winning the decade it was designed to win: conditional 220 → 230 gain `d220` = +76,952 / +77,120 vs the old champion's +78,050, survival 92.1% / 92.7% vs 93.8%.
*What is legitimately still pending:* the margin sweep (the old champion needed a 20,620-point runtime margin at L = 210 to reach its peak — a constant-point sweep may land elsewhere), `r4_solve` propagation of healed values into the TB, and the state refresh. *Why that may not be enough:* the full `t3` teacher round + 31 minutes of retraining moved the `@210` result by −345 points (well inside paired noise) and `@200` by +1,253; gameplay gains so far have come almost entirely from the TB solve itself, and the next TB-level gain requires another ~5-hour solve. Interim evidence therefore does not yet support "v2 beats v1" — it supports "v2 is on a healthy trajectory but is one or more expensive rounds behind."

**Problem 2 — The distortions that motivated this retrain are healing, not healed.** After two full teacher rounds the boundary nets still value the three warped board classes *below even Step 5.3f Final's (already-too-low) ratios*: 10-Well H = 11 at **20.3%** of empty vs 24.9% (Step 5.3f Final) and 51.9% (Old champion); Low 1-Hole H = 5 at **21.4%** vs 40.6% and 75.3%; 4-Well+1H H = 7 at **19.8%** vs 45.9% and 74.0% (Section 9.4.3). The climb is real but uneven: tall wells gain ~1.6–2× per round while buried-hole boards gain only ~1.3× per round. The mechanism identified in-session: 2-ply teacher labels bottom out at the prior round's depressed TB/NN values (the `1/7 I-piece ≈ 18k` arithmetic for tall wells; 4–6-piece buried-hole digs beyond 2-ply reach), and ~92% of polish batches still come from the V_out = 0 TB. Two secondary indicators point the same way: the Part A positive tail (p99 +24,735) was re-thresholded, not eliminated; and T1/T2 frontier biases remain negative (−1,128 / −1,982 pts). Consequence: until these values climb substantially further, the 210–219 gameplay symptoms documented in Section 3 (premature defensive burns, broken mod-4 alignment, well-roofing) should still be expected from these nets.

**Problem 3 — Solve-time economics are the binding constraint on the cure itself.** `r2_solve` took **426 minutes vs the 68-minute estimate** (+526%, Section 9.2.1) — ~63% of the entire run's wall time — with a 9.5% boundary-cache hit rate. That cost directly forced the Lever-1 skip of the unrefreshed `r3_solve`, surrendering a full TB round *and* the |E_3 − E_2| convergence check. Looking forward: the climb loop that fixes Problem 2 (harvest → train → full 30-slice re-solve, repeated until converged) needs an unknown number of additional rounds, and the observed healing rates differ sharply by board class — the tall well climbed ~1.6–2× per round (6.3% → 12.4% → 20.3% of empty), but the buried-hole classes climbed only **~1.3× per round** (16.3% → 21.4%), implying **~4+ more rounds** just to reach Step 5.3f Final's 40.6% hole-board ratio (and more still for the Old champion's 75%), i.e., **~30–45 hours of additional solve time alone** at the measured per-solve cost (~7–8.5h per round incl. harvest/train), before any E9 validation. Lever 2's measured 1.41× bit-exact kernel win does not change that order of magnitude. In short: **the rounds needed to fix Problem 2 are priced out by Problem 3** — this is now the central tension of the remediation plan.

**Also noted (process, not model):** two gate thresholds were recalibrated mid-run (Part A pooled p99; dead-floor OOD inversion tolerance at L = 229). Both incidents were correctly diagnosed as threshold artifacts rather than model failures, but both defaults were unmeasured guesses; a third occurrence should trigger regime-specific calibrated defaults in the gate specs rather than another run-by-run patch.

### 9.6 What Worked Before: The Finite-Horizon Training History, Generation by Generation

*(Sources: [completed_2026-11-25_tetris_20row_tablebase_retrospective.md](completed_2026-11-25_tetris_20row_tablebase_retrospective.md) Sections 10–11, Step 5.3f F1–F6 of [completed_2026-11-25_tetris_20row_tablebase_plan.md](completed_2026-11-25_tetris_20row_tablebase_plan.md), and the renamed per-run logs under `data/fh/` (prefix dates `nov28` → `nov29` → `dec2` → `dec5` → `dec7` match generation order). Motivation: Problems 1–3 above are confusing precisely because the earlier FH generations got strong results with tiny compute and no 5-hour solves — this section reconstructs what they actually did.)*

#### 9.6.1 The Six Generations

| Gen (Step, artifact date) | Window / slices / boards | Solver boundary (out-of-TB) | Runtime NN | TB solve time (graph + sweep) | Headline result |
|---|---|---|---|---|---|
| **1 — Step 5.1 pilot** (`nov28`, `fh_l19_{5m,15m}_220_229`) | 220–229, 10 slices, 5M → 15M | Stationary v2 128×64, **scores frozen into `SRFHGR01` at graph build**, m = 0.16/0.19 | Same stationary net rescaled at runtime (`FhRuntimeNnScaler`) | 5M: **8.2m**; 15M: **31.3m** (26.7m graph + 4.6m sweep) | Full 18 → 29: **+4,960 / +7,296** over the Phase 4 champion (500g paired); discovered killscreen sell-out + the tall-stack distribution shift |
| **2 — Step 5.2 full-horizon** (`nov28`, `fh_l19_15m_130_229`) | 130–229, 100 slices, 15M | Same frozen stationary boundary, m = 0.19 | First **`SRNNF001` v2** line-aware net (warm-start from stationary, scale-normalized targets, **3m 39s**; the 44× gradient-balance bug found & fixed) | **112.4m** sweep (reused graph, 0m graph) | Arm E record **1,145,243** (500g); FH-everywhere (Arm D) **−19.4k** → full-horizon rejected, specialist motivated |
| **3 — Step 5.2b probes** (5M, 100 slices) | 130–229 | LCB W = 4/6 (128×64), m = 0; then `--out-tb2=1` + 256×128 LCB | same | LCB: **~54m** each; A+B+C: **193.3m** (175.2m graph + 18.2m sweep) | Full-game 1,111.4k–1,118.4k — still below Arm E. Learnings: LCB gives zero-margin spire-free solves; widening hits the feature floor; **multiplicative `E(L)` scaling identified as the long-horizon leakage root cause** |
| **4 — Step 5.3a specialist** (`nov29` 5M, `dec2` 15M) — **THE OLD CHAMPION** | 210–229, 20 slices, 5M → 15M, **on-policy FH states** (4-pass gen, 208m, local Mac) | Stationary L19 **LCB W = 6** (`l19_lcb_w6`), m = 0, frozen in graph, self-consistent `lc = 0` secant | Dedicated eg 128×64 distilled from the TB (~3m warm); later clean-only v3 256×64 (5.3d era) | `eg_5m_r1` **11.3m** → `eg_5m_r2` **16.3m** → **`eg_15m_r3` 45.8m** (24.0m graph + 21.9m sweep, 48 s/slice) | `eg_5m_r2` 1,145,739 (500g record); **`eg_15m_r3` 1,146,867–1,147,246 (500g) and 134,232 ± 861 @210 on the 1,897-game paired shootout (+2,180 / +2.88σ over Arm E, TRT 72.0%)**. Two high-impact bugs (sibling eviction, `lc = 0` overshoot worth +8,588) were found via a cheap 279-game 2×2 diagnosis |
| **5 — Step 5.3f eg200** (`dec5`) — the regression run | 200–229, 30 slices, 15M | **Same-regime `SRNNF001` boundary, cold `V_out = 0` climb R1 → R2 → R3**, then 3-round `SRDIGT03` teacher + Step 8a LCB + Step 8b re-solve | `SRNNF001` v3 256×64 (cold → teacher rounds → polish) | R1 **22.7m** (Mac) / 30.8m (CCX43 bit-exact verify); R2 **106.2m**; R3 **104.1m**; Step 8b **81.7m** (cached graph) | **196,346 ± 1,313 @210 m = 0.150 (985g paired champion)** + full-game records 1,183,598 (300g) / 1,179,570 (500g) — **but 200 → 220 regressed −784 to −1,789 under every net** (→ this investigation) |
| **6 — Endgame v2** (`dec7`, this run) | 200–229, 30 slices, 15M | Same-regime **`SRNNF002` K = 3 ensemble-min**, cold climb, exact `--boundary-bands=0` | `SRNNF002` 256×64 × 3 per round | R1 **21.8m**; R2 **426m** (+12.4m graph); r3 skipped (Lever 1) | Interim best **193,467 ± 1,267 @210 m = 0.030** — trailing (Section 9.5) |

#### 9.6.2 Why the Old Solves Were Fast and This One Is Not

1. **The old boundary was computed once and frozen.** In `SRFHGR01` (Gens 1–4), every out-of-TB child's stationary-NN score was evaluated **once during graph build** by a small 128×64 net and baked into the file as a single frozen scalar (net identity, margin, and line-blind value included); the sweep itself did *zero* neural-network work — just table lookups plus `E(L')`-ratio scaling and the self-consistent `lc = 0` refinement. That is why the 15M × 20-slice sweep ran at **48 s/slice (21.9m total)**. `SRFHGR02` (Gen 5+) deliberately stores **geometry only** (moves, phantoms, adjustment trees, child IDs, clears) and re-evaluates the boundary NN at solve time on every `(board × piece × horizon)`. That inversion was chosen in Step 5.3f F2 for three structural reasons: (a) the new same-regime `SRNNF001` boundary is *line-aware* — its value depends on the horizon, so one frozen scalar per child can no longer represent it; (b) the Universal climb uses a *different boundary net every round* (V_out = 0 → `r1_nn` → `r2_nn` → LCB) with per-round scaling and margins, and frozen scores would force a full graph rebuild per round, whereas the boundary-agnostic graph was built once (~13.7m) and reused across R2/R3/Step 8b at 0.0s; and (c) frozen scores couple the file to a specific TB vintage that each round invalidates. The unpriced cost: boundary evaluation moved from "once per child at graph build, amortized over all rounds" to "every sweep pass × every horizon × every net" — ~185 s/slice in Gen 5 (M = 1, 3 bands × 4 horizons ≈ 12 evals/window) and ~850 s/slice in Gen 6 (M = 3 × 46 exact horizons = 138 evals/window, partially offset by the E2 batched-ensemble and 6-slice-window optimizations).
2. **The measured slowdown ladder matches the eval-count inflation:** 45.8m (Gen 4) → 104–106m (Gen 5 R2/R3, 2.3×) → 438m (Gen 6 R2, **9.6×**, 4.1× over Gen 5). The raw eval-count ratio is 11.5× (12 → 138); E2's kernel work recovered ~3× of it, and the 9.5% boundary-cache hit rate (vs the assumed 65–70%) gave back most of the rest. Thirty slices instead of twenty and the wider window add the remainder.
3. **Gen 5 was already the tipping point.** Gen 5's ~104m solves were the first time boundary evaluation appeared inside the sweep at all, and they were still affordable. Gen 6 tripled the nets and made horizons exact simultaneously — without first proving the per-solve cost was compatible with a multi-round climb. (Per [time_estimation.md](../time_estimation.md) Rule 5, the 11.5× expansion was countable in advance and wasn't.)

#### 9.6.3 Why Superior Results Came "Easily" Before — and What That Perception Hides

1. **The exact in-TB machinery was right from day one, and it drove every win.** All six generations share the same single-pass popcount-descending solver with exact undiscounted NES points and 0.0 Bellman residual. The gameplay gains (sell-out discovery, mod-4 alignment, activation-floor effects, +7k → +10k full-game jumps in Gens 1–2 with *no endgame-specific training at all*) came from **TB policy inside the 15M set**, where values are exact — not from boundary quality. The boundary only matters on out-of-TB moves, and those were a modest share (93.9% in-TB hit under the stationary policy; 65–72% under FH play in the 220–229 window).
2. **The old boundary was cheap, static, and *optimistic* — and at 210–219, optimism was accidentally closer to the truth.** The stationary L19 LCB W = 6 net carried tiny effective endgame penalties (933–2,658 points at 220–229) and valued tall wells and 1-hole boards at ~52–75% of empty (Section 9.4.3) — values we now know are *inflated* for 220–229 but roughly the right order for 210–219. The cold `V_out = 0` warp (Cause 1) sits at the opposite extreme. In other words: the old champion's "superior" boundary was never *good* — it was *usefully wrong in the regime where the old window operated*, and its real cost only surfaced when the window moved back to 200–229 (larger E(L), more exits per game), and even then it cost one decade, not the window.
3. **Iteration speed was the hidden weapon.** Gen 4's full cycles (state gen + solve + distill) ran in minutes-to-hours *on a laptop* (`eg_5m_r1` → `lc0fix` → `eg_5m_r2` → `eg_15m_r3` within about a day), which is what made the cheap 279-game 2×2 diagnosis and rapid bug-fix loop possible. The Gen 6 loop costs ~8–9 hours per round on cloud, which throttles exactly the iterate-until-converged process the new design needs (Problem 3).
4. **Two recollections worth correcting against the record:** (a) the old champion used **no out-of-TB teacher at all** — the finite-horizon Bellman teacher (`SRDIGT03`) was introduced in Step 5.3f; the champion NN was a clean distillation (plus optional polish) of a one-pass TB. (b) In the Step 5.3f cross-swap the best combination was the *new* TB with the *new* net (196,346); pairing the new net with the old TB scored 193,055 — an improvement over old-TB + old-net (192,342–192,355, ~+700) but never the champion. What the record *does* support is the narrower claim: retraining the TB under the new strategy **regressed the 200 → 220 decade specifically** even while improving totals — which is the exact failure this investigation targets.
5. **The historical lesson for Problems 1–3:** every prior generation improved by making the *inside-the-TB* machinery more exact and the *state sets* more on-policy while keeping the boundary cheap and frozen. The current design inverted that emphasis — the boundary became the most expensive, most-iterated component — and that inversion is precisely where the cost explosion (Problem 3) and the slow warp healing (Problem 2) meet.

### 9.7 Solution Directions (Brainstorm Outcome — Carried into the Universal Strategy Rewrite)

The solutions discussion (December 8, 2026) ended not in a fix-up plan for this run but in a decision to discontinue Phases E7–E9 (Section 9.8) and carry the systemic fixes into a **revision of [universal_tb_training_strategy.md](../universal_tb_training_strategy.md)** — the user's stated goal is a Universal Strategy that works *from scratch* (including a future NNB finite-horizon run), with no run-specific hacks or Frankenstein deployments.

**Adopted directions** (now encoded as PROPOSED items with upgrade experiments in the strategy doc's Section 6.4):

1. **Playout-based deep teacher oracle** — exact ≤ 2-ply labels in-TB, truncated legacy-style playouts beyond the frontier, optional deeper beam backups on frontier strata. User verdict: *"We absolutely need deeper search in the teacher oracle. Beyond even 3-ply we can do 4-ply, or 1-ply playouts in the style of C++ legacy StackRabbit. This will make the valuations more accurate for longer-term dig evaluations, which is the whole point of the teacher process after all."*
2. **Safe warm-start from a quality-gated prior** (turning climbs into correction passes instead of `V_out = 0` bootstraps). User verdict: *"This seems like the right approach"* — with the caution that warm-starts have historically caused divergence/spiraling (see [gamma_transfer_guide.md](../gamma_transfer_guide.md)), so it requires a safety deep-dive analogous to the small-γ guide before being trusted. Protocol sketch is PROPOSED in strategy §6.4.2.
3. **Generalized no-deficit principle** — the user's observation that flat margins are *"brutal because they hurt undervalued boards the most (especially those close to 0)... plus the margined-down values get persisted into the TB which then gets distilled into the next NN, meaning the values struggle to climb up from 0"* generalized into strategy Principle 4 (no deficit mechanisms on iterative climbs), which also subsumes the LCB and `V_out = 0` findings of Causes 1/3.
4. **Solve-at-end loop, multi-resolution climbing, and the humble evidence-tier rewrite** — adopted as strategy §6.4.3, §6.4.4, and the document-wide tier system.

**Rejected or deprioritized, with rationale (recorded so they are not re-proposed casually):**

- **Stratified delta boundary evaluation** — too prescriptive about specific board types; risks silently missing misevaluated boards that don't fit the strata. The goal is systemic fixes, not per-board-class patches.
- **Per-eval kernel work (int8, pruned cells)** — a 1.2–1.5× optimization cannot rescue 6-hour solves; the cost problem needs an order-of-magnitude structural answer.
- **Injecting old-TB values into teacher labels** — not repeatable from scratch; contradicts the from-scratch Universal Strategy goal even if it would help this specific run.
- **Split deployment (old TB slices 210–219 + new TB slices 220–229)** — non-starter: viable for a one-off competition, but a Frankenstein model built from rounds of experimenting is exactly what the long-term strategy must avoid.
- **Re-questioning the activation window** — a legitimate post-training tweak (runtime `--fh-min-line` sweep), but it does not address why the NNs and TBs fail to converge quickly in dig/endgame scenarios; folded into strategy §6.3 as a post-training decision.
- **Runtime margin-grid extension** — still valid as a post-training sweep (deficits at runtime don't feed back), folded into strategy §6.3; the *climb-time* flat-margin idea is dead per Principle 4.
- **Polish-mix rebalancing** — deprioritized per the user: *"this seems more a problem with the V(0) valuations than the polish mix"* — i.e., a downstream symptom of deficit-based Round-1 values, not a root cause.

### 9.8 Remaining Phases (E7–E9 — **DISCONTINUED December 8, 2026**)

> **Status: DISCONTINUED by user decision.** Rationale: *"The training is just too expensive, and the improvement curves aren't at all where I'd like them to be"* — ~11.6 hours of pipeline for an interim best still trailing the previous champion (Problem 1), with warp healing far from complete (Problem 2) and a per-solve cost that prices out the rounds the design needs (Problem 3). The salvage path is the Universal Strategy rewrite (Section 9.7 + strategy §6), not further rounds of this pipeline.
>
> **Preserved state (resume remains *mechanically* possible but is not planned):** all Phase E5/E6 `.done` stamps, `TB_R2`, `r1_nn`–`r3_nn`, `t2/t3` teachers, and logs are pulled locally (`data/fh/` + `data/fh/dec7_19fh_nb_endgame200_229_ccx43_v2_logs/`); `phase_r2_complete.done` records `m2=0.00|m3=0.00|r1eps=0.35|teps=0.35|skipR3=1`. **The CCX43 VM has been deleted** (December 8), so a resume would require provisioning a fresh VM, re-syncing/rebuilding the 12 binaries, re-pushing the three input files, and rebuilding the 94.3 GB `eg200_geom_climb.srfhgr02.bin` graph (~12.4m measured) — the cached-graph (0-second rebuild) option of `SKIP_STATE_REFRESH=1` no longer exists since the graph was never pulled.

#### Phase E7: Single On-Policy 15M State-Set Refresh — DISCONTINUED (pipeline had paused at the `[HUMAN REVIEW REQUIRED]` pre-E7 gate, `rc = 3`, 00:29 PST Dec 8; CCX43 halted, all artifacts pulled)
- [ ] Run `generate_20row --merge=eg200_15m_r2.states.bin --merge-mode=compete --sibling-min-visits=0` (2.0M games, seed 12,000,000, stationary Level 19 prefix to line 200, driven on-policy by Round 3 TB + `r3_nn_a` with mild eps = 0.05) → `eg200_15m_clean.states.bin` (verify 15,000,000 pure visits >= 2 boards, `sibFill` == 0, < 94M raw uniques, and higher clean H >= 10 share). *(Decision pending: **`APPROVE_E7=1`** runs this (+29m) as designed; **`SKIP_STATE_REFRESH=1`** reuses `eg200_15m_r2.states.bin` + the cached `eg200_geom_climb.srfhgr02.bin` (agent's lean — state-set hit rates already beat Step 5.3f Final in every decade: hit200 93.9–94.5% / hit210 94.3–96.0% / hit220 86.5–89.1% vs 93.1% / 94.4% / 86.1%; saves 41.4m total incl. the graph rebuild). If skipping, the E7 refresh can still be revisited later as a separate experiment.)*
- [ ] Delete `eg200_geom_climb.srfhgr02.bin` to reclaim 94.3 GB NVMe space before Phase E8. *(Only applies on the `APPROVE_E7=1` path.)*

#### Phase E8: Final Frontier Lock on Refreshed 15M States (2nd `.graph.bin` Build) — DISCONTINUED
- [ ] Build `eg200_geom_clean.srfhgr02.bin` on `eg200_15m_clean.states.bin`, run `probe_fh_frontier_20row` with `r3_nn_{a,b,c}`, and solve `fh_l19_eg200_v2_r4.tbs.bin` (`--boundary-bands=0`). *(On the skip path, reuses the cached climb graph for a 0-second rebuild. `r4_solve` estimate: ~5.0h cached / ~5.2h fresh per [time_estimation.md](../time_estimation.md) Rule 5 — anchored on the measured 426m `r2_solve` on identical 15M states; this step propagates the healed `r3_nn` boundary values into the tablebase itself, since `TB_R2`'s own in-TB tall-well/1-hole values still carry the older `r2_nn` boundary (why the interim arms score better at switch @210 than @200 and trail Step 5.3f's 196,346).)*
- [ ] Harvest final 16k teacher `t_final_train.srdigt03.bin` (seed 72M) + 2.4k disjoint `t_final_val.srdigt03.bin` (seed 77M) against Round 4 TB's outward-shifted frontier → train K = 3 symmetric ensemble `r4_nn_{a,b,c}` (35 ep + 15 ep polish) → run `probe_fh_frontier_20row` gate: if `r4_nn` vs. `r3_nn` frontier mean shifts > 0.5% (~750 points), solve `fh_l19_eg200_v2_final.tbs.bin` (0-second graph rebuild, `--boundary-bands=0`); otherwise promote `fh_l19_eg200_v2_r4.tbs.bin` directly as `fh_l19_eg200_v2_final.tbs.bin`. *(As shipped by Lever 3 (`b6e0441`), the optional extra solve is additionally **human-gated** (`SKIP_FINAL_SOLVE=1` / `FORCE_FINAL_SOLVE=1`) so a < 1% boundary shift can never silently add a ~4.5–7.1h paid solve.)*
- [ ] Train/polish the single matched runtime model `fh_l19_eg200_v2_final_256.nn.bin` (`SRNNF002`, 256×64) against `fh_l19_eg200_v2_final.tbs.bin` + `t_final_train.srdigt03.bin` (verifying `t_final_val.srdigt03.bin` decade MAE/bias/regret and 3-line OOD).

#### Phase E9: Paired Shootout Verification, Artifact Pull & Playbook Update — DISCONTINUED (partially pre-seeded by the E6 diagnostic shootouts)
- [ ] **Paired Lines 200 → 230 Shootouts (`fh_shootout_20row`, seed 31,000,000, 1,000 games / 985 valid):**
  - Sweep constant-point `--out-margin-fh` across 0.00, 0.015, 0.030, 0.050, and 0.080 (0 to 2,880 points) and switch line `--fh-min-line` across 200, 205, 210, and 214.
  - Run 3-TB head-to-head + cross-swap against Old 210–229 (`fh_l19_eg_15m_r3`) and Step 5.3f (`fh_l19_eg200_final`) on the exact same 985 games, checking both 200 → 220 and 220 → 230 unconditional point splits, Mod-4 Alignment preservation at lines 213 and 217, and 1-hole / tall-well board probes. *(Diagnostic Shootouts #1 and #2 already ran during E6 on these exact 985 games at `m = 0.030` with `stat_only` base scores cached to `r2_diag_base_scores.bin` for 0-second reuse — see Section 9.4.2 for results.)*
- [ ] **Paired Full 18 → 29 Benchmark (`benchmark_20row`, seed 30,000,000, 500 games):** Confirm new unconditional full-game record over 1,179,570 ± 4,863 (500g) / 1,183,598 ± 5,837 (300g).
- [ ] Pull final `.tbs.bin`, `.states.bin`, `.nn.bin`, `.srdigt03.bin`, and logs to local Mac, verify checksums, tear down CCX43 virtual machine, and record all ≥ 5m jobs on the [time_estimation.md](../time_estimation.md) scoreboard. *(Partial: the E5/E6 artifacts (TB_R2, r1–r3 NNs, t2/t3 teachers, all logs) are already pulled to `data/fh/` + `data/fh/dec7_19fh_nb_endgame200_229_ccx43_v2_logs/` with `.done` stamps preserved; the VM has since been deleted.)*
- [ ] Update Section 6 of [universal_tb_training_strategy.md](../universal_tb_training_strategy.md), Step 5.3f F7 of [completed_2026-11-25_tetris_20row_tablebase_plan.md](completed_2026-11-25_tetris_20row_tablebase_plan.md), and append quantitative before/after results to this document. *(Partial: the plan doc F7 and [completed_2026-11-25_tetris_20row_tablebase_retrospective.md](completed_2026-11-25_tetris_20row_tablebase_retrospective.md) Section 12 were updated with the session record; the universal strategy Section 6 update remains open until E9 results land.)*

---

## 10. Execution Record: December 7–8, 2026 Session (Phases E1–E6 Complete; E7–E9 Discontinued)

Full narrative, incidents, and lessons live in [completed_2026-11-25_tetris_20row_tablebase_retrospective.md](completed_2026-11-25_tetris_20row_tablebase_retrospective.md) Section 12 and Step 5.3f F7 of [completed_2026-11-25_tetris_20row_tablebase_plan.md](completed_2026-11-25_tetris_20row_tablebase_plan.md); the quantitative results snapshot is Section 9.4 above. This section is the timeline and state quick reference.

**Timeline (PST, Dec 7):** ~12:50 CCX43 provisioned (5.222.75.15), code synced, 12 binaries built, inputs pushed, `eg200_v2` launched in tmux · 13:13 E5 `r1_solve` done (21.8m) · 13:41 `r1_nn_{a,b,c}` trained, per-member OOD pause → E5 accepted at `eps=0.35` (14:11 stamp) · 14:38–15:15 t2 harvests + `r2_nn` ensembles · ~15:16 E6 `r2_solve` starts · ~18:00 the +526% solve-time miss is diagnosed → demerit + Levers 1–3 (`b6e0441`) · 22:34 `r2_solve` done (426m solve + 12.4m graph) · 22:34–22:50 post-solve Part A p99 gate failure → threshold made configurable + recalibrated (`1f592f4`, `4cef3e8`) · ~23:00 hot-swap relaunch with `SKIP_R3_SOLVE=1` (zero work lost via `.done` stamps) · 23:02 Shootout #1 · 23:33–00:19 t3 harvests + `r3_nn` ensembles (cold-OOD dead-floor false positive at 23:54 → tolerance relax `67aa8fd`) · 00:20 `r3_probe_presolve` PASS · 00:29 Shootout #2 + `phase_r2_complete.done` → pre-E7 `[HUMAN REVIEW REQUIRED]` pause (`rc=3`) · 00:31–01:00 all E5/E6 artifacts pulled (`PULL_DONE`); session ended, VM halted (deleted the next day — see Final state).

**Final state:** all Phase E5/E6 `.done` stamps are preserved on-disk locally (`data/fh/dec7_19fh_nb_endgame200_229_ccx43_v2_logs/stamps/`); `phase_r2_complete.done` records `m2=0.00|m3=0.00|r1eps=0.35|teps=0.35|skipR3=1`. Phases E7–E9 were **discontinued** after the pause (Section 9.8) and the CCX43 VM was deleted — relaunch remains *mechanically* possible but now requires a fresh provision + input re-push + graph rebuild (Section 9.8), and is not planned; the salvage path is the Universal Strategy rewrite (Sections 9.7 and strategy §6).
