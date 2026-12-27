# 10 Hz 18-Frame Real-Time Next-Box Improvement Plan (JIT Edition)

**Date:** December 22, 2026  
**Status:** Active — Phase 0, Phase 1A, and 700k-Game Census Complete; **Phase 2A User-Approved — Executing Stationary Policy-Closed MDP** (Phases 2B, 1B, 3–5 JIT Roadmap)  
**Regime:** Classic 18-frame Real-Time (RT) Next-Box (NB) play under `das_rt_move_gen.hpp` physics (7.5 Hz independent-thumb slow-taps + 10 Hz continuous Delayed Auto-Shift [DAS] hold + pole vaults and tucks), authentic NES piece randomizer, full Level 18 → Level 29 play (230-line killscreen transition and uncapped top-out).  
**Commit Tag Prefix:** `RT18-<phase>:` (for example, `RT18-0:`, `RT18-1A:`, `RT18-1B:`, `RT18-2:`, `RT18-3:`, `RT18-4:`, `RT18-5:`).

**Companion References:**
- [shared_glossary.md](../shared_glossary.md) — Definitions of shared NES Tetris, tablebase, neural network, and evaluation terms (DAS, NB, NNB, RT, TRT, MDP, TB, MPI, FH, NN, NNUE, OOD, PPI, LCB, p95(+), MC, MAE, SE, `allOut`, `!fitsKey`, `K16-Opt2c`).
- [strategic_reassessment.md](../strategic_reassessment.md) — Strategic context (why 18-frame RT NB fits Policy-Closed MDP + (A, S) + spatial out-of-TB neural networks, vs. Option A Tabula Rasa).
- [tablebase_hard_rules.md](../tablebase_hard_rules.md) — Mandatory pre-flight invariants checked before proposing or launching any tablebase, solver, teacher, training, or benchmark command.
- [universal_tb_training_strategy.md](../universal_tb_training_strategy.md) — Authoritative stationary and finite-horizon training strategy (including Revision 2 Section 6 ban on Soft-Boundary finite-horizon climbs from V_out = 0).
- [time_estimation.md](../time_estimation.md) — Same-host Apple M5 Mac vs. Hetzner CCX43 throughput reference and mandatory ±25% accountability scoreboard.
- [mistakes_and_learnings.md](../mistakes_and_learnings.md) — Scannable index of past solver, training, and measurement failures.
- [completed_2026-11-25_tetris_20row_tablebase_plan.md](completed_2026-11-25_tetris_20row_tablebase_plan.md) — Originating 18-frame RT NB project plan, baseline numbers, and Phase 1–5 retrospective.
- [completed_2026-12-07_endgame_tb_investigation_plan.md](completed_2026-12-07_endgame_tb_investigation_plan.md) — Forensic diagnosis of the Endgame lines 200 → 220 regression and Endgame v2 postmortem.
- [completed_2026-12-15_macro_reentry_mdp_plan.md](completed_2026-12-15_macro_reentry_mdp_plan.md) — 30 Hz Policy-Closed MDP blueprint and MAC-3 Finding 3 (early-line walker failure amplification).
- [2026-12-17_nnb_l18_dig_architecture_plan.md](2026-12-17_nnb_l18_dig_architecture_plan.md) — Spatial `ConvRowTransformer`, padded 60-bin HL-Gauss (`hlgauss_v2`), and Common Random Numbers (CRN) rollouts.

---

## 1. Just-In-Time (JIT) Workflow & Verified Baseline

### Why This Plan Is Deliberately Just-In-Time
Rather than locking brittle C++ bitfield and equation specs for 5 future phases upfront in Markdown, this plan commits to **one small, independently verifiable vertical slice at a time**:
1. **Detail only what we are executing next:** Only **Phase 0** (free Arm B refresh + 250-line anchor check) and **Phase 1A** (Endgame lines 200–229 spatial evaluator — our #1 point leak with zero TB solver edits) are specified down to implementation level.
2. **Prove correctness with executable invariants, not prose:** Every phase starts with a **< 1-minute executable invariant test** (numerical parity, throughput micro-benchmark, 50-board synthetic core Graph-Exact MC parity, or survival-ordering unit test) plus a **1% Rule 5 timing slice** before launching multi-hour compute.
3. **Stop & Reassess Checkpoint after Phase 1A:** Once Phase 0 and Phase 1A land real paired Full 18 → 29 numbers, pause with the user to decide whether to continue into heavier C++ solver work (Phases 1B, 2, 3, 4) or pivot compute toward Tabula Rasa ([strategic_reassessment.md](../strategic_reassessment.md)).

### Verified Current Baseline Snapshot (December 3–8, 2026)

Every filename, stat, host label, and unconditional metric below is verified directly against disk logs (validation seeds 30,000,000 and 31,000,000; **held-out test seed 700,000 remains completely untouched**):

| Phase / Benchmark | Verified Artifacts (`experimental/das_tablebase/data/`) | Verified Performance (3-ply `allOut` k = 6) | Known Bottlenecks & Baseline Red Flags |
|---|---|---|---|
| **Level 18** *(Lines 0–129, gravity = 3)* | `l18/dec3_18stat_nb_g975_15m.tb.bin` (1.0 GB, `SRTBV004`, γ = 0.975, E[V(0)] = 8.3327) + `l18/dec3_18stat_nb_g975_15m_d10.nn.bin` (404 KB v3 256×64, validation MAE = 0.0542, Clean = 0.0457) | **643,496 ± 1,729** (500 games quick check, seed 30M, median 643,340, 99.2% survival, 83.3% TRT, 96.75% TB hit, 0.87% `allOut`, 3.290 ms/move wall on 16-thread CCX43); prior TB (`nov28_18stat_nb_g975_15m.tb.bin` + `dec3_18stat_nb_dig_r3_256_stage3_d10.nn.bin`) 2,000 games: 638,869 ± 947 (99.6% survival / 8 deaths) | 2,000-game confirmation still open; **`dec3_18stat_nb_g975_15m_d10.nn.bin` carries `spire_H18` = +1.7646**; solved at m = 0.18 (un-audited for anchor depression). |
| **Level 19 — Deployed Arm A** *(Lines 130–209, gravity = 2)* | `l19/nov26_19stat_nb_g975_15m.tb.bin` (1.0 GB) + `l19/dec4_19stat_nb_dig_r3_d05.nn.bin` (404 KB v3 256×64, Messy p95(+) = +0.2720) | **429,371 ± 1,187** (3,000 games paired recheck, seed 31M, median 440,000, 96.10% survival / 117 top-outs, 66.5% TRT, 95.13% TB hit, 2.06% `allOut`, 4.786 ms/move wall on 10-thread Mac) | Superseded on disk by Arm B (below). |
| **Level 19 — Built Arm B** *(Already on disk, not yet wired)* | `l19/rt2_15m_v3.tb.bin` (1.0 GB, `SRTBV004`, γ = 0.975, E[V(0)] = 6.6810, solved at m = 0.22) + `l19/rt2_15m_v3_256_d10.nn.bin` (404 KB v3 256×64, Messy p95(+) = +0.2900) | **432,245 ± 1,135** (3,000 games paired recheck, seed 31M: **+2,874 ± 1,078, z = +2.67** over Arm A; median 441,200, 96.87% survival / 94 top-outs, 66.7% TRT, 95.16% TB hit, 1.97% `allOut`, 4.479 ms/move wall on 10-thread Mac); Dig Suite: **69.35% NN-only / 79.55% 2-ply (18.10% top-out)** | **Free immediate swap** into Full 18 → 29. Dig Suite top-out is still **18.10%**; `rt2_15m_v3.tb.bin` was solved at **m = 0.22 < boundary Messy p95(+) (+0.2720)** and un-audited for anchor depression. |
| **Endgame** *(Lines 200–229, terminal L = 230)* | `fh/dec5_19fh_nb_endgame200_229_15m_final.tbs.bin` (12.84 GB, 30 slices `SRTBS001`) + `fh/dec5_19fh_nb_endgame200_229_15m_final.nn.bin` (404 KB `SRNNF001`, `OutOfTbVal` top-1 = **61.50%**) | **196,346 ± 1,313** (985 paired games, seed 31M, `fhMin` = 210, `mFh` = 0.150: +14,246 over `stat_only` 182,100; **unconditional** lines 220 → 230 = **+76,801** [conditional: +78,050], lines 220 → 230 survival = **93.8%**, lines 210–219 / 220–229 TB hit = 94.4% / 86.1%) | **#1 confirmed point leak:** −784 to −1,789 regression on lines 200 → 220 under every NN; E(200) = 187,166 sits **−9,180 below live play** (Cause-1 warp); flat NN hits only 61.50% out-of-TB top-1; lines 220 → 230 drops 6.2%–6.6% of games to top-outs. |
| **Full Game (18 → 29)** *(230-line cap, ~585 moves/game)* | L18 `dec3` + L124–129 linear blend (`full`) + L19 Arm A + Endgame `dec5_final` (`fhMin` = 210, `mFh` = 0.150, 3-ply `allOut` k = 6) | **1,179,570 ± 4,863** (500 games, seed 30M, median 1,193,300, 96.4% maxout, 90.2% killscreen, lines 220 → 230 survival = **93.4%**, 2.602 ms/move wall on 16-thread CCX43 / ~4.9 ms/move wall on 10-thread Mac); 300-game subset: **1,183,598 ± 5,837** (median 1,202,060) | **+111.8k ahead of production 200 ms** (1,071.8k at line 230, 40 games) — leaving an unwired Arm B upgrade, 9.8% pre-killscreen deaths (mostly lines 220–229), a warped Soft-Boundary FH endgame, and an unrun seed 700,000 gate. |

---

## 2. Locked Invariants, Disjoint Seed Map & Anti-Complexity Rules

### Non-Negotiable Invariants
- **DAS buckets locked at K = 2 ({15, 5})** ([tablebase_hard_rules.md](../tablebase_hard_rules.md)).
- **Local-first Apple M5 Mac (16 GB RAM, 10 CPU threads, Apple MPS for PyTorch training, Apple Accelerate `cblas_sgemm` for C++ inference):** Zero cloud spend for Phases 0 and 1A.
- **No Soft-Boundary finite-horizon climbs** ([universal_tb_training_strategy.md](../universal_tb_training_strategy.md) Revision 2 Section 6).
- **Production `src/` frozen until Phase 5 explicit user approval:** All code stays strictly under `experimental/das_tablebase/` and `experimental/dig_arch_lab/`.
- **Consistent latency accounting:** Report latency explicitly in **both** 7-thread single-move wall ms (matching `live_game_server.cpp` and Production 200 ms; Fast target ≤ 15 ms/move avg, Tournament target ≤ 200 ms/move p99) and 10-thread parallel benchmark wall ms/move.
- **Low-knob discipline:** Single architecture (`conv_row_tx`, 3 pure channels `filled` / `coord_row` / `coord_col`), padded 60-bin `hlgauss_v2` loss, separate grounded-`v3` vs. triggered-spatial margins, coarse-only sweeps (≤ 2–3 operating points), **≥ 2.5σ paired significance** on ≥ 1,000 paired phase games (`--dump-games`, unconditional per-decade metrics), mandatory **1% Rule 5 timing slices** ([time_estimation.md](../time_estimation.md)), and mandatory **3-reviewer gates** ([AGENTS.md](../../AGENTS.md)).
- **Autonomous hygiene:** Start a bounded `caffeinate -ims -t <secs>` daemon before any autonomous session; halt on 2 consecutive stage failures or any off-plan deviation.

### Disjoint Seed Map & Board-Exclusion Contract
Every training harvest **must** pass explicit non-default `--seed` flags **and** enforce **`RowsOnlyKey` exclusion (`--exclude-keys-from`)** against validation sets and Dig Suites (`dig_suite_l19_500.dig.bin`, `dec3_18stat_nb_dig_suite_500.dig.bin`).

| Purpose | Seed Range | Notes |
|---|---|---|
| Clean-core state generation | 20,000,000 – 29,999,999 | Training / core generation only |
| **Primary Validation:** L18, L19, Full 18 → 29 | **30,000,000** | Paired `--dump-games` comparisons |
| **Secondary Validation:** Endgame L200 → 230 & L19 rechecks | **31,000,000 / 31,500,000** | Paired `fh_shootout_20row` & high-N checks |
| Dig Suites (held-out) | 40,000,000 / 50,000,000 | Existing 500-board L18 & L19 Dig Suites |
| Spatial CRN / (A, S) **train** harvests | 60,000,000 – 69,999,999 | Explicit `--seed`, `RowsOnlyKey`-excluded |
| Phase 1B Stationary L19 Spatial CRN **val & train** harvests | 70,000,000 – 79,999,999 | Explicit `--seed` (71M val/anchors, 72M train), decision+child `RowsOnlyKey`-excluded |
| Spatial CRN / (A, S) **offline validation** harvests | 85,000,000 – 89,999,999 | Explicit `--seed`, disjoint from train/val |
| Long-horizon `emp975` & MC verification | 90,000,000 – 95,999,999 | Explicit `--seed` (avoid default-seed reuse) |
| Closed-MDP rollout passes | 100,000,000+ | Independent per-pass seeds for Double-Q |
| **Final Held-Out Ship Gate (Untouched)** | **700,000** | **STRICTLY UNTOUCHED until Phase 5** |

---

## 3. Detailed Spec — Phase 0: Arm B Refresh & Stationary Renewal Anchor Check *(Execute First)*

**Goal:** Wire already-built Level 19 Arm B (`rt2_15m_v3.tb.bin` + `rt2_15m_v3_256_d10.nn.bin`, +2,874 paired over Arm A on 3,000 L19 games) into Full 18 → 29 to establish a paired `--dump-games` baseline CSV, and measure exact unbootstrapped anchor depression `Oracle(0) − TB(0)` for Level 18 and Level 19 using ~30 lines in `benchmark_20row.cpp` (instead of porting 1,755 lines of 0-frame `nb_frontier_audit`).

*User-approved Phase 0 adjustments (Dec 22, 2026 — 7-hour autonomous budget):*
- Skip the independent 100-minute Level 18 2,000-game confirmation and the Arm A Full 18 → 29 re-run (Dec 6's 500-game Arm A log and 3,000 paired L19 games already establish Arm B's advantage). Run the single 500-game Full 18 → 29 Arm B baseline (`--dump-games`) so Phase 1A has an exact paired seed-30M baseline.
- Shorten anchor checks to natural regime lengths (**100 lines for L19**, **130 lines for L18**) with `--start-rt-anchor` and exact unbootstrapped stationary renewal tail correction `emp975_inf = E[R] / (1 − E[D_end · 1{surv}])` (≤ 0.02 Teq residual bias vs. raw 100-line truncation's ~0.52 Teq shortfall, using the live 3-ply `allOut` k = 6 agent at m = 0.10, while also printing raw `emp975` and `mean(D_end)`).

### Checklist (Estimated Compute: ~37 Minutes on 10-Thread Mac; Total Phase 0 + 1A Budget: 7 Hours)
- [x] **Step 0.1 — Lightweight `benchmark_20row.cpp` Diagnostics (~35 Lines):**
  - Add unbootstrapped per-line γ = 0.975 return printout (`emp975_raw` and renewal-corrected `emp975_inf = E[R] / (1 − E[D_end · 1{surv}])`, mean ± SE, computed with `StepDiscountTable20::make(0.975, PerLine)` including `PER_LINE_STEP_TIEBREAK = 0.9999` so it matches `SRTBV004` without a +0.15–0.18 Teq inflation!) and `--start-rt-anchor` (aligning move 0 to `dasBucket = 1` [`repDas = 15`] and `rt = cfg.reactionTime`, matching `solver_rt_20row.hpp:1558`'s `emptyBoardValue`).
  - Print dual-bucket OOD probes (`empty`, `clean_H8`, `clean_H12`, `clean_H14`, `clean_H16`, `3hole_H12`, `spire_H18` for **both** `dasBucket = 1` and `dasBucket = 0`) when loading `SRTBV004` + 14-output `SRNNV001`.
  - Add `scoreAt200`, unconditional `scoreAt220`, and per-decade death bins (`0–119`, `120–129`, `130–199`, `200–209`, `210–219`, `220–229`) to `--dump-games` CSV output and summary printout.
  - Compile cleanly (`-Wall -Wextra -Werror`) and verify `das_tb_test` passes. *(Done: full `das_tb_test` 67/67 passed, 11,904,895/11,904,895 assertions.)*
- [x] **Step 0.2 — Paired Validation Baseline & Renewal Anchor Checks (`--dump-games`):**
  - **Full 18 → 29 Arm B baseline (500 games, seed 30M, 230-line cap):** L18 `dec3` + L124–129 linear blend (`full`) + L19 Arm B (`rt2_15m_v3` + `rt2_15m_v3_256_d10`) + Endgame `dec5_final` (`fhMin` = 210, `mFh` = 0.150, `m` = 0.10, 3-ply `allOut` k = 6), saving unconditional per-decade CSV under `experimental/das_tablebase/data/rt18/phase0_full18_armB_500g.csv` (25.9 min).
  - **Renewal-corrected unbootstrapped anchor checks (300 games each, `--start-rt-anchor`, seed 90,000,000, live 3-ply `allOut` k = 6 at m = 0.10):** Level 19 Arm B (`--max-lines=100`, `E = 6.6810`, 6.9 min) and Level 18 (`--max-lines=130`, `E = 8.3327`, 7.8 min), recording signed `Oracle(0) − TB(0)` and dual-bucket OOD probes (total Phase 0 wall time: **40.9 min** vs. 36.5 min est, +12.0% Merit).
- [x] **Decision Gate 0:**
  - Locked refreshed Arm B Full 18 → 29 (**1,180,984 ± 5,040**, 92.6% killscreen, 96.6% maxout, 19/37 deaths in lines 220–229) as the **RT18 Baseline** (`phase0_full18_armB_500g.csv`).
  - Recorded **Level 19 signed `Oracle(0) − TB(0) = +0.6932 ± 0.0569 Teq`** (7.3741 vs. 6.6810; > 12σ above zero, exceeding both the 0.20 direct-anchor cap and the 0.60 Anchor Gate) and **Level 18 signed `Oracle(0) − TB(0) = +0.5122 ± 0.0353 Teq`** (8.8449 vs. 8.3327). **Implication for future phases:** Phase 1B must NOT bootstrap L19 CRN onto `rt2_15m_v3.tb.bin` directly — Phase 2's Closed-MDP core must run before Phase 1B. Proceeding immediately to Phase 1A (zero TB bootstrap dependency).

---

## 4. Detailed Spec — Phase 1A: Endgame (Lines 200–229) Native C++ Spatial Evaluator *(Execute Second)*

**Goal:** Attack our #1 verified point leak (6.6% Full 18 → 29 deaths in lines 220–229; 61.50% flat `SRNNF001` top-1) with **zero TB solver changes** and **zero `dec5_final` value bootstrapping**, while building the reusable native C++ Accelerate `ConvRowTransformer` inference module upfront (avoiding ~2,000 lines of throwaway Python/MPS wave-RPC benchmarking code).

### Locked Technical Design
1. **Model & Loss (`experimental/dig_arch_lab/models.py` + `data.py` → export `SRSPN001`):**
   - Architecture: **`conv_row_tx`** (~804k parameters, ~14.1M MACs/board): 3 pure channels (`filled`, `coord_row`, `coord_col`) + global line-context token computed from the **child line count `nl = d.lines + mr.linesCleared`** (`(230 − nl) / 30.0` + 4-dim mod-4 alignment one-hot) → 2D conv stem + 4-layer 20-row Transformer → **14 factored heads** (7 upcoming pieces × 2 DAS buckets {15, 5}).
   - Loss: **Padded 60-bin HL-Gauss (`hlgauss_v2`) over `[-0.5, 8.5]` in `FH_POINT_UNIT` = 36,000 units** (`[-18,000, +306,000]` NES points — +0.90 = 8σ headroom above `FH_THEO_MAX_230[200]` = 273,560 points = 7.5989 units, eliminating both dead-board floor and upper-tail truncation). Run **one 15-minute offline check** on `val_rt_eg_crn1k` comparing `rankWeight = 0` vs. `rankWeight = 1.5, T = 0.35`, then lock the winner.
   - `SRDIGT03` loader reads the 104-byte `OutOfTbTeacherHeaderV3`, divides raw NES targets by `36,000`, and excludes `OUT_OF_TB_MOVE_FLAG_TERMINAL` (`nl >= 230`) moves from NN value supervision.
2. **Native C++ Batched Accelerate Module & Whole-Turn RT Routing (`spatial_net_20row.hpp` + `tbnn_precompute_adapter.hpp`):**
   - Implement `experimental/das_tablebase/spatial_net_20row.hpp` (~450 lines, Apple Accelerate `cblas_sgemm` batched forward pass with portable scalar fallback). **Thread-safety note:** pin `VECLIB_MAXIMUM_THREADS=1` (single-threaded per-worker BLAS) inside 10-thread parallel game harnesses (`benchmark_20row`, `fh_shootout_20row`, `dig_benchmark_20row`) to prevent 10×10 GCD/AMX oversubscription!
   - **Strict whole-turn trigger:** Run fast TB-grounding scan across `n ∈ {0..6}` first. Keep grounded turns (~86%–92% of Endgame moves) on `dec5_final.nn.bin` at its optimal `mFh = 0.150` untouched! Trigger spatial evaluation strictly when **`∃n ∈ {0..6} !meta.anyTbGroundedForPiece[n]`** (never `!meta.anyInTbOverall`). On triggered turns, collect-dedup-batch all unique out-of-TB leaves across all 7 `n` in one `cblas_sgemm` pass using a **separate** `--spatial-margin-fh` ∈ `{0.0, 0.0556}` (0 vs. 2,000 NES points) and per-arm `v3+spatial` + spatial-margin syntax in `fh_shootout_20row --arm`.
   - **Mandatory 30-second throughput micro-benchmark (before designing search depth):** Measure batched Accelerate `boards/s` on Mac M5 to pick the spatial search tier from **`{1-ply spatial (~30 boards/turn), k1-pruned 2-ply spatial (~150–1,000 boards/turn), unpruned 2-ply spatial (~3,500–5,000 boards/turn), tight-k 3-ply spatial}`** keeping live 7-thread average latency ≤ 15 ms/move.
3. **Warp-Free, 16 GB RAM-Safe 1-Ply RT Play-to-230 CRN Pipeline (`rt_crn_dig_harvester.cpp`):**
   - Add ~30 lines to `harvest_out_of_tb_teacher_20row.cpp`: `--roots-only` (skips slow Phase 2–3 3-ply Bellman labeling, saving ~100 minutes of SSD streaming!) and `SRDIG002` (plus legacy `SRDIG001`) support in `--exclude-keys-from` via `das::loadDigDataset`.
   - Play all M = 64 shared-CRN **1-ply RT** rollouts (stratifying `stream[r][0]` on `n2 ~ P(· | d.nextPiece)` from `(mr.afterRows, curP = d.nextPiece, das = repDas(mr.endingDasBucket), rt = 18)`; never 2-ply RT!) **all the way to line 230 or top-out** using **stationary `rt2_15m_v3.tb.bin` (~1.38 GB) on lines 200–219, switching to ONLY slices 220..229 (~4.74 GB) of `dec5_final.tbs.bin` on lines 220–229** (~6.1 GB resident total — zero 16 GB swap thrashing, zero Cause-1 warp on lines 200–219!).
   - Label a small fixed **board-level** clean anchor slice (lines 200–229) with the **exact same 1-ply RT play-to-230 walker** (~2 minutes) plus probe-disjoint dead tall slabs (target 0.0) — never reading warped `dec5_final.tbs.bin` clean values!

### Checklist (Estimated Compute: ~4–5 Hours Local Mac After 200-Decision Timing Slice)
- [x] **Step 1A.1 — Build `spatial_net_20row.hpp`, Export Path & Whole-Turn Batched Hook:**
  - Extend `models.py` / `data.py` (`conv_row_tx` 3-ch 14-out × 60-bin `[-0.5, 8.5]`, `SRDIGT03` loader, `SRSPN001` exporter).
  - Implement `experimental/das_tablebase/spatial_net_20row.hpp` and wire whole-turn collect-dedup-batch routing (`∃n !anyTbGroundedForPiece[n]`, separate `--spatial-margin-fh`) into `tbnn_precompute_adapter.hpp`, `das_engine_20row.hpp`, `benchmark_20row.cpp`, and `fh_shootout_20row.cpp`.
  - **Executable Invariant Gate:** Verified `max|ΔV| = 2.15e-6 < 1e-4` vs. PyTorch `fp32` (`finite=YES`, `10T_bit_exact=YES`), 2T vs. 10T bit-exact `benchmark_20row` dumps (`k1 ∈ {0, 4}`), and uncontended Accelerate micro-benchmark (`VECLIB_MAXIMUM_THREADS=1`: 1T **7,352 boards/s** [4.35 ms / `B = 32`], 7T **27,799 boards/s**, 10T **28,564 boards/s**). Lowered `SPATIAL_NET_MAX_MICRO_BATCH = 32` and locked **`spatialK1 = 0`** (1-ply spatial, ~4.4 ms/triggered turn, ≤ 15 ms/move avg).
  - Passed mandatory **3-reviewer code gate** (initial panel + fresh 3-reviewer re-audit after fixing all HIGH/MEDIUM findings) + full `das_tb_test` suite (67/67 test cases, 11,904,895/11,904,895 assertions).
- [x] **Step 1A.2 — Harvest 1-Ply RT Play-to-230 Endgame CRN Dataset:**
  - Added `--roots-only` and `SRDIG002` (`das::loadDigDataset`) exclusion to `harvest_out_of_tb_teacher_20row.cpp`.
  - Implemented `experimental/dig_arch_lab/rt_crn_dig_harvester.cpp` (1-ply RT Endgame play-to-230 loading only slices `220..229` of `dec5_final` + `rt2_15m_v3`, ~6.05 GB resident), verified shard-invariance (`--shard=0/2 + 1/2 == 0/1` bit-exact), decision+child `RowsOnlyKey` exclusion (`104/16,000` filtered), and ran the **200-decision Rule 5 timing slice** (**211.1s = 0.9474 dec/s**).
  - **7-hour budget alignment (Perf/DAG audit):** Reused already-harvested 2D-stratified L19 `[200..229, term=230]` T1–T4 roots (`t3_train` shards `0/4..2/4` = 11,922 dec / 250,379 moves @ M = 64, seed 62,000,001; `t3_val` 1,000 dec / 21,422 moves @ M = 128, seed 86,000,001) with strict decision+child `--exclude-keys-from` filtering against Dig Suites and `t3_val`, replacing 100% of labels with warp-free Play-to-230 CRN rollouts, plus `clean_anchors_rt_eg` (1,500 clean + 500 dead = 4,000 1-move dec, M = 64, seed 62,000,099). **Actual wall time:** **220.8 min** (3h 41m vs. 249m est, −11.3% Merit; 19.0M total rollouts).
- [x] **Step 1A.3 — Train, Verify & Benchmark Endgame Spatial Evaluator:**
  - Evaluated `dec5_final.nn.bin` directly on `val_rt_eg_crn1k` (`top1 = 57.42%`, `regret = 3,195 pts`, `cont_mae = 24,972 pts`, `cont_bias = −18,854 pts`, `messy_p95 = +19,214 pts`; T3 top-1 = 40.56%).
  - Trained 2-arm `rankWeight` A/B on M5 MPS (`--bf16`, 16 ep, 12.2 min total): `rw0` halted cleanly on OOD (`spire_H18` +65.7k/+83.5k at L = 200); **`conv_row_tx_rt_eg_rw15`** (`valW = 1.0, rankW = 1.5, T = 0.35`, best ep = 10) **PASSED dual-bucket OOD across L = 200, 210, 220, 228** (`top1 = 59.03%`, T2 +8.1%, T3 +13.9%, `regret = 2,619 pts`, `cont_mae = 8,607 pts` [2.9× lower], `cont_bias = −2,862 pts`, `messy_p95 = +15,946 pts`) and passed trained `SRSPN001` parity (`max|ΔV| = 3.81e-6`, `10T_bit_exact = YES`). Copied to `conv_row_tx_rt_eg_r1.spn.bin`.
  - Benchmarked natively via `fh_shootout_20row` across **1,971 paired Endgame games** (seed 31M [984 valid] + independent seed 31.5M [987 valid]): pure 1-ply (`spatialK1 = 0`) tied 3-ply `dec5_base` (`+15 ± 464`, 2.27× faster), while **2-ply `spatialK1 = 6, spatialMarginFh = 0.0556`** beat `dec5_base` by **`+861 ± 426 (+2.02σ)`** on seed 31M and **`+1,774 ± 458 (+3.87σ)`** on seed 31.5M (**pooled `+1,318 ± 313`, `z = +4.21σ`**, L220→230 survival +0.40% on both seeds, `hit220` +1.1–2.0%, **1.50× faster**).
  - Benchmarked natively via `benchmark_20row` Full 18 → 29 (500 paired games, seed 30M, `--dump-games`): **`1,181,323 ± 5,026`** vs. `1,180,984 ± 5,040` (**+339 ± 580** paired, 1.32× faster wall speed `4.040` vs. `5.327 ms/mv`, 1T single-game `22.19 ms/mv` ≈ 3.5–5 ms/mv 7T live; L220–229 deaths 24 vs. 19 on the 90 divergent games of this 500g sample).
- [x] **STOP & REASSESS CHECKPOINT (Mandatory User Check-In — Reached):**
  - Endgame paired gain cleared ≥ 2.5σ cleanly (**+4.21σ** across 1,971 games, **+3.87σ** on independent 1,000g seed 31.5M) with positive Full 18 → 29 delta (**+339 pts**) and 1.32×–1.50× faster latency well inside ≤ 15 ms/move 7T avg (note: Full 500g seed-30M L220–229 deaths were 24 vs. 19 due to small-N variance on 20 survival-flip games, while L220–230 survival improved +0.40% on both 1,000g Endgame seeds).
  - Stopping here without starting Phases 1B–4 to present the Phase 0 + Phase 1A findings and updated death histogram to the user.

---

## 5. Detailed Spec — Phase 2: 2-Bucket 18-Frame RT Policy-Closed MDP (`SRTBV004` + `SRTBS001`) *(Execute Next)*

**Goal:** Eliminate the **+0.6932 Teq** Cause-1 anchor depression on stationary L19 (`rt2_15m_v3.tb.bin`) and the **−784 to −1,789** L200 → 220 Soft-Boundary warp on Endgame (`dec5_final.tbs.bin`) using one shared, census-locked **1.5M All-Holes Union core** solved with **zero NN value reads** inside the Bellman equation.

### Locked Architecture & Binary Formats (Verified Against Live Code)

1. **Shared Core State Set (`rt18_union_1p5m.states.bin`, 1.5M Boards):**
   - Extracted directly from the 14 unbiased census chunks already on disk (`6 L19 + 8 EG`, 693,677 games / 102.98M moves, `experimental/das_tablebase/data/rt18/census/`) by adding an explicit `--allow-mixed-extract=1` opt-in to `rt_state_census.cpp`.
   - Top **1,500,000** All-Holes boards (`MinVis = 5`, pure `visits ≥ 2`, `sibFill = 0`, guaranteed `EMPTY_BOARD_KEY`): **88.09%** L19 / **89.35%** L210–219 / **78.78%** L220–229 live `StateHit` (93.74% / 92.23% `P12(nextP)`).
   - Powers **both** stationary L19 (**135 MB** `SRTBV004`) and 30-slice Endgame FH (**1.28 GB** `SRTBS001`, ~1.42 GB combined vs. ~13.7 GB today) over one shared `FlatBoardIndex`.

2. **Shared Core Transition Graph (`rt18_union_1p5m_tb2.graph.bin`, `SRFHGR01 --out-tb2=1`, Zero Boundary NN):**
   - Fix `solver_fh_20row.hpp:1872` (`encodeGraphBatch`): remove `&& fitsKey` from the `enableOutTb2` condition and bypass `BoardKey`-keyed `tb2Cache` when `!fitsKey` so temporary ≥ 10-hole overhangs retain exact ply-2 `OUT → TB2` re-entry (matching MAC-2b's 30 Hz fix).
   - Add an 8 MB `SurfHoles` Bloom filter (`coreIndex.mayContainSurfHolesHash`) + `lc2 == 0` fast path inside `computeOutTb2ForBoard` (bit-exact, ~3–4× faster graph build).
   - Build once (~3–4 GB on disk, zero NN boundary payload) with `--stat-rank-tb=experimental/das_tablebase/data/l19/rt2_15m_v3.tb.bin` (used strictly to break ties when multiple ply-2 placements hit the 1.5M core), then stream verbatim in **both** the stationary Closed-MDP solver (Phase 2A) and the Endgame FH Closed-MDP solver (Phase 2B).

3. **Action-Level 18-Frame RT Macro Graph (`SRMAC003`) & Stratified Rollouts (`SRMRO003`):**
   - Split cleanly into NN-free `experimental/das_tablebase/rt_macro_graph.hpp` (included by solvers) and `experimental/das_tablebase/rt_macro_rollout.hpp` (discovery + live 18f RT rollout walker):
   - **Canonical 18f RT Macro-Node (`RtMacroNode`, 28 bytes):** `(RawBoard25 board, uint8_t curPiece, uint8_t dasBucket, uint8_t reserved)` — the lossless 200-bit post-lock-1 board `b1` immediately after `curP` locks (leaving `curPiece = nextP` and `dasBucket = kb1`), sorted strictly ascending for O(1) deduplication across all core states. Because `n2` is unknown until frame 18 of `curPiece`, `(b1, curPiece, dasBucket)` is the exact canonical 18f RT rollout root.
   - **Action-Level Macro Entry (`RtMacroAction`, 12 bytes + sparse `RtMacroSlot`, 8 bytes):** Keyed per board by `cd = c * K + d` (`0..13`), pointing to one legal action (`isEarly`, `actionIdx` in `SRFHGR01`) plus `1..7` sparse `(macroId, nextP, lc1, kb1)` slots for the `nextP` values whose edge exits the core.
     - **Dual Opt 1 vs. Opt 2 Flag (`RT_MACRO_ACTION_ALLOUT`, bit 0 of `flags`):** Set iff **no single legal action** (`earlyMoves ∪ adjStates`) of `(b, c, d)` is fully grounded across all 7 `nextP` via ply-1 Core or ply-2 `OUT → TB2`. Under Opt 1 (`--macro-allout-only=1`), only `isAllOut == 1` actions are enabled; under Opt 2 (`--macro-allout-only=0`), guide-preferred out-of-core actions (`V_guide(a*) > V_guide(bestCoreAction) + opt2MinGain`) also compete against in-core actions — both solved from **one shared rollout file**.
     - **Zero `qBuf` Contamination:** Both solvers evaluate all core actions over pure-core `qBuf` first, then evaluate `RtMacroAction` at the action level (overlaying its 1..7 macro slots onto that specific action's `bestPerNext[0..6]`), never mutating shared cell-level `qBuf`.
   - **Stratified Additive Rollout Layers (`SRMRO003`, `RtMacroEndpoint12`, 12 bytes × 7 `n2` per node):**
     - Each pass runs **7 stratified rollouts per `RtMacroNode`** — one per `n2 ∈ {0..6}` weighted by exact `P(n2 | node.curPiece)` — sharing a single RT move search on step 0. Pass 0 gives **M = 7**; Pass 0 + Pass 1 gives **M = 14** and enables exact Split-Sample Double-Q (`train Pass 0 → eval Pass 1`).
     - Packs `reentryDasBucket` (`0` or `1`, `K = 2` locked) into **bit 15 of `rawNormReward60Packed`** (masking `& 0x7FFFU` in both stationary and FH reward readers; max `hMax = 100` → `dLines ≤ 60 ≤ 63`, max `rawNormReward60 ≤ 900 ≪ 32,767`).
   - **Legal 18f RT Rollout Walker (Pure `guideNn`, Never Blindfolding `!fitsKey`):**
     - Evaluates `!fitsKey` boards directly via `MacroNnCacheRt` (`BoardKey` + `RawBoard25` companion) — never clamping `!fitsKey → 0.0` in move selection.
     - Before launching full rollouts, run a 2-minute 500-board dig shootout (`dig_suite_l19_500.dig.bin`) comparing **Walker A (`1-ply RT`)** vs. **Walker B (`1-ply-pre + 2-ply-post Adj(φ*)`, 100% legal 18f RT)** and lock the best speed/recovery point.

4. **Two-Stage Execution & Endgame Rollout-Horizon Split (`line + ΔL > ~218`):**
   - **Phase 2A (Stationary L19 `SRTBV004`, Execute First):** Zero killscreen horizon mismatch. `solve_rt_macro_20row` streams `rt18_union_1p5m_tb2.graph.bin` + `SRMAC003` + `SRMRO003` (policy store = 588 MB RAM, ~1–2 min/solve!), refreshes active macro means inside inner MPI sweeps, runs Split-Sample Double-Q + Graph-Exact Stationary RT MC (`|z| < 2`), and outputs a standard drop-in `SRTBV004`.
   - **Phase 2B (Endgame L200–229 FH `SRTBS001`, After Phase 2A Gate):** Reuses the exact same 1.5M core, `SRFHGR01`, `SRMAC003`, and `SRMRO003` with a **2.86 GB `uint16` 68-slice ring buffer** (`L = 229 → 200`), enforcing the **rollout-horizon split at `SELLOUT_SPLIT_LINE = 218`**:
     - Short re-entries finishing before sell-out (`linesPost1 + dLines ≤ 218`) use exact `SRMRO003` macro-reentry into `V_FH[linesPost1 + dLines]`.
     - Late exits or deep digs crossing into sell-out (`linesPost1 + dLines > 218`, e.g., a 20-line dig starting at L217 that should pivot to sell-out Tetrises around L225) do **not** use stationary-dig endpoints; they use a **line-aware sell-out continuation** (Phase 1A's Play-to-230 `ConvRowTransformer` boundary or short line-aware Play-to-230 rollouts, finalized upon Phase 2B entry).

### Pre-Flight Hard-Rules Check (`tablebase_hard_rules.md`)
- **Zero NN values inside stationary Bellman:** Eliminates boundary margin cliffs and `E_bound − m > E_target` cash-outs by construction; Double-Q + Graph-Exact MC (`|z| < 2`) + `maxVBoard` (`holes == 0`) verified on every solve.
- **Pure `visits ≥ 2`:** Locked 1.5M core has `MinVis = 5`, `sibFill = 0`.
- **Fair Pass-1 & matched-guide gate:** Because `rt2_15m_v3_256_d10.nn.bin` was distilled at the depressed `E = 6.68` scale (vs. Closed-MDP `E ≈ 7.35`), benchmark the Phase 2A winner BOTH with existing `rt2_15m_v3_256_d10` (scale-checked) AND with a freshly distilled, cold-start, OOD-gated v3 256×64 NNUE matched to the new Closed-MDP `SRTBV004`.
- **Disjoint seeds:** Rollouts use `seed = 100,000,000` (Pass 0) and `101,000,000` (Pass 1); validation uses `30M / 31M / 31.5M`; `seed = 700,000` remains strictly untouched.

### Phase 2A Checklist (Stationary L19 Closed-MDP)
- [x] **Step 2A.1 — Core Extraction & `SRFHGR01 --out-tb2=1` Upgrade:**
  - Added `--allow-mixed-extract=1` to `rt_state_census.cpp` and extracted `rt18_union_1p5m.states.bin` (1,500,000 boards, `MinVis = 5`, `sibFill = 0`, 5.7s).
  - Enabled `!fitsKey` overhang ply-2 `OUT → TB2` (`OutTb2Cache::lookupRaw/storeRaw` + `SurfHoles` Bloom fast path) in `solver_fh_20row.hpp`; verified exact parity across `das_tb_test`.
  - Built `rt18_union_1p5m_tb2.graph.bin` (7.02 GB, 765 batches, 0 boundary NN, `--stat-tb=rt2_15m_v3.tb.bin`, 23.2 min; measured 2.84 s/pass streaming).
- [x] **Step 2A.2 — Implement `SRMAC003` / `SRMRO003` & Stationary Closed-MDP Solver + Executable Invariant Gate:**
  - Implemented `rt_macro_graph.hpp`, `rt_macro_rollout.hpp`, `rt_macro_solver.hpp`, `build_rt_macro_20row.cpp`, and `solve_rt_macro_20row.cpp` (commit `4f672ca`).
  - **Executable Invariant Gate (`das_tb_test.cpp`):** Passed synthetic 18f RT core unit test (1T == 4T determinism, `earlyMoves` + `adjStates` + `!fitsKey` overhang `OUT → TB2`, `bit 15` `reentryDasBucket`, Opt 1 vs. Opt 2 isolation, Double-Q + lazy subset parity, `macroMargin = 0.05` exact margined Graph-Exact MC `z < 3.0`, and negative corrupt/strided/walker-mismatch checks).
  - Compiled cleanly (`-Wall -Wextra -Werror`), passed full `das_tb_test` (68/68, 11.91M assertions) + `cpp_test_unit` (94/94) + `precompute_static_lint` (0 issues), and cleared the mandatory 3-reviewer code panel + fresh independent code audit (all HIGH/MEDIUM/LOW findings resolved).
- [x] **Step 2A.3 — 500-Board Walker Shootout, Strided Timing Slices & Full `SRMAC003` Discovery:**
  - **500-board Dig Suite shootout (`dig_suite_l19_500.dig.bin`, 10T Mac):** `ply1-rt` achieved 75.29% re-entry / 22.80% died / 18.78 mean pieces at **3,400 ro/s** (1.03s); `ply2-adj` achieved 80.97% re-entry / 18.09% died / 16.21 mean pieces at **718 ro/s** (4.87s, 4.7×–8× slower). Locked **`ply1-rt`** for Pass 0 to fit the local 6-hour budget.
  - **1% strided discovery (`stride = 100`, 15k boards, 6.0s → 2,493 boards/s) & full 1.5M dual `SRMAC003` discovery (`rt18_union_1p5m_dual.mac.bin`, 599.7s = 10.0m, 2,501 boards/s, 804 MB):** 7,685,643 actions (5,847,218 `allOut` [27.84%] + 1,838,425 Opt 2), 30,370,023 slots, **17,927,826 unique `RtMacroNode`s** (`allOut` = 16,138,246; Opt 2 adds +11.1%; dedup = 1.69×).
  - **Unbiased full-distribution rollout probe (`stride = 500`, 100% of 41,106 nodes, 41.0s):** `ply1-rt` sustained **7,022 ro/s** (94.16% re-entry, 5.25% died, 0.59% timeout, 9.17 mean pieces, 3.86 mean lines) → full-core Pass 0 (`125.49M` rollouts @ ~6,800 ro/s) projects to **~5h 08m**.
- [ ] **Step 2A.4 — Pass 0 Overnight Checkpoint (`M = 7`, COMPLETE), Followed by Pass 1 (`M = 14`), Double-Q, Matched NNUE, & Paired L19 Validation:**
  - *Completed Pass 0 Checkpoint (`task-1212`, 5h 31m vs. 5h 32m est, −0.1%):* Built `rt18_union_1p5m_dual_p0.mro.bin` (`125.49M` `ply1-rt` rollouts @ 6,740 ro/s, 94.05% re-entry, 1.4 GiB) + solved and live-verified all 3 stationary 1.5M `SRTBV004` arms (`Opt 1 m = 0.0`, `Opt 2 m = 0.05`, `Opt 2 m = 0.0`; all converged to `≤ 1.9e-6`, 0-hole `maxVBoard`, Graph-Exact MC `z = 0.49–0.88 PASS`).
  - *Next (Pending User Approval):* Distill cold-start, OOD-gated matched v3 256×64 NNUE on the Pass-0 winner (`Opt 2 m = 0.05`, ~15m) + run **1,000 paired L19 games (`seed = 31M`, `--dump-games`)** vs. Arm B 15M (`432,245 ± 1,135`, ~25m), and/or add Pass 1 (`seed = 101M`, `M = 14`, ~5h 10m) for Split-Sample Double-Q before Gate 2A.
- [ ] **Decision Gate 2A (Pause Before Phase 2B):** Verify anchor depression healed (`|Oracle(0) − TB(0)| ≤ 0.15`), pick Opt 1 vs. Opt 2 winner, and confirm paired L19 gain before expanding and executing **Phase 2B (Endgame L200–229 FH Closed-MDP with `line + ΔL > 218` sell-out split)**.

---

## 6. Future Phase Roadmap (JIT Placeholders — Detail Only Upon Entry!)

> [!IMPORTANT]
> **JIT Rule for Implementing Agents:** Do **not** expand or start coding any phase below until the preceding phase passes its gate and the user green-lights it. When entering a phase, write its concrete mini-spec directly against the live code on disk and prove its listed **Executable Invariant Gate** before launching full compute.

- **Phase 2B *(Next After Gate 2A)* — Endgame L200–229 FH 18f RT Policy-Closed MDP (`SRTBS001`, 1.28 GB):**
  - *Goal:* Reuse Phase 2A's 1.5M core, `rt18_union_1p5m_tb2.graph.bin`, `SRMAC003`, and `SRMRO003` with a **2.86 GB `uint16` 68-slice ring buffer** and the **`SELLOUT_SPLIT_LINE = 218`** horizon split (stationary macro-reentry for `linesPost1 + dLines ≤ 218`; Phase 1A `ConvRowTransformer` or short Play-to-230 line-aware continuation for `linesPost1 + dLines > 218`) to replace `dec5_final.tbs.bin` (12.84 GB) and eliminate the L200 → 220 regression.
  - *Executable Gate:* 50-board synthetic FH Graph-Exact MC parity (`|z| < 2`) + 1,000g × 2 paired `fh_shootout_20row` (`seed = 31M, 31.5M`) + 500g Full 18 → 29 (`seed = 30M`, testing both Stitched `SRTBV004` (L < 200) + `SRTBS001` (L ≥ 200) and `fhMin = 210`).

- **Phase 1B *(Active — Executing Now on Un-Warped 1.5M Closed-MDP Anchor)* — Level 19 Stationary Spatial Digger (`conv_row_tx_rt_l19_r1`):**
  - *Anchor:* Un-warped 1.5M Closed-MDP `rt18_closed_1p5m_p0_opt2_m005.tb.bin` (`E = 6.9405`, 103 MB) — zero scale mismatch between TB re-entry targets and runtime hybrid `IN/OUT` comparisons.
  - *Architecture & Format:* `ConvRowTransformer` (805k params, 3-plane 20×10 input, `globalDim = 0`, `outHeads = 14` [7 pieces × 2 DAS buckets], padded 60-bin HL-Gauss `[-0.5, 9.5]`, `valueScale = 1.0`, `flags = SPATIAL_NET_FLAG_DAS_K2`) exported to native C++ Accelerate `SRSPN001` (`spatial_net_20row.hpp`, already supports `globalDim == 0`!).
  - *Data & Labeling (`rt_crn_l19_harvester.cpp` → `SRDIGT02`):*
    - Collect 12,000 train + 1,000 disjoint val stationary L19 `allOut`/double-miss/triple-miss root decisions (`harvest_out_of_tb_teacher_20row --roots-only` on `rt18_closed_1p5m_p0_opt2_m005.tb.bin` + `d10` at `m = 0.00`, strictly `RowsOnlyKey`-excluded from `dig_suite_l19_500.dig.bin` and val).
    - Relabel all legal moves via **stop-at-core CRN rollouts** (`M = 64` train / `M = 128` val, exact NES-stratified, Step 0 + Step 1 bit-identically hoisted, `hMax = 80`, `ply1-rt` outside core): in-TB moves receive exact `V_TB` (0 rollouts), spawn-blocked moves receive `0.0`, and out-of-TB moves play until core re-entry (`R + disc · V_TB`) or top-out (`R`).
    - Supplement with **3,000 clean 0-hole TB boards × 14 heads** (exact `V_TB` values, 42k zero-noise clean anchors) + **1,000 probe-disjoint dead tall slabs/spires (`H = 14..19`)** (`M = 64` CRN rollouts, excluding canonical OOD probes via `RowsOnlyKey`).
  - *Training & Runtime Routing:* MPS `--bf16` (`train_rt_stationary.py`, 16 ep, HL-Gauss `valWeight = 1.0` + Boltzmann `rankWeight = 1.5`, `temp = 0.25`, mandatory dual-bucket stationary OOD gate before `SRSPN001` export). Wire whole-turn batched stationary `SpatialNet20` routing (`--nn-spatial`, `--spatial-margin-stat`, `--spatial-k1-stat`) into `tbnn_precompute_adapter.hpp`, `das_engine_20row.hpp`, `benchmark_20row.cpp`, and `dig_benchmark_20row.cpp` (bit-identical on grounded turns; triggers on `!anyTbGroundedForPiece[n]` or `--nn-only` standalone).
  - *Executable Gates:*
    - [x] Unit test (`das_tb_test.cpp`): stationary `SRSPN001` (`globalDim = 0`) round-trip + grounded turn bit-identical + partial-grounding `bestTbOnly` floor + `Fast2` blend + FH rejection + ungrounded spatial trigger (`spatialK1Stat ∈ {0, 4, -1}`) + 4T determinism (`das_tb_test` 69/69 with 11,906,113 assertions, `cpp_test_unit` 94/94, `precompute_static_lint` 0); passed initial 3-reviewer code gate + fresh 3-reviewer pre-launch panel + final fresh verifier (**PASS: 0 HIGH, 0 MEDIUM**).
    - [x] 200-decision Rule 5 timing slice before full 12k harvest (**1.92 dec/s** with Step-0/1/2 hoisting, `0.000e+00` parity diff, **~140 min** total pipeline ETA) + dual-bucket OOD gate before `SRSPN001` export.
    - [x] **500-board `dig_suite_l19_500.dig.bin` shootout** (`d10` vs. `conv_row_tx_rt_l19_r1` standalone) + **300g paired L19 `benchmark_20row` (`seed = 31M`)** vs. `Opt 2 m=0.05 + d10` (2-ply & 3-ply `allOut`) — **NEGATIVE RESULT (logged in Section 7 below); do not deploy `r1` over `d10`.**

- **Phase 3 *(Novel #1 — First After Proven Wins)* — Advantage/Survival (A, S) Split on Lines 0–199:**
  - *Goal:* Test a γ-free two-headed `(A, S)` spatial digger (lines 0–199 only — keeping lines 200–229 Endgame sell-out separate) trained on low-variance stop-at-core rollouts, plus zero-rollout multi-γ Blackwell tangent tablebase `(A_core, S_core)` extraction (`γ_lo = 0.970` / `γ_hi = 0.980`).
  - *Captured Traps (Do Not Repeat):* Stop strictly on **`b_reentry ∈ CoreTB && holes == 0 && H ≤ neutralMaxH`** (pilot `neutralMaxH ∈ {6, 8}`); include exact neutral potential offset `A_core(b_reentry, c, d)` on surviving rollouts (`R_raw − (ρ/4)·L_clear + A_core`) and `R_dead` on dead rollouts; stratify enough `(b, n, kb)` samples across all 14 heads (not just 12k single-slot boards) + include clean + dead tall-slab anchors and enforce dual-bucket alive-vs-dead OOD checks (`S(dead) ≈ 0`); keep spatial leaves non-negative (`max(0.0, λ(N)·S + A)`) and align mixed IN/OUT TB leaves via Blackwell tangent **`λ(N)·S_core + A_core`** (or `V_TB + (λ(N) − E_TB)·clamp(V_TB / E_TB, 0, 1)` — **never** an unweighted constant shift `+(λ − E_TB)`, which gives near-death in-TB boards phantom survival credit!) with exact clear backup `R(lc) + (λ(N) − (ρ/4)·lc)·S + A`.
  - *Executable Gate:* Unit tests asserting `V(surviving) > V(topout) == 0.0` at `λ ∈ {6.7, 9.5, 15.0}` and `V(S=1, A=0) == V_TB_aligned(empty)`, plus 5-minute Stage-0 neutral pilot + sibling `ΔS` calibration check on `val_rt_l19_as`.

- **Phase 4 *(Novel #2 — After (A, S))* — Selective Deeper Runtime Search (≤ 200 ms 7-Thread p99):**
  - *Goal:* Harvest remaining live latency budget after honest leaves and un-warped TBs are locked.
  - *Captured Traps (Do Not Repeat):* First add ply-2 TB short-circuit + exact ply-3 TB leaf lookup in `rt_nn_boundary_20row.hpp` / `tbnn_precompute_adapter.hpp` applying margin **strictly to ply-3 NN leaves** (removing outer `est3` subtractions for `ply >= 3` at `:974, 1010, 2058, 2078` while preserving `ply == 1/2` margin at `:1010`) and wire `--out-ply3-min-h`/`--out-ply3-min-holes`/`--out-ply3-min-line` into `fh_shootout_20row.cpp` (updating `BaseScoresHeader`). For 4-ply, keep all surviving leaves under **one consistent evaluator** (using `v3` strictly for move ordering/pruning) and prefer **post-reveal 4-ply inside `Edges(φ*)`** (`|Edges(φ*)| ≈ 2–6`) if pre-reveal `7^3` fanout exceeds 200 ms 7-thread p99.
  - *Executable Gate:* Determinism + 2-thread vs. 10-thread invariance tests + measured 7-thread p99 ≤ 200 ms micro-benchmark before 500-game Full runs.

- **Phase 5 *(Ship Gate & Deployment)* — Untouched Seed 700,000 Ship Gate & `src/` Integration Proposal:**
  - *Goal:* Assemble the validation progression table directly from saved Gate 0–4 `--dump-games` logs (zero redundant re-runs), run the one-shot untouched `seed = 700,000` uncapped 18 → top-out gate (`./build/benchmark_20row --mode=full18 --max-lines=uncapped --agent=precompute --games=100 --seed=700000 --rt=18 --das=1 --breadth=-2 --playouts=200 --playout-len=8 --threads=1` [~3.6 hours; 1,000 games for TB/NN arms]), and obtain explicit user approval before editing `src/backend/live_game_server.cpp` (running the full `AGENTS.md` verification matrix including `precompute_verify`, `precompute_tsan`, `speed_benchmark`, and `wasm_build`).

*(Explicitly Out of Scope unless separately approved: alternative architectures like `resnet_row_tx` / 2M `large`, custom 7.5 Hz/DAS reachability planes, Round-2 2-ply RT self-distillation, Level 18 spatial/Closed-MDP unless Gate 0 trips > 0.25, ≥ 2.0M CCX43 scaling, sparse stratified extra passes, MAC-4 L224–229 rollouts, and open-ended MCTS.)*

---

## 7. Results & Observations Log

*(Append paired `--dump-games` results, 250-line `emp975` checks, 1% timing slices, and reviewer sign-offs below as each phase executes.)*

### Starting Verified Baseline (Pre-Phase 0, December 3–8, 2026)

| Arm / Milestone | Benchmark & Seed | Games | Mean Score ± SE | Median | Survival / Goal | TRT | TB Hit | Wall Speed (Host) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Production StackRabbit 200 ms (b = −2) | Full 18 → 29 (seed 30M, score at L = 230) | 40 | 1,071,786 | — | 95.0% killscreen | — | — | ~214 ms/move (7-thread live) | Uncapped 18 → top-out: 1,074,642 ± 13,120 (82.5% maxout) |
| Level 18 `dec3_18stat_nb_g975_15m` + `d10` | L18 0 → 130 (seed 30M, 3-ply `allOut` k = 6) | 500 | 643,496 ± 1,729 | 643,340 | 99.2% (496/500) | 83.3% | 96.75% | 3.290 ms/move (16-thread CCX43) | Needs 2,000-game Mac confirm; known `spire_H18` = +1.7646 |
| Level 19 Arm A (`nov26` + `dec4_d05`) | L19 0 → 100 (seed 31M, 3-ply `allOut` k = 6) | 3,000 | 429,371 ± 1,187 | 440,000 | 96.10% (117 top-outs) | 66.5% | 95.13% | 4.786 ms/move (10-thread Mac) | Currently deployed in Dec 6 Full 18 → 29 stack |
| Level 19 Arm B (`rt2_15m_v3` + `d10`) | L19 0 → 100 (seed 31M, 3-ply `allOut` k = 6) | 3,000 | **432,245 ± 1,135** | 441,200 | **96.87% (94 top-outs)** | 66.7% | 95.16% | 4.479 ms/move (10-thread Mac) | **+2,874 ± 1,078 (z = +2.67)** paired over Arm A; `allOut` = 1.97%; m = 0.22 < Messy p95 (+0.2720) |
| Endgame `dec5_final` (`fhMin` = 210, `mFh` = 0.150) | L200 → 230 (seed 31M, 3-ply `allOut` k = 6) | 985 | 196,346 ± 1,313 | — | 93.8% (L220 → 230) | 69.7% | 94.4% / 86.1% | — | +14,246 over `stat_only`; **unconditional** L220 → 230 = **+76,801**; −784 to −1,789 on L200 → 220 |
| Full 18 → 29 Dec 6 Champion (Arm A + `dec5_final`) | Full 18 → 29 (seed 30M, 230-line cap, 585 moves/game) | 500 | 1,179,570 ± 4,863 | 1,193,300 | 90.2% killscreen (93.4% L220 → 230) | — | 85.16% (L220–229) | 2.602 ms/move (16-thread CCX43) | 300-game subset: 1,183,598 ± 5,837 (median 1,202,060, 97.0% maxout) |

### Execution Log

#### Phase 0 — Arm B Full 18 → 29 Baseline & Renewal Anchor Checks (December 22, 2026)

| Run | Mode & Seed | Games | Mean Score ± SE | Median | Survival / Goal | TRT | TB Hit (`allOut` / `ply3`) | Wall Speed (10T Mac) | Key Diagnostic |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **RT18 Baseline (Arm B + `dec5_final`)** | Full 18 → 29 (seed 30M, `fhMin` = 210, `mFh` = 0.150) | 500 | **1,180,984 ± 5,040** | 1,196,900 | 99.2% trans, **92.6% KS**, 96.6% ≥ 1M | 76.3% | 95.45% (1.58% / 2.35%) | 25.9 min (5.327 ms/mv) | Uncond `scoreAt200` = 988,713; `scoreAt220` = 1,105,216 (cond 1,119,393); `surv220→230` = 463/482 (96.1%); `hit220–229` = 85.97% |
| **L19 Arm B Renewal Anchor** | L19 100L `--start-rt-anchor` (seed 90M, m = 0.10) | 300 | 433,116 ± 3,574 | 442,200 | 96.7% (100L) | 67.0% | 95.49% (1.77% / 2.55%) | 6.9 min (5.336 ms/mv) | `emp975` raw = 6.8353 ± 0.0499; **renewal `inf` = 7.3741 ± 0.0569** (`meanD` = 0.0731) vs. `TB(0)` = 6.6810 → **diff = +0.6932 Teq** (+12.2σ) |
| **L18 `dec3` Renewal Anchor** | L18 130L `--start-rt-anchor` (seed 90M, m = 0.10) | 300 | 641,667 ± 2,114 | 641,060 | 99.7% (130L) | 82.9% | 96.75% (0.83% / 1.36%) | 7.8 min (4.652 ms/mv) | `emp975` raw = 8.5375 ± 0.0341; **renewal `inf` = 8.8449 ± 0.0353** (`meanD` = 0.0347) vs. `TB(0)` = 8.3327 → **diff = +0.5122 Teq** (+14.5σ) |

- **RT18 Baseline Death Histogram (37 deaths in 500 games):** lines 0–119 = 4, 120–129 = 0, 130–199 = 10, 200–209 = 0, 210–219 = 4, **220–229 = 19 (51.4% of all deaths)**.
- **Dual-Bucket OOD Probes (both clean & monotonic):**
  - L18 `dec3`: `dasBucket = 1`: empty 8.3321, H8 8.3777, H12 6.4451, H14 1.9124, H16 0.0067, 3hole_H12 3.5006, spire_H18 1.7646; `dasBucket = 0`: empty 8.3340, H8 8.3792, H12 6.3731, H14 1.8035, H16 −0.0804, 3hole_H12 3.4495, spire_H18 1.6054.
  - L19 Arm B `rt2_15m_v3_256_d10`: `dasBucket = 1`: empty 6.6736, H8 6.4001, H12 1.1868, H14 0.1932, H16 −0.0343, 3hole_H12 0.6901, spire_H18 0.2295; `dasBucket = 0`: empty 6.6914, H8 6.1494, H12 1.1548, H14 0.1970, H16 −0.0232, 3hole_H12 0.6817, spire_H18 0.2322.
- **Anchor Finding:** Both stationary 18f RT tablebases are materially depressed relative to their live 3-ply `allOut` policy (`+0.6932 Teq` on L19, `+0.5122 Teq` on L18 — even raw 100-line/130-line returns exceed `TB(0)` before renewal tail correction). This validates why Phase 1A's zero-TB-bootstrap Play-to-230 CRN approach is the right immediate attack, and confirms that Phase 2's Closed-MDP core must precede Phase 1B on L19.

#### Phase 1A — Endgame Native C++ Spatial Evaluator (`conv_row_tx_rt_eg_r1`, December 22, 2026)

**Offline Evaluation on Disjoint Warp-Free `val_rt_eg_crn1k` (1,000 dec / 991 signal, M = 128):**

| Model | Overall Top-1 | Mean Q-Regret | Cont MAE | Cont Bias | Messy p95 | T2 Top-1 (Regret) | T3 Top-1 (Regret) | L220–229 Regret | Dual-Bucket OOD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dec5_final.nn.bin` (MLP baseline) | 57.42% | 3,195 pts | 24,972 pts | −18,854 pts | +19,214 pts | 53.55% (5,002) | 40.56% (5,454) | 2,199 pts | — |
| `conv_row_tx_rt_eg_rw0` (`rankW = 0`) | 59.03% | 2,729 pts | 8,656 pts | −2,170 pts | +16,702 pts | — | — | — | **FAIL** (`spire_H18` +65.7k/+83.5k @L200) |
| **`conv_row_tx_rt_eg_rw15` (`r1`, ep 10)** | **59.03%** | **2,619 pts** | **8,607 pts** | **−2,862 pts** | **+15,946 pts** | **61.61% (2,537)** | **54.44% (3,412)** | **2,009 pts** | **PASS (all L = 200, 210, 220, 228)** |

**Native C++ Paired Benchmarks (`VECLIB_MAXIMUM_THREADS=1`, Accelerate `microBatch = 32`):**

| Benchmark & Seed | Arm | Games (Valid) | Mean Score ± SE | Paired vs. Baseline | `hit220` | `surv220→230` | `dScore(220→230)` | TRT | Speed (10T Mac) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Endgame L200 → 230 (`seed = 31M`) | `dec5_base` (3-ply `allOut` k = 6) | 984 | 197,300 ± 1,272 | — | 85.8% | 94.9% | +79,497 | 69.8% | 76.48 ms/mv (595.5s) |
| Endgame L200 → 230 (`seed = 31M`) | `spatial_k0_m000` (1-ply spatial) | 984 | 197,185 ± 1,297 | −115 ± 469 (−0.25σ) | 86.8% | 93.5% | +79,643 | 70.1% | 33.66 ms/mv (261.1s, 2.27×) |
| Endgame L200 → 230 (`seed = 31M`) | `spatial_k0_m0556` (1-ply spatial) | 984 | 197,315 ± 1,292 | +15 ± 464 (+0.03σ) | 86.8% | 93.7% | +79,795 | 70.1% | 33.81 ms/mv (262.3s, 2.27×) |
| Endgame L200 → 230 (`seed = 31M`) | `spatial_k6_m000` (2-ply k1 = 6) | 984 | 198,167 ± 1,244 | +867 ± 425 (+2.04σ) | 86.7% | 95.0% | +79,922 | 69.9% | 51.43 ms/mv (399.3s, 1.49×) |
| Endgame L200 → 230 (`seed = 31M`) | **`spatial_k6_m0556` (2-ply k1 = 6)** | 984 | **198,161 ± 1,254** | **+861 ± 426 (+2.02σ)** | **86.9%** | **95.3%** | **+79,990** | **69.9%** | **51.63 ms/mv (400.8s, 1.49×)** |
| Endgame L200 → 230 (`seed = 31M`) | `spatial_k6_m1500` (2-ply k1 = 6) | 984 | 198,056 ± 1,258 | +755 ± 428 (+1.77σ) | 87.3% | 95.3% | +79,825 | 70.0% | 51.00 ms/mv (395.5s, 1.50×) |
| Endgame L200 → 230 (`seed = 31.5M`) | `dec5_base` (3-ply `allOut` k = 6) | 987 | 196,004 ± 1,226 | — | 84.8% | 94.4% | +78,687 | 69.3% | 80.02 ms/mv (627.7s) |
| Endgame L200 → 230 (`seed = 31.5M`) | **`spatial_k6_m0556` (2-ply k1 = 6)** | 987 | **197,777 ± 1,136** | **+1,774 ± 458 (+3.87σ)** | **86.8%** | **94.8%** | **+79,976** | **69.7%** | **53.31 ms/mv (416.9s, 1.50×)** |
| Endgame L200 → 230 (`seed = 31.5M`) | `spatial_k6_m000` (2-ply k1 = 6) | 987 | 197,780 ± 1,130 | +1,776 ± 469 (+3.79σ) | 86.6% | 94.4% | +79,976 | 69.7% | 53.93 ms/mv (421.9s, 1.49×) |
| **Pooled Endgame (`31M + 31.5M`)** | **`spatial_k6_m0556` vs. `dec5_base`** | **1,971** | **197,969 vs. 196,651** | **+1,318 ± 313 (+4.21σ)** | **+1.5%** | **+0.40%** | **+892** | **+0.25%** | **1.50× faster** |
| Full 18 → 29 (`seed = 30M`, 230 cap) | `RT18 Baseline` (Phase 0 Arm B) | 500 | 1,180,984 ± 5,040 | — | 85.97% | 96.1% (463/482) | +78,597 | 76.3% | 5.327 ms/mv (25.9m) |
| Full 18 → 29 (`seed = 30M`, 230 cap) | **`Arm B + spatial_k6_m0556`** | 500 | **1,181,323 ± 5,026** | **+339 ± 580 (+0.59σ)** | **86.90%** | 95.0% (457/481) | **+79,025** | **76.4%** | **4.040 ms/mv (19.6m, 1.32×)** |

**Standalone Spatial Diagnostic (Zero 12.84 GB FH Tablebase, `FH_TB = none`, `seed = 31M`):**

| Arm (L200 → 230, Zero FH TB) | Games | Mean Score ± SE | vs. `stat_only` | vs. `dec5_base` (197,300) | `r220` | `surv220→230` | `d220` | TRT | Speed (10T-sum) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `stat_only` (L19 stationary `rt2_15m_v3`) | 984 | 182,630 ± 1,202 | — | −14,671 (−16.72σ) | 99.0% | 99.9% | +63,970 | 66.3% | 55.88 ms/mv (409.7s) |
| `spatial_only_200_k0` (1-ply, L200–229) | 984 | 158,104 ± 1,538 | −24,526 | −39,196 (−25.59σ) | 94.9% | 78.7% | +63,482 | 57.5% | 13.67 ms/mv (105.7s) |
| `spatial_only_210_k0` (1-ply, L210–229) | 984 | 174,220 ± 1,406 | −8,410 | −23,080 (−19.67σ) | 96.4% | 80.5% | +65,532 | 63.9% | 31.50 ms/mv (246.4s) |
| **`spatial_only_210_k4` (2-ply `k1 = 4`, L210–229)** | 100 | **195,139 ± 3,512** | **+12,094 ± 2,713 (+4.46σ)** | ~−2,160 | **99.0%** | **87.9%** | **+75,869** | **70.1%** | 365.43 ms/mv (291.2s) |

- **Standalone Takeaway:** Because `conv_row_tx_rt_eg_r1` was trained as an out-of-TB crisis specialist (11,922 messy/frontier decisions + only 1,500 clean boards across 30 lines ≈ 50/line), pure 1-ply standalone drops to 174.2k (80.5% survival) from clean-stack blunders. With 2-ply `k1 = 4` lookahead, however, the single 3.2 MB net jumps +20.9k to **195,139** (+12,094 / +4.46σ over `stat_only`, 70.1% TRT), capturing ~82% of the entire 12.84 GB FH tablebase's endgame gain with zero FH tablebase (at ~365 ms/mv 10T-sum vs. 51.6 ms/mv when gated behind a clean tablebase).
- **Latency Accounting:** 10-thread benchmark wall speed improved **1.32×** on Full 18 → 29 (`5.327 → 4.040 ms/mv`) and **1.50×** on Endgame (`76.5–80.0 → 51.6–53.3 ms/mv` 10T-sum). Single-game 1-thread wall latency on Full 18 → 29 (5 games) measured **22.19 ms/mv** (~3.5–5.0 ms/mv live on 7 threads, well inside the ≤ 15 ms/mv Fast target).
- **Updated Full 18 → 29 Death Histogram (500g, seed 30M — 43 deaths vs. 37 baseline; 90/500 games diverged in L210–229):**
  - Lines 0–119 = 4 (unchanged), 120–129 = 0, 130–199 = 10 (unchanged), 200–209 = 0, 210–219 = 5 (vs. 4), 220–229 = 24 (vs. 19). On the 450 games where both arms reached killscreen, `spatial_k6_m0556` led by `+510.5 ± 533.9` pts; on the 20 survival-flip games, `sp_only` wins (7) averaged `+28,469` vs. `base_only` losses (13) averaging `−19,558`.
- **Key Strategic Takeaway for Stop & Reassess:** Phase 1A cleanly validates native Accelerate `ConvRowTransformer` + warp-free Play-to-230 CRN (`+1,318 pts / +4.21σ` across 1,971 Endgame games, +0.40% L220→230 survival on both 1k Endgame seeds, 1.50× faster). However, replacing only the ~5–8% triggered ungrounded turns in L210–229 caps total Full 18 → 29 upside at ~+1k–2k pts because ~87% of L220–229 moves and ~94% of L210–219 moves still execute the Cause-1-warped `dec5_final.tbs.bin`, and L19 stationary `rt2_15m_v3.tb.bin` sits **+0.6932 Teq** depressed below its live oracle. **Phase 2 (2-Bucket 18f RT Policy-Closed MDP for L19 stationary + Endgame)** is clearly the next highest-leverage attack (and is required before Phase 1B).

#### Pre-Phase-2 State-Space Census — Sizing the 18-Frame RT Core (`rt_state_census`, December 22, 2026)

Before building Phase 2's Policy-Closed MDP on an assumed 500k 0-hole core copied from 30 Hz, we built [rt_state_census.cpp](../../experimental/das_tablebase/rt_state_census.cpp) (3-reviewer + fresh independent review sign-off; unbiased `hashBoardKeySlot` tie-breaker on tied visit counts) and ran a **693,677-game (102.98M-move) 18-frame RT state-space census** (`experimental/das_tablebase/data/rt18/census/`, initial 200k pilot `task-763`/`task-769` + expanded 700k run `task-816` in 35.1 min on 10T Mac):
- **Bulk Collection (14 chunks, ~720 MB total on disk):**
  - **L19 Stationary (`l19_chunk_{0..5}.srcen.bin`, seeds 21.0M..21.5M):** 300,000 games × 100 lines = 72,481,560 moves (ε = 0.02 TB-unbiased 1-ply NN top-4, `m = 0.10`) → 11,518,278 unique boards, **2,956,340** with visits ≥ 2 (**2,002,715** with visits ≥ 3; split-half Pearson r = **0.99907**).
  - **Endgame L200 → 230 (`eg_chunk_{0..7}.srcen.bin`, seeds 22.0M..22.7M):** 393,677 valid segments (`fhMin = 210, fhMargin = 0.150`, single-pass `BAND_WIDTH = 2`) = 30,494,553 moves → 7,587,188 unique boards, **1,757,014** with visits ≥ 2 (**1,157,267** with visits ≥ 3; split-half Pearson r = **0.99033**).
  - **Combined Union (`6 L19 + 8 EG`, 70.4% / 29.6% move weighting):** 102,976,113 moves → 16,518,786 unique boards, **3,786,782** with visits ≥ 2 (**2,559,212** with visits ≥ 3, **1,675,016** with visits ≥ 5; split-half Pearson r = **0.99894**).
- **Dead-Weight Audit of Current 15M Tablebases (across all 102.98M moves):**
  - **`rt2_15m_v3.tb.bin` (15.0M boards):** **62.96% (9.44M boards) still had 0 visits** (68.03% dead on L19 alone), 14.41% had 1 visit, and only **22.63%** had visits ≥ 2.
  - **`dec5_19fh_nb_endgame200_229_15m_final.tbs.bin` (15.0M boards):** **63.54% (9.53M boards) still had 0 visits** (**77.32% dead** across 393,677 Endgame segments alone!). Meanwhile, **99.90%** of union boards with visits ≥ 10 (973k) and **99.30%** with visits ≥ 5 (1.68M) already reside inside `rt2_15m_v3`.

**Unbiased Live ε = 0 Gameplay Coverage Curves (700k-Game Union All-Holes Ranking, `report_union_700k.txt`, `task-816`):**
Evaluated on **200 live Arm B 3-ply `allOut` L19 games** (51,065 moves; 38,221 with exact 7-piece ply-1+2 grounding, seed 91.0M) and **300 live Phase 1A Spatial Endgame games** (`dec5_final + conv_row_tx_rt_eg_r1` at `spatialK1 = 6, m = 0.0556, fhMin = 210`, 23,721 moves including 7,455 L210–219 and 8,788 L220–229, seed 91.5M):

| Core Size (All-Holes Union, 103M mv) | Min Visits | L19 State Hit | L19 Any Ply-1 | L19 P12 (nextP) | L19 P12 (all 7) | L210–219 State Hit | L220–229 State Hit | L220–229 Any Ply-1 | L220–229 P12 (nextP) | L220–229 P12 (all 7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **100k** | 147 | 57.26% | 64.08% | 75.18% | 64.15% | 55.14% | 45.51% | 60.32% | 75.42% | 62.01% |
| **250k** | 53 | 70.61% | 76.20% | 84.10% | 76.26% | 69.98% | 58.55% | 71.38% | 83.18% | 72.85% |
| **500k** *(initial guess)* | 23 | 78.96% | 83.35% | 88.94% | 83.34% | 79.21% | 67.84% | 78.72% | 87.82% | 79.96% |
| **750k** | 13 | 82.97% | 86.70% | 91.15% | 86.70% | 83.59% | 72.35% | 82.10% | 89.85% | 83.14% |
| **1.0M** | **9** | **85.37%** | **88.66%** | **92.35%** | **88.72%** | **86.06%** | **75.38%** | **84.07%** | **91.02%** | **85.05%** |
| **1.50M** *(Mac sweet spot)* | **5** | **88.09%** | **90.92%** | **93.74%** | **90.89%** | **89.35%** | **78.78%** | **86.49%** | **92.23%** | **87.37%** |
| **2.0M** *(high-coverage)* | **4** | **89.66%** | **92.26%** | **94.51%** | **92.26%** | **90.96%** | **80.86%** | **88.09%** | **93.08%** | **88.85%** |
| **2.50M** | 3 | 90.68% | 93.02% | 94.98% | 92.99% | 91.78% | 82.13% | 88.95% | 93.57% | 89.69% |
| **2.56M** *(all visits ≥ 3)* | 3 | 90.80% | 93.12% | 95.04% | 93.07% | 91.91% | 82.21% | 89.03% | 93.63% | 89.76% |
| **3.0M** | 2 | 91.24% | 93.54% | 95.31% | 93.49% | 92.43% | 83.05% | 89.60% | 93.95% | 90.27% |
| **3.79M** *(all visits ≥ 2)* | 2 | 92.06% | 94.20% | 95.77% | 94.15% | 93.19% | 84.17% | 90.25% | 94.37% | 90.82% |
| *Ref: 15M existing TB* | — | *94.32%* | *96.28%* | *97.18%* | *96.19%* | *95.81%* | *88.35%* | *92.80%* | *95.46%* | *93.23%* |

**Three Decisive Architectural Findings for Phase 2:**
1. **Smooth power-law curve confirms 1.5M (Mac sweet spot) to 2.0M (high-coverage knee), NOT 500k:** Marginal `StateHit` gains per +500k boards decay cleanly as **+6.41% / +7.54%** (`500k → 1.0M`), **+2.72% / +3.40%** (`1.0M → 1.5M`, `MinVis = 5`), **+1.57% / +2.08%** (`1.5M → 2.0M`, `MinVis = 4`), **+1.02% / +1.27%** (`2.0M → 2.5M`, `MinVis = 3`), and **+0.56% / +0.92%** (`2.5M → 3.0M`, `MinVis = 2`) on L19 / L220–229 respectively. At **1.5M**, we hit **88.1% L19 / 89.4% L210–219 / 78.8% L220–229 `StateHit`** (93.7% / 92.2% `P12(nextP)`); at **2.0M**, we cross **89.7% / 91.0% / 80.9%** (94.5% / 93.1% `P12(nextP)`).
2. **All-Holes beats Clean-Only (holes == 0) by +5.9% to +6.8% on 18f RT (opposite of 30 Hz!):** Unlike 30 Hz (where instant taps keep nearly all play on 0-hole boards), 18-frame reaction-time lag forces frequent 1-hole and 2+-hole recovery surfaces even under optimal play. Filtering to 0-hole boards caps out at 2.21M total visits ≥ 2 boards and loses **−5.92% L19 State Hit** at 1.5M (82.17% vs. 88.09%; −5.41% on L210–219, −2.13% on L220–229) and **−6.79%** at 2.0M (82.87% vs. 89.66%; −2.62% on L220–229). Near-clean (holes ≤ 1) still loses −3.07% at 1.5M and −3.51% at 2.0M. Phase 2 must rank by **all-holes visit popularity**.
3. **One Shared Union Core (`6 L19 + 8 EG`) strictly dominates L19-only and essentially matches EG-only:** Comparing `report_l19_300k.txt`, `report_eg_400k.txt`, and `report_union_700k.txt`, the 70/30 union **beats L19-only on L19 at every size** (`88.09%` vs. `87.93%` at 1.5M; `89.66%` vs. `89.45%` at 2.0M), **beats EG-only on L210–219** (`89.35%` vs. `87.99%` at 1.5M), and stays within **0.25–0.33%** of EG-only on L220–229 (`78.78%` vs. `79.11%` at 1.5M) — proving one shared core serves both stationary L19 and Endgame FH cleanly.

**Phase 2 Closed-MDP Resource Scaling (K = 2, 14 values/board):**

| Core Size `N` | `SRTBV004` Indexed RAM | `SRTBS001` 30-Slice (L200–229) | `SRTBS001` 100-Slice (L130–229) | 68-Slice `float` Ring RAM (`uint16` Ring) | Live 18f RT Coverage (L19 / L220 StateHit, P12 nxt) | Practical Fit |
|---|---:|---:|---:|---:|---|---|
| **500k** | 45 MB | 428 MB | 1.41 GB | 1.90 GB (0.95 GB) | 79.0% / 67.8% (88.9% / 87.8%) | Fast prototype, but 32% sell-out exit rate |
| **1.0M** | 90 MB | **856 MB** | 2.82 GB | **3.81 GB** (1.90 GB) | **85.4% / 75.4%** (92.4% / 91.0%) | Fast Mac proving ground; 100% resident |
| **1.5M *(LOCKED)*** | 135 MB | **1.28 GB** | 4.22 GB | 5.71 GB (**2.86 GB**) | **88.1% / 78.8%** (93.7% / 92.2%) | **Locked shared Phase 2 core** (w/ `uint16` ring); 10× smaller than `dec5_final`; Endgame FH splits out-of-core exits at `line + ΔL > ~218` to line-aware sell-out |
| **2.0M** | 180 MB | **1.71 GB** | 5.63 GB | 7.62 GB (**3.81 GB**) | **89.7% / 80.9%** (94.5% / 93.1%) | **High-coverage knee** (tight on 16 GB Mac; trivial on 61 GB CCX43) |
| **3.0M** | 270 MB | 2.57 GB | 8.45 GB | 11.4 GB (5.71 GB) | 91.2% / 83.1% (95.3% / 94.0%) | Diminishing returns (+1.5% / +2.2% for +50% cost); CCX43-only solve |

#### Phase 2A — Stationary L19 1.5M Policy-Closed MDP Pass-0 Checkpoint (December 23, 2026)

Implemented the 2-bucket 18-frame RT Policy-Closed MDP stack (`rt_macro_graph.hpp`, `rt_macro_rollout.hpp`, `rt_macro_solver.hpp`, `build_rt_macro_20row.cpp`, `solve_rt_macro_20row.cpp`, plus `!fitsKey` overhang ply-2 `OUT → TB2` and `SurfHoles` Bloom fast path in `solver_fh_20row.hpp`, commit `4f672ca`), passed 68/68 `das_tb_test` (11.91M assertions) + 94/94 `cpp_test_unit` + 0 static-lint issues + 3-reviewer + fresh independent code audits, and executed the Pass-0 overnight checkpoint (`task-968`, `task-1119`, `task-1163`, `task-1174`, `task-1212`):

- **Artifacts Built (`experimental/das_tablebase/data/rt18/phase2/`):**
  - `rt18_union_1p5m.states.bin`: 1,500,000 boards (23 MB, `MinVis = 5`, `sibFill = 0`, 5.7s).
  - `rt18_union_1p5m_tb2.graph.bin`: 7.02 GB `SRFHGR01 --out-tb2=1` (0 boundary NN, 765 batches, 23.2m build, 2.84 s/pass streaming; guaranteed cache HIT across all Phase 2A solves and future Phase 2B Endgame FH).
  - `rt18_union_1p5m_dual.mac.bin`: 804 MB `SRMAC003` (10.0m, 2,501 boards/s) — 7,685,643 actions (5,847,218 `allOut` [27.84%] + 1,838,425 Opt 2), 30,370,023 slots, **17,927,826 unique `RtMacroNode`s** (`allOut` = 16,138,246; Opt 2 adds +11.1%; dedup = 1.69×).
  - `rt18_union_1p5m_dual_p0.mro.bin`: 1.4 GiB `SRMRO003` Pass 0 (`seed = 100,000,000`, `ply1-rt`, `hMax = 80`) — **125,494,782 rollouts** in **310.3m (5h 10m)** at **6,740 ro/s** (94.05% re-entry, 5.36% died, 0.59% timeout, 9.28 mean pieces, 3.93 mean lines).

**500-Board Dig Suite Rollout Walker Shootout (`dig_suite_l19_500.dig.bin`, 1.5M core, 7 trials/board, 10T Mac):**

| Walker | Re-Entry % | Died % | Timeout % | Mean Pieces | Mean Disc Reward | Throughput | Wall Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ply1-rt` *(locked for Pass 0)*** | 75.29% | 22.80% | 1.91% | 18.78 | 0.4573 | **3,400 ro/s** | 1.03s |
| `ply2-adj` (1-ply-pre + 2-ply-post `Adj(φ*)`) | **80.97%** (+5.68 pp) | **18.09%** | **0.94%** | **16.21** | 0.4441 | 718 ro/s | 4.87s (4.7×–8× slower) |

**Pass-0 (`M = 7`, Zero NN in Bellman) Dual Opt 1 vs. Opt 2 Solves & Live Executable Verification:**

| Arm (`SRTBV004`, 103 MB, γ = 0.975 line) | Solve Wall | Resid | `E[V(0,full)]` | `maxVBoard` | Graph-Exact RT MC (2,000g) | Live Verify (500g × 100L, `ply1-rt`, seed 90M) | 100L Surv (`hMaxTO`) | `Oracle − TB` (`ply1-rt`) |
|---|---:|---:|---:|---|---|---|---:|---:|
| *Ref: `rt2_15m_v3` (15M Soft-NN, 1.0 GB)* | *~2.5h* | — | *6.68100* | — | — | *7.3741 ± 0.0569 (3-ply `allOut`)* | *96.7%* | ***+0.6932 (+12.2σ)*** |
| `Opt 1` (`allOutOnly = 1, m = 0.00`) | 185.3s (12 out) | `1.91e-6` | **6.95113** | `H=10, 0h, 7.445` | `6.9301 ± 0.0334` (`z = 0.63 PASS`, `steps = 1144.9`, `macDeath = 80.55%`) | `6.8341 ± 0.0682` (86.32% in-core) | 83.80% (9) | −0.1170 (−1.7σ) |
| **`Opt 2` (`m = 0.05`) *(Pass-0 Leader)*** | **112.6s (8 out)** | **`1.75e-6`** | **6.94050** | **`H=10, 0h, 7.437`** | **`6.9124 ± 0.0319`** (unmarg `6.9914`, `z = 0.88 PASS`, `steps = 1220.7`, `macDeath = 76.85%`) | **`6.9071 ± 0.0666`** (86.58% in-core) | **87.20% (5)** | **`−0.0334` (−0.5σ)** |
| `Opt 2` (`m = 0.00`) | 155.1s (8 out) | `1.58e-6` | **7.02175** | `H=10, 0h, 7.504` | `7.0062 ± 0.0318` (`z = 0.49 PASS`, `steps = 1204.3`, `macDeath = 77.95%`) | `6.8788 ± 0.0690` (85.36% in-core) | 85.20% (8) | −0.1430 (−2.1σ) |

**Key Takeaways from Pass-0 Overnight Checkpoint:**
1. **Closed-MDP internal realizability verified:** All 3 arms converged cleanly to `≤ 1.91e-6` residual in 1.9–3.1 min on the cached 7.02 GB `SRFHGR01` graph, with healthy 0-hole `H = 10` `maxVBoard` (`7.437–7.504 << 10.383`) and Graph-Exact RT MC `z = 0.49–0.88 PASS`. Even with a 10× smaller 1.5M core and fast 1-ply rollout walker, `E[V_closed(0)]` lifted **+0.26 to +0.34 Teq** above `rt2_15m_v3.tb.bin` (`6.6810 → 6.9405–7.0218`), and `Opt 2 m = 0.05` achieved `Oracle(ply1-rt) − TB = −0.0334 Teq` (within 0.5σ of exact zero!).
2. **Opt 2 (`m = 0.05`) beats both Opt 1 and un-margined Opt 2 (`m = 0.00`) on Pass 0:** Un-margined `Opt 2 m = 0.00` exhibited the predicted `M = 7` winner's curse (`Oracle − TB = −0.1430 Teq`, 85.20% live survival), whereas `m = 0.05` neutralized the winner's curse (`−0.0334 Teq`), beat `Opt 1` by **+3.40 percentage points in 100L live survival** (`87.20%` vs. `83.80%`) and **+0.073 Teq** in live renewal return (`6.9071` vs. `6.8341`), and extended Graph-MC `steps` from `1,144.9 → 1,220.7` (`macDeath 80.55% → 76.85%`).
3. **Initial 300-Game Paired L19 Gameplay Readout (`seed = 31,000,000`, games `0..299`, `3-ply[allout, k = 6]`, `task-1289`, 12.1m):**
   - **Closed 1.5M `Opt 2 m = 0.05` (103 MB) + existing `d10` (`m = 0.00`):** **`439,923 ± 3,762`** (`med = 443,400`, `p90 = 500,400`, `max = 561,200`), **`goal(100l) = 292/300 (97.33%, 8 top-outs)`**, **`TRT = 68.0%`**, `emp975 inf = 7.4050 ± 0.0659` (`diff = +0.4645` vs. `TB(0) = 6.9405`), `hit = 88.56%`, `allOut = 5.97%`, `ply3 = 8.77%`, `9.399 ms/mv`.
   - **Paired vs. Arm B 15M (`rt2_15m_v3` 1.0 GB + `d10` `m = 0.10`, `436,787`, `288/300 = 96.00%` goal on the same 300 games):** **`+3,136 ± 4,494` (`z = +0.70`, W/T/L = `166 / 1 / 133`, 55.5% win rate, −33% deaths, +1.3% TRT)** — matching or beating the 10× larger 15M Soft-NN champion even at Pass 0 (`M = 7`) with a `−0.26 Teq` scale-mismatched MLP!
4. **Checkpoint Boundary (Awaiting User Approval):** Ready for user decision on next step: (a) higher-power 1,000g–1,500g paired confirmation / Opt 1 vs. Opt 2 comparison, (b) Phase 1B stationary L19 Spatial Digger (`conv_row_tx_rt_l19_r1`) anchored on this un-warped 1.5M TB (executed below), (c) additive Pass 1 (`seed = 101M`, `M = 14`, ~5h 10m), or (d) moving to Phase 2B Endgame FH (`SELLOUT_SPLIT_LINE = 218`).

#### Phase 1B — Level 19 Stationary Spatial Digger (`conv_row_tx_rt_l19_r1`) Result & Diagnosis (December 23, 2026)

Built and ran the full Phase 1B stationary spatial pipeline (`4c5da8b`, `task-1611`: **2h 28m** vs. 2h 20m est, +6.0% Merit) anchored on `rt18_closed_1p5m_p0_opt2_m005.tb.bin` (`E = 6.9405`), producing `conv_row_tx_rt_l19_r1.spn.bin` (3.0 MB, 783,772 params, `globalDim = 0`, 14 heads, 60-bin HL-Gauss `[-0.5, 9.5]`):
- **Harvest & Training (`task-1611`):** 12,000 train roots (3,600 T1 / 3,600 T2 / 4,800 T3, 252,003 moves, 12.7m), 1,000 disjoint `M = 128` val decisions (18.6m, 66.5% re-entry), 41,514 value-only anchors (2,751 clean × 14 + 1,500 dead × 2 buckets, 19.1s), 3 × 4,000 `M = 64` CRN train shards (Step-0/1/2 hoisted, 67.3–67.7% re-entry, mean 25.0 pieces, ~37m/shard), and 16-epoch MPS `--bf16` training (`5.9m`, `21.4s/ep`).
- **Validation & OOD Audit (`ep 13 *BEST*`):** `top1 = 58.42%`, `reg = 0.1370 Teq`, `mae = 0.4470`, `bias = +0.0660`, **`messyP95 = +1.3518`**, `T1 = 60.7% / T2 = 61.0% / T3 = 54.8%`. Dual-bucket stationary OOD audit **PASSED** (`kb = 1`: `empty = 6.794`, `clean_H8 = 5.870`, `clean_H12 = 0.093`, `clean_H14 = 0.041`, `clean_H16 = 0.038`, `clean_H18 = 0.049`, `3hole_H12 = 0.071`, `spire_H18 = 0.057`; `kb = 0`: `empty = 6.918`, `clean_H8 = 6.062`, `spire_H18 = 0.059`).

**1. Standalone 500-Board Dig Suite (`dig_suite_l19_500.dig.bin`, 500 × 4 = 2,000 ep, scored on 1.5M Closed-MDP, `task-1648`):**

| Standalone Agent (`--nn-only`) | Search | RecoveryVal ± SE | Recovered (V ≥ 2.0) | TopOut | Timeout | Wall Speed (10T) |
|---|---|---:|---:|---:|---:|---:|
| **`d10` MLP** (`rt2_15m_v3_256_d10.nn.bin`, 404 KB) | 1-ply | **4.0484 ± 0.0828** | **67.00% ± 1.45%** | **27.10%** | 5.90% | **0.015 ms/mv** |
| **Phase 1B Spatial `r1`** (`conv_row_tx_rt_l19_r1.spn.bin`, 3.0 MB) | 1-ply (`k1 = 0`) | 4.0052 ± 0.0864 | 66.55% ± 1.52% | 28.20% | **5.25%** | 0.831 ms/mv |
| **`d10` MLP** (`rt2_15m_v3_256_d10.nn.bin`, 404 KB) | 2-ply (full) | 4.7820 ± 0.0763 | 79.20% ± 1.30% | **17.95%** | 2.85% | **2.516 ms/mv** |
| **Phase 1B Spatial `r1`** (`conv_row_tx_rt_l19_r1.spn.bin`, 3.0 MB) | 2-ply (`k1 = 6`) | **4.7933 ± 0.0769** | **79.35% ± 1.31%** | 18.65% | **2.00%** | 40.06 ms/mv |

**2. Paired 300-Game L19 Gameplay (`seed = 31,000,000`, 1.5M Closed-MDP `Opt 2 m = 0.05` TB, `task-1289`, `task-1660`, `task-1666`):**

| Agent on 1.5M Closed-MDP `Opt 2 m = 0.05` | Search | Mean Score ± SE | Median | Goal (100L) | TRT | TB Hit | `allOut` | Wall Speed | Paired vs. `d10` 2-ply |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`d10` MLP** (`m = 0.00`) | **3-ply `allOut` k = 6** | **439,923 ± 3,762** | 443,400 | **97.3% (292/300)** | **68.0%** | 88.56% | 5.97% | 9.40 ms/mv | *(+3,136 vs. Arm B 15M)* |
| **`d10` MLP** (`m = 0.00`) | **2-ply (full)** | **438,919 ± 3,434** | **444,600** | **96.7% (290/300)** | **67.8%** | **88.58%** | **5.97%** | **2.31 ms/mv** | control |
| **Phase 1B Spatial `r1`** (`mSp = 0.00`) | 2-ply (`k1 = 6`) | 431,339 ± 4,229 | 441,000 | 95.7% (287/300) | 67.0% | 87.29% | 7.19% | 6.17 ms/mv | **−7,580 ± 3,845 (z = −1.97)**, W/T/L 106/55/139 |
| **Phase 1B Spatial `r1`** (`mSp = 0.00`) | 1-ply (`k1 = 0`) | 410,133 ± 5,619 | 436,800 | 87.7% (263/300) | 65.8% | 85.52% | 9.23% | 2.23 ms/mv | **−28,786** |

**Root-Cause Diagnosis (Why Stationary Spatial `r1` Lost −7.6k to `d10` at Matched 2-Ply Depth):**
1. **`ply1-rt(d10)` teacher policy ceiling:** Unlike Phase 1A Endgame (where `conv_row_tx` trained on finite-horizon play-to-230 rollouts that already crushed the flat `SRNNF001` baseline by +6–9% top-1), stationary `r1` trained on `ply1-rt(d10)` stop-at-core rollouts — whose own 1-ply Dig Suite recovery is only 67.0% — capping `r1` at `d10`'s 1-ply/2-ply Dig Suite ceiling (`4.793` vs. `4.782`).
2. **High stationary survival rollout noise (`M = 64` → `±0.43 Teq` SE per move):** Deep stationary digs (`meanPcs = 25`, 67% re-entry vs. 33% binary top-out swing of `~7 Teq`) have ~4× higher label variance than 6-line Endgame rollouts, flooring `valMAE` at `0.433` and inflating `messyP95` to **`+1.35 Teq`** (4.6× wider than `d10`'s `+0.29 Teq`) while over-suppressing `clean_H12` to `0.09` (vs. `d10`'s `1.19`).
3. **`k1 = 6` 1-ply pruning vs. unpruned 2-ply `d10`:** Full 2-ply `d10` evaluates every reachable ply-1 cell (2.31 ms/mv), whereas `Spatial r1` pruned to top-6 via its noisier 1-ply score (`410k` standalone 1-ply), missing tactical 2-ply saves outside top-6.
4. **Bonus Finding on `1.5M Closed-MDP Opt 2 m = 0.05 + d10`:** Even at plain **2-ply (`2.31 ms/mv`, 2× faster than Arm B 15M and 4× faster than 3-ply `allOut`)**, `1.5M Opt 2 + d10` scored **438,919 ± 3,434** (96.7% goal, 67.8% TRT) — within 1k of 3-ply `allOut` (`439,923`) and +2.1k ahead of 15M Arm B (`436,787`) on a 10× smaller 103 MB TB.
5. **Verdict:** Do **not** deploy `conv_row_tx_rt_l19_r1` over `d10` (keep the clean stationary `SpatialNet20` runtime/harvester infrastructure on disk for future stronger-teacher or `(A, S)` experiments). Next highest-ROI candidates: (a) native **2-step Bellman `train_nn_20row` (`v3 256×64`)** distilled directly from `1.5M Closed-MDP` (matching `E = 6.94` with ~0.04 MAE and fast 2-ply/3-ply search), (b) **Phase 2B Endgame L200–229 FH Closed-MDP (`SRTBS001`, 1.28 GB)** to eliminate the L200–220 regression, or (c) **1,000-game paired confirmation** of `1.5M Closed-MDP Opt 2 + d10` vs. Arm B 15M.
