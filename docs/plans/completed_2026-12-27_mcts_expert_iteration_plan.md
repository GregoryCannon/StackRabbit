# MCTS → NN Expert Iteration (EI3) Plan

**Date:** 2026-12-27  
**Status:** Closed / archived (2026-12-29) — EI3 MCTS-distilled models tabled due to `backup=max` L18 crisis/dead optimism (`rc_xs2_ei2` frozen as legacy 1,116.2k MCTS + `S=220` stitch champion; `rc_m_ei3` frozen as legacy 1,101.9k `2ply_k5` + `S=220` champion). Follow-up online 2-ply investigation archived in [completed_2026-12-29_online_2ply_retrace_plan.md](completed_2026-12-29_online_2ply_retrace_plan.md); clean-slate Gen-2 work handed off to [2026-12-29_gen2_clean_slate_handoff.md](2026-12-29_gen2_clean_slate_handoff.md).  
**Goal:** Distill our **1,102,540** pure-NN **C++ Batched Expectimax Chance MCTS** teacher (`rc_xs2 --fp16-trunk`, 500 simulations, 100% survival through Level 25) back into pure-NN evaluators (`rc_xs2`, `rc_xs3`, and `rc_m`) using a 100% homogeneous all-MCTS harvest, then close the AlphaZero loop by running MCTS on top of the stronger EI3 student to push further past **1.10M+**.  
**Predecessor Plan:** [completed_2026-12-27_nn_shrink_and_deep_search_plan.md](completed_2026-12-27_nn_shrink_and_deep_search_plan.md)  
**Shared Glossary:** [shared_glossary.md](../shared_glossary.md)

### Project-Specific Glossary

- **EI3 (Expert Iteration 3):** Distilling the 500-simulation Chance MCTS teacher back into pure-NN value networks (`rc_xs2`, `rc_xs3`, `rc_m`).
- **HL-Gauss (Histogram Loss with Gaussian targets):** Distributional scalar value head predicting a 256-bin probability distribution over value bins and outputting its expected value.
- **MCTS (Monte Carlo Tree Search):** Best-first simulation-based tree search selectively expanding promising branches while backing up values and visit counts.
- **MPS (Metal Performance Shaders):** Apple Silicon GPU backend used by PyTorch on this M4 Pro workstation.
- **PUCT (Predictor Upper Confidence Bound for Trees):** Decision-node selection rule balancing normalized action value against a prior-weighted exploration bonus.
- **Teq (Level-18 Tetris equivalents):** Score normalized by one Level-18 Tetris (22,800 points; 1,000,000 points ≈ 43.86 Teq).

---

## 1. Motivation & Core Design Principles

1. **Why EI3 has real headroom (unlike 2-ply EI2):** 2-ply EI2 saturated because `u230_ei1` had already absorbed most of the 2-ply teacher's signal. Chance MCTS (500 simulations) on `rc_xs2` opens a new **+30,544 (+3.01σ)** gap above `rc_xs2` `2ply_k5` (**+18,306 [+3.70σ]** on Level 18 alone, **100/100** survival to 200 lines) by digging 4–7+ plies deep along contested lines.
2. **Strict label homogeneity (no 2-ply / 1-ply / MCTS scale mixing):** All **400 harvested games** (300 clean + 100 danger-burst) are labeled exclusively by the same **MCTS 500-simulation** teacher (`rc_xs2 --fp16-trunk`, `k_root` = 12, `backup` = max, `c_puct` = 1.0, `prior_temp` = 0.20). We never mix 1-ply rollout values from `anchor_u230_2500b_l18m56_l19m28_k16.npz` (whose 894 surviving burst boards sit at 23.59 Teq on the 1-ply `u230_ei1` scale) into MCTS targets.
3. **Search-root isolation & guaranteed 2-ply floor across supervised siblings:**
   - **Never inject forced exploratory/burst/random candidates into the MCTS search root before the 500 simulations:** `selectDecisionAction` in [chance_mcts.cpp](../../experimental/tabula_rasa_pilot/chance_mcts.cpp) normalizes action values by `(Q(a) - Q_min) / max(Q_max - Q_min, 0.05)`. Adding a bad random move (e.g., Q = 0 vs. contenders at 39.5–40.0) would collapse `Q_min`, compress all 12 real contenders into a tiny normalized band, and corrupt the teacher's PUCT search tree.
   - Instead, run the 500 MCTS simulations strictly over top-`k_root` (bit-identical to pure MCTS). After the simulations finish, select the kept supervised siblings (top-5 by MCTS Q, plus at most 1 appended burst or uniformly random candidate matching `--k-pad 6`), then run `cmcts_finish_supervised_floor` in a **single chunked batched pass** across all active games — including forced single-move (`cnt == 1`) high-stack positions — so every kept `(candidate, piece)` entry has `nPiece[q] >= 1`.
   - Re-sort kept siblings by post-floor MCTS Q, zero all 7 heads on terminal boards, export post-floor MCTS Q into `d_q2` (and play the post-floor argmax on clean games) so the 7-head targets (`b_v7`) and sibling-difference targets (`d_q2`) remain algebraically identical.
4. **Pure all-MCTS first, with a tiered OOD pass rule and pure-MCTS anchor fallback:**
   - Because the 100 all-MCTS danger-burst games use full-horizon **3-style organic bursts** (Clean Up-Stack, Clean Height-Push, Uniform-Random) with **Level 19+ line-triggered danger scheduling** (`l19_danger_frac` = 0.40, playing greedy through lines 0–129 so ~99% enter Level 19 alive before triggering bursts in lines 130–215) plus `--include-burst-cand` and `--extra-rand-prob 1.0`, we test **pure all-MCTS distillation (`--anchor-weight 0.0`)** first.
   - **Tiered OOD acceptance rule for keeping `--anchor-weight 0.0`:**
     1. **Canonical 4-line OOD gate (`L0`, `L60`, `L130`, `L190`):** **4/4 PASS** (strict — `distill_2ply.py` requires this to save `best_ema.pt`).
     2. **28-probe stress suite (with severity caps):** **≥ 26/28 cells ≤ 2.0 Teq**, **all non-`sp1` (realistic high-stack) cells ≤ 2.0 Teq**, and **worst error across all 28 cells ≤ 4.0 Teq** (calibrated from our Phase 2 `rc_xs2` EI2 champion, which scored 27/28 with only synthetic 1-column needle spire `L65:sp1_c4_H18` = 2.689 Teq and non-`sp1` worst = 0.734 Teq, then played 100/100 to 200 lines).
     3. **Live survival sanity:** 500-game 1-ply `surv130`, `surv220`, and `surv229` show no midgame fragility vs. EI2 baselines.
   - **Fallback if any of (1)–(3) fails (Option 3 — pure-MCTS anchor relabel):** Relabel the 2,500 burst boards from `anchor_u230_2500b_l18m56_l19m28_k16.npz` with **full 500-simulation per-piece MCTS** (`rc_xs2 --fp16-trunk`, ~15–20 minutes, keeping the 940 immediate `dead_cand` boards at exact 0.0), preserving 100% pure MCTS label homogeneity, then re-distill with `--anchor-weight 0.04` or `0.08`. *(If only dead-stack calibration fails, a zero-compute exact-dead subset of 1,804 zero-value boards — 864 `pure_dead_0pct` + 940 `dead_cand` — is also available at 0 seconds compute.)*
5. **Direct CLI steps with agent judgment (no monolithic runner):** Each stage runs as an individual CLI invocation; inspect diagnostics and health checks between steps before launching the next stage.
6. **Seed hygiene & crash-safe sharding:** Harvest clean games on **`seed` = 92,000,000** (3 separate 100-game shards or per-batch atomic saves) and danger games on **`seed` = 93,000,000** (1 × 100-game shard), then merge via `merge_harvest_files` so every completed 100-game batch is immediately safe on disk and strictly disjoint from validation/benchmark **`seed` = 91,000,000** and untouched final ship confirmation **`seed` = 700,000**.

---

## 2. Phase Plan & Checklists

### Phase 1 — MCTS 7-Head Harvest Wiring, Tests & Pilot Audit (~60–75 minutes)

Add native 7-head MCTS target export to `chance_mcts.cpp` and `harvest_unified_230l.py`, verify with unit tests and the mandatory 3-reviewer gate, and run a targeted calibration pilot plus a full-batch throughput slice before committing overnight compute.

- [x] Add `cmcts_finish_supervised_floor` + `cmcts_get_root_v7` to [chance_mcts.cpp](../../experimental/tabula_rasa_pilot/chance_mcts.cpp) (compiled `-Wall -Wextra -Werror`) and Python wrappers in [chance_mcts_search.py](../../experimental/tabula_rasa_pilot/chance_mcts_search.py):
  - Keep the 500 MCTS simulations strictly over top-`k_root` (`k_root` = 12) so forced burst/random moves never distort root `Q_min` normalization.
  - After the main `num_sims` iterations, select top-5 kept candidates plus at most 1 appended burst/random candidate, and expand **all** remaining `nPiece[q] == 0` slots across all active games (including forced `cnt == 1` moves) in a **single chunked batched expansion** (chunked by `max_parents_chunk`, keeping overhead to ~3–5%).
  - Re-sort kept candidates by post-floor MCTS Q, zero all 7 heads on terminal candidates, and export `(v7_all, q_mcts, visits)` cleanly into the exact `harvest_2ply_7head.py` / `harvest_unified_230l.py` `.npz` schema.
- [x] Wire `--search-mode mcts` (`--mcts-sims`, `--mcts-k-root`, `--mcts-c-puct`, `--mcts-prior-temp`, `--mcts-backup`, `--fp16-trunk`) and **3-style `OrganicBurstTracker`** (preserving `l19_danger_frac` = 0.40 line-triggered Level 19+ bursts and 4-band `regime_stats`) into [harvest_unified_230l.py](../../experimental/tabula_rasa_pilot/harvest_unified_230l.py) (with `SIGINT` save-and-exit and storing `k1` = 5 separately from `mcts_k_root` = 12 in `.meta.json` so `distill_2ply.py` accepts `--k-pad 6`).
- [x] Update `merge_harvest_files` in [harvest_2ply_7head.py](../../experimental/tabula_rasa_pilot/harvest_2ply_7head.py) to validate matching `search_mode`, `mcts_sims`, `mcts_k_root`, `mcts_c_puct`, `mcts_prior_temp`, `mcts_backup`, and `fp16_trunk` across merged shards so 2-ply and MCTS datasets can never be merged accidentally.
- [x] Add unit tests in [test_phase3_deep_search.py](../../experimental/tabula_rasa_pilot/test_phase3_deep_search.py), [test_unified_230l.py](../../experimental/tabula_rasa_pilot/test_unified_230l.py), and [test_distill_2ply.py](../../experimental/tabula_rasa_pilot/test_distill_2ply.py) verifying:
  - `cmcts_get_root_v7` exact 2-ply equivalence (< 1e-5 Teq) at `num_sims` = 7 × `k_root`
  - Bit-identical MCTS search tree with vs. without an appended forced burst/random candidate
  - Guaranteed `nPiece[q] >= 1` floor on all kept candidates (including forced burst moves and single-move `cnt == 1` positions) and exact algebraic match between `d_q2` and `imm + E_q[b_v7]`
  - `merge_harvest_files` rejection of mismatched `search_mode` / MCTS parameters
  - End-to-end MCTS harvest → `distill_2ply.py` 1-epoch smoke load
- [x] Complete mandatory 3-reviewer code gate (**Logic**, **Perf & Scale**, **Readability & CLI**) and resolve all HIGH/MEDIUM findings.
- [x] Run the **Phase 1 Pilot & Rule-5 Timing Suite** (~52.2 minutes total):
  1. **10-second MCTS OOD audit:** Score the 28-probe stress suite (especially `L65:sp1`) and a slice of `pure_dead_0pct` boards from `anchor_u230_2500b` with 500-simulation `rc_xs2` MCTS to confirm MCTS crushes `rc_xs2`'s leaf OOD error rather than amplifying it under `max` backup.
  2. **18-game calibration pilot** (12 clean + 6 danger, `sims` = 500) auditing:
     - **Depth-dependent `max`-backup shift:** Mean `V_mcts(b, q) - V_2ply(b, q)` stratified by root visit count (7 vs. 8–49 vs. 50–199 vs. 200+) on clean and danger moves (checks for depth-induced sibling scale clash inside `V2_diff`).
     - **High-stack value calibration:** `V_mcts` vs. realized `G_t` restricted to `H >= 12` and `H >= 14` danger boards (where `G_t` is small and optimism cannot hide behind the −8.56 Teq Level 0 offset inherited from the RL teacher).
     - **Floor expansion overhead:** Exact mean extra floor leaves per move (expected ~15–25).
  3. **30-second Rule-5 throughput slice at full `batch_games` = 100** (5 mid-game moves clean + danger) to measure true batched milliseconds per move and unique boards per second and lock the overnight Phase 2 ETA without small-batch distortion.

### Phase 2 — Overnight All-MCTS Harvest (~5.5 hours)

Harvest **400 all-MCTS games** (`rc_xs2 --fp16-trunk`, `sims` = 500, `k_root` = 12, `backup` = max, `c_puct` = 1.0, `prior_temp` = 0.20, `batch_games` = 100) as crash-safe 100-game shards and merge into `experimental/tabula_rasa_pilot/runs/harvest_u230_mcts_ei3_400g.npz`:

- [x] **300 clean games** (`seed` = 92,000,000, 3 × 100-game shards, `--extra-rand-prob 0.35`, **82.2–84.7 min/shard, 250.3 min total**): 945,525 clean boards / 176,646 decisions; **300g clean MCTS (`rc_xs2_ei2`) = 1,101,695 ± 5,637** (`surv130` = 100.0% [300/300], `reach200` = 97.3%, `surv220` = 95.0%, `surv229` = 91.0%, `surv230` = 82.3%, Tetris rate 69.75%).
- [x] **100 danger-burst games** (`seed` = 93,000,000, 1 × 100-game shard, 3-style organic bursts with `l19_danger_frac` = 0.40 + `--include-burst-cand` + `--extra-rand-prob 1.0`, **58.0 min**): 225,458 danger boards / 37,595 decisions, 465,084 ± 33,033, `surv130` = 63%, `surv230` = 12%, 12.6% H ≥ 14.
- [x] Merge shards via `merge_harvest_files` into `experimental/tabula_rasa_pilot/runs/harvest_u230_mcts_ei3_400g.npz` (136.0 MB, **1,170,983 boards / 214,241 decisions**, max algebraic error 1.91e-6, terminal `v7` max 0.0, 895 all-zero boards across all 4 line bands, `disagree_pct` = 11.58%). Logged all 4 shards (all Merits within ±6%) in [time_estimation.md](../time_estimation.md).

### Phase 3 — EI3 Distillation & Paired 1-Ply / 2-Ply Readout (~55–65 minutes, +15–20 minutes if Option 3 anchor triggered)

Distill from `harvest_u230_mcts_ei3_400g.npz` (`V2_diff`, `--k-pad 6`, `--diff-weight 2.0`, `--diff-delta 0.05`, warm-started with cosine learning rate `2e-4 → 1e-5` for `rc_xs2`/`rc_xs3` [10–12 epochs] and `6e-5 → 6e-6` or `1e-4 → 1e-5` for `rc_m` [8–10 epochs], plus a cold-start check if warm-start shows stagnation or OOD inertia):

- [x] **Distill `rc_xs2_ei3`** (273k parameters, warm-started from `u230_ei2_rc_xs2_cold_v2diff_anc/best_ema.pt`):
  - Pure all-MCTS (`u230_ei3_rc_xs2_mcts_pure`, `--anchor-weight 0.0`, 9.14 min): canonical 4/4 PASS, 26/28 stress ≤ 2.0, `non_sp1` worst 0.903, failed severity cap (`L65:sp1_c4_H18` = 12.848 at ep 12 / 8.114 at ep 5), 500g 1-ply 1,001,353 (ep 12) / 995,910 (ep 5).
  - Option 3 pure-MCTS anchor relabel (`experimental/tabula_rasa_pilot/relabel_anchor_mcts_option3.py`, two independent reviews — 0 HIGH findings, hardened, verified `0.00e+00` `cnt==1` 2-ply parity, 17.23 min for 17,139 exact-piece pairs + 940 exact-zero `dead_cand`): saved `anchor_u230_mcts500_2500b_exactq.npz` (`burst_v7_mean` = 11.209, `alive_mean` = 11.445; `src_near_zero` crushed to 0.105, `borderline` lifted +0.926).
  - Anchored `u230_ei3_rc_xs2_mcts_anc_w008` (`--anchor-batch 32 --anchor-weight 0.08`, 9.45 min): canonical 4/4 PASS (`spire_H18` 0.01–0.08), 27/28 stress ≤ 2.0, `non_sp1` halved to 0.384, `L65:sp1_c4_H18` halved from 12.848 → 5.504, 1-ply **1,004,885 ± 6,238**, but 150g `2ply_k5` dipped to 1,068,313 (−13,770 ± 8,484, z = −1.62 vs. pure ep 12; L18 −7,973 ± 4,561, TRT 67.08%).
- [x] **Distill `rc_xs3_ei3`** (307k parameters, 256 bins, warm-started from `u230_ei2_rc_xs3_cold_v2diff_anc/best_ema.pt`, `--anchor-weight 0.0`, 10.91 min): **28/28 stress probes ≤ 2.0** (`L65:sp1_c4_H18` = 1.700, `non_sp1` worst 0.253), canonical 4/4 PASS (`H16` = 0.000 on all 4 lines), ep 11 `*BEST*` 500g 1-ply 994,960 ± 7,049.
- [x] **Distill `rc_m_ei3`** (1.08M parameters, 256 bins, warm-started from `u230_ei2_rc_m_v2diff_anc_w008/best_ema.pt`, 10 ep, `lr` = 8e-5 → 8e-6, `--anchor-weight 0.0`, 20.46 min): `ep=6` `best_ema.pt` 1-ply **1,019,230 ± 6,981** (med 1,054.1k, `sp1`=6.649); **`ep=10` `latest.pt` passed tiered OOD (4/4 canon, 27/28 stress, `L65:sp1`=2.553, `non_sp1`=0.249)** with best validation (`val_v7`=0.1651, `close_sib`=0.0345, `dis`=30.21%) and 500g 1-ply **1,014,410 ± 6,987** (69.8% ≥ 1.0M, 69.6% `surv230`, 64.98% TRT).
- [x] **Paired Evaluation on `seed` = 91,000,000 + Batch 2 `seed` = 91,010,007 (300 fully-paired `2ply_k5` games on all 3 pure EI3 architectures; `--fp16-trunk`).**
- [x] **Decision Gate:** Confirmed **capacity matters** — `rc_m_ei3` (1.08M) set a **new all-time `2ply_k5` record (1,090,217 ± 5,808)** across 300 paired games while passing tiered OOD, whereas 273k–307k students stayed flat vs. EI2 overall.

### Phase 4 — Close the AlphaZero Loop & Untouched Ship Confirmation

- [x] Run **Phase 4a `EI3 + MCTS` (500 simulations, 100 paired games, `seed` = 91,000,000)** on both `rc_xs2_ei3` pure ep 12 (79.77 min) and `rc_xs3_ei3` pure ep 11 (101.85 min, 28/28 stress) vs. `rc_xs2_ei2 + MCTS` (1,102,540 ± 9,162).
- [ ] Run **`rc_m_ei3` pure ep 10 + MCTS (500 simulations)** (~4.2 hours per 100g on M4 Pro) if MCTS compute budget permits — it was the only EI3 student to clearly beat `u230_ei2` at `2ply_k5` with 300/300 (100.00%) `surv130`.
- [ ] Run final untouched held-out confirmation on **`seed` = 700,000** (300 paired games) once the final ship candidate (likely `rc_m_ei3` vs. `rc_xs2_ei2` / `rc_xs3_ei3` with MCTS and `2ply_k5`) is chosen.
- [x] Log all ≥ 5-minute runs in [time_estimation.md](../time_estimation.md) and summarize conclusions.

---

## 3. Summary Time Budget (M4 Pro MPS, Anchored on Phase 2 & Phase 4 Measured Rates)

| Phase | Step | Single-Point Estimate |
|---|---|---:|
| **Phase 1** | Code + unit tests + 3-reviewer gate + 18-game pilot + `B` = 100 timing slice | ~65 minutes |
| **Phase 2** | 400-game all-MCTS harvest (300 clean ~4.35 hours + 100 danger ~1.15 hours) | **~5.5 hours** |
| **Phase 3** | Distill `rc_xs2_ei3` (~10 min) + `rc_xs3_ei3` (~12 min) + `rc_m_ei3` (~18 min) + 1-ply & 150-game `2ply_k5` evaluations (~22 min) | **~62 minutes** *(+18 min if Option 3 MCTS anchor needed)* |
| **Phase 4a** | Close the loop: `rc_xs2_ei3 + MCTS` (500 simulations), 100 paired games (`seed` = 91,000,000) | ~83 minutes |
| **Phase 4b** | Final untouched confirmation on `seed` = 700,000 (300 paired games: `EI3 + MCTS` vs. `EI2 + MCTS` & `u230_ei2` `2ply_k5`) | ~4.15 hours per MCTS arm (+1.0 hour `2ply_k5`) |

*(Phase 1 interactively right now takes ~65 minutes; Phase 2 fits cleanly into a single ~5.5-hour overnight run with crash-safe 100-game shards.)*

---

## 4. Quantitative Results & Key Takeaways (2026-12-28)

### 4.1 Phase 3 — 300-Game Fully-Paired `2ply_k5` (`--fp16-trunk`, `seed` = 91,000,000 + 91,010,007)

| Model | Params | Full Mean ± SE | Median | % ≥ 1.1M | Level 18 | Tetris Rate | `surv130` | `surv230` | Paired Δ vs. `u230_ei2` (Full / L18) | Tiered OOD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `u230_ei2` (`rc_m`, EI2 baseline) | 1.08M | 1,082,366 ± 6,796 | 1,097,450 | 48.3% | 577,759 | ~67.8% | 99.33% (298/300) | **84.00%** | — | PASS |
| `rc_xs2_ei3` pure ep 12 | 273k | 1,078,067 ± 5,786 | 1,091,070 | 45.3% | 582,860 | 67.78% | **100.00% (300/300)** | 79.00% | −4,300 ± 8,210 / +5,101 ± 3,559 | FAIL (`sp1`=12.85) |
| `rc_xs3_ei3` pure ep 11 | 307k | 1,076,975 ± 7,035 | 1,090,570 | 46.3% | 577,426 | 68.09% | 99.33% (298/300) | 74.67% | −5,392 ± 8,589 / −333 ± 4,113 | **PASS (28/28, `sp1`=1.70)** |
| **`rc_m_ei3` pure ep 10** | **1.08M** | **1,090,217 ± 5,808** | **1,106,480** | **53.0%** | **583,980** | **68.65%** | **100.00% (300/300)** | 79.00% | **+7,851 ± 7,823 (+1.00σ) / +6,221 ± 3,399 (+1.83σ)** | **PASS (27/28, `sp1`=2.55, non-`sp1`=0.25)** |

*(Note: on batch 1 [150 games], `rc_xs2_ei3` `anc_w008` scored 1,068,313 vs. pure ep 12's 1,082,083 [paired −13,770 ± 8,484, z = −1.62; L18 −7,973 ± 4,561].)*

### 4.2 Phase 4a — 100-Game Paired MCTS 500-Sim (`--fp16-trunk`, `seed` = 91,000,000)

| Model | Tiered OOD | Full Mean ± SE | Median | % ≥ 1.1M | Tetris Rate | `surv130` (L18 deaths) | `reach229` / `surv230` | Paired Δ vs. EI2 MCTS |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `rc_xs2_ei2` + MCTS | 4/4, 27/28 (`sp1`=2.69) | **1,102,540 ± 9,162** | 1,110,490 | 53.0% | 69.25% | **100.0% (0)** | 91.0% / 80.0% | — *(0/400 L18 deaths incl. Phase 2 300g)* |
| `rc_xs2_ei3` pure + MCTS | 4/4, 26/28 (`sp1`=12.85) | 1,086,710 ± 15,438 | **1,127,660** | **66.0%** | **69.65%** | 98.0% (2) | 89.0% / 76.0% | −15,830 ± 16,076 (−0.98σ) |
| `rc_xs2_ei3` `anc_w008` + MCTS | 4/4, 27/28 (`sp1`=5.50) | 1,076,231 ± 15,175 | 1,116,510 | 55.0% | 68.86% | 98.0% (2) | — / 78.0% | −26,309 ± 15,507 (−1.70σ) |
| `rc_xs3_ei3` pure + MCTS | **4/4, 28/28 (`sp1`=1.70)** | 1,097,532 ± 11,523 | **1,116,880** | **60.0%** | **69.52%** | 99.0% (1) | **93.0% / 84.0%** | −5,008 ± 11,301 (−0.44σ) |

### 4.3 Core Insights & Recommended Next Steps

1. **Capacity matters when distilling 500-sim MCTS back into a pure NN:** Small students (`rc_xs2` 273k, `rc_xs3` 307k) traded off Level 19+ survival against Level 18 aggression and stayed flat overall at 300g `2ply_k5`. Scaling back up to **`rc_m` (1.08M)** with pure all-MCTS labels broke through to a **new all-time `2ply_k5` record of 1,090,217 ± 5,808** (+7.9k over `u230_ei2`, +12–13k over `rc_xs2`/`rc_xs3` EI3, 300/300 `surv130`, 68.65% TRT, 27/28 stress with non-`sp1` worst 0.249).
2. **Pure EI3 shifts MCTS into a sharper, higher-TRT policy with rare Level 18 topouts:** Across both `rc_xs2_ei3` and `rc_xs3_ei3`, MCTS median jumped **+6.4k to +17.2k**, `% ≥ 1.1M` jumped **+7% to +13%**, Tetris rate hit **69.52–69.65%** (new NN highs), and `rc_xs3_ei3` hit **84.0% `surv230`** — but rare early Level 18 topouts rose from **0/400 (0.00%)** (`rc_xs2_ei2 + MCTS`) to **3/200 (1.50%)** (`g=49` L=39, `g=9` L=114, `g=71` L=80), wiping out the unconditional mean gain. Anchoring `rc_xs2_ei3` (`anc_w008`) improved held-out `dead_cand` calibration (`+0.345 → +0.039`) but died bit-identically on `g=49` and `g=96`, pointing to the Phase 2 harvest rather than the anchor alone.
3. **Checkpoint-selection lesson:** `distill_2ply.py`'s `best_ema.pt` chooses strictly min `val_regret_mean` (noisy on 21.9k validation decisions). Checking `latest.pt` alongside `best_ema.pt` surfaced both the `rc_m_ei3` ep 10 checkpoint (slashed `L65:sp1` 6.649 → 2.553 and won `2ply_k5` at 1,090.2k) and `rc_xs2_ei3` ep 12 (+5.4k 1-ply over ep 5).
4. **High-value follow-ups:**
   - Test **`rc_m_ei3` pure ep 10 + MCTS (500 sims)** (strongest and safest EI3 student: 300/300 `surv130` at `2ply_k5`; ~4.2h per 100g on M4 Pro MPS) and/or harvest **with `rc_m_ei3`** on a deeper danger mix to eliminate the ~1.5% Level 18 topout tail under MCTS.
   - Test `L=64` virtual-loss scaling at 1,000–1,500 sims inside a 300 ms/mv live budget, and confirm the official `S=220` champion on untouched `seed` = 700,000.

### 4.4 Official `S=220` Stitched Champion & Killscreen Stitch Results

Adding the zero-training 10 Hz killscreen stitch (`d_10hz_l26_k5_v2diff_w3_e16/best_ema.pt` with `m29_seam` → stationary `d_10hz_l29_k5_v2diff/latest.pt` at `2ply_k5`) delivered a highly consistent **+13.7k to +13.9k** lift at `S=220` across all three tested agents (`seed` = 91,000,000):

| Base Agent | Games | Myopic Mean | `S=230` (Δ) | **`S=220` Full Mean ± SE (Δ, z)** | `S=210` | `S=200` |
|---|---:|---:|---:|---:|---:|---:|
| `rc_xs2_ei2` (`2ply_k5`) | 150 | 1,077,771 | +984 ± 134 | **1,091,476 (+13,705 ± 2,775, z=+4.94)** | 1,091,336 (+13,565) | 1,092,912 (+15,142) |
| `rc_m_ei3` (`2ply_k5`) | 150 | 1,087,997 | +1,280 ± 148 | **1,101,864 ± 9,052 (+13,866 ± 2,731, z=+5.08)** | 1,097,117 (+9,120) | 1,099,544 (+11,546) |
| **`rc_xs2_ei2` (MCTS 500 sims)** | **100** | **1,102,540** | +1,458 ± 391 | **1,116,245 ± 9,378 (+13,705 ± 4,020, z=+3.41)** | 1,113,320 (+10,780) | **1,118,433 ± 8,926 (+15,892 ± 5,351, z=+2.97)** |

- **Official 10 Hz NNB champion promoted (2026-12-28):** `rc_xs2_ei2` MCTS 500 sims (lines 0–219) → `d_10hz_l26_k5_v2diff_w3_e16/best_ema.pt` (`2ply_k5` + `m29_seam`, lines 220–229) → `d_10hz_l29_k5_v2diff/latest.pt` (stationary `2ply_k5`, lines 230+). `S=220` was chosen over `S=200` because the +2.2k gap sits well inside noise (SE ~4–5k) and `u230` MCTS is stronger overall.
- **Exact parity verification:** Phase A of the 100-game MCTS stitch run reproduced `1,102,540 ± 9,162` (med 1,110,490, 100/100 alive at line 200, `surv230` 80.0%, TRT 69.25%) to the exact single point. `S=220` raised `surv230` to 84.0% (`L29u` 12,684, L29 TRT 30.2%, med 1,125,960).

### 4.5 Single-Game (`B=1`) Virtual-Loss Batching (`L=64`) & `g=20` Death Autopsy

Implemented intra-tree virtual-loss batching (`cmcts_select_and_expand_vloss_batch` in `chance_mcts.cpp`, restricted to `batch_games=1` live play):
- **Latency (M4 Pro MPS, `--fp16-trunk`, 500 sims):** `rc_xs2_ei2` sped up **16.2×** (`1,487.7 → 91.8 ms/mv`); `rc_m_ei3` sped up **7.6×** (`1,904.3 → 251.1 ms/mv`).
- **30-game paired strength check (`rc_xs2_ei2`, `L=64` vs. `L=1`, `seed` = 91,000,000):** `L=64` scored **1,082,661 ± 24,067** (med 1,101,450, `surv230` 86.7% vs. `L=1`'s 76.7%, `surv130` 96.7% [1 L18 death at `g=20`], 94.76 ms/mv, Δ = −17,297 ± 27,211, z = −0.64).
- **`g=20` death autopsy (`lines=119`, `score=455,620`, `pieces=330`):** Replaying `L=1` on every move of `g=20` showed **327 / 330 exact move agreement (99.1%)**. Only 3 near-exact ties disagreed (max regret +0.0019 at `mv=142`; `mv=89` O-piece regret +0.001; `mv=268` T-piece regret +0.000), and all final 61 moves into topout were 100% identical. A counterfactual branch taking `L=1`'s +0.001 tiebreak at `mv=89` survived past 132 lines (333 / 335 = 99.4% agreement, max regret +0.017) — confirming the death was tiebreak/trajectory variance, not an `L=64` blunder.
