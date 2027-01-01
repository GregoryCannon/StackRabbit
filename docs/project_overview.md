# StackRabbit 20-Row Project Overview (Current Champions)

This living document tracks the **official current champion models**, **exact component combinations**, **training lineage**, **measured benchmark performance**, and **remaining priorities** across **DAS+QT 18-frame Real-Time (RT)**, **DAS+QT No-Next-Box (NNB)**, **10 Hz No-Next-Box (NNB)**, **10 Hz 18-frame Real-Time Next-Box (NB)**, and **30 Hz 0-frame Next-Box (NB)**.

Common terminology and abbreviations are defined in [shared_glossary.md](shared_glossary.md). The retired tablebase-era overview (pre-NN-only RL / pre-L29 stitch) is archived at [obsolete/project_overview_tablebase_era.md](obsolete/project_overview_tablebase_era.md).

**Active & Key Source Documents:**
- [nn_hard_rules.md](nn_hard_rules.md) — Mandatory pure neural-network experiment invariants (1-variable diff budget, frozen partner, Gate Before Stack, 3-zone sequential Tier 2 rule, and **Science Reviewer** gate)
- [completed_2026-12-30_dasqt_north_stars_1_2_3_plan.md](plans/completed_2026-12-30_dasqt_north_stars_1_2_3_plan.md) — Completed DAS+QT `u230` plan covering North Stars 1 (`A3b`), 2 (`DeltaDasNet` + `mix24k` tuning), and 3 (Goal 1 DAS-free `V_full` + Goal 2 online `full_2ply` pilot)
- [2026-12-30_dasqt_rt18_handoff_plan.md](plans/2026-12-30_dasqt_rt18_handoff_plan.md) — DAS+QT 18-frame Real-Time (`das_qt_rt18`) zero-shot baseline, Phase 1–5 log, and postmortem (paused; zero-shot NNB `V_full` + `DeltaDasNet` remains the baseline to beat)
- [2026-12-29_gen2_clean_slate_handoff.md](plans/2026-12-29_gen2_clean_slate_handoff.md) — Gen-2 clean-slate 10 Hz NNB training handoff (fresh thread starting point)
- [completed_2026-12-29_online_2ply_retrace_plan.md](plans/completed_2026-12-29_online_2ply_retrace_plan.md) — Online `2ply_k5` Retrace(λ) + `V2_diff` + anchor RL pilot (closed with full root-cause diagnosis)
- [completed_2026-12-27_mcts_expert_iteration_plan.md](plans/completed_2026-12-27_mcts_expert_iteration_plan.md) — MCTS → NN expert iteration (EI3), killscreen stitch, and single-game virtual-loss batching (`L=64`, archived)
- [2026-12-24_nn_only_l18_plan.md](plans/2026-12-24_nn_only_l18_plan.md) — Unified 0 → 230 NN-only RL (EI1 & EI2) for 10 Hz NNB
- [2026-12-23_nn_only_rl_plan.md](plans/2026-12-23_nn_only_rl_plan.md) — Zero-tablebase dual row+column Transformer RL foundation (`rc_m`, `V2_diff`)
- [2026-12-22_10hz_18f_rt_improvement_plan.md](plans/2026-12-22_10hz_18f_rt_improvement_plan.md) — 18-frame Real-Time NB improvement plan (Phase 0 & 1A complete; Phase 2 Closed-MDP next)
- [completed_2026-12-15_macro_reentry_mdp_plan.md](plans/completed_2026-12-15_macro_reentry_mdp_plan.md) — 30 Hz 0-frame Closed-MDP stationary + exact finite-horizon tablebases
- [time_estimation.md](time_estimation.md) — Same-host throughput reference and ETA accountability scoreboard

---

## 0. Active North Stars (DAS+QT NNB)

| # | North Star | Status | Verified Result / Next Step |
|---|---|---|---|
| **1** | **Unified 0 → 230 DAS+QT NNB Champion** *(paired with L29+)* | **Complete** | `A3b` (`2026-12-30_dqt_u230_p1_k5_v2diff_crn_dead/latest.pt`) scored **1,158,764 ± 5,492** (`2ply_k5`, 500 games, seeds 91M–91.04M; raw 1,119,826, L29 38,939 / 43,074, `surv130` 99.4%, `surv230` 90.4%, TRT 71.1%), matching the 3-expert stitched chain (1,156,409 ± 5,200; Δ = +2,355 ± 7,563, z = +0.31 unpaired). |
| **2** | **Trustworthy Low-DAS Values** | **Complete** | Promoted regime-agnostic factorized step-function wrapper (`delta_das.py`, `train_delta_das.py`, commit `6cc6ee0`): `V_full(d=15) − DeltaDasNet(floor(d))` over discrete buckets 5 / 10 / 15 with zero linear interpolation and 0.0% inversions guaranteed. `FactorizedA3b` scored **1,158,581 ± 11,339** (`2ply_k5`, 100 games, seed 91M; Δ = +2,464 vs. raw `A3b` 1,156,117 ± 11,148; `surv130` 100.0%, `surv230` 87.0%, TRT 70.7%, querying `DeltaDasNet` on 4.55% of `u230` boards). |
| **3** | **Proof-of-Concept Online 2-Ply Learning** | **Complete** *(Tentatively Validated)* | Four opt-in fixes landed (`277ff27`; `--actor-fp16-trunk` **1.97×** faster search) plus DAS-free `global_dim = 6` `V_full` decoupling (`795fd63`, `6c65ee7`). Goal 1 `V_full` cold distill beat `A3b` (+6.5k 1-ply, +2.6k `2ply_k5`, 0% DAS inversions). Goal 2 online `full_2ply` (`1,500` steps, 68.7m, 665g, 2,302 MB MPS) ran stably with zero horizon hump and nudged upward on fresh seed 91,020,014: **1,094,409 ± 6,226** 1-ply (+4.6k vs. G1, +11.2k vs. `A3b`, `surv130` 99.8%, TRT 67.71%) and **1,155,820 ± 10,111** `2ply_k5` (+2.1k vs. G1, +4.6k vs. `A3b`, med 1,166,400) — all inside ~1.3σ, so Route 4A remains primary. See [completed_2026-12-30_dasqt_north_stars_1_2_3_plan.md](plans/completed_2026-12-30_dasqt_north_stars_1_2_3_plan.md). Next: **18f RT** ([2026-12-30_dasqt_rt18_handoff_plan.md](plans/2026-12-30_dasqt_rt18_handoff_plan.md)). |

---

## 1. Quick-Scan Champion Summary

*Last updated: 2027-01-01*

| Regime | Official Champion Combination | Search Config | Headline Score | Survival & TRT | Status / Next Step |
|---|---|---|---:|---|---|
| **DAS+QT 18f RT Full Game** *(18 → 29+, **Official Baseline to Beat**)* | **L0–229:** `2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/c9/latest.pt` (zero-shot NNB DAS-free `V_full`, `rc_s` 623k) + `2026-12-30_delta_das_promoted/delta_das_a3b_xs2_mse12k_ep25.pt` (NNB `DeltaDasNet`, `xs2` 141k)<br>**L230+:** `l29_dasqt_rc_s_seam_xgrav/free/latest.pt` | Unpruned `k1 = 0`, `ply2_mode = "nnb"` (`2ply_all_nnb`, `--fp16-trunk`, ~50 ms/move Air M5) | **1,257,480 ± 6,120**<br>*(med 1,262,990; raw 0 → 230 **1,224,882**; 150g, seeds 91,030,014 + 91,030,114)* | `surv230` **96.0%** (144/150)<br>TRT **78.76%**<br>`lowD` **17.19%** | Clean zero-shot NNB + `DeltaDasNet` baseline to beat (+76k over legacy 10 Hz 18f RT tablebase). Phase 4 `EI1 + dd_v2` was inconclusive (+3.0k ± 7.4k, z = +0.41, confounded 2-model swap) and Phase 5 regressed (−20k to −33k). Next: clean single-variable iterations per [nn_hard_rules.md](nn_hard_rules.md). |
| **DAS+QT NNB Full Game** *(18 → 29+, **Unified `u230` Champion**)* | **L0–229:** `2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/c9/latest.pt` (DAS-free `V_full` + `DeltaDasNet` `mix24k`) — or `A3b` (`2026-12-30_dqt_u230_p1_k5_v2diff_crn_dead/latest.pt`)<br>**L230+:** `d_dqt_l29_s07_k5_v2diff/latest.pt` | `2ply_k5` end to end | `A3b` 500g: **1,158,764 ± 5,492**<br>`V_full` Goal 2 (100g, 91.02M): **1,155,820 ± 10,111** *(+4.6k paired vs. `A3b` 1,151.2k)* | `surv130` **99.4–100%**<br>`surv230` **90.4–94.0%**<br>TRT **70.7–71.1%** | North Stars 1–3 complete. Next: 18f RT (`das_qt_rt18`) handoff. |
| **10 Hz NNB Full Game** *(18 → 29+, **Overall Champion**)* | **L0–219:** `u230_ei2_rc_xs2_cold_v2diff_anc/best_ema.pt` (273k)<br>**L220–229:** `d_10hz_l26_k5_v2diff_w3_e16/best_ema.pt` + `m29_seam`<br>**L230+:** `d_10hz_l29_k5_v2diff/latest.pt` | **L0–219:** C++ batched expectimax MCTS (500 sims, `k_root=12`, `backup=max`, `--fp16-trunk`)<br>**L220+:** `2ply_k5` | **1,116,245 ± 9,378**<br>*(med 1,125,960; 100g paired, seed 91M)* | `surv130` **100.0%** (0/400 L18 deaths incl. Phase 2)<br>`surv230` **84.0%** (+4.0 pp vs. myopic)<br>L29 TRT **30.2%** | Official `S=220` stitch champion (+13,705 ± 4,020, z = +3.41 vs. myopic 1,102,540). Next: untouched `seed = 700,000` confirmation; live `L=64` scaling (1,000–1,500 sims inside 300 ms/mv). |
| **10 Hz NNB Full Game** *(18 → 29+, **Best `2ply_k5` Champion**)* | **L0–219:** `u230_ei3_rc_m_mcts_pure/latest.pt` (1.08M)<br>**L220–229:** `d_10hz_l26_k5_v2diff_w3_e16/best_ema.pt` + `m29_seam`<br>**L230+:** `d_10hz_l29_k5_v2diff/latest.pt` | `2ply_k5` end to end (`--fp16-trunk` on `u230`) | **1,101,864 ± 9,052**<br>*(150g paired, seed 91M; +13,866 ± 2,731, z = +5.08 vs. myopic 1,087,997; myopic 300g **1,090,217 ± 5,808**)* | `surv130` **100.0%** (300/300 myopic)<br>`surv230` **87.3%**<br>L29 TRT **34.0%** | Fastest high-scoring pure `2ply_k5` stack (~25 ms/mv `B=1` MPS). Next: grounded OOD calibration on `rc_m_ei3` (realized rollouts + L18 danger bursts, final checkpoint only). |
| **10 Hz NNB Full Game** *(18 → 230, **Unstitched `u230` Baseline**)* | `u230_ei2_rc_xs2_cold_v2diff_anc/best_ema.pt` (273k) | MCTS 500 sims (`k_root=12`, `backup=max`, `--fp16-trunk`) | **1,102,540 ± 9,162** (100g, seed 91M)<br>**~1,101,906 ± 4,802** (400g pooled w/ Phase 2 harvest) | `surv130` **100.0%** (400/400)<br>`surv230` **80.0%** (100g)<br>TRT **69.25%** | Zero-TB champion before killscreen stitch. `L=64` virtual-loss batching runs at **94.8 ms/mv** (`B=1` M4 Pro MPS, 15.7× speedup vs. `L=1` 1,488 ms/mv). |
| **10 Hz 18f RT NB** *(Full Game 18 → 29, 230L cap)* | **L0–123:** `dec3_18stat_nb_g975_15m` + `d10`<br>**L130–209:** Arm B `rt2_15m_v3` + `rt2_15m_v3_256_d10`<br>**L210–229:** `dec5_final` + `conv_row_tx_rt_eg_r1` (`spatialK1=6, m=0.0556`) | OUT → TB2 + 3-ply `allOut` k=6 (2-ply spatial k1=6 on triggered endgame turns) | **1,181,323 ± 5,026**<br>*(500g, seed 30M; med 1,197.0k; +109.5k vs. prod 200 ms)* | `surv230` **91.4%**<br>TRT **76.4%**<br>4.04 ms/mv (10T wall) | Paused at Stop & Reassess checkpoint. Next: Phase 2 18f RT Policy-Closed MDP (replace warped L19 & Endgame TBs). |
| **30 Hz 0f RT NB** *(Level 19, 0 → 230)* | 500k Stitched Closed-MDP (`clean_500k_v2_opt2_m14_m05.tb.bin` L < 210 + `clean_500k_v2_fh_opt2_m14_m00.fh.bin` L ≥ 210) + `pl975_tb2_g2_mixed_nonfits_9m.nn.bin` | 3-ply `allOut` | **1,424.3k**<br>*(500g held-out seed 700,000; med 1,431.2k; max 1,543.0k)* | Goal **98.8%**<br>TRT **90.7%**<br>2.37 ms/mv | Milestone complete (passed untouched `seed = 700,000` ship gate). |

> **Why `S=220` is the official NNB stitch seam:** Across three independent agents, `S=220` gave a nearly identical, high-significance lift (+13,705 on `rc_xs2_ei2` `2ply_k5`, +13,866 on `rc_m_ei3` `2ply_k5`, +13,705 on `rc_xs2_ei2` MCTS 500). Although `S=200` scored +2.2k higher on the 100-game MCTS run (1,118,433 ± 8,926 vs. 1,116,245 ± 9,378), the difference is well inside noise (SE ~4–5k), and keeping the stronger unified `u230` MCTS agent in control through line 219 is preferred until larger samples prove otherwise.

---

## 2. Official 10 Hz NNB Champion — Component Breakdown

*All checkpoints live under `experimental/tabula_rasa_pilot/runs/` (gitignored; `d_10hz_l26_*` and `d_10hz_l29_*` are stored locally from uploaded archives).*

| Line Range | Role | Checkpoint Path | Arch / Params | Search & Runtime Notes |
|---|---|---|---|---|
| **0 → 219** | Main Unified Evaluator (MCTS Champion) | `experimental/tabula_rasa_pilot/runs/u230_ei2_rc_xs2_cold_v2diff_anc/best_ema.pt` | `rc_xs2` (`d=64, L=2`, 273k params, 256 bins, `V2_diff`) | C++ batched expectimax MCTS: `sims=500`, `k_root=12`, `c_puct=1.0`, `prior_temp=0.20`, `backup_mode="max"`, `dedup=True`, `--fp16-trunk`. Single-game live mode: `virtual_batch_size=64` (94.8 ms/mv on M4 Pro MPS, 15.7× speedup). |
| **0 → 219** | Alt. Main Evaluator (`2ply_k5` Champion) | `experimental/tabula_rasa_pilot/runs/u230_ei3_rc_m_mcts_pure/latest.pt` | `rc_m` (1.08M params, 256 bins, `V2_diff` from 400g all-MCTS EI3 harvest) | `2ply_k5` (`depth=2, k1=5, dedup=True`, `--fp16-trunk`, ~25.0 ms/mv `B=1` MPS). Strongest pure myopic `2ply_k5` model (1,090,217 ± 5,808 over 300g). |
| **220 → 229** | Transition Specialist (Left-well → Killscreen setup) | `experimental/tabula_rasa_pilot/runs/d_10hz_l26_k5_v2diff_w3_e16/best_ema.pt` | `V2_diff`, `base_lines=200`, `max_lines=30` | `2ply_k5` with frozen `m29_seam` (`SeamPayoutEvaluator` backed by the L29 oracle checkpoint below). |
| **230 → topout** | Level 29 Killscreen Oracle | `experimental/tabula_rasa_pilot/runs/d_10hz_l29_k5_v2diff/latest.pt` | Stationary 10 Hz L29, `V2_diff` | `2ply_k5` (`stationary=True`, `fixed_level=True`, `start_level=29`). |

### Measured Seam Comparison (100g Paired, `rc_xs2_ei2` MCTS 500 sims, `seed = 91,000,000`)

| Arm | Captured | Full Mean ± SE | Median | Paired Δ vs. Myopic (z) | `surv230` | `L29u` | `TRT29` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Myopic `u230` MCTS | — | 1,102,540 ± 9,162 | 1,110,490 | — | 80.0% | — | — |
| `S=230` (L29 oracle only) | 80/100 | 1,103,998 ± 9,192 | 1,112,590 | +1,458 ± 391 (+3.73) | 80.0% | 1,458 | 4.3% |
| **`S=220` (Official Champion)** | **96/100** | **1,116,245 ± 9,378** | **1,125,960** | **+13,705 ± 4,020 (+3.41)** | **84.0%** | **12,684** | **30.2%** |
| `S=210` | 97/100 | 1,113,320 ± 9,315 | 1,118,050 | +10,780 ± 4,686 (+2.30) | 86.0% | 12,786 | 31.6% |
| `S=200` | 100/100 | 1,118,433 ± 8,926 | 1,118,230 | +15,892 ± 5,351 (+2.97) | 89.0% | 14,928 | 38.8% |

### Single-Game Live Latency (M4 Pro MPS, `--fp16-trunk`, `batch_games=1`)

| Model | `2ply_k5` | MCTS 500 sims (`L=1`) | MCTS 500 sims (`L=64`) | Speedup (`L=64` vs `L=1`) |
|---|---:|---:|---:|---:|
| `rc_xs2_ei2` (273k) | 11.6 ms/mv | 1,487.7 ms/mv | **91.8 ms/mv** | **16.2×** |
| `rc_m_ei3` (1.08M) | 25.0 ms/mv | 1,904.3 ms/mv | **251.1 ms/mv** | **7.6×** |

---

## 3. Historical Context & Other Regimes

- **Retired tablebase-era NNB champions** (`tb_spatial_g980_v3_m250`, `bp15m_pl955_v3r2`): fully documented in [obsolete/project_overview_tablebase_era.md](obsolete/project_overview_tablebase_era.md). Our pure NN-only MCTS + `S=220` stitch champion (**1,116.2k**) now clears the tablebase-era Adjusted proxy (~1,010k) by over **+100k** on actual full 18 → 29+ games.
- **10 Hz 18-frame RT Next-Box & 30 Hz 0-frame Next-Box:** component details, Universal Strategy compliance matrices, and remaining Phase 2 Closed-MDP plans remain preserved in [obsolete/project_overview_tablebase_era.md](obsolete/project_overview_tablebase_era.md) and their respective active plan docs.

---

## 4. Prioritized Next Steps

1. **DAS+QT 18f RT (`das_qt_rt18`):** Beat the clean zero-shot NNB `V_full` + NNB `DeltaDasNet` baseline (**1,257,480 ± 6,120**, 150g `k1 = 0` `2ply_all_nnb`) via strict single-variable experiments governed by [nn_hard_rules.md](nn_hard_rules.md) and the **Science Reviewer** gate.
2. **Confirm `rc_xs2_ei2` MCTS + `S=220` on untouched `seed = 700,000`** once live search settings are locked.
3. **Test `L=64` virtual-loss sim scaling** (`rc_xs2_ei2` at 1,000–1,500 sims inside a 300 ms/mv live budget).
4. **Finish `rc_m_ei3` `2ply_k5 + S=220` batch 2** (`150g`, `seed = 91,010,007`, ~24 min) to bring the `2ply_k5` stitch sample to 300g, and optionally evaluate `rc_m_ei3` + MCTS 500 sims (~4.2 h/100g).
5. **10 Hz 18f RT NB Phase 2:** 500k 2-bucket 18f RT Policy-Closed MDP (replacing warped L19 & Endgame TBs).
