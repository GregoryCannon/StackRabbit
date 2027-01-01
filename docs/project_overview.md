# StackRabbit 20-Row Project Overview (Current Champions)

This living document tracks the **official current champion models**, **exact component combinations**, **training lineage**, **measured benchmark performance**, and **remaining priorities** across **10 Hz NNB (any% & 2-ply)**, **DAS+QT NNB (2-ply)**, **DAS+QT 18f RT (2-ply)**, and **30 Hz 0f RT NB**.

Common terminology and abbreviations are defined in [shared_glossary.md](shared_glossary.md). The retired tablebase-era overview (pre-NN-only RL / pre-L29 stitch) is archived at [obsolete/project_overview_tablebase_era.md](obsolete/project_overview_tablebase_era.md).

**Active & Key Source Documents:**
- [nn_hard_rules.md](nn_hard_rules.md) — Mandatory pure neural-network experiment invariants (1-variable diff budget, frozen partner, Gate Before Stack, 3-zone sequential Tier 2 rule, and **Science Reviewer** gate)
- [completed_2026-12-30_dasqt_north_stars_1_2_3_plan.md](plans/completed_2026-12-30_dasqt_north_stars_1_2_3_plan.md) — Completed DAS+QT `u230` plan covering North Stars 1 (`A3b`), 2 (`DeltaDasNet` + `mix24k` tuning), and 3 (Goal 1 DAS-free `V_full` + Goal 2 online `full_2ply` pilot)
- [2027-01-01_dasqt_clean_slate_scratch_plan.md](plans/2027-01-01_dasqt_clean_slate_scratch_plan.md) — **Active Handoff:** Clean-slate from-scratch DAS+QT minimal staged training plan (`L29 → L19–28 → L18 / u230`, 1-by-1 escalation under `nn_hard_rules.md`)
- [2027-01-01_dasqt_rt18_scientific_iteration_plan.md](plans/2027-01-01_dasqt_rt18_scientific_iteration_plan.md) — DAS+QT 18f RT scientific iteration record (Tier 1B CRN validation, `N = 300` Champion `S_dev` certification, `Exp-DD1` `N = 900` CRN, `dd_v1` promotion, and `FL-A`/`FL-B` fast-lab)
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

## 1. Quick-Scan Champion Summary

*Last updated: 2027-01-01*

| Regime | Official Champion Combination | Search Config | Headline Score | Survival & TRT | Status / Next Step |
|---|---|---|---:|---|---|
| **10 Hz NNB Full Game** *(**Any% Champion**)* | **L0–219:** `u230_ei2_rc_xs2_cold_v2diff_anc/best_ema.pt` (273k)<br>**L220–229:** `d_10hz_l26_k5_v2diff_w3_e16/best_ema.pt` + `m29_seam`<br>**L230+:** `d_10hz_l29_k5_v2diff/latest.pt` | **L0–219:** C++ batched expectimax MCTS (500 sims, `k_root=12`, `backup=max`, `--fp16-trunk`)<br>**L220+:** `2ply_k5` | **1,116,245 ± 9,378**<br>*(med 1,125,960; 100g paired, seed 91M)* | `surv130` **100.0%**<br>`surv230` **84.0%**<br>L29 TRT **30.2%** | Official `S=220` stitch champion (+13,705 ± 4,020, z = +3.41 vs. myopic 1,102,540). Next: untouched `seed = 700,000` confirmation; live `L=64` scaling. |
| **10 Hz NNB Full Game** *(**2-Ply Champion**)* | **L0–219:** `u230_ei3_rc_m_mcts_pure/latest.pt` (1.08M)<br>**L220–229:** `d_10hz_l26_k5_v2diff_w3_e16/best_ema.pt` + `m29_seam`<br>**L230+:** `d_10hz_l29_k5_v2diff/latest.pt` | `2ply_k5` end to end (`--fp16-trunk` on `u230`) | **1,101,864 ± 9,052**<br>*(150g paired, seed 91M; +13,866 ± 2,731, z = +5.08 vs. myopic)* | `surv130` **100.0%**<br>`surv230` **87.3%**<br>L29 TRT **34.0%** | Fastest high-scoring pure `2ply_k5` stack (~25 ms/mv `B=1` MPS). Next: grounded OOD calibration (final checkpoint only). |
| **DAS+QT NNB Full Game** *(**2-Ply Champion**)* | **L0–229:** `2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/c9/latest.pt` (DAS-free `V_full` + `DeltaDasNet` `mix24k`) — or `A3b` (`2026-12-30_dqt_u230_p1_k5_v2diff_crn_dead/latest.pt`)<br>**L230+:** `d_dqt_l29_s07_k5_v2diff/latest.pt` | `2ply_k5` end to end | `A3b` 500g: **1,158,764 ± 5,492**<br>`V_full` Goal 2 (100g, 91.02M): **1,155,820 ± 10,111** *(+4.6k paired vs. `A3b` 1,151.2k)* | `surv130` **99.4–100%**<br>`surv230` **90.4–94.0%**<br>TRT **70.7–71.1%** | Complete unified `u230` NNB foundation. |
| **DAS+QT 18f RT Full Game** *(**2-Ply Champion**)* | **L0–229:** `2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/c9/latest.pt` (zero-shot NNB DAS-free `V_full`, `rc_s` 623k) + `2026-12-31_rt18_phase3/delta_das_18f_v1_xs2_huber1_mix24k_ep25.pt` (`NS3_vfull`-native `18f` `DeltaDasNet` `dd_v1`, `xs2` 141k)<br>**L230+ (seam proxy):** `l29_dasqt_rc_s_seam_xgrav/free/latest.pt` | Unpruned `k1 = 0`, `ply2_mode = "nnb"` (`2ply_all_nnb`, `--fp16-trunk`, ~52–57 ms/move Air M5) | `NNB_dd` ref (450g): **1,257,845 ± 3,858**<br>`dd_v1` CRN (`N=300`): **+409 ± 504** *(z=+0.81, W/L 21/14, 0 top-outs)* | Ref `surv230` **95.6%**<br>TRT **78.90%**<br>`lowD` **17.34%** *(dd_v1 −0.11 pp)* | User-approved theoretical upgrade from `NNB_dd` to `NS3_vfull`-native `18f` `dd_v1` after clean `N = 300` `k1 = 0` CRN sanity check (see Section 3). Next: live Level 29 playout validation + clean 1-variable `V_full` iterations per [nn_hard_rules.md](nn_hard_rules.md). |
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

## 3. DAS+QT 18f RT Champion & Zero-Shot Baseline — All Known Benchmark Scores

*Official Champion stack (`nn_live_server_config.json`): `V_full = 2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/c9/latest.pt` (`rc_s`, 623k, `--das-encoding none`, `ema_state_dict`), `DeltaDasNet = 2026-12-31_rt18_phase3/delta_das_18f_v1_xs2_huber1_mix24k_ep25.pt` (`NS3_vfull`-native `18f` `dd_v1`, `xs2`, 141k), Level 29 seam `l29_dasqt_rc_s_seam_xgrav/free/latest.pt` (`seam_max_teq = 15.789`), `--fp16-trunk`. The 450-game full-game reference rows below were measured with the prior NNB `DeltaDasNet` (`delta_das_a3b_xs2_mse_mix24k_ep25.pt`); `dd_v1` passed a paired `N = 300, H = 60` exact `k1 = 0` CRN sanity check against `NNB_dd` (`Δ_sym = +409 ± 504`, `z = +0.81`, `W/L/T = 21/14/265`, `0/300` top-outs, positive in all 3 line terciles, `lowD −0.11 pp`) and was promoted by explicit user approval on `NS3_vfull`-native `18f` provenance grounds. All 0 → 230+ full-game scores below use the deterministic Level 29 `SeamPayoutEvaluator` proxy at line 230 (true end-to-end Level 29 playout validation is still pending).*

| Search Config | Seed Stream *(Games)* | Full Proxy Mean ± SE *(Median)* | Raw 0 → 230 Mean ± SE | `surv130 / 220 / 229 / 230` | TRT | `lowD` | Notes |
|---|---|---:|---:|---|---:|---:|---|
| **`2ply_all_nnb` (`k1 = 0`) — Pooled** | **`S_dev` 92.2M (300g) + P4D 91.03M (150g) *(450g)*** | **1,257,845 ± 3,858** *(1,263,785)* | **1,225,435 ± 3,622** | `surv230` **95.6%** *(430/450)* | **78.90%** | **17.34%** | IQR 1,220.1k / 1,308.0k; p90 1,340.8k; ≥ 1.25M **59.8%**; ≥ 1.30M **28.9%** |
| `2ply_all_nnb` (`k1 = 0`) — `S_dev` Pooled | `92,200,000..92,200,299` *(300g, 3×100g)* | **1,258,028 ± 4,919** *(1,263,785)* | 1,225,712 ± 4,612 | `100.0 / 98.7 / 96.7 / 95.3%` | 78.96% | 17.41% | Cached Tier 2 control (`seam_cond = 33,898`); shards: 1,257.1k / 1,259.0k / 1,258.0k |
| `2ply_all_nnb` (`k1 = 0`) — Phase 4D | `91,030,014` (100g) + `91,030,114` (50g) *(150g)* | **1,257,480 ± 6,120** *(1,262,990)* | 1,224,882 | `surv230` **96.0%** *(144/150)* | 78.76% | 17.19% | 100g: 1,253,611 ± 7,777; +50g ext: 1,265,219 ± 9,772 |
| `2ply_all_nnb` (`k1 = 0`) — Phase 2.3A | `91,020,014` *(32g)* | 1,279,659 ± 11,462 *(1,287,011)* | 1,246,396 | `surv230` **96.9%** | 79.92% | 16.77% | Small paired calibration slice (`+209.4k` over 1-ply, 32–0) |
| `2ply_k20_nnb` | `91,020,014` *(100g)* | 1,243,853 ± 9,058 *(1,254,959)* | 1,210,805 | `surv230` 93.0% | 77.78% | 17.15% | 26.4 ms/move Air M5; first-32 slice 1,253.6k (−26.0k vs. `k1 = 0`) |
| `2ply_k12_nnb` | `81,000,000` *(150g)* / `91,020,014` *(32g)* | 1,258,021 ± 5,437 / 1,260,648 ± 14,713 | — / 1,228,049 | `surv230` 94.7% / 96.9% | 78.48% / 79.05% | 16.91% / 16.53% | 17.0 ms/move Air M5 |
| `2ply_k12_rt18` | `91,020,014` *(32g)* | 1,263,624 ± 14,589 *(1,274,307)* | 1,230,194 | `surv230` 96.9% | 78.91% | 16.64% | 26.2 ms/move Air M5 (`+3.0k ± 12.2k` vs. `k12_nnb`) |
| `2ply_k8_nnb` | `91,020,014` *(32g)* | 1,252,535 ± 13,854 *(1,256,748)* | 1,225,412 | `surv230` 96.9% | 79.14% | 15.93% | 10.3 ms/move Air M5 |
| `1ply` | `92,000,000` (300g) + `92,000,300` (200g) *(500g)* | **1,092,651 ± 6,579** *(1,118,934)* | 1,066,762 | `surv230` 86.2% | 67.92% | 6.15% | 0.55 ms/move Air M5 (`300g` Tier 1A slice: 1,087,823 ± 8,763; `100g` 91.02M: 1,077,116) |
| Stationary Level 29 Seam *(1-ply, `das_qt_rt18`)* | `91,029,000` *(500g, empty start)* | **43,313 ± 1,267** *(40,800)* | — | 18.20 mean lines | 12.92% | 30.53% | Live L29 playout parity check on `l29_dasqt_rc_s_seam_xgrav/free/latest.pt` (−962 ± 1,155 vs. NNB `das_qt`) |
| **`NS3_vfull + dd_v1 (huber1)`** *(CRN `k1 = 0`, `H = 60`)* | `92,100,000` *(300 micro-ep)* | **Δ +409 ± 504 vs. `NNB_dd`** *(z = +0.81)* | — | `0/300` top-outs | 78.26% *(−0.01 pp)* | 16.71% *(−0.11 pp)* | Official Champion (`W/L/T = 21/14/265`, positive in all 3 terciles); unpaired P4A 200g clean harvest: 1,245,925 ± 9,574 (`94.0%` surv230, `78.92%` TRT) |

---

## 4. Historical Context & Other Regimes

- **Retired tablebase-era NNB champions** (`tb_spatial_g980_v3_m250`, `bp15m_pl955_v3r2`): fully documented in [obsolete/project_overview_tablebase_era.md](obsolete/project_overview_tablebase_era.md). Our pure NN-only MCTS + `S=220` stitch champion (**1,116.2k**) now clears the tablebase-era Adjusted proxy (~1,010k) by over **+100k** on actual full 18 → 29+ games.
- **10 Hz 18-frame RT Next-Box & 30 Hz 0-frame Next-Box:** component details, Universal Strategy compliance matrices, and remaining Phase 2 Closed-MDP plans remain preserved in [obsolete/project_overview_tablebase_era.md](obsolete/project_overview_tablebase_era.md) and their respective active plan docs.

---

## 5. Prioritized Next Steps

1. **DAS+QT 18f RT (`das_qt_rt18`):** Beat the official Champion (`NS3_vfull` + `NS3_vfull`-native `18f` `dd_v1`; `NNB_dd` 450g ref **1,257,845 ± 3,858**, `dd_v1` `N = 300` CRN `+409 ± 504, z = +0.81`) via strict single-variable experiments governed by [nn_hard_rules.md](nn_hard_rules.md) and the **Science Reviewer** gate, and add true end-to-end live Level 29 playout (`230 → topout`) for final champion validation.
2. **Confirm `rc_xs2_ei2` MCTS + `S=220` on untouched `seed = 700,000`** once live search settings are locked.
3. **Test `L=64` virtual-loss sim scaling** (`rc_xs2_ei2` at 1,000–1,500 sims inside a 300 ms/mv live budget).
4. **Finish `rc_m_ei3` `2ply_k5 + S=220` batch 2** (`150g`, `seed = 91,010,007`, ~24 min) to bring the `2ply_k5` stitch sample to 300g, and optionally evaluate `rc_m_ei3` + MCTS 500 sims (~4.2 h/100g).
