# DAS + QuickTap 18-Frame Real-Time (`das_qt_rt18`) Handoff Plan

**Date:** December 30, 2026  
**Status:** Ready to start (fresh thread handoff)  
**Target Hardware:** Apple Silicon MPS float32 (MacBook Air M5 16 GB), C++ `.dylib` via `ctypes`.

**Glossary & Companion References:**
- [shared_glossary.md](../shared_glossary.md) — Shared NES Tetris, neural network, and RL terms.
- [nn_universal_strategy.md](../nn_universal_strategy.md) — Universal zero-tablebase training strategy (note Route 4A remains primary; online `full_2ply` is tentatively validated with documented `--sib-v7-weight` caveat).
- [completed_2026-12-30_dasqt_north_stars_1_2_3_plan.md](completed_2026-12-30_dasqt_north_stars_1_2_3_plan.md) — Completed DAS + QuickTap NNB North Stars 1–3, including Goal 1 (`V_full`), Goal 2 (online `full_2ply`), and `mix24k` `DeltaDasNet` tuning.
- [time_estimation.md](../time_estimation.md) — Same-host throughput reference (`das_qt_rt18` `rc_s` measured ~205–212 agg opt/min on 2-arm lockstep L19 100L, 4.23 GB MPS RAM, ~43.2 cands/mv = 1.94× NNB).

---

## 1. Where We Are Coming From (Completed NNB Foundation)

All three NNB DAS + QT North Stars are closed and committed through `6c65ee7` (plus final docs closeout):
1. **Unified `u230` DAS + QT NNB is solved (`A3b` and `V_full`):**
   - `A3b` (`scalar1`, 7 globals): **1,158,764 ± 5,492** (`2ply_k5`, 500g pooled).
   - **DAS-free `V_full` (`global_dim = 6`, `--das-encoding none`) + frozen `DeltaDasNet`** (`795fd63`, `6c65ee7`): cleanly decouples full-DAS evaluation from low-DAS penalties via `V(s, p, d) = max(0, V_full(s, p) - DeltaDasNet(floor(d)))` over discrete step buckets `{5, 10, 15}` (0.0% inversions guaranteed by construction). On fresh paired seed **91,020,014** stitched with `L29+`, `V_full` matched/edged out `A3b` on both 500g 1-ply (+6.5k) and 100g `2ply_k5` (+2.6k) while adding only **1.2–1.7%** 1-ply latency (`DeltaDasNet` queried on 3.5–4.7% of boards).
   - **Online `full_2ply` (`Goal 2 @1500`):** Stable and slightly positive on `V_full` (+4.6k 1-ply, +2.1k `2ply_k5` vs. Goal 1; all within ~1.3σ) — **not** strong enough yet to displace Route 4A (offline `V2_diff` distillation) as the primary method.
2. **Winning `DeltaDasNet` recipe is tuned and verified on NNB (`mix24k`):**
   - **50% H-weighted synthetic + 50% real gameplay `d < 15` states** (`crn_das_u230_a3b_mix24k_5_10_15_m28_k12.npz`, 24,000 unique bases) beat both pure datasets simultaneously on **both** held-out real gameplay AND held-out H-weighted val!
   - **Hyperparameters:** `size = xs2` (141,070 params), `beta = 4.0`, `bias_init = -2.0`, `lr = 1.5e-3`, `wd = 2e-2`, `epochs = 25`, `batch_size = 256` (`ep = 40–60` clearly overfits CRN noise; `beta = 8` + `bias_init = -3` collapses outputs; `tiny` at 62,718 params is nearly as accurate if inference cost ever matters).
   - **Loss choice:**
     - **Plain MSE (`delta_das_a3b_xs2_mse_mix24k_ep25.pt`):** default lowest bias & `d = 10` RMSE (`d=10`: MAE 0.0881, RMSE 0.4925, bias −0.0205, FP 12.4%; `d=5`: MAE 0.1637, RMSE 0.6473, bias −0.0259, FP 29.2%).
     - **Huber β = 1.0 (`delta_das_a3b_xs2_huber1_mix24k_ep25.pt`):** lower `d = 5` MAE/RMSE (`d=10`: MAE 0.0862, RMSE 0.5163, bias −0.0280, FP 15.4%; `d=5`: MAE 0.1538, RMSE 0.6427, bias −0.0456, FP 34.4%).
   - **Warning:** Do **not** blindly reuse the NNB `u230` `DeltaDasNet` checkpoint inside `18f` RT — `validate_delta_das_compatibility` enforces matching `input_speed`, because `18f` RT changes reachability and quicktap-plan frequency relative to NNB. Re-harvest CRN labels under `das_qt_rt18` physics using the winning `mix24k` recipe!

---

## 2. Why `18f` RT Should Benefit From Factorized `V_full` + `DeltaDasNet`

Previous `18f` RT runs struggled with two compounding issues that our NNB work directly addresses:
1. **Low-DAS pollution & inversions in embedded-DAS heads:** Zero-shot / early `18f` RT hit high `lowD` rates (previously ~37% zero-shot, 11.7% after 24k L19 RT training) where embedded DAS globals suffered inversions and poor calibration on `d < 15`. Moving to DAS-free `V_full` (`global_dim = 6`) + step-function `DeltaDasNet` isolates full-DAS play from low-DAS penalties with **0.0% inversions guaranteed**.
2. **2-ply sibling value distinctions:** Earlier `18f` attempts noted that 1-ply sibling differences capture very little of the true sibling value difference under `18f` reaction-time planning. Pairing clean `DeltaDasNet` penalties with `2ply` `V2_diff` distillation (Route 4A) — and optionally testing `--piece-diff-weight` carefully as an explicit A/B — gives far sharper planning signal than 1-ply alone.

---

## 3. Existing Artifacts Ready on Disk (Gitignored)

| Artifact | Path | Notes |
|---|---|---|
| NNB Goal 1 `V_full` | `experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_p1_k5_v2diff_vfull_nodas/latest.pt` | `rc_s`, 623,496 params, `global_dim = 6`, `das_encoding = "none"` (500g 1-ply 1,089.8k, 100g `2ply_k5` 1,153.8k on seed 91.02M) |
| NNB Goal 2 `V_full` `@1500` | `experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/c9/latest.pt` | `rc_s`, `global_dim = 6` (500g 1-ply **1,094.4k**, 100g `2ply_k5` **1,155.8k** on seed 91.02M) |
| NNB `DeltaDasNet` (MSE, `mix24k`) | `experimental/tabula_rasa_pilot/runs/2026-12-30_delta_das_promoted/delta_das_a3b_xs2_mse_mix24k_ep25.pt` | `xs2`, 141k params, complete regime metadata (NNB `das_qt` only — reference recipe) |
| NNB `DeltaDasNet` (Huber β=1.0, `mix24k`) | `experimental/tabula_rasa_pilot/runs/2026-12-30_delta_das_promoted/delta_das_a3b_xs2_huber1_mix24k_ep25.pt` | `xs2`, 141k params, complete regime metadata |
| NNB `A3b` (`scalar1`) | `experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_p1_k5_v2diff_crn_dead/latest.pt` | 500g `2ply_k5` 1,158.8k |
| NNB Real `d < 15` Capture | `experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/collected_low_das.npz` | 21,247 real gameplay `d < 15` boards (21,166 unique valid) |
| NNB `mix24k` CRN Dataset | `experimental/tabula_rasa_pilot/runs/2026-12-30_crn_das_anchors/crn_das_u230_a3b_mix24k_5_10_15_m28_k12.npz` | 48,000 rows / 24,000 unique bases (`5, 10 vs 15`, M = 28, K = 12) |
| Killscreen `L29+` NNB Oracle & Seam | `experimental/tabula_rasa_pilot/runs/d_dqt_l29_s07_k5_v2diff/latest.pt` / `l29_dasqt_rc_s_seam_xgrav/free/latest.pt` | Check whether an `18f`-specific L29 seam is needed for `18f` full-game `u230`! |
| Prior L19 100L `18f` RT Run | Check `experimental/tabula_rasa_pilot/runs/` for `l19_100l_dasqt_rt18_rc_s_*` | Prior 24k `c9` baseline (`398,724 ± 3,655` 500g L19 100L, `lowD = 11.73%`) |

---

## 4. Exact Code Gaps / Guards to Lift for `das_qt_rt18`

Verified directly via `git grep` on `HEAD`:
- **`experimental/tabula_rasa_pilot/run_multi_arm.py`:**
  - Line 2354–2355: `--das-encoding none` is currently rejected for `das_qt_rt18`.
  - Line 2345–2346: `--actor-fp16-trunk` is currently rejected for `das_qt_rt18` (fixing this unlocks ~1.9× faster actor search on Air M5!).
  - Line 2205: `--burst-game-frac` and `--dead-cand-max-per-tick` are currently rejected for `das_qt_rt18`.
  - Lines 2203, 2309–2310, 2328–2329, 2420–2421: 2-ply expansion, sibling losses, dead-leaf harvest, and `--frozen-actor-ckpt` are NNB-only (`train_pilot.py:1315, 1322` reject `expand_2ply` / `expand_2ply_das` on `das_qt_rt18`).
  - Note: `--save-low-das-npz` (line 2367) **already allows** `das_qt_rt18`!
- **`experimental/tabula_rasa_pilot/harvest_crn_das_anchor.py`:**
  - Line 819: rejects `das_qt_rt18` (`requires NNB das_qt checkpoint`).
  - Lines 821–831: rejects `global_dim = 6` (`das_encoding = "none"`) checkpoints — needs `FactorizedDasModel` or a `das_qt` / `das_qt_rt18` embedded teacher option so we can harvest CRN paired-differential labels under `18f` RT physics!
- **`experimental/tabula_rasa_pilot/train_pilot.py`:**
  - Line 3768–3772: `run_greedy_eval` enforces `value_mode = "next_piece"` and `search_mode = "1ply"` for `das_qt_rt18`.
  - Note: `FactorizedDasModel` (`delta_das.py`) and `infer_all7_values` / `infer_values` (`train_pilot.py`) already route through `model_accepts_das_input` with zero sync overhead (`low_idx_cpu`) and `BatchNorm2d` eval protection — verify `compute_rt18_plan_q_values` (`train_pilot.py:3697`) passes `das_u8` cleanly to `FactorizedDasModel`!

---

## 5. Recommended First Phases in the New Thread

1. **Audit scope & pick target regime first** with the user: **L19 100L `das_qt_rt18`** (fast baseline matching prior 398.7k `c9`) vs. **unified `u230` `das_qt_rt18`** (0 → 230 + L29 seam).
2. **Lift the minimal `das_qt_rt18` plumbing blockers** (plus mandatory 3-reviewer code panel + unit tests):
   - Allow `--das-encoding none` + `--delta-das-ckpt` inside `run_multi_arm.py` for `das_qt_rt18` and verify `compute_rt18_plan_q_values` wraps/masks cleanly.
   - Add `das_qt_rt18` support (and `FactorizedDasModel` / `das_encoding = "none"` or embedded teacher support) to `harvest_crn_das_anchor.py` (with `step_rt` physics for both arms A & B).
   - *(Optional high-leverage win)* Enable `--actor-fp16-trunk` for `das_qt_rt18` after a paired throughput slice + numerical parity check.
   - *(Optional if testing 2-ply `18f`)* Implement `18f` RT 2-ply expansion or Route 4A `18f` harvest (watch the `--sib-v7-weight` caveat if ever run online!).
3. **Train / bootstrap `18f` base + harvest `18f` `mix24k` `DeltaDasNet`:**
   - Capture real gameplay `d < 15` states via `--save-low-das-npz`.
   - Harvest **50% H-weighted + 50% real gameplay** CRN labels (`5, 10 vs 15`, M = 28, K = 12) under `das_qt_rt18` physics.
   - Train `DeltaDasNet` using the winning NNB recipe (`xs2`, `beta = 4.0`, `bias_init = -2.0`, `lr = 1.5e-3`, `wd = 2e-2`, `epochs = 25`, compare **MSE** vs. **Huber β = 1.0**).
4. **Always run mandatory pre-flight checks:**
   - Check [docs/time_estimation.md](../time_estimation.md) before quoting ETAs (`das_qt_rt18` has ~1.94× more candidates/move than NNB).
   - Start bounded `caffeinate -ims -t <secs>` on macOS before unattended runs.
   - Run 3-reviewer pre-flight panel before any long (≥ 1h) run.
   - Use **final-checkpoint-only** (`latest.pt`) evaluation, and note `AGENTS.md` prohibits metrics in commit messages.
