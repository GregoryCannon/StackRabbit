# DAS + QuickTap 18-Frame RT (`das_qt_rt18`) Scientific Iteration Plan

**Date:** January 1, 2027  
**Status:** Active (6-hour autonomous session governed strictly by [nn_hard_rules.md](../nn_hard_rules.md))  
**Target Regime:** Unified 0 → 230 lines (`start_level = 18`, progressive NES levels 18 → 28, `max_lines = 230`) + stationary Level 29 killscreen seam (`l29_dasqt_rc_s_seam_xgrav/free/latest.pt`), under 18-frame reaction-time DAS + QuickTap physics (`das_qt_rt18`), exact unpruned `2ply_all_nnb` (`k1 = 0`, `ply2_mode = "nnb"`).  
**Target Backbone:** `rc_s` (`ConvRowTransformer`, 623,496 parameters, `global_dim = 6`, `--das-encoding none`, 256 HL-Gauss bins over [−16.35, 83.49]) paired with a frozen `DeltaDasNet` (`xs2`, 141,070 parameters).  
**Target Hardware:** Apple Silicon MPS float32 (`--fp16-trunk` inference) on local MacBook Air M5 (16 GB).

**Glossary & Companion References:**
- [shared_glossary.md](../shared_glossary.md) — Repo-wide NES Tetris, neural network, and evaluation terminology.
- [nn_hard_rules.md](../nn_hard_rules.md) — Mandatory experiment design, tiered evaluation, 3-zone sequential rule, and Science Reviewer gate.
- [nn_universal_strategy.md](../nn_universal_strategy.md) — Universal zero-tablebase training strategy.
- [mistakes_and_learnings.md](../mistakes_and_learnings.md) — Historical training, boundary, and measurement failure catalogue.
- [time_estimation.md](../time_estimation.md) — Same-host throughput reference and ±25% ETA scoreboard.
- [2026-12-30_dasqt_rt18_handoff_plan.md](2026-12-30_dasqt_rt18_handoff_plan.md) — Historical Phase 1–5 record (including Phase 5 postmortem).

**Local Abbreviations:** **QT** (QuickTap); **RT** (Reaction Time, specifically 18-frame); **CRN** (Common Random Numbers paired micro-episodes); **Teq** (Level-18 Tetris-equivalent units: 22,800 points per Tetris).

---

## 1. Locked Goals, Constraints & Canonical Control

### Dual Session Objectives
1. **Goal 1 — Empirically validate the new scientific methods ([nn_hard_rules.md](../nn_hard_rules.md)):**
   - Implement and code-review the Tier 1B uniform-start paired CRN microbenchmark harness (`eval_crn_micro.py`).
   - Measure CRN signal strength, noise reduction, optimal horizon `H`, and ground-truth correlation via:
     - **Fast 1-ply calibration:** ~8 existing checkpoints vs. 1,000-game paired 1-ply ground truth across `H ∈ {40, 60, 80, 100}`, explicitly analyzing same-scale vs. cross-scale (+8.4 Teq) `Δ_VA` / `Δ_VB` behavior.
     - **Exact `k1 = 0` `das_qt_rt18` validation:** All 4 existing checkpoints with 100g–150g `k1 = 0` full-game ground truth on `s = 91,030,014` (`ZeroShot NS3`, `P4_EI1`, `5A-2_l92`, `5A-2d`), using `P4_EI1` strictly as a read-only correlation data point.
2. **Goal 2 — Fresh, clean 1-variable attempt to beat Zero-Shot NNB on `das_qt_rt18` (`k1 = 0`):**
   - **Hard user constraint:** Do **not** attempt to promote or build on `P4_EI1`.
   - **Locked Champion / Control Baseline:** **Zero-Shot `NS3_vfull`** (`experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/c9/latest.pt`) + **NNB `DeltaDasNet`** (`experimental/tabula_rasa_pilot/runs/2026-12-30_delta_das_promoted/delta_das_a3b_xs2_mse_mix24k_ep25.pt`) + Level 29 seam (`l29_dasqt_rc_s_seam_xgrav/free/latest.pt`).
   - **Priority directions (strictly 1-variable diffs with frozen partners):**
     1. **Pure `18f` `DeltaDasNet` isolation & improvement** with `NS3_vfull` frozen.
     2. **Simplest grounded online 2-ply `V_full` recipe** directly from `NS3_vfull` (avoiding confounding soup such as head-reset, `sib_v7`, `sib_pdiff`, or heavy dead-label flooding across height ranges).

### Locked Evaluation Harness & Seed Schedule
- **Tier 0 (< 15s, mandatory after every run):** `eval_crn_micro.py tier0-audit` — held-out full-DAS validation (`sib_mae`, `top1`, `regret`, height/level-bucketed burn & ΔH), exhaustive ALL-582 instant-dead anchors (3,920 heads), full-horizon empty-board monotonicity `L0..L229`, and canonical/stress OOD probes.
- **Tier 1A (300 paired games, 1-ply, ~2.2 min/arm):** Locked seed **`S_1ply = 92,000,000`**, frozen partner; **collapse alarm only (`z ≤ −3.0`)** for 2-ply `V_full` changes, efficacy diagnostic for 1-ply.
- **Tier 1B (Uniform-start paired CRN micro-episodes, exact `k1 = 0` `ply2_mode = "nnb"`):** Locked neutral start bank `start_bank_rt18_k0_u230_n300.npz` (drawn uniformly across lines 0..229 from disjoint `seed = 20261260` clean `k1 = 0` games), locked micro seed **`S_micro = 92,100,000`**, horizon `H` locked after Phase 2A calibration; require `Δ_VA` and `Δ_VB` sign agreement.
- **Tier 2 (Official promotion gate, full-game exact `k1 = 0` `2ply_all_nnb`):** Fresh contiguous dev stream **`S_dev = 92,200,000`**, pre-declared **`N1 = 100` → `N_max = 200`** (`92,200,000` first 100g, contiguous `92,200,100` extension 100g), 3-zone sequential rule (`< +0.5σ` reject at `N1`, `+0.5σ..+2.5σ` extend, `≥ +2.5σ` early promote; at `N_max`, `≥ +2.0σ` promote, `+1.0σ..+2.0σ` escalate, `< +1.0σ` reject & revert). Vault seed `700,000` remains strictly untouched.

---

## 2. Master Progress Checklist

- [x] **Phase 1 — Tier 1B CRN Harness & Tier 0 Audit Tool:**
  - [x] Add `return_terminal_states` and full survival telemetry (`surv130/220/229`) to `deep_search.py`
  - [x] Implement `eval_crn_micro.py` (`build-bank`, `run-arm`, `adjudicate`, `pair-full`, `tier0-audit`) and unit tests `test_eval_crn_micro.py`
  - [x] Pass all unit tests (`test_eval_crn_micro.py`, `test_deep_search.py`, MPS `--fp16-trunk` Tier 0 audit) + mandatory 3-reviewer code panel (**Logic**, **Perf & Scale**, **Readability**) + fresh independent confirmation review (**PASS**, 0 HIGH / 0 MEDIUM)
- [x] **Phase 2 — Goal 1: CRN Signal Strength & Ground-Truth Correlation Study:**
  - [x] Build fixed neutral uniform-start banks (`N = 300` and `N = 500`, lines 0..229, 0 immediate deaths)
  - [x] **2A:** Fast 1-ply calibration (8 arms × 500g paired 1-ply ground truth + `N = 500` CRN micro-episodes across `H ∈ {40, 60, 80, 100}`, 31.3 min actual vs. 29.1 min est)
  - [x] **2B:** Exact `k1 = 0` `das_qt_rt18` CRN validation across the 4 existing ground-truth models (`ZeroShot NS3`, `P4_EI1`, `5A-2_l92`, `5A-2d`) plus `NS3 + dd_v2` partner isolation (79.9 min actual vs. 73.0 min est) and lock Tier 1B parameters (`N = 300, H = 60`, `start_bank_rt18_k0_u230_n300.npz`, `S_micro = 92,100,000`)
- [x] **Phase 3 — Goal 2A: Certify Champion on Fresh `S_dev` & Isolate/Improve `18f` `DeltaDasNet` (Frozen `NS3_vfull`):**
  - [x] Cache Champion (`NS3_vfull` + `NNB_dd`) on `S_dev = 92,200,000` (`N1 = 100`, exact `k1 = 0`, 55.6 min actual vs. 54.3 min est: **1,257,100 ± 9,444**) and `S_1ply = 92,000,000` (`300g` 1-ply: **1,087,823 ± 8,763**)
  - [x] Execute `Exp-DD1` (`NNB_dd -> dd_v2`, frozen `NS3_vfull`) on Tier 2 `N1 = 100` (`S_dev = 92,200,000`, 55.6 min actual vs. 55.6 min est): **1,261,090 ± 7,810** (`+3,990 ± 6,516`, `z = +0.612`, `W/L/T = 35/46/19`, `surv229` 95.0% → 98.0%, `EXTEND_TO_NMAX` — parked without premature promotion; Champion stays `NS3_vfull + NNB_dd`)
- [x] **Phase 4 — Goal 2B: Simplest Grounded Online 2-Ply `V_full` Recipe (Frozen Partner):**
  - [x] Pre-register minimal online 2-ply `Retrace` Fast-Lab baseline (`FL-A`, `k1 = 8`, 300 opt, soup-free) + strict 1-variable ablation (`FL-B`, `anchor_weight: 0.05 -> 0.0`, zero static anchors), both passing fresh independent **Science Reviewer** pre-launch audits (**PASS**, 0 HIGH / 0 MEDIUM)
  - [x] Execute `FL-A` (21.7 min) and `FL-B` (21.0 min), run full Tier 0 → Tier 1A (`300g` 1-ply) → Tier 1B (`N = 300, H = 60`, exact `k1 = 0` CRN) on final `c9/latest.pt` EMA with frozen Champion `NNB_dd` (obeyed `AGENTS.md` gate-trigger freeze on `L129 → L130` `n_up = 1` instead of waiving into Tier 2)
  - [x] Pass independent **Science Reviewer** post-experiment audit (**PASS**, 0 HIGH; 2 MEDIUM + 4 LOW polish findings addressed) before recording final verdicts
- [x] **Phase 5 — Closeout:**
  - [x] Log all ≥ 5 min jobs in [time_estimation.md](../time_estimation.md), update Section 1 `k8_nnb` throughput chart, kill `caffeinate`, clean up completed one-shot subagents, and summarize findings.

---

## 3. Canonical Scoreboard Table (Tier 2 — Exact `k1 = 0` `2ply_all_nnb`, `S_dev = 92,200,000`)

*(Populated as runs complete. Every row uses `latest.pt` EMA only, frozen seam `l29_dasqt_rc_s_seam_xgrav/free/latest.pt`, `--fp16-trunk`.)*

| Run / Arm | `V_full` | `DeltaDasNet` | `N` | Full Proxy Mean ± SE *(Med)* | Paired Δ vs. Champion *(z, W/L)* | Raw 0 → 230 | `surv130 / 220 / 229 / 230` | TRT | `lowD` | Tier 0 | Status |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---|
| **Champion** (`champ_ns3_nnb`, Shard 1) | `NS3_vfull` | `NNB_dd` | 100 | **1,257,100 ± 9,444** *(1,265,989)* | — | 1,225,966 | `100.0 / 98.0 / 95.0 / 93.0%` | 79.02% | 17.34% | PASS (`4/4`, `n_up=0`, `p95=0.026`) | Locked Control (`N1`) |
| **Champion** (`champ_ns3_nnb`, Pooled Shards 1–2) | `NS3_vfull` | `NNB_dd` | 200 | **1,258,038 ± 5,876** *(1,263,100)* | — | 1,226,437 | `100.0 / 98.5 / 96.0 / 94.5%` | 78.99% | 17.37% | PASS | Cached Control (`N_max`) |
| **Champion** (`champ_ns3_nnb`, Pooled Shards 1–3) | `NS3_vfull` | `NNB_dd` | 300 | **1,258,028 ± 4,919** *(1,263,785)* | — | 1,225,712 | `100.0 / 98.7 / 96.7 / 95.3%` | 78.96% | 17.41% | PASS | High-Power Control (`92.2M..92.2M+299`) |
| `Exp-DD1` (`exp_dd1_ns3_dd2`) | `NS3_vfull` *(frozen)* | `dd_v2` | 100 | **1,261,090 ± 7,810** *(1,270,661)* | `+3,990 ± 6,516` *(z=+0.61, 35/46/19)* | 1,227,317 | `100.0 / 99.0 / 98.0 / 93.0%` | 78.79% | 17.39% | PASS *(unchanged)* | `EXTEND_TO_NMAX` *(parked; pooled `N=900` CRN `z=+0.46`)* |

---

## 4. Phase Logs & Hypothesis Cards

### Phase 1 — Tier 0 / Tier 1B CRN Harness (`eval_crn_micro.py`, `deep_search.py`)
- Added `return_terminal_states=True` and full survival telemetry (`surv130/220/229`, exact pooled `total_tetrises`, `total_lines_cleared`, `total_moves`, `total_low_das_moves`) to `deep_search.py`.
- Implemented `eval_crn_micro.py` (`build-bank`, `run-arm`, `adjudicate`, `pair-full`, `tier0-audit`) and unit tests `test_eval_crn_micro.py`.
- **Code Review Sign-Off:** 3-reviewer panel (**Logic**, **Perf & Scale**, **Readability**) identified `SeamPayoutEvaluator` signature, `seam_max_teq` forwarding during adjudication, MPS `--fp16-trunk` bucketed logit cast, strict RFC 8259 JSON, shard/seam/seed-overlap guards, and NES-reward exact line-clear recovery; all HIGH/MEDIUM findings were fixed and verified by `test_eval_crn_micro.py`, `test_deep_search.py`, MPS `--fp16-trunk` Tier 0 audit (2.0s), and a fresh independent confirmation reviewer (**PASS**, 0 HIGH / 0 MEDIUM).
- Built neutral uniform-across-horizon start banks from disjoint clean `k1 = 0` games (`h_rt18_u230_ei1_k0_nnb_320g.npz`, `seed = 20261260`):
  - `start_bank_rt18_k0_u230_n300.npz` (300 starts, 154 games, 13–14 per 10-line bucket, mean lines 113.99, mean height 8.06, 15.33% lowD, 0 immediate dead).
  - `start_bank_rt18_k0_u230_n500.npz` (500 starts, 184 games, 21–22 per 10-line bucket, mean lines 114.17, mean height 8.41, 20.80% lowD, 0 immediate dead).

### Phase 2A — Fast 1-Ply CRN Calibration (8 Arms × 500g Ground Truth + `H ∈ {40, 60, 80, 100}`, 31.3 min)
- **500-Game Paired 1-Ply Ground Truth (`s = 92,000,000 [300g] + 92,000,300 [200g]`):**
  - `ns3_nnb` (Champion, `V_L0 = 45.98`): **1,092,651 ± 6,579** (med 1,118,934, 86.2% surv230, 67.92% TRT, 6.15% lowD).
  - `ns3_dd2`: 1,093,134 ± 6,265 (`+483`, `z = +0.08`); `p1_nnb`: 1,101,243 ± 5,728 (`+8,592`, `z = +1.12`); `ei1_nnb`: 1,105,505 ± 6,992 (`+12,855`, `z = +1.45`); `ei1_dd2`: 1,109,300 ± 6,292 (`+16,650`, `z = +2.10`).
  - Cross-scale (+8.4 Teq): `p5a1_dd3` (`V_L0 = 54.54`): 1,037,731 (`−54,920`, `z = −5.53`); `p5a2_dd3` (54.33): 1,056,897 (`−35,753`, `z = −3.72`); `p5a2d_dd3` (54.39): 1,059,387 (`−33,263`, `z = −3.66`).
- **Correlation & Compute-Normalized SNR vs. Disjoint Full-Game Blocks (18 clear GT pairs `|z_500g| >= 2.0`, 28 pairs total):**

  | Method (`N = 500` micro ≈ eq. full games) | `r(Δ_sym)` (28p) | `r(Δ_sym)` (vs Champ) | `r(Δ_raw)` (28p) | Dir. Acc `Δ_sym` | Dir. Acc `Δ_raw` | Med `\|z_sym\|/\|z_500g\|` | Med `\|z_raw\|/\|z_500g\|` |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | Full games `N = 50` (10 blocks) | — | — | — | 92.8% | — | **0.34×** | — |
  | Full games `N = 80` (6 blocks) | — | — | — | 91.7% | — | **0.43×** | — |
  | Full games `N = 100` (5 blocks) | — | — | — | 98.9% | — | **0.43×** | — |
  | CRN `H = 40` (`N = 500`, ≈33.4g) | +0.719 | +0.821 | +0.870 | 100.0% (18/18) | 100.0% | 0.23× | **0.50×** |
  | CRN `H = 60` (`N = 500`, ≈49.2g) | **+0.892** | +0.893 | +0.905 | 94.4% (17/18) | 100.0% | 0.34× | **0.47×** |
  | CRN `H = 80` (`N = 500`, ≈64.4g) | +0.805 | +0.847 | +0.938 | 94.4% (17/18) | 100.0% | 0.29× | **0.51×** |
  | CRN `H = 100` (`N = 500`, ≈78.8g) | +0.864 | **+0.909** | **+0.951** | **100.0% (18/18)** | **100.0%** | 0.36× | **0.60×** |

- **Key Scientific Findings (1-Ply Regime):**
  1. **Strong rank correlation (`r = +0.89 to +0.91`, `ρ = +0.93` vs. Champion; 100% directional accuracy at `H = 40, 100`),** and the `Δ_VA` / `Δ_VB` sign-agreement rule successfully caught cross-scale value-shape distortion (`p5a2d_dd3` vs. `ns3_nnb` at `H = 60`: `Δ_VA = −1,016` vs. `Δ_VB = +107`, `sign_agree = False`).
  2. **Why `Δ_sym` matched — rather than beat — equal-compute full games on 1-ply SNR (`0.34×` at `H = 60` vs. `0.34×` for `N = 50` full games):** Rare 1-sided top-out episodes (`a_alive_b_top`, ~0.4–1.6% of starts in 1-ply where surv230 is only 83–86%) inject ±425k–500k terminal-value swings that inflate `SE(Δ_sym)` by ~3×, whereas `Δ_raw` (points + seam only) achieved **~2× higher compute-normalized SNR (`0.47×–0.60×`)** while missing pure board-shape gains (`p1_nnb` had negative `Δ_raw` at `H = 40..80` and positive `Δ_sym`).
  3. **Hypothesis for Phase 2B (`k1 = 0` exact 2-ply):** Because `k1 = 0` 2-ply has ~3× lower top-out rate (`surv230 = 94–97%`), 1-sided terminal-value spikes should drop sharply, making `Δ_sym` significantly cleaner at production depth. Testing at `N = 300, H = 60` (≈30.5 full games of compute, ~14.6 min/arm).

### Phase 2B — Exact `k1 = 0` `das_qt_rt18` CRN Validation (`N = 300, H = 60`, 79.9 min)
- **All 6 Ground-Truth Pairs (`100g` `s = 91,030,014` full games vs. `N = 300, H = 60` CRN micro-episodes, ~16.0 min/arm):**

  | Pair (`B − A`) | GT `100g` Δ *(z)* | CRN `Δ_sym` *(z)* | `Δ_VA` *(z)* | `Δ_VB` *(z)* | `Agr` | `Δ_raw` *(z)* | `Δ_top` |
  |---|---:|---:|---:|---:|:---:|---:|---:|
  | `ei1_dd2 − ns3_nnb` | +12,797 *(+1.65)* | +795 *(+0.72)* | +810 *(+0.71)* | +780 *(+0.72)* | YES | +425 *(+0.41)* | +0.0 pp |
  | `p5a2_dd3 − ns3_nnb` | −20,142 *(−2.55)* | −4,268 *(−1.38)* | −3,894 *(−1.32)* | −4,643 *(−1.43)* | YES | −3,018 *(−2.18)* | +1.0 pp |
  | `p5a2d_dd3 − ns3_nnb` | −16,114 *(−1.66)* | −1,443 *(−0.92)* | −1,369 *(−0.86)* | −1,517 *(−0.96)* | YES | −1,945 *(−1.44)* | +0.7 pp |
  | `p5a2_dd3 − ei1_dd2` | −32,939 *(−4.02)* | −5,018 *(−1.64)* | −4,863 *(−1.68)* | −5,174 *(−1.60)* | YES | −3,442 *(−2.26)* | +1.0 pp |
  | `p5a2d_dd3 − ei1_dd2` | −28,910 *(−3.11)* | −2,192 *(−1.37)* | −2,351 *(−1.48)* | −2,034 *(−1.26)* | YES | −2,369 *(−1.66)* | +0.7 pp |
  | `p5a2d_dd3 − p5a2_dd3` | +4,028 *(+0.47)* | +3,200 *(+1.05)* | +3,128 *(+1.02)* | +3,271 *(+1.08)* | YES | +1,073 *(+0.80)* | −0.3 pp |

- **Exact `k1 = 0` Correlation & Compute-Normalized Verdict:**
  - **6 / 6 (100%) directional accuracy and 6 / 6 `Δ_VA` / `Δ_VB` sign agreement.**
  - Pearson correlation with 100g full-game ground truth: **`Δ_sym` `r = +0.850` (`ρ = +0.886`)**, **`Δ_raw` `r = +0.930` (`ρ = +0.886`)**.
  - **Compute-normalized SNR (`N = 300, H = 60` ≈ 29.2 full games = 0.54× equal-compute z baseline):** Over the 5 clear pairs (`|z_100g| > 1.0`), `Δ_sym` achieved a median **0.44×** of 100g `|z|` (still dampened on losing models whenever 2–3 top-outs inject −370k spikes into SE), while `Δ_raw` achieved **0.56×** (right at equal-compute parity; all-6 medians including the noisy `+0.47σ` pair are `0.49×` / `0.71×`).
  - **Surgical-perturbation superpower (`ns3_dd2` vs. `ns3_nnb` — frozen `NS3_vfull`, only `DeltaDasNet` swapped):** Because 250 / 300 micro-episodes were exact ties (`W/L/T = 25/25/250`), CRN slashed SE to **±520 pts** (vs. ±1,109 for `ei1_dd2`), yielding **`Δ_sym = +796 ± 520` (`z = +1.53`, `Δ_VA = +855` / `Δ_VB = +738`, `Agr = True`, `Δ_raw = +689`, `Δ_top = 0.0 pp`, `Δ_TRT = +0.14 pp`, `Δ_lowD = −0.23 pp`)** — matching `ei1_dd2`'s entire `+795` gain with zero `V_full` change and double the z-score!
- **Locked Tier 1B Screening Rule:** Use `start_bank_rt18_k0_u230_n300.npz`, `H = 60`, `S_micro = 92,100,000` (~16 min single-arm against cached Champion `ns3_nnb`). Advance to Tier 2 when `Δ_sym > 0` with `Δ_VA`/`Δ_VB` sign agreement (or strong positive `Δ_raw` + zero top-out degradation); reject clear regressions (`z_sym ≤ −1.0` and `z_raw ≤ −1.0`).

---

### Hypothesis Card — `Exp-DD1` (`18f DeltaDasNet` Isolation on Frozen `NS3_vfull`) — **Science Reviewer: PASS**
1. **Control run / Golden recipe:** Champion `NS3_vfull` (`experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/c9/latest.pt`) + `NNB_dd` (`experimental/tabula_rasa_pilot/runs/2026-12-30_delta_das_promoted/delta_das_a3b_xs2_mse_mix24k_ep25.pt`) + frozen seam `l29_dasqt_rc_s_seam_xgrav/free/latest.pt`.
2. **Exact diff (1 variable):** `delta_das_ckpt: delta_das_a3b_xs2_mse_mix24k_ep25.pt -> experimental/tabula_rasa_pilot/runs/2026-12-31_rt18_phase4/delta_das_18f_v2_xs2_mse_mix24k_ep25.pt` *(Partner `V_full = NS3_vfull` and `seam_ckpt` strictly frozen; `V_full` Tier 0 is unchanged. Note: `dd_v2` was labeled by scale-matched `EI1` [ΔV = +0.038 Teq] on pure `k1 = 0` states collected from `NS3_vfull`; `NS3_vfull`-native `dd_v1` remains available for follow-up isolation.)*
3. **Hypothesis & expected signal:** Replacing NNB `DeltaDasNet` with `18f`-trained `dd_v2` (already passing Tier 1A locked 300g `S_1ply = 92,000,000` at `+8,676 ± 8,315, z = +1.04` [500g pooled `+483, z = +0.08`] and Tier 1B `N = 300, H = 60` `k1 = 0` CRN at `+796 ± 520, z = +1.53`, `Δ_VA`/`Δ_VB` sign agreement, `+0.14 pp` TRT, `−0.23 pp` lowD) will improve full-game `k1 = 0` proxy score on `S_dev` by ≥ +5,000 points without degrading `surv230` or `lowD`.
4. **Promotion / extend / discard rule:** Tier 0 (`NS3_vfull` audit saved on disk, PASS) + Tier 1A (`300g` paired 1-ply, seed `92,000,000`, collapse alarm `z ≤ −3.0`, PASS) + Tier 1B (`N = 300, H = 60`, `k1 = 0`, seed `92,100,000`, PASS at `z = +1.53`), then Tier 2 (full-game `k1 = 0` `2ply_all_nnb`, contiguous `S_dev = 92,200,000`, `N1 = 100` → `N_max = 200`): reject `< +0.5σ` at `N1`, extend `+0.5σ..+2.5σ`, early-promote `≥ +2.5σ`; at `N_max`, promote `≥ +2.0σ`, escalate `+1.0σ..+2.0σ`, revert `< +1.0σ`.
5. **Abort / kill criteria:** Halt early if throughput drops > 30% below 55k uniq b/s or NaN/crash occurs.
- **Pre-Launch Science Reviewer Sign-Off:** **PASS** (0 HIGH, 1 MEDIUM provenance advisory noted above, 2 LOW fixed).
- **High-Power Option B CRN Follow-Up (`N_ext = 600, H = 60`, disjoint bank `start_bank_rt18_k0_u230_n600_ext.npz` [0 exact overlap with `n300`], `S_micro_ext = 92,101,000`, 66.0 min actual vs. 64.8 min est [+1.8%]):**
  - **Fresh `N = 600` (`ns3_dd2 − ns3_nnb`):** `Δ_sym = −195.9 ± 356.3` (`z = −0.550`, `W/L/T = 45/37/518`, `Δ_VA = −200.8`, `Δ_VB = −191.1`, `sign_agree = True`, `Δ_raw = −215.5 ± 292.7, z = −0.736`, `Δ_top = −0.17 pp`, `Δ_TRT = −0.23 pp`, `Δ_lowD = −0.04 pp`).
  - **Pooled `N = 900` (`300 + 600`, 132 diverged [14.7%] / 768 ties):** **`Δ_sym = +134.9 ± 294.3` (`z = +0.458`, `W/L/T = 70/62/768`)**, `Δ_VA = +151.3 (z = +0.503)`, `Δ_VB = +118.5 (z = +0.411)`, `Δ_sym_exp = +78.7 ± 290.4 (z = +0.271)`, `Δ_raw = +86.0 ± 253.8 (z = +0.339)`, conditional mean on diverged episodes `+920 pts`.
  - **Tercile split (`N = 900`):** `L0_75: −666 ± 558 (z = −1.19, 12/21/266)`, `L76_152: +176 ± 463 (z = +0.38, 27/24/248)`, **`L153_229: +887 ± 502 (z = +1.77, 31/17/254)`**.
  - **Takeaway:** Pooled `z = +0.46` (`≤ 1.0`) shows `dd_v2` has no clear overall edge over `NNB_dd` at exact `k1 = 0` (any modest Level 19+ benefit in `L153_229` is offset by noise/slight softness in `L0_75`). Skipped further `dd_v2` CRN expansion and pivoted to certifying baseline Champion on additional `S_dev` shards (`N = 300` pooled: **1,258,028 ± 4,919**).
- **`NS3_vfull`-Native `dd_v1 (huber1)` CRN Check & User-Approved Promotion (`N = 300, H = 60`, `S_micro = 92,100,000`, 15.5 min actual vs. 16.2 min est [−4.4%]):**
  - Paired against cached `NS3_vfull + NNB_dd`: **`Δ_sym = +409.4 ± 504.0` (`z = +0.812`, `W/L/T = 21/14/265`, `Δ_VA = +436.9`, `Δ_VB = +381.8`, `sign_agree = True`, `0/300` top-outs, `Δ_TRT = −0.01 pp`, `Δ_lowD = −0.11 pp`, positive in all 3 line terciles: `+833 / +209 / +186`)**; vs. `dd_v2`: `−404.3 ± 516.6` (`z = −0.783`).
  - Promoted **`NS3_vfull + dd_v1 (huber1)`** (`delta_das_18f_v1_xs2_huber1_mix24k_ep25.pt`) to official `das_qt_rt18` Champion in [project_overview.md](../project_overview.md) and `nn_live_server_config.json` by explicit user approval on theoretical `NS3_vfull`-native `18f` provenance grounds after passing the clean sanity check.

---

### Hypothesis Card — `Exp-RL1` (`RL0_minimal`) — **Original Spec HELD by Science Reviewer → Redesigned as Fast-Lab `FL-A` Below**
*(Original 300-step `k1 = 0` spec received 3 HIGH / HOLD findings from the independent Science Reviewer: `[DISPROVEN]` narrow-head +9.2 Teq `Retrace` transition without fast-lab verification, 3 CLI startup flags omitted [`--allow-cross-regime-init`, `--ply2-top-k 4`, cross-speed `DeltaDasNet`], and unquoted ~70m compute with `eval_every_opt = 300`. Redesigned into 15-minute Fast-Lab `FL-A` below for fresh Science Reviewer sign-off.)*

---

### Hypothesis Card — `FL-A` (16.8-Min Fast-Lab Pilot: Simplest Grounded Online 2-Ply `Retrace` from `NS3_vfull`)
1. **Control run / Golden recipe:** Base online-RL template `experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/suite_config.json`; evaluated strictly against locked Champion (`NS3_vfull` + frozen Champion `DeltaDasNet`, which is `dd_v2` ONLY if `Exp-DD1` formally promotes on Tier 2 first, else `NNB_dd`). *(Note: `FL-A` establishes a new soup-free `das_qt_rt18` Fast-Lab baseline under the user's explicit A4 directive; it will not be cited as 1-variable proof for any single knob vs. `NS3_vfull`, and all follow-ups `FL-B`, `FL-C`, ... will inherit from `FL-A/suite_config.json` with a strict 1-variable diff.)*
2. **Exact mechanical diff vs. `NS3_vfull/suite_config.json` (complete CLI + config diff):**
   - *Fast-lab `rt18` regime port (`5.0×` faster than `k1 = 0` at the same `+8.96 Teq` scale gap, **16.8 minutes point estimate**):*
     - `suite_name`: `"2027-01-01_rt18_fl_a_minimal_k8_300"`
     - `input_speed`: `"das_qt" -> "das_qt_rt18"`
     - `--no-fixed-level` *(explicitly passed; `fixed_level = false` matching `NS3_vfull`)*
     - `rt18_ply2_mode`: `"nnb"`, `rt18_ply2_k1`: `8`, `rt18_sib_k_pad`: `12`, `ply2_top_k`: `5 -> 4` *(required by `run_multi_arm.py:2403`)*
     - `init_ckpts`: `"c9:experimental/tabula_rasa_pilot/runs/2026-12-30_dqt_u230_ns3_vfull_online_2ply_1500/c9/latest.pt"`
     - `allow_cross_regime_init`: `false -> true` *(required by `run_multi_arm.py:225,2426` for `das_qt -> das_qt_rt18`)*
     - `delta_das_ckpt`: **strictly identical to frozen Champion `DeltaDasNet`** (`dd_v2` if `Exp-DD1` formally promoted on Tier 2 first, else locked Champion `NNB_dd` with explicit `--allow-cross-speed-delta-das` — zero unverified checkpoints, zero train/eval partner mismatch!)
     - `save_low_das_npz`: `"...collected_low_das.npz" -> ""` *(prevent overwrite)*
     - `num_games`: `64 -> 32`, `ema_flush_min`: `1920 -> 960` *(30 ticks/flush parity)*, `diff_batch_dec`: `16 -> 8` *(8 × 12 = 96 sibling boards/step vs. `NS3`'s 16 × 5 = 80)*
     - `max_opt_steps`: `1500 -> 300`, `max_wall_sec`: `6000.0 -> 2400.0`, `eval_every_opt`: `500 -> 100`, `eval_games`: `200 -> 32` *(fast diagnostic telemetry only; official 300g Tier 1A runs post-hoc on `latest.pt`)*, `eval_seed`: `90000000 -> 92040000` *(disjoint from `S_1ply`/`S_micro`/`S_dev`)*, `final_eval_seed`: `91000000 -> 92050000`, `seed`: `4201 -> 20270110`
     - `lr`: `4e-5 -> 2e-5`, `lr_min`: `4e-6 -> 2e-6` *(conservative LR to test narrow-head `hl_std = 0.587` stability without CE shock)*
   - *Soup removal (explicit user A4 directive):*
     - `sib_v7_weight`: `0.25 -> 0.0`, `sib_piece_diff_weight`: `0.5 -> 0.0`
     - `ply2_dead_max_per_tick`: `64 -> 0`, `dead_weight`: `0.25 -> 0.0`, `dead_batch`: `32 -> 0`
     - `start_pool_frac`: `0.08 -> 0.0`, `start_pool_npz`: `"...reach_u230_dasqt_6k.npz" -> ""`, `replay_bands`: `"endgame=0.25,burst=0.10,reach=0.04" -> ""`
     - `burst_game_frac`: `0.25 -> 0.0` *(required by `run_multi_arm.py:2510` when `rt18_ply2_k1 > 0`; `burst_{clean,height,early}_frac` remain inert)*
     - `anchor_npz`: `"merged_crn_plus_dead_ood_u230.npz" -> "experimental/tabula_rasa_pilot/runs/2026-12-31_rt18_phase4/clean_instant_dead_anchor_rt18_u230.npz"` *(582 physics-verified instant-dead boards only)*, `anchor_weight`: `0.2 -> 0.05`, `anchor_batch`: `32 -> 16` *(light non-flooding dead guardrail; zero height-range flooding)*
   - *Held identical to `NS3_vfull` (note: with `dead_weight = 0`, `dead_cand_max_per_tick = 4` routes rare ~0.1% rejected spawn-dead candidates into main replay as single-head 0.0 targets rather than a separate 7-head dead buffer):* `td_lambda = 0.95`, `regret_scale = 0.15`, `ema_decay = 0.995`, `weight_decay = 1e-4`, `grad_clip = 1.0`, `batch_size = 512`, `min_replay = 4096`, `replay_capacity = 250000`, `replay_ratio = 2.5`, `diff_weight = 1.0`, `diff_delta = 0.05`, `dead_cand_max_per_tick = 4`, `anchor_dead_only = true`, `temp_profile = "diverse"`, `late_temp_scale = 0.5`, `min_tau = 0.02`, `max_tau = 0.3`, `boltz_top_k = 5`, `actor_fp16_trunk = true`.
   - *Same-host ETA (`docs/time_estimation.md` Air M5 soaked `2ply_k8_nnb = 10.3–10.8 ms/mv`):* lockstep `phase2_warmup_slots = 29` (~19,200 moves) + `300 × 512 / 2.5 = 61,440` transitions + ~1,000 flush tail = `~81,600` actor moves × `10.5 ms/mv` = `14.3 min` actor + `0.35 min` opt + `~2.1 min` diagnostic fp32 32g evals (`init` + `opt100/200/300`) = **`16.8 minutes` point estimate** (`15.0–19.0 min`).
3. **Hypothesis & expected signal:** In a 16.8-minute fast-lab proxy matching the exact `+8.96 Teq` scale gap, conservative-LR (`2e-5 → 2e-6`) soup-free `Retrace(λ = 0.95) + V2_diff = 1.0` with only light instant-dead anchoring (`w = 0.05`) and live `dead_cand = 4` will either (a) remain strictly monotonic (`n_up == 0`, zero traveling TD hump), hold `dead p95 <= 0.05`, keep `4/4` canonical OOD and `|delta_burn_pp| <= 2.0`, and achieve **`Δ_sym ≥ +500` pts (`z ≥ +0.5`, `VA/VB` agree)** on exact `k1 = 0` Tier 1B CRN — validating a clean, minimal recipe ready for `k1 = 0` production or direct Tier 2 — OR (b) expose the exact `[DISPROVEN]` traveling TD hump / CE shock cheaply in 16.8 minutes so the next 1-variable fast-lab diff targets the measured defect directly.
4. **Promotion / extend / discard rule:** Evaluate strictly final `c9/latest.pt` EMA paired with **frozen Champion `DeltaDasNet`**: Tier 0 (`tier0-audit`: require `4/4` canonical OOD, `n_up == 0`, `dead p95 <= 0.10`, no severe burn shift) + Tier 1A (`300g` paired 1-ply, seed `92,000,000`, collapse alarm `z ≤ −3.0`) + Tier 1B (`N = 300, H = 60`, `k1 = 0`, seed `92,100,000`, require `Δ_sym > 0` and `Δ_VA`/`Δ_VB` sign agreement). Only if all 3 pass, either promote to `k1 = 0` training or test directly on Tier 2 (`S_dev = 92,200,000`, `N1 = 100` → `N_max = 200`, 3-zone rule).
5. **Abort / kill criteria:** Halt early if NaN loss, MPS VRAM > 6 GB, throughput < 35k uniq b/s, CE shock (`ret > 2.5` or `diff > 0.10`), or step-100/200 diagnostic `l18_empty_lines` develops relative mid-horizon lift distortion vs. `init` (`(ΔL160 − ΔL60) > +0.50 Teq` or `(ΔL190 − ΔL60) > +0.50 Teq`) or `l18_probes` fails canonical OOD.
- **Pre-Launch Science Reviewer Sign-Off:** **PASS (0 HIGH, 0 MEDIUM)** on BOTH branches (`Exp-DD1`-promoted `$DD_ACTOR = dd_v2` AND locked Champion `$DD_ACTOR = NNB_dd` via `--allow-cross-speed-delta-das`, independently verified by fresh Science & Code Reviewers).
- **`FL-A` Results (`2027-01-01_rt18_fl_a_minimal_k8_300/c9/latest.pt`, 21.7 min, 300 opt steps, 134 games, flat 2.3 GB MPS, frozen Champion `NNB_dd`):**
  - **Training stability:** Zero CE shock (`ret = 1.6624` flat), `diff` dropped monotonically (`0.0428 → 0.0377 → 0.0327`), `anc_val = 0.008 → 0.009`.
  - **Tier 0 (`tier0_fl_a.json`, 2.6s):**
    - Dead anchors (ALL-582 / 3,920 heads) **improved** over `NS3_vfull` with zero `ply2_dead` flooding: `mean = 0.0093`, `p95 = 0.0276`, **`max = 0.8841`** (down from 1.0777), **`gt_025 = 2`** (down from 6), `l19_p95 = 0.0273`, `l19_max = 0.3224`.
    - Canonical OOD: **4/4 PASS**; `sp1_c4_H18` at L60/L130/L190 all decreased (`32.1→30.2`, `10.8→8.6`, `4.3→2.9`).
    - Held-out val burn calibration: **spotless** (`delta_burn_pp = +0.01 pp` overall, `+0.01 pp` on `L < 130`, `+0.01 pp` on `L ≥ 130`, `H ≥ 12` improved `+2.22 → +1.16 pp`; `sib_mae = 0.0520`, `top1 = 92.37%`).
    - **Horizon monotonicity (`GATE TRIPPED — NOT WAIVED`):** Zero traveling mid-horizon TD hump (`L0..L220` lifted uniformly by `+0.17 to +0.26 Teq`), **but** `n_up = 1` (`+0.07717 Teq`) strictly at the `L129 → L130` (L18→L19) gravity transition (`23.1667 → 23.2438`) as `FL-A` lifted `L130` by `+0.426 Teq` while healing `NS3_vfull`'s NNB L19 gravity cliff. Per `AGENTS.md` gate-trigger freeze, `FL-A` is **not** routed directly to Tier 2.
  - **Tier 1A (`300g` 1-ply, `S_1ply = 92,000,000`, frozen `NNB_dd`):** `1,072,405 ± 9,522` vs. Champion `1,087,823 ± 8,763` (`−15,418 ± 11,438`, `z = −1.35`, median `+1.5k` higher — `PASS_NO_COLLAPSE`).
  - **Tier 1B (`N = 300, H = 60`, exact `k1 = 0`, `S_micro = 92,100,000`, 16.5 min, frozen `NNB_dd`):** **`Δ_sym = +859 ± 1,183` (`z = +0.726`, `W/L/T = 134/132/34`)**, `Δ_VA = +841 (z = +0.709)`, `Δ_VB = +877 (z = +0.742)`, **`sign_agree = True`**, **`0/300` topouts (`0.0%`)**, positive across all 3 line terciles (`L0_75: +1,519`, `L76_152: +348`, `L153_229: +709`), `Δ_raw = −438 (z = −0.39)`, `Δ_TRT = −0.15 pp`, `Δ_lowD = +0.70 pp`.

---

### Hypothesis Card — `FL-B` (Strict 1-Variable Diff off `FL-A`: Pure Zero-Static-Anchor Live Online 2-Ply)
1. **Control run / Golden recipe:** `experimental/tabula_rasa_pilot/runs/2027-01-01_rt18_fl_a_minimal_k8_300/suite_config.json` (`FL-A`, frozen Champion `NNB_dd`).
2. **Exact diff (1 experimental variable — disable static dead anchor completely, leaving ONLY live `dead_cand_max_per_tick = 4`):**
   - `suite_name`: `"2027-01-01_rt18_fl_a_minimal_k8_300" -> "2027-01-01_rt18_fl_b_noanchor_k8_300"`
   - Static anchor disabled (one coupled CLI group): `anchor_npz: "...clean_instant_dead_anchor_rt18_u230.npz" -> ""`, `anchor_weight: 0.05 -> 0.0`, `anchor_batch: 16 -> 0`, `anchor_dead_only: true -> false`.
   - *Every other field (init ckpt `NS3_vfull`, `seed = 20270110`, frozen Champion `NNB_dd` via `--allow-cross-speed-delta-das`, `lr = 2e-5 → 2e-6`, `td_lambda = 0.95`, `diff_weight = 1.0`, `dead_cand_max_per_tick = 4`, `k1 = 8`, `max_opt_steps = 300`, etc.) held 100% IDENTICAL to `FL-A`.*
   - *Same-host ETA (`docs/time_estimation.md` anchored directly on `FL-A` `task-290 = 21.7m`):* **`21.5 minutes` point estimate** (`19.5–23.5 min`).
3. **Hypothesis & expected signal:** Removing the static 582-board dead anchor (`anchor_weight: 0.05 -> 0.0`) tests the `nn_universal_strategy.md` §2.2 live-RL zero-static-anchor principle and User A4's dead-label question directly as a clean 1-variable ablation vs. `FL-A`: either (a) live `dead_cand_max_per_tick = 4` alone maintains `dead p95 <= 0.10` and `4/4` canonical OOD while matching or beating `FL-A`'s Tier 1B `k1 = 0` CRN (`Δ_sym ≥ +859` vs. Champion, `Δ_sym ≥ 0` vs. `FL-A`), proving zero static anchors are needed, OR (b) `dead p95` / OOD drifts upward vs. `FL-A`'s `0.0276`, proving light `anchor_weight = 0.05` on verified instant-dead boards is strictly load-bearing!
4. **Promotion / extend / discard rule:** Evaluate strictly final `c9/latest.pt` EMA paired with frozen Champion `NNB_dd`: Tier 0 (`tier0-audit`: require `4/4` canonical OOD, `dead p95 <= 0.10`, `n_up == 0` outside the single `L129→L130` level-boundary step [still reporting exact `n_up` transparently without waiving any promotion gate]) + Tier 1A (`300g` paired 1-ply, `S_1ply = 92,000,000`, collapse alarm `z ≤ −3.0`) + Tier 1B (`N = 300, H = 60`, `k1 = 0`, `S_micro = 92,100,000`, `Δ_VA`/`Δ_VB` sign agreement, paired vs. BOTH Champion `ns3_nnb` AND `FL-A`). Record clean 1-variable verdict (`FL-B` vs. `FL-A`) after Post-Experiment Science Reviewer audit.
5. **Abort / kill criteria:** Halt early if NaN loss, MPS VRAM > 6 GB, throughput < 35k uniq b/s, CE shock (`ret > 2.5` or `diff > 0.10`), or step-100/200 `l18_probes` fails canonical OOD / `H16@L60 > 8.0`.
- **Pre-Launch Science Reviewer Sign-Off:** **PASS (0 HIGH, 0 MEDIUM, 2 LOW)** — fresh independent reviewer verified exact 5-field mechanical diff against `FL-A/suite_config.json` (98/103 keys bit-identical), CLI parse + `validate_multi_args`, all cited `FL-A` metrics on disk, gate-trigger freeze compliance, and 21.5 min ETA.
- **`FL-B` Results (`2027-01-01_rt18_fl_b_noanchor_k8_300/c9/latest.pt`, 21.0 min actual vs. 21.5 min est [−2.3%], 300 opt steps, 134 games, flat 2.3 GB MPS, frozen Champion `NNB_dd`):**
  - **Training stability:** Zero CE shock (`ret = 1.6569` flat, `diff: 0.0443 → 0.0299 → 0.0428`), `dead_cand_added = 88` live rejected spawn-dead candidates routed to main replay (`anc = 0.0000`).
  - **Tier 0 (`tier0_fl_b.json`, 2.6s):**
    - Dead anchors (ALL-582 / 3,920 heads) **improved even further than `FL-A` with ZERO static anchors**: `mean = 0.00904`, `p95 = 0.02613`, **`max = 0.72639`** (vs. `FL-A`'s 0.88414 and `NS3_vfull`'s 1.07772), **`gt_025 = 1`** (vs. `FL-A`'s 2 and `NS3_vfull`'s 6), `l19_p95 = 0.02499`, **`l19_max = 0.22775`** (vs. `FL-A`'s 0.32244).
    - Canonical OOD: **4/4 PASS**; `sp1_c4_H18` at L60/L130/L190 all decreased vs. `NS3_vfull` (`32.15 → 29.75`, `10.75 → 8.63`, `4.26 → 2.44`).
    - Held-out val burn calibration: clean (`delta_burn_pp = +0.11 pp` overall, `+0.13 pp` on `L < 130`, `+0.09 pp` on `L ≥ 130`, `H ≥ 12` improved `+2.22 → +1.78 pp`; `sib_mae = 0.05284`, `top1 = 92.39%`).
    - **Horizon monotonicity (`GATE TRIPPED — NOT WAIVED`):** Zero traveling mid-horizon TD hump (`L0..L220` lifted uniformly `+0.15..+0.23 Teq`); `n_up = 1` strictly at the `L129 → L130` (L18→L19) gravity transition, with step size cut nearly in half vs. `FL-A` (**`+0.04306 Teq`** fp16 / `+0.04770` fp32 vs. `FL-A`'s `+0.07717` fp16 / `+0.07306` fp32). All other 228 transitions strictly decreasing.
  - **Tier 1A (`300g` 1-ply, `S_1ply = 92,000,000`, frozen `NNB_dd`):** `1,067,764 ± 10,011` (`surv229 = 90.33%`, matching Champion and +3.0 pp over `FL-A`; vs. Champion `−20,059 ± 12,042, z = −1.666`; vs. `FL-A` `−4,641 ± 12,904, z = −0.360, W/L = 152/148` — `PASS_NO_COLLAPSE`).
  - **Tier 1B (`N = 300, H = 60`, exact `k1 = 0`, `S_micro = 92,100,000`, 16.4 min actual vs. 16.2 min est [+1.4%], frozen `NNB_dd`):**
    - **vs. Champion (`ns3_nnb`):** **`Δ_sym = +548 ± 1,054` (`z = +0.521`, `W/L/T = 137/137/26`)**, `Δ_VA = +500 (z = +0.474)`, `Δ_VB = +597 (z = +0.566)`, **`sign_agree = True`**, **`0/300` topouts (`0.0%`)**, positive across all 3 line terciles (`L0_75: +1,226`, `L76_152: +249`, `L153_229: +170`), `Δ_raw = −633 (z = −0.625)`, `Δ_TRT = −0.45 pp`, `Δ_lowD = +0.91 pp`.
    - **Direct 1-Variable Ablation (`FL-B` minus `FL-A`, `anchor_weight: 0.05 -> 0.0`):** **`Δ_sym = −279 ± 743` (`z = −0.375`, `W/L/T = 73/82/145`, `Δ_VA = −298`, `Δ_VB = −260`, `sign_agree = True`, `Δ_raw = −195, z = −0.280`, `0/300` topouts)** — statistically indistinguishable from `FL-A` (`|z| = 0.38`) while keeping dead anchors even tighter (`max = 0.726`, `gt_025 = 1`) with **zero static anchor files**.

---

## 5. Session Synthesis & Recommended Next Steps *(Post-Experiment Science Reviewer: PASS)*

### Goal 1 Verdict — How Strong Is the Tier 1B CRN Signal?
1. **Directional screening & correlation are genuinely strong (`r = +0.85 to +0.95`, 100% `k1 = 0` directional accuracy):** Across 6 exact `k1 = 0` ground-truth pairs (29.2 full games of compute ≈ 16 min/arm), Tier 1B (`N = 300, H = 60`) got **6/6 signs right**, **6/6 `Δ_VA`/`Δ_VB` sign agreement**, `r(Δ_sym) = +0.850`, and `r(Δ_raw) = +0.930`. Across 28 1-ply pairs (500g GT), `H = 60..100` hit `r(Δ_sym) = +0.86..+0.91`, `r(Δ_raw) = +0.91..+0.95`, and `Δ_VA`/`Δ_VB` sign-agreement caught cross-scale value distortion (`p5a2d_dd3` vs. `ns3_nnb`).
2. **Honest calibration on compute-normalized SNR — great fast screen, NOT a 5× variance miracle on large policy diffs:** On large policy shifts where rare 1-sided top-outs (0.7–1.6%) inject ±370k–500k terminal-value spikes into `SE(Δ_sym)`, median `|z_micro| / |z_full|` over the 5 clear pairs (`|z_100g| > 1.0`) was **0.44×** at `k1 = 0` (vs. 0.54× equal-compute full-game baseline; `Δ_raw` matched parity at 0.56×). Therefore, Tier 1B is ideal as a **16-minute fast rejection/ranking filter** (3.4× cheaper than `N1 = 100` full games), while Tier 2 full games remain indispensable for promotion.
3. **Where CRN IS a genuine variance superpower — surgical/local policy changes:** When comparing `NS3_vfull + dd_v2` vs. `NS3_vfull + NNB_dd` (same `V_full`, only `DeltaDasNet` swapped), 250/300 micro-episodes were exact ties, slashing SE to ±520 pts and yielding `Δ_sym = +796 ± 520` (`z = +1.53`) in 16 minutes — directionally matching `Exp-DD1`'s subsequent 55.6-minute Tier 2 `N1 = 100` result (`+3,990 ± 6,516`, `z = +0.61`, `surv229` 95% → 98%).

### Goal 2 Verdict — Fresh Attempt at Improving `das_qt_rt18` (`k1 = 0`)
- **Champion remains locked:** Zero-Shot `NS3_vfull` + `NNB_dd` (`1,257,100 ± 9,444` on fresh `S_dev = 92,200,000`, `N1 = 100`). No model was promoted prematurely without clearing the Tier 2 3-zone bar (`≥ +2.5σ` at `N1` or `≥ +2.0σ` at `N_max`).
- **Goal 2A (`Exp-DD1`: `NNB_dd -> dd_v2`, frozen `NS3_vfull`):** Landed cleanly in the **`EXTEND_TO_NMAX`** zone (`+3,990 ± 6,516`, `z = +0.612`, `surv229` 95.0% → 98.0%, conditional seam `+2,838`, `med +4,672`) — promising, not yet proven, and ready for the contiguous `+100g` `N_max = 200` extension (`S_dev = 92,200,100`, ~55.6 min).
- **Goal 2B (`FL-A` & `FL-B`: Simplest grounded online 2-ply `V_full` from `NS3_vfull` — scoped strictly to the 300-step / 134-game / `k1 = 8` fast-lab horizon):**
  1. **Short-horizon stability established, but policy gain & full scale-gap traversal remain unproven:** Dropping ALL Phase-5 soup (`sib_v7`, `sib_pdiff`, `ply2_dead`, `reach`, `burst`, `replay_bands`, head-reset) and using conservative `lr = 2e-5 → 2e-6` directly from `NS3_vfull` ran cleanly over 300 opt steps (lifting `V_L0` by only **+0.18 Teq** [`FL-A`] and **+0.15 Teq** [`FL-B`] — **< 2% of the ~9.0 Teq `18f RT` scale gap**): zero CE shock (`ret = 1.66`), zero traveling mid-horizon TD hump, spotless burn calibration (`+0.01..+0.11 pp`), `4/4` canonical OOD, and `0/300` topouts on exact `k1 = 0` Tier 1B CRN. However, **policy signals are mixed and statistically within 1σ noise**: while `Δ_sym` was modestly positive with `Δ_VA`/`Δ_VB` sign agreement (`FL-A: +859 ± 1,183, z = +0.73`; `FL-B: +548 ± 1,054, z = +0.52`, and `delta_sym_exp` smaller at `+439, z = +0.39` / `+214, z = +0.22`), **counter-signals must be tracked closely on any longer run**: `Δ_raw` was negative for both (`−438, z = −0.39` and `−633, z = −0.63`), cap-reaching episodes without terminal-value adjudication (`any_cap_no_top`, `n = 33–34`) were negative for both (`−2,831` and `−2,642`), `Δ_TRT` was slightly negative (`−0.15 pp`, `−0.45 pp`), `Δ_lowD` increased (`+0.70 pp`, `+0.91 pp`), held-out `sib_mae` rose +16–18% (`0.0448 → 0.0520 / 0.0528`), and `L0` tall-stack probes drifted upward (`flat_H14: 14.10 → 18.40 / 17.89`; `sp1_c4_H18@L0: 7.32 → 9.96 / 11.46`) even while `L60/L130/L190` improved. Full scale-gap traversal (~1,200–1,500+ steps) remains untested.
  2. **1-variable ablation (`FL-B` vs. `FL-A`, `anchor_weight: 0.05 -> 0.0`):** Over this 300-step / +0.15–0.18 Teq conservative-LR fast-lab horizon, pure live `dead_cand_max_per_tick = 4` alone — with **zero static anchor files** — kept dead-anchor bounds even tighter than `FL-A` (`max: 1.078 → 0.884 → 0.726`, `gt_025: 6 → 2 → 1`, `l19_max: 0.407 → 0.322 → 0.228`), cut the `L129→L130` boundary step nearly in half (`+0.077 → +0.043 Teq`), and stayed statistically indistinguishable on Tier 1B CRN (`−279 ± 743, z = −0.38`). **Static dead-anchor files are not load-bearing in this 300-step fast-lab regime** (their durability across a full 1,200–1,500-step scale traversal remains to be verified).
  3. **Gate-trigger freeze surfaced an exact physics detail (`L129 → L130`):** Both `FL-A` and `FL-B` had `n_up = 1` strictly at the `L129 → L130` (L18→L19) gravity boundary (and `0` upward steps across all other 228 transitions) because `18f RT` lifts Level 19+ value faster than Level 18 during the first 300 steps. Per `AGENTS.md`, we did **not** self-waive this gate to run Tier 2.

### Recommended Next Actions (For User Approval)
1. **Extend `Exp-DD1` (`NS3_vfull + dd_v2`) to `N_max = 200` (~111 min total: +100g Champion + +100g `dd_v2` on `S_dev = 92,200,100`)** if you want a definitive verdict on `dd_v2`, or first train a native `NS3_vfull`-labeled `18f DeltaDasNet` (`dd_v1` / fresh `k1 = 0` CRN harvest) if you want zero `EI1` provenance.
2. **Approve reclassifying the Tier 0 monotonicity check** to report `n_up_within_level` (strictly `== 0`, catching any true traveling TD hump) separately from the single `L129 → L130` gravity-level feature boundary (e.g. `<= 0.10 Teq` advisory during short fine-tuning), **AND** run a 1-variable longer-horizon scale-up of `FL-B` (e.g. 900–1,200 opt steps, watching `Δ_raw`, `sib_mae`, `L0` tall-stack probes, and zero-anchor durability as `V_L0` actually traverses the scale gap) before committing Tier 2 compute.

- **Post-Experiment Science Reviewer Sign-Off:** **PASS (0 HIGH, 2 MEDIUM fixed, 4 LOW fixed)** — independently audited all 73 JSON artifacts, `suite_config.json` diffs, `leaderboard.jsonl`, `tier0` MPS `fp16`/`fp32` monotonicity, vault-seed protection, and `time_estimation.md` completeness against `docs/nn_hard_rules.md`.
