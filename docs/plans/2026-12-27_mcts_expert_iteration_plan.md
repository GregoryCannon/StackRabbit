# MCTS → NN Expert Iteration (EI3) Plan

**Date:** 2026-12-27
**Goal:** Distill our **1,102,540** pure-NN **C++ Batched Expectimax Chance MCTS** teacher (`rc_xs2 --fp16-trunk`, 500 sims, 100% survival through Level 25) back into pure-NN evaluators (`rc_xs2` and `rc_m`) using a 100% homogeneous all-MCTS harvest, then close the AlphaZero loop by running MCTS on top of the stronger EI3 student to push further past **1.10M+**.
**Predecessor Plan:** [completed_2026-12-27_nn_shrink_and_deep_search_plan.md](completed_2026-12-27_nn_shrink_and_deep_search_plan.md)
**Shared Glossary:** [shared_glossary.md](../shared_glossary.md)

---

## 1. Motivation & Core Design Principles

1. **Why EI3 has real headroom (unlike 2-ply EI2):** 2-ply EI2 saturated because `u230_ei1` had already absorbed most of the 2-ply teacher's signal. Chance MCTS (500 sims) on `rc_xs2` opens a new **+30,544 (+3.01σ)** gap above `rc_xs2` `2ply_k5` (**+18,306 [+3.70σ]** on Level 18 alone, **100/100** survival to 200 lines) by digging 4–7+ plies deep along contested lines.
2. **Strict label homogeneity (no 2-ply / MCTS mixing):** All **400 harvested games** (300 clean + 100 danger-burst) are labeled exclusively by the same **MCTS 500-sim** teacher (`rc_xs2 --fp16-trunk`, `k_root = 12, backup = max, c_puct = 1.0, prior_temp = 0.20`).
3. **Guaranteed minimum search floor across supervised siblings:** For each decision's kept siblings (top-5 by MCTS Q plus at most 1 exploratory/burst candidate on danger games, matching `--k-pad 6`), any unvisited piece slot (`nPiece[q] == 0`) is expanded before exporting `vPiece[0..6]`. Every supervised `(candidate, piece)` entry has at least exact 2-ply backup, while all contested top contenders carry full 4–7+ ply MCTS backup — zero unsearched 1-ply leakage inside `V2_diff`.
4. **Test pure all-MCTS first before adding any OOD anchor:** Because the 100 all-MCTS danger-burst games (using 3-style organic bursts + `include_burst_cand` + `extra_rand_prob = 1.0`) explicitly supervise messy high stacks and dead moves on the exact MCTS value scale, we will test **pure all-MCTS distillation (`--anchor-weight 0.0`)** first and only introduce a light OOD anchor (`--anchor-weight 0.04` or `0.08` from `anchor_u230_2500b_l18m56_l19m28_k16.npz`, where values are near zero) if any canonical OOD probe fails.
5. **Direct CLI steps with agent judgment (no monolithic runner):** Each stage runs as an individual CLI invocation; inspect diagnostics and health checks between steps before launching the next stage.
6. **Seed hygiene:** Harvest on **`seed = 92,000,000`** (clean) and **`seed = 93,000,000`** (danger), strictly disjoint from validation/benchmark **`seed = 91,000,000`** and untouched final ship confirmation **`seed = 700,000`**.

---

## 2. Phase Plan & Checklists

### Phase 1 — MCTS 7-Head Harvest Wiring, Tests & Pilot Audit (~30 min)

Add native 7-head MCTS target export to `chance_mcts.cpp` and `harvest_2ply_7head.py`, verify with unit tests and the mandatory 3-reviewer gate, and run a 20-game calibration pilot before committing overnight compute.

- [ ] Add `cmcts_finish_supervised_floor` + `cmcts_get_root_v7` to `experimental/tabula_rasa_pilot/chance_mcts.cpp` (compiled `-Wall -Wextra -Werror`) and Python wrappers in `chance_mcts_search.py`:
  - Supports passing an optional forced exploratory/burst root candidate alongside top-`k_root` (`k_root = 12`).
  - After the main `num_sims` iterations, expands any remaining `nPiece[q] == 0` slots on the kept top-5 (+ burst/extra) candidates so every exported `v7[c, q]` has `nPiece[q] >= 1`.
  - Exports `(v7_all, q_mcts, visits)` cleanly into the exact `harvest_2ply_7head.py` `.npz` schema.
- [ ] Add `--search-mode mcts` (`--mcts-sims`, `--mcts-k-root`, `--mcts-c-puct`, `--mcts-prior-temp`, `--mcts-backup`, `--fp16-trunk`) to `experimental/tabula_rasa_pilot/harvest_2ply_7head.py` (with atomic per-batch checkpointing / `SIGINT` save-and-exit so zero completed games can ever be lost).
- [ ] Add unit tests in `test_phase3_deep_search.py` and `test_distill_2ply.py` verifying:
  - `cmcts_get_root_v7` exact 2-ply equivalence (`< 1e-5` Teq) at `num_sims = 7 * k_root`
  - Guaranteed `nPiece[q] >= 1` floor on all kept candidates (including forced burst move)
  - End-to-end MCTS harvest → `distill_2ply.py` 1-epoch smoke load
- [ ] Complete mandatory 3-reviewer code gate (**Logic**, **Perf & Scale**, **Readability & CLI**) and resolve all HIGH/MEDIUM findings
- [ ] Run a **20-game pilot harvest** (15 clean + 5 danger, `sims = 500`, ~15 min) to audit:
  1. **Value calibration (`V_mcts` vs. realized `G_t`):** verify no runaway `max`-backup optimism bias
  2. **Root visit & floor overhead:** verify how many extra floor leaves are needed per move (expected ~10–25)
  3. **Rule-5 throughput rates:** measure exact `ms/mv` and `uniq b/s` for clean and danger batches to lock the overnight harvest ETA

### Phase 2 — Overnight All-MCTS Harvest (~5.3 hours)

Harvest **400 all-MCTS games** (`rc_xs2 --fp16-trunk`, `sims = 500, k_root = 12, max, c_puct = 1.0, prior_temp = 0.20`, `batch_games = 100`) into `experimental/tabula_rasa_pilot/runs/harvest_u230_mcts_ei3_400g.npz`:

- [ ] **300 clean games** (`seed = 92,000,000`, 3 batches × 100g, ~83 min/batch → **~4.15 hours**): produces ~1.05M supervised clean boards AND an independent 300-game MCTS score readout.
- [ ] **100 danger-burst games** (`seed = 93,000,000`, 1 batch × 100g, 3-style organic bursts + `include_burst_cand` + `extra_rand_prob = 1.0`, ~350–400 avg moves → **~1.0–1.15 hours**): produces ~200k–240k messy/high-stack/spawn-death boards on the exact same MCTS value scale.
- [ ] Verify dataset integrity (zero NaNs, clean/danger game counts, `H >= 12` & `v7 == 0` coverage, mean `V_mcts` vs. `G_t`, clean 300-game MCTS mean score) and log the run in [time_estimation.md](../time_estimation.md).

### Phase 3 — EI3 Distillation & Paired 1-Ply / 2-Ply Readout (~50 min total)

Distill from `harvest_u230_mcts_ei3_400g.npz` (`V2_diff`, `--k-pad 6`, `--diff-weight 2.0`, 10–12 epochs warm-started with cosine LR `2e-4 → 1e-5`, plus cold check if helpful):

- [ ] **Distill `rc_xs2_ei3`** (273k params, warm-started from `u230_ei2_rc_xs2_cold_v2diff_anc/best_ema.pt`, ~10 min):
  - Run **pure all-MCTS (`--anchor-weight 0.0`)** first. Inspect all 4 canonical OOD lines (`L0, L60, L130, L190`) + 28-probe stress suite.
  - Only if pure all-MCTS fails an OOD line, run a second 10-min distill with light OOD anchor (`--anchor-weight 0.04` or `0.08`) and compare directly.
- [ ] **Distill `rc_m_ei3`** (1.08M params, warm-started from `u230_ei2_rc_m_v2diff_anc_w008/best_ema.pt`, ~18 min) using the winning anchor setting.
- [ ] **Paired Evaluation on `seed = 91,000,000`** (~15 min total):
  - 500-game 1-ply on `rc_xs2_ei3` (~1.2m) and `rc_m_ei3` (~2.7m) vs. EI2 baselines (`rc_xs2` 1,006.2k; `u230_ei2` 1,013.2k).
  - 150-game paired `2ply_k5` (`--fp16-trunk`) on `rc_xs2_ei3` (~7.8m) vs. `rc_xs2` EI2 (1,077.8k) and `u230_ei2` (1,076.6k).
  - *(Optional if `rc_m_ei3` jumps clearly at 1-ply)*: 150-game paired `2ply_k5` on `rc_m_ei3` (~28m, or ~18m with `--fp16-trunk`).
- [ ] **Decision Gate:** Check whether `rc_xs2_ei3` improves at 1-ply and `2ply_k5` with clean OOD before closing the MCTS loop.

### Phase 4 — Close the AlphaZero Loop & Untouched Ship Confirmation

- [ ] Run **`rc_xs2_ei3 + MCTS (500 sims)`** on `seed = 91,000,000` (100 paired games, **~83 min**) and compare directly against `rc_xs2_ei2 + MCTS (500 sims)` (1,102,540 ± 9,162) to test whether EI3 compounds with MCTS.
- [ ] *(If EI3+MCTS beats or matches 1.10M+)* Scale the winning configuration to **300 paired games** on untouched **`seed = 700,000`** (~4.15 hours) against `u230_ei2` `2ply_k5` for final ship confirmation.
- [ ] Log all ≥ 5-minute runs in [time_estimation.md](../time_estimation.md) and summarize conclusions.

---

## 3. Summary Time Budget (M4 Pro MPS, Anchored on Phase 2 & Phase 4 Measured Rates)

| Phase | Step | Single-Point ETA |
|---|---|---:|
| **Phase 1** | Code + unit tests + 3-reviewer gate + 20g pilot harvest | ~30 min |
| **Phase 2** | 400g all-MCTS harvest (300 clean ~4.15h + 100 danger ~1.15h) | **~5.3 hours** |
| **Phase 3** | Distill `rc_xs2_ei3` (~10m) + `rc_m_ei3` (~18m) + 1-ply & 150g `2ply_k5` evals (~12m) | ~40–50 min |
| **Phase 4a** | Close the loop: `rc_xs2_ei3 + MCTS (500 sims)` 100g paired (`seed = 91M`) | ~83 min |
| **Phase 4b** | Final untouched confirmation on `seed = 700,000` (300g, after gate) | ~4.15 hours |

*(Phase 1 + Phase 2 fits cleanly into a single ~5.8-hour overnight run, or Phase 1 interactively right now followed by Phase 2 overnight.)*
