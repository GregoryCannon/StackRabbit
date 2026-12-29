# Gen-2 Clean-Slate 10 Hz NNB Training Handoff

**Date:** 2026-12-29  
**Purpose:** Clean handoff to a fresh thread to build a **Gen-2 10 Hz No-Next-Box (NNB) unified 0 → 230 model from scratch** — leaving behind all MCTS-tainted checkpoints, legacy 1-ply-scale alive anchors, and warm-start workarounds — while carrying forward every bugfix, tool, and hard rule earned during the Gen-1 EI3 and Online 2-Ply campaigns.  
**Glossary:** Common repo terminology is defined in [shared_glossary.md](../shared_glossary.md).  
**Key prior docs:** [project_overview.md](../project_overview.md), [mistakes_and_learnings.md](../mistakes_and_learnings.md), [time_estimation.md](../time_estimation.md), [completed_2026-12-29_online_2ply_retrace_plan.md](completed_2026-12-29_online_2ply_retrace_plan.md), [completed_2026-12-27_mcts_expert_iteration_plan.md](completed_2026-12-27_mcts_expert_iteration_plan.md).

---

## 1. Frozen Legacy Champions (Benchmarks to Beat, Never Mutate)

Keep these existing checkpoints untouched on disk strictly as our comparison bars:

| Plain-English Name | Checkpoint Path (gitignored) | Role & Verified Benchmark |
|---|---|---|
| **Frozen Small 2-ply champion** (273k) | `experimental/tabula_rasa_pilot/runs/u230_ei2_rc_xs2_cold_v2diff_anc/latest.pt` *(epoch 16; `best_ema.pt` epoch 15 statistically identical)* | **Current MCTS champion:** **1,102.5k** unstitched / **1,116.2k** with L29 killscreen stitch (`S=220`, 500-sim MCTS, `k_root=12`, `backup=max`, `--fp16-trunk`, `0/400` L18 deaths, 92 ms/move single-game `L=64`). Also **1,003.9k** 500g 1-ply and **1,077.8k** myopic / **1,090.4k** stitched 300g `2ply_k5`. |
| **Frozen Medium MCTS-distilled** (1.08M) | `experimental/tabula_rasa_pilot/runs/u230_ei3_rc_m_mcts_pure/latest.pt` | **Current 2-ply champion:** **1,090.2k** myopic (300g) / **1,101.9k** stitched (`S=220`, 150g). **Do not use as an MCTS or RL base** (L18 dead p95+ = +5.57 Teq). |
| **L26–28 Transition Specialist** | `experimental/tabula_rasa_pilot/runs/d_10hz_l26_k5_v2diff_w3_e16/best_ema.pt` | Runtime killscreen bridge (`S=220 → 229`, `2ply_k5` + `m29_seam`). Adds ~+13.7k across every unified agent. |
| **L29 Killscreen Oracle** | `experimental/tabula_rasa_pilot/runs/d_10hz_l29_k5_v2diff/latest.pt` | Stationary 10 Hz L29 `2ply_k5` endgame player (`L230 → topout`). |

---

## 2. Hard Rules & Lessons Carrying Into Gen-2

Every one of these was paid for in Gen-1 (details in [mistakes_and_learnings.md](../mistakes_and_learnings.md) and [completed_2026-12-29_online_2ply_retrace_plan.md](completed_2026-12-29_online_2ply_retrace_plan.md)):

1. **Blanket ban on intermediate checkpoints ([AGENTS.md](../../AGENTS.md)):** Always evaluate and promote the **final** checkpoint (`latest.pt`, EMA weights) at the end of training. Never splice out mid-run snapshots based on noisy intermediate evals. If `latest.pt` regresses below mid-run milestones, fix the training recipe/schedule instead. Automatic `ema_opt*.pt` saving has been removed from `run_multi_arm.py`.
2. **Never use `backup=mean` in Tetris MCTS (for play or for relabeling):** Single-player NES Tetris is a `max` MDP; `backup=mean` lost −37.7k because PUCT exploration visits blunder moves and drags down optimal line values.
3. **Always use `--anchor-dead-only` for cross-search-depth OOD anchoring:** Never supervise *alive* (`V > 0`) anchor boards from an older/weaker search depth inside a stronger search loop (old 1-ply-scale alive boards in `anchor_u230_2500b_l18m56_l19m28_k16.npz` fought 2-ply `Retrace` 3.9× harder in L18 than L19). Only exact `V == 0.0` dead heads are scale-invariant across 1-ply, 2-ply, and MCTS.
4. **Watch out for the 1-ply → 2-ply value-scale shock (−6.92 Teq gap):**
   - Converged 1-ply exploratory RL naturally settles ~6.9 Teq (~158k pts) below true greedy 2-ply returns (`39.8 Teq` vs. `46.7 Teq` at L0).
   - Dropping a narrow, already-converged 1-ply net directly into `Retrace(λ=0.90)` carves a slow **L150–170 traveling TD mountain** (degrading `sibMAE` and top-1 agreement monotonically from step 1), while jumping straight to `td_lambda = 0.99` on that depressed net slams narrow HL-Gauss heads with a `+6.92 Teq` out-of-support cross-entropy shock (`ret` loss 1.63 → 3.16, crashing 1-ply −125k in 162 steps).
   - **How Gen-2 avoids this completely:** Either (a) switch to online 2-ply RL *early* during cold training (or train cold online 2-ply directly) while HL-Gauss distributions are still broad and well below the 2-ply ceiling, **or** (b) rescale the HL-Gauss head linearly onto the true 2-ply scale (`--warm-hl-scale` already exists in `run_multi_arm.py`) before starting 2-ply online RL, **or** (c) use clean 1-step 2-ply Bellman + `V2_diff` distillation first and explicitly verify monotonic `l18_empty_lines` (`L0..L220`) before any RL step.
5. **Check `l18_empty_lines` (`L0, L60, L130, L160, L190, L220`) and held-out validation `sibMAE` on every run:** Both are now built-in / cheap (<15s) diagnostics that immediately catch any traveling value hump or sibling ranking erosion.
6. **Zero MCTS training data until the 2-ply base is completely solid:** Keep all MCTS-harvested datasets (`harvest_u230_mcts_ei3_400g.npz`, `anchor_u230_mcts500_2500b_exactq.npz`) tabled while building and verifying the clean Gen-2 2-ply base.

---

## 3. Ready-to-Use Tooling & Verified Code Changes

All code changes from the Gen-1 closeout are implemented, 3-reviewer audited, and verified across all 5 unit test suites (`test_train_pilot.py`, `test_multi_arm.py`, `test_distill_2ply.py`, `test_ood_anchor.py`, `test_burst_tracker.py`):

- **`experimental/tabula_rasa_pilot/train_pilot.py`:** `SibDiffReplayBuffer`, `_pack_triggered_siblings`, `compute_search_q_values(..., sib_out=...)`, shared `compute_retrace_ce_loss` / `compute_v2diff_loss` / `compute_masked_anchor_ce_loss`, and single-forward `train_step_v2diff`.
- **`experimental/tabula_rasa_pilot/distill_2ply.py`:** Shared `filter_anchor_dead_only`, `format_anchor_log`, and `--anchor-dead-only` CLI flag (filters any anchor `.npz` strictly to exact `V == 0.0` heads, dropping pure-alive boards and zeroing masked heads).
- **`experimental/tabula_rasa_pilot/run_multi_arm.py`:**
  - Online `full_2ply` + `V2_diff` + anchor replay (`--diff-weight`, `--diff-delta`, `--diff-batch-dec`, `--sib-replay-capacity`, `--anchor-npz`, `--anchor-weight`, `--anchor-batch`, `--anchor-dead-only`, `--ply2-max-pairs-chunk`).
  - Automatic `l18_empty_lines` (`L0, L60, L130, L160, L190, L220`) logging at every milestone in stdout and `metrics.jsonl`.
  - Removed automatic intermediate `ema_opt*.pt` saving (`latest.pt` holds full `ema_state_dict`, `state_dict`, `optimizer_state_dict`, and `anchor_dead_only` provenance).
- **Existing scratch evaluation scripts (reusable):**
  - `eval_u230_l29_stitch.py` — Paired 150-game `2ply_k5` + `S=220` killscreen stitch evaluation (~8.4m on Small `rc_xs2`, ~24.2m on Medium `rc_m`).
  - `eval_u230_mcts_l29_stitch.py` — Paired 100-game 500-sim MCTS + `S=220` stitch (~85m on Small `rc_xs2`).
  - `audit_l18_calibration.py` & `eval_ei3_stress_and_ood.py` — 10-second L18 dead/crisis calibration and 28-cell OOD stress audits.
  - `benchmark_stitched_18to29.py` (in prior scratch) — 500-game 1-ply unified benchmark (~1.0m on Small, ~2.9m on Medium).

---

## 4. Recommended Starting Roadmap for the New Thread

1. **First decision (pick architecture):** Choose whether Gen-2 starts with **Small (`rc_xs2`, 273k)** (~115k boards/s fp32, ~3× faster iteration, 92 ms/move live `L=64` MCTS) or **Medium (`rc_m`, 1.08M)** (~38k boards/s fp32, higher 1-ply/2-ply ceiling).
2. **Phase 0 — Clean scale-aligned training design (short ~15–20 min validation pilot first):**
   - Test how to bridge into **true 2-ply value scale (`~46.7 Teq` at L0)** cleanly at `latest.pt` without an L150–170 mountain or HL-Gauss CE shock:
     - **Candidate A (Direct early online 2-ply):** Short cold 1-ply warmup (just enough to clear basic lines, e.g. ~2k–4k steps while value head is still low/broad, or cold 2-ply from step 0 on Small since early topout games are very short!) → full online `2ply_k5` `Retrace` + `V2_diff` + `--anchor-dead-only` + organic bursts, decaying `lr` to low `lr_min` (`1e-6`–`3e-6`) at the end.
     - **Candidate B (`--warm-hl-scale` projection):** Cold 1-ply RL → linear `--warm-hl-scale` projection (e.g. `~1.15×`) onto the true 2-ply return scale → online `2ply_k5` `Retrace` + `V2_diff` + `--anchor-dead-only`.
   - **Pilot gate (strictly on `latest.pt`):** Zero mid-game hump in `l18_empty_lines`, flat-or-improving `sibMAE` and top-1 agreement on held-out 2-ply validation, spotless 4/4 canonical + 28/28 OOD stress.
3. **Phase 1 — Full Gen-2 Convergence Run (strictly `latest.pt`):** Train to convergence on the winning scale-aligned recipe, verifying monotonic progress all the way to the final step.
4. **Phase 2 — Paired Benchmark vs. Frozen Champions (no MCTS training yet):**
   - Evaluate `latest.pt` on 500g 1-ply, 300g `2ply_k5` (+ `S=220` stitch), and 100g 500-sim MCTS (+ `S=220` stitch) against the frozen Small 2-ply champion (`1,116.2k`, `0/400` L18 deaths).
   - This finally answers the clean scientific question: **how does a cleanly trained, true-2-ply-scale Gen-2 net perform under 2-ply and MCTS without legacy 1-ply depression?**
5. *(Optional independent win anytime):* Test `L=64` virtual-loss MCTS scaling at **1,000–1,500 sims** (~180–270 ms/move) on the frozen Small 2-ply champion `latest.pt`.
