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
3. **Always use `--anchor-dead-only` for cross-search-depth OOD anchoring:** Never supervise *alive* (V > 0) anchor boards from a weaker or noisier search policy inside a stronger search loop — stale alive labels actively pull against convergence wherever alive anchor density is highest (for example, in our 10 Hz NNB 0→230 run, old 1-ply-scale alive boards in `anchor_u230_2500b_l18m56_l19m28_k16.npz` pinned Level 18 down 3.9× harder than Level 19). Only exact terminal-dead (V = 0) heads are scale-invariant across search depths.
4. **Unresolved failure mode to design around — large value-scale jumps when switching to deeper search:**
   - A converged, low-entropy distributional (HL-Gauss) network trained under a weaker or more exploratory policy naturally settles below the true return scale of a stronger greedy search policy (for example, in our 10 Hz NNB 0→230 run, converged 1-ply exploratory RL sat 6.92 Teq, or ~158k points, below true greedy 2-ply returns: 39.8 vs. 46.7 Teq at line 0). The exact gap and horizon location depend on the domain, level, and episode length, and we observed **two** distinct failure modes when dropping that converged 1-ply network directly into online 2-ply `Retrace`:
   - **Short-horizon TD propagation (low `td_lambda` / slow EMA)** lifts values backward from the terminal horizon unevenly, creating a transient **mid-horizon value hump** (for example, around lines 150–170 in our 230-line run) that distorts line-clear slopes in opposite directions on either side and degrades sibling ranking from step 1.
   - **Jumping straight to high `td_lambda` (near-Monte-Carlo)** eliminates the slow backward-propagation lag, *but* on an already-converged, narrow HL-Gauss head it shifts targets far outside the learned bin support, triggering an out-of-support cross-entropy shock that destabilizes trunk features and sibling differences (for example, `ret` loss jumping 1.63 → 3.16 and 1-ply dropping −125k in 162 steps).
   - **Open problem for Gen-2 (no validated online-2-ply fix yet):** We have **not** yet validated a clean way to bridge that gap in online 2-ply RL. Notice also that naive linear value rescaling (like `--warm-hl-scale`) is risky — as seen in earlier tablebase work, multiplying values by a constant can distort the relative *shapes* of values across board states (safe vs. near-death boards do not scale uniformly). The Gen-2 thread should treat the clean online 2-ply training recipe as an explicit open design & pilot question rather than assuming a pre-solved fix.
5. **Monitor full-horizon empty-board values and held-out sibling MAE on every run:** Track empty-board value progression across the full episode horizon (e.g., `l18_empty_lines` across lines 0, 60, 130, 160, 190, and 220 on 0→230 runs) alongside held-out validation `sibMAE` and top-1 agreement. Both are built-in / cheap (< 15 seconds) diagnostics that immediately catch non-monotonic mid-horizon value humps or sibling ranking erosion in any domain.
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

1. **First decision (pick architecture):** Choose which capacity tier Gen-2 starts with:
   - **Extra-Small (`rc_xs2` — 2 layers, `d_model=64`, `fc_dim=64`, 273k params at 320 bins):** ~115k boards/s fp32 (~3× faster than `rc_m`), 92 ms/move live `L=64` 500-sim MCTS (`--fp16-trunk`). Fastest iteration & highest sim budget, lowest capacity.
   - **Small (`rc_s` — 3 layers, `d_model=80`, `fc_dim=128`, ~690k params at 320 bins; 492k–525k at 128–160 bins):** **Middle ground** — measured **~2× faster than `rc_m`** on MPS (e.g., 12.6 vs. 26.7 ms/move on L29 `2ply_k5`) while matching `rc_m`'s 1-ply ceiling in DAS+QT L29 runs. Untested so far on unified 0→230, and likely fits comfortably inside a 300 ms live MCTS budget (time a quick slice first).
   - **Medium (`rc_m` — 4 layers, `d_model=128`, `fc_dim=128`, 1.08M params at 320 bins):** ~38k boards/s fp32; highest 1-ply/2-ply ceiling so far, slowest for runtime MCTS.
2. **Phase 0 — Design & pilot a clean Gen-2 training recipe (unvalidated hypotheses — design carefully before scaling):**
   - Open question: how to train a clean Gen-2 base model without inheriting the legacy 1-ply depression, mid-horizon TD hump, or HL-Gauss out-of-support shock.
   - Possible directions to discuss and pilot (all **unvalidated** — do not treat as proven recipes):
     - **Cold online 2-ply RL from scratch** (random weights, never training a converged 1-ply model first) with `V2_diff` + `--anchor-dead-only` + organic bursts, testing `td_lambda` settings while HL-Gauss distributions climb naturally from zero instead of jumping across a converged gap.
     - **Clean cold 1-ply RL → offline 2-ply `V2_diff` distillation** (the recipe we *do* know works cleanly, without any MCTS data), paired with explicit checks on whether fresh online 2-ply fine-tuning is even needed or how to transition without scale shock (e.g., resetting/widening only the value head while keeping trunk features, or testing a clean curriculum — avoiding naive constant value-rescaling that can warp relative board-value shapes).
   - **Pilot gate (strictly on `latest.pt`):** No non-monotonic mid-horizon hump across the full-horizon empty-board value curve (`l18_empty_lines`), flat-or-improving `sibMAE` and top-1 agreement on held-out 2-ply validation, and clean canonical + stress OOD audits.
3. **Phase 1 — Full Gen-2 Convergence Run (strictly `latest.pt`):** Train to convergence on the winning scale-aligned recipe, verifying monotonic progress all the way to the final step.
4. **Phase 2 — Paired Benchmark vs. Frozen Champions (no MCTS training yet):**
   - Evaluate `latest.pt` on 500g 1-ply, 300g `2ply_k5` (+ `S=220` stitch), and 100g 500-sim MCTS (+ `S=220` stitch) against the frozen Small 2-ply champion (`1,116.2k`, `0/400` L18 deaths).
   - This finally answers the clean scientific question: **how does a cleanly trained, true-2-ply-scale Gen-2 net perform under 2-ply and MCTS without legacy 1-ply depression?**
5. *(Optional independent win anytime):* Test `L=64` virtual-loss MCTS scaling at **1,000–1,500 sims** (~180–270 ms/move) on the frozen Small 2-ply champion `latest.pt`.
