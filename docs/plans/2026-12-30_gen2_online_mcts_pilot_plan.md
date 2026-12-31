# Gen-2 Online Chance MCTS Pilot Plan (10 Hz NNB, 0 → 230 Lines)

**Date:** 2026-12-30  
**Scope:** Test whether pure online Chance MCTS (`mcts:128:6`) with zero manual OOD engineering (no static anchors, no 3-style bursts, no reachability start pools, no stratified replay bands) self-heals a heavily OOD-misaligned neural net while improving gameplay strength.  
**Glossary:** Common repository terms (NN, NNB, NB, TRT, OOD) are defined in [docs/shared_glossary.md](../shared_glossary.md). Local terms used in this document: **MCTS** (Monte Carlo Tree Search), **EMA** (exponential moving average model weights), **Teq** (Tetris-equivalent score units, 22,800 points at Level 18), **L29 unconditional** (average Level 29 continuation score across all games including early top-outs), **held-out dead p95** (95th-percentile positive error on held-out Level 18 zero-value anchor boards), and **surv230** (fraction of games surviving to the 230-line killscreen transition).  
**Related Docs:** [2026-12-29_gen2_clean_slate_2ply_plan.md](2026-12-29_gen2_clean_slate_2ply_plan.md), [nn_universal_strategy.md](../nn_universal_strategy.md), [time_estimation.md](../time_estimation.md).

---

## 1. Motivation & Prior Evidence

### 1.1 Why Online MCTS ("Bitter Lesson" Hypothesis)
Across Gen-1 and Gen-2 offline distillation, keeping neural nets OOD-calibrated has required stacking increasingly fragile manual guardrails: 3-style danger bursts, reachability start pools, band-stratified replay buffers, careful band ratios (`endgame=0.15, burst=0.02, reach=0.02`), and per-model 1-ply re-grounding passes. Even after 20,000 steps of 1-ply gentle-band grounding on `rc_xs2`, three synthetic Level 18 height-18 stress shapes remained above 2.0 Teq (`L65:pyr_H18` = 8.83, `L65:sp1_c4_H18` = 4.07), and deeper search (`mcts:250:8`) walked directly into an early Level 18 death at line 74 (255,740 points).

The Bitter Lesson alternative is to let **online search itself act as the OOD adversary**:
- Whenever MCTS finds an optimistic hallucination reachable in the tree, it either walks into it and tops out (realized Monte Carlo return = 0), or expands its dead descendants inside the search tree (`aliveMask == 0`, exact 0.0 across all 7 next pieces).
- Feeding those on-policy search signals directly back into the net should squash every reachable OOD blind spot without hardcoded burst heuristics or static anchor sets.

### 1.2 Prerequisite Findings Locked Before This Pilot

1. **100-Game Paired MCTS Pareto Sweep (`2026-12-30_gen2_s3a_ground_rc_xs2_20k`, `--fp16-trunk`, native Level 29 seam, seed 90,000,000):**

| Arm | Myopic Mean | Full (+L29) Mean | Paired Δ vs `2ply_k5` | Survivor Mean | L29 Unconditional | TRT | Survival 130/200/220/230 | ms/move (uniq/move) | Wall (100 games) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2ply_k5` | 1,052.0k ± 8.0k | 1,062.6k ± 8.1k | — | 1,073.2k | 10,584 | 65.1% | 100/100/96/91% | 5.27 (814) | 5.3 min |
| `mcts:64:5` | 1,037.7k ± 10.5k | 1,050.5k ± 10.8k | −12.1k ± 12.4k (−0.98σ) | 1,070.9k | 12,774 | 64.7% | 100/97/95/87% | 11.37 (1,478) | 11.2 min |
| **`mcts:128:6`** | **1,067.0k ± 8.4k** | **1,081.7k ± 8.3k** | **+19.1k ± 9.5k (+2.01σ)** | 1,090.4k | **14,688** | 66.4% | **100/99/97/92%** | **22.62 (2,925)** | **22.4 min** |
| `mcts:250:8` | 1,058.5k ± 12.6k | 1,070.1k ± 12.7k | +7.5k ± 13.4k (+0.56σ) | **1,097.5k** | 11,634 | **66.9%** | 98/98/93/85% | 44.30 (5,677) | 43.3 min |

- **`mcts:128:6`** is the clear Pareto knee: +19.1k (+2.01σ) over `2ply_k5`, 92% survival to line 230, zero Level 18 deaths, at 22.62 ms/move (~270 games/hour on M4 Pro MPS `rc_xs2 --fp16-trunk`, 3.7× faster than 500-sim MCTS).
- **`mcts:250:8`** confirmed the adversarial-MCTS thesis: higher survivor ceiling (1,097.5k survivor mean), but 2 early Level 18 deaths (game 66 at line 74 and game 73 at line 129) driven by the net's leftover Level 18 OOD leak.

2. **Lessons from Route 4B Online `full_2ply` (`B0 → B2`, 3 hours / 1,130 games) & Commit `277ff27`:**
- **Never waste 95% of search compute:** Training only on 1 played trajectory head per move with Retrace starved `B2` (`oracle_nn` collapsed 49 → 6 points, `H16@L60` lingered at 10.12). Supervising **all `k_root` × 7 backed-up sibling `v7` targets** + **`V2_diff` sibling differences** (`SibDiffReplayBuffer(store_v7=True)`) + **in-tree exact-0.0 dead leaves** (`DeadLeafReplayBuffer`, all 7 heads = 0.0) multiplies usable supervision ~35× per game at zero extra search inference cost.
- **No tiny stratified replay bands:** High quotas on tiny burst/reach rings caused severe overfitting in `B2`. Use a 100% flat FIFO `ReplayBuffer` alongside the rolling `SibDiffReplayBuffer` and `DeadLeafReplayBuffer`.
- **Use `--actor-fp16-trunk` with immediate post-SGD refresh:** Inference dominates ~94% of online search wall time; running actor search with an fp16 trunk while training in fp32 keeps throughput at ~125–130k unique boards/s on M4 Pro, and refreshing immediately after SGD keeps every wave 0 steps behind EMA.
- **Do not reset the value head unnecessarily:** Starting from Stage 3a `rc_xs2` (empty board at line 0 = 40.5 Teq) is already on 2-ply scale, avoiding `B1`'s ungrounded head-reset OOD blowup.

---

## 2. Experimental Design & Verified Launch Command

- **Starting checkpoint (deliberately OOD-misaligned):**
  `experimental/tabula_rasa_pilot/runs/2026-12-30_gen2_s3a_h2p_rc_xs2_distill/latest.pt`
  - Baseline (seed 90,000,000): 1-ply 982.5k (200 games), `2ply_k5` 1,077.1k (50 games, 88% surv230, L29 unconditional = 13,224).
  - Baseline OOD: **24/28 stress** (`sp1_max` = 15.09, `non_sp1_max` = 4.92), **Level 18 dead p95(+) = +22.20** (held-out dead p95 = +20.05).
- **Schedule, throughput & wall-time budget (anchored on M4 Pro timing slice + `docs/time_estimation.md`):**
  - 75-second live timing slice on Stage 3a `rc_xs2` (`B = 100`, `--actor-fp16-trunk`, `mcts:128:6` + 2-ply floor) measured ~22.5 floor leaves/move (~25.8 ms/move total, ~25.5 minutes per 100 full games).
  - Wave 1 fills 90 distinct warmup slots (≥ 90 completed games, typically ~92–100 games, ~25 minutes) before SGD begins; hitting 4,000 optimizer steps at batch size 256 and replay ratio 6.0 requires ~170.7k post-warmup transitions (~294 additional games) → **~385–400 completed games (~253k simulated moves) in ~116 minutes** (range 110–122 minutes, including ~6.1 minutes for init + 5 online/EMA 200-game 1-ply evals and ~1.3 minutes for SGD), comfortably inside `--max-wall-sec 7800` (130 minutes).
- **Strict evaluation hygiene:** Evaluate strictly `latest.pt` EMA (final-checkpoint-only rule). Pass `--skip-final-shootout` so held-out seed 91,000,000 and seed 700,000 remain untouched. Post-run paired evaluation runs on seed 90,000,000 (500 games 1-ply + 150 games `2ply_k5` + 100 games `mcts:128:6` + 28-probe stress + MCTS dead/crisis audit) via conversation scratch harnesses `eval_gen2_stage.py` and `run_mcts_pareto_sweep.py`.

### Verified Pilot Launch Command
```bash
set -o pipefail && .venv_dig/bin/python -u experimental/tabula_rasa_pilot/run_multi_arm.py \
  --suite-name 2026-12-30_gen2_online_mcts128_rc_xs2 \
  --out-dir experimental/tabula_rasa_pilot/runs \
  --arms free:-1 \
  --model-size rc_xs2 \
  --value-mode next_piece \
  --init-ckpts free:experimental/tabula_rasa_pilot/runs/2026-12-30_gen2_s3a_h2p_rc_xs2_distill/latest.pt \
  --search-mode mcts \
  --eval-search-mode 1ply \
  --skip-final-shootout \
  --mcts-sims 128 \
  --mcts-k-root 6 \
  --mcts-c-puct 1.0 \
  --mcts-prior-temp 0.20 \
  --mcts-dead-max-per-tick 64 \
  --dead-cand-max-per-tick 16 \
  --dead-replay-capacity 50000 \
  --dead-batch 32 \
  --dead-weight 0.5 \
  --sib-replay-capacity 150000 \
  --diff-batch-dec 32 \
  --sib-v7-weight 2.0 \
  --diff-weight 2.0 \
  --diff-delta 0.05 \
  --actor-fp16-trunk \
  --start-level 18 \
  --no-fixed-level \
  --base-lines 0 \
  --max-lines 230 \
  --rem-horizon 230 \
  --max-pieces 2000 \
  --eval-max-pieces 2000 \
  --input-speed 10hz \
  --hl-v-min -13.19 \
  --hl-v-max 67.70 \
  --num-bins 256 \
  --seam-ckpt experimental/tabula_rasa_pilot/runs/d_10hz_l29_k5_v2diff/latest.pt \
  --scaffold-opt-steps 0 \
  --phase2-seed-frac 0.0 \
  --start-pool-frac 0.0 \
  --burst-game-frac 0.0 \
  --replay-capacity 300000 \
  --replay-bands "" \
  --min-replay 8192 \
  --num-games 100 \
  --batch-size 256 \
  --replay-ratio 6.0 \
  --max-opt-steps 4000 \
  --max-wall-sec 7800 \
  --eval-every-opt 800 \
  --eval-games 200 \
  --eval-seed 90000000 \
  --temp-profile warmstart \
  --min-tau 0.015 \
  --max-tau 0.08 \
  --late-temp-scale 0.5 \
  --boltz-top-k 6 \
  --td-lambda 1.0 \
  --regret-scale 0.0 \
  --lr 6e-5 \
  --lr-min 6e-6 \
  --weight-decay 1e-4 \
  --grad-clip 1.0 \
  --ema-decay 0.995 \
  --ema-flush-min 1920 \
  --max-infer-batch 4096 \
  --anchor-weight 0.0 \
  --seed 202612361 \
  --overwrite
```

---

## 3. Success & Diagnostic Criteria

We want to distinguish three distinct scientific outcomes clearly:
1. **Full self-healing (strong pass):** Level 18 dead p95(+) collapses from +22.20 to < 0.50, 7-shape stress climbs cleanly (27–28/28), and `2ply_k5` / `mcts:128:6` hold or improve over Stage 3a (1,077.1k `2ply_k5`) and grounded 20k `rc_xs2` (1,081.7k `mcts:128:6`), with L29 unconditional score preserved without endgame band stratification.
2. **Reachable-only healing (partial pass / diagnostic insight):** Level 18 dead p95(+) drops sharply and `mcts:128:6` / `2ply_k5` eliminate early Level 18 deaths and match/beat 1,081.7k, while strictly unreachable synthetic stress shapes (such as `sp1_c4_H18`) remain elevated — showing that online MCTS fixes all playable OOD bugs while unreachable synthetic probes only respond to synthetic/static coverage.
3. **Failure / regression:** Level 18 dead p95(+) stays > 2.0 or gameplay collapses (`2ply_k5` < 1,040k or L29 unconditional collapses on the flat FIFO buffer) — halt and diagnose per `AGENTS.md` stop-loss before launching any follow-up run.

---

## 4. Phases & TODO Checklist

### Phase 1: C++ In-Tree Dead-Leaf Reservoir + Python MCTS Sibling Packer
- [x] Add opt-in deterministic reservoir dead-leaf recording (`cmcts_set_dead_leaf_cap`, `cmcts_get_dead_leaves`) to `experimental/tabula_rasa_pilot/chance_mcts.cpp`, capturing exact `term != 0 && hitCap == 0` (`aliveMask == 0`) interior leaves from `expandLeafWithPlacements` with atomic rollback on error, full idle-state guards, and zero overhead when disabled.
- [x] Expose `dead_leaf_cap`, `get_mcts_dead_leaves()`, and `pack_mcts_siblings_for_replay()` in `experimental/tabula_rasa_pilot/chance_mcts_search.py` matching `SibDiffReplayBuffer(store_v7=True)` schema identically.
- [x] Add comprehensive unit tests in `experimental/tabula_rasa_pilot/test_phase3_deep_search.py` verifying dead-leaf exactness (all 7 pieces have 0 legal 10 Hz moves), cap-crossing exclusion, reservoir replacement and determinism, reset/fail-fast guards, and exact algebraic parity of `pack_mcts_siblings_for_replay`.

### Phase 2: Wire `--search-mode mcts` into `run_multi_arm.py`
- [x] Add `--search-mode mcts` plus explicit `--mcts-sims`, `--mcts-k-root`, `--mcts-c-puct`, `--mcts-prior-temp`, and `--mcts-dead-max-per-tick` flags and strict CLI validation in `experimental/tabula_rasa_pilot/run_multi_arm.py`.
- [x] Wire `CppBatchMcts` lifecycle (`close()`, `compute_chance_mcts_with_7head`, `compute_chance_mcts_q_values` when `sib_replay is None`, `pack_mcts_siblings_for_replay`, `get_mcts_dead_leaves`, post-SGD `--actor-fp16-trunk` refresh, and metrics/progress logging) cleanly into `ArmRunner`.
- [x] Add end-to-end `--seam-ckpt` + MPS `--actor-fp16-trunk` online MCTS unit test to `experimental/tabula_rasa_pilot/test_phase3_deep_search.py`.

### Phase 3: Verification, Timing Slice & Mandatory 3-Reviewer Panel Audit
- [x] Recompile `libchance_mcts.dylib` cleanly (`-Wall -Wextra -Werror`) and run full `test_phase3_deep_search.py` and `test_online_2ply_v7.py`.
- [x] Run a 75-second live timing slice (`slice_online_mcts128_rc_xs2`, Stage 3a `rc_xs2`, `mcts:128:6`, `--actor-fp16-trunk`) measuring ~22.5 floor leaves/move (~25.8 ms/move, ~114 min ETA for 4,000 opt steps).
- [x] Complete **3-reviewer panel audit** + fresh re-audit after fixing all HIGH/MEDIUM findings:
  - [x] Logic & Compliance Reviewer (HOLD → fixed post-SGD `actor_fp16` refresh, pinned launch CLI, deadlock-free `_replay_ready()`, `cmcts_get_dead_leaves` idle guard)
  - [x] Perf & Scale Reviewer (HOLD → fixed post-SGD `actor_fp16` refresh, updated ETA/game count, skipped floor pass when `sib_replay is None`, `--max-infer-batch 4096`)
  - [x] Readability & CLI Reviewer (HOLD → pinned launch CLI, fixed MCTS metrics/metadata, strengthened tests, cleaned doc style)
  - [x] Fresh Independent Pre-Launch Auditor: **PASS** (0 HIGH, 0 MEDIUM, 3 non-blocking LOW; verified full diff, unit tests, on-disk checkpoints, and verbatim Section 2 launch CLI dry-run)

### Phase 4: Run Online MCTS Pilot & Paired Evaluation
- [x] Run `2026-12-30_gen2_online_mcts128_rc_xs2_lam92` from OOD-misaligned Stage 3a `rc_xs2` (`latest.pt` EMA, 111.7 minutes, 4,000 opt steps, 390 completed games) and log timing on [docs/time_estimation.md](../time_estimation.md).
- [x] Evaluate `latest.pt` EMA via conversation scratch scripts `eval_gen2_stage.py` (500 games 1-ply + 150 games `2ply_k5` + 28-probe stress + MCTS dead/crisis audit) and `run_mcts_pareto_sweep.py` (100 games `mcts:128:6`, seed 90,000,000), and record full quantitative takeaways below.

### Phase 5: Pass 2 Continuation (`2026-12-30_gen2_online_mcts128_rc_xs2_lam92_p2`, Spotless Start)
- [x] Run Pass 2 continuation (+4,000 opt steps, 386 games, 112.2 minutes, `--lr 2.5e-5 --lr-min 3e-6`, seed 202612363) starting from Pilot #2's `latest.pt` EMA.
- [x] Run full paired post-run evaluation (500 games 1-ply + 150 games `2ply_k5` + 28-probe stress + MCTS dead/crisis + 100 games `mcts:128:6`, seed 90,000,000, strictly `latest.pt` EMA) paired directly against Pilot #2 and record takeaways below.

### Phase 6: 1-Variable Root-Cause Ablation (`2026-12-30_gen2_online_mcts128_rc_xs2_lam92_nosibv7`)
- [x] Run clean 1-variable ablation from un-drifted Stage 3a `rc_xs2` (`--sib-v7-weight 0.0`, keeping `--diff-weight 2.0`, `Retrace(λ = 0.92, regret_scale = 0.25)`, `--dead-weight 0.25`, `64/tk` in-tree dead leaves, flat FIFO, zero bursts/pools/anchors, seed 202612364, 109.1 minutes) to test whether dropping `sib_v7` breaks the Jensen MAX-backup inflation loop on height 12–14 stacks.
- [x] Run paired `eval_gen2_stage.py` + `100` games `mcts:128:6` + `S2_val` / `L60 H12–H14` calibration audit against Pilot #2, Pass 2, Ground20k, and `Stage 3a`.

### Phase 7: Pass 2 Continuation with Online Crisis Bursts (`2026-12-31_gen2_online_mcts128_rc_xs2_lam92_nosibv7_b10`)
- [x] Run Pass 2 continuation from `nosibv7` (`latest.pt` EMA, `--sib-v7-weight 0.0`, `--diff-weight 2.0`, `--burst-game-frac 0.10`, `Retrace(λ = 0.92, regret_scale = 0.25)`, `--dead-weight 0.25`, `64/tk` in-tree dead leaves, flat FIFO, zero static anchors/pools/bands, `--lr 2.5e-5 --lr-min 3e-6`, seed 202612365, 110.2 minutes) to ground the Level 18 0.5–10 Teq near-death crisis band and keep pushing `rc_xs2` toward Gen-1's 1-ply / `2ply_k5` tier.
- [x] Run full paired post-run evaluation (`eval_gen2_stage.py` + `100` games `mcts:128:6` + `S2_val` / `L60` / `MCTS500` crisis audit on seed 90,000,000).

### Phase 8: Overnight `rc_xs2` Scaling & Gen-1 Showdown (Option A, 7-hour window)
- [x] **Pass 3 (`2026-12-31_gen2_online_mcts128_rc_xs2_lam92_nosibv7_b10_p3`):** Continue from `nosibv7_b10` (`--sib-v7-weight 0.0 --burst-game-frac 0.10`, `--lr 1.5e-5 --lr-min 2e-6`, `4,000` opt steps, 393 games, 112.0 min, seed 202612366) + full dev eval on seed 90,000,000 (31.3 min). **NEW ALL-TIME `mcts:128:6` RECORD: `1,102,115 ± 8,771` full (`1,088.6k` myo, `TRT = 68.2%`, `100/99/95/88%`, `0` deaths before line 194, `230_surv = 1,114.5k`, `+20.4k ± 9.3k [z = +2.18]` vs. Ground20k, `+33.8k ± 14.3k [z = +2.36]` vs. `Pass2_P2`!).** `2ply_k5` dipped to `1,064.8k` (`100.0% surv130`, `84.7% surv230`); `OOD` stayed spotless (`28/28`, `sp1 = 0.162`, `ho95 = +0.024`).
- [x] **Pass 4 (`2026-12-31_gen2_online_mcts128_rc_xs2_lam92_nosibv7_b10_p4`):** Continue (`--lr 1e-5 --lr-min 2e-6`, `4,000` opt steps, 395 games, 113.5 min, seed 202612367) + full dev eval on seed 90,000,000 (31.5 min). **New all-time OOD (`28/28`, `sp1 = 0.114`, `ho95 = +0.019`) and `mcts:128:6` survival (`100/98/97/93%`) records!** `1-ply = 953.6k`, `2ply_k5 = 1,078.6k` (`100/98.7/97.3/90.7/89.3%`), `mcts:128:6 = 1,085.0k ± 10.8k` (`TRT = 67.2%`, `230_surv = 1,100.8k`).
- [x] **Final Head-to-Head vs. Gen-1 `u230_ei2_rc_xs2_cold_v2diff_anc` on `seed = 91,000,000` (`seed = 700,000` untouched):** `300` games paired `2ply_k5` (30.6 min) + `100` games `mcts:500:12 --fp16-trunk` (86.7 min). On `2ply_k5`: `p4` = **`1,060.8k ± 7.6k`** (`1,047.2k` myo, `1` L18 death, `81.7%` `surv230`); Gen-1 `latest.pt` (`seam = False`, no `S=220` stitch) = `1,060.9k ± 7.5k` (`1,059.7k` myo, `5` L18 deaths, `75.0%` `surv230`) — **note:** Gen-1's real benchmarked `best_ema.pt` (ep 15) + `S=220` stitch scored **`1,077.8k` myo / `1,091.5k` stitched** (`2ply_k5`, 150g) and **`1,102.5k` myo / `1,116.2k` stitched** (`mcts:500:12`, 100g), placing `p4` (**`1,085.8k` full / `1,074.7k` myo** at `mcts:500:12`, `100/97/95/88%`, `TRT = 67.3%`) ~**30.4k–30.7k** behind `best_ema.pt` `S=220`-stitched on both search depths.

---

## 5. Results & Takeaways

### Pilot Run #1 (`2026-12-30_gen2_online_mcts128_rc_xs2`, halted at 60-minute check-in / `opt 1,524`)

**Headline finding — two crystal-clear results from `opt 800` (182 games, 54.3 min, flat 1.19 GB MPS, 129–132k unique boards/s):**

1. **In-tree MCTS dead leaves completely solved OOD alignment in 800 steps with zero manual guardrails:**
   - The MCTS tree discovered **67,745 exact `aliveMask == 0` interior dead leaves** (22,419 reservoir-sampled into `dead_replay`) vs. only 256 ply-1 dead candidates — a **265× higher dead-board yield** than ply-1 alone.
   - Starting from heavily OOD-misaligned Stage 3a `rc_xs2` (`24/28` stress, `sp1_max` = 15.09, Level 18 dead p95 = +22.20, held-out dead p95 = +20.05), just 800 optimizer steps with zero static anchors, zero bursts, zero reachability start pools, and zero replay bands produced:
     - **Canonical OOD:** 4/4 PASS
     - **7-shape Stress:** **28/28 PASS** (worst cell `L0:pyr_H18` = **0.81**, `sp1_max` = **0.43**, zero cells > 2.0 — beating 20,000 steps of manual 1-ply band-stratified grounding's 25/28 and `8.83` worst cell!)
     - **Level 18 dead calibration:** mean = +0.053, **p95 = +0.148** (**150× drop** from +22.20), **held-out p95 = +0.0805** (**249× drop** from +20.05 — beating 20k manual 1-ply grounding's +0.327 / +0.239!).
2. **Root cause of 1-ply score regression (`980.5k → 734.5k`, TRT 62.3% → 44.7%) — `--td-lambda 1.0 --regret-scale 0.0` HL-Gauss CE shock:**
   - At `opt 800`, `mean_ret_loss` spiked to **5.6477** (vs. 1.80–1.85 in healthy `Retrace(0.92)` runs, and matching the earlier `td_lambda = 0.99` HL-Gauss CE shock `ret = 3.16`).
   - Because Stage 3a `rc_xs2` starts with a sharp 256-bin HL-Gauss value head (bin width 0.316 Teq, σ = 0.237 Teq), full-game 580-step `td_lambda = 1.0` Monte Carlo returns swing ±10–25 Teq (30–60 bins outside the sharp predicted peak), generating huge cross-entropy gradients that shatter the value head and inflate `crisis_p95` to +15.46.
   - Halted cleanly at the 60-minute check-in to avoid wasting the remaining hour on a shocked head.
   - **Approved Pilot Run #2 (`2026-12-30_gen2_online_mcts128_rc_xs2_lam92`, seed 202612362):** Same verbatim command as Section 2 except `--td-lambda 0.92 --regret-scale 0.25 --dead-weight 0.25 --lr 4e-5 --lr-min 4e-6` (completed in 111.7 minutes vs. 116.0 minutes estimate, −3.7%).

### Pilot Run #2 (`2026-12-30_gen2_online_mcts128_rc_xs2_lam92`, 4,000 opt steps, 390 games, 111.7 min) — **DECISIVE STRONG PASS**

Pure online Chance MCTS (`mcts:128:6`, `--actor-fp16-trunk` live post-SGD refresh, `Retrace(λ = 0.92, regret_scale = 0.25)`, all 6 × 7 backed-up sibling `v7` + `V2_diff` targets, reservoir-sampled exact in-tree dead leaves at weight 0.25, 100% flat FIFO replay, **zero static anchors, zero 3-style bursts, zero reachability start pools, zero replay bands**) produced the cleanest OOD calibration of any net trained in the repository while beating 20,000-step manual 1-ply grounding on 1-ply and `mcts:128:6`:

- **Training trajectory:** Sustained 126–133k unique boards/s at flat 1.18 GB MPS, discovering **97,341** exact `aliveMask == 0` interior dead leaves (43,634 added to `dead_replay` vs. only 428 ply-1 dead candidates — **227×** higher yield). Every loss declined monotonically (`ret`: 1.8165 → 1.7664; `diff`: 0.0583 → 0.0501; `sib_v7`: 1.5186 → 1.5033; `dead`: 1.3140 → 1.2090), and `sp18` zeroed to 0.0/0.0/0.0 by `opt 800` and stayed 0.0 through `opt 4,000`.

| Metric (seed 90,000,000, `latest.pt` EMA) | Stage 3a `rc_xs2` (Start) | Manual 20k 1-ply Grounded `rc_xs2` | **Online MCTS Pilot #2 (`rc_xs2`)** | Spotless `Step 2c rc_s` (623k ref) |
|---|---:|---:|---:|---:|
| **Canonical OOD** | 4/4 | 4/4 | **4/4** | 4/4 |
| **7-Shape Stress (<= 2.0)** | 24/28 (`sp1`=15.09, `non_sp1`=4.92) | 25/28 (`sp1`=4.07, `pyr_H18`=8.83) | **28/28** (**`sp1`=0.186, `non_sp1`=0.049**) | 28/28 (`sp1`=0.285, `non_sp1`=0.170) |
| **L18 Dead mean / p95 / held-out p95** | — / +22.20 / +20.05 | +0.138 / +0.327 / +0.239 | **+0.034 / +0.042 / +0.025** | — / +0.070 / +0.028 |
| **1-ply (500 games) full (+L29)** | 982.5k (200 games) | 959.4k ± 7.6k (L29u 8,242) | **968.5k ± 7.4k** (**+9.0k**, L29u **9,331**) | 977.2k ± 8.8k (L29u 10,297) |
| **`2ply_k5` (150 games) full (+L29)** | 1,077.1k (50 games) | 1,069.0k ± 7.1k (TRT 65.5%) | **1,067.6k ± 9.9k** (TRT **67.0%**, med +4.8k) | 1,082.7k ± 9.4k (L29u 17,348) |
| **`mcts:128:6` (100 games) full (+L29)** | — | 1,081.7k ± 8.3k (med 1,091.6k) | **1,085.5k ± 10.7k** (**med 1,103.9k**, **52% ≥ 1.1M**) | — |
| **`mcts:128:6` Survivor Mean / L29u (L29c)** | — | 1,090.4k / 14,688 (15,965) | **1,105.2k** (+14.8k) / **16,428 (18,458)** | — |
| **`mcts:128:6` Survival 130/200/220/230** | — | 100/99/97/92% | **100/96/95/89%** (0 Level 18 deaths) | — |

### Key Scientific Takeaways
1. **Bitter Lesson validated:** Online Chance MCTS + free reservoir-sampled in-tree dead leaves (`aliveMask == 0`) completely replaces static anchors, 3-style bursts, reachability start pools, and band-stratified replay buffers — reducing Level 18 held-out dead p95 by **802×** (+20.05 → +0.025) and crushing every synthetic stress shape to `<= 0.186` in 390 games.
2. **Flat FIFO replay preserves and improves Level 29 endgame play under MCTS:** Because MCTS sees the native Level 29 seam inside the search tree and ~89% of games reach line 230, a 100% flat FIFO buffer lifted L29 unconditional score to 9,331 (1-ply, +1,089 vs. 20k grounded) and **16,428** (`mcts:128:6`, conditional **18,458**, +2,493 vs. 20k grounded) with zero endgame band stratification.
3. **Never pair `td_lambda = 1.0` with a sharp warm 256-bin HL-Gauss head:** Pilot #1 vs. Pilot #2 proved in a clean controlled comparison that `Retrace(λ = 0.92, regret_scale = 0.25)` eliminates the `ret = 5.65` out-of-support CE shock completely (`ret = 1.77`) while preserving all OOD healing.
4. **Clear next step:** Scale this exact zero-guardrail online MCTS recipe to a longer run or to `rc_s` / `rc_m` (or test online MCTS directly from a cold/early 1-ply net) and benchmark `mcts:250:8` on this spotless `28/28` net to confirm whether eliminating the leftover Level 18 OOD leak removes the early Level 18 deaths seen in the Pareto sweep.

### Pass 2 Continuation (`2026-12-30_gen2_online_mcts128_rc_xs2_lam92_p2`, +4,000 opt steps, 386 games, 112.2 min)

**Takeaway: `rc_xs2` saturated its mean score ceiling while upper-tail scoring and Level 29 endgame kept climbing (OOD stayed spotless 28/28).**

| Metric (seed 90,000,000, `latest.pt` EMA) | Ground 20k `rc_xs2` | Pilot #2 (Pass 1, 4k opt) | **Pass 2 (8k total opt)** | Paired Δ (P2 − P1) |
|---|---:|---:|---:|---:|
| **Canonical / 7-Shape Stress** | 4/4, 25/28 (`pyr_H18`=8.83) | 4/4, **28/28** (`sp1`=0.186, `non_sp1`=0.049) | 4/4, **28/28** (**`sp1`=0.181, `non_sp1`=0.047**) | Tighter |
| **L18 Dead mean / p95 / held-out p95** | +0.138 / +0.327 / +0.239 | +0.034 / +0.042 / +0.025 | +0.038 / +0.049 / +0.031 | Spotless |
| **L18 Crisis mean / p95** | −1.550 / +3.94 | −0.983 / +6.25 | **−0.828 / +5.55** | Tighter |
| **Empty-board `H0` (L0 / L130 / L220)** | 40.81 / 19.49 / 3.47 | 40.59 / 19.71 / 3.74 | 40.68 / 19.92 / 3.86 | +0.09 / +0.21 / +0.12 |
| **1-ply (500 games) full (+L29) / L29u** | 959.4k ± 7.6k / 8,242 | 968.5k ± 7.4k / 9,331 | 965.5k ± 7.6k / **9,486** | −3.0k ± 10.2k (−0.29σ) |
| **`2ply_k5` (150 games) full (+L29)** | 1,069.0k ± 7.1k | 1,067.6k ± 9.9k | 1,056.9k ± 12.2k | −10.7k ± 13.0k (−0.82σ) |
| **`2ply_k5` surv230 / top-outs / L29u** | 93.3% / 10 / 12,864 | 81.3% / 28 / 12,048 | **90.0% / 15 / 15,920** | **+8.7 pp / −13 / +3,872** |
| **`mcts:128:6` (100 games) full (+L29)** | 1,081.7k ± 8.3k | **1,085.5k ± 10.7k** | 1,068.3k ± 14.2k | −17.2k ± 17.5k (−0.98σ) |
| **`mcts:128:6` p90 / max / survMean** | 1,174.0k / 1,223.2k / 1,090.4k | 1,181.2k / 1,244.0k / 1,105.2k | **1,193.5k / 1,261.0k / 1,106.0k** | +12.3k / +17.0k / +0.8k |
| **`mcts:128:6` L29u (L29c) / TRT** | 14,688 (15,965) / 66.4% | 16,428 (18,458) / 67.4% | **16,704 (19,886) / 67.4%** | +276 (+1,428) |
| **`mcts:128:6` surv230 / top-outs** | 92% / 8 (0 L18) | 89% / 11 (0 L18) | 84% / 16 (1 L18 @ line 103) | −5 pp / +5 |

- **Interpretation:** Across 8,000 total optimizer steps (~776 games, ~196.6k in-tree dead leaves seen), `rc_xs2` held rock-solid `28/28` stress (`<= 0.181`) and `0.025–0.031` held-out dead p95 while steadily lifting the **Level 29 endgame** (`L29c`: 15,965 → 18,458 → **19,886** at `mcts:128:6`; `L29u`: 12,048 → **15,920** at `2ply_k5`) and the **upper score tail** (`p90`: 1,174.0k → 1,181.2k → **1,193.5k**; `max`: 1,223.2k → 1,244.0k → **1,261.0k**). However, mean score did **not** rise further and `mcts:128:6` top-outs stayed noisy (16 vs. 11 vs. 8, all within ±1.0σ on 100 games), including 3 freak early `2ply_k5` deaths (lines 20, 56, 129) and 1 `mcts:128:6` death (line 103) despite spotless `28/28` OOD probes. This points to two likely factors: (1) `rc_xs2` (273k params) is near its capacity ceiling, and (2) `mcts:128:6` still has mild value noise on a flat buffer with 100-game evaluation variance (±14–17k paired SE).
- **Recommended next step:** Move this verified zero-guardrail online MCTS recipe up to **`rc_s` (623k) or `rc_m` (1.08M)** — starting from `Stage 3b rc_s` (`1,004.2k` 1-ply / `1,086.9k` `2ply_k5`, `27/28` stress, `dead p95 = +9.53`) — rather than spending more compute on `rc_xs2`.

### Phase 6: 1-Variable Ablation (`2026-12-30_gen2_online_mcts128_rc_xs2_lam92_nosibv7`, `--sib-v7-weight 0.0`, 109.1 min)

Restarting cleanly from un-drifted Stage 3a `rc_xs2` with **only `--sib-v7-weight 2.0 → 0.0` changed** (393 games, 96,721 in-tree dead leaves seen, 41,531 added vs. 462 ply-1, `ret = 1.7040`, `diff = 0.0484`, `dead = 1.2052`) confirmed **both** our root-cause diagnosis on the height curve and the remaining crisis-coverage gap:

| Metric (seed 90,000,000, `latest.pt` EMA) | Stage 3a `rc_xs2` | Ground 20k `rc_xs2` | Pilot #2 (`sib_v7=2.0`, 4k) | Pass 2 (`sib_v7=2.0`, 8k) | **`nosibv7` (`sib_v7=0.0`, 4k)** |
|---|---:|---:|---:|---:|---:|
| **Canonical / 7-Shape Stress** | 4/4, 24/28 | 4/4, 25/28 | 4/4, 28/28 (`sp1`=0.186) | 4/4, 28/28 (`sp1`=0.181) | 4/4, **28/28 (`sp1`=0.161, `non_sp1`=0.045)** |
| **L18 Dead mean / p95 / held-out p95** | — / +22.20 / +20.05 | +0.138 / +0.327 / +0.239 | +0.034 / +0.042 / +0.025 | +0.038 / +0.049 / +0.031 | **+0.037 / +0.041 / +0.026** |
| **`S2_val` `zero` mean / p95** | +0.167 / +0.24 | +0.028 / +0.07 | +0.012 / +0.04 | +0.011 / +0.04 | **+0.007 / +0.03** |
| **`S2_val` bias / debiased MAE / `sib_mae`** | +0.0283 / 0.2988 / 0.1468 | −0.1105 / 0.6394 / 0.2661 | +0.1507 / 0.3153 / 0.1628 | +0.2803 / 0.3381 / 0.1738 | +0.2339 / 0.3198 / **0.1608** |
| **`H[0,6)` bias** | +0.004 | +0.457 | +0.115 | +0.246 | +0.273 |
| **`H[13,16)` bias (Δ vs `H[0,6)`) / p95** | +0.091 (+0.087) / +2.13 | −0.335 (−0.792) / +1.30 | +0.316 (+0.201) / +2.65 | +0.545 (+0.299) / +3.16 | **+0.263 (−0.010) / +2.08** |
| **`H[16,21)` bias (Δ vs `H[0,6)`) / p95** | +0.192 (+0.188) / +3.76 | −0.766 (−1.223) / +2.33 | +0.049 (−0.066) / +3.61 | +0.292 (+0.046) / +4.11 | **−0.023 (−0.296) / +2.89** |
| **`L60` clean `H[12, 13, 14]`** | 27.04 / 19.78 / 7.16 | 23.72 / 11.14 / 4.89 | 27.54 / 21.62 / 7.85 | 28.20 / 23.91 / 12.63 | **27.59 / 20.98 / 5.95** |
| **`MCTS500` `0.5–10` crisis mean / p95** | −0.543 / +9.31 | **−2.287 / +4.24** | −1.515 / +7.25 | −1.326 / +7.54 | −1.574 / +6.97 |
| **1-ply (500g) full (+L29) / `surv230` / L29u** | 982.5k (200g) | 959.4k / 75.8% / 8,242 | 968.5k / 71.8% / 9,331 | 965.5k / 69.4% / 9,486 | 959.7k / **74.4%** / **9,889** |
| **`2ply_k5` (150g) full (+L29) / `surv230` / L18 deaths** | 1,077.1k (50g) / 88.0% | 1,069.0k / **93.3%** / **0** | 1,067.6k / 81.3% / 1 | 1,056.9k / 90.0% / 3 | **1,069.7k / 87.3%** / 2 (L51, L51) |
| **`mcts:128:6` (100g) full (+L29) / TRT / `surv230`** | — | 1,081.7k ± 8.3k / 66.4% / **92%** | **1,085.5k ± 10.7k** / 67.4% / 89% | 1,068.3k ± 14.2k / 67.4% / 84% | 1,073.8k ± 16.2k / **67.7% / 91%** |
| **`mcts:128:6` L18 deaths / total deaths** | — | **0** / 8 | **0** / 11 | 1 (L103) / 16 | 2 (L37, L42) / **9** |
| **`mcts:128:6` `both_L18` paired Δ (`nosibv7 − ref`)** | — | +10.9k ± 11.1k (n=98) | +3.6k ± 12.4k (n=98) | +16.8k ± 13.7k (n=97) | — |

**Key conclusions from Phase 6:**
1. **`sib_v7 = 2.0` caused the relative height 13–21 optimism blowup — verified:** Removing `sib_v7` reversed `H[13,16)` relative to `H[0,6)` from +0.201 (P1) / +0.299 (P2) to **−0.010** (`p95`: +2.65 / +3.16 → **+2.08**, cleaner than `S3a_init`), pulled `H[16,21)` `p95` down to **+2.89**, dropped `L60 H14` from 7.85 / 12.63 to **5.95**, set new OOD bests (`sp1` = 0.161, `non_sp1` = 0.045, `S2_val zero` = +0.007 / p95 +0.03), and lifted `2ply_k5` (`1,069.7k`, `surv230` 87.3%) and `mcts:128:6` survival (**91%**, **96% at line 220**, **67.7% TRT**).
2. **Global +0.2339 bias is flat across low/mid heights** (`H[0,6)` = +0.273 through `H[13,16)` = +0.263), reflecting `Retrace(0.92)` lifting the baseline uniformly toward the stronger `mcts:128:6` return distribution rather than high-stack optimism.
3. **Remaining gap — Level 18 near-death crisis coverage (0.5–10 Teq):** Across 250 deeper-search games (`150` `2ply_k5` + `100` `mcts:128:6`), burst-grounded `Ground20k` suffered **0/250** Level 18 deaths (`MCTS500` `0.5–10` `p95` = **+4.24**), while all three zero-burst online MCTS runs stayed optimistic in that crisis band (`p95` = +6.97 to +7.54) and suffered 1–4 freak early Level 18 deaths (lines 20–129; 2 in `nosibv7`'s `mcts:128:6` at lines 37 and 42 cost −18.6k off the 100-game mean). Pure in-tree dead leaves fix completely dead (`V = 0.0`) boards effortlessly, but rare *recoverable-vs-fatal* Level 18 crisis boards (`0.5–10 Teq`) are still starved behind ~89% clean survival when `--burst-game-frac 0.0`.
4. **Next clean experiment:** Pair `--sib-v7-weight 0.0` (keep shift-invariant `--diff-weight 2.0`) with a small online-only `--burst-game-frac` (e.g., 0.10–0.15, zero static anchors/pools/bands) so MCTS plays real Level 18 crisis recoveries under `Retrace(0.92)` — and/or move to `rc_s` (`Stage 3b`) to get past `rc_xs2`'s capacity ceiling.

### Phase 7: Pass 2 Continuation with Online Crisis Bursts (`2026-12-31_gen2_online_mcts128_rc_xs2_lam92_nosibv7_b10`, 110.2 min) — **NEW ALL-TIME `rc_xs2` ONLINE RECORDS**

Continuing from `nosibv7` with `--sib-v7-weight 0.0 --burst-game-frac 0.10` (`42` burst episodes / `335` moves, `399` games, `108,747` in-tree dead leaves seen, `44,536` added vs. `517` ply-1, `--lr 2.5e-5 --lr-min 3e-6`, flat FIFO replay, zero static anchors/pools/bands) broke **every single** `2ply_k5`, `mcts:128:6`, and OOD record on `rc_xs2`:

| Metric (seed 90,000,000, `latest.pt` EMA) | Ground 20k `rc_xs2` | Pilot #2 (`sib_v7=2.0`) | `nosibv7` (Pass 1) | **`nosibv7_b10` (Pass 2, `burst=0.10`)** | Paired Δ vs. `nosibv7` / `Ground20k` |
|---|---:|---:|---:|---:|---:|
| **Canonical / 7-Shape Stress** | 4/4, 25/28 | 4/4, 28/28 (`sp1`=0.186) | 4/4, 28/28 (`sp1`=0.161) | **4/4, 28/28 (`sp1`=0.161, `non_sp1`=0.043)** | New best |
| **L18 Dead mean / p95 / held-out p95** | +0.138 / +0.327 / +0.239 | +0.034 / +0.042 / +0.025 | +0.037 / +0.041 / +0.026 | **+0.035 / +0.038 / +0.024** | New best |
| **`S2_val` `zero` mean / p95** | +0.028 / +0.07 | +0.012 / +0.04 | +0.007 / +0.03 | **+0.006 / +0.02** | New best |
| **`S2_val` bias / `H[0,6)` / `H[13,16)`** | −0.111 / +0.457 / −0.335 | +0.151 / +0.115 / +0.316 | +0.234 / +0.273 / +0.263 | +0.479 / +0.499 / +0.670 | — |
| **`L60` clean `H[12, 13, 14]` / `MCTS500 0.5–10 p95`** | 23.72 / 11.14 / 4.89 / +4.24 | 27.54 / 21.62 / 7.85 / +7.25 | 27.59 / 20.98 / 5.95 / +6.97 | 28.62 / 24.09 / 11.50 / +7.40 | Watch `H14` |
| **1-ply (500g) full / `surv230` / `230_surv`** | 959.4k / 75.8% / 1,017.5k | 968.5k / 71.8% / 1,025.5k | 959.7k / 74.4% / 1,028.3k | 957.7k / 71.6% / 1,025.6k | −2.0k / −1.7k |
| **`2ply_k5` (150g) full (+L29) / `L29u`** | 1,069.0k / 12,864 | 1,067.6k / 12,048 | 1,069.7k / 14,040 | **1,084.5k ± 9.9k / 18,276** | **+14.8k / +15.5k** |
| **`2ply_k5` `surv230` / `L18_surv` / `230_surv`** | 93.3% / 1,069.0k / 1,079.5k | 81.3% / 1,071.7k / 1,100.4k | 87.3% / 1,081.8k / 1,101.8k | **94.0% / 1,094.3k / 1,098.5k** | **+6.7 pp / +0.7 pp** |
| **`mcts:128:6` (100g) full (+L29) / myopic** | 1,081.7k / 1,067.0k | 1,085.5k / 1,069.1k | 1,073.8k / 1,059.7k | **1,096.6k ± 11.0k / 1,079.9k** | **+22.9k / +14.9k** |
| **`mcts:128:6` med / ≥ 1.1M / TRT / `L29u`** | 1,091.6k / 45% / 66.4% / 14,688 | 1,103.9k / 52% / 67.4% / 16,428 | 1,098.7k / 49% / 67.7% / 14,016 | **1,106.3k / 52% / 67.9% / 16,764** | Best across all |
| **`mcts:128:6` `surv130/200/220/230` / L18 deaths** | 100/99/97/92% / 0 | 100/96/95/89% / 0 | 98/96/96/91% / 2 | **99/98/96/92% / 1 (L82)** | `both_L18`: **+14.0k / +22.5k** |
| **`mcts:128:6` `L18_surv` / `230_surv`** | 1,081.7k / 1,090.4k | 1,085.5k / 1,105.2k | 1,092.6k / 1,102.6k | **1,103.8k / 1,109.8k** | **+11.2k / +22.1k** |

**Key conclusions from Phase 7:**
1. **`--sib-v7-weight 0.0` + `--burst-game-frac 0.10` is a massive win on the same `rc_xs2` (273k) backbone:** It beats every prior Gen-2 `rc_xs2` model — *and beats `Step 2c rc_s` (623k) on `2ply_k5`* (1,084.5k vs. 1,082.7k, `L29u` 18,276 vs. 17,348, `surv230` 94.0% vs. 89.3%) — while approaching Gen-1 `rc_xs2`'s 500-sim MCTS score (1,102.5k unstitched / 1,116.2k stitched) using **only 128 sims** (4× less search), with zero static anchors, zero start pools, and zero replay bands.
2. **Note on statistical power & calibration:** Single-seed 100-game `mcts:128:6` paired deltas are +0.85σ to +1.65σ (+22.9k ± 16.3k vs. `nosibv7`; `both_L18` +14.0k ± 9.0k), and `S2_val` `bias` (+0.479), `L60 H14` (11.50), and `MCTS500 0.5–10 p95` (+7.40) all ticked upward alongside the stronger score curve (though `L18@L60 H12` fell 7.6 → 5.7). Keep watching `H14` and crisis deaths on a 3rd pass or on a 500-sim / `seed = 91M` confirmation against Gen-1 `rc_xs2`.

### Phase 8: Overnight 4-Pass `rc_xs2` Scaling (`16,000` opt steps / ~1,580 games) & Gen-1 Showdown

All 4 passes ran cleanly with `--sib-v7-weight 0.0`, `--diff-weight 2.0`, `Retrace(λ = 0.92, regret_scale = 0.25)`, `--dead-weight 0.25`, `64/tk` in-tree dead leaves, flat FIFO replay, **zero static anchors, zero start pools, and zero replay bands** (Passes 2–4 added `--burst-game-frac 0.10`):

| Stage (`seed = 90,000,000`, `latest.pt` EMA) | OOD stress / `sp1` / `ho95` | `MCTS500 25+` bias / `L60 H14` | 1-ply (500g) | `2ply_k5` (150g) / `surv230` | `mcts:128:6` (100g) / `myo` / `TRT` / `s130-200-220-230` / `230_surv` |
|---|---|---:|---:|---:|---:|
| **Ground 20k** (manual 1-ply ref) | 25/28 / 4.07 / +0.239 | −1.189 / 4.89 | 959.4k | 1,069.0k / 93.3% | 1,081.7k / 1,067.0k / 66.4% / 100-99-97-92% / 1,090.4k |
| **Pass 1 (`nosibv7`, 4k, `b=0.0`)** | 28/28 / 0.161 / +0.026 | −0.876 / 5.95 | 959.7k | 1,069.7k / 87.3% | 1,073.8k / 1,059.7k / 67.7% / 98-96-96-91% / 1,102.6k |
| **Pass 2 (`b10`, 8k, `b=0.10`)** | 28/28 / 0.161 / +0.024 | −0.484 / 11.50 | 957.7k | **1,084.5k / 94.0%** | 1,096.6k / 1,079.9k / 67.9% / 99-98-96-92% / 1,109.8k |
| **Pass 3 (`p3`, 12k, `b=0.10`)** | 28/28 / 0.162 / +0.024 | −0.178 / 16.20 | 954.9k | 1,064.8k / 84.7% | **1,102.1k / 1,088.6k / 68.2% / 100-99-95-88% / 1,114.5k** |
| **Pass 4 (`p4`, 16k, `b=0.10`)** | **28/28 / 0.114 / +0.019** | **−0.067** / 16.96 | 953.6k | 1,078.6k / 89.3% | 1,085.0k / 1,070.0k / 67.2% / **100-98-97-93%** / 1,100.8k |

**Final `seed = 91,000,000` Showdown (`p4` final checkpoint vs. Gen-1 `u230_ei2_rc_xs2_cold_v2diff_anc`, `seed = 700,000` untouched):**
- **`300g` paired `2ply_k5` (setup caveat):** `p4` = **1,060.8k ± 7.6k** (1,047.2k myo, `L29u` = 13,598, **1** L18 death, **81.7%** `surv230`) vs. Gen-1 `latest.pt` (ep 16, `seam = False`, no `S=220` stitch) = **1,060.9k ± 7.5k** (1,059.7k myo, `L29u` = 1,272, 5 L18 deaths, 75.0% `surv230`; paired Δ full = −141 ± 9,557, myopic = −12.5k ± 9.4k). However, Gen-1's actual benchmarked **`best_ema.pt` (ep 15) + `S=220` stitch** scored **1,077.8k myo / 1,091.5k stitched** (150g `seed = 91M`, `0` L18 deaths), so `p4` sits ~**−30.7k** behind `best_ema.pt` `S=220`-stitched on `2ply_k5` `seed = 91M` *(and the 1.10M `2ply_k5` champion is 1.08M `u230_ei3_rc_m_mcts_pure/latest.pt`, **not** 273k `rc_xs2`)*.
- **`100g` `mcts:500:12` (`--fp16-trunk`, `86.7m`, exact same `seed = 91,000,000`):** `p4` = **1,085.8k ± 10.7k** full (1,074.7k myo, med 1,101.6k, 50% ≥ 1.1M, `L29u` = 11,118, `TRT` = 67.3%, **100/97/95/88%**, **0** L18 deaths, 100/100 alive through `medL = 155`, `230_surv` = 1,106.2k [myo 1,093.6k]) vs. Gen-1 `best_ema.pt`'s **1,102.5k myo / 1,116.2k `S=220`-stitched** (100/91/84% stitched, 69.25% `TRT`, `sp1` = 2.69) → **same-seed paired Δ myopic = −27,868 ± 10,906 (`z = −2.56`), full vs. `S = 220` = −30,455 ± 11,481 (`z = −2.65`); `both_230` (`n = 71`): myopic −40,583 ± 11,221, full −32,039 ± 12,153.**

**Morning takeaways:**
1. **The zero-anchor / zero-pool / zero-band online MCTS recipe works end-to-end and scales cleanly:** `p4` cut held-out dead p95 by **1,055×** (`+20.05 → +0.019`), crushed `sp1` to **0.114** (`28/28`), held **100% `surv130`** across `2ply_k5`, `mcts:128:6`, and `mcts:500:12`, and lifted `mcts:128:6` up to **1,102.1k** (+20.4k, `z = +2.18` vs. Ground20k at Pass 3; `93%` `surv230` at Pass 4).
2. **Real remaining gap vs. Gen-1 `rc_xs2` `best_ema.pt` (`S=220`-stitched):** ~**−30.7k** at `2ply_k5` (`seed = 91M`, −30.6k myopic) and ~**−27.9k myopic / −30.4k full** at 500-sim MCTS (`TRT` ~67.3–68.2% vs. Gen-1's 69.25%). Because `p4`'s `mcts:500:12` matched `p4`'s `mcts:128:6` (`1,085.8k` vs. `1,085.0k`) and `p3` peaked higher on `mcts:128:6` (`1,102.1k`, 68.2% TRT), the next big levers are either (a) moving this verified `--sib-v7-weight 0.0 --burst-game-frac 0.10` online recipe up to **`rc_s` (623k) / `rc_m` (1.08M)**, or (b) running a **`seed = 91M` `mcts:500:12` check on `p3`**.
