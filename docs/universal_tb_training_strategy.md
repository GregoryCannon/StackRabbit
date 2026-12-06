# Universal Tablebase & Neural Network Training Strategy (`NB` & `NNB`)

This document defines the **single standard training strategy** for all stationary 20-row Nintendo Entertainment System Tetris tablebase (`TB`) and neural network (`NN`) projects — covering both **Next-Box (`NB`)** and **No-Next-Box (`NNB`)**, all levels (Level 18, Level 19, and future levels), and all discount factors (`γ`).

It replaces earlier ad-hoc per-step bridges and shortcut recipes after the lessons documented in [postmortem_step_5_3e_g980.md](postmortem_step_5_3e_g980.md). For the underlying solver and data-hygiene invariants, read alongside **Section 0** of [tetris_20row_tablebase_plan.md](tetris_20row_tablebase_plan.md).

---

## 1. Glossary

| Term | Plain-English Definition |
|---|---|
| **Tablebase (`TB`)** | Lookup table storing exact solved continuation values (`V`) for millions of common 20-row board states (typically `15M` pure `visits >= 2` states). |
| **Neural Network (`NN`)** | Compact `v3` (`335` input features) `256×64` network distilled from a `TB` to score boards *outside* the `TB`. |
| **Next-Box (`NB`) & No-Next-Box (`NNB`)** | Our two game modes: `NB` sees the next piece preview and solves live 18-frame reaction time (`RT`) via `solve_rt_20row`; `NNB` plays without next-piece preview via `solve_20row --play-mode=nnb`. |
| **Reaction Time (`RT`)** | 18-frame human reaction delay simulated in live `NB` play (`solve_rt_20row`). |
| **Discount Factor (`γ`)** | Per-line discount factor governing aggression vs. survival (higher `γ` raises equilibrium value `E[V(0)]` and favors survival). |
| **Boundary `NN` & Safety Margin (`m`)** | Out-of-TB exits inside a solver are scored as `max(0, V_NN − m)`. The margin `m` guards against positive `NN` estimation errors causing spires or premature exits. |
| **Mean Absolute Error (`MAE`) & Tail `p95` / `p99`** | `MAE` is average `NN` error on held-out boards; `Messy p95` and `Messy p99` are the 95th and 99th percentile *signed* positive errors (`pred − target`) on messy (`holes > 0` or `H > 8`) boards. |
| **Out-of-TB Teacher Fraction (`--out-of-tb-frac`)** | Gradient weight given to pure-Bellman out-of-TB teacher decisions relative to clean on-policy decisions during `NN` training. |
| **Out-of-Distribution (`OOD`) Probes** | Sanity checks measuring `V_NN` on synthetic tall/dead stacks (`H = 12, 14, 16`) to confirm values decrease monotonically toward zero. |
| **Soft Monte Carlo (`Soft-MC`) `z` & `steps`** | Post-solve 4,000-game check verifying solver self-consistency (`z <= 3.5`) and healthy in-TB run length (`steps` has not collapsed). |
| **Universal Base Convergence (U1)** | First stage of the universal pipeline: monotonic same-regime `TB ↔ NN` convergence starting from hard `V_out = 0` and climbing from below. Spell out in prose; use `U1` only where conciseness is needed (dense tables, step tags). |
| **Universal Out-of-TB Curriculum (U2)** | Second stage of the universal pipeline: full 8-step, 3-round pure-Bellman out-of-TB teacher curriculum, calibration polish, and final `TB` re-solve + matched polish. Spell out in prose; use `U2` only where conciseness is needed (dense tables, step tags like `U2 Step 2`). |

---

## 2. Three Non-Negotiable Principles

> **Operating Mantra:** Don't try to be fancy, don't try to outsmart the process, and don't try to skip steps. Every time we improvised a clever shortcut or cross-regime bridge to shave minutes off a cloud run, we lost hours instead. Run the exact pipeline below end-to-end, cleanly and boringly, every time.

1. **Strict Regime Isolation (`(mode, level, γ)`):**
   - Never pass a `TB`, `NN`, or digout teacher trained for a *different* `(mode, level, γ)` into any solver or trainer.
   - **Retired permanently:** `0-frame → RT` boundary handoffs, cross-`γ` boundaries (e.g., `γ = 0.985 → 0.980`), `--init-scale`, cross-`γ` `--guide-nn`, and resuming a training curriculum midway from another regime's checkpoints.
   - **Only allowed cross-`γ` reuse:** an unlabeled board state set (`.states.bin`) from the same `(mode, level)`, because board keys carry no `V` and no `γ`.
2. **One Network Architecture & Loss Everywhere:**
   - Always train **`v3 256×64`** (`--feature-version=3 --h1=256 --h2=64`) using value-focused Huber + mild ranking:
     ```text
     --val-weight=3.0 --child-val-weight=3.0 --rank-weight=1.5 --huber-delta=0.25
     --max-decisions=1000000 --val-decisions=15000
     ```
   - Leave `--danger-frac` at the unified built-in default (0.15 for both NB and NNB) unless an OOD probe fails monotonicity (in which case raise `--danger-eps=0.50`).
   - **Cold-start by default; warm-start (`--init-nn`) only when quality requires it:**
     - **Train cold (no `--init-nn`)** for every standalone symmetric distillation — including **all** Universal Base Convergence rounds (`R1`, `R2`, `R3`, ...), the first round of any new teacher curriculum (U2 Step 2), any feature or architecture change, and any transition across a state-set refresh or hard-to-soft boundary change. Size cold runs for full convergence (for `h1 >= 256`, at least 1.0M decisions and 40–50 epochs).
     - **Warm-start (`--init-nn`) only when the new loss needs prior learned features to converge cleanly or retain a skill:** (1) asymmetric / tilted losses (`--overest-weight > 1`, e.g., LCB solver boundaries) from a converged symmetric checkpoint on the same TB so hidden layers learn unbiased board representations before tilting tails downward; and (2) multi-stage curriculum continuation & low-weight calibration polish (U2 Steps 4, 6, 7, 8a, 8d) from the preceding stage's checkpoint when lowering learning rate or auxiliary teacher weight (`--out-of-tb-frac` 0.30 → 0.05/0.10) so clean-value re-calibration preserves previously learned out-of-TB skills.
     - **Never inherit or guide from an OOD-failing net:** never pass a net that failed its OOD gate as `--init-nn` or `--guide-nn`. If a prior symmetric net failed OOD (e.g., noisy `V_out = 0` Round 1), guide the next round's rollouts with that round's clean-OOD solver boundary net (or omit `--guide-nn`).
   - **Retired permanently:** `v2`, `128×64` solver shortcuts, and legacy `vw=1, rw=4, delta=0.50` 30-epoch runs.
3. **Always Run the Full End-to-End Curriculum:**
   - Every production `TB + NN` runs the complete **Universal Out-of-TB Curriculum** (3-round digout + calibration polish) from start to finish on its own converged `TB`. Never patch together half-finished checkpoints or borrow intermediate teachers from another run.

---

## 3. The Universal Pipeline

Every stationary training task — whether `NB` or `NNB`, changing `γ`, upgrading a boundary, or starting a brand-new level — uses this exact pipeline (**Universal Base Convergence (U1)** → **Universal Out-of-TB Curriculum (U2)**):

### Universal Base Convergence (U1) — Monotonic Same-Regime `TB` Convergence
*(Skip straight to **Universal Out-of-TB Curriculum** if you already have a converged `TB` and clean `NN` at this exact `(mode, level, γ)` — e.g., Steps `5.3c` and `5.3d`.)*

- **State Set Setup:**
  - If a `15M` pure `visits >= 2` `.states.bin` already exists for this `(mode, level)`, reuse it directly.
  - For a brand-new level/mode with no `.states.bin`, start at `5M` pure `visits >= 2` states via `generate_20row`, refresh with `--merge-mode=compete` between rounds, and scale to `15M` via `--merge-mode=pin` (`< 94M` raw uniques/pass) once converged.
- **Round 1 — Clean Hard-Boundary Seed (`V_out = 0`):**
  1. Solve directly in the target regime (`solve_rt_20row` for `NB`, `solve_20row --play-mode=nnb` for `NNB`) with **no `--boundary-nn`** (`V_out = 0`).
     - Zero `NN` evaluations (fast), zero spire risk, zero boundary cash-out risk.
  2. Distill clean `NN_1` (`v3 256×64`, cold `50 ep`, `lr = 2e-3 → 5e-5`, standard loss, no digout teacher yet, no `--guide-nn`).
- **Round `k >= 2` — Monotone Climb From Below:**
  1. Solve `TB_k` in the exact same regime using `--init = TB_{k-1}` and `--boundary-nn = NN_{k-1}` with safety margin:
     ```text
     m = max(ceil(3.0 * valMAE, 0.01), ceil(Messy_p95, 0.01))
     ```
  2. Distill clean `NN_k` (`v3` 256×64, **cold** 50 ep, `lr = 2e-3 → 5e-5`, standard loss, `--guide-nn` = prior round's clean-OOD net — or omit `--guide-nn` if none passed OOD).
- **Universal Base Convergence Stopping Rule:** Stop Universal Base Convergence once `|E_k − E_{k-1}| <= 0.15`.
  - Because `0 < E_1 < E_2 < ... → E*` climbs monotonically from below, `E_bound − m <= E_target` holds **automatically by construction** on every round, eliminating premature boundary exits and `0-frame → RT` reachability cliffs.

### Universal Out-of-TB Curriculum (U2) — Full 3-Round Pure-Bellman Teacher + Final Re-Solve
Starting from the converged `TB` and its clean baseline `NN_0` (same exact `(mode, level, γ)`), run all 8 steps end-to-end (never resuming midway from another regime). All training steps below use `--feature-version=3 --h1=256 --h2=64 --max-decisions=1000000 --val-decisions=15000 --val-weight=3.0 --child-val-weight=3.0 --rank-weight=1.5 --huber-delta=0.25 --out-of-tb-rank-source=bellman --out-of-tb-val-mod=12`:

| Step | Tool & Inputs | Exact Schedule / Settings | Purpose |
|---|---|---|---|
| **1. R1 Harvest (`T1`)** | `harvest_out_of_tb_teacher_20row` (`TB + NN_0`) | `12k` decisions, `seed = 60M`, `--tier2-ply3-k2=3`, `--out-margin=0.10` | Collects out-of-TB boards and labels exact 2–3 ply pure-Bellman values & moves. |
| **2. R1 Train (`NN_1`)** | **Cold** `train_nn_20row` (`--guide-nn=NN_0`, no `--init-nn`) | `40 ep`, `lr = 2e-3 → 1e-4`, `T1`, **`--out-of-tb-frac=0.30`** | Cold start wires hidden units cleanly into `v3` surface/hole/reach features; high `--out-of-tb-frac` builds strong out-of-TB skill. |
| **3. R2 Harvest (`T2`)** | `harvest_out_of_tb_teacher_20row` (`TB + NN_1`) | `12k` decisions, **disjoint `seed = 61M`** | Stronger `NN_1` leaves yield much more accurate out-of-TB teacher targets. |
| **4. R2 Train (`NN_2`)** | **Warm** `train_nn_20row` (`--init-nn=NN_1`, `--guide-nn=NN_1`) | `25 ep`, `lr = 8e-4 → 4e-5`, `T2`, **`--out-of-tb-frac=0.30`** | Deepens out-of-TB recovery/play on sharper R2 labels. |
| **5. R3 Harvest (`T3`)** | `harvest_out_of_tb_teacher_20row` (`TB + NN_2`) | **`16k`** decisions, **disjoint `seed = 62M`** | Largest, highest-accuracy final out-of-TB teacher dataset. |
| **6. R3 Train (`NN_3`)** | **Warm** `train_nn_20row` (`--init-nn=NN_2`, `--guide-nn=NN_2`) | `25 ep`, `lr = 6e-4 → 3e-5`, `T3`, **`--out-of-tb-frac=0.25`** | Peaks raw out-of-TB skill (`nn-only` and `2-ply` recovery). |
| **7. Calibration Polish (`NN_pol`)** | **Warm** `train_nn_20row` (`--init-nn=NN_3`, `--guide-nn=NN_3`) | `30–35 ep`, low `lr = 3.5e-4 → 1.5e-5`, `T3`, **`--out-of-tb-frac=0.05` (or `0.10`)** | Preserves out-of-TB skill while tightening clean/overall `valMAE` and `Messy p95` so one `NN` excels at both runtime play and solver boundary duties. |
| **8. Final Re-Solve & Matched Polish** | `solve_*` (`--init=TB`, `--boundary-nn=NN_pol`) → `train_nn_20row` (`NN_final`) | Solver `m = max(ceil(3*valMAE), ceil(Messy_p95))`; then `20 ep`, `lr = 3e-4 → 1.5e-5`, **`--out-of-tb-frac=0.10`** (`T3` if `|ΔE| <= 0.10`, else fresh `16k` harvest `seed = 63M` on `TB_final`) | Propagates the upgraded `v3` boundary back into the `TB` and aligns the final `NN` to `TB_final`. |

- After each training step (`2`, `4`, `6`, `7`, `8`), run `dig_benchmark_20row` on that regime's held-out 500-state Dig Suite (`seed = 50M`) and check `OOD` monotonicity.
- **State-Set Refresh Check:** After Step 8, evaluate paired full-game benchmarks (`seed = 30,000,000`). If in-TB hit rate drops below `94.5%`, refresh `.states.bin` via `generate_20row --merge-mode=compete` and re-run Step 8 once.

---

## 4. Universal Health Gates (Mandatory on Every Run)

1. **Pre-Solve Gate (before any `solve_*` uses `--boundary-nn`):**
   - Exact same `(mode, level, γ)` as the solver.
   - `E_bound − m <= E_target` (never pay more to exit the `TB` than to stay inside it).
   - `m >= max(3 × valMAE, Messy_p95)` and no extreme `Messy p99` tail spike (stationary solves; endgame solves use the proportional-pessimism cap in Section 6.2 instead).
   - Strictly monotonic `OOD` probes (`clean_H12 > clean_H14 >= clean_H16`, near or below `0`).
2. **Post-Solve Gate (after every `solve_*`):**
   - `maxVBoard` has `holes == 0` and `maxV < theoreticalMax` (no spires).
   - `Soft-MC` `z <= 3.5`.
   - `Soft-MC` `steps` has not collapsed compared to prior/expected in-TB length.
3. **Pre-Launch Autonomous / Cloud Gate ([AGENTS.md](../AGENTS.md)):**
   - Before launching any multi-step cloud or autonomous run, run **3 parallel independent read-only review subagents** covering (1) Logic & compliance with this strategy + Section 0, (2) Time & compute efficiency, and (3) Script & command-line correctness.

---

## 5. Sweeping & Bracketing `γ`

Never guess a single `γ` and jump straight into an expensive `15M` run — whether on a brand-new regime or when re-bracketing after a major boundary upgrade (e.g., guessing `0.980` when the true peak could be `0.978` or `0.982`).

- **Always bracket `γ` at `5M` first using the exact same Universal Strategy** (`~3×` faster per solve than `15M`, reusing the same `5M` `.states.bin` across candidates, with zero `0-frame` or `v2` proxies).
- **Test a 3-point bracket** spanning the plausible range (e.g., `0.975 / 0.980 / 0.985`) on paired `1,000g–2,000g` validation (`seed = 30,000,000`). If the peak lands on an endpoint, extend one step; if two adjacent points are far apart in Tetris rate/survival, bisect between them (e.g., `0.978` or `0.982`) while still at `5M`.
- **Promote only the proven winner to `15M`:** Because `15M` has slightly higher TB hit rate than `5M` (`~95–97%` vs. `~92–94%`), `15M` experiences slightly less boundary margin drag and plays marginally more aggressively — break close ties at `5M` slightly toward the higher (safer) `γ` when scaling to `15M`.

---

## 6. Finite-Horizon Endgame Solves (`solve_fh_20row`)

Finite-horizon killscreen/endgame tablebases (`SRTBS001`, e.g., `L = 229 → 200` with exact terminal `0.0` at `L = 230`) follow the same three principles and the same **Universal Base Convergence → Universal Out-of-TB Curriculum** pipeline, with two endgame-specific adjustments below.

### 6.1 Universal Base Convergence still applies (using fixed prior-round `E_{k-1}(L)` scaling)
Each slice is solved in a single backward pass **given** a boundary `NN`, but the `TB` values depend on that boundary and the boundary is distilled from the `TB`. That is the same `TB ↔ NN` loop Universal Base Convergence solves, so run it as in Section 3:
- **Round 1:** solve with no `--boundary-nn` (`V_out = 0`), then distill a clean endgame-format (`SRNNF001`) `v3 256×64` `NN_1`.
- **Round `k >= 2`:** warm-fine-tune an asymmetric boundary from `NN_{k-1}`, re-solve using `NN_{k-1}` scaled by the **prior round's fixed `E_{k-1}(L')`** (`B_k(b', L') = max(0, f_{NN_{k-1}}(b', L') − m) · E_{k-1}(L')`, via `--boundary-scale-tb=<TB_{k-1}>` — never a stationary `SRNNV001` net, and never Round `k`'s dynamic `E_k(L')`, because `V_out = 0` depresses `E_1(L)` more at lower `L` and inflates normalized ratios on stacked boards). Scaling by fixed `E_{k-1}(L')` cancels the prior normalization identically (`B_k ≈ V_{k-1} <= V_k`), preserves monotone climbing from below, and solves each slice in 1 pass. Re-distill symmetric `NN_k` **cold** (50 ep, guided by a clean-OOD prior net such as `NN_{k-1}_lcb` or clean `NN_{k-1}`) and stop when `|E_k(0, L_min) − E_{k-1}(0, L_min)| / E_k(0, L_min) <= 1%`.

### 6.2 Endgame margin rule (replaces `m >= max(3 × valMAE, Messy_p95)`)
Endgame `NN` targets are normalized by the expected remaining score `E[V(0, L)]`, so both the `NN` error and any margin, measured in points, grow in proportion to the points still to come. The decisions they distort (roughly the cost of burning a single, `~5–7.5k` points across Levels 19–28) do not grow. When the out-of-TB pessimism exceeds about `40%` of that burn cost, the solver starts burning lines to avoid leaving the `TB` (the *Proportional Boundary-Margin Trap*: a baked-in `2.86%` solver margin — alongside off-policy stationary states and the pre-fix `lc == 0` overshoot bug on that 100-slice tablebase — cost `−3.9k` points once the window started at `L <= 210`).
- **Use an asymmetric (pessimistic) boundary inside the solver instead of a large flat margin.** Pre-train the endgame `NN` symmetric, then warm-fine-tune with `--overest-weight=4..6` (selecting `W` so clean-board bias stays controlled), and solve with solver margin `m_solver ≈ 0`.
- **Separate solver and runtime pessimism budgets (do not sum them):**
  - **Solver pessimism:** keep `|clean_LCB_bias| + m_solver <= ~1.5%` of `E[V(0, L)]` for a window starting at `L = 200–210`. The stationary `3 × valMAE` rule would give `3.75–4.5%` here, which exceeds the setting that triggered the trap.
  - **Runtime margin:** tune `--out-margin-fh` separately on the **symmetric** runtime `NN` (`bias ≈ 0%`), typically `0.010–0.015` (`1.0–1.5%`).
- **Window start:** with today's error levels, keep the endgame window starting no earlier than about `L = 200`, and choose the runtime switch line (`--fh-min-line`) by paired shootout. Starting earlier (`L <= 190`) requires breaking the proportional error scaling first (see the Advantage / Survival Decomposition entry in the plan doc's Future Work).

The stationary rule exists to stop errors compounding through repeated solver passes. The endgame solve works backward one line at a time and does not compound errors the same way; the asymmetric boundary with margin `0` produced zero spires across all 100 slices of `L = 130..229`. All other Universal Health Gates still apply, with two endgame-specific notes: (1) check `OOD` probes across multiple lines (`L_min`, midpoint, `L_max`) using `max(0, V_nn)`, and (2) `maxVBoard` spire gating requires `maxV <= theoreticalMax` on every slice (legitimate `holes = 4` overhang-uncover setups can be optimal on `L >= 224` well below `theoreticalMax`).
