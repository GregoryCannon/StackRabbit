# Proposal: Factored Survival & Advantage `(S, A)` for DAS+QT Neural Nets

Common repo-wide terminology is defined in [shared_glossary.md](../shared_glossary.md).

**Status:** Proposal for the `tabula_rasa_pilot` DAS+QT thread (no code or training launched).
**References:** [2026-12-30_dasqt_rt18_handoff_plan.md](2026-12-30_dasqt_rt18_handoff_plan.md), [bench_distill_ablation.cpp](../../experimental/cpp_distill/bench_distill_ablation.cpp#L162-L283).

---

## Why

1. **Level-transition cliff (`L18 → L19`, lines 127 → 131):** Live testing of `p5a1_offline_headcal_v3` showed it passing on a clean col-9 Tetris for a single (`q2` 27.2585 vs. 27.3924) despite preferring the Tetris board shape at fixed `(lines, level)`. On an empty board, predicted value dropped 1.3120 T-eq from line 127 to 131 — steeper than the +1.0526 Tetris reward itself.
2. **Global scale coupling (`V_full` and `DeltaDasNet`):** As seen in the Phase 4/5 autopsy (stale `V_full` 46.02 vs. 55.29 realized), a single scalar T-eq head forces both the base net and `DeltaDasNet` to track remaining-game score scale alongside local board quality. Rescaling or swapping `base_model` silently breaks `DeltaDasNet`'s scalar `ΔV` penalty.

## Proposal

Port the `(S, A, λ_root)` decomposition already proven in `cpp_distill`:

- **Base net (`rc_s`):** Replace the single 7-piece T-eq head with two 7-piece heads:
  - `S ∈ [0, 1]`: probability of returning to a neutral board before dying within horizon `T` (BCE).
  - `A`: local T-eq advantage vs. equilibrium Tetris rate `ρ_root` over that same horizon (Huber).
- **Search combination:** Compute death price `λ_root` (and `ρ_root`) **once at the root** and keep them fixed across the search:
  - Leaf value: `V = max(1e-3 * S, λ_root * S + A)`.
  - Clear reward: `pts(lc, postLevel) / (1200 * (rootLevel + 1)) - (ρ_root / 4) * oppLines`.
- **Factorized `DeltaDasNet`:** Predict monotonic `(Δlogit_S, ΔA)` on the existing `(5, 10, 15)` strict floor buckets (`S = sigmoid(logit(S_base) - Δlogit_S)`, `A = A_base - ΔA`).

This removes the `L18 → L19` value cliff by construction (`λ_root` is frozen at the root), decouples `DeltaDasNet` from global score scale, and wires `AGGRESSION_LEVEL` (`safe` / `aggro` / `hyper` scaling `λ_root`) into live play for free.

## Open Questions

- Calibrate `ρ(max5)`, neutral-board definition, and horizon `T` for `das_qt_rt18` physics (especially L19–L28).
- Pin down the line-230 L29 seam handoff anchor under `combineSA`.
- Decide whether to keep `RemExact` vs. `Legacy` `λ_root` scaling (in `cpp_distill`, empirically tuned `λ_root` values differing from the literal remaining-score death cost sometimes outperformed the exact value) and verify `S_base` clamping near 0/1 for `Δlogit_S`.

## Touchpoints

`train_pilot.py` (optional `sa` head), `deep_search.py` (`combineSA` + `clearRewardTeq`), `delta_das.py` (optional `(Δlogit_S, ΔA)` mode), `nn_live_server.py` (root `λ_root` / `ρ_root` and aggression wiring). No changes needed to `das_bfs_move_gen.hpp` or `stackrabbit.lua`.

## Proposed Test Sequence

- [ ] **Check current baseline (`5A-2d`):** Confirm whether the `L18/127` cliff and `EMPTY(lines)` slope drop persist in `5A-2d/c9/latest.pt`.
- [ ] **Base net A/B (`rc_s`):** Matched fixed-budget comparison (final `latest.pt` only) of `(S, A)` vs. scalar T-eq on `EMPTY(lines)` slope, `127 → 131` Tetris choice, survival/height monotonicity, and paired 0 → 230 gameplay.
- [ ] **`DeltaDasNet` 2×2 cross-swap:** Compare scalar `ΔV` vs. `(Δlogit_S, ΔA)` swapped across two differently scaled `base_model` checkpoints without retraining `DeltaDasNet`.
- [ ] **Live check:** Smoke-test `safe` / `aggro` / `hyper` `λ_root` scaling in `nn_live_server.py`.
