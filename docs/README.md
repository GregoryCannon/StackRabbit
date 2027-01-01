# StackRabbit Documentation

## Directory Layout

- **`docs/` (top level)** — Living reference docs, operational runbooks, and cross-project indices.
- **`docs/plans/`** — Consolidated project plans (design decisions, phase checklists, quantitative results, and takeaways) plus standalone postmortems for the main 20-row NES Tetris engine & tablebase work. New projects use a single `[completed_]YYYY-MM-DD_<description>_plan.md` doc (no separate `_retrospective.md` split).
- **`docs/low-lineout/`** — Archived 4-row "Very Low Lineout" tablebase plans, retrospectives, and the 4-row → 20-row handoff.
- **`docs/obsolete/`** — Retired pre-tablebase documentation kept for historical context.

## Living Reference Docs (Top Level)

### Core Engine
- [shared_glossary.md](shared_glossary.md) — Shared glossary of NES Tetris, tablebase, neural network, and evaluation terminology (plan docs link here instead of repeating common terms).
- [DAS_explainer.md](DAS_explainer.md) — Frame-exact NES DAS charge model and movement mechanics.
- [engine_endpoints.md](engine_endpoints.md) — C++ engine pipe wire format, standalone HTTP server routes, and DAS search costs.
- [tetristrainer_migration_handoff.md](tetristrainer_migration_handoff.md) — Migration handoff for TetrisTrainer covering the `leafValue_1` engine upgrade, search-parameter hard-fork, response schemas, and UX score-communication guidelines.
- [rate_move_integration_guide.md](rate_move_integration_guide.md) — Integration guide for external clients migrating `RATE_MOVE` to the new pipe format, `leafValue_1` `(S, A)` response schema, real-time latency budgets, and accuracy grading.

### 20-Row Tablebase & Neural Network Operations
- [project_overview.md](project_overview.md) — Current best models, training datasets, benchmark scores, and active priorities across NB, NNB, and 30 Hz regimes.
- [tablebase_hard_rules.md](tablebase_hard_rules.md) — **Mandatory pre-flight invariants** checked before proposing or launching any tablebase generation, solve, NNUE training, or benchmark run.
- [universal_tb_training_strategy.md](universal_tb_training_strategy.md) — Authoritative end-to-end training playbook for stationary and finite-horizon tablebases & NNUEs.
- [nn_hard_rules.md](nn_hard_rules.md) — **Mandatory experiment invariants & Science Reviewer gate** checked before launching pure neural-network runs or promoting recipes (versioned golden recipes, 1-variable diff budget, gate-before-stack, locked Tier 0/1/2 eval harness).
- [nn_universal_strategy.md](nn_universal_strategy.md) — Universal zero-tablebase neural-network training strategy (0 → 2-ply architecture, losses, and evidence ledger).
- [strategic_reassessment.md](strategic_reassessment.md) — Strategic reassessment of training complexity, Bitter Lesson / unknown-unknown risks, and candidate routes forward (Option A Tabula Rasa vs. Option B TB-based).
- [mistakes_and_learnings.md](mistakes_and_learnings.md) — Scannable index of past training/solver failures, bugs, and measurement traps (read before proposing new mechanisms).
- [time_estimation.md](time_estimation.md) — Same-host throughput reference (Mac vs. Hetzner CCX) and ±25% ETA accountability scoreboard.
- [gamma_transfer_guide.md](gamma_transfer_guide.md) — History, theory, and approval gates for reusing a prior NNUE across a γ change.
- [remote_vm_compute.md](remote_vm_compute.md) — Runbook for driving ephemeral Hetzner Cloud CCX Linux VMs from macOS.
