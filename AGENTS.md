# AGENTS.md

Working agreements for AI agent sessions (and humans) changing the StackRabbit engine.
Read alongside [TESTING.md](TESTING.md) (test layout, input-format contract) and
[docs/engine_endpoints.md](docs/engine_endpoints.md) (engine endpoints & wire contracts).

## Change-scoped verification matrix

Run the default checks before and after any C++ change, plus any triggered checks
matching the files or behaviors touched (full harness details in [TESTING.md](TESTING.md)):

| Change scope | Tests to run |
|---|---|
| **Always (default for any C++ change)** | `npm run format_cpp`, `npm run cpp_test_unit`, `npm run precompute_static_lint` |
| **HTTP server, routes, or Lua wire format** (`live_game_server.cpp`, `main.cpp` parsing, `stackrabbit.lua`) | + `npm run live_server_check` |
| **Behavior-preserving refactors / perf optimizations**, or **intentional eval / search / precompute changes** (inspect diffs & re-baseline) | + `npm run precompute_verify` (3,470/3,470 golden fixtures) |
| **Full move search / simulation** (`full_move_search.cpp`, `tetrominoes.hpp`, `utils.hpp`) | + `npm run fuzz_verify_sequences` (2,783 character-exact fixtures) |
| **Threading, shared state, or static-buffer / allocation changes** in `precompute.cpp` or lookup call tree (`high_level_search`, `tournament_search`, `playout`, `eval`, `move_search`, `piece_rng`, and the other files audited by `precompute_static_lint.js`) | + `npm run precompute_tsan` (zero TSan warnings required) |
| **Eval / search quality or throughput changes** | + `npm run benchmark_run_agent -- GET_MOVE 2 - - hard` and/or interleaved `npm run speed_benchmark` |
| **Shared engine changes or WASM glue** (`wasm.cpp`, `wasmRabbit-worker.js`, pipe format) | + `npm run wasm_build` |

NB: a running `build/live_game_server` process keeps the OLD compiled binary in memory —
rebuilding on disk does not update it. Rebuild and restart `live_game_server`
(`npm run live_server`) to test new C++ code.

## Change discipline

- **Always `git pull` before starting any code changes.** Check `git status` and pull the
  latest upstream commits (or `git fetch` and surface any conflicts/divergences before
  editing) so work starts on an up-to-date branch and avoids multi-machine desyncs.
- Make changes in small, **independently revertible steps** (git checkout of individual
  files works — see `git status` before assuming). Run the applicable change-scoped
  checks after each step before proceeding.
- **Production signature changes are the checkpoint boundary.** If a step stalls, STOP
  AND REPORT — do not "fix forward" by widening the diff.
- **Every boundary validates its own inputs** (the HTTP layer in `live_game_server.cpp`,
  the C++ pipe parser in `main.cpp`). Never rely on the caller having validated; silent
  defaults and junk-tolerant parsing have each caused real bugs here.
- **Precompute lookup thread-safety is a tested contract.** Precompute runs
  `getLockValueLookupMapped` / `getLockValueLookupDasMaps` (see their contract comments in
  `high_level_search.cpp`) once per next piece on concurrent threads. No new non-const
  file-scope statics or thread-unsafe libc calls (`rand()`, `strtok`, ...) in code reachable
  from those entry points. Enforcement: `npm run precompute_static_lint` (always-run
  default) and `npm run precompute_tsan` (~3–4s; required whenever touching threading,
  shared state, or the lookup call tree). The lint is knowingly crude; a false positive is
  waived in `src/tests/thread_static_allowlist.txt` (adding a waiver is a
  deliberate, reviewable act), never by weakening the lint.
- When touching the pipe format or shared signatures, update **all** callers in
  lockstep: `src/backend/live_game_server.cpp`,
  `src/tests/precompute_cli.cpp`, `entrypoint.cpp`,
  `src/benchmark/speed_benchmark.cpp`, `src/benchmark/run_agent.cpp`,
  `src/wasm/sample_client/wasmRabbit-worker.js`, `src/fceux/stackrabbit.lua`
  — and rebuild the WASM artifacts (`npm run wasm_build`) when the engine changes.
- Design APIs so parameters mean one thing. If a call site needs different semantics,
  add a clearly-named parameter rather than overloading an existing one, and make
  mutually exclusive modes explicit (error out when both are passed).
- **Mandatory reviewer subagent gate on non-trivial code changes.** Before relying on
  new or modified solver, sampler, NNUE, or adapter logic for multi-round training or
  benchmarks — and before closing out any phase or iteration — launch independent
  read-only reviewer subagents (**Logic**, **Perf & Scale**, **Readability**) against
  the diff. This gate covers **any** code or script that produces training data, labels,
  fringe datasets, or model weights — including helper tools written in `scratch/` and
  ad-hoc recovery stages.
  - **Compile before review:** Code edits must compile cleanly (`-Wall -Wextra -Werror`)
    and pass targeted unit tests *before* spawning code reviewers so reviewers spend their
    audit on logic, performance, and design rather than trivial compile errors.
  - **Launch & sign-off:** Launch reviewers *in parallel* while smoke tests or long
    training/solve jobs run so review adds zero wall-clock delay, fix **all** HIGH/MEDIUM
    findings before launching the next iteration, and record review sign-off explicitly in
    the plan doc checklist.
  - **Concrete trigger for fresh independent review:** Whenever a review (code or plan)
    leads to a substantial redesign — specifically any change that adds or removes a
    pipeline stage, retrains or swaps an input boundary model, alters loss/regularization/margin
    settings, or resolves a reviewer **HOLD** or design/parameter/compliance **HIGH** finding
    (as opposed to a trivial one-line CLI/quoting typo) — audit the revised design with a
    **fresh** independent reviewer rather than asking the reviewer that proposed the redesign
    to sign off on its own work. If the redesign changes the pipeline DAG or training
    strategy, re-run the full **3-reviewer panel**, not a single reviewer.
  - **Anti-poisoning reviewer prompt hygiene:** Never assert unverified prior results,
    flags, or justifications as settled "Context" in a reviewer prompt. Pass paths to the
    actual scripts and logs on disk, and instruct reviewers to verify claimed prior runs
    and audit full compliance against [docs/tablebase_hard_rules.md](docs/tablebase_hard_rules.md)
    and [docs/universal_tb_training_strategy.md](docs/universal_tb_training_strategy.md)
    (for tablebase work) or [docs/nn_hard_rules.md](docs/nn_hard_rules.md) and
    [docs/nn_universal_strategy.md](docs/nn_universal_strategy.md) (for pure neural-network
    work) from scratch (never narrow a fresh reviewer's scope to "confirm my fixes landed").
    Reviewers must **never** offer an agent-selectable waiver option on a **HIGH**
    compliance violation.
- **Subagent search & lifecycle hygiene.** Never run recursive `grep`/`find` over
  `experimental/das_tablebase/` without excluding `data/` (use `git grep`, `rg`, or
  explicit globs like `experimental/das_tablebase/*.{hpp,cpp,sh}` — `data/` holds
  hundreds of GB of binary tablebases/graphs that hang recursive `grep` and leave
  subagents stuck in `waiting_for_dependents`). Include this reminder in reviewer
  subagent prompts, and terminate completed one-shot `research` subagents via
  `manage_subagents` once their review is digested (or at phase closeout).
- **Check the mistakes index before proposing training/solver mechanisms (`docs/mistakes_and_learnings.md`).**
  Before proposing any mechanism that touches solver boundaries, warm-starts or transfers, teacher/training-data construction, health gates, or cloud compute costs, scan
  [docs/mistakes_and_learnings.md](docs/mistakes_and_learnings.md) — most ideas in those areas have already been tried and paid for, and the index lists each incident, the lesson it bought, and where the full story lives.
  When a new incident produces a durable rule, add a row to the index alongside whatever postmortem/investigation doc records the full story.
- **Mandatory pre-flight check before any tablebase run (interactive or autonomous).**
  Before proposing or launching any `generate_20row`, `solve_20row`, `solve_rt_20row`,
  `solve_fh_20row`, `train_nn_20row`, `harvest_out_of_tb_teacher_20row`, `fh_shootout_20row`,
  or `benchmark_20row` command, re-read
  [docs/tablebase_hard_rules.md](docs/tablebase_hard_rules.md) — never verify from memory —
  and include a concise pre-flight check against every applicable invariant alongside the
  proposed command.
- **Mandatory pre-flight check & Science Reviewer gate for neural-network experiments (interactive or autonomous).**
  Before proposing or launching any pure neural-network training, distillation, or harvest
  run (`experimental/tabula_rasa_pilot/`) taking more than 5 minutes — and before promoting
  a recipe, declaring a scientific learning, or launching a follow-up run after a regression —
  re-read [docs/nn_hard_rules.md](docs/nn_hard_rules.md), publish the 5-line **Pre-Registered
  Hypothesis Card** (1-variable diff against a named golden recipe / control run, frozen
  partner, locked Tier 0/1/2 eval harness), and launch an independent read-only **Science
  Reviewer** subagent (`research`) to audit the exact `config.json` diffs, cited prior runs,
  statistical power, and anti-soup compliance on disk. Fix all **HIGH / HOLD** findings
  (with a fresh Science Reviewer on redesign) before launching compute or recording verdicts.
- **No self-granted waivers & gate-trigger freeze.**
  An agent may **never** unilaterally waive a [docs/tablebase_hard_rules.md](docs/tablebase_hard_rules.md)
  or [docs/nn_hard_rules.md](docs/nn_hard_rules.md) invariant, an Anchor Gate, or a reviewer
  (including **Science Reviewer**) **HIGH / HOLD** finding — any waiver requires explicit
  user approval. Once a runtime health, OOD, or oracle gate fires, an agent may **not**
  weaken, delete, or route around that gate (for example, by launching downstream steps
  inline) to keep going: either fix the underlying model/input or pause and ask the user to
  approve reclassifying the gate (with evidence that the threshold itself is miscalibrated
  for the regime).
- **Experimental rigor & diagnose-before-retrain.**
  - **Known-baseline ceiling check:** Never declare an A/B winner or publish a mechanistic
    explanation when the control arm sits drastically below a known converged baseline on the
    same `(mode, level, TB size)` (e.g., > 5–10% or > 30k score gap) — report it strictly as
    an under-converged diagnostic until the control arm matches the known baseline tier.
  - **Upfront counterfactual controls:** Any symmetry or architecture A/B must define its
    falsification control upfront in the plan doc (e.g., 2×2 TB × NN cross-swap plus
    horizontal mirror-evaluation control) and run it automatically before reporting a verdict.
  - **Diff against the working baseline before retraining:** Whenever a run fails a gate or
    underperforms in a regime with a working reference artifact, launch **zero** new training
    jobs until running cheap (< 2 min) causal diffs against that reference: TB/state height,
    hole, and V < 1.0 distributions, 2×2 TB × NN cross-swaps, and exact CLI/provenance logs
    (reading the full relevant sections of the originating plan doc, not just opening lines).
  - **Hypothesis vs. verified cause:** State *"Leading hypothesis — running a falsification
    test"* rather than claiming root cause is found before empirically confirming the fix.
  - **Final-checkpoint-only rule (blanket ban on intermediate checkpoints):** Never evaluate,
    promote, or splice out intermediate checkpoints from within a training run (e.g., mid-run
    `ema_opt*.pt` snapshots or `best_ema.pt` selected by noisy intermediate evals). A
    successful training run must produce a strong model at the **end** of training
    (`latest.pt` / final EMA). If the final checkpoint regresses below mid-run milestones,
    treat that as a training/schedule problem to diagnose and fix (LR schedule, run length,
    data/loss stability) rather than overfitting by cherry-picking an earlier checkpoint.
- **Same-host time estimates & scoreboard (`docs/time_estimation.md`).**
  Before quoting any ETA or cloud cost, check [docs/time_estimation.md](docs/time_estimation.md)
  and compute from a same-host, same-RAM-mode rate (never extrapolate CCX43 timings to the 16 GB
  Mac). Whenever a change multiplies per-board or per-step work (e.g., ensemble members × windows
  × horizons), compute raw FLOPs against measured host throughput **and/or** time a ~30s 1% batch
  slice before quoting — never guess cache hit rates or batching speedups. After any job ≥ 5 min
  finishes — including **aborted, failed, and ad-hoc recovery runs** — log it on the Merits
  (±25%) or Demerits scoreboard there.
- **Code comments describe end-state behavior, not process.** Never reference
  migration phases/steps or retired implementations in code comments — that
  context belongs in the docs (`TESTING.md`, `docs/*.md`). Unintuitive temporary
  behavior caused by an in-progress refactor may carry a `TODO` naming the
  follow-up.
- **Commit messages describe qualitative changes only and carry `<Project>-<Phase>:` tags when scoped to a project phase.**
  - Never put benchmark scores, speedups, or metric improvement numbers in commit messages — record quantitative results in the project's plan doc (`docs/plans/*.md`) instead.
  - Prefix project-specific commits with their project and phase/step tag (e.g., `T-5.3f: ...` for Next-Box 20-row tablebase work, `NNB-6: ...` for No-Next-Box work).
  - Commits about process, `AGENTS.md` or rule docs, or general changes that apply cross-project do **not** need a project/phase tag.

## Writing Docs

### Documentation Layout & Naming

See [docs/README.md](docs/README.md) for the full directory index:
- `docs/` (top level): Living reference guides, runbooks, and cross-project indices (`shared_glossary.md`, `DAS_explainer.md`, `engine_endpoints.md`, `project_overview.md`, `tablebase_hard_rules.md`, `universal_tb_training_strategy.md`, `nn_hard_rules.md`, `nn_universal_strategy.md`, `mistakes_and_learnings.md`, `time_estimation.md`, `gamma_transfer_guide.md`, `remote_vm_compute.md`).
- `docs/plans/`: All active and completed 20-row project plans (plus standalone postmortems). Each project uses a **single consolidated doc** named `[completed_]YYYY-MM-DD_<description>_plan.md` (do not create a separate `_retrospective.md` file for new projects). When closing out a plan, add the `completed_` prefix and update any internal links via `git grep`.
- `docs/low-lineout/`: Archived 4-row "Very Low Lineout" tablebase plans, retrospectives, and the 4-row → 20-row handoff (retains its historical plan/retrospective split).
- `docs/obsolete/`: Retired pre-tablebase docs kept for historical reference.

When taking on big code changes, create **one living plan doc** in `docs/plans/` (`YYYY-MM-DD_<description>_plan.md`):
- Pin down all major technical design decisions and scope the project into distinct phases with TODO checklists that agents check off as work completes.
- Record quantitative results, negative results, root-cause diagnoses, and high-level takeaways directly alongside each phase in the same doc so metrics and "why" context live in one canonical place without duplication.

### Doc Style

- **Optimize for human comprehensibility throughout.** Explain both *what* was done and *why* certain decisions were made — those insights are often the most important part of the doc. Avoid clipped agent shorthand (`ms/mv`, `ep`, `med`, `TO`, `200g`, bare `m` for minutes) in prose and tables.
- **Avoid excessive inline code formatting (backticks).** Reserve backticks strictly for actual code identifiers, file names/paths, binary/tool names, CLI flags, and binary format IDs (e.g., `l18_rt2_15m_v3.tb.bin`, `--merge-mode=compete`, `SRTBS001`). Write numbers, percentages, scores, sizes, metrics, parameters, and plain abbreviations (e.g., 15M, 99.2%, 643,496 ± 1,729, 1.03 GB, NB, TB, γ = 0.975, 2-ply) as plain text (or **bold** for emphasis) — wrapping them in backticks clutters rendered Markdown prose and tables with highlighted code pills.
- **Link the shared glossary instead of repeating common jargon.** Common repo-wide terms and abbreviations are defined in [docs/shared_glossary.md](docs/shared_glossary.md) — link to `shared_glossary.md` at the top of the doc and only include local glossaries for **project-specific** technical terms not covered there.
- **Abbreviation discipline:**
  - Only use common abbreviations (e.g., NN for neural net), and make sure each one is defined either in [docs/shared_glossary.md](docs/shared_glossary.md) or in a local glossary before use.
  - Project-specific abbreviations not in `shared_glossary.md` must be used at least 3 times in the doc to be worth shortening. Scan the doc for abbreviation counts after the first draft and after major edits. The exception is technical terms like ReLU or SIMD where the abbreviated form is more recognizable than the expanded version.


## Performance landmines

- **Never widen hot-path structs to carry feature data.** Adding ~40 bytes to
  `LockPlacement` regressed the playout benchmark ~9% (the struct is copied tens of
  thousands of times per request). Flow new data through side channels instead (see
  `DasPossibility`).
- **Benchmark with an interleaved A/B against a same-session worktree baseline**
  (`git worktree add <tmp> HEAD`, build both, alternate runs). Cross-session
  comparisons produced a phantom +5.5% "regression" here; the same-session true cost
  was +0.2%. Build the same source twice first to establish the noise floor (~±0.7%
  per case on this machine) — deltas outside that band are real, and codegen/layout
  luck from touching a unity-build translation unit can swing either direction.
- Deep-dive costs: the DAS move search is ~100x the tap walk per call; see
  [docs/engine_endpoints.md](docs/engine_endpoints.md) for the current measurements.

## Verification lessons

- **Verify on the FULL set, not a sample** — a 40-fixture sample once hid mislabeled
  results that only surfaced on the full run. Never check off "full test suite" in a plan
  doc or summary after running a filtered subset (e.g., `./build/das_tb_test -tc="..."`);
  re-run the full suite after final edits or report the exact filter run.
- **Never assume fixture ordering** when diffing generated JSON — derive indexes from
  the file itself.
- Pin new behavior with tests as you go (see TESTING.md's sections for the pattern);
  flip characterization tests deliberately and say why in the test comment.
- **Float-parity vs V8: disable FMA contraction on accumulation lines.** Clang/GCC
  default to `-ffp-contract=fast`, which fuses `acc += a * b` into a
  single-rounding `fma` — even at -O0 — while V8 rounds the multiply and add
  separately. A 1-ULP drift per accumulation silently broke exact phantom-value
  ties in the precompute port (18/3470 fixtures picked a different winner). When
  C++ must reproduce JS float arithmetic bit-exactly, split the multiply and the
  add into separate statements (or control `-ffp-contract`) and verify with
  hex-float dumps.

## Working Autonomously

You will often to be asked to work autonomously. When doing so, you should always be following an existing plan doc, and your goal should be to make as much progress as you can through the stated plan while working autonomously. Other guidelines:

- **First tool call on macOS (before any file edits, code reviews, or builds):** start a bounded session-level `caffeinate -ims -t <secs>` daemon (`IsDaemon: true`) covering the full autonomous window so macOS cannot sleep during the pre-launch edit/review/compile phase or between rounds, and kill it when pausing or ending the session.
- **Prefer individual CLI steps with agent judgment over monolithic pipeline scripts:** Do **not** build monolithic orchestrator scripts (e.g., `run_*_overnight.py`, `run_phase*_*.py`) with hardcoded `if`-statement gates or automatic multi-stage branching. Run each stage (train, distill, audit, benchmark) as a direct CLI invocation, inspect the full output and diagnostics yourself when it finishes, and make judgment calls between steps — halting only on genuinely fatal issues (corrupted/NaN artifacts, survival collapse, or documented hard-rule violations) rather than letting a brittle scripted threshold on a secondary diagnostic abort a multi-hour run. Only chain simple deterministic commands when no intermediate judgment is needed.
- Always run code review agents after every major code change (after clean compilation and unit tests, including `scratch/` tools that generate training data or models).
- Before launching any long-running or compute-heavy multi-step run (e.g., multi-stage training/solve pipelines, recovery stages, or remote cloud jobs, whether interactive or autonomous), launch independent read-only review subagents in parallel to verify: (1) **Logic & compliance** — the plan and script satisfy all documented invariants (including [docs/tablebase_hard_rules.md](docs/tablebase_hard_rules.md) and, for neural-network work, [docs/nn_hard_rules.md](docs/nn_hard_rules.md)), without treating the plan doc's stage list as untouchable spec if a stage is redundant and without offering agent-selectable waivers on **HIGH** compliance violations, (2) **Efficiency & DAG audit** — trace the end-to-end artifact dependency DAG (`TB_X → NN_X → States_Y`) to flag any expensive stage that neither advances model weights nor survives into final kept artifacts, and independently verify wall-time/cost estimates from raw operation/FLOP counts and [docs/time_estimation.md](docs/time_estimation.md) rather than inheriting unmeasured numbers or assumed cache hit rates from the plan doc, (3) **Script & CLI correctness** — any chained scripts, `scratch/` helpers, or remote `tmux` commands are verified against actual binary flags, quoting, exit-code propagation, and gate assertions, and (4) **Science Reviewer** (mandatory for all neural-network experiments, including single runs > 5 minutes) — audit the exact `config.json` diff against the control run / golden recipe, 1-variable discipline, Gate-Before-Stack / no-patch-soup compliance, Hypothesis Card, locked Tier 0/1/2 eval power, and disk-verified citations per [docs/nn_hard_rules.md](docs/nn_hard_rules.md). Follow the anti-poisoning prompt rule above (pass log/script paths instead of unverified claims). Fix all HIGH/MEDIUM findings before launching, and if findings trigger a substantial redesign, audit the revised design with a fresh reviewer (or full panel if the DAG or strategy changed).
- **Hard stop-loss, plan-drift, & budget-escalation circuit breaker:**
  - **2-failure / off-plan stop-loss:** If a pipeline hits **2 consecutive stage failures or regressions** — or any single failure that requires deviating from the approved plan doc (adding/removing stages, changing state-gen merge modes, dropping a convergence gate) — **halt all new training compute immediately**, kill `caffeinate`, run cheap (< 2 min) read-only diagnostics against the working baseline (when one exists), and report root cause + options to the user before launching anything else.
  - **1.5× budget escalation gate:** Never exceed **1.5×** the user's stated wall-clock budget (or the plan's milestone quote when no explicit user budget was given), or add a new unapproved multi-stage phase, without stopping for explicit user re-approval on a single-point revised ETA. If projected total time (cumulative elapsed + revised remaining) crosses a 1.0× milestone commitment, surface an explicit notice immediately; when measured throughput shows a valid answer cannot fit the user's "quick answer" budget, say so plainly upfront instead of launching a shortcut that yields an invalid result.
  - **No silent plan drift:** Update the plan doc before executing any structural change to the pipeline, and get user sign-off whenever that change alters the time budget or scientific design.
- **Timers, status footer, & compaction recovery:**
  - Run a 60 minute timer bound to the specific compute task ID (`TimerCondition: "<task-id>"`, or `"never"` when multiple compute tasks run in parallel — never `"any"`, so unrelated subagent or tool completions do not cancel the check-in timer). Provide text updates on in-progress work plus an updated ETA for the current step and overall project, ending with a compact **session-status footer** reporting: `caffeinate` task ID + exact expiry timestamp, active timer ID, cumulative elapsed time vs. user budget, and `manage_task(list)` / `manage_subagents(list)` counts (killing any stale background processes or finished one-shot subagents).
  - **Post-compaction recovery protocol:** Immediately after any `# Resuming from a compaction` event, re-read (a) the user's latest scope and wall-clock budget, (b) [docs/tablebase_hard_rules.md](docs/tablebase_hard_rules.md) and/or [docs/nn_hard_rules.md](docs/nn_hard_rules.md), and (c) the actual command/log of the most recently completed run on disk before citing any flags, metrics, or premises to reviewers or the user.
- If a job fails or produces unexpected results, pause and brainstorm why it failed; don't simply retry it and brute force through the step. Fix any related tooling and make sure the system is resilient against the root cause of the mistake.
- Never discard expensive computation results. Any stage that takes more than a few minutes and produces resumable/additive outputs (state sets, checkpoints, training datasets) must persist its output before exiting non-zero to halt downstream stages — never throw away completed work just to fail fast.