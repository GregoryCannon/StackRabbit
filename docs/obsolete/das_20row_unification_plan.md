# Plan: 20-Row DAS Tablebase + NNUE Unification (Next-Box + No-Next-Box)

**Audience:** Engineering agents executing the codebase merge between `experimental/das_tablebase/` (Next-Box, full `18 → 29` RT + FH pipeline) and `experimental/das_tablebase/nnb/` (No-Next-Box, `V(b, prev)`, `featureVersion = 3`, iterative Bellman digout distillation, Dig Crisis Suite, Hetzner cloud tooling).

**Goal:** Collapse the two parallel codebases into **one shared infrastructure, one unified backend router (`das_engine_20row.hpp`), unified CLIs, and one remote VM script (`remote_tb.sh`)** — with **full NB ↔ NNB architectural parity**, **zero behavioral regressions** on existing NB and NNB checkpoints, and **Next-Box support for `featureVersion = 3` + iterative Bellman digout teacher distillation** ready to run immediately after Phase U-6.

Companion references:
- [docs/plans/completed_2026-11-25_tetris_20row_tablebase_plan.md](../plans/completed_2026-11-25_tetris_20row_tablebase_plan.md) — Section 0 Non-Negotiable Tablebase Invariants & Pre-Flight Checklist (mandatory before any tablebase CLI run).
- [docs/plans/completed_2026-11-30_tetris_20row_nnb_plan.md](../plans/completed_2026-11-30_tetris_20row_nnb_plan.md) & [docs/plans/completed_2026-11-30_tetris_20row_nnb_retrospective.md](../plans/completed_2026-11-30_tetris_20row_nnb_retrospective.md) — NNB `V(b, prev)`, `featureVersion = 3`, `SRDIG001`/`SRDIGT01`, and Phase 5B results.
- [docs/remote_vm_compute.md](../remote_vm_compute.md) — Hetzner CCX ephemeral cloud workflow.
- [AGENTS.md](../../AGENTS.md) — verification matrix, change discipline, mandatory 3-reviewer gate.

---

## 0. Non-Negotiable Architecture & Safety Invariants

1. **Zero edits to production `src/` or `experimental/four_row_tablebase/`.** All work stays strictly inside `experimental/das_tablebase/` and `docs/`.
2. **Orthogonal `PlayMode × Horizon` design everywhere (models are 2×2; `TransBlend` is orchestration-only):**
   - `enum class PlayMode : uint8_t { NextBox = 0, NoNextBox = 1 };`
   - **Model/training layer (TBs, solvers, NNUEs):** strictly **2×2**: `(PlayMode: NextBox | NoNextBox) × (Horizon: Stationary | FiniteHorizon)`. `TransBlend` never exists in TBs, NNUEs, or trainers.
   - **Orchestration layer (`das_engine_20row.hpp`):** transition blending (`transBlendStart`) and finite-horizon specialists (`fhTb`, `fhMinLine`) are independent, composable features on the same agent; `UnifiedRouteKind` is strictly the per-move resolved route returned by `resolveUnifiedRoute(level, lines, models, cfg)`.
   - Mutually exclusive flags/models must error out explicitly at CLI and loader boundaries.
3. **Strict binary magic separation across the 2×2 matrix — enforced by the loader API itself:**
   - **Tablebases:**
     - `(NextBox, Stationary)`: `SRTBV003` (0f), `SRTBV004` (RT)
     - `(NextBox, FiniteHorizon)`: `SRTBS001` (`V_RT(b, cur, d, L)`)
     - `(NoNextBox, Stationary)`: `SRTBN002` (`valuesPerBoard == 7`, `V(b, prev)`)
     - `(NoNextBox, FiniteHorizon)`: reserved magic `SRTBSN01` (`V(b, prev, L)`, `7 × uint16_t` per board per slice — same `TablebaseHeaderFh` / `FhSliceMeta` layout, strict magic isolation from `SRTBS001`)
   - **NNUEs** (two orthogonal fields on `TinyDasNet`: `PlayMode playMode` and `bool isHorizonNormalized`):
     - `(NextBox, Stationary)`: `SRNNV001`
     - `(NextBox, FiniteHorizon)`: `SRNNF001`
     - `(NoNextBox, Stationary)`: `SRNNN002` (`outDim == 7`)
     - `(NoNextBox, FiniteHorizon)`: `SRNNNF01` (`outDim == 7`, recognized symmetrically in `TinyDasNet` load/save)
   - **API-enforced mode isolation:** `TinyDasNet::load(path, err)` remains strictly `PlayMode::NextBox` (`SRNNV001`/`SRNNF001`) so no existing NB caller can accidentally accept `SRNNN002`. Explicit `TinyDasNet::loadForMode(path, PlayMode, err)` enforces the expected mode, and `TinyDasNet::loadAnyMode(path, err)` is used **only** by auto-detecting unified CLIs that immediately branch on `net.playMode`. Mode-specific eval helpers (`evalNextPieceExpected`, `evalNnRtRow`, `evalContinuationPair`, etc.) assert/reject mismatched `net.playMode`.
   - **State sets:** `SRSTV002` remains 100% shared.
4. **100% read compatibility with all active existing checkpoints on disk:**
   - Verified across all 115 existing `.nn.bin` files (bytes `[29..31] == 0`) and all 5 existing `SRDIG001`/`SRDIGT01` files (`nnbMode == 7`).
   - **Explicitly retired (approved by user):** Legacy NNB `SRTBN001` (`V(b, cur)`, `--convert-vcur-to-vprev`, `openLegacyV1`) and NNB `Scalar` `V(b)` mode (`PackedNnbScalarRecord`, `NnbMode::Scalar`, `outDim == 1`, `SoftBoundaryCacheNnb20<Scalar>`, `--project-scalar-from`, `--project-scalar-nn`).
5. **Single `featureVersion = 3` (335 inputs) + self-describing `level` in `TinyNnHeader`:**
   - Keep `TinyNnHeader` at 32 bytes by splitting its unused upper 3 bytes of `uint32_t rngMode` (guaranteed `0` in all existing files on little-endian macOS/Linux) into:
     - `uint8_t rngMode;` (`0` = Uniform, `1` = Nes)
     - `uint8_t level;` (`0` = legacy/unspecified; `18`, `19`, or `29` for speed-tagged nets)
     - `uint16_t reserved;` (`0`, strictly rejected if non-zero on load)
   - `featureVersion = 2` → `inDim = 272` (legacy v2).
   - `featureVersion = 3` → `inDim = 335` (`[0..271]` + 63 dig/surface/reachability features where `[329..334]` use exact signed `int` `piece_ranges.cpp` 10 Hz `"X....."` caps for `g = 3` [L18], `g = 2` [L19, bit-identical to existing NNB `v3` checkpoints], and `g = 1` [L29, where signed caps go negative and `left5Blocked`/`leftLBlocked` are legitimately `1.0f` on empty boards]).
   - **Level validation:** Loaders reject `hdr.reserved != 0`, `hdr.level ∉ {0, 18, 19, 29}`, `net.trainedLevel != 0 && net.trainedLevel != targetLevel`, and legacy `net.featureVersion == 3 && net.trainedLevel == 0 && targetLevel != 19` (since all legacy `v3` files on disk are L19).
   - **Default for newly trained general NNUEs:** `--feature-version=3` (`335` inputs, stamping `hdr.level = tb.level()`, auto-expanding v2 `--init-nn` to v3 with a log line; pass `--feature-version=2` explicitly to stay v2; reject `v3 → v2`).
6. **Widened Dig Suite (`SRDIG002`) & Dig Teacher (`SRDIGT02`) — stationary regimes (`SRTBV004` + `SRTBN002`), exact zero-padding LP64 layouts:**
   - Exact zero-padding headers (`static_assert` on sizes, matching `TablebaseHeaderV4` rules, NB RT fields zeroed for NNB and strictly validated against `--tb` on load):
     - `DigSuiteHeader` (`SRDIG002`, **72 bytes**): `char magic[8]` [0..7], 12×`uint32_t` (`version`, `count`, `playMode`, `level`, `rngMode`, `discountMode`, `reactionTimeFrames`, `numDasBuckets`, `moveFlags`, `dpadGapFrames`, `rotGapFrames`, `quicktapDelayFrames`) [8..55], `double gamma` [56..63], `uint64_t harvestSeed` [64..71].
     - `DigTeacherHeader` (`SRDIGT02`, **88 bytes**): `char magic[8]` [0..7], 14×`uint32_t` (`version`, `numDecisions`, `totalMoves`, `playMode`, `level`, `rngMode`, `discountMode`, `reactionTimeFrames`, `numDasBuckets`, `moveFlags`, `dpadGapFrames`, `rotGapFrames`, `quicktapDelayFrames`, `reserved0`) [8..63], `double gamma` [64..71], `uint64_t harvestSeed` [72..79], `uint32_t rolloutHorizon` [80..83], `uint32_t rolloutCount` [84..87].
   - Compact zero-padding per-record layouts (`static_assert` on exact sizes):
     - `DigState20` (`SRDIG002`, **52 bytes**): `uint16_t rows[20]`, `int8_t curPiece`, `int8_t prevPiece` (`-1` for NB; `0..6` or `-1` opening for NNB), `int8_t nextPiece` (`-1` for NNB; `0..6` for NB), `int8_t dasCharge` (`16` for NNB; `0..16` for NB), `uint16_t lines` (`0` for stationary; reserved for future FH), `uint8_t maxHeight`, `uint8_t numHoles`, `uint32_t sourceGame`.
     - `DigTeacherDecisionRec` (`SRDIGT02`, **64 bytes = 1 cache line**): `uint16_t rows[20]`, `uint32_t moveOffset`, `uint16_t moveCount`, `int8_t curPiece`, `int8_t nextPiece` (`-1` for NNB; `0..6` for NB), `int8_t dasCharge` (`16` for NNB; `0..16` for NB), `uint8_t crisisTier` (`1..3`), `uint8_t hasRolloutQ`, `uint8_t reserved0`, `uint16_t lines` (`0` for stationary), `uint16_t reserved1`, `uint32_t sourceGame`, `float vParentBellman`.
     - `DigTeacherMoveRec` (`SRDIGT02`, **56 bytes — bit-identical layout to `SRDIGT01`!**): `uint16_t afterRows[20]`, `uint8_t linesCleared`, `uint8_t flags` (`IN_TB`/`TERMINAL`/`SUPERVISED`), `uint8_t endingDasBucket` (`0` for NNB; `0..K-1` for NB `V_RT`), `uint8_t reserved0`, `float contBellman`, `float qBellman`, `float qRollout`.
   - Readers seamlessly load legacy `SRDIG001` and `SRDIGT01` (rejecting `hdr.nnbMode != 7U`, setting `playMode = NoNextBox`, `nextPiece = -1`, `dasCharge = 16`, `lines = 0`, `endingDasBucket = 0`).
   - Phase U-5 scopes `SRDIG002`/`SRDIGT02` cleanly to stationary regimes (`SRTBV004` and `SRTBN002`) and explicitly rejects `SRTBS001` until FH dig headers/normalization are designed.
7. **Incremental buildability & transitional shims (Phases U-0..U-5):**
   - Never introduce circular `#include "nnb/..."` dependencies from top-level `experimental/das_tablebase/`.
   - Keep thin `using`-forwarder shims in `nnb/*.hpp` (`nnb_cli_utils.hpp`, `nnb_eval_20row.hpp`, `nnb_io_20row.hpp`, `nnb_nnue_20row.hpp`, `nnb_solver_20row.hpp`) as each header is promoted upward so both NB and NNB targets build and pass 100% of tests at every single phase until Phase U-6 deletes `nnb/`.
8. **Verification & Review Gate after EVERY phase:**
   - `npm run format_cpp`
   - Compile all affected binaries with `-Wall -Wextra` (zero warnings)
   - Run `./build/das_tb_test` (and `./build/nnb_tb_test` until Phase U-6), `npm run cpp_test_unit`, `npm run precompute_static_lint`
   - Parallel **3-reviewer gate (Logic, Perf & Scale, Readability)** on every non-trivial phase diff before advancing.
   - Independently revertible local commits per phase (qualitative messages prefixed `T-U<N>:`; never push).

---

## 1. Target Unified File & Binary Layout

### Shared Core Headers (`experimental/das_tablebase/`)
| Header | Responsibility | Absorbs / Replaces |
|---|---|---|
| `cli_utils_20row.hpp` *(new)* | Strict CLI parsing (`parseStrictInt`, `parseStrictDouble`, `parseStrictNonNegDoubleOrInf`, `tryPrefix`, `markUniqueFlag`, `parseNonEmptyPath`, `parseAllOutPly2TopK`, `parsePly3Beam`, `parsePlayMode`) | `nnb/nnb_cli_utils.hpp` + copy-pasted parsers in 6 NB CLIs |
| `core_20row.hpp`, `board_key.hpp`, `das_rt_move_gen.hpp` | Unchanged physics, `K16-Opt2c`, 10 Hz & RT move gen; add `PlayMode` enum to `core_20row.hpp` | — |
| `eval_adapter.hpp` | Both `chooseEval2PlyMove10Hz` (NB) and `chooseEval1PlyMove10Hz` (NNB) + `parseAggroLevel` / `aggroLevelName` | `nnb/nnb_eval_20row.hpp` |
| `tablebase_io_20row.hpp` | `SRSTV002`, `SRTBV003`, `SRTBV004`, **and `SRTBN002`** (`MappedNnbTablebase`, `IndexedNnbTablebase`, `writeNnbTablebase`, Piece-only `7` floats/board, `loadInputBoardKeysAnyFormat` `SRTBN002` support, atomic `.tmp` writes) | `nnb/nnb_io_20row.hpp` (retires `SRTBN001` & Scalar) |
| `tablebase_fh_20row.hpp` | `SRTBS001` finite-horizon tablebase (clean extension point for future `SRTBSN01` NNB FH) | — |
| `nnue_20row.hpp` | Unified `TinyDasNet` (`PlayMode × isHorizonNormalized`: `SRNNV001`, `SRNNF001`, `SRNNN002`, `SRNNNF01`), `TinyNnHeader` `level` tag, `load`/`loadForMode`/`loadAnyMode`, `featureVersion ∈ {2, 3}` (gravity-aware signed `int` caps for `g ∈ {1, 2, 3}`), `128×64`/`192×64`/`256×64` fast paths, `expandV2ToV3`, `scaledOutputCopy`, atomic `.tmp` saves, `sampleWeight` + `selectBestOnVal` in unified 4-part Adam trainer, `printOodProbes` | `nnb/nnb_nnue_20row.hpp` MLP & trainer (retires `outDim == 1`) |
| `nnb_search_20row.hpp` *(new, Phase U-2)* | NNB staged 1/2/3-ply `chooseHybridNnbMove20`, `evalPostLockExpectimax1Ply`, `evalPostLockExpectimax2PlyBeam`, `NnbSoftBoundaryEval20` (`< 4 KB` stack / zero-heap / `DAS_NN_NOINLINE` contract) | `nnb/nnb_nnue_20row.hpp` search helpers (avoids U-2/U-4 circular include!) |
| `state_gen_20row.hpp` | Templated `mergeFilterAndCap20` & `expandCoreSiblings20` supporting NB (`V3`/`V4`/`FH`) and NNB (`SRTBN002`) via traits; `--allout-ply2-top-k` support | Duplicated ~335 LOC in `nnb/generate_nnb_20row.cpp` |
| `solver_20row.hpp` | Stationary 10 Hz MPI solvers for NB 0-frame (`SRTBV003`) and NNB `V(b, prev)` (`SRTBN002`), sharing `PolicyActionStore20`, dynamic 1024-board chunking, `--init-scale`, `--boundary-scale <= 1.0` | `nnb/nnb_solver_20row.hpp` (retires Scalar & v1 converter) |
| `solver_rt_20row.hpp`, `solver_fh_20row.hpp`, `rt_nn_boundary_20row.hpp` | RT & FH solvers + RT/FH NN distillation samplers (updated for unified `TinyDasNet` v2/v3, `trainedLevel`, `sampleWeight`, plus hybrid ply-3 RT TB-re-entry checker) | — |
| `tbnn_precompute_adapter.hpp` | NB 0f / RT / blended / FH move selectors (updated for v3 `TinyDasNet`) | — |
| `das_engine_20row.hpp` | **Single unified backend entrypoint**: orthogonal `PlayMode` × per-move `UnifiedRouteKind` over symmetric `nb` & `nnb` mode bundles (`UnifiedEngineModels<V3, Rt, Fh, Nnb>`), `usesRtMoveTables()`, plus zero-overhead `Board20` overload for NNB benchmarks | Unifies NB & NNB runtime routing with future FH/transition parity |
| `dig_suite_20row.hpp` *(new)* | `SRDIG002` (52 B `DigState20`, + legacy `SRDIG001` read compat) for stationary NB RT & NNB crisis suites | `nnb/nnb_dig_suite_20row.hpp` |
| `dig_teacher_20row.hpp` *(new)* | `SRDIGT02` (64 B decision / 56 B move, + legacy `SRDIGT01` read compat), NB RT & NNB conversion to weighted `LabeledDecision20`, per-tier `DigVal` evaluation | `nnb/nnb_dig_teacher_20row.hpp` |
| `inspector_routes.hpp` + `inspector.html` | Unified NB + NNB browser inspector routed through `das_engine_20row.hpp` | — |

### Target Unified Binaries & Scripts
| Binary / Script | Unified Scope | Replaces |
|---|---|---|
| `build/generate_20row` | NB (0f / RT / FH / `--seed-eval`) + NNB (`SRTBN002` / `--seed-eval-nnb` / `--allout-ply2-top-k`) | `generate_20row` + `generate_nnb_20row` |
| `build/solve_20row` | Stationary 10 Hz MPI: NB 0-frame (`SRTBV003`) + NNB `V(b, prev)` (`SRTBN002`, `--play-mode=nnb` or auto-detected) | `solve_20row` + `solve_nnb_20row` |
| `build/solve_rt_20row` | Stationary RT (`SRTBV004`, upgraded to `cli_utils_20row.hpp` + `v3` & `trainedLevel` checks) | Unchanged |
| `build/solve_fh_20row` | Finite-horizon DAG (`SRTBS001`, upgraded to `cli_utils_20row.hpp` + `v3` & `trainedLevel` checks) | Unchanged |
| `build/train_nn_20row` | Auto-detects `SRTBV003`/`SRTBV004`/`SRTBS001`/`SRTBN002`; `--feature-version=3` default (`hdr.level = tb.level()`); `--h1`/`--h2`; `--dig-teacher` + `--dig-frac` `(0.0, 0.95]` (auto `selectBestOnVal = false`); `--init-scale`; OOD probes | `train_nn_20row` + `train_nn_nnb_20row` |
| `build/benchmark_20row` | Unified NB + NNB via `das_engine_20row.hpp` (`--play-mode=nb|nnb`, `--mode=l19|l18|l19-28|full18`, canonical `--agent=tbnn|eval1ply|eval2ply|precompute|tbnn-precompute`, NNB 2-ply/3-ply beam flags, `empPerLine975`/`985`) | `benchmark_20row` + `benchmark_nnb_20row` |
| `build/dig_benchmark_20row` | Unified stationary NB RT + NNB Dig Crisis Suite harvester & evaluator (`SRDIG002` + `SRDIG001` read) | `dig_benchmark_nnb_20row` |
| `build/harvest_dig_teacher_20row` | Unified stationary NB RT + NNB pure-Bellman (and optional NNB rollout) digout teacher harvester (`SRDIGT02`) | `harvest_dig_teacher_nnb_20row` |
| `build/das_inspector` | Unified NB + NNB browser inspector (simultaneous NB + NNB loading, live `playMode=nb|nnb` toggle) | `das_inspector` |
| `build/das_tb_test` | Unified unit & integration test suite (all 30 NB suites + all retained NNB suites + NB dig/v3 tests) | `das_tb_test` + `nnb_tb_test` |
| `experimental/das_tablebase/remote_tb.sh` + `hetzner_cloud_init.yaml` | Single Hetzner CCX orchestration CLI supporting all unified binaries and `data/{l18,l19,fh,l19_nnb,...}` | `nnb/remote_nnb.sh` + `nnb/hetzner_cloud_init.yaml` |

---

## 2. Phased Execution Plan

### Phase U-0: Shared Foundations, Legacy Retirement, & Unified Cloud Script
Zero risk to existing NB/NNB behavior; clears dead code before merging core headers.

- [x] **U-0.1 — Shared `cli_utils_20row.hpp` & `PlayMode` enum:**
  - Add `enum class PlayMode : uint8_t { NextBox = 0, NoNextBox = 1 }` (`playModeName`, `parsePlayMode`) to `core_20row.hpp` (`namespace das`).
  - Create `experimental/das_tablebase/cli_utils_20row.hpp` from `nnb/nnb_cli_utils.hpp`, adding `parseStrictNonNegDoubleOrInf` and re-exporting `using das::parsePlayMode;` (avoiding duplicate definitions); leave thin `using`-forwarder shim in `nnb/nnb_cli_utils.hpp`.
- [x] **U-0.2 — Merge `nnb_eval_20row.hpp` into `eval_adapter.hpp`:**
  - Move `chooseEval1PlyMove10Hz`, `parseAggroLevel`, and `aggroLevelName` into `eval_adapter.hpp`; leave thin `using`-forwarder shim in `nnb/nnb_eval_20row.hpp`.
- [x] **U-0.3 — Retire `SRTBN001` (`V(b, cur)`) & `NnbMode::Scalar` (`V(b)`) across all `nnb/` files:**
  - Remove `NNB_TB_V1_LEGACY_MAGIC`, `openLegacyV1`, `convertNnbVcurV1ToVprevV2File`, `--convert-vcur-to-vprev`, `NnbMode::Scalar`, `PackedNnbScalarRecord`, `SoftBoundaryCacheNnb20<Scalar>`, `projectNnbPieceToScalarFile`, `--project-scalar-from`, `--project-scalar-nn`, and `outDim == 1` paths across `nnb_io_20row.hpp`, `nnb_solver_20row.hpp`, `nnb_nnue_20row.hpp`, `nnb_dig_teacher_20row.hpp` (require `hdr.nnbMode == 7U` on `SRDIGT01`), all 6 `nnb/*.cpp` CLIs, and `nnb_tb_test.cpp` (keep strict rejection tests proving `SRTBN001` and `valuesPerBoard != 7` are rejected!).
- [x] **U-0.4 — Unify Remote VM Compute (`remote_tb.sh` + `hetzner_cloud_init.yaml` + `docs/remote_vm_compute.md`):**
  - Move & generalize `nnb/remote_nnb.sh` → `experimental/das_tablebase/remote_tb.sh` (updating `REPO_ROOT` depth from `../../..` to `../..`!) and `nnb/hetzner_cloud_init.yaml` → `experimental/das_tablebase/hetzner_cloud_init.yaml` (leaving 14 files in `nnb/` for U-6.2).
  - Support `--scope=all|nb|nnb` in `build`, generalize `push`/`pull`/`ls-data` to `<subdir>/<file>`, migrate `TB_REMOTE_*` (honoring legacy `NNB_REMOTE_*` fallback) and `# >>> stackrabbit-tb:...` SSH config block cleanup (replacing any existing `# >>> stackrabbit-nnb:...` block cleanly so `~/.ssh/config` never duplicates), generic `tb-<job>` tmux sessions & `.tb_cloud_init_done` sentinel, and include all binaries (including `dig_benchmark_*` and `harvest_dig_teacher_*`).
  - Update [docs/remote_vm_compute.md](../remote_vm_compute.md).
- [x] **U-0.5 — Phase U-0 Verification & 3-Reviewer Sign-Off:**
  - `npm run format_cpp`, rebuild all NB & NNB binaries (`-Wall -Wextra -Werror`), `./build/das_tb_test`, `./build/nnb_tb_test`, `npm run cpp_test_unit`, `npm run precompute_static_lint`, `bash -n experimental/das_tablebase/remote_tb.sh`, parallel Logic / Perf / Readability review (0 HIGH; all MEDIUM & LOW fixed: `nproc`-capped parallel builds & batched `cmd_push` in `remote_tb.sh`, anchored `tmux -t =` targets & legacy `nnb-` collision guard, `lookupContinuation` bounds check, `nnbMode=1` hostile test, stale comment/label cleanups), commit `T-U0: ...`.

---

### Phase U-1: Unified NNUE Core (`nnue_20row.hpp`) — `featureVersion = 3`, `level` Header Tag, `192×64`, `sampleWeight`, & `SRNNN002`
The highest-leverage shared core change: makes `TinyDasNet` the single NNUE engine for NB stationary, NB FH, and NNB.

- [x] **U-1.1 — Add `level` tag to `TinyNnHeader`, single `featureVersion = 3` (`g ∈ {1, 2, 3}`), & audit all hardcoded `NN_INPUT_DIM` sites:**
  - Split `TinyNnHeader::rngMode` into `uint8_t rngMode; uint8_t level; uint16_t reserved;` (`sizeof(TinyNnHeader) == 32` unchanged; reject `reserved != 0` and `level ∉ {0, 18, 19, 29}` on load).
  - Port outlined `DAS_NN_NOINLINE extractV3Suffix20(rows, out, int gravity)` into `nnue_20row.hpp` with exact signed `int` `piece_ranges.cpp` 10 Hz `"X....."` caps for `g = 3` (L18), `g = 2` (L19, bit-identical to `extractNnbV3Suffix20`), and `g = 1` (L29, noting `left5Blocked`/`leftLBlocked == 1.0f` on empty boards at 1G 10 Hz).
  - Add `NN_INPUT_DIM_V2 = 272`, `NN_INPUT_DIM_V3 = 335`, `NN_MAX_INPUT_DIM = 335`, `nnInputDimForFeatureVersion(fv)`, and `nnLevelMatches(net, targetLevel)` (rejecting `trainedLevel != 0 && trainedLevel != targetLevel` AND legacy `featureVersion == 3 && trainedLevel == 0 && targetLevel != 19`).
  - **Audit & update every hardcoded `NN_INPUT_DIM` site in `nnue_20row.hpp` and `train_nn_20row.cpp`** (`computeHiddenFixed`, `evalAll`, `evalAllRt`, `evalPiece`, `evalPieceBucket`, `evalBucket`, `forwardOutputLarge`, `parentX`, `candX` stride `m * inDim`, `WorkerTrainScratch::ensureCands(n, inDim)`, `evaluateNnOnDecisions20Unchecked`, `evaluateNnSplitOnDecisions20`, `totalParams(inDim, ...)`), keeping `v2` hot stack frames unchanged.
- [x] **U-1.2 — Unify `TinyDasNet` (`SRNNV001` / `SRNNF001` / `SRNNN002` / `SRNNNF01`) with API-enforced mode isolation:**
  - Orthogonal fields on `TinyDasNet`: `PlayMode playMode = PlayMode::NextBox;`, `bool isHorizonNormalized = false;`, `uint8_t trainedLevel = 0;`, `uint32_t featureVersion = NN_FEATURE_VERSION_V2;`, `int inDim = NN_INPUT_DIM_V2;`, plus `int v3Gravity() const noexcept` (`trainedLevel == 18 ? 3 : (trainedLevel == 29 ? 1 : 2)`).
  - Keep `TinyDasNet::load(path, err)` strictly `PlayMode::NextBox` (`SRNNV001`/`SRNNF001`); add `loadForMode(path, PlayMode, err)` and `loadAnyMode(path, err)`. Guard mode-specific eval methods against mismatched `playMode`, and add `&& net.playMode == PlayMode::NextBox` inside `nnSupportsDasBuckets` (`rt_nn_boundary_20row.hpp`) so all RT helpers reject NNB `outDim == 7` nets in one place.
  - Make `TinyDasNet::computeHidden` `public:`, add `computeHiddenFixed<192, 64>` alongside `<128, 64>` and `<256, 64>`, `forwardFeaturesSlot` (on `NnbDasNet` shim; canonical `forwardFeaturesOutput` + `evalNnbAll` on `TinyDasNet`), `expandV2ToV3(uint8_t targetLevel = 0)` (stamping `trainedLevel = targetLevel` when non-zero so legacy L18 v2 nets expand cleanly into L18 v3!), **both** `scaledOutputCopy(double scale)` (preserving `isHorizonNormalized`) and `scaledOutputCopy(double scale, bool horizonNormalized)` overloads (both with per-weight `std::isfinite` verification), and `printOodProbes`.
  - Upgrade `TinyDasNet::save()` to atomic `.tmp.<pid>` + `rename` with error reporting.
- [x] **U-1.3 — Unify weighted multi-task training (`sampleWeight`, `selectBestOnVal`, branch-free `outIdx`, perf parity) in `nnue_20row.hpp`:**
  - Add `float sampleWeight = 1.0f;` to `LabeledDecision20` (packed to `272` bytes) and `bool isTerminal = false;` to `LabeledMoveCand20` (uses existing padding, keeps `sizeof(LabeledMoveCand20) == 64`).
  - Add `PlayMode playMode = PlayMode::NextBox;`, `uint32_t featureVersion = NN_FEATURE_VERSION_V2;`, `uint8_t level = 0;`, and `bool selectBestOnVal = true;` to `NnTrainConfig20`.
  - **Strict training entry guards:** In `trainTinyDasNet`, require `cfg.level ∈ {18, 19, 29}` whenever `cfg.featureVersion == 3` (stamping `net.trainedLevel = cfg.level` BEFORE feature extraction starts so L18 `v3` training uses `g = 3` caps from Epoch 1!), reject `playMode == NoNextBox && outDim != NUM_PIECES`, and reject any `warmStart` mismatch (`playMode`, `featureVersion`, `outDim`, or cross-level `warmStart->trainedLevel != 0 && cfg.level != 0 && warmStart->trainedLevel != cfg.level`).
  - **Prevent silent slot-0 misrouting & stale `bestQStar`:** In `validateDecisionOutIdx20`, accept `PlayMode`, validate `std::isfinite(d.sampleWeight) && d.sampleWeight >= 0.0f`, and **strictly reject `mv.outIdx == NN_OUT_IDX_NEXT_PIECE` when `playMode == PlayMode::NoNextBox`** (all NNB samplers & test fixtures set `mv.outIdx = static_cast<uint8_t>(d.curPiece)` explicitly — keeping `computeBatchSliceLossAndGrad` branch-free across NB 0f, NB RT, NB FH, and NNB!). Compute `bestTrueQ = max_m mv.qStar` on the fly inside `evaluateNnOnDecisions20Unchecked` and `evaluateNnSplitOnDecisions20` (and still populate `d.bestQStar`).
  - **Training perf parity:** Switch `computeBatchSliceLossAndGrad` from its unspecialized `forwardHidden` lambda to NEON-tiled `net.computeHidden(...)`, and skip non-logged `valData` evaluation epochs when `!cfg.selectBestOnVal`.
  - Refactor `nnb/nnb_nnue_20row.hpp` so `nnb::NnbDasNet` is a thin derived shim over `das::TinyDasNet` with an implicit converting constructor `NnbDasNet(TinyDasNet)` and `.load()` calling `loadForMode(..., PlayMode::NoNextBox, ...)`, and have the temporary `trainNnbDasNet` shim set `cfgCopy.playMode = PlayMode::NoNextBox`, `cfgCopy.featureVersion = targetFv`, `cfgCopy.level = (targetFv == 3 && cfg.level == 0) ? 19 : cfg.level`, and `cfgCopy.selectBestOnVal = false` (deleting the duplicate MLP & Adam trainer with zero breakage in `nnb/` tests and CLIs).
- [x] **U-1.4 — Phase U-1 Verification & 3-Reviewer Sign-Off:**
  - Add unit tests in `das_tb_test.cpp`: `L18`/`L19`/`L29` `v3` caps exact match against `getPieceRangeContext`, `TinyNnHeader` `reserved != 0` / invalid `level` / legacy-`v3`-on-L18 rejection, `computeHiddenFixed<128/192/256, 64>` reading all 335 inputs (not truncated at 272), `v3` finite-difference gradient check with `sampleWeight` (both NB `outDim = 14` and NNB `outDim = 7`), `expandV2ToV3() → expandedToBuckets() → scaledOutputCopy()` output preservation, `selectBestOnVal = false` retaining digout progress, strict `SRNNV001`/`SRNNF001`/`SRNNN002`/`SRNNNF01` cross-load rejection, and bit-identical inference on an existing NNB `SRNNN002` `v3` checkpoint.
  - Run `das_tb_test`, `nnb_tb_test`, `cpp_test_unit`, `precompute_static_lint`, parallel 3-reviewer sign-off (Logic PASS 0H/0M/2L, Perf PASS 0H/0M/4L, Readability 0H/2M/4L; all MEDIUM & key LOW fixed & re-verified), commit `T-U1: ...`.

---

### Phase U-2: Unified Tablebase I/O (`SRTBN002`), `nnb_search_20row.hpp`, & Unified State Generation (`generate_20row`)
Promotes `SRTBN002` and NNB search cleanly before unifying state generation (zero circular includes!).

- [x] **U-2.1 — Promote `SRTBN002` (Piece-only `V(b, prev)`) into `tablebase_io_20row.hpp`:**
  - Move `NnbTablebaseHeader`, `PackedNnbPieceRecord`, `writeNnbTablebase`, `MappedNnbTablebase`, `IndexedNnbTablebase` into `tablebase_io_20row.hpp` (strictly requiring `magic == "SRTBN002"` and `valuesPerBoard == NUM_PIECES`, rejecting `SRTBN001`/`SRTBV003`/`SRTBV004`/`SRTBS001` and `valuesPerBoard != 7`).
  - Add a uniform `bool lookupContinuation(BoardKey key, int prevPiece, double &outVal) const noexcept` method to **both** `IndexedNnbTablebase` and `MappedNnbTablebase` so templated NNB search works identically for in-RAM benchmarks and `mmap` `das_inspector`!
  - Add `SRTBN002` support to `loadInputBoardKeysAnyFormat` (rejecting `SRTBN001` / `valuesPerBoard != 7`) and upgrade NB `writeTablebaseV3`/`writeTablebaseV4` to use a shared atomic `.tmp.<pid>` + `rename` helper.
  - Replace `nnb/nnb_io_20row.hpp` with a thin `using`-forwarder shim until Phase U-6.
- [x] **U-2.1b — Extract templated `experimental/das_tablebase/nnb_search_20row.hpp`:**
  - Move NNB's staged 1/2/3-ply `HybridSearchCtx20<NnbTbType>`, `chooseHybridNnbMove20<NnbTbType>`, `evalPostLockExpectimax1Ply<NnbTbType>`, `evalPostLockExpectimax2PlyBeam<NnbTbType>`, and `NnbSoftBoundaryEval20` out of `nnb/nnb_nnue_20row.hpp` into top-level `experimental/das_tablebase/nnb_search_20row.hpp`, templated on `typename NnbTbType` (supporting both `IndexedNnbTablebase` and `MappedNnbTablebase` while preserving the `< 4 KB` stack / zero-heap / `DAS_NN_NOINLINE` contract; `nnb/nnb_nnue_20row.hpp` re-exports via `using`).
- [x] **U-2.2 — Templatize `state_gen_20row.hpp` & unify `generate_20row.cpp`:**
  - Replace hardcoded NB TB `static_assert`s in `mergeFilterAndCap20` and `expandCoreSiblings20` with a tiny trait/adapter so `IndexedNnbTablebase` uses the exact same 5-tier eviction (`TIER_EMPTY..TIER_PRIOR_FILLER`), `nn-error` priority, and sibling expansion code with zero duplication.
  - Fold `generate_nnb_20row.cpp` into `generate_20row.cpp`:
    - Auto-detect `SRTBN002` on `--tb`, or explicit `--play-mode=nnb` / `--seed-eval-nnb`.
    - Support `--allout-ply2-top-k=K|all` cleanly in `generate_20row.cpp`.
    - Migrate `generate_20row.cpp` CLI parsing to `cli_utils_20row.hpp` (duplicate-flag rejection) and enforce `nnLevelMatches`.
- [x] **U-2.3 — Phase U-2 Verification & 3-Reviewer Sign-Off:**
  - Verify `1T == 4T` determinism for both NB and NNB modes in `generate_20row`, verify hostile-flag rejection (`--play-mode=nnb` with `SRTBV004`, `--seed-eval` with `--play-mode=nnb`, `--allout-ply2-top-k` validation), run `das_tb_test`, `nnb_tb_test`, `cpp_test_unit`, `precompute_static_lint`, parallel 3-reviewer sign-off (Logic PASS 0H/0M/3L, Perf 0H/1M/3L, Readability 0H/3M/3L; all MEDIUM & key LOW fixed & re-verified), commit `T-U2: ...`.

---

### Phase U-3: Unified Stationary 10 Hz Solver (`solver_20row.hpp` + `solve_20row.cpp`)
Merges `nnb_solver_20row.hpp` + `solve_nnb_20row.cpp` into `solver_20row.hpp` + `solve_20row.cpp`.

- [x] **U-3.1 — Merge `solve20NnbMPI` (`V(b, prev)` only) into `solver_20row.hpp`:**
  - Share `SolveConfig20`, `SolveResult20`, `SoftMcResult20`, `MaxValueBoardSummary20`, `PolicyActionStore20`, `PersistentWorkerPool`, and dynamic 1024-board atomic chunking across both NB 0-frame and NNB solvers.
  - Keep `--init-scale` and `--boundary-scale` in `SolveConfig20`, enforcing Section 0 `boundaryScale <= 1.0` guard (update `nnb_tb_test.cpp` Case C from `boundaryScale = 1.35` to `0.85` and add an explicit `boundaryScale > 1.0` rejection test per `AGENTS.md`).
  - Replace `nnb/nnb_solver_20row.hpp` with a thin `using`-forwarder shim until Phase U-6.
- [x] **U-3.2 — Unify `solve_20row.cpp` (`--play-mode=nb|nnb`) & polish `solve_rt_20row` / `solve_fh_20row`:**
  - Support `--play-mode=nnb` in `solve_20row.cpp` (auto-detected if `--in` / `--init` is `SRTBN002` or `--boundary-nn` is `SRNNN002`; reject cross-mode conflicts and reject `--boundary-ply=2` in NNB mode) using `cli_utils_20row.hpp`.
  - Upgrade `solve_rt_20row.cpp` and `solve_fh_20row.cpp` to `cli_utils_20row.hpp`, `nnLevelMatches(nn, level)`, `playMode == PlayMode::NextBox`, and `v3` boundary NN support. In `solver_fh_20row.hpp::hashBoundaryNnAndMargin64`, mix `featureVersion` and `v3Gravity()` **only when `net->featureVersion != NN_FEATURE_VERSION_V2`** (preserving 100% hash compatibility with existing v2 `.graph.bin` caches while preventing v3 L18/L19 cache collisions!).
- [x] **U-3.3 — Phase U-3 Verification & 3-Reviewer Sign-Off:**
  - Pin exact NNB MPI oracle parity & Soft-MC parity in `das_tb_test.cpp`, verify `solve_20row --play-mode=nnb` matches prior `solve_nnb_20row` bit-for-bit on a synthetic test TB, add `solve_rt_20row` / `solve_fh_20row` smoke tests with a `v3` boundary NNUE, run all tests & lint, parallel 3-reviewer sign-off (Logic 0H/1M/3L, Perf 0H/1M/2L, Readability 0H/3M/4L; all MEDIUM & key LOW fixed & re-verified), commit `T-U3: ...`.

---

### Phase U-4: Unified Engine Router (`das_engine_20row.hpp`), Unified `benchmark_20row`, & Unified `das_inspector`
Makes `PlayMode` (`NextBox` vs. `NoNextBox`) a first-class input parameter to the single backend entrypoint.

- [x] **U-4.1 — Make `das_engine_20row.hpp` Orthogonal Across `PlayMode` × Per-Move `UnifiedRouteKind`:**
  - Parameterize `UnifiedEngineModels<V3TbType, RtTbType, FhTbType, NnbTbType>` with two symmetric per-mode bundles:
    - `nb`: `dualRegime`, `primary` (L18) & `l19Plus` (L19+), each holding `{ v3Tb, rtTb, fhTb, nn, nnFh, gamma, discountMode, statEmptyVal }`.
    - `nnb`: `dualRegime`, `primary` (L18) & `l19Plus` (L19+), each holding `{ nnbTb, nn, nnFh, gamma, discountMode, statEmptyVal }` (dedicated `UnifiedNnbRegimeModels<NnbTbType>` so NB `SRTBS001` pointers can never be confused with future `SRTBSN01` NNB FH!).
  - Keep `PlayMode playMode` and per-move `UnifiedRouteKind kind` (`Stationary0f`, `StationaryRt`, `TransBlend`, `FiniteHorizon`) orthogonal on `UnifiedRouteDecision` with separate typed active pointers (`const NbRegime *nbActive`, `const NnbRegime *nnbActive`) and `bool usesRtMoveTables() const noexcept { return playMode == PlayMode::NextBox && kind != UnifiedRouteKind::Stationary0f; }`. Update all existing callers (`benchmark_20row.cpp`, `inspector_routes.hpp`, `das_tb_test.cpp`) in lockstep.
  - Extend `UnifiedEngineConfig` with `PlayMode playMode = PlayMode::NextBox;`, `int nnbAllOutPly2TopK = 0;`, `int nnbAllOutPly3BeamK1 = 0;`, `int nnbAllOutPly3BeamK2 = 0;`.
  - Extend `TbNnPrecomputeResult` / `UnifiedMoveResult` with `bool anyPly1InTb = false;` (`meta.anyInTbOverall` — needed by Phase U-5 NB Tier-1 crisis detection!), `bool usedPly2 = false;`, `bool ply2HasTbBranch = false;`, `bool ply3HasTbBranch = false;`, `double chosenScore = 0.0;`, `Board20 afterBoard = Board20::empty();`.
  - In `chooseUnifiedDasMove`: allow `nextPieceIdx == -1` for `NoNextBox` and reject `nextPieceIdx < 0` for `NextBox`; add a zero-overhead `Board20` overload (`chooseUnifiedDasMoveBoard20`) that skips `GameState` construction so NNB benchmarks keep pure-`Board20` speed while still routing through `das_engine_20row.hpp`.
- [x] **U-4.2 — Unify `benchmark_20row.cpp` (absorbing `benchmark_nnb_20row.cpp`):**
  - Canonical CLI contract:
    - `--play-mode=nb|nnb` (auto-detected when `--tb` is `SRTBN002` or `--nn` is `SRNNN002`; explicit conflict error if flags disagree).
    - `--agent=tbnn` works for **both** NB and NNB (plus `--agent=eval1ply` for NNB and `--agent=eval2ply|precompute|tbnn-precompute` for NB; reject NB-only agents under `--play-mode=nnb` and `eval1ply` under `--play-mode=nb`).
    - When `--play-mode=nnb` and `--mode` is omitted, default to stationary `--mode=l19` (preserving NNB workflow ergonomics while keeping NB defaults untouched); support `--allout-ply2-top-k=K|all`, `--allout-ply3-beam=K1xK2`, and `empPerLine975`/`empPerLine985` reporting.
  - Route NNB benchmark games through `das::chooseUnifiedDasMoveBoard20(...)`.
- [x] **U-4.3 — Unify `das_inspector` (`inspector_routes.hpp`, `inspector_server.cpp`, `inspector.html`):**
  - Support `--tb-nnb` / `--nn-nnb` (and auto-detect `SRTBN002`/`SRNNN002` on `--tb`/`--nn`), `--allout-ply2-top-k`, `--allout-ply3-beam`, and per-request `playMode=nb|nnb` query param so one running inspector server can inspect NB, NNB, or toggle between both live.
  - In `playMode=nnb`: display `Post-Lock Values V(b, prev)`, hide/dim the next-piece preview box, show 1-ply / 2-ply `allOut` / 3-ply beam move breakdown & `eval1ply` comparison, and support `/step-disagreement` in NNB mode.
- [x] **U-4.4 — Phase U-4 Verification & 3-Reviewer Sign-Off:**
  - Unit tests: `chooseUnifiedDasMove` rejecting `nextPiece < 0` in NB mode and accepting `nextPiece == -1` in NNB mode, `usesRtMoveTables()` checks, `inspector_routes.hpp` NNB `/ping`, `/state-info`, `/moves`, `/step-disagreement`, and dual NB+NNB transactional `/reload` rollback when either mode's path is invalid; live smoke test of `das_inspector` on both champions (`bp15m_pl95_r2 + dig5b2_r4_v3_192_warm` and the 3-TB NB champion); `das_tb_test`, `nnb_tb_test`, `cpp_test_unit`, `precompute_static_lint`, parallel 3-reviewer sign-off (Perf 1H/0M/3L, Logic 0H/4M/3L, Readability 0H/3M/4L; HIGH & all MEDIUM & key LOW fixed & re-verified), commit `T-U4: ...`.

---

### Phase U-5: Unified Dig Crisis Suite (`SRDIG002`), Unified Dig Teacher (`SRDIGT02`), & Unified `train_nn_20row`
Ports NNB's biggest breakthrough — messy-board digout evaluation & iterative pure-Bellman distillation — to **stationary Next-Box (`SRTBV004`, L18 & L19)** while unifying all 3 CLIs.

- [x] **U-5.1 — Unified `dig_suite_20row.hpp` (`SRDIG002` + `SRDIG001` read compat) & `dig_benchmark_20row.cpp`:**
  - Implement `SRDIG002` with exact header regime metadata (`playMode`, `level`, `reactionTimeFrames`, `numDasBuckets`, `MoveSearchConfig` rules, `rngMode`, `discountMode`, `gamma`, `harvestSeed`) and 52-byte `DigState20` (`prevPiece = -1` for NB; `nextPiece = -1, dasCharge = 16` for NNB; `lines = 0`). Auto-load legacy `SRDIG001`.
  - Explicitly reject `SRTBS001` (stationary regimes only in U-5).
  - `--mode=harvest` & `--mode=eval`:
    - **NNB (`SRTBN002`):** identical to `dig_benchmark_nnb_20row.cpp` (triple-miss `allOut && !ply2TB && !ply3TB`, graded via authoritative `V_TB(b', cur) >= recoveryThreshold`).
    - **NB (`SRTBV004` + `DasRtMoveTables`):**
      - Implement a hybrid ply-3 RT TB-re-entry checker (bounded beam using `DasRtMoveTables` + `rtTb` at ply-3 leaves, analogous to NNB's `evalPostLockExpectimax2PlyBeam`) so **Tier 1** (`allOut` with ply-2 TB2 re-entry), **Tier 2** (double-miss with ply-3 TB3 re-entry), and **Tier 3** (triple-miss) are defined cleanly on actual `(curPiece, nextPiece, dasCharge)`.
      - Define NB RT playability via `DasRtMoveTables` (`nCells >= 2` at `dasCharge` and at least one ply-1 move leaves `nextPiece` spawn-legal at its ending DAS).
      - `--mode=eval` fixes step-0 `(curPiece, nextPiece, dasCharge)` from `DigState20` at `reactionTime = hdr.reactionTimeFrames` (e.g., `18`, NOT `zeroRt = true`, since `DigState20` captures mid-game crises), samples paired future piece streams starting from `rng.sampleNextPiece(rngMode, nextPiece)`, and grades recovery strictly via authoritative `V_RT(b', next, bucket) >= recoveryThreshold` with cluster-robust SE (zero self-grading!).
- [x] **U-5.2 — Unified `dig_teacher_20row.hpp` (`SRDIGT02` + `SRDIGT01` read compat) & `harvest_dig_teacher_20row.cpp`:**
  - Implement `SRDIGT02` (88 B header, 64 B `DigTeacherDecisionRec`, 56 B `DigTeacherMoveRec` bit-identical to `SRDIGT01`, rejecting `hdr.nnbMode != 7U` on legacy `SRDIGT01`, validating `endingDasBucket == 0` for NNB and `< numDasBuckets` for NB RT).
  - Explicitly reject `SRTBS001` (stationary regimes only in U-5).
  - Update `evaluateDigTeacherSplit` to compute `detail::effectiveOutIdx20(net, d, mv)` **per move** (different NB ply-1 cells have different `endingDasBucket`) and extract features with `net.v3Gravity()`.
  - Deterministic 3-phase harvester (`1T == MT` bit-identical):
    - **NNB (`SRTBN002`):** preserves exact T1/T2/T3 (30/30/40%) Bellman + optional `--rollout-n` behavior.
    - **NB (`SRTBV004` + `DasRtMoveTables`):** pure `eval.cpp`-free iterative Bellman harvesting on disjoint seeds (`60,000,000+`), thread-count-independent `BATCH_GAMES = 256`, `zeroRt = true` on game step 0 and `rt = hdr.reactionTimeFrames` on `step >= 1` (capturing only `step >= 1`, requiring `outCfg.ply >= 2` so `!anyPly1InTb && !usedAllOutFallback` is exact Tier 1, updating `dasCharge` from `cells[ridx].bestOverallDas` on exploration steps), balanced T1/T2/T3 quotas (`<= 8`/game):
      - Emits **1 `DigTeacherMoveRec` per unique ply-1 cell** with `endingDasBucket = bestBucketForCell[i]` (matching `sampleDistillDatasetRt20` — avoids `> 256` move overflow and duplicate-cell CE distortion).
      - Labels each ply-1 cell with the **exact `RtDecisionWorkspace` phantom-collapsed RT Bellman operator** from `(b', nextPiece, dasBucketRepresentativeCharge(endingDasBucket, K))` grounded in authoritative `rtTb` + frozen teacher NNUE at leaves (**never** `bestReplyHybrid2PlyRtMultiBucket20`, which lacks mid-air adjustment at ply 2 and underestimates `V_RT`):
        - **T1 (or `--tier2-ply3-k2=0`):** exact 1-step RT Bellman.
        - **T2/T3 (`k2 >= 1`):** depth-consistent 2-step RT beam Bellman — select top-`k2` out-of-TB ply-2 cells globally (guaranteeing `>= 1` unmasked cell when `nCells2 >= 1`), expand **all reachable ending buckets `kb2` in `bucketMask2[j]`** per kept cell via a single multi-DAS `ws3.search` per `p3 ∈ 0..6`, and fill all unexpanded out-of-TB ply-2 cells with a **finite negative sentinel `-1e30`** (never `0.0` or `-inf`) so only in-TB ply-2 cells and top-`k2` expanded 2-step cells compete inside `ws2.chooseAction`.
        - **Decision-wide uniform `outMargin`:** if any ply-1 cell hits a TB leaf (ply-2 on T1, ply-3 on T2/T3), apply `outMargin` across all OUT leaves of all sibling ply-1 cells in that decision; if zero TB leaves are hit anywhere in the decision, evaluate all siblings unmargined (`max(0, V_nn)`).
      - Stores `endingDasBucket` directly so `train_nn_20row` sets `mv.outIdx = nextPiece * K + endingDasBucket`.
      - Game-disjoint train/val split (`sourceGame % valMod == 0`) + per-tier `DigVal` metrics (`MAE`, `bias`, `top1`, `regret`).
- [x] **U-5.3 — Unified `train_nn_20row.cpp` (absorbing `train_nn_nnb_20row.cpp`):**
  - Auto-detects `SRTBV003`, `SRTBV004`, `SRTBS001`, and `SRTBN002` from `--tb` magic (emitting matching `SRNNV001`, `SRNNF001`, or `SRNNN002` with `hdr.level = tbLevel` using `fhTb.levelBand()` for `SRTBS001`).
  - Default `--feature-version=3` (`335` inputs, auto-expanding v2 `--init-nn` via `expandV2ToV3(tbLevel)` with a clear log line; `--feature-version=2` available explicitly; reject `v3 → v2`; warm-start transformation order: `expandV2ToV3(tbLevel)` → `expandedToBuckets` → `scaledOutputCopy`, composing `initScale / scaleDenom` when `--init-scale` is passed with FH warm-start).
  - Supports `--h1=192 --h2=64`, `--dig-teacher=PATH` (`SRDIGT02` or `SRDIGT01`), `--dig-frac=F` in `(0.0, 0.95]` (automatically setting `selectBestOnVal = false` so digout epochs are never discarded by clean-val early stopping!), `--dig-rank-source=bellman|rollout`, `--dig-val-mod=M`, `--init-scale=F`, tiered `DigVal` reporting, and `printOodProbes` for **both NB and NNB**.
  - Strict validation: enforce `loadForMode` + `nnLevelMatches` on `--prefix-nn` (against `prefixTb.level()`), `--guide-nn`, and `--init-nn`; require `--dig-teacher` header (`playMode`, `level`, `rt`, `K`, `MoveSearchConfig`, `rngMode`, `discountMode`, `gamma`) to match `--tb` and reject `--dig-teacher` whenever `!isRtTb && !isNnbTb` (rejecting both `SRTBS001` and `SRTBV003`).
- [x] **U-5.4 — Phase U-5 Verification & 3-Reviewer Sign-Off:**
  - Unit tests in `das_tb_test.cpp`: `SRDIG002` & `SRDIGT02` exact `sizeof` + round-trip + hostile-file rejection (`MoveSearchConfig` / `rt` / `dpadGapFrames` mismatch, `SRDIGT01` `nnbMode != 7` rejection) + `SRDIG001`/`SRDIGT01` backward-compat loading, `1T == 4T` harvest determinism for both NB RT and NNB, NB RT `contBellman` parity against exact `RtDecisionWorkspace` RT Bellman backup, `sampleWeight` gradient parity on NB `V_RT` (`outDim = 14`) and NNB (`outDim = 7`), and end-to-end smoke run of `harvest_dig_teacher_20row` + `train_nn_20row` (`v3`) on tiny synthetic NB L18, NB L19, and NNB TBs.
  - Run `das_tb_test`, `nnb_tb_test`, `cpp_test_unit`, `precompute_static_lint`, parallel 3-reviewer sign-off (Logic PASS 0H/0M/2L, Perf 0H/2M/2L, Readability 0H/3M/6L; all MEDIUM & key LOW fixed & re-verified), commit `T-U5: ...`.

---

### Phase U-6: Unified Tests, Cleanup of `experimental/das_tablebase/nnb/`, & Parity Gate
Final cleanup so zero duplicate code remains in the repository.

- [x] **U-6.1 — Consolidate Tests into `das_tb_test.cpp`:**
  - Port all retained NNB test suites from `nnb/nnb_tb_test.cpp` into `das_tb_test.cpp` (deduplicating any tests already covered in Phases U-1..U-5).
- [x] **U-6.2 — Remove Retired `experimental/das_tablebase/nnb/` Directory:**
  - Delete the remaining 14 superseded files under `experimental/das_tablebase/nnb/` (leaving `experimental/das_tablebase/data/l19_nnb/` gitignored checkpoints completely untouched!).
  - Update `remote_tb.sh` and `docs/remote_vm_compute.md` to reference only the unified binaries and paths.
- [x] **U-6.3 — Final Parity Verification (Validation `seed = 30,000,000` ONLY — Keep `seed = 700,000` Untouched!):**
  - Run clean `-Wall -Wextra -Werror` build + `-DNDEBUG -fsyntax-only` check across all 10 unified binaries (`generate_20row`, `solve_20row`, `solve_rt_20row`, `solve_fh_20row`, `train_nn_20row`, `benchmark_20row`, `dig_benchmark_20row`, `harvest_dig_teacher_20row`, `das_inspector`, `das_tb_test`).
  - Run `./build/das_tb_test` (`47/47` suites, `11,590,252` assertions), `npm run cpp_test_unit` (`80/80`), `npm run precompute_static_lint` (`0` violations).
  - Verify exact score parity on `200g` `seed = 30,000,000` for:
    1. **NB 3-TB Champion** (`l18_rt2_15m` + `rt2_15m` + `fh_l19_eg_15m_r3`, `transBlend=124`, `fhMin=210`).
    2. **NNB 15M Champion** (`bp15m_pl95_r2` + `dig5b2_r4_v3_192_warm`, `2-ply all` and `3-ply 4×4` — 100% bit-for-bit parity vs legacy `benchmark_nnb_20row`).
  - Live `das_inspector` smoke test in both NB and NNB modes.
  - Final parallel **3-reviewer sign-off (Logic 0H/1M/3L, Perf & Scale PASS 0H/0M/4L, Readability PASS 0H/0M/4L; MEDIUM & key LOW fixed & re-verified)**, commit `T-U6: ...`.

---

## 3. Immediate Post-Merge Milestone (Unlocked Right After Phase U-6)

Once Phase U-6 passes, execute **Next-Box `v3` + Iterative Bellman Digout Distillation** (using either local Mac or Hetzner CCX via `remote_tb.sh`):
1. **Level 18 Stationary (`l18_rt2_15m`, `level = 18`, `rt = 18`) — COMPLETE (local Mac `10T`, `data/l18/l18_dig_v3_log.txt`):**
   - [x] Harvested `data/l18/dig_suite_l18_500.dig.bin` (`500` independent NB RT triple-miss states, `seed = 40,000,000`, `2,420` games, `20.7%` yield, `avgMaxH = 10.05`, `avgHoles = 3.83`, `96.8%` `fitsK16`).
   - [x] Ran 3-round pure `eval.cpp`-free Iterative Bellman Bootstrapping (`335 × 192 × 64 → 14`, `featureVersion = 3`, `m = 0.10`, `--tier2-ply3-k2=3`, disjoint seeds `60M / 61M / 62M`):
     - **R1 (`12k` dec, cold `35` ep, `digFrac = 0.50`):** `nn-only` `33.20% → 75.30%`, `2-ply` `68.35% → 90.95%` (`TopOut 26.45% → 7.45%`).
     - **R2 (`12k` dec, warm `20` ep, `lr = 8e-4 → 4e-5`, `digFrac = 0.50`):** `nn-only` `83.00%`, `2-ply` `93.35%` (`TopOut 5.85%`).
     - **R3 (`16k` dec, warm `20` ep, `lr = 8e-4 → 4e-5`, `digFrac = 0.45`, `l18_dig_r3_v3_192_warm.nn.bin`):** `nn-only` **`85.75%`** (`5.853`, `11.05%` TO — matching baseline `15M`-TB `3-ply` `85.90%`!), `2-ply` **`93.60%`** (`6.515`, `5.95%` TO), clean `valMAE = 0.0833`, strictly monotonic OOD (`empty = 8.217`, `H12 = 6.538 > H14 = 2.515 > H16 = 0.559`). *(Also saved `l18_dig_r3_v3_192_d35.nn.bin`, `valMAE = 0.0796`, `2-ply` `93.35%`.)*
   - [x] **Paired `2,000g` Level 18 `0 → 130` Validation (`seed = 30,000,000`, `rt = 18`, `m = 0.10`, `l18_rt2_15m.tb.bin`):**
     - `v3` `192×64` (`l18_dig_r3_v3_192_warm.nn.bin`):
       - `2-ply`: `613,478 ± 2,451` (`92.5%` goal, `150` deaths, `82.0%` TRT) → **`635,689 ± 1,223`** (**`+22,211`**, **`99.0%` goal**, `20` deaths [`-86.7%`], `82.4%` TRT, `96.56%` hit) — beating baseline `3-ply[allout, k=6]`!
       - `3-ply[allout, k=6]`: `628,351 ± 1,686` (`97.2%` goal, `56` deaths, `82.1%` TRT) → **`637,035 ± 1,187`** (**`+8,684`**, **`99.3%` goal**, `14` deaths [`-75.0%`], `82.5%` TRT, `96.65%` hit, `allOut = 0.95%`).
     - `v3` `256×64` 3-stage calibrated (`l18_dig_r3_v3_256_s3_d10.nn.bin`, `valMAE = 0.0571`, `Clean = 0.0482`, Dig `2-ply = 94.20%`, CCX43 `16T`, `data/l18/l18_v3_ccx43_logs.txt`):
       - `2-ply`: **`635,848 ± 1,195`** (`med = 639.5k`, `p90 = 680.2k`, `99.0%` goal, `20` deaths, `82.4%` TRT, `96.64%` hit, `1.279 ms/mv`).
       - `3-ply[allout, k=6]`: **`638,869 ± 947`** (**`+10,518`** vs `v2`, **`99.6%` goal**, **`8` deaths** [`-85.7%` vs `v2`, `-43%` vs `192×64`], `med = 639.9k`, `p90 = 680.6k`, `82.5%` TRT, `96.78%` hit, `allOut = 0.85%`, `1.963 ms/mv`).
   - [x] **Level 18 15M `V_RT` Tablebase Re-Solve (`l18_rt2_15m_v3.tb.bin`) + Matched `256×64` NNUE (`l18_rt2_15m_v3_256_d10.nn.bin`) (CCX43 `16T`, `data/l18/l18_v3_ccx43_logs.txt`):**
     - `solve_rt_20row` (`--policy-cache=ram`, `--boundary-nn=l18_dig_r3_v3_256_s3_d10.nn.bin`, `--boundary-margin=0.18`, `--init=l18_rt2_15m.tb.bin`): converged (`outer = 9`, `inner = 775`, `resid = 6.757e-6`, `3h 28m`), **`E[V(0, full)] = 8.332742`** (`+0.07480` over original `8.257946`), `maxV = 8.6478` (`H=10` `0h` Tetris stack, zero spires), RT Soft-MC `4,000g` `z = 1.85` PASS (`steps = 192.4` vs `213.7`).
     - Matched `256×64` polish (`20` ep, `lr = 3e-4 → 1.5e-5`, `digFrac = 0.10`, `1.0M` clean + `dig_teacher_l18_r3.bin`, `224s`): **`valMAE = 0.0542`** (`Clean = 0.0457`, `Messy = 0.0675`, `RMSE = 0.0908` — dropped immediately from `0.0983 → 0.0943` on Epoch 1), monotonic OOD (`empty = 8.3321`, `H12 = 6.445 > H14 = 1.912 > H16 = 0.007`), Dig Suite `nn-only = 85.50%`, `2-ply = 94.05%` (`RecoveryVal = 6.6283`).
     - Quick `500g` Level 18 `0 → 130` (`seed = 30,000,000`, `3-ply[allout, k=6]`, `m = 0.10`): **`643,496 ± 1,729`** (**`+4,627`** vs `OLD_TB + v3 256×64` `2,000g`, **`+12,695`** vs original `500g` `l18_rt2_15m`), **`med = 643,340`** (`+3.4k`), **`p90 = 691,980`** (`+11.4k`), **`TRT = 83.3%`** (`+0.8%`), `goal = 99.2%` (`496/500`), `hit = 96.75%`. *(Full `2,000g` paired local confirmation queued before locking as default.)*
2. **Level 19 Stationary (`rt2_15m`, `level = 19`, `rt = 18`) — COMPLETE (Step `5.3d`, CCX43 `16T`, `data/l19/l19_v3_ccx43_logs.txt`):**
   - [x] Harvested `dig_suite_l19_500.dig.bin` (`500` triple-miss states, `28.8%` yield, `98.4%` `fitsK16`, `thr = 4.8`), ran 3-round direct `v3` `256×64` digout + `d05` clean polish (`l19_dig_r3_v3_256_d05.nn.bin`, `valMAE = 0.0705`, `Clean = 0.0594`, monotonic OOD, Dig `nn-only` `35.10% → 67.90%` / `2-ply` `56.20% → 79.95%`), re-solved `rt2_15m_v3.tb.bin` (`m = 0.22`, `2h 32m`, `E[V(0)] = 6.680965`, Soft-MC `z = 0.08` PASS), and distilled matched `rt2_15m_v3_256_d10.nn.bin` (`valMAE = 0.0698`, `Clean = 0.0578`, Dig `nn-only = 69.35%`).
   - [x] **Paired `1,000g` Level 19 `0 → 100` `3-ply[allout, k=6]` (`seed = 30,000,000`, `rt = 18`, `m = 0.10`):**
     - **Arm A (`rt2_15m` + `l19_dig_r3_v3_256_d05`, NEW L19 CHAMPION):** **`430,117 ± 2,012`** (**`+10,843`** vs. `v2` `419.3k`!, **`goal = 96.5%`** [`-60%` deaths vs. `91.2%`!], `med = 439.6k`, `p90 = 485.6k`, `66.4%` TRT, `95.06%` hit).
     - **Arm B (`rt2_15m_v3` + `rt2_15m_v3_256_d10`):** `428,702 ± 2,210` (`med = 440.8k` [`+1.2k`], `p90 = 486.0k`, `66.6%` TRT [`+0.2%`], `goal = 95.8%`, `95.01%` hit — mild Section 0 `γ = 0.975` over-aggression; `γ = 0.980` follow-up optional).
3. **Next:**
   - [ ] Run full `2,000g` local paired confirmation of `l18_rt2_15m_v3` and run the **Phase 5.4 Full `18 → 29` Exit Gate** (`seed = 30,000,000`) pairing the new L18 + L19 `v3` champions with `fh_l19_eg_15m_r3`, followed by optional L19 `γ = 0.980` re-bracketing and **Phase 6 Untouched Held-Out (`seed = 700,000`)**.
