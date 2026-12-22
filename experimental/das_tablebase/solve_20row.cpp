// solve_20row.cpp — Unified Stationary 20-row MPI solver CLI (Next-Box SRTBV003 [10Hz/30Hz] and
// No-Next-Box SRTBN002 [10Hz]).
// Supports Hard-Boundary and Frozen-NN Soft-Boundary MPI (v2/v3), warm-start (--init /
// --init-scale), --boundary-scale in (0, 1.0], auto/ram/disk policy caching, unmasked
// maxVBoard inspection, and automatic Soft-Boundary Monte Carlo verification.

#include "cli_utils_20row.hpp"
#include "nnb_search_20row.hpp"
#include "nnue_20row.hpp"
#include "solver_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#ifndef _WIN32
#include <signal.h>
#endif

namespace {

std::atomic<bool> gStopRequested{false};
static_assert(std::atomic<bool>::is_always_lock_free,
              "std::atomic<bool> must be lock-free for async-signal-safe interruption");

} // namespace

#ifndef _WIN32
extern "C" void dasSolveHandleStopSignal(int /*signum*/) {
  gStopRequested.store(true, std::memory_order_relaxed);
}
#endif

namespace {

#ifndef _WIN32
class ScopedStopSignalHandler {
public:
  ScopedStopSignalHandler() {
    gStopRequested.store(false, std::memory_order_relaxed);
    struct sigaction sa{};
    sa.sa_handler = dasSolveHandleStopSignal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    if (sigaction(SIGINT, nullptr, &prevInt_) == 0 && prevInt_.sa_handler != SIG_IGN) {
      if (sigaction(SIGINT, &sa, &prevInt_) == 0) {
        installedInt_ = true;
      }
    }
    if (sigaction(SIGTERM, nullptr, &prevTerm_) == 0 && prevTerm_.sa_handler != SIG_IGN) {
      if (sigaction(SIGTERM, &sa, &prevTerm_) == 0) {
        installedTerm_ = true;
      }
    }
  }

  ~ScopedStopSignalHandler() { restore(); }

  void restore() {
    if (installedInt_) {
      sigaction(SIGINT, &prevInt_, nullptr);
      installedInt_ = false;
    }
    if (installedTerm_) {
      sigaction(SIGTERM, &prevTerm_, nullptr);
      installedTerm_ = false;
    }
  }

  ScopedStopSignalHandler(const ScopedStopSignalHandler &) = delete;
  ScopedStopSignalHandler &operator=(const ScopedStopSignalHandler &) = delete;

private:
  struct sigaction prevInt_{};
  struct sigaction prevTerm_{};
  bool installedInt_ = false;
  bool installedTerm_ = false;
};
#else
class ScopedStopSignalHandler {
public:
  ScopedStopSignalHandler() { gStopRequested.store(false, std::memory_order_relaxed); }
  void restore() {}
  ScopedStopSignalHandler(const ScopedStopSignalHandler &) = delete;
  ScopedStopSignalHandler &operator=(const ScopedStopSignalHandler &) = delete;
};
#endif

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage: %s --in=STATES_OR_TB --out=OUT_TB [options]\n"
      "  --play-mode=nb|nnb            Play mode (auto-detected from --in/--init/--boundary-nn;\n"
      "                                defaults to nb when all inputs are mode-neutral SRSTV002)\n"
      "  --init=PATH                   Warm-start SRTBV003 (nb) or SRTBN002 (nnb)\n"
      "  --init-scale=F                Warm-start value multiplier > 0 (default 1.0; needs "
      "--init)\n"
      "  --level=19|18                 Stationary level (default 19)\n"
      "  --input-speed=10hz|30hz       Input speed (default 10hz; auto-inherited from SRTBV003 /\n"
      "                                SRNNV001 inputs; 30hz is nb-only)\n"
      "  --rng=nes|uniform             RNG mode (default nes)\n"
      "  --gamma=F                     Discount factor in (0, 1] (default 0.995)\n"
      "  --discount-mode=piece|line    Per-piece or per-line discount (default piece)\n"
      "  --boundary-nn=PATH            Frozen SRNNV001 (nb) or SRNNN002 (nnb) soft-boundary NNUE\n"
      "  --boundary-margin=F           Conservative soft-boundary subtraction (default 0.6;\n"
      "                                needs --boundary-nn)\n"
      "  --boundary-margin-clean=F     (nb only) Optional tighter margin in [0, "
      "--boundary-margin]\n"
      "                                for 0-hole boards with height <= "
      "--boundary-margin-clean-max-h\n"
      "                                (needs --boundary-nn)\n"
      "  --boundary-margin-clean-max-h=N (nb only) Max stack height in [0, 20] eligible for\n"
      "                                --boundary-margin-clean (default 12; needs\n"
      "                                --boundary-margin-clean)\n"
      "  --boundary-scale=F            Boundary NNUE multiplier in (0, 1.0] (default 1.0; needs\n"
      "                                --boundary-nn; incompatible with --boundary-ply=2)\n"
      "  --boundary-ply=1|2            (nb only) Soft-boundary eval depth (default 1;\n"
      "                                needs --boundary-nn; incompatible with --out-tb2=1)\n"
      "  --out-tb2=0|1                 (nb only) Enable exact ply-2 OUT->TB2 re-entry inside\n"
      "                                solver (default 0; incompatible with --boundary-ply=2)\n"
      "  --tb2-tol=F                   (nb + --out-tb2=1) Relaxed exact TB2 refresh tolerance\n"
      "                                (>= --tol; omit to use --tol)\n"
      "  --max-tb2-refreshes=N         (nb + --out-tb2=1) Cap exact TB2 refresh sweeps (> 0;\n"
      "                                omit for unlimited)\n"
      "  --checkpoint-every=N          (nb only) Also checkpoint to --out every N outer iters\n"
      "                                (>= 0; default 0 = auto-checkpoint on [tb2] plateaus\n"
      "                                when --out-tb2=1, disabled otherwise)\n"
      "  --macro-graph=PATH            (nb only) Closed-MDP SRMAC002 macro-transition graph\n"
      "                                (strictly mutually exclusive with --boundary-nn;\n"
      "                                auto-enables --out-tb2=1)\n"
      "  --macro-rollouts=P0[,P1,...]  (nb + --macro-graph) 1..32 additive SRMRO002 rollout "
      "layers\n"
      "  --macro-allout-only=0|1       (nb + --macro-graph) 1 = Opt 1 allOut-only (default),\n"
      "                                0 = Opt 2 TB-competitive\n"
      "  --macro-margin=F              (nb + --macro-graph) Non-negative margin on E[V_macro]\n"
      "                                (default 0.0)\n"
      "  --macro-allow-gamma-override=0|1 (nb + --macro-graph) Allow PerLine solve gamma to\n"
      "                                differ from SRMRO002 rollout gamma (re-discounts\n"
      "                                intermediate rewards from raw+disc; default: 0)\n"
      "  --eval-macro-rollouts=P[,...] (nb + --macro-graph) Optional independent SRMRO002 layers\n"
      "                                for Double-Q split-sample fixed-policy evaluation\n"
      "  --boundary-allow-cross-level  (nnb only) Allow level mismatch instead of erroring;\n"
      "                                boundary keeps its trained gravity; needs\n"
      "                                --boundary-nn\n"
      "  --tol=F                       Outer convergence tolerance (default 1e-5)\n"
      "  --inner-sweeps=N              Max policy-eval sweeps per outer iter (default 200)\n"
      "  --max-outer=N                 Max outer MPI iterations (default 80)\n"
      "  --max-v-guard=F               Divergence abort ceiling (default 500.0)\n"
      "  --policy-cache=auto|ram|disk  Policy cache mode (default auto)\n"
      "  --mc-games=N                  Soft-MC verification games (default 10000, 0=skip)\n"
      "  --mc-seed=U64                 Soft-MC verification seed (default 90000000)\n"
      "  --threads=N                   Worker threads (default auto)\n",
      prog);
}

bool magicMatches(const std::string &magic, const char (&expected)[8]) noexcept {
  return magic.size() == sizeof(expected) && std::memcmp(magic.data(), expected, 8) == 0;
}

bool checkOrAdoptMode(bool &hasResolvedMode, das::PlayMode &resolvedMode, const char *&modeSource,
                      das::PlayMode candidateMode, const char *candidateSource) {
  if (!hasResolvedMode) {
    hasResolvedMode = true;
    resolvedMode = candidateMode;
    modeSource = candidateSource;
    return true;
  }
  if (resolvedMode != candidateMode) {
    fprintf(stderr, "Error: play-mode conflict between %s (%s) and %s (%s)\n", modeSource,
            das::playModeName(resolvedMode), candidateSource, das::playModeName(candidateMode));
    return false;
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;

  std::string inPath;
  std::string outPath;
  std::string initPath;
  std::string boundaryNnPath;
  std::string macroGraphPath;
  std::vector<std::string> macroRolloutPaths;
  std::vector<std::string> evalMacroRolloutPaths;
  bool macroAllOutOnly = true;
  double macroMargin = 0.0;
  bool macroAllowGammaOverride = false;
  bool hasMacroAllOutOnly = false;
  bool hasMacroMargin = false;
  bool hasMacroAllowGammaOverride = false;
  bool hasPlayMode = false;
  das::PlayMode playMode = das::PlayMode::NextBox;
  bool hasInputSpeed = false;
  das::InputSpeed cliInputSpeed = das::InputSpeed::Hz10;
  double boundaryMargin = 0.6;
  double boundaryMarginClean = -1.0;
  int boundaryMarginCleanMaxH = 12;
  double boundaryScale = 1.0;
  int boundaryPly = 1;
  bool hasInitScale = false;
  bool hasBoundaryMargin = false;
  bool hasBoundaryMarginClean = false;
  bool hasBoundaryMarginCleanMaxH = false;
  bool hasBoundaryScale = false;
  bool hasBoundaryPly = false;
  bool hasOutTb2 = false;
  bool hasTb2Tol = false;
  bool hasMaxTb2Refreshes = false;
  bool hasCheckpointEvery = false;
  bool allowCrossLevelBoundary = false;
  int mcGames = 10000;
  uint64_t mcSeed = 90000000ULL;

  das::SolveConfig20 cfg;
  cfg.verbose = true;
  cfg.numThreads = 0;
  std::unordered_set<std::string> seenFlags;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }

    std::string_view val;
    if (tryPrefix(arg, "--play-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--play-mode")) {
        return 1;
      }
      if (!parsePlayMode(val, playMode)) {
        fprintf(stderr, "Error: invalid --play-mode (expected nb or nnb)\n");
        return 1;
      }
      hasPlayMode = true;
      continue;
    }
    if (tryPrefix(arg, "--in=", val)) {
      if (!markUniqueFlag(seenFlags, "--in") || !parseNonEmptyPath(val, "--in", inPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seenFlags, "--out") || !parseNonEmptyPath(val, "--out", outPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--init=", val)) {
      if (!markUniqueFlag(seenFlags, "--init") || !parseNonEmptyPath(val, "--init", initPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--init-scale=", val)) {
      if (!markUniqueFlag(seenFlags, "--init-scale")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.initScale) || cfg.initScale <= 0.0) {
        fprintf(stderr, "Error: invalid --init-scale (expected > 0)\n");
        return 1;
      }
      hasInitScale = true;
      continue;
    }
    if (tryPrefix(arg, "--boundary-nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--boundary-nn")
          || !parseNonEmptyPath(val, "--boundary-nn", boundaryNnPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--macro-graph=", val)) {
      if (!markUniqueFlag(seenFlags, "--macro-graph")
          || !parseNonEmptyPath(val, "--macro-graph", macroGraphPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--macro-rollouts=", val)) {
      if (!markUniqueFlag(seenFlags, "--macro-rollouts")
          || !parseCommaPathList(val, "--macro-rollouts", das::macro::MACRO_MAX_ROLLOUT_LAYERS,
                                 macroRolloutPaths)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--macro-allout-only=", val)) {
      if (!markUniqueFlag(seenFlags, "--macro-allout-only")) {
        return 1;
      }
      if (!parseStrictBool01(val, macroAllOutOnly)) {
        fprintf(stderr, "Error: invalid --macro-allout-only (expected 0 or 1)\n");
        return 1;
      }
      hasMacroAllOutOnly = true;
      continue;
    }
    if (tryPrefix(arg, "--macro-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--macro-margin")) {
        return 1;
      }
      if (!parseStrictDouble(val, macroMargin) || macroMargin < 0.0) {
        fprintf(stderr, "Error: invalid --macro-margin (expected finite >= 0)\n");
        return 1;
      }
      hasMacroMargin = true;
      continue;
    }
    if (tryPrefix(arg, "--macro-allow-gamma-override=", val)) {
      if (!markUniqueFlag(seenFlags, "--macro-allow-gamma-override")) {
        return 1;
      }
      if (!parseStrictBool01(val, macroAllowGammaOverride)) {
        fprintf(stderr, "Error: invalid --macro-allow-gamma-override (expected 0 or 1)\n");
        return 1;
      }
      hasMacroAllowGammaOverride = true;
      continue;
    }
    if (tryPrefix(arg, "--eval-macro-rollouts=", val)) {
      if (!markUniqueFlag(seenFlags, "--eval-macro-rollouts")
          || !parseCommaPathList(val, "--eval-macro-rollouts", das::macro::MACRO_MAX_ROLLOUT_LAYERS,
                                 evalMacroRolloutPaths)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--rng=", val)) {
      if (!markUniqueFlag(seenFlags, "--rng")) {
        return 1;
      }
      if (!das::parseRngMode(val, cfg.rngMode)) {
        fprintf(stderr, "Error: invalid --rng (expected nes or uniform)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--policy-cache=", val)) {
      if (!markUniqueFlag(seenFlags, "--policy-cache")) {
        return 1;
      }
      if (!das::parsePolicyCacheMode(val, cfg.policyCacheMode)) {
        fprintf(stderr, "Error: invalid --policy-cache (expected auto, ram, or disk)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--level=", val)) {
      if (!markUniqueFlag(seenFlags, "--level")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.level) || (cfg.level != 18 && cfg.level != 19)) {
        fprintf(stderr, "Error: invalid --level (expected 18 or 19)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--input-speed=", val)) {
      if (!markUniqueFlag(seenFlags, "--input-speed")) {
        return 1;
      }
      if (!das::parseInputSpeed(val, cliInputSpeed)) {
        fprintf(stderr, "Error: invalid --input-speed (expected 10hz or 30hz)\n");
        return 1;
      }
      hasInputSpeed = true;
      continue;
    }
    if (tryPrefix(arg, "--gamma=", val)) {
      if (!markUniqueFlag(seenFlags, "--gamma")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.gamma) || cfg.gamma <= 0.0 || cfg.gamma > 1.0) {
        fprintf(stderr, "Error: invalid --gamma (expected in (0, 1])\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--discount-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--discount-mode")) {
        return 1;
      }
      if (!das::parseDiscountMode(val, cfg.discountMode)) {
        fprintf(stderr, "Error: invalid --discount-mode (expected piece or line)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--boundary-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--boundary-margin")) {
        return 1;
      }
      if (!parseStrictDouble(val, boundaryMargin) || boundaryMargin < 0.0) {
        fprintf(stderr, "Error: invalid --boundary-margin (expected >= 0)\n");
        return 1;
      }
      hasBoundaryMargin = true;
      continue;
    }
    if (tryPrefix(arg, "--boundary-margin-clean=", val)) {
      if (!markUniqueFlag(seenFlags, "--boundary-margin-clean")) {
        return 1;
      }
      if (!parseStrictDouble(val, boundaryMarginClean) || boundaryMarginClean < 0.0) {
        fprintf(stderr, "Error: invalid --boundary-margin-clean (expected finite >= 0)\n");
        return 1;
      }
      hasBoundaryMarginClean = true;
      continue;
    }
    if (tryPrefix(arg, "--boundary-margin-clean-max-h=", val)) {
      if (!markUniqueFlag(seenFlags, "--boundary-margin-clean-max-h")) {
        return 1;
      }
      if (!parseStrictInt(val, boundaryMarginCleanMaxH)
          || boundaryMarginCleanMaxH < 0
          || boundaryMarginCleanMaxH > das::BOARD_ROWS) {
        fprintf(stderr, "Error: invalid --boundary-margin-clean-max-h (expected 0..%d)\n",
                das::BOARD_ROWS);
        return 1;
      }
      hasBoundaryMarginCleanMaxH = true;
      continue;
    }
    if (tryPrefix(arg, "--boundary-scale=", val)) {
      if (!markUniqueFlag(seenFlags, "--boundary-scale")) {
        return 1;
      }
      if (!parseStrictDouble(val, boundaryScale) || boundaryScale <= 0.0 || boundaryScale > 1.0) {
        fprintf(stderr, "Error: invalid --boundary-scale (expected in (0, 1.0])\n");
        return 1;
      }
      hasBoundaryScale = true;
      continue;
    }
    if (tryPrefix(arg, "--boundary-ply=", val)) {
      if (!markUniqueFlag(seenFlags, "--boundary-ply")) {
        return 1;
      }
      if (!parseStrictInt(val, boundaryPly) || (boundaryPly != 1 && boundaryPly != 2)) {
        fprintf(stderr, "Error: invalid --boundary-ply (expected 1 or 2)\n");
        return 1;
      }
      hasBoundaryPly = true;
      continue;
    }
    if (tryPrefix(arg, "--out-tb2=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-tb2")) {
        return 1;
      }
      int outTb2Int = 0;
      if (!parseStrictInt(val, outTb2Int) || (outTb2Int != 0 && outTb2Int != 1)) {
        fprintf(stderr, "Error: invalid --out-tb2 (expected 0 or 1)\n");
        return 1;
      }
      cfg.enableOutTb2 = (outTb2Int == 1);
      hasOutTb2 = true;
      continue;
    }
    if (tryPrefix(arg, "--tb2-tol=", val)) {
      if (!markUniqueFlag(seenFlags, "--tb2-tol")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.tb2Tolerance) || cfg.tb2Tolerance <= 0.0) {
        fprintf(stderr, "Error: invalid --tb2-tol (expected > 0)\n");
        return 1;
      }
      hasTb2Tol = true;
      continue;
    }
    if (tryPrefix(arg, "--max-tb2-refreshes=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-tb2-refreshes")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.maxTb2Refreshes) || cfg.maxTb2Refreshes <= 0) {
        fprintf(stderr, "Error: invalid --max-tb2-refreshes (expected > 0)\n");
        return 1;
      }
      hasMaxTb2Refreshes = true;
      continue;
    }
    if (tryPrefix(arg, "--checkpoint-every=", val)) {
      if (!markUniqueFlag(seenFlags, "--checkpoint-every")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.checkpointEvery) || cfg.checkpointEvery < 0) {
        fprintf(stderr, "Error: invalid --checkpoint-every (expected >= 0)\n");
        return 1;
      }
      hasCheckpointEvery = true;
      continue;
    }
    if (arg == "--boundary-allow-cross-level") {
      if (!markUniqueFlag(seenFlags, "--boundary-allow-cross-level")) {
        return 1;
      }
      allowCrossLevelBoundary = true;
      continue;
    }
    if (tryPrefix(arg, "--tol=", val)) {
      if (!markUniqueFlag(seenFlags, "--tol")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.tolerance) || cfg.tolerance <= 0.0) {
        fprintf(stderr, "Error: invalid --tol (expected > 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--inner-sweeps=", val)) {
      if (!markUniqueFlag(seenFlags, "--inner-sweeps")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.innerEvalSweeps) || cfg.innerEvalSweeps < 0) {
        fprintf(stderr, "Error: invalid --inner-sweeps (expected >= 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--max-outer=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-outer")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.maxOuterIterations) || cfg.maxOuterIterations <= 0) {
        fprintf(stderr, "Error: invalid --max-outer (expected > 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--max-v-guard=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-v-guard")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.maxValueDivergenceGuard)
          || cfg.maxValueDivergenceGuard <= 0.0) {
        fprintf(stderr, "Error: invalid --max-v-guard (expected > 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--mc-games=", val)) {
      if (!markUniqueFlag(seenFlags, "--mc-games")) {
        return 1;
      }
      if (!parseStrictInt(val, mcGames) || mcGames < 0) {
        fprintf(stderr, "Error: invalid --mc-games (expected >= 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--mc-seed=", val)) {
      if (!markUniqueFlag(seenFlags, "--mc-seed")) {
        return 1;
      }
      if (!parseStrictInt(val, mcSeed)) {
        fprintf(stderr, "Error: invalid --mc-seed\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seenFlags, "--threads")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.numThreads) || cfg.numThreads < 0) {
        fprintf(stderr, "Error: invalid --threads (expected >= 0)\n");
        return 1;
      }
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return 1;
  }

  if (inPath.empty() || outPath.empty()) {
    fprintf(stderr, "Error: --in and --out are required\n");
    return 1;
  }
  if (hasInitScale && initPath.empty()) {
    fprintf(stderr, "Error: --init-scale requires --init\n");
    return 1;
  }
  if ((hasBoundaryMargin
       || hasBoundaryMarginClean
       || hasBoundaryMarginCleanMaxH
       || hasBoundaryScale
       || hasBoundaryPly)
      && boundaryNnPath.empty()) {
    fprintf(stderr,
            "Error: --boundary-margin/--boundary-margin-clean/--boundary-margin-clean-max-h/"
            "--boundary-scale/--boundary-ply require --boundary-nn\n");
    return 1;
  }
  if (hasBoundaryMarginCleanMaxH && !hasBoundaryMarginClean) {
    fprintf(stderr, "Error: --boundary-margin-clean-max-h requires --boundary-margin-clean\n");
    return 1;
  }
  if (hasBoundaryMarginClean && boundaryMarginClean > boundaryMargin) {
    fprintf(stderr, "Error: --boundary-margin-clean (%.4f) must be <= --boundary-margin (%.4f)\n",
            boundaryMarginClean, boundaryMargin);
    return 1;
  }
  if (allowCrossLevelBoundary && boundaryNnPath.empty()) {
    fprintf(stderr, "Error: --boundary-allow-cross-level requires --boundary-nn\n");
    return 1;
  }
  const bool useMacro = !macroGraphPath.empty();
  if (useMacro && !boundaryNnPath.empty()) {
    fprintf(stderr, "Error: --macro-graph is strictly mutually exclusive with --boundary-nn\n");
    return 1;
  }
  if (!useMacro
      && (!macroRolloutPaths.empty()
          || !evalMacroRolloutPaths.empty()
          || hasMacroAllOutOnly
          || hasMacroMargin
          || hasMacroAllowGammaOverride)) {
    fprintf(stderr, "Error: --macro-rollouts/--macro-allout-only/--macro-margin/"
                    "--macro-allow-gamma-override/--eval-macro-rollouts require --macro-graph\n");
    return 1;
  }
  if (useMacro && macroRolloutPaths.empty()) {
    fprintf(stderr, "Error: --macro-graph requires --macro-rollouts\n");
    return 1;
  }
  if (useMacro) {
    if (hasOutTb2 && !cfg.enableOutTb2) {
      fprintf(stderr, "Error: --macro-graph requires --out-tb2=1 (cannot set --out-tb2=0)\n");
      return 1;
    }
    cfg.enableOutTb2 = true;
  }
  if (das::detail::isSameFilePath(inPath, outPath)
      || das::detail::isSameFilePath(initPath, outPath)
      || das::detail::isSameFilePath(boundaryNnPath, outPath)
      || das::detail::isSameFilePath(macroGraphPath, outPath)) {
    fprintf(stderr, "Error: --out must not alias --in, --init, --boundary-nn, or --macro-graph\n");
    return 1;
  }
  for (const std::string &p : macroRolloutPaths) {
    if (das::detail::isSameFilePath(p, outPath)) {
      fprintf(stderr, "Error: --out must not alias --macro-rollouts\n");
      return 1;
    }
  }
  for (const std::string &p : evalMacroRolloutPaths) {
    if (das::detail::isSameFilePath(p, outPath)) {
      fprintf(stderr, "Error: --out must not alias --eval-macro-rollouts\n");
      return 1;
    }
  }

  // Fail-fast 8-byte magic inspection & orthogonal play-mode / input-speed resolution across
  // inputs.
  bool hasResolvedMode = hasPlayMode;
  das::PlayMode resolvedMode = playMode;
  const char *modeSource = hasPlayMode ? "--play-mode" : nullptr;
  InputSpeedResolver speedResolver{};
  if (hasInputSpeed) {
    speedResolver.checkOrAdopt(cliInputSpeed, "--input-speed");
  }
  bool inIsTbV3 = false;

  {
    const std::string inMagic = das::peekFileMagic(inPath);
    if (inMagic.size() != 8) {
      fprintf(stderr, "Error: failed to read 8-byte magic from --in: %s\n", inPath.c_str());
      return 1;
    }
    if (magicMatches(inMagic, das::NNB_TB_MAGIC)) {
      if (!checkOrAdoptMode(hasResolvedMode, resolvedMode, modeSource, das::PlayMode::NoNextBox,
                            "--in (SRTBN002)")) {
        return 1;
      }
      if (!speedResolver.checkOrAdopt(das::InputSpeed::Hz10, "--in (SRTBN002)")) {
        return 1;
      }
    } else if (magicMatches(inMagic, das::TABLEBASE_V3_MAGIC)
               || magicMatches(inMagic, das::TABLEBASE_V4_MAGIC)) {
      inIsTbV3 = magicMatches(inMagic, das::TABLEBASE_V3_MAGIC);
      if (!checkOrAdoptMode(hasResolvedMode, resolvedMode, modeSource, das::PlayMode::NextBox,
                            "--in (SRTBV003/SRTBV004)")) {
        return 1;
      }
      if (!inIsTbV3 && !speedResolver.checkOrAdopt(das::InputSpeed::Hz10, "--in (SRTBV004)")) {
        return 1;
      }
    } else if (!magicMatches(inMagic, das::STATES_V2_MAGIC)) {
      fprintf(stderr,
              "Error: unrecognized --in file magic (expected SRSTV002, SRTBV003, SRTBV004, or "
              "SRTBN002): %s\n",
              inPath.c_str());
      return 1;
    }
  }

  if (!initPath.empty()) {
    const std::string initMagic = das::peekFileMagic(initPath);
    if (initMagic.size() != 8) {
      fprintf(stderr, "Error: failed to read 8-byte magic from --init: %s\n", initPath.c_str());
      return 1;
    }
    if (magicMatches(initMagic, das::NNB_TB_MAGIC)) {
      if (!checkOrAdoptMode(hasResolvedMode, resolvedMode, modeSource, das::PlayMode::NoNextBox,
                            "--init (SRTBN002)")) {
        return 1;
      }
    } else if (magicMatches(initMagic, das::TABLEBASE_V3_MAGIC)) {
      if (!checkOrAdoptMode(hasResolvedMode, resolvedMode, modeSource, das::PlayMode::NextBox,
                            "--init (SRTBV003)")) {
        return 1;
      }
    } else {
      fprintf(stderr,
              "Error: unsupported --init magic (expected SRTBV003 [nb] or SRTBN002 [nnb]): "
              "%s\n",
              initPath.c_str());
      return 1;
    }
  }

  if (!boundaryNnPath.empty()) {
    const std::string nnMagic = das::peekFileMagic(boundaryNnPath);
    if (nnMagic.size() != 8) {
      fprintf(stderr, "Error: failed to read 8-byte magic from --boundary-nn: %s\n",
              boundaryNnPath.c_str());
      return 1;
    }
    if (magicMatches(nnMagic, das::NN_NNB_FILE_MAGIC)) {
      if (!checkOrAdoptMode(hasResolvedMode, resolvedMode, modeSource, das::PlayMode::NoNextBox,
                            "--boundary-nn (SRNNN002)")) {
        return 1;
      }
    } else if (magicMatches(nnMagic, das::NN_FILE_MAGIC)) {
      if (!checkOrAdoptMode(hasResolvedMode, resolvedMode, modeSource, das::PlayMode::NextBox,
                            "--boundary-nn (SRNNV001)")) {
        return 1;
      }
    } else if (magicMatches(nnMagic, das::NN_FH_FILE_MAGIC)
               || magicMatches(nnMagic, das::NN_FH_RAW_FILE_MAGIC)
               || magicMatches(nnMagic, das::NN_NNB_FH_FILE_MAGIC)) {
      fprintf(stderr,
              "Error: --boundary-nn is a finite-horizon net (requires stationary SRNNV001 [nb] or "
              "SRNNN002 [nnb]): %s\n",
              boundaryNnPath.c_str());
      return 1;
    } else {
      fprintf(stderr,
              "Error: unrecognized --boundary-nn magic (expected SRNNV001 [nb] or SRNNN002 [nnb]): "
              "%s\n",
              boundaryNnPath.c_str());
      return 1;
    }
  }

  playMode = hasResolvedMode ? resolvedMode : das::PlayMode::NextBox;
  if (playMode == das::PlayMode::NoNextBox && hasBoundaryPly) {
    fprintf(stderr, "Error: --boundary-ply is only supported in Next-Box mode (--play-mode=nb)\n");
    return 1;
  }
  if (playMode == das::PlayMode::NoNextBox
      && (hasBoundaryMarginClean || hasBoundaryMarginCleanMaxH)) {
    fprintf(stderr, "Error: --boundary-margin-clean/--boundary-margin-clean-max-h are only "
                    "supported in Next-Box mode (--play-mode=nb)\n");
    return 1;
  }
  if (playMode == das::PlayMode::NoNextBox && hasOutTb2) {
    fprintf(stderr, "Error: --out-tb2 is only supported in Next-Box mode (--play-mode=nb)\n");
    return 1;
  }
  if (playMode == das::PlayMode::NoNextBox && (hasTb2Tol || hasMaxTb2Refreshes)) {
    fprintf(stderr, "Error: --tb2-tol/--max-tb2-refreshes are only supported in Next-Box mode "
                    "(--play-mode=nb)\n");
    return 1;
  }
  if (playMode == das::PlayMode::NoNextBox && hasCheckpointEvery) {
    fprintf(stderr,
            "Error: --checkpoint-every is only supported in Next-Box mode (--play-mode=nb)\n");
    return 1;
  }
  if (playMode == das::PlayMode::NoNextBox && useMacro) {
    fprintf(stderr, "Error: --macro-graph is only supported in Next-Box mode (--play-mode=nb)\n");
    return 1;
  }
  if ((hasTb2Tol || hasMaxTb2Refreshes) && !cfg.enableOutTb2) {
    fprintf(stderr, "Error: --tb2-tol and --max-tb2-refreshes require --out-tb2=1\n");
    return 1;
  }
  if (hasTb2Tol && cfg.tb2Tolerance < cfg.tolerance) {
    fprintf(stderr, "Error: --tb2-tol (%.3e) must be >= --tol (%.3e)\n", cfg.tb2Tolerance,
            cfg.tolerance);
    return 1;
  }
  if (playMode == das::PlayMode::NextBox && cfg.enableOutTb2 && boundaryPly == 2) {
    fprintf(stderr, "Error: --out-tb2=1 cannot be combined with --boundary-ply=2\n");
    return 1;
  }
  if (playMode == das::PlayMode::NextBox && hasBoundaryScale && boundaryPly == 2) {
    fprintf(stderr, "Error: --boundary-scale cannot be combined with --boundary-ply=2\n");
    return 1;
  }
  if (playMode == das::PlayMode::NextBox && allowCrossLevelBoundary) {
    fprintf(stderr, "Error: --boundary-allow-cross-level is only supported in No-Next-Box mode "
                    "(--play-mode=nnb)\n");
    return 1;
  }
  if (playMode == das::PlayMode::NoNextBox
      && speedResolver.hasResolved
      && speedResolver.speed != das::InputSpeed::Hz10) {
    fprintf(stderr, "Error: --input-speed=30hz is only supported in Next-Box mode "
                    "(--play-mode=nb)\n");
    return 1;
  }

  if (cfg.numThreads == 0) {
    cfg.numThreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }

  std::string err;
  das::TinyDasNet boundaryNn;
  const bool useSoft = !boundaryNnPath.empty();
  if (useSoft) {
    if (!boundaryNn.loadForMode(boundaryNnPath, playMode, &err)) {
      fprintf(stderr, "Error loading --boundary-nn: %s\n", err.c_str());
      return 1;
    }
    if (boundaryNn.isFiniteHorizon()) {
      fprintf(stderr,
              "Error: --boundary-nn is a finite-horizon net (requires stationary SRNNV001 [nb] or "
              "SRNNN002 [nnb])\n");
      return 1;
    }
    if (boundaryNn.rngMode != cfg.rngMode) {
      fprintf(stderr, "Error: --boundary-nn rng (%s) does not match solver --rng (%s)\n",
              das::rngModeName(boundaryNn.rngMode), das::rngModeName(cfg.rngMode));
      return 1;
    }
    if (!speedResolver.checkOrAdopt(boundaryNn.inputSpeed, "--boundary-nn")) {
      return 1;
    }
    if (playMode == das::PlayMode::NoNextBox && speedResolver.speed != das::InputSpeed::Hz10) {
      fprintf(stderr, "Error: --boundary-nn input-speed (%s) is not supported in NNB mode\n",
              das::inputSpeedName(speedResolver.speed));
      return 1;
    }
    if (!das::nnLevelMatches(boundaryNn, cfg.level)) {
      if (!allowCrossLevelBoundary) {
        fprintf(stderr,
                "Error: --boundary-nn (v%u, level=%u) is incompatible with solver --level=%d; "
                "pass --boundary-allow-cross-level to allow it\n",
                boundaryNn.featureVersion, static_cast<unsigned>(boundaryNn.trainedLevel),
                cfg.level);
        return 1;
      }
      fprintf(stderr,
              "WARNING: --boundary-allow-cross-level: boundary trainedLevel=%u (gravity=%d) "
              "!= solver --level=%d (gravity=%d); cross-level boundary used as trained\n",
              static_cast<unsigned>(boundaryNn.trainedLevel), boundaryNn.v3Gravity(), cfg.level,
              das::getGravity20(cfg.level));
    } else if (allowCrossLevelBoundary) {
      fprintf(stderr,
              "WARNING: --boundary-allow-cross-level set but boundary level matches solver "
              "--level=%d; flag has no effect\n",
              cfg.level);
    }
  }

  if (playMode == das::PlayMode::NoNextBox) {
    das::NnbSoftBoundaryEval20 softEval{};
    softEval.net = useSoft ? &boundaryNn : nullptr;
    softEval.boundaryMargin = boundaryMargin;
    softEval.boundaryScale = boundaryScale;
    softEval.gravity = das::getGravity20(cfg.level);

    bool exceedsTheoreticalMax = false;
    double solvedEmptyVal = das::MISSING_BOARD_VALUE;
    {
      std::vector<das::BoardKey> keys;
      if (!das::loadInputBoardKeysAnyFormat(inPath, keys, &err)) {
        fprintf(stderr, "Error loading --in: %s\n", err.c_str());
        return 1;
      }

      das::MappedNnbTablebase initTb;
      if (!initPath.empty()) {
        if (!initTb.open(initPath, &err)) {
          fprintf(stderr, "Error loading --init: %s\n", err.c_str());
          return 1;
        }
        if (initTb.level() != cfg.level) {
          fprintf(stderr, "Error: --init level (%d) does not match solver --level (%d)\n",
                  initTb.level(), cfg.level);
          return 1;
        }
        if (initTb.rngMode() != cfg.rngMode) {
          fprintf(stderr, "Error: --init rng (%s) does not match solver --rng (%s)\n",
                  das::rngModeName(initTb.rngMode()), das::rngModeName(cfg.rngMode));
          return 1;
        }
        initTb.adviseSequential();
      }

      if (useSoft) {
        printf("Soft-Boundary NNUE: %s (v%u, %dx%d, margin=%.3f, scale=%.4f)\n",
               boundaryNnPath.c_str(), boundaryNn.featureVersion, boundaryNn.h1, boundaryNn.h2,
               boundaryMargin, boundaryScale);
      }
      printf("Solving NNB SRTBN002: boards=%zu level=%d rng=%s gamma=%.5f [%s] "
             "boundary=%s(m=%.3f, scale=%.4f) init=%s(scale=%.4f) cache=%s threads=%d\n",
             keys.size(), cfg.level, das::rngModeName(cfg.rngMode), cfg.gamma,
             das::discountModeName(cfg.discountMode), useSoft ? "soft-nn" : "hard-0",
             useSoft ? boundaryMargin : 0.0, useSoft ? boundaryScale : 1.0,
             initPath.empty() ? "cold" : "warm", cfg.initScale,
             das::policyCacheModeName(cfg.policyCacheMode), cfg.numThreads);
      fflush(stdout);

      const das::SolveResult20 res =
          useSoft ? das::solve20NnbMPI(keys, cfg, softEval, initTb.isLoaded() ? &initTb : nullptr)
                  : das::solve20NnbMPI(keys, cfg, das::NoOpNnbBoundaryEval20{},
                                       initTb.isLoaded() ? &initTb : nullptr);
      if (initTb.isLoaded()) {
        initTb.adviseDontNeed();
      }
      if (!res.ok) {
        fprintf(stderr, "Solve failed: %s\n", res.error.c_str());
        return 1;
      }

      const auto maxSummary =
          das::summarizeMaxValueBoardNnb20(keys, res.values, cfg.gamma, cfg.discountMode);
      exceedsTheoreticalMax = maxSummary.exceedsTheoreticalMax;
      solvedEmptyVal = res.emptyBoardValue;

      const auto hdr =
          das::makeNnbHeader(static_cast<uint64_t>(keys.size()), cfg.rngMode, cfg.level, cfg.gamma,
                             cfg.discountMode, res.emptyBoardValue, res.bellmanResidual);
      if (!das::writeNnbTablebase(outPath, hdr, keys, res.values, &err)) {
        fprintf(stderr, "Error saving --out: %s\n", err.c_str());
        return 1;
      }

      printf("DONE solve_20row (nnb) -> %s\n"
             "  Converged: %s | outer=%d inner=%d | warmMatched=%zu | cache=%s\n"
             "  E[V(0)]: %.6f | maxV: %.6f (theoreticalMax=%.4f) | residual: %.3e | %.2fs\n",
             outPath.c_str(), res.converged ? "YES" : "NO", res.outerIterations,
             res.totalInnerSweeps, res.warmStartMatched, res.usedDiskPolicyCache ? "disk" : "ram",
             res.emptyBoardValue, res.maxValue, maxSummary.theoreticalMax, res.bellmanResidual,
             res.elapsedSeconds);
      if (maxSummary.found) {
        printf("  maxVBoard: idx=%zu prev=%c H=%d holes=%d surf=[%d,%d,%d,%d,%d,%d,%d,%d,%d,%d] "
               "%s\n",
               maxSummary.boardIndex, das::PIECE_CHARS[maxSummary.pieceIndex], maxSummary.maxHeight,
               maxSummary.numHoles, maxSummary.surface[0], maxSummary.surface[1],
               maxSummary.surface[2], maxSummary.surface[3], maxSummary.surface[4],
               maxSummary.surface[5], maxSummary.surface[6], maxSummary.surface[7],
               maxSummary.surface[8], maxSummary.surface[9],
               maxSummary.exceedsTheoreticalMax ? "EXCEEDS_THEORETICAL_MAX!" : "ok");
        if (maxSummary.exceedsTheoreticalMax) {
          fprintf(stderr,
                  "WARNING: maxV (%.4f) exceeds theoretical upper bound (%.4f) on H=%d holes=%d "
                  "— probable OOD NNUE boundary hallucination!\n",
                  maxSummary.maxValue, maxSummary.theoreticalMax, maxSummary.maxHeight,
                  maxSummary.numHoles);
        } else if (maxSummary.hasHoles) {
          fprintf(stderr,
                  "WARNING: maxV (%.4f) sits on a %d-hole board (H=%d) instead of a clean 0-hole "
                  "stack — inspect for OOD boundary overestimation!\n",
                  maxSummary.maxValue, maxSummary.numHoles, maxSummary.maxHeight);
        }
      }
      fflush(stdout);
    }

    bool mcFailed = false;
    if (mcGames > 0) {
      das::IndexedNnbTablebase writtenTb;
      if (!writtenTb.load(outPath, &err)) {
        fprintf(stderr, "Error loading saved %s for Soft-MC: %s\n", outPath.c_str(), err.c_str());
        return 1;
      }
      const das::SoftMcResult20 mc =
          useSoft ? das::evaluateSoftBoundaryMcNnb20(writtenTb, mcGames, mcSeed, cfg.numThreads,
                                                     softEval)
                  : das::evaluateSoftBoundaryMcNnb20(writtenTb, mcGames, mcSeed, cfg.numThreads,
                                                     das::NoOpNnbBoundaryEval20{});
      if (solvedEmptyVal < 0.0) {
        printf("  Soft-MC (%dg, seed=%llu): mean=%.6f +/- %.6f (empty board missing from TB) "
               "steps=%.2f outTerm=%.2f%%\n",
               mc.numGames, static_cast<unsigned long long>(mcSeed), mc.meanReturn, mc.stdError,
               mc.meanSteps, mc.exitRate);
      } else {
        const bool pass = std::isfinite(mc.zScore) && (mc.zScore <= 3.5);
        mcFailed = !pass;
        printf("  Soft-MC (%dg, seed=%llu): mean=%.6f +/- %.6f vs E[V(0)]=%.6f (z=%.2f %s) "
               "steps=%.2f outTerm=%.2f%%\n",
               mc.numGames, static_cast<unsigned long long>(mcSeed), mc.meanReturn, mc.stdError,
               solvedEmptyVal, mc.zScore, pass ? "PASS" : "FAIL", mc.meanSteps, mc.exitRate);
      }
      fflush(stdout);
    }

    if (exceedsTheoreticalMax) {
      fprintf(stderr, "ERROR: Saved tablebase exceeded theoreticalMax! Inspect maxVBoard above.\n");
      return 3;
    }
    if (mcFailed) {
      fprintf(stderr, "ERROR: Soft-MC verification failed (z > 3.5); saved TB retained at %s.\n",
              outPath.c_str());
      return 2;
    }
    return 0;
  }

  // Next-Box stationary 0-frame MPI mode (SRTBV003, 10Hz or 30Hz).
  if (inIsTbV3) {
    das::MappedDasTablebase inTbHdr;
    if (!inTbHdr.open(inPath, &err)) {
      fprintf(stderr, "Error inspecting --in SRTBV003 header: %s\n", err.c_str());
      return 1;
    }
    if (!speedResolver.checkOrAdopt(inTbHdr.inputSpeed(), "--in (SRTBV003)")) {
      return 1;
    }
  }

  std::vector<das::BoardKey> keys;
  if (!das::loadInputBoardKeysAnyFormat(inPath, keys, &err)) {
    fprintf(stderr, "Error loading --in: %s\n", err.c_str());
    return 1;
  }
  printf("Loaded %zu boards from %s\n", keys.size(), inPath.c_str());

  das::MappedDasTablebase initTb;
  if (!initPath.empty()) {
    if (!initTb.open(initPath, &err)) {
      fprintf(stderr, "Error loading --init: %s\n", err.c_str());
      return 1;
    }
    if (initTb.level() != cfg.level || initTb.rngMode() != cfg.rngMode) {
      fprintf(stderr, "Error: --init level/rng (%d/%s) does not match CLI (%d/%s)\n",
              initTb.level(), das::rngModeName(initTb.rngMode()), cfg.level,
              das::rngModeName(cfg.rngMode));
      return 1;
    }
    if (!speedResolver.checkOrAdopt(initTb.inputSpeed(), "--init (SRTBV003)")) {
      return 1;
    }
    printf("Warm-start TB: %s (%llu boards, %s, %s, gamma=%.5f, E[V(0)]=%.5f, scale=%.4f)\n",
           initPath.c_str(), static_cast<unsigned long long>(initTb.size()),
           das::inputSpeedName(initTb.inputSpeed()), das::discountModeName(initTb.discountMode()),
           initTb.gamma(), initTb.emptyBoardValue(), cfg.initScale);
    if (initTb.discountMode() != cfg.discountMode) {
      fprintf(stderr, "Note: warm-start TB discount mode (%s) differs from CLI (%s)\n",
              das::discountModeName(initTb.discountMode()),
              das::discountModeName(cfg.discountMode));
    }
  }

  das::macro::MacroGraph macroGraph;
  std::vector<das::macro::MacroRolloutLayer> macroRolloutLayers;
  std::vector<das::macro::MacroRolloutLayer> evalMacroRolloutLayers;
  das::MacroClosedMdpCtx20 macroCtx{};
  if (useMacro) {
    if (!das::macro::loadMacroGraph(macroGraphPath, macroGraph, &err)) {
      fprintf(stderr, "Error loading --macro-graph: %s\n", err.c_str());
      return 1;
    }
    // solve_20row only needs CSR edges (never macroBoards); release immediately to save RAM.
    macroGraph.releaseMacroBoards();
    if (!speedResolver.checkOrAdopt(static_cast<das::InputSpeed>(macroGraph.header.inputSpeed),
                                    "--macro-graph (SRMAC002)")) {
      return 1;
    }
  }
  cfg.inputSpeed = speedResolver.resolvedOrDefault();
  if (useMacro) {
    if (static_cast<int>(macroGraph.header.level) != cfg.level
        || static_cast<das::RngMode>(macroGraph.header.rngMode) != cfg.rngMode) {
      fprintf(stderr, "Error: --macro-graph level/rng (%u/%s) does not match CLI (%d/%s)\n",
              macroGraph.header.level,
              das::rngModeName(static_cast<das::RngMode>(macroGraph.header.rngMode)), cfg.level,
              das::rngModeName(cfg.rngMode));
      return 1;
    }
    macroRolloutLayers.resize(macroRolloutPaths.size());
    std::unordered_set<uint64_t> trainPassSeeds;
    for (size_t k = 0; k < macroRolloutPaths.size(); ++k) {
      if (!das::macro::loadMacroRollout(macroRolloutPaths[k], macroRolloutLayers[k], &err)) {
        fprintf(stderr, "Error loading --macro-rollouts[%zu] (%s): %s\n", k,
                macroRolloutPaths[k].c_str(), err.c_str());
        return 1;
      }
      if (!das::macro::validateRolloutMatchesGraph(
              macroGraph, macroRolloutLayers[k], cfg.level, cfg.inputSpeed, cfg.rngMode, cfg.gamma,
              cfg.discountMode, &err, macroAllowGammaOverride)) {
        fprintf(stderr, "Error validating --macro-rollouts[%zu] (%s): %s\n", k,
                macroRolloutPaths[k].c_str(), err.c_str());
        return 1;
      }
      if (k > 0
          && !das::macro::validateRolloutLayerConsistency(macroRolloutLayers[0],
                                                          macroRolloutLayers[k], &err)) {
        fprintf(stderr, "Error validating --macro-rollouts[%zu] (%s): %s\n", k,
                macroRolloutPaths[k].c_str(), err.c_str());
        return 1;
      }
      if (!trainPassSeeds.insert(macroRolloutLayers[k].header.passSeed).second) {
        fprintf(stderr, "Error: duplicate passSeed (%llu) across --macro-rollouts\n",
                static_cast<unsigned long long>(macroRolloutLayers[k].header.passSeed));
        return 1;
      }
      macroCtx.layers.push_back(&macroRolloutLayers[k]);
    }
    evalMacroRolloutLayers.resize(evalMacroRolloutPaths.size());
    std::unordered_set<uint64_t> evalPassSeeds;
    for (size_t k = 0; k < evalMacroRolloutPaths.size(); ++k) {
      if (!das::macro::loadMacroRollout(evalMacroRolloutPaths[k], evalMacroRolloutLayers[k],
                                        &err)) {
        fprintf(stderr, "Error loading --eval-macro-rollouts[%zu] (%s): %s\n", k,
                evalMacroRolloutPaths[k].c_str(), err.c_str());
        return 1;
      }
      if (!das::macro::validateRolloutMatchesGraph(macroGraph, evalMacroRolloutLayers[k], cfg.level,
                                                   cfg.inputSpeed, cfg.rngMode, cfg.gamma,
                                                   cfg.discountMode, &err, macroAllowGammaOverride)
          || !das::macro::validateRolloutLayerConsistency(macroRolloutLayers[0],
                                                          evalMacroRolloutLayers[k], &err)) {
        fprintf(stderr, "Error validating --eval-macro-rollouts[%zu] (%s): %s\n", k,
                evalMacroRolloutPaths[k].c_str(), err.c_str());
        return 1;
      }
      const uint64_t es = evalMacroRolloutLayers[k].header.passSeed;
      if (trainPassSeeds.count(es) != 0 || !evalPassSeeds.insert(es).second) {
        fprintf(stderr,
                "Error: --eval-macro-rollouts[%zu] passSeed (%llu) duplicates a train/eval layer\n",
                k, static_cast<unsigned long long>(es));
        return 1;
      }
      macroCtx.evalLayers.push_back(&evalMacroRolloutLayers[k]);
    }
    macroCtx.graph = &macroGraph;
    macroCtx.allOutOnly = macroAllOutOnly;
    macroCtx.macroMargin = macroMargin;
    macroCtx.allowGammaOverride = macroAllowGammaOverride;
    printf("Closed-MDP Macro Graph: %s (edges=%llu [allOut=%llu], nodes=%llu, mode=%s, "
           "margin=%.4f, trainLayers=%zu [M=%zu]",
           macroGraphPath.c_str(), static_cast<unsigned long long>(macroGraph.header.numEdges),
           static_cast<unsigned long long>(macroGraph.header.numAllOutEdges),
           static_cast<unsigned long long>(macroGraph.header.numMacroNodes),
           macroAllOutOnly ? "Opt1(allOut-only)" : "Opt2(TB-competitive)", macroMargin,
           macroCtx.layers.size(), macroCtx.layers.size() * das::NUM_PIECES);
    if (macroAllowGammaOverride) {
      printf(", gammaOverride=%.6f->%.6f", macroRolloutLayers[0].header.gamma, cfg.gamma);
    }
    if (!macroCtx.evalLayers.empty()) {
      printf(", evalLayers=%zu [M=%zu]", macroCtx.evalLayers.size(),
             macroCtx.evalLayers.size() * das::NUM_PIECES);
    }
    printf(")\n");
  }

  if (useSoft) {
    printf("Soft-Boundary NNUE: %s (v%u, %dx%d, %s, margin=%.3f", boundaryNnPath.c_str(),
           boundaryNn.featureVersion, boundaryNn.h1, boundaryNn.h2,
           das::inputSpeedName(boundaryNn.inputSpeed), boundaryMargin);
    if (hasBoundaryMarginClean) {
      printf(" [clean=%.3f for holes==0,H<=%d]", boundaryMarginClean, boundaryMarginCleanMaxH);
    }
    printf(", scale=%.4f, ply=%d)\n", boundaryScale, boundaryPly);
  }

  auto makeTbHeaderV3 = [&](double emptyVal, double residual) {
    das::TablebaseHeaderV3 h{};
    h.rngMode = static_cast<uint32_t>(cfg.rngMode);
    h.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    h.level = static_cast<uint32_t>(cfg.level);
    h.lineCount = 0U;
    h.reactionTimeFrames = 0U;
    h.flags =
        ((cfg.discountMode == das::DiscountMode::PerLine) ? das::TB_FLAG_DISCOUNT_PER_LINE : 0U)
        | ((cfg.inputSpeed == das::InputSpeed::Hz30) ? das::TB_FLAG_INPUT_30HZ : 0U);
    h.gamma = cfg.gamma;
    h.emptyBoardValue = emptyVal;
    h.bellmanResidual = residual;
    return h;
  };

  int lastCheckpointedOuter = 0;
  cfg.stopRequested = &gStopRequested;
  cfg.onCheckpoint = [&](const std::vector<double> &vSnap, int outerIter, int tb2Refreshes,
                         double emptyV0, double outerDiff, std::string &ckptErr) -> bool {
    const auto ckptStart = std::chrono::steady_clock::now();
    const das::TablebaseHeaderV3 ckptHdr = makeTbHeaderV3(emptyV0, outerDiff);
    if (!das::writeTablebaseV3(outPath, keys, vSnap, ckptHdr, &ckptErr)) {
      return false;
    }
    lastCheckpointedOuter = outerIter;
    const double ckptSec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - ckptStart).count();
    printf("  [checkpoint] saved outer=%d (tb2Refreshes=%d, E[V(0)]=%.5f, diff=%.3e, %.2fs) -> "
           "%s\n",
           outerIter, tb2Refreshes, emptyV0, outerDiff, ckptSec, outPath.c_str());
    fflush(stdout);
    return true;
  };

  printf("Solving NB SRTBV003 L%d (%s, %s, gamma=%.5f [%s], outTb2=%s, tol=%.1e, cache=%s, "
         "threads=%d",
         cfg.level, das::inputSpeedName(cfg.inputSpeed), das::rngModeName(cfg.rngMode), cfg.gamma,
         das::discountModeName(cfg.discountMode), cfg.enableOutTb2 ? "on" : "off", cfg.tolerance,
         das::policyCacheModeName(cfg.policyCacheMode), cfg.numThreads);
  if (cfg.tb2Tolerance > 0.0) {
    printf(", tb2Tol=%.1e", cfg.tb2Tolerance);
  }
  if (cfg.maxTb2Refreshes > 0) {
    printf(", maxTb2Refreshes=%d", cfg.maxTb2Refreshes);
  }
  if (cfg.checkpointEvery > 0) {
    printf(", ckptEvery=%d", cfg.checkpointEvery);
  }
  printf(")...\n");
  fflush(stdout);

  das::SolveResult20 res;
  das::NnSoftBoundaryEval20 softBound{};
  ScopedStopSignalHandler stopGuard;
  if (useSoft) {
    softBound.net = &boundaryNn;
    softBound.margin = boundaryMargin;
    softBound.cleanMargin = hasBoundaryMarginClean ? boundaryMarginClean : -1.0;
    softBound.cleanMaxH = boundaryMarginCleanMaxH;
    softBound.scale = boundaryScale;
    softBound.gravity = das::getGravity20(cfg.level);
    softBound.inputSpeed = cfg.inputSpeed;
    softBound.gamma = cfg.gamma;
    softBound.discountMode = cfg.discountMode;
    softBound.rngMode = cfg.rngMode;
    softBound.use2Ply = (boundaryPly == 2);
    res = das::solve20MPI(keys, cfg, initTb.isLoaded() ? &initTb : nullptr, softBound);
  } else if (useMacro) {
    res = das::solve20MPI(keys, cfg, initTb.isLoaded() ? &initTb : nullptr,
                          das::NoOpBoundaryEval20{}, &macroCtx);
  } else {
    res = das::solve20MPI(keys, cfg, initTb.isLoaded() ? &initTb : nullptr);
  }

  if (!res.ok) {
    fprintf(stderr, "Solver failed: %s\n", res.error.c_str());
    return 1;
  }

  // Release warm-start mapping before final output write and Soft-MC.
  initTb.close();

  if (res.interrupted && res.outerIterations == 0) {
    fprintf(stderr,
            "INTERRUPTED before completing outer 1 -- no partial tablebase written (exit 130)\n");
    return 130;
  }

  const das::TablebaseHeaderV3 hdr = makeTbHeaderV3(res.emptyBoardValue, res.bellmanResidual);

  const bool alreadyCheckpointed =
      res.interrupted && (lastCheckpointedOuter == res.outerIterations);
  if (!alreadyCheckpointed && !das::writeTablebaseV3(outPath, keys, res.values, hdr, &err)) {
    fprintf(stderr, "Error writing %s: %s\n", outPath.c_str(), err.c_str());
    return 1;
  }
  // Restore default signal handling now that the tablebase is safely persisted on disk.
  stopGuard.restore();

  const std::string tb2Tag =
      cfg.enableOutTb2 ? (" | tb2Refreshes=" + std::to_string(res.tb2Refreshes)) : "";

  if (res.interrupted) {
    fprintf(stderr,
            "INTERRUPTED solve_20row (nb) -> %s\n"
            "  %s after outer=%d inner=%d%s\n"
            "  E[V(0)]: %.6f | maxV: %.4f | lastOuterDiff: %.3e | %.2fs (skipping Soft-MC)\n",
            outPath.c_str(),
            alreadyCheckpointed ? "Kept checkpointed tablebase" : "Saved partial tablebase",
            res.outerIterations, res.totalInnerSweeps, tb2Tag.c_str(), res.emptyBoardValue,
            res.maxValue, res.finalOuterDiff, res.elapsedSeconds);
    return 130;
  }

  const das::MaxValueBoardSummary20 maxVSummary =
      das::summarizeMaxValueBoard20(keys, res.values, 1, cfg.gamma, cfg.discountMode);
  const double solvedEmptyVal = res.emptyBoardValue;

  // Free large solver buffers and Double-Q eval layers before optional MC verification.
  std::vector<double>().swap(res.values);
  std::vector<das::BoardKey>().swap(keys);
  macroCtx.evalLayers.clear();
  std::vector<das::macro::MacroRolloutLayer>().swap(evalMacroRolloutLayers);

  const char *convStatus = res.converged ? "YES" : (res.tb2RefreshCapped ? "CAPPED" : "NO");
  printf("DONE solve_20row (nb) -> %s\n"
         "  Converged: %s | outer=%d inner=%d | warmMatched=%zu | cache=%s%s\n"
         "  E[V(0)]: %.6f | maxV: %.4f | residual: %.3e | %.2fs\n",
         outPath.c_str(), convStatus, res.outerIterations, res.totalInnerSweeps,
         res.warmStartMatched, res.usedDiskPolicyCache ? "disk" : "ram", tb2Tag.c_str(),
         res.emptyBoardValue, res.maxValue, res.bellmanResidual, res.elapsedSeconds);
  if (res.hasDoubleQEval) {
    printf("  Double-Q Split-Sample Eval (m=0.0 true policy value): E_eval[V(0)]=%.6f vs "
           "E_solve[V(0)]=%.6f (selection_bias=%+.6f, sweeps=%d, diff=%.3e)\n",
           res.doubleQEmptyBoardValue, res.emptyBoardValue,
           res.emptyBoardValue - res.doubleQEmptyBoardValue, res.doubleQSweeps,
           res.doubleQResidual);
  }
  das::printMaxValueBoardSummary20(maxVSummary, 1);
  fflush(stdout);

  bool mcFailed = false;
  if (mcGames > 0) {
    // Use MappedDasTablebase directly: zero anonymous RAM and zero index rebuild wait at 20M-50M.
    das::MappedDasTablebase writtenTb;
    if (!writtenTb.open(outPath, &err)) {
      fprintf(stderr, "Error re-opening %s for Soft-MC: %s\n", outPath.c_str(), err.c_str());
      return 1;
    }
    writtenTb.adviseRandom();
    if (useMacro) {
      const das::MacroGraphMcResult20 mc = das::evaluateMacroGraphMC20(
          writtenTb, macroGraph, macroCtx.layers, macroAllOutOnly, macroMargin, mcGames, mcSeed,
          cfg.numThreads, das::DEFAULT_SOFT_MC_MAX_STEPS, macroAllowGammaOverride);
      printf("  Macro-Graph-MC (%d games): mean=%.5f +/- %.5f | E[V(0)]=%.5f | z=%.2f | "
             "steps=%.1f | tb2=%.2f/g | macroExits=%.2f/g (re=%.2f%%)\n",
             mc.numGames, mc.meanReturn, mc.stdError, writtenTb.emptyBoardValue(), mc.zScore,
             mc.meanSteps, mc.meanTb2Reentries, mc.meanMacroExits, mc.macroReentryRate);
      if (solvedEmptyVal >= 0.0) {
        if (macroMargin == 0.0) {
          if (!std::isfinite(mc.zScore) || mc.zScore > 3.5) {
            mcFailed = true;
          }
        } else {
          // With macroMargin > 0, unpenalized realized graph return is a lower-bound check:
          // realized mean must not fall more than 3.5 SE below E_solved[V(0)].
          if (!std::isfinite(mc.meanReturn)
              || (mc.meanReturn + 3.5 * mc.stdError < writtenTb.emptyBoardValue())) {
            mcFailed = true;
          }
        }
      }
    } else {
      const das::SoftMcResult20 mc =
          useSoft
              ? das::evaluateSoftBoundaryMC20(writtenTb, mcGames, mcSeed, cfg.numThreads, softBound,
                                              das::DEFAULT_SOFT_MC_MAX_STEPS, cfg.enableOutTb2)
              : das::evaluateSoftBoundaryMC20(writtenTb, mcGames, mcSeed, cfg.numThreads,
                                              das::NoOpBoundaryEval20{},
                                              das::DEFAULT_SOFT_MC_MAX_STEPS, cfg.enableOutTb2);
      printf("  Soft-MC (%d games): mean=%.5f +/- %.5f | E[V(0)]=%.5f | z=%.2f | steps=%.1f | "
             "exit=%.1f%%",
             mc.numGames, mc.meanReturn, mc.stdError, writtenTb.emptyBoardValue(), mc.zScore,
             mc.meanSteps, mc.exitRate);
      if (cfg.enableOutTb2) {
        printf(" | tb2=%.2f/g", mc.meanTb2Reentries);
      }
      printf("\n");
      if (solvedEmptyVal >= 0.0 && (!std::isfinite(mc.zScore) || mc.zScore > 3.5)) {
        mcFailed = true;
      }
    }
  }
  if (maxVSummary.exceedsTheoreticalMax) {
    fprintf(stderr,
            "ERROR: saved %s, halting downstream stages because maxV (%.4f) exceeds theoretical "
            "upper bound (%.4f)\n",
            outPath.c_str(), maxVSummary.maxValue, maxVSummary.theoreticalMax);
    return 3;
  }
  if (mcFailed) {
    fprintf(stderr, "ERROR: Soft-MC verification exceeded 3.5 sigma; saved TB retained at %s.\n",
            outPath.c_str());
    return 2;
  }
  return 0;
}
