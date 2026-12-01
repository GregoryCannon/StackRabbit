// solve_nnb_20row.cpp — Stationary 20-row No-Next-Box (no mid-air adjustments) MPI solver CLI
// (SRTBN002). Supports both Scalar V(b) (20 B/board) and Piece V(b, prev) (44 B/board), Hard and
// Frozen-NN Soft-Boundary MPI with --boundary-scale, warm-start --init / --init-scale, exact
// scalar projection (--project-scalar-from), legacy V(b, cur) SRTBN001 -> V(b, prev) SRTBN002
// conversion (--convert-vcur-to-vprev), unmasked maxVBoard inspection, and Soft-MC checks.

#include "nnb_cli_utils.hpp"
#include "nnb_io_20row.hpp"
#include "nnb_nnue_20row.hpp"
#include "nnb_solver_20row.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

void printUsage(FILE *stream, const char *prog) {
  fprintf(stream,
          "Usage:\n"
          "  Solve:   %s --in=STATES_OR_NNB_TB --out=OUT_NNB_TB --mode=scalar|piece "
          "--rng=nes|uniform [options]\n"
          "  Project: %s --project-scalar-from=PIECE_SRTBN002_TB --out=OUT_SCALAR_TB\n"
          "  Convert: %s --convert-vcur-to-vprev=LEGACY_SRTBN001_PIECE_TB --out=OUT_SRTBN002_TB\n"
          "Options:\n"
          "  --init=PATH                 Warm-start SRTBN002 matching --mode\n"
          "  --init-scale=F              Warm-start value multiplier > 0 (default 1.0)\n"
          "  --level=19|18               Stationary level (default 19)\n"
          "  --gamma=F                   Discount factor in (0, 1] (default 0.995)\n"
          "  --discount-mode=piece|line  Per-piece or per-line discount (default piece)\n"
          "  --boundary-nn=PATH          Frozen SRNNN002 NNUE for Soft-Boundary MPI\n"
          "  --boundary-margin=F         Conservative soft-boundary subtraction (default 0.6)\n"
          "  --boundary-scale=F          Boundary NNUE output multiplier > 0 (default 1.0)\n"
          "  --tol=F                     Outer convergence tolerance (default 1e-5)\n"
          "  --inner-sweeps=N            Max policy-eval sweeps per outer iter (default 200)\n"
          "  --max-outer=N               Max outer MPI iterations (default 80)\n"
          "  --max-v-guard=F             Divergence abort ceiling (default 500.0)\n"
          "  --policy-cache=auto|ram|disk Policy cache mode (default auto)\n"
          "  --mc-games=N                Soft-MC verification games (default 10000, 0=skip)\n"
          "  --mc-seed=U64               Soft-MC verification seed (default 90000000)\n"
          "  --threads=N                 Worker threads (default auto)\n",
          prog, prog, prog);
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::nnb::cli;

  std::string inPath;
  std::string outPath;
  std::string projectFromPath;
  std::string convertFromV1Path;
  std::string initPath;
  std::string boundaryNnPath;
  bool hasMode = false;
  bool hasRng = false;
  bool hasInitScale = false;
  bool hasBoundaryMargin = false;
  bool hasBoundaryScale = false;
  bool hasSolveOnlyFlag = false;
  double boundaryMargin = 0.6;
  double boundaryScale = 1.0;
  int mcGames = 10000;
  uint64_t mcSeed = 90000000ULL;

  das::nnb::NnbSolveConfig20 cfg;
  cfg.base.verbose = true;
  cfg.base.numThreads = 0;
  std::unordered_set<std::string> seenFlags;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    std::string_view val;
    if (tryPrefix(arg, "--in=", val)) {
      if (!markUniqueFlag(seenFlags, "--in") || !parseNonEmptyPath(val, "--in", inPath)) {
        return 1;
      }
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seenFlags, "--out") || !parseNonEmptyPath(val, "--out", outPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--project-scalar-from=", val)) {
      if (!markUniqueFlag(seenFlags, "--project-scalar-from")
          || !parseNonEmptyPath(val, "--project-scalar-from", projectFromPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--convert-vcur-to-vprev=", val)) {
      if (!markUniqueFlag(seenFlags, "--convert-vcur-to-vprev")
          || !parseNonEmptyPath(val, "--convert-vcur-to-vprev", convertFromV1Path)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--mode")) {
        return 1;
      }
      if (!das::nnb::parseNnbMode(val, cfg.mode)) {
        fprintf(stderr, "Error: invalid --mode (expected scalar or piece)\n");
        return 1;
      }
      hasMode = true;
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--rng=", val)) {
      if (!markUniqueFlag(seenFlags, "--rng")) {
        return 1;
      }
      if (!das::parseRngMode(val, cfg.base.rngMode)) {
        fprintf(stderr, "Error: invalid --rng (expected nes or uniform)\n");
        return 1;
      }
      hasRng = true;
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--init=", val)) {
      if (!markUniqueFlag(seenFlags, "--init") || !parseNonEmptyPath(val, "--init", initPath)) {
        return 1;
      }
      hasSolveOnlyFlag = true;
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
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--level=", val)) {
      if (!markUniqueFlag(seenFlags, "--level")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.base.level) || (cfg.base.level != 18 && cfg.base.level != 19)) {
        fprintf(stderr, "Error: invalid --level (expected 18 or 19)\n");
        return 1;
      }
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--gamma=", val)) {
      if (!markUniqueFlag(seenFlags, "--gamma")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.base.gamma)
          || cfg.base.gamma <= 0.0
          || cfg.base.gamma > 1.0) {
        fprintf(stderr, "Error: invalid --gamma (expected in (0, 1])\n");
        return 1;
      }
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--discount-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--discount-mode")) {
        return 1;
      }
      if (!das::parseDiscountMode(val, cfg.base.discountMode)) {
        fprintf(stderr, "Error: invalid --discount-mode (expected piece or line)\n");
        return 1;
      }
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--boundary-nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--boundary-nn")
          || !parseNonEmptyPath(val, "--boundary-nn", boundaryNnPath)) {
        return 1;
      }
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--boundary-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--boundary-margin")) {
        return 1;
      }
      if (!parseStrictDouble(val, boundaryMargin) || boundaryMargin < 0.0) {
        fprintf(stderr, "Error: invalid --boundary-margin\n");
        return 1;
      }
      hasBoundaryMargin = true;
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--boundary-scale=", val)) {
      if (!markUniqueFlag(seenFlags, "--boundary-scale")) {
        return 1;
      }
      if (!parseStrictDouble(val, boundaryScale) || boundaryScale <= 0.0) {
        fprintf(stderr, "Error: invalid --boundary-scale (expected > 0)\n");
        return 1;
      }
      hasBoundaryScale = true;
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--tol=", val)) {
      if (!markUniqueFlag(seenFlags, "--tol")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.base.tolerance) || cfg.base.tolerance <= 0.0) {
        fprintf(stderr, "Error: invalid --tol\n");
        return 1;
      }
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--inner-sweeps=", val)) {
      if (!markUniqueFlag(seenFlags, "--inner-sweeps")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.base.innerEvalSweeps) || cfg.base.innerEvalSweeps < 0) {
        fprintf(stderr, "Error: invalid --inner-sweeps\n");
        return 1;
      }
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--max-outer=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-outer")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.base.maxOuterIterations) || cfg.base.maxOuterIterations <= 0) {
        fprintf(stderr, "Error: invalid --max-outer\n");
        return 1;
      }
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--max-v-guard=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-v-guard")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.base.maxValueDivergenceGuard)
          || cfg.base.maxValueDivergenceGuard <= 0.0) {
        fprintf(stderr, "Error: invalid --max-v-guard\n");
        return 1;
      }
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--policy-cache=", val)) {
      if (!markUniqueFlag(seenFlags, "--policy-cache")) {
        return 1;
      }
      if (!das::parsePolicyCacheMode(val, cfg.base.policyCacheMode)) {
        fprintf(stderr, "Error: invalid --policy-cache (expected auto, ram, or disk)\n");
        return 1;
      }
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--mc-games=", val)) {
      if (!markUniqueFlag(seenFlags, "--mc-games")) {
        return 1;
      }
      if (!parseStrictInt(val, mcGames) || mcGames < 0) {
        fprintf(stderr, "Error: invalid --mc-games\n");
        return 1;
      }
      hasSolveOnlyFlag = true;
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
      hasSolveOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seenFlags, "--threads")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.base.numThreads) || cfg.base.numThreads < 0) {
        fprintf(stderr, "Error: invalid --threads\n");
        return 1;
      }
      hasSolveOnlyFlag = true;
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return 1;
  }

  if (outPath.empty()) {
    fprintf(stderr, "Error: --out is required\n");
    return 1;
  }

  // Projection and conversion modes are strictly mutually exclusive with each other and solve
  // flags.
  if (!projectFromPath.empty() && !convertFromV1Path.empty()) {
    fprintf(stderr, "Error: --project-scalar-from and --convert-vcur-to-vprev are mutually "
                    "exclusive\n");
    return 1;
  }
  if (!projectFromPath.empty()) {
    if (hasSolveOnlyFlag) {
      fprintf(stderr, "Error: --project-scalar-from cannot be combined with solve flags\n");
      return 1;
    }
    std::string err;
    if (!das::nnb::projectNnbPieceToScalarFile(projectFromPath, outPath, &err)) {
      fprintf(stderr, "Error: %s\n", err.c_str());
      return 1;
    }
    das::nnb::MappedNnbTablebase checkTb;
    if (!checkTb.open(outPath, &err)) {
      fprintf(stderr, "Error verifying projected output %s: %s\n", outPath.c_str(), err.c_str());
      return 1;
    }
    printf("Projected %llu boards -> %s (mode=scalar rng=%s E[V(0)]=%.6f)\n",
           static_cast<unsigned long long>(checkTb.size()), outPath.c_str(),
           das::rngModeName(checkTb.rngMode()), checkTb.emptyBoardValue());
    return 0;
  }
  if (!convertFromV1Path.empty()) {
    if (hasSolveOnlyFlag) {
      fprintf(stderr, "Error: --convert-vcur-to-vprev cannot be combined with solve flags\n");
      return 1;
    }
    std::string err;
    if (!das::nnb::convertNnbVcurV1ToVprevV2File(convertFromV1Path, outPath, &err)) {
      fprintf(stderr, "Error: %s\n", err.c_str());
      return 1;
    }
    das::nnb::MappedNnbTablebase checkTb;
    if (!checkTb.open(outPath, &err)) {
      fprintf(stderr, "Error verifying converted output %s: %s\n", outPath.c_str(), err.c_str());
      return 1;
    }
    printf("Converted %llu boards (V_cur SRTBN001 -> V_prev SRTBN002) -> %s (mode=piece rng=%s "
           "E[V(0)]=%.6f)\n",
           static_cast<unsigned long long>(checkTb.size()), outPath.c_str(),
           das::rngModeName(checkTb.rngMode()), checkTb.emptyBoardValue());
    return 0;
  }

  if (inPath.empty() || !hasMode || !hasRng) {
    fprintf(stderr, "Error: --in, --out, --mode, and --rng are required for solve mode\n");
    return 1;
  }
  if (hasInitScale && initPath.empty()) {
    fprintf(stderr, "Error: --init-scale requires --init\n");
    return 1;
  }
  if ((hasBoundaryMargin || hasBoundaryScale) && boundaryNnPath.empty()) {
    fprintf(stderr, "Error: --boundary-margin/--boundary-scale require --boundary-nn\n");
    return 1;
  }
  if (das::detail::isSameFilePath(inPath, outPath)
      || das::detail::isSameFilePath(initPath, outPath)
      || das::detail::isSameFilePath(boundaryNnPath, outPath)) {
    fprintf(stderr, "Error: --out must not alias --in, --init, or --boundary-nn\n");
    return 1;
  }
  if (cfg.base.numThreads == 0) {
    cfg.base.numThreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }

  std::string err;
  das::nnb::NnbDasNet boundaryNet;
  const bool useSoft = !boundaryNnPath.empty();
  if (useSoft) {
    if (!boundaryNet.load(boundaryNnPath, &err)) {
      fprintf(stderr, "Error loading --boundary-nn: %s\n", err.c_str());
      return 1;
    }
    if (boundaryNet.mode() != cfg.mode) {
      fprintf(stderr, "Error: --boundary-nn mode (%s) does not match solver --mode (%s)\n",
              das::nnb::nnbModeName(boundaryNet.mode()), das::nnb::nnbModeName(cfg.mode));
      return 1;
    }
    if (boundaryNet.rngMode != cfg.base.rngMode) {
      fprintf(stderr, "Error: --boundary-nn rng (%s) does not match solver --rng (%s)\n",
              das::rngModeName(boundaryNet.rngMode), das::rngModeName(cfg.base.rngMode));
      return 1;
    }
  }

  das::nnb::NnbSoftBoundaryEval20 softEval{};
  softEval.net = useSoft ? &boundaryNet : nullptr;
  softEval.boundaryMargin = boundaryMargin;
  softEval.boundaryScale = boundaryScale;
  softEval.gravity = das::getGravity20(cfg.base.level);

  bool exceedsTheoreticalMax = false;
  double solvedEmptyVal = das::MISSING_BOARD_VALUE;
  {
    std::vector<das::BoardKey> keys;
    if (!das::nnb::loadBoardKeysFromStatesOrNnbTb(inPath, keys, &err)) {
      fprintf(stderr, "Error loading --in: %s\n", err.c_str());
      return 1;
    }
    das::nnb::MappedNnbTablebase initTb;
    if (!initPath.empty()) {
      if (!initTb.open(initPath, &err)) {
        fprintf(stderr, "Error loading --init: %s\n", err.c_str());
        return 1;
      }
      if (initTb.mode() != cfg.mode) {
        fprintf(stderr, "Error: --init mode (%s) does not match solver --mode (%s)\n",
                das::nnb::nnbModeName(initTb.mode()), das::nnb::nnbModeName(cfg.mode));
        return 1;
      }
      if (initTb.level() != cfg.base.level) {
        fprintf(stderr, "Error: --init level (%d) does not match solver --level (%d)\n",
                initTb.level(), cfg.base.level);
        return 1;
      }
      if (initTb.rngMode() != cfg.base.rngMode) {
        fprintf(stderr, "Error: --init rng (%s) does not match solver --rng (%s)\n",
                das::rngModeName(initTb.rngMode()), das::rngModeName(cfg.base.rngMode));
        return 1;
      }
      initTb.adviseSequential();
    }

    printf("Solving NNB SRTBN002: boards=%zu mode=%s level=%d rng=%s gamma=%.5f [%s] "
           "boundary=%s(m=%.3f, scale=%.4f) init=%s(scale=%.4f) threads=%d\n",
           keys.size(), das::nnb::nnbModeName(cfg.mode), cfg.base.level,
           das::rngModeName(cfg.base.rngMode), cfg.base.gamma,
           das::discountModeName(cfg.base.discountMode), useSoft ? "soft-nn" : "hard-0",
           useSoft ? boundaryMargin : 0.0, useSoft ? boundaryScale : 1.0,
           initPath.empty() ? "cold" : "warm", cfg.initScale, cfg.base.numThreads);
    fflush(stdout);

    const das::SolveResult20 res =
        useSoft
            ? das::nnb::solve20NnbMPI(keys, cfg, softEval, initTb.isLoaded() ? &initTb : nullptr)
            : das::nnb::solve20NnbMPI(keys, cfg, das::nnb::NoOpNnbBoundaryEval20{},
                                      initTb.isLoaded() ? &initTb : nullptr);
    if (initTb.isLoaded()) {
      initTb.adviseDontNeed();
    }
    if (!res.ok) {
      fprintf(stderr, "Solve failed: %s\n", res.error.c_str());
      return 1;
    }

    const auto maxSummary = das::nnb::summarizeMaxValueBoardNnb20(
        keys, res.values, cfg.mode, cfg.base.gamma, cfg.base.discountMode);
    exceedsTheoreticalMax = maxSummary.exceedsTheoreticalMax;
    solvedEmptyVal = res.emptyBoardValue;

    const auto hdr = das::nnb::makeNnbHeader(
        static_cast<uint64_t>(keys.size()), cfg.mode, cfg.base.rngMode, cfg.base.level,
        cfg.base.gamma, cfg.base.discountMode, res.emptyBoardValue, res.bellmanResidual);
    if (!das::nnb::writeNnbTablebase(outPath, hdr, keys, res.values, &err)) {
      fprintf(stderr, "Error saving --out: %s\n", err.c_str());
      return 1;
    }

    printf("Solved in %.2fs: outer=%d inner=%d converged=%s warmMatched=%zu residual=%.3e "
           "E[V(0)]=%.6f maxV=%.6f (theoreticalMax=%.4f)\n",
           res.elapsedSeconds, res.outerIterations, res.totalInnerSweeps,
           res.converged ? "yes" : "NO", res.warmStartMatched, res.bellmanResidual,
           res.emptyBoardValue, res.maxValue, maxSummary.theoreticalMax);
    if (maxSummary.found) {
      printf("maxVBoard: idx=%zu %s=%s H=%d holes=%d surf=[%d,%d,%d,%d,%d,%d,%d,%d,%d,%d] %s\n",
             maxSummary.boardIndex, (maxSummary.pieceIndex >= 0) ? "prev" : "mode",
             (maxSummary.pieceIndex >= 0)
                 ? std::string(1, das::PIECE_CHARS[maxSummary.pieceIndex]).c_str()
                 : "scalar",
             maxSummary.maxHeight, maxSummary.numHoles, maxSummary.surface[0],
             maxSummary.surface[1], maxSummary.surface[2], maxSummary.surface[3],
             maxSummary.surface[4], maxSummary.surface[5], maxSummary.surface[6],
             maxSummary.surface[7], maxSummary.surface[8], maxSummary.surface[9],
             maxSummary.exceedsTheoreticalMax ? "EXCEEDS_THEORETICAL_MAX!" : "ok");
    }
    fflush(stdout);
  }

  bool mcFailed = false;
  if (mcGames > 0) {
    das::nnb::IndexedNnbTablebase fastTb;
    if (!fastTb.load(outPath, &err)) {
      fprintf(stderr, "Error loading saved tablebase for Soft-MC: %s\n", err.c_str());
      return 1;
    }
    const das::SoftMcResult20 mc =
        useSoft
            ? das::nnb::evaluateSoftBoundaryMcNnb20(fastTb, mcGames, mcSeed, cfg.base.numThreads,
                                                    softEval)
            : das::nnb::evaluateSoftBoundaryMcNnb20(fastTb, mcGames, mcSeed, cfg.base.numThreads,
                                                    das::nnb::NoOpNnbBoundaryEval20{});
    if (solvedEmptyVal < 0.0) {
      printf("Soft-MC (%dg, seed=%llu): mean=%.6f +/- %.6f (empty board missing from TB) "
             "steps=%.2f outTerm=%.2f%%\n",
             mc.numGames, static_cast<unsigned long long>(mcSeed), mc.meanReturn, mc.stdError,
             mc.meanSteps, mc.exitRate);
    } else {
      const bool pass = std::isfinite(mc.zScore) && (mc.zScore <= 3.5);
      mcFailed = !pass;
      printf("Soft-MC (%dg, seed=%llu): mean=%.6f +/- %.6f vs E[V(0)]=%.6f (z=%.2f %s) "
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
