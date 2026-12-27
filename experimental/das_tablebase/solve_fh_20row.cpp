// solve_fh_20row.cpp — Finite-horizon undiscounted single-pass DAG solver CLI (SRTBS001).
// Builds (or reuses via --graph-cache) an SRFHGR01 (hard/stationary/OUT->TB2) or boundary-agnostic
// SRFHGR02 (SRNNF002/SRNNF001 ensemble + sequential exact or banded sidecars) transition graph,
// solves exact V_RT(b, c, d, L) across L = maxLines down to minLines, runs per-slice unmasked
// maxVBoard checks, and verifies the written SRTBS001 via Finite-Horizon RT Soft-MC.

#include "cli_utils_20row.hpp"
#include "solver_fh_20row.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage: %s --in=STATES_OR_TB --out=OUT_TBS [options]\n"
      "  --level=19|18            Speed regime (19 -> g=2, 18 -> g=3; default 19)\n"
      "  --min-lines=N            Lowest line slice to solve (default 220)\n"
      "  --max-lines=N            Highest line slice to solve (default 229)\n"
      "  --terminal-lines=N       Horizon cutoff line count (default 230)\n"
      "  --terminal-tb=PATH       Optional SRTBS001 handoff TB for L + lc >= terminal-lines\n"
      "  --das-buckets=2|3        DAS buckets (default 2)\n"
      "  --rt=0..60               Reaction time in frames (default 18)\n"
      "  --quicktaps=0|1          Enable X.X quicktaps in move search (default 0)\n"
      "  --rng=nes|uniform        RNG mode (default nes)\n"
      "  --boundary-nn=PATHS      Optional Next-Box boundary NNUE(s): single SRNNV001\n"
      "                           (stationary) or 1..4 comma-separated SRNNF002/SRNNF001 (FH)\n"
      "                           ensemble seed models (pointwise minimum)\n"
      "  --boundary-margin=F      Boundary NNUE safety margin (SRNNV001: Tetris-eq, default 0.15;\n"
      "                           SRNNF002: [0..1] in 36k-pt units, default 0.0; SRNNF001:\n"
      "                           [0..1] fraction of E_{k-1}(L), default 0.0; needs "
      "--boundary-nn)\n"
      "  --boundary-scale-tb=PATH Prior-round SRTBS001 for fixed E_{k-1}(L) scaling (required\n"
      "                           for SRNNF001; rejected for SRNNF002; mutually exclusive with\n"
      "                           --stat-tb, --stat-empty, --terminal-tb, --out-tb2=1)\n"
      "  --boundary-bands=N       FH distance bands (0=exact per-slice windows [default], 1..8;\n"
      "                           alias --fh-boundary-bands; requires FH --boundary-nn)\n"
      "  --out-tb2=0|1            Enable ply-2 OUT->TB2 re-entry inside solver (default 0;\n"
      "                           mutually exclusive with --terminal-tb and FH --boundary-nn)\n"
      "  --stat-tb=PATH           Stationary SRTBV004/SRTBV003 for E[V_stat(0,full)] (SRNNV001;\n"
      "                           SRTBV004 also provides O(1) ply-2 ranking when --out-tb2=1)\n"
      "  --stat-empty=F           Explicit E[V_stat(0,full)] (SRNNV001; mutually exclusive with\n"
      "                           --stat-tb and --boundary-scale-tb)\n"
      "  --graph-cache=PATH       Optional persistent SRFHGR01 / SRFHGR02 transition graph cache\n"
      "  --limit=N                Solve only the first N sorted boards (smoke tests)\n"
      "  --mc-games=N             Finite-horizon RT Soft-MC games (default 4000, 0=skip)\n"
      "  --mc-seed=U64            Soft-MC seed (default 90000000)\n"
      "  --threads=N              Worker threads (default auto)\n",
      prog);
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;

  std::string inPath, outPath, boundaryNnArg, statTbPath, terminalTbPath, boundaryScaleTbPath;
  std::vector<std::string> boundaryNnPaths;
  double rawBoundaryMargin = 0.0;
  bool hasBoundaryMargin = false;
  bool hasStatEmpty = false;
  bool hasFhBoundaryBands = false;
  int mcGames = 4000;
  uint64_t mcSeed = 90000000ULL;
  size_t limit = 0;

  das::SolveFhConfig20 cfg{};
  cfg.levelBand = 19;
  cfg.minLines = 220;
  cfg.maxLines = 229;
  cfg.terminalLines = das::FH_DEFAULT_TERMINAL_LINES;
  cfg.numDasBuckets = 2;
  cfg.rngMode = das::RngMode::Nes;
  cfg.move.reactionTime = 18;
  cfg.move.enableQuicktaps = false;
  cfg.boundaryMargin = 0.15;
  cfg.verbose = true;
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
      continue;
    }
    if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seenFlags, "--out") || !parseNonEmptyPath(val, "--out", outPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--boundary-nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--boundary-nn")
          || !parseCommaPathList(val, "--boundary-nn",
                                 static_cast<size_t>(das::FH_MAX_BOUNDARY_ENSEMBLE),
                                 boundaryNnPaths)) {
        return 1;
      }
      boundaryNnArg = std::string(val);
      continue;
    }
    if (tryPrefix(arg, "--stat-tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--stat-tb")
          || !parseNonEmptyPath(val, "--stat-tb", statTbPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--boundary-scale-tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--boundary-scale-tb")
          || !parseNonEmptyPath(val, "--boundary-scale-tb", boundaryScaleTbPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--terminal-tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--terminal-tb")
          || !parseNonEmptyPath(val, "--terminal-tb", terminalTbPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--graph-cache=", val)) {
      if (!markUniqueFlag(seenFlags, "--graph-cache")
          || !parseNonEmptyPath(val, "--graph-cache", cfg.graphCachePath)) {
        return 1;
      }
      continue;
    }
    bool ok = true;
    if (tryPrefix(arg, "--level=", val)) {
      if (!markUniqueFlag(seenFlags, "--level")) {
        return 1;
      }
      ok = parseStrictInt(val, cfg.levelBand) && (cfg.levelBand == 18 || cfg.levelBand == 19);
    } else if (tryPrefix(arg, "--min-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--min-lines")) {
        return 1;
      }
      ok = parseStrictInt(val, cfg.minLines) && cfg.minLines >= 0;
    } else if (tryPrefix(arg, "--max-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-lines")) {
        return 1;
      }
      ok = parseStrictInt(val, cfg.maxLines) && cfg.maxLines >= 0;
    } else if (tryPrefix(arg, "--terminal-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--terminal-lines")) {
        return 1;
      }
      ok = parseStrictInt(val, cfg.terminalLines)
           && cfg.terminalLines > 0
           && cfg.terminalLines <= das::FH_MAX_SUPPORTED_LINES;
    } else if (tryPrefix(arg, "--das-buckets=", val)) {
      if (!markUniqueFlag(seenFlags, "--das-buckets")) {
        return 1;
      }
      ok = parseStrictInt(val, cfg.numDasBuckets) && das::isValidDasBucketCount(cfg.numDasBuckets);
    } else if (tryPrefix(arg, "--rt=", val)) {
      if (!markUniqueFlag(seenFlags, "--rt")) {
        return 1;
      }
      ok = parseStrictInt(val, cfg.move.reactionTime)
           && cfg.move.reactionTime >= 0
           && cfg.move.reactionTime <= 60;
    } else if (tryPrefix(arg, "--quicktaps=", val)) {
      if (!markUniqueFlag(seenFlags, "--quicktaps")) {
        return 1;
      }
      ok = parseStrictBool01(val, cfg.move.enableQuicktaps);
    } else if (tryPrefix(arg, "--rng=", val)) {
      if (!markUniqueFlag(seenFlags, "--rng")) {
        return 1;
      }
      ok = das::parseRngMode(val, cfg.rngMode);
    } else if (tryPrefix(arg, "--boundary-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--boundary-margin")) {
        return 1;
      }
      ok = parseStrictDouble(val, rawBoundaryMargin) && rawBoundaryMargin >= 0.0;
      hasBoundaryMargin = true;
    } else if (tryPrefix(arg, "--boundary-bands=", val)
               || tryPrefix(arg, "--fh-boundary-bands=", val)) {
      if (!markUniqueFlag(seenFlags, "--boundary-bands")) {
        return 1;
      }
      ok = parseStrictInt(val, cfg.fhBoundaryBands)
           && cfg.fhBoundaryBands >= 0
           && cfg.fhBoundaryBands <= das::FH_MAX_BOUNDARY_BANDS;
      hasFhBoundaryBands = true;
    } else if (tryPrefix(arg, "--out-tb2=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-tb2")) {
        return 1;
      }
      ok = parseStrictBool01(val, cfg.enableOutTb2);
    } else if (tryPrefix(arg, "--stat-empty=", val)) {
      if (!markUniqueFlag(seenFlags, "--stat-empty")) {
        return 1;
      }
      ok = parseStrictDouble(val, cfg.statEmptyVal) && cfg.statEmptyVal > 0.0;
      hasStatEmpty = true;
    } else if (tryPrefix(arg, "--limit=", val)) {
      if (!markUniqueFlag(seenFlags, "--limit")) {
        return 1;
      }
      ok = parseStrictInt(val, limit) && limit > 0;
    } else if (tryPrefix(arg, "--mc-games=", val)) {
      if (!markUniqueFlag(seenFlags, "--mc-games")) {
        return 1;
      }
      ok = parseStrictInt(val, mcGames) && mcGames >= 0;
    } else if (tryPrefix(arg, "--mc-seed=", val)) {
      if (!markUniqueFlag(seenFlags, "--mc-seed")) {
        return 1;
      }
      ok = parseStrictInt(val, mcSeed);
    } else if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seenFlags, "--threads")) {
        return 1;
      }
      ok = parseStrictInt(val, cfg.numThreads) && cfg.numThreads >= 0;
    } else {
      fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
      return 1;
    }
    if (!ok) {
      fprintf(stderr, "Error: invalid value in '%.*s'\n", static_cast<int>(arg.size()), arg.data());
      return 1;
    }
  }

  if (inPath.empty() || outPath.empty()) {
    fprintf(stderr, "Error: --in and --out are required\n");
    return 1;
  }
  if (cfg.minLines > cfg.maxLines || cfg.maxLines != cfg.terminalLines - 1) {
    fprintf(stderr,
            "Error: require 0 <= --min-lines (%d) <= --max-lines (%d) == --terminal-lines - 1 "
            "(%d)\n",
            cfg.minLines, cfg.maxLines, cfg.terminalLines - 1);
    return 1;
  }
  if (cfg.enableOutTb2 && !terminalTbPath.empty()) {
    fprintf(stderr, "Error: --out-tb2=1 and --terminal-tb are mutually exclusive\n");
    return 1;
  }
  if (hasBoundaryMargin && boundaryNnPaths.empty()) {
    fprintf(stderr, "Error: --boundary-margin requires --boundary-nn\n");
    return 1;
  }
  if (hasFhBoundaryBands && boundaryNnPaths.empty()) {
    fprintf(stderr, "Error: --boundary-bands requires a finite-horizon --boundary-nn\n");
    return 1;
  }
  if (hasFhBoundaryBands
      && (!statTbPath.empty() || hasStatEmpty || cfg.enableOutTb2 || !terminalTbPath.empty())) {
    fprintf(stderr, "Error: --boundary-bands is only valid with a finite-horizon --boundary-nn "
                    "(mutually exclusive with --stat-tb, --stat-empty, --out-tb2=1, "
                    "--terminal-tb)\n");
    return 1;
  }
  if (!boundaryScaleTbPath.empty() && boundaryNnPaths.empty()) {
    fprintf(stderr, "Error: --boundary-scale-tb requires an SRNNF001 --boundary-nn\n");
    return 1;
  }
  if (!statTbPath.empty() && hasStatEmpty) {
    fprintf(stderr, "Error: --stat-tb and --stat-empty are mutually exclusive\n");
    return 1;
  }
  if (!boundaryScaleTbPath.empty() && (!statTbPath.empty() || hasStatEmpty)) {
    fprintf(stderr,
            "Error: --boundary-scale-tb is mutually exclusive with --stat-tb / --stat-empty\n");
    return 1;
  }
  if (!boundaryScaleTbPath.empty() && (cfg.enableOutTb2 || !terminalTbPath.empty())) {
    fprintf(
        stderr,
        "Error: --boundary-scale-tb is mutually exclusive with --out-tb2=1 and --terminal-tb\n");
    return 1;
  }
  if (hasStatEmpty && boundaryNnPaths.empty()) {
    fprintf(stderr, "Error: --stat-empty requires --boundary-nn\n");
    return 1;
  }
  if (!statTbPath.empty() && boundaryNnPaths.empty() && !cfg.enableOutTb2) {
    fprintf(stderr, "Error: --stat-tb requires --boundary-nn or --out-tb2=1\n");
    return 1;
  }
  auto aliasesBoundaryNn = [&](const std::string &p) {
    for (const std::string &bp : boundaryNnPaths) {
      if (das::detail::isSameFilePath(bp, p)) {
        return true;
      }
    }
    return false;
  };
  if (das::detail::isSameFilePath(inPath, outPath)
      || aliasesBoundaryNn(outPath)
      || das::detail::isSameFilePath(statTbPath, outPath)
      || das::detail::isSameFilePath(boundaryScaleTbPath, outPath)
      || das::detail::isSameFilePath(terminalTbPath, outPath)
      || das::detail::isSameFilePath(cfg.graphCachePath, outPath)) {
    fprintf(stderr, "Error: --out must not alias any input or cache file\n");
    return 1;
  }
  if (!cfg.graphCachePath.empty()
      && (das::detail::isSameFilePath(cfg.graphCachePath, inPath)
          || aliasesBoundaryNn(cfg.graphCachePath)
          || das::detail::isSameFilePath(cfg.graphCachePath, statTbPath)
          || das::detail::isSameFilePath(cfg.graphCachePath, boundaryScaleTbPath)
          || das::detail::isSameFilePath(cfg.graphCachePath, terminalTbPath))) {
    fprintf(stderr, "Error: --graph-cache must not alias any input file\n");
    return 1;
  }
  if (cfg.numThreads == 0) {
    cfg.numThreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }
  cfg.move.gravity = das::getGravity20(cfg.levelBand);

  std::string err;
  std::vector<das::TinyDasNet> boundaryNns;
  std::vector<const das::TinyDasNet *> boundaryNnPtrs;
  das::FhBoundaryEnsemble boundaryEnsemble{};
  if (!boundaryNnPaths.empty()) {
    boundaryNns.resize(boundaryNnPaths.size());
    boundaryNnPtrs.reserve(boundaryNnPaths.size());
    for (size_t i = 0; i < boundaryNnPaths.size(); ++i) {
      if (!boundaryNns[i].loadForMode(boundaryNnPaths[i], das::PlayMode::NextBox, &err)) {
        fprintf(stderr, "Error loading --boundary-nn[%zu] (%s): %s\n", i,
                boundaryNnPaths[i].c_str(), err.c_str());
        return 1;
      }
      boundaryNnPtrs.push_back(&boundaryNns[i]);
    }
    if (!das::validateFhBoundaryEnsemble(boundaryNnPtrs.data(),
                                         static_cast<int>(boundaryNnPtrs.size()), cfg.levelBand,
                                         cfg.numDasBuckets, cfg.rngMode, boundaryEnsemble, &err)) {
      fprintf(stderr, "Error validating --boundary-nn: %s\n", err.c_str());
      return 1;
    }
    if (boundaryEnsemble.isFiniteHorizon()) {
      if (!statTbPath.empty() || hasStatEmpty) {
        fprintf(stderr, "Error: --stat-tb / --stat-empty cannot be used with %s --boundary-nn\n",
                boundaryEnsemble.primary()->formatMagicTag());
        return 1;
      }
      if (cfg.enableOutTb2 || !terminalTbPath.empty()) {
        fprintf(stderr,
                "Error: --out-tb2=1 and --terminal-tb are unsupported with %s "
                "--boundary-nn\n",
                boundaryEnsemble.primary()->formatMagicTag());
        return 1;
      }
      if (hasBoundaryMargin && rawBoundaryMargin > 1.0) {
        fprintf(stderr, "Error: --boundary-margin for %s must be in [0.0, 1.0] (%s)\n",
                boundaryEnsemble.primary()->formatMagicTag(),
                boundaryEnsemble.isFhRawPoints() ? "36k-pt units" : "fraction of E_{k-1}(L)");
        return 1;
      }
      cfg.fhBoundaryMargin = hasBoundaryMargin ? rawBoundaryMargin : 0.0;
      if (boundaryEnsemble.isFhRawPoints()) {
        if (!boundaryScaleTbPath.empty()) {
          fprintf(stderr, "Error: --boundary-scale-tb is unsupported with SRNNF002 raw-point "
                          "--boundary-nn\n");
          return 1;
        }
      } else {
        if (boundaryScaleTbPath.empty()) {
          fprintf(stderr,
                  "Error: SRNNF001 finite-horizon --boundary-nn requires --boundary-scale-tb\n");
          return 1;
        }
        das::TablebaseHeaderFh scaleHdr{};
        std::vector<das::FhSliceMeta> scaleDir;
        if (!das::readFhTablebaseHeaderAndDir(boundaryScaleTbPath, scaleHdr, scaleDir, &err)) {
          fprintf(stderr, "Error loading --boundary-scale-tb: %s\n", err.c_str());
          return 1;
        }
        if (static_cast<int>(scaleHdr.levelBand) != cfg.levelBand
            || static_cast<int>(scaleHdr.numDasBuckets) != cfg.numDasBuckets
            || scaleHdr.rngMode != static_cast<uint32_t>(cfg.rngMode)
            || static_cast<int>(scaleHdr.terminalLines) != cfg.terminalLines
            || static_cast<int>(scaleHdr.reactionTimeFrames) != cfg.move.reactionTime) {
          fprintf(
              stderr,
              "Error: --boundary-scale-tb metadata (L%u, K=%u, %s, term=%u, rt=%u) does not "
              "match CLI (L%d, K=%d, %s, term=%d, rt=%d)\n",
              scaleHdr.levelBand, scaleHdr.numDasBuckets,
              das::rngModeName(scaleHdr.rngMode == 1U ? das::RngMode::Nes : das::RngMode::Uniform),
              scaleHdr.terminalLines, scaleHdr.reactionTimeFrames, cfg.levelBand, cfg.numDasBuckets,
              das::rngModeName(cfg.rngMode), cfg.terminalLines, cfg.move.reactionTime);
          return 1;
        }
        das::FhGraphHeader tmpMoveHdr{};
        das::fillMoveSearchHeaderFields(tmpMoveHdr, cfg.move);
        if (!das::moveSearchHeaderRulesMatch(tmpMoveHdr, scaleHdr)) {
          fprintf(stderr, "Error: --boundary-scale-tb move-search rules do not match CLI\n");
          return 1;
        }
        if (!das::extractFhEmptyByLineFromDir(scaleHdr, scaleDir, cfg.minLines, cfg.maxLines,
                                              cfg.boundaryEmptyByLine, &err)) {
          fprintf(stderr, "Error validating --boundary-scale-tb: %s\n", err.c_str());
          return 1;
        }
      }
    } else {
      if (!boundaryScaleTbPath.empty()) {
        fprintf(stderr,
                "Error: --boundary-scale-tb requires an SRNNF001 --boundary-nn (got SRNNV001)\n");
        return 1;
      }
      if (hasFhBoundaryBands) {
        fprintf(stderr,
                "Error: --boundary-bands requires a finite-horizon --boundary-nn (got SRNNV001)\n");
        return 1;
      }
      if (statTbPath.empty() && !hasStatEmpty) {
        fprintf(stderr, "Error: stationary SRNNV001 --boundary-nn requires --stat-tb or "
                        "--stat-empty\n");
        return 1;
      }
      if (hasBoundaryMargin) {
        cfg.boundaryMargin = rawBoundaryMargin;
      }
    }
  }

  das::MappedDasRtTablebase statRtTb;
  if (!statTbPath.empty()) {
    const std::string magic = das::peekFileMagic(statTbPath);
    if (magic.size() == 8 && std::memcmp(magic.data(), das::TABLEBASE_V4_MAGIC, 8) == 0) {
      if (!statRtTb.open(statTbPath, &err)) {
        fprintf(stderr, "Error loading --stat-tb: %s\n", err.c_str());
        return 1;
      }
      if (statRtTb.level() != cfg.levelBand
          || statRtTb.rngMode() != cfg.rngMode
          || statRtTb.numDasBuckets() != cfg.numDasBuckets) {
        fprintf(stderr,
                "Error: --stat-tb metadata (L%d, %s, K=%d) does not match CLI (L%d, %s, K=%d)\n",
                statRtTb.level(), das::rngModeName(statRtTb.rngMode()), statRtTb.numDasBuckets(),
                cfg.levelBand, das::rngModeName(cfg.rngMode), cfg.numDasBuckets);
        return 1;
      }
      cfg.statEmptyVal = statRtTb.emptyBoardValue();
      if (!cfg.enableOutTb2) {
        statRtTb.close();
      }
    } else {
      if (boundaryNnPaths.empty() && cfg.enableOutTb2) {
        fprintf(stderr,
                "Error: --stat-tb with --out-tb2=1 and no --boundary-nn requires SRTBV004\n");
        return 1;
      }
      das::MappedDasTablebase stb;
      if (!stb.open(statTbPath, &err)) {
        fprintf(stderr, "Error loading --stat-tb: %s\n", err.c_str());
        return 1;
      }
      if (stb.level() != cfg.levelBand || stb.rngMode() != cfg.rngMode) {
        fprintf(stderr, "Error: --stat-tb metadata (L%d, %s) does not match CLI (L%d, %s)\n",
                stb.level(), das::rngModeName(stb.rngMode()), cfg.levelBand,
                das::rngModeName(cfg.rngMode));
        return 1;
      }
      cfg.statEmptyVal = stb.emptyBoardValue();
    }
    if (!std::isfinite(cfg.statEmptyVal) || cfg.statEmptyVal <= 0.0) {
      fprintf(stderr, "Error: --stat-tb has invalid emptyBoardValue (%.6f)\n", cfg.statEmptyVal);
      return 1;
    }
  }

  if (!boundaryEnsemble.empty()) {
    const das::TinyDasNet &bn0 = *boundaryEnsemble.primary();
    const char *marginSrc = hasBoundaryMargin ? "explicit" : "default";
    if (boundaryEnsemble.isFiniteHorizon()) {
      char bandsBuf[48];
      if (cfg.fhBoundaryBands == 0) {
        if (cfg.fhExactWindowSlices > 0) {
          std::snprintf(bandsBuf, sizeof(bandsBuf), "exact (%d-slice)", cfg.fhExactWindowSlices);
        } else {
          std::snprintf(bandsBuf, sizeof(bandsBuf), "exact (auto 6/4-slice)");
        }
      } else {
        const das::FhBoundaryBandPlan previewPlan = das::buildFhBoundaryBands(
            cfg.minLines, cfg.maxLines, cfg.terminalLines, cfg.fhBoundaryBands);
        std::snprintf(bandsBuf, sizeof(bandsBuf), "%zu (req=%d)", previewPlan.bands.size(),
                      cfg.fhBoundaryBands);
      }
      if (boundaryEnsemble.isFhRawPoints()) {
        printf("Soft-Boundary FH NNUE (%s, M=%d): %s (v%u, %dx%d, outDim=%d, margin=%.4f "
               "[%.0f pts, %s], windows=%s)\n",
               bn0.formatMagicTag(), boundaryEnsemble.count, boundaryNnArg.c_str(),
               bn0.featureVersion, bn0.h1, bn0.h2, bn0.outDim, cfg.fhBoundaryMargin,
               cfg.fhBoundaryMargin * das::FH_POINT_UNIT, marginSrc, bandsBuf);
      } else {
        printf("Soft-Boundary FH NNUE (%s, M=%d): %s (v%u, %dx%d, outDim=%d, margin=%.4f "
               "[norm, %s], windows=%s, scaleTb=%s [E(%d)=%.1f .. E(%d)=%.1f])\n",
               bn0.formatMagicTag(), boundaryEnsemble.count, boundaryNnArg.c_str(),
               bn0.featureVersion, bn0.h1, bn0.h2, bn0.outDim, cfg.fhBoundaryMargin, marginSrc,
               bandsBuf, boundaryScaleTbPath.c_str(), cfg.minLines,
               cfg.boundaryEmptyByLine[static_cast<size_t>(cfg.minLines)], cfg.maxLines,
               cfg.boundaryEmptyByLine[static_cast<size_t>(cfg.maxLines)]);
      }
    } else {
      printf("Soft-Boundary NNUE (SRNNV001): %s (v%u, %dx%d, outDim=%d, margin=%.3f [tet, %s], "
             "statEmpty=%.6f)\n",
             boundaryNnArg.c_str(), bn0.featureVersion, bn0.h1, bn0.h2, bn0.outDim,
             cfg.boundaryMargin, marginSrc, cfg.statEmptyVal);
    }
  }

  das::MappedFhDasTablebase terminalTb;
  if (!terminalTbPath.empty()) {
    if (!terminalTb.open(terminalTbPath, &err)) {
      fprintf(stderr, "Error loading --terminal-tb: %s\n", err.c_str());
      return 1;
    }
    if (terminalTb.numDasBuckets() != cfg.numDasBuckets || terminalTb.rngMode() != cfg.rngMode) {
      fprintf(stderr, "Error: --terminal-tb K/rng does not match CLI\n");
      return 1;
    }
    if (!terminalTb.hasLineCount(cfg.terminalLines)) {
      fprintf(stderr, "Error: --terminal-tb (L=%d..%d) does not cover --terminal-lines=%d\n",
              terminalTb.minLines(), terminalTb.maxLines(), cfg.terminalLines);
      return 1;
    }
    das::FhGraphHeader tmpMoveHdr{};
    das::fillMoveSearchHeaderFields(tmpMoveHdr, cfg.move);
    if (!das::moveSearchHeaderRulesMatch(tmpMoveHdr, terminalTb.header())) {
      fprintf(stderr, "Error: --terminal-tb move-search rules do not match CLI\n");
      return 1;
    }
    printf("Terminal handoff TB: %s (L=%d..%d, terminal=%d)\n", terminalTbPath.c_str(),
           terminalTb.minLines(), terminalTb.maxLines(), terminalTb.terminalLines());
  }

  std::vector<das::BoardKey> keys;
  if (!das::loadInputBoardKeysAnyFormat(inPath, keys, &err)) {
    fprintf(stderr, "Error loading --in: %s\n", err.c_str());
    return 1;
  }
  if (limit > 0 && limit < keys.size()) {
    keys.resize(limit);
    if (std::find(keys.begin(), keys.end(), das::EMPTY_BOARD_KEY) == keys.end()) {
      keys.back() = das::EMPTY_BOARD_KEY;
      std::sort(keys.begin(), keys.end());
      keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    }
  }
  printf("Loaded %zu boards from %s\n", keys.size(), inPath.c_str());
  const das::MappedFhDasTablebase *pTerm = terminalTb.isLoaded() ? &terminalTb : nullptr;
  const das::MappedDasRtTablebase *pRankTb =
      (cfg.enableOutTb2 && statRtTb.isLoaded()) ? &statRtTb : nullptr;
  const char *tb2RankSrc =
      !cfg.enableOutTb2
          ? "off"
          : (pRankTb != nullptr ? "stat-tb" : (!boundaryNnPtrs.empty() ? "nn" : "rew"));
  printf("Solving Finite-Horizon V_RT L%d [L=%d..%d, terminal=%d] (K=%d, rt=%d, qt=%d, %s, "
         "outTb2=%d[%s], threads=%d)...\n",
         cfg.levelBand, cfg.minLines, cfg.maxLines, cfg.terminalLines, cfg.numDasBuckets,
         cfg.move.reactionTime, cfg.move.enableQuicktaps ? 1 : 0, das::rngModeName(cfg.rngMode),
         cfg.enableOutTb2 ? 1 : 0, tb2RankSrc, cfg.numThreads);
  fflush(stdout);

  const das::SolveFhResult20 res =
      das::solveFh20(keys, cfg, outPath, boundaryNnPtrs, pTerm, pRankTb);
  if (!res.ok) {
    fprintf(stderr, "Solver failed: %s\n", res.error.c_str());
    return 1;
  }
  std::vector<das::BoardKey>().swap(keys);

  printf("DONE solve_fh_20row -> %s\n"
         "  Slices: %zu (L=%d..%d) | graph=%.2f GB (%s, %.1fs) | solve=%.1fs | total=%.1fs\n",
         outPath.c_str(), res.slices.size(), cfg.minLines, cfg.maxLines,
         static_cast<double>(res.graphBytes) / (1024.0 * 1024.0 * 1024.0),
         res.reusedGraphCache ? "reused" : (res.usedDiskGraph ? "disk" : "ram"),
         res.graphBuildSeconds, res.solveSeconds, res.totalSeconds);
  fflush(stdout);

  int exitCode = 0;
  if (mcGames > 0) {
    das::IndexedFhDasTablebase written;
    if (!written.open(outPath, &err)) {
      fprintf(stderr, "Error re-opening %s: %s\n", outPath.c_str(), err.c_str());
      return 1;
    }
    const das::DasRtMoveTables tables(cfg.move);
    das::SoftMcFhOptions20 mcOpts{};
    mcOpts.boundaryEnsemble = boundaryNnPtrs;
    mcOpts.boundaryMargin = cfg.boundaryMargin;
    mcOpts.statEmptyVal = cfg.statEmptyVal;
    mcOpts.fhBoundaryMargin = cfg.fhBoundaryMargin;
    mcOpts.boundaryEmptyByLine =
        boundaryEnsemble.isHorizonNormalized() ? &cfg.boundaryEmptyByLine : nullptr;
    mcOpts.fhBoundaryBands = cfg.fhBoundaryBands;
    mcOpts.outBoundaryScale = cfg.outBoundaryScale;
    mcOpts.terminalTb = pTerm;
    mcOpts.maxSteps = 2000;
    mcOpts.enableOutTb2 = cfg.enableOutTb2;
    mcOpts.rankTb = pRankTb;
    const das::SoftMcFhResult20 mc = das::evaluateSoftBoundaryMcFhRt20(
        written, tables, cfg.minLines, mcGames, mcSeed, cfg.numThreads, mcOpts);
    if (!mc.ok) {
      fprintf(stderr, "ERROR: FH RT Soft-MC verification failed to run: %s\n", mc.error.c_str());
      return 1;
    }
    printf("  FH RT Soft-MC (L=%d -> %d, %d games): mean=%.1f +/- %.1f | E[V(0,full,%d)]=%.1f | "
           "z=%.2f | endLines=%.2f | reachTerm=%.1f%% | steps=%.1f | exit=%.1f%%\n",
           mc.startLines, cfg.terminalLines, mc.numGames, mc.meanReturn, mc.stdError, mc.startLines,
           mc.expectedValue, mc.zScore, mc.meanEndLines, mc.reachTerminalPct, mc.meanSteps,
           mc.exitRate);
    fflush(stdout);
    if (mc.zScore > 3.5) {
      fprintf(stderr, "ERROR: FH RT Soft-MC verification exceeded 3.5 sigma (z=%.2f)!\n",
              mc.zScore);
      exitCode = 2;
    }
  }
  if (res.anySliceExceededTheoreticalMax) {
    fprintf(stderr,
            "ERROR: saved %s, halting downstream stages because at least one slice maxV exceeded "
            "theoretical upper bound!\n",
            outPath.c_str());
    if (exitCode == 0) {
      exitCode = 3;
    }
  }
  return exitCode;
}
