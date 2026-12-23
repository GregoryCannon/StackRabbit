// solve_rt_macro_20row.cpp — Stationary 2-bucket 18f RT Policy-Closed MDP Solver CLI (SRTBV004).
// Reads a cached (or builds) SRFHGR01 --out-tb2=1 graph + SRMAC003 macro-graph + 1..32 additive
// SRMRO003 stratified rollout layers, solves exact stationary V_RT(b, c, d) with zero NN reads,
// runs optional Split-Sample Double-Q evaluation and built-in Graph-Exact RT MC verification, and
// writes a drop-in standard SRTBV004 tablebase.

#include "cli_utils_20row.hpp"
#include "rt_macro_solver.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

std::atomic<bool> gStopRequested{false};
void handleSignal(int) noexcept { gStopRequested.store(true, std::memory_order_relaxed); }

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage: %s --states=PATH --macro-graph=PATH --macro-rollouts=P0[,P1,..] --out=OUT_TB [opts]\n"
      "  --eval-rollouts=P0[,..]   Optional independent SRMRO003 layers for Split-Sample Double-Q\n"
      "  --graph-cache=PATH        Persistent SRFHGR01 --out-tb2=1 transition graph cache\n"
      "  --stat-rank-tb=PATH       Optional SRTBV004 used for OUT->TB2 tie-breaking\n"
      "  --init=PATH               Optional warm-start SRTBV004 tablebase\n"
      "  --macro-allout-only=0|1   1 = Opt 1 allOut-only, 0 = Opt 2 TB-competitive (default 0)\n"
      "  --macro-margin=F          Macro margin subtracted from E[V_macro] (default 0.0)\n"
      "  --level=18|19|29          Speed regime (default 19)\n"
      "  --das-buckets=2           DAS buckets (K=2 required)\n"
      "  --rt=0..60                Reaction time in frames (default 18)\n"
      "  --quicktaps=0|1           Enable X.X quicktaps (default 0)\n"
      "  --rng=nes|uniform         RNG mode (default nes)\n"
      "  --discount=line|piece     Discount mode (default line)\n"
      "  --gamma=F                 Discount factor (default 0.975)\n"
      "  --tol=F                   Convergence tolerance (default 1e-5)\n"
      "  --max-outer=N             Max MPI outer iterations (default 40)\n"
      "  --inner-sweeps=N          Max MPI inner eval sweeps (default 200)\n"
      "  --inner-stop-ratio=F      Inner eval early-stop ratio (default 5e-4)\n"
      "  --mc-games=N              Graph-Exact RT MC verification games (default 4000, 0=skip)\n"
      "  --mc-seed=U64             Graph-Exact RT MC seed (default 90000000)\n"
      "  --threads=N               Worker threads (default auto)\n",
      prog);
}

bool loadCoreKeys(const std::string &path, std::vector<das::BoardKey> &keysOut,
                  std::string *errOut) {
  const std::string magic = das::peekFileMagic(path);
  if (magic.size() == 8 && std::memcmp(magic.data(), das::TABLEBASE_V4_MAGIC, 8) == 0) {
    das::MappedDasRtTablebase tb;
    if (!tb.open(path, errOut)) {
      return false;
    }
    keysOut.resize(static_cast<size_t>(tb.size()));
    for (uint64_t i = 0; i < tb.size(); ++i) {
      keysOut[static_cast<size_t>(i)] = tb.keyAt(i);
    }
    return true;
  }
  return das::readStatesFileV2(path, keysOut, errOut);
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;
  std::signal(SIGINT, handleSignal);
  std::signal(SIGTERM, handleSignal);

  std::string statesPath, macroGraphPath, outPath, statRankTbPath, initPath;
  std::vector<std::string> rolloutPaths, evalRolloutPaths;
  int mcGames = 4000;
  uint64_t mcSeed = 90000000ULL;

  das::rt_macro::SolveRtMacroConfig cfg{};
  cfg.move.reactionTime = 18;
  cfg.move.enableQuicktaps = false;
  cfg.stopRequested = &gStopRequested;
  std::unordered_set<std::string> seen;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    std::string_view val;
    bool ok = true;
    if (tryPrefix(arg, "--states=", val)) {
      if (!markUniqueFlag(seen, "--states"))
        return 1;
      ok = parseNonEmptyPath(val, "--states", statesPath);
    } else if (tryPrefix(arg, "--macro-graph=", val)) {
      if (!markUniqueFlag(seen, "--macro-graph"))
        return 1;
      ok = parseNonEmptyPath(val, "--macro-graph", macroGraphPath);
    } else if (tryPrefix(arg, "--macro-rollouts=", val)) {
      if (!markUniqueFlag(seen, "--macro-rollouts"))
        return 1;
      ok = parseCommaPathList(val, "--macro-rollouts", das::macro::MACRO_MAX_ROLLOUT_LAYERS,
                              rolloutPaths);
    } else if (tryPrefix(arg, "--eval-rollouts=", val)) {
      if (!markUniqueFlag(seen, "--eval-rollouts"))
        return 1;
      ok = parseCommaPathList(val, "--eval-rollouts", das::macro::MACRO_MAX_ROLLOUT_LAYERS,
                              evalRolloutPaths);
    } else if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seen, "--out"))
        return 1;
      ok = parseNonEmptyPath(val, "--out", outPath);
    } else if (tryPrefix(arg, "--graph-cache=", val)) {
      if (!markUniqueFlag(seen, "--graph-cache"))
        return 1;
      ok = parseNonEmptyPath(val, "--graph-cache", cfg.graphCachePath);
    } else if (tryPrefix(arg, "--stat-rank-tb=", val)) {
      if (!markUniqueFlag(seen, "--stat-rank-tb"))
        return 1;
      ok = parseNonEmptyPath(val, "--stat-rank-tb", statRankTbPath);
    } else if (tryPrefix(arg, "--init=", val)) {
      if (!markUniqueFlag(seen, "--init"))
        return 1;
      ok = parseNonEmptyPath(val, "--init", initPath);
    } else if (tryPrefix(arg, "--macro-allout-only=", val)) {
      if (!markUniqueFlag(seen, "--macro-allout-only"))
        return 1;
      ok = parseStrictBool01(val, cfg.allOutOnly);
    } else if (tryPrefix(arg, "--macro-margin=", val)) {
      if (!markUniqueFlag(seen, "--macro-margin"))
        return 1;
      ok = parseStrictDouble(val, cfg.macroMargin) && cfg.macroMargin >= 0.0;
    } else if (tryPrefix(arg, "--level=", val)) {
      if (!markUniqueFlag(seen, "--level"))
        return 1;
      ok =
          parseStrictInt(val, cfg.level) && (cfg.level == 18 || cfg.level == 19 || cfg.level == 29);
    } else if (tryPrefix(arg, "--das-buckets=", val)) {
      if (!markUniqueFlag(seen, "--das-buckets"))
        return 1;
      ok = parseStrictInt(val, cfg.numDasBuckets) && cfg.numDasBuckets == 2;
    } else if (tryPrefix(arg, "--rt=", val)) {
      if (!markUniqueFlag(seen, "--rt"))
        return 1;
      ok = parseStrictInt(val, cfg.move.reactionTime)
           && cfg.move.reactionTime >= 0
           && cfg.move.reactionTime <= 60;
    } else if (tryPrefix(arg, "--quicktaps=", val)) {
      if (!markUniqueFlag(seen, "--quicktaps"))
        return 1;
      ok = parseStrictBool01(val, cfg.move.enableQuicktaps);
    } else if (tryPrefix(arg, "--rng=", val)) {
      if (!markUniqueFlag(seen, "--rng"))
        return 1;
      ok = das::parseRngMode(val, cfg.rngMode);
    } else if (tryPrefix(arg, "--discount=", val)) {
      if (!markUniqueFlag(seen, "--discount"))
        return 1;
      ok = das::parseDiscountMode(val, cfg.discountMode);
    } else if (tryPrefix(arg, "--gamma=", val)) {
      if (!markUniqueFlag(seen, "--gamma"))
        return 1;
      ok = parseStrictDouble(val, cfg.gamma) && cfg.gamma > 0.0 && cfg.gamma <= 1.0;
    } else if (tryPrefix(arg, "--tol=", val)) {
      if (!markUniqueFlag(seen, "--tol"))
        return 1;
      ok = parseStrictDouble(val, cfg.tolerance) && cfg.tolerance > 0.0;
    } else if (tryPrefix(arg, "--max-outer=", val)) {
      if (!markUniqueFlag(seen, "--max-outer"))
        return 1;
      ok = parseStrictInt(val, cfg.maxOuterIterations) && cfg.maxOuterIterations >= 1;
    } else if (tryPrefix(arg, "--inner-sweeps=", val)) {
      if (!markUniqueFlag(seen, "--inner-sweeps"))
        return 1;
      ok = parseStrictInt(val, cfg.innerEvalSweeps) && cfg.innerEvalSweeps >= 0;
    } else if (tryPrefix(arg, "--inner-stop-ratio=", val)) {
      if (!markUniqueFlag(seen, "--inner-stop-ratio"))
        return 1;
      ok = parseStrictDouble(val, cfg.innerStopRatio) && cfg.innerStopRatio > 0.0;
    } else if (tryPrefix(arg, "--mc-games=", val)) {
      if (!markUniqueFlag(seen, "--mc-games"))
        return 1;
      ok = parseStrictInt(val, mcGames) && mcGames >= 0;
    } else if (tryPrefix(arg, "--mc-seed=", val)) {
      if (!markUniqueFlag(seen, "--mc-seed"))
        return 1;
      ok = parseStrictInt(val, mcSeed);
    } else if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seen, "--threads"))
        return 1;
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

  if (statesPath.empty() || macroGraphPath.empty() || rolloutPaths.empty() || outPath.empty()) {
    fprintf(stderr, "Error: --states, --macro-graph, --macro-rollouts, and --out are required\n");
    return 1;
  }

  // Output / cache path aliasing checks.
  bool aliasErr =
      das::detail::isSameFilePath(statesPath, outPath)
      || das::detail::isSameFilePath(macroGraphPath, outPath)
      || (!cfg.graphCachePath.empty() && das::detail::isSameFilePath(cfg.graphCachePath, outPath))
      || (!statRankTbPath.empty() && das::detail::isSameFilePath(statRankTbPath, outPath))
      || (!initPath.empty() && das::detail::isSameFilePath(initPath, outPath));
  for (const auto &p : rolloutPaths) {
    aliasErr = aliasErr || das::detail::isSameFilePath(p, outPath);
  }
  for (const auto &p : evalRolloutPaths) {
    aliasErr = aliasErr || das::detail::isSameFilePath(p, outPath);
  }
  if (aliasErr) {
    fprintf(stderr, "Error: --out aliases an input or cache path\n");
    return 1;
  }
  if (!cfg.graphCachePath.empty()) {
    bool cacheAlias =
        das::detail::isSameFilePath(cfg.graphCachePath, statesPath)
        || das::detail::isSameFilePath(cfg.graphCachePath, macroGraphPath)
        || (!statRankTbPath.empty()
            && das::detail::isSameFilePath(cfg.graphCachePath, statRankTbPath))
        || (!initPath.empty() && das::detail::isSameFilePath(cfg.graphCachePath, initPath));
    for (const auto &p : rolloutPaths) {
      cacheAlias = cacheAlias || das::detail::isSameFilePath(cfg.graphCachePath, p);
    }
    for (const auto &p : evalRolloutPaths) {
      cacheAlias = cacheAlias || das::detail::isSameFilePath(cfg.graphCachePath, p);
    }
    if (cacheAlias) {
      fprintf(stderr, "Error: --graph-cache aliases an input path\n");
      return 1;
    }
  }

  // Reject duplicate paths within or overlapping between --macro-rollouts and --eval-rollouts.
  for (size_t i = 0; i < rolloutPaths.size(); ++i) {
    for (size_t j = i + 1; j < rolloutPaths.size(); ++j) {
      if (das::detail::isSameFilePath(rolloutPaths[i], rolloutPaths[j])) {
        fprintf(stderr, "Error: duplicate path in --macro-rollouts\n");
        return 1;
      }
    }
  }
  for (size_t i = 0; i < evalRolloutPaths.size(); ++i) {
    for (size_t j = i + 1; j < evalRolloutPaths.size(); ++j) {
      if (das::detail::isSameFilePath(evalRolloutPaths[i], evalRolloutPaths[j])) {
        fprintf(stderr, "Error: duplicate path in --eval-rollouts\n");
        return 1;
      }
    }
    for (const auto &tp : rolloutPaths) {
      if (das::detail::isSameFilePath(evalRolloutPaths[i], tp)) {
        fprintf(stderr,
                "Error: --eval-rollouts overlaps with --macro-rollouts (invalid Double-Q)\n");
        return 1;
      }
    }
  }

  cfg.move.gravity = das::getGravity20(cfg.level);
  if (cfg.numThreads == 0) {
    cfg.numThreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }

  std::string err;
  std::vector<das::BoardKey> sortedKeys;
  if (!loadCoreKeys(statesPath, sortedKeys, &err)) {
    fprintf(stderr, "Error loading --states: %s\n", err.c_str());
    return 1;
  }
  das::rt_macro::RtMacroGraph macroGraph;
  if (!das::rt_macro::loadRtMacroGraph(macroGraphPath, macroGraph, &err)) {
    fprintf(stderr, "Error loading --macro-graph: %s\n", err.c_str());
    return 1;
  }
  // Retain 1 B/node nodeCurPiece and immediately release 28 B/node macroNodes to save RAM.
  macroGraph.releaseMacroNodes();

  std::vector<das::rt_macro::RtMacroRolloutLayer> layerStorage(rolloutPaths.size());
  std::vector<const das::rt_macro::RtMacroRolloutLayer *> layerPtrs;
  std::unordered_set<uint64_t> trainSeeds;
  for (size_t i = 0; i < rolloutPaths.size(); ++i) {
    if (!das::rt_macro::loadRtMacroRolloutLayer(rolloutPaths[i], layerStorage[i], &err)) {
      fprintf(stderr, "Error loading --macro-rollouts[%zu]: %s\n", i, err.c_str());
      return 1;
    }
    if (!trainSeeds.insert(layerStorage[i].header.passSeed).second) {
      fprintf(stderr, "Error: duplicate passSeed across --macro-rollouts\n");
      return 1;
    }
    layerPtrs.push_back(&layerStorage[i]);
  }

  // Peek and validate eval rollout headers upfront (lightweight, zero RAM bloat) to enforce
  // graph match, policy parity, and distinct seeds before solving.
  std::unordered_set<uint64_t> evalSeeds;
  for (size_t i = 0; i < evalRolloutPaths.size(); ++i) {
    das::rt_macro::RtMacroRolloutHeader eh{};
    if (!das::rt_macro::validateRtRolloutFileHeader(evalRolloutPaths[i], eh, &err,
                                                    /*allowIncomplete=*/false)
        || !das::rt_macro::validateRtRolloutHeaderMatchesGraph(eh, macroGraph.header, &err)
        || !das::rt_macro::validateRtRolloutPolicyParity(layerStorage[0].header, eh, &err)) {
      fprintf(stderr, "Error validating --eval-rollouts[%zu]: %s\n", i, err.c_str());
      return 1;
    }
    if (trainSeeds.count(eh.passSeed) > 0U || !evalSeeds.insert(eh.passSeed).second) {
      fprintf(stderr,
              "Error: --eval-rollouts passSeed overlaps with train or duplicate eval pass\n");
      return 1;
    }
  }

  das::MappedDasRtTablebase rankTb, initTb;
  if (!statRankTbPath.empty() && !rankTb.open(statRankTbPath, &err)) {
    fprintf(stderr, "Error loading --stat-rank-tb: %s\n", err.c_str());
    return 1;
  }
  if (!initPath.empty() && !initTb.open(initPath, &err)) {
    fprintf(stderr, "Error loading --init: %s\n", err.c_str());
    return 1;
  }

  printf("=== solve_rt_macro_20row (18f RT Policy-Closed MDP -> SRTBV004) ===\n");
  printf("Core: %zu boards | L%d K=%d rt=%d gamma=%.4f (%s) | mode=%s margin=%.4f | layers=%zu "
         "(eval=%zu) | threads=%d\n",
         sortedKeys.size(), cfg.level, cfg.numDasBuckets, cfg.move.reactionTime, cfg.gamma,
         das::discountModeName(cfg.discountMode), cfg.allOutOnly ? "Opt1(allOut)" : "Opt2(dual)",
         cfg.macroMargin, layerPtrs.size(), evalRolloutPaths.size(), cfg.numThreads);
  fflush(stdout);

  const auto res =
      das::rt_macro::solveRtClosedMdpMPI(sortedKeys, cfg, macroGraph, layerPtrs, /*evalLayers=*/{},
                                         rankTb.isLoaded() ? &rankTb : nullptr,
                                         initTb.isLoaded() ? &initTb : nullptr, evalRolloutPaths);
  if (res.interrupted) {
    fprintf(stderr, "Solver interrupted by signal; exiting without writing partial --out.\n");
    return 130;
  }
  if (!res.ok) {
    fprintf(stderr, "Solver failed: %s\n", res.error.c_str());
    return 1;
  }

  // Mandatory unmasked maxVBoard inspection (tablebase_hard_rules.md).
  const auto maxVSummary = das::summarizeMaxValueBoard20(sortedKeys, res.values, cfg.numDasBuckets,
                                                         cfg.gamma, cfg.discountMode);
  const bool maxVHealthy =
      (maxVSummary.found && !maxVSummary.hasHoles && !maxVSummary.exceedsTheoreticalMax);
  printf("Solved: converged=%d outers=%d inner=%d resid=%.3e E[V(0,full)]=%.5f | elapsed=%.1fs\n",
         res.converged ? 1 : 0, res.outerIterations, res.totalInnerSweeps, res.bellmanResidual,
         res.emptyBoardValue, res.elapsedSeconds);
  das::printMaxValueBoardSummary20(maxVSummary, cfg.numDasBuckets);
  printf("  Active policy macros: slots=%llu uniqueNodes=%llu\n",
         static_cast<unsigned long long>(res.activeMacroSlotsInPolicy),
         static_cast<unsigned long long>(res.activeMacroNodesInPolicy));
  if (res.hasDoubleQEval) {
    printf("  Double-Q: E_train=%.5f vs E_eval(m=0)=%.5f | gap=%+.5f (sweeps=%d resid=%.2e)\n",
           res.emptyBoardValue, res.doubleQEmptyBoardValue,
           res.emptyBoardValue - res.doubleQEmptyBoardValue, res.doubleQSweeps,
           res.doubleQResidual);
  }

  // Persist SRTBV004 atomically before checking health gates so completed compute is never lost.
  das::TablebaseHeaderV4 hdr{};
  hdr.rngMode = static_cast<uint32_t>(cfg.rngMode);
  hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
  hdr.level = static_cast<uint32_t>(cfg.level);
  hdr.lineCount = 0U;
  hdr.flags =
      (cfg.discountMode == das::DiscountMode::PerLine) ? das::TB_FLAG_DISCOUNT_PER_LINE : 0U;
  hdr.numDasBuckets = static_cast<uint32_t>(cfg.numDasBuckets);
  das::fillHeaderV4MoveFields(hdr, cfg.move);
  hdr.gamma = cfg.gamma;
  hdr.emptyBoardValue = res.emptyBoardValue;
  hdr.bellmanResidual = res.bellmanResidual;

  if (!das::writeTablebaseV4(outPath, sortedKeys, res.values, hdr, &err)) {
    fprintf(stderr, "Error writing SRTBV004: %s\n", err.c_str());
    return 1;
  }
  printf("Saved SRTBV004 -> %s\n", outPath.c_str());
  fflush(stdout);

  bool gateFailed = false;
  if (!res.converged) {
    fprintf(stderr, "HEALTH GATE FAIL: solver did not converge (resid=%.3e > tol=%.3e)\n",
            res.bellmanResidual, cfg.tolerance);
    gateFailed = true;
  }
  if (!maxVHealthy) {
    fprintf(stderr, "HEALTH GATE FAIL: maxVBoard unhealthy (maxV=%.5f vs theoMax=%.5f, holes=%d)\n",
            maxVSummary.maxValue, maxVSummary.theoreticalMax, maxVSummary.numHoles);
    gateFailed = true;
  }

  if (mcGames > 0) {
    const auto mc = das::rt_macro::evaluateRtMacroGraphMC(
        sortedKeys, res.values, cfg, macroGraph, layerPtrs, rankTb.isLoaded() ? &rankTb : nullptr,
        mcGames, mcSeed, cfg.numThreads);
    const bool mcOk = (mc.numGames == mcGames && mc.zScore <= 3.5);
    if (cfg.macroMargin > 0.0) {
      printf("  Graph-Exact RT MC (%dg): mean=%.5f +- %.5f (unmarg=%.5f) vs E[V(0)]=%.5f | "
             "z=%.2f %s | steps=%.1f tb2=%.2f mac=%.2f macDeath=%.2f%%\n",
             mc.numGames, mc.meanReturn, mc.stdError, mc.meanUnmargined, res.emptyBoardValue,
             mc.zScore, mcOk ? "[PASS]" : "[FAIL]", mc.meanSteps, mc.meanTb2Jumps,
             mc.meanMacroJumps, mc.macroDeathRate);
    } else {
      printf("  Graph-Exact RT MC (%dg): mean=%.5f +- %.5f vs E[V(0)]=%.5f | z=%.2f %s | "
             "steps=%.1f tb2=%.2f mac=%.2f macDeath=%.2f%%\n",
             mc.numGames, mc.meanReturn, mc.stdError, res.emptyBoardValue, mc.zScore,
             mcOk ? "[PASS]" : "[FAIL]", mc.meanSteps, mc.meanTb2Jumps, mc.meanMacroJumps,
             mc.macroDeathRate);
    }
    fflush(stdout);
    if (!mcOk) {
      fprintf(stderr, "HEALTH GATE FAIL: Graph-Exact RT MC failed (games=%d, z=%.2f)\n",
              mc.numGames, mc.zScore);
      gateFailed = true;
    }
  }
  return gateFailed ? 2 : 0;
}
