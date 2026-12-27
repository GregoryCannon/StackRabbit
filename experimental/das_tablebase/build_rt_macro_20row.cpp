// build_rt_macro_20row.cpp — CLI for 2-bucket 18-frame RT Policy-Closed MDP macro-graph
// discovery (SRMAC003), stratified rollout layer generation (SRMRO003), 500-board dig walker
// shootout, and live executable Closed-MDP gameplay verification.
//
// Modes:
//   --mode=shootout : Compare ply1-rt vs. ply2-adj legal 18f RT rollout walkers on a Dig Suite
//                     (.dig.bin) measuring recovery %, top-out %, mean re-entry pieces, and ro/s.
//   --mode=discover : Discover dual Opt 1 (allOut) + Opt 2 SRMAC003 macro-graph (supports
//                     --board-stride=100 for unbiased strided 1% Rule 5 timing slices).
//   --mode=rollout  : Generate or resume one additive SRMRO003 pass (7 stratified n2 branches per
//                     RtMacroNode) with crash-safe incremental pwrite checkpointing and SIGINT
//                     safety.
//   --mode=verify   : Pure NN-value-free live executable Closed-MDP gameplay from empty board
//                     (using solved SRTBV004 inside core + optional SRMAC003/SRMRO003 action
//                     selection + live 18f RT walker outside core) comparing empirical discounted
//                     return against E[V_closed(0, full)].

#include "cli_utils_20row.hpp"
#include "dig_benchmark_dataset_20row.hpp"
#include "rt_macro_rollout.hpp"
#include "rt_macro_solver.hpp"
#include "solver_fh_20row.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace {

std::atomic<bool> gStopRequested{false};

void handleSignal(int) noexcept { gStopRequested.store(true, std::memory_order_relaxed); }

struct ScopedFd {
  int fd = -1;
  ScopedFd() = default;
  explicit ScopedFd(int f) noexcept : fd(f) {}
  ~ScopedFd() { reset(); }
  ScopedFd(const ScopedFd &) = delete;
  ScopedFd &operator=(const ScopedFd &) = delete;
  void reset(int next = -1) noexcept {
    if (fd >= 0) {
      ::close(fd);
    }
    fd = next;
  }
};

bool pwriteAll(int fd, const void *buf, size_t nbytes, off_t offset, std::string *errOut) {
  const auto *ptr = static_cast<const uint8_t *>(buf);
  size_t written = 0;
  while (written < nbytes) {
    const ssize_t rc =
        ::pwrite(fd, ptr + written, nbytes - written, offset + static_cast<off_t>(written));
    if (rc < 0) {
      if (errno == EINTR) {
        continue;
      }
      if (errOut != nullptr) {
        *errOut = std::string("pwrite failed: ") + std::strerror(errno);
      }
      return false;
    }
    if (rc == 0) {
      if (errOut != nullptr) {
        *errOut = "pwrite returned 0 bytes";
      }
      return false;
    }
    written += static_cast<size_t>(rc);
  }
  return true;
}

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage: %s --mode=shootout|discover|rollout|verify [options]\n"
      "Common options:\n"
      "  --states=PATH             Sorted core state set (SRSTV002 or SRTBV004)\n"
      "  --guide-nn=PATH           Frozen 14-out stationary SRNNV001 guide NNUE\n"
      "  --level=18|19|29          Speed regime (default 19)\n"
      "  --das-buckets=2           DAS buckets (K=2 required)\n"
      "  --rt=0..60                Reaction time in frames (default 18)\n"
      "  --quicktaps=0|1           Enable X.X quicktaps (default 0)\n"
      "  --rng=nes|uniform         RNG mode (default nes)\n"
      "  --discount=line|piece     Discount mode (default line)\n"
      "  --gamma=F                 Discount factor (default 0.975)\n"
      "  --threads=N               Worker threads (default auto)\n"
      "Shootout options (--mode=shootout):\n"
      "  --dig-suite=PATH          Held-out .dig.bin suite (e.g., dig_suite_l19_500.dig.bin)\n"
      "  --h-max=N                 Max rollout pieces (default 80)\n"
      "  --trials-per-board=N      Stratified trials per board (default 7)\n"
      "  --seed=U64                Base RNG seed (default 100000000)\n"
      "Discover options (--mode=discover):\n"
      "  --out=PATH                Output SRMAC003 macro-graph path\n"
      "  --include-opt2=0|1        Include Opt 2 TB-competitive actions (default 1)\n"
      "  --opt2-min-gain=F         Min guide gain over grounded action for Opt 2 (default 0.0)\n"
      "  --board-stride=N          Scan boards b %% N == 0 over full coreIndex (default 1)\n"
      "Rollout options (--mode=rollout):\n"
      "  --macro-graph=PATH        Input SRMAC003 macro-graph\n"
      "  --out=PATH                Output SRMRO003 rollout layer (resumes if partial exists)\n"
      "  --walker=ply1-rt|ply2-adj Legal 18f RT rollout walker (default ply1-rt)\n"
      "  --h-max=N                 Max rollout pieces (default 80, max 100)\n"
      "  --seed=U64                Independent per-pass seed (e.g., 100000000, 101000000)\n"
      "  --limit-nodes=N           Roll out only first N macro-nodes (timing probe; default "
      "0=all)\n"
      "  --checkpoint-nodes=N      Incremental pwrite checkpoint interval (default 250000)\n"
      "Verify options (--mode=verify):\n"
      "  --tb=PATH                 Solved stationary SRTBV004 tablebase\n"
      "  --stat-rank-tb=PATH       Optional SRTBV004 used for OUT->TB2 tie-breaking\n"
      "  --macro-graph=PATH        Optional SRMAC003 macro-graph (requires --macro-rollouts)\n"
      "  --macro-rollouts=P0[,..]  Optional SRMRO003 rollout layers (requires --macro-graph)\n"
      "  --macro-allout-only=0|1   1 = Opt 1 allOut-only, 0 = Opt 2 dual (default 0)\n"
      "  --macro-margin=F          Macro margin subtracted from E[V_macro] (default 0.0)\n"
      "  --walker=ply1-rt|ply2-adj Legal 18f RT walker outside core (default ply1-rt)\n"
      "  --h-max=N                 Max out-of-core excursion pieces (default 80)\n"
      "  --games=N                 Live games from empty board (default 500)\n"
      "  --max-lines=N             Lines per game (default 100, with renewal tail correction)\n"
      "  --seed=U64                Base RNG seed (default 90000000)\n",
      prog);
}

struct CliArgs {
  std::string mode;
  std::string statesPath;
  std::string guideNnPath;
  std::string digSuitePath;
  std::string macroGraphPath;
  std::vector<std::string> macroRolloutPaths;
  std::string tbPath;
  std::string statRankTbPath;
  std::string outPath;

  int level = 19;
  int numDasBuckets = 2;
  das::RngMode rngMode = das::RngMode::Nes;
  das::DiscountMode discountMode = das::DiscountMode::PerLine;
  double gamma = 0.975;
  das::MoveSearchConfig move{};

  bool includeOpt2 = true;
  double opt2MinGain = 0.0;
  uint64_t boardStride = 1ULL;

  bool macroAllOutOnly = false;
  double macroMargin = 0.0;

  das::rt_macro::RtWalkerMode walkerMode = das::rt_macro::RtWalkerMode::Ply1Rt;
  int hMax = 80;
  int trialsPerBoard = 7;
  uint64_t seed = 100000000ULL;
  uint64_t limitNodes = 0ULL;
  uint64_t checkpointNodes = 250000ULL;

  int games = 500;
  int maxLines = 100;
  int numThreads = 0;
};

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

bool validateModeFlags(const std::string &mode, const std::unordered_set<std::string> &seen) {
  auto rejectIfSet = [&](const char *flag) -> bool {
    if (seen.count(flag) > 0U) {
      fprintf(stderr, "Error: flag %s is not valid for --mode=%s\n", flag, mode.c_str());
      return false;
    }
    return true;
  };
  if (mode != "shootout") {
    if (!rejectIfSet("--dig-suite") || !rejectIfSet("--trials-per-board")) {
      return false;
    }
  }
  if (mode != "discover") {
    if (!rejectIfSet("--include-opt2")
        || !rejectIfSet("--opt2-min-gain")
        || !rejectIfSet("--board-stride")) {
      return false;
    }
  }
  if (mode != "rollout") {
    if (!rejectIfSet("--limit-nodes") || !rejectIfSet("--checkpoint-nodes")) {
      return false;
    }
  }
  if (mode != "discover" && mode != "rollout") {
    if (!rejectIfSet("--out")) {
      return false;
    }
  }
  if (mode != "rollout" && mode != "verify") {
    if (!rejectIfSet("--macro-graph")) {
      return false;
    }
  }
  if (mode != "verify") {
    if (!rejectIfSet("--tb")
        || !rejectIfSet("--stat-rank-tb")
        || !rejectIfSet("--macro-rollouts")
        || !rejectIfSet("--macro-allout-only")
        || !rejectIfSet("--macro-margin")
        || !rejectIfSet("--games")
        || !rejectIfSet("--max-lines")) {
      return false;
    }
  }
  if (mode == "discover") {
    if (!rejectIfSet("--walker") || !rejectIfSet("--h-max") || !rejectIfSet("--seed")) {
      return false;
    }
  }
  if (mode == "verify") {
    if (!rejectIfSet("--states")) {
      return false;
    }
  }
  return true;
}

int runShootout(const CliArgs &a, const std::vector<das::BoardKey> &coreKeys,
                const das::TinyDasNet &guideNn) {
  std::string err;
  if (!das::rt_macro::validateRtGuideNn(guideNn, a.level, a.numDasBuckets, a.rngMode, &err)) {
    fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }
  das::DigDatasetHeaderV2 digHdr{};
  std::vector<das::DigState20> digStates;
  if (!das::loadDigDataset(a.digSuitePath, digHdr, digStates, &err)) {
    fprintf(stderr, "Error loading --dig-suite: %s\n", err.c_str());
    return 1;
  }
  if (digStates.empty()) {
    fprintf(stderr, "Error: --dig-suite contains 0 boards\n");
    return 1;
  }
  das::FlatBoardIndex coreIndex;
  if (!coreIndex.build(coreKeys, &err, /*buildBloom=*/true)) {
    fprintf(stderr, "Error building coreIndex: %s\n", err.c_str());
    return 1;
  }

  const das::DasRtMoveTables tables(a.move);
  const auto transProb = das::detail::buildTransitionProbMatrix(a.rngMode);
  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(a.gamma, a.discountMode);
  const int threads = (a.numThreads > 0)
                          ? a.numThreads
                          : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  das::detail::PersistentWorkerPool pool(threads);
  const size_t nBoards = digStates.size();

  printf("=== 18f RT Dig-Suite Rollout Walker Shootout ===\n");
  printf("Core: %zu boards | Suite: %zu boards (%s) | hMax=%d | trials/board=%d | threads=%d\n",
         coreKeys.size(), nBoards, a.digSuitePath.c_str(), a.hMax, a.trialsPerBoard, threads);
  printf("%-10s | %8s | %7s | %7s | %8s | %8s | %9s | %8s\n", "Walker", "Reenter%", "Died%",
         "Timeout%", "MeanPcs", "MeanDisc", "Ro/sec", "Wall(s)");
  printf(
      "-----------+----------+---------+---------+----------+----------+-----------+---------\n");
  fflush(stdout);

  const das::rt_macro::RtWalkerMode modes[2] = {das::rt_macro::RtWalkerMode::Ply1Rt,
                                                das::rt_macro::RtWalkerMode::Ply2PostAdj};
  for (das::rt_macro::RtWalkerMode wm : modes) {
    std::atomic<size_t> nextIdx{0};
    std::atomic<uint64_t> nReenter{0}, nDied{0}, nTo{0}, sumPcs{0};
    std::vector<double> threadDiscSum(static_cast<size_t>(threads), 0.0);
    const auto t0 = std::chrono::steady_clock::now();

    pool.run([&](int tid) {
      auto sc = std::make_unique<das::rt_macro::RtRolloutScratch>();
      uint64_t lRe = 0, lDie = 0, lTo = 0, lPcs = 0;
      double lDisc = 0.0;
      while (true) {
        const size_t bi = nextIdx.fetch_add(1, std::memory_order_relaxed);
        if (bi >= nBoards) {
          break;
        }
        const auto &rec = digStates[bi];
        for (int tr = 0; tr < a.trialsPerBoard; ++tr) {
          das::Rng rng(das::detail::splitmix64Mix(
              a.seed ^ (bi * 1000003ULL) ^ (static_cast<uint64_t>(tr) * 9176ULL)));
          const int startCur = (tr < das::NUM_PIECES) ? tr : rng.sampleOpeningPiece(a.rngMode);
          const int startNext = rng.sampleNextPiece(a.rngMode, startCur);
          const int startBucket = a.numDasBuckets - 1;
          const auto out = das::rt_macro::continueRtMacroRolloutFromStep(
              rec.rows, startCur, startNext, startBucket, 0.0, 1.0, 0U, 0U, /*startStep=*/0, a.hMax,
              a.numDasBuckets, coreIndex, tables, guideNn, a.rngMode, transProb, disc, wm, rng,
              *sc);
          if (out.reentered) {
            ++lRe;
          } else if (out.died) {
            ++lDie;
          } else {
            ++lTo;
          }
          lPcs += out.endpoint.dPieces();
          lDisc += static_cast<double>(out.endpoint.statDiscReward);
        }
      }
      nReenter.fetch_add(lRe, std::memory_order_relaxed);
      nDied.fetch_add(lDie, std::memory_order_relaxed);
      nTo.fetch_add(lTo, std::memory_order_relaxed);
      sumPcs.fetch_add(lPcs, std::memory_order_relaxed);
      threadDiscSum[static_cast<size_t>(tid)] = lDisc;
    });

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t tot = static_cast<uint64_t>(nBoards) * static_cast<uint64_t>(a.trialsPerBoard);
    double sumDisc = 0.0;
    for (double d : threadDiscSum) {
      sumDisc += d;
    }
    printf("%-10s | %7.2f%% | %6.2f%% | %6.2f%% | %8.2f | %8.4f | %9.1f | %7.2fs\n",
           das::rt_macro::rtWalkerModeName(wm),
           100.0 * static_cast<double>(nReenter.load()) / static_cast<double>(tot),
           100.0 * static_cast<double>(nDied.load()) / static_cast<double>(tot),
           100.0 * static_cast<double>(nTo.load()) / static_cast<double>(tot),
           static_cast<double>(sumPcs.load()) / static_cast<double>(tot),
           sumDisc / static_cast<double>(tot), static_cast<double>(tot) / std::max(1e-6, sec), sec);
    fflush(stdout);
  }
  return 0;
}

int runDiscover(const CliArgs &a, const std::vector<das::BoardKey> &coreKeys,
                const das::TinyDasNet &guideNn, uint64_t guideHash) {
  std::string err;
  if (!das::rt_macro::validateRtGuideNn(guideNn, a.level, a.numDasBuckets, a.rngMode, &err)) {
    fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }
  if (!a.outPath.empty()
      && (das::detail::isSameFilePath(a.statesPath, a.outPath)
          || das::detail::isSameFilePath(a.guideNnPath, a.outPath))) {
    fprintf(stderr, "Error: --out aliases an input path\n");
    return 1;
  }

  const int threads = (a.numThreads > 0)
                          ? a.numThreads
                          : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  printf("=== SRMAC003 18f RT Macro-Graph Discovery ===\n");
  printf("Core: %zu boards | L%d K=%d rt=%d | includeOpt2=%d opt2MinGain=%.4f | stride=%llu | "
         "threads=%d\n",
         coreKeys.size(), a.level, a.numDasBuckets, a.move.reactionTime, a.includeOpt2 ? 1 : 0,
         a.opt2MinGain, static_cast<unsigned long long>(a.boardStride), threads);
  fflush(stdout);

  const auto t0 = std::chrono::steady_clock::now();
  das::rt_macro::RtMacroGraph graph;
  bool stopped = false;
  if (!das::rt_macro::discoverRtMacroGraph(coreKeys, guideNn, guideHash, a.level, a.numDasBuckets,
                                           a.move, a.rngMode, a.gamma, a.discountMode,
                                           a.includeOpt2, a.opt2MinGain, threads, /*verbose=*/true,
                                           &gStopRequested, stopped, graph, &err, a.boardStride)) {
    fprintf(stderr, "Error in discoverRtMacroGraph: %s\n", err.c_str());
    return 1;
  }
  if (stopped) {
    fprintf(stderr, "Interrupted during discovery.\n");
    return 130;
  }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  // Count Opt-1-only unique macro-nodes for transparent Opt 1 vs Opt 1+2 sizing.
  std::vector<uint8_t> seenAllOut(graph.numMacroNodes(), 0U);
  uint64_t allOutSlots = 0, allOutNodes = 0;
  for (const auto &act : graph.actions) {
    if (!act.isAllOut()) {
      continue;
    }
    allOutSlots += act.slotCount;
    for (uint8_t si = 0; si < act.slotCount; ++si) {
      const uint32_t mid = graph.slots[act.slotBegin + si].macroId;
      if (seenAllOut[mid] == 0U) {
        seenAllOut[mid] = 1U;
        ++allOutNodes;
      }
    }
  }

  const size_t scanned = (a.boardStride == 1ULL)
                             ? coreKeys.size()
                             : ((coreKeys.size() + static_cast<size_t>(a.boardStride) - 1U)
                                / static_cast<size_t>(a.boardStride));
  const double dedup =
      (graph.numMacroNodes() > 0)
          ? static_cast<double>(graph.numSlots()) / static_cast<double>(graph.numMacroNodes())
          : 0.0;
  printf("Discovered over %zu scanned boards in %.1fs (%.1f boards/s):\n", scanned, sec,
         static_cast<double>(scanned) / std::max(1e-6, sec));
  printf("  Total actions: %llu (allOut=%llu [%.2f%% of scanned (b,c,d)], opt2=%llu)\n",
         static_cast<unsigned long long>(graph.header.numActions),
         static_cast<unsigned long long>(graph.header.numAllOutActions),
         100.0
             * static_cast<double>(graph.header.numAllOutActions)
             / std::max(1.0, static_cast<double>(
                                 scanned * das::NUM_PIECES * static_cast<size_t>(a.numDasBuckets))),
         static_cast<unsigned long long>(graph.header.numActions - graph.header.numAllOutActions));
  printf(
      "  Total slots: %llu (allOut=%llu) | Unique RtMacroNodes: %llu (allOut=%llu) | dedup=%.2fx\n",
      static_cast<unsigned long long>(graph.header.numSlots),
      static_cast<unsigned long long>(allOutSlots),
      static_cast<unsigned long long>(graph.header.numMacroNodes),
      static_cast<unsigned long long>(allOutNodes), dedup);
  if (a.boardStride > 1ULL) {
    printf("  NOTE: --board-stride=%llu timing/sizing slice (flagged STRIDED_PROBE; dedup improves "
           "on full core)\n",
           static_cast<unsigned long long>(a.boardStride));
  }
  fflush(stdout);

  if (!a.outPath.empty()) {
    if (!das::rt_macro::saveRtMacroGraph(a.outPath, graph, &err)) {
      fprintf(stderr, "Error saving SRMAC003: %s\n", err.c_str());
      return 1;
    }
    printf("Saved SRMAC003 -> %s (graphHash64=0x%016llx)\n", a.outPath.c_str(),
           static_cast<unsigned long long>(graph.header.graphHash64));
  }
  return 0;
}

bool validateExplicitRegimeAgainstHeader(const CliArgs &a,
                                         const std::unordered_set<std::string> &seen, int hdrLevel,
                                         int hdrK, das::RngMode hdrRng, das::DiscountMode hdrDisc,
                                         double hdrGamma, const das::MoveSearchConfig &hdrMove,
                                         const char *src) {
  if (seen.count("--level") > 0U && a.level != hdrLevel) {
    fprintf(stderr, "Error: --level=%d conflicts with %s level=%d\n", a.level, src, hdrLevel);
    return false;
  }
  if (seen.count("--das-buckets") > 0U && a.numDasBuckets != hdrK) {
    fprintf(stderr, "Error: --das-buckets=%d conflicts with %s K=%d\n", a.numDasBuckets, src, hdrK);
    return false;
  }
  if (seen.count("--rng") > 0U && a.rngMode != hdrRng) {
    fprintf(stderr, "Error: --rng conflicts with %s rngMode\n", src);
    return false;
  }
  if (seen.count("--discount") > 0U && a.discountMode != hdrDisc) {
    fprintf(stderr, "Error: --discount conflicts with %s discountMode\n", src);
    return false;
  }
  if (seen.count("--gamma") > 0U && std::abs(a.gamma - hdrGamma) > 1e-12) {
    fprintf(stderr, "Error: --gamma=%.6f conflicts with %s gamma=%.6f\n", a.gamma, src, hdrGamma);
    return false;
  }
  if (seen.count("--rt") > 0U && a.move.reactionTime != hdrMove.reactionTime) {
    fprintf(stderr, "Error: --rt=%d conflicts with %s rt=%d\n", a.move.reactionTime, src,
            hdrMove.reactionTime);
    return false;
  }
  if (seen.count("--quicktaps") > 0U && a.move.enableQuicktaps != hdrMove.enableQuicktaps) {
    fprintf(stderr, "Error: --quicktaps conflicts with %s quicktaps\n", src);
    return false;
  }
  return true;
}

int runRollout(const CliArgs &a, const std::unordered_set<std::string> &seen,
               std::vector<das::BoardKey> &coreKeys, const das::TinyDasNet &guideNn,
               uint64_t guideHash) {
  if (das::detail::isSameFilePath(a.macroGraphPath, a.outPath)
      || das::detail::isSameFilePath(a.statesPath, a.outPath)
      || das::detail::isSameFilePath(a.guideNnPath, a.outPath)) {
    fprintf(stderr, "Error: --out aliases an input path\n");
    return 1;
  }

  std::string err;
  das::rt_macro::RtMacroGraph graph;
  if (!das::rt_macro::loadRtMacroGraph(a.macroGraphPath, graph, &err)) {
    fprintf(stderr, "Error loading --macro-graph: %s\n", err.c_str());
    return 1;
  }
  const das::MoveSearchConfig moveCfg = das::rt_macro::moveConfigFromRtMacroHeader(graph.header);
  if (!validateExplicitRegimeAgainstHeader(
          a, seen, static_cast<int>(graph.header.level),
          static_cast<int>(graph.header.numDasBuckets),
          static_cast<das::RngMode>(graph.header.rngMode),
          static_cast<das::DiscountMode>(graph.header.discountMode), graph.header.gamma, moveCfg,
          "--macro-graph")) {
    return 1;
  }
  if (graph.header.numCoreBoards != static_cast<uint64_t>(coreKeys.size())
      || graph.header.coreStateHash64 != das::macro::computeCoreKeysHash64(coreKeys)) {
    fprintf(stderr, "Error: --states coreStateHash64 does not match --macro-graph\n");
    return 1;
  }
  if (!das::rt_macro::validateRtGuideNn(guideNn, static_cast<int>(graph.header.level),
                                        static_cast<int>(graph.header.numDasBuckets),
                                        static_cast<das::RngMode>(graph.header.rngMode), &err)) {
    fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }

  das::FlatBoardIndex coreIndex;
  if (!coreIndex.build(coreKeys, &err, /*buildBloom=*/true)) {
    fprintf(stderr, "Error building coreIndex: %s\n", err.c_str());
    return 1;
  }
  // Free graph CSR topology and raw coreKeys before allocating rollout buffers/caches.
  graph.releaseTopology();
  std::vector<das::BoardKey>().swap(coreKeys);

  const das::DasRtMoveTables tables(moveCfg);
  const auto rngMode = static_cast<das::RngMode>(graph.header.rngMode);
  const auto discMode = static_cast<das::DiscountMode>(graph.header.discountMode);
  const int K = static_cast<int>(graph.header.numDasBuckets);
  const auto transProb = das::detail::buildTransitionProbMatrix(rngMode);
  const das::StepDiscountTable20 disc =
      das::StepDiscountTable20::make(graph.header.gamma, discMode);
  const int threads = (a.numThreads > 0)
                          ? a.numThreads
                          : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

  const uint64_t numNodes = graph.header.numMacroNodes;
  const uint64_t targetNodes =
      (a.limitNodes > 0ULL && a.limitNodes < numNodes) ? a.limitNodes : numNodes;

  das::rt_macro::RtMacroRolloutHeader layerHdr{};
  bool resumed = false;
  std::error_code ec;
  if (std::filesystem::exists(a.outPath, ec)) {
    if (!das::rt_macro::validateRtRolloutFileStreaming(a.outPath, layerHdr, &err,
                                                       /*allowIncomplete=*/true)) {
      fprintf(stderr, "Error validating existing --out for resume: %s\n", err.c_str());
      return 1;
    }
    if (layerHdr.graphHash64 != graph.header.graphHash64
        || layerHdr.guideNnHash64 != guideHash
        || layerHdr.numCoreBoards != graph.header.numCoreBoards
        || layerHdr.numMacroNodes != numNodes
        || layerHdr.level != graph.header.level
        || layerHdr.numDasBuckets != graph.header.numDasBuckets
        || layerHdr.rngMode != graph.header.rngMode
        || layerHdr.discountMode != graph.header.discountMode
        || std::abs(layerHdr.gamma - graph.header.gamma) > 1e-12
        || !das::rt_macro::rtMacroMoveRulesMatch(graph.header, layerHdr)
        || layerHdr.passSeed != a.seed
        || layerHdr.hMax != static_cast<uint32_t>(a.hMax)
        || layerHdr.walkerMode != static_cast<uint32_t>(a.walkerMode)) {
      fprintf(stderr,
              "Error: existing --out SRMRO003 metadata/guideNnHash/seed/walker mismatches CLI\n");
      return 1;
    }
    resumed = true;
  } else {
    std::memcpy(layerHdr.magic, das::rt_macro::RT_MACRO_ROLLOUT_MAGIC,
                sizeof(das::rt_macro::RT_MACRO_ROLLOUT_MAGIC));
    layerHdr.level = graph.header.level;
    layerHdr.numDasBuckets = graph.header.numDasBuckets;
    layerHdr.rngMode = graph.header.rngMode;
    layerHdr.discountMode = graph.header.discountMode;
    das::rt_macro::fillRtMoveHeaderFields(layerHdr, moveCfg);
    layerHdr.hMax = static_cast<uint32_t>(a.hMax);
    layerHdr.walkerMode = static_cast<uint32_t>(a.walkerMode);
    layerHdr.flags = (numNodes == 0ULL) ? das::rt_macro::RT_MACRO_ROLLOUT_FLAG_COMPLETE : 0U;
    layerHdr.gamma = graph.header.gamma;
    layerHdr.graphHash64 = graph.header.graphHash64;
    layerHdr.guideNnHash64 = guideHash;
    layerHdr.numCoreBoards = graph.header.numCoreBoards;
    layerHdr.numMacroNodes = numNodes;
    layerHdr.completedNodes = 0ULL;
    layerHdr.passSeed = a.seed;

    // Pre-size and atomically initialize the SRMRO003 file so subsequent checkpoints use O(chunk)
    // POSIX pwrite + fsync without holding the full endpoint payload in RAM.
    const std::filesystem::path outFs(a.outPath);
    if (!outFs.parent_path().empty()) {
      std::filesystem::create_directories(outFs.parent_path(), ec);
      if (ec) {
        fprintf(stderr, "Error creating parent directories for --out: %s\n", ec.message().c_str());
        return 1;
      }
    }
    const std::string tmpPath = a.outPath + ".init." + std::to_string(::getpid()) + ".tmp";
    ScopedFd initFd(::open(tmpPath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644));
    if (initFd.fd < 0) {
      fprintf(stderr, "Error creating temp SRMRO003 file %s: %s\n", tmpPath.c_str(),
              std::strerror(errno));
      return 1;
    }
    const off_t totalBytes = static_cast<off_t>(sizeof(das::rt_macro::RtMacroRolloutHeader))
                             + static_cast<off_t>(numNodes
                                                  * static_cast<uint64_t>(das::NUM_PIECES)
                                                  * sizeof(das::rt_macro::RtMacroEndpoint12));
    if (::ftruncate(initFd.fd, totalBytes) != 0) {
      fprintf(stderr, "Error sizing SRMRO003 file %s: %s\n", tmpPath.c_str(), std::strerror(errno));
      initFd.reset();
      std::filesystem::remove(tmpPath, ec);
      return 1;
    }
    if (!pwriteAll(initFd.fd, &layerHdr, sizeof(layerHdr), 0, &err) || ::fsync(initFd.fd) != 0) {
      fprintf(stderr, "Error initializing SRMRO003 header: %s\n",
              err.empty() ? std::strerror(errno) : err.c_str());
      initFd.reset();
      std::filesystem::remove(tmpPath, ec);
      return 1;
    }
    initFd.reset();
    std::filesystem::rename(tmpPath, a.outPath, ec);
    if (ec) {
      fprintf(stderr, "Error renaming temp SRMRO003 file to %s: %s\n", a.outPath.c_str(),
              ec.message().c_str());
      std::filesystem::remove(tmpPath, ec);
      return 1;
    }
  }

  printf("=== SRMRO003 Stratified 18f RT Rollouts (%s) ===\n", resumed ? "RESUMED" : "FRESH");
  printf("Nodes: %llu/%llu (target=%llu) | walker=%s | hMax=%d | seed=%llu | threads=%d\n",
         static_cast<unsigned long long>(layerHdr.completedNodes),
         static_cast<unsigned long long>(numNodes), static_cast<unsigned long long>(targetNodes),
         das::rt_macro::rtWalkerModeName(a.walkerMode), a.hMax,
         static_cast<unsigned long long>(a.seed), threads);
  fflush(stdout);

  if (layerHdr.completedNodes >= targetNodes) {
    printf("Already complete (%llu/%llu nodes).\n",
           static_cast<unsigned long long>(layerHdr.completedNodes),
           static_cast<unsigned long long>(targetNodes));
    return 0;
  }

  ScopedFd outFd(::open(a.outPath.c_str(), O_RDWR));
  if (outFd.fd < 0) {
    fprintf(stderr, "Error opening SRMRO003 for incremental pwrite %s: %s\n", a.outPath.c_str(),
            std::strerror(errno));
    return 1;
  }
#ifdef F_NOCACHE
  (void)::fcntl(outFd.fd, F_NOCACHE, 1);
#endif

  das::detail::PersistentWorkerPool pool(threads);
  // Hoist per-thread scratches across chunks so the 65K RtMacroNnCache stays warm.
  std::vector<std::unique_ptr<das::rt_macro::RtRolloutScratch>> scratches(
      static_cast<size_t>(threads));
  for (int t = 0; t < threads; ++t) {
    scratches[static_cast<size_t>(t)] = std::make_unique<das::rt_macro::RtRolloutScratch>();
  }

  const uint64_t chunkNodes = std::max<uint64_t>(1024ULL, a.checkpointNodes);
  std::vector<das::rt_macro::RtMacroEndpoint12> chunkBuf(
      static_cast<size_t>(std::min(chunkNodes, targetNodes - layerHdr.completedNodes))
      * das::NUM_PIECES);

  const auto t0 = std::chrono::steady_clock::now();
  const uint64_t startCompleted = layerHdr.completedNodes;
  uint64_t sumPiecesSession = 0ULL;
  uint64_t sumLinesSession = 0ULL;

  for (uint64_t b0 = layerHdr.completedNodes; b0 < targetNodes; b0 += chunkNodes) {
    if (gStopRequested.load(std::memory_order_relaxed)) {
      fprintf(stderr, "Interrupted before chunk %llu; last checkpoint (%llu nodes) is intact.\n",
              static_cast<unsigned long long>(b0),
              static_cast<unsigned long long>(layerHdr.completedNodes));
      return 130;
    }
    const uint64_t b1 = std::min(targetNodes, b0 + chunkNodes);
    std::atomic<uint64_t> nextNode{b0};
    std::atomic<uint64_t> chunkRe{0}, chunkDie{0}, chunkTo{0}, chunkPcs{0}, chunkLines{0};
    std::atomic<bool> interruptedChunk{false};

    pool.run([&](int tid) {
      auto &sc = *scratches[static_cast<size_t>(tid)];
      uint64_t lRe = 0, lDie = 0, lTo = 0, lPcs = 0, lLin = 0;
      das::rt_macro::RtRolloutOutcome outs[das::NUM_PIECES];
      while (true) {
        if (gStopRequested.load(std::memory_order_relaxed)) {
          interruptedChunk.store(true, std::memory_order_relaxed);
          break;
        }
        const uint64_t beg = nextNode.fetch_add(64ULL, std::memory_order_relaxed);
        if (beg >= b1) {
          break;
        }
        const uint64_t end = std::min(b1, beg + 64ULL);
        for (uint64_t mid = beg; mid < end; ++mid) {
          const uint64_t nodeSeed =
              das::detail::splitmix64Mix(a.seed ^ (mid * 0xBF58476D1CE4E5B9ULL));
          das::rt_macro::runRtMacroNodeStratified7(
              graph.macroNodes[static_cast<size_t>(mid)], nodeSeed, a.hMax, K, coreIndex, tables,
              guideNn, rngMode, transProb, disc, a.walkerMode, sc, outs);
          das::rt_macro::RtMacroEndpoint12 *dst =
              &chunkBuf[static_cast<size_t>(mid - b0) * das::NUM_PIECES];
          for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
            dst[n2] = outs[n2].endpoint;
            if (outs[n2].reentered) {
              ++lRe;
            } else if (outs[n2].died) {
              ++lDie;
            } else {
              ++lTo;
            }
            lPcs += outs[n2].endpoint.dPieces();
            lLin += outs[n2].endpoint.dLines();
          }
        }
      }
      chunkRe.fetch_add(lRe, std::memory_order_relaxed);
      chunkDie.fetch_add(lDie, std::memory_order_relaxed);
      chunkTo.fetch_add(lTo, std::memory_order_relaxed);
      chunkPcs.fetch_add(lPcs, std::memory_order_relaxed);
      chunkLines.fetch_add(lLin, std::memory_order_relaxed);
    });

    if (interruptedChunk.load()) {
      fprintf(stderr,
              "Interrupted during chunk [%llu..%llu); previous completed checkpoint (%llu nodes) "
              "is durable on disk.\n",
              static_cast<unsigned long long>(b0), static_cast<unsigned long long>(b1),
              static_cast<unsigned long long>(layerHdr.completedNodes));
      return 130;
    }

    // Write chunk endpoints first, fsync, then advance header completedNodes + fsync.
    const size_t chunkEpCount = static_cast<size_t>(b1 - b0) * das::NUM_PIECES;
    const off_t chunkOffset =
        static_cast<off_t>(sizeof(das::rt_macro::RtMacroRolloutHeader))
        + static_cast<off_t>(
            b0 * static_cast<uint64_t>(das::NUM_PIECES) * sizeof(das::rt_macro::RtMacroEndpoint12));
    if (!pwriteAll(outFd.fd, chunkBuf.data(),
                   chunkEpCount * sizeof(das::rt_macro::RtMacroEndpoint12), chunkOffset, &err)
        || ::fsync(outFd.fd) != 0) {
      fprintf(stderr, "Error writing SRMRO003 chunk [%llu..%llu): %s\n",
              static_cast<unsigned long long>(b0), static_cast<unsigned long long>(b1),
              err.empty() ? std::strerror(errno) : err.c_str());
      return 1;
    }

    layerHdr.completedNodes = b1;
    layerHdr.reenteredCount += chunkRe.load();
    layerHdr.diedCount += chunkDie.load();
    layerHdr.timeoutCount += chunkTo.load();
    sumPiecesSession += chunkPcs.load();
    sumLinesSession += chunkLines.load();
    if (layerHdr.completedNodes == numNodes) {
      layerHdr.flags |= das::rt_macro::RT_MACRO_ROLLOUT_FLAG_COMPLETE;
    }
    if (!pwriteAll(outFd.fd, &layerHdr, sizeof(layerHdr), 0, &err) || ::fsync(outFd.fd) != 0) {
      fprintf(stderr, "Error updating SRMRO003 header checkpoint: %s\n",
              err.empty() ? std::strerror(errno) : err.c_str());
      return 1;
    }

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t doneSession = layerHdr.completedNodes - startCompleted;
    const uint64_t roSession = doneSession * das::NUM_PIECES;
    const double roPerSec = static_cast<double>(roSession) / std::max(1e-6, sec);
    const uint64_t remNodes = targetNodes - layerHdr.completedNodes;
    const double etaMin =
        (doneSession > 0)
            ? (sec * static_cast<double>(remNodes) / static_cast<double>(doneSession) / 60.0)
            : 0.0;
    const uint64_t totEp = layerHdr.reenteredCount + layerHdr.diedCount + layerHdr.timeoutCount;
    printf(
        "  [rt-rollout] %llu/%llu (%.1f%%) | %.0f ro/s | re=%.2f%% died=%.2f%% to=%.2f%% | "
        "meanPcs=%.2f meanL=%.2f | %.1fs elapsed, ETA %.1fm\n",
        static_cast<unsigned long long>(layerHdr.completedNodes),
        static_cast<unsigned long long>(targetNodes),
        100.0 * static_cast<double>(layerHdr.completedNodes) / static_cast<double>(targetNodes),
        roPerSec,
        100.0
            * static_cast<double>(layerHdr.reenteredCount)
            / std::max(1.0, static_cast<double>(totEp)),
        100.0 * static_cast<double>(layerHdr.diedCount) / std::max(1.0, static_cast<double>(totEp)),
        100.0
            * static_cast<double>(layerHdr.timeoutCount)
            / std::max(1.0, static_cast<double>(totEp)),
        static_cast<double>(sumPiecesSession) / std::max(1.0, static_cast<double>(roSession)),
        static_cast<double>(sumLinesSession) / std::max(1.0, static_cast<double>(roSession)), sec,
        etaMin);
    fflush(stdout);
  }
  return 0;
}

int runVerify(const CliArgs &a, const std::unordered_set<std::string> &seen,
              const das::TinyDasNet &guideNn, uint64_t guideHash) {
  if (a.macroGraphPath.empty() != a.macroRolloutPaths.empty()) {
    fprintf(stderr, "Error: --macro-graph and --macro-rollouts must be supplied together\n");
    return 1;
  }

  std::string err;
  das::MappedDasRtTablebase tb;
  if (!tb.open(a.tbPath, &err)) {
    fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
    return 1;
  }
  const int K = tb.numDasBuckets();
  if (K != 2) {
    fprintf(stderr, "Error: --mode=verify requires K=2 SRTBV004\n");
    return 1;
  }
  const das::MoveSearchConfig moveCfg = das::moveConfigFromHeaderV4(tb.header());
  if (!validateExplicitRegimeAgainstHeader(a, seen, tb.level(), K, tb.rngMode(), tb.discountMode(),
                                           tb.gamma(), moveCfg, "--tb")) {
    return 1;
  }
  if (!das::rt_macro::validateRtGuideNn(guideNn, tb.level(), K, tb.rngMode(), &err)) {
    fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }

  const size_t nBoards = static_cast<size_t>(tb.size());
  std::vector<das::BoardKey> coreKeys(nBoards);
  for (size_t i = 0; i < nBoards; ++i) {
    coreKeys[i] = tb.keyAt(static_cast<uint64_t>(i));
  }
  das::FlatBoardIndex coreIndex;
  if (!coreIndex.build(coreKeys, &err, /*buildBloom=*/true)) {
    fprintf(stderr, "Error building coreIndex: %s\n", err.c_str());
    return 1;
  }

  das::MappedDasRtTablebase rankTb;
  das::fh_detail::FhStatRankTable statRank;
  if (!a.statRankTbPath.empty()) {
    if (!rankTb.open(a.statRankTbPath, &err)) {
      fprintf(stderr, "Error loading --stat-rank-tb: %s\n", err.c_str());
      return 1;
    }
    if (rankTb.level() != tb.level()
        || rankTb.numDasBuckets() != K
        || rankTb.rngMode() != tb.rngMode()) {
      fprintf(stderr, "Error: --stat-rank-tb metadata (level/K/rng) mismatches --tb\n");
      return 1;
    }
    statRank.build(coreKeys, &rankTb, K, tb.rngMode());
  }

  const das::DasRtMoveTables tables(moveCfg);
  const auto transProb = das::detail::buildTransitionProbMatrix(tb.rngMode());
  const das::StepDiscountTable20 disc =
      das::StepDiscountTable20::make(tb.gamma(), tb.discountMode());
  const int threads = (a.numThreads > 0)
                          ? a.numThreads
                          : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

  das::rt_macro::RtMacroGraph macroGraph;
  std::vector<das::rt_macro::RtMacroRolloutLayer> rolloutLayers;
  std::vector<double> vMacroEp;
  const bool hasMacro = !a.macroGraphPath.empty();
  if (hasMacro) {
    if (!das::rt_macro::loadRtMacroGraph(a.macroGraphPath, macroGraph, &err)) {
      fprintf(stderr, "Error loading --macro-graph: %s\n", err.c_str());
      return 1;
    }
    if (macroGraph.isStridedProbe()) {
      fprintf(stderr, "Error: refusing to verify with strided timing-probe SRMAC003\n");
      return 1;
    }
    if (!a.macroAllOutOnly && !macroGraph.hasDualOpt2()) {
      fprintf(stderr, "Error: --macro-allout-only=0 requires a dual Opt 1+2 SRMAC003 graph\n");
      return 1;
    }
    if (macroGraph.header.numCoreBoards != static_cast<uint64_t>(nBoards)
        || macroGraph.header.coreStateHash64 != das::macro::computeCoreKeysHash64(coreKeys)
        || macroGraph.header.level != static_cast<uint32_t>(tb.level())
        || macroGraph.header.numDasBuckets != static_cast<uint32_t>(K)
        || macroGraph.header.rngMode != static_cast<uint32_t>(tb.rngMode())
        || macroGraph.header.discountMode != static_cast<uint32_t>(tb.discountMode())
        || std::abs(macroGraph.header.gamma - tb.gamma()) > 1e-12) {
      fprintf(stderr, "Error: --macro-graph metadata/coreStateHash64 mismatches --tb\n");
      return 1;
    }
    das::rt_macro::RtMacroGraphHeader moveCheck{};
    das::rt_macro::fillRtMoveHeaderFields(moveCheck, moveCfg);
    if (!das::rt_macro::rtMacroMoveRulesMatch(moveCheck, macroGraph.header)) {
      fprintf(stderr, "Error: --macro-graph move rules mismatch --tb\n");
      return 1;
    }

    rolloutLayers.resize(a.macroRolloutPaths.size());
    std::vector<const das::rt_macro::RtMacroRolloutLayer *> layerPtrs;
    std::unordered_set<uint64_t> seenSeeds;
    for (size_t i = 0; i < a.macroRolloutPaths.size(); ++i) {
      for (size_t j = 0; j < i; ++j) {
        if (das::detail::isSameFilePath(a.macroRolloutPaths[i], a.macroRolloutPaths[j])) {
          fprintf(stderr, "Error: duplicate path in --macro-rollouts\n");
          return 1;
        }
      }
      if (!das::rt_macro::loadRtMacroRolloutLayer(a.macroRolloutPaths[i], rolloutLayers[i], &err)) {
        fprintf(stderr, "Error loading --macro-rollouts[%zu]: %s\n", i, err.c_str());
        return 1;
      }
      if (!das::rt_macro::validateRtRolloutLayerMatchesGraph(rolloutLayers[i], macroGraph, &err)) {
        fprintf(stderr, "Error: %s\n", err.c_str());
        return 1;
      }
      if (rolloutLayers[i].header.walkerMode != static_cast<uint32_t>(a.walkerMode)
          || rolloutLayers[i].header.hMax != static_cast<uint32_t>(a.hMax)
          || rolloutLayers[i].header.guideNnHash64 != guideHash) {
        fprintf(stderr,
                "Error: --macro-rollouts[%zu] (walker/hMax/guideNnHash) mismatches verify CLI\n",
                i);
        return 1;
      }
      if (!seenSeeds.insert(rolloutLayers[i].header.passSeed).second) {
        fprintf(stderr, "Error: duplicate passSeed across --macro-rollouts\n");
        return 1;
      }
      layerPtrs.push_back(&rolloutLayers[i]);
    }

    // Build vMacroEp once from TB values using the exact same helper as the Closed-MDP solver.
    const size_t vpb = static_cast<size_t>(das::NUM_PIECES * K);
    std::vector<double> tbVals(nBoards * vpb, 0.0);
    float tmpRow[das::MAX_RT_VALUES_PER_BOARD];
    for (size_t b = 0; b < nBoards; ++b) {
      tb.copyValuesAt(static_cast<uint32_t>(b), tmpRow);
      for (size_t o = 0; o < vpb; ++o) {
        tbVals[b * vpb + o] = static_cast<double>(tmpRow[o]);
      }
    }
    const das::rt_macro::RtMacroDiscPowers discPow =
        das::rt_macro::RtMacroDiscPowers::make(tb.gamma(), tb.discountMode());
    das::detail::PersistentWorkerPool prepPool(threads);
    das::rt_macro::computeRtMacroEndpointMeans(layerPtrs, macroGraph.nodeCurPiece, K, tbVals.data(),
                                               transProb, discPow, prepPool, 1024, vMacroEp);
    // Rollout endpoints are no longer needed after computing vMacroEp; free their RAM!
    std::vector<das::rt_macro::RtMacroRolloutLayer>().swap(rolloutLayers);
  }

  das::detail::PersistentWorkerPool pool(threads);
  std::vector<double> gameRet(static_cast<size_t>(a.games), 0.0);
  std::vector<double> gameEndDisc(static_cast<size_t>(a.games), 0.0);
  std::vector<uint8_t> gameSurv(static_cast<size_t>(a.games), 0U);
  std::vector<uint64_t> gameMoves(static_cast<size_t>(a.games), 0U);
  std::vector<uint64_t> gameInCoreMoves(static_cast<size_t>(a.games), 0U);
  std::vector<uint64_t> gameExcursions(static_cast<size_t>(a.games), 0U);
  std::vector<uint64_t> gameTimeouts(static_cast<size_t>(a.games), 0U);
  std::atomic<int> nextG{0};

  const auto t0 = std::chrono::steady_clock::now();
  pool.run([&](int /*tid*/) {
    auto sc = std::make_unique<das::rt_macro::RtRolloutScratch>();
    auto tb2Cache = std::make_unique<das::fh_detail::OutTb2Cache>();
    auto tb2Scratch = std::make_unique<das::fh_detail::OutTb2Scratch>();
    std::vector<uint32_t> cellWords(static_cast<size_t>(das::RtDecisionWorkspace::MAX_CELLS)
                                        * das::MAX_RT_VALUES_PER_BOARD,
                                    0U);
    das::fh_detail::OutTb2Entry tb2Entry{};
    float row[das::MAX_RT_VALUES_PER_BOARD];
    float row2[das::MAX_RT_VALUES_PER_BOARD];

    while (true) {
      const int g = nextG.fetch_add(1, std::memory_order_relaxed);
      if (g >= a.games) {
        break;
      }
      das::Rng rng(a.seed + static_cast<uint64_t>(g) * 1009ULL);
      int curP = rng.sampleOpeningPiece(tb.rngMode());
      int nextP = rng.sampleNextPiece(tb.rngMode(), curP);
      int bucket = K - 1;
      das::Board20 board = das::Board20::empty();
      int lines = 0;
      double total = 0.0;
      double discount = 1.0;
      uint64_t moves = 0, inCore = 0, excursions = 0, timeouts = 0;
      int excursionPieces = 0;
      bool alive = true;

      while (lines < a.maxLines && moves < 5000) {
        das::BoardKey curKey{};
        const uint32_t curBid = das::encodeBoardKey(board.rows(), curKey, board.topNonEmptyRow)
                                    ? coreIndex.findFiltered(curKey)
                                    : das::INVALID_BOARD_ID;

        if (curBid != das::INVALID_BOARD_ID) {
          excursionPieces = 0;
          const int repDas = das::dasBucketRepresentativeCharge(bucket, K);
          sc->ws.search(tables, board, curP, &repDas, 1);
          const int nCells = sc->ws.numCells();
          if (nCells == 0) {
            alive = false;
            break;
          }

          for (int i = 0; i < nCells; ++i) {
            const uint8_t lc = sc->ws.computeAfterRows(board, curP, i, sc->cellRows[i]);
            sc->cellLc[i] = lc;
            const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                            static_cast<int>(sc->ws.cell(i).y)))
                                     : 0;
            const bool fits = das::encodeBoardKey(sc->cellRows[i], sc->cellKeys[i], sr);
            sc->cellFits[i] = fits ? 1U : 0U;
            const uint32_t cid =
                fits ? coreIndex.findFiltered(sc->cellKeys[i]) : das::INVALID_BOARD_ID;
            double *qc = sc->ws.q(i);
            uint32_t *wc = &cellWords[static_cast<size_t>(i) * das::MAX_RT_VALUES_PER_BOARD];
            const double rew1 = das::REWARD_NORM_TETRIS[lc];
            const double dFac1 = disc.f[lc];
            if (cid != das::INVALID_BOARD_ID) {
              tb.copyValuesAt(cid, row);
              for (int n = 0; n < das::NUM_PIECES; ++n) {
                for (int kb = 0; kb < K; ++kb) {
                  const int o = das::rtValueIndex(n, kb, K);
                  qc[o] = rew1 + dFac1 * static_cast<double>(row[o]);
                  wc[o] = das::rt_macro::packRtPolPly1(cid, lc, kb);
                }
              }
            } else {
              const uint32_t outW = das::rt_macro::packRtPolPly1(das::INVALID_BOARD_ID, lc, 0);
              for (int o = 0; o < das::NUM_PIECES * K; ++o) {
                qc[o] = rew1;
                wc[o] = outW;
              }
              das::RawBoard25 rawAfter{};
              bool hitC = false;
              if (fits) {
                hitC = tb2Cache->lookup(sc->cellKeys[i], tb2Entry);
              } else {
                rawAfter = das::encodeRawBoard25(sc->cellRows[i]);
                hitC = tb2Cache->lookupRaw(rawAfter, tb2Entry);
              }
              if (!hitC) {
                das::fh_detail::computeOutTb2ForBoard(sc->cellRows[i], K, tables, coreIndex,
                                                      (statRank.tb != nullptr) ? &statRank
                                                                               : nullptr,
                                                      nullptr, transProb, *tb2Scratch, tb2Entry);
                if (fits) {
                  tb2Cache->store(sc->cellKeys[i], tb2Entry);
                } else {
                  tb2Cache->storeRaw(rawAfter, tb2Entry);
                }
              }
              uint32_t m = tb2Entry.mask;
              while (m != 0U) {
                const int o = __builtin_ctz(m);
                m &= (m - 1U);
                const int n = o / K;
                uint32_t c2 = 0U;
                int lc2 = 0;
                int k2 = 0;
                das::unpackOutTb2Entry(tb2Entry.packed[o], c2, lc2, k2);
                tb.copyValuesAt(c2, row2);
                const double ev2 =
                    das::fh_detail::expectedPieceValueAtBucket(row2, n, k2, K, transProb);
                const double qTb2 =
                    rew1 + dFac1 * (das::REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * ev2);
                if (qTb2 > qc[o]) {
                  qc[o] = qTb2;
                  wc[o] = das::rt_macro::packRtPolTb2(c2, lc, static_cast<uint8_t>(lc2), k2);
                }
              }
            }
          }

          const auto &probs = transProb[static_cast<size_t>(curP)];
          const das::DasRtSearchResult &r = sc->ws.result(0);
          double bestV = 0.0;
          bool anyCand = false;
          uint32_t bestWords[das::NUM_PIECES];
          for (int n = 0; n < das::NUM_PIECES; ++n) {
            bestWords[n] = das::rt_macro::packRtPolPly1(das::INVALID_BOARD_ID, 0, 0);
          }

          for (int i = 0; i < r.numEarlyMoves; ++i) {
            const int cl = sc->ws.localCellOf(0, r.earlyMoves[i].cellIdx);
            const int kb = das::dasChargeToBucket(r.earlyMoves[i].dasAfter, K);
            const double *qc = sc->ws.q(cl);
            const uint32_t *wc = &cellWords[static_cast<size_t>(cl) * das::MAX_RT_VALUES_PER_BOARD];
            double v = 0.0;
            for (int n = 0; n < das::NUM_PIECES; ++n) {
              v += probs[static_cast<size_t>(n)] * qc[das::rtValueIndex(n, kb, K)];
            }
            if (!anyCand || v > bestV) {
              bestV = v;
              anyCand = true;
              for (int n = 0; n < das::NUM_PIECES; ++n) {
                bestWords[n] = wc[das::rtValueIndex(n, kb, K)];
              }
            }
          }

          double bestPerNext[das::NUM_PIECES];
          uint32_t wordPerNext[das::NUM_PIECES];
          for (int p = 0; p < r.numAdjStates; ++p) {
            const int lo = r.adjMoveOffset[p];
            const int hi = r.adjMoveOffset[p + 1];
            if (lo >= hi) {
              continue;
            }
            for (int e = lo; e < hi; ++e) {
              const int cl = sc->ws.localCellOf(0, r.adjEdges[e].cellIdx);
              const int kb = das::dasChargeToBucket(r.adjEdges[e].dasAfter, K);
              const double *qc = sc->ws.q(cl);
              const uint32_t *wc =
                  &cellWords[static_cast<size_t>(cl) * das::MAX_RT_VALUES_PER_BOARD];
              for (int n = 0; n < das::NUM_PIECES; ++n) {
                const int o = das::rtValueIndex(n, kb, K);
                if (e == lo || qc[o] > bestPerNext[n]) {
                  bestPerNext[n] = qc[o];
                  wordPerNext[n] = wc[o];
                }
              }
            }
            double v = 0.0;
            for (int n = 0; n < das::NUM_PIECES; ++n) {
              v += probs[static_cast<size_t>(n)] * bestPerNext[n];
            }
            if (!anyCand || v > bestV) {
              bestV = v;
              anyCand = true;
              for (int n = 0; n < das::NUM_PIECES; ++n) {
                bestWords[n] = wordPerNext[n];
              }
            }
          }

          if (hasMacro) {
            const uint8_t cd = static_cast<uint8_t>(das::rtValueIndex(curP, bucket, K));
            uint32_t macActIdx = macroGraph.findActionIndex(curBid, cd);
            if (macActIdx != das::INVALID_BOARD_ID
                && a.macroAllOutOnly
                && !macroGraph.actions[macActIdx].isAllOut()) {
              macActIdx = das::INVALID_BOARD_ID;
            }
            if (macActIdx != das::INVALID_BOARD_ID) {
              const das::rt_macro::RtMacroAction &act = macroGraph.actions[macActIdx];
              bool validAct = false;
              if (act.isEarly() && act.actionIdx < static_cast<uint16_t>(r.numEarlyMoves)) {
                const int cl = sc->ws.localCellOf(0, r.earlyMoves[act.actionIdx].cellIdx);
                const int kb = das::dasChargeToBucket(r.earlyMoves[act.actionIdx].dasAfter, K);
                const double *qc = sc->ws.q(cl);
                const uint32_t *wc =
                    &cellWords[static_cast<size_t>(cl) * das::MAX_RT_VALUES_PER_BOARD];
                for (int n = 0; n < das::NUM_PIECES; ++n) {
                  bestPerNext[n] = qc[das::rtValueIndex(n, kb, K)];
                  wordPerNext[n] = wc[das::rtValueIndex(n, kb, K)];
                }
                validAct = true;
              } else if (!act.isEarly() && act.actionIdx < static_cast<uint16_t>(r.numAdjStates)) {
                const int lo = r.adjMoveOffset[act.actionIdx];
                const int hi = r.adjMoveOffset[act.actionIdx + 1];
                if (lo < hi) {
                  for (int e = lo; e < hi; ++e) {
                    const int cl = sc->ws.localCellOf(0, r.adjEdges[e].cellIdx);
                    const int kb = das::dasChargeToBucket(r.adjEdges[e].dasAfter, K);
                    const double *qc = sc->ws.q(cl);
                    const uint32_t *wc =
                        &cellWords[static_cast<size_t>(cl) * das::MAX_RT_VALUES_PER_BOARD];
                    for (int n = 0; n < das::NUM_PIECES; ++n) {
                      const int o = das::rtValueIndex(n, kb, K);
                      if (e == lo || qc[o] > bestPerNext[n]) {
                        bestPerNext[n] = qc[o];
                        wordPerNext[n] = wc[o];
                      }
                    }
                  }
                  validAct = true;
                }
              }
              if (validAct) {
                for (uint8_t si = 0; si < act.slotCount; ++si) {
                  const uint32_t slotIdx = act.slotBegin + si;
                  const das::rt_macro::RtMacroSlot &sl = macroGraph.slots[slotIdx];
                  const double vMac = std::max(0.0, vMacroEp[sl.macroId] - a.macroMargin);
                  const double qMac = das::REWARD_NORM_TETRIS[sl.lc1] + disc.f[sl.lc1] * vMac;
                  if (qMac > bestPerNext[sl.nextP]) {
                    bestPerNext[sl.nextP] = qMac;
                    wordPerNext[sl.nextP] = das::rt_macro::packRtPolMacro(slotIdx);
                  }
                }
                double vMacAct = 0.0;
                for (int n = 0; n < das::NUM_PIECES; ++n) {
                  vMacAct += probs[static_cast<size_t>(n)] * bestPerNext[n];
                }
                if (!anyCand || vMacAct > bestV) {
                  bestV = vMacAct;
                  anyCand = true;
                  for (int n = 0; n < das::NUM_PIECES; ++n) {
                    bestWords[n] = wordPerNext[n];
                  }
                }
              }
            }
          }

          if (!anyCand) {
            alive = false;
            break;
          }
          const uint32_t chosen = bestWords[nextP];
          const uint32_t tag = das::rt_macro::rtPolTag(chosen);

          if (tag == das::rt_macro::RT_POL_TAG_PLY1) {
            const uint32_t cid = chosen & das::rt_macro::RT_POL_PLY1_CID_MASK;
            if (cid != das::rt_macro::RT_POL_PLY1_OUT_CID) {
              const uint8_t lc1 =
                  static_cast<uint8_t>((chosen >> das::rt_macro::RT_POL_PLY1_LC_SHIFT) & 0x7U);
              const int kb1 =
                  static_cast<int>((chosen >> das::rt_macro::RT_POL_PLY1_KB_SHIFT) & 0x1U);
              total += discount * das::REWARD_NORM_TETRIS[lc1];
              discount *= disc.f[lc1];
              lines += lc1;
              ++moves;
              ++inCore;
              board = das::Board20::fromKey(coreKeys[cid]);
              curP = nextP;
              bucket = kb1;
              nextP = rng.sampleNextPiece(tb.rngMode(), curP);
              continue;
            }
            // Fall through to live 18f RT walker on ungrounded allOut / OUT_ZERO exit.
          } else if (tag == das::rt_macro::RT_POL_TAG_TB2) {
            const uint32_t c2 = chosen & das::rt_macro::RT_POL_TB2_CID_MASK;
            const int k2 = static_cast<int>((chosen >> das::rt_macro::RT_POL_TB2_K2_SHIFT) & 0x1U);
            const uint8_t lc1 =
                static_cast<uint8_t>((chosen >> das::rt_macro::RT_POL_TB2_LC1_SHIFT) & 0x7U);
            const uint8_t lc2 =
                static_cast<uint8_t>((chosen >> das::rt_macro::RT_POL_TB2_LC2_SHIFT) & 0x7U);
            total += discount * das::REWARD_NORM_TETRIS[lc1];
            discount *= disc.f[lc1];
            lines += lc1;
            if (lines < a.maxLines) {
              total += discount * das::REWARD_NORM_TETRIS[lc2];
              discount *= disc.f[lc2];
              lines += lc2;
            }
            moves += 2;
            inCore += 2;
            board = das::Board20::fromKey(coreKeys[c2]);
            curP = rng.sampleNextPiece(tb.rngMode(), nextP);
            bucket = k2;
            nextP = rng.sampleNextPiece(tb.rngMode(), curP);
            continue;
          } else {
            // Exact SRMAC003 macro slot launch: execute its ply-1 move onto RtMacroNode b1,
            // then live 18f RT walker takes over from the next iteration until core re-entry.
            const das::rt_macro::RtMacroSlot &sl =
                macroGraph.slots[chosen & das::rt_macro::RT_POL_MACRO_SLOT_MASK];
            const das::rt_macro::RtMacroNode &nd = macroGraph.macroNodes[sl.macroId];
            total += discount * das::REWARD_NORM_TETRIS[sl.lc1];
            discount *= disc.f[sl.lc1];
            lines += sl.lc1;
            ++moves;
            ++excursions;
            uint16_t b1Rows[das::BOARD_ROWS];
            das::decodeRawBoard25(nd.board, b1Rows);
            board = das::Board20::fromRows(b1Rows);
            curP = static_cast<int>(nd.curPiece);
            bucket = static_cast<int>(nd.dasBucket);
            nextP = rng.sampleNextPiece(tb.rngMode(), curP);
            excursionPieces = 0;
            continue;
          }
        }

        // Outside core (or ungrounded core allOut): play live legal 18f RT walker (pure guideNn,
        // zero TB value warp), respecting the hMax excursion cap.
        if (excursionPieces >= a.hMax) {
          ++timeouts;
          alive = false;
          break;
        }
        ++excursions;
        const auto dec = das::rt_macro::selectRtPreReactionAction(board, curP, bucket, K, tables,
                                                                  guideNn, transProb, disc, *sc);
        if (!dec.any) {
          alive = false;
          break;
        }
        int cl = dec.cellForNext[nextP];
        int kb = dec.bucketForNext[nextP];
        if (a.walkerMode == das::rt_macro::RtWalkerMode::Ply2PostAdj) {
          das::rt_macro::refinePostRevealEdgeAdj2Ply(dec, nextP, K, tables, guideNn, transProb,
                                                     disc, *sc, cl, kb);
        }
        const uint8_t lc = sc->cellLc[cl];
        total += discount * das::REWARD_NORM_TETRIS[lc];
        discount *= disc.f[lc];
        lines += lc;
        ++moves;
        ++excursionPieces;
        board = das::Board20::fromRows(sc->cellRows[cl]);
        curP = nextP;
        bucket = kb;
        nextP = rng.sampleNextPiece(tb.rngMode(), curP);
      }

      gameRet[static_cast<size_t>(g)] = total;
      gameEndDisc[static_cast<size_t>(g)] = alive ? discount : 0.0;
      gameSurv[static_cast<size_t>(g)] = alive ? 1U : 0U;
      gameMoves[static_cast<size_t>(g)] = moves;
      gameInCoreMoves[static_cast<size_t>(g)] = inCore;
      gameExcursions[static_cast<size_t>(g)] = excursions;
      gameTimeouts[static_cast<size_t>(g)] = timeouts;
    }
  });

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double sumR = 0.0, sumD = 0.0;
  uint64_t sumSurv = 0, sumMv = 0, sumIn = 0, sumEx = 0, sumTo = 0;
  for (int g = 0; g < a.games; ++g) {
    sumR += gameRet[static_cast<size_t>(g)];
    sumD += gameEndDisc[static_cast<size_t>(g)];
    sumSurv += gameSurv[static_cast<size_t>(g)];
    sumMv += gameMoves[static_cast<size_t>(g)];
    sumIn += gameInCoreMoves[static_cast<size_t>(g)];
    sumEx += gameExcursions[static_cast<size_t>(g)];
    sumTo += gameTimeouts[static_cast<size_t>(g)];
  }
  const double nG = static_cast<double>(a.games);
  const double meanR = sumR / nG;
  const double meanD = sumD / nG;
  const double denom = std::max(1e-9, 1.0 - meanD);
  const double meanInf = meanR / denom;
  double varInf = 0.0;
  for (int g = 0; g < a.games; ++g) {
    const double zi =
        (gameRet[static_cast<size_t>(g)] + meanInf * gameEndDisc[static_cast<size_t>(g)] - meanInf)
        / denom;
    varInf += zi * zi;
  }
  const double seInf = (a.games > 1) ? std::sqrt((varInf / (nG - 1.0)) / nG) : 0.0;
  const double tbV0 = tb.emptyBoardValue();
  printf("=== Live Executable 18f RT Closed-MDP Verification (%d games x %dL, %.1fs) ===\n",
         a.games, a.maxLines, sec);
  printf("  Policy mode      = %s | walker=%s | hMax=%d\n",
         hasMacro ? (a.macroAllOutOnly ? "Core+TB2+SRMAC003(Opt1)" : "Core+TB2+SRMAC003(Opt2)")
                  : "Core+TB2+LiveWalker",
         das::rt_macro::rtWalkerModeName(a.walkerMode), a.hMax);
  printf("  TB E[V(0,full)]  = %.5f\n", tbV0);
  printf("  Live raw emp     = %.5f | meanD=%.5f | surv=%.2f%% | hMaxTO=%llu\n", meanR, meanD,
         100.0 * static_cast<double>(sumSurv) / nG, static_cast<unsigned long long>(sumTo));
  printf("  Live renewal inf = %.5f +- %.5f | Oracle - TB = %+.5f Teq\n", meanInf, seInf,
         meanInf - tbV0);
  printf("  In-core moves    = %.2f%% | mean out-of-core steps/game = %.2f\n",
         100.0 * static_cast<double>(sumIn) / std::max(1.0, static_cast<double>(sumMv)),
         static_cast<double>(sumEx) / nG);
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;
  std::signal(SIGINT, handleSignal);
  std::signal(SIGTERM, handleSignal);

  CliArgs a{};
  a.move.reactionTime = 18;
  a.move.enableQuicktaps = false;
  std::unordered_set<std::string> seen;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    std::string_view val;
    bool ok = true;
    if (tryPrefix(arg, "--mode=", val)) {
      if (!markUniqueFlag(seen, "--mode"))
        return 1;
      a.mode = std::string(val);
      ok = (a.mode == "shootout"
            || a.mode == "discover"
            || a.mode == "rollout"
            || a.mode == "verify");
    } else if (tryPrefix(arg, "--states=", val)) {
      if (!markUniqueFlag(seen, "--states"))
        return 1;
      ok = parseNonEmptyPath(val, "--states", a.statesPath);
    } else if (tryPrefix(arg, "--guide-nn=", val)) {
      if (!markUniqueFlag(seen, "--guide-nn"))
        return 1;
      ok = parseNonEmptyPath(val, "--guide-nn", a.guideNnPath);
    } else if (tryPrefix(arg, "--dig-suite=", val)) {
      if (!markUniqueFlag(seen, "--dig-suite"))
        return 1;
      ok = parseNonEmptyPath(val, "--dig-suite", a.digSuitePath);
    } else if (tryPrefix(arg, "--macro-graph=", val)) {
      if (!markUniqueFlag(seen, "--macro-graph"))
        return 1;
      ok = parseNonEmptyPath(val, "--macro-graph", a.macroGraphPath);
    } else if (tryPrefix(arg, "--macro-rollouts=", val)) {
      if (!markUniqueFlag(seen, "--macro-rollouts"))
        return 1;
      ok = parseCommaPathList(val, "--macro-rollouts", das::macro::MACRO_MAX_ROLLOUT_LAYERS,
                              a.macroRolloutPaths);
    } else if (tryPrefix(arg, "--macro-allout-only=", val)) {
      if (!markUniqueFlag(seen, "--macro-allout-only"))
        return 1;
      ok = parseStrictBool01(val, a.macroAllOutOnly);
    } else if (tryPrefix(arg, "--macro-margin=", val)) {
      if (!markUniqueFlag(seen, "--macro-margin"))
        return 1;
      ok = parseStrictDouble(val, a.macroMargin) && a.macroMargin >= 0.0;
    } else if (tryPrefix(arg, "--tb=", val)) {
      if (!markUniqueFlag(seen, "--tb"))
        return 1;
      ok = parseNonEmptyPath(val, "--tb", a.tbPath);
    } else if (tryPrefix(arg, "--stat-rank-tb=", val)) {
      if (!markUniqueFlag(seen, "--stat-rank-tb"))
        return 1;
      ok = parseNonEmptyPath(val, "--stat-rank-tb", a.statRankTbPath);
    } else if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seen, "--out"))
        return 1;
      ok = parseNonEmptyPath(val, "--out", a.outPath);
    } else if (tryPrefix(arg, "--level=", val)) {
      if (!markUniqueFlag(seen, "--level"))
        return 1;
      ok = parseStrictInt(val, a.level) && (a.level == 18 || a.level == 19 || a.level == 29);
    } else if (tryPrefix(arg, "--das-buckets=", val)) {
      if (!markUniqueFlag(seen, "--das-buckets"))
        return 1;
      ok = parseStrictInt(val, a.numDasBuckets) && a.numDasBuckets == 2;
    } else if (tryPrefix(arg, "--rt=", val)) {
      if (!markUniqueFlag(seen, "--rt"))
        return 1;
      ok = parseStrictInt(val, a.move.reactionTime)
           && a.move.reactionTime >= 0
           && a.move.reactionTime <= 60;
    } else if (tryPrefix(arg, "--quicktaps=", val)) {
      if (!markUniqueFlag(seen, "--quicktaps"))
        return 1;
      ok = parseStrictBool01(val, a.move.enableQuicktaps);
    } else if (tryPrefix(arg, "--rng=", val)) {
      if (!markUniqueFlag(seen, "--rng"))
        return 1;
      ok = das::parseRngMode(val, a.rngMode);
    } else if (tryPrefix(arg, "--discount=", val)) {
      if (!markUniqueFlag(seen, "--discount"))
        return 1;
      ok = das::parseDiscountMode(val, a.discountMode);
    } else if (tryPrefix(arg, "--gamma=", val)) {
      if (!markUniqueFlag(seen, "--gamma"))
        return 1;
      ok = parseStrictDouble(val, a.gamma) && a.gamma > 0.0 && a.gamma <= 1.0;
    } else if (tryPrefix(arg, "--include-opt2=", val)) {
      if (!markUniqueFlag(seen, "--include-opt2"))
        return 1;
      ok = parseStrictBool01(val, a.includeOpt2);
    } else if (tryPrefix(arg, "--opt2-min-gain=", val)) {
      if (!markUniqueFlag(seen, "--opt2-min-gain"))
        return 1;
      ok = parseStrictDouble(val, a.opt2MinGain) && a.opt2MinGain >= 0.0;
    } else if (tryPrefix(arg, "--board-stride=", val)) {
      if (!markUniqueFlag(seen, "--board-stride"))
        return 1;
      ok = parseStrictInt(val, a.boardStride) && a.boardStride >= 1ULL;
    } else if (tryPrefix(arg, "--walker=", val)) {
      if (!markUniqueFlag(seen, "--walker"))
        return 1;
      if (val == "ply1-rt") {
        a.walkerMode = das::rt_macro::RtWalkerMode::Ply1Rt;
      } else if (val == "ply2-adj") {
        a.walkerMode = das::rt_macro::RtWalkerMode::Ply2PostAdj;
      } else {
        ok = false;
      }
    } else if (tryPrefix(arg, "--h-max=", val)) {
      if (!markUniqueFlag(seen, "--h-max"))
        return 1;
      ok = parseStrictInt(val, a.hMax) && a.hMax >= 1 && a.hMax <= das::macro::MACRO_MAX_HMAX;
    } else if (tryPrefix(arg, "--trials-per-board=", val)) {
      if (!markUniqueFlag(seen, "--trials-per-board"))
        return 1;
      ok = parseStrictInt(val, a.trialsPerBoard) && a.trialsPerBoard >= 1;
    } else if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seen, "--seed"))
        return 1;
      ok = parseStrictInt(val, a.seed);
    } else if (tryPrefix(arg, "--limit-nodes=", val)) {
      if (!markUniqueFlag(seen, "--limit-nodes"))
        return 1;
      ok = parseStrictInt(val, a.limitNodes);
    } else if (tryPrefix(arg, "--checkpoint-nodes=", val)) {
      if (!markUniqueFlag(seen, "--checkpoint-nodes"))
        return 1;
      ok = parseStrictInt(val, a.checkpointNodes) && a.checkpointNodes >= 1ULL;
    } else if (tryPrefix(arg, "--games=", val)) {
      if (!markUniqueFlag(seen, "--games"))
        return 1;
      ok = parseStrictInt(val, a.games) && a.games >= 1;
    } else if (tryPrefix(arg, "--max-lines=", val)) {
      if (!markUniqueFlag(seen, "--max-lines"))
        return 1;
      ok = parseStrictInt(val, a.maxLines) && a.maxLines >= 1;
    } else if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seen, "--threads"))
        return 1;
      ok = parseStrictInt(val, a.numThreads) && a.numThreads >= 0;
    } else {
      fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
      return 1;
    }
    if (!ok) {
      fprintf(stderr, "Error: invalid value in '%.*s'\n", static_cast<int>(arg.size()), arg.data());
      return 1;
    }
  }

  if (a.mode.empty() || a.guideNnPath.empty()) {
    fprintf(stderr, "Error: --mode and --guide-nn are required\n");
    return 1;
  }
  if (!validateModeFlags(a.mode, seen)) {
    return 1;
  }
  if (a.mode == "verify" && seen.count("--seed") == 0U) {
    a.seed = 90000000ULL;
  }
  a.move.gravity = das::getGravity20(a.level);

  std::string err;
  das::TinyDasNet guideNn;
  if (!guideNn.loadForMode(a.guideNnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error loading --guide-nn: %s\n", err.c_str());
    return 1;
  }
  const uint64_t guideHash = das::macro::computeFileHash64(a.guideNnPath, &err);
  if (guideHash == 0ULL && !err.empty()) {
    fprintf(stderr, "Error hashing --guide-nn: %s\n", err.c_str());
    return 1;
  }

  if (a.mode == "verify") {
    if (a.tbPath.empty()) {
      fprintf(stderr, "Error: --mode=verify requires --tb\n");
      return 1;
    }
    return runVerify(a, seen, guideNn, guideHash);
  }

  if (a.statesPath.empty()) {
    fprintf(stderr, "Error: --states is required for --mode=%s\n", a.mode.c_str());
    return 1;
  }
  std::vector<das::BoardKey> coreKeys;
  if (!loadCoreKeys(a.statesPath, coreKeys, &err)) {
    fprintf(stderr, "Error loading --states: %s\n", err.c_str());
    return 1;
  }

  if (a.mode == "shootout") {
    if (a.digSuitePath.empty()) {
      fprintf(stderr, "Error: --mode=shootout requires --dig-suite\n");
      return 1;
    }
    return runShootout(a, coreKeys, guideNn);
  }
  if (a.mode == "discover") {
    return runDiscover(a, coreKeys, guideNn, guideHash);
  }
  if (a.mode == "rollout") {
    if (a.macroGraphPath.empty() || a.outPath.empty()) {
      fprintf(stderr, "Error: --mode=rollout requires --macro-graph and --out\n");
      return 1;
    }
    return runRollout(a, seen, coreKeys, guideNn, guideHash);
  }
  return 1;
}
