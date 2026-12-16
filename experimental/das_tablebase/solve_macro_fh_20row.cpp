// Exact Full-Game Finite-Horizon (L = 229 -> 0) Policy-Closed MDP Solver, Live Closed-MDP
// Verifier, and Paired 2-Ply / 3-Ply allOut Hybrid Evaluator for 0-Frame Level 19->29 Next-Box
// Play (SRMFH001).
//
// Modes:
//   --mode=solve  : Precomputes exact 0-frame Ply-1 + Ply-2 OUT->TB2 core transition CSR once in
//                   RAM, solves all 230 slices L = 229 -> 0 backward with ZERO NN values via exact
//                   1-pass reverse-cellCount DAG DP, streams SRMFH001 atomically to disk, and runs
//                   an automatic Graph-Exact FH Monte Carlo check from L = 0.
//   --mode=verify : Pure NN-value-free live executable Closed-MDP FH gameplay (core TB + shared
//                   pickMacroRolloutStep walker) comparing E[V_FH(0, L = 0)] against realized
//                   230-line full19 scores.
//   --mode=bench  : Paired 2-ply / 3-ply allOut hybrid full19 benchmark using SRMFH001 + horizon-
//                   scaled stationary NN out-of-TB continuations (exact benchmark_20row RNG
//                   parity).

#include "cli_utils_20row.hpp"
#include "nb_macro_fh.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage: %s --mode=solve|verify|bench [options]\n"
      "Solve options (--mode=solve):\n"
      "  --states=PATH               Sorted core state set (SRSTV002 or SRTBV003)\n"
      "  --macro-graph=PATH          SRMAC002 macro-graph topology\n"
      "  --macro-rollouts=P0[,P1,..] 1..32 additive SRMRO002 rollout layers\n"
      "  --out=PATH                  Output SRMFH001 finite-horizon tablebase path\n"
      "  --macro-allout-only=0|1     1 = Opt 1 allOut-only, 0 = Opt 2 TB-competitive (def 0)\n"
      "  --macro-margin-teq=F        Horizon-scaled macro margin in Tetrises (default 0.05)\n"
      "  --terminal-lines=N          Killscreen line cap (default 230, range 1..230)\n"
      "  --slice-tol=F               VI-fallback convergence tolerance in pts (def 1e-2)\n"
      "  --mc-games=N                Graph-Exact FH MC verification games (def 4000, 0=skip)\n"
      "  --threads=N                 Worker threads (default auto)\n"
      "Verify options (--mode=verify):\n"
      "  --fh-tb=PATH                Solved SRMFH001 finite-horizon tablebase\n"
      "  --macro-graph=PATH          Matching SRMAC002 macro-graph\n"
      "  --macro-rollouts=P0[,P1,..] Matching SRMRO002 rollout layers\n"
      "  --guide-nn=PATH             Stationary SRNNV001 rollout walker NN\n"
      "  --games=N                   Live full19 games (default 200)\n"
      "  --seed=U64                  Base RNG seed (default 30000000)\n"
      "  --threads=N                 Worker threads (default auto)\n"
      "Bench options (--mode=bench):\n"
      "  --fh-tb=PATH                Solved SRMFH001 finite-horizon tablebase\n"
      "  --nn=PATH                   Stationary SRNNV001 NN for horizon-scaled out-of-TB\n"
      "  --out-ply=2|3               Out-of-TB search ply (default 2; 3 = selective allOut)\n"
      "  --out-topk=N                3-ply allOut Top-K width (default 6)\n"
      "  --out-margin=F              Mixed IN/OUT stationary-unit margin (default 0.10)\n"
      "  --stat-tb=PATH              Optional stationary SRTBV003 TB for L < --fh-switch-lines\n"
      "  --fh-switch-lines=N         Switch line count from --stat-tb to --fh-tb (default 0)\n"
      "  --stat-out-margin=F         Runtime --out-margin for --stat-tb phase (default 0.10)\n"
      "  --games=N                   Paired full19 games (default 200)\n"
      "  --seed=U64                  Base RNG seed (default 30000000)\n"
      "  --dump-games=PATH           Optional per-game TSV dump for paired A/B comparison\n"
      "  --threads=N                 Worker threads (default auto)\n",
      prog);
}

struct CliArgs {
  std::string mode;
  std::string statesPath;
  std::string macroGraphPath;
  std::vector<std::string> macroRolloutPaths;
  std::string outPath;
  std::string fhTbPath;
  std::string guideNnPath;
  std::string nnPath;
  std::string statTbPath;
  std::string dumpGamesPath;

  bool allOutOnly = false;
  double macroMarginTeq = 0.05;
  int terminalLines = das::macro::MACRO_FH_FULL19_TERMINAL_LINES;
  double sliceTolPts = 1e-2;
  int mcGames = 4000;
  int games = 200;
  uint64_t seed = 30000000ULL;
  int outPly = 2;
  int outTopK = das::NN_DEFAULT_3PLY_TOPK;
  double outMargin = 0.10;
  int fhSwitchLines = 0;
  double statOutMargin = 0.10;
  int numThreads = 0;
  std::unordered_set<std::string> seenFlags;
};

int boardMaxHeight(const das::Board20 &b) noexcept {
  return (b.topNonEmptyRow < das::BOARD_ROWS) ? (das::BOARD_ROWS - b.topNonEmptyRow) : 0;
}

struct Full19Stats {
  double score = 0.0;
  int lines = 0;
  int pieces = 0;
  int tetrisLines = 0;
  int scoreAt140 = -1;
  int scoreAt220 = -1;
  bool reached140 = false;
  bool reached220 = false;
  bool reachedGoal = false;
  double sumMaxH = 0.0;
  uint64_t moves220_229 = 0;
  uint64_t hit220_229 = 0;

  // Verify-mode counters (closed-MDP live gameplay).
  uint64_t verifyInCoreMoves = 0;
  uint64_t verifyTb2Moves = 0;
  uint64_t verifyRolloutMoves = 0;
  uint64_t liveMacroExits = 0;
  uint64_t liveMacroReentries = 0;

  // Bench-mode counters (hybrid FH + scaled stationary NN).
  uint64_t benchDirectTbMoves = 0;
  uint64_t benchPly2FallbackMoves = 0;
  uint64_t benchAllOutMoves = 0;
  uint64_t benchPly3Moves = 0;

  void recordMove(uint8_t lc, int preMoveMaxH, bool hit220Core, int terminalLines) noexcept {
    if (lines >= 220 && lines < 230) {
      ++moves220_229;
      if (hit220Core) {
        ++hit220_229;
      }
    }
    if (lc > 0) {
      score += das::macro::full19ClearScore(lines, lc);
      lines += static_cast<int>(lc);
      if (lc == 4) {
        tetrisLines += 4;
      }
    }
    ++pieces;
    sumMaxH += static_cast<double>(preMoveMaxH);
    if (!reached140 && lines >= 140) {
      reached140 = true;
      scoreAt140 = static_cast<int>(std::llround(score));
    }
    if (!reached220 && lines >= 220) {
      reached220 = true;
      scoreAt220 = static_cast<int>(std::llround(score));
    }
    if (lines >= terminalLines) {
      reachedGoal = true;
    }
  }
};

void printFull19Summary(const char *tag, const std::vector<Full19Stats> &outcomes,
                        int terminalLines, double expectedEmptyVal, double wallSec,
                        bool showMacroStats, bool showPly3) {
  const size_t n = outcomes.size();
  if (n == 0) {
    return;
  }
  std::vector<double> scores(n);
  double sumScore = 0.0, sumSq = 0.0;
  double sumLines = 0.0, sumPieces = 0.0, sumMaxH = 0.0;
  uint64_t totLines = 0, totTetLines = 0;
  uint64_t totVCore = 0, totVTb2 = 0, totVRoll = 0;
  uint64_t totBDirect = 0, totBPly2 = 0, totBAllOut = 0, totBPly3 = 0;
  uint64_t totM220 = 0, totHit220 = 0;
  uint64_t totMacExits = 0, totMacRe = 0;
  int cnt140 = 0, cnt220 = 0, cntGoal = 0, cntMaxout = 0;
  double sumAt140 = 0.0, sumAt220 = 0.0, sumD220 = 0.0, sumD220Surv = 0.0;
  int cntSurv220 = 0;
  double sumKsEndLines = 0.0;

  for (size_t i = 0; i < n; ++i) {
    const auto &o = outcomes[i];
    scores[i] = o.score;
    sumScore += o.score;
    sumSq += o.score * o.score;
    sumLines += static_cast<double>(o.lines);
    sumPieces += static_cast<double>(o.pieces);
    sumMaxH += o.sumMaxH;
    totLines += static_cast<uint64_t>(o.lines);
    totTetLines += static_cast<uint64_t>(o.tetrisLines);
    totVCore += o.verifyInCoreMoves;
    totVTb2 += o.verifyTb2Moves;
    totVRoll += o.verifyRolloutMoves;
    totBDirect += o.benchDirectTbMoves;
    totBPly2 += o.benchPly2FallbackMoves;
    totBAllOut += o.benchAllOutMoves;
    totBPly3 += o.benchPly3Moves;
    totM220 += o.moves220_229;
    totHit220 += o.hit220_229;
    totMacExits += o.liveMacroExits;
    totMacRe += o.liveMacroReentries;
    if (o.reached140) {
      ++cnt140;
      sumAt140 += static_cast<double>(o.scoreAt140);
    }
    if (o.reached220) {
      ++cnt220;
      sumAt220 += static_cast<double>(o.scoreAt220);
      sumD220 += (o.score - static_cast<double>(o.scoreAt220));
      if (o.reachedGoal) {
        ++cntSurv220;
        sumD220Surv += (o.score - static_cast<double>(o.scoreAt220));
      }
    }
    if (o.reachedGoal) {
      ++cntGoal;
      sumKsEndLines += static_cast<double>(o.lines);
    }
    if (o.score >= 1000000.0) {
      ++cntMaxout;
    }
  }

  std::sort(scores.begin(), scores.end());
  const double mean = sumScore / static_cast<double>(n);
  const double var = (n > 1) ? std::max(0.0, (sumSq - static_cast<double>(n) * mean * mean)
                                                 / static_cast<double>(n - 1))
                             : 0.0;
  const double se = std::sqrt(var / static_cast<double>(n));
  const double med = (n % 2 == 1) ? scores[n / 2] : 0.5 * (scores[n / 2 - 1] + scores[n / 2]);
  const double p90 = scores[std::min(n - 1, static_cast<size_t>(std::floor(0.90 * (n - 1))))];
  const double maxS = scores.back();
  const double trt = (totLines > 0) ? (100.0 * static_cast<double>(totTetLines) / totLines) : 0.0;
  const uint64_t totMoves =
      showMacroStats ? (totVCore + totVTb2 + totVRoll) : (totBDirect + totBPly2 + totBAllOut);
  const double avgMaxH = (sumPieces > 0.0) ? (sumMaxH / sumPieces) : 0.0;

  printf("%s\n", tag);
  printf("  Score:      %.0f +/- %.0f | med=%.0f p90=%.0f max=%.0f\n", mean, se, med, p90, maxS);
  if (expectedEmptyVal > 0.0) {
    const double diff = mean - expectedEmptyVal;
    const double z = (se > 0.0) ? (std::abs(diff) / se) : 0.0;
    printf("  Vs E_FH(0): realized=%.0f vs E[V_FH(0, L=0)]=%.0f (diff=%+.0f, z=%.2f)\n", mean,
           expectedEmptyVal, diff, z);
  }
  printf("  Lines/TRT:  lines=%.2f pieces=%.1f | TRT=%.1f%% | avgMaxH=%.2f\n",
         sumLines / static_cast<double>(n), sumPieces / static_cast<double>(n), trt, avgMaxH);
  printf("  Rates:      trans(L>=140)=%.1f%% | goal(%dl)=%d/%zu (%.1f%%) | maxout(>=1M)=%.1f%% | "
         "scoreAt140=%.0f\n",
         100.0 * cnt140 / static_cast<double>(n), terminalLines, cntGoal, n,
         100.0 * cntGoal / static_cast<double>(n), 100.0 * cntMaxout / static_cast<double>(n),
         (cnt140 > 0) ? (sumAt140 / cnt140) : 0.0);
  printf("  Endgame:    surv220->%d=%d/%d (%.1f%%) | scoreAt220=%.0f | dScore(220->%d)=%+.0f "
         "(surv:%+.0f) | avgKsEndLines=%.2f | hit220-229=%.2f%%\n",
         terminalLines, cntSurv220, cnt220, (cnt220 > 0) ? (100.0 * cntSurv220 / cnt220) : 0.0,
         (cnt220 > 0) ? (sumAt220 / cnt220) : 0.0, terminalLines,
         (cnt220 > 0) ? (sumD220 / cnt220) : 0.0,
         (cntSurv220 > 0) ? (sumD220Surv / cntSurv220) : 0.0,
         (cntGoal > 0) ? (sumKsEndLines / cntGoal) : 0.0,
         (totM220 > 0) ? (100.0 * static_cast<double>(totHit220) / totM220) : 0.0);
  if (showMacroStats) {
    printf("  Moves:      inCore=%.1f%% tb2=%.1f%% rolloutExit=%.1f%% | macroExits=%.2f/g "
           "(liveReentry=%.2f%%)\n",
           totMoves > 0 ? 100.0 * totVCore / totMoves : 0.0,
           totMoves > 0 ? 100.0 * totVTb2 / totMoves : 0.0,
           totMoves > 0 ? 100.0 * totVRoll / totMoves : 0.0,
           static_cast<double>(totMacExits) / static_cast<double>(n),
           totMacExits > 0 ? 100.0 * totMacRe / totMacExits : 0.0);
  } else {
    printf("  TB Stats:   hit=%.2f%% | allOut=%.2f%%",
           totMoves > 0 ? 100.0 * totBDirect / totMoves : 0.0,
           totMoves > 0 ? 100.0 * totBAllOut / totMoves : 0.0);
    if (showPly3) {
      printf(" | ply3=%.2f%%", totMoves > 0 ? 100.0 * totBPly3 / totMoves : 0.0);
    }
    printf("\n");
  }
  printf("  Speed:      %.2fs total | %.1f mv/s | %.3f ms/mv (wall)\n", wallSec,
         wallSec > 0.0 ? static_cast<double>(totMoves) / wallSec : 0.0,
         totMoves > 0 ? (wallSec * 1000.0) / static_cast<double>(totMoves) : 0.0);
  fflush(stdout);
}

bool loadAndValidateRolloutLayers(const std::vector<std::string> &paths,
                                  const das::macro::MacroGraph &macroGraph,
                                  std::vector<das::macro::MacroRolloutLayer> &ownedOut,
                                  std::vector<const das::macro::MacroRolloutLayer *> &ptrsOut,
                                  std::string *errOut) {
  ownedOut.clear();
  ptrsOut.clear();
  ownedOut.resize(paths.size());
  ptrsOut.reserve(paths.size());
  std::unordered_set<uint64_t> seenSeeds;
  for (size_t i = 0; i < paths.size(); ++i) {
    if (!das::macro::loadMacroRollout(paths[i], ownedOut[i], errOut)) {
      return false;
    }
    if (!ownedOut[i].isComplete()) {
      if (errOut != nullptr) {
        *errOut = "Rollout layer is incomplete: " + paths[i];
      }
      return false;
    }
    if (ownedOut[i].header.graphHash64 != macroGraph.header.graphHash64
        || ownedOut[i].header.numMacroNodes != macroGraph.header.numMacroNodes
        || ownedOut[i].header.numCoreBoards != macroGraph.header.numCoreBoards) {
      if (errOut != nullptr) {
        *errOut = "Rollout layer does not match SRMAC002 graphHash64/counts: " + paths[i];
      }
      return false;
    }
    if (!seenSeeds.insert(ownedOut[i].header.passSeed).second) {
      if (errOut != nullptr) {
        *errOut = "Duplicate passSeed across --macro-rollouts: "
                  + std::to_string(ownedOut[i].header.passSeed);
      }
      return false;
    }
    if (i > 0) {
      if (!das::macro::validateRolloutLayerConsistency(ownedOut[0], ownedOut[i], errOut)) {
        return false;
      }
      if (ownedOut[0].header.discountMode != ownedOut[i].header.discountMode
          || std::abs(ownedOut[0].header.gamma - ownedOut[i].header.gamma) > 1e-12) {
        if (errOut != nullptr) {
          *errOut = "Mismatched gamma/discountMode across --macro-rollouts";
        }
        return false;
      }
    }
    ptrsOut.push_back(&ownedOut[i]);
  }
  return true;
}

bool validateStationaryNnRegime(const das::TinyDasNet &nn,
                                const das::macro::IndexedMacroFhTablebase &fhTb,
                                const char *flagName, std::string *errOut) {
  if (nn.isFiniteHorizon()
      || nn.inputSpeed != fhTb.inputSpeed()
      || nn.rngMode != fhTb.rngMode()
      || !das::nnLevelMatches(nn, 19)) {
    if (errOut != nullptr) {
      *errOut = std::string(flagName)
                + " regime mismatch with SRMFH001 (expected stationary L19 "
                + das::inputSpeedName(fhTb.inputSpeed())
                + " "
                + das::rngModeName(fhTb.rngMode())
                + ")";
    }
    return false;
  }
  return true;
}

bool requireAllowedFlags(const CliArgs &args, const std::unordered_set<std::string> &allowed) {
  for (const auto &f : args.seenFlags) {
    if (allowed.find(f) == allowed.end()) {
      fprintf(stderr, "Error: flag %s is not valid in --mode=%s\n", f.c_str(), args.mode.c_str());
      return false;
    }
  }
  return true;
}

// Graph-Exact FH Monte Carlo verifier (directly simulates the solved closed MDP from L = 0 using
// the exact same macro endpoints and terminal-crossing rules as solveMacroFh20).
struct GraphExactFhMcResult {
  double mean = 0.0;
  double se = 0.0;
  double z = 0.0;
  double meanSteps = 0.0;
  double meanMacroExits = 0.0;
  double reentryRate = 0.0;
  double wallSec = 0.0;
};

GraphExactFhMcResult
evaluateMacroFhGraphMC20(const das::macro::IndexedMacroFhTablebase &fhTb,
                         const das::macro::MacroGraph &macroGraph,
                         const std::vector<const das::macro::MacroRolloutLayer *> &layers,
                         int numGames, uint64_t seed, int numThreads) {
  GraphExactFhMcResult res{};
  if (numGames <= 0) {
    return res;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const int threads = std::max(1, std::min(numThreads, numGames));
  const int gravity = das::getGravity20(static_cast<int>(fhTb.header().level));
  const das::InputSpeed speed = fhTb.inputSpeed();
  const das::RngMode rngMode = fhTb.rngMode();
  const int terminalLines = fhTb.terminalLines();
  const bool allOutOnly = (fhTb.header().allOutOnly != 0U);
  const double macroMarginTeq = fhTb.header().macroMarginTeq;
  const auto transProb = das::detail::buildTransitionProbMatrix(rngMode);
  const auto tbPow = das::macro::makePerPieceTiebreakPowers();

  const uint32_t emptyId = fhTb.index().findFiltered(das::EMPTY_BOARD_KEY);
  if (emptyId == das::INVALID_BOARD_ID) {
    return res;
  }

  std::vector<double> gameVals(static_cast<size_t>(numGames), 0.0);
  std::vector<uint64_t> gameSteps(static_cast<size_t>(numGames), 0ULL);
  std::vector<uint64_t> gameMacroExits(static_cast<size_t>(numGames), 0ULL);
  std::vector<uint64_t> gameMacroRe(static_cast<size_t>(numGames), 0ULL);

  std::atomic<int> nextG{0};
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(threads));
  for (int t = 0; t < threads; ++t) {
    workers.emplace_back([&]() {
      das::PlacementList pl1, pl2;
      for (;;) {
        const int g = nextG.fetch_add(1, std::memory_order_relaxed);
        if (g >= numGames) {
          break;
        }
        das::Rng rng(seed + static_cast<uint64_t>(g) * 1009ULL);
        uint32_t curId = emptyId;
        int curP = rng.sampleOpeningPiece(rngMode);
        int nextP = rng.sampleNextPiece(rngMode, curP);
        int lines = 0;
        double totalScore = 0.0;
        double tiebreakAcc = 1.0;
        uint64_t steps = 0, mExits = 0, mRe = 0;

        for (int iter = 0; iter < 5000 && lines < terminalLines; ++iter) {
          const das::Board20 b = das::Board20::fromKey(fhTb.keys()[curId]);
          const auto ch = das::macro::chooseClosedMdpFhCoreAction20(
              curId, b, curP, nextP, lines, gravity, speed, fhTb, macroGraph, layers, transProb,
              tbPow, allOutOnly, macroMarginTeq, pl1, pl2);
          if (ch.kind == das::macro::ClosedMdpFhCoreChoice::Kind::None) {
            break;
          }
          if (ch.kind == das::macro::ClosedMdpFhCoreChoice::Kind::Ply1) {
            totalScore += tiebreakAcc * das::macro::full19ClearScore(lines, ch.lc1);
            lines += static_cast<int>(ch.lc1);
            tiebreakAcc *= das::PER_LINE_STEP_TIEBREAK;
            ++steps;
            if (lines >= terminalLines || ch.coreChildId == das::INVALID_BOARD_ID) {
              break;
            }
            curId = ch.coreChildId;
            curP = nextP;
            nextP = rng.sampleNextPiece(rngMode, curP);
          } else if (ch.kind == das::macro::ClosedMdpFhCoreChoice::Kind::Tb2) {
            totalScore += tiebreakAcc * das::macro::full19ClearScore(lines, ch.lc1);
            lines += static_cast<int>(ch.lc1);
            tiebreakAcc *= das::PER_LINE_STEP_TIEBREAK;
            ++steps;
            if (lines >= terminalLines) {
              break;
            }
            totalScore += tiebreakAcc * das::macro::full19ClearScore(lines, ch.lc2);
            lines += static_cast<int>(ch.lc2);
            tiebreakAcc *= das::PER_LINE_STEP_TIEBREAK;
            ++steps;
            if (lines >= terminalLines || ch.coreChildId == das::INVALID_BOARD_ID) {
              break;
            }
            curId = ch.coreChildId;
            curP = rng.sampleNextPiece(rngMode, nextP);
            nextP = rng.sampleNextPiece(rngMode, curP);
          } else {
            totalScore += tiebreakAcc * das::macro::full19ClearScore(lines, ch.lc1);
            lines += static_cast<int>(ch.lc1);
            tiebreakAcc *= das::PER_LINE_STEP_TIEBREAK;
            ++steps;
            if (lines >= terminalLines) {
              break;
            }
            totalScore += tiebreakAcc * das::macro::full19ClearScore(lines, ch.lc2);
            lines += static_cast<int>(ch.lc2);
            tiebreakAcc *= das::PER_LINE_STEP_TIEBREAK;
            ++steps;
            if (lines >= terminalLines) {
              break;
            }
            ++mExits;
            const int n2 = rng.sampleNextPiece(rngMode, nextP);
            const size_t k = static_cast<size_t>(rng.nextU64() % layers.size());
            const auto &ep = layers[k]->at(ch.macroId, n2);
            const int dLines = static_cast<int>(ep.dLines());
            const int dPieces = static_cast<int>(ep.dPieces());
            const int lvlStart = das::macro::full19LevelAtLines(lines);
            const double rawBasePts =
                static_cast<double>(ep.rawNormReward60) * 20.0 * static_cast<double>(lvlStart + 1);
            if (lines + dLines >= terminalLines) {
              if (dLines > 0) {
                const int rem = terminalLines - lines;
                totalScore += tiebreakAcc
                              * rawBasePts
                              * (static_cast<double>(rem) / static_cast<double>(dLines));
              }
              break;
            }
            totalScore += tiebreakAcc * rawBasePts;
            lines += dLines;
            const double tb = (dPieces < 128) ? tbPow[static_cast<size_t>(dPieces)] : tbPow.back();
            tiebreakAcc *= tb;
            steps += static_cast<uint64_t>(dPieces);
            if (!ep.isReentered()) {
              break;
            }
            ++mRe;
            curId = ep.reentryBoardId;
            curP = ep.reentryCurPiece();
            nextP = rng.sampleNextPiece(rngMode, curP);
          }
        }
        gameVals[static_cast<size_t>(g)] = totalScore;
        gameSteps[static_cast<size_t>(g)] = steps;
        gameMacroExits[static_cast<size_t>(g)] = mExits;
        gameMacroRe[static_cast<size_t>(g)] = mRe;
      }
    });
  }
  for (auto &w : workers) {
    w.join();
  }

  double sum = 0.0, sumSq = 0.0;
  uint64_t totSteps = 0, totExits = 0, totRe = 0;
  for (int g = 0; g < numGames; ++g) {
    const double v = gameVals[static_cast<size_t>(g)];
    sum += v;
    sumSq += v * v;
    totSteps += gameSteps[static_cast<size_t>(g)];
    totExits += gameMacroExits[static_cast<size_t>(g)];
    totRe += gameMacroRe[static_cast<size_t>(g)];
  }
  res.mean = sum / static_cast<double>(numGames);
  const double var =
      (numGames > 1) ? std::max(0.0, (sumSq - static_cast<double>(numGames) * res.mean * res.mean)
                                         / static_cast<double>(numGames - 1))
                     : 0.0;
  res.se = std::sqrt(var / static_cast<double>(numGames));
  const double e0 = fhTb.emptyBoardValue(0);
  res.z = (res.se > 0.0) ? (std::abs(res.mean - e0) / res.se) : 0.0;
  res.meanSteps = static_cast<double>(totSteps) / static_cast<double>(numGames);
  res.meanMacroExits = static_cast<double>(totExits) / static_cast<double>(numGames);
  res.reentryRate = (totExits > 0) ? (100.0 * static_cast<double>(totRe) / totExits) : 100.0;
  res.wallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

int runSolveMode(const CliArgs &args) {
  if (!requireAllowedFlags(args, {"--mode", "--states", "--macro-graph", "--macro-rollouts",
                                  "--out", "--macro-allout-only", "--macro-margin-teq",
                                  "--terminal-lines", "--slice-tol", "--mc-games", "--threads"})) {
    return 1;
  }
  if (args.statesPath.empty()
      || args.macroGraphPath.empty()
      || args.macroRolloutPaths.empty()
      || args.outPath.empty()) {
    fprintf(stderr, "Error: --states, --macro-graph, --macro-rollouts, and --out are required for "
                    "--mode=solve\n");
    return 1;
  }

  std::string err;
  std::vector<das::BoardKey> coreKeys;
  if (!das::loadInputBoardKeysAnyFormat(args.statesPath, coreKeys, &err)) {
    fprintf(stderr, "Error loading --states: %s\n", err.c_str());
    return 1;
  }

  // Fail-fast header validation before loading large macroGraph / rollout layer payloads so peak
  // RAM during buildCoreTransitionGraph20 stays minimal.
  das::macro::MacroGraphHeader gHdr{};
  if (!das::macro::peekMacroGraphHeader(args.macroGraphPath, gHdr, &err)) {
    fprintf(stderr, "Error inspecting --macro-graph: %s\n", err.c_str());
    return 1;
  }
  const uint64_t coreHash = das::macro::computeCoreKeysHash64(coreKeys);
  if (coreKeys.size() != gHdr.numCoreBoards || coreHash != gHdr.coreStateHash64) {
    fprintf(stderr, "Error: --states does not match SRMAC002 coreStateHash64/numCoreBoards\n");
    return 1;
  }
  if (gHdr.level != 19U) {
    fprintf(stderr, "Error: SRMAC002 level (%u) must be 19 for full19 FH solve\n",
            static_cast<unsigned>(gHdr.level));
    return 1;
  }
  if (gHdr.inputSpeed > static_cast<uint32_t>(das::InputSpeed::Hz30)
      || gHdr.rngMode > static_cast<uint32_t>(das::RngMode::Nes)) {
    fprintf(stderr, "Error: invalid inputSpeed/rngMode in SRMAC002 header\n");
    return 1;
  }
  if (!args.allOutOnly && (gHdr.flags & das::macro::MACRO_GRAPH_FLAG_DUAL_OPT2) == 0U) {
    fprintf(stderr, "Error: --macro-allout-only=0 requires SRMAC002 with Opt2 edges "
                    "(MACRO_GRAPH_FLAG_DUAL_OPT2)\n");
    return 1;
  }
  {
    std::unordered_set<uint64_t> seenSeeds;
    das::macro::MacroRolloutHeader refHdr{};
    for (size_t i = 0; i < args.macroRolloutPaths.size(); ++i) {
      das::macro::MacroRolloutHeader rHdr{};
      if (!das::macro::peekMacroRolloutHeader(args.macroRolloutPaths[i], rHdr, &err)) {
        fprintf(stderr, "Error inspecting rollout layer: %s\n", err.c_str());
        return 1;
      }
      if ((rHdr.flags & das::macro::MACRO_ROLLOUT_FLAG_COMPLETE) == 0U
          || rHdr.completedNodes != rHdr.numMacroNodes) {
        fprintf(stderr, "Error: rollout layer %s is incomplete\n",
                args.macroRolloutPaths[i].c_str());
        return 1;
      }
      if (rHdr.graphHash64 != gHdr.graphHash64 || rHdr.numMacroNodes != gHdr.numMacroNodes) {
        fprintf(stderr, "Error: rollout layer %s does not match SRMAC002 graphHash64\n",
                args.macroRolloutPaths[i].c_str());
        return 1;
      }
      if (!seenSeeds.insert(rHdr.passSeed).second) {
        fprintf(stderr, "Error: duplicate passSeed %llu across --macro-rollouts\n",
                static_cast<unsigned long long>(rHdr.passSeed));
        return 1;
      }
      if (i == 0) {
        refHdr = rHdr;
      } else if (refHdr.hMax != rHdr.hMax
                 || refHdr.beamWidth != rHdr.beamWidth
                 || refHdr.crisisBeam != rHdr.crisisBeam
                 || refHdr.crisisMinH != rHdr.crisisMinH
                 || ((refHdr.flags & das::macro::MACRO_ROLLOUT_FLAG_FORCE_SNAP)
                     != (rHdr.flags & das::macro::MACRO_ROLLOUT_FLAG_FORCE_SNAP))
                 || refHdr.guideNnHash64 != rHdr.guideNnHash64
                 || refHdr.discountMode != rHdr.discountMode
                 || std::abs(refHdr.gamma - rHdr.gamma) > 1e-12) {
        fprintf(stderr, "Error: mismatched rollout policy/gamma across --macro-rollouts\n");
        return 1;
      }
    }
  }

  const das::InputSpeed speed = static_cast<das::InputSpeed>(gHdr.inputSpeed);
  const das::RngMode rngMode = static_cast<das::RngMode>(gHdr.rngMode);

  printf("Solving Closed-MDP FH (SRMFH001): core=%zu speed=%s rng=%s L=%d->0 mode=%s "
         "marginTeq=%.4f layers=%zu(M=%zu) threads=%d\n",
         coreKeys.size(), das::inputSpeedName(speed), das::rngModeName(rngMode),
         args.terminalLines - 1, args.allOutOnly ? "Opt1(allOut)" : "Opt2(TB-comp)",
         args.macroMarginTeq, args.macroRolloutPaths.size(),
         args.macroRolloutPaths.size() * das::NUM_PIECES, args.numThreads);
  fflush(stdout);

  das::macro::CoreTransitionGraph20 coreGraph;
  {
    das::FlatBoardIndex coreIndex;
    if (!coreIndex.build(coreKeys, &err, /*buildBloom=*/true)) {
      fprintf(stderr, "Error building FlatBoardIndex: %s\n", err.c_str());
      return 1;
    }
    if (!das::macro::buildCoreTransitionGraph20(coreKeys, coreIndex, das::GRAVITY_L19, speed,
                                                args.numThreads, coreGraph, &err,
                                                /*verbose=*/true)) {
      fprintf(stderr, "Error building core transition graph: %s\n", err.c_str());
      return 1;
    }
  } // coreIndex freed before loading macroGraph + rollout layers.

  das::macro::MacroGraph macroGraph;
  if (!das::macro::loadMacroGraph(args.macroGraphPath, macroGraph, &err)) {
    fprintf(stderr, "Error loading --macro-graph: %s\n", err.c_str());
    return 1;
  }
  macroGraph.releaseMacroBoards();

  std::vector<das::macro::MacroRolloutLayer> ownedLayers;
  std::vector<const das::macro::MacroRolloutLayer *> layerPtrs;
  if (!loadAndValidateRolloutLayers(args.macroRolloutPaths, macroGraph, ownedLayers, layerPtrs,
                                    &err)) {
    fprintf(stderr, "Error loading --macro-rollouts: %s\n", err.c_str());
    return 1;
  }

  das::macro::MacroFhSolveConfig scfg{};
  scfg.level = 19;
  scfg.terminalLines = args.terminalLines;
  scfg.inputSpeed = speed;
  scfg.rngMode = rngMode;
  scfg.allOutOnly = args.allOutOnly;
  scfg.macroMarginTeq = args.macroMarginTeq;
  scfg.sliceTolPts = args.sliceTolPts;
  scfg.numThreads = args.numThreads;
  scfg.verbose = true;

  // Stream quantized slices directly to atomic temp file -> zero full-TB payload heap RAM.
  const auto sRes =
      das::macro::solveMacroFh20(coreKeys, coreGraph, macroGraph, layerPtrs, scfg, args.outPath);
  if (!sRes.ok) {
    fprintf(stderr, "Error solving FH Closed-MDP: %s\n", sRes.error.c_str());
    return 1;
  }

  // Release coreGraph and coreKeys before reopening mmap'd SRMFH001 for Graph-Exact FH MC.
  coreGraph = das::macro::CoreTransitionGraph20{};
  std::vector<das::BoardKey>().swap(coreKeys);

  printf("DONE solve_macro_fh_20row -> %s\n", args.outPath.c_str());
  printf("  E[V_FH(0, L=0)] = %.1f | E[V_FH(0, L=140)] = %.1f | E[V_FH(0, L=220)] = %.1f | "
         "solveSec = %.1fs\n",
         sRes.slicesMeta[0].emptyBoardValue,
         (args.terminalLines > 140) ? sRes.slicesMeta[140].emptyBoardValue : 0.0,
         (args.terminalLines > 220) ? sRes.slicesMeta[220].emptyBoardValue : 0.0, sRes.solveSec);
  fflush(stdout);

  if (args.mcGames > 0) {
    das::macro::IndexedMacroFhTablebase verifyTb;
    if (!verifyTb.open(args.outPath, &err, /*buildBloom=*/true)) {
      fprintf(stderr, "Error reopening SRMFH001 for Graph-Exact MC: %s\n", err.c_str());
      return 1;
    }
    const auto mc = evaluateMacroFhGraphMC20(verifyTb, macroGraph, layerPtrs, args.mcGames,
                                             90000000ULL, args.numThreads);
    printf("  Graph-Exact FH MC (%d games): mean=%.0f +/- %.0f | E[V_FH(0,0)]=%.0f | z=%.2f | "
           "steps=%.1f | macroExits=%.2f/g (re=%.2f%%) | %.1fs\n",
           args.mcGames, mc.mean, mc.se, verifyTb.emptyBoardValue(0), mc.z, mc.meanSteps,
           mc.meanMacroExits, mc.reentryRate, mc.wallSec);
    fflush(stdout);
    // With m == 0.0, Graph-Exact MC must match E[V_FH(0, 0)] tightly (z <= 3.5).
    if (args.macroMarginTeq == 0.0 && mc.z > 3.5) {
      fprintf(stderr, "ERROR: Graph-Exact FH MC z=%.2f > 3.5 on m=0.0 (saved %s for inspection)\n",
              mc.z, args.outPath.c_str());
      return 2;
    }
  }
  return 0;
}

int runVerifyMode(const CliArgs &args) {
  if (!requireAllowedFlags(args, {"--mode", "--fh-tb", "--macro-graph", "--macro-rollouts",
                                  "--guide-nn", "--games", "--seed", "--threads"})) {
    return 1;
  }
  if (args.fhTbPath.empty()
      || args.macroGraphPath.empty()
      || args.macroRolloutPaths.empty()
      || args.guideNnPath.empty()) {
    fprintf(stderr,
            "Error: --fh-tb, --macro-graph, --macro-rollouts, and --guide-nn are required for "
            "--mode=verify\n");
    return 1;
  }

  std::string err;
  das::macro::IndexedMacroFhTablebase fhTb;
  if (!fhTb.open(args.fhTbPath, &err, /*buildBloom=*/true)) {
    fprintf(stderr, "Error loading --fh-tb: %s\n", err.c_str());
    return 1;
  }
  das::macro::MacroGraph macroGraph;
  if (!das::macro::loadMacroGraph(args.macroGraphPath, macroGraph, &err)) {
    fprintf(stderr, "Error loading --macro-graph: %s\n", err.c_str());
    return 1;
  }
  if (macroGraph.header.graphHash64 != fhTb.header().graphHash64
      || macroGraph.header.coreStateHash64 != fhTb.header().coreStateHash64) {
    fprintf(stderr, "Error: --macro-graph does not match SRMFH001 graph/core hashes\n");
    return 1;
  }

  std::vector<das::macro::MacroRolloutLayer> ownedLayers;
  std::vector<const das::macro::MacroRolloutLayer *> layerPtrs;
  if (!loadAndValidateRolloutLayers(args.macroRolloutPaths, macroGraph, ownedLayers, layerPtrs,
                                    &err)) {
    fprintf(stderr, "Error loading --macro-rollouts: %s\n", err.c_str());
    return 1;
  }
  if (das::macro::computeRolloutLayersHash64(layerPtrs) != fhTb.header().rolloutsHash64) {
    fprintf(stderr, "Error: --macro-rollouts do not match SRMFH001 rolloutsHash64\n");
    return 1;
  }

  const uint64_t guideNnHash = das::macro::computeFileHash64(args.guideNnPath, &err);
  if (guideNnHash == 0ULL) {
    fprintf(stderr, "Error hashing --guide-nn: %s\n", err.c_str());
    return 1;
  }
  if (guideNnHash != ownedLayers[0].header.guideNnHash64) {
    fprintf(stderr, "Error: --guide-nn file hash does not match SRMRO002 guideNnHash64\n");
    return 1;
  }

  das::TinyDasNet guideNn;
  if (!guideNn.loadForMode(args.guideNnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error loading --guide-nn: %s\n", err.c_str());
    return 1;
  }
  if (!validateStationaryNnRegime(guideNn, fhTb, "--guide-nn", &err)) {
    fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }

  const auto &lHdr = ownedLayers[0].header;
  const das::macro::MacroRolloutPolicy rolloutPolicy = ownedLayers[0].policy();
  const das::StepDiscountTable20 rolloutDisc =
      das::StepDiscountTable20::make(lHdr.gamma, static_cast<das::DiscountMode>(lHdr.discountMode));

  const int gravity = das::GRAVITY_L19;
  const das::InputSpeed speed = fhTb.inputSpeed();
  const das::RngMode rngMode = fhTb.rngMode();
  const int terminalLines = fhTb.terminalLines();
  const bool allOutOnly = (fhTb.header().allOutOnly != 0U);
  const double macroMarginTeq = fhTb.header().macroMarginTeq;
  const auto transProb = das::detail::buildTransitionProbMatrix(rngMode);
  const auto tbPow = das::macro::makePerPieceTiebreakPowers();

  const auto t0 = std::chrono::steady_clock::now();
  std::vector<Full19Stats> outcomes(static_cast<size_t>(args.games));
  std::atomic<int> nextG{0};
  const int poolThreads = std::max(1, std::min(args.numThreads, args.games));
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(poolThreads));

  for (int t = 0; t < poolThreads; ++t) {
    workers.emplace_back([&]() {
      das::macro::Beam3RolloutScratch sc;
      das::PlacementList pl1, pl2;
      for (;;) {
        const int g = nextG.fetch_add(1, std::memory_order_relaxed);
        if (g >= args.games) {
          break;
        }
        das::Rng rng(args.seed + static_cast<uint64_t>(g) * 1009ULL);
        das::Board20 board = das::Board20::empty();
        int curP = rng.sampleOpeningPiece(rngMode);
        int nextP = rng.sampleNextPiece(rngMode, curP);
        Full19Stats st{};
        bool inRollout = false;

        for (int step = 0; step < 4000 && st.lines < terminalLines; ++step) {
          uint32_t curCoreId = das::INVALID_BOARD_ID;
          if (!inRollout && board.numHoles <= das::KEY_MAX_HOLES) {
            das::BoardKey ck{};
            if (das::encodeBoardKey(board.rows(), ck, static_cast<int>(board.topNonEmptyRow))) {
              curCoreId = fhTb.index().findFiltered(ck);
            }
          }

          if (curCoreId != das::INVALID_BOARD_ID) {
            const auto ch = das::macro::chooseClosedMdpFhCoreAction20(
                curCoreId, board, curP, nextP, st.lines, gravity, speed, fhTb, macroGraph,
                layerPtrs, transProb, tbPow, allOutOnly, macroMarginTeq, pl1, pl2);
            if (ch.kind == das::macro::ClosedMdpFhCoreChoice::Kind::None) {
              break;
            }
            if (ch.kind == das::macro::ClosedMdpFhCoreChoice::Kind::Ply1) {
              ++st.verifyInCoreMoves;
              st.recordMove(ch.lc1, boardMaxHeight(board), true, terminalLines);
              if (st.lines >= terminalLines || ch.coreChildId == das::INVALID_BOARD_ID) {
                break;
              }
              board = das::Board20::fromKey(fhTb.keys()[ch.coreChildId]);
              curP = nextP;
              nextP = rng.sampleNextPiece(rngMode, curP);
              continue;
            }
            if (ch.kind == das::macro::ClosedMdpFhCoreChoice::Kind::Tb2) {
              ++st.verifyTb2Moves;
              st.recordMove(ch.lc1, boardMaxHeight(board), false, terminalLines);
              if (st.lines >= terminalLines) {
                break;
              }
              ++st.verifyInCoreMoves;
              st.recordMove(ch.lc2, boardMaxHeight(board), ch.coreChildId != das::INVALID_BOARD_ID,
                            terminalLines);
              if (st.lines >= terminalLines || ch.coreChildId == das::INVALID_BOARD_ID) {
                break;
              }
              board = das::Board20::fromKey(fhTb.keys()[ch.coreChildId]);
              curP = rng.sampleNextPiece(rngMode, nextP);
              nextP = rng.sampleNextPiece(rngMode, curP);
              continue;
            }
            // Macro exit: apply exact 2-piece rewards and jump directly to stored lossless b''.
            ++st.liveMacroExits;
            ++st.verifyRolloutMoves;
            st.recordMove(ch.lc1, boardMaxHeight(board), false, terminalLines);
            if (st.lines >= terminalLines) {
              break;
            }
            uint16_t b2Rows[das::BOARD_ROWS];
            das::decodeRawBoard25(macroGraph.macroBoards[ch.macroId], b2Rows);
            board = das::Board20::fromRows(b2Rows);
            ++st.verifyRolloutMoves;
            st.recordMove(ch.lc2, boardMaxHeight(board), false, terminalLines);
            if (st.lines >= terminalLines) {
              break;
            }
            inRollout = true;
            curP = rng.sampleNextPiece(rngMode, nextP);
            nextP = rng.sampleNextPiece(rngMode, curP);
            continue;
          }

          // Live rollout step using exact shared pickMacroRolloutStep (ZERO NN value vs TB!).
          const int preH = boardMaxHeight(board);
          const auto mv =
              das::macro::pickMacroRolloutStep(board, curP, nextP, fhTb.index(), guideNn, gravity,
                                               speed, rngMode, rolloutDisc, rolloutPolicy, sc);
          if (mv.chosenIdx < 0) {
            break;
          }
          ++st.verifyRolloutMoves;
          board = das::Board20::fromRows(sc.rows1[static_cast<size_t>(mv.chosenIdx)]);
          const bool reentered = (mv.coreChildId != das::INVALID_BOARD_ID);
          st.recordMove(mv.lc, preH, reentered, terminalLines);
          if (reentered && inRollout) {
            ++st.liveMacroReentries;
            inRollout = false;
          }
          curP = nextP;
          nextP = rng.sampleNextPiece(rngMode, curP);
        }
        outcomes[static_cast<size_t>(g)] = st;
      }
    });
  }
  for (auto &w : workers) {
    w.join();
  }
  const double wallSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  char tag[256];
  std::snprintf(tag, sizeof(tag),
                "LIVE_CLOSED_FH_FULL19 (%dg, seed=%llu, opt=%s, mTeq=%.3f, layers=%zu, beam=%u)",
                args.games, static_cast<unsigned long long>(args.seed),
                allOutOnly ? "Opt1" : "Opt2", macroMarginTeq, layerPtrs.size(),
                static_cast<unsigned>(lHdr.beamWidth));
  printFull19Summary(tag, outcomes, terminalLines, fhTb.emptyBoardValue(0), wallSec,
                     /*showMacroStats=*/true, /*showPly3=*/false);
  return 0;
}

int runBenchMode(const CliArgs &args) {
  if (!requireAllowedFlags(args,
                           {"--mode", "--fh-tb", "--nn", "--out-ply", "--out-topk", "--out-margin",
                            "--stat-tb", "--fh-switch-lines", "--stat-out-margin", "--games",
                            "--seed", "--dump-games", "--threads"})) {
    return 1;
  }
  if (args.fhTbPath.empty() || args.nnPath.empty()) {
    fprintf(stderr, "Error: --fh-tb and --nn are required for --mode=bench\n");
    return 1;
  }
  if ((args.fhSwitchLines > 0) != !args.statTbPath.empty()) {
    fprintf(stderr, "Error: --stat-tb and --fh-switch-lines (> 0) must be provided together\n");
    return 1;
  }
  if (args.seenFlags.count("--stat-out-margin") != 0U && args.statTbPath.empty()) {
    fprintf(stderr, "Error: --stat-out-margin requires --stat-tb and --fh-switch-lines\n");
    return 1;
  }

  std::string err;
  das::macro::IndexedMacroFhTablebase fhTb;
  if (!fhTb.open(args.fhTbPath, &err, /*buildBloom=*/true)) {
    fprintf(stderr, "Error loading --fh-tb: %s\n", err.c_str());
    return 1;
  }
  if (args.fhSwitchLines >= fhTb.terminalLines()) {
    fprintf(stderr, "Error: --fh-switch-lines (%d) must be < terminalLines (%d)\n",
            args.fhSwitchLines, fhTb.terminalLines());
    return 1;
  }
  das::TinyDasNet nn;
  if (!nn.loadForMode(args.nnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
    return 1;
  }
  if (!validateStationaryNnRegime(nn, fhTb, "--nn", &err)) {
    fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }

  das::IndexedDasTablebase statTb;
  double statGamma = 0.975;
  das::DiscountMode statDiscMode = das::DiscountMode::PerLine;
  const bool useStatPrefix = !args.statTbPath.empty();
  if (useStatPrefix) {
    das::MappedDasTablebase mapped;
    if (!mapped.open(args.statTbPath, &err)) {
      fprintf(stderr, "Error loading --stat-tb: %s\n", err.c_str());
      return 1;
    }
    if (mapped.level() != 19
        || mapped.inputSpeed() != fhTb.inputSpeed()
        || mapped.rngMode() != fhTb.rngMode()) {
      fprintf(stderr, "Error: --stat-tb regime mismatch with SRMFH001\n");
      return 1;
    }
    statGamma = mapped.gamma();
    statDiscMode = mapped.discountMode();
    mapped.adviseSequential();
    if (!statTb.buildFromMapped(mapped, &err)) {
      fprintf(stderr, "Error indexing --stat-tb: %s\n", err.c_str());
      return 1;
    }
    mapped.adviseDontNeed();
  }
  const das::NnSearchConfig20 statOutCfg =
      (args.outPly >= 3) ? das::NnSearchConfig20::ply3(args.outTopK, das::OutPly3Trigger::AllOut)
                         : das::NnSearchConfig20::ply2();

  const auto scales = das::macro::FhHybridScaleTable::build(fhTb, nn);
  const int gravity = das::GRAVITY_L19;
  const das::InputSpeed speed = fhTb.inputSpeed();
  const das::RngMode rngMode = fhTb.rngMode();
  const int terminalLines = fhTb.terminalLines();

  const auto t0 = std::chrono::steady_clock::now();
  std::vector<Full19Stats> outcomes(static_cast<size_t>(args.games));
  std::atomic<int> nextG{0};
  const int poolThreads = std::max(1, std::min(args.numThreads, args.games));
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(poolThreads));

  for (int t = 0; t < poolThreads; ++t) {
    workers.emplace_back([&]() {
      das::macro::MacroNnCache nnCache;
      for (;;) {
        const int g = nextG.fetch_add(1, std::memory_order_relaxed);
        if (g >= args.games) {
          break;
        }
        das::Rng rng(args.seed + static_cast<uint64_t>(g) * 1009ULL);
        das::Board20 board = das::Board20::empty();
        int curP = rng.sampleOpeningPiece(rngMode);
        int nextP = rng.sampleNextPiece(rngMode, curP);
        Full19Stats st{};

        auto applyChoice = [&](const auto &ch, int preH) {
          if (ch.chosenInTb) {
            ++st.benchDirectTbMoves;
          } else if (ch.usedAllOutFallback) {
            ++st.benchAllOutMoves;
          } else {
            ++st.benchPly2FallbackMoves;
          }
          if (ch.usedPly3) {
            ++st.benchPly3Moves;
          }
          st.recordMove(ch.linesCleared, preH, ch.chosenInTb, terminalLines);
          board = das::Board20::fromRows(ch.afterRows);
        };

        for (int step = 0; step < 4000 && st.lines < terminalLines; ++step) {
          const int preH = boardMaxHeight(board);
          if (useStatPrefix && st.lines < args.fhSwitchLines) {
            const auto ch = das::chooseHybridMove20(board, curP, nextP, gravity, statGamma, &statTb,
                                                    &nn, args.statOutMargin, rngMode, statOutCfg,
                                                    statDiscMode, speed);
            if (!ch.found) {
              break;
            }
            applyChoice(ch, preH);
          } else {
            const auto ch = das::macro::chooseHybridFhMove20(
                board, curP, nextP, st.lines, gravity, fhTb, nn, scales, args.outMargin, rngMode,
                args.outPly, args.outTopK, speed, &nnCache);
            if (!ch.found) {
              break;
            }
            applyChoice(ch, preH);
          }
          if (st.lines >= terminalLines) {
            break;
          }
          curP = nextP;
          nextP = rng.sampleNextPiece(rngMode, curP);
        }
        outcomes[static_cast<size_t>(g)] = st;
      }
    });
  }
  for (auto &w : workers) {
    w.join();
  }
  const double wallSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  char tag[320];
  if (useStatPrefix) {
    if (args.outPly >= 3) {
      std::snprintf(tag, sizeof(tag),
                    "BENCH_STITCHED mode=full19 speed=%s games=%d seed=%llu rng=%s goal=%d sw=%d "
                    "statM=%.2f fhM=%.2f ply=3[allout,k=%d] threads=%d",
                    das::inputSpeedName(speed), args.games,
                    static_cast<unsigned long long>(args.seed), das::rngModeName(rngMode),
                    terminalLines, args.fhSwitchLines, args.statOutMargin, args.outMargin,
                    args.outTopK, args.numThreads);
    } else {
      std::snprintf(tag, sizeof(tag),
                    "BENCH_STITCHED mode=full19 speed=%s games=%d seed=%llu rng=%s goal=%d sw=%d "
                    "statM=%.2f fhM=%.2f ply=2 threads=%d",
                    das::inputSpeedName(speed), args.games,
                    static_cast<unsigned long long>(args.seed), das::rngModeName(rngMode),
                    terminalLines, args.fhSwitchLines, args.statOutMargin, args.outMargin,
                    args.numThreads);
    }
  } else if (args.outPly >= 3) {
    std::snprintf(tag, sizeof(tag),
                  "BENCH_FH mode=full19 speed=%s games=%d seed=%llu rng=%s goal=%d m=%.2f "
                  "ply=3[allout,k=%d] fh_tb=SRMFH001 threads=%d",
                  das::inputSpeedName(speed), args.games,
                  static_cast<unsigned long long>(args.seed), das::rngModeName(rngMode),
                  terminalLines, args.outMargin, args.outTopK, args.numThreads);
  } else {
    std::snprintf(tag, sizeof(tag),
                  "BENCH_FH mode=full19 speed=%s games=%d seed=%llu rng=%s goal=%d m=%.2f "
                  "ply=2 fh_tb=SRMFH001 threads=%d",
                  das::inputSpeedName(speed), args.games,
                  static_cast<unsigned long long>(args.seed), das::rngModeName(rngMode),
                  terminalLines, args.outMargin, args.numThreads);
  }
  printFull19Summary(tag, outcomes, terminalLines, 0.0, wallSec, /*showMacroStats=*/false,
                     /*showPly3=*/(args.outPly >= 3));

  if (!args.dumpGamesPath.empty()) {
    const bool ok = das::detail::writeFileAtomically(
        args.dumpGamesPath,
        [&](std::ofstream &out, const std::string &tmpPath, std::string *wErr) {
          out << "game\tscore\tlines\tpieces\ttrt\tscoreAt140\tscoreAt220\tgoal\n";
          for (int g = 0; g < args.games; ++g) {
            const auto &o = outcomes[static_cast<size_t>(g)];
            const double trt = (o.lines > 0) ? (100.0 * o.tetrisLines / o.lines) : 0.0;
            out
                << g
                << '\t'
                << static_cast<long long>(std::llround(o.score))
                << '\t'
                << o.lines
                << '\t'
                << o.pieces
                << '\t'
                << trt
                << '\t'
                << o.scoreAt140
                << '\t'
                << o.scoreAt220
                << '\t'
                << (o.reachedGoal ? 1 : 0)
                << '\n';
          }
          if (!out.good()) {
            if (wErr != nullptr) {
              *wErr = "Write error saving --dump-games TSV: " + tmpPath;
            }
            return false;
          }
          return true;
        },
        "dump-games TSV", &err);
    if (!ok) {
      fprintf(stderr, "Error writing --dump-games: %s\n", err.c_str());
      return 1;
    }
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  CliArgs args{};

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    std::string_view val;
    if (das::cli::tryPrefix(arg, "--mode=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--mode")) {
        return 1;
      }
      args.mode = std::string(val);
      if (args.mode != "solve" && args.mode != "verify" && args.mode != "bench") {
        fprintf(stderr, "Error: invalid --mode '%s' (expected solve, verify, or bench)\n",
                args.mode.c_str());
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--states=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--states")
          || !das::cli::parseNonEmptyPath(val, "--states", args.statesPath)) {
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--macro-graph=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--macro-graph")
          || !das::cli::parseNonEmptyPath(val, "--macro-graph", args.macroGraphPath)) {
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--macro-rollouts=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--macro-rollouts")
          || !das::cli::parseCommaPathList(val, "--macro-rollouts",
                                           das::macro::MACRO_MAX_ROLLOUT_LAYERS,
                                           args.macroRolloutPaths)) {
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--out=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--out")
          || !das::cli::parseNonEmptyPath(val, "--out", args.outPath)) {
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--fh-tb=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--fh-tb")
          || !das::cli::parseNonEmptyPath(val, "--fh-tb", args.fhTbPath)) {
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--guide-nn=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--guide-nn")
          || !das::cli::parseNonEmptyPath(val, "--guide-nn", args.guideNnPath)) {
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--nn=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--nn")
          || !das::cli::parseNonEmptyPath(val, "--nn", args.nnPath)) {
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--stat-tb=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--stat-tb")
          || !das::cli::parseNonEmptyPath(val, "--stat-tb", args.statTbPath)) {
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--fh-switch-lines=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--fh-switch-lines")
          || !das::cli::parseStrictInt(val, args.fhSwitchLines)
          || args.fhSwitchLines < 0
          || args.fhSwitchLines >= das::macro::MACRO_FH_MAX_TERMINAL_LINES) {
        fprintf(stderr, "Error: invalid --fh-switch-lines (expected 0..%d)\n",
                das::macro::MACRO_FH_MAX_TERMINAL_LINES - 1);
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--stat-out-margin=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--stat-out-margin")
          || !das::cli::parseStrictNonNegDoubleOrInf(val, args.statOutMargin)) {
        fprintf(stderr, "Error: invalid --stat-out-margin (expected >= 0 or inf)\n");
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--dump-games=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--dump-games")
          || !das::cli::parseNonEmptyPath(val, "--dump-games", args.dumpGamesPath)) {
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--macro-allout-only=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--macro-allout-only")
          || !das::cli::parseStrictBool01(val, args.allOutOnly)) {
        fprintf(stderr, "Error: invalid --macro-allout-only (expected 0 or 1)\n");
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--macro-margin-teq=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--macro-margin-teq")
          || !das::cli::parseStrictDouble(val, args.macroMarginTeq)
          || args.macroMarginTeq < 0.0) {
        fprintf(stderr, "Error: invalid --macro-margin-teq (expected >= 0)\n");
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--terminal-lines=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--terminal-lines")
          || !das::cli::parseStrictInt(val, args.terminalLines)
          || args.terminalLines <= 0
          || args.terminalLines > das::macro::MACRO_FH_MAX_TERMINAL_LINES) {
        fprintf(stderr, "Error: invalid --terminal-lines (expected 1..%d)\n",
                das::macro::MACRO_FH_MAX_TERMINAL_LINES);
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--slice-tol=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--slice-tol")
          || !das::cli::parseStrictDouble(val, args.sliceTolPts)
          || !(args.sliceTolPts > 0.0)) {
        fprintf(stderr, "Error: invalid --slice-tol (expected > 0)\n");
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--mc-games=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--mc-games")
          || !das::cli::parseStrictInt(val, args.mcGames)
          || args.mcGames < 0) {
        fprintf(stderr, "Error: invalid --mc-games (expected >= 0)\n");
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--games=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--games")
          || !das::cli::parseStrictInt(val, args.games)
          || args.games <= 0) {
        fprintf(stderr, "Error: invalid --games (expected > 0)\n");
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--seed=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--seed")
          || !das::cli::parseStrictInt(val, args.seed)) {
        fprintf(stderr, "Error: invalid --seed\n");
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--out-ply=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--out-ply")
          || !das::cli::parseStrictInt(val, args.outPly)
          || (args.outPly != 2 && args.outPly != 3)) {
        fprintf(stderr, "Error: invalid --out-ply (expected 2 or 3)\n");
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--out-topk=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--out-topk")
          || !das::cli::parseStrictInt(val, args.outTopK)
          || args.outTopK <= 0
          || args.outTopK > 64) {
        fprintf(stderr, "Error: invalid --out-topk (expected 1..64)\n");
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--out-margin=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--out-margin")
          || !das::cli::parseStrictNonNegDoubleOrInf(val, args.outMargin)) {
        fprintf(stderr, "Error: invalid --out-margin (expected >= 0 or inf)\n");
        return 1;
      }
      continue;
    }
    if (das::cli::tryPrefix(arg, "--threads=", val)) {
      if (!das::cli::markUniqueFlag(args.seenFlags, "--threads")
          || !das::cli::parseStrictInt(val, args.numThreads)
          || args.numThreads <= 0) {
        fprintf(stderr, "Error: invalid --threads (expected > 0)\n");
        return 1;
      }
      continue;
    }
    fprintf(stderr, "Error: unknown argument '%s'\n", argv[i]);
    return 1;
  }

  if (args.mode.empty()) {
    fprintf(stderr, "Error: --mode=solve|verify|bench is required\n");
    printUsage(stderr, argv[0]);
    return 1;
  }
  if (args.numThreads == 0) {
    args.numThreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }

  if (args.mode == "solve") {
    return runSolveMode(args);
  }
  if (args.mode == "verify") {
    return runVerifyMode(args);
  }
  return runBenchMode(args);
}
