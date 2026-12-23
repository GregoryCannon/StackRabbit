// Unified Isolated "Dig" Crisis Benchmark for 20-row NES Tetris (stationary 0-frame NB SRTBV003
// [10 Hz / 30 Hz], stationary NB RT SRTBV004, and stationary NNB SRTBN002).
//
// Two modes:
//   --mode=harvest: Runs the baseline hybrid engine on a disjoint seed and saves the first
//                   objectively-playable triple-miss crisis position from each independent game
//                   into an SRDIG002 file (<=1 position per game; 1T == MT bit-identical).
//   --mode=eval:    Evaluates any compatible agent (hybrid, TB-only, or --nn-only) on R paired
//                   future piece streams per dig state, scoring exact discounted Bellman recovery
//                   value (earnedNorm + discSoFar * V_TB) grounded strictly in the authoritative
//                   --tb when reaching a healthy TB state (V_TB >= recoveryThreshold), with
//                   cluster-robust standard errors across independent dig boards.

#include "cli_utils_20row.hpp"
#include "dig_benchmark_dataset_20row.hpp"
#include "nnb_search_20row.hpp"
#include "tablebase_fh_20row.hpp"
#include "tbnn_precompute_adapter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

enum class DigCliMode : uint8_t {
  Harvest = 0,
  Eval = 1,
};

enum class DigOutcomeStatus : uint8_t {
  TopOut = 0,
  Recovered = 1,
  Timeout = 2,
};

struct DigEpisodeResult {
  DigOutcomeStatus status = DigOutcomeStatus::TopOut;
  bool anyTbHit = false;
  int piecesPlayed = 0;
  int linesCleared = 0;
  double recoveryValue = 0.0;
  uint64_t allOutMoves = 0;
  uint64_t ply2Moves = 0;
  uint64_t ply2TbHits = 0;
  uint64_t ply3Moves = 0;
  uint64_t ply3TbHits = 0;
};

struct HarvestCommonConfig {
  std::string outPath;
  double outMargin = 0.05;
  int numPositions = 500;
  int maxGames = 20000;
  int maxLines = 100;
  uint64_t seed = 40000000ULL;
  int threads = 1;
};

struct EvalCommonConfig {
  bool nnOnly = false;
  double outMargin = 0.05;
  double spatialMargin = 0.0;
  int spatialK1 = 0;
  int rolloutsPerState = 4;
  int maxPieces = 60;
  double recoveryThreshold = 2.0;
  uint64_t evalSeed = 50000000ULL;
  int threads = 1;
};

constexpr uint64_t EVAL_SEED_DOMAIN_XOR = 0x9E3779B97F4A7C15ULL;
// Thread-count-independent harvest batch size guarantees 1T == MT bit-identical datasets.
constexpr int HARVEST_BATCH_GAMES = 256;

inline uint64_t mixSeed64(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31U);
}

inline int stationaryEvalStartLines(int level) noexcept {
  if (level == 19) {
    return 130;
  }
  if (level == 29) {
    return 230;
  }
  return 0;
}

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage (auto-detects NB 0f SRTBV003, NB RT SRTBV004, or NNB SRTBN002 from --tb; rejects "
      "SRTBS001):\n"
      "  Harvest: %s --mode=harvest --tb=TB_PATH --nn=NN_PATH --out=OUT_DIG [options]\n"
      "  Eval:    %s --mode=eval --dig=DIG_PATH --tb=TB_PATH [--nn=NN_PATH] [options]\n"
      "Common options:\n"
      "  --out-margin=F             Mixed IN/OUT safety margin (default 0.05 NNB / 0.25 NB; "
      "invalid with --nn-only)\n"
      "  --threads=N                Worker threads (default auto)\n"
      "NNB search options (SRTBN002):\n"
      "  --allout-ply2-top-k=K|all  Stage-1 2-ply on allOut (default: all in harvest, 0 in eval)\n"
      "  --allout-ply3-beam=K1xK2   Stage-2 3-ply beam (default: 4x4 in harvest, 0x0 in eval; "
      "1<=K1<=%d, 1<=K2<=%d)\n"
      "NB search options (SRTBV004 & SRTBV003):\n"
      "  --out-ply=1|2|3            Out-of-TB search ply (default 2; harvest requires >= 2;\n"
      "                             --out-ply=3 in harvest requires --out-ply3-mode=allout|risk)\n"
      "  --out-topk=N               3-ply Top-K width (default %d; requires --out-ply=3)\n"
      "  --out-ply3-mode=always|allout|risk (default always)\n"
      "  --out-ply3-min-h=0..21     Risk-gated ply-3 min stack height\n"
      "  --out-ply3-min-holes=0..200 Risk-gated ply-3 min holes\n"
      "  --allout-ply3-beam=K1xK2   Harvest-only ply-3 TB-re-entry beam (default 4x4; "
      "1<=K1,K2<=%d)\n"
      "Harvest options:\n"
      "  --num-positions=N          Target independent triple-miss dig states (default 500, max "
      "%llu)\n"
      "  --max-games=N              Hard cap on harvest games (default 20000)\n"
      "  --max-lines=N              Lines per harvest game (default 100 L19 / 130 L18; "
      "0=uncapped)\n"
      "  --seed=U64                 Harvest base RNG seed (default 40000000)\n"
      "Eval options:\n"
      "  --nn-only                     Agent ignores --tb during move selection (--tb still scores "
      "healthy recovery)\n"
      "  --nn-spatial=PATH             Stationary K=2 SRSPN001 spatial net (SRTBV004 eval only)\n"
      "  --spatial-margin-stat=F       Stationary spatial margin in Teq (default 0.0; invalid with "
      "--nn-only)\n"
      "  --spatial-k1-stat=-1|0|1..64  Spatial lookahead: 0=1-ply, >0=k1-pruned 2-ply, -1=full "
      "2-ply\n"
      "  --rollouts-per-state=N        Paired future streams per dig state (default 4)\n"
      "  --max-pieces=N             Piece cap per dig episode (default 60)\n"
      "  --recovery-threshold=F     Minimum authoritative V_TB for healthy recovery (default 2.0)\n"
      "  --seed=U64                 Eval base RNG seed (default 50000000)\n",
      prog, prog, das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, das::NN_DEFAULT_3PLY_TOPK,
      das::MAX_RT_PLY3_BEAM, static_cast<unsigned long long>(das::DIG_DATASET_MAX_STATES));
}

void printHarvestSummary(const char *modeLabel, const std::vector<das::DigState20> &harvested,
                         const std::string &outPath, double sec, int64_t gamesRun, uint64_t seed) {
  double sumH = 0.0, sumHoles = 0.0;
  int ge10 = 0, ge12 = 0, ge14 = 0, ge10Holes = 0, fitsKeyCnt = 0;
  for (const auto &s : harvested) {
    sumH += static_cast<double>(s.maxHeight);
    sumHoles += static_cast<double>(s.numHoles);
    if (s.maxHeight >= 10) {
      ++ge10;
    }
    if (s.maxHeight >= 12) {
      ++ge12;
    }
    if (s.maxHeight >= 14) {
      ++ge14;
    }
    if (s.numHoles >= 10) {
      ++ge10Holes;
    }
    das::BoardKey k{};
    if (das::encodeBoardKey(s.rows, k)) {
      ++fitsKeyCnt;
    }
  }
  const double dn = static_cast<double>(harvested.size());
  printf("Harvested %zu %s triple-miss dig states -> %s in %.2fs (%lld games, %.1f%% yield, "
         "seed=%llu):\n",
         harvested.size(), modeLabel, outPath.c_str(), sec, static_cast<long long>(gamesRun),
         100.0 * dn / static_cast<double>(std::max<int64_t>(1, gamesRun)),
         static_cast<unsigned long long>(seed));
  printf("  dist: avgMaxH=%.2f (H>=10=%.1f%% H>=12=%.1f%% H>=14=%.1f%%) avgHoles=%.2f "
         "(>=10h=%.1f%% fitsK16=%.1f%%)\n",
         sumH / dn, 100.0 * ge10 / dn, 100.0 * ge12 / dn, 100.0 * ge14 / dn, sumHoles / dn,
         100.0 * ge10Holes / dn, 100.0 * fitsKeyCnt / dn);
}

void printEvalSummary(const char *agentLabel, const char *modeTag, int level, das::RngMode rngMode,
                      size_t nStates, size_t tbBoards, double tbGamma, das::DiscountMode tbDiscMode,
                      const das::TinyDasNet *nn, const EvalCommonConfig &cfg,
                      const std::string &extraTag, const std::vector<DigEpisodeResult> &results,
                      double sec, bool showNnbPlyStats, bool showNbDoubleMiss = false) {
  const size_t totalEpisodes = results.size();
  double sumVal = 0.0;
  double sumRec = 0.0;
  std::vector<double> boardMeanVal(nStates, 0.0);
  std::vector<double> boardMeanRec(nStates, 0.0);

  uint64_t nRecovered = 0, nTopOut = 0, nTimeout = 0, nAnyTb = 0;
  uint64_t recPiecesSum = 0, recLinesSum = 0;
  uint64_t totMoves = 0, totAllOut = 0, totPly2 = 0, totPly2Tb = 0, totPly3 = 0, totPly3Tb = 0;

  for (size_t si = 0; si < nStates; ++si) {
    double bVal = 0.0, bRec = 0.0;
    for (int ri = 0; ri < cfg.rolloutsPerState; ++ri) {
      const auto &r =
          results[si * static_cast<size_t>(cfg.rolloutsPerState) + static_cast<size_t>(ri)];
      bVal += r.recoveryValue;
      if (r.status == DigOutcomeStatus::Recovered) {
        bRec += 1.0;
        ++nRecovered;
        recPiecesSum += static_cast<uint64_t>(r.piecesPlayed);
        recLinesSum += static_cast<uint64_t>(r.linesCleared);
      } else if (r.status == DigOutcomeStatus::TopOut) {
        ++nTopOut;
      } else {
        ++nTimeout;
      }
      if (r.anyTbHit) {
        ++nAnyTb;
      }
      totMoves += static_cast<uint64_t>(r.piecesPlayed);
      totAllOut += r.allOutMoves;
      totPly2 += r.ply2Moves;
      totPly2Tb += r.ply2TbHits;
      totPly3 += r.ply3Moves;
      totPly3Tb += r.ply3TbHits;
    }
    boardMeanVal[si] = bVal / static_cast<double>(cfg.rolloutsPerState);
    boardMeanRec[si] = bRec / static_cast<double>(cfg.rolloutsPerState);
    sumVal += boardMeanVal[si];
    sumRec += boardMeanRec[si];
  }

  const double meanVal = sumVal / static_cast<double>(nStates);
  const double meanRec = sumRec / static_cast<double>(nStates);
  double valSe = 0.0, recSe = 0.0;
  if (nStates > 1) {
    double sqV = 0.0, sqR = 0.0;
    for (size_t si = 0; si < nStates; ++si) {
      const double dv = boardMeanVal[si] - meanVal;
      const double dr = boardMeanRec[si] - meanRec;
      sqV += dv * dv;
      sqR += dr * dr;
    }
    const double denom = static_cast<double>(nStates - 1) * static_cast<double>(nStates);
    valSe = std::sqrt(sqV / denom);
    recSe = std::sqrt(sqR / denom);
  }

  const double dEp = static_cast<double>(totalEpisodes);
  const double dMv = static_cast<double>(std::max<uint64_t>(1, totMoves));

  printf("Dig Bench (%s, %s, L%d, rng=%s, states=%zu x %d = %zu ep, thr=%.2f, maxP=%d, seed=%llu",
         agentLabel, modeTag, level, das::rngModeName(rngMode), nStates, cfg.rolloutsPerState,
         totalEpisodes, cfg.recoveryThreshold, cfg.maxPieces,
         static_cast<unsigned long long>(cfg.evalSeed));
  if (!cfg.nnOnly) {
    printf(", m=%.3f", cfg.outMargin);
  }
  if (!extraTag.empty()) {
    printf(", %s", extraTag.c_str());
  }
  printf("):\n");
  printf("  Scorer TB: boards=%zu, gamma=%.4f, disc=%s\n", tbBoards, tbGamma,
         das::discountModeName(tbDiscMode));
  if (nn != nullptr) {
    printf("  Agent NN:  fv=%u, lvl=%u, arch=%dx%dx%dx%d, rng=%s\n", nn->featureVersion,
           static_cast<unsigned>(nn->trainedLevel), nn->inDim, nn->h1, nn->h2, nn->outDim,
           das::rngModeName(nn->rngMode));
  }
  printf("  RecoveryVal: %.4f +/- %.4f (cluster-SE over %zu boards)\n", meanVal, valSe, nStates);
  printf("  Recovered(V>=%.2f): %.2f%% +/- %.2f%% | TopOut: %.2f%% | Timeout: %.2f%% | AnyTB: "
         "%.2f%%\n",
         cfg.recoveryThreshold, 100.0 * meanRec, 100.0 * recSe,
         100.0 * static_cast<double>(nTopOut) / dEp, 100.0 * static_cast<double>(nTimeout) / dEp,
         100.0 * static_cast<double>(nAnyTb) / dEp);
  printf("  CondRecover: avgPieces=%.2f | avgLines=%.2f | TotalMoves=%llu | Wall: %.2fs (%.4f "
         "ms/mv)\n",
         (nRecovered > 0) ? (static_cast<double>(recPiecesSum) / static_cast<double>(nRecovered))
                          : 0.0,
         (nRecovered > 0) ? (static_cast<double>(recLinesSum) / static_cast<double>(nRecovered))
                          : 0.0,
         static_cast<unsigned long long>(totMoves), sec, 1000.0 * sec / dMv);
  if (showNnbPlyStats) {
    if (totPly3 > 0) {
      printf("  Search: allOut=%.2f%% (ply2AnyTB2=%.2f%%) | ply3=%.2f%% (ply3AnyTB3=%.2f%%)\n",
             100.0 * static_cast<double>(totAllOut) / dMv,
             (totPly2 > 0) ? (100.0 * static_cast<double>(totPly2Tb) / static_cast<double>(totPly2))
                           : 0.0,
             100.0 * static_cast<double>(totPly3) / dMv,
             100.0 * static_cast<double>(totPly3Tb) / static_cast<double>(totPly3));
    } else if (totPly2 > 0) {
      printf("  Search: allOut=%.2f%% (ply2AnyTB2=%.2f%%)\n",
             100.0 * static_cast<double>(totAllOut) / dMv,
             100.0 * static_cast<double>(totPly2Tb) / static_cast<double>(totPly2));
    } else {
      printf("  Search: allOut=%.2f%%\n", 100.0 * static_cast<double>(totAllOut) / dMv);
    }
  } else if (showNbDoubleMiss) {
    printf("  Search: allOut=%.2f%% | doubleMiss=%.2f%% | ply3=%.2f%%\n",
           100.0 * static_cast<double>(totAllOut) / dMv, 100.0 * static_cast<double>(totPly2) / dMv,
           100.0 * static_cast<double>(totPly3) / dMv);
  } else {
    printf("  Search: allOut=%.2f%% | ply3=%.2f%%\n", 100.0 * static_cast<double>(totAllOut) / dMv,
           100.0 * static_cast<double>(totPly3) / dMv);
  }
}

int runHarvestNnb(const das::IndexedNnbTablebase &tb, const das::TinyDasNet &nn,
                  const das::HybridNnbOptions20 &opts, const HarvestCommonConfig &cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  const int level = tb.level();
  const int gravity = das::getGravity20(level);
  const das::RngMode rngMode = tb.rngMode();
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();

  std::vector<das::DigState20> harvested;
  harvested.reserve(static_cast<size_t>(std::min(cfg.numPositions, cfg.maxGames)));

  std::vector<uint8_t> batchFound(HARVEST_BATCH_GAMES, 0U);
  std::vector<das::DigState20> batchStates(HARVEST_BATCH_GAMES);

  const int poolThreads = std::max(1, std::min(cfg.threads, cfg.maxGames));
  das::detail::PersistentWorkerPool pool(poolThreads);
  int64_t gamesRun = 0;

  for (int64_t batchStart = 0; batchStart < static_cast<int64_t>(cfg.maxGames)
                               && static_cast<int>(harvested.size()) < cfg.numPositions;) {
    const int remainingTargets = cfg.numPositions - static_cast<int>(harvested.size());
    const int64_t remainingGames = static_cast<int64_t>(cfg.maxGames) - batchStart;
    int desiredBatch = HARVEST_BATCH_GAMES;
    if (remainingTargets < 32) {
      desiredBatch = std::clamp(remainingTargets * 4, 16, HARVEST_BATCH_GAMES);
    }
    const int batchCount =
        static_cast<int>(std::min<int64_t>(static_cast<int64_t>(desiredBatch), remainingGames));
    std::fill(batchFound.begin(), batchFound.begin() + batchCount, 0U);

    std::atomic<int> nextBi{0};
    pool.run([&](int /*tid*/) {
      das::PlacementList pl;
      for (;;) {
        const int bi = nextBi.fetch_add(1, std::memory_order_relaxed);
        if (bi >= batchCount) {
          break;
        }
        const int64_t g = batchStart + static_cast<int64_t>(bi);
        das::Rng rng(cfg.seed + static_cast<uint64_t>(g) * 1009ULL);
        das::Board20 board = das::Board20::empty();
        int curPiece = rng.sampleOpeningPiece(rngMode);
        int prevPiece = -1;
        int lines = 0;

        for (int step = 0; step < 2000 && (cfg.maxLines <= 0 || lines < cfg.maxLines); ++step) {
          const auto ch = das::chooseHybridNnbMove20(board, curPiece, gravity, gamma, discMode, &tb,
                                                     &nn, cfg.outMargin, pl, opts);
          if (!ch.hasMove) {
            break;
          }
          const bool isTripleMiss =
              ch.allOut && ch.usedPly2 && !ch.ply2HasTbBranch && ch.usedPly3 && !ch.ply3HasTbBranch;
          if (isTripleMiss && das::isPlayableDigStateNnb20(board, curPiece, gravity)) {
            das::DigState20 rec{};
            std::memcpy(rec.rows, board.rows(), sizeof(rec.rows));
            rec.curPiece = static_cast<int8_t>(curPiece);
            rec.prevPiece = static_cast<int8_t>(prevPiece);
            rec.nextPiece = -1;
            rec.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
            rec.lines = 0U;
            rec.maxHeight = das::boardMaxHeight20(rec.rows);
            rec.numHoles = das::countBoardHoles20(rec.rows);
            rec.sourceGame = static_cast<uint32_t>(g);
            batchStates[static_cast<size_t>(bi)] = rec;
            batchFound[static_cast<size_t>(bi)] = 1U;
            break;
          }
          lines += static_cast<int>(ch.linesCleared);
          board = ch.afterBoard;
          prevPiece = curPiece;
          curPiece = rng.sampleNextPiece(rngMode, curPiece);
        }
      }
    });

    for (int bi = 0; bi < batchCount && static_cast<int>(harvested.size()) < cfg.numPositions;
         ++bi) {
      ++gamesRun;
      if (batchFound[static_cast<size_t>(bi)] != 0U) {
        harvested.push_back(batchStates[static_cast<size_t>(bi)]);
      }
    }
    batchStart += static_cast<int64_t>(batchCount);
  }

  if (harvested.empty()) {
    fprintf(stderr, "Error: harvested 0 NNB dig states across %lld games\n",
            static_cast<long long>(gamesRun));
    return 1;
  }

  const das::DigDatasetHeaderV2 hdr = das::makeDigDatasetHeaderNnb(
      static_cast<uint32_t>(harvested.size()), level, rngMode, discMode, gamma, cfg.seed);
  std::string err;
  if (!das::writeDigDataset(cfg.outPath, hdr, harvested, &err)) {
    fprintf(stderr, "Error saving dig dataset: %s\n", err.c_str());
    return 1;
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printHarvestSummary("NNB", harvested, cfg.outPath, sec, gamesRun, cfg.seed);
  if (static_cast<int>(harvested.size()) < cfg.numPositions) {
    fprintf(stderr, "Warning: reached --max-games=%d with %zu/%d dig states (saved anyway)\n",
            cfg.maxGames, harvested.size(), cfg.numPositions);
    return 2;
  }
  return 0;
}

int runHarvestRt(const das::IndexedDasRtTablebase &tb, const das::TinyDasNet &nn,
                 const das::NnSearchConfig20 &outCfg, int ply3BeamK1, int ply3BeamK2,
                 const HarvestCommonConfig &cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  const int level = tb.level();
  const int evalStartLines = stationaryEvalStartLines(level);
  const das::RngMode rngMode = tb.rngMode();
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();
  const int rtFrames = static_cast<int>(tb.header().reactionTimeFrames);
  const das::MoveSearchConfig moveCfg = das::moveConfigFromHeaderV4(tb.header());
  const das::DasRtMoveTables tables(moveCfg);
  const das::BackendContexts bc = das::BackendContexts::make10Hz();

  std::vector<das::DigState20> harvested;
  harvested.reserve(static_cast<size_t>(std::min(cfg.numPositions, cfg.maxGames)));

  std::vector<uint8_t> batchFound(HARVEST_BATCH_GAMES, 0U);
  std::vector<das::DigState20> batchStates(HARVEST_BATCH_GAMES);

  const int poolThreads = std::max(1, std::min(cfg.threads, cfg.maxGames));
  das::detail::PersistentWorkerPool pool(poolThreads);
  std::vector<std::unique_ptr<das::RtDecisionWorkspace>> workerWs(static_cast<size_t>(poolThreads));
  std::vector<std::unique_ptr<das::RtDecisionWorkspace>> workerWsCheck(
      static_cast<size_t>(poolThreads));
  for (int t = 0; t < poolThreads; ++t) {
    workerWs[static_cast<size_t>(t)] = std::make_unique<das::RtDecisionWorkspace>();
    workerWsCheck[static_cast<size_t>(t)] = std::make_unique<das::RtDecisionWorkspace>();
  }
  int64_t gamesRun = 0;

  for (int64_t batchStart = 0; batchStart < static_cast<int64_t>(cfg.maxGames)
                               && static_cast<int>(harvested.size()) < cfg.numPositions;) {
    const int remainingTargets = cfg.numPositions - static_cast<int>(harvested.size());
    const int64_t remainingGames = static_cast<int64_t>(cfg.maxGames) - batchStart;
    int desiredBatch = HARVEST_BATCH_GAMES;
    if (remainingTargets < 32) {
      desiredBatch = std::clamp(remainingTargets * 4, 16, HARVEST_BATCH_GAMES);
    }
    const int batchCount =
        static_cast<int>(std::min<int64_t>(static_cast<int64_t>(desiredBatch), remainingGames));
    std::fill(batchFound.begin(), batchFound.begin() + batchCount, 0U);

    std::atomic<int> nextBi{0};
    pool.run([&](int tid) {
      das::RtDecisionWorkspace &ws = *workerWs[static_cast<size_t>(tid)];
      das::RtDecisionWorkspace &wsCheck = *workerWsCheck[static_cast<size_t>(tid)];
      das::TbNnPrecomputeOptions opts{};
      opts.gamma = gamma;
      opts.discountMode = discMode;
      opts.outMargin = cfg.outMargin;
      opts.outCfg = outCfg;
      opts.rngMode = rngMode;
      opts.stationaryLevel = true;

      for (;;) {
        const int bi = nextBi.fetch_add(1, std::memory_order_relaxed);
        if (bi >= batchCount) {
          break;
        }
        const int64_t g = batchStart + static_cast<int64_t>(bi);
        das::Rng rng(cfg.seed + static_cast<uint64_t>(g) * 1009ULL);
        das::Board20 board = das::Board20::empty();
        GameState state = das::board20ToGameState(board, level, evalStartLines, bc, AGGRO);
        int curPiece = rng.sampleOpeningPiece(rngMode);
        int nextPiece = rng.sampleNextPiece(rngMode, curPiece);
        int dasCharge = das::DAS_MAX_CHARGE;
        int lines = 0;

        for (int step = 0; step < 2000 && (cfg.maxLines <= 0 || lines < cfg.maxLines); ++step) {
          opts.dasCharge = dasCharge;
          opts.reactionTime = (step == 0) ? 0 : rtFrames;
          const auto ch =
              das::chooseTbNnRtMove(state, curPiece, nextPiece, &tb, &nn, tables, ws, opts, bc);
          if (!ch.hasMove) {
            break;
          }
          // Capture mid-game (step >= 1) triple-miss crises: allOut on ply 1, no ply-2 TB2
          // re-entry for nextPiece, no bounded ply-3 RT TB3 re-entry, and objectively playable.
          if (step >= 1 && !ch.anyPly1InTb && ch.usedAllOutFallback) {
            const bool ply3Tb = das::hasPly3TbReentryRt20(board, curPiece, nextPiece, dasCharge, tb,
                                                          &nn, tables, gamma, discMode, rngMode,
                                                          ply3BeamK1, ply3BeamK2, wsCheck);
            if (!ply3Tb
                && das::isPlayableDigStateRt20(board, curPiece, nextPiece, dasCharge, tables,
                                               wsCheck, /*forceZeroRt=*/false)) {
              das::DigState20 rec{};
              std::memcpy(rec.rows, board.rows(), sizeof(rec.rows));
              rec.curPiece = static_cast<int8_t>(curPiece);
              rec.prevPiece = -1;
              rec.nextPiece = static_cast<int8_t>(nextPiece);
              rec.dasCharge = static_cast<int8_t>(dasCharge);
              rec.lines = 0U;
              rec.maxHeight = das::boardMaxHeight20(rec.rows);
              rec.numHoles = das::countBoardHoles20(rec.rows);
              rec.sourceGame = static_cast<uint32_t>(g);
              batchStates[static_cast<size_t>(bi)] = rec;
              batchFound[static_cast<size_t>(bi)] = 1U;
              break;
            }
          }
          lines += ch.linesCleared;
          board = ch.afterBoard;
          state = ch.afterState;
          dasCharge = ch.dasChargeAfter;
          curPiece = nextPiece;
          nextPiece = rng.sampleNextPiece(rngMode, curPiece);
        }
      }
    });

    for (int bi = 0; bi < batchCount && static_cast<int>(harvested.size()) < cfg.numPositions;
         ++bi) {
      ++gamesRun;
      if (batchFound[static_cast<size_t>(bi)] != 0U) {
        harvested.push_back(batchStates[static_cast<size_t>(bi)]);
      }
    }
    batchStart += static_cast<int64_t>(batchCount);
  }

  if (harvested.empty()) {
    fprintf(stderr, "Error: harvested 0 NB RT dig states across %lld games\n",
            static_cast<long long>(gamesRun));
    return 1;
  }

  const das::DigDatasetHeaderV2 hdr =
      das::makeDigDatasetHeaderRt(static_cast<uint32_t>(harvested.size()), tb.header(), cfg.seed);
  std::string err;
  if (!das::writeDigDataset(cfg.outPath, hdr, harvested, &err)) {
    fprintf(stderr, "Error saving dig dataset: %s\n", err.c_str());
    return 1;
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printHarvestSummary("NB RT", harvested, cfg.outPath, sec, gamesRun, cfg.seed);
  if (static_cast<int>(harvested.size()) < cfg.numPositions) {
    fprintf(stderr, "Warning: reached --max-games=%d with %zu/%d dig states (saved anyway)\n",
            cfg.maxGames, harvested.size(), cfg.numPositions);
    return 2;
  }
  return 0;
}

int runEvalNnb(const das::DigDatasetHeaderV2 &hdr, const std::vector<das::DigState20> &states,
               const das::IndexedNnbTablebase &tb, const das::TinyDasNet *nn,
               const das::HybridNnbOptions20 &opts, const EvalCommonConfig &cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  const int level = static_cast<int>(hdr.level);
  const int gravity = das::getGravity20(level);
  const das::RngMode rngMode = static_cast<das::RngMode>(hdr.rngMode);
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();
  const auto disc = das::StepDiscountTable20::make(gamma, discMode);
  const size_t nStates = states.size();
  const size_t totalEpisodes = nStates * static_cast<size_t>(cfg.rolloutsPerState);

  std::vector<DigEpisodeResult> results(totalEpisodes);
  const int poolThreads = static_cast<int>(
      std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(cfg.threads), totalEpisodes)));
  das::detail::PersistentWorkerPool pool(poolThreads);

  std::atomic<size_t> nextEp{0};
  pool.run([&](int /*tid*/) {
    das::PlacementList pl;
    for (;;) {
      const size_t ep = nextEp.fetch_add(1, std::memory_order_relaxed);
      if (ep >= totalEpisodes) {
        break;
      }
      const size_t si = ep / static_cast<size_t>(cfg.rolloutsPerState);
      const size_t ri = ep % static_cast<size_t>(cfg.rolloutsPerState);
      const auto &st = states[si];

      const uint64_t epSeed = mixSeed64((cfg.evalSeed ^ EVAL_SEED_DOMAIN_XOR)
                                        + static_cast<uint64_t>(si) * 1009ULL
                                        + static_cast<uint64_t>(ri) * 1000003ULL);
      das::Rng rng(epSeed);
      das::Board20 board = das::Board20::fromRows(st.rows);
      int curPiece = static_cast<int>(st.curPiece);

      DigEpisodeResult res{};
      double earnedNorm = 0.0;
      double discSoFar = 1.0;

      for (int step = 0; step < cfg.maxPieces; ++step) {
        const auto ch =
            das::chooseHybridNnbMove20(board, curPiece, gravity, gamma, discMode,
                                       cfg.nnOnly ? nullptr : &tb, nn, cfg.outMargin, pl, opts);
        if (!ch.hasMove) {
          res.status = DigOutcomeStatus::TopOut;
          res.recoveryValue = earnedNorm;
          break;
        }
        ++res.piecesPlayed;
        if (ch.allOut) {
          ++res.allOutMoves;
        }
        if (ch.usedPly2) {
          ++res.ply2Moves;
          if (ch.ply2HasTbBranch) {
            ++res.ply2TbHits;
          }
        }
        if (ch.usedPly3) {
          ++res.ply3Moves;
          if (ch.ply3HasTbBranch) {
            ++res.ply3TbHits;
          }
        }

        if (ch.linesCleared > 0) {
          earnedNorm += discSoFar * das::REWARD_NORM_TETRIS[ch.linesCleared];
          res.linesCleared += static_cast<int>(ch.linesCleared);
        }
        discSoFar *= disc.f[ch.linesCleared];
        board = ch.afterBoard;

        // Ground-truth TB recovery check using the authoritative tablebase (even in --nn-only).
        uint32_t cid = das::INVALID_BOARD_ID;
        if (!cfg.nnOnly) {
          if (ch.chosenInTb) {
            cid = tb.findBoardId(ch.afterKey);
          }
        } else if (board.numHoles <= das::KEY_MAX_HOLES) {
          das::BoardKey afterKey{};
          if (das::encodeBoardKey(board.rows(), afterKey, static_cast<int>(board.topNonEmptyRow))) {
            cid = tb.findBoardId(afterKey);
          }
        }

        if (cid != das::INVALID_BOARD_ID) {
          res.anyTbHit = true;
          const double vAfter = tb.continuationById(cid, curPiece);
          if (vAfter >= cfg.recoveryThreshold) {
            res.status = DigOutcomeStatus::Recovered;
            res.recoveryValue = earnedNorm + discSoFar * vAfter;
            break;
          }
        }

        if (step + 1 == cfg.maxPieces) {
          res.status = DigOutcomeStatus::Timeout;
          const double cont =
              (cid != das::INVALID_BOARD_ID) ? tb.continuationById(cid, curPiece) : 0.0;
          res.recoveryValue = earnedNorm + discSoFar * cont;
          break;
        }

        curPiece = rng.sampleNextPiece(rngMode, curPiece);
      }
      results[ep] = res;
    }
  });

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const char *agentLabel = cfg.nnOnly ? "nn-only" : (nn != nullptr ? "tbnn-nnb" : "tb-only");
  std::string tag = das::cli::formatAllOutPly2Tag(opts.allOutPly2TopK, das::ALL_OUT_PLY2_ALL_MOVES);
  if (nn != nullptr && nn->pieceAgnosticRead) {
    if (!tag.empty()) {
      tag += ", ";
    }
    tag += "nnAgnostic";
  }
  if (opts.allOutPly3BeamK1 > 0 && opts.allOutPly3BeamK2 > 0) {
    if (!tag.empty()) {
      tag += ", ";
    }
    tag += "allOutPly3="
           + std::to_string(opts.allOutPly3BeamK1)
           + "x"
           + std::to_string(opts.allOutPly3BeamK2);
  }
  printEvalSummary(agentLabel, "nnb", level, rngMode, nStates, tb.size(), tb.gamma(),
                   tb.discountMode(), nn, cfg, tag, results, sec, /*showNnbPlyStats=*/true);
  return 0;
}

int runEvalRt(const das::DigDatasetHeaderV2 &hdr, const std::vector<das::DigState20> &states,
              const das::IndexedDasRtTablebase &tb, const das::TinyDasNet *nn,
              const das::SpatialNet20 *spatialStat, const das::NnSearchConfig20 &outCfg,
              const EvalCommonConfig &cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  const int level = static_cast<int>(hdr.level);
  const int evalStartLines = stationaryEvalStartLines(level);
  const das::RngMode rngMode = static_cast<das::RngMode>(hdr.rngMode);
  const int K = tb.numDasBuckets();
  const int rtFrames = static_cast<int>(hdr.reactionTimeFrames);
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();
  const auto disc = das::StepDiscountTable20::make(gamma, discMode);
  const das::MoveSearchConfig moveCfg = das::moveConfigFromHeaderV4(tb.header());
  const das::DasRtMoveTables tables(moveCfg);
  const das::BackendContexts bc = das::BackendContexts::make10Hz();

  const size_t nStates = states.size();
  const size_t totalEpisodes = nStates * static_cast<size_t>(cfg.rolloutsPerState);

  std::vector<DigEpisodeResult> results(totalEpisodes);
  const int poolThreads = static_cast<int>(
      std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(cfg.threads), totalEpisodes)));
  das::detail::PersistentWorkerPool pool(poolThreads);

  const bool trackDoubleMiss = !cfg.nnOnly && outCfg.usesPly2HybridPath(/*hasTb=*/true);

  std::atomic<size_t> nextEp{0};
  pool.run([&](int /*tid*/) {
    auto ws = std::make_unique<das::RtDecisionWorkspace>();
    das::TbNnPrecomputeOptions opts{};
    opts.gamma = gamma;
    opts.discountMode = discMode;
    opts.outMargin = cfg.outMargin;
    opts.spatialMarginStat = cfg.spatialMargin;
    opts.spatialK1Stat = cfg.spatialK1;
    opts.outCfg = outCfg;
    opts.rngMode = rngMode;
    opts.stationaryLevel = true;
    opts.reactionTime = rtFrames;

    for (;;) {
      const size_t ep = nextEp.fetch_add(1, std::memory_order_relaxed);
      if (ep >= totalEpisodes) {
        break;
      }
      const size_t si = ep / static_cast<size_t>(cfg.rolloutsPerState);
      const size_t ri = ep % static_cast<size_t>(cfg.rolloutsPerState);
      const auto &st = states[si];

      const uint64_t epSeed = mixSeed64((cfg.evalSeed ^ EVAL_SEED_DOMAIN_XOR)
                                        + static_cast<uint64_t>(si) * 1009ULL
                                        + static_cast<uint64_t>(ri) * 1000003ULL);
      das::Rng rng(epSeed);
      das::Board20 board = das::Board20::fromRows(st.rows);
      GameState state = das::board20ToGameState(board, level, evalStartLines, bc, AGGRO);
      int curPiece = static_cast<int>(st.curPiece);
      int nextPiece = static_cast<int>(st.nextPiece);
      int dasCharge = static_cast<int>(st.dasCharge);

      DigEpisodeResult res{};
      double earnedNorm = 0.0;
      double discSoFar = 1.0;

      for (int step = 0; step < cfg.maxPieces; ++step) {
        // Step 0 uses hdr.reactionTimeFrames (NOT zeroRt = true) because DigState20 captures
        // mid-game crises where the player must react to nextPiece at full reactionTime.
        opts.dasCharge = dasCharge;
        opts.reactionTime = rtFrames;
        const auto ch =
            das::chooseTbNnRtMove(state, curPiece, nextPiece, cfg.nnOnly ? nullptr : &tb, nn,
                                  tables, *ws, opts, bc, spatialStat);
        if (!ch.hasMove) {
          res.status = DigOutcomeStatus::TopOut;
          res.recoveryValue = earnedNorm;
          break;
        }
        ++res.piecesPlayed;
        if (!ch.anyPly1InTb) {
          ++res.allOutMoves;
          if (trackDoubleMiss && ch.usedAllOutFallback) {
            ++res.ply2Moves; // double-miss counter for NB RT hybrid ply-2/3 summary
          }
        }
        if (ch.usedPly3) {
          ++res.ply3Moves;
        }

        if (ch.linesCleared > 0) {
          earnedNorm += discSoFar * das::REWARD_NORM_TETRIS[ch.linesCleared];
          res.linesCleared += ch.linesCleared;
        }
        discSoFar *= disc.f[ch.linesCleared];
        board = ch.afterBoard;
        state = ch.afterState;
        dasCharge = ch.dasChargeAfter;

        // Ground-truth recovery check strictly via authoritative V_RT(b', next, bucket).
        const int nextBucket = das::dasChargeToBucket(dasCharge, K);
        const float *tbRow = nullptr;
        if (board.numHoles <= das::KEY_MAX_HOLES) {
          das::BoardKey afterKey{};
          if (das::encodeBoardKey(board.rows(), afterKey, static_cast<int>(board.topNonEmptyRow))) {
            tbRow = tb.findRow(afterKey);
          }
        }

        if (tbRow != nullptr) {
          res.anyTbHit = true;
          const double vAfter =
              static_cast<double>(tbRow[das::rtValueIndex(nextPiece, nextBucket, K)]);
          if (vAfter >= cfg.recoveryThreshold) {
            res.status = DigOutcomeStatus::Recovered;
            res.recoveryValue = earnedNorm + discSoFar * vAfter;
            break;
          }
        }

        if (step + 1 == cfg.maxPieces) {
          res.status = DigOutcomeStatus::Timeout;
          const double cont =
              (tbRow != nullptr)
                  ? static_cast<double>(tbRow[das::rtValueIndex(nextPiece, nextBucket, K)])
                  : 0.0;
          res.recoveryValue = earnedNorm + discSoFar * cont;
          break;
        }

        // Paired future piece stream starting from rng.sampleNextPiece(rngMode, nextPiece).
        curPiece = nextPiece;
        nextPiece = rng.sampleNextPiece(rngMode, curPiece);
      }
      results[ep] = res;
    }
  });

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const char *agentLabel =
      cfg.nnOnly ? ((spatialStat != nullptr) ? "spatial-only" : "nn-only")
                 : ((spatialStat != nullptr) ? "tbnn-spatial-rt"
                                             : (nn != nullptr ? "tbnn-rt" : "tb-only"));
  std::string tag = "rt="
                    + std::to_string(rtFrames)
                    + ", K="
                    + std::to_string(K)
                    + ", ply="
                    + std::to_string(outCfg.ply);
  if (outCfg.ply >= 3) {
    tag += ", topK=" + std::to_string(outCfg.topK);
  }
  if (spatialStat != nullptr) {
    tag += ", spatialK1=" + std::to_string(cfg.spatialK1);
    if (!cfg.nnOnly) {
      char mBuf[32];
      std::snprintf(mBuf, sizeof(mBuf), ", mSp=%.3f", cfg.spatialMargin);
      tag += mBuf;
    }
  }
  printEvalSummary(agentLabel, "nb-rt", level, rngMode, nStates, static_cast<size_t>(tb.size()),
                   tb.gamma(), tb.discountMode(), nn, cfg, tag, results, sec,
                   /*showNnbPlyStats=*/false, /*showNbDoubleMiss=*/trackDoubleMiss);
  return 0;
}

int runHarvestV3(const das::IndexedDasTablebase &tb, const das::TinyDasNet &nn,
                 const das::NnSearchConfig20 &outCfg, int ply3BeamK1, int ply3BeamK2,
                 const HarvestCommonConfig &cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  const int level = tb.level();
  const int gravity = das::getGravity20(level);
  const das::InputSpeed inputSpeed = tb.inputSpeed();
  const das::RngMode rngMode = tb.rngMode();
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();

  std::vector<das::DigState20> harvested;
  harvested.reserve(static_cast<size_t>(std::min(cfg.numPositions, cfg.maxGames)));

  std::vector<uint8_t> batchFound(HARVEST_BATCH_GAMES, 0U);
  std::vector<das::DigState20> batchStates(HARVEST_BATCH_GAMES);

  const int poolThreads = std::max(1, std::min(cfg.threads, cfg.maxGames));
  das::detail::PersistentWorkerPool pool(poolThreads);
  std::vector<das::Ply3ReentryScratchV3_20> workerScratch(static_cast<size_t>(poolThreads));
  int64_t gamesRun = 0;

  for (int64_t batchStart = 0; batchStart < static_cast<int64_t>(cfg.maxGames)
                               && static_cast<int>(harvested.size()) < cfg.numPositions;) {
    const int remainingTargets = cfg.numPositions - static_cast<int>(harvested.size());
    const int64_t remainingGames = static_cast<int64_t>(cfg.maxGames) - batchStart;
    int desiredBatch = HARVEST_BATCH_GAMES;
    if (remainingTargets < 32) {
      desiredBatch = std::clamp(remainingTargets * 4, 16, HARVEST_BATCH_GAMES);
    }
    const int batchCount =
        static_cast<int>(std::min<int64_t>(static_cast<int64_t>(desiredBatch), remainingGames));
    std::fill(batchFound.begin(), batchFound.begin() + batchCount, 0U);

    std::atomic<int> nextBi{0};
    pool.run([&](int tid) {
      das::Ply3ReentryScratchV3_20 &ply3Scratch = workerScratch[static_cast<size_t>(tid)];
      for (;;) {
        const int bi = nextBi.fetch_add(1, std::memory_order_relaxed);
        if (bi >= batchCount) {
          break;
        }
        const int64_t g = batchStart + static_cast<int64_t>(bi);
        das::Rng rng(cfg.seed + static_cast<uint64_t>(g) * 1009ULL);
        das::Board20 board = das::Board20::empty();
        int curPiece = rng.sampleOpeningPiece(rngMode);
        int nextPiece = rng.sampleNextPiece(rngMode, curPiece);
        int lines = 0;

        for (int step = 0; step < 2000 && (cfg.maxLines <= 0 || lines < cfg.maxLines); ++step) {
          const auto ch =
              das::chooseHybridMove20(board, curPiece, nextPiece, gravity, gamma, &tb, &nn,
                                      cfg.outMargin, rngMode, outCfg, discMode, inputSpeed);
          if (!ch.found) {
            break;
          }
          // Capture mid-game (step >= 1) triple-miss crises: allOut on ply 1, no ply-2 TB2
          // re-entry for nextPiece, objectively playable (>= 2 legal moves + surviving nextPiece),
          // and no bounded ply-3 TB3 re-entry. Gate cheap playability before ply-3 beam.
          if (step >= 1
              && !ch.anyPly1InTb
              && ch.usedAllOutFallback
              && ch.numLegalMoves >= 2U
              && das::isPlayableDigStateV3_20(board, curPiece, nextPiece, gravity, inputSpeed)) {
            const bool ply3Tb = das::hasPly3TbReentryV3_20(
                board, curPiece, nextPiece, tb, &nn, gravity, inputSpeed, gamma, discMode, rngMode,
                ply3BeamK1, ply3BeamK2, ply3Scratch);
            if (!ply3Tb) {
              das::DigState20 rec{};
              std::memcpy(rec.rows, board.rows(), sizeof(rec.rows));
              rec.curPiece = static_cast<int8_t>(curPiece);
              rec.prevPiece = -1;
              rec.nextPiece = static_cast<int8_t>(nextPiece);
              rec.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
              rec.lines = 0U;
              rec.maxHeight = das::boardMaxHeight20(rec.rows);
              rec.numHoles = das::countBoardHoles20(rec.rows);
              rec.sourceGame = static_cast<uint32_t>(g);
              batchStates[static_cast<size_t>(bi)] = rec;
              batchFound[static_cast<size_t>(bi)] = 1U;
              break;
            }
          }
          lines += static_cast<int>(ch.linesCleared);
          board = das::Board20::fromRows(ch.afterRows);
          curPiece = nextPiece;
          nextPiece = rng.sampleNextPiece(rngMode, curPiece);
        }
      }
    });

    for (int bi = 0; bi < batchCount && static_cast<int>(harvested.size()) < cfg.numPositions;
         ++bi) {
      ++gamesRun;
      if (batchFound[static_cast<size_t>(bi)] != 0U) {
        harvested.push_back(batchStates[static_cast<size_t>(bi)]);
      }
    }
    batchStart += static_cast<int64_t>(batchCount);
  }

  if (harvested.empty()) {
    fprintf(stderr, "Error: harvested 0 NB 0f dig states across %lld games\n",
            static_cast<long long>(gamesRun));
    return 1;
  }

  const das::DigDatasetHeaderV2 hdr =
      das::makeDigDatasetHeaderV3(static_cast<uint32_t>(harvested.size()), tb.header(), cfg.seed);
  std::string err;
  if (!das::writeDigDataset(cfg.outPath, hdr, harvested, &err)) {
    fprintf(stderr, "Error saving dig dataset: %s\n", err.c_str());
    return 1;
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const std::string modeLabel = std::string("NB 0f ") + das::inputSpeedName(inputSpeed);
  printHarvestSummary(modeLabel.c_str(), harvested, cfg.outPath, sec, gamesRun, cfg.seed);
  if (static_cast<int>(harvested.size()) < cfg.numPositions) {
    fprintf(stderr, "Warning: reached --max-games=%d with %zu/%d dig states (saved anyway)\n",
            cfg.maxGames, harvested.size(), cfg.numPositions);
    return 2;
  }
  return 0;
}

int runEvalV3(const das::DigDatasetHeaderV2 &hdr, const std::vector<das::DigState20> &states,
              const das::IndexedDasTablebase &tb, const das::TinyDasNet *nn,
              const das::NnSearchConfig20 &outCfg, const EvalCommonConfig &cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  const int level = static_cast<int>(hdr.level);
  const int gravity = das::getGravity20(level);
  const das::InputSpeed inputSpeed = tb.inputSpeed();
  const das::RngMode rngMode = static_cast<das::RngMode>(hdr.rngMode);
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();
  const auto disc = das::StepDiscountTable20::make(gamma, discMode);

  const size_t nStates = states.size();
  const size_t totalEpisodes = nStates * static_cast<size_t>(cfg.rolloutsPerState);

  std::vector<DigEpisodeResult> results(totalEpisodes);
  const int poolThreads = static_cast<int>(
      std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(cfg.threads), totalEpisodes)));
  das::detail::PersistentWorkerPool pool(poolThreads);

  const bool trackDoubleMiss = !cfg.nnOnly && outCfg.usesPly2HybridPath(/*hasTb=*/true);

  std::atomic<size_t> nextEp{0};
  pool.run([&](int /*tid*/) {
    for (;;) {
      const size_t ep = nextEp.fetch_add(1, std::memory_order_relaxed);
      if (ep >= totalEpisodes) {
        break;
      }
      const size_t si = ep / static_cast<size_t>(cfg.rolloutsPerState);
      const size_t ri = ep % static_cast<size_t>(cfg.rolloutsPerState);
      const auto &st = states[si];

      const uint64_t epSeed = mixSeed64((cfg.evalSeed ^ EVAL_SEED_DOMAIN_XOR)
                                        + static_cast<uint64_t>(si) * 1009ULL
                                        + static_cast<uint64_t>(ri) * 1000003ULL);
      das::Rng rng(epSeed);
      das::Board20 board = das::Board20::fromRows(st.rows);
      int curPiece = static_cast<int>(st.curPiece);
      int nextPiece = static_cast<int>(st.nextPiece);

      DigEpisodeResult res{};
      double earnedNorm = 0.0;
      double discSoFar = 1.0;

      for (int step = 0; step < cfg.maxPieces; ++step) {
        const auto ch = das::chooseHybridMove20(board, curPiece, nextPiece, gravity, gamma,
                                                cfg.nnOnly ? nullptr : &tb, nn, cfg.outMargin,
                                                rngMode, outCfg, discMode, inputSpeed);
        if (!ch.found) {
          res.status = DigOutcomeStatus::TopOut;
          res.recoveryValue = earnedNorm;
          break;
        }
        ++res.piecesPlayed;
        if (!ch.anyPly1InTb) {
          ++res.allOutMoves;
          if (trackDoubleMiss && ch.usedAllOutFallback) {
            ++res.ply2Moves;
          }
        }
        if (ch.usedPly3) {
          ++res.ply3Moves;
        }

        if (ch.linesCleared > 0) {
          earnedNorm += discSoFar * das::REWARD_NORM_TETRIS[ch.linesCleared];
          res.linesCleared += static_cast<int>(ch.linesCleared);
        }
        discSoFar *= disc.f[ch.linesCleared];
        board = das::Board20::fromRows(ch.afterRows);

        // Ground-truth recovery check strictly via authoritative V(b', nextPiece), reusing
        // ch.afterKey (and skipping TB lookup when hybrid mode already proved !ch.chosenInTb).
        float vAfterF = 0.0f;
        bool inTbAfter = false;
        if (ch.afterFitsKey && (cfg.nnOnly || ch.chosenInTb)) {
          inTbAfter = tb.lookupPiece(ch.afterKey, nextPiece, vAfterF);
        }

        if (inTbAfter) {
          res.anyTbHit = true;
          const double vAfter = static_cast<double>(vAfterF);
          if (vAfter >= cfg.recoveryThreshold) {
            res.status = DigOutcomeStatus::Recovered;
            res.recoveryValue = earnedNorm + discSoFar * vAfter;
            break;
          }
        }

        if (step + 1 == cfg.maxPieces) {
          res.status = DigOutcomeStatus::Timeout;
          const double cont = inTbAfter ? static_cast<double>(vAfterF) : 0.0;
          res.recoveryValue = earnedNorm + discSoFar * cont;
          break;
        }

        curPiece = nextPiece;
        nextPiece = rng.sampleNextPiece(rngMode, curPiece);
      }
      results[ep] = res;
    }
  });

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const char *agentLabel = cfg.nnOnly ? "nn-only" : (nn != nullptr ? "tbnn-0f" : "tb-only");
  std::string tag =
      std::string(das::inputSpeedName(inputSpeed)) + ", ply=" + std::to_string(outCfg.ply);
  if (outCfg.ply >= 3) {
    tag += ", topK=" + std::to_string(outCfg.topK);
  }
  printEvalSummary(agentLabel, "nb-0f", level, rngMode, nStates, static_cast<size_t>(tb.size()),
                   tb.gamma(), tb.discountMode(), nn, cfg, tag, results, sec,
                   /*showNnbPlyStats=*/false, /*showNbDoubleMiss=*/trackDoubleMiss);
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  das::pinAccelerateSingleThread();
  using namespace das::cli;

  DigCliMode mode = DigCliMode::Eval;
  bool hasMode = false;
  std::string tbPath;
  std::string nnPath;
  std::string nnSpatialPath;
  std::string digPath;
  std::string outPath;
  bool nnOnly = false;
  bool nnAgnostic = false;
  double outMargin = 0.05;
  bool hasOutMargin = false;
  double spatialMargin = 0.0;
  bool hasSpatialMargin = false;
  int spatialK1 = 0;
  bool hasSpatialK1 = false;

  // NNB search options
  int ply2TopK = -1;
  bool hasPly2TopK = false;
  int ply3K1 = -1;
  int ply3K2 = -1;
  bool hasPly3Beam = false;

  // NB RT search options
  das::NnSearchConfig20 outCfg = das::NnSearchConfig20::ply2();
  bool hasOutPly = false;
  bool hasOutTopK = false;
  bool hasOutPly3Mode = false;
  bool hasOutPly3MinH = false;
  bool hasOutPly3MinHoles = false;

  int numPositions = 500;
  int maxGames = 20000;
  int maxLines = -1;
  int rolloutsPerState = 4;
  int maxPieces = 60;
  double recoveryThreshold = 2.0;
  uint64_t seed = 0;
  bool hasSeed = false;
  int threads = 0;

  bool hasNumPositions = false, hasMaxGames = false, hasMaxLines = false;
  bool hasRollouts = false, hasMaxPieces = false, hasThreshold = false;
  std::unordered_set<std::string> seenFlags;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    if (arg == "--nn-agnostic") {
      if (!markUniqueFlag(seenFlags, "--nn-agnostic")) {
        return 1;
      }
      nnAgnostic = true;
      continue;
    }
    if (arg == "--nn-only") {
      if (!markUniqueFlag(seenFlags, "--nn-only")) {
        return 1;
      }
      nnOnly = true;
      continue;
    }
    std::string_view val;
    if (tryPrefix(arg, "--mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--mode")) {
        return 1;
      }
      if (val == "harvest") {
        mode = DigCliMode::Harvest;
      } else if (val == "eval") {
        mode = DigCliMode::Eval;
      } else {
        fprintf(stderr, "Error: invalid --mode '%.*s' (expected harvest or eval)\n",
                static_cast<int>(val.size()), val.data());
        return 1;
      }
      hasMode = true;
      continue;
    }
    if (tryPrefix(arg, "--tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--tb") || !parseNonEmptyPath(val, "--tb", tbPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--nn") || !parseNonEmptyPath(val, "--nn", nnPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--nn-spatial=", val)) {
      if (!markUniqueFlag(seenFlags, "--nn-spatial")
          || !parseNonEmptyPath(val, "--nn-spatial", nnSpatialPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--spatial-margin-stat=", val)) {
      if (!markUniqueFlag(seenFlags, "--spatial-margin-stat")) {
        return 1;
      }
      if (!parseStrictDouble(val, spatialMargin) || spatialMargin < 0.0) {
        fprintf(stderr, "Error: invalid --spatial-margin-stat (expected finite number >= 0)\n");
        return 1;
      }
      hasSpatialMargin = true;
      continue;
    }
    if (tryPrefix(arg, "--spatial-k1-stat=", val)) {
      if (!markUniqueFlag(seenFlags, "--spatial-k1-stat")) {
        return 1;
      }
      if (!parseStrictInt(val, spatialK1) || spatialK1 < -1 || spatialK1 > 64) {
        fprintf(stderr, "Error: invalid --spatial-k1-stat (expected -1..64)\n");
        return 1;
      }
      hasSpatialK1 = true;
      continue;
    }
    if (tryPrefix(arg, "--dig=", val)) {
      if (!markUniqueFlag(seenFlags, "--dig") || !parseNonEmptyPath(val, "--dig", digPath)) {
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
    if (tryPrefix(arg, "--out-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-margin")) {
        return 1;
      }
      if (!parseStrictDouble(val, outMargin) || outMargin < 0.0) {
        fprintf(stderr, "Error: invalid --out-margin (expected finite number >= 0)\n");
        return 1;
      }
      hasOutMargin = true;
      continue;
    }
    if (tryPrefix(arg, "--allout-ply2-top-k=", val)) {
      if (!markUniqueFlag(seenFlags, "--allout-ply2-top-k")) {
        return 1;
      }
      if (!parseAllOutPly2TopK(val, das::ALL_OUT_PLY2_ALL_MOVES, ply2TopK)) {
        fprintf(stderr,
                "Error: invalid --allout-ply2-top-k (expected non-negative integer or 'all')\n");
        return 1;
      }
      hasPly2TopK = true;
      continue;
    }
    if (tryPrefix(arg, "--allout-ply3-beam=", val)) {
      if (!markUniqueFlag(seenFlags, "--allout-ply3-beam")) {
        return 1;
      }
      if (!parsePly3Beam(val, das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, ply3K1, ply3K2)) {
        fprintf(stderr,
                "Error: invalid --allout-ply3-beam (expected 0x0 or K1xK2, 1<=K1<=%d, 1<=K2<=%d)\n",
                das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2);
        return 1;
      }
      hasPly3Beam = true;
      continue;
    }
    if (tryPrefix(arg, "--out-ply=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-ply")) {
        return 1;
      }
      int ply = 0;
      if (!parseStrictInt(val, ply) || ply < 1 || ply > 3) {
        fprintf(stderr, "Error: invalid --out-ply (expected 1, 2, or 3)\n");
        return 1;
      }
      outCfg.ply = ply;
      hasOutPly = true;
      continue;
    }
    if (tryPrefix(arg, "--out-topk=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-topk")) {
        return 1;
      }
      int tk = 0;
      if (!parseStrictInt(val, tk) || tk < 1) {
        fprintf(stderr, "Error: invalid --out-topk (expected >= 1)\n");
        return 1;
      }
      outCfg.topK = tk;
      hasOutTopK = true;
      continue;
    }
    if (tryPrefix(arg, "--out-ply3-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-ply3-mode")) {
        return 1;
      }
      if (!das::parseOutPly3Trigger(val, outCfg.ply3Trigger)) {
        fprintf(stderr, "Error: invalid --out-ply3-mode (expected always, allout, or risk)\n");
        return 1;
      }
      hasOutPly3Mode = true;
      continue;
    }
    if (tryPrefix(arg, "--out-ply3-min-h=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-ply3-min-h")) {
        return 1;
      }
      int mh = 0;
      if (!parseStrictInt(val, mh) || mh < 0 || mh > 21) {
        fprintf(stderr, "Error: invalid --out-ply3-min-h (expected 0..21)\n");
        return 1;
      }
      outCfg.ply3MinHeight = mh;
      hasOutPly3MinH = true;
      continue;
    }
    if (tryPrefix(arg, "--out-ply3-min-holes=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-ply3-min-holes")) {
        return 1;
      }
      int mho = 0;
      if (!parseStrictInt(val, mho) || mho < 0 || mho > 200) {
        fprintf(stderr, "Error: invalid --out-ply3-min-holes (expected 0..200)\n");
        return 1;
      }
      outCfg.ply3MinHoles = mho;
      hasOutPly3MinHoles = true;
      continue;
    }
    if (tryPrefix(arg, "--num-positions=", val)) {
      if (!markUniqueFlag(seenFlags, "--num-positions")) {
        return 1;
      }
      if (!parseStrictInt(val, numPositions)
          || numPositions <= 0
          || static_cast<uint64_t>(numPositions) > das::DIG_DATASET_MAX_STATES) {
        fprintf(stderr, "Error: invalid --num-positions (expected 1..%llu)\n",
                static_cast<unsigned long long>(das::DIG_DATASET_MAX_STATES));
        return 1;
      }
      hasNumPositions = true;
      continue;
    }
    if (tryPrefix(arg, "--max-games=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-games")) {
        return 1;
      }
      if (!parseStrictInt(val, maxGames) || maxGames <= 0) {
        fprintf(stderr, "Error: invalid --max-games (expected positive integer)\n");
        return 1;
      }
      hasMaxGames = true;
      continue;
    }
    if (tryPrefix(arg, "--max-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-lines")) {
        return 1;
      }
      if (!parseStrictInt(val, maxLines) || maxLines < 0) {
        fprintf(stderr, "Error: invalid --max-lines (expected integer >= 0; 0=uncapped)\n");
        return 1;
      }
      hasMaxLines = true;
      continue;
    }
    if (tryPrefix(arg, "--rollouts-per-state=", val)) {
      if (!markUniqueFlag(seenFlags, "--rollouts-per-state")) {
        return 1;
      }
      if (!parseStrictInt(val, rolloutsPerState) || rolloutsPerState <= 0) {
        fprintf(stderr, "Error: invalid --rollouts-per-state (expected positive integer)\n");
        return 1;
      }
      hasRollouts = true;
      continue;
    }
    if (tryPrefix(arg, "--max-pieces=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-pieces")) {
        return 1;
      }
      if (!parseStrictInt(val, maxPieces) || maxPieces <= 0) {
        fprintf(stderr, "Error: invalid --max-pieces (expected positive integer)\n");
        return 1;
      }
      hasMaxPieces = true;
      continue;
    }
    if (tryPrefix(arg, "--recovery-threshold=", val)) {
      if (!markUniqueFlag(seenFlags, "--recovery-threshold")) {
        return 1;
      }
      if (!parseStrictDouble(val, recoveryThreshold) || recoveryThreshold < 0.0) {
        fprintf(stderr, "Error: invalid --recovery-threshold (expected finite number >= 0)\n");
        return 1;
      }
      hasThreshold = true;
      continue;
    }
    if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seenFlags, "--seed")) {
        return 1;
      }
      if (!parseStrictInt(val, seed)) {
        fprintf(stderr, "Error: invalid --seed (expected unsigned 64-bit integer)\n");
        return 1;
      }
      hasSeed = true;
      continue;
    }
    if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seenFlags, "--threads")) {
        return 1;
      }
      if (!parseStrictInt(val, threads) || threads < 0) {
        fprintf(stderr, "Error: invalid --threads (expected integer >= 0)\n");
        return 1;
      }
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return 1;
  }

  if (!hasMode) {
    fprintf(stderr, "Error: --mode=harvest|eval is required\n");
    return 1;
  }
  if (tbPath.empty()) {
    fprintf(stderr, "Error: --tb is required\n");
    return 1;
  }
  if (threads == 0) {
    threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }

  // Validate harvest vs eval flag exclusivity.
  if (mode == DigCliMode::Harvest) {
    if (outPath.empty() || nnPath.empty()) {
      fprintf(stderr, "Error: --mode=harvest requires --tb, --nn, and --out\n");
      return 1;
    }
    if (!digPath.empty()
        || nnOnly
        || hasRollouts
        || hasMaxPieces
        || hasThreshold
        || !nnSpatialPath.empty()
        || hasSpatialMargin
        || hasSpatialK1) {
      fprintf(stderr,
              "Error: eval-only flags (--dig, --nn-only, --nn-spatial, --spatial-margin-stat, "
              "--spatial-k1-stat, --rollouts-per-state, --max-pieces, --recovery-threshold) cannot "
              "be used with --mode=harvest\n");
      return 1;
    }
    if (das::detail::isSameFilePath(outPath, tbPath)
        || das::detail::isSameFilePath(outPath, nnPath)) {
      fprintf(stderr, "Error: --out must not alias --tb or --nn\n");
      return 1;
    }
    if (!hasSeed) {
      seed = 40000000ULL;
    }
  } else {
    if (digPath.empty()) {
      fprintf(stderr, "Error: --mode=eval requires --dig\n");
      return 1;
    }
    if (!outPath.empty() || hasNumPositions || hasMaxGames || hasMaxLines) {
      fprintf(stderr,
              "Error: harvest-only flags (--out, --num-positions, --max-games, --max-lines) "
              "cannot be used with --mode=eval\n");
      return 1;
    }
    if (nnOnly && nnPath.empty() && nnSpatialPath.empty()) {
      fprintf(stderr, "Error: --nn-only requires --nn or --nn-spatial\n");
      return 1;
    }
    if (nnOnly && !nnPath.empty() && !nnSpatialPath.empty()) {
      fprintf(stderr,
              "Error: --nn-only accepts either --nn or --nn-spatial, not both (--nn is unused)\n");
      return 1;
    }
    if ((hasSpatialMargin || hasSpatialK1) && nnSpatialPath.empty()) {
      fprintf(stderr, "Error: --spatial-margin-stat/--spatial-k1-stat require --nn-spatial\n");
      return 1;
    }
    if (nnOnly && hasOutMargin) {
      fprintf(stderr, "Error: --out-margin cannot be used with --nn-only\n");
      return 1;
    }
    if (nnOnly && hasSpatialMargin) {
      fprintf(stderr, "Error: --spatial-margin-stat cannot be used with --nn-only\n");
      return 1;
    }
    if (!hasSeed) {
      seed = 50000000ULL;
    }
  }

  // Detect stationary tablebase regime from --tb magic (SRTBV003, SRTBV004, or SRTBN002; rejects
  // finite-horizon SRTBS001).
  const std::string tbMagic = das::peekFileMagic(tbPath);
  if (tbMagic.size() != 8U) {
    fprintf(stderr, "Error: cannot read 8-byte magic from --tb '%s'\n", tbPath.c_str());
    return 1;
  }
  if (std::memcmp(tbMagic.data(), das::TABLEBASE_FH_MAGIC, 8) == 0) {
    fprintf(stderr,
            "Error: finite-horizon SRTBS001 tablebase is not supported by dig_benchmark_20row "
            "(stationary SRTBV003, SRTBV004, and SRTBN002 only)\n");
    return 1;
  }

  const bool isNnbTb = (std::memcmp(tbMagic.data(), das::NNB_TB_MAGIC, 8) == 0);
  const bool isRtTb = (std::memcmp(tbMagic.data(), das::TABLEBASE_V4_MAGIC, 8) == 0);
  const bool isV3Tb = (std::memcmp(tbMagic.data(), das::TABLEBASE_V3_MAGIC, 8) == 0);
  if (!isNnbTb && !isRtTb && !isV3Tb) {
    fprintf(stderr,
            "Error: unsupported --tb magic in '%s' (expected stationary SRTBV003, SRTBV004, or "
            "SRTBN002)\n",
            tbPath.c_str());
    return 1;
  }

  const bool hasAnyNbOutFlag =
      hasOutPly || hasOutTopK || hasOutPly3Mode || hasOutPly3MinH || hasOutPly3MinHoles;

  if (isNnbTb) {
    if (!nnSpatialPath.empty()) {
      fprintf(stderr, "Error: --nn-spatial is only supported with stationary RT SRTBV004\n");
      return 1;
    }
    if (hasAnyNbOutFlag) {
      fprintf(stderr, "Error: NB flags (--out-ply, --out-topk, --out-ply3-*) cannot be used with "
                      "SRTBN002\n");
      return 1;
    }
    if (mode == DigCliMode::Harvest) {
      if (ply2TopK < 0) {
        ply2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
      }
      if (ply3K1 < 0) {
        ply3K1 = 4;
        ply3K2 = 4;
      }
      if (ply2TopK == 0 || ply3K1 == 0 || ply3K2 == 0) {
        fprintf(stderr, "Error: NNB --mode=harvest requires both --allout-ply2-top-k > 0 and "
                        "--allout-ply3-beam > 0x0 to detect triple-miss states\n");
        return 1;
      }
      if (ply3K1 > ply2TopK) {
        fprintf(stderr, "Error: --allout-ply3-beam K1 (%d) exceeds --allout-ply2-top-k (%d)\n",
                ply3K1, ply2TopK);
        return 1;
      }
    } else {
      if (ply2TopK < 0) {
        ply2TopK = 0;
      }
      if (ply3K1 < 0) {
        ply3K1 = 0;
        ply3K2 = 0;
      }
      if (nnOnly && (ply2TopK > 0 || ply3K1 > 0 || ply3K2 > 0)) {
        fprintf(stderr,
                "Error: --allout-ply2-top-k and --allout-ply3-beam require TB hybrid mode (not "
                "--nn-only)\n");
        return 1;
      }
      if ((ply3K1 > 0 || ply3K2 > 0) && ply2TopK <= 0) {
        fprintf(stderr, "Error: --allout-ply3-beam requires --allout-ply2-top-k > 0\n");
        return 1;
      }
      if (ply3K1 > 0 && ply3K1 > ply2TopK) {
        fprintf(stderr, "Error: --allout-ply3-beam K1 (%d) exceeds --allout-ply2-top-k (%d)\n",
                ply3K1, ply2TopK);
        return 1;
      }
    }

    std::string err;
    das::IndexedNnbTablebase tb;
    if (!tb.load(tbPath, &err)) {
      fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
      return 1;
    }
    das::TinyDasNet nn;
    if (!nnPath.empty()) {
      if (!nn.loadForMode(nnPath, das::PlayMode::NoNextBox, &err)) {
        fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
        return 1;
      }
      if (nn.isFiniteHorizon()) {
        fprintf(stderr, "Error: --nn must be a stationary SRNNN002 net (got %s)\n",
                nn.formatMagicTag());
        return 1;
      }
      if (nn.rngMode != tb.rngMode()) {
        fprintf(stderr, "Error: --nn rngMode (%s) does not match --tb rngMode (%s)\n",
                das::rngModeName(nn.rngMode), das::rngModeName(tb.rngMode()));
        return 1;
      }
      if (!das::nnLevelMatches(nn, tb.level())) {
        fprintf(stderr, "Error: --nn trainedLevel (%u, fv=%u) does not match --tb level (%d)\n",
                static_cast<unsigned>(nn.trainedLevel), nn.featureVersion, tb.level());
        return 1;
      }
    }

    if (nnAgnostic) {
      nn.pieceAgnosticRead = true;
    }

    das::HybridNnbOptions20 nnbOpts{};
    nnbOpts.allOutPly2TopK = ply2TopK;
    nnbOpts.allOutPly3BeamK1 = ply3K1;
    nnbOpts.allOutPly3BeamK2 = ply3K2;

    if (mode == DigCliMode::Harvest) {
      if (!hasMaxLines) {
        maxLines = (tb.level() == 18) ? 130 : 100;
      }
      HarvestCommonConfig hcfg{};
      hcfg.outPath = outPath;
      hcfg.outMargin = outMargin;
      hcfg.numPositions = numPositions;
      hcfg.maxGames = maxGames;
      hcfg.maxLines = maxLines;
      hcfg.seed = seed;
      hcfg.threads = threads;
      return runHarvestNnb(tb, nn, nnbOpts, hcfg);
    }

    das::DigDatasetHeaderV2 hdr{};
    std::vector<das::DigState20> states;
    if (!das::loadDigDataset(digPath, hdr, states, &err)) {
      fprintf(stderr, "Error loading --dig: %s\n", err.c_str());
      return 1;
    }
    if (static_cast<das::PlayMode>(hdr.playMode) != das::PlayMode::NoNextBox) {
      fprintf(stderr, "Error: --dig playMode (%s) does not match --tb (nnb)\n",
              das::playModeName(static_cast<das::PlayMode>(hdr.playMode)));
      return 1;
    }
    if (static_cast<int>(hdr.level) != tb.level()) {
      fprintf(stderr, "Error: --dig level (%u) does not match --tb level (%d)\n", hdr.level,
              tb.level());
      return 1;
    }
    if (static_cast<das::RngMode>(hdr.rngMode) != tb.rngMode()) {
      fprintf(stderr, "Error: --dig rngMode (%s) does not match --tb rngMode (%s)\n",
              das::rngModeName(static_cast<das::RngMode>(hdr.rngMode)),
              das::rngModeName(tb.rngMode()));
      return 1;
    }

    EvalCommonConfig ecfg{};
    ecfg.nnOnly = nnOnly;
    ecfg.outMargin = outMargin;
    ecfg.rolloutsPerState = rolloutsPerState;
    ecfg.maxPieces = maxPieces;
    ecfg.recoveryThreshold = recoveryThreshold;
    ecfg.evalSeed = seed;
    ecfg.threads = threads;
    return runEvalNnb(hdr, states, tb, nnPath.empty() ? nullptr : &nn, nnbOpts, ecfg);
  }

  // Next-Box stationary modes (0-frame SRTBV003 or RT SRTBV004).
  if (nnAgnostic) {
    fprintf(stderr, "Error: --nn-agnostic is only supported with NNB SRTBN002\n");
    return 1;
  }
  if (hasPly2TopK) {
    fprintf(stderr, "Error: --allout-ply2-top-k is only supported with NNB SRTBN002\n");
    return 1;
  }
  if (hasOutTopK && outCfg.ply < 3) {
    fprintf(stderr, "Error: --out-topk requires --out-ply=3\n");
    return 1;
  }
  if ((hasOutPly3Mode || hasOutPly3MinH || hasOutPly3MinHoles) && outCfg.ply < 3) {
    fprintf(stderr, "Error: --out-ply3-* flags require --out-ply=3\n");
    return 1;
  }
  if (!hasOutMargin) {
    outMargin = 0.25;
  }
  if (mode == DigCliMode::Harvest) {
    if (!outCfg.usesPly2HybridPath(/*hasTb=*/true)) {
      fprintf(stderr, "Error: NB --mode=harvest requires a ply-2 hybrid path (--out-ply=2, or "
                      "--out-ply=3 with --out-ply3-mode=allout|risk)\n");
      return 1;
    }
    if (!hasPly3Beam) {
      ply3K1 = 4;
      ply3K2 = 4;
    }
    if (ply3K1 <= 0 || ply3K2 <= 0) {
      fprintf(stderr, "Error: NB --mode=harvest requires --allout-ply3-beam > 0x0\n");
      return 1;
    }
  } else if (hasPly3Beam) {
    fprintf(stderr, "Error: --allout-ply3-beam is only supported for NB in --mode=harvest\n");
    return 1;
  }

  std::string err;
  if (isV3Tb) {
    if (!nnSpatialPath.empty()) {
      fprintf(stderr, "Error: --nn-spatial is only supported with stationary RT SRTBV004\n");
      return 1;
    }
    das::IndexedDasTablebase tb;
    if (!tb.open(tbPath, &err)) {
      fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
      return 1;
    }
    das::TinyDasNet nn;
    if (!nnPath.empty()) {
      if (!nn.loadForMode(nnPath, das::PlayMode::NextBox, &err)) {
        fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
        return 1;
      }
      if (nn.isFiniteHorizon()) {
        fprintf(stderr, "Error: --nn must be a stationary SRNNV001 net (got %s)\n",
                nn.formatMagicTag());
        return 1;
      }
      if (nn.rngMode != tb.rngMode()) {
        fprintf(stderr, "Error: --nn rngMode (%s) does not match --tb rngMode (%s)\n",
                das::rngModeName(nn.rngMode), das::rngModeName(tb.rngMode()));
        return 1;
      }
      if (!das::nnLevelMatches(nn, tb.level())) {
        fprintf(stderr, "Error: --nn trainedLevel (%u, fv=%u) does not match --tb level (%d)\n",
                static_cast<unsigned>(nn.trainedLevel), nn.featureVersion, tb.level());
        return 1;
      }
      if (nn.inputSpeed != tb.inputSpeed()) {
        fprintf(stderr, "Error: --nn inputSpeed (%s) does not match --tb inputSpeed (%s)\n",
                das::inputSpeedName(nn.inputSpeed), das::inputSpeedName(tb.inputSpeed()));
        return 1;
      }
      if (nn.outDim != das::NUM_PIECES) {
        fprintf(stderr, "Error: --nn outDim (%d) must be %d for SRTBV003 --tb\n", nn.outDim,
                das::NUM_PIECES);
        return 1;
      }
    }

    if (mode == DigCliMode::Harvest) {
      if (!hasMaxLines) {
        maxLines = (tb.level() == 18) ? 130 : 100;
      }
      HarvestCommonConfig hcfg{};
      hcfg.outPath = outPath;
      hcfg.outMargin = outMargin;
      hcfg.numPositions = numPositions;
      hcfg.maxGames = maxGames;
      hcfg.maxLines = maxLines;
      hcfg.seed = seed;
      hcfg.threads = threads;
      return runHarvestV3(tb, nn, outCfg, ply3K1, ply3K2, hcfg);
    }

    das::DigDatasetHeaderV2 hdr{};
    std::vector<das::DigState20> states;
    if (!das::loadDigDataset(digPath, hdr, states, &err)) {
      fprintf(stderr, "Error loading --dig: %s\n", err.c_str());
      return 1;
    }
    if (!das::digDatasetHeaderMatchesV3Tb(hdr, tb.header(), &err)) {
      fprintf(stderr, "Error: %s\n", err.c_str());
      return 1;
    }

    EvalCommonConfig ecfg{};
    ecfg.nnOnly = nnOnly;
    ecfg.outMargin = outMargin;
    ecfg.rolloutsPerState = rolloutsPerState;
    ecfg.maxPieces = maxPieces;
    ecfg.recoveryThreshold = recoveryThreshold;
    ecfg.evalSeed = seed;
    ecfg.threads = threads;
    return runEvalV3(hdr, states, tb, nnPath.empty() ? nullptr : &nn, outCfg, ecfg);
  }

  das::IndexedDasRtTablebase tb;
  if (!tb.open(tbPath, &err)) {
    fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
    return 1;
  }
  das::TinyDasNet nn;
  if (!nnPath.empty()) {
    if (!nn.loadForMode(nnPath, das::PlayMode::NextBox, &err)) {
      fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
      return 1;
    }
    if (nn.isFiniteHorizon()) {
      fprintf(stderr, "Error: --nn must be a stationary SRNNV001 net (got %s)\n",
              nn.formatMagicTag());
      return 1;
    }
    if (nn.inputSpeed != das::InputSpeed::Hz10) {
      fprintf(stderr, "Error: --nn inputSpeed (%s) must be 10hz for SRTBV004 --tb\n",
              das::inputSpeedName(nn.inputSpeed));
      return 1;
    }
    if (nn.rngMode != tb.rngMode()) {
      fprintf(stderr, "Error: --nn rngMode (%s) does not match --tb rngMode (%s)\n",
              das::rngModeName(nn.rngMode), das::rngModeName(tb.rngMode()));
      return 1;
    }
    if (!das::nnLevelMatches(nn, tb.level())) {
      fprintf(stderr, "Error: --nn trainedLevel (%u, fv=%u) does not match --tb level (%d)\n",
              static_cast<unsigned>(nn.trainedLevel), nn.featureVersion, tb.level());
      return 1;
    }
    if (!das::nnSupportsDasBuckets(nn, tb.numDasBuckets())) {
      fprintf(stderr, "Error: --nn outDim (%d) is incompatible with --tb numDasBuckets (%d)\n",
              nn.outDim, tb.numDasBuckets());
      return 1;
    }
  }

  if (mode == DigCliMode::Harvest) {
    if (!hasMaxLines) {
      maxLines = (tb.level() == 18) ? 130 : 100;
    }
    HarvestCommonConfig hcfg{};
    hcfg.outPath = outPath;
    hcfg.outMargin = outMargin;
    hcfg.numPositions = numPositions;
    hcfg.maxGames = maxGames;
    hcfg.maxLines = maxLines;
    hcfg.seed = seed;
    hcfg.threads = threads;
    return runHarvestRt(tb, nn, outCfg, ply3K1, ply3K2, hcfg);
  }

  das::DigDatasetHeaderV2 hdr{};
  std::vector<das::DigState20> states;
  if (!das::loadDigDataset(digPath, hdr, states, &err)) {
    fprintf(stderr, "Error loading --dig: %s\n", err.c_str());
    return 1;
  }
  if (!das::digDatasetHeaderMatchesRtTb(hdr, tb.header(), &err)) {
    fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }

  das::SpatialNet20 spatialStat;
  if (!nnSpatialPath.empty()) {
    if (!spatialStat.load(nnSpatialPath, &err)) {
      fprintf(stderr, "Error loading --nn-spatial: %s\n", err.c_str());
      return 1;
    }
    if (spatialStat.isFiniteHorizon() || !spatialStat.supportsDasK2() || tb.numDasBuckets() != 2) {
      fprintf(stderr,
              "Error: --nn-spatial must be a stationary K=2 SRSPN001 net matching K=2 SRTBV004\n");
      return 1;
    }
    printf("Loaded stationary spatial net: %s (spatialMargin=%.4f, spatialK1=%d, "
           "VECLIB_MAXIMUM_THREADS=%s)\n",
           nnSpatialPath.c_str(), spatialMargin, spatialK1,
           std::getenv("VECLIB_MAXIMUM_THREADS") ? std::getenv("VECLIB_MAXIMUM_THREADS") : "unset");
  }

  EvalCommonConfig ecfg{};
  ecfg.nnOnly = nnOnly;
  ecfg.outMargin = outMargin;
  ecfg.spatialMargin = spatialMargin;
  ecfg.spatialK1 = spatialK1;
  ecfg.rolloutsPerState = rolloutsPerState;
  ecfg.maxPieces = maxPieces;
  ecfg.recoveryThreshold = recoveryThreshold;
  ecfg.evalSeed = seed;
  ecfg.threads = threads;
  return runEvalRt(hdr, states, tb, nnPath.empty() ? nullptr : &nn,
                   spatialStat.isLoaded() ? &spatialStat : nullptr, outCfg, ecfg);
}
