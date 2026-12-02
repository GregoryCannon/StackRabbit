// Isolated "Dig" Crisis Benchmark Suite for 20-row No-Next-Box NES Tetris.
//
// Two modes:
//   --mode=harvest: Runs the baseline hybrid engine on a disjoint seed and saves the first
//                   objectively-playable triple-miss position (allOut && !ply2TB && !ply3TB)
//                   from each independent game into an SRDIG001 file (<=1 position per game).
//   --mode=eval:    Evaluates any NNB agent (hybrid 1/2/3-ply, TB-only, or --nn-only) on
//                   R paired future piece streams per dig state, scoring exact discounted
//                   Bellman recovery value (earnedNorm + discSoFar * V_TB) grounded strictly
//                   in the authoritative --tb when reaching a healthy TB state
//                   (V_TB(b', cur) >= recoveryThreshold).

#include "nnb_cli_utils.hpp"
#include "nnb_dig_suite_20row.hpp"
#include "nnb_io_20row.hpp"
#include "nnb_nnue_20row.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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

struct HarvestConfig {
  std::string outPath;
  double outMargin = 0.05;
  das::nnb::HybridNnbOptions20 opts{};
  int numPositions = 500;
  int maxGames = 20000;
  int maxLines = 100;
  uint64_t seed = 40000000ULL;
  int threads = 1;
};

struct EvalConfig {
  bool nnOnly = false;
  double outMargin = 0.05;
  das::nnb::HybridNnbOptions20 opts{};
  int rolloutsPerState = 4;
  int maxPieces = 60;
  double recoveryThreshold = 2.0;
  uint64_t evalSeed = 50000000ULL;
  int threads = 1;
};

constexpr uint64_t EVAL_SEED_DOMAIN_XOR = 0x9E3779B97F4A7C15ULL;

inline uint64_t mixSeed64(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31U);
}

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage:\n"
      "  Harvest: %s --mode=harvest --tb=TB_PATH --nn=NN_PATH --out=OUT_DIG [options]\n"
      "  Eval:    %s --mode=eval --dig=DIG_PATH --tb=TB_PATH [--nn=NN_PATH] [options]\n"
      "Common options:\n"
      "  --out-margin=F             Mixed IN/OUT safety margin (default 0.05; invalid with "
      "--nn-only)\n"
      "  --allout-ply2-top-k=K|all  Stage-1 2-ply on allOut (default: all in harvest, 0 in eval)\n"
      "  --allout-ply3-beam=K1xK2   Stage-2 3-ply beam (default: 4x4 in harvest, 0x0 in eval; "
      "1<=K1<=%d, 1<=K2<=%d)\n"
      "  --threads=N                Worker threads (default auto)\n"
      "Harvest options:\n"
      "  --num-positions=N          Target independent triple-miss dig states (default 500, max "
      "%llu)\n"
      "  --max-games=N              Hard cap on harvest games (default 20000)\n"
      "  --max-lines=N              Lines per harvest game (default 100 L19 / 130 L18; "
      "0=uncapped)\n"
      "  --seed=U64                 Harvest base RNG seed (default 40000000)\n"
      "Eval options:\n"
      "  --nn-only                  Agent ignores --tb during move selection (--tb still scores "
      "healthy recovery)\n"
      "  --rollouts-per-state=N     Paired future streams per dig state (default 4)\n"
      "  --max-pieces=N             Piece cap per dig episode (default 60)\n"
      "  --recovery-threshold=F     Minimum V_TB(b', cur) for healthy recovery (default 2.0)\n"
      "  --seed=U64                 Eval base RNG seed (default 50000000)\n",
      prog, prog, das::nnb::MAX_PLY3_BEAM_K1, das::nnb::MAX_PLY3_BEAM_K2,
      static_cast<unsigned long long>(das::nnb::DIG_SUITE_MAX_STATES));
}

int runHarvest(const das::nnb::IndexedNnbTablebase &tb, const das::nnb::NnbDasNet &nn,
               const HarvestConfig &cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  const int level = tb.level();
  const int gravity = das::getGravity20(level);
  const das::RngMode rngMode = tb.rngMode();
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();

  std::vector<das::nnb::DigState20> harvested;
  harvested.reserve(static_cast<size_t>(std::min(cfg.numPositions, cfg.maxGames)));

  const int maxBatch = std::clamp(cfg.threads * 32, 256, 2048);
  std::vector<uint8_t> batchFound(static_cast<size_t>(maxBatch), 0U);
  std::vector<das::nnb::DigState20> batchStates(static_cast<size_t>(maxBatch));

  const int poolThreads = std::max(1, std::min(cfg.threads, cfg.maxGames));
  das::detail::PersistentWorkerPool pool(poolThreads);
  int64_t gamesRun = 0;

  for (int64_t batchStart = 0; batchStart < static_cast<int64_t>(cfg.maxGames)
                               && static_cast<int>(harvested.size()) < cfg.numPositions;) {
    const int remainingTargets = cfg.numPositions - static_cast<int>(harvested.size());
    const int64_t remainingGames = static_cast<int64_t>(cfg.maxGames) - batchStart;
    int desiredBatch = maxBatch;
    if (gamesRun > 0 && !harvested.empty()) {
      const double obsYield = static_cast<double>(harvested.size()) / static_cast<double>(gamesRun);
      const int estGames =
          static_cast<int>(std::ceil((static_cast<double>(remainingTargets) / obsYield) * 1.15));
      desiredBatch =
          std::clamp(estGames, std::min(maxBatch, std::max(1, poolThreads * 2)), maxBatch);
    } else if (remainingTargets < 32) {
      desiredBatch = std::clamp(remainingTargets * 4, std::max(1, poolThreads * 2), maxBatch);
    }
    const int batchCount =
        static_cast<int>(std::min<int64_t>(static_cast<int64_t>(desiredBatch), remainingGames));
    std::fill(batchFound.begin(), batchFound.begin() + batchCount, 0U);

    // Dynamic work-stealing over batch games while writing to deterministic per-game slots so
    // prefix collection below guarantees 1T == MT bit-identical harvests.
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
          const auto ch = das::nnb::chooseHybridNnbMove20(board, curPiece, gravity, gamma, discMode,
                                                          &tb, &nn, cfg.outMargin, pl, cfg.opts);
          if (!ch.hasMove) {
            break;
          }
          // Capture first triple-miss (>2 moves from TB) that is objectively playable
          // (not provably instant-dead on ply 1 or ply 2).
          const bool isTripleMiss =
              ch.allOut && ch.usedPly2 && !ch.ply2HasTbBranch && ch.usedPly3 && !ch.ply3HasTbBranch;
          if (isTripleMiss && das::nnb::isPlayableDigState20(board, curPiece, gravity)) {
            das::nnb::DigState20 rec{};
            std::memcpy(rec.rows, board.rows(), sizeof(rec.rows));
            rec.curPiece = static_cast<int8_t>(curPiece);
            rec.prevPiece = static_cast<int8_t>(prevPiece);
            rec.maxHeight = das::nnb::boardMaxHeight20(rec.rows);
            rec.numHoles = das::nnb::countBoardHoles20(rec.rows);
            rec.sourceGame = static_cast<uint32_t>(g);
            batchStates[static_cast<size_t>(bi)] = rec;
            batchFound[static_cast<size_t>(bi)] = 1U;
            break;
          }
          lines += static_cast<int>(ch.linesCleared);
          board = ch.afterBoard;
          prevPiece = curPiece;
          // Physical environment always follows exact NES/Uniform piece transitions.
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
    fprintf(stderr, "Error: harvested 0 dig states across %lld games\n",
            static_cast<long long>(gamesRun));
    return 1;
  }

  const das::nnb::DigSuiteHeader hdr = das::nnb::makeDigSuiteHeader(
      static_cast<uint32_t>(harvested.size()), level, rngMode, discMode, gamma, cfg.seed);

  std::string err;
  if (!das::nnb::writeDigSuite(cfg.outPath, hdr, harvested, &err)) {
    fprintf(stderr, "Error saving dig suite: %s\n", err.c_str());
    return 1;
  }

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
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Harvested %zu triple-miss dig states -> %s in %.2fs (%lld games, %.1f%% yield, "
         "seed=%llu):\n",
         harvested.size(), cfg.outPath.c_str(), sec, static_cast<long long>(gamesRun),
         100.0 * dn / static_cast<double>(std::max<int64_t>(1, gamesRun)),
         static_cast<unsigned long long>(cfg.seed));
  printf("  dist: avgMaxH=%.2f (H>=10=%.1f%% H>=12=%.1f%% H>=14=%.1f%%) avgHoles=%.2f "
         "(>=10h=%.1f%% fitsK16=%.1f%%)\n",
         sumH / dn, 100.0 * ge10 / dn, 100.0 * ge12 / dn, 100.0 * ge14 / dn, sumHoles / dn,
         100.0 * ge10Holes / dn, 100.0 * fitsKeyCnt / dn);
  if (static_cast<int>(harvested.size()) < cfg.numPositions) {
    fprintf(stderr, "Warning: reached --max-games=%d with %zu/%d dig states (saved anyway)\n",
            cfg.maxGames, harvested.size(), cfg.numPositions);
    return 2;
  }
  return 0;
}

int runEval(const das::nnb::DigSuiteHeader &hdr, const std::vector<das::nnb::DigState20> &states,
            const das::nnb::IndexedNnbTablebase &tb, const das::nnb::NnbDasNet *nn,
            const EvalConfig &cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  const int level = static_cast<int>(hdr.level);
  const int gravity = das::getGravity20(level);
  const das::RngMode rngMode = static_cast<das::RngMode>(hdr.rngMode);
  // The authoritative --tb always defines recovery scoring (V_TB, gamma, discountMode), even when
  // comparing agents across discount regimes or evaluating --nn-only.
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();
  const auto disc = das::StepDiscountTable20::make(gamma, discMode);
  const size_t nStates = states.size();
  const size_t totalEpisodes = nStates * static_cast<size_t>(cfg.rolloutsPerState);

  std::vector<DigEpisodeResult> results(totalEpisodes);
  const int poolThreads = static_cast<int>(
      std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(cfg.threads), totalEpisodes)));
  das::detail::PersistentWorkerPool pool(poolThreads);

  // Dynamic work-stealing across episodes avoids straggler stalls from 60-piece timeouts while
  // keeping 1T == MT identical via per-episode deterministic seeds and output slots.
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
        const auto ch = das::nnb::chooseHybridNnbMove20(board, curPiece, gravity, gamma, discMode,
                                                        cfg.nnOnly ? nullptr : &tb, nn,
                                                        cfg.outMargin, pl, cfg.opts);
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

        // Check ground-truth TB recovery using the authoritative tablebase (even in --nn-only).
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
          // Strictly authoritative TB/realized grading: never let a candidate NNUE grade its own
          // unrecovered timeout.
          const double cont =
              (cid != das::INVALID_BOARD_ID) ? tb.continuationById(cid, curPiece) : 0.0;
          res.recoveryValue = earnedNorm + discSoFar * cont;
          break;
        }

        // Physical environment always uses exact NES/Uniform transitions so all agents share
        // identical paired future piece streams.
        curPiece = rng.sampleNextPiece(rngMode, curPiece);
      }

      results[ep] = res;
    }
  });

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  // Compute cluster-robust standard errors across the N independent dig boards.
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

  const char *agentLabel = cfg.nnOnly ? "nn-only" : (nn != nullptr ? "tbnn-nnb" : "tb-only");
  std::string tag =
      das::nnb::cli::formatAllOutPly2Tag(cfg.opts.allOutPly2TopK, das::nnb::ALL_OUT_PLY2_ALL_MOVES);
  if (cfg.opts.allOutPly3BeamK1 > 0 && cfg.opts.allOutPly3BeamK2 > 0) {
    tag += ", allOutPly3="
           + std::to_string(cfg.opts.allOutPly3BeamK1)
           + "x"
           + std::to_string(cfg.opts.allOutPly3BeamK2);
  }
  const double dEp = static_cast<double>(totalEpisodes);
  const double dMv = static_cast<double>(std::max<uint64_t>(1, totMoves));

  printf("Dig Bench (%s, L%d, rng=%s, states=%zu x %d = %zu ep, thr=%.2f, maxP=%d, seed=%llu",
         agentLabel, level, das::rngModeName(rngMode), nStates, cfg.rolloutsPerState, totalEpisodes,
         cfg.recoveryThreshold, cfg.maxPieces, static_cast<unsigned long long>(cfg.evalSeed));
  if (!cfg.nnOnly) {
    printf(", m=%.3f", cfg.outMargin);
  }
  if (!tag.empty()) {
    printf(", %s", tag.c_str());
  }
  printf("):\n");
  printf("  Scorer TB: mode=%s, boards=%zu, gamma=%.4f, disc=%s\n",
         das::nnb::nnbModeName(tb.mode()), tb.size(), tb.gamma(),
         das::discountModeName(tb.discountMode()));
  if (nn != nullptr) {
    printf("  Agent NN:  mode=%s, fv=%u, arch=%dx%dx%dx%d, rng=%s\n",
           das::nnb::nnbModeName(nn->mode()), nn->featureVersion, nn->inDim, nn->h1, nn->h2,
           nn->outDim, das::rngModeName(nn->rngMode));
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
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::nnb::cli;

  DigCliMode mode = DigCliMode::Eval;
  bool hasMode = false;
  std::string tbPath;
  std::string nnPath;
  std::string digPath;
  std::string outPath;
  bool nnOnly = false;
  double outMargin = 0.05;
  bool hasOutMargin = false;
  int ply2TopK = -1;
  int ply3K1 = -1;
  int ply3K2 = -1;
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
      if (!parseAllOutPly2TopK(val, das::nnb::ALL_OUT_PLY2_ALL_MOVES, ply2TopK)) {
        fprintf(stderr,
                "Error: invalid --allout-ply2-top-k (expected non-negative integer or 'all')\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--allout-ply3-beam=", val)) {
      if (!markUniqueFlag(seenFlags, "--allout-ply3-beam")) {
        return 1;
      }
      if (!parsePly3Beam(val, das::nnb::MAX_PLY3_BEAM_K1, das::nnb::MAX_PLY3_BEAM_K2, ply3K1,
                         ply3K2)) {
        fprintf(stderr,
                "Error: invalid --allout-ply3-beam (expected 0x0 or K1xK2, 1<=K1<=%d, "
                "1<=K2<=%d)\n",
                das::nnb::MAX_PLY3_BEAM_K1, das::nnb::MAX_PLY3_BEAM_K2);
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--num-positions=", val)) {
      if (!markUniqueFlag(seenFlags, "--num-positions")) {
        return 1;
      }
      if (!parseStrictInt(val, numPositions)
          || numPositions <= 0
          || static_cast<uint64_t>(numPositions) > das::nnb::DIG_SUITE_MAX_STATES) {
        fprintf(stderr, "Error: invalid --num-positions (expected 1..%llu)\n",
                static_cast<unsigned long long>(das::nnb::DIG_SUITE_MAX_STATES));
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

  if (mode == DigCliMode::Harvest) {
    if (outPath.empty() || nnPath.empty()) {
      fprintf(stderr, "Error: --mode=harvest requires --tb, --nn, and --out\n");
      return 1;
    }
    if (!digPath.empty() || nnOnly || hasRollouts || hasMaxPieces || hasThreshold) {
      fprintf(stderr,
              "Error: eval-only flags (--dig, --nn-only, --rollouts-per-state, --max-pieces, "
              "--recovery-threshold) cannot be used with --mode=harvest\n");
      return 1;
    }
    if (das::detail::isSameFilePath(outPath, tbPath)
        || das::detail::isSameFilePath(outPath, nnPath)) {
      fprintf(stderr, "Error: --out must not alias --tb or --nn\n");
      return 1;
    }
    if (ply2TopK < 0) {
      ply2TopK = das::nnb::ALL_OUT_PLY2_ALL_MOVES;
    }
    if (ply3K1 < 0) {
      ply3K1 = 4;
      ply3K2 = 4;
    }
    if (ply2TopK == 0 || ply3K1 == 0 || ply3K2 == 0) {
      fprintf(stderr, "Error: --mode=harvest requires both --allout-ply2-top-k > 0 and "
                      "--allout-ply3-beam > 0x0 to detect triple-miss states\n");
      return 1;
    }
    if (ply3K1 > ply2TopK) {
      fprintf(stderr, "Error: --allout-ply3-beam K1 (%d) exceeds --allout-ply2-top-k (%d)\n",
              ply3K1, ply2TopK);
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
    if (nnOnly && nnPath.empty()) {
      fprintf(stderr, "Error: --nn-only requires --nn\n");
      return 1;
    }
    if (nnOnly && hasOutMargin) {
      fprintf(stderr, "Error: --out-margin cannot be used with --nn-only\n");
      return 1;
    }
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
    if (!hasSeed) {
      seed = 50000000ULL;
    }
  }

  std::string err;
  das::nnb::IndexedNnbTablebase tb;
  if (!tb.load(tbPath, &err)) {
    fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
    return 1;
  }
  das::nnb::NnbDasNet nn;
  if (!nnPath.empty()) {
    if (!nn.load(nnPath, &err)) {
      fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
      return 1;
    }
    if (nn.rngMode != tb.rngMode()) {
      fprintf(stderr, "Error: --nn rngMode (%s) does not match --tb rngMode (%s)\n",
              das::rngModeName(nn.rngMode), das::rngModeName(tb.rngMode()));
      return 1;
    }
    // Under hybrid mode (--tb drives move selection), NN and TB indexing modes must match.
    // Under --nn-only, any NN mode (scalar or piece) may be scored against the authoritative --tb.
    if (!nnOnly && nn.mode() != tb.mode()) {
      fprintf(stderr, "Error: --nn mode (%s) does not match --tb mode (%s)\n",
              das::nnb::nnbModeName(nn.mode()), das::nnb::nnbModeName(tb.mode()));
      return 1;
    }
  }

  if (mode == DigCliMode::Harvest) {
    if (!hasMaxLines) {
      maxLines = (tb.level() == 18) ? 130 : 100;
    }
    HarvestConfig hcfg{};
    hcfg.outPath = outPath;
    hcfg.outMargin = outMargin;
    hcfg.opts.allOutPly2TopK = ply2TopK;
    hcfg.opts.allOutPly3BeamK1 = ply3K1;
    hcfg.opts.allOutPly3BeamK2 = ply3K2;
    hcfg.numPositions = numPositions;
    hcfg.maxGames = maxGames;
    hcfg.maxLines = maxLines;
    hcfg.seed = seed;
    hcfg.threads = threads;
    return runHarvest(tb, nn, hcfg);
  }

  das::nnb::DigSuiteHeader hdr{};
  std::vector<das::nnb::DigState20> states;
  if (!das::nnb::loadDigSuite(digPath, hdr, states, &err)) {
    fprintf(stderr, "Error loading --dig: %s\n", err.c_str());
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

  EvalConfig ecfg{};
  ecfg.nnOnly = nnOnly;
  ecfg.outMargin = outMargin;
  ecfg.opts.allOutPly2TopK = ply2TopK;
  ecfg.opts.allOutPly3BeamK1 = ply3K1;
  ecfg.opts.allOutPly3BeamK2 = ply3K2;
  ecfg.rolloutsPerState = rolloutsPerState;
  ecfg.maxPieces = maxPieces;
  ecfg.recoveryThreshold = recoveryThreshold;
  ecfg.evalSeed = seed;
  ecfg.threads = threads;
  return runEval(hdr, states, tb, nnPath.empty() ? nullptr : &nn, ecfg);
}
