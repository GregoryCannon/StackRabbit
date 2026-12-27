// Phase 4 Ship Gate: Paired multi-regime benchmark of compiled production src/backend/
// on untouched seed = 700,000 (supports both pre-Phase-4 HEAD and Phase 4 production engines).
//
// Compile against working tree:
//   clang++ -O3 -std=c++17 -pthread -I src/backend -I experimental/das_tablebase \
//     experimental/cpp_distill/bench_prod_ship_gate.cpp -o build/cpp_distill/bench_ship_new
//
// Compile against baseline worktree:
//   clang++ -O3 -std=c++17 -pthread -I <wt>/src/backend -I experimental/das_tablebase \
//     experimental/cpp_distill/bench_prod_ship_gate.cpp -o build/cpp_distill/bench_ship_old

#include "main.cpp"
#include "core_20row.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

struct RegimeSpec {
  const char *name;
  const char *timeline;
  int startLevel;
  int maxLines;
  bool stationaryLevel;
  bool hasNextBox;
  AggressionLevel aggro;
};

struct ModeSpec {
  const char *name;
  int playoutCount;
  int playoutLength;
  int pruningBreadth; // >= 0 fixed-depth, -1 tournament fixed-count
  bool useNnbPrecompute7T;
};

struct GameMetrics {
  double score = 0.0;
  int lines = 0;
  int pieces = 0;
  int tetrises = 0;
  int totalCleared = 0;
  bool survivedGoal = false;
  double msTotal = 0.0;
  std::vector<double> moveMs;
};

static int nesPoints(int lc, int postLevel) noexcept {
  static constexpr int kBase[5] = {0, 40, 100, 300, 1200};
  if (lc < 1 || lc > 4) {
    return 0;
  }
  return kBase[lc] * (postLevel + 1);
}

static LockLocation pickBestFromMap(const std::vector<LockPlacement> &placements,
                                    const std::unordered_map<std::string, float> &valMap) {
  LockLocation best = NULL_LOCK_LOCATION;
  float bestScore = FLOAT_MIN;
  for (const LockPlacement &lp : placements) {
    const LockLocation loc = {lp.x, lp.y, lp.rotationIndex};
    const std::string key = encodeLockPosition(loc);
    auto it = valMap.find(key);
    if (it != valMap.end() && it->second > bestScore) {
      bestScore = it->second;
      best = loc;
    }
  }
  return best;
}

static GameMetrics runOneGame(const RegimeSpec &reg, const ModeSpec &mode, uint64_t gameSeed) {
  GameMetrics gm{};
  PieceRangeContext lookup[4] = {
      getPieceRangeContext(reg.timeline, 1, /* gravityDoubled= */ true),
      getPieceRangeContext(reg.timeline, 1, /* gravityDoubled= */ false),
      getPieceRangeContext(reg.timeline, 2, /* gravityDoubled= */ false),
      getPieceRangeContext(reg.timeline, 3, /* gravityDoubled= */ false),
  };

  GameState gs{};
  gs.level = reg.startLevel;
  gs.lines = 0;

  das::Rng rng(gameSeed);
  int curPieceIdx = rng.sampleOpeningPiece(das::RngMode::Nes);
  int nextPieceIdx = rng.sampleNextPiece(das::RngMode::Nes, curPieceIdx);

  constexpr int kMaxPieces = 1500;
  gm.moveMs.reserve(650);

  for (int mv = 0; mv < kMaxPieces && gs.lines < reg.maxLines; ++mv) {
    const EvalContext ctx = getEvalContext(gs, lookup, /* useTestWeights= */ false, reg.aggro);
    auto holes = updateSurfaceAndHoles(gs.surfaceArray, gs.board,
                                       ctx.countWellHoles ? -1 : ctx.wellColumn, ctx.aiMode == DIG);
    gs.numTrueHoles = holes.first;
    gs.numPartialHoles = holes.second;

    const Piece *curPiece = &PIECE_LIST[curPieceIdx];
    const Piece *nextPiece = reg.hasNextBox ? &PIECE_LIST[nextPieceIdx] : nullptr;

    const auto t0 = std::chrono::steady_clock::now();
    LockLocation chosen = NULL_LOCK_LOCATION;
    if (mode.useNnbPrecompute7T && !reg.hasNextBox) {
      const FirstMoveSearchResult firstMoves =
          buildFirstMoveBranches(gs, curPiece, /* firstPieceDasCharge= */ -1,
                                 ctx.pieceRangeContext.inputFrameTimeline, &ctx);
      if (!firstMoves.branches.empty()) {
        const auto valMap = getLockValueLookupNoNextBoxWithFirstMoves(
            firstMoves, mode.pruningBreadth, mode.playoutCount, mode.playoutLength, &ctx, lookup);
        std::vector<LockPlacement> placements;
        placements.reserve(firstMoves.branches.size());
        for (const auto &b : firstMoves.branches) {
          placements.push_back(b.firstPlacement);
        }
        chosen = pickBestFromMap(placements, valMap);
      }
    } else if (mode.pruningBreadth == -1) {
      if (reg.hasNextBox) {
        const auto valMap = getLockValueLookupMapped(gs, curPiece, nextPiece, mode.pruningBreadth,
                                                     mode.playoutCount, mode.playoutLength, &ctx,
                                                     lookup);
        std::vector<LockPlacement> placements;
        fastMoveSearch(gs, curPiece, ctx.pieceRangeContext.inputFrameTimeline, placements);
        chosen = pickBestFromMap(placements, valMap);
      } else {
        const FirstMoveSearchResult firstMoves =
            buildFirstMoveBranches(gs, curPiece, /* firstPieceDasCharge= */ -1,
                                   ctx.pieceRangeContext.inputFrameTimeline, &ctx);
        if (!firstMoves.branches.empty()) {
          const auto valMap = getLockValueLookupNoNextBoxWithFirstMoves(
              firstMoves, mode.pruningBreadth, mode.playoutCount, mode.playoutLength, &ctx, lookup);
          std::vector<LockPlacement> placements;
          placements.reserve(firstMoves.branches.size());
          for (const auto &b : firstMoves.branches) {
            placements.push_back(b.firstPlacement);
          }
          chosen = pickBestFromMap(placements, valMap);
        }
      }
    } else {
      chosen = playOneMove(gs, curPiece, nextPiece, mode.pruningBreadth, mode.playoutCount,
                           mode.playoutLength, &ctx, lookup);
    }
    const double dt =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    gm.msTotal += dt;
    gm.moveMs.push_back(dt);

    if (chosen.x == NONE) {
      break;
    }

    const LockPlacement lp{chosen.x, chosen.y, chosen.rotationIndex, -1, NO_TUCK_NOTATION,
                           curPiece};
    GameState nextGs = advanceGameState(gs, lp, &ctx);
    const int lc = nextGs.lines - gs.lines;
    if (reg.stationaryLevel) {
      nextGs.level = reg.startLevel;
    }
    if (lc > 0) {
      gm.score += static_cast<double>(nesPoints(lc, nextGs.level));
      gm.totalCleared += lc;
      if (lc == 4) {
        gm.tetrises += 4;
      }
    }
    gs = nextGs;
    gm.lines = gs.lines;
    gm.pieces = mv + 1;

    curPieceIdx = nextPieceIdx;
    nextPieceIdx = rng.sampleNextPiece(das::RngMode::Nes, curPieceIdx);
  }
  gm.survivedGoal = (gs.lines >= reg.maxLines);
  return gm;
}

} // namespace

int main(int argc, char **argv) {
  int numGames = 100;
  uint64_t seedBase = 700000ULL;
  int threads = 8;
  std::string modeName = "exp2";
  std::string onlyRegime;

  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--games=", 8) == 0) {
      numGames = std::atoi(argv[i] + 8);
    } else if (std::strncmp(argv[i], "--seed=", 7) == 0) {
      seedBase = std::strtoull(argv[i] + 7, nullptr, 10);
    } else if (std::strncmp(argv[i], "--threads=", 10) == 0) {
      threads = std::atoi(argv[i] + 10);
    } else if (std::strncmp(argv[i], "--mode=", 7) == 0) {
      modeName = argv[i] + 7;
    } else if (std::strncmp(argv[i], "--regime=", 9) == 0) {
      onlyRegime = argv[i] + 9;
    }
  }

  ModeSpec mode{};
  if (modeName == "eval") {
    mode = {"eval", 0, 0, 12, false};
  } else if (modeName == "exp2" || modeName == "fast49") {
    mode = {modeName.c_str(), 49, 2, 12, false};
  } else if (modeName == "exp3") {
    mode = {"exp3", 343, 3, 12, false};
  } else if (modeName == "tmt6") {
    mode = {"tmt6", 1200, 6, -1, false};
  } else if (modeName == "nnb7t_exp4") {
    mode = {"nnb7t_exp4", 1200, 4, -1, true};
  } else {
    std::fprintf(stderr, "Unknown mode: %s\n", modeName.c_str());
    return 1;
  }

  const std::vector<RegimeSpec> regimes = {
      {"10Hz_L19_NNB", "X.....", 19, 100, true, false, AGGRO},
      {"10Hz_L18_NNB", "X.....", 18, 130, true, false, AGGRO},
      {"10Hz_L18_NB", "X.....", 18, 130, true, true, AGGRO},
      {"12Hz_L19_NB", "X....", 19, 100, true, true, AGGRO},
      {"20Hz_L19_NB", "X..", 19, 100, true, true, AGGRO},
      {"20Hz_L29_NB", "X..", 29, 100, true, true, AGGRO},
      {"30Hz_L19_NB_230", "X.", 19, 230, true, true, AGGRO},
      {"10Hz_18to29_NB", "X.....", 18, 230, false, true, AGGRO},
      {"10Hz_18to29_NNB", "X.....", 18, 230, false, false, AGGRO},
  };

  std::printf("ShipGate mode=%s games=%d seed=%llu threads=%d\n", mode.name, numGames,
              static_cast<unsigned long long>(seedBase), threads);
  std::printf("%-18s | %10s +- %6s | %6s | %6s | %7s | %7s | %8s\n", "Regime", "MeanScore", "SE",
              "Goal%", "TRT%", "Lines", "ms/mv", "p95ms");
  std::printf("--------------------------------------------------------------------------------\n");
  std::fflush(stdout);

  for (const RegimeSpec &reg : regimes) {
    if (!onlyRegime.empty() && onlyRegime != reg.name) {
      continue;
    }
    const int effThreads = mode.useNnbPrecompute7T ? 1 : std::max(1, std::min(threads, numGames));
    std::vector<GameMetrics> results(static_cast<size_t>(numGames));
    std::atomic<int> nextIdx{0};

    auto worker = [&]() {
      while (true) {
        const int g = nextIdx.fetch_add(1, std::memory_order_relaxed);
        if (g >= numGames) {
          break;
        }
        results[static_cast<size_t>(g)] =
            runOneGame(reg, mode, seedBase + static_cast<uint64_t>(g));
      }
    };

    if (effThreads == 1) {
      worker();
    } else {
      std::vector<std::thread> pool;
      pool.reserve(static_cast<size_t>(effThreads));
      for (int t = 0; t < effThreads; ++t) {
        pool.emplace_back(worker);
      }
      for (auto &th : pool) {
        th.join();
      }
    }

    double sumScore = 0.0;
    double sumLines = 0.0;
    int goals = 0;
    long long totTet = 0;
    long long totClr = 0;
    double totMs = 0.0;
    long long totPieces = 0;
    std::vector<double> allMoveMs;
    for (const auto &r : results) {
      sumScore += r.score;
      sumLines += r.lines;
      if (r.survivedGoal) {
        goals++;
      }
      totTet += r.tetrises;
      totClr += r.totalCleared;
      totMs += r.msTotal;
      totPieces += r.pieces;
      allMoveMs.insert(allMoveMs.end(), r.moveMs.begin(), r.moveMs.end());
    }
    const double mean = sumScore / numGames;
    double var = 0.0;
    for (const auto &r : results) {
      const double d = r.score - mean;
      var += d * d;
    }
    const double se = (numGames > 1) ? std::sqrt((var / (numGames - 1)) / numGames) : 0.0;
    const double goalPct = 100.0 * static_cast<double>(goals) / numGames;
    const double trtPct = (totClr > 0) ? (100.0 * static_cast<double>(totTet) / totClr) : 0.0;
    const double avgMs = (totPieces > 0) ? (totMs / totPieces) : 0.0;
    double p95 = 0.0;
    if (!allMoveMs.empty()) {
      std::sort(allMoveMs.begin(), allMoveMs.end());
      p95 = allMoveMs[static_cast<size_t>(0.95 * static_cast<double>(allMoveMs.size() - 1))];
    }
    std::printf("%-18s | %10.0f +- %6.0f | %5.1f%% | %5.1f%% | %7.1f | %7.2f | %7.2f\n", reg.name,
                mean, se, goalPct, trtPct, sumLines / numGames, avgMs, p95);
    std::fflush(stdout);
  }
  return 0;
}
