// Phase 0 Step 0.4: Multi-regime paired baseline harness for production src/backend/.
//
// Evaluates current production StackRabbit (eval.cpp / playout.cpp / tournament_search.cpp)
// across the speed/level ladder on deterministic NES piece sequences (seed = 30,000,000):
//   - 10 Hz L19 NNB (0->100), 10 Hz L19 NB (0->100)
//   - 10 Hz L18 NNB (0->130), 10 Hz L18 NB (0->130)
//   - 12 Hz L19 NB (0->100), 15 Hz L19 NB (0->100), 20 Hz L19 NB (0->100)
//   - 30 Hz L19 NB (full19 0->230)
//   - 20 Hz L29 NB (0->100), 30 Hz L29 NB (0->100)
//   - Full 18->29 NB (10 Hz 0->230)
//
// Supports configurable search modes:
//   - "eval"    : playoutLength=0 (pure 1-ply NNB or 2-ply NB fastEval)
//   - "fast49"  : playoutCount=49, playoutLength=2, pruningBreadth=20 (standard fast mode)
//   - "tmt6"    : tournament mode pruningBreadth=-1, playoutCount=1200, playoutLength=6
//
// Compile:
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror -pthread \
//     -I experimental/das_tablebase experimental/cpp_distill/bench_cpp_agent.cpp \
//     -o build/cpp_distill/bench_cpp_agent

#include "../das_tablebase/eval_adapter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

struct SearchSpec {
  const char *name;
  int playoutCount;
  int playoutLength;
  int pruningBreadth; // >= 0 legacy, -1 tournament fixed playout count
};

struct GameMetrics {
  double score = 0.0;
  int lines = 0;
  int pieces = 0;
  int tetrises = 0;
  int totalCleared = 0;
  bool survivedGoal = false;
  double msTotal = 0.0;
};

static int nesPointsForClear(int linesCleared, int levelAfter) noexcept {
  static constexpr int kBase[5] = {0, 40, 100, 300, 1200};
  if (linesCleared < 1 || linesCleared > 4) return 0;
  return kBase[linesCleared] * (levelAfter + 1);
}

static GameMetrics runOneGame(const RegimeSpec &reg, const SearchSpec &srch, uint64_t gameSeed) {
  GameMetrics gm{};
  PieceRangeContext lookup[4] = {
      getPieceRangeContext(reg.timeline, 1, /*gravityDoubled=*/true),
      getPieceRangeContext(reg.timeline, 1, /*gravityDoubled=*/false),
      getPieceRangeContext(reg.timeline, 2, /*gravityDoubled=*/false),
      getPieceRangeContext(reg.timeline, 3, /*gravityDoubled=*/false),
  };

  GameState gs{};
  gs.level = reg.startLevel;
  gs.lines = 0;

  das::Rng rng(gameSeed);
  int curPieceIdx = rng.sampleOpeningPiece(das::RngMode::Nes);
  int nextPieceIdx = rng.sampleNextPiece(das::RngMode::Nes, curPieceIdx);

  const auto tStart = std::chrono::steady_clock::now();
  constexpr int kMaxPieces = 1500;

  for (int mv = 0; mv < kMaxPieces && gs.lines < reg.maxLines; ++mv) {
    const EvalContext ctx =
        getEvalContext(gs, lookup, /*useTestWeights=*/false, reg.aggro);
    auto holes = updateSurfaceAndHoles(gs.surfaceArray, gs.board,
                                       ctx.countWellHoles ? -1 : ctx.wellColumn, ctx.aiMode == DIG);
    gs.numTrueHoles = holes.first;
    gs.numPartialHoles = holes.second;

    const Piece *curPiece = &PIECE_LIST[curPieceIdx];
    const Piece *nextPiece = reg.hasNextBox ? &PIECE_LIST[nextPieceIdx] : nullptr;

    LockLocation chosen = NULL_LOCK_LOCATION;
    if (srch.pruningBreadth == -1) {
      // Tournament mode via getLockValueLookupTournament (1-ply or 2-ply).
      // For NNB (nextPiece == nullptr), fall back to playOneMove with equivalent legacy breadth
      // because getLockValueLookupTournament takes 1-ply possibilities directly via
      // searchDepth1 + getLockValueLookupTournamentFromPossibilities.
      std::vector<Possibility> poss;
      const Piece *lastSeen = nullptr;
      if (nextPiece == nullptr) {
        searchDepth1(gs, curPiece, &ctx, poss, false);
        lastSeen = curPiece;
      } else {
        searchDepth2(gs, curPiece, nextPiece, /*firstPieceDasCharge=*/-1,
                     /*secondPieceDasCharge=*/-1, ctx.pieceRangeContext.inputFrameTimeline, &ctx,
                     poss, false);
        lastSeen = nextPiece;
      }
      if (!poss.empty()) {
        const SearchBudget budget = SearchBudget::fromPlayoutCount(-1, srch.playoutCount);
        auto valueMap = getLockValueLookupTournamentFromPossibilities(
            poss, lastSeen, srch.playoutLength, budget, &ctx, lookup, nullptr);
        float bestVal = FLOAT_MIN;
        bool found = false;
        for (const Possibility &p : poss) {
          const std::string key = encodeLockPosition(p.firstPlacement);
          auto it = valueMap.find(key);
          if (it != valueMap.end() && (!found || it->second > bestVal)) {
            found = true;
            bestVal = it->second;
            chosen = p.firstPlacement;
          }
        }
      }
    } else {
      chosen = playOneMove(gs, curPiece, nextPiece, srch.pruningBreadth, srch.playoutCount,
                           srch.playoutLength, &ctx, lookup, nullptr);
    }

    if (chosen.x == NONE) {
      break; // Topped out
    }

    const LockPlacement lp{chosen.x, chosen.y, chosen.rotationIndex, -1, NO_TUCK_NOTATION,
                           curPiece};
    GameState nextState = advanceGameState(gs, lp, &ctx);
    const int cleared = nextState.lines - gs.lines;
    const int nextLevel = reg.stationaryLevel ? reg.startLevel : nextState.level;
    gm.score += static_cast<double>(nesPointsForClear(cleared, nextLevel));
    gm.totalCleared += cleared;
    if (cleared == 4) gm.tetrises++;
    gm.pieces++;

    // Rebuild clean canonical GameState (matching production main.cpp per-turn state rebuild)
    GameState rebuilt{};
    rebuilt.level = nextLevel;
    rebuilt.lines = nextState.lines;
    for (int r = 0; r < 20; ++r) {
      rebuilt.board[r] = nextState.board[r] & FULL_ROW;
    }
    getSurfaceArray(rebuilt.board, rebuilt.surfaceArray);
    auto h1 = updateSurfaceAndHoles(rebuilt.surfaceArray, rebuilt.board, WELL_COLUMN, false);
    rebuilt.numTrueHoles = h1.first;
    rebuilt.numPartialHoles = h1.second;
    gs = rebuilt;

    curPieceIdx = nextPieceIdx;
    nextPieceIdx = rng.sampleNextPiece(das::RngMode::Nes, curPieceIdx);
  }

  const auto tEnd = std::chrono::steady_clock::now();
  gm.lines = gs.lines;
  gm.survivedGoal = (gs.lines >= reg.maxLines);
  gm.msTotal = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
  return gm;
}

static void runRegimeSuite(const RegimeSpec &reg, const SearchSpec &srch, int numGames,
                           uint64_t baseSeed, int numThreads) {
  std::vector<GameMetrics> results(static_cast<size_t>(numGames));
  std::atomic<int> nextIdx{0};

  const auto wall0 = std::chrono::steady_clock::now();
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(numThreads));
  for (int t = 0; t < numThreads; ++t) {
    workers.emplace_back([&]() {
      while (true) {
        const int g = nextIdx.fetch_add(1, std::memory_order_relaxed);
        if (g >= numGames) break;
        const uint64_t gSeed =
            das::detail::splitmix64Mix(baseSeed + static_cast<uint64_t>(g) * 0x9E3779B97F4A7C15ULL);
        results[static_cast<size_t>(g)] = runOneGame(reg, srch, gSeed);
      }
    });
  }
  for (auto &w : workers) w.join();
  const double wallSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();

  std::vector<double> scores;
  scores.reserve(static_cast<size_t>(numGames));
  double sumScore = 0.0;
  int surv = 0;
  long long totalPieces = 0;
  long long totalCleared = 0;
  long long totalTetrises = 0;
  double totalCpuMs = 0.0;
  for (const auto &r : results) {
    scores.push_back(r.score);
    sumScore += r.score;
    if (r.survivedGoal) surv++;
    totalPieces += r.pieces;
    totalCleared += r.totalCleared;
    totalTetrises += r.tetrises;
    totalCpuMs += r.msTotal;
  }
  const double mean = sumScore / numGames;
  double var = 0.0;
  for (double sc : scores) {
    const double d = sc - mean;
    var += d * d;
  }
  const double se = (numGames > 1) ? std::sqrt(var / (numGames - 1) / numGames) : 0.0;
  std::sort(scores.begin(), scores.end());
  const double med = scores[static_cast<size_t>(numGames / 2)];
  const double trt =
      (totalCleared > 0) ? (400.0 * static_cast<double>(totalTetrises) / totalCleared) : 0.0;
  const double msPerMove1T = (totalPieces > 0) ? (totalCpuMs / totalPieces) : 0.0;

  std::printf("%-24s | %-7s | mean=%9.0f +- %5.0f | med=%9.0f | goal=%5.1f%% | trt=%5.1f%% | "
              "1T=%5.2f ms/mv | wall=%5.1fs\n",
              reg.name, srch.name, mean, se, med, 100.0 * surv / numGames, trt, msPerMove1T,
              wallSec);
  std::fflush(stdout);
}

} // namespace

int main(int argc, char **argv) {
  int numGames = 200;
  int numThreads = 10;
  uint64_t seed = 30000000ULL;
  std::string modeFilter = "all";

  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--games=", 8) == 0) numGames = std::atoi(argv[i] + 8);
    else if (std::strncmp(argv[i], "--threads=", 10) == 0) numThreads = std::atoi(argv[i] + 10);
    else if (std::strncmp(argv[i], "--seed=", 7) == 0) seed = std::strtoull(argv[i] + 7, nullptr, 10);
    else if (std::strncmp(argv[i], "--mode=", 7) == 0) modeFilter = argv[i] + 7;
  }

  const std::vector<RegimeSpec> regimes = {
      {"10Hz L19 NNB (0->100)", "X.....", 19, 100, true, false, AGGRO},
      {"10Hz L19 NB  (0->100)", "X.....", 19, 100, true, true, AGGRO},
      {"10Hz L18 NNB (0->130)", "X.....", 18, 130, true, false, AGGRO},
      {"10Hz L18 NB  (0->130)", "X.....", 18, 130, true, true, AGGRO},
      {"12Hz L19 NB  (0->100)", "X....", 19, 100, true, true, AGGRO},
      {"15Hz L19 NB  (0->100)", "X...", 19, 100, true, true, AGGRO},
      {"20Hz L19 NB  (0->100)", "X..", 19, 100, true, true, AGGRO},
      {"30Hz L19 NB  (full19)", "X.", 19, 230, false, true, AGGRO},
      {"20Hz L29 NB  (0->100)", "X..", 29, 100, true, true, AGGRO},
      {"30Hz L29 NB  (0->100)", "X.", 29, 100, true, true, AGGRO},
      {"10Hz 18->29  (0->230)", "X.....", 18, 230, false, true, AGGRO},
  };

  std::vector<SearchSpec> searches;
  if (modeFilter == "all" || modeFilter == "eval") {
    searches.push_back({"eval0", 0, 0, 0});
  }
  if (modeFilter == "all" || modeFilter == "fast49") {
    searches.push_back({"fast49", 49, 2, 20});
  }
  if (modeFilter == "all" || modeFilter == "tmt6") {
    searches.push_back({"tmt6", 1200, 6, -1});
  }

  std::printf("Production C++ Multi-Regime Baseline (games=%d, seed=%llu, threads=%d)\n", numGames,
              static_cast<unsigned long long>(seed), numThreads);
  std::printf("--------------------------------------------------------------------------------"
              "-----------------------------------\n");
  for (const auto &srch : searches) {
    for (const auto &reg : regimes) {
      runRegimeSuite(reg, srch, numGames, seed, numThreads);
    }
    std::printf("------------------------------------------------------------------------------"
                "-------------------------------------\n");
  }
  return 0;
}
