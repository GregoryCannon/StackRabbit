// generate_20row.cpp — Unified state-set generator (SRSTV002) for 20-row NES Tetris
// (Next-Box and No-Next-Box).
// Supports:
//   - Round 0 seeding via production eval.cpp 2-ply (--seed-eval, NB) or 1-ply
//     (--seed-eval-nnb, NNB)
//   - Next-Box stationary 0-frame TB+NNUE (SRTBV003) and live-RT V_RT+NNUE (SRTBV004 /
//     multi-bucket NN)
//   - Next-Box finite-horizon multi-slice V_RT (--tb-fh SRTBS001 + optional stationary
//     --prefix-tb warm-up)
//   - No-Next-Box stationary 10 Hz V(b, prev) TB+NNUE (SRTBN002 + SRNNN002, optional
//     --allout-ply2-top-k=K|all 2-ply allOut expectimax)
//   - Shared 50/50 exploration + core sibling expansion + 5-tier nn-error eviction
//
// Example (NB Round 0):
//   ./build/generate_20row --seed-eval --level=19 --games=60000 --min-visits=2 \
//       --max-boards=5000000 --epsilon=0.10 --out=experimental/das_tablebase/data/l19/r0.states.bin
//
// Example (NNB Round 2+):
//   ./build/generate_20row --tb=.../r1.nnb.tb.bin --nn=.../r1.nn.bin --allout-ply2-top-k=all \
//       --priority-mode=nn-error --protected-core=100000 --max-boards=5000000 \
//       --games=60000 --epsilon=0.12 --out=.../r2.states.bin

#include "cli_utils_20row.hpp"
#include "eval_adapter.hpp"
#include "nnb_search_20row.hpp"
#include "nnue_20row.hpp"
#include "state_gen_20row.hpp"
#include "tablebase_fh_20row.hpp"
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

namespace {

struct GenCliConfig {
  bool seedEval = false;
  bool seedEvalNnb = false;
  bool hasPlayMode = false;
  das::PlayMode playMode = das::PlayMode::NextBox;
  std::string tbPath;
  std::string tbFhPath;
  std::string nnPath;
  std::string statTbPath;
  std::string prefixTbPath;
  std::string prefixNnPath;
  std::string mergePath;
  std::string outPath;
  size_t minBoards = 0; // Exit nonzero (after saving --out) if outputBoards < minBoards (0 = off)
  AggressionLevel aggro = AGGRO;
  das::StateGenConfig20 gen{};
};

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage: %s --out=PATH [options]\n"
      "  --play-mode=nb|nnb        Explicit play mode (auto-detected from --tb/--nn/--seed-eval*;\n"
      "                            conflicts with model magics or mode-specific flags error out)\n"
      "  --seed-eval               Seed Next-Box states via 2-ply eval.cpp (Round 0 only)\n"
      "  --seed-eval-nnb           Seed No-Next-Box states via 1-ply eval.cpp (Round 0 only)\n"
      "  --tb=PATH                 SRTBV003, SRTBV004, or SRTBN002 tablebase for rollouts &\n"
      "                            nn-error scoring\n"
      "  --tb-fh=PATH              SRTBS001 finite-horizon tablebase for lockstep-band FH "
      "rollouts\n"
      "  --fh-min-line=N           (--tb-fh only) Start line of FH recording window (default "
      "minLines)\n"
      "  --nn=PATH                 SRNNV001 (NB), SRNNF002/SRNNF001/SRNNV001 (--tb-fh), or "
      "SRNNN002 (NNB)\n"
      "  --stat-tb=PATH            (--tb-fh only) Optional SRTBV004 for exact statEmptyVal\n"
      "                            (auto-inherited from --prefix-tb when omitted)\n"
      "  --prefix-tb=PATH          (--tb-fh only) Optional stationary SRTBV004 warm-up prefix so\n"
      "                            games enter fhMinLine on realistic stationary stacks\n"
      "  --prefix-nn=PATH          (--prefix-tb only) Optional stationary SRNNV001 for prefix\n"
      "  --prefix-lines=N          (--prefix-tb only) Warm-up lines before FH window (default 20)\n"
      "  --prefix-margin=F         (--prefix-nn only) Partial-OUT margin in warm-up (default "
      "0.10)\n"
      "  --prefix-empty-frac=F     (--prefix-tb only) Empty-start fraction in [0, 1) (default "
      "0.05)\n"
      "  --merge=PATH              Prior SRSTV002/SRTBV003/SRTBV004/SRTBN002 board set to merge\n"
      "  --merge-mode=pin|compete  How --merge prior boards behave under --max-boards:\n"
      "                            pin (default, for growing prior < max-boards): keep all prior\n"
      "                            boards immune to eviction; compete (for same-cap rounds):\n"
      "                            let visited/sibling boards evict stale/lower-priority prior\n"
      "                            boards while backfilling to --max-boards so size never shrinks\n"
      "  --level=19|18             Stationary level (default 19, or inherited from "
      "--tb/--tb-fh/--nn)\n"
      "  --input-speed=10hz|30hz   Input speed (default 10hz, or inherited from "
      "SRTBV003/SRNNV001;\n"
      "                            30hz is nb stationary 0f and --seed-eval only)\n"
      "  --rng=nes|uniform         RNG mode (default nes, or inherited from --tb/--tb-fh/--nn)\n"
      "  --gamma=F                 Discount factor (default 0.995, or inherited from --tb)\n"
      "  --games=N                 Rollout games (or max games ceiling when --target-boards>0, "
      "default 30000)\n"
      "  --max-lines=N             Line cap per rollout game (default 100 for L19, 130 for L18, "
      "0=uncapped)\n"
      "  --max-pieces=N            Piece cap per rollout game (default 500)\n"
      "  --epsilon=F               Exploration rate (default 0.12)\n"
      "  --top-k=N                 Exploration runner-up beam (default 6)\n"
      "  --out-margin=F            Partial-OUT margin during rollouts (default 0.6 stationary /\n"
      "                            0.05 SRNNF002 / 0.04 SRNNF001)\n"
      "  --allout-ply2-top-k=K|all (NNB only) 2-ply expectimax on greedy allOut moves during "
      "rollouts\n"
      "                            (0=off [default], K=top-K, all=all legal moves)\n"
      "  --min-visits=N            Minimum visit filter (default 2)\n"
      "  --target-boards=N         Stop rollouts early once qualified boards (--merge prior U "
      "{empty} +\n"
      "                            unique rollout boards reaching --min-visits, before siblings) "
      ">= N\n"
      "                            (default 0=off; --games acts as ceiling; may exceed "
      "--max-boards\n"
      "                            to oversample before nn-error eviction)\n"
      "  --min-boards=N            Exit nonzero (after saving --out) if output < N (default "
      "0=off)\n"
      "  --max-boards=N            Output board cap (default 5000000, 0=unlimited)\n"
      "  --sibling-min-visits=N    Expand core siblings on >=N-visit boards (default 4, 0=off)\n"
      "  --priority-mode=visits|nn-error (default visits)\n"
      "  --protected-core=N        Top-N highest-visit boards immune to nn-error eviction (default "
      "500000)\n"
      "  --nn-error-weight=F       Weight on |E[V_tb] - E[V_nn]| (default 2.0)\n"
      "  --err-cap=F               Cap on |E[V_tb] - E[V_nn]| (default 3.0)\n"
      "  --frontier-boost=F        Priority multiplier boost for out-of-TB frontier (default 2.0)\n"
      "  --aggro=safe|aggro|hyper  eval.cpp aggression when --seed-eval / --seed-eval-nnb "
      "(default aggro)\n"
      "  --seed=U64                Base RNG seed (default 10000000)\n"
      "  --threads=N               Worker threads (default auto)\n",
      prog);
}

// Round 0 Next-Box state seeding via read-only 2-ply eval.cpp with epsilon runner-up exploration.
std::vector<das::BoardKey> runSeedEvalGeneration(const GenCliConfig &cli,
                                                 const std::vector<das::BoardKey> &priorBoards,
                                                 das::StateGenStats20 &statsOut) {
  const auto t0 = std::chrono::steady_clock::now();
  statsOut = {};

  const das::BackendContexts bc = das::BackendContexts::make(cli.gen.inputSpeed);
  const int threads = std::max(1, cli.gen.numThreads);
  const int startLines = (cli.gen.level == 19) ? 130 : 0;

  das::ShardedVisitCounter20 counter;
  das::detail::LiveStateGenProgress20 progress(priorBoards, cli.gen, t0);
  std::atomic<int> nextGame{0};
  std::atomic<uint64_t> inKeyMoves{0};

  das::detail::runWorkerPool(threads, static_cast<size_t>(cli.gen.numGames), 16, [&](int tid) {
    std::vector<LockPlacement> m1, m2;
    m1.reserve(64);
    m2.reserve(64);
    das::detail::VisitBatchRecorder20 recorder(counter, progress, tid);

    struct EvalCand {
      float score;
      int lc;
      GameState after;
    };
    std::vector<EvalCand> cands;
    cands.reserve(64);

    while (true) {
      if (recorder.shouldStop())
        break;
      const int g = nextGame.fetch_add(1, std::memory_order_relaxed);
      if (g >= cli.gen.numGames)
        break;

      das::Rng rng(cli.gen.baseSeed + static_cast<uint64_t>(g) * 1009ULL);
      int curP = rng.sampleOpeningPiece(cli.gen.rngMode);
      int nextP = rng.sampleNextPiece(cli.gen.rngMode, curP);
      GameState st =
          das::board20ToGameState(das::Board20::empty(), cli.gen.level, startLines, bc, cli.aggro);
      int totalLines = 0;

      for (int step = 0; step < cli.gen.maxPiecesPerGame; ++step) {
        if (cli.gen.maxLinesPerGame > 0 && totalLines >= cli.gen.maxLinesPerGame)
          break;

        const das::Board20 b20 = das::gameStateToBoard20(st);
        das::BoardKey curKey{};
        const bool hasKey = das::encodeBoardKey(b20.rows(), curKey, b20.topNonEmptyRow);
        recorder.recordStep(hasKey, curKey);

        const EvalContext ctx1 = getEvalContext(st, bc.lookup, false, cli.aggro);
        m1.clear();
        fastMoveSearch(st, &PIECE_LIST[curP], ctx1.pieceRangeContext.inputFrameTimeline, m1);
        if (m1.empty())
          break;

        cands.clear();
        for (const LockPlacement &p1 : m1) {
          GameState after1 = advanceGameState(st, p1, &ctx1);
          after1.level = st.level;
          const int lc1 = after1.lines - st.lines;
          const float r1 = getLineClearFactor(lc1, ctx1.weights, ctx1.shouldRewardLineClears,
                                              st.lines, ctx1.lineoutAt29);
          const EvalContext ctx2 = getEvalContext(after1, bc.lookup, false, cli.aggro);
          m2.clear();
          fastMoveSearch(after1, &PIECE_LIST[nextP], ctx2.pieceRangeContext.inputFrameTimeline, m2);

          float best2 = FLOAT_MIN;
          if (m2.empty()) {
            best2 = -1e6f + r1;
          } else {
            for (const LockPlacement &p2 : m2) {
              GameState after2 = advanceGameState(after1, p2, &ctx2);
              after2.level = st.level;
              const float total = r1 + fastEval(after1, after2, p2, &ctx2, nullptr);
              if (total > best2)
                best2 = total;
            }
          }
          cands.push_back({best2, lc1, after1});
        }

        std::stable_sort(cands.begin(), cands.end(),
                         [](const EvalCand &a, const EvalCand &b) { return a.score > b.score; });

        int pick = 0;
        if (cli.gen.epsilon > 0.0 && cands.size() > 1 && rng.nextUniform01() < cli.gen.epsilon) {
          const int hi =
              std::min<int>(static_cast<int>(cands.size()), std::max(2, cli.gen.exploreTopK));
          pick = 1 + rng.nextInt(hi - 1);
        }

        totalLines += cands[static_cast<size_t>(pick)].lc;
        st =
            das::board20ToGameState(das::gameStateToBoard20(cands[static_cast<size_t>(pick)].after),
                                    cli.gen.level, startLines, bc, cli.aggro);
        curP = nextP;
        nextP = rng.sampleNextPiece(cli.gen.rngMode, curP);
      }
      recorder.finishGame();
    }

    recorder.flush();
    inKeyMoves.fetch_add(recorder.inKeyMoves(), std::memory_order_relaxed);
  });

  std::vector<std::pair<das::BoardKey, uint32_t>> rawEntries = counter.drainAndRelease();
  std::vector<das::BoardKey> emptySiblings;
  return das::detail::finalizeStateGen20(rawEntries, priorBoards, emptySiblings, cli.gen,
                                         static_cast<const das::IndexedDasTablebase *>(nullptr),
                                         nullptr, progress, inKeyMoves.load(), t0, statsOut);
}

// Round 0 No-Next-Box state seeding via 1-ply eval.cpp with epsilon runner-up exploration.
std::vector<das::BoardKey> runSeedEvalNnbGeneration(const GenCliConfig &cli,
                                                    const std::vector<das::BoardKey> &priorBoards,
                                                    das::StateGenStats20 &statsOut) {
  const auto t0 = std::chrono::steady_clock::now();
  statsOut = {};

  const das::BackendContexts bc = das::BackendContexts::make(cli.gen.inputSpeed);
  const int threads = std::max(1, cli.gen.numThreads);
  const int startLines = (cli.gen.level == 19) ? 130 : 0;

  das::ShardedVisitCounter20 counter;
  das::detail::LiveStateGenProgress20 progress(priorBoards, cli.gen, t0);
  std::atomic<int> nextGame{0};
  std::atomic<uint64_t> inKeyMoves{0};

  das::detail::runWorkerPool(threads, static_cast<size_t>(cli.gen.numGames), 16, [&](int tid) {
    das::detail::VisitBatchRecorder20 recorder(counter, progress, tid);
    std::vector<LockPlacement> movesBuf;
    std::vector<std::pair<float, LockPlacement>> scoredMoves;

    while (!recorder.shouldStop()) {
      const int g = nextGame.fetch_add(1, std::memory_order_relaxed);
      if (g >= cli.gen.numGames) {
        break;
      }
      das::Rng rng(cli.gen.baseSeed + static_cast<uint64_t>(g) * 1009ULL);
      GameState st =
          das::board20ToGameState(das::Board20::empty(), cli.gen.level, startLines, bc, cli.aggro);
      int curPiece = rng.sampleOpeningPiece(cli.gen.rngMode);
      int linesClearedTotal = 0;

      for (int step = 0; step < cli.gen.maxPiecesPerGame; ++step) {
        if (cli.gen.maxLinesPerGame > 0 && linesClearedTotal >= cli.gen.maxLinesPerGame) {
          break;
        }
        const bool explore = (cli.gen.epsilon > 0.0 && rng.nextUniform01() < cli.gen.epsilon);
        const auto res =
            das::chooseEval1PlyMove(st, curPiece, bc, cli.aggro, /*stationaryLevel=*/true, movesBuf,
                                    explore ? &scoredMoves : nullptr);
        if (!res.hasMove) {
          break;
        }
        if (explore && scoredMoves.size() > 1) {
          std::stable_sort(scoredMoves.begin(), scoredMoves.end(),
                           [](const auto &a, const auto &b) { return a.first > b.first; });
          const int kLim =
              std::min<int>(std::max(2, cli.gen.exploreTopK), static_cast<int>(scoredMoves.size()));
          const int pick = 1 + static_cast<int>(rng.nextU64() % static_cast<uint64_t>(kLim - 1));
          const EvalContext ctx = getEvalContext(st, bc.lookup, false, cli.aggro);
          GameState after =
              advanceGameState(st, scoredMoves[static_cast<size_t>(pick)].second, &ctx);
          after.level = st.level;
          linesClearedTotal += (after.lines - st.lines);
          st = das::board20ToGameState(das::gameStateToBoard20(after), st.level, st.lines, bc,
                                       cli.aggro);
        } else {
          linesClearedTotal += res.linesCleared;
          st = res.afterState;
        }

        const das::Board20 b20 = das::gameStateToBoard20(st);
        das::BoardKey k{};
        const bool hasKey = das::encodeBoardKey(b20.rows(), k, b20.topNonEmptyRow);
        recorder.recordStep(hasKey, k);
        curPiece = rng.sampleNextPiece(cli.gen.rngMode, curPiece);
      }
      recorder.finishGame();
    }
    recorder.flush();
    inKeyMoves.fetch_add(recorder.inKeyMoves(), std::memory_order_relaxed);
  });

  std::vector<std::pair<das::BoardKey, uint32_t>> rawEntries = counter.drainAndRelease();
  std::vector<das::BoardKey> emptySiblings;
  return das::detail::finalizeStateGen20(rawEntries, priorBoards, emptySiblings, cli.gen,
                                         static_cast<const das::IndexedNnbTablebase *>(nullptr),
                                         nullptr, progress, inKeyMoves.load(), t0, statsOut);
}

bool detectTbPlayMode(const std::string &magic, das::PlayMode &out) noexcept {
  if (magic.size() != 8) {
    return false;
  }
  if (std::memcmp(magic.data(), das::NNB_TB_MAGIC, sizeof(das::NNB_TB_MAGIC)) == 0) {
    out = das::PlayMode::NoNextBox;
    return true;
  }
  if (std::memcmp(magic.data(), das::TABLEBASE_V3_MAGIC, sizeof(das::TABLEBASE_V3_MAGIC)) == 0
      || std::memcmp(magic.data(), das::TABLEBASE_V4_MAGIC, sizeof(das::TABLEBASE_V4_MAGIC)) == 0) {
    out = das::PlayMode::NextBox;
    return true;
  }
  return false;
}

bool detectNnPlayMode(const std::string &magic, das::PlayMode &out) noexcept {
  if (magic.size() != 8) {
    return false;
  }
  if (std::memcmp(magic.data(), das::NN_NNB_FILE_MAGIC, sizeof(das::NN_NNB_FILE_MAGIC)) == 0
      || std::memcmp(magic.data(), das::NN_NNB_FH_FILE_MAGIC, sizeof(das::NN_NNB_FH_FILE_MAGIC))
             == 0) {
    out = das::PlayMode::NoNextBox;
    return true;
  }
  if (std::memcmp(magic.data(), das::NN_FILE_MAGIC, sizeof(das::NN_FILE_MAGIC)) == 0
      || std::memcmp(magic.data(), das::NN_FH_FILE_MAGIC, sizeof(das::NN_FH_FILE_MAGIC)) == 0
      || std::memcmp(magic.data(), das::NN_FH_RAW_FILE_MAGIC, sizeof(das::NN_FH_RAW_FILE_MAGIC))
             == 0) {
    out = das::PlayMode::NextBox;
    return true;
  }
  return false;
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;

  GenCliConfig cli;
  bool hasLevel = false;
  bool hasInputSpeed = false;
  bool hasRng = false;
  bool hasAggro = false;
  bool hasAllOutPly2 = false;
  bool maxLinesSet = false;
  bool gammaSet = false;
  bool gamesSet = false;
  bool mergeModeSet = false;
  bool outMarginSet = false;
  bool hasFhOnlyFlag = false;
  bool hasPrefixOptFlag = false;
  bool hasPrefixMargin = false;
  cli.gen.numThreads = 0;
  std::unordered_set<std::string> seenFlags;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }

    std::string_view val;
    if (arg == "--seed-eval") {
      if (!markUniqueFlag(seenFlags, "--seed-eval")) {
        return 1;
      }
      cli.seedEval = true;
      continue;
    }
    if (arg == "--seed-eval-nnb") {
      if (!markUniqueFlag(seenFlags, "--seed-eval-nnb")) {
        return 1;
      }
      cli.seedEvalNnb = true;
      continue;
    }
    if (tryPrefix(arg, "--play-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--play-mode")) {
        return 1;
      }
      if (!parsePlayMode(val, cli.playMode)) {
        fprintf(stderr, "Error: invalid --play-mode (expected nb or nnb)\n");
        return 1;
      }
      cli.hasPlayMode = true;
      continue;
    }
    if (tryPrefix(arg, "--aggro=", val)) {
      if (!markUniqueFlag(seenFlags, "--aggro")) {
        return 1;
      }
      if (!das::parseAggroLevel(val, cli.aggro)) {
        fprintf(stderr, "Error: invalid --aggro (expected safe, aggro, or hyper)\n");
        return 1;
      }
      hasAggro = true;
      continue;
    }
    if (tryPrefix(arg, "--tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--tb") || !parseNonEmptyPath(val, "--tb", cli.tbPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--tb-fh=", val)) {
      if (!markUniqueFlag(seenFlags, "--tb-fh")
          || !parseNonEmptyPath(val, "--tb-fh", cli.tbFhPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--fh-min-line=", val)) {
      if (!markUniqueFlag(seenFlags, "--fh-min-line")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.fhMinLine)
          || cli.gen.fhMinLine < 0
          || cli.gen.fhMinLine > das::FH_MAX_SUPPORTED_LINES) {
        fprintf(stderr, "Error: invalid --fh-min-line (expected integer in [0, %d])\n",
                das::FH_MAX_SUPPORTED_LINES);
        return 1;
      }
      hasFhOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--stat-tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--stat-tb")
          || !parseNonEmptyPath(val, "--stat-tb", cli.statTbPath)) {
        return 1;
      }
      hasFhOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--prefix-tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-tb")
          || !parseNonEmptyPath(val, "--prefix-tb", cli.prefixTbPath)) {
        return 1;
      }
      hasFhOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--prefix-nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-nn")
          || !parseNonEmptyPath(val, "--prefix-nn", cli.prefixNnPath)) {
        return 1;
      }
      hasFhOnlyFlag = true;
      hasPrefixOptFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--prefix-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-lines")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.prefix.prefixLines) || cli.gen.prefix.prefixLines < 1) {
        fprintf(stderr, "Error: invalid --prefix-lines (expected integer >= 1)\n");
        return 1;
      }
      hasFhOnlyFlag = true;
      hasPrefixOptFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--prefix-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-margin")) {
        return 1;
      }
      if (!parseStrictDouble(val, cli.gen.prefix.outMargin) || cli.gen.prefix.outMargin < 0.0) {
        fprintf(stderr, "Error: invalid --prefix-margin (expected finite value >= 0.0)\n");
        return 1;
      }
      hasFhOnlyFlag = true;
      hasPrefixOptFlag = true;
      hasPrefixMargin = true;
      continue;
    }
    if (tryPrefix(arg, "--prefix-empty-frac=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-empty-frac")) {
        return 1;
      }
      if (!parseStrictDouble(val, cli.gen.prefix.emptyStartFrac)
          || cli.gen.prefix.emptyStartFrac < 0.0
          || cli.gen.prefix.emptyStartFrac >= 1.0) {
        fprintf(stderr, "Error: invalid --prefix-empty-frac (expected finite value in [0, 1))\n");
        return 1;
      }
      hasFhOnlyFlag = true;
      hasPrefixOptFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--nn") || !parseNonEmptyPath(val, "--nn", cli.nnPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--merge=", val)) {
      if (!markUniqueFlag(seenFlags, "--merge")
          || !parseNonEmptyPath(val, "--merge", cli.mergePath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--merge-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--merge-mode")) {
        return 1;
      }
      if (!das::parseMergeMode(val, cli.gen.mergeMode)) {
        fprintf(stderr, "Error: invalid --merge-mode (expected pin or compete)\n");
        return 1;
      }
      mergeModeSet = true;
      continue;
    }
    if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seenFlags, "--out") || !parseNonEmptyPath(val, "--out", cli.outPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--rng=", val)) {
      if (!markUniqueFlag(seenFlags, "--rng")) {
        return 1;
      }
      if (!das::parseRngMode(val, cli.gen.rngMode)) {
        fprintf(stderr, "Error: invalid --rng (expected nes or uniform)\n");
        return 1;
      }
      hasRng = true;
      continue;
    }
    if (tryPrefix(arg, "--priority-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--priority-mode")) {
        return 1;
      }
      if (!das::parseBoardPriorityMode(val, cli.gen.priorityMode)) {
        fprintf(stderr, "Error: invalid --priority-mode (expected visits or nn-error)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--level=", val)) {
      if (!markUniqueFlag(seenFlags, "--level")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.level) || (cli.gen.level != 18 && cli.gen.level != 19)) {
        fprintf(stderr, "Error: invalid --level (expected 18 or 19)\n");
        return 1;
      }
      hasLevel = true;
      continue;
    }
    if (tryPrefix(arg, "--input-speed=", val)) {
      if (!markUniqueFlag(seenFlags, "--input-speed")) {
        return 1;
      }
      if (!das::parseInputSpeed(val, cli.gen.inputSpeed)) {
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
      if (!parseStrictDouble(val, cli.gen.gamma) || cli.gen.gamma <= 0.0 || cli.gen.gamma > 1.0) {
        fprintf(stderr, "Error: invalid --gamma (expected in (0, 1])\n");
        return 1;
      }
      gammaSet = true;
      continue;
    }
    if (tryPrefix(arg, "--games=", val)) {
      if (!markUniqueFlag(seenFlags, "--games")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.numGames) || cli.gen.numGames <= 0) {
        fprintf(stderr, "Error: invalid --games\n");
        return 1;
      }
      gamesSet = true;
      continue;
    }
    if (tryPrefix(arg, "--max-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-lines")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.maxLinesPerGame) || cli.gen.maxLinesPerGame < 0) {
        fprintf(stderr, "Error: invalid --max-lines\n");
        return 1;
      }
      maxLinesSet = true;
      continue;
    }
    if (tryPrefix(arg, "--max-pieces=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-pieces")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.maxPiecesPerGame) || cli.gen.maxPiecesPerGame <= 0) {
        fprintf(stderr, "Error: invalid --max-pieces\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--epsilon=", val)) {
      if (!markUniqueFlag(seenFlags, "--epsilon")) {
        return 1;
      }
      if (!parseStrictDouble(val, cli.gen.epsilon)
          || cli.gen.epsilon < 0.0
          || cli.gen.epsilon > 1.0) {
        fprintf(stderr, "Error: invalid --epsilon (expected in [0, 1])\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--top-k=", val)) {
      if (!markUniqueFlag(seenFlags, "--top-k")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.exploreTopK) || cli.gen.exploreTopK < 1) {
        fprintf(stderr, "Error: invalid --top-k\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--out-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-margin")) {
        return 1;
      }
      if (!parseStrictDouble(val, cli.gen.outMargin) || cli.gen.outMargin < 0.0) {
        fprintf(stderr, "Error: invalid --out-margin\n");
        return 1;
      }
      outMarginSet = true;
      continue;
    }
    if (tryPrefix(arg, "--allout-ply2-top-k=", val)) {
      if (!markUniqueFlag(seenFlags, "--allout-ply2-top-k")) {
        return 1;
      }
      if (!parseAllOutPly2TopK(val, das::ALL_OUT_PLY2_ALL_MOVES, cli.gen.allOutPly2TopK)) {
        fprintf(stderr,
                "Error: invalid --allout-ply2-top-k (expected non-negative integer or 'all')\n");
        return 1;
      }
      hasAllOutPly2 = true;
      continue;
    }
    if (tryPrefix(arg, "--min-visits=", val)) {
      if (!markUniqueFlag(seenFlags, "--min-visits")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.minVisits)) {
        fprintf(stderr, "Error: invalid --min-visits\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--target-boards=", val)) {
      if (!markUniqueFlag(seenFlags, "--target-boards")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.targetBoards)) {
        fprintf(stderr, "Error: invalid --target-boards\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--min-boards=", val)) {
      if (!markUniqueFlag(seenFlags, "--min-boards")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.minBoards)) {
        fprintf(stderr, "Error: invalid --min-boards\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--max-boards=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-boards")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.maxBoards)) {
        fprintf(stderr, "Error: invalid --max-boards\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--sibling-min-visits=", val)) {
      if (!markUniqueFlag(seenFlags, "--sibling-min-visits")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.siblingMinVisits)) {
        fprintf(stderr, "Error: invalid --sibling-min-visits\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--protected-core=", val)) {
      if (!markUniqueFlag(seenFlags, "--protected-core")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.protectedCore)) {
        fprintf(stderr, "Error: invalid --protected-core\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--nn-error-weight=", val)) {
      if (!markUniqueFlag(seenFlags, "--nn-error-weight")) {
        return 1;
      }
      if (!parseStrictDouble(val, cli.gen.nnErrorWeight) || cli.gen.nnErrorWeight < 0.0) {
        fprintf(stderr, "Error: invalid --nn-error-weight\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--err-cap=", val)) {
      if (!markUniqueFlag(seenFlags, "--err-cap")) {
        return 1;
      }
      if (!parseStrictDouble(val, cli.gen.priorityErrCap) || cli.gen.priorityErrCap < 0.0) {
        fprintf(stderr, "Error: invalid --err-cap\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--frontier-boost=", val)) {
      if (!markUniqueFlag(seenFlags, "--frontier-boost")) {
        return 1;
      }
      if (!parseStrictDouble(val, cli.gen.frontierBoost) || cli.gen.frontierBoost < 0.0) {
        fprintf(stderr, "Error: invalid --frontier-boost\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seenFlags, "--seed")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.baseSeed)) {
        fprintf(stderr, "Error: invalid --seed\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seenFlags, "--threads")) {
        return 1;
      }
      if (!parseStrictInt(val, cli.gen.numThreads) || cli.gen.numThreads < 0) {
        fprintf(stderr, "Error: invalid --threads\n");
        return 1;
      }
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return 1;
  }

  if (cli.outPath.empty()) {
    fprintf(stderr, "Error: --out=PATH is required\n");
    return 1;
  }
  const bool hasFh = !cli.tbFhPath.empty();
  const bool anySeedEval = cli.seedEval || cli.seedEvalNnb;
  if (cli.seedEval && cli.seedEvalNnb) {
    fprintf(stderr, "Error: --seed-eval and --seed-eval-nnb are mutually exclusive\n");
    return 1;
  }
  if (anySeedEval && (!cli.tbPath.empty() || !cli.nnPath.empty() || hasFh)) {
    fprintf(stderr,
            "Error: --seed-eval/--seed-eval-nnb are mutually exclusive with --tb, --tb-fh, and "
            "--nn\n");
    return 1;
  }
  if (hasAggro && !anySeedEval) {
    fprintf(stderr, "Error: --aggro can only be used with --seed-eval or --seed-eval-nnb\n");
    return 1;
  }
  if (anySeedEval && hasAllOutPly2) {
    fprintf(stderr, "Error: --allout-ply2-top-k cannot be used with --seed-eval/--seed-eval-nnb\n");
    return 1;
  }
  if (cli.seedEval && cli.hasPlayMode && cli.playMode != das::PlayMode::NextBox) {
    fprintf(stderr,
            "Error: --seed-eval is Next-Box only (use --seed-eval-nnb for --play-mode=nnb)\n");
    return 1;
  }
  if (cli.seedEvalNnb && cli.hasPlayMode && cli.playMode != das::PlayMode::NoNextBox) {
    fprintf(stderr,
            "Error: --seed-eval-nnb is No-Next-Box only (use --seed-eval for --play-mode=nb)\n");
    return 1;
  }
  if (cli.seedEvalNnb && hasInputSpeed && cli.gen.inputSpeed != das::InputSpeed::Hz10) {
    fprintf(stderr, "Error: --input-speed=30hz is not supported with --seed-eval-nnb\n");
    return 1;
  }
  if (hasFh && hasInputSpeed && cli.gen.inputSpeed != das::InputSpeed::Hz10) {
    fprintf(stderr, "Error: --input-speed=30hz is not supported with --tb-fh\n");
    return 1;
  }
  if (hasFh && !cli.tbPath.empty()) {
    fprintf(stderr, "Error: --tb-fh is mutually exclusive with --tb\n");
    return 1;
  }
  if (hasFh && cli.hasPlayMode && cli.playMode == das::PlayMode::NoNextBox) {
    fprintf(stderr, "Error: --tb-fh (SRTBS001) is not supported with --play-mode=nnb\n");
    return 1;
  }
  if (hasFh && hasAllOutPly2) {
    fprintf(stderr, "Error: --allout-ply2-top-k is not valid with --tb-fh\n");
    return 1;
  }
  if (!anySeedEval && cli.tbPath.empty() && cli.nnPath.empty() && !hasFh) {
    fprintf(stderr,
            "Error: specify --seed-eval, --seed-eval-nnb, --tb-fh, OR at least one of --tb / "
            "--nn\n");
    return 1;
  }
  if (hasFhOnlyFlag && !hasFh) {
    fprintf(stderr, "Error: --fh-min-line/--stat-tb/--prefix-* require --tb-fh=PATH\n");
    return 1;
  }
  if (hasPrefixOptFlag && cli.prefixTbPath.empty()) {
    fprintf(stderr, "Error: --prefix-nn/--prefix-lines/--prefix-margin/--prefix-empty-frac "
                    "require --prefix-tb=PATH\n");
    return 1;
  }
  if (hasPrefixMargin && cli.prefixNnPath.empty()) {
    fprintf(stderr, "Error: --prefix-margin requires --prefix-nn=PATH\n");
    return 1;
  }
  if (hasFh && (gammaSet || maxLinesSet)) {
    fprintf(stderr, "Error: --gamma and --max-lines are not valid with --tb-fh "
                    "(use --fh-min-line and the SRTBS001 slice range)\n");
    return 1;
  }
  if (mergeModeSet && cli.mergePath.empty()) {
    fprintf(stderr, "Error: --merge-mode requires --merge=PATH\n");
    return 1;
  }
  if (cli.gen.mergeMode == das::MergeMode::Compete && cli.gen.maxBoards == 0) {
    fprintf(stderr, "Error: --merge-mode=compete requires a finite --max-boards > 0 "
                    "(use --merge-mode=pin for unlimited --max-boards=0)\n");
    return 1;
  }
  if (cli.gen.priorityMode == das::BoardPriorityMode::NnError && cli.nnPath.empty()) {
    fprintf(stderr, "Error: --priority-mode=nn-error requires --nn=PATH\n");
    return 1;
  }
  if (cli.gen.maxBoards > 0 && cli.minBoards > cli.gen.maxBoards) {
    fprintf(stderr, "Error: --min-boards (%zu) must be <= --max-boards (%zu)\n", cli.minBoards,
            cli.gen.maxBoards);
    return 1;
  }
  if (cli.gen.targetBoards > 0 && cli.minBoards > cli.gen.targetBoards) {
    fprintf(stderr, "Error: --min-boards (%zu) must be <= --target-boards (%zu)\n", cli.minBoards,
            cli.gen.targetBoards);
    return 1;
  }
  if (cli.gen.targetBoards > 0 && !gamesSet) {
    fprintf(stderr,
            "Warning: --target-boards=%zu set without --games; using default %d-game ceiling\n",
            cli.gen.targetBoards, cli.gen.numGames);
  }
  if (cli.gen.maxBoards > 0 && cli.gen.targetBoards > cli.gen.maxBoards) {
    fprintf(stderr,
            "Note: --target-boards (%zu) > --max-boards (%zu); oversampling before capping\n",
            cli.gen.targetBoards, cli.gen.maxBoards);
  }
  if (das::detail::isSameFilePath(cli.tbPath, cli.outPath)
      || das::detail::isSameFilePath(cli.tbFhPath, cli.outPath)
      || das::detail::isSameFilePath(cli.nnPath, cli.outPath)
      || das::detail::isSameFilePath(cli.statTbPath, cli.outPath)
      || das::detail::isSameFilePath(cli.prefixTbPath, cli.outPath)
      || das::detail::isSameFilePath(cli.prefixNnPath, cli.outPath)
      || das::detail::isSameFilePath(cli.mergePath, cli.outPath)) {
    fprintf(stderr, "Error: --out must not alias any input tablebase, NNUE, or --merge path\n");
    return 1;
  }

  // Resolve effective play mode and reject any cross-mode model or flag conflicts up front.
  std::string tbMagic;
  std::string nnMagic;
  das::PlayMode effectivePlayMode = das::PlayMode::NextBox;
  if (cli.seedEval) {
    effectivePlayMode = das::PlayMode::NextBox;
  } else if (cli.seedEvalNnb) {
    effectivePlayMode = das::PlayMode::NoNextBox;
  } else if (hasFh) {
    effectivePlayMode = das::PlayMode::NextBox;
  } else {
    bool haveTbMode = false;
    das::PlayMode tbMode = das::PlayMode::NextBox;
    if (!cli.tbPath.empty()) {
      tbMagic = das::peekFileMagic(cli.tbPath);
      if (tbMagic.size() != 8) {
        fprintf(stderr, "Error: failed to open or read 8-byte magic from --tb file: %s\n",
                cli.tbPath.c_str());
        return 1;
      }
      if (tbMagic == std::string(das::TABLEBASE_FH_MAGIC, 8)) {
        fprintf(stderr, "Error: --tb points to an SRTBS001 file (use --tb-fh=PATH instead)\n");
        return 1;
      }
      haveTbMode = detectTbPlayMode(tbMagic, tbMode);
      if (!haveTbMode) {
        fprintf(stderr,
                "Error: unrecognized --tb magic (expected SRTBV003, SRTBV004, or SRTBN002): %s\n",
                cli.tbPath.c_str());
        return 1;
      }
    }
    bool haveNnMode = false;
    das::PlayMode nnMode = das::PlayMode::NextBox;
    if (!cli.nnPath.empty()) {
      nnMagic = das::peekFileMagic(cli.nnPath);
      if (nnMagic.size() != 8) {
        fprintf(stderr, "Error: failed to open or read 8-byte magic from --nn file: %s\n",
                cli.nnPath.c_str());
        return 1;
      }
      haveNnMode = detectNnPlayMode(nnMagic, nnMode);
    }
    if (haveTbMode && haveNnMode && tbMode != nnMode) {
      fprintf(stderr, "Error: --tb play mode (%s) conflicts with --nn play mode (%s)\n",
              das::playModeName(tbMode), das::playModeName(nnMode));
      return 1;
    }
    if (cli.hasPlayMode && haveTbMode && cli.playMode != tbMode) {
      fprintf(stderr, "Error: --play-mode=%s conflicts with --tb play mode (%s)\n",
              das::playModeName(cli.playMode), das::playModeName(tbMode));
      return 1;
    }
    if (cli.hasPlayMode && haveNnMode && cli.playMode != nnMode) {
      fprintf(stderr, "Error: --play-mode=%s conflicts with --nn play mode (%s)\n",
              das::playModeName(cli.playMode), das::playModeName(nnMode));
      return 1;
    }
    if (cli.hasPlayMode) {
      effectivePlayMode = cli.playMode;
    } else if (haveTbMode) {
      effectivePlayMode = tbMode;
    } else if (haveNnMode) {
      effectivePlayMode = nnMode;
    } else {
      effectivePlayMode = das::PlayMode::NextBox;
    }
    if (effectivePlayMode == das::PlayMode::NextBox && hasAllOutPly2) {
      fprintf(stderr, "Error: --allout-ply2-top-k is only valid in No-Next-Box (--play-mode=nnb / "
                      "SRTBN002) mode\n");
      return 1;
    }
    if (effectivePlayMode == das::PlayMode::NoNextBox
        && hasInputSpeed
        && cli.gen.inputSpeed != das::InputSpeed::Hz10) {
      fprintf(stderr,
              "Error: --input-speed=30hz is not supported in No-Next-Box (--play-mode=nnb) mode\n");
      return 1;
    }
  }

  if (!maxLinesSet) {
    cli.gen.maxLinesPerGame = (cli.gen.level == 19) ? 100 : 130;
  }
  if (cli.gen.numThreads == 0) {
    cli.gen.numThreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }

  InputSpeedResolver speedResolver{};
  if (hasInputSpeed) {
    speedResolver.checkOrAdopt(cli.gen.inputSpeed, "--input-speed");
  }
  if (cli.seedEvalNnb || hasFh || effectivePlayMode == das::PlayMode::NoNextBox) {
    if (!speedResolver.checkOrAdopt(das::InputSpeed::Hz10, "mode")) {
      return 1;
    }
  }

  std::vector<das::BoardKey> priorBoards;
  if (!cli.mergePath.empty()) {
    std::string err;
    const std::string mergeMagic = das::peekFileMagic(cli.mergePath);
    if (mergeMagic == std::string(das::TABLEBASE_V3_MAGIC, 8)) {
      das::MappedDasTablebase mergeTbHdr;
      if (!mergeTbHdr.open(cli.mergePath, &err, /*verifyRecords=*/false)) {
        fprintf(stderr, "Error inspecting --merge SRTBV003 header: %s\n", err.c_str());
        return 1;
      }
      if (!speedResolver.checkOrAdopt(mergeTbHdr.inputSpeed(), "--merge (SRTBV003)")) {
        return 1;
      }
    } else if (mergeMagic == std::string(das::TABLEBASE_V4_MAGIC, 8)
               || mergeMagic == std::string(das::NNB_TB_MAGIC, 8)) {
      if (!speedResolver.checkOrAdopt(das::InputSpeed::Hz10, "--merge (10hz TB)")) {
        return 1;
      }
    }
    if (!das::loadInputBoardKeysAnyFormat(cli.mergePath, priorBoards, &err)) {
      fprintf(stderr, "Error loading --merge: %s\n", err.c_str());
      return 1;
    }
    const bool priorHasEmpty =
        std::binary_search(priorBoards.begin(), priorBoards.end(), das::EMPTY_BOARD_KEY);
    const size_t baseQualified = priorBoards.size() + (priorHasEmpty ? 0U : 1U);
    if (cli.gen.mergeMode == das::MergeMode::Pin
        && cli.gen.maxBoards > 0
        && baseQualified >= cli.gen.maxBoards) {
      fprintf(stderr,
              "Error: --merge-mode=pin with %zu prior boards (prior U {empty} = %zu) >= "
              "--max-boards=%zu leaves 0 slots for new boards; pass --merge-mode=compete to let "
              "new boards evict stale/lower-priority prior boards, or raise --max-boards\n",
              priorBoards.size(), baseQualified, cli.gen.maxBoards);
      return 1;
    }
    if (cli.gen.targetBoards > 0 && baseQualified >= cli.gen.targetBoards) {
      fprintf(stderr,
              "Error: --target-boards=%zu is already met by --merge prior (prior U {empty} = %zu); "
              "raise --target-boards above %zu or omit --target-boards for fixed --games\n",
              cli.gen.targetBoards, baseQualified, baseQualified);
      return 1;
    }
    printf("Loaded %zu prior boards from %s (mergeMode=%s)\n", priorBoards.size(),
           cli.mergePath.c_str(), das::mergeModeName(cli.gen.mergeMode));
  }

  das::StateGenStats20 stats{};
  std::vector<das::BoardKey> boards;

  if (cli.seedEval) {
    cli.gen.inputSpeed = speedResolver.resolvedOrDefault();
    printf("Generating Round 0 NB states via 2-ply eval.cpp (L%d, %s, rng=%s, aggro=%s, games=%d, "
           "targetBoards=%zu, eps=%.2f, maxBoards=%zu, threads=%d)...\n",
           cli.gen.level, das::inputSpeedName(cli.gen.inputSpeed),
           das::rngModeName(cli.gen.rngMode), das::aggroLevelName(cli.aggro), cli.gen.numGames,
           cli.gen.targetBoards, cli.gen.epsilon, cli.gen.maxBoards, cli.gen.numThreads);
    fflush(stdout);
    boards = runSeedEvalGeneration(cli, priorBoards, stats);
  } else if (cli.seedEvalNnb) {
    printf("Generating Round 0 NNB states via 1-ply eval.cpp (L%d, rng=%s, aggro=%s, games=%d, "
           "targetBoards=%zu, eps=%.2f, maxBoards=%zu, threads=%d)...\n",
           cli.gen.level, das::rngModeName(cli.gen.rngMode), das::aggroLevelName(cli.aggro),
           cli.gen.numGames, cli.gen.targetBoards, cli.gen.epsilon, cli.gen.maxBoards,
           cli.gen.numThreads);
    fflush(stdout);
    boards = runSeedEvalNnbGeneration(cli, priorBoards, stats);
  } else if (hasFh) {
    std::string err;
    das::MappedFhDasTablebase stagedFhTb;
    if (!stagedFhTb.open(cli.tbFhPath, &err, /*verifyKeys=*/false)) {
      fprintf(stderr, "Error loading SRTBS001 --tb-fh: %s\n", err.c_str());
      return 1;
    }
    if (stagedFhTb.levelBand() != 19) {
      fprintf(stderr,
              "Error: --tb-fh state generation currently supports zero-continuation L19 killscreen "
              "tablebases only (got levelBand=%d)\n",
              stagedFhTb.levelBand());
      return 1;
    }
    if (hasLevel && stagedFhTb.levelBand() != cli.gen.level) {
      fprintf(stderr, "Error: --tb-fh level (%d) does not match --level (%d)\n",
              stagedFhTb.levelBand(), cli.gen.level);
      return 1;
    }
    if (hasRng && stagedFhTb.rngMode() != cli.gen.rngMode) {
      fprintf(stderr, "Error: --tb-fh rng (%s) does not match --rng (%s)\n",
              das::rngModeName(stagedFhTb.rngMode()), das::rngModeName(cli.gen.rngMode));
      return 1;
    }
    cli.gen.level = stagedFhTb.levelBand();
    cli.gen.rngMode = stagedFhTb.rngMode();

    const int fhMinLine = (cli.gen.fhMinLine >= 0) ? cli.gen.fhMinLine : stagedFhTb.minLines();
    if (fhMinLine < stagedFhTb.minLines() || fhMinLine > stagedFhTb.maxLines()) {
      fprintf(stderr, "Error: --fh-min-line=%d outside --tb-fh slice range [%d..%d]\n", fhMinLine,
              stagedFhTb.minLines(), stagedFhTb.maxLines());
      return 1;
    }
    cli.gen.fhMinLine = fhMinLine;
    const int fhK = stagedFhTb.numDasBuckets();

    if (!cli.statTbPath.empty()) {
      das::MappedDasRtTablebase statMapped;
      if (!statMapped.open(cli.statTbPath, &err, /*verifyRecords=*/false)) {
        fprintf(stderr, "Error loading SRTBV004 --stat-tb: %s\n", err.c_str());
        return 1;
      }
      if (statMapped.level() != stagedFhTb.levelBand()
          || statMapped.rngMode() != cli.gen.rngMode
          || statMapped.numDasBuckets() != fhK) {
        fprintf(stderr, "Error: --stat-tb L%d/%s/K=%d does not match --tb-fh L%d/%s/K=%d\n",
                statMapped.level(), das::rngModeName(statMapped.rngMode()),
                statMapped.numDasBuckets(), stagedFhTb.levelBand(),
                das::rngModeName(cli.gen.rngMode), fhK);
        return 1;
      }
      const double ev = statMapped.emptyBoardValue();
      statMapped.close();
      if (!(ev > 0.0) || !std::isfinite(ev)) {
        fprintf(stderr, "Error: --stat-tb has invalid emptyBoardValue (%.5f)\n", ev);
        return 1;
      }
      cli.gen.guideStatEmptyVal = ev;
      printf("Loaded stationary scale from --stat-tb %s (E[V_stat(0,full)]=%.5f)\n",
             cli.statTbPath.c_str(), ev);
    }

    das::MappedDasRtTablebase stagedPrefixTb;
    das::IndexedDasRtTablebase prefixTb;
    das::TinyDasNet prefixNn;
    if (!cli.prefixTbPath.empty()) {
      if (!stagedPrefixTb.open(cli.prefixTbPath, &err, /*verifyRecords=*/false)) {
        fprintf(stderr, "Error loading SRTBV004 --prefix-tb: %s\n", err.c_str());
        return 1;
      }
      if (!cli.prefixNnPath.empty()) {
        if (!prefixNn.loadForMode(cli.prefixNnPath, das::PlayMode::NextBox, &err)) {
          fprintf(stderr, "Error loading --prefix-nn: %s\n", err.c_str());
          return 1;
        }
        if (prefixNn.inputSpeed != das::InputSpeed::Hz10) {
          fprintf(stderr, "Error: --prefix-nn input-speed (%s) is not supported for --tb-fh\n",
                  das::inputSpeedName(prefixNn.inputSpeed));
          return 1;
        }
        if (!das::nnLevelMatches(prefixNn, stagedPrefixTb.level())) {
          fprintf(stderr,
                  "Error: --prefix-nn (fv=%u, level=%u) is incompatible with --prefix-tb L%d\n",
                  prefixNn.featureVersion, static_cast<unsigned>(prefixNn.trainedLevel),
                  stagedPrefixTb.level());
          return 1;
        }
      }
      if (!das::detail::validateFhPrefixInputs(stagedFhTb, &stagedPrefixTb,
                                               prefixNn.isLoaded() ? &prefixNn : nullptr,
                                               cli.gen.prefix, &err)) {
        fprintf(stderr, "Error validating --prefix-tb/--prefix-nn: %s\n", err.c_str());
        return 1;
      }
      if (!(cli.gen.guideStatEmptyVal > 0.0)) {
        cli.gen.guideStatEmptyVal = stagedPrefixTb.emptyBoardValue();
      }
      if (prefixNn.isLoaded()) {
        printf("Loaded prefix NNUE %s (%dx%d, out=%d, fv=%u, SRNNV001, prefixMargin=%.3f)\n",
               cli.prefixNnPath.c_str(), prefixNn.h1, prefixNn.h2, prefixNn.outDim,
               prefixNn.featureVersion, cli.gen.prefix.outMargin);
      }
    }

    das::TinyDasNet nn;
    if (!cli.nnPath.empty()) {
      if (!nn.loadForMode(cli.nnPath, das::PlayMode::NextBox, &err)) {
        fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
        return 1;
      }
      if (nn.inputSpeed != das::InputSpeed::Hz10) {
        fprintf(stderr, "Error: --nn input-speed (%s) is not supported for --tb-fh\n",
                das::inputSpeedName(nn.inputSpeed));
        return 1;
      }
      if (!das::nnLevelMatches(nn, stagedFhTb.levelBand())) {
        fprintf(stderr, "Error: --nn (fv=%u, level=%u) is incompatible with --tb-fh L%d\n",
                nn.featureVersion, static_cast<unsigned>(nn.trainedLevel), stagedFhTb.levelBand());
        return 1;
      }
      if (nn.rngMode != cli.gen.rngMode) {
        fprintf(stderr, "Error: --nn rng (%s) does not match --tb-fh rng (%s)\n",
                das::rngModeName(nn.rngMode), das::rngModeName(cli.gen.rngMode));
        return 1;
      }
      if (!das::nnSupportsDasBuckets(nn, fhK)) {
        fprintf(stderr, "Error: --nn outDim (%d) is incompatible with SRTBS001 K=%d\n", nn.outDim,
                fhK);
        return 1;
      }
      if (!outMarginSet) {
        if (nn.isFhRawPoints) {
          cli.gen.outMargin = 0.05;
        } else if (nn.isHorizonNormalized) {
          cli.gen.outMargin = 0.04;
        }
      }
      printf("Loaded NNUE %s (%dx%d, out=%d, fv=%u, %s, outMargin=%.3f)\n", cli.nnPath.c_str(),
             nn.h1, nn.h2, nn.outDim, nn.featureVersion, nn.formatMagicTag(), cli.gen.outMargin);
    }

    if (stagedPrefixTb.isLoaded()) {
      if (!das::detail::indexAndReleaseMappedPrefixTb(stagedPrefixTb, prefixTb, &err)) {
        fprintf(stderr, "Error indexing SRTBV004 --prefix-tb: %s\n", err.c_str());
        return 1;
      }
      printf("Indexed prefix V_RT TB %s (%llu boards, L%d, K=%d, E[V_stat(0)]=%.5f, "
             "prefixLines=%d, emptyFrac=%.2f)\n",
             cli.prefixTbPath.c_str(), static_cast<unsigned long long>(prefixTb.size()),
             prefixTb.level(), prefixTb.numDasBuckets(), prefixTb.emptyBoardValue(),
             cli.gen.prefix.prefixLines, cli.gen.prefix.emptyStartFrac);
    }

    das::IndexedFhDasTablebase fhTb;
    if (!fhTb.buildFromMapped(std::move(stagedFhTb), &err)) {
      fprintf(stderr, "Error indexing SRTBS001 --tb-fh: %s\n", err.c_str());
      return 1;
    }
    printf("Indexed FH V_RT TB %s (%llu boards, L%d [%d..%d/%d slices, term=%d], K=%d, rt=%uf, "
           "window=[%d..%d])\n",
           cli.tbFhPath.c_str(), static_cast<unsigned long long>(fhTb.size()), fhTb.levelBand(),
           fhTb.minLines(), fhTb.maxLines(), fhTb.numSlices(), fhTb.terminalLines(), fhK,
           fhTb.header().reactionTimeFrames, fhMinLine, fhTb.maxLines());

    const das::DasRtMoveTables tables(das::moveConfigFromHeaderFh(fhTb.header()));
    printf("Generating FH live-RT states (L%d [%d..%d], games=%d, targetBoards=%zu, eps=%.2f, "
           "mode=%s, core=%zu, maxBoards=%zu, threads=%d)...\n",
           fhTb.levelBand(), fhMinLine, fhTb.maxLines(), cli.gen.numGames, cli.gen.targetBoards,
           cli.gen.epsilon, das::boardPriorityModeName(cli.gen.priorityMode), cli.gen.protectedCore,
           cli.gen.maxBoards, cli.gen.numThreads);
    fflush(stdout);
    boards = das::generateStateSetFhRt20(cli.gen, fhTb, tables, nn.isLoaded() ? &nn : nullptr,
                                         prefixTb.isLoaded() ? &prefixTb : nullptr,
                                         prefixNn.isLoaded() ? &prefixNn : nullptr, priorBoards,
                                         stats, [&]() { prefixTb.clear(); });
    prefixTb.clear();
  } else if (effectivePlayMode == das::PlayMode::NoNextBox) {
    std::string err;
    das::IndexedNnbTablebase nnbTb;
    if (!cli.tbPath.empty()) {
      if (!nnbTb.load(cli.tbPath, &err)) {
        fprintf(stderr, "Error loading SRTBN002 --tb: %s\n", err.c_str());
        return 1;
      }
      if (hasLevel && nnbTb.level() != cli.gen.level) {
        fprintf(stderr, "Error: --tb level (%d) does not match --level (%d)\n", nnbTb.level(),
                cli.gen.level);
        return 1;
      }
      if (hasRng && nnbTb.rngMode() != cli.gen.rngMode) {
        fprintf(stderr, "Error: --tb rng (%s) does not match --rng (%s)\n",
                das::rngModeName(nnbTb.rngMode()), das::rngModeName(cli.gen.rngMode));
        return 1;
      }
      if (gammaSet && std::abs(nnbTb.gamma() - cli.gen.gamma) > 1e-9) {
        fprintf(stderr, "Error: --gamma (%.5f) does not match --tb gamma (%.5f)\n", cli.gen.gamma,
                nnbTb.gamma());
        return 1;
      }
      cli.gen.level = nnbTb.level();
      cli.gen.rngMode = nnbTb.rngMode();
      cli.gen.gamma = nnbTb.gamma();
      if (!maxLinesSet) {
        cli.gen.maxLinesPerGame = (cli.gen.level == 19) ? 100 : 130;
      }
      printf("Indexed NNB TB %s (%zu boards, L%d, rng=%s, E[V(0)]=%.4f)\n", cli.tbPath.c_str(),
             nnbTb.size(), nnbTb.level(), das::rngModeName(nnbTb.rngMode()),
             nnbTb.emptyBoardValue());
    }

    das::TinyDasNet nn;
    if (!cli.nnPath.empty()) {
      if (!nn.loadForMode(cli.nnPath, das::PlayMode::NoNextBox, &err)) {
        fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
        return 1;
      }
      if (nn.isFiniteHorizon()) {
        fprintf(stderr, "Error: --nn is an %s finite-horizon net (requires stationary SRNNN002)\n",
                nn.formatMagicTag());
        return 1;
      }
      if (nn.inputSpeed != das::InputSpeed::Hz10) {
        fprintf(stderr, "Error: --nn input-speed (%s) is not supported in No-Next-Box mode\n",
                das::inputSpeedName(nn.inputSpeed));
        return 1;
      }
      if (!nnbTb.isLoaded()) {
        if (!hasRng) {
          cli.gen.rngMode = nn.rngMode;
        }
        if (!hasLevel && (nn.trainedLevel == 18U || nn.trainedLevel == 19U)) {
          cli.gen.level = static_cast<int>(nn.trainedLevel);
          if (!maxLinesSet) {
            cli.gen.maxLinesPerGame = (cli.gen.level == 19) ? 100 : 130;
          }
        }
      }
      if (nn.rngMode != cli.gen.rngMode) {
        fprintf(stderr, "Error: --nn rng (%s) does not match %s (%s)\n",
                das::rngModeName(nn.rngMode), nnbTb.isLoaded() ? "--tb rng" : "CLI --rng",
                das::rngModeName(cli.gen.rngMode));
        return 1;
      }
      if (!das::nnLevelMatches(nn, cli.gen.level)) {
        fprintf(stderr, "Error: --nn (fv=%u, level=%u) is incompatible with L%d\n",
                nn.featureVersion, static_cast<unsigned>(nn.trainedLevel), cli.gen.level);
        return 1;
      }
      printf("Loaded NNB NNUE %s (%dx%d, out=%d, fv=%u, rng=%s)\n", cli.nnPath.c_str(), nn.h1,
             nn.h2, nn.outDim, nn.featureVersion, das::rngModeName(nn.rngMode));
    }

    const std::string ply2Desc =
        formatAllOutPly2Tag(cli.gen.allOutPly2TopK, das::ALL_OUT_PLY2_ALL_MOVES);
    printf("Generating NNB states via TB+NN (L%d, rng=%s, games=%d, targetBoards=%zu, eps=%.2f, "
           "mode=%s, core=%zu, maxBoards=%zu%s%s, threads=%d)...\n",
           cli.gen.level, das::rngModeName(cli.gen.rngMode), cli.gen.numGames, cli.gen.targetBoards,
           cli.gen.epsilon, das::boardPriorityModeName(cli.gen.priorityMode), cli.gen.protectedCore,
           cli.gen.maxBoards, ply2Desc.empty() ? "" : ", ", ply2Desc.c_str(), cli.gen.numThreads);
    fflush(stdout);
    boards = das::generateStateSetNnb20(cli.gen, nnbTb.isLoaded() ? &nnbTb : nullptr,
                                        nn.isLoaded() ? &nn : nullptr, priorBoards, stats);
  } else {
    const bool isRtTb = !cli.tbPath.empty() && (tbMagic == std::string(das::TABLEBASE_V4_MAGIC, 8));
    das::IndexedDasTablebase fastTb;
    das::IndexedDasRtTablebase rtTb;
    if (isRtTb) {
      std::string err;
      if (!rtTb.open(cli.tbPath, &err)) {
        fprintf(stderr, "Error loading SRTBV004 --tb: %s\n", err.c_str());
        return 1;
      }
      if (!speedResolver.checkOrAdopt(das::InputSpeed::Hz10, "--tb (SRTBV004)")) {
        return 1;
      }
      if (hasLevel && rtTb.level() != cli.gen.level) {
        fprintf(stderr, "Error: --tb level (%d) does not match --level (%d)\n", rtTb.level(),
                cli.gen.level);
        return 1;
      }
      if (hasRng && rtTb.rngMode() != cli.gen.rngMode) {
        fprintf(stderr, "Error: --tb rng (%s) does not match --rng (%s)\n",
                das::rngModeName(rtTb.rngMode()), das::rngModeName(cli.gen.rngMode));
        return 1;
      }
      if (gammaSet && std::abs(rtTb.gamma() - cli.gen.gamma) > 1e-9) {
        fprintf(stderr, "Error: --gamma (%.5f) does not match --tb gamma (%.5f)\n", cli.gen.gamma,
                rtTb.gamma());
        return 1;
      }
      cli.gen.level = rtTb.level();
      cli.gen.rngMode = rtTb.rngMode();
      cli.gen.gamma = rtTb.gamma();
      if (!maxLinesSet) {
        cli.gen.maxLinesPerGame = (cli.gen.level == 19) ? 100 : 130;
      }
      printf("Indexed V_RT TB %s (%llu boards, L%d, K=%d, rt=%uf, E[V(0,full)]=%.4f)\n",
             cli.tbPath.c_str(), static_cast<unsigned long long>(rtTb.size()), rtTb.level(),
             rtTb.numDasBuckets(), rtTb.header().reactionTimeFrames, rtTb.emptyBoardValue());
    } else if (!cli.tbPath.empty()) {
      std::string err;
      if (!fastTb.open(cli.tbPath, &err)) {
        fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
        return 1;
      }
      if (hasLevel && fastTb.level() != cli.gen.level) {
        fprintf(stderr, "Error: --tb level (%d) does not match --level (%d)\n", fastTb.level(),
                cli.gen.level);
        return 1;
      }
      if (hasRng && fastTb.rngMode() != cli.gen.rngMode) {
        fprintf(stderr, "Error: --tb rng (%s) does not match --rng (%s)\n",
                das::rngModeName(fastTb.rngMode()), das::rngModeName(cli.gen.rngMode));
        return 1;
      }
      if (gammaSet && std::abs(fastTb.gamma() - cli.gen.gamma) > 1e-9) {
        fprintf(stderr, "Error: --gamma (%.5f) does not match --tb gamma (%.5f)\n", cli.gen.gamma,
                fastTb.gamma());
        return 1;
      }
      if (!speedResolver.checkOrAdopt(fastTb.inputSpeed(), "--tb (SRTBV003)")) {
        return 1;
      }
      cli.gen.level = fastTb.level();
      cli.gen.inputSpeed = speedResolver.resolvedOrDefault();
      cli.gen.rngMode = fastTb.rngMode();
      cli.gen.gamma = fastTb.gamma();
      if (!maxLinesSet) {
        cli.gen.maxLinesPerGame = (cli.gen.level == 19) ? 100 : 130;
      }
      printf("Indexed TB %s (%llu boards, L%d, %s, E[V(0)]=%.4f)\n", cli.tbPath.c_str(),
             static_cast<unsigned long long>(fastTb.size()), fastTb.level(),
             das::inputSpeedName(fastTb.inputSpeed()), fastTb.emptyBoardValue());
    }

    das::TinyDasNet nn;
    if (!cli.nnPath.empty()) {
      std::string err;
      if (!nn.loadForMode(cli.nnPath, das::PlayMode::NextBox, &err)) {
        fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
        return 1;
      }
      if (nn.isFiniteHorizon()) {
        fprintf(stderr, "Error: --nn is an %s finite-horizon net (requires stationary SRNNV001)\n",
                nn.formatMagicTag());
        return 1;
      }
      if (!speedResolver.checkOrAdopt(nn.inputSpeed, "--nn")) {
        return 1;
      }
      cli.gen.inputSpeed = speedResolver.resolvedOrDefault();
      if (!isRtTb && !fastTb.isLoaded()) {
        if (!hasRng) {
          cli.gen.rngMode = nn.rngMode;
        }
        if (!hasLevel && (nn.trainedLevel == 18U || nn.trainedLevel == 19U)) {
          cli.gen.level = static_cast<int>(nn.trainedLevel);
          if (!maxLinesSet) {
            cli.gen.maxLinesPerGame = (cli.gen.level == 19) ? 100 : 130;
          }
        }
      }
      if (nn.rngMode != cli.gen.rngMode) {
        fprintf(stderr, "Error: --nn rng (%s) does not match %s (%s)\n",
                das::rngModeName(nn.rngMode),
                (isRtTb || fastTb.isLoaded()) ? "--tb rng" : "CLI --rng",
                das::rngModeName(cli.gen.rngMode));
        return 1;
      }
      if (!das::nnLevelMatches(nn, cli.gen.level)) {
        fprintf(stderr, "Error: --nn (fv=%u, level=%u) is incompatible with L%d\n",
                nn.featureVersion, static_cast<unsigned>(nn.trainedLevel), cli.gen.level);
        return 1;
      }
      if (isRtTb && !das::nnSupportsDasBuckets(nn, rtTb.numDasBuckets())) {
        fprintf(stderr, "Error: --nn outDim (%d) is incompatible with SRTBV004 K=%d\n", nn.outDim,
                rtTb.numDasBuckets());
        return 1;
      }
      if (fastTb.isLoaded() && nn.outDim > das::NUM_PIECES) {
        fprintf(stderr, "Error: --nn outDim (%d) must be %d when paired with SRTBV003 --tb\n",
                nn.outDim, das::NUM_PIECES);
        return 1;
      }
      printf("Loaded NNUE %s (%dx%d, out=%d, fv=%u, %s, rng=%s)\n", cli.nnPath.c_str(), nn.h1,
             nn.h2, nn.outDim, nn.featureVersion, das::inputSpeedName(nn.inputSpeed),
             das::rngModeName(nn.rngMode));
    }

    const bool useRtGen = isRtTb || (nn.isLoaded() && nn.outDim > das::NUM_PIECES);
    if (useRtGen && cli.gen.inputSpeed != das::InputSpeed::Hz10) {
      fprintf(stderr, "Error: --input-speed=30hz is not supported in live-RT mode\n");
      return 1;
    }
    if (useRtGen) {
      das::MoveSearchConfig mcfg =
          isRtTb ? das::moveConfigFromHeaderV4(rtTb.header()) : das::MoveSearchConfig{};
      mcfg.gravity = das::getGravity20(cli.gen.level);
      const das::DasRtMoveTables tables(mcfg);
      printf("Generating live-RT states via V_RT+NN (L%d, rt=%d, games=%d, targetBoards=%zu, "
             "eps=%.2f, mode=%s, core=%zu, maxBoards=%zu, threads=%d)...\n",
             cli.gen.level, mcfg.reactionTime, cli.gen.numGames, cli.gen.targetBoards,
             cli.gen.epsilon, das::boardPriorityModeName(cli.gen.priorityMode),
             cli.gen.protectedCore, cli.gen.maxBoards, cli.gen.numThreads);
      fflush(stdout);
      boards = das::generateStateSetRt20(cli.gen, rtTb.isLoaded() ? &rtTb : nullptr, tables,
                                         nn.isLoaded() ? &nn : nullptr, priorBoards, stats);
    } else {
      printf("Generating states via TB+NN (L%d, %s, games=%d, targetBoards=%zu, eps=%.2f, mode=%s, "
             "core=%zu, maxBoards=%zu, threads=%d)...\n",
             cli.gen.level, das::inputSpeedName(cli.gen.inputSpeed), cli.gen.numGames,
             cli.gen.targetBoards, cli.gen.epsilon,
             das::boardPriorityModeName(cli.gen.priorityMode), cli.gen.protectedCore,
             cli.gen.maxBoards, cli.gen.numThreads);
      fflush(stdout);
      boards = das::generateStateSetTbNn20(cli.gen, fastTb.isLoaded() ? &fastTb : nullptr,
                                           nn.isLoaded() ? &nn : nullptr, priorBoards, stats);
    }
  }

  std::string writeErr;
  if (!das::writeStatesFileV2(cli.outPath, boards, &writeErr)) {
    fprintf(stderr, "Error writing %s: %s\n", cli.outPath.c_str(), writeErr.c_str());
    return 1;
  }

  const bool belowMin = (cli.minBoards > 0 && boards.size() < cli.minBoards);
  const char *stopReason = (cli.gen.targetBoards == 0) ? "fixed"
                           : stats.targetBoardsReached ? "target-reached"
                                                       : "max-games";
  const double inKeyPct =
      stats.totalMoves ? (100.0 * static_cast<double>(stats.inKeyMoves) / stats.totalMoves) : 0.0;
  std::string ply2Tag;
  const std::string ply2Part =
      formatAllOutPly2Tag(cli.gen.allOutPly2TopK, das::ALL_OUT_PLY2_ALL_MOVES);
  if (!ply2Part.empty()) {
    char buf[96];
    const double ply2Pct = (stats.totalMoves > 0)
                               ? (100.0 * static_cast<double>(stats.ply2Moves) / stats.totalMoves)
                               : 0.0;
    std::snprintf(buf, sizeof(buf), " | %s(%.2f%%)", ply2Part.c_str(), ply2Pct);
    ply2Tag = buf;
  }
  printf("%s generate_20row (%s) -> %s\n"
         "  Games: %d/%d (%s) | Moves: %llu (in-K16: %.2f%%) | rawUnique: %zu | siblings: %zu "
         "(sibFill: %zu)%s | output: %zu (%.1f MB)",
         belowMin ? "PARTIAL" : "DONE", das::playModeName(effectivePlayMode), cli.outPath.c_str(),
         stats.gamesPlayed, cli.gen.numGames, stopReason,
         static_cast<unsigned long long>(stats.totalMoves), inKeyPct, stats.rawUniqueBoards,
         stats.siblingBoardsAdded, stats.siblingFillersKept, ply2Tag.c_str(), stats.outputBoards,
         static_cast<double>(stats.outputBoards * sizeof(das::BoardKey)) / (1024.0 * 1024.0));
  if (!cli.mergePath.empty()) {
    printf(" | priorKept: %zu new: %zu", stats.priorRetained, stats.newBoardsAdmitted);
  }
  printf(" | %.2fs\n", stats.elapsedSeconds);
  const das::StateGenDistribution20 dist = das::computeStateSetDistribution20(boards);
  printf("  Dist: avgMaxH=%.2f | H>=10: %.1f%% | H>=12: %.1f%% | H>=14: %.1f%% | holes>0: %.1f%%\n",
         dist.avgMaxHeight, dist.pctHeightGe10, dist.pctHeightGe12, dist.pctHeightGe14,
         dist.pctWithHoles);
  fflush(stdout);

  if (belowMin) {
    fprintf(stderr,
            "Error: generated %zu boards (< --min-boards=%zu, stop=%s; partial state set SAVED to "
            "%s for --merge resumption); increase --games or adjust filters\n",
            boards.size(), cli.minBoards, stopReason, cli.outPath.c_str());
    return 1;
  }
  return 0;
}
