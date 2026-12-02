// benchmark_nnb_20row.cpp — Fixed-seed paired benchmark CLI for 20-row No-Next-Box
// (no mid-air adjustments, 10 Hz pure DAS).
// Supports:
//   - eval1ply  : production StackRabbit 1-ply eval.cpp (10 Hz pure DAS)
//   - tbnn-nnb  : Hybrid SRTBN002 + SRNNN002 (or Standalone SRNNN002 / TB-only), with optional
//                 --allout-ply2-top-k 2-ply expectimax, --allout-ply3-beam selective 3-ply rescue,
//                 and --project-scalar-nn.
// Reports exact stationary NES scores, goal/survival, TRT, TB hit %, allOut %, wall ms/move,
// and empirical discounted PerLine (gamma=0.975 and 0.985) returns for PerPiece -> PerLine scaling.

#include "nnb_cli_utils.hpp"
#include "nnb_eval_20row.hpp"
#include "nnb_io_20row.hpp"
#include "nnb_nnue_20row.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

enum class NnbBenchAgent {
  Eval1Ply,
  TbNnNnb,
};

void printUsage(FILE *stream, const char *prog) {
  fprintf(stream,
          "Usage: %s --agent=eval1ply|tbnn-nnb --rng=nes|uniform [options]\n"
          "  --tb=PATH                  SRTBN002 tablebase (tbnn-nnb)\n"
          "  --nn=PATH                  SRNNN002 NNUE (tbnn-nnb)\n"
          "  --project-scalar-nn        Evaluate a 7-out NNUE with stationary pi weights\n"
          "  --out-margin=F             Mixed IN/OUT safety margin (default 0.15)\n"
          "  --allout-ply2-top-k=K|all  2-ply expectimax on allOut turns (0=off [default], "
          "K=top-K, all=all legal moves)\n"
          "  --allout-ply3-beam=K1xK2   Selective 3-ply beam on allOut ply-2 TB-misses "
          "(0x0=off [default]; requires --allout-ply2-top-k >= K1; 1<=K1<=%d, 1<=K2<=%d)\n"
          "  --gamma=F                  Discount factor when NN-only (default from TB or 0.975)\n"
          "  --discount-mode=piece|line Discount mode when NN-only (default from TB or line)\n"
          "  --level=19|18              Stationary level (default 19)\n"
          "  --max-lines=N              Goal/cap lines (default 100 L19 / 130 L18; 0=uncapped)\n"
          "  --max-pieces=N             Max pieces per game (default 2000)\n"
          "  --aggro=safe|aggro|hyper   eval.cpp aggression when eval1ply (default aggro)\n"
          "  --games=N                  Number of paired games (default 2000)\n"
          "  --seed=U64                 Base RNG seed (default 30000000)\n"
          "  --threads=N                Worker threads (default auto)\n",
          prog, das::nnb::MAX_PLY3_BEAM_K1, das::nnb::MAX_PLY3_BEAM_K2);
}

struct GameOutcome {
  int64_t score = 0;
  int lines = 0;
  int tetrisLines = 0;
  int pieces = 0;
  bool reachedGoal = false;
  uint64_t sumMaxH = 0;
  uint64_t tbHits = 0;
  uint64_t allOutMoves = 0;
  uint64_t ply2Moves = 0;
  uint64_t ply2TbReentries = 0;
  uint64_t ply3Moves = 0;
  uint64_t ply3TbReentries = 0;
  double empPerLine975 = 0.0;
  double empPerLine985 = 0.0;
};

struct MeanAndSe {
  double mean = 0.0;
  double se = 0.0;
};

template <typename Getter>
MeanAndSe computeMeanAndSe(const std::vector<GameOutcome> &outcomes, Getter &&get) noexcept {
  if (outcomes.empty()) {
    return {};
  }
  const double dn = static_cast<double>(outcomes.size());
  double sum = 0.0;
  for (const auto &o : outcomes) {
    sum += get(o);
  }
  const double mean = sum / dn;
  if (outcomes.size() <= 1) {
    return {mean, 0.0};
  }
  double sumSqDiff = 0.0;
  for (const auto &o : outcomes) {
    const double d = get(o) - mean;
    sumSqDiff += d * d;
  }
  return {mean, std::sqrt((sumSqDiff / (dn - 1.0)) / dn)};
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::nnb::cli;

  NnbBenchAgent agent = NnbBenchAgent::TbNnNnb;
  bool hasAgent = false;
  das::RngMode envRng = das::RngMode::Nes;
  bool hasRng = false;
  std::string tbPath;
  std::string nnPath;
  bool projectScalarNn = false;
  double outMargin = 0.15;
  bool hasOutMargin = false;
  int allOutPly2TopK = 0;
  bool hasAllOutPly2 = false;
  int allOutPly3BeamK1 = 0;
  int allOutPly3BeamK2 = 0;
  bool hasAllOutPly3 = false;
  double gamma = 0.975;
  bool hasGamma = false;
  das::DiscountMode discMode = das::DiscountMode::PerLine;
  bool hasDiscMode = false;
  int level = 19;
  bool hasLevel = false;
  int maxLines = -1;
  int maxPieces = 2000;
  AggressionLevel aggro = AGGRO;
  bool hasAggro = false;
  int numGames = 2000;
  uint64_t seed = 30000000ULL;
  int numThreads = 0;
  std::unordered_set<std::string> seenFlags;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    if (arg == "--project-scalar-nn") {
      if (!markUniqueFlag(seenFlags, "--project-scalar-nn")) {
        return 1;
      }
      projectScalarNn = true;
      continue;
    }
    std::string_view val;
    if (tryPrefix(arg, "--agent=", val)) {
      if (!markUniqueFlag(seenFlags, "--agent")) {
        return 1;
      }
      if (val == "eval1ply") {
        agent = NnbBenchAgent::Eval1Ply;
      } else if (val == "tbnn-nnb") {
        agent = NnbBenchAgent::TbNnNnb;
      } else {
        fprintf(stderr, "Error: invalid --agent (expected eval1ply or tbnn-nnb)\n");
        return 1;
      }
      hasAgent = true;
      continue;
    }
    if (tryPrefix(arg, "--rng=", val)) {
      if (!markUniqueFlag(seenFlags, "--rng")) {
        return 1;
      }
      if (!das::parseRngMode(val, envRng)) {
        fprintf(stderr, "Error: invalid --rng (expected nes or uniform)\n");
        return 1;
      }
      hasRng = true;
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
    if (tryPrefix(arg, "--out-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-margin")) {
        return 1;
      }
      if (!parseStrictDouble(val, outMargin) || outMargin < 0.0) {
        fprintf(stderr, "Error: invalid --out-margin\n");
        return 1;
      }
      hasOutMargin = true;
      continue;
    }
    if (tryPrefix(arg, "--allout-ply2-top-k=", val)) {
      if (!markUniqueFlag(seenFlags, "--allout-ply2-top-k")) {
        return 1;
      }
      if (!parseAllOutPly2TopK(val, das::nnb::ALL_OUT_PLY2_ALL_MOVES, allOutPly2TopK)) {
        fprintf(stderr,
                "Error: invalid --allout-ply2-top-k (expected non-negative integer or 'all')\n");
        return 1;
      }
      hasAllOutPly2 = true;
      continue;
    }
    if (tryPrefix(arg, "--allout-ply3-beam=", val)) {
      if (!markUniqueFlag(seenFlags, "--allout-ply3-beam")) {
        return 1;
      }
      if (!parsePly3Beam(val, das::nnb::MAX_PLY3_BEAM_K1, das::nnb::MAX_PLY3_BEAM_K2,
                         allOutPly3BeamK1, allOutPly3BeamK2)) {
        fprintf(stderr,
                "Error: invalid --allout-ply3-beam (expected 0x0 or K1xK2 with 1<=K1<=%d, "
                "1<=K2<=%d)\n",
                das::nnb::MAX_PLY3_BEAM_K1, das::nnb::MAX_PLY3_BEAM_K2);
        return 1;
      }
      hasAllOutPly3 = true;
      continue;
    }
    if (tryPrefix(arg, "--gamma=", val)) {
      if (!markUniqueFlag(seenFlags, "--gamma")) {
        return 1;
      }
      if (!parseStrictDouble(val, gamma) || gamma <= 0.0 || gamma > 1.0) {
        fprintf(stderr, "Error: invalid --gamma\n");
        return 1;
      }
      hasGamma = true;
      continue;
    }
    if (tryPrefix(arg, "--discount-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--discount-mode")) {
        return 1;
      }
      if (!das::parseDiscountMode(val, discMode)) {
        fprintf(stderr, "Error: invalid --discount-mode\n");
        return 1;
      }
      hasDiscMode = true;
      continue;
    }
    if (tryPrefix(arg, "--level=", val)) {
      if (!markUniqueFlag(seenFlags, "--level")) {
        return 1;
      }
      if (!parseStrictInt(val, level) || (level != 18 && level != 19)) {
        fprintf(stderr, "Error: invalid --level (expected 18 or 19)\n");
        return 1;
      }
      hasLevel = true;
      continue;
    }
    if (tryPrefix(arg, "--max-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-lines")) {
        return 1;
      }
      if (!parseStrictInt(val, maxLines) || maxLines < 0) {
        fprintf(stderr, "Error: invalid --max-lines\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--max-pieces=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-pieces")) {
        return 1;
      }
      if (!parseStrictInt(val, maxPieces) || maxPieces <= 0) {
        fprintf(stderr, "Error: invalid --max-pieces\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--aggro=", val)) {
      if (!markUniqueFlag(seenFlags, "--aggro")) {
        return 1;
      }
      if (!das::nnb::parseAggroLevel(val, aggro)) {
        fprintf(stderr, "Error: invalid --aggro (expected safe, aggro, or hyper)\n");
        return 1;
      }
      hasAggro = true;
      continue;
    }
    if (tryPrefix(arg, "--games=", val)) {
      if (!markUniqueFlag(seenFlags, "--games")) {
        return 1;
      }
      if (!parseStrictInt(val, numGames) || numGames <= 0) {
        fprintf(stderr, "Error: invalid --games\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seenFlags, "--seed")) {
        return 1;
      }
      if (!parseStrictInt(val, seed)) {
        fprintf(stderr, "Error: invalid --seed\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seenFlags, "--threads")) {
        return 1;
      }
      if (!parseStrictInt(val, numThreads) || numThreads < 0) {
        fprintf(stderr, "Error: invalid --threads\n");
        return 1;
      }
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return 1;
  }

  if (!hasAgent || !hasRng) {
    fprintf(stderr, "Error: --agent and --rng are required\n");
    return 1;
  }
  if (agent == NnbBenchAgent::Eval1Ply) {
    if (!tbPath.empty()
        || !nnPath.empty()
        || projectScalarNn
        || hasOutMargin
        || hasAllOutPly2
        || hasAllOutPly3
        || hasGamma
        || hasDiscMode) {
      fprintf(stderr,
              "Error: --tb/--nn/--project-scalar-nn/--out-margin/--allout-ply2-top-k/"
              "--allout-ply3-beam/--gamma/--discount-mode cannot be used with --agent=eval1ply\n");
      return 1;
    }
  } else {
    if (hasAggro) {
      fprintf(stderr, "Error: --aggro can only be used with --agent=eval1ply\n");
      return 1;
    }
    if (allOutPly3BeamK1 > 0 && allOutPly2TopK == 0) {
      fprintf(stderr, "Error: --allout-ply3-beam requires --allout-ply2-top-k > 0\n");
      return 1;
    }
    if (allOutPly3BeamK1 > 0 && allOutPly3BeamK1 > allOutPly2TopK) {
      fprintf(stderr, "Error: --allout-ply3-beam K1 (%d) exceeds --allout-ply2-top-k (%d)\n",
              allOutPly3BeamK1, allOutPly2TopK);
      return 1;
    }
    if (tbPath.empty() && nnPath.empty()) {
      fprintf(stderr, "Error: --agent=tbnn-nnb requires at least one of --tb or --nn\n");
      return 1;
    }
  }
  if (numThreads == 0) {
    numThreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }

  std::string err;
  das::nnb::IndexedNnbTablebase tb;
  das::nnb::NnbDasNet nn;
  if (!tbPath.empty()) {
    if (!tb.load(tbPath, &err)) {
      fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
      return 1;
    }
    if (hasLevel && level != tb.level()) {
      fprintf(stderr, "Error: --level (%d) does not match --tb level (%d)\n", level, tb.level());
      return 1;
    }
    if (hasGamma && std::abs(gamma - tb.gamma()) > 1e-9) {
      fprintf(stderr, "Error: --gamma (%.6f) does not match --tb gamma (%.6f)\n", gamma,
              tb.gamma());
      return 1;
    }
    if (hasDiscMode && discMode != tb.discountMode()) {
      fprintf(stderr, "Error: --discount-mode (%s) does not match --tb discount-mode (%s)\n",
              das::discountModeName(discMode), das::discountModeName(tb.discountMode()));
      return 1;
    }
    gamma = tb.gamma();
    discMode = tb.discountMode();
    level = tb.level();
  }
  if (!nnPath.empty()) {
    if (!nn.load(nnPath, &err)) {
      fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
      return 1;
    }
    if (projectScalarNn && !nn.isPiece()) {
      fprintf(stderr, "Error: --project-scalar-nn requires a 7-output (piece) SRNNN002 NNUE\n");
      return 1;
    }
    if (tb.isLoaded()) {
      if (projectScalarNn && !tb.isScalar()) {
        fprintf(stderr, "Error: --project-scalar-nn with --tb requires a Scalar SRTBN002 TB\n");
        return 1;
      }
      if (!projectScalarNn && nn.mode() != tb.mode()) {
        fprintf(stderr, "Error: --nn mode (%s) != --tb mode (%s)\n",
                das::nnb::nnbModeName(nn.mode()), das::nnb::nnbModeName(tb.mode()));
        return 1;
      }
      if (nn.rngMode != tb.rngMode()) {
        fprintf(stderr, "Error: --nn rng (%s) != --tb rng (%s)\n", das::rngModeName(nn.rngMode),
                das::rngModeName(tb.rngMode()));
        return 1;
      }
    }
  } else if (projectScalarNn) {
    fprintf(stderr, "Error: --project-scalar-nn requires --nn\n");
    return 1;
  }

  if (maxLines < 0) {
    maxLines = (level == 18) ? 130 : 100;
  }
  const int goalLines = (level == 18) ? 130 : 100;
  const int gravity = das::getGravity20(level);
  const int64_t levelMult = static_cast<int64_t>(level + 1);
  static constexpr int64_t LINE_CLEAR_BASE[5] = {0, 40, 100, 300, 1200};
  const das::StepDiscountTable20 disc975 =
      das::StepDiscountTable20::make(0.975, das::DiscountMode::PerLine);
  const das::StepDiscountTable20 disc985 =
      das::StepDiscountTable20::make(0.985, das::DiscountMode::PerLine);

  const das::BackendContexts bc = (agent == NnbBenchAgent::Eval1Ply)
                                      ? das::BackendContexts::make10Hz()
                                      : das::BackendContexts{};
  const int evalStartLines = (level == 19) ? 130 : 0;

  std::vector<GameOutcome> outcomes(static_cast<size_t>(numGames));
  const int threads = std::max(1, std::min(numThreads, numGames));
  const auto t0 = std::chrono::steady_clock::now();

  auto recordStep = [&](GameOutcome &out, int lc, int topNonEmptyRow, double &pow975,
                        double &pow985) noexcept {
    out.score += LINE_CLEAR_BASE[lc] * levelMult;
    out.empPerLine975 += pow975 * das::REWARD_NORM_TETRIS[lc];
    out.empPerLine985 += pow985 * das::REWARD_NORM_TETRIS[lc];
    pow975 *= disc975.f[lc];
    pow985 *= disc985.f[lc];
    out.lines += lc;
    if (lc == 4) {
      out.tetrisLines += 4;
    }
    ++out.pieces;
    const int maxH = (topNonEmptyRow < das::BOARD_ROWS) ? (das::BOARD_ROWS - topNonEmptyRow) : 0;
    out.sumMaxH += static_cast<uint64_t>(maxH);
  };

  std::atomic<int> nextGame{0};
  das::detail::PersistentWorkerPool pool(threads);
  pool.run([&](int /*tid*/) {
    das::PlacementList pl;
    std::vector<LockPlacement> evalMoves;
    das::nnb::HybridNnbOptions20 opts{};
    opts.projectScalarNn = projectScalarNn;
    opts.gateNonKeyToZero = false;
    opts.allOutPly2TopK = allOutPly2TopK;
    opts.allOutPly3BeamK1 = allOutPly3BeamK1;
    opts.allOutPly3BeamK2 = allOutPly3BeamK2;

    while (true) {
      const int g = nextGame.fetch_add(1, std::memory_order_relaxed);
      if (g >= numGames) {
        break;
      }
      das::Rng rng(seed + static_cast<uint64_t>(g) * 1009ULL);
      int curPiece = rng.sampleOpeningPiece(envRng);
      GameOutcome out{};
      double pow975 = 1.0;
      double pow985 = 1.0;

      if (agent == NnbBenchAgent::Eval1Ply) {
        GameState st =
            das::board20ToGameState(das::Board20::empty(), level, evalStartLines, bc, aggro);
        for (int step = 0; step < maxPieces; ++step) {
          if (maxLines > 0 && out.lines >= maxLines) {
            break;
          }
          const auto res =
              das::nnb::chooseEval1PlyMove10Hz(st, curPiece, bc, aggro, true, evalMoves);
          if (!res.hasMove) {
            break;
          }
          st = res.afterState;
          const das::Board20 b20 = das::gameStateToBoard20(st);
          recordStep(out, res.linesCleared, b20.topNonEmptyRow, pow975, pow985);
          curPiece = rng.sampleNextPiece(envRng, curPiece);
        }
      } else {
        das::Board20 board = das::Board20::empty();
        for (int step = 0; step < maxPieces; ++step) {
          if (maxLines > 0 && out.lines >= maxLines) {
            break;
          }
          const auto ch = das::nnb::chooseHybridNnbMove20(
              board, curPiece, gravity, gamma, discMode, tb.isLoaded() ? &tb : nullptr,
              nn.isLoaded() ? &nn : nullptr, outMargin, pl, opts);
          if (!ch.hasMove) {
            break;
          }
          if (ch.chosenInTb) {
            ++out.tbHits;
          }
          if (ch.allOut) {
            ++out.allOutMoves;
          }
          if (ch.usedPly2) {
            ++out.ply2Moves;
            if (ch.ply2HasTbBranch) {
              ++out.ply2TbReentries;
            }
          }
          if (ch.usedPly3) {
            ++out.ply3Moves;
            if (ch.ply3HasTbBranch) {
              ++out.ply3TbReentries;
            }
          }
          board = ch.afterBoard;
          recordStep(out, static_cast<int>(ch.linesCleared), board.topNonEmptyRow, pow975, pow985);
          curPiece = rng.sampleNextPiece(envRng, curPiece);
        }
      }
      out.reachedGoal = (out.lines >= goalLines);
      outcomes[static_cast<size_t>(g)] = out;
    }
  });

  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  std::vector<int64_t> scores(static_cast<size_t>(numGames));
  uint64_t totalLines = 0, totalTetrisLines = 0, totalPieces = 0;
  uint64_t totalMaxH = 0, totalTbHits = 0, totalAllOut = 0, totalPly2 = 0, totalPly2TbReentry = 0;
  uint64_t totalPly3 = 0, totalPly3TbReentry = 0;
  int goalCount = 0;

  for (int g = 0; g < numGames; ++g) {
    const auto &o = outcomes[static_cast<size_t>(g)];
    scores[static_cast<size_t>(g)] = o.score;
    totalLines += static_cast<uint64_t>(o.lines);
    totalTetrisLines += static_cast<uint64_t>(o.tetrisLines);
    totalPieces += static_cast<uint64_t>(o.pieces);
    totalMaxH += o.sumMaxH;
    totalTbHits += o.tbHits;
    totalAllOut += o.allOutMoves;
    totalPly2 += o.ply2Moves;
    totalPly2TbReentry += o.ply2TbReentries;
    totalPly3 += o.ply3Moves;
    totalPly3TbReentry += o.ply3TbReentries;
    if (o.reachedGoal) {
      ++goalCount;
    }
  }
  std::sort(scores.begin(), scores.end());
  const double dn = static_cast<double>(numGames);
  const auto scoreStats =
      computeMeanAndSe(outcomes, [](const GameOutcome &o) { return static_cast<double>(o.score); });
  const auto emp975Stats =
      computeMeanAndSe(outcomes, [](const GameOutcome &o) { return o.empPerLine975; });
  const auto emp985Stats =
      computeMeanAndSe(outcomes, [](const GameOutcome &o) { return o.empPerLine985; });

  const int64_t median = scores[static_cast<size_t>(numGames / 2)];
  const int64_t p90 = scores[static_cast<size_t>(std::min<int64_t>(
      static_cast<int64_t>(numGames) - 1, (static_cast<int64_t>(numGames) * 9) / 10))];
  const int64_t maxScore = scores.back();
  const double normT = scoreStats.mean / static_cast<double>(1200 * levelMult);
  const double trtPct =
      (totalLines > 0) ? (100.0 * static_cast<double>(totalTetrisLines) / totalLines) : 0.0;
  const double hitPct =
      (totalPieces > 0) ? (100.0 * static_cast<double>(totalTbHits) / totalPieces) : 0.0;
  const double allOutPct =
      (totalPieces > 0) ? (100.0 * static_cast<double>(totalAllOut) / totalPieces) : 0.0;
  const double ply2ReentryPct =
      (totalPly2 > 0) ? (100.0 * static_cast<double>(totalPly2TbReentry) / totalPly2) : 0.0;
  const double ply3Pct =
      (totalPieces > 0) ? (100.0 * static_cast<double>(totalPly3) / totalPieces) : 0.0;
  const double ply3ReentryPct =
      (totalPly3 > 0) ? (100.0 * static_cast<double>(totalPly3TbReentry) / totalPly3) : 0.0;
  const double avgMaxH = (totalPieces > 0) ? (static_cast<double>(totalMaxH) / totalPieces) : 0.0;
  const double msPerMove =
      (totalPieces > 0) ? (1000.0 * elapsed / static_cast<double>(totalPieces)) : 0.0;
  std::string searchTag;
  const std::string ply2Part =
      formatAllOutPly2Tag(allOutPly2TopK, das::nnb::ALL_OUT_PLY2_ALL_MOVES);
  if (!ply2Part.empty()) {
    searchTag = ", " + ply2Part;
  }
  if (allOutPly3BeamK1 > 0) {
    searchTag +=
        ", allOutPly3=" + std::to_string(allOutPly3BeamK1) + "x" + std::to_string(allOutPly3BeamK2);
  }

  if (agent == NnbBenchAgent::Eval1Ply) {
    printf("NNB Bench (eval1ply, aggro=%s, L%d, envRng=%s, maxLines=%d, games=%d, seed=%llu):\n",
           das::nnb::aggroLevelName(aggro), level, das::rngModeName(envRng), maxLines, numGames,
           static_cast<unsigned long long>(seed));
  } else if (tb.isLoaded()) {
    printf("NNB Bench (tbnn-nnb, L%d, envRng=%s, maxLines=%d, games=%d, seed=%llu, m=%.3f%s%s):\n",
           level, das::rngModeName(envRng), maxLines, numGames,
           static_cast<unsigned long long>(seed), outMargin,
           projectScalarNn ? ", projScalarNN" : "", searchTag.c_str());
  } else {
    printf("NNB Bench (tbnn-nnb standaloneNN, L%d, envRng=%s, maxLines=%d, games=%d, "
           "seed=%llu%s%s):\n",
           level, das::rngModeName(envRng), maxLines, numGames,
           static_cast<unsigned long long>(seed), projectScalarNn ? ", projScalarNN" : "",
           searchTag.c_str());
  }
  if (tb.isLoaded()) {
    printf("  TB: mode=%s rng=%s boards=%zu gamma=%.4f [%s] E[V(0)]=%.4f\n",
           das::nnb::nnbModeName(tb.mode()), das::rngModeName(tb.rngMode()), tb.size(), tb.gamma(),
           das::discountModeName(tb.discountMode()), tb.emptyBoardValue());
  }
  if (nn.isLoaded()) {
    printf("  NN: mode=%s rng=%s (fv=%u, %dx%dx%dx%d)\n", das::nnb::nnbModeName(nn.mode()),
           das::rngModeName(nn.rngMode), nn.featureVersion, nn.inDim, nn.h1, nn.h2, nn.outDim);
  }
  printf("  Score: %.1f +/- %.1f (med=%lld p90=%lld max=%lld, normT=%.3f)\n", scoreStats.mean,
         scoreStats.se, static_cast<long long>(median), static_cast<long long>(p90),
         static_cast<long long>(maxScore), normT);
  printf("  Goal(%dl): %.2f%% | Lines: %.2f | Pieces: %.1f | TRT: %.2f%% | avgMaxH: %.2f\n",
         goalLines, 100.0 * goalCount / dn, static_cast<double>(totalLines) / dn,
         static_cast<double>(totalPieces) / dn, trtPct, avgMaxH);
  if (agent == NnbBenchAgent::TbNnNnb && tb.isLoaded()) {
    if (allOutPly3BeamK1 > 0) {
      printf("  TB Hit: %.2f%% | allOut: %.2f%% (ply2AnyTB2=%.2f%%) | ply3: %.2f%% "
             "(ply3AnyTB3=%.2f%%) | Wall: %.2fs (%.4f ms/mv)\n",
             hitPct, allOutPct, ply2ReentryPct, ply3Pct, ply3ReentryPct, elapsed, msPerMove);
    } else if (allOutPly2TopK > 0) {
      printf("  TB Hit: %.2f%% | allOut: %.2f%% (ply2AnyTB2=%.2f%%) | Wall: %.2fs (%.4f ms/mv)\n",
             hitPct, allOutPct, ply2ReentryPct, elapsed, msPerMove);
    } else {
      printf("  TB Hit: %.2f%% | allOut: %.2f%% | Wall: %.2fs (%.4f ms/mv)\n", hitPct, allOutPct,
             elapsed, msPerMove);
    }
  } else if (agent == NnbBenchAgent::TbNnNnb && allOutPly3BeamK1 > 0) {
    printf("  ply3: %.2f%% | Wall: %.2fs (%.4f ms/mv)\n", ply3Pct, elapsed, msPerMove);
  } else {
    printf("  Wall: %.2fs (%.4f ms/mv)\n", elapsed, msPerMove);
  }
  if (maxLines > 0) {
    printf("  empPerLine975 [capped@%dl]: %.4f +/- %.4f | empPerLine985 [capped@%dl]: %.4f +/- "
           "%.4f\n",
           maxLines, emp975Stats.mean, emp975Stats.se, maxLines, emp985Stats.mean, emp985Stats.se);
  } else {
    printf("  empPerLine975 [uncapped]: %.4f +/- %.4f | empPerLine985 [uncapped]: %.4f +/- %.4f\n",
           emp975Stats.mean, emp975Stats.se, emp985Stats.mean, emp985Stats.se);
  }
  return 0;
}
