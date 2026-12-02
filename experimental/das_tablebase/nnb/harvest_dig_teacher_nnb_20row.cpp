// Deterministic parallel harvester for frozen SRDIGT01 digout teacher datasets.
// Captures real messy/allOut decisions across Tier 1 (allOut/ply2TB2), Tier 2 (DoubleMiss/ply3TB3),
// and Tier 3 (TripleMiss) via 2-phase batching (parallel game sim -> exact quota acceptance ->
// parallel per-decision dynamic work-stealing) so 1T == MT is bit-identical with zero over-quota
// labeling waste or multi-decision straggler stalls.
//
// Teacher targets per legal ply-1 move (consistent depth and decision-wide margin scale):
//   - Tier 1 & Tier 3: exact unpruned 2-ply Bellman (evalPostLockExpectimax1Ply) on all playable
//     OUT children (including >=10-hole !fitsKey playable boards).
//   - Tier 2: consistent 3-ply Bellman (evalPostLockExpectimax2PlyBeam, k2 = --tier2-ply3-k2)
//     across all playable OUT children when --tier2-ply3-k2 > 0, else exact 2-ply.
//   - Tier 3: optional TB-grounded Eval-AGGRO paired rollout Q-values (qRollout, --rollout-n).

#include "nnb_cli_utils.hpp"
#include "nnb_dig_teacher_20row.hpp"
#include "nnb_eval_20row.hpp"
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

inline constexpr double TIER1_QUOTA_FRAC = 0.30;
inline constexpr double TIER2_QUOTA_FRAC = 0.30;

inline uint64_t mixSeed64(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31U);
}

inline uint64_t hashBoardPiece(const uint16_t rows[das::BOARD_ROWS], int curPiece) noexcept {
  uint64_t h =
      14695981039346656037ULL ^ static_cast<uint64_t>(curPiece + 1) * 0x9E3779B97F4A7C15ULL;
  for (int r = 0; r < das::BOARD_ROWS; r += 2) {
    const uint64_t w = (static_cast<uint64_t>(rows[r]) << 16U) | static_cast<uint64_t>(rows[r + 1]);
    h ^= w;
    h *= 1099511628211ULL;
  }
  return mixSeed64(h);
}

struct HarvestTeacherConfig {
  std::string outPath;
  double outMargin = 0.05;
  int numDecisions = 40000;
  int maxGames = 100000;
  int maxLines = 100;
  int maxPerGame = 8;
  int minPieceSpacing = 2;
  double exploreFrac = 0.20;
  double exploreEps = 0.15;
  int tier2Ply3K2 = 3;
  int rolloutN = 64;
  int rolloutLen = 10;
  uint64_t seed = 60000000ULL;
  int threads = 1;
};

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage: %s --tb=TB_PATH --nn=NN_PATH --out=OUT_SRDIGT01 [options]\n"
      "  --num-decisions=N  Target messy decisions (30%% T1 / 30%% T2 / 40%% T3; default 40000, "
      "max %llu)\n"
      "  --max-games=N      Hard cap on harvest games (default 100000)\n"
      "  --max-lines=N      Lines per game (default 100 L19 / 130 L18; 0=uncapped)\n"
      "  --max-per-game=N   Max decisions captured per game (default 8)\n"
      "  --min-spacing=N    Min pieces between captures in same game (default 2)\n"
      "  --explore-frac=F   Fraction of games with epsilon exploration (default 0.20)\n"
      "  --explore-eps=F    Epsilon on exploration games (default 0.15)\n"
      "  --out-margin=F     Mixed IN/OUT safety margin (default 0.05)\n"
      "  --tier2-ply3-k2=K  Consistent 3-ply ply-2 width for ALL playable OUT moves on Tier 2 "
      "(default 3; 0=use 2-ply)\n"
      "  --rollout-n=N      Paired Eval-AGGRO rollouts on Tier 3 (default 64; 0=off)\n"
      "  --rollout-len=L    Rollout horizon in pieces (default 10)\n"
      "  --seed=U64         Disjoint harvest base seed (default 60000000)\n"
      "  --threads=N        Worker threads (default auto)\n",
      prog, static_cast<unsigned long long>(das::nnb::DIG_TEACHER_MAX_DECISIONS));
}

struct PendingCapture {
  das::Board20 board = das::Board20::empty();
  int8_t curPiece = 0;
  uint8_t crisisTier = 1U;
  uint32_t sourceGame = 0U;
};

struct LabeledCapture {
  das::nnb::DigTeacherDecisionRec rec{};
  std::vector<das::nnb::DigTeacherMoveRec> moves;
};

// Fast inline 1-ply Eval-AGGRO rollout returning exact TB-grounded Bellman value.
// Uses precomputed ctxDig/ctxStd (exact match to getEvalContext at fixed level/lines) and
// skips board20ToGameState canonicalization per step for 240+ steps/ms rollout throughput.
DAS_NN_NOINLINE double
runOneEvalRolloutTbNn(const GameState &gsStart, double rew1, double dFac1, const int8_t *seq,
                      int horizon, int level, int evalStartLines, const EvalContext &ctxDig,
                      const EvalContext &ctxStd, const das::nnb::IndexedNnbTablebase &tb,
                      const das::nnb::NnbDasNet &nn, const das::StepDiscountTable20 &disc,
                      double outMargin, std::vector<LockPlacement> &movesBuf) {
  double earned = rew1;
  double dCur = dFac1;
  GameState st = gsStart;
  uint16_t rows16[das::BOARD_ROWS];
  const int gravity = das::getGravity20(level);

  for (int t = 0; t < horizon; ++t) {
    const int p = static_cast<int>(seq[t]);
    const EvalContext &ctx = (st.numTrueHoles >= 1) ? ctxDig : ctxStd;
    movesBuf.clear();
    fastMoveSearch(st, &PIECE_LIST[p], ctx.pieceRangeContext.inputFrameTimeline, movesBuf);
    if (movesBuf.empty()) {
      return earned;
    }
    float bestScore = FLOAT_MIN;
    GameState bestAfter{};
    for (int i = 0; i < static_cast<int>(movesBuf.size()); ++i) {
      GameState after = advanceGameState(st, movesBuf[static_cast<size_t>(i)], &ctx);
      after.level = level;
      const float sc = fastEval(st, after, movesBuf[static_cast<size_t>(i)], &ctx, nullptr);
      if (i == 0 || sc > bestScore) {
        bestScore = sc;
        bestAfter = after;
      }
    }
    const int lc = bestAfter.lines - st.lines;
    if (lc > 0) {
      earned += dCur * das::REWARD_NORM_TETRIS[lc];
    }
    dCur *= disc.f[lc];
    bestAfter.lines = evalStartLines;
    bestAfter.level = level;
    st = bestAfter;

    const bool checkTb = (st.numTrueHoles <= das::KEY_MAX_HOLES);
    const bool atHorizon = (t + 1 == horizon);
    if (checkTb || atHorizon) {
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        rows16[r] = static_cast<uint16_t>(st.board[r] & das::FULL_ROW_MASK);
      }
      if (checkTb) {
        das::BoardKey k{};
        if (das::encodeBoardKey(rows16, k)) {
          const uint32_t cid = tb.findBoardId(k);
          if (cid != das::INVALID_BOARD_ID) {
            return earned + dCur * tb.continuationById(cid, p);
          }
        }
      }
      if (atHorizon) {
        const double raw = nn.evalContinuationNonNeg(rows16, nn.rngMode, p, false, gravity);
        return earned + dCur * std::max(0.0, raw - outMargin);
      }
    }
  }
  return earned;
}

struct MoveBellmanTmp {
  double contGrounded = 0.0;
  double contNonNeg = 0.0;
  bool fixed = false;
};

DAS_NN_NOINLINE void labelDigDecision(
    const PendingCapture &cap, int level, int gravity, const das::StepDiscountTable20 &disc,
    const das::nnb::IndexedNnbTablebase &tb, const das::nnb::NnbDasNet &nn,
    const das::BackendContexts &bc, const EvalContext &ctxDig, const EvalContext &ctxStd,
    const HarvestTeacherConfig &cfg, das::PlacementList &pl, std::vector<LockPlacement> &evalMoves,
    std::vector<int8_t> &seqBuf, std::vector<MoveBellmanTmp> &tmpBuf, LabeledCapture &out) {
  const das::Board20 &board = cap.board;
  const int curPiece = static_cast<int>(cap.curPiece);
  das::findPlacements10Hz(board, curPiece, gravity, pl);

  out.rec = {};
  std::memcpy(out.rec.rows, board.rows(), sizeof(out.rec.rows));
  out.rec.moveCount = static_cast<uint16_t>(pl.count);
  out.rec.curPiece = cap.curPiece;
  out.rec.crisisTier = cap.crisisTier;
  out.rec.hasRolloutQ = 0U;
  out.rec.sourceGame = cap.sourceGame;
  out.moves.resize(static_cast<size_t>(pl.count));

  das::nnb::HybridNnbOptions20 searchOpts{};
  searchOpts.allOutPly2TopK = das::nnb::ALL_OUT_PLY2_ALL_MOVES;
  das::nnb::detail::HybridSearchCtx20 ctx{};
  ctx.disc = disc;
  ctx.tb = &tb;
  ctx.nn = &nn;
  ctx.opts = &searchOpts;
  ctx.clampedMargin = std::max(0.0, cfg.outMargin);
  ctx.gravity = gravity;
  ctx.modelRng = tb.rngMode();
  ctx.hasTb = true;
  ctx.hasNn = true;
  ctx.needKey = true;
  ctx.finiteMargin = true;
  ctx.isPieceModel = tb.isPiece();

  tmpBuf.resize(static_cast<size_t>(pl.count));
  bool anyMoveHitTb = false;
  const bool useTier2Ply3 = (cap.crisisTier == 2U && cfg.tier2Ply3K2 > 0);

  uint16_t afterRows[das::BOARD_ROWS];
  for (int m = 0; m < pl.count; ++m) {
    const das::CompactPlacement &p = pl.data[m];
    const uint8_t lc = das::applyPlacement20(board, curPiece, p.rot, p.x, p.y, afterRows);
    const int sr =
        (lc == 0)
            ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;
    das::BoardKey ak{};
    const bool fitsKey = das::encodeBoardKey(afterRows, ak, sr);
    const uint32_t cid = fitsKey ? tb.findBoardId(ak) : das::INVALID_BOARD_ID;

    das::nnb::DigTeacherMoveRec &mr = out.moves[static_cast<size_t>(m)];
    mr = {};
    std::memcpy(mr.afterRows, afterRows, sizeof(mr.afterRows));
    mr.linesCleared = lc;

    if (cid != das::INVALID_BOARD_ID) {
      const double cont = std::max(0.0, static_cast<double>(tb.continuationById(cid, curPiece)));
      mr.flags = das::nnb::DIG_MOVE_FLAG_IN_TB | das::nnb::DIG_MOVE_FLAG_SUPERVISED;
      tmpBuf[static_cast<size_t>(m)] = {cont, cont, true};
      anyMoveHitTb = true;
    } else if (!das::nnb::anyPieceHasLegalMove10Hz(afterRows, gravity)) {
      mr.flags = das::nnb::DIG_MOVE_FLAG_TERMINAL | das::nnb::DIG_MOVE_FLAG_SUPERVISED;
      tmpBuf[static_cast<size_t>(m)] = {0.0, 0.0, true};
    } else {
      // Playable OUT child (including >=10-hole !fitsKey boards): consistent depth across all
      // moves in this decision so Boltzmann rankings never suffer mixed-depth inversion.
      const das::Board20 b1 = das::Board20::fromRows(afterRows);
      const auto ex =
          useTier2Ply3
              ? das::nnb::detail::evalPostLockExpectimax2PlyBeam(b1, curPiece, ctx, cfg.tier2Ply3K2)
              : das::nnb::detail::evalPostLockExpectimax1Ply(b1, curPiece, ctx);
      mr.flags = das::nnb::DIG_MOVE_FLAG_SUPERVISED;
      tmpBuf[static_cast<size_t>(m)] = {std::max(0.0, ex.expGrounded), std::max(0.0, ex.expNonNeg),
                                        false};
      if (ex.anyBestTb) {
        anyMoveHitTb = true;
      }
    }
  }

  // Apply decision-wide grounded vs nonNeg scale uniformly across all moves so partial TB-hit
  // moves are never penalized relative to TB-missing siblings.
  float bestBellmanQ = 0.0f;
  for (int m = 0; m < pl.count; ++m) {
    das::nnb::DigTeacherMoveRec &mr = out.moves[static_cast<size_t>(m)];
    const double rew = das::REWARD_NORM_TETRIS[mr.linesCleared];
    const double dFac = disc.f[mr.linesCleared];
    const MoveBellmanTmp &tm = tmpBuf[static_cast<size_t>(m)];
    const double cont =
        tm.fixed ? tm.contGrounded : (anyMoveHitTb ? tm.contGrounded : tm.contNonNeg);
    mr.contBellman = static_cast<float>(std::max(0.0, cont));
    mr.qBellman = static_cast<float>(std::max(0.0, rew + dFac * cont));
    if (m == 0 || mr.qBellman > bestBellmanQ) {
      bestBellmanQ = mr.qBellman;
    }
  }
  out.rec.vParentBellman = bestBellmanQ;

  // Compute TB-grounded Eval-AGGRO paired rollout Q-values on Tier 3 (TripleMiss).
  if (cap.crisisTier == 3U && cfg.rolloutN > 0 && cfg.rolloutLen > 0) {
    out.rec.hasRolloutQ = 1U;
    seqBuf.resize(static_cast<size_t>(cfg.rolloutN) * static_cast<size_t>(cfg.rolloutLen));
    das::Rng rrng(hashBoardPiece(board.rows(), curPiece));
    for (int r = 0; r < cfg.rolloutN; ++r) {
      int p = curPiece;
      int8_t *row = &seqBuf[static_cast<size_t>(r) * static_cast<size_t>(cfg.rolloutLen)];
      for (int t = 0; t < cfg.rolloutLen; ++t) {
        p = rrng.sampleNextPiece(tb.rngMode(), p);
        row[t] = static_cast<int8_t>(p);
      }
    }
    const int evalStartLines = (level == 19) ? 130 : 0;
    for (int m = 0; m < pl.count; ++m) {
      das::nnb::DigTeacherMoveRec &mr = out.moves[static_cast<size_t>(m)];
      if ((mr.flags & (das::nnb::DIG_MOVE_FLAG_IN_TB | das::nnb::DIG_MOVE_FLAG_TERMINAL)) != 0U) {
        mr.qRollout = mr.qBellman;
        continue;
      }
      const double rew1 = das::REWARD_NORM_TETRIS[mr.linesCleared];
      const double dFac1 = disc.f[mr.linesCleared];
      const das::Board20 b1 = das::Board20::fromRows(mr.afterRows);
      const GameState gs1 = das::board20ToGameState(b1, level, evalStartLines, bc, AGGRO);
      double sumQ = 0.0;
      for (int r = 0; r < cfg.rolloutN; ++r) {
        const int8_t *seqPtr =
            &seqBuf[static_cast<size_t>(r) * static_cast<size_t>(cfg.rolloutLen)];
        sumQ +=
            runOneEvalRolloutTbNn(gs1, rew1, dFac1, seqPtr, cfg.rolloutLen, level, evalStartLines,
                                  ctxDig, ctxStd, tb, nn, disc, cfg.outMargin, evalMoves);
      }
      mr.qRollout = static_cast<float>(std::max(0.0, sumQ / static_cast<double>(cfg.rolloutN)));
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::nnb::cli;

  std::string tbPath;
  std::string nnPath;
  HarvestTeacherConfig cfg{};
  bool hasMaxLines = false;
  int threads = 0;
  std::unordered_set<std::string> seenFlags;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    std::string_view val;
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
    if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seenFlags, "--out") || !parseNonEmptyPath(val, "--out", cfg.outPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--num-decisions=", val)) {
      if (!markUniqueFlag(seenFlags, "--num-decisions")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.numDecisions)
          || cfg.numDecisions <= 0
          || static_cast<uint64_t>(cfg.numDecisions) > das::nnb::DIG_TEACHER_MAX_DECISIONS) {
        fprintf(stderr, "Error: invalid --num-decisions (expected 1..%llu)\n",
                static_cast<unsigned long long>(das::nnb::DIG_TEACHER_MAX_DECISIONS));
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--max-games=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-games")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.maxGames) || cfg.maxGames <= 0) {
        fprintf(stderr, "Error: invalid --max-games (expected positive integer)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--max-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-lines")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.maxLines) || cfg.maxLines < 0) {
        fprintf(stderr, "Error: invalid --max-lines (expected integer >= 0)\n");
        return 1;
      }
      hasMaxLines = true;
      continue;
    }
    if (tryPrefix(arg, "--max-per-game=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-per-game")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.maxPerGame) || cfg.maxPerGame <= 0 || cfg.maxPerGame > 64) {
        fprintf(stderr, "Error: invalid --max-per-game (expected 1..64)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--min-spacing=", val)) {
      if (!markUniqueFlag(seenFlags, "--min-spacing")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.minPieceSpacing) || cfg.minPieceSpacing < 1) {
        fprintf(stderr, "Error: invalid --min-spacing (expected integer >= 1)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--explore-frac=", val)) {
      if (!markUniqueFlag(seenFlags, "--explore-frac")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.exploreFrac)
          || cfg.exploreFrac < 0.0
          || cfg.exploreFrac > 1.0) {
        fprintf(stderr, "Error: invalid --explore-frac (expected in [0, 1])\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--explore-eps=", val)) {
      if (!markUniqueFlag(seenFlags, "--explore-eps")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.exploreEps) || cfg.exploreEps < 0.0 || cfg.exploreEps > 1.0) {
        fprintf(stderr, "Error: invalid --explore-eps (expected in [0, 1])\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--out-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-margin")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.outMargin) || cfg.outMargin < 0.0) {
        fprintf(stderr, "Error: invalid --out-margin (expected finite number >= 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--tier2-ply3-k2=", val)) {
      if (!markUniqueFlag(seenFlags, "--tier2-ply3-k2")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.tier2Ply3K2)
          || cfg.tier2Ply3K2 < 0
          || cfg.tier2Ply3K2 > das::nnb::MAX_PLY3_BEAM_K2) {
        fprintf(stderr, "Error: invalid --tier2-ply3-k2 (expected 0..%d)\n",
                das::nnb::MAX_PLY3_BEAM_K2);
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--rollout-n=", val)) {
      if (!markUniqueFlag(seenFlags, "--rollout-n")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.rolloutN) || cfg.rolloutN < 0 || cfg.rolloutN > 1024) {
        fprintf(stderr, "Error: invalid --rollout-n (expected 0..1024)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--rollout-len=", val)) {
      if (!markUniqueFlag(seenFlags, "--rollout-len")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.rolloutLen) || cfg.rolloutLen <= 0 || cfg.rolloutLen > 30) {
        fprintf(stderr, "Error: invalid --rollout-len (expected 1..30)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seenFlags, "--seed")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.seed)) {
        fprintf(stderr, "Error: invalid --seed (expected uint64)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seenFlags, "--threads")) {
        return 1;
      }
      if (!parseStrictInt(val, threads) || threads < 0) {
        fprintf(stderr, "Error: invalid --threads (expected >= 0)\n");
        return 1;
      }
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return 1;
  }

  if (tbPath.empty() || nnPath.empty() || cfg.outPath.empty()) {
    fprintf(stderr, "Error: --tb, --nn, and --out are required\n");
    return 1;
  }
  if (das::detail::isSameFilePath(cfg.outPath, tbPath)
      || das::detail::isSameFilePath(cfg.outPath, nnPath)) {
    fprintf(stderr, "Error: --out must not alias --tb or --nn\n");
    return 1;
  }
  if (threads == 0) {
    threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }
  cfg.threads = threads;

  std::string err;
  das::nnb::IndexedNnbTablebase tb;
  if (!tb.load(tbPath, &err)) {
    fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
    return 1;
  }
  das::nnb::NnbDasNet nn;
  if (!nn.load(nnPath, &err)) {
    fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
    return 1;
  }
  if (nn.mode() != tb.mode() || nn.rngMode != tb.rngMode()) {
    fprintf(stderr, "Error: --nn mode/rng (%s/%s) does not match --tb (%s/%s)\n",
            das::nnb::nnbModeName(nn.mode()), das::rngModeName(nn.rngMode),
            das::nnb::nnbModeName(tb.mode()), das::rngModeName(tb.rngMode()));
    return 1;
  }
  if (!hasMaxLines) {
    cfg.maxLines = (tb.level() == 18) ? 130 : 100;
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int level = tb.level();
  const int gravity = das::getGravity20(level);
  const das::RngMode rngMode = tb.rngMode();
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();
  const auto disc = das::StepDiscountTable20::make(gamma, discMode);
  const das::BackendContexts bc = das::BackendContexts::make10Hz();

  // Precompute constant EvalContexts (exact match to getEvalContext at fixed level/startLines).
  const int evalStartLines = (level == 19) ? 130 : 0;
  GameState gsStd{};
  gsStd.level = level;
  gsStd.lines = evalStartLines;
  gsStd.numTrueHoles = 0;
  GameState gsDig = gsStd;
  gsDig.numTrueHoles = 1;
  const EvalContext ctxStd = getEvalContext(gsStd, bc.lookup, false, AGGRO);
  const EvalContext ctxDig = getEvalContext(gsDig, bc.lookup, false, AGGRO);

  const int q1 = static_cast<int>(std::llround(cfg.numDecisions * TIER1_QUOTA_FRAC));
  const int q2 = static_cast<int>(std::llround(cfg.numDecisions * TIER2_QUOTA_FRAC));
  const int q3 = std::max(1, cfg.numDecisions - q1 - q2);
  const int tierQuota[4] = {0, q1, q2, q3};
  int tierGot[4] = {0, 0, 0, 0};

  das::nnb::DigTeacherDataset ds{};
  ds.decisions.reserve(static_cast<size_t>(cfg.numDecisions));
  ds.moves.reserve(static_cast<size_t>(cfg.numDecisions) * 26U);

  // Thread-count-independent batch size guarantees 1T == MT bit-identical harvests.
  constexpr int BATCH_GAMES = 256;
  std::vector<std::vector<PendingCapture>> batchPending(BATCH_GAMES);
  std::vector<PendingCapture> acceptedBatch;
  std::vector<LabeledCapture> labeledBatch;

  const int poolThreads = std::max(1, std::min(cfg.threads, cfg.maxGames));
  das::detail::PersistentWorkerPool pool(poolThreads);
  const int exploreBuckets =
      std::clamp(static_cast<int>(std::llround(cfg.exploreFrac * 100.0)), 0, 100);
  int64_t gamesRun = 0;
  bool hitMoveCap = false;

  for (int64_t batchStart = 0; batchStart < static_cast<int64_t>(cfg.maxGames)
                               && static_cast<int>(ds.decisions.size()) < cfg.numDecisions
                               && !hitMoveCap;) {
    const int remNeeded = cfg.numDecisions - static_cast<int>(ds.decisions.size());
    const int desiredBatch =
        (remNeeded < 64) ? std::min(BATCH_GAMES, std::max(16, remNeeded * 2)) : BATCH_GAMES;
    const int batchCount = static_cast<int>(std::min<int64_t>(
        static_cast<int64_t>(desiredBatch), static_cast<int64_t>(cfg.maxGames) - batchStart));
    const bool needTier[4] = {
        false,
        tierGot[1] < tierQuota[1],
        tierGot[2] < tierQuota[2],
        tierGot[3] < tierQuota[3],
    };

    for (int bi = 0; bi < batchCount; ++bi) {
      batchPending[static_cast<size_t>(bi)].clear();
    }

    // Phase A: Fast parallel game simulation emitting lightweight pending capture descriptors.
    std::atomic<int> nextBi{0};
    pool.run([&](int /*tid*/) {
      das::PlacementList pl;
      das::nnb::HybridNnbOptions20 playOpts{};
      playOpts.allOutPly2TopK = das::nnb::ALL_OUT_PLY2_ALL_MOVES;
      playOpts.allOutPly3BeamK1 = 4;
      playOpts.allOutPly3BeamK2 = 4;

      for (;;) {
        const int bi = nextBi.fetch_add(1, std::memory_order_relaxed);
        if (bi >= batchCount) {
          break;
        }
        const int64_t g = batchStart + static_cast<int64_t>(bi);
        das::Rng rng(cfg.seed + static_cast<uint64_t>(g) * 1009ULL);
        const bool isExploreGame =
            (static_cast<int>((static_cast<uint64_t>(g) * 37ULL) % 100ULL) < exploreBuckets);
        das::Board20 board = das::Board20::empty();
        int curPiece = rng.sampleOpeningPiece(rngMode);
        int lines = 0;
        int capturedInGame = 0;
        int lastCapStep = -cfg.minPieceSpacing;
        auto &localPending = batchPending[static_cast<size_t>(bi)];

        for (int step = 0; step < 2000 && (cfg.maxLines <= 0 || lines < cfg.maxLines); ++step) {
          const auto ch = das::nnb::chooseHybridNnbMove20(board, curPiece, gravity, gamma, discMode,
                                                          &tb, &nn, cfg.outMargin, pl, playOpts);
          if (!ch.hasMove) {
            break;
          }
          if (ch.allOut
              && pl.count >= 2
              && capturedInGame < cfg.maxPerGame
              && (step - lastCapStep) >= cfg.minPieceSpacing) {
            uint8_t tier = 1U;
            if (ch.usedPly2 && !ch.ply2HasTbBranch) {
              tier = (ch.usedPly3 && !ch.ply3HasTbBranch) ? 3U : 2U;
            }
            if (needTier[tier]) {
              localPending.push_back(
                  {board, static_cast<int8_t>(curPiece), tier, static_cast<uint32_t>(g)});
              ++capturedInGame;
              lastCapStep = step;
              if (capturedInGame >= cfg.maxPerGame) {
                break;
              }
            }
          }

          if (isExploreGame && cfg.exploreEps > 0.0 && rng.nextUniform01() < cfg.exploreEps) {
            const int ridx = static_cast<int>(rng.nextU64() % static_cast<uint64_t>(pl.count));
            const auto &rp = pl.data[ridx];
            uint16_t aRows[das::BOARD_ROWS];
            const uint8_t rlc = das::applyPlacement20(board, curPiece, rp.rot, rp.x, rp.y, aRows);
            lines += static_cast<int>(rlc);
            board = das::Board20::fromRows(aRows);
          } else {
            lines += static_cast<int>(ch.linesCleared);
            board = ch.afterBoard;
          }
          curPiece = rng.sampleNextPiece(rngMode, curPiece);
        }
      }
    });

    // Phase B: Single-threaded exact game-order quota acceptance (zero over-quota labeling!).
    acceptedBatch.clear();
    int plannedGot[4] = {0, tierGot[1], tierGot[2], tierGot[3]};
    int plannedTotal = static_cast<int>(ds.decisions.size());
    for (int bi = 0; bi < batchCount && plannedTotal < cfg.numDecisions; ++bi) {
      ++gamesRun;
      for (const auto &pc : batchPending[static_cast<size_t>(bi)]) {
        if (plannedGot[pc.crisisTier] >= tierQuota[pc.crisisTier]) {
          continue;
        }
        acceptedBatch.push_back(pc);
        ++plannedGot[pc.crisisTier];
        ++plannedTotal;
        if (plannedTotal >= cfg.numDecisions) {
          break;
        }
      }
    }

    // Phase C: Per-decision dynamic work-stealing teacher labeling on accepted captures only.
    if (!acceptedBatch.empty()) {
      labeledBatch.resize(acceptedBatch.size());
      std::atomic<size_t> nextCap{0};
      pool.run([&](int /*tid*/) {
        das::PlacementList pl;
        std::vector<LockPlacement> evalMoves;
        std::vector<int8_t> seqBuf;
        std::vector<MoveBellmanTmp> tmpBuf;
        for (;;) {
          const size_t ci = nextCap.fetch_add(1, std::memory_order_relaxed);
          if (ci >= acceptedBatch.size()) {
            break;
          }
          labelDigDecision(acceptedBatch[ci], level, gravity, disc, tb, nn, bc, ctxDig, ctxStd, cfg,
                           pl, evalMoves, seqBuf, tmpBuf, labeledBatch[ci]);
        }
      });

      for (size_t ci = 0; ci < labeledBatch.size(); ++ci) {
        auto &lc = labeledBatch[ci];
        if (static_cast<uint64_t>(ds.moves.size()) + lc.moves.size()
            > das::nnb::DIG_TEACHER_MAX_MOVES) {
          hitMoveCap = true;
          break;
        }
        lc.rec.moveOffset = static_cast<uint32_t>(ds.moves.size());
        ds.decisions.push_back(lc.rec);
        ds.moves.insert(ds.moves.end(), lc.moves.begin(), lc.moves.end());
        ++tierGot[lc.rec.crisisTier];
      }
    }

    batchStart += static_cast<int64_t>(batchCount);

    if (gamesRun % 1024 == 0
        || static_cast<int>(ds.decisions.size()) >= cfg.numDecisions
        || hitMoveCap) {
      const double el =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      fprintf(stderr,
              "[dig-teacher] games=%lld dec=%zu/%d (T1=%d/%d T2=%d/%d T3=%d/%d) moves=%zu "
              "(%.1fs)\n",
              static_cast<long long>(gamesRun), ds.decisions.size(), cfg.numDecisions, tierGot[1],
              tierQuota[1], tierGot[2], tierQuota[2], tierGot[3], tierQuota[3], ds.moves.size(),
              el);
      fflush(stderr);
    }
  }

  if (ds.decisions.empty()) {
    fprintf(stderr, "Error: harvested 0 digout teacher decisions across %lld games\n",
            static_cast<long long>(gamesRun));
    return 1;
  }

  const uint32_t effRolloutLen = static_cast<uint32_t>(cfg.rolloutN > 0 ? cfg.rolloutLen : 0);
  ds.header = das::nnb::makeDigTeacherHeader(static_cast<uint32_t>(ds.decisions.size()),
                                             static_cast<uint32_t>(ds.moves.size()), level, rngMode,
                                             discMode, tb.mode(), gamma, cfg.seed, effRolloutLen,
                                             static_cast<uint32_t>(cfg.rolloutN));

  if (!das::nnb::writeDigTeacherDataset(cfg.outPath, ds, &err)) {
    fprintf(stderr, "Error saving SRDIGT01: %s\n", err.c_str());
    return 1;
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Harvested %zu digout teacher decisions (%zu moves) -> %s in %.2fs (%lld games, "
         "seed=%llu):\n",
         ds.decisions.size(), ds.moves.size(), cfg.outPath.c_str(), sec,
         static_cast<long long>(gamesRun), static_cast<unsigned long long>(cfg.seed));
  printf("  tiers: T1(allOut/TB2)=%d | T2(DM/TB3)=%d (ply3K2=%d) | T3(TripleMiss)=%d "
         "(rolloutN=%d L=%u)\n",
         tierGot[1], tierGot[2], cfg.tier2Ply3K2, tierGot[3], cfg.rolloutN, effRolloutLen);
  if (hitMoveCap) {
    fprintf(stderr, "Warning: hit DIG_TEACHER_MAX_MOVES (%llu) with %zu/%d decisions (saved)\n",
            static_cast<unsigned long long>(das::nnb::DIG_TEACHER_MAX_MOVES), ds.decisions.size(),
            cfg.numDecisions);
    return 2;
  }
  if (static_cast<int>(ds.decisions.size()) < cfg.numDecisions) {
    fprintf(stderr, "Warning: reached --max-games=%d with %zu/%d decisions (saved anyway)\n",
            cfg.maxGames, ds.decisions.size(), cfg.numDecisions);
    return 2;
  }
  return 0;
}
