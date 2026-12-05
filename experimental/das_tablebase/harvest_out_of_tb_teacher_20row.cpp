// Deterministic parallel 3-phase harvester for frozen SRDIGT02 out-of-TB teacher datasets across
// stationary Next-Box RT (SRTBV004) and No-Next-Box (SRTBN002) regimes.
//
// Captures real messy/allOut decisions across Tier 1 (allOut/ply2TB2), Tier 2 (DoubleMiss/ply3TB3),
// and Tier 3 (TripleMiss) via 3-phase batching with thread-count-independent BATCH_GAMES = 256:
//   Phase A: Parallel game simulation emitting lightweight pending capture descriptors.
//   Phase B: Single-threaded exact game-order quota acceptance (zero over-quota labeling waste).
//   Phase C: Per-decision dynamic work-stealing teacher labeling on accepted captures only.
// Guarantees 1T == MT bit-identical SRDIGT02 outputs in both NB RT and NNB modes.
//
// Teacher targets per decision:
//   - NB RT (SRTBV004, pure Bellman, eval.cpp-free):
//       1 OutOfTbTeacherMoveRec per unique ply-1 cell (endingDasBucket = bestBucketForCell[i]),
//       labeled by the exact RtDecisionWorkspace phantom-collapsed RT Bellman operator grounded
//       in authoritative rtTb + frozen teacher NNUE:
//         * T1 (or --tier2-ply3-k2=0): exact 1-step RT Bellman.
//         * T2 & T3 (k2 >= 1): depth-consistent 2-step RT beam Bellman with -1e30 masking on
//           unexpanded out-of-TB ply-2 cells and decision-wide uniform outMargin.
//   - NNB (SRTBN002):
//       * T1 & T3: exact unpruned 2-ply Bellman (evalPostLockExpectimax1Ply).
//       * T2: depth-consistent 3-ply beam Bellman (evalPostLockExpectimax2PlyBeam, k2).
//       * T3: optional TB-grounded Eval-AGGRO paired rollout Q-values (--rollout-n).

#include "cli_utils_20row.hpp"
#include "dig_benchmark_dataset_20row.hpp"
#include "out_of_tb_teacher_20row.hpp"
#include "eval_adapter.hpp"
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

inline constexpr double TIER1_QUOTA_FRAC = 0.30;
inline constexpr double TIER2_QUOTA_FRAC = 0.30;
// Thread-count-independent batch size guarantees 1T == MT bit-identical harvests.
inline constexpr int HARVEST_BATCH_GAMES = 256;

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

inline int stationaryEvalStartLines(int level) noexcept {
  if (level == 19) {
    return 130;
  }
  if (level == 29) {
    return 230;
  }
  return 0;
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
  int ply3BeamK1 = 4;
  int ply3BeamK2 = 4;
  int rolloutN = 0;
  int rolloutLen = 10;
  uint64_t seed = 60000000ULL;
  int threads = 1;
};

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage (auto-detects NB RT SRTBV004 vs NNB SRTBN002 from --tb; rejects SRTBS001/SRTBV003):\n"
      "  %s --tb=TB_PATH --nn=NN_PATH --out=OUT_SRDIGT02 [options]\n"
      "  --num-decisions=N        Target messy decisions (30%% T1 / 30%% T2 / 40%% T3; default "
      "40000, max %llu)\n"
      "  --max-games=N            Hard cap on harvest games (default 100000)\n"
      "  --max-lines=N            Lines per game (default 100 L19 / 130 L18; 0=uncapped)\n"
      "  --max-per-game=N         Max decisions captured per game (default 8, max 64)\n"
      "  --min-spacing=N          Min pieces between captures in same game (default 2)\n"
      "  --explore-frac=F         Fraction of games with epsilon exploration (default 0.20)\n"
      "  --explore-eps=F          Epsilon on exploration games (default 0.15)\n"
      "  --out-margin=F           Mixed IN/OUT safety margin (default 0.05)\n"
      "  --tier2-ply3-k2=K        Depth-consistent 2-step beam width (NB: T2 & T3; NNB: T2; "
      "default 3, 0=1-step)\n"
      "  --allout-ply3-beam=K1xK2 Tier 2/3 ply-3 re-entry beam (default 4x4, 1<=K1,K2<=%d)\n"
      "  --rollout-n=N            NNB-only Eval-AGGRO rollouts on T3 (default 64 NNB / 0 NB; "
      "rejected >0 in NB)\n"
      "  --rollout-len=L          NNB-only rollout horizon in pieces (default 10; rejected in NB)\n"
      "  --seed=U64               Disjoint harvest base seed (default 60000000)\n"
      "  --threads=N              Worker threads (default auto)\n",
      prog, static_cast<unsigned long long>(das::OUT_OF_TB_TEACHER_MAX_DECISIONS),
      das::MAX_PLY3_BEAM_K2);
}

struct PendingCapture {
  das::Board20 board = das::Board20::empty();
  int8_t curPiece = 0;
  int8_t nextPiece = -1;
  int8_t dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
  uint8_t crisisTier = 1U;
  uint32_t sourceGame = 0U;
};

struct LabeledCapture {
  das::OutOfTbTeacherDecisionRec rec{};
  std::vector<das::OutOfTbTeacherMoveRec> moves;
};

// ---------------- NNB Teacher Labeling Helpers (Exact Parity with SRTBN002) ----------------

DAS_NN_NOINLINE double
runOneEvalRolloutNnb(const GameState &gsStart, double rew1, double dFac1, const int8_t *seq,
                     int horizon, int level, int evalStartLines, const EvalContext &ctxOutOfTb,
                     const EvalContext &ctxStd, const das::IndexedNnbTablebase &tb,
                     const das::TinyDasNet &nn, const das::StepDiscountTable20 &disc,
                     double outMargin, std::vector<LockPlacement> &movesBuf) {
  double earned = rew1;
  double dCur = dFac1;
  GameState st = gsStart;
  uint16_t rows16[das::BOARD_ROWS];
  const int gravity = das::getGravity20(level);

  for (int t = 0; t < horizon; ++t) {
    const int p = static_cast<int>(seq[t]);
    const EvalContext &ctx = (st.numTrueHoles >= 1) ? ctxOutOfTb : ctxStd;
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
        const double raw = nn.evalContinuationNonNeg(rows16, p, gravity);
        return earned + dCur * std::max(0.0, raw - outMargin);
      }
    }
  }
  return earned;
}

struct MoveBellmanTmpNnb {
  double contGrounded = 0.0;
  double contNonNeg = 0.0;
  bool fixed = false;
};

DAS_NN_NOINLINE void labelOutOfTbDecisionNnb(
    const PendingCapture &cap, int level, int gravity, const das::StepDiscountTable20 &disc,
    const das::IndexedNnbTablebase &tb, const das::TinyDasNet &nn, const das::BackendContexts &bc,
    const EvalContext &ctxOutOfTb, const EvalContext &ctxStd, const HarvestTeacherConfig &cfg,
    das::PlacementList &pl, std::vector<LockPlacement> &evalMoves, std::vector<int8_t> &seqBuf,
    std::vector<MoveBellmanTmpNnb> &tmpBuf, LabeledCapture &out) {
  const das::Board20 &board = cap.board;
  const int curPiece = static_cast<int>(cap.curPiece);
  das::findPlacements10Hz(board, curPiece, gravity, pl);

  out.rec = {};
  std::memcpy(out.rec.rows, board.rows(), sizeof(out.rec.rows));
  out.rec.moveCount = static_cast<uint16_t>(pl.count);
  out.rec.curPiece = cap.curPiece;
  out.rec.nextPiece = -1;
  out.rec.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
  out.rec.crisisTier = cap.crisisTier;
  out.rec.hasRolloutQ = 0U;
  out.rec.lines = 0U;
  out.rec.sourceGame = cap.sourceGame;
  out.moves.resize(static_cast<size_t>(pl.count));

  das::HybridNnbOptions20 searchOpts{};
  searchOpts.allOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
  das::detail::HybridSearchCtx20<das::IndexedNnbTablebase> ctx{};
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

    das::OutOfTbTeacherMoveRec &mr = out.moves[static_cast<size_t>(m)];
    mr = {};
    std::memcpy(mr.afterRows, afterRows, sizeof(mr.afterRows));
    mr.linesCleared = lc;
    mr.endingDasBucket = 0U;

    if (cid != das::INVALID_BOARD_ID) {
      const double cont = std::max(0.0, static_cast<double>(tb.continuationById(cid, curPiece)));
      mr.flags = das::OUT_OF_TB_MOVE_FLAG_IN_TB | das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
      tmpBuf[static_cast<size_t>(m)] = {cont, cont, true};
      anyMoveHitTb = true;
    } else if (!das::anyPieceHasLegalMove10Hz(afterRows, gravity)) {
      mr.flags = das::OUT_OF_TB_MOVE_FLAG_TERMINAL | das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
      tmpBuf[static_cast<size_t>(m)] = {0.0, 0.0, true};
    } else {
      const das::Board20 b1 = das::Board20::fromRows(afterRows);
      const auto ex = useTier2Ply3 ? das::detail::evalPostLockExpectimax2PlyBeam(b1, curPiece, ctx,
                                                                                 cfg.tier2Ply3K2)
                                   : das::detail::evalPostLockExpectimax1Ply(b1, curPiece, ctx);
      mr.flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
      tmpBuf[static_cast<size_t>(m)] = {std::max(0.0, ex.expGrounded), std::max(0.0, ex.expNonNeg),
                                        false};
      if (ex.anyBestTb) {
        anyMoveHitTb = true;
      }
    }
  }

  float bestBellmanQ = 0.0f;
  for (int m = 0; m < pl.count; ++m) {
    das::OutOfTbTeacherMoveRec &mr = out.moves[static_cast<size_t>(m)];
    const double rew = das::REWARD_NORM_TETRIS[mr.linesCleared];
    const double dFac = disc.f[mr.linesCleared];
    const MoveBellmanTmpNnb &tm = tmpBuf[static_cast<size_t>(m)];
    const double cont =
        tm.fixed ? tm.contGrounded : (anyMoveHitTb ? tm.contGrounded : tm.contNonNeg);
    mr.contBellman = static_cast<float>(std::max(0.0, cont));
    mr.qBellman = static_cast<float>(std::max(0.0, rew + dFac * cont));
    if (m == 0 || mr.qBellman > bestBellmanQ) {
      bestBellmanQ = mr.qBellman;
    }
  }
  out.rec.vParentBellman = bestBellmanQ;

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
    const int evalStartLines = stationaryEvalStartLines(level);
    for (int m = 0; m < pl.count; ++m) {
      das::OutOfTbTeacherMoveRec &mr = out.moves[static_cast<size_t>(m)];
      if ((mr.flags & (das::OUT_OF_TB_MOVE_FLAG_IN_TB | das::OUT_OF_TB_MOVE_FLAG_TERMINAL)) != 0U) {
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
            runOneEvalRolloutNnb(gs1, rew1, dFac1, seqPtr, cfg.rolloutLen, level, evalStartLines,
                                 ctxOutOfTb, ctxStd, tb, nn, disc, cfg.outMargin, evalMoves);
      }
      mr.qRollout = static_cast<float>(std::max(0.0, sumQ / static_cast<double>(cfg.rolloutN)));
    }
  }
}

int runHarvestNnb(const das::IndexedNnbTablebase &tb, const das::TinyDasNet &nn,
                  const HarvestTeacherConfig &cfg) {
  const auto t0 = std::chrono::steady_clock::now();
  const int level = tb.level();
  const int gravity = das::getGravity20(level);
  const das::RngMode rngMode = tb.rngMode();
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();
  const auto disc = das::StepDiscountTable20::make(gamma, discMode);
  const das::BackendContexts bc = das::BackendContexts::make10Hz();

  const int evalStartLines = stationaryEvalStartLines(level);
  GameState gsStd{};
  gsStd.level = level;
  gsStd.lines = evalStartLines;
  gsStd.numTrueHoles = 0;
  GameState gsOutOfTb = gsStd;
  gsOutOfTb.numTrueHoles = 1;
  const EvalContext ctxStd = getEvalContext(gsStd, bc.lookup, false, AGGRO);
  const EvalContext ctxOutOfTb = getEvalContext(gsOutOfTb, bc.lookup, false, AGGRO);

  const int q1 = static_cast<int>(std::llround(cfg.numDecisions * TIER1_QUOTA_FRAC));
  const int q2 = static_cast<int>(std::llround(cfg.numDecisions * TIER2_QUOTA_FRAC));
  const int q3 = std::max(1, cfg.numDecisions - q1 - q2);
  const int tierQuota[4] = {0, q1, q2, q3};
  int tierGot[4] = {0, 0, 0, 0};

  das::OutOfTbTeacherDataset ds{};
  ds.decisions.reserve(static_cast<size_t>(cfg.numDecisions));
  ds.moves.reserve(static_cast<size_t>(cfg.numDecisions) * 26U);

  std::vector<std::vector<PendingCapture>> batchPending(HARVEST_BATCH_GAMES);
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
    const int desiredBatch = (remNeeded < 64)
                                 ? std::min(HARVEST_BATCH_GAMES, std::max(16, remNeeded * 2))
                                 : HARVEST_BATCH_GAMES;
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

    // Phase A: Fast parallel game simulation emitting pending capture descriptors.
    std::atomic<int> nextBi{0};
    pool.run([&](int /*tid*/) {
      das::PlacementList pl;
      das::HybridNnbOptions20 playOpts{};
      playOpts.allOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
      playOpts.allOutPly3BeamK1 = cfg.ply3BeamK1;
      playOpts.allOutPly3BeamK2 = cfg.ply3BeamK2;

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
          const auto ch = das::chooseHybridNnbMove20(board, curPiece, gravity, gamma, discMode, &tb,
                                                     &nn, cfg.outMargin, pl, playOpts);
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
              PendingCapture pc{};
              pc.board = board;
              pc.curPiece = static_cast<int8_t>(curPiece);
              pc.nextPiece = -1;
              pc.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
              pc.crisisTier = tier;
              pc.sourceGame = static_cast<uint32_t>(g);
              localPending.push_back(pc);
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

    // Phase B: Single-threaded exact game-order quota acceptance.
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
      const size_t nAccepted = acceptedBatch.size();
      if (labeledBatch.size() < nAccepted) {
        labeledBatch.resize(nAccepted);
      }
      const int activeThreads = std::min(poolThreads, static_cast<int>(nAccepted));
      std::atomic<size_t> nextCap{0};
      pool.run([&](int tid) {
        if (tid >= activeThreads) {
          return;
        }
        das::PlacementList pl;
        std::vector<LockPlacement> evalMoves;
        std::vector<int8_t> seqBuf;
        std::vector<MoveBellmanTmpNnb> tmpBuf;
        for (;;) {
          const size_t ci = nextCap.fetch_add(1, std::memory_order_relaxed);
          if (ci >= nAccepted) {
            break;
          }
          labelOutOfTbDecisionNnb(acceptedBatch[ci], level, gravity, disc, tb, nn, bc, ctxOutOfTb,
                                  ctxStd, cfg, pl, evalMoves, seqBuf, tmpBuf, labeledBatch[ci]);
        }
      });

      for (size_t ci = 0; ci < nAccepted; ++ci) {
        auto &lc = labeledBatch[ci];
        if (static_cast<uint64_t>(ds.moves.size()) + lc.moves.size()
            > das::OUT_OF_TB_TEACHER_MAX_MOVES) {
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
      fprintf(
          stderr,
          "[out-of-tb-teacher-nnb] games=%lld dec=%zu/%d (T1=%d/%d T2=%d/%d T3=%d/%d) moves=%zu "
          "(%.1fs)\n",
          static_cast<long long>(gamesRun), ds.decisions.size(), cfg.numDecisions, tierGot[1],
          tierQuota[1], tierGot[2], tierQuota[2], tierGot[3], tierQuota[3], ds.moves.size(), el);
      fflush(stderr);
    }
  }

  if (ds.decisions.empty()) {
    fprintf(stderr, "Error: harvested 0 NNB out-of-TB teacher decisions across %lld games\n",
            static_cast<long long>(gamesRun));
    return 1;
  }

  const uint32_t effRolloutLen = static_cast<uint32_t>(cfg.rolloutN > 0 ? cfg.rolloutLen : 0);
  ds.header = das::makeOutOfTbTeacherHeaderNnb(
      static_cast<uint32_t>(ds.decisions.size()), static_cast<uint32_t>(ds.moves.size()), level,
      rngMode, discMode, gamma, cfg.seed, effRolloutLen, static_cast<uint32_t>(cfg.rolloutN));

  std::string err;
  if (!das::writeOutOfTbTeacherDataset(cfg.outPath, ds, &err)) {
    fprintf(stderr, "Error saving SRDIGT02: %s\n", err.c_str());
    return 1;
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Harvested %zu NNB out-of-TB teacher decisions (%zu moves) -> %s in %.2fs (%lld games, "
         "seed=%llu):\n",
         ds.decisions.size(), ds.moves.size(), cfg.outPath.c_str(), sec,
         static_cast<long long>(gamesRun), static_cast<unsigned long long>(cfg.seed));
  printf("  tiers: T1(allOut/TB2)=%d | T2(DM/TB3)=%d (ply3K2=%d) | T3(TripleMiss)=%d "
         "(rolloutN=%d L=%u)\n",
         tierGot[1], tierGot[2], cfg.tier2Ply3K2, tierGot[3], cfg.rolloutN, effRolloutLen);
  if (hitMoveCap) {
    fprintf(stderr,
            "Warning: hit OUT_OF_TB_TEACHER_MAX_MOVES (%llu) with %zu/%d decisions (saved)\n",
            static_cast<unsigned long long>(das::OUT_OF_TB_TEACHER_MAX_MOVES), ds.decisions.size(),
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

// ---------------- NB RT Pure-Bellman Harvester (SRTBV004 + DasRtMoveTables) ----------------

int runHarvestRt(const das::IndexedDasRtTablebase &tb, const das::TinyDasNet &nn,
                 const HarvestTeacherConfig &cfg) {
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

  const int q1 = static_cast<int>(std::llround(cfg.numDecisions * TIER1_QUOTA_FRAC));
  const int q2 = static_cast<int>(std::llround(cfg.numDecisions * TIER2_QUOTA_FRAC));
  const int q3 = std::max(1, cfg.numDecisions - q1 - q2);
  const int tierQuota[4] = {0, q1, q2, q3};
  int tierGot[4] = {0, 0, 0, 0};

  das::OutOfTbTeacherDataset ds{};
  ds.decisions.reserve(static_cast<size_t>(cfg.numDecisions));
  ds.moves.reserve(static_cast<size_t>(cfg.numDecisions) * 32U);

  std::vector<std::vector<PendingCapture>> batchPending(HARVEST_BATCH_GAMES);
  std::vector<PendingCapture> acceptedBatch;
  std::vector<LabeledCapture> labeledBatch;

  const int poolThreads = std::max(1, std::min(cfg.threads, cfg.maxGames));
  das::detail::PersistentWorkerPool pool(poolThreads);
  // Allocate per-worker RT workspaces & Bellman scratch once across all batches (ws1/ws2 are
  // reused by Phase A for game simulation & ply-3 TB checks, and the full scratch by Phase C).
  std::vector<das::RtBellmanLabelScratch> workerScratches(static_cast<size_t>(poolThreads));
  const int exploreBuckets =
      std::clamp(static_cast<int>(std::llround(cfg.exploreFrac * 100.0)), 0, 100);
  int64_t gamesRun = 0;
  bool hitMoveCap = false;

  for (int64_t batchStart = 0; batchStart < static_cast<int64_t>(cfg.maxGames)
                               && static_cast<int>(ds.decisions.size()) < cfg.numDecisions
                               && !hitMoveCap;) {
    const int remNeeded = cfg.numDecisions - static_cast<int>(ds.decisions.size());
    const int desiredBatch = (remNeeded < 64)
                                 ? std::min(HARVEST_BATCH_GAMES, std::max(16, remNeeded * 2))
                                 : HARVEST_BATCH_GAMES;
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

    // Phase A: Fast parallel RT game simulation emitting pending capture descriptors.
    std::atomic<int> nextBi{0};
    pool.run([&](int tid) {
      das::RtDecisionWorkspace &ws = *workerScratches[static_cast<size_t>(tid)].ws1;
      das::RtDecisionWorkspace &wsCheck = *workerScratches[static_cast<size_t>(tid)].ws2;
      das::TbNnPrecomputeOptions playOpts{};
      playOpts.gamma = gamma;
      playOpts.discountMode = discMode;
      playOpts.outMargin = cfg.outMargin;
      playOpts.outCfg = das::NnSearchConfig20::ply2();
      playOpts.rngMode = rngMode;
      playOpts.stationaryLevel = true;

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
        GameState state = das::board20ToGameState(board, level, evalStartLines, bc, AGGRO);
        int curPiece = rng.sampleOpeningPiece(rngMode);
        int nextPiece = rng.sampleNextPiece(rngMode, curPiece);
        int dasCharge = das::DAS_MAX_CHARGE;
        int lines = 0;
        int capturedInGame = 0;
        int lastCapStep = -cfg.minPieceSpacing;
        auto &localPending = batchPending[static_cast<size_t>(bi)];

        for (int step = 0; step < 2000 && (cfg.maxLines <= 0 || lines < cfg.maxLines); ++step) {
          playOpts.dasCharge = dasCharge;
          playOpts.reactionTime = (step == 0) ? 0 : rtFrames;
          const auto ch =
              das::chooseTbNnRtMove(state, curPiece, nextPiece, &tb, &nn, tables, ws, playOpts, bc);
          if (!ch.hasMove) {
            break;
          }
          const int nCells = ws.numCells();
          // Capture mid-game (step >= 1) allOut crisis decisions with >= 2 legal cells.
          // Because outCfg.ply >= 2, !ch.anyPly1InTb && !ch.usedAllOutFallback is exact Tier 1.
          if (step >= 1
              && !ch.anyPly1InTb
              && nCells >= 2
              && capturedInGame < cfg.maxPerGame
              && (step - lastCapStep) >= cfg.minPieceSpacing) {
            uint8_t tier = 0U;
            if (!ch.usedAllOutFallback) {
              if (needTier[1]) {
                tier = 1U;
              }
            } else if (needTier[2] || needTier[3]) {
              const bool ply3Tb = das::hasPly3TbReentryRt20(
                  board, curPiece, nextPiece, dasCharge, tb, &nn, tables, gamma, discMode, rngMode,
                  cfg.ply3BeamK1, cfg.ply3BeamK2, wsCheck);
              tier = ply3Tb ? 2U : 3U;
            }
            if (tier != 0U && needTier[tier]) {
              PendingCapture pc{};
              pc.board = board;
              pc.curPiece = static_cast<int8_t>(curPiece);
              pc.nextPiece = static_cast<int8_t>(nextPiece);
              pc.dasCharge = static_cast<int8_t>(dasCharge);
              pc.crisisTier = tier;
              pc.sourceGame = static_cast<uint32_t>(g);
              localPending.push_back(pc);
              ++capturedInGame;
              lastCapStep = step;
              if (capturedInGame >= cfg.maxPerGame) {
                break;
              }
            }
          }

          if (isExploreGame && cfg.exploreEps > 0.0 && rng.nextUniform01() < cfg.exploreEps) {
            const auto &cells = ws.getOrCreateAuxScratch<das::detail::RtEvalScratch>().cells;
            const int ridx = static_cast<int>(rng.nextU64() % static_cast<uint64_t>(nCells));
            const auto &rc = cells[ridx];
            lines += static_cast<int>(rc.lc);
            board = das::Board20::fromRows(rc.afterRows);
            state = das::board20ToGameState(board, level, evalStartLines, bc, AGGRO);
            dasCharge = static_cast<int>(rc.bestOverallDas);
          } else {
            lines += ch.linesCleared;
            board = ch.afterBoard;
            state = ch.afterState;
            dasCharge = ch.dasChargeAfter;
          }
          curPiece = nextPiece;
          nextPiece = rng.sampleNextPiece(rngMode, curPiece);
        }
      }
    });

    // Phase B: Single-threaded exact game-order quota acceptance.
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

    // Phase C: Per-decision dynamic work-stealing exact RT Bellman labeling on accepted captures.
    if (!acceptedBatch.empty()) {
      const size_t nAccepted = acceptedBatch.size();
      if (labeledBatch.size() < nAccepted) {
        labeledBatch.resize(nAccepted);
      }
      const int activeThreads = std::min(poolThreads, static_cast<int>(nAccepted));
      std::atomic<size_t> nextCap{0};
      pool.run([&](int tid) {
        if (tid >= activeThreads) {
          return;
        }
        das::RtBellmanLabelScratch &sc = workerScratches[static_cast<size_t>(tid)];
        for (;;) {
          const size_t ci = nextCap.fetch_add(1, std::memory_order_relaxed);
          if (ci >= nAccepted) {
            break;
          }
          const auto &pc = acceptedBatch[ci];
          auto &lc = labeledBatch[ci];
          das::labelDecisionRtBellman20(
              pc.board, static_cast<int>(pc.curPiece), static_cast<int>(pc.nextPiece),
              static_cast<int>(pc.dasCharge), pc.crisisTier, pc.sourceGame, tb, nn, tables,
              cfg.outMargin, cfg.tier2Ply3K2, sc, lc.rec, lc.moves);
        }
      });

      for (size_t ci = 0; ci < nAccepted; ++ci) {
        auto &lc = labeledBatch[ci];
        if (lc.moves.empty()) {
          continue;
        }
        if (static_cast<uint64_t>(ds.moves.size()) + lc.moves.size()
            > das::OUT_OF_TB_TEACHER_MAX_MOVES) {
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
              "[out-of-tb-teacher-rt] games=%lld dec=%zu/%d (T1=%d/%d T2=%d/%d T3=%d/%d) moves=%zu "
              "(%.1fs)\n",
              static_cast<long long>(gamesRun), ds.decisions.size(), cfg.numDecisions, tierGot[1],
              tierQuota[1], tierGot[2], tierQuota[2], tierGot[3], tierQuota[3], ds.moves.size(),
              el);
      fflush(stderr);
    }
  }

  if (ds.decisions.empty()) {
    fprintf(stderr, "Error: harvested 0 NB RT out-of-TB teacher decisions across %lld games\n",
            static_cast<long long>(gamesRun));
    return 1;
  }

  ds.header = das::makeOutOfTbTeacherHeaderRt(static_cast<uint32_t>(ds.decisions.size()),
                                              static_cast<uint32_t>(ds.moves.size()), tb.header(),
                                              cfg.seed);

  std::string err;
  if (!das::writeOutOfTbTeacherDataset(cfg.outPath, ds, &err)) {
    fprintf(stderr, "Error saving SRDIGT02: %s\n", err.c_str());
    return 1;
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Harvested %zu NB RT out-of-TB teacher decisions (%zu moves) -> %s in %.2fs (%lld games, "
         "seed=%llu, rt=%d, K=%d):\n",
         ds.decisions.size(), ds.moves.size(), cfg.outPath.c_str(), sec,
         static_cast<long long>(gamesRun), static_cast<unsigned long long>(cfg.seed), rtFrames,
         tb.numDasBuckets());
  printf("  tiers: T1(allOut/TB2)=%d | T2(DM/TB3)=%d | T3(TripleMiss)=%d (2stepK2=%d)\n",
         tierGot[1], tierGot[2], tierGot[3], cfg.tier2Ply3K2);
  if (hitMoveCap) {
    fprintf(stderr,
            "Warning: hit OUT_OF_TB_TEACHER_MAX_MOVES (%llu) with %zu/%d decisions (saved)\n",
            static_cast<unsigned long long>(das::OUT_OF_TB_TEACHER_MAX_MOVES), ds.decisions.size(),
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

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;

  std::string tbPath;
  std::string nnPath;
  HarvestTeacherConfig cfg{};
  bool hasMaxLines = false;
  bool hasRolloutN = false;
  bool hasRolloutLen = false;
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
          || static_cast<uint64_t>(cfg.numDecisions) > das::OUT_OF_TB_TEACHER_MAX_DECISIONS) {
        fprintf(stderr, "Error: invalid --num-decisions (expected 1..%llu)\n",
                static_cast<unsigned long long>(das::OUT_OF_TB_TEACHER_MAX_DECISIONS));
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
          || cfg.tier2Ply3K2 > das::MAX_PLY3_BEAM_K2) {
        fprintf(stderr, "Error: invalid --tier2-ply3-k2 (expected 0..%d)\n", das::MAX_PLY3_BEAM_K2);
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--allout-ply3-beam=", val)) {
      if (!markUniqueFlag(seenFlags, "--allout-ply3-beam")) {
        return 1;
      }
      if (!parsePly3Beam(val, das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, cfg.ply3BeamK1,
                         cfg.ply3BeamK2)
          || cfg.ply3BeamK1 <= 0
          || cfg.ply3BeamK2 <= 0) {
        fprintf(stderr,
                "Error: invalid --allout-ply3-beam (expected K1xK2, 1<=K1<=%d, 1<=K2<=%d)\n",
                das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2);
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
      hasRolloutN = true;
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
      hasRolloutLen = true;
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

  // Auto-detect stationary regime from --tb magic and explicitly reject SRTBS001 & SRTBV003.
  const std::string tbMagic = das::peekFileMagic(tbPath);
  if (tbMagic.size() != 8U) {
    fprintf(stderr, "Error: cannot read 8-byte magic from --tb '%s'\n", tbPath.c_str());
    return 1;
  }
  if (std::memcmp(tbMagic.data(), das::TABLEBASE_FH_MAGIC, 8) == 0) {
    fprintf(stderr, "Error: finite-horizon SRTBS001 tablebase is not supported by "
                    "harvest_out_of_tb_teacher_20row (stationary SRTBV004 and SRTBN002 only)\n");
    return 1;
  }
  if (std::memcmp(tbMagic.data(), das::TABLEBASE_V3_MAGIC, 8) == 0) {
    fprintf(stderr,
            "Error: 0-frame SRTBV003 tablebase is not supported by harvest_out_of_tb_teacher_20row "
            "(stationary SRTBV004 and SRTBN002 only)\n");
    return 1;
  }

  const bool isNnbTb = (std::memcmp(tbMagic.data(), das::NNB_TB_MAGIC, 8) == 0);
  const bool isRtTb = (std::memcmp(tbMagic.data(), das::TABLEBASE_V4_MAGIC, 8) == 0);
  if (!isNnbTb && !isRtTb) {
    fprintf(stderr,
            "Error: unsupported --tb magic in '%s' (expected stationary SRTBV004 or SRTBN002)\n",
            tbPath.c_str());
    return 1;
  }

  std::string err;
  if (isNnbTb) {
    if (!hasRolloutN) {
      cfg.rolloutN = 64;
    }
    das::IndexedNnbTablebase tb;
    if (!tb.load(tbPath, &err)) {
      fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
      return 1;
    }
    das::TinyDasNet nn;
    if (!nn.loadForMode(nnPath, das::PlayMode::NoNextBox, &err)) {
      fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
      return 1;
    }
    if (nn.isHorizonNormalized) {
      fprintf(stderr, "Error: --nn must be a stationary SRNNN002 net (got horizon-normalized)\n");
      return 1;
    }
    if (nn.rngMode != tb.rngMode()) {
      fprintf(stderr, "Error: --nn rng (%s) does not match --tb rng (%s)\n",
              das::rngModeName(nn.rngMode), das::rngModeName(tb.rngMode()));
      return 1;
    }
    if (!das::nnLevelMatches(nn, tb.level())) {
      fprintf(stderr, "Error: --nn trainedLevel (%u, fv=%u) does not match --tb level (%d)\n",
              static_cast<unsigned>(nn.trainedLevel), nn.featureVersion, tb.level());
      return 1;
    }
    if (!hasMaxLines) {
      cfg.maxLines = (tb.level() == 18) ? 130 : 100;
    }
    return runHarvestNnb(tb, nn, cfg);
  }

  // Next-Box stationary RT mode (SRTBV004): pure eval.cpp-free Bellman only.
  if (cfg.rolloutN > 0 || hasRolloutLen) {
    fprintf(stderr, "Error: --rollout-n > 0 and --rollout-len are not supported in NB RT mode "
                    "(NB RT out-of-TB teacher uses pure Bellman without eval.cpp rollouts)\n");
    return 1;
  }

  das::IndexedDasRtTablebase tb;
  if (!tb.open(tbPath, &err)) {
    fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
    return 1;
  }
  das::TinyDasNet nn;
  if (!nn.loadForMode(nnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
    return 1;
  }
  if (nn.isHorizonNormalized) {
    fprintf(stderr, "Error: --nn must be a stationary SRNNV001 net (got SRNNF001)\n");
    return 1;
  }
  if (nn.rngMode != tb.rngMode()) {
    fprintf(stderr, "Error: --nn rng (%s) does not match --tb rng (%s)\n",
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
  if (!hasMaxLines) {
    cfg.maxLines = (tb.level() == 18) ? 130 : 100;
  }
  return runHarvestRt(tb, nn, cfg);
}
