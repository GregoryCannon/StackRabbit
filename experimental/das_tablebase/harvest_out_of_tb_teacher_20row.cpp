// Deterministic parallel 3-phase harvester for frozen SRDIGT03 (finite-horizon SRTBS001) and
// SRDIGT02 (stationary 0-frame SRTBV003 [10 Hz / 30 Hz], RT SRTBV004, and NNB SRTBN002) out-of-TB
// teacher datasets.
//
// Captures real messy/allOut decisions across Tier 1 (allOut/ply2TB2), Tier 2 (DoubleMiss/ply3TB3),
// Tier 3 (TripleMiss), and (in FH mode) Tier 4 (direct mixed IN/OUT frontier exits) via
// thread-count-independent batching:
//   Phase 0 (FH): Parallel uniform off-policy 1-step mixed IN/OUT frontier exits from fhTb keys.
//   Phase A: Parallel game simulation emitting lightweight pending capture descriptors (with
//            optional stationary prefix warm-up, staggered top-4 explore perturbations,
//            non-terminating per-band caps, and BAND_WIDTH = 2 lockstep sweeps for SRTBS001).
//   Phase B: Single-threaded exact game-order quota acceptance (2D 10-line band x tier for FH).
//   Phase C: Per-decision dynamic work-stealing teacher labeling on accepted captures only
//            (supporting 1..4 member FH ensemble pointwise-minimum Bellman leaves).
// Guarantees 1T == MT bit-identical SRDIGT02 / SRDIGT03 outputs across all modes.
//
// Teacher targets per decision:
//   - NB RT stationary (SRTBV004 -> SRDIGT02) & finite-horizon (SRTBS001 -> SRDIGT03), pure
//     Bellman, eval.cpp-free:
//       1 OutOfTbTeacherMoveRec per unique ply-1 cell (endingDasBucket = bestBucketForCell[i]),
//       labeled by the exact RtDecisionWorkspace phantom-collapsed RT Bellman operator grounded
//       in authoritative TB + frozen teacher NNUE:
//         * T1 (or --tier2-ply3-k2=0): exact 1-step RT Bellman.
//         * T2 & T3 (k2 >= 1): depth-consistent 2-step RT beam Bellman with -1e30 masking on
//           unexpanded out-of-TB ply-2 cells and decision-wide uniform outMargin.
//       SRDIGT03 stores undiscounted raw NES points with exact L + lc >= terminalLines -> 0.0.
//   - NB 0f stationary (SRTBV003 [10 Hz / 30 Hz] -> SRDIGT02), pure Bellman, eval.cpp-free:
//       1 OutOfTbTeacherMoveRec per legal ply-1 placement (endingDasBucket = 0, dasCharge = 16),
//       labeled by exact 0-frame Bellman (`labelDecisionV3Bellman20`) grounded in authoritative
//       TB + frozen teacher NNUE:
//         * T1 (or --tier2-ply3-k2=0): exact 1-step Bellman over all legal ply-2 replies.
//         * T2 & T3 (k2 >= 1): depth-consistent 2-step beam Bellman with decision-wide uniform
//           outMargin / allOutMargin.
//   - NNB (SRTBN002 -> SRDIGT02):
//       * T1 & T3: exact unpruned 2-ply Bellman (evalPostLockExpectimax1Ply).
//       * T2: depth-consistent 3-ply beam Bellman (evalPostLockExpectimax2PlyBeam, k2).
//       * T3: optional TB-grounded Eval-AGGRO paired rollout Q-values (--rollout-n).

#include "cli_utils_20row.hpp"
#include "dig_benchmark_dataset_20row.hpp"
#include "eval_adapter.hpp"
#include "fh_teacher_harvest_20row.hpp"
#include "nnb_search_20row.hpp"
#include "out_of_tb_teacher_20row.hpp"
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
// Thread-count-independent batch sizes guarantee 1T == MT bit-identical harvests.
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
  double allOutMargin = 0.0;
  int numDecisions = 40000;
  int maxGames = 100000;
  int maxLines = 100;
  int maxPerGame = 8;
  bool hasExplicitMaxPerGame = false;
  int maxPerBand = das::FH_DEFAULT_MAX_PER_BAND;
  int minPieceSpacing = 2;
  double exploreFrac = 0.20;
  double exploreEps = 0.15;
  double offPolicyFrac = das::FH_DEFAULT_OFF_POLICY_FRAC;
  int tier2Ply3K2 = 3;
  int ply3BeamK1 = 4;
  int ply3BeamK2 = 4;
  bool tier4Ply3 = false;
  bool rootsOnly = false;
  int rolloutN = 0;
  int rolloutLen = 10;
  uint64_t seed = 60000000ULL;
  int threads = 1;
  das::FhPrefixWarmupConfig20 prefix{};
};

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage (auto-detects SRTBS001 FH, SRTBV004 NB RT, SRTBV003 NB 0f, or SRTBN002 NNB from "
      "--tb):\n"
      "  %s --tb=TB_PATH --nn=NN_PATHS --out=OUT_SRDIGT [options]\n"
      "  --nn=PATHS               Teacher NNUE(s): 1..4 comma-separated SRNNF002/SRNNF001 seeds\n"
      "                           for SRTBS001 (pointwise min), or 1 stationary net for\n"
      "                           SRTBV004/SRTBV003/SRTBN002\n"
      "  --num-decisions=N        Target decisions (FH: 2D 10-line band x [35%% T4 / 25%% T1 /\n"
      "                           20%% T2 / 20%% T3]; stat: 30/30/40%% T1/T2/T3; def 40000, max "
      "%llu)\n"
      "  --max-games=N            Hard cap on harvest games (default 100000)\n"
      "  --max-lines=N            Stationary-only lines/game (default 100 L19 / 130 L18; 0=uncap)\n"
      "  --max-per-game=N         Max decisions per game (stat default 8; FH optional cap, 1..64)\n"
      "  --max-per-band=N         (SRTBS001 only) Non-terminating max captures per 10-line band\n"
      "                           per game (default 2, 1..64)\n"
      "  --min-spacing=N          Min pieces between captures in same game (default 2)\n"
      "  --explore-frac=F         Fraction of games with epsilon exploration (default 0.20)\n"
      "  --explore-eps=F          Epsilon on exploration games (default 0.08 FH / 0.15 stat)\n"
      "  --off-policy-frac=F      (SRTBS001 only) Fraction of each band from uniform in-TB 1-step\n"
      "                           frontier exits in [0, 1] (default 0.15)\n"
      "  --out-margin=F           Mixed IN/OUT safety margin (stationary: Tetris-eq; SRTBS001:\n"
      "                           [0..1] in 36k-pt units for SRNNF002 or fraction of E(L) for\n"
      "                           SRNNF001; default 0.05)\n"
      "  --allout-margin=F        (SRTBS001/SRTBV004/SRTBV003) Finite pessimism margin applied "
      "to\n"
      "                           all-OUT Bellman leaves (SRTBS001: [0..1); stationary: Tetris-eq\n"
      "                           >= 0; default 0.0)\n"
      "  --tier2-ply3-k2=K        Depth-consistent 2-step beam width (NB/FH: T2 & T3; NNB: T2;\n"
      "                           default 3, 0=1-step)\n"
      "  --tier4-ply3=0|1         (SRTBS001 only) Use 2-step beam on Tier 4 out-of-TB moves\n"
      "                           (default 0 = exact 1-step Bellman; requires --tier2-ply3-k2 > "
      "0)\n"
      "  --roots-only             (SRTBS001/SRTBV004) Skip Phase C Bellman labeling and emit root\n"
      "                           decisions + ply-1 moves with zeroed targets (for CRN "
      "relabeling)\n"
      "  --allout-ply3-beam=K1xK2 Tier 2/3 ply-3 re-entry beam (default 4x4, 1<=K1,K2<=%d)\n"
      "  --relabel-from=PATH      (SRTBV004/SRTBV003/SRTBN002) Skip Phase A simulation and "
      "re-label\n"
      "                           an existing SRDIGT02/01 dataset's crisis boards against (--tb,\n"
      "                           --nn)\n"
      "  --exclude-keys-from=PATHS Exclude decision root boards appearing in 1..4 comma-separated\n"
      "                           SRDIGT03/02/01 or SRDIG002/01 datasets (exact RowsOnlyKey)\n"
      "  --prefix-tb=PATH         (SRTBS001 only) Stationary SRTBV004 for prefix warm-up\n"
      "  --prefix-nn=PATH         (SRTBS001 only) Stationary SRNNV001 for prefix warm-up\n"
      "  --prefix-lines=N         (SRTBS001 only) Warm-up lines before entering FH (default 20)\n"
      "  --prefix-margin=F        (SRTBS001 only) Prefix NNUE safety margin (default 0.10)\n"
      "  --prefix-empty-frac=F    (SRTBS001 only) Fraction of empty-board starts (default 0.05)\n"
      "  --rollout-n=N            NNB-only Eval-AGGRO rollouts on T3 (default 64 NNB / 0 NB;\n"
      "                           rejected >0 in NB/FH)\n"
      "  --rollout-len=L          NNB-only rollout horizon in pieces (default 10; rejected in\n"
      "                           NB/FH)\n"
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
  uint16_t lines = 0U;
  uint32_t sourceGame = 0U;
};

struct alignas(128) LabeledCapture {
  das::OutOfTbTeacherDecisionRec rec{};
  std::vector<das::OutOfTbTeacherMoveRec> moves;
};

void computeTierQuotas(int numDecisions, int tierQuota[4]) noexcept {
  const int q1 = static_cast<int>(std::llround(numDecisions * TIER1_QUOTA_FRAC));
  const int q2 = static_cast<int>(std::llround(numDecisions * TIER2_QUOTA_FRAC));
  const int q3 = std::max(1, numDecisions - q1 - q2);
  tierQuota[0] = 0;
  tierQuota[1] = q1;
  tierQuota[2] = q2;
  tierQuota[3] = q3;
}

void acceptBatchQuota(const std::vector<std::vector<PendingCapture>> &batchPending, int batchCount,
                      int currentDecisions, int numDecisions, const int tierQuota[4],
                      const int tierGot[4], int64_t &gamesRun,
                      std::vector<PendingCapture> &acceptedOut) {
  acceptedOut.clear();
  int plannedGot[4] = {0, tierGot[1], tierGot[2], tierGot[3]};
  int plannedTotal = currentDecisions;
  for (int bi = 0; bi < batchCount && plannedTotal < numDecisions; ++bi) {
    ++gamesRun;
    for (const auto &pc : batchPending[static_cast<size_t>(bi)]) {
      if (plannedGot[pc.crisisTier] >= tierQuota[pc.crisisTier]) {
        continue;
      }
      acceptedOut.push_back(pc);
      ++plannedGot[pc.crisisTier];
      ++plannedTotal;
      if (plannedTotal >= numDecisions) {
        break;
      }
    }
  }
}

void appendLabeledBatch(const std::vector<LabeledCapture> &labeledBatch, size_t nAccepted,
                        das::OutOfTbTeacherDataset &ds, int tierGot[4], bool &hitMoveCap) {
  for (size_t ci = 0; ci < nAccepted; ++ci) {
    const auto &lc = labeledBatch[ci];
    if (lc.moves.empty()) {
      continue;
    }
    if (static_cast<uint64_t>(ds.moves.size()) + lc.moves.size()
        > das::OUT_OF_TB_TEACHER_MAX_MOVES) {
      hitMoveCap = true;
      break;
    }
    das::OutOfTbTeacherDecisionRec rec = lc.rec;
    rec.moveOffset = static_cast<uint32_t>(ds.moves.size());
    ds.decisions.push_back(rec);
    ds.moves.insert(ds.moves.end(), lc.moves.begin(), lc.moves.end());
    ++tierGot[rec.crisisTier];
  }
}

int finalizeHarvestExitCode(const das::OutOfTbTeacherDataset &ds, const HarvestTeacherConfig &cfg,
                            bool hitMoveCap) {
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

struct NnbEvalContexts {
  EvalContext ctxStd{};
  EvalContext ctxOutOfTb{};
};

NnbEvalContexts makeNnbEvalContexts(int level, const das::BackendContexts &bc) {
  const int evalStartLines = stationaryEvalStartLines(level);
  GameState gsStd{};
  gsStd.level = level;
  gsStd.lines = evalStartLines;
  gsStd.numTrueHoles = 0;
  GameState gsOutOfTb = gsStd;
  gsOutOfTb.numTrueHoles = 1;
  NnbEvalContexts out{};
  out.ctxStd = getEvalContext(gsStd, bc.lookup, false, AGGRO);
  out.ctxOutOfTb = getEvalContext(gsOutOfTb, bc.lookup, false, AGGRO);
  return out;
}

void appendTier3RolloutsNnb(const das::Board20 &board, int curPiece, uint8_t crisisTier, int level,
                            const das::StepDiscountTable20 &disc,
                            const das::IndexedNnbTablebase &tb, const das::TinyDasNet &nn,
                            const das::BackendContexts &bc, const EvalContext &ctxOutOfTb,
                            const EvalContext &ctxStd, const HarvestTeacherConfig &cfg,
                            std::vector<LockPlacement> &evalMoves, std::vector<int8_t> &seqBuf,
                            das::OutOfTbTeacherDecisionRec &recOut,
                            std::vector<das::OutOfTbTeacherMoveRec> &movesOut) {
  if (crisisTier != 3U || cfg.rolloutN <= 0 || cfg.rolloutLen <= 0) {
    return;
  }
  const int moveCount = static_cast<int>(movesOut.size());
  recOut.hasRolloutQ = 1U;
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
  for (int m = 0; m < moveCount; ++m) {
    das::OutOfTbTeacherMoveRec &mr = movesOut[static_cast<size_t>(m)];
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
      const int8_t *seqPtr = &seqBuf[static_cast<size_t>(r) * static_cast<size_t>(cfg.rolloutLen)];
      sumQ += runOneEvalRolloutNnb(gs1, rew1, dFac1, seqPtr, cfg.rolloutLen, level, evalStartLines,
                                   ctxOutOfTb, ctxStd, tb, nn, disc, cfg.outMargin, evalMoves);
    }
    mr.qRollout = static_cast<float>(std::max(0.0, sumQ / static_cast<double>(cfg.rolloutN)));
  }
}

void finalizeNnbDecisionMoves(const das::Board20 &board, int curPiece, uint8_t crisisTier,
                              int level, const das::StepDiscountTable20 &disc,
                              const das::IndexedNnbTablebase &tb, const das::TinyDasNet &nn,
                              const das::BackendContexts &bc, const EvalContext &ctxOutOfTb,
                              const EvalContext &ctxStd, const HarvestTeacherConfig &cfg,
                              bool anyMoveHitTb, const std::vector<MoveBellmanTmpNnb> &tmpBuf,
                              std::vector<LockPlacement> &evalMoves, std::vector<int8_t> &seqBuf,
                              das::OutOfTbTeacherDecisionRec &recOut,
                              std::vector<das::OutOfTbTeacherMoveRec> &movesOut) {
  const int moveCount = static_cast<int>(movesOut.size());
  float bestBellmanQ = 0.0f;
  for (int m = 0; m < moveCount; ++m) {
    das::OutOfTbTeacherMoveRec &mr = movesOut[static_cast<size_t>(m)];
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
  recOut.vParentBellman = bestBellmanQ;
  appendTier3RolloutsNnb(board, curPiece, crisisTier, level, disc, tb, nn, bc, ctxOutOfTb, ctxStd,
                         cfg, evalMoves, seqBuf, recOut, movesOut);
}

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

  finalizeNnbDecisionMoves(board, curPiece, cap.crisisTier, level, disc, tb, nn, bc, ctxOutOfTb,
                           ctxStd, cfg, anyMoveHitTb, tmpBuf, evalMoves, seqBuf, out.rec,
                           out.moves);
}

// Fused NNB relabel classifier + Bellman labeler delegating core classification/Bellman math to
// `das::classifyAndLabelNnbBellman20`, followed by optional Tier 3 Eval-AGGRO paired rollouts.
DAS_NN_NOINLINE void classifyAndLabelNnbForRelabel(
    const das::OutOfTbTeacherDecisionRec &src, int level, int gravity,
    const das::StepDiscountTable20 &disc, const das::IndexedNnbTablebase &tb,
    const das::TinyDasNet &nn, const das::BackendContexts &bc, const EvalContext &ctxOutOfTb,
    const EvalContext &ctxStd, const HarvestTeacherConfig &cfg, das::PlacementList &pl,
    std::vector<LockPlacement> &evalMoves, std::vector<int8_t> &seqBuf,
    std::vector<das::NnbRelabelBellmanMove20> &bellmanMoves, das::RelabelSlot &slot) {
  const das::Board20 board = das::Board20::fromRows(src.rows);
  const int curPiece = static_cast<int>(src.curPiece);
  const das::NnbRelabelBellmanResult20 rel = das::classifyAndLabelNnbBellman20(
      board, curPiece, gravity, disc, tb, nn, cfg.outMargin, cfg.ply3BeamK1, cfg.ply3BeamK2,
      cfg.tier2Ply3K2, pl, bellmanMoves);
  if (rel.outcome == das::NnbRelabelOutcome::SkippedInTb) {
    slot.status = das::RelabelSlotStatus::SkippedInTb;
    return;
  }
  if (rel.outcome != das::NnbRelabelOutcome::Kept || bellmanMoves.empty()) {
    slot.status = das::RelabelSlotStatus::SkippedUnplayable;
    return;
  }

  slot.rec = {};
  std::memcpy(slot.rec.rows, board.rows(), sizeof(slot.rec.rows));
  slot.rec.moveCount = static_cast<uint16_t>(bellmanMoves.size());
  slot.rec.curPiece = src.curPiece;
  slot.rec.nextPiece = -1;
  slot.rec.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
  slot.rec.crisisTier = rel.crisisTier;
  slot.rec.hasRolloutQ = 0U;
  slot.rec.lines = 0U;
  slot.rec.sourceGame = src.sourceGame;
  slot.rec.vParentBellman = rel.vParentBellman;

  slot.moves.resize(bellmanMoves.size());
  for (size_t m = 0; m < bellmanMoves.size(); ++m) {
    const auto &bm = bellmanMoves[m];
    auto &mr = slot.moves[m];
    mr = {};
    std::memcpy(mr.afterRows, bm.afterRows, sizeof(mr.afterRows));
    mr.linesCleared = bm.linesCleared;
    mr.flags = bm.isTerminal
                   ? (das::OUT_OF_TB_MOVE_FLAG_TERMINAL | das::OUT_OF_TB_MOVE_FLAG_SUPERVISED)
                   : das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
    mr.endingDasBucket = 0U;
    mr.contBellman = bm.contBellman;
    mr.qBellman = bm.qBellman;
  }

  appendTier3RolloutsNnb(board, curPiece, rel.crisisTier, level, disc, tb, nn, bc, ctxOutOfTb,
                         ctxStd, cfg, evalMoves, seqBuf, slot.rec, slot.moves);
  slot.status = das::RelabelSlotStatus::Kept;
}

int runHarvestNnb(const das::IndexedNnbTablebase &tb, const das::TinyDasNet &nn,
                  const HarvestTeacherConfig &cfg,
                  const das::OutOfTbBoardKeySet *excludeKeys = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  const int level = tb.level();
  const int gravity = das::getGravity20(level);
  const das::RngMode rngMode = tb.rngMode();
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();
  const auto disc = das::StepDiscountTable20::make(gamma, discMode);
  const das::BackendContexts bc = das::BackendContexts::make10Hz();

  const NnbEvalContexts evalCtxs = makeNnbEvalContexts(level, bc);
  const EvalContext &ctxStd = evalCtxs.ctxStd;
  const EvalContext &ctxOutOfTb = evalCtxs.ctxOutOfTb;

  int tierQuota[4] = {};
  computeTierQuotas(cfg.numDecisions, tierQuota);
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
            const uint8_t tier = das::classifyNnbCrisisTier20(ch);
            if (needTier[tier]
                && (excludeKeys == nullptr || !excludeKeys->containsRows(board.rows()))) {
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
    acceptBatchQuota(batchPending, batchCount, static_cast<int>(ds.decisions.size()),
                     cfg.numDecisions, tierQuota, tierGot, gamesRun, acceptedBatch);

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

      appendLabeledBatch(labeledBatch, nAccepted, ds, tierGot, hitMoveCap);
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
  return finalizeHarvestExitCode(ds, cfg, hitMoveCap);
}

int runRelabelNnb(const std::string &relabelFromPath, const das::IndexedNnbTablebase &tb,
                  const das::TinyDasNet &nn, const HarvestTeacherConfig &cfg,
                  const das::OutOfTbBoardKeySet *excludeKeys = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  std::string err;
  das::OutOfTbTeacherDataset srcDs;
  if (!das::loadOutOfTbTeacherDataset(relabelFromPath, srcDs, &err)) {
    fprintf(stderr, "Error loading --relabel-from '%s': %s\n", relabelFromPath.c_str(),
            err.c_str());
    return 1;
  }
  // Source move payloads are unused during relabeling; drop immediately to avoid 2x-3x RAM overlap.
  std::vector<das::OutOfTbTeacherMoveRec>().swap(srcDs.moves);

  if (srcDs.isFiniteHorizon()) {
    fprintf(stderr, "Error: --relabel-from source is finite-horizon SRDIGT03 (expected stationary "
                    "SRDIGT02/01)\n");
    return 1;
  }
  if (!das::outOfTbTeacherHeaderMatchesNnbTbForRelabel(srcDs.header, tb.header(), &err,
                                                       "--relabel-from")) {
    fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }
  if (srcDs.decisions.empty()) {
    fprintf(stderr, "Error: --relabel-from '%s' has 0 decisions\n", relabelFromPath.c_str());
    return 1;
  }
  const size_t nSrc = srcDs.decisions.size();
  if (static_cast<uint64_t>(nSrc) > das::OUT_OF_TB_TEACHER_MAX_DECISIONS) {
    fprintf(stderr, "Error: --relabel-from '%s' exceeds OUT_OF_TB_TEACHER_MAX_DECISIONS\n",
            relabelFromPath.c_str());
    return 1;
  }
  for (size_t idx = 0; idx < nSrc; ++idx) {
    const auto &d = srcDs.decisions[idx];
    if (d.curPiece < 0 || d.curPiece >= das::NUM_PIECES) {
      fprintf(stderr, "Error: --relabel-from decision %zu has out-of-range curPiece\n", idx);
      return 1;
    }
    if (!das::validateOutOfTbTeacherRows(d.rows, "decision", idx, &err)) {
      fprintf(stderr, "Error: %s\n", err.c_str());
      return 1;
    }
  }

  const int level = tb.level();
  const int gravity = das::getGravity20(level);
  const das::RngMode rngMode = tb.rngMode();
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();
  const auto disc = das::StepDiscountTable20::make(gamma, discMode);
  const das::BackendContexts bc = das::BackendContexts::make10Hz();
  const NnbEvalContexts evalCtxs = makeNnbEvalContexts(level, bc);

  struct alignas(128) NnbWorkerScratch {
    das::PlacementList pl{};
    std::vector<LockPlacement> evalMoves;
    std::vector<int8_t> seqBuf;
    std::vector<das::NnbRelabelBellmanMove20> bellmanMoves;
  };
  const size_t scratchThreads =
      static_cast<size_t>(das::detail::relabelWorkerThreads(nSrc, cfg.threads));
  std::vector<NnbWorkerScratch> scratches(scratchThreads);

  das::RelabelOutOfTbTeacherResult res{};
  das::detail::runParallelRelabelBatches(
      srcDs, cfg.threads, excludeKeys, res,
      [&](int tid, const das::OutOfTbTeacherDecisionRec &src, das::RelabelSlot &slot) {
        NnbWorkerScratch &ws = scratches[static_cast<size_t>(tid)];
        classifyAndLabelNnbForRelabel(src, level, gravity, disc, tb, nn, bc, evalCtxs.ctxOutOfTb,
                                      evalCtxs.ctxStd, cfg, ws.pl, ws.evalMoves, ws.seqBuf,
                                      ws.bellmanMoves, slot);
      });

  if (res.dataset.decisions.empty()) {
    fprintf(stderr,
            "Error: --relabel-from produced 0 out-of-TB NNB decisions against target TB "
            "(skippedInTb=%zu, skippedExcluded=%zu, skippedUnplayable=%zu)\n",
            res.skippedInTb, res.skippedExcluded, res.skippedUnplayable);
    return 1;
  }

  const uint32_t effRolloutLen = static_cast<uint32_t>(cfg.rolloutN > 0 ? cfg.rolloutLen : 0);
  res.dataset.header = das::makeOutOfTbTeacherHeaderNnb(
      static_cast<uint32_t>(res.dataset.decisions.size()),
      static_cast<uint32_t>(res.dataset.moves.size()), level, rngMode, discMode, gamma,
      srcDs.header.harvestSeed, effRolloutLen, static_cast<uint32_t>(cfg.rolloutN));

  if (!das::writeOutOfTbTeacherDataset(cfg.outPath, res.dataset, &err)) {
    fprintf(stderr, "Error saving SRDIGT02: %s\n", err.c_str());
    return 1;
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Relabeled %zu/%zu NNB out-of-TB teacher decisions (%zu moves, skippedInTb=%zu, "
         "skippedExcluded=%zu, skippedUnplayable=%zu) -> %s in %.2fs (gamma=%.5f [%s]):\n",
         res.dataset.decisions.size(), nSrc, res.dataset.moves.size(), res.skippedInTb,
         res.skippedExcluded, res.skippedUnplayable, cfg.outPath.c_str(), sec, gamma,
         das::discountModeName(discMode));
  printf("  tiers: T1(allOut/TB2)=%d | T2(DM/TB3)=%d (ply3K2=%d) | T3(TripleMiss)=%d "
         "(rolloutN=%d L=%u)\n",
         res.tierGot[1], res.tierGot[2], cfg.tier2Ply3K2, res.tierGot[3], cfg.rolloutN,
         effRolloutLen);
  if (res.hitMoveCap) {
    fprintf(stderr,
            "Warning: hit OUT_OF_TB_TEACHER_MAX_MOVES (%llu) with %zu/%zu decisions (saved)\n",
            static_cast<unsigned long long>(das::OUT_OF_TB_TEACHER_MAX_MOVES),
            res.dataset.decisions.size(), nSrc);
    return 2;
  }
  return 0;
}

// ---------------- NB RT Pure-Bellman Harvester (SRTBV004 + DasRtMoveTables) ----------------

void printStationaryNbLabelSummary(const das::OutOfTbTeacherDataset &ds) {
  double sumVp[4] = {0.0, 0.0, 0.0, 0.0};
  int cntVp[4] = {0, 0, 0, 0};
  double maxVp = 0.0;
  for (const auto &d : ds.decisions) {
    if (d.crisisTier >= 1U && d.crisisTier <= 3U) {
      sumVp[d.crisisTier] += static_cast<double>(d.vParentBellman);
      ++cntVp[d.crisisTier];
    }
    maxVp = std::max(maxVp, static_cast<double>(d.vParentBellman));
  }
  double maxCont = 0.0;
  for (const auto &m : ds.moves) {
    maxCont = std::max(maxCont, static_cast<double>(m.contBellman));
  }
  auto meanT = [&](int t) {
    return (cntVp[t] > 0) ? (sumVp[t] / static_cast<double>(cntVp[t])) : 0.0;
  };
  printf("  labels: T1_mean=%.3f | T2_mean=%.3f | T3_mean=%.3f | maxVp=%.3f | maxCont=%.3f\n",
         meanT(1), meanT(2), meanT(3), maxVp, maxCont);
}

int runHarvestRt(const das::IndexedDasRtTablebase &tb, const das::TinyDasNet &nn,
                 const HarvestTeacherConfig &cfg,
                 const das::OutOfTbBoardKeySet *excludeKeys = nullptr) {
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

  int tierQuota[4] = {};
  computeTierQuotas(cfg.numDecisions, tierQuota);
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
              && (step - lastCapStep) >= cfg.minPieceSpacing
              && (excludeKeys == nullptr || !excludeKeys->containsRows(board.rows()))) {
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
    acceptBatchQuota(batchPending, batchCount, static_cast<int>(ds.decisions.size()),
                     cfg.numDecisions, tierQuota, tierGot, gamesRun, acceptedBatch);

    // Phase C: Per-decision dynamic work-stealing exact RT Bellman labeling (or roots-only).
    if (!acceptedBatch.empty()) {
      const size_t nAccepted = acceptedBatch.size();
      if (labeledBatch.size() < nAccepted) {
        labeledBatch.resize(nAccepted);
      }
      const int activeThreads = std::min(poolThreads, static_cast<int>(nAccepted));
      std::atomic<size_t> nextCap{0};
      if (cfg.rootsOnly) {
        const int K = tb.numDasBuckets();
        pool.run([&](int tid) {
          if (tid >= activeThreads) {
            return;
          }
          das::RtDecisionWorkspace &ws = *workerScratches[static_cast<size_t>(tid)].ws1;
          das::detail::RtCellGeom cells[das::DAS_MAX_LOCK_MOVES];
          for (;;) {
            const size_t ci = nextCap.fetch_add(1, std::memory_order_relaxed);
            if (ci >= nAccepted) {
              break;
            }
            const auto &pc = acceptedBatch[ci];
            auto &lc = labeledBatch[ci];
            lc.rec = {};
            lc.moves.clear();
            const int startDas = std::clamp(static_cast<int>(pc.dasCharge), 0, DAS_CHARGE_MAX);
            ws.search(tables, pc.board, static_cast<int>(pc.curPiece), &startDas, 1,
                      /*forceZeroRt=*/false);
            const int nCells = ws.numCells();
            if (nCells <= 0 || nCells > das::DAS_MAX_LOCK_MOVES) {
              continue;
            }
            das::detail::buildRtCellGeom(pc.board, static_cast<int>(pc.curPiece), K,
                                         /*zeroRt=*/false, ws, cells);
            std::memcpy(lc.rec.rows, pc.board.rows(), sizeof(lc.rec.rows));
            lc.rec.moveCount = static_cast<uint16_t>(nCells);
            lc.rec.curPiece = pc.curPiece;
            lc.rec.nextPiece = pc.nextPiece;
            lc.rec.dasCharge = pc.dasCharge;
            lc.rec.crisisTier = pc.crisisTier;
            lc.rec.hasRolloutQ = 0U;
            lc.rec.reserved0 = 0U;
            lc.rec.lines = 0U;
            lc.rec.reserved1 = 0U;
            lc.rec.sourceGame = pc.sourceGame;
            lc.rec.vParentBellman = 0.0f;
            lc.moves.resize(static_cast<size_t>(nCells));
            for (int i = 0; i < nCells; ++i) {
              const das::detail::RtCellGeom &u = cells[i];
              das::OutOfTbTeacherMoveRec &mr = lc.moves[static_cast<size_t>(i)];
              mr = {};
              std::memcpy(mr.afterRows, u.afterRows, sizeof(mr.afterRows));
              mr.linesCleared = u.lc;
              mr.endingDasBucket = static_cast<uint8_t>(
                  das::dasChargeToBucket(static_cast<int>(u.bestOverallDas), K));
              uint8_t fl = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
              if (u.fitsKey && tb.findRow(u.afterKey) != nullptr) {
                fl |= das::OUT_OF_TB_MOVE_FLAG_IN_TB;
              }
              mr.flags = fl;
            }
          }
        });
      } else {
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
                cfg.outMargin, cfg.tier2Ply3K2, sc, lc.rec, lc.moves, cfg.allOutMargin);
          }
        });
      }

      appendLabeledBatch(labeledBatch, nAccepted, ds, tierGot, hitMoveCap);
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
  if (cfg.rootsOnly) {
    printf("  tiers: T1(allOut/TB2)=%d | T2(DM/TB3)=%d | T3(TripleMiss)=%d (roots-only; targets "
           "zeroed for external CRN relabeling)\n",
           tierGot[1], tierGot[2], tierGot[3]);
  } else {
    printf("  tiers: T1(allOut/TB2)=%d | T2(DM/TB3)=%d | T3(TripleMiss)=%d (2stepK2=%d, "
           "allOutM=%.3f)\n",
           tierGot[1], tierGot[2], tierGot[3], cfg.tier2Ply3K2, cfg.allOutMargin);
    printStationaryNbLabelSummary(ds);
  }
  return finalizeHarvestExitCode(ds, cfg, hitMoveCap);
}

int runRelabelRt(const std::string &relabelFromPath, const das::IndexedDasRtTablebase &tb,
                 const das::TinyDasNet &nn, const HarvestTeacherConfig &cfg,
                 const das::OutOfTbBoardKeySet *excludeKeys = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  std::string err;
  das::OutOfTbTeacherDataset srcDs;
  if (!das::loadOutOfTbTeacherDataset(relabelFromPath, srcDs, &err)) {
    fprintf(stderr, "Error loading --relabel-from '%s': %s\n", relabelFromPath.c_str(),
            err.c_str());
    return 1;
  }
  // Source move payloads are unused during relabeling; drop immediately to avoid 2x-3x RAM overlap.
  std::vector<das::OutOfTbTeacherMoveRec>().swap(srcDs.moves);

  das::RelabelOutOfTbTeacherRtConfig relCfg{};
  relCfg.outMargin = cfg.outMargin;
  relCfg.allOutMargin = cfg.allOutMargin;
  relCfg.tier2Ply3K2 = cfg.tier2Ply3K2;
  relCfg.ply3BeamK1 = cfg.ply3BeamK1;
  relCfg.ply3BeamK2 = cfg.ply3BeamK2;
  relCfg.threads = cfg.threads;

  const das::RelabelOutOfTbTeacherResult res =
      das::relabelOutOfTbTeacherRt20(srcDs, tb, nn, relCfg, excludeKeys);
  if (!res.ok) {
    fprintf(stderr, "Error: %s\n", res.error.c_str());
    return 1;
  }
  if (!das::writeOutOfTbTeacherDataset(cfg.outPath, res.dataset, &err)) {
    fprintf(stderr, "Error saving SRDIGT02: %s\n", err.c_str());
    return 1;
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Relabeled %zu/%zu NB RT out-of-TB teacher decisions (%zu moves, skippedInTb=%zu, "
         "skippedExcluded=%zu, skippedUnplayable=%zu) -> %s in %.2fs (rt=%u, K=%d, gamma=%.5f "
         "[%s]):\n",
         res.dataset.decisions.size(), srcDs.decisions.size(), res.dataset.moves.size(),
         res.skippedInTb, res.skippedExcluded, res.skippedUnplayable, cfg.outPath.c_str(), sec,
         tb.header().reactionTimeFrames, tb.numDasBuckets(), tb.gamma(),
         das::discountModeName(tb.discountMode()));
  printf(
      "  tiers: T1(allOut/TB2)=%d | T2(DM/TB3)=%d | T3(TripleMiss)=%d (2stepK2=%d, allOutM=%.3f)\n",
      res.tierGot[1], res.tierGot[2], res.tierGot[3], cfg.tier2Ply3K2, cfg.allOutMargin);
  printStationaryNbLabelSummary(res.dataset);
  if (res.hitMoveCap) {
    fprintf(stderr,
            "Warning: hit OUT_OF_TB_TEACHER_MAX_MOVES (%llu) with %zu/%zu decisions (saved)\n",
            static_cast<unsigned long long>(das::OUT_OF_TB_TEACHER_MAX_MOVES),
            res.dataset.decisions.size(), srcDs.decisions.size());
    return 2;
  }
  return 0;
}

// ---------------- 0-Frame NB Pure-Bellman Harvester (SRTBV003 -> SRDIGT02) ----------------

int runHarvestV3(const das::IndexedDasTablebase &tb, const das::TinyDasNet &nn,
                 const HarvestTeacherConfig &cfg,
                 const das::OutOfTbBoardKeySet *excludeKeys = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  const int level = tb.level();
  const int gravity = das::getGravity20(level);
  const das::InputSpeed inputSpeed = tb.inputSpeed();
  const das::RngMode rngMode = tb.rngMode();
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();

  int tierQuota[4] = {};
  computeTierQuotas(cfg.numDecisions, tierQuota);
  int tierGot[4] = {0, 0, 0, 0};

  das::OutOfTbTeacherDataset ds{};
  ds.decisions.reserve(static_cast<size_t>(cfg.numDecisions));
  const size_t estMovesPerDec = (inputSpeed == das::InputSpeed::Hz30) ? 44U : 32U;
  ds.moves.reserve(static_cast<size_t>(cfg.numDecisions) * estMovesPerDec);

  std::vector<std::vector<PendingCapture>> batchPending(HARVEST_BATCH_GAMES);
  std::vector<PendingCapture> acceptedBatch;
  std::vector<size_t> phaseCOrder;
  std::vector<LabeledCapture> labeledBatch;

  const int poolThreads = std::max(1, std::min(cfg.threads, cfg.maxGames));
  das::detail::PersistentWorkerPool pool(poolThreads);
  std::vector<das::V3BellmanLabelScratch> workerScratches(static_cast<size_t>(poolThreads));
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

    // Phase A: Fast parallel 0-frame game simulation emitting pending capture descriptors.
    std::atomic<int> nextBi{0};
    pool.run([&](int tid) {
      das::V3BellmanLabelScratch &sc = workerScratches[static_cast<size_t>(tid)];
      const das::NnSearchConfig20 ply2Cfg = das::NnSearchConfig20::ply2();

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
        int nextPiece = rng.sampleNextPiece(rngMode, curPiece);
        int lines = 0;
        int capturedInGame = 0;
        int lastCapStep = -cfg.minPieceSpacing;
        auto &localPending = batchPending[static_cast<size_t>(bi)];

        for (int step = 0; step < 2000 && (cfg.maxLines <= 0 || lines < cfg.maxLines); ++step) {
          const auto ch =
              das::chooseHybridMove20(board, curPiece, nextPiece, gravity, gamma, &tb, &nn,
                                      cfg.outMargin, rngMode, ply2Cfg, discMode, inputSpeed);
          if (!ch.found) {
            break;
          }
          // Capture mid-game (step >= 1) allOut crisis decisions with >= 2 legal moves.
          // Because ply2Cfg.ply == 2, !ch.anyPly1InTb && !ch.usedAllOutFallback is exact Tier 1.
          if (step >= 1
              && !ch.anyPly1InTb
              && ch.numLegalMoves >= 2U
              && capturedInGame < cfg.maxPerGame
              && (step - lastCapStep) >= cfg.minPieceSpacing
              && (excludeKeys == nullptr || !excludeKeys->containsRows(board.rows()))) {
            uint8_t tier = 0U;
            if (!ch.usedAllOutFallback) {
              if (needTier[1]) {
                tier = 1U;
              }
            } else if (needTier[2] || needTier[3]) {
              const bool ply3Tb = das::hasPly3TbReentryV3_20(
                  board, curPiece, nextPiece, tb, &nn, gravity, inputSpeed, gamma, discMode,
                  rngMode, cfg.ply3BeamK1, cfg.ply3BeamK2, sc.ply3Scratch);
              tier = ply3Tb ? 2U : 3U;
            }
            if (tier != 0U && needTier[tier]) {
              PendingCapture pc{};
              pc.board = board;
              pc.curPiece = static_cast<int8_t>(curPiece);
              pc.nextPiece = static_cast<int8_t>(nextPiece);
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
            das::findPlacements(board, curPiece, gravity, sc.pl1, inputSpeed);
            if (sc.pl1.count > 0) {
              const int ridx =
                  static_cast<int>(rng.nextU64() % static_cast<uint64_t>(sc.pl1.count));
              const auto &rp = sc.pl1.data[ridx];
              uint16_t afterExp[das::BOARD_ROWS];
              const uint8_t lcExp =
                  das::applyPlacement20(board, curPiece, rp.rot, rp.x, rp.y, afterExp);
              lines += static_cast<int>(lcExp);
              board = das::Board20::fromRows(afterExp);
            } else {
              break;
            }
          } else {
            lines += static_cast<int>(ch.linesCleared);
            board = das::Board20::fromRows(ch.afterRows);
          }
          curPiece = nextPiece;
          nextPiece = rng.sampleNextPiece(rngMode, curPiece);
        }
      }
    });

    // Phase B: Single-threaded exact game-order quota acceptance.
    acceptBatchQuota(batchPending, batchCount, static_cast<int>(ds.decisions.size()),
                     cfg.numDecisions, tierQuota, tierGot, gamesRun, acceptedBatch);

    // Phase C: Per-decision dynamic work-stealing exact 0-frame Bellman labeling on accepted
    // captures, dispatched in descending crisisTier order (3 -> 2 -> 1) to avoid tail stragglers
    // while writing into exact game-order slots (`1T == MT` bit-identical).
    if (!acceptedBatch.empty()) {
      const size_t nAccepted = acceptedBatch.size();
      if (labeledBatch.size() < nAccepted) {
        labeledBatch.resize(nAccepted);
      }
      phaseCOrder.clear();
      phaseCOrder.reserve(nAccepted);
      for (uint8_t tier = 3U; tier >= 1U; --tier) {
        for (size_t ci = 0; ci < nAccepted; ++ci) {
          if (acceptedBatch[ci].crisisTier == tier) {
            phaseCOrder.push_back(ci);
          }
        }
      }
      const int activeThreads = std::min(poolThreads, static_cast<int>(nAccepted));
      std::atomic<size_t> nextPos{0};
      pool.run([&](int tid) {
        if (tid >= activeThreads) {
          return;
        }
        das::V3BellmanLabelScratch &sc = workerScratches[static_cast<size_t>(tid)];
        for (;;) {
          const size_t pos = nextPos.fetch_add(1, std::memory_order_relaxed);
          if (pos >= phaseCOrder.size()) {
            break;
          }
          const size_t ci = phaseCOrder[pos];
          const auto &pc = acceptedBatch[ci];
          auto &lc = labeledBatch[ci];
          das::labelDecisionV3Bellman20(pc.board, static_cast<int>(pc.curPiece),
                                        static_cast<int>(pc.nextPiece), pc.crisisTier,
                                        pc.sourceGame, tb, nn, cfg.outMargin, cfg.tier2Ply3K2, sc,
                                        lc.rec, lc.moves, cfg.allOutMargin);
        }
      });

      appendLabeledBatch(labeledBatch, nAccepted, ds, tierGot, hitMoveCap);
    }

    batchStart += static_cast<int64_t>(batchCount);

    if (gamesRun % 1024 == 0
        || static_cast<int>(ds.decisions.size()) >= cfg.numDecisions
        || hitMoveCap) {
      const double el =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      fprintf(stderr,
              "[out-of-tb-teacher-v3] games=%lld dec=%zu/%d (T1=%d/%d T2=%d/%d T3=%d/%d) moves=%zu "
              "(%.1fs)\n",
              static_cast<long long>(gamesRun), ds.decisions.size(), cfg.numDecisions, tierGot[1],
              tierQuota[1], tierGot[2], tierQuota[2], tierGot[3], tierQuota[3], ds.moves.size(),
              el);
      fflush(stderr);
    }
  }

  if (ds.decisions.empty()) {
    fprintf(stderr, "Error: harvested 0 NB 0f out-of-TB teacher decisions across %lld games\n",
            static_cast<long long>(gamesRun));
    return 1;
  }

  ds.header = das::makeOutOfTbTeacherHeaderV3(static_cast<uint32_t>(ds.decisions.size()),
                                              static_cast<uint32_t>(ds.moves.size()), tb.header(),
                                              cfg.seed);

  std::string err;
  if (!das::writeOutOfTbTeacherDataset(cfg.outPath, ds, &err)) {
    fprintf(stderr, "Error saving SRDIGT02: %s\n", err.c_str());
    return 1;
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Harvested %zu NB 0f out-of-TB teacher decisions (%zu moves) -> %s in %.2fs (%lld games, "
         "seed=%llu, %s, gamma=%.5f [%s]):\n",
         ds.decisions.size(), ds.moves.size(), cfg.outPath.c_str(), sec,
         static_cast<long long>(gamesRun), static_cast<unsigned long long>(cfg.seed),
         das::inputSpeedName(inputSpeed), gamma, das::discountModeName(discMode));
  printf(
      "  tiers: T1(allOut/TB2)=%d | T2(DM/TB3)=%d | T3(TripleMiss)=%d (2stepK2=%d, allOutM=%.3f)\n",
      tierGot[1], tierGot[2], tierGot[3], cfg.tier2Ply3K2, cfg.allOutMargin);
  printStationaryNbLabelSummary(ds);
  return finalizeHarvestExitCode(ds, cfg, hitMoveCap);
}

int runRelabelV3(const std::string &relabelFromPath, const das::IndexedDasTablebase &tb,
                 const das::TinyDasNet &nn, const HarvestTeacherConfig &cfg,
                 const das::OutOfTbBoardKeySet *excludeKeys = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  std::string err;
  das::OutOfTbTeacherDataset srcDs;
  if (!das::loadOutOfTbTeacherDataset(relabelFromPath, srcDs, &err)) {
    fprintf(stderr, "Error loading --relabel-from '%s': %s\n", relabelFromPath.c_str(),
            err.c_str());
    return 1;
  }
  std::vector<das::OutOfTbTeacherMoveRec>().swap(srcDs.moves);

  das::RelabelOutOfTbTeacherV3Config relCfg{};
  relCfg.outMargin = cfg.outMargin;
  relCfg.allOutMargin = cfg.allOutMargin;
  relCfg.tier2Ply3K2 = cfg.tier2Ply3K2;
  relCfg.ply3BeamK1 = cfg.ply3BeamK1;
  relCfg.ply3BeamK2 = cfg.ply3BeamK2;
  relCfg.threads = cfg.threads;

  const das::RelabelOutOfTbTeacherResult res =
      das::relabelOutOfTbTeacherV3_20(srcDs, tb, nn, relCfg, excludeKeys);
  if (!res.ok) {
    fprintf(stderr, "Error: %s\n", res.error.c_str());
    return 1;
  }
  if (!das::writeOutOfTbTeacherDataset(cfg.outPath, res.dataset, &err)) {
    fprintf(stderr, "Error saving SRDIGT02: %s\n", err.c_str());
    return 1;
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Relabeled %zu/%zu NB 0f out-of-TB teacher decisions (%zu moves, skippedInTb=%zu, "
         "skippedExcluded=%zu, skippedUnplayable=%zu) -> %s in %.2fs (%s, gamma=%.5f [%s]):\n",
         res.dataset.decisions.size(), srcDs.decisions.size(), res.dataset.moves.size(),
         res.skippedInTb, res.skippedExcluded, res.skippedUnplayable, cfg.outPath.c_str(), sec,
         das::inputSpeedName(tb.inputSpeed()), tb.gamma(),
         das::discountModeName(tb.discountMode()));
  printf(
      "  tiers: T1(allOut/TB2)=%d | T2(DM/TB3)=%d | T3(TripleMiss)=%d (2stepK2=%d, allOutM=%.3f)\n",
      res.tierGot[1], res.tierGot[2], res.tierGot[3], cfg.tier2Ply3K2, cfg.allOutMargin);
  printStationaryNbLabelSummary(res.dataset);
  if (res.hitMoveCap) {
    fprintf(stderr,
            "Warning: hit OUT_OF_TB_TEACHER_MAX_MOVES (%llu) with %zu/%zu decisions (saved)\n",
            static_cast<unsigned long long>(das::OUT_OF_TB_TEACHER_MAX_MOVES),
            res.dataset.decisions.size(), srcDs.decisions.size());
    return 2;
  }
  return 0;
}

// ---------------- Finite-Horizon NB RT Pure-Bellman Harvester (SRTBS001 -> SRDIGT03) ------------

int runHarvestFhRt(const das::IndexedFhDasTablebase &fhTb, const das::FhBoundaryEnsemble &ensemble,
                   const HarvestTeacherConfig &cfg,
                   const das::IndexedDasRtTablebase *prefixTb = nullptr,
                   const das::TinyDasNet *prefixNn = nullptr,
                   const das::OutOfTbBoardKeySet *excludeKeys = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  das::FhHarvestRunConfig runCfg{};
  runCfg.outMargin = cfg.outMargin;
  runCfg.allOutMargin = cfg.allOutMargin;
  runCfg.numDecisions = cfg.numDecisions;
  runCfg.maxGames = cfg.maxGames;
  runCfg.maxPerBand = cfg.maxPerBand;
  runCfg.maxPerGame = cfg.maxPerGame;
  runCfg.hasExplicitMaxPerGame = cfg.hasExplicitMaxPerGame;
  runCfg.minPieceSpacing = cfg.minPieceSpacing;
  runCfg.exploreFrac = cfg.exploreFrac;
  runCfg.exploreEps = cfg.exploreEps;
  runCfg.offPolicyFrac = cfg.offPolicyFrac;
  runCfg.tier2Ply3K2 = cfg.tier2Ply3K2;
  runCfg.ply3BeamK1 = cfg.ply3BeamK1;
  runCfg.ply3BeamK2 = cfg.ply3BeamK2;
  runCfg.tier4Ply3 = cfg.tier4Ply3;
  runCfg.rootsOnly = cfg.rootsOnly;
  runCfg.seed = cfg.seed;
  runCfg.threads = cfg.threads;
  runCfg.verbose = true;
  runCfg.prefix = cfg.prefix;

  const das::FhHarvestRunResult res =
      das::runHarvestFhRt20(fhTb, ensemble, runCfg, prefixTb, prefixNn, excludeKeys);
  if (!res.ok) {
    fprintf(stderr, "Error: %s\n", res.error.c_str());
    return 1;
  }

  std::string err;
  if (!das::writeOutOfTbTeacherDataset(cfg.outPath, res.dataset, &err)) {
    fprintf(stderr, "Error saving SRDIGT03: %s\n", err.c_str());
    return 1;
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Harvested %zu FH NB RT out-of-TB teacher decisions (%zu moves) -> %s in %.2fs (%lld "
         "games, %lld offPolicyTrials, seed=%llu, L%d [%d..%d, term=%d], rt=%u, K=%d, M=%d):\n",
         res.dataset.decisions.size(), res.dataset.moves.size(), cfg.outPath.c_str(), sec,
         static_cast<long long>(res.gamesRun), static_cast<long long>(res.offPolicyTrials),
         static_cast<unsigned long long>(cfg.seed), fhTb.levelBand(), fhTb.minLines(),
         fhTb.maxLines(), fhTb.terminalLines(), fhTb.header().reactionTimeFrames,
         fhTb.numDasBuckets(), ensemble.count);
  printf("  tiers: T1(allOut/TB2)=%d | T2(DM/TB3)=%d | T3(TripleMiss)=%d | T4(Frontier)=%d "
         "[offPolicy=%zu] (2stepK2=%d, t4Ply3=%d, outMargin=%.4f, allOutMargin=%.4f)\n",
         res.tierGot[1], res.tierGot[2], res.tierGot[3], res.tierGot[4], res.offPolicyCaptured,
         cfg.tier2Ply3K2, cfg.tier4Ply3 ? 1 : 0, cfg.outMargin, cfg.allOutMargin);
  for (size_t b = 0; b < res.quotaPlan.bands.size(); ++b) {
    const auto &bs = res.quotaPlan.bands[b];
    const auto &bg = res.bandTierGot[b];
    printf("  band[%zu] L=%d..%d: total=%d/%d (T1=%d T2=%d T3=%d T4=%d [off=%d])\n", b, bs.loLine,
           bs.hiLine, bg[1] + bg[2] + bg[3] + bg[4], bs.totalQuota, bg[1], bg[2], bg[3], bg[4],
           res.bandOffPolicyGot[b]);
  }
  return finalizeHarvestExitCode(res.dataset, cfg, res.hitMoveCap);
}
} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;

  std::string tbPath;
  std::vector<std::string> nnPaths;
  std::vector<std::string> excludePaths;
  std::string relabelFromPath;
  std::string prefixTbPath;
  std::string prefixNnPath;
  HarvestTeacherConfig cfg{};
  bool hasNumDecisions = false;
  bool hasMaxGames = false;
  bool hasMaxLines = false;
  bool hasMinSpacing = false;
  bool hasExploreFrac = false;
  bool hasExploreEps = false;
  bool hasMaxPerBand = false;
  bool hasOffPolicyFrac = false;
  bool hasTier4Ply3 = false;
  bool hasAllOutMargin = false;
  bool hasRolloutN = false;
  bool hasRolloutLen = false;
  bool hasPrefixOptFlag = false;
  bool hasPrefixMargin = false;
  bool hasSeed = false;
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
      if (!markUniqueFlag(seenFlags, "--nn")
          || !parseCommaPathList(val, "--nn", static_cast<size_t>(das::FH_MAX_BOUNDARY_ENSEMBLE),
                                 nnPaths)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--relabel-from=", val)) {
      if (!markUniqueFlag(seenFlags, "--relabel-from")
          || !parseNonEmptyPath(val, "--relabel-from", relabelFromPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--exclude-keys-from=", val)) {
      if (!markUniqueFlag(seenFlags, "--exclude-keys-from")
          || !parseCommaPathList(val, "--exclude-keys-from", 4U, excludePaths)) {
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
      hasNumDecisions = true;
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
      hasMaxGames = true;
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
      cfg.hasExplicitMaxPerGame = true;
      continue;
    }
    if (tryPrefix(arg, "--max-per-band=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-per-band")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.maxPerBand) || cfg.maxPerBand <= 0 || cfg.maxPerBand > 64) {
        fprintf(stderr, "Error: invalid --max-per-band (expected 1..64)\n");
        return 1;
      }
      hasMaxPerBand = true;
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
      hasMinSpacing = true;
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
      hasExploreFrac = true;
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
      hasExploreEps = true;
      continue;
    }
    if (tryPrefix(arg, "--off-policy-frac=", val)) {
      if (!markUniqueFlag(seenFlags, "--off-policy-frac")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.offPolicyFrac)
          || cfg.offPolicyFrac < 0.0
          || cfg.offPolicyFrac > 1.0) {
        fprintf(stderr, "Error: invalid --off-policy-frac (expected in [0, 1])\n");
        return 1;
      }
      hasOffPolicyFrac = true;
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
    if (tryPrefix(arg, "--allout-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--allout-margin")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.allOutMargin) || cfg.allOutMargin < 0.0) {
        fprintf(stderr, "Error: invalid --allout-margin (expected finite number >= 0.0)\n");
        return 1;
      }
      hasAllOutMargin = true;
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
    if (arg == "--roots-only") {
      if (!markUniqueFlag(seenFlags, "--roots-only")) {
        return 1;
      }
      cfg.rootsOnly = true;
      continue;
    }
    if (tryPrefix(arg, "--tier4-ply3=", val)) {
      if (!markUniqueFlag(seenFlags, "--tier4-ply3")) {
        return 1;
      }
      if (!parseStrictBool01(val, cfg.tier4Ply3)) {
        fprintf(stderr, "Error: invalid --tier4-ply3 (expected 0 or 1)\n");
        return 1;
      }
      hasTier4Ply3 = true;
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
    if (tryPrefix(arg, "--prefix-tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-tb")
          || !parseNonEmptyPath(val, "--prefix-tb", prefixTbPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--prefix-nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-nn")
          || !parseNonEmptyPath(val, "--prefix-nn", prefixNnPath)) {
        return 1;
      }
      hasPrefixOptFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--prefix-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-lines")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.prefix.prefixLines) || cfg.prefix.prefixLines < 1) {
        fprintf(stderr, "Error: invalid --prefix-lines (expected integer >= 1)\n");
        return 1;
      }
      hasPrefixOptFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--prefix-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-margin")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.prefix.outMargin) || cfg.prefix.outMargin < 0.0) {
        fprintf(stderr, "Error: invalid --prefix-margin (expected finite value >= 0.0)\n");
        return 1;
      }
      hasPrefixOptFlag = true;
      hasPrefixMargin = true;
      continue;
    }
    if (tryPrefix(arg, "--prefix-empty-frac=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-empty-frac")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.prefix.emptyStartFrac)
          || cfg.prefix.emptyStartFrac < 0.0
          || cfg.prefix.emptyStartFrac >= 1.0) {
        fprintf(stderr, "Error: invalid --prefix-empty-frac (expected finite value in [0, 1))\n");
        return 1;
      }
      hasPrefixOptFlag = true;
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
      hasSeed = true;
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

  if (tbPath.empty() || nnPaths.empty() || cfg.outPath.empty()) {
    fprintf(stderr, "Error: --tb, --nn, and --out are required\n");
    return 1;
  }
  if (hasPrefixOptFlag && prefixTbPath.empty()) {
    fprintf(stderr, "Error: --prefix-nn/--prefix-lines/--prefix-margin/--prefix-empty-frac "
                    "require --prefix-tb\n");
    return 1;
  }
  if (hasPrefixMargin && prefixNnPath.empty()) {
    fprintf(stderr, "Error: --prefix-margin requires --prefix-nn\n");
    return 1;
  }
  if (!relabelFromPath.empty()
      && (hasNumDecisions
          || hasMaxGames
          || hasMaxLines
          || cfg.hasExplicitMaxPerGame
          || hasMaxPerBand
          || hasMinSpacing
          || hasExploreFrac
          || hasExploreEps
          || hasOffPolicyFrac
          || hasTier4Ply3
          || !prefixTbPath.empty()
          || hasPrefixOptFlag
          || hasSeed)) {
    fprintf(stderr,
            "Error: --relabel-from is mutually exclusive with harvest simulation/quota and FH-only "
            "flags (--num-decisions, --max-games, --max-lines, --max-per-game, --max-per-band, "
            "--min-spacing, --explore-frac, --explore-eps, --off-policy-frac, --tier4-ply3, "
            "--prefix-*, --seed)\n");
    return 1;
  }
  bool outAlias = das::detail::isSameFilePath(cfg.outPath, tbPath)
                  || das::detail::isSameFilePath(cfg.outPath, relabelFromPath)
                  || das::detail::isSameFilePath(cfg.outPath, prefixTbPath)
                  || das::detail::isSameFilePath(cfg.outPath, prefixNnPath);
  for (const auto &p : nnPaths) {
    outAlias = outAlias || das::detail::isSameFilePath(cfg.outPath, p);
  }
  for (const auto &p : excludePaths) {
    outAlias = outAlias || das::detail::isSameFilePath(cfg.outPath, p);
    if (!relabelFromPath.empty() && das::detail::isSameFilePath(relabelFromPath, p)) {
      fprintf(stderr, "Error: --relabel-from must not alias --exclude-keys-from\n");
      return 1;
    }
  }
  if (outAlias) {
    fprintf(stderr, "Error: --out must not alias --tb, --nn, --relabel-from, --exclude-keys-from, "
                    "--prefix-tb, or --prefix-nn\n");
    return 1;
  }
  if (threads == 0) {
    threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }
  cfg.threads = threads;

  // Auto-detect regime from --tb magic (SRTBS001, SRTBV004, SRTBV003, or SRTBN002).
  const std::string tbMagic = das::peekFileMagic(tbPath);
  if (tbMagic.size() != 8U) {
    fprintf(stderr, "Error: cannot read 8-byte magic from --tb '%s'\n", tbPath.c_str());
    return 1;
  }

  const bool isFhTb = (std::memcmp(tbMagic.data(), das::TABLEBASE_FH_MAGIC, 8) == 0);
  const bool isNnbTb = (std::memcmp(tbMagic.data(), das::NNB_TB_MAGIC, 8) == 0);
  const bool isRtTb = (std::memcmp(tbMagic.data(), das::TABLEBASE_V4_MAGIC, 8) == 0);
  const bool isV3Tb = (std::memcmp(tbMagic.data(), das::TABLEBASE_V3_MAGIC, 8) == 0);
  if (!isFhTb && !isNnbTb && !isRtTb && !isV3Tb) {
    fprintf(stderr,
            "Error: unsupported --tb magic in '%s' (expected SRTBS001, SRTBV004, SRTBV003, or "
            "SRTBN002)\n",
            tbPath.c_str());
    return 1;
  }
  if (isFhTb && !relabelFromPath.empty()) {
    fprintf(stderr, "Error: --relabel-from supports stationary SRTBV004, SRTBV003, and SRTBN002 "
                    "tablebases only\n");
    return 1;
  }
  if (!isFhTb && (!prefixTbPath.empty() || hasPrefixOptFlag)) {
    fprintf(stderr, "Error: --prefix-* flags require a finite-horizon SRTBS001 --tb\n");
    return 1;
  }
  if (!isFhTb && (hasMaxPerBand || hasOffPolicyFrac || hasTier4Ply3)) {
    fprintf(stderr, "Error: --max-per-band/--off-policy-frac/--tier4-ply3 require a "
                    "finite-horizon SRTBS001 --tb\n");
    return 1;
  }
  if (cfg.rootsOnly && !isFhTb && !isRtTb) {
    fprintf(stderr, "Error: --roots-only requires an SRTBS001 or SRTBV004 --tb\n");
    return 1;
  }
  if (cfg.rootsOnly && !relabelFromPath.empty()) {
    fprintf(stderr, "Error: --roots-only is incompatible with --relabel-from\n");
    return 1;
  }
  if (cfg.rootsOnly && hasTier4Ply3) {
    fprintf(stderr, "Error: --roots-only skips Phase C Bellman labeling and is incompatible with "
                    "--tier4-ply3\n");
    return 1;
  }
  if (isFhTb && hasAllOutMargin && cfg.allOutMargin >= 1.0) {
    fprintf(stderr,
            "Error: invalid --allout-margin for SRTBS001 (expected finite in [0.0, 1.0))\n");
    return 1;
  }
  if (isNnbTb && hasAllOutMargin) {
    fprintf(stderr,
            "Error: --allout-margin is supported for SRTBS001, SRTBV004, and SRTBV003 only\n");
    return 1;
  }
  if (!isFhTb && nnPaths.size() > 1U) {
    fprintf(stderr,
            "Error: multi-model comma-separated --nn ensemble requires a finite-horizon SRTBS001 "
            "--tb\n");
    return 1;
  }

  std::string err;
  das::OutOfTbBoardKeySet excludeKeys;
  for (const std::string &exPath : excludePaths) {
    const std::string exMagic = das::peekFileMagic(exPath);
    if (exMagic == std::string(das::DIG_DATASET_V2_MAGIC, 8)
        || exMagic == std::string(das::DIG_DATASET_V1_MAGIC, 8)) {
      das::DigDatasetHeaderV2 digHdr{};
      std::vector<das::DigState20> digStates;
      if (!das::loadDigDataset(exPath, digHdr, digStates, &err)) {
        fprintf(stderr, "Error loading --exclude-keys-from '%s': %s\n", exPath.c_str(),
                err.c_str());
        return 1;
      }
      for (const auto &dsRec : digStates) {
        excludeKeys.insertRows(dsRec.rows);
      }
    } else {
      das::OutOfTbTeacherDataset exDs;
      if (!das::loadOutOfTbTeacherDataset(exPath, exDs, &err)) {
        fprintf(stderr, "Error loading --exclude-keys-from '%s': %s\n", exPath.c_str(),
                err.c_str());
        return 1;
      }
      excludeKeys.insertDecisionRoots(exDs);
    }
  }
  if (!excludeKeys.empty()) {
    printf("Loaded %zu excluded root boards from %zu --exclude-keys-from dataset(s)\n",
           excludeKeys.size(), excludePaths.size());
  }
  const das::OutOfTbBoardKeySet *excludePtr = excludeKeys.empty() ? nullptr : &excludeKeys;

  if (isFhTb) {
    if (!hasExploreEps) {
      cfg.exploreEps = das::FH_DEFAULT_EXPLORE_EPS;
    }
    if (cfg.rolloutN > 0 || hasRolloutLen) {
      fprintf(stderr, "Error: --rollout-n > 0 and --rollout-len are not supported in FH RT mode "
                      "(FH RT out-of-TB teacher uses pure Bellman without eval.cpp rollouts)\n");
      return 1;
    }
    if (hasMaxLines) {
      fprintf(stderr, "Error: --max-lines is not supported for finite-horizon SRTBS001 "
                      "(horizon is fixed by --tb [minLines..terminalLines])\n");
      return 1;
    }
    if (cfg.outMargin > 1.0) {
      fprintf(stderr,
              "Error: --out-margin for SRTBS001 must be in [0.0, 1.0] (36k-pt units for SRNNF002 "
              "or fraction of E(L) for SRNNF001)\n");
      return 1;
    }
    if (cfg.tier4Ply3 && cfg.tier2Ply3K2 <= 0) {
      fprintf(stderr, "Error: --tier4-ply3=1 requires --tier2-ply3-k2 > 0\n");
      return 1;
    }

    das::MappedFhDasTablebase stagedFhTb;
    if (!stagedFhTb.open(tbPath, &err, /*verifyKeys=*/false)) {
      fprintf(stderr, "Error loading SRTBS001 --tb: %s\n", err.c_str());
      return 1;
    }
    if (stagedFhTb.levelBand() != 19) {
      fprintf(stderr,
              "Error: SRTBS001 out-of-TB teacher currently supports zero-continuation L19 "
              "killscreen tablebases only (got levelBand=%d)\n",
              stagedFhTb.levelBand());
      return 1;
    }
    if (stagedFhTb.maxLines() != stagedFhTb.terminalLines() - 1) {
      fprintf(stderr,
              "Error: SRTBS001 --tb must cover up to terminalLines - 1 (got maxLines=%d, "
              "terminalLines=%d)\n",
              stagedFhTb.maxLines(), stagedFhTb.terminalLines());
      return 1;
    }
    for (int l = stagedFhTb.minLines(); l <= stagedFhTb.maxLines(); ++l) {
      const double ev =
          stagedFhTb.hasLineCount(l) ? stagedFhTb.emptyBoardValueAt(l) : das::MISSING_BOARD_VALUE;
      if (!(ev > 0.0) || !std::isfinite(ev)) {
        fprintf(stderr, "Error: SRTBS001 --tb lacks positive emptyBoardValue at L=%d\n", l);
        return 1;
      }
    }
    std::vector<das::TinyDasNet> nnModels(nnPaths.size());
    std::vector<const das::TinyDasNet *> nnPtrs;
    nnPtrs.reserve(nnPaths.size());
    for (size_t ni = 0; ni < nnPaths.size(); ++ni) {
      if (!nnModels[ni].loadForMode(nnPaths[ni], das::PlayMode::NextBox, &err)) {
        fprintf(stderr, "Error loading --nn '%s': %s\n", nnPaths[ni].c_str(), err.c_str());
        return 1;
      }
      if (!nnModels[ni].isFiniteHorizon()) {
        fprintf(stderr,
                "Error: --nn '%s' must be a finite-horizon net (SRNNF002 or SRNNF001) for "
                "SRTBS001 --tb (got %s)\n",
                nnPaths[ni].c_str(), nnModels[ni].formatMagicTag());
        return 1;
      }
      nnPtrs.push_back(&nnModels[ni]);
    }
    das::FhBoundaryEnsemble ensemble{};
    if (!das::validateFhBoundaryEnsemble(nnPtrs.data(), static_cast<int>(nnPtrs.size()),
                                         stagedFhTb.levelBand(), stagedFhTb.numDasBuckets(),
                                         stagedFhTb.rngMode(), ensemble, &err)) {
      fprintf(stderr, "Error validating --nn ensemble: %s\n", err.c_str());
      return 1;
    }

    das::MappedDasRtTablebase stagedPrefixTb;
    das::IndexedDasRtTablebase prefixTb;
    das::TinyDasNet prefixNn;
    if (!prefixTbPath.empty()) {
      if (!stagedPrefixTb.open(prefixTbPath, &err, /*verifyRecords=*/false)) {
        fprintf(stderr, "Error loading --prefix-tb: %s\n", err.c_str());
        return 1;
      }
      if (!prefixNnPath.empty()) {
        if (!prefixNn.loadForMode(prefixNnPath, das::PlayMode::NextBox, &err)) {
          fprintf(stderr, "Error loading --prefix-nn: %s\n", err.c_str());
          return 1;
        }
        if (!das::nnLevelMatches(prefixNn, stagedPrefixTb.level())) {
          fprintf(stderr,
                  "Error: --prefix-nn (fv=%u, trainedLevel=%u) does not match --prefix-tb L%d\n",
                  prefixNn.featureVersion, static_cast<unsigned>(prefixNn.trainedLevel),
                  stagedPrefixTb.level());
          return 1;
        }
        if (prefixNn.inputSpeed != das::InputSpeed::Hz10) {
          fprintf(stderr, "Error: --prefix-nn inputSpeed (%s) must be 10hz for SRTBS001\n",
                  das::inputSpeedName(prefixNn.inputSpeed));
          return 1;
        }
      }
      if (!das::detail::validateFhPrefixInputs(stagedFhTb, &stagedPrefixTb,
                                               prefixNn.isLoaded() ? &prefixNn : nullptr,
                                               cfg.prefix, &err)) {
        fprintf(stderr, "Error validating --prefix-tb/--prefix-nn: %s\n", err.c_str());
        return 1;
      }
      if (!das::detail::indexAndReleaseMappedPrefixTb(stagedPrefixTb, prefixTb, &err)) {
        fprintf(stderr, "Error indexing --prefix-tb: %s\n", err.c_str());
        return 1;
      }
      printf("Indexed prefix V_RT TB %s (%llu boards, L%d, K=%d, prefixLines=%d, emptyFrac=%.2f)\n",
             prefixTbPath.c_str(), static_cast<unsigned long long>(prefixTb.size()),
             prefixTb.level(), prefixTb.numDasBuckets(), cfg.prefix.prefixLines,
             cfg.prefix.emptyStartFrac);
    }

    das::IndexedFhDasTablebase fhTb;
    if (!fhTb.buildFromMapped(std::move(stagedFhTb), &err)) {
      fprintf(stderr, "Error indexing SRTBS001 --tb: %s\n", err.c_str());
      return 1;
    }
    printf("Indexed FH V_RT TB %s (%llu boards, L%d [%d..%d/%d slices, term=%d], K=%d, rt=%uf, "
           "rng=%s, nn=%s M=%d)\n",
           tbPath.c_str(), static_cast<unsigned long long>(fhTb.size()), fhTb.levelBand(),
           fhTb.minLines(), fhTb.maxLines(), fhTb.numSlices(), fhTb.terminalLines(),
           fhTb.numDasBuckets(), fhTb.header().reactionTimeFrames, das::rngModeName(fhTb.rngMode()),
           ensemble.primary()->formatMagicTag(), ensemble.count);
    fflush(stdout);
    return runHarvestFhRt(fhTb, ensemble, cfg, prefixTb.isLoaded() ? &prefixTb : nullptr,
                          prefixNn.isLoaded() ? &prefixNn : nullptr, excludePtr);
  }
  const std::string &nnPath = nnPaths[0];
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
    if (nn.isFiniteHorizon()) {
      fprintf(stderr, "Error: --nn must be a stationary SRNNN002 net (got %s)\n",
              nn.formatMagicTag());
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
    if (!relabelFromPath.empty()) {
      return runRelabelNnb(relabelFromPath, tb, nn, cfg, excludePtr);
    }
    return runHarvestNnb(tb, nn, cfg, excludePtr);
  }

  if (isV3Tb) {
    // Next-Box stationary 0-frame mode (SRTBV003, 10 Hz or 30 Hz): pure Bellman only.
    if (cfg.rolloutN > 0 || hasRolloutLen) {
      fprintf(stderr, "Error: --rollout-n > 0 and --rollout-len are not supported in NB 0f mode "
                      "(NB 0f out-of-TB teacher uses pure Bellman without eval.cpp rollouts)\n");
      return 1;
    }

    das::IndexedDasTablebase tb;
    if (!tb.open(tbPath, &err)) {
      fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
      return 1;
    }
    das::TinyDasNet nn;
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
      fprintf(stderr, "Error: --nn rng (%s) does not match --tb rng (%s)\n",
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
    if (!hasMaxLines) {
      cfg.maxLines = (tb.level() == 18) ? 130 : 100;
    }
    if (!relabelFromPath.empty()) {
      return runRelabelV3(relabelFromPath, tb, nn, cfg, excludePtr);
    }
    return runHarvestV3(tb, nn, cfg, excludePtr);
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
  if (!relabelFromPath.empty()) {
    return runRelabelRt(relabelFromPath, tb, nn, cfg, excludePtr);
  }
  return runHarvestRt(tb, nn, cfg, excludePtr);
}
