#ifndef DAS_TABLEBASE_TBNN_PRECOMPUTE_ADAPTER_HPP
#define DAS_TABLEBASE_TBNN_PRECOMPUTE_ADAPTER_HPP

// Configurable reaction-time + fullMoveSearch + DAS-penalty precompute harness powered by
// Hybrid TB + NNUE (read-only wrapper over src/backend/full_move_search.cpp and
// src/backend/precompute.cpp's analyzePrecomputeCollapse).

#include "eval_adapter.hpp"
#include "nnue_20row.hpp"
#include "rt_nn_boundary_20row.hpp"
#include "spatial_net_20row.hpp"
#include "tablebase_fh_20row.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace das {

// Scales normalized Tetris-equivalent values into PrecomputeState so precompute.cpp's
// -0.1 / -0.2 / -0.3 adjustment input costs act strictly as tiny human-friendly tie-breakers
// (0.0001 Tetris per extra input) rather than distorting Tetris/line-clear decisions.
inline constexpr double TBNN_PRECOMPUTE_SCALE = 1000.0;

struct TbNnPrecomputeOptions {
  InputSpeed inputSpeed = InputSpeed::Hz10;
  int dasCharge = DAS_CHARGE_MAX; // -1 = tap mode, 0..16 = DAS mode (forced to -1 for Hz30)
  int reactionTime = 18;          // 0..60 frames
  double gamma = 0.995;
  DiscountMode discountMode = DiscountMode::PerPiece;
  double outMargin = 0.25;
  double spatialMarginStat = 0.0; // Separate margin (Teq) for triggered stationary spatial RT turns
  int spatialK1Stat = 0; // 0 = 1-ply stationary spatial, >0 = k1-pruned 2-ply, -1 = unpruned 2-ply
  double spatialMarginFh =
      0.0; // Separate margin (in FH_POINT_UNIT = 36k units) for triggered spatial FH turns
  int spatialK1 =
      0; // 0 = 1-ply spatial FH, >0 = k1-pruned 2-ply spatial FH, -1 = unpruned 2-ply spatial FH
  NnSearchConfig20 outCfg = NnSearchConfig20::ply2();
  RngMode rngMode = RngMode::Nes;
  AggressionLevel aggro = AGGRO;
  bool stationaryLevel = true;
  bool applyDasPenalties = true;
};

struct TbNnPrecomputeResult {
  bool hasMove = false;
  int rot = 0;
  int x = 0;
  int y = 0;
  char tuckInput = '.';
  int dasChargeAfter = DAS_CHARGE_MAX;
  int linesCleared = 0;
  bool anyPly1InTb = false;
  bool anyPly1Out = false;
  bool chosenInTb = false;
  bool usedAllOutFallback = false;
  bool usedPly2 = false;
  bool ply2HasTbBranch = false;
  // True if 3-ply NN search ran for any evaluated next-piece branch (all 7 when rt > 0, or
  // nextPieceIdx alone when rt == 0); usedAllOutFallback is scoped strictly to nextPieceIdx.
  bool usedPly3 = false;
  bool ply3HasTbBranch = false;
  double chosenScore = 0.0;
  Board20 afterBoard = Board20::empty();
  GameState afterState = {};
};

namespace detail {

inline uint32_t packLockCellKey(int rot, int x, int y) noexcept {
  return (static_cast<uint32_t>(rot & 3) << 16)
         | (static_cast<uint32_t>((x + 16) & 0xFF) << 8)
         | static_cast<uint32_t>((y + 16) & 0xFF);
}

inline int numOrientations20(const Piece *piece) noexcept {
  for (int r = 0; r < 4; ++r) {
    if (piece->rowsByRotation[r][0] == NONE) {
      return r;
    }
  }
  return 4;
}

inline int countInputsRel(int relRot, int relX) noexcept {
  return (relRot == 3) ? (1 + std::abs(relX)) : (relRot + std::abs(relX));
}

inline std::string encodeLockCellStr(int rot, int x, int y) {
  char buf[24];
  std::snprintf(buf, sizeof(buf), "%d|%d|%d", rot, x, y);
  return std::string(buf);
}

inline PrecomputePossibility makePrecomputePossibility(const FullMovePossibility &poss,
                                                       int existingRot, int initialX, int initialY,
                                                       int numOrientations) {
  PrecomputePossibility out;
  out.rot = poss.rotationIndex;
  out.x = poss.x;
  out.y = poss.y;
  out.relRot = (poss.rotationIndex - existingRot + numOrientations) % numOrientations;
  out.relX = poss.x - initialX;
  out.relY = poss.y - initialY;
  out.inputSequence = poss.inputSequence;
  out.tuckInput = poss.tuckInput;
  out.dasChargeAfter = poss.dasChargeAfter;
  out.numLinesCleared = poss.numLinesCleared;
  return out;
}

inline int reactionSliceIdxLocal(const std::string &inputSeq, int reactionTime) {
  const bool holdsThroughAre = inputSeq.find('_') != std::string::npos;
  return holdsThroughAre ? reactionTime + 1 : reactionTime;
}

struct CachedSecondMoveScore {
  uint8_t inTb = 0;
  double inScore = 0.0;
  double rawScore = 0.0;
};

// Generation-stamped flat lookup table indexed by (rot, x, y) for O(1) zero-allocation
// per-(afterBoard, nextPiece) caching across DAS buckets (15, 10, 5).
struct FlatSecondMoveCache {
  static constexpr int ROT_COUNT = 4;
  static constexpr int X_OFFSET = 4;
  static constexpr int X_COUNT = 18; // covers x in [-4 .. 13]
  static constexpr int Y_OFFSET = 4;
  static constexpr int Y_COUNT = 26; // covers y in [-4 .. 21]
  static constexpr int SIZE = ROT_COUNT * X_COUNT * Y_COUNT;

  struct Entry {
    uint32_t gen = 0;
    CachedSecondMoveScore score{};
  };
  Entry entries[SIZE] = {};
  uint32_t curGen = 1;

  void clear() noexcept {
    if (++curGen == 0) {
      for (int i = 0; i < SIZE; ++i)
        entries[i].gen = 0;
      curGen = 1;
    }
  }

  static int index(int rot, int x, int y) noexcept {
    const int xi = x + X_OFFSET;
    const int yi = y + Y_OFFSET;
    if (xi < 0 || xi >= X_COUNT || yi < 0 || yi >= Y_COUNT)
      return -1;
    return ((rot & 3) * X_COUNT + xi) * Y_COUNT + yi;
  }
};

// Evaluates best 2nd-piece continuation under a prescribed starting DAS charge (15, 10, or 5)
// using fast 1-ply TB + NNUE expectation over the 3rd piece, with zero-allocation flat caching
// across DAS buckets. When `forceGrounded` is true (because full DAS had an in-TB move), partial
// and min DAS stay in the margined regime so losing in-TB reach never underestimates DAS loss.
template <typename TbType>
inline double
bestSecondPieceScoreForDas(const GameState &after1, const Board20 &bAfter1, int nextPieceIdx,
                           int dasBucket, const StepDiscountTable20 &disc, const TbType *tb,
                           const TinyDasNet *nn, double outMargin, RngMode rngMode,
                           std::vector<FullMovePossibility> &buf, FlatSecondMoveCache &cache,
                           bool forceGrounded = false, bool *outAnyInTb = nullptr) {
  if (outAnyInTb != nullptr) {
    *outAnyInTb = false;
  }
  buf.clear();
  // DAS-only helper (dasBucket in {15, 10, 5}); hardcoded to TIMELINE_10HZ_STR ("X.....",
  // minFramesWait = 5 / 10 Hz rotation timing). Note: fullMoveSearch still reads
  // inputFrameTimeline in DAS mode for Phase A rotations and Phase B/C tuck/quicktap wait frames.
  fullMoveSearch(after1, &PIECE_LIST[nextPieceIdx], TIMELINE_10HZ_STR, dasBucket,
                 /* trackInputSequences= */ false, buf);
  if (buf.empty()) {
    return 0.0;
  }

  const bool hasTb = (tb != nullptr && tb->isLoaded());
  const bool hasNn = (nn != nullptr && nn->isLoaded());
  const bool finiteMargin = std::isfinite(outMargin);
  const double clampedMargin = finiteMargin ? std::max(0.0, outMargin) : 0.0;

  uint16_t after2Rows[BOARD_ROWS];
  float tbRow[NUM_PIECES];
  bool anyInTb = false;
  double bestIn = -std::numeric_limits<double>::infinity();
  double bestRaw = -std::numeric_limits<double>::infinity();

  for (const FullMovePossibility &m2 : buf) {
    const int slot = FlatSecondMoveCache::index(m2.rotationIndex, m2.x, m2.y);
    CachedSecondMoveScore cs{};
    if (slot >= 0 && cache.entries[slot].gen == cache.curGen) {
      cs = cache.entries[slot].score;
    } else {
      const uint8_t lc2 =
          applyPlacement20(bAfter1, nextPieceIdx, m2.rotationIndex, m2.x, m2.y, after2Rows);
      const double rew2 = REWARD_NORM_TETRIS[lc2];
      const double dFac2 = disc.f[lc2];
      const int startRow =
          (lc2 == 0) ? std::max(0, std::min(static_cast<int>(bAfter1.topNonEmptyRow), m2.y)) : 0;
      BoardKey key2;
      const bool fitsKey = encodeBoardKey(after2Rows, key2, startRow);

      if (hasTb && fitsKey && tb->lookup(key2, tbRow)) {
        double ev = 0.0;
        for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
          ev += pieceTransitionProb(rngMode, nextPieceIdx, p3) * static_cast<double>(tbRow[p3]);
        }
        cs.inTb = 1;
        cs.inScore = rew2 + dFac2 * ev;
        cs.rawScore = cs.inScore;
      } else {
        const double est =
            hasNn ? nn->evalNextPieceExpected(after2Rows, rngMode, nextPieceIdx) : 0.0;
        cs.inTb = 0;
        cs.rawScore = rew2 + dFac2 * est;
        // When margin is +inf, out-of-TB moves receive zero continuation if any in-TB move exists.
        cs.inScore =
            (hasNn && finiteMargin) ? (rew2 + dFac2 * std::max(0.0, est - clampedMargin)) : rew2;
      }
      if (slot >= 0) {
        cache.entries[slot].gen = cache.curGen;
        cache.entries[slot].score = cs;
      }
    }
    if (cs.inTb)
      anyInTb = true;
    if (cs.inScore > bestIn)
      bestIn = cs.inScore;
    if (cs.rawScore > bestRaw)
      bestRaw = cs.rawScore;
  }

  if (outAnyInTb != nullptr) {
    *outAnyInTb = anyInTb;
  }
  return (anyInTb || forceGrounded) ? bestIn : bestRaw;
}

} // namespace detail

// Runs fullMoveSearch + mid-air adjustment search (at opts.reactionTime) + exact DAS-charge
// penalty buckets + StackRabbit's analyzePrecomputeCollapse using Hybrid TB + NNUE as leaf eval.
template <typename TbType>
inline TbNnPrecomputeResult
chooseTbNnPrecomputeMove(const GameState &state, int curPieceIdx, int nextPieceIdx,
                         const TbType *tb, const TinyDasNet *nn, const TbNnPrecomputeOptions &opts,
                         const BackendContexts &bc) {
  TbNnPrecomputeResult res{};
  if (nn != nullptr && nn->isFiniteHorizon()) {
    return res;
  }
  const Piece *curPiece = &PIECE_LIST[curPieceIdx];
  const int numOrientations = detail::numOrientations20(curPiece);

  // Step 1: fullMoveSearch for current piece with real timeline, DAS charge, and reactionTime.
  // 30 Hz is tap mode (dasCharge = -1). In DAS mode (dasCharge >= 0), fullMoveSearch still reads
  // timeline for Phase A rotations and Phase B/C quicktap/tuck wait (minFramesWait = strlen - 1).
  const char *timeline = inputSpeedTimelineStr(opts.inputSpeed);
  const int effectiveDasCharge = (opts.inputSpeed == InputSpeed::Hz30) ? -1 : opts.dasCharge;
  std::vector<FullMovePossibility> initialResults;
  std::vector<AdjTimeSimStateSlot> captures;
  fullMoveSearch(state, curPiece, timeline, effectiveDasCharge,
                 /* trackInputSequences= */ true, initialResults, FullMoveSearchContext(),
                 opts.reactionTime, &captures);
  if (initialResults.empty()) {
    return res;
  }

  PrecomputeState pState;
  pState.reactionTime = opts.reactionTime;
  pState.useDAS = (effectiveDasCharge != -1);

  // Step 2: construct phantom list matching src/backend/precompute.cpp exactly.
  if (opts.reactionTime == 0) {
    PrecomputePhantom phantom;
    phantom.hasAdjustmentState = true;
    phantom.adjustmentCtx = FullMoveSearchContext();
    phantom.adjustmentDasCharge = effectiveDasCharge;
    // Reuse Step 1's fullMoveSearch results directly instead of re-running an identical search.
    phantom.possibleAdjustments.reserve(initialResults.size());
    for (const FullMovePossibility &r : initialResults) {
      phantom.possibleAdjustments.push_back(
          detail::makePrecomputePossibility(r, 0, INITIAL_X, curPiece->initialY, numOrientations));
    }
    pState.phantoms.push_back(std::move(phantom));
  } else {
    std::vector<PrecomputePossibility> initialPlacements;
    initialPlacements.reserve(initialResults.size());
    for (const FullMovePossibility &r : initialResults) {
      initialPlacements.push_back(
          detail::makePrecomputePossibility(r, 0, INITIAL_X, curPiece->initialY, numOrientations));
    }
    std::vector<size_t> order(initialPlacements.size());
    for (size_t i = 0; i < order.size(); ++i)
      order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return detail::countInputsRel(initialPlacements[a].relRot, initialPlacements[a].relX)
             < detail::countInputsRel(initialPlacements[b].relRot, initialPlacements[b].relX);
    });
    pState.phantoms.reserve(order.size());
    for (size_t idx : order) {
      const std::string &seq = initialPlacements[idx].inputSequence;
      PrecomputePhantom phantom;
      const int sliceIdx = std::min<int>(detail::reactionSliceIdxLocal(seq, opts.reactionTime),
                                         static_cast<int>(seq.size()));
      phantom.inputSequence = seq.substr(0, static_cast<size_t>(sliceIdx));
      phantom.hasInitialPlacement = true;
      phantom.initial = initialPlacements[idx];
      const AdjTimeSimStateSlot &slot = captures[idx];
      phantom.hasAdjustmentState = slot.hasCapture;
      if (slot.hasCapture) {
        const AdjTimeSimState &cap = slot.capture;
        phantom.adjustmentCtx.existingXOffset = cap.x - INITIAL_X;
        phantom.adjustmentCtx.existingYOffset = cap.y - curPiece->initialY;
        phantom.adjustmentCtx.framesAlreadyElapsed = cap.frameIndex;
        phantom.adjustmentCtx.existingRotation = cap.rotationIndex;
        phantom.adjustmentCtx.isAdjustment = true;
        phantom.adjustmentCtx.isArrContinued = cap.isArrContinued;
        phantom.adjustmentCtx.dasButtonHeld = cap.dasButtonHeld;
        phantom.adjustmentCtx.preAdjInputSequence = cap.preAdjInputSequence;
        phantom.adjustmentDasCharge = cap.dasCharge;
      }
      pState.phantoms.push_back(std::move(phantom));
    }
  }

  // Step 3: mid-air adjustment search for each phantom that captured an adjustment state.
  if (opts.reactionTime > 0) {
    std::vector<FullMovePossibility> adjResults;
    for (PrecomputePhantom &phantom : pState.phantoms) {
      if (!phantom.hasAdjustmentState)
        continue;
      adjResults.clear();
      fullMoveSearch(state, curPiece, timeline, phantom.adjustmentDasCharge,
                     /* trackInputSequences= */ true, adjResults, phantom.adjustmentCtx,
                     /* reactionTime= */ -1, /* adjTimeCaptures= */ nullptr);
      phantom.possibleAdjustments.reserve(adjResults.size());
      for (const FullMovePossibility &r : adjResults) {
        phantom.possibleAdjustments.push_back(detail::makePrecomputePossibility(
            r, phantom.adjustmentCtx.existingRotation,
            INITIAL_X + phantom.adjustmentCtx.existingXOffset,
            curPiece->initialY + phantom.adjustmentCtx.existingYOffset, numOrientations));
      }
    }
  }

  // Step 4: collect unique reachable lock cells (rot, x, y) and evaluate via Hybrid TB + NNUE.
  struct UniqueCell {
    int rot = 0;
    int x = 0;
    int y = 0;
    std::string keyStr;
    uint8_t lc = 0;
    uint16_t afterRows[BOARD_ROWS] = {};
    BoardKey afterKey = EMPTY_KEY;
    bool fitsKey = false;
    bool inTb = false;
    float tbRow[NUM_PIECES] = {};
    detail::Ply2HybridEval20 ply2[NUM_PIECES] = {};
    bool needsPartialDas = false;
    bool needsMinDas = false;
  };
  std::unordered_map<uint32_t, size_t> cellToIdx;
  std::vector<UniqueCell> cells;
  auto registerCell = [&](int rot, int x, int y, int dasAfter) {
    const uint32_t packed = detail::packLockCellKey(rot, x, y);
    auto it = cellToIdx.find(packed);
    size_t idx = 0;
    if (it == cellToIdx.end()) {
      idx = cells.size();
      cellToIdx.emplace(packed, idx);
      UniqueCell u{};
      u.rot = rot;
      u.x = x;
      u.y = y;
      u.keyStr = detail::encodeLockCellStr(rot, x, y);
      cells.push_back(std::move(u));
    } else {
      idx = it->second;
    }
    if (pState.useDAS) {
      if (dasAfter >= 10 && dasAfter < 15) {
        cells[idx].needsPartialDas = true;
      } else if (dasAfter < 10) {
        cells[idx].needsMinDas = true;
      }
    }
  };

  for (const PrecomputePhantom &ph : pState.phantoms) {
    if (ph.hasInitialPlacement) {
      registerCell(ph.initial.rot, ph.initial.x, ph.initial.y, ph.initial.dasChargeAfter);
    }
    for (const PrecomputePossibility &adj : ph.possibleAdjustments) {
      registerCell(adj.rot, adj.x, adj.y, adj.dasChargeAfter);
    }
  }

  const Board20 board20 = gameStateToBoard20(state);
  const int gravity = getGravity20(state.level);
  const bool hasTb = (tb != nullptr && tb->isLoaded());
  const bool hasNn = (nn != nullptr && nn->isLoaded());
  const bool finiteMargin = std::isfinite(opts.outMargin);
  const double clampedMargin = finiteMargin ? std::max(0.0, opts.outMargin) : 0.0;

  bool anyInTbOverall = false;
  for (UniqueCell &u : cells) {
    u.lc = applyPlacement20(board20, curPieceIdx, u.rot, u.x, u.y, u.afterRows);
    const int startRow =
        (u.lc == 0) ? std::max(0, std::min(static_cast<int>(board20.topNonEmptyRow), u.y)) : 0;
    u.fitsKey = encodeBoardKey(u.afterRows, u.afterKey, startRow);
    if (hasTb && u.fitsKey && tb->lookup(u.afterKey, u.tbRow)) {
      u.inTb = true;
      anyInTbOverall = true;
    }
  }

  const StepDiscountTable20 disc = StepDiscountTable20::make(opts.gamma, opts.discountMode);

  const bool usePly2HybridPath = opts.outCfg.usesPly2HybridPath(hasTb);
  const bool isHighRisk = opts.outCfg.isPly3HighRisk(board20);
  const bool needSelectivePly3 = usePly2HybridPath && opts.outCfg.ply >= 3 && hasNn;
  const bool needRiskPrescreen = needSelectivePly3 && isHighRisk && finiteMargin;

  bool anyTbGroundedForPiece[NUM_PIECES];
  double bestTbGroundedForPiece[NUM_PIECES];
  double bestAllOutForPiece[NUM_PIECES];
  for (int n = 0; n < NUM_PIECES; ++n) {
    anyTbGroundedForPiece[n] = anyInTbOverall;
    bestTbGroundedForPiece[n] = -std::numeric_limits<double>::infinity();
    bestAllOutForPiece[n] = -std::numeric_limits<double>::infinity();
  }
  if (usePly2HybridPath) {
    PlacementList pl2;
    for (UniqueCell &u : cells) {
      const double rew = REWARD_NORM_TETRIS[u.lc];
      const double dFac = disc.f[u.lc];
      if (u.inTb) {
        if (needRiskPrescreen) {
          for (int n = 0; n < NUM_PIECES; ++n) {
            const double q = rew + dFac * static_cast<double>(u.tbRow[n]);
            if (q > bestTbGroundedForPiece[n]) {
              bestTbGroundedForPiece[n] = q;
            }
          }
        }
        continue;
      }
      const Board20 bAfter = Board20::fromRows(u.afterRows);
      const TuckSetupInfo tucks = computeTuckSetupInfo(bAfter);
      for (int n = 0; n < NUM_PIECES; ++n) {
        // At rt == 0 (single phantom), collapse only uses nextPieceIdx; skip the other 6 pieces.
        if (opts.reactionTime == 0 && n != nextPieceIdx) {
          continue;
        }
        u.ply2[n] = detail::bestReplyHybrid2Ply20(bAfter, tucks, n, gravity, disc, tb, nn,
                                                  opts.outMargin, opts.rngMode, pl2,
                                                  anyTbGroundedForPiece[n], opts.inputSpeed);
        if (u.ply2[n].anyInTb) {
          anyTbGroundedForPiece[n] = true;
          if (needRiskPrescreen) {
            const double tbOnlyQ = rew + dFac * u.ply2[n].bestTbOnly;
            if (tbOnlyQ > bestTbGroundedForPiece[n]) {
              bestTbGroundedForPiece[n] = tbOnlyQ;
            }
          }
        }
        if (needSelectivePly3) {
          const double aoQ = rew + dFac * u.ply2[n].bestIfAllOut;
          if (aoQ > bestAllOutForPiece[n]) {
            bestAllOutForPiece[n] = aoQ;
          }
        }
      }
    }
  }

  for (int n = 0; n < NUM_PIECES; ++n) {
    pState.lockValues[n].reserve(cells.size());
  }

  std::vector<FullMovePossibility> dasBuf;
  dasBuf.reserve(64);
  detail::FlatSecondMoveCache dasScoreCache;
  const double tieEps = 1e-12;
  bool anyPly3Used = false;

  for (UniqueCell &u : cells) {
    const double rew = REWARD_NORM_TETRIS[u.lc];
    const bool topClear =
        ((u.afterRows[0] | u.afterRows[1] | u.afterRows[2]) & FULL_ROW_MASK) == 0U;

    // For ply == 1 out-of-TB boards, compute all 7 NN outputs in a single forward pass.
    float nnAllRow[NUM_PIECES] = {};
    const bool needNn1 =
        !u.inTb && hasNn && opts.outCfg.ply == 1 && (!anyInTbOverall || finiteMargin);
    if (needNn1) {
      nn->evalAll(u.afterRows, nnAllRow);
    }

    GameState afterGs{};
    const bool computeDas =
        opts.applyDasPenalties && pState.useDAS && (u.needsPartialDas || u.needsMinDas);
    const bool needBoardAfter = computeDas || (needNn1 && !topClear);
    const Board20 bAfter = needBoardAfter ? Board20::fromRows(u.afterRows) : Board20::empty();
    if (computeDas) {
      afterGs.level = opts.stationaryLevel
                          ? state.level
                          : getLevelAfterLineClears20(state.level, state.lines, u.lc);
      afterGs.lines = opts.stationaryLevel ? state.lines : (state.lines + u.lc);
      for (int r = 0; r < BOARD_ROWS; ++r) {
        afterGs.board[r] = static_cast<unsigned int>(u.afterRows[r] & FULL_ROW_MASK);
      }
    }

    const double dFac = disc.f[u.lc];
    for (int n = 0; n < NUM_PIECES; ++n) {
      if (opts.reactionTime == 0 && n != nextPieceIdx) {
        pState.lockValues[n][u.keyStr] = 0.0;
        continue;
      }
      double qFull = rew;
      if (u.inTb) {
        qFull = rew + dFac * static_cast<double>(u.tbRow[n]);
      } else if (usePly2HybridPath) {
        const bool groundedPiece = anyTbGroundedForPiece[n];
        qFull = rew + dFac * (groundedPiece ? u.ply2[n].bestIfTbGrounded : u.ply2[n].bestIfAllOut);
        // At rt == 0 (single phantom), collapse only reads nextPieceIdx, avoiding 7x 3-ply work.
        const bool pieceNeedsPly3 = (opts.reactionTime > 0) || (n == nextPieceIdx);
        if (needSelectivePly3 && pieceNeedsPly3 && u.ply2[n].hasMove) {
          if (!groundedPiece) {
            if (qFull + NN_3PLY_PRESCREEN_SLACK >= bestAllOutForPiece[n]) {
              anyPly3Used = true;
              const double est3 = detail::bestReplyNn3PlyTopK20(u.afterRows, n, gravity, opts.gamma,
                                                                *nn, opts.rngMode, opts.outCfg.topK,
                                                                opts.discountMode, opts.inputSpeed);
              qFull = rew + dFac * est3;
            }
          } else if (needRiskPrescreen
                     && !u.ply2[n].bestGroundedFromTb
                     && qFull + NN_3PLY_PRESCREEN_SLACK >= bestTbGroundedForPiece[n]) {
            anyPly3Used = true;
            const double est3 = detail::bestReplyNn3PlyTopK20(u.afterRows, n, gravity, opts.gamma,
                                                              *nn, opts.rngMode, opts.outCfg.topK,
                                                              opts.discountMode, opts.inputSpeed);
            double cont = std::max(0.0, est3 - clampedMargin);
            // 3-ply NN leaves skip TB lookup, so floor against any exact ply-2 TB re-entry.
            if (u.ply2[n].anyInTb && u.ply2[n].bestTbOnly >= cont - tieEps) {
              cont = u.ply2[n].bestTbOnly;
            }
            qFull = rew + dFac * cont;
          }
        }
      } else if (hasNn) {
        // When anyInTbOverall && !finiteMargin (+inf), out-of-TB moves get zero continuation.
        if (!anyInTbOverall || finiteMargin) {
          double estCont = 0.0;
          if (opts.outCfg.ply >= 3) {
            anyPly3Used = true;
            estCont = detail::bestReplyNn3PlyTopK20(u.afterRows, n, gravity, opts.gamma, *nn,
                                                    opts.rngMode, opts.outCfg.topK,
                                                    opts.discountMode, opts.inputSpeed);
          } else {
            if (topClear || hasAnyLegalMove(bAfter, n, gravity, opts.inputSpeed)) {
              estCont = std::max(0.0, static_cast<double>(nnAllRow[n]));
            }
          }
          if (anyInTbOverall) {
            qFull = rew + dFac * std::max(0.0, estCont - clampedMargin);
          } else {
            qFull = rew + dFac * estCont;
          }
        }
      }
      pState.lockValues[n][u.keyStr] = qFull * TBNN_PRECOMPUTE_SCALE;

      if (computeDas) {
        dasScoreCache.clear();
        bool fullAnyInTb = false;
        const double bestFull = detail::bestSecondPieceScoreForDas(
            afterGs, bAfter, n, 15, disc, tb, nn, opts.outMargin, opts.rngMode, dasBuf,
            dasScoreCache, /*forceGrounded=*/false, &fullAnyInTb);
        double partPen = 0.0;
        double minPen = 0.0;
        if (u.needsPartialDas) {
          const double bestPart = detail::bestSecondPieceScoreForDas(
              afterGs, bAfter, n, 10, disc, tb, nn, opts.outMargin, opts.rngMode, dasBuf,
              dasScoreCache, /*forceGrounded=*/fullAnyInTb);
          partPen = std::min(0.0, bestPart - bestFull);
        }
        if (u.needsMinDas) {
          const double bestMin = detail::bestSecondPieceScoreForDas(
              afterGs, bAfter, n, 5, disc, tb, nn, opts.outMargin, opts.rngMode, dasBuf,
              dasScoreCache, /*forceGrounded=*/fullAnyInTb);
          minPen = std::min(0.0, bestMin - bestFull);
        }
        pState.partialPenalties[n][u.keyStr] = dFac * partPen * TBNN_PRECOMPUTE_SCALE;
        pState.minPenalties[n][u.keyStr] = dFac * minPen * TBNN_PRECOMPUTE_SCALE;
      }
    }
  }

  // Step 5: StackRabbit's exact precompute collapse.
  const std::vector<PrecomputePhantomBreakdown> ranked =
      analyzePrecomputeCollapse(pState, curPiece);
  if (ranked.empty() || !ranked[0].isWinner) {
    return res;
  }
  const PrecomputePhantomBreakdown &winner = ranked[0];
  const PrecomputePieceBreakdown &pb = winner.byPiece[nextPieceIdx];

  int chosenRot = 0, chosenX = 0, chosenY = 0, chosenDas = DAS_CHARGE_MAX;
  if (pb.valid) {
    chosenRot = pb.rot;
    chosenX = pb.x;
    chosenY = pb.y;
    chosenDas = pb.dasChargeAfter;
  } else if (winner.hasInitialPlacement) {
    chosenRot = winner.rot;
    chosenX = winner.x;
    chosenY = winner.y;
    chosenDas = winner.dasChargeAfter;
  } else {
    return res;
  }

  const uint32_t chosenPacked = detail::packLockCellKey(chosenRot, chosenX, chosenY);
  const auto cit = cellToIdx.find(chosenPacked);
  if (cit != cellToIdx.end()) {
    res.chosenInTb = cells[cit->second].inTb;
    const auto vit = pState.lockValues[nextPieceIdx].find(cells[cit->second].keyStr);
    if (vit != pState.lockValues[nextPieceIdx].end()) {
      res.chosenScore = vit->second / TBNN_PRECOMPUTE_SCALE;
    }
  }
  bool anyOutOverall = false;
  for (const auto &c : cells) {
    if (!c.inTb) {
      anyOutOverall = true;
      break;
    }
  }
  res.anyPly1InTb = anyInTbOverall;
  res.anyPly1Out = anyOutOverall;
  res.usedAllOutFallback =
      !(usePly2HybridPath ? anyTbGroundedForPiece[nextPieceIdx] : anyInTbOverall);
  res.usedPly3 = anyPly3Used;

  const EvalContext ctx = getEvalContext(state, bc.lookup, false, opts.aggro);
  LockPlacement lp = {chosenX, chosenY, chosenRot, -1, NO_TUCK_NOTATION, curPiece};
  GameState after = advanceGameState(state, lp, &ctx);
  const int cleared = after.lines - state.lines;
  const int nextLines = opts.stationaryLevel ? state.lines : after.lines;
  const int nextLevel = opts.stationaryLevel ? state.level : after.level;
  const Board20 afterB20 = gameStateToBoard20(after);

  res.hasMove = true;
  res.rot = chosenRot;
  res.x = chosenX;
  res.y = chosenY;
  res.dasChargeAfter = chosenDas;
  res.linesCleared = cleared;
  res.afterBoard = afterB20;
  res.afterState = board20ToGameState(afterB20, nextLevel, nextLines, bc, opts.aggro);
  return res;
}

// Transition-blending compute mode for chooseTbNnRtBlendedMove:
//   - Full:  evaluates both regimes at full `opts.outCfg.ply` (including ply-3+ on both).
//   - Fast2: evaluates primary regime A at full `opts.outCfg.ply`, and computes the regime B - A
//            transition differential at `min(opts.outCfg.ply, 2)` (TB + 2-ply OUT->TB2/NN,
//            never running ply-3+ on regime B). Reduces worst-case all-out latency to a flat
//            overhead independent of regime A's deep search depth.
enum class TransBlendMode : uint8_t {
  Full = 0,
  Fast2 = 1,
};

inline bool isValidTransBlendMode(TransBlendMode mode) noexcept {
  return mode == TransBlendMode::Full || mode == TransBlendMode::Fast2;
}

inline const char *transBlendModeName(TransBlendMode mode) noexcept {
  switch (mode) {
  case TransBlendMode::Full:
    return "full";
  case TransBlendMode::Fast2:
    return "fast2";
  }
  return "unknown";
}

inline bool parseTransBlendMode(std::string_view s, TransBlendMode &out) noexcept {
  if (s == "full") {
    out = TransBlendMode::Full;
    return true;
  }
  if (s == "fast2") {
    out = TransBlendMode::Fast2;
    return true;
  }
  return false;
}

// Non-owning bundle of tablebase, NNUE, out-of-TB continuation move tables, and discount schedule
// for one V_RT speed regime. Passed into chooseTbNnRtBlendedMove; its gamma and discountMode
// supersede TbNnPrecomputeOptions::gamma and TbNnPrecomputeOptions::discountMode.
template <typename RtTbType> struct RtEvalRegime {
  const RtTbType *rtTb = nullptr;
  const TinyDasNet *nn = nullptr;
  const DasRtMoveTables *contTables = nullptr;
  double gamma = 0.995;
  DiscountMode discountMode = DiscountMode::PerPiece;
  const SpatialNet20 *spatialStat = nullptr;
};

// Returns the explicit DAS bucket count declared by a loaded SRTBV004 tablebase, multi-bucket
// NNUE (>= 2 buckets), or K=2 SpatialNet20, or 0 when the regime is wildcard/broadcastable.
template <typename RtTbType>
inline int resolveExplicitRtBucketCount(const RtTbType *rtTb, const TinyDasNet *nn,
                                        const SpatialNet20 *spatialStat = nullptr) noexcept {
  if (rtTb != nullptr && rtTb->isLoaded()) {
    return rtTb->numDasBuckets();
  }
  if (nn != nullptr && nn->isLoaded() && nn->numDasBuckets() >= 2) {
    return nn->numDasBuckets();
  }
  if (spatialStat != nullptr && spatialStat->isLoaded() && spatialStat->supportsDasK2()) {
    return 2;
  }
  return 0;
}

// Resolves a single regime's DAS bucket count, falling back to MAX_DAS_BUCKETS when wildcard.
template <typename RtTbType>
inline int resolveRtBucketCount(const RtTbType *rtTb, const TinyDasNet *nn,
                                const SpatialNet20 *spatialStat = nullptr) noexcept {
  const int explicitK = resolveExplicitRtBucketCount(rtTb, nn, spatialStat);
  return (explicitK > 0) ? explicitK : MAX_DAS_BUCKETS;
}

namespace detail {

// Intentionally uninitialized POD so buildRtCellGeom only touches active cells [0..nCells-1].
struct RtCellGeom {
  uint8_t lc;
  uint8_t bucketMask;
  int8_t bestOverallDas;
  bool fitsKey;
  BoardKey afterKey;
  uint16_t afterRows[BOARD_ROWS];
};

struct RtRegimeScoreMeta {
  bool inTb[DAS_MAX_LOCK_MOVES];
  bool anyInTbOverall = false;
  bool anyTbGroundedForPiece[NUM_PIECES] = {};
  bool anyPly3Used = false;
  bool usePly2HybridPath = false;
  bool usedSpatial = false;

  bool isGroundedForPiece(int nextPieceIdx) const noexcept {
    return usePly2HybridPath ? anyTbGroundedForPiece[nextPieceIdx] : anyInTbOverall;
  }
};

struct SpatialEvalScratch;

// Heap-owned per-workspace scratch for V_RT evaluation. Allocated once per RtDecisionWorkspace
// (keeping worker-thread stack usage small and eliminating per-move 215+ KB dead initializations).
struct RtEvalScratch {
  RtCellGeom cells[DAS_MAX_LOCK_MOVES];
  float tbRows[DAS_MAX_LOCK_MOVES][MAX_RT_VALUES_PER_BOARD];
  Ply2HybridEval20 ply2[DAS_MAX_LOCK_MOVES][NUM_PIECES][MAX_DAS_BUCKETS];
  double qAlt[DAS_MAX_LOCK_MOVES * MAX_RT_VALUES_PER_BOARD];
  double qAFast[DAS_MAX_LOCK_MOVES * MAX_RT_VALUES_PER_BOARD];
  std::unique_ptr<SpatialEvalScratch> spatial;
};

// Per-workspace reusable buffers for whole-turn batched SpatialNet20 evaluation (zero per-turn
// heap allocations after warm-up; open-addressed generation-stamped dedup table).
struct SpatialEvalScratch {
  struct DedupSlot {
    uint32_t gen = 0;
    int32_t leafIdx = -1;
  };
  struct ExpKey {
    int cellIdx;
    int nextPiece;
    int kb;
  };
  struct Ply2LeafRef {
    int expIdx;
    int leafIdx;
    int nextPiece;
    int k2;
    int nl2;
    double rew2;
    double dFac2 = 1.0;
    bool applyMargin = false;
  };

  SpatialNetScratch netScratch;
  std::vector<uint16_t> batchRows;
  std::vector<int> batchNls;
  std::vector<float> batchOut;
  std::vector<uint8_t> leafCanSpawnMask; // 7-bit mask: bit p == 1 iff piece p can spawn
  std::vector<DedupSlot> dedupTable;
  uint32_t dedupGen = 1U;
  std::vector<ExpKey> expanded;
  std::vector<Ply2LeafRef> leafRefs;
  std::vector<double> expBestQ;
  std::vector<uint8_t> expHasMove;
  std::vector<int> cellToSlot;

  static size_t hashRowsLine(const uint16_t rows[BOARD_ROWS], int nl) noexcept {
    uint64_t h = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(nl) * 0x9E3779B97F4A7C15ULL;
    for (int r = 0; r < BOARD_ROWS; r += 2) {
      const uint64_t w = (static_cast<uint64_t>(rows[r] & FULL_ROW_MASK) << 16U)
                         | static_cast<uint64_t>(rows[r + 1] & FULL_ROW_MASK);
      h ^= w;
      h *= 0x100000001B3ULL;
    }
    return static_cast<size_t>(detail::splitmix64Mix(h));
  }

  void ensureTableCapacity(size_t nextCount) {
    if (dedupTable.empty()) {
      dedupTable.assign(4096U, DedupSlot{});
      dedupGen = 1U;
      return;
    }
    if (nextCount * 2U < dedupTable.size()) {
      return;
    }
    const size_t newCap = dedupTable.size() * 2U;
    std::vector<DedupSlot> next(newCap, DedupSlot{});
    const size_t mask = newCap - 1U;
    const size_t nExisting = batchNls.size();
    for (size_t i = 0; i < nExisting; ++i) {
      size_t pos = hashRowsLine(batchRows.data() + i * BOARD_ROWS, batchNls[i]) & mask;
      while (next[pos].gen == 1U) {
        pos = (pos + 1U) & mask;
      }
      next[pos] = {1U, static_cast<int32_t>(i)};
    }
    dedupTable = std::move(next);
    dedupGen = 1U;
  }

  int internLeaf(const uint16_t afterRows[BOARD_ROWS], int nl) {
    uint16_t masked[BOARD_ROWS];
    for (int r = 0; r < BOARD_ROWS; ++r) {
      masked[r] = static_cast<uint16_t>(afterRows[r] & FULL_ROW_MASK);
    }
    uint8_t spawnMask = 0x7FU;
    if ((masked[0] | masked[1] | masked[2]) != 0U) {
      const Board20 b = Board20::fromRows(masked);
      spawnMask = 0U;
      for (int p = 0; p < NUM_PIECES; ++p) {
        if (!collides20(b, p, SPAWN_COL, PIECES_20[p].initialY, 0)) {
          spawnMask = static_cast<uint8_t>(spawnMask | (1U << p));
        }
      }
      if (spawnMask == 0U) {
        return -1;
      }
    }
    ensureTableCapacity(batchNls.size() + 1U);
    const size_t mask = dedupTable.size() - 1U;
    size_t pos = hashRowsLine(masked, nl) & mask;
    while (dedupTable[pos].gen == dedupGen) {
      const int idx = dedupTable[pos].leafIdx;
      if (batchNls[static_cast<size_t>(idx)] == nl
          && std::memcmp(batchRows.data() + static_cast<size_t>(idx) * BOARD_ROWS, masked,
                         sizeof(masked))
                 == 0) {
        return idx;
      }
      pos = (pos + 1U) & mask;
    }
    const int idx = static_cast<int>(batchNls.size());
    dedupTable[pos] = {dedupGen, static_cast<int32_t>(idx)};
    batchNls.push_back(nl);
    const size_t oldSz = batchRows.size();
    batchRows.resize(oldSz + BOARD_ROWS);
    std::memcpy(batchRows.data() + oldSz, masked, sizeof(masked));
    leafCanSpawnMask.push_back(spawnMask);
    return idx;
  }

  void resetBatch() {
    batchRows.clear();
    batchNls.clear();
    leafCanSpawnMask.clear();
    leafRefs.clear();
    if (!dedupTable.empty()) {
      if (++dedupGen == 0U) {
        for (auto &s : dedupTable) {
          s.gen = 0U;
        }
        dedupGen = 1U;
      }
    }
  }
};

inline void buildRtCellGeom(const Board20 &board20, int curPieceIdx, int K, bool zeroRt,
                            RtDecisionWorkspace &ws, RtCellGeom cells[DAS_MAX_LOCK_MOVES]) {
  const int nCells = ws.numCells();
  for (int i = 0; i < nCells; ++i) {
    cells[i].bucketMask = 0U;
    cells[i].bestOverallDas = 0;
  }
  const DasRtSearchResult &sr = ws.result(0);
  for (int e = 0; e < sr.numEarlyMoves; ++e) {
    const int cl = ws.localCellOf(0, sr.earlyMoves[e].cellIdx);
    const int dasAfter = static_cast<int>(sr.earlyMoves[e].dasAfter);
    const int kb = dasChargeToBucket(dasAfter, K);
    RtCellGeom &u = cells[cl];
    u.bucketMask = static_cast<uint8_t>(u.bucketMask | (1U << kb));
    if (dasAfter > u.bestOverallDas) {
      u.bestOverallDas = static_cast<int8_t>(dasAfter);
    }
  }
  const int totalAdjEdges = sr.adjMoveOffset[sr.numAdjStates];
  for (int e = 0; e < totalAdjEdges; ++e) {
    const int cl = ws.localCellOf(0, sr.adjEdges[e].cellIdx);
    const int dasAfter = static_cast<int>(sr.adjEdges[e].dasAfter);
    const int kb = dasChargeToBucket(dasAfter, K);
    RtCellGeom &u = cells[cl];
    u.bucketMask = static_cast<uint8_t>(u.bucketMask | (1U << kb));
    if (dasAfter > u.bestOverallDas) {
      u.bestOverallDas = static_cast<int8_t>(dasAfter);
    }
  }
  if (zeroRt) {
    for (int i = 0; i < nCells; ++i) {
      RtCellGeom &u = cells[i];
      u.bucketMask = static_cast<uint8_t>(1U << dasChargeToBucket(u.bestOverallDas, K));
    }
  }
  for (int i = 0; i < nCells; ++i) {
    RtCellGeom &u = cells[i];
    u.lc = ws.computeAfterRows(board20, curPieceIdx, i, u.afterRows);
    const int startRow = (u.lc == 0)
                             ? std::max(0, std::min(static_cast<int>(board20.topNonEmptyRow),
                                                    static_cast<int>(ws.cell(i).y)))
                             : 0;
    u.fitsKey = encodeBoardKey(u.afterRows, u.afterKey, startRow);
  }
}

// Scores every reachable lock cell in `cells[0..nCells-1]` under one V_RT regime into `qOut`
// (stride MAX_RT_VALUES_PER_BOARD). Uses `regime.gamma`, `regime.discountMode`, and
// `regime.contTables` (out-of-TB ply-2/3 continuation only), superseding `opts.gamma` and
// `opts.discountMode`.
template <typename RtTbType>
inline void scoreRtCellsForRegime(const Board20 &board20,
                                  const RtCellGeom cells[DAS_MAX_LOCK_MOVES], int nCells, int K,
                                  int nLo, int nHi, const RtEvalRegime<RtTbType> &regime,
                                  const TbNnPrecomputeOptions &opts, RtEvalScratch &scratch,
                                  double *qOut, RtRegimeScoreMeta &meta) {
  std::fill_n(meta.inTb, nCells, false);
  meta.anyInTbOverall = false;
  meta.anyPly3Used = false;
  meta.usedSpatial = false;
  const RtTbType *rtTb = regime.rtTb;
  const TinyDasNet *nn = regime.nn;
  const SpatialNet20 *spatialStat = regime.spatialStat;
  const DasRtMoveTables &contTables = *regime.contTables;
  const bool hasTb = (rtTb != nullptr && rtTb->isLoaded());
  const bool hasNn = (nn != nullptr && nnSupportsDasBuckets(*nn, K));
  const bool hasSpatialStat = (spatialStat != nullptr
                               && spatialStat->isLoaded()
                               && !spatialStat->isFiniteHorizon()
                               && spatialStat->supportsDasK2()
                               && K == 2);
  const int vpb = NUM_PIECES * K;
  const StepDiscountTable20 disc = StepDiscountTable20::make(regime.gamma, regime.discountMode);

  double bestInTbForPiece[NUM_PIECES];
  for (int n = 0; n < NUM_PIECES; ++n) {
    bestInTbForPiece[n] = -std::numeric_limits<double>::infinity();
  }

  for (int i = 0; i < nCells; ++i) {
    const RtCellGeom &u = cells[i];
    if (hasTb && u.fitsKey && rtTb->lookup(u.afterKey, scratch.tbRows[i])) {
      meta.inTb[i] = true;
      meta.anyInTbOverall = true;
      const double rew = REWARD_NORM_TETRIS[u.lc];
      const double dFac = disc.f[u.lc];
      for (int n = nLo; n <= nHi; ++n) {
        for (int kb = 0; kb < K; ++kb) {
          if (((u.bucketMask >> kb) & 1U) == 0U)
            continue;
          const double q =
              rew + dFac * static_cast<double>(scratch.tbRows[i][rtValueIndex(n, kb, K)]);
          if (q > bestInTbForPiece[n]) {
            bestInTbForPiece[n] = q;
          }
        }
      }
    }
  }

  const bool finiteMargin = std::isfinite(opts.outMargin);
  const double clampedMargin = finiteMargin ? std::max(0.0, opts.outMargin) : 0.0;
  meta.usePly2HybridPath = opts.outCfg.usesPly2HybridPath(hasTb);
  const bool isHighRisk = opts.outCfg.isPly3HighRisk(board20);
  const bool needSelectivePly3 = meta.usePly2HybridPath && opts.outCfg.ply >= 3 && hasNn;
  const bool needRiskPrescreen = needSelectivePly3 && isHighRisk && finiteMargin;

  double bestTbGroundedForPiece[NUM_PIECES];
  double bestAllOutForPiece[NUM_PIECES];
  for (int n = 0; n < NUM_PIECES; ++n) {
    meta.anyTbGroundedForPiece[n] = meta.anyInTbOverall;
    bestTbGroundedForPiece[n] = bestInTbForPiece[n];
    bestAllOutForPiece[n] = -std::numeric_limits<double>::infinity();
  }

  if (meta.usePly2HybridPath) {
    DasMoveList pl2;
    Board20 afterBoards[DAS_MAX_LOCK_MOVES];
    for (int i = 0; i < nCells; ++i) {
      if (!meta.inTb[i]) {
        afterBoards[i] = Board20::fromRows(cells[i].afterRows);
      }
    }
    // Iterate outer over next piece n so that when a stationary SpatialNet20 is loaded and any n
    // finishes ungrounded, remaining pieces skip wasted MLP evaluations while still computing exact
    // ply-2 TB grounding and bestTbOnly floors (100% bit-identical on grounded turns).
    bool spatialWillTrigger = false;
    for (int n = nLo; n <= nHi; ++n) {
      const TinyDasNet *ply2Nn = spatialWillTrigger ? nullptr : nn;
      for (int i = 0; i < nCells; ++i) {
        if (meta.inTb[i]) {
          continue;
        }
        const RtCellGeom &u = cells[i];
        const double rew = REWARD_NORM_TETRIS[u.lc];
        const double dFac = disc.f[u.lc];
        bestReplyHybrid2PlyRtMultiBucket20(afterBoards[i], n, u.bucketMask, K, contTables, disc,
                                           rtTb, ply2Nn, opts.outMargin, opts.rngMode, pl2,
                                           meta.anyTbGroundedForPiece[n], scratch.ply2[i][n]);
        for (int kb = 0; kb < K; ++kb) {
          if (((u.bucketMask >> kb) & 1U) == 0U)
            continue;
          const auto &p2 = scratch.ply2[i][n][kb];
          if (p2.anyInTb && needRiskPrescreen) {
            const double tbOnlyQ = rew + dFac * p2.bestTbOnly;
            if (tbOnlyQ > bestTbGroundedForPiece[n]) {
              bestTbGroundedForPiece[n] = tbOnlyQ;
            }
          }
          if (needSelectivePly3) {
            const double aoQ = rew + dFac * p2.bestIfAllOut;
            if (aoQ > bestAllOutForPiece[n]) {
              bestAllOutForPiece[n] = aoQ;
            }
          }
        }
      }
      if (hasSpatialStat && !meta.anyTbGroundedForPiece[n]) {
        spatialWillTrigger = true;
      }
    }
  }

  // Whole-turn batched stationary SpatialNet20 trigger: stays strictly off on TB-grounded turns
  // (keeping grounded turns bit-identical on the primary stationary MLP), and fires whenever
  // running standalone (!hasTb) or when any next piece n lacks TB grounding.
  bool triggerSpatial = (!hasTb && hasSpatialStat);
  if (!triggerSpatial && hasTb && hasSpatialStat) {
    for (int n = nLo; n <= nHi; ++n) {
      if (!meta.anyTbGroundedForPiece[n]) {
        triggerSpatial = true;
        break;
      }
    }
  }

  if (triggerSpatial) {
    meta.usedSpatial = true;
    if (!scratch.spatial) {
      scratch.spatial = std::make_unique<SpatialEvalScratch>();
    }
    SpatialEvalScratch &sp = *scratch.spatial;
    const double spScale = spatialStat->valueScale();
    const double spMarginTeq =
        (std::isfinite(opts.spatialMarginStat) && opts.spatialMarginStat > 0.0)
            ? opts.spatialMarginStat
            : 0.0;
    double theoMax = std::numeric_limits<double>::infinity();
    if (std::isfinite(regime.gamma) && regime.gamma > 0.0 && regime.gamma < 1.0) {
      const double stepDecay = (regime.discountMode == DiscountMode::PerLine)
                                   ? std::pow(regime.gamma, 4.0)
                                   : regime.gamma;
      if (stepDecay < 1.0) {
        theoMax = 1.0 / (1.0 - stepDecay);
      }
    }
    auto spatialValToTeq = [&](float rawUnits, bool applyMargin) noexcept -> double {
      const double rawTeq =
          std::isfinite(rawUnits) ? (static_cast<double>(rawUnits) * spScale) : 0.0;
      const double adj = applyMargin ? (rawTeq - spMarginTeq) : rawTeq;
      return std::clamp(adj, 0.0, theoMax);
    };

    for (int i = 0; i < nCells; ++i) {
      const RtCellGeom &u = cells[i];
      const double rew = REWARD_NORM_TETRIS[u.lc];
      const double dFac = disc.f[u.lc];
      double *qc = qOut + static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD;
      for (int o = 0; o < vpb; ++o) {
        qc[o] = rew;
      }
      if (meta.inTb[i]) {
        for (int o = 0; o < vpb; ++o) {
          qc[o] = rew + dFac * static_cast<double>(scratch.tbRows[i][o]);
        }
      }
    }

    if (opts.spatialK1Stat >= 0) {
      sp.resetBatch();
      sp.cellToSlot.assign(static_cast<size_t>(nCells), -1);
      for (int i = 0; i < nCells; ++i) {
        if (meta.inTb[i]) {
          continue;
        }
        sp.cellToSlot[static_cast<size_t>(i)] = sp.internLeaf(cells[i].afterRows, 0);
      }
      const int nOut1 = static_cast<int>(sp.batchNls.size());
      if (nOut1 > 0) {
        sp.batchOut.resize(static_cast<size_t>(nOut1) * static_cast<size_t>(vpb));
        spatialStat->evalBatch(sp.batchRows.data(), nullptr, nOut1, sp.batchOut.data(),
                               sp.netScratch);
      }
      for (int i = 0; i < nCells; ++i) {
        if (meta.inTb[i]) {
          continue;
        }
        const int slot = sp.cellToSlot[static_cast<size_t>(i)];
        if (slot < 0) {
          continue;
        }
        const RtCellGeom &u = cells[i];
        const double rew = REWARD_NORM_TETRIS[u.lc];
        const double dFac = disc.f[u.lc];
        const uint8_t spawnMask = sp.leafCanSpawnMask[static_cast<size_t>(slot)];
        const float *outRow =
            sp.batchOut.data() + static_cast<size_t>(slot) * static_cast<size_t>(vpb);
        double *qc = qOut + static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD;
        for (int n = nLo; n <= nHi; ++n) {
          const bool canSpawn = ((spawnMask >> n) & 1U) != 0U;
          const bool applyMargin = meta.anyTbGroundedForPiece[n];
          for (int kb = 0; kb < K; ++kb) {
            if (((u.bucketMask >> kb) & 1U) == 0U) {
              continue;
            }
            const int o = rtValueIndex(n, kb, K);
            double cont = canSpawn ? spatialValToTeq(outRow[o], applyMargin) : 0.0;
            if (meta.usePly2HybridPath && scratch.ply2[i][n][kb].anyInTb) {
              cont = std::max(cont, scratch.ply2[i][n][kb].bestTbOnly);
            }
            qc[o] = rew + dFac * cont;
          }
        }
      }
    }

    if (opts.spatialK1Stat != 0) {
      sp.expanded.clear();
      if (opts.spatialK1Stat < 0) {
        for (int i = 0; i < nCells; ++i) {
          if (meta.inTb[i]) {
            continue;
          }
          const RtCellGeom &u = cells[i];
          for (int n = nLo; n <= nHi; ++n) {
            for (int kb = 0; kb < K; ++kb) {
              if (((u.bucketMask >> kb) & 1U) != 0U) {
                sp.expanded.push_back({i, n, kb});
              }
            }
          }
        }
      } else {
        struct Cand {
          double q1;
          int cellIdx;
        };
        Cand cands[DAS_MAX_LOCK_MOVES];
        for (int n = nLo; n <= nHi; ++n) {
          for (int kb = 0; kb < K; ++kb) {
            int cnt = 0;
            const int o = rtValueIndex(n, kb, K);
            for (int i = 0; i < nCells; ++i) {
              if (meta.inTb[i] || ((cells[i].bucketMask >> kb) & 1U) == 0U) {
                continue;
              }
              cands[cnt++] = {qOut[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD + o], i};
            }
            const int keep = std::min(cnt, opts.spatialK1Stat);
            auto cmpCand = [](const Cand &a, const Cand &b) noexcept {
              return (a.q1 != b.q1) ? (a.q1 > b.q1) : (a.cellIdx < b.cellIdx);
            };
            if (keep < cnt) {
              std::partial_sort(cands, cands + keep, cands + cnt, cmpCand);
            } else {
              std::sort(cands, cands + cnt, cmpCand);
            }
            for (int c = 0; c < keep; ++c) {
              sp.expanded.push_back({cands[c].cellIdx, n, kb});
            }
          }
        }
      }

      if (!sp.expanded.empty()) {
        sp.resetBatch();
        sp.expBestQ.assign(sp.expanded.size(), -std::numeric_limits<double>::infinity());
        sp.expHasMove.assign(sp.expanded.size(), 0U);
        DasMoveList pl2;
        uint16_t after2[BOARD_ROWS];
        float tbRow2[MAX_RT_VALUES_PER_BOARD];

        for (size_t ei = 0; ei < sp.expanded.size(); ++ei) {
          const auto &ek = sp.expanded[ei];
          const RtCellGeom &u = cells[ek.cellIdx];
          const Board20 bAfter = Board20::fromRows(u.afterRows);
          const int repDas = dasBucketRepresentativeCharge(ek.kb, K);
          contTables.searchMoves(bAfter, ek.nextPiece, DasStartState::spawn(ek.nextPiece, repDas),
                                 pl2);
          if (pl2.count == 0) {
            continue;
          }
          sp.expHasMove[ei] = 1U;
          const bool applyMargin = meta.anyTbGroundedForPiece[ek.nextPiece];
          for (int mi = 0; mi < pl2.count; ++mi) {
            const DasLockMove &m = pl2.data[mi];
            const uint8_t lc2 = applyPlacement20(bAfter, ek.nextPiece, m.rot, m.x, m.y, after2);
            const double rew2 = REWARD_NORM_TETRIS[lc2];
            const double dFac2 = disc.f[lc2];
            const int k2 = dasChargeToBucket(m.dasChargeAfter, K);
            const int sr = (lc2 == 0)
                               ? std::max(0, std::min(static_cast<int>(bAfter.topNonEmptyRow),
                                                      static_cast<int>(m.y)))
                               : 0;
            BoardKey key2{};
            const bool fits2 = encodeBoardKey(after2, key2, sr);
            if (hasTb && fits2 && rtTb->lookup(key2, tbRow2)) {
              double evTb = 0.0;
              for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
                evTb += pieceTransitionProb(opts.rngMode, ek.nextPiece, p3)
                        * static_cast<double>(tbRow2[rtValueIndex(p3, k2, K)]);
              }
              const double q2 = rew2 + dFac2 * evTb;
              if (q2 > sp.expBestQ[ei]) {
                sp.expBestQ[ei] = q2;
              }
            } else {
              const int leafIdx = sp.internLeaf(after2, 0);
              if (leafIdx < 0) {
                if (rew2 > sp.expBestQ[ei]) {
                  sp.expBestQ[ei] = rew2;
                }
              } else {
                sp.leafRefs.push_back(
                    {static_cast<int>(ei), leafIdx, ek.nextPiece, k2, 0, rew2, dFac2, applyMargin});
              }
            }
          }
        }

        const int nLeaf = static_cast<int>(sp.batchNls.size());
        if (nLeaf > 0) {
          sp.batchOut.resize(static_cast<size_t>(nLeaf) * static_cast<size_t>(vpb));
          spatialStat->evalBatch(sp.batchRows.data(), nullptr, nLeaf, sp.batchOut.data(),
                                 sp.netScratch);
          for (const auto &ref : sp.leafRefs) {
            const float *leafOut =
                sp.batchOut.data() + static_cast<size_t>(ref.leafIdx) * static_cast<size_t>(vpb);
            const uint8_t spawnMask = sp.leafCanSpawnMask[static_cast<size_t>(ref.leafIdx)];
            double ev3 = 0.0;
            for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
              if (((spawnMask >> p3) & 1U) == 0U) {
                continue;
              }
              ev3 += pieceTransitionProb(opts.rngMode, ref.nextPiece, p3)
                     * spatialValToTeq(leafOut[rtValueIndex(p3, ref.k2, K)], ref.applyMargin);
            }
            const double q2 = ref.rew2 + ref.dFac2 * ev3;
            if (q2 > sp.expBestQ[static_cast<size_t>(ref.expIdx)]) {
              sp.expBestQ[static_cast<size_t>(ref.expIdx)] = q2;
            }
          }
        }

        for (size_t ei = 0; ei < sp.expanded.size(); ++ei) {
          const auto &ek = sp.expanded[ei];
          const RtCellGeom &u = cells[ek.cellIdx];
          const double rew1 = REWARD_NORM_TETRIS[u.lc];
          const double dFac1 = disc.f[u.lc];
          double cont2 = (sp.expHasMove[ei] != 0U) ? std::max(0.0, sp.expBestQ[ei]) : 0.0;
          if (meta.usePly2HybridPath && scratch.ply2[ek.cellIdx][ek.nextPiece][ek.kb].anyInTb) {
            cont2 = std::max(cont2, scratch.ply2[ek.cellIdx][ek.nextPiece][ek.kb].bestTbOnly);
          }
          qOut[static_cast<size_t>(ek.cellIdx) * MAX_RT_VALUES_PER_BOARD
               + rtValueIndex(ek.nextPiece, ek.kb, K)] = rew1 + dFac1 * cont2;
        }
      }
    }
    return;
  }

  const double tieEps = 1e-12;
  for (int i = 0; i < nCells; ++i) {
    const RtCellGeom &u = cells[i];
    const double rew = REWARD_NORM_TETRIS[u.lc];
    const double dFac = disc.f[u.lc];
    double *qc = qOut + static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD;
    for (int o = 0; o < vpb; ++o) {
      qc[o] = rew;
    }

    if (meta.inTb[i]) {
      for (int o = 0; o < vpb; ++o) {
        qc[o] = rew + dFac * static_cast<double>(scratch.tbRows[i][o]);
      }
      continue;
    }

    float nnRtRow[MAX_RT_VALUES_PER_BOARD] = {};
    const bool needNn1 = !meta.usePly2HybridPath
                         && hasNn
                         && opts.outCfg.ply == 1
                         && (!meta.anyInTbOverall || finiteMargin);
    const bool topClear =
        ((u.afterRows[0] | u.afterRows[1] | u.afterRows[2]) & FULL_ROW_MASK) == 0U;
    const Board20 bAfter = (!meta.usePly2HybridPath && hasNn && (!topClear || opts.outCfg.ply >= 2))
                               ? Board20::fromRows(u.afterRows)
                               : Board20::empty();
    if (needNn1) {
      evalNnRtRow(*nn, u.afterRows, K, nnRtRow);
    }

    for (int n = nLo; n <= nHi; ++n) {
      const bool canSpawn1 =
          !needNn1 || topClear || !collides20(bAfter, n, SPAWN_COL, PIECES_20[n].initialY, 0);
      for (int kb = 0; kb < K; ++kb) {
        if (((u.bucketMask >> kb) & 1U) == 0U)
          continue;
        const int o = rtValueIndex(n, kb, K);
        double qVal = rew;
        if (meta.usePly2HybridPath) {
          const auto &p2 = scratch.ply2[i][n][kb];
          const bool groundedPiece = meta.anyTbGroundedForPiece[n];
          qVal = rew + dFac * (groundedPiece ? p2.bestIfTbGrounded : p2.bestIfAllOut);
          if (needSelectivePly3 && p2.hasMove) {
            if (!groundedPiece) {
              if (qVal + NN_3PLY_PRESCREEN_SLACK >= bestAllOutForPiece[n]) {
                meta.anyPly3Used = true;
                const double est3 =
                    bestReplyNn3PlyTopKRt20(u.afterRows, n, kb, K, contTables, regime.gamma, *nn,
                                            opts.rngMode, opts.outCfg.topK, regime.discountMode);
                qVal = rew + dFac * est3;
              }
            } else if (needRiskPrescreen
                       && !p2.bestGroundedFromTb
                       && qVal + NN_3PLY_PRESCREEN_SLACK >= bestTbGroundedForPiece[n]) {
              meta.anyPly3Used = true;
              const double est3 =
                  bestReplyNn3PlyTopKRt20(u.afterRows, n, kb, K, contTables, regime.gamma, *nn,
                                          opts.rngMode, opts.outCfg.topK, regime.discountMode);
              double cont = std::max(0.0, est3 - clampedMargin);
              if (p2.anyInTb && p2.bestTbOnly >= cont - tieEps) {
                cont = p2.bestTbOnly;
              }
              qVal = rew + dFac * cont;
            }
          }
        } else if (hasNn && (!meta.anyInTbOverall || finiteMargin)) {
          double estCont = 0.0;
          if (opts.outCfg.ply >= 3) {
            DasMoveList pl2Local;
            if (meta.anyInTbOverall) {
              const double est2 = bestReplyNn2PlyRt20(bAfter, n, kb, K, contTables, disc, *nn,
                                                      opts.rngMode, pl2Local);
              if (rew + dFac * std::max(0.0, est2 - clampedMargin) + NN_3PLY_PRESCREEN_SLACK
                  < bestInTbForPiece[n]) {
                estCont = est2;
              } else {
                meta.anyPly3Used = true;
                estCont =
                    bestReplyNn3PlyTopKRt20(u.afterRows, n, kb, K, contTables, regime.gamma, *nn,
                                            opts.rngMode, opts.outCfg.topK, regime.discountMode);
              }
            } else {
              meta.anyPly3Used = true;
              estCont =
                  bestReplyNn3PlyTopKRt20(u.afterRows, n, kb, K, contTables, regime.gamma, *nn,
                                          opts.rngMode, opts.outCfg.topK, regime.discountMode);
            }
          } else if (opts.outCfg.ply == 2) {
            DasMoveList pl2Local;
            estCont = bestReplyNn2PlyRt20(bAfter, n, kb, K, contTables, disc, *nn, opts.rngMode,
                                          pl2Local);
          } else if (canSpawn1) {
            estCont = std::max(0.0, static_cast<double>(nnRtRow[o]));
          }
          qVal = meta.anyInTbOverall ? (rew + dFac * std::max(0.0, estCont - clampedMargin))
                                     : (rew + dFac * estCont);
        }
        qc[o] = qVal;
      }
    }
  }
}

// Collapses Q values in `ws.q(0..nCells-1)` into a concrete move and advances `GameState`.
// In zero-RT mode, breaks exact 1e-12 value ties by preferring more in-TB regimes (`inTbA[i] +
// inTbB[i]` in {0,1,2}) and then higher ending DAS. For `chosenInTb`, reports `inTbA[chosenCell]`
// in single-regime mode (`inTbB == nullptr`) or `inTbA[chosenCell] && inTbB[chosenCell]` in
// blended mode.
inline TbNnPrecomputeResult
finalizeRtMoveChoice(const GameState &state, int curPieceIdx, int nextPieceIdx, int K, bool zeroRt,
                     const RtDecisionWorkspace &ws, const RtCellGeom cells[DAS_MAX_LOCK_MOVES],
                     const bool *inTbA, const bool *inTbB, bool usedAllOutFallback, bool usedPly3,
                     const TbNnPrecomputeOptions &opts, const BackendContexts &bc,
                     bool anyPly1InTb = false) {
  TbNnPrecomputeResult res{};
  const int nCells = ws.numCells();
  const double tieEps = 1e-12;
  int chosenCell = -1;
  int chosenDas = DAS_CHARGE_MAX;
  double chosenScore = 0.0;

  if (zeroRt) {
    double bestQ = -std::numeric_limits<double>::infinity();
    int bestInTbScore = -1;
    for (int i = 0; i < nCells; ++i) {
      const RtCellGeom &u = cells[i];
      const int dasAfter = static_cast<int>(u.bestOverallDas);
      const int kb = dasChargeToBucket(dasAfter, K);
      const double q = ws.q(i)[rtValueIndex(nextPieceIdx, kb, K)];
      const int tieScore = (inTbA[i] ? 1 : 0) + ((inTbB != nullptr && inTbB[i]) ? 1 : 0);
      const bool strictlyBetter = (chosenCell < 0 || q > bestQ + tieEps);
      const bool tieBetter =
          !strictlyBetter
          && (std::abs(q - bestQ) <= tieEps)
          && ((tieScore > bestInTbScore) || (tieScore == bestInTbScore && dasAfter > chosenDas));
      if (strictlyBetter || tieBetter) {
        chosenCell = i;
        chosenDas = dasAfter;
        bestQ = q;
        bestInTbScore = tieScore;
      }
    }
    chosenScore = bestQ;
  } else {
    const auto transProb = buildTransitionProbMatrix(opts.rngMode);
    const RtDecisionWorkspace::Choice ch =
        ws.chooseActionRuntime(0, K, transProb[static_cast<size_t>(curPieceIdx)]);
    if (!ch.any) {
      return res;
    }
    chosenCell = ch.cellForNext[nextPieceIdx];
    chosenDas = ch.dasAfterForNext[nextPieceIdx];
    if (chosenCell >= 0) {
      chosenScore =
          ws.q(chosenCell)[rtValueIndex(nextPieceIdx, dasChargeToBucket(chosenDas, K), K)];
    }
  }
  if (chosenCell < 0) {
    return res;
  }

  const RtDecisionWorkspace::Cell &cl = ws.cell(chosenCell);
  bool anyPly1Out = false;
  for (int i = 0; i < nCells; ++i) {
    if (!inTbA[i] || (inTbB != nullptr && !inTbB[i])) {
      anyPly1Out = true;
      break;
    }
  }
  res.anyPly1InTb = anyPly1InTb;
  res.anyPly1Out = anyPly1Out;
  res.chosenInTb = inTbA[chosenCell] && (inTbB == nullptr || inTbB[chosenCell]);
  res.usedAllOutFallback = usedAllOutFallback;
  res.usedPly3 = usedPly3;
  res.chosenScore = chosenScore;

  const EvalContext ctx = getEvalContext(state, bc.lookup, false, opts.aggro);
  LockPlacement lp = {static_cast<int>(cl.x), static_cast<int>(cl.y),  static_cast<int>(cl.rot), -1,
                      NO_TUCK_NOTATION,       &PIECE_LIST[curPieceIdx]};
  GameState after = advanceGameState(state, lp, &ctx);
  const int cleared = after.lines - state.lines;
  const int nextLines = opts.stationaryLevel ? state.lines : after.lines;
  const int nextLevel = opts.stationaryLevel ? state.level : after.level;
  const Board20 afterB20 = gameStateToBoard20(after);

  res.hasMove = true;
  res.rot = static_cast<int>(cl.rot);
  res.x = static_cast<int>(cl.x);
  res.y = static_cast<int>(cl.y);
  res.dasChargeAfter = chosenDas;
  res.linesCleared = cleared;
  res.afterBoard = afterB20;
  res.afterState = board20ToGameState(afterB20, nextLevel, nextLines, bc, opts.aggro);
  return res;
}

template <typename RtTbType>
inline TbNnPrecomputeResult scoreAndFinalizeSingleRtRegime(
    const GameState &state, const Board20 &board20, int curPieceIdx, int nextPieceIdx, int K,
    bool zeroRt, const RtEvalRegime<RtTbType> &regime, RtDecisionWorkspace &ws,
    RtEvalScratch &scratch, const TbNnPrecomputeOptions &opts, const BackendContexts &bc) {
  const int nCells = ws.numCells();
  const int nLo = zeroRt ? nextPieceIdx : 0;
  const int nHi = zeroRt ? nextPieceIdx : (NUM_PIECES - 1);
  RtRegimeScoreMeta meta;
  scoreRtCellsForRegime(board20, scratch.cells, nCells, K, nLo, nHi, regime, opts, scratch, ws.q(0),
                        meta);
  return finalizeRtMoveChoice(state, curPieceIdx, nextPieceIdx, K, zeroRt, ws, scratch.cells,
                              meta.inTb, nullptr, !meta.isGroundedForPiece(nextPieceIdx),
                              meta.anyPly3Used, opts, bc, meta.anyInTbOverall);
}

} // namespace detail

// Native V_RT(b', n, d') + DasRtMoveTables reaction-time move selector:
//   - Generates early locks + reaction-time phantoms and their post-RT adjustment moves in one pass
//     via DasRtMoveTables (`ws.search`).
//   - Scores each unique lock cell (rot, x, y) directly from `rtTb->lookup` in O(1) across all
//     (nextPiece n, ending DAS bucket k') with zero 2nd-piece `fullMoveSearch` penalty sweeps.
//   - For out-of-TB cells, supports 1-ply multi-bucket NNUE, 2-ply `OUT -> TB2 / NN` re-entry
//     (threading exact 2nd-piece ending DAS buckets into `rtTb` / `nn`), and selective 3-ply Top-K.
template <typename RtTbType>
inline TbNnPrecomputeResult
chooseTbNnRtMove(const GameState &state, int curPieceIdx, int nextPieceIdx, const RtTbType *rtTb,
                 const TinyDasNet *nn, const DasRtMoveTables &tables, RtDecisionWorkspace &ws,
                 const TbNnPrecomputeOptions &opts, const BackendContexts &bc,
                 const SpatialNet20 *spatialStat = nullptr) {
  TbNnPrecomputeResult res{};
  if (curPieceIdx < 0
      || curPieceIdx >= NUM_PIECES
      || nextPieceIdx < 0
      || nextPieceIdx >= NUM_PIECES
      || opts.dasCharge < 0
      || (nn != nullptr && nn->isFiniteHorizon())
      || (spatialStat != nullptr && spatialStat->isLoaded() && spatialStat->isFiniteHorizon())) {
    return res;
  }

  const int K = resolveRtBucketCount(rtTb, nn, spatialStat);
  if (!isValidDasBucketCount(K)) {
    return res;
  }
  const int startDas = std::clamp(opts.dasCharge, 0, DAS_CHARGE_MAX);
  const Board20 board20 = gameStateToBoard20(state);
  const bool zeroRt = (opts.reactionTime <= 0);

  ws.search(tables, board20, curPieceIdx, &startDas, 1, /*forceZeroRt=*/zeroRt);
  const int nCells = ws.numCells();
  if (nCells == 0 || nCells > DAS_MAX_LOCK_MOVES) {
    return res;
  }

  detail::RtEvalScratch &scratch = ws.getOrCreateAuxScratch<detail::RtEvalScratch>();
  detail::buildRtCellGeom(board20, curPieceIdx, K, zeroRt, ws, scratch.cells);
  const RtEvalRegime<RtTbType> regime{rtTb,       nn, &tables, opts.gamma, opts.discountMode,
                                      spatialStat};
  return detail::scoreAndFinalizeSingleRtRegime(state, board20, curPieceIdx, nextPieceIdx, K,
                                                zeroRt, regime, ws, scratch, opts, bc);
}

// Transition-window blended V_RT move selector:
//   - Generates ply-1 legal placements and reaction-time phantoms once under `moveTables`
//     (e.g. Level 18 gravity=3).
//   - In `TransBlendMode::Full`, scores each reachable lock cell independently under `regimeA`
//     and `regimeB` at full `opts.outCfg.ply` and blends `Q = (1 - alphaB) * Q_A + alphaB * Q_B`.
//   - In `TransBlendMode::Fast2`, scores `regimeA` at full `opts.outCfg.ply`, scores `regimeB` at
//     `min(opts.outCfg.ply, 2)` (never running ply-3+ on `regimeB`), and when `regimeA` invoked
//     ply-3+, forms `Q = Q_A^deep + alphaB * (Q_B^fast2 - Q_A^fast2)` so common 2-ply vs. deep-ply
//     bias cancels while keeping deep search strictly 1x.
//   - Validates `alphaB` is finite in `[0.0, 1.0]`, `blendMode` is valid, non-null `contTables` on
//     active regimes, and compatible explicit DAS bucket counts `K` (broadcastable 7-output nets
//     inherit the paired regime's `K`).
//   - Telemetry contract for `0 < alphaB < 1`: `chosenInTb = inTbA && inTbB`,
//     `usedAllOutFallback = !groundedA && !groundedB`, `usedPly3 = ply3A || ply3B`. At exact
//     endpoints (`alphaB == 0.0` or `1.0`), only the active regime runs and reports its own stats.
template <typename RtTbType>
inline TbNnPrecomputeResult chooseTbNnRtBlendedMove(
    const GameState &state, int curPieceIdx, int nextPieceIdx,
    const RtEvalRegime<RtTbType> &regimeA, const RtEvalRegime<RtTbType> &regimeB, double alphaB,
    const DasRtMoveTables &moveTables, RtDecisionWorkspace &ws, const TbNnPrecomputeOptions &opts,
    const BackendContexts &bc, TransBlendMode blendMode = TransBlendMode::Full) {
  TbNnPrecomputeResult res{};
  if (curPieceIdx < 0
      || curPieceIdx >= NUM_PIECES
      || nextPieceIdx < 0
      || nextPieceIdx >= NUM_PIECES
      || opts.dasCharge < 0
      || (regimeA.nn != nullptr && regimeA.nn->isFiniteHorizon())
      || (regimeB.nn != nullptr && regimeB.nn->isFiniteHorizon())
      || (regimeA.spatialStat != nullptr
          && regimeA.spatialStat->isLoaded()
          && regimeA.spatialStat->isFiniteHorizon())
      || (regimeB.spatialStat != nullptr
          && regimeB.spatialStat->isLoaded()
          && regimeB.spatialStat->isFiniteHorizon())
      || !std::isfinite(alphaB)
      || alphaB < 0.0
      || alphaB > 1.0
      || !isValidTransBlendMode(blendMode)) {
    return res;
  }

  const double wB = alphaB;
  const double wA = 1.0 - alphaB;
  if ((wA > 0.0 && regimeA.contTables == nullptr) || (wB > 0.0 && regimeB.contTables == nullptr)) {
    return res;
  }

  const int expKA = resolveExplicitRtBucketCount(regimeA.rtTb, regimeA.nn, regimeA.spatialStat);
  const int expKB = resolveExplicitRtBucketCount(regimeB.rtTb, regimeB.nn, regimeB.spatialStat);
  int K = MAX_DAS_BUCKETS;
  if (expKA > 0 && expKB > 0) {
    if (expKA != expKB) {
      return res;
    }
    K = expKA;
  } else if (expKA > 0) {
    K = expKA;
  } else if (expKB > 0) {
    K = expKB;
  }
  if (!isValidDasBucketCount(K)) {
    return res;
  }

  const int startDas = std::clamp(opts.dasCharge, 0, DAS_CHARGE_MAX);
  const Board20 board20 = gameStateToBoard20(state);
  const bool zeroRt = (opts.reactionTime <= 0);

  ws.search(moveTables, board20, curPieceIdx, &startDas, 1, /*forceZeroRt=*/zeroRt);
  const int nCells = ws.numCells();
  if (nCells == 0 || nCells > DAS_MAX_LOCK_MOVES) {
    return res;
  }

  detail::RtEvalScratch &scratch = ws.getOrCreateAuxScratch<detail::RtEvalScratch>();
  detail::buildRtCellGeom(board20, curPieceIdx, K, zeroRt, ws, scratch.cells);

  if (wB == 0.0) {
    return detail::scoreAndFinalizeSingleRtRegime(state, board20, curPieceIdx, nextPieceIdx, K,
                                                  zeroRt, regimeA, ws, scratch, opts, bc);
  }
  if (wA == 0.0) {
    return detail::scoreAndFinalizeSingleRtRegime(state, board20, curPieceIdx, nextPieceIdx, K,
                                                  zeroRt, regimeB, ws, scratch, opts, bc);
  }

  const int nLo = zeroRt ? nextPieceIdx : 0;
  const int nHi = zeroRt ? nextPieceIdx : (NUM_PIECES - 1);
  detail::RtRegimeScoreMeta metaA;
  detail::scoreRtCellsForRegime(board20, scratch.cells, nCells, K, nLo, nHi, regimeA, opts, scratch,
                                ws.q(0), metaA);
  TbNnPrecomputeOptions optsFast = opts;
  if (blendMode == TransBlendMode::Fast2 && optsFast.outCfg.ply > 2) {
    optsFast.outCfg.ply = 2;
  }

  const int vpb = NUM_PIECES * K;
  bool allInTbA = true;
  for (int i = 0; i < nCells; ++i) {
    if (!metaA.inTb[i]) {
      allInTbA = false;
      break;
    }
  }
  const bool hasTbA = (regimeA.rtTb != nullptr && regimeA.rtTb->isLoaded());
  const bool needResidualA =
      (blendMode == TransBlendMode::Fast2)
      && (metaA.anyPly3Used
          || (!allInTbA && metaA.usePly2HybridPath != optsFast.outCfg.usesPly2HybridPath(hasTbA)));

  // On the TB+NNUE hybrid path (`metaA.usePly2HybridPath == true`), Call 1 already populated
  // `scratch.tbRows` and `scratch.ply2` for `regimeA`. Materialize `scratch.qAFast` directly
  // before Call 2 (`regimeB`) overwrites those scratch buffers (zero extra TB/move-gen/NNUE work).
  bool haveQAFast = false;
  if (needResidualA && metaA.usePly2HybridPath && !metaA.usedSpatial) {
    const StepDiscountTable20 discA =
        StepDiscountTable20::make(regimeA.gamma, regimeA.discountMode);
    for (int i = 0; i < nCells; ++i) {
      const detail::RtCellGeom &u = scratch.cells[i];
      const double rew = REWARD_NORM_TETRIS[u.lc];
      const double dFac = discA.f[u.lc];
      double *qa = scratch.qAFast + static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD;
      if (metaA.inTb[i]) {
        for (int o = 0; o < vpb; ++o) {
          qa[o] = rew + dFac * static_cast<double>(scratch.tbRows[i][o]);
        }
        continue;
      }
      for (int o = 0; o < vpb; ++o) {
        qa[o] = rew;
      }
      for (int n = nLo; n <= nHi; ++n) {
        const bool groundedPiece = metaA.anyTbGroundedForPiece[n];
        for (int kb = 0; kb < K; ++kb) {
          if (((u.bucketMask >> kb) & 1U) == 0U)
            continue;
          const auto &p2 = scratch.ply2[i][n][kb];
          qa[rtValueIndex(n, kb, K)] =
              rew + dFac * (groundedPiece ? p2.bestIfTbGrounded : p2.bestIfAllOut);
        }
      }
    }
    haveQAFast = true;
  }

  detail::RtRegimeScoreMeta metaB;
  detail::scoreRtCellsForRegime(board20, scratch.cells, nCells, K, nLo, nHi, regimeB, optsFast,
                                scratch, scratch.qAlt, metaB);

  if (needResidualA) {
    if (!haveQAFast) {
      detail::RtRegimeScoreMeta metaAFast;
      detail::scoreRtCellsForRegime(board20, scratch.cells, nCells, K, nLo, nHi, regimeA, optsFast,
                                    scratch, scratch.qAFast, metaAFast);
    }
    for (int i = 0; i < nCells; ++i) {
      double *qc = ws.q(i);
      const double *qb = scratch.qAlt + static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD;
      const double *qa = scratch.qAFast + static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD;
      for (int o = 0; o < vpb; ++o) {
        qc[o] = qc[o] + wB * (qb[o] - qa[o]);
      }
    }
  } else {
    for (int i = 0; i < nCells; ++i) {
      double *qc = ws.q(i);
      const double *qb = scratch.qAlt + static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD;
      for (int o = 0; o < vpb; ++o) {
        qc[o] = wA * qc[o] + wB * qb[o];
      }
    }
  }
  const bool allOutBoth =
      !metaA.isGroundedForPiece(nextPieceIdx) && !metaB.isGroundedForPiece(nextPieceIdx);
  return detail::finalizeRtMoveChoice(state, curPieceIdx, nextPieceIdx, K, zeroRt, ws,
                                      scratch.cells, metaA.inTb, metaB.inTb, allOutBoth,
                                      (metaA.anyPly3Used || metaB.anyPly3Used), opts, bc,
                                      (metaA.anyInTbOverall || metaB.anyInTbOverall));
}

namespace detail {

// Converts stationary (SRNNV001), horizon-normalized (SRNNF001), or raw-point finite-horizon
// (SRNNF002) NNUE values into finite-horizon NES points at line counts [baseLines .. baseLines +
// 12] (covering all 3 plies of a single move) via O(1) precomputed lookup tables populated once
// per move in init().
template <typename FhTbType> struct FhRuntimeNnScaler {
  static constexpr int MAX_HORIZON_OFFSETS = 13; // 3 plies * max 4 lines/ply + 1
  // Normalized-unit 3-ply prescreen slack matching stationary 1.8 / ~6.64 (~27% of E[V(0, L)]).
  static constexpr double FH_NORM_3PLY_PRESCREEN_SLACK = 0.27;

  const FhTbType *fhTb = nullptr;
  const FhTbType *terminalTb = nullptr;
  // Divisor mapping NNUE output units to fraction of empty-board value (SRNNF001 / SRNNV001):
  //   1.0 for finite-horizon nets (SRNNF001 / SRNNF002),
  //   E[V_stat(0, full)] for stationary SRNNV001 nets (in normalized Tetris-equivalents).
  double nnUnitScale = 0.0;
  double clampedMargin = 0.0;
  bool finiteMargin = true;
  bool useHorizonFeatures = false;
  bool isRawPoints = false;
  int baseLines = 0;
  int terminalLines = FH_DEFAULT_TERMINAL_LINES;
  int effectiveTerminalLines = FH_DEFAULT_TERMINAL_LINES;
  double termHandoffMax = 0.0;
  double scalePts_[MAX_HORIZON_OFFSETS] = {};
  double emptyPts_[MAX_HORIZON_OFFSETS] = {};
  double theoMax_[MAX_HORIZON_OFFSETS] = {};
  double groundedCap_[MAX_HORIZON_OFFSETS] = {};
  float horizon_[MAX_HORIZON_OFFSETS][NN_HORIZON_DIM] = {};

  void init(const FhTbType *tb, const FhTbType *termTb, const TinyDasNet *nn, int K,
            RngMode rngMode, double statEmpty, double outMargin, int curLines) {
    fhTb = tb;
    terminalTb = (termTb != nullptr && termTb->isLoaded()) ? termTb : nullptr;
    useHorizonFeatures = (nn != nullptr && nn->isLoaded() && nn->isFiniteHorizon());
    isRawPoints = (nn != nullptr && nn->isLoaded() && nn->isFhRawPoints);
    if (useHorizonFeatures) {
      nnUnitScale = 1.0;
    } else {
      nnUnitScale = (std::isfinite(statEmpty) && statEmpty > 0.0) ? statEmpty : 0.0;
      if (nnUnitScale <= 0.0 && nn != nullptr && nnSupportsDasBuckets(*nn, K)) {
        nnUnitScale = evalNnEmptyBoardExpectedRt(*nn, K, rngMode);
      }
    }
    finiteMargin = std::isfinite(outMargin);
    clampedMargin = finiteMargin ? std::max(0.0, outMargin) : 0.0;
    baseLines = curLines;
    terminalLines =
        (tb != nullptr && tb->isLoaded()) ? tb->terminalLines() : FH_DEFAULT_TERMINAL_LINES;
    effectiveTerminalLines = (terminalTb != nullptr) ? terminalTb->terminalLines() : terminalLines;
    termHandoffMax = fhTerminalHandoffMax(terminalTb, terminalLines);

    const double mFrac =
        (nnUnitScale > 0.0) ? std::clamp(1.0 - (clampedMargin / nnUnitScale), 0.5, 1.0) : 1.0;
    for (int d = 0; d < MAX_HORIZON_OFFSETS; ++d) {
      scalePts_[d] = 0.0;
      emptyPts_[d] = 0.0;
      theoMax_[d] = 0.0;
      groundedCap_[d] = 0.0;
      for (int h = 0; h < NN_HORIZON_DIM; ++h) {
        horizon_[d][h] = 0.0f;
      }
      const int l = curLines + d;
      if (l < 0 || nnUnitScale <= 0.0) {
        continue;
      }
      if (l >= terminalLines) {
        if (terminalTb != nullptr && terminalTb->hasLineCount(l)) {
          const double termEmpty = terminalTb->emptyBoardValueAt(l);
          const double tMax = fhTheoreticalMaxScore(l, terminalTb->terminalLines(), 0.0);
          theoMax_[d] = tMax;
          if (useHorizonFeatures) {
            fillFhHorizonFeaturesWithTheoMax(l, terminalTb->terminalLines(), tMax, horizon_[d]);
          }
          const double effEmpty = (termEmpty > 0.0 && std::isfinite(termEmpty))
                                      ? termEmpty
                                      : (FH_FALLBACK_SCORING_EFFICIENCY * tMax);
          emptyPts_[d] = effEmpty;
          if (isRawPoints) {
            scalePts_[d] = FH_POINT_UNIT;
            groundedCap_[d] = std::max(0.0, std::min(terminalTb->maxValueBoundAt(l), tMax)
                                                - clampedMargin * FH_POINT_UNIT);
          } else {
            if (termEmpty > 0.0 && std::isfinite(termEmpty)) {
              scalePts_[d] = termEmpty / nnUnitScale;
            }
            groundedCap_[d] = std::min(terminalTb->maxValueBoundAt(l), tMax) * mFrac;
          }
        }
        continue;
      }
      const double tMax = fhTheoreticalMaxScore(l, terminalLines, termHandoffMax);
      theoMax_[d] = tMax;
      if (useHorizonFeatures) {
        const double hTheoMax =
            (termHandoffMax == 0.0) ? tMax : fhTheoreticalMaxScore(l, terminalLines, 0.0);
        fillFhHorizonFeaturesWithTheoMax(l, terminalLines, hTheoMax, horizon_[d]);
      }
      double emptyL = (fhTb != nullptr && fhTb->hasLineCount(l)) ? fhTb->emptyBoardValueAt(l)
                                                                 : MISSING_BOARD_VALUE;
      if (!(emptyL > 0.0) || !std::isfinite(emptyL)) {
        emptyL = FH_FALLBACK_SCORING_EFFICIENCY * tMax;
      }
      emptyPts_[d] = emptyL;
      if (isRawPoints) {
        scalePts_[d] = FH_POINT_UNIT;
        groundedCap_[d] = std::max(0.0, tMax - clampedMargin * FH_POINT_UNIT);
      } else {
        scalePts_[d] = emptyL / nnUnitScale;
        groundedCap_[d] = tMax * mFrac;
      }
    }
  }

  int offsetIdx(int lines) const noexcept {
    const int d = lines - baseLines;
    return (d >= 0 && d < MAX_HORIZON_OFFSETS) ? d : -1;
  }

  const float *horizonAt(int lines) const noexcept {
    if (!useHorizonFeatures) {
      return nullptr;
    }
    const int d = offsetIdx(lines);
    return (d >= 0) ? horizon_[d] : nullptr;
  }

  bool isPastHorizon(int lines) const noexcept {
    if (lines >= effectiveTerminalLines) {
      return true;
    }
    return (lines >= terminalLines) && (terminalTb == nullptr || !terminalTb->hasLineCount(lines));
  }

  double toPtsAllOut(int lines, double evNn) const noexcept {
    if (!(evNn > 0.0) || !std::isfinite(evNn)) {
      return 0.0;
    }
    const int d = offsetIdx(lines);
    if (d < 0 || !(scalePts_[d] > 0.0)) {
      return 0.0;
    }
    return std::min(theoMax_[d], evNn * scalePts_[d]);
  }

  double toPtsGrounded(int lines, double evNn) const noexcept {
    if (!finiteMargin) {
      return 0.0;
    }
    const double u = evNn - clampedMargin;
    if (!(u > 0.0) || !std::isfinite(u)) {
      return 0.0;
    }
    const int d = offsetIdx(lines);
    if (d < 0 || !(scalePts_[d] > 0.0)) {
      return 0.0;
    }
    return std::min(groundedCap_[d], u * scalePts_[d]);
  }

  double marginPtsAt(int lines) const noexcept {
    const int d = offsetIdx(lines);
    return (d >= 0 && scalePts_[d] > 0.0) ? (clampedMargin * scalePts_[d]) : 0.0;
  }

  double prescreenSlackPts(int lines) const noexcept {
    const int d = offsetIdx(lines);
    if (d < 0 || !(scalePts_[d] > 0.0)) {
      return 0.0;
    }
    if (isRawPoints) {
      return FH_NORM_3PLY_PRESCREEN_SLACK * emptyPts_[d];
    }
    const double slack =
        useHorizonFeatures ? FH_NORM_3PLY_PRESCREEN_SLACK : NN_3PLY_PRESCREEN_SLACK;
    return slack * scalePts_[d];
  }

  // Exact lookup in fhTb (or terminalTb when lines >= terminalLines).
  // Sets `outExactTerminal = true` when lines >= terminalLines and no terminalTb applies (V = 0).
  bool lookupExact(int lines, bool fitsKey, BoardKey key, float *outRow,
                   bool &outExactTerminal) const noexcept {
    outExactTerminal = false;
    if (lines >= terminalLines) {
      if (terminalTb != nullptr && terminalTb->hasLineCount(lines)) {
        return fitsKey && terminalTb->lookupSlice(lines, key, outRow);
      }
      outExactTerminal = true;
      return true;
    }
    return fhTb != nullptr && fitsKey && fhTb->lookupSlice(lines, key, outRow);
  }
};

template <typename FhTbType>
inline double bestReplyNn2PlyFhRt20(const Board20 &b20, int piece, int startBucket, int K,
                                    int curLines, const DasRtMoveTables &tables,
                                    const TinyDasNet &net, const FhRuntimeNnScaler<FhTbType> &sc,
                                    RngMode mode, DasMoveList &pl) noexcept {
  const int repDas = dasBucketRepresentativeCharge(startBucket, K);
  tables.searchMoves(b20, piece, DasStartState::spawn(piece, repDas), pl);
  if (pl.count == 0) {
    return 0.0;
  }
  uint16_t afterRows[BOARD_ROWS];
  double best = -std::numeric_limits<double>::infinity();
  for (int i = 0; i < pl.count; ++i) {
    const DasLockMove &p = pl.data[i];
    const uint8_t lc = applyPlacement20(b20, piece, p.rot, p.x, p.y, afterRows);
    const double rew = fhRewardAtLines18Start(curLines, lc);
    const int nl = curLines + static_cast<int>(lc);
    double cont = 0.0;
    if (!sc.isPastHorizon(nl)) {
      const int kAfter = dasChargeToBucket(p.dasChargeAfter, K);
      const double evStat =
          evalNnNextPieceExpectedRt(net, afterRows, mode, piece, kAfter, K, sc.horizonAt(nl));
      cont = sc.toPtsAllOut(nl, evStat);
    }
    const double val = rew + cont;
    if (val > best) {
      best = val;
    }
  }
  return best;
}

template <typename FhTbType>
inline double
bestReplyNn3PlyTopKFhRt20(const uint16_t after1[BOARD_ROWS], int nextPiece, int startBucket, int K,
                          int curLines, const DasRtMoveTables &tables, const TinyDasNet &net,
                          const FhRuntimeNnScaler<FhTbType> &sc, RngMode mode, int topK) noexcept {
  const Board20 b2 = Board20::fromRows(after1);
  const int repDas = dasBucketRepresentativeCharge(startBucket, K);
  DasMoveList pl2;
  tables.searchMoves(b2, nextPiece, DasStartState::spawn(nextPiece, repDas), pl2);
  if (pl2.count == 0) {
    return 0.0;
  }
  // Intentionally uninitialized POD so we avoid a 14 KB memset on every 3-ply call.
  struct Ply2Cand {
    int idx;
    uint8_t lc;
    uint8_t bucketAfter;
    double score;
    uint16_t rows[BOARD_ROWS];
  };
  Ply2Cand cands[DAS_MAX_LOCK_MOVES];
  for (int i = 0; i < pl2.count; ++i) {
    const DasLockMove &p = pl2.data[i];
    cands[i].idx = i;
    cands[i].lc = applyPlacement20(b2, nextPiece, p.rot, p.x, p.y, cands[i].rows);
    const int k2 = dasChargeToBucket(p.dasChargeAfter, K);
    cands[i].bucketAfter = static_cast<uint8_t>(k2);
    const double rew2 = fhRewardAtLines18Start(curLines, cands[i].lc);
    const int nl2 = curLines + static_cast<int>(cands[i].lc);
    double cont2 = 0.0;
    if (!sc.isPastHorizon(nl2)) {
      const double evStat =
          evalNnNextPieceExpectedRt(net, cands[i].rows, mode, nextPiece, k2, K, sc.horizonAt(nl2));
      cont2 = sc.toPtsAllOut(nl2, evStat);
    }
    cands[i].score = rew2 + cont2;
  }
  const int keep = std::min(pl2.count, std::max(1, topK));
  if (keep < pl2.count) {
    std::partial_sort(cands, cands + keep, cands + pl2.count,
                      [](const Ply2Cand &a, const Ply2Cand &b) {
                        return (a.score != b.score) ? (a.score > b.score) : (a.idx < b.idx);
                      });
  }

  DasMoveList pl3;
  double best2 = -std::numeric_limits<double>::infinity();
  for (int k = 0; k < keep; ++k) {
    const double rew2 = fhRewardAtLines18Start(curLines, cands[k].lc);
    const int nl2 = curLines + static_cast<int>(cands[k].lc);
    if (sc.isPastHorizon(nl2)) {
      if (rew2 > best2) {
        best2 = rew2;
      }
      continue;
    }
    const Board20 bCand = Board20::fromRows(cands[k].rows);
    const int k2 = static_cast<int>(cands[k].bucketAfter);
    double expPly3 = 0.0;
    for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
      const double b3 = bestReplyNn2PlyFhRt20(bCand, p3, k2, K, nl2, tables, net, sc, mode, pl3);
      expPly3 += pieceTransitionProb(mode, nextPiece, p3) * b3;
    }
    const double sc2 = rew2 + expPly3;
    if (sc2 > best2) {
      best2 = sc2;
    }
  }
  return best2;
}

template <typename FhTbType>
inline void
bestReplyHybrid2PlyFhRtMultiBucket20(const Board20 &b20, int nextPiece, uint8_t bucketMask, int K,
                                     int curLines, const DasRtMoveTables &tables,
                                     const TinyDasNet *nn, const FhRuntimeNnScaler<FhTbType> &sc,
                                     RngMode mode, DasMoveList &pl, bool &alreadyGrounded,
                                     Ply2HybridEval20 outByBucket[MAX_DAS_BUCKETS]) noexcept {
  for (int kb = 0; kb < K; ++kb) {
    outByBucket[kb] = Ply2HybridEval20{};
  }
  if (nextPiece < 0 || nextPiece >= NUM_PIECES || !isValidDasBucketCount(K) || bucketMask == 0U) {
    return;
  }

  const bool hasNn = (nn != nullptr && nnSupportsDasBuckets(*nn, K) && sc.nnUnitScale > 0.0);
  const double tieEps = 1e-9; // NES-point tie epsilon (~1e-9 pts)
  const bool multiBucket = (bucketMask & (bucketMask - 1U)) != 0U;

  // Intentionally uninitialized POD so single-bucket calls skip a 20 KB stack memset.
  struct CachedPly2Cell {
    uint8_t lc;
    uint8_t hitTb;
    uint8_t nnFilledMask;
    double qTb[MAX_DAS_BUCKETS];
    double qGroundedNn[MAX_DAS_BUCKETS];
    double qAllOutNn[MAX_DAS_BUCKETS];
  };
  int16_t slotOf[rt_detail::LockMoveTable::TOTAL];
  if (multiBucket) {
    std::fill(std::begin(slotOf), std::end(slotOf), static_cast<int16_t>(-1));
  }
  CachedPly2Cell cache[DAS_MAX_LOCK_MOVES];
  int numCached = 0;

  uint16_t after2[BOARD_ROWS];
  float tbRow[MAX_RT_VALUES_PER_BOARD];

  for (int kb = K - 1; kb >= 0; --kb) {
    if (((bucketMask >> kb) & 1U) == 0U) {
      continue;
    }
    Ply2HybridEval20 &res = outByBucket[kb];
    const int repDas = dasBucketRepresentativeCharge(kb, K);
    tables.searchMoves(b20, nextPiece, DasStartState::spawn(nextPiece, repDas), pl);
    if (pl.count == 0) {
      continue;
    }
    res.hasMove = true;
    const bool needOutNn = hasNn && (!alreadyGrounded || sc.finiteMargin);

    double bestGrounded = -std::numeric_limits<double>::infinity();
    double bestAllOut = -std::numeric_limits<double>::infinity();
    double bestTbOnly = -std::numeric_limits<double>::infinity();
    bool bestGroundedTb = false;
    CompactPlacement bestGroundedMove{};
    CompactPlacement bestAllOutMove{};
    uint8_t bestGroundedLc = 0;
    uint8_t bestAllOutLc = 0;

    for (int i = 0; i < pl.count; ++i) {
      const DasLockMove &p = pl.data[i];
      const CompactPlacement cp{p.x, p.y, p.rot, '-'};
      const int k2 = dasChargeToBucket(p.dasChargeAfter, K);

      uint8_t lc2 = 0;
      bool hitTb = false;
      double qGrounded = 0.0;
      double qAllOut = 0.0;

      const int cellIdx = multiBucket ? rt_detail::LockMoveTable::cellIndex(p.rot, p.x, p.y) : -1;
      int16_t slot = (multiBucket && cellIdx >= 0) ? slotOf[cellIdx] : -1;
      if (slot >= 0) {
        CachedPly2Cell &ce = cache[slot];
        lc2 = ce.lc;
        hitTb = (ce.hitTb != 0U);
        if (hitTb) {
          qGrounded = ce.qTb[k2];
          qAllOut = qGrounded;
        } else {
          const double rew2 = fhRewardAtLines18Start(curLines, lc2);
          const int nl2 = curLines + static_cast<int>(lc2);
          qGrounded = rew2;
          qAllOut = rew2;
          if (needOutNn) {
            if (((ce.nnFilledMask >> k2) & 1U) == 0U) {
              applyPlacement20(b20, nextPiece, p.rot, p.x, p.y, after2);
              const double evStat =
                  evalNnNextPieceExpectedRt(*nn, after2, mode, nextPiece, k2, K, sc.horizonAt(nl2));
              ce.qAllOutNn[k2] = rew2 + sc.toPtsAllOut(nl2, evStat);
              ce.qGroundedNn[k2] = rew2 + sc.toPtsGrounded(nl2, evStat);
              ce.nnFilledMask = static_cast<uint8_t>(ce.nnFilledMask | (1U << k2));
            }
            qAllOut = ce.qAllOutNn[k2];
            qGrounded = ce.qGroundedNn[k2];
          }
        }
      } else {
        lc2 = applyPlacement20(b20, nextPiece, p.rot, p.x, p.y, after2);
        const double rew2 = fhRewardAtLines18Start(curLines, lc2);
        const int nl2 = curLines + static_cast<int>(lc2);
        const int sr =
            (lc2 == 0)
                ? std::max(0, std::min(static_cast<int>(b20.topNonEmptyRow), static_cast<int>(p.y)))
                : 0;
        BoardKey key2{};
        const bool fits2 = encodeBoardKey(after2, key2, sr);
        qGrounded = rew2;
        qAllOut = rew2;

        bool exactTerm2 = false;
        if (sc.lookupExact(nl2, fits2, key2, tbRow, exactTerm2)) {
          hitTb = true;
          if (multiBucket && cellIdx >= 0 && numCached < DAS_MAX_LOCK_MOVES) {
            slot = static_cast<int16_t>(numCached++);
            slotOf[cellIdx] = slot;
            CachedPly2Cell &ce = cache[slot];
            ce.lc = lc2;
            ce.hitTb = 1;
            ce.nnFilledMask = 0;
            for (int kb2 = 0; kb2 < K; ++kb2) {
              double ev = 0.0;
              if (!exactTerm2) {
                for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
                  ev += pieceTransitionProb(mode, nextPiece, p3)
                        * static_cast<double>(tbRow[rtValueIndex(p3, kb2, K)]);
                }
              }
              ce.qTb[kb2] = rew2 + ev;
            }
            qGrounded = ce.qTb[k2];
            qAllOut = qGrounded;
          } else {
            double evTb = 0.0;
            if (!exactTerm2) {
              for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
                evTb += pieceTransitionProb(mode, nextPiece, p3)
                        * static_cast<double>(tbRow[rtValueIndex(p3, k2, K)]);
              }
            }
            qGrounded = rew2 + evTb;
            qAllOut = qGrounded;
          }
        } else {
          if (needOutNn) {
            const double evStat =
                evalNnNextPieceExpectedRt(*nn, after2, mode, nextPiece, k2, K, sc.horizonAt(nl2));
            qAllOut = rew2 + sc.toPtsAllOut(nl2, evStat);
            qGrounded = rew2 + sc.toPtsGrounded(nl2, evStat);
          }
          if (multiBucket && cellIdx >= 0 && numCached < DAS_MAX_LOCK_MOVES) {
            slot = static_cast<int16_t>(numCached++);
            slotOf[cellIdx] = slot;
            CachedPly2Cell &ce = cache[slot];
            ce.lc = lc2;
            ce.hitTb = 0;
            ce.nnFilledMask = 0;
            if (needOutNn) {
              ce.nnFilledMask = static_cast<uint8_t>(1U << k2);
              ce.qAllOutNn[k2] = qAllOut;
              ce.qGroundedNn[k2] = qGrounded;
            }
          }
        }
      }

      if (hitTb) {
        res.anyInTb = true;
        if (qGrounded > bestTbOnly) {
          bestTbOnly = qGrounded;
        }
      }
      if (i == 0 || qGrounded > bestGrounded + tieEps) {
        bestGrounded = qGrounded;
        bestGroundedTb = hitTb;
        bestGroundedMove = cp;
        bestGroundedLc = lc2;
      } else if (std::abs(qGrounded - bestGrounded) <= tieEps && hitTb && !bestGroundedTb) {
        bestGrounded = qGrounded;
        bestGroundedTb = true;
        bestGroundedMove = cp;
        bestGroundedLc = lc2;
      }
      if (i == 0 || qAllOut > bestAllOut + tieEps) {
        bestAllOut = qAllOut;
        bestAllOutMove = cp;
        bestAllOutLc = lc2;
      }
    }

    res.bestIfTbGrounded = bestGrounded;
    res.bestIfAllOut = bestAllOut;
    res.bestTbOnly = bestTbOnly;
    res.bestGroundedFromTb = bestGroundedTb;
    res.bestGroundedMove = bestGroundedMove;
    res.bestAllOutMove = bestAllOutMove;
    res.bestGroundedLc = bestGroundedLc;
    res.bestAllOutLc = bestAllOutLc;
    if (res.anyInTb) {
      alreadyGrounded = true;
    }
  }
}

} // namespace detail

// Finite-horizon V_RT(b', n, d', L') move selector in exact undiscounted NES points.
//   - At `curLines = state.lines`, scores each reachable lock cell `i` at `L' = curLines + lc`
//     using exact NES points `fhRewardAtLines18Start(curLines, lc)` + `fhTb->lookupSlice(L', ...)`
//     (or exact `0.0` continuation when `L' >= fhTb->terminalLines()` and no `terminalTb` applies).
//   - For out-of-TB cells, supports both horizon-normalized SRNNF001 nets (passes featureVersion=2
//     horizon slots [269..271], multiplies normalized V/E[V(0,L')] by E[V(0,L')], applies
//     `opts.outMargin` in normalized units, ignores `statEmptyVal`) and stationary SRNNV001 nets
//     (scales by E[V(0,L')] / statEmptyVal, applies `opts.outMargin` in stationary Tetris units),
//     across 1-ply, 2-ply `OUT -> TB2 / NN`, and selective 3-ply Top-K re-entry.
//   - Note: exact terminal clears (`L' >= terminalLines` with no `terminalTb`) count as grounded
//     and exact (`chosenInTb = true`) since their continuation is known exact 0.0.
template <typename FhTbType>
inline TbNnPrecomputeResult
chooseTbNnFhRtMove(const GameState &state, int curPieceIdx, int nextPieceIdx, const FhTbType *fhTb,
                   const TinyDasNet *nn, double statEmptyVal, const DasRtMoveTables &tables,
                   RtDecisionWorkspace &ws, const TbNnPrecomputeOptions &opts,
                   const BackendContexts &bc, const FhTbType *terminalTb = nullptr,
                   const SpatialNet20 *spatialNet = nullptr) {
  TbNnPrecomputeResult res{};
  const bool hasFhTb = (fhTb != nullptr && fhTb->isLoaded());
  const bool standaloneSpatial = !hasFhTb
                                 && spatialNet != nullptr
                                 && spatialNet->isLoaded()
                                 && spatialNet->isFiniteHorizon()
                                 && spatialNet->supportsDasK2()
                                 && terminalTb == nullptr;
  if (curPieceIdx < 0
      || curPieceIdx >= NUM_PIECES
      || nextPieceIdx < 0
      || nextPieceIdx >= NUM_PIECES
      || opts.dasCharge < 0
      || (!hasFhTb && !standaloneSpatial)) {
    return res;
  }
  const int curLines = state.lines;
  if (hasFhTb) {
    if (!fhTb->hasLineCount(curLines)) {
      return res;
    }
  } else {
    if (curLines < spatialNet->minLines() || curLines >= spatialNet->terminalLines()) {
      return res;
    }
  }
  const int K = hasFhTb ? fhTb->numDasBuckets() : 2;
  if (!isValidDasBucketCount(K)) {
    return res;
  }
  if (hasFhTb && terminalTb != nullptr && terminalTb->isLoaded()) {
    if (terminalTb->numDasBuckets() != K || terminalTb->rngMode() != fhTb->rngMode()) {
      return res;
    }
  }
  const int startDas = std::clamp(opts.dasCharge, 0, DAS_CHARGE_MAX);
  const Board20 board20 = gameStateToBoard20(state);
  const bool zeroRt = (opts.reactionTime <= 0);

  ws.search(tables, board20, curPieceIdx, &startDas, 1, /*forceZeroRt=*/zeroRt);
  const int nCells = ws.numCells();
  if (nCells == 0 || nCells > DAS_MAX_LOCK_MOVES) {
    return res;
  }

  detail::RtEvalScratch &scratch = ws.getOrCreateAuxScratch<detail::RtEvalScratch>();
  detail::buildRtCellGeom(board20, curPieceIdx, K, zeroRt, ws, scratch.cells);

  detail::FhRuntimeNnScaler<FhTbType> sc;
  if (hasFhTb) {
    sc.init(fhTb, terminalTb, nn, K, opts.rngMode, statEmptyVal, opts.outMargin, curLines);
  }
  const bool hasNn =
      hasFhTb && (nn != nullptr && nnSupportsDasBuckets(*nn, K) && sc.nnUnitScale > 0.0);
  const int vpb = NUM_PIECES * K;
  const int nLo = zeroRt ? nextPieceIdx : 0;
  const int nHi = zeroRt ? nextPieceIdx : (NUM_PIECES - 1);

  detail::RtRegimeScoreMeta meta;
  std::fill_n(meta.inTb, nCells, false);
  bool exactTerminalCell[DAS_MAX_LOCK_MOVES];
  std::fill_n(exactTerminalCell, nCells, false);

  double bestInTbForPiece[NUM_PIECES];
  for (int n = 0; n < NUM_PIECES; ++n) {
    bestInTbForPiece[n] = -std::numeric_limits<double>::infinity();
  }

  if (hasFhTb) {
    for (int i = 0; i < nCells; ++i) {
      const detail::RtCellGeom &u = scratch.cells[i];
      const int nl = curLines + static_cast<int>(u.lc);
      bool exactTerm = false;
      if (sc.lookupExact(nl, u.fitsKey, u.afterKey, scratch.tbRows[i], exactTerm)) {
        meta.inTb[i] = true;
        exactTerminalCell[i] = exactTerm;
        meta.anyInTbOverall = true;
        const double rew = fhRewardAtLines18Start(curLines, u.lc);
        for (int n = nLo; n <= nHi; ++n) {
          for (int kb = 0; kb < K; ++kb) {
            if (((u.bucketMask >> kb) & 1U) == 0U)
              continue;
            const double cont =
                exactTerm ? 0.0 : static_cast<double>(scratch.tbRows[i][rtValueIndex(n, kb, K)]);
            const double q = rew + cont;
            if (q > bestInTbForPiece[n]) {
              bestInTbForPiece[n] = q;
            }
          }
        }
      }
    }
  }

  meta.usePly2HybridPath = hasFhTb && opts.outCfg.usesPly2HybridPath(/*hasTb=*/true);
  const bool isHighRisk = opts.outCfg.isPly3HighRisk(board20);
  const bool needSelectivePly3 = meta.usePly2HybridPath && opts.outCfg.ply >= 3 && hasNn;
  const bool needRiskPrescreen = needSelectivePly3 && isHighRisk && sc.finiteMargin;

  double bestTbGroundedForPiece[NUM_PIECES];
  double bestAllOutForPiece[NUM_PIECES];
  for (int n = 0; n < NUM_PIECES; ++n) {
    meta.anyTbGroundedForPiece[n] = meta.anyInTbOverall;
    bestTbGroundedForPiece[n] = bestInTbForPiece[n];
    bestAllOutForPiece[n] = -std::numeric_limits<double>::infinity();
  }

  if (meta.usePly2HybridPath) {
    DasMoveList pl2;
    for (int i = 0; i < nCells; ++i) {
      if (meta.inTb[i]) {
        continue;
      }
      const detail::RtCellGeom &u = scratch.cells[i];
      const double rew = fhRewardAtLines18Start(curLines, u.lc);
      const int nl = curLines + static_cast<int>(u.lc);
      const Board20 bAfter = Board20::fromRows(u.afterRows);
      for (int n = nLo; n <= nHi; ++n) {
        detail::bestReplyHybrid2PlyFhRtMultiBucket20(
            bAfter, n, u.bucketMask, K, nl, tables, nn, sc, opts.rngMode, pl2,
            meta.anyTbGroundedForPiece[n], scratch.ply2[i][n]);
        for (int kb = 0; kb < K; ++kb) {
          if (((u.bucketMask >> kb) & 1U) == 0U)
            continue;
          const auto &p2 = scratch.ply2[i][n][kb];
          if (p2.anyInTb && needRiskPrescreen) {
            const double tbOnlyQ = rew + p2.bestTbOnly;
            if (tbOnlyQ > bestTbGroundedForPiece[n]) {
              bestTbGroundedForPiece[n] = tbOnlyQ;
            }
          }
          if (needSelectivePly3) {
            const double aoQ = rew + p2.bestIfAllOut;
            if (aoQ > bestAllOutForPiece[n]) {
              bestAllOutForPiece[n] = aoQ;
            }
          }
        }
      }
    }
  }

  // Whole-turn batched SpatialNet20 trigger: stays strictly off when every next piece n is
  // TB-grounded (keeping grounded turns bit-identical on the primary FH NNUE at mFh), and fires
  // whenever any next piece n lacks TB grounding (`exists n !anyTbGroundedForPiece[n]`).
  bool triggerSpatial = standaloneSpatial;
  if (!triggerSpatial
      && hasFhTb
      && spatialNet != nullptr
      && spatialNet->isLoaded()
      && spatialNet->isFiniteHorizon()
      && spatialNet->supportsDasK2()
      && K == 2
      && terminalTb == nullptr
      && curLines >= spatialNet->minLines()
      && spatialNet->terminalLines() == fhTb->terminalLines()) {
    for (int n = nLo; n <= nHi; ++n) {
      if (!meta.anyTbGroundedForPiece[n]) {
        triggerSpatial = true;
        break;
      }
    }
  }

  if (triggerSpatial) {
    if (!scratch.spatial) {
      scratch.spatial = std::make_unique<detail::SpatialEvalScratch>();
    }
    detail::SpatialEvalScratch &sp = *scratch.spatial;
    const int termL = hasFhTb ? fhTb->terminalLines() : spatialNet->terminalLines();
    const double termHandoffMax = fhTerminalHandoffMax(terminalTb, termL);
    const double spScale = spatialNet->valueScale();
    const double spMarginPts = (std::isfinite(opts.spatialMarginFh) && opts.spatialMarginFh > 0.0)
                                   ? (opts.spatialMarginFh * spScale)
                                   : 0.0;
    auto spatialValToPts = [&](float rawUnits, int nl, bool applyMargin) noexcept -> double {
      if (nl >= termL && terminalTb == nullptr) {
        return 0.0;
      }
      const double cap = fhTheoreticalMaxScore(nl, termL, termHandoffMax);
      const double rawPts =
          std::isfinite(rawUnits) ? (static_cast<double>(rawUnits) * spScale) : 0.0;
      const double adj = applyMargin ? (rawPts - spMarginPts) : rawPts;
      return std::clamp(adj, 0.0, cap);
    };

    // Populate in-TB cells first (exact TB values) and initialize out-of-TB cells to rew.
    for (int i = 0; i < nCells; ++i) {
      const detail::RtCellGeom &u = scratch.cells[i];
      const double rew = fhRewardAtLines18Start(curLines, u.lc);
      double *qc = ws.q(i);
      for (int o = 0; o < vpb; ++o) {
        qc[o] = rew;
      }
      if (meta.inTb[i] && !exactTerminalCell[i]) {
        for (int o = 0; o < vpb; ++o) {
          qc[o] = rew + static_cast<double>(scratch.tbRows[i][o]);
        }
      }
    }

    // Pass 1: if 1-ply (spatialK1 == 0) or k1-pruned 2-ply (spatialK1 > 0), score all unique
    // out-of-TB ply-1 cells in a single batched forward pass.
    if (opts.spatialK1 >= 0) {
      sp.resetBatch();
      sp.cellToSlot.assign(static_cast<size_t>(nCells), -1);
      for (int i = 0; i < nCells; ++i) {
        if (meta.inTb[i] || exactTerminalCell[i]) {
          continue;
        }
        const detail::RtCellGeom &u = scratch.cells[i];
        const int nl = curLines + static_cast<int>(u.lc);
        if (nl >= termL && terminalTb == nullptr) {
          continue;
        }
        sp.cellToSlot[static_cast<size_t>(i)] = sp.internLeaf(u.afterRows, nl);
      }
      const int nOut1 = static_cast<int>(sp.batchNls.size());
      if (nOut1 > 0) {
        sp.batchOut.resize(static_cast<size_t>(nOut1) * static_cast<size_t>(vpb));
        spatialNet->evalBatch(sp.batchRows.data(), sp.batchNls.data(), nOut1, sp.batchOut.data(),
                              sp.netScratch);
      }
      for (int i = 0; i < nCells; ++i) {
        if (meta.inTb[i]) {
          continue;
        }
        const int slot = sp.cellToSlot[static_cast<size_t>(i)];
        if (slot < 0) {
          continue;
        }
        const detail::RtCellGeom &u = scratch.cells[i];
        const double rew = fhRewardAtLines18Start(curLines, u.lc);
        const int nl = curLines + static_cast<int>(u.lc);
        const uint8_t spawnMask = sp.leafCanSpawnMask[static_cast<size_t>(slot)];
        const float *outRow =
            sp.batchOut.data() + static_cast<size_t>(slot) * static_cast<size_t>(vpb);
        double *qc = ws.q(i);
        for (int n = nLo; n <= nHi; ++n) {
          const bool canSpawn = ((spawnMask >> n) & 1U) != 0U;
          const bool applyMargin = meta.anyTbGroundedForPiece[n];
          for (int kb = 0; kb < K; ++kb) {
            if (((u.bucketMask >> kb) & 1U) == 0U) {
              continue;
            }
            const int o = rtValueIndex(n, kb, K);
            double cont = canSpawn ? spatialValToPts(outRow[o], nl, applyMargin) : 0.0;
            if (meta.usePly2HybridPath && scratch.ply2[i][n][kb].anyInTb) {
              cont = std::max(cont, scratch.ply2[i][n][kb].bestTbOnly);
            }
            qc[o] = rew + cont;
          }
        }
      }
    }

    // Pass 2 (optional): 2-ply batched spatial lookahead (k1-pruned when spatialK1 > 0, or
    // unpruned when spatialK1 < 0) collecting and deduplicating all unique out-of-TB ply-2 leaves
    // across all expanded (i, n, kb) pairs into a single batched evalBatch call.
    // Note: under k1-pruned 2-ply, unexpanded cells retain their calibrated Pass-1 1-ply spatial Q
    // (never writing -1e15 sentinels that would corrupt RT phantom averages across n in 0..6).
    if (opts.spatialK1 != 0) {
      sp.expanded.clear();
      if (opts.spatialK1 < 0) {
        for (int i = 0; i < nCells; ++i) {
          if (meta.inTb[i] || exactTerminalCell[i]) {
            continue;
          }
          const detail::RtCellGeom &u = scratch.cells[i];
          const int nl = curLines + static_cast<int>(u.lc);
          if (nl >= termL && terminalTb == nullptr) {
            continue;
          }
          for (int n = nLo; n <= nHi; ++n) {
            for (int kb = 0; kb < K; ++kb) {
              if (((u.bucketMask >> kb) & 1U) != 0U) {
                sp.expanded.push_back({i, n, kb});
              }
            }
          }
        }
      } else {
        struct Cand {
          double q1;
          int cellIdx;
        };
        Cand cands[DAS_MAX_LOCK_MOVES];
        for (int n = nLo; n <= nHi; ++n) {
          for (int kb = 0; kb < K; ++kb) {
            int cnt = 0;
            const int o = rtValueIndex(n, kb, K);
            for (int i = 0; i < nCells; ++i) {
              if (meta.inTb[i] || exactTerminalCell[i]) {
                continue;
              }
              const detail::RtCellGeom &u = scratch.cells[i];
              if (((u.bucketMask >> kb) & 1U) == 0U) {
                continue;
              }
              const int nl = curLines + static_cast<int>(u.lc);
              if (nl >= termL && terminalTb == nullptr) {
                continue;
              }
              cands[cnt++] = {ws.q(i)[o], i};
            }
            const int keep = std::min(cnt, opts.spatialK1);
            auto cmpCand = [](const Cand &a, const Cand &b) noexcept {
              return (a.q1 != b.q1) ? (a.q1 > b.q1) : (a.cellIdx < b.cellIdx);
            };
            if (keep < cnt) {
              std::partial_sort(cands, cands + keep, cands + cnt, cmpCand);
            } else {
              std::sort(cands, cands + cnt, cmpCand);
            }
            for (int c = 0; c < keep; ++c) {
              sp.expanded.push_back({cands[c].cellIdx, n, kb});
            }
          }
        }
      }

      if (!sp.expanded.empty()) {
        sp.resetBatch();
        sp.expBestQ.assign(sp.expanded.size(), -std::numeric_limits<double>::infinity());
        sp.expHasMove.assign(sp.expanded.size(), 0U);
        DasMoveList pl2;
        uint16_t after2[BOARD_ROWS];
        float tbRow2[MAX_RT_VALUES_PER_BOARD];

        for (size_t ei = 0; ei < sp.expanded.size(); ++ei) {
          const auto &ek = sp.expanded[ei];
          const detail::RtCellGeom &u = scratch.cells[ek.cellIdx];
          const int nl = curLines + static_cast<int>(u.lc);
          const Board20 bAfter = Board20::fromRows(u.afterRows);
          const int repDas = dasBucketRepresentativeCharge(ek.kb, K);
          tables.searchMoves(bAfter, ek.nextPiece, DasStartState::spawn(ek.nextPiece, repDas), pl2);
          if (pl2.count == 0) {
            continue;
          }
          sp.expHasMove[ei] = 1U;
          const bool applyMargin = meta.anyTbGroundedForPiece[ek.nextPiece];
          for (int mi = 0; mi < pl2.count; ++mi) {
            const DasLockMove &m = pl2.data[mi];
            const uint8_t lc2 = applyPlacement20(bAfter, ek.nextPiece, m.rot, m.x, m.y, after2);
            const double rew2 = fhRewardAtLines18Start(nl, lc2);
            const int nl2 = nl + static_cast<int>(lc2);
            const int k2 = dasChargeToBucket(m.dasChargeAfter, K);
            const int sr = (lc2 == 0)
                               ? std::max(0, std::min(static_cast<int>(bAfter.topNonEmptyRow),
                                                      static_cast<int>(m.y)))
                               : 0;
            BoardKey key2{};
            const bool fits2 = encodeBoardKey(after2, key2, sr);
            bool exactTerm2 = false;
            if (hasFhTb && sc.lookupExact(nl2, fits2, key2, tbRow2, exactTerm2)) {
              double evTb = 0.0;
              if (!exactTerm2) {
                for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
                  evTb += pieceTransitionProb(opts.rngMode, ek.nextPiece, p3)
                          * static_cast<double>(tbRow2[rtValueIndex(p3, k2, K)]);
                }
              }
              const double q2 = rew2 + evTb;
              if (q2 > sp.expBestQ[ei]) {
                sp.expBestQ[ei] = q2;
              }
            } else if (nl2 >= termL && terminalTb == nullptr) {
              if (rew2 > sp.expBestQ[ei]) {
                sp.expBestQ[ei] = rew2;
              }
            } else {
              const int leafIdx = sp.internLeaf(after2, nl2);
              if (leafIdx < 0) {
                if (rew2 > sp.expBestQ[ei]) {
                  sp.expBestQ[ei] = rew2;
                }
              } else {
                sp.leafRefs.push_back(
                    {static_cast<int>(ei), leafIdx, ek.nextPiece, k2, nl2, rew2, 1.0, applyMargin});
              }
            }
          }
        }

        const int nLeaf = static_cast<int>(sp.batchNls.size());
        if (nLeaf > 0) {
          sp.batchOut.resize(static_cast<size_t>(nLeaf) * static_cast<size_t>(vpb));
          spatialNet->evalBatch(sp.batchRows.data(), sp.batchNls.data(), nLeaf, sp.batchOut.data(),
                                sp.netScratch);
          for (const auto &ref : sp.leafRefs) {
            const float *leafOut =
                sp.batchOut.data() + static_cast<size_t>(ref.leafIdx) * static_cast<size_t>(vpb);
            const uint8_t spawnMask = sp.leafCanSpawnMask[static_cast<size_t>(ref.leafIdx)];
            double ev3 = 0.0;
            for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
              if (((spawnMask >> p3) & 1U) == 0U) {
                continue;
              }
              ev3 +=
                  pieceTransitionProb(opts.rngMode, ref.nextPiece, p3)
                  * spatialValToPts(leafOut[rtValueIndex(p3, ref.k2, K)], ref.nl2, ref.applyMargin);
            }
            const double q2 = ref.rew2 + ev3;
            if (q2 > sp.expBestQ[static_cast<size_t>(ref.expIdx)]) {
              sp.expBestQ[static_cast<size_t>(ref.expIdx)] = q2;
            }
          }
        }

        for (size_t ei = 0; ei < sp.expanded.size(); ++ei) {
          const auto &ek = sp.expanded[ei];
          const double rew1 = fhRewardAtLines18Start(curLines, scratch.cells[ek.cellIdx].lc);
          double cont2 = (sp.expHasMove[ei] != 0U) ? std::max(0.0, sp.expBestQ[ei]) : 0.0;
          if (meta.usePly2HybridPath && scratch.ply2[ek.cellIdx][ek.nextPiece][ek.kb].anyInTb) {
            cont2 = std::max(cont2, scratch.ply2[ek.cellIdx][ek.nextPiece][ek.kb].bestTbOnly);
          }
          ws.q(ek.cellIdx)[rtValueIndex(ek.nextPiece, ek.kb, K)] = rew1 + cont2;
        }
      }
    }

    return detail::finalizeRtMoveChoice(
        state, curPieceIdx, nextPieceIdx, K, zeroRt, ws, scratch.cells, meta.inTb, nullptr,
        !meta.isGroundedForPiece(nextPieceIdx), /*usedPly3=*/false, opts, bc, meta.anyInTbOverall);
  }

  const double tieEps = 1e-9;
  for (int i = 0; i < nCells; ++i) {
    const detail::RtCellGeom &u = scratch.cells[i];
    const double rew = fhRewardAtLines18Start(curLines, u.lc);
    const int nl = curLines + static_cast<int>(u.lc);
    double *qc = ws.q(i);
    for (int o = 0; o < vpb; ++o) {
      qc[o] = rew;
    }

    if (meta.inTb[i]) {
      if (!exactTerminalCell[i]) {
        for (int o = 0; o < vpb; ++o) {
          qc[o] = rew + static_cast<double>(scratch.tbRows[i][o]);
        }
      }
      continue;
    }

    float nnRtRow[MAX_RT_VALUES_PER_BOARD] = {};
    const bool needNn1 = !meta.usePly2HybridPath
                         && hasNn
                         && opts.outCfg.ply == 1
                         && (!meta.anyInTbOverall || sc.finiteMargin);
    const bool topClear =
        ((u.afterRows[0] | u.afterRows[1] | u.afterRows[2]) & FULL_ROW_MASK) == 0U;
    const Board20 bAfter = (!meta.usePly2HybridPath && hasNn && (!topClear || opts.outCfg.ply >= 2))
                               ? Board20::fromRows(u.afterRows)
                               : Board20::empty();
    if (needNn1) {
      evalNnRtRow(*nn, u.afterRows, K, nnRtRow, sc.horizonAt(nl));
    }
    const double slackPts =
        (needSelectivePly3
         || (!meta.usePly2HybridPath && opts.outCfg.ply >= 3 && meta.anyInTbOverall))
            ? sc.prescreenSlackPts(nl)
            : 0.0;
    const double marginPts = sc.marginPtsAt(nl);

    for (int n = nLo; n <= nHi; ++n) {
      const bool canSpawn1 =
          !needNn1 || topClear || !collides20(bAfter, n, SPAWN_COL, PIECES_20[n].initialY, 0);
      for (int kb = 0; kb < K; ++kb) {
        if (((u.bucketMask >> kb) & 1U) == 0U)
          continue;
        const int o = rtValueIndex(n, kb, K);
        double qVal = rew;
        if (meta.usePly2HybridPath) {
          const auto &p2 = scratch.ply2[i][n][kb];
          const bool groundedPiece = meta.anyTbGroundedForPiece[n];
          qVal = rew + (groundedPiece ? p2.bestIfTbGrounded : p2.bestIfAllOut);
          if (needSelectivePly3 && p2.hasMove) {
            if (!groundedPiece) {
              if (qVal + slackPts >= bestAllOutForPiece[n]) {
                meta.anyPly3Used = true;
                const double est3 = detail::bestReplyNn3PlyTopKFhRt20(
                    u.afterRows, n, kb, K, nl, tables, *nn, sc, opts.rngMode, opts.outCfg.topK);
                qVal = rew + est3;
              }
            } else if (needRiskPrescreen
                       && !p2.bestGroundedFromTb
                       && qVal + slackPts >= bestTbGroundedForPiece[n]) {
              meta.anyPly3Used = true;
              const double est3 = detail::bestReplyNn3PlyTopKFhRt20(
                  u.afterRows, n, kb, K, nl, tables, *nn, sc, opts.rngMode, opts.outCfg.topK);
              double cont = std::max(0.0, est3 - marginPts);
              if (p2.anyInTb && p2.bestTbOnly >= cont - tieEps) {
                cont = p2.bestTbOnly;
              }
              qVal = rew + cont;
            }
          }
        } else if (hasNn && (!meta.anyInTbOverall || sc.finiteMargin)) {
          double cont = 0.0;
          if (opts.outCfg.ply >= 3) {
            DasMoveList pl2Local;
            if (meta.anyInTbOverall) {
              const double est2 = detail::bestReplyNn2PlyFhRt20(bAfter, n, kb, K, nl, tables, *nn,
                                                                sc, opts.rngMode, pl2Local);
              if (rew + std::max(0.0, est2 - marginPts) + slackPts < bestInTbForPiece[n]) {
                cont = std::max(0.0, est2 - marginPts);
              } else {
                meta.anyPly3Used = true;
                const double est3 = detail::bestReplyNn3PlyTopKFhRt20(
                    u.afterRows, n, kb, K, nl, tables, *nn, sc, opts.rngMode, opts.outCfg.topK);
                cont = std::max(0.0, est3 - marginPts);
              }
            } else {
              meta.anyPly3Used = true;
              cont = detail::bestReplyNn3PlyTopKFhRt20(u.afterRows, n, kb, K, nl, tables, *nn, sc,
                                                       opts.rngMode, opts.outCfg.topK);
            }
          } else if (opts.outCfg.ply == 2) {
            DasMoveList pl2Local;
            const double est2 = detail::bestReplyNn2PlyFhRt20(bAfter, n, kb, K, nl, tables, *nn, sc,
                                                              opts.rngMode, pl2Local);
            cont = meta.anyInTbOverall ? std::max(0.0, est2 - marginPts) : est2;
          } else if (canSpawn1) {
            const double evNn = static_cast<double>(nnRtRow[o]);
            cont = meta.anyInTbOverall ? sc.toPtsGrounded(nl, evNn) : sc.toPtsAllOut(nl, evNn);
          }
          qVal = rew + cont;
        }
        qc[o] = qVal;
      }
    }
  }

  return detail::finalizeRtMoveChoice(
      state, curPieceIdx, nextPieceIdx, K, zeroRt, ws, scratch.cells, meta.inTb, nullptr,
      !meta.isGroundedForPiece(nextPieceIdx), meta.anyPly3Used, opts, bc, meta.anyInTbOverall);
}

} // namespace das

#endif // DAS_TABLEBASE_TBNN_PRECOMPUTE_ADAPTER_HPP
