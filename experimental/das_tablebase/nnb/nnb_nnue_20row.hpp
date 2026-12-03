#ifndef DAS_TABLEBASE_NNB_NNUE_20ROW_HPP
#define DAS_TABLEBASE_NNB_NNUE_20ROW_HPP

// No-Next-Box (no mid-air adjustments) hybrid move selector (1-ply + optional 2-ply/3-ply allOut),
// soft-boundary adapter, on-policy distillation sampler, and transitional NNUE shims.
// The unified NNUE format (SRNNV001 / SRNNF001 / SRNNN002 / SRNNNF01), MLP forward pass, and
// multi-task Adam trainer live in ../nnue_20row.hpp.

#include "../core_20row.hpp"
#include "../nnue_20row.hpp"
#include "../tablebase_io_20row.hpp"
#include "nnb_io_20row.hpp"
#include "nnb_solver_20row.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace das::nnb {

// TODO(unification): remove transitional NNB_* feature/version aliases once NNB callers use
// das::NN_* directly.
using das::NN_NNB_FILE_MAGIC;
inline constexpr uint32_t NNB_FEATURE_VERSION_V2 = NN_FEATURE_VERSION_V2;
inline constexpr uint32_t NNB_FEATURE_VERSION_V3 = NN_FEATURE_VERSION_V3;
inline constexpr int NNB_INPUT_DIM_V2 = NN_INPUT_DIM_V2;
inline constexpr int NNB_INPUT_DIM_V3 = NN_INPUT_DIM_V3;
inline constexpr int NNB_MAX_INPUT_DIM = NN_MAX_INPUT_DIM;

inline constexpr int NNB_V3_HOLE_WEIGHT_OFF = NN_V3_HOLE_WEIGHT_OFF;
inline constexpr int NNB_V3_COL_BURIAL_OFF = NN_V3_COL_BURIAL_OFF;
inline constexpr int NNB_V3_HW_ROW_MASK_OFF = NN_V3_HW_ROW_MASK_OFF;
inline constexpr int NNB_V3_TRUE_HOLES_OFF = NN_V3_TRUE_HOLES_OFF;
inline constexpr int NNB_V3_OPEN_OVERHANG_OFF = NN_V3_OPEN_OVERHANG_OFF;
inline constexpr int NNB_V3_HOLE_CAP_ROWS_OFF = NN_V3_HOLE_CAP_ROWS_OFF;
inline constexpr int NNB_V3_HOLE_CAP_COUNT_OFF = NN_V3_HOLE_CAP_COUNT_OFF;
inline constexpr int NNB_V3_DIAG_ADJ1_OFF = NN_V3_DIAG_ADJ1_OFF;
inline constexpr int NNB_V3_DIAG_ADJ2_OFF = NN_V3_DIAG_ADJ2_OFF;
inline constexpr int NNB_V3_COL_DIFF_OFF = NN_V3_COL_DIFF_OFF;
inline constexpr int NNB_V3_COL_WELL_OFF = NN_V3_COL_WELL_OFF;
inline constexpr int NNB_V3_FLAT_SPOTS_OFF = NN_V3_FLAT_SPOTS_OFF;
inline constexpr int NNB_V3_LEFT5_EXCESS_OFF = NN_V3_LEFT5_EXCESS_OFF;
inline constexpr int NNB_V3_LEFT5_BLOCKED_OFF = NN_V3_LEFT5_BLOCKED_OFF;
inline constexpr int NNB_V3_LEFTL_EXCESS_OFF = NN_V3_LEFTL_EXCESS_OFF;
inline constexpr int NNB_V3_LEFTL_BLOCKED_OFF = NN_V3_LEFTL_BLOCKED_OFF;
inline constexpr int NNB_V3_RIGHT4_EXCESS_OFF = NN_V3_RIGHT4_EXCESS_OFF;
inline constexpr int NNB_V3_RIGHT4_BLOCKED_OFF = NN_V3_RIGHT4_BLOCKED_OFF;

constexpr bool isValidNnbFeatureVersion(uint32_t fv) noexcept {
  return isValidNnFeatureVersion(fv);
}

constexpr int nnbInputDimForFeatureVersion(uint32_t fv) noexcept {
  return nnInputDimForFeatureVersion(fv);
}

using das::anyPieceHasLegalMove10Hz;

// TODO(unification): remove once NNB callers call das::extractNnFeatures20 directly.
// Extracts 272 (v2) or 335 (v3) normalized floats for L19 (or specified gravity) NNB boards.
inline void extractNnbFeatures20(const uint16_t rows[BOARD_ROWS], uint32_t featureVersion,
                                 float *out, int gravity = GRAVITY_L19) noexcept {
  das::extractNnFeatures20(rows, featureVersion, out, gravity, nullptr);
}

// TODO(unification): remove NnbDasNet shim once NNB tools migrate directly to das::TinyDasNet.
// Thin No-Next-Box derived shim over unified das::TinyDasNet (SRNNN002 / SRNNNF01, outDim == 7).
struct NnbDasNet : public das::TinyDasNet {
  NnbDasNet() noexcept {
    playMode = PlayMode::NoNextBox;
    featureVersion = NN_FEATURE_VERSION_V2;
    trainedLevel = 0U;
    inDim = NN_INPUT_DIM_V2;
    h1 = 128;
    h2 = 64;
    outDim = NUM_PIECES;
    rngMode = RngMode::Uniform;
    isHorizonNormalized = false;
  }

  NnbDasNet(das::TinyDasNet base) noexcept : das::TinyDasNet(std::move(base)) {}

  void initRandom(int hid1, int hid2, int outD, RngMode mode, uint64_t seed,
                  uint32_t featVer = NNB_FEATURE_VERSION_V2, uint8_t level = 0U) {
    das::TinyDasNet::initRandom(hid1, hid2, mode, seed, outD, /*horizonNormalized=*/false, featVer,
                                PlayMode::NoNextBox, level);
  }

  // TODO(unification): remove once NNB callers use das::TinyDasNet::evalNnbAll directly.
  void evalPieceAll(const uint16_t rows[BOARD_ROWS], float out[NUM_PIECES],
                    const float horizon[3] = nullptr) const noexcept {
    das::TinyDasNet::evalNnbAll(rows, out, horizon);
  }

  // TODO(unification): remove once NNB callers use das::TinyDasNet::forwardFeaturesOutput directly.
  float forwardFeaturesSlot(const float *x, int slot) const noexcept {
    return das::TinyDasNet::forwardFeaturesOutput(x, slot);
  }

  NnbDasNet expandV2ToV3(uint8_t targetLevel = 0U) const {
    return NnbDasNet(das::TinyDasNet::expandV2ToV3(targetLevel));
  }

  NnbDasNet scaledOutputCopy(float scale) const {
    return NnbDasNet(das::TinyDasNet::scaledOutputCopy(scale));
  }

  // Strictly loads PlayMode::NoNextBox NNUEs (SRNNN002 / SRNNNF01).
  bool load(const std::string &path, std::string *errOut = nullptr) {
    return das::TinyDasNet::loadForMode(path, PlayMode::NoNextBox, errOut);
  }
};

// Frozen-NNUE Soft-Boundary evaluator for solve20NnbMPI and evaluateSoftBoundaryMcNnb20.
struct NnbSoftBoundaryEval20 {
  static constexpr bool enabled = true;
  const NnbDasNet *net = nullptr;
  double boundaryMargin = 0.6;
  double boundaryScale = 1.0;
  int gravity = GRAVITY_L19;

  double margin() const noexcept { return boundaryMargin; }

  void evalScaledNonNeg(const uint16_t afterRows[BOARD_ROWS],
                        double outVals[NUM_PIECES]) const noexcept {
    for (int i = 0; i < NUM_PIECES; ++i) {
      outVals[i] = 0.0;
    }
    if (net == nullptr
        || !net->isLoaded()
        || net->playMode != PlayMode::NoNextBox
        || net->isHorizonNormalized
        || !std::isfinite(boundaryScale)
        || boundaryScale <= 0.0) {
      return;
    }
    const bool topClear = ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
    if (!topClear && !anyPieceHasLegalMove10Hz(afterRows, gravity)) {
      return;
    }

    float raw[NUM_PIECES];
    net->evalNnbAll(afterRows, raw);
    for (int p = 0; p < NUM_PIECES; ++p) {
      const double pred = boundaryScale * static_cast<double>(raw[p]);
      outVals[p] = (std::isfinite(pred) && pred > 0.0) ? pred : 0.0;
    }
  }
};

// ---------------- Unified Hybrid NNB Move Selector (1-Ply + Optional 2-Ply/3-Ply allOut)
// ----------------

inline constexpr int ALL_OUT_PLY2_ALL_MOVES = MAX_PLACEMENTS;
inline constexpr int MAX_PLY3_BEAM_K1 = 32;
inline constexpr int MAX_PLY3_BEAM_K2 = 32;

struct ScoredNnbMove20 {
  CompactPlacement move{};
  uint8_t linesCleared = 0;
  bool inTb = false;
  bool fitsKey = false;
  BoardKey afterKey{};
  double qGrounded = 0.0;
  double qAllOut = 0.0;
};

struct HybridNnbOptions20 {
  bool gateNonKeyToZero = false;
  const TuckSetupInfo *precomputedTucks = nullptr;
  // Stage-1 2-ply expectimax on allOut turns: 0 = 1-ply only; >0 = expand up to top-K moves
  // (by 1-ply qAllOut). Pass ALL_OUT_PLY2_ALL_MOVES to expand every legal placement.
  int allOutPly2TopK = 0;
  // Stage-2 selective 3-ply beam on double-miss turns (allOut && !ply2HasTbBranch).
  // Requires Stage-1 enabled (allOutPly2TopK > 0) and both > 0; clamped to MAX_PLY3_BEAM_K1/K2.
  int allOutPly3BeamK1 = 0;
  int allOutPly3BeamK2 = 0;
};

struct HybridNnbChoice20 {
  bool hasMove = false;
  bool anyInTb = false;
  bool chosenInTb = false;
  bool allOut = false;
  bool usedPly2 = false;
  // True iff usedPly2 && at least one next-piece branch of Stage 1's winning ply-1 move had a
  // TB-hitting winning ply-2 reply (stays false if Stage 2 subsequently runs).
  bool ply2HasTbBranch = false;
  bool usedPly3 = false;
  // True iff usedPly3 && at least one ply-3 leaf branch of Stage 2's winning ply-1 move had a
  // TB-hitting winning reply.
  bool ply3HasTbBranch = false;
  bool fitsKey = false;
  BoardKey afterKey{};
  CompactPlacement move{};
  uint8_t linesCleared = 0;
  Board20 afterBoard = Board20::empty();
  double chosenScore = 0.0;
};

namespace detail {

inline constexpr double HYBRID_TIE_EPS = 1e-12;
// Penalty for immediate spawn-death in the raw tie-breaker only, ensuring any surviving branch
// (even with negative raw NNUE extrapolation) strictly beats instant top-out on dead stacks.
inline constexpr double SPAWN_DEATH_RAW_PENALTY = -1000.0;

// Invariant read-only search parameters forwarded down the outlined ply-2 / ply-3 call tree.
struct HybridSearchCtx20 {
  StepDiscountTable20 disc;
  const IndexedNnbTablebase *tb;
  const NnbDasNet *nn;
  const HybridNnbOptions20 *opts;
  double clampedMargin;
  int gravity;
  RngMode modelRng;
  bool hasTb;
  bool hasNn;
  bool needKey;
  bool finiteMargin;
};

// Uninitialized POD structs avoid dead prologue stores in bounded stack arrays; use worst() for
// scalar accumulators.
struct PlyCandWinner20 {
  double grounded;
  double nonNeg;
  double raw;
  int idx;
  uint16_t rank;
  bool hitTb;

  static constexpr PlyCandWinner20 worst() noexcept {
    return {-std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity(),
            0,
            0,
            false};
  }
};

struct PlyNonNegCand20 {
  double nonNeg;
  double raw;
  uint16_t idx;
  uint16_t rank;
};

struct PostLockExpectimax20 {
  double expGrounded = 0.0;
  double expNonNeg = 0.0;
  double expRaw = 0.0;
  bool anyBestTb = false;
};

struct Ply2ScreenCand20 {
  double qScreen;
  int idx;
};

inline bool betterPlyGrounded20(const PlyCandWinner20 &cand, const PlyCandWinner20 &cur) noexcept {
  if (cand.grounded > cur.grounded + HYBRID_TIE_EPS) {
    return true;
  }
  if (std::abs(cand.grounded - cur.grounded) <= HYBRID_TIE_EPS) {
    if (cand.hitTb != cur.hitTb) {
      return cand.hitTb;
    }
    if (cand.nonNeg > cur.nonNeg + HYBRID_TIE_EPS) {
      return true;
    }
    if (std::abs(cand.nonNeg - cur.nonNeg) <= HYBRID_TIE_EPS) {
      if (cand.raw > cur.raw + HYBRID_TIE_EPS) {
        return true;
      }
      if (std::abs(cand.raw - cur.raw) <= HYBRID_TIE_EPS && cand.rank < cur.rank) {
        return true;
      }
    }
  }
  return false;
}

inline bool betterPlyNonNeg20(const PlyCandWinner20 &cand, const PlyCandWinner20 &cur) noexcept {
  if (cand.nonNeg > cur.nonNeg + HYBRID_TIE_EPS) {
    return true;
  }
  if (std::abs(cand.nonNeg - cur.nonNeg) <= HYBRID_TIE_EPS) {
    if (cand.raw > cur.raw + HYBRID_TIE_EPS) {
      return true;
    }
    if (std::abs(cand.raw - cur.raw) <= HYBRID_TIE_EPS && cand.rank < cur.rank) {
      return true;
    }
  }
  return false;
}

// Strict weak orderings (exact double comparisons, no epsilon band) for transitive top-K beam
// insertion.
inline bool strictBetterPlyGrounded20(const PlyCandWinner20 &a, const PlyCandWinner20 &b) noexcept {
  if (a.grounded != b.grounded) {
    return a.grounded > b.grounded;
  }
  if (a.hitTb != b.hitTb) {
    return a.hitTb;
  }
  if (a.nonNeg != b.nonNeg) {
    return a.nonNeg > b.nonNeg;
  }
  if (a.raw != b.raw) {
    return a.raw > b.raw;
  }
  return a.rank < b.rank;
}

inline bool strictBetterPlyNonNeg20(const PlyNonNegCand20 &a, const PlyNonNegCand20 &b) noexcept {
  if (a.nonNeg != b.nonNeg) {
    return a.nonNeg > b.nonNeg;
  }
  if (a.raw != b.raw) {
    return a.raw > b.raw;
  }
  return a.rank < b.rank;
}

inline bool strictBetterPly2Screen20(const Ply2ScreenCand20 &a,
                                     const Ply2ScreenCand20 &b) noexcept {
  return (a.qScreen != b.qScreen) ? (a.qScreen > b.qScreen) : (a.idx < b.idx);
}

template <typename T, typename Cmp>
inline void insertTopK20(T *buf, int &count, int maxK, const T &cand, Cmp &&better) noexcept {
  if (maxK <= 0) {
    return;
  }
  if (count == maxK && !better(cand, buf[count - 1])) {
    return;
  }
  int pos = (count < maxK) ? count++ : (maxK - 1);
  while (pos > 0 && better(cand, buf[pos - 1])) {
    buf[pos] = buf[pos - 1];
    --pos;
  }
  buf[pos] = cand;
}

inline void commitPlyChoice20(const Board20 &board, int curPiece, const HybridSearchCtx20 &ctx,
                              const CompactPlacement &winMove, double winScore,
                              HybridNnbChoice20 &choice) noexcept {
  uint16_t afterRows[BOARD_ROWS];
  const uint8_t winLc =
      applyPlacement20(board, curPiece, winMove.rot, winMove.x, winMove.y, afterRows);
  const int winSr = (winLc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                        static_cast<int>(winMove.y)))
                                 : 0;
  BoardKey winKey{};
  const bool winFits = ctx.needKey ? encodeBoardKey(afterRows, winKey, winSr) : false;

  choice.fitsKey = winFits;
  choice.afterKey = winKey;
  choice.move = winMove;
  choice.linesCleared = winLc;
  choice.chosenScore = winScore;
  choice.afterBoard = Board20::fromRows(afterRows);
}

// Evaluates exact 1-ply expectimax continuation of a post-lock board over all 7 next pieces
// weighted by P(n | prevPiece).
// Outlined (noinline) to keep caller stack frames strictly < 4 KB with zero ___chkstk_darwin.
DAS_NN_NOINLINE inline PostLockExpectimax20
evalPostLockExpectimax1Ply(const Board20 &bPost, int prevPiece,
                           const HybridSearchCtx20 &ctx) noexcept {
  PostLockExpectimax20 res{};
  const TuckSetupInfo tucks = computeTuckSetupInfo(bPost);
  PlacementList plNext;
  uint16_t afterNextRows[BOARD_ROWS];

  for (int n = 0; n < NUM_PIECES; ++n) {
    const double wn = pieceTransitionProb(ctx.modelRng, prevPiece, n);
    if (wn <= 0.0) {
      continue;
    }
    findPlacements10Hz(bPost, tucks, n, ctx.gravity, plNext);
    if (plNext.count == 0) {
      res.expRaw += wn * SPAWN_DEATH_RAW_PENALTY;
      continue;
    }

    double bestG = -std::numeric_limits<double>::infinity();
    double bestNN = -std::numeric_limits<double>::infinity();
    double bestR = -std::numeric_limits<double>::infinity();
    bool bestGTb = false;

    for (int j = 0; j < plNext.count; ++j) {
      const CompactPlacement &pNext = plNext.data[j];
      const uint8_t lcNext = applyPlacement20(bPost, n, pNext.rot, pNext.x, pNext.y, afterNextRows);
      const double rewNext = REWARD_NORM_TETRIS[lcNext];
      const double dFacNext = ctx.disc.f[lcNext];
      const int srNext = (lcNext == 0)
                             ? std::max(0, std::min(static_cast<int>(bPost.topNonEmptyRow),
                                                    static_cast<int>(pNext.y)))
                             : 0;

      BoardKey keyNext{};
      const bool skipKey =
          (lcNext == 0 && bPost.numHoles > KEY_MAX_HOLES && pNext.tuckInput == '.');
      const bool fitsNext = (!skipKey && (ctx.hasTb || ctx.opts->gateNonKeyToZero))
                                ? encodeBoardKey(afterNextRows, keyNext, srNext)
                                : false;
      const uint32_t cidNext =
          (ctx.hasTb && fitsNext) ? ctx.tb->findBoardId(keyNext) : INVALID_BOARD_ID;

      bool hitTbNext = false;
      double qG = rewNext;
      double qNN = rewNext;
      double qR = rewNext;

      if (cidNext != INVALID_BOARD_ID) {
        hitTbNext = true;
        qG = rewNext + dFacNext * ctx.tb->continuationById(cidNext, n);
        qNN = qG;
        qR = qG;
      } else if (ctx.hasNn && dFacNext != 0.0 && (!ctx.opts->gateNonKeyToZero || fitsNext)) {
        double contRaw = 0.0;
        double contNonNeg = 0.0;
        ctx.nn->evalContinuationPair(afterNextRows, n, contRaw, contNonNeg, ctx.gravity);
        qR = rewNext + dFacNext * contRaw;
        qNN = rewNext + dFacNext * contNonNeg;
        qG = ctx.finiteMargin ? (rewNext + dFacNext * std::max(0.0, contNonNeg - ctx.clampedMargin))
                              : rewNext;
      }

      if (j == 0
          || qG > bestG + HYBRID_TIE_EPS
          || (std::abs(qG - bestG) <= HYBRID_TIE_EPS && hitTbNext && !bestGTb)) {
        bestG = qG;
        bestGTb = hitTbNext;
      }
      if (j == 0 || qNN > bestNN) {
        bestNN = qNN;
      }
      if (j == 0 || qR > bestR) {
        bestR = qR;
      }
    }

    if (bestGTb) {
      res.anyBestTb = true;
    }
    res.expGrounded += wn * bestG;
    res.expNonNeg += wn * bestNN;
    res.expRaw += wn * bestR;
  }
  return res;
}

// Evaluates 2-ply beam expectimax continuation of a post-lock board over all 7 next pieces
// (direct TB replies scored immediately at exact V_TB; top-kNextCap OUT replies expanded via
// exact 1-ply expectimax). Outlined (noinline) with bounded < 4 KB stack frame.
DAS_NN_NOINLINE inline PostLockExpectimax20
evalPostLockExpectimax2PlyBeam(const Board20 &bPost, int prevPiece, const HybridSearchCtx20 &ctx,
                               int kNextCap) noexcept {
  const int cappedK = std::clamp(kNextCap, 1, MAX_PLY3_BEAM_K2);
  PostLockExpectimax20 res{};
  const TuckSetupInfo tucks = computeTuckSetupInfo(bPost);
  PlacementList plNext;
  uint16_t afterNextRows[BOARD_ROWS];
  Ply2ScreenCand20 topOut[MAX_PLY3_BEAM_K2];

  const bool needKeyNext = ctx.hasTb || ctx.opts->gateNonKeyToZero;
  for (int n = 0; n < NUM_PIECES; ++n) {
    const double wn = pieceTransitionProb(ctx.modelRng, prevPiece, n);
    if (wn <= 0.0) {
      continue;
    }
    findPlacements10Hz(bPost, tucks, n, ctx.gravity, plNext);
    if (plNext.count == 0) {
      res.expRaw += wn * SPAWN_DEATH_RAW_PENALTY;
      continue;
    }

    bool hasBest = false;
    double bestG = -std::numeric_limits<double>::infinity();
    double bestNN = -std::numeric_limits<double>::infinity();
    double bestR = -std::numeric_limits<double>::infinity();
    bool bestGTb = false;

    auto foldCand = [&](double qG, double qNN, double qR, bool hitTb) noexcept {
      if (!hasBest) {
        hasBest = true;
        bestG = qG;
        bestGTb = hitTb;
        bestNN = qNN;
        bestR = qR;
        return;
      }
      if (qG > bestG + HYBRID_TIE_EPS
          || (std::abs(qG - bestG) <= HYBRID_TIE_EPS && hitTb && !bestGTb)) {
        bestG = qG;
        bestGTb = hitTb;
      }
      if (qNN > bestNN) {
        bestNN = qNN;
      }
      if (qR > bestR) {
        bestR = qR;
      }
    };

    int outCount = 0;
    const bool useScreen = (plNext.count > cappedK);
    for (int j = 0; j < plNext.count; ++j) {
      const CompactPlacement &pNext = plNext.data[j];
      const uint8_t lcNext = applyPlacement20(bPost, n, pNext.rot, pNext.x, pNext.y, afterNextRows);
      const double rewNext = REWARD_NORM_TETRIS[lcNext];
      const double dFacNext = ctx.disc.f[lcNext];
      const int srNext = (lcNext == 0)
                             ? std::max(0, std::min(static_cast<int>(bPost.topNonEmptyRow),
                                                    static_cast<int>(pNext.y)))
                             : 0;
      BoardKey keyNext{};
      const bool skipKey =
          (lcNext == 0 && bPost.numHoles > KEY_MAX_HOLES && pNext.tuckInput == '.');
      const bool fitsNext =
          (!skipKey && needKeyNext) ? encodeBoardKey(afterNextRows, keyNext, srNext) : false;
      const uint32_t cidNext =
          (ctx.hasTb && fitsNext) ? ctx.tb->findBoardId(keyNext) : INVALID_BOARD_ID;

      if (cidNext != INVALID_BOARD_ID) {
        const double qTb = rewNext + dFacNext * ctx.tb->continuationById(cidNext, n);
        foldCand(qTb, qTb, qTb, true);
        continue;
      }

      if (!useScreen) {
        PostLockExpectimax20 plyChild{};
        if (dFacNext != 0.0) {
          const Board20 bChild = Board20::fromRows(afterNextRows);
          plyChild = evalPostLockExpectimax1Ply(bChild, n, ctx);
        }
        foldCand(rewNext + dFacNext * plyChild.expGrounded, rewNext + dFacNext * plyChild.expNonNeg,
                 rewNext + dFacNext * plyChild.expRaw, plyChild.anyBestTb);
        continue;
      }

      double qScreen = rewNext;
      if (ctx.hasNn && dFacNext != 0.0 && (!ctx.opts->gateNonKeyToZero || fitsNext)) {
        qScreen = rewNext + dFacNext * ctx.nn->evalContinuationRaw(afterNextRows, n, ctx.gravity);
      }
      insertTopK20(topOut, outCount, cappedK, Ply2ScreenCand20{qScreen, j},
                   strictBetterPly2Screen20);
    }

    for (int cj = 0; cj < outCount; ++cj) {
      const CompactPlacement &pNext = plNext.data[topOut[cj].idx];
      const uint8_t lcNext = applyPlacement20(bPost, n, pNext.rot, pNext.x, pNext.y, afterNextRows);
      const double rewNext = REWARD_NORM_TETRIS[lcNext];
      const double dFacNext = ctx.disc.f[lcNext];

      PostLockExpectimax20 plyChild{};
      if (dFacNext != 0.0) {
        const Board20 bChild = Board20::fromRows(afterNextRows);
        plyChild = evalPostLockExpectimax1Ply(bChild, n, ctx);
      }
      foldCand(rewNext + dFacNext * plyChild.expGrounded, rewNext + dFacNext * plyChild.expNonNeg,
               rewNext + dFacNext * plyChild.expRaw, plyChild.anyBestTb);
    }

    if (bestGTb) {
      res.anyBestTb = true;
    }
    res.expGrounded += wn * bestG;
    res.expNonNeg += wn * bestNN;
    res.expRaw += wn * bestR;
  }
  return res;
}

// Stage-2 selective 3-ply beam search on double-miss turns (allOut && !ply2HasTbBranch).
// Expands Stage-1's top-K1 ply-1 candidates, screens top-K2 ply-2 replies per next piece n,
// and evaluates unpruned 1-ply expectimax over third piece n2 at every leaf (checking TB first).
// Outlined (noinline) with bounded stack arrays (< 4 KB, zero ___chkstk_darwin, zero heap allocs).
DAS_NN_NOINLINE inline void
refineAllOutMovePly3Beam(const Board20 &board, int curPiece, const HybridSearchCtx20 &ctx,
                         const PlacementList &pl, const uint16_t *stage1Idxs, int k1Count,
                         int k2Cap, HybridNnbChoice20 &choice) noexcept {
  assert(k1Count > 0 && k2Cap > 0);
  PlacementList pl2;
  uint16_t after1Rows[BOARD_ROWS];
  uint16_t after2Rows[BOARD_ROWS];
  Ply2ScreenCand20 top2[MAX_PLY3_BEAM_K2];

  double nextW[NUM_PIECES];
  for (int n = 0; n < NUM_PIECES; ++n) {
    nextW[n] = pieceTransitionProb(ctx.modelRng, curPiece, n);
  }

  bool anyCandHitTb3 = false;
  PlyCandWinner20 bestG = PlyCandWinner20::worst();
  PlyCandWinner20 bestNN = PlyCandWinner20::worst();

  for (int ci = 0; ci < k1Count; ++ci) {
    const int idx1 = static_cast<int>(stage1Idxs[ci]);
    const CompactPlacement &p1 = pl.data[idx1];
    const uint8_t lc1 = applyPlacement20(board, curPiece, p1.rot, p1.x, p1.y, after1Rows);
    const double rew1 = REWARD_NORM_TETRIS[lc1];
    const double dFac1 = ctx.disc.f[lc1];

    const Board20 b1 = Board20::fromRows(after1Rows);
    const TuckSetupInfo tucks2 = computeTuckSetupInfo(b1);

    double exp3Grounded = 0.0;
    double exp3NonNeg = 0.0;
    double exp3Raw = 0.0;
    bool candHitTb3 = false;

    for (int n = 0; n < NUM_PIECES; ++n) {
      const double wn = nextW[n];
      if (wn <= 0.0) {
        continue;
      }
      findPlacements10Hz(b1, tucks2, n, ctx.gravity, pl2);
      if (pl2.count == 0) {
        exp3Raw += wn * SPAWN_DEATH_RAW_PENALTY;
        continue;
      }

      // Screen ply-2 replies via 1-ply score only when pl2.count > k2Cap.
      const bool useScreen = (pl2.count > k2Cap);
      int k2Count = useScreen ? 0 : pl2.count;
      if (useScreen) {
        for (int j = 0; j < pl2.count; ++j) {
          const CompactPlacement &p2 = pl2.data[j];
          const uint8_t lc2 = applyPlacement20(b1, n, p2.rot, p2.x, p2.y, after2Rows);
          const double rew2 = REWARD_NORM_TETRIS[lc2];
          const double dFac2 = ctx.disc.f[lc2];
          const int sr2 = (lc2 == 0) ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                            static_cast<int>(p2.y)))
                                     : 0;
          BoardKey key2{};
          const bool skipKey = (lc2 == 0 && b1.numHoles > KEY_MAX_HOLES && p2.tuckInput == '.');
          const bool needKey2 = ctx.hasTb || ctx.opts->gateNonKeyToZero;
          const bool fits2 = (!skipKey && needKey2) ? encodeBoardKey(after2Rows, key2, sr2) : false;
          const uint32_t cid2 = (ctx.hasTb && fits2) ? ctx.tb->findBoardId(key2) : INVALID_BOARD_ID;

          double qScreen = rew2;
          if (cid2 != INVALID_BOARD_ID) {
            qScreen = rew2 + dFac2 * ctx.tb->continuationById(cid2, n);
          } else if (ctx.hasNn && dFac2 != 0.0 && (!ctx.opts->gateNonKeyToZero || fits2)) {
            qScreen = rew2 + dFac2 * ctx.nn->evalContinuationRaw(after2Rows, n, ctx.gravity);
          }

          insertTopK20(top2, k2Count, k2Cap, Ply2ScreenCand20{qScreen, j},
                       strictBetterPly2Screen20);
        }
      }

      double best2G = -std::numeric_limits<double>::infinity();
      double best2NN = -std::numeric_limits<double>::infinity();
      double best2R = -std::numeric_limits<double>::infinity();
      bool best2GTb = false;

      for (int cj = 0; cj < k2Count; ++cj) {
        const int p2Idx = useScreen ? top2[cj].idx : cj;
        const CompactPlacement &p2 = pl2.data[p2Idx];
        const uint8_t lc2 = applyPlacement20(b1, n, p2.rot, p2.x, p2.y, after2Rows);
        const double rew2 = REWARD_NORM_TETRIS[lc2];
        const double dFac2 = ctx.disc.f[lc2];

        PostLockExpectimax20 ply3{};
        if (dFac2 != 0.0) {
          const Board20 b2 = Board20::fromRows(after2Rows);
          ply3 = evalPostLockExpectimax1Ply(b2, n, ctx);
        }

        const double q2G = rew2 + dFac2 * ply3.expGrounded;
        const double q2NN = rew2 + dFac2 * ply3.expNonNeg;
        const double q2R = rew2 + dFac2 * ply3.expRaw;

        if (cj == 0
            || q2G > best2G + HYBRID_TIE_EPS
            || (std::abs(q2G - best2G) <= HYBRID_TIE_EPS && ply3.anyBestTb && !best2GTb)) {
          best2G = q2G;
          best2GTb = ply3.anyBestTb;
        }
        if (cj == 0 || q2NN > best2NN) {
          best2NN = q2NN;
        }
        if (cj == 0 || q2R > best2R) {
          best2R = q2R;
        }
      }

      if (best2GTb) {
        candHitTb3 = true;
      }
      exp3Grounded += wn * best2G;
      exp3NonNeg += wn * best2NN;
      exp3Raw += wn * best2R;
    }

    const PlyCandWinner20 cand{rew1 + dFac1 * exp3Grounded, rew1 + dFac1 * exp3NonNeg,
                               rew1 + dFac1 * exp3Raw,      idx1,
                               static_cast<uint16_t>(ci),   candHitTb3};

    if (candHitTb3) {
      anyCandHitTb3 = true;
    }
    if (ci == 0 || betterPlyGrounded20(cand, bestG)) {
      bestG = cand;
    }
    if (ci == 0 || betterPlyNonNeg20(cand, bestNN)) {
      bestNN = cand;
    }
  }

  const PlyCandWinner20 &win = anyCandHitTb3 ? bestG : bestNN;
  choice.usedPly3 = true;
  choice.ply3HasTbBranch = win.hitTb;
  commitPlyChoice20(board, curPiece, ctx, pl.data[win.idx],
                    anyCandHitTb3 ? win.grounded : win.nonNeg, choice);
}

// Stage-1 2-ply allOut refinement (templated on EnablePly3 so 2-ply-only mode allocates zero
// Stage-2 beam buffers on its stack frame). When EnablePly3 is true and Stage 1's winner has
// !ply2HasTbBranch, dispatches to refineAllOutMovePly3Beam reusing Stage-1 scores.
template <bool EnablePly3>
DAS_NN_NOINLINE inline void
refineAllOutMovePly2Impl(const Board20 &board, int curPiece, const HybridSearchCtx20 &ctx,
                         const PlacementList &pl, const double *candQ1AllOut,
                         HybridNnbChoice20 &choice) noexcept {
  static_assert(MAX_PLACEMENTS <= 65535, "uint16_t placement index overflow");
  const int evalCount = std::min(pl.count, ctx.opts->allOutPly2TopK);
  uint16_t order[MAX_PLACEMENTS];
  const bool needPartialSort = (evalCount < pl.count);
  if (needPartialSort) {
    for (int i = 0; i < pl.count; ++i) {
      order[i] = static_cast<uint16_t>(i);
    }
    auto cmp = [candQ1AllOut](uint16_t a, uint16_t b) noexcept {
      return (candQ1AllOut[a] != candQ1AllOut[b]) ? (candQ1AllOut[a] > candQ1AllOut[b]) : (a < b);
    };
    std::partial_sort(order, order + evalCount, order + pl.count, cmp);
  }

  const int k1Cap =
      EnablePly3 ? std::min(evalCount, std::min(ctx.opts->allOutPly3BeamK1, MAX_PLY3_BEAM_K1)) : 0;
  const int k2Cap = EnablePly3 ? std::min(ctx.opts->allOutPly3BeamK2, MAX_PLY3_BEAM_K2) : 0;

  // Track both grounded and nonNeg top-K1 sets when EnablePly3 is true: in the subtle Case B
  // where anyCandHitTb2 == true yet bestG.hitTb == false (an OUT move beat a weak TB hit),
  // Stage-1 ranking used grounded scores rather than nonNeg scores.
  struct Ply3Buffers {
    PlyCandWinner20 topG[MAX_PLY3_BEAM_K1];
    PlyNonNegCand20 topNN[MAX_PLY3_BEAM_K1];
    uint16_t stage1Idxs[MAX_PLY3_BEAM_K1];
    int topGCount;
    int topNNCount;
  };
  struct EmptyBuffers {};
  typename std::conditional<EnablePly3, Ply3Buffers, EmptyBuffers>::type p3Buf;
  if constexpr (EnablePly3) {
    p3Buf.topGCount = 0;
    p3Buf.topNNCount = 0;
  }

  uint16_t after1Rows[BOARD_ROWS];
  bool anyCandHitTb2 = false;
  PlyCandWinner20 bestG = PlyCandWinner20::worst();
  PlyCandWinner20 bestNN = PlyCandWinner20::worst();

  for (int ci = 0; ci < evalCount; ++ci) {
    const int idx = needPartialSort ? static_cast<int>(order[ci]) : ci;
    const CompactPlacement &p1 = pl.data[idx];
    const uint8_t lc1 = applyPlacement20(board, curPiece, p1.rot, p1.x, p1.y, after1Rows);
    const double rew1 = REWARD_NORM_TETRIS[lc1];
    const double dFac1 = ctx.disc.f[lc1];
    const Board20 b1 = Board20::fromRows(after1Rows);

    const PostLockExpectimax20 ply2 = evalPostLockExpectimax1Ply(b1, curPiece, ctx);
    const PlyCandWinner20 cand{rew1 + dFac1 * ply2.expGrounded, rew1 + dFac1 * ply2.expNonNeg,
                               rew1 + dFac1 * ply2.expRaw,      idx,
                               static_cast<uint16_t>(ci),       ply2.anyBestTb};

    if (ply2.anyBestTb) {
      anyCandHitTb2 = true;
    }
    if (ci == 0 || betterPlyGrounded20(cand, bestG)) {
      bestG = cand;
    }
    if (ci == 0 || betterPlyNonNeg20(cand, bestNN)) {
      bestNN = cand;
    }
    if constexpr (EnablePly3) {
      insertTopK20(p3Buf.topG, p3Buf.topGCount, k1Cap, cand, strictBetterPlyGrounded20);
      insertTopK20(p3Buf.topNN, p3Buf.topNNCount, k1Cap,
                   PlyNonNegCand20{cand.nonNeg, cand.raw, static_cast<uint16_t>(idx), cand.rank},
                   strictBetterPlyNonNeg20);
    }
  }

  const PlyCandWinner20 &win = anyCandHitTb2 ? bestG : bestNN;
  choice.usedPly2 = true;
  choice.ply2HasTbBranch = win.hitTb;

  if constexpr (EnablePly3) {
    if (!win.hitTb) {
      // Pin Stage 1's exact winner at slot 0 (guarantees K1=1 always expands win and prevents
      // epsilon-vs-strict ordering differences from ever dropping win from the Stage-2 beam).
      const uint16_t winIdx = static_cast<uint16_t>(win.idx);
      const int srcCount = anyCandHitTb2 ? p3Buf.topGCount : p3Buf.topNNCount;
      int outCount = 0;
      p3Buf.stage1Idxs[outCount++] = winIdx;
      for (int i = 0; i < srcCount && outCount < k1Cap; ++i) {
        const uint16_t candIdx =
            anyCandHitTb2 ? static_cast<uint16_t>(p3Buf.topG[i].idx) : p3Buf.topNN[i].idx;
        if (candIdx != winIdx) {
          p3Buf.stage1Idxs[outCount++] = candIdx;
        }
      }
      refineAllOutMovePly3Beam(board, curPiece, ctx, pl, p3Buf.stage1Idxs, outCount, k2Cap, choice);
      return;
    }
  }

  commitPlyChoice20(board, curPiece, ctx, pl.data[win.idx],
                    anyCandHitTb2 ? win.grounded : win.nonNeg, choice);
}

} // namespace detail

// Shared Hybrid NNB move selector used by generate_nnb_20row, train_nn_nnb_20row, and
// benchmark_nnb_20row.
//   - TB lookups use tb->continuationById(cid, curPiece) (using the TB's trained rngMode).
//   - NNUE fallbacks use nn->rngMode (the agent's trained model, independent of environment RNG).
//   - Mixed IN/OUT moves subtract safetyMargin from NNUE continuations (in-TB wins ties).
//   - All-OUT turns rank raw unclamped NNUE continuations (or 2-ply expectimax with ply-2 TB
//     re-entry and exact spawn-death detection when opts.allOutPly2TopK > 0, plus selective
//     Stage-2 3-ply beam rescue on double-miss turns when allOutPly3BeamK1/K2 > 0).
//   - When scoredOut != nullptr, it always records the 1-ply candidate scores.
inline HybridNnbChoice20
chooseHybridNnbMove20(const Board20 &board, int curPiece, int gravity, double gamma,
                      DiscountMode discountMode, const IndexedNnbTablebase *tb, const NnbDasNet *nn,
                      double safetyMargin, PlacementList &pl, const HybridNnbOptions20 &opts = {},
                      std::vector<ScoredNnbMove20> *scoredOut = nullptr) noexcept {
  HybridNnbChoice20 choice{};
  if (scoredOut != nullptr) {
    scoredOut->clear();
  }
  const TuckSetupInfo localTucks =
      (opts.precomputedTucks != nullptr) ? *opts.precomputedTucks : computeTuckSetupInfo(board);
  findPlacements10Hz(board, localTucks, curPiece, gravity, pl);
  if (pl.count == 0) {
    return choice;
  }
  choice.hasMove = true;

  const bool hasTb = (tb != nullptr && tb->isLoaded());
  const bool hasNn = (nn != nullptr
                      && nn->isLoaded()
                      && nn->playMode == PlayMode::NoNextBox
                      && !nn->isHorizonNormalized);
  const bool needKey = hasTb || opts.gateNonKeyToZero || (scoredOut != nullptr);
  const bool finiteMargin = std::isfinite(safetyMargin);
  const double clampedMargin = finiteMargin ? std::max(0.0, safetyMargin) : 0.0;
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);
  const bool enableAllOutPly2 = (opts.allOutPly2TopK > 0) && (hasTb || hasNn);
  const bool needCandQ1 = enableAllOutPly2 && (opts.allOutPly2TopK < pl.count);

  uint16_t afterRows[BOARD_ROWS];
  double candQ1AllOut[MAX_PLACEMENTS];
  double bestGrounded = -std::numeric_limits<double>::infinity();
  double bestAllOut = -std::numeric_limits<double>::infinity();
  bool bestGroundedInTb = false;
  bool bestGroundedFits = false;
  bool bestAllOutFits = false;
  BoardKey bestGroundedKey{};
  BoardKey bestAllOutKey{};
  int bestGroundedIdx = 0;
  int bestAllOutIdx = 0;
  uint8_t bestGroundedLc = 0;
  uint8_t bestAllOutLc = 0;
  uint16_t bestGroundedRows[BOARD_ROWS] = {};
  uint16_t bestAllOutRows[BOARD_ROWS] = {};

  if (scoredOut != nullptr) {
    scoredOut->reserve(static_cast<size_t>(pl.count));
  }

  for (int i = 0; i < pl.count; ++i) {
    const CompactPlacement &p = pl.data[i];
    const uint8_t lc = applyPlacement20(board, curPiece, p.rot, p.x, p.y, afterRows);
    const double rew = REWARD_NORM_TETRIS[lc];
    const double dFac = disc.f[lc];
    const int sr =
        (lc == 0)
            ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;

    BoardKey afterKey{};
    const bool fitsKey = needKey ? encodeBoardKey(afterRows, afterKey, sr) : false;
    const uint32_t cid = (hasTb && fitsKey) ? tb->findBoardId(afterKey) : INVALID_BOARD_ID;

    bool hitTb = false;
    double qGrounded = rew;
    double qAllOut = rew;

    if (cid != INVALID_BOARD_ID) {
      hitTb = true;
      choice.anyInTb = true;
      qGrounded = rew + dFac * tb->continuationById(cid, curPiece);
      qAllOut = qGrounded;
    } else if (hasNn && dFac != 0.0 && (!opts.gateNonKeyToZero || fitsKey)) {
      double contRaw = 0.0;
      double contNonNeg = 0.0;
      nn->evalContinuationPair(afterRows, curPiece, contRaw, contNonNeg, gravity);
      qAllOut = rew + dFac * contRaw;
      qGrounded = finiteMargin ? (rew + dFac * std::max(0.0, contNonNeg - clampedMargin)) : rew;
    }

    if (scoredOut != nullptr) {
      scoredOut->push_back({p, lc, hitTb, fitsKey, afterKey, qGrounded, qAllOut});
    }

    if (i == 0 || qGrounded > bestGrounded + detail::HYBRID_TIE_EPS) {
      bestGrounded = qGrounded;
      bestGroundedInTb = hitTb;
      bestGroundedFits = fitsKey;
      bestGroundedKey = afterKey;
      bestGroundedIdx = i;
      bestGroundedLc = lc;
      std::memcpy(bestGroundedRows, afterRows, sizeof(afterRows));
    } else if (std::abs(qGrounded - bestGrounded) <= detail::HYBRID_TIE_EPS
               && hitTb
               && !bestGroundedInTb) {
      bestGrounded = qGrounded;
      bestGroundedInTb = true;
      bestGroundedFits = fitsKey;
      bestGroundedKey = afterKey;
      bestGroundedIdx = i;
      bestGroundedLc = lc;
      std::memcpy(bestGroundedRows, afterRows, sizeof(afterRows));
    }

    if (!choice.anyInTb) {
      if (needCandQ1) {
        candQ1AllOut[i] = qAllOut;
      } else if (!enableAllOutPly2 && (i == 0 || qAllOut > bestAllOut)) {
        bestAllOut = qAllOut;
        bestAllOutFits = fitsKey;
        bestAllOutKey = afterKey;
        bestAllOutIdx = i;
        bestAllOutLc = lc;
        std::memcpy(bestAllOutRows, afterRows, sizeof(afterRows));
      }
    }
  }

  if (choice.anyInTb) {
    choice.allOut = false;
    choice.chosenInTb = bestGroundedInTb;
    choice.fitsKey = bestGroundedFits;
    choice.afterKey = bestGroundedKey;
    choice.move = pl.data[bestGroundedIdx];
    choice.linesCleared = bestGroundedLc;
    choice.chosenScore = bestGrounded;
    choice.afterBoard = Board20::fromRows(bestGroundedRows);
    return choice;
  }

  choice.allOut = true;
  choice.chosenInTb = false;
  if (!enableAllOutPly2) {
    choice.fitsKey = bestAllOutFits;
    choice.afterKey = bestAllOutKey;
    choice.move = pl.data[bestAllOutIdx];
    choice.linesCleared = bestAllOutLc;
    choice.chosenScore = bestAllOut;
    choice.afterBoard = Board20::fromRows(bestAllOutRows);
    return choice;
  }

  const detail::HybridSearchCtx20 ctx{
      disc,
      tb,
      nn,
      &opts,
      clampedMargin,
      gravity,
      hasTb ? tb->rngMode() : (hasNn ? nn->rngMode : RngMode::Uniform),
      hasTb,
      hasNn,
      needKey,
      finiteMargin,
  };
  if (opts.allOutPly3BeamK1 > 0 && opts.allOutPly3BeamK2 > 0) {
    detail::refineAllOutMovePly2Impl<true>(board, curPiece, ctx, pl, candQ1AllOut, choice);
  } else {
    detail::refineAllOutMovePly2Impl<false>(board, curPiece, ctx, pl, candQ1AllOut, choice);
  }
  return choice;
}

// Deterministically ranks scored moves and samples a runner-up move (rank 1..min(maxTopK, n)-1).
inline const ScoredNnbMove20 &pickRunnerUpNnbMove20(std::vector<ScoredNnbMove20> &scored,
                                                    bool useAllOut, Rng &rng,
                                                    int maxTopK = 6) noexcept {
  assert(!scored.empty());
  std::stable_sort(scored.begin(), scored.end(),
                   [useAllOut](const ScoredNnbMove20 &a, const ScoredNnbMove20 &b) {
                     if (useAllOut) {
                       return a.qAllOut > b.qAllOut;
                     }
                     if (a.qGrounded != b.qGrounded) {
                       return a.qGrounded > b.qGrounded;
                     }
                     return a.inTb && !b.inTb;
                   });
  const int kLim = std::min<int>(maxTopK, static_cast<int>(scored.size()));
  const int pick =
      (kLim > 1) ? (1 + static_cast<int>(rng.nextU64() % static_cast<uint64_t>(kLim - 1))) : 0;
  return scored[static_cast<size_t>(pick)];
}

// ---------------- On-Policy NNB Distillation & Unified Multi-Task Trainer Shim ----------------

// TODO(unification): remove transitional NnbLabeled* aliases once NNB callers use das::Labeled*
// directly.
using NnbLabeledMoveCand20 = das::LabeledMoveCand20;
using NnbLabeledDecision20 = das::LabeledDecision20;

struct NnbDistillSampleConfig20 {
  int numGames = 4000;
  int maxDecisions = 300000;
  int maxPiecesPerGame = 500;
  int maxLinesPerGame = 100;
  double recoverFrac = 0.25;
  double recoverEps = 0.08;
  double dangerFrac = 0.15;
  double dangerEps = 0.35;
  double rolloutMargin = 0.6;
  uint64_t baseSeed = 20000000ULL;
  int numThreads = 1;
};

struct NnbDistillSampleStats20 {
  size_t decisions = 0;
  size_t parentInTb = 0;
  size_t withRanking = 0;
  size_t supervisedChildren = 0;
  size_t terminalChildren = 0;
  size_t highHeightDecisions = 0; // maxH >= 12
  int gamesSimulated = 0;
};

// Samples on-policy NNB distillation trajectories (greedy + recovery + danger-zone).
// Uses bijective (g * 37) % 100 game assignment so train and val splits preserve identical
// greedy/recovery/danger proportions.
inline void sampleDistillDatasetNnb20(const IndexedNnbTablebase &tb, const NnbDasNet *guideNn,
                                      const NnbDistillSampleConfig20 &cfg,
                                      std::vector<NnbLabeledDecision20> &outData,
                                      NnbDistillSampleStats20 &statsOut) {
  outData.clear();
  statsOut = {};
  if (!tb.isLoaded()
      || cfg.numGames <= 0
      || cfg.maxDecisions <= 0
      || (guideNn != nullptr
          && (guideNn->isHorizonNormalized || guideNn->playMode != PlayMode::NoNextBox))) {
    return;
  }
  const int gravity = getGravity20(tb.level());
  const double gamma = tb.gamma();
  const DiscountMode discountMode = tb.discountMode();
  const RngMode rngMode = tb.rngMode();
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);
  const bool hasGuide = (guideNn != nullptr && guideNn->isLoaded());
  const double guideMargin = std::max(0.0, cfg.rolloutMargin);
  const int threads = std::max(1, std::min(cfg.numThreads, cfg.numGames));

  const int dangerBuckets =
      std::clamp(static_cast<int>(std::llround(cfg.dangerFrac * 100.0)), 0, 100);
  const int recoverBuckets =
      std::clamp(static_cast<int>(std::llround(cfg.recoverFrac * 100.0)), 0, 100 - dangerBuckets);

  std::vector<std::vector<NnbLabeledDecision20>> threadData(static_cast<size_t>(threads));
  std::vector<int> threadGames(static_cast<size_t>(threads), 0);
  const int perThreadCap = std::max(1, (cfg.maxDecisions + threads - 1) / threads);
  constexpr double tieEps = 1e-12;

  das::detail::PersistentWorkerPool pool(threads);
  pool.run([&](int tid) {
    const int gBegin = static_cast<int>((static_cast<int64_t>(cfg.numGames) * tid) / threads);
    const int gEnd = static_cast<int>((static_cast<int64_t>(cfg.numGames) * (tid + 1)) / threads);
    // Stack-local accumulation eliminates cache-line false sharing across worker threads.
    std::vector<NnbLabeledDecision20> localData;
    localData.reserve(static_cast<size_t>(perThreadCap));
    std::vector<ScoredNnbMove20> scored;
    scored.reserve(MAX_PLACEMENTS);
    int localGames = 0;
    PlacementList pl;
    uint16_t afterRows[BOARD_ROWS];
    uint16_t bestGroundedRows[BOARD_ROWS];
    uint16_t bestAllOutRows[BOARD_ROWS];

    for (int g = gBegin; g < gEnd && static_cast<int>(localData.size()) < perThreadCap; ++g) {
      ++localGames;
      const int bucket = static_cast<int>((static_cast<uint64_t>(g) * 37ULL) % 100ULL);
      const bool isDanger = (bucket < dangerBuckets);
      const bool isRecover = (!isDanger && bucket < dangerBuckets + recoverBuckets);
      const double eps = isDanger ? cfg.dangerEps : (isRecover ? cfg.recoverEps : 0.0);

      Rng rng(cfg.baseSeed + static_cast<uint64_t>(g) * 1009ULL);
      Board20 board = Board20::empty();
      int curPiece = rng.sampleOpeningPiece(rngMode);
      int totalLines = 0;

      for (int step = 0;
           step < cfg.maxPiecesPerGame && static_cast<int>(localData.size()) < perThreadCap;
           ++step) {
        if (cfg.maxLinesPerGame > 0 && totalLines >= cfg.maxLinesPerGame) {
          break;
        }
        const TuckSetupInfo tucks = computeTuckSetupInfo(board);
        findPlacements10Hz(board, tucks, curPiece, gravity, pl);
        if (pl.count == 0) {
          break;
        }

        const bool doExplore = (eps > 0.0 && rng.nextUniform01() < eps);
        const bool needScored = doExplore && !isDanger;
        if (needScored) {
          scored.clear();
        }

        NnbLabeledDecision20 dec{};
        std::memcpy(dec.rows.data(), board.rows(), sizeof(uint16_t) * BOARD_ROWS);
        dec.curPiece = curPiece;
        dec.nextPiece = -1;
        dec.vStarDim = NUM_PIECES;

        BoardKey parentKey{};
        if (encodeBoardKey(board.rows(), parentKey, board.topNonEmptyRow)) {
          const uint32_t pid = tb.findBoardId(parentKey);
          if (pid != INVALID_BOARD_ID) {
            dec.boardInTb = true;
            tb.copyPieceValuesById(pid, dec.vStar.data());
          }
        }

        dec.moves.reserve(static_cast<size_t>(pl.count));
        bool anyChildSup = false;
        double minQ = std::numeric_limits<double>::infinity();
        double maxQ = -std::numeric_limits<double>::infinity();

        bool anyInTb = false;
        double bestGrounded = -std::numeric_limits<double>::infinity();
        double bestAllOut = -std::numeric_limits<double>::infinity();
        bool bestGroundedInTb = false;
        uint8_t bestGroundedLc = 0;
        uint8_t bestAllOutLc = 0;

        for (int m = 0; m < pl.count; ++m) {
          const CompactPlacement &p = pl.data[m];
          const uint8_t lc = applyPlacement20(board, curPiece, p.rot, p.x, p.y, afterRows);
          const double rew = REWARD_NORM_TETRIS[lc];
          const double dFac = disc.f[lc];
          const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                          static_cast<int>(p.y)))
                                   : 0;

          BoardKey afterKey{};
          const bool fitsKey = encodeBoardKey(afterRows, afterKey, sr);
          const uint32_t cid = fitsKey ? tb.findBoardId(afterKey) : INVALID_BOARD_ID;

          bool hitTb = false;
          double qGrounded = rew;
          double qAllOut = rew;

          if (cid != INVALID_BOARD_ID) {
            hitTb = true;
            anyInTb = true;
            const double cont = tb.continuationById(cid, curPiece);
            const double q = rew + dFac * cont;
            qGrounded = q;
            qAllOut = q;

            NnbLabeledMoveCand20 cand{};
            std::memcpy(cand.afterRows.data(), afterRows, sizeof(afterRows));
            cand.linesCleared = lc;
            cand.outIdx = static_cast<uint8_t>(curPiece);
            cand.superviseChildVal = true;
            cand.isTerminal = false;
            cand.childValTarget = cont;
            cand.qStar = q;
            dec.moves.push_back(cand);
            anyChildSup = true;
            if (q < minQ) {
              minQ = q;
            }
            if (q > maxQ) {
              maxQ = q;
            }
          } else if (!fitsKey || !anyPieceHasLegalMove10Hz(afterRows, gravity)) {
            // Exact terminal / unrepresentable child: supervise 0.0 continuation and exact reward.
            NnbLabeledMoveCand20 cand{};
            std::memcpy(cand.afterRows.data(), afterRows, sizeof(afterRows));
            cand.linesCleared = lc;
            cand.outIdx = static_cast<uint8_t>(curPiece);
            cand.superviseChildVal = true;
            cand.isTerminal = true;
            cand.childValTarget = 0.0;
            cand.qStar = rew;
            dec.moves.push_back(cand);
            anyChildSup = true;
            if (rew < minQ) {
              minQ = rew;
            }
            if (rew > maxQ) {
              maxQ = rew;
            }
          } else {
            // Playable fitsKey == true out-of-TB board has unknown positive continuation value:
            // omit from dec.moves (never supervise 0.0 or fabricated margin-penalized guide
            // targets), and use guideNn solely for rollout action selection.
            if (hasGuide) {
              double contRaw = 0.0;
              double contNonNeg = 0.0;
              guideNn->evalContinuationPair(afterRows, curPiece, contRaw, contNonNeg, gravity);
              qAllOut = rew + dFac * contRaw;
              qGrounded = rew + dFac * std::max(0.0, contNonNeg - guideMargin);
            }
          }

          if (needScored) {
            scored.push_back({p, lc, hitTb, fitsKey, afterKey, qGrounded, qAllOut});
          }

          if (m == 0 || qGrounded > bestGrounded + tieEps) {
            bestGrounded = qGrounded;
            bestGroundedInTb = hitTb;
            bestGroundedLc = lc;
            std::memcpy(bestGroundedRows, afterRows, sizeof(afterRows));
          } else if (std::abs(qGrounded - bestGrounded) <= tieEps && hitTb && !bestGroundedInTb) {
            bestGrounded = qGrounded;
            bestGroundedInTb = true;
            bestGroundedLc = lc;
            std::memcpy(bestGroundedRows, afterRows, sizeof(afterRows));
          }

          if (m == 0 || qAllOut > bestAllOut) {
            bestAllOut = qAllOut;
            bestAllOutLc = lc;
            std::memcpy(bestAllOutRows, afterRows, sizeof(afterRows));
          }
        }

        dec.bestQStar = dec.moves.empty() ? 0.0 : maxQ;
        dec.hasRankingSignal = (dec.moves.size() >= 2) && (maxQ > minQ + 1e-9);
        if (dec.boardInTb || anyChildSup || dec.hasRankingSignal) {
          localData.push_back(std::move(dec));
        }

        // Advance rollout trajectory without repeating move generation, hashing, or NNUE calls.
        if (doExplore) {
          if (isDanger) {
            const int ridx = static_cast<int>(rng.nextU64() % static_cast<uint64_t>(pl.count));
            const CompactPlacement &p = pl.data[ridx];
            const uint8_t lc = applyPlacement20(board, curPiece, p.rot, p.x, p.y, afterRows);
            totalLines += static_cast<int>(lc);
            board = Board20::fromRows(afterRows);
          } else {
            const ScoredNnbMove20 &chosen =
                pickRunnerUpNnbMove20(scored, /*useAllOut=*/!anyInTb, rng);
            const uint8_t lc = applyPlacement20(board, curPiece, chosen.move.rot, chosen.move.x,
                                                chosen.move.y, afterRows);
            totalLines += static_cast<int>(lc);
            board = Board20::fromRows(afterRows);
          }
        } else if (anyInTb) {
          totalLines += static_cast<int>(bestGroundedLc);
          board = Board20::fromRows(bestGroundedRows);
        } else {
          totalLines += static_cast<int>(bestAllOutLc);
          board = Board20::fromRows(bestAllOutRows);
        }
        curPiece = rng.sampleNextPiece(rngMode, curPiece);
      }
    }
    threadGames[static_cast<size_t>(tid)] = localGames;
    threadData[static_cast<size_t>(tid)] = std::move(localData);
  });

  size_t totalCount = 0;
  for (int t = 0; t < threads; ++t) {
    totalCount += threadData[static_cast<size_t>(t)].size();
    statsOut.gamesSimulated += threadGames[static_cast<size_t>(t)];
  }
  outData.reserve(std::min(totalCount, static_cast<size_t>(cfg.maxDecisions)));
  for (int t = 0; t < threads; ++t) {
    for (auto &d : threadData[static_cast<size_t>(t)]) {
      if (static_cast<int>(outData.size()) >= cfg.maxDecisions) {
        break;
      }
      outData.push_back(std::move(d));
    }
  }

  // Compute summary stats strictly over the final truncated dataset.
  statsOut.decisions = outData.size();
  for (const auto &d : outData) {
    if (d.boardInTb) {
      ++statsOut.parentInTb;
    }
    if (d.hasRankingSignal) {
      ++statsOut.withRanking;
    }
    int topNonEmpty = BOARD_ROWS;
    for (int r = 0; r < BOARD_ROWS; ++r) {
      if ((d.rows[static_cast<size_t>(r)] & FULL_ROW_MASK) != 0U) {
        topNonEmpty = r;
        break;
      }
    }
    if (BOARD_ROWS - topNonEmpty >= 12) {
      ++statsOut.highHeightDecisions;
    }
    for (const auto &mv : d.moves) {
      if (mv.superviseChildVal) {
        ++statsOut.supervisedChildren;
        if (mv.isTerminal) {
          ++statsOut.terminalChildren;
        }
      }
    }
  }
}

namespace detail {

// TODO(unification): remove once NNB tests call das::detail::computeBatchSliceLossAndGrad directly.
inline double computeNnbBatchSliceLossAndGrad(const NnbDasNet &net,
                                              const std::vector<NnbLabeledDecision20> &data,
                                              const int *indices, int count,
                                              const NnTrainConfig20 &cfg,
                                              std::vector<double> &gradOut,
                                              das::detail::WorkerTrainScratch &sc) noexcept {
  return das::detail::computeBatchSliceLossAndGrad(net, data, indices, count, cfg, gradOut, sc);
}

} // namespace detail

// TODO(unification): remove NnbEvalMetrics20 / evaluateNnbDasNet / trainNnbDasNet shims once NNB
// tools migrate directly to das::evaluateNnOnDecisions20 / das::trainTinyDasNet.
using NnbEvalMetrics20 = das::NnEvalMetrics20;

inline NnbEvalMetrics20 evaluateNnbDasNet(const NnbDasNet &net,
                                          const std::vector<NnbLabeledDecision20> &data,
                                          double gamma, DiscountMode discountMode,
                                          int numThreads = 1,
                                          NnCalibrationStats20 *calOut = nullptr,
                                          das::detail::PersistentWorkerPool *sharedPool = nullptr) {
  if (!net.isLoaded() || data.empty()) {
    if (calOut != nullptr) {
      *calOut = NnCalibrationStats20::allNan();
    }
    return NnbEvalMetrics20::allNan();
  }
  const int threads = (sharedPool != nullptr) ? sharedPool->numThreads() : std::max(1, numThreads);
  std::unique_ptr<das::detail::PersistentWorkerPool> ownedPool;
  das::detail::PersistentWorkerPool *pool = sharedPool;
  if (pool == nullptr && threads > 1 && data.size() >= 256) {
    ownedPool = std::make_unique<das::detail::PersistentWorkerPool>(threads);
    pool = ownedPool.get();
  }
  const NnbEvalMetrics20 m =
      das::evaluateNnOnDecisions20(net, data, gamma, pool, discountMode, 1.0);
  if (calOut != nullptr) {
    *calOut = das::evaluateNnCalibration20(net, data, threads);
  }
  return m;
}

// Trains `net` via unified das::trainTinyDasNet in PlayMode::NoNextBox mode.
// When `featureVersion == 0`, preserves an already-loaded `net`'s featureVersion (or initializes
// v2 if unloaded); an explicit v2/v3 enforces that version.
inline void trainNnbDasNet(NnbDasNet &net, const std::vector<NnbLabeledDecision20> &trainData,
                           const std::vector<NnbLabeledDecision20> &valData,
                           const NnTrainConfig20 &cfg, int outDim, RngMode rngMode,
                           uint32_t featureVersion = 0U) {
  const uint32_t targetFv = (featureVersion != 0U)
                                ? featureVersion
                                : (net.isLoaded() ? net.featureVersion : NNB_FEATURE_VERSION_V2);
  assert(isValidNnbFeatureVersion(targetFv));
  NnTrainConfig20 cfgCopy = cfg;
  cfgCopy.playMode = PlayMode::NoNextBox;
  cfgCopy.outDim = outDim;
  cfgCopy.featureVersion = targetFv;
  // TODO(unification): remove temporary L19 fallback once all NNB callers/tests stamp cfg.level.
  cfgCopy.level = (targetFv == NN_FEATURE_VERSION_V3 && cfg.level == 0U) ? 19U : cfg.level;
  cfgCopy.isHorizonNormalized = false;
  cfgCopy.selectBestOnVal = false;

  const bool canWarmStart = net.isLoaded()
                            && net.playMode == PlayMode::NoNextBox
                            && net.featureVersion == targetFv
                            && net.h1 == cfg.h1
                            && net.h2 == cfg.h2
                            && net.outDim == outDim;
  net = das::trainTinyDasNet(trainData, valData, rngMode, cfgCopy,
                             canWarmStart ? static_cast<const das::TinyDasNet *>(&net) : nullptr);
}

} // namespace das::nnb

#endif // DAS_TABLEBASE_NNB_NNUE_20ROW_HPP
