#ifndef DAS_TABLEBASE_NNB_SEARCH_20ROW_HPP
#define DAS_TABLEBASE_NNB_SEARCH_20ROW_HPP

// No-Next-Box (no mid-air adjustments) 10 Hz soft-boundary evaluator, staged 1/2/3-ply hybrid
// move search (templated over IndexedNnbTablebase or MappedNnbTablebase), and deterministic
// on-policy distillation sampler (sampleDistillDatasetNnb20).
// Preserves bounded < 4 KB stack frames with zero heap allocations via DAS_NN_NOINLINE outlining.

#include "core_20row.hpp"
#include "nnue_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace das {

// Frozen-NNUE Soft-Boundary evaluator for NNB stationary MPI solves and Soft-MC evaluation.
struct NnbSoftBoundaryEval20 {
  static constexpr bool enabled = true;
  const TinyDasNet *net = nullptr;
  double boundaryMargin = 0.6;
  double boundaryScale = 1.0;
  int gravity = GRAVITY_L19;

  double margin() const noexcept { return boundaryMargin; }
  double scale() const noexcept { return boundaryScale; }

  void evalScaledNonNeg(const uint16_t afterRows[BOARD_ROWS],
                        double outVals[NUM_PIECES]) const noexcept {
    for (int i = 0; i < NUM_PIECES; ++i) {
      outVals[i] = 0.0;
    }
    if (net == nullptr
        || !net->isLoaded()
        || net->playMode != PlayMode::NoNextBox
        || net->isFiniteHorizon()
        || !std::isfinite(boundaryScale)
        || boundaryScale <= 0.0
        || boundaryScale > 1.0) {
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

template <typename NnbTbType>
inline constexpr bool IS_SUPPORTED_NNB_TB_V =
    std::is_same_v<NnbTbType, IndexedNnbTablebase> || std::is_same_v<NnbTbType, MappedNnbTablebase>;

// Invariant read-only search parameters forwarded down the outlined ply-2 / ply-3 call tree.
template <typename NnbTbType = IndexedNnbTablebase> struct HybridSearchCtx20 {
  static_assert(IS_SUPPORTED_NNB_TB_V<NnbTbType>,
                "HybridSearchCtx20 requires IndexedNnbTablebase or MappedNnbTablebase");
  StepDiscountTable20 disc;
  const NnbTbType *tb;
  const TinyDasNet *nn;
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

template <typename NnbTbType>
inline void commitPlyChoice20(const Board20 &board, int curPiece,
                              const HybridSearchCtx20<NnbTbType> &ctx,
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
template <typename NnbTbType>
DAS_NN_NOINLINE inline PostLockExpectimax20
evalPostLockExpectimax1Ply(const Board20 &bPost, int prevPiece,
                           const HybridSearchCtx20<NnbTbType> &ctx) noexcept {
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

      double tbContNext = 0.0;
      const bool hitTbNext =
          ctx.hasTb && fitsNext && ctx.tb->lookupContinuation(keyNext, n, tbContNext);
      double qG = rewNext;
      double qNN = rewNext;
      double qR = rewNext;

      if (hitTbNext) {
        qG = rewNext + dFacNext * tbContNext;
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
template <typename NnbTbType>
DAS_NN_NOINLINE inline PostLockExpectimax20
evalPostLockExpectimax2PlyBeam(const Board20 &bPost, int prevPiece,
                               const HybridSearchCtx20<NnbTbType> &ctx, int kNextCap) noexcept {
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

      double tbContNext = 0.0;
      if (ctx.hasTb && fitsNext && ctx.tb->lookupContinuation(keyNext, n, tbContNext)) {
        const double qTb = rewNext + dFacNext * tbContNext;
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
template <typename NnbTbType>
DAS_NN_NOINLINE inline void
refineAllOutMovePly3Beam(const Board20 &board, int curPiece,
                         const HybridSearchCtx20<NnbTbType> &ctx, const PlacementList &pl,
                         const uint16_t *stage1Idxs, int k1Count, int k2Cap,
                         HybridNnbChoice20 &choice) noexcept {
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

          double tbCont2 = 0.0;
          double qScreen = rew2;
          if (ctx.hasTb && fits2 && ctx.tb->lookupContinuation(key2, n, tbCont2)) {
            qScreen = rew2 + dFac2 * tbCont2;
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
template <bool EnablePly3, typename NnbTbType>
DAS_NN_NOINLINE inline void
refineAllOutMovePly2Impl(const Board20 &board, int curPiece,
                         const HybridSearchCtx20<NnbTbType> &ctx, const PlacementList &pl,
                         const double *candQ1AllOut, HybridNnbChoice20 &choice) noexcept {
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

// Shared Hybrid NNB move selector (supports both IndexedNnbTablebase and MappedNnbTablebase).
//   - TB lookups use tb->lookupContinuation(afterKey, curPiece, val) (using TB's trained rngMode).
//   - NNUE fallbacks require stationary PlayMode::NoNextBox nets and use nn->rngMode.
//   - Mixed IN/OUT moves subtract safetyMargin from NNUE continuations (in-TB wins ties).
//   - All-OUT turns rank raw unclamped NNUE continuations (or 2-ply expectimax with ply-2 TB
//     re-entry and exact spawn-death detection when opts.allOutPly2TopK > 0, plus selective
//     Stage-2 3-ply beam rescue on double-miss turns when allOutPly3BeamK1/K2 > 0).
//   - When scoredOut != nullptr, it always records the 1-ply candidate scores.
template <typename NnbTbType = IndexedNnbTablebase>
inline HybridNnbChoice20
chooseHybridNnbMove20(const Board20 &board, int curPiece, int gravity, double gamma,
                      DiscountMode discountMode, const NnbTbType *tb, const TinyDasNet *nn,
                      double safetyMargin, PlacementList &pl, const HybridNnbOptions20 &opts = {},
                      std::vector<ScoredNnbMove20> *scoredOut = nullptr) noexcept {
  static_assert(detail::IS_SUPPORTED_NNB_TB_V<NnbTbType>,
                "chooseHybridNnbMove20 requires IndexedNnbTablebase or MappedNnbTablebase");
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
                      && !nn->isFiniteHorizon());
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

    double tbCont = 0.0;
    const bool hitTb = hasTb && fitsKey && tb->lookupContinuation(afterKey, curPiece, tbCont);
    double qGrounded = rew;
    double qAllOut = rew;

    if (hitTb) {
      choice.anyInTb = true;
      qGrounded = rew + dFac * tbCont;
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

  const detail::HybridSearchCtx20<NnbTbType> ctx{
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

// Overload enabling bare `nullptr` for `tb` without explicit template arguments.
inline HybridNnbChoice20
chooseHybridNnbMove20(const Board20 &board, int curPiece, int gravity, double gamma,
                      DiscountMode discountMode, std::nullptr_t, const TinyDasNet *nn,
                      double safetyMargin, PlacementList &pl, const HybridNnbOptions20 &opts = {},
                      std::vector<ScoredNnbMove20> *scoredOut = nullptr) noexcept {
  return chooseHybridNnbMove20<IndexedNnbTablebase>(
      board, curPiece, gravity, gamma, discountMode,
      static_cast<const IndexedNnbTablebase *>(nullptr), nn, safetyMargin, pl, opts, scoredOut);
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

// ---------------- On-Policy NNB Distillation Sampler ----------------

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
// Uses bijective (g * 37) % 100 game assignment and fixed-size game batches merged in exact game
// order so output decisions and stats are bit-identical across thread counts (1T == MT).
inline void sampleDistillDatasetNnb20(const IndexedNnbTablebase &tb, const TinyDasNet *guideNn,
                                      const NnbDistillSampleConfig20 &cfg,
                                      std::vector<LabeledDecision20> &outData,
                                      NnbDistillSampleStats20 &statsOut) {
  outData.clear();
  statsOut = {};
  if (!tb.isLoaded() || cfg.numGames <= 0 || cfg.maxDecisions <= 0) {
    return;
  }
  const bool hasGuide = (guideNn != nullptr && guideNn->isLoaded());
  if (guideNn != nullptr
      && (guideNn->isFiniteHorizon()
          || guideNn->playMode != PlayMode::NoNextBox
          || (hasGuide && !nnLevelMatches(*guideNn, tb.level())))) {
    return;
  }
  const int gravity = getGravity20(tb.level());
  const double gamma = tb.gamma();
  const DiscountMode discountMode = tb.discountMode();
  const RngMode rngMode = tb.rngMode();
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);
  const double guideMargin = std::max(0.0, cfg.rolloutMargin);
  const int threads = std::max(1, std::min(cfg.numThreads, cfg.numGames));

  const int dangerBuckets =
      std::clamp(static_cast<int>(std::llround(cfg.dangerFrac * 100.0)), 0, 100);
  const int recoverBuckets =
      std::clamp(static_cast<int>(std::llround(cfg.recoverFrac * 100.0)), 0, 100 - dangerBuckets);

  const int chunkGames = std::max(64, threads * 4);
  constexpr double tieEps = 1e-12;
  std::vector<std::vector<LabeledDecision20>> perGame(static_cast<size_t>(chunkGames));
  outData.reserve(static_cast<size_t>(cfg.maxDecisions));

  detail::PersistentWorkerPool pool(threads);
  for (int baseG = 0; baseG < cfg.numGames && static_cast<int>(outData.size()) < cfg.maxDecisions;
       baseG += chunkGames) {
    const int batchCount = std::min(chunkGames, cfg.numGames - baseG);
    const int activeThreads = std::min(threads, batchCount);
    for (int i = 0; i < batchCount; ++i) {
      perGame[static_cast<size_t>(i)].clear();
    }

    std::atomic<int> nextBi{0};
    pool.run([&](int tid) {
      if (tid >= activeThreads) {
        return;
      }
      std::vector<ScoredNnbMove20> scored;
      scored.reserve(MAX_PLACEMENTS);
      std::vector<LabeledMoveCand20> candsBuf;
      candsBuf.reserve(MAX_PLACEMENTS);
      PlacementList pl;
      uint16_t afterRows[BOARD_ROWS];
      uint16_t bestGroundedRows[BOARD_ROWS];
      uint16_t bestAllOutRows[BOARD_ROWS];

      for (;;) {
        const int bi = nextBi.fetch_add(1, std::memory_order_relaxed);
        if (bi >= batchCount) {
          break;
        }
        const int g = baseG + bi;
        auto &gameData = perGame[static_cast<size_t>(bi)];
        const int bucket = static_cast<int>((static_cast<uint64_t>(g) * 37ULL) % 100ULL);
        const bool isDanger = (bucket < dangerBuckets);
        const bool isRecover = (!isDanger && bucket < dangerBuckets + recoverBuckets);
        const double eps = isDanger ? cfg.dangerEps : (isRecover ? cfg.recoverEps : 0.0);

        Rng rng(cfg.baseSeed + static_cast<uint64_t>(g) * 1009ULL);
        Board20 board = Board20::empty();
        int curPiece = rng.sampleOpeningPiece(rngMode);
        int totalLines = 0;

        for (int step = 0;
             step < cfg.maxPiecesPerGame && static_cast<int>(gameData.size()) < cfg.maxDecisions;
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

          LabeledDecision20 dec{};
          std::memcpy(dec.rows.data(), board.rows(), sizeof(uint16_t) * BOARD_ROWS);
          dec.curPiece = curPiece;
          dec.nextPiece = -1;
          dec.vStarDim = NUM_PIECES;
          dec.sampleWeight = 1.0f;

          BoardKey parentKey{};
          if (encodeBoardKey(board.rows(), parentKey, board.topNonEmptyRow)) {
            const uint32_t pid = tb.findBoardId(parentKey);
            if (pid != INVALID_BOARD_ID) {
              dec.boardInTb = true;
              tb.copyPieceValuesById(pid, dec.vStar.data());
            }
          }

          candsBuf.clear();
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

              LabeledMoveCand20 cand{};
              std::memcpy(cand.afterRows.data(), afterRows, sizeof(afterRows));
              cand.linesCleared = lc;
              cand.outIdx = static_cast<uint8_t>(curPiece);
              cand.superviseChildVal = true;
              cand.isTerminal = false;
              cand.childValTarget = cont;
              cand.qStar = q;
              candsBuf.push_back(cand);
              anyChildSup = true;
              if (q < minQ) {
                minQ = q;
              }
              if (q > maxQ) {
                maxQ = q;
              }
            } else if (!fitsKey || !anyPieceHasLegalMove10Hz(afterRows, gravity)) {
              // Exact terminal / unrepresentable child: supervise 0.0 continuation & exact reward.
              LabeledMoveCand20 cand{};
              std::memcpy(cand.afterRows.data(), afterRows, sizeof(afterRows));
              cand.linesCleared = lc;
              cand.outIdx = static_cast<uint8_t>(curPiece);
              cand.superviseChildVal = true;
              cand.isTerminal = true;
              cand.childValTarget = 0.0;
              cand.qStar = rew;
              candsBuf.push_back(cand);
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

          dec.bestQStar = candsBuf.empty() ? 0.0 : maxQ;
          dec.hasRankingSignal = (candsBuf.size() >= 2U) && (maxQ > minQ + 1e-9);
          if (dec.boardInTb || anyChildSup || dec.hasRankingSignal) {
            dec.moves.assign(candsBuf.begin(), candsBuf.end());
            gameData.push_back(std::move(dec));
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
    });

    for (int i = 0; i < batchCount && static_cast<int>(outData.size()) < cfg.maxDecisions; ++i) {
      ++statsOut.gamesSimulated;
      for (auto &d : perGame[static_cast<size_t>(i)]) {
        if (static_cast<int>(outData.size()) >= cfg.maxDecisions) {
          break;
        }
        outData.push_back(std::move(d));
      }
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

// ---------------- Fused NNB Out-of-TB Relabel Classifier & Pure-Bellman Labeler ----------------

enum class NnbRelabelOutcome : uint8_t {
  Unplayable = 0,
  SkippedInTb = 1,
  Kept = 2,
};

struct NnbRelabelBellmanMove20 {
  uint16_t afterRows[BOARD_ROWS] = {};
  uint8_t linesCleared = 0U;
  bool isTerminal = false;
  double contGrounded = 0.0;
  double contNonNeg = 0.0;
  float contBellman = 0.0f;
  float qBellman = 0.0f;
};

struct NnbRelabelBellmanResult20 {
  NnbRelabelOutcome outcome = NnbRelabelOutcome::Unplayable;
  uint8_t crisisTier = 0U;
  float vParentBellman = 0.0f;
};

inline uint8_t classifyNnbCrisisTier20(const HybridNnbChoice20 &ch) noexcept {
  if (ch.usedPly2 && !ch.ply2HasTbBranch) {
    return (ch.usedPly3 && !ch.ply3HasTbBranch) ? 3U : 2U;
  }
  return 1U;
}

// Single-pass NNB relabel classifier + pure-Bellman labeler (bit-exact parity with
// `chooseHybridNnbMove20` + 1-ply/2-ply-beam Bellman labeling):
//   - Checks ply-1 TB hits once (returning SkippedInTb with zero NNUE evals if any hit).
//   - Runs Stage-1 2-ply expectimax once for both Tier 1/2/3 classification (preserving
//     `SPAWN_DEATH_RAW_PENALTY` on terminal ply-1 moves for exact raw tie-breaking) and Tier 1/3
//     Bellman labels.
//   - Runs `evalPostLockExpectimax2PlyBeam` only when classified as Tier 2 with `tier2Ply3K2 > 0`.
template <typename NnbTbType>
inline NnbRelabelBellmanResult20 classifyAndLabelNnbBellman20(
    const Board20 &board, int curPiece, int gravity, const StepDiscountTable20 &disc,
    const NnbTbType &tb, const TinyDasNet &nn, double outMargin, int ply3BeamK1, int ply3BeamK2,
    int tier2Ply3K2, PlacementList &pl, std::vector<NnbRelabelBellmanMove20> &movesOut) {
  NnbRelabelBellmanResult20 out{};
  movesOut.clear();
  if (!tb.isLoaded() || !nn.isLoaded() || curPiece < 0 || curPiece >= NUM_PIECES) {
    return out;
  }
  findPlacements10Hz(board, curPiece, gravity, pl);
  if (pl.count < 2) {
    return out;
  }

  movesOut.resize(static_cast<size_t>(pl.count));
  uint16_t afterRows[BOARD_ROWS];
  for (int m = 0; m < pl.count; ++m) {
    const CompactPlacement &p = pl.data[m];
    const uint8_t lc = applyPlacement20(board, curPiece, p.rot, p.x, p.y, afterRows);
    const int sr =
        (lc == 0)
            ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;
    BoardKey ak{};
    if (encodeBoardKey(afterRows, ak, sr) && tb.findBoardId(ak) != INVALID_BOARD_ID) {
      out.outcome = NnbRelabelOutcome::SkippedInTb;
      movesOut.clear();
      return out;
    }
    auto &mv = movesOut[static_cast<size_t>(m)];
    mv = {};
    std::memcpy(mv.afterRows, afterRows, sizeof(mv.afterRows));
    mv.linesCleared = lc;
  }

  HybridNnbOptions20 searchOpts{};
  searchOpts.allOutPly2TopK = ALL_OUT_PLY2_ALL_MOVES;
  searchOpts.allOutPly3BeamK1 = ply3BeamK1;
  searchOpts.allOutPly3BeamK2 = ply3BeamK2;
  detail::HybridSearchCtx20<NnbTbType> ctx{};
  ctx.disc = disc;
  ctx.tb = &tb;
  ctx.nn = &nn;
  ctx.opts = &searchOpts;
  ctx.clampedMargin = std::max(0.0, outMargin);
  ctx.gravity = gravity;
  ctx.modelRng = tb.rngMode();
  ctx.hasTb = true;
  ctx.hasNn = true;
  ctx.needKey = true;
  ctx.finiteMargin = true;

  const int k1Cap = std::min(pl.count, std::min(std::max(1, ply3BeamK1), MAX_PLY3_BEAM_K1));
  const int k2Cap = std::min(std::max(1, ply3BeamK2), MAX_PLY3_BEAM_K2);
  detail::PlyCandWinner20 topG[MAX_PLY3_BEAM_K1];
  detail::PlyNonNegCand20 topNN[MAX_PLY3_BEAM_K1];
  uint16_t stage1Idxs[MAX_PLY3_BEAM_K1];
  int topGCount = 0;
  int topNNCount = 0;

  bool anyCandHitTb2 = false;
  detail::PlyCandWinner20 bestG = detail::PlyCandWinner20::worst();
  detail::PlyCandWinner20 bestNN = detail::PlyCandWinner20::worst();

  for (int m = 0; m < pl.count; ++m) {
    auto &mv = movesOut[static_cast<size_t>(m)];
    const double rew1 = REWARD_NORM_TETRIS[mv.linesCleared];
    const double dFac1 = disc.f[mv.linesCleared];
    detail::PostLockExpectimax20 ex{};
    if (!anyPieceHasLegalMove10Hz(mv.afterRows, gravity)) {
      mv.isTerminal = true;
      mv.contGrounded = 0.0;
      mv.contNonNeg = 0.0;
      for (int n = 0; n < NUM_PIECES; ++n) {
        const double wn = pieceTransitionProb(ctx.modelRng, curPiece, n);
        if (wn > 0.0) {
          ex.expRaw += wn * detail::SPAWN_DEATH_RAW_PENALTY;
        }
      }
    } else {
      const Board20 b1 = Board20::fromRows(mv.afterRows);
      ex = detail::evalPostLockExpectimax1Ply(b1, curPiece, ctx);
      mv.contGrounded = std::max(0.0, ex.expGrounded);
      mv.contNonNeg = std::max(0.0, ex.expNonNeg);
    }
    const detail::PlyCandWinner20 cand{rew1 + dFac1 * ex.expGrounded, rew1 + dFac1 * ex.expNonNeg,
                                       rew1 + dFac1 * ex.expRaw,      m,
                                       static_cast<uint16_t>(m),      ex.anyBestTb};
    if (ex.anyBestTb) {
      anyCandHitTb2 = true;
    }
    if (m == 0 || detail::betterPlyGrounded20(cand, bestG)) {
      bestG = cand;
    }
    if (m == 0 || detail::betterPlyNonNeg20(cand, bestNN)) {
      bestNN = cand;
    }
    detail::insertTopK20(topG, topGCount, k1Cap, cand, detail::strictBetterPlyGrounded20);
    detail::insertTopK20(
        topNN, topNNCount, k1Cap,
        detail::PlyNonNegCand20{cand.nonNeg, cand.raw, static_cast<uint16_t>(m), cand.rank},
        detail::strictBetterPlyNonNeg20);
  }

  const detail::PlyCandWinner20 &win = anyCandHitTb2 ? bestG : bestNN;
  uint8_t tier = 1U;
  if (!win.hitTb) {
    const uint16_t winIdx = static_cast<uint16_t>(win.idx);
    const int srcCount = anyCandHitTb2 ? topGCount : topNNCount;
    int outCount = 0;
    stage1Idxs[outCount++] = winIdx;
    for (int i = 0; i < srcCount && outCount < k1Cap; ++i) {
      const uint16_t candIdx = anyCandHitTb2 ? static_cast<uint16_t>(topG[i].idx) : topNN[i].idx;
      if (candIdx != winIdx) {
        stage1Idxs[outCount++] = candIdx;
      }
    }
    HybridNnbChoice20 ply3Choice{};
    ply3Choice.usedPly2 = true;
    ply3Choice.ply2HasTbBranch = false;
    detail::refineAllOutMovePly3Beam(board, curPiece, ctx, pl, stage1Idxs, outCount, k2Cap,
                                     ply3Choice);
    tier = classifyNnbCrisisTier20(ply3Choice);
  }

  bool anyMoveHitTb = anyCandHitTb2;
  if (tier == 2U && tier2Ply3K2 > 0) {
    anyMoveHitTb = false;
    for (int m = 0; m < pl.count; ++m) {
      auto &mv = movesOut[static_cast<size_t>(m)];
      if (mv.isTerminal) {
        continue;
      }
      const Board20 b1 = Board20::fromRows(mv.afterRows);
      const auto ex = detail::evalPostLockExpectimax2PlyBeam(b1, curPiece, ctx, tier2Ply3K2);
      mv.contGrounded = std::max(0.0, ex.expGrounded);
      mv.contNonNeg = std::max(0.0, ex.expNonNeg);
      if (ex.anyBestTb) {
        anyMoveHitTb = true;
      }
    }
  }

  float bestBellmanQ = 0.0f;
  for (int m = 0; m < pl.count; ++m) {
    auto &mv = movesOut[static_cast<size_t>(m)];
    const double rew = REWARD_NORM_TETRIS[mv.linesCleared];
    const double dFac = disc.f[mv.linesCleared];
    const double cont = mv.isTerminal ? 0.0 : (anyMoveHitTb ? mv.contGrounded : mv.contNonNeg);
    mv.contBellman = static_cast<float>(std::max(0.0, cont));
    mv.qBellman = static_cast<float>(std::max(0.0, rew + dFac * cont));
    if (m == 0 || mv.qBellman > bestBellmanQ) {
      bestBellmanQ = mv.qBellman;
    }
  }

  out.outcome = NnbRelabelOutcome::Kept;
  out.crisisTier = tier;
  out.vParentBellman = bestBellmanQ;
  return out;
}

} // namespace das

#endif // DAS_TABLEBASE_NNB_SEARCH_20ROW_HPP
