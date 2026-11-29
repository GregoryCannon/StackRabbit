#ifndef DAS_TABLEBASE_RT_NN_BOUNDARY_20ROW_HPP
#define DAS_TABLEBASE_RT_NN_BOUNDARY_20ROW_HPP

// Frozen TinyDasNet soft boundary for the reaction-time solver and RT agents:
//   B(b', n, k) = max(0, V_nn(b', n, k) - margin), and 0 when piece n cannot spawn on b'.
// 7-output nets are broadcast across DAS buckets; 7 * K-output nets are read per bucket.

#include "nnue_20row.hpp"
#include "solver_rt_20row.hpp"
#include "tablebase_fh_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace das {

// True when `net` can supply values for `numBuckets` DAS buckets.
inline bool nnSupportsDasBuckets(const TinyDasNet &net, int numBuckets) noexcept {
  return isValidDasBucketCount(numBuckets)
         && net.isLoaded()
         && (net.outDim == NUM_PIECES || net.outDim == NUM_PIECES * numBuckets);
}

// Raw (un-margined, un-gated) NN predictions in [n * K + k] layout.
inline void evalNnRtRow(const TinyDasNet &net, const uint16_t rows[BOARD_ROWS], int numBuckets,
                        float out[MAX_RT_VALUES_PER_BOARD],
                        const float horizon[3] = nullptr) noexcept {
  if (!nnSupportsDasBuckets(net, numBuckets)) {
    const int nOut = (numBuckets > 0 && numBuckets <= MAX_DAS_BUCKETS) ? (NUM_PIECES * numBuckets)
                                                                       : MAX_RT_VALUES_PER_BOARD;
    for (int o = 0; o < nOut; ++o)
      out[o] = 0.0f;
    return;
  }
  if (net.outDim == NUM_PIECES) {
    float v[NUM_PIECES];
    net.evalAll(rows, v, horizon);
    for (int n = 0; n < NUM_PIECES; ++n)
      for (int k = 0; k < numBuckets; ++k)
        out[n * numBuckets + k] = v[n];
    return;
  }
  net.evalAllRt(rows, out, horizon);
}

struct NnSoftBoundaryEvalRt20 {
  static constexpr bool enabled = true;
  const TinyDasNet *net = nullptr;
  double margin = 0.15;

  void evalRowRt(const uint16_t afterRows[BOARD_ROWS], int numBuckets,
                 double outCont[MAX_RT_VALUES_PER_BOARD]) const noexcept {
    const int vpb = NUM_PIECES * numBuckets;
    if (net == nullptr || !nnSupportsDasBuckets(*net, numBuckets) || !std::isfinite(margin)) {
      for (int o = 0; o < vpb; ++o)
        outCont[o] = 0.0;
      return;
    }
    const double m = std::max(0.0, margin);
    float v[MAX_RT_VALUES_PER_BOARD];
    evalNnRtRow(*net, afterRows, numBuckets, v);
    const bool topClear = ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
    const Board20 bAfter = topClear ? Board20::empty() : Board20::fromRows(afterRows);
    for (int n = 0; n < NUM_PIECES; ++n) {
      const bool canSpawn = topClear || !collides20(bAfter, n, SPAWN_COL, PIECES_20[n].initialY, 0);
      for (int k = 0; k < numBuckets; ++k) {
        const int o = n * numBuckets + k;
        const double pred = static_cast<double>(v[o]);
        outCont[o] = (canSpawn && std::isfinite(pred) && pred > m) ? (pred - m) : 0.0;
      }
    }
  }
};

// Single-(piece, bucket) raw NN prediction; broadcasts 7-output nets across all buckets.
inline float evalNnPieceBucket(const TinyDasNet &net, const uint16_t rows[BOARD_ROWS], int piece,
                               int bucket, int numBuckets,
                               const float horizon[3] = nullptr) noexcept {
  if (!nnSupportsDasBuckets(net, numBuckets)
      || piece < 0
      || piece >= NUM_PIECES
      || bucket < 0
      || bucket >= numBuckets) {
    return 0.0f;
  }
  if (net.outDim == NUM_PIECES) {
    return net.evalPiece(rows, piece, horizon);
  }
  return net.evalPieceBucket(rows, piece, bucket, horizon);
}

// Expected NN value over the next piece when `curPiece`'s lock leaves the next piece in `bucket`.
// Uses TinyDasNet::evalBucket so only the 7 Layer-3 outputs for `bucket` are computed.
inline double evalNnNextPieceExpectedRt(const TinyDasNet &net, const uint16_t rows[BOARD_ROWS],
                                        RngMode mode, int curPiece, int bucket, int numBuckets,
                                        const float horizon[3] = nullptr) noexcept {
  if (!nnSupportsDasBuckets(net, numBuckets)
      || curPiece < 0
      || curPiece >= NUM_PIECES
      || bucket < 0
      || bucket >= numBuckets) {
    return 0.0;
  }
  float v7[NUM_PIECES];
  net.evalBucket(rows, bucket, numBuckets, v7, horizon);
  double acc = 0.0;
  for (int nx = 0; nx < NUM_PIECES; ++nx) {
    const double val = std::max(0.0, static_cast<double>(v7[nx]));
    acc += pieceTransitionProb(mode, curPiece, nx) * val;
  }
  return acc;
}

// Estimates E[V_stat(empty, full)] directly from a stationary NNUE when no stationary TB header is
// available (avoids loading a redundant 1+ GB stationary TB just for its empty-board scale).
inline double evalNnEmptyBoardExpectedRt(const TinyDasNet &net, int numBuckets,
                                         RngMode rngMode) noexcept {
  if (!nnSupportsDasBuckets(net, numBuckets) || net.isHorizonNormalized) {
    return 0.0;
  }
  uint16_t emptyRows[BOARD_ROWS] = {};
  float nnRow[MAX_RT_VALUES_PER_BOARD] = {};
  evalNnRtRow(net, emptyRows, numBuckets, nnRow);
  double acc = 0.0;
  for (int c = 0; c < NUM_PIECES; ++c) {
    const double v = static_cast<double>(nnRow[rtValueIndex(c, numBuckets - 1, numBuckets)]);
    if (std::isfinite(v) && v > 0.0) {
      acc += openingPieceProb(rngMode, c) * v;
    }
  }
  return acc;
}

namespace detail {

// 2-ply standalone NN reply value using DasRtMoveTables from (b2, nextPiece, startBucket),
// feeding each ply-2 placement's ending DAS bucket into the 3rd-piece NN expectation.
inline double bestReplyNn2PlyRt20(const Board20 &b2, int nextPiece, int startBucket, int numBuckets,
                                  const DasRtMoveTables &tables, const StepDiscountTable20 &disc,
                                  const TinyDasNet &net, RngMode mode, DasMoveList &pl2) noexcept {
  if (!nnSupportsDasBuckets(net, numBuckets)
      || nextPiece < 0
      || nextPiece >= NUM_PIECES
      || startBucket < 0
      || startBucket >= numBuckets) {
    return 0.0;
  }
  const int repDas = dasBucketRepresentativeCharge(startBucket, numBuckets);
  tables.searchMoves(b2, nextPiece, DasStartState::spawn(nextPiece, repDas), pl2);
  if (pl2.count == 0) {
    return 0.0;
  }
  uint16_t after2[BOARD_ROWS];
  double best2 = -std::numeric_limits<double>::infinity();
  for (int i = 0; i < pl2.count; ++i) {
    const DasLockMove &p = pl2.data[i];
    const uint8_t lc2 = applyPlacement20(b2, nextPiece, p.rot, p.x, p.y, after2);
    const int k2 = dasChargeToBucket(p.dasChargeAfter, numBuckets);
    const double sc2 =
        REWARD_NORM_TETRIS[lc2]
        + disc.f[lc2] * evalNnNextPieceExpectedRt(net, after2, mode, nextPiece, k2, numBuckets);
    if (sc2 > best2) {
      best2 = sc2;
    }
  }
  return best2;
}

inline double bestReplyNn2PlyRt20(const uint16_t afterRows[BOARD_ROWS], int nextPiece,
                                  int startBucket, int numBuckets, const DasRtMoveTables &tables,
                                  double gamma, const TinyDasNet &net, RngMode mode,
                                  DasMoveList &pl2,
                                  DiscountMode discountMode = DiscountMode::PerPiece) noexcept {
  const Board20 b2 = Board20::fromRows(afterRows);
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);
  return bestReplyNn2PlyRt20(b2, nextPiece, startBucket, numBuckets, tables, disc, net, mode, pl2);
}

// 3-ply Top-K standalone NN reply value using DasRtMoveTables, threading exact ending DAS buckets
// from ply 1 -> ply 2 -> ply 3.
inline double bestReplyNn3PlyTopKRt20(const uint16_t afterRows[BOARD_ROWS], int nextPiece,
                                      int startBucket, int numBuckets,
                                      const DasRtMoveTables &tables, double gamma,
                                      const TinyDasNet &net, RngMode mode,
                                      int topK = NN_DEFAULT_3PLY_TOPK,
                                      DiscountMode discountMode = DiscountMode::PerPiece) noexcept {
  if (!nnSupportsDasBuckets(net, numBuckets)
      || nextPiece < 0
      || nextPiece >= NUM_PIECES
      || startBucket < 0
      || startBucket >= numBuckets) {
    return 0.0;
  }
  const Board20 b2 = Board20::fromRows(afterRows);
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);
  DasMoveList pl2;
  if (topK <= 0) {
    return bestReplyNn2PlyRt20(b2, nextPiece, startBucket, numBuckets, tables, disc, net, mode,
                               pl2);
  }
  const int repDas = dasBucketRepresentativeCharge(startBucket, numBuckets);
  tables.searchMoves(b2, nextPiece, DasStartState::spawn(nextPiece, repDas), pl2);
  if (pl2.count == 0) {
    return 0.0;
  }

  struct Ply2RtCand {
    double sc;
    int idx;
    uint8_t lc;
    uint8_t bucketAfter;
    uint16_t rows[BOARD_ROWS];
  };
  Ply2RtCand cands[DAS_MAX_LOCK_MOVES];
  for (int i = 0; i < pl2.count; ++i) {
    const DasLockMove &p = pl2.data[i];
    cands[i].idx = i;
    cands[i].lc = applyPlacement20(b2, nextPiece, p.rot, p.x, p.y, cands[i].rows);
    const int k2 = dasChargeToBucket(p.dasChargeAfter, numBuckets);
    cands[i].bucketAfter = static_cast<uint8_t>(k2);
    cands[i].sc =
        REWARD_NORM_TETRIS[cands[i].lc]
        + disc.f[cands[i].lc]
              * evalNnNextPieceExpectedRt(net, cands[i].rows, mode, nextPiece, k2, numBuckets);
  }
  const int keep = std::min(pl2.count, topK);
  if (keep < pl2.count) {
    std::partial_sort(cands, cands + keep, cands + pl2.count,
                      [](const Ply2RtCand &a, const Ply2RtCand &b) {
                        return (a.sc != b.sc) ? (a.sc > b.sc) : (a.idx < b.idx);
                      });
  }

  DasMoveList pl3;
  double best2 = -std::numeric_limits<double>::infinity();
  for (int k = 0; k < keep; ++k) {
    const Board20 bCand = Board20::fromRows(cands[k].rows);
    const int k2 = static_cast<int>(cands[k].bucketAfter);
    double expPly3 = 0.0;
    for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
      const double b3 =
          bestReplyNn2PlyRt20(bCand, p3, k2, numBuckets, tables, disc, net, mode, pl3);
      expPly3 += pieceTransitionProb(mode, nextPiece, p3) * b3;
    }
    const double sc2 = REWARD_NORM_TETRIS[cands[k].lc] + disc.f[cands[k].lc] * expPly3;
    if (sc2 > best2) {
      best2 = sc2;
    }
  }
  return best2;
}

// 2-ply Hybrid OUT -> TB2 / NN evaluation for `nextPiece` on `b20` across all starting DAS buckets
// set in `bucketMask`. Evaluates highest bucket first and caches per-ply-2-cell (rot2, x2, y2)
// transitions, TB lookups, and NN expectations so shared ply-2 cells across buckets are evaluated
// at most once.
template <typename RtTbType>
inline void bestReplyHybrid2PlyRtMultiBucket20(
    const Board20 &b20, int nextPiece, uint8_t bucketMask, int numBuckets,
    const DasRtMoveTables &tables, const StepDiscountTable20 &disc, const RtTbType *rtTb,
    const TinyDasNet *nn, double safetyMargin, RngMode mode, DasMoveList &pl, bool &alreadyGrounded,
    Ply2HybridEval20 outByBucket[MAX_DAS_BUCKETS]) noexcept {
  for (int kb = 0; kb < numBuckets; ++kb) {
    outByBucket[kb] = Ply2HybridEval20{};
  }
  if (nextPiece < 0
      || nextPiece >= NUM_PIECES
      || !isValidDasBucketCount(numBuckets)
      || bucketMask == 0U) {
    return;
  }

  const bool hasTb = (rtTb != nullptr && rtTb->isLoaded());
  const bool hasNn = (nn != nullptr && nnSupportsDasBuckets(*nn, numBuckets));
  const bool finiteMargin = std::isfinite(safetyMargin);
  const double clampedMargin = finiteMargin ? std::max(0.0, safetyMargin) : 0.0;
  const double tieEps = 1e-12;
  const bool multiBucket = (bucketMask & (bucketMask - 1U)) != 0U;

  struct CachedPly2Cell {
    uint8_t lc = 0;
    uint8_t hitTb = 0;
    uint8_t nnFilledMask = 0;
    double qTb[MAX_DAS_BUCKETS] = {};
    double qGroundedNn[MAX_DAS_BUCKETS] = {};
    double qAllOutNn[MAX_DAS_BUCKETS] = {};
  };
  int16_t slotOf[rt_detail::LockMoveTable::TOTAL];
  if (multiBucket) {
    std::fill(std::begin(slotOf), std::end(slotOf), static_cast<int16_t>(-1));
  }
  CachedPly2Cell cache[DAS_MAX_LOCK_MOVES];
  int numCached = 0;

  uint16_t after2[BOARD_ROWS];
  float tbRow[MAX_RT_VALUES_PER_BOARD];

  // Iterate from highest bucket down to lowest so full DAS (most likely to hit TB2) runs first.
  for (int kb = numBuckets - 1; kb >= 0; --kb) {
    if (((bucketMask >> kb) & 1U) == 0U) {
      continue;
    }
    Ply2HybridEval20 &res = outByBucket[kb];
    const int repDas = dasBucketRepresentativeCharge(kb, numBuckets);
    tables.searchMoves(b20, nextPiece, DasStartState::spawn(nextPiece, repDas), pl);
    if (pl.count == 0) {
      continue;
    }
    res.hasMove = true;
    const bool needOutNn = hasNn && (!alreadyGrounded || finiteMargin);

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
      const int k2 = dasChargeToBucket(p.dasChargeAfter, numBuckets);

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
          const double rew2 = REWARD_NORM_TETRIS[lc2];
          qGrounded = rew2;
          qAllOut = rew2;
          if (needOutNn) {
            if (((ce.nnFilledMask >> k2) & 1U) == 0U) {
              applyPlacement20(b20, nextPiece, p.rot, p.x, p.y, after2);
              const double dFac2 = disc.f[lc2];
              const double evNn =
                  evalNnNextPieceExpectedRt(*nn, after2, mode, nextPiece, k2, numBuckets);
              ce.qAllOutNn[k2] = rew2 + dFac2 * evNn;
              ce.qGroundedNn[k2] =
                  finiteMargin ? (rew2 + dFac2 * std::max(0.0, evNn - clampedMargin)) : rew2;
              ce.nnFilledMask = static_cast<uint8_t>(ce.nnFilledMask | (1U << k2));
            }
            qAllOut = ce.qAllOutNn[k2];
            qGrounded = ce.qGroundedNn[k2];
          }
        }
      } else {
        lc2 = applyPlacement20(b20, nextPiece, p.rot, p.x, p.y, after2);
        const double rew2 = REWARD_NORM_TETRIS[lc2];
        const double dFac2 = disc.f[lc2];
        const int sr =
            (lc2 == 0)
                ? std::max(0, std::min(static_cast<int>(b20.topNonEmptyRow), static_cast<int>(p.y)))
                : 0;
        BoardKey key2{};
        qGrounded = rew2;
        qAllOut = rew2;

        if (hasTb && encodeBoardKey(after2, key2, sr) && rtTb->lookup(key2, tbRow)) {
          hitTb = true;
          if (multiBucket && cellIdx >= 0 && numCached < DAS_MAX_LOCK_MOVES) {
            slot = static_cast<int16_t>(numCached++);
            slotOf[cellIdx] = slot;
            CachedPly2Cell &ce = cache[slot];
            ce.lc = lc2;
            ce.hitTb = 1;
            for (int kb2 = 0; kb2 < numBuckets; ++kb2) {
              double ev = 0.0;
              for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
                ev += pieceTransitionProb(mode, nextPiece, p3)
                      * static_cast<double>(tbRow[rtValueIndex(p3, kb2, numBuckets)]);
              }
              ce.qTb[kb2] = rew2 + dFac2 * ev;
            }
            qGrounded = ce.qTb[k2];
            qAllOut = qGrounded;
          } else {
            double evTb = 0.0;
            for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
              evTb += pieceTransitionProb(mode, nextPiece, p3)
                      * static_cast<double>(tbRow[rtValueIndex(p3, k2, numBuckets)]);
            }
            qGrounded = rew2 + dFac2 * evTb;
            qAllOut = qGrounded;
          }
        } else {
          if (needOutNn) {
            const double evNn =
                evalNnNextPieceExpectedRt(*nn, after2, mode, nextPiece, k2, numBuckets);
            qAllOut = rew2 + dFac2 * evNn;
            qGrounded = finiteMargin ? (rew2 + dFac2 * std::max(0.0, evNn - clampedMargin)) : rew2;
          }
          if (multiBucket && cellIdx >= 0 && numCached < DAS_MAX_LOCK_MOVES) {
            slot = static_cast<int16_t>(numCached++);
            slotOf[cellIdx] = slot;
            CachedPly2Cell &ce = cache[slot];
            ce.lc = lc2;
            ce.hitTb = 0;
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
      if (i == 0 || qAllOut > bestAllOut) {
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

// Deterministic (1T == MT) on-policy live-RT + DAS-bucket trajectory sampler for supervised
// multi-bucket NNUE distillation from an SRTBV004 tablebase.
template <typename RtTbType>
inline DistillDataset20 sampleDistillDatasetRt20(const RtTbType &tb, const DasRtMoveTables &tables,
                                                 const TinyDasNet *guideNn,
                                                 const DistillSampleConfig20 &cfg) {
  DistillDataset20 out{};
  if (!tb.isLoaded()
      || cfg.numGames <= 0
      || cfg.maxDecisions <= 0
      || (guideNn != nullptr && guideNn->isHorizonNormalized)) {
    return out;
  }
  const int K = tb.numDasBuckets();
  const int vpb = NUM_PIECES * K;
  const RngMode rngMode = tb.rngMode();
  const StepDiscountTable20 disc = StepDiscountTable20::make(tb.gamma(), tb.discountMode());
  const auto transProb = detail::buildTransitionProbMatrix(rngMode);
  const int threads = std::max(1, cfg.numThreads);
  const int dangerMod = std::clamp(static_cast<int>(std::lround(cfg.dangerFrac * 100.0)), 0, 100);
  const int recoverMod =
      std::clamp(static_cast<int>(std::lround(cfg.recoverFrac * 100.0)), 0, 100 - dangerMod);
  const int chunkGames = std::max(32, threads * 4);
  const bool hasGuide = (guideNn != nullptr && nnSupportsDasBuckets(*guideNn, K));

  out.decisions.reserve(static_cast<size_t>(cfg.maxDecisions));
  std::vector<std::vector<LabeledDecision20>> perGame(static_cast<size_t>(chunkGames));
  std::vector<uint64_t> perSteps(static_cast<size_t>(chunkGames), 0);
  std::vector<uint64_t> perSkipped(static_cast<size_t>(chunkGames), 0);
  detail::PersistentWorkerPool pool(threads);

  for (int baseG = 0;
       baseG < cfg.numGames && static_cast<int>(out.decisions.size()) < cfg.maxDecisions;
       baseG += chunkGames) {
    const int batchCount = std::min(chunkGames, cfg.numGames - baseG);
    for (int i = 0; i < batchCount; ++i) {
      perGame[static_cast<size_t>(i)].clear();
      perSteps[static_cast<size_t>(i)] = 0;
      perSkipped[static_cast<size_t>(i)] = 0;
    }

    std::atomic<int> nextLocal{0};
    pool.run([&](int /*tid*/) {
      auto ws = std::make_unique<RtDecisionWorkspace>();
      std::vector<std::array<uint16_t, BOARD_ROWS>> cellRows(RtDecisionWorkspace::MAX_CELLS);
      std::vector<int> bestBucketForCell(RtDecisionWorkspace::MAX_CELLS, 0);
      std::vector<uint8_t> cellIsGuidedOut(RtDecisionWorkspace::MAX_CELLS, 0);
      std::vector<double> inTbQ(hasGuide ? static_cast<size_t>(RtDecisionWorkspace::MAX_CELLS)
                                               * MAX_RT_VALUES_PER_BOARD
                                         : 0U,
                                0.0);
      std::vector<double> rawNnQ(hasGuide ? static_cast<size_t>(RtDecisionWorkspace::MAX_CELLS)
                                                * MAX_RT_VALUES_PER_BOARD
                                          : 0U,
                                 0.0);
      std::vector<LabeledMoveCand20> candsBuf;
      candsBuf.reserve(RtDecisionWorkspace::MAX_CELLS);
      std::vector<int> order(RtDecisionWorkspace::MAX_CELLS);
      float parentRow[MAX_RT_VALUES_PER_BOARD];
      float childRow[MAX_RT_VALUES_PER_BOARD];
      float nnRow[MAX_RT_VALUES_PER_BOARD];

      while (true) {
        const int local = nextLocal.fetch_add(1, std::memory_order_relaxed);
        if (local >= batchCount)
          break;
        const int g = baseG + local;
        const int gMod = static_cast<int>((static_cast<uint64_t>(g) * 37ULL) % 100ULL);
        const bool isDanger = (gMod < dangerMod);
        const bool isRecover = (!isDanger && gMod < dangerMod + recoverMod);
        const double eps = isDanger ? cfg.dangerEpsilon : (isRecover ? cfg.recoverEpsilon : 0.0);

        Rng rng(cfg.baseSeed + static_cast<uint64_t>(g) * 1009ULL);
        int curP = rng.sampleOpeningPiece(rngMode);
        int nextP = rng.sampleNextPiece(rngMode, curP);
        int bucket = K - 1;
        Board20 board = Board20::empty();
        auto &gameVec = perGame[static_cast<size_t>(local)];
        uint64_t steps = 0;
        uint64_t skipped = 0;

        for (int step = 0; step < cfg.maxPiecesPerGame; ++step) {
          const int repDas = dasBucketRepresentativeCharge(bucket, K);
          ws->search(tables, board, curP, &repDas, 1);
          const int nCells = ws->numCells();
          if (nCells == 0)
            break;

          // Record the best ending DAS bucket reaching each unique lock cell.
          const DasRtSearchResult &sr = ws->result(0);
          for (int i = 0; i < nCells; ++i) {
            bestBucketForCell[static_cast<size_t>(i)] = 0;
          }
          for (int e = 0; e < sr.numEarlyMoves; ++e) {
            const int cl = ws->localCellOf(0, sr.earlyMoves[e].cellIdx);
            const int kb = dasChargeToBucket(sr.earlyMoves[e].dasAfter, K);
            if (kb > bestBucketForCell[static_cast<size_t>(cl)]) {
              bestBucketForCell[static_cast<size_t>(cl)] = kb;
            }
          }
          const int totalAdjEdges = sr.adjMoveOffset[sr.numAdjStates];
          for (int e = 0; e < totalAdjEdges; ++e) {
            const int cl = ws->localCellOf(0, sr.adjEdges[e].cellIdx);
            const int kb = dasChargeToBucket(sr.adjEdges[e].dasAfter, K);
            if (kb > bestBucketForCell[static_cast<size_t>(cl)]) {
              bestBucketForCell[static_cast<size_t>(cl)] = kb;
            }
          }

          double bestQ = -std::numeric_limits<double>::infinity();
          double minQ = std::numeric_limits<double>::infinity();
          bool hasTerminalCand = false;
          bool anyInTb = false;
          candsBuf.clear();

          for (int i = 0; i < nCells; ++i) {
            auto &afterRows = cellRows[static_cast<size_t>(i)];
            const uint8_t lc = ws->computeAfterRows(board, curP, i, afterRows.data());
            const double rew = REWARD_NORM_TETRIS[lc];
            const double dFac = disc.f[lc];
            const int startRow = (lc == 0)
                                     ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                            static_cast<int>(ws->cell(i).y)))
                                     : 0;
            BoardKey afterKey;
            const bool fitsKey = encodeBoardKey(afterRows.data(), afterKey, startRow);
            const bool inTb = fitsKey && tb.lookup(afterKey, childRow);
            const int kb = bestBucketForCell[static_cast<size_t>(i)];
            const int outIdx = rtValueIndex(nextP, kb, K);
            double *qc = ws->q(i);
            cellIsGuidedOut[static_cast<size_t>(i)] = 0;

            if (inTb) {
              anyInTb = true;
              for (int o = 0; o < vpb; ++o) {
                qc[o] = rew + dFac * static_cast<double>(childRow[o]);
              }
              const double targetVal = static_cast<double>(childRow[outIdx]);
              const double qNext = rew + dFac * targetVal;
              LabeledMoveCand20 cand{};
              cand.afterRows = afterRows;
              cand.linesCleared = lc;
              cand.outIdx = static_cast<uint8_t>(outIdx);
              cand.qStar = qNext;
              cand.childValTarget = targetVal;
              candsBuf.push_back(cand);
              if (qNext > bestQ)
                bestQ = qNext;
              if (qNext < minQ)
                minQ = qNext;
            } else {
              for (int o = 0; o < vpb; ++o) {
                qc[o] = rew;
              }
              const bool topClear =
                  ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
              const Board20 bAfter =
                  topClear ? Board20::empty() : Board20::fromRows(afterRows.data());
              const bool nextCanPlay =
                  topClear || !collides20(bAfter, nextP, SPAWN_COL, PIECES_20[nextP].initialY, 0);
              if (!nextCanPlay && cfg.includeTerminalOutMoves) {
                hasTerminalCand = true;
                LabeledMoveCand20 cand{};
                cand.afterRows = afterRows;
                cand.linesCleared = lc;
                cand.outIdx = static_cast<uint8_t>(outIdx);
                cand.qStar = rew;
                cand.childValTarget = 0.0;
                candsBuf.push_back(cand);
                if (rew > bestQ)
                  bestQ = rew;
                if (rew < minQ)
                  minQ = rew;
              }
              if (hasGuide && fitsKey) {
                cellIsGuidedOut[static_cast<size_t>(i)] = 1;
                double *inDst = &inTbQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD];
                double *rawDst = &rawNnQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD];
                for (int o = 0; o < vpb; ++o) {
                  inDst[o] = rew;
                  rawDst[o] = rew;
                }
                evalNnRtRow(*guideNn, afterRows.data(), K, nnRow);
                for (int n = 0; n < NUM_PIECES; ++n) {
                  const bool canSpawn =
                      (n == nextP)
                          ? nextCanPlay
                          : (topClear
                             || !collides20(bAfter, n, SPAWN_COL, PIECES_20[n].initialY, 0));
                  if (!canSpawn)
                    continue;
                  for (int k = 0; k < K; ++k) {
                    const int o = rtValueIndex(n, k, K);
                    const double est = std::max(0.0, static_cast<double>(nnRow[o]));
                    rawDst[o] = rew + dFac * est;
                    inDst[o] = rew + dFac * std::max(0.0, est - cfg.rolloutMargin);
                  }
                }
              }
            }
          }

          if (hasGuide) {
            for (int i = 0; i < nCells; ++i) {
              if (cellIsGuidedOut[static_cast<size_t>(i)] == 0U)
                continue;
              const double *src = anyInTb
                                      ? &inTbQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD]
                                      : &rawNnQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD];
              std::memcpy(ws->q(i), src, static_cast<size_t>(vpb) * sizeof(double));
            }
          }

          const bool hasRank = (candsBuf.size() >= 2 && bestQ > minQ + 1e-9);
          if (!hasRank && !hasTerminalCand) {
            skipped++;
          } else {
            LabeledDecision20 sample{};
            std::memcpy(sample.rows.data(), board.rows(), sizeof(uint16_t) * BOARD_ROWS);
            sample.curPiece = curP;
            sample.nextPiece = nextP;
            sample.hasRankingSignal = hasRank;
            sample.vStarDim = static_cast<uint8_t>(vpb);
            BoardKey parentKey;
            if (encodeBoardKey(board.rows(), parentKey, board.topNonEmptyRow)
                && tb.lookup(parentKey, parentRow)) {
              sample.boardInTb = true;
              for (int o = 0; o < vpb; ++o) {
                sample.vStar[static_cast<size_t>(o)] = parentRow[o];
              }
            }
            sample.bestQStar = bestQ;
            sample.moves.assign(candsBuf.begin(), candsBuf.end());
            gameVec.push_back(std::move(sample));
          }

          // Advance rollout state (board, curP, nextP, bucket).
          int pickCell = 0;
          int pickBucket = bestBucketForCell[0];
          if (eps > 0.0 && nCells > 1 && rng.nextUniform01() < eps) {
            if (isDanger) {
              pickCell = rng.nextInt(nCells);
              pickBucket = bestBucketForCell[static_cast<size_t>(pickCell)];
            } else {
              for (int i = 0; i < nCells; ++i)
                order[static_cast<size_t>(i)] = i;
              const int hi = std::min(nCells, std::max(2, cfg.exploreTopK));
              std::partial_sort(
                  order.begin(), order.begin() + hi, order.begin() + nCells, [&](int a, int b) {
                    const double sa =
                        ws->q(a)[rtValueIndex(nextP, bestBucketForCell[static_cast<size_t>(a)], K)];
                    const double sb =
                        ws->q(b)[rtValueIndex(nextP, bestBucketForCell[static_cast<size_t>(b)], K)];
                    return (sa != sb) ? (sa > sb) : (a < b);
                  });
              pickCell = order[static_cast<size_t>(1 + rng.nextInt(hi - 1))];
              pickBucket = bestBucketForCell[static_cast<size_t>(pickCell)];
            }
          } else {
            const RtDecisionWorkspace::Choice ch =
                ws->chooseAction(0, K, transProb[static_cast<size_t>(curP)]);
            if (!ch.any)
              break;
            pickCell = ch.cellForNext[nextP];
            pickBucket = ch.bucketForNext[nextP];
          }
          board = Board20::fromRows(cellRows[static_cast<size_t>(pickCell)].data());
          bucket = pickBucket;
          steps++;
          curP = nextP;
          nextP = rng.sampleNextPiece(rngMode, curP);
        }

        perSteps[static_cast<size_t>(local)] = steps;
        perSkipped[static_cast<size_t>(local)] = skipped;
      }
    });

    for (int local = 0; local < batchCount; ++local) {
      out.totalSteps += perSteps[static_cast<size_t>(local)];
      out.skippedIncomplete += perSkipped[static_cast<size_t>(local)];
      for (auto &s : perGame[static_cast<size_t>(local)]) {
        if (static_cast<int>(out.decisions.size()) >= cfg.maxDecisions)
          break;
        out.decisions.push_back(std::move(s));
      }
      if (static_cast<int>(out.decisions.size()) >= cfg.maxDecisions)
        break;
    }
  }
  return out;
}

struct FhDistillSampleConfig20 {
  DistillSampleConfig20 base{};
  // Slices >= endgameStartLine (and danger-zone games with dangerEpsilon > 0) are kept at 100%;
  // other midgame steps keep 1 in every midgameKeepStride steps (staggered deterministically per
  // game) so tall endgame sell-outs and danger-zone recovery/top-out boards stay well-represented.
  int endgameStartLine = 215;
  int midgameKeepStride = 4;
  // Optional stationary E[V(0, full)] used when `guideNn` is a stationary SRNNV001 net (computed
  // directly from `guideNn` on an empty board when <= 0).
  double guideStatEmptyVal = 0.0;
};

// Deterministic (1T == MT) lockstep-line-band on-policy trajectory sampler for finite-horizon
// SRTBS001 tablebases. Advances games in narrow line-count bands so a multi-slice mmap (e.g. 41 GB
// across 100 slices) stays resident in RAM with ~1 sequential sweep per mega-batch, releasing
// Deterministic (1T == MT) lockstep-line-band on-policy trajectory sampler for finite-horizon
// SRTBS001 tablebases. Runs training and optional validation games together in ONE sequential
// sweep across line bands (prefetching upcoming slices via MADV_WILLNEED and releasing completed
// slices via sparse-anchor-safe adviseSlicesDontNeedBefore), keeping peak page-cache working set
// ~3.5 GB even for 41 GB 100-slice tables. Targets are normalized by E[V(0, full, L)] into
// [0, ~1.1] with exact featureVersion=2 horizon features [269..271].
template <typename FhTbType>
inline void sampleTrainAndValDistillFhRt20(const FhTbType &fhTb, const DasRtMoveTables &tables,
                                           const TinyDasNet *guideNn,
                                           const FhDistillSampleConfig20 &trainCfg,
                                           const FhDistillSampleConfig20 *valCfg,
                                           DistillDataset20 &trainOut, DistillDataset20 &valOut) {
  trainOut = DistillDataset20{};
  valOut = DistillDataset20{};
  const DistillSampleConfig20 &tBase = trainCfg.base;
  const bool wantTrain = (tBase.numGames > 0 && tBase.maxDecisions > 0);
  const bool wantVal =
      (valCfg != nullptr && valCfg->base.numGames > 0 && valCfg->base.maxDecisions > 0);
  if (!fhTb.isLoaded() || (!wantTrain && !wantVal)) {
    return;
  }
  const int K = fhTb.numDasBuckets();
  const int vpb = NUM_PIECES * K;
  const RngMode rngMode = fhTb.rngMode();
  const int minLines = fhTb.minLines();
  const int maxLines = fhTb.maxLines();
  const int terminalLines = fhTb.terminalLines();
  if (minLines < 0 || maxLines < minLines || terminalLines <= maxLines) {
    return;
  }

  const auto transProb = detail::buildTransitionProbMatrix(rngMode);
  const int threads = std::max(1, tBase.numThreads);
  const int dangerMod = std::clamp(static_cast<int>(std::lround(tBase.dangerFrac * 100.0)), 0, 100);
  const int recoverMod =
      std::clamp(static_cast<int>(std::lround(tBase.recoverFrac * 100.0)), 0, 100 - dangerMod);
  const int midgameStride = std::max(1, trainCfg.midgameKeepStride);
  const bool hasGuide = (guideNn != nullptr && nnSupportsDasBuckets(*guideNn, K));
  double guideStatEmpty =
      (std::isfinite(trainCfg.guideStatEmptyVal) && trainCfg.guideStatEmptyVal > 0.0)
          ? trainCfg.guideStatEmptyVal
          : 0.0;
  if (hasGuide && !guideNn->isHorizonNormalized && !(guideStatEmpty > 0.0)) {
    guideStatEmpty = evalNnEmptyBoardExpectedRt(*guideNn, K, rngMode);
  }
  const bool useGuide = hasGuide && (guideNn->isHorizonNormalized || guideStatEmpty > 0.0);

  // Precompute E[V(0, full, L)] and theoretical max score for L in [minLines .. maxLines].
  const int lineSpan = maxLines - minLines + 1;
  std::vector<double> emptyByOff(static_cast<size_t>(lineSpan), 0.0);
  std::vector<double> theoMaxByOff(static_cast<size_t>(lineSpan), 0.0);
  for (int l = minLines; l <= maxLines; ++l) {
    const size_t off = static_cast<size_t>(l - minLines);
    const double ev = fhTb.emptyBoardValueAt(l);
    emptyByOff[off] = (std::isfinite(ev) && ev > 0.0) ? ev : 0.0;
    theoMaxByOff[off] = fhTheoreticalMaxScore(l, terminalLines, 0.0);
  }

  constexpr int BAND_WIDTH = 4;
  constexpr int MAX_MEGA_BATCH_GAMES = 16384;
  const int totalTrainGames = wantTrain ? tBase.numGames : 0;
  const int totalValGames = wantVal ? valCfg->base.numGames : 0;

  struct GameSlot {
    Rng rng{0ULL};
    Board20 board = Board20::empty();
    int curP = 0;
    int nextP = 0;
    int bucket = 0;
    int lines = 0;
    int step = 0;
    int gameId = 0;
    bool isVal = false;
    bool isDanger = false;
    double eps = 0.0;
    bool alive = false;
    uint64_t steps = 0;
    uint64_t skipped = 0;
  };

  if (wantTrain) {
    trainOut.decisions.reserve(static_cast<size_t>(tBase.maxDecisions));
  }
  if (wantVal) {
    valOut.decisions.reserve(static_cast<size_t>(valCfg->base.maxDecisions));
  }
  detail::PersistentWorkerPool pool(threads);

  struct alignas(128) WorkerScratch {
    std::unique_ptr<RtDecisionWorkspace> ws;
    std::vector<std::array<uint16_t, BOARD_ROWS>> cellRows;
    std::vector<uint8_t> cellLc;
    std::vector<int> bestBucketForCell;
    std::vector<uint8_t> cellIsGuidedOut;
    std::vector<double> inTbQ;
    std::vector<double> rawNnQ;
    std::vector<LabeledMoveCand20> candsBuf;
    std::vector<int> order;
  };
  std::vector<WorkerScratch> workerScratch(static_cast<size_t>(threads));
  for (auto &w : workerScratch) {
    w.ws = std::make_unique<RtDecisionWorkspace>();
    w.cellRows.resize(RtDecisionWorkspace::MAX_CELLS);
    w.cellLc.resize(RtDecisionWorkspace::MAX_CELLS, 0);
    w.bestBucketForCell.resize(RtDecisionWorkspace::MAX_CELLS, 0);
    w.cellIsGuidedOut.resize(RtDecisionWorkspace::MAX_CELLS, 0);
    if (useGuide) {
      w.inTbQ.resize(static_cast<size_t>(RtDecisionWorkspace::MAX_CELLS) * MAX_RT_VALUES_PER_BOARD,
                     0.0);
      w.rawNnQ.resize(static_cast<size_t>(RtDecisionWorkspace::MAX_CELLS) * MAX_RT_VALUES_PER_BOARD,
                      0.0);
    }
    w.candsBuf.reserve(RtDecisionWorkspace::MAX_CELLS);
    w.order.resize(RtDecisionWorkspace::MAX_CELLS);
  }

  auto initGameSlot = [&](GameSlot &gs, int g, bool isVal, uint64_t baseSeed) {
    const int gMod = static_cast<int>((static_cast<uint64_t>(g) * 37ULL) % 100ULL);
    const bool isDanger = (gMod < dangerMod);
    const bool isRecover = (!isDanger && gMod < dangerMod + recoverMod);
    gs.rng = Rng(baseSeed + static_cast<uint64_t>(g) * 1009ULL);
    gs.board = Board20::empty();
    gs.curP = gs.rng.sampleOpeningPiece(rngMode);
    gs.nextP = gs.rng.sampleNextPiece(rngMode, gs.curP);
    gs.bucket = K - 1;
    gs.lines = minLines;
    gs.step = 0;
    gs.gameId = g;
    gs.isVal = isVal;
    gs.isDanger = isDanger;
    gs.eps = isDanger ? tBase.dangerEpsilon : (isRecover ? tBase.recoverEpsilon : 0.0);
    gs.alive = true;
    gs.steps = 0;
    gs.skipped = 0;
  };

  int nextTrainG = 0;
  int nextValG = 0;
  std::vector<GameSlot> games;
  std::vector<std::vector<LabeledDecision20>> perGame;

  while (true) {
    const bool needMoreTrain =
        wantTrain
        && (nextTrainG < totalTrainGames)
        && (static_cast<int>(trainOut.decisions.size()) < tBase.maxDecisions);
    const bool needMoreVal =
        wantVal
        && (nextValG < totalValGames)
        && (static_cast<int>(valOut.decisions.size()) < valCfg->base.maxDecisions);
    if (!needMoreTrain && !needMoreVal) {
      break;
    }

    // Schedule validation games alongside the first training mega-batch so both share one sweep.
    const int valTake = needMoreVal ? std::min(totalValGames - nextValG, MAX_MEGA_BATCH_GAMES) : 0;
    const int trainTake = needMoreTrain ? std::min(totalTrainGames - nextTrainG,
                                                   std::max(0, MAX_MEGA_BATCH_GAMES - valTake))
                                        : 0;
    const int batchCount = trainTake + valTake;
    if (batchCount <= 0) {
      break;
    }

    games.resize(static_cast<size_t>(batchCount));
    perGame.resize(static_cast<size_t>(batchCount));
    for (int i = 0; i < trainTake; ++i) {
      initGameSlot(games[static_cast<size_t>(i)], nextTrainG + i, /*isVal=*/false, tBase.baseSeed);
      perGame[static_cast<size_t>(i)].clear();
    }
    for (int i = 0; i < valTake; ++i) {
      const int idx = trainTake + i;
      initGameSlot(games[static_cast<size_t>(idx)], nextValG + i, /*isVal=*/true,
                   valCfg->base.baseSeed);
      perGame[static_cast<size_t>(idx)].clear();
    }
    nextTrainG += trainTake;
    nextValG += valTake;

    // Prefetch initial active window [minLines .. minLines + BAND_WIDTH + 3].
    const int initPrefetchHi = std::min(maxLines, minLines + BAND_WIDTH + 3);
    for (int l = minLines; l <= initPrefetchHi; ++l) {
      fhTb.adviseSliceWillNeed(l);
    }

    for (int bandStart = minLines; bandStart <= maxLines; bandStart += BAND_WIDTH) {
      const int bandEnd = std::min(maxLines + 1, bandStart + BAND_WIDTH);
      // Prefetch upcoming slices needed by the next band so NVMe reads overlap compute.
      const int prefLo = bandStart + BAND_WIDTH + 4;
      const int prefHi = std::min(maxLines, bandEnd + BAND_WIDTH + 3);
      for (int l = prefLo; l <= prefHi; ++l) {
        fhTb.adviseSliceWillNeed(l);
      }

      std::atomic<int> nextLocal{0};
      pool.run([&](int tid) {
        WorkerScratch &w = workerScratch[static_cast<size_t>(tid)];
        RtDecisionWorkspace *ws = w.ws.get();
        float parentRow[MAX_RT_VALUES_PER_BOARD];
        float childRow[MAX_RT_VALUES_PER_BOARD];
        float nnRow[MAX_RT_VALUES_PER_BOARD];
        float curHorizon[3];
        float childHorizon[3];

        while (true) {
          const int chunkStart = nextLocal.fetch_add(4, std::memory_order_relaxed);
          if (chunkStart >= batchCount) {
            break;
          }
          const int chunkEnd = std::min(batchCount, chunkStart + 4);
          for (int local = chunkStart; local < chunkEnd; ++local) {
            GameSlot &gs = games[static_cast<size_t>(local)];
            if (!gs.alive || gs.lines >= bandEnd) {
              continue;
            }
            auto &gameVec = perGame[static_cast<size_t>(local)];

            while (gs.alive && gs.lines < bandEnd && gs.step < tBase.maxPiecesPerGame) {
              const int curLines = gs.lines;
              if (curLines < minLines || curLines > maxLines || !fhTb.hasLineCount(curLines)) {
                gs.alive = false;
                break;
              }
              const double emptyCur = emptyByOff[static_cast<size_t>(curLines - minLines)];
              if (!(emptyCur > 0.0)) {
                gs.alive = false;
                break;
              }

              const int repDas = dasBucketRepresentativeCharge(gs.bucket, K);
              ws->search(tables, gs.board, gs.curP, &repDas, 1);
              const int nCells = ws->numCells();
              if (nCells == 0) {
                gs.alive = false;
                break;
              }

              const DasRtSearchResult &sr = ws->result(0);
              for (int i = 0; i < nCells; ++i) {
                w.bestBucketForCell[static_cast<size_t>(i)] = 0;
              }
              for (int e = 0; e < sr.numEarlyMoves; ++e) {
                const int cl = ws->localCellOf(0, sr.earlyMoves[e].cellIdx);
                const int kb = dasChargeToBucket(sr.earlyMoves[e].dasAfter, K);
                if (kb > w.bestBucketForCell[static_cast<size_t>(cl)]) {
                  w.bestBucketForCell[static_cast<size_t>(cl)] = kb;
                }
              }
              const int totalAdjEdges = sr.adjMoveOffset[sr.numAdjStates];
              for (int e = 0; e < totalAdjEdges; ++e) {
                const int cl = ws->localCellOf(0, sr.adjEdges[e].cellIdx);
                const int kb = dasChargeToBucket(sr.adjEdges[e].dasAfter, K);
                if (kb > w.bestBucketForCell[static_cast<size_t>(cl)]) {
                  w.bestBucketForCell[static_cast<size_t>(cl)] = kb;
                }
              }

              // Always retain active danger-zone games at 100% since they top out early in midgame
              // slices and supply the high-stack/holed/top-out calibration examples.
              const bool keepStep = (curLines >= trainCfg.endgameStartLine)
                                    || (gs.isDanger && gs.eps > 0.0)
                                    || (midgameStride <= 1)
                                    || ((gs.step % midgameStride) == (gs.gameId % midgameStride));

              double stepRew[5] = {};
              double stepContScale[5] = {};
              if (keepStep) {
                for (int lc = 0; lc <= 4; ++lc) {
                  stepRew[lc] = fhRewardAtLines18Start(curLines, lc) / emptyCur;
                  const int nl = curLines + lc;
                  if (nl < terminalLines && nl >= minLines && nl <= maxLines) {
                    const double eNext = emptyByOff[static_cast<size_t>(nl - minLines)];
                    stepContScale[lc] = (eNext > 0.0) ? (eNext / emptyCur) : 0.0;
                  } else {
                    stepContScale[lc] = 0.0;
                  }
                }
              }

              double bestQ = -std::numeric_limits<double>::infinity();
              double minQ = std::numeric_limits<double>::infinity();
              bool hasTerminalCand = false;
              bool anyNonZeroContScale = false;
              bool anyInTb = false;
              w.candsBuf.clear();

              for (int i = 0; i < nCells; ++i) {
                auto &afterRows = w.cellRows[static_cast<size_t>(i)];
                const uint8_t lc = ws->computeAfterRows(gs.board, gs.curP, i, afterRows.data());
                w.cellLc[static_cast<size_t>(i)] = lc;
                const double rew = fhRewardAtLines18Start(curLines, lc);
                const int nextLines = curLines + static_cast<int>(lc);
                const int kb = w.bestBucketForCell[static_cast<size_t>(i)];
                const int outIdx = rtValueIndex(gs.nextP, kb, K);
                double *qc = ws->q(i);
                w.cellIsGuidedOut[static_cast<size_t>(i)] = 0;

                if (nextLines >= terminalLines) {
                  anyInTb = true;
                  for (int o = 0; o < vpb; ++o) {
                    qc[o] = rew;
                  }
                  if (keepStep) {
                    const double qNorm = stepRew[lc];
                    LabeledMoveCand20 cand{};
                    cand.afterRows = afterRows;
                    cand.linesCleared = lc;
                    cand.outIdx = static_cast<uint8_t>(outIdx);
                    cand.superviseChildVal = false;
                    cand.qStar = qNorm;
                    cand.childValTarget = 0.0;
                    w.candsBuf.push_back(cand);
                    if (qNorm > bestQ)
                      bestQ = qNorm;
                    if (qNorm < minQ)
                      minQ = qNorm;
                  }
                  continue;
                }

                const int startRow =
                    (lc == 0) ? std::max(0, std::min(static_cast<int>(gs.board.topNonEmptyRow),
                                                     static_cast<int>(ws->cell(i).y)))
                              : 0;
                BoardKey afterKey;
                const bool fitsKey = encodeBoardKey(afterRows.data(), afterKey, startRow);
                const bool inTb = fitsKey && fhTb.lookupSlice(nextLines, afterKey, childRow);
                const double emptyNext = (nextLines >= minLines && nextLines <= maxLines)
                                             ? emptyByOff[static_cast<size_t>(nextLines - minLines)]
                                             : 0.0;

                if (inTb) {
                  anyInTb = true;
                  for (int o = 0; o < vpb; ++o) {
                    qc[o] = rew + static_cast<double>(childRow[o]);
                  }
                  if (keepStep && emptyNext > 0.0) {
                    const double childNorm = static_cast<double>(childRow[outIdx]) / emptyNext;
                    const double qNorm = stepRew[lc] + stepContScale[lc] * childNorm;
                    LabeledMoveCand20 cand{};
                    cand.afterRows = afterRows;
                    cand.linesCleared = lc;
                    cand.outIdx = static_cast<uint8_t>(outIdx);
                    cand.superviseChildVal = true;
                    cand.qStar = qNorm;
                    cand.childValTarget = childNorm;
                    w.candsBuf.push_back(cand);
                    anyNonZeroContScale = true;
                    if (qNorm > bestQ)
                      bestQ = qNorm;
                    if (qNorm < minQ)
                      minQ = qNorm;
                  }
                } else {
                  for (int o = 0; o < vpb; ++o) {
                    qc[o] = rew;
                  }
                  const bool topClear =
                      ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
                  const Board20 bAfter =
                      topClear ? Board20::empty() : Board20::fromRows(afterRows.data());
                  const bool nextCanPlay =
                      topClear
                      || !collides20(bAfter, gs.nextP, SPAWN_COL, PIECES_20[gs.nextP].initialY, 0);
                  if (keepStep
                      && !nextCanPlay
                      && tBase.includeTerminalOutMoves
                      && emptyNext > 0.0) {
                    hasTerminalCand = true;
                    anyNonZeroContScale = true;
                    const double rewNorm = stepRew[lc];
                    LabeledMoveCand20 cand{};
                    cand.afterRows = afterRows;
                    cand.linesCleared = lc;
                    cand.outIdx = static_cast<uint8_t>(outIdx);
                    cand.superviseChildVal = true;
                    cand.qStar = rewNorm;
                    cand.childValTarget = 0.0;
                    w.candsBuf.push_back(cand);
                    if (rewNorm > bestQ)
                      bestQ = rewNorm;
                    if (rewNorm < minQ)
                      minQ = rewNorm;
                  }
                  if (useGuide && fitsKey && emptyNext > 0.0) {
                    w.cellIsGuidedOut[static_cast<size_t>(i)] = 1;
                    double *inDst = &w.inTbQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD];
                    double *rawDst = &w.rawNnQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD];
                    for (int o = 0; o < vpb; ++o) {
                      inDst[o] = rew;
                      rawDst[o] = rew;
                    }
                    const float *hPtr = nullptr;
                    if (guideNn->isHorizonNormalized) {
                      fillFhHorizonFeatures(nextLines, terminalLines, childHorizon);
                      hPtr = childHorizon;
                    }
                    evalNnRtRow(*guideNn, afterRows.data(), K, nnRow, hPtr);
                    const double scalePts =
                        guideNn->isHorizonNormalized ? emptyNext : (emptyNext / guideStatEmpty);
                    const double capPts = theoMaxByOff[static_cast<size_t>(nextLines - minLines)];
                    for (int n = 0; n < NUM_PIECES; ++n) {
                      const bool canSpawn =
                          (n == gs.nextP)
                              ? nextCanPlay
                              : (topClear
                                 || !collides20(bAfter, n, SPAWN_COL, PIECES_20[n].initialY, 0));
                      if (!canSpawn) {
                        continue;
                      }
                      for (int k = 0; k < K; ++k) {
                        const int o = rtValueIndex(n, k, K);
                        const double est = std::max(0.0, static_cast<double>(nnRow[o]));
                        rawDst[o] = rew + std::min(capPts, est * scalePts);
                        inDst[o] =
                            rew
                            + std::min(capPts, std::max(0.0, est - tBase.rolloutMargin) * scalePts);
                      }
                    }
                  }
                }
              }

              if (useGuide) {
                for (int i = 0; i < nCells; ++i) {
                  if (w.cellIsGuidedOut[static_cast<size_t>(i)] == 0U) {
                    continue;
                  }
                  const double *src =
                      anyInTb ? &w.inTbQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD]
                              : &w.rawNnQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD];
                  std::memcpy(ws->q(i), src, static_cast<size_t>(vpb) * sizeof(double));
                }
              }

              if (keepStep) {
                const bool hasRank =
                    (w.candsBuf.size() >= 2 && bestQ > minQ + 1e-9 && anyNonZeroContScale);
                if (!hasRank && !hasTerminalCand) {
                  gs.skipped++;
                } else {
                  LabeledDecision20 sample{};
                  std::memcpy(sample.rows.data(), gs.board.rows(), sizeof(uint16_t) * BOARD_ROWS);
                  sample.curPiece = gs.curP;
                  sample.nextPiece = gs.nextP;
                  sample.lineCount = curLines;
                  sample.terminalLines = terminalLines;
                  sample.hasRankingSignal = hasRank;
                  sample.hasHorizon = true;
                  sample.vStarDim = static_cast<uint8_t>(vpb);
                  fillFhHorizonFeatures(curLines, terminalLines, curHorizon);
                  sample.horizon = {curHorizon[0], curHorizon[1], curHorizon[2]};
                  for (int lc = 0; lc <= 4; ++lc) {
                    sample.stepRew[static_cast<size_t>(lc)] = stepRew[lc];
                    sample.stepContScale[static_cast<size_t>(lc)] = stepContScale[lc];
                  }
                  BoardKey parentKey;
                  if (encodeBoardKey(gs.board.rows(), parentKey, gs.board.topNonEmptyRow)
                      && fhTb.lookupSlice(curLines, parentKey, parentRow)) {
                    sample.boardInTb = true;
                    for (int o = 0; o < vpb; ++o) {
                      sample.vStar[static_cast<size_t>(o)] =
                          static_cast<float>(static_cast<double>(parentRow[o]) / emptyCur);
                    }
                  }
                  sample.bestQStar = bestQ;
                  sample.moves.assign(w.candsBuf.begin(), w.candsBuf.end());
                  gameVec.push_back(std::move(sample));
                }
              }

              // Advance rollout state.
              int pickCell = 0;
              int pickBucket = w.bestBucketForCell[0];
              if (gs.eps > 0.0 && nCells > 1 && gs.rng.nextUniform01() < gs.eps) {
                if (gs.isDanger) {
                  pickCell = gs.rng.nextInt(nCells);
                  pickBucket = w.bestBucketForCell[static_cast<size_t>(pickCell)];
                } else {
                  for (int i = 0; i < nCells; ++i) {
                    w.order[static_cast<size_t>(i)] = i;
                  }
                  const int hi = std::min(nCells, std::max(2, tBase.exploreTopK));
                  std::partial_sort(
                      w.order.begin(), w.order.begin() + hi, w.order.begin() + nCells,
                      [&](int a, int b) {
                        const double sa = ws->q(a)[rtValueIndex(
                            gs.nextP, w.bestBucketForCell[static_cast<size_t>(a)], K)];
                        const double sb = ws->q(b)[rtValueIndex(
                            gs.nextP, w.bestBucketForCell[static_cast<size_t>(b)], K)];
                        return (sa != sb) ? (sa > sb) : (a < b);
                      });
                  pickCell = w.order[static_cast<size_t>(1 + gs.rng.nextInt(hi - 1))];
                  pickBucket = w.bestBucketForCell[static_cast<size_t>(pickCell)];
                }
              } else {
                const RtDecisionWorkspace::Choice ch =
                    ws->chooseAction(0, K, transProb[static_cast<size_t>(gs.curP)]);
                if (!ch.any) {
                  gs.alive = false;
                  break;
                }
                pickCell = ch.cellForNext[gs.nextP];
                pickBucket = ch.bucketForNext[gs.nextP];
              }

              gs.board = Board20::fromRows(w.cellRows[static_cast<size_t>(pickCell)].data());
              gs.bucket = pickBucket;
              gs.lines += static_cast<int>(w.cellLc[static_cast<size_t>(pickCell)]);
              gs.step++;
              gs.steps++;
              gs.curP = gs.nextP;
              gs.nextP = gs.rng.sampleNextPiece(rngMode, gs.curP);
              if (gs.lines >= terminalLines || !fhTb.hasLineCount(gs.lines)) {
                gs.alive = false;
              }
            }
          }
        }
      });

      // Sparse-anchor-safe eviction of slices no longer needed at lines >= bandEnd.
      fhTb.adviseSlicesDontNeedBefore(bandStart, bandEnd);
    }

    for (int local = 0; local < batchCount; ++local) {
      const GameSlot &gs = games[static_cast<size_t>(local)];
      DistillDataset20 &dst = gs.isVal ? valOut : trainOut;
      const int maxDec = gs.isVal ? valCfg->base.maxDecisions : tBase.maxDecisions;
      if (static_cast<int>(dst.decisions.size()) >= maxDec) {
        perGame[static_cast<size_t>(local)].clear();
        continue;
      }
      dst.totalSteps += gs.steps;
      dst.skippedIncomplete += gs.skipped;
      for (auto &s : perGame[static_cast<size_t>(local)]) {
        if (static_cast<int>(dst.decisions.size()) >= maxDec) {
          break;
        }
        dst.decisions.push_back(std::move(s));
      }
      perGame[static_cast<size_t>(local)].clear();
    }
  }
}

template <typename FhTbType>
inline DistillDataset20
sampleDistillDatasetFhRt20(const FhTbType &fhTb, const DasRtMoveTables &tables,
                           const TinyDasNet *guideNn, const FhDistillSampleConfig20 &fhCfg) {
  DistillDataset20 trainOut{};
  DistillDataset20 valUnused{};
  sampleTrainAndValDistillFhRt20(fhTb, tables, guideNn, fhCfg, nullptr, trainOut, valUnused);
  return trainOut;
}

} // namespace das

#endif // DAS_TABLEBASE_RT_NN_BOUNDARY_20ROW_HPP
