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
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace das {

inline constexpr int FH_MAX_BOUNDARY_ENSEMBLE = 4;

// True when `net` is a loaded Next-Box net that can supply values for `numBuckets` DAS buckets.
inline bool nnSupportsDasBuckets(const TinyDasNet &net, int numBuckets) noexcept {
  return isValidDasBucketCount(numBuckets)
         && net.isLoaded()
         && net.playMode == PlayMode::NextBox
         && (net.outDim == NUM_PIECES || net.outDim == NUM_PIECES * numBuckets);
}

// Non-owning view of 0..4 compatible boundary NNUEs evaluated via pointwise minimum across members.
struct FhBoundaryEnsemble {
  std::array<const TinyDasNet *, FH_MAX_BOUNDARY_ENSEMBLE> nets{};
  int count = 0;

  bool empty() const noexcept { return count <= 0 || nets[0] == nullptr; }
  const TinyDasNet *primary() const noexcept { return (count > 0) ? nets[0] : nullptr; }
  bool isFiniteHorizon() const noexcept {
    return count > 0 && nets[0] != nullptr && nets[0]->isFiniteHorizon();
  }
  bool isFhRawPoints() const noexcept {
    return count > 0 && nets[0] != nullptr && nets[0]->isFhRawPoints;
  }
  bool isHorizonNormalized() const noexcept {
    return count > 0 && nets[0] != nullptr && nets[0]->isHorizonNormalized;
  }
};

inline bool validateFhBoundaryEnsemble(const TinyDasNet *const *rawNets, int rawCount,
                                       int levelBand, int K, RngMode rngMode,
                                       FhBoundaryEnsemble &out, std::string *errOut = nullptr) {
  out = {};
  auto fail = [&](const char *msg) -> bool {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (rawCount == 0) {
    return true;
  }
  if (rawCount < 0 || rawCount > FH_MAX_BOUNDARY_ENSEMBLE || rawNets == nullptr) {
    return fail("Boundary NNUE ensemble size must be 0..4");
  }
  for (int m = 0; m < rawCount; ++m) {
    const TinyDasNet *net = rawNets[m];
    if (net == nullptr || !net->isLoaded()) {
      return fail("Boundary NNUE ensemble contains an unloaded or null model");
    }
    if (net->playMode != PlayMode::NextBox) {
      return fail("Boundary NNUE must be a Next-Box net (NNB nets are unsupported)");
    }
    if (net->rngMode != rngMode) {
      return fail("Boundary NNUE rngMode does not match expected rngMode");
    }
    if (!nnSupportsDasBuckets(*net, K)) {
      return fail("Boundary NNUE outDim is incompatible with numDasBuckets");
    }
    if (!nnLevelMatches(*net, levelBand)) {
      return fail("Boundary NNUE speed level does not match expected levelBand");
    }
    if (m > 0) {
      const TinyDasNet *ref = rawNets[0];
      if (!ref->isFiniteHorizon()) {
        return fail("Multi-model boundary ensemble requires finite-horizon NNUEs "
                    "(SRNNF002 or SRNNF001)");
      }
      if (net->isHorizonNormalized != ref->isHorizonNormalized
          || net->isFhRawPoints != ref->isFhRawPoints
          || net->playMode != ref->playMode
          || net->rngMode != ref->rngMode
          || net->featureVersion != ref->featureVersion
          || net->trainedLevel != ref->trainedLevel
          || net->inDim != ref->inDim
          || net->outDim != ref->outDim) {
        return fail("Boundary NNUE ensemble members must match identically in format magic, "
                    "playMode, rngMode, featureVersion, trainedLevel, inDim, and outDim");
      }
    }
    out.nets[static_cast<size_t>(m)] = net;
  }
  out.count = rawCount;
  return true;
}

inline FhBoundaryEnsemble makeSingleNetEnsemble(const TinyDasNet *net) noexcept {
  FhBoundaryEnsemble ens{};
  if (net != nullptr && net->isLoaded()) {
    ens.nets[0] = net;
    ens.count = 1;
  }
  return ens;
}

// Raw (un-margined, un-gated) NN predictions in [n * K + k] layout.
inline void evalNnRtRow(const TinyDasNet &net, const uint16_t rows[BOARD_ROWS], int numBuckets,
                        float out[MAX_RT_VALUES_PER_BOARD],
                        const float *horizon = nullptr) noexcept {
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
    if (net == nullptr
        || !nnSupportsDasBuckets(*net, numBuckets)
        || net->isFiniteHorizon()
        || !std::isfinite(margin)) {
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
                               const float *horizon = nullptr) noexcept {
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
                                        const float *horizon = nullptr) noexcept {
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
    const double val = (std::isfinite(v7[nx]) && v7[nx] > 0.0f) ? static_cast<double>(v7[nx]) : 0.0;
    acc += pieceTransitionProb(mode, curPiece, nx) * val;
  }
  return acc;
}

// Pointwise-minimum raw (un-margined, un-gated) ensemble NN predictions in [n * K + k] layout.
// Extracts board+horizon features once across all ensemble members; non-finite values propagate
// as NaN so downstream callers clamp safely to 0.
inline void evalEnsembleRtRowMin(const FhBoundaryEnsemble &ensemble,
                                 const uint16_t rows[BOARD_ROWS], int numBuckets,
                                 float out[MAX_RT_VALUES_PER_BOARD],
                                 const float *horizon = nullptr) noexcept {
  const int vpb = (numBuckets > 0 && numBuckets <= MAX_DAS_BUCKETS) ? (NUM_PIECES * numBuckets)
                                                                    : MAX_RT_VALUES_PER_BOARD;
  if (ensemble.count <= 0
      || ensemble.count > FH_MAX_BOUNDARY_ENSEMBLE
      || ensemble.primary() == nullptr
      || !nnSupportsDasBuckets(*ensemble.primary(), numBuckets)) {
    for (int o = 0; o < vpb; ++o) {
      out[o] = 0.0f;
    }
    return;
  }
  if (ensemble.count == 1) {
    evalNnRtRow(*ensemble.nets[0], rows, numBuckets, out, horizon);
    return;
  }
  const TinyDasNet &ref = *ensemble.primary();
  float x[NN_MAX_INPUT_DIM];
  ref.extractInputFeatures(rows, x, horizon);
  if (ref.outDim == NUM_PIECES) {
    float minV[NUM_PIECES];
    float curV[NUM_PIECES];
    ref.forwardFeatures(x, minV);
    for (int m = 1; m < ensemble.count; ++m) {
      ensemble.nets[static_cast<size_t>(m)]->forwardFeatures(x, curV);
      for (int n = 0; n < NUM_PIECES; ++n) {
        if (!std::isfinite(minV[n]) || !std::isfinite(curV[n])) {
          minV[n] = std::numeric_limits<float>::quiet_NaN();
        } else if (curV[n] < minV[n]) {
          minV[n] = curV[n];
        }
      }
    }
    for (int n = 0; n < NUM_PIECES; ++n) {
      for (int k = 0; k < numBuckets; ++k) {
        out[n * numBuckets + k] = minV[n];
      }
    }
    return;
  }
  float minAll[NN_MAX_OUT_DIM];
  float curAll[NN_MAX_OUT_DIM];
  ref.forwardFeaturesAll(x, minAll);
  for (int m = 1; m < ensemble.count; ++m) {
    ensemble.nets[static_cast<size_t>(m)]->forwardFeaturesAll(x, curAll);
    for (int o = 0; o < vpb; ++o) {
      if (!std::isfinite(minAll[o]) || !std::isfinite(curAll[o])) {
        minAll[o] = std::numeric_limits<float>::quiet_NaN();
      } else if (curAll[o] < minAll[o]) {
        minAll[o] = curAll[o];
      }
    }
  }
  for (int o = 0; o < vpb; ++o) {
    out[o] = minAll[o];
  }
}

// Single-(piece, bucket) pointwise-minimum ensemble prediction (extracts features once).
inline float evalEnsemblePieceBucketMin(const FhBoundaryEnsemble &ensemble,
                                        const uint16_t rows[BOARD_ROWS], int piece, int bucket,
                                        int numBuckets, const float *horizon = nullptr) noexcept {
  if (ensemble.count <= 0
      || ensemble.count > FH_MAX_BOUNDARY_ENSEMBLE
      || ensemble.primary() == nullptr
      || !nnSupportsDasBuckets(*ensemble.primary(), numBuckets)
      || piece < 0
      || piece >= NUM_PIECES
      || bucket < 0
      || bucket >= numBuckets) {
    return 0.0f;
  }
  if (ensemble.count == 1) {
    return evalNnPieceBucket(*ensemble.nets[0], rows, piece, bucket, numBuckets, horizon);
  }
  const TinyDasNet &ref = *ensemble.primary();
  float x[NN_MAX_INPUT_DIM];
  ref.extractInputFeatures(rows, x, horizon);
  const int outIdx = (ref.outDim == NUM_PIECES) ? piece : (piece * numBuckets + bucket);
  float best = ref.forwardFeaturesOutput(x, outIdx);
  for (int m = 1; m < ensemble.count; ++m) {
    const float v = ensemble.nets[static_cast<size_t>(m)]->forwardFeaturesOutput(x, outIdx);
    if (!std::isfinite(best) || !std::isfinite(v)) {
      best = std::numeric_limits<float>::quiet_NaN();
    } else if (v < best) {
      best = v;
    }
  }
  return best;
}

// Expected pointwise-minimum ensemble value over the next piece at `bucket` (extracts features
// once, computes only the 7 outputs for `bucket` per member, and takes min per piece before
// non-negative clamp and transition expectation, matching solver boundary semantics).
inline double evalEnsembleNextPieceExpectedRtMin(const FhBoundaryEnsemble &ensemble,
                                                 const uint16_t rows[BOARD_ROWS], RngMode mode,
                                                 int curPiece, int bucket, int numBuckets,
                                                 const float *horizon = nullptr) noexcept {
  if (ensemble.count <= 0
      || ensemble.count > FH_MAX_BOUNDARY_ENSEMBLE
      || ensemble.primary() == nullptr
      || !nnSupportsDasBuckets(*ensemble.primary(), numBuckets)
      || curPiece < 0
      || curPiece >= NUM_PIECES
      || bucket < 0
      || bucket >= numBuckets) {
    return 0.0;
  }
  if (ensemble.count == 1) {
    return evalNnNextPieceExpectedRt(*ensemble.nets[0], rows, mode, curPiece, bucket, numBuckets,
                                     horizon);
  }
  const TinyDasNet &ref = *ensemble.primary();
  float x[NN_MAX_INPUT_DIM];
  ref.extractInputFeatures(rows, x, horizon);
  float min7[NUM_PIECES];
  float cur7[NUM_PIECES];
  ref.forwardFeaturesBucket(x, bucket, numBuckets, min7);
  for (int m = 1; m < ensemble.count; ++m) {
    ensemble.nets[static_cast<size_t>(m)]->forwardFeaturesBucket(x, bucket, numBuckets, cur7);
    for (int nx = 0; nx < NUM_PIECES; ++nx) {
      if (!std::isfinite(min7[nx]) || !std::isfinite(cur7[nx])) {
        min7[nx] = std::numeric_limits<float>::quiet_NaN();
      } else if (cur7[nx] < min7[nx]) {
        min7[nx] = cur7[nx];
      }
    }
  }
  double acc = 0.0;
  for (int nx = 0; nx < NUM_PIECES; ++nx) {
    const double val =
        (std::isfinite(min7[nx]) && min7[nx] > 0.0f) ? static_cast<double>(min7[nx]) : 0.0;
    acc += pieceTransitionProb(mode, curPiece, nx) * val;
  }
  return acc;
}

// Estimates E[V_stat(empty, full)] directly from a stationary NNUE when no stationary TB header is
// available (avoids loading a redundant 1+ GB stationary TB just for its empty-board scale).
inline double evalNnEmptyBoardExpectedRt(const TinyDasNet &net, int numBuckets,
                                         RngMode rngMode) noexcept {
  if (!nnSupportsDasBuckets(net, numBuckets) || net.isFiniteHorizon()) {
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

// Records the highest ending DAS bucket reaching each unique lock cell in ws.result(0).
inline void computeBestBucketForCells(const RtDecisionWorkspace &ws, int numBuckets,
                                      int *bestBucketOut) noexcept {
  const int nCells = ws.numCells();
  for (int i = 0; i < nCells; ++i) {
    bestBucketOut[i] = 0;
  }
  const DasRtSearchResult &sr = ws.result(0);
  for (int e = 0; e < sr.numEarlyMoves; ++e) {
    const int cl = ws.localCellOf(0, sr.earlyMoves[e].cellIdx);
    const int kb = dasChargeToBucket(sr.earlyMoves[e].dasAfter, numBuckets);
    if (kb > bestBucketOut[cl]) {
      bestBucketOut[cl] = kb;
    }
  }
  const int totalAdjEdges = sr.adjMoveOffset[sr.numAdjStates];
  for (int e = 0; e < totalAdjEdges; ++e) {
    const int cl = ws.localCellOf(0, sr.adjEdges[e].cellIdx);
    const int kb = dasChargeToBucket(sr.adjEdges[e].dasAfter, numBuckets);
    if (kb > bestBucketOut[cl]) {
      bestBucketOut[cl] = kb;
    }
  }
}

// Picks the greedy (cell, ending bucket) maximizing ws.q(i)[nextP, bestBucketForCell[i]] on
// zero-RT steps (piece 0 with full next-box visibility from frame 0).
inline void chooseZeroRtGreedyCell(const RtDecisionWorkspace &ws,
                                   const std::vector<int> &bestBucketForCell, int nextP,
                                   int numBuckets, int &cellOut, int &bucketOut) noexcept {
  const int nCells = ws.numCells();
  cellOut = 0;
  bucketOut = bestBucketForCell[0];
  double bestSc = ws.q(0)[rtValueIndex(nextP, bucketOut, numBuckets)];
  for (int i = 1; i < nCells; ++i) {
    const int kb = bestBucketForCell[static_cast<size_t>(i)];
    const double sc = ws.q(i)[rtValueIndex(nextP, kb, numBuckets)];
    if (sc > bestSc) {
      bestSc = sc;
      cellOut = i;
      bucketOut = kb;
    }
  }
}

// Populates both partial-OUT (margined) and all-OUT (raw) NES-point continuation arrays for an
// out-of-TB `fitsKey == true` finite-horizon cell.
inline void fillFhGuidedOutCellQ(const TinyDasNet &nn, const uint16_t afterRows[BOARD_ROWS],
                                 int numBuckets, int nextLines, int terminalLines, double rew,
                                 double emptyNext, double capPts, double guideStatEmpty,
                                 double outMargin, bool topClear, const Board20 &bAfter,
                                 int knownPiece, bool knownCanSpawn, double *inDst,
                                 double *rawDst) noexcept {
  const int vpb = NUM_PIECES * numBuckets;
  for (int o = 0; o < vpb; ++o) {
    inDst[o] = rew;
    rawDst[o] = rew;
  }
  float childHorizon[NN_HORIZON_DIM];
  const float *hPtr = nullptr;
  if (nn.isFiniteHorizon()) {
    fillFhHorizonFeatures(nextLines, terminalLines, childHorizon);
    hPtr = childHorizon;
  }
  float nnRow[MAX_RT_VALUES_PER_BOARD];
  evalNnRtRow(nn, afterRows, numBuckets, nnRow, hPtr);
  const double scalePts = nn.isFhRawPoints
                              ? FH_POINT_UNIT
                              : (nn.isHorizonNormalized ? emptyNext : (emptyNext / guideStatEmpty));
  for (int n = 0; n < NUM_PIECES; ++n) {
    const bool canSpawn =
        (n == knownPiece)
            ? knownCanSpawn
            : (topClear || !collides20(bAfter, n, SPAWN_COL, PIECES_20[n].initialY, 0));
    if (!canSpawn) {
      continue;
    }
    for (int k = 0; k < numBuckets; ++k) {
      const int o = rtValueIndex(n, k, numBuckets);
      const double est = std::max(0.0, static_cast<double>(nnRow[o]));
      rawDst[o] = rew + std::min(capPts, est * scalePts);
      inDst[o] = rew + std::min(capPts, std::max(0.0, est - outMargin) * scalePts);
    }
  }
}

// Copies precomputed guided-OUT Q rows into ws.q(i), selecting partial-OUT (margined) when any
// legal move lands in TB and raw NN values when all legal moves are out-of-TB.
inline void applyGuidedOutCellsQ(RtDecisionWorkspace &ws,
                                 const std::vector<uint8_t> &cellIsGuidedOut,
                                 const std::vector<double> &inTbQ,
                                 const std::vector<double> &rawNnQ, bool anyInTb,
                                 int vpb) noexcept {
  const int nCells = ws.numCells();
  for (int i = 0; i < nCells; ++i) {
    if (cellIsGuidedOut[static_cast<size_t>(i)] == 0U) {
      continue;
    }
    const double *src = anyInTb ? &inTbQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD]
                                : &rawNnQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD];
    std::memcpy(ws.q(i), src, static_cast<size_t>(vpb) * sizeof(double));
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
      || (guideNn != nullptr && guideNn->isFiniteHorizon())) {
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
          detail::computeBestBucketForCells(*ws, K, bestBucketForCell.data());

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

struct FhPrefixWarmupConfig20 {
  // Number of stationary lines cleared before entering the finite-horizon window (>= 1 when
  // prefixTb is loaded). Clear overshoot (0..3) shifts the FH entry line to fhMinLine + overshoot
  // so real-game line-crossing phase is preserved.
  int prefixLines = 20;
  // Maximum warm-up pieces per game (0 = auto-scale max(200, prefixLines * 6 + 80); positive
  // values must satisfy maxPrefixPieces >= ceil(2.5 * prefixLines)).
  int maxPrefixPieces = 0;
  // Fraction of games in [0, 1) that skip warm-up and start on an empty board at fhMinLine
  // (keeps low-height opening & Soft-MC trees covered alongside steady-state entry boards).
  double emptyStartFrac = 0.05;
  // Partial-OUT safety margin for prefixNn during stationary warm-up.
  double outMargin = 0.10;
};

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
  // When true, emit raw-point targets V / FH_POINT_UNIT (SRNNF002); when false, normalize by
  // E[V(0, full, L)] (SRNNF001).
  bool rawPointTargets = false;
  // Stationary warm-up prefix parameters (active only when prefixTb != nullptr).
  FhPrefixWarmupConfig20 prefix{};
};

namespace detail {

inline constexpr int effectiveMaxPrefixPieces(const FhPrefixWarmupConfig20 &cfg) noexcept {
  return (cfg.maxPrefixPieces > 0) ? cfg.maxPrefixPieces : std::max(200, cfg.prefixLines * 6 + 80);
}

// Deterministic, thread-invariant empty-start selector uncorrelated with (g * 37) % 100
// danger/recovery stratification.
inline bool shouldSkipPrefixWarmup(int gameId, double emptyStartFrac) noexcept {
  if (!(emptyStartFrac > 0.0)) {
    return false;
  }
  if (emptyStartFrac >= 1.0) {
    return true;
  }
  const uint64_t h = splitmix64Mix(static_cast<uint64_t>(gameId) ^ 0x9E3779B97F4A7C15ULL);
  const double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
  return u < emptyStartFrac;
}

// Validates that an optional stationary prefix TB (+ optional stationary prefix NN) matches the
// target finite-horizon tablebase and warm-up config. Single source of truth for CLIs & libraries.
template <typename FhTbType, typename PrefixTbType>
inline bool validateFhPrefixInputs(const FhTbType &fhTb, const PrefixTbType *prefixTb,
                                   const TinyDasNet *prefixNn,
                                   const FhPrefixWarmupConfig20 &prefixCfg,
                                   std::string *errOut = nullptr) {
  auto fail = [&](std::string msg) -> bool {
    if (errOut != nullptr) {
      *errOut = std::move(msg);
    }
    return false;
  };
  if (prefixTb == nullptr) {
    return (prefixNn == nullptr) ? true : fail("prefixNn requires prefixTb");
  }
  if (!prefixTb->isLoaded()) {
    return fail("prefixTb is not loaded");
  }
  if (prefixTb->level() != fhTb.levelBand()
      || prefixTb->rngMode() != fhTb.rngMode()
      || prefixTb->numDasBuckets() != fhTb.numDasBuckets()) {
    return fail("prefixTb level/rng/K does not match FH tablebase");
  }
  if (moveConfigFromHeaderV4(prefixTb->header()) != moveConfigFromHeaderFh(fhTb.header())) {
    return fail("prefixTb move-search config (rt/taps/tucks/gaps) does not match FH tablebase");
  }
  if (!(prefixTb->emptyBoardValue() > 0.0) || !std::isfinite(prefixTb->emptyBoardValue())) {
    return fail("prefixTb has invalid emptyBoardValue");
  }
  if (prefixCfg.prefixLines < 1) {
    return fail("prefixLines must be >= 1");
  }
  if (prefixCfg.maxPrefixPieces < 0) {
    return fail("maxPrefixPieces must be >= 0");
  }
  const int effMaxPieces = effectiveMaxPrefixPieces(prefixCfg);
  const int minPhysPieces = (prefixCfg.prefixLines * 5 + 1) / 2;
  if (effMaxPieces < minPhysPieces) {
    return fail("maxPrefixPieces is physically too small for prefixLines");
  }
  if (!std::isfinite(prefixCfg.emptyStartFrac)
      || prefixCfg.emptyStartFrac < 0.0
      || prefixCfg.emptyStartFrac >= 1.0) {
    return fail("emptyStartFrac must be finite and in [0, 1)");
  }
  if (!std::isfinite(prefixCfg.outMargin) || prefixCfg.outMargin < 0.0) {
    return fail("prefix outMargin must be finite and >= 0");
  }
  if (prefixNn != nullptr) {
    if (!prefixNn->isLoaded()) {
      return fail("prefixNn is not loaded");
    }
    if (prefixNn->isFiniteHorizon()) {
      return fail(std::string("prefixNn must be a stationary SRNNV001 net (got ")
                  + prefixNn->formatMagicTag()
                  + ")");
    }
    if (prefixNn->rngMode != fhTb.rngMode()) {
      return fail("prefixNn rngMode does not match FH tablebase");
    }
    if (prefixNn->inputSpeed != InputSpeed::Hz10) {
      return fail("prefixNn inputSpeed must be 10hz for FH RT tablebase");
    }
    if (!nnSupportsDasBuckets(*prefixNn, fhTb.numDasBuckets())) {
      return fail("prefixNn outDim is incompatible with FH tablebase DAS buckets");
    }
  }
  return true;
}

// Helper for CLIs to sequentially index a staged MappedDasRtTablebase prefix and immediately
// release its mmap pages before paging in the multi-slice FH tablebase.
inline bool indexAndReleaseMappedPrefixTb(MappedDasRtTablebase &stagedPrefixTb,
                                          IndexedDasRtTablebase &prefixTbOut,
                                          std::string *errOut = nullptr) {
  stagedPrefixTb.adviseSequential();
  const bool ok = prefixTbOut.buildFromMapped(stagedPrefixTb, errOut);
  stagedPrefixTb.adviseDontNeed();
  stagedPrefixTb.close();
  return ok;
}

// Reusable per-worker scratch for stationary prefix warm-up (avoids per-call allocations and
// keeps runStationaryPrefixWarmupRt20's signature concise).
struct RtPrefixWarmupScratch {
  RtDecisionWorkspace *ws = nullptr;
  std::vector<std::array<uint16_t, BOARD_ROWS>> *cellRows = nullptr;
  std::vector<int> *bestBucketForCell = nullptr;
  std::vector<uint8_t> *cellIsGuidedOut = nullptr;
};

// Plays greedy stationary live-RT moves on `prefixTb` (+ optional stationary `prefixNn`) until
// clearing at least `prefixCfg.prefixLines` lines, leaving `(board, curP, nextP, bucket)` in the
// authentic steady-state entry distribution and reporting clear overshoot (0..3) in `overshootOut`.
// Returns false if the game tops out or hits `effectiveMaxPrefixPieces` before reaching
// `prefixLines`.
template <typename PrefixTbType>
inline bool runStationaryPrefixWarmupRt20(
    Board20 &board, int &curP, int &nextP, int &bucket, Rng &rng, const PrefixTbType &prefixTb,
    const TinyDasNet *prefixNn, const DasRtMoveTables &tables, const StepDiscountTable20 &disc,
    const std::array<std::array<double, NUM_PIECES>, NUM_PIECES> &transProb,
    const FhPrefixWarmupConfig20 &prefixCfg, RtPrefixWarmupScratch &scratch,
    int &overshootOut) noexcept {
  overshootOut = 0;
  RtDecisionWorkspace &ws = *scratch.ws;
  auto &cellRows = *scratch.cellRows;
  auto &bestBucketForCell = *scratch.bestBucketForCell;
  auto &cellIsGuidedOut = *scratch.cellIsGuidedOut;

  const int K = prefixTb.numDasBuckets();
  const int vpb = NUM_PIECES * K;
  const RngMode rngMode = prefixTb.rngMode();
  const bool hasNn =
      (prefixNn != nullptr && !prefixNn->isFiniteHorizon() && nnSupportsDasBuckets(*prefixNn, K));
  const int maxPieces = effectiveMaxPrefixPieces(prefixCfg);
  float childRow[MAX_RT_VALUES_PER_BOARD];
  float nnRow[MAX_RT_VALUES_PER_BOARD];

  int warmLines = 0;
  for (int pStep = 0; pStep < maxPieces && warmLines < prefixCfg.prefixLines; ++pStep) {
    const int repDas = dasBucketRepresentativeCharge(bucket, K);
    const bool zeroRt = (pStep == 0);
    ws.search(tables, board, curP, &repDas, 1, /*forceZeroRt=*/zeroRt);
    const int nCells = ws.numCells();
    if (nCells == 0) {
      return false;
    }

    // Write raw continuation directly into ws.q(i); apply outMargin in-place when anyInTb is true.
    bool anyInTb = false;
    for (int i = 0; i < nCells; ++i) {
      auto &afterRows = cellRows[static_cast<size_t>(i)];
      const uint8_t lc = ws.computeAfterRows(board, curP, i, afterRows.data());
      const double rew = REWARD_NORM_TETRIS[lc];
      const double dFac = disc.f[lc];
      const int startRow = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                            static_cast<int>(ws.cell(i).y)))
                                     : 0;
      BoardKey afterKey;
      const bool fitsKey = encodeBoardKey(afterRows.data(), afterKey, startRow);
      double *qc = ws.q(i);
      cellIsGuidedOut[static_cast<size_t>(i)] = 0;

      if (fitsKey && prefixTb.lookup(afterKey, childRow)) {
        anyInTb = true;
        for (int o = 0; o < vpb; ++o) {
          qc[o] = rew + dFac * static_cast<double>(childRow[o]);
        }
      } else {
        for (int o = 0; o < vpb; ++o) {
          qc[o] = rew;
        }
        if (hasNn && fitsKey) {
          cellIsGuidedOut[static_cast<size_t>(i)] = 1;
          const bool topClear =
              ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
          const Board20 bAfter = topClear ? Board20::empty() : Board20::fromRows(afterRows.data());
          evalNnRtRow(*prefixNn, afterRows.data(), K, nnRow);
          for (int n = 0; n < NUM_PIECES; ++n) {
            const bool canSpawn =
                topClear || !collides20(bAfter, n, SPAWN_COL, PIECES_20[n].initialY, 0);
            if (!canSpawn) {
              continue;
            }
            for (int k = 0; k < K; ++k) {
              const int o = rtValueIndex(n, k, K);
              const double est = std::max(0.0, static_cast<double>(nnRow[o]));
              qc[o] = rew + dFac * est;
            }
          }
        }
      }
    }

    if (hasNn && anyInTb && prefixCfg.outMargin > 0.0) {
      for (int i = 0; i < nCells; ++i) {
        if (cellIsGuidedOut[static_cast<size_t>(i)] == 0U) {
          continue;
        }
        const uint8_t lc = ws.cell(i).lc;
        const double rew = REWARD_NORM_TETRIS[lc];
        const double marginDelta = disc.f[lc] * prefixCfg.outMargin;
        double *qc = ws.q(i);
        for (int o = 0; o < vpb; ++o) {
          qc[o] = std::max(rew, qc[o] - marginDelta);
        }
      }
    }

    int pickCell = 0;
    int pickBucket = 0;
    if (zeroRt) {
      computeBestBucketForCells(ws, K, bestBucketForCell.data());
      chooseZeroRtGreedyCell(ws, bestBucketForCell, nextP, K, pickCell, pickBucket);
    } else {
      const RtDecisionWorkspace::Choice ch =
          ws.chooseAction(0, K, transProb[static_cast<size_t>(curP)]);
      if (!ch.any) {
        return false;
      }
      pickCell = ch.cellForNext[nextP];
      pickBucket = ch.bucketForNext[nextP];
    }

    warmLines += static_cast<int>(ws.cell(pickCell).lc);
    board = Board20::fromRows(cellRows[static_cast<size_t>(pickCell)].data());
    bucket = pickBucket;
    curP = nextP;
    nextP = rng.sampleNextPiece(rngMode, curP);
  }

  if (warmLines < prefixCfg.prefixLines) {
    return false;
  }
  overshootOut = warmLines - prefixCfg.prefixLines;
  return true;
}

} // namespace detail

// Deterministic (1T == MT) lockstep-line-band on-policy trajectory sampler for finite-horizon
// SRTBS001 tablebases. Runs training and optional validation games together across narrow 2-line
// bands (prefetching upcoming slices via adviseLineRangeWillNeed and releasing completed slices via
// sparse-anchor-safe adviseSlicesDontNeedBefore), capping active page cache at 8 slices (~3.4 GB
// at 15M K=2). When `prefixTb` is provided, games warm up on the stationary regime before entering
// `fhTb.minLines()`, and `onPrefixComplete` (if set) runs as soon as the final mega-batch's prefix
// phase ends so the caller can reclaim prefixTb RAM before the FH sweep. Targets are normalized by
// E[V(0, full, L)] into [0, ~1.1] with exact featureVersion=2 horizon features [269..271].
template <typename FhTbType, typename PrefixTbType = IndexedDasRtTablebase>
inline void sampleTrainAndValDistillFhRt20(
    const FhTbType &fhTb, const DasRtMoveTables &tables, const TinyDasNet *guideNn,
    const FhDistillSampleConfig20 &trainCfg, const FhDistillSampleConfig20 *valCfg,
    DistillDataset20 &trainOut, DistillDataset20 &valOut, const PrefixTbType *prefixTb = nullptr,
    const TinyDasNet *prefixNn = nullptr, const std::function<void()> &onPrefixComplete = {}) {
  trainOut = DistillDataset20{};
  valOut = DistillDataset20{};
  const DistillSampleConfig20 &tBase = trainCfg.base;
  const bool wantTrain = (tBase.numGames > 0 && tBase.maxDecisions > 0);
  const bool wantVal =
      (valCfg != nullptr && valCfg->base.numGames > 0 && valCfg->base.maxDecisions > 0);
  if (!fhTb.isLoaded() || (!wantTrain && !wantVal)) {
    return;
  }
  if (wantTrain && wantVal && trainCfg.rawPointTargets != valCfg->rawPointTargets) {
    return;
  }
  const bool rawPts = wantTrain ? trainCfg.rawPointTargets : valCfg->rawPointTargets;
  if (wantTrain && !detail::validateFhPrefixInputs(fhTb, prefixTb, prefixNn, trainCfg.prefix)) {
    return;
  }
  if (wantVal && !detail::validateFhPrefixInputs(fhTb, prefixTb, prefixNn, valCfg->prefix)) {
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
  const bool hasPrefix = (prefixTb != nullptr && prefixTb->isLoaded());
  const StepDiscountTable20 prefixDisc =
      hasPrefix ? StepDiscountTable20::make(prefixTb->gamma(), prefixTb->discountMode())
                : StepDiscountTable20::make(0.975, DiscountMode::PerLine);
  const bool hasGuide = (guideNn != nullptr && nnSupportsDasBuckets(*guideNn, K));
  double guideStatEmpty =
      (std::isfinite(trainCfg.guideStatEmptyVal) && trainCfg.guideStatEmptyVal > 0.0)
          ? trainCfg.guideStatEmptyVal
          : 0.0;
  if (hasGuide && !guideNn->isFiniteHorizon() && !(guideStatEmpty > 0.0)) {
    if (hasPrefix
        && std::isfinite(prefixTb->emptyBoardValue())
        && prefixTb->emptyBoardValue() > 0.0) {
      guideStatEmpty = prefixTb->emptyBoardValue();
    } else {
      guideStatEmpty = evalNnEmptyBoardExpectedRt(*guideNn, K, rngMode);
    }
  }
  const bool useGuide = hasGuide && (guideNn->isFiniteHorizon() || guideStatEmpty > 0.0);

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

  // BAND_WIDTH=2 keeps active(2) + clear-lookahead(4) + next-band prefetch(2) = 8 slices (~3.4 GB
  // at 15M K=2). Batch size is capped by projected perGame decision memory (~<= 1.4 GB) while
  // letting normal runs complete in a single pass.
  constexpr int BAND_WIDTH = 2;
  constexpr int MAX_MEGA_BATCH_GAMES = 16384;
  const int egLo = std::clamp(trainCfg.endgameStartLine, minLines, maxLines + 1);
  const int egLines = std::max(0, maxLines - egLo + 1);
  const int midLines = std::max(0, egLo - minLines);
  const double effKeptLines =
      std::max(1.0, static_cast<double>(egLines)
                        + static_cast<double>(midLines) / static_cast<double>(midgameStride)
                        - (hasPrefix ? 1.5 : 0.0));
  const double estDecPerGame = std::max(2.0, effKeptLines * 2.2);
  const int maxBatchByRam =
      std::clamp(static_cast<int>(500000.0 / estDecPerGame), 512, MAX_MEGA_BATCH_GAMES);

  const int totalTrainGames = wantTrain ? tBase.numGames : 0;
  const int totalValGames = wantVal ? valCfg->base.numGames : 0;

  // Board20 (alignas(64)) first avoids interior alignment padding.
  struct GameSlot {
    Board20 board = Board20::empty();
    Rng rng{0ULL};
    double eps = 0.0;
    uint64_t steps = 0;
    uint64_t skipped = 0;
    int curP = 0;
    int nextP = 0;
    int bucket = 0;
    int lines = 0;
    int step = 0;
    int gameId = 0;
    bool isVal = false;
    bool isDanger = false;
    bool usePrefix = false;
    bool alive = false;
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
    const FhPrefixWarmupConfig20 &pcfg = isVal ? valCfg->prefix : trainCfg.prefix;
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
    gs.usePrefix = hasPrefix && !detail::shouldSkipPrefixWarmup(g, pcfg.emptyStartFrac);
    gs.eps = isDanger ? tBase.dangerEpsilon : (isRecover ? tBase.recoverEpsilon : 0.0);
    gs.alive = true;
    gs.steps = 0;
    gs.skipped = 0;
  };

  int nextTrainG = 0;
  int nextValG = 0;
  bool prefixReleased = false;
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
    const int remValDec =
        needMoreVal
            ? std::max(0, valCfg->base.maxDecisions - static_cast<int>(valOut.decisions.size()))
            : 0;
    const int remTrainDec =
        needMoreTrain
            ? std::max(0, tBase.maxDecisions - static_cast<int>(trainOut.decisions.size()))
            : 0;
    const int estValGames =
        needMoreVal ? std::max(256, static_cast<int>(std::ceil(
                                        static_cast<double>(remValDec) * 1.5 / estDecPerGame)))
                    : 0;
    const int estTrainGames =
        needMoreTrain ? std::max(512, static_cast<int>(std::ceil(
                                          static_cast<double>(remTrainDec) * 1.5 / estDecPerGame)))
                      : 0;
    const int valTake =
        needMoreVal ? std::min({totalValGames - nextValG, estValGames, maxBatchByRam}) : 0;
    const int trainTake = needMoreTrain ? std::min({totalTrainGames - nextTrainG, estTrainGames,
                                                    std::max(0, maxBatchByRam - valTake)})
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

    // Warm up prefix-enabled games on the stationary regime before touching any FH mmap slices.
    if (hasPrefix) {
      std::atomic<int> nextWarm{0};
      pool.run([&](int tid) {
        WorkerScratch &w = workerScratch[static_cast<size_t>(tid)];
        detail::RtPrefixWarmupScratch scratch{w.ws.get(), &w.cellRows, &w.bestBucketForCell,
                                              &w.cellIsGuidedOut};
        while (true) {
          const int chunkStart = nextWarm.fetch_add(16, std::memory_order_relaxed);
          if (chunkStart >= batchCount) {
            break;
          }
          const int chunkEnd = std::min(batchCount, chunkStart + 16);
          for (int local = chunkStart; local < chunkEnd; ++local) {
            GameSlot &gs = games[static_cast<size_t>(local)];
            if (!gs.alive || !gs.usePrefix) {
              continue;
            }
            const FhPrefixWarmupConfig20 &pcfg = gs.isVal ? valCfg->prefix : trainCfg.prefix;
            int overshoot = 0;
            const bool survived = detail::runStationaryPrefixWarmupRt20(
                gs.board, gs.curP, gs.nextP, gs.bucket, gs.rng, *prefixTb, prefixNn, tables,
                prefixDisc, transProb, pcfg, scratch, overshoot);
            if (!survived) {
              gs.alive = false;
              continue;
            }
            gs.lines = minLines + overshoot;
            if (gs.lines >= terminalLines || !fhTb.hasLineCount(gs.lines)) {
              gs.alive = false;
            }
          }
        }
      });
      if (!prefixReleased
          && nextTrainG >= totalTrainGames
          && nextValG >= totalValGames
          && onPrefixComplete) {
        onPrefixComplete();
        prefixReleased = true;
      }
    }

    // Prefetch initial active window [minLines .. minLines + BAND_WIDTH + 3].
    fhTb.adviseLineRangeWillNeed(minLines, std::min(maxLines, minLines + BAND_WIDTH + 3));

    int stoppedBandEnd = maxLines + 1;
    for (int bandStart = minLines; bandStart <= maxLines; bandStart += BAND_WIDTH) {
      const int bandEnd = std::min(maxLines + 1, bandStart + BAND_WIDTH);
      // Prefetch upcoming slices needed by the next band so NVMe reads overlap compute.
      const int prefLo = bandStart + BAND_WIDTH + 4;
      const int prefHi = std::min(maxLines, bandEnd + BAND_WIDTH + 3);
      if (prefLo <= prefHi) {
        fhTb.adviseLineRangeWillNeed(prefLo, prefHi);
      }

      std::atomic<int> nextLocal{0};
      std::atomic<bool> anyAliveAfterBand{false};
      pool.run([&](int tid) {
        WorkerScratch &w = workerScratch[static_cast<size_t>(tid)];
        RtDecisionWorkspace *ws = w.ws.get();
        float parentRow[MAX_RT_VALUES_PER_BOARD];
        float childRow[MAX_RT_VALUES_PER_BOARD];
        float curHorizon[NN_HORIZON_DIM];
        bool localAnyAlive = false;

        while (true) {
          const int chunkStart = nextLocal.fetch_add(16, std::memory_order_relaxed);
          if (chunkStart >= batchCount) {
            break;
          }
          const int chunkEnd = std::min(batchCount, chunkStart + 16);
          for (int local = chunkStart; local < chunkEnd; ++local) {
            GameSlot &gs = games[static_cast<size_t>(local)];
            if (!gs.alive) {
              continue;
            }
            if (gs.lines >= bandEnd) {
              localAnyAlive = true;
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
              if (!rawPts && !(emptyCur > 0.0)) {
                gs.alive = false;
                break;
              }
              const double curScale = rawPts ? FH_POINT_UNIT : emptyCur;

              const int repDas = dasBucketRepresentativeCharge(gs.bucket, K);
              ws->search(tables, gs.board, gs.curP, &repDas, 1);
              const int nCells = ws->numCells();
              if (nCells == 0) {
                gs.alive = false;
                break;
              }

              // Always retain active danger-zone games at 100% since they top out early in midgame
              // slices and supply the high-stack/holed/top-out calibration examples.
              const bool keepStep = (curLines >= trainCfg.endgameStartLine)
                                    || (gs.isDanger && gs.eps > 0.0)
                                    || (midgameStride <= 1)
                                    || ((gs.step % midgameStride) == (gs.gameId % midgameStride));

              bool bestBucketsReady = false;
              auto ensureBestBuckets = [&]() noexcept {
                if (!bestBucketsReady) {
                  bestBucketsReady = true;
                  detail::computeBestBucketForCells(*ws, K, w.bestBucketForCell.data());
                }
              };
              if (keepStep) {
                ensureBestBuckets();
              }

              double stepRew[5] = {};
              double stepContScale[5] = {};
              if (keepStep) {
                for (int lc = 0; lc <= 4; ++lc) {
                  stepRew[lc] = fhRewardAtLines18Start(curLines, lc) / curScale;
                  const int nl = curLines + lc;
                  if (nl < terminalLines && nl >= minLines && nl <= maxLines) {
                    if (rawPts) {
                      stepContScale[lc] = 1.0;
                    } else {
                      const double eNext = emptyByOff[static_cast<size_t>(nl - minLines)];
                      stepContScale[lc] = (eNext > 0.0) ? (eNext / emptyCur) : 0.0;
                    }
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
                const double rew = fhRewardAtLines18Start(curLines, lc);
                const int nextLines = curLines + static_cast<int>(lc);
                const int outIdx =
                    keepStep
                        ? rtValueIndex(gs.nextP, w.bestBucketForCell[static_cast<size_t>(i)], K)
                        : 0;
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
                  const double nextScale = rawPts ? FH_POINT_UNIT : emptyNext;
                  if (keepStep && nextScale > 0.0) {
                    const double childNorm = static_cast<double>(childRow[outIdx]) / nextScale;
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
                  const bool topClear =
                      ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
                  const Board20 bAfter =
                      topClear ? Board20::empty() : Board20::fromRows(afterRows.data());
                  const bool nextCanPlay =
                      topClear
                      || !collides20(bAfter, gs.nextP, SPAWN_COL, PIECES_20[gs.nextP].initialY, 0);
                  const bool inSliceRange = (nextLines >= minLines && nextLines <= maxLines);
                  if (keepStep
                      && !nextCanPlay
                      && tBase.includeTerminalOutMoves
                      && inSliceRange
                      && (rawPts || emptyNext > 0.0)) {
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
                  if (useGuide && fitsKey && (guideNn->isFhRawPoints || emptyNext > 0.0)) {
                    w.cellIsGuidedOut[static_cast<size_t>(i)] = 1;
                    const double capNext =
                        inSliceRange ? theoMaxByOff[static_cast<size_t>(nextLines - minLines)]
                                     : fhTheoreticalMaxScore(nextLines, terminalLines, 0.0);
                    detail::fillFhGuidedOutCellQ(
                        *guideNn, afterRows.data(), K, nextLines, terminalLines, rew, emptyNext,
                        capNext, guideStatEmpty, tBase.rolloutMargin, topClear, bAfter, gs.nextP,
                        nextCanPlay, &w.inTbQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD],
                        &w.rawNnQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD]);
                  } else {
                    for (int o = 0; o < vpb; ++o) {
                      qc[o] = rew;
                    }
                  }
                }
              }

              if (useGuide) {
                detail::applyGuidedOutCellsQ(*ws, w.cellIsGuidedOut, w.inTbQ, w.rawNnQ, anyInTb,
                                             vpb);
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
                  sample.horizon = {curHorizon[0], curHorizon[1], curHorizon[2], curHorizon[3]};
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
                          static_cast<float>(static_cast<double>(parentRow[o]) / curScale);
                    }
                  }
                  sample.bestQStar = bestQ;
                  sample.moves.assign(w.candsBuf.begin(), w.candsBuf.end());
                  gameVec.push_back(std::move(sample));
                }
              }

              // Advance rollout state.
              int pickCell = 0;
              int pickBucket = 0;
              if (gs.eps > 0.0 && nCells > 1 && gs.rng.nextUniform01() < gs.eps) {
                ensureBestBuckets();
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
              gs.lines += static_cast<int>(ws->cell(pickCell).lc);
              gs.step++;
              gs.steps++;
              gs.curP = gs.nextP;
              gs.nextP = gs.rng.sampleNextPiece(rngMode, gs.curP);
              if (gs.lines >= terminalLines || !fhTb.hasLineCount(gs.lines)) {
                gs.alive = false;
              }
            }
            if (gs.alive && gs.step < tBase.maxPiecesPerGame) {
              localAnyAlive = true;
            }
          }
        }
        if (localAnyAlive) {
          anyAliveAfterBand.store(true, std::memory_order_relaxed);
        }
      });

      // Sparse-anchor-safe eviction of slices no longer needed at lines >= bandEnd.
      fhTb.adviseSlicesDontNeedBefore(bandStart, bandEnd);
      if (!anyAliveAfterBand.load(std::memory_order_relaxed)) {
        stoppedBandEnd = bandEnd;
        break;
      }
    }
    if (stoppedBandEnd <= maxLines) {
      fhTb.adviseLineRangeDontNeed(stoppedBandEnd, maxLines);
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
  if (hasPrefix && !prefixReleased && onPrefixComplete) {
    onPrefixComplete();
    prefixReleased = true;
  }
}

template <typename FhTbType, typename PrefixTbType = IndexedDasRtTablebase>
inline DistillDataset20 sampleDistillDatasetFhRt20(
    const FhTbType &fhTb, const DasRtMoveTables &tables, const TinyDasNet *guideNn,
    const FhDistillSampleConfig20 &fhCfg, const PrefixTbType *prefixTb = nullptr,
    const TinyDasNet *prefixNn = nullptr, const std::function<void()> &onPrefixComplete = {}) {
  DistillDataset20 trainOut{};
  DistillDataset20 valUnused{};
  sampleTrainAndValDistillFhRt20(fhTb, tables, guideNn, fhCfg, nullptr, trainOut, valUnused,
                                 prefixTb, prefixNn, onPrefixComplete);
  return trainOut;
}

} // namespace das

#endif // DAS_TABLEBASE_RT_NN_BOUNDARY_20ROW_HPP
