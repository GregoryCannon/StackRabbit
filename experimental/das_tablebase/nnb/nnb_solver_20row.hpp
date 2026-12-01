#ifndef DAS_TABLEBASE_NNB_SOLVER_20ROW_HPP
#define DAS_TABLEBASE_NNB_SOLVER_20ROW_HPP

// Stationary No-Next-Box (no mid-air adjustments) Modified Policy Iteration solver for 20-row
// 10 Hz pure DAS NES Tetris (SRTBN002).
//
// Supports two exact Bellman modes:
//   - NnbMode::Scalar  V(b)       = sum_c p(c) * max_{a in Moves(b, c)} [r(a) + delta(lc) * V(b')]
//   - NnbMode::Piece   V(b, prev) = sum_c P(c|prev) * max_{a in Moves(b, c)}
//                                       [r(a) + delta(lc) * V(b', c)]
//
// Reuses core_20row, FlatBoardIndex, PolicyActionStore20, and PersistentWorkerPool read-only from
// experimental/das_tablebase/.

#include "../core_20row.hpp"
#include "../solver_20row.hpp"
#include "../tablebase_io_20row.hpp"
#include "nnb_io_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace das::nnb {

inline constexpr size_t NNB_ACTIONS_PER_BOARD = static_cast<size_t>(NUM_PIECES); // 7

// Default hard-boundary evaluator (zero continuation outside the tablebase).
struct NoOpNnbBoundaryEval20 {
  static constexpr bool enabled = false;
  void evalScaledNonNeg(const uint16_t /*afterRows*/[BOARD_ROWS], NnbMode /*mode*/,
                        double /*outVals*/[NUM_PIECES]) const noexcept {}
  double margin() const noexcept { return 0.0; }
};

namespace detail {

#if defined(__GNUC__) || defined(__clang__)
#define DAS_NNB_NOINLINE __attribute__((noinline))
#else
#define DAS_NNB_NOINLINE
#endif

// Per-worker direct-mapped cache of scaled non-negative out-of-TB boundary predictions keyed by
// BoardKey. Stores exact doubles so cache hits match misses bit-for-bit (preserving 1T == MT and
// Soft-MC parity). Templated on NnbMode so Scalar entries fit 32 B aligned (4 entries per 128 B
// cache line, zero splits, ~8.4 MB/worker) while Piece uses 72 B (~18.9 MB/worker). Freed
// immediately after outer iteration 1.
template <NnbMode Mode> class SoftBoundaryCacheNnb20 {
public:
  static constexpr size_t NUM_SLOTS = 262144;
  static constexpr size_t MASK = NUM_SLOTS - 1;
  static_assert((NUM_SLOTS & (NUM_SLOTS - 1)) == 0, "NUM_SLOTS must be power of two");

  struct ScalarEntry {
    alignas(32) BoardKey key = EMPTY_KEY;
    double val = 0.0;
    uint64_t pad = 0;
  };
  static_assert(sizeof(ScalarEntry) == 32, "Scalar cache entry must be 32 bytes aligned");

  struct PieceEntry {
    BoardKey key = EMPTY_KEY;
    double vals[NUM_PIECES] = {};
  };

  using Entry = std::conditional_t<Mode == NnbMode::Scalar, ScalarEntry, PieceEntry>;

  SoftBoundaryCacheNnb20() : slots_(NUM_SLOTS) {}

  bool lookupSlot(BoardKey key, int slot, double &outVal) const noexcept {
    const Entry &e = slots_[static_cast<size_t>(hashBoardKeySlot(key)) & MASK];
    if (e.key != key) {
      return false;
    }
    if constexpr (Mode == NnbMode::Scalar) {
      outVal = e.val;
    } else {
      assert(slot >= 0 && slot < NUM_PIECES);
      outVal = e.vals[slot];
    }
    return true;
  }

  void store(BoardKey key, const double vals[NUM_PIECES]) noexcept {
    Entry &e = slots_[static_cast<size_t>(hashBoardKeySlot(key)) & MASK];
    e.key = key;
    if constexpr (Mode == NnbMode::Scalar) {
      e.val = vals[0];
    } else {
      for (int i = 0; i < NUM_PIECES; ++i) {
        e.vals[i] = vals[i];
      }
    }
  }

private:
  std::vector<Entry> slots_;
};

// Out-of-line cache-miss NNUE path keeps the hot in-TB / cache-hit loop stack frame < 2 KB on
// ARM64 (avoiding ___chkstk_darwin probes).
template <NnbMode Mode, typename BoundaryFn>
DAS_NNB_NOINLINE inline void evalOutBoundaryMissNnb(const uint16_t afterRows[BOARD_ROWS],
                                                    BoardKey afterKey, const BoundaryFn &boundaryFn,
                                                    SoftBoundaryCacheNnb20<Mode> *cache,
                                                    double outVals[NUM_PIECES]) noexcept {
  constexpr int count = (Mode == NnbMode::Scalar) ? 1 : NUM_PIECES;
  boundaryFn.evalScaledNonNeg(afterRows, Mode, outVals);
  for (int i = 0; i < count; ++i) {
    if (!std::isfinite(outVals[i]) || outVals[i] < 0.0) {
      outVals[i] = 0.0;
    }
  }
  if (cache != nullptr) {
    cache->store(afterKey, outVals);
  }
}

template <NnbMode Mode, typename BoundaryFn>
inline double evalOutContinuationNnb(const uint16_t afterRows[BOARD_ROWS], BoardKey afterKey,
                                     int prevPiece, const BoundaryFn &boundaryFn,
                                     SoftBoundaryCacheNnb20<Mode> *cache) noexcept {
  const int slot = (Mode == NnbMode::Scalar) ? 0 : prevPiece;
  double v = 0.0;
  const bool hit = (cache != nullptr) && cache->lookupSlot(afterKey, slot, v);
  if (!hit) {
    double vals[NUM_PIECES] = {};
    evalOutBoundaryMissNnb<Mode>(afterRows, afterKey, boundaryFn, cache, vals);
    v = vals[static_cast<size_t>(slot)];
  }
  const double m = std::max(0.0, boundaryFn.margin());
  return (v > m) ? (v - m) : 0.0;
}

// Evaluates the exact NNB Bellman Q-backup for a single (board, curPiece):
//   Q(b, c) = max_{a in Moves(b, c)} [ r(a) + delta(lc_a) * cont(b'_a, c) ]
// where cont(b'_a, c) is V(b'_a) in Scalar mode or V(b'_a, prev = c) in Piece mode.
// Tracks in-TB and out-of-TB optima separately so iter-1 and iter-2+ tie-breaking match
// bit-for-bit (bestOut wins exact ties against bestIn, matching iter-2+ bestOutStore seeding).
template <NnbMode Mode, bool RecordActions, typename BoundaryFn>
inline double
computeNnbPieceBackup20(const Board20 &board, const TuckSetupInfo &tucks, int curPiece, int gravity,
                        const FlatBoardIndex &index, const std::vector<double> &vCur,
                        const StepDiscountTable20 &disc, const BoundaryFn &boundaryFn,
                        SoftBoundaryCacheNnb20<Mode> *cache, const uint32_t *bestOutRead,
                        PlacementList &pl, uint32_t *outAction = nullptr,
                        uint32_t *bestOutWrite = nullptr, bool *sawOverflow = nullptr) noexcept {
  findPlacements10Hz(board, tucks, curPiece, gravity, pl);

  double bestInQ = 0.0;
  bool haveBestIn = false;
  uint32_t bestInAct = packPolicyAction(INVALID_BOARD_ID, 0);

  double bestOutQ = 0.0;
  bool haveBestOut = false;
  uint32_t bestOutAct = packPolicyAction(INVALID_BOARD_ID, 0);

  const bool useCachedOut = BoundaryFn::enabled && (bestOutRead != nullptr);
  if constexpr (BoundaryFn::enabled) {
    if (useCachedOut && isTerminalPayoff(*bestOutRead)) {
      haveBestOut = true;
      bestOutQ = unpackTerminalPayoff(*bestOutRead);
      bestOutAct = *bestOutRead;
    }
  }

  uint16_t afterRows[BOARD_ROWS];

  for (int m = 0; m < pl.count; ++m) {
    const CompactPlacement &p = pl.data[m];
    const uint8_t lc = applyPlacement20(board, curPiece, p.rot, p.x, p.y, afterRows);
    const double rew = REWARD_NORM_TETRIS[lc];
    const double dFac = disc.f[lc];
    const int sr =
        (lc == 0)
            ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;

    BoardKey afterKey{};
    const bool fitsKey = encodeBoardKey(afterRows, afterKey, sr);
    const uint32_t cid = fitsKey ? index.find(afterKey) : INVALID_BOARD_ID;

    if (cid != INVALID_BOARD_ID) {
      const double cont =
          (Mode == NnbMode::Scalar)
              ? vCur[static_cast<size_t>(cid)]
              : vCur[static_cast<size_t>(cid) * NUM_PIECES + static_cast<size_t>(curPiece)];
      const double q = rew + dFac * cont;
      if (!haveBestIn || q > bestInQ) {
        haveBestIn = true;
        bestInQ = q;
        bestInAct = packPolicyAction(cid, lc);
      }
    } else if (!useCachedOut) {
      if constexpr (BoundaryFn::enabled) {
        // Gate Soft-Boundary NN continuation strictly on fitsKey == true (>= 10 holes -> 0.0) so
        // unrepresentable boards can never become uncorrectable OOD reward-hacking sinks.
        double qRaw = rew;
        if (fitsKey) {
          const double cont =
              evalOutContinuationNnb<Mode>(afterRows, afterKey, curPiece, boundaryFn, cache);
          qRaw = rew + dFac * cont;
        }
        if (qRaw > TERMINAL_MAX_PAYOFF && sawOverflow != nullptr) {
          *sawOverflow = true;
        }
        const uint32_t termWord = packTerminalPayoff(qRaw);
        const double qQuant = unpackTerminalPayoff(termWord);
        if (!haveBestOut || qQuant > bestOutQ) {
          haveBestOut = true;
          bestOutQ = qQuant;
          bestOutAct = termWord;
        }
      } else {
        if (!haveBestOut || rew > bestOutQ) {
          haveBestOut = true;
          bestOutQ = rew;
          bestOutAct = packPolicyAction(INVALID_BOARD_ID, lc);
        }
      }
    }
  }

  if constexpr (BoundaryFn::enabled) {
    if (bestOutWrite != nullptr) {
      *bestOutWrite = haveBestOut ? bestOutAct : packPolicyAction(INVALID_BOARD_ID, 0);
    }
  }

  double bestQ = 0.0;
  uint32_t bestAct = packPolicyAction(INVALID_BOARD_ID, 0);
  if (haveBestOut) {
    bestQ = bestOutQ;
    bestAct = bestOutAct;
    if (haveBestIn && bestInQ > bestQ) {
      bestQ = bestInQ;
      bestAct = bestInAct;
    }
  } else if (haveBestIn) {
    bestQ = bestInQ;
    bestAct = bestInAct;
  }

  if constexpr (RecordActions) {
    if (outAction != nullptr) {
      *outAction = bestAct;
    }
  }
  return bestQ;
}

inline bool initializeNnbValuesFromWarmStart(const std::vector<BoardKey> &sortedKeys,
                                             const MappedNnbTablebase &initTb, NnbMode mode,
                                             double initScale, std::vector<double> &vCur,
                                             size_t &outMatched, std::string &errOut) {
  outMatched = 0;
  if (!initTb.isV2()) {
    errOut = "Warm-start tablebase must be SRTBN002 (V(b, prev)); convert legacy SRTBN001 first";
    return false;
  }
  if (initTb.mode() != mode) {
    errOut = "Warm-start SRTBN002 mode does not match solver --mode";
    return false;
  }
  if (!std::isfinite(initScale) || initScale <= 0.0) {
    errOut = "Invalid --init-scale (must be finite and > 0)";
    return false;
  }
  const uint64_t initCount = initTb.size();
  if (initCount == 0 || sortedKeys.empty()) {
    return true;
  }
  uint64_t j = 0;
  BoardKey prevKey{};
  bool havePrev = false;
  float row[NUM_PIECES];

  auto advanceInit = [&](uint64_t &idx) -> bool {
    const BoardKey k = initTb.keyAt(idx);
    if (havePrev && k <= prevKey) {
      errOut = "Warm-start SRTBN002 keys are not strictly sorted ascending";
      return false;
    }
    prevKey = k;
    havePrev = true;
    ++idx;
    return true;
  };

  for (size_t i = 0; i < sortedKeys.size() && j < initCount; ++i) {
    const BoardKey target = sortedKeys[i];
    while (j < initCount && initTb.keyAt(j) < target) {
      if (!advanceInit(j)) {
        return false;
      }
    }
    if (j < initCount && initTb.keyAt(j) == target) {
      if (mode == NnbMode::Scalar) {
        const float v = initTb.scalarValueAt(j);
        if (!std::isfinite(v) || v < 0.0f) {
          errOut = "Warm-start SRTBN002 contains non-finite or negative scalar value";
          return false;
        }
        const double scaled = static_cast<double>(v) * initScale;
        if (!std::isfinite(scaled) || scaled < 0.0) {
          errOut = "Warm-start scalar value overflowed after --init-scale";
          return false;
        }
        vCur[i] = scaled;
      } else {
        initTb.copyPieceValuesAt(j, row);
        double *dst = &vCur[i * NUM_PIECES];
        for (int p = 0; p < NUM_PIECES; ++p) {
          if (!std::isfinite(row[p]) || row[p] < 0.0f) {
            errOut = "Warm-start SRTBN002 contains non-finite or negative piece value";
            return false;
          }
          const double scaled = static_cast<double>(row[p]) * initScale;
          if (!std::isfinite(scaled) || scaled < 0.0) {
            errOut = "Warm-start piece value overflowed after --init-scale";
            return false;
          }
          dst[p] = scaled;
        }
      }
      ++outMatched;
      if (!advanceInit(j)) {
        return false;
      }
    }
  }
  return true;
}

template <NnbMode Mode, typename BoundaryFn>
inline bool runNnbPolicyImprovementSweep20(
    const std::vector<BoardKey> &sortedKeys, int gravity, const FlatBoardIndex &index,
    const das::detail::TransitionProbMatrix &transProb,
    const std::array<double, NUM_PIECES> &openingProb, const StepDiscountTable20 &disc,
    const BoundaryFn &boundaryFn, std::vector<SoftBoundaryCacheNnb20<Mode>> *threadCaches,
    das::detail::PolicyActionStore20 *bestOutStore, bool writeBestOut,
    das::detail::PersistentWorkerPool &pool, size_t minParallelBoards,
    const std::vector<double> &vCur, std::vector<double> &vNext,
    das::detail::PolicyActionStore20 &policyStore, double &outMaxDiff, double &outMaxVal,
    std::string &errOut) {
  const size_t n = sortedKeys.size();
  const int threads = pool.numThreads();
  const size_t chunkStride = policyStore.isDisk() ? das::detail::PolicyActionStore20::CHUNK_BOARDS
                                                  : std::max<size_t>(1, n);
  constexpr size_t DYNAMIC_BOARD_CHUNK = 1024;
  double sweepMaxDiff = 0.0;
  double sweepMaxVal = 0.0;
  std::vector<double> threadMaxDiff(static_cast<size_t>(threads), 0.0);
  std::vector<double> threadMaxVal(static_cast<size_t>(threads), 0.0);
  std::atomic<bool> sawNonFinite{false};
  std::atomic<bool> sawOverflow{false};

  for (size_t chunkBegin = 0; chunkBegin < n; chunkBegin += chunkStride) {
    const size_t chunkEnd = std::min(n, chunkBegin + chunkStride);
    const size_t chunkCount = chunkEnd - chunkBegin;
    uint32_t *chunkActions = policyStore.beginWriteChunk(chunkBegin, chunkCount);
    uint32_t *chunkBestOutWrite = nullptr;
    const uint32_t *chunkBestOutRead = nullptr;
    if constexpr (BoundaryFn::enabled) {
      if (bestOutStore != nullptr) {
        if (writeBestOut) {
          chunkBestOutWrite = bestOutStore->beginWriteChunk(chunkBegin, chunkCount);
        } else {
          chunkBestOutRead = bestOutStore->readChunk(chunkBegin, chunkCount, &errOut);
          if (chunkBestOutRead == nullptr) {
            return false;
          }
        }
      }
    }
    std::fill(threadMaxDiff.begin(), threadMaxDiff.end(), 0.0);
    std::fill(threadMaxVal.begin(), threadMaxVal.end(), 0.0);

    auto processRange = [&](int tid, size_t subBegin, size_t subEnd, PlacementList &pl,
                            SoftBoundaryCacheNnb20<Mode> *cache, double &localMaxDiff,
                            double &localMaxVal, bool &localOverflow) {
      (void)tid;
      for (size_t i = subBegin; i < subEnd; ++i) {
        const Board20 board = Board20::fromKey(sortedKeys[i]);
        const TuckSetupInfo tucks = computeTuckSetupInfo(board);
        const size_t localIdx = i - chunkBegin;
        uint32_t *boardActions = &chunkActions[localIdx * NNB_ACTIONS_PER_BOARD];
        uint32_t *boardBestOutWrite = (chunkBestOutWrite != nullptr)
                                          ? &chunkBestOutWrite[localIdx * NNB_ACTIONS_PER_BOARD]
                                          : nullptr;
        const uint32_t *boardBestOutRead = (chunkBestOutRead != nullptr)
                                               ? &chunkBestOutRead[localIdx * NNB_ACTIONS_PER_BOARD]
                                               : nullptr;

        if constexpr (Mode == NnbMode::Scalar) {
          double expectedV = 0.0;
          for (int c = 0; c < NUM_PIECES; ++c) {
            const double bestC = computeNnbPieceBackup20<NnbMode::Scalar, true>(
                board, tucks, c, gravity, index, vCur, disc, boundaryFn, cache,
                (boardBestOutRead != nullptr) ? &boardBestOutRead[c] : nullptr, pl,
                &boardActions[c], (boardBestOutWrite != nullptr) ? &boardBestOutWrite[c] : nullptr,
                &localOverflow);
            expectedV += openingProb[static_cast<size_t>(c)] * bestC;
          }
          vNext[i] = expectedV;
          if (!std::isfinite(expectedV)) {
            sawNonFinite.store(true, std::memory_order_relaxed);
          } else {
            if (expectedV > localMaxVal) {
              localMaxVal = expectedV;
            }
            const double diff = std::abs(expectedV - vCur[i]);
            if (diff > localMaxDiff) {
              localMaxDiff = diff;
            }
          }
        } else {
          double qPiece[NUM_PIECES];
          for (int c = 0; c < NUM_PIECES; ++c) {
            qPiece[c] = computeNnbPieceBackup20<NnbMode::Piece, true>(
                board, tucks, c, gravity, index, vCur, disc, boundaryFn, cache,
                (boardBestOutRead != nullptr) ? &boardBestOutRead[c] : nullptr, pl,
                &boardActions[c], (boardBestOutWrite != nullptr) ? &boardBestOutWrite[c] : nullptr,
                &localOverflow);
          }
          const double *oldRow = &vCur[i * NUM_PIECES];
          double *newRow = &vNext[i * NUM_PIECES];
          for (int p = 0; p < NUM_PIECES; ++p) {
            const auto &probs = transProb[static_cast<size_t>(p)];
            double vp = 0.0;
            for (int c = 0; c < NUM_PIECES; ++c) {
              vp += probs[static_cast<size_t>(c)] * qPiece[c];
            }
            newRow[p] = vp;
            if (!std::isfinite(vp)) {
              sawNonFinite.store(true, std::memory_order_relaxed);
            } else {
              if (vp > localMaxVal) {
                localMaxVal = vp;
              }
              const double diff = std::abs(vp - oldRow[p]);
              if (diff > localMaxDiff) {
                localMaxDiff = diff;
              }
            }
          }
        }
      }
    };

    if (threads <= 1 || chunkCount < minParallelBoards) {
      PlacementList pl;
      SoftBoundaryCacheNnb20<Mode> *cache =
          (threadCaches != nullptr) ? &(*threadCaches)[0] : nullptr;
      double localMaxDiff = 0.0;
      double localMaxVal = 0.0;
      bool localOverflow = false;
      processRange(0, chunkBegin, chunkEnd, pl, cache, localMaxDiff, localMaxVal, localOverflow);
      if (localOverflow) {
        sawOverflow.store(true, std::memory_order_relaxed);
      }
      threadMaxDiff[0] = localMaxDiff;
      threadMaxVal[0] = localMaxVal;
    } else {
      // Dynamic atomic chunking eliminates height-correlated NNUE load skew on BoardKey-sorted
      // chunks while preserving bit-for-bit 1T == MT equivalence.
      std::atomic<size_t> nextBoard{chunkBegin};
      pool.run([&](int tid) {
        PlacementList pl;
        SoftBoundaryCacheNnb20<Mode> *cache =
            (threadCaches != nullptr) ? &(*threadCaches)[static_cast<size_t>(tid)] : nullptr;
        double localMaxDiff = 0.0;
        double localMaxVal = 0.0;
        bool localOverflow = false;
        while (true) {
          const size_t b0 = nextBoard.fetch_add(DYNAMIC_BOARD_CHUNK, std::memory_order_relaxed);
          if (b0 >= chunkEnd) {
            break;
          }
          const size_t b1 = std::min(chunkEnd, b0 + DYNAMIC_BOARD_CHUNK);
          processRange(tid, b0, b1, pl, cache, localMaxDiff, localMaxVal, localOverflow);
        }
        if (localOverflow) {
          sawOverflow.store(true, std::memory_order_relaxed);
        }
        threadMaxDiff[static_cast<size_t>(tid)] = localMaxDiff;
        threadMaxVal[static_cast<size_t>(tid)] = localMaxVal;
      });
    }

    if (sawNonFinite.load(std::memory_order_relaxed)) {
      errOut = "Non-finite value encountered during NNB policy-improvement sweep";
      return false;
    }
    if (sawOverflow.load(std::memory_order_relaxed)) {
      errOut = "Soft-boundary terminal payoff exceeded TERMINAL_MAX_PAYOFF ("
               + std::to_string(TERMINAL_MAX_PAYOFF)
               + ")";
      return false;
    }
    sweepMaxDiff =
        std::max(sweepMaxDiff, *std::max_element(threadMaxDiff.begin(), threadMaxDiff.end()));
    sweepMaxVal =
        std::max(sweepMaxVal, *std::max_element(threadMaxVal.begin(), threadMaxVal.end()));

    if (!policyStore.finishWriteChunk(chunkBegin, chunkCount, &errOut)) {
      return false;
    }
    if constexpr (BoundaryFn::enabled) {
      if (bestOutStore != nullptr && writeBestOut) {
        if (!bestOutStore->finishWriteChunk(chunkBegin, chunkCount, &errOut)) {
          return false;
        }
      }
    }
  }
  outMaxDiff = sweepMaxDiff;
  outMaxVal = sweepMaxVal;
  return true;
}

template <NnbMode Mode>
inline bool
runNnbPolicyEvalSweep20(size_t numBoards, const das::detail::TransitionProbMatrix &transProb,
                        const std::array<double, NUM_PIECES> &openingProb,
                        const StepDiscountTable20 &disc, das::detail::PersistentWorkerPool &pool,
                        size_t minParallelBoards, const std::vector<double> &vCur,
                        std::vector<double> &vNext, das::detail::PolicyActionStore20 &policyStore,
                        double &outMaxDiff, double &outMaxVal, std::string &errOut) {
  const int threads = pool.numThreads();
  const size_t chunkStride = policyStore.isDisk() ? das::detail::PolicyActionStore20::CHUNK_BOARDS
                                                  : std::max<size_t>(1, numBoards);
  double sweepMaxDiff = 0.0;
  double sweepMaxVal = 0.0;
  std::vector<double> threadMaxDiff(static_cast<size_t>(threads), 0.0);
  std::vector<double> threadMaxVal(static_cast<size_t>(threads), 0.0);
  std::atomic<bool> sawNonFinite{false};

  for (size_t chunkBegin = 0; chunkBegin < numBoards; chunkBegin += chunkStride) {
    const size_t chunkEnd = std::min(numBoards, chunkBegin + chunkStride);
    const size_t chunkCount = chunkEnd - chunkBegin;
    const uint32_t *chunkActions = policyStore.readChunk(chunkBegin, chunkCount, &errOut);
    if (chunkActions == nullptr) {
      return false;
    }
    std::fill(threadMaxDiff.begin(), threadMaxDiff.end(), 0.0);
    std::fill(threadMaxVal.begin(), threadMaxVal.end(), 0.0);

    pool.runSubrange(
        chunkBegin, chunkEnd, minParallelBoards, [&](int tid, size_t subBegin, size_t subEnd) {
          double localMaxDiff = 0.0;
          double localMaxVal = 0.0;
          bool localNonFinite = false;
          const StepDiscountTable20 localDisc = disc;
          const double *__restrict__ vCurPtr = vCur.data();
          double *__restrict__ vNextPtr = vNext.data();
          const uint32_t *__restrict__ chunkActPtr = chunkActions;
          const size_t localChunkBegin = chunkBegin;

          constexpr size_t PREFETCH_AHEAD = 8;
          if constexpr (Mode == NnbMode::Scalar) {
            const size_t zeroIdx = numBoards;
            for (size_t i = subBegin; i < subEnd; ++i) {
              if (i + PREFETCH_AHEAD < subEnd) {
                const uint32_t *pfActs =
                    &chunkActPtr[(i + PREFETCH_AHEAD - localChunkBegin) * NNB_ACTIONS_PER_BOARD];
                for (int c = 0; c < NUM_PIECES; ++c) {
                  const uint32_t pfPacked = pfActs[c];
                  if (!isTerminalPayoff(pfPacked)) {
                    const uint32_t pfRaw = pfPacked & ACTION_CHILD_MASK;
                    const size_t pfIdx =
                        (pfRaw == ACTION_OUT_CHILD) ? zeroIdx : static_cast<size_t>(pfRaw);
                    __builtin_prefetch(&vCurPtr[pfIdx], 0, 1);
                  }
                }
              }
              const uint32_t *boardActions =
                  &chunkActPtr[(i - localChunkBegin) * NNB_ACTIONS_PER_BOARD];
              double expectedV = 0.0;
              for (int c = 0; c < NUM_PIECES; ++c) {
                const uint32_t packed = boardActions[c];
                double q = 0.0;
                if (isTerminalPayoff(packed)) {
                  q = unpackTerminalPayoff(packed);
                } else {
                  const uint8_t lc = unpackPolicyLines(packed);
                  const uint32_t rawChild = packed & ACTION_CHILD_MASK;
                  const size_t childIdx =
                      (rawChild == ACTION_OUT_CHILD) ? zeroIdx : static_cast<size_t>(rawChild);
                  q = REWARD_NORM_TETRIS[lc] + localDisc.f[lc] * vCurPtr[childIdx];
                }
                expectedV += openingProb[static_cast<size_t>(c)] * q;
              }
              vNextPtr[i] = expectedV;
              if (!std::isfinite(expectedV)) {
                localNonFinite = true;
              } else {
                if (expectedV > localMaxVal) {
                  localMaxVal = expectedV;
                }
                const double diff = std::abs(expectedV - vCurPtr[i]);
                if (diff > localMaxDiff) {
                  localMaxDiff = diff;
                }
              }
            }
          } else {
            const size_t zeroRowBase = numBoards * NUM_PIECES;
            for (size_t i = subBegin; i < subEnd; ++i) {
              if (i + PREFETCH_AHEAD < subEnd) {
                const uint32_t *pfActs =
                    &chunkActPtr[(i + PREFETCH_AHEAD - localChunkBegin) * NNB_ACTIONS_PER_BOARD];
                for (int c = 0; c < NUM_PIECES; ++c) {
                  const uint32_t pfPacked = pfActs[c];
                  if (!isTerminalPayoff(pfPacked)) {
                    const uint32_t pfRaw = pfPacked & ACTION_CHILD_MASK;
                    const size_t pfIdx =
                        (pfRaw == ACTION_OUT_CHILD)
                            ? zeroRowBase
                            : (static_cast<size_t>(pfRaw) * NUM_PIECES + static_cast<size_t>(c));
                    __builtin_prefetch(&vCurPtr[pfIdx], 0, 1);
                  }
                }
              }
              const uint32_t *boardActions =
                  &chunkActPtr[(i - localChunkBegin) * NNB_ACTIONS_PER_BOARD];
              double qPiece[NUM_PIECES];
              for (int c = 0; c < NUM_PIECES; ++c) {
                const uint32_t packed = boardActions[c];
                if (isTerminalPayoff(packed)) {
                  qPiece[c] = unpackTerminalPayoff(packed);
                } else {
                  const uint8_t lc = unpackPolicyLines(packed);
                  const uint32_t rawChild = packed & ACTION_CHILD_MASK;
                  const size_t childIdx =
                      (rawChild == ACTION_OUT_CHILD)
                          ? zeroRowBase
                          : (static_cast<size_t>(rawChild) * NUM_PIECES + static_cast<size_t>(c));
                  qPiece[c] = REWARD_NORM_TETRIS[lc] + localDisc.f[lc] * vCurPtr[childIdx];
                }
              }
              const double *oldRow = &vCurPtr[i * NUM_PIECES];
              double *__restrict__ newRow = &vNextPtr[i * NUM_PIECES];
              for (int p = 0; p < NUM_PIECES; ++p) {
                const auto &probs = transProb[static_cast<size_t>(p)];
                double vp = 0.0;
                for (int c = 0; c < NUM_PIECES; ++c) {
                  vp += probs[static_cast<size_t>(c)] * qPiece[c];
                }
                newRow[p] = vp;
                if (!std::isfinite(vp)) {
                  localNonFinite = true;
                } else {
                  if (vp > localMaxVal) {
                    localMaxVal = vp;
                  }
                  const double diff = std::abs(vp - oldRow[p]);
                  if (diff > localMaxDiff) {
                    localMaxDiff = diff;
                  }
                }
              }
            }
          }
          if (localNonFinite) {
            sawNonFinite.store(true, std::memory_order_relaxed);
          }
          threadMaxDiff[static_cast<size_t>(tid)] = localMaxDiff;
          threadMaxVal[static_cast<size_t>(tid)] = localMaxVal;
        });

    if (sawNonFinite.load(std::memory_order_relaxed)) {
      errOut = "Non-finite value encountered during NNB policy-evaluation sweep";
      return false;
    }
    sweepMaxDiff =
        std::max(sweepMaxDiff, *std::max_element(threadMaxDiff.begin(), threadMaxDiff.end()));
    sweepMaxVal =
        std::max(sweepMaxVal, *std::max_element(threadMaxVal.begin(), threadMaxVal.end()));
  }
  outMaxDiff = sweepMaxDiff;
  outMaxVal = sweepMaxVal;
  return true;
}

template <NnbMode Mode, typename BoundaryFn>
inline bool computeExactNnbBellmanResidual20(
    const std::vector<BoardKey> &sortedKeys, int gravity, const FlatBoardIndex &index,
    const das::detail::TransitionProbMatrix &transProb,
    const std::array<double, NUM_PIECES> &openingProb, const StepDiscountTable20 &disc,
    const BoundaryFn &boundaryFn, das::detail::PolicyActionStore20 *bestOutStore,
    das::detail::PersistentWorkerPool &pool, size_t minParallelBoards,
    const std::vector<double> &vCur, double &outResidual, std::string &errOut) {
  const size_t n = sortedKeys.size();
  const int threads = pool.numThreads();
  const bool useBestOut = BoundaryFn::enabled && (bestOutStore != nullptr);
  const size_t chunkStride = (useBestOut && bestOutStore->isDisk())
                                 ? das::detail::PolicyActionStore20::CHUNK_BOARDS
                                 : std::max<size_t>(1, n);
  double maxResidual = 0.0;
  std::vector<double> threadMaxDiff(static_cast<size_t>(threads), 0.0);

  for (size_t chunkBegin = 0; chunkBegin < n; chunkBegin += chunkStride) {
    const size_t chunkEnd = std::min(n, chunkBegin + chunkStride);
    const size_t chunkCount = chunkEnd - chunkBegin;
    const uint32_t *chunkBestOutRead = nullptr;
    if constexpr (BoundaryFn::enabled) {
      if (useBestOut) {
        chunkBestOutRead = bestOutStore->readChunk(chunkBegin, chunkCount, &errOut);
        if (chunkBestOutRead == nullptr) {
          return false;
        }
      }
    }
    std::fill(threadMaxDiff.begin(), threadMaxDiff.end(), 0.0);

    pool.runSubrange(
        chunkBegin, chunkEnd, minParallelBoards, [&](int tid, size_t subBegin, size_t subEnd) {
          PlacementList pl;
          double localMax = 0.0;
          for (size_t i = subBegin; i < subEnd; ++i) {
            const Board20 board = Board20::fromKey(sortedKeys[i]);
            const TuckSetupInfo tucks = computeTuckSetupInfo(board);
            const uint32_t *boardBestOutRead =
                (chunkBestOutRead != nullptr)
                    ? &chunkBestOutRead[(i - chunkBegin) * NNB_ACTIONS_PER_BOARD]
                    : nullptr;
            if constexpr (Mode == NnbMode::Scalar) {
              double expectedV = 0.0;
              for (int c = 0; c < NUM_PIECES; ++c) {
                const double bestC = computeNnbPieceBackup20<NnbMode::Scalar, false>(
                    board, tucks, c, gravity, index, vCur, disc, boundaryFn,
                    static_cast<SoftBoundaryCacheNnb20<NnbMode::Scalar> *>(nullptr),
                    (boardBestOutRead != nullptr) ? &boardBestOutRead[c] : nullptr, pl);
                expectedV += openingProb[static_cast<size_t>(c)] * bestC;
              }
              const double diff = std::abs(expectedV - vCur[i]);
              if (diff > localMax) {
                localMax = diff;
              }
            } else {
              double qPiece[NUM_PIECES];
              for (int c = 0; c < NUM_PIECES; ++c) {
                qPiece[c] = computeNnbPieceBackup20<NnbMode::Piece, false>(
                    board, tucks, c, gravity, index, vCur, disc, boundaryFn,
                    static_cast<SoftBoundaryCacheNnb20<NnbMode::Piece> *>(nullptr),
                    (boardBestOutRead != nullptr) ? &boardBestOutRead[c] : nullptr, pl);
              }
              const double *curRow = &vCur[i * NUM_PIECES];
              for (int p = 0; p < NUM_PIECES; ++p) {
                const auto &probs = transProb[static_cast<size_t>(p)];
                double vp = 0.0;
                for (int c = 0; c < NUM_PIECES; ++c) {
                  vp += probs[static_cast<size_t>(c)] * qPiece[c];
                }
                const double diff = std::abs(vp - curRow[p]);
                if (diff > localMax) {
                  localMax = diff;
                }
              }
            }
          }
          threadMaxDiff[static_cast<size_t>(tid)] = localMax;
        });

    maxResidual =
        std::max(maxResidual, *std::max_element(threadMaxDiff.begin(), threadMaxDiff.end()));
  }
  outResidual = maxResidual;
  return true;
}

template <NnbMode Mode, typename BoundaryFn>
inline void solve20NnbMPIImpl(const std::vector<BoardKey> &sortedKeys, const SolveConfig20 &baseCfg,
                              double initScale, const BoundaryFn &boundaryFn,
                              const MappedNnbTablebase *initTb, SolveResult20 &res) {
  const auto tStart = std::chrono::steady_clock::now();
  const size_t n = sortedKeys.size();
  const int gravity = getGravity20(baseCfg.level);
  const int threads = std::max(1, baseCfg.numThreads);
  constexpr size_t vpb = (Mode == NnbMode::Scalar) ? 1U : static_cast<size_t>(NUM_PIECES);

  FlatBoardIndex index;
  if (!index.build(sortedKeys, &res.error)) {
    return;
  }

  // Account for both stores in Soft-Boundary mode and higher value-buffer RAM in Piece mode.
  constexpr size_t storeCount = BoundaryFn::enabled ? 2 : 1;
  const size_t effectiveDiskThreshold = (Mode == NnbMode::Piece)
                                            ? (baseCfg.autoDiskThresholdBoards / (2 * storeCount))
                                            : (baseCfg.autoDiskThresholdBoards / storeCount);
  const bool useDiskPolicy =
      (baseCfg.policyCacheMode == PolicyCacheMode::Disk)
      || (baseCfg.policyCacheMode == PolicyCacheMode::Auto && n > effectiveDiskThreshold);
  res.usedDiskPolicyCache = useDiskPolicy;

  das::detail::PolicyActionStore20 policyStore;
  if (!policyStore.init(n, useDiskPolicy, &res.error, NNB_ACTIONS_PER_BOARD)) {
    return;
  }

  std::unique_ptr<das::detail::PolicyActionStore20> bestOutStore;
  if constexpr (BoundaryFn::enabled) {
    bestOutStore = std::make_unique<das::detail::PolicyActionStore20>();
    if (!bestOutStore->init(n, useDiskPolicy, &res.error, NNB_ACTIONS_PER_BOARD)) {
      return;
    }
  }

  if (n > (std::numeric_limits<size_t>::max() / vpb) - 1) {
    res.error = "Value buffer allocation overflow";
    return;
  }
  // Extra zero sentinel row at index n avoids conditional branches in inner eval sweeps.
  std::vector<double> vCur((n + 1) * vpb, 0.0);
  std::vector<double> vNext((n + 1) * vpb, 0.0);

  if (initTb != nullptr && initTb->isLoaded()) {
    const bool warmOk = initializeNnbValuesFromWarmStart(sortedKeys, *initTb, Mode, initScale, vCur,
                                                         res.warmStartMatched, res.error);
    // Drop warm-start mmap pages immediately before MPI sweeps begin.
    initTb->adviseDontNeed();
    if (!warmOk) {
      return;
    }
  }

  const auto transProb = das::detail::buildTransitionProbMatrix(baseCfg.rngMode);
  std::array<double, NUM_PIECES> openingProb{};
  for (int c = 0; c < NUM_PIECES; ++c) {
    openingProb[static_cast<size_t>(c)] = openingPieceProb(baseCfg.rngMode, c);
  }
  const StepDiscountTable20 disc = StepDiscountTable20::make(baseCfg.gamma, baseCfg.discountMode);
  das::detail::PersistentWorkerPool pool(threads);

  std::unique_ptr<std::vector<SoftBoundaryCacheNnb20<Mode>>> threadCaches;
  if constexpr (BoundaryFn::enabled) {
    threadCaches =
        std::make_unique<std::vector<SoftBoundaryCacheNnb20<Mode>>>(static_cast<size_t>(threads));
  }

  const uint32_t emptyId = index.find(EMPTY_BOARD_KEY);
  auto currentEmptyEv = [&]() -> double {
    if (emptyId == INVALID_BOARD_ID) {
      return MISSING_BOARD_VALUE;
    }
    if constexpr (Mode == NnbMode::Scalar) {
      return vCur[static_cast<size_t>(emptyId)];
    } else {
      double ev = 0.0;
      const double *row = &vCur[static_cast<size_t>(emptyId) * NUM_PIECES];
      for (int c = 0; c < NUM_PIECES; ++c) {
        ev += openingProb[static_cast<size_t>(c)] * row[c];
      }
      return ev;
    }
  };

  for (int outer = 1; outer <= baseCfg.maxOuterIterations; ++outer) {
    const auto tIter = std::chrono::steady_clock::now();
    const bool writeBestOut = (outer == 1);
    double outerDiff = 0.0;
    double outerMaxV = 0.0;

    if (!runNnbPolicyImprovementSweep20<Mode>(
            sortedKeys, gravity, index, transProb, openingProb, disc, boundaryFn,
            writeBestOut ? threadCaches.get() : nullptr, bestOutStore.get(), writeBestOut, pool,
            baseCfg.minParallelBoards, vCur, vNext, policyStore, outerDiff, outerMaxV, res.error)) {
      return;
    }
    if (writeBestOut && threadCaches != nullptr) {
      threadCaches.reset(); // Release ~19 MB/worker cache immediately after iter 1.
    }

    vCur.swap(vNext);
    res.outerIterations = outer;
    res.finalOuterDiff = outerDiff;
    res.maxValue = outerMaxV;

    if (outerMaxV > baseCfg.maxValueDivergenceGuard) {
      res.error = "Divergence guard tripped: maxV="
                  + std::to_string(outerMaxV)
                  + " exceeded ceiling "
                  + std::to_string(baseCfg.maxValueDivergenceGuard);
      return;
    }

    int innerRan = 0;
    double lastInnerDiff = 0.0;
    if (outerDiff > baseCfg.tolerance && baseCfg.innerEvalSweeps > 0) {
      const double innerStop =
          std::max(baseCfg.tolerance * baseCfg.innerStopRatio, outerDiff * baseCfg.innerStopRatio);
      for (int inner = 1; inner <= baseCfg.innerEvalSweeps; ++inner) {
        double innerDiff = 0.0;
        double innerMaxV = 0.0;
        if (!runNnbPolicyEvalSweep20<Mode>(n, transProb, openingProb, disc, pool,
                                           baseCfg.minParallelBoards, vCur, vNext, policyStore,
                                           innerDiff, innerMaxV, res.error)) {
          return;
        }
        vCur.swap(vNext);
        ++innerRan;
        ++res.totalInnerSweeps;
        lastInnerDiff = innerDiff;
        res.maxValue = innerMaxV;
        if (innerMaxV > baseCfg.maxValueDivergenceGuard) {
          res.error = "Divergence guard tripped in inner sweep: maxV=" + std::to_string(innerMaxV);
          return;
        }
        if (innerDiff <= innerStop) {
          break;
        }
      }
    }

    if (baseCfg.verbose) {
      const double iterSec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tIter).count();
      fprintf(stderr,
              "[nnb-mpi] outer=%2d inner=%3d outerDiff=%.3e innerDiff=%.3e maxV=%.4f E[V(0)]=%.6f "
              "(%.2fs)\n",
              outer, innerRan, outerDiff, lastInnerDiff, res.maxValue, currentEmptyEv(), iterSec);
      fflush(stderr);
    }

    if (outerDiff <= baseCfg.tolerance) {
      res.converged = true;
      break;
    }
  }

  // Release vNext and policyStore before exact residual check to lower peak RAM at 20M-50M scale.
  std::vector<double>().swap(vNext);
  policyStore.close();

  if (!computeExactNnbBellmanResidual20<Mode>(
          sortedKeys, gravity, index, transProb, openingProb, disc, boundaryFn, bestOutStore.get(),
          pool, baseCfg.minParallelBoards, vCur, res.bellmanResidual, res.error)) {
    return;
  }

  res.emptyBoardValue = currentEmptyEv();
  vCur.resize(n * vpb); // Drop trailing zero sentinel row.
  // Note: SolveResult20::values holds flat numBoards * valuesPerBoard (1 for Scalar, 7 for Piece).
  res.values = std::move(vCur);
  res.elapsedSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
  res.ok = true;
}

} // namespace detail

struct NnbSolveConfig20 {
  NnbMode mode = NnbMode::Scalar;
  SolveConfig20 base{};
  double initScale = 1.0; // Optional warm-start multiplier (e.g., PerPiece -> PerLine bridge)

  NnbSolveConfig20() {
    // Base threshold (scaled down by storeCount and mode inside solve20NnbMPIImpl).
    base.autoDiskThresholdBoards = 30000000;
  }
};

// Note: On success, res.values stores flat numBoards * valuesPerBoard (1 for Scalar, 7 for Piece).
template <typename BoundaryFn = NoOpNnbBoundaryEval20>
inline SolveResult20 solve20NnbMPI(const std::vector<BoardKey> &sortedKeys,
                                   const NnbSolveConfig20 &cfg,
                                   const BoundaryFn &boundaryFn = NoOpNnbBoundaryEval20{},
                                   const MappedNnbTablebase *initTb = nullptr) {
  SolveResult20 res{};
  if (!std::isfinite(cfg.base.gamma) || cfg.base.gamma <= 0.0 || cfg.base.gamma > 1.0) {
    res.error = "Invalid gamma (must be in (0, 1])";
    return res;
  }
  if (!std::isfinite(cfg.base.tolerance) || cfg.base.tolerance <= 0.0) {
    res.error = "Invalid tolerance (must be > 0)";
    return res;
  }
  if (cfg.base.level != 18 && cfg.base.level != 19 && cfg.base.level != 29) {
    res.error = "Unsupported level (expected 18, 19, or 29)";
    return res;
  }
  if (cfg.base.maxOuterIterations <= 0) {
    res.error = "Invalid maxOuterIterations (must be >= 1)";
    return res;
  }
  if (cfg.base.innerEvalSweeps < 0) {
    res.error = "Invalid innerEvalSweeps (must be >= 0)";
    return res;
  }
  if (!std::isfinite(cfg.base.maxValueDivergenceGuard) || cfg.base.maxValueDivergenceGuard <= 0.0) {
    res.error = "Invalid maxValueDivergenceGuard (must be finite and > 0)";
    return res;
  }
  if (!std::isfinite(cfg.base.innerStopRatio) || cfg.base.innerStopRatio < 0.0) {
    res.error = "Invalid innerStopRatio (must be finite and >= 0)";
    return res;
  }
  if (sortedKeys.size() >= static_cast<size_t>(ACTION_OUT_CHILD)) {
    res.error = "Board count exceeds 28-bit policy childId capacity";
    return res;
  }
  if (!das::detail::validateSortedKeys(sortedKeys, &res.error)) {
    return res;
  }
  if (cfg.mode == NnbMode::Scalar) {
    detail::solve20NnbMPIImpl<NnbMode::Scalar>(sortedKeys, cfg.base, cfg.initScale, boundaryFn,
                                               initTb, res);
  } else {
    detail::solve20NnbMPIImpl<NnbMode::Piece>(sortedKeys, cfg.base, cfg.initScale, boundaryFn,
                                              initTb, res);
  }
  return res;
}

inline MaxValueBoardSummary20 summarizeMaxValueBoardNnb20(const std::vector<BoardKey> &keys,
                                                          const std::vector<double> &values,
                                                          NnbMode mode, double gamma,
                                                          DiscountMode discountMode) noexcept {
  MaxValueBoardSummary20 out{};
  out.theoreticalMax = theoreticalMaxStationaryValue20(gamma, discountMode);
  const size_t vpb = static_cast<size_t>(mode);
  if (keys.empty() || values.size() != keys.size() * vpb) {
    return out;
  }
  size_t bestIdx = 0;
  double bestVal = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < values.size(); ++i) {
    if (std::isfinite(values[i]) && values[i] > bestVal) {
      bestVal = values[i];
      bestIdx = i;
    }
  }
  if (!std::isfinite(bestVal)) {
    return out;
  }
  out.found = true;
  out.maxValue = bestVal;
  out.boardIndex = bestIdx / vpb;
  out.pieceIndex = (mode == NnbMode::Scalar) ? -1 : static_cast<int>(bestIdx % vpb);
  out.dasBucket = 0;
  const BoardKey k = keys[out.boardIndex];
  out.maxHeight = boardKeyMaxHeight(k);
  out.numHoles = boardKeyNumHoles(k);
  out.hasHoles = (out.numHoles > 0);
  const Board20 b = Board20::fromKey(k);
  for (int col = 0; col < BOARD_WIDTH; ++col) {
    out.surface[static_cast<size_t>(col)] = static_cast<int>(b.surface[col]);
  }
  out.exceedsTheoreticalMax =
      std::isfinite(out.theoreticalMax) && (out.maxValue > out.theoreticalMax + 1e-6);
  return out;
}

// Exact Soft-Boundary Monte Carlo verifier matching solve20NnbMPI's Bellman equation, terminal
// quantization, and !fitsKey -> 0.0 gate.
// Note: for NnbMode::Scalar, pieces are drawn i.i.d. from openingPieceProb(rngMode) to match the
// exact scalar Bellman operator; for NnbMode::Piece, pieces follow the Markov transition matrix.
// SoftMcResult20::exitRate is stored in [0, 100] percent (matching solver_20row.hpp).
template <typename BoundaryFn = NoOpNnbBoundaryEval20>
inline SoftMcResult20
evaluateSoftBoundaryMcNnb20(const IndexedNnbTablebase &tb, int numGames, uint64_t seed,
                            int numThreads, const BoundaryFn &boundaryFn = NoOpNnbBoundaryEval20{},
                            int maxStepsPerGame = 25000) {
  SoftMcResult20 stats{};
  if (!tb.isLoaded() || numGames <= 0) {
    return stats;
  }
  const NnbMode mode = tb.mode();
  const RngMode rngMode = tb.rngMode();
  const int gravity = getGravity20(tb.level());
  const StepDiscountTable20 disc = StepDiscountTable20::make(tb.gamma(), tb.discountMode());
  const int threads = std::max(1, std::min(numThreads, numGames));
  const bool scalarIid = (mode == NnbMode::Scalar);

  struct ThreadAcc {
    uint64_t steps = 0;
    uint64_t outTerms = 0;
  };
  std::vector<double> returns(static_cast<size_t>(numGames), 0.0);
  std::vector<ThreadAcc> accs(static_cast<size_t>(threads));
  das::detail::PersistentWorkerPool pool(threads);

  pool.run([&](int tid) {
    const int gBegin = static_cast<int>((static_cast<int64_t>(numGames) * tid) / threads);
    const int gEnd = static_cast<int>((static_cast<int64_t>(numGames) * (tid + 1)) / threads);
    PlacementList pl;
    uint16_t afterRows[BOARD_ROWS];
    uint16_t bestInRows[BOARD_ROWS];
    ThreadAcc local{};

    for (int g = gBegin; g < gEnd; ++g) {
      Rng rng(seed + static_cast<uint64_t>(g) * 1009ULL);
      Board20 board = Board20::empty();
      int curPiece = rng.sampleOpeningPiece(rngMode);
      double totalReturn = 0.0;
      double discPow = 1.0;

      for (int step = 0; step < maxStepsPerGame; ++step) {
        const TuckSetupInfo tucks = computeTuckSetupInfo(board);
        findPlacements10Hz(board, tucks, curPiece, gravity, pl);
        if (pl.count == 0) {
          break;
        }

        double bestInQ = 0.0;
        bool haveBestIn = false;
        uint8_t bestInLc = 0;

        double bestOutQ = 0.0;
        bool haveBestOut = false;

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
          if (cid != INVALID_BOARD_ID) {
            const double q = rew + dFac * tb.continuationById(cid, curPiece);
            if (!haveBestIn || q > bestInQ) {
              haveBestIn = true;
              bestInQ = q;
              bestInLc = lc;
              std::memcpy(bestInRows, afterRows, sizeof(bestInRows));
            }
          } else {
            double qOut = rew;
            if constexpr (BoundaryFn::enabled) {
              double qRaw = rew;
              if (fitsKey) {
                const double cont =
                    (mode == NnbMode::Scalar)
                        ? detail::evalOutContinuationNnb<NnbMode::Scalar>(
                              afterRows, afterKey, curPiece, boundaryFn,
                              static_cast<detail::SoftBoundaryCacheNnb20<NnbMode::Scalar> *>(
                                  nullptr))
                        : detail::evalOutContinuationNnb<NnbMode::Piece>(
                              afterRows, afterKey, curPiece, boundaryFn,
                              static_cast<detail::SoftBoundaryCacheNnb20<NnbMode::Piece> *>(
                                  nullptr));
                qRaw = rew + dFac * cont;
              }
              qOut = unpackTerminalPayoff(packTerminalPayoff(qRaw));
            }
            if (!haveBestOut || qOut > bestOutQ) {
              haveBestOut = true;
              bestOutQ = qOut;
            }
          }
        }

        // Exact solver tie parity: bestOut wins exact ties against bestIn.
        const bool chooseIn = haveBestIn && (!haveBestOut || bestInQ > bestOutQ);
        ++local.steps;
        if (!chooseIn) {
          if (haveBestOut) {
            totalReturn += discPow * bestOutQ;
          }
          ++local.outTerms;
          break;
        }
        totalReturn += discPow * REWARD_NORM_TETRIS[bestInLc];
        discPow *= disc.f[bestInLc];
        board = Board20::fromRows(bestInRows);
        curPiece =
            scalarIid ? rng.sampleOpeningPiece(rngMode) : rng.sampleNextPiece(rngMode, curPiece);
        if (discPow < 1e-12) {
          break;
        }
      }

      returns[static_cast<size_t>(g)] = totalReturn;
    }
    accs[static_cast<size_t>(tid)] = local;
  });

  double sum = 0.0;
  for (double r : returns) {
    sum += r;
  }
  const double dn = static_cast<double>(numGames);
  const double mean = sum / dn;
  double sumSqDiff = 0.0;
  for (double r : returns) {
    const double d = r - mean;
    sumSqDiff += d * d;
  }
  uint64_t totalSteps = 0;
  uint64_t totalOut = 0;
  for (const auto &a : accs) {
    totalSteps += a.steps;
    totalOut += a.outTerms;
  }
  const double var = (numGames > 1) ? (sumSqDiff / (dn - 1.0)) : 0.0;
  stats.numGames = numGames;
  stats.meanReturn = mean;
  stats.stdError = std::sqrt(var / dn);
  stats.meanSteps = static_cast<double>(totalSteps) / dn;
  stats.exitRate = 100.0 * static_cast<double>(totalOut) / dn;

  const double expected = tb.emptyBoardValue();
  if (!std::isfinite(expected) || expected < 0.0) {
    stats.zScore = std::numeric_limits<double>::quiet_NaN();
  } else if (stats.stdError > 1e-12) {
    stats.zScore = std::abs(stats.meanReturn - expected) / stats.stdError;
  } else if (std::abs(stats.meanReturn - expected) > 1e-6) {
    stats.zScore = std::numeric_limits<double>::infinity();
  } else {
    stats.zScore = 0.0;
  }
  return stats;
}

// Projects an SRTBN002 Piece tablebase V(b, prev) onto a compact Scalar SRTBN002 tablebase:
//   V_bar(b) = sum_p openingPieceProb(rngMode, p) * V(b, p)
inline bool projectNnbPieceToScalarFile(const std::string &inPieceTbPath,
                                        const std::string &outScalarTbPath,
                                        std::string *errOut = nullptr) {
  if (das::detail::isSameFilePath(inPieceTbPath, outScalarTbPath)) {
    if (errOut) {
      *errOut = "Output path must not alias input path when projecting scalar tablebase";
    }
    return false;
  }
  MappedNnbTablebase inTb;
  if (!inTb.open(inPieceTbPath, errOut)) {
    return false;
  }
  if (!inTb.isPiece()) {
    if (errOut) {
      *errOut = "Projection input must be a Piece (7-value) SRTBN002 tablebase: " + inPieceTbPath;
    }
    return false;
  }
  inTb.adviseSequential();
  const size_t n = static_cast<size_t>(inTb.size());
  const RngMode mode = inTb.rngMode();
  const int level = inTb.level();
  const double gamma = inTb.gamma();
  const DiscountMode dMode = inTb.discountMode();
  std::array<double, NUM_PIECES> probs{};
  for (int p = 0; p < NUM_PIECES; ++p) {
    probs[static_cast<size_t>(p)] = openingPieceProb(mode, p);
  }
  std::vector<BoardKey> keys(n);
  std::vector<double> vals(n);
  double emptyVal = MISSING_BOARD_VALUE;
  float row[NUM_PIECES];
  for (size_t i = 0; i < n; ++i) {
    const uint64_t idx = static_cast<uint64_t>(i);
    const BoardKey k = inTb.keyAt(idx);
    keys[i] = k;
    inTb.copyPieceValuesAt(idx, row);
    double ev = 0.0;
    for (int p = 0; p < NUM_PIECES; ++p) {
      if (!std::isfinite(row[p]) || row[p] < 0.0f) {
        inTb.adviseDontNeed();
        if (errOut) {
          *errOut = "Invalid piece value encountered while projecting SRTBN002";
        }
        return false;
      }
      ev += probs[static_cast<size_t>(p)] * static_cast<double>(row[p]);
    }
    vals[i] = ev;
    if (k == EMPTY_BOARD_KEY) {
      emptyVal = ev;
    }
  }
  inTb.adviseDontNeed();
  inTb.close();

  // Projected scalar values are not a fixed point of the Scalar Bellman operator; record 0.0
  // rather than copying the source Piece residual.
  const NnbTablebaseHeader outHdr = makeNnbHeader(static_cast<uint64_t>(n), NnbMode::Scalar, mode,
                                                  level, gamma, dMode, emptyVal, 0.0);
  return writeNnbTablebase(outScalarTbPath, outHdr, keys, vals, errOut);
}

// Losslessly converts a legacy SRTBN001 Piece tablebase V_cur(b, c) into an exact SRTBN002 Piece
// tablebase V_prev(b, prev) = sum_c P(c | prev) * V_cur(b, c) in O(1) RAM (~2.9 MB streaming
// chunk buffer) with atomic .tmp + rename output.
inline bool convertNnbVcurV1ToVprevV2File(const std::string &inV1PieceTbPath,
                                          const std::string &outV2PieceTbPath,
                                          std::string *errOut = nullptr) {
  if (das::detail::isSameFilePath(inV1PieceTbPath, outV2PieceTbPath)) {
    if (errOut) {
      *errOut = "Output path must not alias input path when converting SRTBN001 to SRTBN002";
    }
    return false;
  }
  MappedNnbTablebase inTb;
  if (!inTb.openLegacyV1(inV1PieceTbPath, errOut)) {
    return false;
  }
  if (!inTb.isPiece()) {
    if (errOut) {
      *errOut = "Conversion input must be a Piece (7-value) legacy SRTBN001 tablebase: "
                + inV1PieceTbPath;
    }
    return false;
  }

  const uint64_t n = inTb.size();
  const RngMode mode = inTb.rngMode();
  const int level = inTb.level();
  const double gamma = inTb.gamma();
  const DiscountMode dMode = inTb.discountMode();
  const double residual = inTb.header().bellmanResidual;
  const auto transProb = das::detail::buildTransitionProbMatrix(mode);
  std::array<double, NUM_PIECES> openingProb{};
  for (int p = 0; p < NUM_PIECES; ++p) {
    openingProb[static_cast<size_t>(p)] = openingPieceProb(mode, p);
  }

  std::error_code ec;
  const std::filesystem::path targetPath(outV2PieceTbPath);
  if (targetPath.has_parent_path()) {
    std::filesystem::create_directories(targetPath.parent_path(), ec);
    if (ec) {
      if (errOut) {
        *errOut =
            "Failed to create parent directories for " + outV2PieceTbPath + ": " + ec.message();
      }
      return false;
    }
  }

  const unsigned long long pid =
#ifndef _WIN32
      static_cast<unsigned long long>(::getpid());
#else
      0ULL;
#endif
  const std::string tmpPath = outV2PieceTbPath + ".tmp." + std::to_string(pid);
  auto cleanupTmp = [&]() {
    std::error_code rmEc;
    std::filesystem::remove(tmpPath, rmEc);
  };

  // P is row-stochastic, so the L-inf Bellman residual of V_prev = P * V_cur is bounded above by
  // the source V_cur residual. emptyBoardValue is patched after streaming all records.
  NnbTablebaseHeader outHdr =
      makeNnbHeader(n, NnbMode::Piece, mode, level, gamma, dMode, MISSING_BOARD_VALUE, residual);

  {
    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    if (!out) {
      if (errOut) {
        *errOut = "Failed to open temporary SRTBN002 output: " + tmpPath;
      }
      return false;
    }
    out.write(reinterpret_cast<const char *>(&outHdr), sizeof(outHdr));
    if (!out.good()) {
      out.close();
      cleanupTmp();
      if (errOut) {
        *errOut = "Failed writing SRTBN002 header: " + tmpPath;
      }
      return false;
    }

    inTb.adviseSequential();
    constexpr uint64_t CHUNK = 65536ULL;
    std::vector<PackedNnbPieceRecord> buf;
    buf.reserve(static_cast<size_t>(std::min(n, CHUNK)));
    BoardKey prevKey{};
    bool havePrev = false;
    double emptyVal = MISSING_BOARD_VALUE;
    float curRow[NUM_PIECES];
    float prevRow[NUM_PIECES];

    for (uint64_t base = 0; base < n; base += CHUNK) {
      const uint64_t cnt = std::min(CHUNK, n - base);
      buf.clear();
      for (uint64_t j = 0; j < cnt; ++j) {
        const uint64_t idx = base + j;
        const BoardKey k = inTb.keyAt(idx);
        if (!isValidBoardKey(k) || (havePrev && k <= prevKey)) {
          inTb.adviseDontNeed();
          out.close();
          cleanupTmp();
          if (errOut) {
            *errOut = "Invalid or unsorted BoardKey encountered while converting SRTBN001 to "
                      "SRTBN002";
          }
          return false;
        }
        prevKey = k;
        havePrev = true;
        inTb.copyPieceValuesAt(idx, curRow);
        for (int c = 0; c < NUM_PIECES; ++c) {
          if (!std::isfinite(curRow[c]) || curRow[c] < 0.0f) {
            inTb.adviseDontNeed();
            out.close();
            cleanupTmp();
            if (errOut) {
              *errOut = "Invalid piece value encountered while converting SRTBN001 to SRTBN002";
            }
            return false;
          }
        }
        double evEmpty = 0.0;
        for (int p = 0; p < NUM_PIECES; ++p) {
          const auto &probs = transProb[static_cast<size_t>(p)];
          double vp = 0.0;
          for (int c = 0; c < NUM_PIECES; ++c) {
            vp += probs[static_cast<size_t>(c)] * static_cast<double>(curRow[c]);
          }
          const float vf = static_cast<float>(vp);
          if (!std::isfinite(vf) || vf < 0.0f) {
            inTb.adviseDontNeed();
            out.close();
            cleanupTmp();
            if (errOut) {
              *errOut = "Converted V_prev value overflowed float32 while converting SRTBN001";
            }
            return false;
          }
          prevRow[p] = vf;
          if (k == EMPTY_BOARD_KEY) {
            evEmpty += openingProb[static_cast<size_t>(p)] * vp;
          }
        }
        if (k == EMPTY_BOARD_KEY) {
          emptyVal = evEmpty;
        }
        buf.push_back(PackedNnbPieceRecord::make(k, prevRow));
      }
      out.write(reinterpret_cast<const char *>(buf.data()),
                static_cast<std::streamsize>(buf.size() * sizeof(PackedNnbPieceRecord)));
      if (!out.good()) {
        inTb.adviseDontNeed();
        out.close();
        cleanupTmp();
        if (errOut) {
          *errOut = "Failed writing SRTBN002 piece payload: " + tmpPath;
        }
        return false;
      }
    }
    inTb.adviseDontNeed();
    inTb.close();

    outHdr.emptyBoardValue = emptyVal;
    out.seekp(0, std::ios::beg);
    out.write(reinterpret_cast<const char *>(&outHdr), sizeof(outHdr));
    out.flush();
    if (!out.good()) {
      out.close();
      cleanupTmp();
      if (errOut) {
        *errOut = "Failed patching SRTBN002 header: " + tmpPath;
      }
      return false;
    }
  }

  std::filesystem::rename(tmpPath, outV2PieceTbPath, ec);
  if (ec) {
    cleanupTmp();
    if (errOut) {
      *errOut =
          "Failed renaming temporary SRTBN002 file to " + outV2PieceTbPath + ": " + ec.message();
    }
    return false;
  }
  return true;
}

} // namespace das::nnb

#endif // DAS_TABLEBASE_NNB_SOLVER_20ROW_HPP
