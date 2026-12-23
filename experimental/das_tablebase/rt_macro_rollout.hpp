#ifndef DAS_TABLEBASE_RT_MACRO_ROLLOUT_HPP
#define DAS_TABLEBASE_RT_MACRO_ROLLOUT_HPP

// NN-guided SRMAC003 discovery & legal 18-frame Reaction-Time executable rollout engine
// (SRMRO003). Separated from rt_macro_graph.hpp so Closed-MDP solvers remain strictly NN-free.

#include "rt_macro_graph.hpp"
#include "rt_nn_boundary_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace das::rt_macro {

// Shared regime-isolation validator for guideNn across all CLI modes (shootout, discover,
// rollout, verify). Enforces tablebase_hard_rules.md same-level & 10Hz K=2 NB stationary parity.
inline bool validateRtGuideNn(const TinyDasNet &guideNn, int level, int K, RngMode rngMode,
                              std::string *errOut) noexcept {
  if (guideNn.params.empty()
      || !guideNn.isLoaded()
      || guideNn.playMode != PlayMode::NextBox
      || guideNn.isFiniteHorizon()
      || guideNn.inputSpeed != InputSpeed::Hz10
      || guideNn.rngMode != rngMode
      || !nnLevelMatches(guideNn, level)
      || !nnSupportsDasBuckets(guideNn, K)) {
    if (errOut != nullptr) {
      *errOut = "guideNn is unloaded or incompatible with (10Hz NB stationary, level, K, rngMode)";
    }
    return false;
  }
  return true;
}

// Per-thread direct-mapped cache for 14-output (7 x K=2) RT guide NNUE evaluations with a lazily
// allocated RawBoard25 companion table for >= 10-hole (!fitsKey) boards. Never clamps !fitsKey to
// 0.0 (preserves exact move selection through temporary overhangs).
class RtMacroNnCache {
public:
  static constexpr size_t NUM_SLOTS = 65536;
  static constexpr size_t MASK = NUM_SLOTS - 1;
  static constexpr size_t RAW_SLOTS = 16384;
  static constexpr size_t RAW_MASK = RAW_SLOTS - 1;

  struct Entry {
    BoardKey key = EMPTY_KEY;
    float vals[RT_MACRO_VPB] = {};
  };

  struct RawEntry {
    RawBoard25 board{};
    uint8_t occupied = 0U;
    float vals[RT_MACRO_VPB] = {};
  };

  RtMacroNnCache() : slots_(NUM_SLOTS) {}

  void clear() noexcept {
    for (auto &e : slots_) {
      e.key = EMPTY_KEY;
    }
    for (auto &re : rawSlots_) {
      re.occupied = 0U;
    }
  }

  // Returns pointer to 14 cached spawn-gated floats (valid until the next call on this cache).
  const float *evalSpawnGatedPtr(const TinyDasNet &nn, const uint16_t rows[BOARD_ROWS], bool fits,
                                 BoardKey key, int K) {
    assert(K == 2);
    if (fits) {
      Entry &e = slots_[static_cast<size_t>(hashBoardKeySlot(key)) & MASK];
      if (e.key != key) {
        computeSpawnGated(nn, rows, K, e.vals);
        e.key = key;
      }
      return e.vals;
    }
    if (rawSlots_.empty()) {
      rawSlots_.resize(RAW_SLOTS);
    }
    const RawBoard25 rb = encodeRawBoard25(rows);
    RawEntry &e = rawSlots_[static_cast<size_t>(hashRawBoard25(rb)) & RAW_MASK];
    if (e.occupied == 0U || !(e.board == rb)) {
      computeSpawnGated(nn, rows, K, e.vals);
      e.board = rb;
      e.occupied = 1U;
    }
    return e.vals;
  }

private:
  static void computeSpawnGated(const TinyDasNet &nn, const uint16_t rows[BOARD_ROWS], int K,
                                float outVals[RT_MACRO_VPB]) noexcept {
    float tmp[MAX_RT_VALUES_PER_BOARD];
    evalNnRtRow(nn, rows, K, tmp);
    const bool topClear = ((rows[0] | rows[1] | rows[2]) & FULL_ROW_MASK) == 0U;
    const Board20 bAfter = topClear ? Board20::empty() : Board20::fromRows(rows);
    for (int n = 0; n < NUM_PIECES; ++n) {
      const bool canSpawn = topClear || !collides20(bAfter, n, SPAWN_COL, PIECES_20[n].initialY, 0);
      for (int kb = 0; kb < K; ++kb) {
        const int o = rtValueIndex(n, kb, K);
        const float v = tmp[o];
        outVals[o] = (canSpawn && std::isfinite(v) && v > 0.0f) ? v : 0.0f;
      }
    }
  }

  std::vector<Entry> slots_;
  std::vector<RawEntry> rawSlots_;
};

// Lightweight per-thread direct-mapped cache for 14-bit ply-2 OUT->TB2 grounding masks during
// discovery (~1.5 MB BoardKey primary + lazy ~256 KB RawBoard25 companion).
class Ply2MaskCache {
public:
  static constexpr size_t NUM_SLOTS = 65536;
  static constexpr size_t MASK = NUM_SLOTS - 1;
  static constexpr size_t RAW_SLOTS = 8192;
  static constexpr size_t RAW_MASK = RAW_SLOTS - 1;

  struct Entry {
    BoardKey key = EMPTY_KEY;
    uint16_t mask = 0U;
    uint8_t occupied = 0U;
  };
  struct RawEntry {
    RawBoard25 board{};
    uint16_t mask = 0U;
    uint8_t occupied = 0U;
  };

  Ply2MaskCache() : slots_(NUM_SLOTS) {}

  bool lookup(bool fits, BoardKey key, const RawBoard25 &rb, uint16_t &outMask) const noexcept {
    if (fits) {
      const Entry &e = slots_[static_cast<size_t>(hashBoardKeySlot(key)) & MASK];
      if (e.occupied != 0U && e.key == key) {
        outMask = e.mask;
        return true;
      }
      return false;
    }
    if (rawSlots_.empty()) {
      return false;
    }
    const RawEntry &e = rawSlots_[static_cast<size_t>(hashRawBoard25(rb)) & RAW_MASK];
    if (e.occupied != 0U && e.board == rb) {
      outMask = e.mask;
      return true;
    }
    return false;
  }

  void store(bool fits, BoardKey key, const RawBoard25 &rb, uint16_t mask) {
    if (fits) {
      Entry &e = slots_[static_cast<size_t>(hashBoardKeySlot(key)) & MASK];
      e.key = key;
      e.mask = mask;
      e.occupied = 1U;
      return;
    }
    if (rawSlots_.empty()) {
      rawSlots_.resize(RAW_SLOTS);
    }
    RawEntry &e = rawSlots_[static_cast<size_t>(hashRawBoard25(rb)) & RAW_MASK];
    e.board = rb;
    e.mask = mask;
    e.occupied = 1U;
  }

private:
  std::vector<Entry> slots_;
  std::vector<RawEntry> rawSlots_;
};

// Per-thread reusable workspace for legal 18f RT rollout execution.
struct RtRolloutScratch {
  RtDecisionWorkspace ws;
  DasRtMoveTables::SpawnMoveBatchScratch spawnScratch;
  DasMoveList pl2Batch[MAX_RT_VALUES_PER_BOARD];
  uint16_t cellRows[RtDecisionWorkspace::MAX_CELLS][BOARD_ROWS];
  uint8_t cellLc[RtDecisionWorkspace::MAX_CELLS];
  uint8_t cellFits[RtDecisionWorkspace::MAX_CELLS];
  BoardKey cellKeys[RtDecisionWorkspace::MAX_CELLS];
  DasMoveList ply2Moves;
  uint16_t rows2[BOARD_ROWS];
  int16_t ply2SlotOf[rt_detail::LockMoveTable::TOTAL];
  uint16_t ply2Touched[DAS_MAX_LOCK_MOVES];
  RtMacroNnCache nnCache;

  RtRolloutScratch() {
    std::fill(std::begin(ply2SlotOf), std::end(ply2SlotOf), static_cast<int16_t>(-1));
  }
};

struct RtStepDecision {
  bool any = false;
  bool isEarly = false;
  int actionIdx = -1;
  int cellForNext[NUM_PIECES] = {};
  int bucketForNext[NUM_PIECES] = {};
};

// Runs legal 18f RT pre-reaction action selection at (board, curP, dasBucket) using pure guideNn
// (never clamping !fitsKey to 0.0). Populates sc.cellRows/cellLc/cellFits/cellKeys for all unique
// cells and returns the optimal pre-reaction phantom/early decision across all 7 nextP.
inline RtStepDecision selectRtPreReactionAction(const Board20 &board, int curP, int dasBucket,
                                                int K, const DasRtMoveTables &tables,
                                                const TinyDasNet &guideNn,
                                                const detail::TransitionProbMatrix &transProb,
                                                const StepDiscountTable20 &disc,
                                                RtRolloutScratch &sc) {
  RtStepDecision out{};
  const int repDas = dasBucketRepresentativeCharge(dasBucket, K);
  sc.ws.search(tables, board, curP, &repDas, 1);
  const int nCells = sc.ws.numCells();
  if (nCells == 0) {
    return out;
  }

  const int vpb = NUM_PIECES * K;
  for (int i = 0; i < nCells; ++i) {
    const uint8_t lc = sc.ws.computeAfterRows(board, curP, i, sc.cellRows[i]);
    sc.cellLc[i] = lc;
    const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                    static_cast<int>(sc.ws.cell(i).y)))
                             : 0;
    sc.cellFits[i] = encodeBoardKey(sc.cellRows[i], sc.cellKeys[i], sr) ? 1U : 0U;
    const float *nnVals = sc.nnCache.evalSpawnGatedPtr(guideNn, sc.cellRows[i],
                                                       sc.cellFits[i] != 0U, sc.cellKeys[i], K);
    const double rew = REWARD_NORM_TETRIS[lc];
    const double dFac = disc.f[lc];
    double *qc = sc.ws.q(i);
    for (int o = 0; o < vpb; ++o) {
      qc[o] = rew + dFac * static_cast<double>(nnVals[o]);
    }
  }

  const RtDecisionWorkspace::Choice ch =
      sc.ws.chooseAction(0, K, transProb[static_cast<size_t>(curP)]);
  if (!ch.any) {
    return out;
  }
  out.any = true;
  out.isEarly = ch.isEarly;
  out.actionIdx = ch.index;
  for (int n = 0; n < NUM_PIECES; ++n) {
    out.cellForNext[n] = ch.cellForNext[n];
    out.bucketForNext[n] = ch.bucketForNext[n];
  }
  return out;
}

// Helper: scores all spawn-reachable ply-2 placements of piece `nextP` on board `b1` across
// buckets in `bucketMask` (bit 0 = kb 0, bit 1 = kb 1), deduplicating shared (rot, x, y) cells
// between kb=0 and kb=1 so NNUE forward passes are never repeated.
inline void evalPly2SpawnBestForCell(const Board20 &b1, int nextP, uint8_t bucketMask, int K,
                                     const DasMoveList *pl2PerBucket, const TinyDasNet &guideNn,
                                     const detail::TransitionProbMatrix &transProb,
                                     const StepDiscountTable20 &disc, RtRolloutScratch &sc,
                                     double bestOut[MAX_DAS_BUCKETS]) {
  const auto &probs2 = transProb[static_cast<size_t>(nextP)];
  double cachedQ[DAS_MAX_LOCK_MOVES][MAX_DAS_BUCKETS];
  int numCached = 0;
  int numTouched = 0;

  for (int kb = 0; kb < K; ++kb) {
    bestOut[kb] = 0.0;
    if (((bucketMask >> kb) & 1U) == 0U) {
      continue;
    }
    const DasMoveList &mList = pl2PerBucket[kb];
    if (mList.count == 0) {
      continue;
    }
    double best2 = -1e30;
    for (int j = 0; j < mList.count; ++j) {
      const DasLockMove &m2 = mList.data[j];
      const int k2 = dasChargeToBucket(m2.dasChargeAfter, K);
      const int cIdx = rt_detail::LockMoveTable::cellIndex(m2.rot, m2.x, m2.y);
      int16_t slot = (cIdx >= 0) ? sc.ply2SlotOf[cIdx] : -1;
      double q2 = 0.0;
      if (slot >= 0) {
        q2 = cachedQ[slot][k2];
      } else {
        const uint8_t lc2 = applyPlacement20(b1, nextP, m2.rot, m2.x, m2.y, sc.rows2);
        const int sr2 =
            (lc2 == 0)
                ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow), static_cast<int>(m2.y)))
                : 0;
        BoardKey key2{};
        const bool fits2 = encodeBoardKey(sc.rows2, key2, sr2);
        const float *nnVals2 = sc.nnCache.evalSpawnGatedPtr(guideNn, sc.rows2, fits2, key2, K);
        const double rew2 = REWARD_NORM_TETRIS[lc2];
        const double dFac2 = disc.f[lc2];
        double qArr[MAX_DAS_BUCKETS];
        for (int kb2 = 0; kb2 < K; ++kb2) {
          double ev2 = 0.0;
          for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
            ev2 += probs2[static_cast<size_t>(n2)]
                   * static_cast<double>(nnVals2[rtValueIndex(n2, kb2, K)]);
          }
          qArr[kb2] = rew2 + dFac2 * ev2;
        }
        q2 = qArr[k2];
        if (cIdx >= 0 && numCached < DAS_MAX_LOCK_MOVES) {
          slot = static_cast<int16_t>(numCached++);
          sc.ply2SlotOf[cIdx] = slot;
          sc.ply2Touched[numTouched++] = static_cast<uint16_t>(cIdx);
          for (int kb2 = 0; kb2 < K; ++kb2) {
            cachedQ[slot][kb2] = qArr[kb2];
          }
        }
      }
      if (q2 > best2) {
        best2 = q2;
      }
    }
    bestOut[kb] = best2;
  }

  for (int t = 0; t < numTouched; ++t) {
    sc.ply2SlotOf[sc.ply2Touched[t]] = -1;
  }
}

// Post-reveal 2-ply adjustment inside Edges(phi*) for a revealed nextP: evaluates every distinct
// (cell, kb) reachable from the committed phantom phi* using 1-ply spawn lookahead for nextP,
// deduplicating shared cells across kb=0 and kb=1. Strictly legal 18f RT.
inline void refinePostRevealEdgeAdj2Ply(const RtStepDecision &dec, int nextP, int K,
                                        const DasRtMoveTables &tables, const TinyDasNet &guideNn,
                                        const detail::TransitionProbMatrix &transProb,
                                        const StepDiscountTable20 &disc, RtRolloutScratch &sc,
                                        int &outCell, int &outBucket) {
  outCell = dec.cellForNext[nextP];
  outBucket = dec.bucketForNext[nextP];
  if (dec.isEarly) {
    return;
  }
  const DasRtSearchResult &r = sc.ws.result(0);
  const int lo = r.adjMoveOffset[dec.actionIdx];
  const int hi = r.adjMoveOffset[dec.actionIdx + 1];
  if (hi - lo <= 1) {
    return;
  }

  // Group edges of phi* by unique cellIdx -> 2-bit bucketMask.
  int uniqCells[DAS_MAX_LOCK_MOVES];
  uint8_t cellBktMask[DAS_MAX_LOCK_MOVES];
  int uniqCellCount = 0;
  int totalPairs = 0;
  for (int e = lo; e < hi; ++e) {
    const int cl = sc.ws.localCellOf(0, r.adjEdges[e].cellIdx);
    const int kb = dasChargeToBucket(r.adjEdges[e].dasAfter, K);
    const uint8_t bit = static_cast<uint8_t>(1U << kb);
    int found = -1;
    for (int u = 0; u < uniqCellCount; ++u) {
      if (uniqCells[u] == cl) {
        found = u;
        break;
      }
    }
    if (found >= 0) {
      if ((cellBktMask[found] & bit) == 0U) {
        cellBktMask[found] |= bit;
        ++totalPairs;
      }
    } else if (uniqCellCount < DAS_MAX_LOCK_MOVES) {
      uniqCells[uniqCellCount] = cl;
      cellBktMask[uniqCellCount] = bit;
      ++uniqCellCount;
      ++totalPairs;
    }
  }
  if (totalPairs <= 1) {
    return;
  }

  double bestQ = -1e30;
  int bestCl = outCell;
  int bestKb = outBucket;
  DasMoveList pl2ForK[MAX_DAS_BUCKETS];
  double bestChild2[MAX_DAS_BUCKETS];

  for (int u = 0; u < uniqCellCount; ++u) {
    const int cl = uniqCells[u];
    const uint8_t bMask = cellBktMask[u];
    const uint8_t lc1 = sc.cellLc[cl];
    const double rew1 = REWARD_NORM_TETRIS[lc1];
    const double dFac1 = disc.f[lc1];
    const Board20 b1 = Board20::fromRows(sc.cellRows[cl]);

    for (int kb = 0; kb < K; ++kb) {
      pl2ForK[kb].count = 0;
      if (((bMask >> kb) & 1U) == 0U) {
        continue;
      }
      const DasStartState sp2 = DasStartState::spawn(nextP, dasBucketRepresentativeCharge(kb, K));
      if (!collides20(b1, nextP, sp2.x, sp2.y, sp2.rot)) {
        tables.searchMoves(b1, nextP, sp2, pl2ForK[kb]);
      }
    }
    evalPly2SpawnBestForCell(b1, nextP, bMask, K, pl2ForK, guideNn, transProb, disc, sc,
                             bestChild2);
    for (int kb = 0; kb < K; ++kb) {
      if (((bMask >> kb) & 1U) == 0U) {
        continue;
      }
      const double totQ = rew1 + dFac1 * bestChild2[kb];
      if (totQ > bestQ || (totQ == bestQ && kb > bestKb)) {
        bestQ = totQ;
        bestCl = cl;
        bestKb = kb;
      }
    }
  }
  outCell = bestCl;
  outBucket = bestKb;
}

// Batched post-reveal 2-ply refinement for ALL 7 n2 branches simultaneously on step 0 of
// runRtMacroNodeStratified7: extracts unique phi* cells once and runs
// searchSpawnMovesAllPiecesMultiDas once per unique cell instead of 7x independent searches.
inline void refinePostRevealEdgeAdj2PlyAll7(
    const RtStepDecision &dec, int K, const DasRtMoveTables &tables, const TinyDasNet &guideNn,
    const detail::TransitionProbMatrix &transProb, const StepDiscountTable20 &disc,
    RtRolloutScratch &sc, int outCellByN2[NUM_PIECES], int outBucketByN2[NUM_PIECES]) {
  for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
    outCellByN2[n2] = dec.cellForNext[n2];
    outBucketByN2[n2] = dec.bucketForNext[n2];
  }
  if (dec.isEarly) {
    return;
  }
  const DasRtSearchResult &r = sc.ws.result(0);
  const int lo = r.adjMoveOffset[dec.actionIdx];
  const int hi = r.adjMoveOffset[dec.actionIdx + 1];
  if (hi - lo <= 1) {
    return;
  }

  int uniqCells[DAS_MAX_LOCK_MOVES];
  uint8_t cellBktMask[DAS_MAX_LOCK_MOVES];
  int uniqCellCount = 0;
  int totalPairs = 0;
  for (int e = lo; e < hi; ++e) {
    const int cl = sc.ws.localCellOf(0, r.adjEdges[e].cellIdx);
    const int kb = dasChargeToBucket(r.adjEdges[e].dasAfter, K);
    const uint8_t bit = static_cast<uint8_t>(1U << kb);
    int found = -1;
    for (int u = 0; u < uniqCellCount; ++u) {
      if (uniqCells[u] == cl) {
        found = u;
        break;
      }
    }
    if (found >= 0) {
      if ((cellBktMask[found] & bit) == 0U) {
        cellBktMask[found] |= bit;
        ++totalPairs;
      }
    } else if (uniqCellCount < DAS_MAX_LOCK_MOVES) {
      uniqCells[uniqCellCount] = cl;
      cellBktMask[uniqCellCount] = bit;
      ++uniqCellCount;
      ++totalPairs;
    }
  }
  if (totalPairs <= 1) {
    return;
  }

  int reps[MAX_DAS_BUCKETS];
  for (int kb = 0; kb < K; ++kb) {
    reps[kb] = dasBucketRepresentativeCharge(kb, K);
  }
  double bestQByN2[NUM_PIECES];
  for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
    bestQByN2[n2] = -1e30;
  }
  double bestChild2[MAX_DAS_BUCKETS];

  for (int u = 0; u < uniqCellCount; ++u) {
    const int cl = uniqCells[u];
    const uint8_t bMask = cellBktMask[u];
    const uint8_t lc1 = sc.cellLc[cl];
    const double rew1 = REWARD_NORM_TETRIS[lc1];
    const double dFac1 = disc.f[lc1];
    const Board20 b1 = Board20::fromRows(sc.cellRows[cl]);

    tables.searchSpawnMovesAllPiecesMultiDas(b1, reps, K, sc.pl2Batch, sc.spawnScratch);
    for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
      evalPly2SpawnBestForCell(b1, n2, bMask, K, &sc.pl2Batch[n2 * K], guideNn, transProb, disc, sc,
                               bestChild2);
      for (int kb = 0; kb < K; ++kb) {
        if (((bMask >> kb) & 1U) == 0U) {
          continue;
        }
        const double totQ = rew1 + dFac1 * bestChild2[kb];
        if (totQ > bestQByN2[n2] || (totQ == bestQByN2[n2] && kb > outBucketByN2[n2])) {
          bestQByN2[n2] = totQ;
          outCellByN2[n2] = cl;
          outBucketByN2[n2] = kb;
        }
      }
    }
  }
}

struct RtRolloutOutcome {
  RtMacroEndpoint12 endpoint{};
  bool reentered = false;
  bool died = false;
  bool timedOut = false;
};

// Executes one legal 18f RT rollout from startStep..hMax-1. Used identically by stratified
// SRMRO003 generation, shootout, and live verification.
inline RtRolloutOutcome continueRtMacroRolloutFromStep(
    const uint16_t startRows[BOARD_ROWS], int startCurP, int startNextP, int startBucket,
    double initDiscReward, double initCumDisc, uint32_t initRawRew60, uint32_t initLines,
    int startStep, int hMax, int K, const FlatBoardIndex &coreIndex, const DasRtMoveTables &tables,
    const TinyDasNet &guideNn, RngMode rngMode, const detail::TransitionProbMatrix &transProb,
    const StepDiscountTable20 &disc, RtWalkerMode walkerMode, Rng &rng, RtRolloutScratch &sc) {
  assert(hMax >= 1 && hMax <= macro::MACRO_MAX_HMAX);
  RtRolloutOutcome out{};
  out.endpoint.reentryBoardId = macro::MACRO_DEAD_ID;

  uint16_t curRows[BOARD_ROWS];
  std::memcpy(curRows, startRows, sizeof(curRows));
  int curP = startCurP;
  int nextP = startNextP;
  int curBucket = startBucket;

  double discReward = initDiscReward;
  double cumDisc = initCumDisc;
  uint32_t rawRew60 = initRawRew60;
  uint32_t totalLines = initLines;

  for (int step = startStep; step < hMax; ++step) {
    const Board20 b = Board20::fromRows(curRows);
    const RtStepDecision dec =
        selectRtPreReactionAction(b, curP, curBucket, K, tables, guideNn, transProb, disc, sc);
    if (!dec.any) {
      out.died = true;
      out.endpoint.reentryBoardId = macro::MACRO_DEAD_ID;
      out.endpoint.statDiscReward = static_cast<float>(discReward);
      out.endpoint.rawNormReward60Packed = RtMacroEndpoint12::packRewardBucket(rawRew60, 0);
      out.endpoint.metaPacked = RtMacroEndpoint12::packMeta(
          0, static_cast<uint8_t>(std::min<uint32_t>(totalLines, macro::MACRO_MAX_PACKED_LINES)),
          static_cast<uint8_t>(std::min<int>(step, macro::MACRO_MAX_PACKED_PIECES)));
      return out;
    }

    int chosenCell = dec.cellForNext[nextP];
    int chosenKb = dec.bucketForNext[nextP];
    if (walkerMode == RtWalkerMode::Ply2PostAdj) {
      refinePostRevealEdgeAdj2Ply(dec, nextP, K, tables, guideNn, transProb, disc, sc, chosenCell,
                                  chosenKb);
    }

    const uint8_t lc = sc.cellLc[chosenCell];
    discReward += cumDisc * REWARD_NORM_TETRIS[lc];
    rawRew60 += macro::REWARD_NORM_TETRIS_60[lc];
    cumDisc *= disc.f[lc];
    totalLines += lc;

    const uint32_t cid = sc.cellFits[chosenCell] ? coreIndex.findFiltered(sc.cellKeys[chosenCell])
                                                 : INVALID_BOARD_ID;
    if (cid != INVALID_BOARD_ID) {
      out.reentered = true;
      out.endpoint.reentryBoardId = cid;
      out.endpoint.statDiscReward = static_cast<float>(discReward);
      out.endpoint.rawNormReward60Packed = RtMacroEndpoint12::packRewardBucket(rawRew60, chosenKb);
      out.endpoint.metaPacked = RtMacroEndpoint12::packMeta(
          nextP,
          static_cast<uint8_t>(std::min<uint32_t>(totalLines, macro::MACRO_MAX_PACKED_LINES)),
          static_cast<uint8_t>(std::min<int>(step + 1, macro::MACRO_MAX_PACKED_PIECES)));
      return out;
    }

    std::memcpy(curRows, sc.cellRows[chosenCell], sizeof(curRows));
    curP = nextP;
    curBucket = chosenKb;
    nextP = rng.sampleNextPiece(rngMode, curP);
  }

  out.timedOut = true;
  out.endpoint.reentryBoardId = macro::MACRO_DEAD_ID;
  out.endpoint.statDiscReward = static_cast<float>(discReward);
  out.endpoint.rawNormReward60Packed = RtMacroEndpoint12::packRewardBucket(rawRew60, 0);
  out.endpoint.metaPacked = RtMacroEndpoint12::packMeta(
      0, static_cast<uint8_t>(std::min<uint32_t>(totalLines, macro::MACRO_MAX_PACKED_LINES)),
      static_cast<uint8_t>(std::min<int>(hMax, macro::MACRO_MAX_PACKED_PIECES)));
  return out;
}

// Runs all 7 stratified n2 branches from RtMacroNode (b1, curPiece, dasBucket), sharing step 0's
// pre-reaction RT search, guideNn evaluation, and (for Ply2PostAdj) batched ply-2 search.
inline void runRtMacroNodeStratified7(const RtMacroNode &node, uint64_t nodeBaseSeed, int hMax,
                                      int K, const FlatBoardIndex &coreIndex,
                                      const DasRtMoveTables &tables, const TinyDasNet &guideNn,
                                      RngMode rngMode,
                                      const detail::TransitionProbMatrix &transProb,
                                      const StepDiscountTable20 &disc, RtWalkerMode walkerMode,
                                      RtRolloutScratch &sc, RtRolloutOutcome outByN2[NUM_PIECES]) {
  uint16_t rootRows[BOARD_ROWS];
  decodeRawBoard25(node.board, rootRows);
  const Board20 rootB = Board20::fromRows(rootRows);
  const int curP = static_cast<int>(node.curPiece);
  const int curBucket = static_cast<int>(node.dasBucket);

  const RtStepDecision dec0 =
      selectRtPreReactionAction(rootB, curP, curBucket, K, tables, guideNn, transProb, disc, sc);
  if (!dec0.any) {
    for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
      RtRolloutOutcome o{};
      o.died = true;
      o.endpoint.reentryBoardId = macro::MACRO_DEAD_ID;
      o.endpoint.statDiscReward = 0.0f;
      o.endpoint.rawNormReward60Packed = RtMacroEndpoint12::packRewardBucket(0U, 0);
      o.endpoint.metaPacked = RtMacroEndpoint12::packMeta(0, 0, 0);
      outByN2[n2] = o;
    }
    return;
  }

  int chosenCellByN2[NUM_PIECES];
  int chosenKbByN2[NUM_PIECES];
  if (walkerMode == RtWalkerMode::Ply2PostAdj) {
    refinePostRevealEdgeAdj2PlyAll7(dec0, K, tables, guideNn, transProb, disc, sc, chosenCellByN2,
                                    chosenKbByN2);
  } else {
    for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
      chosenCellByN2[n2] = dec0.cellForNext[n2];
      chosenKbByN2[n2] = dec0.bucketForNext[n2];
    }
  }

  // Snapshot step-0 choice for each n2 before continuing (continuation overwrites sc.cellRows).
  uint16_t step1Rows[NUM_PIECES][BOARD_ROWS];
  uint8_t step1Lc[NUM_PIECES];
  uint8_t step1Kb[NUM_PIECES];
  uint32_t step1Cid[NUM_PIECES];
  for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
    const int cl = chosenCellByN2[n2];
    const int kb = chosenKbByN2[n2];
    std::memcpy(step1Rows[n2], sc.cellRows[cl], sizeof(step1Rows[n2]));
    step1Lc[n2] = sc.cellLc[cl];
    step1Kb[n2] = static_cast<uint8_t>(kb);
    step1Cid[n2] = sc.cellFits[cl] ? coreIndex.findFiltered(sc.cellKeys[cl]) : INVALID_BOARD_ID;
  }

  for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
    const uint8_t lc = step1Lc[n2];
    const double rew0 = REWARD_NORM_TETRIS[lc];
    const uint32_t raw0 = macro::REWARD_NORM_TETRIS_60[lc];
    const double cumD0 = disc.f[lc];
    const int kb0 = static_cast<int>(step1Kb[n2]);

    if (step1Cid[n2] != INVALID_BOARD_ID) {
      RtRolloutOutcome o{};
      o.reentered = true;
      outByN2[n2] = o;
      outByN2[n2].endpoint.reentryBoardId = step1Cid[n2];
      outByN2[n2].endpoint.statDiscReward = static_cast<float>(rew0);
      outByN2[n2].endpoint.rawNormReward60Packed = RtMacroEndpoint12::packRewardBucket(raw0, kb0);
      outByN2[n2].endpoint.metaPacked = RtMacroEndpoint12::packMeta(n2, lc, 1U);
      continue;
    }

    if (hMax <= 1) {
      RtRolloutOutcome o{};
      o.timedOut = true;
      o.endpoint.reentryBoardId = macro::MACRO_DEAD_ID;
      o.endpoint.statDiscReward = static_cast<float>(rew0);
      o.endpoint.rawNormReward60Packed = RtMacroEndpoint12::packRewardBucket(raw0, 0);
      o.endpoint.metaPacked = RtMacroEndpoint12::packMeta(0, lc, 1U);
      outByN2[n2] = o;
      continue;
    }

    Rng rng(
        detail::splitmix64Mix(nodeBaseSeed ^ (static_cast<uint64_t>(n2) * 0x9E3779B97F4A7C15ULL)));
    const int n3 = rng.sampleNextPiece(rngMode, n2);
    outByN2[n2] =
        continueRtMacroRolloutFromStep(step1Rows[n2], n2, n3, kb0, rew0, cumD0, raw0, lc,
                                       /*startStep=*/1, hMax, K, coreIndex, tables, guideNn,
                                       rngMode, transProb, disc, walkerMode, rng, sc);
  }
}

// ============================================================================
// SRMAC003 Discovery (1T == MT Bit-Exact, Dual Opt 1 + Opt 2, Lazy TB2 Cache)
// ============================================================================

// Compact 6-byte action header paired with a flat slot buffer (eliminates 7x inline slot padding).
struct DiscoveredRtRawActionHdr {
  uint8_t cd;
  uint8_t flags;
  uint8_t slotCount;
  uint8_t reserved;
  uint16_t actionIdx;
};
static_assert(sizeof(DiscoveredRtRawActionHdr) == 6, "DiscoveredRtRawActionHdr must be 6 bytes");

struct DiscoveredRtRawSlot {
  RtMacroNode node;
  uint8_t nextP;
  uint8_t lc1;
  uint8_t kb1;
};

struct RtDiscoverScratch {
  RtDecisionWorkspace ws;
  DasRtMoveTables::SpawnMoveBatchScratch spawnScratch;
  DasMoveList pl2[MAX_RT_VALUES_PER_BOARD];
  uint16_t cellRows[RtDecisionWorkspace::MAX_CELLS][BOARD_ROWS];
  uint8_t cellLc[RtDecisionWorkspace::MAX_CELLS];
  uint8_t cellFits[RtDecisionWorkspace::MAX_CELLS];
  BoardKey cellKey[RtDecisionWorkspace::MAX_CELLS];
  uint32_t cellCid[RtDecisionWorkspace::MAX_CELLS];
  uint16_t cellGroundedMask[RtDecisionWorkspace::MAX_CELLS];
  uint8_t cellTb2Done[RtDecisionWorkspace::MAX_CELLS];
  uint16_t rows2[BOARD_ROWS];
  uint8_t ply2CellRes[rt_detail::LockMoveTable::TOTAL]; // 0 = unknown, 1 = miss, 2 = hit
  uint16_t ply2Touched[DAS_MAX_LOCK_MOVES];
  RtMacroNnCache nnCache;
  Ply2MaskCache tb2MaskCache;

  RtDiscoverScratch() { std::memset(ply2CellRes, 0, sizeof(ply2CellRes)); }
};

// Computes 14-bit ply-2 OUT->TB2 grounding mask for an out-of-core board `afterRows` using
// BoardSurfHoles20 + SurfHoles Bloom + (rot, x, y) deduplication across kb=0/1 (handles !fitsKey).
inline uint16_t computePly2CoreGroundedMask(const uint16_t afterRows[BOARD_ROWS], bool fits,
                                            BoardKey key, int K, const DasRtMoveTables &tables,
                                            const FlatBoardIndex &coreIndex,
                                            RtDiscoverScratch &sc) {
  RawBoard25 rawAfter{};
  if (!fits) {
    rawAfter = encodeRawBoard25(afterRows);
  }
  uint16_t cached = 0U;
  if (sc.tb2MaskCache.lookup(fits, key, rawAfter, cached)) {
    return cached;
  }

  const Board20 bAfter = Board20::fromRows(afterRows);
  detail::BoardSurfHoles20 surfAfter{};
  surfAfter.initFromBoard(bAfter);
  int reps[MAX_DAS_BUCKETS];
  for (int kb = 0; kb < K; ++kb) {
    reps[kb] = dasBucketRepresentativeCharge(kb, K);
  }
  tables.searchSpawnMovesAllPiecesMultiDas(bAfter, reps, K, sc.pl2, sc.spawnScratch);

  uint16_t mask = 0U;
  for (int n = 0; n < NUM_PIECES; ++n) {
    int numTouched = 0;
    for (int kb = K - 1; kb >= 0; --kb) {
      const DasMoveList &pl2 = sc.pl2[rtValueIndex(n, kb, K)];
      bool hit = false;
      for (int j = 0; j < pl2.count; ++j) {
        const DasLockMove &p = pl2.data[j];
        const int cIdx = rt_detail::LockMoveTable::cellIndex(p.rot, p.x, p.y);
        if (cIdx >= 0) {
          const uint8_t prev = sc.ply2CellRes[cIdx];
          if (prev != 0U) {
            if (prev == 2U) {
              hit = true;
              break;
            }
            continue;
          }
        }
        bool cellHit = false;
        uint64_t sh54 = 0;
        const detail::SurfHolesLc0Status shSt =
            detail::computeSurfHolesLc0(bAfter, surfAfter, n, p.rot, p.x, p.y, sh54);
        if (shSt != detail::SurfHolesLc0Status::OverflowHoles
            && (shSt != detail::SurfHolesLc0Status::FastLc0
                || coreIndex.mayContainSurfHolesHash(FlatBoardIndex::hashSurfHoles54(sh54)))) {
          const uint8_t lc2 = applyPlacement20(bAfter, n, p.rot, p.x, p.y, sc.rows2);
          const int sr2 = (lc2 == 0) ? std::max(0, std::min(static_cast<int>(bAfter.topNonEmptyRow),
                                                            static_cast<int>(p.y)))
                                     : 0;
          BoardKey k2{};
          if (encodeBoardKey(sc.rows2, k2, sr2)) {
            const uint32_t cid2 = (shSt == detail::SurfHolesLc0Status::FastLc0)
                                      ? coreIndex.find(k2)
                                      : coreIndex.findFiltered(k2);
            cellHit = (cid2 != INVALID_BOARD_ID);
          }
        }
        if (cIdx >= 0 && numTouched < DAS_MAX_LOCK_MOVES) {
          sc.ply2CellRes[cIdx] = cellHit ? 2U : 1U;
          sc.ply2Touched[numTouched++] = static_cast<uint16_t>(cIdx);
        }
        if (cellHit) {
          hit = true;
          break;
        }
      }
      if (hit) {
        mask |= static_cast<uint16_t>(1U << static_cast<unsigned>(rtValueIndex(n, kb, K)));
      }
    }
    for (int t = 0; t < numTouched; ++t) {
      sc.ply2CellRes[sc.ply2Touched[t]] = 0U;
    }
  }

  sc.tb2MaskCache.store(fits, key, rawAfter, mask);
  return mask;
}

// Discovers all Opt 1 allOut and (optionally) Opt 2 guide-preferred double-miss macro actions for
// one core board across all (curP, d) in [0..7*K-1]. Uses lazy per-cell TB2 grounding masks.
inline void discoverBoardRtMacroActions(BoardKey boardKey, int K, const FlatBoardIndex &coreIndex,
                                        const DasRtMoveTables &tables, const TinyDasNet &guideNn,
                                        const detail::TransitionProbMatrix &transProb,
                                        const StepDiscountTable20 &disc, bool includeOpt2,
                                        double opt2MinGain, RtDiscoverScratch &sc,
                                        std::vector<DiscoveredRtRawActionHdr> &outActHdrs,
                                        std::vector<DiscoveredRtRawSlot> &outSlots) {
  const Board20 board = Board20::fromKey(boardKey);
  int reps[MAX_DAS_BUCKETS];
  for (int d = 0; d < K; ++d) {
    reps[d] = dasBucketRepresentativeCharge(d, K);
  }
  const int vpb = NUM_PIECES * K;
  const uint16_t allBits = static_cast<uint16_t>((1U << vpb) - 1U);

  for (int c = 0; c < NUM_PIECES; ++c) {
    sc.ws.search(tables, board, c, reps, K);
    const int nCells = sc.ws.numCells();
    if (nCells == 0) {
      continue;
    }

    bool anyPly1InCore = false;
    bool allPly1InCore = true;
    for (int i = 0; i < nCells; ++i) {
      const uint8_t lc = sc.ws.computeAfterRows(board, c, i, sc.cellRows[i]);
      sc.cellLc[i] = lc;
      const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                      static_cast<int>(sc.ws.cell(i).y)))
                               : 0;
      sc.cellFits[i] = encodeBoardKey(sc.cellRows[i], sc.cellKey[i], sr) ? 1U : 0U;
      sc.cellCid[i] = sc.cellFits[i] ? coreIndex.findFiltered(sc.cellKey[i]) : INVALID_BOARD_ID;
      if (sc.cellCid[i] != INVALID_BOARD_ID) {
        sc.cellGroundedMask[i] = allBits;
        sc.cellTb2Done[i] = 1U;
        anyPly1InCore = true;
      } else {
        sc.cellGroundedMask[i] = 0U;
        sc.cellTb2Done[i] = 0U;
        allPly1InCore = false;
      }
    }
    if (allPly1InCore) {
      continue; // 100% of reachable placements already land in Core on ply-1!
    }

    auto getCellGroundedMask = [&](int cl) -> uint16_t {
      if (sc.cellTb2Done[cl] == 0U) {
        sc.cellGroundedMask[cl] = computePly2CoreGroundedMask(
            sc.cellRows[cl], sc.cellFits[cl] != 0U, sc.cellKey[cl], K, tables, coreIndex, sc);
        sc.cellTb2Done[cl] = 1U;
      }
      return sc.cellGroundedMask[cl];
    };

    bool bucketAllOut[MAX_DAS_BUCKETS] = {};
    bool anyBucketNeedsWork = false;
    for (int d = 0; d < K; ++d) {
      const DasRtSearchResult &r = sc.ws.result(d);
      if (r.numEarlyMoves == 0 && r.numAdjStates == 0) {
        continue;
      }
      bool hasFullGrounded = false;
      if (anyPly1InCore) {
        for (int i = 0; i < r.numEarlyMoves && !hasFullGrounded; ++i) {
          const int cl = sc.ws.localCellOf(d, r.earlyMoves[i].cellIdx);
          if (sc.cellCid[cl] != INVALID_BOARD_ID) {
            hasFullGrounded = true;
          }
        }
        for (int p = 0; p < r.numAdjStates && !hasFullGrounded; ++p) {
          const int lo = r.adjMoveOffset[p];
          const int hi = r.adjMoveOffset[p + 1];
          for (int e = lo; e < hi; ++e) {
            const int cl = sc.ws.localCellOf(d, r.adjEdges[e].cellIdx);
            if (sc.cellCid[cl] != INVALID_BOARD_ID) {
              hasFullGrounded = true;
              break;
            }
          }
        }
      }
      if (!hasFullGrounded) {
        // Lazy short-circuit check across earlyMoves then adjStates.
        for (int i = 0; i < r.numEarlyMoves && !hasFullGrounded; ++i) {
          const int cl = sc.ws.localCellOf(d, r.earlyMoves[i].cellIdx);
          const int kb = dasChargeToBucket(r.earlyMoves[i].dasAfter, K);
          const uint16_t gm = getCellGroundedMask(cl);
          bool all7 = true;
          for (int n = 0; n < NUM_PIECES; ++n) {
            if (((gm >> static_cast<unsigned>(rtValueIndex(n, kb, K))) & 1U) == 0U) {
              all7 = false;
              break;
            }
          }
          if (all7) {
            hasFullGrounded = true;
          }
        }
        for (int p = 0; p < r.numAdjStates && !hasFullGrounded; ++p) {
          const int lo = r.adjMoveOffset[p];
          const int hi = r.adjMoveOffset[p + 1];
          uint8_t nMask = 0U;
          for (int e = lo; e < hi; ++e) {
            const int cl = sc.ws.localCellOf(d, r.adjEdges[e].cellIdx);
            const int kb = dasChargeToBucket(r.adjEdges[e].dasAfter, K);
            const uint16_t gm = getCellGroundedMask(cl);
            for (int n = 0; n < NUM_PIECES; ++n) {
              if (((gm >> static_cast<unsigned>(rtValueIndex(n, kb, K))) & 1U) != 0U) {
                nMask |= static_cast<uint8_t>(1U << n);
              }
            }
            if (nMask == 0x7FU) {
              hasFullGrounded = true;
              break;
            }
          }
        }
      }
      bucketAllOut[d] = !hasFullGrounded;
      if (bucketAllOut[d] || includeOpt2) {
        anyBucketNeedsWork = true;
      }
    }

    if (!anyBucketNeedsWork) {
      continue;
    }

    for (int i = 0; i < nCells; ++i) {
      const float *nnVals = sc.nnCache.evalSpawnGatedPtr(guideNn, sc.cellRows[i],
                                                         sc.cellFits[i] != 0U, sc.cellKey[i], K);
      const double rew = REWARD_NORM_TETRIS[sc.cellLc[i]];
      const double dFac = disc.f[sc.cellLc[i]];
      double *qc = sc.ws.q(i);
      for (int o = 0; o < vpb; ++o) {
        qc[o] = rew + dFac * static_cast<double>(nnVals[o]);
      }
    }

    const auto &probs = transProb[static_cast<size_t>(c)];
    for (int d = 0; d < K; ++d) {
      const bool isAllOut = bucketAllOut[d];
      if (!isAllOut && !includeOpt2) {
        continue;
      }
      const RtDecisionWorkspace::Choice ch = sc.ws.chooseAction(d, K, probs);
      if (!ch.any) {
        continue;
      }

      // Inspect ONLY the <= 7 cells chosen by `ch` first (huge savings when rescued by ply-2 TB2!).
      DiscoveredRtRawSlot candSlots[NUM_PIECES];
      uint8_t slotCount = 0U;
      for (int n = 0; n < NUM_PIECES; ++n) {
        const int cl = ch.cellForNext[n];
        if (sc.cellCid[cl] != INVALID_BOARD_ID) {
          continue;
        }
        const int kb = ch.bucketForNext[n];
        const int o = rtValueIndex(n, kb, K);
        if (((getCellGroundedMask(cl) >> static_cast<unsigned>(o)) & 1U) != 0U) {
          continue;
        }
        DiscoveredRtRawSlot &sl = candSlots[slotCount++];
        sl.node.board = encodeRawBoard25(sc.cellRows[cl]);
        sl.node.curPiece = static_cast<uint8_t>(n);
        sl.node.dasBucket = static_cast<uint8_t>(kb);
        sl.node.reserved = 0U;
        sl.nextP = static_cast<uint8_t>(n);
        sl.lc1 = sc.cellLc[cl];
        sl.kb1 = static_cast<uint8_t>(kb);
      }
      if (slotCount == 0U) {
        continue; // Guide's best action is already 100% grounded via ply-1 + ply-2 OUT->TB2!
      }

      if (!isAllOut) {
        // Only now evaluate grounded-only actions for Opt-2 opt2MinGain comparison.
        const DasRtSearchResult &r = sc.ws.result(d);
        double bestGroundedV = -1e30;
        for (int i = 0; i < r.numEarlyMoves; ++i) {
          const int cl = sc.ws.localCellOf(d, r.earlyMoves[i].cellIdx);
          const int kb = dasChargeToBucket(r.earlyMoves[i].dasAfter, K);
          const uint16_t gm = getCellGroundedMask(cl);
          const double *qc = sc.ws.q(cl);
          const double rewOnly = REWARD_NORM_TETRIS[sc.cellLc[cl]];
          double v = 0.0;
          for (int n = 0; n < NUM_PIECES; ++n) {
            const int o = rtValueIndex(n, kb, K);
            const double qn = (((gm >> static_cast<unsigned>(o)) & 1U) != 0U) ? qc[o] : rewOnly;
            v += probs[static_cast<size_t>(n)] * qn;
          }
          if (v > bestGroundedV) {
            bestGroundedV = v;
          }
        }
        for (int p = 0; p < r.numAdjStates; ++p) {
          const int lo = r.adjMoveOffset[p];
          const int hi = r.adjMoveOffset[p + 1];
          if (lo >= hi) {
            continue;
          }
          double bestPerN[NUM_PIECES];
          for (int e = lo; e < hi; ++e) {
            const int cl = sc.ws.localCellOf(d, r.adjEdges[e].cellIdx);
            const int kb = dasChargeToBucket(r.adjEdges[e].dasAfter, K);
            const uint16_t gm = getCellGroundedMask(cl);
            const double *qc = sc.ws.q(cl);
            const double rewOnly = REWARD_NORM_TETRIS[sc.cellLc[cl]];
            for (int n = 0; n < NUM_PIECES; ++n) {
              const int o = rtValueIndex(n, kb, K);
              const double qn = (((gm >> static_cast<unsigned>(o)) & 1U) != 0U) ? qc[o] : rewOnly;
              if (e == lo || qn > bestPerN[n]) {
                bestPerN[n] = qn;
              }
            }
          }
          double v = 0.0;
          for (int n = 0; n < NUM_PIECES; ++n) {
            v += probs[static_cast<size_t>(n)] * bestPerN[n];
          }
          if (v > bestGroundedV) {
            bestGroundedV = v;
          }
        }
        if (ch.value <= bestGroundedV + opt2MinGain) {
          continue;
        }
      }

      DiscoveredRtRawActionHdr hdr{};
      hdr.cd = static_cast<uint8_t>(rtValueIndex(c, d, K));
      hdr.flags = static_cast<uint8_t>((isAllOut ? RT_MACRO_ACTION_ALLOUT : 0U)
                                       | (ch.isEarly ? RT_MACRO_ACTION_EARLY : 0U));
      hdr.slotCount = slotCount;
      hdr.reserved = 0U;
      hdr.actionIdx = static_cast<uint16_t>(ch.index);
      outActHdrs.push_back(hdr);
      for (uint8_t si = 0; si < slotCount; ++si) {
        outSlots.push_back(candSlots[si]);
      }
    }
  }
}

// Builds a deterministic SRMAC003 RtMacroGraph over sortedCoreKeys (1T == MT bit-identical).
// When `boardStride > 1` (e.g., 100 for a 1% Rule 5 timing slice), tags the header with
// RT_MACRO_GRAPH_FLAG_STRIDED_PROBE so solvers reject partial probe graphs.
inline bool discoverRtMacroGraph(const std::vector<BoardKey> &sortedCoreKeys,
                                 const TinyDasNet &guideNn, uint64_t guideNnHash64, int level,
                                 int K, const MoveSearchConfig &moveCfg, RngMode rngMode,
                                 double gamma, DiscountMode discountMode, bool includeOpt2,
                                 double opt2MinGain, int numThreads, bool verbose,
                                 const std::atomic<bool> *stopRequested, bool &outStopped,
                                 RtMacroGraph &outGraph, std::string *errOut,
                                 uint64_t boardStride = 1ULL) {
  outStopped = false;
  outGraph = RtMacroGraph{};
  if (level != 18 && level != 19 && level != 29) {
    if (errOut) {
      *errOut = "Unsupported level in discoverRtMacroGraph";
    }
    return false;
  }
  if (K != 2) {
    if (errOut) {
      *errOut = "SRMAC003 currently requires K=2 DAS buckets";
    }
    return false;
  }
  if (!moveCfg.isValid() || moveCfg.gravity != getGravity20(level)) {
    if (errOut) {
      *errOut = "Invalid MoveSearchConfig or gravity mismatch in discoverRtMacroGraph";
    }
    return false;
  }
  if (!std::isfinite(gamma) || gamma <= 0.0 || gamma > 1.0) {
    if (errOut) {
      *errOut = "Invalid gamma in discoverRtMacroGraph";
    }
    return false;
  }
  if (!std::isfinite(opt2MinGain) || opt2MinGain < 0.0) {
    if (errOut) {
      *errOut = "Invalid opt2MinGain in discoverRtMacroGraph";
    }
    return false;
  }
  if (boardStride == 0ULL) {
    if (errOut) {
      *errOut = "boardStride must be >= 1";
    }
    return false;
  }
  if (!validateRtGuideNn(guideNn, level, K, rngMode, errOut)) {
    return false;
  }
  if (!detail::validateSortedKeys(sortedCoreKeys, errOut)) {
    return false;
  }
  const size_t numCore = sortedCoreKeys.size();
  if (numCore >= static_cast<size_t>(INVALID_BOARD_ID)) {
    if (errOut) {
      *errOut = "Core board count exceeds 32-bit index limit";
    }
    return false;
  }

  FlatBoardIndex coreIndex;
  if (!coreIndex.build(sortedCoreKeys, errOut, /*buildBloom=*/true)) {
    return false;
  }

  const DasRtMoveTables tables(moveCfg);
  const auto transProb = detail::buildTransitionProbMatrix(rngMode);
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);
  const int threads = std::max(1, numThreads);
  detail::PersistentWorkerPool pool(threads);

  const size_t scanCount =
      (numCore == 0) ? 0U
                     : (1U
                        + (numCore - 1U)
                              / static_cast<size_t>(
                                  std::min<uint64_t>(boardStride, static_cast<uint64_t>(numCore))));

  constexpr size_t CHUNK_ITEMS = 512;
  const size_t numChunks = (scanCount + CHUNK_ITEMS - 1) / CHUNK_ITEMS;
  std::vector<std::vector<DiscoveredRtRawActionHdr>> chunkActHdrs(numChunks);
  std::vector<std::vector<DiscoveredRtRawSlot>> chunkSlots(numChunks);
  std::vector<std::vector<uint8_t>> chunkActionCounts(numChunks);

  std::atomic<size_t> nextChunk{0};
  std::atomic<size_t> itemsDone{0};
  std::atomic<int> nextPct{10};
  std::atomic<bool> stopped{false};
  const auto t0 = std::chrono::steady_clock::now();

  pool.run([&](int /*tid*/) {
    auto sc = std::make_unique<RtDiscoverScratch>();
    std::vector<DiscoveredRtRawActionHdr> localHdrs;
    std::vector<DiscoveredRtRawSlot> localSlots;
    localHdrs.reserve(16);
    localSlots.reserve(64);
    while (true) {
      if (stopRequested != nullptr && stopRequested->load(std::memory_order_relaxed)) {
        stopped.store(true, std::memory_order_relaxed);
        break;
      }
      const size_t cIdx = nextChunk.fetch_add(1, std::memory_order_relaxed);
      if (cIdx >= numChunks) {
        break;
      }
      const size_t i0 = cIdx * CHUNK_ITEMS;
      const size_t i1 = std::min(scanCount, i0 + CHUNK_ITEMS);
      auto &ch = chunkActHdrs[cIdx];
      auto &cs = chunkSlots[cIdx];
      auto &cc = chunkActionCounts[cIdx];
      cc.resize(i1 - i0);
      ch.reserve((i1 - i0) * (includeOpt2 ? 3U : 1U));
      cs.reserve((i1 - i0) * (includeOpt2 ? 6U : 2U));

      for (size_t idx = i0; idx < i1; ++idx) {
        const size_t b = idx * static_cast<size_t>(boardStride);
        localHdrs.clear();
        localSlots.clear();
        discoverBoardRtMacroActions(sortedCoreKeys[b], K, coreIndex, tables, guideNn, transProb,
                                    disc, includeOpt2, opt2MinGain, *sc, localHdrs, localSlots);
        cc[idx - i0] = static_cast<uint8_t>(localHdrs.size());
        ch.insert(ch.end(), localHdrs.begin(), localHdrs.end());
        cs.insert(cs.end(), localSlots.begin(), localSlots.end());
      }
      ch.shrink_to_fit();
      cs.shrink_to_fit();

      if (verbose && scanCount > 0) {
        const size_t done = itemsDone.fetch_add(i1 - i0, std::memory_order_relaxed) + (i1 - i0);
        const int pct = static_cast<int>((done * 100ULL) / scanCount);
        int expPct = nextPct.load(std::memory_order_relaxed);
        while (pct < 100 && expPct <= pct) {
          const int nextTarget = std::min(100, ((pct / 10) + 1) * 10);
          if (nextPct.compare_exchange_weak(expPct, nextTarget, std::memory_order_relaxed)) {
            const double sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double frac = static_cast<double>(done) / static_cast<double>(scanCount);
            const double etaMin = (frac > 1e-6) ? ((sec * (1.0 - frac) / frac) / 60.0) : 0.0;
            printf("  [rt-discover] %zu/%zu (%d%%) -- %.1fs elapsed, ETA %.1fm\n", done, scanCount,
                   pct, sec, etaMin);
            fflush(stdout);
            break;
          }
        }
      }
    }
  });

  coreIndex.clear();

  if (stopped.load(std::memory_order_relaxed)) {
    outStopped = true;
    return true;
  }

  uint64_t totalActions = 0;
  uint64_t totalSlots = 0;
  for (size_t c = 0; c < numChunks; ++c) {
    totalActions += static_cast<uint64_t>(chunkActHdrs[c].size());
    totalSlots += static_cast<uint64_t>(chunkSlots[c].size());
  }
  if (totalActions >= static_cast<uint64_t>(INVALID_BOARD_ID)
      || totalSlots >= static_cast<uint64_t>(INVALID_BOARD_ID)) {
    if (errOut) {
      *errOut = "Total discovered RT macro actions or slots exceeds 32-bit CSR limit";
    }
    return false;
  }

  // Partition RtMacroNodes uniformly across 256 hash buckets for balanced parallel dedup.
  std::array<std::vector<RtMacroNode>, 256> nodeBuckets;
  for (size_t c = 0; c < numChunks; ++c) {
    for (const auto &sl : chunkSlots[c]) {
      nodeBuckets[static_cast<size_t>(hashRtMacroNode(sl.node)) & 255U].push_back(sl.node);
    }
  }
  std::atomic<size_t> nextBucket{0};
  pool.run([&](int /*tid*/) {
    while (true) {
      const size_t bi = nextBucket.fetch_add(1, std::memory_order_relaxed);
      if (bi >= 256U) {
        break;
      }
      auto &vb = nodeBuckets[bi];
      if (vb.size() > 1U) {
        std::sort(vb.begin(), vb.end());
        vb.erase(std::unique(vb.begin(), vb.end()), vb.end());
      }
      vb.shrink_to_fit();
    }
  });

  size_t totalUniqueNodes = 0;
  for (size_t bi = 0; bi < 256U; ++bi) {
    totalUniqueNodes += nodeBuckets[bi].size();
  }
  if (totalUniqueNodes >= static_cast<size_t>(INVALID_BOARD_ID)) {
    if (errOut) {
      *errOut = "Unique RT macro node count exceeds 32-bit limit";
    }
    return false;
  }
  std::vector<RtMacroNode> macroNodes;
  macroNodes.reserve(totalUniqueNodes);
  for (size_t bi = 0; bi < 256U; ++bi) {
    macroNodes.insert(macroNodes.end(), nodeBuckets[bi].begin(), nodeBuckets[bi].end());
    std::vector<RtMacroNode>().swap(nodeBuckets[bi]);
  }
  // Establish deterministic strictly-ascending RtMacroNode::operator< order across all unique nodes
  // using zero-extra-RAM parallel slice sort + bottom-up inplace_merge.
  if (macroNodes.size() > 1U) {
    const size_t numSlices = std::min<size_t>(static_cast<size_t>(threads), macroNodes.size());
    std::vector<size_t> sliceBounds(numSlices + 1, 0U);
    for (size_t s = 0; s <= numSlices; ++s) {
      sliceBounds[s] = (macroNodes.size() * s) / numSlices;
    }
    pool.run([&](int tid) {
      if (static_cast<size_t>(tid) < numSlices) {
        std::sort(macroNodes.begin() + static_cast<std::ptrdiff_t>(sliceBounds[tid]),
                  macroNodes.begin() + static_cast<std::ptrdiff_t>(sliceBounds[tid + 1]));
      }
    });
    for (size_t width = 1; width < numSlices; width <<= 1) {
      for (size_t s = 0; s + width < numSlices; s += width * 2U) {
        const size_t lo = sliceBounds[s];
        const size_t mid = sliceBounds[s + width];
        const size_t hi = sliceBounds[std::min(s + width * 2U, numSlices)];
        std::inplace_merge(macroNodes.begin() + static_cast<std::ptrdiff_t>(lo),
                           macroNodes.begin() + static_cast<std::ptrdiff_t>(mid),
                           macroNodes.begin() + static_cast<std::ptrdiff_t>(hi));
      }
    }
  }

  size_t hashCap = 1024;
  while (hashCap < macroNodes.size() * 2U) {
    hashCap <<= 1;
  }
  const size_t hashMask = hashCap - 1;
  std::vector<uint32_t> nodeHashTable(hashCap, INVALID_BOARD_ID);
  for (uint32_t mid = 0; mid < static_cast<uint32_t>(macroNodes.size()); ++mid) {
    size_t slot = static_cast<size_t>(hashRtMacroNode(macroNodes[mid])) & hashMask;
    while (nodeHashTable[slot] != INVALID_BOARD_ID) {
      slot = (slot + 1) & hashMask;
    }
    nodeHashTable[slot] = mid;
  }

  std::vector<uint32_t> chunkActOff(numChunks + 1, 0U);
  std::vector<uint32_t> chunkSlotOff(numChunks + 1, 0U);
  for (size_t c = 0; c < numChunks; ++c) {
    chunkActOff[c + 1] = chunkActOff[c] + static_cast<uint32_t>(chunkActHdrs[c].size());
    chunkSlotOff[c + 1] = chunkSlotOff[c] + static_cast<uint32_t>(chunkSlots[c].size());
  }

  outGraph.rowPtr.assign(numCore + 1, 0U);
  for (size_t c = 0; c < numChunks; ++c) {
    const size_t i0 = c * CHUNK_ITEMS;
    const auto &cc = chunkActionCounts[c];
    for (size_t j = 0; j < cc.size(); ++j) {
      const size_t b = (i0 + j) * static_cast<size_t>(boardStride);
      outGraph.rowPtr[b + 1] = static_cast<uint32_t>(cc[j]);
    }
  }
  for (size_t b = 0; b < numCore; ++b) {
    outGraph.rowPtr[b + 1] += outGraph.rowPtr[b];
  }
  assert(outGraph.rowPtr[numCore] == static_cast<uint32_t>(totalActions));

  outGraph.actions.resize(static_cast<size_t>(totalActions));
  outGraph.slots.resize(static_cast<size_t>(totalSlots));

  std::atomic<size_t> nextRemap{0};
  std::atomic<uint64_t> allOutAtomic{0};
  pool.run([&](int /*tid*/) {
    uint64_t localAllOut = 0;
    while (true) {
      const size_t c = nextRemap.fetch_add(1, std::memory_order_relaxed);
      if (c >= numChunks) {
        break;
      }
      const auto &ch = chunkActHdrs[c];
      const auto &cs = chunkSlots[c];
      uint32_t actCursor = chunkActOff[c];
      uint32_t slotCursor = chunkSlotOff[c];
      size_t localSlotIdx = 0;
      for (const auto &raw : ch) {
        outGraph.actions[actCursor] =
            RtMacroAction{slotCursor, raw.cd, raw.slotCount, raw.flags, 0U, raw.actionIdx, 0U};
        if ((raw.flags & RT_MACRO_ACTION_ALLOUT) != 0U) {
          ++localAllOut;
        }
        for (uint8_t s = 0; s < raw.slotCount; ++s) {
          const DiscoveredRtRawSlot &rs = cs[localSlotIdx++];
          size_t hSlot = static_cast<size_t>(hashRtMacroNode(rs.node)) & hashMask;
          uint32_t mid = INVALID_BOARD_ID;
          while (true) {
            const uint32_t cand = nodeHashTable[hSlot];
            assert(cand != INVALID_BOARD_ID);
            if (macroNodes[cand] == rs.node) {
              mid = cand;
              break;
            }
            hSlot = (hSlot + 1) & hashMask;
          }
          outGraph.slots[slotCursor++] = RtMacroSlot{mid, rs.nextP, rs.lc1, rs.kb1, 0U};
        }
        ++actCursor;
      }
      std::vector<DiscoveredRtRawActionHdr>().swap(chunkActHdrs[c]);
      std::vector<DiscoveredRtRawSlot>().swap(chunkSlots[c]);
      std::vector<uint8_t>().swap(chunkActionCounts[c]);
    }
    allOutAtomic.fetch_add(localAllOut, std::memory_order_relaxed);
  });

  std::vector<uint32_t>().swap(nodeHashTable);
  outGraph.macroNodes = std::move(macroNodes);
  outGraph.populateNodeCurPiece();

  RtMacroGraphHeader &hdr = outGraph.header;
  std::memcpy(hdr.magic, RT_MACRO_GRAPH_MAGIC, sizeof(RT_MACRO_GRAPH_MAGIC));
  hdr.level = static_cast<uint32_t>(level);
  hdr.numDasBuckets = static_cast<uint32_t>(K);
  hdr.rngMode = static_cast<uint32_t>(rngMode);
  hdr.discountMode = static_cast<uint32_t>(discountMode);
  fillRtMoveHeaderFields(hdr, moveCfg);
  hdr.flags = (includeOpt2 ? RT_MACRO_GRAPH_FLAG_DUAL_OPT2 : 0U)
              | ((boardStride > 1ULL) ? RT_MACRO_GRAPH_FLAG_STRIDED_PROBE : 0U);
  hdr.gamma = gamma;
  hdr.numCoreBoards = static_cast<uint64_t>(numCore);
  hdr.numActions = totalActions;
  hdr.numAllOutActions = allOutAtomic.load(std::memory_order_relaxed);
  hdr.numSlots = totalSlots;
  hdr.numMacroNodes = static_cast<uint64_t>(outGraph.macroNodes.size());
  hdr.coreStateHash64 = macro::computeCoreKeysHash64(sortedCoreKeys);
  hdr.guideNnHash64 = guideNnHash64;
  hdr.graphHash64 = computeRtMacroGraphHash64(hdr, outGraph.rowPtr, outGraph.actions,
                                              outGraph.slots, outGraph.macroNodes);
  return true;
}

} // namespace das::rt_macro

#endif // DAS_TABLEBASE_RT_MACRO_ROLLOUT_HPP
