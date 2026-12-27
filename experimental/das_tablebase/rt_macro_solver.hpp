#ifndef DAS_TABLEBASE_RT_MACRO_SOLVER_HPP
#define DAS_TABLEBASE_RT_MACRO_SOLVER_HPP

// Stationary 2-Bucket 18-Frame Reaction-Time Policy-Closed MDP Solver (SRTBV004) over a shared
// SRFHGR01 (--out-tb2=1, zero boundary NN) transition graph, SRMAC003 macro-graph, and 1..32
// additive SRMRO003 stratified rollout layers.
//
// Zero neural network value reads inside the Bellman equation:
//   - Pure core ply-1 + ply-2 OUT->TB2 edges are decoded from SRFHGR01 into cell-level qBuf/wBuf.
//   - Optional canonical SRMAC003 RtMacroAction is evaluated strictly at the action level (never
//     mutating shared cell-level qBuf), respecting --macro-allout-only (Opt 1 vs. Opt 2) and
//     --macro-margin.
//   - Inner MPI policy-evaluation sweeps refresh vMacroEp over active macro IDs and evaluate all
//     three transition types (Ply-1 core, Ply-2 OUT->TB2, MacroSlot) with zero move generation.
//   - Supports Split-Sample Double-Q fixed-policy evaluation on independent evalLayers (m = 0.0)
//     and built-in Graph-Exact Stationary RT Monte Carlo verification (exact for all m >= 0.0).

#include "rt_macro_graph.hpp"
#include "solver_fh_20row.hpp"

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
#include <vector>

namespace das::rt_macro {

// Packed 32-bit stationary Closed-MDP policy word (K = 2, N < 2^22 = 4,194,304 boards):
//   bits 30..31 = tag:
//     0 = Ply1/Out: bits 0..23 cid1 (0x00FFFFFF = OUT_ZERO), bit 24 kb1, bits 26..28 lc1
//     1 = Ply2Tb2:  bits 0..21 cid2, bit 22 k2, bits 23..25 lc1, bits 26..28 lc2
//     2 = MacroSlot: bits 0..29 slotIdx into RtMacroGraph::slots[]
inline constexpr uint32_t RT_POL_TAG_SHIFT = 30U;
inline constexpr uint32_t RT_POL_TAG_PLY1 = 0U;
inline constexpr uint32_t RT_POL_TAG_TB2 = 1U;
inline constexpr uint32_t RT_POL_TAG_MACRO = 2U;

inline constexpr uint32_t RT_POL_PLY1_CID_MASK = 0x00FFFFFFU;
inline constexpr uint32_t RT_POL_PLY1_OUT_CID = 0x00FFFFFFU;
inline constexpr uint32_t RT_POL_PLY1_KB_SHIFT = 24U;
inline constexpr uint32_t RT_POL_PLY1_LC_SHIFT = 26U;

inline constexpr uint32_t RT_POL_TB2_MAX_BOARDS = 1U << 22; // 4,194,304
inline constexpr uint32_t RT_POL_TB2_CID_MASK = RT_POL_TB2_MAX_BOARDS - 1U;
inline constexpr uint32_t RT_POL_TB2_K2_SHIFT = 22U;
inline constexpr uint32_t RT_POL_TB2_LC1_SHIFT = 23U;
inline constexpr uint32_t RT_POL_TB2_LC2_SHIFT = 26U;

inline constexpr uint32_t RT_POL_MACRO_SLOT_MASK = 0x3FFFFFFFU;

constexpr uint32_t packRtPolPly1(uint32_t cid1, uint8_t lc1, int kb1) noexcept {
  const uint32_t c = (cid1 == INVALID_BOARD_ID) ? RT_POL_PLY1_OUT_CID : cid1;
  return (RT_POL_TAG_PLY1 << RT_POL_TAG_SHIFT)
         | ((static_cast<uint32_t>(lc1) & 0x7U) << RT_POL_PLY1_LC_SHIFT)
         | ((static_cast<uint32_t>(kb1) & 0x1U) << RT_POL_PLY1_KB_SHIFT)
         | (c & RT_POL_PLY1_CID_MASK);
}

constexpr uint32_t packRtPolTb2(uint32_t cid2, uint8_t lc1, uint8_t lc2, int k2) noexcept {
  return (RT_POL_TAG_TB2 << RT_POL_TAG_SHIFT)
         | ((static_cast<uint32_t>(lc2) & 0x7U) << RT_POL_TB2_LC2_SHIFT)
         | ((static_cast<uint32_t>(lc1) & 0x7U) << RT_POL_TB2_LC1_SHIFT)
         | ((static_cast<uint32_t>(k2) & 0x1U) << RT_POL_TB2_K2_SHIFT)
         | (cid2 & RT_POL_TB2_CID_MASK);
}

constexpr uint32_t packRtPolMacro(uint32_t slotIdx) noexcept {
  return (RT_POL_TAG_MACRO << RT_POL_TAG_SHIFT) | (slotIdx & RT_POL_MACRO_SLOT_MASK);
}

constexpr uint32_t rtPolTag(uint32_t w) noexcept { return w >> RT_POL_TAG_SHIFT; }

struct SolveRtMacroConfig {
  int level = 19;
  int numDasBuckets = 2;
  RngMode rngMode = RngMode::Nes;
  DiscountMode discountMode = DiscountMode::PerLine;
  double gamma = 0.975;
  MoveSearchConfig move{};
  bool allOutOnly = false;
  double macroMargin = 0.0;
  double tolerance = 1e-5;
  int maxOuterIterations = 40;
  int innerEvalSweeps = 200;
  double innerStopRatio = 5e-4;
  double maxValueDivergenceGuard = 1e6;
  int numThreads = 0;
  std::string graphCachePath;
  bool forceDiskGraph = false;
  bool exactResidual = true;
  bool verbose = true;
  const std::atomic<bool> *stopRequested = nullptr;
};

struct SolveRtMacroResult {
  bool ok = false;
  bool converged = false;
  bool interrupted = false;
  std::string error;
  std::vector<double> values; // numBoards * 7 * K
  int outerIterations = 0;
  int totalInnerSweeps = 0;
  double finalOuterDiff = 0.0;
  double bellmanResidual = 0.0;
  double emptyBoardValue = MISSING_BOARD_VALUE;
  double maxValue = 0.0;
  uint32_t maxVBoardId = INVALID_BOARD_ID;
  uint64_t activeMacroSlotsInPolicy = 0;
  uint64_t activeMacroNodesInPolicy = 0;
  bool hasDoubleQEval = false;
  double doubleQEmptyBoardValue = MISSING_BOARD_VALUE;
  double doubleQResidual = 0.0;
  int doubleQSweeps = 0;
  double graphBuildSeconds = 0.0;
  double solveSeconds = 0.0;
  double elapsedSeconds = 0.0;
};

namespace detail_rt_mac {

inline FhGraphHeader buildExpectedStatGraphHeader(const std::vector<BoardKey> &sortedKeys,
                                                  const SolveRtMacroConfig &cfg,
                                                  const MappedDasRtTablebase *rankTb) noexcept {
  FhGraphHeader expectedHdr{};
  std::memcpy(expectedHdr.magic, FH_GRAPH_MAGIC, sizeof(FH_GRAPH_MAGIC));
  expectedHdr.numBoards = static_cast<uint64_t>(sortedKeys.size());
  expectedHdr.keysHash = hashSortedKeys64(sortedKeys);
  expectedHdr.levelBand = static_cast<uint32_t>(cfg.level);
  expectedHdr.numDasBuckets = static_cast<uint32_t>(cfg.numDasBuckets);
  fillMoveSearchHeaderFields(expectedHdr, cfg.move);
  uint64_t bHash = 0ULL;
  auto mixHash = [&](uint64_t v) {
    bHash ^= detail::splitmix64Mix(v + 0x9E3779B97F4A7C15ULL);
    bHash *= 0x100000001B3ULL;
  };
  mixHash(FH_OUT_TB2_HASH_TAG ^ static_cast<uint64_t>(cfg.rngMode));
  if (rankTb != nullptr && rankTb->isLoaded()) {
    mixHash(rankTb->size());
    uint64_t evBits = 0;
    const double ev = rankTb->emptyBoardValue();
    std::memcpy(&evBits, &ev, sizeof(evBits));
    mixHash(evBits);
    uint64_t gBits = 0;
    const double gm = rankTb->gamma();
    std::memcpy(&gBits, &gm, sizeof(gBits));
    mixHash(gBits);
    mixHash(static_cast<uint64_t>(rankTb->discountMode()));
    mixHash(static_cast<uint64_t>(rankTb->level()));
    mixHash(static_cast<uint64_t>(rankTb->numDasBuckets()));
    mixHash(static_cast<uint64_t>(rankTb->rngMode()));
  }
  expectedHdr.boundaryHash = bHash;
  expectedHdr.terminalKeysHash = 0ULL;
  expectedHdr.graphFlags = FH_GRAPH_FLAG_OUT_TB2;
  expectedHdr.hasTerminalTb = 0U;
  expectedHdr.outBoundaryScale = 0.0f;
  expectedHdr.boundaryMargin = 0.0f;
  return expectedHdr;
}

template <bool WideEdges>
inline void decodePackedEdge(const uint8_t *base, int idx, int &cellOut, int &kbOut) noexcept {
  constexpr int BUCKET_BITS = WideEdges ? 2 : 1;
  constexpr unsigned BUCKET_MASK = (1U << BUCKET_BITS) - 1U;
  if constexpr (WideEdges) {
    uint16_t e = 0U;
    std::memcpy(&e, base + static_cast<size_t>(idx) * sizeof(uint16_t), sizeof(uint16_t));
    cellOut = static_cast<int>(e >> BUCKET_BITS);
    kbOut = static_cast<int>(e & BUCKET_MASK);
  } else {
    const uint8_t e = base[idx];
    cellOut = static_cast<int>(e >> BUCKET_BITS);
    kbOut = static_cast<int>(e & BUCKET_MASK);
  }
}

// Evaluates one (boardId, c, d) bucket over pure-core qBuf/wBuf plus optional action-level
// SRMAC003 RtMacroAction folded directly into the matching early/phantom iteration (zero qBuf
// mutation and zero duplicate phantom edge decoding).
template <bool WideEdges>
inline bool evalStatMacroBucketK2(const uint8_t *&ptr, const uint8_t *end, int numCells,
                                  uint16_t numEarly, uint8_t numAdj, uint16_t totalAdj,
                                  const uint16_t *adjOffsets, const double *qBuf,
                                  const uint32_t *wBuf, const std::array<double, NUM_PIECES> &probs,
                                  const RtMacroGraph &macroGraph, uint32_t macroActIdx,
                                  const double *vMacroEp, double macroMargin,
                                  const StepDiscountTable20 &disc, double &outBestV,
                                  uint32_t outWords[NUM_PIECES], std::string *errOut) noexcept {
  constexpr int K = 2;
  const size_t edgeBytes = WideEdges ? sizeof(uint16_t) : sizeof(uint8_t);
  const size_t needBytes =
      (static_cast<size_t>(numEarly) + static_cast<size_t>(totalAdj)) * edgeBytes;
  if (static_cast<size_t>(end - ptr) < needBytes) {
    if (errOut) {
      *errOut = "Truncated bucket edge payload in SRFHGR01 batch";
    }
    return false;
  }
  const uint8_t *const earlyBytes = ptr;
  const uint8_t *const adjBytes = earlyBytes + static_cast<size_t>(numEarly) * edgeBytes;
  ptr += needBytes;

  const RtMacroAction *macAct = nullptr;
  if (macroActIdx != INVALID_BOARD_ID) {
    macAct = &macroGraph.actions[macroActIdx];
    if (macAct->isEarly() ? (macAct->actionIdx >= numEarly) : (macAct->actionIdx >= numAdj)) {
      if (errOut) {
        *errOut = "SRMAC003 actionIdx out of range for SRFHGR01 bucket";
      }
      return false;
    }
  }

  const uint32_t emptyWord = packRtPolPly1(INVALID_BOARD_ID, 0, 0);
  double bestV = 0.0;
  bool anyCand = false;
  uint32_t bestWords[NUM_PIECES];
  for (int n = 0; n < NUM_PIECES; ++n) {
    bestWords[n] = emptyWord;
  }

  auto considerMacroOverlay = [&](double bestPerNext[NUM_PIECES],
                                  uint32_t wordPerNext[NUM_PIECES]) {
    for (uint8_t si = 0; si < macAct->slotCount; ++si) {
      const uint32_t slotIdx = macAct->slotBegin + si;
      const RtMacroSlot &sl = macroGraph.slots[slotIdx];
      const double vMac = std::max(0.0, vMacroEp[sl.macroId] - macroMargin);
      const double qMac = REWARD_NORM_TETRIS[sl.lc1] + disc.f[sl.lc1] * vMac;
      if (qMac > bestPerNext[sl.nextP]) {
        bestPerNext[sl.nextP] = qMac;
        wordPerNext[sl.nextP] = packRtPolMacro(slotIdx);
      }
    }
    double vMacAct = 0.0;
    for (int n = 0; n < NUM_PIECES; ++n) {
      vMacAct += probs[static_cast<size_t>(n)] * bestPerNext[n];
    }
    if (!anyCand || vMacAct > bestV) {
      bestV = vMacAct;
      anyCand = true;
      for (int n = 0; n < NUM_PIECES; ++n) {
        bestWords[n] = wordPerNext[n];
      }
    }
  };

  double bestPerNext[NUM_PIECES];
  uint32_t wordPerNext[NUM_PIECES];

  for (int i = 0; i < static_cast<int>(numEarly); ++i) {
    int cl = 0, kb = 0;
    decodePackedEdge<WideEdges>(earlyBytes, i, cl, kb);
    if (cl >= numCells || kb >= K) {
      if (errOut) {
        *errOut = "Out-of-bounds early edge in SRFHGR01 batch";
      }
      return false;
    }
    const size_t rowOff = static_cast<size_t>(cl * K + kb) * FH_QBUF_PIECE_STRIDE;
    const double *__restrict__ qRow = qBuf + rowOff;
    const uint32_t *__restrict__ wRow = wBuf + rowOff;
    double v = 0.0;
    for (int n = 0; n < NUM_PIECES; ++n) {
      v += probs[static_cast<size_t>(n)] * qRow[n];
    }
    if (!anyCand || v > bestV) {
      bestV = v;
      anyCand = true;
      for (int n = 0; n < NUM_PIECES; ++n) {
        bestWords[n] = wRow[n];
      }
    }
    if (macAct != nullptr && macAct->isEarly() && i == static_cast<int>(macAct->actionIdx)) {
      for (int n = 0; n < NUM_PIECES; ++n) {
        bestPerNext[n] = qRow[n];
        wordPerNext[n] = wRow[n];
      }
      considerMacroOverlay(bestPerNext, wordPerNext);
    }
  }

  for (int p = 0; p < static_cast<int>(numAdj); ++p) {
    const int lo = static_cast<int>(adjOffsets[p]);
    const int hi = static_cast<int>(adjOffsets[p + 1]);
    if (lo >= hi) {
      continue;
    }
    int cl0 = 0, kb0 = 0;
    decodePackedEdge<WideEdges>(adjBytes, lo, cl0, kb0);
    if (cl0 >= numCells || kb0 >= K) {
      if (errOut) {
        *errOut = "Out-of-bounds adj edge in SRFHGR01 batch";
      }
      return false;
    }
    const size_t rowOff0 = static_cast<size_t>(cl0 * K + kb0) * FH_QBUF_PIECE_STRIDE;
    for (int n = 0; n < NUM_PIECES; ++n) {
      bestPerNext[n] = qBuf[rowOff0 + n];
      wordPerNext[n] = wBuf[rowOff0 + n];
    }
    for (int e = lo + 1; e < hi; ++e) {
      int cle = 0, kbe = 0;
      decodePackedEdge<WideEdges>(adjBytes, e, cle, kbe);
      if (cle >= numCells || kbe >= K) {
        if (errOut) {
          *errOut = "Out-of-bounds adj edge in SRFHGR01 batch";
        }
        return false;
      }
      const size_t rowOffE = static_cast<size_t>(cle * K + kbe) * FH_QBUF_PIECE_STRIDE;
      const double *__restrict__ qe = qBuf + rowOffE;
      const uint32_t *__restrict__ we = wBuf + rowOffE;
      for (int n = 0; n < NUM_PIECES; ++n) {
        if (qe[n] > bestPerNext[n]) {
          bestPerNext[n] = qe[n];
          wordPerNext[n] = we[n];
        }
      }
    }
    double v = 0.0;
    for (int n = 0; n < NUM_PIECES; ++n) {
      v += probs[static_cast<size_t>(n)] * bestPerNext[n];
    }
    if (!anyCand || v > bestV) {
      bestV = v;
      anyCand = true;
      for (int n = 0; n < NUM_PIECES; ++n) {
        bestWords[n] = wordPerNext[n];
      }
    }
    if (macAct != nullptr && !macAct->isEarly() && p == static_cast<int>(macAct->actionIdx)) {
      considerMacroOverlay(bestPerNext, wordPerNext);
    }
  }

  outBestV = anyCand ? bestV : 0.0;
  for (int n = 0; n < NUM_PIECES; ++n) {
    outWords[n] = bestWords[n];
  }
  return true;
}

inline bool evalStatMacroBatchK2(const uint8_t *data, size_t byteSize, uint32_t expectedBoards,
                                 uint32_t numBoards, const double *__restrict__ vCur,
                                 double *__restrict__ vNext, uint32_t *__restrict__ policyWords,
                                 const detail::TransitionProbMatrix &transProb,
                                 const StepDiscountTable20 &disc, const RtMacroGraph &macroGraph,
                                 bool allOutOnly, const double *vMacroEp, double macroMargin,
                                 std::vector<double> &qBuf, std::vector<uint32_t> &wBuf,
                                 double &outMaxDiff, double &outMaxV, uint32_t &outMaxVBoardId,
                                 std::string *errOut) {
  constexpr int K = 2;
  constexpr int vpb = NUM_PIECES * K;
  constexpr size_t wordsPerBoard = static_cast<size_t>(vpb) * NUM_PIECES;
  constexpr int dupBits = NUM_PIECES;
  static constexpr const char *TAG = "RT-Macro SRFHGR01 batch";
  const size_t needQ = static_cast<size_t>(DAS_MAX_LOCK_MOVES) * K * FH_QBUF_PIECE_STRIDE;
  if (qBuf.size() < needQ) {
    qBuf.resize(needQ, 0.0);
  }
  if (wBuf.size() < needQ) {
    wBuf.resize(needQ, 0U);
  }

  const uint8_t *ptr = data;
  const uint8_t *const end = data + byteSize;
  uint32_t tb2Packed[MAX_RT_VALUES_PER_BOARD];
  uint16_t adjOffsets[DAS_MAX_ADJ_STATES + 1];
  uint32_t bestWords[NUM_PIECES];
  const uint32_t emptyWord = packRtPolPly1(INVALID_BOARD_ID, 0, 0);

  double localDiff = 0.0;
  double localMaxV = 0.0;
  uint32_t localMaxBid = INVALID_BOARD_ID;

  for (uint32_t bi = 0; bi < expectedBoards; ++bi) {
    uint32_t boardId = 0;
    if (!fh_detail::readPod(ptr, end, boardId) || boardId >= numBoards) {
      if (errOut) {
        *errOut = "Truncated or out-of-range boardId in RT-Macro SRFHGR01 batch";
      }
      return false;
    }
    const double *oldRow = vCur + static_cast<size_t>(boardId) * vpb;
    double *dstRow = (vNext != nullptr) ? (vNext + static_cast<size_t>(boardId) * vpb) : nullptr;
    uint32_t *dstPol = (policyWords != nullptr)
                           ? (policyWords + static_cast<size_t>(boardId) * wordsPerBoard)
                           : nullptr;

    // Single forward cursor over this board's sorted CSR macro actions (O(1) per (c, s)).
    uint32_t macCur = macroGraph.rowPtr[boardId];
    const uint32_t macEnd = macroGraph.rowPtr[boardId + 1];

    for (int c = 0; c < NUM_PIECES; ++c) {
      int numCells = 0;
      bool wideEdges = false;
      if (!fh_detail::readAndValidatePieceHeader(ptr, end, K, TAG, numCells, wideEdges, errOut)) {
        return false;
      }
      if (numCells == 0) {
        for (int s = 0; s < K; ++s) {
          const int vi = rtValueIndex(c, s, K);
          if (dstRow != nullptr) {
            dstRow[vi] = 0.0;
          }
          localDiff = std::max(localDiff, std::abs(oldRow[vi]));
          if (dstPol != nullptr) {
            uint32_t *wDst = dstPol + static_cast<size_t>(vi) * NUM_PIECES;
            for (int n = 0; n < NUM_PIECES; ++n) {
              wDst[n] = emptyWord;
            }
          }
        }
        continue;
      }

      for (int i = 0; i < numCells; ++i) {
        uint32_t cid = INVALID_BOARD_ID;
        int lc = 0;
        bool hasOut = false;
        bool hasTb2 = false;
        if (!fh_detail::readAndValidateCellHeader(ptr, end, numBoards, /*allowTb2=*/true,
                                                  /*allowInTbWithOut=*/false, TAG, cid, lc, hasOut,
                                                  hasTb2, errOut)) {
          return false;
        }
        if (hasOut) {
          if (errOut) {
            *errOut = "Unexpected boundary NN payload in Closed-MDP SRFHGR01 graph";
          }
          return false;
        }
        uint32_t tb2Mask = 0U;
        uint32_t tb2DupMask = 0U;
        if (hasTb2) {
          uint32_t hdr = 0U;
          if (!fh_detail::readPod(ptr, end, hdr)) {
            if (errOut) {
              *errOut = "Truncated OUT->TB2 header in RT-Macro SRFHGR01 batch";
            }
            return false;
          }
          tb2Mask = hdr & ((1U << vpb) - 1U);
          tb2DupMask = hdr >> vpb;
          if (tb2Mask == 0U || (tb2Mask >> vpb) != 0U || (tb2DupMask >> dupBits) != 0U) {
            if (errOut) {
              *errOut = "Corrupt OUT->TB2 mask in RT-Macro SRFHGR01 batch";
            }
            return false;
          }
          // Every set dupMask bit n must have both (n, 0) and (n, 1) present in tb2Mask.
          uint32_t dmChk = tb2DupMask;
          while (dmChk != 0U) {
            const int dn = __builtin_ctz(dmChk);
            dmChk &= (dmChk - 1U);
            const uint32_t req = 3U << static_cast<unsigned>(dn * 2);
            if ((tb2Mask & req) != req) {
              if (errOut) {
                *errOut = "Corrupt OUT->TB2 dupMask bit without matching tb2Mask bits";
              }
              return false;
            }
          }
          const int uniqueCount =
              __builtin_popcount(tb2Mask) - __builtin_popcount(static_cast<unsigned>(tb2DupMask));
          const size_t needBytes = static_cast<size_t>(uniqueCount) * sizeof(uint32_t);
          if (uniqueCount <= 0 || static_cast<size_t>(end - ptr) < needBytes) {
            if (errOut) {
              *errOut = "Truncated OUT->TB2 entries in RT-Macro SRFHGR01 batch";
            }
            return false;
          }
          uint32_t m = tb2Mask;
          while (m != 0U) {
            const int o = __builtin_ctz(m);
            m &= (m - 1U);
            const int n = o / K;
            const int kb = o % K;
            if (kb > 0 && ((tb2DupMask >> static_cast<unsigned>(n)) & 1U) != 0U) {
              continue;
            }
            uint32_t packed = 0U;
            std::memcpy(&packed, ptr, sizeof(packed));
            ptr += sizeof(packed);
            uint32_t c2 = 0U;
            int lc2 = 0;
            int k2 = 0;
            unpackOutTb2Entry(packed, c2, lc2, k2);
            if (c2 >= numBoards || lc2 > 4 || k2 >= K) {
              if (errOut) {
                *errOut = "Out-of-range OUT->TB2 entry in RT-Macro SRFHGR01 batch";
              }
              return false;
            }
            tb2Packed[o] = packed;
            __builtin_prefetch(vCur + static_cast<size_t>(c2) * vpb, 0, 1);
          }
        }

        const double rew1 = REWARD_NORM_TETRIS[lc];
        const double dFac1 = disc.f[lc];
        double *const qBase = qBuf.data() + static_cast<size_t>(i * K) * FH_QBUF_PIECE_STRIDE;
        uint32_t *const wBase = wBuf.data() + static_cast<size_t>(i * K) * FH_QBUF_PIECE_STRIDE;

        if (cid != INVALID_BOARD_ID) {
          const double *const childRow = vCur + static_cast<size_t>(cid) * vpb;
          for (int kb = 0; kb < K; ++kb) {
            const uint32_t pw = packRtPolPly1(cid, static_cast<uint8_t>(lc), kb);
            double *qd = qBase + kb * FH_QBUF_PIECE_STRIDE;
            uint32_t *wd = wBase + kb * FH_QBUF_PIECE_STRIDE;
            for (int n = 0; n < NUM_PIECES; ++n) {
              qd[n] = rew1 + dFac1 * childRow[rtValueIndex(n, kb, K)];
              wd[n] = pw;
            }
          }
        } else {
          const uint32_t outWord = packRtPolPly1(INVALID_BOARD_ID, static_cast<uint8_t>(lc), 0);
          for (int kb = 0; kb < K; ++kb) {
            double *qd = qBase + kb * FH_QBUF_PIECE_STRIDE;
            uint32_t *wd = wBase + kb * FH_QBUF_PIECE_STRIDE;
            for (int n = 0; n < NUM_PIECES; ++n) {
              qd[n] = rew1;
              wd[n] = outWord;
            }
          }
          if (hasTb2) {
            double qTb2Kb0[NUM_PIECES] = {};
            uint32_t wTb2Kb0[NUM_PIECES] = {};
            uint32_t m = tb2Mask;
            while (m != 0U) {
              const int o = __builtin_ctz(m);
              m &= (m - 1U);
              const int n = o / K;
              const int kb = o % K;
              double qTb2 = 0.0;
              uint32_t wTb2 = outWord;
              if (kb > 0 && ((tb2DupMask >> static_cast<unsigned>(n)) & 1U) != 0U) {
                qTb2 = qTb2Kb0[n];
                wTb2 = wTb2Kb0[n];
              } else {
                uint32_t c2 = 0U;
                int lc2 = 0;
                int k2 = 0;
                unpackOutTb2Entry(tb2Packed[o], c2, lc2, k2);
                const double *const row2 = vCur + static_cast<size_t>(c2) * vpb;
                const double ev2 = fh_detail::expectedPieceValueAtBucket(row2, n, k2, K, transProb);
                const double q2 = REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * ev2;
                qTb2 = rew1 + dFac1 * q2;
                wTb2 = packRtPolTb2(c2, static_cast<uint8_t>(lc), static_cast<uint8_t>(lc2), k2);
                if (kb == 0) {
                  qTb2Kb0[n] = qTb2;
                  wTb2Kb0[n] = wTb2;
                }
              }
              double &slotQ = qBase[kb * FH_QBUF_PIECE_STRIDE + n];
              if (qTb2 > slotQ) {
                slotQ = qTb2;
                wBase[kb * FH_QBUF_PIECE_STRIDE + n] = wTb2;
              }
            }
          }
        }
      }

      const auto &probs = transProb[static_cast<size_t>(c)];
      for (int s = 0; s < K; ++s) {
        uint16_t numEarly = 0;
        uint8_t numAdj = 0;
        uint16_t totalAdj = 0;
        if (!fh_detail::readAndValidateBucketHeader(ptr, end, TAG, numEarly, numAdj, totalAdj,
                                                    errOut)) {
          return false;
        }
        if (numAdj > 0) {
          const size_t offBytes = static_cast<size_t>(numAdj + 1) * sizeof(uint16_t);
          if (static_cast<size_t>(end - ptr) < offBytes) {
            if (errOut) {
              *errOut = "Truncated adjOffsets in RT-Macro SRFHGR01 batch";
            }
            return false;
          }
          std::memcpy(adjOffsets, ptr, offBytes);
          ptr += offBytes;
          if (adjOffsets[0] != 0 || adjOffsets[numAdj] != totalAdj) {
            if (errOut) {
              *errOut = "Corrupt adjOffsets endpoints in RT-Macro SRFHGR01 batch";
            }
            return false;
          }
          for (int p = 0; p < static_cast<int>(numAdj); ++p) {
            if (adjOffsets[p] > adjOffsets[p + 1]) {
              if (errOut) {
                *errOut = "Non-monotonic adjOffsets in RT-Macro SRFHGR01 batch";
              }
              return false;
            }
          }
        }

        const uint8_t cd = static_cast<uint8_t>(rtValueIndex(c, s, K));
        while (macCur < macEnd && macroGraph.actions[macCur].cd < cd) {
          ++macCur;
        }
        uint32_t macActIdx = INVALID_BOARD_ID;
        if (macCur < macEnd && macroGraph.actions[macCur].cd == cd) {
          if (!allOutOnly || macroGraph.actions[macCur].isAllOut()) {
            macActIdx = macCur;
          }
          ++macCur;
        }

        double bestV = 0.0;
        const bool okB =
            wideEdges ? evalStatMacroBucketK2<true>(ptr, end, numCells, numEarly, numAdj, totalAdj,
                                                    adjOffsets, qBuf.data(), wBuf.data(), probs,
                                                    macroGraph, macActIdx, vMacroEp, macroMargin,
                                                    disc, bestV, bestWords, errOut)
                      : evalStatMacroBucketK2<false>(ptr, end, numCells, numEarly, numAdj, totalAdj,
                                                     adjOffsets, qBuf.data(), wBuf.data(), probs,
                                                     macroGraph, macActIdx, vMacroEp, macroMargin,
                                                     disc, bestV, bestWords, errOut);
        if (!okB) {
          return false;
        }

        const int vi = rtValueIndex(c, s, K);
        if (!std::isfinite(bestV)) {
          if (errOut) {
            *errOut = "Non-finite value during RT-Macro Bellman backup";
          }
          return false;
        }
        if (dstRow != nullptr) {
          dstRow[vi] = bestV;
        }
        localDiff = std::max(localDiff, std::abs(bestV - oldRow[vi]));
        if (bestV > localMaxV) {
          localMaxV = bestV;
          localMaxBid = boardId;
        }
        if (dstPol != nullptr) {
          uint32_t *wDst = dstPol + static_cast<size_t>(vi) * NUM_PIECES;
          for (int n = 0; n < NUM_PIECES; ++n) {
            wDst[n] = bestWords[n];
          }
        }
      }
    }
  }

  if (ptr != end) {
    if (errOut) {
      *errOut = "Trailing unread bytes in RT-Macro SRFHGR01 batch";
    }
    return false;
  }
  outMaxDiff = localDiff;
  outMaxV = localMaxV;
  outMaxVBoardId = localMaxBid;
  return true;
}

inline void runPolicyEvalSweepRtMacroK2(
    size_t numBoards, const double *__restrict__ vCur, double *__restrict__ vNext,
    const uint32_t *__restrict__ policyWords, const detail::TransitionProbMatrix &transProb,
    const StepDiscountTable20 &disc, const RtMacroSlot *__restrict__ macroSlots,
    const double *__restrict__ vMacroEp, double macroMargin, detail::PersistentWorkerPool &pool,
    std::vector<double> &threadDiff, std::vector<double> &threadMaxV,
    std::vector<uint32_t> &threadMaxBid, double &outDiff, double &outMaxV, uint32_t &outMaxBid) {
  constexpr int K = 2;
  constexpr int vpb = NUM_PIECES * K;
  constexpr size_t wordsPerBoard = static_cast<size_t>(vpb) * NUM_PIECES;
  std::fill(threadDiff.begin(), threadDiff.end(), 0.0);
  std::fill(threadMaxV.begin(), threadMaxV.end(), 0.0);
  std::fill(threadMaxBid.begin(), threadMaxBid.end(), INVALID_BOARD_ID);

  constexpr size_t CHUNK = 4096U;
  std::atomic<size_t> nextB{0};
  pool.run([&](int tid) {
    double localDiff = 0.0;
    double localMax = 0.0;
    uint32_t localBid = INVALID_BOARD_ID;
    while (true) {
      const size_t beg = nextB.fetch_add(CHUNK, std::memory_order_relaxed);
      if (beg >= numBoards) {
        break;
      }
      const size_t end = std::min(numBoards, beg + CHUNK);
      for (size_t b = beg; b < end; ++b) {
        const double *oldRow = vCur + b * vpb;
        double *dstRow = vNext + b * vpb;
        const uint32_t *bPol = policyWords + b * wordsPerBoard;
        for (int c = 0; c < NUM_PIECES; ++c) {
          const auto &probs = transProb[static_cast<size_t>(c)];
          for (int d = 0; d < K; ++d) {
            const int vi = rtValueIndex(c, d, K);
            const uint32_t *w = bPol + static_cast<size_t>(vi) * NUM_PIECES;
            double v = 0.0;
            for (int n = 0; n < NUM_PIECES; ++n) {
              const uint32_t packed = w[n];
              const uint32_t tag = rtPolTag(packed);
              double q = 0.0;
              if (tag == RT_POL_TAG_PLY1) {
                const uint32_t cid = packed & RT_POL_PLY1_CID_MASK;
                const uint8_t lc1 = static_cast<uint8_t>((packed >> RT_POL_PLY1_LC_SHIFT) & 0x7U);
                q = REWARD_NORM_TETRIS[lc1];
                if (cid != RT_POL_PLY1_OUT_CID) {
                  const int kb1 = static_cast<int>((packed >> RT_POL_PLY1_KB_SHIFT) & 0x1U);
                  q += disc.f[lc1] * vCur[static_cast<size_t>(cid) * vpb + rtValueIndex(n, kb1, K)];
                }
              } else if (tag == RT_POL_TAG_TB2) {
                const uint32_t c2 = packed & RT_POL_TB2_CID_MASK;
                const int k2 = static_cast<int>((packed >> RT_POL_TB2_K2_SHIFT) & 0x1U);
                const uint8_t lc1 = static_cast<uint8_t>((packed >> RT_POL_TB2_LC1_SHIFT) & 0x7U);
                const uint8_t lc2 = static_cast<uint8_t>((packed >> RT_POL_TB2_LC2_SHIFT) & 0x7U);
                const double *row2 = vCur + static_cast<size_t>(c2) * vpb;
                const double ev2 = fh_detail::expectedPieceValueAtBucket(row2, n, k2, K, transProb);
                q = REWARD_NORM_TETRIS[lc1]
                    + disc.f[lc1] * (REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * ev2);
              } else {
                const uint32_t slotIdx = packed & RT_POL_MACRO_SLOT_MASK;
                const RtMacroSlot &sl = macroSlots[slotIdx];
                const double vMac = std::max(0.0, vMacroEp[sl.macroId] - macroMargin);
                q = REWARD_NORM_TETRIS[sl.lc1] + disc.f[sl.lc1] * vMac;
              }
              v += probs[static_cast<size_t>(n)] * q;
            }
            dstRow[vi] = v;
            localDiff = std::max(localDiff, std::abs(v - oldRow[vi]));
            if (v > localMax) {
              localMax = v;
              localBid = static_cast<uint32_t>(b);
            }
          }
        }
      }
    }
    const size_t t = static_cast<size_t>(tid);
    threadDiff[t] = localDiff;
    threadMaxV[t] = localMax;
    threadMaxBid[t] = localBid;
  });

  outDiff = 0.0;
  outMaxV = 0.0;
  outMaxBid = INVALID_BOARD_ID;
  for (size_t t = 0; t < threadDiff.size(); ++t) {
    outDiff = std::max(outDiff, threadDiff[t]);
    if (threadMaxV[t] > outMaxV) {
      outMaxV = threadMaxV[t];
      outMaxBid = threadMaxBid[t];
    }
  }
}

} // namespace detail_rt_mac

// Solves stationary 2-bucket 18f RT V_RT(b, c, d) Policy-Closed MDP using Modified Policy Iteration
// over an SRFHGR01 (--out-tb2=1) core graph + SRMAC003 macro-graph + SRMRO003 rollout layers.
// Optional `evalRolloutPaths` (or preloaded `evalLayers`) runs Split-Sample Double-Q fixed-policy
// evaluation at m = 0.0; passing `evalRolloutPaths` lazy-loads eval layers only after MPI finishes
// to cut peak RAM on 16 GB hosts.
inline SolveRtMacroResult solveRtClosedMdpMPI(
    const std::vector<BoardKey> &sortedKeys, const SolveRtMacroConfig &cfg,
    const RtMacroGraph &macroGraph, const std::vector<const RtMacroRolloutLayer *> &layers,
    const std::vector<const RtMacroRolloutLayer *> &evalLayers = {},
    const MappedDasRtTablebase *rankTb = nullptr, const MappedDasRtTablebase *initTbV4 = nullptr,
    const std::vector<std::string> &lazyEvalRolloutPaths = {}) {
  SolveRtMacroResult res{};
  const auto t0 = std::chrono::steady_clock::now();

  if (cfg.numDasBuckets != 2) {
    res.error = "solveRtClosedMdpMPI currently requires K=2 DAS buckets";
    return res;
  }
  if (cfg.level != 18 && cfg.level != 19 && cfg.level != 29) {
    res.error = "Unsupported level in solveRtClosedMdpMPI";
    return res;
  }
  if (!cfg.move.isValid() || cfg.move.gravity != getGravity20(cfg.level)) {
    res.error = "Invalid MoveSearchConfig or gravity mismatch";
    return res;
  }
  if (!std::isfinite(cfg.gamma) || cfg.gamma <= 0.0 || cfg.gamma > 1.0) {
    res.error = "Invalid gamma";
    return res;
  }
  if (!std::isfinite(cfg.macroMargin) || cfg.macroMargin < 0.0) {
    res.error = "Invalid macroMargin (must be finite >= 0)";
    return res;
  }
  if (!std::isfinite(cfg.tolerance) || cfg.tolerance <= 0.0) {
    res.error = "Invalid tolerance";
    return res;
  }
  if (!detail::validateSortedKeys(sortedKeys, &res.error)) {
    return res;
  }
  const size_t n = sortedKeys.size();
  if (n == 0) {
    res.ok = true;
    res.converged = true;
    return res;
  }
  if (n >= static_cast<size_t>(RT_POL_TB2_MAX_BOARDS)) {
    res.error = "Board count exceeds 22-bit packed RT Closed-MDP policy limit (4,194,304)";
    return res;
  }
  if (!macroGraph.isLoaded()) {
    res.error = "SRMAC003 macroGraph is not loaded";
    return res;
  }
  if (macroGraph.isStridedProbe()) {
    res.error = "Refusing to solve with a strided timing-probe SRMAC003 graph";
    return res;
  }
  if (!cfg.allOutOnly && !macroGraph.hasDualOpt2()) {
    res.error = "Opt 2 (--macro-allout-only=0) requires a dual Opt 1+2 SRMAC003 graph";
    return res;
  }
  if (macroGraph.header.numCoreBoards != static_cast<uint64_t>(n)
      || macroGraph.header.coreStateHash64 != macro::computeCoreKeysHash64(sortedKeys)
      || macroGraph.header.level != static_cast<uint32_t>(cfg.level)
      || macroGraph.header.numDasBuckets != static_cast<uint32_t>(cfg.numDasBuckets)
      || macroGraph.header.rngMode != static_cast<uint32_t>(cfg.rngMode)
      || macroGraph.header.discountMode != static_cast<uint32_t>(cfg.discountMode)
      || std::abs(macroGraph.header.gamma - cfg.gamma) > 1e-12) {
    res.error = "SRMAC003 macroGraph metadata/coreStateHash64 mismatches solver config";
    return res;
  }
  {
    RtMacroGraphHeader moveCheck{};
    fillRtMoveHeaderFields(moveCheck, cfg.move);
    if (!rtMacroMoveRulesMatch(moveCheck, macroGraph.header)) {
      res.error = "SRMAC003 move-search rules mismatch solver config";
      return res;
    }
  }
  if (macroGraph.slots.size() > static_cast<size_t>(RT_POL_MACRO_SLOT_MASK)) {
    res.error = "SRMAC003 slot count exceeds 30-bit packed policy index";
    return res;
  }
  if (layers.empty() || layers.size() > macro::MACRO_MAX_ROLLOUT_LAYERS) {
    res.error = "Specify 1..32 SRMRO003 rollout layers";
    return res;
  }
  if (!evalLayers.empty() && !lazyEvalRolloutPaths.empty()) {
    res.error = "Specify either evalLayers or lazyEvalRolloutPaths, not both";
    return res;
  }
  for (size_t i = 0; i < layers.size(); ++i) {
    const RtMacroRolloutLayer *layer = layers[i];
    if (layer == nullptr || !validateRtRolloutLayerMatchesGraph(*layer, macroGraph, &res.error)) {
      return res;
    }
    if (i > 0 && !validateRtRolloutPolicyParity(layers[0]->header, layer->header, &res.error)) {
      return res;
    }
  }
  if (evalLayers.size() > macro::MACRO_MAX_ROLLOUT_LAYERS
      || lazyEvalRolloutPaths.size() > macro::MACRO_MAX_ROLLOUT_LAYERS) {
    res.error = "At most 32 evalLayers supported";
    return res;
  }
  for (const RtMacroRolloutLayer *layer : evalLayers) {
    if (layer == nullptr
        || !validateRtRolloutLayerMatchesGraph(*layer, macroGraph, &res.error)
        || !validateRtRolloutPolicyParity(layers[0]->header, layer->header, &res.error)) {
      return res;
    }
  }
  for (const std::string &evalPath : lazyEvalRolloutPaths) {
    RtMacroRolloutHeader eh{};
    if (!validateRtRolloutFileHeader(evalPath, eh, &res.error, /*allowIncomplete=*/false)
        || !validateRtRolloutHeaderMatchesGraph(eh, macroGraph.header, &res.error)
        || !validateRtRolloutPolicyParity(layers[0]->header, eh, &res.error)) {
      return res;
    }
  }
  if (rankTb != nullptr && rankTb->isLoaded()) {
    if (rankTb->level() != cfg.level
        || rankTb->numDasBuckets() != cfg.numDasBuckets
        || rankTb->rngMode() != cfg.rngMode) {
      res.error = "rankTb metadata mismatches solver";
      return res;
    }
  }
  if (initTbV4 != nullptr && initTbV4->isLoaded()) {
    if (initTbV4->level() != cfg.level
        || initTbV4->numDasBuckets() != cfg.numDasBuckets
        || initTbV4->rngMode() != cfg.rngMode
        || initTbV4->discountMode() != cfg.discountMode
        || std::abs(initTbV4->gamma() - cfg.gamma) > 1e-12) {
      res.error =
          "Warm-start --init SRTBV004 metadata (level/K/rng/discount/gamma) mismatches solver";
      return res;
    }
  }

  const int K = cfg.numDasBuckets;
  const size_t vpb = static_cast<size_t>(NUM_PIECES * K);
  const size_t wordsPerBoard = vpb * NUM_PIECES;
  const int threads = (cfg.numThreads > 0)
                          ? cfg.numThreads
                          : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

  // Step 1: Open cached or build SRFHGR01 (--out-tb2=1, zero boundary NN) graph.
  const auto tGraph0 = std::chrono::steady_clock::now();
  const FhGraphHeader expectedHdr =
      detail_rt_mac::buildExpectedStatGraphHeader(sortedKeys, cfg, rankTb);
  fh_detail::FhGraphStore graphStore;
  bool cacheHit = false;
  if (!cfg.graphCachePath.empty()) {
    bool exists = false;
    if (!graphStore.tryOpenExistingCache(cfg.graphCachePath, expectedHdr, exists, &res.error)) {
      return res;
    }
    cacheHit = exists;
  }
  if (!cacheHit) {
    // Stationary graph construction reuses FhGraphStore::build with dummy single-slice FH line
    // bounds (graph topology depends only on board keys, gravity, RT, K, and rankTb).
    SolveFhConfig20 fhCfg{};
    fhCfg.levelBand = cfg.level;
    fhCfg.minLines = 229;
    fhCfg.maxLines = 229;
    fhCfg.terminalLines = 230;
    fhCfg.numDasBuckets = K;
    fhCfg.rngMode = cfg.rngMode;
    fhCfg.move = cfg.move;
    fhCfg.enableOutTb2 = true;
    fhCfg.graphCachePath = cfg.graphCachePath;
    fhCfg.forceDiskGraph = cfg.forceDiskGraph;
    fhCfg.numThreads = threads;
    fhCfg.verbose = cfg.verbose;
    const DasRtMoveTables tables(cfg.move);
    if (!graphStore.build(sortedKeys, fhCfg, cfg.graphCachePath, /*boundaryNn=*/nullptr,
                          /*terminalTb=*/nullptr, rankTb, tables, expectedHdr, &res.error)) {
      return res;
    }
  }
  res.graphBuildSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tGraph0).count();
  if (cfg.verbose) {
    printf("  [RT-Macro] SRFHGR01 %s (%zu batches, %.2f GB, %.1fs)\n",
           cacheHit ? "cache HIT" : "built", graphStore.batches().size(),
           static_cast<double>(graphStore.totalBytes()) / (1024.0 * 1024.0 * 1024.0),
           res.graphBuildSeconds);
    fflush(stdout);
  }

  // Step 2: Prepare value arrays, active Opt-1 filter, and RAM policy store.
  const auto tSolve0 = std::chrono::steady_clock::now();
  std::vector<double> vCur(n * vpb, 0.0);
  std::vector<double> vNext(n * vpb, 0.0);
  if (initTbV4 != nullptr && initTbV4->isLoaded()) {
    size_t matched = 0;
    initTbV4->adviseSequential();
    const bool ok =
        detail::initializeRtValuesFromWarmStart(sortedKeys, *initTbV4, K, vCur, matched, res.error);
    initTbV4->adviseDontNeed();
    if (!ok) {
      return res;
    }
    if (cfg.verbose) {
      printf("  [RT-Macro] warm-start matched %zu/%zu boards\n", matched, n);
      fflush(stdout);
    }
  }

  const size_t numNodes = macroGraph.numMacroNodes();
  const std::vector<uint8_t> &nodeCurPiece = macroGraph.nodeCurPiece;

  std::vector<uint32_t> allOutMacroIds;
  if (cfg.allOutOnly && numNodes > 0) {
    std::vector<uint8_t> seen(numNodes, 0U);
    for (const RtMacroAction &act : macroGraph.actions) {
      if (!act.isAllOut()) {
        continue;
      }
      for (uint8_t si = 0; si < act.slotCount; ++si) {
        const uint32_t mid = macroGraph.slots[act.slotBegin + si].macroId;
        if (seen[mid] == 0U) {
          seen[mid] = 1U;
          allOutMacroIds.push_back(mid);
        }
      }
    }
    std::sort(allOutMacroIds.begin(), allOutMacroIds.end());
  }
  const std::vector<uint32_t> *outerMacroFilter = cfg.allOutOnly ? &allOutMacroIds : nullptr;

  std::vector<uint32_t> policyWords(n * wordsPerBoard, packRtPolPly1(INVALID_BOARD_ID, 0, 0));
  std::vector<double> vMacroEp(numNodes, 0.0);
  std::vector<uint32_t> policyActiveMacroIds;
  std::vector<std::atomic<uint8_t>> activeNodeSeen(numNodes);

  const auto transProb = detail::buildTransitionProbMatrix(cfg.rngMode);
  const StepDiscountTable20 disc = StepDiscountTable20::make(cfg.gamma, cfg.discountMode);
  const RtMacroDiscPowers discPow = RtMacroDiscPowers::make(cfg.gamma, cfg.discountMode);

  uint32_t emptyBoardId = INVALID_BOARD_ID;
  {
    const auto it = std::lower_bound(sortedKeys.begin(), sortedKeys.end(), EMPTY_BOARD_KEY);
    if (it != sortedKeys.end() && *it == EMPTY_BOARD_KEY) {
      emptyBoardId = static_cast<uint32_t>(it - sortedKeys.begin());
    }
  }

  auto emptyValue = [&](const std::vector<double> &v) -> double {
    if (emptyBoardId == INVALID_BOARD_ID) {
      return MISSING_BOARD_VALUE;
    }
    double ev = 0.0;
    for (int c = 0; c < NUM_PIECES; ++c) {
      ev += openingPieceProb(cfg.rngMode, c)
            * v[static_cast<size_t>(emptyBoardId) * vpb
                + static_cast<size_t>(rtValueIndex(c, K - 1, K))];
    }
    return ev;
  };

  detail::PersistentWorkerPool pool(threads);
  std::vector<std::vector<uint8_t>> threadBatchBuf(static_cast<size_t>(threads));
  std::vector<std::vector<double>> threadQBuf(static_cast<size_t>(threads));
  std::vector<std::vector<uint32_t>> threadWBuf(static_cast<size_t>(threads));
  std::vector<double> threadDiff(static_cast<size_t>(threads), 0.0);
  std::vector<double> threadMaxV(static_cast<size_t>(threads), 0.0);
  std::vector<uint32_t> threadMaxBid(static_cast<size_t>(threads), INVALID_BOARD_ID);
  std::vector<std::string> threadErr(static_cast<size_t>(threads));

  const auto &batches = graphStore.batches();
  const size_t numBatches = batches.size();
  const bool isDiskGraph = graphStore.isDisk();

  auto runFullBackup = [&](bool recordNextAndPolicy, double &outDiff, double &outMaxV,
                           uint32_t &outMaxBid) -> bool {
    computeRtMacroEndpointMeans(layers, nodeCurPiece, K, vCur.data(), transProb, discPow, pool, 256,
                                vMacroEp, outerMacroFilter);

    std::atomic<size_t> nextBatch{0};
    std::atomic<bool> hadErr{false};
    std::fill(threadDiff.begin(), threadDiff.end(), 0.0);
    std::fill(threadMaxV.begin(), threadMaxV.end(), 0.0);
    std::fill(threadMaxBid.begin(), threadMaxBid.end(), INVALID_BOARD_ID);
    for (auto &e : threadErr) {
      e.clear();
    }

    pool.run([&](int tid) {
      const size_t t = static_cast<size_t>(tid);
      double localDiff = 0.0;
      double localMax = 0.0;
      uint32_t localBid = INVALID_BOARD_ID;
      std::string err;
      while (!hadErr.load(std::memory_order_relaxed)) {
        const size_t bi = nextBatch.fetch_add(1, std::memory_order_relaxed);
        if (bi >= numBatches) {
          break;
        }
        const uint8_t *bPtr = nullptr;
        const size_t bSize = batches[bi].byteSize;
        if (isDiskGraph) {
          if (!graphStore.readBatch(bi, threadBatchBuf[t], &err)) {
            threadErr[t] = err;
            hadErr.store(true, std::memory_order_relaxed);
            break;
          }
          bPtr = threadBatchBuf[t].data();
        } else {
          bPtr = graphStore.ramBatchPtr(bi);
        }
        double bDiff = 0.0;
        double bMax = 0.0;
        uint32_t bMaxBid = INVALID_BOARD_ID;
        if (!detail_rt_mac::evalStatMacroBatchK2(
                bPtr, bSize, batches[bi].numBoards, static_cast<uint32_t>(n), vCur.data(),
                recordNextAndPolicy ? vNext.data() : nullptr,
                recordNextAndPolicy ? policyWords.data() : nullptr, transProb, disc, macroGraph,
                cfg.allOutOnly, vMacroEp.data(), cfg.macroMargin, threadQBuf[t], threadWBuf[t],
                bDiff, bMax, bMaxBid, &err)) {
          threadErr[t] = err;
          hadErr.store(true, std::memory_order_relaxed);
          break;
        }
        localDiff = std::max(localDiff, bDiff);
        if (bMax > localMax) {
          localMax = bMax;
          localBid = bMaxBid;
        }
      }
      threadDiff[t] = localDiff;
      threadMaxV[t] = localMax;
      threadMaxBid[t] = localBid;
    });

    if (hadErr.load()) {
      for (const auto &e : threadErr) {
        if (!e.empty()) {
          res.error = e;
          break;
        }
      }
      return false;
    }
    outDiff = 0.0;
    outMaxV = 0.0;
    outMaxBid = INVALID_BOARD_ID;
    for (int t = 0; t < threads; ++t) {
      outDiff = std::max(outDiff, threadDiff[static_cast<size_t>(t)]);
      if (threadMaxV[static_cast<size_t>(t)] > outMaxV) {
        outMaxV = threadMaxV[static_cast<size_t>(t)];
        outMaxBid = threadMaxBid[static_cast<size_t>(t)];
      }
    }
    return true;
  };

  auto collectActivePolicyMacroIds = [&]() {
    policyActiveMacroIds.clear();
    if (numNodes == 0) {
      res.activeMacroSlotsInPolicy = 0;
      res.activeMacroNodesInPolicy = 0;
      return;
    }
    for (size_t i = 0; i < numNodes; ++i) {
      activeNodeSeen[i].store(0U, std::memory_order_relaxed);
    }
    std::atomic<uint64_t> totalSlots{0};
    const size_t totalWords = policyWords.size();
    pool.runSubrange(0, totalWords, 65536, [&](int /*tid*/, size_t beg, size_t end) {
      uint64_t locSlots = 0;
      const RtMacroSlot *slotsPtr = macroGraph.slots.data();
      for (size_t w = beg; w < end; ++w) {
        const uint32_t p = policyWords[w];
        if (rtPolTag(p) == RT_POL_TAG_MACRO) {
          ++locSlots;
          const uint32_t mid = slotsPtr[p & RT_POL_MACRO_SLOT_MASK].macroId;
          if (activeNodeSeen[mid].load(std::memory_order_relaxed) == 0U) {
            activeNodeSeen[mid].store(1U, std::memory_order_relaxed);
          }
        }
      }
      totalSlots.fetch_add(locSlots, std::memory_order_relaxed);
    });
    for (size_t mid = 0; mid < numNodes; ++mid) {
      if (activeNodeSeen[mid].load(std::memory_order_relaxed) != 0U) {
        policyActiveMacroIds.push_back(static_cast<uint32_t>(mid));
      }
    }
    res.activeMacroSlotsInPolicy = totalSlots.load();
    res.activeMacroNodesInPolicy = policyActiveMacroIds.size();
  };

  // Step 3: Modified Policy Iteration loop.
  for (int outer = 1; outer <= cfg.maxOuterIterations; ++outer) {
    if (cfg.stopRequested != nullptr && cfg.stopRequested->load(std::memory_order_relaxed)) {
      res.interrupted = true;
      break;
    }
    const auto iterStart = std::chrono::steady_clock::now();
    double outerDiff = 0.0;
    double outerMaxV = 0.0;
    uint32_t outerMaxBid = INVALID_BOARD_ID;
    if (!runFullBackup(/*recordNextAndPolicy=*/true, outerDiff, outerMaxV, outerMaxBid)) {
      return res;
    }
    const double impSec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - iterStart).count();
    vCur.swap(vNext);
    res.outerIterations = outer;
    res.finalOuterDiff = outerDiff;
    res.maxValue = outerMaxV;
    res.maxVBoardId = outerMaxBid;
    if (outerMaxV > cfg.maxValueDivergenceGuard) {
      res.error = "Solver diverged: maxV=" + std::to_string(outerMaxV);
      return res;
    }

    collectActivePolicyMacroIds();
    const double innerTol =
        std::max(cfg.tolerance * cfg.innerStopRatio, outerDiff * cfg.innerStopRatio);
    int innerDone = 0;
    double innerDiff = 0.0;
    if (outerDiff > cfg.tolerance && cfg.innerEvalSweeps > 0) {
      for (int it = 0; it < cfg.innerEvalSweeps; ++it) {
        if (cfg.stopRequested != nullptr && cfg.stopRequested->load(std::memory_order_relaxed)) {
          res.interrupted = true;
          break;
        }
        computeRtMacroEndpointMeans(layers, nodeCurPiece, K, vCur.data(), transProb, discPow, pool,
                                    256, vMacroEp, &policyActiveMacroIds);
        double innerMaxV = 0.0;
        uint32_t innerMaxBid = INVALID_BOARD_ID;
        detail_rt_mac::runPolicyEvalSweepRtMacroK2(
            n, vCur.data(), vNext.data(), policyWords.data(), transProb, disc,
            macroGraph.slots.data(), vMacroEp.data(), cfg.macroMargin, pool, threadDiff, threadMaxV,
            threadMaxBid, innerDiff, innerMaxV, innerMaxBid);
        vCur.swap(vNext);
        ++innerDone;
        ++res.totalInnerSweeps;
        res.maxValue = innerMaxV;
        res.maxVBoardId = innerMaxBid;
        if (innerMaxV > cfg.maxValueDivergenceGuard) {
          res.error = "Solver diverged in inner sweep: maxV=" + std::to_string(innerMaxV);
          return res;
        }
        if (innerDiff <= innerTol) {
          break;
        }
      }
    }

    if (cfg.verbose) {
      const double iterSec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - iterStart).count();
      printf("  [RT-Macro outer=%2d] outerDiff=%.3e inner=%d(%.2e) E[V(0,full)]=%.5f maxV=%.4f "
             "actSlots=%llu actNodes=%llu (imp %.1fs, tot %.1fs)\n",
             outer, outerDiff, innerDone, innerDiff, emptyValue(vCur), res.maxValue,
             static_cast<unsigned long long>(res.activeMacroSlotsInPolicy),
             static_cast<unsigned long long>(res.activeMacroNodesInPolicy), impSec, iterSec);
      fflush(stdout);
    }

    if (outerDiff <= cfg.tolerance) {
      res.converged = true;
      break;
    }
  }

  // Step 4: Optional Split-Sample Double-Q fixed-policy evaluation on independent evalLayers (m=0).
  const bool wantDoubleQ =
      !res.interrupted && (!evalLayers.empty() || !lazyEvalRolloutPaths.empty());
  if (wantDoubleQ) {
    // When loading lazily from disk, stream only the active policy macro IDs (typically 5-20%
    // of total nodes) to avoid holding full train + eval rollout payloads simultaneously in RAM.
    std::vector<std::vector<RtMacroEndpoint12>> lazyActiveSubsets;
    if (!lazyEvalRolloutPaths.empty()) {
      lazyActiveSubsets.resize(lazyEvalRolloutPaths.size());
      for (size_t i = 0; i < lazyEvalRolloutPaths.size(); ++i) {
        if (!loadRtMacroRolloutActiveSubset(lazyEvalRolloutPaths[i], macroGraph.header,
                                            layers[0]->header, policyActiveMacroIds,
                                            lazyActiveSubsets[i], &res.error)) {
          return res;
        }
      }
    }
    const size_t numEvalLazy = lazyActiveSubsets.size();
    const double invEvalLazy = (numEvalLazy > 0U) ? (1.0 / static_cast<double>(numEvalLazy)) : 0.0;
    auto refreshLazyEvalMeans = [&](const double *vPtr) {
      const size_t activeCnt = policyActiveMacroIds.size();
      if (activeCnt == 0U) {
        return;
      }
      std::atomic<size_t> nextChunk{0};
      constexpr size_t CHUNK = 2048;
      pool.run([&](int /*tid*/) {
        while (true) {
          const size_t beg = nextChunk.fetch_add(CHUNK, std::memory_order_relaxed);
          if (beg >= activeCnt) {
            break;
          }
          const size_t end = std::min(activeCnt, beg + CHUNK);
          for (size_t idx = beg; idx < end; ++idx) {
            const uint32_t mid = policyActiveMacroIds[idx];
            const auto &probs = transProb[static_cast<size_t>(nodeCurPiece[mid])];
            double acc = 0.0;
            for (size_t l = 0; l < numEvalLazy; ++l) {
              const RtMacroEndpoint12 *epBase = &lazyActiveSubsets[l][idx * NUM_PIECES];
              double layerMean = 0.0;
              for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
                const RtMacroEndpoint12 &ep = epBase[n2];
                double val = static_cast<double>(ep.statDiscReward);
                if (ep.isReentered()) {
                  const double vRe = vPtr[static_cast<size_t>(ep.reentryBoardId) * vpb
                                          + static_cast<size_t>(rtValueIndex(
                                              ep.reentryCurPiece(), ep.reentryDasBucket(), K))];
                  val += discPow.factor(ep.dLines(), ep.dPieces()) * vRe;
                }
                layerMean += probs[static_cast<size_t>(n2)] * val;
              }
              acc += layerMean;
            }
            vMacroEp[mid] = acc * invEvalLazy;
          }
        }
      });
    };

    std::vector<double> vEvalCur = vCur;
    const int maxEvalSweeps = std::max(2000, cfg.innerEvalSweeps * 10);
    double evalDiff = 0.0;
    double evalMaxV = 0.0;
    uint32_t evalMaxBid = INVALID_BOARD_ID;
    int evalSweeps = 0;
    for (int it = 0; it < maxEvalSweeps; ++it) {
      if (cfg.stopRequested != nullptr && cfg.stopRequested->load(std::memory_order_relaxed)) {
        res.interrupted = true;
        break;
      }
      if (!lazyActiveSubsets.empty()) {
        refreshLazyEvalMeans(vEvalCur.data());
      } else {
        computeRtMacroEndpointMeans(evalLayers, nodeCurPiece, K, vEvalCur.data(), transProb,
                                    discPow, pool, 256, vMacroEp, &policyActiveMacroIds);
      }
      detail_rt_mac::runPolicyEvalSweepRtMacroK2(
          n, vEvalCur.data(), vNext.data(), policyWords.data(), transProb, disc,
          macroGraph.slots.data(), vMacroEp.data(), /*macroMargin=*/0.0, pool, threadDiff,
          threadMaxV, threadMaxBid, evalDiff, evalMaxV, evalMaxBid);
      vEvalCur.swap(vNext);
      ++evalSweeps;
      if (evalMaxV > cfg.maxValueDivergenceGuard) {
        res.error = "Double-Q evaluation diverged: maxV=" + std::to_string(evalMaxV);
        return res;
      }
      if (evalDiff <= cfg.tolerance) {
        break;
      }
    }
    if (!res.interrupted) {
      res.hasDoubleQEval = true;
      res.doubleQEmptyBoardValue = emptyValue(vEvalCur);
      res.doubleQResidual = evalDiff;
      res.doubleQSweeps = evalSweeps;
    }
  }

  // Release policyWords and vNext before exact residual check.
  std::vector<uint32_t>().swap(policyWords);
  std::vector<double>().swap(vNext);

  if (cfg.exactResidual && !res.interrupted) {
    double resid = 0.0;
    double maxV = 0.0;
    uint32_t maxBid = INVALID_BOARD_ID;
    if (!runFullBackup(/*recordNextAndPolicy=*/false, resid, maxV, maxBid)) {
      return res;
    }
    res.bellmanResidual = resid;
    res.maxValue = maxV;
    res.maxVBoardId = maxBid;
    res.converged = (resid <= cfg.tolerance);
  } else {
    res.bellmanResidual = res.finalOuterDiff;
  }

  res.emptyBoardValue = emptyValue(vCur);
  res.values = std::move(vCur);
  res.solveSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tSolve0).count();
  res.elapsedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  res.ok = true;
  return res;
}

// ============================================================================
// Graph-Exact Stationary RT Monte Carlo Verification (Exact Identity for All m >= 0)
// ============================================================================

struct RtMacroGraphMcResult {
  int numGames = 0;
  double meanReturn = 0.0;     // Margined return (exact identity: E[meanReturn] == E[V_closed(0)])
  double meanUnmargined = 0.0; // Un-margined realized return (equals meanReturn when m == 0)
  double stdError = 0.0;
  double zScore = 0.0;
  double meanSteps = 0.0;
  double meanMacroJumps = 0.0;
  double meanTb2Jumps = 0.0;
  double macroDeathRate = 0.0;
};

inline RtMacroGraphMcResult
evaluateRtMacroGraphMC(const std::vector<BoardKey> &sortedKeys, const std::vector<double> &values,
                       const SolveRtMacroConfig &cfg, const RtMacroGraph &macroGraph,
                       const std::vector<const RtMacroRolloutLayer *> &layers,
                       const MappedDasRtTablebase *rankTb, int numGames, uint64_t seed,
                       int numThreads, int maxSteps = 25000) {
  RtMacroGraphMcResult out{};
  const int K = cfg.numDasBuckets;
  const size_t vpb = static_cast<size_t>(NUM_PIECES * K);
  if (K != 2
      || sortedKeys.empty()
      || values.size() != sortedKeys.size() * vpb
      || numGames <= 0
      || !macroGraph.isLoaded()
      || macroGraph.isStridedProbe()
      || (!cfg.allOutOnly && !macroGraph.hasDualOpt2())
      || layers.empty()
      || layers.size() > macro::MACRO_MAX_ROLLOUT_LAYERS) {
    return out;
  }
  for (const RtMacroRolloutLayer *layer : layers) {
    std::string lErr;
    if (layer == nullptr || !validateRtRolloutLayerMatchesGraph(*layer, macroGraph, &lErr)) {
      return out;
    }
  }
  const int threads = std::max(1, std::min(numThreads, numGames));

  std::string err;
  FlatBoardIndex coreIndex;
  if (!coreIndex.build(sortedKeys, &err, /*buildBloom=*/true)) {
    return out;
  }
  const uint32_t emptyBoardId = coreIndex.find(EMPTY_BOARD_KEY);
  if (emptyBoardId == INVALID_BOARD_ID) {
    return out;
  }

  fh_detail::FhStatRankTable statRank;
  if (rankTb != nullptr && rankTb->isLoaded()) {
    statRank.build(sortedKeys, rankTb, K, cfg.rngMode);
  }
  const auto transProb = detail::buildTransitionProbMatrix(cfg.rngMode);
  const StepDiscountTable20 disc = StepDiscountTable20::make(cfg.gamma, cfg.discountMode);
  const RtMacroDiscPowers discPow = RtMacroDiscPowers::make(cfg.gamma, cfg.discountMode);
  const DasRtMoveTables tables(cfg.move);

  const size_t numNodes = macroGraph.numMacroNodes();
  std::vector<double> vMacroEp(numNodes, 0.0);
  detail::PersistentWorkerPool pool(threads);
  computeRtMacroEndpointMeans(layers, macroGraph.nodeCurPiece, K, values.data(), transProb, discPow,
                              pool, 256, vMacroEp, nullptr);

  double emptyVal = 0.0;
  for (int c = 0; c < NUM_PIECES; ++c) {
    emptyVal += openingPieceProb(cfg.rngMode, c)
                * values[static_cast<size_t>(emptyBoardId) * vpb
                         + static_cast<size_t>(rtValueIndex(c, K - 1, K))];
  }

  std::vector<double> retMargined(static_cast<size_t>(numGames), 0.0);
  std::vector<double> retUnmargined(static_cast<size_t>(numGames), 0.0);
  std::vector<uint64_t> stepsVec(static_cast<size_t>(numGames), 0);
  std::vector<uint64_t> macVec(static_cast<size_t>(numGames), 0);
  std::vector<uint64_t> tb2Vec(static_cast<size_t>(numGames), 0);
  std::vector<uint8_t> macDiedVec(static_cast<size_t>(numGames), 0);
  std::atomic<int> nextG{0};
  const size_t numLayers = layers.size();

  pool.run([&](int /*tid*/) {
    auto ws = std::make_unique<RtDecisionWorkspace>();
    auto tb2Cache = std::make_unique<fh_detail::OutTb2Cache>();
    auto tb2Scratch = std::make_unique<fh_detail::OutTb2Scratch>();
    std::vector<uint32_t> cellWords(
        static_cast<size_t>(RtDecisionWorkspace::MAX_CELLS) * MAX_RT_VALUES_PER_BOARD, 0U);
    uint16_t afterRows[BOARD_ROWS];
    fh_detail::OutTb2Entry tb2Entry{};

    while (true) {
      const int g = nextG.fetch_add(1, std::memory_order_relaxed);
      if (g >= numGames) {
        break;
      }
      Rng rng(seed + static_cast<uint64_t>(g) * 1009ULL);
      uint32_t curBid = emptyBoardId;
      int curP = rng.sampleOpeningPiece(cfg.rngMode);
      int bucket = K - 1;
      double totalMarg = 0.0;
      double totalUnmarg = 0.0;
      double discount = 1.0;
      uint64_t steps = 0;
      uint64_t macJumps = 0;
      uint64_t tb2Jumps = 0;
      bool macDied = false;

      for (int step = 0; step < maxSteps && discount >= 1e-12; ++step) {
        const Board20 board = Board20::fromKey(sortedKeys[curBid]);
        const int rep = dasBucketRepresentativeCharge(bucket, K);
        ws->search(tables, board, curP, &rep, 1);
        const int nCells = ws->numCells();
        if (nCells == 0) {
          break;
        }

        for (int i = 0; i < nCells; ++i) {
          const uint8_t lc = ws->computeAfterRows(board, curP, i, afterRows);
          const double rew1 = REWARD_NORM_TETRIS[lc];
          const double dFac1 = disc.f[lc];
          const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                          static_cast<int>(ws->cell(i).y)))
                                   : 0;
          BoardKey k{};
          const bool fits = encodeBoardKey(afterRows, k, sr);
          const uint32_t cid = fits ? coreIndex.findFiltered(k) : INVALID_BOARD_ID;
          double *qc = ws->q(i);
          uint32_t *wc = &cellWords[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD];

          if (cid != INVALID_BOARD_ID) {
            const double *childRow = values.data() + static_cast<size_t>(cid) * vpb;
            for (int n = 0; n < NUM_PIECES; ++n) {
              for (int kb = 0; kb < K; ++kb) {
                const int o = rtValueIndex(n, kb, K);
                qc[o] = rew1 + dFac1 * childRow[o];
                wc[o] = packRtPolPly1(cid, lc, kb);
              }
            }
          } else {
            const uint32_t outW = packRtPolPly1(INVALID_BOARD_ID, lc, 0);
            for (int o = 0; o < static_cast<int>(vpb); ++o) {
              qc[o] = rew1;
              wc[o] = outW;
            }
            RawBoard25 rawAfter{};
            bool hitCache = false;
            if (fits) {
              hitCache = tb2Cache->lookup(k, tb2Entry);
            } else {
              rawAfter = encodeRawBoard25(afterRows);
              hitCache = tb2Cache->lookupRaw(rawAfter, tb2Entry);
            }
            if (!hitCache) {
              fh_detail::computeOutTb2ForBoard(
                  afterRows, K, tables, coreIndex, (statRank.tb != nullptr) ? &statRank : nullptr,
                  /*boundaryNn=*/nullptr, transProb, *tb2Scratch, tb2Entry);
              if (fits) {
                tb2Cache->store(k, tb2Entry);
              } else {
                tb2Cache->storeRaw(rawAfter, tb2Entry);
              }
            }
            uint32_t m = tb2Entry.mask;
            while (m != 0U) {
              const int o = __builtin_ctz(m);
              m &= (m - 1U);
              const int n = o / K;
              uint32_t c2 = 0U;
              int lc2 = 0;
              int k2 = 0;
              unpackOutTb2Entry(tb2Entry.packed[o], c2, lc2, k2);
              const double *row2 = values.data() + static_cast<size_t>(c2) * vpb;
              const double ev2 = fh_detail::expectedPieceValueAtBucket(row2, n, k2, K, transProb);
              const double qTb2 = rew1 + dFac1 * (REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * ev2);
              if (qTb2 > qc[o]) {
                qc[o] = qTb2;
                wc[o] = packRtPolTb2(c2, lc, static_cast<uint8_t>(lc2), k2);
              }
            }
          }
        }

        const auto &probs = transProb[static_cast<size_t>(curP)];
        const DasRtSearchResult &r = ws->result(0);
        double bestV = 0.0;
        bool anyCand = false;
        uint32_t bestWords[NUM_PIECES];
        for (int n = 0; n < NUM_PIECES; ++n) {
          bestWords[n] = packRtPolPly1(INVALID_BOARD_ID, 0, 0);
        }

        for (int i = 0; i < r.numEarlyMoves; ++i) {
          const int cl = ws->localCellOf(0, r.earlyMoves[i].cellIdx);
          const int kb = dasChargeToBucket(r.earlyMoves[i].dasAfter, K);
          const double *qc = ws->q(cl);
          const uint32_t *wc = &cellWords[static_cast<size_t>(cl) * MAX_RT_VALUES_PER_BOARD];
          double v = 0.0;
          for (int n = 0; n < NUM_PIECES; ++n) {
            v += probs[static_cast<size_t>(n)] * qc[rtValueIndex(n, kb, K)];
          }
          if (!anyCand || v > bestV) {
            bestV = v;
            anyCand = true;
            for (int n = 0; n < NUM_PIECES; ++n) {
              bestWords[n] = wc[rtValueIndex(n, kb, K)];
            }
          }
        }

        double bestPerNext[NUM_PIECES];
        uint32_t wordPerNext[NUM_PIECES];
        for (int p = 0; p < r.numAdjStates; ++p) {
          const int lo = r.adjMoveOffset[p];
          const int hi = r.adjMoveOffset[p + 1];
          if (lo >= hi) {
            continue;
          }
          for (int e = lo; e < hi; ++e) {
            const int cl = ws->localCellOf(0, r.adjEdges[e].cellIdx);
            const int kb = dasChargeToBucket(r.adjEdges[e].dasAfter, K);
            const double *qc = ws->q(cl);
            const uint32_t *wc = &cellWords[static_cast<size_t>(cl) * MAX_RT_VALUES_PER_BOARD];
            for (int n = 0; n < NUM_PIECES; ++n) {
              const int o = rtValueIndex(n, kb, K);
              if (e == lo || qc[o] > bestPerNext[n]) {
                bestPerNext[n] = qc[o];
                wordPerNext[n] = wc[o];
              }
            }
          }
          double v = 0.0;
          for (int n = 0; n < NUM_PIECES; ++n) {
            v += probs[static_cast<size_t>(n)] * bestPerNext[n];
          }
          if (!anyCand || v > bestV) {
            bestV = v;
            anyCand = true;
            for (int n = 0; n < NUM_PIECES; ++n) {
              bestWords[n] = wordPerNext[n];
            }
          }
        }

        const uint8_t cd = static_cast<uint8_t>(rtValueIndex(curP, bucket, K));
        uint32_t macActIdx = macroGraph.findActionIndex(curBid, cd);
        if (macActIdx != INVALID_BOARD_ID
            && cfg.allOutOnly
            && !macroGraph.actions[macActIdx].isAllOut()) {
          macActIdx = INVALID_BOARD_ID;
        }
        if (macActIdx != INVALID_BOARD_ID) {
          const RtMacroAction &act = macroGraph.actions[macActIdx];
          bool validAct = false;
          if (act.isEarly() && act.actionIdx < static_cast<uint16_t>(r.numEarlyMoves)) {
            const int cl = ws->localCellOf(0, r.earlyMoves[act.actionIdx].cellIdx);
            const int kb = dasChargeToBucket(r.earlyMoves[act.actionIdx].dasAfter, K);
            const double *qc = ws->q(cl);
            const uint32_t *wc = &cellWords[static_cast<size_t>(cl) * MAX_RT_VALUES_PER_BOARD];
            for (int n = 0; n < NUM_PIECES; ++n) {
              bestPerNext[n] = qc[rtValueIndex(n, kb, K)];
              wordPerNext[n] = wc[rtValueIndex(n, kb, K)];
            }
            validAct = true;
          } else if (!act.isEarly() && act.actionIdx < static_cast<uint16_t>(r.numAdjStates)) {
            const int lo = r.adjMoveOffset[act.actionIdx];
            const int hi = r.adjMoveOffset[act.actionIdx + 1];
            if (lo < hi) {
              for (int e = lo; e < hi; ++e) {
                const int cl = ws->localCellOf(0, r.adjEdges[e].cellIdx);
                const int kb = dasChargeToBucket(r.adjEdges[e].dasAfter, K);
                const double *qc = ws->q(cl);
                const uint32_t *wc = &cellWords[static_cast<size_t>(cl) * MAX_RT_VALUES_PER_BOARD];
                for (int n = 0; n < NUM_PIECES; ++n) {
                  const int o = rtValueIndex(n, kb, K);
                  if (e == lo || qc[o] > bestPerNext[n]) {
                    bestPerNext[n] = qc[o];
                    wordPerNext[n] = wc[o];
                  }
                }
              }
              validAct = true;
            }
          }
          if (validAct) {
            for (uint8_t si = 0; si < act.slotCount; ++si) {
              const uint32_t slotIdx = act.slotBegin + si;
              const RtMacroSlot &sl = macroGraph.slots[slotIdx];
              const double vMac = std::max(0.0, vMacroEp[sl.macroId] - cfg.macroMargin);
              const double qMac = REWARD_NORM_TETRIS[sl.lc1] + disc.f[sl.lc1] * vMac;
              if (qMac > bestPerNext[sl.nextP]) {
                bestPerNext[sl.nextP] = qMac;
                wordPerNext[sl.nextP] = packRtPolMacro(slotIdx);
              }
            }
            double vMacAct = 0.0;
            for (int n = 0; n < NUM_PIECES; ++n) {
              vMacAct += probs[static_cast<size_t>(n)] * bestPerNext[n];
            }
            if (!anyCand || vMacAct > bestV) {
              bestV = vMacAct;
              anyCand = true;
              for (int n = 0; n < NUM_PIECES; ++n) {
                bestWords[n] = wordPerNext[n];
              }
            }
          }
        }

        if (!anyCand) {
          break;
        }
        const int nextP = rng.sampleNextPiece(cfg.rngMode, curP);
        const uint32_t chosen = bestWords[nextP];
        const uint32_t tag = rtPolTag(chosen);
        ++steps;

        if (tag == RT_POL_TAG_PLY1) {
          const uint32_t cid = chosen & RT_POL_PLY1_CID_MASK;
          const uint8_t lc1 = static_cast<uint8_t>((chosen >> RT_POL_PLY1_LC_SHIFT) & 0x7U);
          const double r1 = discount * REWARD_NORM_TETRIS[lc1];
          totalMarg += r1;
          totalUnmarg += r1;
          discount *= disc.f[lc1];
          if (cid == RT_POL_PLY1_OUT_CID) {
            break;
          }
          curBid = cid;
          curP = nextP;
          bucket = static_cast<int>((chosen >> RT_POL_PLY1_KB_SHIFT) & 0x1U);
        } else if (tag == RT_POL_TAG_TB2) {
          const uint32_t c2 = chosen & RT_POL_TB2_CID_MASK;
          const int k2 = static_cast<int>((chosen >> RT_POL_TB2_K2_SHIFT) & 0x1U);
          const uint8_t lc1 = static_cast<uint8_t>((chosen >> RT_POL_TB2_LC1_SHIFT) & 0x7U);
          const uint8_t lc2 = static_cast<uint8_t>((chosen >> RT_POL_TB2_LC2_SHIFT) & 0x7U);
          const double r1 = discount * REWARD_NORM_TETRIS[lc1];
          totalMarg += r1;
          totalUnmarg += r1;
          discount *= disc.f[lc1];
          const double r2 = discount * REWARD_NORM_TETRIS[lc2];
          totalMarg += r2;
          totalUnmarg += r2;
          discount *= disc.f[lc2];
          ++tb2Jumps;
          curBid = c2;
          curP = rng.sampleNextPiece(cfg.rngMode, nextP);
          bucket = k2;
        } else {
          const RtMacroSlot &sl = macroGraph.slots[chosen & RT_POL_MACRO_SLOT_MASK];
          const double r1 = discount * REWARD_NORM_TETRIS[sl.lc1];
          totalMarg += r1;
          totalUnmarg += r1;
          discount *= disc.f[sl.lc1];
          // Every winning macro slot satisfied vMacroEp > cfg.macroMargin (since core q >= R(lc1)),
          // so subtracting discount * cfg.macroMargin makes E[totalMarg] == E[V_closed(0)] exact!
          totalMarg -= discount * cfg.macroMargin;
          const int n2 = rng.sampleNextPiece(cfg.rngMode, nextP);
          const size_t lIdx = (numLayers == 1U)
                                  ? 0U
                                  : static_cast<size_t>(rng.nextInt(static_cast<int>(numLayers)));
          const RtMacroEndpoint12 &ep = layers[lIdx]->at(sl.macroId, n2);
          const double rEp = discount * static_cast<double>(ep.statDiscReward);
          totalMarg += rEp;
          totalUnmarg += rEp;
          ++macJumps;
          if (!ep.isReentered()) {
            macDied = true;
            break;
          }
          discount *= discPow.factor(ep.dLines(), ep.dPieces());
          curBid = ep.reentryBoardId;
          curP = ep.reentryCurPiece();
          bucket = ep.reentryDasBucket();
        }
      }

      retMargined[static_cast<size_t>(g)] = totalMarg;
      retUnmargined[static_cast<size_t>(g)] = totalUnmarg;
      stepsVec[static_cast<size_t>(g)] = steps;
      macVec[static_cast<size_t>(g)] = macJumps;
      tb2Vec[static_cast<size_t>(g)] = tb2Jumps;
      macDiedVec[static_cast<size_t>(g)] = macDied ? 1U : 0U;
    }
  });

  double sumM = 0.0, sumU = 0.0;
  uint64_t sumSteps = 0, sumMac = 0, sumTb2 = 0, sumMacDied = 0;
  for (int g = 0; g < numGames; ++g) {
    sumM += retMargined[static_cast<size_t>(g)];
    sumU += retUnmargined[static_cast<size_t>(g)];
    sumSteps += stepsVec[static_cast<size_t>(g)];
    sumMac += macVec[static_cast<size_t>(g)];
    sumTb2 += tb2Vec[static_cast<size_t>(g)];
    sumMacDied += macDiedVec[static_cast<size_t>(g)];
  }
  const double nG = static_cast<double>(numGames);
  const double meanM = sumM / nG;
  double varAcc = 0.0;
  for (double r : retMargined) {
    varAcc += (r - meanM) * (r - meanM);
  }
  const double se = (numGames > 1) ? std::sqrt((varAcc / (nG - 1.0)) / nG) : 0.0;
  out.numGames = numGames;
  out.meanReturn = meanM;
  out.meanUnmargined = sumU / nG;
  out.stdError = se;
  out.zScore = (se > 1e-12) ? std::abs(meanM - emptyVal) / se : 0.0;
  out.meanSteps = static_cast<double>(sumSteps) / nG;
  out.meanMacroJumps = static_cast<double>(sumMac) / nG;
  out.meanTb2Jumps = static_cast<double>(sumTb2) / nG;
  out.macroDeathRate = 100.0 * static_cast<double>(sumMacDied) / nG;
  return out;
}

} // namespace das::rt_macro

#endif // DAS_TABLEBASE_RT_MACRO_SOLVER_HPP
