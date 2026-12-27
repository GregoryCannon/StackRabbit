#ifndef DAS_TABLEBASE_PROBE_FH_FRONTIER_20ROW_HPP
#define DAS_TABLEBASE_PROBE_FH_FRONTIER_20ROW_HPP

// Two-part read-only pre-solve frontier verification gate for finite-horizon SRTBS001 solves:
//   - Part A: Streams an SRFHGR02 `.graph.bin` once in parallel waves using bottom-K min-hash
//     reservoir sampling stratified by (height band x hole band) to draw unique out-of-TB
//     BoardKeys strictly disjoint from `--exclude-teacher`, then audits exact 2-ply pure-Bellman
//     reference errors `(B - V_2ply)` across specified line slices in game points.
//   - Part B: Evaluates the 1..4 member ensemble minimum and every member in a single fused pass
//     on a board-disjoint SRDIGT03 validation teacher file across 10-line decades and tiers 1..4,
//     prints the 6 canonical reference boards at aligned lines, checks the two-sided empty-board
//     ceiling unconditionally, and enforces 3-line OOD monotonicity
//     (`E[max(0, V_nn)]`: `clean_H12 > clean_H14 >= clean_H16`) on every member and ensemble min.

#include "out_of_tb_teacher_20row.hpp"
#include "solver_fh_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <queue>
#include <string>
#include <unordered_set>
#include <vector>

namespace das {

inline constexpr int FH_PROBE_HEIGHT_BANDS = 4; // <=4, 5..8, 9..12, >=13
inline constexpr int FH_PROBE_HOLE_BANDS = 3;   // 0, 1, >=2
inline constexpr int FH_PROBE_NUM_STRATA = FH_PROBE_HEIGHT_BANDS * FH_PROBE_HOLE_BANDS; // 12
inline constexpr size_t FH_PROBE_DEFAULT_KEYS = 5000U;
inline constexpr double FH_PROBE_DEFAULT_MAX_P99_OVER_PTS = 12000.0;
inline constexpr double FH_PROBE_DEFAULT_MAX_EMPTY_OVER_PTS = 1500.0;
inline constexpr double FH_OOD_INVERSION_TOL = 0.05; // ~1,800 pts in SRNNF002 (< 0.06 ens dead cap)
inline constexpr double FH_OOD_MEMBER_H14_CAP = 0.20; // ~7,200 pts in SRNNF002
inline constexpr double FH_OOD_MEMBER_H16_CAP = 0.15; // ~5,400 pts in SRNNF002
inline constexpr double FH_OOD_ENS_H14_CAP = 0.10;    // ~3,600 pts in SRNNF002
inline constexpr double FH_OOD_ENS_H16_CAP = 0.06;    // ~2,160 pts in SRNNF002

struct FhProbeBoardKeyHash {
  size_t operator()(BoardKey k) const noexcept { return static_cast<size_t>(hashBoardKeySlot(k)); }
};

inline int fhProbeStratumFromStats(int height, int holes) noexcept {
  const int hBand = (height <= 4) ? 0 : ((height <= 8) ? 1 : ((height <= 12) ? 2 : 3));
  const int holeBand = (holes <= 0) ? 0 : ((holes == 1) ? 1 : 2);
  return hBand * FH_PROBE_HOLE_BANDS + holeBand;
}

inline int fhProbeStratumForKey(BoardKey k) noexcept {
  return fhProbeStratumFromStats(boardKeyMaxHeight(k), boardKeyNumHoles(k));
}

inline int fhProbeStratumForBoard(const uint16_t rows[BOARD_ROWS]) noexcept {
  int topRow = BOARD_ROWS;
  uint32_t covered = 0U;
  int holes = 0;
  for (int r = 0; r < BOARD_ROWS; ++r) {
    const uint32_t row = static_cast<uint32_t>(rows[r] & FULL_ROW_MASK);
    if (row != 0U && topRow == BOARD_ROWS) {
      topRow = r;
    }
    holes += __builtin_popcount((~row) & covered);
    covered |= row;
  }
  return fhProbeStratumFromStats(BOARD_ROWS - topRow, holes);
}

inline uint64_t fhProbeKeyPriority(BoardKey k, uint64_t seed) noexcept {
  const uint64_t h1 = detail::splitmix64Mix(k.lo ^ (seed + 0x9E3779B97F4A7C15ULL));
  const uint64_t h2 = detail::splitmix64Mix(k.hi ^ (seed ^ 0xBF58476D1CE4E5B9ULL));
  return detail::splitmix64Mix(h1 ^ (h2 * 0x94D049BB133111EBULL));
}

namespace detail {

struct FhProbePrioKey {
  uint64_t prio = 0;
  BoardKey key{};

  bool operator<(const FhProbePrioKey &o) const noexcept {
    if (prio != o.prio) {
      return prio < o.prio;
    }
    return key < o.key;
  }
};

struct FhProbeStratumReservoir {
  size_t cap = 0;
  uint64_t cutoff = 0; // UINT64_MAX when under cap; worst prio when full; 0 when cap == 0
  std::priority_queue<FhProbePrioKey> heap; // max-heap: top() is worst (largest prio)
  std::unordered_set<BoardKey, FhProbeBoardKeyHash> seen;

  void init(size_t capacity) {
    cap = capacity;
    cutoff = (capacity > 0U) ? std::numeric_limits<uint64_t>::max() : 0ULL;
    seen.reserve(capacity * 2U + 16U);
  }

  bool maybeAccepts(uint64_t prio) const noexcept { return cap > 0U && prio <= cutoff; }

  bool contains(BoardKey key) const noexcept { return seen.find(key) != seen.end(); }

  void offer(uint64_t prio, BoardKey key) {
    if (cap == 0U || prio > cutoff) {
      return;
    }
    if (heap.size() >= cap) {
      const FhProbePrioKey &worst = heap.top();
      if (prio > worst.prio || (prio == worst.prio && !(key < worst.key))) {
        return;
      }
    }
    if (!seen.insert(key).second) {
      return;
    }
    heap.push(FhProbePrioKey{prio, key});
    if (heap.size() > cap) {
      seen.erase(heap.top().key);
      heap.pop();
    }
    if (heap.size() >= cap) {
      cutoff = heap.top().prio;
    }
  }
};

struct alignas(64) FhProbeThreadReservoirs {
  std::array<FhProbeStratumReservoir, FH_PROBE_NUM_STRATA> strata;
  FhProbeStratumReservoir globalFallback;
  uint64_t totalOutCellsScanned = 0;
  uint64_t excludedCandidateHits = 0;
  bool failed = false;
  std::string error;

  void init(size_t targetKeys) {
    const size_t baseCap = targetKeys / static_cast<size_t>(FH_PROBE_NUM_STRATA);
    const size_t remCap = targetKeys % static_cast<size_t>(FH_PROBE_NUM_STRATA);
    for (int s = 0; s < FH_PROBE_NUM_STRATA; ++s) {
      strata[static_cast<size_t>(s)].init(baseCap + (static_cast<size_t>(s) < remCap ? 1U : 0U));
    }
    globalFallback.init(targetKeys);
  }
};

struct FhProbeSliceStepInfo {
  bool active = false;
  int nextLine = 0;
  float hArr[NN_HORIZON_DIM] = {};
  double rawMaxU = 0.0;
  FhOutBoundaryScale scale{};
};

} // namespace detail

struct FhGraphReservoirSample {
  bool ok = false;
  std::string error;
  uint64_t totalOutCellsScanned = 0;
  // Count of priority-eligible candidate out-of-TB cells skipped because they matched excludeKeys.
  uint64_t excludedCandidateHits = 0;
  std::array<size_t, FH_PROBE_NUM_STRATA> stratumSelected{}; // sum == keys.size()
  std::vector<BoardKey> keys; // unique, sorted ascending; 1T == MT bit-identical
};

// Streams an SRFHGR02 `.graph.bin` file once in bounded parallel waves (evicting each batch from
// Linux page cache) and draws up to `targetKeys` unique out-of-TB BoardKeys stratified by
// (heightBand x holeBand) via deterministic bottom-K min-hash sampling. Strictly excludes any
// BoardKey present in `excludeKeys`. Output `keys` is 1T == MT bit-identical.
inline FhGraphReservoirSample sampleStratifiedOutKeysFromGraph(
    const std::string &graphPath, const TablebaseHeaderFh &tbHdr, size_t targetKeys, uint64_t seed,
    const OutOfTbBoardKeySet *excludeKeys = nullptr, int numThreads = 1) {
  FhGraphReservoirSample out{};
  if (targetKeys == 0U) {
    out.error = "targetKeys must be > 0";
    return out;
  }
#ifdef _WIN32
  (void)graphPath;
  (void)tbHdr;
  (void)seed;
  (void)excludeKeys;
  (void)numThreads;
  out.error = "SRFHGR02 streaming probe is unsupported on Windows";
  return out;
#else
  const int fd = ::open(graphPath.c_str(), O_RDONLY);
  if (fd < 0) {
    out.error =
        "Failed opening SRFHGR02 graph '" + graphPath + "': " + fh_detail::errnoMessage(errno);
    return out;
  }
  struct FdCloser {
    int fd = -1;
    ~FdCloser() {
      if (fd >= 0) {
        ::close(fd);
      }
    }
  } closer{fd};

  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(FhGraphHeader))) {
    out.error = "Failed stating SRFHGR02 graph or file smaller than header: " + graphPath;
    return out;
  }
  const uint64_t fileSize = static_cast<uint64_t>(st.st_size);
  FhGraphHeader hdr{};
  if (!fh_detail::readAllAt(fd, &hdr, sizeof(hdr), 0, &out.error)) {
    return out;
  }
  if (std::memcmp(hdr.magic, FH_GEOM_GRAPH_MAGIC, sizeof(FH_GEOM_GRAPH_MAGIC)) != 0
      || (hdr.graphFlags & FH_GRAPH_FLAG_OUT_KEYS) == 0U) {
    out.error = "Graph file is not boundary-agnostic SRFHGR02: " + graphPath;
    return out;
  }
  if (hdr.numBoards == 0ULL || hdr.numBoards >= static_cast<uint64_t>(INVALID_BOARD_ID)) {
    out.error = "SRFHGR02 graph has invalid numBoards: " + graphPath;
    return out;
  }
  if (hdr.levelBand != tbHdr.levelBand
      || hdr.numDasBuckets != tbHdr.numDasBuckets
      || !moveSearchHeaderRulesMatch(hdr, tbHdr)) {
    out.error = "SRFHGR02 graph metadata (level/K/move rules) does not match --tb";
    return out;
  }
  const uint64_t dirBytes = static_cast<uint64_t>(hdr.numBatches) * sizeof(FhGraphBatchMeta);
  if (hdr.batchDirOffset < sizeof(FhGraphHeader)
      || !detail::rangeFitsInFile(hdr.batchDirOffset, dirBytes, fileSize)) {
    out.error = "SRFHGR02 batch directory out of bounds: " + graphPath;
    return out;
  }
  std::vector<FhGraphBatchMeta> dir(hdr.numBatches);
  if (dirBytes > 0U
      && !fh_detail::readAllAt(fd, dir.data(), static_cast<size_t>(dirBytes), hdr.batchDirOffset,
                               &out.error)) {
    return out;
  }
  for (const auto &bm : dir) {
    if (bm.byteOffset < sizeof(FhGraphHeader)
        || !detail::rangeFitsInFile(bm.byteOffset, bm.byteSize, fileSize)) {
      out.error = "SRFHGR02 batch offset/size out of file bounds";
      return out;
    }
  }
#ifdef F_NOCACHE
  if (hdr.numBoards >= FH_NOCACHE_MIN_BOARDS) {
    ::fcntl(fd, F_NOCACHE, 1);
  }
#endif
#if defined(__linux__) && defined(POSIX_FADV_SEQUENTIAL)
  ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

  const int K = static_cast<int>(hdr.numDasBuckets);
  const uint32_t numBoardsU32 = static_cast<uint32_t>(hdr.numBoards);
  const bool evictReads = (hdr.numBoards >= FH_NOCACHE_MIN_BOARDS);
  static constexpr const char *TAG = "SRFHGR02 probe";

  const int threads =
      std::max(1, std::min({numThreads, 8, std::max(1, static_cast<int>(dir.size()))}));
  const size_t waveMaxBatches = static_cast<size_t>(threads);
  std::vector<std::vector<uint8_t>> waveBufs(waveMaxBatches);
  std::vector<uint32_t> waveNumBoards(waveMaxBatches, 0U);

  std::vector<detail::FhProbeThreadReservoirs> threadRes(static_cast<size_t>(threads));
  for (auto &tr : threadRes) {
    tr.init(targetKeys);
  }

  auto scanBatch = [&](detail::FhProbeThreadReservoirs &tr, const std::vector<uint8_t> &batchBuf,
                       uint32_t batchBoards) {
    const uint8_t *ptr = batchBuf.data();
    const uint8_t *const end = batchBuf.data() + batchBuf.size();
    uint16_t rows[BOARD_ROWS];
    for (uint32_t b = 0; b < batchBoards; ++b) {
      uint32_t boardId = 0;
      if (!fh_detail::readPod(ptr, end, boardId) || boardId >= numBoardsU32) {
        tr.failed = true;
        tr.error = "Truncated or out-of-range boardId in SRFHGR02 probe";
        return;
      }
      for (int c = 0; c < NUM_PIECES; ++c) {
        int numCells = 0;
        bool wideEdges = false;
        if (!fh_detail::readAndValidatePieceHeader(ptr, end, K, TAG, numCells, wideEdges,
                                                   &tr.error)) {
          tr.failed = true;
          return;
        }
        if (numCells == 0) {
          continue;
        }
        for (int i = 0; i < numCells; ++i) {
          uint32_t cid = INVALID_BOARD_ID;
          int lc = 0;
          bool hasOut = false;
          bool hasTb2 = false;
          if (!fh_detail::readAndValidateCellHeader(ptr, end, numBoardsU32, /*allowTb2=*/false,
                                                    /*allowInTbWithOut=*/false, TAG, cid, lc,
                                                    hasOut, hasTb2, &tr.error)) {
            tr.failed = true;
            return;
          }
          if (hasOut) {
            BoardKey afterKey{};
            if (!fh_detail::readPod(ptr, end, afterKey) || (afterKey.lo >> 62) != 0ULL) {
              tr.failed = true;
              tr.error = "Truncated or invalid afterKey in SRFHGR02 probe";
              return;
            }
            ++tr.totalOutCellsScanned;
            const uint64_t prio = fhProbeKeyPriority(afterKey, seed);
            const int sIdx = fhProbeStratumForKey(afterKey);
            auto &sr = tr.strata[static_cast<size_t>(sIdx)];
            const bool wantS = sr.maybeAccepts(prio);
            const bool wantG = tr.globalFallback.maybeAccepts(prio);
            if (!wantS && !wantG) {
              continue;
            }
            const bool needS = wantS && !sr.contains(afterKey);
            const bool needG = wantG && !tr.globalFallback.contains(afterKey);
            if (!needS && !needG) {
              continue;
            }
            if (!decodeAndValidateBoardKey(afterKey, rows)) {
              tr.failed = true;
              tr.error = "Invalid afterKey payload in SRFHGR02 probe";
              return;
            }
            if (excludeKeys != nullptr && excludeKeys->containsRows(rows)) {
              ++tr.excludedCandidateHits;
              continue;
            }
            if (needS) {
              sr.offer(prio, afterKey);
            }
            if (needG) {
              tr.globalFallback.offer(prio, afterKey);
            }
          }
        }
        if (!fh_detail::skipPieceBuckets(ptr, end, K, wideEdges, TAG, &tr.error)) {
          tr.failed = true;
          return;
        }
      }
    }
    if (ptr != end) {
      tr.failed = true;
      tr.error = "Trailing unread bytes in SRFHGR02 batch during probe";
    }
  };

  detail::PersistentWorkerPool pool(threads);
  for (size_t wStart = 0; wStart < dir.size(); wStart += waveMaxBatches) {
    const size_t wCount = std::min(waveMaxBatches, dir.size() - wStart);
    for (size_t wi = 0; wi < wCount; ++wi) {
      const FhGraphBatchMeta &bm = dir[wStart + wi];
      waveBufs[wi].resize(bm.byteSize);
      waveNumBoards[wi] = bm.numBoards;
      if (bm.byteSize > 0U
          && !fh_detail::readAllAt(fd, waveBufs[wi].data(), bm.byteSize, bm.byteOffset,
                                   &out.error)) {
        return out;
      }
      if (evictReads && bm.byteSize > 0U) {
        fh_detail::adviseFdDontNeedRange(fd, bm.byteOffset, bm.byteSize);
      }
    }
    if (threads == 1 || wCount == 1U) {
      for (size_t wi = 0; wi < wCount; ++wi) {
        scanBatch(threadRes[0], waveBufs[wi], waveNumBoards[wi]);
        if (threadRes[0].failed) {
          out.error = threadRes[0].error;
          return out;
        }
      }
    } else {
      std::atomic<size_t> nextBatch{0};
      pool.run([&](int tid) {
        auto &tr = threadRes[static_cast<size_t>(tid)];
        while (!tr.failed) {
          const size_t wi = nextBatch.fetch_add(1U, std::memory_order_relaxed);
          if (wi >= wCount) {
            break;
          }
          scanBatch(tr, waveBufs[wi], waveNumBoards[wi]);
        }
      });
      for (const auto &tr : threadRes) {
        if (tr.failed) {
          out.error = tr.error;
          return out;
        }
      }
    }
  }

  // Merge per-thread bottom-K reservoirs (associative & commutative -> 1T == MT bit-identical).
  detail::FhProbeThreadReservoirs merged;
  merged.init(targetKeys);
  for (auto &tr : threadRes) {
    out.totalOutCellsScanned += tr.totalOutCellsScanned;
    out.excludedCandidateHits += tr.excludedCandidateHits;
    for (int s = 0; s < FH_PROBE_NUM_STRATA; ++s) {
      auto &src = tr.strata[static_cast<size_t>(s)];
      auto &dst = merged.strata[static_cast<size_t>(s)];
      while (!src.heap.empty()) {
        const auto pk = src.heap.top();
        src.heap.pop();
        dst.offer(pk.prio, pk.key);
      }
    }
    while (!tr.globalFallback.heap.empty()) {
      const auto pk = tr.globalFallback.heap.top();
      tr.globalFallback.heap.pop();
      merged.globalFallback.offer(pk.prio, pk.key);
    }
  }

  std::unordered_set<BoardKey, FhProbeBoardKeyHash> picked;
  picked.reserve(targetKeys * 2U + 16U);
  out.keys.reserve(targetKeys);
  for (int s = 0; s < FH_PROBE_NUM_STRATA; ++s) {
    auto &sr = merged.strata[static_cast<size_t>(s)];
    while (!sr.heap.empty()) {
      const BoardKey k = sr.heap.top().key;
      sr.heap.pop();
      if (picked.insert(k).second) {
        out.keys.push_back(k);
        ++out.stratumSelected[static_cast<size_t>(s)];
      }
    }
  }
  if (out.keys.size() < targetKeys) {
    std::vector<detail::FhProbePrioKey> extras;
    extras.reserve(merged.globalFallback.heap.size());
    while (!merged.globalFallback.heap.empty()) {
      extras.push_back(merged.globalFallback.heap.top());
      merged.globalFallback.heap.pop();
    }
    std::sort(extras.begin(), extras.end());
    for (const auto &pk : extras) {
      if (out.keys.size() >= targetKeys) {
        break;
      }
      if (picked.insert(pk.key).second) {
        out.keys.push_back(pk.key);
        ++out.stratumSelected[static_cast<size_t>(fhProbeStratumForKey(pk.key))];
      }
    }
  }
  std::sort(out.keys.begin(), out.keys.end());
  out.ok = true;
  return out;
#endif
}

// Evaluates exact solver-identical quantized boundary values B(rows, n, k, L) in raw game points
// matching `solve_fh_20row --boundary-bands=0`.
template <typename FhTbType>
inline void evalFhFrontierBoundaryRowPts(const FhBoundaryEnsemble &ensemble, const FhTbType &fhTb,
                                         const uint16_t rows[BOARD_ROWS], int lineCount,
                                         double margin,
                                         double outPts[MAX_RT_VALUES_PER_BOARD]) noexcept {
  const int K = fhTb.numDasBuckets();
  const int vpb = NUM_PIECES * K;
  const int terminalLines = fhTb.terminalLines();
  if (lineCount < 0 || lineCount >= terminalLines || ensemble.empty()) {
    for (int o = 0; o < vpb; ++o) {
      outPts[o] = 0.0;
    }
    return;
  }
  const double tMax = fhTheoreticalMaxScore(lineCount, terminalLines, 0.0);
  float hArr[1][NN_HORIZON_DIM] = {};
  fillFhHorizonFeaturesWithTheoMax(lineCount, terminalLines, tMax, hArr[0]);
  const double rawMaxU = tMax / FH_POINT_UNIT;
  uint8_t q8[MAX_RT_VALUES_PER_BOARD] = {};
  evalFhEnsembleMultiHorizonQuant8(ensemble, rows, K, margin, hArr, &rawMaxU, 1, q8);
  if (ensemble.isFhRawPoints()) {
    const FhOutBoundaryScale os =
        fhComputeFixedFhRawBoundaryScale(lineCount, lineCount, terminalLines, margin);
    for (int o = 0; o < vpb; ++o) {
      outPts[o] = std::min(os.capPts, static_cast<double>(q8[o]) * os.scalePts);
    }
  } else {
    const double emptyL = fhTb.emptyBoardValueAt(lineCount);
    const FhOutBoundaryScale os =
        fhComputeFixedFhBoundaryScale(lineCount, terminalLines, emptyL, margin);
    for (int o = 0; o < vpb; ++o) {
      outPts[o] = std::min(os.capPts, unpackFhOut8(q8[o]) * os.scalePts);
    }
  }
}

// Expected full-DAS quantized boundary value E[B_ens(board, full, L)] in game points.
template <typename FhTbType>
inline double evalFhFrontierExpectedFullDasPts(const FhBoundaryEnsemble &ensemble,
                                               const FhTbType &fhTb,
                                               const uint16_t rows[BOARD_ROWS], int lineCount,
                                               double margin) noexcept {
  const int K = fhTb.numDasBuckets();
  double ptsRow[MAX_RT_VALUES_PER_BOARD] = {};
  evalFhFrontierBoundaryRowPts(ensemble, fhTb, rows, lineCount, margin, ptsRow);
  double ev = 0.0;
  for (int c = 0; c < NUM_PIECES; ++c) {
    ev += openingPieceProb(fhTb.rngMode(), c) * ptsRow[rtValueIndex(c, K - 1, K)];
  }
  return ev;
}

// Raw unclamped expected full-DAS boundary value E[max(0, V_ens(board, full, L) - margin)] in game
// points. Propagates NaN/Inf without clamping so ceiling checks catch corrupted or runaway nets.
template <typename FhTbType>
inline double evalFhRawUnclampedExpectedFullDasPts(const FhBoundaryEnsemble &ensemble,
                                                   const FhTbType &fhTb,
                                                   const uint16_t rows[BOARD_ROWS], int lineCount,
                                                   double margin) noexcept {
  const int K = fhTb.numDasBuckets();
  const int terminalLines = fhTb.terminalLines();
  if (ensemble.empty() || !std::isfinite(margin) || margin < 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (lineCount >= terminalLines) {
    return 0.0;
  }
  const double unitScale =
      ensemble.isFhRawPoints()
          ? FH_POINT_UNIT
          : (fhTb.hasLineCount(lineCount) ? fhTb.emptyBoardValueAt(lineCount)
                                          : std::numeric_limits<double>::quiet_NaN());
  if (!std::isfinite(unitScale) || !(unitScale > 0.0)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  float h[NN_HORIZON_DIM] = {};
  fillFhHorizonFeatures(lineCount, terminalLines, h);
  float rawRow[MAX_RT_VALUES_PER_BOARD];
  evalEnsembleRtRowMin(ensemble, rows, K, rawRow, h);
  double ev = 0.0;
  for (int c = 0; c < NUM_PIECES; ++c) {
    const float v = rawRow[rtValueIndex(c, K - 1, K)];
    if (!std::isfinite(v)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const double adj = std::max(0.0, static_cast<double>(v) - margin);
    ev += openingPieceProb(fhTb.rngMode(), c) * adj * unitScale;
  }
  return ev;
}

struct FhCeilingCheckRow {
  int lineCount = 0;
  double rawBoundaryEmptyPts = 0.0;
  double quantBoundaryEmptyPts = 0.0;
  double tbEmptyPts = 0.0;
  double theoMaxPts = 0.0;
  bool passed = false;
};

struct FhCeilingGateResult {
  bool allPassed = true;
  std::vector<FhCeilingCheckRow> rows;
};

// Two-sided unconditional empty-board ceiling check across `lines`: verifies raw unclamped
// E[max(0, V_ens(0, full, L) - margin)] is finite, <= theoretical max, and <= TB0 +
// maxEmptyOverPts.
template <typename FhTbType>
inline FhCeilingGateResult
checkFhEmptyBoardCeiling(const FhBoundaryEnsemble &ensemble, const FhTbType &fhTb,
                         const std::vector<int> &lines, double margin, double maxEmptyOverPts) {
  FhCeilingGateResult res{};
  if (ensemble.empty()
      || !fhTb.isLoaded()
      || lines.empty()
      || !std::isfinite(margin)
      || margin < 0.0
      || !std::isfinite(maxEmptyOverPts)
      || maxEmptyOverPts < 0.0) {
    res.allPassed = false;
    return res;
  }
  const int terminalLines = fhTb.terminalLines();
  const uint16_t emptyRows[BOARD_ROWS] = {};
  res.rows.reserve(lines.size());
  for (int l : lines) {
    FhCeilingCheckRow r{};
    r.lineCount = l;
    r.tbEmptyPts =
        fhTb.hasLineCount(l) ? fhTb.emptyBoardValueAt(l) : std::numeric_limits<double>::quiet_NaN();
    r.theoMaxPts = fhTheoreticalMaxScore(l, terminalLines, 0.0);
    r.rawBoundaryEmptyPts =
        evalFhRawUnclampedExpectedFullDasPts(ensemble, fhTb, emptyRows, l, margin);
    r.quantBoundaryEmptyPts =
        fhTb.hasLineCount(l)
            ? evalFhFrontierExpectedFullDasPts(ensemble, fhTb, emptyRows, l, margin)
            : std::numeric_limits<double>::quiet_NaN();
    const bool finiteOk = std::isfinite(r.rawBoundaryEmptyPts)
                          && std::isfinite(r.tbEmptyPts)
                          && r.tbEmptyPts > 0.0
                          && std::isfinite(r.theoMaxPts);
    r.passed = finiteOk
               && (r.rawBoundaryEmptyPts <= r.theoMaxPts + 1e-2)
               && (r.rawBoundaryEmptyPts <= r.tbEmptyPts + maxEmptyOverPts + 1e-2);
    if (!r.passed) {
      res.allPassed = false;
    }
    res.rows.push_back(r);
  }
  return res;
}

struct FhErrorQuantiles {
  size_t count = 0;
  double bias = 0.0; // mean(B - V_2ply) in game points
  double mae = 0.0;
  double p50 = 0.0;
  double p90 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double maxOver = 0.0;
  double minUnder = 0.0;
  bool anyNonFinite = false;
};

inline FhErrorQuantiles summarizeSignedErrors(std::vector<double> &errs) {
  FhErrorQuantiles q{};
  q.count = errs.size();
  if (errs.empty()) {
    return q;
  }
  double sum = 0.0;
  double absSum = 0.0;
  for (double e : errs) {
    if (!std::isfinite(e)) {
      q.anyNonFinite = true;
      continue;
    }
    sum += e;
    absSum += std::abs(e);
  }
  if (q.anyNonFinite) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    q.bias = q.mae = q.p50 = q.p90 = q.p95 = q.p99 = q.maxOver = q.minUnder = nan;
    return q;
  }
  std::sort(errs.begin(), errs.end());
  const double n = static_cast<double>(errs.size());
  q.bias = sum / n;
  q.mae = absSum / n;
  auto atPct = [&](double p) -> double {
    const size_t idx =
        std::min(errs.size() - 1U,
                 static_cast<size_t>(std::floor(p * static_cast<double>(errs.size() - 1U))));
    return errs[idx];
  };
  q.p50 = atPct(0.50);
  q.p90 = atPct(0.90);
  q.p95 = atPct(0.95);
  q.p99 = atPct(0.99);
  q.minUnder = errs.front();
  q.maxOver = errs.back();
  return q;
}

struct FhSliceFrontierAudit {
  int lineCount = 0;
  double boundaryEmptyPts = 0.0;      // raw unclamped E[max(0, V_ens(0) - margin)]
  double quantBoundaryEmptyPts = 0.0; // solver-quantized E[B_ens(0)]
  double tbEmptyPts = 0.0;
  double theoMaxPts = 0.0;
  FhErrorQuantiles stats{};
};

struct FhPartAAuditResult {
  bool ok = false;
  std::string error;
  std::vector<FhSliceFrontierAudit> slices;
  FhErrorQuantiles pooled{};
  bool ceilingPassed = true;
  bool tailPassed = true;
};

// Part A: Evaluates exact 2-ply pure-Bellman reference errors `B(bk, c, k, L) - V_2ply(bk, c, k,
// L)` across `sampledKeys` and `auditSlices` in raw game points (1T == MT bit-identical).
template <typename FhTbType>
inline FhPartAAuditResult
auditFhFrontier2PlyBellman(const std::vector<BoardKey> &sampledKeys, const FhTbType &fhTb,
                           const FhBoundaryEnsemble &ensemble, const DasRtMoveTables &tables,
                           const std::vector<int> &auditSlices, double margin, double maxP99OverPts,
                           int numThreads,
                           double maxEmptyOverPts = FH_PROBE_DEFAULT_MAX_EMPTY_OVER_PTS) {
  FhPartAAuditResult res{};
  if (!fhTb.isLoaded() || sampledKeys.empty() || auditSlices.empty()) {
    res.error =
        "auditFhFrontier2PlyBellman requires loaded TB, non-empty keys, and non-empty slices";
    return res;
  }
  if (!std::isfinite(margin) || margin < 0.0) {
    res.error = "auditFhFrontier2PlyBellman requires finite margin >= 0";
    return res;
  }
  if (!std::isfinite(maxP99OverPts) || !(maxP99OverPts > 0.0)) {
    res.error = "auditFhFrontier2PlyBellman requires finite maxP99OverPts > 0";
    return res;
  }
  if (!std::isfinite(maxEmptyOverPts) || maxEmptyOverPts < 0.0) {
    res.error = "auditFhFrontier2PlyBellman requires finite maxEmptyOverPts >= 0";
    return res;
  }
  if (fhTb.maxLines() != fhTb.terminalLines() - 1) {
    res.error = "auditFhFrontier2PlyBellman requires TB maxLines == terminalLines - 1";
    return res;
  }
  const int K = fhTb.numDasBuckets();
  const int vpb = NUM_PIECES * K;
  const int terminalLines = fhTb.terminalLines();
  const RngMode rngMode = fhTb.rngMode();
  FhBoundaryEnsemble validatedEns{};
  if (ensemble.empty()
      || !validateFhBoundaryEnsemble(ensemble.nets.data(), ensemble.count, fhTb.levelBand(), K,
                                     rngMode, validatedEns, &res.error)
      || !validatedEns.isFiniteHorizon()) {
    if (res.error.empty()) {
      res.error = "Finite-horizon boundary ensemble required for Part A audit";
    }
    return res;
  }
  for (int l : auditSlices) {
    if (!fhTb.hasLineCount(l) || l < fhTb.minLines() || l > fhTb.maxLines()) {
      res.error = "Audit slice L=" + std::to_string(l) + " is outside --tb range";
      return res;
    }
  }
  if (validatedEns.isHorizonNormalized()) {
    for (int l = fhTb.minLines(); l <= fhTb.maxLines(); ++l) {
      const double ev = fhTb.hasLineCount(l) ? fhTb.emptyBoardValueAt(l) : MISSING_BOARD_VALUE;
      if (!(ev > 0.0) || !std::isfinite(ev)) {
        res.error = "SRNNF001 requires positive finite emptyBoardValue at L=" + std::to_string(l);
        return res;
      }
    }
  }

  const auto transProb = detail::buildTransitionProbMatrix(rngMode);
  const int threads = std::max(1, std::min(numThreads, static_cast<int>(sampledKeys.size())));
  detail::PersistentWorkerPool pool(threads);
  std::vector<std::unique_ptr<RtDecisionWorkspace>> workspaces(static_cast<size_t>(threads));
  std::vector<std::unique_ptr<FhEnsembleBatchScratch>> batchScratches(static_cast<size_t>(threads));
  for (int t = 0; t < threads; ++t) {
    workspaces[static_cast<size_t>(t)] = std::make_unique<RtDecisionWorkspace>();
    batchScratches[static_cast<size_t>(t)] = std::make_unique<FhEnsembleBatchScratch>();
  }

  int startDas[MAX_DAS_BUCKETS];
  for (int k = 0; k < K; ++k) {
    startDas[k] = dasBucketRepresentativeCharge(k, K);
  }

  const bool isRawPts = validatedEns.isFhRawPoints();
  std::vector<double> pooledErrs;
  pooledErrs.reserve(sampledKeys.size() * auditSlices.size() * static_cast<size_t>(vpb));
  std::vector<double> sliceErrs;
  sliceErrs.reserve(sampledKeys.size() * static_cast<size_t>(vpb));

  // Per-key fixed-stride error buffer with separate validity mask so genuine NaNs are preserved.
  std::vector<double> sliceErrBuf(sampledKeys.size() * static_cast<size_t>(vpb), 0.0);
  std::vector<uint8_t> sliceValidBuf(sampledKeys.size() * static_cast<size_t>(vpb), 0U);

  const auto ceilRes =
      checkFhEmptyBoardCeiling(validatedEns, fhTb, auditSlices, margin, maxEmptyOverPts);
  res.ceilingPassed = ceilRes.allPassed;

  res.slices.reserve(auditSlices.size());
  for (size_t si = 0; si < auditSlices.size(); ++si) {
    const int curL = auditSlices[si];
    fhTb.adviseLineRangeWillNeed(curL, std::min(fhTb.maxLines(), curL + 4));
    std::fill(sliceValidBuf.begin(), sliceValidBuf.end(), 0U);

    // Precompute exact horizon features, quantization ceilings, and unpack scales for lc = 0..4.
    std::array<detail::FhProbeSliceStepInfo, 5> stepInfo{};
    std::array<double, 5> rewByLc{};
    for (int lc = 0; lc <= 4; ++lc) {
      rewByLc[static_cast<size_t>(lc)] = fhRewardAtLines18Start(curL, lc);
      const int nl = curL + lc;
      if (nl < terminalLines) {
        auto &info = stepInfo[static_cast<size_t>(lc)];
        info.active = true;
        info.nextLine = nl;
        const double tMax = fhTheoreticalMaxScore(nl, terminalLines, 0.0);
        fillFhHorizonFeaturesWithTheoMax(nl, terminalLines, tMax, info.hArr);
        info.rawMaxU = tMax / FH_POINT_UNIT;
        if (isRawPts) {
          info.scale = fhComputeFixedFhRawBoundaryScale(nl, nl, terminalLines, margin);
        } else {
          info.scale =
              fhComputeFixedFhBoundaryScale(nl, terminalLines, fhTb.emptyBoardValueAt(nl), margin);
        }
      }
    }

    // Dynamic chunking eliminates straggler skew on BoardKey-sorted keys while preserving 1T == MT.
    std::atomic<size_t> nextKey{0};
    constexpr size_t kChunk = 16U;
    pool.run([&](int tid) {
      RtDecisionWorkspace &ws = *workspaces[static_cast<size_t>(tid)];
      FhEnsembleBatchScratch &bs = *batchScratches[static_cast<size_t>(tid)];
      uint16_t rows[BOARD_ROWS];
      uint16_t afterRows[BOARD_ROWS];
      double bPredPts[MAX_RT_VALUES_PER_BOARD];
      float tbRow[MAX_RT_VALUES_PER_BOARD];
      uint8_t rootQ8[MAX_RT_VALUES_PER_BOARD];

      // Per-lc out-of-TB child batch buffers for 16-board L1d register-blocked NNUE evaluation.
      struct PendingOutCell {
        int cellIdx = 0;
        std::array<uint16_t, BOARD_ROWS> rows{};
      };
      std::array<std::vector<PendingOutCell>, 5> pendingByLc;
      for (int lc = 0; lc <= 4; ++lc) {
        pendingByLc[static_cast<size_t>(lc)].reserve(static_cast<size_t>(DAS_MAX_LOCK_MOVES));
      }
      uint16_t batchRows[NN_EVAL_MAX_BATCH][BOARD_ROWS];
      uint8_t batchQ8[NN_EVAL_MAX_BATCH * MAX_RT_VALUES_PER_BOARD];

      const auto &rootStep = stepInfo[0];
      float rootHArr[1][NN_HORIZON_DIM];
      std::memcpy(rootHArr[0], rootStep.hArr, sizeof(rootHArr[0]));

      while (true) {
        const size_t lo = nextKey.fetch_add(kChunk, std::memory_order_relaxed);
        if (lo >= sampledKeys.size()) {
          break;
        }
        const size_t hi = std::min(sampledKeys.size(), lo + kChunk);
        for (size_t ki = lo; ki < hi; ++ki) {
          decodeBoardKey(sampledKeys[ki], rows);
          const uint8_t spawnMask = computeSpawnClearMask20(rows);
          if (spawnMask == 0U) {
            continue;
          }
          evalFhEnsembleMultiHorizonQuant8(validatedEns, rows, K, margin, rootHArr,
                                           &rootStep.rawMaxU, 1, rootQ8);
          for (int o = 0; o < vpb; ++o) {
            const double rawPts = isRawPts
                                      ? (static_cast<double>(rootQ8[o]) * rootStep.scale.scalePts)
                                      : (unpackFhOut8(rootQ8[o]) * rootStep.scale.scalePts);
            bPredPts[o] = std::min(rootStep.scale.capPts, rawPts);
          }

          const Board20 board = Board20::fromRows(rows);
          double *errDst = &sliceErrBuf[ki * static_cast<size_t>(vpb)];
          uint8_t *valDst = &sliceValidBuf[ki * static_cast<size_t>(vpb)];

          for (int c = 0; c < NUM_PIECES; ++c) {
            if (((spawnMask >> c) & 1U) == 0U) {
              continue;
            }
            ws.search(tables, board, c, startDas, K, /*forceZeroRt=*/false);
            const int nCells = ws.numCells();
            for (int lc = 0; lc <= 4; ++lc) {
              pendingByLc[static_cast<size_t>(lc)].clear();
            }
            for (int i = 0; i < nCells; ++i) {
              const uint8_t lc = ws.computeAfterRows(board, c, i, afterRows);
              const double rew = rewByLc[static_cast<size_t>(lc)];
              const int nl = curL + static_cast<int>(lc);
              double *qc = ws.q(i);
              if (nl >= terminalLines) {
                for (int o = 0; o < vpb; ++o) {
                  qc[o] = rew;
                }
                continue;
              }
              const int sr = (lc == 0)
                                 ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                        static_cast<int>(ws.cell(i).y)))
                                 : 0;
              BoardKey ak{};
              if (!encodeBoardKey(afterRows, ak, sr)) {
                for (int o = 0; o < vpb; ++o) {
                  qc[o] = rew;
                }
              } else if (fhTb.lookupSlice(nl, ak, tbRow)) {
                for (int o = 0; o < vpb; ++o) {
                  qc[o] = rew + std::max(0.0, static_cast<double>(tbRow[o]));
                }
              } else {
                PendingOutCell pc{};
                pc.cellIdx = i;
                std::memcpy(pc.rows.data(), afterRows, sizeof(afterRows));
                pendingByLc[static_cast<size_t>(lc)].push_back(pc);
              }
            }

            // Evaluate queued out-of-TB children per lc in 16-board L1d-blocked batches (bit-exact
            // to single-board evalFhEnsembleMultiHorizonQuant8).
            for (int lc = 0; lc <= 4; ++lc) {
              const auto &pend = pendingByLc[static_cast<size_t>(lc)];
              if (pend.empty()) {
                continue;
              }
              const auto &st = stepInfo[static_cast<size_t>(lc)];
              const double rew = rewByLc[static_cast<size_t>(lc)];
              float lcHArr[1][NN_HORIZON_DIM];
              std::memcpy(lcHArr[0], st.hArr, sizeof(lcHArr[0]));
              size_t off = 0;
              while (off < pend.size()) {
                const int cnt = static_cast<int>(
                    std::min(static_cast<size_t>(NN_EVAL_MAX_BATCH), pend.size() - off));
                for (int bi = 0; bi < cnt; ++bi) {
                  std::memcpy(batchRows[bi], pend[off + static_cast<size_t>(bi)].rows.data(),
                              sizeof(batchRows[bi]));
                }
                evalFhEnsembleBatchMultiHorizonQuant8(validatedEns, batchRows, cnt, K, margin,
                                                      lcHArr, &st.rawMaxU, 1, batchQ8, &bs);
                for (int bi = 0; bi < cnt; ++bi) {
                  double *qc = ws.q(pend[off + static_cast<size_t>(bi)].cellIdx);
                  const uint8_t *qRow =
                      batchQ8 + static_cast<size_t>(bi) * static_cast<size_t>(vpb);
                  for (int o = 0; o < vpb; ++o) {
                    const double rawPts = isRawPts
                                              ? (static_cast<double>(qRow[o]) * st.scale.scalePts)
                                              : (unpackFhOut8(qRow[o]) * st.scale.scalePts);
                    qc[o] = rew + std::min(st.scale.capPts, rawPts);
                  }
                }
                off += static_cast<size_t>(cnt);
              }
            }

            for (int k = 0; k < K; ++k) {
              const RtDecisionWorkspace::Choice ch =
                  ws.chooseAction(k, K, transProb[static_cast<size_t>(c)]);
              const double v2Ply = ch.any ? std::max(0.0, ch.value) : 0.0;
              const int o = rtValueIndex(c, k, K);
              errDst[o] = bPredPts[o] - v2Ply;
              valDst[o] = 1U;
            }
          }
        }
      }
    });

    sliceErrs.clear();
    for (size_t idx = 0; idx < sliceValidBuf.size(); ++idx) {
      if (sliceValidBuf[idx] != 0U) {
        sliceErrs.push_back(sliceErrBuf[idx]);
        pooledErrs.push_back(sliceErrBuf[idx]);
      }
    }

    const auto &cr = ceilRes.rows[si];
    FhSliceFrontierAudit sa{};
    sa.lineCount = curL;
    sa.boundaryEmptyPts = cr.rawBoundaryEmptyPts;
    sa.quantBoundaryEmptyPts = cr.quantBoundaryEmptyPts;
    sa.tbEmptyPts = cr.tbEmptyPts;
    sa.theoMaxPts = cr.theoMaxPts;
    sa.stats = summarizeSignedErrors(sliceErrs);
    if (sa.stats.count == 0U || sa.stats.anyNonFinite || sa.stats.p99 > maxP99OverPts) {
      res.tailPassed = false;
    }
    res.slices.push_back(sa);

    if (si + 1U < auditSlices.size()) {
      int nextMinSlice = auditSlices[si + 1U];
      for (size_t sj = si + 2U; sj < auditSlices.size(); ++sj) {
        nextMinSlice = std::min(nextMinSlice, auditSlices[sj]);
      }
      if (nextMinSlice > curL) {
        fhTb.adviseSlicesDontNeedBefore(curL, nextMinSlice);
      }
    } else {
      fhTb.adviseLineRangeDontNeed(curL, std::min(fhTb.maxLines(), curL + 4));
    }
  }

  res.pooled = summarizeSignedErrors(pooledErrs);
  if (res.pooled.count == 0U || res.pooled.anyNonFinite || res.pooled.p99 > maxP99OverPts) {
    res.tailPassed = false;
  }
  res.ok = true;
  return res;
}

struct FhValDecadeTierReport {
  OutOfTbValMetrics all{};
  OutOfTbValMetrics tier[OUT_OF_TB_MAX_TIER + 1]{}; // 1..4
  std::vector<int> bandLoLines;
  std::vector<int> bandHiLines;
  std::vector<OutOfTbValMetrics> bandMetrics;
  bool anyNonFinite = false;
};

struct FhValEnsembleReport {
  FhValDecadeTierReport ensembleMin{};
  std::vector<FhValDecadeTierReport> members;
  bool anyNonFinite = false;
};

// Single-pass fused evaluator computing both ensemble-min and every member's game-point metrics
// across ALL, 10-line decades, and crisis tiers 1..4 with 1x feature extraction and 1x worker pool.
template <typename FhTbType>
inline FhValEnsembleReport
evaluateFhValTeacherEnsembleAndMembers(const FhBoundaryEnsemble &ensemble, const FhTbType &fhTb,
                                       const std::vector<LabeledDecision20> &valData,
                                       const std::vector<uint8_t> &valTiers, int numThreads = 1) {
  FhValEnsembleReport out{};
  if (ensemble.empty()
      || ensemble.count > FH_MAX_BOUNDARY_ENSEMBLE
      || !ensemble.isFiniteHorizon()
      || valData.empty()
      || valData.size() != valTiers.size()) {
    return out;
  }
  const int M = ensemble.count;
  const int minL = fhTb.minLines();
  const int maxL = fhTb.maxLines();
  const int totalSlices = std::max(1, maxL - minL + 1);
  const int numBands = std::max(1, (totalSlices + 9) / 10);

  auto initBandRanges = [&](FhValDecadeTierReport &rep) {
    rep.bandLoLines.resize(static_cast<size_t>(numBands));
    rep.bandHiLines.resize(static_cast<size_t>(numBands));
    rep.bandMetrics.resize(static_cast<size_t>(numBands));
    for (int b = 0; b < numBands; ++b) {
      rep.bandLoLines[static_cast<size_t>(b)] = minL + b * 10;
      rep.bandHiLines[static_cast<size_t>(b)] = std::min(maxL, minL + b * 10 + 9);
    }
  };
  initBandRanges(out.ensembleMin);
  out.members.resize(static_cast<size_t>(M));
  for (int m = 0; m < M; ++m) {
    initBandRanges(out.members[static_cast<size_t>(m)]);
  }

  const TinyDasNet &refNet = *ensemble.primary();
  const bool isRawPts = ensemble.isFhRawPoints();
  const int threads = std::max(1, std::min(numThreads, static_cast<int>(valData.size())));

  struct BucketAcc {
    double absErr = 0.0;
    double sqErr = 0.0;
    double biasSum = 0.0;
    double regSum = 0.0;
    size_t childCnt = 0;
    size_t rankCnt = 0;
    size_t top1Cnt = 0;

    void addChild(double errPts) noexcept {
      absErr += std::abs(errPts);
      sqErr += errPts * errPts;
      biasSum += errPts;
      ++childCnt;
    }
    void addRank(double regPts) noexcept {
      ++rankCnt;
      regSum += regPts;
      if (regPts <= 1e-3) {
        ++top1Cnt;
      }
    }
    void merge(const BucketAcc &o) noexcept {
      absErr += o.absErr;
      sqErr += o.sqErr;
      biasSum += o.biasSum;
      regSum += o.regSum;
      childCnt += o.childCnt;
      rankCnt += o.rankCnt;
      top1Cnt += o.top1Cnt;
    }
  };
  struct SingleModelAcc {
    BucketAcc all{};
    std::array<BucketAcc, OUT_OF_TB_MAX_TIER + 1> tier{};
    std::vector<BucketAcc> band;
    bool sawNonFinite = false;

    void init(int nBands) { band.assign(static_cast<size_t>(nBands), BucketAcc{}); }
    void merge(const SingleModelAcc &o) {
      sawNonFinite = sawNonFinite || o.sawNonFinite;
      all.merge(o.all);
      for (int t = 1; t <= static_cast<int>(OUT_OF_TB_MAX_TIER); ++t) {
        tier[static_cast<size_t>(t)].merge(o.tier[static_cast<size_t>(t)]);
      }
      for (size_t b = 0; b < band.size(); ++b) {
        band[b].merge(o.band[b]);
      }
    }
  };
  struct ThreadAcc {
    SingleModelAcc ens{};
    std::array<SingleModelAcc, FH_MAX_BOUNDARY_ENSEMBLE> mem{};
  };
  std::vector<ThreadAcc> accs(static_cast<size_t>(threads));

  detail::PersistentWorkerPool pool(threads);
  pool.run([&](int tid) {
    const size_t begin = (valData.size() * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
    const size_t end =
        (valData.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
    // Stack/heap thread-local accumulator prevents cache-line false sharing across workers.
    ThreadAcc loc{};
    loc.ens.init(numBands);
    for (int em = 0; em < M; ++em) {
      loc.mem[static_cast<size_t>(em)].init(numBands);
    }

    float x[NN_MAX_INPUT_DIM];
    float childHByLc[5][NN_HORIZON_DIM];
    double bestPredQMem[FH_MAX_BOUNDARY_ENSEMBLE];
    size_t bestPredIdxMem[FH_MAX_BOUNDARY_ENSEMBLE];

    for (size_t i = begin; i < end; ++i) {
      const auto &d = valData[i];
      if (!d.hasHorizon
          || d.lineCount < minL
          || d.lineCount > maxL
          || d.terminalLines <= d.lineCount) {
        loc.ens.sawNonFinite = true;
        for (int em = 0; em < M; ++em) {
          loc.mem[static_cast<size_t>(em)].sawNonFinite = true;
        }
        continue;
      }
      const int bIdx = std::clamp((d.lineCount - minL) / 10, 0, numBands - 1);
      const uint8_t tier = valTiers[i];
      const int tIdx = (tier >= 1U && tier <= OUT_OF_TB_MAX_TIER) ? static_cast<int>(tier) : 0;
      const double decPtsScale = isRawPts ? FH_POINT_UNIT : fhTb.emptyBoardValueAt(d.lineCount);
      if (!std::isfinite(decPtsScale) || !(decPtsScale > 0.0)) {
        loc.ens.sawNonFinite = true;
        for (int em = 0; em < M; ++em) {
          loc.mem[static_cast<size_t>(em)].sawNonFinite = true;
        }
        continue;
      }

      for (int lc = 0; lc <= 4; ++lc) {
        fillFhHorizonFeatures(d.lineCount + lc, d.terminalLines, childHByLc[lc]);
      }

      double bestTrueQ = -std::numeric_limits<double>::infinity();
      double bestPredQEns = -std::numeric_limits<double>::infinity();
      size_t bestPredIdxEns = 0;
      for (int em = 0; em < M; ++em) {
        bestPredQMem[em] = -std::numeric_limits<double>::infinity();
        bestPredIdxMem[em] = 0;
      }

      for (size_t m = 0; m < d.moves.size(); ++m) {
        const auto &mv = d.moves[m];
        const int outIdx = detail::effectiveOutIdx20(refNet, d, mv);
        if (outIdx < 0 || outIdx >= refNet.outDim || mv.linesCleared > 4U) {
          loc.ens.sawNonFinite = true;
          for (int em = 0; em < M; ++em) {
            loc.mem[static_cast<size_t>(em)].sawNonFinite = true;
          }
          continue;
        }
        const double rewTerm = d.stepRew[mv.linesCleared];
        const double contScale = d.stepContScale[mv.linesCleared];
        const bool needForward = mv.superviseChildVal || (d.hasRankingSignal && contScale != 0.0);

        double uMem[FH_MAX_BOUNDARY_ENSEMBLE] = {};
        double uEns = 0.0;
        if (needForward) {
          refNet.extractInputFeatures(mv.afterRows.data(), x, childHByLc[mv.linesCleared]);
          float best = std::numeric_limits<float>::infinity();
          bool anyNan = false;
          for (int em = 0; em < M; ++em) {
            const float v =
                ensemble.nets[static_cast<size_t>(em)]->forwardFeaturesOutput(x, outIdx);
            uMem[em] = static_cast<double>(v);
            if (!std::isfinite(v)) {
              loc.mem[static_cast<size_t>(em)].sawNonFinite = true;
              anyNan = true;
            } else if (v < best) {
              best = v;
            }
          }
          if (anyNan) {
            uEns = std::numeric_limits<double>::quiet_NaN();
            loc.ens.sawNonFinite = true;
          } else {
            uEns = static_cast<double>(best);
          }
        }

        if (mv.superviseChildVal) {
          const int nl = d.lineCount + static_cast<int>(mv.linesCleared);
          const double childPtsScale = isRawPts ? FH_POINT_UNIT
                                                : ((nl < d.terminalLines
                                                    && fhTb.hasLineCount(nl)
                                                    && fhTb.emptyBoardValueAt(nl) > 0.0)
                                                       ? fhTb.emptyBoardValueAt(nl)
                                                       : std::numeric_limits<double>::quiet_NaN());
          const double ensErr = (uEns - mv.childValTarget) * childPtsScale;
          if (!std::isfinite(ensErr)) {
            loc.ens.sawNonFinite = true;
          }
          loc.ens.all.addChild(ensErr);
          loc.ens.band[static_cast<size_t>(bIdx)].addChild(ensErr);
          if (tIdx != 0) {
            loc.ens.tier[static_cast<size_t>(tIdx)].addChild(ensErr);
          }
          for (int em = 0; em < M; ++em) {
            const double mErr = (uMem[em] - mv.childValTarget) * childPtsScale;
            auto &ma = loc.mem[static_cast<size_t>(em)];
            if (!std::isfinite(mErr)) {
              ma.sawNonFinite = true;
            }
            ma.all.addChild(mErr);
            ma.band[static_cast<size_t>(bIdx)].addChild(mErr);
            if (tIdx != 0) {
              ma.tier[static_cast<size_t>(tIdx)].addChild(mErr);
            }
          }
        }

        if (d.hasRankingSignal) {
          if (mv.qStar > bestTrueQ) {
            bestTrueQ = mv.qStar;
          }
          const double pqEns = rewTerm + ((contScale != 0.0) ? (contScale * uEns) : 0.0);
          if (!std::isfinite(pqEns)) {
            loc.ens.sawNonFinite = true;
          } else if (pqEns > bestPredQEns) {
            bestPredQEns = pqEns;
            bestPredIdxEns = m;
          }
          for (int em = 0; em < M; ++em) {
            const double pqM = rewTerm + ((contScale != 0.0) ? (contScale * uMem[em]) : 0.0);
            if (!std::isfinite(pqM)) {
              loc.mem[static_cast<size_t>(em)].sawNonFinite = true;
            } else if (pqM > bestPredQMem[em]) {
              bestPredQMem[em] = pqM;
              bestPredIdxMem[em] = m;
            }
          }
        }
      }

      if (d.hasRankingSignal && d.moves.size() >= 2U) {
        const double regEns =
            std::max(0.0, bestTrueQ - d.moves[bestPredIdxEns].qStar) * decPtsScale;
        loc.ens.all.addRank(regEns);
        loc.ens.band[static_cast<size_t>(bIdx)].addRank(regEns);
        if (tIdx != 0) {
          loc.ens.tier[static_cast<size_t>(tIdx)].addRank(regEns);
        }
        for (int em = 0; em < M; ++em) {
          const double regM =
              std::max(0.0, bestTrueQ - d.moves[bestPredIdxMem[em]].qStar) * decPtsScale;
          auto &ma = loc.mem[static_cast<size_t>(em)];
          ma.all.addRank(regM);
          ma.band[static_cast<size_t>(bIdx)].addRank(regM);
          if (tIdx != 0) {
            ma.tier[static_cast<size_t>(tIdx)].addRank(regM);
          }
        }
      }
    }
    accs[static_cast<size_t>(tid)] = std::move(loc);
  });

  SingleModelAcc totEns{};
  totEns.init(numBands);
  std::array<SingleModelAcc, FH_MAX_BOUNDARY_ENSEMBLE> totMem{};
  for (int em = 0; em < M; ++em) {
    totMem[static_cast<size_t>(em)].init(numBands);
  }
  for (const auto &a : accs) {
    totEns.merge(a.ens);
    for (int em = 0; em < M; ++em) {
      totMem[static_cast<size_t>(em)].merge(a.mem[static_cast<size_t>(em)]);
    }
  }

  auto finalizeModel = [&](const SingleModelAcc &tot, FhValDecadeTierReport &rep) {
    rep.anyNonFinite = tot.sawNonFinite;
    auto finBucket = [&](const BucketAcc &ba) -> OutOfTbValMetrics {
      OutOfTbValMetrics m{};
      m.decisions = ba.rankCnt;
      m.children = ba.childCnt;
      if (tot.sawNonFinite) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        m.childMae = m.childRmse = m.childBias = m.top1Pct = m.meanRegret = nan;
        return m;
      }
      if (ba.childCnt > 0) {
        const double dc = static_cast<double>(ba.childCnt);
        m.childMae = ba.absErr / dc;
        m.childRmse = std::sqrt(ba.sqErr / dc);
        m.childBias = ba.biasSum / dc;
      }
      if (ba.rankCnt > 0) {
        const double dr = static_cast<double>(ba.rankCnt);
        m.top1Pct = 100.0 * static_cast<double>(ba.top1Cnt) / dr;
        m.meanRegret = ba.regSum / dr;
      }
      return m;
    };
    rep.all = finBucket(tot.all);
    for (int t = 1; t <= static_cast<int>(OUT_OF_TB_MAX_TIER); ++t) {
      rep.tier[static_cast<size_t>(t)] = finBucket(tot.tier[static_cast<size_t>(t)]);
    }
    for (int b = 0; b < numBands; ++b) {
      rep.bandMetrics[static_cast<size_t>(b)] = finBucket(tot.band[static_cast<size_t>(b)]);
    }
  };

  finalizeModel(totEns, out.ensembleMin);
  out.anyNonFinite = out.ensembleMin.anyNonFinite;
  for (int em = 0; em < M; ++em) {
    finalizeModel(totMem[static_cast<size_t>(em)], out.members[static_cast<size_t>(em)]);
    out.anyNonFinite = out.anyNonFinite || out.members[static_cast<size_t>(em)].anyNonFinite;
  }
  return out;
}

// Single-target convenience wrapper: `memberIdx < 0` selects ensemble minimum; `0 <= memberIdx < M`
// selects an individual member; out-of-range `memberIdx >= M` returns an empty report.
template <typename FhTbType>
inline FhValDecadeTierReport
evaluateFhValTeacherPoints(const FhBoundaryEnsemble &ensemble, int memberIdx, const FhTbType &fhTb,
                           const std::vector<LabeledDecision20> &valData,
                           const std::vector<uint8_t> &valTiers, int numThreads = 1) {
  if (ensemble.empty() || memberIdx >= ensemble.count) {
    return FhValDecadeTierReport{};
  }
  if (memberIdx >= 0) {
    const auto single = makeSingleNetEnsemble(ensemble.nets[static_cast<size_t>(memberIdx)]);
    return evaluateFhValTeacherEnsembleAndMembers(single, fhTb, valData, valTiers, numThreads)
        .ensembleMin;
  }
  return evaluateFhValTeacherEnsembleAndMembers(ensemble, fhTb, valData, valTiers, numThreads)
      .ensembleMin;
}

struct CanonicalRefBoard {
  const char *name = "";
  std::array<uint16_t, BOARD_ROWS> rows{};
};

// Clean column-9 well filled uniformly to height `h` (`[h, h, ..., h, 0]`).
inline std::array<uint16_t, BOARD_ROWS> makeCleanWellBoard(int h) noexcept {
  std::array<uint16_t, BOARD_ROWS> r{};
  const int clamped = std::clamp(h, 0, BOARD_ROWS);
  for (int row = BOARD_ROWS - clamped; row < BOARD_ROWS; ++row) {
    r[static_cast<size_t>(row)] = 0x3FEU; // cols 0..8 filled, col 9 open
  }
  return r;
}

// Sloped column-9 Tetris well of depth `wellDepth` with 2-column left shoulder at height
// `wellDepth + 1` (`[wellDepth+1, wellDepth+1, wellDepth, ..., wellDepth, 0]`).
inline std::array<uint16_t, BOARD_ROWS> makeSlopedWellBoard(int wellDepth) noexcept {
  auto r = makeCleanWellBoard(wellDepth);
  if (wellDepth >= 0 && wellDepth < BOARD_ROWS) {
    r[static_cast<size_t>(BOARD_ROWS - wellDepth - 1)] =
        static_cast<uint16_t>(colBitMask(0) | colBitMask(1));
  }
  return r;
}

inline std::array<CanonicalRefBoard, 6> makeCanonicalFhReferenceBoards() noexcept {
  auto low1Hole = makeCleanWellBoard(5);
  low1Hole[BOARD_ROWS - 1] &= static_cast<uint16_t>(~colBitMask(4)); // 1 hole at bottom row col 4
  auto well4Plus1Hole = makeCleanWellBoard(7);
  well4Plus1Hole[BOARD_ROWS - 3] &=
      static_cast<uint16_t>(~colBitMask(4)); // 1 buried hole 2 rows deep

  return {{
      {"Empty", {}},
      {"4-Well H=5", makeSlopedWellBoard(4)},
      {"8-Well H=9", makeSlopedWellBoard(8)},
      {"10-Well H=11", makeSlopedWellBoard(10)},
      {"Low 1-Hole H=5", low1Hole},
      {"4-Well+1H H=7", well4Plus1Hole},
  }};
}

struct FhOodCheckRow {
  int lineCount = 0;
  int memberIdx = -1; // -1 = ensemble minimum, 0..M-1 = individual member
  double h8 = 0.0;    // solver-visible E[max(0, V_nn)] in native network output units
  double h12 = 0.0;
  double h14 = 0.0;
  double h16 = 0.0;
  bool passed = false;
};

struct FhOodGateResult {
  bool allPassed = true;
  std::vector<FhOodCheckRow> rows;
};

// Checks 3-line OOD health on every ensemble member and on the ensemble minimum using
// solver-visible clamped `E[max(0, V_nn)]` in native network output units:
//   1. Alive beats marginal/dead strictly: `clean_H8 > clean_H12` and `clean_H8 > clean_H14`.
//   2. Monotonic decay within noise tolerance: `clean_H12 + tol >= clean_H14` and
//      `clean_H14 + tol >= clean_H16` (avoiding false fails on ~0-value dead-ReLU ties).
//   3. Dead-stack ceiling on exact-0 L19 boards: `clean_H14 <= h14Cap` and `clean_H16 <= h16Cap`.
inline FhOodGateResult checkFhOodMonotonicityGate(const FhBoundaryEnsemble &ensemble,
                                                  const std::vector<int> &lines, int terminalLines,
                                                  RngMode rngMode) {
  FhOodGateResult res{};
  if (ensemble.empty() || lines.empty()) {
    res.allPassed = false;
    return res;
  }
  const auto b8 = makeCleanWellBoard(8);
  const auto b12 = makeCleanWellBoard(12);
  const auto b14 = makeCleanWellBoard(14);
  const auto b16 = makeCleanWellBoard(16);

  auto evalClampedExpected = [&](const FhBoundaryEnsemble &e,
                                 const std::array<uint16_t, BOARD_ROWS> &rows,
                                 const float h[NN_HORIZON_DIM]) -> double {
    // Use at least K=2 so valid 7-output broadcast FH nets (numDasBuckets()==1) are accepted by
    // evalEnsembleRtRowMin's K-bucket broadcast path instead of zero-filling.
    const int evalK = std::max(2, e.primary()->numDasBuckets());
    float row[MAX_RT_VALUES_PER_BOARD];
    evalEnsembleRtRowMin(e, rows.data(), evalK, row, h);
    double acc = 0.0;
    for (int c = 0; c < NUM_PIECES; ++c) {
      const float v = row[rtValueIndex(c, evalK - 1, evalK)];
      if (!std::isfinite(v)) {
        return std::numeric_limits<double>::quiet_NaN();
      }
      acc += openingPieceProb(rngMode, c) * std::max(0.0, static_cast<double>(v));
    }
    return acc;
  };

  auto recordRow = [&](int lineCount, int memberIdx, const FhBoundaryEnsemble &e,
                       const float h[NN_HORIZON_DIM]) {
    FhOodCheckRow r{};
    r.lineCount = lineCount;
    r.memberIdx = memberIdx;
    r.h8 = evalClampedExpected(e, b8, h);
    r.h12 = evalClampedExpected(e, b12, h);
    r.h14 = evalClampedExpected(e, b14, h);
    r.h16 = evalClampedExpected(e, b16, h);
    const double h14Cap = (memberIdx < 0) ? FH_OOD_ENS_H14_CAP : FH_OOD_MEMBER_H14_CAP;
    const double h16Cap = (memberIdx < 0) ? FH_OOD_ENS_H16_CAP : FH_OOD_MEMBER_H16_CAP;
    const bool allFin =
        std::isfinite(r.h8) && std::isfinite(r.h12) && std::isfinite(r.h14) && std::isfinite(r.h16);
    r.passed = allFin
               && (r.h8 > r.h12)
               && (r.h8 > r.h14)
               && (r.h12 + FH_OOD_INVERSION_TOL >= r.h14)
               && (r.h14 + FH_OOD_INVERSION_TOL >= r.h16)
               && (r.h14 <= h14Cap)
               && (r.h16 <= h16Cap);
    if (!r.passed) {
      res.allPassed = false;
    }
    res.rows.push_back(r);
  };

  for (int l : lines) {
    float h[NN_HORIZON_DIM] = {};
    fillFhHorizonFeatures(l, terminalLines, h);
    for (int m = 0; m < ensemble.count; ++m) {
      recordRow(l, m, makeSingleNetEnsemble(ensemble.nets[static_cast<size_t>(m)]), h);
    }
    recordRow(l, -1, ensemble, h);
  }
  return res;
}

} // namespace das

#endif // DAS_TABLEBASE_PROBE_FH_FRONTIER_20ROW_HPP
