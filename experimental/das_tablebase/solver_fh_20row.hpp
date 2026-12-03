#ifndef DAS_TABLEBASE_SOLVER_FH_20ROW_HPP
#define DAS_TABLEBASE_SOLVER_FH_20ROW_HPP

// Finite-horizon undiscounted (gamma = 1.0) single-pass popcount-descending DAG solver for
// V_RT(b, c, d, L) across line slices L = maxLines down to minLines, outputting SRTBS001.
//
// Key properties:
//   - Acyclic intra-slice transitions: every legal lc == 0 placement strictly increases board
//     popcount (by +2..+4 minos; clipped top-row locks still add >= +2), and every lc in {1..4}
//     placement strictly increases line count L' = L + lc.
//   - One pass per slice (popcount 200 down to 0) solves every board in the slice to exact
//     Bellman optimality (0.0 residual) with full thread-level parallelism inside each popcount
//     layer and only <= 5 active slices in RAM (L .. L + 4).
//   - 1-time cached transition graph (SRFHGR01) precomputes RT move/phantom geometry, child IDs
//     (plus optional terminal-regime handoff child IDs), and static out-of-TB NNUE margin scores
//     once per (stateSet, gravity), then streams sequentially across all slices with overlapped
//     I/O and NEON-friendly bucket-major Bellman reductions.

#include "rt_nn_boundary_20row.hpp"
#include "solver_rt_20row.hpp"
#include "tablebase_fh_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace das {

inline constexpr char FH_GRAPH_MAGIC[8] = {'S', 'R', 'F', 'H', 'G', 'R', '0', '1'};
inline constexpr char FH_GRAPH_WIP_MAGIC[8] = {'S', 'R', 'F', 'H', 'G', 'R', 'W', 'P'};

inline constexpr int FH_MAX_POPCOUNT = BOARD_ROWS * BOARD_WIDTH; // 200
inline constexpr size_t FH_GRAPH_BATCH_BOARDS = 2048;
inline constexpr size_t FH_IN_RAM_GRAPH_MAX_BOARDS = 50000;
inline constexpr size_t FH_HIGH_PREC_RING_MAX_BOARDS = 100000;
inline constexpr float FH_DEFAULT_OUT_BOUNDARY_SCALE = 1.0f / 1024.0f; // [0, 63.999], err <= 5e-4

// Bitfield layout constants for serialized SRFHGR01 records.
inline constexpr uint16_t FH_PIECE_WIDE_EDGES_BIT = 0x8000U;
inline constexpr uint16_t FH_PIECE_CELLS_MASK = 0x7FFFU;
inline constexpr uint8_t FH_CELL_LC_MASK = 0x07U;
inline constexpr uint8_t FH_CELL_HAS_OUT_BIT = 0x08U;
inline constexpr uint8_t FH_CELL_HAS_TB2_BIT = 0x10U;
inline constexpr uint8_t FH_CELL_VALID_META_MASK =
    FH_CELL_LC_MASK | FH_CELL_HAS_OUT_BIT | FH_CELL_HAS_TB2_BIT;
inline constexpr uint32_t FH_GRAPH_FLAG_BOUNDARY_NN = 1U;
inline constexpr uint32_t FH_GRAPH_FLAG_OUT_TB2 = 2U;
inline constexpr int FH_RING_SLOTS_1PLY = 5;
inline constexpr int FH_RING_SLOTS_2PLY = 9;
inline constexpr int FH_NARROW_EDGE_MAX_CELLS = 128;
inline constexpr int FH_QBUF_PIECE_STRIDE = 8; // padded >= NUM_PIECES (7) for NEON alignment

// Packed 32-bit OUT->TB2 ply-2 re-entry encoding:
//   bits  0..26 : cid2 (27 bits, up to 134,217,727 boards)
//   bits 27..29 : lc2  (3 bits, 0..4)
//   bits 30..31 : k2   (2 bits, 0..K-1)
inline constexpr uint32_t FH_TB2_MAX_BOARDS = 1U << 27;
inline constexpr uint32_t FH_TB2_CID_MASK = FH_TB2_MAX_BOARDS - 1U;
inline constexpr uint32_t FH_TB2_LC_SHIFT = 27U;
inline constexpr uint32_t FH_TB2_LC_MASK = 0x7U;
inline constexpr uint32_t FH_TB2_K_SHIFT = 30U;
inline constexpr uint32_t FH_TB2_K_MASK = 0x3U;
inline constexpr uint64_t FH_OUT_TB2_HASH_TAG = 0x5442325F4F5554ULL; // "TB2_OUT"
inline constexpr double FH_TB2_FALLBACK_RANK_GAMMA = 0.975;          // ranking-only when no rankTb
static_assert(MAX_RT_VALUES_PER_BOARD < 32,
              "OutTb2Entry::mask requires MAX_RT_VALUES_PER_BOARD<32");

inline constexpr uint32_t packOutTb2Entry(uint32_t cid2, uint8_t lc2, int k2) noexcept {
  return (cid2 & FH_TB2_CID_MASK)
         | ((static_cast<uint32_t>(lc2) & FH_TB2_LC_MASK) << FH_TB2_LC_SHIFT)
         | ((static_cast<uint32_t>(k2) & FH_TB2_K_MASK) << FH_TB2_K_SHIFT);
}

inline void unpackOutTb2Entry(uint32_t packed, uint32_t &cid2, int &lc2, int &k2) noexcept {
  cid2 = packed & FH_TB2_CID_MASK;
  lc2 = static_cast<int>((packed >> FH_TB2_LC_SHIFT) & FH_TB2_LC_MASK);
  k2 = static_cast<int>((packed >> FH_TB2_K_SHIFT) & FH_TB2_K_MASK);
}

inline int boardPopcount20(const Board20 &b) noexcept {
  const uint16_t *rows = b.rows();
  int total = 0;
  for (int r = b.topNonEmptyRow; r < BOARD_ROWS; ++r) {
    total += __builtin_popcount(static_cast<unsigned>(rows[r] & FULL_ROW_MASK));
  }
  return total;
}

inline int boardHoleCount20(const Board20 &b) noexcept {
  const uint16_t *rows = b.rows();
  uint32_t covered = 0U;
  int holes = 0;
  for (int r = b.topNonEmptyRow; r < BOARD_ROWS; ++r) {
    const uint32_t row = static_cast<uint32_t>(rows[r] & FULL_ROW_MASK);
    holes += __builtin_popcount((~row) & covered);
    covered |= row;
  }
  return holes;
}

inline uint64_t hashSortedKeys64(const std::vector<BoardKey> &keys) noexcept {
  uint64_t h = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(keys.size());
  for (const BoardKey &k : keys) {
    h ^= detail::splitmix64Mix(k.lo ^ 0x9E3779B97F4A7C15ULL);
    h = (h * 0x100000001B3ULL) ^ detail::splitmix64Mix(k.hi ^ 0xBF58476D1CE4E5B9ULL);
  }
  return h;
}

inline uint64_t hashMappedFhKeys64(const MappedFhDasTablebase &tb) noexcept {
  const uint64_t n = tb.size();
  uint64_t h = 0xCBF29CE484222325ULL ^ n;
  for (uint64_t i = 0; i < n; ++i) {
    const BoardKey k = tb.keyAt(i);
    h ^= detail::splitmix64Mix(k.lo ^ 0x9E3779B97F4A7C15ULL);
    h = (h * 0x100000001B3ULL) ^ detail::splitmix64Mix(k.hi ^ 0xBF58476D1CE4E5B9ULL);
  }
  return h;
}

inline uint64_t hashBoundaryNnAndMargin64(const TinyDasNet *net, double margin) noexcept {
  if (net == nullptr || !net->isLoaded()) {
    return 0ULL;
  }
  uint64_t h = 0x9E3779B97F4A7C15ULL;
  auto mixU64 = [&](uint64_t v) {
    h ^= detail::splitmix64Mix(v + 0x9E3779B97F4A7C15ULL);
    h *= 0x100000001B3ULL;
  };
  mixU64(static_cast<uint64_t>(net->h1));
  mixU64(static_cast<uint64_t>(net->h2));
  mixU64(static_cast<uint64_t>(net->outDim));
  mixU64(static_cast<uint64_t>(net->rngMode));
  // Preserve bit-identical hashes for existing v2 .graph.bin caches while separating v3 gravity
  // regimes (L18 vs L19 vs L29) that have distinct reachability caps for identical weights.
  if (net->featureVersion != NN_FEATURE_VERSION_V2) {
    mixU64(static_cast<uint64_t>(net->featureVersion));
    mixU64(static_cast<uint64_t>(net->v3Gravity()));
  }
  uint64_t mBits = 0;
  std::memcpy(&mBits, &margin, sizeof(mBits));
  mixU64(mBits);
  mixU64(static_cast<uint64_t>(net->params.size()));
  for (float f : net->params) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    mixU64(static_cast<uint64_t>(bits));
  }
  return h;
}

inline double quantizeFhOutUnit(double u, float outScale, bool &sawOverflow) noexcept {
  if (!(u > 0.0) || !std::isfinite(u) || !(outScale > 0.0f)) {
    return 0.0;
  }
  const double sc = static_cast<double>(outScale);
  const double maxVal = sc * FH_QUANT_MAX;
  if (u > maxVal) {
    sawOverflow = true;
    u = maxVal;
  }
  const uint16_t q = packFhValue(u, 1.0 / sc);
  return static_cast<double>(unpackFhValue(q, outScale));
}

struct FhGraphHeader {
  char magic[8];                // "SRFHGR01"
  uint64_t numBoards;           // N sorted boards
  uint64_t keysHash;            // hashSortedKeys64(sortedKeys)
  uint64_t boundaryHash;        // hash of boundary NN, margin, OUT->TB2 flag, and rankTb metadata
  uint64_t terminalKeysHash;    // hashMappedFhKeys64(terminalTb) or 0 when no terminalTb
  uint32_t levelBand;           // 18 or 19
  uint32_t numDasBuckets;       // 2 or 3
  uint32_t reactionTimeFrames;  // 0..63
  uint32_t moveFlags;           // TB_V4_MOVE_*
  uint32_t dpadGapFrames;       // 0..7
  uint32_t rotGapFrames;        // 0..7
  uint32_t quicktapDelayFrames; // 2..5
  uint32_t graphFlags;          // FH_GRAPH_FLAG_BOUNDARY_NN | FH_GRAPH_FLAG_OUT_TB2
  uint32_t hasTerminalTb;       // 0 or 1 (when 1, lc >= 1 cells carry uint32_t termChildId)
  uint32_t numBatches;          // number of FhGraphBatchMeta entries
  float outBoundaryScale;       // linear scale for stored uint16_t outVals
  float boundaryMargin;         // stationary NNUE margin baked into outVals
  uint64_t batchDirOffset;      // byte offset of FhGraphBatchMeta[numBatches]
};
static_assert(sizeof(FhGraphHeader) == 96, "FhGraphHeader must be 96 bytes");

struct FhGraphBatchMeta {
  uint64_t byteOffset;
  uint32_t byteSize;
  uint32_t popcount;
  uint32_t numBoards;
  uint32_t reserved;
};
static_assert(sizeof(FhGraphBatchMeta) == 24, "FhGraphBatchMeta must be 24 bytes");

struct SolveFhConfig20 {
  int levelBand = 19;                            // 18 (gravity 3) or 19 (gravity 2)
  int minLines = 220;                            // inclusive lower slice bound
  int maxLines = 229;                            // must equal terminalLines - 1
  int terminalLines = FH_DEFAULT_TERMINAL_LINES; // horizon cutoff (e.g. 230 or 130)
  int numDasBuckets = 2;                         // 2 or 3
  RngMode rngMode = RngMode::Nes;
  MoveSearchConfig move{};      // move.gravity must match levelBand
  double boundaryMargin = 0.15; // stationary NNUE safety margin
  double statEmptyVal = 0.0; // E[V_stat(0, full)] for dynamic L' scaling (required if boundaryNn)
  float outBoundaryScale = FH_DEFAULT_OUT_BOUNDARY_SCALE;
  int numThreads = 0; // 0 = hardware_concurrency
  bool verbose = true;
  std::string graphCachePath; // optional persistent SRFHGR01 cache path (reused if matching)
  bool forceDiskGraph = false;
  bool enableOutTb2 = false; // Ply-2 OUT->TB2 re-entry for out-of-TB ply-1 placements
};

struct FhSliceSummary20 {
  int lineCount = 0;
  double emptyBoardValue = MISSING_BOARD_VALUE;
  double maxValue = 0.0;
  double theoreticalMax = 0.0;
  bool exceedsTheoreticalMax = false;
  uint64_t maxBoardIdx = 0;
  int maxPiece = 0;
  int maxBucket = 0;
  int maxBoardHeight = 0;
  int maxBoardHoles = 0;
  std::array<int, BOARD_WIDTH> maxBoardSurface{};
  int lc0Passes = 1; // slice evaluation passes for lc == 0 boundary-scale convergence (1 if hard)
  double elapsedSeconds = 0.0;
};

struct SolveFhResult20 {
  bool ok = false;
  std::string error;
  bool reusedGraphCache = false;
  bool usedDiskGraph = false;
  uint64_t graphBytes = 0;
  double graphBuildSeconds = 0.0;
  double solveSeconds = 0.0;
  double totalSeconds = 0.0;
  bool anySliceExceededTheoreticalMax = false;
  std::vector<FhSliceSummary20> slices; // ordered ascending by lineCount
};

struct SoftMcFhResult20 {
  int numGames = 0;
  int startLines = 0;
  double meanReturn = 0.0;
  double stdError = 0.0;
  double expectedValue = MISSING_BOARD_VALUE;
  double zScore = 0.0;
  double meanSteps = 0.0;
  double meanEndLines = 0.0;
  double reachTerminalPct = 0.0;
  double exitRate = 0.0;
};

namespace fh_detail {

inline const char *validateSolveFhConfig(const SolveFhConfig20 &cfg,
                                         const TinyDasNet *boundaryNn) noexcept {
  if (cfg.levelBand != 18 && cfg.levelBand != 19)
    return "Invalid levelBand (expected 18 or 19)";
  if (cfg.minLines < 0
      || cfg.maxLines < cfg.minLines
      || cfg.terminalLines <= 0
      || cfg.terminalLines > FH_MAX_SUPPORTED_LINES)
    return "Invalid line range (require 0 <= minLines <= maxLines and 1 <= terminalLines <= 500)";
  if (cfg.maxLines != cfg.terminalLines - 1)
    return "maxLines must equal terminalLines - 1 (use --terminal-lines=(maxLines+1) "
           "--terminal-tb=... for partial-band continuation)";
  if (!isValidDasBucketCount(cfg.numDasBuckets))
    return "numDasBuckets must be 2 or 3";
  if (!cfg.move.isValid())
    return "Invalid MoveSearchConfig";
  if (cfg.move.gravity != getGravity20(cfg.levelBand))
    return "MoveSearchConfig gravity does not match levelBand";
  if (!std::isfinite(cfg.boundaryMargin) || cfg.boundaryMargin < 0.0)
    return "Invalid boundaryMargin (must be finite >= 0)";
  if (!std::isfinite(cfg.outBoundaryScale) || cfg.outBoundaryScale <= 0.0f)
    return "Invalid outBoundaryScale (must be finite > 0)";
  if (boundaryNn != nullptr && boundaryNn->isLoaded()) {
    if (boundaryNn->playMode != PlayMode::NextBox)
      return "Boundary NNUE must be a Next-Box SRNNV001 net (NNB nets are unsupported)";
    if (boundaryNn->isHorizonNormalized)
      return "Boundary NNUE must be a stationary SRNNV001 net (SRNNF001 is unsupported)";
    if (boundaryNn->rngMode != cfg.rngMode)
      return "Boundary NNUE rngMode does not match solver rngMode";
    if (!nnSupportsDasBuckets(*boundaryNn, cfg.numDasBuckets))
      return "Boundary NNUE outDim is incompatible with numDasBuckets";
    if (!nnLevelMatches(*boundaryNn, cfg.levelBand))
      return "Boundary NNUE speed level does not match solver levelBand";
    if (!std::isfinite(cfg.statEmptyVal) || cfg.statEmptyVal <= 0.0)
      return "Positive statEmptyVal is required when boundary NNUE is enabled";
  }
  return nullptr;
}

template <typename T> inline void appendPod(std::vector<uint8_t> &buf, const T &val) {
  const size_t off = buf.size();
  buf.resize(off + sizeof(T));
  std::memcpy(buf.data() + off, &val, sizeof(T));
}

template <typename T>
inline bool readPod(const uint8_t *&ptr, const uint8_t *end, T &out) noexcept {
  if (static_cast<size_t>(end - ptr) < sizeof(T)) {
    return false;
  }
  std::memcpy(&out, ptr, sizeof(T));
  ptr += sizeof(T);
  return true;
}

template <typename EdgeT, int BucketBits>
inline void appendPackedEdges(std::vector<uint8_t> &buf, const RtDecisionWorkspace &ws, int s,
                              const AdjEdge *edges, int count, int K) {
  constexpr int bucketMask = (1 << BucketBits) - 1;
  for (int e = 0; e < count; ++e) {
    const int cl = ws.localCellOf(s, edges[e].cellIdx);
    const int kb = dasChargeToBucket(edges[e].dasAfter, K);
    const EdgeT packed = static_cast<EdgeT>((cl << BucketBits) | (kb & bucketMask));
    appendPod(buf, packed);
  }
}

inline bool writeAllAt(int fd, const void *data, size_t bytes, uint64_t offset,
                       std::string *errOut) {
#ifndef _WIN32
  const uint8_t *p = static_cast<const uint8_t *>(data);
  size_t done = 0;
  while (done < bytes) {
    const size_t chunk = std::min(bytes - done, FH_MAX_POSIX_IO_CHUNK);
    const ssize_t w = ::pwrite(fd, p + done, chunk, static_cast<off_t>(offset + done));
    if (w < 0) {
      if (errno == EINTR)
        continue;
      if (errOut)
        *errOut = std::string("pwrite failed on FH graph: ") + std::strerror(errno);
      return false;
    }
    done += static_cast<size_t>(w);
  }
  return true;
#else
  (void)fd;
  (void)data;
  (void)bytes;
  (void)offset;
  if (errOut)
    *errOut = "POSIX fd I/O unsupported on Windows";
  return false;
#endif
}

inline bool readAllAt(int fd, void *data, size_t bytes, uint64_t offset, std::string *errOut) {
#ifndef _WIN32
  uint8_t *p = static_cast<uint8_t *>(data);
  size_t done = 0;
  while (done < bytes) {
    const size_t chunk = std::min(bytes - done, FH_MAX_POSIX_IO_CHUNK);
    const ssize_t r = ::pread(fd, p + done, chunk, static_cast<off_t>(offset + done));
    if (r < 0) {
      if (errno == EINTR)
        continue;
      if (errOut)
        *errOut = std::string("pread failed on FH graph: ") + std::strerror(errno);
      return false;
    }
    if (r == 0) {
      if (errOut)
        *errOut = "Unexpected EOF reading FH graph";
      return false;
    }
    done += static_cast<size_t>(r);
  }
  return true;
#else
  (void)fd;
  (void)data;
  (void)bytes;
  (void)offset;
  if (errOut)
    *errOut = "POSIX fd I/O unsupported on Windows";
  return false;
#endif
}

struct PlannedBatch {
  int popcount = 0;
  size_t dagBegin = 0;
  size_t dagEnd = 0;
};

struct DagPlan {
  std::vector<uint32_t> dagOrder; // boardIds grouped by popcount descending
  std::vector<PlannedBatch> batches;
  std::array<std::pair<size_t, size_t>, FH_MAX_POPCOUNT + 1> layerBatchRange{};
};

inline DagPlan buildDagPlan(const std::vector<BoardKey> &sortedKeys) {
  DagPlan plan;
  const size_t n = sortedKeys.size();
  std::array<size_t, FH_MAX_POPCOUNT + 1> counts{};
  std::vector<uint8_t> pcs(n, 0U);
  for (size_t i = 0; i < n; ++i) {
    const int pc = boardPopcount20(Board20::fromKey(sortedKeys[i]));
    assert(pc >= 0 && pc <= FH_MAX_POPCOUNT);
    pcs[i] = static_cast<uint8_t>(pc);
    counts[static_cast<size_t>(pc)]++;
  }
  plan.dagOrder.resize(n);
  std::array<size_t, FH_MAX_POPCOUNT + 1> writePos{};
  size_t cur = 0;
  for (int pc = FH_MAX_POPCOUNT; pc >= 0; --pc) {
    writePos[static_cast<size_t>(pc)] = cur;
    cur += counts[static_cast<size_t>(pc)];
  }
  assert(cur == n);
  for (size_t i = 0; i < n; ++i) {
    const int pc = static_cast<int>(pcs[i]);
    plan.dagOrder[writePos[static_cast<size_t>(pc)]++] = static_cast<uint32_t>(i);
  }
  size_t offset = 0;
  for (int pc = FH_MAX_POPCOUNT; pc >= 0; --pc) {
    const size_t cnt = counts[static_cast<size_t>(pc)];
    const size_t firstBatch = plan.batches.size();
    size_t pos = 0;
    while (pos < cnt) {
      const size_t take = std::min(cnt - pos, FH_GRAPH_BATCH_BOARDS);
      plan.batches.push_back(PlannedBatch{pc, offset + pos, offset + pos + take});
      pos += take;
    }
    plan.layerBatchRange[static_cast<size_t>(pc)] = {firstBatch, plan.batches.size()};
    offset += cnt;
  }
  return plan;
}

// Computes expected value over the next piece `p3` from a decoded row at DAS bucket `k2`.
template <typename ValT>
inline double expectedPieceValueAtBucket(const ValT *row, int curPiece, int k2, int K,
                                         const detail::TransitionProbMatrix &transProb,
                                         bool clampNonNeg = false) noexcept {
  double ev = 0.0;
  const auto &pNext = transProb[static_cast<size_t>(curPiece)];
  for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
    double v = static_cast<double>(row[rtValueIndex(p3, k2, K)]);
    if (clampNonNeg && !(v > 0.0)) {
      v = 0.0;
    }
    ev += pNext[static_cast<size_t>(p3)] * v;
  }
  return ev;
}

// Precomputed O(1) mapping from solver boardId -> stationary SRTBV004 record index for fast
// zero-NN ranking of in-TB ply-2 OUT->TB2 re-entry candidates during graph build and Soft-MC.
struct FhStatRankTable {
  const MappedDasRtTablebase *tb = nullptr;
  std::vector<uint32_t> statIdxOf;
  StepDiscountTable20 disc =
      StepDiscountTable20::make(FH_TB2_FALLBACK_RANK_GAMMA, DiscountMode::PerLine);
  int K = 0;

  template <typename KeyAccessor>
  void buildFromAccessor(uint64_t n, KeyAccessor &&keyAt, const MappedDasRtTablebase *rankTb,
                         int numK, RngMode rngMode) {
    tb = nullptr;
    statIdxOf.clear();
    K = numK;
    if (rankTb == nullptr
        || !rankTb->isLoaded()
        || rankTb->numDasBuckets() != numK
        || rankTb->rngMode() != rngMode) {
      return;
    }
    tb = rankTb;
    disc = StepDiscountTable20::make(rankTb->gamma(), rankTb->discountMode());
    const uint64_t m = rankTb->size();
    statIdxOf.assign(static_cast<size_t>(n), INVALID_BOARD_ID);
    rankTb->adviseSequential();
    uint64_t i = 0;
    uint64_t j = 0;
    while (i < n && j < m) {
      const BoardKey ka = keyAt(i);
      const BoardKey kb = rankTb->keyAt(j);
      if (ka < kb) {
        ++i;
      } else if (kb < ka) {
        ++j;
      } else {
        if (j < static_cast<uint64_t>(INVALID_BOARD_ID)) {
          statIdxOf[static_cast<size_t>(i)] = static_cast<uint32_t>(j);
        }
        ++i;
        ++j;
      }
    }
    rankTb->adviseRandom();
  }

  void build(const std::vector<BoardKey> &sortedKeys, const MappedDasRtTablebase *rankTb, int numK,
             RngMode rngMode) {
    buildFromAccessor(
        static_cast<uint64_t>(sortedKeys.size()),
        [&](uint64_t i) noexcept { return sortedKeys[static_cast<size_t>(i)]; }, rankTb, numK,
        rngMode);
  }

  template <typename FhTbType>
  void buildFromFhTb(const FhTbType &fhTb, const MappedDasRtTablebase *rankTb, int numK,
                     RngMode rngMode) {
    buildFromAccessor(
        fhTb.size(), [&](uint64_t i) noexcept { return fhTb.keyAt(i); }, rankTb, numK, rngMode);
  }

  bool copyRow(uint32_t cid, float *outRow) const noexcept {
    if (tb == nullptr || cid >= statIdxOf.size()) {
      return false;
    }
    const uint32_t sIdx = statIdxOf[cid];
    if (sIdx == INVALID_BOARD_ID) {
      return false;
    }
    tb->copyValuesAt(static_cast<uint64_t>(sIdx), outRow);
    return true;
  }
};

struct OutTb2Entry {
  uint32_t mask = 0U;                            // bit o = n * K + kb
  uint32_t packed[MAX_RT_VALUES_PER_BOARD] = {}; // packOutTb2Entry(cid2, lc2, k2)
};

class OutTb2Cache {
public:
  static constexpr size_t NUM_SLOTS = 131072; // 131,072 * (16 + 88) = ~13.6 MB per worker

  OutTb2Cache() : keys_(NUM_SLOTS, EMPTY_KEY), entries_(NUM_SLOTS) {}

  bool lookup(BoardKey key, OutTb2Entry &out) const noexcept {
    const size_t idx = static_cast<size_t>(hashBoardKeySlot(key)) & (NUM_SLOTS - 1);
    if (keys_[idx] == key) {
      out = entries_[idx];
      return true;
    }
    return false;
  }

  void store(BoardKey key, const OutTb2Entry &val) noexcept {
    const size_t idx = static_cast<size_t>(hashBoardKeySlot(key)) & (NUM_SLOTS - 1);
    keys_[idx] = key;
    entries_[idx] = val;
  }

private:
  std::vector<BoardKey> keys_;
  std::vector<OutTb2Entry> entries_;
};

// Reusable per-worker scratch for `computeOutTb2ForBoard` (eliminates per-call memset/fill).
struct OutTb2Scratch {
  DasRtMoveTables::SpawnMoveBatchScratch moveScratch;
  DasMoveList pl2[MAX_RT_VALUES_PER_BOARD];
  int16_t slotOf[rt_detail::LockMoveTable::TOTAL];
  uint16_t touchedSlots[DAS_MAX_LOCK_MOVES];

  OutTb2Scratch() noexcept {
    std::fill(std::begin(slotOf), std::end(slotOf), static_cast<int16_t>(-1));
  }
};

// Finds the best in-TB ply-2 re-entry placement `(cid2, lc2, k2)` for each `(nextPiece, kb)` on an
// out-of-TB ply-1 board `afterRows`. Shared verbatim by `encodeGraphBatch` and
// `evaluateSoftBoundaryMcFhRt20` so solver and Soft-MC select identical ply-2 re-entries.
inline void computeOutTb2ForBoard(const uint16_t afterRows[BOARD_ROWS], int K,
                                  const DasRtMoveTables &tables, const FlatBoardIndex &index,
                                  const FhStatRankTable *statRank, const TinyDasNet *boundaryNn,
                                  const detail::TransitionProbMatrix &transProb,
                                  OutTb2Scratch &scratch, OutTb2Entry &out) noexcept {
  out.mask = 0U;
  const Board20 bAfter = Board20::fromRows(afterRows);
  const bool hasStatRank = (statRank != nullptr && statRank->tb != nullptr);
  const bool hasNn = (boundaryNn != nullptr && nnSupportsDasBuckets(*boundaryNn, K));
  const StepDiscountTable20 disc =
      hasStatRank ? statRank->disc
                  : StepDiscountTable20::make(FH_TB2_FALLBACK_RANK_GAMMA, DiscountMode::PerLine);

  int reps[MAX_DAS_BUCKETS];
  for (int kb = 0; kb < K; ++kb) {
    reps[kb] = dasBucketRepresentativeCharge(kb, K);
  }
  tables.searchSpawnMovesAllPiecesMultiDas(bAfter, reps, K, scratch.pl2, scratch.moveScratch);

  struct CachedCell2 {
    uint32_t cid2;
    uint8_t lc2;
    double qByBucket[MAX_DAS_BUCKETS];
  };
  CachedCell2 cellCache[DAS_MAX_LOCK_MOVES];
  uint16_t after2[BOARD_ROWS];
  float rankRow[MAX_RT_VALUES_PER_BOARD];

  for (int n = 0; n < NUM_PIECES; ++n) {
    int numCached = 0;
    int numTouched = 0;

    for (int kb = K - 1; kb >= 0; --kb) {
      const DasMoveList &pl2 = scratch.pl2[rtValueIndex(n, kb, K)];
      if (pl2.count == 0) {
        continue;
      }
      bool foundAny = false;
      double bestQ = -std::numeric_limits<double>::infinity();
      uint32_t bestCid = INVALID_BOARD_ID;
      uint8_t bestLc2 = 0;
      int bestK2 = 0;

      for (int i = 0; i < pl2.count; ++i) {
        const DasLockMove &p = pl2.data[i];
        const int k2 = dasChargeToBucket(p.dasChargeAfter, K);
        const int cIdx = rt_detail::LockMoveTable::cellIndex(p.rot, p.x, p.y);
        int16_t slot = (cIdx >= 0) ? scratch.slotOf[cIdx] : -1;

        uint32_t cid2 = INVALID_BOARD_ID;
        uint8_t lc2 = 0;
        double qVal = 0.0;
        if (slot >= 0) {
          const CachedCell2 &ce = cellCache[slot];
          cid2 = ce.cid2;
          lc2 = ce.lc2;
          qVal = ce.qByBucket[k2];
        } else {
          lc2 = applyPlacement20(bAfter, n, p.rot, p.x, p.y, after2);
          const int sr2 = (lc2 == 0) ? std::max(0, std::min(static_cast<int>(bAfter.topNonEmptyRow),
                                                            static_cast<int>(p.y)))
                                     : 0;
          BoardKey key2{};
          const bool fits2 = encodeBoardKey(after2, key2, sr2);
          cid2 = fits2 ? index.find(key2) : INVALID_BOARD_ID;

          double qArr[MAX_DAS_BUCKETS] = {};
          if (cid2 != INVALID_BOARD_ID) {
            const double rew = REWARD_NORM_TETRIS[lc2];
            const double df = disc.f[lc2];
            if (hasStatRank && statRank->copyRow(cid2, rankRow)) {
              for (int kb2 = 0; kb2 < K; ++kb2) {
                qArr[kb2] = rew + df * expectedPieceValueAtBucket(rankRow, n, kb2, K, transProb);
              }
            } else if (hasNn) {
              evalNnRtRow(*boundaryNn, after2, K, rankRow);
              for (int kb2 = 0; kb2 < K; ++kb2) {
                qArr[kb2] = rew
                            + df
                                  * expectedPieceValueAtBucket(rankRow, n, kb2, K, transProb,
                                                               /*clampNonNeg=*/true);
              }
            } else {
              for (int kb2 = 0; kb2 < K; ++kb2) {
                qArr[kb2] = rew;
              }
            }
          }
          qVal = qArr[k2];
          if (cIdx >= 0 && numCached < DAS_MAX_LOCK_MOVES) {
            slot = static_cast<int16_t>(numCached++);
            scratch.slotOf[cIdx] = slot;
            scratch.touchedSlots[numTouched++] = static_cast<uint16_t>(cIdx);
            CachedCell2 &ce = cellCache[slot];
            ce.cid2 = cid2;
            ce.lc2 = lc2;
            for (int kb2 = 0; kb2 < K; ++kb2) {
              ce.qByBucket[kb2] = qArr[kb2];
            }
          }
        }

        if (cid2 == INVALID_BOARD_ID) {
          continue;
        }
        if (!foundAny
            || qVal > bestQ + 1e-12
            || (std::abs(qVal - bestQ) <= 1e-12
                && (cid2 < bestCid || (cid2 == bestCid && k2 > bestK2)))) {
          foundAny = true;
          bestQ = qVal;
          bestCid = cid2;
          bestLc2 = lc2;
          bestK2 = k2;
        }
      }

      if (foundAny) {
        const int o = rtValueIndex(n, kb, K);
        out.mask |= (1U << static_cast<unsigned>(o));
        out.packed[o] = packOutTb2Entry(bestCid, bestLc2, bestK2);
      }
    }

    for (int t = 0; t < numTouched; ++t) {
      scratch.slotOf[scratch.touchedSlots[t]] = -1;
    }
  }
}

// Serializes an OutTb2Entry with per-piece kb>0 deduplication against kb==0:
//   K == 2: uint32_t hdr = (tb2Mask & 0x3FFF) | (dupMask << 14), followed by unique uint32_t
//   entries K == 3: uint32_t tb2Mask + uint16_t dupMask, followed by unique uint32_t entries
inline void writeOutTb2Payload(std::vector<uint8_t> &outBuf, const OutTb2Entry &entry, int K) {
  uint16_t dupMask = 0U;
  for (int n = 0; n < NUM_PIECES; ++n) {
    const int o0 = rtValueIndex(n, 0, K);
    if (((entry.mask >> static_cast<unsigned>(o0)) & 1U) == 0U) {
      continue;
    }
    const uint32_t p0 = entry.packed[o0];
    for (int kb = 1; kb < K; ++kb) {
      const int okb = rtValueIndex(n, kb, K);
      if (((entry.mask >> static_cast<unsigned>(okb)) & 1U) != 0U && entry.packed[okb] == p0) {
        dupMask |= static_cast<uint16_t>(1U << static_cast<unsigned>(n * (K - 1) + (kb - 1)));
      }
    }
  }
  if (K == 2) {
    const uint32_t hdr = entry.mask | (static_cast<uint32_t>(dupMask) << (NUM_PIECES * 2));
    appendPod(outBuf, hdr);
  } else {
    appendPod(outBuf, entry.mask);
    appendPod(outBuf, dupMask);
  }
  uint32_t m = entry.mask;
  while (m != 0U) {
    const int o = __builtin_ctz(m);
    m &= (m - 1U);
    const int n = o / K;
    const int kb = o % K;
    if (kb > 0 && ((dupMask >> static_cast<unsigned>(n * (K - 1) + (kb - 1))) & 1U) != 0U) {
      continue;
    }
    appendPod(outBuf, entry.packed[o]);
  }
}

// Serializes one batch of boards into `outBuf`. When `termIndex != nullptr`, every lc >= 1 cell
// also stores its terminal-regime child ID (`uint32_t`) and computes outVals whenever either the
// current-regime child or the terminal-regime child is out-of-TB (supporting disjoint L18/L19
// state sets with exact Bellman/Soft-MC parity). When `enableOutTb2` is true, out-of-TB ply-1
// cells with `fitsKey` also record the best in-TB ply-2 re-entry `(cid2, lc2, k2)` per `(n, kb)`.
inline void encodeGraphBatch(const std::vector<BoardKey> &sortedKeys,
                             const std::vector<uint32_t> &dagOrder, size_t dagBegin, size_t dagEnd,
                             const FlatBoardIndex &index, const FlatBoardIndex *termIndex,
                             const DasRtMoveTables &tables, int K, const TinyDasNet *boundaryNn,
                             double boundaryMargin, float outBoundaryScale, bool enableOutTb2,
                             const FhStatRankTable *statRank,
                             const detail::TransitionProbMatrix &transProb, RtDecisionWorkspace &ws,
                             detail::SoftBoundaryCacheRt20 *cache, OutTb2Cache *tb2Cache,
                             OutTb2Scratch *tb2Scratch, std::vector<uint8_t> &outBuf,
                             bool &sawOutOverflow) {
  outBuf.clear();
  const int vpb = NUM_PIECES * K;
  const bool hasBoundary = (boundaryNn != nullptr && boundaryNn->isLoaded());
  const bool hasTerm = (termIndex != nullptr);
  const double invOutScale =
      (outBoundaryScale > 0.0f) ? (1.0 / static_cast<double>(outBoundaryScale)) : 0.0;
  const double maxOutVal = static_cast<double>(outBoundaryScale) * FH_QUANT_MAX;
  int reps[MAX_DAS_BUCKETS];
  for (int k = 0; k < K; ++k) {
    reps[k] = dasBucketRepresentativeCharge(k, K);
  }

  uint16_t afterRows[BOARD_ROWS];
  double cont[MAX_RT_VALUES_PER_BOARD];
  OutTb2Entry tb2Entry{};
  NnSoftBoundaryEvalRt20 nnEval{};
  nnEval.net = boundaryNn;
  nnEval.margin = boundaryMargin;

  for (size_t idx = dagBegin; idx < dagEnd; ++idx) {
    const uint32_t boardId = dagOrder[idx];
    const Board20 board = Board20::fromKey(sortedKeys[boardId]);
    appendPod(outBuf, boardId);

    for (int c = 0; c < NUM_PIECES; ++c) {
      ws.search(tables, board, c, reps, K);
      const int numCells = ws.numCells();
      assert(numCells >= 0 && numCells <= DAS_MAX_LOCK_MOVES);
      const bool wideEdges = (numCells > FH_NARROW_EDGE_MAX_CELLS || K > 2);
      const uint16_t pieceHdr =
          static_cast<uint16_t>(numCells) | (wideEdges ? FH_PIECE_WIDE_EDGES_BIT : uint16_t{0});
      appendPod(outBuf, pieceHdr);
      if (numCells == 0) {
        continue;
      }

      for (int i = 0; i < numCells; ++i) {
        const uint8_t lc = ws.computeAfterRows(board, c, i, afterRows);
        const RtDecisionWorkspace::Cell &cl = ws.cell(i);
        const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                        static_cast<int>(cl.y)))
                                 : 0;
        BoardKey afterKey{};
        const bool fitsKey = encodeBoardKey(afterRows, afterKey, sr);
        const uint32_t cid = fitsKey ? index.find(afterKey) : INVALID_BOARD_ID;
        const uint32_t tCid =
            (hasTerm && lc >= 1 && fitsKey) ? termIndex->find(afterKey) : INVALID_BOARD_ID;
#ifndef NDEBUG
        if (lc == 0 && cid != INVALID_BOARD_ID) {
          const int pcBefore = boardPopcount20(board);
          const int pcAfter = boardPopcount20(Board20::fromKey(afterKey));
          assert(pcAfter >= pcBefore + 2 && pcAfter <= pcBefore + 4);
        }
#endif
        const bool needOut =
            hasBoundary
            && fitsKey
            && (cid == INVALID_BOARD_ID || (hasTerm && lc >= 1 && tCid == INVALID_BOARD_ID));
        bool hasTb2Data = false;
        if (enableOutTb2 && fitsKey && cid == INVALID_BOARD_ID) {
          assert(tb2Scratch != nullptr);
          if (tb2Cache == nullptr || !tb2Cache->lookup(afterKey, tb2Entry)) {
            computeOutTb2ForBoard(afterRows, K, tables, index, statRank, boundaryNn, transProb,
                                  *tb2Scratch, tb2Entry);
            if (tb2Cache != nullptr) {
              tb2Cache->store(afterKey, tb2Entry);
            }
          }
          hasTb2Data = (tb2Entry.mask != 0U);
#ifndef NDEBUG
          if (lc == 0 && hasTb2Data) {
            const int pcBefore = boardPopcount20(board);
            uint32_t mChk = tb2Entry.mask;
            while (mChk != 0U) {
              const int o = __builtin_ctz(mChk);
              mChk &= (mChk - 1U);
              uint32_t c2 = 0;
              int lc2 = 0;
              int k2 = 0;
              unpackOutTb2Entry(tb2Entry.packed[o], c2, lc2, k2);
              if (lc2 == 0) {
                const int pcAfter2 = boardPopcount20(Board20::fromKey(sortedKeys[c2]));
                assert(pcAfter2 >= pcBefore + 4 && pcAfter2 <= pcBefore + 8);
              }
            }
          }
#endif
        }
        const uint8_t meta = static_cast<uint8_t>((lc & FH_CELL_LC_MASK)
                                                  | (needOut ? FH_CELL_HAS_OUT_BIT : 0U)
                                                  | (hasTb2Data ? FH_CELL_HAS_TB2_BIT : 0U));
        appendPod(outBuf, cid);
        appendPod(outBuf, meta);
        if (hasTerm && lc >= 1) {
          appendPod(outBuf, tCid);
        }
        if (needOut) {
          if (cache == nullptr || !cache->lookup(afterKey, cont, vpb)) {
            nnEval.evalRowRt(afterRows, K, cont);
            if (cache != nullptr) {
              cache->store(afterKey, cont, vpb);
            }
          }
          uint16_t qOut[MAX_RT_VALUES_PER_BOARD];
          for (int o = 0; o < vpb; ++o) {
            double u = (std::isfinite(cont[o]) && cont[o] > 0.0) ? cont[o] : 0.0;
            if (u > maxOutVal) {
              sawOutOverflow = true;
              u = maxOutVal;
            }
            qOut[o] = packFhValue(u, invOutScale);
          }
          const size_t off = outBuf.size();
          outBuf.resize(off + static_cast<size_t>(vpb) * sizeof(uint16_t));
          std::memcpy(outBuf.data() + off, qOut, static_cast<size_t>(vpb) * sizeof(uint16_t));
        }
        if (hasTb2Data) {
          writeOutTb2Payload(outBuf, tb2Entry, K);
        }
      }

      for (int s = 0; s < K; ++s) {
        const DasRtSearchResult &r = ws.result(s);
        const uint16_t numEarly = static_cast<uint16_t>(r.numEarlyMoves);
        const uint8_t numAdj = static_cast<uint8_t>(r.numAdjStates);
        const uint16_t totalAdj =
            (numAdj > 0) ? static_cast<uint16_t>(r.adjMoveOffset[numAdj]) : 0U;
        appendPod(outBuf, numEarly);
        appendPod(outBuf, numAdj);
        appendPod(outBuf, totalAdj);
        if (numAdj > 0) {
          for (int p = 0; p <= static_cast<int>(numAdj); ++p) {
            const uint16_t offVal = static_cast<uint16_t>(r.adjMoveOffset[p]);
            appendPod(outBuf, offVal);
          }
        }
        if (!wideEdges) {
          appendPackedEdges<uint8_t, 1>(outBuf, ws, s, r.earlyMoves, numEarly, K);
          appendPackedEdges<uint8_t, 1>(outBuf, ws, s, r.adjEdges, totalAdj, K);
        } else {
          appendPackedEdges<uint16_t, 2>(outBuf, ws, s, r.earlyMoves, numEarly, K);
          appendPackedEdges<uint16_t, 2>(outBuf, ws, s, r.adjEdges, totalAdj, K);
        }
      }
    }
  }
}

// Holds an opened SRFHGR01 transition graph (either in RAM or backed by a POSIX fd).
class FhGraphStore {
public:
  FhGraphStore() = default;
  FhGraphStore(const FhGraphStore &) = delete;
  FhGraphStore &operator=(const FhGraphStore &) = delete;
  ~FhGraphStore() { close(); }

  void close() noexcept {
#ifndef _WIN32
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
#endif
    if (!tempPath_.empty()) {
      std::error_code ec;
      std::filesystem::remove(tempPath_, ec);
      tempPath_.clear();
    }
    std::vector<uint8_t>().swap(ramData_);
    batches_.clear();
    for (auto &r : layerBatchRange_) {
      r = {0, 0};
    }
    header_ = {};
    totalBytes_ = 0;
    inRam_ = false;
    opened_ = false;
  }

  bool isOpen() const noexcept { return opened_; }
  bool isDisk() const noexcept { return opened_ && !inRam_; }
  const FhGraphHeader &header() const noexcept { return header_; }
  uint64_t totalBytes() const noexcept { return totalBytes_; }
  const std::vector<FhGraphBatchMeta> &batches() const noexcept { return batches_; }
  std::pair<size_t, size_t> layerRange(int popcount) const noexcept {
    assert(popcount >= 0 && popcount <= FH_MAX_POPCOUNT);
    return layerBatchRange_[static_cast<size_t>(popcount)];
  }

  // Zero-copy view for in-RAM graphs.
  const uint8_t *ramBatchPtr(size_t batchIdx) const noexcept {
    assert(opened_ && inRam_ && batchIdx < batches_.size());
    return ramData_.data() + batches_[batchIdx].byteOffset;
  }

  bool tryOpenExistingCache(const std::string &path, const FhGraphHeader &expected, bool &outExists,
                            std::string *errOut) {
    close();
    outExists = false;
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
      return true;
    }
    outExists = true;
#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      if (errOut)
        *errOut = "Failed to open existing FH graph cache: " + path;
      return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(FhGraphHeader))) {
      ::close(fd);
      if (errOut)
        *errOut = "Existing FH graph cache is too small or unreadable: " + path;
      return false;
    }
    const uint64_t fileSize = static_cast<uint64_t>(st.st_size);
    FhGraphHeader hdr{};
    if (!readAllAt(fd, &hdr, sizeof(hdr), 0, errOut)) {
      ::close(fd);
      return false;
    }
    if (std::memcmp(hdr.magic, FH_GRAPH_MAGIC, sizeof(FH_GRAPH_MAGIC)) != 0) {
      ::close(fd);
      if (errOut)
        *errOut = "Invalid or incomplete SRFHGR01 magic in graph cache: " + path;
      return false;
    }
    if (hdr.numBoards != expected.numBoards
        || hdr.keysHash != expected.keysHash
        || hdr.boundaryHash != expected.boundaryHash
        || hdr.terminalKeysHash != expected.terminalKeysHash
        || hdr.levelBand != expected.levelBand
        || hdr.numDasBuckets != expected.numDasBuckets
        || hdr.reactionTimeFrames != expected.reactionTimeFrames
        || hdr.moveFlags != expected.moveFlags
        || hdr.dpadGapFrames != expected.dpadGapFrames
        || hdr.rotGapFrames != expected.rotGapFrames
        || hdr.quicktapDelayFrames != expected.quicktapDelayFrames
        || hdr.graphFlags != expected.graphFlags
        || hdr.hasTerminalTb != expected.hasTerminalTb
        || hdr.outBoundaryScale != expected.outBoundaryScale
        || hdr.boundaryMargin != expected.boundaryMargin) {
      ::close(fd);
      if (errOut)
        *errOut = "FH graph cache metadata mismatch (state set, gravity, RT, K, terminal TB, "
                  "boundary NN, or OUT->TB2/rankTb differs): "
                  + path;
      return false;
    }
    const uint64_t dirBytes = static_cast<uint64_t>(hdr.numBatches) * sizeof(FhGraphBatchMeta);
    if (hdr.batchDirOffset != sizeof(FhGraphHeader)
        || !detail::rangeFitsInFile(hdr.batchDirOffset, dirBytes, fileSize)) {
      ::close(fd);
      if (errOut)
        *errOut = "Corrupt batch directory bounds in FH graph cache: " + path;
      return false;
    }
    std::vector<FhGraphBatchMeta> dir(hdr.numBatches);
    if (dirBytes > 0
        && !readAllAt(fd, dir.data(), static_cast<size_t>(dirBytes), hdr.batchDirOffset, errOut)) {
      ::close(fd);
      return false;
    }
    if (!validateAndIndexBatches(hdr, dir, fileSize, errOut)) {
      ::close(fd);
      return false;
    }
#ifdef F_NOCACHE
    if (hdr.numBoards >= FH_NOCACHE_MIN_BOARDS) {
      ::fcntl(fd, F_NOCACHE, 1);
    }
#endif
    fd_ = fd;
    header_ = hdr;
    batches_ = std::move(dir);
    totalBytes_ = fileSize;
    inRam_ = false;
    opened_ = true;
    return true;
#else
    (void)expected;
    if (errOut)
      *errOut = "Disk graph cache unsupported on Windows";
    return false;
#endif
  }

  bool build(const std::vector<BoardKey> &sortedKeys, const SolveFhConfig20 &cfg,
             const TinyDasNet *boundaryNn, const MappedFhDasTablebase *terminalTb,
             const MappedDasRtTablebase *rankTb, const DasRtMoveTables &tables,
             const FhGraphHeader &expectedHdr, std::string *errOut) {
    close();
    const bool hasCachePath = !cfg.graphCachePath.empty();
    const bool useRam =
        !hasCachePath && !cfg.forceDiskGraph && (sortedKeys.size() <= FH_IN_RAM_GRAPH_MAX_BOARDS);

    FlatBoardIndex index;
    if (!index.build(sortedKeys, errOut)) {
      return false;
    }
    FhStatRankTable statRank;
    struct RankTbEvictGuard {
      const MappedDasRtTablebase *tb = nullptr;
      ~RankTbEvictGuard() {
        if (tb != nullptr && tb->isLoaded()) {
          tb->adviseDontNeed();
        }
      }
    } rankEvictGuard{cfg.enableOutTb2 ? rankTb : nullptr};
    if (cfg.enableOutTb2 && rankTb != nullptr && rankTb->isLoaded()) {
      statRank.build(sortedKeys, rankTb, cfg.numDasBuckets, cfg.rngMode);
    }
    const detail::TransitionProbMatrix transProb = detail::buildTransitionProbMatrix(cfg.rngMode);
    std::unique_ptr<FlatBoardIndex> termIndex;
    if (terminalTb != nullptr) {
      termIndex = std::make_unique<FlatBoardIndex>();
      terminalTb->adviseSequentialKeys();
      const bool tOk = termIndex->buildFromAccessor(
          static_cast<size_t>(terminalTb->size()),
          [&](size_t i) noexcept { return terminalTb->keyAt(static_cast<uint64_t>(i)); }, errOut);
      terminalTb->adviseDontNeedKeys();
      if (!tOk) {
        return false;
      }
    }

    const DagPlan plan = buildDagPlan(sortedKeys);
    const size_t numBatches = plan.batches.size();

    FhGraphHeader hdr = expectedHdr;
    std::memcpy(hdr.magic, FH_GRAPH_WIP_MAGIC, sizeof(FH_GRAPH_WIP_MAGIC));
    hdr.numBatches = static_cast<uint32_t>(numBatches);
    hdr.batchDirOffset = sizeof(FhGraphHeader);
    std::vector<FhGraphBatchMeta> dir(numBatches);

    std::string buildTmpPath;
    int fd = -1;
    uint64_t writeOffset =
        sizeof(FhGraphHeader) + static_cast<uint64_t>(numBatches) * sizeof(FhGraphBatchMeta);

    auto cleanupBuild = [&]() noexcept {
#ifndef _WIN32
      if (fd >= 0) {
        ::close(fd);
        fd = -1;
      }
#endif
      if (!buildTmpPath.empty()) {
        std::error_code ec;
        std::filesystem::remove(buildTmpPath, ec);
        buildTmpPath.clear();
      }
      if (!tempPath_.empty()) {
        std::error_code ec;
        std::filesystem::remove(tempPath_, ec);
        tempPath_.clear();
      }
    };

    if (!useRam) {
#ifndef _WIN32
      static std::atomic<uint64_t> tmpSeq{0};
      const uint64_t seq = tmpSeq.fetch_add(1, std::memory_order_relaxed);
      if (hasCachePath) {
        const std::filesystem::path targetPath(cfg.graphCachePath);
        if (targetPath.has_parent_path()) {
          std::error_code ec;
          std::filesystem::create_directories(targetPath.parent_path(), ec);
        }
        buildTmpPath =
            cfg.graphCachePath + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);
        fd = ::open(buildTmpPath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
          if (errOut)
            *errOut = "Failed to create FH graph cache temp file "
                      + buildTmpPath
                      + ": "
                      + std::strerror(errno);
          return false;
        }
      } else {
        std::error_code ec;
        const std::filesystem::path tmpDir = std::filesystem::temp_directory_path(ec);
        const std::filesystem::path baseDir = ec ? std::filesystem::path(".") : tmpDir;
        std::string tmpl = (baseDir / "sr_fh_graph_XXXXXX").string();
        std::vector<char> pathBuf(tmpl.begin(), tmpl.end());
        pathBuf.push_back('\0');
        fd = ::mkstemp(pathBuf.data());
        if (fd < 0) {
          if (errOut)
            *errOut = "Failed to create temp FH graph file: " + std::string(std::strerror(errno));
          return false;
        }
        if (::unlink(pathBuf.data()) != 0) {
          tempPath_ = std::filesystem::path(pathBuf.data());
        }
      }
#ifdef F_NOCACHE
      if (sortedKeys.size() >= FH_NOCACHE_MIN_BOARDS) {
        ::fcntl(fd, F_NOCACHE, 1);
      }
#endif
      if (!writeAllAt(fd, &hdr, sizeof(hdr), 0, errOut)) {
        cleanupBuild();
        return false;
      }
#else
      if (errOut)
        *errOut = "Disk graph cache unsupported on Windows";
      return false;
#endif
    } else {
      ramData_.clear();
      writeOffset = 0;
    }

    const int threads = std::max(
        1, std::min(cfg.numThreads > 0
                        ? cfg.numThreads
                        : std::max(1, static_cast<int>(std::thread::hardware_concurrency())),
                    static_cast<int>(std::max<size_t>(1, numBatches))));
    const int K = cfg.numDasBuckets;
    const bool hasBoundary = (boundaryNn != nullptr && boundaryNn->isLoaded());

    // Persistent worker pool + double-buffered background writer for overlapped deterministic I/O.
    detail::PersistentWorkerPool pool(threads);
    std::vector<std::unique_ptr<RtDecisionWorkspace>> workspaces(static_cast<size_t>(threads));
    std::vector<std::unique_ptr<detail::SoftBoundaryCacheRt20>> caches(
        static_cast<size_t>(threads));
    std::vector<std::unique_ptr<OutTb2Cache>> tb2Caches(static_cast<size_t>(threads));
    std::vector<std::unique_ptr<OutTb2Scratch>> tb2Scratches(static_cast<size_t>(threads));
    std::array<std::vector<std::vector<uint8_t>>, 2> waveBufs;
    for (int p = 0; p < 2; ++p) {
      waveBufs[static_cast<size_t>(p)].resize(static_cast<size_t>(threads));
    }
    for (int t = 0; t < threads; ++t) {
      workspaces[static_cast<size_t>(t)] = std::make_unique<RtDecisionWorkspace>();
      if (hasBoundary) {
        caches[static_cast<size_t>(t)] = std::make_unique<detail::SoftBoundaryCacheRt20>();
      }
      if (cfg.enableOutTb2) {
        tb2Caches[static_cast<size_t>(t)] = std::make_unique<OutTb2Cache>();
        tb2Scratches[static_cast<size_t>(t)] = std::make_unique<OutTb2Scratch>();
      }
    }

    std::atomic<bool> sawOutOverflow{false};
    const auto t0 = std::chrono::steady_clock::now();
    size_t boardsDone = 0;
    size_t nextLogBoards = std::max<size_t>(250000, sortedKeys.size() / 10);

    // Background writer state for disk mode (writes wave w-1 while pool encodes wave w).
    struct PendingWrite {
      int bank = 0;
      size_t waveStart = 0;
      size_t waveCount = 0;
    };
    std::mutex wrMu;
    std::condition_variable wrCvWork;
    std::condition_variable wrCvDone;
    bool wrHasWork = false;
    bool wrStop = false;
    bool wrBankBusy[2] = {false, false};
    PendingWrite wrJob{};
    std::string wrErr;
    bool wrFailed = false;

    auto drainWaveSync = [&](int bank, size_t waveStart, size_t waveCount) -> bool {
      for (size_t slot = 0; slot < waveCount; ++slot) {
        const size_t bi = waveStart + slot;
        const PlannedBatch &pb = plan.batches[bi];
        const std::vector<uint8_t> &buf = waveBufs[static_cast<size_t>(bank)][slot];
        if (buf.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
          wrErr = "FH graph batch size exceeds uint32_t";
          return false;
        }
        dir[bi] = FhGraphBatchMeta{writeOffset, static_cast<uint32_t>(buf.size()),
                                   static_cast<uint32_t>(pb.popcount),
                                   static_cast<uint32_t>(pb.dagEnd - pb.dagBegin), 0U};
        if (useRam) {
          ramData_.insert(ramData_.end(), buf.begin(), buf.end());
          writeOffset += buf.size();
        } else {
          if (!buf.empty() && !writeAllAt(fd, buf.data(), buf.size(), writeOffset, &wrErr)) {
            return false;
          }
          writeOffset += buf.size();
        }
      }
      return true;
    };

    std::thread writerThread;
    if (!useRam && numBatches > 1) {
      writerThread = std::thread([&]() {
        while (true) {
          PendingWrite job{};
          {
            std::unique_lock<std::mutex> lk(wrMu);
            wrCvWork.wait(lk, [&]() { return wrHasWork || wrStop; });
            if (!wrHasWork && wrStop) {
              break;
            }
            job = wrJob;
            wrHasWork = false;
          }
          const bool ok = !wrFailed && drainWaveSync(job.bank, job.waveStart, job.waveCount);
          {
            std::lock_guard<std::mutex> lk(wrMu);
            if (!ok) {
              wrFailed = true;
            }
            wrBankBusy[job.bank] = false;
          }
          wrCvDone.notify_all();
        }
      });
    }

    int curBank = 0;
    bool buildAborted = false;
    for (size_t waveStart = 0; waveStart < numBatches; waveStart += static_cast<size_t>(threads)) {
      if (writerThread.joinable()) {
        std::unique_lock<std::mutex> lk(wrMu);
        wrCvDone.wait(lk, [&]() { return !wrBankBusy[curBank]; });
        if (wrFailed) {
          buildAborted = true;
          break;
        }
      }
      const size_t waveCount = std::min(static_cast<size_t>(threads), numBatches - waveStart);
      auto &bankBufs = waveBufs[static_cast<size_t>(curBank)];
      pool.run([&](int tid) {
        if (static_cast<size_t>(tid) >= waveCount)
          return;
        const PlannedBatch &pb = plan.batches[waveStart + static_cast<size_t>(tid)];
        bool localOverflow = false;
        encodeGraphBatch(
            sortedKeys, plan.dagOrder, pb.dagBegin, pb.dagEnd, index, termIndex.get(), tables, K,
            boundaryNn, cfg.boundaryMargin, cfg.outBoundaryScale, cfg.enableOutTb2,
            (statRank.tb != nullptr) ? &statRank : nullptr, transProb,
            *workspaces[static_cast<size_t>(tid)], caches[static_cast<size_t>(tid)].get(),
            tb2Caches[static_cast<size_t>(tid)].get(), tb2Scratches[static_cast<size_t>(tid)].get(),
            bankBufs[static_cast<size_t>(tid)], localOverflow);
        if (localOverflow) {
          sawOutOverflow.store(true, std::memory_order_relaxed);
        }
      });

      for (size_t slot = 0; slot < waveCount; ++slot) {
        const PlannedBatch &pb = plan.batches[waveStart + slot];
        boardsDone += (pb.dagEnd - pb.dagBegin);
      }

      if (writerThread.joinable()) {
        {
          std::unique_lock<std::mutex> lk(wrMu);
          wrCvDone.wait(lk, [&]() { return !wrHasWork; });
          if (wrFailed) {
            buildAborted = true;
            break;
          }
          wrBankBusy[curBank] = true;
          wrJob = PendingWrite{curBank, waveStart, waveCount};
          wrHasWork = true;
        }
        wrCvWork.notify_one();
        curBank ^= 1;
      } else {
        if (!drainWaveSync(curBank, waveStart, waveCount)) {
          wrFailed = true;
          buildAborted = true;
          break;
        }
      }

      if (cfg.verbose
          && sortedKeys.size() >= 250000
          && (boardsDone >= nextLogBoards || boardsDone == sortedKeys.size())) {
        const double sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("  [FH-graph] %zu/%zu boards (%.1f%%) | %.2f GB | %.1fs\n", boardsDone,
               sortedKeys.size(),
               100.0 * static_cast<double>(boardsDone) / static_cast<double>(sortedKeys.size()),
               static_cast<double>(writeOffset) / (1024.0 * 1024.0 * 1024.0), sec);
        fflush(stdout);
        nextLogBoards = boardsDone + std::max<size_t>(250000, sortedKeys.size() / 10);
      }
    }

    if (writerThread.joinable()) {
      {
        std::lock_guard<std::mutex> lk(wrMu);
        wrStop = true;
      }
      wrCvWork.notify_all();
      writerThread.join();
    }

    if (buildAborted || wrFailed) {
      if (errOut)
        *errOut = wrErr.empty() ? "FH graph build write failed" : wrErr;
      cleanupBuild();
      return false;
    }

    if (sawOutOverflow.load(std::memory_order_relaxed)) {
      if (errOut)
        *errOut = "Out-of-TB boundary NNUE value exceeded FH graph uint16_t scale ceiling";
      cleanupBuild();
      return false;
    }

    std::memcpy(hdr.magic, FH_GRAPH_MAGIC, sizeof(FH_GRAPH_MAGIC));
    if (!useRam) {
#ifndef _WIN32
      if (!dir.empty()
          && !writeAllAt(fd, dir.data(), dir.size() * sizeof(FhGraphBatchMeta), hdr.batchDirOffset,
                         errOut)) {
        cleanupBuild();
        return false;
      }
      if (!writeAllAt(fd, &hdr, sizeof(hdr), 0, errOut)) {
        cleanupBuild();
        return false;
      }
      if (hasCachePath) {
        if (::fsync(fd) != 0) {
          if (errOut)
            *errOut = std::string("fsync failed on FH graph cache: ") + std::strerror(errno);
          cleanupBuild();
          return false;
        }
        ::close(fd);
        fd = -1;
        std::error_code ec;
        std::filesystem::rename(buildTmpPath, cfg.graphCachePath, ec);
        if (ec) {
          if (errOut)
            *errOut = "Failed renaming FH graph cache temp file: " + ec.message();
          cleanupBuild();
          return false;
        }
        buildTmpPath.clear();
        fd = ::open(cfg.graphCachePath.c_str(), O_RDONLY);
        if (fd < 0) {
          if (errOut)
            *errOut = "Failed re-opening finalized FH graph cache: " + cfg.graphCachePath;
          return false;
        }
#ifdef F_NOCACHE
        if (sortedKeys.size() >= FH_NOCACHE_MIN_BOARDS) {
          ::fcntl(fd, F_NOCACHE, 1);
        }
#endif
      }
      fd_ = fd;
#endif
    }

    header_ = hdr;
    batches_ = std::move(dir);
    layerBatchRange_ = plan.layerBatchRange;
    totalBytes_ = writeOffset;
    inRam_ = useRam;
    opened_ = true;
    return true;
  }

  bool readBatch(size_t batchIdx, std::vector<uint8_t> &dst, std::string *errOut) const {
    assert(opened_ && batchIdx < batches_.size());
    const FhGraphBatchMeta &bm = batches_[batchIdx];
    dst.resize(bm.byteSize);
    if (bm.byteSize == 0) {
      return true;
    }
    if (inRam_) {
      std::memcpy(dst.data(), ramData_.data() + bm.byteOffset, bm.byteSize);
      return true;
    }
    return readAllAt(fd_, dst.data(), bm.byteSize, bm.byteOffset, errOut);
  }

private:
  bool validateAndIndexBatches(const FhGraphHeader &hdr, const std::vector<FhGraphBatchMeta> &dir,
                               uint64_t fileSize, std::string *errOut) {
    for (auto &r : layerBatchRange_) {
      r = {0, 0};
    }
    uint64_t totalBoards = 0;
    const uint64_t minOff =
        sizeof(FhGraphHeader) + static_cast<uint64_t>(hdr.numBatches) * sizeof(FhGraphBatchMeta);
    int prevPc = FH_MAX_POPCOUNT + 1;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(dir.size());
    for (size_t i = 0; i < dir.size(); ++i) {
      const FhGraphBatchMeta &bm = dir[i];
      if (bm.reserved != 0U || bm.popcount > static_cast<uint32_t>(FH_MAX_POPCOUNT)) {
        if (errOut)
          *errOut = "Invalid popcount/reserved in FH graph batch directory";
        return false;
      }
      const int pc = static_cast<int>(bm.popcount);
      if (pc > prevPc) {
        if (errOut)
          *errOut = "FH graph batches are not ordered by popcount descending";
        return false;
      }
      if (bm.byteOffset < minOff
          || !detail::rangeFitsInFile(bm.byteOffset, bm.byteSize, fileSize)) {
        if (errOut)
          *errOut = "FH graph batch byte range out of file bounds";
        return false;
      }
      if (bm.byteSize > 0) {
        ranges.emplace_back(bm.byteOffset, bm.byteOffset + bm.byteSize);
      }
      if (pc < prevPc) {
        layerBatchRange_[static_cast<size_t>(pc)] = {i, i + 1};
        prevPc = pc;
      } else {
        layerBatchRange_[static_cast<size_t>(pc)].second = i + 1;
      }
      totalBoards += bm.numBoards;
    }
    if (totalBoards != hdr.numBoards) {
      if (errOut)
        *errOut = "FH graph batch board count sum != header numBoards";
      return false;
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
      if (ranges[i].first < ranges[i - 1].second) {
        if (errOut)
          *errOut = "Overlapping batch byte ranges in FH graph cache";
        return false;
      }
    }
    return true;
  }

  FhGraphHeader header_{};
  std::vector<FhGraphBatchMeta> batches_;
  std::array<std::pair<size_t, size_t>, FH_MAX_POPCOUNT + 1> layerBatchRange_{};
  std::vector<uint8_t> ramData_;
  std::filesystem::path tempPath_;
  uint64_t totalBytes_ = 0;
  int fd_ = -1;
  bool inRam_ = false;
  bool opened_ = false;
};

// Templated narrow/wide edge evaluator using NEON-friendly bucket-major qBuf layout:
//   qBuf[((cl * K) + kb) * FH_QBUF_PIECE_STRIDE + n] for n in 0..6.
template <int K, bool WideEdges>
inline bool evalPackedBucketEdges(const uint8_t *&ptr, const uint8_t *end, int numCells,
                                  uint16_t numEarly, uint8_t numAdj, uint16_t totalAdj,
                                  const uint16_t *adjOffsets, const double *qBuf,
                                  const std::array<double, NUM_PIECES> &probs, double &outBestV,
                                  bool &outAny, std::string *errOut) noexcept {
  constexpr size_t EDGE_BYTES = WideEdges ? sizeof(uint16_t) : sizeof(uint8_t);
  constexpr int BUCKET_BITS = WideEdges ? 2 : 1;
  constexpr unsigned BUCKET_MASK = (1U << BUCKET_BITS) - 1U;
  const size_t totalBytes =
      (static_cast<size_t>(numEarly) + static_cast<size_t>(totalAdj)) * EDGE_BYTES;
  if (static_cast<size_t>(end - ptr) < totalBytes) {
    if (errOut)
      *errOut = "Truncated edge array in FH graph batch";
    return false;
  }
  const uint8_t *earlyBytes = ptr;
  const uint8_t *adjBytes = ptr + static_cast<size_t>(numEarly) * EDGE_BYTES;
  ptr += totalBytes;

  auto decodeEdge = [](const uint8_t *base, int idx, int &cl, int &kb) noexcept {
    if constexpr (WideEdges) {
      uint16_t packed = 0;
      std::memcpy(&packed, base + static_cast<size_t>(idx) * sizeof(uint16_t), sizeof(packed));
      cl = static_cast<int>(packed >> BUCKET_BITS);
      kb = static_cast<int>(packed & BUCKET_MASK);
    } else {
      const uint8_t packed = base[idx];
      cl = static_cast<int>(packed >> BUCKET_BITS);
      kb = static_cast<int>(packed & BUCKET_MASK);
    }
  };

  bool anyCand = false;
  double bestV = 0.0;
  for (int e = 0; e < static_cast<int>(numEarly); ++e) {
    int cl = 0, kb = 0;
    decodeEdge(earlyBytes, e, cl, kb);
    if (cl >= numCells || kb >= K) {
      if (errOut)
        *errOut = "Out-of-bounds early edge (cellIdx/bucket) in FH graph batch";
      return false;
    }
    const double *__restrict__ qRow =
        qBuf + static_cast<size_t>(cl * K + kb) * FH_QBUF_PIECE_STRIDE;
    double v = 0.0;
    for (int n = 0; n < NUM_PIECES; ++n) {
      v += probs[static_cast<size_t>(n)] * qRow[n];
    }
    if (!anyCand || v > bestV) {
      bestV = v;
      anyCand = true;
    }
  }

  alignas(16) double bestPerNext[FH_QBUF_PIECE_STRIDE];
  for (int p = 0; p < static_cast<int>(numAdj); ++p) {
    const int lo = static_cast<int>(adjOffsets[p]);
    const int hi = static_cast<int>(adjOffsets[p + 1]);
    if (lo >= hi)
      continue;
    int cl0 = 0, kb0 = 0;
    decodeEdge(adjBytes, lo, cl0, kb0);
    if (cl0 >= numCells || kb0 >= K) {
      if (errOut)
        *errOut = "Out-of-bounds adj edge (cellIdx/bucket) in FH graph batch";
      return false;
    }
    const double *__restrict__ q0 =
        qBuf + static_cast<size_t>(cl0 * K + kb0) * FH_QBUF_PIECE_STRIDE;
    for (int n = 0; n < NUM_PIECES; ++n) {
      bestPerNext[n] = q0[n];
    }
    for (int e = lo + 1; e < hi; ++e) {
      int cle = 0, kbe = 0;
      decodeEdge(adjBytes, e, cle, kbe);
      if (cle >= numCells || kbe >= K) {
        if (errOut)
          *errOut = "Out-of-bounds adj edge (cellIdx/bucket) in FH graph batch";
        return false;
      }
      const double *__restrict__ qe =
          qBuf + static_cast<size_t>(cle * K + kbe) * FH_QBUF_PIECE_STRIDE;
      for (int n = 0; n < NUM_PIECES; ++n) {
        if (qe[n] > bestPerNext[n]) {
          bestPerNext[n] = qe[n];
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
    }
  }

  outBestV = bestV;
  outAny = anyCand;
  return true;
}

// Evaluates one serialized batch for slice `curLines` with compile-time `K` (2 or 3) and
// `HasOutTb2`, using NEON-friendly bucket-major qBuf layout. Validates every decoded index
// against `numBoards`, `termNumBoards`, `numCells`, and `K` so hostile cached graphs cannot
// cause OOB accesses.
template <typename SliceValT, int K, bool HasOutTb2>
inline bool evalFhGraphBatchK(const uint8_t *data, size_t byteSize, uint32_t expectedBoards,
                              uint32_t numBoards, int curLines, int terminalLines,
                              bool hasTermInGraph, float outBoundaryScale,
                              const detail::TransitionProbMatrix &transProb,
                              const std::array<double, 5> &rewByLc,
                              const std::array<std::array<double, 5>, 5> &rew2ByLc1Lc2,
                              const std::array<FhOutBoundaryScale, 5> &outScaleByLc,
                              const std::array<SliceValT *, FH_RING_SLOTS_2PLY> &ringByDelta,
                              const MappedFhDasTablebase *terminalTb, std::vector<double> &qBuf,
                              std::string *errOut) {
  constexpr int vpb = NUM_PIECES * K;
  constexpr int dupBits = NUM_PIECES * (K - 1);
  const size_t needQ = static_cast<size_t>(DAS_MAX_LOCK_MOVES) * K * FH_QBUF_PIECE_STRIDE;
  if (qBuf.size() < needQ) {
    qBuf.resize(needQ, 0.0);
  }
  const uint8_t *ptr = data;
  const uint8_t *const end = data + byteSize;
  SliceValT *const curSlicePtr = ringByDelta[0];
  const uint64_t termNumBoards = (terminalTb != nullptr) ? terminalTb->size() : 0ULL;
  uint16_t rawOut[MAX_RT_VALUES_PER_BOARD];
  uint32_t tb2Packed[MAX_RT_VALUES_PER_BOARD];
  float termRow[MAX_RT_VALUES_PER_BOARD];
  uint16_t adjOffsets[DAS_MAX_ADJ_STATES + 1];

  auto fillCellFromRow = [&](int cellIdx, double rew, auto &&getVal) noexcept {
    double *base = qBuf.data() + static_cast<size_t>(cellIdx * K) * FH_QBUF_PIECE_STRIDE;
    for (int n = 0; n < NUM_PIECES; ++n) {
      for (int kb = 0; kb < K; ++kb) {
        base[kb * FH_QBUF_PIECE_STRIDE + n] = rew + getVal(n * K + kb);
      }
    }
  };
  auto fillCellRewOnly = [&](int cellIdx, double rew) noexcept {
    double *base = qBuf.data() + static_cast<size_t>(cellIdx * K) * FH_QBUF_PIECE_STRIDE;
    for (int kb = 0; kb < K; ++kb) {
      double *dst = base + kb * FH_QBUF_PIECE_STRIDE;
      for (int n = 0; n < NUM_PIECES; ++n) {
        dst[n] = rew;
      }
    }
  };

  for (uint32_t b = 0; b < expectedBoards; ++b) {
    uint32_t boardId = 0;
    if (!readPod(ptr, end, boardId) || boardId >= numBoards) {
      if (errOut)
        *errOut = "Truncated or out-of-range boardId in FH graph batch";
      return false;
    }
    SliceValT *const dstRow = curSlicePtr + static_cast<size_t>(boardId) * static_cast<size_t>(vpb);

    for (int c = 0; c < NUM_PIECES; ++c) {
      uint16_t pieceHdr = 0;
      if (!readPod(ptr, end, pieceHdr)) {
        if (errOut)
          *errOut = "Truncated pieceHdr in FH graph batch";
        return false;
      }
      const int numCells = static_cast<int>(pieceHdr & FH_PIECE_CELLS_MASK);
      const bool wideEdges = (pieceHdr & FH_PIECE_WIDE_EDGES_BIT) != 0U;
      if (numCells > DAS_MAX_LOCK_MOVES) {
        if (errOut)
          *errOut = "Corrupt numCells > DAS_MAX_LOCK_MOVES in FH graph batch";
        return false;
      }
      if (!wideEdges && (numCells > FH_NARROW_EDGE_MAX_CELLS || K > 2)) {
        if (errOut)
          *errOut = "Corrupt narrow edge flag for numCells > 128 or K > 2 in FH graph batch";
        return false;
      }
      if (numCells == 0) {
        for (int s = 0; s < K; ++s) {
          dstRow[rtValueIndex(c, s, K)] = static_cast<SliceValT>(0.0);
        }
        continue;
      }

      for (int i = 0; i < numCells; ++i) {
        uint32_t cid = INVALID_BOARD_ID;
        uint8_t meta = 0;
        if (!readPod(ptr, end, cid) || !readPod(ptr, end, meta)) {
          if (errOut)
            *errOut = "Truncated cell record in FH graph batch";
          return false;
        }
        if ((meta & ~FH_CELL_VALID_META_MASK) != 0U) {
          if (errOut)
            *errOut = "Corrupt reserved meta bits in FH graph batch";
          return false;
        }
        if (cid != INVALID_BOARD_ID && cid >= numBoards) {
          if (errOut)
            *errOut = "Out-of-range childId in FH graph batch";
          return false;
        }
        const int lc = static_cast<int>(meta & FH_CELL_LC_MASK);
        const bool hasOut = (meta & FH_CELL_HAS_OUT_BIT) != 0U;
        const bool hasTb2 = (meta & FH_CELL_HAS_TB2_BIT) != 0U;
        if (lc > 4) {
          if (errOut)
            *errOut = "Corrupt lc > 4 in FH graph batch";
          return false;
        }
        if (hasTb2 && (!HasOutTb2 || cid != INVALID_BOARD_ID)) {
          if (errOut)
            *errOut = "Unexpected OUT->TB2 cell payload in FH graph batch";
          return false;
        }
        uint32_t tCid = INVALID_BOARD_ID;
        if (hasTermInGraph && lc >= 1) {
          if (!readPod(ptr, end, tCid)) {
            if (errOut)
              *errOut = "Truncated terminal childId in FH graph batch";
            return false;
          }
          if (tCid != INVALID_BOARD_ID && static_cast<uint64_t>(tCid) >= termNumBoards) {
            if (errOut)
              *errOut = "Out-of-range terminal childId in FH graph batch";
            return false;
          }
        }
        if (hasOut) {
          const size_t outBytes = static_cast<size_t>(vpb) * sizeof(uint16_t);
          if (static_cast<size_t>(end - ptr) < outBytes) {
            if (errOut)
              *errOut = "Truncated outBoundary values in FH graph batch";
            return false;
          }
          std::memcpy(rawOut, ptr, outBytes);
          ptr += outBytes;
        }
        uint32_t tb2Mask = 0U;
        uint32_t tb2DupMask = 0U;
        if constexpr (HasOutTb2) {
          if (hasTb2) {
            if constexpr (K == 2) {
              uint32_t hdr = 0U;
              if (!readPod(ptr, end, hdr)) {
                if (errOut)
                  *errOut = "Truncated OUT->TB2 header in FH graph batch";
                return false;
              }
              tb2Mask = hdr & ((1U << vpb) - 1U);
              tb2DupMask = hdr >> vpb;
            } else {
              uint16_t rawDup = 0U;
              if (!readPod(ptr, end, tb2Mask) || !readPod(ptr, end, rawDup)) {
                if (errOut)
                  *errOut = "Truncated OUT->TB2 header in FH graph batch";
                return false;
              }
              tb2DupMask = static_cast<uint32_t>(rawDup);
            }
            if (tb2Mask == 0U || (tb2Mask >> vpb) != 0U || (tb2DupMask >> dupBits) != 0U) {
              if (errOut)
                *errOut = "Corrupt OUT->TB2 mask bits in FH graph batch";
              return false;
            }
            if (tb2DupMask != 0U) {
              uint32_t dm = tb2DupMask;
              while (dm != 0U) {
                const int db = __builtin_ctz(dm);
                dm &= (dm - 1U);
                const int dn = db / (K - 1);
                const int dkb = (db % (K - 1)) + 1;
                const uint32_t req = (1U << static_cast<unsigned>(rtValueIndex(dn, 0, K)))
                                     | (1U << static_cast<unsigned>(rtValueIndex(dn, dkb, K)));
                if ((tb2Mask & req) != req) {
                  if (errOut)
                    *errOut = "Corrupt OUT->TB2 dupMask bit without matching tb2Mask bits";
                  return false;
                }
              }
            }
            const int uniqueCount =
                __builtin_popcount(tb2Mask) - __builtin_popcount(static_cast<unsigned>(tb2DupMask));
            const size_t needBytes = static_cast<size_t>(uniqueCount) * sizeof(uint32_t);
            if (uniqueCount <= 0 || static_cast<size_t>(end - ptr) < needBytes) {
              if (errOut)
                *errOut = "Truncated OUT->TB2 entry array in FH graph batch";
              return false;
            }
            const int nextLinesPre = curLines + lc;
            uint32_t m = tb2Mask;
            while (m != 0U) {
              const int o = __builtin_ctz(m);
              m &= (m - 1U);
              const int n = o / K;
              const int kb = o % K;
              if (kb > 0
                  && ((tb2DupMask >> static_cast<unsigned>(n * (K - 1) + (kb - 1))) & 1U) != 0U) {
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
                if (errOut)
                  *errOut = "Out-of-range OUT->TB2 childId/lc2/k2 in FH graph batch";
                return false;
              }
              tb2Packed[o] = packed;
              if (nextLinesPre + lc2 < terminalLines) {
                const SliceValT *const prefRow =
                    ringByDelta[static_cast<size_t>(lc + lc2)]
                    + static_cast<size_t>(c2) * static_cast<size_t>(vpb);
                __builtin_prefetch(prefRow, 0, 1);
              }
            }
          }
        }

        const double rew = rewByLc[static_cast<size_t>(lc)];
        const int nextLines = curLines + lc;

        if (nextLines >= terminalLines) {
          if (terminalTb != nullptr && terminalTb->hasLineCount(nextLines)) {
            if (tCid != INVALID_BOARD_ID) {
              terminalTb->decodeRowForLine(nextLines, static_cast<uint64_t>(tCid), termRow);
              fillCellFromRow(i, rew,
                              [&](int o) noexcept { return static_cast<double>(termRow[o]); });
            } else if (hasOut && outScaleByLc[static_cast<size_t>(lc)].scalePts > 0.0) {
              const FhOutBoundaryScale &os = outScaleByLc[static_cast<size_t>(lc)];
              fillCellFromRow(i, rew, [&](int o) noexcept {
                const double u = static_cast<double>(unpackFhValue(rawOut[o], outBoundaryScale));
                return std::min(os.capPts, u * os.scalePts);
              });
            } else {
              fillCellRewOnly(i, rew);
            }
          } else {
            fillCellRewOnly(i, rew);
          }
          continue;
        }

        if (cid != INVALID_BOARD_ID) {
          const SliceValT *const childRow = ringByDelta[static_cast<size_t>(lc)]
                                            + static_cast<size_t>(cid) * static_cast<size_t>(vpb);
          fillCellFromRow(i, rew, [&](int o) noexcept { return static_cast<double>(childRow[o]); });
        } else {
          if (hasOut && outScaleByLc[static_cast<size_t>(lc)].scalePts > 0.0) {
            const FhOutBoundaryScale &os = outScaleByLc[static_cast<size_t>(lc)];
            fillCellFromRow(i, rew, [&](int o) noexcept {
              const double u = static_cast<double>(unpackFhValue(rawOut[o], outBoundaryScale));
              return std::min(os.capPts, u * os.scalePts);
            });
          } else {
            fillCellRewOnly(i, rew);
          }
          if constexpr (HasOutTb2) {
            if (hasTb2) {
              double *const base = qBuf.data() + static_cast<size_t>(i * K) * FH_QBUF_PIECE_STRIDE;
              double qTb2Kb0[NUM_PIECES] = {};
              uint32_t m = tb2Mask;
              while (m != 0U) {
                const int o = __builtin_ctz(m);
                m &= (m - 1U);
                const int n = o / K;
                const int kb = o % K;
                double qTb2 = 0.0;
                if (kb > 0
                    && ((tb2DupMask >> static_cast<unsigned>(n * (K - 1) + (kb - 1))) & 1U) != 0U) {
                  qTb2 = qTb2Kb0[n];
                } else {
                  uint32_t c2 = 0U;
                  int lc2 = 0;
                  int k2 = 0;
                  unpackOutTb2Entry(tb2Packed[o], c2, lc2, k2);
                  const int dLines = lc + lc2;
                  qTb2 = rew + rew2ByLc1Lc2[static_cast<size_t>(lc)][static_cast<size_t>(lc2)];
                  if (curLines + dLines < terminalLines) {
                    const SliceValT *const row2 =
                        ringByDelta[static_cast<size_t>(dLines)]
                        + static_cast<size_t>(c2) * static_cast<size_t>(vpb);
                    qTb2 += expectedPieceValueAtBucket(row2, n, k2, K, transProb);
                  }
                  if (kb == 0) {
                    qTb2Kb0[n] = qTb2;
                  }
                }
                double &slotQ = base[kb * FH_QBUF_PIECE_STRIDE + n];
                if (qTb2 > slotQ) {
                  slotQ = qTb2;
                }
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
        if (!readPod(ptr, end, numEarly)
            || !readPod(ptr, end, numAdj)
            || !readPod(ptr, end, totalAdj)) {
          if (errOut)
            *errOut = "Truncated bucket header in FH graph batch";
          return false;
        }
        if (numEarly > DAS_MAX_LOCK_MOVES
            || numAdj > DAS_MAX_ADJ_STATES
            || (numAdj == 0 && totalAdj != 0)) {
          if (errOut)
            *errOut = "Corrupt bucket header counts in FH graph batch";
          return false;
        }
        if (numAdj > 0) {
          const size_t offBytes = static_cast<size_t>(numAdj + 1) * sizeof(uint16_t);
          if (static_cast<size_t>(end - ptr) < offBytes) {
            if (errOut)
              *errOut = "Truncated adjOffsets in FH graph batch";
            return false;
          }
          std::memcpy(adjOffsets, ptr, offBytes);
          ptr += offBytes;
          if (adjOffsets[0] != 0 || adjOffsets[numAdj] != totalAdj) {
            if (errOut)
              *errOut = "Corrupt adjOffsets endpoints in FH graph batch";
            return false;
          }
          for (int p = 0; p < static_cast<int>(numAdj); ++p) {
            if (adjOffsets[p] > adjOffsets[p + 1]) {
              if (errOut)
                *errOut = "Non-monotonic adjOffsets in FH graph batch";
              return false;
            }
          }
        }

        double bestV = 0.0;
        bool anyCand = false;
        const bool okEdges =
            wideEdges ? evalPackedBucketEdges<K, true>(ptr, end, numCells, numEarly, numAdj,
                                                       totalAdj, adjOffsets, qBuf.data(), probs,
                                                       bestV, anyCand, errOut)
                      : evalPackedBucketEdges<K, false>(ptr, end, numCells, numEarly, numAdj,
                                                        totalAdj, adjOffsets, qBuf.data(), probs,
                                                        bestV, anyCand, errOut);
        if (!okEdges) {
          return false;
        }
        dstRow[rtValueIndex(c, s, K)] = static_cast<SliceValT>(anyCand ? bestV : 0.0);
      }
    }
  }
  if (ptr != end) {
    if (errOut)
      *errOut = "Trailing unread bytes in FH graph batch";
    return false;
  }
  return true;
}

template <typename SliceValT>
inline bool evalFhGraphBatch(const uint8_t *data, size_t byteSize, uint32_t expectedBoards,
                             uint32_t numBoards, int curLines, int terminalLines, int K,
                             bool hasTermInGraph, bool hasOutTb2InGraph, float outBoundaryScale,
                             const detail::TransitionProbMatrix &transProb,
                             const std::array<double, 5> &rewByLc,
                             const std::array<std::array<double, 5>, 5> &rew2ByLc1Lc2,
                             const std::array<FhOutBoundaryScale, 5> &outScaleByLc,
                             const std::array<SliceValT *, FH_RING_SLOTS_2PLY> &ringByDelta,
                             const MappedFhDasTablebase *terminalTb, std::vector<double> &qBuf,
                             std::string *errOut) {
  if (K == 2) {
    return hasOutTb2InGraph
               ? evalFhGraphBatchK<SliceValT, 2, true>(
                     data, byteSize, expectedBoards, numBoards, curLines, terminalLines,
                     hasTermInGraph, outBoundaryScale, transProb, rewByLc, rew2ByLc1Lc2,
                     outScaleByLc, ringByDelta, terminalTb, qBuf, errOut)
               : evalFhGraphBatchK<SliceValT, 2, false>(
                     data, byteSize, expectedBoards, numBoards, curLines, terminalLines,
                     hasTermInGraph, outBoundaryScale, transProb, rewByLc, rew2ByLc1Lc2,
                     outScaleByLc, ringByDelta, terminalTb, qBuf, errOut);
  }
  return hasOutTb2InGraph ? evalFhGraphBatchK<SliceValT, 3, true>(
                                data, byteSize, expectedBoards, numBoards, curLines, terminalLines,
                                hasTermInGraph, outBoundaryScale, transProb, rewByLc, rew2ByLc1Lc2,
                                outScaleByLc, ringByDelta, terminalTb, qBuf, errOut)
                          : evalFhGraphBatchK<SliceValT, 3, false>(
                                data, byteSize, expectedBoards, numBoards, curLines, terminalLines,
                                hasTermInGraph, outBoundaryScale, transProb, rewByLc, rew2ByLc1Lc2,
                                outScaleByLc, ringByDelta, terminalTb, qBuf, errOut);
}

// Same mod-4 phase Pass-0 estimate of E[V(0, full, curLines)] for lc == 0 boundary scaling,
// avoiding the cross-phase dp(L)/dp(L+1) sawtooth overshoot on Tetris-aligned L === 1 (mod 4)
// slices before self-consistent refinement converges. Returns MISSING_BOARD_VALUE if no
// same-phase higher slice is solved yet.
inline double estimateInitialLc0EmptyVal(int curLines, int terminalLines,
                                         const std::vector<double> &solvedEmptyByLine,
                                         double emptyPlus1, double terminalHandoffMax) noexcept {
  if (curLines < 0) {
    return MISSING_BOARD_VALUE;
  }
  const size_t idx4 = static_cast<size_t>(curLines + 4);
  if (idx4 >= solvedEmptyByLine.size()) {
    return MISSING_BOARD_VALUE;
  }
  const double e4 = solvedEmptyByLine[idx4];
  if (!(e4 > 0.0) || !std::isfinite(e4)) {
    return MISSING_BOARD_VALUE;
  }
  const double dpCur = fhTheoreticalMaxScore(curLines, terminalLines, terminalHandoffMax);
  double est0 = MISSING_BOARD_VALUE;
  const size_t idx8 = static_cast<size_t>(curLines + 8);
  const size_t idx12 = static_cast<size_t>(curLines + 12);
  if (idx8 < solvedEmptyByLine.size()) {
    const double e8 = solvedEmptyByLine[idx8];
    if (e8 > 0.0 && std::isfinite(e8)) {
      if (idx12 < solvedEmptyByLine.size()) {
        const double e12 = solvedEmptyByLine[idx12];
        if (e12 > 0.0 && std::isfinite(e12)) {
          // 3-point quadratic same-phase extrapolation removes O(h^2) concavity bias.
          est0 = 3.0 * e4 - 3.0 * e8 + e12;
        }
      }
      if (!(est0 > 0.0) || !std::isfinite(est0)) {
        est0 = 2.0 * e4 - e8;
      }
    }
  }
  if (!(est0 > 0.0) || !std::isfinite(est0)) {
    const double dp4 = fhTheoreticalMaxScore(curLines + 4, terminalLines, terminalHandoffMax);
    est0 = e4 + FH_FALLBACK_SCORING_EFFICIENCY * std::max(0.0, dpCur - dp4);
  }
  if (emptyPlus1 > 0.0 && std::isfinite(emptyPlus1)) {
    est0 = std::max(emptyPlus1, est0);
  }
  if (dpCur > 0.0 && std::isfinite(dpCur)) {
    est0 = std::min(est0, dpCur);
  }
  return (est0 > 0.0 && std::isfinite(est0)) ? est0 : MISSING_BOARD_VALUE;
}

struct FhDiskStreamSlot {
  size_t batchIdx = 0;
  std::vector<uint8_t> data;
};

// Executes one full popcount-descending DAG pass (pc = 200..0) for slice `curLines`, overwriting
// `ringByDelta[0]` unconditionally for every board.
template <typename SliceValT>
inline bool runFhSlicePopcountSweep(
    const FhGraphStore &graph, uint32_t numBoardsU32, int curLines, int terminalLines, int K,
    bool hasTermInGraph, bool hasOutTb2InGraph, float outBoundaryScale,
    const detail::TransitionProbMatrix &transProb, const std::array<double, 5> &rewByLc,
    const std::array<std::array<double, 5>, 5> &rew2ByLc1Lc2,
    const std::array<FhOutBoundaryScale, 5> &outScaleByLc,
    const std::array<SliceValT *, FH_RING_SLOTS_2PLY> &ringByDelta,
    const MappedFhDasTablebase *terminalTb, int threads, detail::PersistentWorkerPool &pool,
    std::vector<std::vector<double>> &workerQBufs, std::vector<std::string> &workerErrs,
    std::vector<FhDiskStreamSlot> &slotPool, std::string &errOut) {
  for (int pc = FH_MAX_POPCOUNT; pc >= 0; --pc) {
    const std::pair<size_t, size_t> layerRange = graph.layerRange(pc);
    const size_t bStart = layerRange.first;
    const size_t bEnd = layerRange.second;
    if (bStart >= bEnd)
      continue;
    std::fill(workerErrs.begin(), workerErrs.end(), std::string());

    if (!graph.isDisk()) {
      std::atomic<size_t> nextBatch{bStart};
      pool.run([&](int tid) {
        auto &qBuf = workerQBufs[static_cast<size_t>(tid)];
        std::string localErr;
        while (true) {
          const size_t bi = nextBatch.fetch_add(1, std::memory_order_relaxed);
          if (bi >= bEnd)
            break;
          const FhGraphBatchMeta &bm = graph.batches()[bi];
          if (!evalFhGraphBatch<SliceValT>(
                  graph.ramBatchPtr(bi), bm.byteSize, bm.numBoards, numBoardsU32, curLines,
                  terminalLines, K, hasTermInGraph, hasOutTb2InGraph, outBoundaryScale, transProb,
                  rewByLc, rew2ByLc1Lc2, outScaleByLc, ringByDelta, terminalTb, qBuf, &localErr)) {
            workerErrs[static_cast<size_t>(tid)] = std::move(localErr);
            break;
          }
        }
      });
    } else if (threads == 1 || (bEnd - bStart) == 1) {
      for (size_t bi = bStart; bi < bEnd; ++bi) {
        if (!graph.readBatch(bi, slotPool[0].data, &errOut)) {
          return false;
        }
        const FhGraphBatchMeta &bm = graph.batches()[bi];
        if (!evalFhGraphBatch<SliceValT>(slotPool[0].data.data(), slotPool[0].data.size(),
                                         bm.numBoards, numBoardsU32, curLines, terminalLines, K,
                                         hasTermInGraph, hasOutTb2InGraph, outBoundaryScale,
                                         transProb, rewByLc, rew2ByLc1Lc2, outScaleByLc,
                                         ringByDelta, terminalTb, workerQBufs[0], &errOut)) {
          return false;
        }
      }
    } else {
      // Overlapped sequential reader (tid == 0) + continuous worker pool (tid == 1..threads-1)
      // across the entire popcount layer [bStart, bEnd), eliminating per-wave barriers and I/O
      // stalls.
      std::mutex qMu;
      std::condition_variable cvReady;
      std::condition_variable cvFree;
      std::deque<size_t> freeSlots;
      std::deque<size_t> readySlots;
      for (size_t s = 0; s < slotPool.size(); ++s) {
        freeSlots.push_back(s);
      }
      bool readerDone = false;
      std::atomic<bool> anyErr{false};

      pool.run([&](int tid) {
        if (tid == 0) {
          std::string rErr;
          for (size_t bi = bStart; bi < bEnd && !anyErr.load(std::memory_order_relaxed); ++bi) {
            size_t sIdx = 0;
            {
              std::unique_lock<std::mutex> lk(qMu);
              cvFree.wait(lk, [&]() {
                return !freeSlots.empty() || anyErr.load(std::memory_order_relaxed);
              });
              if (anyErr.load(std::memory_order_relaxed))
                break;
              sIdx = freeSlots.front();
              freeSlots.pop_front();
            }
            if (!graph.readBatch(bi, slotPool[sIdx].data, &rErr)) {
              workerErrs[0] = std::move(rErr);
              anyErr.store(true, std::memory_order_relaxed);
              std::lock_guard<std::mutex> lk(qMu);
              freeSlots.push_back(sIdx);
              break;
            }
            slotPool[sIdx].batchIdx = bi;
            {
              std::lock_guard<std::mutex> lk(qMu);
              readySlots.push_back(sIdx);
            }
            cvReady.notify_one();
          }
          {
            std::lock_guard<std::mutex> lk(qMu);
            readerDone = true;
          }
          cvReady.notify_all();
        } else {
          auto &qBuf = workerQBufs[static_cast<size_t>(tid)];
          std::string wErr;
          while (true) {
            size_t sIdx = 0;
            {
              std::unique_lock<std::mutex> lk(qMu);
              cvReady.wait(lk, [&]() {
                return !readySlots.empty() || readerDone || anyErr.load(std::memory_order_relaxed);
              });
              if (anyErr.load(std::memory_order_relaxed))
                break;
              if (readySlots.empty()) {
                if (readerDone)
                  break;
                continue;
              }
              sIdx = readySlots.front();
              readySlots.pop_front();
            }
            const size_t bi = slotPool[sIdx].batchIdx;
            const FhGraphBatchMeta &bm = graph.batches()[bi];
            const bool ok = evalFhGraphBatch<SliceValT>(
                slotPool[sIdx].data.data(), slotPool[sIdx].data.size(), bm.numBoards, numBoardsU32,
                curLines, terminalLines, K, hasTermInGraph, hasOutTb2InGraph, outBoundaryScale,
                transProb, rewByLc, rew2ByLc1Lc2, outScaleByLc, ringByDelta, terminalTb, qBuf,
                &wErr);
            {
              std::lock_guard<std::mutex> lk(qMu);
              freeSlots.push_back(sIdx);
            }
            cvFree.notify_one();
            if (!ok) {
              workerErrs[static_cast<size_t>(tid)] = std::move(wErr);
              anyErr.store(true, std::memory_order_relaxed);
              cvFree.notify_all();
              cvReady.notify_all();
              break;
            }
          }
        }
      });
    }

    for (const std::string &we : workerErrs) {
      if (!we.empty()) {
        errOut = we;
        return false;
      }
    }
  }
  return true;
}

template <typename SliceValT>
inline bool runFhSliceSweep(const std::vector<BoardKey> &sortedKeys, const SolveFhConfig20 &cfg,
                            const FhGraphStore &graph, const MappedFhDasTablebase *terminalTb,
                            const std::string &outPath, SolveFhResult20 &res) {
  const size_t n = sortedKeys.size();
  const uint32_t numBoardsU32 = static_cast<uint32_t>(n);
  const int K = cfg.numDasBuckets;
  const int vpb = NUM_PIECES * K;
  const size_t sliceElems = n * static_cast<size_t>(vpb);
  const int numSlices = cfg.maxLines - cfg.minLines + 1;
  const int threads = std::max(
      1, cfg.numThreads > 0 ? cfg.numThreads
                            : std::max(1, static_cast<int>(std::thread::hardware_concurrency())));

  size_t emptyIdx = n;
  {
    const auto it = std::lower_bound(sortedKeys.begin(), sortedKeys.end(), EMPTY_BOARD_KEY);
    if (it != sortedKeys.end() && *it == EMPTY_BOARD_KEY) {
      emptyIdx = static_cast<size_t>(it - sortedKeys.begin());
    }
  }

  TablebaseHeaderFh tbHdr{};
  tbHdr.rngMode = static_cast<uint32_t>(cfg.rngMode);
  tbHdr.levelBand = static_cast<uint32_t>(cfg.levelBand);
  tbHdr.minLines = static_cast<uint32_t>(cfg.minLines);
  tbHdr.maxLines = static_cast<uint32_t>(cfg.maxLines);
  tbHdr.terminalLines = static_cast<uint32_t>(cfg.terminalLines);
  tbHdr.numDasBuckets = static_cast<uint32_t>(K);
  fillHeaderFhMoveFields(tbHdr, cfg.move);

  FhTablebaseWriter writer;
  std::string err;
  if (!writer.open(outPath, sortedKeys, tbHdr, static_cast<uint32_t>(numSlices), &err)) {
    res.error = err;
    return false;
  }

  const bool hasBoundary = (graph.header().graphFlags & FH_GRAPH_FLAG_BOUNDARY_NN) != 0U;
  const bool hasOutTb2InGraph = (graph.header().graphFlags & FH_GRAPH_FLAG_OUT_TB2) != 0U;
  const bool hasTermInGraph = (graph.header().hasTerminalTb != 0U);
  const float outBoundaryScale = graph.header().outBoundaryScale;
  const int ringSize = hasOutTb2InGraph ? FH_RING_SLOTS_2PLY : FH_RING_SLOTS_1PLY;

  // Allocate only the ring slots L % ringSize actually touched by [minLines .. maxLines].
  // Standard 1-ply needs 5 slots (L..L+4); OUT->TB2 needs 9 slots (L..L+8 for lc1 + lc2 <= 8).
  std::array<std::vector<SliceValT>, FH_RING_SLOTS_2PLY> vRing;
  std::array<SliceValT *, FH_RING_SLOTS_2PLY> ringPtrs{};
  for (int l = cfg.minLines; l <= cfg.maxLines; ++l) {
    const size_t slot = static_cast<size_t>(l % ringSize);
    if (vRing[slot].empty() && sliceElems > 0) {
      vRing[slot].assign(sliceElems, static_cast<SliceValT>(0.0));
      ringPtrs[slot] = vRing[slot].data();
    }
  }

  const detail::TransitionProbMatrix transProb = detail::buildTransitionProbMatrix(cfg.rngMode);
  std::array<double, NUM_PIECES> openProbs{};
  for (int c = 0; c < NUM_PIECES; ++c) {
    openProbs[static_cast<size_t>(c)] = openingPieceProb(cfg.rngMode, c);
  }

  const double terminalHandoffMax = fhTerminalHandoffMax(terminalTb, cfg.terminalLines);
  std::vector<double> solvedEmptyByLine(static_cast<size_t>(cfg.terminalLines + 5),
                                        MISSING_BOARD_VALUE);
  if (terminalTb != nullptr && terminalTb->isLoaded()) {
    terminalTb->adviseRandom();
    for (int l = cfg.terminalLines; l < cfg.terminalLines + 4; ++l) {
      if (terminalTb->hasLineCount(l)) {
        solvedEmptyByLine[static_cast<size_t>(l)] = terminalTb->emptyBoardValueAt(l);
      }
    }
  }

  detail::PersistentWorkerPool pool(threads);
  std::vector<std::vector<double>> workerQBufs(static_cast<size_t>(threads));
  for (int t = 0; t < threads; ++t) {
    workerQBufs[static_cast<size_t>(t)].resize(
        static_cast<size_t>(DAS_MAX_LOCK_MOVES) * static_cast<size_t>(K) * FH_QBUF_PIECE_STRIDE,
        0.0);
  }
  std::vector<std::string> workerErrs(static_cast<size_t>(threads));

  // Bounded ring of batch buffers for overlapped disk reader + worker evaluation.
  const size_t streamSlots = static_cast<size_t>(threads) + 4;
  std::vector<FhDiskStreamSlot> slotPool(streamSlots);

  struct ThreadMaxStat {
    double maxV = -1.0;
    size_t maxB = 0;
    int maxC = 0;
    int maxK = 0;
    bool badVal = false;
  };
  std::vector<ThreadMaxStat> threadMax(static_cast<size_t>(threads));

  const auto tSolve0 = std::chrono::steady_clock::now();
  res.slices.clear();
  res.slices.reserve(static_cast<size_t>(numSlices));
  bool releasedTerminalMmap = false;

  for (int curLines = cfg.maxLines; curLines >= cfg.minLines; --curLines) {
    const auto tSlice0 = std::chrono::steady_clock::now();
    if (terminalTb != nullptr && !releasedTerminalMmap && curLines < cfg.terminalLines - 4) {
      terminalTb->adviseDontNeed();
      releasedTerminalMmap = true;
    }

    std::array<double, 5> rewByLc{};
    std::array<std::array<double, 5>, 5> rew2ByLc1Lc2{};
    std::array<FhOutBoundaryScale, 5> outScaleByLc{};
    std::array<SliceValT *, FH_RING_SLOTS_2PLY> ringByDelta{};
    const double emptyPlus1 = solvedEmptyByLine[static_cast<size_t>(curLines + 1)];
    for (int d = 0; d < FH_RING_SLOTS_2PLY; ++d) {
      const int nl = curLines + d;
      ringByDelta[static_cast<size_t>(d)] =
          (nl < cfg.terminalLines) ? ringPtrs[static_cast<size_t>(nl % ringSize)] : nullptr;
    }
    const double dpCur = fhTheoreticalMaxScore(curLines, cfg.terminalLines, terminalHandoffMax);
    for (int lc = 0; lc <= 4; ++lc) {
      rewByLc[static_cast<size_t>(lc)] = fhRewardAtLines18Start(curLines, lc);
      const int nl = curLines + lc;
      for (int lc2 = 0; lc2 <= 4; ++lc2) {
        rew2ByLc1Lc2[static_cast<size_t>(lc)][static_cast<size_t>(lc2)] =
            fhRewardAtLines18Start(nl, lc2);
      }
      if (hasBoundary) {
        if (nl < cfg.terminalLines) {
          double emptyAtNext = solvedEmptyByLine[static_cast<size_t>(nl)];
          if (lc == 0 && !(emptyAtNext >= 0.0)) {
            emptyAtNext = estimateInitialLc0EmptyVal(curLines, cfg.terminalLines, solvedEmptyByLine,
                                                     emptyPlus1, terminalHandoffMax);
          }
          outScaleByLc[static_cast<size_t>(lc)] =
              fhComputeOutBoundaryScale(curLines, lc, cfg.terminalLines, emptyAtNext, emptyPlus1,
                                        cfg.statEmptyVal, cfg.boundaryMargin, terminalHandoffMax);
        } else {
          outScaleByLc[static_cast<size_t>(lc)] = fhComputeTerminalOutBoundaryScale(
              terminalTb, nl, cfg.statEmptyVal, cfg.boundaryMargin);
        }
      }
    }

    // Sweep popcount layers strictly descending (200 down to 0). When a soft boundary NNUE is
    // active and EMPTY_BOARD_KEY is present, refine lc == 0's boundary scale self-consistently
    // (with secant/Aitken acceleration) so E_est(L) matches solved E[V(0, full, L)].
    static constexpr int MAX_LC0_REFINE_PASSES = 8;
    static constexpr double LC0_CONVERGE_REL_TOL = 1e-3;
    const int maxSlicePasses = (hasBoundary && emptyIdx < n) ? MAX_LC0_REFINE_PASSES : 1;
    const std::vector<SliceValT> &curSlice = vRing[static_cast<size_t>(curLines % ringSize)];
    double emptyVal = MISSING_BOARD_VALUE;
    int lc0Passes = 0;
    double prevUsedEst = -1.0;
    double prevEmptyVal = -1.0;

    for (int slicePass = 0; slicePass < maxSlicePasses; ++slicePass) {
      lc0Passes = slicePass + 1;
      if (!runFhSlicePopcountSweep<SliceValT>(
              graph, numBoardsU32, curLines, cfg.terminalLines, K, hasTermInGraph, hasOutTb2InGraph,
              outBoundaryScale, transProb, rewByLc, rew2ByLc1Lc2, outScaleByLc, ringByDelta,
              terminalTb, threads, pool, workerQBufs, workerErrs, slotPool, err)) {
        res.error = err;
        writer.abort();
        return false;
      }

      emptyVal = MISSING_BOARD_VALUE;
      if (emptyIdx < n) {
        double acc = 0.0;
        const SliceValT *eRow = &curSlice[emptyIdx * static_cast<size_t>(vpb)];
        for (int c = 0; c < NUM_PIECES; ++c) {
          acc += openProbs[static_cast<size_t>(c)]
                 * static_cast<double>(eRow[rtValueIndex(c, K - 1, K)]);
        }
        emptyVal = acc;
      }

      if (slicePass + 1 >= maxSlicePasses || emptyIdx >= n || !std::isfinite(emptyVal)) {
        break;
      }
      const double usedEst = outScaleByLc[0].scalePts * cfg.statEmptyVal;
      const double relDiff =
          std::abs(emptyVal - usedEst) / std::max(1.0, std::max(emptyVal, usedEst));
      if (relDiff <= LC0_CONVERGE_REL_TOL) {
        break;
      }
      double nextEst = std::max(0.0, emptyVal);
      if (slicePass >= 1) {
        const double dx = usedEst - prevUsedEst;
        if (std::abs(dx) > 1e-3) {
          const double slope = (emptyVal - prevEmptyVal) / dx;
          // Secant / Aitken jump for monotone contraction F(x) ~= R + s*x (0 < s < 1).
          if (std::isfinite(slope) && slope > 0.05 && slope < 0.98) {
            const double xSec = usedEst + (emptyVal - usedEst) / (1.0 - slope);
            if (std::isfinite(xSec)) {
              nextEst = (dpCur > 0.0 && std::isfinite(dpCur)) ? std::clamp(xSec, 0.0, dpCur)
                                                              : std::max(0.0, xSec);
            }
          }
        }
      }
      prevUsedEst = usedEst;
      prevEmptyVal = emptyVal;
      outScaleByLc[0] =
          fhComputeOutBoundaryScale(curLines, 0, cfg.terminalLines, nextEst, emptyPlus1,
                                    cfg.statEmptyVal, cfg.boundaryMargin, terminalHandoffMax);
    }
    solvedEmptyByLine[static_cast<size_t>(curLines)] = emptyVal;

    // Parallel unmasked (maxV, maxB, maxC, maxK) + non-finite validation pass.
    std::fill(threadMax.begin(), threadMax.end(), ThreadMaxStat{});
    pool.runSubrange(0, n, 4096, [&](int tid, size_t bLo, size_t bHi) {
      ThreadMaxStat st{};
      for (size_t b = bLo; b < bHi; ++b) {
        const SliceValT *row = &curSlice[b * static_cast<size_t>(vpb)];
        for (int c = 0; c < NUM_PIECES; ++c) {
          for (int k = 0; k < K; ++k) {
            const double v = static_cast<double>(row[rtValueIndex(c, k, K)]);
            if (!std::isfinite(v) || v < 0.0) {
              st.badVal = true;
              threadMax[static_cast<size_t>(tid)] = st;
              return;
            }
            if (v > st.maxV) {
              st.maxV = v;
              st.maxB = b;
              st.maxC = c;
              st.maxK = k;
            }
          }
        }
      }
      threadMax[static_cast<size_t>(tid)] = st;
    });

    double maxV = -1.0;
    size_t maxB = 0;
    int maxC = 0;
    int maxK = 0;
    for (const ThreadMaxStat &st : threadMax) {
      if (st.badVal) {
        res.error = "Non-finite or negative value solved at slice L=" + std::to_string(curLines);
        writer.abort();
        return false;
      }
      if (st.maxV > maxV) {
        maxV = st.maxV;
        maxB = st.maxB;
        maxC = st.maxC;
        maxK = st.maxK;
      }
    }
    if (maxV < 0.0) {
      maxV = 0.0;
    }

    FhSliceMeta writtenMeta{};
    if (!writer.writeSlice(static_cast<uint32_t>(curLines), curSlice, emptyVal, &writtenMeta, &err,
                           /*precomputedMaxV=*/maxV)) {
      res.error = err;
      writer.abort();
      return false;
    }

    FhSliceSummary20 sum{};
    sum.lineCount = curLines;
    sum.emptyBoardValue = emptyVal;
    sum.maxValue = maxV;
    sum.theoreticalMax = dpCur;
    sum.exceedsTheoreticalMax = (maxV > sum.theoreticalMax + 1e-2);
    sum.maxBoardIdx = static_cast<uint64_t>(maxB);
    sum.maxPiece = maxC;
    sum.maxBucket = maxK;
    if (n > 0) {
      const Board20 mb = Board20::fromKey(sortedKeys[maxB]);
      const uint16_t *mbRows = mb.rows();
      sum.maxBoardHeight = (mb.topNonEmptyRow < BOARD_ROWS) ? (BOARD_ROWS - mb.topNonEmptyRow) : 0;
      sum.maxBoardHoles = boardHoleCount20(mb);
      for (int x = 0; x < BOARD_WIDTH; ++x) {
        int colH = 0;
        for (int r = mb.topNonEmptyRow; r < BOARD_ROWS; ++r) {
          if ((mbRows[r] & (1U << (BOARD_WIDTH - 1 - x))) != 0U) {
            colH = BOARD_ROWS - r;
            break;
          }
        }
        sum.maxBoardSurface[static_cast<size_t>(x)] = colH;
      }
    }
    sum.lc0Passes = lc0Passes;
    sum.elapsedSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tSlice0).count();
    if (sum.exceedsTheoreticalMax) {
      res.anySliceExceededTheoreticalMax = true;
    }
    res.slices.push_back(sum);

    if (cfg.verbose) {
      static constexpr char PIECE_CHAR[NUM_PIECES] = {'I', 'O', 'L', 'J', 'T', 'S', 'Z'};
      char emptyStr[32];
      if (emptyVal == MISSING_BOARD_VALUE) {
        std::snprintf(emptyStr, sizeof(emptyStr), "      n/a");
      } else {
        std::snprintf(emptyStr, sizeof(emptyStr), "%9.1f", emptyVal);
      }
      char passStr[16] = "";
      if (lc0Passes > 1) {
        std::snprintf(passStr, sizeof(passStr), " (%dp)", lc0Passes);
      }
      printf("  [FH L=%3d] E[V(0,full)]=%s | maxV=%9.1f (theo<=%9.1f%s) | "
             "maxVBoard: H=%2d holes=%d c=%c k=%d surf=[%d,%d,%d,%d,%d,%d,%d,%d,%d,%d] | "
             "%.2fs%s\n",
             curLines, emptyStr, maxV, sum.theoreticalMax,
             sum.exceedsTheoreticalMax ? " EXCEED!" : "", sum.maxBoardHeight, sum.maxBoardHoles,
             PIECE_CHAR[maxC], maxK, sum.maxBoardSurface[0], sum.maxBoardSurface[1],
             sum.maxBoardSurface[2], sum.maxBoardSurface[3], sum.maxBoardSurface[4],
             sum.maxBoardSurface[5], sum.maxBoardSurface[6], sum.maxBoardSurface[7],
             sum.maxBoardSurface[8], sum.maxBoardSurface[9], sum.elapsedSeconds, passStr);
      fflush(stdout);
    }
  }

  if (!writer.finalize(&err)) {
    res.error = err;
    return false;
  }
  std::reverse(res.slices.begin(), res.slices.end()); // ascending by lineCount
  res.solveSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tSolve0).count();
  return true;
}

} // namespace fh_detail

// Solves finite-horizon V_RT(b, c, d, L) across L = cfg.maxLines down to cfg.minLines and writes
// SRTBS001 atomically to `outPath`. Reuses `cfg.graphCachePath` if present and exact-matching.
inline SolveFhResult20 solveFh20(const std::vector<BoardKey> &sortedKeys,
                                 const SolveFhConfig20 &cfg, const std::string &outPath,
                                 const TinyDasNet *boundaryNn = nullptr,
                                 const MappedFhDasTablebase *terminalTb = nullptr,
                                 const MappedDasRtTablebase *rankTb = nullptr) {
  SolveFhResult20 res{};
  const auto tTotal0 = std::chrono::steady_clock::now();
  if (const char *cfgErr = fh_detail::validateSolveFhConfig(cfg, boundaryNn)) {
    res.error = cfgErr;
    return res;
  }
  if (cfg.enableOutTb2 && terminalTb != nullptr) {
    res.error = "enableOutTb2 is currently unsupported with terminalTb handoff";
    return res;
  }
  std::string err;
  if (!detail::validateSortedKeys(sortedKeys, &err)) {
    res.error = err;
    return res;
  }
  if (sortedKeys.size() >= static_cast<size_t>(INVALID_BOARD_ID)) {
    res.error = "Board count exceeds uint32_t ID range";
    return res;
  }
  if (cfg.enableOutTb2 && sortedKeys.size() >= static_cast<size_t>(FH_TB2_MAX_BOARDS)) {
    res.error = "Board count exceeds 27-bit packed OUT->TB2 ID range";
    return res;
  }
  if (cfg.enableOutTb2 && rankTb != nullptr) {
    if (!rankTb->isLoaded()) {
      res.error = "OUT->TB2 ranking tablebase is not loaded";
      return res;
    }
    if (rankTb->level() != cfg.levelBand
        || rankTb->numDasBuckets() != cfg.numDasBuckets
        || rankTb->rngMode() != cfg.rngMode) {
      res.error = "OUT->TB2 ranking tablebase level/K/rngMode does not match solver";
      return res;
    }
  }
  if (terminalTb != nullptr) {
    if (!terminalTb->isLoaded()) {
      res.error = "Terminal handoff tablebase is not loaded";
      return res;
    }
    if (terminalTb->size() >= static_cast<uint64_t>(INVALID_BOARD_ID)) {
      res.error = "Terminal handoff tablebase board count exceeds uint32_t ID range";
      return res;
    }
    if (terminalTb->numDasBuckets() != cfg.numDasBuckets || terminalTb->rngMode() != cfg.rngMode) {
      res.error = "Terminal handoff tablebase K/rngMode does not match solver";
      return res;
    }
    if (!terminalTb->hasLineCount(cfg.terminalLines)) {
      res.error = "Terminal handoff tablebase does not cover terminalLines="
                  + std::to_string(cfg.terminalLines);
      return res;
    }
    FhGraphHeader tmpMoveHdr{};
    fillMoveSearchHeaderFields(tmpMoveHdr, cfg.move);
    if (!moveSearchHeaderRulesMatch(tmpMoveHdr, terminalTb->header())) {
      res.error = "Terminal handoff tablebase move-search rules do not match solver";
      return res;
    }
  }

  const bool hasBoundary = (boundaryNn != nullptr && boundaryNn->isLoaded());
  FhGraphHeader expectedHdr{};
  std::memcpy(expectedHdr.magic, FH_GRAPH_MAGIC, sizeof(FH_GRAPH_MAGIC));
  expectedHdr.numBoards = static_cast<uint64_t>(sortedKeys.size());
  expectedHdr.keysHash = hashSortedKeys64(sortedKeys);
  uint64_t bHash = hasBoundary ? hashBoundaryNnAndMargin64(boundaryNn, cfg.boundaryMargin) : 0ULL;
  if (cfg.enableOutTb2) {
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
  }
  expectedHdr.boundaryHash = bHash;
  expectedHdr.terminalKeysHash = (terminalTb != nullptr) ? hashMappedFhKeys64(*terminalTb) : 0ULL;
  expectedHdr.levelBand = static_cast<uint32_t>(cfg.levelBand);
  expectedHdr.numDasBuckets = static_cast<uint32_t>(cfg.numDasBuckets);
  fillMoveSearchHeaderFields(expectedHdr, cfg.move);
  expectedHdr.graphFlags = (hasBoundary ? FH_GRAPH_FLAG_BOUNDARY_NN : 0U)
                           | (cfg.enableOutTb2 ? FH_GRAPH_FLAG_OUT_TB2 : 0U);
  expectedHdr.hasTerminalTb = (terminalTb != nullptr) ? 1U : 0U;
  expectedHdr.outBoundaryScale = cfg.outBoundaryScale;
  expectedHdr.boundaryMargin = static_cast<float>(cfg.boundaryMargin);

  fh_detail::FhGraphStore graph;
  const auto tGraph0 = std::chrono::steady_clock::now();
  bool cacheExists = false;
  if (!cfg.graphCachePath.empty()) {
    if (!graph.tryOpenExistingCache(cfg.graphCachePath, expectedHdr, cacheExists, &err)) {
      res.error = err;
      return res;
    }
  }
  if (cacheExists) {
    res.reusedGraphCache = true;
    if (cfg.verbose) {
      printf("Reused FH transition graph cache %s (%.2f GB, %zu batches)\n",
             cfg.graphCachePath.c_str(),
             static_cast<double>(graph.totalBytes()) / (1024.0 * 1024.0 * 1024.0),
             graph.batches().size());
      fflush(stdout);
    }
  } else {
    const DasRtMoveTables tables(cfg.move);
    if (!graph.build(sortedKeys, cfg, boundaryNn, terminalTb, rankTb, tables, expectedHdr, &err)) {
      res.error = err;
      return res;
    }
    if (cfg.verbose) {
      printf("Built FH transition graph (%s, %.2f GB, %zu batches) in %.1fs\n",
             graph.isDisk()
                 ? (cfg.graphCachePath.empty() ? "temp-disk" : cfg.graphCachePath.c_str())
                 : "ram",
             static_cast<double>(graph.totalBytes()) / (1024.0 * 1024.0 * 1024.0),
             graph.batches().size(),
             std::chrono::duration<double>(std::chrono::steady_clock::now() - tGraph0).count());
      fflush(stdout);
    }
  }
  res.usedDiskGraph = graph.isDisk();
  res.graphBytes = graph.totalBytes();
  res.graphBuildSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tGraph0).count();

  const bool ok =
      (sortedKeys.size() <= FH_HIGH_PREC_RING_MAX_BOARDS)
          ? fh_detail::runFhSliceSweep<double>(sortedKeys, cfg, graph, terminalTb, outPath, res)
          : fh_detail::runFhSliceSweep<float>(sortedKeys, cfg, graph, terminalTb, outPath, res);
  if (!ok) {
    return res;
  }
  res.totalSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tTotal0).count();
  res.ok = true;
  return res;
}

// Exact Finite-Horizon RT Soft-Boundary Monte Carlo verifier.
// Plays greedy V_RT(b, c, d, L) from (empty, startLines, highest bucket) until reaching
// terminalLines, topping out, or exiting the tablebase (paying the exact solver boundary B(b', L')
// on exit), and checks mean return against tb.emptyBoardValueAt(startLines).
template <typename FhTbType>
inline SoftMcFhResult20 evaluateSoftBoundaryMcFhRt20(
    const FhTbType &tb, const DasRtMoveTables &tables, int startLines, int numGames, uint64_t seed,
    int numThreads, const TinyDasNet *boundaryNn = nullptr, double boundaryMargin = 0.15,
    double statEmptyVal = 0.0, float outBoundaryScale = FH_DEFAULT_OUT_BOUNDARY_SCALE,
    const MappedFhDasTablebase *terminalTb = nullptr, int maxSteps = 2000,
    bool enableOutTb2 = false, const MappedDasRtTablebase *rankTb = nullptr) {
  SoftMcFhResult20 out{};
  out.startLines = startLines;
  if (!tb.isLoaded() || numGames <= 0 || !tb.hasLineCount(startLines)) {
    return out;
  }
  if (enableOutTb2 && terminalTb != nullptr) {
    return out;
  }
  const int K = tb.numDasBuckets();
  const int vpb = NUM_PIECES * K;
  const int terminalLines = tb.terminalLines();
  const int threads = std::max(1, std::min(numThreads, numGames));
  const RngMode rngMode = tb.rngMode();
  const auto transProb = detail::buildTransitionProbMatrix(rngMode);
  const bool hasBoundary = (boundaryNn != nullptr && boundaryNn->isLoaded() && statEmptyVal > 0.0);
  const bool useOutTb2 = enableOutTb2;
  if (useOutTb2 && tb.size() >= static_cast<uint64_t>(FH_TB2_MAX_BOARDS)) {
    return out;
  }
  if (useOutTb2 && rankTb != nullptr) {
    if (!rankTb->isLoaded()
        || rankTb->level() != tb.levelBand()
        || rankTb->numDasBuckets() != K
        || rankTb->rngMode() != rngMode) {
      return out;
    }
  }

  fh_detail::FhStatRankTable statRank;
  std::unique_ptr<FlatBoardIndex> localIndex;
  const FlatBoardIndex *tbIndexPtr = nullptr;
  if (useOutTb2) {
    if constexpr (std::is_same_v<FhTbType, IndexedFhDasTablebase>) {
      tbIndexPtr = &tb.flatIndex();
    } else {
      localIndex = std::make_unique<FlatBoardIndex>();
      std::string idxErr;
      tb.adviseSequentialKeys();
      const bool okIdx = localIndex->buildFromAccessor(
          static_cast<size_t>(tb.size()),
          [&](size_t i) noexcept { return tb.keyAt(static_cast<uint64_t>(i)); }, &idxErr);
      tb.adviseDontNeedKeys();
      if (!okIdx) {
        return out;
      }
      tbIndexPtr = localIndex.get();
    }
    if (rankTb != nullptr && rankTb->isLoaded()) {
      tb.adviseSequentialKeys();
      statRank.buildFromFhTb(tb, rankTb, K, rngMode);
      tb.adviseDontNeedKeys();
    }
  }
  const fh_detail::FhStatRankTable *statRankPtr = (statRank.tb != nullptr) ? &statRank : nullptr;

  const double terminalHandoffMax = fhTerminalHandoffMax(terminalTb, terminalLines);

  // Precompute exact per-(L, lc) boundary scales matching solveFh20.
  std::vector<std::array<FhOutBoundaryScale, 5>> scaleTable(static_cast<size_t>(terminalLines + 1));
  if (hasBoundary) {
    for (int l = tb.minLines(); l <= tb.maxLines(); ++l) {
      const double emptyPlus1 = (l + 1 < terminalLines)
                                    ? tb.emptyBoardValueAt(l + 1)
                                    : ((terminalTb != nullptr && terminalTb->hasLineCount(l + 1))
                                           ? terminalTb->emptyBoardValueAt(l + 1)
                                           : MISSING_BOARD_VALUE);
      for (int lc = 0; lc <= 4; ++lc) {
        const int nl = l + lc;
        if (nl < terminalLines) {
          const double emptyNext = tb.emptyBoardValueAt(nl);
          scaleTable[static_cast<size_t>(l)][static_cast<size_t>(lc)] =
              fhComputeOutBoundaryScale(l, lc, terminalLines, emptyNext, emptyPlus1, statEmptyVal,
                                        boundaryMargin, terminalHandoffMax);
        } else {
          scaleTable[static_cast<size_t>(l)][static_cast<size_t>(lc)] =
              fhComputeTerminalOutBoundaryScale(terminalTb, nl, statEmptyVal, boundaryMargin);
        }
      }
    }
  }

  NnSoftBoundaryEvalRt20 nnEval{};
  nnEval.net = boundaryNn;
  nnEval.margin = boundaryMargin;

  std::vector<double> gameReturns(static_cast<size_t>(numGames), 0.0);
  std::vector<uint64_t> gameSteps(static_cast<size_t>(numGames), 0);
  std::vector<int> gameEndLines(static_cast<size_t>(numGames), 0);
  std::vector<uint8_t> gameExited(static_cast<size_t>(numGames), 0);
  std::vector<uint8_t> gameReachedTerm(static_cast<size_t>(numGames), 0);
  std::atomic<int> nextG{0};

  enum class CellKind : uint8_t { OutOfTb = 0, InTb = 1, Terminal = 2 };

  detail::runWorkerPool(threads, static_cast<size_t>(numGames), 8, [&](int /*tid*/) {
    auto ws = std::make_unique<RtDecisionWorkspace>();
    std::vector<CellKind> cellKind(RtDecisionWorkspace::MAX_CELLS, CellKind::OutOfTb);
    std::vector<BoardKey> keys(RtDecisionWorkspace::MAX_CELLS);
    std::vector<fh_detail::OutTb2Entry> cellTb2(
        useOutTb2 ? static_cast<size_t>(RtDecisionWorkspace::MAX_CELLS) : 0U);
    std::vector<uint32_t> cellTb2WinMask(
        useOutTb2 ? static_cast<size_t>(RtDecisionWorkspace::MAX_CELLS) : 0U, 0U);
    std::unique_ptr<fh_detail::OutTb2Cache> tb2Cache =
        useOutTb2 ? std::make_unique<fh_detail::OutTb2Cache>() : nullptr;
    std::unique_ptr<fh_detail::OutTb2Scratch> tb2Scratch =
        useOutTb2 ? std::make_unique<fh_detail::OutTb2Scratch>() : nullptr;
    uint16_t afterRows[BOARD_ROWS];
    float row[MAX_RT_VALUES_PER_BOARD];
    double cont[MAX_RT_VALUES_PER_BOARD];

    auto fillOutBoundaryQ = [&](double *qc, double rew, const FhOutBoundaryScale &os) {
      nnEval.evalRowRt(afterRows, K, cont);
      bool ovf = false;
      for (int o = 0; o < vpb; ++o) {
        const double u = quantizeFhOutUnit(cont[o], outBoundaryScale, ovf);
        qc[o] = rew + std::min(os.capPts, u * os.scalePts);
      }
    };

    while (true) {
      const int g = nextG.fetch_add(1, std::memory_order_relaxed);
      if (g >= numGames)
        break;
      Rng rng(seed + static_cast<uint64_t>(g) * 1009ULL);
      int curP = rng.sampleOpeningPiece(rngMode);
      int bucket = K - 1;
      int curLines = startLines;
      Board20 board = Board20::empty();
      double total = 0.0;
      uint64_t steps = 0;
      bool exited = false;

      for (int step = 0; step < maxSteps && curLines < terminalLines; ++step) {
        if (!tb.hasLineCount(curLines)) {
          exited = true;
          break;
        }
        const int rep = dasBucketRepresentativeCharge(bucket, K);
        ws->search(tables, board, curP, &rep, 1);
        for (int i = 0; i < ws->numCells(); ++i) {
          const uint8_t lc = ws->computeAfterRows(board, curP, i, afterRows);
          const double rew = fhRewardAtLines18Start(curLines, lc);
          const int nextLines = curLines + static_cast<int>(lc);
          const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                          static_cast<int>(ws->cell(i).y)))
                                   : 0;
          BoardKey k{};
          const bool fits = encodeBoardKey(afterRows, k, sr);
          keys[static_cast<size_t>(i)] = k;
          double *qc = ws->q(i);

          if (nextLines >= terminalLines) {
            cellKind[static_cast<size_t>(i)] = CellKind::Terminal;
            if (terminalTb != nullptr && terminalTb->hasLineCount(nextLines)) {
              if (fits && terminalTb->lookupSlice(nextLines, k, row)) {
                for (int o = 0; o < vpb; ++o) {
                  qc[o] = rew + static_cast<double>(row[o]);
                }
              } else if (hasBoundary && fits) {
                fillOutBoundaryQ(qc, rew, scaleTable[static_cast<size_t>(curLines)][lc]);
              } else {
                for (int o = 0; o < vpb; ++o)
                  qc[o] = rew;
              }
            } else {
              for (int o = 0; o < vpb; ++o)
                qc[o] = rew;
            }
            continue;
          }

          if (fits && tb.lookupSlice(nextLines, k, row)) {
            cellKind[static_cast<size_t>(i)] = CellKind::InTb;
            for (int o = 0; o < vpb; ++o) {
              qc[o] = rew + static_cast<double>(row[o]);
            }
            continue;
          }

          cellKind[static_cast<size_t>(i)] = CellKind::OutOfTb;
          if (hasBoundary && fits) {
            fillOutBoundaryQ(qc, rew, scaleTable[static_cast<size_t>(curLines)][lc]);
          } else {
            for (int o = 0; o < vpb; ++o)
              qc[o] = rew;
          }
          if (useOutTb2) {
            cellTb2WinMask[static_cast<size_t>(i)] = 0U;
            if (fits) {
              fh_detail::OutTb2Entry &tb2 = cellTb2[static_cast<size_t>(i)];
              if (!tb2Cache->lookup(k, tb2)) {
                fh_detail::computeOutTb2ForBoard(afterRows, K, tables, *tbIndexPtr, statRankPtr,
                                                 hasBoundary ? boundaryNn : nullptr, transProb,
                                                 *tb2Scratch, tb2);
                tb2Cache->store(k, tb2);
              }
              uint32_t m = tb2.mask;
              uint32_t winMask = 0U;
              while (m != 0U) {
                const int o = __builtin_ctz(m);
                m &= (m - 1U);
                const int n = o / K;
                uint32_t c2 = 0U;
                int lc2 = 0;
                int k2 = 0;
                unpackOutTb2Entry(tb2.packed[o], c2, lc2, k2);
                const int nl2 = nextLines + lc2;
                double qTb2 = rew + fhRewardAtLines18Start(nextLines, lc2);
                if (nl2 < terminalLines) {
                  if (tb.decodeRowForLine(nl2, static_cast<uint64_t>(c2), row)) {
                    qTb2 += fh_detail::expectedPieceValueAtBucket(row, n, k2, K, transProb);
                  }
                }
                if (qTb2 > qc[o]) {
                  qc[o] = qTb2;
                  winMask |= (1U << static_cast<unsigned>(o));
                }
              }
              cellTb2WinMask[static_cast<size_t>(i)] = winMask;
            }
          }
        }

        const RtDecisionWorkspace::Choice ch =
            ws->chooseAction(0, K, transProb[static_cast<size_t>(curP)]);
        if (!ch.any) {
          break;
        }
        const int nextP = rng.sampleNextPiece(rngMode, curP);
        const int cl = ch.cellForNext[nextP];
        const int kb = ch.bucketForNext[nextP];
        const uint8_t lc = ws->cell(cl).lc;
        const CellKind tag = cellKind[static_cast<size_t>(cl)];
        steps++;
        if (tag == CellKind::Terminal) {
          total += ws->q(cl)[nextP * K + kb];
          curLines += static_cast<int>(lc);
          break;
        }
        if (tag == CellKind::InTb) {
          total += fhRewardAtLines18Start(curLines, lc);
          curLines += static_cast<int>(lc);
          board = Board20::fromKey(keys[static_cast<size_t>(cl)]);
          curP = nextP;
          bucket = kb;
        } else {
          const int o = rtValueIndex(nextP, kb, K);
          if (useOutTb2
              && ((cellTb2WinMask[static_cast<size_t>(cl)] >> static_cast<unsigned>(o)) & 1U)
                     != 0U) {
            const fh_detail::OutTb2Entry &tb2 = cellTb2[static_cast<size_t>(cl)];
            uint32_t c2 = 0U;
            int lc2 = 0;
            int k2 = 0;
            unpackOutTb2Entry(tb2.packed[o], c2, lc2, k2);
            const int nextLines1 = curLines + static_cast<int>(lc);
            total += fhRewardAtLines18Start(curLines, lc) + fhRewardAtLines18Start(nextLines1, lc2);
            curLines = nextLines1 + lc2;
            steps++;
            if (curLines >= terminalLines) {
              break;
            }
            board = Board20::fromKey(tb.keyAt(static_cast<uint64_t>(c2)));
            bucket = k2;
            curP = rng.sampleNextPiece(rngMode, nextP);
            // Continue simulation inside TB from the ply-2 re-entry state.
          } else {
            total += ws->q(cl)[o];
            curLines += static_cast<int>(lc);
            exited = true;
            break;
          }
        }
      }

      gameReturns[static_cast<size_t>(g)] = total;
      gameSteps[static_cast<size_t>(g)] = steps;
      gameEndLines[static_cast<size_t>(g)] = curLines;
      gameExited[static_cast<size_t>(g)] = exited ? 1U : 0U;
      gameReachedTerm[static_cast<size_t>(g)] = (curLines >= terminalLines) ? 1U : 0U;
    }
  });

  double sum = 0.0;
  uint64_t sumSteps = 0;
  uint64_t sumLines = 0;
  int exits = 0;
  int reachedTerm = 0;
  for (int g = 0; g < numGames; ++g) {
    sum += gameReturns[static_cast<size_t>(g)];
    sumSteps += gameSteps[static_cast<size_t>(g)];
    sumLines += static_cast<uint64_t>(gameEndLines[static_cast<size_t>(g)]);
    exits += gameExited[static_cast<size_t>(g)];
    reachedTerm += gameReachedTerm[static_cast<size_t>(g)];
  }
  const double nG = static_cast<double>(numGames);
  const double mean = sum / nG;
  double varAcc = 0.0;
  for (double r : gameReturns) {
    varAcc += (r - mean) * (r - mean);
  }
  const double se = (numGames > 1) ? std::sqrt((varAcc / (nG - 1.0)) / nG) : 0.0;
  const double expected = tb.emptyBoardValueAt(startLines);

  out.numGames = numGames;
  out.meanReturn = mean;
  out.stdError = se;
  out.expectedValue = expected;
  if (expected >= 0.0) {
    if (se > 1e-12) {
      out.zScore = std::abs(mean - expected) / se;
    } else if (std::abs(mean - expected) > 1.0) {
      out.zScore = std::numeric_limits<double>::infinity();
    }
  }
  out.meanSteps = static_cast<double>(sumSteps) / nG;
  out.meanEndLines = static_cast<double>(sumLines) / nG;
  out.reachTerminalPct = 100.0 * static_cast<double>(reachedTerm) / nG;
  out.exitRate = 100.0 * static_cast<double>(exits) / nG;
  return out;
}

} // namespace das

#endif // DAS_TABLEBASE_SOLVER_FH_20ROW_HPP
