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
//   - 1-time cached transition graph precomputes RT move/phantom geometry and child IDs once per
//     (stateSet, gravity): SRFHGR01 (hard boundary, stationary SRNNV001, terminal handoff, or
//     ply-2 OUT->TB2) or boundary-agnostic SRFHGR02 (out-of-TB BoardKeys paired with sequential
//     exact per-slice or banded uint8 sidecars for SRNNF002 / SRNNF001 boundary ensembles).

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
#include <cstdlib>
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
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#endif

namespace das {

inline constexpr char FH_GRAPH_MAGIC[8] = {'S', 'R', 'F', 'H', 'G', 'R', '0', '1'};
inline constexpr char FH_GEOM_GRAPH_MAGIC[8] = {'S', 'R', 'F', 'H', 'G', 'R', '0', '2'};
inline constexpr char FH_GRAPH_WIP_MAGIC[8] = {'S', 'R', 'F', 'H', 'G', 'R', 'W', 'P'};

inline constexpr int FH_MAX_POPCOUNT = BOARD_ROWS * BOARD_WIDTH; // 200
inline constexpr size_t FH_GRAPH_BATCH_BOARDS = 2048;
inline constexpr size_t FH_IN_RAM_GRAPH_MAX_BOARDS = 50000;
inline constexpr size_t FH_HIGH_PREC_RING_MAX_BOARDS = 100000;
inline constexpr float FH_DEFAULT_OUT_BOUNDARY_SCALE = 1.0f / 1024.0f; // [0, 63.999], err <= 5e-4
inline constexpr float FH_OUT8_MAX_VAL =
    2.0f; // [0, 2.0] normalized SRNNF001 units, half-step 0.0039
inline constexpr float FH_OUT8_SCALE = FH_OUT8_MAX_VAL / 255.0f;
inline constexpr double FH_OUT8_INV_SCALE = 255.0 / static_cast<double>(FH_OUT8_MAX_VAL);
inline constexpr int FH_DEFAULT_BOUNDARY_BANDS = 0; // 0 = exact per-slice windows
inline constexpr int FH_MAX_BOUNDARY_BANDS = 8;
inline constexpr int FH_MAX_BOUNDARY_ENSEMBLE = 4;
inline constexpr int FH_EXACT_SIDECAR_MAX_SLICES = 6;
inline constexpr int FH_EXACT_SIDECAR_FALLBACK_SLICES = 4;
inline constexpr int FH_EXACT_SIDECAR_MAX_HORIZONS = FH_EXACT_SIDECAR_MAX_SLICES + 4; // 10
inline constexpr uint64_t FH_SIDECAR_6SLICE_MIN_FREE_BYTES = 210ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t FH_HIGH_RAM_THRESHOLD_BYTES = 48ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t FH_GRAPH_PIN_HEADROOM_BYTES = 20ULL * 1024ULL * 1024ULL * 1024ULL;

// Bitfield layout constants for serialized SRFHGR01 / SRFHGR02 records.
inline constexpr uint16_t FH_PIECE_WIDE_EDGES_BIT = 0x8000U;
inline constexpr uint16_t FH_PIECE_CELLS_MASK = 0x7FFFU;
inline constexpr uint8_t FH_CELL_LC_MASK = 0x07U;
inline constexpr uint8_t FH_CELL_HAS_OUT_BIT = 0x08U;
inline constexpr uint8_t FH_CELL_HAS_TB2_BIT = 0x10U;
inline constexpr uint8_t FH_CELL_VALID_META_MASK =
    FH_CELL_LC_MASK | FH_CELL_HAS_OUT_BIT | FH_CELL_HAS_TB2_BIT;
inline constexpr uint32_t FH_GRAPH_FLAG_BOUNDARY_NN = 1U;
inline constexpr uint32_t FH_GRAPH_FLAG_OUT_TB2 = 2U;
inline constexpr uint32_t FH_GRAPH_FLAG_OUT_KEYS = 4U;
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

// 8-bit linear quantization for normalized SRNNF001 out-of-TB boundary predictions in [0, 2.0].
// Shared identically by band sidecar generation, seam-crossing eval, and FH RT Soft-MC.
inline uint8_t packFhOut8(double u) noexcept {
  if (!(u > 0.0) || !std::isfinite(u)) {
    return 0U;
  }
  const double scaled = std::floor(u * FH_OUT8_INV_SCALE + 0.5);
  if (scaled >= 255.0) {
    return 255U;
  }
  return static_cast<uint8_t>(scaled);
}

inline double unpackFhOut8(uint8_t q) noexcept {
  return static_cast<double>(static_cast<float>(q) * FH_OUT8_SCALE);
}

// Per-horizon 8-bit linear quantization for raw-point SRNNF002 boundary predictions in
// [0, maxUnits], where maxUnits = fhTheoreticalMaxScore(evalLine, terminalLines) / FH_POINT_UNIT.
// Unpacks via `q * (fhTheoreticalMaxScore(evalLine, terminalLines) / 255.0)` game points.
inline uint8_t packFhRawOut8(double u, double maxUnits) noexcept {
  if (!(u > 0.0) || !std::isfinite(u) || !(maxUnits > 0.0) || !std::isfinite(maxUnits)) {
    return 0U;
  }
  const double scaled = std::floor(u * (255.0 / maxUnits) + 0.5);
  if (scaled >= 255.0) {
    return 255U;
  }
  return static_cast<uint8_t>(scaled);
}

// Detects host physical RAM in bytes (0 if unavailable).
inline uint64_t detectHostTotalRamBytes() noexcept {
#if defined(__APPLE__)
  uint64_t mem = 0;
  size_t len = sizeof(mem);
  if (::sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && len == sizeof(mem)) {
    return mem;
  }
  return 0ULL;
#elif defined(__linux__)
  const long pages = ::sysconf(_SC_PHYS_PAGES);
  const long pageSize = ::sysconf(_SC_PAGESIZE);
  if (pages > 0 && pageSize > 0) {
    return static_cast<uint64_t>(pages) * static_cast<uint64_t>(pageSize);
  }
  return 0ULL;
#else
  return 0ULL;
#endif
}

// On Linux hosts with >= 48 GiB RAM, pins a RAM-sized prefix of `.graph.bin` in OS page cache by
// applying POSIX_FADV_DONTNEED only to tail batches beyond `totalRam - 20 GiB`, preventing cyclic
// LRU thrashing across sidecar builds and slice sweeps.
inline uint64_t computeFhGraphPinPrefixBytes(uint64_t totalRamBytes) noexcept {
#if defined(__linux__)
  if (totalRamBytes >= FH_HIGH_RAM_THRESHOLD_BYTES && totalRamBytes > FH_GRAPH_PIN_HEADROOM_BYTES) {
    return totalRamBytes - FH_GRAPH_PIN_HEADROOM_BYTES;
  }
#else
  (void)totalRamBytes;
#endif
  return 0ULL;
}

// Non-owning view of 0..4 compatible boundary NNUEs evaluated via pointwise minimum across members.
struct FhBoundaryEnsemble {
  std::array<const TinyDasNet *, FH_MAX_BOUNDARY_ENSEMBLE> nets{};
  int count = 0;

  bool empty() const noexcept { return count == 0; }
  const TinyDasNet *primary() const noexcept { return (count > 0) ? nets[0] : nullptr; }
  bool isFiniteHorizon() const noexcept { return count > 0 && nets[0]->isFiniteHorizon(); }
  bool isFhRawPoints() const noexcept { return count > 0 && nets[0]->isFhRawPoints; }
  bool isHorizonNormalized() const noexcept { return count > 0 && nets[0]->isHorizonNormalized; }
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
      return fail("Boundary NNUE rngMode does not match solver rngMode");
    }
    if (!nnSupportsDasBuckets(*net, K)) {
      return fail("Boundary NNUE outDim is incompatible with numDasBuckets");
    }
    if (!nnLevelMatches(*net, levelBand)) {
      return fail("Boundary NNUE speed level does not match solver levelBand");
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

// Cyclic mod-4 phase index matching fillFhHorizonFeatures() for lines < terminalLines:
//   0 at terminalLines-1 (e.g. L=229), 1 at -2 (228), 2 at -3 (227), 3 at -4 (226).
inline constexpr int fhPhaseForLine(int lineCount, int terminalLines) noexcept {
  const int rem = terminalLines - lineCount;
  return (rem > 0) ? ((rem - 1) & 3) : 0;
}

// Phase at (curLines + lc) given pCur = fhPhaseForLine(curLines, terminalLines) and lc in 0..4.
// Because phase counts down as line count approaches terminalLines, clearing `lc` lines subtracts
// `lc` modulo 4 (computed via unsigned addition of 4 to avoid negative remainders).
inline constexpr int fhPhaseAfterClear(int pCur, int lc) noexcept {
  return static_cast<int>(static_cast<unsigned>(pCur + 4 - lc) & 3U);
}

struct FhBoundaryBand {
  int loLine = 0;
  int hiLine = 0;
  bool isExactWindow = false;
  int numSlabs = 4;    // exact window: hiLine - loLine + 1 (<= 6); banded: 4 mod-4 phases
  int numHorizons = 4; // exact window: min(term-1, hiLine+4) - loLine + 1 (<= 10); banded: 4
  std::array<int, 4> repLineForPhase = {0, 0, 0, 0};
  std::array<int, FH_EXACT_SIDECAR_MAX_HORIZONS> evalLineForHorizon = {};
  uint8_t activeSlabMask = 0U; // bit s set iff slab s is used by some slice in [loLine..hiLine]

  int slabIndexForLine(int lineCount, int terminalLines) const noexcept {
    if (isExactWindow) {
      assert(lineCount >= loLine && lineCount <= hiLine);
      return lineCount - loLine;
    }
    return fhPhaseForLine(lineCount, terminalLines);
  }

  // Horizon index (0..numHorizons-1) for a cell starting in slab `s` clearing `lc` lines,
  // or -1 if the transition crosses terminalLines (exact 0.0 continuation).
  int horizonIndexForSlabClear(int slabIdx, int lc, int terminalLines) const noexcept {
    if (isExactWindow) {
      const int nl = loLine + slabIdx + lc;
      return (nl < terminalLines) ? (slabIdx + lc) : -1;
    }
    return fhPhaseAfterClear(slabIdx, lc);
  }
};

// Distance-band partition of [minLines..maxLines] ordered from Band 0 (highest lines) down to
// minLines. In exact mode (`numBands == 0`), partitions into contiguous windows of up to
// `exactWindowSlices` (4 or 6) slices evaluating all reachable child horizons [loLine ..
// min(term-1, hiLine+4)] with zero seam misses. In banded mode (`numBands >= 1`), preserves exact
// mod-4 alignment via per-phase representative lines inside each band.
struct FhBoundaryBandPlan {
  int minLines = 0;
  int maxLines = 0;
  int terminalLines = 0;
  bool isExact = false;
  std::vector<FhBoundaryBand> bands;
  std::vector<int> bandByLine; // indexed by (lineCount - minLines)

  int bandFor(int lineCount) const noexcept {
    assert(lineCount >= minLines && lineCount <= maxLines);
    return bandByLine[static_cast<size_t>(lineCount - minLines)];
  }

  int phaseFor(int lineCount) const noexcept { return fhPhaseForLine(lineCount, terminalLines); }

  int slabFor(int lineCount) const noexcept {
    return bands[static_cast<size_t>(bandFor(lineCount))].slabIndexForLine(lineCount,
                                                                           terminalLines);
  }

  int repLineFor(int lineCount) const noexcept {
    if (isExact) {
      return lineCount;
    }
    const int b = bandFor(lineCount);
    return bands[static_cast<size_t>(b)].repLineForPhase[static_cast<size_t>(phaseFor(lineCount))];
  }
};

// Builds a deterministic distance-band partition of [minLines..maxLines].
//   - `numBands == 0`: exact per-slice windows of width `exactWindowSlices` (clamped to 4..6,
//     default 4 if unspecified) with `repLineFor(L) == L` for every L and zero seam misses.
//   - `numBands >= 1`: up to `numBands` bands aligned on 4-line boundaries from `maxLines`
//     downward; Band 0 is always the exact final 4-line block whenever >= 2 bands exist, and
//     deeper bands grow geometrically so resolution concentrates near `terminalLines`.
inline FhBoundaryBandPlan
buildFhBoundaryBands(int minLines, int maxLines, int terminalLines, int numBands,
                     int exactWindowSlices = FH_EXACT_SIDECAR_FALLBACK_SLICES) {
  FhBoundaryBandPlan plan{};
  plan.minLines = minLines;
  plan.maxLines = maxLines;
  plan.terminalLines = terminalLines;
  if (minLines < 0 || maxLines < minLines || maxLines >= terminalLines) {
    return plan;
  }
  const int numSlices = maxLines - minLines + 1;
  if (numBands <= 0) {
    const int winW = std::clamp(exactWindowSlices, FH_EXACT_SIDECAR_FALLBACK_SLICES,
                                FH_EXACT_SIDECAR_MAX_SLICES);
    const int numWindows = (numSlices + winW - 1) / winW;
    plan.isExact = true;
    plan.bands.reserve(static_cast<size_t>(numWindows));
    plan.bandByLine.assign(static_cast<size_t>(numSlices), 0);
    int curHi = maxLines;
    for (int b = 0; b < numWindows; ++b) {
      const int curLo = std::max(minLines, curHi - winW + 1);
      FhBoundaryBand band{};
      band.loLine = curLo;
      band.hiLine = curHi;
      band.isExactWindow = true;
      band.numSlabs = curHi - curLo + 1;
      const int hHi = std::min(terminalLines - 1, curHi + 4);
      band.numHorizons = hHi - curLo + 1;
      assert(band.numSlabs >= 1 && band.numSlabs <= FH_EXACT_SIDECAR_MAX_SLICES);
      assert(band.numHorizons >= 1 && band.numHorizons <= FH_EXACT_SIDECAR_MAX_HORIZONS);
      for (int h = 0; h < band.numHorizons; ++h) {
        band.evalLineForHorizon[static_cast<size_t>(h)] = curLo + h;
      }
      for (int p = 0; p < 4; ++p) {
        band.repLineForPhase[static_cast<size_t>(p)] = curLo;
      }
      for (int l = curLo; l <= curHi; ++l) {
        plan.bandByLine[static_cast<size_t>(l - minLines)] = b;
        const int s = l - curLo;
        band.activeSlabMask |= static_cast<uint8_t>(1U << static_cast<unsigned>(s));
        band.repLineForPhase[static_cast<size_t>(fhPhaseForLine(l, terminalLines))] = l;
      }
      plan.bands.push_back(band);
      curHi = curLo - 1;
    }
    return plan;
  }

  const int exactBlocks = (numSlices + 3) / 4;
  const int targetBands = (numBands >= exactBlocks) ? exactBlocks : numBands;

  std::vector<int> blockCounts(static_cast<size_t>(targetBands), 1);
  const int extra = exactBlocks - targetBands;
  if (targetBands == 1) {
    blockCounts[0] = exactBlocks;
  } else if (extra > 0) {
    int wSum = 0;
    for (int b = 1; b < targetBands; ++b) {
      wSum += (1 << std::min(b - 1, 10));
    }
    int assigned = 0;
    for (int b = 1; b < targetBands; ++b) {
      const int w = 1 << std::min(b - 1, 10);
      const int add = (extra * w) / wSum;
      blockCounts[static_cast<size_t>(b)] += add;
      assigned += add;
    }
    for (int b = targetBands - 1; b >= 1 && assigned < extra; --b) {
      blockCounts[static_cast<size_t>(b)] += 1;
      ++assigned;
    }
  }

  plan.bands.reserve(static_cast<size_t>(targetBands));
  plan.bandByLine.assign(static_cast<size_t>(numSlices), 0);
  int curHi = maxLines;
  for (int b = 0; b < targetBands; ++b) {
    const int curLo =
        (b + 1 == targetBands) ? minLines : std::max(minLines, curHi - 4 * blockCounts[b] + 1);
    FhBoundaryBand band{};
    band.loLine = curLo;
    band.hiLine = curHi;
    band.isExactWindow = false;
    band.numSlabs = 4;
    band.numHorizons = 4;
    const double mid = 0.5 * static_cast<double>(curLo + curHi);
    for (int p = 0; p < 4; ++p) {
      int bestLine = -1;
      double bestDist = std::numeric_limits<double>::infinity();
      for (int l = curHi; l >= curLo; --l) {
        if (fhPhaseForLine(l, terminalLines) == p) {
          const double d = std::abs(static_cast<double>(l) - mid);
          if (bestLine < 0 || d < bestDist) {
            bestLine = l;
            bestDist = d;
          }
        }
      }
      band.repLineForPhase[static_cast<size_t>(p)] = (bestLine >= 0) ? bestLine : curLo;
      band.evalLineForHorizon[static_cast<size_t>(p)] =
          band.repLineForPhase[static_cast<size_t>(p)];
    }
    for (int l = curLo; l <= curHi; ++l) {
      plan.bandByLine[static_cast<size_t>(l - minLines)] = b;
      band.activeSlabMask |=
          static_cast<uint8_t>(1U << static_cast<unsigned>(fhPhaseForLine(l, terminalLines)));
    }
    plan.bands.push_back(band);
    curHi = curLo - 1;
  }
  return plan;
}

// Reusable heap-allocated scratch for `evalFhEnsembleBatchMultiHorizonQuant8` (keeps worker
// threads well below macOS's 512 KB secondary-thread stack limit).
struct FhEnsembleBatchScratch {
  alignas(64) float xBatch[NN_EVAL_MAX_BATCH][NN_MAX_INPUT_DIM];
  alignas(64) float minRaw[NN_EVAL_MAX_BATCH * FH_EXACT_SIDECAR_MAX_HORIZONS * NN_MAX_OUT_DIM];
  alignas(64) float curRaw[NN_EVAL_MAX_BATCH * FH_EXACT_SIDECAR_MAX_HORIZONS * NN_MAX_OUT_DIM];
};

// Computes 7-bit spawn-survivability mask for `afterRows` (bit n set iff piece n spawns cleanly).
inline uint8_t computeSpawnClearMask20(const uint16_t afterRows[BOARD_ROWS]) noexcept {
  if (((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U) {
    return static_cast<uint8_t>((1U << NUM_PIECES) - 1U);
  }
  const uint16_t spawnPadded[6] = {
      0U,
      0U,
      static_cast<uint16_t>(afterRows[0] & FULL_ROW_MASK),
      static_cast<uint16_t>(afterRows[1] & FULL_ROW_MASK),
      static_cast<uint16_t>(afterRows[2] & FULL_ROW_MASK),
      static_cast<uint16_t>(afterRows[3] & FULL_ROW_MASK),
  };
  uint8_t mask = 0U;
  for (int n = 0; n < NUM_PIECES; ++n) {
    const int y = PIECES_20[n].initialY;
    assert(y >= -2 && y <= 0);
    uint64_t board4 = 0ULL;
    std::memcpy(&board4, &spawnPadded[y + 2], sizeof(uint64_t));
    if ((board4 & detail::PIECE_MASK_64.mask[n][0][SPAWN_COL + detail::PIECE_MASK_X_OFFSET])
        == 0ULL) {
      mask |= static_cast<uint8_t>(1U << static_cast<unsigned>(n));
    }
  }
  return mask;
}

// Evaluates a batch of `numBoards` (1..NN_EVAL_MAX_BATCH) boards across `numHorizons`
// (1..FH_EXACT_SIDECAR_MAX_HORIZONS) horizons using a 1..4 member finite-horizon ensemble
// (pointwise minimum across members). Decodes spawn-collision gating and extracts zero-horizon
// input features ONCE per board across all ensemble members.
//   - For SRNNF002 (`ensemble.isFhRawPoints()`): quantizes horizon `h` against
//     `rawMaxUnits[h] = fhTheoreticalMaxScore(evalLine[h], terminalLines) / FH_POINT_UNIT`.
//   - For SRNNF001 (`ensemble.isHorizonNormalized()`): quantizes against `FH_OUT8_MAX_VAL` (2.0).
// Bit-identical between `numBoards == 1` and `numBoards == 64`, and between `numHorizons == 1`
// and `numHorizons == 10`.
inline void evalFhEnsembleBatchMultiHorizonQuant8(
    const FhBoundaryEnsemble &ensemble, const uint16_t (*afterRowsBatch)[BOARD_ROWS], int numBoards,
    int K, double margin, const float horizons[][NN_HORIZON_DIM], const double *rawMaxUnits,
    int numHorizons, uint8_t *outQ8, FhEnsembleBatchScratch *scratch = nullptr) noexcept {
  if (numBoards <= 0
      || numBoards > NN_EVAL_MAX_BATCH
      || numHorizons <= 0
      || numHorizons > FH_EXACT_SIDECAR_MAX_HORIZONS
      || !isValidDasBucketCount(K)
      || outQ8 == nullptr) {
    return;
  }
  const int vpb = NUM_PIECES * K;
  const size_t boardQ8Stride = static_cast<size_t>(numHorizons) * static_cast<size_t>(vpb);
  if (ensemble.empty()
      || ensemble.count > FH_MAX_BOUNDARY_ENSEMBLE
      || !ensemble.isFiniteHorizon()
      || !nnSupportsDasBuckets(*ensemble.primary(), K)
      || !std::isfinite(margin)
      || afterRowsBatch == nullptr
      || horizons == nullptr
      || (ensemble.isFhRawPoints() && rawMaxUnits == nullptr)) {
    std::memset(outQ8, 0, static_cast<size_t>(numBoards) * boardQ8Stride);
    return;
  }

  std::unique_ptr<FhEnsembleBatchScratch> ownedScratch;
  if (scratch == nullptr) {
    ownedScratch = std::make_unique<FhEnsembleBatchScratch>();
    scratch = ownedScratch.get();
  }

  const TinyDasNet &refNet = *ensemble.primary();
  const bool isRawPts = refNet.isFhRawPoints;
  const bool broadcast = (refNet.outDim == NUM_PIECES);
  const double m = std::max(0.0, margin);

  // Extract zero-horizon features and spawn masks once per board, compacting live boards so
  // all-blocked top-out boards skip NN evaluation completely.
  uint8_t spawnMask[NN_EVAL_MAX_BATCH];
  int liveOrigIdx[NN_EVAL_MAX_BATCH];
  int liveCount = 0;

  for (int b = 0; b < numBoards; ++b) {
    const uint16_t *afterRows = afterRowsBatch[b];
    const uint8_t mask = computeSpawnClearMask20(afterRows);
    spawnMask[b] = mask;
    if (mask == 0U) {
      std::memset(outQ8 + static_cast<size_t>(b) * boardQ8Stride, 0, boardQ8Stride);
    } else {
      refNet.extractInputFeatures(afterRows, scratch->xBatch[liveCount], nullptr);
      liveOrigIdx[liveCount] = b;
      ++liveCount;
    }
  }
  if (liveCount == 0) {
    return;
  }

  const int outDim = refNet.outDim;
  const size_t totalRawElems = static_cast<size_t>(liveCount)
                               * static_cast<size_t>(numHorizons)
                               * static_cast<size_t>(outDim);

  ensemble.nets[0]->evalBatchMultiHorizonFromFeatures(
      &scratch->xBatch[0][0], liveCount, NN_MAX_INPUT_DIM, horizons, numHorizons, scratch->minRaw);
  for (int e = 1; e < ensemble.count; ++e) {
    ensemble.nets[static_cast<size_t>(e)]->evalBatchMultiHorizonFromFeatures(
        &scratch->xBatch[0][0], liveCount, NN_MAX_INPUT_DIM, horizons, numHorizons,
        scratch->curRaw);
    for (size_t idx = 0; idx < totalRawElems; ++idx) {
      const float a = scratch->minRaw[idx];
      const float b = scratch->curRaw[idx];
      if (!std::isfinite(a) || !std::isfinite(b)) {
        scratch->minRaw[idx] = std::numeric_limits<float>::quiet_NaN();
      } else if (b < a) {
        scratch->minRaw[idx] = b;
      }
    }
  }

  for (int lb = 0; lb < liveCount; ++lb) {
    const int origB = liveOrigIdx[lb];
    const uint8_t mask = spawnMask[origB];
    const float *bRaw =
        scratch->minRaw
        + static_cast<size_t>(lb) * static_cast<size_t>(numHorizons) * static_cast<size_t>(outDim);
    uint8_t *bDst = outQ8 + static_cast<size_t>(origB) * boardQ8Stride;
    for (int h = 0; h < numHorizons; ++h) {
      const float *hRaw = bRaw + static_cast<size_t>(h) * static_cast<size_t>(outDim);
      uint8_t *hDst = bDst + static_cast<size_t>(h) * static_cast<size_t>(vpb);
      const double maxU = isRawPts ? rawMaxUnits[h] : 0.0;
      for (int n = 0; n < NUM_PIECES; ++n) {
        if (((mask >> n) & 1U) == 0U) {
          for (int k = 0; k < K; ++k) {
            hDst[n * K + k] = 0U;
          }
          continue;
        }
        for (int k = 0; k < K; ++k) {
          const double pred = static_cast<double>(broadcast ? hRaw[n] : hRaw[n * K + k]);
          const double u = (std::isfinite(pred) && pred > m) ? (pred - m) : 0.0;
          hDst[n * K + k] = isRawPts ? packFhRawOut8(u, maxU) : packFhOut8(u);
        }
      }
    }
  }
}

// Single-board ensemble fast path (zero heap allocation, ~3 KB stack, bit-identical to batch=64).
inline void evalFhEnsembleMultiHorizonQuant8(const FhBoundaryEnsemble &ensemble,
                                             const uint16_t afterRows[BOARD_ROWS], int K,
                                             double margin, const float horizons[][NN_HORIZON_DIM],
                                             const double *rawMaxUnits, int numHorizons,
                                             uint8_t *outQ8) noexcept {
  if (numHorizons <= 0
      || numHorizons > FH_EXACT_SIDECAR_MAX_HORIZONS
      || !isValidDasBucketCount(K)
      || outQ8 == nullptr) {
    return;
  }
  const int vpb = NUM_PIECES * K;
  const size_t totalOutBytes = static_cast<size_t>(numHorizons) * static_cast<size_t>(vpb);
  if (ensemble.empty()
      || ensemble.count > FH_MAX_BOUNDARY_ENSEMBLE
      || !ensemble.isFiniteHorizon()
      || !nnSupportsDasBuckets(*ensemble.primary(), K)
      || !std::isfinite(margin)
      || afterRows == nullptr
      || horizons == nullptr
      || (ensemble.isFhRawPoints() && rawMaxUnits == nullptr)) {
    std::memset(outQ8, 0, totalOutBytes);
    return;
  }
  const uint8_t mask = computeSpawnClearMask20(afterRows);
  if (mask == 0U) {
    std::memset(outQ8, 0, totalOutBytes);
    return;
  }

  const TinyDasNet &refNet = *ensemble.primary();
  const bool isRawPts = refNet.isFhRawPoints;
  const bool broadcast = (refNet.outDim == NUM_PIECES);
  const int outDim = refNet.outDim;
  const double m = std::max(0.0, margin);
  const size_t totalRawElems = static_cast<size_t>(numHorizons) * static_cast<size_t>(outDim);

  alignas(64) float xFeat[NN_MAX_INPUT_DIM];
  alignas(64) float minRaw[FH_EXACT_SIDECAR_MAX_HORIZONS * NN_MAX_OUT_DIM];
  alignas(64) float curRaw[FH_EXACT_SIDECAR_MAX_HORIZONS * NN_MAX_OUT_DIM];
  refNet.extractInputFeatures(afterRows, xFeat, nullptr);
  ensemble.nets[0]->evalMultiHorizonFromFeatures(xFeat, horizons, numHorizons, minRaw);
  for (int e = 1; e < ensemble.count; ++e) {
    ensemble.nets[static_cast<size_t>(e)]->evalMultiHorizonFromFeatures(xFeat, horizons,
                                                                        numHorizons, curRaw);
    for (size_t idx = 0; idx < totalRawElems; ++idx) {
      const float a = minRaw[idx];
      const float b = curRaw[idx];
      if (!std::isfinite(a) || !std::isfinite(b)) {
        minRaw[idx] = std::numeric_limits<float>::quiet_NaN();
      } else if (b < a) {
        minRaw[idx] = b;
      }
    }
  }

  for (int h = 0; h < numHorizons; ++h) {
    const float *hRaw = minRaw + static_cast<size_t>(h) * static_cast<size_t>(outDim);
    uint8_t *hDst = outQ8 + static_cast<size_t>(h) * static_cast<size_t>(vpb);
    const double maxU = isRawPts ? rawMaxUnits[h] : 0.0;
    for (int n = 0; n < NUM_PIECES; ++n) {
      if (((mask >> n) & 1U) == 0U) {
        for (int k = 0; k < K; ++k) {
          hDst[n * K + k] = 0U;
        }
        continue;
      }
      for (int k = 0; k < K; ++k) {
        const double pred = static_cast<double>(broadcast ? hRaw[n] : hRaw[n * K + k]);
        const double u = (std::isfinite(pred) && pred > m) ? (pred - m) : 0.0;
        hDst[n * K + k] = isRawPts ? packFhRawOut8(u, maxU) : packFhOut8(u);
      }
    }
  }
}

// Evaluates a single finite-horizon boundary net (SRNNF001 or SRNNF002) for `numHorizons` (1..4)
// horizons on `afterRows`. Use `evalFhEnsembleMultiHorizonQuant8` for 1..10 horizons or ensembles.
inline void evalFhBoundaryMultiHorizonQuant8(const TinyDasNet &net,
                                             const uint16_t afterRows[BOARD_ROWS], int K,
                                             double margin, const float horizons[][NN_HORIZON_DIM],
                                             int numHorizons, uint8_t *outQ8,
                                             const double *rawMaxUnits = nullptr) noexcept {
  if (numHorizons <= 0 || numHorizons > 4) {
    return;
  }
  FhBoundaryEnsemble ens{};
  if (net.isLoaded()) {
    ens.nets[0] = &net;
    ens.count = 1;
  }
  evalFhEnsembleMultiHorizonQuant8(ens, afterRows, K, margin, horizons, rawMaxUnits, numHorizons,
                                   outQ8);
}

struct FhGraphHeader {
  char magic[8];                // "SRFHGR01" (inline vals) or "SRFHGR02" (out-of-TB BoardKeys)
  uint64_t numBoards;           // N sorted boards
  uint64_t keysHash;            // hashSortedKeys64(sortedKeys)
  uint64_t boundaryHash;        // SRFHGR01: NN+margin+TB2 hash; SRFHGR02: 0 (boundary-agnostic)
  uint64_t terminalKeysHash;    // hashMappedFhKeys64(terminalTb) or 0 when no terminalTb
  uint32_t levelBand;           // 18 or 19
  uint32_t numDasBuckets;       // 2 or 3
  uint32_t reactionTimeFrames;  // 0..63
  uint32_t moveFlags;           // TB_V4_MOVE_*
  uint32_t dpadGapFrames;       // 0..7
  uint32_t rotGapFrames;        // 0..7
  uint32_t quicktapDelayFrames; // 2..5
  uint32_t graphFlags;          // FH_GRAPH_FLAG_BOUNDARY_NN | OUT_TB2 (v1) or OUT_KEYS (v2)
  uint32_t hasTerminalTb;       // 0 or 1 (SRFHGR01 only: lc >= 1 cells carry uint32_t termChildId)
  uint32_t numBatches;          // number of FhGraphBatchMeta entries
  float outBoundaryScale;       // SRFHGR01: uint16 outVals linear scale; SRFHGR02: 0.0f
  float boundaryMargin;         // SRFHGR01: stationary margin baked into outVals; SRFHGR02: 0.0f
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
  MoveSearchConfig move{}; // move.gravity must match levelBand
  // Stationary SRNNV001 safety margin in normalized Tetris-equivalents (ignored by FH NNUEs).
  double boundaryMargin = 0.15;
  // Stationary E[V_stat(0, full)] for SRNNV001 dynamic L' scaling (mutually exclusive w/ FH NNUE).
  double statEmptyVal = 0.0;
  // Finite-horizon boundary margin in [0, 1] (SRNNF002: 36k-pt units; SRNNF001: fraction of
  // E_{k-1}(L); default 0.0).
  double fhBoundaryMargin = 0.0;
  // Fixed prior-round E_{k-1}(L) table indexed by line L (SRNNF001 only; rejected for SRNNF002).
  std::vector<double> boundaryEmptyByLine;
  // Finite-horizon distance bands (0 = exact per-slice windows [default], 1..8 = banded).
  int fhBoundaryBands = FH_DEFAULT_BOUNDARY_BANDS;
  // Optional exact-window slice width when fhBoundaryBands == 0 (0 = auto: 6 when RAM graph or
  // free scratch disk covers 6 estimated slabs + output TB + 24 GiB headroom, else 4; explicit 4
  // or 6 overrides auto-detection).
  int fhExactWindowSlices = 0;
  // Linear quantization scale for SRFHGR01 stationary uint16 outVals (unused by SRFHGR02).
  float outBoundaryScale = FH_DEFAULT_OUT_BOUNDARY_SCALE;
  int numThreads = 0; // 0 = hardware_concurrency
  bool verbose = true;
  std::string graphCachePath; // optional persistent SRFHGR01 / SRFHGR02 cache path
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
  // Slice evaluation passes for lc == 0 convergence (1 for hard boundary and fixed-scale SRNNF001).
  int lc0Passes = 1;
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
  bool ok = false;
  std::string error;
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

struct SoftMcFhOptions20 {
  const TinyDasNet *boundaryNn = nullptr;
  // Optional 1..4 member boundary NNUE list (1 stationary SRNNV001 or 1..4 finite-horizon
  // SRNNF002/SRNNF001 seeds; mutually exclusive with `boundaryNn`).
  std::vector<const TinyDasNet *> boundaryEnsemble;
  double boundaryMargin = 0.15;  // Stationary SRNNV001 margin (Tetris-eq)
  double statEmptyVal = 0.0;     // Stationary E[V_stat(0, full)] for SRNNV001
  double fhBoundaryMargin = 0.0; // FH margin in [0..1] (SRNNF002: 36k-pt units; SRNNF001: E(L))
  const std::vector<double> *boundaryEmptyByLine = nullptr; // SRNNF001 E_{k-1}(L) (null for F002)
  int fhBoundaryBands = FH_DEFAULT_BOUNDARY_BANDS;          // 0=exact [default], 1..8
  float outBoundaryScale = FH_DEFAULT_OUT_BOUNDARY_SCALE;   // SRFHGR01 uint16 scale
  const MappedFhDasTablebase *terminalTb = nullptr;
  int maxSteps = 2000;
  bool enableOutTb2 = false;
  const MappedDasRtTablebase *rankTb = nullptr;
};

namespace fh_detail {

inline bool validateSolveFhConfig(const SolveFhConfig20 &cfg, const FhBoundaryEnsemble &ensemble,
                                  std::string &errOut) {
  auto fail = [&](const char *msg) -> bool {
    errOut = msg;
    return false;
  };
  if (cfg.levelBand != 18 && cfg.levelBand != 19)
    return fail("Invalid levelBand (expected 18 or 19)");
  if (cfg.minLines < 0
      || cfg.maxLines < cfg.minLines
      || cfg.terminalLines <= 0
      || cfg.terminalLines > FH_MAX_SUPPORTED_LINES)
    return fail(
        "Invalid line range (require 0 <= minLines <= maxLines and 1 <= terminalLines <= 500)");
  if (cfg.maxLines != cfg.terminalLines - 1)
    return fail("maxLines must equal terminalLines - 1 (use --terminal-lines=(maxLines+1) "
                "--terminal-tb=... for partial-band continuation)");
  if (!isValidDasBucketCount(cfg.numDasBuckets))
    return fail("numDasBuckets must be 2 or 3");
  if (!cfg.move.isValid())
    return fail("Invalid MoveSearchConfig");
  if (cfg.move.gravity != getGravity20(cfg.levelBand))
    return fail("MoveSearchConfig gravity does not match levelBand");
  if (!std::isfinite(cfg.boundaryMargin) || cfg.boundaryMargin < 0.0)
    return fail("Invalid boundaryMargin (must be finite >= 0)");
  if (!std::isfinite(cfg.fhBoundaryMargin)
      || cfg.fhBoundaryMargin < 0.0
      || cfg.fhBoundaryMargin > 1.0)
    return fail("Invalid fhBoundaryMargin (must be finite in [0, 1])");
  if (cfg.fhBoundaryBands < 0 || cfg.fhBoundaryBands > FH_MAX_BOUNDARY_BANDS)
    return fail("Invalid fhBoundaryBands (expected 0 for exact or 1..8)");
  if (cfg.fhExactWindowSlices != 0
      && cfg.fhExactWindowSlices != FH_EXACT_SIDECAR_FALLBACK_SLICES
      && cfg.fhExactWindowSlices != FH_EXACT_SIDECAR_MAX_SLICES)
    return fail("Invalid fhExactWindowSlices (expected 0 for auto, 4, or 6)");
  if (!std::isfinite(cfg.outBoundaryScale) || cfg.outBoundaryScale <= 0.0f)
    return fail("Invalid outBoundaryScale (must be finite > 0)");
  if (!ensemble.empty()) {
    if (ensemble.isFiniteHorizon()) {
      if (cfg.enableOutTb2)
        return fail("enableOutTb2 is unsupported with finite-horizon boundary NNUE");
      if (cfg.statEmptyVal != 0.0)
        return fail("statEmptyVal is mutually exclusive with finite-horizon boundary NNUE");
      if (ensemble.isFhRawPoints()) {
        if (!cfg.boundaryEmptyByLine.empty())
          return fail("boundaryEmptyByLine (--boundary-scale-tb) is unsupported with SRNNF002 "
                      "raw-point boundary NNUE");
      } else {
        if (cfg.boundaryEmptyByLine.size() <= static_cast<size_t>(cfg.maxLines))
          return fail("boundaryEmptyByLine covering [minLines..maxLines] is required for SRNNF001 "
                      "boundary NNUE");
        for (int l = cfg.minLines; l <= cfg.maxLines; ++l) {
          const double e = cfg.boundaryEmptyByLine[static_cast<size_t>(l)];
          if (!std::isfinite(e) || !(e > 0.0))
            return fail("boundaryEmptyByLine must contain finite positive E_{k-1}(L) for every L "
                        "in [minLines..maxLines]");
        }
      }
    } else {
      if (!cfg.boundaryEmptyByLine.empty())
        return fail(
            "boundaryEmptyByLine is only valid with an SRNNF001 finite-horizon boundary NNUE");
      if (cfg.fhBoundaryMargin != 0.0)
        return fail("fhBoundaryMargin is only valid with a finite-horizon boundary NNUE");
      if (!std::isfinite(cfg.statEmptyVal) || cfg.statEmptyVal <= 0.0)
        return fail("Positive statEmptyVal is required when stationary boundary NNUE is enabled");
    }
  } else {
    if (!cfg.boundaryEmptyByLine.empty())
      return fail("boundaryEmptyByLine requires an SRNNF001 boundary NNUE");
    if (cfg.fhBoundaryMargin != 0.0)
      return fail("fhBoundaryMargin requires a finite-horizon boundary NNUE");
  }
  return true;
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

inline std::string formatStrerrorResult(int res, const char *buf, int errNum) {
  return (res == 0 && buf[0] != '\0') ? std::string(buf) : ("errno " + std::to_string(errNum));
}
inline std::string formatStrerrorResult(const char *res, const char *, int errNum) {
  return (res != nullptr && res[0] != '\0') ? std::string(res)
                                            : ("errno " + std::to_string(errNum));
}

inline std::string errnoMessage(int errNum) {
#ifndef _WIN32
  char buf[128] = {};
  return formatStrerrorResult(::strerror_r(errNum, buf, sizeof(buf)), buf, errNum);
#else
  return "errno " + std::to_string(errNum);
#endif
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
      const int e = errno;
      if (e == EINTR)
        continue;
      if (errOut)
        *errOut = "pwrite failed on FH graph: " + errnoMessage(e);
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
      const int e = errno;
      if (e == EINTR)
        continue;
      if (errOut)
        *errOut = "pread failed on FH graph: " + errnoMessage(e);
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

inline void adviseFdDontNeedRange(int fd, uint64_t offset, uint64_t bytes) noexcept {
#if defined(__linux__)
  if (fd >= 0 && bytes > 0) {
    ::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
  }
#else
  (void)fd;
  (void)offset;
  (void)bytes;
#endif
}

inline void startAsyncWritebackRange(int fd, uint64_t offset, uint64_t bytes) noexcept {
#if defined(__linux__) && defined(SYNC_FILE_RANGE_WRITE)
  if (fd >= 0 && bytes > 0) {
    ::sync_file_range(fd, static_cast<off_t>(offset), static_cast<off_t>(bytes),
                      SYNC_FILE_RANGE_WRITE);
  }
#else
  (void)fd;
  (void)offset;
  (void)bytes;
#endif
}

inline void flushAndEvictWrittenRange(int fd, uint64_t offset, uint64_t bytes) noexcept {
#if defined(__linux__)
  if (fd >= 0 && bytes > 0) {
#if defined(SYNC_FILE_RANGE_WRITE)
    ::sync_file_range(
        fd, static_cast<off_t>(offset), static_cast<off_t>(bytes),
        SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
#endif
    ::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
  }
#else
  (void)fd;
  (void)offset;
  (void)bytes;
#endif
}

// Selects scratch directory for large temporary graph/sidecar files: honors $TMPDIR if non-empty,
// else uses `outPath`'s parent directory (or "." when `outPath` is a bare filename in cwd,
// keeping 100+ GB temp files on the data volume instead of small Linux /tmp tmpfs mounts), falling
// back to std::filesystem::temp_directory_path() only when `outPath` is empty.
inline std::filesystem::path resolveFhScratchDir(const std::string &outPath) {
  if (const char *envTmp = std::getenv("TMPDIR"); envTmp != nullptr && envTmp[0] != '\0') {
    return std::filesystem::path(envTmp);
  }
  if (!outPath.empty()) {
    const std::filesystem::path p(outPath);
    if (p.has_parent_path() && !p.parent_path().empty()) {
      std::error_code ec;
      std::filesystem::create_directories(p.parent_path(), ec);
      return p.parent_path();
    }
    return std::filesystem::path(".");
  }
  std::error_code ec;
  const std::filesystem::path tmpDir = std::filesystem::temp_directory_path(ec);
  return ec ? std::filesystem::path(".") : tmpDir;
}

inline bool createUnlinkedTempFd(const std::filesystem::path &baseDir, const char *prefix,
                                 bool noCache, int &fdOut, std::filesystem::path &fallbackPathOut,
                                 std::string *errOut) {
  fdOut = -1;
  fallbackPathOut.clear();
#ifndef _WIN32
  std::string tmpl = (baseDir / (std::string(prefix) + "_XXXXXX")).string();
  std::vector<char> pathBuf(tmpl.begin(), tmpl.end());
  pathBuf.push_back('\0');
  const int fd = ::mkstemp(pathBuf.data());
  if (fd < 0) {
    const int e = errno;
    if (errOut)
      *errOut = "Failed to create temp FH file in " + baseDir.string() + ": " + errnoMessage(e);
    return false;
  }
  if (::unlink(pathBuf.data()) != 0) {
    fallbackPathOut = std::filesystem::path(pathBuf.data());
  }
#ifdef F_NOCACHE
  if (noCache) {
    ::fcntl(fd, F_NOCACHE, 1);
  }
#else
  (void)noCache;
#endif
  fdOut = fd;
  return true;
#else
  (void)baseDir;
  (void)prefix;
  (void)noCache;
  if (errOut)
    *errOut = "POSIX temp files unsupported on Windows";
  return false;
#endif
}

// RAII cleanup guard for staged fds and temporary paths during graph/sidecar builds.
struct FdTempCleanupGuard {
  int fd = -1;
  std::string namedTmpPath;
  std::filesystem::path fallbackTmpPath;

  ~FdTempCleanupGuard() noexcept { cleanup(); }

  void cleanup() noexcept {
#ifndef _WIN32
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
#endif
    if (!namedTmpPath.empty()) {
      std::error_code ec;
      std::filesystem::remove(namedTmpPath, ec);
      namedTmpPath.clear();
    }
    if (!fallbackTmpPath.empty()) {
      std::error_code ec;
      std::filesystem::remove(fallbackTmpPath, ec);
      fallbackTmpPath.clear();
    }
  }

  int releaseFd() noexcept {
    const int out = fd;
    fd = -1;
    return out;
  }
};

// RAII double-buffered async wave writer shared by FhGraphStore::build and
// FhBandSidecarStore::build. Writes wave w-1 on a background thread while workers encode wave w,
// aborts immediately on error, and always joins cleanly on scope exit.
class AsyncDoubleBufferedWaveWriter {
public:
  template <typename DrainFn>
  AsyncDoubleBufferedWaveWriter(bool async, DrainFn drainFn) : async_(async) {
    if (async_) {
      thread_ = std::thread([this, fn = std::move(drainFn)]() mutable {
        while (true) {
          PendingJob job{};
          {
            std::unique_lock<std::mutex> lk(mu_);
            cvWork_.wait(lk, [&]() { return hasWork_ || stop_ || abort_; });
            if (abort_ || failed_ || (!hasWork_ && stop_)) {
              bankBusy_[0] = false;
              bankBusy_[1] = false;
              hasWork_ = false;
              lk.unlock();
              cvDone_.notify_all();
              break;
            }
            job = job_;
            hasWork_ = false;
          }
          cvDone_.notify_all();
          const bool ok = fn(job.bank, job.waveStart, job.waveCount);
          {
            std::lock_guard<std::mutex> lk(mu_);
            if (!ok) {
              failed_ = true;
            }
            bankBusy_[job.bank] = false;
          }
          cvDone_.notify_all();
        }
      });
    }
  }

  ~AsyncDoubleBufferedWaveWriter() noexcept { abortAndJoin(); }

  AsyncDoubleBufferedWaveWriter(const AsyncDoubleBufferedWaveWriter &) = delete;
  AsyncDoubleBufferedWaveWriter &operator=(const AsyncDoubleBufferedWaveWriter &) = delete;

  bool waitBankReady(int bank) {
    if (!async_) {
      return !failed_;
    }
    std::unique_lock<std::mutex> lk(mu_);
    cvDone_.wait(lk, [&]() { return !bankBusy_[bank] || failed_; });
    return !failed_;
  }

  template <typename SyncDrainFn>
  bool submit(int bank, size_t waveStart, size_t waveCount, SyncDrainFn &&syncFn) {
    if (!async_) {
      if (!syncFn(bank, waveStart, waveCount)) {
        failed_ = true;
        return false;
      }
      return true;
    }
    {
      std::unique_lock<std::mutex> lk(mu_);
      cvDone_.wait(lk, [&]() { return !hasWork_ || failed_; });
      if (failed_) {
        return false;
      }
      assert(!bankBusy_[bank]);
      bankBusy_[bank] = true;
      job_ = PendingJob{bank, waveStart, waveCount};
      hasWork_ = true;
    }
    cvWork_.notify_one();
    return true;
  }

  bool finishAndJoin() {
    if (thread_.joinable()) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
      }
      cvWork_.notify_all();
      thread_.join();
    }
    return !failed_;
  }

  void abortAndJoin() noexcept {
    if (thread_.joinable()) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        abort_ = true;
        stop_ = true;
      }
      cvWork_.notify_all();
      thread_.join();
    }
  }

private:
  struct PendingJob {
    int bank = 0;
    size_t waveStart = 0;
    size_t waveCount = 0;
  };
  bool async_ = false;
  std::mutex mu_;
  std::condition_variable cvWork_;
  std::condition_variable cvDone_;
  bool hasWork_ = false;
  bool stop_ = false;
  bool abort_ = false;
  bool failed_ = false;
  bool bankBusy_[2] = {false, false};
  PendingJob job_{};
  std::thread thread_;
};

// Shared wire-format decoders/validators for SRFHGR01 and SRFHGR02 batches.
inline bool readAndValidatePieceHeader(const uint8_t *&ptr, const uint8_t *end, int K,
                                       const char *tag, int &numCellsOut, bool &wideEdgesOut,
                                       std::string *errOut) noexcept {
  uint16_t pieceHdr = 0;
  if (!readPod(ptr, end, pieceHdr)) {
    if (errOut)
      *errOut = std::string("Truncated pieceHdr in ") + tag;
    return false;
  }
  const int numCells = static_cast<int>(pieceHdr & FH_PIECE_CELLS_MASK);
  const bool wideEdges = (pieceHdr & FH_PIECE_WIDE_EDGES_BIT) != 0U;
  if (numCells > DAS_MAX_LOCK_MOVES) {
    if (errOut)
      *errOut = std::string("Corrupt numCells > DAS_MAX_LOCK_MOVES in ") + tag;
    return false;
  }
  if (!wideEdges && (numCells > FH_NARROW_EDGE_MAX_CELLS || K > 2)) {
    if (errOut)
      *errOut = std::string("Corrupt narrow edge flag for numCells > 128 or K > 2 in ") + tag;
    return false;
  }
  numCellsOut = numCells;
  wideEdgesOut = wideEdges;
  return true;
}

inline bool readAndValidateCellHeader(const uint8_t *&ptr, const uint8_t *end, uint32_t numBoards,
                                      bool allowTb2, bool allowInTbWithOut, const char *tag,
                                      uint32_t &cidOut, int &lcOut, bool &hasOutOut,
                                      bool &hasTb2Out, std::string *errOut) noexcept {
  uint32_t cid = INVALID_BOARD_ID;
  uint8_t meta = 0;
  if (!readPod(ptr, end, cid) || !readPod(ptr, end, meta)) {
    if (errOut)
      *errOut = std::string("Truncated cell record in ") + tag;
    return false;
  }
  if ((meta & ~FH_CELL_VALID_META_MASK) != 0U) {
    if (errOut)
      *errOut = std::string("Corrupt reserved meta bits in ") + tag;
    return false;
  }
  const int lc = static_cast<int>(meta & FH_CELL_LC_MASK);
  const bool hasOut = (meta & FH_CELL_HAS_OUT_BIT) != 0U;
  const bool hasTb2 = (meta & FH_CELL_HAS_TB2_BIT) != 0U;
  if (lc > 4) {
    if (errOut)
      *errOut = std::string("Corrupt lc > 4 in ") + tag;
    return false;
  }
  if (cid != INVALID_BOARD_ID && cid >= numBoards) {
    if (errOut)
      *errOut = std::string("Out-of-range childId in ") + tag;
    return false;
  }
  if (hasTb2 && (!allowTb2 || cid != INVALID_BOARD_ID)) {
    if (errOut)
      *errOut = std::string("Unexpected OUT->TB2 cell payload in ") + tag;
    return false;
  }
  if (!allowInTbWithOut && cid != INVALID_BOARD_ID && hasOut) {
    if (errOut)
      *errOut = std::string("Corrupt childId/hasOut combination in ") + tag;
    return false;
  }
  cidOut = cid;
  lcOut = lc;
  hasOutOut = hasOut;
  hasTb2Out = hasTb2;
  return true;
}

inline bool readAndValidateBucketHeader(const uint8_t *&ptr, const uint8_t *end, const char *tag,
                                        uint16_t &numEarlyOut, uint8_t &numAdjOut,
                                        uint16_t &totalAdjOut, std::string *errOut) noexcept {
  if (!readPod(ptr, end, numEarlyOut)
      || !readPod(ptr, end, numAdjOut)
      || !readPod(ptr, end, totalAdjOut)) {
    if (errOut)
      *errOut = std::string("Truncated bucket header in ") + tag;
    return false;
  }
  if (numEarlyOut > DAS_MAX_LOCK_MOVES
      || numAdjOut > DAS_MAX_ADJ_STATES
      || (numAdjOut == 0 && totalAdjOut != 0)) {
    if (errOut)
      *errOut = std::string("Corrupt bucket header counts in ") + tag;
    return false;
  }
  return true;
}

inline bool skipPieceBuckets(const uint8_t *&ptr, const uint8_t *end, int K, bool wideEdges,
                             const char *tag, std::string *errOut) noexcept {
  const size_t edgeBytes = wideEdges ? sizeof(uint16_t) : sizeof(uint8_t);
  for (int s = 0; s < K; ++s) {
    uint16_t numEarly = 0;
    uint8_t numAdj = 0;
    uint16_t totalAdj = 0;
    if (!readAndValidateBucketHeader(ptr, end, tag, numEarly, numAdj, totalAdj, errOut)) {
      return false;
    }
    const size_t skipOff =
        (numAdj > 0) ? (static_cast<size_t>(numAdj) + 1U) * sizeof(uint16_t) : 0U;
    const size_t skipEdges =
        (static_cast<size_t>(numEarly) + static_cast<size_t>(totalAdj)) * edgeBytes;
    if (static_cast<size_t>(end - ptr) < skipOff + skipEdges) {
      if (errOut)
        *errOut = std::string("Truncated edge payload in ") + tag;
      return false;
    }
    ptr += skipOff + skipEdges;
  }
  return true;
}

template <int K, typename GetValFn>
inline void fillQBufCellFromRow(double *qBuf, int cellIdx, double rew, GetValFn &&getVal) noexcept {
  double *base = qBuf + static_cast<size_t>(cellIdx * K) * FH_QBUF_PIECE_STRIDE;
  for (int n = 0; n < NUM_PIECES; ++n) {
    for (int kb = 0; kb < K; ++kb) {
      base[kb * FH_QBUF_PIECE_STRIDE + n] = rew + getVal(n * K + kb);
    }
  }
}

template <int K>
inline void fillQBufCellDirect(double *qBuf, int cellIdx, const uint8_t *qRow,
                               const double *lut) noexcept {
  double *base = qBuf + static_cast<size_t>(cellIdx * K) * FH_QBUF_PIECE_STRIDE;
  for (int n = 0; n < NUM_PIECES; ++n) {
    for (int kb = 0; kb < K; ++kb) {
      base[kb * FH_QBUF_PIECE_STRIDE + n] = lut[qRow[n * K + kb]];
    }
  }
}

template <int K> inline void fillQBufCellRewOnly(double *qBuf, int cellIdx, double rew) noexcept {
  double *base = qBuf + static_cast<size_t>(cellIdx * K) * FH_QBUF_PIECE_STRIDE;
  for (int kb = 0; kb < K; ++kb) {
    double *dst = base + kb * FH_QBUF_PIECE_STRIDE;
    for (int n = 0; n < NUM_PIECES; ++n) {
      dst[n] = rew;
    }
  }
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

// Serializes one batch of boards into `outBuf`. When `storeOutKeys` is true (SRFHGR02), every
// out-of-TB cell with `fitsKey` stores its 16-byte `BoardKey afterKey` (boundary-agnostic).
// Otherwise (SRFHGR01), when `termIndex != nullptr`, every lc >= 1 cell also stores its
// terminal-regime child ID (`uint32_t`) and computes outVals whenever either the current-regime
// child or the terminal-regime child is out-of-TB; when `enableOutTb2` is true, out-of-TB ply-1
// cells with `fitsKey` also record the best in-TB ply-2 re-entry `(cid2, lc2, k2)` per `(n, kb)`.
inline void encodeGraphBatch(const std::vector<BoardKey> &sortedKeys,
                             const std::vector<uint32_t> &dagOrder, size_t dagBegin, size_t dagEnd,
                             const FlatBoardIndex &index, const FlatBoardIndex *termIndex,
                             const DasRtMoveTables &tables, int K, const TinyDasNet *boundaryNn,
                             double boundaryMargin, float outBoundaryScale, bool enableOutTb2,
                             bool storeOutKeys, const FhStatRankTable *statRank,
                             const detail::TransitionProbMatrix &transProb, RtDecisionWorkspace &ws,
                             detail::SoftBoundaryCacheRt20 *cache, OutTb2Cache *tb2Cache,
                             OutTb2Scratch *tb2Scratch, std::vector<uint8_t> &outBuf,
                             bool &sawOutOverflow) {
  assert(!storeOutKeys || (boundaryNn == nullptr && termIndex == nullptr && !enableOutTb2));
  // Move outBuf to a stack-local vector during encoding to avoid cross-thread false sharing on
  // adjacent std::vector headers in waveBufs.
  std::vector<uint8_t> localBuf = std::move(outBuf);
  localBuf.clear();
  const int vpb = NUM_PIECES * K;
  const bool hasBoundary = !storeOutKeys && (boundaryNn != nullptr && boundaryNn->isLoaded());
  const bool hasTerm = !storeOutKeys && (termIndex != nullptr);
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
  nnEval.net = hasBoundary ? boundaryNn : nullptr;
  nnEval.margin = boundaryMargin;

  for (size_t idx = dagBegin; idx < dagEnd; ++idx) {
    const uint32_t boardId = dagOrder[idx];
    const Board20 board = Board20::fromKey(sortedKeys[boardId]);
    appendPod(localBuf, boardId);

    for (int c = 0; c < NUM_PIECES; ++c) {
      ws.search(tables, board, c, reps, K);
      const int numCells = ws.numCells();
      assert(numCells >= 0 && numCells <= DAS_MAX_LOCK_MOVES);
      const bool wideEdges = (numCells > FH_NARROW_EDGE_MAX_CELLS || K > 2);
      const uint16_t pieceHdr =
          static_cast<uint16_t>(numCells) | (wideEdges ? FH_PIECE_WIDE_EDGES_BIT : uint16_t{0});
      appendPod(localBuf, pieceHdr);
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
        const bool needOut = storeOutKeys
                                 ? (fitsKey && cid == INVALID_BOARD_ID)
                                 : (hasBoundary
                                    && fitsKey
                                    && (cid == INVALID_BOARD_ID
                                        || (hasTerm && lc >= 1 && tCid == INVALID_BOARD_ID)));
        bool hasTb2Data = false;
        if (!storeOutKeys && enableOutTb2 && fitsKey && cid == INVALID_BOARD_ID) {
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
        appendPod(localBuf, cid);
        appendPod(localBuf, meta);
        if (hasTerm && lc >= 1) {
          appendPod(localBuf, tCid);
        }
        if (needOut) {
          if (storeOutKeys) {
            appendPod(localBuf, afterKey);
          } else {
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
            const size_t off = localBuf.size();
            localBuf.resize(off + static_cast<size_t>(vpb) * sizeof(uint16_t));
            std::memcpy(localBuf.data() + off, qOut, static_cast<size_t>(vpb) * sizeof(uint16_t));
          }
        }
        if (hasTb2Data) {
          writeOutTb2Payload(localBuf, tb2Entry, K);
        }
      }

      for (int s = 0; s < K; ++s) {
        const DasRtSearchResult &r = ws.result(s);
        const uint16_t numEarly = static_cast<uint16_t>(r.numEarlyMoves);
        const uint8_t numAdj = static_cast<uint8_t>(r.numAdjStates);
        const uint16_t totalAdj =
            (numAdj > 0) ? static_cast<uint16_t>(r.adjMoveOffset[numAdj]) : 0U;
        appendPod(localBuf, numEarly);
        appendPod(localBuf, numAdj);
        appendPod(localBuf, totalAdj);
        if (numAdj > 0) {
          for (int p = 0; p <= static_cast<int>(numAdj); ++p) {
            const uint16_t offVal = static_cast<uint16_t>(r.adjMoveOffset[p]);
            appendPod(localBuf, offVal);
          }
        }
        if (!wideEdges) {
          appendPackedEdges<uint8_t, 1>(localBuf, ws, s, r.earlyMoves, numEarly, K);
          appendPackedEdges<uint8_t, 1>(localBuf, ws, s, r.adjEdges, totalAdj, K);
        } else {
          appendPackedEdges<uint16_t, 2>(localBuf, ws, s, r.earlyMoves, numEarly, K);
          appendPackedEdges<uint16_t, 2>(localBuf, ws, s, r.adjEdges, totalAdj, K);
        }
      }
    }
  }
  outBuf = std::move(localBuf);
}

// Holds an opened SRFHGR01 (hard/stationary/OUT->TB2) or SRFHGR02 (boundary-agnostic geometry)
// transition graph (either in RAM or backed by a POSIX fd).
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
    graphPinPrefixBytes_ = 0;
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
    if (std::memcmp(hdr.magic, expected.magic, sizeof(expected.magic)) != 0) {
      ::close(fd);
      if (errOut) {
        const std::string expMagic(expected.magic, sizeof(expected.magic));
        *errOut = "Invalid, incomplete, or incompatible graph cache magic (expected "
                  + expMagic
                  + "): "
                  + path;
      }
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
      if (errOut) {
        const bool isGeom = (expected.graphFlags & FH_GRAPH_FLAG_OUT_KEYS) != 0U;
        *errOut = isGeom
                      ? ("SRFHGR02 geometry graph cache metadata mismatch (state set, gravity, RT, "
                         "move rules, or K differs): "
                         + path)
                      : ("SRFHGR01 graph cache metadata mismatch (state set, gravity, RT, K, "
                         "terminal TB, boundary NN, or OUT->TB2/rankTb differs): "
                         + path);
      }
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
    graphPinPrefixBytes_ = computeFhGraphPinPrefixBytes(detectHostTotalRamBytes());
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
             const std::string &outPath, const TinyDasNet *boundaryNn,
             const MappedFhDasTablebase *terminalTb, const MappedDasRtTablebase *rankTb,
             const DasRtMoveTables &tables, const FhGraphHeader &expectedHdr, std::string *errOut) {
    close();
    const bool hasCachePath = !cfg.graphCachePath.empty();
    const bool useRam =
        !hasCachePath && !cfg.forceDiskGraph && (sortedKeys.size() <= FH_IN_RAM_GRAPH_MAX_BOARDS);
    const bool useNoCache = (sortedKeys.size() >= FH_NOCACHE_MIN_BOARDS);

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

    FdTempCleanupGuard fdGuard;
    uint64_t writeOffset =
        sizeof(FhGraphHeader) + static_cast<uint64_t>(numBatches) * sizeof(FhGraphBatchMeta);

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
        fdGuard.namedTmpPath =
            cfg.graphCachePath + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);
        fdGuard.fd = ::open(fdGuard.namedTmpPath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fdGuard.fd < 0) {
          if (errOut)
            *errOut = "Failed to create FH graph cache temp file "
                      + fdGuard.namedTmpPath
                      + ": "
                      + std::strerror(errno);
          fdGuard.namedTmpPath.clear();
          return false;
        }
#ifdef F_NOCACHE
        if (useNoCache) {
          ::fcntl(fdGuard.fd, F_NOCACHE, 1);
        }
#endif
      } else {
        const std::filesystem::path baseDir = resolveFhScratchDir(outPath);
        if (!createUnlinkedTempFd(baseDir, "sr_fh_graph", useNoCache, fdGuard.fd,
                                  fdGuard.fallbackTmpPath, errOut)) {
          return false;
        }
      }
      if (!writeAllAt(fdGuard.fd, &hdr, sizeof(hdr), 0, errOut)) {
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
    const bool storeOutKeys = (expectedHdr.graphFlags & FH_GRAPH_FLAG_OUT_KEYS) != 0U;
    const bool hasBoundary = !storeOutKeys && (boundaryNn != nullptr && boundaryNn->isLoaded());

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
      if (!storeOutKeys && cfg.enableOutTb2) {
        tb2Caches[static_cast<size_t>(t)] = std::make_unique<OutTb2Cache>();
        tb2Scratches[static_cast<size_t>(t)] = std::make_unique<OutTb2Scratch>();
      }
    }

    std::atomic<bool> sawOutOverflow{false};
    std::atomic<uint64_t> writtenBytesAtomic{writeOffset};
    const uint64_t buildPinPrefixBytes = computeFhGraphPinPrefixBytes(detectHostTotalRamBytes());
    const auto t0 = std::chrono::steady_clock::now();
    size_t boardsDone = 0;
    size_t nextLogBoards = std::max<size_t>(250000, sortedKeys.size() / 10);
    std::string wrErr;
    uint64_t prevEvictOff = 0;
    uint64_t prevEvictLen = 0;

    auto drainWaveSync = [&](int bank, size_t waveStart, size_t waveCount) -> bool {
      const uint64_t waveStartOff = writeOffset;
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
          if (!buf.empty()
              && !writeAllAt(fdGuard.fd, buf.data(), buf.size(), writeOffset, &wrErr)) {
            return false;
          }
          writeOffset += buf.size();
        }
      }
      writtenBytesAtomic.store(writeOffset, std::memory_order_relaxed);
      if (!useRam && useNoCache && writeOffset > waveStartOff) {
        if (prevEvictLen > 0) {
          flushAndEvictWrittenRange(fdGuard.fd, prevEvictOff, prevEvictLen);
          prevEvictLen = 0;
        }
        if (writeOffset > buildPinPrefixBytes) {
          const uint64_t evictOff = std::max(waveStartOff, buildPinPrefixBytes);
          const uint64_t evictLen = writeOffset - evictOff;
          startAsyncWritebackRange(fdGuard.fd, evictOff, evictLen);
          prevEvictOff = evictOff;
          prevEvictLen = evictLen;
        }
      }
      return true;
    };

    bool buildAborted = false;
    {
      AsyncDoubleBufferedWaveWriter waveWriter(!useRam && numBatches > 1, drainWaveSync);
      int curBank = 0;
      for (size_t waveStart = 0; waveStart < numBatches;
           waveStart += static_cast<size_t>(threads)) {
        if (!waveWriter.waitBankReady(curBank)) {
          buildAborted = true;
          break;
        }
        const size_t waveCount = std::min(static_cast<size_t>(threads), numBatches - waveStart);
        auto &bankBufs = waveBufs[static_cast<size_t>(curBank)];
        pool.run([&](int tid) {
          if (static_cast<size_t>(tid) >= waveCount)
            return;
          const PlannedBatch &pb = plan.batches[waveStart + static_cast<size_t>(tid)];
          bool localOverflow = false;
          encodeGraphBatch(sortedKeys, plan.dagOrder, pb.dagBegin, pb.dagEnd, index,
                           storeOutKeys ? nullptr : termIndex.get(), tables, K,
                           storeOutKeys ? nullptr : boundaryNn, cfg.boundaryMargin,
                           cfg.outBoundaryScale, !storeOutKeys && cfg.enableOutTb2, storeOutKeys,
                           (statRank.tb != nullptr) ? &statRank : nullptr, transProb,
                           *workspaces[static_cast<size_t>(tid)],
                           caches[static_cast<size_t>(tid)].get(),
                           tb2Caches[static_cast<size_t>(tid)].get(),
                           tb2Scratches[static_cast<size_t>(tid)].get(),
                           bankBufs[static_cast<size_t>(tid)], localOverflow);
          if (localOverflow) {
            sawOutOverflow.store(true, std::memory_order_relaxed);
          }
        });

        for (size_t slot = 0; slot < waveCount; ++slot) {
          const PlannedBatch &pb = plan.batches[waveStart + slot];
          boardsDone += (pb.dagEnd - pb.dagBegin);
        }

        if (!waveWriter.submit(curBank, waveStart, waveCount, drainWaveSync)) {
          buildAborted = true;
          break;
        }
        curBank ^= 1;

        if (cfg.verbose
            && sortedKeys.size() >= 250000
            && (boardsDone >= nextLogBoards || boardsDone == sortedKeys.size())) {
          const double sec =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          const uint64_t bytesSoFar = writtenBytesAtomic.load(std::memory_order_relaxed);
          printf("  [FH-graph] %zu/%zu boards (%.1f%%) | %.2f GB | %.1fs\n", boardsDone,
                 sortedKeys.size(),
                 100.0 * static_cast<double>(boardsDone) / static_cast<double>(sortedKeys.size()),
                 static_cast<double>(bytesSoFar) / (1024.0 * 1024.0 * 1024.0), sec);
          fflush(stdout);
          nextLogBoards = boardsDone + std::max<size_t>(250000, sortedKeys.size() / 10);
        }
      }
      if (buildAborted) {
        waveWriter.abortAndJoin();
      } else if (!waveWriter.finishAndJoin()) {
        buildAborted = true;
      }
    }
    if (!buildAborted && !useRam && useNoCache && prevEvictLen > 0) {
      flushAndEvictWrittenRange(fdGuard.fd, prevEvictOff, prevEvictLen);
    }

    if (buildAborted) {
      if (errOut)
        *errOut = wrErr.empty() ? "FH graph build write failed" : wrErr;
      return false;
    }

    if (sawOutOverflow.load(std::memory_order_relaxed)) {
      if (errOut)
        *errOut = "Out-of-TB boundary NNUE value exceeded FH graph uint16_t scale ceiling";
      return false;
    }

    std::memcpy(hdr.magic, expectedHdr.magic, sizeof(expectedHdr.magic));
    if (!useRam) {
#ifndef _WIN32
      if (!dir.empty()
          && !writeAllAt(fdGuard.fd, dir.data(), dir.size() * sizeof(FhGraphBatchMeta),
                         hdr.batchDirOffset, errOut)) {
        return false;
      }
      if (!writeAllAt(fdGuard.fd, &hdr, sizeof(hdr), 0, errOut)) {
        return false;
      }
      if (hasCachePath) {
        if (::fsync(fdGuard.fd) != 0) {
          if (errOut)
            *errOut = std::string("fsync failed on FH graph cache: ") + std::strerror(errno);
          return false;
        }
        ::close(fdGuard.releaseFd());
        std::error_code ec;
        std::filesystem::rename(fdGuard.namedTmpPath, cfg.graphCachePath, ec);
        if (ec) {
          if (errOut)
            *errOut = "Failed renaming FH graph cache temp file: " + ec.message();
          return false;
        }
        fdGuard.namedTmpPath.clear();
        const int roFd = ::open(cfg.graphCachePath.c_str(), O_RDONLY);
        if (roFd < 0) {
          if (errOut)
            *errOut = "Failed re-opening finalized FH graph cache: " + cfg.graphCachePath;
          return false;
        }
#ifdef F_NOCACHE
        if (useNoCache) {
          ::fcntl(roFd, F_NOCACHE, 1);
        }
#endif
        fd_ = roFd;
      } else {
        fd_ = fdGuard.releaseFd();
        tempPath_ = std::move(fdGuard.fallbackTmpPath);
        fdGuard.fallbackTmpPath.clear();
      }
#endif
    }

    header_ = hdr;
    batches_ = std::move(dir);
    layerBatchRange_ = plan.layerBatchRange;
    totalBytes_ = writeOffset;
    graphPinPrefixBytes_ = useRam ? 0ULL : buildPinPrefixBytes;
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
    if (!readAllAt(fd_, dst.data(), bm.byteSize, bm.byteOffset, errOut)) {
      return false;
    }
    if (header_.numBoards >= FH_NOCACHE_MIN_BOARDS && bm.byteOffset >= graphPinPrefixBytes_) {
      adviseFdDontNeedRange(fd_, bm.byteOffset, bm.byteSize);
    }
    return true;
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
  uint64_t graphPinPrefixBytes_ = 0;
  int fd_ = -1;
  bool inRam_ = false;
  bool opened_ = false;
};

// Reusable disk streaming slot shared between FhBandSidecarStore::build (parallel graph pread)
// and runFhSlicePopcountSweep (overlapped reader + worker pool).
struct FhDiskStreamSlot {
  size_t batchIdx = 0;
  std::vector<uint8_t> data;
  std::vector<uint8_t> sideData;
};

// Minimal uninitialized byte accumulator for hot sidecar slab appends (avoids per-cell
// std::vector::resize() zero-fill and preserves capacity across batches).
class RawByteBuffer {
public:
  RawByteBuffer() = default;
  RawByteBuffer(const RawByteBuffer &) = delete;
  RawByteBuffer &operator=(const RawByteBuffer &) = delete;
  RawByteBuffer(RawByteBuffer &&o) noexcept
      : data_(std::move(o.data_)), size_(o.size_), cap_(o.cap_) {
    o.size_ = 0;
    o.cap_ = 0;
  }
  RawByteBuffer &operator=(RawByteBuffer &&o) noexcept {
    if (this != &o) {
      data_ = std::move(o.data_);
      size_ = o.size_;
      cap_ = o.cap_;
      o.size_ = 0;
      o.cap_ = 0;
    }
    return *this;
  }

  void clear() noexcept { size_ = 0; }

  void reserve(size_t want) {
    if (want <= cap_) {
      return;
    }
    const size_t nextCap = std::max<size_t>(cap_ > 0 ? cap_ * 2 : 4096U, want);
    std::unique_ptr<uint8_t[]> next(new uint8_t[nextCap]);
    if (size_ > 0) {
      std::memcpy(next.get(), data_.get(), size_);
    }
    data_ = std::move(next);
    cap_ = nextCap;
  }

  void append(const uint8_t *src, size_t n) {
    if (size_ + n > cap_) {
      reserve(size_ + n);
    }
    std::memcpy(data_.get() + size_, src, n);
    size_ += n;
  }

  void appendZero(size_t n) {
    if (size_ + n > cap_) {
      reserve(size_ + n);
    }
    std::memset(data_.get() + size_, 0, n);
    size_ += n;
  }

  size_t allocBytes(size_t n) {
    if (size_ + n > cap_) {
      reserve(size_ + n);
    }
    const size_t off = size_;
    size_ += n;
    return off;
  }

  uint8_t *data() noexcept { return data_.get(); }
  const uint8_t *data() const noexcept { return data_.get(); }
  size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }

private:
  std::unique_ptr<uint8_t[]> data_;
  size_t size_ = 0;
  size_t cap_ = 0;
};

// Thread-safe striped 4-way set-associative SoA cache shared across all sidecar-build workers.
// Scales capacity with host RAM (4M slots on <= 24 GB hosts, up to 32M slots on >= 48 GB hosts;
// tiny 4096 slots on small in-RAM test graphs). Because every BoardKey maps deterministically to
// identical quantized bytes regardless of hit/miss order, 1T == MT output is bit-identical.
class FhSharedBoundaryCache {
public:
  struct alignas(64) KeySet {
    BoardKey keys[4] = {EMPTY_KEY, EMPTY_KEY, EMPTY_KEY, EMPTY_KEY};
  };
  static_assert(sizeof(KeySet) == 64, "FhSharedBoundaryCache::KeySet must be 64 bytes");

  struct alignas(64) PaddedMutex {
    std::mutex mu;
  };

  static size_t selectSlotCount(uint64_t numBoards, size_t rowBytes,
                                uint64_t totalRamBytes) noexcept {
    if (numBoards <= FH_IN_RAM_GRAPH_MAX_BOARDS) {
      return 4096U;
    }
    const bool highRam = (totalRamBytes >= FH_HIGH_RAM_THRESHOLD_BYTES);
    size_t slots = highRam ? (size_t{32U} << 20) : (size_t{4U} << 20);
    const uint64_t maxBytes =
        highRam ? (5500ULL * 1024ULL * 1024ULL) : (768ULL * 1024ULL * 1024ULL);
    const uint64_t bytesPerSlot = 16ULL + static_cast<uint64_t>(rowBytes) + 1ULL;
    while (slots > 65536U && static_cast<uint64_t>(slots) * bytesPerSlot > maxBytes) {
      slots >>= 1;
    }
    return slots;
  }

  FhSharedBoundaryCache(size_t numSlots, size_t rowBytes)
      : keySets_(numSlots / 4), vals_(new uint8_t[numSlots * rowBytes]), rr_(numSlots / 4, 0U),
        stripes_(std::min<size_t>(4096U, numSlots / 4)), setMask_((numSlots / 4) - 1),
        stripeMask_(stripes_.size() - 1), rowBytes_(rowBytes), numSlots_(numSlots) {
    assert(numSlots >= 4 && (numSlots & (numSlots - 1)) == 0);
    assert(rowBytes > 0);
  }

  size_t numSlots() const noexcept { return numSlots_; }
  size_t rowBytes() const noexcept { return rowBytes_; }

  bool lookup(BoardKey key, uint8_t *dstOut) noexcept {
    const size_t setIdx = static_cast<size_t>(hashBoardKeySlot(key)) & setMask_;
    std::lock_guard<std::mutex> lk(stripes_[setIdx & stripeMask_].mu);
    const KeySet &ks = keySets_[setIdx];
    for (int w = 0; w < 4; ++w) {
      if (ks.keys[w] == key) {
        std::memcpy(dstOut, vals_.get() + ((setIdx << 2) + static_cast<size_t>(w)) * rowBytes_,
                    rowBytes_);
        return true;
      }
    }
    return false;
  }

  void insert(BoardKey key, const uint8_t *srcRow) noexcept {
    const size_t setIdx = static_cast<size_t>(hashBoardKeySlot(key)) & setMask_;
    std::lock_guard<std::mutex> lk(stripes_[setIdx & stripeMask_].mu);
    KeySet &ks = keySets_[setIdx];
    for (int w = 0; w < 4; ++w) {
      if (ks.keys[w] == key) {
        std::memcpy(vals_.get() + ((setIdx << 2) + static_cast<size_t>(w)) * rowBytes_, srcRow,
                    rowBytes_);
        return;
      }
    }
    uint8_t &rr = rr_[setIdx];
    const size_t w = static_cast<size_t>(rr);
    rr = static_cast<uint8_t>((rr + 1U) & 3U);
    ks.keys[w] = key;
    std::memcpy(vals_.get() + ((setIdx << 2) + w) * rowBytes_, srcRow, rowBytes_);
  }

private:
  std::vector<KeySet> keySets_;
  std::unique_ptr<uint8_t[]> vals_;
  std::vector<uint8_t> rr_;
  std::vector<PaddedMutex> stripes_;
  size_t setMask_ = 0;
  size_t stripeMask_ = 0;
  size_t rowBytes_ = 0;
  size_t numSlots_ = 0;
};

// Direct-mapped per-worker cache for on-the-fly seam-crossing boundary lookups keyed by
// (afterKey, repLine). Used only in banded mode (`fhBoundaryBands >= 1`).
class FhSeamBoundaryCache {
public:
  struct Entry {
    BoardKey key = EMPTY_KEY;
    uint16_t repLine = 0xFFFFU;
    uint8_t q8[MAX_RT_VALUES_PER_BOARD] = {};
  };

  explicit FhSeamBoundaryCache(size_t numSlots = 65536) : slots_(numSlots), mask_(numSlots - 1) {
    assert(numSlots > 0 && (numSlots & (numSlots - 1)) == 0);
  }

  bool lookup(BoardKey key, uint16_t repLine, uint8_t *outQ8, int vpb) const noexcept {
    const size_t idx = slotIndex(key, repLine);
    const Entry &e = slots_[idx];
    if (e.key != key || e.repLine != repLine) {
      return false;
    }
    std::memcpy(outQ8, e.q8, static_cast<size_t>(vpb));
    return true;
  }

  void store(BoardKey key, uint16_t repLine, const uint8_t *q8, int vpb) noexcept {
    Entry &e = slots_[slotIndex(key, repLine)];
    e.key = key;
    e.repLine = repLine;
    std::memcpy(e.q8, q8, static_cast<size_t>(vpb));
  }

private:
  size_t slotIndex(BoardKey key, uint16_t repLine) const noexcept {
    const uint64_t h =
        hashBoardKeySlot(key)
        ^ detail::splitmix64Mix(static_cast<uint64_t>(repLine) + 0x9E3779B97F4A7C15ULL);
    return static_cast<size_t>(h) & mask_;
  }

  std::vector<Entry> slots_;
  size_t mask_ = 0;
};

struct FhBandSidecarBatchMeta {
  uint64_t slabOffset[FH_EXACT_SIDECAR_MAX_SLICES] = {};
  uint32_t slabBytes = 0;
};

struct FhSidecarBatchCacheStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t uniqueEvals = 0;
};

struct FhSidecarPendingWrite {
  uint32_t slabOff = 0;
  uint8_t lc = 0;
  uint8_t missIdx = 0;
};

// Reusable heap-allocated per-worker scratch for `encodeBandSidecarBatchK`. Holds all batch
// buffers off-stack (macOS secondary threads have 512 KB stacks) plus a lock-free 4096-slot L1
// direct-mapped filter cache in front of `FhSharedBoundaryCache` to absorb hot-parent duplicates.
struct FhSidecarWorkerScratch {
  static constexpr size_t L1_SLOTS = 4096U;
  static constexpr size_t L1_MASK = L1_SLOTS - 1U;
  static constexpr size_t L1_ROW_STRIDE =
      static_cast<size_t>(FH_EXACT_SIDECAR_MAX_HORIZONS) * MAX_RT_VALUES_PER_BOARD;

  FhEnsembleBatchScratch evalScratch;
  BoardKey missKeys[NN_EVAL_MAX_BATCH];
  uint16_t missRows[NN_EVAL_MAX_BATCH][BOARD_ROWS];
  uint8_t missQ8[NN_EVAL_MAX_BATCH * L1_ROW_STRIDE];
  std::vector<FhSidecarPendingWrite> pending;
  BoardKey l1Keys[L1_SLOTS];
  uint8_t l1Vals[L1_SLOTS * L1_ROW_STRIDE];

  FhSidecarWorkerScratch() {
    pending.reserve(256);
    resetL1();
  }

  void resetL1() noexcept { std::fill(std::begin(l1Keys), std::end(l1Keys), EMPTY_KEY); }
};

// Selects exact sidecar window width when `fhBoundaryBands == 0`:
// 6 slices/pass when in-RAM or free scratch disk comfortably fits 6 slabs + output TB + 24 GiB
// safety headroom (accounting for K=2 vs K=3 slab expansion), else 4 slices/pass.
inline int selectFhExactWindowSlices(const std::string &outPath, bool useRam, int overrideSlices,
                                     uint64_t graphBytes = 0ULL, int K = 2, uint64_t numBoards = 0,
                                     int numSlices = 0) noexcept {
  if (overrideSlices == FH_EXACT_SIDECAR_FALLBACK_SLICES
      || overrideSlices == FH_EXACT_SIDECAR_MAX_SLICES) {
    return overrideSlices;
  }
  if (useRam) {
    return FH_EXACT_SIDECAR_MAX_SLICES;
  }
  uint64_t minFreeBytes = FH_SIDECAR_6SLICE_MIN_FREE_BYTES;
  if (graphBytes > 0ULL) {
    const uint64_t kU64 = static_cast<uint64_t>(std::max(2, K));
    // Conservative upper bound: ~0.35 * graphBytes per slab at K=2, scaling linearly with K/2.
    const uint64_t estSlabBytes = (graphBytes / 200ULL) * 35ULL * kU64;
    const uint64_t est6Slabs = estSlabBytes * static_cast<uint64_t>(FH_EXACT_SIDECAR_MAX_SLICES);
    const uint64_t outTbBytes = numBoards
                                * (16ULL
                                   + static_cast<uint64_t>(std::max(1, numSlices))
                                         * static_cast<uint64_t>(NUM_PIECES)
                                         * kU64
                                         * 2ULL);
    const uint64_t safetyBytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
    minFreeBytes = est6Slabs + outTbBytes + safetyBytes;
  }
  const std::filesystem::path baseDir = resolveFhScratchDir(outPath);
  std::error_code ec;
  const std::filesystem::space_info sp = std::filesystem::space(baseDir, ec);
  if (!ec && sp.available >= minFreeBytes) {
    return FH_EXACT_SIDECAR_MAX_SLICES;
  }
  return FH_EXACT_SIDECAR_FALLBACK_SLICES;
}

// Evaluates all `hasOut` cells in one SRFHGR02 geometry batch across the active band/window's
// horizons, batching up to 64 unique cache-miss boards per register-blocked ensemble call and
// writing each active slab directly into `outSlabs[s]`.
template <int K>
inline bool encodeBandSidecarBatchK(
    const uint8_t *data, size_t byteSize, uint32_t expectedBoards, uint32_t numBoards,
    const FhBoundaryBand &band, int terminalLines, const FhBoundaryEnsemble &ensemble,
    double boundaryMargin, const float bandHorizons[FH_EXACT_SIDECAR_MAX_HORIZONS][NN_HORIZON_DIM],
    const double bandRawMaxUnits[FH_EXACT_SIDECAR_MAX_HORIZONS], FhSharedBoundaryCache &sharedCache,
    FhSidecarWorkerScratch &scratch,
    std::array<RawByteBuffer, FH_EXACT_SIDECAR_MAX_SLICES> &outSlabs,
    FhBandSidecarBatchMeta &metaOut, FhSidecarBatchCacheStats &statsOut, std::string *errOut) {
  constexpr int vpb = NUM_PIECES * K;
  static constexpr const char *TAG = "SRFHGR02 batch";
  const int numSlabs = band.numSlabs;
  const int numHorizons = band.numHorizons;
  const uint8_t activeMask = band.activeSlabMask;
  const size_t rowBytes = static_cast<size_t>(numHorizons * vpb);
  assert(numSlabs >= 1 && numSlabs <= FH_EXACT_SIDECAR_MAX_SLICES);
  assert(numHorizons >= 1 && numHorizons <= FH_EXACT_SIDECAR_MAX_HORIZONS);
  assert(sharedCache.rowBytes() == rowBytes);

  std::array<RawByteBuffer, FH_EXACT_SIDECAR_MAX_SLICES> localSlabs = std::move(outSlabs);
  for (int s = 0; s < FH_EXACT_SIDECAR_MAX_SLICES; ++s) {
    localSlabs[static_cast<size_t>(s)].clear();
  }
  metaOut = {};

  // Precompute slab -> horizon index for each (s, lc) so inner loops are pure table lookups.
  int hIdxLut[FH_EXACT_SIDECAR_MAX_SLICES][5];
  for (int s = 0; s < numSlabs; ++s) {
    for (int lc = 0; lc <= 4; ++lc) {
      hIdxLut[s][lc] = band.horizonIndexForSlabClear(s, lc, terminalLines);
    }
  }

  scratch.pending.clear();
  uint8_t localSlot[128];
  std::memset(localSlot, 0xFF, sizeof(localSlot));
  int missCount = 0;

  auto flushMisses = [&]() noexcept {
    if (missCount == 0) {
      return;
    }
    evalFhEnsembleBatchMultiHorizonQuant8(ensemble, scratch.missRows, missCount, K, boundaryMargin,
                                          bandHorizons, bandRawMaxUnits, numHorizons,
                                          scratch.missQ8, &scratch.evalScratch);
    for (int m = 0; m < missCount; ++m) {
      const uint8_t *qRow = scratch.missQ8 + static_cast<size_t>(m) * rowBytes;
      const BoardKey mk = scratch.missKeys[m];
      sharedCache.insert(mk, qRow);
      const size_t l1Idx =
          static_cast<size_t>(hashBoardKeySlot(mk)) & FhSidecarWorkerScratch::L1_MASK;
      scratch.l1Keys[l1Idx] = mk;
      std::memcpy(scratch.l1Vals + l1Idx * FhSidecarWorkerScratch::L1_ROW_STRIDE, qRow, rowBytes);
    }
    for (const FhSidecarPendingWrite &pw : scratch.pending) {
      const uint8_t *qRowAll = scratch.missQ8 + static_cast<size_t>(pw.missIdx) * rowBytes;
      for (int s = 0; s < numSlabs; ++s) {
        if ((activeMask & (1U << static_cast<unsigned>(s))) == 0U) {
          continue;
        }
        uint8_t *dst = localSlabs[static_cast<size_t>(s)].data() + pw.slabOff;
        const int hIdx = hIdxLut[s][pw.lc];
        if (hIdx >= 0) {
          std::memcpy(dst, qRowAll + static_cast<size_t>(hIdx * vpb), static_cast<size_t>(vpb));
        } else {
          std::memset(dst, 0, static_cast<size_t>(vpb));
        }
      }
    }
    statsOut.uniqueEvals += static_cast<uint64_t>(missCount);
    missCount = 0;
    scratch.pending.clear();
    std::memset(localSlot, 0xFF, sizeof(localSlot));
  };

  const uint8_t *ptr = data;
  const uint8_t *const end = data + byteSize;
  uint32_t outCellCount = 0;

  for (uint32_t b = 0; b < expectedBoards; ++b) {
    uint32_t boardId = 0;
    if (!readPod(ptr, end, boardId) || boardId >= numBoards) {
      if (errOut)
        *errOut = "Truncated or out-of-range boardId in SRFHGR02 batch";
      outSlabs = std::move(localSlabs);
      return false;
    }
    for (int c = 0; c < NUM_PIECES; ++c) {
      int numCells = 0;
      bool wideEdges = false;
      if (!readAndValidatePieceHeader(ptr, end, K, TAG, numCells, wideEdges, errOut)) {
        outSlabs = std::move(localSlabs);
        return false;
      }
      if (numCells == 0) {
        continue;
      }

      for (int i = 0; i < numCells; ++i) {
        uint32_t cid = INVALID_BOARD_ID;
        int lc = 0;
        bool hasOut = false;
        bool hasTb2 = false;
        if (!readAndValidateCellHeader(ptr, end, numBoards, /*allowTb2=*/false,
                                       /*allowInTbWithOut=*/false, TAG, cid, lc, hasOut, hasTb2,
                                       errOut)) {
          outSlabs = std::move(localSlabs);
          return false;
        }
        if (hasOut) {
          BoardKey afterKey{};
          if (!readPod(ptr, end, afterKey) || (afterKey.lo >> 62) != 0ULL) {
            if (errOut)
              *errOut = "Truncated or invalid afterKey in SRFHGR02 batch";
            outSlabs = std::move(localSlabs);
            return false;
          }
          const size_t l1Idx =
              static_cast<size_t>(hashBoardKeySlot(afterKey)) & FhSidecarWorkerScratch::L1_MASK;
          uint8_t *l1Ptr = scratch.l1Vals + l1Idx * FhSidecarWorkerScratch::L1_ROW_STRIDE;
          bool cacheHit = (scratch.l1Keys[l1Idx] == afterKey);
          if (!cacheHit && sharedCache.lookup(afterKey, l1Ptr)) {
            scratch.l1Keys[l1Idx] = afterKey;
            cacheHit = true;
          }
          if (cacheHit) {
            ++statsOut.hits;
            for (int s = 0; s < numSlabs; ++s) {
              if ((activeMask & (1U << static_cast<unsigned>(s))) == 0U) {
                continue;
              }
              const int hIdx = hIdxLut[s][lc];
              if (hIdx >= 0) {
                localSlabs[static_cast<size_t>(s)].append(l1Ptr + static_cast<size_t>(hIdx * vpb),
                                                          static_cast<size_t>(vpb));
              } else {
                localSlabs[static_cast<size_t>(s)].appendZero(static_cast<size_t>(vpb));
              }
            }
          } else {
            ++statsOut.misses;
            // Deduplicate within the current 64-board miss window.
            uint32_t slot = static_cast<uint32_t>(hashBoardKeySlot(afterKey)) & 127U;
            int foundIdx = -1;
            while (localSlot[slot] != 0xFFU) {
              const int cand = static_cast<int>(localSlot[slot]);
              if (scratch.missKeys[cand] == afterKey) {
                foundIdx = cand;
                break;
              }
              slot = (slot + 1U) & 127U;
            }
            if (foundIdx < 0) {
              if (!decodeAndValidateBoardKey(afterKey, scratch.missRows[missCount])) {
                if (errOut)
                  *errOut = "Invalid afterKey in SRFHGR02 batch";
                outSlabs = std::move(localSlabs);
                return false;
              }
              foundIdx = missCount;
              scratch.missKeys[missCount] = afterKey;
              localSlot[slot] = static_cast<uint8_t>(missCount);
              ++missCount;
            }
            const uint64_t slabOff64 =
                static_cast<uint64_t>(outCellCount) * static_cast<uint64_t>(vpb);
            if (slabOff64 + static_cast<uint64_t>(vpb)
                > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
              if (errOut)
                *errOut = "FH band sidecar slab size exceeds uint32_t";
              outSlabs = std::move(localSlabs);
              return false;
            }
            for (int s = 0; s < numSlabs; ++s) {
              if ((activeMask & (1U << static_cast<unsigned>(s))) == 0U) {
                continue;
              }
              const size_t gotOff =
                  localSlabs[static_cast<size_t>(s)].allocBytes(static_cast<size_t>(vpb));
              assert(gotOff == static_cast<size_t>(slabOff64));
              (void)gotOff;
            }
            scratch.pending.push_back(FhSidecarPendingWrite{static_cast<uint32_t>(slabOff64),
                                                            static_cast<uint8_t>(lc),
                                                            static_cast<uint8_t>(foundIdx)});
            if (missCount == NN_EVAL_MAX_BATCH) {
              flushMisses();
            }
          }
          ++outCellCount;
        }
      }

      if (!skipPieceBuckets(ptr, end, K, wideEdges, TAG, errOut)) {
        outSlabs = std::move(localSlabs);
        return false;
      }
    }
  }
  if (ptr != end) {
    if (errOut)
      *errOut = "Trailing unread bytes in SRFHGR02 batch";
    outSlabs = std::move(localSlabs);
    return false;
  }
  flushMisses();

  const uint64_t slabBytes64 = static_cast<uint64_t>(outCellCount) * static_cast<uint64_t>(vpb);
  if (slabBytes64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    if (errOut)
      *errOut = "FH band sidecar slab size exceeds uint32_t";
    outSlabs = std::move(localSlabs);
    return false;
  }
  metaOut.slabBytes = static_cast<uint32_t>(slabBytes64);
  outSlabs = std::move(localSlabs);
  return true;
}

inline bool encodeBandSidecarBatch(
    const uint8_t *data, size_t byteSize, uint32_t expectedBoards, uint32_t numBoards, int K,
    const FhBoundaryBand &band, int terminalLines, const FhBoundaryEnsemble &ensemble,
    double boundaryMargin, const float bandHorizons[FH_EXACT_SIDECAR_MAX_HORIZONS][NN_HORIZON_DIM],
    const double bandRawMaxUnits[FH_EXACT_SIDECAR_MAX_HORIZONS], FhSharedBoundaryCache &sharedCache,
    FhSidecarWorkerScratch &scratch,
    std::array<RawByteBuffer, FH_EXACT_SIDECAR_MAX_SLICES> &outSlabs,
    FhBandSidecarBatchMeta &metaOut, FhSidecarBatchCacheStats &statsOut, std::string *errOut) {
  if (K == 2) {
    return encodeBandSidecarBatchK<2>(
        data, byteSize, expectedBoards, numBoards, band, terminalLines, ensemble, boundaryMargin,
        bandHorizons, bandRawMaxUnits, sharedCache, scratch, outSlabs, metaOut, statsOut, errOut);
  }
  return encodeBandSidecarBatchK<3>(data, byteSize, expectedBoards, numBoards, band, terminalLines,
                                    ensemble, boundaryMargin, bandHorizons, bandRawMaxUnits,
                                    sharedCache, scratch, outSlabs, metaOut, statsOut, errOut);
}

// Temporary per-window/per-band uint8 sidecar paired 1-to-1 with an SRFHGR02 geometry graph.
// Holds up to 6 slabs per batch (6-slice exact window or 4-phase band); lives in RAM for small
// graphs and in an immediately-unlinked scratch file for large graphs.
class FhBandSidecarStore {
public:
  FhBandSidecarStore() = default;
  FhBandSidecarStore(const FhBandSidecarStore &) = delete;
  FhBandSidecarStore &operator=(const FhBandSidecarStore &) = delete;
  ~FhBandSidecarStore() { close(); }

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
    std::vector<FhBandSidecarBatchMeta>().swap(batches_);
    totalBytes_ = 0;
    activeSlabMask_ = 0U;
    numSlabs_ = 0;
    useNoCache_ = false;
    inRam_ = false;
    opened_ = false;
  }

  bool isOpen() const noexcept { return opened_; }
  bool isDisk() const noexcept { return opened_ && !inRam_; }
  uint64_t totalBytes() const noexcept { return totalBytes_; }

  const uint8_t *ramSlabPtr(size_t batchIdx, int slabIdx) const noexcept {
    assert(opened_ && inRam_ && batchIdx < batches_.size() && slabIdx >= 0 && slabIdx < numSlabs_);
    assert((activeSlabMask_ & (1U << static_cast<unsigned>(slabIdx))) != 0U);
    return ramData_.data() + batches_[batchIdx].slabOffset[slabIdx];
  }

  uint32_t slabBytes(size_t batchIdx) const noexcept {
    assert(opened_ && batchIdx < batches_.size());
    return batches_[batchIdx].slabBytes;
  }

  bool readSlab(size_t batchIdx, int slabIdx, std::vector<uint8_t> &dst,
                std::string *errOut) const {
    assert(opened_ && batchIdx < batches_.size() && slabIdx >= 0 && slabIdx < numSlabs_);
    assert((activeSlabMask_ & (1U << static_cast<unsigned>(slabIdx))) != 0U);
    const FhBandSidecarBatchMeta &bm = batches_[batchIdx];
    dst.resize(bm.slabBytes);
    if (bm.slabBytes == 0U) {
      return true;
    }
    if (inRam_) {
      std::memcpy(dst.data(), ramData_.data() + bm.slabOffset[slabIdx], bm.slabBytes);
      return true;
    }
    if (!readAllAt(fd_, dst.data(), bm.slabBytes, bm.slabOffset[slabIdx], errOut)) {
      return false;
    }
    if (useNoCache_) {
      adviseFdDontNeedRange(fd_, bm.slabOffset[slabIdx], bm.slabBytes);
    }
    return true;
  }

  bool build(const FhGraphStore &graph, const FhBoundaryBand &band, int bandIdx, int terminalLines,
             int K, const FhBoundaryEnsemble &ensemble, double boundaryMargin,
             const std::string &outPath, std::vector<FhDiskStreamSlot> &slotPool, int threads,
             detail::PersistentWorkerPool &pool, bool verbose, std::string *errOut) {
    close();
    const size_t numBatches = graph.batches().size();
    const uint32_t numBoardsU32 = static_cast<uint32_t>(graph.header().numBoards);
    const bool useRam = !graph.isDisk();
    const bool useNoCache = (graph.header().numBoards >= FH_NOCACHE_MIN_BOARDS);
    const uint8_t activeMask = band.activeSlabMask;
    const int numSlabs = band.numSlabs;
    const int numHorizons = band.numHorizons;
    assert(useRam || slotPool.size() >= static_cast<size_t>(threads));
    assert(numSlabs >= 1 && numSlabs <= FH_EXACT_SIDECAR_MAX_SLICES);
    assert(numHorizons >= 1 && numHorizons <= FH_EXACT_SIDECAR_MAX_HORIZONS);

    float bandHorizons[FH_EXACT_SIDECAR_MAX_HORIZONS][NN_HORIZON_DIM] = {};
    double bandRawMaxUnits[FH_EXACT_SIDECAR_MAX_HORIZONS] = {};
    for (int h = 0; h < numHorizons; ++h) {
      const int evalL = band.evalLineForHorizon[static_cast<size_t>(h)];
      const double tMax = fhTheoreticalMaxScore(evalL, terminalLines, 0.0);
      fillFhHorizonFeaturesWithTheoMax(evalL, terminalLines, tMax, bandHorizons[h]);
      bandRawMaxUnits[h] = tMax / FH_POINT_UNIT;
    }

    FdTempCleanupGuard fdGuard;
    if (!useRam) {
      const std::filesystem::path baseDir = resolveFhScratchDir(outPath);
      if (!createUnlinkedTempFd(baseDir, "sr_fh_band", useNoCache, fdGuard.fd,
                                fdGuard.fallbackTmpPath, errOut)) {
        return false;
      }
    }

    std::vector<FhBandSidecarBatchMeta> metaDir(numBatches);
    const size_t rowBytes = static_cast<size_t>(numHorizons * NUM_PIECES * K);
    const size_t cacheSlots = FhSharedBoundaryCache::selectSlotCount(
        graph.header().numBoards, rowBytes, detectHostTotalRamBytes());
    FhSharedBoundaryCache sharedCache(cacheSlots, rowBytes);
    std::vector<std::unique_ptr<FhSidecarWorkerScratch>> workerScratches(
        static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t) {
      workerScratches[static_cast<size_t>(t)] = std::make_unique<FhSidecarWorkerScratch>();
    }
    std::vector<FhSidecarBatchCacheStats> workerStats(static_cast<size_t>(threads));
    std::array<std::vector<std::array<RawByteBuffer, FH_EXACT_SIDECAR_MAX_SLICES>>, 2> outWaveSlabs;
    std::array<std::vector<FhBandSidecarBatchMeta>, 2> outWaveMeta;
    for (int bank = 0; bank < 2; ++bank) {
      outWaveSlabs[static_cast<size_t>(bank)].resize(static_cast<size_t>(threads));
      outWaveMeta[static_cast<size_t>(bank)].resize(static_cast<size_t>(threads));
    }
    std::vector<std::string> workerErrs(static_cast<size_t>(threads));

    uint64_t writeOffset = 0;
    uint64_t prevEvictOff = 0;
    uint64_t prevEvictLen = 0;
    std::string wrErr;
    auto drainWaveSync = [&](int bank, size_t waveStart, size_t waveCount) -> bool {
      const uint64_t waveStartOff = writeOffset;
      for (size_t slot = 0; slot < waveCount; ++slot) {
        const size_t bi = waveStart + slot;
        const auto &slabs = outWaveSlabs[static_cast<size_t>(bank)][slot];
        FhBandSidecarBatchMeta m = outWaveMeta[static_cast<size_t>(bank)][slot];
        for (int s = 0; s < numSlabs; ++s) {
          if ((activeMask & (1U << static_cast<unsigned>(s))) == 0U) {
            m.slabOffset[s] = 0ULL;
            continue;
          }
          const RawByteBuffer &slab = slabs[static_cast<size_t>(s)];
          assert(slab.size() == m.slabBytes);
          m.slabOffset[s] = writeOffset;
          if (!slab.empty()) {
            if (useRam) {
              ramData_.insert(ramData_.end(), slab.data(), slab.data() + slab.size());
            } else if (!writeAllAt(fdGuard.fd, slab.data(), slab.size(), writeOffset, &wrErr)) {
              return false;
            }
            writeOffset += slab.size();
          }
        }
        metaDir[bi] = m;
      }
      if (!useRam && useNoCache && writeOffset > waveStartOff) {
        if (prevEvictLen > 0) {
          flushAndEvictWrittenRange(fdGuard.fd, prevEvictOff, prevEvictLen);
          prevEvictLen = 0;
        }
        const uint64_t evictLen = writeOffset - waveStartOff;
        startAsyncWritebackRange(fdGuard.fd, waveStartOff, evictLen);
        prevEvictOff = waveStartOff;
        prevEvictLen = evictLen;
      }
      return true;
    };

    const auto t0 = std::chrono::steady_clock::now();
    bool buildAborted = false;
    std::string buildErr;
    {
      AsyncDoubleBufferedWaveWriter waveWriter(!useRam && numBatches > 1, drainWaveSync);
      int curBank = 0;
      for (size_t waveStart = 0; waveStart < numBatches;
           waveStart += static_cast<size_t>(threads)) {
        if (!waveWriter.waitBankReady(curBank)) {
          buildAborted = true;
          break;
        }
        const size_t waveCount = std::min(static_cast<size_t>(threads), numBatches - waveStart);
        std::fill(workerErrs.begin(), workerErrs.end(), std::string());
        auto &bankSlabs = outWaveSlabs[static_cast<size_t>(curBank)];
        auto &bankMeta = outWaveMeta[static_cast<size_t>(curBank)];
        pool.run([&](int tid) {
          if (static_cast<size_t>(tid) >= waveCount) {
            return;
          }
          const size_t bi = waveStart + static_cast<size_t>(tid);
          const FhGraphBatchMeta &bm = graph.batches()[bi];
          std::string localErr;
          const uint8_t *srcPtr = nullptr;
          size_t srcBytes = 0;
          if (useRam) {
            srcPtr = graph.ramBatchPtr(bi);
            srcBytes = bm.byteSize;
          } else {
            auto &inBuf = slotPool[static_cast<size_t>(tid)].data;
            if (!graph.readBatch(bi, inBuf, &localErr)) {
              workerErrs[static_cast<size_t>(tid)] = std::move(localErr);
              return;
            }
            srcPtr = inBuf.data();
            srcBytes = inBuf.size();
          }
          if (!encodeBandSidecarBatch(
                  srcPtr, srcBytes, bm.numBoards, numBoardsU32, K, band, terminalLines, ensemble,
                  boundaryMargin, bandHorizons, bandRawMaxUnits, sharedCache,
                  *workerScratches[static_cast<size_t>(tid)], bankSlabs[static_cast<size_t>(tid)],
                  bankMeta[static_cast<size_t>(tid)], workerStats[static_cast<size_t>(tid)],
                  &localErr)) {
            workerErrs[static_cast<size_t>(tid)] = std::move(localErr);
          }
        });
        for (const std::string &we : workerErrs) {
          if (!we.empty()) {
            buildErr = we;
            buildAborted = true;
            break;
          }
        }
        if (buildAborted) {
          break;
        }
        if (!waveWriter.submit(curBank, waveStart, waveCount, drainWaveSync)) {
          buildAborted = true;
          break;
        }
        curBank ^= 1;
      }
      if (buildAborted) {
        waveWriter.abortAndJoin();
      } else if (!waveWriter.finishAndJoin()) {
        buildAborted = true;
      }
    }
    if (!buildAborted && !useRam && useNoCache && prevEvictLen > 0) {
      flushAndEvictWrittenRange(fdGuard.fd, prevEvictOff, prevEvictLen);
    }

    if (buildAborted) {
      if (errOut) {
        if (!buildErr.empty()) {
          *errOut = buildErr;
        } else if (!wrErr.empty()) {
          *errOut = wrErr;
        } else {
          *errOut = "FH band sidecar build failed";
        }
      }
      std::vector<uint8_t>().swap(ramData_);
      return false;
    }

    fd_ = fdGuard.releaseFd();
    tempPath_ = std::move(fdGuard.fallbackTmpPath);
    fdGuard.fallbackTmpPath.clear();
    batches_ = std::move(metaDir);
    totalBytes_ = writeOffset;
    activeSlabMask_ = activeMask;
    numSlabs_ = numSlabs;
    useNoCache_ = useNoCache;
    inRam_ = useRam;
    opened_ = true;

    if (verbose) {
      uint64_t sumHits = 0;
      uint64_t sumMisses = 0;
      uint64_t sumEvals = 0;
      for (const auto &ws : workerStats) {
        sumHits += ws.hits;
        sumMisses += ws.misses;
        sumEvals += ws.uniqueEvals;
      }
      const uint64_t totalCells = sumHits + sumMisses;
      const double hitPct =
          (totalCells > 0)
              ? (100.0 * static_cast<double>(sumHits) / static_cast<double>(totalCells))
              : 0.0;
      const double sec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      char slotBuf[32];
      if (cacheSlots >= (size_t{1U} << 20)) {
        std::snprintf(slotBuf, sizeof(slotBuf), "%zuM", cacheSlots >> 20);
      } else {
        std::snprintf(slotBuf, sizeof(slotBuf), "%zuK", cacheSlots >> 10);
      }
      if (band.isExactWindow) {
        printf("  [FH-win %d L=%d..%d exact %ds/%dh M=%d] sidecar=%.2f GB (%s) | "
               "cache=%.1f%% (%llu evals, %s slots) | %.1fs\n",
               bandIdx, band.loLine, band.hiLine, numSlabs, numHorizons, ensemble.count,
               static_cast<double>(totalBytes_) / (1024.0 * 1024.0 * 1024.0),
               useRam ? "ram" : "disk", hitPct, static_cast<unsigned long long>(sumEvals), slotBuf,
               sec);
      } else {
        printf("  [FH-band %d L=%d..%d rep=(%d,%d,%d,%d) M=%d] sidecar=%.2f GB (%s) | "
               "cache=%.1f%% (%llu evals, %s slots) | %.1fs\n",
               bandIdx, band.loLine, band.hiLine, band.repLineForPhase[0], band.repLineForPhase[1],
               band.repLineForPhase[2], band.repLineForPhase[3], ensemble.count,
               static_cast<double>(totalBytes_) / (1024.0 * 1024.0 * 1024.0),
               useRam ? "ram" : "disk", hitPct, static_cast<unsigned long long>(sumEvals), slotBuf,
               sec);
      }
      fflush(stdout);
    }
    return true;
  }

private:
  std::vector<FhBandSidecarBatchMeta> batches_;
  std::vector<uint8_t> ramData_;
  std::filesystem::path tempPath_;
  uint64_t totalBytes_ = 0;
  int fd_ = -1;
  int numSlabs_ = 0;
  uint8_t activeSlabMask_ = 0U;
  bool useNoCache_ = false;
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

// Decodes and evaluates all K DAS buckets for piece `c` from an SRFHGR01 or SRFHGR02 batch
// after qBuf has been populated for all `numCells` lock placements.
template <typename SliceValT, int K>
inline bool evalPieceBuckets(const uint8_t *&ptr, const uint8_t *end, int numCells, bool wideEdges,
                             int c, const double *qBuf, const std::array<double, NUM_PIECES> &probs,
                             uint16_t *adjOffsets, SliceValT *dstRow, const char *tag,
                             std::string *errOut) noexcept {
  for (int s = 0; s < K; ++s) {
    uint16_t numEarly = 0;
    uint8_t numAdj = 0;
    uint16_t totalAdj = 0;
    if (!readAndValidateBucketHeader(ptr, end, tag, numEarly, numAdj, totalAdj, errOut)) {
      return false;
    }
    if (numAdj > 0) {
      const size_t offBytes = static_cast<size_t>(numAdj + 1) * sizeof(uint16_t);
      if (static_cast<size_t>(end - ptr) < offBytes) {
        if (errOut)
          *errOut = std::string("Truncated adjOffsets in ") + tag;
        return false;
      }
      std::memcpy(adjOffsets, ptr, offBytes);
      ptr += offBytes;
      if (adjOffsets[0] != 0 || adjOffsets[numAdj] != totalAdj) {
        if (errOut)
          *errOut = std::string("Corrupt adjOffsets endpoints in ") + tag;
        return false;
      }
      for (int p = 0; p < static_cast<int>(numAdj); ++p) {
        if (adjOffsets[p] > adjOffsets[p + 1]) {
          if (errOut)
            *errOut = std::string("Non-monotonic adjOffsets in ") + tag;
          return false;
        }
      }
    }

    double bestV = 0.0;
    bool anyCand = false;
    const bool okEdges =
        wideEdges
            ? evalPackedBucketEdges<K, true>(ptr, end, numCells, numEarly, numAdj, totalAdj,
                                             adjOffsets, qBuf, probs, bestV, anyCand, errOut)
            : evalPackedBucketEdges<K, false>(ptr, end, numCells, numEarly, numAdj, totalAdj,
                                              adjOffsets, qBuf, probs, bestV, anyCand, errOut);
    if (!okEdges) {
      return false;
    }
    dstRow[rtValueIndex(c, s, K)] = static_cast<SliceValT>(anyCand ? bestV : 0.0);
  }
  return true;
}

// Evaluates one serialized SRFHGR01 batch for slice `curLines` with compile-time `K` (2 or 3) and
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
  static constexpr const char *TAG = "FH graph batch";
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

  for (uint32_t b = 0; b < expectedBoards; ++b) {
    uint32_t boardId = 0;
    if (!readPod(ptr, end, boardId) || boardId >= numBoards) {
      if (errOut)
        *errOut = "Truncated or out-of-range boardId in FH graph batch";
      return false;
    }
    SliceValT *const dstRow = curSlicePtr + static_cast<size_t>(boardId) * static_cast<size_t>(vpb);

    for (int c = 0; c < NUM_PIECES; ++c) {
      int numCells = 0;
      bool wideEdges = false;
      if (!readAndValidatePieceHeader(ptr, end, K, TAG, numCells, wideEdges, errOut)) {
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
        int lc = 0;
        bool hasOut = false;
        bool hasTb2 = false;
        if (!readAndValidateCellHeader(ptr, end, numBoards, HasOutTb2, /*allowInTbWithOut=*/true,
                                       TAG, cid, lc, hasOut, hasTb2, errOut)) {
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
              fillQBufCellFromRow<K>(qBuf.data(), i, rew, [&](int o) noexcept {
                return static_cast<double>(termRow[o]);
              });
            } else if (hasOut && outScaleByLc[static_cast<size_t>(lc)].scalePts > 0.0) {
              const FhOutBoundaryScale &os = outScaleByLc[static_cast<size_t>(lc)];
              fillQBufCellFromRow<K>(qBuf.data(), i, rew, [&](int o) noexcept {
                const double u = static_cast<double>(unpackFhValue(rawOut[o], outBoundaryScale));
                return std::min(os.capPts, u * os.scalePts);
              });
            } else {
              fillQBufCellRewOnly<K>(qBuf.data(), i, rew);
            }
          } else {
            fillQBufCellRewOnly<K>(qBuf.data(), i, rew);
          }
          continue;
        }

        if (cid != INVALID_BOARD_ID) {
          const SliceValT *const childRow = ringByDelta[static_cast<size_t>(lc)]
                                            + static_cast<size_t>(cid) * static_cast<size_t>(vpb);
          fillQBufCellFromRow<K>(qBuf.data(), i, rew,
                                 [&](int o) noexcept { return static_cast<double>(childRow[o]); });
        } else {
          if (hasOut && outScaleByLc[static_cast<size_t>(lc)].scalePts > 0.0) {
            const FhOutBoundaryScale &os = outScaleByLc[static_cast<size_t>(lc)];
            fillQBufCellFromRow<K>(qBuf.data(), i, rew, [&](int o) noexcept {
              const double u = static_cast<double>(unpackFhValue(rawOut[o], outBoundaryScale));
              return std::min(os.capPts, u * os.scalePts);
            });
          } else {
            fillQBufCellRewOnly<K>(qBuf.data(), i, rew);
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

      if (!evalPieceBuckets<SliceValT, K>(ptr, end, numCells, wideEdges, c, qBuf.data(),
                                          transProb[static_cast<size_t>(c)], adjOffsets, dstRow,
                                          TAG, errOut)) {
        return false;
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

struct FhGeomSliceCtx {
  const FhBandSidecarStore *sidecar = nullptr;
  FhBoundaryEnsemble ensemble{};
  double boundaryMargin = 0.0;
  int activeBand = 0;
  int slabIdx = 0;
  bool isExactWindow = false;
  bool isRawPoints = false;
  std::array<int, 5> bandForLc = {};
  std::array<uint16_t, 5> repLineForLc = {};
  float repHorizonForLc[5][NN_HORIZON_DIM] = {};
  std::array<double, 5> rawMaxUnitsForLc = {};
  std::vector<std::unique_ptr<FhSeamBoundaryCache>> *seamCaches = nullptr;
};

// Evaluates one serialized SRFHGR02 geometry batch paired with its active uint8 sidecar slab for
// slice `curLines`. Exact windows have zero seam misses; legacy banded mode evaluates seam
// crossings on-the-fly via `seamCache` using the exact same ensemble quantization.
template <typename SliceValT, int K>
inline bool evalFhGraphBatchGeomK(const uint8_t *data, size_t byteSize, const uint8_t *sideData,
                                  size_t sideBytes, uint32_t expectedBoards, uint32_t numBoards,
                                  int curLines, int terminalLines,
                                  const detail::TransitionProbMatrix &transProb,
                                  const std::array<double, 5> &rewByLc,
                                  const std::array<FhOutBoundaryScale, 5> &outScaleByLc,
                                  const std::array<SliceValT *, FH_RING_SLOTS_2PLY> &ringByDelta,
                                  const FhGeomSliceCtx &geomCtx, FhSeamBoundaryCache *seamCache,
                                  std::vector<double> &qBuf, std::string *errOut) {
  constexpr int vpb = NUM_PIECES * K;
  static constexpr const char *TAG = "SRFHGR02 batch";
  const size_t needQ = static_cast<size_t>(DAS_MAX_LOCK_MOVES) * K * FH_QBUF_PIECE_STRIDE;
  if (qBuf.size() < needQ) {
    qBuf.resize(needQ, 0.0);
  }

  // Precompute bit-exact boundary LUT per lc (10 KB, L1d).
  double outLut[5][256];
  bool hasOutScaleForLc[5] = {};
  bool isSeamLc[5] = {};
  for (int lc = 0; lc <= 4; ++lc) {
    const double rew = rewByLc[static_cast<size_t>(lc)];
    const FhOutBoundaryScale &os = outScaleByLc[static_cast<size_t>(lc)];
    hasOutScaleForLc[lc] = (curLines + lc < terminalLines) && (os.scalePts > 0.0);
    isSeamLc[lc] = !geomCtx.isExactWindow
                   && (curLines + lc < terminalLines)
                   && (geomCtx.bandForLc[static_cast<size_t>(lc)] != geomCtx.activeBand);
    if (hasOutScaleForLc[lc]) {
      if (geomCtx.isRawPoints) {
        for (int q = 0; q < 256; ++q) {
          outLut[lc][q] = rew + std::min(os.capPts, static_cast<double>(q) * os.scalePts);
        }
      } else {
        for (int q = 0; q < 256; ++q) {
          outLut[lc][q] =
              rew + std::min(os.capPts, unpackFhOut8(static_cast<uint8_t>(q)) * os.scalePts);
        }
      }
    }
  }

  const uint8_t *ptr = data;
  const uint8_t *const end = data + byteSize;
  const uint8_t *sidePtr = sideData;
  const uint8_t *const sideEnd = sideData + sideBytes;
  SliceValT *const curSlicePtr = ringByDelta[0];
  uint16_t afterRows[BOARD_ROWS];
  uint8_t seamQ8[MAX_RT_VALUES_PER_BOARD];
  uint16_t adjOffsets[DAS_MAX_ADJ_STATES + 1];

  for (uint32_t b = 0; b < expectedBoards; ++b) {
    uint32_t boardId = 0;
    if (!readPod(ptr, end, boardId) || boardId >= numBoards) {
      if (errOut)
        *errOut = "Truncated or out-of-range boardId in SRFHGR02 batch";
      return false;
    }
    SliceValT *const dstRow = curSlicePtr + static_cast<size_t>(boardId) * static_cast<size_t>(vpb);

    for (int c = 0; c < NUM_PIECES; ++c) {
      int numCells = 0;
      bool wideEdges = false;
      if (!readAndValidatePieceHeader(ptr, end, K, TAG, numCells, wideEdges, errOut)) {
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
        int lc = 0;
        bool hasOut = false;
        bool hasTb2 = false;
        if (!readAndValidateCellHeader(ptr, end, numBoards, /*allowTb2=*/false,
                                       /*allowInTbWithOut=*/false, TAG, cid, lc, hasOut, hasTb2,
                                       errOut)) {
          return false;
        }
        BoardKey afterKey{};
        const uint8_t *cellSidePtr = nullptr;
        if (hasOut) {
          // Every distinct afterKey in this SRFHGR02 graph was already fully validated during band
          // sidecar construction; check sentinel top bits here and re-validate on seam misses.
          if (!readPod(ptr, end, afterKey) || (afterKey.lo >> 62) != 0ULL) {
            if (errOut)
              *errOut = "Truncated or invalid afterKey in SRFHGR02 batch";
            return false;
          }
          if (static_cast<size_t>(sideEnd - sidePtr) < static_cast<size_t>(vpb)) {
            if (errOut)
              *errOut = "Truncated FH band sidecar slab";
            return false;
          }
          cellSidePtr = sidePtr;
          sidePtr += vpb;
        }

        const double rew = rewByLc[static_cast<size_t>(lc)];
        const int nextLines = curLines + lc;
        if (nextLines >= terminalLines) {
          fillQBufCellRewOnly<K>(qBuf.data(), i, rew);
          continue;
        }
        if (cid != INVALID_BOARD_ID) {
          const SliceValT *const childRow = ringByDelta[static_cast<size_t>(lc)]
                                            + static_cast<size_t>(cid) * static_cast<size_t>(vpb);
          fillQBufCellFromRow<K>(qBuf.data(), i, rew,
                                 [&](int o) noexcept { return static_cast<double>(childRow[o]); });
        } else if (hasOut && hasOutScaleForLc[lc]) {
          const uint8_t *qRow = cellSidePtr;
          if (isSeamLc[lc]) {
            const uint16_t repLine = geomCtx.repLineForLc[static_cast<size_t>(lc)];
            if (seamCache == nullptr || !seamCache->lookup(afterKey, repLine, seamQ8, vpb)) {
              if (!decodeAndValidateBoardKey(afterKey, afterRows)) {
                if (errOut)
                  *errOut = "Invalid afterKey on seam boundary in SRFHGR02 batch";
                return false;
              }
              evalFhEnsembleMultiHorizonQuant8(
                  geomCtx.ensemble, afterRows, K, geomCtx.boundaryMargin,
                  &geomCtx.repHorizonForLc[static_cast<size_t>(lc)],
                  &geomCtx.rawMaxUnitsForLc[static_cast<size_t>(lc)], 1, seamQ8);
              if (seamCache != nullptr) {
                seamCache->store(afterKey, repLine, seamQ8, vpb);
              }
            }
            qRow = seamQ8;
          }
          fillQBufCellDirect<K>(qBuf.data(), i, qRow, outLut[lc]);
        } else {
          fillQBufCellRewOnly<K>(qBuf.data(), i, rew);
        }
      }

      if (!evalPieceBuckets<SliceValT, K>(ptr, end, numCells, wideEdges, c, qBuf.data(),
                                          transProb[static_cast<size_t>(c)], adjOffsets, dstRow,
                                          TAG, errOut)) {
        return false;
      }
    }
  }
  if (ptr != end || sidePtr != sideEnd) {
    if (errOut)
      *errOut = "Trailing unread bytes in SRFHGR02 graph or band sidecar batch";
    return false;
  }
  return true;
}

template <typename SliceValT>
inline bool evalFhGraphBatchGeom(const uint8_t *data, size_t byteSize, const uint8_t *sideData,
                                 size_t sideBytes, uint32_t expectedBoards, uint32_t numBoards,
                                 int curLines, int terminalLines, int K,
                                 const detail::TransitionProbMatrix &transProb,
                                 const std::array<double, 5> &rewByLc,
                                 const std::array<FhOutBoundaryScale, 5> &outScaleByLc,
                                 const std::array<SliceValT *, FH_RING_SLOTS_2PLY> &ringByDelta,
                                 const FhGeomSliceCtx &geomCtx, FhSeamBoundaryCache *seamCache,
                                 std::vector<double> &qBuf, std::string *errOut) {
  if (K == 2) {
    return evalFhGraphBatchGeomK<SliceValT, 2>(
        data, byteSize, sideData, sideBytes, expectedBoards, numBoards, curLines, terminalLines,
        transProb, rewByLc, outScaleByLc, ringByDelta, geomCtx, seamCache, qBuf, errOut);
  }
  return evalFhGraphBatchGeomK<SliceValT, 3>(
      data, byteSize, sideData, sideBytes, expectedBoards, numBoards, curLines, terminalLines,
      transProb, rewByLc, outScaleByLc, ringByDelta, geomCtx, seamCache, qBuf, errOut);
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
    const MappedFhDasTablebase *terminalTb, const FhGeomSliceCtx *geomCtx, int threads,
    detail::PersistentWorkerPool &pool, std::vector<std::vector<double>> &workerQBufs,
    std::vector<std::string> &workerErrs, std::vector<FhDiskStreamSlot> &slotPool,
    std::string &errOut) {
  auto evalBatch = [&](int tid, const uint8_t *gData, size_t gBytes, const uint8_t *sData,
                       size_t sBytes, uint32_t expectedBoards, std::vector<double> &qBuf,
                       std::string *localErr) -> bool {
    if (geomCtx != nullptr) {
      FhSeamBoundaryCache *sc =
          (geomCtx->seamCaches != nullptr && static_cast<size_t>(tid) < geomCtx->seamCaches->size())
              ? (*geomCtx->seamCaches)[static_cast<size_t>(tid)].get()
              : nullptr;
      return evalFhGraphBatchGeom<SliceValT>(
          gData, gBytes, sData, sBytes, expectedBoards, numBoardsU32, curLines, terminalLines, K,
          transProb, rewByLc, outScaleByLc, ringByDelta, *geomCtx, sc, qBuf, localErr);
    }
    return evalFhGraphBatch<SliceValT>(gData, gBytes, expectedBoards, numBoardsU32, curLines,
                                       terminalLines, K, hasTermInGraph, hasOutTb2InGraph,
                                       outBoundaryScale, transProb, rewByLc, rew2ByLc1Lc2,
                                       outScaleByLc, ringByDelta, terminalTb, qBuf, localErr);
  };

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
          const uint8_t *sPtr =
              (geomCtx != nullptr) ? geomCtx->sidecar->ramSlabPtr(bi, geomCtx->slabIdx) : nullptr;
          const size_t sBytes = (geomCtx != nullptr) ? geomCtx->sidecar->slabBytes(bi) : 0U;
          if (!evalBatch(tid, graph.ramBatchPtr(bi), bm.byteSize, sPtr, sBytes, bm.numBoards, qBuf,
                         &localErr)) {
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
        if (geomCtx != nullptr
            && !geomCtx->sidecar->readSlab(bi, geomCtx->slabIdx, slotPool[0].sideData, &errOut)) {
          return false;
        }
        const FhGraphBatchMeta &bm = graph.batches()[bi];
        const uint8_t *sPtr = (geomCtx != nullptr) ? slotPool[0].sideData.data() : nullptr;
        const size_t sBytes = (geomCtx != nullptr) ? slotPool[0].sideData.size() : 0U;
        if (!evalBatch(0, slotPool[0].data.data(), slotPool[0].data.size(), sPtr, sBytes,
                       bm.numBoards, workerQBufs[0], &errOut)) {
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
            const bool readOk = graph.readBatch(bi, slotPool[sIdx].data, &rErr)
                                && (geomCtx == nullptr
                                    || geomCtx->sidecar->readSlab(bi, geomCtx->slabIdx,
                                                                  slotPool[sIdx].sideData, &rErr));
            if (!readOk) {
              workerErrs[0] = std::move(rErr);
              {
                std::lock_guard<std::mutex> lk(qMu);
                anyErr.store(true, std::memory_order_relaxed);
                freeSlots.push_back(sIdx);
              }
              cvReady.notify_all();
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
            const uint8_t *sPtr = (geomCtx != nullptr) ? slotPool[sIdx].sideData.data() : nullptr;
            const size_t sBytes = (geomCtx != nullptr) ? slotPool[sIdx].sideData.size() : 0U;
            const bool ok = evalBatch(tid, slotPool[sIdx].data.data(), slotPool[sIdx].data.size(),
                                      sPtr, sBytes, bm.numBoards, qBuf, &wErr);
            if (!ok) {
              workerErrs[static_cast<size_t>(tid)] = std::move(wErr);
              {
                std::lock_guard<std::mutex> lk(qMu);
                freeSlots.push_back(sIdx);
                anyErr.store(true, std::memory_order_relaxed);
              }
              cvFree.notify_all();
              cvReady.notify_all();
              break;
            }
            {
              std::lock_guard<std::mutex> lk(qMu);
              freeSlots.push_back(sIdx);
            }
            cvFree.notify_one();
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
                            const FhGraphStore &graph, const FhBoundaryEnsemble &ensemble,
                            const MappedFhDasTablebase *terminalTb, const std::string &outPath,
                            SolveFhResult20 &res) {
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

  const bool isGeomGraph = (graph.header().graphFlags & FH_GRAPH_FLAG_OUT_KEYS) != 0U;
  const bool hasStatBoundary =
      !isGeomGraph && ((graph.header().graphFlags & FH_GRAPH_FLAG_BOUNDARY_NN) != 0U);
  const bool hasOutTb2InGraph =
      !isGeomGraph && ((graph.header().graphFlags & FH_GRAPH_FLAG_OUT_TB2) != 0U);
  const bool hasTermInGraph = !isGeomGraph && (graph.header().hasTerminalTb != 0U);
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

  FhBoundaryBandPlan bandPlan{};
  FhBandSidecarStore bandSidecar;
  std::vector<std::unique_ptr<FhSeamBoundaryCache>> seamCaches;
  int loadedBandIdx = -1;
  if (isGeomGraph) {
    assert(!ensemble.empty() && ensemble.isFiniteHorizon());
    const int exactWinW =
        selectFhExactWindowSlices(outPath, !graph.isDisk(), cfg.fhExactWindowSlices,
                                  graph.totalBytes(), K, static_cast<uint64_t>(n), numSlices);
    bandPlan = buildFhBoundaryBands(cfg.minLines, cfg.maxLines, cfg.terminalLines,
                                    cfg.fhBoundaryBands, exactWinW);
    if (!bandPlan.isExact && bandPlan.bands.size() > 1) {
      const size_t seamSlots = (n <= FH_IN_RAM_GRAPH_MAX_BOARDS) ? 1024U : 65536U;
      seamCaches.resize(static_cast<size_t>(threads));
      for (int t = 0; t < threads; ++t) {
        seamCaches[static_cast<size_t>(t)] = std::make_unique<FhSeamBoundaryCache>(seamSlots);
      }
    }
  }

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

    FhGeomSliceCtx geomCtx{};
    const FhGeomSliceCtx *geomCtxPtr = nullptr;
    if (isGeomGraph) {
      const int targetBand = bandPlan.bandFor(curLines);
      if (targetBand != loadedBandIdx) {
        bandSidecar.close();
        if (!bandSidecar.build(graph, bandPlan.bands[static_cast<size_t>(targetBand)], targetBand,
                               cfg.terminalLines, K, ensemble, cfg.fhBoundaryMargin, outPath,
                               slotPool, threads, pool, cfg.verbose, &err)) {
          res.error = err;
          writer.abort();
          return false;
        }
        loadedBandIdx = targetBand;
      }
      geomCtx.sidecar = &bandSidecar;
      geomCtx.ensemble = ensemble;
      geomCtx.boundaryMargin = cfg.fhBoundaryMargin;
      geomCtx.activeBand = loadedBandIdx;
      geomCtx.slabIdx = bandPlan.slabFor(curLines);
      geomCtx.isExactWindow = bandPlan.isExact;
      geomCtx.isRawPoints = ensemble.isFhRawPoints();
      geomCtx.seamCaches = seamCaches.empty() ? nullptr : &seamCaches;
      for (int lc = 0; lc <= 4; ++lc) {
        const int nl = curLines + lc;
        if (nl < cfg.terminalLines) {
          geomCtx.bandForLc[static_cast<size_t>(lc)] = bandPlan.bandFor(nl);
          const int repL = bandPlan.repLineFor(nl);
          geomCtx.repLineForLc[static_cast<size_t>(lc)] = static_cast<uint16_t>(repL);
          const double tMax = fhTheoreticalMaxScore(repL, cfg.terminalLines, 0.0);
          fillFhHorizonFeaturesWithTheoMax(repL, cfg.terminalLines, tMax,
                                           geomCtx.repHorizonForLc[lc]);
          geomCtx.rawMaxUnitsForLc[static_cast<size_t>(lc)] = tMax / FH_POINT_UNIT;
        } else {
          geomCtx.bandForLc[static_cast<size_t>(lc)] = loadedBandIdx;
          geomCtx.repLineForLc[static_cast<size_t>(lc)] = 0U;
          geomCtx.rawMaxUnitsForLc[static_cast<size_t>(lc)] = 0.0;
        }
      }
      geomCtxPtr = &geomCtx;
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
      if (isGeomGraph) {
        if (nl < cfg.terminalLines) {
          if (ensemble.isFhRawPoints()) {
            outScaleByLc[static_cast<size_t>(lc)] = fhComputeFixedFhRawBoundaryScale(
                nl, bandPlan.repLineFor(nl), cfg.terminalLines, cfg.fhBoundaryMargin);
          } else {
            outScaleByLc[static_cast<size_t>(lc)] = fhComputeFixedFhBoundaryScale(
                nl, cfg.terminalLines, cfg.boundaryEmptyByLine[static_cast<size_t>(nl)],
                cfg.fhBoundaryMargin);
          }
        }
      } else if (hasStatBoundary) {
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

    // Sweep popcount layers strictly descending (200 down to 0). Stationary SRNNV001 boundaries
    // refine lc == 0's boundary scale self-consistently so E_est(L) matches E[V(0, full, L)].
    // Fixed prior-round SRNNF001 boundaries decouple E_{k-1}(L) from E_k(L) and solve in 1 pass.
    static constexpr int MAX_LC0_REFINE_PASSES = 8;
    static constexpr double LC0_CONVERGE_REL_TOL = 1e-3;
    const int maxSlicePasses = (hasStatBoundary && emptyIdx < n) ? MAX_LC0_REFINE_PASSES : 1;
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
              terminalTb, geomCtxPtr, threads, pool, workerQBufs, workerErrs, slotPool, err)) {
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
// SRTBS001 atomically to `outPath`. Accepts 0..4 boundary NNUEs (pointwise minimum across 1..4
// finite-horizon ensemble members, or 0..1 stationary SRNNV001 net).
inline SolveFhResult20 solveFh20(const std::vector<BoardKey> &sortedKeys,
                                 const SolveFhConfig20 &cfg, const std::string &outPath,
                                 const std::vector<const TinyDasNet *> &boundaryNns,
                                 const MappedFhDasTablebase *terminalTb = nullptr,
                                 const MappedDasRtTablebase *rankTb = nullptr) {
  SolveFhResult20 res{};
  const auto tTotal0 = std::chrono::steady_clock::now();
  std::string err;
  FhBoundaryEnsemble ensemble{};
  if (!validateFhBoundaryEnsemble(boundaryNns.data(), static_cast<int>(boundaryNns.size()),
                                  cfg.levelBand, cfg.numDasBuckets, cfg.rngMode, ensemble, &err)) {
    res.error = err;
    return res;
  }
  if (!fh_detail::validateSolveFhConfig(cfg, ensemble, err)) {
    res.error = err;
    return res;
  }
  if (cfg.enableOutTb2 && terminalTb != nullptr) {
    res.error = "enableOutTb2 is currently unsupported with terminalTb handoff";
    return res;
  }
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

  const TinyDasNet *boundaryNn = ensemble.primary();
  const bool hasBoundary = !ensemble.empty();
  const bool isFhBoundary = ensemble.isFiniteHorizon();
  if (isFhBoundary && terminalTb != nullptr) {
    res.error = "terminalTb handoff is unsupported with finite-horizon boundary NNUE";
    return res;
  }
  FhGraphHeader expectedHdr{};
  expectedHdr.numBoards = static_cast<uint64_t>(sortedKeys.size());
  expectedHdr.keysHash = hashSortedKeys64(sortedKeys);
  expectedHdr.levelBand = static_cast<uint32_t>(cfg.levelBand);
  expectedHdr.numDasBuckets = static_cast<uint32_t>(cfg.numDasBuckets);
  fillMoveSearchHeaderFields(expectedHdr, cfg.move);
  if (isFhBoundary) {
    std::memcpy(expectedHdr.magic, FH_GEOM_GRAPH_MAGIC, sizeof(FH_GEOM_GRAPH_MAGIC));
    expectedHdr.boundaryHash = 0ULL;
    expectedHdr.terminalKeysHash = 0ULL;
    expectedHdr.graphFlags = FH_GRAPH_FLAG_OUT_KEYS;
    expectedHdr.hasTerminalTb = 0U;
    expectedHdr.outBoundaryScale = 0.0f;
    expectedHdr.boundaryMargin = 0.0f;
  } else {
    std::memcpy(expectedHdr.magic, FH_GRAPH_MAGIC, sizeof(FH_GRAPH_MAGIC));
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
    expectedHdr.graphFlags = (hasBoundary ? FH_GRAPH_FLAG_BOUNDARY_NN : 0U)
                             | (cfg.enableOutTb2 ? FH_GRAPH_FLAG_OUT_TB2 : 0U);
    expectedHdr.hasTerminalTb = (terminalTb != nullptr) ? 1U : 0U;
    expectedHdr.outBoundaryScale = cfg.outBoundaryScale;
    expectedHdr.boundaryMargin = static_cast<float>(cfg.boundaryMargin);
  }

  fh_detail::FhGraphStore graph;
  const auto tGraph0 = std::chrono::steady_clock::now();
  bool cacheExists = false;
  if (!cfg.graphCachePath.empty()) {
    if (!graph.tryOpenExistingCache(cfg.graphCachePath, expectedHdr, cacheExists, &err)) {
      res.error = err;
      return res;
    }
  }
  const char *graphKindTag = isFhBoundary ? "SRFHGR02" : "SRFHGR01";
  if (cacheExists) {
    res.reusedGraphCache = true;
    if (cfg.verbose) {
      printf("Reused FH transition graph cache (%s) %s (%.2f GB, %zu batches)\n", graphKindTag,
             cfg.graphCachePath.c_str(),
             static_cast<double>(graph.totalBytes()) / (1024.0 * 1024.0 * 1024.0),
             graph.batches().size());
      fflush(stdout);
    }
  } else {
    const DasRtMoveTables tables(cfg.move);
    if (!graph.build(sortedKeys, cfg, outPath, boundaryNn, terminalTb, rankTb, tables, expectedHdr,
                     &err)) {
      res.error = err;
      return res;
    }
    if (cfg.verbose) {
      printf("Built FH transition graph (%s, %s, %.2f GB, %zu batches) in %.1fs\n", graphKindTag,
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

  const bool ok = (sortedKeys.size() <= FH_HIGH_PREC_RING_MAX_BOARDS)
                      ? fh_detail::runFhSliceSweep<double>(sortedKeys, cfg, graph, ensemble,
                                                           terminalTb, outPath, res)
                      : fh_detail::runFhSliceSweep<float>(sortedKeys, cfg, graph, ensemble,
                                                          terminalTb, outPath, res);
  if (!ok) {
    return res;
  }
  res.totalSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tTotal0).count();
  res.ok = true;
  return res;
}

// Single-boundary overload forwarding to the ensemble implementation.
inline SolveFhResult20 solveFh20(const std::vector<BoardKey> &sortedKeys,
                                 const SolveFhConfig20 &cfg, const std::string &outPath,
                                 const TinyDasNet *boundaryNn = nullptr,
                                 const MappedFhDasTablebase *terminalTb = nullptr,
                                 const MappedDasRtTablebase *rankTb = nullptr) {
  std::vector<const TinyDasNet *> nns;
  if (boundaryNn != nullptr && boundaryNn->isLoaded()) {
    nns.push_back(boundaryNn);
  }
  return solveFh20(sortedKeys, cfg, outPath, nns, terminalTb, rankTb);
}

// Exact Finite-Horizon RT Soft-Boundary Monte Carlo verifier.
// Plays greedy V_RT(b, c, d, L) from (empty, startLines, highest bucket) until reaching
// terminalLines, topping out, or exiting the tablebase (paying the exact solver boundary B(b', L')
// on exit), and checks mean return against tb.emptyBoardValueAt(startLines).
template <typename FhTbType>
inline SoftMcFhResult20 evaluateSoftBoundaryMcFhRt20(const FhTbType &tb,
                                                     const DasRtMoveTables &tables, int startLines,
                                                     int numGames, uint64_t seed, int numThreads,
                                                     const SoftMcFhOptions20 &opts = {}) {
  SoftMcFhResult20 out{};
  out.startLines = startLines;
  auto fail = [&](const char *msg) -> SoftMcFhResult20 {
    out.ok = false;
    out.error = msg;
    return out;
  };
  if (!tb.isLoaded()) {
    return fail("Tablebase is not loaded");
  }
  if (numGames <= 0) {
    return fail("numGames must be > 0");
  }
  if (!tb.hasLineCount(startLines)) {
    return fail("Tablebase does not cover startLines");
  }
  if (tb.maxLines() != tb.terminalLines() - 1) {
    return fail("Tablebase maxLines must equal terminalLines - 1");
  }
  if (opts.maxSteps <= 0) {
    return fail("maxSteps must be > 0");
  }
  if (!std::isfinite(opts.boundaryMargin) || opts.boundaryMargin < 0.0) {
    return fail("Invalid boundaryMargin (must be finite >= 0)");
  }
  if (!std::isfinite(opts.fhBoundaryMargin)
      || opts.fhBoundaryMargin < 0.0
      || opts.fhBoundaryMargin > 1.0) {
    return fail("Invalid fhBoundaryMargin (must be finite in [0, 1])");
  }
  if (!std::isfinite(opts.outBoundaryScale) || opts.outBoundaryScale <= 0.0f) {
    return fail("Invalid outBoundaryScale (must be finite > 0)");
  }
  if (opts.enableOutTb2 && opts.terminalTb != nullptr) {
    return fail("enableOutTb2 is unsupported with terminalTb");
  }

  const int K = tb.numDasBuckets();
  const int vpb = NUM_PIECES * K;
  const int terminalLines = tb.terminalLines();
  const int threads = std::max(1, std::min(numThreads, numGames));
  const RngMode rngMode = tb.rngMode();
  const auto transProb = detail::buildTransitionProbMatrix(rngMode);
  const MappedFhDasTablebase *const terminalTb = opts.terminalTb;
  const MappedDasRtTablebase *const rankTb = opts.rankTb;

  if (opts.boundaryNn != nullptr && !opts.boundaryEnsemble.empty()) {
    return fail("Specify either boundaryNn or boundaryEnsemble, not both");
  }
  std::vector<const TinyDasNet *> rawBoundaryNns = opts.boundaryEnsemble;
  if (rawBoundaryNns.empty() && opts.boundaryNn != nullptr && opts.boundaryNn->isLoaded()) {
    rawBoundaryNns.push_back(opts.boundaryNn);
  }
  FhBoundaryEnsemble ensemble{};
  std::string ensErr;
  if (!validateFhBoundaryEnsemble(rawBoundaryNns.data(), static_cast<int>(rawBoundaryNns.size()),
                                  tb.levelBand(), K, rngMode, ensemble, &ensErr)) {
    out.ok = false;
    out.error = ensErr;
    return out;
  }
  const TinyDasNet *const boundaryNn = ensemble.primary();
  const bool hasFhBoundary = ensemble.isFiniteHorizon();
  const bool hasFhRawBoundary = ensemble.isFhRawPoints();
  const bool hasStatBoundary = !ensemble.empty() && !hasFhBoundary;
  const bool hasBoundary = !ensemble.empty();

  if (hasFhBoundary) {
    if (opts.enableOutTb2) {
      return fail("enableOutTb2 is unsupported with finite-horizon boundary NNUE");
    }
    if (terminalTb != nullptr) {
      return fail("terminalTb is unsupported with finite-horizon boundary NNUE");
    }
    if (opts.statEmptyVal != 0.0) {
      return fail("statEmptyVal is mutually exclusive with finite-horizon boundary NNUE");
    }
    if (opts.fhBoundaryBands < 0 || opts.fhBoundaryBands > FH_MAX_BOUNDARY_BANDS) {
      return fail("Invalid fhBoundaryBands (expected 0 for exact or 1..8)");
    }
    if (hasFhRawBoundary) {
      if (opts.boundaryEmptyByLine != nullptr) {
        return fail("boundaryEmptyByLine is unsupported with SRNNF002 boundary NNUE");
      }
    } else {
      if (opts.boundaryEmptyByLine == nullptr
          || opts.boundaryEmptyByLine->size() <= static_cast<size_t>(tb.maxLines())) {
        return fail("boundaryEmptyByLine covering [minLines..maxLines] is required for SRNNF001");
      }
      for (int l = tb.minLines(); l <= tb.maxLines(); ++l) {
        const double e = (*opts.boundaryEmptyByLine)[static_cast<size_t>(l)];
        if (!std::isfinite(e) || !(e > 0.0)) {
          return fail("boundaryEmptyByLine must contain finite positive values across "
                      "[minLines..maxLines]");
        }
      }
    }
  } else {
    if (opts.boundaryEmptyByLine != nullptr) {
      return fail("boundaryEmptyByLine is only valid with SRNNF001 boundary NNUE");
    }
    if (opts.fhBoundaryMargin != 0.0) {
      return fail("fhBoundaryMargin is only valid with finite-horizon boundary NNUE");
    }
    if (hasStatBoundary) {
      if (!std::isfinite(opts.statEmptyVal) || opts.statEmptyVal <= 0.0) {
        return fail("Positive statEmptyVal is required for stationary SRNNV001 boundary NNUE");
      }
    }
  }

  const bool useOutTb2 = opts.enableOutTb2;
  if (useOutTb2 && tb.size() >= static_cast<uint64_t>(FH_TB2_MAX_BOARDS)) {
    return fail("Tablebase board count exceeds 27-bit OUT->TB2 ID range");
  }
  if (useOutTb2 && rankTb != nullptr) {
    if (!rankTb->isLoaded()
        || rankTb->level() != tb.levelBand()
        || rankTb->numDasBuckets() != K
        || rankTb->rngMode() != rngMode) {
      return fail("OUT->TB2 ranking tablebase metadata does not match tablebase");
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
        out.ok = false;
        out.error = idxErr.empty() ? "Failed building FlatBoardIndex for OUT->TB2" : idxErr;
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
  FhBoundaryBandPlan fhBandPlan{};
  if (hasFhBoundary) {
    fhBandPlan =
        buildFhBoundaryBands(tb.minLines(), tb.maxLines(), terminalLines, opts.fhBoundaryBands);
  }

  // Precompute exact per-(L, lc) boundary scales matching solveFh20.
  std::vector<std::array<FhOutBoundaryScale, 5>> scaleTable(static_cast<size_t>(terminalLines + 1));
  if (hasFhBoundary) {
    for (int l = tb.minLines(); l <= tb.maxLines(); ++l) {
      for (int lc = 0; lc <= 4; ++lc) {
        const int nl = l + lc;
        if (nl < terminalLines) {
          if (hasFhRawBoundary) {
            scaleTable[static_cast<size_t>(l)][static_cast<size_t>(lc)] =
                fhComputeFixedFhRawBoundaryScale(nl, fhBandPlan.repLineFor(nl), terminalLines,
                                                 opts.fhBoundaryMargin);
          } else {
            scaleTable[static_cast<size_t>(l)][static_cast<size_t>(lc)] =
                fhComputeFixedFhBoundaryScale(nl, terminalLines,
                                              (*opts.boundaryEmptyByLine)[static_cast<size_t>(nl)],
                                              opts.fhBoundaryMargin);
          }
        }
      }
    }
  } else if (hasStatBoundary) {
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
              fhComputeOutBoundaryScale(l, lc, terminalLines, emptyNext, emptyPlus1,
                                        opts.statEmptyVal, opts.boundaryMargin, terminalHandoffMax);
        } else {
          scaleTable[static_cast<size_t>(l)][static_cast<size_t>(lc)] =
              fhComputeTerminalOutBoundaryScale(terminalTb, nl, opts.statEmptyVal,
                                                opts.boundaryMargin);
        }
      }
    }
  }

  NnSoftBoundaryEvalRt20 nnEval{};
  nnEval.net = hasStatBoundary ? boundaryNn : nullptr;
  nnEval.margin = opts.boundaryMargin;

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
    uint8_t q8[MAX_RT_VALUES_PER_BOARD];

    auto fillOutBoundaryQ = [&](double *qc, double rew, int nextLines,
                                const FhOutBoundaryScale &os) {
      if (hasFhBoundary) {
        if (nextLines < terminalLines && os.scalePts > 0.0) {
          const int repL = fhBandPlan.repLineFor(nextLines);
          const double tMax = fhTheoreticalMaxScore(repL, terminalLines, 0.0);
          float repH[NN_HORIZON_DIM] = {};
          fillFhHorizonFeaturesWithTheoMax(repL, terminalLines, tMax, repH);
          const double rawMaxU = tMax / FH_POINT_UNIT;
          evalFhEnsembleMultiHorizonQuant8(ensemble, afterRows, K, opts.fhBoundaryMargin, &repH,
                                           &rawMaxU, 1, q8);
          if (hasFhRawBoundary) {
            for (int o = 0; o < vpb; ++o) {
              qc[o] = rew + std::min(os.capPts, static_cast<double>(q8[o]) * os.scalePts);
            }
          } else {
            for (int o = 0; o < vpb; ++o) {
              qc[o] = rew + std::min(os.capPts, unpackFhOut8(q8[o]) * os.scalePts);
            }
          }
        } else {
          for (int o = 0; o < vpb; ++o) {
            qc[o] = rew;
          }
        }
        return;
      }
      nnEval.evalRowRt(afterRows, K, cont);
      bool ovf = false;
      for (int o = 0; o < vpb; ++o) {
        const double u = quantizeFhOutUnit(cont[o], opts.outBoundaryScale, ovf);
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

      for (int step = 0; step < opts.maxSteps && curLines < terminalLines; ++step) {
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
                fillOutBoundaryQ(qc, rew, nextLines, scaleTable[static_cast<size_t>(curLines)][lc]);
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
            fillOutBoundaryQ(qc, rew, nextLines, scaleTable[static_cast<size_t>(curLines)][lc]);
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

  out.ok = true;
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

// Convenience positional wrapper forwarding to SoftMcFhOptions20 for legacy callers/tests.
template <typename FhTbType>
inline SoftMcFhResult20 evaluateSoftBoundaryMcFhRt20(
    const FhTbType &tb, const DasRtMoveTables &tables, int startLines, int numGames, uint64_t seed,
    int numThreads, const TinyDasNet *boundaryNn, double boundaryMargin = 0.15,
    double statEmptyVal = 0.0, float outBoundaryScale = FH_DEFAULT_OUT_BOUNDARY_SCALE,
    const MappedFhDasTablebase *terminalTb = nullptr, int maxSteps = 2000,
    bool enableOutTb2 = false, const MappedDasRtTablebase *rankTb = nullptr,
    const std::vector<double> *boundaryEmptyByLine = nullptr,
    int fhBoundaryBands = FH_DEFAULT_BOUNDARY_BANDS) {
  SoftMcFhOptions20 opts{};
  opts.boundaryNn = boundaryNn;
  if (boundaryNn != nullptr && boundaryNn->isLoaded() && boundaryNn->isFiniteHorizon()) {
    opts.boundaryMargin = 0.0;
    opts.fhBoundaryMargin = boundaryMargin;
  } else {
    opts.boundaryMargin = boundaryMargin;
    opts.fhBoundaryMargin = 0.0;
  }
  opts.statEmptyVal = statEmptyVal;
  opts.outBoundaryScale = outBoundaryScale;
  opts.terminalTb = terminalTb;
  opts.maxSteps = maxSteps;
  opts.enableOutTb2 = enableOutTb2;
  opts.rankTb = rankTb;
  opts.boundaryEmptyByLine = boundaryEmptyByLine;
  opts.fhBoundaryBands = fhBoundaryBands;
  return evaluateSoftBoundaryMcFhRt20(tb, tables, startLines, numGames, seed, numThreads, opts);
}

} // namespace das

#endif // DAS_TABLEBASE_SOLVER_FH_20ROW_HPP
