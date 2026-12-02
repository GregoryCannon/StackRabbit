#ifndef DAS_TABLEBASE_NNB_NNUE_20ROW_HPP
#define DAS_TABLEBASE_NNB_NNUE_20ROW_HPP

// Isolated No-Next-Box (no mid-air adjustments) NNUE format (SRNNN002), hybrid move selector
// (1-ply + optional 2-ply allOut), soft-boundary adapter, on-policy distillation sampler, and
// 4-part multi-task Adam trainer.
// Supports both outDim == 1 (scalar V(b)) and outDim == 7 (exact V(b, prev)).
// Reuses extractNnFeatures20, dotProduct4, Huber helpers, and PersistentWorkerPool read-only
// from experimental/das_tablebase/ with zero modifications to main-project files.

#include "../core_20row.hpp"
#include "../nnue_20row.hpp"
#include "../tablebase_io_20row.hpp"
#include "nnb_io_20row.hpp"
#include "nnb_solver_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace das::nnb {

inline constexpr char NN_NNB_FILE_MAGIC[8] = {'S', 'R', 'N', 'N', 'N', '0', '0', '2'};
inline constexpr uint32_t NNB_FEATURE_VERSION_V2 = NN_FEATURE_VERSION_20; // 2U (272 inputs)
inline constexpr uint32_t NNB_FEATURE_VERSION_V3 = 3U;                    // 3U (335 inputs)
inline constexpr int NNB_INPUT_DIM_V2 = NN_INPUT_DIM;                     // 272
inline constexpr int NNB_INPUT_DIM_V3 = 335;                              // 272 + 63 dig/surface
inline constexpr int NNB_MAX_INPUT_DIM = NNB_INPUT_DIM_V3;

// FeatureVersion 3 appended feature offsets (indices 272..334; [0..271] identical to v2).
// Normalization shown as [cap]/divisor (values without a cap are naturally bounded by board dims):
inline constexpr int NNB_V3_HOLE_WEIGHT_OFF =
    272; // 1: rows with >=1 filled cell above a true hole (/20)
inline constexpr int NNB_V3_COL_BURIAL_OFF =
    273; // 10: filled cells above lowest true hole per col (/20)
inline constexpr int NNB_V3_HW_ROW_MASK_OFF = 283; // 20: binary mask of rows in holeWeight (0/1)
inline constexpr int NNB_V3_TRUE_HOLES_OFF =
    303; // 1: sealed non-sky-adjacent holes ([20]/10, max 2.0)
inline constexpr int NNB_V3_OPEN_OVERHANG_OFF = 304; // 1: sky-adjacent tuckable overhangs ([10]/10)
inline constexpr int NNB_V3_HOLE_CAP_ROWS_OFF = 305; // 1: distinct rows capping any hole ([10]/10)
inline constexpr int NNB_V3_HOLE_CAP_COUNT_OFF =
    306; // 1: total ceiling-to-hole cells ([20]/10, max 2.0)
inline constexpr int NNB_V3_DIAG_ADJ1_OFF = 307; // 1: non-aligned lower holes at |dc|==1 ([10]/10)
inline constexpr int NNB_V3_DIAG_ADJ2_OFF =
    308; // 1: non-aligned lower holes at |dc|==2, excl |dc|==1 ([10]/10)
inline constexpr int NNB_V3_COL_DIFF_OFF = 309;   // 9: signed clamp(h[c+1]-h[c], -6, 6) / 6
inline constexpr int NNB_V3_COL_WELL_OFF = 318;   // 10: per-column well/dependency depth ([10]/10)
inline constexpr int NNB_V3_FLAT_SPOTS_OFF = 328; // 1: all-height adjacent flat pairs (/9)
inline constexpr int NNB_V3_LEFT5_EXCESS_OFF = 329; // 1: L19 10Hz left-5-tap excess ([10]/10)
inline constexpr int NNB_V3_LEFT5_BLOCKED_OFF =
    330; // 1: L19 10Hz left-5-tap blocked indicator (0/1)
inline constexpr int NNB_V3_LEFTL_EXCESS_OFF = 331; // 1: L19 10Hz flat-L left excess ([10]/10)
inline constexpr int NNB_V3_LEFTL_BLOCKED_OFF =
    332; // 1: L19 10Hz flat-L left blocked indicator (0/1)
inline constexpr int NNB_V3_RIGHT4_EXCESS_OFF = 333; // 1: L19 10Hz right-4-tap excess ([10]/10)
inline constexpr int NNB_V3_RIGHT4_BLOCKED_OFF =
    334; // 1: L19 10Hz right-4-tap blocked indicator (0/1)
static_assert(NNB_V3_RIGHT4_BLOCKED_OFF + 1 == NNB_INPUT_DIM_V3, "V3 feature layout mismatch");

constexpr bool isValidNnbFeatureVersion(uint32_t fv) noexcept {
  return fv == NNB_FEATURE_VERSION_V2 || fv == NNB_FEATURE_VERSION_V3;
}

constexpr int nnbInputDimForFeatureVersion(uint32_t fv) noexcept {
  if (fv == NNB_FEATURE_VERSION_V2) {
    return NNB_INPUT_DIM_V2;
  }
  if (fv == NNB_FEATURE_VERSION_V3) {
    return NNB_INPUT_DIM_V3;
  }
  return 0;
}

constexpr bool isValidNnbNnOutDim(int outDim) noexcept {
  return outDim == 1 || outDim == NUM_PIECES;
}

namespace detail {

// Outlined v3 suffix extractor writing indices [272..334] so v2 callers inline
// extractNnbFeatures20 with zero register-spill or stack-canary overhead.
DAS_NN_NOINLINE inline void extractNnbV3Suffix20(const uint16_t rows[BOARD_ROWS],
                                                 float *out) noexcept {
  // Only [272..302] (holeWeight, perColBurial, isHoleWeightRow) are sparsely written; [303..334]
  // are unconditionally overwritten below.
  std::memset(out + NNB_INPUT_DIM_V2, 0,
              sizeof(float) * static_cast<size_t>(NNB_V3_TRUE_HOLES_OFF - NNB_INPUT_DIM_V2));

  int heights[BOARD_WIDTH] = {};
  uint16_t rowTrueHoles[BOARD_ROWS] = {};

  uint32_t covered = 0U;
  uint32_t prevRow = 0U;
  uint32_t prevHoles = 0U;
  int trueHoles = 0;
  int openOverhangs = 0;
  int holeCapRows = 0;
  int holeCapCount = 0;
  int diagAdjHoles1 = 0;
  int diagAdjHoles2 = 0;

  for (int r = 0; r < BOARD_ROWS; ++r) {
    const uint32_t row = static_cast<uint32_t>(rows[r]) & FULL_ROW_MASK;
    if (row == 0U && covered == 0U) {
      continue;
    }

    const uint32_t newTop = row & ~covered;
    if (newTop != 0U) {
      uint32_t nt = newTop << 22;
      while (nt != 0U) {
        const int c = __builtin_clz(nt);
        nt ^= (0x80000000U >> c);
        heights[c] = BOARD_ROWS - r;
      }
    }

    const uint32_t holes = (~row) & covered;
    if (holes != 0U) {
      const uint32_t skyOpenCols = (~(covered | row)) & FULL_ROW_MASK;
      const uint32_t adjSkyOpen = (((skyOpenCols << 1) & FULL_ROW_MASK) | (skyOpenCols >> 1));
      const uint32_t openMask = holes & adjSkyOpen;
      const uint32_t trueMask = holes & ~openMask;
      openOverhangs += __builtin_popcount(openMask);
      trueHoles += __builtin_popcount(trueMask);
      rowTrueHoles[r] = static_cast<uint16_t>(trueMask);
    }

    if (r > 0) {
      const uint32_t capMask = (~row) & prevRow;
      if (capMask != 0U) {
        ++holeCapRows;
        holeCapCount += __builtin_popcount(capMask);
      }
      if (holes != 0U && prevHoles != 0U) {
        // Exclude directly aligned vertical holes (|dc|==0); diag2 excludes holes already in diag1.
        const uint32_t nonAligned = holes & ~prevHoles;
        const uint32_t shift1 = (((prevHoles << 1) & FULL_ROW_MASK) | (prevHoles >> 1));
        const uint32_t shift2 = (((prevHoles << 2) & FULL_ROW_MASK) | (prevHoles >> 2));
        const uint32_t d1 = nonAligned & shift1;
        const uint32_t d2 = (nonAligned & ~d1) & shift2;
        diagAdjHoles1 += __builtin_popcount(d1);
        diagAdjHoles2 += __builtin_popcount(d2);
      }
    }

    prevRow = row;
    prevHoles = holes;
    covered |= row;
  }

  // Single bottom-up pass for per-column burial and hole-weight rows (skipped on clean boards).
  if (trueHoles > 0) {
    uint32_t belowTrueHole = 0U;
    uint32_t holeWeightRowMask = 0U;
    int colBurial[BOARD_WIDTH] = {};
    for (int r = BOARD_ROWS - 1; r >= 0; --r) {
      const uint32_t row = static_cast<uint32_t>(rows[r]) & FULL_ROW_MASK;
      const uint32_t buriedCols = row & belowTrueHole;
      if (buriedCols != 0U) {
        holeWeightRowMask |= (1U << r);
        uint32_t bc = buriedCols << 22;
        while (bc != 0U) {
          const int c = __builtin_clz(bc);
          bc ^= (0x80000000U >> c);
          ++colBurial[c];
        }
      }
      belowTrueHole |= static_cast<uint32_t>(rowTrueHoles[r]);
    }
    for (int c = 0; c < BOARD_WIDTH; ++c) {
      if (colBurial[c] > 0) {
        out[NNB_V3_COL_BURIAL_OFF + c] = static_cast<float>(colBurial[c]) * (1.0f / 20.0f);
      }
    }
    out[NNB_V3_HOLE_WEIGHT_OFF] =
        static_cast<float>(__builtin_popcount(holeWeightRowMask)) * (1.0f / 20.0f);
    while (holeWeightRowMask != 0U) {
      const int r = __builtin_ctz(holeWeightRowMask);
      holeWeightRowMask &= (holeWeightRowMask - 1U);
      out[NNB_V3_HW_ROW_MASK_OFF + r] = 1.0f;
    }
  }

  out[NNB_V3_TRUE_HOLES_OFF] = static_cast<float>(std::min(trueHoles, 20)) * (1.0f / 10.0f);
  out[NNB_V3_OPEN_OVERHANG_OFF] = static_cast<float>(std::min(openOverhangs, 10)) * (1.0f / 10.0f);
  out[NNB_V3_HOLE_CAP_ROWS_OFF] = static_cast<float>(std::min(holeCapRows, 10)) * (1.0f / 10.0f);
  out[NNB_V3_HOLE_CAP_COUNT_OFF] = static_cast<float>(std::min(holeCapCount, 20)) * (1.0f / 10.0f);
  out[NNB_V3_DIAG_ADJ1_OFF] = static_cast<float>(std::min(diagAdjHoles1, 10)) * (1.0f / 10.0f);
  out[NNB_V3_DIAG_ADJ2_OFF] = static_cast<float>(std::min(diagAdjHoles2, 10)) * (1.0f / 10.0f);

  // Surface deltas (clamped to [-6, 6]), per-column well/dependency depths, and all-height flats.
  int flatSpotCount = 0;
  for (int c = 0; c < BOARD_WIDTH - 1; ++c) {
    const int d = heights[c + 1] - heights[c];
    out[NNB_V3_COL_DIFF_OFF + c] = static_cast<float>(std::clamp(d, -6, 6)) * (1.0f / 6.0f);
    if (d == 0) {
      ++flatSpotCount;
    }
  }
  for (int c = 0; c < BOARD_WIDTH; ++c) {
    const int leftH = (c == 0) ? BOARD_ROWS : heights[c - 1];
    const int rightH = (c + 1 == BOARD_WIDTH) ? BOARD_ROWS : heights[c + 1];
    const int depth = std::max(0, std::min(leftH, rightH) - heights[c]);
    out[NNB_V3_COL_WELL_OFF + c] = static_cast<float>(std::min(depth, 10)) * (1.0f / 10.0f);
  }
  out[NNB_V3_FLAT_SPOTS_OFF] = static_cast<float>(flatSpotCount) * (1.0f / 9.0f);

  // Exact L19 10Hz ("X.....", gravity=2) accessibility surfaces from src/backend/piece_ranges.cpp.
  static constexpr int L19_LEFT5_CAP[BOARD_WIDTH] = {6, 6, 7, 10, 13, 16, 19, 20, 20, 20};
  static constexpr int L19_LEFTL_CAP[BOARD_WIDTH] = {8, 9, 9, 10, 13, 16, 19, 20, 20, 20};
  static constexpr int L19_RIGHT4_CAP[BOARD_WIDTH] = {20, 20, 20, 20, 20, 18, 15, 12, 9, 9};
  int left5Excess = 0;
  int leftLExcess = 0;
  for (int c = 0; c < 7; ++c) {
    left5Excess = std::max(left5Excess, heights[c] - L19_LEFT5_CAP[c]);
    leftLExcess = std::max(leftLExcess, heights[c] - L19_LEFTL_CAP[c]);
  }
  int right4Excess = 0;
  for (int c = 5; c < BOARD_WIDTH; ++c) {
    right4Excess = std::max(right4Excess, heights[c] - L19_RIGHT4_CAP[c]);
  }
  out[NNB_V3_LEFT5_EXCESS_OFF] = static_cast<float>(std::min(left5Excess, 10)) * (1.0f / 10.0f);
  out[NNB_V3_LEFT5_BLOCKED_OFF] = (left5Excess > 0) ? 1.0f : 0.0f;
  out[NNB_V3_LEFTL_EXCESS_OFF] = static_cast<float>(std::min(leftLExcess, 10)) * (1.0f / 10.0f);
  out[NNB_V3_LEFTL_BLOCKED_OFF] = (leftLExcess > 0) ? 1.0f : 0.0f;
  out[NNB_V3_RIGHT4_EXCESS_OFF] = static_cast<float>(std::min(right4Excess, 10)) * (1.0f / 10.0f);
  out[NNB_V3_RIGHT4_BLOCKED_OFF] = (right4Excess > 0) ? 1.0f : 0.0f;
}

} // namespace detail

// Extracts 272 (v2) or 335 (v3) normalized floats from any 20x10 row bitmask array.
// Caller must provide `out` with capacity >= nnbInputDimForFeatureVersion(featureVersion).
// V3 preserves [0..271] bit-identically to extractNnFeatures20 and appends 63 objective digout,
// Swiss-cheese, surface-geometry, and exact L19 10Hz (gravity=2, "X.....") reachability features.
inline void extractNnbFeatures20(const uint16_t rows[BOARD_ROWS], uint32_t featureVersion,
                                 float *out) noexcept {
  assert(isValidNnbFeatureVersion(featureVersion));
  extractNnFeatures20(rows, out, nullptr);
  if (featureVersion != NNB_FEATURE_VERSION_V3) {
    return;
  }
  detail::extractNnbV3Suffix20(rows, out);
}

inline bool anyPieceHasLegalMove10Hz(const uint16_t rows[BOARD_ROWS], int gravity) noexcept {
  if (((rows[0] | rows[1] | rows[2]) & FULL_ROW_MASK) == 0U) {
    return true;
  }
  const Board20 b = Board20::fromRows(rows);
  for (int p = 0; p < NUM_PIECES; ++p) {
    if (hasAnyLegalMove10Hz(b, p, gravity)) {
      return true;
    }
  }
  return false;
}

// Compact cache-resident NNB NNUE (SRNNN002, v2=272 or v3=335 inputs, outDim in {1, 7}).
struct NnbDasNet {
  uint32_t featureVersion = NNB_FEATURE_VERSION_V2;
  int inDim = NNB_INPUT_DIM_V2;
  int h1 = 128;
  int h2 = 64;
  int outDim = 1;
  RngMode rngMode = RngMode::Uniform;
  std::vector<float> params;

  bool isLoaded() const noexcept {
    return !params.empty()
           && isValidNnbFeatureVersion(featureVersion)
           && inDim == nnbInputDimForFeatureVersion(featureVersion)
           && isValidNnbNnOutDim(outDim)
           && h1 > 0
           && h1 <= NN_MAX_HIDDEN_DIM
           && h2 > 0
           && h2 <= NN_MAX_HIDDEN_DIM
           && params.size() == totalParams(inDim, h1, h2, outDim);
  }
  bool isScalar() const noexcept { return outDim == 1; }
  bool isPiece() const noexcept { return outDim == NUM_PIECES; }
  NnbMode mode() const noexcept { return isScalar() ? NnbMode::Scalar : NnbMode::Piece; }

  static size_t totalParams(int inD, int hid1, int hid2, int outD) noexcept {
    return static_cast<size_t>(inD) * static_cast<size_t>(hid1)
           + static_cast<size_t>(hid1)
           + static_cast<size_t>(hid1) * static_cast<size_t>(hid2)
           + static_cast<size_t>(hid2)
           + static_cast<size_t>(outD) * static_cast<size_t>(hid2)
           + static_cast<size_t>(outD);
  }

  size_t offW1() const noexcept { return 0; }
  size_t offB1() const noexcept { return static_cast<size_t>(inDim) * static_cast<size_t>(h1); }
  size_t offW2() const noexcept { return offB1() + static_cast<size_t>(h1); }
  size_t offB2() const noexcept {
    return offW2() + static_cast<size_t>(h1) * static_cast<size_t>(h2);
  }
  size_t offW3() const noexcept { return offB2() + static_cast<size_t>(h2); }
  size_t offB3() const noexcept {
    return offW3() + static_cast<size_t>(outDim) * static_cast<size_t>(h2);
  }

  void initRandom(int hid1, int hid2, int outD, RngMode mode, uint64_t seed,
                  uint32_t featVer = NNB_FEATURE_VERSION_V2) {
    assert(hid1 > 0 && hid1 <= NN_MAX_HIDDEN_DIM);
    assert(hid2 > 0 && hid2 <= NN_MAX_HIDDEN_DIM);
    assert(isValidNnbNnOutDim(outD));
    assert(isValidNnbFeatureVersion(featVer));
    featureVersion = featVer;
    inDim = nnbInputDimForFeatureVersion(featVer);
    h1 = hid1;
    h2 = hid2;
    outDim = outD;
    rngMode = mode;
    params.assign(totalParams(inDim, h1, h2, outDim), 0.0f);

    Rng rng(seed);
    auto initBlock = [&](size_t off, size_t count, double scale) {
      for (size_t i = 0; i < count; ++i) {
        const double u = rng.nextUniform01() * 2.0 - 1.0;
        params[off + i] = static_cast<float>(u * scale);
      }
    };
    initBlock(offW1(), static_cast<size_t>(inDim) * static_cast<size_t>(h1),
              std::sqrt(6.0 / static_cast<double>(inDim)));
    initBlock(offW2(), static_cast<size_t>(h1) * static_cast<size_t>(h2),
              std::sqrt(6.0 / static_cast<double>(h1)));
    initBlock(offW3(), static_cast<size_t>(outDim) * static_cast<size_t>(h2),
              std::sqrt(3.0 / static_cast<double>(h2)));
  }

  // Zero-padded expansion from a loaded v2 (272-input) net to v3 (335-input), preserving
  // bit-identical outputs at initialization while exposing the 63 new W1 rows to training.
  NnbDasNet expandV2ToV3() const {
    NnbDasNet out;
    if (!isLoaded() || featureVersion != NNB_FEATURE_VERSION_V2) {
      return out;
    }
    out.featureVersion = NNB_FEATURE_VERSION_V3;
    out.inDim = NNB_INPUT_DIM_V3;
    out.h1 = h1;
    out.h2 = h2;
    out.outDim = outDim;
    out.rngMode = rngMode;
    out.params.assign(totalParams(out.inDim, out.h1, out.h2, out.outDim), 0.0f);
    const size_t w1OldCount = static_cast<size_t>(inDim) * static_cast<size_t>(h1);
    std::memcpy(out.params.data() + out.offW1(), params.data() + offW1(),
                w1OldCount * sizeof(float));
    const size_t tailCount = params.size() - offB1();
    std::memcpy(out.params.data() + out.offB1(), params.data() + offB1(),
                tailCount * sizeof(float));
    return out;
  }

  NnbDasNet scaledOutputCopy(float scale) const {
    NnbDasNet out;
    if (!isLoaded() || !std::isfinite(scale) || !(scale > 0.0f)) {
      return out;
    }
    out = *this;
    for (size_t i = out.offW3(); i < out.params.size(); ++i) {
      const float scaled = out.params[i] * scale;
      if (!std::isfinite(scaled)) {
        return NnbDasNet{};
      }
      out.params[i] = scaled;
    }
    return out;
  }

  // Caller must provide `x` with at least `inDim` floats (NNB_INPUT_DIM_V2 or NNB_INPUT_DIM_V3).
  void computeHidden(const float *__restrict__ x, float *__restrict__ a1,
                     float *__restrict__ a2) const noexcept {
    assert(isLoaded());
    if (h1 == 128 && h2 == 64) {
      computeHiddenFixed<128, 64>(x, a1, a2);
      return;
    }
    if (h1 == 192 && h2 == 64) {
      computeHiddenFixed<192, 64>(x, a1, a2);
      return;
    }
    if (h1 == 256 && h2 == 64) {
      computeHiddenFixed<256, 64>(x, a1, a2);
      return;
    }
    const float *__restrict__ w1 = params.data() + offW1();
    const float *__restrict__ b1 = params.data() + offB1();
    const float *__restrict__ w2 = params.data() + offW2();
    const float *__restrict__ b2 = params.data() + offB2();

    for (int j = 0; j < h1; ++j) {
      a1[j] = b1[j];
    }
    for (int i = 0; i < inDim; ++i) {
      const float xi = x[i];
      if (xi == 0.0f) {
        continue;
      }
      const float *__restrict__ row = w1 + static_cast<size_t>(i) * static_cast<size_t>(h1);
      for (int j = 0; j < h1; ++j) {
        a1[j] += xi * row[j];
      }
    }
    for (int j = 0; j < h1; ++j) {
      a1[j] = (a1[j] > 0.0f) ? a1[j] : 0.0f;
    }
    for (int k = 0; k < h2; ++k) {
      a2[k] = b2[k];
    }
    for (int j = 0; j < h1; ++j) {
      const float aj = a1[j];
      const float *__restrict__ row = w2 + static_cast<size_t>(j) * static_cast<size_t>(h2);
      for (int k = 0; k < h2; ++k) {
        a2[k] += aj * row[k];
      }
    }
    for (int k = 0; k < h2; ++k) {
      a2[k] = (a2[k] > 0.0f) ? a2[k] : 0.0f;
    }
  }

  // Caller must provide `x` with at least `inDim` floats matching `featureVersion`.
  void forwardFeaturesAll(const float *x, float out[NUM_PIECES]) const noexcept {
    assert(isLoaded());
    if (h1 + h2 <= NN_FAST_STACK_SUM) {
      alignas(16) float buf[NN_FAST_STACK_SUM];
      forwardWithBuf(x, buf, buf + h1, out);
    } else {
      forwardLarge(x, out);
    }
  }

  // Caller must provide `x` with at least `inDim` floats matching `featureVersion`.
  float forwardFeaturesSlot(const float *x, int slot) const noexcept {
    assert(isLoaded() && slot >= 0 && slot < outDim);
    if (h1 + h2 <= NN_FAST_STACK_SUM) {
      alignas(16) float buf[NN_FAST_STACK_SUM];
      return forwardSlotWithBuf(x, buf, buf + h1, slot);
    }
    return forwardSlotLarge(x, slot);
  }

  float evalScalar(const uint16_t rows[BOARD_ROWS]) const noexcept {
    assert(isLoaded() && outDim == 1);
    float x[NNB_MAX_INPUT_DIM];
    extractNnbFeatures20(rows, featureVersion, x);
    return forwardFeaturesSlot(x, 0);
  }

  void evalPieceAll(const uint16_t rows[BOARD_ROWS], float out[NUM_PIECES]) const noexcept {
    assert(isLoaded() && outDim == NUM_PIECES);
    float x[NNB_MAX_INPUT_DIM];
    extractNnbFeatures20(rows, featureVersion, x);
    forwardFeaturesAll(x, out);
  }

  // Single-pass post-lock continuation evaluator computing both unclamped (raw, for all-OUT
  // ranking) and non-negative clamped (for mixed IN/OUT safety-margin pricing) values from one
  // forward pass.
  //   - outDim == 1: predicts scalar V(b) directly.
  //   - outDim == 7: predicts V(b, prev) directly, reading slot `prevPiece` (the piece just locked
  //     to reach `rows`), or the stationary expectation sum_p openingPieceProb(mode, p) * V(b, p)
  //     when projectScalar == true.
  // When gravity >= 0 and the top 3 rows are occupied, guaranteed spawn-death boards (no piece can
  // legally move) are gated to 0.0 (non-negative) and <= 0.0 (raw) for parity with
  // NnbSoftBoundaryEval20.
  void evalContinuationPair(const uint16_t rows[BOARD_ROWS], RngMode mode, int prevPiece,
                            bool projectScalar, double &outRaw, double &outNonNeg,
                            int gravity = -1) const noexcept {
    outRaw = 0.0;
    outNonNeg = 0.0;
    if (!isLoaded()) {
      return;
    }
    const bool checkSpawn =
        (gravity >= 0) && (((rows[0] | rows[1] | rows[2]) & FULL_ROW_MASK) != 0U);
    float x[NNB_MAX_INPUT_DIM];
    extractNnbFeatures20(rows, featureVersion, x);

    const bool deadSpawn = checkSpawn && !anyPieceHasLegalMove10Hz(rows, gravity);
    if (outDim == 1 || !projectScalar) {
      const int slot = (outDim == 1) ? 0 : prevPiece;
      assert(slot >= 0 && slot < outDim);
      const float vSlot = forwardFeaturesSlot(x, slot);
      const double raw = std::isfinite(vSlot) ? static_cast<double>(vSlot) : 0.0;
      if (deadSpawn) {
        outRaw = std::min(0.0, raw);
        outNonNeg = 0.0;
      } else {
        outRaw = raw;
        outNonNeg = (raw > 0.0) ? raw : 0.0;
      }
      return;
    }

    float v[NUM_PIECES];
    forwardFeaturesAll(x, v);
    double evRaw = 0.0;
    double evNonNeg = 0.0;
    for (int p = 0; p < NUM_PIECES; ++p) {
      const double w = openingPieceProb(mode, p);
      const double vp = std::isfinite(v[p]) ? static_cast<double>(v[p]) : 0.0;
      if (deadSpawn) {
        evRaw += w * std::min(0.0, vp);
      } else {
        evRaw += w * vp;
        if (vp > 0.0) {
          evNonNeg += w * vp;
        }
      }
    }
    outRaw = evRaw;
    outNonNeg = evNonNeg;
  }

  // Stationary expected value E[V(b)] (non-negative clamped per output).
  double evalExpected(const uint16_t rows[BOARD_ROWS], RngMode mode) const noexcept {
    double raw = 0.0;
    double nonNeg = 0.0;
    evalContinuationPair(rows, mode, /*prevPiece=*/0, /*projectScalar=*/true, raw, nonNeg);
    return nonNeg;
  }

  // Stationary expected value E[V(b)] (raw unclamped, e.g. for diagnostics/calibration checks).
  double evalExpectedRaw(const uint16_t rows[BOARD_ROWS], RngMode mode) const noexcept {
    double raw = 0.0;
    double nonNeg = 0.0;
    evalContinuationPair(rows, mode, /*prevPiece=*/0, /*projectScalar=*/true, raw, nonNeg);
    return raw;
  }

  // Raw (unclamped) post-lock continuation for all-OUT move ranking.
  double evalContinuationRaw(const uint16_t rows[BOARD_ROWS], RngMode mode, int prevPiece,
                             bool projectScalar = false, int gravity = -1) const noexcept {
    double raw = 0.0;
    double nonNeg = 0.0;
    evalContinuationPair(rows, mode, prevPiece, projectScalar, raw, nonNeg, gravity);
    return raw;
  }

  // Non-negative post-lock continuation for mixed IN/OUT partial-OUT margin pricing.
  double evalContinuationNonNeg(const uint16_t rows[BOARD_ROWS], RngMode mode, int prevPiece,
                                bool projectScalar = false, int gravity = -1) const noexcept {
    double raw = 0.0;
    double nonNeg = 0.0;
    evalContinuationPair(rows, mode, prevPiece, projectScalar, raw, nonNeg, gravity);
    return nonNeg;
  }

  // Atomic .tmp + rename save (SRNNN002).
  bool save(const std::string &path, std::string *errOut = nullptr) const {
    if (!isLoaded()) {
      if (errOut) {
        *errOut = "Cannot save unloaded NnbDasNet";
      }
      return false;
    }
    for (float v : params) {
      if (!std::isfinite(v)) {
        if (errOut) {
          *errOut = "NnbDasNet contains non-finite weights";
        }
        return false;
      }
    }
    std::error_code ec;
    const std::filesystem::path targetPath(path);
    if (targetPath.has_parent_path()) {
      std::filesystem::create_directories(targetPath.parent_path(), ec);
      if (ec) {
        if (errOut) {
          *errOut = "Failed to create directories for " + path + ": " + ec.message();
        }
        return false;
      }
    }

    TinyNnHeader hdr{};
    std::memcpy(hdr.magic, NN_NNB_FILE_MAGIC, sizeof(NN_NNB_FILE_MAGIC));
    hdr.featureVersion = featureVersion;
    hdr.inDim = static_cast<uint32_t>(inDim);
    hdr.h1 = static_cast<uint32_t>(h1);
    hdr.h2 = static_cast<uint32_t>(h2);
    hdr.outDim = static_cast<uint32_t>(outDim);
    hdr.rngMode = static_cast<uint32_t>(rngMode);

#ifndef _WIN32
    const std::string tmpPath =
        path + ".tmp." + std::to_string(static_cast<unsigned long>(getpid()));
#else
    const std::string tmpPath = path + ".tmp";
#endif
    {
      std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
      if (!out) {
        if (errOut) {
          *errOut = "Failed to open SRNNN002 output: " + tmpPath;
        }
        return false;
      }
      out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
      out.write(reinterpret_cast<const char *>(params.data()),
                static_cast<std::streamsize>(params.size() * sizeof(float)));
      out.flush();
      if (!out.good()) {
        if (errOut) {
          *errOut = "Failed writing SRNNN002 file: " + tmpPath;
        }
        out.close();
        std::filesystem::remove(tmpPath, ec);
        return false;
      }
    }
    std::filesystem::rename(tmpPath, path, ec);
    if (ec) {
      if (errOut) {
        *errOut = "Failed renaming SRNNN002 file to " + path + ": " + ec.message();
      }
      std::error_code rmEc;
      std::filesystem::remove(tmpPath, rmEc);
      return false;
    }
    return true;
  }

  // Transactional load: existing network stays intact on any validation/I/O error.
  bool load(const std::string &path, std::string *errOut = nullptr) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
      if (errOut) {
        *errOut = "Failed to open SRNNN002 file: " + path;
      }
      return false;
    }
    const std::streamoff fileSize = in.tellg();
    if (fileSize < static_cast<std::streamoff>(sizeof(TinyNnHeader))) {
      if (errOut) {
        *errOut = "SRNNN002 file smaller than header: " + path;
      }
      return false;
    }
    in.seekg(0, std::ios::beg);
    TinyNnHeader hdr{};
    in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!in.good() || std::memcmp(hdr.magic, NN_NNB_FILE_MAGIC, sizeof(NN_NNB_FILE_MAGIC)) != 0) {
      if (errOut) {
        *errOut = "Invalid SRNNN002 magic in: " + path;
      }
      return false;
    }
    if (!isValidNnbFeatureVersion(hdr.featureVersion)
        || static_cast<int>(hdr.inDim) != nnbInputDimForFeatureVersion(hdr.featureVersion)
        || !isValidNnbNnOutDim(static_cast<int>(hdr.outDim))
        || hdr.h1 == 0
        || hdr.h1 > NN_MAX_HIDDEN_DIM
        || hdr.h2 == 0
        || hdr.h2 > NN_MAX_HIDDEN_DIM
        || hdr.rngMode > 1U) {
      if (errOut) {
        *errOut = "Unsupported SRNNN002 header dimensions or featureVersion in: " + path;
      }
      return false;
    }
    const size_t expectedParams =
        totalParams(static_cast<int>(hdr.inDim), static_cast<int>(hdr.h1), static_cast<int>(hdr.h2),
                    static_cast<int>(hdr.outDim));
    const uint64_t expectedBytes =
        sizeof(TinyNnHeader) + static_cast<uint64_t>(expectedParams) * sizeof(float);
    if (static_cast<uint64_t>(fileSize) != expectedBytes) {
      if (errOut) {
        *errOut = "SRNNN002 file size mismatch: " + path;
      }
      return false;
    }
    std::vector<float> loaded(expectedParams);
    in.read(reinterpret_cast<char *>(loaded.data()),
            static_cast<std::streamsize>(expectedParams * sizeof(float)));
    if (!in.good()) {
      if (errOut) {
        *errOut = "Failed reading SRNNN002 weights: " + path;
      }
      return false;
    }
    for (float v : loaded) {
      if (!std::isfinite(v)) {
        if (errOut) {
          *errOut = "SRNNN002 contains non-finite weights: " + path;
        }
        return false;
      }
    }
    featureVersion = hdr.featureVersion;
    inDim = static_cast<int>(hdr.inDim);
    h1 = static_cast<int>(hdr.h1);
    h2 = static_cast<int>(hdr.h2);
    outDim = static_cast<int>(hdr.outDim);
    rngMode = (hdr.rngMode == 1U) ? RngMode::Nes : RngMode::Uniform;
    params = std::move(loaded);
    return true;
  }

private:
  template <int H1, int H2>
  void computeHiddenFixed(const float *__restrict__ x, float *__restrict__ a1,
                          float *__restrict__ a2) const noexcept {
    const float *__restrict__ w1 = params.data() + offW1();
    const float *__restrict__ b1 = params.data() + offB1();
    const float *__restrict__ w2 = params.data() + offW2();
    const float *__restrict__ b2 = params.data() + offB2();

    for (int j = 0; j < H1; ++j) {
      a1[j] = b1[j];
    }
    const int nIn = inDim;
    for (int i = 0; i < nIn; ++i) {
      const float xi = x[i];
      if (xi == 0.0f) {
        continue;
      }
      const float *__restrict__ row = w1 + static_cast<size_t>(i) * static_cast<size_t>(H1);
      for (int j = 0; j < H1; ++j) {
        a1[j] += xi * row[j];
      }
    }
    for (int j = 0; j < H1; ++j) {
      a1[j] = (a1[j] > 0.0f) ? a1[j] : 0.0f;
    }

    for (int k = 0; k < H2; ++k) {
      a2[k] = b2[k];
    }
    for (int j = 0; j < H1; ++j) {
      const float aj = a1[j];
      const float *__restrict__ row = w2 + static_cast<size_t>(j) * static_cast<size_t>(H2);
      for (int k = 0; k < H2; ++k) {
        a2[k] += aj * row[k];
      }
    }
    for (int k = 0; k < H2; ++k) {
      a2[k] = (a2[k] > 0.0f) ? a2[k] : 0.0f;
    }
  }

  void forwardWithBuf(const float *x, float *a1, float *a2, float *out) const noexcept {
    computeHidden(x, a1, a2);
    const float *__restrict__ w3 = params.data() + offW3();
    const float *__restrict__ b3 = params.data() + offB3();
    for (int o = 0; o < outDim; ++o) {
      out[o] =
          b3[o]
          + das::detail::dotProduct4(w3 + static_cast<size_t>(o) * static_cast<size_t>(h2), a2, h2);
    }
  }

  DAS_NN_NOINLINE void forwardLarge(const float *x, float *out) const noexcept {
    float buf[NN_MAX_HIDDEN_DIM * 2];
    forwardWithBuf(x, buf, buf + h1, out);
  }

  float forwardSlotWithBuf(const float *x, float *a1, float *a2, int slot) const noexcept {
    computeHidden(x, a1, a2);
    const float *__restrict__ w3 = params.data() + offW3();
    const float *__restrict__ b3 = params.data() + offB3();
    return b3[slot]
           + das::detail::dotProduct4(w3 + static_cast<size_t>(slot) * static_cast<size_t>(h2), a2,
                                      h2);
  }

  DAS_NN_NOINLINE float forwardSlotLarge(const float *x, int slot) const noexcept {
    float buf[NN_MAX_HIDDEN_DIM * 2];
    return forwardSlotWithBuf(x, buf, buf + h1, slot);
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

  void evalScaledNonNeg(const uint16_t afterRows[BOARD_ROWS], NnbMode mode,
                        double outVals[NUM_PIECES]) const noexcept {
    const int count = (mode == NnbMode::Scalar) ? 1 : NUM_PIECES;
    for (int i = 0; i < count; ++i) {
      outVals[i] = 0.0;
    }
    if (net == nullptr
        || !net->isLoaded()
        || net->mode() != mode
        || !std::isfinite(boundaryScale)
        || boundaryScale <= 0.0) {
      return;
    }
    const bool topClear = ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
    if (!topClear && !anyPieceHasLegalMove10Hz(afterRows, gravity)) {
      return;
    }
    if (mode == NnbMode::Scalar) {
      const double pred = boundaryScale * static_cast<double>(net->evalScalar(afterRows));
      outVals[0] = (std::isfinite(pred) && pred > 0.0) ? pred : 0.0;
      return;
    }

    float raw[NUM_PIECES];
    net->evalPieceAll(afterRows, raw);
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
  bool projectScalarNn = false;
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
  bool isPieceModel;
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
// (weighted by P(n | prevPiece) for Piece models or openingPieceProb for Scalar models).
// Outlined (noinline) to keep caller stack frames strictly < 4 KB with zero ___chkstk_darwin.
DAS_NN_NOINLINE inline PostLockExpectimax20
evalPostLockExpectimax1Ply(const Board20 &bPost, int prevPiece,
                           const HybridSearchCtx20 &ctx) noexcept {
  PostLockExpectimax20 res{};
  const TuckSetupInfo tucks = computeTuckSetupInfo(bPost);
  PlacementList plNext;
  uint16_t afterNextRows[BOARD_ROWS];

  for (int n = 0; n < NUM_PIECES; ++n) {
    const double wn = ctx.isPieceModel ? pieceTransitionProb(ctx.modelRng, prevPiece, n)
                                       : openingPieceProb(ctx.modelRng, n);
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
        ctx.nn->evalContinuationPair(afterNextRows, ctx.nn->rngMode, n, ctx.opts->projectScalarNn,
                                     contRaw, contNonNeg, ctx.gravity);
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
    const double wn = ctx.isPieceModel ? pieceTransitionProb(ctx.modelRng, prevPiece, n)
                                       : openingPieceProb(ctx.modelRng, n);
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
        qScreen = rewNext
                  + dFacNext
                        * ctx.nn->evalContinuationRaw(afterNextRows, ctx.nn->rngMode, n,
                                                      ctx.opts->projectScalarNn, ctx.gravity);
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
    nextW[n] = ctx.isPieceModel ? pieceTransitionProb(ctx.modelRng, curPiece, n)
                                : openingPieceProb(ctx.modelRng, n);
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
            qScreen = rew2
                      + dFac2
                            * ctx.nn->evalContinuationRaw(after2Rows, ctx.nn->rngMode, n,
                                                          ctx.opts->projectScalarNn, ctx.gravity);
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
  const bool hasNn = (nn != nullptr && nn->isLoaded());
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
      nn->evalContinuationPair(afterRows, nn->rngMode, curPiece, opts.projectScalarNn, contRaw,
                               contNonNeg, gravity);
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
      hasTb ? tb->isPiece() : (hasNn && nn->isPiece() && !opts.projectScalarNn),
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

// ---------------- On-Policy NNB Distillation & 4-Part Multi-Task Trainer ----------------

struct NnbLabeledMoveCand20 {
  std::array<uint16_t, BOARD_ROWS> afterRows{};
  uint8_t linesCleared = 0;
  bool superviseChildVal = false;
  bool isTerminal = false;
  double qStar = 0.0;
  double childValTarget = 0.0;
};
static_assert(sizeof(NnbLabeledMoveCand20) == 64,
              "NnbLabeledMoveCand20 should fit a single 64-byte cache line");

struct NnbLabeledDecision20 {
  std::array<uint16_t, BOARD_ROWS> rows{};
  uint8_t curPiece = 0;
  bool boardInTb = false;
  bool hasRankingSignal = false;
  float sampleWeight = 1.0f;
  std::array<float, NUM_PIECES> vStar{}; // [0] for Scalar, [0..6] for Piece
  std::vector<NnbLabeledMoveCand20> moves;
};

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
  if (!tb.isLoaded() || cfg.numGames <= 0 || cfg.maxDecisions <= 0) {
    return;
  }
  const int gravity = getGravity20(tb.level());
  const double gamma = tb.gamma();
  const DiscountMode discountMode = tb.discountMode();
  const RngMode rngMode = tb.rngMode();
  const bool scalarIid = tb.isScalar();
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
        dec.curPiece = static_cast<uint8_t>(curPiece);

        BoardKey parentKey{};
        if (encodeBoardKey(board.rows(), parentKey, board.topNonEmptyRow)) {
          const uint32_t pid = tb.findBoardId(parentKey);
          if (pid != INVALID_BOARD_ID) {
            dec.boardInTb = true;
            if (tb.isScalar()) {
              dec.vStar[0] = tb.scalarValueById(pid);
            } else {
              tb.copyPieceValuesById(pid, dec.vStar.data());
            }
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
              guideNn->evalContinuationPair(afterRows, guideNn->rngMode, curPiece,
                                            /*projectScalar=*/false, contRaw, contNonNeg, gravity);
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
        curPiece =
            scalarIid ? rng.sampleOpeningPiece(rngMode) : rng.sampleNextPiece(rngMode, curPiece);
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

inline double computeNnbBatchSliceLossAndGrad(const NnbDasNet &net,
                                              const std::vector<NnbLabeledDecision20> &data,
                                              const int *indices, int count,
                                              const NnTrainConfig20 &cfg,
                                              std::vector<double> &gradOut,
                                              das::detail::WorkerTrainScratch &sc) noexcept {
  assert(net.isLoaded());
  const int inD = net.inDim;
  const int h1 = net.h1;
  const int h2 = net.h2;
  const int outD = net.outDim;
  const size_t offW1 = net.offW1();
  const size_t offB1 = net.offB1();
  const size_t offW2 = net.offW2();
  const size_t offB2 = net.offB2();
  const size_t offW3 = net.offW3();
  const size_t offB3 = net.offB3();
  const float *__restrict__ w2 = net.params.data() + offW2;
  const float *__restrict__ w3 = net.params.data() + offW3;
  const float *__restrict__ b3 = net.params.data() + offB3;

  sc.ensureHidden(h1, h2);
  double *__restrict__ dA1Ptr = sc.dA1.data();
  double *__restrict__ dA2Ptr = sc.dA2.data();
  double *__restrict__ gPtr = gradOut.data();

  auto backpropCached = [&](const float *__restrict__ feat, const float *__restrict__ a1,
                            const float *__restrict__ a2, const double *dOut) {
    for (int k = 0; k < h2; ++k) {
      dA2Ptr[k] = 0.0;
    }
    for (int p = 0; p < outD; ++p) {
      const double dp = dOut[p];
      if (dp == 0.0) {
        continue;
      }
      gPtr[offB3 + static_cast<size_t>(p)] += dp;
      const size_t wRowOff = static_cast<size_t>(p) * static_cast<size_t>(h2);
      double *__restrict__ gW3 = gPtr + offW3 + wRowOff;
      const float *__restrict__ w3Row = w3 + wRowOff;
      for (int k = 0; k < h2; ++k) {
        gW3[k] += dp * static_cast<double>(a2[k]);
        dA2Ptr[k] += dp * static_cast<double>(w3Row[k]);
      }
    }
    double *__restrict__ gB2 = gPtr + offB2;
    for (int k = 0; k < h2; ++k) {
      const double dk = (a2[k] > 0.0f) ? dA2Ptr[k] : 0.0;
      dA2Ptr[k] = dk;
      gB2[k] += dk;
    }
    double *__restrict__ gB1 = gPtr + offB1;
    for (int j = 0; j < h1; ++j) {
      const float aj = a1[j];
      if (aj <= 0.0f) {
        dA1Ptr[j] = 0.0;
        continue;
      }
      const double ajD = static_cast<double>(aj);
      const size_t wRowOff = static_cast<size_t>(j) * static_cast<size_t>(h2);
      double *__restrict__ gW2 = gPtr + offW2 + wRowOff;
      const float *__restrict__ w2Row = w2 + wRowOff;
      double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
      int k = 0;
      for (; k + 3 < h2; k += 4) {
        const double d0 = dA2Ptr[k];
        const double d1 = dA2Ptr[k + 1];
        const double d2 = dA2Ptr[k + 2];
        const double d3 = dA2Ptr[k + 3];
        gW2[k] += ajD * d0;
        gW2[k + 1] += ajD * d1;
        gW2[k + 2] += ajD * d2;
        gW2[k + 3] += ajD * d3;
        s0 += static_cast<double>(w2Row[k]) * d0;
        s1 += static_cast<double>(w2Row[k + 1]) * d1;
        s2 += static_cast<double>(w2Row[k + 2]) * d2;
        s3 += static_cast<double>(w2Row[k + 3]) * d3;
      }
      double sum = (s0 + s1) + (s2 + s3);
      for (; k < h2; ++k) {
        const double dk = dA2Ptr[k];
        gW2[k] += ajD * dk;
        sum += static_cast<double>(w2Row[k]) * dk;
      }
      dA1Ptr[j] = sum;
      gB1[j] += sum;
    }
    for (int i = 0; i < inD; ++i) {
      const float xi = feat[i];
      if (xi == 0.0f) {
        continue;
      }
      const double xiD = static_cast<double>(xi);
      double *__restrict__ gW1 = gPtr + offW1 + static_cast<size_t>(i) * static_cast<size_t>(h1);
      for (int j = 0; j < h1; ++j) {
        gW1[j] += xiD * dA1Ptr[j];
      }
    }
  };

  double totalLoss = 0.0;
  float parentX[NNB_MAX_INPUT_DIM];
  const uint32_t featVer = net.featureVersion;
  const StepDiscountTable20 disc = StepDiscountTable20::make(cfg.gamma, cfg.discountMode);
  const double invT = 1.0 / std::max(1e-6, cfg.temperature);

  for (int idx = 0; idx < count; ++idx) {
    const NnbLabeledDecision20 &d = data[static_cast<size_t>(indices[idx])];
    const double sw = static_cast<double>(d.sampleWeight);
    if (!(sw > 0.0)) {
      continue;
    }

    // 1. Parent Huber value loss (1 output for Scalar, 7 outputs for Piece).
    if (d.boardInTb && cfg.valWeight > 0.0) {
      extractNnbFeatures20(d.rows.data(), featVer, parentX);
      net.computeHidden(parentX, sc.parentA1.data(), sc.parentA2.data());
      double dOut[NUM_PIECES] = {};
      const double scale = (sw * cfg.valWeight) / static_cast<double>(outD);
      for (int p = 0; p < outD; ++p) {
        const float pred =
            b3[p]
            + das::detail::dotProduct4(w3 + static_cast<size_t>(p) * static_cast<size_t>(h2),
                                       sc.parentA2.data(), h2);
        double deriv = 0.0;
        const double err =
            static_cast<double>(pred) - static_cast<double>(d.vStar[static_cast<size_t>(p)]);
        totalLoss += scale
                     * das::detail::asymmetricHuberLossAndGrad(err, cfg.huberDelta,
                                                               cfg.overestWeight, deriv);
        dOut[p] = scale * deriv;
      }
      backpropCached(parentX, sc.parentA1.data(), sc.parentA2.data(), dOut);
    }

    // 2 & 3 & 4. Candidate-child Huber + pure-terminal top-out (0.0) + Boltzmann ranking CE.
    const size_t mCnt = d.moves.size();
    const bool doRank = (d.hasRankingSignal && mCnt >= 2 && cfg.rankWeight > 0.0);
    size_t childValCount = 0;
    if (cfg.childValWeight > 0.0) {
      for (size_t m = 0; m < mCnt; ++m) {
        if (d.moves[m].superviseChildVal) {
          ++childValCount;
        }
      }
    }
    const bool doChildVal = (childValCount > 0 && cfg.childValWeight > 0.0);
    if (!doChildVal && !doRank) {
      continue;
    }

    sc.ensureCands(mCnt, h1, h2);
    // WorkerTrainScratch::ensureCands sizes candX for NN_INPUT_DIM (272); grow to inD for v3.
    const size_t needCandX = mCnt * static_cast<size_t>(inD);
    if (sc.candX.size() < needCandX) {
      sc.candX.resize(needCandX);
    }
    // For Scalar (outD == 1), child continuation is slot 0; for Piece (outD == 7, V(b, prev)),
    // placing d.curPiece lands on a child board whose previous piece IS d.curPiece.
    const int targetSlot = (outD == 1) ? 0 : static_cast<int>(d.curPiece);
    assert(targetSlot >= 0 && targetSlot < outD);
    const float *__restrict__ w3Slot =
        w3 + static_cast<size_t>(targetSlot) * static_cast<size_t>(h2);
    const float b3Slot = b3[targetSlot];

    double maxTrue = -std::numeric_limits<double>::infinity();
    double maxPred = -std::numeric_limits<double>::infinity();
    for (size_t m = 0; m < mCnt; ++m) {
      const auto &mv = d.moves[m];
      const double rewTerm = REWARD_NORM_TETRIS[mv.linesCleared];
      const double contScale = disc.f[mv.linesCleared];
      const bool needEval = (doChildVal && mv.superviseChildVal) || (doRank && contScale != 0.0);
      double uPred = 0.0;
      if (needEval) {
        float *mx = sc.candX.data() + m * static_cast<size_t>(inD);
        float *ma1 = sc.candA1.data() + m * static_cast<size_t>(h1);
        float *ma2 = sc.candA2.data() + m * static_cast<size_t>(h2);
        extractNnbFeatures20(mv.afterRows.data(), featVer, mx);
        net.computeHidden(mx, ma1, ma2);
        uPred = static_cast<double>(b3Slot + das::detail::dotProduct4(w3Slot, ma2, h2));
      }
      sc.predV[m] = uPred;
      if (doRank) {
        sc.predQ[m] = rewTerm + contScale * uPred;
        sc.trueQ[m] = mv.qStar;
        if (sc.trueQ[m] > maxTrue) {
          maxTrue = sc.trueQ[m];
        }
        if (sc.predQ[m] > maxPred) {
          maxPred = sc.predQ[m];
        }
      }
    }

    const double effRankWeight = sw * cfg.rankWeight;
    if (doRank) {
      double sumP = 0.0;
      double sumQ = 0.0;
      for (size_t m = 0; m < mCnt; ++m) {
        sc.probP[m] = std::exp((sc.trueQ[m] - maxTrue) * invT);
        sc.probQ[m] = std::exp((sc.predQ[m] - maxPred) * invT);
        sumP += sc.probP[m];
        sumQ += sc.probQ[m];
      }
      const double invSumP = 1.0 / sumP;
      const double invSumQ = 1.0 / sumQ;
      double klLoss = 0.0;
      for (size_t m = 0; m < mCnt; ++m) {
        sc.probP[m] *= invSumP;
        sc.probQ[m] *= invSumQ;
        if (sc.probP[m] > 1e-15) {
          klLoss += sc.probP[m] * std::log(sc.probP[m] / std::max(1e-15, sc.probQ[m]));
        }
      }
      totalLoss += effRankWeight * klLoss;
    }

    const double childScale =
        doChildVal ? ((sw * cfg.childValWeight) / static_cast<double>(childValCount)) : 0.0;
    for (size_t m = 0; m < mCnt; ++m) {
      const auto &mv = d.moves[m];
      const double contScale = disc.f[mv.linesCleared];
      double dLdu = 0.0;
      if (doChildVal && mv.superviseChildVal) {
        double deriv = 0.0;
        const double err = sc.predV[m] - mv.childValTarget;
        totalLoss += childScale
                     * das::detail::asymmetricHuberLossAndGrad(err, cfg.huberDelta,
                                                               cfg.overestWeight, deriv);
        dLdu += childScale * deriv;
      }
      if (doRank && contScale != 0.0) {
        dLdu += effRankWeight * (sc.probQ[m] - sc.probP[m]) * invT * contScale;
      }
      if (dLdu != 0.0) {
        double dOut[NUM_PIECES] = {};
        dOut[targetSlot] = dLdu;
        const float *mx = sc.candX.data() + m * static_cast<size_t>(inD);
        const float *ma1 = sc.candA1.data() + m * static_cast<size_t>(h1);
        const float *ma2 = sc.candA2.data() + m * static_cast<size_t>(h2);
        backpropCached(mx, ma1, ma2, dOut);
      }
    }
  }
  return totalLoss;
}

} // namespace detail

struct NnbEvalMetrics20 {
  double valMae = 0.0;
  double valRmse = 0.0;
  double top1ExactPct = 0.0;
  double meanRegret = 0.0;

  static NnbEvalMetrics20 allNan() noexcept {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {nan, nan, nan, nan};
  }
};

inline NnbEvalMetrics20 evaluateNnbDasNet(const NnbDasNet &net,
                                          const std::vector<NnbLabeledDecision20> &data,
                                          double gamma, DiscountMode discountMode,
                                          int numThreads = 1,
                                          NnCalibrationStats20 *calOut = nullptr,
                                          das::detail::PersistentWorkerPool *sharedPool = nullptr) {
  NnbEvalMetrics20 m{};
  if (!net.isLoaded() || data.empty()) {
    if (calOut != nullptr) {
      *calOut = NnCalibrationStats20::allNan();
    }
    return NnbEvalMetrics20::allNan();
  }
  const int poolThreads = (sharedPool != nullptr) ? sharedPool->numThreads() : numThreads;
  const int threads = std::max(1, std::min(poolThreads, static_cast<int>(data.size())));
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);
  const int outD = net.outDim;

  struct ThreadAcc {
    double absErr = 0.0;
    double sqErr = 0.0;
    size_t valCnt = 0;
    size_t rankCnt = 0;
    size_t top1Hits = 0;
    double regretSum = 0.0;
    bool sawNonFinite = false;
    std::vector<double> errAll;
    std::vector<double> errClean;
    std::vector<double> errMessy;
    size_t decAll = 0;
    size_t decClean = 0;
    size_t decMessy = 0;
  };
  std::vector<ThreadAcc> accs(static_cast<size_t>(threads));
  std::unique_ptr<das::detail::PersistentWorkerPool> ownedPool;
  das::detail::PersistentWorkerPool *pool = sharedPool;
  if (pool == nullptr) {
    ownedPool = std::make_unique<das::detail::PersistentWorkerPool>(threads);
    pool = ownedPool.get();
  }

  pool->run([&](int tid) {
    if (tid >= threads) {
      return;
    }
    const size_t begin = (data.size() * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
    const size_t end = (data.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
    ThreadAcc local{};
    float x[NNB_MAX_INPUT_DIM];
    float predOut[NUM_PIECES];
    const uint32_t featVer = net.featureVersion;

    for (size_t i = begin; i < end; ++i) {
      const NnbLabeledDecision20 &d = data[i];
      if (d.boardInTb) {
        extractNnbFeatures20(d.rows.data(), featVer, x);
        net.forwardFeaturesAll(x, predOut);
        bool isClean = false;
        if (calOut != nullptr) {
          const Board20 b = Board20::fromRows(d.rows.data());
          const int maxH = (b.topNonEmptyRow < BOARD_ROWS) ? (BOARD_ROWS - b.topNonEmptyRow) : 0;
          isClean = (b.numHoles == 0 && maxH <= NN_CALIBRATION_CLEAN_MAX_H);
          ++local.decAll;
          if (isClean) {
            ++local.decClean;
          } else {
            ++local.decMessy;
          }
        }
        for (int p = 0; p < outD; ++p) {
          const double err = static_cast<double>(predOut[p])
                             - static_cast<double>(d.vStar[static_cast<size_t>(p)]);
          if (!std::isfinite(err)) {
            local.sawNonFinite = true;
          }
          local.absErr += std::abs(err);
          local.sqErr += err * err;
          ++local.valCnt;
          if (calOut != nullptr) {
            local.errAll.push_back(err);
            if (isClean) {
              local.errClean.push_back(err);
            } else {
              local.errMessy.push_back(err);
            }
          }
        }
      }

      if (d.hasRankingSignal && d.moves.size() >= 2) {
        double bestTrueQ = -std::numeric_limits<double>::infinity();
        double bestPredQ = -std::numeric_limits<double>::infinity();
        size_t bestPredIdx = 0;
        for (size_t k = 0; k < d.moves.size(); ++k) {
          const auto &mv = d.moves[k];
          if (mv.qStar > bestTrueQ) {
            bestTrueQ = mv.qStar;
          }
          extractNnbFeatures20(mv.afterRows.data(), featVer, x);
          const int targetSlot = (outD == 1) ? 0 : static_cast<int>(d.curPiece);
          assert(targetSlot >= 0 && targetSlot < outD);
          const double uPred = static_cast<double>(net.forwardFeaturesSlot(x, targetSlot));
          const double pq = REWARD_NORM_TETRIS[mv.linesCleared] + disc.f[mv.linesCleared] * uPred;
          if (!std::isfinite(pq)) {
            local.sawNonFinite = true;
          }
          if (pq > bestPredQ) {
            bestPredQ = pq;
            bestPredIdx = k;
          }
        }
        ++local.rankCnt;
        const double reg = std::max(0.0, bestTrueQ - d.moves[bestPredIdx].qStar);
        local.regretSum += reg;
        if (reg <= 1e-6) {
          ++local.top1Hits;
        }
      }
    }
    accs[static_cast<size_t>(tid)] = std::move(local);
  });

  double absErr = 0.0, sqErr = 0.0, regretSum = 0.0;
  size_t valCnt = 0, rankCnt = 0, top1Hits = 0;
  bool sawNonFinite = false;
  std::vector<double> allErrs, cleanErrs, messyErrs;
  size_t decAll = 0, decClean = 0, decMessy = 0;
  for (auto &a : accs) {
    absErr += a.absErr;
    sqErr += a.sqErr;
    valCnt += a.valCnt;
    rankCnt += a.rankCnt;
    top1Hits += a.top1Hits;
    regretSum += a.regretSum;
    sawNonFinite = sawNonFinite || a.sawNonFinite;
    decAll += a.decAll;
    decClean += a.decClean;
    decMessy += a.decMessy;
    if (calOut != nullptr) {
      allErrs.insert(allErrs.end(), a.errAll.begin(), a.errAll.end());
      cleanErrs.insert(cleanErrs.end(), a.errClean.begin(), a.errClean.end());
      messyErrs.insert(messyErrs.end(), a.errMessy.begin(), a.errMessy.end());
    }
  }
  if (sawNonFinite) {
    if (calOut != nullptr) {
      *calOut = NnCalibrationStats20::allNan();
    }
    return NnbEvalMetrics20::allNan();
  }
  const double nan = std::numeric_limits<double>::quiet_NaN();
  m.valMae = (valCnt > 0) ? (absErr / static_cast<double>(valCnt)) : nan;
  m.valRmse = (valCnt > 0) ? std::sqrt(sqErr / static_cast<double>(valCnt)) : nan;
  m.top1ExactPct =
      (rankCnt > 0) ? (100.0 * static_cast<double>(top1Hits) / static_cast<double>(rankCnt)) : nan;
  m.meanRegret = (rankCnt > 0) ? (regretSum / static_cast<double>(rankCnt)) : nan;

  if (calOut != nullptr) {
    auto summarize = [](std::vector<double> &errs, size_t decs) -> NnCalibrationGroup20 {
      if (errs.empty()) {
        return NnCalibrationGroup20::allNan();
      }
      double sum = 0.0, absS = 0.0;
      size_t over = 0;
      for (double e : errs) {
        if (!std::isfinite(e)) {
          return NnCalibrationGroup20::allNan();
        }
        sum += e;
        absS += std::abs(e);
        if (e > 0.0) {
          ++over;
        }
      }
      std::sort(errs.begin(), errs.end());
      auto pct = [&](double q) -> double {
        const size_t idx =
            std::min(errs.size() - 1, static_cast<size_t>(std::floor(q * (errs.size() - 1))));
        return errs[idx];
      };
      const double dn = static_cast<double>(errs.size());
      return {decs,      errs.size(), sum / dn,  absS / dn, 100.0 * static_cast<double>(over) / dn,
              pct(0.10), pct(0.50),   pct(0.90), pct(0.95), pct(0.99)};
    };
    calOut->all = summarize(allErrs, decAll);
    calOut->clean = summarize(cleanErrs, decClean);
    calOut->messy = summarize(messyErrs, decMessy);
  }
  return m;
}

// Trains `net` via Adam. When `featureVersion == 0`, preserves an already-loaded `net`'s
// featureVersion (or initializes v2 if unloaded); an explicit v2/v3 enforces that version.
inline void trainNnbDasNet(NnbDasNet &net, const std::vector<NnbLabeledDecision20> &trainData,
                           const std::vector<NnbLabeledDecision20> &valData,
                           const NnTrainConfig20 &cfg, int outDim, RngMode rngMode,
                           uint32_t featureVersion = 0U) {
  const uint32_t targetFv = (featureVersion != 0U)
                                ? featureVersion
                                : (net.isLoaded() ? net.featureVersion : NNB_FEATURE_VERSION_V2);
  assert(isValidNnbFeatureVersion(targetFv));
  if (!net.isLoaded()
      || net.featureVersion != targetFv
      || net.h1 != cfg.h1
      || net.h2 != cfg.h2
      || net.outDim != outDim) {
    net.initRandom(cfg.h1, cfg.h2, outDim, rngMode, cfg.seed, targetFv);
  } else {
    net.rngMode = rngMode;
  }
  if (trainData.empty() || cfg.epochs <= 0) {
    return;
  }

  const size_t nParams = net.params.size();
  std::vector<double> mAdam(nParams, 0.0);
  std::vector<double> vAdam(nParams, 0.0);
  const int threads = std::max(1, cfg.numThreads);
  std::vector<std::vector<double>> threadGrads(static_cast<size_t>(threads),
                                               std::vector<double>(nParams, 0.0));
  std::vector<das::detail::WorkerTrainScratch> threadScratch(static_cast<size_t>(threads));
  std::vector<double> tLosses(static_cast<size_t>(threads), 0.0);
  das::detail::PersistentWorkerPool pool(threads);

  std::vector<int> perm(trainData.size());
  for (size_t i = 0; i < perm.size(); ++i) {
    perm[i] = static_cast<int>(i);
  }
  Rng shuffleRng(cfg.seed ^ 0xD1B54A32D192ED03ULL);

  const size_t offB1 = net.offB1();
  const size_t offW2 = net.offW2();
  const size_t offB2 = net.offB2();
  const size_t offW3 = net.offW3();
  const size_t offB3 = net.offB3();
  const int batchSize = std::max(1, cfg.batchSize);
  const int64_t batchesPerEpoch =
      (static_cast<int64_t>(trainData.size()) + batchSize - 1) / batchSize;
  const int64_t totalSteps =
      std::max<int64_t>(1, static_cast<int64_t>(cfg.epochs) * batchesPerEpoch);
  int64_t step = 0;
  constexpr double beta1 = 0.9;
  constexpr double beta2 = 0.999;
  constexpr double epsAdam = 1e-8;
  constexpr double pi = 3.14159265358979323846;

  for (int epoch = 1; epoch <= cfg.epochs; ++epoch) {
    const auto tEp = std::chrono::steady_clock::now();
    for (size_t i = perm.size(); i > 1; --i) {
      const size_t j = static_cast<size_t>(shuffleRng.nextU64() % static_cast<uint64_t>(i));
      std::swap(perm[i - 1], perm[j]);
    }

    double epochLoss = 0.0;
    for (size_t bBegin = 0; bBegin < perm.size(); bBegin += static_cast<size_t>(batchSize)) {
      const int bCount =
          static_cast<int>(std::min<size_t>(static_cast<size_t>(batchSize), perm.size() - bBegin));
      const int activeT = std::min(threads, bCount);

      pool.run([&](int tid) {
        if (tid >= activeT) {
          return;
        }
        const int sBegin = (bCount * tid) / activeT;
        const int sEnd = (bCount * (tid + 1)) / activeT;
        auto &g = threadGrads[static_cast<size_t>(tid)];
        std::fill(g.begin(), g.end(), 0.0);
        tLosses[static_cast<size_t>(tid)] = detail::computeNnbBatchSliceLossAndGrad(
            net, trainData, perm.data() + bBegin + sBegin, sEnd - sBegin, cfg, g,
            threadScratch[static_cast<size_t>(tid)]);
      });

      for (int t = 0; t < activeT; ++t) {
        epochLoss += tLosses[static_cast<size_t>(t)];
      }
      ++step;
      const double progress = static_cast<double>(step - 1) / static_cast<double>(totalSteps);
      const double lr = cfg.minLr + 0.5 * (cfg.lr - cfg.minLr) * (1.0 + std::cos(pi * progress));
      const double bc1 = 1.0 - std::pow(beta1, static_cast<double>(step));
      const double bc2 = 1.0 - std::pow(beta2, static_cast<double>(step));
      const double invBatch = 1.0 / static_cast<double>(bCount);

      pool.runSubrange(0, nParams, 4096, [&](int /*tid*/, size_t pBegin, size_t pEnd) {
        for (size_t p = pBegin; p < pEnd; ++p) {
          double gSum = 0.0;
          for (int t = 0; t < activeT; ++t) {
            gSum += threadGrads[static_cast<size_t>(t)][p];
          }
          double grad = gSum * invBatch;
          const bool isWeight =
              (p < offB1) || (p >= offW2 && p < offB2) || (p >= offW3 && p < offB3);
          if (isWeight && cfg.weightDecay > 0.0) {
            grad += cfg.weightDecay * static_cast<double>(net.params[p]);
          }
          mAdam[p] = beta1 * mAdam[p] + (1.0 - beta1) * grad;
          vAdam[p] = beta2 * vAdam[p] + (1.0 - beta2) * grad * grad;
          const double mHat = mAdam[p] / bc1;
          const double vHat = vAdam[p] / bc2;
          net.params[p] = static_cast<float>(static_cast<double>(net.params[p])
                                             - lr * mHat / (std::sqrt(vHat) + epsAdam));
        }
      });
    }

    if (cfg.verbose) {
      const double epSec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tEp).count();
      const double avgLoss = epochLoss / static_cast<double>(trainData.size());
      if (!valData.empty() && (epoch == 1 || epoch % 5 == 0 || epoch == cfg.epochs)) {
        const auto vm =
            evaluateNnbDasNet(net, valData, cfg.gamma, cfg.discountMode, threads, nullptr, &pool);
        fprintf(stderr,
                "[nnb-nn] ep=%2d/%d loss=%.5f valMAE=%.4f valRMSE=%.4f top1=%.2f%% regret=%.4f "
                "(%.2fs)\n",
                epoch, cfg.epochs, avgLoss, vm.valMae, vm.valRmse, vm.top1ExactPct, vm.meanRegret,
                epSec);
      } else {
        fprintf(stderr, "[nnb-nn] ep=%2d/%d loss=%.5f (%.2fs)\n", epoch, cfg.epochs, avgLoss,
                epSec);
      }
      fflush(stderr);
    }
  }
}

} // namespace das::nnb

#endif // DAS_TABLEBASE_NNB_NNUE_20ROW_HPP
