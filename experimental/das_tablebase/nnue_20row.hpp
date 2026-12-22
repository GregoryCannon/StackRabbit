#ifndef DAS_TABLEBASE_NNUE_20ROW_HPP
#define DAS_TABLEBASE_NNUE_20ROW_HPP

#include "core_20row.hpp"
#include "solver_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace das {

// Compact cache-resident 20-row NNUE predicting Next-Box (SRNNV001 / SRNNF001) or No-Next-Box
// (SRNNN002 / SRNNNF01) values in normalized Tetris-equivalents.
// Supports featureVersion = 2 (272 floats), featureVersion = 3 (335 floats = 272 base + 63
// dig/surface/gravity-aware reachability features), featureVersion = 4 (336 floats, FH raw-point
// theoMax), and featureVersion = 5 (339 floats = v3 + 4 mirrored left-well globals).
//
// Next-Box nets have outDim = 7 * K outputs for K in {1, 2, 3}: output o = c * K + k predicts
// V_hat(b, c, k) for piece c and starting DAS bucket k (k = K - 1 is full DAS charge).
// No-Next-Box nets have outDim = 7 outputs: output p predicts V_hat(b, prev = p).
//
// Input layout (v2: 272 floats, v3: 335 floats):
//   [  0..199] : 200 raw binary board cells (row 0..19 x col 0..9; ~75-85% zeros skipped)
//   [200..209] : 10 normalized column heights (h[c] / 20.0)
//   [210..219] : 10 normalized per-column hole counts (min(colHoles[c], 10) / 10.0)
//   [220..239] : 20 normalized row fill fractions (popcount(row[r]) / 10.0)
//   [240..268] : 29 normalized structural & DAS features (hole clustering/burial, cover-row
//                clearability, transitions, wells, right-well Tetris readiness, L19 tap reach)
//   [269..271] : 3 line-count horizon features (0.0 in stationary mode)
//   [272..334] : (v3 only) 63 digout, Swiss-cheese, surface-geometry, and exact gravity-aware
//                10 Hz ("X.....") reachability features
//
// Weight layout (SRNNV001 / SRNNF001 / SRNNN002 / SRNNNF01):
//   W1: [inDim x h1]  (skips zero cells & zero features; contiguous SIMD over h1)
//   W2: [h1 x h2]     (branchless SIMD over h2; specialized for 128x64, 192x64, and 256x64)
//   W3: [outDim x h2] (contiguous 4-lane dot product over h2; single-row eval reads 1 row)

inline constexpr char NN_FILE_MAGIC[8] = {'S', 'R', 'N', 'N', 'V', '0', '0', '1'};
// Finite-horizon line-aware Next-Box NNUE predicting normalized V(b, c, d, L) / E[V(0, full, L)]
// using the 3 horizon slots [NN_FEAT_HORIZON_OFF .. +2].
inline constexpr char NN_FH_FILE_MAGIC[8] = {'S', 'R', 'N', 'N', 'F', '0', '0', '1'};
// Finite-horizon line-aware Next-Box NNUE predicting constant-point V(b, c, d, L) / FH_POINT_UNIT
// (1.0 = 36,000 NES pts) using featureVersion = 4 (336 inputs, slot 335 = theoMax / 360000).
inline constexpr char NN_FH_RAW_FILE_MAGIC[8] = {'S', 'R', 'N', 'N', 'F', '0', '0', '2'};
// Stationary No-Next-Box NNUE predicting V(b, prev) (outDim == 7).
inline constexpr char NN_NNB_FILE_MAGIC[8] = {'S', 'R', 'N', 'N', 'N', '0', '0', '2'};
// Finite-horizon No-Next-Box NNUE predicting normalized V(b, prev, L) (outDim == 7).
inline constexpr char NN_NNB_FH_FILE_MAGIC[8] = {'S', 'R', 'N', 'N', 'N', 'F', '0', '1'};

inline constexpr uint32_t NN_FEATURE_VERSION_V2 = 2U;
inline constexpr uint32_t NN_FEATURE_VERSION_V3 = 3U;
inline constexpr uint32_t NN_FEATURE_VERSION_V4 = 4U;
inline constexpr uint32_t NN_FEATURE_VERSION_V5 = 5U;
inline constexpr uint32_t NN_FEATURE_VERSION_20 = NN_FEATURE_VERSION_V2; // Legacy v2 alias
inline constexpr int NN_FEAT_CELLS_OFF = 0;
inline constexpr int NN_FEAT_HEIGHTS_OFF = 200;
inline constexpr int NN_FEAT_COL_HOLES_OFF = 210;
inline constexpr int NN_FEAT_ROW_FILLS_OFF = 220;
inline constexpr int NN_FEAT_GLOBALS_OFF = 240;
inline constexpr int NN_FEAT_HORIZON_OFF = 269;
inline constexpr int NN_INPUT_DIM_V2 = 272;
inline constexpr int NN_INPUT_DIM_V3 = 335;
inline constexpr int NN_INPUT_DIM_V4 = 336;
inline constexpr int NN_INPUT_DIM_V5 = 339;
inline constexpr int NN_MAX_INPUT_DIM = NN_INPUT_DIM_V5;
inline constexpr int NN_BATCH_X_STRIDE = ((NN_MAX_INPUT_DIM + 15) / 16) * 16; // 64-byte aligned
inline constexpr int NN_EVAL_MAX_BATCH = 64;
inline constexpr int NN_INPUT_DIM = NN_INPUT_DIM_V2; // Legacy v2 alias

// FeatureVersion 3 appended feature offsets (indices 272..334; [0..271] identical to v2).
inline constexpr int NN_V3_HOLE_WEIGHT_OFF =
    272; // 1: rows with >=1 filled cell above true hole (/20)
inline constexpr int NN_V3_COL_BURIAL_OFF =
    273; // 10: filled cells above lowest true hole/col (/20)
inline constexpr int NN_V3_HW_ROW_MASK_OFF = 283;    // 20: binary mask of rows in holeWeight (0/1)
inline constexpr int NN_V3_TRUE_HOLES_OFF = 303;     // 1: sealed non-sky-adjacent holes ([20]/10)
inline constexpr int NN_V3_OPEN_OVERHANG_OFF = 304;  // 1: sky-adjacent tuckable overhangs ([10]/10)
inline constexpr int NN_V3_HOLE_CAP_ROWS_OFF = 305;  // 1: distinct rows capping any hole ([10]/10)
inline constexpr int NN_V3_HOLE_CAP_COUNT_OFF = 306; // 1: total ceiling-to-hole cells ([20]/10)
inline constexpr int NN_V3_DIAG_ADJ1_OFF = 307;      // 1: non-aligned lower holes |dc|==1 ([10]/10)
inline constexpr int NN_V3_DIAG_ADJ2_OFF = 308;      // 1: non-aligned lower holes |dc|==2 ([10]/10)
inline constexpr int NN_V3_COL_DIFF_OFF = 309;       // 9: signed clamp(h[c+1]-h[c], -6, 6) / 6
inline constexpr int NN_V3_COL_WELL_OFF = 318;       // 10: per-col well/dependency depth ([10]/10)
inline constexpr int NN_V3_FLAT_SPOTS_OFF = 328;     // 1: all-height adjacent flat pairs (/9)
inline constexpr int NN_V3_LEFT5_EXCESS_OFF = 329;   // 1: 10Hz left-5-tap excess ([10]/10)
inline constexpr int NN_V3_LEFT5_BLOCKED_OFF = 330;  // 1: 10Hz left-5-tap blocked indicator (0/1)
inline constexpr int NN_V3_LEFTL_EXCESS_OFF = 331;   // 1: 10Hz flat-L left excess ([10]/10)
inline constexpr int NN_V3_LEFTL_BLOCKED_OFF = 332;  // 1: 10Hz flat-L left blocked indicator (0/1)
inline constexpr int NN_V3_RIGHT4_EXCESS_OFF = 333;  // 1: 10Hz right-4-tap excess ([10]/10)
inline constexpr int NN_V3_RIGHT4_BLOCKED_OFF = 334; // 1: 10Hz right-4-tap blocked indicator (0/1)
static_assert(NN_V3_RIGHT4_BLOCKED_OFF + 1 == NN_INPUT_DIM_V3, "V3 feature layout mismatch");
// FeatureVersion 4 appended feature offset (index 335; [0..334] identical to v3).
inline constexpr int NN_V4_FH_THEO_MAX_OFF = 335; // 1: fhTheoreticalMaxScore(L, term) / 360000
static_assert(NN_V4_FH_THEO_MAX_OFF + 1 == NN_INPUT_DIM_V4, "V4 feature layout mismatch");
// FeatureVersion 5 appended feature offsets (indices 335..338; [0..334] identical to v3).
// Exact horizontal mirrors of globals g[21..24] so left-well and right-well features are symmetric.
inline constexpr int NN_V5_COL0_WELL_OFF = 335;         // 1: max(0, h[1] - h[0]) / 10
inline constexpr int NN_V5_COL0_TETRIS_READY_OFF = 336; // 1: clean col-0 Tetris-ready rows / 10
inline constexpr int NN_V5_COL0_HEIGHT_OFF = 337;       // 1: h[0] / 20
inline constexpr int NN_V5_RIGHT2_HEIGHT_OFF = 338;     // 1: (h[8] + h[9]) / 40
static_assert(NN_V5_RIGHT2_HEIGHT_OFF + 1 == NN_INPUT_DIM_V5, "V5 feature layout mismatch");

inline constexpr int NN_MAX_HIDDEN_DIM = 512;
inline constexpr int NN_MAX_OUT_DIM = NUM_PIECES * MAX_DAS_BUCKETS;
static_assert(NN_MAX_OUT_DIM == MAX_RT_VALUES_PER_BOARD, "NNUE outputs must cover one V_RT row");
// LabeledMoveCand20::outIdx sentinel: train the candidate against the net's 7-value output for
// the decision's nextPiece (TinyDasNet::legacyOutIdx). Valid for NextBox only.
inline constexpr uint8_t NN_OUT_IDX_NEXT_PIECE = 0xFFU;
inline constexpr int NN_FAST_STACK_SUM = 384; // Keeps hot stack frame < 4 KB on ARM64
inline constexpr int NN_DEFAULT_3PLY_TOPK = 6;
inline constexpr int NN_DEFAULT_3PLY_MIN_HEIGHT = 10;
inline constexpr int NN_DEFAULT_3PLY_MIN_HOLES = 2;
inline constexpr double NN_3PLY_PRESCREEN_SLACK = 1.8; // Scaled for normalized Tetris-equivalents

#if defined(_MSC_VER)
#define DAS_NN_NOINLINE __declspec(noinline)
#else
#define DAS_NN_NOINLINE __attribute__((noinline))
#endif

struct TinyNnHeader {
  char magic[8];
  uint32_t featureVersion;
  uint32_t inDim;
  uint32_t h1;
  uint32_t h2;
  uint32_t outDim;
  uint8_t rngMode;    // 0 = Uniform, 1 = Nes
  uint8_t level;      // 0 = legacy/unspecified; 18, 19, or 29 for speed-tagged nets
  uint8_t inputSpeed; // 0 = 10 Hz (legacy/default), 1 = 30 Hz
  uint8_t reserved;   // Must be 0
};
static_assert(sizeof(TinyNnHeader) == 32, "TinyNnHeader must be 32 bytes");
static_assert(offsetof(TinyNnHeader, rngMode) == 28, "TinyNnHeader::rngMode offset mismatch");
static_assert(offsetof(TinyNnHeader, level) == 29, "TinyNnHeader::level offset mismatch");
static_assert(offsetof(TinyNnHeader, inputSpeed) == 30, "TinyNnHeader::inputSpeed offset mismatch");
static_assert(offsetof(TinyNnHeader, reserved) == 31, "TinyNnHeader::reserved offset mismatch");

constexpr bool isValidNnFeatureVersion(uint32_t fv) noexcept {
  return fv == NN_FEATURE_VERSION_V2
         || fv == NN_FEATURE_VERSION_V3
         || fv == NN_FEATURE_VERSION_V4
         || fv == NN_FEATURE_VERSION_V5;
}

constexpr int nnInputDimForFeatureVersion(uint32_t fv) noexcept {
  if (fv == NN_FEATURE_VERSION_V2) {
    return NN_INPUT_DIM_V2;
  }
  if (fv == NN_FEATURE_VERSION_V3) {
    return NN_INPUT_DIM_V3;
  }
  if (fv == NN_FEATURE_VERSION_V4) {
    return NN_INPUT_DIM_V4;
  }
  if (fv == NN_FEATURE_VERSION_V5) {
    return NN_INPUT_DIM_V5;
  }
  return 0;
}

constexpr bool isValidNnSpeedLevel(uint8_t level) noexcept {
  return level == 18U || level == 19U || level == 29U;
}

constexpr bool isValidNnHeaderLevel(uint8_t level) noexcept {
  return level == 0U || isValidNnSpeedLevel(level);
}

namespace detail {

// Deterministic 4-lane IEEE-754 dot product enabling ARM NEON fmla without -ffast-math.
inline float dotProduct4(const float *__restrict__ a, const float *__restrict__ b,
                         int len) noexcept {
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  int k = 0;
  for (; k + 3 < len; k += 4) {
    acc0 += a[k + 0] * b[k + 0];
    acc1 += a[k + 1] * b[k + 1];
    acc2 += a[k + 2] * b[k + 2];
    acc3 += a[k + 3] * b[k + 3];
  }
  float sum = (acc0 + acc1) + (acc2 + acc3);
  for (; k < len; ++k) {
    sum += a[k] * b[k];
  }
  return sum;
}

inline double huberLossAndGrad(double err, double delta, double &outDeriv) noexcept {
  const double absErr = std::abs(err);
  if (absErr <= delta) {
    outDeriv = err;
    return 0.5 * err * err;
  }
  outDeriv = (err > 0.0) ? delta : -delta;
  return delta * (absErr - 0.5 * delta);
}

// Asymmetric Huber loss weighting overestimation (`err = pred - target > 0`) by `overestWeight`
// (>= 1.0). C1-smooth at err = 0; bit-identical to huberLossAndGrad when overestWeight == 1.0.
inline double asymmetricHuberLossAndGrad(double err, double delta, double overestWeight,
                                         double &outDeriv) noexcept {
  double baseDeriv = 0.0;
  const double baseLoss = huberLossAndGrad(err, delta, baseDeriv);
  if (err > 0.0 && overestWeight != 1.0) {
    outDeriv = overestWeight * baseDeriv;
    return overestWeight * baseLoss;
  }
  outDeriv = baseDeriv;
  return baseLoss;
}

// Exact 10 Hz ("X.....") and 30 Hz ("X.") accessibility surface caps from
// src/backend/piece_ranges.cpp for gravity in {GRAVITY_L18 (3), GRAVITY_L19 (2), GRAVITY_L29 (1)}.
// Signed int caps for 10 Hz L29 go negative on far-left columns where 4-5 left taps cannot clear
// column 0 even on an empty board.
inline constexpr int V3_L18_LEFT5_CAP[BOARD_WIDTH] = {10, 10, 11, 13, 15, 17, 19, 20, 20, 20};
inline constexpr int V3_L18_LEFTL_CAP[BOARD_WIDTH] = {11, 12, 12, 13, 15, 17, 19, 20, 20, 20};
inline constexpr int V3_L18_RIGHT4_CAP[BOARD_WIDTH] = {20, 20, 20, 20, 20, 18, 16, 14, 12, 12};

inline constexpr int V3_L19_LEFT5_CAP[BOARD_WIDTH] = {6, 6, 7, 10, 13, 16, 19, 20, 20, 20};
inline constexpr int V3_L19_LEFTL_CAP[BOARD_WIDTH] = {8, 9, 9, 10, 13, 16, 19, 20, 20, 20};
inline constexpr int V3_L19_RIGHT4_CAP[BOARD_WIDTH] = {20, 20, 20, 20, 20, 18, 15, 12, 9, 9};

inline constexpr int V3_L29_LEFT5_CAP[BOARD_WIDTH] = {-6, -6, -5, 1, 7, 13, 19, 20, 20, 20};
inline constexpr int V3_L29_LEFTL_CAP[BOARD_WIDTH] = {-1, 0, 0, 1, 7, 13, 19, 20, 20, 20};
inline constexpr int V3_L29_RIGHT4_CAP[BOARD_WIDTH] = {20, 20, 20, 20, 20, 18, 12, 6, 0, 0};

inline constexpr int V3_30HZ_L18_LEFT5_CAP[BOARD_WIDTH] = {16, 16, 17, 17, 18, 19, 19, 20, 20, 20};
inline constexpr int V3_30HZ_L18_LEFTL_CAP[BOARD_WIDTH] = {15, 16, 16, 17, 18, 19, 19, 20, 20, 20};
inline constexpr int V3_30HZ_L18_RIGHT4_CAP[BOARD_WIDTH] = {20, 20, 20, 20, 20, 18, 18, 17, 16, 16};

inline constexpr int V3_30HZ_L19_LEFT5_CAP[BOARD_WIDTH] = {14, 14, 15, 16, 17, 18, 19, 20, 20, 20};
inline constexpr int V3_30HZ_L19_LEFTL_CAP[BOARD_WIDTH] = {14, 15, 15, 16, 17, 18, 19, 20, 20, 20};
inline constexpr int V3_30HZ_L19_RIGHT4_CAP[BOARD_WIDTH] = {20, 20, 20, 20, 20, 18, 17, 16, 15, 15};

inline constexpr int V3_30HZ_L29_LEFT5_CAP[BOARD_WIDTH] = {10, 10, 11, 13, 15, 17, 19, 20, 20, 20};
inline constexpr int V3_30HZ_L29_LEFTL_CAP[BOARD_WIDTH] = {11, 12, 12, 13, 15, 17, 19, 20, 20, 20};
inline constexpr int V3_30HZ_L29_RIGHT4_CAP[BOARD_WIDTH] = {20, 20, 20, 20, 20, 18, 16, 14, 12, 12};

// Outlined v3 suffix extractor writing indices [272..334] so v2 callers inline
// extractNnFeatures20 with zero register-spill or stack-canary overhead.
DAS_NN_NOINLINE inline void extractV3Suffix20(const uint16_t rows[BOARD_ROWS], float *out,
                                              int gravity = GRAVITY_L19,
                                              InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  // Only [272..302] (holeWeight, perColBurial, isHoleWeightRow) are sparsely written; [303..334]
  // are unconditionally overwritten below.
  std::memset(out + NN_INPUT_DIM_V2, 0,
              sizeof(float) * static_cast<size_t>(NN_V3_TRUE_HOLES_OFF - NN_INPUT_DIM_V2));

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
        out[NN_V3_COL_BURIAL_OFF + c] = static_cast<float>(colBurial[c]) * (1.0f / 20.0f);
      }
    }
    out[NN_V3_HOLE_WEIGHT_OFF] =
        static_cast<float>(__builtin_popcount(holeWeightRowMask)) * (1.0f / 20.0f);
    while (holeWeightRowMask != 0U) {
      const int r = __builtin_ctz(holeWeightRowMask);
      holeWeightRowMask &= (holeWeightRowMask - 1U);
      out[NN_V3_HW_ROW_MASK_OFF + r] = 1.0f;
    }
  }

  out[NN_V3_TRUE_HOLES_OFF] = static_cast<float>(std::min(trueHoles, 20)) * (1.0f / 10.0f);
  out[NN_V3_OPEN_OVERHANG_OFF] = static_cast<float>(std::min(openOverhangs, 10)) * (1.0f / 10.0f);
  out[NN_V3_HOLE_CAP_ROWS_OFF] = static_cast<float>(std::min(holeCapRows, 10)) * (1.0f / 10.0f);
  out[NN_V3_HOLE_CAP_COUNT_OFF] = static_cast<float>(std::min(holeCapCount, 20)) * (1.0f / 10.0f);
  out[NN_V3_DIAG_ADJ1_OFF] = static_cast<float>(std::min(diagAdjHoles1, 10)) * (1.0f / 10.0f);
  out[NN_V3_DIAG_ADJ2_OFF] = static_cast<float>(std::min(diagAdjHoles2, 10)) * (1.0f / 10.0f);

  // Surface deltas (clamped to [-6, 6]), per-column well/dependency depths, and all-height flats.
  int flatSpotCount = 0;
  for (int c = 0; c < BOARD_WIDTH - 1; ++c) {
    const int d = heights[c + 1] - heights[c];
    out[NN_V3_COL_DIFF_OFF + c] = static_cast<float>(std::clamp(d, -6, 6)) * (1.0f / 6.0f);
    if (d == 0) {
      ++flatSpotCount;
    }
  }
  for (int c = 0; c < BOARD_WIDTH; ++c) {
    const int leftH = (c == 0) ? BOARD_ROWS : heights[c - 1];
    const int rightH = (c + 1 == BOARD_WIDTH) ? BOARD_ROWS : heights[c + 1];
    const int depth = std::max(0, std::min(leftH, rightH) - heights[c]);
    out[NN_V3_COL_WELL_OFF + c] = static_cast<float>(std::min(depth, 10)) * (1.0f / 10.0f);
  }
  out[NN_V3_FLAT_SPOTS_OFF] = static_cast<float>(flatSpotCount) * (1.0f / 9.0f);

  const int *left5Cap = V3_L19_LEFT5_CAP;
  const int *leftLCap = V3_L19_LEFTL_CAP;
  const int *right4Cap = V3_L19_RIGHT4_CAP;
  if (inputSpeed == InputSpeed::Hz30) {
    if (gravity == GRAVITY_L18) {
      left5Cap = V3_30HZ_L18_LEFT5_CAP;
      leftLCap = V3_30HZ_L18_LEFTL_CAP;
      right4Cap = V3_30HZ_L18_RIGHT4_CAP;
    } else if (gravity == GRAVITY_L29) {
      left5Cap = V3_30HZ_L29_LEFT5_CAP;
      leftLCap = V3_30HZ_L29_LEFTL_CAP;
      right4Cap = V3_30HZ_L29_RIGHT4_CAP;
    } else {
      left5Cap = V3_30HZ_L19_LEFT5_CAP;
      leftLCap = V3_30HZ_L19_LEFTL_CAP;
      right4Cap = V3_30HZ_L19_RIGHT4_CAP;
    }
  } else if (gravity == GRAVITY_L18) {
    left5Cap = V3_L18_LEFT5_CAP;
    leftLCap = V3_L18_LEFTL_CAP;
    right4Cap = V3_L18_RIGHT4_CAP;
  } else if (gravity == GRAVITY_L29) {
    left5Cap = V3_L29_LEFT5_CAP;
    leftLCap = V3_L29_LEFTL_CAP;
    right4Cap = V3_L29_RIGHT4_CAP;
  }

  int left5Excess = 0;
  int leftLExcess = 0;
  for (int c = 0; c < 7; ++c) {
    left5Excess = std::max(left5Excess, heights[c] - left5Cap[c]);
    leftLExcess = std::max(leftLExcess, heights[c] - leftLCap[c]);
  }
  int right4Excess = 0;
  for (int c = 5; c < BOARD_WIDTH; ++c) {
    right4Excess = std::max(right4Excess, heights[c] - right4Cap[c]);
  }
  out[NN_V3_LEFT5_EXCESS_OFF] = static_cast<float>(std::min(left5Excess, 10)) * (1.0f / 10.0f);
  out[NN_V3_LEFT5_BLOCKED_OFF] = (left5Excess > 0) ? 1.0f : 0.0f;
  out[NN_V3_LEFTL_EXCESS_OFF] = static_cast<float>(std::min(leftLExcess, 10)) * (1.0f / 10.0f);
  out[NN_V3_LEFTL_BLOCKED_OFF] = (leftLExcess > 0) ? 1.0f : 0.0f;
  out[NN_V3_RIGHT4_EXCESS_OFF] = static_cast<float>(std::min(right4Excess, 10)) * (1.0f / 10.0f);
  out[NN_V3_RIGHT4_BLOCKED_OFF] = (right4Excess > 0) ? 1.0f : 0.0f;
}

// Appends the 4 mirrored left-well globals at [335..338] matching g[21..24] bit-for-bit under
// horizontal reflection (col c <-> 9 - c). Recovers exact integer column heights from the already
// populated [NN_FEAT_HEIGHTS_OFF..+9] slice so only uncovered col-0 rows [0, BOARD_ROWS - h0) need
// scanning.
inline void extractV5Suffix20(const uint16_t rows[BOARD_ROWS], float *out) noexcept {
  const int h0 = static_cast<int>(out[NN_FEAT_HEIGHTS_OFF + 0] * 20.0f + 0.5f);
  const int h1 = static_cast<int>(out[NN_FEAT_HEIGHTS_OFF + 1] * 20.0f + 0.5f);
  const int h8 = static_cast<int>(out[NN_FEAT_HEIGHTS_OFF + 8] * 20.0f + 0.5f);
  const int h9 = static_cast<int>(out[NN_FEAT_HEIGHTS_OFF + 9] * 20.0f + 0.5f);

  // Clean left-well Tetris-ready rows (cols 1..9 filled, col 0 empty and uncovered).
  // Col 0 is uncovered on row r iff r < BOARD_ROWS - h0.
  int col0TetrisReady = 0;
  const int col0TopRow = BOARD_ROWS - h0;
  for (int r = 0; r < col0TopRow; ++r) {
    if ((static_cast<uint32_t>(rows[r]) & FULL_ROW_MASK) == 0x1FFU) {
      ++col0TetrisReady;
    }
  }

  const int col0WellDepth = std::max(0, h1 - h0);
  out[NN_V5_COL0_WELL_OFF] = static_cast<float>(col0WellDepth) * (1.0f / 10.0f);
  out[NN_V5_COL0_TETRIS_READY_OFF] = static_cast<float>(col0TetrisReady) * (1.0f / 10.0f);
  out[NN_V5_COL0_HEIGHT_OFF] = static_cast<float>(h0) * (1.0f / 20.0f);
  out[NN_V5_RIGHT2_HEIGHT_OFF] = static_cast<float>(h8 + h9) * (1.0f / 40.0f);
}

} // namespace detail

// Valid output widths for Next-Box nets: 7 or 7 * K for a valid DAS bucket count K.
constexpr bool isValidNnOutDim(int outDim) noexcept {
  return outDim == NUM_PIECES
         || (outDim > 0 && outDim % NUM_PIECES == 0 && isValidDasBucketCount(outDim / NUM_PIECES));
}

// Mode-aware output width check: No-Next-Box strictly requires outDim == 7 (V(b, prev)).
constexpr bool isValidNnOutDimForMode(int outDim, PlayMode playMode) noexcept {
  return (playMode == PlayMode::NoNextBox) ? (outDim == NUM_PIECES) : isValidNnOutDim(outDim);
}

inline bool anyPieceHasLegalMove(const uint16_t rows[BOARD_ROWS], int gravity,
                                 InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  if (((rows[0] | rows[1] | rows[2]) & FULL_ROW_MASK) == 0U) {
    return true;
  }
  const Board20 b = Board20::fromRows(rows);
  for (int p = 0; p < NUM_PIECES; ++p) {
    if (hasAnyLegalMove(b, p, gravity, inputSpeed)) {
      return true;
    }
  }
  return false;
}

inline bool anyPieceHasLegalMove10Hz(const uint16_t rows[BOARD_ROWS], int gravity) noexcept {
  return anyPieceHasLegalMove(rows, gravity, InputSpeed::Hz10);
}

// Extracts 272 normalized floats from any 20x10 row bitmask array (works both inside and outside
// the K16 key domain). Optional horizon supplies line-count features when non-null (slots 0..2).
inline void extractNnFeatures20(const uint16_t rows[BOARD_ROWS], float out[NN_INPUT_DIM_V2],
                                const float *horizon = nullptr,
                                InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  // Zero output once so empty top rows skip cell writes completely.
  std::memset(out, 0, sizeof(float) * NN_INPUT_DIM_V2);

  int heights[BOARD_WIDTH] = {};
  int colHoles[BOARD_WIDTH] = {};
  int coveredPerCol[BOARD_WIDTH] = {};
  int filledAboveCol[BOARD_WIDTH] = {};
  int buriedDepth2Plus = 0;
  int totalCells = 0;
  int rowTransitions = 0;
  int colTransitions = 0;
  int holeRows = 0;
  int highestHoleRow = -1; // smallest row index (closest to top) containing a hole
  int lowestHoleRow = -1;  // largest row index (closest to bottom) containing a hole
  int totalHoles = 0;
  int tuckableHoles = 0;
  int tetrisReadyRows = 0;
  uint32_t covered = 0U;

  uint32_t prevRow = 0U;
  for (int r = 0; r < BOARD_ROWS; ++r) {
    const uint32_t row = static_cast<uint32_t>(rows[r]) & FULL_ROW_MASK;
    if (r > 0) {
      colTransitions += __builtin_popcount(prevRow ^ row);
    } else {
      colTransitions += __builtin_popcount(row); // transition from empty ceiling
    }
    prevRow = row;

    if (row == 0U && covered == 0U) {
      // Completely empty top row above the stack: 2 wall transitions (left+right) only.
      rowTransitions += 2;
      continue;
    }

    const int cnt = __builtin_popcount(row);
    totalCells += cnt;
    out[NN_FEAT_ROW_FILLS_OFF + r] = static_cast<float>(cnt) * 0.1f;

    // Horizontal transitions treating side walls (bits 0 and 11) as filled.
    const uint32_t padded = (row << 1) | 1U | (1U << 11);
    rowTransitions += __builtin_popcount((padded ^ (padded >> 1)) & 0x7FFU);

    const uint32_t newTop = row & ~covered;
    if (newTop) {
      uint32_t nt = newTop << 22;
      while (nt) {
        const int col = __builtin_clz(nt);
        nt ^= (0x80000000U >> col);
        heights[col] = BOARD_ROWS - r;
      }
    }

    const uint32_t holes = (~row) & covered;
    if (holes) {
      holeRows++;
      if (highestHoleRow < 0)
        highestHoleRow = r;
      lowestHoleRow = r;

      uint32_t hMask = holes << 22;
      while (hMask) {
        const int c = __builtin_clz(hMask);
        hMask ^= (0x80000000U >> c);
        totalHoles++;
        colHoles[c]++;
        coveredPerCol[c] = filledAboveCol[c];
        if (filledAboveCol[c] >= 2) {
          buriedDepth2Plus++;
        }
        // Quick overhang/tuckable check (adjacent horizontal corridor of width >= 2 open).
        if ((c >= 2 && ((row >> (9 - c)) & 0x7U) == 0)
            || (c <= 7 && ((row >> (7 - c)) & 0x7U) == 0)) {
          tuckableHoles++;
        }
      }
    }

    // Fused single bit-scan: write raw binary cells and track filled cells above future holes.
    if (row != 0U) {
      float *cellOut = out + NN_FEAT_CELLS_OFF + r * BOARD_WIDTH;
      uint32_t rb = row << 22;
      while (rb) {
        const int c = __builtin_clz(rb);
        rb ^= (0x80000000U >> c);
        cellOut[c] = 1.0f;
        filledAboveCol[c]++;
      }
    }

    // Clean right-well Tetris-ready row (cols 0..8 filled, col 9 empty, col 9 uncovered).
    if (row == 0x3FEU && (covered & 1U) == 0U) {
      tetrisReadyRows++;
    }
    covered |= row;
  }
  // Floor transitions below row 19 (floor is solid 0x3FF).
  colTransitions += __builtin_popcount((~prevRow) & FULL_ROW_MASK);

  int sumH = 0;
  int sumHSq = 0;
  int maxH = 0;
  int holeCols = 0;
  int coveredMinoCount = 0;
  int evenSum = 0;
  int oddSum = 0;
  int bumpiness = 0;
  int safeFlatPairs = 0;
  int wellCount = 0;
  int maxWellDepth = 0;
  int wellDepthSq = 0;

  // Level 19 approximate tap-reach height caps for left/right columns (10 Hz vs. 30 Hz).
  static constexpr int L19_LEFT_CAP_10HZ[5] = {5, 5, 8, 11, 14};
  static constexpr int L19_RIGHT_CAP_10HZ[4] = {14, 11, 8, 8}; // cols 6, 7, 8, 9
  static constexpr int L19_LEFT_CAP_30HZ[5] = {14, 14, 15, 16, 17};
  static constexpr int L19_RIGHT_CAP_30HZ[4] = {17, 16, 15, 15}; // cols 6, 7, 8, 9
  const int *l19LeftCap = (inputSpeed == InputSpeed::Hz30) ? L19_LEFT_CAP_30HZ : L19_LEFT_CAP_10HZ;
  const int *l19RightCap =
      (inputSpeed == InputSpeed::Hz30) ? L19_RIGHT_CAP_30HZ : L19_RIGHT_CAP_10HZ;
  int inaccLeft = 0;
  int inaccRight = 0;

  for (int c = 0; c < BOARD_WIDTH; ++c) {
    const int h = heights[c];
    out[NN_FEAT_HEIGHTS_OFF + c] = static_cast<float>(h) * (1.0f / 20.0f);
    out[NN_FEAT_COL_HOLES_OFF + c] = static_cast<float>(std::min(colHoles[c], 10)) * (1.0f / 10.0f);

    sumH += h;
    sumHSq += h * h;
    if (h > maxH)
      maxH = h;
    if (colHoles[c] > 0)
      holeCols++;
    coveredMinoCount += coveredPerCol[c];
    if ((c & 1) == 0) {
      evenSum += h;
    } else {
      oddSum += h;
    }

    if (c < 5) {
      inaccLeft = std::max(inaccLeft, h - l19LeftCap[c]);
    }
    if (c >= 6) {
      inaccRight = std::max(inaccRight, h - l19RightCap[c - 6]);
    }

    if (c + 1 < BOARD_WIDTH) {
      const int nh = heights[c + 1];
      bumpiness += std::abs(h - nh);
      if (h == nh && h <= 10) {
        safeFlatPairs++;
      }
    }
    const int leftH = (c == 0) ? BOARD_ROWS : heights[c - 1];
    const int rightH = (c + 1 == BOARD_WIDTH) ? BOARD_ROWS : heights[c + 1];
    const int depth = std::min(leftH, rightH) - h;
    if (depth >= 2) {
      wellCount++;
      wellDepthSq += depth * depth;
      if (depth > maxWellDepth)
        maxWellDepth = depth;
    }
  }

  const int col9WellDepth = std::max(0, heights[8] - heights[9]);
  int coverRowMissing = 0;
  if (highestHoleRow > 0) {
    coverRowMissing =
        BOARD_WIDTH
        - __builtin_popcount(static_cast<uint32_t>(rows[highestHoleRow - 1]) & FULL_ROW_MASK);
  }
  const int sealedHoles = totalHoles - tuckableHoles;
  const int highestHoleHeight = (highestHoleRow >= 0) ? (BOARD_ROWS - highestHoleRow) : 0;
  const int lowestHoleHeight = (lowestHoleRow >= 0) ? (BOARD_ROWS - lowestHoleRow) : 0;

  float *g = out + NN_FEAT_GLOBALS_OFF;
  g[0] = static_cast<float>(std::min(totalHoles, 20)) * (1.0f / 10.0f);
  g[1] = static_cast<float>(std::min(sealedHoles, 20)) * (1.0f / 10.0f);
  g[2] = static_cast<float>(std::min(tuckableHoles, 10)) * (1.0f / 10.0f);
  g[3] = (totalHoles > 0) ? 1.0f : 0.0f;
  g[4] = static_cast<float>(holeCols) * (1.0f / 10.0f);
  g[5] = static_cast<float>(holeRows) * (1.0f / 10.0f);
  g[6] = static_cast<float>(std::min(coveredMinoCount, 40)) * (1.0f / 20.0f);
  g[7] = static_cast<float>(std::min(buriedDepth2Plus, 20)) * (1.0f / 10.0f);
  g[8] = static_cast<float>(coverRowMissing) * (1.0f / 10.0f);
  g[9] = static_cast<float>(highestHoleHeight) * (1.0f / 20.0f);
  g[10] = static_cast<float>(lowestHoleHeight) * (1.0f / 20.0f);
  g[11] = static_cast<float>(totalCells) * (1.0f / 200.0f);
  g[12] = static_cast<float>(sumH) * (1.0f / 200.0f); // avgHeight / 20
  g[13] = static_cast<float>(maxH) * (1.0f / 20.0f);
  g[14] = static_cast<float>(sumHSq) * (1.0f / 2000.0f);
  g[15] = static_cast<float>(bumpiness) * (1.0f / 40.0f);
  g[16] = static_cast<float>(rowTransitions) * (1.0f / 100.0f);
  g[17] = static_cast<float>(colTransitions) * (1.0f / 100.0f);
  g[18] = static_cast<float>(wellCount) * (1.0f / 5.0f);
  g[19] = static_cast<float>(maxWellDepth) * (1.0f / 10.0f);
  g[20] = static_cast<float>(std::min(wellDepthSq, 200)) * (1.0f / 100.0f);
  g[21] = static_cast<float>(col9WellDepth) * (1.0f / 10.0f);
  g[22] = static_cast<float>(tetrisReadyRows) * (1.0f / 10.0f);
  g[23] = static_cast<float>(heights[9]) * (1.0f / 20.0f);
  g[24] = static_cast<float>(heights[0] + heights[1]) * (1.0f / 40.0f);
  g[25] = static_cast<float>(inaccLeft) * (1.0f / 10.0f);
  g[26] = static_cast<float>(inaccRight) * (1.0f / 10.0f);
  g[27] = static_cast<float>(std::abs(evenSum - oddSum)) * (1.0f / 20.0f);
  g[28] = static_cast<float>(safeFlatPairs) * (1.0f / 9.0f);

  if (horizon != nullptr) {
    out[NN_FEAT_HORIZON_OFF + 0] = horizon[0];
    out[NN_FEAT_HORIZON_OFF + 1] = horizon[1];
    out[NN_FEAT_HORIZON_OFF + 2] = horizon[2];
  }
}

// Extracts 272 (v2), 335 (v3), 336 (v4), or 339 (v5) normalized floats from any 20x10 row bitmask
// array. Caller must provide `out` with capacity >= nnInputDimForFeatureVersion(featureVersion).
// V3 preserves [0..271] bit-identically to v2 and appends 63 digout, surface-geometry, and
// gravity-aware reachability features. V4 appends slot 335 = horizon[3] (fhTheoreticalMaxScore /
// 360000, or 0.0 when stationary). V5 appends [335..338] mirroring right-well globals g[21..24].
inline void extractNnFeatures20(const uint16_t rows[BOARD_ROWS], uint32_t featureVersion,
                                float *out, int gravity = GRAVITY_L19,
                                const float horizon[NN_HORIZON_DIM] = nullptr,
                                InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  assert(isValidNnFeatureVersion(featureVersion));
  extractNnFeatures20(rows, out, horizon, inputSpeed);
  if (featureVersion < NN_FEATURE_VERSION_V3) {
    return;
  }
  detail::extractV3Suffix20(rows, out, gravity, inputSpeed);
  if (featureVersion == NN_FEATURE_VERSION_V4) {
    out[NN_V4_FH_THEO_MAX_OFF] = (horizon != nullptr) ? horizon[3] : 0.0f;
  } else if (featureVersion == NN_FEATURE_VERSION_V5) {
    detail::extractV5Suffix20(rows, out);
  }
}

class TinyDasNet {
public:
  PlayMode playMode = PlayMode::NextBox;
  uint32_t featureVersion = NN_FEATURE_VERSION_V2;
  uint8_t trainedLevel = 0U; // 0 = legacy/unspecified; 18, 19, or 29
  InputSpeed inputSpeed = InputSpeed::Hz10;
  int inDim = NN_INPUT_DIM_V2;
  int h1 = 0;
  int h2 = 0;
  int outDim = NUM_PIECES;
  RngMode rngMode = RngMode::Nes;
  bool isHorizonNormalized = false; // True for SRNNF001 / SRNNNF01 (V / E(L))
  bool isFhRawPoints = false;       // True for SRNNF002 (V / FH_POINT_UNIT)
  bool pieceAgnosticRead = false;   // Experiment: read the π-mean of all 7 NNB outputs
                                    // instead of the just-placed slot (piece-agnostic value)
  std::vector<float> params;

  bool isFiniteHorizon() const noexcept { return isHorizonNormalized || isFhRawPoints; }

  const char *formatMagicTag() const noexcept {
    if (playMode == PlayMode::NoNextBox) {
      return isHorizonNormalized ? "SRNNNF01" : "SRNNN002";
    }
    if (isFhRawPoints) {
      return "SRNNF002";
    }
    return isHorizonNormalized ? "SRNNF001" : "SRNNV001";
  }

  static size_t totalParams(int inD, int hid1, int hid2, int outD = NUM_PIECES) noexcept {
    return static_cast<size_t>(inD) * static_cast<size_t>(hid1)
           + static_cast<size_t>(hid1)
           + static_cast<size_t>(hid1) * static_cast<size_t>(hid2)
           + static_cast<size_t>(hid2)
           + static_cast<size_t>(outD) * static_cast<size_t>(hid2)
           + static_cast<size_t>(outD);
  }

  bool isLoaded() const noexcept {
    return !params.empty()
           && h1 > 0
           && h1 <= NN_MAX_HIDDEN_DIM
           && h2 > 0
           && h2 <= NN_MAX_HIDDEN_DIM
           && isValidNnFeatureVersion(featureVersion)
           && inDim == nnInputDimForFeatureVersion(featureVersion)
           && isValidNnHeaderLevel(trainedLevel)
           && isValidNnOutDimForMode(outDim, playMode)
           && !(isHorizonNormalized && isFhRawPoints)
           && (!isFhRawPoints
               || (playMode == PlayMode::NextBox
                   && featureVersion == NN_FEATURE_VERSION_V4
                   && isValidNnSpeedLevel(trainedLevel)))
           && params.size() == totalParams(inDim, h1, h2, outDim);
  }

  // Gravity matching `trainedLevel` for v3 reachability caps (legacy trainedLevel == 0 maps to
  // L19).
  int v3Gravity() const noexcept {
    return (trainedLevel == 18U) ? GRAVITY_L18
                                 : ((trainedLevel == 29U) ? GRAVITY_L29 : GRAVITY_L19);
  }

  // Number of DAS buckets K per piece (1 for 7-output nets).
  int numDasBuckets() const noexcept { return outDim / NUM_PIECES; }

  // Output row behind the 7-value APIs for `piece`: its highest (full-DAS) bucket.
  int legacyOutIdx(int piece) const noexcept {
    const int k = numDasBuckets();
    return piece * k + (k - 1);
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

  void initRandom(int hid1, int hid2, RngMode mode, uint64_t seed, int outD = NUM_PIECES,
                  bool horizonNormalized = false, uint32_t featVer = NN_FEATURE_VERSION_V2,
                  PlayMode pMode = PlayMode::NextBox, uint8_t level = 0U, bool fhRawPoints = false,
                  InputSpeed inputSpeedArg = InputSpeed::Hz10) {
    assert(hid1 > 0 && hid1 <= NN_MAX_HIDDEN_DIM);
    assert(hid2 > 0 && hid2 <= NN_MAX_HIDDEN_DIM);
    assert(isValidNnFeatureVersion(featVer));
    assert(isValidNnHeaderLevel(level));
    assert(isValidNnOutDimForMode(outD, pMode));
    assert(!(horizonNormalized && fhRawPoints));
    assert(!fhRawPoints
           || (pMode == PlayMode::NextBox
               && featVer == NN_FEATURE_VERSION_V4
               && isValidNnSpeedLevel(level)));
    playMode = pMode;
    featureVersion = featVer;
    trainedLevel = level;
    inputSpeed = inputSpeedArg;
    inDim = nnInputDimForFeatureVersion(featVer);
    h1 = hid1;
    h2 = hid2;
    outDim = outD;
    rngMode = mode;
    isHorizonNormalized = horizonNormalized;
    isFhRawPoints = fhRawPoints;
    params.assign(totalParams(inDim, h1, h2, outDim), 0.0f);

    Rng rng(seed);
    auto initBlock = [&](size_t off, size_t count, double scale) {
      for (size_t i = 0; i < count; ++i) {
        // Uniform [-scale, +scale] He-scaled initialization.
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
  // When `targetLevel != 0`, stamps `trainedLevel = targetLevel` (rejecting cross-level relabeling
  // if this net is already tagged with a different non-zero level).
  TinyDasNet expandV2ToV3(uint8_t targetLevel = 0U) const {
    TinyDasNet out;
    if (!isLoaded()
        || featureVersion != NN_FEATURE_VERSION_V2
        || !isValidNnHeaderLevel(targetLevel)
        || (targetLevel != 0U && trainedLevel != 0U && trainedLevel != targetLevel)) {
      return out;
    }
    out.playMode = playMode;
    out.featureVersion = NN_FEATURE_VERSION_V3;
    out.trainedLevel = (targetLevel != 0U) ? targetLevel : trainedLevel;
    out.inputSpeed = inputSpeed;
    out.inDim = NN_INPUT_DIM_V3;
    out.h1 = h1;
    out.h2 = h2;
    out.outDim = outDim;
    out.rngMode = rngMode;
    out.isHorizonNormalized = isHorizonNormalized;
    out.isFhRawPoints = false;
    out.params.assign(totalParams(out.inDim, out.h1, out.h2, out.outDim), 0.0f);
    const size_t w1OldCount = static_cast<size_t>(inDim) * static_cast<size_t>(h1);
    std::memcpy(out.params.data() + out.offW1(), params.data() + offW1(),
                w1OldCount * sizeof(float));
    const size_t tailCount = params.size() - offB1();
    std::memcpy(out.params.data() + out.offB1(), params.data() + offB1(),
                tailCount * sizeof(float));
    return out;
  }

  // Multi-bucket copy of a Next-Box 7-output net: hidden layers are shared and each piece's output
  // row is replicated across all `numBuckets` DAS buckets, so every bucket predicts the source
  // value. Returns an unloaded net unless this net is a loaded Next-Box 7-output net and
  // `numBuckets` is valid.
  TinyDasNet expandedToBuckets(int numBuckets) const {
    TinyDasNet out;
    if (!isLoaded()
        || playMode != PlayMode::NextBox
        || outDim != NUM_PIECES
        || !isValidDasBucketCount(numBuckets)) {
      return out;
    }
    out.playMode = playMode;
    out.featureVersion = featureVersion;
    out.trainedLevel = trainedLevel;
    out.inputSpeed = inputSpeed;
    out.inDim = inDim;
    out.h1 = h1;
    out.h2 = h2;
    out.outDim = NUM_PIECES * numBuckets;
    out.rngMode = rngMode;
    out.isHorizonNormalized = isHorizonNormalized;
    out.isFhRawPoints = isFhRawPoints;
    out.params.assign(totalParams(out.inDim, out.h1, out.h2, out.outDim), 0.0f);
    // W1, b1, W2, b2 share offsets; only the output layer is widened.
    std::copy(params.begin(), params.begin() + static_cast<std::ptrdiff_t>(offW3()),
              out.params.begin());
    const size_t rowLen = static_cast<size_t>(h2);
    for (int c = 0; c < NUM_PIECES; ++c) {
      const float *srcRow = params.data() + offW3() + static_cast<size_t>(c) * rowLen;
      for (int k = 0; k < numBuckets; ++k) {
        const size_t o = static_cast<size_t>(rtValueIndex(c, k, numBuckets));
        std::copy(srcRow, srcRow + rowLen,
                  out.params.begin() + static_cast<std::ptrdiff_t>(out.offW3() + o * rowLen));
        out.params[out.offB3() + o] = params[offB3() + static_cast<size_t>(c)];
      }
    }
    return out;
  }

  // Returns a copy with Layer-3 weights and biases scaled by `scale`, overriding
  // `isHorizonNormalized` (used to warm-start a normalized SRNNF001 net from a stationary
  // checkpoint). Rejects SRNNF002 nets (use the 1-arg overload to scale SRNNF002 in place).
  // Returns an unloaded net if any scaled parameter overflows to non-finite.
  TinyDasNet scaledOutputCopy(float scale, bool horizonNormalized) const {
    TinyDasNet out;
    if (!isLoaded() || isFhRawPoints || !std::isfinite(scale) || !(scale > 0.0f)) {
      return out;
    }
    out = *this;
    out.isHorizonNormalized = horizonNormalized;
    out.isFhRawPoints = false;
    for (size_t i = out.offW3(); i < out.params.size(); ++i) {
      const float scaled = out.params[i] * scale;
      if (!std::isfinite(scaled)) {
        return TinyDasNet{};
      }
      out.params[i] = scaled;
    }
    return out;
  }

  // Returns a copy with Layer-3 weights and biases scaled by `scale`, preserving
  // `isHorizonNormalized`, `isFhRawPoints`, `playMode`, `featureVersion`, and `trainedLevel`.
  TinyDasNet scaledOutputCopy(float scale) const {
    TinyDasNet out;
    if (!isLoaded() || !std::isfinite(scale) || !(scale > 0.0f)) {
      return out;
    }
    out = *this;
    for (size_t i = out.offW3(); i < out.params.size(); ++i) {
      const float scaled = out.params[i] * scale;
      if (!std::isfinite(scaled)) {
        return TinyDasNet{};
      }
      out.params[i] = scaled;
    }
    return out;
  }

  // Extracts `inDim` features matching this net's `featureVersion`, `v3Gravity()`, and
  // `inputSpeed`.
  void extractInputFeatures(const uint16_t rows[BOARD_ROWS], float *x,
                            const float horizon[NN_HORIZON_DIM] = nullptr) const noexcept {
    extractNnFeatures20(rows, featureVersion, x, v3Gravity(), horizon, inputSpeed);
  }

  // Public hidden-layer forward pass shared by inference and training.
  // Caller must provide `x` with at least `inDim` floats matching `featureVersion`.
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
      const float v = a1[j];
      a1[j] = (v > 0.0f) ? v : 0.0f;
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
      const float v = a2[k];
      a2[k] = (v > 0.0f) ? v : 0.0f;
    }
  }

  // 7-value forward pass (one value per piece, full-DAS bucket) from a pre-extracted feature
  // vector (`x` must have >= `inDim` floats).
  void forwardFeatures(const float *x, float out[NUM_PIECES]) const noexcept {
    const int k = numDasBuckets();
    forwardRows(x, out, k - 1, k, NUM_PIECES);
  }

  // Full forward pass writing all `outDim` outputs (`out` must hold >= `outDim` floats).
  void forwardFeaturesAll(const float *x, float *out) const noexcept {
    forwardRows(x, out, 0, 1, outDim);
  }

  // Forward pass writing only the 7 piece outputs for a single DAS `bucket` (broadcasts 7-output
  // nets identically to `evalBucket`).
  void forwardFeaturesBucket(const float *x, int bucket, int numBuckets,
                             float out[NUM_PIECES]) const noexcept {
    if (!isLoaded() || numBuckets <= 0) {
      for (int p = 0; p < NUM_PIECES; ++p) {
        out[p] = 0.0f;
      }
      return;
    }
    if (outDim == NUM_PIECES) {
      forwardRows(x, out, 0, 1, NUM_PIECES);
      return;
    }
    const int k = std::clamp(bucket, 0, numDasBuckets() - 1);
    forwardRows(x, out, k, numDasBuckets(), NUM_PIECES);
  }

  float forwardFeaturesPiece(const float *x, int pieceIdx) const noexcept {
    assert(pieceIdx >= 0 && pieceIdx < NUM_PIECES);
    return forwardFeaturesOutput(x, legacyOutIdx(pieceIdx));
  }

  // Single output row `outIdx` in [0, outDim).
  float forwardFeaturesOutput(const float *x, int outIdx) const noexcept {
    assert(isLoaded() && outIdx >= 0 && outIdx < outDim);
    if (h1 + h2 <= NN_FAST_STACK_SUM) {
      alignas(16) float buf[NN_FAST_STACK_SUM];
      return forwardOutputWithBuf(x, buf, buf + h1, outIdx);
    }
    return forwardOutputLarge(x, outIdx);
  }

  // --- Mode-agnostic evaluation ---

  // Writes all `outDim` outputs (used by unified training/eval).
  void evalAllOutputs(const uint16_t rows[BOARD_ROWS], float out[NN_MAX_OUT_DIM],
                      const float horizon[NN_HORIZON_DIM] = nullptr) const noexcept {
    if (!isLoaded()) {
      for (int o = 0; o < NN_MAX_OUT_DIM; ++o) {
        out[o] = 0.0f;
      }
      return;
    }
    float x[NN_MAX_INPUT_DIM];
    extractInputFeatures(rows, x, horizon);
    forwardFeaturesAll(x, out);
  }

  // Evaluates `numHorizons` (>= 1) distinct horizon vectors from pre-extracted zero-horizon board
  // features `x` (where slots [269..271] and v4 slot 335 are 0.0f). Writes `numHorizons * outDim`
  // floats into `outRows` (horizon `h` at `outRows + h * outDim`).
  void evalMultiHorizonFromFeatures(const float *__restrict__ x,
                                    const float horizons[][NN_HORIZON_DIM], int numHorizons,
                                    float *__restrict__ outRows) const noexcept {
    if (numHorizons <= 0) {
      return;
    }
    assert(x != nullptr && horizons != nullptr && outRows != nullptr);
    if (!isLoaded()) {
      const size_t n = static_cast<size_t>(numHorizons) * static_cast<size_t>(std::max(0, outDim));
      for (size_t i = 0; i < n; ++i) {
        outRows[i] = 0.0f;
      }
      return;
    }
    assert(inDim >= NN_FEAT_HORIZON_OFF + 3);
    assert(x[NN_FEAT_HORIZON_OFF + 0] == 0.0f
           && x[NN_FEAT_HORIZON_OFF + 1] == 0.0f
           && x[NN_FEAT_HORIZON_OFF + 2] == 0.0f);
    assert(featureVersion != NN_FEATURE_VERSION_V4 || x[NN_V4_FH_THEO_MAX_OFF] == 0.0f);
    if (h1 == 128 && h2 == 64) {
      evalMultiHorizonImpl<128, 64>(x, horizons, numHorizons, outRows);
      return;
    }
    if (h1 == 192 && h2 == 64) {
      evalMultiHorizonImpl<192, 64>(x, horizons, numHorizons, outRows);
      return;
    }
    if (h1 == 256 && h2 == 64) {
      evalMultiHorizonImpl<256, 64>(x, horizons, numHorizons, outRows);
      return;
    }
    evalMultiHorizonGeneric(x, horizons, numHorizons, outRows);
  }

  // Evaluates `numBoards` (>= 1) pre-extracted zero-horizon board feature rows across
  // `numHorizons` (>= 1) horizons in L1d-resident 16-board register-blocked tiles, preserving
  // bit-identical float accumulation order against `evalMultiHorizonFromFeatures` (`numBoards==1`).
  // Board `b`'s features start at `xBatch + b * xStride` (`xStride >= inDim`).
  // Writes `(b * numHorizons + m) * outDim` into `outRows`.
  void evalBatchMultiHorizonFromFeatures(const float *__restrict__ xBatch, int numBoards,
                                         int xStride, const float horizons[][NN_HORIZON_DIM],
                                         int numHorizons,
                                         float *__restrict__ outRows) const noexcept {
    if (numBoards <= 0 || numHorizons <= 0) {
      return;
    }
    assert(xBatch != nullptr && horizons != nullptr && outRows != nullptr);
    if (!isLoaded()) {
      const size_t n = static_cast<size_t>(numBoards)
                       * static_cast<size_t>(numHorizons)
                       * static_cast<size_t>(std::max(0, outDim));
      for (size_t i = 0; i < n; ++i) {
        outRows[i] = 0.0f;
      }
      return;
    }
    assert(xStride >= inDim && inDim >= NN_FEAT_HORIZON_OFF + 3);
#ifndef NDEBUG
    for (int b = 0; b < numBoards; ++b) {
      const float *xb = xBatch + static_cast<size_t>(b) * static_cast<size_t>(xStride);
      assert(xb[NN_FEAT_HORIZON_OFF + 0] == 0.0f
             && xb[NN_FEAT_HORIZON_OFF + 1] == 0.0f
             && xb[NN_FEAT_HORIZON_OFF + 2] == 0.0f);
      assert(featureVersion != NN_FEATURE_VERSION_V4 || xb[NN_V4_FH_THEO_MAX_OFF] == 0.0f);
    }
#endif
    const bool w2AllFinite = isW2AllFinite();

    const size_t boardOutStride = static_cast<size_t>(numHorizons) * static_cast<size_t>(outDim);
    constexpr int kTileBoards = 16;
    if (h1 == 128 && h2 == 64) {
      for (int base = 0; base < numBoards; base += kTileBoards) {
        const int cnt = std::min(kTileBoards, numBoards - base);
        evalBatchMultiHorizonImpl<128, 64>(
            xBatch + static_cast<size_t>(base) * static_cast<size_t>(xStride), cnt, xStride,
            horizons, numHorizons, w2AllFinite,
            outRows + static_cast<size_t>(base) * boardOutStride);
      }
      return;
    }
    if (h1 == 192 && h2 == 64) {
      for (int base = 0; base < numBoards; base += kTileBoards) {
        const int cnt = std::min(kTileBoards, numBoards - base);
        evalBatchMultiHorizonImpl<192, 64>(
            xBatch + static_cast<size_t>(base) * static_cast<size_t>(xStride), cnt, xStride,
            horizons, numHorizons, w2AllFinite,
            outRows + static_cast<size_t>(base) * boardOutStride);
      }
      return;
    }
    if (h1 == 256 && h2 == 64) {
      for (int base = 0; base < numBoards; base += kTileBoards) {
        const int cnt = std::min(kTileBoards, numBoards - base);
        evalBatchMultiHorizonImpl<256, 64>(
            xBatch + static_cast<size_t>(base) * static_cast<size_t>(xStride), cnt, xStride,
            horizons, numHorizons, w2AllFinite,
            outRows + static_cast<size_t>(base) * boardOutStride);
      }
      return;
    }
    for (int b = 0; b < numBoards; ++b) {
      evalMultiHorizonGeneric(xBatch + static_cast<size_t>(b) * static_cast<size_t>(xStride),
                              horizons, numHorizons,
                              outRows + static_cast<size_t>(b) * boardOutStride);
    }
  }

  // Evaluates `numHorizons` (>= 1) distinct horizon vectors for one board while extracting board
  // features and accumulating the board-dependent Layer-1 pre-activation once.
  void evalMultiHorizonAll(const uint16_t rows[BOARD_ROWS], const float horizons[][NN_HORIZON_DIM],
                           int numHorizons, float *outRows) const noexcept {
    if (numHorizons <= 0) {
      return;
    }
    assert(horizons != nullptr && outRows != nullptr);
    if (!isLoaded()) {
      const size_t n = static_cast<size_t>(numHorizons) * static_cast<size_t>(std::max(0, outDim));
      for (size_t i = 0; i < n; ++i) {
        outRows[i] = 0.0f;
      }
      return;
    }
    float x[NN_MAX_INPUT_DIM];
    extractInputFeatures(rows, x, nullptr);
    evalMultiHorizonFromFeatures(x, horizons, numHorizons, outRows);
  }

  // Stationary expected value E[V(b)] (non-negative clamped per piece; works for both NB and NNB).
  double evalExpected(const uint16_t rows[BOARD_ROWS], RngMode mode,
                      const float horizon[NN_HORIZON_DIM] = nullptr) const noexcept {
    if (!isLoaded()) {
      return 0.0;
    }
    float x[NN_MAX_INPUT_DIM];
    extractInputFeatures(rows, x, horizon);
    float v[NUM_PIECES];
    forwardFeatures(x, v);
    double ev = 0.0;
    for (int p = 0; p < NUM_PIECES; ++p) {
      const double vp = std::isfinite(v[p]) ? std::max(0.0, static_cast<double>(v[p])) : 0.0;
      ev += openingPieceProb(mode, p) * vp;
    }
    return ev;
  }

  // Stationary expected value E[V(b)] (raw unclamped; for OOD probes & calibration diagnostics).
  double evalExpectedRaw(const uint16_t rows[BOARD_ROWS], RngMode mode,
                         const float horizon[NN_HORIZON_DIM] = nullptr) const noexcept {
    if (!isLoaded()) {
      return 0.0;
    }
    float x[NN_MAX_INPUT_DIM];
    extractInputFeatures(rows, x, horizon);
    float v[NUM_PIECES];
    forwardFeatures(x, v);
    double ev = 0.0;
    for (int p = 0; p < NUM_PIECES; ++p) {
      const double vp = std::isfinite(v[p]) ? static_cast<double>(v[p]) : 0.0;
      ev += openingPieceProb(mode, p) * vp;
    }
    return ev;
  }

  // --- Next-Box evaluation ---

  // Next-Box 7-piece full-DAS evaluation (rejects No-Next-Box nets with zeros).
  void evalAll(const uint16_t rows[BOARD_ROWS], float out[NUM_PIECES],
               const float horizon[NN_HORIZON_DIM] = nullptr) const noexcept {
    if (!isLoaded() || playMode != PlayMode::NextBox) {
      for (int p = 0; p < NUM_PIECES; ++p) {
        out[p] = 0.0f;
      }
      return;
    }
    float x[NN_MAX_INPUT_DIM];
    extractInputFeatures(rows, x, horizon);
    forwardFeatures(x, out);
  }

  // Next-Box RT evaluation writing all `outDim` outputs V_hat(b, c, k) at index c * K + k.
  void evalAllRt(const uint16_t rows[BOARD_ROWS], float out[NN_MAX_OUT_DIM],
                 const float horizon[NN_HORIZON_DIM] = nullptr) const noexcept {
    if (!isLoaded() || playMode != PlayMode::NextBox) {
      for (int o = 0; o < NN_MAX_OUT_DIM; ++o) {
        out[o] = 0.0f;
      }
      return;
    }
    evalAllOutputs(rows, out, horizon);
  }

  // Next-Box single-piece full-DAS evaluation.
  float evalPiece(const uint16_t rows[BOARD_ROWS], int pieceIdx,
                  const float horizon[NN_HORIZON_DIM] = nullptr) const noexcept {
    if (!isLoaded() || playMode != PlayMode::NextBox) {
      return 0.0f;
    }
    float x[NN_MAX_INPUT_DIM];
    extractInputFeatures(rows, x, horizon);
    return forwardFeaturesPiece(x, pieceIdx);
  }

  // Next-Box V_hat(b, piece, bucket); bucket is clamped to [0, numDasBuckets()).
  float evalPieceBucket(const uint16_t rows[BOARD_ROWS], int pieceIdx, int bucket,
                        const float horizon[NN_HORIZON_DIM] = nullptr) const noexcept {
    if (!isLoaded() || playMode != PlayMode::NextBox) {
      return 0.0f;
    }
    assert(pieceIdx >= 0 && pieceIdx < NUM_PIECES);
    assert(bucket >= 0 && bucket < numDasBuckets());
    const int k = numDasBuckets();
    const int b = std::clamp(bucket, 0, k - 1);
    float x[NN_MAX_INPUT_DIM];
    extractInputFeatures(rows, x, horizon);
    return forwardFeaturesOutput(x, rtValueIndex(pieceIdx, b, k));
  }

  // Next-Box evaluation of the 7 piece outputs for a fixed DAS `bucket` (strided 7-row Layer-3).
  void evalBucket(const uint16_t rows[BOARD_ROWS], int bucket, int numBuckets,
                  float out[NUM_PIECES],
                  const float horizon[NN_HORIZON_DIM] = nullptr) const noexcept {
    if (!isLoaded() || playMode != PlayMode::NextBox || bucket < 0 || bucket >= numBuckets) {
      for (int p = 0; p < NUM_PIECES; ++p) {
        out[p] = 0.0f;
      }
      return;
    }
    if (outDim == NUM_PIECES) {
      evalAll(rows, out, horizon);
      return;
    }
    if (outDim != NUM_PIECES * numBuckets) {
      for (int p = 0; p < NUM_PIECES; ++p) {
        out[p] = 0.0f;
      }
      return;
    }
    float x[NN_MAX_INPUT_DIM];
    extractInputFeatures(rows, x, horizon);
    forwardRows(x, out, bucket, numBuckets, NUM_PIECES);
  }

  // Next-Box expected continuation E_{pNext | prevPiece}[max(0, V_hat(b, pNext, full))].
  double evalNextPieceExpected(const uint16_t rows[BOARD_ROWS], RngMode mode, int prevPiece,
                               const float horizon[NN_HORIZON_DIM] = nullptr) const noexcept {
    if (!isLoaded() || playMode != PlayMode::NextBox) {
      return 0.0;
    }
    float v[NUM_PIECES];
    evalAll(rows, v, horizon);
    double ev = 0.0;
    for (int p = 0; p < NUM_PIECES; ++p) {
      const double vp = std::isfinite(v[p]) ? std::max(0.0, static_cast<double>(v[p])) : 0.0;
      ev += pieceTransitionProb(mode, prevPiece, p) * vp;
    }
    return ev;
  }

  // --- No-Next-Box evaluation ---

  // No-Next-Box 7-output evaluation V_hat(b, prev = 0..6) (rejects Next-Box nets with zeros).
  void evalNnbAll(const uint16_t rows[BOARD_ROWS], float out[NUM_PIECES],
                  const float horizon[NN_HORIZON_DIM] = nullptr) const noexcept {
    if (!isLoaded() || playMode != PlayMode::NoNextBox || outDim != NUM_PIECES) {
      for (int p = 0; p < NUM_PIECES; ++p) {
        out[p] = 0.0f;
      }
      return;
    }
    float x[NN_MAX_INPUT_DIM];
    extractInputFeatures(rows, x, horizon);
    forwardFeaturesAll(x, out);
  }

  // No-Next-Box single-pass post-lock continuation evaluator computing both unclamped (raw, for
  // all-OUT ranking) and non-negative clamped (for mixed IN/OUT safety-margin pricing) values from
  // Piece-agnostic read: π-weighted average over all `outDim` per-prev outputs, using the
  // net's own rngMode. Only called when `pieceAgnosticRead` is set.
  double pieceAgnosticOutput(const float *x) const noexcept {
    float all[NN_MAX_OUT_DIM];
    forwardFeaturesAll(x, all);
    double ev = 0.0;
    for (int p = 0; p < outDim; ++p) {
      ev += openingPieceProb(rngMode, p) * static_cast<double>(all[p]);
    }
    return ev;
  }

  // one forward pass, reading slot `prevPiece` (the piece just locked to reach `rows`).
  // When gravity >= 0 and rows 0..2 are occupied, guaranteed spawn-death boards are gated to 0.0
  // (non-negative) and <= 0.0 (raw). Rejects Next-Box nets cleanly with (0.0, 0.0).
  void evalContinuationPair(const uint16_t rows[BOARD_ROWS], int prevPiece, double &outRaw,
                            double &outNonNeg, int gravity = -1) const noexcept {
    outRaw = 0.0;
    outNonNeg = 0.0;
    if (!isLoaded() || playMode != PlayMode::NoNextBox || outDim != NUM_PIECES) {
      return;
    }
    assert(prevPiece >= 0 && prevPiece < NUM_PIECES);
    const bool checkSpawn =
        (gravity >= 0) && (((rows[0] | rows[1] | rows[2]) & FULL_ROW_MASK) != 0U);
    float x[NN_MAX_INPUT_DIM];
    extractInputFeatures(rows, x, nullptr);

    const bool deadSpawn = checkSpawn && !anyPieceHasLegalMove(rows, gravity, inputSpeed);
    const float vSlot = pieceAgnosticRead ? static_cast<float>(pieceAgnosticOutput(x))
                                          : forwardFeaturesOutput(x, prevPiece);
    const double raw = std::isfinite(vSlot) ? static_cast<double>(vSlot) : 0.0;
    if (deadSpawn) {
      outRaw = std::min(0.0, raw);
      outNonNeg = 0.0;
    } else {
      outRaw = raw;
      outNonNeg = (raw > 0.0) ? raw : 0.0;
    }
  }

  // No-Next-Box raw (unclamped) post-lock continuation for all-OUT move ranking.
  double evalContinuationRaw(const uint16_t rows[BOARD_ROWS], int prevPiece,
                             int gravity = -1) const noexcept {
    double raw = 0.0;
    double nonNeg = 0.0;
    evalContinuationPair(rows, prevPiece, raw, nonNeg, gravity);
    return raw;
  }

  // No-Next-Box non-negative post-lock continuation for mixed IN/OUT partial-OUT margin pricing.
  double evalContinuationNonNeg(const uint16_t rows[BOARD_ROWS], int prevPiece,
                                int gravity = -1) const noexcept {
    double raw = 0.0;
    double nonNeg = 0.0;
    evalContinuationPair(rows, prevPiece, raw, nonNeg, gravity);
    return nonNeg;
  }

  // Atomic .tmp.<pid> + rename save emitting the exact 2x2 magic for (playMode,
  // isHorizonNormalized).
  bool save(const std::string &path, std::string *errOut = nullptr) const {
    if (!isLoaded()) {
      if (errOut) {
        *errOut = "Cannot save unloaded TinyDasNet";
      }
      return false;
    }
    for (float v : params) {
      if (!std::isfinite(v)) {
        if (errOut) {
          *errOut = "Refusing to save non-finite NNUE weights";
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
    const char *magic = nullptr;
    if (playMode == PlayMode::NoNextBox) {
      magic = isHorizonNormalized ? NN_NNB_FH_FILE_MAGIC : NN_NNB_FILE_MAGIC;
    } else if (isFhRawPoints) {
      magic = NN_FH_RAW_FILE_MAGIC;
    } else {
      magic = isHorizonNormalized ? NN_FH_FILE_MAGIC : NN_FILE_MAGIC;
    }
    std::memcpy(hdr.magic, magic, sizeof(hdr.magic));
    hdr.featureVersion = featureVersion;
    hdr.inDim = static_cast<uint32_t>(inDim);
    hdr.h1 = static_cast<uint32_t>(h1);
    hdr.h2 = static_cast<uint32_t>(h2);
    hdr.outDim = static_cast<uint32_t>(outDim);
    hdr.rngMode = static_cast<uint8_t>(rngMode);
    hdr.level = trainedLevel;
    hdr.inputSpeed = static_cast<uint8_t>(inputSpeed);
    hdr.reserved = 0U;

#ifndef _WIN32
    const std::string tmpPath =
        path + ".tmp." + std::to_string(static_cast<unsigned long>(::getpid()));
#else
    const std::string tmpPath = path + ".tmp";
#endif
    {
      std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
      if (!out) {
        if (errOut) {
          *errOut = "Failed to open NNUE file for writing: " + tmpPath;
        }
        return false;
      }
      out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
      out.write(reinterpret_cast<const char *>(params.data()),
                static_cast<std::streamsize>(params.size() * sizeof(float)));
      out.flush();
      out.close();
      if (!out) {
        if (errOut) {
          *errOut = "I/O error writing NNUE file: " + tmpPath;
        }
        std::error_code rmEc;
        std::filesystem::remove(tmpPath, rmEc);
        return false;
      }
    }
    std::filesystem::rename(tmpPath, path, ec);
    if (ec) {
      if (errOut) {
        *errOut = "Failed renaming NNUE file to " + path + ": " + ec.message();
      }
      std::error_code rmEc;
      std::filesystem::remove(tmpPath, rmEc);
      return false;
    }
    return true;
  }

  // Strictly loads a PlayMode::NextBox NNUE (SRNNV001 or SRNNF001).
  // Transactional: existing network stays intact on any validation/I/O error.
  bool load(const std::string &path, std::string *errOut = nullptr) {
    return loadForMode(path, PlayMode::NextBox, errOut);
  }

  // Loads an NNUE strictly enforcing `expectedMode` (NextBox: SRNNV001/SRNNF001;
  // NoNextBox: SRNNN002/SRNNNF01). Transactional on error.
  bool loadForMode(const std::string &path, PlayMode expectedMode, std::string *errOut = nullptr) {
    return loadImpl(path, /*restrictMode=*/true, expectedMode, errOut);
  }

  // Loads any of the 4 valid 2x2 NNUE magics (for auto-detecting unified CLIs that branch on
  // `playMode` immediately after loading). Transactional on error.
  bool loadAnyMode(const std::string &path, std::string *errOut = nullptr) {
    return loadImpl(path, /*restrictMode=*/false, PlayMode::NextBox, errOut);
  }

private:
  bool loadImpl(const std::string &path, bool restrictMode, PlayMode expectedMode,
                std::string *errOut) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
      if (errOut) {
        *errOut = "Failed to open NNUE file: " + path;
      }
      return false;
    }
    const std::streamoff fileSize = in.tellg();
    if (fileSize < static_cast<std::streamoff>(sizeof(TinyNnHeader))) {
      if (errOut) {
        *errOut = "NNUE file smaller than header: " + path;
      }
      return false;
    }
    in.seekg(0, std::ios::beg);
    TinyNnHeader hdr{};
    in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!in.good()) {
      if (errOut) {
        *errOut = "Failed reading NNUE header: " + path;
      }
      return false;
    }

    PlayMode parsedMode = PlayMode::NextBox;
    bool parsedFhNorm = false;
    bool parsedFhRaw = false;
    if (std::memcmp(hdr.magic, NN_FILE_MAGIC, sizeof(NN_FILE_MAGIC)) == 0) {
      parsedMode = PlayMode::NextBox;
    } else if (std::memcmp(hdr.magic, NN_FH_FILE_MAGIC, sizeof(NN_FH_FILE_MAGIC)) == 0) {
      parsedMode = PlayMode::NextBox;
      parsedFhNorm = true;
    } else if (std::memcmp(hdr.magic, NN_FH_RAW_FILE_MAGIC, sizeof(NN_FH_RAW_FILE_MAGIC)) == 0) {
      parsedMode = PlayMode::NextBox;
      parsedFhRaw = true;
    } else if (std::memcmp(hdr.magic, NN_NNB_FILE_MAGIC, sizeof(NN_NNB_FILE_MAGIC)) == 0) {
      parsedMode = PlayMode::NoNextBox;
    } else if (std::memcmp(hdr.magic, NN_NNB_FH_FILE_MAGIC, sizeof(NN_NNB_FH_FILE_MAGIC)) == 0) {
      parsedMode = PlayMode::NoNextBox;
      parsedFhNorm = true;
    } else {
      if (errOut) {
        *errOut = "Invalid NNUE magic in: " + path;
      }
      return false;
    }

    if (restrictMode && parsedMode != expectedMode) {
      if (errOut) {
        *errOut = std::string("NNUE playMode mismatch in ")
                  + path
                  + " (expected "
                  + playModeName(expectedMode)
                  + ", got "
                  + playModeName(parsedMode)
                  + ")";
      }
      return false;
    }

    if (!isValidNnFeatureVersion(hdr.featureVersion)
        || static_cast<int>(hdr.inDim) != nnInputDimForFeatureVersion(hdr.featureVersion)
        || hdr.outDim > static_cast<uint32_t>(NN_MAX_OUT_DIM)
        || !isValidNnOutDimForMode(static_cast<int>(hdr.outDim), parsedMode)
        || hdr.h1 == 0U
        || hdr.h1 > static_cast<uint32_t>(NN_MAX_HIDDEN_DIM)
        || hdr.h2 == 0U
        || hdr.h2 > static_cast<uint32_t>(NN_MAX_HIDDEN_DIM)
        || hdr.rngMode > 1U
        || !isValidNnHeaderLevel(hdr.level)
        || hdr.inputSpeed > 1U
        || (hdr.inputSpeed != 0U
            && (parsedMode == PlayMode::NoNextBox
                || parsedFhNorm
                || parsedFhRaw
                || hdr.outDim > static_cast<uint32_t>(NUM_PIECES)))
        || hdr.reserved != 0U
        || (parsedFhRaw
            && (hdr.featureVersion != NN_FEATURE_VERSION_V4 || !isValidNnSpeedLevel(hdr.level)))) {
      if (errOut) {
        *errOut = "Unsupported NNUE header dimensions, level, reserved bits, or featureVersion in: "
                  + path;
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
        *errOut = "NNUE file size mismatch: " + path;
      }
      return false;
    }

    std::vector<float> loaded(expectedParams);
    in.read(reinterpret_cast<char *>(loaded.data()),
            static_cast<std::streamsize>(expectedParams * sizeof(float)));
    if (!in.good()) {
      if (errOut) {
        *errOut = "Failed reading NNUE weights: " + path;
      }
      return false;
    }
    for (float v : loaded) {
      if (!std::isfinite(v)) {
        if (errOut) {
          *errOut = "NNUE file contains non-finite weights: " + path;
        }
        return false;
      }
    }

    playMode = parsedMode;
    featureVersion = hdr.featureVersion;
    trainedLevel = hdr.level;
    inputSpeed = (hdr.inputSpeed == 1U) ? InputSpeed::Hz30 : InputSpeed::Hz10;
    inDim = static_cast<int>(hdr.inDim);
    h1 = static_cast<int>(hdr.h1);
    h2 = static_cast<int>(hdr.h2);
    outDim = static_cast<int>(hdr.outDim);
    rngMode = (hdr.rngMode == 1U) ? RngMode::Nes : RngMode::Uniform;
    isHorizonNormalized = parsedFhNorm;
    isFhRawPoints = parsedFhRaw;
    params = std::move(loaded);
    return true;
  }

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
      const float v = a1[j];
      a1[j] = (v > 0.0f) ? v : 0.0f;
    }

    // Branchless Layer 2 keeps all H2=64 accumulators in NEON registers (no 50% ReLU mispredicts).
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
      const float v = a2[k];
      a2[k] = (v > 0.0f) ? v : 0.0f;
    }
  }

  // Unified multi-horizon hidden+output pass. When FixedH1/FixedH2 > 0, dimensions are compile-time
  // constants with register-tiled Layer 1 (compacted non-zeros, 64-wide tiles) and 4-horizon
  // W2-tiled Layer 2 (reading each 64B W2 cache line once across all 4 horizons while preserving
  // exact j = 0..H1-1 accumulation order for bit-identity against numHorizons == 1).
  template <int FixedH1, int FixedH2>
  void evalMultiHorizonImpl(const float *__restrict__ x, const float horizons[][NN_HORIZON_DIM],
                            int numHorizons, float *__restrict__ outRows) const noexcept {
    constexpr bool kFixed = (FixedH1 > 0 && FixedH2 > 0);
    constexpr int kBufH1 = kFixed ? FixedH1 : NN_MAX_HIDDEN_DIM;
    constexpr int kBufH2 = kFixed ? FixedH2 : NN_MAX_HIDDEN_DIM;
    const int H1 = kFixed ? FixedH1 : h1;
    const int H2 = kFixed ? FixedH2 : h2;

    const float *__restrict__ w1 = params.data() + offW1();
    const float *__restrict__ b1 = params.data() + offB1();
    const float *__restrict__ w2 = params.data() + offW2();
    const float *__restrict__ b2 = params.data() + offB2();
    const float *__restrict__ w3 = params.data() + offW3();
    const float *__restrict__ b3 = params.data() + offB3();

    uint16_t nzIdx[NN_MAX_INPUT_DIM];
    float nzVal[NN_MAX_INPUT_DIM];
    int nzCount = 0;
    const int nIn = inDim;
    for (int i = 0; i < nIn; ++i) {
      const float xi = x[i];
      if (xi != 0.0f) {
        nzIdx[nzCount] = static_cast<uint16_t>(i);
        nzVal[nzCount] = xi;
        ++nzCount;
      }
    }

    alignas(64) float baseA1[kBufH1];
    if constexpr (kFixed && (FixedH1 % 64) == 0) {
      for (int jb = 0; jb < FixedH1; jb += 64) {
        alignas(64) float acc[64];
        for (int t = 0; t < 64; ++t) {
          acc[t] = b1[jb + t];
        }
        for (int s = 0; s < nzCount; ++s) {
          const float xi = nzVal[s];
          const float *__restrict__ row =
              w1 + static_cast<size_t>(nzIdx[s]) * static_cast<size_t>(FixedH1) + jb;
          for (int t = 0; t < 64; ++t) {
            acc[t] += xi * row[t];
          }
        }
        for (int t = 0; t < 64; ++t) {
          baseA1[jb + t] = acc[t];
        }
      }
    } else {
      for (int j = 0; j < H1; ++j) {
        baseA1[j] = b1[j];
      }
      for (int s = 0; s < nzCount; ++s) {
        const float xi = nzVal[s];
        const float *__restrict__ row =
            w1 + static_cast<size_t>(nzIdx[s]) * static_cast<size_t>(H1);
        for (int j = 0; j < H1; ++j) {
          baseA1[j] += xi * row[j];
        }
      }
    }

    const size_t h1Sz = static_cast<size_t>(H1);
    const float *__restrict__ wH0 = w1 + static_cast<size_t>(NN_FEAT_HORIZON_OFF + 0) * h1Sz;
    const float *__restrict__ wH1 = w1 + static_cast<size_t>(NN_FEAT_HORIZON_OFF + 1) * h1Sz;
    const float *__restrict__ wH2 = w1 + static_cast<size_t>(NN_FEAT_HORIZON_OFF + 2) * h1Sz;
    const bool hasV4Horizon = (featureVersion == NN_FEATURE_VERSION_V4);
    const float *__restrict__ wH3 =
        hasV4Horizon ? (w1 + static_cast<size_t>(NN_V4_FH_THEO_MAX_OFF) * h1Sz) : nullptr;

    auto fuseHorizonA1 = [&](const float h[NN_HORIZON_DIM], float *__restrict__ dstA1) noexcept {
      const float h0 = h[0];
      const float h1v = h[1];
      const float h2v = h[2];
      if (hasV4Horizon) {
        const float h3v = h[3];
        for (int j = 0; j < H1; ++j) {
          float v = baseA1[j];
          v += h0 * wH0[j];
          v += h1v * wH1[j];
          v += h2v * wH2[j];
          v += h3v * wH3[j];
          dstA1[j] = (v > 0.0f) ? v : 0.0f;
        }
      } else {
        for (int j = 0; j < H1; ++j) {
          float v = baseA1[j];
          v += h0 * wH0[j];
          v += h1v * wH1[j];
          v += h2v * wH2[j];
          dstA1[j] = (v > 0.0f) ? v : 0.0f;
        }
      }
    };

    // Only compact dead ReLUs on multi-horizon calls (for numHorizons == 1, scanning all H1*H2
    // entries of W2 costs more than running the dense Layer-2 loop directly).
    const bool w2AllFinite = (numHorizons >= 2) && isW2AllFinite();

    // Specialized 4-horizon Layer-2 path: streams active W2 rows once across all 4 phases in
    // 16-float (64B cache-line) register tiles with identical accumulation order.
    if constexpr (kFixed && (FixedH2 % 16) == 0) {
      if (numHorizons == 4) {
        alignas(64) float a1All[4][FixedH1];
        alignas(64) float a2All[4][FixedH2];
        for (int m = 0; m < 4; ++m) {
          fuseHorizonA1(horizons[m], a1All[m]);
        }
        uint16_t activeJ[FixedH1];
        int nAct = 0;
        if (w2AllFinite) {
          for (int j = 0; j < FixedH1; ++j) {
            if ((a1All[0][j] != 0.0f)
                | (a1All[1][j] != 0.0f)
                | (a1All[2][j] != 0.0f)
                | (a1All[3][j] != 0.0f)) {
              activeJ[nAct++] = static_cast<uint16_t>(j);
            }
          }
        } else {
          for (int j = 0; j < FixedH1; ++j) {
            activeJ[j] = static_cast<uint16_t>(j);
          }
          nAct = FixedH1;
        }
        for (int kb = 0; kb < FixedH2; kb += 16) {
          alignas(64) float acc0[16];
          alignas(64) float acc1[16];
          alignas(64) float acc2[16];
          alignas(64) float acc3[16];
          for (int t = 0; t < 16; ++t) {
            const float bv = b2[kb + t];
            acc0[t] = bv;
            acc1[t] = bv;
            acc2[t] = bv;
            acc3[t] = bv;
          }
          for (int idx = 0; idx < nAct; ++idx) {
            const size_t j = activeJ[idx];
            const float *__restrict__ row = w2 + j * static_cast<size_t>(FixedH2) + kb;
            const float aj0 = a1All[0][j];
            const float aj1 = a1All[1][j];
            const float aj2 = a1All[2][j];
            const float aj3 = a1All[3][j];
            for (int t = 0; t < 16; ++t) {
              const float w = row[t];
              acc0[t] += aj0 * w;
              acc1[t] += aj1 * w;
              acc2[t] += aj2 * w;
              acc3[t] += aj3 * w;
            }
          }
          for (int t = 0; t < 16; ++t) {
            a2All[0][kb + t] = (acc0[t] > 0.0f) ? acc0[t] : 0.0f;
            a2All[1][kb + t] = (acc1[t] > 0.0f) ? acc1[t] : 0.0f;
            a2All[2][kb + t] = (acc2[t] > 0.0f) ? acc2[t] : 0.0f;
            a2All[3][kb + t] = (acc3[t] > 0.0f) ? acc3[t] : 0.0f;
          }
        }
        for (int m = 0; m < 4; ++m) {
          float *__restrict__ dst = outRows + static_cast<size_t>(m) * static_cast<size_t>(outDim);
          for (int o = 0; o < outDim; ++o) {
            dst[o] =
                b3[o]
                + detail::dotProduct4(w3 + static_cast<size_t>(o) * static_cast<size_t>(FixedH2),
                                      a2All[m], FixedH2);
          }
        }
        return;
      }
    }

    alignas(64) float a1[kBufH1];
    alignas(64) float a2[kBufH2];
    uint16_t activeJ[kBufH1];
    for (int m = 0; m < numHorizons; ++m) {
      fuseHorizonA1(horizons[m], a1);
      int nAct = 0;
      if (w2AllFinite) {
        for (int j = 0; j < H1; ++j) {
          if (a1[j] != 0.0f) {
            activeJ[nAct++] = static_cast<uint16_t>(j);
          }
        }
      } else {
        for (int j = 0; j < H1; ++j) {
          activeJ[j] = static_cast<uint16_t>(j);
        }
        nAct = H1;
      }
      for (int k = 0; k < H2; ++k) {
        a2[k] = b2[k];
      }
      for (int idx = 0; idx < nAct; ++idx) {
        const size_t j = activeJ[idx];
        const float aj = a1[j];
        const float *__restrict__ row = w2 + j * static_cast<size_t>(H2);
        for (int k = 0; k < H2; ++k) {
          a2[k] += aj * row[k];
        }
      }
      for (int k = 0; k < H2; ++k) {
        const float v = a2[k];
        a2[k] = (v > 0.0f) ? v : 0.0f;
      }
      float *__restrict__ dst = outRows + static_cast<size_t>(m) * static_cast<size_t>(outDim);
      for (int o = 0; o < outDim; ++o) {
        dst[o] =
            b3[o]
            + detail::dotProduct4(w3 + static_cast<size_t>(o) * static_cast<size_t>(H2), a2, H2);
      }
    }
  }

  // Skipping dead Layer-1 ReLU rows (`aj == +0.0f`) is IEEE-754 bit-exact iff every W2 weight is
  // finite; if W2 contains +/-Inf or NaN, `0.0f * Inf = NaN` must execute so Layer-2 ReLU zeroes
  // the poisoned accumulator instead of preserving a positive pre-activation.
  bool isW2AllFinite() const noexcept {
    const size_t w2Count = static_cast<size_t>(h1) * static_cast<size_t>(h2);
    const float *__restrict__ w2Ptr = params.data() + offW2();
    for (size_t idx = 0; idx < w2Count; ++idx) {
      if (!std::isfinite(w2Ptr[idx])) {
        return false;
      }
    }
    return true;
  }

  DAS_NN_NOINLINE void evalMultiHorizonGeneric(const float *__restrict__ x,
                                               const float horizons[][NN_HORIZON_DIM],
                                               int numHorizons,
                                               float *__restrict__ outRows) const noexcept {
    evalMultiHorizonImpl<0, 0>(x, horizons, numHorizons, outRows);
  }

  // Register-blocked multi-board evaluator for fixed hidden dimensions (128x64, 192x64, 256x64).
  // Processes L1d-resident tiles of up to 16 boards (baseA1 <= 16 KB) and tiles active post-ReLU
  // W2 rows across 8-row (board, horizon) blocks in 16-float column strips while preserving
  // bit-identical float accumulation order against single-board evalMultiHorizonImpl.
  template <int FixedH1, int FixedH2>
  DAS_NN_NOINLINE void
  evalBatchMultiHorizonImpl(const float *__restrict__ xBatch, int numBoards, int xStride,
                            const float horizons[][NN_HORIZON_DIM], int numHorizons,
                            bool w2AllFinite, float *__restrict__ outRows) const noexcept {
    static_assert((FixedH2 % 16) == 0, "FixedH2 must be a multiple of 16");
    constexpr int kTileBoards = 16;
    assert(numBoards >= 1 && numBoards <= kTileBoards);
    const float *__restrict__ w1 = params.data() + offW1();
    const float *__restrict__ b1 = params.data() + offB1();
    const float *__restrict__ w2 = params.data() + offW2();
    const float *__restrict__ b2 = params.data() + offB2();
    const float *__restrict__ w3 = params.data() + offW3();
    const float *__restrict__ b3 = params.data() + offB3();

    alignas(64) float baseA1[kTileBoards][FixedH1];
    for (int b = 0; b < numBoards; ++b) {
      for (int j = 0; j < FixedH1; ++j) {
        baseA1[b][j] = b1[j];
      }
    }

    uint8_t activeB[kTileBoards];
    float activeV[kTileBoards];
    const int nIn = inDim;
    for (int i = 0; i < nIn; ++i) {
      int cnt = 0;
      for (int b = 0; b < numBoards; ++b) {
        const float xi =
            xBatch[static_cast<size_t>(b) * static_cast<size_t>(xStride) + static_cast<size_t>(i)];
        if (xi != 0.0f) {
          activeB[cnt] = static_cast<uint8_t>(b);
          activeV[cnt] = xi;
          ++cnt;
        }
      }
      if (cnt == 0) {
        continue;
      }
      const float *__restrict__ wRow = w1 + static_cast<size_t>(i) * static_cast<size_t>(FixedH1);
      int s = 0;
      for (; s + 4 <= cnt; s += 4) {
        float *__restrict__ d0 = baseA1[activeB[s + 0]];
        float *__restrict__ d1 = baseA1[activeB[s + 1]];
        float *__restrict__ d2 = baseA1[activeB[s + 2]];
        float *__restrict__ d3 = baseA1[activeB[s + 3]];
        const float v0 = activeV[s + 0];
        const float v1 = activeV[s + 1];
        const float v2 = activeV[s + 2];
        const float v3 = activeV[s + 3];
        for (int j = 0; j < FixedH1; ++j) {
          const float w = wRow[j];
          d0[j] += v0 * w;
          d1[j] += v1 * w;
          d2[j] += v2 * w;
          d3[j] += v3 * w;
        }
      }
      for (; s < cnt; ++s) {
        float *__restrict__ d0 = baseA1[activeB[s]];
        const float v0 = activeV[s];
        for (int j = 0; j < FixedH1; ++j) {
          d0[j] += v0 * wRow[j];
        }
      }
    }

    const size_t h1Sz = static_cast<size_t>(FixedH1);
    const float *__restrict__ wH0 = w1 + static_cast<size_t>(NN_FEAT_HORIZON_OFF + 0) * h1Sz;
    const float *__restrict__ wH1 = w1 + static_cast<size_t>(NN_FEAT_HORIZON_OFF + 1) * h1Sz;
    const float *__restrict__ wH2 = w1 + static_cast<size_t>(NN_FEAT_HORIZON_OFF + 2) * h1Sz;
    const bool hasV4Horizon = (featureVersion == NN_FEATURE_VERSION_V4);
    const float *__restrict__ wH3 =
        hasV4Horizon ? (w1 + static_cast<size_t>(NN_V4_FH_THEO_MAX_OFF) * h1Sz) : nullptr;

    auto fuseBoardHorizonA1 = [&](const float *__restrict__ srcBase, const float h[NN_HORIZON_DIM],
                                  float *__restrict__ dstA1) noexcept {
      const float h0 = h[0];
      const float h1v = h[1];
      const float h2v = h[2];
      if (hasV4Horizon) {
        const float h3v = h[3];
        for (int j = 0; j < FixedH1; ++j) {
          float v = srcBase[j];
          v += h0 * wH0[j];
          v += h1v * wH1[j];
          v += h2v * wH2[j];
          v += h3v * wH3[j];
          dstA1[j] = (v > 0.0f) ? v : 0.0f;
        }
      } else {
        for (int j = 0; j < FixedH1; ++j) {
          float v = srcBase[j];
          v += h0 * wH0[j];
          v += h1v * wH1[j];
          v += h2v * wH2[j];
          dstA1[j] = (v > 0.0f) ? v : 0.0f;
        }
      }
    };

    // Process 8 (board, horizon) rows per L1d-resident W2 column strip (8 KB a1 + 16 KB W2 tile
    // = 24 KB < 32 KB L1d), running two zero-spill 4x16 register microkernels per kb strip.
    const int totalRows = numBoards * numHorizons;
    alignas(64) float a1All[8][FixedH1];
    alignas(64) float a2All[8][FixedH2];
    int curB = 0;
    int curM = 0;
    auto advanceBM = [&]() noexcept {
      if (++curM == numHorizons) {
        curM = 0;
        ++curB;
      }
    };

    uint16_t activeJ[2][FixedH1];
    int nAct[2] = {0, 0};

    int r = 0;
    for (; r + 8 <= totalRows; r += 8) {
      for (int u = 0; u < 8; ++u) {
        fuseBoardHorizonA1(baseA1[curB], horizons[curM], a1All[u]);
        advanceBM();
      }
      if (w2AllFinite) {
        int c0 = 0;
        int c1 = 0;
        for (int j = 0; j < FixedH1; ++j) {
          if ((a1All[0][j] != 0.0f)
              | (a1All[1][j] != 0.0f)
              | (a1All[2][j] != 0.0f)
              | (a1All[3][j] != 0.0f)) {
            activeJ[0][c0++] = static_cast<uint16_t>(j);
          }
          if ((a1All[4][j] != 0.0f)
              | (a1All[5][j] != 0.0f)
              | (a1All[6][j] != 0.0f)
              | (a1All[7][j] != 0.0f)) {
            activeJ[1][c1++] = static_cast<uint16_t>(j);
          }
        }
        nAct[0] = c0;
        nAct[1] = c1;
      } else {
        for (int j = 0; j < FixedH1; ++j) {
          activeJ[0][j] = static_cast<uint16_t>(j);
          activeJ[1][j] = static_cast<uint16_t>(j);
        }
        nAct[0] = FixedH1;
        nAct[1] = FixedH1;
      }
      for (int kb = 0; kb < FixedH2; kb += 16) {
        for (int g = 0; g < 2; ++g) {
          const int grp = g * 4;
          const int cnt = nAct[g];
          const uint16_t *__restrict__ idxList = activeJ[g];
          alignas(64) float acc0[16];
          alignas(64) float acc1[16];
          alignas(64) float acc2[16];
          alignas(64) float acc3[16];
          for (int t = 0; t < 16; ++t) {
            const float bv = b2[kb + t];
            acc0[t] = bv;
            acc1[t] = bv;
            acc2[t] = bv;
            acc3[t] = bv;
          }
          for (int idx = 0; idx < cnt; ++idx) {
            const size_t j = idxList[idx];
            const float *__restrict__ row = w2 + j * static_cast<size_t>(FixedH2) + kb;
            const float aj0 = a1All[grp + 0][j];
            const float aj1 = a1All[grp + 1][j];
            const float aj2 = a1All[grp + 2][j];
            const float aj3 = a1All[grp + 3][j];
            for (int t = 0; t < 16; ++t) {
              const float w = row[t];
              acc0[t] += aj0 * w;
              acc1[t] += aj1 * w;
              acc2[t] += aj2 * w;
              acc3[t] += aj3 * w;
            }
          }
          for (int t = 0; t < 16; ++t) {
            a2All[grp + 0][kb + t] = (acc0[t] > 0.0f) ? acc0[t] : 0.0f;
            a2All[grp + 1][kb + t] = (acc1[t] > 0.0f) ? acc1[t] : 0.0f;
            a2All[grp + 2][kb + t] = (acc2[t] > 0.0f) ? acc2[t] : 0.0f;
            a2All[grp + 3][kb + t] = (acc3[t] > 0.0f) ? acc3[t] : 0.0f;
          }
        }
      }
      for (int o = 0; o < outDim; ++o) {
        const float *__restrict__ w3Row =
            w3 + static_cast<size_t>(o) * static_cast<size_t>(FixedH2);
        const float bias3 = b3[o];
        for (int u = 0; u < 8; ++u) {
          outRows[static_cast<size_t>(r + u) * static_cast<size_t>(outDim)
                  + static_cast<size_t>(o)] = bias3 + detail::dotProduct4(w3Row, a2All[u], FixedH2);
        }
      }
    }
    for (; r + 4 <= totalRows; r += 4) {
      for (int u = 0; u < 4; ++u) {
        fuseBoardHorizonA1(baseA1[curB], horizons[curM], a1All[u]);
        advanceBM();
      }
      int cnt = 0;
      if (w2AllFinite) {
        for (int j = 0; j < FixedH1; ++j) {
          if ((a1All[0][j] != 0.0f)
              | (a1All[1][j] != 0.0f)
              | (a1All[2][j] != 0.0f)
              | (a1All[3][j] != 0.0f)) {
            activeJ[0][cnt++] = static_cast<uint16_t>(j);
          }
        }
      } else {
        for (int j = 0; j < FixedH1; ++j) {
          activeJ[0][j] = static_cast<uint16_t>(j);
        }
        cnt = FixedH1;
      }
      for (int kb = 0; kb < FixedH2; kb += 16) {
        alignas(64) float acc0[16];
        alignas(64) float acc1[16];
        alignas(64) float acc2[16];
        alignas(64) float acc3[16];
        for (int t = 0; t < 16; ++t) {
          const float bv = b2[kb + t];
          acc0[t] = bv;
          acc1[t] = bv;
          acc2[t] = bv;
          acc3[t] = bv;
        }
        for (int idx = 0; idx < cnt; ++idx) {
          const size_t j = activeJ[0][idx];
          const float *__restrict__ row = w2 + j * static_cast<size_t>(FixedH2) + kb;
          const float aj0 = a1All[0][j];
          const float aj1 = a1All[1][j];
          const float aj2 = a1All[2][j];
          const float aj3 = a1All[3][j];
          for (int t = 0; t < 16; ++t) {
            const float w = row[t];
            acc0[t] += aj0 * w;
            acc1[t] += aj1 * w;
            acc2[t] += aj2 * w;
            acc3[t] += aj3 * w;
          }
        }
        for (int t = 0; t < 16; ++t) {
          a2All[0][kb + t] = (acc0[t] > 0.0f) ? acc0[t] : 0.0f;
          a2All[1][kb + t] = (acc1[t] > 0.0f) ? acc1[t] : 0.0f;
          a2All[2][kb + t] = (acc2[t] > 0.0f) ? acc2[t] : 0.0f;
          a2All[3][kb + t] = (acc3[t] > 0.0f) ? acc3[t] : 0.0f;
        }
      }
      for (int o = 0; o < outDim; ++o) {
        const float *__restrict__ w3Row =
            w3 + static_cast<size_t>(o) * static_cast<size_t>(FixedH2);
        const float bias3 = b3[o];
        for (int u = 0; u < 4; ++u) {
          outRows[static_cast<size_t>(r + u) * static_cast<size_t>(outDim)
                  + static_cast<size_t>(o)] = bias3 + detail::dotProduct4(w3Row, a2All[u], FixedH2);
        }
      }
    }
    for (; r < totalRows; ++r) {
      fuseBoardHorizonA1(baseA1[curB], horizons[curM], a1All[0]);
      advanceBM();
      int cnt = 0;
      if (w2AllFinite) {
        for (int j = 0; j < FixedH1; ++j) {
          if (a1All[0][j] != 0.0f) {
            activeJ[0][cnt++] = static_cast<uint16_t>(j);
          }
        }
      } else {
        for (int j = 0; j < FixedH1; ++j) {
          activeJ[0][j] = static_cast<uint16_t>(j);
        }
        cnt = FixedH1;
      }
      for (int k = 0; k < FixedH2; ++k) {
        a2All[0][k] = b2[k];
      }
      for (int idx = 0; idx < cnt; ++idx) {
        const size_t j = activeJ[0][idx];
        const float aj = a1All[0][j];
        const float *__restrict__ row = w2 + j * static_cast<size_t>(FixedH2);
        for (int k = 0; k < FixedH2; ++k) {
          a2All[0][k] += aj * row[k];
        }
      }
      for (int k = 0; k < FixedH2; ++k) {
        const float v = a2All[0][k];
        a2All[0][k] = (v > 0.0f) ? v : 0.0f;
      }
      float *__restrict__ dst = outRows + static_cast<size_t>(r) * static_cast<size_t>(outDim);
      for (int o = 0; o < outDim; ++o) {
        dst[o] = b3[o]
                 + detail::dotProduct4(w3 + static_cast<size_t>(o) * static_cast<size_t>(FixedH2),
                                       a2All[0], FixedH2);
      }
    }
  }

  // Writes `count` outputs: out[i] = output row (first + i * stride).
  void forwardRows(const float *x, float *out, int first, int stride, int count) const noexcept {
    assert(isLoaded());
    if (h1 + h2 <= NN_FAST_STACK_SUM) {
      alignas(16) float buf[NN_FAST_STACK_SUM];
      forwardRowsWithBuf(x, buf, buf + h1, out, first, stride, count);
    } else {
      forwardRowsLarge(x, out, first, stride, count);
    }
  }

  void forwardRowsWithBuf(const float *x, float *a1, float *a2, float *out, int first, int stride,
                          int count) const noexcept {
    computeHidden(x, a1, a2);
    const float *__restrict__ w3 = params.data() + offW3();
    const float *__restrict__ b3 = params.data() + offB3();
    for (int i = 0; i < count; ++i) {
      const int o = first + i * stride;
      out[i] = b3[o]
               + detail::dotProduct4(w3 + static_cast<size_t>(o) * static_cast<size_t>(h2), a2, h2);
    }
  }

  float forwardOutputWithBuf(const float *x, float *a1, float *a2, int outIdx) const noexcept {
    computeHidden(x, a1, a2);
    const float *__restrict__ w3 =
        params.data() + offW3() + static_cast<size_t>(outIdx) * static_cast<size_t>(h2);
    return params[offB3() + static_cast<size_t>(outIdx)] + detail::dotProduct4(w3, a2, h2);
  }

  DAS_NN_NOINLINE void forwardRowsLarge(const float *x, float *out, int first, int stride,
                                        int count) const noexcept {
    float buf[NN_MAX_HIDDEN_DIM * 2];
    forwardRowsWithBuf(x, buf, buf + h1, out, first, stride, count);
  }

  DAS_NN_NOINLINE float forwardOutputLarge(const float *x, int outIdx) const noexcept {
    float buf[NN_MAX_HIDDEN_DIM * 2];
    return forwardOutputWithBuf(x, buf, buf + h1, outIdx);
  }
};

// Validates that `net` is compatible with `targetLevel` in {18, 19, 29}:
//   - rejects unloaded nets or unsupported target levels;
//   - rejects explicit cross-level mismatches (`trainedLevel != 0 && trainedLevel != targetLevel`);
//   - rejects legacy untagged v3 checkpoints (`featureVersion == 3 && trainedLevel == 0`) on any
//     level other than 19 (all legacy v3 checkpoints on disk use L19 gravity=2 caps).
inline bool nnLevelMatches(const TinyDasNet &net, int targetLevel) noexcept {
  if (!net.isLoaded() || (targetLevel != 18 && targetLevel != 19 && targetLevel != 29)) {
    return false;
  }
  if (net.trainedLevel != 0U) {
    return static_cast<int>(net.trainedLevel) == targetLevel;
  }
  if (net.featureVersion >= NN_FEATURE_VERSION_V3 && targetLevel != 19) {
    return false;
  }
  return true;
}

// Prints OOD diagnostic probes (E[V_nn] raw) across canonical clean, holed, and spire stacks for
// both Next-Box and No-Next-Box checkpoints.
inline void printOodProbes(const TinyDasNet &net, const float horizon[NN_HORIZON_DIM] = nullptr,
                           const char *labelSuffix = nullptr) {
  auto makeClean = [](int h) {
    std::array<uint16_t, BOARD_ROWS> rows{};
    const uint16_t mask9 = 0x3FEU; // cols 0..8 filled, col 9 open well
    for (int r = BOARD_ROWS - h; r < BOARD_ROWS; ++r) {
      rows[static_cast<size_t>(r)] = mask9;
    }
    return rows;
  };
  auto makeHoled = [](int h, int holeCount) {
    std::array<uint16_t, BOARD_ROWS> rows{};
    const uint16_t mask9 = 0x3FEU;
    for (int r = BOARD_ROWS - h; r < BOARD_ROWS; ++r) {
      rows[static_cast<size_t>(r)] = mask9;
    }
    for (int k = 0; k < holeCount && k < h - 1; ++k) {
      const int r = BOARD_ROWS - 1 - k;
      const int c = (k * 3) % 8;
      rows[static_cast<size_t>(r)] &= static_cast<uint16_t>(~(1U << (9 - c)));
    }
    return rows;
  };
  auto makeSpire = []() {
    std::array<uint16_t, BOARD_ROWS> rows{};
    for (int r = 2; r < BOARD_ROWS; ++r) {
      rows[static_cast<size_t>(r)] = 0x070U; // center spire H=18
    }
    return rows;
  };

  struct Probe {
    const char *name;
    std::array<uint16_t, BOARD_ROWS> rows;
  };
  const std::array<Probe, 7> probes = {{
      {"empty", {}},
      {"clean_H12", makeClean(12)},
      {"clean_H14", makeClean(14)},
      {"clean_H16", makeClean(16)},
      {"clean_H18", makeClean(18)},
      {"3hole_H12", makeHoled(12, 3)},
      {"spire_H18", makeSpire()},
  }};
  if (labelSuffix != nullptr && labelSuffix[0] != '\0') {
    printf("OOD probes (E[V_nn], %s):", labelSuffix);
  } else {
    printf("OOD probes (E[V_nn]):");
  }
  for (const auto &p : probes) {
    if (std::strcmp(p.name, "clean_H18") == 0 && net.inputSpeed != InputSpeed::Hz30) {
      continue;
    }
    const double raw = net.evalExpectedRaw(p.rows.data(), net.rngMode, horizon);
    printf(" %s=%.4f", p.name, raw);
  }
  printf("\n");

  if (net.featureVersion == NN_FEATURE_VERSION_V5) {
    auto mirrorRows = [](const std::array<uint16_t, BOARD_ROWS> &src) {
      std::array<uint16_t, BOARD_ROWS> dst{};
      mirrorBoardRows(src.data(), dst.data());
      return dst;
    };
    const std::array<Probe, 5> lwProbes = {{
        {"lw_H12", mirrorRows(makeClean(12))},
        {"lw_H14", mirrorRows(makeClean(14))},
        {"lw_H16", mirrorRows(makeClean(16))},
        {"lw_H18", mirrorRows(makeClean(18))},
        {"lw_3hole_H12", mirrorRows(makeHoled(12, 3))},
    }};
    if (labelSuffix != nullptr && labelSuffix[0] != '\0') {
      printf("OOD probes LW (E[V_nn], %s):", labelSuffix);
    } else {
      printf("OOD probes LW (E[V_nn]):");
    }
    for (const auto &p : lwProbes) {
      if (std::strcmp(p.name, "lw_H18") == 0 && net.inputSpeed != InputSpeed::Hz30) {
        continue;
      }
      const double raw = net.evalExpectedRaw(p.rows.data(), net.rngMode, horizon);
      printf(" %s=%.4f", p.name, raw);
    }
    printf("\n");
  }
}

// ---------------- Neural Search & Calibrated Partial-OUT Selector ----------------

enum class OutPly3Trigger : uint8_t {
  Always = 0, // 3-ply directly on competitive out-of-TB moves (skips ply-2 TB re-entry check)
  AllOut = 1, // Run fast ply-2 OUT->TB2; upgrade to 3-ply only when all ply-1 & ply-2 moves exit TB
  Risk = 2,   // Upgrade on AllOut OR high-risk boards (maxH >= minHeight || holes >= minHoles)
};

inline const char *outPly3TriggerName(OutPly3Trigger trig) noexcept {
  switch (trig) {
  case OutPly3Trigger::Always:
    return "always";
  case OutPly3Trigger::AllOut:
    return "allout";
  case OutPly3Trigger::Risk:
    return "risk";
  }
  return "unknown";
}

inline bool parseOutPly3Trigger(std::string_view s, OutPly3Trigger &out) noexcept {
  if (s == "always") {
    out = OutPly3Trigger::Always;
    return true;
  }
  if (s == "allout") {
    out = OutPly3Trigger::AllOut;
    return true;
  }
  if (s == "risk") {
    out = OutPly3Trigger::Risk;
    return true;
  }
  return false;
}

struct NnSearchConfig20 {
  int ply = 2;
  int topK = NN_DEFAULT_3PLY_TOPK;
  OutPly3Trigger ply3Trigger = OutPly3Trigger::Always;
  int ply3MinHeight = NN_DEFAULT_3PLY_MIN_HEIGHT; // Active only when ply >= 3 && trigger == Risk
  int ply3MinHoles = NN_DEFAULT_3PLY_MIN_HOLES;   // Active only when ply >= 3 && trigger == Risk

  static constexpr NnSearchConfig20 ply1() noexcept { return {1, NN_DEFAULT_3PLY_TOPK}; }
  static constexpr NnSearchConfig20 ply2() noexcept { return {2, NN_DEFAULT_3PLY_TOPK}; }
  static constexpr NnSearchConfig20 ply3(int k = NN_DEFAULT_3PLY_TOPK,
                                         OutPly3Trigger trig = OutPly3Trigger::Always,
                                         int minH = NN_DEFAULT_3PLY_MIN_HEIGHT,
                                         int minHoles = NN_DEFAULT_3PLY_MIN_HOLES) noexcept {
    return {3, k, trig, minH, minHoles};
  }

  bool usesPly2HybridPath(bool hasTb) const noexcept {
    return (ply == 2) || (ply >= 3 && ply3Trigger != OutPly3Trigger::Always && hasTb);
  }

  bool isPly3HighRisk(const Board20 &board) const noexcept {
    if (ply < 3 || ply3Trigger != OutPly3Trigger::Risk) {
      return false;
    }
    const int maxH = (board.topNonEmptyRow < BOARD_ROWS) ? (BOARD_ROWS - board.topNonEmptyRow) : 0;
    return (maxH >= ply3MinHeight) || (static_cast<int>(board.numHoles) >= ply3MinHoles);
  }
};

namespace detail {

// Best ply-2 reply value: max_m (r_m + gamma * E_{pNext | piece}[max(0, V_hat(b'_m, pNext))]).
// Returns 0.0 on immediate top-out.
inline double bestReplyNn2Ply20(const uint16_t rows[BOARD_ROWS], int piece, int gravity,
                                double gamma, const TinyDasNet &net, RngMode mode,
                                PlacementList &pl,
                                DiscountMode discountMode = DiscountMode::PerPiece,
                                InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  const Board20 b20 = Board20::fromRows(rows);
  findPlacements(b20, piece, gravity, pl, inputSpeed);
  if (pl.count == 0) {
    return 0.0;
  }
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);
  uint16_t after2[BOARD_ROWS];
  double best = -std::numeric_limits<double>::infinity();
  for (int i = 0; i < pl.count; ++i) {
    const CompactPlacement &p = pl.data[i];
    const uint8_t lc = applyPlacement20(b20, piece, p.rot, p.x, p.y, after2);
    const double sc =
        REWARD_NORM_TETRIS[lc] + disc.f[lc] * net.evalNextPieceExpected(after2, mode, piece);
    if (sc > best) {
      best = sc;
    }
  }
  return best;
}

struct Ply2HybridEval20 {
  bool hasMove = false;
  bool anyInTb = false;
  bool bestGroundedFromTb = false;
  uint8_t bestGroundedLc = 0;
  uint8_t bestAllOutLc = 0;
  CompactPlacement bestGroundedMove = {};
  CompactPlacement bestAllOutMove = {};
  double bestIfTbGrounded = 0.0;
  double bestIfAllOut = 0.0;
  double bestTbOnly = -std::numeric_limits<double>::infinity();
};

// Best ply-2 reply over all legal nextPiece placements, checking the TB on every ply-2 leaf
// before falling back to NNUE. Ply-2 leaves that re-enter the TB use exact expected V_tb with
// zero NN safety-margin penalty; leaves that remain out-of-TB apply safetyMargin only when at
// least one TB-grounded move (ply-1 or ply-2) is available.
template <typename TbType>
inline Ply2HybridEval20
bestReplyHybrid2Ply20(const Board20 &b20, const TuckSetupInfo &tucks, int nextPiece, int gravity,
                      const StepDiscountTable20 &disc, const TbType *tb, const TinyDasNet *nn,
                      double safetyMargin, RngMode mode, PlacementList &pl,
                      bool alreadyGrounded = false,
                      InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  Ply2HybridEval20 res{};
  if (nextPiece < 0 || nextPiece >= NUM_PIECES) {
    return res;
  }
  findPlacements(b20, tucks, nextPiece, gravity, pl, inputSpeed);
  if (pl.count == 0) {
    return res;
  }
  res.hasMove = true;

  const bool hasTb = (tb != nullptr && tb->isLoaded());
  const bool hasNn = (nn != nullptr && nn->isLoaded() && nn->playMode == PlayMode::NextBox);
  const bool finiteMargin = std::isfinite(safetyMargin);
  const double clampedMargin = finiteMargin ? std::max(0.0, safetyMargin) : 0.0;
  const bool needOutNn = hasNn && (!alreadyGrounded || finiteMargin);
  const double tieEps = 1e-12;

  uint16_t after2[BOARD_ROWS];
  float tbRow[NUM_PIECES];
  double bestGrounded = -std::numeric_limits<double>::infinity();
  double bestAllOut = -std::numeric_limits<double>::infinity();
  double bestTbOnly = -std::numeric_limits<double>::infinity();
  bool bestGroundedTb = false;
  CompactPlacement bestGroundedMove{};
  CompactPlacement bestAllOutMove{};
  uint8_t bestGroundedLc = 0;
  uint8_t bestAllOutLc = 0;

  for (int i = 0; i < pl.count; ++i) {
    const CompactPlacement &p = pl.data[i];
    const uint8_t lc2 = applyPlacement20(b20, nextPiece, p.rot, p.x, p.y, after2);
    const double rew2 = REWARD_NORM_TETRIS[lc2];
    const double dFac2 = disc.f[lc2];
    const int sr =
        (lc2 == 0)
            ? std::max(0, std::min(static_cast<int>(b20.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;
    BoardKey key2{};
    bool hitTb = false;
    double qGrounded = rew2;
    double qAllOut = rew2;

    if (hasTb && encodeBoardKey(after2, key2, sr) && tb->lookup(key2, tbRow)) {
      double evTb = 0.0;
      for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
        evTb += pieceTransitionProb(mode, nextPiece, p3) * static_cast<double>(tbRow[p3]);
      }
      hitTb = true;
      res.anyInTb = true;
      qGrounded = rew2 + dFac2 * evTb;
      qAllOut = qGrounded;
      if (qGrounded > bestTbOnly) {
        bestTbOnly = qGrounded;
      }
    } else if (needOutNn) {
      const double evNn = nn->evalNextPieceExpected(after2, mode, nextPiece);
      qAllOut = rew2 + dFac2 * evNn;
      qGrounded = finiteMargin ? (rew2 + dFac2 * std::max(0.0, evNn - clampedMargin)) : rew2;
    }

    if (i == 0 || qGrounded > bestGrounded + tieEps) {
      bestGrounded = qGrounded;
      bestGroundedTb = hitTb;
      bestGroundedMove = p;
      bestGroundedLc = lc2;
    } else if (std::abs(qGrounded - bestGrounded) <= tieEps && hitTb && !bestGroundedTb) {
      bestGrounded = qGrounded;
      bestGroundedTb = true;
      bestGroundedMove = p;
      bestGroundedLc = lc2;
    }
    if (i == 0 || qAllOut > bestAllOut) {
      bestAllOut = qAllOut;
      bestAllOutMove = p;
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
  return res;
}

template <typename TbType>
inline Ply2HybridEval20
bestReplyHybrid2Ply20(const uint16_t rows[BOARD_ROWS], int nextPiece, int gravity, double gamma,
                      const TbType *tb, const TinyDasNet *nn, double safetyMargin, RngMode mode,
                      PlacementList &pl, DiscountMode discountMode = DiscountMode::PerPiece,
                      bool alreadyGrounded = false,
                      InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  if (nextPiece < 0 || nextPiece >= NUM_PIECES) {
    return Ply2HybridEval20{};
  }
  const Board20 b20 = Board20::fromRows(rows);
  const TuckSetupInfo tucks = computeTuckSetupInfo(b20);
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);
  return bestReplyHybrid2Ply20(b20, tucks, nextPiece, gravity, disc, tb, nn, safetyMargin, mode, pl,
                               alreadyGrounded, inputSpeed);
}

inline double bestReplyNn3PlyTopK20(const uint16_t afterRows[BOARD_ROWS], int nextPiece,
                                    int gravity, double gamma, const TinyDasNet &net, RngMode mode,
                                    int topK = NN_DEFAULT_3PLY_TOPK,
                                    DiscountMode discountMode = DiscountMode::PerPiece,
                                    InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  if (!net.isLoaded()
      || net.playMode != PlayMode::NextBox
      || nextPiece < 0
      || nextPiece >= NUM_PIECES) {
    return 0.0;
  }
  const Board20 b2 = Board20::fromRows(afterRows);
  PlacementList pl2;
  findPlacements(b2, nextPiece, gravity, pl2, inputSpeed);
  if (pl2.count == 0) {
    return 0.0;
  }
  if (topK <= 0) {
    return bestReplyNn2Ply20(afterRows, nextPiece, gravity, gamma, net, mode, pl2, discountMode,
                             inputSpeed);
  }
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);

  struct Ply2Cand {
    double sc;
    int idx;
    uint8_t lc;
    uint16_t rows[BOARD_ROWS];
  };
  Ply2Cand cands[MAX_PLACEMENTS];
  for (int i = 0; i < pl2.count; ++i) {
    const CompactPlacement &p = pl2.data[i];
    cands[i].idx = i;
    cands[i].lc = applyPlacement20(b2, nextPiece, p.rot, p.x, p.y, cands[i].rows);
    cands[i].sc = REWARD_NORM_TETRIS[cands[i].lc]
                  + disc.f[cands[i].lc] * net.evalNextPieceExpected(cands[i].rows, mode, nextPiece);
  }
  const int keep = std::min(pl2.count, topK);
  if (keep < pl2.count) {
    std::partial_sort(cands, cands + keep, cands + pl2.count,
                      [](const Ply2Cand &a, const Ply2Cand &b) {
                        return (a.sc != b.sc) ? (a.sc > b.sc) : (a.idx < b.idx);
                      });
  }

  PlacementList pl3;
  double best2 = -std::numeric_limits<double>::infinity();
  for (int k = 0; k < keep; ++k) {
    double expPly3 = 0.0;
    for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
      const double b3 = bestReplyNn2Ply20(cands[k].rows, p3, gravity, gamma, net, mode, pl3,
                                          discountMode, inputSpeed);
      expPly3 += pieceTransitionProb(mode, nextPiece, p3) * b3;
    }
    const double sc2 = REWARD_NORM_TETRIS[cands[k].lc] + disc.f[cands[k].lc] * expPly3;
    if (sc2 > best2) {
      best2 = sc2;
    }
  }
  return best2;
}

} // namespace detail

inline double scoreMoveNn1Ply20(const uint16_t afterRows[BOARD_ROWS], uint8_t linesCleared,
                                int nextPiece, int gravity, double gamma, const TinyDasNet &net,
                                DiscountMode discountMode = DiscountMode::PerPiece,
                                InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  const double r1 = REWARD_NORM_TETRIS[linesCleared];
  if (!net.isLoaded()
      || net.playMode != PlayMode::NextBox
      || nextPiece < 0
      || nextPiece >= NUM_PIECES) {
    return r1;
  }
  const Board20 b20 = Board20::fromRows(afterRows);
  if (!hasAnyLegalMove(b20, nextPiece, gravity, inputSpeed)) {
    return r1;
  }
  const double dFac = stepDiscount20(gamma, discountMode, linesCleared);
  return r1 + dFac * std::max(0.0, static_cast<double>(net.evalPiece(afterRows, nextPiece)));
}

inline double scoreMoveNn2Ply20(const uint16_t afterRows[BOARD_ROWS], uint8_t linesCleared,
                                int nextPiece, int gravity, double gamma, const TinyDasNet &net,
                                RngMode mode, DiscountMode discountMode = DiscountMode::PerPiece,
                                InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  const double r1 = REWARD_NORM_TETRIS[linesCleared];
  if (!net.isLoaded()
      || net.playMode != PlayMode::NextBox
      || nextPiece < 0
      || nextPiece >= NUM_PIECES) {
    return r1;
  }
  PlacementList pl2;
  const double dFac = stepDiscount20(gamma, discountMode, linesCleared);
  return r1
         + dFac
               * detail::bestReplyNn2Ply20(afterRows, nextPiece, gravity, gamma, net, mode, pl2,
                                           discountMode, inputSpeed);
}

inline double scoreMoveNn3PlyTopK20(const uint16_t afterRows[BOARD_ROWS], uint8_t linesCleared,
                                    int nextPiece, int gravity, double gamma, const TinyDasNet &net,
                                    RngMode mode, int topK = NN_DEFAULT_3PLY_TOPK,
                                    DiscountMode discountMode = DiscountMode::PerPiece,
                                    InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  const double r1 = REWARD_NORM_TETRIS[linesCleared];
  if (!net.isLoaded()
      || net.playMode != PlayMode::NextBox
      || nextPiece < 0
      || nextPiece >= NUM_PIECES) {
    return r1;
  }
  const double dFac = stepDiscount20(gamma, discountMode, linesCleared);
  return r1
         + dFac
               * detail::bestReplyNn3PlyTopK20(afterRows, nextPiece, gravity, gamma, net, mode,
                                               topK, discountMode, inputSpeed);
}

inline double scoreMoveNn20(const uint16_t afterRows[BOARD_ROWS], uint8_t linesCleared,
                            int nextPiece, int gravity, double gamma, const TinyDasNet &net,
                            RngMode mode, NnSearchConfig20 cfg = {},
                            DiscountMode discountMode = DiscountMode::PerPiece,
                            InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  if (cfg.ply >= 3) {
    return scoreMoveNn3PlyTopK20(afterRows, linesCleared, nextPiece, gravity, gamma, net, mode,
                                 cfg.topK, discountMode, inputSpeed);
  }
  if (cfg.ply == 2) {
    return scoreMoveNn2Ply20(afterRows, linesCleared, nextPiece, gravity, gamma, net, mode,
                             discountMode, inputSpeed);
  }
  return scoreMoveNn1Ply20(afterRows, linesCleared, nextPiece, gravity, gamma, net, discountMode,
                           inputSpeed);
}

struct HybridMoveChoice20 {
  bool found = false;
  CompactPlacement placement = {};
  uint8_t linesCleared = 0;
  uint16_t afterRows[BOARD_ROWS] = {};
  BoardKey afterKey = EMPTY_KEY;
  bool afterFitsKey = false;
  bool chosenInTb = false;
  bool usedAllOutFallback = false;
  bool usedPly3 = false;
  bool anyPly1InTb = false;
  uint16_t numLegalMoves = 0;
  double score = 0.0;
};

// Calibrated Partial-OUT Hybrid TB + NNUE move selector:
//   - Pass 1: TB lookup across all legal placements.
//   - For ply == 2 (and selective ply == 3 when a TB is loaded): out-of-TB ply-1 moves expand
//     nextPiece and check ply-2 leaves against the TB first (OUT -> TB2 re-entry, zero margin).
//     Selective ply == 3 then upgrades to 3-ply Top-K NN search only on AllOut turns (no ply-1 or
//     ply-2 TB hit) or high-risk turns (maxH >= minHeight || holes >= minHoles) for competitive
//     ungrounded OUT moves, flooring against any exact ply-2 TB re-entry (bestTbOnly).
//   - For ply == 1 or unconditional ply == 3 (Always): if ALL ply-1 moves exit TB, rank directly
//     via NN without margin clamping; otherwise in-TB scores r + gamma * V_tb and out-of-TB scores
//     r + gamma * max(0, estCont - margin) when margin is finite (in-TB wins ties).
template <typename TbType>
inline HybridMoveChoice20
chooseHybridMove20(const Board20 &board, int curPiece, int nextPiece, int gravity, double gamma,
                   const TbType *tb, const TinyDasNet *nn, double safetyMargin, RngMode rngMode,
                   NnSearchConfig20 outCfg = {}, DiscountMode discountMode = DiscountMode::PerPiece,
                   InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  HybridMoveChoice20 out{};
  if (curPiece < 0
      || curPiece >= NUM_PIECES
      || nextPiece < 0
      || nextPiece >= NUM_PIECES
      || (nn != nullptr && (nn->isFiniteHorizon() || nn->playMode != PlayMode::NextBox))) {
    return out;
  }
  PlacementList pl;
  findPlacements(board, curPiece, gravity, pl, inputSpeed);
  if (pl.count == 0) {
    return out;
  }

  const bool hasTb = (tb != nullptr && tb->isLoaded());
  const bool hasNn = (nn != nullptr && nn->isLoaded() && nn->playMode == PlayMode::NextBox);
  const bool allowPartialOut = hasNn && std::isfinite(safetyMargin);
  const double clampedMargin = allowPartialOut ? std::max(0.0, safetyMargin) : 0.0;
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);

  struct CandMeta {
    uint8_t lc;
    uint8_t fitsKey;
    uint8_t inTb;
    float tbVal;
    BoardKey key;
    uint16_t rows[BOARD_ROWS];
    detail::Ply2HybridEval20 ply2;
  };
  CandMeta metas[MAX_PLACEMENTS];
  bool anyInTb = false;
  double bestInTbQ = -std::numeric_limits<double>::infinity();

  for (int i = 0; i < pl.count; ++i) {
    const CompactPlacement &p = pl.data[i];
    auto &cm = metas[i];
    cm.lc = applyPlacement20(board, curPiece, p.rot, p.x, p.y, cm.rows);
    const int startRow =
        (cm.lc == 0)
            ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;
    cm.fitsKey = static_cast<uint8_t>(encodeBoardKey(cm.rows, cm.key, startRow) ? 1 : 0);
    cm.inTb = 0;
    cm.tbVal = 0.0f;
    if (hasTb && cm.fitsKey) {
      float v = 0.0f;
      if (tb->lookupPiece(cm.key, nextPiece, v)) {
        cm.inTb = 1;
        cm.tbVal = v;
        anyInTb = true;
        const double q = REWARD_NORM_TETRIS[cm.lc] + disc.f[cm.lc] * static_cast<double>(v);
        if (q > bestInTbQ)
          bestInTbQ = q;
      }
    }
  }

  // For ply == 2 (and selective ply >= 3 with a loaded TB), expand out-of-TB ply-1 moves and check
  // ply-2 leaves against the TB first so temporary overhangs/tucks resolved by nextPiece re-enter
  // the TB with exact value (no margin). Selective ply >= 3 then upgrades only when triggered.
  if (outCfg.usesPly2HybridPath(hasTb)) {
    bool anyTbGrounded = anyInTb;
    PlacementList pl2;
    for (int i = 0; i < pl.count; ++i) {
      auto &cm = metas[i];
      if (!cm.inTb) {
        cm.ply2 =
            detail::bestReplyHybrid2Ply20(cm.rows, nextPiece, gravity, gamma, tb, nn, safetyMargin,
                                          rngMode, pl2, discountMode, anyTbGrounded, inputSpeed);
        if (cm.ply2.anyInTb) {
          anyTbGrounded = true;
        }
      }
    }

    const double tieEps = 1e-12;
    int bestIdx = 0;
    double bestQ = -std::numeric_limits<double>::infinity();
    bool bestGrounded = false;
    bool bestDirectTb = false;
    auto considerCandidate = [&](int idx, double q, bool grounded, bool directTb) {
      const bool strictlyBetter = (idx == 0 || q > bestQ + tieEps);
      const bool tieBetter = !strictlyBetter
                             && (std::abs(q - bestQ) <= tieEps)
                             && ((grounded && !bestGrounded)
                                 || (directTb && !bestDirectTb && grounded == bestGrounded));
      if (strictlyBetter || tieBetter) {
        bestIdx = idx;
        bestQ = q;
        bestGrounded = grounded;
        bestDirectTb = directTb;
      }
    };

    double bestTbGroundedQ = bestInTbQ;
    for (int i = 0; i < pl.count; ++i) {
      const auto &cm = metas[i];
      const double rew = REWARD_NORM_TETRIS[cm.lc];
      const double dFac = disc.f[cm.lc];
      double q = rew;
      bool grounded = false;
      bool directTb = false;
      if (cm.inTb) {
        q += dFac * static_cast<double>(cm.tbVal);
        grounded = true;
        directTb = true;
      } else {
        q += dFac * (anyTbGrounded ? cm.ply2.bestIfTbGrounded : cm.ply2.bestIfAllOut);
        grounded = anyTbGrounded && cm.ply2.bestGroundedFromTb;
        if (cm.ply2.anyInTb) {
          const double tbOnlyQ = rew + dFac * cm.ply2.bestTbOnly;
          if (tbOnlyQ > bestTbGroundedQ) {
            bestTbGroundedQ = tbOnlyQ;
          }
        }
      }
      considerCandidate(i, q, grounded, directTb);
    }

    bool usedPly3 = false;
    if (outCfg.ply >= 3 && hasNn) {
      const bool isHighRisk = outCfg.isPly3HighRisk(board);
      if (!anyTbGrounded) {
        const double bestPly2Q = bestQ;
        int best3Idx = -1;
        double best3Q = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < pl.count; ++i) {
          const auto &cm = metas[i];
          const double rew = REWARD_NORM_TETRIS[cm.lc];
          const double dFac = disc.f[cm.lc];
          const double ply2Q = rew + dFac * cm.ply2.bestIfAllOut;
          if (ply2Q + NN_3PLY_PRESCREEN_SLACK < bestPly2Q) {
            continue;
          }
          double est3 = 0.0;
          if (cm.ply2.hasMove) {
            usedPly3 = true;
            est3 = detail::bestReplyNn3PlyTopK20(cm.rows, nextPiece, gravity, gamma, *nn, rngMode,
                                                 outCfg.topK, discountMode, inputSpeed);
          }
          const double q = rew + dFac * est3;
          if (best3Idx < 0 || q > best3Q) {
            best3Idx = i;
            best3Q = q;
          }
        }
        if (best3Idx >= 0) {
          bestIdx = best3Idx;
          bestQ = best3Q;
        }
      } else if (isHighRisk && allowPartialOut) {
        // Re-evaluate competitive ungrounded OUT moves in a single zero-stack pass. Prescreen
        // strictly against bestTbGroundedQ so an optimistic 2-ply NN spike cannot prune a rival.
        bestIdx = 0;
        bestQ = -std::numeric_limits<double>::infinity();
        bestGrounded = false;
        bestDirectTb = false;
        for (int i = 0; i < pl.count; ++i) {
          const auto &cm = metas[i];
          const double rew = REWARD_NORM_TETRIS[cm.lc];
          const double dFac = disc.f[cm.lc];
          double q = rew;
          bool grounded = false;
          bool directTb = false;
          if (cm.inTb) {
            q += dFac * static_cast<double>(cm.tbVal);
            grounded = true;
            directTb = true;
          } else {
            const double ply2Q = rew + dFac * cm.ply2.bestIfTbGrounded;
            if (!cm.ply2.bestGroundedFromTb
                && cm.ply2.hasMove
                && ply2Q + NN_3PLY_PRESCREEN_SLACK >= bestTbGroundedQ) {
              usedPly3 = true;
              const double est3 =
                  detail::bestReplyNn3PlyTopK20(cm.rows, nextPiece, gravity, gamma, *nn, rngMode,
                                                outCfg.topK, discountMode, inputSpeed);
              double cont = std::max(0.0, est3 - clampedMargin);
              // 3-ply NN leaves skip TB lookup, so floor against any exact ply-2 TB re-entry.
              if (cm.ply2.anyInTb && cm.ply2.bestTbOnly >= cont - tieEps) {
                cont = cm.ply2.bestTbOnly;
                grounded = true;
              }
              q = rew + dFac * cont;
            } else {
              q = ply2Q;
              grounded = cm.ply2.bestGroundedFromTb;
            }
          }
          considerCandidate(i, q, grounded, directTb);
        }
      }
    }

    const auto &cm = metas[bestIdx];
    out.found = true;
    out.placement = pl.data[bestIdx];
    out.linesCleared = cm.lc;
    std::memcpy(out.afterRows, cm.rows, sizeof(out.afterRows));
    out.afterKey = cm.key;
    out.afterFitsKey = (cm.fitsKey != 0);
    out.chosenInTb = (cm.inTb != 0);
    out.usedAllOutFallback = !anyTbGrounded;
    out.usedPly3 = usedPly3;
    out.anyPly1InTb = anyInTb;
    out.numLegalMoves = static_cast<uint16_t>(pl.count);
    out.score = bestQ;
    return out;
  }

  if (!anyInTb) {
    int bestIdx = 0;
    double bestSc = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < pl.count; ++i) {
      const auto &cm = metas[i];
      const double sc = hasNn ? scoreMoveNn20(cm.rows, cm.lc, nextPiece, gravity, gamma, *nn,
                                              rngMode, outCfg, discountMode, inputSpeed)
                              : REWARD_NORM_TETRIS[cm.lc];
      if (i == 0 || sc > bestSc) {
        bestSc = sc;
        bestIdx = i;
      }
    }
    const auto &cm = metas[bestIdx];
    out.found = true;
    out.placement = pl.data[bestIdx];
    out.linesCleared = cm.lc;
    std::memcpy(out.afterRows, cm.rows, sizeof(out.afterRows));
    out.afterKey = cm.key;
    out.afterFitsKey = (cm.fitsKey != 0);
    out.chosenInTb = false;
    out.usedAllOutFallback = true;
    out.usedPly3 = (hasNn && outCfg.ply >= 3);
    out.anyPly1InTb = false;
    out.numLegalMoves = static_cast<uint16_t>(pl.count);
    out.score = bestSc;
    return out;
  }

  const double tieEps = allowPartialOut ? 1e-12 : 0.0;
  int bestIdx = 0;
  double bestQ = -std::numeric_limits<double>::infinity();
  bool bestInTb = false;
  bool usedPly3 = false;

  for (int i = 0; i < pl.count; ++i) {
    const auto &cm = metas[i];
    const double rew = REWARD_NORM_TETRIS[cm.lc];
    const double dFac = disc.f[cm.lc];
    double q = rew;
    if (cm.inTb) {
      q += dFac * static_cast<double>(cm.tbVal);
    } else if (allowPartialOut) {
      double estCont = 0.0;
      if (outCfg.ply >= 3) {
        PlacementList pl2;
        const double est2 = detail::bestReplyNn2Ply20(cm.rows, nextPiece, gravity, gamma, *nn,
                                                      rngMode, pl2, discountMode, inputSpeed);
        if (rew + dFac * std::max(0.0, est2 - clampedMargin) + NN_3PLY_PRESCREEN_SLACK
            < bestInTbQ) {
          estCont = est2;
        } else {
          usedPly3 = true;
          estCont = detail::bestReplyNn3PlyTopK20(cm.rows, nextPiece, gravity, gamma, *nn, rngMode,
                                                  outCfg.topK, discountMode, inputSpeed);
        }
      } else {
        const Board20 bAfter = Board20::fromRows(cm.rows);
        if (hasAnyLegalMove(bAfter, nextPiece, gravity, inputSpeed)) {
          estCont = std::max(0.0, static_cast<double>(nn->evalPiece(cm.rows, nextPiece)));
        }
      }
      q += dFac * std::max(0.0, estCont - clampedMargin);
    }

    if (i == 0 || q > bestQ + tieEps) {
      bestIdx = i;
      bestQ = q;
      bestInTb = (cm.inTb != 0);
    } else if (std::abs(q - bestQ) <= tieEps && allowPartialOut && cm.inTb && !bestInTb) {
      bestIdx = i;
      bestQ = q;
      bestInTb = true;
    }
  }

  const auto &cm = metas[bestIdx];
  out.found = true;
  out.placement = pl.data[bestIdx];
  out.linesCleared = cm.lc;
  std::memcpy(out.afterRows, cm.rows, sizeof(out.afterRows));
  out.afterKey = cm.key;
  out.afterFitsKey = (cm.fitsKey != 0);
  out.chosenInTb = bestInTb;
  out.usedAllOutFallback = false;
  out.usedPly3 = usedPly3;
  out.anyPly1InTb = true;
  out.numLegalMoves = static_cast<uint16_t>(pl.count);
  out.score = bestQ;
  return out;
}

// Returns true iff `rows` has 0 holes and max stack height <= `maxH` (in [0, BOARD_ROWS]).
inline bool isCleanLowBoard20(const uint16_t rows[BOARD_ROWS], int maxH) noexcept {
  if (maxH < 0)
    return false;
  const int minAllowedRow = BOARD_ROWS - std::min(BOARD_ROWS, maxH);
  uint16_t seenFilled = 0U;
  for (int r = 0; r < BOARD_ROWS; ++r) {
    const uint16_t mask = static_cast<uint16_t>(rows[r] & FULL_ROW_MASK);
    if (r < minAllowedRow && mask != 0U)
      return false;
    if ((seenFilled & static_cast<uint16_t>(~mask)) != 0U)
      return false;
    seenFilled = static_cast<uint16_t>(seenFilled | mask);
  }
  return true;
}

// Frozen neural soft-boundary evaluator for solve20MPI and evaluateSoftBoundaryMC20:
// Returns conservative B(b', n) = max(0, scale * estCont(b', n) - m) across all 7 next pieces
// in 1-ply mode, or max(0, estCont(b', n) - m) in 2-ply mode (`scale` must be 1.0 when `use2Ply`
// is true). When `cleanMargin >= 0`, 0-hole boards with height <= `cleanMaxH` use `cleanMargin`;
// all other boards (or when `cleanMargin < 0`) use `margin`.
struct NnSoftBoundaryEval20 {
  static constexpr bool enabled = true;
  const TinyDasNet *net = nullptr;
  double margin = 0.6;
  double cleanMargin = -1.0; // Finite < 0 disables clean tier; otherwise must satisfy [0, margin]
  double scale =
      1.0; // Multiplier in (0, 1.0] applied to 1-ply continuations; must be 1.0 if use2Ply
  double gamma = 0.995;
  int cleanMaxH = 12; // Max stack height in [0, BOARD_ROWS] eligible for `cleanMargin`
  int gravity = GRAVITY_L19;
  InputSpeed inputSpeed = InputSpeed::Hz10;
  DiscountMode discountMode = DiscountMode::PerPiece;
  RngMode rngMode = RngMode::Nes;
  bool use2Ply = false;

  void evalRow(const uint16_t afterRows[BOARD_ROWS], double outCont[NUM_PIECES]) const noexcept {
    assert(!use2Ply || scale == 1.0);
    const bool cleanEnabled = (cleanMargin >= 0.0);
    if (net == nullptr
        || !net->isLoaded()
        || net->playMode != PlayMode::NextBox
        || net->isFiniteHorizon()
        || !std::isfinite(margin)
        || margin < 0.0
        || !std::isfinite(cleanMargin)
        || (cleanEnabled && (cleanMargin > margin || cleanMaxH < 0 || cleanMaxH > BOARD_ROWS))
        || !std::isfinite(scale)
        || scale <= 0.0
        || scale > 1.0
        || (use2Ply && scale != 1.0)) {
      for (int n = 0; n < NUM_PIECES; ++n)
        outCont[n] = 0.0;
      return;
    }
    const double m =
        (cleanEnabled && cleanMargin < margin && isCleanLowBoard20(afterRows, cleanMaxH))
            ? cleanMargin
            : margin;
    if (use2Ply) {
      PlacementList pl2;
      for (int n = 0; n < NUM_PIECES; ++n) {
        const double est = detail::bestReplyNn2Ply20(afterRows, n, gravity, gamma, *net, rngMode,
                                                     pl2, discountMode, inputSpeed);
        outCont[n] = (std::isfinite(est) && est > m) ? (est - m) : 0.0;
      }
      return;
    }
    float v[NUM_PIECES];
    net->evalAll(afterRows, v);
    // When rows 0..2 are completely empty (~95% of boards), every piece trivially has a legal spawn
    // placement, avoiding Board20::fromRows + 7x hasAnyLegalMove.
    const bool topClear = ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
    if (topClear) {
      for (int n = 0; n < NUM_PIECES; ++n) {
        const double pred = scale * static_cast<double>(v[n]);
        outCont[n] = (std::isfinite(pred) && pred > m) ? (pred - m) : 0.0;
      }
      return;
    }
    const Board20 bAfter = Board20::fromRows(afterRows);
    for (int n = 0; n < NUM_PIECES; ++n) {
      const double pred = scale * static_cast<double>(v[n]);
      if (!std::isfinite(pred) || pred <= m || !hasAnyLegalMove(bAfter, n, gravity, inputSpeed)) {
        outCont[n] = 0.0;
      } else {
        outCont[n] = pred - m;
      }
    }
  }
};

// ---------------- On-Policy Distillation Dataset & 4-Part Multi-Task Trainer ----------------

struct LabeledMoveCand20 {
  std::array<uint16_t, BOARD_ROWS> afterRows{};
  uint8_t linesCleared = 0;
  // Net output supervised by childValTarget / ranked by qStar. NN_OUT_IDX_NEXT_PIECE selects the
  // 7-value output of the decision's nextPiece (NextBox only); otherwise must be < outDim.
  uint8_t outIdx = NN_OUT_IDX_NEXT_PIECE;
  // False for exact-terminal clears (L' >= terminalLines) so child Huber skips post-cap boards
  // while Boltzmann ranking still compares against their exact terminal reward.
  bool superviseChildVal = true;
  bool isTerminal = false;     // True for exact top-out / unrepresentable terminal children
  double qStar = 0.0;          // r_m + contScale * V_tb(b', ...) (or r_m for terminal/top-out)
  double childValTarget = 0.0; // V_tb(b', ...) (or 0.0 for ply-2 top-out)
};
static_assert(sizeof(LabeledMoveCand20) == 64, "Keep LabeledMoveCand20 compact at 64 bytes");

struct LabeledDecision20 {
  std::array<uint16_t, BOARD_ROWS> rows{};
  int curPiece = 0;
  int nextPiece = 0;
  int lineCount = -1;    // Line count L >= 0 for finite-horizon decisions (-1 stationary)
  int terminalLines = 0; // Terminal line cap (e.g. 230) when hasHorizon is true
  bool boardInTb = false;
  bool hasRankingSignal = true;  // False for pure-terminal top-out supervision (childVal loss only)
  bool hasHorizon = false;       // True: pass horizon/childHorizon & use stepRew/stepContScale
  uint8_t vStarDim = NUM_PIECES; // Number of valid parent vStar entries (7 or 7 * numDasBuckets)
  float sampleWeight = 1.0f;     // Non-negative decision gradient/loss multiplier (0 skips sample)
  std::array<float, NN_HORIZON_DIM> horizon{}; // Parent horizon features [269..271, v4:335]
  // Per-line-clear (lc in 0..4) reward and continuation scale when hasHorizon is true:
  //   SRNNF001: stepRew = rew / E(L), stepContScale = E(L+lc) / E(L) (0 past terminal)
  //   SRNNF002: stepRew = rew / FH_POINT_UNIT, stepContScale = 1.0 (0 past terminal)
  std::array<double, 5> stepRew{};
  std::array<double, 5> stepContScale{};
  // Parent value targets; first net.outDim entries are supervised (c * K + k for NB; prevPiece
  // 0..6 for NNB).
  std::array<float, NN_MAX_OUT_DIM> vStar{};
  double bestQStar = 0.0;
  std::vector<LabeledMoveCand20> moves;
};
static_assert(sizeof(LabeledDecision20) == 280, "Keep LabeledDecision20 packed at 280 bytes");

namespace detail {

// Output row trained/ranked for candidate `mv` of decision `d` (may be out of range for an
// unvalidated dataset; see validateDecisionOutIdx20).
inline int effectiveOutIdx20(const TinyDasNet &net, const LabeledDecision20 &d,
                             const LabeledMoveCand20 &mv) noexcept {
  return (mv.outIdx == NN_OUT_IDX_NEXT_PIECE) ? net.legacyOutIdx(d.nextPiece)
                                              : static_cast<int>(mv.outIdx);
}

} // namespace detail

// Returns false (with a message) if any decision's sampleWeight, vStarDim (when boardInTb),
// horizon mode (when expectedHorizon >= 0: 0 = stationary, 1 = finite-horizon), or candidate
// outIdx/linesCleared is invalid for a net with `(outDim, playMode)`.
// For PlayMode::NoNextBox, NN_OUT_IDX_NEXT_PIECE is strictly rejected so candidates must set
// explicit `outIdx` (prevPiece slot in [0, 6]).
inline bool validateDecisionOutIdx20(const std::vector<LabeledDecision20> &data, int outDim,
                                     std::string *errOut = nullptr, int expectedHorizon = -1,
                                     PlayMode playMode = PlayMode::NextBox) {
  for (size_t i = 0; i < data.size(); ++i) {
    const auto &d = data[i];
    if (!std::isfinite(d.sampleWeight) || d.sampleWeight < 0.0f) {
      if (errOut) {
        *errOut = "Decision " + std::to_string(i) + " has invalid sampleWeight";
      }
      return false;
    }
    if (expectedHorizon >= 0 && d.hasHorizon != (expectedHorizon != 0)) {
      if (errOut) {
        *errOut = "Decision "
                  + std::to_string(i)
                  + " hasHorizon="
                  + (d.hasHorizon ? "true" : "false")
                  + " does not match expected "
                  + (expectedHorizon != 0 ? "true" : "false");
      }
      return false;
    }
    if (d.hasHorizon && (d.lineCount < 0 || d.terminalLines <= d.lineCount)) {
      if (errOut) {
        *errOut = "Decision "
                  + std::to_string(i)
                  + " has invalid FH lineCount/terminalLines ("
                  + std::to_string(d.lineCount)
                  + "/"
                  + std::to_string(d.terminalLines)
                  + ")";
      }
      return false;
    }
    if (d.boardInTb && static_cast<int>(d.vStarDim) != outDim) {
      if (errOut) {
        *errOut = "Decision "
                  + std::to_string(i)
                  + " has vStarDim "
                  + std::to_string(d.vStarDim)
                  + " != outDim "
                  + std::to_string(outDim);
      }
      return false;
    }
    for (const auto &mv : d.moves) {
      if (mv.linesCleared > 4) {
        if (errOut) {
          *errOut = "Decision "
                    + std::to_string(i)
                    + " has invalid linesCleared "
                    + std::to_string(mv.linesCleared);
        }
        return false;
      }
      if (mv.outIdx == NN_OUT_IDX_NEXT_PIECE && playMode == PlayMode::NoNextBox) {
        if (errOut) {
          *errOut = "Decision "
                    + std::to_string(i)
                    + " uses NN_OUT_IDX_NEXT_PIECE sentinel in NoNextBox mode";
        }
        return false;
      }
      const bool ok = (mv.outIdx == NN_OUT_IDX_NEXT_PIECE)
                          ? (d.nextPiece >= 0 && d.nextPiece < NUM_PIECES)
                          : (static_cast<int>(mv.outIdx) < outDim);
      if (!ok) {
        if (errOut) {
          *errOut = "Decision "
                    + std::to_string(i)
                    + " has candidate outIdx "
                    + std::to_string(mv.outIdx)
                    + " (nextPiece "
                    + std::to_string(d.nextPiece)
                    + ") invalid for outDim "
                    + std::to_string(outDim);
        }
        return false;
      }
    }
  }
  return true;
}

struct DistillSampleConfig20 {
  int numGames = 4000;
  int maxDecisions = 300000;
  int maxPiecesPerGame = 600;
  double recoverFrac = 0.25; // Mild epsilon-recovery rollouts (top-K perturbations)
  double recoverEpsilon = 0.08;
  double dangerFrac =
      0.15; // High-stack/top-out exploration rollouts (uniform random perturbations)
  double dangerEpsilon = 0.35;
  int exploreTopK = 4;
  double rolloutMargin = 0.6; // Margin used when guiding out-of-TB rollout steps with prior NN
  bool includeTerminalOutMoves = true;
  uint64_t baseSeed = 20000000ULL;
  int numThreads = 1;
};

struct DistillDataset20 {
  std::vector<LabeledDecision20> decisions;
  uint64_t totalSteps = 0;
  uint64_t skippedIncomplete = 0;
};

// Deterministic (1T == MT) on-policy trajectory sampler for supervised NNUE distillation.
template <typename TbType>
inline DistillDataset20 sampleDistillDataset20(const TbType &tb, const TinyDasNet *guideNn,
                                               const DistillSampleConfig20 &cfg) {
  DistillDataset20 out{};
  if (!tb.isLoaded()
      || cfg.numGames <= 0
      || cfg.maxDecisions <= 0
      || (guideNn != nullptr
          && guideNn->isLoaded()
          && (guideNn->isFiniteHorizon()
              || guideNn->playMode != PlayMode::NextBox
              || guideNn->inputSpeed != tb.inputSpeed()))) {
    return out;
  }
  const RngMode rngMode = tb.rngMode();
  const int gravity = tb.gravity();
  const InputSpeed inputSpeed = tb.inputSpeed();
  const StepDiscountTable20 disc = StepDiscountTable20::make(tb.gamma(), tb.discountMode());
  const int threads = std::max(1, cfg.numThreads);
  const int dangerMod = std::clamp(static_cast<int>(std::lround(cfg.dangerFrac * 100.0)), 0, 100);
  const int recoverMod =
      std::clamp(static_cast<int>(std::lround(cfg.recoverFrac * 100.0)), 0, 100 - dangerMod);
  const int chunkGames = std::max(32, threads * 4);
  const bool hasGuide = (guideNn != nullptr && guideNn->isLoaded());

  out.decisions.reserve(static_cast<size_t>(cfg.maxDecisions));
  std::vector<std::vector<LabeledDecision20>> perGame(static_cast<size_t>(chunkGames));
  std::vector<uint64_t> perSteps(static_cast<size_t>(chunkGames), 0);
  std::vector<uint64_t> perSkipped(static_cast<size_t>(chunkGames), 0);
  detail::PersistentWorkerPool pool(threads);

  struct RolloutCand {
    double inTbScore;
    double rawNnScore;
    uint16_t rows[BOARD_ROWS];
  };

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
      PlacementList pl;
      uint16_t afterRows[BOARD_ROWS];
      float parentRow[NUM_PIECES];
      std::vector<LabeledMoveCand20> candsBuf;
      candsBuf.reserve(MAX_PLACEMENTS);
      std::vector<RolloutCand> rCands;
      rCands.reserve(MAX_PLACEMENTS);
      int order[MAX_PLACEMENTS];

      while (true) {
        const int local = nextLocal.fetch_add(1, std::memory_order_relaxed);
        if (local >= batchCount)
          break;
        const int g = baseG + local;
        // Bijective interleave (gcd(37, 100) == 1) ensures even small validation prefixes
        // sample the exact configured greedy / recovery / danger mix.
        const int gMod = static_cast<int>((static_cast<uint64_t>(g) * 37ULL) % 100ULL);
        const bool isDanger = (gMod < dangerMod);
        const bool isRecover = (!isDanger && gMod < dangerMod + recoverMod);
        const double eps = isDanger ? cfg.dangerEpsilon : (isRecover ? cfg.recoverEpsilon : 0.0);

        Rng rng(cfg.baseSeed + static_cast<uint64_t>(g) * 1009ULL);
        int curP = rng.sampleOpeningPiece(rngMode);
        int nextP = rng.sampleNextPiece(rngMode, curP);
        Board20 board = Board20::empty();
        auto &gameVec = perGame[static_cast<size_t>(local)];
        uint64_t steps = 0;
        uint64_t skipped = 0;

        for (int step = 0; step < cfg.maxPiecesPerGame; ++step) {
          findPlacements(board, curP, gravity, pl, inputSpeed);
          if (pl.count == 0)
            break;

          // Collect labeled candidate moves (all in-TB moves + exact ply-2 top-out moves).
          double bestQ = -std::numeric_limits<double>::infinity();
          double minQ = std::numeric_limits<double>::infinity();
          bool hasTerminalCand = false;
          candsBuf.clear();
          rCands.clear();
          bool anyInTb = false;

          for (int m = 0; m < pl.count; ++m) {
            const CompactPlacement &p = pl.data[m];
            const uint8_t lc = applyPlacement20(board, curP, p.rot, p.x, p.y, afterRows);
            const double rew = REWARD_NORM_TETRIS[lc];
            const int startRow = (lc == 0)
                                     ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                            static_cast<int>(p.y)))
                                     : 0;
            BoardKey afterKey;
            const bool fitsKey = encodeBoardKey(afterRows, afterKey, startRow);
            float vNext = 0.0f;
            const bool inTb = fitsKey && tb.lookupPiece(afterKey, nextP, vNext);

            const double dFac = disc.f[lc];
            double inTbSc = rew;
            double rawNnSc = rew;
            if (inTb) {
              anyInTb = true;
              const double q = rew + dFac * static_cast<double>(vNext);
              inTbSc = q;
              rawNnSc = q;
              LabeledMoveCand20 cand{};
              std::memcpy(cand.afterRows.data(), afterRows, sizeof(afterRows));
              cand.linesCleared = lc;
              cand.qStar = q;
              cand.childValTarget = static_cast<double>(vNext);
              candsBuf.push_back(cand);
              if (q > bestQ)
                bestQ = q;
              if (q < minQ)
                minQ = q;
            } else {
              const bool topClear =
                  ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
              const bool nextCanPlay =
                  topClear
                  || hasAnyLegalMove(Board20::fromRows(afterRows), nextP, gravity, inputSpeed);
              if (!nextCanPlay) {
                if (cfg.includeTerminalOutMoves) {
                  hasTerminalCand = true;
                  LabeledMoveCand20 cand{};
                  std::memcpy(cand.afterRows.data(), afterRows, sizeof(afterRows));
                  cand.linesCleared = lc;
                  cand.qStar = rew;
                  cand.childValTarget = 0.0;
                  candsBuf.push_back(cand);
                  if (rew > bestQ)
                    bestQ = rew;
                  if (rew < minQ)
                    minQ = rew;
                }
              } else if (hasGuide && fitsKey) {
                const double est =
                    std::max(0.0, static_cast<double>(guideNn->evalPiece(afterRows, nextP)));
                rawNnSc = rew + dFac * est;
                inTbSc = rew + dFac * std::max(0.0, est - cfg.rolloutMargin);
              }
            }

            RolloutCand rc{};
            rc.inTbScore = inTbSc;
            rc.rawNnScore = rawNnSc;
            std::memcpy(rc.rows, afterRows, sizeof(afterRows));
            rCands.push_back(rc);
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
            BoardKey parentKey;
            if (encodeBoardKey(board.rows(), parentKey, board.topNonEmptyRow)
                && tb.lookup(parentKey, parentRow)) {
              sample.boardInTb = true;
              for (int p = 0; p < NUM_PIECES; ++p) {
                sample.vStar[static_cast<size_t>(p)] = parentRow[p];
              }
            }
            sample.bestQStar = bestQ;
            sample.moves.assign(candsBuf.begin(), candsBuf.end());
            gameVec.push_back(std::move(sample));
          }

          // Advance rollout state (all-OUT skips rolloutMargin clamping, matching Partial-OUT).
          const int nCands = static_cast<int>(rCands.size());
          int pick = 0;
          if (eps > 0.0 && nCands > 1 && rng.nextUniform01() < eps) {
            if (isDanger) {
              // Uniform random move in danger-zone games so rollouts climb into H >= 12 and
              // encounter genuine ply-2 top-outs to anchor high-stack NNUE extrapolation.
              pick = rng.nextInt(nCands);
            } else {
              for (int i = 0; i < nCands; ++i)
                order[i] = i;
              const int hi = std::min(nCands, std::max(2, cfg.exploreTopK));
              std::partial_sort(order, order + hi, order + nCands, [&](int a, int b) {
                const double sa = anyInTb ? rCands[static_cast<size_t>(a)].inTbScore
                                          : rCands[static_cast<size_t>(a)].rawNnScore;
                const double sb = anyInTb ? rCands[static_cast<size_t>(b)].inTbScore
                                          : rCands[static_cast<size_t>(b)].rawNnScore;
                return (sa != sb) ? (sa > sb) : (a < b);
              });
              pick = order[1 + rng.nextInt(hi - 1)];
            }
          } else {
            double bestSc = anyInTb ? rCands[0].inTbScore : rCands[0].rawNnScore;
            for (int i = 1; i < nCands; ++i) {
              const double sc = anyInTb ? rCands[static_cast<size_t>(i)].inTbScore
                                        : rCands[static_cast<size_t>(i)].rawNnScore;
              if (sc > bestSc) {
                bestSc = sc;
                pick = i;
              }
            }
          }
          board = Board20::fromRows(rCands[static_cast<size_t>(pick)].rows);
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

struct NnTrainConfig20 {
  int h1 = 128;
  int h2 = 64;
  int epochs = 25;
  int batchSize = 256;
  double lr = 2.0e-3;
  double minLr = 1.0e-4;
  double weightDecay = 1.0e-5;
  double valWeight = 1.0;
  double childValWeight = 1.0;
  double rankWeight = 4.0;
  double huberDelta = 0.5;    // Scaled for normalized Tetris-equivalents
  double overestWeight = 1.0; // Multiplier on positive Huber error (pred > target); 1.0 = symmetric
  double temperature = 0.35;  // Boltzmann move-ranking temperature
  double gamma = 0.995;
  DiscountMode discountMode = DiscountMode::PerPiece;
  PlayMode playMode = PlayMode::NextBox;
  uint32_t featureVersion = NN_FEATURE_VERSION_V2;
  uint8_t level = 0U; // Required in {18, 19, 29} when featureVersion >= 3
  InputSpeed inputSpeed = InputSpeed::Hz10;
  int outDim = NUM_PIECES;          // 7 (NNB or NB 0f) or 7 * K (NB RT/FH)
  bool isHorizonNormalized = false; // True: train/save SRNNF001/SRNNNF01 normalized FH net
  bool isFhRawPoints = false;       // True: train/save SRNNF002 constant-point FH net
  bool selectBestOnVal = true;      // False: retain final epoch weights & skip non-logged val eval
  uint64_t seed = 42ULL;
  int numThreads = 1;
  bool verbose = true;

  bool isFiniteHorizon() const noexcept { return isHorizonNormalized || isFhRawPoints; }
};

struct NnEvalMetrics20 {
  double valMae = 0.0;
  double valRmse = 0.0;
  double top1ExactPct = 0.0;
  double meanRegret = 0.0;
  double valAsymMae = 0.0;

  static NnEvalMetrics20 allNan() noexcept {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {nan, nan, nan, nan, nan};
  }
};

// Height cutoff (with zero holes) separating clean vs. messy/tall boards in calibration stats.
inline constexpr int NN_CALIBRATION_CLEAN_MAX_H = 8;

struct NnCalibrationGroup20 {
  size_t decisions = 0;
  size_t outputs = 0;
  double meanBias = 0.0; // mean(pred - target)
  double mae = 0.0;
  double overestPct = 0.0; // percentage of outputs with pred > target
  double p10 = 0.0;
  double p50 = 0.0;
  double p90 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;

  static NnCalibrationGroup20 allNan() noexcept {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {0, 0, nan, nan, nan, nan, nan, nan, nan, nan};
  }
};

struct NnCalibrationStats20 {
  NnCalibrationGroup20 all{};
  NnCalibrationGroup20 clean{}; // holes == 0 && maxH <= NN_CALIBRATION_CLEAN_MAX_H
  NnCalibrationGroup20 messy{}; // holes > 0 || maxH > NN_CALIBRATION_CLEAN_MAX_H

  static NnCalibrationStats20 allNan() noexcept {
    return {NnCalibrationGroup20::allNan(), NnCalibrationGroup20::allNan(),
            NnCalibrationGroup20::allNan()};
  }
};

namespace detail {

// Per-worker reusable scratch eliminating repeated feature extraction, duplicate forward passes,
// and per-batch heap allocations inside computeBatchSliceLossAndGrad.
struct WorkerTrainScratch {
  std::vector<float> parentA1;
  std::vector<float> parentA2;
  std::vector<double> dA1;
  std::vector<double> dA2;
  std::vector<float> candX;
  std::vector<float> candA1;
  std::vector<float> candA2;
  std::vector<double> predV;
  std::vector<double> predQ;
  std::vector<double> trueQ;
  std::vector<double> probP;
  std::vector<double> probQ;

  void ensureHidden(int h1, int h2) {
    if (static_cast<int>(parentA1.size()) != h1) {
      parentA1.resize(static_cast<size_t>(h1));
      dA1.resize(static_cast<size_t>(h1));
    }
    if (static_cast<int>(parentA2.size()) != h2) {
      parentA2.resize(static_cast<size_t>(h2));
      dA2.resize(static_cast<size_t>(h2));
    }
  }

  void ensureCands(size_t mCnt, int inDim, int h1, int h2) {
    if (predQ.size() < mCnt) {
      predV.resize(mCnt);
      predQ.resize(mCnt);
      trueQ.resize(mCnt);
      probP.resize(mCnt);
      probQ.resize(mCnt);
    }
    const size_t needX = mCnt * static_cast<size_t>(inDim);
    if (candX.size() < needX) {
      candX.resize(needX);
    }
    const size_t needA1 = mCnt * static_cast<size_t>(h1);
    if (candA1.size() < needA1) {
      candA1.resize(needA1);
    }
    const size_t needA2 = mCnt * static_cast<size_t>(h2);
    if (candA2.size() < needA2) {
      candA2.resize(needA2);
    }
  }
};

// Computes 4-part multi-task loss & exact analytical gradient over a slice of decision indices.
// Single feature extraction and single NEON-tiled forward pass per parent/candidate with
// branchless backprop and per-decision sampleWeight scaling.
inline double computeBatchSliceLossAndGrad(const TinyDasNet &net,
                                           const std::vector<LabeledDecision20> &data,
                                           const int *indices, int count,
                                           const NnTrainConfig20 &cfg, std::vector<double> &gradOut,
                                           WorkerTrainScratch &sc) noexcept {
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

  // Accumulates gradients for output rows [oBegin, oEnd) given dLoss/dOutput in dOut (indexed by
  // absolute output row).
  auto backpropCached = [&](const float *__restrict__ feat, const float *__restrict__ a1,
                            const float *__restrict__ a2, const double *dOut, int oBegin,
                            int oEnd) {
    for (int k = 0; k < h2; ++k) {
      dA2Ptr[k] = 0.0;
    }
    for (int p = oBegin; p < oEnd; ++p) {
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
  float parentX[NN_MAX_INPUT_DIM];
  const uint32_t featVer = net.featureVersion;
  const int v3Grav = net.v3Gravity();
  const StepDiscountTable20 disc = StepDiscountTable20::make(cfg.gamma, cfg.discountMode);
  const double invT = 1.0 / std::max(1e-6, cfg.temperature);

  for (int idx = 0; idx < count; ++idx) {
    const LabeledDecision20 &d = data[static_cast<size_t>(indices[idx])];
    const double sw = static_cast<double>(d.sampleWeight);
    if (!(sw > 0.0)) {
      continue;
    }

    // 1. Parent outDim-output Huber value loss (single extract + single forward)
    if (d.boardInTb && cfg.valWeight > 0.0) {
      extractNnFeatures20(d.rows.data(), featVer, parentX, v3Grav,
                          d.hasHorizon ? d.horizon.data() : nullptr, net.inputSpeed);
      net.computeHidden(parentX, sc.parentA1.data(), sc.parentA2.data());
      double dOut[NN_MAX_OUT_DIM] = {};
      const double scale = (sw * cfg.valWeight) / static_cast<double>(outD);
      for (int p = 0; p < outD; ++p) {
        const float pred = b3[p]
                           + dotProduct4(w3 + static_cast<size_t>(p) * static_cast<size_t>(h2),
                                         sc.parentA2.data(), h2);
        double deriv = 0.0;
        const double err =
            static_cast<double>(pred) - static_cast<double>(d.vStar[static_cast<size_t>(p)]);
        totalLoss +=
            scale * asymmetricHuberLossAndGrad(err, cfg.huberDelta, cfg.overestWeight, deriv);
        dOut[p] = scale * deriv;
      }
      backpropCached(parentX, sc.parentA1.data(), sc.parentA2.data(), dOut, 0, outD);
    }

    // 2 & 3 & 4. Candidate-child Huber + Terminal top-out + Boltzmann move-ranking CE
    const size_t mCnt = d.moves.size();
    const bool doRank = (d.hasRankingSignal && mCnt >= 2 && cfg.rankWeight > 0.0);
    size_t childValCount = 0;
    if (cfg.childValWeight > 0.0) {
      for (size_t m = 0; m < mCnt; ++m) {
        if (d.moves[m].superviseChildVal) {
          childValCount++;
        }
      }
    }
    const bool doChildVal = (childValCount > 0 && cfg.childValWeight > 0.0);
    if (doChildVal || doRank) {
      sc.ensureCands(mCnt, inD, h1, h2);
      float childHByLc[5][NN_HORIZON_DIM];
      if (d.hasHorizon) {
        for (int lc = 0; lc <= 4; ++lc) {
          fillFhHorizonFeatures(d.lineCount + lc, d.terminalLines, childHByLc[lc]);
        }
      }

      double maxTrue = -std::numeric_limits<double>::infinity();
      double maxPred = -std::numeric_limits<double>::infinity();
      for (size_t m = 0; m < mCnt; ++m) {
        const auto &mv = d.moves[m];
        const int oi = effectiveOutIdx20(net, d, mv);
        assert(oi >= 0 && oi < outD);
        const double rewTerm =
            d.hasHorizon ? d.stepRew[mv.linesCleared] : REWARD_NORM_TETRIS[mv.linesCleared];
        const double contScale =
            d.hasHorizon ? d.stepContScale[mv.linesCleared] : disc.f[mv.linesCleared];
        const bool needEval = (doChildVal && mv.superviseChildVal) || (doRank && contScale != 0.0);
        double vPred = 0.0;
        if (needEval) {
          float *mx = sc.candX.data() + m * static_cast<size_t>(inD);
          float *ma1 = sc.candA1.data() + m * static_cast<size_t>(h1);
          float *ma2 = sc.candA2.data() + m * static_cast<size_t>(h2);
          extractNnFeatures20(mv.afterRows.data(), featVer, mx, v3Grav,
                              d.hasHorizon ? childHByLc[mv.linesCleared] : nullptr, net.inputSpeed);
          net.computeHidden(mx, ma1, ma2);
          const float *__restrict__ w3Row = w3 + static_cast<size_t>(oi) * static_cast<size_t>(h2);
          vPred = static_cast<double>(b3[oi] + dotProduct4(w3Row, ma2, h2));
        }
        sc.predV[m] = vPred;
        if (doRank) {
          sc.predQ[m] = rewTerm + contScale * vPred;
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
        double sumTrue = 0.0, sumPred = 0.0;
        for (size_t m = 0; m < mCnt; ++m) {
          sc.probP[m] = std::exp((sc.trueQ[m] - maxTrue) * invT);
          sc.probQ[m] = std::exp((sc.predQ[m] - maxPred) * invT);
          sumTrue += sc.probP[m];
          sumPred += sc.probQ[m];
        }
        const double invSumTrue = 1.0 / sumTrue;
        const double invSumPred = 1.0 / sumPred;
        for (size_t m = 0; m < mCnt; ++m) {
          sc.probP[m] *= invSumTrue;
          sc.probQ[m] *= invSumPred;
          if (sc.probP[m] > 1e-15) {
            totalLoss -= effRankWeight * sc.probP[m] * std::log(std::max(1e-15, sc.probQ[m]));
          }
        }
      }

      const double childScale =
          doChildVal ? ((sw * cfg.childValWeight) / static_cast<double>(childValCount)) : 0.0;
      for (size_t m = 0; m < mCnt; ++m) {
        const auto &mv = d.moves[m];
        const double contScale =
            d.hasHorizon ? d.stepContScale[mv.linesCleared] : disc.f[mv.linesCleared];
        double dPiece = 0.0;
        if (doChildVal && mv.superviseChildVal) {
          double deriv = 0.0;
          totalLoss += childScale
                       * asymmetricHuberLossAndGrad(sc.predV[m] - mv.childValTarget, cfg.huberDelta,
                                                    cfg.overestWeight, deriv);
          dPiece += childScale * deriv;
        }
        if (doRank && contScale != 0.0) {
          dPiece += effRankWeight * (sc.probQ[m] - sc.probP[m]) * invT * contScale;
        }
        if (dPiece != 0.0) {
          const int oi = effectiveOutIdx20(net, d, mv);
          double dOut[NN_MAX_OUT_DIM]; // backpropCached only reads [oi, oi + 1)
          dOut[oi] = dPiece;
          backpropCached(sc.candX.data() + m * static_cast<size_t>(inD),
                         sc.candA1.data() + m * static_cast<size_t>(h1),
                         sc.candA2.data() + m * static_cast<size_t>(h2), dOut, oi, oi + 1);
        }
      }
    }
  }
  return totalLoss;
}

inline double computeBatchSliceLossAndGrad(const TinyDasNet &net,
                                           const std::vector<LabeledDecision20> &data,
                                           const int *indices, int count,
                                           const NnTrainConfig20 &cfg,
                                           std::vector<double> &gradOut) noexcept {
  WorkerTrainScratch sc;
  return computeBatchSliceLossAndGrad(net, data, indices, count, cfg, gradOut, sc);
}

inline NnEvalMetrics20 evaluateNnOnDecisions20Unchecked(
    const TinyDasNet &net, const std::vector<LabeledDecision20> &valData, double gamma,
    PersistentWorkerPool *pool = nullptr, DiscountMode discountMode = DiscountMode::PerPiece,
    double overestWeight = 1.0) noexcept {
  NnEvalMetrics20 m{};
  if (!net.isLoaded() || valData.empty()) {
    return m;
  }
  const int threads = (pool != nullptr) ? pool->numThreads() : 1;
  const int outD = net.outDim;
  const uint32_t featVer = net.featureVersion;
  const int v3Grav = net.v3Gravity();
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);

  struct alignas(128) EvalAccum {
    double maeSum = 0.0;
    double sqErrSum = 0.0;
    double asymMaeSum = 0.0;
    uint64_t maeCnt = 0;
    uint64_t exactHits = 0;
    double regretSum = 0.0;
    uint64_t rankCnt = 0;
    bool sawNonFinite = false;
  };
  std::vector<EvalAccum> accs(static_cast<size_t>(threads));

  auto runRange = [&](int tid, size_t begin, size_t end) {
    EvalAccum &a = accs[static_cast<size_t>(tid)];
    float pred[NN_MAX_OUT_DIM];
    float x[NN_MAX_INPUT_DIM];
    for (size_t idx = begin; idx < end; ++idx) {
      const auto &d = valData[idx];
      if (d.boardInTb) {
        net.evalAllOutputs(d.rows.data(), pred, d.hasHorizon ? d.horizon.data() : nullptr);
        for (int p = 0; p < outD; ++p) {
          const double err =
              static_cast<double>(pred[p]) - static_cast<double>(d.vStar[static_cast<size_t>(p)]);
          if (!std::isfinite(err)) {
            a.sawNonFinite = true;
          }
          a.maeSum += std::abs(err);
          a.sqErrSum += err * err;
          a.asymMaeSum += (err > 0.0) ? (overestWeight * err) : (-err);
          a.maeCnt++;
        }
      }
      if (d.hasRankingSignal && d.moves.size() >= 2) {
        float childHByLc[5][NN_HORIZON_DIM];
        if (d.hasHorizon) {
          for (int lc = 0; lc <= 4; ++lc) {
            fillFhHorizonFeatures(d.lineCount + lc, d.terminalLines, childHByLc[lc]);
          }
        }
        int bestIdx = 0;
        double bestSc = -std::numeric_limits<double>::infinity();
        double bestTrueQ = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < d.moves.size(); ++i) {
          const auto &mv = d.moves[i];
          if (mv.qStar > bestTrueQ) {
            bestTrueQ = mv.qStar;
          }
          const double rewTerm =
              d.hasHorizon ? d.stepRew[mv.linesCleared] : REWARD_NORM_TETRIS[mv.linesCleared];
          const double contScale =
              d.hasHorizon ? d.stepContScale[mv.linesCleared] : disc.f[mv.linesCleared];
          double sc = rewTerm;
          if (contScale != 0.0) {
            extractNnFeatures20(mv.afterRows.data(), featVer, x, v3Grav,
                                d.hasHorizon ? childHByLc[mv.linesCleared] : nullptr,
                                net.inputSpeed);
            const float v = net.forwardFeaturesOutput(x, effectiveOutIdx20(net, d, mv));
            sc += contScale * static_cast<double>(v);
          }
          if (!std::isfinite(sc)) {
            a.sawNonFinite = true;
          }
          if (i == 0 || sc > bestSc) {
            bestSc = sc;
            bestIdx = static_cast<int>(i);
          }
        }
        const double reg = std::max(0.0, bestTrueQ - d.moves[static_cast<size_t>(bestIdx)].qStar);
        if (reg <= 1e-5) {
          a.exactHits++;
        }
        a.regretSum += reg;
        a.rankCnt++;
      }
    }
  };

  if (pool != nullptr && valData.size() >= 256) {
    pool->runSubrange(0, valData.size(), 256, runRange);
  } else {
    runRange(0, 0, valData.size());
  }

  double maeSum = 0.0, sqErrSum = 0.0, asymMaeSum = 0.0, regretSum = 0.0;
  uint64_t maeCnt = 0, exactHits = 0, rankCnt = 0;
  bool sawNonFinite = false;
  for (const auto &a : accs) {
    maeSum += a.maeSum;
    sqErrSum += a.sqErrSum;
    asymMaeSum += a.asymMaeSum;
    maeCnt += a.maeCnt;
    exactHits += a.exactHits;
    regretSum += a.regretSum;
    rankCnt += a.rankCnt;
    sawNonFinite = sawNonFinite || a.sawNonFinite;
  }
  if (sawNonFinite) {
    return NnEvalMetrics20::allNan();
  }
  m.valMae = maeCnt ? (maeSum / static_cast<double>(maeCnt)) : 0.0;
  m.valRmse = maeCnt ? std::sqrt(sqErrSum / static_cast<double>(maeCnt)) : 0.0;
  m.valAsymMae = maeCnt ? (asymMaeSum / static_cast<double>(maeCnt)) : 0.0;
  m.top1ExactPct =
      rankCnt ? (100.0 * static_cast<double>(exactHits) / static_cast<double>(rankCnt)) : 0.0;
  m.meanRegret = rankCnt ? (regretSum / static_cast<double>(rankCnt)) : 0.0;
  return m;
}

} // namespace detail

// Parent MAE/RMSE over all net.outDim outputs; ranking scores each candidate with its effective
// output (LabeledMoveCand20::outIdx). Returns NaN metrics if valData has outIdx/vStarDim values
// invalid for net or encounters non-finite outputs.
inline NnEvalMetrics20 evaluateNnOnDecisions20(const TinyDasNet &net,
                                               const std::vector<LabeledDecision20> &valData,
                                               double gamma,
                                               detail::PersistentWorkerPool *pool = nullptr,
                                               DiscountMode discountMode = DiscountMode::PerPiece,
                                               double overestWeight = 1.0) noexcept {
  NnEvalMetrics20 m{};
  if (!net.isLoaded() || valData.empty()) {
    return m;
  }
  if (!std::isfinite(overestWeight)
      || overestWeight < 1.0
      || !validateDecisionOutIdx20(valData, net.outDim, nullptr, net.isFiniteHorizon() ? 1 : 0,
                                   net.playMode)) {
    return NnEvalMetrics20::allNan();
  }
  return detail::evaluateNnOnDecisions20Unchecked(net, valData, gamma, pool, discountMode,
                                                  overestWeight);
}

// Evaluates signed error quantiles (`pred - target`) split by clean (holes == 0 &&
// maxH <= NN_CALIBRATION_CLEAN_MAX_H) vs. messy/tall in-TB validation boards for
// lower-confidence-bound auditing. Returns all-NaN stats if `valData` fails output-index/horizon
// validation (or encounters non-finite predictions), and zeroed stats if `net` is unloaded or
// `valData` is empty.
inline NnCalibrationStats20 evaluateNnCalibration20(const TinyDasNet &net,
                                                    const std::vector<LabeledDecision20> &valData,
                                                    int numThreads = 1) {
  NnCalibrationStats20 stats{};
  if (!net.isLoaded() || valData.empty()) {
    return stats;
  }
  if (!validateDecisionOutIdx20(valData, net.outDim, nullptr, net.isFiniteHorizon() ? 1 : 0,
                                net.playMode)) {
    return NnCalibrationStats20::allNan();
  }
  const int outD = net.outDim;
  const int threads = std::max(1, numThreads);

  struct alignas(128) WorkerCal {
    std::vector<float> cleanErrs;
    std::vector<float> messyErrs;
    size_t cleanDec = 0;
    size_t messyDec = 0;
  };
  std::vector<WorkerCal> workers(static_cast<size_t>(threads));

  auto runRange = [&](int tid, size_t begin, size_t end) {
    WorkerCal &w = workers[static_cast<size_t>(tid)];
    float pred[NN_MAX_OUT_DIM];
    for (size_t idx = begin; idx < end; ++idx) {
      const auto &d = valData[idx];
      if (!d.boardInTb) {
        continue;
      }
      int maxH = 0;
      uint32_t covered = 0U;
      int holes = 0;
      for (int r = 0; r < BOARD_ROWS; ++r) {
        const uint32_t row = static_cast<uint32_t>(d.rows[static_cast<size_t>(r)] & FULL_ROW_MASK);
        if (row != 0U && maxH == 0) {
          maxH = BOARD_ROWS - r;
        }
        holes += __builtin_popcount((~row) & covered);
        covered |= row;
      }
      const bool isClean = (holes == 0 && maxH <= NN_CALIBRATION_CLEAN_MAX_H);
      auto &dst = isClean ? w.cleanErrs : w.messyErrs;
      if (isClean) {
        w.cleanDec++;
      } else {
        w.messyDec++;
      }
      net.evalAllOutputs(d.rows.data(), pred, d.hasHorizon ? d.horizon.data() : nullptr);
      for (int p = 0; p < outD; ++p) {
        dst.push_back(pred[p] - d.vStar[static_cast<size_t>(p)]);
      }
    }
  };

  if (threads > 1 && valData.size() >= 256) {
    detail::PersistentWorkerPool pool(threads);
    pool.runSubrange(0, valData.size(), 256, runRange);
  } else {
    runRange(0, 0, valData.size());
  }

  std::vector<float> cleanErrs, messyErrs, allErrs;
  size_t cleanDec = 0, messyDec = 0;
  for (const auto &w : workers) {
    cleanDec += w.cleanDec;
    messyDec += w.messyDec;
  }
  cleanErrs.reserve(cleanDec * static_cast<size_t>(outD));
  messyErrs.reserve(messyDec * static_cast<size_t>(outD));
  for (const auto &w : workers) {
    cleanErrs.insert(cleanErrs.end(), w.cleanErrs.begin(), w.cleanErrs.end());
    messyErrs.insert(messyErrs.end(), w.messyErrs.begin(), w.messyErrs.end());
  }
  workers.clear();
  workers.shrink_to_fit();

  auto summarizeSorted = [](std::vector<float> &errs, size_t decCount,
                            bool alreadySorted) -> NnCalibrationGroup20 {
    NnCalibrationGroup20 g{};
    g.decisions = decCount;
    g.outputs = errs.size();
    if (errs.empty()) {
      return g;
    }
    double sum = 0.0, absSum = 0.0;
    size_t overCnt = 0;
    for (float e : errs) {
      if (!std::isfinite(e)) {
        NnCalibrationGroup20 bad = NnCalibrationGroup20::allNan();
        bad.decisions = decCount;
        bad.outputs = errs.size();
        return bad;
      }
      const double ed = static_cast<double>(e);
      sum += ed;
      absSum += std::abs(ed);
      if (ed > 0.0) {
        overCnt++;
      }
    }
    if (!alreadySorted) {
      std::sort(errs.begin(), errs.end());
    }
    auto pct = [&](double q) -> double {
      const double pos = q * static_cast<double>(errs.size() - 1);
      const size_t lo = static_cast<size_t>(pos);
      const size_t hi = std::min(errs.size() - 1, lo + 1);
      const double frac = pos - static_cast<double>(lo);
      return static_cast<double>(errs[lo]) * (1.0 - frac) + static_cast<double>(errs[hi]) * frac;
    };
    const double invN = 1.0 / static_cast<double>(errs.size());
    g.meanBias = sum * invN;
    g.mae = absSum * invN;
    g.overestPct = 100.0 * static_cast<double>(overCnt) * invN;
    g.p10 = pct(0.10);
    g.p50 = pct(0.50);
    g.p90 = pct(0.90);
    g.p95 = pct(0.95);
    g.p99 = pct(0.99);
    return g;
  };

  stats.clean = summarizeSorted(cleanErrs, cleanDec, /*alreadySorted=*/false);
  stats.messy = summarizeSorted(messyErrs, messyDec, /*alreadySorted=*/false);
  if ((stats.clean.outputs > 0 && !std::isfinite(stats.clean.meanBias))
      || (stats.messy.outputs > 0 && !std::isfinite(stats.messy.meanBias))) {
    stats.all = NnCalibrationGroup20::allNan();
    stats.all.decisions = cleanDec + messyDec;
    stats.all.outputs = cleanErrs.size() + messyErrs.size();
    return stats;
  }
  allErrs.resize(cleanErrs.size() + messyErrs.size());
  std::merge(cleanErrs.begin(), cleanErrs.end(), messyErrs.begin(), messyErrs.end(),
             allErrs.begin());
  stats.all = summarizeSorted(allErrs, cleanDec + messyDec, /*alreadySorted=*/true);
  return stats;
}

struct NnSplitEvalMetrics20 {
  NnEvalMetrics20 overall{};
  NnEvalMetrics20 midgame{};
  NnEvalMetrics20 endgame{};
  size_t midCount = 0;
  size_t endCount = 0;
};

// Single-pass multi-threaded evaluation splitting decisions by `lineCount >= splitLine` without
// copying `valData`.
inline NnSplitEvalMetrics20
evaluateNnSplitOnDecisions20(const TinyDasNet &net, const std::vector<LabeledDecision20> &valData,
                             double gamma, int splitLine, int numThreads = 1,
                             DiscountMode discountMode = DiscountMode::PerPiece,
                             double overestWeight = 1.0) noexcept {
  NnSplitEvalMetrics20 res{};
  if (!net.isLoaded() || valData.empty()) {
    return res;
  }
  if (!std::isfinite(overestWeight)
      || overestWeight < 1.0
      || !validateDecisionOutIdx20(valData, net.outDim, nullptr, net.isFiniteHorizon() ? 1 : 0,
                                   net.playMode)) {
    res.overall = NnEvalMetrics20::allNan();
    res.midgame = NnEvalMetrics20::allNan();
    res.endgame = NnEvalMetrics20::allNan();
    return res;
  }
  const int threads = std::max(1, numThreads);
  const int outD = net.outDim;
  const uint32_t featVer = net.featureVersion;
  const int v3Grav = net.v3Gravity();
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);

  struct BucketAcc {
    double maeSum = 0.0;
    double sqErrSum = 0.0;
    double asymMaeSum = 0.0;
    uint64_t maeCnt = 0;
    uint64_t exactHits = 0;
    double regretSum = 0.0;
    uint64_t rankCnt = 0;
    size_t decCnt = 0;
    bool sawNonFinite = false;
  };
  struct alignas(128) WorkerAcc {
    BucketAcc b[2]; // 0 = midgame (< splitLine), 1 = endgame (>= splitLine)
  };
  std::vector<WorkerAcc> accs(static_cast<size_t>(threads));
  detail::PersistentWorkerPool pool(threads);

  auto runRange = [&](int tid, size_t begin, size_t end) {
    WorkerAcc &wa = accs[static_cast<size_t>(tid)];
    float pred[NN_MAX_OUT_DIM];
    float x[NN_MAX_INPUT_DIM];
    for (size_t idx = begin; idx < end; ++idx) {
      const auto &d = valData[idx];
      BucketAcc &a = wa.b[(d.lineCount >= splitLine) ? 1 : 0];
      a.decCnt++;
      if (d.boardInTb) {
        net.evalAllOutputs(d.rows.data(), pred, d.hasHorizon ? d.horizon.data() : nullptr);
        for (int p = 0; p < outD; ++p) {
          const double err =
              static_cast<double>(pred[p]) - static_cast<double>(d.vStar[static_cast<size_t>(p)]);
          if (!std::isfinite(err)) {
            a.sawNonFinite = true;
          }
          a.maeSum += std::abs(err);
          a.sqErrSum += err * err;
          a.asymMaeSum += (err > 0.0) ? (overestWeight * err) : (-err);
          a.maeCnt++;
        }
      }
      if (d.hasRankingSignal && d.moves.size() >= 2) {
        float childHByLc[5][NN_HORIZON_DIM];
        if (d.hasHorizon) {
          for (int lc = 0; lc <= 4; ++lc) {
            fillFhHorizonFeatures(d.lineCount + lc, d.terminalLines, childHByLc[lc]);
          }
        }
        int bestIdx = 0;
        double bestSc = -std::numeric_limits<double>::infinity();
        double bestTrueQ = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < d.moves.size(); ++i) {
          const auto &mv = d.moves[i];
          if (mv.qStar > bestTrueQ) {
            bestTrueQ = mv.qStar;
          }
          const double rewTerm =
              d.hasHorizon ? d.stepRew[mv.linesCleared] : REWARD_NORM_TETRIS[mv.linesCleared];
          const double contScale =
              d.hasHorizon ? d.stepContScale[mv.linesCleared] : disc.f[mv.linesCleared];
          double sc = rewTerm;
          if (contScale != 0.0) {
            extractNnFeatures20(mv.afterRows.data(), featVer, x, v3Grav,
                                d.hasHorizon ? childHByLc[mv.linesCleared] : nullptr,
                                net.inputSpeed);
            const float v = net.forwardFeaturesOutput(x, detail::effectiveOutIdx20(net, d, mv));
            sc += contScale * static_cast<double>(v);
          }
          if (!std::isfinite(sc)) {
            a.sawNonFinite = true;
          }
          if (i == 0 || sc > bestSc) {
            bestSc = sc;
            bestIdx = static_cast<int>(i);
          }
        }
        const double reg = std::max(0.0, bestTrueQ - d.moves[static_cast<size_t>(bestIdx)].qStar);
        if (reg <= 1e-5) {
          a.exactHits++;
        }
        a.regretSum += reg;
        a.rankCnt++;
      }
    }
  };

  if (threads > 1 && valData.size() >= 256) {
    pool.runSubrange(0, valData.size(), 256, runRange);
  } else {
    runRange(0, 0, valData.size());
  }

  BucketAcc tot[2];
  for (const auto &wa : accs) {
    for (int bi = 0; bi < 2; ++bi) {
      tot[bi].maeSum += wa.b[bi].maeSum;
      tot[bi].sqErrSum += wa.b[bi].sqErrSum;
      tot[bi].asymMaeSum += wa.b[bi].asymMaeSum;
      tot[bi].maeCnt += wa.b[bi].maeCnt;
      tot[bi].exactHits += wa.b[bi].exactHits;
      tot[bi].regretSum += wa.b[bi].regretSum;
      tot[bi].rankCnt += wa.b[bi].rankCnt;
      tot[bi].decCnt += wa.b[bi].decCnt;
      tot[bi].sawNonFinite = tot[bi].sawNonFinite || wa.b[bi].sawNonFinite;
    }
  }
  auto finalize = [](const BucketAcc &b) -> NnEvalMetrics20 {
    if (b.sawNonFinite) {
      return NnEvalMetrics20::allNan();
    }
    NnEvalMetrics20 m{};
    m.valMae = b.maeCnt ? (b.maeSum / static_cast<double>(b.maeCnt)) : 0.0;
    m.valRmse = b.maeCnt ? std::sqrt(b.sqErrSum / static_cast<double>(b.maeCnt)) : 0.0;
    m.valAsymMae = b.maeCnt ? (b.asymMaeSum / static_cast<double>(b.maeCnt)) : 0.0;
    m.top1ExactPct =
        b.rankCnt ? (100.0 * static_cast<double>(b.exactHits) / static_cast<double>(b.rankCnt))
                  : 0.0;
    m.meanRegret = b.rankCnt ? (b.regretSum / static_cast<double>(b.rankCnt)) : 0.0;
    return m;
  };
  BucketAcc all{};
  all.maeSum = tot[0].maeSum + tot[1].maeSum;
  all.sqErrSum = tot[0].sqErrSum + tot[1].sqErrSum;
  all.asymMaeSum = tot[0].asymMaeSum + tot[1].asymMaeSum;
  all.maeCnt = tot[0].maeCnt + tot[1].maeCnt;
  all.exactHits = tot[0].exactHits + tot[1].exactHits;
  all.regretSum = tot[0].regretSum + tot[1].regretSum;
  all.rankCnt = tot[0].rankCnt + tot[1].rankCnt;
  all.sawNonFinite = tot[0].sawNonFinite || tot[1].sawNonFinite;
  res.overall = finalize(all);
  res.midgame = finalize(tot[0]);
  res.endgame = finalize(tot[1]);
  res.midCount = tot[0].decCnt;
  res.endCount = tot[1].decCnt;
  return res;
}

// Deterministic (1T == MT) multi-task Adam trainer for TinyDasNet across NextBox (stationary & FH)
// and NoNextBox (stationary & FH), featureVersion in {2, 3}, and per-decision sampleWeight.
// Throws std::invalid_argument on any invalid config, level/featureVersion/playMode/warmStart
// mismatch, or dataset outIdx/vStarDim/sampleWeight violation.
inline TinyDasNet trainTinyDasNet(const std::vector<LabeledDecision20> &trainData,
                                  const std::vector<LabeledDecision20> &valData, RngMode rngMode,
                                  const NnTrainConfig20 &cfg,
                                  const TinyDasNet *warmStart = nullptr) {
  if (!isValidNnFeatureVersion(cfg.featureVersion)) {
    throw std::invalid_argument("trainTinyDasNet: invalid featureVersion "
                                + std::to_string(cfg.featureVersion));
  }
  if (!isValidNnHeaderLevel(cfg.level)) {
    throw std::invalid_argument("trainTinyDasNet: invalid level " + std::to_string(cfg.level));
  }
  if (cfg.featureVersion >= NN_FEATURE_VERSION_V3 && !isValidNnSpeedLevel(cfg.level)) {
    throw std::invalid_argument(
        "trainTinyDasNet: featureVersion>=3 requires cfg.level in {18, 19, 29}");
  }
  if (cfg.isHorizonNormalized && cfg.isFhRawPoints) {
    throw std::invalid_argument(
        "trainTinyDasNet: isHorizonNormalized and isFhRawPoints are mutually exclusive");
  }
  if (cfg.isFhRawPoints
      && (cfg.playMode != PlayMode::NextBox || cfg.featureVersion != NN_FEATURE_VERSION_V4)) {
    throw std::invalid_argument(
        "trainTinyDasNet: SRNNF002 (isFhRawPoints) requires NextBox and featureVersion=4");
  }
  if (cfg.h1 <= 0 || cfg.h1 > NN_MAX_HIDDEN_DIM || cfg.h2 <= 0 || cfg.h2 > NN_MAX_HIDDEN_DIM) {
    throw std::invalid_argument("trainTinyDasNet: invalid hidden dimensions");
  }
  if (!isValidNnOutDimForMode(cfg.outDim, cfg.playMode)) {
    throw std::invalid_argument("trainTinyDasNet: invalid outDim "
                                + std::to_string(cfg.outDim)
                                + " for playMode "
                                + playModeName(cfg.playMode));
  }
  if (!std::isfinite(cfg.overestWeight) || cfg.overestWeight < 1.0) {
    throw std::invalid_argument("trainTinyDasNet: overestWeight must be finite and >= 1.0");
  }
  std::string dataErr;
  const int expectedH = cfg.isFiniteHorizon() ? 1 : 0;
  if (!validateDecisionOutIdx20(trainData, cfg.outDim, &dataErr, expectedH, cfg.playMode)
      || !validateDecisionOutIdx20(valData, cfg.outDim, &dataErr, expectedH, cfg.playMode)) {
    throw std::invalid_argument("trainTinyDasNet: " + dataErr);
  }

  TinyDasNet net;
  if (warmStart != nullptr) {
    if (!warmStart->isLoaded() || warmStart->h1 != cfg.h1 || warmStart->h2 != cfg.h2) {
      throw std::invalid_argument("trainTinyDasNet: warmStart is unloaded or h1/h2 mismatch");
    }
    if (warmStart->playMode != cfg.playMode) {
      throw std::invalid_argument("trainTinyDasNet: warmStart playMode does not match cfg");
    }
    if (warmStart->featureVersion != cfg.featureVersion) {
      throw std::invalid_argument(
          "trainTinyDasNet: warmStart featureVersion does not match cfg (call expandV2ToV3() "
          "explicitly first)");
    }
    if (warmStart->isHorizonNormalized != cfg.isHorizonNormalized
        || warmStart->isFhRawPoints != cfg.isFhRawPoints) {
      throw std::invalid_argument(
          "trainTinyDasNet: warmStart horizon format does not match cfg (use "
          "scaledOutputCopy() when warm-starting SRNNF001 from a stationary net)");
    }
    if (warmStart->trainedLevel != 0U && cfg.level != 0U && warmStart->trainedLevel != cfg.level) {
      throw std::invalid_argument("trainTinyDasNet: warmStart trainedLevel does not match cfg");
    }
    if (warmStart->inputSpeed != cfg.inputSpeed) {
      throw std::invalid_argument("trainTinyDasNet: warmStart inputSpeed does not match cfg");
    }
    if (cfg.featureVersion >= NN_FEATURE_VERSION_V3
        && warmStart->trainedLevel == 0U
        && cfg.level != 19U) {
      throw std::invalid_argument(
          "trainTinyDasNet: legacy untagged v3/v4 warmStart is L19-only and cannot train on L"
          + std::to_string(cfg.level));
    }
    if (warmStart->outDim == cfg.outDim) {
      net = *warmStart;
    } else if (cfg.playMode == PlayMode::NextBox && warmStart->outDim == NUM_PIECES) {
      net = warmStart->expandedToBuckets(cfg.outDim / NUM_PIECES);
    } else {
      throw std::invalid_argument("trainTinyDasNet: warmStart outDim incompatible with cfg.outDim");
    }
    net.rngMode = rngMode;
    net.inputSpeed = cfg.inputSpeed;
    // Stamp trainedLevel BEFORE feature extraction so v3/v4 uses the target gravity from Epoch 1.
    if (cfg.level != 0U) {
      net.trainedLevel = cfg.level;
    }
  } else {
    net.initRandom(cfg.h1, cfg.h2, rngMode, cfg.seed, cfg.outDim, cfg.isHorizonNormalized,
                   cfg.featureVersion, cfg.playMode, cfg.level, cfg.isFhRawPoints, cfg.inputSpeed);
  }
  if (trainData.empty() || cfg.epochs <= 0) {
    return net;
  }

  const size_t nParams = net.params.size();
  const int threads = std::max(1, cfg.numThreads);
  detail::PersistentWorkerPool pool(threads);

  struct alignas(128) WorkerGradBuf {
    std::vector<double> grad;
    detail::WorkerTrainScratch scratch;
    double loss = 0.0;
  };
  std::vector<WorkerGradBuf> workerBufs(static_cast<size_t>(threads));
  for (auto &wb : workerBufs) {
    wb.grad.assign(nParams, 0.0);
  }

  std::vector<double> mAdam(nParams, 0.0);
  std::vector<double> vAdam(nParams, 0.0);
  std::vector<int> perm(trainData.size());
  for (size_t i = 0; i < perm.size(); ++i) {
    perm[i] = static_cast<int>(i);
  }

  Rng shuffleRng(cfg.seed ^ 0xA5A5A5A55A5A5A5AULL);
  const int batchSz = std::max(1, cfg.batchSize);
  const int stepsPerEpoch = (static_cast<int>(trainData.size()) + batchSz - 1) / batchSz;
  const int totalSteps = std::max(1, cfg.epochs * stepsPerEpoch);
  int globalStep = 0;

  constexpr double BETA1 = 0.9;
  constexpr double BETA2 = 0.999;
  constexpr double EPS = 1e-8;
  constexpr double PI = 3.14159265358979323846;

  TinyDasNet bestNet = net;
  double bestValScore = -std::numeric_limits<double>::infinity();

  for (int ep = 1; ep <= cfg.epochs; ++ep) {
    const auto epStart = std::chrono::steady_clock::now();
    // Deterministic Fisher-Yates shuffle
    for (size_t i = perm.size() - 1; i > 0; --i) {
      const size_t j = static_cast<size_t>(shuffleRng.nextU64() % (i + 1));
      std::swap(perm[i], perm[j]);
    }

    double epochLoss = 0.0;
    for (size_t bOff = 0; bOff < perm.size(); bOff += static_cast<size_t>(batchSz)) {
      const int bCnt =
          static_cast<int>(std::min<size_t>(static_cast<size_t>(batchSz), perm.size() - bOff));
      pool.run([&](int tid) {
        auto &wb = workerBufs[static_cast<size_t>(tid)];
        std::fill(wb.grad.begin(), wb.grad.end(), 0.0);
        const int sBegin = (bCnt * tid) / threads;
        const int sEnd = (bCnt * (tid + 1)) / threads;
        wb.loss =
            (sEnd > sBegin)
                ? detail::computeBatchSliceLossAndGrad(net, trainData, perm.data() + bOff + sBegin,
                                                       sEnd - sBegin, cfg, wb.grad, wb.scratch)
                : 0.0;
      });

      double batchLoss = 0.0;
      for (int t = 0; t < threads; ++t) {
        batchLoss += workerBufs[static_cast<size_t>(t)].loss;
      }
      epochLoss += batchLoss;

      globalStep++;
      const double prog =
          static_cast<double>(globalStep - 1) / static_cast<double>(std::max(1, totalSteps - 1));
      const double lr = cfg.minLr + 0.5 * (cfg.lr - cfg.minLr) * (1.0 + std::cos(PI * prog));
      const double bc1 = 1.0 - std::pow(BETA1, static_cast<double>(globalStep));
      const double bc2 = 1.0 - std::pow(BETA2, static_cast<double>(globalStep));
      const double invB = 1.0 / static_cast<double>(bCnt);

      const size_t offB1 = net.offB1();
      const size_t offW2 = net.offW2();
      const size_t offB2 = net.offB2();
      const size_t offW3 = net.offW3();
      const size_t offB3 = net.offB3();

      // Parallelize Adam reduction & parameter update across disjoint parameter slices.
      pool.runSubrange(0, nParams, 4096, [&](int /*tid*/, size_t pBegin, size_t pEnd) {
        for (size_t p = pBegin; p < pEnd; ++p) {
          double g = 0.0;
          for (int t = 0; t < threads; ++t) {
            g += workerBufs[static_cast<size_t>(t)].grad[p];
          }
          g *= invB;
          const bool isWeight =
              (p < offB1) || (p >= offW2 && p < offB2) || (p >= offW3 && p < offB3);
          if (isWeight && cfg.weightDecay > 0.0) {
            g += cfg.weightDecay * static_cast<double>(net.params[p]);
          }
          mAdam[p] = BETA1 * mAdam[p] + (1.0 - BETA1) * g;
          vAdam[p] = BETA2 * vAdam[p] + (1.0 - BETA2) * g * g;
          const double mHat = mAdam[p] / bc1;
          const double vHat = vAdam[p] / bc2;
          net.params[p] = static_cast<float>(static_cast<double>(net.params[p])
                                             - lr * mHat / (std::sqrt(vHat) + EPS));
        }
      });
    }

    const double epSec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - epStart).count();
    const bool isLogEpoch = cfg.verbose && (ep == 1 || ep == cfg.epochs || ep % 5 == 0);
    const bool needValEval = !valData.empty() && (cfg.selectBestOnVal || isLogEpoch);
    NnEvalMetrics20 vm{};
    if (needValEval) {
      vm = detail::evaluateNnOnDecisions20Unchecked(net, valData, cfg.gamma, &pool,
                                                    cfg.discountMode, cfg.overestWeight);
    }
    const bool isAsym = (cfg.overestWeight > 1.0);
    if (cfg.selectBestOnVal) {
      // Asymmetric (LCB) training prioritizes reducing weighted overestimation (`valAsymMae`,
      // scaled 20x vs symmetric MAE so warm-started early epochs with lower symmetric MAE cannot
      // win over properly calibrated later epochs) while still rewarding top-1 accuracy and low
      // regret.
      const double valScore =
          cfg.isHorizonNormalized
              ? (vm.top1ExactPct
                 - 60.0 * vm.meanRegret
                 - (isAsym ? 60.0 * vm.valAsymMae : 3.0 * vm.valMae))
              : (cfg.isFhRawPoints ? (vm.top1ExactPct
                                      - 20.0 * vm.meanRegret
                                      - (isAsym ? 20.0 * vm.valAsymMae : 1.0 * vm.valMae))
                                   : (vm.top1ExactPct
                                      - 10.0 * vm.meanRegret
                                      - (isAsym ? 10.0 * vm.valAsymMae : 0.5 * vm.valMae)));
      if (valData.empty() || valScore > bestValScore) {
        bestValScore = valScore;
        bestNet = net;
      }
    }
    if (isLogEpoch) {
      const double avgLoss = epochLoss / static_cast<double>(trainData.size());
      if (valData.empty()) {
        printf("  [NN ep=%2d/%d] trainLoss=%.4f (%.2fs)\n", ep, cfg.epochs, avgLoss, epSec);
      } else if (isAsym) {
        printf("  [NN ep=%2d/%d] trainLoss=%.4f | valMAE=%.4f asymMAE=%.4f top1=%.2f%% "
               "regret=%.4f (%.2fs)\n",
               ep, cfg.epochs, avgLoss, vm.valMae, vm.valAsymMae, vm.top1ExactPct, vm.meanRegret,
               epSec);
      } else {
        printf("  [NN ep=%2d/%d] trainLoss=%.4f | valMAE=%.4f valRMSE=%.4f top1=%.2f%% "
               "regret=%.4f (%.2fs)\n",
               ep, cfg.epochs, avgLoss, vm.valMae, vm.valRmse, vm.top1ExactPct, vm.meanRegret,
               epSec);
      }
      fflush(stdout);
    }
  }
  return (valData.empty() || !cfg.selectBestOnVal) ? net : bestNet;
}

} // namespace das

#endif // DAS_TABLEBASE_NNUE_20ROW_HPP
