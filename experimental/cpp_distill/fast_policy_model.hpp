#ifndef CPP_DISTILL_FAST_POLICY_MODEL_HPP
#define CPP_DISTILL_FAST_POLICY_MODEL_HPP

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>

#include "leaf_value_model.hpp"
#include "../../src/data/ranks_base_7.hpp"

namespace distill {

// Right-well (wellColumn == 9) ultra-fast linear rollout policy feature indices.
// Kept strictly isolated from LINEOUT (max5TapHeight < 4) and SHOULD_PLAY_PERFECT.
enum FastPolicyFeature : int {
  FP_RANK_NORM = 0,
  FP_RANK_LOW_PEN,
  FP_EXCESS_GAP,
  FP_RANK_HIGH_INTERACT,
  FP_SUM_ABS_DIFF,
  FP_SUM_SQ_DIFF,
  FP_NUM_DEPS,
  FP_DEEP_DEPS,
  FP_NO_FLAT_SPOT,

  FP_AVG_H,
  FP_AVG_H_ABOVE_SCARE,
  FP_AVG_H_ABOVE_SCARE_SQ,
  FP_MAX_H,
  FP_CENTER_MAX_H,
  FP_CENTER_DANGER_SQ,
  FP_LEFT_MINUS_RIGHT,
  FP_RIGHT_HIGH_EXCESS,
  FP_COL0_DEFICIT,
  FP_COL0_DEFICIT_SQ,
  FP_COL8_EXCESS,
  FP_COL8_EXCESS_SQ,
  FP_COL8_DROP,

  FP_MAX_L5_EXCESS,
  FP_MAX_L5_EXCESS_SQ,
  FP_L5_BLOCKED_COLS,
  FP_L5_TIGHT_COLS,
  FP_L5_NEED_BLOCKED,
  FP_MAX_R4_EXCESS,
  FP_MAX_R4_EXCESS_SQ,
  FP_R4_BLOCKED_COLS,
  FP_MAX_LL_EXCESS,

  FP_TRUE_HOLES,
  FP_OPEN_OVERHANGS,
  FP_HAS_ANY_TRUE_HOLE,
  FP_HOLE_WEIGHT_ROWS,
  FP_TOTAL_BURIAL,
  FP_HOLE_COLS,
  FP_HOLE_CAP_COUNT,
  FP_WELL_HEIGHT,
  FP_COL9_FILLED_CELLS,
  FP_WELL_COVERED_HIGH,
  FP_TETRIS_READY_ROWS,
  FP_TETRIS_READY_4,
  FP_GUARANTEED_BURNS,

  FP_LC_1,
  FP_LC_2,
  FP_LC_3,
  FP_LC_4,

  FP_DIRTY_AVG_H,
  FP_OPEN_WELL_DEPTH,
  FP_HIGHEST_HOLE_H,
  FP_COVER_AVG_FILL,

  FP_SPAWN_ROW0_BLOCK,
  FP_SPAWN_ROW1_BLOCK,
  FP_SPAWN_CELLS_TOP2,
  FP_SPAWN_ROW2_BLOCK,

  kFastPolicyDim
};

static_assert(kFastPolicyDim == 56, "Expected 56 fastPolicy features");
static_assert(kFastPolicyDim % 4 == 0, "kFastPolicyDim must be a multiple of 4 for SIMD dot product");

inline constexpr const char *kFastPolicyFeatureNames[kFastPolicyDim] = {
    "rankNorm",       "rankLowPen",      "excessGap",       "rankHighInteract",
    "sumAbsDiff",     "sumSqDiff",       "numDeps",         "deepDeps",
    "noFlatSpot",     "avgH",            "avgHAboveScare",  "avgHAboveScareSq",
    "maxH",           "centerMaxH",      "centerDangerSq",  "leftMinusRight",
    "rightHighEx",    "col0Deficit",     "col0DeficitSq",   "col8Excess",
    "col8ExcessSq",   "col8Drop",        "maxL5Excess",     "maxL5ExcessSq",
    "l5BlockedCols",  "l5TightCols",     "l5NeedBlocked",   "maxR4Excess",
    "maxR4ExcessSq",  "r4BlockedCols",   "maxLLExcess",     "trueHoles",
    "openOverhangs",  "hasAnyTrueHole",  "holeWeightRows",  "totalBurial",
    "holeCols",       "holeCapCount",    "wellHeight",      "col9FilledCells",
    "wellCoveredHi",  "tetrisReadyRows", "tetrisReady4",    "guaranteedBurns",
    "lc1",            "lc2",             "lc3",             "lc4",
    "dirtyAvgH",      "openWellDepth",   "highestHoleH",    "coverAvgFill",
    "spawnRow0Block", "spawnRow1Block",  "spawnCellsTop2",  "spawnRow2Block",
};

inline constexpr int kFastPolicyAnchors = 3;
inline constexpr int kFastPolicyAnchorMax5[kFastPolicyAnchors] = {6, 10, 14};
inline constexpr char FAST_POLICY_MAGIC[8] = {'S', 'R', 'F', 'P', '0', '0', '0', '1'};

struct FastPolicyHeader {
  char magic[8];
  uint32_t version;
  uint32_t dim;
  uint32_t numAnchors;
  uint32_t reserved0;
  uint32_t reserved1;
  uint32_t reserved2;
};
static_assert(sizeof(FastPolicyHeader) == 32, "FastPolicyHeader must be 32 bytes");

// Compile-time LUT replacing hot-path fp32 division for rankLowPen = 1/(byte/255 + 0.12) - 1/1.12.
inline constexpr std::array<float, 256> makeRankLowPenLut() noexcept {
  std::array<float, 256> lut{};
  constexpr float base = 1.0f / 1.12f;
  for (int b = 0; b < 256; ++b) {
    const float rn = static_cast<float>(b) * (1.0f / 255.0f);
    lut[static_cast<size_t>(b)] = (1.0f / (rn + 0.12f)) - base;
  }
  return lut;
}
inline constexpr std::array<float, 256> kRankLowPenLut = makeRankLowPenLut();

// Compile-time LUT for 0.1f / k (k = 1..20) replacing hot-path division in coverAvgFill.
inline constexpr std::array<float, 21> makeInvRowScaleLut() noexcept {
  std::array<float, 21> lut{};
  lut[0] = 0.0f;
  for (int k = 1; k <= 20; ++k) {
    lut[static_cast<size_t>(k)] = 0.1f / static_cast<float>(k);
  }
  return lut;
}
inline constexpr std::array<float, 21> kInvRowScaleLut = makeInvRowScaleLut();

struct FastPolicyWeights {
  alignas(32) float w[kFastPolicyDim] = {};
  float scareH = 4.5f;
  float invScareH = 1.0f / 4.5f;
  float maxSafeCol9 = 6.0f;

  inline float dot(const float feat[kFastPolicyDim]) const noexcept {
    return dotProduct4x(w, feat, kFastPolicyDim);
  }
};

// Pure thread-safe piecewise-linear weight interpolation over max5TapHeight in {6, 10, 14}.
// Also precomputes scareH, invScareH, and maxSafeCol9 once per EvalContext.
inline FastPolicyWeights interpolateFastPolicyWeights(
    const float anchorW[kFastPolicyAnchors][kFastPolicyDim],
    int max5TapHeight, int max4TapHeight) noexcept {
  FastPolicyWeights out{};
  // Matches production eval_context.cpp scareHeight and maxSafeCol9 formulas.
  out.scareH = 0.5f * static_cast<float>(max5TapHeight - 3) + 3.0f;
  out.invScareH = 1.0f / std::max(3.0f, out.scareH);
  out.maxSafeCol9 = 0.5f * static_cast<float>(max4TapHeight - 5) + 4.0f;

  if (max5TapHeight <= kFastPolicyAnchorMax5[0]) {
    std::memcpy(out.w, anchorW[0], sizeof(out.w));
    return out;
  }
  if (max5TapHeight >= kFastPolicyAnchorMax5[2]) {
    std::memcpy(out.w, anchorW[2], sizeof(out.w));
    return out;
  }
  if (max5TapHeight <= kFastPolicyAnchorMax5[1]) {
    const float t = static_cast<float>(max5TapHeight - kFastPolicyAnchorMax5[0]) /
                    static_cast<float>(kFastPolicyAnchorMax5[1] - kFastPolicyAnchorMax5[0]);
    const float om = 1.0f - t;
    for (int i = 0; i < kFastPolicyDim; ++i) {
      out.w[i] = om * anchorW[0][i] + t * anchorW[1][i];
    }
    return out;
  }
  const float t = static_cast<float>(max5TapHeight - kFastPolicyAnchorMax5[1]) /
                  static_cast<float>(kFastPolicyAnchorMax5[2] - kFastPolicyAnchorMax5[1]);
  const float om = 1.0f - t;
  for (int i = 0; i < kFastPolicyDim; ++i) {
    out.w[i] = om * anchorW[1][i] + t * anchorW[2][i];
  }
  return out;
}

struct FastPolicyModel {
  alignas(32) float anchorW[kFastPolicyAnchors][kFastPolicyDim] = {};
  bool loaded = false;

  bool load(const std::string &path, std::string *errOut = nullptr) {
    loaded = false;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
      if (errOut) *errOut = "Cannot open SRFP0001 model: " + path;
      return false;
    }
    const std::streamoff totalBytes = in.tellg();
    const std::streamoff expectedBytes =
        static_cast<std::streamoff>(sizeof(FastPolicyHeader) + sizeof(anchorW));
    if (totalBytes != expectedBytes) {
      if (errOut) {
        *errOut = "SRFP0001 size mismatch in " + path + ": got " + std::to_string(totalBytes) +
                  ", expected " + std::to_string(expectedBytes);
      }
      return false;
    }
    in.seekg(0, std::ios::beg);
    FastPolicyHeader hdr{};
    in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!in || std::memcmp(hdr.magic, FAST_POLICY_MAGIC, 8) != 0 || hdr.version != 1 ||
        hdr.dim != static_cast<uint32_t>(kFastPolicyDim) ||
        hdr.numAnchors != static_cast<uint32_t>(kFastPolicyAnchors) ||
        hdr.reserved0 != 0 || hdr.reserved1 != 0 || hdr.reserved2 != 0) {
      if (errOut) *errOut = "Invalid SRFP0001 header in " + path;
      return false;
    }
    in.read(reinterpret_cast<char *>(anchorW), sizeof(anchorW));
    if (!in) {
      if (errOut) *errOut = "Short read in SRFP0001 weights: " + path;
      return false;
    }
    for (int a = 0; a < kFastPolicyAnchors; ++a) {
      for (int i = 0; i < kFastPolicyDim; ++i) {
        if (!std::isfinite(anchorW[a][i])) {
          if (errOut) *errOut = "Non-finite weight in SRFP0001 model: " + path;
          return false;
        }
      }
    }
    loaded = true;
    return true;
  }

  inline FastPolicyWeights weightsForContext(const LeafPhysicsContext &ctx) const noexcept {
    assert(loaded && "FastPolicyModel must be loaded before weightsForContext");
    return interpolateFastPolicyWeights(anchorW, ctx.max5TapHeight, ctx.max4TapHeight);
  }
};

// Single-source-of-truth 56-feature ultra-fast linear rollout policy extractor.
// Templated on RowT (uint16_t or unsigned int) to read GameState::board directly with zero copy.
// Skips all hole/burial/cover loops on zero-hole boards and uses zero hot-path fp32 divisions.
template <typename RowT>
inline void extractFastPolicyFeatures(const RowT rows[kLeafRows], int lc,
                                      const LeafPhysicsContext &ctx,
                                      const FastPolicyWeights &precomp,
                                      float out[kFastPolicyDim]) noexcept {
  int surface[kLeafCols] = {};
  uint16_t rowHoleMasks[kLeafRows];

  uint16_t seenAbove = 0U;
  uint32_t holeRowBits = 0U;
  uint32_t wellRowBits = 0U;
  uint32_t readyRowBits = 0U;
  int holeCapCount = 0;

  // Pass 1: heights, well bits, Tetris-ready bits, hole caps, and left-9 hole row masks.
  for (int r = 0; r < kLeafRows; ++r) {
    const uint16_t row = static_cast<uint16_t>(rows[r] & 0x3FFU);
    if (seenAbove != 0U) {
      const uint16_t hMask = static_cast<uint16_t>((seenAbove & ~row) & 0x3FEU);
      if (hMask != 0U) {
        holeRowBits |= (1U << r);
        rowHoleMasks[r] = hMask;
      }
    }
    if (row == 0U) continue;
    uint16_t newTops = static_cast<uint16_t>(row & ~seenAbove);
    seenAbove |= row;
    while (newTops != 0U) {
      const int bit = __builtin_ctz(static_cast<unsigned int>(newTops));
      surface[9 - bit] = kLeafRows - r;
      newTops &= static_cast<uint16_t>(newTops - 1U);
    }
    if ((row & 1U) != 0U) {
      wellRowBits |= (1U << r);
    } else if (row == 0x3FEU) {
      readyRowBits |= (1U << r);
    }
    if (r + 1 < kLeafRows) {
      const uint16_t nextEmpty = static_cast<uint16_t>(~(rows[r + 1] & 0x3FFU)) & 0x3FEU;
      const uint16_t capMask = static_cast<uint16_t>(row & nextEmpty);
      if (capMask != 0U) {
        holeCapCount += leafPopcount10(capMask);
      }
    }
  }

  int trueHoles = 0;
  int openOverhangs = 0;
  int highestHoleHeight = 0;
  int holeCols = 0;
  int totalBurial = 0;
  uint32_t hwRowBits = 0U;
  float coverAvgFill = 0.0f;

  // Sparse hole & burial passes execute ONLY when at least one left-9 hole exists.
  if (holeRowBits != 0U) {
    int colLowestHoleRow[9] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
    uint16_t holeColBits = 0U;

    uint32_t remRows = holeRowBits;
    while (remRows != 0U) {
      const int r = __builtin_ctz(remRows);
      remRows &= (remRows - 1U);
      const int hh = kLeafRows - r;
      if (hh > highestHoleHeight) highestHoleHeight = hh;
      uint16_t hm = rowHoleMasks[r];
      while (hm != 0U) {
        const int bit = __builtin_ctz(static_cast<unsigned int>(hm));
        const int c = 9 - bit;
        colLowestHoleRow[c] = r;
        holeColBits |= static_cast<uint16_t>(1U << c);
        const bool leftOpen = (c > 0) && (r < kLeafRows - surface[c - 1]);
        const bool rightOpen = (r < kLeafRows - surface[c + 1]);
        if (leftOpen || rightOpen) {
          openOverhangs++;
        } else {
          trueHoles++;
        }
        hm &= static_cast<uint16_t>(hm - 1U);
      }
    }

    holeCols = __builtin_popcount(static_cast<unsigned int>(holeColBits));
    uint16_t remCols = holeColBits;
    while (remCols != 0U) {
      const int c = __builtin_ctz(static_cast<unsigned int>(remCols));
      remCols &= static_cast<uint16_t>(remCols - 1U);
      const int topRow = kLeafRows - surface[c];
      const uint16_t cBit = static_cast<uint16_t>(1U << (9 - c));
      for (int r = topRow; r < colLowestHoleRow[c]; ++r) {
        if ((static_cast<uint16_t>(rows[r]) & cBit) != 0U) {
          totalBurial++;
          hwRowBits |= (1U << r);
        }
      }
    }

    if (hwRowBits != 0U) {
      int coverFillCells = 0;
      uint32_t m = hwRowBits;
      while (m != 0U) {
        const int r = __builtin_ctz(m);
        m &= (m - 1U);
        coverFillCells += leafPopcount10(static_cast<uint16_t>(rows[r] & 0x3FFU));
      }
      const int hwCnt = __builtin_popcount(hwRowBits);
      coverAvgFill = static_cast<float>(coverFillCells) * kInvRowScaleLut[static_cast<size_t>(hwCnt)];
    }
  }

  const int col9FilledCells = __builtin_popcount(wellRowBits);
  const int holeWeightRows = __builtin_popcount(hwRowBits);
  const int guaranteedBurns = __builtin_popcount(hwRowBits | wellRowBits);
  const int col9TopRow = kLeafRows - surface[9];
  const uint32_t validReady = readyRowBits & ((1U << col9TopRow) - 1U);
  const int tetrisReadyRows = __builtin_popcount(validReady);
  const bool tetrisReady4 = (validReady & 0xF0000U) == 0xF0000U;

  // Surface lookup (ranks_base_7, matching src/backend/eval.cpp wellColumn == 9 encoding)
  int b7index = 0;
  int excessGap = 0;
  int sumAbsDiff = 0;
  int sumSqDiff = 0;
  bool hasFlatSpot = false;
  for (int c = 0; c < 7; ++c) {
    int diff = surface[c + 1] - surface[c];
    if (diff == 0) hasFlatSpot = true;
    const int ad = std::abs(diff);
    sumAbsDiff += ad;
    sumSqDiff += std::min(ad * ad, 25);
    if (ad > 3) {
      excessGap += ad - 3;
      diff = (diff > 0) ? 3 : -3;
    }
    b7index = b7index * 7 + (diff + 3);
  }
  {
    const int diff7 = surface[8] - surface[7];
    if (diff7 == 0) hasFlatSpot = true;
    int adjDiff7 = (diff7 < -2) ? -2 : diff7;
    const int ad = std::abs(adjDiff7);
    sumAbsDiff += ad;
    sumSqDiff += std::min(ad * ad, 25);
    if (ad > 3) {
      excessGap += ad - 3;
      adjDiff7 = (adjDiff7 > 0) ? 3 : -3;
    }
    b7index = b7index * 7 + (adjDiff7 + 3);
  }
  const unsigned long long chunk = surfaceRanksChunked[b7index >> 3];
  const unsigned int subIndex = static_cast<unsigned int>(b7index & 7);
  const unsigned int byte = static_cast<unsigned int>((chunk >> ((7U - subIndex) * 8U)) & 0xFFU);
  const float rankNorm = static_cast<float>(byte) * (1.0f / 255.0f);
  const float rankLowPen = kRankLowPenLut[byte];

  int numDeps = 0;
  int deepDeps = 0;
  for (int c = 0; c < 9; ++c) {
    const int leftDiff = (c == 0) ? 20 : (surface[c - 1] - surface[c]);
    const int rightDiff = (c == 8) ? (surface[9] - surface[8]) : (surface[c + 1] - surface[c]);
    const int minWall = std::min(leftDiff, rightDiff);
    if (minWall >= 3) numDeps++;
    if (minWall >= 5) deepDeps++;
  }

  // Height, spawn-danger, & left-to-right slope features
  int maxH = 0;
  int sumLeft9 = 0;
  int centerMaxH = 0;
  for (int c = 0; c < kLeafCols; ++c) {
    const int h = surface[c];
    if (h > maxH) maxH = h;
    if (c < 9) sumLeft9 += h;
    if (c >= 3 && c <= 6 && h > centerMaxH) centerMaxH = h;
  }
  const float avgH = static_cast<float>(sumLeft9) * (1.0f / 9.0f);
  const float avgHAboveScare = std::max(0.0f, avgH - precomp.scareH) * 0.1f;
  // Quadratic danger ramp once center spawn columns exceed height 10 (scaled by 1/25).
  const float centerDanger = std::max(0.0f, static_cast<float>(centerMaxH - 10));
  const float leftMean = static_cast<float>(surface[0] + surface[1] + surface[2]) * (1.0f / 3.0f);
  const float rightMean = static_cast<float>(surface[6] + surface[7] + surface[8]) * (1.0f / 3.0f);
  const float leftMinusRight = (leftMean - rightMean) * 0.1f;
  const float rightHighExcess = std::max(0.0f, rightMean - leftMean) * 0.1f;
  const float col0Deficit = std::max(0.0f, avgH - static_cast<float>(surface[0])) * 0.1f;
  const float col8Excess = std::max(0.0f, static_cast<float>(surface[8]) - precomp.maxSafeCol9) * 0.1f;
  const float col8Drop =
      std::max(0.0f, static_cast<float>((surface[7] - 2) - surface[8])) * 0.2f;

  // Physics-relative clearance margins
  int maxL5Ex = 0;
  int l5Blocked = 0;
  int l5Tight = 0;
  for (int c = 0; c < 7; ++c) {
    const int ex = surface[c] - ctx.maxLeft5[c];
    if (ex > maxL5Ex) maxL5Ex = ex;
    if (ex > 0) l5Blocked++;
    if (ex >= -1) l5Tight++;
  }
  int maxR4Ex = 0;
  int r4Blocked = 0;
  for (int c = 5; c < 10; ++c) {
    const int ex = surface[c] - ctx.maxRight4[c - 5];
    if (ex > maxR4Ex) maxR4Ex = ex;
    if (ex > 0) r4Blocked++;
  }
  int maxLLEx = 0;
  for (int c = 0; c < 5; ++c) {
    const int ex = surface[c] - ctx.maxLeftL[c];
    if (ex > maxLLEx) maxLLEx = ex;
  }
  const float maxL5ExNorm = static_cast<float>(maxL5Ex) * 0.125f;
  const float maxR4ExNorm = static_cast<float>(maxR4Ex) * 0.125f;
  const bool needLeft = (surface[0] < std::max(surface[1], surface[8])) || (highestHoleHeight > 0);
  const float l5NeedBlocked = (needLeft && maxL5Ex > 0) ? (1.0f + maxL5ExNorm) : 0.0f;

  const float highFrac = std::clamp((avgH - 4.0f) * 0.1f, 0.0f, 1.0f);
  const float wellRatio =
      (surface[9] > 0) ? (static_cast<float>(surface[9]) * precomp.invScareH) : 0.0f;
  const float openWellDepth =
      (surface[9] == 0) ? (static_cast<float>(std::min(std::min(surface[7], surface[8]), 8)) * 0.25f)
                        : 0.0f;

  // O(1) spawn-zone occupancy features (rows 0..2, cols 3..6 = 0x078U, cols 2..7 = 0x0FCU)
  const uint16_t r0 = static_cast<uint16_t>(rows[0] & 0x3FFU);
  const uint16_t r1 = static_cast<uint16_t>(rows[1] & 0x3FFU);
  const uint16_t r2 = static_cast<uint16_t>(rows[2] & 0x3FFU);
  const float spawnRow0Block = ((r0 & 0x078U) != 0U) ? 1.0f : 0.0f;
  const float spawnRow1Block = ((r1 & 0x078U) != 0U) ? 1.0f : 0.0f;
  const float spawnCellsTop2 =
      static_cast<float>(leafPopcount10(static_cast<uint16_t>(r0 & 0x0FCU)) +
                         leafPopcount10(static_cast<uint16_t>(r1 & 0x0FCU))) *
      (1.0f / 12.0f);
  const float spawnRow2Block =
      static_cast<float>(leafPopcount10(static_cast<uint16_t>(r2 & 0x078U))) * 0.25f;

  out[FP_RANK_NORM] = rankNorm;
  out[FP_RANK_LOW_PEN] = rankLowPen;
  out[FP_EXCESS_GAP] = static_cast<float>(excessGap) * 0.1f;
  out[FP_RANK_HIGH_INTERACT] = rankNorm * highFrac;
  out[FP_SUM_ABS_DIFF] = static_cast<float>(sumAbsDiff) * 0.05f;
  out[FP_SUM_SQ_DIFF] = static_cast<float>(sumSqDiff) * 0.02f;
  out[FP_NUM_DEPS] = static_cast<float>(numDeps) * 0.25f;
  out[FP_DEEP_DEPS] = static_cast<float>(deepDeps) * 0.25f;
  out[FP_NO_FLAT_SPOT] = hasFlatSpot ? 0.0f : 1.0f;

  out[FP_AVG_H] = avgH * 0.05f;
  out[FP_AVG_H_ABOVE_SCARE] = avgHAboveScare;
  out[FP_AVG_H_ABOVE_SCARE_SQ] = avgHAboveScare * avgHAboveScare;
  out[FP_MAX_H] = static_cast<float>(maxH) * 0.05f;
  out[FP_CENTER_MAX_H] = static_cast<float>(centerMaxH) * 0.05f;
  out[FP_CENTER_DANGER_SQ] = (centerDanger * centerDanger) * 0.04f;
  out[FP_LEFT_MINUS_RIGHT] = leftMinusRight;
  out[FP_RIGHT_HIGH_EXCESS] = rightHighExcess;
  out[FP_COL0_DEFICIT] = col0Deficit;
  out[FP_COL0_DEFICIT_SQ] = col0Deficit * col0Deficit;
  out[FP_COL8_EXCESS] = col8Excess;
  out[FP_COL8_EXCESS_SQ] = col8Excess * col8Excess;
  out[FP_COL8_DROP] = col8Drop;

  out[FP_MAX_L5_EXCESS] = maxL5ExNorm;
  out[FP_MAX_L5_EXCESS_SQ] = maxL5ExNorm * maxL5ExNorm;
  out[FP_L5_BLOCKED_COLS] = static_cast<float>(l5Blocked) * (1.0f / 7.0f);
  out[FP_L5_TIGHT_COLS] = static_cast<float>(l5Tight) * (1.0f / 7.0f);
  out[FP_L5_NEED_BLOCKED] = l5NeedBlocked;
  out[FP_MAX_R4_EXCESS] = maxR4ExNorm;
  out[FP_MAX_R4_EXCESS_SQ] = maxR4ExNorm * maxR4ExNorm;
  out[FP_R4_BLOCKED_COLS] = static_cast<float>(r4Blocked) * 0.2f;
  out[FP_MAX_LL_EXCESS] = static_cast<float>(maxLLEx) * 0.125f;

  out[FP_TRUE_HOLES] = static_cast<float>(std::min(trueHoles, 10)) * 0.2f;
  out[FP_OPEN_OVERHANGS] = static_cast<float>(std::min(openOverhangs, 10)) * 0.2f;
  out[FP_HAS_ANY_TRUE_HOLE] = (trueHoles > 0) ? 1.0f : 0.0f;
  out[FP_HOLE_WEIGHT_ROWS] = static_cast<float>(holeWeightRows) * 0.1f;
  out[FP_TOTAL_BURIAL] = static_cast<float>(std::min(totalBurial, 40)) * 0.05f;
  out[FP_HOLE_COLS] = static_cast<float>(holeCols) * (1.0f / 9.0f);
  out[FP_HOLE_CAP_COUNT] = static_cast<float>(std::min(holeCapCount, 20)) * 0.05f;
  out[FP_WELL_HEIGHT] = static_cast<float>(surface[9]) * 0.1f;
  out[FP_COL9_FILLED_CELLS] = static_cast<float>(col9FilledCells) * 0.1f;
  out[FP_WELL_COVERED_HIGH] = wellRatio * wellRatio;
  out[FP_TETRIS_READY_ROWS] = static_cast<float>(tetrisReadyRows) * 0.25f;
  out[FP_TETRIS_READY_4] = tetrisReady4 ? 1.0f : 0.0f;
  out[FP_GUARANTEED_BURNS] = static_cast<float>(guaranteedBurns) * 0.1f;

  out[FP_LC_1] = (lc == 1) ? 1.0f : 0.0f;
  out[FP_LC_2] = (lc == 2) ? 1.0f : 0.0f;
  out[FP_LC_3] = (lc == 3) ? 1.0f : 0.0f;
  out[FP_LC_4] = (lc == 4) ? 1.0f : 0.0f;

  out[FP_DIRTY_AVG_H] = (trueHoles > 0) ? (avgH * 0.1f) : 0.0f;
  out[FP_OPEN_WELL_DEPTH] = openWellDepth;
  out[FP_HIGHEST_HOLE_H] = static_cast<float>(highestHoleHeight) * 0.05f;
  out[FP_COVER_AVG_FILL] = coverAvgFill;

  out[FP_SPAWN_ROW0_BLOCK] = spawnRow0Block;
  out[FP_SPAWN_ROW1_BLOCK] = spawnRow1Block;
  out[FP_SPAWN_CELLS_TOP2] = spawnCellsTop2;
  out[FP_SPAWN_ROW2_BLOCK] = spawnRow2Block;
}

} // namespace distill

#endif // CPP_DISTILL_FAST_POLICY_MODEL_HPP
