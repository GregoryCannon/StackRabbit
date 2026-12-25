#ifndef CPP_DISTILL_LEAF_VALUE_MODEL_HPP
#define CPP_DISTILL_LEAF_VALUE_MODEL_HPP

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>

namespace distill {

inline constexpr int kLeafRows = 20;
inline constexpr int kLeafCols = 10;
inline constexpr int kLeafSparseDim = 200;
inline constexpr int kLeafDenseDim = 140;
inline constexpr int kLeafInDim = kLeafSparseDim + kLeafDenseDim; // 340
inline constexpr int kLeafH1 = 256;
inline constexpr int kLeafH2 = 64;
static_assert(kLeafH2 % 4 == 0, "kLeafH2 must be a multiple of 4 for dotProduct4x");
inline constexpr int kLeafOutDim = 16; // [0]=S_base_logit, [1]=A_base, [2..8]=S_delta[7], [9..15]=A_delta[7]

inline constexpr char LEAF_MODEL_MAGIC[8] = {'S', 'R', 'L', 'V', '0', '0', '0', '1'};

struct LeafModelHeader {
  char magic[8];
  uint32_t version;
  uint32_t inDim;
  uint32_t h1;
  uint32_t h2;
  uint32_t outDim;
  uint32_t reserved0;
};
static_assert(sizeof(LeafModelHeader) == 32, "LeafModelHeader must be 32 bytes");

// Physics-relative accessibility ceilings derived purely from PieceRangeContext (no raw 1/gravity,
// ensuring exact in-distribution transfer across identical-ceiling speed/level pairs such as
// 10Hz L19 == 20Hz L29 and 10Hz L18 == 15Hz L19 == 30Hz L29).
struct LeafPhysicsContext {
  int maxLeft5[7];  // cols 0..6
  int maxRight4[5]; // cols 5..9
  int maxLeftL[5];  // cols 0..4
  int max5TapHeight;
  int max4TapHeight;
};

static inline int leafPopcount10(uint16_t x) noexcept {
  return __builtin_popcount(static_cast<unsigned int>(x & 0x3FFU));
}

// Single-source-of-truth 340-feature physics-relative board extractor.
// Uses 10-bit row bitmasks to skip empty leading rows and zero-hole boards cleanly.
inline int extractLeafFeaturesSparse(const uint16_t rows[kLeafRows], const LeafPhysicsContext &ctx,
                                     uint16_t activeCells[200],
                                     float dense[kLeafDenseDim]) noexcept {
  int surface[kLeafCols] = {};
  int numActive = 0;
  uint16_t seenAbove = 0U;

  // Pass 1: active sparse cells + top-of-column surface heights
  for (int r = 0; r < kLeafRows; ++r) {
    const uint16_t row = rows[r] & 0x3FFU;
    if (row == 0U) continue;
    uint16_t newTops = static_cast<uint16_t>(row & ~seenAbove);
    seenAbove |= row;
    while (newTops != 0U) {
      const int bit = __builtin_ctz(static_cast<unsigned int>(newTops));
      surface[9 - bit] = kLeafRows - r;
      newTops &= static_cast<uint16_t>(newTops - 1U);
    }
    uint16_t tmp = row;
    while (tmp != 0U) {
      const int bit = __builtin_ctz(static_cast<unsigned int>(tmp));
      activeCells[numActive++] = static_cast<uint16_t>(r * 10 + (9 - bit));
      tmp &= static_cast<uint16_t>(tmp - 1U);
    }
  }

  int colHoles[kLeafCols] = {};
  int colBurial[kLeafCols] = {};
  int colLowestHoleRow[kLeafCols];
  int colHighestHoleRow[kLeafCols];
  for (int c = 0; c < kLeafCols; ++c) {
    colLowestHoleRow[c] = -1;
    colHighestHoleRow[c] = -1;
  }

  int trueHoles = 0;
  int openOverhangs = 0;
  int holeCapRows = 0;
  int holeCapCount = 0;
  int highestHoleHeight = 0;
  int lowestHoleHeight = 20;
  int anyHoleLeft9 = 0;
  int hwRowMask[kLeafRows] = {};

  // Pass 2: bitmask hole, true-sky-open overhang, and hole-cap extraction
  uint16_t coverAbove = 0U;
  for (int r = 0; r < kLeafRows; ++r) {
    const uint16_t row = rows[r] & 0x3FFU;
    if ((row | coverAbove) == 0U) continue;

    // Cells in this row that sit directly above an empty cell in row r+1 (cols 0..8)
    if (r + 1 < kLeafRows) {
      const uint16_t nextEmpty = static_cast<uint16_t>(~(rows[r + 1] & 0x3FFU)) & 0x3FEU;
      const uint16_t capMask = static_cast<uint16_t>(row & nextEmpty);
      if (capMask != 0U) {
        holeCapRows++;
        holeCapCount += leafPopcount10(capMask);
      }
    }

    uint16_t holeMask = static_cast<uint16_t>(coverAbove & ~row);
    coverAbove |= row;
    while (holeMask != 0U) {
      const int bit = __builtin_ctz(static_cast<unsigned int>(holeMask));
      const int c = 9 - bit;
      colHoles[c]++;
      if (colHighestHoleRow[c] < 0) colHighestHoleRow[c] = r;
      colLowestHoleRow[c] = r;
      if (c < 9) {
        anyHoleLeft9 = 1;
        const int hh = kLeafRows - r;
        if (hh > highestHoleHeight) highestHoleHeight = hh;
        if (hh < lowestHoleHeight) lowestHoleHeight = hh;
        // True sky-open overhang check (matches nnue_20row.hpp:308-311): adjacent column must be
        // empty at row `r` AND every row above it (not merely part of a 2-wide sealed cavity!).
        const bool leftOpen = (c > 0) && (r < kLeafRows - surface[c - 1]);
        const bool rightOpen = (c < 9) && (r < kLeafRows - surface[c + 1]);
        if (leftOpen || rightOpen) {
          openOverhangs++;
        } else {
          trueHoles++;
        }
      }
      holeMask &= static_cast<uint16_t>(holeMask - 1U);
    }
  }
  if (!anyHoleLeft9) {
    lowestHoleHeight = 0;
  }

  int holeWeight = 0;
  for (int c = 0; c < kLeafCols; ++c) {
    if (colLowestHoleRow[c] >= 0) {
      const int topRow = kLeafRows - surface[c];
      int buried = 0;
      for (int r = topRow; r < colLowestHoleRow[c]; ++r) {
        if (((rows[r] >> (9 - c)) & 1U) != 0U) {
          buried++;
          if (c < 9) {
            hwRowMask[r] = 1;
          }
        }
      }
      colBurial[c] = buried;
    }
  }
  for (int r = 0; r < kLeafRows; ++r) {
    holeWeight += hwRowMask[r];
  }

  // Diagonal misaligned holes across columns 0..8
  int diagMis1 = 0;
  int diagMis2 = 0;
  for (int c = 0; c < 9; ++c) {
    if (colHighestHoleRow[c] < 0) continue;
    if (c + 1 < 9 && colHighestHoleRow[c + 1] >= 0 &&
        colHighestHoleRow[c] != colHighestHoleRow[c + 1]) {
      diagMis1++;
    }
    if (c + 2 < 9 && colHighestHoleRow[c + 2] >= 0 &&
        colHighestHoleRow[c] != colHighestHoleRow[c + 2]) {
      diagMis2++;
    }
  }

  int idx = 0;
  // [0..9] normalized column heights
  int maxH = 0;
  int maxLeft9 = 0;
  int minLeft9 = 20;
  int sumLeft9 = 0;
  int centerMaxH = 0;
  for (int c = 0; c < kLeafCols; ++c) {
    const int h = surface[c];
    if (h > maxH) maxH = h;
    if (c < 9) {
      if (h > maxLeft9) maxLeft9 = h;
      if (h < minLeft9) minLeft9 = h;
      sumLeft9 += h;
    }
    if (c >= 3 && c <= 6 && h > centerMaxH) centerMaxH = h;
    dense[idx++] = static_cast<float>(h) * 0.05f;
  }
  // [10..19] normalized per-column hole counts (incl. col 9)
  for (int c = 0; c < kLeafCols; ++c) {
    dense[idx++] = static_cast<float>(std::min(colHoles[c], 10)) * 0.1f;
  }
  // [20..39] row fill fractions + roof-free Tetris-ready rows
  const int col9TopRow = kLeafRows - surface[9];
  int tetrisReadyRows = 0;
  float coverFillSum = 0.0f;
  int coverRowsCount = 0;
  int col9FilledCells = 0;
  for (int r = 0; r < kLeafRows; ++r) {
    const uint16_t row = rows[r] & 0x3FFU;
    const int pc = leafPopcount10(row);
    dense[idx++] = static_cast<float>(pc) * 0.1f;
    if (row == 0x3FEU && r < col9TopRow) {
      tetrisReadyRows++;
    }
    if ((row & 1U) != 0U) {
      col9FilledCells++;
    }
    if (hwRowMask[r] != 0) {
      coverFillSum += static_cast<float>(pc) * 0.1f;
      coverRowsCount++;
    }
  }
  int cleanBottomTetrisRows = 0;
  if (surface[9] == 0) {
    for (int r = kLeafRows - 1; r >= 0; --r) {
      if ((rows[r] & 0x3FFU) == 0x3FEU) {
        cleanBottomTetrisRows++;
      } else {
        break;
      }
    }
  }

  // [40..49] per-column burial
  for (int c = 0; c < kLeafCols; ++c) {
    dense[idx++] = static_cast<float>(colBurial[c]) * 0.05f;
  }
  // [50..69] hole-weight row mask
  for (int r = 0; r < kLeafRows; ++r) {
    dense[idx++] = static_cast<float>(hwRowMask[r]);
  }
  // [70..78] adjacent column diffs
  constexpr float kInv6 = 1.0f / 6.0f;
  constexpr float kInv7 = 1.0f / 7.0f;
  constexpr float kInv9 = 1.0f / 9.0f;
  int flatSpots = 0;
  int bumpiness = 0;
  for (int c = 0; c < 9; ++c) {
    const int d = surface[c + 1] - surface[c];
    if (c < 8) {
      if (d == 0) flatSpots++;
      bumpiness += std::abs(d);
    }
    dense[idx++] = static_cast<float>(std::clamp(d, -6, 6)) * kInv6;
  }
  // [79..88] column wells + line dependencies inside cols 0..8
  int lineDeps = 0;
  for (int c = 0; c < kLeafCols; ++c) {
    const int lh = (c == 0) ? 20 : surface[c - 1];
    const int rh = (c == 9) ? 20 : surface[c + 1];
    const int well = std::max(0, std::min(lh, rh) - surface[c]);
    if (c < 9 && well >= 3) {
      lineDeps++;
    }
    dense[idx++] = static_cast<float>(std::min(well, 10)) * 0.1f;
  }
  // [89..95] left-5 clearance margins for cols 0..6
  int minLeft5Margin = 20;
  int left5Blocked = 0;
  int left5Excess = 0;
  for (int c = 0; c < 7; ++c) {
    const int m = ctx.maxLeft5[c] - surface[c];
    if (m < minLeft5Margin) minLeft5Margin = m;
    if (m < 0) {
      left5Blocked++;
      left5Excess = std::max(left5Excess, -m);
    }
    dense[idx++] = static_cast<float>(std::clamp(m, -6, 8)) * 0.125f;
  }
  // [96..100] right-4 clearance margins for cols 5..9
  int minRight4Margin = 20;
  int right4Blocked = 0;
  int right4Excess = 0;
  for (int c = 5; c < 10; ++c) {
    const int m = ctx.maxRight4[c - 5] - surface[c];
    if (m < minRight4Margin) minRight4Margin = m;
    if (m < 0) {
      right4Blocked++;
      right4Excess = std::max(right4Excess, -m);
    }
    dense[idx++] = static_cast<float>(std::clamp(m, -6, 8)) * 0.125f;
  }
  // [101..105] flat-L left clearance margins for cols 0..4
  int minLeftLMargin = 20;
  for (int c = 0; c < 5; ++c) {
    const int m = ctx.maxLeftL[c] - surface[c];
    if (m < minLeftLMargin) minLeftLMargin = m;
    dense[idx++] = static_cast<float>(std::clamp(m, -6, 8)) * 0.125f;
  }

  // [106..139] 34 global, structural, slope, dig, and physics-ceiling summary features
  const float avgLeft4 = 0.25f * static_cast<float>(surface[0] + surface[1] + surface[2] + surface[3]);
  const float avgRight4 = 0.25f * static_cast<float>(surface[5] + surface[6] + surface[7] + surface[8]);
  const float leftToRightSlope = (avgLeft4 - avgRight4) * 0.1f;
  const int wellDepth = std::max(0, minLeft9 - surface[9]);

  dense[idx++] = static_cast<float>(maxH) * 0.05f;                                   // 106
  dense[idx++] = static_cast<float>(maxLeft9) * 0.05f;                               // 107
  dense[idx++] = static_cast<float>(centerMaxH) * 0.05f;                             // 108
  dense[idx++] = (static_cast<float>(sumLeft9) * kInv9) * 0.05f;                     // 109
  dense[idx++] = std::clamp(leftToRightSlope, -1.5f, 1.5f);                          // 110
  dense[idx++] = static_cast<float>(std::min(wellDepth, 10)) * 0.1f;                 // 111
  dense[idx++] = static_cast<float>(std::min(col9FilledCells, 10)) * 0.1f;           // 112
  dense[idx++] = static_cast<float>(holeWeight) * 0.05f;                             // 113
  dense[idx++] = static_cast<float>(std::min(trueHoles, 20)) * 0.1f;                 // 114
  dense[idx++] = static_cast<float>(std::min(openOverhangs, 10)) * 0.1f;             // 115
  dense[idx++] = static_cast<float>(std::min(holeCapRows, 10)) * 0.1f;               // 116
  dense[idx++] = static_cast<float>(std::min(holeCapCount, 20)) * 0.1f;              // 117
  dense[idx++] = static_cast<float>(highestHoleHeight) * 0.05f;                      // 118
  dense[idx++] = static_cast<float>(lowestHoleHeight) * 0.05f;                       // 119
  dense[idx++] = static_cast<float>(std::min(diagMis1, 8)) * 0.125f;                 // 120
  dense[idx++] = static_cast<float>(std::min(diagMis2, 7)) * kInv7;                  // 121
  dense[idx++] = static_cast<float>(flatSpots) * 0.125f;                             // 122
  dense[idx++] = static_cast<float>(std::min(bumpiness, 40)) * 0.025f;               // 123
  dense[idx++] = static_cast<float>(std::min(lineDeps, 5)) * 0.2f;                   // 124
  dense[idx++] = static_cast<float>(std::min(tetrisReadyRows, 16)) * 0.0625f;        // 125
  dense[idx++] = static_cast<float>(std::min(cleanBottomTetrisRows, 16)) * 0.0625f;  // 126
  dense[idx++] = (coverRowsCount > 0) ? (coverFillSum / static_cast<float>(coverRowsCount)) : 0.0f; // 127
  dense[idx++] = static_cast<float>(std::clamp(minLeft5Margin, -6, 8)) * 0.125f;     // 128
  dense[idx++] = static_cast<float>(left5Blocked) * kInv7;                           // 129
  dense[idx++] = static_cast<float>(std::min(left5Excess, 10)) * 0.1f;               // 130
  dense[idx++] = static_cast<float>(std::clamp(minRight4Margin, -6, 8)) * 0.125f;    // 131
  dense[idx++] = static_cast<float>(right4Blocked) * 0.2f;                           // 132
  dense[idx++] = static_cast<float>(std::min(right4Excess, 10)) * 0.1f;              // 133
  dense[idx++] = static_cast<float>(std::clamp(minLeftLMargin, -6, 8)) * 0.125f;     // 134
  dense[idx++] = static_cast<float>(ctx.max5TapHeight) * 0.05f;                      // 135
  dense[idx++] = static_cast<float>(ctx.max4TapHeight) * 0.05f;                      // 136
  dense[idx++] = static_cast<float>(ctx.maxLeft5[0]) * 0.05f;                        // 137
  dense[idx++] = static_cast<float>(ctx.maxRight4[4]) * 0.05f;                       // 138
  dense[idx++] = static_cast<float>(std::clamp(maxLeft9 - ctx.max5TapHeight, -8, 12)) * 0.1f; // 139

  assert(idx == kLeafDenseDim);
  return numActive;
}

inline void extractLeafFeaturesDense(const uint16_t rows[kLeafRows], const LeafPhysicsContext &ctx,
                                     float out340[kLeafInDim]) noexcept {
  std::memset(out340, 0, sizeof(float) * kLeafSparseDim);
  uint16_t active[200];
  const int nAct = extractLeafFeaturesSparse(rows, ctx, active, out340 + kLeafSparseDim);
  for (int i = 0; i < nAct; ++i) {
    out340[active[i]] = 1.0f;
  }
}

static inline float dotProduct4x(const float *__restrict__ a, const float *__restrict__ b,
                                 int n) noexcept {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  int k = 0;
  for (; k + 4 <= n; k += 4) {
    s0 += a[k + 0] * b[k + 0];
    s1 += a[k + 1] * b[k + 1];
    s2 += a[k + 2] * b[k + 2];
    s3 += a[k + 3] * b[k + 3];
  }
  return (s0 + s1) + (s2 + s3);
}

struct LeafValueMlp {
  alignas(32) float w1[kLeafInDim][kLeafH1];
  alignas(32) float b1[kLeafH1];
  alignas(32) float w2[kLeafH1][kLeafH2];
  alignas(32) float b2[kLeafH2];
  alignas(32) float w3[kLeafOutDim][kLeafH2];
  alignas(32) float b3[kLeafOutDim];
  // Pre-folded Layer 3 heads: slot 0 = base (prevPiece < 0), slots 1..7 = base + centered delta[p]
  // Cuts Layer 3 work by 8x (2 dot products instead of 16 + runtime mean loop).
  alignas(32) float w3Eff[8][2][kLeafH2];
  alignas(32) float b3Eff[8][2];
  bool loaded = false;

  void buildFoldedHead() noexcept {
    // Slot 0: base (S_logit, A)
    std::memcpy(w3Eff[0][0], w3[0], sizeof(float) * kLeafH2);
    std::memcpy(w3Eff[0][1], w3[1], sizeof(float) * kLeafH2);
    b3Eff[0][0] = b3[0];
    b3Eff[0][1] = b3[1];

    // Precompute mean over 7 piece-delta rows for S and A
    float wSMean[kLeafH2] = {};
    float wAMean[kLeafH2] = {};
    float bSMean = 0.0f;
    float bAMean = 0.0f;
    for (int p = 0; p < 7; ++p) {
      bSMean += b3[2 + p];
      bAMean += b3[9 + p];
      for (int k = 0; k < kLeafH2; ++k) {
        wSMean[k] += w3[2 + p][k];
        wAMean[k] += w3[9 + p][k];
      }
    }
    constexpr float kInv7 = 1.0f / 7.0f;
    bSMean *= kInv7;
    bAMean *= kInv7;
    for (int k = 0; k < kLeafH2; ++k) {
      wSMean[k] *= kInv7;
      wAMean[k] *= kInv7;
    }

    for (int p = 0; p < 7; ++p) {
      b3Eff[1 + p][0] = b3[0] + (b3[2 + p] - bSMean);
      b3Eff[1 + p][1] = b3[1] + (b3[9 + p] - bAMean);
      for (int k = 0; k < kLeafH2; ++k) {
        w3Eff[1 + p][0][k] = w3[0][k] + (w3[2 + p][k] - wSMean[k]);
        w3Eff[1 + p][1][k] = w3[1][k] + (w3[9 + p][k] - wAMean[k]);
      }
    }
  }

  static bool allFinite(const float *arr, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
      if (!std::isfinite(arr[i])) return false;
    }
    return true;
  }

  bool load(const std::string &path, std::string *errOut = nullptr) {
    loaded = false;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
      if (errOut) *errOut = "Cannot open SRLV0001 model: " + path;
      return false;
    }
    const std::streamoff fsize = in.tellg();
    const uint64_t expectedSize = sizeof(LeafModelHeader) + sizeof(w1) + sizeof(b1) + sizeof(w2) +
                                  sizeof(b2) + sizeof(w3) + sizeof(b3);
    if (fsize < 0 || static_cast<uint64_t>(fsize) != expectedSize) {
      if (errOut) *errOut = "Unexpected SRLV0001 file size: " + path;
      return false;
    }
    in.seekg(0, std::ios::beg);
    LeafModelHeader hdr{};
    in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!in.good() || std::memcmp(hdr.magic, LEAF_MODEL_MAGIC, 8) != 0 || hdr.version != 1U ||
        hdr.inDim != kLeafInDim || hdr.h1 != kLeafH1 || hdr.h2 != kLeafH2 ||
        hdr.outDim != kLeafOutDim) {
      if (errOut) *errOut = "Invalid SRLV0001 header/dimensions: " + path;
      return false;
    }
    in.read(reinterpret_cast<char *>(w1), sizeof(w1));
    in.read(reinterpret_cast<char *>(b1), sizeof(b1));
    in.read(reinterpret_cast<char *>(w2), sizeof(w2));
    in.read(reinterpret_cast<char *>(b2), sizeof(b2));
    in.read(reinterpret_cast<char *>(w3), sizeof(w3));
    in.read(reinterpret_cast<char *>(b3), sizeof(b3));
    if (!in.good()) {
      if (errOut) *errOut = "Truncated SRLV0001 weights: " + path;
      return false;
    }
    if (!allFinite(&w1[0][0], kLeafInDim * kLeafH1) || !allFinite(b1, kLeafH1) ||
        !allFinite(&w2[0][0], kLeafH1 * kLeafH2) || !allFinite(b2, kLeafH2) ||
        !allFinite(&w3[0][0], kLeafOutDim * kLeafH2) || !allFinite(b3, kLeafOutDim)) {
      if (errOut) *errOut = "Non-finite weight in SRLV0001: " + path;
      return false;
    }
    buildFoldedHead();
    loaded = true;
    return true;
  }

  void computeH2(const uint16_t rows[kLeafRows], const LeafPhysicsContext &ctx,
                 float h2[kLeafH2]) const noexcept {
    assert(loaded);
    uint16_t active[200];
    float dense[kLeafDenseDim];
    const int nAct = extractLeafFeaturesSparse(rows, ctx, active, dense);

    alignas(32) float h1[kLeafH1];
    std::memcpy(h1, b1, sizeof(h1));

    // Sparse binary cells [0..199]: 4x unrolled pure additions
    int i = 0;
    for (; i + 4 <= nAct; i += 4) {
      const float *__restrict__ r0 = w1[active[i + 0]];
      const float *__restrict__ r1 = w1[active[i + 1]];
      const float *__restrict__ r2 = w1[active[i + 2]];
      const float *__restrict__ r3 = w1[active[i + 3]];
      for (int j = 0; j < kLeafH1; ++j) {
        h1[j] += (r0[j] + r1[j]) + (r2[j] + r3[j]);
      }
    }
    for (; i < nAct; ++i) {
      const float *__restrict__ wRow = w1[active[i]];
      for (int j = 0; j < kLeafH1; ++j) {
        h1[j] += wRow[j];
      }
    }
    // Dense physics/dig features [200..339]: skip exact zeros
    for (int d = 0; d < kLeafDenseDim; ++d) {
      const float v = dense[d];
      if (v != 0.0f) {
        const float *__restrict__ wRow = w1[kLeafSparseDim + d];
        for (int j = 0; j < kLeafH1; ++j) {
          h1[j] += v * wRow[j];
        }
      }
    }

    // Layer 2: skip dead ReLU neurons
    std::memcpy(h2, b2, sizeof(float) * kLeafH2);
    for (int j = 0; j < kLeafH1; ++j) {
      const float v = h1[j];
      if (v > 0.0f) {
        const float *__restrict__ wRow = w2[j];
        for (int k = 0; k < kLeafH2; ++k) {
          h2[k] += v * wRow[k];
        }
      }
    }
    for (int k = 0; k < kLeafH2; ++k) {
      h2[k] = (h2[k] > 0.0f) ? h2[k] : 0.0f;
    }
  }

  // Evaluates calibrated (S in [0,1], A in Teq) with optional prevPiece in 0..6 (-1 = base).
  // Uses pre-folded w3Eff (2 dot products instead of 16).
  void evalSA(const uint16_t rows[kLeafRows], const LeafPhysicsContext &ctx, int prevPiece,
              float &outS, float &outA) const noexcept {
    alignas(32) float h2[kLeafH2];
    computeH2(rows, ctx, h2);
    const int slot = (prevPiece >= 0 && prevPiece < 7) ? (1 + prevPiece) : 0;
    const float sLogit = b3Eff[slot][0] + dotProduct4x(w3Eff[slot][0], h2, kLeafH2);
    const float aVal = b3Eff[slot][1] + dotProduct4x(w3Eff[slot][1], h2, kLeafH2);
    outS = 1.0f / (1.0f + std::exp(-std::clamp(sLogit, -20.0f, 20.0f)));
    outA = aVal;
  }

  float evalValue(const uint16_t rows[kLeafRows], const LeafPhysicsContext &ctx, int prevPiece,
                  float lambda) const noexcept {
    float s = 0.0f;
    float a = 0.0f;
    evalSA(rows, ctx, prevPiece, s, a);
    return std::max(0.0f, lambda * s + a);
  }
};

} // namespace distill

#endif // CPP_DISTILL_LEAF_VALUE_MODEL_HPP
