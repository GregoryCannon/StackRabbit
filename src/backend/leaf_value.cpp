#include "leaf_value.hpp"
#include "../data/leaf_value_1_weights.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>

#ifdef _MSC_VER
#include <intrin.h>
#define SR_RESTRICT __restrict
#else
#define SR_RESTRICT __restrict__
#endif

static_assert(LEAF_H2 % 4 == 0, "LEAF_H2 must be a multiple of 4 for dotProduct4x");

namespace {

inline int leafPopcount10(uint16_t x) {
  unsigned int v = static_cast<unsigned int>(x & 0x3FFU);
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
  return static_cast<int>(__popcnt(v));
#elif defined(__GNUC__) || defined(__clang__)
  return __builtin_popcount(v);
#else
  v -= (v >> 1) & 0x555U;
  v = (v & 0x333U) + ((v >> 2) & 0x333U);
  return static_cast<int>((v & 0xFU) + ((v >> 4) & 0xFU) + (v >> 8));
#endif
}

inline int leafCtz16(uint16_t x) {
  assert(x != 0U);
  const unsigned int v = static_cast<unsigned int>(x);
#ifdef _MSC_VER
  unsigned long idx = 0;
  _BitScanForward(&idx, v);
  return static_cast<int>(idx);
#else
  return __builtin_ctz(v);
#endif
}

inline int clampInt(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

inline float clampFloat(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

inline float dotProduct4x(const float *SR_RESTRICT a, const float *SR_RESTRICT b, int n) {
  float s0 = 0.0f;
  float s1 = 0.0f;
  float s2 = 0.0f;
  float s3 = 0.0f;
  int k = 0;
  for (; k + 4 <= n; k += 4) {
    s0 += a[k + 0] * b[k + 0];
    s1 += a[k + 1] * b[k + 1];
    s2 += a[k + 2] * b[k + 2];
    s3 += a[k + 3] * b[k + 3];
  }
  return (s0 + s1) + (s2 + s3);
}

void computeLeafH2(const unsigned int board[LEAF_ROWS], const LeafPhysicsContext &ctx,
                   float h2[LEAF_H2]) {
  uint16_t active[LEAF_SPARSE_DIM];
  float dense[LEAF_DENSE_DIM];
  const int nAct = extractLeafFeaturesSparse(board, ctx, active, dense);

  alignas(32) float h1[LEAF_H1];
  std::memcpy(h1, leaf_value_weights::B1, sizeof(h1));

  // Sparse binary cells [0..199]: 4x unrolled pure additions.
  int i = 0;
  for (; i + 4 <= nAct; i += 4) {
    const float *SR_RESTRICT r0 = leaf_value_weights::W1[active[i + 0]];
    const float *SR_RESTRICT r1 = leaf_value_weights::W1[active[i + 1]];
    const float *SR_RESTRICT r2 = leaf_value_weights::W1[active[i + 2]];
    const float *SR_RESTRICT r3 = leaf_value_weights::W1[active[i + 3]];
    for (int j = 0; j < LEAF_H1; ++j) {
      h1[j] += (r0[j] + r1[j]) + (r2[j] + r3[j]);
    }
  }
  for (; i < nAct; ++i) {
    const float *SR_RESTRICT wRow = leaf_value_weights::W1[active[i]];
    for (int j = 0; j < LEAF_H1; ++j) {
      h1[j] += wRow[j];
    }
  }

  // Dense physics/dig features [200..339]: skip exact zeros.
  for (int d = 0; d < LEAF_DENSE_DIM; ++d) {
    const float v = dense[d];
    if (v != 0.0f) {
      const float *SR_RESTRICT wRow = leaf_value_weights::W1[LEAF_SPARSE_DIM + d];
      for (int j = 0; j < LEAF_H1; ++j) {
        h1[j] += v * wRow[j];
      }
    }
  }

  // Layer 2: skip dead ReLU neurons.
  std::memcpy(h2, leaf_value_weights::B2, sizeof(float) * LEAF_H2);
  for (int j = 0; j < LEAF_H1; ++j) {
    const float v = h1[j];
    if (v > 0.0f) {
      const float *SR_RESTRICT wRow = leaf_value_weights::W2[j];
      for (int k = 0; k < LEAF_H2; ++k) {
        h2[k] += v * wRow[k];
      }
    }
  }
  for (int k = 0; k < LEAF_H2; ++k) {
    h2[k] = (h2[k] > 0.0f) ? h2[k] : 0.0f;
  }
}

} // namespace

LeafPhysicsContext makeLeafPhysicsContext(const PieceRangeContext &prc) {
  LeafPhysicsContext out = {};
  for (int c = 0; c < 7; ++c) {
    out.maxLeft5[c] = prc.maxAccessibleLeft5Surface[c];
  }
  for (int c = 0; c < 5; ++c) {
    out.maxRight4[c] = prc.maxAccessibleRightSurface[5 + c];
  }
  for (int c = 0; c < 5; ++c) {
    out.maxLeftL[c] = prc.maxAccessibleLeftLPieceSurface[c];
  }
  out.max5TapHeight = prc.max5TapHeight;
  out.max4TapHeight = prc.max4TapHeight;
  return out;
}

int extractLeafFeaturesSparse(const unsigned int board[LEAF_ROWS], const LeafPhysicsContext &ctx,
                              uint16_t activeCells[LEAF_SPARSE_DIM], float dense[LEAF_DENSE_DIM]) {
  int surface[LEAF_COLS] = {};
  int numActive = 0;
  uint16_t seenAbove = 0U;

  // Pass 1: active sparse cells and top-of-column surface heights.
  for (int r = 0; r < LEAF_ROWS; ++r) {
    const uint16_t row = static_cast<uint16_t>(board[r] & 0x3FFU);
    if (row == 0U) {
      continue;
    }
    uint16_t newTops = static_cast<uint16_t>(row & ~seenAbove);
    seenAbove |= row;
    while (newTops != 0U) {
      const int bit = leafCtz16(newTops);
      surface[9 - bit] = LEAF_ROWS - r;
      newTops &= static_cast<uint16_t>(newTops - 1U);
    }
    uint16_t tmp = row;
    while (tmp != 0U) {
      const int bit = leafCtz16(tmp);
      activeCells[numActive++] = static_cast<uint16_t>(r * 10 + (9 - bit));
      tmp &= static_cast<uint16_t>(tmp - 1U);
    }
  }

  int colHoles[LEAF_COLS] = {};
  int colBurial[LEAF_COLS] = {};
  int colLowestHoleRow[LEAF_COLS];
  int colHighestHoleRow[LEAF_COLS];
  for (int c = 0; c < LEAF_COLS; ++c) {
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
  int hwRowMask[LEAF_ROWS] = {};

  // Pass 2: bitmask hole, sky-open overhang, and hole-cap extraction.
  uint16_t coverAbove = 0U;
  for (int r = 0; r < LEAF_ROWS; ++r) {
    const uint16_t row = static_cast<uint16_t>(board[r] & 0x3FFU);
    if ((row | coverAbove) == 0U) {
      continue;
    }

    if (r + 1 < LEAF_ROWS) {
      const uint16_t nextEmpty =
          static_cast<uint16_t>(~(static_cast<uint16_t>(board[r + 1] & 0x3FFU))) & 0x3FEU;
      const uint16_t capMask = static_cast<uint16_t>(row & nextEmpty);
      if (capMask != 0U) {
        holeCapRows++;
        holeCapCount += leafPopcount10(capMask);
      }
    }

    uint16_t holeMask = static_cast<uint16_t>(coverAbove & ~row);
    coverAbove |= row;
    while (holeMask != 0U) {
      const int bit = leafCtz16(holeMask);
      const int c = 9 - bit;
      colHoles[c]++;
      if (colHighestHoleRow[c] < 0) {
        colHighestHoleRow[c] = r;
      }
      colLowestHoleRow[c] = r;
      if (c < 9) {
        anyHoleLeft9 = 1;
        const int hh = LEAF_ROWS - r;
        if (hh > highestHoleHeight) {
          highestHoleHeight = hh;
        }
        if (hh < lowestHoleHeight) {
          lowestHoleHeight = hh;
        }
        const bool leftOpen = (c > 0) && (r < LEAF_ROWS - surface[c - 1]);
        const bool rightOpen = (c < 9) && (r < LEAF_ROWS - surface[c + 1]);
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
  for (int c = 0; c < LEAF_COLS; ++c) {
    if (colLowestHoleRow[c] >= 0) {
      const int topRow = LEAF_ROWS - surface[c];
      int buried = 0;
      for (int r = topRow; r < colLowestHoleRow[c]; ++r) {
        if (((board[r] >> (9 - c)) & 1U) != 0U) {
          buried++;
          if (c < 9) {
            hwRowMask[r] = 1;
          }
        }
      }
      colBurial[c] = buried;
    }
  }
  for (int r = 0; r < LEAF_ROWS; ++r) {
    holeWeight += hwRowMask[r];
  }

  int diagMis1 = 0;
  int diagMis2 = 0;
  for (int c = 0; c < 9; ++c) {
    if (colHighestHoleRow[c] < 0) {
      continue;
    }
    if (c + 1 < 9
        && colHighestHoleRow[c + 1] >= 0
        && colHighestHoleRow[c] != colHighestHoleRow[c + 1]) {
      diagMis1++;
    }
    if (c + 2 < 9
        && colHighestHoleRow[c + 2] >= 0
        && colHighestHoleRow[c] != colHighestHoleRow[c + 2]) {
      diagMis2++;
    }
  }

  int idx = 0;
  int maxH = 0;
  int maxLeft9 = 0;
  int minLeft9 = 20;
  int sumLeft9 = 0;
  int centerMaxH = 0;
  for (int c = 0; c < LEAF_COLS; ++c) {
    const int h = surface[c];
    if (h > maxH) {
      maxH = h;
    }
    if (c < 9) {
      if (h > maxLeft9) {
        maxLeft9 = h;
      }
      if (h < minLeft9) {
        minLeft9 = h;
      }
      sumLeft9 += h;
    }
    if (c >= 3 && c <= 6 && h > centerMaxH) {
      centerMaxH = h;
    }
    dense[idx++] = static_cast<float>(h) * 0.05f;
  }
  for (int c = 0; c < LEAF_COLS; ++c) {
    dense[idx++] = static_cast<float>(std::min(colHoles[c], 10)) * 0.1f;
  }

  const int col9TopRow = LEAF_ROWS - surface[9];
  int tetrisReadyRows = 0;
  float coverFillSum = 0.0f;
  int coverRowsCount = 0;
  int col9FilledCells = 0;
  for (int r = 0; r < LEAF_ROWS; ++r) {
    const uint16_t row = static_cast<uint16_t>(board[r] & 0x3FFU);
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
    for (int r = LEAF_ROWS - 1; r >= 0; --r) {
      if ((board[r] & 0x3FFU) == 0x3FEU) {
        cleanBottomTetrisRows++;
      } else {
        break;
      }
    }
  }

  for (int c = 0; c < LEAF_COLS; ++c) {
    dense[idx++] = static_cast<float>(colBurial[c]) * 0.05f;
  }
  for (int r = 0; r < LEAF_ROWS; ++r) {
    dense[idx++] = static_cast<float>(hwRowMask[r]);
  }

  const float kInv6 = 1.0f / 6.0f;
  const float kInv7 = 1.0f / 7.0f;
  const float kInv9 = 1.0f / 9.0f;
  int flatSpots = 0;
  int bumpiness = 0;
  for (int c = 0; c < 9; ++c) {
    const int d = surface[c + 1] - surface[c];
    if (c < 8) {
      if (d == 0) {
        flatSpots++;
      }
      bumpiness += std::abs(d);
    }
    dense[idx++] = static_cast<float>(clampInt(d, -6, 6)) * kInv6;
  }

  int lineDeps = 0;
  for (int c = 0; c < LEAF_COLS; ++c) {
    const int lh = (c == 0) ? 20 : surface[c - 1];
    const int rh = (c == 9) ? 20 : surface[c + 1];
    const int well = std::max(0, std::min(lh, rh) - surface[c]);
    if (c < 9 && well >= 3) {
      lineDeps++;
    }
    dense[idx++] = static_cast<float>(std::min(well, 10)) * 0.1f;
  }

  int minLeft5Margin = 20;
  int left5Blocked = 0;
  int left5Excess = 0;
  for (int c = 0; c < 7; ++c) {
    const int m = ctx.maxLeft5[c] - surface[c];
    if (m < minLeft5Margin) {
      minLeft5Margin = m;
    }
    if (m < 0) {
      left5Blocked++;
      left5Excess = std::max(left5Excess, -m);
    }
    dense[idx++] = static_cast<float>(clampInt(m, -6, 8)) * 0.125f;
  }

  int minRight4Margin = 20;
  int right4Blocked = 0;
  int right4Excess = 0;
  for (int c = 5; c < 10; ++c) {
    const int m = ctx.maxRight4[c - 5] - surface[c];
    if (m < minRight4Margin) {
      minRight4Margin = m;
    }
    if (m < 0) {
      right4Blocked++;
      right4Excess = std::max(right4Excess, -m);
    }
    dense[idx++] = static_cast<float>(clampInt(m, -6, 8)) * 0.125f;
  }

  int minLeftLMargin = 20;
  for (int c = 0; c < 5; ++c) {
    const int m = ctx.maxLeftL[c] - surface[c];
    if (m < minLeftLMargin) {
      minLeftLMargin = m;
    }
    dense[idx++] = static_cast<float>(clampInt(m, -6, 8)) * 0.125f;
  }

  const float avgLeft4 =
      0.25f * static_cast<float>(surface[0] + surface[1] + surface[2] + surface[3]);
  const float avgRight4 =
      0.25f * static_cast<float>(surface[5] + surface[6] + surface[7] + surface[8]);
  const float leftToRightSlope = (avgLeft4 - avgRight4) * 0.1f;
  const int wellDepth = std::max(0, minLeft9 - surface[9]);

  dense[idx++] = static_cast<float>(maxH) * 0.05f;
  dense[idx++] = static_cast<float>(maxLeft9) * 0.05f;
  dense[idx++] = static_cast<float>(centerMaxH) * 0.05f;
  dense[idx++] = (static_cast<float>(sumLeft9) * kInv9) * 0.05f;
  dense[idx++] = clampFloat(leftToRightSlope, -1.5f, 1.5f);
  dense[idx++] = static_cast<float>(std::min(wellDepth, 10)) * 0.1f;
  dense[idx++] = static_cast<float>(std::min(col9FilledCells, 10)) * 0.1f;
  dense[idx++] = static_cast<float>(holeWeight) * 0.05f;
  dense[idx++] = static_cast<float>(std::min(trueHoles, 20)) * 0.1f;
  dense[idx++] = static_cast<float>(std::min(openOverhangs, 10)) * 0.1f;
  dense[idx++] = static_cast<float>(std::min(holeCapRows, 10)) * 0.1f;
  dense[idx++] = static_cast<float>(std::min(holeCapCount, 20)) * 0.1f;
  dense[idx++] = static_cast<float>(highestHoleHeight) * 0.05f;
  dense[idx++] = static_cast<float>(lowestHoleHeight) * 0.05f;
  dense[idx++] = static_cast<float>(std::min(diagMis1, 8)) * 0.125f;
  dense[idx++] = static_cast<float>(std::min(diagMis2, 7)) * kInv7;
  dense[idx++] = static_cast<float>(flatSpots) * 0.125f;
  dense[idx++] = static_cast<float>(std::min(bumpiness, 40)) * 0.025f;
  dense[idx++] = static_cast<float>(std::min(lineDeps, 5)) * 0.2f;
  dense[idx++] = static_cast<float>(std::min(tetrisReadyRows, 16)) * 0.0625f;
  dense[idx++] = static_cast<float>(std::min(cleanBottomTetrisRows, 16)) * 0.0625f;
  dense[idx++] = (coverRowsCount > 0) ? (coverFillSum / static_cast<float>(coverRowsCount)) : 0.0f;
  dense[idx++] = static_cast<float>(clampInt(minLeft5Margin, -6, 8)) * 0.125f;
  dense[idx++] = static_cast<float>(left5Blocked) * kInv7;
  dense[idx++] = static_cast<float>(std::min(left5Excess, 10)) * 0.1f;
  dense[idx++] = static_cast<float>(clampInt(minRight4Margin, -6, 8)) * 0.125f;
  dense[idx++] = static_cast<float>(right4Blocked) * 0.2f;
  dense[idx++] = static_cast<float>(std::min(right4Excess, 10)) * 0.1f;
  dense[idx++] = static_cast<float>(clampInt(minLeftLMargin, -6, 8)) * 0.125f;
  dense[idx++] = static_cast<float>(ctx.max5TapHeight) * 0.05f;
  dense[idx++] = static_cast<float>(ctx.max4TapHeight) * 0.05f;
  dense[idx++] = static_cast<float>(ctx.maxLeft5[0]) * 0.05f;
  dense[idx++] = static_cast<float>(ctx.maxRight4[4]) * 0.05f;
  dense[idx++] = static_cast<float>(clampInt(maxLeft9 - ctx.max5TapHeight, -8, 12)) * 0.1f;

  assert(idx == LEAF_DENSE_DIM);
  return numActive;
}

LeafEvalSA evalLeafValueSA(const unsigned int board[LEAF_ROWS], const LeafPhysicsContext &ctx,
                           int prevPiece) {
  alignas(32) float h2[LEAF_H2];
  computeLeafH2(board, ctx, h2);
  const int slot = (prevPiece >= 0 && prevPiece < 7) ? (1 + prevPiece) : 0;
  const float sLogit = leaf_value_weights::B3_EFF[slot][0]
                       + dotProduct4x(leaf_value_weights::W3_EFF[slot][0], h2, LEAF_H2);
  const float aVal = leaf_value_weights::B3_EFF[slot][1]
                     + dotProduct4x(leaf_value_weights::W3_EFF[slot][1], h2, LEAF_H2);
  const float sVal = 1.0f / (1.0f + std::exp(-clampFloat(sLogit, -20.0f, 20.0f)));
  return {sVal, aVal};
}

LeafEvalSA evalLeafValueSA(const unsigned int board[LEAF_ROWS], const PieceRangeContext &prc,
                           int prevPiece) {
  const LeafPhysicsContext ctx = makeLeafPhysicsContext(prc);
  return evalLeafValueSA(board, ctx, prevPiece);
}
