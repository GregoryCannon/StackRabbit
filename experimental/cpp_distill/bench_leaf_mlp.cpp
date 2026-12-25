// Micro-benchmark for candidate C++ leaf-value MLP architectures (native & Emscripten WASM).
//
// Measures realistic board feature extraction + sparse-input MLP forward pass for:
//   - 256x64 fp32 (~420 KB weights)
//   - 192x64 fp32 (~315 KB weights)
//   - 256x64 int8 (~105 KB quantized weights)
//   - 192x64 int8 (~79 KB quantized weights)
//
// Compile (native):
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror -pthread \
//     experimental/cpp_distill/bench_leaf_mlp.cpp -o build/cpp_distill/bench_leaf_mlp
// Compile (WASM scalar):
//   em++ -O3 -std=c++17 -Wall -Wextra -Werror \
//     experimental/cpp_distill/bench_leaf_mlp.cpp -o build/cpp_distill/bench_leaf_mlp_scalar.js
// Compile (WASM SIMD128):
//   em++ -O3 -msimd128 -std=c++17 -Wall -Wextra -Werror \
//     experimental/cpp_distill/bench_leaf_mlp.cpp -o build/cpp_distill/bench_leaf_mlp_simd.js

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifndef __EMSCRIPTEN__
#include <thread>
#endif

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace {

constexpr int kRows = 20;
constexpr int kCols = 10;
constexpr int kInDim = 355;
constexpr int kH2 = 64;
constexpr int kOutDim = 16; // e.g., (S_base, A_base) + 7x(S_delta, A_delta)
constexpr int kBoardPool = 1024;

struct TestBoard {
  uint16_t rows[kRows];
  int surface[kCols];
  int maxLeft5[kCols];
  int maxRight4[kCols];
  int max5TapHeight;
  int max4TapHeight;
  int gravity;
};

static inline int popcount10(uint16_t x) noexcept {
  return __builtin_popcount(static_cast<unsigned int>(x & 0x3FFU));
}

// Extracts ~355 physics-relative features matching the planned leafValue layout:
//   [  0..199] raw binary board cells (sparse: only active indices recorded for Layer 1)
//   [200..354] dense structural, dig, cover-row, well, and PieceRangeContext clearance features
static inline int extractLeafFeatures(const TestBoard &b, uint16_t activeCells[200],
                                      float dense[kInDim - 200]) noexcept {
  int numActive = 0;
  int colHoles[kCols] = {};
  int colBurial[kCols] = {};
  int trueHoles = 0;
  int openOverhangs = 0;
  int holeCapRows = 0;
  int holeCapCount = 0;
  int holeWeight = 0;
  int hwRowMask[kRows] = {};
  int colLowestHoleRow[kCols];
  for (int c = 0; c < kCols; ++c) {
    colLowestHoleRow[c] = -1;
  }

  for (int r = 0; r < kRows; ++r) {
    const uint16_t row = b.rows[r] & 0x3FFU;
    int rowHasHoleBelow = 0;
    int rowCaps = 0;
    uint16_t tmp = row;
    while (tmp != 0U) {
      const int bit = __builtin_ctz(static_cast<unsigned int>(tmp));
      const int c = 9 - bit;
      activeCells[numActive++] = static_cast<uint16_t>(r * 10 + c);
      tmp &= static_cast<uint16_t>(tmp - 1U);
    }
    for (int c = 0; c < kCols; ++c) {
      const int topRow = kRows - b.surface[c];
      const bool filled = ((row >> (9 - c)) & 1U) != 0U;
      if (!filled && r > topRow) {
        if (c < 9) {
          colHoles[c]++;
          colLowestHoleRow[c] = r;
          const bool leftOpen = (c > 0) && (((row >> (9 - (c - 1))) & 1U) == 0U);
          const bool rightOpen = (c < 9) && (((row >> (9 - (c + 1))) & 1U) == 0U);
          if (leftOpen || rightOpen) {
            openOverhangs++;
          } else {
            trueHoles++;
          }
        }
      }
      if (filled && r + 1 < kRows) {
        const bool belowEmpty = (((b.rows[r + 1] >> (9 - c)) & 1U) == 0U);
        if (belowEmpty && c < 9) {
          rowCaps++;
        }
      }
    }
    if (rowCaps > 0) {
      holeCapRows++;
      holeCapCount += rowCaps;
    }
    (void)rowHasHoleBelow;
  }

  for (int c = 0; c < kCols; ++c) {
    if (colLowestHoleRow[c] >= 0) {
      const int topRow = kRows - b.surface[c];
      int buried = 0;
      for (int r = topRow; r < colLowestHoleRow[c]; ++r) {
        if (((b.rows[r] >> (9 - c)) & 1U) != 0U) {
          buried++;
          hwRowMask[r] = 1;
        }
      }
      colBurial[c] = buried;
    }
  }
  for (int r = 0; r < kRows; ++r) {
    holeWeight += hwRowMask[r];
  }

  int idx = 0;
  // [0..9] normalized column heights
  int maxH = 0;
  int centerMaxH = 0;
  for (int c = 0; c < kCols; ++c) {
    const int h = b.surface[c];
    if (h > maxH) maxH = h;
    if (c >= 3 && c <= 6 && h > centerMaxH) centerMaxH = h;
    dense[idx++] = static_cast<float>(h) * 0.05f;
  }
  // [10..19] normalized per-column hole counts
  for (int c = 0; c < kCols; ++c) {
    dense[idx++] = static_cast<float>(std::min(colHoles[c], 10)) * 0.1f;
  }
  // [20..39] row fill fractions
  int tetrisReadyRows = 0;
  float coverFillSum = 0.0f;
  int coverRowsCount = 0;
  for (int r = 0; r < kRows; ++r) {
    const int pc = popcount10(b.rows[r]);
    dense[idx++] = static_cast<float>(pc) * 0.1f;
    if ((b.rows[r] & 0x3FFU) == 0x3FEU) {
      tetrisReadyRows++;
    }
    if (hwRowMask[r] != 0) {
      coverFillSum += static_cast<float>(pc) * 0.1f;
      coverRowsCount++;
    }
  }
  // [40..49] per-column burial
  for (int c = 0; c < kCols; ++c) {
    dense[idx++] = static_cast<float>(colBurial[c]) * 0.05f;
  }
  // [50..69] hole-weight row mask
  for (int r = 0; r < kRows; ++r) {
    dense[idx++] = static_cast<float>(hwRowMask[r]);
  }
  // [70..78] column diffs
  int flatSpots = 0;
  int bumpiness = 0;
  for (int c = 0; c < 9; ++c) {
    const int d = b.surface[c + 1] - b.surface[c];
    if (d == 0) flatSpots++;
    if (c < 8) bumpiness += std::abs(d);
    dense[idx++] = static_cast<float>(std::clamp(d, -6, 6)) / 6.0f;
  }
  // [79..88] column wells
  for (int c = 0; c < kCols; ++c) {
    const int lh = (c == 0) ? 20 : b.surface[c - 1];
    const int rh = (c == 9) ? 20 : b.surface[c + 1];
    const int well = std::max(0, std::min(lh, rh) - b.surface[c]);
    dense[idx++] = static_cast<float>(std::min(well, 10)) * 0.1f;
  }
  // [89..95] left-5 clearance margins for cols 0..6
  int minLeft5Margin = 20;
  int left5Blocked = 0;
  int left5Excess = 0;
  for (int c = 0; c < 7; ++c) {
    const int m = b.maxLeft5[c] - b.surface[c];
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
    const int m = b.maxRight4[c] - b.surface[c];
    if (m < minRight4Margin) minRight4Margin = m;
    if (m < 0) {
      right4Blocked++;
      right4Excess = std::max(right4Excess, -m);
    }
    dense[idx++] = static_cast<float>(std::clamp(m, -6, 8)) * 0.125f;
  }
  // [101..124] summary globals + physics descriptors + padding to 155 dense features
  dense[idx++] = static_cast<float>(maxH) * 0.05f;
  dense[idx++] = static_cast<float>(centerMaxH) * 0.05f;
  dense[idx++] = static_cast<float>(holeWeight) * 0.05f;
  dense[idx++] = static_cast<float>(std::min(trueHoles, 20)) * 0.1f;
  dense[idx++] = static_cast<float>(std::min(openOverhangs, 10)) * 0.1f;
  dense[idx++] = static_cast<float>(std::min(holeCapRows, 10)) * 0.1f;
  dense[idx++] = static_cast<float>(std::min(holeCapCount, 20)) * 0.1f;
  dense[idx++] = static_cast<float>(flatSpots) / 9.0f;
  dense[idx++] = static_cast<float>(std::min(bumpiness, 40)) * 0.025f;
  dense[idx++] = static_cast<float>(std::min(tetrisReadyRows, 16)) * 0.0625f;
  dense[idx++] = (coverRowsCount > 0) ? (coverFillSum / static_cast<float>(coverRowsCount)) : 0.0f;
  dense[idx++] = static_cast<float>(std::clamp(minLeft5Margin, -6, 8)) * 0.125f;
  dense[idx++] = static_cast<float>(left5Blocked) / 7.0f;
  dense[idx++] = static_cast<float>(std::min(left5Excess, 10)) * 0.1f;
  dense[idx++] = static_cast<float>(std::clamp(minRight4Margin, -6, 8)) * 0.125f;
  dense[idx++] = static_cast<float>(right4Blocked) / 5.0f;
  dense[idx++] = static_cast<float>(std::min(right4Excess, 10)) * 0.1f;
  dense[idx++] = static_cast<float>(b.max5TapHeight) * 0.05f;
  dense[idx++] = static_cast<float>(b.max4TapHeight) * 0.05f;
  dense[idx++] = 1.0f / static_cast<float>(b.gravity);
  dense[idx++] = static_cast<float>(b.maxLeft5[0]) * 0.05f;
  dense[idx++] = static_cast<float>(b.maxRight4[9]) * 0.05f;
  while (idx < kInDim - 200) {
    dense[idx++] = 0.0f;
  }
  return numActive;
}

template <int H1> struct MlpFp32 {
  alignas(32) float w1[kInDim][H1];
  alignas(32) float b1[H1];
  alignas(32) float w2[H1][kH2];
  alignas(32) float b2[kH2];
  alignas(32) float w3[kOutDim][kH2];
  alignas(32) float b3[kOutDim];

  void initDeterministic() {
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(H1);
    auto nextF = [&]() -> float {
      rng ^= rng >> 12;
      rng ^= rng << 25;
      rng ^= rng >> 27;
      const uint32_t v = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 40);
      return (static_cast<float>(v) / 8388608.0f - 1.0f) * 0.12f;
    };
    for (int i = 0; i < kInDim; ++i)
      for (int j = 0; j < H1; ++j) w1[i][j] = nextF();
    for (int j = 0; j < H1; ++j) b1[j] = nextF() * 0.5f;
    for (int i = 0; i < H1; ++i)
      for (int j = 0; j < kH2; ++j) w2[i][j] = nextF();
    for (int j = 0; j < kH2; ++j) b2[j] = nextF() * 0.5f;
    for (int i = 0; i < kOutDim; ++i)
      for (int j = 0; j < kH2; ++j) w3[i][j] = nextF();
    for (int i = 0; i < kOutDim; ++i) b3[i] = nextF() * 0.5f;
  }

  float eval(const TestBoard &b) const noexcept {
    uint16_t active[200];
    float dense[kInDim - 200];
    const int nAct = extractLeafFeatures(b, active, dense);

    alignas(32) float h1[H1];
    std::memcpy(h1, b1, sizeof(h1));

    // Sparse binary cells [0..199]: pure additions
    for (int a = 0; a < nAct; ++a) {
      const float *row = w1[active[a]];
      for (int j = 0; j < H1; ++j) {
        h1[j] += row[j];
      }
    }
    // Dense engineered & clearance features [200..354]
    for (int i = 0; i < kInDim - 200; ++i) {
      const float x = dense[i];
      if (x != 0.0f) {
        const float *row = w1[200 + i];
        for (int j = 0; j < H1; ++j) {
          h1[j] += x * row[j];
        }
      }
    }

    alignas(32) float h2[kH2];
    std::memcpy(h2, b2, sizeof(h2));
    for (int i = 0; i < H1; ++i) {
      const float v = h1[i];
      if (v > 0.0f) {
        const float *row = w2[i];
        for (int j = 0; j < kH2; ++j) {
          h2[j] += v * row[j];
        }
      }
    }

    for (int j = 0; j < kH2; ++j) {
      h2[j] = h2[j] > 0.0f ? h2[j] : 0.0f;
    }

    // Two outputs (S_logit, A) — or first 2 base outputs
    float s = b3[0];
    float a = b3[1];
    for (int j = 0; j < kH2; ++j) {
      s += w3[0][j] * h2[j];
      a += w3[1][j] * h2[j];
    }
    const float surv = 1.0f / (1.0f + std::exp(-s));
    return surv * 8.0f + a;
  }
};

template <int H1> struct MlpInt8 {
  alignas(32) int8_t w1[kInDim][H1];
  float w1Scale[kInDim];
  alignas(32) float b1[H1];
  alignas(32) int8_t w2[H1][kH2];
  float w2Scale[H1];
  alignas(32) float b2[kH2];
  alignas(32) float w3[kOutDim][kH2];
  alignas(32) float b3[kOutDim];

  void quantizeFrom(const MlpFp32<H1> &src) {
    for (int i = 0; i < kInDim; ++i) {
      float mx = 1e-6f;
      for (int j = 0; j < H1; ++j) mx = std::max(mx, std::fabs(src.w1[i][j]));
      w1Scale[i] = mx / 127.0f;
      const float inv = 127.0f / mx;
      for (int j = 0; j < H1; ++j) {
        w1[i][j] = static_cast<int8_t>(std::lrint(src.w1[i][j] * inv));
      }
    }
    std::memcpy(b1, src.b1, sizeof(b1));
    for (int i = 0; i < H1; ++i) {
      float mx = 1e-6f;
      for (int j = 0; j < kH2; ++j) mx = std::max(mx, std::fabs(src.w2[i][j]));
      w2Scale[i] = mx / 127.0f;
      const float inv = 127.0f / mx;
      for (int j = 0; j < kH2; ++j) {
        w2[i][j] = static_cast<int8_t>(std::lrint(src.w2[i][j] * inv));
      }
    }
    std::memcpy(b2, src.b2, sizeof(b2));
    std::memcpy(w3, src.w3, sizeof(w3));
    std::memcpy(b3, src.b3, sizeof(b3));
  }

  float eval(const TestBoard &b) const noexcept {
    uint16_t active[200];
    float dense[kInDim - 200];
    const int nAct = extractLeafFeatures(b, active, dense);

    alignas(32) float h1[H1];
    std::memcpy(h1, b1, sizeof(h1));

    for (int a = 0; a < nAct; ++a) {
      const int rIdx = active[a];
      const int8_t *row = w1[rIdx];
      const float sc = w1Scale[rIdx];
      for (int j = 0; j < H1; ++j) {
        h1[j] += sc * static_cast<float>(row[j]);
      }
    }
    for (int i = 0; i < kInDim - 200; ++i) {
      const float x = dense[i];
      if (x != 0.0f) {
        const int rIdx = 200 + i;
        const int8_t *row = w1[rIdx];
        const float sc = x * w1Scale[rIdx];
        for (int j = 0; j < H1; ++j) {
          h1[j] += sc * static_cast<float>(row[j]);
        }
      }
    }

    alignas(32) float h2[kH2];
    std::memcpy(h2, b2, sizeof(h2));
    for (int i = 0; i < H1; ++i) {
      const float v = h1[i];
      if (v > 0.0f) {
        const int8_t *row = w2[i];
        const float sc = v * w2Scale[i];
        for (int j = 0; j < kH2; ++j) {
          h2[j] += sc * static_cast<float>(row[j]);
        }
      }
    }

    for (int j = 0; j < kH2; ++j) {
      h2[j] = h2[j] > 0.0f ? h2[j] : 0.0f;
    }

    float s = b3[0];
    float a = b3[1];
    for (int j = 0; j < kH2; ++j) {
      s += w3[0][j] * h2[j];
      a += w3[1][j] * h2[j];
    }
    const float surv = 1.0f / (1.0f + std::exp(-s));
    return surv * 8.0f + a;
  }
};

std::vector<TestBoard> buildBoardPool() {
  std::vector<TestBoard> pool(kBoardPool);
  uint64_t rng = 0x123456789ABCDEF0ULL;
  auto nextU32 = [&]() -> uint32_t {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
  };
  const int leftCeil[3][10] = {
      {6, 6, 8, 10, 12, 14, 16, 20, 20, 20},
      {10, 10, 12, 14, 16, 18, 19, 20, 20, 20},
      {14, 14, 15, 16, 17, 18, 19, 20, 20, 20},
  };
  const int rightCeil[3][10] = {
      {20, 20, 20, 20, 20, 14, 12, 10, 9, 9},
      {20, 20, 20, 20, 20, 17, 15, 13, 12, 12},
      {20, 20, 20, 20, 20, 18, 17, 16, 15, 15},
  };
  const int max5s[3] = {6, 10, 14};
  const int max4s[3] = {9, 12, 15};
  const int gravs[3] = {2, 3, 2};

  for (int i = 0; i < kBoardPool; ++i) {
    TestBoard &b = pool[i];
    std::memset(&b, 0, sizeof(b));
    const int reg = i % 3;
    b.max5TapHeight = max5s[reg];
    b.max4TapHeight = max4s[reg];
    b.gravity = gravs[reg];
    for (int c = 0; c < 10; ++c) {
      b.maxLeft5[c] = leftCeil[reg][c];
      b.maxRight4[c] = rightCeil[reg][c];
    }
    const int baseH = 3 + static_cast<int>(nextU32() % 10);
    const bool messy = (i % 4 == 0);
    for (int c = 0; c < 9; ++c) {
      const int h = std::clamp(baseH + static_cast<int>(nextU32() % 5) - 2, 0, 16);
      b.surface[c] = h;
      for (int r = kRows - h; r < kRows; ++r) {
        const bool skipHole = messy && (r > kRows - h) && ((nextU32() % 11) == 0);
        if (!skipHole) {
          b.rows[r] |= static_cast<uint16_t>(1U << (9 - c));
        }
      }
    }
    b.surface[9] = (i % 8 == 0) ? static_cast<int>(nextU32() % 4) : 0;
    for (int r = kRows - b.surface[9]; r < kRows; ++r) {
      b.rows[r] |= 1U;
    }
  }
  return pool;
}

template <typename Net>
void runBench(const char *label, const Net &net, const std::vector<TestBoard> &pool, int iters,
              size_t bytes) {
  using Clock = std::chrono::steady_clock;
  volatile float sink = 0.0f;
  // Warmup
  for (int i = 0; i < 2000; ++i) {
    sink += net.eval(pool[i & (kBoardPool - 1)]);
  }
  const auto t0 = Clock::now();
  float acc = 0.0f;
  for (int i = 0; i < iters; ++i) {
    acc += net.eval(pool[i & (kBoardPool - 1)]);
  }
  const auto t1 = Clock::now();
  sink += acc;
  const double sec = std::chrono::duration<double>(t1 - t0).count();
  const double usPerBoard = (sec * 1e6) / static_cast<double>(iters);
  const double bps = static_cast<double>(iters) / sec;
  std::printf("%-18s | size=%6.1f KB | 1T: %6.2f us/board (%8.0f boards/s) | chk=%.2f\n", label,
              static_cast<double>(bytes) / 1024.0, usPerBoard, bps, static_cast<double>(sink));

#ifndef __EMSCRIPTEN__
  constexpr int kThreads = 7;
  const int perT = iters / 2;
  std::vector<double> tAcc(kThreads, 0.0);
  const auto mt0 = Clock::now();
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      float local = 0.0f;
      const int offset = t * 137;
      for (int i = 0; i < perT; ++i) {
        local += net.eval(pool[(i + offset) & (kBoardPool - 1)]);
      }
      tAcc[t] = local;
    });
  }
  for (auto &th : threads) th.join();
  const auto mt1 = Clock::now();
  const double mtSec = std::chrono::duration<double>(mt1 - mt0).count();
  const double totalEvals = static_cast<double>(kThreads) * static_cast<double>(perT);
  const double mtBps = totalEvals / mtSec;
  std::printf("  %-16s | 7T: %6.2f us/board wall-equiv (%8.0f boards/s total)\n", "",
              (mtSec * 1e6) / totalEvals, mtBps);
#endif
}

} // namespace

int main() {
  const auto pool = buildBoardPool();

  // Feature-extraction-only baseline
  {
    using Clock = std::chrono::steady_clock;
    uint16_t act[200];
    float dense[kInDim - 200];
    volatile float sink = 0.0f;
    const int iters = 200000;
    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
      const int n = extractLeafFeatures(pool[i & (kBoardPool - 1)], act, dense);
      sink += dense[0] + static_cast<float>(n);
    }
    const auto t1 = Clock::now();
    const double us = std::chrono::duration<double>(t1 - t0).count() * 1e6 / iters;
    std::printf("Feature extract    |               | 1T: %6.2f us/board (%8.0f boards/s) | chk=%.0f\n",
                us, 1e6 / us, static_cast<double>(sink));
  }

  static MlpFp32<256> net256f;
  static MlpInt8<256> net256q;
  static MlpFp32<192> net192f;
  static MlpInt8<192> net192q;
  net256f.initDeterministic();
  net256q.quantizeFrom(net256f);
  net192f.initDeterministic();
  net192q.quantizeFrom(net192f);

  // Quantization fidelity check
  double maxDiff256 = 0.0;
  double maeDiff256 = 0.0;
  for (int i = 0; i < kBoardPool; ++i) {
    const double d = std::fabs(static_cast<double>(net256f.eval(pool[i]))
                               - static_cast<double>(net256q.eval(pool[i])));
    maxDiff256 = std::max(maxDiff256, d);
    maeDiff256 += d;
  }
  std::printf("Quant 256x64 diff  | mae=%.6f  max=%.6f\n", maeDiff256 / kBoardPool, maxDiff256);

#ifdef __EMSCRIPTEN__
  const int iters = 25000;
#else
  const int iters = 100000;
#endif

  runBench("256x64 fp32", net256f, pool, iters, sizeof(net256f));
  runBench("256x64 int8", net256q, pool, iters, sizeof(net256q));
  runBench("192x64 fp32", net192f, pool, iters, sizeof(net192f));
  runBench("192x64 int8", net192q, pool, iters, sizeof(net192q));
  return 0;
}
