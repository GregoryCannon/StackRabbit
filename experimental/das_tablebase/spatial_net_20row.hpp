#ifndef DAS_TABLEBASE_SPATIAL_NET_20ROW_HPP
#define DAS_TABLEBASE_SPATIAL_NET_20ROW_HPP

// Native C++ batched inference engine for ConvRowTransformer (SRSPN001 binary format).
//
// Uses Apple Accelerate `cblas_sgemm` + `vForce` (`vvexpf` SiLU + A&S 7.1.26 `vvexpf` GELU) on macOS (with portable
// scalar fallbacks elsewhere) and internal micro-batching (`MAX_MICRO_BATCH = 32`) to cap
// per-thread scratch RSS at ~12 MB while keeping activations hot in L2/SLC.
// Callers running parallel worker threads on macOS should call `pinAccelerateSingleThread()`
// before launching worker threads to avoid NxN BLAS/GCD oversubscription. All inference state
// lives in caller-owned `SpatialNetScratch`, making `SpatialNet20::evalBatch` thread-safe and
// deterministic across thread counts.

#include "core_20row.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

namespace das {

inline constexpr char SPATIAL_NET_MAGIC[8] = {'S', 'R', 'S', 'P', 'N', '0', '0', '1'};
inline constexpr uint32_t SPATIAL_NET_VERSION = 1U;
inline constexpr uint32_t SPATIAL_NET_FLAG_FINITE_HORIZON = 1U << 0U;
inline constexpr uint32_t SPATIAL_NET_FLAG_DAS_K2 = 1U << 1U;
inline constexpr uint32_t SPATIAL_NET_KNOWN_FLAGS =
    SPATIAL_NET_FLAG_FINITE_HORIZON | SPATIAL_NET_FLAG_DAS_K2;
inline constexpr float SPATIAL_NET_LN_EPS = 1e-5f;
inline constexpr int SPATIAL_NET_MAX_MICRO_BATCH = 32;

// Pins Apple Accelerate BLAS to 1 thread per worker when not already configured by the environment.
// Must be called in main() before worker threads invoke cblas_sgemm.
inline void pinAccelerateSingleThread() noexcept {
#if defined(__APPLE__)
  ::setenv("VECLIB_MAXIMUM_THREADS", "1", 0);
#endif
}

struct SpatialNetHeader {
  char magic[8];           // [0..7] "SRSPN001"
  uint32_t version;        // [8..11] 1
  uint32_t inChannels;     // [12..15] 3 (filled, coord_row, coord_col)
  uint32_t midChannels;    // [16..19] 24
  uint32_t stemChannels;   // [20..23] 32
  uint32_t dModel;         // [24..27] 128
  uint32_t nHead;          // [28..31] 4
  uint32_t ffnDim;         // [32..35] 256
  uint32_t numLayers;      // [36..39] 4
  uint32_t globalDim;      // [40..43] 5 (FH line context) or 0 (stationary)
  uint32_t rowDownDim;     // [44..47] 32
  uint32_t fcDim;          // [48..51] 128
  uint32_t outHeads;       // [52..55] 14 (7 pieces x 2 DAS buckets)
  uint32_t numBins;        // [56..59] 60 (HL-Gauss) or 1 (scalar linear)
  float hlVMin;            // [60..63] -0.5f
  float hlVMax;            // [64..67] 8.5f
  float valueScale;        // [68..71] 36000.0f (FH_POINT_UNIT) or 1.0f (stationary)
  uint32_t flags;          // [72..75] SPATIAL_NET_FLAG_*
  uint32_t minLines;       // [76..79] 200 (FH) or 0
  uint32_t terminalLines;  // [80..83] 230 (FH) or 0
  uint32_t reserved0;      // [84..87] 0
};
static_assert(sizeof(SpatialNetHeader) == 88, "SpatialNetHeader must be 88 bytes");

namespace spatial_detail {

// Computes C(M x N) = A(M x K) @ B^T(K x N), where B is stored row-major as (N x K).
inline void sgemmNt(int M, int N, int K, const float *A, const float *B, float *C) noexcept {
  if (M <= 0 || N <= 0 || K <= 0) {
    return;
  }
#if defined(__APPLE__)
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, A, K, B, K, 0.0f, C, N);
#else
  for (int m = 0; m < M; ++m) {
    const float *aRow = A + static_cast<size_t>(m) * static_cast<size_t>(K);
    float *cRow = C + static_cast<size_t>(m) * static_cast<size_t>(N);
    for (int n = 0; n < N; ++n) {
      const float *bRow = B + static_cast<size_t>(n) * static_cast<size_t>(K);
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) {
        acc += aRow[k] * bRow[k];
      }
      cRow[n] = acc;
    }
  }
#endif
}

inline float siluF(float x) noexcept { return x / (1.0f + std::exp(-x)); }

inline float geluExactF(float x) noexcept {
  constexpr float INV_SQRT2 = 0.7071067811865475244f;
  return 0.5f * x * (1.0f + std::erff(x * INV_SQRT2));
}

inline void ensureMinSize(std::vector<float> &v, size_t n) {
  if (v.size() < n) {
    v.resize(n);
  }
}

inline void addBiasSilu(float *data, int rows, int cols, const float *bias,
                        std::vector<float> &tmp) {
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
#if defined(__APPLE__)
  ensureMinSize(tmp, total);
  for (int r = 0; r < rows; ++r) {
    float *row = data + static_cast<size_t>(r) * static_cast<size_t>(cols);
    float *negRow = tmp.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
    for (int c = 0; c < cols; ++c) {
      const float v = row[c] + bias[c];
      row[c] = v;
      negRow[c] = -v;
    }
  }
  const int n = static_cast<int>(total);
  vvexpf(tmp.data(), tmp.data(), &n);
  for (size_t i = 0; i < total; ++i) {
    data[i] = data[i] / (1.0f + tmp[i]);
  }
#else
  (void)tmp;
  for (int r = 0; r < rows; ++r) {
    float *row = data + static_cast<size_t>(r) * static_cast<size_t>(cols);
    for (int c = 0; c < cols; ++c) {
      row[c] = siluF(row[c] + bias[c]);
    }
  }
#endif
}

inline void addBiasGelu(float *data, int rows, int cols, const float *bias,
                        std::vector<float> &tmp) {
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
#if defined(__APPLE__)
  // Vectorized exact GELU via Abramowitz & Stegun 7.1.26 (|err| < 1.5e-7) + Apple vForce vvexpf.
  constexpr float INV_SQRT2 = 0.7071067811865475244f;
  constexpr float A1 = 0.254829592f;
  constexpr float A2 = -0.284496736f;
  constexpr float A3 = 1.421413741f;
  constexpr float A4 = -1.453152027f;
  constexpr float A5 = 1.061405429f;
  constexpr float P = 0.3275911f;
  ensureMinSize(tmp, total);
  for (int r = 0; r < rows; ++r) {
    float *row = data + static_cast<size_t>(r) * static_cast<size_t>(cols);
    float *negZ2 = tmp.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
    for (int c = 0; c < cols; ++c) {
      const float v = row[c] + bias[c];
      row[c] = v;
      const float z = v * INV_SQRT2;
      negZ2[c] = -(z * z);
    }
  }
  const int n = static_cast<int>(total);
  vvexpf(tmp.data(), tmp.data(), &n);
  for (size_t i = 0; i < total; ++i) {
    const float v = data[i];
    const float az = std::abs(v) * INV_SQRT2;
    const float t = 1.0f / (1.0f + P * az);
    const float poly = ((((A5 * t + A4) * t + A3) * t + A2) * t + A1) * t;
    const float erfAbs = 1.0f - poly * tmp[i];
    const float erfVal = (v >= 0.0f) ? erfAbs : -erfAbs;
    data[i] = 0.5f * v * (1.0f + erfVal);
  }
#else
  (void)tmp;
  for (int r = 0; r < rows; ++r) {
    float *row = data + static_cast<size_t>(r) * static_cast<size_t>(cols);
    for (int c = 0; c < cols; ++c) {
      row[c] = geluExactF(row[c] + bias[c]);
    }
  }
#endif
}

inline void addBiasInPlace(float *data, int rows, int cols, const float *bias) noexcept {
  for (int r = 0; r < rows; ++r) {
    float *row = data + static_cast<size_t>(r) * static_cast<size_t>(cols);
    for (int c = 0; c < cols; ++c) {
      row[c] += bias[c];
    }
  }
}

inline void addBiasResidual(float *dst, const float *src, int rows, int cols,
                            const float *bias) noexcept {
  for (int r = 0; r < rows; ++r) {
    float *dRow = dst + static_cast<size_t>(r) * static_cast<size_t>(cols);
    const float *sRow = src + static_cast<size_t>(r) * static_cast<size_t>(cols);
    for (int c = 0; c < cols; ++c) {
      dRow[c] += sRow[c] + bias[c];
    }
  }
}

inline void layerNormRows(const float *src, float *dst, int rows, int dim, const float *gamma,
                          const float *beta) noexcept {
  const double invDim = 1.0 / static_cast<double>(dim);
  for (int r = 0; r < rows; ++r) {
    const float *x = src + static_cast<size_t>(r) * static_cast<size_t>(dim);
    float *y = dst + static_cast<size_t>(r) * static_cast<size_t>(dim);
    double sum = 0.0;
    for (int i = 0; i < dim; ++i) {
      sum += static_cast<double>(x[i]);
    }
    const double mean = sum * invDim;
    double varSum = 0.0;
    for (int i = 0; i < dim; ++i) {
      const double d = static_cast<double>(x[i]) - mean;
      varSum += d * d;
    }
    const float invStd = static_cast<float>(
        1.0 / std::sqrt(varSum * invDim + static_cast<double>(SPATIAL_NET_LN_EPS)));
    const float meanF = static_cast<float>(mean);
    for (int i = 0; i < dim; ++i) {
      y[i] = (x[i] - meanF) * invStd * gamma[i] + beta[i];
    }
  }
}

// 3x3 pad=1 im2col over a micro-batch of B boards in NHWC layout (B, 20, 10, C) -> (B * 200, 9 * C).
// Copies contiguous 3-wide pixel spans (3 * C floats) for interior columns c = 1..8.
inline void im2col3x3Nhwc(const float *in, int B, int C, float *out) noexcept {
  constexpr int H = BOARD_ROWS;
  constexpr int W = BOARD_WIDTH;
  const size_t cSz = static_cast<size_t>(C);
  const size_t rowStrideIn = static_cast<size_t>(W) * cSz;
  const size_t boardStrideIn = static_cast<size_t>(H) * rowStrideIn;
  const size_t colDim = 9U * cSz;
  const size_t cBytes = cSz * sizeof(float);
  const size_t twoCBytes = 2U * cBytes;
  const size_t threeCBytes = 3U * cBytes;

  for (int b = 0; b < B; ++b) {
    const float *inBoard = in + static_cast<size_t>(b) * boardStrideIn;
    for (int r = 0; r < H; ++r) {
      for (int kh = 0; kh < 3; ++kh) {
        const int rr = r + kh - 1;
        const size_t khOff = static_cast<size_t>(kh * 3) * cSz;
        const size_t basePixel = static_cast<size_t>(b) * 200U + static_cast<size_t>(r * W);
        if (rr < 0 || rr >= H) {
          for (int c = 0; c < W; ++c) {
            std::memset(out + (basePixel + static_cast<size_t>(c)) * colDim + khOff, 0,
                        threeCBytes);
          }
          continue;
        }
        const float *srcRow = inBoard + static_cast<size_t>(rr) * rowStrideIn;
        // Left border c = 0: [0, col 0, col 1]
        {
          float *dst = out + basePixel * colDim + khOff;
          std::memset(dst, 0, cBytes);
          std::memcpy(dst + cSz, srcRow, twoCBytes);
        }
        // Interior columns c = 1..8: contiguous 3-wide span [col c-1, col c, col c+1]
        for (int c = 1; c < W - 1; ++c) {
          float *dst = out + (basePixel + static_cast<size_t>(c)) * colDim + khOff;
          std::memcpy(dst, srcRow + static_cast<size_t>(c - 1) * cSz, threeCBytes);
        }
        // Right border c = 9: [col 8, col 9, 0]
        {
          float *dst = out + (basePixel + static_cast<size_t>(W - 1)) * colDim + khOff;
          std::memcpy(dst, srcRow + static_cast<size_t>(W - 2) * cSz, twoCBytes);
          std::memset(dst + 2U * cSz, 0, cBytes);
        }
      }
    }
  }
}

} // namespace spatial_detail

// Per-thread reusable scratch buffers (capped at SPATIAL_NET_MAX_MICRO_BATCH = 32 -> ~12 MB max).
struct SpatialNetScratch {
  std::vector<float> inputNhwc; // (mb, 20, 10, inCh)
  std::vector<float> im2colBuf; // (mb * 200, 9 * max(inCh, midCh))
  std::vector<float> stem1Out;  // (mb * 200, midCh)
  std::vector<float> stem2Out;  // (mb * 200, stemCh)
  std::vector<float> globIn;    // (mb, globalDim)
  std::vector<float> globHid;   // (mb, dModel)
  std::vector<float> globOut;   // (mb, dModel)
  std::vector<float> rowTok;    // (mb * 20, dModel)
  std::vector<float> tokens;    // (mb * nTokens, dModel)
  std::vector<float> normBuf;   // (mb * nTokens, dModel)
  std::vector<float> qkvBuf;    // (mb * nTokens, 3 * dModel)
  std::vector<float> attnCtx;   // (mb * nTokens, dModel)
  std::vector<float> attnOut;   // (mb * nTokens, dModel)
  std::vector<float> ffnHid;    // (mb * nTokens, ffnDim)
  std::vector<float> ffnOut;    // (mb * nTokens, dModel)
  std::vector<float> rowDown;   // (mb, nTokens * rowDownDim)
  std::vector<float> fcOut;     // (mb, fcDim)
  std::vector<float> logits;    // (mb, outHeads * numBins)
  std::vector<float> actTmp;    // vectorized vForce activation scratch
};

// Immutable loaded ConvRowTransformer weights (SRSPN001). Thread-safe for concurrent evalBatch().
class SpatialNet20 {
public:
  struct EncoderLayer {
    std::vector<float> norm1W;   // (dModel,)
    std::vector<float> norm1B;   // (dModel,)
    std::vector<float> inProjW;  // (3 * dModel, dModel)
    std::vector<float> inProjB;  // (3 * dModel,)
    std::vector<float> outProjW; // (dModel, dModel)
    std::vector<float> outProjB; // (dModel,)
    std::vector<float> norm2W;   // (dModel,)
    std::vector<float> norm2B;   // (dModel,)
    std::vector<float> linear1W; // (ffnDim, dModel)
    std::vector<float> linear1B; // (ffnDim,)
    std::vector<float> linear2W; // (dModel, ffnDim)
    std::vector<float> linear2B; // (dModel,)
  };

  SpatialNet20() = default;

  bool isLoaded() const noexcept { return loaded_; }
  const SpatialNetHeader &header() const noexcept { return hdr_; }
  bool isFiniteHorizon() const noexcept {
    return (hdr_.flags & SPATIAL_NET_FLAG_FINITE_HORIZON) != 0U;
  }
  bool supportsDasK2() const noexcept {
    return (hdr_.flags & SPATIAL_NET_FLAG_DAS_K2) != 0U && hdr_.outHeads == NUM_PIECES * 2U;
  }
  int outHeads() const noexcept { return static_cast<int>(hdr_.outHeads); }
  int globalDim() const noexcept { return static_cast<int>(hdr_.globalDim); }
  int minLines() const noexcept { return static_cast<int>(hdr_.minLines); }
  int terminalLines() const noexcept { return static_cast<int>(hdr_.terminalLines); }
  double valueScale() const noexcept { return static_cast<double>(hdr_.valueScale); }

  void clear() noexcept {
    loaded_ = false;
    hdr_ = {};
    conv1W_.clear();
    conv1B_.clear();
    conv2W_.clear();
    conv2B_.clear();
    rowProjW_.clear();
    rowProjB_.clear();
    rowPos_.clear();
    globFc1W_.clear();
    globFc1B_.clear();
    globFc2W_.clear();
    globFc2B_.clear();
    layers_.clear();
    outNormW_.clear();
    outNormB_.clear();
    rowDownW_.clear();
    rowDownB_.clear();
    fcW_.clear();
    fcB_.clear();
    headW_.clear();
    headB_.clear();
    binCenters_.clear();
  }

  bool load(const std::string &path, std::string *errOut = nullptr) {
    SpatialNet20 tmp;
    if (!tmp.loadInternal(path, errOut)) {
      return false;
    }
    *this = std::move(tmp);
    return true;
  }

  // Evaluates a batch of `batchSize` boards, chunked internally into micro-batches of at most
  // `SPATIAL_NET_MAX_MICRO_BATCH` (32) boards to bound RSS and maximize L2/SLC reuse.
  //   - `boardsRows`: flat array of `batchSize * BOARD_ROWS` uint16_t 10-bit row bitmasks.
  //   - `nextLines`: array of `batchSize` child line counts (required non-null when globalDim > 0).
  //   - `outValues`: caller-allocated float array of length `batchSize * outHeads()`, filled with
  //     raw model-unit expected values (multiply by `valueScale()` to obtain NES points for FH).
  void evalBatch(const uint16_t *boardsRows, const int *nextLines, int batchSize, float *outValues,
                 SpatialNetScratch &sc) const {
    if (!loaded_ || batchSize <= 0) {
      return;
    }
    if (hdr_.globalDim > 0U) {
      assert(nextLines != nullptr);
    }
    const int H = static_cast<int>(hdr_.outHeads);
    for (int b0 = 0; b0 < batchSize; b0 += SPATIAL_NET_MAX_MICRO_BATCH) {
      const int mb = std::min(SPATIAL_NET_MAX_MICRO_BATCH, batchSize - b0);
      evalMicroBatch(boardsRows + static_cast<size_t>(b0) * BOARD_ROWS,
                     (nextLines != nullptr) ? (nextLines + b0) : nullptr, mb,
                     outValues + static_cast<size_t>(b0) * static_cast<size_t>(H), sc);
    }
  }

private:
  void evalMicroBatch(const uint16_t *boardsRows, const int *nextLines, int B, float *outValues,
                      SpatialNetScratch &sc) const {
    const int inCh = static_cast<int>(hdr_.inChannels);
    const int midCh = static_cast<int>(hdr_.midChannels);
    const int stemCh = static_cast<int>(hdr_.stemChannels);
    const int D = static_cast<int>(hdr_.dModel);
    const int nHead = static_cast<int>(hdr_.nHead);
    const int headDim = D / nHead;
    const int ffnDim = static_cast<int>(hdr_.ffnDim);
    const int gDim = static_cast<int>(hdr_.globalDim);
    const int nTokens = (gDim > 0) ? 21 : 20;
    const int rowDownDim = static_cast<int>(hdr_.rowDownDim);
    const int fcDim = static_cast<int>(hdr_.fcDim);
    const int outHeads = static_cast<int>(hdr_.outHeads);
    const int numBins = static_cast<int>(hdr_.numBins);

    const size_t b200 = static_cast<size_t>(B) * 200U;
    const size_t bTok = static_cast<size_t>(B) * static_cast<size_t>(nTokens);
    const size_t dSz = static_cast<size_t>(D);

    spatial_detail::ensureMinSize(sc.inputNhwc, b200 * static_cast<size_t>(inCh));
    spatial_detail::ensureMinSize(sc.im2colBuf, b200 * 9U * static_cast<size_t>(std::max(inCh, midCh)));
    spatial_detail::ensureMinSize(sc.stem1Out, b200 * static_cast<size_t>(midCh));
    spatial_detail::ensureMinSize(sc.stem2Out, b200 * static_cast<size_t>(stemCh));
    spatial_detail::ensureMinSize(sc.rowTok, static_cast<size_t>(B) * 20U * dSz);
    spatial_detail::ensureMinSize(sc.tokens, bTok * dSz);
    spatial_detail::ensureMinSize(sc.normBuf, bTok * dSz);
    spatial_detail::ensureMinSize(sc.qkvBuf, bTok * 3U * dSz);
    spatial_detail::ensureMinSize(sc.attnCtx, bTok * dSz);
    spatial_detail::ensureMinSize(sc.attnOut, bTok * dSz);
    spatial_detail::ensureMinSize(sc.ffnHid, bTok * static_cast<size_t>(ffnDim));
    spatial_detail::ensureMinSize(sc.ffnOut, bTok * dSz);
    spatial_detail::ensureMinSize(sc.rowDown, bTok * static_cast<size_t>(rowDownDim));
    spatial_detail::ensureMinSize(sc.fcOut, static_cast<size_t>(B) * static_cast<size_t>(fcDim));
    spatial_detail::ensureMinSize(sc.logits, static_cast<size_t>(B) * static_cast<size_t>(outHeads * numBins));

    // 1. Build 3-channel NHWC input: (filled, coord_row, coord_col)
    for (int b = 0; b < B; ++b) {
      const uint16_t *rows = boardsRows + static_cast<size_t>(b) * BOARD_ROWS;
      float *dstBoard =
          sc.inputNhwc.data() + static_cast<size_t>(b) * 200U * static_cast<size_t>(inCh);
      for (int r = 0; r < BOARD_ROWS; ++r) {
        const uint16_t mask = static_cast<uint16_t>(rows[r] & FULL_ROW_MASK);
        const float rCoord = static_cast<float>(r) / 19.0f;
        for (int c = 0; c < BOARD_WIDTH; ++c) {
          float *px =
              dstBoard + static_cast<size_t>(r * BOARD_WIDTH + c) * static_cast<size_t>(inCh);
          px[0] = static_cast<float>((mask >> (9 - c)) & 1U);
          px[1] = rCoord;
          px[2] = static_cast<float>(c) / 9.0f;
        }
      }
    }

    // 2. Conv stem (2 layers, 3x3 pad=1, BN pre-folded at export, SiLU)
    spatial_detail::im2col3x3Nhwc(sc.inputNhwc.data(), B, inCh, sc.im2colBuf.data());
    spatial_detail::sgemmNt(static_cast<int>(b200), midCh, 9 * inCh, sc.im2colBuf.data(),
                            conv1W_.data(), sc.stem1Out.data());
    spatial_detail::addBiasSilu(sc.stem1Out.data(), static_cast<int>(b200), midCh, conv1B_.data(),
                                sc.actTmp);

    spatial_detail::im2col3x3Nhwc(sc.stem1Out.data(), B, midCh, sc.im2colBuf.data());
    spatial_detail::sgemmNt(static_cast<int>(b200), stemCh, 9 * midCh, sc.im2colBuf.data(),
                            conv2W_.data(), sc.stem2Out.data());
    spatial_detail::addBiasSilu(sc.stem2Out.data(), static_cast<int>(b200), stemCh, conv2B_.data(),
                                sc.actTmp);

    // 3. Row projection (rowProjW_ is pre-permuted at export to match NHWC row layout)
    spatial_detail::sgemmNt(B * 20, D, BOARD_WIDTH * stemCh, sc.stem2Out.data(), rowProjW_.data(),
                            sc.rowTok.data());
    spatial_detail::addBiasInPlace(sc.rowTok.data(), B * 20, D, rowProjB_.data());

    // 4. Optional global line-context token (5-dim: (termL - nl)/30.0 + mod-4 one-hot)
    if (gDim > 0) {
      const size_t gElems = static_cast<size_t>(B) * static_cast<size_t>(gDim);
      spatial_detail::ensureMinSize(sc.globIn, gElems);
      std::fill_n(sc.globIn.data(), gElems, 0.0f);
      spatial_detail::ensureMinSize(sc.globHid, static_cast<size_t>(B) * dSz);
      spatial_detail::ensureMinSize(sc.globOut, static_cast<size_t>(B) * dSz);
      const float termF = static_cast<float>(hdr_.terminalLines);
      for (int b = 0; b < B; ++b) {
        const int nl = nextLines[b];
        float *g = sc.globIn.data() + static_cast<size_t>(b) * static_cast<size_t>(gDim);
        g[0] = (termF - static_cast<float>(nl)) / 30.0f;
        const int mod4 = ((nl % 4) + 4) % 4;
        if (1 + mod4 < gDim) {
          g[1 + mod4] = 1.0f;
        }
      }
      spatial_detail::sgemmNt(B, D, gDim, sc.globIn.data(), globFc1W_.data(), sc.globHid.data());
      spatial_detail::addBiasSilu(sc.globHid.data(), B, D, globFc1B_.data(), sc.actTmp);
      spatial_detail::sgemmNt(B, D, D, sc.globHid.data(), globFc2W_.data(), sc.globOut.data());
      spatial_detail::addBiasInPlace(sc.globOut.data(), B, D, globFc2B_.data());
    }

    // Assemble (B, nTokens, D) and add row_pos
    const size_t dBytes = dSz * sizeof(float);
    for (int b = 0; b < B; ++b) {
      float *dstB = sc.tokens.data() + static_cast<size_t>(b) * static_cast<size_t>(nTokens) * dSz;
      const float *srcRow = sc.rowTok.data() + static_cast<size_t>(b) * 20U * dSz;
      std::memcpy(dstB, srcRow, 20U * dBytes);
      if (gDim > 0) {
        std::memcpy(dstB + 20U * dSz, sc.globOut.data() + static_cast<size_t>(b) * dSz, dBytes);
      }
      for (int t = 0; t < nTokens; ++t) {
        float *tok = dstB + static_cast<size_t>(t) * dSz;
        const float *pos = rowPos_.data() + static_cast<size_t>(t) * dSz;
        for (int d = 0; d < D; ++d) {
          tok[d] += pos[d];
        }
      }
    }

    // 5. Pre-norm Transformer Encoder layers
    const float invSqrtHd = 1.0f / std::sqrt(static_cast<float>(headDim));
    float scores[21 * 21];
    for (const EncoderLayer &L : layers_) {
      // Self-attention sub-block
      spatial_detail::layerNormRows(sc.tokens.data(), sc.normBuf.data(), static_cast<int>(bTok), D,
                                    L.norm1W.data(), L.norm1B.data());
      spatial_detail::sgemmNt(static_cast<int>(bTok), 3 * D, D, sc.normBuf.data(), L.inProjW.data(),
                              sc.qkvBuf.data());
      spatial_detail::addBiasInPlace(sc.qkvBuf.data(), static_cast<int>(bTok), 3 * D,
                                     L.inProjB.data());

      const size_t qkvTokStride = 3U * dSz;
      for (int b = 0; b < B; ++b) {
        const float *qkvB =
            sc.qkvBuf.data() + static_cast<size_t>(b) * static_cast<size_t>(nTokens) * qkvTokStride;
        float *ctxB =
            sc.attnCtx.data() + static_cast<size_t>(b) * static_cast<size_t>(nTokens) * dSz;
        for (int h = 0; h < nHead; ++h) {
          const int ho = h * headDim;
          // Q @ K^T * invSqrtHd + row-wise max shift
          for (int t1 = 0; t1 < nTokens; ++t1) {
            const float *q1 = qkvB + static_cast<size_t>(t1) * qkvTokStride + ho;
            float *sRow = scores + t1 * nTokens;
            for (int t2 = 0; t2 < nTokens; ++t2) {
              const float *k2 = qkvB + static_cast<size_t>(t2) * qkvTokStride + D + ho;
              float dot = 0.0f;
              for (int k = 0; k < headDim; ++k) {
                dot += q1[k] * k2[k];
              }
              sRow[t2] = dot * invSqrtHd;
            }
            float maxS = sRow[0];
            for (int t2 = 1; t2 < nTokens; ++t2) {
              if (sRow[t2] > maxS) {
                maxS = sRow[t2];
              }
            }
            for (int t2 = 0; t2 < nTokens; ++t2) {
              sRow[t2] -= maxS;
            }
          }
#if defined(__APPLE__)
          const int nScores = nTokens * nTokens;
          vvexpf(scores, scores, &nScores);
#else
          for (int i = 0; i < nTokens * nTokens; ++i) {
            scores[i] = std::exp(scores[i]);
          }
#endif
          // Normalize rows and compute probs @ V
          for (int t1 = 0; t1 < nTokens; ++t1) {
            float *sRow = scores + t1 * nTokens;
            float sumExp = 0.0f;
            for (int t2 = 0; t2 < nTokens; ++t2) {
              sumExp += sRow[t2];
            }
            const float invSum = 1.0f / sumExp;
            float *dst = ctxB + static_cast<size_t>(t1) * dSz + ho;
            for (int k = 0; k < headDim; ++k) {
              dst[k] = 0.0f;
            }
            for (int t2 = 0; t2 < nTokens; ++t2) {
              const float w = sRow[t2] * invSum;
              const float *v2 = qkvB + static_cast<size_t>(t2) * qkvTokStride + 2 * D + ho;
              for (int k = 0; k < headDim; ++k) {
                dst[k] += w * v2[k];
              }
            }
          }
        }
      }

      spatial_detail::sgemmNt(static_cast<int>(bTok), D, D, sc.attnCtx.data(), L.outProjW.data(),
                              sc.attnOut.data());
      spatial_detail::addBiasResidual(sc.tokens.data(), sc.attnOut.data(), static_cast<int>(bTok),
                                      D, L.outProjB.data());

      // FFN sub-block
      spatial_detail::layerNormRows(sc.tokens.data(), sc.normBuf.data(), static_cast<int>(bTok), D,
                                    L.norm2W.data(), L.norm2B.data());
      spatial_detail::sgemmNt(static_cast<int>(bTok), ffnDim, D, sc.normBuf.data(),
                              L.linear1W.data(), sc.ffnHid.data());
      spatial_detail::addBiasGelu(sc.ffnHid.data(), static_cast<int>(bTok), ffnDim,
                                  L.linear1B.data(), sc.actTmp);
      spatial_detail::sgemmNt(static_cast<int>(bTok), D, ffnDim, sc.ffnHid.data(),
                              L.linear2W.data(), sc.ffnOut.data());
      spatial_detail::addBiasResidual(sc.tokens.data(), sc.ffnOut.data(), static_cast<int>(bTok), D,
                                      L.linear2B.data());
    }

    // 6. Output norm -> row_down -> SiLU -> flatten -> fc -> SiLU
    spatial_detail::layerNormRows(sc.tokens.data(), sc.normBuf.data(), static_cast<int>(bTok), D,
                                  outNormW_.data(), outNormB_.data());
    spatial_detail::sgemmNt(static_cast<int>(bTok), rowDownDim, D, sc.normBuf.data(),
                            rowDownW_.data(), sc.rowDown.data());
    spatial_detail::addBiasSilu(sc.rowDown.data(), static_cast<int>(bTok), rowDownDim,
                                rowDownB_.data(), sc.actTmp);

    spatial_detail::sgemmNt(B, fcDim, nTokens * rowDownDim, sc.rowDown.data(), fcW_.data(),
                            sc.fcOut.data());
    spatial_detail::addBiasSilu(sc.fcOut.data(), B, fcDim, fcB_.data(), sc.actTmp);

    // 7. Fused factored head -> optional HL-Gauss softmax expectation
    const int headOutDim = outHeads * numBins;
    spatial_detail::sgemmNt(B, headOutDim, fcDim, sc.fcOut.data(), headW_.data(), sc.logits.data());
    spatial_detail::addBiasInPlace(sc.logits.data(), B, headOutDim, headB_.data());

    if (numBins == 1) {
      std::memcpy(outValues, sc.logits.data(),
                  static_cast<size_t>(B) * static_cast<size_t>(outHeads) * sizeof(float));
    } else {
      const size_t totalLogits = static_cast<size_t>(B) * static_cast<size_t>(headOutDim);
      spatial_detail::ensureMinSize(sc.actTmp, totalLogits);
      for (int b = 0; b < B; ++b) {
        const float *bLog = sc.logits.data() + static_cast<size_t>(b) * static_cast<size_t>(headOutDim);
        float *bExp = sc.actTmp.data() + static_cast<size_t>(b) * static_cast<size_t>(headOutDim);
        for (int h = 0; h < outHeads; ++h) {
          const float *lg = bLog + static_cast<size_t>(h) * static_cast<size_t>(numBins);
          float *ex = bExp + static_cast<size_t>(h) * static_cast<size_t>(numBins);
          float maxL = lg[0];
          for (int k = 1; k < numBins; ++k) {
            if (lg[k] > maxL) {
              maxL = lg[k];
            }
          }
          for (int k = 0; k < numBins; ++k) {
            ex[k] = lg[k] - maxL;
          }
        }
      }
#if defined(__APPLE__)
      const int nLog = static_cast<int>(totalLogits);
      vvexpf(sc.actTmp.data(), sc.actTmp.data(), &nLog);
#else
      for (size_t i = 0; i < totalLogits; ++i) {
        sc.actTmp[i] = std::exp(sc.actTmp[i]);
      }
#endif
      for (int b = 0; b < B; ++b) {
        const float *bExp = sc.actTmp.data() + static_cast<size_t>(b) * static_cast<size_t>(headOutDim);
        float *bOut = outValues + static_cast<size_t>(b) * static_cast<size_t>(outHeads);
        for (int h = 0; h < outHeads; ++h) {
          const float *ex = bExp + static_cast<size_t>(h) * static_cast<size_t>(numBins);
          float sumE = 0.0f;
          float expVal = 0.0f;
          for (int k = 0; k < numBins; ++k) {
            sumE += ex[k];
            expVal += ex[k] * binCenters_[static_cast<size_t>(k)];
          }
          bOut[h] = (sumE > 0.0f) ? (expVal / sumE) : 0.0f;
        }
      }
    }
  }

  bool loadInternal(const std::string &path, std::string *errOut) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
      if (errOut)
        *errOut = "Failed to open SRSPN001 file: " + path;
      return false;
    }
    ifs.read(reinterpret_cast<char *>(&hdr_), sizeof(hdr_));
    if (!ifs.good()) {
      if (errOut)
        *errOut = "Failed reading SRSPN001 header: " + path;
      return false;
    }
    if (std::memcmp(hdr_.magic, SPATIAL_NET_MAGIC, sizeof(SPATIAL_NET_MAGIC)) != 0
        || hdr_.version != SPATIAL_NET_VERSION
        || hdr_.reserved0 != 0U
        || (hdr_.flags & ~SPATIAL_NET_KNOWN_FLAGS) != 0U) {
      if (errOut)
        *errOut = "Invalid SRSPN001 magic/version/flags: " + path;
      return false;
    }
    const bool isFh = (hdr_.flags & SPATIAL_NET_FLAG_FINITE_HORIZON) != 0U;
    if (hdr_.inChannels != 3U
        || hdr_.midChannels == 0U
        || hdr_.stemChannels == 0U
        || hdr_.dModel == 0U
        || hdr_.nHead == 0U
        || (hdr_.dModel % hdr_.nHead) != 0U
        || hdr_.ffnDim == 0U
        || hdr_.numLayers == 0U
        || hdr_.numLayers > 16U
        || (isFh && (hdr_.globalDim != 5U || hdr_.terminalLines <= hdr_.minLines))
        || (!isFh && (hdr_.globalDim != 0U || hdr_.minLines != 0U || hdr_.terminalLines != 0U))
        || hdr_.rowDownDim == 0U
        || hdr_.fcDim == 0U
        || hdr_.outHeads == 0U
        || hdr_.outHeads > 32U
        || hdr_.numBins == 0U
        || hdr_.numBins > 256U
        || !std::isfinite(hdr_.valueScale)
        || !(hdr_.valueScale > 0.0f)
        || (hdr_.numBins > 1U
            && (!std::isfinite(hdr_.hlVMin)
                || !std::isfinite(hdr_.hlVMax)
                || !(hdr_.hlVMax > hdr_.hlVMin)))) {
      if (errOut)
        *errOut = "Invalid SRSPN001 architecture metadata: " + path;
      return false;
    }

    const size_t inCh = hdr_.inChannels;
    const size_t midCh = hdr_.midChannels;
    const size_t stemCh = hdr_.stemChannels;
    const size_t D = hdr_.dModel;
    const size_t ffnDim = hdr_.ffnDim;
    const size_t gDim = hdr_.globalDim;
    const size_t nTokens = (gDim > 0U) ? 21U : 20U;
    const size_t rowDownDim = hdr_.rowDownDim;
    const size_t fcDim = hdr_.fcDim;
    const size_t headOut = static_cast<size_t>(hdr_.outHeads) * static_cast<size_t>(hdr_.numBins);

    auto readVec = [&](std::vector<float> &v, size_t n) -> bool {
      v.resize(n);
      ifs.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
      if (!ifs.good()) {
        if (errOut)
          *errOut = "Truncated SRSPN001 payload: " + path;
        return false;
      }
      for (float f : v) {
        if (!std::isfinite(f)) {
          if (errOut)
            *errOut = "Non-finite weight in SRSPN001: " + path;
          return false;
        }
      }
      return true;
    };

    if (!readVec(conv1W_, midCh * 9U * inCh)
        || !readVec(conv1B_, midCh)
        || !readVec(conv2W_, stemCh * 9U * midCh)
        || !readVec(conv2B_, stemCh)
        || !readVec(rowProjW_, D * BOARD_WIDTH * stemCh)
        || !readVec(rowProjB_, D)
        || !readVec(rowPos_, nTokens * D)) {
      return false;
    }
    if (gDim > 0U) {
      if (!readVec(globFc1W_, D * gDim)
          || !readVec(globFc1B_, D)
          || !readVec(globFc2W_, D * D)
          || !readVec(globFc2B_, D)) {
        return false;
      }
    }
    layers_.resize(hdr_.numLayers);
    for (uint32_t l = 0; l < hdr_.numLayers; ++l) {
      EncoderLayer &L = layers_[l];
      if (!readVec(L.norm1W, D)
          || !readVec(L.norm1B, D)
          || !readVec(L.inProjW, 3U * D * D)
          || !readVec(L.inProjB, 3U * D)
          || !readVec(L.outProjW, D * D)
          || !readVec(L.outProjB, D)
          || !readVec(L.norm2W, D)
          || !readVec(L.norm2B, D)
          || !readVec(L.linear1W, ffnDim * D)
          || !readVec(L.linear1B, ffnDim)
          || !readVec(L.linear2W, D * ffnDim)
          || !readVec(L.linear2B, D)) {
        return false;
      }
    }
    if (!readVec(outNormW_, D)
        || !readVec(outNormB_, D)
        || !readVec(rowDownW_, rowDownDim * D)
        || !readVec(rowDownB_, rowDownDim)
        || !readVec(fcW_, fcDim * nTokens * rowDownDim)
        || !readVec(fcB_, fcDim)
        || !readVec(headW_, headOut * fcDim)
        || !readVec(headB_, headOut)) {
      return false;
    }
    if (ifs.peek() != std::char_traits<char>::eof()) {
      if (errOut)
        *errOut = "Unexpected trailing bytes in SRSPN001: " + path;
      return false;
    }

    binCenters_.resize(hdr_.numBins);
    if (hdr_.numBins > 1U) {
      const double binW =
          (static_cast<double>(hdr_.hlVMax) - static_cast<double>(hdr_.hlVMin))
          / static_cast<double>(hdr_.numBins);
      for (uint32_t k = 0; k < hdr_.numBins; ++k) {
        binCenters_[k] = static_cast<float>(static_cast<double>(hdr_.hlVMin)
                                            + (static_cast<double>(k) + 0.5) * binW);
      }
    } else {
      binCenters_[0] = 1.0f;
    }

    loaded_ = true;
    return true;
  }

  bool loaded_ = false;
  SpatialNetHeader hdr_{};
  std::vector<float> conv1W_, conv1B_;
  std::vector<float> conv2W_, conv2B_;
  std::vector<float> rowProjW_, rowProjB_;
  std::vector<float> rowPos_;
  std::vector<float> globFc1W_, globFc1B_, globFc2W_, globFc2B_;
  std::vector<EncoderLayer> layers_;
  std::vector<float> outNormW_, outNormB_;
  std::vector<float> rowDownW_, rowDownB_;
  std::vector<float> fcW_, fcB_;
  std::vector<float> headW_, headB_;
  std::vector<float> binCenters_;
};

} // namespace das

#endif // DAS_TABLEBASE_SPATIAL_NET_20ROW_HPP
