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

constexpr bool isValidNnbNnOutDim(int outDim) noexcept {
  return outDim == 1 || outDim == NUM_PIECES;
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

// Compact cache-resident NNB NNUE (SRNNN002, 272 inputs, outDim in {1, 7}).
struct NnbDasNet {
  int inDim = NN_INPUT_DIM;
  int h1 = 128;
  int h2 = 64;
  int outDim = 1;
  RngMode rngMode = RngMode::Uniform;
  std::vector<float> params;

  bool isLoaded() const noexcept {
    return !params.empty()
           && isValidNnbNnOutDim(outDim)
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

  void initRandom(int hid1, int hid2, int outD, RngMode mode, uint64_t seed) {
    assert(hid1 > 0 && hid1 <= NN_MAX_HIDDEN_DIM);
    assert(hid2 > 0 && hid2 <= NN_MAX_HIDDEN_DIM);
    assert(isValidNnbNnOutDim(outD));
    inDim = NN_INPUT_DIM;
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

  void computeHidden(const float *__restrict__ x, float *__restrict__ a1,
                     float *__restrict__ a2) const noexcept {
    assert(isLoaded());
    if (h1 == 128 && h2 == 64) {
      computeHiddenFixed<128, 64>(x, a1, a2);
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

  void forwardFeaturesAll(const float x[NN_INPUT_DIM], float out[NUM_PIECES]) const noexcept {
    assert(isLoaded());
    if (h1 + h2 <= NN_FAST_STACK_SUM) {
      alignas(16) float buf[NN_FAST_STACK_SUM];
      forwardWithBuf(x, buf, buf + h1, out);
    } else {
      forwardLarge(x, out);
    }
  }

  float forwardFeaturesSlot(const float x[NN_INPUT_DIM], int slot) const noexcept {
    assert(isLoaded() && slot >= 0 && slot < outDim);
    if (h1 + h2 <= NN_FAST_STACK_SUM) {
      alignas(16) float buf[NN_FAST_STACK_SUM];
      return forwardSlotWithBuf(x, buf, buf + h1, slot);
    }
    return forwardSlotLarge(x, slot);
  }

  float evalScalar(const uint16_t rows[BOARD_ROWS]) const noexcept {
    assert(isLoaded() && outDim == 1);
    float x[NN_INPUT_DIM];
    extractNnFeatures20(rows, x, nullptr);
    return forwardFeaturesSlot(x, 0);
  }

  void evalPieceAll(const uint16_t rows[BOARD_ROWS], float out[NUM_PIECES]) const noexcept {
    assert(isLoaded() && outDim == NUM_PIECES);
    float x[NN_INPUT_DIM];
    extractNnFeatures20(rows, x, nullptr);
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
    float x[NN_INPUT_DIM];
    extractNnFeatures20(rows, x, nullptr);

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
    hdr.featureVersion = NN_FEATURE_VERSION_20;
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
    if (hdr.featureVersion != NN_FEATURE_VERSION_20
        || hdr.inDim != NN_INPUT_DIM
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
    for (int i = 0; i < NN_INPUT_DIM; ++i) {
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

// ---------------- Unified Hybrid NNB Move Selector (1-Ply + Optional 2-Ply allOut)
// ----------------

inline constexpr int ALL_OUT_PLY2_ALL_MOVES = MAX_PLACEMENTS;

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
  // 0 = 1-ply only; >0 = run 2-ply expectimax on up to top-K moves (by 1-ply qAllOut) when allOut.
  // Pass ALL_OUT_PLY2_ALL_MOVES to expand every legal placement without truncation.
  int allOutPly2TopK = 0;
};

struct HybridNnbChoice20 {
  bool hasMove = false;
  bool anyInTb = false;
  bool chosenInTb = false;
  bool allOut = false;
  bool usedPly2 = false;
  // True iff usedPly2 && at least one next-piece branch of the chosen ply-1 move had a TB-hitting
  // winning ply-2 reply.
  bool ply2HasTbBranch = false;
  bool fitsKey = false;
  BoardKey afterKey{};
  CompactPlacement move{};
  uint8_t linesCleared = 0;
  Board20 afterBoard = Board20::empty();
  double chosenScore = 0.0;
};

namespace detail {

struct Ply2CandWinner20 {
  int idx = 0;
  bool hitTb2 = false;
  double grounded = -std::numeric_limits<double>::infinity();
  double nonNeg = -std::numeric_limits<double>::infinity();
  double raw = -std::numeric_limits<double>::infinity();
};

// Outlined (noinline) so chooseHybridNnbMove20 stays < 4 KB stack with zero ___chkstk_darwin or
// dynamic stack realignment on the 1-ply hot path.
DAS_NN_NOINLINE inline void
refineAllOutMovePly2(const Board20 &board, int curPiece, int gravity,
                     const StepDiscountTable20 &disc, const IndexedNnbTablebase *tb,
                     const NnbDasNet *nn, bool hasTb, bool hasNn, bool needKey, bool finiteMargin,
                     double clampedMargin, const PlacementList &pl, const double *candQ1AllOut,
                     const HybridNnbOptions20 &opts, HybridNnbChoice20 &choice) noexcept {
  constexpr double tieEps = 1e-12;
  // Penalty for immediate ply-2 top-out in the raw tie-breaker only, ensuring any legal surviving
  // board (even with negative raw NNUE extrapolation) beats instant top-out on dead stacks.
  constexpr double PLY2_TOPOUT_RAW_PENALTY = -1000.0;

  static_assert(MAX_PLACEMENTS <= 65535, "uint16_t placement index overflow");
  const int evalCount = std::min(pl.count, opts.allOutPly2TopK);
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

  const bool isPieceModel =
      hasTb ? tb->isPiece() : (hasNn && nn->isPiece() && !opts.projectScalarNn);
  const RngMode modelRng = hasTb ? tb->rngMode() : (hasNn ? nn->rngMode : RngMode::Uniform);
  double nextW[NUM_PIECES];
  for (int n = 0; n < NUM_PIECES; ++n) {
    nextW[n] =
        isPieceModel ? pieceTransitionProb(modelRng, curPiece, n) : openingPieceProb(modelRng, n);
  }

  auto betterGrounded = [&](const Ply2CandWinner20 &cand, const Ply2CandWinner20 &cur) noexcept {
    if (cand.grounded > cur.grounded + tieEps) {
      return true;
    }
    if (std::abs(cand.grounded - cur.grounded) <= tieEps) {
      if (cand.hitTb2 != cur.hitTb2) {
        return cand.hitTb2;
      }
      if (cand.nonNeg > cur.nonNeg + tieEps) {
        return true;
      }
      if (std::abs(cand.nonNeg - cur.nonNeg) <= tieEps && cand.raw > cur.raw + tieEps) {
        return true;
      }
    }
    return false;
  };
  auto betterNonNeg = [&](const Ply2CandWinner20 &cand, const Ply2CandWinner20 &cur) noexcept {
    if (cand.nonNeg > cur.nonNeg + tieEps) {
      return true;
    }
    if (std::abs(cand.nonNeg - cur.nonNeg) <= tieEps && cand.raw > cur.raw + tieEps) {
      return true;
    }
    return false;
  };

  PlacementList pl2;
  uint16_t after1Rows[BOARD_ROWS];
  uint16_t after2Rows[BOARD_ROWS];
  bool anyCandHitTb2 = false;
  Ply2CandWinner20 bestG{};
  Ply2CandWinner20 bestNN{};

  for (int ci = 0; ci < evalCount; ++ci) {
    const int idx = needPartialSort ? static_cast<int>(order[ci]) : ci;
    const CompactPlacement &p1 = pl.data[idx];
    const uint8_t lc1 = applyPlacement20(board, curPiece, p1.rot, p1.x, p1.y, after1Rows);
    const double rew1 = REWARD_NORM_TETRIS[lc1];
    const double dFac1 = disc.f[lc1];

    const Board20 b1 = Board20::fromRows(after1Rows);
    const TuckSetupInfo tucks2 = computeTuckSetupInfo(b1);

    double expGrounded = 0.0;
    double expNonNeg = 0.0;
    double expRaw = 0.0;
    bool candHitTb2 = false;

    for (int n = 0; n < NUM_PIECES; ++n) {
      const double wn = nextW[n];
      if (wn <= 0.0) {
        continue;
      }
      findPlacements10Hz(b1, tucks2, n, gravity, pl2);
      if (pl2.count == 0) {
        expRaw += wn * PLY2_TOPOUT_RAW_PENALTY;
        continue;
      }

      double bestG2 = -std::numeric_limits<double>::infinity();
      double bestNN2 = -std::numeric_limits<double>::infinity();
      double bestR2 = -std::numeric_limits<double>::infinity();
      bool bestG2Tb = false;

      for (int j = 0; j < pl2.count; ++j) {
        const CompactPlacement &p2 = pl2.data[j];
        const uint8_t lc2 = applyPlacement20(b1, n, p2.rot, p2.x, p2.y, after2Rows);
        const double rew2 = REWARD_NORM_TETRIS[lc2];
        const double dFac2 = disc.f[lc2];
        const int sr2 =
            (lc2 == 0)
                ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow), static_cast<int>(p2.y)))
                : 0;

        BoardKey key2{};
        const bool skipKey = (lc2 == 0 && b1.numHoles > KEY_MAX_HOLES && p2.tuckInput == '.');
        const bool fits2 = (!skipKey && (hasTb || opts.gateNonKeyToZero))
                               ? encodeBoardKey(after2Rows, key2, sr2)
                               : false;
        const uint32_t cid2 = (hasTb && fits2) ? tb->findBoardId(key2) : INVALID_BOARD_ID;

        bool hitTb2 = false;
        double q2G = rew2;
        double q2NN = rew2;
        double q2R = rew2;

        if (cid2 != INVALID_BOARD_ID) {
          hitTb2 = true;
          q2G = rew2 + dFac2 * tb->continuationById(cid2, n);
          q2NN = q2G;
          q2R = q2G;
        } else if (hasNn && dFac2 != 0.0 && (!opts.gateNonKeyToZero || fits2)) {
          double contRaw2 = 0.0;
          double contNonNeg2 = 0.0;
          nn->evalContinuationPair(after2Rows, nn->rngMode, n, opts.projectScalarNn, contRaw2,
                                   contNonNeg2, gravity);
          q2R = rew2 + dFac2 * contRaw2;
          q2NN = rew2 + dFac2 * contNonNeg2;
          q2G = finiteMargin ? (rew2 + dFac2 * std::max(0.0, contNonNeg2 - clampedMargin)) : rew2;
        }

        if (j == 0
            || q2G > bestG2 + tieEps
            || (std::abs(q2G - bestG2) <= tieEps && hitTb2 && !bestG2Tb)) {
          bestG2 = q2G;
          bestG2Tb = hitTb2;
        }
        if (j == 0 || q2NN > bestNN2) {
          bestNN2 = q2NN;
        }
        if (j == 0 || q2R > bestR2) {
          bestR2 = q2R;
        }
      }

      if (bestG2Tb) {
        candHitTb2 = true;
      }
      expGrounded += wn * bestG2;
      expNonNeg += wn * bestNN2;
      expRaw += wn * bestR2;
    }

    Ply2CandWinner20 cand{};
    cand.idx = idx;
    cand.hitTb2 = candHitTb2;
    cand.grounded = rew1 + dFac1 * expGrounded;
    cand.nonNeg = rew1 + dFac1 * expNonNeg;
    cand.raw = rew1 + dFac1 * expRaw;

    if (candHitTb2) {
      anyCandHitTb2 = true;
    }
    if (ci == 0 || betterGrounded(cand, bestG)) {
      bestG = cand;
    }
    if (ci == 0 || betterNonNeg(cand, bestNN)) {
      bestNN = cand;
    }
  }

  const Ply2CandWinner20 &win = anyCandHitTb2 ? bestG : bestNN;
  const CompactPlacement &winMove = pl.data[win.idx];
  const uint8_t winLc =
      applyPlacement20(board, curPiece, winMove.rot, winMove.x, winMove.y, after1Rows);
  const int winSr = (winLc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                        static_cast<int>(winMove.y)))
                                 : 0;
  BoardKey winKey{};
  const bool winFits = needKey ? encodeBoardKey(after1Rows, winKey, winSr) : false;

  choice.usedPly2 = true;
  choice.ply2HasTbBranch = win.hitTb2;
  choice.fitsKey = winFits;
  choice.afterKey = winKey;
  choice.move = winMove;
  choice.linesCleared = winLc;
  choice.chosenScore = anyCandHitTb2 ? win.grounded : win.nonNeg;
  choice.afterBoard = Board20::fromRows(after1Rows);
}

} // namespace detail

// Shared Hybrid NNB move selector used by generate_nnb_20row, train_nn_nnb_20row, and
// benchmark_nnb_20row.
//   - TB lookups use tb->continuationById(cid, curPiece) (using the TB's trained rngMode).
//   - NNUE fallbacks use nn->rngMode (the agent's trained model, independent of environment RNG).
//   - Mixed IN/OUT moves subtract safetyMargin from NNUE continuations (in-TB wins ties).
//   - All-OUT turns rank raw unclamped NNUE continuations (or 2-ply expectimax with ply-2 TB
//     re-entry and exact spawn-death detection when opts.allOutPly2TopK > 0).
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
  const double tieEps = 1e-12;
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

    if (i == 0 || qGrounded > bestGrounded + tieEps) {
      bestGrounded = qGrounded;
      bestGroundedInTb = hitTb;
      bestGroundedFits = fitsKey;
      bestGroundedKey = afterKey;
      bestGroundedIdx = i;
      bestGroundedLc = lc;
      std::memcpy(bestGroundedRows, afterRows, sizeof(afterRows));
    } else if (std::abs(qGrounded - bestGrounded) <= tieEps && hitTb && !bestGroundedInTb) {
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

  detail::refineAllOutMovePly2(board, curPiece, gravity, disc, tb, nn, hasTb, hasNn, needKey,
                               finiteMargin, clampedMargin, pl, candQ1AllOut, opts, choice);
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
  float parentX[NN_INPUT_DIM];
  const StepDiscountTable20 disc = StepDiscountTable20::make(cfg.gamma, cfg.discountMode);
  const double invT = 1.0 / std::max(1e-6, cfg.temperature);

  for (int idx = 0; idx < count; ++idx) {
    const NnbLabeledDecision20 &d = data[static_cast<size_t>(indices[idx])];

    // 1. Parent Huber value loss (1 output for Scalar, 7 outputs for Piece).
    if (d.boardInTb && cfg.valWeight > 0.0) {
      extractNnFeatures20(d.rows.data(), parentX, nullptr);
      net.computeHidden(parentX, sc.parentA1.data(), sc.parentA2.data());
      double dOut[NUM_PIECES] = {};
      const double scale = cfg.valWeight / static_cast<double>(outD);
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
        float *mx = sc.candX.data() + m * NN_INPUT_DIM;
        float *ma1 = sc.candA1.data() + m * static_cast<size_t>(h1);
        float *ma2 = sc.candA2.data() + m * static_cast<size_t>(h2);
        extractNnFeatures20(mv.afterRows.data(), mx, nullptr);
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
      totalLoss += cfg.rankWeight * klLoss;
    }

    const double childScale =
        doChildVal ? (cfg.childValWeight / static_cast<double>(childValCount)) : 0.0;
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
        dLdu += cfg.rankWeight * (sc.probQ[m] - sc.probP[m]) * invT * contScale;
      }
      if (dLdu != 0.0) {
        double dOut[NUM_PIECES] = {};
        dOut[targetSlot] = dLdu;
        const float *mx = sc.candX.data() + m * NN_INPUT_DIM;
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
    float x[NN_INPUT_DIM];
    float predOut[NUM_PIECES];

    for (size_t i = begin; i < end; ++i) {
      const NnbLabeledDecision20 &d = data[i];
      if (d.boardInTb) {
        extractNnFeatures20(d.rows.data(), x, nullptr);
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
          extractNnFeatures20(mv.afterRows.data(), x, nullptr);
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

inline void trainNnbDasNet(NnbDasNet &net, const std::vector<NnbLabeledDecision20> &trainData,
                           const std::vector<NnbLabeledDecision20> &valData,
                           const NnTrainConfig20 &cfg, int outDim, RngMode rngMode) {
  if (!net.isLoaded() || net.h1 != cfg.h1 || net.h2 != cfg.h2 || net.outDim != outDim) {
    net.initRandom(cfg.h1, cfg.h2, outDim, rngMode, cfg.seed);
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
