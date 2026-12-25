// Shared C++ feature extraction, SRFP0001 parity evaluator, and production fastEval baseline
// scorer for the speed-conditioned linear rollout policy.
//
// Compile:
//   clang++ -O3 -std=c++20 -Wall -Wextra -Werror -shared -fPIC \
//     -Isrc/backend -Isrc/data -Iexperimental/das_tablebase \
//     experimental/cpp_distill/fast_policy_lib.cpp -o build/py_dylibs/libfast_policy.dylib

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#pragma clang diagnostic ignored "-Wignored-qualifiers"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wignored-qualifiers"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include "eval_adapter.hpp"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include "fast_policy_model.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kNumRegimes = 5;

struct RegimeInfo {
  const char *timeline;
  int level;
  int gravity;
};

constexpr RegimeInfo kRegimes[kNumRegimes] = {
    {"X.....", 19, 2},     // 0: 10Hz L19 (max5=6)
    {"X.....", 18, 3},     // 1: 10Hz L18 (max5=10)
    {"X.", 19, 2},         // 2: 30Hz L19 (max5=14)
    {"X....", 19, 2},      // 3: 12Hz L19 (max5=8)
    {"X..", 19, 2},        // 4: 20Hz L19 (max5=12)
};

distill::LeafPhysicsContext gPhysics[kNumRegimes];
distill::FastPolicyWeights gPrecomp[kNumRegimes];
PieceRangeContext gPrcLookup[kNumRegimes][4];
std::once_flag gInitOnce;

void ensureInit() {
  std::call_once(gInitOnce, []() {
    static constexpr float kZeroW[distill::kFastPolicyAnchors][distill::kFastPolicyDim] = {};
    for (int r = 0; r < kNumRegimes; ++r) {
      for (int g = 1; g <= 3; ++g) {
        gPrcLookup[r][g] = getPieceRangeContext(kRegimes[r].timeline, g, false);
      }
      gPrcLookup[r][0] = getPieceRangeContext(kRegimes[r].timeline, 1, true);
      const PieceRangeContext &prc = gPrcLookup[r][kRegimes[r].gravity];
      distill::LeafPhysicsContext &dst = gPhysics[r];
      for (int c = 0; c < 7; ++c) dst.maxLeft5[c] = prc.maxAccessibleLeft5Surface[c];
      for (int c = 0; c < 5; ++c) dst.maxRight4[c] = prc.maxAccessibleRightSurface[5 + c];
      for (int c = 0; c < 5; ++c) dst.maxLeftL[c] = prc.maxAccessibleLeftLPieceSurface[c];
      dst.max5TapHeight = prc.max5TapHeight;
      dst.max4TapHeight = prc.max4TapHeight;
      gPrecomp[r] =
          distill::interpolateFastPolicyWeights(kZeroW, dst.max5TapHeight, dst.max4TapHeight);
    }
  });
}

struct ThreadJoinGuard {
  std::vector<std::thread> threads;
  ~ThreadJoinGuard() {
    for (auto &t : threads) {
      if (t.joinable()) t.join();
    }
  }
};

// Reconstructs a canonical production GameState under a given EvalContext.
inline GameState buildProdGameState(const uint16_t rows[20], int level, int lines,
                                    const EvalContext &ctx) noexcept {
  GameState st{};
  for (int r = 0; r < 20; ++r) {
    st.board[r] = static_cast<unsigned int>(rows[r] & 0x3FFU);
  }
  st.level = level;
  st.lines = lines;
  getSurfaceArray(st.board, st.surfaceArray);
  auto holes = updateSurfaceAndHoles(st.surfaceArray, st.board,
                                     ctx.countWellHoles ? -1 : ctx.wellColumn, ctx.aiMode == DIG);
  st.numTrueHoles = holes.first;
  st.numPartialHoles = holes.second;
  return st;
}

inline int boardPopcount(const uint16_t rows[20]) noexcept {
  int total = 0;
  for (int r = 0; r < 20; ++r) {
    total += distill::leafPopcount10(rows[r]);
  }
  return total;
}

} // namespace

extern "C" {

int fast_policy_get_dim() {
  return distill::kFastPolicyDim;
}

int fast_policy_get_regime_info(int regimeId, int *outMax5, int *outMax4) {
  if (regimeId < 0 || regimeId >= kNumRegimes || !outMax5 || !outMax4) return -1;
  ensureInit();
  *outMax5 = gPhysics[regimeId].max5TapHeight;
  *outMax4 = gPhysics[regimeId].max4TapHeight;
  return 0;
}

int fast_policy_extract_batch(int n, const uint16_t *rowsFlat, const uint8_t *lcArr, int regimeId,
                              float *outFeats) {
  try {
    if (n < 0 || regimeId < 0 || regimeId >= kNumRegimes) return -1;
    if (n == 0) return 0;
    if (!rowsFlat || !lcArr || !outFeats) return -1;
    for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
      if (lcArr[i] > 4U) return -1;
    }
    ensureInit();
    const distill::LeafPhysicsContext &ctx = gPhysics[regimeId];
    const distill::FastPolicyWeights &precomp = gPrecomp[regimeId];
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int nThreads = (n >= 4096) ? std::max(1, std::min(8, hw > 0 ? hw : 4)) : 1;
    auto worker = [&](int t) {
      const size_t start =
          (static_cast<size_t>(n) * static_cast<size_t>(t)) / static_cast<size_t>(nThreads);
      const size_t end =
          (static_cast<size_t>(n) * static_cast<size_t>(t + 1)) / static_cast<size_t>(nThreads);
      for (size_t i = start; i < end; ++i) {
        distill::extractFastPolicyFeatures(
            rowsFlat + i * 20U, static_cast<int>(lcArr[i]), ctx, precomp,
            outFeats + i * static_cast<size_t>(distill::kFastPolicyDim));
      }
    };
    if (nThreads <= 1) {
      worker(0);
    } else {
      ThreadJoinGuard guard;
      guard.threads.reserve(static_cast<size_t>(nThreads));
      for (int t = 0; t < nThreads; ++t) guard.threads.emplace_back(worker, t);
    }
    return 0;
  } catch (...) {
    return -2;
  }
}

int fast_policy_eval_srfp_batch(const char *modelPath, int n, const uint16_t *rowsFlat,
                                const uint8_t *lcArr, int regimeId, float *outScores) {
  try {
    if (!modelPath || n < 0 || regimeId < 0 || regimeId >= kNumRegimes) return -1;
    if (n == 0) return 0;
    if (!rowsFlat || !lcArr || !outScores) return -1;
    for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
      if (lcArr[i] > 4U) return -1;
    }
    ensureInit();
    auto model = std::make_unique<distill::FastPolicyModel>();
    std::string err;
    if (!model->load(modelPath, &err)) {
      std::fprintf(stderr, "[fast_policy_eval_srfp_batch] %s\n", err.c_str());
      return -3;
    }
    const distill::LeafPhysicsContext &ctx = gPhysics[regimeId];
    const distill::FastPolicyWeights w = model->weightsForContext(ctx);
    alignas(32) float feat[distill::kFastPolicyDim];
    for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
      distill::extractFastPolicyFeatures(rowsFlat + i * 20U, static_cast<int>(lcArr[i]), ctx, w,
                                         feat);
      outScores[i] = w.dot(feat);
    }
    return 0;
  } catch (...) {
    return -2;
  }
}

// Evaluates production fastEval (AGGRO mode) on every candidate without oracle terminal overrides
// so offline rankings match production pickLockPlacement apples-to-apples.
// Reconstructs exact parent occupancy via bitwise AND of lc == 0 candidates when two disjoint
// placements exist, falling back to stratum == 2 / all-dirty zero-clear check for parent AiMode.
int prod_fasteval_score_decisions(int nDec, int nCands, const int32_t *candOffsets,
                                  const uint16_t *candCounts, const uint8_t *strata,
                                  const uint16_t *candRowsFlat, const uint8_t *candLc,
                                  int regimeId, float *outScores) {
  try {
    if (nDec < 0 || nCands < 0 || regimeId < 0 || regimeId >= kNumRegimes) return -1;
    if (nDec == 0) return 0;
    if (!candOffsets || !candCounts || !strata || !candRowsFlat || !candLc || !outScores) {
      return -1;
    }
    for (int d = 0; d < nDec; ++d) {
      const int64_t off = static_cast<int64_t>(candOffsets[d]);
      const int64_t cnt = static_cast<int64_t>(candCounts[d]);
      if (off < 0 || cnt < 0 || off + cnt > static_cast<int64_t>(nCands)) {
        return -1;
      }
    }
    for (size_t i = 0; i < static_cast<size_t>(nCands); ++i) {
      if (candLc[i] > 4U) return -1;
    }
    ensureInit();
    // Use stationary early-game line count (20), away from killscreen lineout thresholds.
    constexpr int kStationaryLines = 20;
    const int level = kRegimes[regimeId].level;
    const PieceRangeContext *prcLookup = gPrcLookup[regimeId];

    GameState dummyStd{};
    dummyStd.level = level;
    dummyStd.lines = kStationaryLines;
    dummyStd.numTrueHoles = 0;
    const EvalContext stdCtx = getEvalContext(dummyStd, prcLookup, false, AGGRO);

    GameState dummyDig = dummyStd;
    dummyDig.numTrueHoles = 1;
    const EvalContext digCtx = getEvalContext(dummyDig, prcLookup, false, AGGRO);

    for (int d = 0; d < nDec; ++d) {
      const size_t off = static_cast<size_t>(candOffsets[d]);
      const uint16_t cnt = candCounts[d];

      // Try exact parent reconstruction via bitwise AND of lc == 0 candidates.
      uint16_t andRows[20];
      std::fill(andRows, andRows + 20, uint16_t{0x3FFU});
      int lc0Count = 0;
      int firstLc0Pop = 0;
      for (uint16_t k = 0; k < cnt; ++k) {
        const size_t idx = off + static_cast<size_t>(k);
        if (candLc[idx] == 0U) {
          const uint16_t *cr = candRowsFlat + idx * 20U;
          if (lc0Count == 0) firstLc0Pop = boardPopcount(cr);
          for (int r = 0; r < 20; ++r) {
            andRows[r] = static_cast<uint16_t>(andRows[r] & (cr[r] & 0x3FFU));
          }
          lc0Count++;
        }
      }

      bool parentIsDig = false;
      if (lc0Count >= 2 && boardPopcount(andRows) + 4 == firstLc0Pop) {
        GameState parentRec = buildProdGameState(andRows, level, kStationaryLines, stdCtx);
        parentIsDig = (parentRec.numTrueHoles >= 1);
      } else if (strata[d] == 2U) {
        parentIsDig = true;
      } else if (lc0Count > 0) {
        int dirtyLc0 = 0;
        for (uint16_t k = 0; k < cnt; ++k) {
          const size_t idx = off + static_cast<size_t>(k);
          if (candLc[idx] == 0U) {
            GameState probe =
                buildProdGameState(candRowsFlat + idx * 20U, level, kStationaryLines, stdCtx);
            if (probe.numTrueHoles >= 1) dirtyLc0++;
          }
        }
        parentIsDig = (dirtyLc0 == lc0Count);
      }

      const EvalContext &evalCtx = parentIsDig ? digCtx : stdCtx;
      const GameState &parentRef = parentIsDig ? dummyDig : dummyStd;
      for (uint16_t k = 0; k < cnt; ++k) {
        const size_t idx = off + static_cast<size_t>(k);
        GameState child = buildProdGameState(candRowsFlat + idx * 20U, level,
                                             kStationaryLines + static_cast<int>(candLc[idx]),
                                             evalCtx);
        outScores[idx] = fastEval(parentRef, child, NO_PLACEMENT, &evalCtx);
      }
    }
    return 0;
  } catch (...) {
    return -2;
  }
}

} // extern "C"
