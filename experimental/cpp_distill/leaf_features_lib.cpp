// Shared C++ library (libleaf_features.dylib) exposing exact production PieceRangeContext-based
// 340-feature extraction and SRLV0001 parity evaluation for Phase 2 PyTorch training & gating.
//
// Compile:
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror -pthread -shared -fPIC \
//     -I experimental/das_tablebase experimental/cpp_distill/leaf_features_lib.cpp \
//     -o build/py_dylibs/libleaf_features.dylib

#include "distill_common.hpp"
#include "leaf_value_model.hpp"

// Include production piece_ranges.cpp via eval_adapter.hpp (read-only) so LeafPhysicsContext
// is 100% identical to production src/backend/ across all timelines and levels.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wignored-qualifiers"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wsign-compare"
#endif
#include "../das_tablebase/eval_adapter.hpp"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

inline distill::LeafPhysicsContext makeCtxFromRange(const PieceRangeContext &prc) noexcept {
  distill::LeafPhysicsContext out{};
  for (int c = 0; c < 7; ++c) out.maxLeft5[c] = prc.maxAccessibleLeft5Surface[c];
  for (int c = 0; c < 5; ++c) out.maxRight4[c] = prc.maxAccessibleRightSurface[5 + c];
  for (int c = 0; c < 5; ++c) out.maxLeftL[c] = prc.maxAccessibleLeftLPieceSurface[c];
  out.max5TapHeight = prc.max5TapHeight;
  out.max4TapHeight = prc.max4TapHeight;
  return out;
}

// Regime IDs matching Phase 1 anchor IDs (0, 1, 2) + 2 interior OOD interpolation speeds (3, 4):
//   0 = 10 Hz L19 ("X.....", g=2) -> max5=6  (identical to 20 Hz L29)
//   1 = 10 Hz L18 ("X.....", g=3) -> max5=10 (identical to 15 Hz L19 & 30 Hz L29)
//   2 = 30 Hz L19 ("X.",     g=2) -> max5=14
//   3 = 12 Hz L19 ("X....",  g=2) -> max5=8  (unseen interior speed)
//   4 = 20 Hz L19 ("X..",    g=2) -> max5=12 (unseen interior speed)
inline bool getRegimePhysicsContext(int regimeId, distill::LeafPhysicsContext &out) noexcept {
  switch (regimeId) {
  case 0:
    out = makeCtxFromRange(getPieceRangeContext("X.....", 2, false));
    return true;
  case 1:
    out = makeCtxFromRange(getPieceRangeContext("X.....", 3, false));
    return true;
  case 2:
    out = makeCtxFromRange(getPieceRangeContext("X.", 2, false));
    return true;
  case 3:
    out = makeCtxFromRange(getPieceRangeContext("X....", 2, false));
    return true;
  case 4:
    out = makeCtxFromRange(getPieceRangeContext("X..", 2, false));
    return true;
  default:
    return false;
  }
}

struct ThreadJoinGuard {
  std::vector<std::thread> threads;
  ~ThreadJoinGuard() {
    for (auto &th : threads) {
      if (th.joinable()) th.join();
    }
  }
};

} // namespace

extern "C" {

int leaf_get_in_dim() {
  return distill::kLeafInDim;
}

int leaf_get_regime_info(int regimeId, int *outMax5, int *outMax4) {
  distill::LeafPhysicsContext ctx{};
  if (!getRegimePhysicsContext(regimeId, ctx)) return -1;
  if (outMax5) *outMax5 = ctx.max5TapHeight;
  if (outMax4) *outMax4 = ctx.max4TapHeight;
  return 0;
}

int leaf_extract_features_batch(int numBoards, const uint16_t *rows, int regimeId,
                                float *outFeats) {
  if (numBoards < 0) return -1;
  distill::LeafPhysicsContext ctx{};
  if (!getRegimePhysicsContext(regimeId, ctx)) return -1;
  if (numBoards == 0) return 0;
  if (rows == nullptr || outFeats == nullptr) return -1;
  try {
    const size_t total = static_cast<size_t>(numBoards);
    const size_t nThreads = (total >= 2048U) ? 8U : 1U;
    auto worker = [&](size_t tid) {
      const size_t start = (total * tid) / nThreads;
      const size_t end = (total * (tid + 1U)) / nThreads;
      for (size_t i = start; i < end; ++i) {
        distill::extractLeafFeaturesDense(
            &rows[i * distill::kLeafRows], ctx,
            &outFeats[i * distill::kLeafInDim]);
      }
    };
    if (nThreads == 1U) {
      worker(0U);
    } else {
      ThreadJoinGuard guard;
      guard.threads.reserve(nThreads);
      for (size_t t = 0; t < nThreads; ++t) {
        guard.threads.emplace_back(worker, t);
      }
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

int leaf_eval_srlv_batch(const char *modelPath, int numBoards, const uint16_t *rows, int regimeId,
                         const int32_t *prevPieces, float *outS, float *outA) {
  if (modelPath == nullptr || numBoards < 0) return -1;
  distill::LeafPhysicsContext ctx{};
  if (!getRegimePhysicsContext(regimeId, ctx)) return -1;
  if (numBoards == 0) return 0;
  if (rows == nullptr || prevPieces == nullptr || outS == nullptr || outA == nullptr) return -1;
  for (int i = 0; i < numBoards; ++i) {
    if (prevPieces[i] < -1 || prevPieces[i] >= 7) return -1;
  }
  try {
    auto mlp = std::make_unique<distill::LeafValueMlp>();
    std::string err;
    if (!mlp->load(modelPath, &err)) {
      std::fprintf(stderr, "leaf_eval_srlv_batch load failed: %s\n", err.c_str());
      return -1;
    }
    for (int i = 0; i < numBoards; ++i) {
      mlp->evalSA(&rows[static_cast<size_t>(i) * distill::kLeafRows], ctx, prevPieces[i], outS[i],
                  outA[i]);
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

int leaf_build_ood_probes(uint16_t *outRows, int maxProbes) {
  if (outRows == nullptr || maxProbes <= 0) return -1;
  try {
    const auto probes = distill::buildOodProbes();
    const int n = std::min(maxProbes, static_cast<int>(probes.size()));
    for (int i = 0; i < n; ++i) {
      std::memcpy(&outRows[static_cast<size_t>(i) * distill::kLeafRows],
                  probes[static_cast<size_t>(i)].rows, distill::kLeafRows * sizeof(uint16_t));
    }
    return n;
  } catch (...) {
    return -1;
  }
}

} // extern "C"
