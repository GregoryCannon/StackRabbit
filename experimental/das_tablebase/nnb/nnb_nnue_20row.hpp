#ifndef DAS_TABLEBASE_NNB_NNUE_20ROW_HPP
#define DAS_TABLEBASE_NNB_NNUE_20ROW_HPP

// Transitional No-Next-Box NNUE, hybrid search, and distillation sampler shims.
// The unified NNUE format (SRNNV001 / SRNNF001 / SRNNN002 / SRNNNF01), MLP forward pass, and
// multi-task Adam trainer live in ../nnue_20row.hpp; the staged 1/2/3-ply hybrid move selector,
// soft-boundary adapter, and sampleDistillDatasetNnb20 live in ../nnb_search_20row.hpp.

#include "../core_20row.hpp"
#include "../nnb_search_20row.hpp"
#include "../nnue_20row.hpp"
#include "../tablebase_io_20row.hpp"
#include "nnb_io_20row.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace das::nnb {

// TODO(unification): remove transitional NNB_* feature/version aliases once NNB callers use
// das::NN_* directly.
using das::NN_NNB_FILE_MAGIC;
inline constexpr uint32_t NNB_FEATURE_VERSION_V2 = NN_FEATURE_VERSION_V2;
inline constexpr uint32_t NNB_FEATURE_VERSION_V3 = NN_FEATURE_VERSION_V3;
inline constexpr int NNB_INPUT_DIM_V2 = NN_INPUT_DIM_V2;
inline constexpr int NNB_INPUT_DIM_V3 = NN_INPUT_DIM_V3;
inline constexpr int NNB_MAX_INPUT_DIM = NN_MAX_INPUT_DIM;

inline constexpr int NNB_V3_HOLE_WEIGHT_OFF = NN_V3_HOLE_WEIGHT_OFF;
inline constexpr int NNB_V3_COL_BURIAL_OFF = NN_V3_COL_BURIAL_OFF;
inline constexpr int NNB_V3_HW_ROW_MASK_OFF = NN_V3_HW_ROW_MASK_OFF;
inline constexpr int NNB_V3_TRUE_HOLES_OFF = NN_V3_TRUE_HOLES_OFF;
inline constexpr int NNB_V3_OPEN_OVERHANG_OFF = NN_V3_OPEN_OVERHANG_OFF;
inline constexpr int NNB_V3_HOLE_CAP_ROWS_OFF = NN_V3_HOLE_CAP_ROWS_OFF;
inline constexpr int NNB_V3_HOLE_CAP_COUNT_OFF = NN_V3_HOLE_CAP_COUNT_OFF;
inline constexpr int NNB_V3_DIAG_ADJ1_OFF = NN_V3_DIAG_ADJ1_OFF;
inline constexpr int NNB_V3_DIAG_ADJ2_OFF = NN_V3_DIAG_ADJ2_OFF;
inline constexpr int NNB_V3_COL_DIFF_OFF = NN_V3_COL_DIFF_OFF;
inline constexpr int NNB_V3_COL_WELL_OFF = NN_V3_COL_WELL_OFF;
inline constexpr int NNB_V3_FLAT_SPOTS_OFF = NN_V3_FLAT_SPOTS_OFF;
inline constexpr int NNB_V3_LEFT5_EXCESS_OFF = NN_V3_LEFT5_EXCESS_OFF;
inline constexpr int NNB_V3_LEFT5_BLOCKED_OFF = NN_V3_LEFT5_BLOCKED_OFF;
inline constexpr int NNB_V3_LEFTL_EXCESS_OFF = NN_V3_LEFTL_EXCESS_OFF;
inline constexpr int NNB_V3_LEFTL_BLOCKED_OFF = NN_V3_LEFTL_BLOCKED_OFF;
inline constexpr int NNB_V3_RIGHT4_EXCESS_OFF = NN_V3_RIGHT4_EXCESS_OFF;
inline constexpr int NNB_V3_RIGHT4_BLOCKED_OFF = NN_V3_RIGHT4_BLOCKED_OFF;

constexpr bool isValidNnbFeatureVersion(uint32_t fv) noexcept {
  return isValidNnFeatureVersion(fv);
}

constexpr int nnbInputDimForFeatureVersion(uint32_t fv) noexcept {
  return nnInputDimForFeatureVersion(fv);
}

using das::anyPieceHasLegalMove10Hz;

// TODO(unification): remove once NNB callers call das::extractNnFeatures20 directly.
// Extracts 272 (v2) or 335 (v3) normalized floats for L19 (or specified gravity) NNB boards.
inline void extractNnbFeatures20(const uint16_t rows[BOARD_ROWS], uint32_t featureVersion,
                                 float *out, int gravity = GRAVITY_L19) noexcept {
  das::extractNnFeatures20(rows, featureVersion, out, gravity, nullptr);
}

// TODO(unification): remove NnbDasNet shim once NNB tools migrate directly to das::TinyDasNet.
// Thin No-Next-Box derived shim over unified das::TinyDasNet (SRNNN002 / SRNNNF01, outDim == 7).
struct NnbDasNet : public das::TinyDasNet {
  NnbDasNet() noexcept {
    playMode = PlayMode::NoNextBox;
    featureVersion = NN_FEATURE_VERSION_V2;
    trainedLevel = 0U;
    inDim = NN_INPUT_DIM_V2;
    h1 = 128;
    h2 = 64;
    outDim = NUM_PIECES;
    rngMode = RngMode::Uniform;
    isHorizonNormalized = false;
  }

  NnbDasNet(das::TinyDasNet base) noexcept : das::TinyDasNet(std::move(base)) {}

  void initRandom(int hid1, int hid2, int outD, RngMode mode, uint64_t seed,
                  uint32_t featVer = NNB_FEATURE_VERSION_V2, uint8_t level = 0U) {
    das::TinyDasNet::initRandom(hid1, hid2, mode, seed, outD, /*horizonNormalized=*/false, featVer,
                                PlayMode::NoNextBox, level);
  }

  // TODO(unification): remove once NNB callers use das::TinyDasNet::evalNnbAll directly.
  void evalPieceAll(const uint16_t rows[BOARD_ROWS], float out[NUM_PIECES],
                    const float horizon[3] = nullptr) const noexcept {
    das::TinyDasNet::evalNnbAll(rows, out, horizon);
  }

  // TODO(unification): remove once NNB callers use das::TinyDasNet::forwardFeaturesOutput directly.
  float forwardFeaturesSlot(const float *x, int slot) const noexcept {
    return das::TinyDasNet::forwardFeaturesOutput(x, slot);
  }

  NnbDasNet expandV2ToV3(uint8_t targetLevel = 0U) const {
    return NnbDasNet(das::TinyDasNet::expandV2ToV3(targetLevel));
  }

  NnbDasNet scaledOutputCopy(float scale) const {
    return NnbDasNet(das::TinyDasNet::scaledOutputCopy(scale));
  }

  // Strictly loads PlayMode::NoNextBox NNUEs (SRNNN002 / SRNNNF01).
  bool load(const std::string &path, std::string *errOut = nullptr) {
    return das::TinyDasNet::loadForMode(path, PlayMode::NoNextBox, errOut);
  }
};

// TODO(unification): Remove transitional NNB search re-exports once nnb/ CLIs fold into unified
// entrypoints using ../nnb_search_20row.hpp directly.
using das::ALL_OUT_PLY2_ALL_MOVES;
using das::chooseHybridNnbMove20;
using das::HybridNnbChoice20;
using das::HybridNnbOptions20;
using das::MAX_PLY3_BEAM_K1;
using das::MAX_PLY3_BEAM_K2;
using das::NnbSoftBoundaryEval20;
using das::pickRunnerUpNnbMove20;
using das::ScoredNnbMove20;

namespace detail {

using das::detail::evalPostLockExpectimax1Ply;
using das::detail::evalPostLockExpectimax2PlyBeam;
using das::detail::HYBRID_TIE_EPS;
using HybridSearchCtx20 = das::detail::HybridSearchCtx20<das::IndexedNnbTablebase>;
using das::detail::insertTopK20;
using das::detail::PlyNonNegCand20;
using das::detail::strictBetterPlyNonNeg20;

} // namespace detail

// ---------------- On-Policy NNB Distillation & Unified Multi-Task Trainer Shim ----------------

// TODO(unification): remove transitional NnbLabeled* / NnbDistill* aliases once NNB callers use
// das::Labeled* and ../nnb_search_20row.hpp directly.
using NnbLabeledMoveCand20 = das::LabeledMoveCand20;
using NnbLabeledDecision20 = das::LabeledDecision20;
using das::NnbDistillSampleConfig20;
using das::NnbDistillSampleStats20;
using das::sampleDistillDatasetNnb20;

namespace detail {

// TODO(unification): remove once NNB tests call das::detail::computeBatchSliceLossAndGrad directly.
inline double computeNnbBatchSliceLossAndGrad(const NnbDasNet &net,
                                              const std::vector<NnbLabeledDecision20> &data,
                                              const int *indices, int count,
                                              const NnTrainConfig20 &cfg,
                                              std::vector<double> &gradOut,
                                              das::detail::WorkerTrainScratch &sc) noexcept {
  return das::detail::computeBatchSliceLossAndGrad(net, data, indices, count, cfg, gradOut, sc);
}

} // namespace detail

// TODO(unification): remove NnbEvalMetrics20 / evaluateNnbDasNet / trainNnbDasNet shims once NNB
// tools migrate directly to das::evaluateNnOnDecisions20 / das::trainTinyDasNet.
using NnbEvalMetrics20 = das::NnEvalMetrics20;

inline NnbEvalMetrics20 evaluateNnbDasNet(const NnbDasNet &net,
                                          const std::vector<NnbLabeledDecision20> &data,
                                          double gamma, DiscountMode discountMode,
                                          int numThreads = 1,
                                          NnCalibrationStats20 *calOut = nullptr,
                                          das::detail::PersistentWorkerPool *sharedPool = nullptr) {
  if (!net.isLoaded() || data.empty()) {
    if (calOut != nullptr) {
      *calOut = NnCalibrationStats20::allNan();
    }
    return NnbEvalMetrics20::allNan();
  }
  const int threads = (sharedPool != nullptr) ? sharedPool->numThreads() : std::max(1, numThreads);
  std::unique_ptr<das::detail::PersistentWorkerPool> ownedPool;
  das::detail::PersistentWorkerPool *pool = sharedPool;
  if (pool == nullptr && threads > 1 && data.size() >= 256) {
    ownedPool = std::make_unique<das::detail::PersistentWorkerPool>(threads);
    pool = ownedPool.get();
  }
  const NnbEvalMetrics20 m =
      das::evaluateNnOnDecisions20(net, data, gamma, pool, discountMode, 1.0);
  if (calOut != nullptr) {
    *calOut = das::evaluateNnCalibration20(net, data, threads);
  }
  return m;
}

// Trains `net` via unified das::trainTinyDasNet in PlayMode::NoNextBox mode.
// When `featureVersion == 0`, preserves an already-loaded `net`'s featureVersion (or initializes
// v2 if unloaded); an explicit v2/v3 enforces that version.
inline void trainNnbDasNet(NnbDasNet &net, const std::vector<NnbLabeledDecision20> &trainData,
                           const std::vector<NnbLabeledDecision20> &valData,
                           const NnTrainConfig20 &cfg, int outDim, RngMode rngMode,
                           uint32_t featureVersion = 0U) {
  const uint32_t targetFv = (featureVersion != 0U)
                                ? featureVersion
                                : (net.isLoaded() ? net.featureVersion : NNB_FEATURE_VERSION_V2);
  assert(isValidNnbFeatureVersion(targetFv));
  NnTrainConfig20 cfgCopy = cfg;
  cfgCopy.playMode = PlayMode::NoNextBox;
  cfgCopy.outDim = outDim;
  cfgCopy.featureVersion = targetFv;
  // TODO(unification): remove temporary L19 fallback once all NNB callers/tests stamp cfg.level.
  cfgCopy.level = (targetFv == NN_FEATURE_VERSION_V3 && cfg.level == 0U) ? 19U : cfg.level;
  cfgCopy.isHorizonNormalized = false;
  cfgCopy.selectBestOnVal = false;

  const bool canWarmStart = net.isLoaded()
                            && net.playMode == PlayMode::NoNextBox
                            && net.featureVersion == targetFv
                            && net.h1 == cfg.h1
                            && net.h2 == cfg.h2
                            && net.outDim == outDim;
  net = das::trainTinyDasNet(trainData, valData, rngMode, cfgCopy,
                             canWarmStart ? static_cast<const das::TinyDasNet *>(&net) : nullptr);
}

} // namespace das::nnb

#endif // DAS_TABLEBASE_NNB_NNUE_20ROW_HPP
