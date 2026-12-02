// train_nn_nnb_20row.cpp — Pure-supervised on-policy multi-task NNB NNUE distillation CLI
// (SRNNN002, outDim == 1 for Scalar V(b), outDim == 7 for Piece V(b, prev)).

#include "nnb_cli_utils.hpp"
#include "nnb_dig_teacher_20row.hpp"
#include "nnb_io_20row.hpp"
#include "nnb_nnue_20row.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

void printUsage(FILE *stream, const char *prog) {
  fprintf(stream,
          "Usage: %s --tb=NNB_TB_PATH --out=OUT_NN_PATH [options]\n"
          "  --guide-nn=PATH          Optional prior SRNNN002 NNUE for out-of-TB guidance\n"
          "  --init-nn=PATH           Optional warm-start SRNNN002 matching mode & h1/h2 "
          "(v2 auto-expands to v3 when --feature-version=3)\n"
          "  --init-scale=F           Optional W3+b3 scale for --init-nn (default 1.0)\n"
          "  --feature-version=2|3    Input feature version: 2=272 base, 3=335 dig+surface+reach "
          "(default 2, or matches --init-nn)\n"
          "  --h1=N                   Hidden layer 1 width (default 128)\n"
          "  --h2=N                   Hidden layer 2 width (default 64)\n"
          "  --games=N                Rollout games for training dataset (default 4000)\n"
          "  --max-decisions=N        Max training decisions (default 300000)\n"
          "  --val-decisions=N        Max validation decisions (default 15000)\n"
          "  --recover-frac=F         Fraction of epsilon-recovery games (default 0.25)\n"
          "  --recover-eps=F          Epsilon during recovery games (default 0.08)\n"
          "  --danger-frac=F          Fraction of danger-zone rollout games (default 0.15)\n"
          "  --danger-eps=F           Epsilon during danger-zone games (default 0.35)\n"
          "  --rollout-margin=F       Partial-OUT margin when --guide-nn is set (default 0.6)\n"
          "  --epochs=N               Training epochs (default 25)\n"
          "  --batch-size=N           Adam mini-batch size (default 256)\n"
          "  --lr=F                   Initial learning rate (default 2e-3)\n"
          "  --min-lr=F               Cosine floor learning rate (default 1e-4)\n"
          "  --weight-decay=F         L2 weight decay (default 1e-5)\n"
          "  --huber-delta=F          Huber transition delta (default 0.5)\n"
          "  --overest-weight=F       Positive Huber error multiplier >= 1.0 (default 1.0)\n"
          "  --temp=F                 Boltzmann ranking temperature (default 0.35)\n"
          "  --val-weight=F           Parent Huber weight (default 1.0)\n"
          "  --child-val-weight=F     Candidate-child Huber weight (default 1.0)\n"
          "  --rank-weight=F          Boltzmann move-ranking CE weight (default 4.0)\n"
          "  --dig-teacher=PATH       Optional frozen SRDIGT01 digout teacher dataset\n"
          "  --dig-frac=F             Gradient weight fraction for digout data in (0, 0.95] "
          "(default 0.50; requires --dig-teacher)\n"
          "  --dig-rank-source=SRC    Tier-3 ranking source: bellman|rollout (default bellman; "
          "requires --dig-teacher)\n"
          "  --dig-val-mod=N          Game-ID modulus for disjoint digout val split (default 12; "
          "0=all train, >=2=split; requires --dig-teacher)\n"
          "  --seed=U64               Base RNG seed (default 20000000)\n"
          "  --threads=N              Worker threads (default auto)\n",
          prog);
}

void printOodProbes(const das::nnb::NnbDasNet &net) {
  auto makeClean = [](int h) {
    std::array<uint16_t, das::BOARD_ROWS> rows{};
    const uint16_t mask9 = 0x3FEU; // cols 0..8 filled, col 9 open well
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      rows[static_cast<size_t>(r)] = mask9;
    }
    return rows;
  };
  auto makeHoled = [](int h, int holeCount) {
    std::array<uint16_t, das::BOARD_ROWS> rows{};
    const uint16_t mask9 = 0x3FEU;
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      rows[static_cast<size_t>(r)] = mask9;
    }
    for (int k = 0; k < holeCount && k < h - 1; ++k) {
      const int r = das::BOARD_ROWS - 1 - k;
      const int c = (k * 3) % 8;
      rows[static_cast<size_t>(r)] &= static_cast<uint16_t>(~(1U << (9 - c)));
    }
    return rows;
  };
  auto makeSpire = []() {
    std::array<uint16_t, das::BOARD_ROWS> rows{};
    for (int r = 2; r < das::BOARD_ROWS; ++r) {
      rows[static_cast<size_t>(r)] = 0x070U; // center spire H=18
    }
    return rows;
  };

  struct Probe {
    const char *name;
    std::array<uint16_t, das::BOARD_ROWS> rows;
  };
  const std::array<Probe, 6> probes = {{
      {"empty", {}},
      {"clean_H12", makeClean(12)},
      {"clean_H14", makeClean(14)},
      {"clean_H16", makeClean(16)},
      {"3hole_H12", makeHoled(12, 3)},
      {"spire_H18", makeSpire()},
  }};
  printf("OOD probes (E[V_nn]):");
  for (const auto &p : probes) {
    const double raw = net.evalExpectedRaw(p.rows.data(), net.rngMode);
    printf(" %s=%.4f", p.name, raw);
  }
  printf("\n");
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::nnb::cli;

  std::string tbPath;
  std::string guideNnPath;
  std::string initNnPath;
  std::string digTeacherPath;
  std::string outPath;
  double initScale = 1.0;
  bool hasInitScale = false;
  uint32_t featureVersion = das::nnb::NNB_FEATURE_VERSION_V2;
  bool hasFeatureVersion = false;
  double digFrac = 0.50;
  bool hasDigFrac = false;
  das::nnb::DigRankSource digRankSource = das::nnb::DigRankSource::Bellman;
  bool hasDigRankSource = false;
  int digValMod = 12;
  bool hasDigValMod = false;
  int valDecisions = 15000;

  das::nnb::NnbDistillSampleConfig20 sampleCfg{};
  das::NnTrainConfig20 trainCfg{};
  trainCfg.seed = sampleCfg.baseSeed ^ 0x517CC1B727220A95ULL;
  trainCfg.numThreads = 0;
  std::unordered_set<std::string> seenFlags;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    std::string_view val;
    if (tryPrefix(arg, "--tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--tb") || !parseNonEmptyPath(val, "--tb", tbPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--guide-nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--guide-nn")
          || !parseNonEmptyPath(val, "--guide-nn", guideNnPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--init-nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--init-nn")
          || !parseNonEmptyPath(val, "--init-nn", initNnPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--init-scale=", val)) {
      if (!markUniqueFlag(seenFlags, "--init-scale")) {
        return 1;
      }
      if (!parseStrictDouble(val, initScale) || initScale <= 0.0) {
        fprintf(stderr, "Error: invalid --init-scale\n");
        return 1;
      }
      hasInitScale = true;
      continue;
    }
    if (tryPrefix(arg, "--feature-version=", val)) {
      if (!markUniqueFlag(seenFlags, "--feature-version")) {
        return 1;
      }
      int fvInt = 0;
      if (!parseStrictInt(val, fvInt)
          || fvInt < 0
          || !das::nnb::isValidNnbFeatureVersion(static_cast<uint32_t>(fvInt))) {
        fprintf(stderr, "Error: invalid --feature-version (expected 2 or 3)\n");
        return 1;
      }
      featureVersion = static_cast<uint32_t>(fvInt);
      hasFeatureVersion = true;
      continue;
    }
    if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seenFlags, "--out") || !parseNonEmptyPath(val, "--out", outPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--h1=", val)) {
      if (!markUniqueFlag(seenFlags, "--h1")) {
        return 1;
      }
      if (!parseStrictInt(val, trainCfg.h1)
          || trainCfg.h1 <= 0
          || trainCfg.h1 > das::NN_MAX_HIDDEN_DIM) {
        fprintf(stderr, "Error: invalid --h1\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--h2=", val)) {
      if (!markUniqueFlag(seenFlags, "--h2")) {
        return 1;
      }
      if (!parseStrictInt(val, trainCfg.h2)
          || trainCfg.h2 <= 0
          || trainCfg.h2 > das::NN_MAX_HIDDEN_DIM) {
        fprintf(stderr, "Error: invalid --h2\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--games=", val)) {
      if (!markUniqueFlag(seenFlags, "--games")) {
        return 1;
      }
      if (!parseStrictInt(val, sampleCfg.numGames) || sampleCfg.numGames <= 0) {
        fprintf(stderr, "Error: invalid --games\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--max-decisions=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-decisions")) {
        return 1;
      }
      if (!parseStrictInt(val, sampleCfg.maxDecisions) || sampleCfg.maxDecisions <= 0) {
        fprintf(stderr, "Error: invalid --max-decisions\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--val-decisions=", val)) {
      if (!markUniqueFlag(seenFlags, "--val-decisions")) {
        return 1;
      }
      if (!parseStrictInt(val, valDecisions) || valDecisions < 0) {
        fprintf(stderr, "Error: invalid --val-decisions\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--recover-frac=", val)) {
      if (!markUniqueFlag(seenFlags, "--recover-frac")) {
        return 1;
      }
      if (!parseStrictDouble(val, sampleCfg.recoverFrac)
          || sampleCfg.recoverFrac < 0.0
          || sampleCfg.recoverFrac > 1.0) {
        fprintf(stderr, "Error: invalid --recover-frac\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--recover-eps=", val)) {
      if (!markUniqueFlag(seenFlags, "--recover-eps")) {
        return 1;
      }
      if (!parseStrictDouble(val, sampleCfg.recoverEps)
          || sampleCfg.recoverEps < 0.0
          || sampleCfg.recoverEps > 1.0) {
        fprintf(stderr, "Error: invalid --recover-eps\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--danger-frac=", val)) {
      if (!markUniqueFlag(seenFlags, "--danger-frac")) {
        return 1;
      }
      if (!parseStrictDouble(val, sampleCfg.dangerFrac)
          || sampleCfg.dangerFrac < 0.0
          || sampleCfg.dangerFrac > 1.0) {
        fprintf(stderr, "Error: invalid --danger-frac\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--danger-eps=", val)) {
      if (!markUniqueFlag(seenFlags, "--danger-eps")) {
        return 1;
      }
      if (!parseStrictDouble(val, sampleCfg.dangerEps)
          || sampleCfg.dangerEps < 0.0
          || sampleCfg.dangerEps > 1.0) {
        fprintf(stderr, "Error: invalid --danger-eps\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--rollout-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--rollout-margin")) {
        return 1;
      }
      if (!parseStrictDouble(val, sampleCfg.rolloutMargin) || sampleCfg.rolloutMargin < 0.0) {
        fprintf(stderr, "Error: invalid --rollout-margin\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--epochs=", val)) {
      if (!markUniqueFlag(seenFlags, "--epochs")) {
        return 1;
      }
      if (!parseStrictInt(val, trainCfg.epochs) || trainCfg.epochs <= 0) {
        fprintf(stderr, "Error: invalid --epochs\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--batch-size=", val)) {
      if (!markUniqueFlag(seenFlags, "--batch-size")) {
        return 1;
      }
      if (!parseStrictInt(val, trainCfg.batchSize) || trainCfg.batchSize <= 0) {
        fprintf(stderr, "Error: invalid --batch-size\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--lr=", val)) {
      if (!markUniqueFlag(seenFlags, "--lr")) {
        return 1;
      }
      if (!parseStrictDouble(val, trainCfg.lr) || trainCfg.lr <= 0.0) {
        fprintf(stderr, "Error: invalid --lr\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--min-lr=", val)) {
      if (!markUniqueFlag(seenFlags, "--min-lr")) {
        return 1;
      }
      if (!parseStrictDouble(val, trainCfg.minLr) || trainCfg.minLr < 0.0) {
        fprintf(stderr, "Error: invalid --min-lr\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--weight-decay=", val)) {
      if (!markUniqueFlag(seenFlags, "--weight-decay")) {
        return 1;
      }
      if (!parseStrictDouble(val, trainCfg.weightDecay) || trainCfg.weightDecay < 0.0) {
        fprintf(stderr, "Error: invalid --weight-decay\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--huber-delta=", val)) {
      if (!markUniqueFlag(seenFlags, "--huber-delta")) {
        return 1;
      }
      if (!parseStrictDouble(val, trainCfg.huberDelta) || trainCfg.huberDelta <= 0.0) {
        fprintf(stderr, "Error: invalid --huber-delta\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--overest-weight=", val)) {
      if (!markUniqueFlag(seenFlags, "--overest-weight")) {
        return 1;
      }
      if (!parseStrictDouble(val, trainCfg.overestWeight) || trainCfg.overestWeight < 1.0) {
        fprintf(stderr, "Error: invalid --overest-weight (expected >= 1.0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--temp=", val)) {
      if (!markUniqueFlag(seenFlags, "--temp")) {
        return 1;
      }
      if (!parseStrictDouble(val, trainCfg.temperature) || trainCfg.temperature <= 0.0) {
        fprintf(stderr, "Error: invalid --temp\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--val-weight=", val)) {
      if (!markUniqueFlag(seenFlags, "--val-weight")) {
        return 1;
      }
      if (!parseStrictDouble(val, trainCfg.valWeight) || trainCfg.valWeight < 0.0) {
        fprintf(stderr, "Error: invalid --val-weight\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--child-val-weight=", val)) {
      if (!markUniqueFlag(seenFlags, "--child-val-weight")) {
        return 1;
      }
      if (!parseStrictDouble(val, trainCfg.childValWeight) || trainCfg.childValWeight < 0.0) {
        fprintf(stderr, "Error: invalid --child-val-weight\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--rank-weight=", val)) {
      if (!markUniqueFlag(seenFlags, "--rank-weight")) {
        return 1;
      }
      if (!parseStrictDouble(val, trainCfg.rankWeight) || trainCfg.rankWeight < 0.0) {
        fprintf(stderr, "Error: invalid --rank-weight\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--dig-teacher=", val)) {
      if (!markUniqueFlag(seenFlags, "--dig-teacher")
          || !parseNonEmptyPath(val, "--dig-teacher", digTeacherPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--dig-frac=", val)) {
      if (!markUniqueFlag(seenFlags, "--dig-frac")) {
        return 1;
      }
      if (!parseStrictDouble(val, digFrac) || digFrac <= 0.0 || digFrac > 0.95) {
        fprintf(stderr, "Error: invalid --dig-frac (expected in (0.0, 0.95])\n");
        return 1;
      }
      hasDigFrac = true;
      continue;
    }
    if (tryPrefix(arg, "--dig-rank-source=", val)) {
      if (!markUniqueFlag(seenFlags, "--dig-rank-source")) {
        return 1;
      }
      if (val == "bellman") {
        digRankSource = das::nnb::DigRankSource::Bellman;
      } else if (val == "rollout") {
        digRankSource = das::nnb::DigRankSource::Rollout;
      } else {
        fprintf(stderr, "Error: invalid --dig-rank-source (expected bellman or rollout)\n");
        return 1;
      }
      hasDigRankSource = true;
      continue;
    }
    if (tryPrefix(arg, "--dig-val-mod=", val)) {
      if (!markUniqueFlag(seenFlags, "--dig-val-mod")) {
        return 1;
      }
      if (!parseStrictInt(val, digValMod) || digValMod < 0 || digValMod == 1) {
        fprintf(stderr, "Error: invalid --dig-val-mod (expected 0 or integer >= 2)\n");
        return 1;
      }
      hasDigValMod = true;
      continue;
    }
    if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seenFlags, "--seed")) {
        return 1;
      }
      if (!parseStrictInt(val, sampleCfg.baseSeed)) {
        fprintf(stderr, "Error: invalid --seed\n");
        return 1;
      }
      trainCfg.seed = sampleCfg.baseSeed ^ 0x517CC1B727220A95ULL;
      continue;
    }
    if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seenFlags, "--threads")) {
        return 1;
      }
      if (!parseStrictInt(val, trainCfg.numThreads) || trainCfg.numThreads < 0) {
        fprintf(stderr, "Error: invalid --threads\n");
        return 1;
      }
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return 1;
  }

  if (tbPath.empty() || outPath.empty()) {
    fprintf(stderr, "Error: --tb and --out are required\n");
    return 1;
  }
  if (hasInitScale && initNnPath.empty()) {
    fprintf(stderr, "Error: --init-scale requires --init-nn\n");
    return 1;
  }
  if ((hasDigFrac || hasDigRankSource || hasDigValMod) && digTeacherPath.empty()) {
    fprintf(stderr,
            "Error: --dig-frac, --dig-rank-source, and --dig-val-mod require --dig-teacher\n");
    return 1;
  }
  if (trainCfg.minLr > trainCfg.lr) {
    fprintf(stderr, "Error: --min-lr (%.6g) must be <= --lr (%.6g)\n", trainCfg.minLr, trainCfg.lr);
    return 1;
  }
  if (sampleCfg.recoverFrac + sampleCfg.dangerFrac > 1.0 + 1e-9) {
    fprintf(stderr, "Error: --recover-frac + --danger-frac must be <= 1.0\n");
    return 1;
  }
  if (das::detail::isSameFilePath(tbPath, outPath)
      || das::detail::isSameFilePath(guideNnPath, outPath)
      || das::detail::isSameFilePath(initNnPath, outPath)
      || das::detail::isSameFilePath(digTeacherPath, outPath)) {
    fprintf(stderr, "Error: --out must not alias --tb, --guide-nn, --init-nn, or --dig-teacher\n");
    return 1;
  }
  if (trainCfg.numThreads == 0) {
    trainCfg.numThreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }
  sampleCfg.numThreads = trainCfg.numThreads;

  std::string err;
  das::nnb::IndexedNnbTablebase tb;
  if (!tb.load(tbPath, &err)) {
    fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
    return 1;
  }
  const int outDim = static_cast<int>(tb.valuesPerBoard());
  trainCfg.gamma = tb.gamma();
  trainCfg.discountMode = tb.discountMode();
  sampleCfg.maxLinesPerGame = (tb.level() == 18) ? 130 : 100;

  das::nnb::NnbDasNet guideNet;
  if (!guideNnPath.empty()) {
    if (!guideNet.load(guideNnPath, &err)) {
      fprintf(stderr, "Error loading --guide-nn: %s\n", err.c_str());
      return 1;
    }
    if (guideNet.outDim != outDim) {
      fprintf(stderr, "Error: --guide-nn outDim (%d) != TB valuesPerBoard (%d)\n", guideNet.outDim,
              outDim);
      return 1;
    }
    if (guideNet.rngMode != tb.rngMode()) {
      fprintf(stderr, "Error: --guide-nn rng (%s) does not match --tb rng (%s)\n",
              das::rngModeName(guideNet.rngMode), das::rngModeName(tb.rngMode()));
      return 1;
    }
  }

  das::nnb::NnbDasNet net;
  if (!initNnPath.empty()) {
    if (!net.load(initNnPath, &err)) {
      fprintf(stderr, "Error loading --init-nn: %s\n", err.c_str());
      return 1;
    }
    if (net.outDim != outDim || net.h1 != trainCfg.h1 || net.h2 != trainCfg.h2) {
      fprintf(stderr, "Error: --init-nn h1/h2/outDim (%dx%dx%d) do not match (%dx%dx%d)\n", net.h1,
              net.h2, net.outDim, trainCfg.h1, trainCfg.h2, outDim);
      return 1;
    }
    if (net.rngMode != tb.rngMode()) {
      fprintf(stderr, "Error: --init-nn rng (%s) does not match --tb rng (%s)\n",
              das::rngModeName(net.rngMode), das::rngModeName(tb.rngMode()));
      return 1;
    }
    if (!hasFeatureVersion) {
      featureVersion = net.featureVersion;
    } else if (net.featureVersion == das::nnb::NNB_FEATURE_VERSION_V2
               && featureVersion == das::nnb::NNB_FEATURE_VERSION_V3) {
      net = net.expandV2ToV3();
      if (!net.isLoaded()) {
        fprintf(stderr, "Error: failed expanding --init-nn from v2 to v3\n");
        return 1;
      }
      fprintf(stderr, "[nnb-nn] Expanded --init-nn from fv=2 (272) -> fv=3 (335) zero-padded\n");
    } else if (net.featureVersion != featureVersion) {
      fprintf(stderr, "Error: --init-nn featureVersion (%u) cannot be converted to %u\n",
              net.featureVersion, featureVersion);
      return 1;
    }
    if (initScale != 1.0) {
      net = net.scaledOutputCopy(static_cast<float>(initScale));
      if (!net.isLoaded()) {
        fprintf(stderr, "Error: --init-scale=%.6g produced non-finite or invalid weights\n",
                initScale);
        return 1;
      }
    }
  }

  // Load and validate --dig-teacher upfront before running clean TB sampling so invalid files
  // or mismatched metadata fail fast.
  std::vector<das::nnb::NnbLabeledDecision20> digTrainData;
  std::vector<das::nnb::NnbLabeledDecision20> digValData;
  std::vector<uint8_t> digValTiers;
  das::nnb::DigTeacherSplitStats digStats{};
  if (!digTeacherPath.empty()) {
    das::nnb::DigTeacherDataset digDs;
    if (!das::nnb::loadDigTeacherDataset(digTeacherPath, digDs, &err)) {
      fprintf(stderr, "Error loading --dig-teacher: %s\n", err.c_str());
      return 1;
    }
    const auto &dh = digDs.header;
    if (static_cast<int>(dh.level) != tb.level()
        || static_cast<das::RngMode>(dh.rngMode) != tb.rngMode()
        || static_cast<das::DiscountMode>(dh.discountMode) != trainCfg.discountMode
        || static_cast<das::nnb::NnbMode>(dh.nnbMode) != tb.mode()
        || std::abs(dh.gamma - trainCfg.gamma) > 1e-9) {
      fprintf(stderr,
              "Error: --dig-teacher metadata (L%u %s %s %s gamma=%.4f) does not match --tb "
              "(L%d %s %s %s gamma=%.4f)\n",
              dh.level, das::nnb::nnbModeName(static_cast<das::nnb::NnbMode>(dh.nnbMode)),
              das::rngModeName(static_cast<das::RngMode>(dh.rngMode)),
              das::discountModeName(static_cast<das::DiscountMode>(dh.discountMode)), dh.gamma,
              tb.level(), das::nnb::nnbModeName(tb.mode()), das::rngModeName(tb.rngMode()),
              das::discountModeName(trainCfg.discountMode), trainCfg.gamma);
      return 1;
    }
    if (digRankSource == das::nnb::DigRankSource::Rollout && dh.rolloutCount == 0U) {
      fprintf(stderr,
              "Error: --dig-rank-source=rollout requested but --dig-teacher has rolloutCount=0\n");
      return 1;
    }
    das::nnb::splitDigTeacherToLabeled(digDs, digRankSource, static_cast<uint32_t>(digValMod),
                                       digTrainData, digValData, &digValTiers, &digStats);
    if (digTrainData.empty()) {
      fprintf(stderr, "Error: --dig-teacher produced 0 training decisions\n");
      return 1;
    }
  }

  const auto t0 = std::chrono::steady_clock::now();
  std::vector<das::nnb::NnbLabeledDecision20> trainData;
  das::nnb::NnbDistillSampleStats20 trStats{};
  das::nnb::sampleDistillDatasetNnb20(tb, guideNet.isLoaded() ? &guideNet : nullptr, sampleCfg,
                                      trainData, trStats);

  std::vector<das::nnb::NnbLabeledDecision20> valData;
  das::nnb::NnbDistillSampleStats20 valStats{};
  if (valDecisions > 0) {
    das::nnb::NnbDistillSampleConfig20 valCfg = sampleCfg;
    valCfg.maxDecisions = valDecisions;
    valCfg.numGames = std::max(200, valDecisions / 15);
    valCfg.baseSeed = sampleCfg.baseSeed ^ 0xA5A5A5A5A5A5A5A5ULL;
    das::nnb::sampleDistillDatasetNnb20(tb, guideNet.isLoaded() ? &guideNet : nullptr, valCfg,
                                        valData, valStats);
  }
  // Free indexed TB before training so RAM stays minimal.
  const double tbEmptyVal = tb.emptyBoardValue();
  const das::RngMode tbRng = tb.rngMode();
  const das::nnb::NnbMode tbMode = tb.mode();
  tb.clear();

  double cleanWeight = 1.0;
  double digWeight = 1.0;
  if (!digTrainData.empty()) {
    const size_t nClean = trainData.size();
    const size_t nDig = digTrainData.size();
    const size_t nTot = nClean + nDig;
    if (nClean > 0) {
      cleanWeight = ((1.0 - digFrac) * static_cast<double>(nTot)) / static_cast<double>(nClean);
      digWeight = (digFrac * static_cast<double>(nTot)) / static_cast<double>(nDig);
      for (auto &d : trainData) {
        d.sampleWeight = static_cast<float>(cleanWeight);
      }
    } else {
      digWeight = 1.0;
    }
    for (auto &d : digTrainData) {
      d.sampleWeight = static_cast<float>(digWeight);
    }
    trainData.reserve(nTot);
    for (auto &d : digTrainData) {
      trainData.push_back(std::move(d));
    }
    digTrainData.clear();
    digTrainData.shrink_to_fit();
  }

  const double sampleSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Sampled NNB distillation (%s, rng=%s, fv=%u, arch=%dx%dx%dx%d, E[V_tb(0)]=%.4f) in "
         "%.2fs:\n"
         "  train=%zu dec (clean=%zu w=%.3f, games=%d, parentInTb=%zu, rank=%zu, supChild=%zu, "
         "termChild=%zu, H>=12=%zu)\n"
         "  val=%zu dec (parentInTb=%zu, rank=%zu, H>=12=%zu)\n",
         das::nnb::nnbModeName(tbMode), das::rngModeName(tbRng), featureVersion,
         das::nnb::nnbInputDimForFeatureVersion(featureVersion), trainCfg.h1, trainCfg.h2, outDim,
         tbEmptyVal, sampleSec, trainData.size(), trStats.decisions, cleanWeight,
         trStats.gamesSimulated, trStats.parentInTb, trStats.withRanking,
         trStats.supervisedChildren, trStats.terminalChildren, trStats.highHeightDecisions,
         valStats.decisions, valStats.parentInTb, valStats.withRanking,
         valStats.highHeightDecisions);
  if (!digTeacherPath.empty()) {
    printf("  digTeacher (%s, digFrac=%.2f, w=%.3f): train=%zu val=%zu (T1=%zu T2=%zu T3=%zu, "
           "rolloutRanked=%zu, supChild=%zu)\n",
           das::nnb::digRankSourceName(digRankSource), digFrac, digWeight, digStats.trainCount,
           digStats.valCount, digStats.tierCounts[1], digStats.tierCounts[2],
           digStats.tierCounts[3], digStats.rolloutRankedCount, digStats.totalSupervisedChildren);
  }
  fflush(stdout);

  if (trainData.empty()) {
    fprintf(stderr, "Error: sampled 0 training decisions\n");
    return 1;
  }

  das::nnb::trainNnbDasNet(net, trainData, valData, trainCfg, outDim, tbRng, featureVersion);

  das::NnCalibrationStats20 cal{};
  const auto finalVal = das::nnb::evaluateNnbDasNet(
      net, valData, trainCfg.gamma, trainCfg.discountMode, trainCfg.numThreads, &cal);
  if (!net.save(outPath, &err)) {
    fprintf(stderr, "Error saving --out: %s\n", err.c_str());
    return 1;
  }
  const double totalSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Saved SRNNN002 (fv=%u, %dx%dx%dx%d, %zu params) -> %s in %.2fs\n", net.featureVersion,
         net.inDim, net.h1, net.h2, net.outDim, net.params.size(), outPath.c_str(), totalSec);
  printf("Final val: MAE=%.4f RMSE=%.4f top1=%.2f%% regret=%.4f\n", finalVal.valMae,
         finalVal.valRmse, finalVal.top1ExactPct, finalVal.meanRegret);
  if (cal.all.outputs > 0) {
    printf("Cal ALL  (%zu dec): bias=%+.4f MAE=%.4f overest=%.1f%% p90=%+.4f p95=%+.4f\n",
           cal.all.decisions, cal.all.meanBias, cal.all.mae, cal.all.overestPct, cal.all.p90,
           cal.all.p95);
    if (cal.clean.outputs > 0) {
      printf("Cal CLEAN(%zu dec): bias=%+.4f MAE=%.4f overest=%.1f%% p90=%+.4f p95=%+.4f\n",
             cal.clean.decisions, cal.clean.meanBias, cal.clean.mae, cal.clean.overestPct,
             cal.clean.p90, cal.clean.p95);
    }
    if (cal.messy.outputs > 0) {
      printf("Cal MESSY(%zu dec): bias=%+.4f MAE=%.4f overest=%.1f%% p90=%+.4f p95=%+.4f\n",
             cal.messy.decisions, cal.messy.meanBias, cal.messy.mae, cal.messy.overestPct,
             cal.messy.p90, cal.messy.p95);
    }
  }
  printOodProbes(net);
  if (!digValData.empty()) {
    const auto drep = das::nnb::evaluateDigTeacherSplit(
        net, digValData, digValTiers, trainCfg.gamma, trainCfg.discountMode, trainCfg.numThreads);
    printf("DigVal ALL (%zu dec, %zu ch): childMAE=%.4f RMSE=%.4f bias=%+.4f top1=%.2f%% "
           "regret=%.4f\n",
           drep.all.decisions, drep.all.children, drep.all.childMae, drep.all.childRmse,
           drep.all.childBias, drep.all.top1Pct, drep.all.meanRegret);
    for (int t = 1; t <= 3; ++t) {
      if (drep.tier[t].children > 0 || drep.tier[t].decisions > 0) {
        printf("  DigVal T%d (%zu dec, %zu ch): childMAE=%.4f bias=%+.4f top1=%.2f%% "
               "regret=%.4f\n",
               t, drep.tier[t].decisions, drep.tier[t].children, drep.tier[t].childMae,
               drep.tier[t].childBias, drep.tier[t].top1Pct, drep.tier[t].meanRegret);
      }
    }
  }
  return 0;
}
