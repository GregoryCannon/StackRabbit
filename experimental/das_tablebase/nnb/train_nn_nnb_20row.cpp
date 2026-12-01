// train_nn_nnb_20row.cpp — Pure-supervised on-policy multi-task NNB NNUE distillation CLI
// (SRNNN002, outDim == 1 for Scalar V(b), outDim == 7 for Piece V(b, prev)).

#include "nnb_cli_utils.hpp"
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
          "  --init-nn=PATH           Optional warm-start SRNNN002 matching mode & h1/h2\n"
          "  --init-scale=F           Optional W3+b3 scale for --init-nn (default 1.0)\n"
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
  std::string outPath;
  double initScale = 1.0;
  bool hasInitScale = false;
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
      || das::detail::isSameFilePath(initNnPath, outPath)) {
    fprintf(stderr, "Error: --out must not alias --tb, --guide-nn, or --init-nn\n");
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
      fprintf(stderr, "Error: --init-nn dims (%dx%dx%d) do not match (%dx%dx%d)\n", net.h1, net.h2,
              net.outDim, trainCfg.h1, trainCfg.h2, outDim);
      return 1;
    }
    if (net.rngMode != tb.rngMode()) {
      fprintf(stderr, "Error: --init-nn rng (%s) does not match --tb rng (%s)\n",
              das::rngModeName(net.rngMode), das::rngModeName(tb.rngMode()));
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

  const double sampleSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Sampled NNB distillation (%s, rng=%s, outDim=%d, E[V_tb(0)]=%.4f) in %.2fs:\n"
         "  train=%zu dec (games=%d, parentInTb=%zu, rank=%zu, supChild=%zu, termChild=%zu, "
         "H>=12=%zu)\n"
         "  val=%zu dec (parentInTb=%zu, rank=%zu, H>=12=%zu)\n",
         das::nnb::nnbModeName(tbMode), das::rngModeName(tbRng), outDim, tbEmptyVal, sampleSec,
         trStats.decisions, trStats.gamesSimulated, trStats.parentInTb, trStats.withRanking,
         trStats.supervisedChildren, trStats.terminalChildren, trStats.highHeightDecisions,
         valStats.decisions, valStats.parentInTb, valStats.withRanking,
         valStats.highHeightDecisions);
  fflush(stdout);

  if (trainData.empty()) {
    fprintf(stderr, "Error: sampled 0 training decisions\n");
    return 1;
  }

  das::nnb::trainNnbDasNet(net, trainData, valData, trainCfg, outDim, tbRng);

  das::NnCalibrationStats20 cal{};
  const auto finalVal = das::nnb::evaluateNnbDasNet(
      net, valData, trainCfg.gamma, trainCfg.discountMode, trainCfg.numThreads, &cal);
  if (!net.save(outPath, &err)) {
    fprintf(stderr, "Error saving --out: %s\n", err.c_str());
    return 1;
  }
  const double totalSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Saved SRNNN002 (%dx%dx%d, %zu params) -> %s in %.2fs\n", net.h1, net.h2, net.outDim,
         net.params.size(), outPath.c_str(), totalSec);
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
  return 0;
}
