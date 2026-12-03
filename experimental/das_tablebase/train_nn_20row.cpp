// train_nn_20row.cpp — Pure-supervised on-policy multi-task NNUE distillation CLI.
// Samples greedy + recovery + danger-zone trajectories from an SRTBV003 (7-output), SRTBV004
// (7 * K-output V_RT), or SRTBS001 (finite-horizon multi-slice V_RT -> SRNNF001) tablebase and
// trains TinyDasNet with 4-part multi-task Adam loss:
//   parent Huber + child Huber + ply-2 top-out target (0.0) + Boltzmann ranking CE.

#include "nnue_20row.hpp"
#include "rt_nn_boundary_20row.hpp"
#include "tablebase_fh_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

template <typename IntT> bool parseStrictInt(std::string_view s, IntT &out) {
  if (s.empty())
    return false;
  if constexpr (std::is_unsigned_v<IntT>) {
    if (s[0] == '-')
      return false;
  }
  IntT val = 0;
  const char *begin = s.data();
  const char *end = begin + s.size();
  const auto res = std::from_chars(begin, end, val);
  if (res.ec != std::errc() || res.ptr != end)
    return false;
  out = val;
  return true;
}

bool parseStrictDouble(std::string_view s, double &out) {
  if (s.empty())
    return false;
  std::string tmp(s);
  char *endPtr = nullptr;
  const double v = std::strtod(tmp.c_str(), &endPtr);
  if (endPtr != tmp.c_str() + tmp.size() || !std::isfinite(v))
    return false;
  out = v;
  return true;
}

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage: %s --tb=TB_PATH --out=NN_PATH [options]\n"
      "  --guide-nn=PATH          Optional prior NNUE for out-of-TB guidance (SRNNV001; or\n"
      "                           SRNNV001/SRNNF001 when --tb is SRTBS001)\n"
      "  --init-nn=PATH           Optional warm-start NNUE matching h1/h2 (SRNNV001 is "
      "auto-scaled\n"
      "                           to normalized SRNNF001 when --tb is SRTBS001)\n"
      "  --h1=N                   Hidden layer 1 width (default 128)\n"
      "  --h2=N                   Hidden layer 2 width (default 64)\n"
      "  --games=N                Rollout games for training dataset (default 4000)\n"
      "  --max-decisions=N        Max training decisions (default 300000)\n"
      "  --val-decisions=N        Max validation decisions (default 15000)\n"
      "  --recover-frac=F         Fraction of epsilon-recovery rollout games (default 0.25)\n"
      "  --recover-eps=F          Epsilon during recovery games (default 0.08)\n"
      "  --danger-frac=F          Fraction of uniform danger-zone rollout games (default 0.12)\n"
      "  --danger-eps=F           Epsilon during danger-zone games (default 0.35)\n"
      "  --rollout-margin=F       Partial-OUT margin when --guide-nn is set (default 0.6 for\n"
      "                           SRNNV001 guide, 0.09 for SRNNF001 guide)\n"
      "  --epochs=N               Training epochs (default 25)\n"
      "  --batch-size=N           Adam mini-batch size (default 256)\n"
      "  --lr=F                   Initial learning rate (default 2e-3)\n"
      "  --min-lr=F               Cosine floor learning rate (default 1e-4)\n"
      "  --weight-decay=F         L2 weight decay (default 1e-5)\n"
      "  --huber-delta=F          Huber transition delta (default 0.5 stationary, 0.08 FH)\n"
      "  --overest-weight=F       Multiplier on positive Huber error pred > target (>= 1.0,\n"
      "                           default 1.0 = symmetric; > 1.0 trains pessimistic LCB boundary)\n"
      "  --temp=F                 Boltzmann ranking temperature (default 0.35 stationary, 0.05 "
      "FH)\n"
      "  --val-weight=F           Parent (7 or 7*K)-output Huber weight (default 1.0 stationary,\n"
      "                           44.0 FH to preserve stationary Huber-vs-rank gradient ratio)\n"
      "  --child-val-weight=F     Candidate-child Huber weight (default 1.0 stationary, 44.0 FH)\n"
      "  --rank-weight=F          Boltzmann move-ranking CE weight (default 4.0)\n"
      "  --endgame-start=N        (SRTBS001 only) Line count kept at 100%% rate (default 215)\n"
      "  --midgame-stride=N       (SRTBS001 only) Keep 1 of N non-danger midgame steps (default "
      "4)\n"
      "  --stat-tb=PATH           (SRTBS001 only) Optional SRTBV004 for exact statEmptyVal\n"
      "                           (auto-inherited from --prefix-tb when omitted)\n"
      "  --prefix-tb=PATH         (SRTBS001 only) Optional stationary SRTBV004 warm-up prefix so\n"
      "                           compact specialists train from realistic entry stacks\n"
      "  --prefix-nn=PATH         (--prefix-tb only) Optional stationary SRNNV001 for prefix\n"
      "  --prefix-lines=N         (--prefix-tb only) Warm-up lines before FH window (default 20)\n"
      "  --prefix-margin=F        (--prefix-nn only) Partial-OUT margin in warm-up (default "
      "0.10)\n"
      "  --prefix-empty-frac=F    (--prefix-tb only) Empty-start fraction in [0, 1) (default "
      "0.05)\n"
      "  --seed=U64               Base RNG seed (default 20000000)\n"
      "  --threads=N              Worker threads (default auto)\n",
      prog);
}

} // namespace

int main(int argc, char **argv) {
  std::string tbPath;
  std::string guideNnPath;
  std::string initNnPath;
  std::string statTbPath;
  std::string prefixTbPath;
  std::string prefixNnPath;
  std::string outPath;
  int valDecisions = 15000;
  bool hasRolloutMargin = false;
  bool hasHuberDelta = false;
  bool hasTemp = false;
  bool hasValWeight = false;
  bool hasChildValWeight = false;
  bool hasFhOnlyFlag = false;
  bool hasPrefixOptFlag = false;
  bool hasPrefixMargin = false;

  das::FhDistillSampleConfig20 fhSampleCfg{};
  das::DistillSampleConfig20 &sampleCfg = fhSampleCfg.base;
  das::NnTrainConfig20 trainCfg{};
  trainCfg.seed = sampleCfg.baseSeed ^ 0x517CC1B727220A95ULL;
  trainCfg.numThreads = 0;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    auto tryPrefix = [&](std::string_view p, std::string_view &v) -> bool {
      if (arg.size() >= p.size() && arg.substr(0, p.size()) == p) {
        v = arg.substr(p.size());
        return true;
      }
      return false;
    };

    std::string_view val;
    if (tryPrefix("--tb=", val)) {
      if (val.empty()) {
        fprintf(stderr, "Error: empty --tb path\n");
        return 1;
      }
      tbPath = std::string(val);
      continue;
    }
    if (tryPrefix("--guide-nn=", val)) {
      if (val.empty()) {
        fprintf(stderr, "Error: empty --guide-nn path\n");
        return 1;
      }
      guideNnPath = std::string(val);
      continue;
    }
    if (tryPrefix("--init-nn=", val)) {
      if (val.empty()) {
        fprintf(stderr, "Error: empty --init-nn path\n");
        return 1;
      }
      initNnPath = std::string(val);
      continue;
    }
    if (tryPrefix("--out=", val)) {
      if (val.empty()) {
        fprintf(stderr, "Error: empty --out path\n");
        return 1;
      }
      outPath = std::string(val);
      continue;
    }
    if (tryPrefix("--h1=", val)) {
      if (!parseStrictInt(val, trainCfg.h1)
          || trainCfg.h1 <= 0
          || trainCfg.h1 > das::NN_MAX_HIDDEN_DIM) {
        fprintf(stderr, "Error: invalid --h1\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--h2=", val)) {
      if (!parseStrictInt(val, trainCfg.h2)
          || trainCfg.h2 <= 0
          || trainCfg.h2 > das::NN_MAX_HIDDEN_DIM) {
        fprintf(stderr, "Error: invalid --h2\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--games=", val)) {
      if (!parseStrictInt(val, sampleCfg.numGames) || sampleCfg.numGames <= 0) {
        fprintf(stderr, "Error: invalid --games\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--max-decisions=", val)) {
      if (!parseStrictInt(val, sampleCfg.maxDecisions) || sampleCfg.maxDecisions <= 0) {
        fprintf(stderr, "Error: invalid --max-decisions\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--val-decisions=", val)) {
      if (!parseStrictInt(val, valDecisions) || valDecisions < 0) {
        fprintf(stderr, "Error: invalid --val-decisions\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--recover-frac=", val)) {
      if (!parseStrictDouble(val, sampleCfg.recoverFrac)
          || sampleCfg.recoverFrac < 0.0
          || sampleCfg.recoverFrac > 1.0) {
        fprintf(stderr, "Error: invalid --recover-frac\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--recover-eps=", val)) {
      if (!parseStrictDouble(val, sampleCfg.recoverEpsilon)
          || sampleCfg.recoverEpsilon < 0.0
          || sampleCfg.recoverEpsilon > 1.0) {
        fprintf(stderr, "Error: invalid --recover-eps\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--danger-frac=", val)) {
      if (!parseStrictDouble(val, sampleCfg.dangerFrac)
          || sampleCfg.dangerFrac < 0.0
          || sampleCfg.dangerFrac > 1.0) {
        fprintf(stderr, "Error: invalid --danger-frac\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--danger-eps=", val)) {
      if (!parseStrictDouble(val, sampleCfg.dangerEpsilon)
          || sampleCfg.dangerEpsilon < 0.0
          || sampleCfg.dangerEpsilon > 1.0) {
        fprintf(stderr, "Error: invalid --danger-eps\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--rollout-margin=", val)) {
      if (!parseStrictDouble(val, sampleCfg.rolloutMargin) || sampleCfg.rolloutMargin < 0.0) {
        fprintf(stderr, "Error: invalid --rollout-margin\n");
        return 1;
      }
      hasRolloutMargin = true;
      continue;
    }
    if (tryPrefix("--epochs=", val)) {
      if (!parseStrictInt(val, trainCfg.epochs) || trainCfg.epochs <= 0) {
        fprintf(stderr, "Error: invalid --epochs\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--batch-size=", val)) {
      if (!parseStrictInt(val, trainCfg.batchSize) || trainCfg.batchSize <= 0) {
        fprintf(stderr, "Error: invalid --batch-size\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--lr=", val)) {
      if (!parseStrictDouble(val, trainCfg.lr) || trainCfg.lr <= 0.0) {
        fprintf(stderr, "Error: invalid --lr\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--min-lr=", val)) {
      if (!parseStrictDouble(val, trainCfg.minLr) || trainCfg.minLr < 0.0) {
        fprintf(stderr, "Error: invalid --min-lr\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--weight-decay=", val)) {
      if (!parseStrictDouble(val, trainCfg.weightDecay) || trainCfg.weightDecay < 0.0) {
        fprintf(stderr, "Error: invalid --weight-decay\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--huber-delta=", val)) {
      if (!parseStrictDouble(val, trainCfg.huberDelta) || trainCfg.huberDelta <= 0.0) {
        fprintf(stderr, "Error: invalid --huber-delta\n");
        return 1;
      }
      hasHuberDelta = true;
      continue;
    }
    if (tryPrefix("--overest-weight=", val)) {
      if (!parseStrictDouble(val, trainCfg.overestWeight) || trainCfg.overestWeight < 1.0) {
        fprintf(stderr, "Error: invalid --overest-weight (expected finite value >= 1.0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--temp=", val)) {
      if (!parseStrictDouble(val, trainCfg.temperature) || trainCfg.temperature <= 0.0) {
        fprintf(stderr, "Error: invalid --temp\n");
        return 1;
      }
      hasTemp = true;
      continue;
    }
    if (tryPrefix("--endgame-start=", val)) {
      if (!parseStrictInt(val, fhSampleCfg.endgameStartLine) || fhSampleCfg.endgameStartLine < 0) {
        fprintf(stderr, "Error: invalid --endgame-start (expected integer >= 0)\n");
        return 1;
      }
      hasFhOnlyFlag = true;
      continue;
    }
    if (tryPrefix("--midgame-stride=", val)) {
      if (!parseStrictInt(val, fhSampleCfg.midgameKeepStride)
          || fhSampleCfg.midgameKeepStride < 1) {
        fprintf(stderr, "Error: invalid --midgame-stride (expected integer >= 1)\n");
        return 1;
      }
      hasFhOnlyFlag = true;
      continue;
    }
    if (tryPrefix("--stat-tb=", val)) {
      if (val.empty()) {
        fprintf(stderr, "Error: empty --stat-tb path\n");
        return 1;
      }
      statTbPath = std::string(val);
      hasFhOnlyFlag = true;
      continue;
    }
    if (tryPrefix("--prefix-tb=", val)) {
      if (val.empty()) {
        fprintf(stderr, "Error: empty --prefix-tb path\n");
        return 1;
      }
      prefixTbPath = std::string(val);
      hasFhOnlyFlag = true;
      continue;
    }
    if (tryPrefix("--prefix-nn=", val)) {
      if (val.empty()) {
        fprintf(stderr, "Error: empty --prefix-nn path\n");
        return 1;
      }
      prefixNnPath = std::string(val);
      hasFhOnlyFlag = true;
      hasPrefixOptFlag = true;
      continue;
    }
    if (tryPrefix("--prefix-lines=", val)) {
      if (!parseStrictInt(val, fhSampleCfg.prefix.prefixLines)
          || fhSampleCfg.prefix.prefixLines < 1) {
        fprintf(stderr, "Error: invalid --prefix-lines (expected integer >= 1)\n");
        return 1;
      }
      hasFhOnlyFlag = true;
      hasPrefixOptFlag = true;
      continue;
    }
    if (tryPrefix("--prefix-margin=", val)) {
      if (!parseStrictDouble(val, fhSampleCfg.prefix.outMargin)
          || fhSampleCfg.prefix.outMargin < 0.0) {
        fprintf(stderr, "Error: invalid --prefix-margin (expected finite value >= 0.0)\n");
        return 1;
      }
      hasFhOnlyFlag = true;
      hasPrefixOptFlag = true;
      hasPrefixMargin = true;
      continue;
    }
    if (tryPrefix("--prefix-empty-frac=", val)) {
      if (!parseStrictDouble(val, fhSampleCfg.prefix.emptyStartFrac)
          || fhSampleCfg.prefix.emptyStartFrac < 0.0
          || fhSampleCfg.prefix.emptyStartFrac >= 1.0) {
        fprintf(stderr, "Error: invalid --prefix-empty-frac (expected finite value in [0, 1))\n");
        return 1;
      }
      hasFhOnlyFlag = true;
      hasPrefixOptFlag = true;
      continue;
    }
    if (tryPrefix("--val-weight=", val)) {
      if (!parseStrictDouble(val, trainCfg.valWeight) || trainCfg.valWeight < 0.0) {
        fprintf(stderr, "Error: invalid --val-weight\n");
        return 1;
      }
      hasValWeight = true;
      continue;
    }
    if (tryPrefix("--child-val-weight=", val)) {
      if (!parseStrictDouble(val, trainCfg.childValWeight) || trainCfg.childValWeight < 0.0) {
        fprintf(stderr, "Error: invalid --child-val-weight\n");
        return 1;
      }
      hasChildValWeight = true;
      continue;
    }
    if (tryPrefix("--rank-weight=", val)) {
      if (!parseStrictDouble(val, trainCfg.rankWeight) || trainCfg.rankWeight < 0.0) {
        fprintf(stderr, "Error: invalid --rank-weight\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix("--seed=", val)) {
      if (!parseStrictInt(val, sampleCfg.baseSeed)) {
        fprintf(stderr, "Error: invalid --seed\n");
        return 1;
      }
      trainCfg.seed = sampleCfg.baseSeed ^ 0x517CC1B727220A95ULL;
      continue;
    }
    if (tryPrefix("--threads=", val)) {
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
  if (hasRolloutMargin && guideNnPath.empty()) {
    fprintf(stderr, "Error: --rollout-margin requires --guide-nn\n");
    return 1;
  }
  if (hasPrefixOptFlag && prefixTbPath.empty()) {
    fprintf(stderr, "Error: --prefix-nn/--prefix-lines/--prefix-margin/--prefix-empty-frac "
                    "require --prefix-tb\n");
    return 1;
  }
  if (hasPrefixMargin && prefixNnPath.empty()) {
    fprintf(stderr, "Error: --prefix-margin requires --prefix-nn\n");
    return 1;
  }
  if (trainCfg.minLr > trainCfg.lr) {
    fprintf(stderr, "Error: --min-lr (%.3e) must be <= --lr (%.3e)\n", trainCfg.minLr, trainCfg.lr);
    return 1;
  }
  if (das::detail::isSameFilePath(tbPath, outPath)
      || das::detail::isSameFilePath(guideNnPath, outPath)
      || das::detail::isSameFilePath(initNnPath, outPath)
      || das::detail::isSameFilePath(statTbPath, outPath)
      || das::detail::isSameFilePath(prefixTbPath, outPath)
      || das::detail::isSameFilePath(prefixNnPath, outPath)) {
    fprintf(stderr, "Error: --out must not alias --tb, --guide-nn, --init-nn, --stat-tb, "
                    "--prefix-tb, or --prefix-nn\n");
    return 1;
  }
  if (sampleCfg.recoverFrac + sampleCfg.dangerFrac > 1.0 + 1e-9) {
    fprintf(stderr, "Error: --recover-frac + --danger-frac (%.3f) must be <= 1.0\n",
            sampleCfg.recoverFrac + sampleCfg.dangerFrac);
    return 1;
  }
  if (trainCfg.numThreads == 0) {
    trainCfg.numThreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }
  sampleCfg.numThreads = trainCfg.numThreads;

  const auto tStart = std::chrono::steady_clock::now();
  std::string err;
  const std::string tbMagic = das::peekFileMagic(tbPath);
  const bool isRtTb = (tbMagic == std::string(das::TABLEBASE_V4_MAGIC, 8));
  const bool isFhTb = (tbMagic == std::string(das::TABLEBASE_FH_MAGIC, 8));
  if (hasFhOnlyFlag && !isFhTb) {
    fprintf(stderr, "Error: --endgame-start/--midgame-stride/--stat-tb/--prefix-* require an "
                    "SRTBS001 --tb\n");
    return 1;
  }
  if (isFhTb) {
    if (!hasHuberDelta) {
      trainCfg.huberDelta = 0.08;
    }
    if (!hasTemp) {
      trainCfg.temperature = 0.05;
    }
    // Targets are normalized by S ~= E[V_stat(0)] (~6.64), so Huber gradients shrink by 1/S while
    // ranking CE gradients (1/T) grow by S; scaling Huber weights by S^2 (~44) preserves the
    // exact stationary calibration-vs-ranking gradient balance.
    if (!hasValWeight) {
      trainCfg.valWeight = 44.0;
    }
    if (!hasChildValWeight) {
      trainCfg.childValWeight = 44.0;
    }
    trainCfg.isHorizonNormalized = true;
  }

  das::IndexedDasTablebase tb;
  das::IndexedDasRtTablebase rtTb;
  das::IndexedFhDasTablebase fhTb;
  das::MappedFhDasTablebase stagedFhTb;
  das::MappedDasRtTablebase stagedPrefixTb;
  das::IndexedDasRtTablebase prefixTb;
  das::TinyDasNet prefixNn;
  das::RngMode rngMode = das::RngMode::Nes;
  int tbDasBuckets = 1;

  if (isFhTb) {
    if (!stagedFhTb.open(tbPath, &err, /*verifyKeys=*/false)) {
      fprintf(stderr, "Error loading SRTBS001 --tb: %s\n", err.c_str());
      return 1;
    }
    if (stagedFhTb.levelBand() != 19) {
      fprintf(stderr,
              "Error: SRTBS001 distillation currently supports zero-continuation L19 killscreen "
              "tablebases only (got levelBand=%d)\n",
              stagedFhTb.levelBand());
      return 1;
    }
    rngMode = stagedFhTb.rngMode();
    tbDasBuckets = stagedFhTb.numDasBuckets();
    trainCfg.outDim = das::NUM_PIECES * tbDasBuckets;
  } else if (isRtTb) {
    if (!rtTb.open(tbPath, &err)) {
      fprintf(stderr, "Error loading SRTBV004 --tb: %s\n", err.c_str());
      return 1;
    }
    rngMode = rtTb.rngMode();
    tbDasBuckets = rtTb.numDasBuckets();
    trainCfg.gamma = rtTb.gamma();
    trainCfg.discountMode = rtTb.discountMode();
    trainCfg.outDim = das::NUM_PIECES * tbDasBuckets;
    printf("Indexed V_RT TB %s (%llu boards, L%d, K=%d [%d outputs], rt=%uf, rng=%s, "
           "gamma=%.5f [%s], E[V(0,full)]=%.5f)\n",
           tbPath.c_str(), static_cast<unsigned long long>(rtTb.size()), rtTb.level(), tbDasBuckets,
           trainCfg.outDim, rtTb.header().reactionTimeFrames, das::rngModeName(rngMode),
           rtTb.gamma(), das::discountModeName(rtTb.discountMode()), rtTb.emptyBoardValue());
  } else {
    if (!tb.open(tbPath, &err)) {
      fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
      return 1;
    }
    rngMode = tb.rngMode();
    trainCfg.gamma = tb.gamma();
    trainCfg.discountMode = tb.discountMode();
    trainCfg.outDim = das::NUM_PIECES;
    printf("Indexed TB %s (%llu boards, L%d, rng=%s, gamma=%.5f [%s], E[V(0)]=%.5f)\n",
           tbPath.c_str(), static_cast<unsigned long long>(tb.size()), tb.level(),
           das::rngModeName(rngMode), tb.gamma(), das::discountModeName(tb.discountMode()),
           tb.emptyBoardValue());
  }

  double statEmptyVal = 0.0;
  if (!statTbPath.empty()) {
    das::MappedDasRtTablebase statMapped;
    if (!statMapped.open(statTbPath, &err, /*verifyRecords=*/false)) {
      fprintf(stderr, "Error loading SRTBV004 --stat-tb: %s\n", err.c_str());
      return 1;
    }
    if (statMapped.level() != stagedFhTb.levelBand()
        || statMapped.rngMode() != rngMode
        || statMapped.numDasBuckets() != tbDasBuckets) {
      fprintf(stderr, "Error: --stat-tb L%d/%s/K=%d does not match --tb L%d/%s/K=%d\n",
              statMapped.level(), das::rngModeName(statMapped.rngMode()),
              statMapped.numDasBuckets(), stagedFhTb.levelBand(), das::rngModeName(rngMode),
              tbDasBuckets);
      return 1;
    }
    statEmptyVal = statMapped.emptyBoardValue();
    statMapped.close();
    if (!(statEmptyVal > 0.0) || !std::isfinite(statEmptyVal)) {
      fprintf(stderr, "Error: --stat-tb has invalid emptyBoardValue (%.5f)\n", statEmptyVal);
      return 1;
    }
    fhSampleCfg.guideStatEmptyVal = statEmptyVal;
    printf("Loaded stationary scale from --stat-tb %s (E[V_stat(0,full)]=%.5f)\n",
           statTbPath.c_str(), statEmptyVal);
  }

  if (!prefixTbPath.empty()) {
    if (!stagedPrefixTb.open(prefixTbPath, &err, /*verifyRecords=*/false)) {
      fprintf(stderr, "Error loading SRTBV004 --prefix-tb: %s\n", err.c_str());
      return 1;
    }
    if (!prefixNnPath.empty()) {
      if (!prefixNn.load(prefixNnPath, &err)) {
        fprintf(stderr, "Error loading --prefix-nn: %s\n", err.c_str());
        return 1;
      }
    }
    if (!das::detail::validateFhPrefixInputs(stagedFhTb, &stagedPrefixTb,
                                             prefixNn.isLoaded() ? &prefixNn : nullptr,
                                             fhSampleCfg.prefix, &err)) {
      fprintf(stderr, "Error validating --prefix-tb/--prefix-nn: %s\n", err.c_str());
      return 1;
    }
    if (!(statEmptyVal > 0.0)) {
      statEmptyVal = stagedPrefixTb.emptyBoardValue();
      fhSampleCfg.guideStatEmptyVal = statEmptyVal;
    }
    if (prefixNn.isLoaded()) {
      printf("Loaded prefix NNUE %s (%dx%d, out=%d, SRNNV001, prefixMargin=%.3f)\n",
             prefixNnPath.c_str(), prefixNn.h1, prefixNn.h2, prefixNn.outDim,
             fhSampleCfg.prefix.outMargin);
    }
  }

  das::TinyDasNet guideNn;
  if (!guideNnPath.empty()) {
    if (!guideNn.load(guideNnPath, &err)) {
      fprintf(stderr, "Error loading --guide-nn: %s\n", err.c_str());
      return 1;
    }
    if (!isFhTb && guideNn.isHorizonNormalized) {
      fprintf(stderr, "Error: --guide-nn is an SRNNF001 finite-horizon net (requires SRTBS001 "
                      "--tb)\n");
      return 1;
    }
    if (guideNn.rngMode != rngMode) {
      fprintf(stderr, "Error: --guide-nn rng (%s) does not match --tb (%s)\n",
              das::rngModeName(guideNn.rngMode), das::rngModeName(rngMode));
      return 1;
    }
    if (isRtTb || isFhTb) {
      if (!das::nnSupportsDasBuckets(guideNn, tbDasBuckets)) {
        fprintf(stderr, "Error: --guide-nn outDim (%d) is incompatible with %d DAS buckets\n",
                guideNn.outDim, tbDasBuckets);
        return 1;
      }
    } else if (guideNn.outDim != das::NUM_PIECES) {
      fprintf(stderr, "Error: --guide-nn outDim (%d) must be %d for SRTBV003 --tb\n",
              guideNn.outDim, das::NUM_PIECES);
      return 1;
    }
    if (guideNn.isHorizonNormalized && !hasRolloutMargin) {
      sampleCfg.rolloutMargin = 0.09;
    }
    printf("Loaded guide NNUE %s (%dx%d, out=%d, %s, rolloutMargin=%.3f)\n", guideNnPath.c_str(),
           guideNn.h1, guideNn.h2, guideNn.outDim,
           guideNn.isHorizonNormalized ? "SRNNF001" : "SRNNV001", sampleCfg.rolloutMargin);
  }
  das::TinyDasNet initNn;
  if (!initNnPath.empty()) {
    if (!initNn.load(initNnPath, &err)) {
      fprintf(stderr, "Error loading --init-nn: %s\n", err.c_str());
      return 1;
    }
    if (!isFhTb && initNn.isHorizonNormalized) {
      fprintf(stderr, "Error: --init-nn is an SRNNF001 finite-horizon net (requires SRTBS001 "
                      "--tb)\n");
      return 1;
    }
    if (initNn.h1 != trainCfg.h1 || initNn.h2 != trainCfg.h2) {
      fprintf(stderr, "Error: --init-nn shape (%dx%d) does not match --h1=%d --h2=%d\n", initNn.h1,
              initNn.h2, trainCfg.h1, trainCfg.h2);
      return 1;
    }
    if (initNn.rngMode != rngMode) {
      fprintf(stderr, "Error: --init-nn rng (%s) does not match --tb (%s)\n",
              das::rngModeName(initNn.rngMode), das::rngModeName(rngMode));
      return 1;
    }
    if (initNn.outDim != trainCfg.outDim && initNn.outDim != das::NUM_PIECES) {
      fprintf(stderr, "Error: --init-nn outDim (%d) is incompatible with target outDim (%d)\n",
              initNn.outDim, trainCfg.outDim);
      return 1;
    }
    if (isFhTb && !initNn.isHorizonNormalized) {
      double scaleDenom = statEmptyVal;
      if (!(scaleDenom > 0.0)) {
        scaleDenom = das::evalNnEmptyBoardExpectedRt(initNn, tbDasBuckets, rngMode);
      }
      if (!(scaleDenom > 0.0) || !std::isfinite(scaleDenom)) {
        fprintf(stderr, "Error: could not determine positive stationary empty scale for "
                        "--init-nn (pass --stat-tb)\n");
        return 1;
      }
      initNn = initNn.scaledOutputCopy(static_cast<float>(1.0 / scaleDenom),
                                       /*horizonNormalized=*/true);
      printf("Loaded warm-start NNUE %s (%dx%d, out=%d, scaled SRNNV001 output by 1/%.5f -> "
             "SRNNF001)\n",
             initNnPath.c_str(), initNn.h1, initNn.h2, initNn.outDim, scaleDenom);
    } else {
      printf("Loaded warm-start NNUE %s (%dx%d, out=%d, %s)\n", initNnPath.c_str(), initNn.h1,
             initNn.h2, initNn.outDim, initNn.isHorizonNormalized ? "SRNNF001" : "SRNNV001");
    }
  }

  if (isFhTb) {
    if (stagedPrefixTb.isLoaded()) {
      if (!das::detail::indexAndReleaseMappedPrefixTb(stagedPrefixTb, prefixTb, &err)) {
        fprintf(stderr, "Error indexing SRTBV004 --prefix-tb: %s\n", err.c_str());
        return 1;
      }
      printf("Indexed prefix V_RT TB %s (%llu boards, L%d, K=%d, E[V_stat(0)]=%.5f, "
             "prefixLines=%d, emptyFrac=%.2f)\n",
             prefixTbPath.c_str(), static_cast<unsigned long long>(prefixTb.size()),
             prefixTb.level(), prefixTb.numDasBuckets(), prefixTb.emptyBoardValue(),
             fhSampleCfg.prefix.prefixLines, fhSampleCfg.prefix.emptyStartFrac);
    }
    if (!fhTb.buildFromMapped(std::move(stagedFhTb), &err)) {
      fprintf(stderr, "Error indexing SRTBS001 --tb: %s\n", err.c_str());
      return 1;
    }
    printf("Indexed FH V_RT TB %s (%llu boards, L%d [%d..%d/%d slices, term=%d], K=%d [%d "
           "outputs], rt=%uf, rng=%s, E[V(0,%d)]=%.1f, E[V(0,%d)]=%.1f)\n",
           tbPath.c_str(), static_cast<unsigned long long>(fhTb.size()), fhTb.levelBand(),
           fhTb.minLines(), fhTb.maxLines(), fhTb.numSlices(), fhTb.terminalLines(), tbDasBuckets,
           trainCfg.outDim, fhTb.header().reactionTimeFrames, das::rngModeName(rngMode),
           fhTb.minLines(), fhTb.emptyBoardValueAt(fhTb.minLines()), fhTb.maxLines(),
           fhTb.emptyBoardValueAt(fhTb.maxLines()));
  }

  printf(
      "Sampling on-policy distillation dataset (games=%d, maxDec=%d, valDec=%d, threads=%d)...\n",
      sampleCfg.numGames, sampleCfg.maxDecisions, valDecisions, sampleCfg.numThreads);
  fflush(stdout);

  const auto tSamp = std::chrono::steady_clock::now();
  das::DistillDataset20 trainDs;
  das::DistillDataset20 valDs;
  if (isFhTb) {
    const das::DasRtMoveTables tables(das::moveConfigFromHeaderFh(fhTb.header()));
    das::FhDistillSampleConfig20 valFhCfg = fhSampleCfg;
    if (valDecisions > 0) {
      // Account for endgameStartLine, midgameKeepStride, and ~1.5-line prefix overshoot so
      // compact or strided FH windows schedule enough validation games to hit --val-decisions.
      const int egLo =
          std::clamp(fhSampleCfg.endgameStartLine, fhTb.minLines(), fhTb.maxLines() + 1);
      const int egLines = std::max(0, fhTb.maxLines() - egLo + 1);
      const int midLines = std::max(0, egLo - fhTb.minLines());
      const double effLines =
          std::max(1.0, static_cast<double>(egLines)
                            + static_cast<double>(midLines)
                                  / static_cast<double>(std::max(1, fhSampleCfg.midgameKeepStride))
                            - (prefixTb.isLoaded() ? 1.5 : 0.0));
      const int estDecPerGame = std::clamp(static_cast<int>(std::lround(effLines * 1.4)), 3, 25);
      valFhCfg.base.numGames =
          std::min(sampleCfg.numGames, std::max(100, valDecisions / estDecPerGame + 150));
      valFhCfg.base.maxDecisions = valDecisions;
      valFhCfg.base.baseSeed = sampleCfg.baseSeed + 5000000ULL;
    }
    das::sampleTrainAndValDistillFhRt20(fhTb, tables, guideNn.isLoaded() ? &guideNn : nullptr,
                                        fhSampleCfg, (valDecisions > 0) ? &valFhCfg : nullptr,
                                        trainDs, valDs, prefixTb.isLoaded() ? &prefixTb : nullptr,
                                        prefixNn.isLoaded() ? &prefixNn : nullptr,
                                        [&]() { prefixTb.clear(); });
    fhTb.clear();
    prefixTb.clear();
  } else if (isRtTb) {
    const das::DasRtMoveTables tables(das::moveConfigFromHeaderV4(rtTb.header()));
    trainDs = das::sampleDistillDatasetRt20(rtTb, tables, guideNn.isLoaded() ? &guideNn : nullptr,
                                            sampleCfg);
    if (valDecisions > 0) {
      das::DistillSampleConfig20 valCfg = sampleCfg;
      valCfg.numGames = std::max(200, sampleCfg.numGames / 8);
      valCfg.maxDecisions = valDecisions;
      valCfg.baseSeed = sampleCfg.baseSeed + 5000000ULL;
      valDs = das::sampleDistillDatasetRt20(rtTb, tables, guideNn.isLoaded() ? &guideNn : nullptr,
                                            valCfg);
    }
    rtTb.clear();
  } else {
    trainDs = das::sampleDistillDataset20(tb, guideNn.isLoaded() ? &guideNn : nullptr, sampleCfg);
    if (valDecisions > 0) {
      das::DistillSampleConfig20 valCfg = sampleCfg;
      valCfg.numGames = std::max(200, sampleCfg.numGames / 8);
      valCfg.maxDecisions = valDecisions;
      valCfg.baseSeed = sampleCfg.baseSeed + 5000000ULL;
      valDs = das::sampleDistillDataset20(tb, guideNn.isLoaded() ? &guideNn : nullptr, valCfg);
    }
    tb.clear();
  }
  const double sampSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tSamp).count();
  printf("Sampled train=%zu (steps=%llu skipped=%llu) | val=%zu in %.2fs\n",
         trainDs.decisions.size(), static_cast<unsigned long long>(trainDs.totalSteps),
         static_cast<unsigned long long>(trainDs.skippedIncomplete), valDs.decisions.size(),
         sampSec);
  if (isFhTb && !trainDs.decisions.empty()) {
    size_t trEndgame = 0, vaEndgame = 0;
    for (const auto &d : trainDs.decisions) {
      if (d.lineCount >= fhSampleCfg.endgameStartLine) {
        trEndgame++;
      }
    }
    for (const auto &d : valDs.decisions) {
      if (d.lineCount >= fhSampleCfg.endgameStartLine) {
        vaEndgame++;
      }
    }
    printf("  FH split (L>=%d): train=%zu/%zu (%.1f%%) | val=%zu/%zu (%.1f%%)\n",
           fhSampleCfg.endgameStartLine, trEndgame, trainDs.decisions.size(),
           100.0 * static_cast<double>(trEndgame) / static_cast<double>(trainDs.decisions.size()),
           vaEndgame, valDs.decisions.size(),
           valDs.decisions.empty() ? 0.0
                                   : (100.0
                                      * static_cast<double>(vaEndgame)
                                      / static_cast<double>(valDs.decisions.size())));
  }
  fflush(stdout);

  const size_t nParams =
      das::TinyDasNet::totalParams(das::nnInputDimForFeatureVersion(trainCfg.featureVersion),
                                   trainCfg.h1, trainCfg.h2, trainCfg.outDim);
  printf("Training TinyDasNet (%dx%d -> %d, %s, %zu params, %.1f KB, epochs=%d, bs=%d, lr=%.1e, "
         "T=%.3f, delta=%.3f, overW=%.2f, vw=%.1f, cvw=%.1f, rw=%.1f)...\n",
         trainCfg.h1, trainCfg.h2, trainCfg.outDim,
         trainCfg.isHorizonNormalized ? "SRNNF001" : "SRNNV001", nParams,
         static_cast<double>(nParams * sizeof(float)) / 1024.0, trainCfg.epochs, trainCfg.batchSize,
         trainCfg.lr, trainCfg.temperature, trainCfg.huberDelta, trainCfg.overestWeight,
         trainCfg.valWeight, trainCfg.childValWeight, trainCfg.rankWeight);
  fflush(stdout);

  das::TinyDasNet trained = das::trainTinyDasNet(trainDs.decisions, valDs.decisions, rngMode,
                                                 trainCfg, initNn.isLoaded() ? &initNn : nullptr);

  if (!trained.save(outPath, &err)) {
    fprintf(stderr, "Error saving %s: %s\n", outPath.c_str(), err.c_str());
    return 1;
  }

  const double totalSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
  const bool isAsym = (trainCfg.overestWeight > 1.0);
  if (isFhTb && !valDs.decisions.empty()) {
    const das::NnSplitEvalMetrics20 splitVal = das::evaluateNnSplitOnDecisions20(
        trained, valDs.decisions, trainCfg.gamma, fhSampleCfg.endgameStartLine, trainCfg.numThreads,
        trainCfg.discountMode, trainCfg.overestWeight);
    printf("DONE train_nn_20row -> %s\n", outPath.c_str());
    if (isAsym) {
      printf("  Final val: MAE=%.4f | asymMAE=%.4f | top1=%.2f%% | regret=%.4f | total=%.2fs\n",
             splitVal.overall.valMae, splitVal.overall.valAsymMae, splitVal.overall.top1ExactPct,
             splitVal.overall.meanRegret, totalSec);
    } else {
      printf("  Final val: MAE=%.4f | top1=%.2f%% | regret=%.4f | total=%.2fs\n",
             splitVal.overall.valMae, splitVal.overall.top1ExactPct, splitVal.overall.meanRegret,
             totalSec);
    }
    if (splitVal.midCount > 0) {
      if (isAsym) {
        printf(
            "  Midgame val (L<%d, n=%zu):  MAE=%.4f | asymMAE=%.4f | top1=%.2f%% | regret=%.4f\n",
            fhSampleCfg.endgameStartLine, splitVal.midCount, splitVal.midgame.valMae,
            splitVal.midgame.valAsymMae, splitVal.midgame.top1ExactPct,
            splitVal.midgame.meanRegret);
      } else {
        printf("  Midgame val (L<%d, n=%zu):  MAE=%.4f | top1=%.2f%% | regret=%.4f\n",
               fhSampleCfg.endgameStartLine, splitVal.midCount, splitVal.midgame.valMae,
               splitVal.midgame.top1ExactPct, splitVal.midgame.meanRegret);
      }
    }
    if (splitVal.endCount > 0) {
      if (isAsym) {
        printf(
            "  Endgame val (L>=%d, n=%zu): MAE=%.4f | asymMAE=%.4f | top1=%.2f%% | regret=%.4f\n",
            fhSampleCfg.endgameStartLine, splitVal.endCount, splitVal.endgame.valMae,
            splitVal.endgame.valAsymMae, splitVal.endgame.top1ExactPct,
            splitVal.endgame.meanRegret);
      } else {
        printf("  Endgame val (L>=%d, n=%zu): MAE=%.4f | top1=%.2f%% | regret=%.4f\n",
               fhSampleCfg.endgameStartLine, splitVal.endCount, splitVal.endgame.valMae,
               splitVal.endgame.top1ExactPct, splitVal.endgame.meanRegret);
      }
    }
  } else {
    const das::NnEvalMetrics20 finalVal =
        das::evaluateNnOnDecisions20(trained, valDs.decisions, trainCfg.gamma, nullptr,
                                     trainCfg.discountMode, trainCfg.overestWeight);
    printf("DONE train_nn_20row -> %s\n", outPath.c_str());
    if (isAsym) {
      printf("  Final val: MAE=%.4f | asymMAE=%.4f | top1=%.2f%% | regret=%.4f | total=%.2fs\n",
             finalVal.valMae, finalVal.valAsymMae, finalVal.top1ExactPct, finalVal.meanRegret,
             totalSec);
    } else {
      printf("  Final val: MAE=%.4f | top1=%.2f%% | regret=%.4f | total=%.2fs\n", finalVal.valMae,
             finalVal.top1ExactPct, finalVal.meanRegret, totalSec);
    }
  }
  if (!valDs.decisions.empty()) {
    const das::NnCalibrationStats20 cal =
        das::evaluateNnCalibration20(trained, valDs.decisions, trainCfg.numThreads);
    auto printCal = [](const char *label, const das::NnCalibrationGroup20 &g) {
      if (g.outputs == 0)
        return;
      printf("  Cal %-18s (n=%5zu): bias=%+.4f MAE=%.4f over=%.1f%% | "
             "p10=%+.4f p50=%+.4f p90=%+.4f p95=%+.4f p99=%+.4f\n",
             label, g.decisions, g.meanBias, g.mae, g.overestPct, g.p10, g.p50, g.p90, g.p95,
             g.p99);
    };
    char cleanLabel[32];
    char messyLabel[32];
    snprintf(cleanLabel, sizeof(cleanLabel), "Clean (0h,H<=%d)", das::NN_CALIBRATION_CLEAN_MAX_H);
    snprintf(messyLabel, sizeof(messyLabel), "Messy (h>0|H>%d)", das::NN_CALIBRATION_CLEAN_MAX_H);
    printCal("All in-TB", cal.all);
    printCal(cleanLabel, cal.clean);
    printCal(messyLabel, cal.messy);
  }
  return 0;
}
