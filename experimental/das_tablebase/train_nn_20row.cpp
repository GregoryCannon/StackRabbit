// train_nn_20row.cpp — Unified pure-supervised on-policy multi-task NNUE distillation CLI.
// Auto-detects tablebase regime from --tb magic:
//   - SRTBV003 (Next-Box 0f stationary, 7 outputs)        -> SRNNV001
//   - SRTBV004 (Next-Box RT stationary, 7 * K outputs)    -> SRNNV001
//   - SRTBS001 (Next-Box FH multi-slice, 7 * K outputs)   -> SRNNF001
//   - SRTBN002 (No-Next-Box stationary, 7 outputs)        -> SRNNN002
// Trains TinyDasNet with 4-part multi-task Adam loss (parent Huber + child Huber + terminal 0.0 +
// Boltzmann ranking CE), defaulting to featureVersion=3 (335 inputs, level-tagged gravity caps),
// with optional frozen SRDIGT03 / SRDIGT02 / SRDIGT01 out-of-TB teacher mixing for SRTBS001,
// SRTBV004, and SRTBN002.

#include "cli_utils_20row.hpp"
#include "out_of_tb_teacher_20row.hpp"
#include "nnb_search_20row.hpp"
#include "nnue_20row.hpp"
#include "rt_nn_boundary_20row.hpp"
#include "tablebase_fh_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

const char *nnFormatTag(das::PlayMode playMode, bool isHorizonNormalized,
                        bool isFhRawPoints = false) noexcept {
  if (playMode == das::PlayMode::NoNextBox) {
    return isHorizonNormalized ? "SRNNNF01" : "SRNNN002";
  }
  if (isFhRawPoints) {
    return "SRNNF002";
  }
  return isHorizonNormalized ? "SRNNF001" : "SRNNV001";
}

const char *nnFormatTag(const das::TinyDasNet &net) noexcept { return net.formatMagicTag(); }

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage: %s --tb=TB_PATH --out=NN_PATH [options]\n"
      "  --tb=PATH                Input tablebase (auto-detects SRTBV003, SRTBV004, SRTBS001,\n"
      "                           or SRTBN002)\n"
      "  --out=PATH               Output NNUE path (SRNNV001, SRNNF002, SRNNF001, or SRNNN002)\n"
      "  --nn-format=FMT          (SRTBS001 only) Output format: srnnf002 (raw-point, default)\n"
      "                           or srnnf001 (horizon-normalized legacy)\n"
      "  --guide-nn=PATH          Optional prior NNUE for out-of-TB guidance (must match mode,\n"
      "                           level, rng, and output layout)\n"
      "  --init-nn=PATH           Optional warm-start NNUE matching mode/level/rng/h1/h2 (v2\n"
      "                           auto-expands to v3 when --feature-version=3; stationary\n"
      "                           SRNNV001 auto-scales to SRNNF001 when --nn-format=srnnf001)\n"
      "  --init-scale=F           Optional W3+b3 scale > 0 for --init-nn (default 1.0;\n"
      "                           composes with FH normalization when warm-starting SRNNF001)\n"
      "  --feature-version=2|3|4  Input features: 2=272 base, 3=335 dig+surface+reach,\n"
      "                           4=336 + fhTheoreticalMaxScore (default 4 for SRNNF002, 3 else)\n"
      "  --h1=N                   Hidden layer 1 width (default 128)\n"
      "  --h2=N                   Hidden layer 2 width (default 64)\n"
      "  --games=N                Rollout games for training dataset (default 4000)\n"
      "  --max-decisions=N        Max clean training decisions (default 300000)\n"
      "  --val-decisions=N        Max clean validation decisions (default 15000)\n"
      "  --recover-frac=F         Fraction of epsilon-recovery rollout games (default 0.25)\n"
      "  --recover-eps=F          Epsilon during recovery games (default 0.08)\n"
      "  --danger-frac=F          Fraction of danger-zone rollout games (default 0.15)\n"
      "  --danger-eps=F           Epsilon during danger-zone games (default 0.35)\n"
      "  --rollout-margin=F       Partial-OUT margin when --guide-nn is set (default 0.6\n"
      "                           stationary, 0.05 for SRNNF002, 0.09 for SRNNF001 guide)\n"
      "  --epochs=N               Training epochs (default 25)\n"
      "  --batch-size=N           Adam mini-batch size (default 256)\n"
      "  --lr=F                   Initial learning rate (default 2e-3)\n"
      "  --min-lr=F               Cosine floor learning rate (default 1e-4)\n"
      "  --weight-decay=F         L2 weight decay (default 1e-5)\n"
      "  --huber-delta=F          Huber transition delta (default 0.5 stat, 0.16 SRNNF002,\n"
      "                           0.08 SRNNF001)\n"
      "  --overest-weight=F       Multiplier on positive Huber error pred > target (>= 1.0,\n"
      "                           default 1.0 = symmetric; > 1.0 trains pessimistic LCB)\n"
      "  --temp=F                 Boltzmann ranking temperature (default 0.35 stat, 0.16\n"
      "                           SRNNF002, 0.05 SRNNF001)\n"
      "  --val-weight=F           Parent Huber weight (default 1.0 stat, 10.5 SRNNF002,\n"
      "                           44.0 SRNNF001)\n"
      "  --child-val-weight=F     Candidate-child Huber weight (default 1.0 stat, 10.5\n"
      "                           SRNNF002, 44.0 SRNNF001)\n"
      "  --rank-weight=F          Boltzmann move-ranking CE weight (default 1.5 SRNNF002,\n"
      "                           4.0 otherwise)\n"
      "  --out-of-tb-teacher=PATH (SRTBS001/SRTBV004/SRTBN002) Frozen SRDIGT03/02/01 out-of-TB\n"
      "                           teacher dataset (automatically sets selectBestOnVal=false)\n"
      "  --out-of-tb-frac=F       Gradient weight fraction for out-of-TB data in (0, 0.95]\n"
      "                           (default 0.50; requires --out-of-tb-teacher)\n"
      "  --out-of-tb-rank-source=SRC Ranking target source: bellman|rollout (default bellman;\n"
      "                           requires --out-of-tb-teacher or --out-of-tb-val-teacher)\n"
      "  --out-of-tb-val-mod=N    Game-ID modulus for disjoint out-of-TB val split (default 12;\n"
      "                           0=all train, >=2=split; requires --out-of-tb-teacher; mutually\n"
      "                           exclusive with --out-of-tb-val-teacher when > 0)\n"
      "  --out-of-tb-val-teacher=PATH External board-disjoint SRDIGT03/02/01 validation teacher\n"
      "                           dataset (auto-sets --out-of-tb-val-mod=0 when omitted)\n"
      "  --endgame-start=N        (SRTBS001 only) Line count kept at 100%% rate (default minLines\n"
      "                           when slices <= 40, else 215)\n"
      "  --midgame-stride=N       (SRTBS001 only) Keep 1 of N non-danger midgame steps\n"
      "                           (default 4)\n"
      "  --stat-tb=PATH           (SRTBS001 only) Optional SRTBV004 for exact statEmptyVal\n"
      "                           (auto-inherited from --prefix-tb when omitted)\n"
      "  --prefix-tb=PATH         (SRTBS001 only) Optional stationary SRTBV004 warm-up prefix\n"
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
  using namespace das::cli;

  std::string tbPath;
  std::string guideNnPath;
  std::string initNnPath;
  std::string statTbPath;
  std::string prefixTbPath;
  std::string prefixNnPath;
  std::string outOfTbTeacherPath;
  std::string outOfTbValTeacherPath;
  std::string outPath;

  uint32_t featureVersion = das::NN_FEATURE_VERSION_V3;
  bool hasFeatureVersion = false;
  bool fhRawPointsFormat = true;
  double initScale = 1.0;
  bool hasInitScale = false;
  double outOfTbFrac = 0.50;
  bool hasOutOfTbFrac = false;
  das::OutOfTbRankSource outOfTbRankSource = das::OutOfTbRankSource::Bellman;
  bool hasOutOfTbRankSource = false;
  int outOfTbValMod = 12;
  bool hasOutOfTbValMod = false;

  int valDecisions = 15000;
  bool hasRolloutMargin = false;
  bool hasHuberDelta = false;
  bool hasTemp = false;
  bool hasValWeight = false;
  bool hasChildValWeight = false;
  bool hasRankWeight = false;
  bool hasEndgameStart = false;
  bool hasFhOnlyFlag = false;
  bool hasPrefixOptFlag = false;
  bool hasPrefixMargin = false;

  das::FhDistillSampleConfig20 fhSampleCfg{};
  das::DistillSampleConfig20 &sampleCfg = fhSampleCfg.base;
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
        fprintf(stderr, "Error: invalid --init-scale (expected finite value > 0)\n");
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
          || !das::isValidNnFeatureVersion(static_cast<uint32_t>(fvInt))) {
        fprintf(stderr, "Error: invalid --feature-version (expected 2, 3, or 4)\n");
        return 1;
      }
      featureVersion = static_cast<uint32_t>(fvInt);
      hasFeatureVersion = true;
      continue;
    }
    if (tryPrefix(arg, "--nn-format=", val)) {
      if (!markUniqueFlag(seenFlags, "--nn-format")) {
        return 1;
      }
      if (val == "srnnf002") {
        fhRawPointsFormat = true;
      } else if (val == "srnnf001") {
        fhRawPointsFormat = false;
      } else {
        fprintf(stderr, "Error: invalid --nn-format (expected srnnf002 or srnnf001)\n");
        return 1;
      }
      hasFhOnlyFlag = true;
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
      if (!parseStrictDouble(val, sampleCfg.recoverEpsilon)
          || sampleCfg.recoverEpsilon < 0.0
          || sampleCfg.recoverEpsilon > 1.0) {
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
      if (!parseStrictDouble(val, sampleCfg.dangerEpsilon)
          || sampleCfg.dangerEpsilon < 0.0
          || sampleCfg.dangerEpsilon > 1.0) {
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
      hasRolloutMargin = true;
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
      hasHuberDelta = true;
      continue;
    }
    if (tryPrefix(arg, "--overest-weight=", val)) {
      if (!markUniqueFlag(seenFlags, "--overest-weight")) {
        return 1;
      }
      if (!parseStrictDouble(val, trainCfg.overestWeight) || trainCfg.overestWeight < 1.0) {
        fprintf(stderr, "Error: invalid --overest-weight (expected finite value >= 1.0)\n");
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
      hasTemp = true;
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
      hasValWeight = true;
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
      hasChildValWeight = true;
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
      hasRankWeight = true;
      continue;
    }
    if (tryPrefix(arg, "--out-of-tb-teacher=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-of-tb-teacher")
          || !parseNonEmptyPath(val, "--out-of-tb-teacher", outOfTbTeacherPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--out-of-tb-frac=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-of-tb-frac")) {
        return 1;
      }
      if (!parseStrictDouble(val, outOfTbFrac) || outOfTbFrac <= 0.0 || outOfTbFrac > 0.95) {
        fprintf(stderr, "Error: invalid --out-of-tb-frac (expected in (0.0, 0.95])\n");
        return 1;
      }
      hasOutOfTbFrac = true;
      continue;
    }
    if (tryPrefix(arg, "--out-of-tb-rank-source=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-of-tb-rank-source")) {
        return 1;
      }
      if (val == "bellman") {
        outOfTbRankSource = das::OutOfTbRankSource::Bellman;
      } else if (val == "rollout") {
        outOfTbRankSource = das::OutOfTbRankSource::Rollout;
      } else {
        fprintf(stderr, "Error: invalid --out-of-tb-rank-source (expected bellman or rollout)\n");
        return 1;
      }
      hasOutOfTbRankSource = true;
      continue;
    }
    if (tryPrefix(arg, "--out-of-tb-val-mod=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-of-tb-val-mod")) {
        return 1;
      }
      if (!parseStrictInt(val, outOfTbValMod) || outOfTbValMod < 0 || outOfTbValMod == 1) {
        fprintf(stderr, "Error: invalid --out-of-tb-val-mod (expected 0 or integer >= 2)\n");
        return 1;
      }
      hasOutOfTbValMod = true;
      continue;
    }
    if (tryPrefix(arg, "--out-of-tb-val-teacher=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-of-tb-val-teacher")
          || !parseNonEmptyPath(val, "--out-of-tb-val-teacher", outOfTbValTeacherPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--endgame-start=", val)) {
      if (!markUniqueFlag(seenFlags, "--endgame-start")) {
        return 1;
      }
      if (!parseStrictInt(val, fhSampleCfg.endgameStartLine) || fhSampleCfg.endgameStartLine < 0) {
        fprintf(stderr, "Error: invalid --endgame-start (expected integer >= 0)\n");
        return 1;
      }
      hasEndgameStart = true;
      hasFhOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--midgame-stride=", val)) {
      if (!markUniqueFlag(seenFlags, "--midgame-stride")) {
        return 1;
      }
      if (!parseStrictInt(val, fhSampleCfg.midgameKeepStride)
          || fhSampleCfg.midgameKeepStride < 1) {
        fprintf(stderr, "Error: invalid --midgame-stride (expected integer >= 1)\n");
        return 1;
      }
      hasFhOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--stat-tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--stat-tb")
          || !parseNonEmptyPath(val, "--stat-tb", statTbPath)) {
        return 1;
      }
      hasFhOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--prefix-tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-tb")
          || !parseNonEmptyPath(val, "--prefix-tb", prefixTbPath)) {
        return 1;
      }
      hasFhOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--prefix-nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-nn")
          || !parseNonEmptyPath(val, "--prefix-nn", prefixNnPath)) {
        return 1;
      }
      hasFhOnlyFlag = true;
      hasPrefixOptFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--prefix-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-lines")) {
        return 1;
      }
      if (!parseStrictInt(val, fhSampleCfg.prefix.prefixLines)
          || fhSampleCfg.prefix.prefixLines < 1) {
        fprintf(stderr, "Error: invalid --prefix-lines (expected integer >= 1)\n");
        return 1;
      }
      hasFhOnlyFlag = true;
      hasPrefixOptFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--prefix-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-margin")) {
        return 1;
      }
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
    if (tryPrefix(arg, "--prefix-empty-frac=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-empty-frac")) {
        return 1;
      }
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
  if ((hasOutOfTbFrac || hasOutOfTbValMod) && outOfTbTeacherPath.empty()) {
    fprintf(stderr,
            "Error: --out-of-tb-frac and --out-of-tb-val-mod require --out-of-tb-teacher\n");
    return 1;
  }
  if (hasOutOfTbRankSource && outOfTbTeacherPath.empty() && outOfTbValTeacherPath.empty()) {
    fprintf(stderr, "Error: --out-of-tb-rank-source requires --out-of-tb-teacher or "
                    "--out-of-tb-val-teacher\n");
    return 1;
  }
  if (!outOfTbValTeacherPath.empty()) {
    if (hasOutOfTbValMod && outOfTbValMod > 0) {
      fprintf(stderr, "Error: --out-of-tb-val-teacher and --out-of-tb-val-mod > 0 are mutually "
                      "exclusive\n");
      return 1;
    }
    if (!hasOutOfTbValMod) {
      outOfTbValMod = 0;
    }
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
      || das::detail::isSameFilePath(prefixNnPath, outPath)
      || das::detail::isSameFilePath(outOfTbTeacherPath, outPath)
      || das::detail::isSameFilePath(outOfTbValTeacherPath, outPath)) {
    fprintf(stderr, "Error: --out must not alias --tb, --guide-nn, --init-nn, --stat-tb, "
                    "--prefix-tb, --prefix-nn, --out-of-tb-teacher, or --out-of-tb-val-teacher\n");
    return 1;
  }
  if (!outOfTbTeacherPath.empty()
      && !outOfTbValTeacherPath.empty()
      && das::detail::isSameFilePath(outOfTbTeacherPath, outOfTbValTeacherPath)) {
    fprintf(stderr, "Error: --out-of-tb-val-teacher must not alias --out-of-tb-teacher\n");
    return 1;
  }
  if (trainCfg.numThreads == 0) {
    trainCfg.numThreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }
  sampleCfg.numThreads = trainCfg.numThreads;

  const auto tStart = std::chrono::steady_clock::now();
  std::string err;
  const std::string tbMagic = das::peekFileMagic(tbPath);
  if (tbMagic.empty()) {
    fprintf(stderr, "Error: cannot read --tb magic from '%s'\n", tbPath.c_str());
    return 1;
  }
  const bool isV3Tb = (tbMagic == std::string(das::TABLEBASE_V3_MAGIC, 8));
  const bool isRtTb = (tbMagic == std::string(das::TABLEBASE_V4_MAGIC, 8));
  const bool isFhTb = (tbMagic == std::string(das::TABLEBASE_FH_MAGIC, 8));
  const bool isNnbTb = (tbMagic == std::string(das::NNB_TB_MAGIC, 8));
  if (!isV3Tb && !isRtTb && !isFhTb && !isNnbTb) {
    fprintf(stderr,
            "Error: unsupported --tb magic (expected SRTBV003, SRTBV004, SRTBS001, or SRTBN002)\n");
    return 1;
  }
  if (hasFhOnlyFlag && !isFhTb) {
    fprintf(stderr,
            "Error: --nn-format/--endgame-start/--midgame-stride/--stat-tb/--prefix-* require an "
            "SRTBS001 --tb\n");
    return 1;
  }
  if ((!outOfTbTeacherPath.empty() || !outOfTbValTeacherPath.empty())
      && !isRtTb
      && !isNnbTb
      && !isFhTb) {
    fprintf(stderr, "Error: --out-of-tb-teacher and --out-of-tb-val-teacher are supported for "
                    "SRTBV004, SRTBN002, and SRTBS001 --tb only\n");
    return 1;
  }
  if (sampleCfg.recoverFrac + sampleCfg.dangerFrac > 1.0 + 1e-9) {
    fprintf(stderr, "Error: --recover-frac + --danger-frac (%.3f) must be <= 1.0\n",
            sampleCfg.recoverFrac + sampleCfg.dangerFrac);
    return 1;
  }

  if (isFhTb) {
    if (fhRawPointsFormat) {
      if (!hasFeatureVersion) {
        featureVersion = das::NN_FEATURE_VERSION_V4;
      } else if (featureVersion != das::NN_FEATURE_VERSION_V4) {
        fprintf(stderr, "Error: --nn-format=srnnf002 requires --feature-version=4 (got %u)\n",
                featureVersion);
        return 1;
      }
      if (!hasHuberDelta) {
        trainCfg.huberDelta = 0.16;
      }
      if (!hasTemp) {
        trainCfg.temperature = 0.16;
      }
      if (!hasValWeight) {
        trainCfg.valWeight = 10.5;
      }
      if (!hasChildValWeight) {
        trainCfg.childValWeight = 10.5;
      }
      if (!hasRankWeight) {
        trainCfg.rankWeight = 1.5;
      }
      trainCfg.isFhRawPoints = true;
      trainCfg.isHorizonNormalized = false;
      fhSampleCfg.rawPointTargets = true;
    } else {
      if (featureVersion == das::NN_FEATURE_VERSION_V4) {
        fprintf(stderr, "Error: --feature-version=4 is only supported for --nn-format=srnnf002\n");
        return 1;
      }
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
      trainCfg.isFhRawPoints = false;
      fhSampleCfg.rawPointTargets = false;
    }
  } else if (featureVersion == das::NN_FEATURE_VERSION_V4) {
    fprintf(stderr, "Error: --feature-version=4 requires an SRTBS001 finite-horizon --tb with "
                    "--nn-format=srnnf002\n");
    return 1;
  }

  das::IndexedDasTablebase tb;
  das::IndexedDasRtTablebase rtTb;
  das::IndexedFhDasTablebase fhTb;
  das::MappedFhDasTablebase stagedFhTb;
  das::IndexedNnbTablebase nnbTb;
  das::MappedDasRtTablebase stagedPrefixTb;
  das::IndexedDasRtTablebase prefixTb;
  das::TinyDasNet prefixNn;

  const das::PlayMode tbPlayMode = isNnbTb ? das::PlayMode::NoNextBox : das::PlayMode::NextBox;
  das::RngMode rngMode = das::RngMode::Nes;
  das::InputSpeed tbInputSpeed = das::InputSpeed::Hz10;
  int tbLevel = 0;
  int tbDasBuckets = 1;
  double tbEmptyVal = 0.0;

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
    tbLevel = stagedFhTb.levelBand();
    rngMode = stagedFhTb.rngMode();
    tbDasBuckets = stagedFhTb.numDasBuckets();
    if (!hasEndgameStart && stagedFhTb.numSlices() <= 40) {
      fhSampleCfg.endgameStartLine = stagedFhTb.minLines();
    }
    trainCfg.gamma = 1.0;
    trainCfg.discountMode = das::DiscountMode::PerLine;
    trainCfg.outDim = das::NUM_PIECES * tbDasBuckets;
  } else if (isRtTb) {
    if (!rtTb.open(tbPath, &err)) {
      fprintf(stderr, "Error loading SRTBV004 --tb: %s\n", err.c_str());
      return 1;
    }
    tbLevel = rtTb.level();
    rngMode = rtTb.rngMode();
    tbDasBuckets = rtTb.numDasBuckets();
    tbEmptyVal = rtTb.emptyBoardValue();
    trainCfg.gamma = rtTb.gamma();
    trainCfg.discountMode = rtTb.discountMode();
    trainCfg.outDim = das::NUM_PIECES * tbDasBuckets;
    printf("Indexed V_RT TB %s (%llu boards, L%d, K=%d [%d outputs], rt=%uf, rng=%s, "
           "gamma=%.5f [%s], E[V(0,full)]=%.5f)\n",
           tbPath.c_str(), static_cast<unsigned long long>(rtTb.size()), tbLevel, tbDasBuckets,
           trainCfg.outDim, rtTb.header().reactionTimeFrames, das::rngModeName(rngMode),
           rtTb.gamma(), das::discountModeName(rtTb.discountMode()), tbEmptyVal);
  } else if (isNnbTb) {
    if (!nnbTb.load(tbPath, &err)) {
      fprintf(stderr, "Error loading SRTBN002 --tb: %s\n", err.c_str());
      return 1;
    }
    tbLevel = nnbTb.level();
    rngMode = nnbTb.rngMode();
    tbEmptyVal = nnbTb.emptyBoardValue();
    trainCfg.gamma = nnbTb.gamma();
    trainCfg.discountMode = nnbTb.discountMode();
    trainCfg.outDim = das::NUM_PIECES;
    printf("Indexed NNB TB %s (%llu boards, L%d, 7 outputs, rng=%s, gamma=%.5f [%s], "
           "E[V(0)]=%.5f)\n",
           tbPath.c_str(), static_cast<unsigned long long>(nnbTb.size()), tbLevel,
           das::rngModeName(rngMode), nnbTb.gamma(), das::discountModeName(nnbTb.discountMode()),
           tbEmptyVal);
  } else {
    if (!tb.open(tbPath, &err)) {
      fprintf(stderr, "Error loading SRTBV003 --tb: %s\n", err.c_str());
      return 1;
    }
    tbLevel = tb.level();
    tbInputSpeed = tb.inputSpeed();
    rngMode = tb.rngMode();
    tbEmptyVal = tb.emptyBoardValue();
    trainCfg.gamma = tb.gamma();
    trainCfg.discountMode = tb.discountMode();
    trainCfg.outDim = das::NUM_PIECES;
    printf("Indexed TB %s (%llu boards, L%d, %s, rng=%s, gamma=%.5f [%s], E[V(0)]=%.5f)\n",
           tbPath.c_str(), static_cast<unsigned long long>(tb.size()), tbLevel,
           das::inputSpeedName(tbInputSpeed), das::rngModeName(rngMode), tb.gamma(),
           das::discountModeName(tb.discountMode()), tbEmptyVal);
  }

  if (!das::isValidNnSpeedLevel(static_cast<uint8_t>(tbLevel))) {
    fprintf(stderr, "Error: unsupported --tb speed level L%d (expected 18, 19, or 29)\n", tbLevel);
    return 1;
  }
  trainCfg.playMode = tbPlayMode;
  trainCfg.inputSpeed = tbInputSpeed;
  trainCfg.featureVersion = featureVersion;
  trainCfg.level = static_cast<uint8_t>(tbLevel);
  // Keep final-epoch weights whenever out-of-TB teacher data is mixed so teacher progress is never
  // discarded by clean-validation early stopping.
  trainCfg.selectBestOnVal = outOfTbTeacherPath.empty();

  double statEmptyVal = 0.0;
  if (!statTbPath.empty()) {
    das::MappedDasRtTablebase statMapped;
    if (!statMapped.open(statTbPath, &err, /*verifyRecords=*/false)) {
      fprintf(stderr, "Error loading SRTBV004 --stat-tb: %s\n", err.c_str());
      return 1;
    }
    if (statMapped.level() != tbLevel
        || statMapped.rngMode() != rngMode
        || statMapped.numDasBuckets() != tbDasBuckets) {
      fprintf(stderr, "Error: --stat-tb L%d/%s/K=%d does not match --tb L%d/%s/K=%d\n",
              statMapped.level(), das::rngModeName(statMapped.rngMode()),
              statMapped.numDasBuckets(), tbLevel, das::rngModeName(rngMode), tbDasBuckets);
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
      if (!prefixNn.loadForMode(prefixNnPath, das::PlayMode::NextBox, &err)) {
        fprintf(stderr, "Error loading --prefix-nn: %s\n", err.c_str());
        return 1;
      }
      if (prefixNn.inputSpeed != das::InputSpeed::Hz10) {
        fprintf(stderr, "Error: --prefix-nn input-speed (%s) is not supported for SRTBS001\n",
                das::inputSpeedName(prefixNn.inputSpeed));
        return 1;
      }
      if (!das::nnLevelMatches(prefixNn, stagedPrefixTb.level())) {
        fprintf(stderr,
                "Error: --prefix-nn (fv=%u, trainedLevel=%u) is incompatible with --prefix-tb "
                "L%d\n",
                prefixNn.featureVersion, static_cast<unsigned>(prefixNn.trainedLevel),
                stagedPrefixTb.level());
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
      printf("Loaded prefix NNUE %s (fv=%u, L%u, %dx%d, out=%d, %s, prefixMargin=%.3f)\n",
             prefixNnPath.c_str(), prefixNn.featureVersion,
             static_cast<unsigned>(prefixNn.trainedLevel), prefixNn.h1, prefixNn.h2,
             prefixNn.outDim, nnFormatTag(prefixNn), fhSampleCfg.prefix.outMargin);
    }
  }

  das::TinyDasNet guideNn;
  if (!guideNnPath.empty()) {
    if (!guideNn.loadForMode(guideNnPath, tbPlayMode, &err)) {
      fprintf(stderr, "Error loading --guide-nn: %s\n", err.c_str());
      return 1;
    }
    if (!isFhTb && guideNn.isFiniteHorizon()) {
      fprintf(stderr, "Error: --guide-nn is a finite-horizon net (requires SRTBS001 --tb)\n");
      return 1;
    }
    if (!das::nnLevelMatches(guideNn, tbLevel)) {
      fprintf(stderr, "Error: --guide-nn (fv=%u, trainedLevel=%u) is incompatible with --tb L%d\n",
              guideNn.featureVersion, static_cast<unsigned>(guideNn.trainedLevel), tbLevel);
      return 1;
    }
    if (guideNn.rngMode != rngMode) {
      fprintf(stderr, "Error: --guide-nn rng (%s) does not match --tb (%s)\n",
              das::rngModeName(guideNn.rngMode), das::rngModeName(rngMode));
      return 1;
    }
    if (guideNn.inputSpeed != tbInputSpeed) {
      fprintf(stderr, "Error: --guide-nn input-speed (%s) does not match --tb (%s)\n",
              das::inputSpeedName(guideNn.inputSpeed), das::inputSpeedName(tbInputSpeed));
      return 1;
    }
    if (isNnbTb) {
      if (guideNn.outDim != das::NUM_PIECES) {
        fprintf(stderr, "Error: --guide-nn outDim (%d) must be %d for SRTBN002 --tb\n",
                guideNn.outDim, das::NUM_PIECES);
        return 1;
      }
    } else if (isRtTb || isFhTb) {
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
    if (!hasRolloutMargin) {
      if (guideNn.isFhRawPoints) {
        sampleCfg.rolloutMargin = 0.05;
      } else if (guideNn.isHorizonNormalized) {
        sampleCfg.rolloutMargin = 0.09;
      }
    }
    printf("Loaded guide NNUE %s (fv=%u, L%u, %dx%d, out=%d, %s, rolloutMargin=%.3f)\n",
           guideNnPath.c_str(), guideNn.featureVersion, static_cast<unsigned>(guideNn.trainedLevel),
           guideNn.h1, guideNn.h2, guideNn.outDim, nnFormatTag(guideNn), sampleCfg.rolloutMargin);
  }

  das::TinyDasNet initNn;
  if (!initNnPath.empty()) {
    if (!initNn.loadForMode(initNnPath, tbPlayMode, &err)) {
      fprintf(stderr, "Error loading --init-nn: %s\n", err.c_str());
      return 1;
    }
    if (!isFhTb && initNn.isFiniteHorizon()) {
      fprintf(stderr, "Error: --init-nn is a finite-horizon net (requires SRTBS001 --tb)\n");
      return 1;
    }
    if (isFhTb && trainCfg.isFhRawPoints && !initNn.isFhRawPoints) {
      fprintf(stderr,
              "Error: --nn-format=srnnf002 only supports warm-starting from an SRNNF002 --init-nn "
              "(got %s)\n",
              nnFormatTag(initNn));
      return 1;
    }
    if (isFhTb && trainCfg.isHorizonNormalized && initNn.isFhRawPoints) {
      fprintf(stderr, "Error: --nn-format=srnnf001 cannot warm-start from an SRNNF002 --init-nn\n");
      return 1;
    }
    if (!das::nnLevelMatches(initNn, tbLevel)) {
      fprintf(stderr, "Error: --init-nn (fv=%u, trainedLevel=%u) is incompatible with --tb L%d\n",
              initNn.featureVersion, static_cast<unsigned>(initNn.trainedLevel), tbLevel);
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
    if (initNn.inputSpeed != tbInputSpeed) {
      fprintf(stderr, "Error: --init-nn input-speed (%s) does not match --tb (%s)\n",
              das::inputSpeedName(initNn.inputSpeed), das::inputSpeedName(tbInputSpeed));
      return 1;
    }
    if (isNnbTb) {
      if (initNn.outDim != das::NUM_PIECES) {
        fprintf(stderr, "Error: --init-nn outDim (%d) must be %d for SRTBN002 --tb\n",
                initNn.outDim, das::NUM_PIECES);
        return 1;
      }
    } else if (initNn.outDim != trainCfg.outDim && initNn.outDim != das::NUM_PIECES) {
      fprintf(stderr, "Error: --init-nn outDim (%d) is incompatible with target outDim (%d)\n",
              initNn.outDim, trainCfg.outDim);
      return 1;
    }

    // Warm-start transformation order: expandV2ToV3(tbLevel) -> expandedToBuckets ->
    // scaledOutputCopy (composing initScale / scaleDenom for stationary -> FH warm-start).
    if (initNn.featureVersion == das::NN_FEATURE_VERSION_V2
        && featureVersion == das::NN_FEATURE_VERSION_V3) {
      initNn = initNn.expandV2ToV3(static_cast<uint8_t>(tbLevel));
      if (!initNn.isLoaded()) {
        fprintf(stderr, "Error: failed expanding --init-nn from v2 to v3 (L%d)\n", tbLevel);
        return 1;
      }
      printf("[nn] Expanded --init-nn from fv=2 (272) -> fv=3 (335) zero-padded (L%d)\n", tbLevel);
    } else if (initNn.featureVersion != featureVersion) {
      fprintf(stderr,
              "Error: --init-nn featureVersion (%u) cannot be converted to --feature-version=%u "
              "(v3 -> v2 downgrade is unsupported)\n",
              initNn.featureVersion, featureVersion);
      return 1;
    }

    if (!isNnbTb && initNn.outDim != trainCfg.outDim) {
      initNn = initNn.expandedToBuckets(tbDasBuckets);
      if (!initNn.isLoaded()) {
        fprintf(stderr, "Error: failed expanding --init-nn from %d to %d outputs (%d buckets)\n",
                das::NUM_PIECES, trainCfg.outDim, tbDasBuckets);
        return 1;
      }
      printf("[nn] Expanded --init-nn from %d -> %d outputs (%d DAS buckets)\n", das::NUM_PIECES,
             trainCfg.outDim, tbDasBuckets);
    }

    if (isFhTb && trainCfg.isHorizonNormalized && !initNn.isHorizonNormalized) {
      double scaleDenom = statEmptyVal;
      if (!(scaleDenom > 0.0)) {
        scaleDenom = das::evalNnEmptyBoardExpectedRt(initNn, tbDasBuckets, rngMode);
      }
      if (!(scaleDenom > 0.0) || !std::isfinite(scaleDenom)) {
        fprintf(stderr, "Error: could not determine positive stationary empty scale for "
                        "--init-nn (pass --stat-tb)\n");
        return 1;
      }
      const double combinedScale = initScale / scaleDenom;
      initNn = initNn.scaledOutputCopy(static_cast<float>(combinedScale),
                                       /*horizonNormalized=*/true);
      if (!initNn.isLoaded()) {
        fprintf(stderr,
                "Error: FH warm-start scale (%.6g / %.5f) produced non-finite or invalid weights\n",
                initScale, scaleDenom);
        return 1;
      }
      printf("Loaded warm-start NNUE %s (fv=%u, L%u, %dx%d, out=%d, scaled SRNNV001 output by "
             "%.6g/%.5f -> SRNNF001)\n",
             initNnPath.c_str(), initNn.featureVersion, static_cast<unsigned>(initNn.trainedLevel),
             initNn.h1, initNn.h2, initNn.outDim, initScale, scaleDenom);
    } else if (initScale != 1.0) {
      initNn = initNn.scaledOutputCopy(static_cast<float>(initScale));
      if (!initNn.isLoaded()) {
        fprintf(stderr, "Error: --init-scale=%.6g produced non-finite or invalid weights\n",
                initScale);
        return 1;
      }
      printf("Loaded warm-start NNUE %s (fv=%u, L%u, %dx%d, out=%d, %s, initScale=%.6g)\n",
             initNnPath.c_str(), initNn.featureVersion, static_cast<unsigned>(initNn.trainedLevel),
             initNn.h1, initNn.h2, initNn.outDim, nnFormatTag(initNn), initScale);
    } else {
      printf("Loaded warm-start NNUE %s (fv=%u, L%u, %dx%d, out=%d, %s)\n", initNnPath.c_str(),
             initNn.featureVersion, static_cast<unsigned>(initNn.trainedLevel), initNn.h1,
             initNn.h2, initNn.outDim, nnFormatTag(initNn));
    }
  }

  // Load and validate --out-of-tb-teacher upfront before clean TB sampling so invalid files or
  // regime mismatches fail fast.
  std::vector<das::LabeledDecision20> outOfTbTrainData;
  std::vector<das::LabeledDecision20> outOfTbValData;
  std::vector<uint8_t> outOfTbValTiers;
  das::OutOfTbTeacherSplitStats outOfTbStats{};
  if (!outOfTbTeacherPath.empty()) {
    das::OutOfTbTeacherDataset outOfTbDs;
    if (!das::loadOutOfTbTeacherDataset(outOfTbTeacherPath, outOfTbDs, &err)) {
      fprintf(stderr, "Error loading --out-of-tb-teacher: %s\n", err.c_str());
      return 1;
    }
    if (outOfTbRankSource == das::OutOfTbRankSource::Rollout
        && outOfTbDs.header.rolloutCount == 0U) {
      fprintf(stderr, "Error: --out-of-tb-rank-source=rollout requested but --out-of-tb-teacher "
                      "has rolloutCount=0\n");
      return 1;
    }
    if (isFhTb) {
      if (!das::splitOutOfTbTeacherToLabeledFh(
              outOfTbDs, stagedFhTb, static_cast<uint32_t>(outOfTbValMod), outOfTbTrainData,
              outOfTbValData, &outOfTbValTiers, &outOfTbStats, &err, trainCfg.isFhRawPoints)) {
        fprintf(stderr, "Error: %s\n", err.c_str());
        return 1;
      }
    } else {
      const bool hdrOk =
          isRtTb ? das::outOfTbTeacherHeaderMatchesRtTb(outOfTbDs.header, rtTb.header(), &err)
                 : das::outOfTbTeacherHeaderMatchesNnbTb(outOfTbDs.header, nnbTb.header(), &err);
      if (!hdrOk) {
        fprintf(stderr, "Error: %s\n", err.c_str());
        return 1;
      }
      das::splitOutOfTbTeacherToLabeled(outOfTbDs, outOfTbRankSource,
                                        static_cast<uint32_t>(outOfTbValMod), outOfTbTrainData,
                                        outOfTbValData, &outOfTbValTiers, &outOfTbStats);
    }
    if (outOfTbTrainData.empty()) {
      fprintf(stderr, "Error: --out-of-tb-teacher produced 0 training decisions\n");
      return 1;
    }
  }
  das::OutOfTbTeacherSplitStats outOfTbExtValStats{};
  if (!outOfTbValTeacherPath.empty()) {
    das::OutOfTbTeacherDataset outOfTbValDs;
    if (!das::loadOutOfTbTeacherDataset(outOfTbValTeacherPath, outOfTbValDs, &err)) {
      fprintf(stderr, "Error loading --out-of-tb-val-teacher: %s\n", err.c_str());
      return 1;
    }
    if (outOfTbRankSource == das::OutOfTbRankSource::Rollout
        && outOfTbValDs.header.rolloutCount == 0U) {
      fprintf(stderr, "Error: --out-of-tb-rank-source=rollout requested but "
                      "--out-of-tb-val-teacher has rolloutCount=0\n");
      return 1;
    }
    std::vector<das::LabeledDecision20> unusedTrain;
    if (isFhTb) {
      if (!das::splitOutOfTbTeacherToLabeledFh(outOfTbValDs, stagedFhTb, /*valMod=*/1U, unusedTrain,
                                               outOfTbValData, &outOfTbValTiers,
                                               &outOfTbExtValStats, &err, trainCfg.isFhRawPoints)) {
        fprintf(stderr, "Error validating --out-of-tb-val-teacher: %s\n", err.c_str());
        return 1;
      }
    } else {
      const bool hdrOk =
          isRtTb ? das::outOfTbTeacherHeaderMatchesRtTb(outOfTbValDs.header, rtTb.header(), &err)
                 : das::outOfTbTeacherHeaderMatchesNnbTb(outOfTbValDs.header, nnbTb.header(), &err);
      if (!hdrOk) {
        fprintf(stderr, "Error validating --out-of-tb-val-teacher: %s\n", err.c_str());
        return 1;
      }
      das::splitOutOfTbTeacherToLabeled(outOfTbValDs, outOfTbRankSource, /*valMod=*/1U, unusedTrain,
                                        outOfTbValData, &outOfTbValTiers, &outOfTbExtValStats);
    }
    if (outOfTbValData.empty()) {
      fprintf(stderr, "Error: --out-of-tb-val-teacher produced 0 validation decisions\n");
      return 1;
    }
  }

  int fhMinLines = 0;
  int fhMaxLines = 0;
  int fhTerminalLines = 0;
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
    fhMinLines = fhTb.minLines();
    fhMaxLines = fhTb.maxLines();
    fhTerminalLines = fhTb.terminalLines();
    printf("Indexed FH V_RT TB %s (%llu boards, L%d [%d..%d/%d slices, term=%d], K=%d [%d "
           "outputs], rt=%uf, rng=%s, E[V(0,%d)]=%.1f, E[V(0,%d)]=%.1f)\n",
           tbPath.c_str(), static_cast<unsigned long long>(fhTb.size()), fhTb.levelBand(),
           fhTb.minLines(), fhTb.maxLines(), fhTb.numSlices(), fhTb.terminalLines(), tbDasBuckets,
           trainCfg.outDim, fhTb.header().reactionTimeFrames, das::rngModeName(rngMode),
           fhTb.minLines(), fhTb.emptyBoardValueAt(fhTb.minLines()), fhTb.maxLines(),
           fhTb.emptyBoardValueAt(fhTb.maxLines()));
  }

  printf("Sampling on-policy distillation dataset (mode=%s, L%d, fv=%u, games=%d, maxDec=%d, "
         "valDec=%d, threads=%d)...\n",
         das::playModeName(tbPlayMode), tbLevel, featureVersion, sampleCfg.numGames,
         sampleCfg.maxDecisions, valDecisions, sampleCfg.numThreads);
  fflush(stdout);

  const auto tSamp = std::chrono::steady_clock::now();
  das::DistillDataset20 trainDs;
  das::DistillDataset20 valDs;
  das::NnbDistillSampleStats20 nnbTrStats{};
  das::NnbDistillSampleStats20 nnbValStats{};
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
  } else if (isNnbTb) {
    das::NnbDistillSampleConfig20 nnbSampleCfg{};
    nnbSampleCfg.numGames = sampleCfg.numGames;
    nnbSampleCfg.maxDecisions = sampleCfg.maxDecisions;
    nnbSampleCfg.maxLinesPerGame = (tbLevel == 18) ? 130 : 100;
    nnbSampleCfg.recoverFrac = sampleCfg.recoverFrac;
    nnbSampleCfg.recoverEps = sampleCfg.recoverEpsilon;
    nnbSampleCfg.dangerFrac = sampleCfg.dangerFrac;
    nnbSampleCfg.dangerEps = sampleCfg.dangerEpsilon;
    nnbSampleCfg.rolloutMargin = sampleCfg.rolloutMargin;
    nnbSampleCfg.baseSeed = sampleCfg.baseSeed;
    nnbSampleCfg.numThreads = sampleCfg.numThreads;

    das::sampleDistillDatasetNnb20(nnbTb, guideNn.isLoaded() ? &guideNn : nullptr, nnbSampleCfg,
                                   trainDs.decisions, nnbTrStats);
    if (valDecisions > 0) {
      das::NnbDistillSampleConfig20 valCfg = nnbSampleCfg;
      valCfg.maxDecisions = valDecisions;
      valCfg.numGames = std::max(200, valDecisions / 15);
      valCfg.baseSeed = nnbSampleCfg.baseSeed ^ 0xA5A5A5A5A5A5A5A5ULL;
      das::sampleDistillDatasetNnb20(nnbTb, guideNn.isLoaded() ? &guideNn : nullptr, valCfg,
                                     valDs.decisions, nnbValStats);
    }
    nnbTb.clear();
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

  const size_t cleanTrainCount = trainDs.decisions.size();
  double cleanWeight = 1.0;
  double outOfTbWeight = 1.0;
  if (!outOfTbTrainData.empty()) {
    const size_t nClean = cleanTrainCount;
    const size_t nOutOfTb = outOfTbTrainData.size();
    const size_t nTot = nClean + nOutOfTb;
    if (nClean > 0) {
      cleanWeight = ((1.0 - outOfTbFrac) * static_cast<double>(nTot)) / static_cast<double>(nClean);
      outOfTbWeight = (outOfTbFrac * static_cast<double>(nTot)) / static_cast<double>(nOutOfTb);
      for (auto &d : trainDs.decisions) {
        d.sampleWeight = static_cast<float>(cleanWeight);
      }
    } else {
      outOfTbWeight = 1.0;
    }
    for (auto &d : outOfTbTrainData) {
      d.sampleWeight = static_cast<float>(outOfTbWeight);
    }
    trainDs.decisions.reserve(nTot);
    for (auto &d : outOfTbTrainData) {
      trainDs.decisions.push_back(std::move(d));
    }
    outOfTbTrainData.clear();
    outOfTbTrainData.shrink_to_fit();
  }

  const double sampSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tSamp).count();
  if (isNnbTb) {
    printf("Sampled NNB distillation (E[V_tb(0)]=%.4f) in %.2fs:\n"
           "  train=%zu dec (clean=%zu w=%.3f, games=%d, parentInTb=%zu, rank=%zu, supChild=%zu, "
           "termChild=%zu, H>=12=%zu)\n"
           "  val=%zu dec (parentInTb=%zu, rank=%zu, H>=12=%zu)\n",
           tbEmptyVal, sampSec, trainDs.decisions.size(), cleanTrainCount, cleanWeight,
           nnbTrStats.gamesSimulated, nnbTrStats.parentInTb, nnbTrStats.withRanking,
           nnbTrStats.supervisedChildren, nnbTrStats.terminalChildren,
           nnbTrStats.highHeightDecisions, nnbValStats.decisions, nnbValStats.parentInTb,
           nnbValStats.withRanking, nnbValStats.highHeightDecisions);
  } else {
    printf("Sampled train=%zu (clean=%zu w=%.3f, steps=%llu skipped=%llu) | val=%zu in %.2fs\n",
           trainDs.decisions.size(), cleanTrainCount, cleanWeight,
           static_cast<unsigned long long>(trainDs.totalSteps),
           static_cast<unsigned long long>(trainDs.skippedIncomplete), valDs.decisions.size(),
           sampSec);
  }
  if (!outOfTbTeacherPath.empty()) {
    printf(
        "  outOfTbTeacher (%s, outOfTbFrac=%.2f, w=%.3f, selectBestOnVal=false): train=%zu val=%zu "
        "(T1=%zu T2=%zu T3=%zu T4=%zu, rolloutRanked=%zu, supChild=%zu)\n",
        das::outOfTbRankSourceName(outOfTbRankSource), outOfTbFrac, outOfTbWeight,
        outOfTbStats.trainCount, outOfTbStats.valCount, outOfTbStats.tierCounts[1],
        outOfTbStats.tierCounts[2], outOfTbStats.tierCounts[3], outOfTbStats.tierCounts[4],
        outOfTbStats.rolloutRankedCount, outOfTbStats.totalSupervisedChildren);
  }
  if (!outOfTbValTeacherPath.empty()) {
    printf("  outOfTbValTeacher (%s): val=%zu (T1=%zu T2=%zu T3=%zu T4=%zu, supChild=%zu)\n",
           outOfTbValTeacherPath.c_str(), outOfTbExtValStats.valCount,
           outOfTbExtValStats.tierCounts[1], outOfTbExtValStats.tierCounts[2],
           outOfTbExtValStats.tierCounts[3], outOfTbExtValStats.tierCounts[4],
           outOfTbExtValStats.totalSupervisedChildren);
  }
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

  if (trainDs.decisions.empty()) {
    fprintf(stderr, "Error: sampled 0 training decisions\n");
    return 1;
  }

  const int inDim = das::nnInputDimForFeatureVersion(trainCfg.featureVersion);
  const size_t nParams =
      das::TinyDasNet::totalParams(inDim, trainCfg.h1, trainCfg.h2, trainCfg.outDim);
  printf("Training TinyDasNet (%dx%dx%d -> %d, %s, %s, fv=%u, L%d, %zu params, %.1f KB, epochs=%d, "
         "bs=%d, lr=%.1e, T=%.3f, delta=%.3f, overW=%.2f, vw=%.1f, cvw=%.1f, rw=%.1f, "
         "selectBest=%d)...\n",
         inDim, trainCfg.h1, trainCfg.h2, trainCfg.outDim,
         nnFormatTag(trainCfg.playMode, trainCfg.isHorizonNormalized, trainCfg.isFhRawPoints),
         das::inputSpeedName(trainCfg.inputSpeed), trainCfg.featureVersion, tbLevel, nParams,
         static_cast<double>(nParams * sizeof(float)) / 1024.0, trainCfg.epochs, trainCfg.batchSize,
         trainCfg.lr, trainCfg.temperature, trainCfg.huberDelta, trainCfg.overestWeight,
         trainCfg.valWeight, trainCfg.childValWeight, trainCfg.rankWeight,
         trainCfg.selectBestOnVal ? 1 : 0);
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
  printf("DONE train_nn_20row -> %s (%s, fv=%u, L%u, %dx%dx%d -> %d, %zu params, total=%.2fs)\n",
         outPath.c_str(), nnFormatTag(trained), trained.featureVersion,
         static_cast<unsigned>(trained.trainedLevel), trained.inDim, trained.h1, trained.h2,
         trained.outDim, trained.params.size(), totalSec);

  if (isFhTb && !valDs.decisions.empty()) {
    const das::NnSplitEvalMetrics20 splitVal = das::evaluateNnSplitOnDecisions20(
        trained, valDs.decisions, trainCfg.gamma, fhSampleCfg.endgameStartLine, trainCfg.numThreads,
        trainCfg.discountMode, trainCfg.overestWeight);
    if (isAsym) {
      printf("  Final val: MAE=%.4f | RMSE=%.4f | asymMAE=%.4f | top1=%.2f%% | regret=%.4f\n",
             splitVal.overall.valMae, splitVal.overall.valRmse, splitVal.overall.valAsymMae,
             splitVal.overall.top1ExactPct, splitVal.overall.meanRegret);
    } else {
      printf("  Final val: MAE=%.4f | RMSE=%.4f | top1=%.2f%% | regret=%.4f\n",
             splitVal.overall.valMae, splitVal.overall.valRmse, splitVal.overall.top1ExactPct,
             splitVal.overall.meanRegret);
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
  } else if (!valDs.decisions.empty()) {
    std::unique_ptr<das::detail::PersistentWorkerPool> evalPool;
    if (trainCfg.numThreads > 1 && valDs.decisions.size() >= 256U) {
      evalPool = std::make_unique<das::detail::PersistentWorkerPool>(trainCfg.numThreads);
    }
    const das::NnEvalMetrics20 finalVal =
        das::evaluateNnOnDecisions20(trained, valDs.decisions, trainCfg.gamma, evalPool.get(),
                                     trainCfg.discountMode, trainCfg.overestWeight);
    if (isAsym) {
      printf("  Final val: MAE=%.4f | RMSE=%.4f | asymMAE=%.4f | top1=%.2f%% | regret=%.4f\n",
             finalVal.valMae, finalVal.valRmse, finalVal.valAsymMae, finalVal.top1ExactPct,
             finalVal.meanRegret);
    } else {
      printf("  Final val: MAE=%.4f | RMSE=%.4f | top1=%.2f%% | regret=%.4f\n", finalVal.valMae,
             finalVal.valRmse, finalVal.top1ExactPct, finalVal.meanRegret);
    }
  }

  if (!valDs.decisions.empty()) {
    const das::NnCalibrationStats20 cal =
        das::evaluateNnCalibration20(trained, valDs.decisions, trainCfg.numThreads);
    auto printCal = [](const char *label, const das::NnCalibrationGroup20 &g) {
      if (g.outputs == 0) {
        return;
      }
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

  if (isFhTb) {
    const int fhMidLines = fhMinLines + (fhMaxLines - fhMinLines) / 2;
    const int probeLines[3] = {fhMinLines, fhMidLines, fhMaxLines};
    for (int i = 0; i < 3; ++i) {
      if (i > 0 && probeLines[i] == probeLines[i - 1]) {
        continue;
      }
      float fhProbeHorizon[das::NN_HORIZON_DIM] = {};
      das::fillFhHorizonFeatures(probeLines[i], fhTerminalLines, fhProbeHorizon);
      char suffix[32];
      snprintf(suffix, sizeof(suffix), "L=%d", probeLines[i]);
      das::printOodProbes(trained, fhProbeHorizon, suffix);
    }
  } else {
    das::printOodProbes(trained);
  }

  if (!outOfTbValData.empty()) {
    const auto drep =
        das::evaluateOutOfTbTeacherSplit(trained, outOfTbValData, outOfTbValTiers, trainCfg.gamma,
                                         trainCfg.discountMode, trainCfg.numThreads);
    printf("OutOfTbVal ALL (%zu dec, %zu ch): childMAE=%.4f RMSE=%.4f bias=%+.4f top1=%.2f%% "
           "regret=%.4f\n",
           drep.all.decisions, drep.all.children, drep.all.childMae, drep.all.childRmse,
           drep.all.childBias, drep.all.top1Pct, drep.all.meanRegret);
    for (int t = 1; t <= static_cast<int>(das::OUT_OF_TB_MAX_TIER); ++t) {
      if (drep.tier[t].children > 0 || drep.tier[t].decisions > 0) {
        printf("  OutOfTbVal T%d (%zu dec, %zu ch): childMAE=%.4f bias=%+.4f top1=%.2f%% "
               "regret=%.4f\n",
               t, drep.tier[t].decisions, drep.tier[t].children, drep.tier[t].childMae,
               drep.tier[t].childBias, drep.tier[t].top1Pct, drep.tier[t].meanRegret);
      }
    }
  }
  return 0;
}
