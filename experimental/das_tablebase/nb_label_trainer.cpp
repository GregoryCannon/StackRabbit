// nb_label_trainer.cpp — Next-Box stationary (SRNNV001) PPI & Mixed Clean Distillation trainer.
//
// Two mutually exclusive modes:
//   1. PPI Imitation-Rank mode (no --tb):
//      Trains an SRNNV001 net (typically warm-started from a strong walker) on per-piece
//      (board, curPiece) playout labels (--labels) + optional walker imitation rank groups
//      (--rank), validated on a disjoint 7-piece playout set (--val-labels).
//   2. Mixed Clean Distillation mode (--tb; incompatible with --rank):
//      Samples on-policy NB TB decisions via sampleDistillDataset20 and merges them with
//      grounded fringe rows sourced from --labels (excluding A_intb when --fringe-exclude-a=1).
//      When --fringe-nn=PATH is provided, each fringe board is labeled across all 7 piece heads
//      with plain reads of that audit-passing net (smooth 7-head fringe persistence). Otherwise,
//      single-slot playout targets from --labels are used directly.
//
// Build (repo root):
//   clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
//     experimental/das_tablebase/nb_label_trainer.cpp -o build/nb_label_trainer

#include "cli_utils_20row.hpp"
#include "nb_ppi_common.hpp"
#include "nnue_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

struct Args {
  std::string labelsPath;
  std::string valLabelsPath;
  std::string rankPath;
  std::string initNnPath;
  std::string outPath;
  std::string tbPath;
  std::string guideNnPath;
  std::string fringeNnPath;
  int h1 = 256;
  int h2 = 64;
  uint32_t featureVersion = das::NN_FEATURE_VERSION_V3;
  int epochs = 50;
  int batchSize = 256;
  double lr = 5.0e-4;
  double minLr = 3.0e-5;
  double weightDecay = 1.5e-4;
  double valWeight = 3.0;
  double childValWeight = 3.0;
  double rankWeight = 1.5;
  double huberDelta = 1.5;
  double overestWeight = 1.0;
  double temperature = 0.35;
  bool selectBestOnVal = false;
  bool hasHuberDelta = false;
  bool hasLr = false;
  bool hasMinLr = false;
  bool hasEpochs = false;
  // Mixed clean distillation options (--tb required)
  double fringeFrac = 0.15;
  bool fringeExcludeA = true;
  int games = 20000;
  int maxDecisions = 1000000;
  int valDecisions = 15000;
  double recoverFrac = 0.25;
  double recoverEps = 0.08;
  double dangerFrac = 0.15;
  double dangerEps = 0.35;
  double rolloutMargin = 0.20;
  uint64_t seed = 82000000ULL;
  int threads = 10;
};

void printUsage(FILE *f, const char *prog) {
  fprintf(
      f,
      "Usage: %s --labels=TRAIN.tsv[,TRAIN2.tsv,...] --out=NN.bin [options]\n"
      "  --labels=PATH[,...]    One or more single-slot (board,curPiece) playout labels TSVs\n"
      "  --val-labels=PATH      Disjoint 7-piece val TSV (required w/o --tb; optional w/ --tb)\n"
      "  --rank=PATH            Optional walker imitation rank TSV (mutually exclusive w/ --tb)\n"
      "  --init-nn=PATH         Optional warm-start SRNNV001 net\n"
      "  --out=PATH             Output SRNNV001 net path\n"
      "  --tb=PATH              Mixed clean distillation mode: sample NB TB decisions\n"
      "  --guide-nn=PATH        (--tb only) Optional sampler guide NNUE\n"
      "  --fringe-nn=PATH       (--tb only) Label fringe boards w/ 7-head plain reads of this NN\n"
      "  --fringe-frac=F        (--tb only) Effective value-weight share for fringe (default "
      "0.15)\n"
      "  --fringe-exclude-a=0|1 (--tb only) Exclude A_intb rows from fringe pool (default 1)\n"
      "  --games=N              (--tb only, default 20000)\n"
      "  --max-decisions=N      (--tb only, default 1000000)\n"
      "  --val-decisions=N      (--tb only, default 15000)\n"
      "  --danger-frac=F        (--tb only, default 0.15) --danger-eps=F (default 0.35)\n"
      "  --recover-frac=F       (--tb only, default 0.25) --recover-eps=F (default 0.08)\n"
      "  --rollout-margin=F     (--tb only, default 0.20)\n"
      "  --h1=N (256) --h2=N (64) --batch-size=N|--bs=N (256) --weight-decay=F (1.5e-4)\n"
      "  --epochs=N (50 PPI / 45 mixed) --lr=F (5e-4 PPI / 2e-3 mixed) --min-lr=F (3e-5 / 5e-5)\n"
      "  --val-weight=F (3.0) --child-val-weight=F (3.0) --rank-weight=F (1.5)\n"
      "  --huber-delta=F (1.5 PPI / 0.25 mixed) --overest-weight=F (1.0, [1,100]) --temp=F (0.35)\n"
      "  --select-best=0|1 (0) --seed=U64 (82000000) --threads=N (10)\n",
      prog);
}

struct ValRowMeta {
  std::string stratum;
  das::LabeledDecision20 dec;
};

void printPerStratumValCalibration(const das::TinyDasNet &net,
                                   const std::vector<ValRowMeta> &valRows, int gravity,
                                   das::RngMode rngMode) {
  if (valRows.empty())
    return;
  static const char *kStrata[4] = {"A_intb", "B_tb2", "B_dm", "C_crisis"};
  printf("Per-stratum 7-piece val calibration (NN - playout target):\n");
  for (int s = 0; s < 4; ++s) {
    std::vector<double> errs;
    double sumMae = 0.0, sumBias = 0.0, sumPred = 0.0, sumTgt = 0.0;
    for (const auto &vr : valRows) {
      if (vr.stratum != kStrata[s])
        continue;
      float out[das::NUM_PIECES];
      das::nb_ppi::evalNnRow(net, vr.dec.rows.data(), gravity, out);
      double dPred[das::NUM_PIECES], dTgt[das::NUM_PIECES];
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        dPred[p] = static_cast<double>(out[p]);
        dTgt[p] = static_cast<double>(vr.dec.vStar[static_cast<size_t>(p)]);
      }
      const double ePred = das::nb_ppi::expectedStationaryRow(dPred, rngMode);
      const double eTgt = das::nb_ppi::expectedStationaryRow(dTgt, rngMode);
      const double err = ePred - eTgt;
      errs.push_back(err);
      sumPred += ePred;
      sumTgt += eTgt;
      sumBias += err;
      sumMae += std::abs(err);
    }
    if (errs.empty())
      continue;
    std::sort(errs.begin(), errs.end());
    const size_t n = errs.size();
    const double p95 = errs[std::min(n - 1, static_cast<size_t>(0.95 * static_cast<double>(n)))];
    const double p50 = errs[n / 2];
    printf("  %-10s (n=%4zu): pred=%.4f tgt=%.4f | bias=%+.4f MAE=%.4f p50=%+.4f p95pos=%+.4f\n",
           kStrata[s], n, sumPred / n, sumTgt / n, sumBias / n, sumMae / n, p50, p95);
  }
  fflush(stdout);
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;
  using namespace das::nb_ppi;
  Args a;
  std::unordered_set<std::string> seen;
  bool mixedFlagSet = false;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    std::string_view val;
    int iv = 0;
    if (tryPrefix(arg, "--labels=", val)) {
      if (!markUniqueFlag(seen, "--labels") || !parseNonEmptyPath(val, "--labels", a.labelsPath))
        return 1;
    } else if (tryPrefix(arg, "--val-labels=", val)) {
      if (!markUniqueFlag(seen, "--val-labels")
          || !parseNonEmptyPath(val, "--val-labels", a.valLabelsPath))
        return 1;
    } else if (tryPrefix(arg, "--rank=", val)) {
      if (!markUniqueFlag(seen, "--rank") || !parseNonEmptyPath(val, "--rank", a.rankPath))
        return 1;
    } else if (tryPrefix(arg, "--init-nn=", val)) {
      if (!markUniqueFlag(seen, "--init-nn") || !parseNonEmptyPath(val, "--init-nn", a.initNnPath))
        return 1;
    } else if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seen, "--out") || !parseNonEmptyPath(val, "--out", a.outPath))
        return 1;
    } else if (tryPrefix(arg, "--tb=", val)) {
      if (!markUniqueFlag(seen, "--tb") || !parseNonEmptyPath(val, "--tb", a.tbPath))
        return 1;
    } else if (tryPrefix(arg, "--guide-nn=", val)) {
      if (!markUniqueFlag(seen, "--guide-nn")
          || !parseNonEmptyPath(val, "--guide-nn", a.guideNnPath))
        return 1;
      mixedFlagSet = true;
    } else if (tryPrefix(arg, "--fringe-nn=", val)) {
      if (!markUniqueFlag(seen, "--fringe-nn")
          || !parseNonEmptyPath(val, "--fringe-nn", a.fringeNnPath))
        return 1;
      mixedFlagSet = true;
    } else if (tryPrefix(arg, "--fringe-frac=", val)) {
      if (!markUniqueFlag(seen, "--fringe-frac")
          || !parseFlagDouble(val, "--fringe-frac", 0.0, 0.95, true, a.fringeFrac))
        return 1;
      mixedFlagSet = true;
    } else if (tryPrefix(arg, "--fringe-exclude-a=", val)) {
      if (!markUniqueFlag(seen, "--fringe-exclude-a")
          || !parseFlagInt(val, "--fringe-exclude-a", 0, 1, iv))
        return 1;
      a.fringeExcludeA = (iv != 0);
      mixedFlagSet = true;
    } else if (tryPrefix(arg, "--games=", val)) {
      if (!markUniqueFlag(seen, "--games") || !parseFlagInt(val, "--games", 1, 10000000, a.games))
        return 1;
      mixedFlagSet = true;
    } else if (tryPrefix(arg, "--max-decisions=", val)) {
      if (!markUniqueFlag(seen, "--max-decisions")
          || !parseFlagInt(val, "--max-decisions", 1, 50000000, a.maxDecisions))
        return 1;
      mixedFlagSet = true;
    } else if (tryPrefix(arg, "--val-decisions=", val)) {
      if (!markUniqueFlag(seen, "--val-decisions")
          || !parseFlagInt(val, "--val-decisions", 1, 5000000, a.valDecisions))
        return 1;
      mixedFlagSet = true;
    } else if (tryPrefix(arg, "--danger-frac=", val)) {
      if (!markUniqueFlag(seen, "--danger-frac")
          || !parseFlagDouble(val, "--danger-frac", 0.0, 1.0, false, a.dangerFrac))
        return 1;
      mixedFlagSet = true;
    } else if (tryPrefix(arg, "--danger-eps=", val)) {
      if (!markUniqueFlag(seen, "--danger-eps")
          || !parseFlagDouble(val, "--danger-eps", 0.0, 1.0, false, a.dangerEps))
        return 1;
      mixedFlagSet = true;
    } else if (tryPrefix(arg, "--recover-frac=", val)) {
      if (!markUniqueFlag(seen, "--recover-frac")
          || !parseFlagDouble(val, "--recover-frac", 0.0, 1.0, false, a.recoverFrac))
        return 1;
      mixedFlagSet = true;
    } else if (tryPrefix(arg, "--recover-eps=", val)) {
      if (!markUniqueFlag(seen, "--recover-eps")
          || !parseFlagDouble(val, "--recover-eps", 0.0, 1.0, false, a.recoverEps))
        return 1;
      mixedFlagSet = true;
    } else if (tryPrefix(arg, "--rollout-margin=", val)) {
      if (!markUniqueFlag(seen, "--rollout-margin")
          || !parseFlagDouble(val, "--rollout-margin", 0.0, 100.0, false, a.rolloutMargin))
        return 1;
      mixedFlagSet = true;
    } else if (tryPrefix(arg, "--h1=", val)) {
      if (!markUniqueFlag(seen, "--h1")
          || !parseFlagInt(val, "--h1", 1, das::NN_MAX_HIDDEN_DIM, a.h1))
        return 1;
    } else if (tryPrefix(arg, "--h2=", val)) {
      if (!markUniqueFlag(seen, "--h2")
          || !parseFlagInt(val, "--h2", 1, das::NN_MAX_HIDDEN_DIM, a.h2))
        return 1;
    } else if (tryPrefix(arg, "--epochs=", val)) {
      if (!markUniqueFlag(seen, "--epochs") || !parseFlagInt(val, "--epochs", 1, 10000, a.epochs))
        return 1;
      a.hasEpochs = true;
    } else if (tryPrefix(arg, "--batch-size=", val) || tryPrefix(arg, "--bs=", val)) {
      if (!markUniqueFlag(seen, "--batch-size")
          || !parseFlagInt(val, "--batch-size", 1, 65536, a.batchSize))
        return 1;
    } else if (tryPrefix(arg, "--lr=", val)) {
      if (!markUniqueFlag(seen, "--lr") || !parseFlagDouble(val, "--lr", 0.0, 1.0, true, a.lr))
        return 1;
      a.hasLr = true;
    } else if (tryPrefix(arg, "--min-lr=", val)) {
      if (!markUniqueFlag(seen, "--min-lr")
          || !parseFlagDouble(val, "--min-lr", 0.0, 1.0, true, a.minLr))
        return 1;
      a.hasMinLr = true;
    } else if (tryPrefix(arg, "--weight-decay=", val)) {
      if (!markUniqueFlag(seen, "--weight-decay")
          || !parseFlagDouble(val, "--weight-decay", 0.0, 1.0, false, a.weightDecay))
        return 1;
    } else if (tryPrefix(arg, "--val-weight=", val)) {
      if (!markUniqueFlag(seen, "--val-weight")
          || !parseFlagDouble(val, "--val-weight", 0.0, 1000.0, false, a.valWeight))
        return 1;
    } else if (tryPrefix(arg, "--child-val-weight=", val)) {
      if (!markUniqueFlag(seen, "--child-val-weight")
          || !parseFlagDouble(val, "--child-val-weight", 0.0, 1000.0, false, a.childValWeight))
        return 1;
    } else if (tryPrefix(arg, "--rank-weight=", val)) {
      if (!markUniqueFlag(seen, "--rank-weight")
          || !parseFlagDouble(val, "--rank-weight", 0.0, 1000.0, false, a.rankWeight))
        return 1;
    } else if (tryPrefix(arg, "--huber-delta=", val)) {
      if (!markUniqueFlag(seen, "--huber-delta")
          || !parseFlagDouble(val, "--huber-delta", 0.0, 1000.0, true, a.huberDelta))
        return 1;
      a.hasHuberDelta = true;
    } else if (tryPrefix(arg, "--overest-weight=", val)) {
      if (!markUniqueFlag(seen, "--overest-weight")
          || !parseFlagDouble(val, "--overest-weight", 1.0, 100.0, false, a.overestWeight))
        return 1;
    } else if (tryPrefix(arg, "--temp=", val)) {
      if (!markUniqueFlag(seen, "--temp")
          || !parseFlagDouble(val, "--temp", 0.0, 100.0, true, a.temperature))
        return 1;
    } else if (tryPrefix(arg, "--select-best=", val)) {
      if (!markUniqueFlag(seen, "--select-best") || !parseFlagInt(val, "--select-best", 0, 1, iv))
        return 1;
      a.selectBestOnVal = (iv != 0);
    } else if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seen, "--seed")
          || !parseFlagInt<uint64_t>(val, "--seed", 0ULL, std::numeric_limits<uint64_t>::max(),
                                     a.seed))
        return 1;
    } else if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seen, "--threads") || !parseFlagInt(val, "--threads", 1, 256, a.threads))
        return 1;
    } else {
      fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
      return 1;
    }
  }

  const bool mixedMode = !a.tbPath.empty();
  if (a.labelsPath.empty() || a.outPath.empty()) {
    fprintf(stderr, "Error: --labels and --out are required\n");
    return 1;
  }
  if (mixedFlagSet && !mixedMode) {
    fprintf(stderr, "Error: mixed-mode flags require --tb\n");
    return 1;
  }
  if (mixedMode && !a.rankPath.empty()) {
    fprintf(stderr,
            "Error: --tb (mixed distillation) and --rank (PPI imitation) are mutually exclusive\n");
    return 1;
  }
  if (!mixedMode && a.valLabelsPath.empty()) {
    fprintf(stderr, "Error: --val-labels is required in PPI mode (when --tb is omitted)\n");
    return 1;
  }
  if (mixedMode && (a.recoverFrac + a.dangerFrac > 1.0 + 1e-12)) {
    fprintf(stderr, "Error: --recover-frac + --danger-frac must be <= 1.0\n");
    return 1;
  }

  if (mixedMode) {
    if (!a.hasHuberDelta)
      a.huberDelta = 0.25;
    if (!a.hasLr)
      a.lr = 2.0e-3;
    if (!a.hasMinLr)
      a.minLr = 5.0e-5;
    if (!a.hasEpochs)
      a.epochs = 45;
  } else {
    if (!a.hasHuberDelta)
      a.huberDelta = 1.5;
    if (!a.hasLr)
      a.lr = 5.0e-4;
    if (!a.hasMinLr)
      a.minLr = 3.0e-5;
    if (!a.hasEpochs)
      a.epochs = 50;
  }
  if (a.minLr > a.lr) {
    fprintf(stderr, "Error: --min-lr (%.6g) must be <= --lr (%.6g)\n", a.minLr, a.lr);
    return 1;
  }

  std::string err;
  if (!ensureParentDirAndWritable(a.outPath, &err)) {
    fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }

  const auto tStart = Clock::now();

  // Optional warm-start NN.
  das::TinyDasNet warm;
  const bool warmStart = !a.initNnPath.empty();
  if (warmStart) {
    if (!warm.loadForMode(a.initNnPath, das::PlayMode::NextBox, &err)) {
      fprintf(stderr, "Error loading --init-nn: %s\n", err.c_str());
      return 1;
    }
    if (warm.isFiniteHorizon() || warm.outDim != das::NUM_PIECES) {
      fprintf(stderr, "Error: --init-nn must be stationary 7-output NextBox SRNNV001\n");
      return 1;
    }
    if (warm.h1 != a.h1 || warm.h2 != a.h2 || warm.featureVersion != a.featureVersion) {
      fprintf(stderr, "Error: --init-nn arch/fv mismatch (%dx%d fv=%u vs %dx%d fv=%u)\n", warm.h1,
              warm.h2, warm.featureVersion, a.h1, a.h2, a.featureVersion);
      return 1;
    }
  }

  // Optional fringe plain-read labeler NN (mixed mode).
  das::TinyDasNet fringeNn;
  const bool useFringeNn = !a.fringeNnPath.empty();
  if (useFringeNn) {
    if (!fringeNn.loadForMode(a.fringeNnPath, das::PlayMode::NextBox, &err)) {
      fprintf(stderr, "Error loading --fringe-nn: %s\n", err.c_str());
      return 1;
    }
    if (fringeNn.isFiniteHorizon() || fringeNn.outDim != das::NUM_PIECES) {
      fprintf(stderr, "Error: --fringe-nn must be stationary 7-output NextBox SRNNV001\n");
      return 1;
    }
  }

  // Parse train labels TSV (strict provenance + strict row parsing).
  Provenance prov{};
  std::vector<das::LabeledDecision20> train;
  long skippedA = 0;
  {
    std::vector<std::string> labelPaths;
    size_t pos = 0;
    while (pos <= a.labelsPath.size()) {
      const size_t comma = a.labelsPath.find(',', pos);
      const std::string tok = (comma == std::string::npos) ? a.labelsPath.substr(pos)
                                                           : a.labelsPath.substr(pos, comma - pos);
      if (tok.empty()) {
        fprintf(stderr, "Error: empty path token in --labels=%s\n", a.labelsPath.c_str());
        return 1;
      }
      labelPaths.push_back(tok);
      if (comma == std::string::npos)
        break;
      pos = comma + 1;
    }

    for (size_t fi = 0; fi < labelPaths.size(); ++fi) {
      const std::string &curLabelPath = labelPaths[fi];
      std::ifstream in(curLabelPath);
      if (!in.is_open()) {
        fprintf(stderr, "Error: cannot open --labels %s\n", curLabelPath.c_str());
        return 1;
      }
      std::string line;
      if (!std::getline(in, line)) {
        fprintf(stderr, "Error: empty --labels file %s\n", curLabelPath.c_str());
        return 1;
      }
      stripTrailingCR(line);
      if (line.find("mean_return_teq") == std::string::npos) {
        fprintf(stderr, "Error: %s does not look like an nb_playout_labeler train TSV\n",
                curLabelPath.c_str());
        return 1;
      }
      Provenance fprov{};
      while (in.peek() == '#') {
        std::getline(in, line);
        parseProvenanceLine(line, "nb_ppi_train", fprov);
      }
      if (!fprov.valid) {
        fprintf(stderr, "Error: missing or invalid nb_ppi_train provenance stamp in %s\n",
                curLabelPath.c_str());
        return 1;
      }
      if (fi == 0) {
        prov = fprov;
        if (warmStart
            && (!das::nnLevelMatches(warm, prov.level)
                || warm.rngMode != prov.rng
                || warm.inputSpeed != prov.speed)) {
          fprintf(stderr, "Error: --init-nn metadata mismatches labels provenance\n");
          return 1;
        }
        if (useFringeNn
            && (!das::nnLevelMatches(fringeNn, prov.level)
                || fringeNn.rngMode != prov.rng
                || fringeNn.inputSpeed != prov.speed)) {
          fprintf(stderr, "Error: --fringe-nn metadata mismatches labels provenance\n");
          return 1;
        }
      } else if (fprov.level != prov.level
                 || fprov.speed != prov.speed
                 || fprov.rng != prov.rng
                 || fprov.disc != prov.disc
                 || std::abs(fprov.gamma - prov.gamma) > 1e-12) {
        fprintf(stderr,
                "Error: provenance mismatch between %s (L%d %s %s %s g=%.5f) and %s "
                "(L%d %s %s %s g=%.5f)\n",
                curLabelPath.c_str(), fprov.level, das::inputSpeedName(fprov.speed),
                das::rngModeName(fprov.rng), das::discountModeName(fprov.disc), fprov.gamma,
                labelPaths[0].c_str(), prov.level, das::inputSpeedName(prov.speed),
                das::rngModeName(prov.rng), das::discountModeName(prov.disc), prov.gamma);
        return 1;
      }

      const int grav = (prov.level == 18) ? das::GRAVITY_L18 : das::GRAVITY_L19;
      long lineNum = 0;
      while (std::getline(in, line)) {
        ++lineNum;
        stripTrailingCR(line);
        if (line.empty())
          continue;
        std::istringstream ss(line);
        std::string stratum, keyHex, tokP, tokRet;
        if (!std::getline(ss, stratum, '\t')
            || !std::getline(ss, keyHex, '\t')
            || !std::getline(ss, tokP, '\t')
            || !std::getline(ss, tokRet, '\t')) {
          fprintf(stderr, "Error: malformed row %ld in %s\n", lineNum, curLabelPath.c_str());
          return 1;
        }
        if (mixedMode && a.fringeExcludeA && stratum == "A_intb") {
          ++skippedA;
          continue;
        }
        int curP = 0;
        double ret = 0.0;
        uint16_t rows[das::BOARD_ROWS];
        if (!parseHexBoardToRows(keyHex, rows)
            || !parseStrictInt(tokP, curP)
            || curP < 0
            || curP >= das::NUM_PIECES
            || !parseStrictDouble(tokRet, ret)
            || !std::isfinite(ret)) {
          fprintf(stderr, "Error: invalid key/piece/value at row %ld in %s\n", lineNum,
                  curLabelPath.c_str());
          return 1;
        }

        das::LabeledDecision20 d{};
        std::memcpy(d.rows.data(), rows, sizeof(uint16_t) * das::BOARD_ROWS);
        d.curPiece = curP;
        d.nextPiece = curP;
        d.lineCount = -1;
        d.hasRankingSignal = false;
        d.vStarDim = das::NUM_PIECES;
        d.sampleWeight = 1.0f;
        if (useFringeNn) {
          // 7-head plain reads of the audit-passing PPI net (smooth fringe persistence).
          float nnRow[das::NUM_PIECES];
          evalNnRow(fringeNn, rows, grav, nnRow);
          d.boardInTb = true;
          for (int p = 0; p < das::NUM_PIECES; ++p) {
            d.vStar[static_cast<size_t>(p)] = nnRow[p];
          }
        } else {
          // Direct single-slot playout target on output head curP.
          d.boardInTb = false;
          das::LabeledMoveCand20 mv{};
          std::memcpy(mv.afterRows.data(), rows, sizeof(uint16_t) * das::BOARD_ROWS);
          mv.linesCleared = 0;
          mv.outIdx = static_cast<uint8_t>(curP);
          mv.superviseChildVal = true;
          mv.childValTarget = ret;
          d.moves.push_back(mv);
        }
        train.push_back(std::move(d));
      }
    }
  }
  const size_t labelTrainCount = train.size();
  if (labelTrainCount == 0) {
    fprintf(stderr, "Error: zero valid label rows loaded from %s\n", a.labelsPath.c_str());
    return 1;
  }

  // Parse disjoint 7-piece validation labels (if provided).
  std::vector<ValRowMeta> valMeta;
  std::vector<das::LabeledDecision20> val;
  if (!a.valLabelsPath.empty()) {
    std::ifstream vin(a.valLabelsPath);
    if (!vin.is_open()) {
      fprintf(stderr, "Error: cannot open --val-labels %s\n", a.valLabelsPath.c_str());
      return 1;
    }
    std::string line;
    if (!std::getline(vin, line)) {
      fprintf(stderr, "Error: empty --val-labels %s\n", a.valLabelsPath.c_str());
      return 1;
    }
    stripTrailingCR(line);
    if (line.find("v0\tv1") == std::string::npos) {
      fprintf(stderr, "Error: %s does not look like an nb_playout_labeler 7-piece val TSV\n",
              a.valLabelsPath.c_str());
      return 1;
    }
    Provenance vprov{};
    while (vin.peek() == '#') {
      std::getline(vin, line);
      parseProvenanceLine(line, "nb_ppi_val7", vprov);
    }
    if (!vprov.valid
        || vprov.level != prov.level
        || vprov.speed != prov.speed
        || vprov.rng != prov.rng
        || vprov.disc != prov.disc
        || std::abs(vprov.gamma - prov.gamma) > 1e-12) {
      fprintf(stderr, "Error: --val-labels provenance mismatch vs --labels\n");
      return 1;
    }
    long lineNum = 0;
    while (std::getline(vin, line)) {
      ++lineNum;
      stripTrailingCR(line);
      if (line.empty())
        continue;
      std::istringstream ss(line);
      std::string stratum, keyHex, tok;
      if (!std::getline(ss, stratum, '\t') || !std::getline(ss, keyHex, '\t')) {
        fprintf(stderr, "Error: malformed row %ld in %s\n", lineNum, a.valLabelsPath.c_str());
        return 1;
      }
      uint16_t rows[das::BOARD_ROWS];
      if (!parseHexBoardToRows(keyHex, rows)) {
        fprintf(stderr, "Error: invalid key at row %ld in %s\n", lineNum, a.valLabelsPath.c_str());
        return 1;
      }
      das::LabeledDecision20 d{};
      std::memcpy(d.rows.data(), rows, sizeof(uint16_t) * das::BOARD_ROWS);
      d.lineCount = -1;
      d.boardInTb = true;
      d.hasRankingSignal = false;
      d.vStarDim = das::NUM_PIECES;
      d.sampleWeight = 1.0f;
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        double vp = 0.0;
        if (!std::getline(ss, tok, '\t') || !parseStrictDouble(tok, vp) || !std::isfinite(vp)) {
          fprintf(stderr, "Error: invalid v%d at row %ld in %s\n", p, lineNum,
                  a.valLabelsPath.c_str());
          return 1;
        }
        d.vStar[static_cast<size_t>(p)] = static_cast<float>(vp);
      }
      valMeta.push_back({stratum, d});
      val.push_back(std::move(d));
    }
    if (val.empty()) {
      fprintf(stderr, "Error: zero valid validation rows loaded from %s\n",
              a.valLabelsPath.c_str());
      return 1;
    }
  }

  // Parse walker imitation rank groups (PPI mode only; --tb + --rank rejected above).
  long rankGroupsLoaded = 0, rankCandsLoaded = 0;
  if (!a.rankPath.empty()) {
    std::ifstream rin(a.rankPath);
    if (!rin.is_open()) {
      fprintf(stderr, "Error: cannot open --rank %s\n", a.rankPath.c_str());
      return 1;
    }
    std::string line;
    if (!std::getline(rin, line)) {
      fprintf(stderr, "Error: empty --rank file %s\n", a.rankPath.c_str());
      return 1;
    }
    stripTrailingCR(line);
    if (line.find("true_q") == std::string::npos) {
      fprintf(stderr, "Error: %s does not look like an nb_playout_labeler rank TSV\n",
              a.rankPath.c_str());
      return 1;
    }
    Provenance rprov{};
    while (rin.peek() == '#') {
      std::getline(rin, line);
      parseProvenanceLine(line, "nb_ppi_rank", rprov);
    }
    if (!rprov.valid
        || rprov.level != prov.level
        || rprov.speed != prov.speed
        || rprov.rng != prov.rng
        || rprov.disc != prov.disc
        || std::abs(rprov.gamma - prov.gamma) > 1e-12) {
      fprintf(stderr, "Error: --rank provenance mismatch vs --labels\n");
      return 1;
    }
    struct RawRankRow {
      das::RawBoard25 rootBoard{};
      int curPiece = 0;
      int nextPiece = 0;
      das::RawBoard25 childBoard{};
      int lc = 0;
      double trueQ = 0.0;
    };
    std::vector<RawRankRow> rrows;
    long lineNum = 0;
    while (std::getline(rin, line)) {
      ++lineNum;
      stripTrailingCR(line);
      if (line.empty())
        continue;
      std::istringstream ss(line);
      RawRankRow r;
      std::string tokRoot, tokCur, tokNext, tokIdx, tokChild, tokLc, tokQ;
      if (!std::getline(ss, tokRoot, '\t')
          || !std::getline(ss, tokCur, '\t')
          || !std::getline(ss, tokNext, '\t')
          || !std::getline(ss, tokIdx, '\t')
          || !std::getline(ss, tokChild, '\t')
          || !std::getline(ss, tokLc, '\t')
          || !std::getline(ss, tokQ, '\t')) {
        fprintf(stderr, "Error: malformed rank row %ld in %s\n", lineNum, a.rankPath.c_str());
        return 1;
      }
      uint16_t tmpRoot[das::BOARD_ROWS], tmpChild[das::BOARD_ROWS];
      if (!parseHexBoardToRows(tokRoot, tmpRoot)
          || !parseStrictInt(tokCur, r.curPiece)
          || r.curPiece < 0
          || r.curPiece >= das::NUM_PIECES
          || !parseStrictInt(tokNext, r.nextPiece)
          || r.nextPiece < 0
          || r.nextPiece >= das::NUM_PIECES
          || !parseHexBoardToRows(tokChild, tmpChild)
          || !parseStrictInt(tokLc, r.lc)
          || r.lc < 0
          || r.lc > 4
          || !parseStrictDouble(tokQ, r.trueQ)
          || !std::isfinite(r.trueQ)) {
        fprintf(stderr, "Error: invalid field at rank row %ld in %s\n", lineNum,
                a.rankPath.c_str());
        return 1;
      }
      r.rootBoard = das::encodeRawBoard25(tmpRoot);
      r.childBoard = das::encodeRawBoard25(tmpChild);
      rrows.push_back(r);
    }
    size_t i = 0;
    while (i < rrows.size()) {
      size_t j = i + 1;
      while (j < rrows.size()
             && rrows[j].rootBoard == rrows[i].rootBoard
             && rrows[j].curPiece == rrows[i].curPiece
             && rrows[j].nextPiece == rrows[i].nextPiece) {
        ++j;
      }
      if (j - i >= 2) {
        uint16_t rootRows[das::BOARD_ROWS];
        das::decodeRawBoard25(rrows[i].rootBoard, rootRows);
        das::LabeledDecision20 d{};
        std::memcpy(d.rows.data(), rootRows, sizeof(uint16_t) * das::BOARD_ROWS);
        d.curPiece = rrows[i].curPiece;
        d.nextPiece = rrows[i].nextPiece;
        d.lineCount = -1;
        d.boardInTb = false;
        d.hasRankingSignal = true;
        d.vStarDim = das::NUM_PIECES;
        d.sampleWeight = 1.0f;
        for (size_t k = i; k < j; ++k) {
          uint16_t cRows[das::BOARD_ROWS];
          das::decodeRawBoard25(rrows[k].childBoard, cRows);
          das::LabeledMoveCand20 mv{};
          std::memcpy(mv.afterRows.data(), cRows, sizeof(uint16_t) * das::BOARD_ROWS);
          mv.linesCleared = static_cast<uint8_t>(rrows[k].lc);
          mv.outIdx = static_cast<uint8_t>(rrows[i].nextPiece);
          mv.superviseChildVal = false;
          mv.qStar = rrows[k].trueQ;
          d.moves.push_back(mv);
        }
        rankCandsLoaded += static_cast<long>(d.moves.size());
        ++rankGroupsLoaded;
        train.push_back(std::move(d));
      }
      i = j;
    }
    if (rankGroupsLoaded == 0) {
      fprintf(stderr, "Error: zero valid rank groups loaded from %s\n", a.rankPath.c_str());
      return 1;
    }
  }

  // Mixed Clean Distillation mode: sample NB TB decisions & weight fringe rows to achieve the
  // requested effective value-Huber gradient share (--fringe-frac).
  if (mixedMode) {
    das::IndexedDasTablebase tb;
    if (!tb.open(a.tbPath, &err)) {
      fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
      return 1;
    }
    if (tb.level() != prov.level
        || tb.inputSpeed() != prov.speed
        || tb.rngMode() != prov.rng
        || tb.discountMode() != prov.disc
        || std::abs(tb.gamma() - prov.gamma) > 1e-12) {
      fprintf(stderr, "Error: --tb metadata mismatches --labels provenance\n");
      return 1;
    }
    das::TinyDasNet guide;
    const bool hasGuide = !a.guideNnPath.empty();
    if (hasGuide) {
      if (!guide.loadForMode(a.guideNnPath, das::PlayMode::NextBox, &err)) {
        fprintf(stderr, "Error loading --guide-nn: %s\n", err.c_str());
        return 1;
      }
      if (!das::nnLevelMatches(guide, prov.level)
          || guide.rngMode != prov.rng
          || guide.inputSpeed != prov.speed
          || guide.isFiniteHorizon()
          || guide.outDim != das::NUM_PIECES) {
        fprintf(stderr, "Error: --guide-nn incompatible with --tb\n");
        return 1;
      }
    }

    das::DistillSampleConfig20 scfg{};
    scfg.numGames = a.games;
    scfg.maxDecisions = a.maxDecisions;
    scfg.recoverFrac = a.recoverFrac;
    scfg.recoverEpsilon = a.recoverEps;
    scfg.dangerFrac = a.dangerFrac;
    scfg.dangerEpsilon = a.dangerEps;
    scfg.rolloutMargin = a.rolloutMargin;
    scfg.baseSeed = a.seed;
    scfg.numThreads = a.threads;

    printf("Sampling NB TB distillation decisions (games=%d maxDec=%d threads=%d)...\n",
           scfg.numGames, scfg.maxDecisions, scfg.numThreads);
    fflush(stdout);
    auto tbTrainDs = das::sampleDistillDataset20(tb, hasGuide ? &guide : nullptr, scfg);
    das::DistillSampleConfig20 vcfg = scfg;
    vcfg.numGames = std::max(200, scfg.numGames / 8);
    vcfg.maxDecisions = a.valDecisions;
    vcfg.baseSeed = scfg.baseSeed ^ 0xA5A5A5A5A5A5A5A5ULL;
    auto tbValDs = das::sampleDistillDataset20(tb, hasGuide ? &guide : nullptr, vcfg);
    tb.clear();

    const size_t nTb = tbTrainDs.decisions.size();
    const size_t nFringe = labelTrainCount;
    const size_t nTot = nTb + nFringe;
    if (nTb == 0 || tbValDs.decisions.empty()) {
      fprintf(stderr, "Error: TB sampling returned train=%zu val=%zu\n", nTb,
              tbValDs.decisions.size());
      return 1;
    }
    // Each TB decision fires parent + child value Huber (valWeight + childValWeight), while each
    // fringe row fires only parent Huber (if --fringe-nn) or child Huber (if direct single-slot).
    // Compensate by per-sample value weight ratio so fringe carries exact --fringe-frac of total
    // value-Huber gradient mass while preserving unweighted average sampleWeight = 1.0.
    const double tbPerRowVal = a.valWeight + a.childValWeight;
    const double fringePerRowVal = useFringeNn ? a.valWeight : a.childValWeight;
    const double ratio =
        (fringePerRowVal > 0.0 && tbPerRowVal > 0.0) ? (tbPerRowVal / fringePerRowVal) : 1.0;
    const double rawTb = (1.0 - a.fringeFrac) / static_cast<double>(nTb);
    const double rawFringe = (a.fringeFrac * ratio) / static_cast<double>(nFringe);
    const double norm =
        static_cast<double>(nTot)
        / (rawTb * static_cast<double>(nTb) + rawFringe * static_cast<double>(nFringe));
    const double tbW = rawTb * norm;
    const double fringeW = rawFringe * norm;

    for (auto &d : tbTrainDs.decisions)
      d.sampleWeight = static_cast<float>(tbW);
    for (size_t i = 0; i < labelTrainCount; ++i)
      train[i].sampleWeight = static_cast<float>(fringeW);

    train.reserve(train.size() + tbTrainDs.decisions.size());
    for (auto &d : tbTrainDs.decisions)
      train.push_back(std::move(d));
    tbTrainDs.decisions.clear();
    tbTrainDs.decisions.shrink_to_fit();
    val = std::move(tbValDs.decisions);
    printf("Mixed dataset: tbTrain=%zu (w=%.3f) + fringe=%zu (w=%.3f, targetValFrac=%.2f, "
           "source=%s, skippedA=%ld) | tbVal=%zu\n",
           nTb, tbW, nFringe, fringeW, a.fringeFrac,
           useFringeNn ? "7head-fringe-nn" : "direct-1slot", skippedA, val.size());
    fflush(stdout);
  }

  printf("## NB Label Trainer (%s)\n",
         mixedMode ? "mixed TB-distill + grounded fringe" : "PPI imitation-rank");
  printf("  labels=%zu, rankGroups=%ld (cands=%ld), val=%zu\n", labelTrainCount, rankGroupsLoaded,
         rankCandsLoaded, val.size());
  printf("  arch=%dx%dx%d->7 SRNNV001 L%d %s gamma=%.5f [%s] warm=%s\n",
         das::nnInputDimForFeatureVersion(a.featureVersion), a.h1, a.h2, prov.level,
         prov.speed == das::InputSpeed::Hz30 ? "30hz" : "10hz", prov.gamma,
         prov.disc == das::DiscountMode::PerLine ? "line" : "piece", warmStart ? "yes" : "no");
  printf("  epochs=%d bs=%d lr=%.3g->%.3g wd=%.3g delta=%.2f ow=%.2f vw=%.2f cvw=%.2f rw=%.2f "
         "selectBest=%d\n",
         a.epochs, a.batchSize, a.lr, a.minLr, a.weightDecay, a.huberDelta, a.overestWeight,
         a.valWeight, a.childValWeight, a.rankWeight, a.selectBestOnVal ? 1 : 0);
  fflush(stdout);

  das::NnTrainConfig20 cfg{};
  cfg.h1 = a.h1;
  cfg.h2 = a.h2;
  cfg.epochs = a.epochs;
  cfg.batchSize = a.batchSize;
  cfg.lr = a.lr;
  cfg.minLr = a.minLr;
  cfg.weightDecay = a.weightDecay;
  cfg.valWeight = a.valWeight;
  cfg.childValWeight = a.childValWeight;
  cfg.rankWeight = (mixedMode || rankGroupsLoaded > 0) ? a.rankWeight : 0.0;
  cfg.huberDelta = a.huberDelta;
  cfg.overestWeight = a.overestWeight;
  cfg.temperature = a.temperature;
  cfg.gamma = prov.gamma;
  cfg.discountMode = prov.disc;
  cfg.playMode = das::PlayMode::NextBox;
  cfg.featureVersion = a.featureVersion;
  cfg.level = static_cast<uint8_t>(prov.level);
  cfg.inputSpeed = prov.speed;
  cfg.outDim = das::NUM_PIECES;
  cfg.selectBestOnVal = a.selectBestOnVal;
  cfg.seed = a.seed ^ 0x517CC1B727220A95ULL;
  cfg.numThreads = a.threads;
  cfg.verbose = true;

  das::TinyDasNet net;
  try {
    net = das::trainTinyDasNet(train, val, prov.rng, cfg, warmStart ? &warm : nullptr);
  } catch (const std::exception &ex) {
    fprintf(stderr, "Error: trainTinyDasNet failed: %s\n", ex.what());
    return 1;
  }
  if (!net.save(a.outPath, &err)) {
    fprintf(stderr, "Error saving %s: %s\n", a.outPath.c_str(), err.c_str());
    return 1;
  }

  printf("DONE nb_label_trainer -> %s in %.1fs\n", a.outPath.c_str(), secSince(tStart));
  das::printOodProbes(net);
  if (!valMeta.empty()) {
    const int grav = (prov.level == 18) ? das::GRAVITY_L18 : das::GRAVITY_L19;
    printPerStratumValCalibration(net, valMeta, grav, prov.rng);
  }
  fflush(stdout);
  return 0;
}
