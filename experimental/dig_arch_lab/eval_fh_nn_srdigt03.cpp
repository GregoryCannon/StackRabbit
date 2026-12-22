// Evaluates an existing C++ finite-horizon TinyDasNet (e.g., dec5_final.nn.bin SRNNF001) directly
// on a CRN-labeled SRDIGT03 validation dataset for an exact apples-to-apples offline baseline
// against ConvRowTransformer.

#include "experimental/das_tablebase/cli_utils_20row.hpp"
#include "experimental/das_tablebase/out_of_tb_teacher_20row.hpp"
#include "experimental/das_tablebase/tablebase_fh_20row.hpp"
#include "experimental/das_tablebase/tbnn_precompute_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

bool isMessyBoard(const uint16_t rows[das::BOARD_ROWS]) noexcept {
  for (int r = 0; r < 12; ++r) {
    if ((rows[r] & das::FULL_ROW_MASK) != 0U) {
      return true;
    }
  }
  uint32_t covered = 0U;
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    const uint32_t row = static_cast<uint32_t>(rows[r] & das::FULL_ROW_MASK);
    if (((~row) & covered) != 0U) {
      return true;
    }
    covered |= row;
  }
  return false;
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;
  std::string fhTbPath;
  std::string fhNnPath;
  std::string valPath;
  std::unordered_set<std::string> seen;

  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printf("Usage: %s --fh-tb=SRTBS001 --fh-nn=SRNNF001 --val=VAL.srdigt03.bin\n", argv[0]);
      return 0;
    }
    std::string_view val;
    if (tryPrefix(arg, "--fh-tb=", val)) {
      if (!markUniqueFlag(seen, "--fh-tb") || !parseNonEmptyPath(val, "--fh-tb", fhTbPath))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--fh-nn=", val)) {
      if (!markUniqueFlag(seen, "--fh-nn") || !parseNonEmptyPath(val, "--fh-nn", fhNnPath))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--val=", val)) {
      if (!markUniqueFlag(seen, "--val") || !parseNonEmptyPath(val, "--val", valPath))
        return 1;
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return 1;
  }
  if (fhTbPath.empty() || fhNnPath.empty() || valPath.empty()) {
    fprintf(stderr, "Usage: %s --fh-tb=SRTBS001 --fh-nn=SRNNF001 --val=VAL.srdigt03.bin\n",
            argv[0]);
    return 1;
  }

  std::string err;
  das::MappedFhDasTablebase fhTb;
  if (!fhTb.open(fhTbPath, &err, false)) {
    fprintf(stderr, "Error opening --fh-tb: %s\n", err.c_str());
    return 1;
  }
  das::TinyDasNet fhNn;
  if (!fhNn.loadForMode(fhNnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error opening --fh-nn: %s\n", err.c_str());
    return 1;
  }
  const int K = fhTb.numDasBuckets();
  if (!fhNn.isFiniteHorizon() || fhNn.rngMode != fhTb.rngMode()
      || !das::nnLevelMatches(fhNn, fhTb.levelBand()) || !das::nnSupportsDasBuckets(fhNn, K)) {
    fprintf(stderr, "Error: --fh-nn metadata is incompatible with --fh-tb\n");
    return 1;
  }
  das::OutOfTbTeacherDataset valDs;
  if (!das::loadOutOfTbTeacherDataset(valPath, valDs, &err)) {
    fprintf(stderr, "Error opening --val: %s\n", err.c_str());
    return 1;
  }
  if (!das::outOfTbTeacherHeaderMatchesFhTb(valDs, fhTb.header(), &err)) {
    fprintf(stderr, "Error: --val SRDIGT03 incompatible with --fh-tb: %s\n", err.c_str());
    return 1;
  }

  const int termL = fhTb.terminalLines();
  double sumAbsErr = 0.0, sumErr = 0.0, sumMessyAbsErr = 0.0, sumMessyErr = 0.0;
  std::vector<double> messyErrs;
  size_t nSup = 0;

  double sumRegret = 0.0;
  size_t nSig = 0, nTop1 = 0;
  double tierReg[5] = {};
  size_t tierN[5] = {}, tierTop1[5] = {};
  double decReg[3] = {};
  size_t decN[3] = {}, decTop1[3] = {};

  float nnRow[das::MAX_RT_VALUES_PER_BOARD];
  for (const auto &d : valDs.decisions) {
    if (d.reserved0 != 0U) {
      continue;
    }
    das::detail::FhRuntimeNnScaler<das::MappedFhDasTablebase> sc;
    sc.init(&fhTb, static_cast<const das::MappedFhDasTablebase *>(nullptr), &fhNn, K,
            fhTb.rngMode(), 0.0, 0.0, static_cast<int>(d.lines));

    double bestTrueQ = -1e30, minTrueQ = 1e30;
    double bestPredQ = -1e30;
    int bestPredIdx = -1;
    for (uint16_t mi = 0; mi < d.moveCount; ++mi) {
      const auto &mr = valDs.moves[static_cast<size_t>(d.moveOffset + mi)];
      const int nl = static_cast<int>(d.lines) + static_cast<int>(mr.linesCleared);
      const double rew = das::fhRewardAtLines18Start(static_cast<int>(d.lines), mr.linesCleared);
      const bool isTerm =
          ((mr.flags & das::OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0U) || (nl >= termL);
      double predCont = 0.0;
      if (!isTerm) {
        das::evalNnRtRow(fhNn, mr.afterRows, K, nnRow, sc.horizonAt(nl));
        const int o = das::rtValueIndex(static_cast<int>(d.nextPiece),
                                        static_cast<int>(mr.endingDasBucket), K);
        predCont = sc.toPtsAllOut(nl, static_cast<double>(nnRow[o]));
        if ((mr.flags & das::OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0U) {
          const double e = predCont - static_cast<double>(mr.contBellman);
          sumAbsErr += std::abs(e);
          sumErr += e;
          ++nSup;
          if (isMessyBoard(mr.afterRows)) {
            sumMessyAbsErr += std::abs(e);
            sumMessyErr += e;
            messyErrs.push_back(e);
          }
        }
      }
      const double predQ = rew + predCont;
      const double trueQ = static_cast<double>(mr.qBellman);
      if (trueQ > bestTrueQ)
        bestTrueQ = trueQ;
      if (trueQ < minTrueQ)
        minTrueQ = trueQ;
      if (predQ > bestPredQ) {
        bestPredQ = predQ;
        bestPredIdx = static_cast<int>(mi);
      }
    }
    if (d.moveCount >= 2U && bestTrueQ > minTrueQ + 1e-3 && bestPredIdx >= 0) {
      const double chosenTrueQ =
          static_cast<double>(valDs.moves[static_cast<size_t>(d.moveOffset + bestPredIdx)].qBellman);
      const double reg = std::max(0.0, bestTrueQ - chosenTrueQ);
      const bool isTop1 = (reg <= 1.0);
      sumRegret += reg;
      ++nSig;
      if (isTop1)
        ++nTop1;
      if (d.crisisTier >= 1U && d.crisisTier <= 4U) {
        tierReg[d.crisisTier] += reg;
        ++tierN[d.crisisTier];
        if (isTop1)
          ++tierTop1[d.crisisTier];
      }
      const int dec = (d.lines < 210) ? 0 : ((d.lines < 220) ? 1 : 2);
      decReg[dec] += reg;
      ++decN[dec];
      if (isTop1)
        ++decTop1[dec];
    }
  }

  std::sort(messyErrs.begin(), messyErrs.end());
  const double messyP95 = messyErrs.empty()
                              ? 0.0
                              : messyErrs[static_cast<size_t>(0.95 * (messyErrs.size() - 1))];
  printf("OFFLINE BASELINE (%s on %s, nSig=%zu):\n", fhNnPath.c_str(), valPath.c_str(), nSig);
  printf("  top1=%.2f%% | mean_q_regret=%.0f pts | cont_mae=%.0f pts | cont_bias=%+.0f pts | "
         "messy_mae=%.0f pts | messy_bias=%+.0f pts | messy_p95=%+.0f pts\n",
         100.0 * static_cast<double>(nTop1) / std::max<size_t>(1, nSig),
         sumRegret / std::max<size_t>(1, nSig), sumAbsErr / std::max<size_t>(1, nSup),
         sumErr / std::max<size_t>(1, nSup),
         sumMessyAbsErr / std::max<size_t>(1, messyErrs.size()),
         sumMessyErr / std::max<size_t>(1, messyErrs.size()), messyP95);
  for (int t = 1; t <= 4; ++t) {
    if (tierN[t] > 0) {
      printf("  T%d: top1=%.2f%% regret=%.0f pts (n=%zu)\n", t,
             100.0 * static_cast<double>(tierTop1[t]) / static_cast<double>(tierN[t]),
             tierReg[t] / static_cast<double>(tierN[t]), tierN[t]);
    }
  }
  const char *decLbl[3] = {"L200-209", "L210-219", "L220-229"};
  for (int b = 0; b < 3; ++b) {
    if (decN[b] > 0) {
      printf("  %s: top1=%.2f%% regret=%.0f pts (n=%zu)\n", decLbl[b],
             100.0 * static_cast<double>(decTop1[b]) / static_cast<double>(decN[b]),
             decReg[b] / static_cast<double>(decN[b]), decN[b]);
    }
  }
  return 0;
}
