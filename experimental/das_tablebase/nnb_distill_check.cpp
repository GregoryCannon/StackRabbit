// nnb_distill_check.cpp — raw agreement check: NN outputs vs the frozen TB's rows.
//
// Samples boards from the TB's key set, reads the TB's 7-value row V(b, prev=0..6) and
// the NN's 7 outputs V̂(b, prev=0..6) on the same boards, and reports per-slot and
// π-mean agreement. No playouts, no search — pure distillation fidelity.
//
// Diagnostic tool: the TB appears here (and in nnb_label_residual) as the reference only.
//
// Build (repo root):
//   clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
//     experimental/das_tablebase/nnb_distill_check.cpp -o build/nnb_distill_check

#include "board_key.hpp"
#include "core_20row.hpp"
#include "nnue_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

using das::Board20;
using das::BoardKey;

struct SlotStats {
  double sumGap = 0; // nn − tb
  double sumAbsGap = 0;
  double sumGapSq = 0;
  double maxAbsGap = 0;
  long n = 0;
  void add(double gap) {
    sumGap += gap;
    sumAbsGap += std::fabs(gap);
    sumGapSq += gap * gap;
    maxAbsGap = std::max(maxAbsGap, std::fabs(gap));
    ++n;
  }
  double mean() const { return sumGap / static_cast<double>(n); }
  double rmse() const { return std::sqrt(sumGapSq / static_cast<double>(n)); }
};

} // namespace

int main(int argc, char **argv) {
  std::string tbPath, nnPath;
  long nSample = 500;
  uint64_t seed = 11;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&](const char *flag) -> std::string {
      const std::string pfx = std::string("--") + flag + "=";
      return (a.rfind(pfx, 0) == 0) ? a.substr(pfx.size()) : std::string();
    };
    std::string v;
    if ((v = val("tb")).size() > 0)
      tbPath = v;
    else if ((v = val("nn")).size() > 0)
      nnPath = v;
    else if ((v = val("n")).size() > 0)
      nSample = std::atol(v.c_str());
    else if ((v = val("seed")).size() > 0)
      seed = std::strtoull(v.c_str(), nullptr, 10);
    else {
      fprintf(stderr, "Unknown arg: %s\nUsage: --tb=TB --nn=NN [--n=N] [--seed=N]\n", a.c_str());
      return 1;
    }
  }
  if (tbPath.empty() || nnPath.empty()) {
    fprintf(stderr, "Error: --tb and --nn are required\n");
    return 1;
  }
  if (nSample < 1) {
    fprintf(stderr, "Error: --n must be >= 1\n");
    return 1;
  }

  das::IndexedNnbTablebase tb;
  std::string err;
  if (!tb.open(tbPath, &err)) {
    fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
    return 1;
  }
  das::TinyDasNet nn;
  if (!nn.loadForMode(nnPath, das::PlayMode::NoNextBox, &err)) {
    fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
    return 1;
  }
  if (nn.isFiniteHorizon()) {
    fprintf(stderr,
            "Error: --nn must be a stationary NNB net (got %s — horizon-normalized"
            " outputs are not Teq)\n",
            nn.formatMagicTag());
    return 1;
  }
  if (nn.outDim != das::NUM_PIECES) {
    fprintf(stderr, "Error: --nn must have %d outputs (got outDim %d)\n", das::NUM_PIECES,
            nn.outDim);
    return 1;
  }
  if (nn.trainedLevel != 0 && nn.trainedLevel != tb.level()) {
    fprintf(stderr, "Error: nn trainedLevel (%u) != tb level (%d)\n",
            static_cast<unsigned>(nn.trainedLevel), tb.level());
    return 1;
  }
  if (nn.trainedLevel == 0) {
    printf("  (note: legacy net with trainedLevel=0; level check skipped)\n");
  }

  std::vector<BoardKey> keys;
  if (!das::loadInputBoardKeysAnyFormat(tbPath, keys, &err) || keys.empty()) {
    fprintf(stderr, "Error loading keys: %s\n", err.c_str());
    return 1;
  }
  std::mt19937_64 shuffler(seed);
  std::shuffle(keys.begin(), keys.end(), shuffler);

  SlotStats slot[das::NUM_PIECES];
  SlotStats piMean, perBoardMax;
  SlotStats holeGap[4]; // π-mean gap by hole stratum: 0h / 1h / 2-3h / 4+h

  long taken = 0;
  for (const BoardKey &k : keys) {
    if (taken >= nSample)
      break;
    uint16_t rows[das::BOARD_ROWS];
    if (!das::decodeAndValidateBoardKey(k, rows))
      continue;
    float tbRow[das::NUM_PIECES];
    if (!tb.lookupPiece(k, tbRow))
      continue;
    float preds[das::NN_MAX_OUT_DIM];
    nn.evalAllOutputs(rows, preds, nullptr);

    double nnPi = 0, tbPi = 0, boardMax = 0;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      const double g = static_cast<double>(preds[p]) - static_cast<double>(tbRow[p]);
      slot[p].add(g);
      nnPi += das::openingPieceProb(nn.rngMode, p) * static_cast<double>(preds[p]);
      tbPi += das::openingPieceProb(nn.rngMode, p) * static_cast<double>(tbRow[p]);
      boardMax = std::max(boardMax, std::fabs(g));
    }
    piMean.add(nnPi - tbPi);
    perBoardMax.add(boardMax);
    const Board20 b = Board20::fromRows(rows);
    const int hs = (b.numHoles == 0) ? 0 : ((b.numHoles == 1) ? 1 : ((b.numHoles <= 3) ? 2 : 3));
    holeGap[hs].add(nnPi - tbPi);
    ++taken;
  }

  printf("## Raw NN-vs-TB agreement (no playouts)\n");
  printf("  TB: %s (%zu boards, γ=%.4f, level=%d)\n", tbPath.c_str(), tb.size(), tb.gamma(),
         tb.level());
  printf("  NN: %s (fv=%u, arch=%dx%dx%dx%d, rng=%s)\n", nnPath.c_str(), nn.featureVersion,
         nn.inDim, nn.h1, nn.h2, nn.outDim, das::rngModeName(nn.rngMode));
  printf("  sampled %ld boards (seed %llu)\n\n", taken, static_cast<unsigned long long>(seed));

  printf("  per-prev-slot gap (nn − tb), Teq:\n");
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    printf("    slot p%d: mean=%+7.4f  rmse=%7.4f  max|gap|=%7.4f  (n=%ld)\n", p, slot[p].mean(),
           slot[p].rmse(), slot[p].maxAbsGap, slot[p].n);
  }
  printf("\n  π-mean value gap:   mean=%+7.4f  rmse=%7.4f  max|gap|=%7.4f  (n=%ld)\n",
         piMean.mean(), piMean.rmse(), piMean.maxAbsGap, piMean.n);
  printf("  per-board max|gap|: mean=%7.4f\n",
         perBoardMax.sumAbsGap / static_cast<double>(perBoardMax.n));
  const char *hsName[4] = {"clean(0h)", "one_hole", "multi_hole(2-3)", "wreck(4+)"};
  printf("\n  π-mean gap by hole stratum:\n");
  for (int hs = 0; hs < 4; ++hs) {
    if (holeGap[hs].n == 0)
      continue;
    printf("    %-16s n=%4ld  mean=%+7.4f  rmse=%7.4f\n", hsName[hs], holeGap[hs].n,
           holeGap[hs].mean(), holeGap[hs].rmse());
  }
  return 0;
}
