// nnb_tb_prev_spread.cpp — measures how much the 7 per-prev values vary per board
// in an NNB tablebase (the RNG anti-repeat conditioning effect).
//
// For each sampled board: reads V(b, prev) for prev = 0..6, computes the spread
// around the π-weighted mean (the TB's own expectedValue), and aggregates
// overall + per stratum (clean vs holey) + per prev-slot pattern.
//
// Units: γ-discounted Teq (1.0 = one Tetris).
//
// Build (repo root):
//   clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
//     experimental/das_tablebase/nnb_tb_prev_spread.cpp -o build/nnb_tb_prev_spread

#include "board_key.hpp"
#include "core_20row.hpp"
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

struct Sample {
  double vals[das::NUM_PIECES];
  double piMean;    // Σ π(p)·V(p) — the TB's piece-agnostic value
  double maxSpread; // max_p − min_p
  double condGap;   // sqrt(Σ π(p)·(V(p) − πMean)²) — per-prev deviation from the mean
  double maxDev;    // max_p |V(p) − πMean|
  int holes;
  int height;
  int stratum; // 0 = clean, 1 = 1 hole, 2 = 2-3 holes, 3 = 4+ holes
};

int holeStratum(int holes) {
  if (holes == 0)
    return 0;
  if (holes == 1)
    return 1;
  if (holes <= 3)
    return 2;
  return 3;
}

const char *holeStratumName(int s) {
  static const char *k[4] = {"clean(0h)", "one_hole", "multi_hole(2-3)", "wreck(4+)"};
  return k[s];
}

void report(const char *label, const std::vector<Sample> &samples) {
  if (samples.empty())
    return;
  std::vector<double> spreads, gaps, devs, rels;
  spreads.reserve(samples.size());
  gaps.reserve(samples.size());
  devs.reserve(samples.size());
  rels.reserve(samples.size());
  for (const Sample &s : samples) {
    spreads.push_back(s.maxSpread);
    gaps.push_back(s.condGap);
    devs.push_back(s.maxDev);
    rels.push_back(s.piMean > 1e-9 ? s.condGap / s.piMean : 0.0);
  }
  auto pct = [](std::vector<double> v, double p) {
    if (v.empty())
      return 0.0;
    const size_t idx =
        std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size() - 1)));
    std::nth_element(v.begin(), v.begin() + static_cast<long>(idx), v.end());
    return v[idx];
  };
  double sumGapSq = 0, sumVal = 0;
  for (const Sample &s : samples) {
    sumGapSq += s.condGap * s.condGap;
    sumVal += s.piMean;
  }
  const double rmsGap = std::sqrt(sumGapSq / static_cast<double>(samples.size()));
  const double meanVal = sumVal / static_cast<double>(samples.size());
  printf("  %-16s n=%3zu | maxSpread p50=%6.3f p90=%6.3f max=%6.3f"
         " | condGap(π-rms) p50=%6.3f p90=%6.3f max=%6.3f rms=%6.3f"
         " | rel gap p50=%5.2f%% p90=%5.2f%% max=%5.2f%% | mean val=%6.2f Teq\n",
         label, samples.size(), pct(spreads, 0.5), pct(spreads, 0.9), pct(spreads, 1.0),
         pct(gaps, 0.5), pct(gaps, 0.9), pct(gaps, 1.0), rmsGap, 100.0 * pct(rels, 0.5),
         100.0 * pct(rels, 0.9), 100.0 * pct(rels, 1.0), meanVal);
}

} // namespace

int main(int argc, char **argv) {
  std::string tbPath;
  long nSample = 100;
  uint64_t seed = 7;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a.rfind("--tb=", 0) == 0)
      tbPath = a.substr(5);
    else if (a.rfind("--n=", 0) == 0)
      nSample = std::atol(a.c_str() + 4);
    else if (a.rfind("--seed=", 0) == 0)
      seed = std::strtoull(a.c_str() + 7, nullptr, 10);
    else {
      fprintf(stderr, "Unknown arg: %s\nUsage: --tb=PATH [--n=N] [--seed=N]\n", a.c_str());
      return 1;
    }
  }
  if (tbPath.empty()) {
    fprintf(stderr, "Error: --tb=PATH required\n");
    return 1;
  }

  das::IndexedNnbTablebase tb;
  std::string err;
  if (!tb.open(tbPath, &err)) {
    fprintf(stderr, "Error loading TB: %s\n", err.c_str());
    return 1;
  }
  printf("## NNB TB per-prev value spread (anti-repeat conditioning effect)\n");
  printf("  TB: %s (%zu boards, γ=%.4f, level=%d)\n", tbPath.c_str(), tb.size(), tb.gamma(),
         tb.level());

  std::vector<BoardKey> keys;
  if (!das::loadInputBoardKeysAnyFormat(tbPath, keys, &err) || keys.empty()) {
    fprintf(stderr, "Error loading keys: %s\n", err.c_str());
    return 1;
  }
  std::mt19937_64 shuffler(seed);
  std::shuffle(keys.begin(), keys.end(), shuffler);

  const long wantUniform = nSample;
  const long wantHoley =
      nSample / 2; // targeted holey sample (the anti-repeat effect matters most there)
  long gotUniform = 0, gotHoley = 0;
  std::vector<Sample> uniform, holey;
  std::vector<long> perStratum(4, 0);
  double slotDevSum[das::NUM_PIECES] = {};
  long slotDevN = 0;

  for (const BoardKey &k : keys) {
    if (gotUniform >= wantUniform && gotHoley >= wantHoley)
      break;
    uint16_t rows[das::BOARD_ROWS];
    if (!das::decodeAndValidateBoardKey(k, rows))
      continue;
    Board20 b = Board20::fromRows(rows);
    const int hs = holeStratum(b.numHoles);
    const bool want = (hs == 0) ? (gotUniform < wantUniform) : (gotHoley < wantHoley);
    if (!want)
      continue;

    float vals[das::NUM_PIECES];
    if (!tb.lookupPiece(k, vals))
      continue;
    Sample s;
    double piMean = 0;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      s.vals[p] = static_cast<double>(vals[p]);
      piMean += das::openingPieceProb(tb.rngMode(), p) * s.vals[p];
    }
    s.piMean = piMean;
    double mn = s.vals[0], mx = s.vals[0], sumSq = 0;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      mn = std::min(mn, s.vals[p]);
      mx = std::max(mx, s.vals[p]);
      const double d = s.vals[p] - piMean;
      sumSq += das::openingPieceProb(tb.rngMode(), p) * d * d;
      if (hs != 0 || gotUniform < wantUniform)
        slotDevSum[p] += d; // slot pattern over the uniform sample
    }
    s.maxSpread = mx - mn;
    s.condGap = std::sqrt(sumSq);
    s.maxDev = std::max(mx - piMean, piMean - mn);
    s.holes = b.numHoles;
    s.height = (b.topNonEmptyRow < das::BOARD_ROWS) ? (das::BOARD_ROWS - b.topNonEmptyRow) : 0;
    s.stratum = hs;
    if (hs == 0) {
      uniform.push_back(s);
      ++gotUniform;
      ++perStratum[0];
    } else {
      holey.push_back(s);
      ++gotHoley;
      ++perStratum[hs];
    }
    ++slotDevN;
  }

  printf("  sampled: %ld clean + %ld holey (1h=%ld 2-3h=%ld 4+h=%ld) from %zu keys\n\n", gotUniform,
         gotHoley, perStratum[1], perStratum[2], perStratum[3], keys.size());

  report("uniform(clean)", uniform);
  report("holey(all)", holey);
  for (int hs = 1; hs < 4; ++hs) {
    std::vector<Sample> grp;
    for (const Sample &s : holey)
      if (s.stratum == hs)
        grp.push_back(s);
    report(holeStratumName(hs), grp);
  }

  // Per-slot pattern (uniform sample): mean signed deviation of V(b, prev=p) from the
  // π-mean. Negative = the board is worth less when the previous piece was p (the
  // anti-repeat RNG makes that piece unlikely to come again).
  if (slotDevN > 0) {
    printf("\n  per-prev-slot mean deviation from π-mean (uniform sample, Teq):\n    ");
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      printf("p%d=%+7.4f ", p, slotDevSum[p] / static_cast<double>(slotDevN));
    }
    printf("\n");
  }

  printf("\n  condGap = sqrt(Σ_p π(p)·(V(b,p) − V̄(b))²) — the error the piece-agnostic NN\n"
         "  read inherits vs the prev-conditioned truth, in expectation over prev ~ π.\n");
  return 0;
}
