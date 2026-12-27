// nnb_label_residual.cpp — Phase 2 diagnostic: joins playout labels with the frozen TB.
//
// Reads a labels TSV produced by nnb_playout_labeler (which is TB-free by construction)
// and the frozen NNB tablebase, looks up each board's TB value V(b, prev) at the row's
// own prevPiece, and reports the residual = playout label − TB value per board and
// per stratum. This is the warp measurement: positive residuals on warped strata = the
// TB under-values those boards; the residual shrinking across generations = healing.
//
// The TB is intentionally confined to this diagnostic tool — the labeling pipeline
// itself never sees it.
//
// Build (repo root):
//   clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
//     experimental/das_tablebase/nnb_label_residual.cpp -o build/nnb_label_residual
//
// Example:
//   ./build/nnb_label_residual --labels=nnb_playout_labels.tsv \
//     --tb=data/l19_nnb/dec1_19stat_nnb_g950_15m_r2.nnb.tb.bin

#include "board_key.hpp"
#include "core_20row.hpp"
#include "nnue_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using das::BoardKey;

struct LabelRow {
  std::string stratum;
  BoardKey key;
  int prevPiece = 0;
  double meanReturn = 0; // Teq
  bool keyOk = false;    // hex+prev range valid (prev may be -1 = opening)
};

bool parseHexKey(const std::string &hex, BoardKey &out) {
  if (hex.size() != 32)
    return false;
  uint64_t lo = 0, hi = 0;
  for (int i = 0; i < 16; ++i) {
    const char c = hex[i];
    if (!std::isxdigit(static_cast<unsigned char>(c)))
      return false;
    lo = (lo << 4)
         | static_cast<uint64_t>(std::isdigit(static_cast<unsigned char>(c))
                                     ? (c - '0')
                                     : (std::tolower(static_cast<unsigned char>(c)) - 'a' + 10));
  }
  for (int i = 16; i < 32; ++i) {
    const char c = hex[i];
    if (!std::isxdigit(static_cast<unsigned char>(c)))
      return false;
    hi = (hi << 4)
         | static_cast<uint64_t>(std::isdigit(static_cast<unsigned char>(c))
                                     ? (c - '0')
                                     : (std::tolower(static_cast<unsigned char>(c)) - 'a' + 10));
  }
  out.lo = lo;
  out.hi = hi;
  return true;
}

} // namespace

int main(int argc, char **argv) {
  std::string labelsPath, tbPath, nnPath;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&](const char *flag) -> std::string {
      const std::string pfx = std::string("--") + flag + "=";
      return (a.rfind(pfx, 0) == 0) ? a.substr(pfx.size()) : std::string();
    };
    std::string v;
    if ((v = val("labels")).size() > 0)
      labelsPath = v;
    else if ((v = val("tb")).size() > 0)
      tbPath = v;
    else if ((v = val("nn")).size() > 0)
      nnPath = v;
    else {
      fprintf(stderr, "Unknown arg: %s\nUsage: --labels=TSV --tb=SRTBN002 [--nn=NN]\n", a.c_str());
      return 1;
    }
  }
  if (labelsPath.empty() || tbPath.empty()) {
    fprintf(stderr, "Error: --labels and --tb are required\n");
    return 1;
  }
  das::TinyDasNet nn;
  bool haveNn = false;
  if (!nnPath.empty()) {
    std::string nnErr;
    if (!nn.loadForMode(nnPath, das::PlayMode::NoNextBox, &nnErr)) {
      fprintf(stderr, "Error loading --nn: %s\n", nnErr.c_str());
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
    haveNn = true;
  }

  das::IndexedNnbTablebase tb;
  std::string err;
  if (!tb.open(tbPath, &err)) {
    fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
    return 1;
  }
  if (tb.level() != 19) {
    fprintf(stderr, "Error: --tb must be an L19 tablebase (got level %d)\n", tb.level());
    return 1;
  }

  std::ifstream in(labelsPath);
  if (!in.is_open()) {
    fprintf(stderr, "Error: cannot open labels file %s\n", labelsPath.c_str());
    return 1;
  }
  std::string header;
  std::getline(in, header);
  if (header.find("mean_return_teq") == std::string::npos) {
    fprintf(stderr, "Error: %s does not look like a labels TSV (missing mean_return_teq)\n",
            labelsPath.c_str());
    return 1;
  }
  // Provenance lines (#-prefixed, emitted by the labeler): verify γ agreement — labels
  // generated under γ ≠ TB.γ would bias every residual by ≈Δγ·(future value).
  double labelGamma = -1.0;
  while (true) {
    const auto peek = in.peek();
    if (peek != '#')
      break;
    std::string prov;
    std::getline(in, prov);
    const std::size_t g = prov.find("gamma=");
    if (g != std::string::npos)
      labelGamma = std::atof(prov.c_str() + g + 6);
  }
  if (labelGamma >= 0.0 && labelGamma != tb.gamma()) {
    fprintf(stderr,
            "ERROR: labels γ (%.5f) ≠ TB γ (%.5f) — residuals would be biased by the"
            " discount mismatch; regenerate the labels with --gamma=%.5f\n",
            labelGamma, tb.gamma(), tb.gamma());
    return 1;
  }
  if (labelGamma < 0.0) {
    printf("  (note: labels TSV carries no γ provenance stamp — regenerate with the current"
           " labeler for γ verification)\n");
  }

  std::vector<LabelRow> rows;
  std::string line;
  long badRows = 0;
  auto parseLong = [](const std::string &t, long &out) {
    if (t.empty())
      return false;
    char *end = nullptr;
    out = std::strtol(t.c_str(), &end, 10);
    return end == t.c_str() + t.size();
  };
  auto parseDouble = [](const std::string &t, double &out) {
    if (t.empty())
      return false;
    char *end = nullptr;
    out = std::strtod(t.c_str(), &end);
    return end == t.c_str() + t.size();
  };
  while (std::getline(in, line)) {
    if (line.empty())
      continue;
    std::istringstream ss(line);
    LabelRow r;
    std::string keyHex, tok;
    long prev = 0;
    double ret = 0;
    // Truncated rows (fewer than the 4 columns this tool reads) count as bad rows too.
    if (!std::getline(ss, r.stratum, '\t')
        || !std::getline(ss, keyHex, '\t')
        || !std::getline(ss, tok, '\t')
        || !parseLong(tok, prev)
        || !std::getline(ss, tok, '\t')
        || !parseDouble(tok, ret)) {
      ++badRows;
      continue;
    }
    r.prevPiece = static_cast<int>(prev);
    r.meanReturn = ret; // col 4 = mean_return_teq
    // mean_lines, mean_raw_score, survival_pct, count — not needed by this tool.
    r.keyOk = r.prevPiece >= -1 && r.prevPiece < das::NUM_PIECES && parseHexKey(keyHex, r.key);
    if (!r.keyOk)
      ++badRows;
    rows.push_back(r);
  }
  if (rows.empty()) {
    fprintf(stderr, "Error: no label rows parsed from %s\n", labelsPath.c_str());
    return 1;
  }
  printf("## Playout-vs-TB residuals (labels=%s, TB=%s, %zu boards, γ=%.4f)\n\n",
         labelsPath.c_str(), tbPath.c_str(), rows.size(), tb.gamma());

  // Per-stratum aggregation over TB-hit boards only.
  struct Agg {
    long nTbHits = 0;
    double sumResidual = 0, sumAbsResidual = 0, sumReturn = 0, sumTb = 0;
    double sumResidualSq = 0;
    double sumNn = 0, sumNnTbGap = 0;
    long nNn = 0;
    long order = 0;
  };
  std::vector<std::pair<std::string, Agg>> aggs;
  auto aggOf = [&](const std::string &s) -> Agg & {
    for (auto &p : aggs) {
      if (p.first == s)
        return p.second;
    }
    aggs.push_back({s, Agg{}});
    aggs.back().second.order = static_cast<long>(aggs.size());
    return aggs.back().second;
  };

  long misses = 0, openingRows = 0;
  for (const LabelRow &r : rows) {
    if (!r.keyOk)
      continue;
    double tbVal = 0;
    if (r.prevPiece < 0) {
      ++openingRows; // opening state: no prev conditioning → no TB row to compare
      ++misses;
      continue;
    }
    if (!tb.lookupContinuation(r.key, r.prevPiece, tbVal)) {
      ++misses;
      continue;
    }
    Agg &ag = aggOf(r.stratum);
    const double res = r.meanReturn - tbVal;
    ++ag.nTbHits;
    ag.sumResidual += res;
    ag.sumAbsResidual += std::fabs(res);
    ag.sumResidualSq += res * res;
    ag.sumReturn += r.meanReturn;
    ag.sumTb += tbVal;
    if (haveNn) {
      // NN read on the same board (decoded from the key): π-mean over the net's outputs —
      // exactly the labeler's horizon-bootstrap read. Isolates net-vs-TB inflation from
      // playout-structure effects.
      uint16_t rowsDec[das::BOARD_ROWS];
      if (das::decodeAndValidateBoardKey(r.key, rowsDec)) {
        float preds[das::NN_MAX_OUT_DIM];
        nn.evalAllOutputs(rowsDec, preds, nullptr);
        ag.sumNn += das::expectedValueFromRow(preds, nn.rngMode);
        ag.sumNnTbGap += das::expectedValueFromRow(preds, nn.rngMode) - tbVal;
        ++ag.nNn;
      }
    }
  }

  printf("  TB misses: %ld of %zu rows (%ld are opening states with prev=-1 — no TB"
         " conditioning exists for them; the rest are out-of-TB/unkeyable boards)\n\n",
         misses, rows.size(), openingRows);
  if (haveNn) {
    printf("  %-22s %6s %10s %10s %12s %12s\n", "stratum", "hits", "mean_tb", "mean_nn",
           "nn-tb gap", "label-tb res");
    printf("  %s\n", std::string(78, '-').c_str());
    for (const auto &p : aggs) {
      const Agg &ag = p.second;
      if (ag.nTbHits == 0)
        continue;
      const double n = static_cast<double>(ag.nTbHits);
      printf("  %-22s %6ld %10.4f %10.4f %12.4f %12.4f\n", p.first.c_str(), ag.nTbHits,
             ag.sumTb / n, ag.nNn > 0 ? ag.sumNn / static_cast<double>(ag.nNn) : 0.0,
             ag.nNn > 0 ? ag.sumNnTbGap / static_cast<double>(ag.nNn) : 0.0, ag.sumResidual / n);
    }
    printf("\n");
  }
  printf("  %-22s %6s %10s %10s %10s %10s %10s\n", "stratum", "hits", "mean_ret", "mean_tb",
         "mean_res", "abs_res", "se_res");
  printf("  %s\n", std::string(84, '-').c_str());
  std::sort(aggs.begin(), aggs.end(),
            [](const auto &a, const auto &b) { return a.second.order < b.second.order; });
  for (const auto &p : aggs) {
    const Agg &ag = p.second;
    if (ag.nTbHits == 0) {
      printf("  %-22s %6s\n", p.first.c_str(), "-");
      continue;
    }
    const double n = static_cast<double>(ag.nTbHits);
    const double meanRes = ag.sumResidual / n;
    const double var = (ag.nTbHits > 1)
                           ? std::max(0.0, (ag.sumResidualSq - n * meanRes * meanRes) / (n - 1.0))
                           : 0.0;
    const double seRes = std::sqrt(var / n); // cluster SE over boards (sample variance)
    printf("  %-22s %6ld %10.4f %10.4f %10.4f %10.4f %10.4f\n", p.first.c_str(), ag.nTbHits,
           ag.sumReturn / n, ag.sumTb / n, meanRes, ag.sumAbsResidual / n, seRes);
  }

  printf("\n  Residual = playout-measured γ-discounted return − V_TB(b, prev), both in Teq\n"
         "  (1.0 Teq = one Tetris = 4 lines; level-independent by NormTetris normalization).\n"
         "  Positive residual on warped strata = the TB under-values these boards.\n"
         "  se_res = per-board-residual cluster SE over boards (labels are M-trajectory means).\n"
         "  The residual shrinking across generations = the warp healing.\n");
  if (badRows > 0) {
    printf("  (skipped %ld unparseable rows — corrupt labels or format drift)\n", badRows);
  }
  return 0;
}
