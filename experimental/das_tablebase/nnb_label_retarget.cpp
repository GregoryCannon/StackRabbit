// nnb_label_retarget.cpp — pipeline-validation tool: rewrites a labels TSV with a given
// net's own π-mean read as the target column, and reports per-stratum prediction-vs-label
// fidelity for the net.
//
// Primary use — the DISTILLATION NEGATIVE CONTROL: retarget the training TSV with the
// warm-start net's reads (targets = the teacher's own function, exactly representable by
// the student's architecture) and train with the identical config. A bug-free pipeline
// must reproduce the teacher (val MAE → ~0, bench ≈ teacher's). If the control collapses,
// the training/save/load/eval path has a bug; if it holds, bench collapses on playout
// labels are real properties of the label content, not software defects.
//
// TB-free. Build (repo root):
//   clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
//     experimental/das_tablebase/nnb_label_retarget.cpp -o build/nnb_label_retarget

#include "board_key.hpp"
#include "core_20row.hpp"
#include "nnue_20row.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using das::BoardKey;

bool parseHexKey(const std::string &hex, BoardKey &out) {
  if (hex.size() != 32)
    return false;
  uint64_t lo = 0, hi = 0;
  for (int i = 0; i < 32; ++i) {
    const char c = hex[i];
    if (!std::isxdigit(static_cast<unsigned char>(c)))
      return false;
    const uint64_t v =
        static_cast<uint64_t>(std::isdigit(static_cast<unsigned char>(c))
                                  ? (c - '0')
                                  : (std::tolower(static_cast<unsigned char>(c)) - 'a' + 10));
    if (i < 16)
      lo = (lo << 4) | v;
    else
      hi = (hi << 4) | v;
  }
  out.lo = lo;
  out.hi = hi;
  return true;
}

struct Agg {
  long n = 0;
  double sumAbsErr = 0, sumErr = 0, sumErrSq = 0, sumLabel = 0;
};

} // namespace

int main(int argc, char **argv) {
  std::string labelsPath, outPath, nnPath;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&](const char *flag) -> std::string {
      const std::string pfx = std::string("--") + flag + "=";
      return (a.rfind(pfx, 0) == 0) ? a.substr(pfx.size()) : std::string();
    };
    std::string v;
    if ((v = val("labels")).size() > 0)
      labelsPath = v;
    else if ((v = val("out")).size() > 0)
      outPath = v;
    else if ((v = val("nn")).size() > 0)
      nnPath = v;
    else {
      fprintf(stderr, "Unknown arg: %s\nUsage: --labels=TSV --nn=NN --out=TSV\n", a.c_str());
      return 1;
    }
  }
  if (labelsPath.empty() || outPath.empty() || nnPath.empty()) {
    fprintf(stderr, "Error: --labels, --nn and --out are required\n");
    return 1;
  }
  das::TinyDasNet nn;
  std::string err;
  if (!nn.loadForMode(nnPath, das::PlayMode::NoNextBox, &err)) {
    fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
    return 1;
  }
  if (nn.outDim != das::NUM_PIECES) {
    fprintf(stderr, "Error: --nn must have %d outputs (got %d)\n", das::NUM_PIECES, nn.outDim);
    return 1;
  }

  std::ifstream in(labelsPath);
  if (!in.is_open()) {
    fprintf(stderr, "Error: cannot open %s\n", labelsPath.c_str());
    return 1;
  }
  std::ofstream out(outPath);
  if (!out.is_open()) {
    fprintf(stderr, "Error: cannot write %s\n", outPath.c_str());
    return 1;
  }

  std::string line;
  std::getline(in, line); // header — copied verbatim
  out << line << "\n";
  while (true) {
    if (in.peek() != '#')
      break;
    std::getline(in, line);
    out << line << "\n"; // provenance copied (the trainer only reads gamma from it)
  }

  std::unordered_map<std::string, Agg> aggs;
  long badRows = 0, rows = 0;
  while (std::getline(in, line)) {
    if (line.empty())
      continue;
    std::istringstream ss(line);
    std::string stratum, keyHex, tok;
    if (!std::getline(ss, stratum, '\t')
        || !std::getline(ss, keyHex, '\t')
        || !std::getline(ss, tok, '\t')) {
      ++badRows;
      continue;
    }
    std::string rest;
    std::getline(ss, rest); // columns 4..9 verbatim
    BoardKey k;
    if (!parseHexKey(keyHex, k)) {
      ++badRows;
      continue;
    }
    uint16_t boardRows[das::BOARD_ROWS];
    if (!das::decodeAndValidateBoardKey(k, boardRows)) {
      ++badRows;
      continue;
    }

    float preds[das::NN_MAX_OUT_DIM];
    nn.evalAllOutputs(boardRows, preds, nullptr);
    double read = 0;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      read += das::openingPieceProb(nn.rngMode, p) * static_cast<double>(preds[p]);
    }
    // The original label is column 4 of `rest`'s first field.
    const std::size_t tab = rest.find('\t');
    const std::string origLabel = (tab == std::string::npos) ? rest : rest.substr(0, tab);
    const double orig = std::strtod(origLabel.c_str(), nullptr);

    Agg &ag = aggs[stratum];
    ++ag.n;
    ag.sumAbsErr += std::fabs(read - orig);
    ag.sumErr += read - orig;
    ag.sumErrSq += (read - orig) * (read - orig);
    ag.sumLabel += orig;

    char keyHexOut[37];
    snprintf(keyHexOut, sizeof(keyHexOut), "%016lx%016lx", static_cast<unsigned long>(k.lo),
             static_cast<unsigned long>(k.hi));
    char readBuf[32];
    snprintf(readBuf, sizeof(readBuf), "%.10g", read);
    out
        << stratum
        << "\t"
        << keyHexOut
        << "\t"
        << tok
        << "\t"
        << readBuf
        << (tab == std::string::npos ? std::string() : rest.substr(tab))
        << "\n";
    ++rows;
  }
  out.close();

  printf("## Retarget report: net-vs-label fidelity per stratum\n");
  printf("  net: %s (fv=%u, arch=%dx%dx%dx%d)\n", nnPath.c_str(), nn.featureVersion, nn.inDim,
         nn.h1, nn.h2, nn.outDim);
  printf("  labels: %s -> retargeted to %s (%ld rows, %ld bad)\n\n", labelsPath.c_str(),
         outPath.c_str(), rows, badRows);
  printf("  %-22s %7s %10s %10s %10s %10s %10s\n", "stratum", "n", "mean_label", "mean_read",
         "bias", "MAE", "RMSE");
  double gSumAbs = 0, gSumSq = 0, gN = 0, gSumErr = 0;
  for (const auto &p : aggs) {
    const Agg &ag = p.second;
    const double n = static_cast<double>(ag.n);
    const double meanLabel = ag.sumLabel / n;
    const double meanRead = ag.sumErr / n + meanLabel;
    const double bias = ag.sumErr / n;
    const double mae = ag.sumAbsErr / n;
    const double rmse = std::sqrt(ag.sumErrSq / n);
    printf("  %-22s %7ld %10.4f %10.4f %10.4f %10.4f %10.4f\n", p.first.c_str(), ag.n, meanLabel,
           meanRead, bias, mae, rmse);
    gSumAbs += ag.sumAbsErr;
    gSumSq += ag.sumErrSq;
    gN += n;
    gSumErr += ag.sumErr;
  }
  if (gN > 0) {
    printf("  %-22s %7ld %10s %10s %10.4f %10.4f %10.4f\n", "ALL", static_cast<long>(gN), "-", "-",
           gSumErr / gN, gSumAbs / gN, std::sqrt(gSumSq / gN));
  }
  return 0;
}
