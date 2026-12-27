// 1% strided unique out-of-TB exit probe for stationary NNB SRTBN002 tablebases.
// Measures exact raw and deduplicated fitsKey out-of-TB (afterBoard, curPiece) exits per TB board
// to compute Rule-5 wall-time estimates for MPS-backed spatial boundary solves.

#include "experimental/das_tablebase/core_20row.hpp"
#include "experimental/das_tablebase/tablebase_io_20row.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

struct BkHash {
  size_t operator()(const das::BoardKey &bk) const noexcept {
    const uint64_t h = bk.lo ^ (bk.hi * 0x9E3779B97F4A7C15ULL);
    return static_cast<size_t>(h ^ (h >> 33));
  }
};

struct ExitKey {
  das::BoardKey bk;
  uint8_t piece;
  bool operator==(const ExitKey &o) const noexcept { return piece == o.piece && bk == o.bk; }
};

struct ExitKeyHash {
  size_t operator()(const ExitKey &k) const noexcept {
    return BkHash{}(k.bk) ^ (static_cast<size_t>(k.piece) * 0xBF58476D1CE4E5B9ULL);
  }
};

} // namespace

int main(int argc, char **argv) {
  std::string tbPath;
  int sampleN = 50000;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg.rfind("--tb=", 0) == 0) {
      tbPath = std::string(arg.substr(5));
    } else if (arg.rfind("--sample=", 0) == 0) {
      sampleN = std::atoi(std::string(arg.substr(9)).c_str());
    }
  }
  if (tbPath.empty()) {
    std::fprintf(stderr, "Usage: probe_tb_exits --tb=PATH [--sample=50000]\n");
    return 1;
  }

  das::MappedNnbTablebase mtb;
  das::IndexedNnbTablebase tb;
  std::string err;
  if (!mtb.open(tbPath, &err, false) || !tb.buildFromMapped(mtb, &err)) {
    std::fprintf(stderr, "Failed loading TB: %s\n", err.c_str());
    return 1;
  }
  const size_t totalBoards = static_cast<size_t>(mtb.size());
  const int nSample = std::min<int>(sampleN, static_cast<int>(totalBoards));
  std::vector<das::BoardKey> sampleKeys;
  sampleKeys.reserve(static_cast<size_t>(nSample));
  for (int i = 0; i < nSample; ++i) {
    const size_t idx = (static_cast<size_t>(i) * totalBoards) / static_cast<size_t>(nSample);
    sampleKeys.push_back(mtb.keyAt(static_cast<uint64_t>(idx)));
  }
  mtb.close();

  const auto t0 = std::chrono::steady_clock::now();
  das::PlacementList pl;
  uint16_t srcRows[das::BOARD_ROWS];
  uint16_t afterRows[das::BOARD_ROWS];
  uint64_t rawIn = 0, rawOutFits = 0, rawOutNoFits = 0;
  std::unordered_set<ExitKey, ExitKeyHash> uniqExits;
  uniqExits.reserve(static_cast<size_t>(nSample) * 40U);
  std::unordered_set<das::BoardKey, BkHash> uniqBoardsOnly;
  uniqBoardsOnly.reserve(static_cast<size_t>(nSample) * 20U);

  for (const auto &bk : sampleKeys) {
    das::decodeBoardKey(bk, srcRows);
    const das::Board20 b = das::Board20::fromRows(srcRows);
    const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      das::findPlacements10Hz(b, tucks, p, das::GRAVITY_L18, pl);
      for (int j = 0; j < pl.count; ++j) {
        const auto &mv = pl.data[j];
        const uint8_t lc = das::applyPlacement20(b, p, mv.rot, mv.x, mv.y, afterRows);
        const int sr =
            (lc == 0)
                ? std::max(0, std::min(static_cast<int>(b.topNonEmptyRow), static_cast<int>(mv.y)))
                : 0;
        das::BoardKey ak{};
        if (!das::encodeBoardKey(afterRows, ak, sr)) {
          ++rawOutNoFits;
          continue;
        }
        double dummy = 0.0;
        if (tb.lookupContinuation(ak, p, dummy)) {
          ++rawIn;
        } else {
          ++rawOutFits;
          uniqExits.insert(ExitKey{ak, static_cast<uint8_t>(p)});
          uniqBoardsOnly.insert(ak);
        }
      }
    }
  }
  const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double scale = static_cast<double>(totalBoards) / static_cast<double>(nSample);
  std::fprintf(
      stderr,
      "[tb_exit_probe] totalTB=%zu sample=%d (%.2f%%) in %.2fs\n"
      "  rawIn=%llu rawOutFits=%llu rawOutNoFits=%llu\n"
      "  sampleUniq(board,piece)=%zu (%.2f/board) | sampleUniq(board)=%zu (%.2f/board)\n"
      "  linearUpperBound_full5M(board)=%.1fM (7-head NN scores all 7 pieces in 1 forward!)\n",
      totalBoards, nSample, 100.0 * static_cast<double>(nSample) / static_cast<double>(totalBoards),
      el, static_cast<unsigned long long>(rawIn), static_cast<unsigned long long>(rawOutFits),
      static_cast<unsigned long long>(rawOutNoFits), uniqExits.size(),
      static_cast<double>(uniqExits.size()) / static_cast<double>(nSample), uniqBoardsOnly.size(),
      static_cast<double>(uniqBoardsOnly.size()) / static_cast<double>(nSample),
      static_cast<double>(uniqBoardsOnly.size()) * scale / 1e6);
  return 0;
}
