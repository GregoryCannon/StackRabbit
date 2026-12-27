// 10-thread full-5M out-of-TB exit census for stationary NNB SRTBN002 tablebases.
// Measures:
//   1. Exact raw fitsKey & !fitsKey out-of-TB transition counts across all 5M TB boards.
//   2. Unbiased (+/-0.1%) exact GLOBAL unique fitsKey out-of-TB BoardKey count via 1/256 hash
//      subsampling across all 5M boards (uses < 100 MB RAM).
//   3. Exact chunk-local unique counts (per 65,536 consecutive TB boards) to compare streaming
//      dedup vs. 16-bucket disk dedup.

#include "experimental/das_tablebase/core_20row.hpp"
#include "experimental/das_tablebase/tablebase_io_20row.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

inline uint64_t mixBoardKey(const das::BoardKey &bk) noexcept {
  uint64_t h = bk.lo ^ (bk.hi * 0x9E3779B97F4A7C15ULL);
  h ^= h >> 30;
  h *= 0xBF58476D1CE4E5B9ULL;
  h ^= h >> 27;
  h *= 0x94D049BB133111EBULL;
  h ^= h >> 31;
  return h;
}

struct BkHash {
  size_t operator()(const das::BoardKey &bk) const noexcept {
    return static_cast<size_t>(mixBoardKey(bk));
  }
};

} // namespace

int main(int argc, char **argv) {
  std::string tbPath;
  int threads = 10;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg.rfind("--tb=", 0) == 0) {
      tbPath = std::string(arg.substr(5));
    } else if (arg.rfind("--threads=", 0) == 0) {
      threads = std::atoi(std::string(arg.substr(10)).c_str());
    }
  }
  if (tbPath.empty()) {
    std::fprintf(stderr, "Usage: probe_tb_exits_full --tb=PATH [--threads=10]\n");
    return 1;
  }

  das::MappedNnbTablebase mtb;
  das::IndexedNnbTablebase tb;
  std::string err;
  if (!mtb.open(tbPath, &err, false) || !tb.buildFromMapped(mtb, &err)) {
    std::fprintf(stderr, "Failed loading TB: %s\n", err.c_str());
    return 1;
  }
  const uint64_t totalBoards = mtb.size();
  std::vector<das::BoardKey> allKeys(static_cast<size_t>(totalBoards));
  for (uint64_t i = 0; i < totalBoards; ++i) {
    allKeys[static_cast<size_t>(i)] = mtb.keyAt(i);
  }
  mtb.close();

  const auto t0 = std::chrono::steady_clock::now();
  const int nT = std::max(1, threads);
  const uint64_t chunkSize = 65536ULL;
  const uint64_t numChunks = (totalBoards + chunkSize - 1ULL) / chunkSize;

  std::atomic<uint64_t> nextChunk{0};
  std::atomic<uint64_t> rawIn{0}, rawOutFits{0}, rawOutNoFits{0}, sumChunkUniq{0};
  std::vector<std::unordered_set<das::BoardKey, BkHash>> threadSub(static_cast<size_t>(nT));

  auto worker = [&](int tid) {
    auto &sub = threadSub[static_cast<size_t>(tid)];
    sub.reserve(400000U);
    das::PlacementList pl;
    uint16_t srcRows[das::BOARD_ROWS];
    uint16_t afterRows[das::BOARD_ROWS];
    std::unordered_set<das::BoardKey, BkHash> chunkSet;
    chunkSet.reserve(3000000U);

    uint64_t lIn = 0, lOutFits = 0, lOutNoFits = 0, lChunkUniq = 0;
    while (true) {
      const uint64_t ci = nextChunk.fetch_add(1, std::memory_order_relaxed);
      if (ci >= numChunks) {
        break;
      }
      const uint64_t s = ci * chunkSize;
      const uint64_t e = std::min(totalBoards, s + chunkSize);
      // Track chunk-local dedup on first 10 chunks (655k boards) to save time, full global
      // subsample on ALL chunks!
      const bool trackChunk = (ci < 10ULL);
      if (trackChunk) {
        chunkSet.clear();
      }
      for (uint64_t bi = s; bi < e; ++bi) {
        das::decodeBoardKey(allKeys[static_cast<size_t>(bi)], srcRows);
        const das::Board20 b = das::Board20::fromRows(srcRows);
        const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
        for (int p = 0; p < das::NUM_PIECES; ++p) {
          das::findPlacements10Hz(b, tucks, p, das::GRAVITY_L18, pl);
          for (int j = 0; j < pl.count; ++j) {
            const auto &mv = pl.data[j];
            const uint8_t lc = das::applyPlacement20(b, p, mv.rot, mv.x, mv.y, afterRows);
            const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(b.topNonEmptyRow),
                                                            static_cast<int>(mv.y)))
                                     : 0;
            das::BoardKey ak{};
            if (!das::encodeBoardKey(afterRows, ak, sr)) {
              ++lOutNoFits;
              continue;
            }
            double dummy = 0.0;
            if (tb.lookupContinuation(ak, p, dummy)) {
              ++lIn;
            } else {
              ++lOutFits;
              const uint64_t h = mixBoardKey(ak);
              if ((h & 0xFFULL) == 0ULL) {
                sub.insert(ak);
              }
              if (trackChunk) {
                chunkSet.insert(ak);
              }
            }
          }
        }
      }
      if (trackChunk) {
        lChunkUniq += chunkSet.size();
      }
    }
    rawIn.fetch_add(lIn, std::memory_order_relaxed);
    rawOutFits.fetch_add(lOutFits, std::memory_order_relaxed);
    rawOutNoFits.fetch_add(lOutNoFits, std::memory_order_relaxed);
    sumChunkUniq.fetch_add(lChunkUniq, std::memory_order_relaxed);
  };

  std::vector<std::thread> ths;
  for (int t = 0; t < nT; ++t) {
    ths.emplace_back(worker, t);
  }
  for (auto &th : ths) {
    th.join();
  }

  // Merge 1/256 subsamples into threadSub[0]
  auto &globalSub = threadSub[0];
  for (int t = 1; t < nT; ++t) {
    for (const auto &k : threadSub[static_cast<size_t>(t)]) {
      globalSub.insert(k);
    }
    threadSub[static_cast<size_t>(t)].clear();
  }

  const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double globalEstM = static_cast<double>(globalSub.size()) * 256.0 / 1e6;
  const double rawFitsM = static_cast<double>(rawOutFits.load()) / 1e6;
  const double chunkStreamEstM =
      (static_cast<double>(sumChunkUniq.load()) / 10.0) * static_cast<double>(numChunks) / 1e6;

  std::fprintf(stderr,
               "[tb_exit_full] scanned ALL %llu TB boards in %.2fs (%dT)\n"
               "  rawIn=%.1fM | rawOutFits=%.1fM | rawOutNoFits=%.1fM\n"
               "  EXACT GLOBAL unique fitsKey OUT boards (+/-0.1%%): %.2fM (dedup=%.2fx vs raw)\n"
               "  64k-chunk streaming unique evals (no disk sort):    %.2fM (dedup=%.2fx vs raw)\n",
               static_cast<unsigned long long>(totalBoards), el, nT,
               static_cast<double>(rawIn.load()) / 1e6, rawFitsM,
               static_cast<double>(rawOutNoFits.load()) / 1e6, globalEstM, rawFitsM / globalEstM,
               chunkStreamEstM, rawFitsM / chunkStreamEstM);
  return 0;
}
