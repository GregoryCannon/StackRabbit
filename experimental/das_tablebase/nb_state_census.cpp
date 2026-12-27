// 20-Row Next-Box State-Space Census & Ring Coverage Analyzer (SRTBV003 + SRNNV001).
//
// Modes:
//   --mode=collect  Play N games under Bloom-accelerated 2-ply TB2-exact Hybrid W2 (with optional
//                   TB-unbiased 1-ply NN top-K epsilon perturbation) and persist exact
//                   (BoardKey, visits) counts to a compact SRCEN001 binary chunk.
//   --mode=analyze  Externally bucket-merge 1+ SRCEN001 chunks (< 300 MB peak merge RAM), compute
//                   split-half reliability, visit histograms, clean/near-clean saturation curves,
//                   existing-TB audit, incremental ring compositions, and an independent pure
//                   eps=0 real-game coverage pass (state hit, ply-1 hit, and ply-1+2 !allOut
//                   coverage across every candidate core ring size).

#include "cli_utils_20row.hpp"
#include "nb_ppi_common.hpp"
#include "state_gen_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using das::Board20;
using das::BoardKey;
using das::CompactPlacement;
using das::EMPTY_KEY;
using das::InputSpeed;
using das::INVALID_BOARD_ID;
using das::MAX_PLACEMENTS;
using das::PlacementList;
using das::Rng;
using das::TinyDasNet;
using das::cli::markUniqueFlag;
using das::cli::parseNonEmptyPath;
using das::cli::tryPrefix;
using das::nb_ppi::BloomNbTablebase;
using das::nb_ppi::evaluateW2Candidates;
using das::nb_ppi::parseFlagDouble;
using das::nb_ppi::parseFlagInt;
using das::nb_ppi::W2EvalScratch;

std::atomic<bool> gStopRequested{false};

void handleSignal(int) noexcept { gStopRequested.store(true, std::memory_order_relaxed); }

constexpr char CENSUS_MAGIC[8] = {'S', 'R', 'C', 'E', 'N', '0', '0', '1'};
constexpr int MAX_MOVES_PER_GAME = 3000;
constexpr uint64_t GAME_SEED_STRIDE = 1000003ULL;
constexpr size_t COLLECT_BATCH_SIZE = 16384;
constexpr size_t NUM_MERGE_BUCKETS = 64;

struct CensusHeader {
  char magic[8];
  uint32_t level;
  uint32_t inputSpeed;
  uint32_t maxLines;
  uint32_t numGames;
  uint64_t seed;
  double epsilon;
  double margin;
  uint64_t totalMoves;
  uint64_t fitsKeyMoves;
  uint64_t uniqueBoards;
  uint64_t topOuts;
  uint64_t reserved;
};
static_assert(sizeof(CensusHeader) == 88, "CensusHeader size mismatch");

struct CensusRecord {
  uint64_t lo;
  uint64_t hi;
  uint32_t visits;
  uint32_t pad;
};
static_assert(sizeof(CensusRecord) == 24, "CensusRecord size mismatch");

struct BucketRecord {
  uint64_t lo;
  uint64_t hi;
  uint32_t visits;
  uint32_t half; // 0 or 1
};
static_assert(sizeof(BucketRecord) == 24, "BucketRecord size mismatch");

struct RankedBoard {
  BoardKey key;
  uint32_t visits;
};

template <typename Fn> void runParallel(int numThreads, Fn &&fn) {
  if (numThreads <= 1) {
    fn(0);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(numThreads));
  for (int t = 0; t < numThreads; ++t) {
    workers.emplace_back([&, t]() { fn(t); });
  }
  for (auto &w : workers) {
    w.join();
  }
}

std::string formatCountShort(size_t x) {
  char buf[24];
  if (x >= 1000000 && x % 1000000 == 0) {
    snprintf(buf, sizeof(buf), "%zuM", x / 1000000);
  } else if (x >= 1000000) {
    snprintf(buf, sizeof(buf), "%.2fM", x / 1e6);
  } else if (x >= 1000 && x % 1000 == 0) {
    snprintf(buf, sizeof(buf), "%zuk", x / 1000);
  } else if (x >= 1000) {
    snprintf(buf, sizeof(buf), "%.1fk", x / 1e3);
  } else {
    snprintf(buf, sizeof(buf), "%zu", x);
  }
  return std::string(buf);
}

// Compact open-addressing map for merging a single hash bucket (visitsA, visitsB).
class DualVisitMap {
public:
  explicit DualVisitMap(size_t initialCap = 65536) { rehash(initialCap); }

  void add(BoardKey k, uint32_t delta, uint32_t half) {
    if ((size_ + 1) * 10 > keys_.size() * 7) {
      rehash(std::max<size_t>(16, keys_.size() * 2));
    }
    size_t slot = static_cast<size_t>(das::hashBoardKeySlot(k)) & mask_;
    while (true) {
      const BoardKey cur = keys_[slot];
      if (cur == EMPTY_KEY) {
        keys_[slot] = k;
        visA_[slot] = (half == 0) ? delta : 0U;
        visB_[slot] = (half != 0) ? delta : 0U;
        ++size_;
        return;
      }
      if (cur == k) {
        uint32_t &dst = (half == 0) ? visA_[slot] : visB_[slot];
        const uint64_t sum = static_cast<uint64_t>(dst) + delta;
        dst = (sum > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(sum);
        return;
      }
      slot = (slot + 1) & mask_;
    }
  }

  template <typename Fn> void forEach(Fn &&fn) const {
    for (size_t i = 0; i < keys_.size(); ++i) {
      if (keys_[i] != EMPTY_KEY) {
        fn(keys_[i], visA_[i], visB_[i]);
      }
    }
  }

private:
  std::vector<BoardKey> keys_;
  std::vector<uint32_t> visA_;
  std::vector<uint32_t> visB_;
  size_t mask_ = 0;
  size_t size_ = 0;

  void rehash(size_t newCap) {
    size_t cap = 16;
    while (cap < newCap) {
      cap <<= 1;
    }
    std::vector<BoardKey> nk(cap, EMPTY_KEY);
    std::vector<uint32_t> na(cap, 0U);
    std::vector<uint32_t> nb(cap, 0U);
    const size_t nm = cap - 1;
    for (size_t i = 0; i < keys_.size(); ++i) {
      if (keys_[i] != EMPTY_KEY) {
        size_t s = static_cast<size_t>(das::hashBoardKeySlot(keys_[i])) & nm;
        while (nk[s] != EMPTY_KEY) {
          s = (s + 1) & nm;
        }
        nk[s] = keys_[i];
        na[s] = visA_[i];
        nb[s] = visB_[i];
      }
    }
    keys_.swap(nk);
    visA_.swap(na);
    visB_.swap(nb);
    mask_ = nm;
  }
};

// Compact read-only ring-bucket lookup table with a SurfHoles blocked Bloom filter.
// Packs (allBucket, cleanBucket, h01Bucket) in 4 bits each (0..14 = cutoff index, 15 = miss)
// into a single uint16_t per slot (18 B/slot total vs 28 B/slot for 3x uint32_t).
struct BucketTriple {
  uint8_t allB;
  uint8_t cleanB;
  uint8_t h01B;
};

class FlatRingIndex {
public:
  static constexpr uint8_t MISS = 15U;
  static constexpr size_t MAX_CUTS = 15;

  void build(const std::vector<RankedBoard> &ranked, const std::vector<size_t> &cuts) {
    assert(cuts.size() <= MAX_CUTS);
    if (ranked.empty() || cuts.empty()) {
      return;
    }
    size_t cap = 16;
    while (cap * 6 < ranked.size() * 10) {
      cap <<= 1;
    }
    keys_.assign(cap, EMPTY_KEY);
    packed_.assign(cap, pack(MISS, MISS, MISS));
    mask_ = cap - 1;

    // Blocked Bloom filter keyed on 54-bit (surface[0..9], numHoles) prefix (~8-16 bits/board).
    size_t bWords = 1024;
    while (bWords * 8 < ranked.size()) {
      bWords <<= 1;
    }
    bloomWords_.assign(bWords, 0ULL);
    bloomMask_ = bWords - 1;

    auto rankToBucket = [&](size_t rank) noexcept -> uint8_t {
      for (size_t ci = 0; ci < cuts.size(); ++ci) {
        if (rank < cuts[ci]) {
          return static_cast<uint8_t>(ci);
        }
      }
      return MISS;
    };

    size_t cRank = 0;
    size_t h01Rank = 0;
    for (size_t i = 0; i < ranked.size(); ++i) {
      const BoardKey k = ranked[i].key;
      const int holes = das::boardKeyNumHoles(k);
      const uint8_t ab = rankToBucket(i);
      const uint8_t cb = (holes == 0) ? rankToBucket(cRank++) : MISS;
      const uint8_t hb = (holes <= 1) ? rankToBucket(h01Rank++) : MISS;

      size_t slot = static_cast<size_t>(das::hashBoardKeySlot(k)) & mask_;
      while (keys_[slot] != EMPTY_KEY) {
        slot = (slot + 1) & mask_;
      }
      keys_[slot] = k;
      packed_[slot] = pack(ab, cb, hb);

      const uint64_t sh = bloomHash(k.lo);
      bloomWords_[sh & bloomMask_] |= bloomMaskWord(sh);
    }
  }

  bool mightContainSurfHoles(uint64_t keyLoPrefix54) const noexcept {
    if (bloomWords_.empty()) {
      return false;
    }
    const uint64_t sh = bloomHash(keyLoPrefix54);
    const uint64_t m = bloomMaskWord(sh);
    return (bloomWords_[sh & bloomMask_] & m) == m;
  }

  BucketTriple findUnfiltered(BoardKey k) const noexcept {
    if (keys_.empty()) {
      return {MISS, MISS, MISS};
    }
    size_t slot = static_cast<size_t>(das::hashBoardKeySlot(k)) & mask_;
    while (true) {
      const BoardKey cur = keys_[slot];
      if (cur == EMPTY_KEY) {
        return {MISS, MISS, MISS};
      }
      if (cur == k) {
        const uint16_t p = packed_[slot];
        return {static_cast<uint8_t>(p & 0xFU), static_cast<uint8_t>((p >> 4) & 0xFU),
                static_cast<uint8_t>((p >> 8) & 0xFU)};
      }
      slot = (slot + 1) & mask_;
    }
  }

  BucketTriple find(BoardKey k) const noexcept {
    if (keys_.empty() || !mightContainSurfHoles(k.lo)) {
      return {MISS, MISS, MISS};
    }
    return findUnfiltered(k);
  }

private:
  static constexpr uint64_t SURF_HOLES_MASK = (1ULL << 54) - 1ULL;

  static constexpr uint16_t pack(uint8_t a, uint8_t c, uint8_t h) noexcept {
    return static_cast<uint16_t>((a & 0xFU) | ((c & 0xFU) << 4) | ((h & 0xFU) << 8));
  }

  static uint64_t bloomHash(uint64_t keyLo) noexcept {
    return das::detail::splitmix64Mix(keyLo & SURF_HOLES_MASK);
  }

  static uint64_t bloomMaskWord(uint64_t h) noexcept {
    // Use upper bits [32..55] so word index (lower bits) stays uncorrelated past 67M boards.
    const uint64_t b0 = 1ULL << ((h >> 32) & 63U);
    const uint64_t b1 = 1ULL << ((h >> 38) & 63U);
    const uint64_t b2 = 1ULL << ((h >> 44) & 63U);
    const uint64_t b3 = 1ULL << ((h >> 50) & 63U);
    return b0 | b1 | b2 | b3;
  }

  std::vector<BoardKey> keys_;
  std::vector<uint16_t> packed_;
  std::vector<uint64_t> bloomWords_;
  size_t mask_ = 0;
  size_t bloomMask_ = 0;
};

struct CompositionStats {
  uint64_t count = 0;
  uint64_t visits = 0;
  uint64_t holes0 = 0;
  uint64_t holes1 = 0;
  uint64_t holes2 = 0;
  uint64_t holes3p = 0;
  uint64_t hLe8 = 0;
  uint64_t h9_11 = 0;
  uint64_t h12_14 = 0;
  uint64_t hGe15 = 0;
  uint64_t wellOpen = 0; // col 9 height == 0

  void add(BoardKey k, uint64_t v) noexcept {
    ++count;
    visits += v;
    const int holes = das::boardKeyNumHoles(k);
    if (holes == 0) {
      ++holes0;
    } else if (holes == 1) {
      ++holes1;
    } else if (holes == 2) {
      ++holes2;
    } else {
      ++holes3p;
    }
    const int maxH = das::boardKeyMaxHeight(k);
    if (maxH <= 8) {
      ++hLe8;
    } else if (maxH <= 11) {
      ++h9_11;
    } else if (maxH <= 14) {
      ++h12_14;
    } else {
      ++hGe15;
    }
    if (das::boardKeySurfaceCol(k, 9) == 0) {
      ++wellOpen;
    }
  }
};

struct CliArgs {
  std::string mode;
  std::string tbPath;
  std::string nnPath;
  std::string outPath;
  std::string chunksCsv;
  std::string reportPath;
  std::string tmpDir;
  std::string extractOut;
  int extractMaxBoards = 0;
  int extractMaxHoles = 9;
  int numGames = 100000;
  int maxLines = 230;
  double epsilon = 0.02;
  int exploreTopK = 4;
  double margin = 0.15;
  int evalGames = 2000;
  int evalPly2Games = 200;
  bool evalPly2Explicit = false;
  uint64_t seed = 90000000ULL;
  uint64_t evalSeed = 95000000ULL;
  int threads = 10;
};

void printUsage(const char *prog) {
  fprintf(stderr,
          "Usage:\n"
          "  Collect: %s --mode=collect --tb=TB --nn=NN --out=CHUNK.bin [options]\n"
          "  Analyze: %s --mode=analyze --chunks=C0,C1,... --tb=TB --nn=NN [options]\n"
          "Collect options:\n"
          "  --games=N (100000) --max-lines=N (230) --eps=F (0.02) --explore-topk=N (4)\n"
          "  --margin=F (0.15) --seed=U64 (90000000) --threads=N (10)\n"
          "Analyze options:\n"
          "  --eval-games=N (2000) --eval-ply2-games=N (200) --eval-seed=U64 (95000000)\n"
          "  --margin=F (0.15) --tmp-dir=DIR --out-report=PATH --threads=N (10)\n"
          "  --extract-out=PATH --extract-max-boards=N --extract-max-holes=N (9, visits>=2)\n",
          prog, prog);
}

bool parseArgs(int argc, char **argv, CliArgs &a) {
  std::unordered_set<std::string> seen;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    std::string_view val;
    if (arg == "-h" || arg == "--help") {
      printUsage(argv[0]);
      std::exit(0);
    } else if (tryPrefix(arg, "--mode=", val)) {
      if (!markUniqueFlag(seen, "--mode"))
        return false;
      if (val != "collect" && val != "analyze") {
        fprintf(stderr, "Error: --mode must be collect or analyze\n");
        return false;
      }
      a.mode = std::string(val);
    } else if (tryPrefix(arg, "--tb=", val)) {
      if (!markUniqueFlag(seen, "--tb") || !parseNonEmptyPath(val, "--tb", a.tbPath))
        return false;
    } else if (tryPrefix(arg, "--nn=", val)) {
      if (!markUniqueFlag(seen, "--nn") || !parseNonEmptyPath(val, "--nn", a.nnPath))
        return false;
    } else if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seen, "--out") || !parseNonEmptyPath(val, "--out", a.outPath))
        return false;
    } else if (tryPrefix(arg, "--chunks=", val)) {
      if (!markUniqueFlag(seen, "--chunks") || !parseNonEmptyPath(val, "--chunks", a.chunksCsv))
        return false;
    } else if (tryPrefix(arg, "--out-report=", val)) {
      if (!markUniqueFlag(seen, "--out-report")
          || !parseNonEmptyPath(val, "--out-report", a.reportPath))
        return false;
    } else if (tryPrefix(arg, "--tmp-dir=", val)) {
      if (!markUniqueFlag(seen, "--tmp-dir") || !parseNonEmptyPath(val, "--tmp-dir", a.tmpDir))
        return false;
    } else if (tryPrefix(arg, "--extract-out=", val)) {
      if (!markUniqueFlag(seen, "--extract-out")
          || !parseNonEmptyPath(val, "--extract-out", a.extractOut))
        return false;
    } else if (tryPrefix(arg, "--extract-max-boards=", val)) {
      if (!markUniqueFlag(seen, "--extract-max-boards")
          || !parseFlagInt(val, "--extract-max-boards", 1, 100000000, a.extractMaxBoards))
        return false;
    } else if (tryPrefix(arg, "--extract-max-holes=", val)) {
      if (!markUniqueFlag(seen, "--extract-max-holes")
          || !parseFlagInt(val, "--extract-max-holes", 0, 9, a.extractMaxHoles))
        return false;
    } else if (tryPrefix(arg, "--games=", val)) {
      if (!markUniqueFlag(seen, "--games")
          || !parseFlagInt(val, "--games", 1, 10000000, a.numGames))
        return false;
    } else if (tryPrefix(arg, "--max-lines=", val)) {
      if (!markUniqueFlag(seen, "--max-lines")
          || !parseFlagInt(val, "--max-lines", 1, 10000, a.maxLines))
        return false;
    } else if (tryPrefix(arg, "--eps=", val)) {
      if (!markUniqueFlag(seen, "--eps")
          || !parseFlagDouble(val, "--eps", 0.0, 1.0, false, a.epsilon))
        return false;
    } else if (tryPrefix(arg, "--explore-topk=", val)) {
      if (!markUniqueFlag(seen, "--explore-topk")
          || !parseFlagInt(val, "--explore-topk", 1, MAX_PLACEMENTS, a.exploreTopK))
        return false;
    } else if (tryPrefix(arg, "--margin=", val)) {
      if (!markUniqueFlag(seen, "--margin")
          || !parseFlagDouble(val, "--margin", 0.0, 10.0, false, a.margin))
        return false;
    } else if (tryPrefix(arg, "--eval-games=", val)) {
      if (!markUniqueFlag(seen, "--eval-games")
          || !parseFlagInt(val, "--eval-games", 0, 1000000, a.evalGames))
        return false;
    } else if (tryPrefix(arg, "--eval-ply2-games=", val)) {
      if (!markUniqueFlag(seen, "--eval-ply2-games")
          || !parseFlagInt(val, "--eval-ply2-games", 0, 100000, a.evalPly2Games))
        return false;
      a.evalPly2Explicit = true;
    } else if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seen, "--seed")
          || !parseFlagInt(val, "--seed", uint64_t{0}, std::numeric_limits<uint64_t>::max(),
                           a.seed))
        return false;
    } else if (tryPrefix(arg, "--eval-seed=", val)) {
      if (!markUniqueFlag(seen, "--eval-seed")
          || !parseFlagInt(val, "--eval-seed", uint64_t{0}, std::numeric_limits<uint64_t>::max(),
                           a.evalSeed))
        return false;
    } else if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seen, "--threads") || !parseFlagInt(val, "--threads", 1, 128, a.threads))
        return false;
    } else {
      fprintf(stderr, "Error: unknown argument: %.*s\n", static_cast<int>(arg.size()), arg.data());
      return false;
    }
  }
  if (a.mode.empty() || a.tbPath.empty() || a.nnPath.empty()) {
    fprintf(stderr, "Error: --mode, --tb, and --nn are required\n");
    return false;
  }

  auto forbidFlag = [&](const char *flag, const char *modeName) -> bool {
    if (seen.count(flag) != 0) {
      fprintf(stderr, "Error: %s is invalid in --mode=%s\n", flag, modeName);
      return false;
    }
    return true;
  };

  if (a.mode == "collect") {
    if (a.outPath.empty()) {
      fprintf(stderr, "Error: --mode=collect requires --out=CHUNK.bin\n");
      return false;
    }
    for (const char *f :
         {"--chunks", "--out-report", "--tmp-dir", "--eval-games", "--eval-ply2-games",
          "--eval-seed", "--extract-out", "--extract-max-boards", "--extract-max-holes"}) {
      if (!forbidFlag(f, "collect"))
        return false;
    }
  } else {
    if (a.chunksCsv.empty()) {
      fprintf(stderr, "Error: --mode=analyze requires --chunks=C0,C1,...\n");
      return false;
    }
    for (const char *f : {"--out", "--games", "--max-lines", "--eps", "--explore-topk", "--seed"}) {
      if (!forbidFlag(f, "analyze"))
        return false;
    }
    if (a.extractOut.empty()
        && (seen.count("--extract-max-boards") != 0 || seen.count("--extract-max-holes") != 0)) {
      fprintf(stderr, "Error: --extract-max-boards/--extract-max-holes require --extract-out\n");
      return false;
    }
    if (!a.extractOut.empty() && a.extractMaxBoards <= 0) {
      fprintf(stderr, "Error: --extract-out requires --extract-max-boards > 0\n");
      return false;
    }
    if (a.evalPly2Games > a.evalGames) {
      if (a.evalPly2Explicit) {
        fprintf(stderr, "Error: --eval-ply2-games (%d) exceeds --eval-games (%d)\n",
                a.evalPly2Games, a.evalGames);
        return false;
      }
      a.evalPly2Games = a.evalGames;
    }
  }
  return true;
}

bool loadModel(const std::string &tbPath, const std::string &nnPath, BloomNbTablebase &tb,
               TinyDasNet &nn) {
  std::string err;
  if (!tb.open(tbPath, &err)) {
    fprintf(stderr, "Error loading TB: %s\n", err.c_str());
    return false;
  }
  if (!nn.loadForMode(nnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error loading NN: %s\n", err.c_str());
    return false;
  }
  if (!das::nnLevelMatches(nn, tb.level())
      || nn.rngMode != tb.rngMode()
      || nn.inputSpeed != tb.inputSpeed()
      || nn.isFiniteHorizon()
      || nn.outDim != das::NUM_PIECES) {
    fprintf(stderr, "Error: TB/NN metadata mismatch (expected stationary 7-output NextBox)\n");
    return false;
  }
  return true;
}

bool writeChunkAtomic(const std::string &path, const CensusHeader &hdr,
                      const std::vector<std::pair<BoardKey, uint32_t>> &entries) {
  namespace fs = std::filesystem;
  const fs::path target(path);
  if (target.has_parent_path() && !target.parent_path().empty()) {
    std::error_code ec;
    fs::create_directories(target.parent_path(), ec);
    if (ec) {
      fprintf(stderr, "Error: cannot create parent dir for %s: %s\n", path.c_str(),
              ec.message().c_str());
      return false;
    }
  }
  const std::string tmpPath = path + ".tmp." + std::to_string(static_cast<long long>(getpid()));
  auto cleanupTmp = [&]() {
    std::error_code ec;
    fs::remove(tmpPath, ec);
  };
  {
    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    if (!out) {
      fprintf(stderr, "Error: cannot open %s for writing\n", tmpPath.c_str());
      return false;
    }
    out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    std::vector<CensusRecord> buf;
    buf.reserve(65536);
    for (const auto &kv : entries) {
      buf.push_back({kv.first.lo, kv.first.hi, kv.second, 0U});
      if (buf.size() == 65536) {
        out.write(reinterpret_cast<const char *>(buf.data()),
                  static_cast<std::streamsize>(buf.size() * sizeof(CensusRecord)));
        if (!out.good()) {
          cleanupTmp();
          fprintf(stderr, "Error: write failed for %s\n", tmpPath.c_str());
          return false;
        }
        buf.clear();
      }
    }
    if (!buf.empty()) {
      out.write(reinterpret_cast<const char *>(buf.data()),
                static_cast<std::streamsize>(buf.size() * sizeof(CensusRecord)));
    }
    out.flush();
    out.close();
    if (!out) {
      cleanupTmp();
      fprintf(stderr, "Error: flush/close failed for %s\n", tmpPath.c_str());
      return false;
    }
  }
  std::error_code ec;
  fs::rename(tmpPath, target, ec);
  if (ec) {
    cleanupTmp();
    fprintf(stderr, "Error: rename %s -> %s failed: %s\n", tmpPath.c_str(), path.c_str(),
            ec.message().c_str());
    return false;
  }
  return true;
}

int runCollect(const CliArgs &a, const BloomNbTablebase &tb, const TinyDasNet &nn) {
  const auto t0 = Clock::now();
  printf("Collecting %s NB state census: games=%d maxLines=%d eps=%.4f topK=%d margin=%.3f "
         "seed=%llu threads=%d\n",
         das::inputSpeedName(tb.inputSpeed()), a.numGames, a.maxLines, a.epsilon, a.exploreTopK,
         a.margin, static_cast<unsigned long long>(a.seed), a.threads);
  printf("  TB: %s (%zu boards, L%d, %s, gamma=%.5f [%s])\n", a.tbPath.c_str(), tb.size(),
         tb.level(), das::inputSpeedName(tb.inputSpeed()), tb.gamma(),
         das::discountModeName(tb.discountMode()));
  fflush(stdout);

  das::ShardedVisitCounter20 counter;
  std::atomic<int> nextGame{0};
  std::atomic<int> gamesDone{0};
  std::atomic<uint64_t> totalMoves{0};
  std::atomic<uint64_t> fitsKeyMoves{0};
  std::atomic<uint64_t> inTbMoves{0};
  std::atomic<uint64_t> outTb2Moves{0};
  std::atomic<uint64_t> allOutMoves{0};
  std::atomic<uint64_t> topOuts{0};
  std::atomic<int> nextPct{10};

  runParallel(a.threads, [&](int tid) {
    W2EvalScratch sc;
    std::vector<BoardKey> batch;
    batch.reserve(COLLECT_BATCH_SIZE);
    das::ShardedVisitCounter20::ShardBuckets byShard;
    std::vector<int> order;
    order.reserve(MAX_PLACEMENTS);
    const size_t shardStart =
        static_cast<size_t>(tid * 7) & (das::ShardedVisitCounter20::NUM_SHARDS - 1);

    auto flushBatch = [&]() {
      if (!batch.empty()) {
        counter.addBatch(batch, byShard, 0U, nullptr, shardStart);
        batch.clear();
      }
    };

    while (!gStopRequested.load(std::memory_order_relaxed)) {
      const int g = nextGame.fetch_add(1, std::memory_order_relaxed);
      if (g >= a.numGames) {
        break;
      }
      Rng rng(a.seed + static_cast<uint64_t>(g) * GAME_SEED_STRIDE);
      uint16_t rows[das::BOARD_ROWS] = {};
      int curP = rng.sampleOpeningPiece(tb.rngMode());
      int nextP = rng.sampleNextPiece(tb.rngMode(), curP);
      int lines = 0;
      uint64_t gMoves = 0;
      uint64_t gFits = 0;
      uint64_t gInTb = 0;
      uint64_t gTb2 = 0;
      uint64_t gAllOut = 0;
      bool died = false;

      BoardKey curBk{};
      bool curFits = das::encodeBoardKey(rows, curBk);

      while (lines < a.maxLines && gMoves < MAX_MOVES_PER_GAME) {
        const Board20 b = Board20::fromRows(rows);
        const bool explore = (a.epsilon > 0.0 && rng.nextUniform01() < a.epsilon);
        evaluateW2Candidates(b, curP, nextP, tb, nn, a.margin,
                             /*scoreUngroundedPly1Nn=*/false,
                             /*scoreAllForRank=*/false, sc);
        if (!sc.res.found) {
          died = true;
          break;
        }
        // Record only active non-terminal decision boards so fitsKeyMoves <= totalMoves.
        if (curFits) {
          ++gFits;
          batch.push_back(curBk);
          if (batch.size() >= COLLECT_BATCH_SIZE) {
            flushBatch();
          }
        }
        int chosen = sc.res.bestIdx;
        if (explore && sc.res.count > 1) {
          // TB-unbiased 1-ply NN top-K exploration across ALL legal moves (both in-TB and
          // out-of-TB) gated on ply-2 survival so guaranteed instant-topout moves never enter
          // top-K.
          const auto &disc = tb.disc();
          const int grav = tb.gravity();
          double nnQ[MAX_PLACEMENTS];
          order.clear();
          for (int i = 0; i < sc.res.count; ++i) {
            const auto &c = sc.res.cands[i];
            const bool aliveNext = c.inTb || c.ply2HasMove;
            const double vNext =
                (c.fitsKey && aliveNext)
                    ? std::max(0.0, das::nb_ppi::evalNnPiece(nn, c.rows, nextP, grav))
                    : 0.0;
            nnQ[i] = das::REWARD_NORM_TETRIS[c.lc] + disc.f[c.lc] * vNext;
            order.push_back(i);
          }
          std::sort(order.begin(), order.end(), [&](int lhs, int rhs) {
            if (nnQ[lhs] != nnQ[rhs]) {
              return nnQ[lhs] > nnQ[rhs];
            }
            return lhs < rhs;
          });
          const int hi = std::min<int>(static_cast<int>(order.size()), a.exploreTopK);
          chosen = order[static_cast<size_t>(rng.nextInt(hi))];
        }
        const auto &mv = sc.res.cands[chosen];
        ++gMoves;
        if (mv.inTb) {
          ++gInTb;
        } else if (mv.hasTb2) {
          ++gTb2;
        } else {
          ++gAllOut;
        }
        std::memcpy(rows, mv.rows, sizeof(rows));
        curBk = mv.key;
        curFits = mv.fitsKey;
        lines += mv.lc;
        curP = nextP;
        nextP = rng.sampleNextPiece(tb.rngMode(), curP);
      }

      totalMoves.fetch_add(gMoves, std::memory_order_relaxed);
      fitsKeyMoves.fetch_add(gFits, std::memory_order_relaxed);
      inTbMoves.fetch_add(gInTb, std::memory_order_relaxed);
      outTb2Moves.fetch_add(gTb2, std::memory_order_relaxed);
      allOutMoves.fetch_add(gAllOut, std::memory_order_relaxed);
      if (died) {
        topOuts.fetch_add(1, std::memory_order_relaxed);
      }
      const int done = gamesDone.fetch_add(1, std::memory_order_relaxed) + 1;
      const int pct = static_cast<int>((static_cast<int64_t>(done) * 100) / a.numGames);
      int expected = nextPct.load(std::memory_order_relaxed);
      while (pct >= expected && expected <= 100) {
        const int nextTarget = std::min(100, ((pct / 10) + 1) * 10);
        if (nextPct.compare_exchange_weak(expected, std::max(expected + 10, nextTarget),
                                          std::memory_order_relaxed)) {
          const double el = std::chrono::duration<double>(Clock::now() - t0).count();
          const uint64_t mvNow = totalMoves.load(std::memory_order_relaxed);
          const double eta = (done > 0) ? el * (a.numGames - done) / done : 0.0;
          printf(
              "  [census] %d/%d (%d%%) moves=%.2fM (%.0f mv/s) topOut=%.2f%% el=%.1fs ETA=%.1fs\n",
              done, a.numGames, pct, mvNow / 1e6, mvNow / std::max(el, 1e-6),
              100.0 * topOuts.load(std::memory_order_relaxed) / std::max(done, 1), el, eta);
          fflush(stdout);
          break;
        }
      }
    }
    flushBatch();
  });

  const auto tDrain = Clock::now();
  auto entries = counter.drainAndRelease();
  const double drainSec = std::chrono::duration<double>(Clock::now() - tDrain).count();

  CensusHeader hdr{};
  std::memcpy(hdr.magic, CENSUS_MAGIC, 8);
  hdr.level = static_cast<uint32_t>(tb.level());
  hdr.inputSpeed = static_cast<uint32_t>(tb.inputSpeed());
  hdr.maxLines = static_cast<uint32_t>(a.maxLines);
  hdr.numGames = static_cast<uint32_t>(gamesDone.load());
  hdr.seed = a.seed;
  hdr.epsilon = a.epsilon;
  hdr.margin = a.margin;
  hdr.totalMoves = totalMoves.load();
  hdr.fitsKeyMoves = fitsKeyMoves.load();
  hdr.uniqueBoards = entries.size();
  hdr.topOuts = topOuts.load();

  if (!writeChunkAtomic(a.outPath, hdr, entries)) {
    return 1;
  }

  const double totalSec = std::chrono::duration<double>(Clock::now() - t0).count();
  const double mv = static_cast<double>(std::max<uint64_t>(1, hdr.totalMoves));
  printf("DONE collect -> %s\n", a.outPath.c_str());
  printf("  games=%u (topOut=%llu, %.2f%%) | moves=%llu (fitsKey=%llu, %.3f%%) | uniques=%llu\n",
         hdr.numGames, static_cast<unsigned long long>(hdr.topOuts),
         100.0 * hdr.topOuts / std::max<uint32_t>(1, hdr.numGames),
         static_cast<unsigned long long>(hdr.totalMoves),
         static_cast<unsigned long long>(hdr.fitsKeyMoves), 100.0 * hdr.fitsKeyMoves / mv,
         static_cast<unsigned long long>(hdr.uniqueBoards));
  printf(
      "  chosen: inTb=%.2f%% outTb2=%.2f%% allOut=%.2f%% | wall=%.1fs (drain=%.1fs, %.0f mv/s)\n",
      100.0 * inTbMoves.load() / mv, 100.0 * outTb2Moves.load() / mv,
      100.0 * allOutMoves.load() / mv, totalSec, drainSec,
      hdr.totalMoves / std::max(totalSec, 1e-6));
  return gStopRequested.load() ? 130 : 0;
}

bool parseChunksCsvStrict(const std::string &csv, std::vector<std::string> &out) {
  out.clear();
  std::unordered_set<std::string> canonSeen;
  size_t start = 0;
  while (true) {
    const size_t comma = csv.find(',', start);
    const size_t end = (comma == std::string::npos) ? csv.size() : comma;
    if (end == start) {
      fprintf(stderr, "Error: empty entry in --chunks list '%s'\n", csv.c_str());
      return false;
    }
    const std::string tok = csv.substr(start, end - start);
    std::error_code ec;
    const std::string canon = std::filesystem::weakly_canonical(tok, ec).string();
    const std::string key = ec ? tok : canon;
    if (!canonSeen.insert(key).second) {
      fprintf(stderr, "Error: duplicate chunk path in --chunks: %s\n", tok.c_str());
      return false;
    }
    out.push_back(tok);
    if (comma == std::string::npos) {
      break;
    }
    start = comma + 1;
  }
  return !out.empty();
}

struct TempDirGuard {
  std::filesystem::path dir;
  ~TempDirGuard() { cleanup(); }
  void cleanup() noexcept {
    if (!dir.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
      dir.clear();
    }
  }
};

// Scans rankedGe2 directly with an optional hole ceiling (maxHoles < 0 means all boards)
// without materializing separate filtered vector copies.
void printCompositionTable(std::ostringstream &rep, const std::string &title,
                           const std::vector<RankedBoard> &items, int maxHoles,
                           uint64_t totalVisitsDenom, const std::vector<size_t> &rawCutoffs) {
  rep << "\n=== " << title << " ===\n";
  rep << "Ring (rank range)       |     Count |   MinVis | RingVis% | CumVis% |   h0%   h1%   h2%  "
         "h3+% |  H<=8  9-11 12-14  >=15 | c9==0%\n";
  rep << "------------------------+-----------+----------+----------+---------+--------------------"
         "-----+-------------------------+-------\n";

  std::vector<size_t> sortedRaw = rawCutoffs;
  std::sort(sortedRaw.begin(), sortedRaw.end());
  std::vector<size_t> cuts;
  cuts.reserve(sortedRaw.size());
  for (size_t c : sortedRaw) {
    if (c > 0 && (cuts.empty() || c > cuts.back())) {
      cuts.push_back(c);
    }
  }
  if (cuts.empty()) {
    return;
  }

  size_t cutIdx = 0;
  size_t filteredIdx = 0;
  size_t prevRank = 0;
  uint64_t cumVis = 0;
  uint32_t lastMinVis = 0;
  CompositionStats st;

  auto emitRow = [&](size_t endRank) {
    if (st.count == 0) {
      return;
    }
    cumVis += st.visits;
    const double n = static_cast<double>(st.count);
    const double d = static_cast<double>(std::max<uint64_t>(1, totalVisitsDenom));
    const std::string b0 = formatCountShort(prevRank);
    const std::string b1 = formatCountShort(endRank);
    char label[32];
    snprintf(label, sizeof(label), "%8s -> %-8s", b0.c_str(), b1.c_str());

    char line[256];
    snprintf(line, sizeof(line),
             "%-23s | %9llu | %8u | %7.2f%% | %6.2f%% | %5.1f %5.1f %5.1f %5.1f | %5.1f %5.1f "
             "%5.1f %5.1f | %5.1f%%\n",
             label, static_cast<unsigned long long>(st.count), lastMinVis, 100.0 * st.visits / d,
             100.0 * cumVis / d, 100.0 * st.holes0 / n, 100.0 * st.holes1 / n,
             100.0 * st.holes2 / n, 100.0 * st.holes3p / n, 100.0 * st.hLe8 / n,
             100.0 * st.h9_11 / n, 100.0 * st.h12_14 / n, 100.0 * st.hGe15 / n,
             100.0 * st.wellOpen / n);
    rep << line;
    prevRank = endRank;
    st = CompositionStats{};
  };

  for (const auto &rb : items) {
    if (maxHoles >= 0 && das::boardKeyNumHoles(rb.key) > maxHoles) {
      continue;
    }
    st.add(rb.key, rb.visits);
    lastMinVis = rb.visits;
    ++filteredIdx;
    while (cutIdx < cuts.size() && filteredIdx == cuts[cutIdx]) {
      emitRow(filteredIdx);
      ++cutIdx;
    }
  }
  if (st.count > 0) {
    emitRow(filteredIdx);
  }
}

struct ChunkSummary {
  uint64_t totalGames = 0;
  uint64_t totalMoves = 0;
  uint64_t totalFitsKeyMoves = 0;
  uint64_t totalTopOuts = 0;
  uint32_t expectedLevel = 0;
  uint32_t expectedSpeed = 0;
  uint32_t expectedMaxLines = 0;
  double epsWeightedSum = 0.0;
};

int partitionChunksToBuckets(const std::vector<std::string> &chunkPaths, const BloomNbTablebase &tb,
                             const std::filesystem::path &tmpDir, ChunkSummary &sum) {
  std::vector<std::ofstream> bOut(NUM_MERGE_BUCKETS);
  std::vector<std::vector<BucketRecord>> bBuf(NUM_MERGE_BUCKETS);
  for (size_t b = 0; b < NUM_MERGE_BUCKETS; ++b) {
    bOut[b].open((tmpDir / ("b" + std::to_string(b) + ".bin")).string(),
                 std::ios::binary | std::ios::trunc);
    if (!bOut[b]) {
      fprintf(stderr, "Error: cannot open temp bucket %zu in %s\n", b, tmpDir.c_str());
      return 1;
    }
    bBuf[b].reserve(8192);
  }

  const size_t halfSplit = chunkPaths.size() / 2;
  std::vector<CensusRecord> readBuf(65536);
  double firstEps = 0.0;
  double firstMargin = 0.0;

  for (size_t ci = 0; ci < chunkPaths.size(); ++ci) {
    if (gStopRequested.load(std::memory_order_relaxed)) {
      return 130;
    }
    std::error_code ec;
    const uint64_t fSize = std::filesystem::file_size(chunkPaths[ci], ec);
    if (ec || fSize < sizeof(CensusHeader)) {
      fprintf(stderr, "Error: cannot stat or too small chunk %s\n", chunkPaths[ci].c_str());
      return 1;
    }
    std::ifstream in(chunkPaths[ci], std::ios::binary);
    if (!in) {
      fprintf(stderr, "Error: cannot open chunk %s\n", chunkPaths[ci].c_str());
      return 1;
    }
    CensusHeader hdr{};
    in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!in || std::memcmp(hdr.magic, CENSUS_MAGIC, 8) != 0) {
      fprintf(stderr, "Error: invalid SRCEN001 header in %s\n", chunkPaths[ci].c_str());
      return 1;
    }
    const uint64_t payloadBytes = fSize - sizeof(CensusHeader);
    if (payloadBytes % sizeof(CensusRecord) != 0
        || payloadBytes / sizeof(CensusRecord) != hdr.uniqueBoards) {
      fprintf(stderr, "Error: chunk %s payload size mismatch (%llu bytes vs %llu records)\n",
              chunkPaths[ci].c_str(), static_cast<unsigned long long>(payloadBytes),
              static_cast<unsigned long long>(hdr.uniqueBoards));
      return 1;
    }
    if (ci == 0) {
      sum.expectedLevel = hdr.level;
      sum.expectedSpeed = hdr.inputSpeed;
      sum.expectedMaxLines = hdr.maxLines;
      firstEps = hdr.epsilon;
      firstMargin = hdr.margin;
    } else {
      if (hdr.level != sum.expectedLevel
          || hdr.inputSpeed != sum.expectedSpeed
          || hdr.maxLines != sum.expectedMaxLines) {
        fprintf(stderr, "Error: chunk metadata mismatch in %s\n", chunkPaths[ci].c_str());
        return 1;
      }
      if (std::abs(hdr.epsilon - firstEps) > 1e-9 || std::abs(hdr.margin - firstMargin) > 1e-9) {
        fprintf(stderr,
                "Warning: chunk %s eps/margin (%.4f/%.3f) differs from chunk 0 (%.4f/%.3f)\n",
                chunkPaths[ci].c_str(), hdr.epsilon, hdr.margin, firstEps, firstMargin);
      }
    }
    if (hdr.level != static_cast<uint32_t>(tb.level())
        || hdr.inputSpeed != static_cast<uint32_t>(tb.inputSpeed())) {
      fprintf(stderr, "Error: chunk regime mismatches TB\n");
      return 1;
    }
    sum.totalGames += hdr.numGames;
    sum.totalMoves += hdr.totalMoves;
    sum.totalFitsKeyMoves += hdr.fitsKeyMoves;
    sum.totalTopOuts += hdr.topOuts;
    sum.epsWeightedSum += hdr.epsilon * static_cast<double>(hdr.numGames);

    const uint32_t half = (chunkPaths.size() >= 2 && ci >= halfSplit) ? 1U : 0U;
    uint64_t rem = hdr.uniqueBoards;
    while (rem > 0) {
      if (gStopRequested.load(std::memory_order_relaxed)) {
        return 130;
      }
      const size_t take = static_cast<size_t>(std::min<uint64_t>(rem, readBuf.size()));
      in.read(reinterpret_cast<char *>(readBuf.data()),
              static_cast<std::streamsize>(take * sizeof(CensusRecord)));
      if (!in) {
        fprintf(stderr, "Error: truncated read in chunk %s\n", chunkPaths[ci].c_str());
        return 1;
      }
      for (size_t j = 0; j < take; ++j) {
        const BoardKey k{readBuf[j].lo, readBuf[j].hi};
        if (k == EMPTY_KEY || readBuf[j].visits == 0U) {
          fprintf(stderr, "Error: corrupt record (EMPTY_KEY or visits==0) in %s\n",
                  chunkPaths[ci].c_str());
          return 1;
        }
        const size_t b = static_cast<size_t>(das::hashBoardKeyShard(k)) & (NUM_MERGE_BUCKETS - 1);
        bBuf[b].push_back({k.lo, k.hi, readBuf[j].visits, half});
        if (bBuf[b].size() == 8192) {
          bOut[b].write(reinterpret_cast<const char *>(bBuf[b].data()),
                        static_cast<std::streamsize>(bBuf[b].size() * sizeof(BucketRecord)));
          if (!bOut[b].good()) {
            fprintf(stderr, "Error: temp bucket %zu write failed (disk full?)\n", b);
            return 1;
          }
          bBuf[b].clear();
        }
      }
      rem -= take;
    }
  }

  for (size_t b = 0; b < NUM_MERGE_BUCKETS; ++b) {
    if (!bBuf[b].empty()) {
      bOut[b].write(reinterpret_cast<const char *>(bBuf[b].data()),
                    static_cast<std::streamsize>(bBuf[b].size() * sizeof(BucketRecord)));
    }
    bOut[b].flush();
    bOut[b].close();
    if (!bOut[b]) {
      fprintf(stderr, "Error: temp bucket %zu flush/close failed (disk full?)\n", b);
      return 1;
    }
  }
  return 0;
}

int runAnalyze(const CliArgs &a, const BloomNbTablebase &tb, const TinyDasNet &nn) {
  const auto t0 = Clock::now();
  std::vector<std::string> chunkPaths;
  if (!parseChunksCsvStrict(a.chunksCsv, chunkPaths)) {
    return 1;
  }

  // Default temp dir next to report or first chunk to avoid Linux RAM-backed /tmp tmpfs hazards.
  std::filesystem::path baseTmp;
  if (!a.tmpDir.empty()) {
    baseTmp = a.tmpDir;
  } else if (!a.reportPath.empty() && std::filesystem::path(a.reportPath).has_parent_path()) {
    baseTmp = std::filesystem::path(a.reportPath).parent_path();
  } else if (std::filesystem::path(chunkPaths[0]).has_parent_path()) {
    baseTmp = std::filesystem::path(chunkPaths[0]).parent_path();
  } else {
    baseTmp = std::filesystem::temp_directory_path();
  }

  TempDirGuard tmpGuard;
  const auto nowNs =
      static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
  tmpGuard.dir = baseTmp
                 / ("nb_census_merge_"
                    + std::to_string(static_cast<long long>(getpid()))
                    + "_"
                    + std::to_string(nowNs));
  {
    std::error_code ec;
    std::filesystem::create_directories(tmpGuard.dir, ec);
    if (ec) {
      fprintf(stderr, "Error: cannot create temp merge dir %s: %s\n", tmpGuard.dir.c_str(),
              ec.message().c_str());
      return 1;
    }
  }

  ChunkSummary sum{};
  const int partRc = partitionChunksToBuckets(chunkPaths, tb, tmpGuard.dir, sum);
  if (partRc != 0) {
    return partRc;
  }

  constexpr std::array<uint32_t, 12> THRESH = {1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 500, 1000};
  static_assert(THRESH[1] == 2, "THRESH[1] must be 2");
  std::array<uint64_t, 12> thBoards{}, thVis{}, thH0{}, thH01{}, thInTb{};
  std::array<uint64_t, 12> thH0Vis{}, thH01Vis{};

  constexpr std::array<uint32_t, 7> SPLIT_T = {1, 2, 3, 5, 10, 20, 50};
  std::array<uint64_t, 7> splitA{}, splitB{}, splitInter{};
  double sumA = 0.0, sumB = 0.0, sumAA = 0.0, sumBB = 0.0, sumAB = 0.0;
  uint64_t corrN = 0;

  std::vector<uint32_t> tbVisits(tb.size(), 0U);
  std::vector<RankedBoard> rankedGe2;

  uint64_t totalUnique = 0;
  uint64_t totalSumVisits = 0;
  std::vector<BucketRecord> bRead(65536);

  for (size_t b = 0; b < NUM_MERGE_BUCKETS; ++b) {
    if (gStopRequested.load(std::memory_order_relaxed)) {
      return 130;
    }
    DualVisitMap dmap(65536);
    const std::string bp = (tmpGuard.dir / ("b" + std::to_string(b) + ".bin")).string();
    std::ifstream in(bp, std::ios::binary);
    if (!in.is_open()) {
      fprintf(stderr, "Error: cannot open temp bucket %s for reading\n", bp.c_str());
      return 1;
    }
    while (in) {
      in.read(reinterpret_cast<char *>(bRead.data()),
              static_cast<std::streamsize>(bRead.size() * sizeof(BucketRecord)));
      const std::streamsize bytesGot = in.gcount();
      if (bytesGot % static_cast<std::streamsize>(sizeof(BucketRecord)) != 0) {
        fprintf(stderr, "Error: truncated trailing record in temp bucket %s\n", bp.c_str());
        return 1;
      }
      const size_t nGot = static_cast<size_t>(bytesGot) / sizeof(BucketRecord);
      for (size_t i = 0; i < nGot; ++i) {
        dmap.add({bRead[i].lo, bRead[i].hi}, bRead[i].visits, bRead[i].half);
      }
    }
    if (in.bad()) {
      fprintf(stderr, "Error: I/O error reading temp bucket %s\n", bp.c_str());
      return 1;
    }
    in.close();
    std::error_code ec;
    std::filesystem::remove(bp, ec);

    dmap.forEach([&](BoardKey k, uint32_t va, uint32_t vb) {
      const uint64_t tot64 = static_cast<uint64_t>(va) + vb;
      const uint32_t tot = (tot64 > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(tot64);
      ++totalUnique;
      totalSumVisits += tot;

      const int holes = das::boardKeyNumHoles(k);
      const uint32_t tbId = tb.findId(k);
      const bool inTb = (tbId != INVALID_BOARD_ID);
      if (inTb) {
        tbVisits[tbId] = tot;
      }

      for (size_t ti = 0; ti < THRESH.size(); ++ti) {
        if (tot >= THRESH[ti]) {
          ++thBoards[ti];
          thVis[ti] += tot;
          if (holes == 0) {
            ++thH0[ti];
            thH0Vis[ti] += tot;
          }
          if (holes <= 1) {
            ++thH01[ti];
            thH01Vis[ti] += tot;
          }
          if (inTb) {
            ++thInTb[ti];
          }
        }
      }

      if (chunkPaths.size() >= 2) {
        for (size_t si = 0; si < SPLIT_T.size(); ++si) {
          const uint32_t t = SPLIT_T[si];
          const bool aOk = (va >= t);
          const bool bOk = (vb >= t);
          if (aOk)
            ++splitA[si];
          if (bOk)
            ++splitB[si];
          if (aOk && bOk)
            ++splitInter[si];
        }
        if (tot >= 2) {
          const double da = static_cast<double>(va);
          const double db = static_cast<double>(vb);
          sumA += da;
          sumB += db;
          sumAA += da * da;
          sumBB += db * db;
          sumAB += da * db;
          ++corrN;
        }
      }

      if (tot >= 2) {
        rankedGe2.push_back({k, tot});
      }
    });
  }
  tmpGuard.cleanup();
  if (gStopRequested.load(std::memory_order_relaxed)) {
    return 130;
  }

  rankedGe2.shrink_to_fit();
  std::sort(rankedGe2.begin(), rankedGe2.end(), [](const RankedBoard &lhs, const RankedBoard &rhs) {
    if (lhs.visits != rhs.visits) {
      return lhs.visits > rhs.visits;
    }
    return lhs.key < rhs.key;
  });

  const double mergeSec = std::chrono::duration<double>(Clock::now() - t0).count();

  // Optional .states.bin extraction from exact merged census popularity (visits >= 2).
  if (!a.extractOut.empty()) {
    std::vector<BoardKey> outKeys;
    outKeys.reserve(static_cast<size_t>(a.extractMaxBoards));
    for (const auto &rb : rankedGe2) {
      if (das::boardKeyNumHoles(rb.key) <= a.extractMaxHoles) {
        outKeys.push_back(rb.key);
        if (static_cast<int>(outKeys.size()) >= a.extractMaxBoards) {
          break;
        }
      }
    }
    std::sort(outKeys.begin(), outKeys.end());
    std::string err;
    if (!das::writeStatesFileV2(a.extractOut, outKeys, &err)) {
      fprintf(stderr, "Error writing extracted states file: %s\n", err.c_str());
      return 1;
    }
    if (static_cast<int>(outKeys.size()) < a.extractMaxBoards) {
      fprintf(stderr, "Warning: extracted %zu boards (< requested %d, visits>=2 maxHoles=%d)\n",
              outKeys.size(), a.extractMaxBoards, a.extractMaxHoles);
    } else {
      printf("Extracted %zu boards (visits>=2, maxHoles=%d) -> %s\n", outKeys.size(),
             a.extractMaxHoles, a.extractOut.c_str());
    }
  }

  std::ostringstream rep;
  char line[512];
  const std::string tbSizeLbl = formatCountShort(tb.size());
  const double avgEps =
      (sum.totalGames > 0) ? sum.epsWeightedSum / static_cast<double>(sum.totalGames) : 0.0;
  snprintf(line, sizeof(line),
           "=== %s L%d NB State-Space Census Report ===\n"
           "TB: %s (%s boards) | NN: %s\n"
           "Chunks: %zu | Games: %llu (maxLines=%u, eps=%.4f, topOut=%llu [%.2f%%])\n"
           "Total moves: %llu (fitsKey=%llu [%.3f%%]) | Total unique boards: %llu | v>=2: %zu\n"
           "Merge + sort wall time: %.1fs\n",
           das::inputSpeedName(tb.inputSpeed()), tb.level(), a.tbPath.c_str(), tbSizeLbl.c_str(),
           a.nnPath.c_str(), chunkPaths.size(), static_cast<unsigned long long>(sum.totalGames),
           sum.expectedMaxLines, avgEps, static_cast<unsigned long long>(sum.totalTopOuts),
           100.0 * sum.totalTopOuts / std::max<uint64_t>(1, sum.totalGames),
           static_cast<unsigned long long>(sum.totalMoves),
           static_cast<unsigned long long>(sum.totalFitsKeyMoves),
           100.0 * sum.totalFitsKeyMoves / std::max<uint64_t>(1, sum.totalMoves),
           static_cast<unsigned long long>(totalUnique), rankedGe2.size(), mergeSec);
  rep << line;

  // 1. Global Visit Thresholds & Clean Saturation Curves.
  rep << "\n=== 1. Global Visit Thresholds, Clean Saturation & Current TB Capture ===\n";
  rep << "MinVis |   All Boards | AllVis% | 0-hole Bds |  h0Vis% | <=1h Bds   | h01Vis% | CurrTB "
         "Capture%\n";
  rep << "-------+--------------+---------+------------+---------+------------+---------+----------"
         "------\n";
  const double visDen = static_cast<double>(std::max<uint64_t>(1, totalSumVisits));
  for (size_t ti = 0; ti < THRESH.size(); ++ti) {
    const double capPct =
        (thBoards[ti] > 0) ? 100.0 * thInTb[ti] / static_cast<double>(thBoards[ti]) : 0.0;
    snprintf(line, sizeof(line),
             "%6u | %12llu | %6.2f%% | %10llu | %6.2f%% | %10llu | %6.2f%% | %6.2f%% (%llu)\n",
             THRESH[ti], static_cast<unsigned long long>(thBoards[ti]), 100.0 * thVis[ti] / visDen,
             static_cast<unsigned long long>(thH0[ti]), 100.0 * thH0Vis[ti] / visDen,
             static_cast<unsigned long long>(thH01[ti]), 100.0 * thH01Vis[ti] / visDen, capPct,
             static_cast<unsigned long long>(thInTb[ti]));
    rep << line;
  }

  // 2. Split-Half Reliability.
  if (chunkPaths.size() >= 2) {
    const size_t halfSplit = chunkPaths.size() / 2;
    rep
        << "\n=== 2. Split-Half Reliability (Half A: "
        << halfSplit
        << " chunks vs Half B: "
        << (chunkPaths.size() - halfSplit)
        << " chunks) ===\n";
    rep << "MinVis |        |A| |        |B| |      Inter | Jaccard | Overlap/Min\n";
    rep << "-------+------------+------------+------------+---------+------------\n";
    for (size_t si = 0; si < SPLIT_T.size(); ++si) {
      const uint64_t uni = splitA[si] + splitB[si] - splitInter[si];
      const uint64_t mn = std::min(splitA[si], splitB[si]);
      const double jacc = (uni > 0) ? static_cast<double>(splitInter[si]) / uni : 0.0;
      const double ov = (mn > 0) ? static_cast<double>(splitInter[si]) / mn : 0.0;
      snprintf(line, sizeof(line), "%6u | %10llu | %10llu | %10llu |  %6.4f |     %6.4f\n",
               SPLIT_T[si], static_cast<unsigned long long>(splitA[si]),
               static_cast<unsigned long long>(splitB[si]),
               static_cast<unsigned long long>(splitInter[si]), jacc, ov);
      rep << line;
    }
    if (corrN > 1) {
      const double dn = static_cast<double>(corrN);
      const double num = dn * sumAB - sumA * sumB;
      const double varA = std::max(0.0, dn * sumAA - sumA * sumA);
      const double varB = std::max(0.0, dn * sumBB - sumB * sumB);
      const double den = std::sqrt(varA) * std::sqrt(varB);
      const double r = (den > 0.0) ? num / den : 0.0;
      snprintf(line, sizeof(line), "Pearson visit correlation (total >= 2, n=%llu): %.5f\n",
               static_cast<unsigned long long>(corrN), r);
      rep << line;
    }
  }

  // 3. Current TB Audit, then release tbVisits immediately.
  {
    uint64_t tbV0 = 0, tbV1 = 0, tbV2 = 0, tbV5 = 0, tbV10 = 0;
    uint64_t tbH0Tot = 0, tbH0Dead = 0, tbH1Tot = 0, tbH1Dead = 0, tbH2pTot = 0, tbH2pDead = 0;
    uint64_t tbHtLe8 = 0, tbHtLe8Dead = 0, tbHt911 = 0, tbHt911Dead = 0, tbHtGe12 = 0,
             tbHtGe12Dead = 0;
    for (size_t i = 0; i < tb.size(); ++i) {
      const uint32_t v = tbVisits[i];
      const BoardKey k = tb.keys()[i];
      const int h = das::boardKeyNumHoles(k);
      const int mh = das::boardKeyMaxHeight(k);
      if (v == 0)
        ++tbV0;
      else if (v == 1)
        ++tbV1;
      if (v >= 2)
        ++tbV2;
      if (v >= 5)
        ++tbV5;
      if (v >= 10)
        ++tbV10;

      if (h == 0) {
        ++tbH0Tot;
        if (v == 0)
          ++tbH0Dead;
      } else if (h == 1) {
        ++tbH1Tot;
        if (v == 0)
          ++tbH1Dead;
      } else {
        ++tbH2pTot;
        if (v == 0)
          ++tbH2pDead;
      }

      if (mh <= 8) {
        ++tbHtLe8;
        if (v == 0)
          ++tbHtLe8Dead;
      } else if (mh <= 11) {
        ++tbHt911;
        if (v == 0)
          ++tbHt911Dead;
      } else {
        ++tbHtGe12;
        if (v == 0)
          ++tbHtGe12Dead;
      }
    }
    std::vector<uint32_t>().swap(tbVisits);
    const double tbN = static_cast<double>(std::max<size_t>(1, tb.size()));
    rep << "\n=== 3. Audit of Current TB (" << tb.size() << " boards: " << a.tbPath << ") ===\n";
    snprintf(
        line, sizeof(line),
        "  visits==0 (dead): %.2f%% (%llu) | ==1: %.2f%% | >=2: %.2f%% | >=5: %.2f%% | >=10: "
        "%.2f%%\n"
        "  dead by holes: h0=%.2f%% (of %llu) | h1=%.2f%% (of %llu) | h2+=%.2f%% (of %llu)\n"
        "  dead by height: H<=8=%.2f%% (of %llu) | H9-11=%.2f%% (of %llu) | H>=12=%.2f%% (of "
        "%llu)\n",
        100.0 * tbV0 / tbN, static_cast<unsigned long long>(tbV0), 100.0 * tbV1 / tbN,
        100.0 * tbV2 / tbN, 100.0 * tbV5 / tbN, 100.0 * tbV10 / tbN,
        100.0 * tbH0Dead / std::max<uint64_t>(1, tbH0Tot), static_cast<unsigned long long>(tbH0Tot),
        100.0 * tbH1Dead / std::max<uint64_t>(1, tbH1Tot), static_cast<unsigned long long>(tbH1Tot),
        100.0 * tbH2pDead / std::max<uint64_t>(1, tbH2pTot),
        static_cast<unsigned long long>(tbH2pTot),
        100.0 * tbHtLe8Dead / std::max<uint64_t>(1, tbHtLe8),
        static_cast<unsigned long long>(tbHtLe8),
        100.0 * tbHt911Dead / std::max<uint64_t>(1, tbHt911),
        static_cast<unsigned long long>(tbHt911),
        100.0 * tbHtGe12Dead / std::max<uint64_t>(1, tbHtGe12),
        static_cast<unsigned long long>(tbHtGe12));
    rep << line;
  }

  // 4. Incremental Ring Landscape Tables (zero vector copies — direct filtered scan).
  std::vector<size_t> allCuts = {100000,   250000,   500000,   1000000,
                                 2000000,  4000000,  8000000,  tb.size(),
                                 10000000, 15000000, 20000000, rankedGe2.size()};
  std::sort(allCuts.begin(), allCuts.end());
  printCompositionTable(rep, "4a. Incremental Rings — All Boards (sorted by census visits, v>=2)",
                        rankedGe2, /*maxHoles=*/-1, totalSumVisits, allCuts);

  const std::vector<size_t> cleanCuts = {100000,  250000,  500000,  1000000,
                                         2000000, 4000000, 8000000, thH0[1]};
  printCompositionTable(rep, "4b. Incremental Rings — Clean Boards Only (holes==0, v>=2)",
                        rankedGe2, /*maxHoles=*/0, totalSumVisits, cleanCuts);

  const std::vector<size_t> h01Cuts = {250000,  500000,   1000000,  2000000, 4000000,
                                       8000000, 10000000, 15000000, thH01[1]};
  printCompositionTable(rep, "4c. Incremental Rings — Near-Clean Boards (holes<=1, v>=2)",
                        rankedGe2, /*maxHoles=*/1, totalSumVisits, h01Cuts);

  // 5. Independent Pure eps=0 Real-Game Coverage Pass.
  if (a.evalGames > 0 && !rankedGe2.empty()) {
    const auto tEval = Clock::now();
    const size_t totalGe2 = rankedGe2.size();
    std::vector<size_t> rawEvalCuts = {100000,  250000,    500000,   1000000,  2000000,  4000000,
                                       8000000, tb.size(), 10000000, 15000000, 20000000, totalGe2};
    std::sort(rawEvalCuts.begin(), rawEvalCuts.end());
    std::vector<size_t> evalCuts;
    for (size_t c : rawEvalCuts) {
      const size_t clamped = std::min(c, totalGe2);
      if (clamped > 0 && (evalCuts.empty() || clamped > evalCuts.back())) {
        evalCuts.push_back(clamped);
      }
    }
    const size_t nC = evalCuts.size();
    if (nC == 0 || nC > FlatRingIndex::MAX_CUTS) {
      fprintf(stderr, "Error: invalid evalCuts count (%zu, max %zu)\n", nC,
              FlatRingIndex::MAX_CUTS);
      return 1;
    }

    FlatRingIndex ringIdx;
    ringIdx.build(rankedGe2, evalCuts);
    std::vector<RankedBoard>().swap(rankedGe2);

    struct EvalAcc {
      uint64_t moves = 0;
      uint64_t ply2Moves = 0;
      uint64_t currTbStateHit = 0;
      uint64_t currTbPly12 = 0;
      std::vector<uint64_t> stateAll, chosenAll, anyP1All, anyP12All;
      std::vector<uint64_t> stateClean, anyP1Clean, anyP12Clean;
      std::vector<uint64_t> stateH01, anyP1H01, anyP12H01;
      explicit EvalAcc(size_t n)
          : stateAll(n, 0), chosenAll(n, 0), anyP1All(n, 0), anyP12All(n, 0), stateClean(n, 0),
            anyP1Clean(n, 0), anyP12Clean(n, 0), stateH01(n, 0), anyP1H01(n, 0), anyP12H01(n, 0) {}
    };

    std::vector<EvalAcc> accs;
    accs.reserve(static_cast<size_t>(a.threads));
    for (int t = 0; t < a.threads; ++t) {
      accs.emplace_back(nC);
    }

    std::atomic<int> nextEvalGame{0};
    const int gravity = das::getGravity20(tb.level());
    const InputSpeed speed = tb.inputSpeed();

    runParallel(a.threads, [&](int tid) {
      EvalAcc local(nC); // Stack-local accumulator avoids cache-line false sharing.
      W2EvalScratch sc;
      PlacementList pl2Local;
      uint16_t rows2[das::BOARD_ROWS];

      while (!gStopRequested.load(std::memory_order_relaxed)) {
        const int g = nextEvalGame.fetch_add(1, std::memory_order_relaxed);
        if (g >= a.evalGames) {
          break;
        }
        const bool doPly2 = (g < a.evalPly2Games);
        Rng rng(a.evalSeed + static_cast<uint64_t>(g) * GAME_SEED_STRIDE);
        uint16_t rows[das::BOARD_ROWS] = {};
        int curP = rng.sampleOpeningPiece(tb.rngMode());
        int nextP = rng.sampleNextPiece(tb.rngMode(), curP);
        int lines = 0;
        int steps = 0;
        BoardKey curBk{};
        bool curFits = das::encodeBoardKey(rows, curBk);

        while (lines < static_cast<int>(sum.expectedMaxLines) && steps < MAX_MOVES_PER_GAME) {
          const Board20 b = Board20::fromRows(rows);
          evaluateW2Candidates(b, curP, nextP, tb, nn, a.margin, false, false, sc);
          if (!sc.res.found) {
            break;
          }
          const BucketTriple stB =
              curFits ? ringIdx.find(curBk)
                      : BucketTriple{FlatRingIndex::MISS, FlatRingIndex::MISS, FlatRingIndex::MISS};
          const auto &bestMv = sc.res.cands[sc.res.bestIdx];
          const BucketTriple chB =
              bestMv.fitsKey
                  ? ringIdx.find(bestMv.key)
                  : BucketTriple{FlatRingIndex::MISS, FlatRingIndex::MISS, FlatRingIndex::MISS};

          uint8_t minP1All = FlatRingIndex::MISS;
          uint8_t minP1Clean = FlatRingIndex::MISS;
          uint8_t minP1H01 = FlatRingIndex::MISS;
          for (int i = 0; i < sc.res.count; ++i) {
            const auto &c = sc.res.cands[i];
            if (!c.fitsKey) {
              continue;
            }
            const BucketTriple r = ringIdx.find(c.key);
            if (r.allB < minP1All)
              minP1All = r.allB;
            if (r.cleanB < minP1Clean)
              minP1Clean = r.cleanB;
            if (r.h01B < minP1H01)
              minP1H01 = r.h01B;
          }

          ++local.moves;
          if (curFits && tb.findId(curBk) != INVALID_BOARD_ID) {
            ++local.currTbStateHit;
          }
          for (size_t ci = 0; ci < nC; ++ci) {
            if (stB.allB <= ci)
              ++local.stateAll[ci];
            if (chB.allB <= ci)
              ++local.chosenAll[ci];
            if (minP1All <= ci)
              ++local.anyP1All[ci];
            if (stB.cleanB <= ci)
              ++local.stateClean[ci];
            if (minP1Clean <= ci)
              ++local.anyP1Clean[ci];
            if (stB.h01B <= ci)
              ++local.stateH01[ci];
            if (minP1H01 <= ci)
              ++local.anyP1H01[ci];
          }

          if (doPly2) {
            ++local.ply2Moves;
            if (sc.res.anyGrounded) {
              ++local.currTbPly12;
            }
            uint8_t minP12All = minP1All;
            uint8_t minP12Clean = minP1Clean;
            uint8_t minP12H01 = minP1H01;
            if (minP12All > 0 || minP12Clean > 0 || minP12H01 > 0) {
              for (int i = 0; i < sc.res.count; ++i) {
                const auto &c1 = sc.res.cands[i];
                const Board20 b1 = Board20::fromRows(c1.rows);
                const PlacementList *pl2Ptr = nullptr;
                if (!c1.inTb && i < W2EvalScratch::PL2_CACHE_CAP) {
                  pl2Ptr = &sc.pl2Cache[i];
                } else {
                  const das::TuckSetupInfo tucks1 = das::computeTuckSetupInfo(b1);
                  das::findPlacements(b1, tucks1, nextP, gravity, pl2Local, speed);
                  pl2Ptr = &pl2Local;
                }
                das::detail::BoardSurfHoles20 baseSurf;
                const bool haveBase = c1.fitsKey;
                if (haveBase) {
                  baseSurf.init(c1.key);
                }
                for (int j = 0; j < pl2Ptr->count; ++j) {
                  const CompactPlacement &p2 = pl2Ptr->data[j];
                  bool bloomVerified = false;
                  if (haveBase) {
                    uint64_t sh54 = 0;
                    const das::detail::SurfHolesLc0Status st = das::detail::computeSurfHolesLc0(
                        b1, baseSurf, nextP, p2.rot, p2.x, p2.y, sh54);
                    if (st == das::detail::SurfHolesLc0Status::OverflowHoles) {
                      continue;
                    }
                    if (st == das::detail::SurfHolesLc0Status::FastLc0) {
                      const int newHoles = static_cast<int>((sh54 >> 50) & 0xFULL);
                      if (minP12All == 0 && ((minP12H01 == 0 && newHoles > 0) || newHoles > 1)) {
                        continue;
                      }
                      if (!ringIdx.mightContainSurfHoles(sh54)) {
                        continue;
                      }
                      bloomVerified = true;
                    }
                  }
                  const uint8_t lc2 = das::applyPlacement20(b1, nextP, p2.rot, p2.x, p2.y, rows2);
                  (void)lc2;
                  BoardKey k2{};
                  if (!das::encodeBoardKey(rows2, k2)) {
                    continue;
                  }
                  const BucketTriple r2 =
                      bloomVerified ? ringIdx.findUnfiltered(k2) : ringIdx.find(k2);
                  if (r2.allB < minP12All)
                    minP12All = r2.allB;
                  if (r2.cleanB < minP12Clean)
                    minP12Clean = r2.cleanB;
                  if (r2.h01B < minP12H01)
                    minP12H01 = r2.h01B;
                  if (minP12All == 0 && minP12Clean == 0 && minP12H01 == 0) {
                    break;
                  }
                }
                if (minP12All == 0 && minP12Clean == 0 && minP12H01 == 0) {
                  break;
                }
              }
            }
            for (size_t ci = 0; ci < nC; ++ci) {
              if (minP12All <= ci)
                ++local.anyP12All[ci];
              if (minP12Clean <= ci)
                ++local.anyP12Clean[ci];
              if (minP12H01 <= ci)
                ++local.anyP12H01[ci];
            }
          }

          std::memcpy(rows, bestMv.rows, sizeof(rows));
          curBk = bestMv.key;
          curFits = bestMv.fitsKey;
          lines += bestMv.lc;
          curP = nextP;
          nextP = rng.sampleNextPiece(tb.rngMode(), curP);
          ++steps;
        }
      }
      accs[static_cast<size_t>(tid)] = std::move(local);
    });

    if (gStopRequested.load(std::memory_order_relaxed)) {
      return 130;
    }

    EvalAcc tot(nC);
    for (const auto &ac : accs) {
      tot.moves += ac.moves;
      tot.ply2Moves += ac.ply2Moves;
      tot.currTbStateHit += ac.currTbStateHit;
      tot.currTbPly12 += ac.currTbPly12;
      for (size_t ci = 0; ci < nC; ++ci) {
        tot.stateAll[ci] += ac.stateAll[ci];
        tot.chosenAll[ci] += ac.chosenAll[ci];
        tot.anyP1All[ci] += ac.anyP1All[ci];
        tot.anyP12All[ci] += ac.anyP12All[ci];
        tot.stateClean[ci] += ac.stateClean[ci];
        tot.anyP1Clean[ci] += ac.anyP1Clean[ci];
        tot.anyP12Clean[ci] += ac.anyP12Clean[ci];
        tot.stateH01[ci] += ac.stateH01[ci];
        tot.anyP1H01[ci] += ac.anyP1H01[ci];
        tot.anyP12H01[ci] += ac.anyP12H01[ci];
      }
    }

    const double evalSec = std::chrono::duration<double>(Clock::now() - tEval).count();
    const double dm = static_cast<double>(std::max<uint64_t>(1, tot.moves));
    const bool hasP2 = (tot.ply2Moves > 0);
    const double dm2 = static_cast<double>(std::max<uint64_t>(1, tot.ply2Moves));

    if (hasP2) {
      snprintf(
          line, sizeof(line),
          "\n=== 5. Independent Pure eps=0 Real-Game Coverage (%d games = %llu moves; ply1+2 on %d "
          "games = %llu moves; %.1fs) ===\n"
          "  Reference current %s TB: StateHit=%.2f%% | Ply1+2(!allOut)=%.2f%% (allOut=%.2f%%)\n",
          a.evalGames, static_cast<unsigned long long>(tot.moves), a.evalPly2Games,
          static_cast<unsigned long long>(tot.ply2Moves), evalSec, tbSizeLbl.c_str(),
          100.0 * tot.currTbStateHit / dm, 100.0 * tot.currTbPly12 / dm2,
          100.0 * (1.0 - tot.currTbPly12 / dm2));
    } else {
      snprintf(line, sizeof(line),
               "\n=== 5. Independent Pure eps=0 Real-Game Coverage (%d games = %llu moves; ply1+2 "
               "disabled; %.1fs) ===\n"
               "  Reference current %s TB: StateHit=%.2f%% | Ply1+2(!allOut)=N/A\n",
               a.evalGames, static_cast<unsigned long long>(tot.moves), evalSec, tbSizeLbl.c_str(),
               100.0 * tot.currTbStateHit / dm);
    }
    rep << line;

    rep << "Core Size  |   All: StateHit  ChosenP1   AnyP1  Ply1+2(!aO) | Clean(h0): StateHit  "
           "AnyP1  Ply1+2 | <=1h: StateHit  AnyP1  Ply1+2\n";
    rep << "-----------+------------------------------------------------+--------------------------"
           "------------+------------------------------\n";
    auto fmtPct = [&](uint64_t num, double den, bool enabled) {
      char buf[12];
      if (!enabled) {
        snprintf(buf, sizeof(buf), "   N/A ");
      } else {
        snprintf(buf, sizeof(buf), "%6.2f%%", 100.0 * num / den);
      }
      return std::string(buf);
    };
    for (size_t ci = 0; ci < nC; ++ci) {
      const std::string szLbl = formatCountShort(evalCuts[ci]);
      snprintf(line, sizeof(line),
               "%-10s |         %6.2f%%   %6.2f%%  %6.2f%%     %s |            %6.2f%% %6.2f%% %s "
               "|       %6.2f%% %6.2f%% %s\n",
               szLbl.c_str(), 100.0 * tot.stateAll[ci] / dm, 100.0 * tot.chosenAll[ci] / dm,
               100.0 * tot.anyP1All[ci] / dm, fmtPct(tot.anyP12All[ci], dm2, hasP2).c_str(),
               100.0 * tot.stateClean[ci] / dm, 100.0 * tot.anyP1Clean[ci] / dm,
               fmtPct(tot.anyP12Clean[ci], dm2, hasP2).c_str(), 100.0 * tot.stateH01[ci] / dm,
               100.0 * tot.anyP1H01[ci] / dm, fmtPct(tot.anyP12H01[ci], dm2, hasP2).c_str());
      rep << line;
    }
  }

  const std::string text = rep.str();
  fwrite(text.data(), 1, text.size(), stdout);
  fflush(stdout);

  if (!a.reportPath.empty()) {
    std::filesystem::path rp(a.reportPath);
    if (rp.has_parent_path() && !rp.parent_path().empty()) {
      std::error_code ec;
      std::filesystem::create_directories(rp.parent_path(), ec);
      if (ec) {
        fprintf(stderr, "Error: cannot create report dir for %s: %s\n", a.reportPath.c_str(),
                ec.message().c_str());
        return 1;
      }
    }
    std::ofstream fout(a.reportPath, std::ios::trunc);
    if (!fout) {
      fprintf(stderr, "Error: cannot write report to %s\n", a.reportPath.c_str());
      return 1;
    }
    fout << text;
    fout.flush();
    fout.close();
    if (!fout) {
      fprintf(stderr, "Error: flush/close failed for report %s\n", a.reportPath.c_str());
      return 1;
    }
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  std::signal(SIGINT, handleSignal);
  std::signal(SIGTERM, handleSignal);

  CliArgs args;
  if (!parseArgs(argc, argv, args)) {
    return 1;
  }

  BloomNbTablebase tb;
  TinyDasNet nn;
  if (!loadModel(args.tbPath, args.nnPath, tb, nn)) {
    return 1;
  }

  if (args.mode == "collect") {
    return runCollect(args, tb, nn);
  }
  return runAnalyze(args, tb, nn);
}
