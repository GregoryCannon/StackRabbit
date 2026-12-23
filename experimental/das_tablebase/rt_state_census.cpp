// 20-Row Reaction-Time State-Space Census & Ring Coverage Analyzer
// (SRTBV004 + SRTBS001 + SRNNV001/SRNNF002 + optional SRSPN001).
//
// Modes:
//   --mode=collect-l19  Play N stationary L19 RT games under fast 1-ply TB + NNUE (with
//                       optional TB-unbiased 1-ply NN top-K epsilon exploration) and persist
//                       exact (BoardKey, visits) counts to a compact SRCEN002 binary chunk.
//   --mode=collect-eg   Play N Endgame L200->230 RT segments (stationary warm-up followed by
//                       lockstep 2-line band-streamed FH + NNUE play for < 5 GB RAM) and
//                       persist exact (BoardKey, visits) counts to an SRCEN002 binary chunk.
//   --mode=analyze      Externally 64-bucket-merge 1+ SRCEN002 chunks (< 300 MB merge RAM),
//                       compute visit saturation curves, split-half reliability, dead-weight
//                       audits of existing stationary and FH tablebases, incremental ring
//                       compositions, optional single-regime top-N .states.bin extraction, and
//                       independent pure eps=0 live gameplay coverage evaluation across all
//                       candidate core sizes.

#include "experimental/das_tablebase/cli_utils_20row.hpp"
#include "experimental/das_tablebase/das_rt_move_gen.hpp"
#include "experimental/das_tablebase/eval_adapter.hpp"
#include "experimental/das_tablebase/nnue_20row.hpp"
#include "experimental/das_tablebase/rt_nn_boundary_20row.hpp"
#include "experimental/das_tablebase/solver_20row.hpp"
#include "experimental/das_tablebase/spatial_net_20row.hpp"
#include "experimental/das_tablebase/state_gen_20row.hpp"
#include "experimental/das_tablebase/tablebase_fh_20row.hpp"
#include "experimental/das_tablebase/tablebase_io_20row.hpp"
#include "experimental/das_tablebase/tbnn_precompute_adapter.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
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
#include <memory>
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
using das::DAS_MAX_LOCK_MOVES;
using das::DasMoveList;
using das::DasRtMoveTables;
using das::DasStartState;
using das::EMPTY_KEY;
using das::IndexedDasRtTablebase;
using das::IndexedFhDasTablebase;
using das::INVALID_BOARD_ID;
using das::MappedDasRtTablebase;
using das::MappedFhDasTablebase;
using das::NUM_PIECES;
using das::Rng;
using das::RtDecisionWorkspace;
using das::SpatialNet20;
using das::TinyDasNet;
using das::cli::markUniqueFlag;
using das::cli::parseNonEmptyPath;
using das::cli::parseStrictDouble;
using das::cli::parseStrictInt;
using das::cli::tryPrefix;

std::atomic<int> gStopSignal{0};
static_assert(std::atomic<int>::is_always_lock_free, "gStopSignal must be lock-free");

void handleSignal(int sig) noexcept {
  gStopSignal.store(sig > 0 ? sig : SIGINT, std::memory_order_relaxed);
}

inline bool stopRequested() noexcept { return gStopSignal.load(std::memory_order_relaxed) != 0; }
inline int stopExitCode() noexcept {
  const int sig = gStopSignal.load(std::memory_order_relaxed);
  return (sig > 0) ? (128 + sig) : 130;
}

constexpr char CENSUS_MAGIC[8] = {'S', 'R', 'C', 'E', 'N', '0', '0', '2'};
constexpr uint32_t REGIME_STATIONARY_L19 = 0U;
constexpr uint32_t REGIME_ENDGAME_FH = 1U;
constexpr int MAX_MOVES_PER_GAME = 3000;
constexpr uint64_t GAME_SEED_STRIDE = 1315423911ULL;
constexpr size_t COLLECT_BATCH_SIZE = 16384;
constexpr size_t NUM_MERGE_BUCKETS = 64;
constexpr int EG_COLLECT_MEGA_BATCH = 100000;

struct CensusHeaderV2 {
  char magic[8];
  uint32_t level;
  uint32_t rtFrames;
  uint32_t numDasBuckets;
  uint32_t regime; // 0 = stationary L19, 1 = endgame FH
  uint32_t startLine;
  uint32_t maxLines;
  uint32_t numGames;
  uint32_t reserved0;
  uint64_t seed;
  double epsilon;
  double margin;
  uint64_t totalMoves;
  uint64_t fitsKeyMoves;
  uint64_t uniqueBoards;
  uint64_t topOuts;
};
static_assert(sizeof(CensusHeaderV2) == 96, "CensusHeaderV2 size mismatch");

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

std::string formatCountShort(size_t x) {
  char buf[24];
  if (x >= 1000000 && x % 1000000 == 0) {
    snprintf(buf, sizeof(buf), "%zuM", x / 1000000);
  } else if (x >= 999950) {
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

// Standalone 54-bit (surface[0..9], numHoles) blocked Bloom filter (~16.8 MB for 15M boards).
class SurfHolesBloom {
public:
  void initForCount(size_t n) {
    if (n == 0) {
      words_.clear();
      mask_ = 0;
      return;
    }
    size_t bWords = 1024;
    while (bWords * 8 < n) {
      bWords <<= 1;
    }
    words_.assign(bWords, 0ULL);
    mask_ = bWords - 1;
  }

  void addKey(BoardKey k) noexcept {
    if (words_.empty()) {
      return;
    }
    const uint64_t sh = hash54(k.lo);
    words_[sh & mask_] |= maskWord(sh);
  }

  bool mightContainSurfHoles(uint64_t keyLoPrefix54) const noexcept {
    if (words_.empty()) {
      return true;
    }
    const uint64_t sh = hash54(keyLoPrefix54);
    const uint64_t m = maskWord(sh);
    return (words_[sh & mask_] & m) == m;
  }

  bool empty() const noexcept { return words_.empty(); }

private:
  static constexpr uint64_t SURF_HOLES_MASK = (1ULL << 54) - 1ULL;

  static uint64_t hash54(uint64_t keyLo) noexcept {
    return das::detail::splitmix64Mix(keyLo & SURF_HOLES_MASK);
  }

  static uint64_t maskWord(uint64_t h) noexcept {
    const uint64_t b0 = 1ULL << ((h >> 32) & 63U);
    const uint64_t b1 = 1ULL << ((h >> 38) & 63U);
    const uint64_t b2 = 1ULL << ((h >> 44) & 63U);
    const uint64_t b3 = 1ULL << ((h >> 50) & 63U);
    return b0 | b1 | b2 | b3;
  }

  std::vector<uint64_t> words_;
  size_t mask_ = 0;
};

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
// into a single uint16_t per slot.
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
    bloom_.initForCount(ranked.size());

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
      bloom_.addKey(k);
    }
  }

  bool mightContainSurfHoles(uint64_t keyLoPrefix54) const noexcept {
    if (keys_.empty()) {
      return false;
    }
    return bloom_.mightContainSurfHoles(keyLoPrefix54);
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
  static constexpr uint16_t pack(uint8_t a, uint8_t c, uint8_t h) noexcept {
    return static_cast<uint16_t>((a & 0xFU) | ((c & 0xFU) << 4) | ((h & 0xFU) << 8));
  }

  std::vector<BoardKey> keys_;
  std::vector<uint16_t> packed_;
  SurfHolesBloom bloom_;
  size_t mask_ = 0;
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
  uint64_t wellOpen = 0;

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

// Packed 1-byte board metadata for low-RAM existing-TB dead-weight audits.
uint8_t packBoardAuditMeta(BoardKey k) noexcept {
  const int h = std::min(das::boardKeyNumHoles(k), 15);
  const int mh = das::boardKeyMaxHeight(k);
  const int hBkt = (mh <= 8) ? 0 : ((mh <= 11) ? 1 : 2);
  return static_cast<uint8_t>((h & 0x0F) | (hBkt << 4));
}

struct CliArgs {
  std::string mode;
  std::string statTbPath;
  std::string statNnPath;
  std::string fhTbPath;
  std::string fhNnPath;
  std::string spatialNnPath;
  std::string outPath;
  std::string chunksCsv;
  std::string reportPath;
  std::string tmpDir;
  std::string extractOut;
  int extractMaxBoards = 0;
  int extractMaxHoles = 9;
  bool allowMixedExtract = false;
  int numGames = 50000;
  int maxLines = 100;
  int prefixLines = 20;
  int startLine = 200;
  int terminalLines = 230;
  int fhMinLine = 210;
  double epsilon = 0.02;
  int exploreTopK = 4;
  double statMargin = 0.10;
  double fhMargin = 0.15;
  double spatialMarginFh = 0.0556;
  int spatialK1 = 6;
  int evalL19Games = 500;
  int evalL19Ply2Games = 250;
  bool evalL19Ply2Explicit = false;
  int evalL19MaxLines = 100;
  uint64_t evalL19Seed = 91000000ULL;
  int evalEgGames = 500;
  int evalEgPly2Games = 500;
  bool evalEgPly2Explicit = false;
  uint64_t evalEgSeed = 91500000ULL;
  uint64_t seed = 21000000ULL;
  int threads = 10;
};

void printUsage(const char *prog) {
  fprintf(stderr,
          "Usage:\n"
          "  Collect L19: %s --mode=collect-l19 --stat-tb=TB --stat-nn=NN --out=CHUNK.bin [opts]\n"
          "  Collect EG:  %s --mode=collect-eg --stat-tb=TB --stat-nn=NN --fh-tb=FHTB "
          "--fh-nn=FHNN --out=CHUNK.bin [opts]\n"
          "  Analyze:     %s --mode=analyze --chunks=C0,C1,... --stat-tb=TB "
          "[--stat-nn=NN --fh-tb=FHTB --fh-nn=FHNN | --eval-eg-games=0] [opts]\n"
          "Collect options:\n"
          "  --games=N (50000) --max-lines=N (100, collect-l19)\n"
          "  --prefix-lines=N (20) --start-line=N (200) --terminal-lines=N (230) --fh-min-line=N "
          "(210)\n"
          "  --eps=F (0.02) --explore-topk=N (4) --stat-margin=F (0.10) --fh-margin=F (0.15)\n"
          "  --seed=U64 (21000000) --threads=N (10)\n"
          "Analyze options:\n"
          "  --stat-nn=NN --fh-tb=FHTB --fh-nn=FHNN --spatial-nn=SPN --spatial-k1=N (6) "
          "--spatial-margin-fh=F (0.0556)\n"
          "  --prefix-lines=N (20) --start-line=N (200) --terminal-lines=N (230) --fh-min-line=N "
          "(210)\n"
          "  --stat-margin=F (0.10) --fh-margin=F (0.15)\n"
          "  --eval-l19-games=N (500) --eval-l19-ply2-games=N (250) --eval-l19-max-lines=N (100) "
          "--eval-l19-seed=U64 (91000000)\n"
          "  --eval-eg-games=N (500) --eval-eg-ply2-games=N (500) --eval-eg-seed=U64 (91500000)\n"
          "  --tmp-dir=DIR --out-report=PATH --threads=N (10)\n"
          "  --extract-out=PATH --extract-max-boards=N --extract-max-holes=N (9) "
          "[--allow-mixed-extract=0|1]\n",
          prog, prog, prog);
}

template <typename IntT>
bool parseBoundedInt(std::string_view val, const char *flag, IntT lo, IntT hi, IntT &out) {
  IntT v{};
  if (!parseStrictInt(val, v) || v < lo || v > hi) {
    fprintf(stderr, "Error: invalid value for %s: '%.*s'\n", flag, static_cast<int>(val.size()),
            val.data());
    return false;
  }
  out = v;
  return true;
}

bool parseBoundedDouble(std::string_view val, const char *flag, double lo, double hi, double &out) {
  double v = 0.0;
  if (!parseStrictDouble(val, v) || v < lo || v > hi) {
    fprintf(stderr, "Error: invalid value for %s: '%.*s'\n", flag, static_cast<int>(val.size()),
            val.data());
    return false;
  }
  out = v;
  return true;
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
      if (val != "collect-l19" && val != "collect-eg" && val != "analyze") {
        fprintf(stderr, "Error: --mode must be collect-l19, collect-eg, or analyze\n");
        return false;
      }
      a.mode = std::string(val);
    } else if (tryPrefix(arg, "--stat-tb=", val)) {
      if (!markUniqueFlag(seen, "--stat-tb") || !parseNonEmptyPath(val, "--stat-tb", a.statTbPath))
        return false;
    } else if (tryPrefix(arg, "--stat-nn=", val)) {
      if (!markUniqueFlag(seen, "--stat-nn") || !parseNonEmptyPath(val, "--stat-nn", a.statNnPath))
        return false;
    } else if (tryPrefix(arg, "--fh-tb=", val)) {
      if (!markUniqueFlag(seen, "--fh-tb") || !parseNonEmptyPath(val, "--fh-tb", a.fhTbPath))
        return false;
    } else if (tryPrefix(arg, "--fh-nn=", val)) {
      if (!markUniqueFlag(seen, "--fh-nn") || !parseNonEmptyPath(val, "--fh-nn", a.fhNnPath))
        return false;
    } else if (tryPrefix(arg, "--spatial-nn=", val)) {
      if (!markUniqueFlag(seen, "--spatial-nn")
          || !parseNonEmptyPath(val, "--spatial-nn", a.spatialNnPath))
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
          || !parseBoundedInt(val, "--extract-max-boards", 1, 100000000, a.extractMaxBoards))
        return false;
    } else if (tryPrefix(arg, "--extract-max-holes=", val)) {
      if (!markUniqueFlag(seen, "--extract-max-holes")
          || !parseBoundedInt(val, "--extract-max-holes", 0, 9, a.extractMaxHoles))
        return false;
    } else if (tryPrefix(arg, "--allow-mixed-extract=", val)) {
      if (!markUniqueFlag(seen, "--allow-mixed-extract")
          || !das::cli::parseStrictBool01(val, a.allowMixedExtract)) {
        fprintf(stderr, "Error: invalid value for --allow-mixed-extract (expected 0 or 1)\n");
        return false;
      }
    } else if (tryPrefix(arg, "--games=", val)) {
      if (!markUniqueFlag(seen, "--games")
          || !parseBoundedInt(val, "--games", 1, 10000000, a.numGames))
        return false;
    } else if (tryPrefix(arg, "--max-lines=", val)) {
      if (!markUniqueFlag(seen, "--max-lines")
          || !parseBoundedInt(val, "--max-lines", 1, 10000, a.maxLines))
        return false;
    } else if (tryPrefix(arg, "--prefix-lines=", val)) {
      if (!markUniqueFlag(seen, "--prefix-lines")
          || !parseBoundedInt(val, "--prefix-lines", 1, 200, a.prefixLines))
        return false;
    } else if (tryPrefix(arg, "--start-line=", val)) {
      if (!markUniqueFlag(seen, "--start-line")
          || !parseBoundedInt(val, "--start-line", 130, 229, a.startLine))
        return false;
    } else if (tryPrefix(arg, "--terminal-lines=", val)) {
      if (!markUniqueFlag(seen, "--terminal-lines")
          || !parseBoundedInt(val, "--terminal-lines", 131, 230, a.terminalLines))
        return false;
    } else if (tryPrefix(arg, "--fh-min-line=", val)) {
      if (!markUniqueFlag(seen, "--fh-min-line")
          || !parseBoundedInt(val, "--fh-min-line", 130, 229, a.fhMinLine))
        return false;
    } else if (tryPrefix(arg, "--eps=", val)) {
      if (!markUniqueFlag(seen, "--eps") || !parseBoundedDouble(val, "--eps", 0.0, 1.0, a.epsilon))
        return false;
    } else if (tryPrefix(arg, "--explore-topk=", val)) {
      if (!markUniqueFlag(seen, "--explore-topk")
          || !parseBoundedInt(val, "--explore-topk", 1, DAS_MAX_LOCK_MOVES, a.exploreTopK))
        return false;
    } else if (tryPrefix(arg, "--stat-margin=", val)) {
      if (!markUniqueFlag(seen, "--stat-margin")
          || !parseBoundedDouble(val, "--stat-margin", 0.0, 10.0, a.statMargin))
        return false;
    } else if (tryPrefix(arg, "--fh-margin=", val)) {
      if (!markUniqueFlag(seen, "--fh-margin")
          || !parseBoundedDouble(val, "--fh-margin", 0.0, 10.0, a.fhMargin))
        return false;
    } else if (tryPrefix(arg, "--spatial-margin-fh=", val)) {
      if (!markUniqueFlag(seen, "--spatial-margin-fh")
          || !parseBoundedDouble(val, "--spatial-margin-fh", 0.0, 10.0, a.spatialMarginFh))
        return false;
    } else if (tryPrefix(arg, "--spatial-k1=", val)) {
      if (!markUniqueFlag(seen, "--spatial-k1")
          || !parseBoundedInt(val, "--spatial-k1", -1, 64, a.spatialK1))
        return false;
    } else if (tryPrefix(arg, "--eval-l19-games=", val)) {
      if (!markUniqueFlag(seen, "--eval-l19-games")
          || !parseBoundedInt(val, "--eval-l19-games", 0, 100000, a.evalL19Games))
        return false;
    } else if (tryPrefix(arg, "--eval-l19-ply2-games=", val)) {
      if (!markUniqueFlag(seen, "--eval-l19-ply2-games")
          || !parseBoundedInt(val, "--eval-l19-ply2-games", 0, 100000, a.evalL19Ply2Games))
        return false;
      a.evalL19Ply2Explicit = true;
    } else if (tryPrefix(arg, "--eval-l19-max-lines=", val)) {
      if (!markUniqueFlag(seen, "--eval-l19-max-lines")
          || !parseBoundedInt(val, "--eval-l19-max-lines", 1, 1000, a.evalL19MaxLines))
        return false;
    } else if (tryPrefix(arg, "--eval-l19-seed=", val)) {
      if (!markUniqueFlag(seen, "--eval-l19-seed")
          || !parseBoundedInt(val, "--eval-l19-seed", uint64_t{0},
                              std::numeric_limits<uint64_t>::max(), a.evalL19Seed))
        return false;
    } else if (tryPrefix(arg, "--eval-eg-games=", val)) {
      if (!markUniqueFlag(seen, "--eval-eg-games")
          || !parseBoundedInt(val, "--eval-eg-games", 0, 100000, a.evalEgGames))
        return false;
    } else if (tryPrefix(arg, "--eval-eg-ply2-games=", val)) {
      if (!markUniqueFlag(seen, "--eval-eg-ply2-games")
          || !parseBoundedInt(val, "--eval-eg-ply2-games", 0, 100000, a.evalEgPly2Games))
        return false;
      a.evalEgPly2Explicit = true;
    } else if (tryPrefix(arg, "--eval-eg-seed=", val)) {
      if (!markUniqueFlag(seen, "--eval-eg-seed")
          || !parseBoundedInt(val, "--eval-eg-seed", uint64_t{0},
                              std::numeric_limits<uint64_t>::max(), a.evalEgSeed))
        return false;
    } else if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seen, "--seed")
          || !parseBoundedInt(val, "--seed", uint64_t{0}, std::numeric_limits<uint64_t>::max(),
                              a.seed))
        return false;
    } else if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seen, "--threads")
          || !parseBoundedInt(val, "--threads", 1, 128, a.threads))
        return false;
    } else {
      fprintf(stderr, "Error: unknown argument: %.*s\n", static_cast<int>(arg.size()), arg.data());
      return false;
    }
  }

  if (a.mode.empty() || a.statTbPath.empty()) {
    fprintf(stderr, "Error: --mode and --stat-tb are required\n");
    return false;
  }

  auto forbidFlag = [&](const char *flag, const char *ctx) -> bool {
    if (seen.count(flag) != 0) {
      fprintf(stderr, "Error: %s is invalid in %s\n", flag, ctx);
      return false;
    }
    return true;
  };

  if (a.mode == "collect-l19") {
    if (a.statNnPath.empty() || a.outPath.empty()) {
      fprintf(stderr, "Error: --mode=collect-l19 requires --stat-nn and --out=CHUNK.bin\n");
      return false;
    }
    for (const char *f : {"--fh-tb",
                          "--fh-nn",
                          "--spatial-nn",
                          "--spatial-k1",
                          "--spatial-margin-fh",
                          "--prefix-lines",
                          "--start-line",
                          "--terminal-lines",
                          "--fh-min-line",
                          "--fh-margin",
                          "--chunks",
                          "--out-report",
                          "--tmp-dir",
                          "--eval-l19-games",
                          "--eval-l19-ply2-games",
                          "--eval-l19-max-lines",
                          "--eval-l19-seed",
                          "--eval-eg-games",
                          "--eval-eg-ply2-games",
                          "--eval-eg-seed",
                          "--extract-out",
                          "--extract-max-boards",
                          "--extract-max-holes",
                          "--allow-mixed-extract"}) {
      if (!forbidFlag(f, "--mode=collect-l19"))
        return false;
    }
  } else if (a.mode == "collect-eg") {
    if (a.statNnPath.empty() || a.outPath.empty() || a.fhTbPath.empty() || a.fhNnPath.empty()) {
      fprintf(stderr, "Error: --mode=collect-eg requires --stat-nn, --out, --fh-tb, and --fh-nn\n");
      return false;
    }
    if (a.startLine >= a.terminalLines) {
      fprintf(stderr, "Error: --start-line (%d) must be < --terminal-lines (%d)\n", a.startLine,
              a.terminalLines);
      return false;
    }
    if (a.fhMinLine >= a.terminalLines) {
      fprintf(stderr, "Error: --fh-min-line (%d) must be < --terminal-lines (%d)\n", a.fhMinLine,
              a.terminalLines);
      return false;
    }
    if (seen.count("--fh-min-line") != 0 && a.fhMinLine < a.startLine) {
      fprintf(stderr, "Error: --fh-min-line (%d) must be >= --start-line (%d)\n", a.fhMinLine,
              a.startLine);
      return false;
    }
    if (seen.count("--fh-min-line") == 0 && a.fhMinLine < a.startLine) {
      a.fhMinLine = a.startLine;
    }
    for (const char *f :
         {"--max-lines", "--spatial-nn", "--spatial-k1", "--spatial-margin-fh", "--chunks",
          "--out-report", "--tmp-dir", "--eval-l19-games", "--eval-l19-ply2-games",
          "--eval-l19-max-lines", "--eval-l19-seed", "--eval-eg-games", "--eval-eg-ply2-games",
          "--eval-eg-seed", "--extract-out", "--extract-max-boards", "--extract-max-holes",
          "--allow-mixed-extract"}) {
      if (!forbidFlag(f, "--mode=collect-eg"))
        return false;
    }
  } else {
    if (a.chunksCsv.empty()) {
      fprintf(stderr, "Error: --mode=analyze requires --chunks=C0,C1,...\n");
      return false;
    }
    for (const char *f : {"--out", "--games", "--max-lines", "--eps", "--explore-topk", "--seed"}) {
      if (!forbidFlag(f, "--mode=analyze"))
        return false;
    }
    const bool anyEval = (a.evalL19Games > 0 || a.evalEgGames > 0);
    if (anyEval && a.statNnPath.empty()) {
      fprintf(stderr, "Error: --stat-nn is required when --eval-l19-games > 0 or --eval-eg-games "
                      "> 0\n");
      return false;
    }
    if (!anyEval) {
      for (const char *f : {"--stat-nn", "--stat-margin"}) {
        if (!forbidFlag(f, "audit-only --mode=analyze (both eval counts == 0)"))
          return false;
      }
    }
    if (a.evalL19Games == 0) {
      for (const char *f : {"--eval-l19-max-lines", "--eval-l19-seed"}) {
        if (!forbidFlag(f, "--mode=analyze with --eval-l19-games=0"))
          return false;
      }
    }
    if (a.evalEgGames == 0) {
      for (const char *f : {"--fh-nn", "--spatial-nn", "--spatial-k1", "--spatial-margin-fh",
                            "--fh-margin", "--fh-min-line", "--prefix-lines", "--start-line",
                            "--terminal-lines", "--eval-eg-seed"}) {
        if (!forbidFlag(f, "--mode=analyze with --eval-eg-games=0"))
          return false;
      }
    } else {
      if (a.fhTbPath.empty() || a.fhNnPath.empty()) {
        fprintf(stderr, "Error: --eval-eg-games > 0 requires --fh-tb and --fh-nn\n");
        return false;
      }
      if (a.startLine >= a.terminalLines) {
        fprintf(stderr, "Error: --start-line (%d) must be < --terminal-lines (%d)\n", a.startLine,
                a.terminalLines);
        return false;
      }
      if (a.fhMinLine >= a.terminalLines) {
        fprintf(stderr, "Error: --fh-min-line (%d) must be < --terminal-lines (%d)\n", a.fhMinLine,
                a.terminalLines);
        return false;
      }
      if (seen.count("--fh-min-line") != 0 && a.fhMinLine < a.startLine) {
        fprintf(stderr, "Error: --fh-min-line (%d) must be >= --start-line (%d)\n", a.fhMinLine,
                a.startLine);
        return false;
      }
      if (a.spatialNnPath.empty()
          && (seen.count("--spatial-k1") != 0 || seen.count("--spatial-margin-fh") != 0)) {
        fprintf(stderr, "Error: --spatial-k1/--spatial-margin-fh require --spatial-nn\n");
        return false;
      }
    }
    if (a.extractOut.empty()
        && (seen.count("--extract-max-boards") != 0
            || seen.count("--extract-max-holes") != 0
            || seen.count("--allow-mixed-extract") != 0)) {
      fprintf(stderr, "Error: --extract-max-boards/--extract-max-holes/--allow-mixed-extract "
                      "require --extract-out\n");
      return false;
    }
    if (!a.extractOut.empty() && a.extractMaxBoards <= 0) {
      fprintf(stderr, "Error: --extract-out requires --extract-max-boards > 0\n");
      return false;
    }
    if (a.evalL19Ply2Games > a.evalL19Games) {
      if (a.evalL19Ply2Explicit) {
        fprintf(stderr, "Error: --eval-l19-ply2-games (%d) exceeds --eval-l19-games (%d)\n",
                a.evalL19Ply2Games, a.evalL19Games);
        return false;
      }
      a.evalL19Ply2Games = a.evalL19Games;
    }
    if (a.evalEgPly2Games > a.evalEgGames) {
      if (a.evalEgPly2Explicit) {
        fprintf(stderr, "Error: --eval-eg-ply2-games (%d) exceeds --eval-eg-games (%d)\n",
                a.evalEgPly2Games, a.evalEgGames);
        return false;
      }
      a.evalEgPly2Games = a.evalEgGames;
    }
  }
  return true;
}

bool writeTextAtomic(const std::string &path, const std::string &text) {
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
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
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

bool writeChunkAtomic(const std::string &path, const CensusHeaderV2 &hdr,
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

bool loadStatModel(const std::string &tbPath, const std::string &nnPath, IndexedDasRtTablebase &tb,
                   TinyDasNet &nn) {
  std::string err;
  MappedDasRtTablebase mapped;
  if (!mapped.open(tbPath, &err, /*verifyRecords=*/false)
      || !das::detail::indexAndReleaseMappedPrefixTb(mapped, tb, &err)) {
    fprintf(stderr, "Error loading --stat-tb: %s\n", err.c_str());
    return false;
  }
  if (!nn.loadForMode(nnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error loading --stat-nn: %s\n", err.c_str());
    return false;
  }
  if (nn.isFiniteHorizon()
      || nn.inputSpeed != das::InputSpeed::Hz10
      || nn.rngMode != tb.rngMode()
      || !das::nnLevelMatches(nn, tb.level())
      || !das::nnSupportsDasBuckets(nn, tb.numDasBuckets())) {
    fprintf(stderr, "Error: --stat-nn metadata incompatible with --stat-tb\n");
    return false;
  }
  return true;
}

// Per-worker reusable scratch for fast 1-ply RT collection (cache-line aligned to avoid false
// sharing across adjacent worker entries).
struct alignas(128) StatStepScratch {
  std::unique_ptr<RtDecisionWorkspace> ws = std::make_unique<RtDecisionWorkspace>();
  std::vector<std::array<uint16_t, das::BOARD_ROWS>> cellRows =
      std::vector<std::array<uint16_t, das::BOARD_ROWS>>(RtDecisionWorkspace::MAX_CELLS);
  std::vector<BoardKey> cellKeys = std::vector<BoardKey>(RtDecisionWorkspace::MAX_CELLS, EMPTY_KEY);
  std::vector<uint8_t> cellFits = std::vector<uint8_t>(RtDecisionWorkspace::MAX_CELLS, 0U);
  std::vector<uint8_t> cellInTb = std::vector<uint8_t>(RtDecisionWorkspace::MAX_CELLS, 0U);
  std::vector<uint8_t> cellGuided = std::vector<uint8_t>(RtDecisionWorkspace::MAX_CELLS, 0U);
  std::vector<int> bestBkt = std::vector<int>(RtDecisionWorkspace::MAX_CELLS, 0);
  std::vector<double> inTbQ;
  std::vector<double> rawNnQ;
  std::vector<int> order;
  std::vector<BoardKey> batchKeys;
  das::ShardedVisitCounter20::ShardBuckets byShard;

  void ensureFhBuffers() {
    if (inTbQ.empty()) {
      inTbQ.assign(RtDecisionWorkspace::MAX_CELLS * das::MAX_RT_VALUES_PER_BOARD, 0.0);
      rawNnQ.assign(RtDecisionWorkspace::MAX_CELLS * das::MAX_RT_VALUES_PER_BOARD, 0.0);
    }
  }
};

struct StepOutcome {
  bool alive = false;
  bool chosenInTb = false;
  bool afterFits = false;
  BoardKey afterKey = EMPTY_KEY;
  uint8_t lc = 0;
  int nextBucket = 0;
  std::array<uint16_t, das::BOARD_ROWS> afterRows{};
};

StepOutcome
stepStationary1PlyRt(const Board20 &board, int curP, int nextP, int bucket, bool zeroRt, Rng &rng,
                     const IndexedDasRtTablebase &statTb, const TinyDasNet &statNn,
                     const DasRtMoveTables &tables, const das::StepDiscountTable20 &disc,
                     const std::array<std::array<double, NUM_PIECES>, NUM_PIECES> &transProb,
                     double statMargin, double epsilon, int exploreTopK, StatStepScratch &sc) {
  StepOutcome out{};
  RtDecisionWorkspace &ws = *sc.ws;
  const int K = statTb.numDasBuckets();
  const int vpb = NUM_PIECES * K;
  const int repDas = das::dasBucketRepresentativeCharge(bucket, K);
  ws.search(tables, board, curP, &repDas, 1, /*forceZeroRt=*/zeroRt);
  const int nCells = ws.numCells();
  if (nCells <= 0 || nCells > DAS_MAX_LOCK_MOVES) {
    return out;
  }

  const bool explore = (epsilon > 0.0 && nCells > 1 && rng.nextUniform01() < epsilon);
  float childRow[das::MAX_RT_VALUES_PER_BOARD];
  float nnRow[das::MAX_RT_VALUES_PER_BOARD];

  bool anyInTb = false;
  for (int i = 0; i < nCells; ++i) {
    auto &afterRows = sc.cellRows[static_cast<size_t>(i)];
    const uint8_t lc = ws.computeAfterRows(board, curP, i, afterRows.data());
    const double rew = das::REWARD_NORM_TETRIS[lc];
    const double dFac = disc.f[lc];
    const int startRow = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                          static_cast<int>(ws.cell(i).y)))
                                   : 0;
    BoardKey afterKey{};
    const bool fitsKey = das::encodeBoardKey(afterRows.data(), afterKey, startRow);
    sc.cellKeys[static_cast<size_t>(i)] = afterKey;
    sc.cellFits[static_cast<size_t>(i)] = fitsKey ? 1U : 0U;
    sc.cellInTb[static_cast<size_t>(i)] = 0U;
    sc.cellGuided[static_cast<size_t>(i)] = 0U;

    double *qc = ws.q(i);
    if (!explore) {
      if (fitsKey && statTb.lookup(afterKey, childRow)) {
        anyInTb = true;
        sc.cellInTb[static_cast<size_t>(i)] = 1U;
        for (int o = 0; o < vpb; ++o) {
          qc[o] = rew + dFac * static_cast<double>(childRow[o]);
        }
      } else {
        for (int o = 0; o < vpb; ++o) {
          qc[o] = rew;
        }
        if (fitsKey) {
          sc.cellGuided[static_cast<size_t>(i)] = 1U;
          const bool topClear =
              ((afterRows[0] | afterRows[1] | afterRows[2]) & das::FULL_ROW_MASK) == 0U;
          const Board20 bAfter = topClear ? Board20::empty() : Board20::fromRows(afterRows.data());
          das::evalNnRtRow(statNn, afterRows.data(), K, nnRow);
          for (int n = 0; n < NUM_PIECES; ++n) {
            const bool canSpawn =
                topClear
                || !das::collides20(bAfter, n, das::SPAWN_COL, das::PIECES_20[n].initialY, 0);
            if (!canSpawn) {
              continue;
            }
            for (int k = 0; k < K; ++k) {
              const int o = das::rtValueIndex(n, k, K);
              const double est = std::max(0.0, static_cast<double>(nnRow[o]));
              qc[o] = rew + dFac * est;
            }
          }
        }
      }
    }
  }

  int pickCell = 0;
  int pickBucket = 0;
  if (explore) {
    // TB-unbiased 1-ply NN top-K exploration gated on nextP spawn survival.
    das::detail::computeBestBucketForCells(ws, K, sc.bestBkt.data());
    double nnQ[DAS_MAX_LOCK_MOVES];
    sc.order.clear();
    for (int i = 0; i < nCells; ++i) {
      const auto &afterRows = sc.cellRows[static_cast<size_t>(i)];
      const uint8_t lc = ws.cell(i).lc;
      const double rew = das::REWARD_NORM_TETRIS[lc];
      const double dFac = disc.f[lc];
      double cont = 0.0;
      if (sc.cellFits[static_cast<size_t>(i)] != 0U) {
        const bool topClear =
            ((afterRows[0] | afterRows[1] | afterRows[2]) & das::FULL_ROW_MASK) == 0U;
        const Board20 bAfter = topClear ? Board20::empty() : Board20::fromRows(afterRows.data());
        const bool canSpawn =
            topClear
            || !das::collides20(bAfter, nextP, das::SPAWN_COL, das::PIECES_20[nextP].initialY, 0);
        if (canSpawn) {
          const int bk = sc.bestBkt[static_cast<size_t>(i)];
          const double est =
              static_cast<double>(das::evalNnPieceBucket(statNn, afterRows.data(), nextP, bk, K));
          cont = std::max(0.0, est);
        }
      }
      nnQ[i] = rew + dFac * cont;
      sc.order.push_back(i);
    }
    std::sort(sc.order.begin(), sc.order.end(), [&](int lhs, int rhs) {
      if (nnQ[lhs] != nnQ[rhs]) {
        return nnQ[lhs] > nnQ[rhs];
      }
      return lhs < rhs;
    });
    const int hi = std::min<int>(static_cast<int>(sc.order.size()), exploreTopK);
    pickCell = sc.order[static_cast<size_t>(rng.nextInt(hi))];
    pickBucket = sc.bestBkt[static_cast<size_t>(pickCell)];
    if (sc.cellFits[static_cast<size_t>(pickCell)] != 0U
        && statTb.findRow(sc.cellKeys[static_cast<size_t>(pickCell)]) != nullptr) {
      sc.cellInTb[static_cast<size_t>(pickCell)] = 1U;
    }
  } else {
    if (anyInTb && statMargin > 0.0) {
      for (int i = 0; i < nCells; ++i) {
        if (sc.cellGuided[static_cast<size_t>(i)] == 0U) {
          continue;
        }
        const uint8_t lc = ws.cell(i).lc;
        const double rew = das::REWARD_NORM_TETRIS[lc];
        const double marginDelta = disc.f[lc] * statMargin;
        double *qc = ws.q(i);
        for (int o = 0; o < vpb; ++o) {
          qc[o] = std::max(rew, qc[o] - marginDelta);
        }
      }
    }
    if (zeroRt) {
      das::detail::computeBestBucketForCells(ws, K, sc.bestBkt.data());
      das::detail::chooseZeroRtGreedyCell(ws, sc.bestBkt, nextP, K, pickCell, pickBucket);
    } else {
      const RtDecisionWorkspace::Choice ch =
          ws.chooseAction(0, K, transProb[static_cast<size_t>(curP)]);
      if (!ch.any) {
        return out;
      }
      pickCell = ch.cellForNext[nextP];
      pickBucket = ch.bucketForNext[nextP];
    }
  }

  out.alive = true;
  out.chosenInTb = (sc.cellInTb[static_cast<size_t>(pickCell)] != 0U);
  out.afterFits = (sc.cellFits[static_cast<size_t>(pickCell)] != 0U);
  out.afterKey = sc.cellKeys[static_cast<size_t>(pickCell)];
  out.lc = ws.cell(pickCell).lc;
  out.nextBucket = pickBucket;
  out.afterRows = sc.cellRows[static_cast<size_t>(pickCell)];
  return out;
}

StepOutcome stepFh1PlyRt(const Board20 &board, int curLines, int curP, int nextP, int bucket,
                         Rng &rng, const IndexedFhDasTablebase &fhTb, const TinyDasNet &fhNn,
                         const DasRtMoveTables &tables,
                         const std::array<std::array<double, NUM_PIECES>, NUM_PIECES> &transProb,
                         const std::vector<double> &emptyByOff,
                         const std::vector<double> &theoMaxByOff, double statEmptyVal,
                         double fhMargin, double epsilon, int exploreTopK, StatStepScratch &sc) {
  StepOutcome out{};
  RtDecisionWorkspace &ws = *sc.ws;
  const int K = fhTb.numDasBuckets();
  const int vpb = NUM_PIECES * K;
  const int minLines = fhTb.minLines();
  const int maxLines = fhTb.maxLines();
  const int termLines = fhTb.terminalLines();
  const int repDas = das::dasBucketRepresentativeCharge(bucket, K);
  ws.search(tables, board, curP, &repDas, 1, /*forceZeroRt=*/false);
  const int nCells = ws.numCells();
  if (nCells <= 0 || nCells > DAS_MAX_LOCK_MOVES) {
    return out;
  }

  const bool explore = (epsilon > 0.0 && nCells > 1 && rng.nextUniform01() < epsilon);
  float childRow[das::MAX_RT_VALUES_PER_BOARD];

  bool anyInTb = false;
  for (int i = 0; i < nCells; ++i) {
    auto &afterRows = sc.cellRows[static_cast<size_t>(i)];
    const uint8_t lc = ws.computeAfterRows(board, curP, i, afterRows.data());
    const double rew = das::fhRewardAtLines18Start(curLines, lc);
    const int nextLines = curLines + static_cast<int>(lc);
    const int startRow = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                          static_cast<int>(ws.cell(i).y)))
                                   : 0;
    BoardKey afterKey{};
    const bool fitsKey = das::encodeBoardKey(afterRows.data(), afterKey, startRow);
    sc.cellKeys[static_cast<size_t>(i)] = afterKey;
    sc.cellFits[static_cast<size_t>(i)] = fitsKey ? 1U : 0U;
    sc.cellInTb[static_cast<size_t>(i)] = 0U;
    sc.cellGuided[static_cast<size_t>(i)] = 0U;

    if (explore) {
      continue;
    }

    double *qc = ws.q(i);
    if (nextLines >= termLines) {
      anyInTb = true;
      sc.cellInTb[static_cast<size_t>(i)] = 1U;
      for (int o = 0; o < vpb; ++o) {
        qc[o] = rew;
      }
      continue;
    }
    if (fitsKey && fhTb.lookupSlice(nextLines, afterKey, childRow)) {
      anyInTb = true;
      sc.cellInTb[static_cast<size_t>(i)] = 1U;
      for (int o = 0; o < vpb; ++o) {
        qc[o] = rew + static_cast<double>(childRow[o]);
      }
    } else {
      const bool inSliceRange = (nextLines >= minLines && nextLines <= maxLines);
      const double emptyNext =
          inSliceRange ? emptyByOff[static_cast<size_t>(nextLines - minLines)] : 0.0;
      if (fitsKey && (fhNn.isFhRawPoints || emptyNext > 0.0)) {
        sc.cellGuided[static_cast<size_t>(i)] = 1U;
        const bool topClear =
            ((afterRows[0] | afterRows[1] | afterRows[2]) & das::FULL_ROW_MASK) == 0U;
        const Board20 bAfter = topClear ? Board20::empty() : Board20::fromRows(afterRows.data());
        const bool nextCanSpawn =
            topClear
            || !das::collides20(bAfter, nextP, das::SPAWN_COL, das::PIECES_20[nextP].initialY, 0);
        const double capNext = inSliceRange
                                   ? theoMaxByOff[static_cast<size_t>(nextLines - minLines)]
                                   : das::fhTheoreticalMaxScore(nextLines, termLines, 0.0);
        das::detail::fillFhGuidedOutCellQ(
            fhNn, afterRows.data(), K, nextLines, termLines, rew, emptyNext, capNext, statEmptyVal,
            fhMargin, topClear, bAfter, nextP, nextCanSpawn,
            &sc.inTbQ[static_cast<size_t>(i) * das::MAX_RT_VALUES_PER_BOARD],
            &sc.rawNnQ[static_cast<size_t>(i) * das::MAX_RT_VALUES_PER_BOARD]);
      } else {
        for (int o = 0; o < vpb; ++o) {
          qc[o] = rew;
        }
      }
    }
  }

  int pickCell = 0;
  int pickBucket = 0;
  if (explore) {
    das::detail::computeBestBucketForCells(ws, K, sc.bestBkt.data());
    double nnQ[DAS_MAX_LOCK_MOVES];
    float childHorizon[das::NN_HORIZON_DIM];
    sc.order.clear();
    for (int i = 0; i < nCells; ++i) {
      const auto &afterRows = sc.cellRows[static_cast<size_t>(i)];
      const uint8_t lc = ws.cell(i).lc;
      const double rew = das::fhRewardAtLines18Start(curLines, lc);
      const int nextLines = curLines + static_cast<int>(lc);
      double cont = 0.0;
      if (nextLines < termLines && sc.cellFits[static_cast<size_t>(i)] != 0U) {
        const bool inSliceRange = (nextLines >= minLines && nextLines <= maxLines);
        const double emptyNext =
            inSliceRange ? emptyByOff[static_cast<size_t>(nextLines - minLines)] : 0.0;
        if (fhNn.isFhRawPoints || emptyNext > 0.0) {
          const bool topClear =
              ((afterRows[0] | afterRows[1] | afterRows[2]) & das::FULL_ROW_MASK) == 0U;
          const Board20 bAfter = topClear ? Board20::empty() : Board20::fromRows(afterRows.data());
          const bool canSpawn =
              topClear
              || !das::collides20(bAfter, nextP, das::SPAWN_COL, das::PIECES_20[nextP].initialY, 0);
          if (canSpawn) {
            const float *hPtr = nullptr;
            if (fhNn.isFiniteHorizon()) {
              das::fillFhHorizonFeatures(nextLines, termLines, childHorizon);
              hPtr = childHorizon;
            }
            const int bk = sc.bestBkt[static_cast<size_t>(i)];
            const double est = std::max(0.0, static_cast<double>(das::evalNnPieceBucket(
                                                 fhNn, afterRows.data(), nextP, bk, K, hPtr)));
            const double scalePts =
                fhNn.isFhRawPoints
                    ? das::FH_POINT_UNIT
                    : (fhNn.isHorizonNormalized ? emptyNext : (emptyNext / statEmptyVal));
            const double capNext = inSliceRange
                                       ? theoMaxByOff[static_cast<size_t>(nextLines - minLines)]
                                       : das::fhTheoreticalMaxScore(nextLines, termLines, 0.0);
            cont = std::min(capNext, est * scalePts);
          }
        }
      }
      nnQ[i] = rew + cont;
      sc.order.push_back(i);
    }
    std::sort(sc.order.begin(), sc.order.end(), [&](int lhs, int rhs) {
      if (nnQ[lhs] != nnQ[rhs]) {
        return nnQ[lhs] > nnQ[rhs];
      }
      return lhs < rhs;
    });
    const int hi = std::min<int>(static_cast<int>(sc.order.size()), exploreTopK);
    pickCell = sc.order[static_cast<size_t>(rng.nextInt(hi))];
    pickBucket = sc.bestBkt[static_cast<size_t>(pickCell)];
    const int nl = curLines + static_cast<int>(ws.cell(pickCell).lc);
    if (nl >= termLines
        || (sc.cellFits[static_cast<size_t>(pickCell)] != 0U
            && fhTb.hasLineCount(nl)
            && fhTb.contains(sc.cellKeys[static_cast<size_t>(pickCell)]))) {
      sc.cellInTb[static_cast<size_t>(pickCell)] = 1U;
    }
  } else {
    das::detail::applyGuidedOutCellsQ(ws, sc.cellGuided, sc.inTbQ, sc.rawNnQ, anyInTb, vpb);
    const RtDecisionWorkspace::Choice ch =
        ws.chooseAction(0, K, transProb[static_cast<size_t>(curP)]);
    if (!ch.any) {
      return out;
    }
    pickCell = ch.cellForNext[nextP];
    pickBucket = ch.bucketForNext[nextP];
  }

  out.alive = true;
  out.chosenInTb = (sc.cellInTb[static_cast<size_t>(pickCell)] != 0U);
  out.afterFits = (sc.cellFits[static_cast<size_t>(pickCell)] != 0U);
  out.afterKey = sc.cellKeys[static_cast<size_t>(pickCell)];
  out.lc = ws.cell(pickCell).lc;
  out.nextBucket = pickBucket;
  out.afterRows = sc.cellRows[static_cast<size_t>(pickCell)];
  return out;
}

int runCollectL19(const CliArgs &a) {
  const auto t0 = Clock::now();
  IndexedDasRtTablebase statTb;
  TinyDasNet statNn;
  if (!loadStatModel(a.statTbPath, a.statNnPath, statTb, statNn)) {
    return 1;
  }
  const int level = statTb.level();
  const int K = statTb.numDasBuckets();
  const int rtFrames = static_cast<int>(statTb.header().reactionTimeFrames);
  const das::RngMode rngMode = statTb.rngMode();
  const DasRtMoveTables tables(das::moveConfigFromHeaderV4(statTb.header()));
  const das::StepDiscountTable20 disc =
      das::StepDiscountTable20::make(statTb.gamma(), statTb.discountMode());
  const auto transProb = das::detail::buildTransitionProbMatrix(rngMode);

  printf("Collecting %df RT L%d stationary census: games=%d maxLines=%d eps=%.4f topK=%d "
         "margin=%.3f seed=%llu threads=%d\n",
         rtFrames, level, a.numGames, a.maxLines, a.epsilon, a.exploreTopK, a.statMargin,
         static_cast<unsigned long long>(a.seed), a.threads);
  printf("  TB: %s (%llu boards, rt=%d, K=%d, gamma=%.5f [%s])\n", a.statTbPath.c_str(),
         static_cast<unsigned long long>(statTb.size()), rtFrames, K, statTb.gamma(),
         das::discountModeName(statTb.discountMode()));
  fflush(stdout);

  das::ShardedVisitCounter20 counter;
  std::atomic<int> nextGame{0};
  std::atomic<int> gamesDone{0};
  std::atomic<uint64_t> totalMoves{0};
  std::atomic<uint64_t> fitsKeyMoves{0};
  std::atomic<uint64_t> inTbMoves{0};
  std::atomic<uint64_t> topOuts{0};
  std::atomic<int> nextPct{10};

  das::detail::PersistentWorkerPool pool(std::max(1, std::min(a.threads, a.numGames)));
  pool.run([&](int tid) {
    StatStepScratch sc;
    sc.batchKeys.reserve(COLLECT_BATCH_SIZE);
    const size_t shardStart =
        static_cast<size_t>(tid * 7) & (das::ShardedVisitCounter20::NUM_SHARDS - 1);

    auto flushBatch = [&]() {
      if (!sc.batchKeys.empty()) {
        counter.addBatch(sc.batchKeys, sc.byShard, 0U, nullptr, shardStart);
        sc.batchKeys.clear();
      }
    };

    while (!stopRequested()) {
      const int g = nextGame.fetch_add(1, std::memory_order_relaxed);
      if (g >= a.numGames) {
        break;
      }
      Rng rng(a.seed + static_cast<uint64_t>(g) * GAME_SEED_STRIDE);
      Board20 board = Board20::empty();
      int curP = rng.sampleOpeningPiece(rngMode);
      int nextP = rng.sampleNextPiece(rngMode, curP);
      int bucket = K - 1;
      int lines = 0;
      uint64_t gMoves = 0;
      uint64_t gFits = 0;
      uint64_t gInTb = 0;
      bool died = false;

      BoardKey curBk{};
      bool curFits = das::encodeBoardKey(board.rows(), curBk);

      while (lines < a.maxLines && gMoves < MAX_MOVES_PER_GAME) {
        const StepOutcome st = stepStationary1PlyRt(
            board, curP, nextP, bucket, /*zeroRt=*/(gMoves == 0), rng, statTb, statNn, tables, disc,
            transProb, a.statMargin, a.epsilon, a.exploreTopK, sc);
        if (!st.alive) {
          died = true;
          break;
        }
        if (curFits) {
          ++gFits;
          sc.batchKeys.push_back(curBk);
          if (sc.batchKeys.size() >= COLLECT_BATCH_SIZE) {
            flushBatch();
          }
        }
        ++gMoves;
        if (st.chosenInTb) {
          ++gInTb;
        }
        board = Board20::fromRows(st.afterRows.data());
        curBk = st.afterKey;
        curFits = st.afterFits;
        lines += static_cast<int>(st.lc);
        bucket = st.nextBucket;
        curP = nextP;
        nextP = rng.sampleNextPiece(rngMode, curP);
      }

      totalMoves.fetch_add(gMoves, std::memory_order_relaxed);
      fitsKeyMoves.fetch_add(gFits, std::memory_order_relaxed);
      inTbMoves.fetch_add(gInTb, std::memory_order_relaxed);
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
          printf("  [collect-l19] %d/%d (%d%%) moves=%.2fM (%.0f mv/s) inTb=%.2f%% topOut=%.2f%% "
                 "el=%.1fs ETA=%.1fs\n",
                 done, a.numGames, pct, mvNow / 1e6, mvNow / std::max(el, 1e-6),
                 100.0 * inTbMoves.load(std::memory_order_relaxed) / std::max<uint64_t>(1, mvNow),
                 100.0 * topOuts.load(std::memory_order_relaxed) / std::max(done, 1), el, eta);
          fflush(stdout);
          break;
        }
      }
    }
    flushBatch();
  });

  // Release statTb (1.33 GB) before draining the visit counter into the sorted output vector.
  statTb.clear();

  const uint32_t finishedGames = static_cast<uint32_t>(gamesDone.load());
  if (stopRequested() && finishedGames == 0U) {
    fprintf(stderr, "Interrupted before completing any games; no chunk written.\n");
    return stopExitCode();
  }

  const auto tDrain = Clock::now();
  auto entries = counter.drainAndRelease();
  const double drainSec = std::chrono::duration<double>(Clock::now() - tDrain).count();

  CensusHeaderV2 hdr{};
  std::memcpy(hdr.magic, CENSUS_MAGIC, 8);
  hdr.level = static_cast<uint32_t>(level);
  hdr.rtFrames = static_cast<uint32_t>(rtFrames);
  hdr.numDasBuckets = static_cast<uint32_t>(K);
  hdr.regime = REGIME_STATIONARY_L19;
  hdr.startLine = 0U;
  hdr.maxLines = static_cast<uint32_t>(a.maxLines);
  hdr.numGames = finishedGames;
  hdr.reserved0 = 0U;
  hdr.seed = a.seed;
  hdr.epsilon = a.epsilon;
  hdr.margin = a.statMargin;
  hdr.totalMoves = totalMoves.load();
  hdr.fitsKeyMoves = fitsKeyMoves.load();
  hdr.uniqueBoards = entries.size();
  hdr.topOuts = topOuts.load();

  if (!writeChunkAtomic(a.outPath, hdr, entries)) {
    return 1;
  }

  const double totalSec = std::chrono::duration<double>(Clock::now() - t0).count();
  const double mv = static_cast<double>(std::max<uint64_t>(1, hdr.totalMoves));
  printf("DONE collect-l19 -> %s\n", a.outPath.c_str());
  printf("  games=%u (topOut=%llu, %.2f%%) | moves=%llu (fitsKey=%llu, %.3f%%) | uniques=%llu\n",
         hdr.numGames, static_cast<unsigned long long>(hdr.topOuts),
         100.0 * hdr.topOuts / std::max<uint32_t>(1, hdr.numGames),
         static_cast<unsigned long long>(hdr.totalMoves),
         static_cast<unsigned long long>(hdr.fitsKeyMoves), 100.0 * hdr.fitsKeyMoves / mv,
         static_cast<unsigned long long>(hdr.uniqueBoards));
  printf("  chosen inTb=%.2f%% | wall=%.1fs (drain=%.1fs, %.0f mv/s)\n",
         100.0 * inTbMoves.load() / mv, totalSec, drainSec,
         hdr.totalMoves / std::max(totalSec, 1e-6));
  return stopRequested() ? stopExitCode() : 0;
}

int runCollectEg(const CliArgs &a) {
  const auto t0 = Clock::now();
  IndexedDasRtTablebase statTb;
  TinyDasNet statNn;
  if (!loadStatModel(a.statTbPath, a.statNnPath, statTb, statNn)) {
    return 1;
  }
  if (statTb.level() != 19) {
    fprintf(stderr, "Error: collect-eg requires L19 --stat-tb (got L%d)\n", statTb.level());
    return 1;
  }
  const double statEmptyVal = statTb.emptyBoardValue();
  if (!std::isfinite(statEmptyVal) || !(statEmptyVal > 0.0)) {
    fprintf(stderr, "Error: --stat-tb has non-positive or non-finite emptyBoardValue\n");
    return 1;
  }

  std::string err;
  IndexedFhDasTablebase fhTb;
  if (!fhTb.open(a.fhTbPath, &err)) {
    fprintf(stderr, "Error loading --fh-tb: %s\n", err.c_str());
    return 1;
  }
  if (fhTb.levelBand() != 19
      || fhTb.rngMode() != statTb.rngMode()
      || fhTb.numDasBuckets() != statTb.numDasBuckets()
      || fhTb.terminalLines() != a.terminalLines
      || das::moveConfigFromHeaderFh(fhTb.header())
             != das::moveConfigFromHeaderV4(statTb.header())) {
    fprintf(stderr, "Error: --fh-tb metadata/move-config disagrees with --stat-tb\n");
    return 1;
  }
  if (a.fhMinLine < fhTb.minLines() || a.fhMinLine > fhTb.maxLines()) {
    fprintf(stderr, "Error: --fh-min-line (%d) outside FH TB slice range [%d..%d]\n", a.fhMinLine,
            fhTb.minLines(), fhTb.maxLines());
    return 1;
  }
  TinyDasNet fhNn;
  if (!fhNn.loadForMode(a.fhNnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error loading --fh-nn: %s\n", err.c_str());
    return 1;
  }
  if (fhNn.inputSpeed != das::InputSpeed::Hz10
      || fhNn.rngMode != statTb.rngMode()
      || !das::nnLevelMatches(fhNn, 19)
      || !das::nnSupportsDasBuckets(fhNn, statTb.numDasBuckets())) {
    fprintf(stderr, "Error: --fh-nn metadata incompatible with --fh-tb\n");
    return 1;
  }

  const int level = statTb.level();
  const int K = statTb.numDasBuckets();
  const int rtFrames = static_cast<int>(statTb.header().reactionTimeFrames);
  const das::RngMode rngMode = statTb.rngMode();
  const DasRtMoveTables tables(das::moveConfigFromHeaderV4(statTb.header()));
  const das::StepDiscountTable20 statDisc =
      das::StepDiscountTable20::make(statTb.gamma(), statTb.discountMode());
  const auto transProb = das::detail::buildTransitionProbMatrix(rngMode);

  const int fhMin = fhTb.minLines();
  const int fhMax = fhTb.maxLines();
  const int lineSpan = fhMax - fhMin + 1;
  std::vector<double> emptyByOff(static_cast<size_t>(lineSpan), 0.0);
  std::vector<double> theoMaxByOff(static_cast<size_t>(lineSpan), 0.0);
  for (int l = fhMin; l <= fhMax; ++l) {
    const size_t off = static_cast<size_t>(l - fhMin);
    const double ev = fhTb.emptyBoardValueAt(l);
    emptyByOff[off] = (std::isfinite(ev) && ev > 0.0) ? ev : 0.0;
    theoMaxByOff[off] = das::fhTheoreticalMaxScore(l, a.terminalLines, 0.0);
  }

  printf("Collecting %df RT Endgame L%d->%d census (fhMin=%d): attempts=%d prefix=%d eps=%.4f "
         "topK=%d statM=%.3f fhM=%.3f seed=%llu threads=%d\n",
         rtFrames, a.startLine, a.terminalLines, a.fhMinLine, a.numGames, a.prefixLines, a.epsilon,
         a.exploreTopK, a.statMargin, a.fhMargin, static_cast<unsigned long long>(a.seed),
         a.threads);
  printf("  FH TB: %s (%llu boards, slices %d..%d, BAND_WIDTH=2 mega-batch=%d)\n",
         a.fhTbPath.c_str(), static_cast<unsigned long long>(fhTb.size()), fhMin, fhMax,
         EG_COLLECT_MEGA_BATCH);
  fflush(stdout);

  das::ShardedVisitCounter20 counter;
  uint64_t validGames = 0;
  uint64_t totalMoves = 0;
  uint64_t fitsKeyMoves = 0;
  uint64_t inTbMoves = 0;
  uint64_t m200 = 0, m210 = 0, m220 = 0;
  uint64_t reach220 = 0, surv230 = 0;
  uint64_t topOuts = 0;

  struct alignas(128) EgSlot {
    Board20 board = Board20::empty();
    BoardKey curBk = EMPTY_KEY;
    bool curFits = false;
    Rng rng{0ULL};
    int curP = 0;
    int nextP = 0;
    int bucket = 1;
    int lines = 200;
    int steps = 0;
    bool reached220 = false;
    bool toppedOut = false;
    bool alive = false;
    bool valid = false;
  };

  const int poolThreads = std::max(1, std::min(a.threads, a.numGames));
  das::detail::PersistentWorkerPool pool(poolThreads);
  std::vector<EgSlot> slots;
  std::vector<StatStepScratch> workerSc(static_cast<size_t>(poolThreads));
  for (int t = 0; t < poolThreads; ++t) {
    workerSc[static_cast<size_t>(t)].ensureFhBuffers();
    workerSc[static_cast<size_t>(t)].batchKeys.reserve(COLLECT_BATCH_SIZE);
  }
  das::FhPrefixWarmupConfig20 pcfg{};
  pcfg.prefixLines = a.prefixLines;
  pcfg.emptyStartFrac = 0.0;
  pcfg.outMargin = a.statMargin;

  // Check gStopSignal only at mega-batch boundaries (or discard any interrupted in-flight
  // mega-batch) so persisted chunks contain strictly complete startLine -> terminalLines games.
  for (int batchBase = 0; batchBase < a.numGames && !stopRequested();
       batchBase += EG_COLLECT_MEGA_BATCH) {
    const int batchCount = std::min(EG_COLLECT_MEGA_BATCH, a.numGames - batchBase);
    slots.assign(static_cast<size_t>(batchCount), EgSlot{});

    // Phase 1: Stationary warm-up from empty board to L=startLine + overshoot.
    {
      std::atomic<int> nextLocal{0};
      pool.run([&](int tid) {
        StatStepScratch &sc = workerSc[static_cast<size_t>(tid)];
        das::detail::RtPrefixWarmupScratch wscr{sc.ws.get(), &sc.cellRows, &sc.bestBkt,
                                                &sc.cellGuided};
        while (!stopRequested()) {
          const int loc = nextLocal.fetch_add(1, std::memory_order_relaxed);
          if (loc >= batchCount) {
            break;
          }
          const int g = batchBase + loc;
          Rng rng(a.seed + static_cast<uint64_t>(g) * GAME_SEED_STRIDE);
          Board20 b = Board20::empty();
          int cp = rng.sampleOpeningPiece(rngMode);
          int np = rng.sampleNextPiece(rngMode, cp);
          int bkt = K - 1;
          int ov = 0;
          if (das::detail::runStationaryPrefixWarmupRt20(b, cp, np, bkt, rng, statTb, &statNn,
                                                         tables, statDisc, transProb, pcfg, wscr,
                                                         ov)) {
            const int entryL = a.startLine + ov;
            if (entryL < a.terminalLines) {
              EgSlot s{};
              s.board = b;
              s.curFits = das::encodeBoardKey(b.rows(), s.curBk);
              s.rng = rng;
              s.curP = cp;
              s.nextP = np;
              s.bucket = bkt;
              s.lines = entryL;
              s.steps = 0;
              s.reached220 = (entryL >= 220);
              s.toppedOut = false;
              s.alive = true;
              s.valid = true;
              slots[static_cast<size_t>(loc)] = s;
            }
          }
        }
      });
    }
    if (stopRequested()) {
      break;
    }

    // Stage this mega-batch into a local visit counter so an interruption during Phase 2 discards
    // the incomplete mega-batch without biasing line distributions or top-out counts.
    das::ShardedVisitCounter20 batchCounter;
    std::atomic<uint64_t> bMoves{0}, bFits{0}, bInTb{0}, bm200{0}, bm210{0}, bm220{0};
    const bool singleBatchRun = (batchBase == 0 && batchCount == a.numGames);

    constexpr int BAND_WIDTH = 2;
    const int activeFhMin = std::max({fhMin, a.fhMinLine, a.startLine});
    int prefetchedHi = activeFhMin - 1;
    int prevEvictStart = activeFhMin;
    bool batchInterrupted = false;

    for (int bandStart = a.startLine; bandStart < a.terminalLines; bandStart += BAND_WIDTH) {
      if (stopRequested()) {
        batchInterrupted = true;
        break;
      }
      const int bandEnd = std::min(a.terminalLines, bandStart + BAND_WIDTH);
      // 1-ply lookahead touches at most +3 lines ahead of the active band (bandEnd-1 + 4 =
      // bandEnd+3).
      const int wantHi = std::min(fhMax, bandEnd + 3);
      if (wantHi >= activeFhMin && wantHi > prefetchedHi && (bandEnd + 2 >= activeFhMin)) {
        const int prefLo = std::max(activeFhMin, prefetchedHi + 1);
        fhTb.adviseLineRangeWillNeed(prefLo, wantHi);
        prefetchedHi = wantHi;
      }

      std::atomic<int> nextLocal{0};
      std::atomic<bool> anyAliveAfterBand{false};
      pool.run([&](int tid) {
        StatStepScratch &sc = workerSc[static_cast<size_t>(tid)];
        const size_t shardStart =
            static_cast<size_t>(tid * 7) & (das::ShardedVisitCounter20::NUM_SHARDS - 1);
        auto flushBatch = [&]() {
          if (!sc.batchKeys.empty()) {
            batchCounter.addBatch(sc.batchKeys, sc.byShard, 0U, nullptr, shardStart);
            sc.batchKeys.clear();
          }
        };

        uint64_t lMoves = 0, lFits = 0, lInTb = 0;
        uint64_t lm200 = 0, lm210 = 0, lm220 = 0;
        bool localAlive = false;

        while (!stopRequested()) {
          const int loc = nextLocal.fetch_add(1, std::memory_order_relaxed);
          if (loc >= batchCount) {
            break;
          }
          EgSlot s = slots[static_cast<size_t>(loc)];
          if (!s.alive) {
            continue;
          }
          if (s.lines >= bandEnd) {
            localAlive = true;
            continue;
          }
          while (s.alive
                 && s.lines < bandEnd
                 && s.steps < MAX_MOVES_PER_GAME
                 && s.lines < a.terminalLines) {
            const bool useFh = (s.lines >= a.fhMinLine) && fhTb.hasLineCount(s.lines);
            const StepOutcome st =
                useFh ? stepFh1PlyRt(s.board, s.lines, s.curP, s.nextP, s.bucket, s.rng, fhTb, fhNn,
                                     tables, transProb, emptyByOff, theoMaxByOff, statEmptyVal,
                                     a.fhMargin, a.epsilon, a.exploreTopK, sc)
                      : stepStationary1PlyRt(s.board, s.curP, s.nextP, s.bucket, /*zeroRt=*/false,
                                             s.rng, statTb, statNn, tables, statDisc, transProb,
                                             a.statMargin, a.epsilon, a.exploreTopK, sc);
            if (!st.alive) {
              s.alive = false;
              s.toppedOut = true;
              break;
            }
            if (s.curFits) {
              ++lFits;
              sc.batchKeys.push_back(s.curBk);
              if (sc.batchKeys.size() >= COLLECT_BATCH_SIZE) {
                flushBatch();
              }
            }
            ++lMoves;
            if (st.chosenInTb) {
              ++lInTb;
            }
            if (s.lines >= 200 && s.lines <= 209) {
              ++lm200;
            } else if (s.lines >= 210 && s.lines <= 219) {
              ++lm210;
            } else if (s.lines >= 220 && s.lines <= 229) {
              ++lm220;
            }
            s.board = Board20::fromRows(st.afterRows.data());
            s.curBk = st.afterKey;
            s.curFits = st.afterFits;
            s.lines += static_cast<int>(st.lc);
            s.bucket = st.nextBucket;
            if (!s.reached220 && s.lines >= 220) {
              s.reached220 = true;
            }
            s.curP = s.nextP;
            s.nextP = s.rng.sampleNextPiece(rngMode, s.curP);
            ++s.steps;
            if (s.lines >= a.terminalLines) {
              s.alive = false;
              break;
            }
          }
          if (s.steps >= MAX_MOVES_PER_GAME) {
            s.alive = false;
          }
          if (s.alive && s.lines >= bandEnd) {
            localAlive = true;
          }
          slots[static_cast<size_t>(loc)] = s;
        }
        bMoves.fetch_add(lMoves, std::memory_order_relaxed);
        bFits.fetch_add(lFits, std::memory_order_relaxed);
        bInTb.fetch_add(lInTb, std::memory_order_relaxed);
        bm200.fetch_add(lm200, std::memory_order_relaxed);
        bm210.fetch_add(lm210, std::memory_order_relaxed);
        bm220.fetch_add(lm220, std::memory_order_relaxed);
        if (localAlive) {
          anyAliveAfterBand.store(true, std::memory_order_relaxed);
        }
      });

      if (bandEnd > prevEvictStart && prevEvictStart <= fhMax) {
        fhTb.adviseSlicesDontNeedBefore(prevEvictStart, std::min(fhMax + 1, bandEnd));
        prevEvictStart = std::min(fhMax + 1, bandEnd);
      }
      if (stopRequested()) {
        batchInterrupted = true;
        break;
      }
      if (singleBatchRun && ((bandEnd - a.startLine) % 6 == 0 || bandEnd == a.terminalLines)) {
        const double el = std::chrono::duration<double>(Clock::now() - t0).count();
        const uint64_t mvNow = bMoves.load(std::memory_order_relaxed);
        printf("  [collect-eg] band L<%d (%d games) moves=%.2fM (%.0f mv/s) el=%.1fs\n", bandEnd,
               batchCount, mvNow / 1e6, mvNow / std::max(el, 1e-6), el);
        fflush(stdout);
      }
      if (!anyAliveAfterBand.load(std::memory_order_relaxed)) {
        break;
      }
    }
    if (prevEvictStart <= fhMax) {
      fhTb.adviseSlicesDontNeedBefore(prevEvictStart, fhMax + 1);
    }

    if (batchInterrupted) {
      for (auto &sc : workerSc) {
        sc.batchKeys.clear();
      }
      break;
    }

    // Flush any remaining worker keys into batchCounter, then commit this completed mega-batch.
    for (int tid = 0; tid < poolThreads; ++tid) {
      StatStepScratch &sc = workerSc[static_cast<size_t>(tid)];
      if (!sc.batchKeys.empty()) {
        const size_t shardStart =
            static_cast<size_t>(tid * 7) & (das::ShardedVisitCounter20::NUM_SHARDS - 1);
        batchCounter.addBatch(sc.batchKeys, sc.byShard, 0U, nullptr, shardStart);
        sc.batchKeys.clear();
      }
    }
    if (singleBatchRun) {
      // Single mega-batch: avoid merging into a second counter by moving directly below.
      totalMoves += bMoves.load();
      fitsKeyMoves += bFits.load();
      inTbMoves += bInTb.load();
      m200 += bm200.load();
      m210 += bm210.load();
      m220 += bm220.load();
    } else {
      auto bEntries = batchCounter.drainAndRelease();
      std::vector<BoardKey> replay;
      replay.reserve(COLLECT_BATCH_SIZE);
      das::ShardedVisitCounter20::ShardBuckets byShard;
      for (const auto &kv : bEntries) {
        for (uint32_t c = 0; c < kv.second; ++c) {
          replay.push_back(kv.first);
          if (replay.size() >= COLLECT_BATCH_SIZE) {
            counter.addBatch(replay, byShard, 0U, nullptr, 0U);
            replay.clear();
          }
        }
      }
      if (!replay.empty()) {
        counter.addBatch(replay, byShard, 0U, nullptr, 0U);
      }
      totalMoves += bMoves.load();
      fitsKeyMoves += bFits.load();
      inTbMoves += bInTb.load();
      m200 += bm200.load();
      m210 += bm210.load();
      m220 += bm220.load();
    }

    uint64_t bValid = 0, bR220 = 0, bS230 = 0, bTop = 0;
    for (const auto &s : slots) {
      if (!s.valid) {
        continue;
      }
      ++bValid;
      if (s.reached220) {
        ++bR220;
        if (s.lines >= a.terminalLines) {
          ++bS230;
        }
      }
      if (s.toppedOut) {
        ++bTop;
      }
    }
    validGames += bValid;
    reach220 += bR220;
    surv230 += bS230;
    topOuts += bTop;

    if (singleBatchRun) {
      // Drain batchCounter directly on the fast 1-batch path after freeing TBs.
      fhTb.adviseLineRangeDontNeed(fhMin, fhMax);
      fhTb.clear();
      statTb.clear();
      if (validGames == 0ULL) {
        fprintf(stderr, "Error: no valid Endgame games completed.\n");
        return 1;
      }
      const auto tDrain = Clock::now();
      auto entries = batchCounter.drainAndRelease();
      const double drainSec = std::chrono::duration<double>(Clock::now() - tDrain).count();

      CensusHeaderV2 hdr{};
      std::memcpy(hdr.magic, CENSUS_MAGIC, 8);
      hdr.level = static_cast<uint32_t>(level);
      hdr.rtFrames = static_cast<uint32_t>(rtFrames);
      hdr.numDasBuckets = static_cast<uint32_t>(K);
      hdr.regime = REGIME_ENDGAME_FH;
      hdr.startLine = static_cast<uint32_t>(a.startLine);
      hdr.maxLines = static_cast<uint32_t>(a.terminalLines);
      hdr.numGames = static_cast<uint32_t>(validGames);
      hdr.reserved0 = 0U;
      hdr.seed = a.seed;
      hdr.epsilon = a.epsilon;
      hdr.margin = a.fhMargin;
      hdr.totalMoves = totalMoves;
      hdr.fitsKeyMoves = fitsKeyMoves;
      hdr.uniqueBoards = entries.size();
      hdr.topOuts = topOuts;

      if (!writeChunkAtomic(a.outPath, hdr, entries)) {
        return 1;
      }
      const double totalSec = std::chrono::duration<double>(Clock::now() - t0).count();
      const double mv = static_cast<double>(std::max<uint64_t>(1, hdr.totalMoves));
      printf("DONE collect-eg -> %s\n", a.outPath.c_str());
      printf("  validGames=%u (topOut=%llu, %.2f%%) | moves=%llu (L200-209=%llu L210-219=%llu "
             "L220-229=%llu) | fitsKey=%.3f%% | uniques=%llu\n",
             hdr.numGames, static_cast<unsigned long long>(hdr.topOuts),
             100.0 * hdr.topOuts / std::max<uint32_t>(1, hdr.numGames),
             static_cast<unsigned long long>(hdr.totalMoves), static_cast<unsigned long long>(m200),
             static_cast<unsigned long long>(m210), static_cast<unsigned long long>(m220),
             100.0 * hdr.fitsKeyMoves / mv, static_cast<unsigned long long>(hdr.uniqueBoards));
      printf("  chosen inTb=%.2f%% | r220=%.1f%% surv220->230=%.1f%% | wall=%.1fs (drain=%.1fs, "
             "%.0f mv/s)\n",
             100.0 * inTbMoves / mv, 100.0 * reach220 / std::max<uint64_t>(1, hdr.numGames),
             100.0 * surv230 / std::max<uint64_t>(1, reach220), totalSec, drainSec,
             hdr.totalMoves / std::max(totalSec, 1e-6));
      return stopRequested() ? stopExitCode() : 0;
    }

    const int doneAttempts = batchBase + batchCount;
    const double el = std::chrono::duration<double>(Clock::now() - t0).count();
    const double eta = (doneAttempts > 0) ? el * (a.numGames - doneAttempts) / doneAttempts : 0.0;
    printf("  [collect-eg] %d/%d (valid=%llu) moves=%.2fM (%.0f mv/s) r220=%.1f%% surv220=%.1f%% "
           "el=%.1fs ETA=%.1fs\n",
           doneAttempts, a.numGames, static_cast<unsigned long long>(validGames), totalMoves / 1e6,
           totalMoves / std::max(el, 1e-6), 100.0 * reach220 / std::max<uint64_t>(1, validGames),
           100.0 * surv230 / std::max<uint64_t>(1, reach220), el, eta);
    fflush(stdout);
  }

  fhTb.adviseLineRangeDontNeed(fhMin, fhMax);
  fhTb.clear();
  statTb.clear();

  if (stopRequested() && validGames == 0ULL) {
    fprintf(stderr, "Interrupted before completing any mega-batch; no chunk written.\n");
    return stopExitCode();
  }
  if (validGames == 0ULL) {
    fprintf(stderr, "Error: no valid Endgame games completed.\n");
    return 1;
  }

  const auto tDrain = Clock::now();
  auto entries = counter.drainAndRelease();
  const double drainSec = std::chrono::duration<double>(Clock::now() - tDrain).count();

  CensusHeaderV2 hdr{};
  std::memcpy(hdr.magic, CENSUS_MAGIC, 8);
  hdr.level = static_cast<uint32_t>(level);
  hdr.rtFrames = static_cast<uint32_t>(rtFrames);
  hdr.numDasBuckets = static_cast<uint32_t>(K);
  hdr.regime = REGIME_ENDGAME_FH;
  hdr.startLine = static_cast<uint32_t>(a.startLine);
  hdr.maxLines = static_cast<uint32_t>(a.terminalLines);
  hdr.numGames = static_cast<uint32_t>(validGames);
  hdr.reserved0 = 0U;
  hdr.seed = a.seed;
  hdr.epsilon = a.epsilon;
  hdr.margin = a.fhMargin;
  hdr.totalMoves = totalMoves;
  hdr.fitsKeyMoves = fitsKeyMoves;
  hdr.uniqueBoards = entries.size();
  hdr.topOuts = topOuts;

  if (!writeChunkAtomic(a.outPath, hdr, entries)) {
    return 1;
  }

  const double totalSec = std::chrono::duration<double>(Clock::now() - t0).count();
  const double mv = static_cast<double>(std::max<uint64_t>(1, hdr.totalMoves));
  printf("DONE collect-eg -> %s\n", a.outPath.c_str());
  printf("  validGames=%u (topOut=%llu, %.2f%%) | moves=%llu (L200-209=%llu L210-219=%llu "
         "L220-229=%llu) | fitsKey=%.3f%% | uniques=%llu\n",
         hdr.numGames, static_cast<unsigned long long>(hdr.topOuts),
         100.0 * hdr.topOuts / std::max<uint32_t>(1, hdr.numGames),
         static_cast<unsigned long long>(hdr.totalMoves), static_cast<unsigned long long>(m200),
         static_cast<unsigned long long>(m210), static_cast<unsigned long long>(m220),
         100.0 * hdr.fitsKeyMoves / mv, static_cast<unsigned long long>(hdr.uniqueBoards));
  printf("  chosen inTb=%.2f%% | r220=%.1f%% surv220->230=%.1f%% | wall=%.1fs (drain=%.1fs, %.0f "
         "mv/s)\n",
         100.0 * inTbMoves / mv, 100.0 * reach220 / std::max<uint64_t>(1, hdr.numGames),
         100.0 * surv230 / std::max<uint64_t>(1, reach220), totalSec, drainSec,
         hdr.totalMoves / std::max(totalSec, 1e-6));
  return stopRequested() ? stopExitCode() : 0;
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
  uint32_t l19Chunks = 0;
  uint32_t egChunks = 0;
  uint32_t halfAL19 = 0;
  uint32_t halfBL19 = 0;
  uint32_t halfAEg = 0;
  uint32_t halfBEg = 0;
  double epsWeightedSum = 0.0;
};

int partitionChunksToBuckets(const std::vector<std::string> &chunkPaths, uint32_t expectedLevel,
                             uint32_t expectedRt, uint32_t expectedK,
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

  std::vector<CensusRecord> readBuf(65536);
  std::unordered_set<uint64_t> seenRegimeSeeds;
  uint32_t l19Seen = 0;
  uint32_t egSeen = 0;

  for (size_t ci = 0; ci < chunkPaths.size(); ++ci) {
    if (stopRequested()) {
      return stopExitCode();
    }
    std::error_code ec;
    const uint64_t fSize = std::filesystem::file_size(chunkPaths[ci], ec);
    if (ec || fSize < sizeof(CensusHeaderV2)) {
      fprintf(stderr, "Error: cannot stat or too small chunk %s\n", chunkPaths[ci].c_str());
      return 1;
    }
    std::ifstream in(chunkPaths[ci], std::ios::binary);
    if (!in) {
      fprintf(stderr, "Error: cannot open chunk %s\n", chunkPaths[ci].c_str());
      return 1;
    }
    CensusHeaderV2 hdr{};
    in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!in || std::memcmp(hdr.magic, CENSUS_MAGIC, 8) != 0) {
      fprintf(stderr, "Error: invalid SRCEN002 header in %s\n", chunkPaths[ci].c_str());
      return 1;
    }
    const uint64_t payloadBytes = fSize - sizeof(CensusHeaderV2);
    if (payloadBytes % sizeof(CensusRecord) != 0
        || payloadBytes / sizeof(CensusRecord) != hdr.uniqueBoards) {
      fprintf(stderr, "Error: chunk %s payload size mismatch (%llu bytes vs %llu records)\n",
              chunkPaths[ci].c_str(), static_cast<unsigned long long>(payloadBytes),
              static_cast<unsigned long long>(hdr.uniqueBoards));
      return 1;
    }
    if (hdr.level != expectedLevel
        || hdr.rtFrames != expectedRt
        || hdr.numDasBuckets != expectedK) {
      fprintf(stderr, "Error: chunk %s regime (L%u rt=%u K=%u) mismatches TB (L%u rt=%u K=%u)\n",
              chunkPaths[ci].c_str(), hdr.level, hdr.rtFrames, hdr.numDasBuckets, expectedLevel,
              expectedRt, expectedK);
      return 1;
    }
    if (hdr.regime != REGIME_STATIONARY_L19 && hdr.regime != REGIME_ENDGAME_FH) {
      fprintf(stderr, "Error: unknown regime=%u in chunk %s\n", hdr.regime, chunkPaths[ci].c_str());
      return 1;
    }

    const uint64_t seedKey =
        das::detail::splitmix64Mix(hdr.seed ^ (static_cast<uint64_t>(hdr.regime) << 56));
    if (!seenRegimeSeeds.insert(seedKey).second) {
      fprintf(stderr, "Warning: duplicate (regime=%u, seed=%llu) in chunk %s\n", hdr.regime,
              static_cast<unsigned long long>(hdr.seed), chunkPaths[ci].c_str());
    }

    uint32_t half = 0U;
    if (hdr.regime == REGIME_STATIONARY_L19) {
      half = (l19Seen++ & 1U);
      ++sum.l19Chunks;
      if (half == 0U)
        ++sum.halfAL19;
      else
        ++sum.halfBL19;
    } else {
      half = (egSeen++ & 1U);
      ++sum.egChunks;
      if (half == 0U)
        ++sum.halfAEg;
      else
        ++sum.halfBEg;
    }

    sum.totalGames += hdr.numGames;
    sum.totalMoves += hdr.totalMoves;
    sum.totalFitsKeyMoves += hdr.fitsKeyMoves;
    sum.totalTopOuts += hdr.topOuts;
    sum.epsWeightedSum += hdr.epsilon * static_cast<double>(hdr.numGames);

    uint64_t rem = hdr.uniqueBoards;
    while (rem > 0) {
      if (stopRequested()) {
        return stopExitCode();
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
        if (!das::isValidBoardKey(k) || readBuf[j].visits == 0U) {
          fprintf(stderr, "Error: corrupt record (invalid BoardKey or visits==0) in %s\n",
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

void appendTbAuditSection(std::ostringstream &rep, const std::string &title,
                          const std::string &path, const std::vector<uint32_t> &tbVisits,
                          const std::vector<uint8_t> &tbMeta) {
  uint64_t v0 = 0, v1 = 0, v2 = 0, v5 = 0, v10 = 0;
  uint64_t h0Tot = 0, h0Dead = 0, h1Tot = 0, h1Dead = 0, h2pTot = 0, h2pDead = 0;
  uint64_t htLe8 = 0, htLe8Dead = 0, ht911 = 0, ht911Dead = 0, htGe12 = 0, htGe12Dead = 0;
  const size_t n = tbVisits.size();
  for (size_t i = 0; i < n; ++i) {
    const uint32_t v = tbVisits[i];
    const uint8_t m = tbMeta[i];
    const int h = m & 0x0F;
    const int hBkt = (m >> 4) & 0x03;
    if (v == 0)
      ++v0;
    else if (v == 1)
      ++v1;
    if (v >= 2)
      ++v2;
    if (v >= 5)
      ++v5;
    if (v >= 10)
      ++v10;

    if (h == 0) {
      ++h0Tot;
      if (v == 0)
        ++h0Dead;
    } else if (h == 1) {
      ++h1Tot;
      if (v == 0)
        ++h1Dead;
    } else {
      ++h2pTot;
      if (v == 0)
        ++h2pDead;
    }

    if (hBkt == 0) {
      ++htLe8;
      if (v == 0)
        ++htLe8Dead;
    } else if (hBkt == 1) {
      ++ht911;
      if (v == 0)
        ++ht911Dead;
    } else {
      ++htGe12;
      if (v == 0)
        ++htGe12Dead;
    }
  }
  const double tbN = static_cast<double>(std::max<size_t>(1, n));
  rep << "\n=== " << title << " (" << n << " boards: " << path << ") ===\n";
  char line[512];
  snprintf(line, sizeof(line),
           "  visits==0 (dead): %.2f%% (%llu) | ==1: %.2f%% | >=2: %.2f%% | >=5: %.2f%% | >=10: "
           "%.2f%%\n"
           "  dead by holes: h0=%.2f%% (of %llu) | h1=%.2f%% (of %llu) | h2+=%.2f%% (of %llu)\n"
           "  dead by height: H<=8=%.2f%% (of %llu) | H9-11=%.2f%% (of %llu) | H>=12=%.2f%% (of "
           "%llu)\n",
           100.0 * v0 / tbN, static_cast<unsigned long long>(v0), 100.0 * v1 / tbN,
           100.0 * v2 / tbN, 100.0 * v5 / tbN, 100.0 * v10 / tbN,
           100.0 * h0Dead / std::max<uint64_t>(1, h0Tot), static_cast<unsigned long long>(h0Tot),
           100.0 * h1Dead / std::max<uint64_t>(1, h1Tot), static_cast<unsigned long long>(h1Tot),
           100.0 * h2pDead / std::max<uint64_t>(1, h2pTot), static_cast<unsigned long long>(h2pTot),
           100.0 * htLe8Dead / std::max<uint64_t>(1, htLe8), static_cast<unsigned long long>(htLe8),
           100.0 * ht911Dead / std::max<uint64_t>(1, ht911), static_cast<unsigned long long>(ht911),
           100.0 * htGe12Dead / std::max<uint64_t>(1, htGe12),
           static_cast<unsigned long long>(htGe12));
  rep << line;
}

// Accumulates exact RT live gameplay coverage across all candidate core cutoffs (cache-line
// aligned so per-thread accumulators never false-share).
struct alignas(128) RtCovAcc {
  static constexpr size_t MAX_C = FlatRingIndex::MAX_CUTS;
  size_t nC = 0;
  uint64_t moves = 0;
  uint64_t ply2Moves = 0;
  uint64_t refStateHit = 0;
  uint64_t refChosenHit = 0;
  uint64_t refAnyP1 = 0;
  uint64_t refP12Next = 0;
  uint64_t refP12All7 = 0;
  uint64_t refP12GroundedSum7 = 0;

  std::array<uint64_t, MAX_C> stateAll{}, chosenAll{}, anyP1All{};
  std::array<uint64_t, MAX_C> p12NextAll{}, p12All7All{}, p12Sum7All{};

  std::array<uint64_t, MAX_C> stateClean{}, chosenClean{}, anyP1Clean{};
  std::array<uint64_t, MAX_C> p12NextClean{}, p12All7Clean{}, p12Sum7Clean{};

  std::array<uint64_t, MAX_C> stateH01{}, chosenH01{}, anyP1H01{};
  std::array<uint64_t, MAX_C> p12NextH01{}, p12All7H01{}, p12Sum7H01{};

  explicit RtCovAcc(size_t n = 0) : nC(n) {}

  void mergeFrom(const RtCovAcc &o) {
    moves += o.moves;
    ply2Moves += o.ply2Moves;
    refStateHit += o.refStateHit;
    refChosenHit += o.refChosenHit;
    refAnyP1 += o.refAnyP1;
    refP12Next += o.refP12Next;
    refP12All7 += o.refP12All7;
    refP12GroundedSum7 += o.refP12GroundedSum7;
    for (size_t i = 0; i < nC; ++i) {
      stateAll[i] += o.stateAll[i];
      chosenAll[i] += o.chosenAll[i];
      anyP1All[i] += o.anyP1All[i];
      p12NextAll[i] += o.p12NextAll[i];
      p12All7All[i] += o.p12All7All[i];
      p12Sum7All[i] += o.p12Sum7All[i];

      stateClean[i] += o.stateClean[i];
      chosenClean[i] += o.chosenClean[i];
      anyP1Clean[i] += o.anyP1Clean[i];
      p12NextClean[i] += o.p12NextClean[i];
      p12All7Clean[i] += o.p12All7Clean[i];
      p12Sum7Clean[i] += o.p12Sum7Clean[i];

      stateH01[i] += o.stateH01[i];
      chosenH01[i] += o.chosenH01[i];
      anyP1H01[i] += o.anyP1H01[i];
      p12NextH01[i] += o.p12NextH01[i];
      p12All7H01[i] += o.p12All7H01[i];
      p12Sum7H01[i] += o.p12Sum7H01[i];
    }
  }
};

// Measures exact RT coverage (state, chosen, ply-1, and full 7-piece ply-1+2 grounding) on a
// single live gameplay turn by reusing the already-computed ply-1 cell geometry in `cells`.
template <typename RefContainsFn>
void recordRtTurnCoverage(BoardKey curBk, bool curFits, BoardKey chosenBk, bool chosenFits,
                          int chosenLc, int curLines, int terminalLines, int nextP, int K,
                          const das::detail::RtCellGeom cells[DAS_MAX_LOCK_MOVES], int nCells,
                          const DasRtMoveTables &tables, const FlatRingIndex &ringIdx,
                          const SurfHolesBloom &refBloom, size_t nC, bool doPly2,
                          RefContainsFn &&refContains, DasMoveList &pl2, RtCovAcc &acc,
                          RtCovAcc *optBandAcc = nullptr) {
  if (nCells <= 0 || nCells > DAS_MAX_LOCK_MOVES) {
    return;
  }

  const BucketTriple stB =
      curFits ? ringIdx.find(curBk)
              : BucketTriple{FlatRingIndex::MISS, FlatRingIndex::MISS, FlatRingIndex::MISS};
  const bool chosenTerminal = (terminalLines > 0 && (curLines + chosenLc) >= terminalLines);
  const BucketTriple chB =
      chosenTerminal
          ? BucketTriple{0U, 0U, 0U}
          : (chosenFits
                 ? ringIdx.find(chosenBk)
                 : BucketTriple{FlatRingIndex::MISS, FlatRingIndex::MISS, FlatRingIndex::MISS});

  uint8_t minP1All = FlatRingIndex::MISS;
  uint8_t minP1Clean = FlatRingIndex::MISS;
  uint8_t minP1H01 = FlatRingIndex::MISS;
  bool refAnyP1 = false;

  for (int i = 0; i < nCells; ++i) {
    const auto &u = cells[i];
    if (terminalLines > 0 && (curLines + static_cast<int>(u.lc)) >= terminalLines) {
      minP1All = 0U;
      minP1Clean = 0U;
      minP1H01 = 0U;
      refAnyP1 = true;
      continue;
    }
    if (!u.fitsKey) {
      continue;
    }
    const BucketTriple r = ringIdx.find(u.afterKey);
    if (r.allB < minP1All)
      minP1All = r.allB;
    if (r.cleanB < minP1Clean)
      minP1Clean = r.cleanB;
    if (r.h01B < minP1H01)
      minP1H01 = r.h01B;
    if (!refAnyP1
        && refBloom.mightContainSurfHoles(u.afterKey.lo)
        && refContains(u.afterKey, curLines + static_cast<int>(u.lc))) {
      refAnyP1 = true;
    }
  }

  const bool refSt =
      curFits && refBloom.mightContainSurfHoles(curBk.lo) && refContains(curBk, curLines);
  const bool refCh = chosenTerminal
                     || (chosenFits
                         && refBloom.mightContainSurfHoles(chosenBk.lo)
                         && refContains(chosenBk, curLines + chosenLc));
  auto addPly1 = [&](RtCovAcc &dst) {
    ++dst.moves;
    if (refSt)
      ++dst.refStateHit;
    if (refCh)
      ++dst.refChosenHit;
    if (refAnyP1)
      ++dst.refAnyP1;
    for (size_t ci = 0; ci < nC; ++ci) {
      if (stB.allB <= ci)
        ++dst.stateAll[ci];
      if (chB.allB <= ci)
        ++dst.chosenAll[ci];
      if (minP1All <= ci)
        ++dst.anyP1All[ci];

      if (stB.cleanB <= ci)
        ++dst.stateClean[ci];
      if (chB.cleanB <= ci)
        ++dst.chosenClean[ci];
      if (minP1Clean <= ci)
        ++dst.anyP1Clean[ci];

      if (stB.h01B <= ci)
        ++dst.stateH01[ci];
      if (chB.h01B <= ci)
        ++dst.chosenH01[ci];
      if (minP1H01 <= ci)
        ++dst.anyP1H01[ci];
    }
  };
  addPly1(acc);
  if (optBandAcc != nullptr) {
    addPly1(*optBandAcc);
  }

  if (!doPly2) {
    return;
  }

  uint8_t minP12All[NUM_PIECES];
  uint8_t minP12Clean[NUM_PIECES];
  uint8_t minP12H01[NUM_PIECES];
  bool refGrounded[NUM_PIECES];
  uint8_t doneMask = 0U;
  for (int n = 0; n < NUM_PIECES; ++n) {
    minP12All[n] = minP1All;
    minP12Clean[n] = minP1Clean;
    minP12H01[n] = minP1H01;
    refGrounded[n] = refAnyP1;
    if (minP1All == 0U && minP1Clean == 0U && minP1H01 == 0U && refAnyP1) {
      doneMask |= static_cast<uint8_t>(1U << n);
    }
  }

  uint16_t rows2[das::BOARD_ROWS];
  if (doneMask != 0x7FU) {
    // Visit clean (0-hole), then 1-hole, then higher-hole ply-1 cells first so doneMask == 0x7F
    // short-circuits in 1-2 cells on normal turns.
    int cellOrder[DAS_MAX_LOCK_MOVES];
    int orderCount = 0;
    for (int tier = 0; tier < 3; ++tier) {
      for (int i = 0; i < nCells; ++i) {
        const auto &u = cells[i];
        if (terminalLines > 0 && (curLines + static_cast<int>(u.lc)) >= terminalLines) {
          continue;
        }
        const int h = u.fitsKey ? das::boardKeyNumHoles(u.afterKey) : 10;
        const int t = (h == 0) ? 0 : ((h == 1) ? 1 : 2);
        if (t == tier) {
          cellOrder[orderCount++] = i;
        }
      }
    }

    for (int oi = 0; oi < orderCount && doneMask != 0x7FU; ++oi) {
      const auto &u = cells[cellOrder[oi]];
      const Board20 b1 = Board20::fromRows(u.afterRows);
      das::detail::BoardSurfHoles20 baseSurf{};
      const bool haveBase = u.fitsKey;
      if (haveBase) {
        baseSurf.init(u.afterKey);
      }
      const int lines1 = curLines + static_cast<int>(u.lc);

      for (int n = 0; n < NUM_PIECES; ++n) {
        if (((doneMask >> n) & 1U) != 0U) {
          continue;
        }
        // Check highest DAS bucket first; skip lower buckets if n already reaches bucket 0 + ref.
        for (int kb = K - 1; kb >= 0; --kb) {
          if (((u.bucketMask >> kb) & 1U) == 0U) {
            continue;
          }
          const int repDas = das::dasBucketRepresentativeCharge(kb, K);
          tables.searchMoves(b1, n, DasStartState::spawn(n, repDas), pl2);
          for (int j = 0; j < pl2.count; ++j) {
            const das::DasLockMove &p2 = pl2.data[j];
            bool bloomVerified = false;
            bool skipRing = false;
            bool skipRef = refGrounded[n];
            if (haveBase) {
              uint64_t sh54 = 0;
              const das::detail::SurfHolesLc0Status st =
                  das::detail::computeSurfHolesLc0(b1, baseSurf, n, p2.rot, p2.x, p2.y, sh54);
              if (st == das::detail::SurfHolesLc0Status::OverflowHoles) {
                continue;
              }
              if (st == das::detail::SurfHolesLc0Status::FastLc0) {
                const int newHoles = static_cast<int>((sh54 >> 50) & 0xFULL);
                const bool ringUseful = (minP12All[n] > 0U)
                                        || (minP12H01[n] > 0U && newHoles <= 1)
                                        || (minP12Clean[n] > 0U && newHoles == 0);
                const bool ringMight = ringUseful && ringIdx.mightContainSurfHoles(sh54);
                const bool refMight = !refGrounded[n] && refBloom.mightContainSurfHoles(sh54);
                if (!ringMight && !refMight) {
                  continue;
                }
                bloomVerified = ringMight;
                skipRing = !ringMight;
                skipRef = !refMight;
              }
            }
            const uint8_t lc2 = das::applyPlacement20(b1, n, p2.rot, p2.x, p2.y, rows2);
            const int lines2 = lines1 + static_cast<int>(lc2);
            if (terminalLines > 0 && lines2 >= terminalLines) {
              minP12All[n] = 0U;
              minP12Clean[n] = 0U;
              minP12H01[n] = 0U;
              refGrounded[n] = true;
              doneMask |= static_cast<uint8_t>(1U << n);
              break;
            }
            BoardKey k2{};
            if (!das::encodeBoardKey(rows2, k2)) {
              continue;
            }
            if (!skipRef
                && !refGrounded[n]
                && refBloom.mightContainSurfHoles(k2.lo)
                && refContains(k2, lines2)) {
              refGrounded[n] = true;
            }
            if (!skipRing) {
              const BucketTriple r2 = bloomVerified ? ringIdx.findUnfiltered(k2) : ringIdx.find(k2);
              if (r2.allB < minP12All[n])
                minP12All[n] = r2.allB;
              if (r2.cleanB < minP12Clean[n])
                minP12Clean[n] = r2.cleanB;
              if (r2.h01B < minP12H01[n])
                minP12H01[n] = r2.h01B;
            }
            if (minP12All[n] == 0U
                && minP12Clean[n] == 0U
                && minP12H01[n] == 0U
                && refGrounded[n]) {
              doneMask |= static_cast<uint8_t>(1U << n);
              break;
            }
          }
          if (((doneMask >> n) & 1U) != 0U) {
            break;
          }
        }
      }
    }
  }

  uint8_t maxAll7 = 0U, maxClean7 = 0U, maxH017 = 0U;
  int refCnt = 0;
  for (int n = 0; n < NUM_PIECES; ++n) {
    if (minP12All[n] > maxAll7)
      maxAll7 = minP12All[n];
    if (minP12Clean[n] > maxClean7)
      maxClean7 = minP12Clean[n];
    if (minP12H01[n] > maxH017)
      maxH017 = minP12H01[n];
    if (refGrounded[n])
      ++refCnt;
  }

  auto addPly2 = [&](RtCovAcc &dst) {
    ++dst.ply2Moves;
    if (refGrounded[nextP])
      ++dst.refP12Next;
    if (refCnt == NUM_PIECES)
      ++dst.refP12All7;
    dst.refP12GroundedSum7 += static_cast<uint64_t>(refCnt);

    for (size_t ci = 0; ci < nC; ++ci) {
      if (minP12All[nextP] <= ci)
        ++dst.p12NextAll[ci];
      if (maxAll7 <= ci)
        ++dst.p12All7All[ci];
      if (minP12Clean[nextP] <= ci)
        ++dst.p12NextClean[ci];
      if (maxClean7 <= ci)
        ++dst.p12All7Clean[ci];
      if (minP12H01[nextP] <= ci)
        ++dst.p12NextH01[ci];
      if (maxH017 <= ci)
        ++dst.p12All7H01[ci];

      uint64_t cAll = 0, cClean = 0, cH01 = 0;
      for (int n = 0; n < NUM_PIECES; ++n) {
        if (minP12All[n] <= ci)
          ++cAll;
        if (minP12Clean[n] <= ci)
          ++cClean;
        if (minP12H01[n] <= ci)
          ++cH01;
      }
      dst.p12Sum7All[ci] += cAll;
      dst.p12Sum7Clean[ci] += cClean;
      dst.p12Sum7H01[ci] += cH01;
    }
  };
  addPly2(acc);
  if (optBandAcc != nullptr) {
    addPly2(*optBandAcc);
  }
}

void printRtCoverageTable(std::ostringstream &rep, const std::string &title,
                          const std::string &refLabel, const RtCovAcc &tot,
                          const std::vector<size_t> &evalCuts, double evalSec) {
  const double dm = static_cast<double>(std::max<uint64_t>(1, tot.moves));
  const bool hasP2 = (tot.ply2Moves > 0);
  const double dm2 = static_cast<double>(std::max<uint64_t>(1, tot.ply2Moves));
  const double dm2x7 = dm2 * static_cast<double>(NUM_PIECES);

  char line[512];
  rep
      << "\n=== "
      << title
      << " ("
      << tot.moves
      << " moves; ply1+2 on "
      << tot.ply2Moves
      << " moves; ";
  snprintf(line, sizeof(line), "%.1fs) ===\n", evalSec);
  rep << line;
  if (hasP2) {
    snprintf(line, sizeof(line),
             "  Reference %s: StateHit=%.2f%% | Chosen=%.2f%% | AnyP1=%.2f%% | "
             "P12(nextP)=%.2f%% | P12(all7)=%.2f%% | Frac7=%.2f%%\n",
             refLabel.c_str(), 100.0 * tot.refStateHit / dm, 100.0 * tot.refChosenHit / dm,
             100.0 * tot.refAnyP1 / dm, 100.0 * tot.refP12Next / dm2, 100.0 * tot.refP12All7 / dm2,
             100.0 * tot.refP12GroundedSum7 / dm2x7);
  } else {
    snprintf(line, sizeof(line),
             "  Reference %s: StateHit=%.2f%% | Chosen=%.2f%% | AnyP1=%.2f%% | P12=N/A\n",
             refLabel.c_str(), 100.0 * tot.refStateHit / dm, 100.0 * tot.refChosenHit / dm,
             100.0 * tot.refAnyP1 / dm);
  }
  rep << line;

  auto fmtPct = [&](uint64_t num, double den, bool enabled) {
    char buf[12];
    if (!enabled) {
      snprintf(buf, sizeof(buf), "   N/A ");
    } else {
      snprintf(buf, sizeof(buf), "%6.2f%%", 100.0 * num / den);
    }
    return std::string(buf);
  };

  // Side-by-side All / Clean(h0) / <=1h coverage table with aligned columns.
  rep << "Core Size  | StateHit ChosenP1   AnyP1 | P12(nxt) P12(all7)  Frac7 | "
         "Clean(h0): State  AnyP1 P12(all7) | <=1h: State  AnyP1 P12(all7)\n";
  rep << "-----------+---------------------------+---------------------------+-"
         "----------------------------------+-----------------------------\n";
  for (size_t ci = 0; ci < evalCuts.size(); ++ci) {
    const std::string szLbl = formatCountShort(evalCuts[ci]);
    snprintf(line, sizeof(line),
             "%-10s |  %6.2f%%  %6.2f%% %6.2f%% |  %s  %s %s |         "
             "%6.2f%% %6.2f%%   %s |    %6.2f%% %6.2f%%   %s\n",
             szLbl.c_str(), 100.0 * tot.stateAll[ci] / dm, 100.0 * tot.chosenAll[ci] / dm,
             100.0 * tot.anyP1All[ci] / dm, fmtPct(tot.p12NextAll[ci], dm2, hasP2).c_str(),
             fmtPct(tot.p12All7All[ci], dm2, hasP2).c_str(),
             fmtPct(tot.p12Sum7All[ci], dm2x7, hasP2).c_str(), 100.0 * tot.stateClean[ci] / dm,
             100.0 * tot.anyP1Clean[ci] / dm, fmtPct(tot.p12All7Clean[ci], dm2, hasP2).c_str(),
             100.0 * tot.stateH01[ci] / dm, 100.0 * tot.anyP1H01[ci] / dm,
             fmtPct(tot.p12All7H01[ci], dm2, hasP2).c_str());
    rep << line;
  }
}

int runAnalyze(const CliArgs &a) {
  const auto t0 = Clock::now();
  std::vector<std::string> chunkPaths;
  if (!parseChunksCsvStrict(a.chunksCsv, chunkPaths)) {
    return 1;
  }

  // Step 1: Load lightweight key-only indexes of statTb (and optional fhTb) for dead-weight audits
  // plus compact 16.8 MB SurfHoles Bloom filters retained for fast ply-2 ref rejection, and
  // pre-validate all eval models (statNn, fhNn, spatialNn) and chunk headers upfront before any
  // multi-minute merge, extraction, or live eval work begins.
  std::string err;
  das::FlatBoardIndex statAuditIdx;
  std::vector<uint8_t> statAuditMeta;
  SurfHolesBloom statBloom;
  uint32_t expectedLevel = 0;
  uint32_t expectedRt = 0;
  uint32_t expectedK = 0;
  das::RngMode expectedRng = das::RngMode::Nes;
  das::MoveSearchConfig expectedMoveCfg{};
  size_t statTbSize = 0;
  double expectedStatEmpty = 0.0;
  {
    MappedDasRtTablebase statMap;
    if (!statMap.open(a.statTbPath, &err, /*verifyRecords=*/false)) {
      fprintf(stderr, "Error opening --stat-tb: %s\n", err.c_str());
      return 1;
    }
    expectedLevel = static_cast<uint32_t>(statMap.level());
    expectedRt = statMap.header().reactionTimeFrames;
    expectedK = static_cast<uint32_t>(statMap.numDasBuckets());
    expectedRng = statMap.rngMode();
    expectedMoveCfg = das::moveConfigFromHeaderV4(statMap.header());
    expectedStatEmpty = statMap.emptyBoardValue();
    statTbSize = static_cast<size_t>(statMap.size());
    statAuditMeta.resize(statTbSize);
    statBloom.initForCount(statTbSize);
    statMap.adviseSequential();
    if (!statAuditIdx.buildFromAccessor(
            statTbSize,
            [&](size_t i) noexcept {
              const BoardKey k = statMap.keyAt(static_cast<uint64_t>(i));
              statAuditMeta[i] = packBoardAuditMeta(k);
              statBloom.addKey(k);
              return k;
            },
            &err, /*buildBloom=*/true)) {
      fprintf(stderr, "Error building statAuditIdx: %s\n", err.c_str());
      return 1;
    }
    statMap.adviseDontNeed();
    statMap.close();
  }

  // Upfront chunk-header check: catch invalid headers, regime mismatches, or mixed-regime
  // --extract-out before writing any temp merge buckets.
  {
    uint32_t preL19 = 0, preEg = 0;
    for (const std::string &cp : chunkPaths) {
      std::ifstream in(cp, std::ios::binary);
      if (!in) {
        fprintf(stderr, "Error: cannot open chunk %s\n", cp.c_str());
        return 1;
      }
      CensusHeaderV2 hdr{};
      in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
      if (!in || std::memcmp(hdr.magic, CENSUS_MAGIC, 8) != 0) {
        fprintf(stderr, "Error: invalid SRCEN002 header in %s\n", cp.c_str());
        return 1;
      }
      if (hdr.level != expectedLevel
          || hdr.rtFrames != expectedRt
          || hdr.numDasBuckets != expectedK) {
        fprintf(stderr, "Error: chunk %s regime (L%u rt=%u K=%u) mismatches TB (L%u rt=%u K=%u)\n",
                cp.c_str(), hdr.level, hdr.rtFrames, hdr.numDasBuckets, expectedLevel, expectedRt,
                expectedK);
        return 1;
      }
      if (hdr.regime == REGIME_STATIONARY_L19) {
        ++preL19;
      } else if (hdr.regime == REGIME_ENDGAME_FH) {
        ++preEg;
      } else {
        fprintf(stderr, "Error: unknown regime=%u in chunk %s\n", hdr.regime, cp.c_str());
        return 1;
      }
    }
    if (!a.extractOut.empty() && !a.allowMixedExtract && preL19 > 0 && preEg > 0) {
      fprintf(stderr, "Error: --extract-out is forbidden on mixed L19 + Endgame chunks "
                      "(pass --allow-mixed-extract=1 for an intentional shared union core)\n");
      return 1;
    }
  }

  das::FlatBoardIndex fhAuditIdx;
  std::vector<uint8_t> fhAuditMeta;
  SurfHolesBloom fhBloom;
  size_t fhTbSize = 0;
  int fhMinLines = 0;
  int fhMaxLines = 0;
  int fhTermLines = 0;
  const bool haveFhAudit = !a.fhTbPath.empty();
  if (haveFhAudit) {
    MappedFhDasTablebase fhMap;
    if (!fhMap.open(a.fhTbPath, &err, /*verifyKeys=*/false)) {
      fprintf(stderr, "Error opening --fh-tb: %s\n", err.c_str());
      return 1;
    }
    if (expectedLevel != 19U
        || fhMap.levelBand() != 19
        || fhMap.rngMode() != expectedRng
        || static_cast<uint32_t>(fhMap.numDasBuckets()) != expectedK
        || das::moveConfigFromHeaderFh(fhMap.header()) != expectedMoveCfg) {
      fprintf(stderr, "Error: --fh-tb metadata/move-config disagrees with --stat-tb\n");
      return 1;
    }
    fhTbSize = static_cast<size_t>(fhMap.size());
    fhMinLines = fhMap.minLines();
    fhMaxLines = fhMap.maxLines();
    fhTermLines = fhMap.terminalLines();
    fhAuditMeta.resize(fhTbSize);
    fhBloom.initForCount(fhTbSize);
    fhMap.adviseSequentialKeys();
    if (!fhAuditIdx.buildFromAccessor(
            fhTbSize,
            [&](size_t i) noexcept {
              const BoardKey k = fhMap.keyAt(static_cast<uint64_t>(i));
              fhAuditMeta[i] = packBoardAuditMeta(k);
              fhBloom.addKey(k);
              return k;
            },
            &err, /*buildBloom=*/true)) {
      fprintf(stderr, "Error building fhAuditIdx: %s\n", err.c_str());
      return 1;
    }
    fhMap.adviseDontNeedKeys();
    fhMap.close();
  }

  // Pre-load & validate all small neural nets (~10 MB total) upfront before merge/eval.
  TinyDasNet preStatNn;
  TinyDasNet preFhNn;
  SpatialNet20 preSpatialNn;
  const bool wantAnyEvalPre = (a.evalL19Games > 0 || a.evalEgGames > 0);
  if (wantAnyEvalPre) {
    if (!preStatNn.loadForMode(a.statNnPath, das::PlayMode::NextBox, &err)) {
      fprintf(stderr, "Error loading --stat-nn: %s\n", err.c_str());
      return 1;
    }
    if (preStatNn.isFiniteHorizon()
        || preStatNn.inputSpeed != das::InputSpeed::Hz10
        || preStatNn.rngMode != expectedRng
        || !das::nnLevelMatches(preStatNn, static_cast<int>(expectedLevel))
        || !das::nnSupportsDasBuckets(preStatNn, static_cast<int>(expectedK))) {
      fprintf(stderr, "Error: --stat-nn metadata incompatible with --stat-tb\n");
      return 1;
    }
  }
  if (a.evalEgGames > 0) {
    if (expectedLevel != 19U || !std::isfinite(expectedStatEmpty) || !(expectedStatEmpty > 0.0)) {
      fprintf(stderr, "Error: Endgame eval requires L19 --stat-tb with valid emptyBoardValue\n");
      return 1;
    }
    if (fhTermLines != a.terminalLines) {
      fprintf(stderr, "Error: --fh-tb terminalLines (%d) != --terminal-lines (%d)\n", fhTermLines,
              a.terminalLines);
      return 1;
    }
    if (a.fhMinLine < fhMinLines || a.fhMinLine > fhMaxLines) {
      fprintf(stderr, "Error: --fh-min-line (%d) outside FH TB range [%d..%d]\n", a.fhMinLine,
              fhMinLines, fhMaxLines);
      return 1;
    }
    if (!preFhNn.loadForMode(a.fhNnPath, das::PlayMode::NextBox, &err)) {
      fprintf(stderr, "Error loading --fh-nn: %s\n", err.c_str());
      return 1;
    }
    if (preFhNn.inputSpeed != das::InputSpeed::Hz10
        || preFhNn.rngMode != expectedRng
        || !das::nnLevelMatches(preFhNn, 19)
        || !das::nnSupportsDasBuckets(preFhNn, static_cast<int>(expectedK))) {
      fprintf(stderr, "Error: --fh-nn metadata incompatible with --fh-tb\n");
      return 1;
    }
    if (!a.spatialNnPath.empty()) {
      if (!preSpatialNn.load(a.spatialNnPath, &err)) {
        fprintf(stderr, "Error loading --spatial-nn: %s\n", err.c_str());
        return 1;
      }
      if (!preSpatialNn.isFiniteHorizon()
          || !preSpatialNn.supportsDasK2()
          || expectedK != 2U
          || preSpatialNn.minLines() > a.fhMinLine
          || preSpatialNn.terminalLines() != a.terminalLines) {
        fprintf(stderr, "Error: --spatial-nn metadata incompatible with --fh-tb/--fh-min-line\n");
        return 1;
      }
    }
  }

  // Step 2: External 64-bucket merge across chunks.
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
  {
    std::error_code ec;
    std::filesystem::create_directories(baseTmp, ec);
    if (ec) {
      fprintf(stderr, "Error: cannot create base temp dir %s: %s\n", baseTmp.c_str(),
              ec.message().c_str());
      return 1;
    }
    const std::filesystem::path mergeDir = baseTmp
                                           / ("rt_census_merge_"
                                              + std::to_string(static_cast<long long>(getpid()))
                                              + "_"
                                              + std::to_string(nowNs));
    if (!std::filesystem::create_directory(mergeDir, ec) || ec) {
      fprintf(stderr, "Error: cannot create unique temp merge dir %s: %s\n", mergeDir.c_str(),
              ec ? ec.message().c_str() : "already exists");
      return 1;
    }
    tmpGuard.dir = mergeDir;
  }

  ChunkSummary sum{};
  const int partRc =
      partitionChunksToBuckets(chunkPaths, expectedLevel, expectedRt, expectedK, tmpGuard.dir, sum);
  if (partRc != 0) {
    return partRc;
  }

  if (!a.extractOut.empty() && !a.allowMixedExtract && sum.l19Chunks > 0 && sum.egChunks > 0) {
    fprintf(stderr, "Error: --extract-out is forbidden on mixed L19 + Endgame chunks "
                    "(pass --allow-mixed-extract=1 for an intentional shared union core)\n");
    return 1;
  }

  constexpr std::array<uint32_t, 12> THRESH = {1, 2, 3, 4, 5, 10, 20, 50, 100, 200, 500, 1000};
  static_assert(THRESH[1] == 2, "THRESH[1] must be 2");
  std::array<uint64_t, 12> thBoards{}, thVis{}, thH0{}, thH01{}, thInStat{}, thInFh{};
  std::array<uint64_t, 12> thH0Vis{}, thH01Vis{};

  constexpr std::array<uint32_t, 7> SPLIT_T = {1, 2, 3, 5, 10, 20, 50};
  std::array<uint64_t, 7> splitA{}, splitB{}, splitInter{};
  double sumA = 0.0, sumB = 0.0, sumAA = 0.0, sumBB = 0.0, sumAB = 0.0;
  uint64_t corrN = 0;

  std::vector<uint32_t> statVisits(statTbSize, 0U);
  std::vector<uint32_t> fhVisits(haveFhAudit ? fhTbSize : 0U, 0U);
  std::vector<RankedBoard> rankedGe2;

  uint64_t totalUnique = 0;
  uint64_t totalSumVisits = 0;
  std::vector<BucketRecord> bRead(65536);

  // Require every present regime to contribute >= 1 chunk to both Half A and Half B.
  const bool l19Ok = (sum.l19Chunks == 0) || (sum.halfAL19 > 0 && sum.halfBL19 > 0);
  const bool egOk = (sum.egChunks == 0) || (sum.halfAEg > 0 && sum.halfBEg > 0);
  const bool haveTwoHalves =
      l19Ok && egOk && ((sum.halfAL19 + sum.halfAEg) > 0) && ((sum.halfBL19 + sum.halfBEg) > 0);

  for (size_t b = 0; b < NUM_MERGE_BUCKETS; ++b) {
    if (stopRequested()) {
      return stopExitCode();
    }
    DualVisitMap dmap(65536);
    const std::string bp = (tmpGuard.dir / ("b" + std::to_string(b) + ".bin")).string();
    std::ifstream in(bp, std::ios::binary);
    if (!in.is_open()) {
      fprintf(stderr, "Error: cannot open temp bucket %s\n", bp.c_str());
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
      const uint32_t sId = statAuditIdx.findFiltered(k);
      const bool inStat = (sId != INVALID_BOARD_ID);
      if (inStat) {
        statVisits[sId] = tot;
      }
      bool inFh = false;
      if (haveFhAudit) {
        const uint32_t fId = fhAuditIdx.findFiltered(k);
        if (fId != INVALID_BOARD_ID) {
          inFh = true;
          fhVisits[fId] = tot;
        }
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
          if (inStat) {
            ++thInStat[ti];
          }
          if (inFh) {
            ++thInFh[ti];
          }
        }
      }

      if (haveTwoHalves) {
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
  if (stopRequested()) {
    return stopExitCode();
  }

  rankedGe2.shrink_to_fit();
  std::sort(rankedGe2.begin(), rankedGe2.end(), [](const RankedBoard &lhs, const RankedBoard &rhs) {
    if (lhs.visits != rhs.visits) {
      return lhs.visits > rhs.visits;
    }
    const uint64_t hl = das::hashBoardKeySlot(lhs.key);
    const uint64_t hr = das::hashBoardKeySlot(rhs.key);
    if (hl != hr) {
      return hl < hr;
    }
    return lhs.key < rhs.key;
  });

  const double mergeSec = std::chrono::duration<double>(Clock::now() - t0).count();

  // Optional single-regime .states.bin extraction (visits >= 2, guaranteed EMPTY_BOARD_KEY).
  if (!a.extractOut.empty()) {
    std::vector<BoardKey> outKeys;
    outKeys.reserve(static_cast<size_t>(a.extractMaxBoards));
    bool hasEmpty = false;
    for (const auto &rb : rankedGe2) {
      if (das::boardKeyNumHoles(rb.key) <= a.extractMaxHoles) {
        if (rb.key == das::EMPTY_BOARD_KEY) {
          hasEmpty = true;
        }
        outKeys.push_back(rb.key);
        if (static_cast<int>(outKeys.size()) >= a.extractMaxBoards) {
          break;
        }
      }
    }
    if (!hasEmpty) {
      if (static_cast<int>(outKeys.size()) >= a.extractMaxBoards && !outKeys.empty()) {
        outKeys.back() = das::EMPTY_BOARD_KEY;
      } else {
        outKeys.push_back(das::EMPTY_BOARD_KEY);
      }
    }
    std::sort(outKeys.begin(), outKeys.end());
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
  const std::string statSizeLbl = formatCountShort(statTbSize);
  const std::string fhSizeLbl = haveFhAudit ? formatCountShort(fhTbSize) : "N/A";
  const double avgEps =
      (sum.totalGames > 0) ? sum.epsWeightedSum / static_cast<double>(sum.totalGames) : 0.0;

  rep
      << "=== 10Hz "
      << expectedRt
      << "f RT L"
      << expectedLevel
      << " (K="
      << expectedK
      << ") State-Space Census Report ===\n";
  rep << "Stat TB: " << a.statTbPath << " (" << statSizeLbl << " boards)";
  if (!a.statNnPath.empty()) {
    rep << " | Stat NN: " << a.statNnPath;
  }
  rep << "\n";
  snprintf(line, sizeof(line),
           "Chunks: %zu (L19=%u, EG=%u) | Games: %llu (eps=%.4f, topOut=%llu [%.2f%%])\n"
           "Total moves: %llu (fitsKey=%llu [%.3f%%]) | Total unique boards: %llu | v>=2: %zu\n"
           "Merge + sort wall time: %.1fs\n",
           chunkPaths.size(), sum.l19Chunks, sum.egChunks,
           static_cast<unsigned long long>(sum.totalGames), avgEps,
           static_cast<unsigned long long>(sum.totalTopOuts),
           100.0 * sum.totalTopOuts / std::max<uint64_t>(1, sum.totalGames),
           static_cast<unsigned long long>(sum.totalMoves),
           static_cast<unsigned long long>(sum.totalFitsKeyMoves),
           100.0 * sum.totalFitsKeyMoves / std::max<uint64_t>(1, sum.totalMoves),
           static_cast<unsigned long long>(totalUnique), rankedGe2.size(), mergeSec);
  rep << line;

  // 1. Global Visit Thresholds & Clean Saturation Curves.
  rep << "\n=== 1. Global Visit Thresholds, Clean Saturation & Existing TB Capture ===\n";
  rep << "MinVis |   All Boards | AllVis% | 0-hole Bds |  h0Vis% | <=1h Bds   | h01Vis% | "
         "StatTB Cap% | FhTB Cap%\n";
  rep << "-------+--------------+---------+------------+---------+------------+---------+-"
         "------------+----------\n";
  const double visDen = static_cast<double>(std::max<uint64_t>(1, totalSumVisits));
  for (size_t ti = 0; ti < THRESH.size(); ++ti) {
    const double sCap =
        (thBoards[ti] > 0) ? 100.0 * thInStat[ti] / static_cast<double>(thBoards[ti]) : 0.0;
    char fhBuf[16];
    if (haveFhAudit) {
      const double fCap =
          (thBoards[ti] > 0) ? 100.0 * thInFh[ti] / static_cast<double>(thBoards[ti]) : 0.0;
      snprintf(fhBuf, sizeof(fhBuf), "%6.2f%%", fCap);
    } else {
      snprintf(fhBuf, sizeof(fhBuf), "   N/A ");
    }
    snprintf(line, sizeof(line),
             "%6u | %12llu | %6.2f%% | %10llu | %6.2f%% | %10llu | %6.2f%% |     %6.2f%% |   %s\n",
             THRESH[ti], static_cast<unsigned long long>(thBoards[ti]), 100.0 * thVis[ti] / visDen,
             static_cast<unsigned long long>(thH0[ti]), 100.0 * thH0Vis[ti] / visDen,
             static_cast<unsigned long long>(thH01[ti]), 100.0 * thH01Vis[ti] / visDen, sCap,
             fhBuf);
    rep << line;
  }

  // 2. Split-Half Reliability.
  if (haveTwoHalves) {
    const bool unbalanced = (sum.halfAL19 != sum.halfBL19 || sum.halfAEg != sum.halfBEg);
    rep
        << "\n=== 2. Split-Half Reliability (Half A: L19="
        << sum.halfAL19
        << ", EG="
        << sum.halfAEg
        << " vs Half B: L19="
        << sum.halfBL19
        << ", EG="
        << sum.halfBEg
        << ")"
        << (unbalanced ? " [UNBALANCED]" : "")
        << " ===\n";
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

  // 3. Dead-Weight Audits, then immediately release all audit indexes & metadata (keeping only
  // the 16.8 MB SurfHoles Bloom filters for fast ply-2 ref rejection).
  appendTbAuditSection(rep, "3a. Audit of Current Stationary TB", a.statTbPath, statVisits,
                       statAuditMeta);
  if (haveFhAudit) {
    appendTbAuditSection(rep, "3b. Audit of Current Endgame FH TB", a.fhTbPath, fhVisits,
                         fhAuditMeta);
  }
  statAuditIdx.clear();
  std::vector<uint32_t>().swap(statVisits);
  std::vector<uint8_t>().swap(statAuditMeta);
  fhAuditIdx.clear();
  std::vector<uint32_t>().swap(fhVisits);
  std::vector<uint8_t>().swap(fhAuditMeta);

  // 4. Incremental Ring Composition Tables.
  std::vector<size_t> allCuts = {100000,  250000,  500000,   750000,          1000000,
                                 1500000, 2000000, 2500000,  3000000,         4000000,
                                 6000000, 8000000, 15000000, rankedGe2.size()};
  printCompositionTable(rep, "4a. Incremental Rings — All Boards (sorted by census visits, v>=2)",
                        rankedGe2, /*maxHoles=*/-1, totalSumVisits, allCuts);

  const std::vector<size_t> cleanCuts = {100000,  250000,  500000,  750000,  1000000,
                                         1500000, 2000000, 2500000, 3000000, thH0[1]};
  printCompositionTable(rep, "4b. Incremental Rings — Clean Boards Only (holes==0, v>=2)",
                        rankedGe2, /*maxHoles=*/0, totalSumVisits, cleanCuts);

  const std::vector<size_t> h01Cuts = {100000,  250000,  500000,  750000,  1000000, 1500000,
                                       2000000, 2500000, 3000000, 4000000, thH01[1]};
  printCompositionTable(rep, "4c. Incremental Rings — Near-Clean Boards (holes<=1, v>=2)",
                        rankedGe2, /*maxHoles=*/1, totalSumVisits, h01Cuts);

  // 5. Independent Pure eps=0 Live Gameplay Coverage Evaluation.
  const bool wantAnyEval = (a.evalL19Games > 0 || a.evalEgGames > 0);
  if (wantAnyEval && rankedGe2.empty()) {
    rep
        << "\n=== 5. Live Gameplay Coverage ===\n"
        << "  Skipped: no boards reached visits >= 2 across input chunks.\n";
  } else if (wantAnyEval) {
    const size_t totalGe2 = rankedGe2.size();
    std::vector<size_t> rawEvalCuts = {
        100000,  250000,  500000,  750000,  1000000, 1500000,  2000000,
        2500000, 3000000, 4000000, 6000000, 8000000, 15000000, static_cast<size_t>(thBoards[2]),
        totalGe2};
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

    IndexedDasRtTablebase statTb;
    {
      MappedDasRtTablebase mapped;
      if (!mapped.open(a.statTbPath, &err, /*verifyRecords=*/false)
          || !das::detail::indexAndReleaseMappedPrefixTb(mapped, statTb, &err)) {
        fprintf(stderr, "Error loading --stat-tb for eval: %s\n", err.c_str());
        return 1;
      }
    }
    const TinyDasNet &statNn = preStatNn;
    const int K = statTb.numDasBuckets();
    const int rtFrames = static_cast<int>(statTb.header().reactionTimeFrames);
    const das::RngMode rngMode = statTb.rngMode();
    const double statGamma = statTb.gamma();
    const das::DiscountMode statDiscMode = statTb.discountMode();
    const int statLevel = statTb.level();
    const double eStat = statTb.emptyBoardValue();
    const DasRtMoveTables tables(das::moveConfigFromHeaderV4(statTb.header()));
    const das::BackendContexts bc = das::BackendContexts::make10Hz();

    const int maxEvalGames = std::max(a.evalL19Games, a.evalEgGames);
    const int poolThreads = std::max(1, std::min(a.threads, maxEvalGames));
    das::detail::PersistentWorkerPool pool(poolThreads);

    // 5a. L19 Stationary Live Arm B (3-ply allOut k=6) Evaluation.
    if (a.evalL19Games > 0) {
      const auto tEval = Clock::now();
      std::vector<RtCovAcc> accs;
      accs.reserve(static_cast<size_t>(poolThreads));
      for (int t = 0; t < poolThreads; ++t) {
        accs.emplace_back(nC);
      }
      std::atomic<int> nextG{0};
      pool.run([&](int tid) {
        RtCovAcc local(nC);
        auto playWs = std::make_unique<RtDecisionWorkspace>();
        DasMoveList pl2;

        das::TbNnPrecomputeOptions opts{};
        opts.reactionTime = rtFrames;
        opts.outMargin = a.statMargin;
        opts.outCfg.ply = 3;
        opts.outCfg.topK = 6;
        opts.outCfg.ply3Trigger = das::OutPly3Trigger::AllOut;
        opts.rngMode = rngMode;
        opts.gamma = statGamma;
        opts.discountMode = statDiscMode;
        opts.stationaryLevel = true;

        auto refContains = [&](BoardKey k, int /*lines*/) noexcept {
          return statTb.findRow(k) != nullptr;
        };

        while (!stopRequested()) {
          const int g = nextG.fetch_add(1, std::memory_order_relaxed);
          if (g >= a.evalL19Games) {
            break;
          }
          const bool doPly2 = (g < a.evalL19Ply2Games);
          Rng rng(a.evalL19Seed + static_cast<uint64_t>(g) * GAME_SEED_STRIDE);
          Board20 board = Board20::empty();
          int curP = rng.sampleOpeningPiece(rngMode);
          int nextP = rng.sampleNextPiece(rngMode, curP);
          int dasCharge = das::DAS_MAX_CHARGE;
          int lines = 0;
          int step = 0;
          GameState st = das::board20ToGameState(board, statLevel, 0, bc, AGGRO);
          BoardKey curBk{};
          bool curFits = das::encodeBoardKey(board.rows(), curBk);

          while (lines < a.evalL19MaxLines && step < MAX_MOVES_PER_GAME) {
            const bool zeroRt = (step == 0);
            opts.reactionTime = zeroRt ? 0 : rtFrames;
            opts.dasCharge = dasCharge;
            const das::TbNnPrecomputeResult pr =
                das::chooseTbNnRtMove(st, curP, nextP, &statTb, &statNn, tables, *playWs, opts, bc);
            if (!pr.hasMove) {
              break;
            }
            const auto &evalScr = playWs->getOrCreateAuxScratch<das::detail::RtEvalScratch>();
            BoardKey chBk{};
            const bool chFits = das::encodeBoardKey(pr.afterBoard.rows(), chBk);
            recordRtTurnCoverage(curBk, curFits, chBk, chFits, pr.linesCleared, lines,
                                 /*terminalLines=*/0, nextP, K, evalScr.cells, playWs->numCells(),
                                 tables, ringIdx, statBloom, nC, doPly2, refContains, pl2, local);
            st = pr.afterState;
            board = pr.afterBoard;
            curBk = chBk;
            curFits = chFits;
            lines += pr.linesCleared;
            dasCharge = pr.dasChargeAfter;
            curP = nextP;
            nextP = rng.sampleNextPiece(rngMode, curP);
            ++step;
          }
        }
        accs[static_cast<size_t>(tid)] = local;
      });
      if (stopRequested()) {
        return stopExitCode();
      }
      RtCovAcc tot(nC);
      for (const auto &ac : accs) {
        tot.mergeFrom(ac);
      }
      const double evalSec = std::chrono::duration<double>(Clock::now() - tEval).count();
      char titleBuf[160];
      snprintf(titleBuf, sizeof(titleBuf),
               "5a. Live L%d Stationary Coverage (Arm B 3-ply k=6, %d games x %dl, seed=%llu)",
               statLevel, a.evalL19Games, a.evalL19MaxLines,
               static_cast<unsigned long long>(a.evalL19Seed));
      printRtCoverageTable(rep, titleBuf, statSizeLbl + " StatTB", tot, evalCuts, evalSec);
    }

    // 5b. Endgame L200->230 Live Champion Coverage (with optional SpatialNet20).
    if (a.evalEgGames > 0) {
      const auto tEval = Clock::now();
      IndexedFhDasTablebase fhTb;
      if (!fhTb.open(a.fhTbPath, &err)) {
        fprintf(stderr, "Error loading --fh-tb for eval: %s\n", err.c_str());
        return 1;
      }
      const TinyDasNet &fhNn = preFhNn;
      const SpatialNet20 *spatialPtr = !a.spatialNnPath.empty() ? &preSpatialNn : nullptr;

      // Generate stationary warm-up snapshots matching fh_shootout_20row.
      struct alignas(128) EgEvalSlot {
        Board20 board = Board20::empty();
        BoardKey curBk = EMPTY_KEY;
        bool curFits = false;
        Rng rng{0ULL};
        int curP = 0;
        int nextP = 0;
        int dasCharge = das::DAS_MAX_CHARGE;
        int lines = 200;
        int step = 0;
        bool doPly2 = false;
        bool alive = false;
      };
      std::vector<EgEvalSlot> slots(static_cast<size_t>(a.evalEgGames));
      {
        das::FhPrefixWarmupConfig20 pcfg{};
        pcfg.prefixLines = a.prefixLines;
        pcfg.emptyStartFrac = 0.0;
        pcfg.outMargin = a.statMargin;
        const das::StepDiscountTable20 statDisc =
            das::StepDiscountTable20::make(statGamma, statDiscMode);
        const auto transProb = das::detail::buildTransitionProbMatrix(rngMode);
        std::atomic<int> nextG{0};
        pool.run([&](int /*tid*/) {
          StatStepScratch sc;
          das::detail::RtPrefixWarmupScratch wscr{sc.ws.get(), &sc.cellRows, &sc.bestBkt,
                                                  &sc.cellGuided};
          while (!stopRequested()) {
            const int g = nextG.fetch_add(1, std::memory_order_relaxed);
            if (g >= a.evalEgGames) {
              break;
            }
            Rng rng(a.evalEgSeed + static_cast<uint64_t>(g) * GAME_SEED_STRIDE);
            Board20 b = Board20::empty();
            int cp = rng.sampleOpeningPiece(rngMode);
            int np = rng.sampleNextPiece(rngMode, cp);
            int bkt = K - 1;
            int ov = 0;
            if (das::detail::runStationaryPrefixWarmupRt20(b, cp, np, bkt, rng, statTb, &statNn,
                                                           tables, statDisc, transProb, pcfg, wscr,
                                                           ov)) {
              const int entryL = a.startLine + ov;
              if (entryL < a.terminalLines) {
                EgEvalSlot s{};
                s.board = b;
                s.curFits = das::encodeBoardKey(b.rows(), s.curBk);
                s.rng = rng;
                s.curP = cp;
                s.nextP = np;
                s.dasCharge = das::dasBucketRepresentativeCharge(bkt, K);
                s.lines = entryL;
                s.step = 0;
                s.doPly2 = (g < a.evalEgPly2Games);
                s.alive = true;
                slots[static_cast<size_t>(g)] = s;
              }
            }
          }
        });
      }

      int nValid = 0;
      for (const auto &s : slots) {
        if (s.alive) {
          ++nValid;
        }
      }

      std::vector<RtCovAcc> accAll, acc210, acc220;
      accAll.reserve(static_cast<size_t>(poolThreads));
      acc210.reserve(static_cast<size_t>(poolThreads));
      acc220.reserve(static_cast<size_t>(poolThreads));
      for (int t = 0; t < poolThreads; ++t) {
        accAll.emplace_back(nC);
        acc210.emplace_back(nC);
        acc220.emplace_back(nC);
      }

      std::vector<std::unique_ptr<RtDecisionWorkspace>> playWs(static_cast<size_t>(poolThreads));
      for (int t = 0; t < poolThreads; ++t) {
        playWs[static_cast<size_t>(t)] = std::make_unique<RtDecisionWorkspace>();
      }

      constexpr int BAND_WIDTH = 2;
      const int fhMin = fhTb.minLines();
      const int fhMax = fhTb.maxLines();
      const int activeFhMin = std::max({fhMin, a.fhMinLine, a.startLine});
      int prefetchedHi = activeFhMin - 1;
      int prevEvictStart = activeFhMin;
      bool statTbFreed = false;

      for (int bandStart = a.startLine; bandStart < a.terminalLines; bandStart += BAND_WIDTH) {
        if (stopRequested()) {
          break;
        }
        // Release statTb (1.33 GB) as soon as every remaining alive game is guaranteed to use fhTb.
        if (!statTbFreed && bandStart >= a.fhMinLine && fhMax >= a.terminalLines - 1) {
          statTb.clear();
          statTbFreed = true;
        }
        const int bandEnd = std::min(a.terminalLines, bandStart + BAND_WIDTH);
        // Ply-1+2 exact FH lookups reach at most bandEnd - 1 + 8 = bandEnd + 7.
        const int wantHi = std::min(fhMax, bandEnd + 7);
        if (wantHi >= activeFhMin && wantHi > prefetchedHi && (bandEnd + 2 >= activeFhMin)) {
          const int prefLo = std::max(activeFhMin, prefetchedHi + 1);
          fhTb.adviseLineRangeWillNeed(prefLo, wantHi);
          prefetchedHi = wantHi;
        }

        std::atomic<int> nextG{0};
        std::atomic<bool> anyAliveAfterBand{false};
        pool.run([&](int tid) {
          RtDecisionWorkspace &pws = *playWs[static_cast<size_t>(tid)];
          DasMoveList pl2;
          RtCovAcc &locAll = accAll[static_cast<size_t>(tid)];
          RtCovAcc &loc210 = acc210[static_cast<size_t>(tid)];
          RtCovAcc &loc220 = acc220[static_cast<size_t>(tid)];

          das::TbNnPrecomputeOptions opts{};
          opts.reactionTime = rtFrames;
          opts.outMargin = a.statMargin;
          opts.outCfg.ply = 3;
          opts.outCfg.topK = 6;
          opts.outCfg.ply3Trigger = das::OutPly3Trigger::AllOut;
          opts.rngMode = rngMode;
          opts.gamma = statGamma;
          opts.discountMode = statDiscMode;
          opts.stationaryLevel = false;

          auto refStatContains = [&](BoardKey k, int /*lines*/) noexcept {
            return statTb.findRow(k) != nullptr;
          };
          auto refFhContains = [&](BoardKey k, int lines) noexcept {
            return fhTb.hasLineCount(lines) && fhTb.contains(k);
          };

          bool localAlive = false;
          while (!stopRequested()) {
            const int g = nextG.fetch_add(1, std::memory_order_relaxed);
            if (g >= a.evalEgGames) {
              break;
            }
            EgEvalSlot gs = slots[static_cast<size_t>(g)];
            if (!gs.alive) {
              continue;
            }
            if (gs.lines >= bandEnd) {
              localAlive = true;
              continue;
            }
            GameState st = das::board20ToGameState(gs.board, das::fhLevelAtLines18Start(gs.lines),
                                                   gs.lines, bc, AGGRO);
            while (gs.alive
                   && gs.lines < bandEnd
                   && gs.step < MAX_MOVES_PER_GAME
                   && gs.lines < a.terminalLines) {
              opts.dasCharge = gs.dasCharge;
              const bool useFh = (gs.lines >= a.fhMinLine) && fhTb.hasLineCount(gs.lines);
              das::TbNnPrecomputeResult pr{};
              if (useFh) {
                auto fopts = opts;
                fopts.outMargin = a.fhMargin;
                fopts.spatialMarginFh = (spatialPtr != nullptr) ? a.spatialMarginFh : 0.0;
                fopts.spatialK1 = (spatialPtr != nullptr) ? a.spatialK1 : 0;
                pr = das::chooseTbNnFhRtMove(
                    st, gs.curP, gs.nextP, &fhTb, &fhNn, eStat, tables, pws, fopts, bc,
                    static_cast<const IndexedFhDasTablebase *>(nullptr), spatialPtr);
              } else {
                pr = das::chooseTbNnRtMove(st, gs.curP, gs.nextP, &statTb, &statNn, tables, pws,
                                           opts, bc);
              }
              if (!pr.hasMove) {
                gs.alive = false;
                break;
              }
              const auto &evalScr = pws.getOrCreateAuxScratch<das::detail::RtEvalScratch>();
              BoardKey chBk{};
              const bool chFits = das::encodeBoardKey(pr.afterBoard.rows(), chBk);

              RtCovAcc *bandPtr = nullptr;
              if (gs.lines >= 210 && gs.lines <= 219) {
                bandPtr = &loc210;
              } else if (gs.lines >= 220 && gs.lines <= 229) {
                bandPtr = &loc220;
              }
              if (useFh) {
                recordRtTurnCoverage(gs.curBk, gs.curFits, chBk, chFits, pr.linesCleared, gs.lines,
                                     a.terminalLines, gs.nextP, K, evalScr.cells, pws.numCells(),
                                     tables, ringIdx, fhBloom, nC, gs.doPly2, refFhContains, pl2,
                                     locAll, bandPtr);
              } else {
                recordRtTurnCoverage(gs.curBk, gs.curFits, chBk, chFits, pr.linesCleared, gs.lines,
                                     /*terminalLines=*/0, gs.nextP, K, evalScr.cells,
                                     pws.numCells(), tables, ringIdx, statBloom, nC, gs.doPly2,
                                     refStatContains, pl2, locAll, bandPtr);
              }

              st = pr.afterState;
              gs.board = pr.afterBoard;
              gs.curBk = chBk;
              gs.curFits = chFits;
              gs.lines = st.lines;
              gs.dasCharge = pr.dasChargeAfter;
              gs.curP = gs.nextP;
              gs.nextP = gs.rng.sampleNextPiece(rngMode, gs.curP);
              ++gs.step;
              if (gs.lines >= a.terminalLines) {
                gs.alive = false;
                break;
              }
            }
            if (gs.step >= MAX_MOVES_PER_GAME) {
              gs.alive = false;
            }
            if (gs.alive && gs.lines >= bandEnd) {
              localAlive = true;
            }
            slots[static_cast<size_t>(g)] = gs;
          }
          if (localAlive) {
            anyAliveAfterBand.store(true, std::memory_order_relaxed);
          }
        });

        if (bandEnd > prevEvictStart && prevEvictStart <= fhMax) {
          fhTb.adviseSlicesDontNeedBefore(prevEvictStart, std::min(fhMax + 1, bandEnd));
          prevEvictStart = std::min(fhMax + 1, bandEnd);
        }
        if (!anyAliveAfterBand.load(std::memory_order_relaxed)) {
          break;
        }
      }
      if (prevEvictStart <= fhMax) {
        fhTb.adviseSlicesDontNeedBefore(prevEvictStart, fhMax + 1);
      }
      fhTb.adviseLineRangeDontNeed(fhMin, fhMax);
      fhTb.clear();

      if (stopRequested()) {
        return stopExitCode();
      }

      RtCovAcc totAll(nC), tot210(nC), tot220(nC);
      for (int t = 0; t < poolThreads; ++t) {
        totAll.mergeFrom(accAll[static_cast<size_t>(t)]);
        tot210.mergeFrom(acc210[static_cast<size_t>(t)]);
        tot220.mergeFrom(acc220[static_cast<size_t>(t)]);
      }
      const double evalSec = std::chrono::duration<double>(Clock::now() - tEval).count();
      char titleBuf[160];
      snprintf(titleBuf, sizeof(titleBuf),
               "5b. Live Endgame L%d->%d Coverage (valid=%d/%d, fhMin=%d%s, seed=%llu)",
               a.startLine, a.terminalLines, nValid, a.evalEgGames, a.fhMinLine,
               spatialPtr != nullptr ? " +Spatial" : "",
               static_cast<unsigned long long>(a.evalEgSeed));
      const std::string refAll = (a.fhMinLine <= a.startLine)
                                     ? (fhSizeLbl + " FhTB")
                                     : (statSizeLbl + "/" + fhSizeLbl + " ActiveTB");
      printRtCoverageTable(rep, titleBuf, refAll, totAll, evalCuts, evalSec);
      if (tot210.moves > 0) {
        const std::string ref210 = (a.fhMinLine <= 210)
                                       ? (fhSizeLbl + " FhTB")
                                       : (statSizeLbl + "/" + fhSizeLbl + " ActiveTB");
        printRtCoverageTable(rep, "5c. Live Endgame Transition Decade (L210-219)", ref210, tot210,
                             evalCuts, evalSec);
      }
      if (tot220.moves > 0) {
        const std::string ref220 = (a.fhMinLine <= 220)
                                       ? (fhSizeLbl + " FhTB")
                                       : (statSizeLbl + "/" + fhSizeLbl + " ActiveTB");
        printRtCoverageTable(rep, "5d. Live Endgame Sell-Out Decade (L220-229)", ref220, tot220,
                             evalCuts, evalSec);
      }
    }
  }

  const std::string text = rep.str();
  fwrite(text.data(), 1, text.size(), stdout);
  fflush(stdout);

  if (!a.reportPath.empty()) {
    if (!writeTextAtomic(a.reportPath, text)) {
      return 1;
    }
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  das::pinAccelerateSingleThread();
  std::signal(SIGINT, handleSignal);
  std::signal(SIGTERM, handleSignal);

  CliArgs args;
  if (!parseArgs(argc, argv, args)) {
    return 1;
  }
  if (args.mode == "collect-l19") {
    return runCollectL19(args);
  }
  if (args.mode == "collect-eg") {
    return runCollectEg(args);
  }
  return runAnalyze(args);
}
