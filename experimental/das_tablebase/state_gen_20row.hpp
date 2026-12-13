#ifndef DAS_TABLEBASE_STATE_GEN_20ROW_HPP
#define DAS_TABLEBASE_STATE_GEN_20ROW_HPP

#include "core_20row.hpp"
#include "nnb_search_20row.hpp"
#include "nnue_20row.hpp"
#include "rt_nn_boundary_20row.hpp"
#include "tablebase_fh_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace das {

enum class BoardPriorityMode {
  Visits,
  NnError,
};

constexpr bool parseBoardPriorityMode(std::string_view s, BoardPriorityMode &out) noexcept {
  if (s == "visits") {
    out = BoardPriorityMode::Visits;
    return true;
  }
  if (s == "nn-error") {
    out = BoardPriorityMode::NnError;
    return true;
  }
  return false;
}

constexpr const char *boardPriorityModeName(BoardPriorityMode mode) noexcept {
  return (mode == BoardPriorityMode::NnError) ? "nn-error" : "visits";
}

enum class MergeMode {
  Pin,
  Compete,
};

constexpr bool parseMergeMode(std::string_view s, MergeMode &out) noexcept {
  if (s == "pin") {
    out = MergeMode::Pin;
    return true;
  }
  if (s == "compete") {
    out = MergeMode::Compete;
    return true;
  }
  return false;
}

constexpr const char *mergeModeName(MergeMode mode) noexcept {
  return (mode == MergeMode::Compete) ? "compete" : "pin";
}

// SoA open-addressing visit map: BoardKey -> uint32_t visits (20 B/slot, <=70% load factor).
class FlatVisitMap20 {
public:
  explicit FlatVisitMap20(size_t initialCap = 16384) { rehash(initialCap); }

  void clearAndRelease() noexcept {
    std::vector<BoardKey>().swap(keys_);
    std::vector<uint32_t>().swap(counts_);
    mask_ = 0;
    size_ = 0;
  }

  // Increments the visit count for `key` (saturated at UINT32_MAX) and returns the previous count.
  uint32_t increment(BoardKey key, uint32_t delta = 1U) {
    assert(key != EMPTY_KEY);
    if ((size_ + 1) * 10 > keys_.size() * 7) {
      rehash(std::max<size_t>(16, keys_.size() * 2));
    }
    size_t slot = static_cast<size_t>(hashBoardKeySlot(key)) & mask_;
    while (true) {
      const BoardKey cur = keys_[slot];
      if (cur == EMPTY_KEY) {
        keys_[slot] = key;
        counts_[slot] = delta;
        size_++;
        return 0U;
      }
      if (cur == key) {
        const uint32_t prev = counts_[slot];
        const uint64_t sum = static_cast<uint64_t>(prev) + delta;
        counts_[slot] = (sum > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(sum);
        return prev;
      }
      slot = (slot + 1) & mask_;
    }
  }

  size_t size() const noexcept { return size_; }

  template <typename Fn> void forEach(Fn &&fn) const {
    for (size_t i = 0; i < keys_.size(); ++i) {
      if (keys_[i] != EMPTY_KEY) {
        fn(keys_[i], counts_[i]);
      }
    }
  }

private:
  std::vector<BoardKey> keys_;
  std::vector<uint32_t> counts_;
  size_t mask_ = 0;
  size_t size_ = 0;

  void rehash(size_t newCap) {
    size_t cap = 16;
    while (cap < newCap) {
      cap <<= 1;
    }
    std::vector<BoardKey> nextKeys(cap, EMPTY_KEY);
    std::vector<uint32_t> nextCounts(cap, 0U);
    const size_t nextMask = cap - 1;
    for (size_t i = 0; i < keys_.size(); ++i) {
      if (keys_[i] != EMPTY_KEY) {
        size_t slot = static_cast<size_t>(hashBoardKeySlot(keys_[i])) & nextMask;
        while (nextKeys[slot] != EMPTY_KEY) {
          slot = (slot + 1) & nextMask;
        }
        nextKeys[slot] = keys_[i];
        nextCounts[slot] = counts_[i];
      }
    }
    keys_.swap(nextKeys);
    counts_.swap(nextCounts);
    mask_ = nextMask;
  }
};

// 64-way sharded concurrent visit counter using uncorrelated shard & slot hashes (safe to 50M+).
class ShardedVisitCounter20 {
public:
  static constexpr size_t NUM_SHARDS = 64;
  using ShardBuckets = std::array<std::vector<BoardKey>, NUM_SHARDS>;

  // Inserts a batch of keys. When `trackMinVisits > 0` and `crossedOut != nullptr`, replaces
  // `*crossedOut` with every key whose visit count transitions from `trackMinVisits - 1` to
  // `trackMinVisits` (at most once per unique key across the lifetime of the counter).
  // `shardStart` offsets shard traversal order per worker to avoid convoys during shard rehashes.
  void addBatch(const std::vector<BoardKey> &batch, ShardBuckets &byShard,
                uint32_t trackMinVisits = 0U, std::vector<BoardKey> *crossedOut = nullptr,
                size_t shardStart = 0U) {
    for (auto &b : byShard)
      b.clear();
    const bool track = (crossedOut != nullptr && trackMinVisits > 0U);
    if (crossedOut != nullptr)
      crossedOut->clear();
    for (BoardKey k : batch) {
      const size_t sh = static_cast<size_t>(hashBoardKeyShard(k)) & (NUM_SHARDS - 1);
      byShard[sh].push_back(k);
    }
    for (size_t idx = 0; idx < NUM_SHARDS; ++idx) {
      const size_t sh = (idx + shardStart) & (NUM_SHARDS - 1);
      if (byShard[sh].empty())
        continue;
      std::lock_guard<std::mutex> lk(shards_[sh].mu);
      for (BoardKey k : byShard[sh]) {
        const uint32_t prev = shards_[sh].map.increment(k, 1U);
        if (track && prev == trackMinVisits - 1U) {
          crossedOut->push_back(k);
        }
      }
    }
  }

  void addBatch(const std::vector<BoardKey> &batch, uint32_t trackMinVisits = 0U,
                std::vector<BoardKey> *crossedOut = nullptr, size_t shardStart = 0U) {
    ShardBuckets byShard;
    addBatch(batch, byShard, trackMinVisits, crossedOut, shardStart);
  }

  // Drains all shards into a flat vector while immediately releasing each shard's hash table.
  std::vector<std::pair<BoardKey, uint32_t>> drainAndRelease() {
    size_t total = 0;
    for (size_t sh = 0; sh < NUM_SHARDS; ++sh) {
      total += shards_[sh].map.size();
    }
    std::vector<std::pair<BoardKey, uint32_t>> out;
    out.reserve(total);
    for (size_t sh = 0; sh < NUM_SHARDS; ++sh) {
      shards_[sh].map.forEach([&](BoardKey k, uint32_t v) { out.emplace_back(k, v); });
      shards_[sh].map.clearAndRelease();
    }
    return out;
  }

private:
  struct alignas(128) Shard {
    std::mutex mu;
    FlatVisitMap20 map;
  };
  std::array<Shard, NUM_SHARDS> shards_;
};

struct StateGenConfig20 {
  RngMode rngMode = RngMode::Nes;
  int level = 19;
  InputSpeed inputSpeed = InputSpeed::Hz10;
  double gamma = 0.995;
  int numGames = 30000;
  int maxPiecesPerGame = 500;
  int maxLinesPerGame = 100; // 100 for L19, 130 for L18, 0 = uncapped
  uint64_t baseSeed = 10000000ULL;
  double epsilon = 0.12;  // 50/50 exploration split rate
  int exploreTopK = 6;    // Runner-up / frontier probe beam
  double outMargin = 0.6; // Partial-OUT safety margin during TB+NN rollouts
  // No-Next-Box Stage-1 2-ply expectimax on greedy allOut moves (0=off, K=top-K,
  // ALL_OUT_PLY2_ALL_MOVES=all legal moves). Ignored in Next-Box modes.
  int allOutPly2TopK = 0;
  uint32_t minVisits = 2; // Prune rare tail states below this count
  // Stop rollouts early once qualified boards (prior U {empty} + unique non-prior boards with
  // visits >= minVisits) reach N; numGames acts as the hard ceiling (0 = fixed-game deterministic
  // 1T == MT mode). When targetBoards > 0 with numThreads > 1, early stopping is asynchronous
  // across workers so exact games played and output set can vary slightly by thread count.
  size_t targetBoards = 0;
  size_t maxBoards = 5000000;    // Output cap (0 = unlimited)
  uint32_t siblingMinVisits = 4; // Expand core sibling replies on >= M-visit boards (0 = off)
  MergeMode mergeMode =
      MergeMode::Pin; // Pin: keep all prior boards; Compete: prior competes on score
  BoardPriorityMode priorityMode = BoardPriorityMode::Visits;
  double nnErrorWeight = 2.0;    // Multiplier weight on |E[V_tb] - E[V_nn]|
  double priorityErrCap = 3.0;   // Scaled for normalized Tetris-equivalents
  double frontierBoost = 2.0;    // Bonus for newly discovered out-of-TB frontier boards
  size_t protectedCore = 500000; // Top-K most-visited boards immune to nn-error eviction
  // Finite-horizon (--tb-fh) state generation parameters (gamma/maxLinesPerGame are stationary).
  int fhMinLine = -1;             // Optional FH recording start line (< 0 = fhTb.minLines())
  double guideStatEmptyVal = 0.0; // Optional E[V_stat(0, full)] for FH SRNNV001 / nn-error scale
  FhPrefixWarmupConfig20 prefix{};
  int numThreads = 1;
  bool verbose = true;
};

struct StateGenDistribution20 {
  double avgMaxHeight = 0.0;
  double pctHeightGe10 = 0.0;
  double pctHeightGe12 = 0.0;
  double pctHeightGe14 = 0.0;
  double pctWithHoles = 0.0;
};

inline StateGenDistribution20
computeStateSetDistribution20(const std::vector<BoardKey> &boards) noexcept {
  StateGenDistribution20 out{};
  if (boards.empty()) {
    return out;
  }
  uint64_t sumH = 0;
  uint64_t ge10 = 0;
  uint64_t ge12 = 0;
  uint64_t ge14 = 0;
  uint64_t withHoles = 0;
  for (const BoardKey k : boards) {
    const int h = boardKeyMaxHeight(k);
    sumH += static_cast<uint64_t>(h);
    if (h >= 10)
      ge10++;
    if (h >= 12)
      ge12++;
    if (h >= 14)
      ge14++;
    if (boardKeyNumHoles(k) > 0)
      withHoles++;
  }
  const double denom = static_cast<double>(boards.size());
  out.avgMaxHeight = static_cast<double>(sumH) / denom;
  out.pctHeightGe10 = 100.0 * static_cast<double>(ge10) / denom;
  out.pctHeightGe12 = 100.0 * static_cast<double>(ge12) / denom;
  out.pctHeightGe14 = 100.0 * static_cast<double>(ge14) / denom;
  out.pctWithHoles = 100.0 * static_cast<double>(withHoles) / denom;
  return out;
}

struct StateGenStats20 {
  int gamesPlayed = 0;
  bool targetBoardsReached = false;
  uint64_t totalMoves = 0;
  uint64_t inKeyMoves = 0;
  uint64_t ply2Moves = 0;
  size_t rawUniqueBoards = 0;
  size_t siblingBoardsAdded = 0;
  size_t outputBoards = 0;
  size_t priorRetained = 0;
  size_t newBoardsAdmitted = 0;
  // Kept TIER_SIBLING boards (core siblings with visits < minVisits, excluding Pin priors).
  size_t siblingFillersKept = 0;
  double elapsedSeconds = 0.0;
};

namespace detail {

// Batched prefetched binary search over a large sorted array of BoardKeys (avoids serial DRAM
// stalls and L1/L2 pollution when probing 10M–50M priorBoards).
inline size_t countNotInSortedPrior20(const std::vector<BoardKey> &prior,
                                      const std::vector<BoardKey> &keys) noexcept {
  const size_t n = prior.size();
  const BoardKey *data = prior.data();
  size_t added = 0;
  constexpr size_t B = 16;
  const size_t total = keys.size();
  for (size_t base = 0; base < total; base += B) {
    const size_t cnt = std::min(B, total - base);
    size_t lo[B], hi[B];
    BoardKey q[B];
    size_t active = 0;
    for (size_t j = 0; j < cnt; ++j) {
      const BoardKey k = keys[base + j];
      if (k == EMPTY_BOARD_KEY)
        continue;
      if (n == 0) {
        added++;
        continue;
      }
      q[active] = k;
      lo[active] = 0;
      hi[active] = n;
      active++;
    }
    if (active == 0)
      continue;
    while (true) {
      bool anyLeft = false;
      for (size_t j = 0; j < active; ++j) {
        if (lo[j] < hi[j]) {
          const size_t mid = lo[j] + ((hi[j] - lo[j]) >> 1);
          __builtin_prefetch(&data[mid], 0, 0);
          anyLeft = true;
        }
      }
      if (!anyLeft)
        break;
      for (size_t j = 0; j < active; ++j) {
        if (lo[j] < hi[j]) {
          const size_t mid = lo[j] + ((hi[j] - lo[j]) >> 1);
          if (data[mid] < q[j]) {
            lo[j] = mid + 1;
          } else {
            hi[j] = mid;
          }
        }
      }
    }
    for (size_t j = 0; j < active; ++j) {
      if (lo[j] >= n || data[lo[j]] != q[j]) {
        added++;
      }
    }
  }
  return added;
}

// Live rollout progress tracker & exact lower-bound counter on qualified output boards:
//   qualifiedCount = |priorBoards U {EMPTY_BOARD_KEY}| + unique non-prior keys reaching >=
//   minVisits.
// Because core-sibling expansion can only add boards, qualifiedCount <= exactCount before capping.
// Precondition: `prior` is strictly ascending and unique (as enforced by
// loadInputBoardKeysAnyFormat).
class LiveStateGenProgress20 {
public:
  LiveStateGenProgress20(const std::vector<BoardKey> &prior, const StateGenConfig20 &cfg,
                         std::chrono::steady_clock::time_point startTime)
      : priorBoards_(&prior), trackMinVisits_(std::max<uint32_t>(1U, cfg.minVisits)),
        targetBoards_(cfg.targetBoards), maxGames_(cfg.numGames), t0_(startTime) {
    assert(std::adjacent_find(prior.begin(), prior.end(),
                              [](const BoardKey &a, const BoardKey &b) { return !(a < b); })
           == prior.end());
    const bool hasEmpty = std::binary_search(prior.begin(), prior.end(), EMPTY_BOARD_KEY);
    baseCount_ = prior.size() + (hasEmpty ? 0U : 1U);
    if (targetBoards_ > 0U) {
      const size_t rem = (targetBoards_ > baseCount_) ? (targetBoards_ - baseCount_) : 0U;
      // Keep 16K batches at >=500K targets (negligible overshoot, minimal rehash lock frequency),
      // 4K for medium targets, and per-game flush for tiny targets (<10K remaining).
      flushBatchSize_ = (targetBoards_ >= 500000U) ? 16384U : 4096U;
      flushEachGame_ = (rem > 0U && rem < 10000U);
      if (baseCount_ >= targetBoards_) {
        targetReached_.store(true, std::memory_order_release);
      }
    }
    if (cfg.verbose && maxGames_ >= 20000) {
      progressInterval_ = (maxGames_ >= 200000) ? 50000 : 10000;
    }
    // Only pay priorBoards lookup overhead when targetBoards early-stop or progress printing needs
    // it.
    effectiveTrackMinVisits_ = (targetBoards_ > 0U || progressInterval_ > 0) ? trackMinVisits_ : 0U;
  }

  LiveStateGenProgress20(std::vector<BoardKey> &&, const StateGenConfig20 &,
                         std::chrono::steady_clock::time_point) = delete;

  uint32_t effectiveTrackMinVisits() const noexcept { return effectiveTrackMinVisits_; }
  size_t flushBatchSize() const noexcept { return flushBatchSize_; }
  bool flushEachGame() const noexcept { return flushEachGame_; }
  int gamesCompleted() const noexcept { return gamesCompleted_.load(std::memory_order_relaxed); }
  uint64_t totalMoves() const noexcept { return liveMoves_.load(std::memory_order_relaxed); }
  bool targetReached() const noexcept {
    return targetBoards_ > 0U && targetReached_.load(std::memory_order_acquire);
  }

  void recordCrossed(const std::vector<BoardKey> &crossed) {
    if (crossed.empty() || priorBoards_ == nullptr)
      return;
    const size_t added = countNotInSortedPrior20(*priorBoards_, crossed);
    if (added > 0) {
      const size_t total =
          baseCount_ + newQualified_.fetch_add(added, std::memory_order_relaxed) + added;
      if (targetBoards_ > 0U
          && total >= targetBoards_
          && !targetReached_.load(std::memory_order_relaxed)) {
        targetReached_.store(true, std::memory_order_release);
      }
    }
  }

  void onGameFinished(uint64_t gameMoves) {
    const uint64_t totMoves =
        liveMoves_.fetch_add(gameMoves, std::memory_order_relaxed) + gameMoves;
    const int done = gamesCompleted_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (progressInterval_ > 0 && (done % progressInterval_) == 0) {
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
      const size_t nq = newQualified_.load(std::memory_order_relaxed);
      const size_t qual = baseCount_ + nq;
      if (targetBoards_ > 0U) {
        printf("  [gen] games=%d/%d | moves=%.2fM | qualified=%zu/%zu (new=%zu) | %.1fs\n", done,
               maxGames_, static_cast<double>(totMoves) / 1e6, qual, targetBoards_, nq, elapsed);
      } else {
        printf("  [gen] games=%d/%d | moves=%.2fM | qualified=%zu (new=%zu) | %.1fs\n", done,
               maxGames_, static_cast<double>(totMoves) / 1e6, qual, nq, elapsed);
      }
      fflush(stdout);
    }
  }

private:
  // Read-only config published before worker pool start.
  const std::vector<BoardKey> *priorBoards_ = nullptr;
  uint32_t trackMinVisits_ = 1U;
  uint32_t effectiveTrackMinVisits_ = 0U;
  size_t baseCount_ = 1U;
  size_t targetBoards_ = 0U;
  size_t flushBatchSize_ = 16384U;
  bool flushEachGame_ = false;
  int maxGames_ = 0;
  int progressInterval_ = 0;
  std::chrono::steady_clock::time_point t0_{};

  // Isolate read-mostly stop flag and write-hot counters on separate cache lines.
  alignas(128) std::atomic<bool> targetReached_{false};
  alignas(128) std::atomic<size_t> newQualified_{0};
  alignas(128) std::atomic<int> gamesCompleted_{0};
  alignas(128) std::atomic<uint64_t> liveMoves_{0};
};

// Per-worker helper encapsulating visit batching, threshold tracking, and game-completion progress.
class VisitBatchRecorder20 {
public:
  VisitBatchRecorder20(ShardedVisitCounter20 &counter, LiveStateGenProgress20 &progress, int tid)
      : counter_(counter), progress_(progress), trackMinVisits_(progress.effectiveTrackMinVisits()),
        flushBatchSize_(progress.flushBatchSize()), flushEachGame_(progress.flushEachGame()),
        shardStart_((static_cast<size_t>(std::max(0, tid)) * 11U)
                    & (ShardedVisitCounter20::NUM_SHARDS - 1U)) {
    batch_.reserve(flushBatchSize_);
    if (trackMinVisits_ > 0U) {
      crossed_.reserve(flushBatchSize_);
    }
  }

  bool shouldStop() const noexcept { return progress_.targetReached(); }

  // Records a board visit without incrementing per-game move counters (used by lockstep-band FH
  // rollouts that accumulate move counts on each GameSlot and call progress.onGameFinished once
  // per game at mega-batch completion).
  void recordBoard(bool hasKey, BoardKey key) {
    if (hasKey) {
      batch_.push_back(key);
      inKeyMoves_++;
      if (batch_.size() >= flushBatchSize_) {
        flush();
      }
    }
  }

  void recordStep(bool hasKey, BoardKey key) {
    recordBoard(hasKey, key);
    gameMoves_++;
  }

  void finishGame() {
    if (flushEachGame_) {
      flush();
    }
    progress_.onGameFinished(gameMoves_);
    gameMoves_ = 0;
  }

  void flush() {
    if (batch_.empty())
      return;
    counter_.addBatch(batch_, byShard_, trackMinVisits_, trackMinVisits_ > 0U ? &crossed_ : nullptr,
                      shardStart_);
    batch_.clear();
    if (trackMinVisits_ > 0U) {
      progress_.recordCrossed(crossed_);
    }
  }

  uint64_t inKeyMoves() const noexcept { return inKeyMoves_; }

private:
  ShardedVisitCounter20 &counter_;
  LiveStateGenProgress20 &progress_;
  uint32_t trackMinVisits_;
  size_t flushBatchSize_;
  bool flushEachGame_;
  size_t shardStart_;
  std::vector<BoardKey> batch_;
  std::vector<BoardKey> crossed_;
  ShardedVisitCounter20::ShardBuckets byShard_;
  uint64_t gameMoves_ = 0;
  uint64_t inKeyMoves_ = 0;
};

// Pairwise set_union frees thread vectors incrementally, avoiding concat RAM spikes at 20M-50M.
inline std::vector<BoardKey> mergeSortedKeyVectors(std::vector<std::vector<BoardKey>> &perThread) {
  while (perThread.size() > 1) {
    std::vector<std::vector<BoardKey>> nextLevel;
    nextLevel.reserve((perThread.size() + 1) / 2);
    for (size_t i = 0; i < perThread.size(); i += 2) {
      if (i + 1 == perThread.size()) {
        nextLevel.push_back(std::move(perThread[i]));
      } else {
        std::vector<BoardKey> u;
        u.reserve(std::max(perThread[i].size(), perThread[i + 1].size()));
        std::set_union(perThread[i].begin(), perThread[i].end(), perThread[i + 1].begin(),
                       perThread[i + 1].end(), std::back_inserter(u));
        std::vector<BoardKey>().swap(perThread[i]);
        std::vector<BoardKey>().swap(perThread[i + 1]);
        nextLevel.push_back(std::move(u));
      }
    }
    perThread.swap(nextLevel);
  }
  return perThread.empty() ? std::vector<BoardKey>{} : std::move(perThread[0]);
}

template <typename TbType> struct StateGenTbTraits {
  static constexpr bool isSupported = false;
  static constexpr bool isRt = false;
  static constexpr bool isFh = false;
  static constexpr bool isNnb = false;
};

template <> struct StateGenTbTraits<IndexedDasTablebase> {
  static constexpr bool isSupported = true;
  static constexpr bool isRt = false;
  static constexpr bool isFh = false;
  static constexpr bool isNnb = false;
};

template <> struct StateGenTbTraits<IndexedDasRtTablebase> {
  static constexpr bool isSupported = true;
  static constexpr bool isRt = true;
  static constexpr bool isFh = false;
  static constexpr bool isNnb = false;
};

template <> struct StateGenTbTraits<IndexedFhDasTablebase> {
  static constexpr bool isSupported = true;
  static constexpr bool isRt = false;
  static constexpr bool isFh = true;
  static constexpr bool isNnb = false;
};

template <> struct StateGenTbTraits<IndexedNnbTablebase> {
  static constexpr bool isSupported = true;
  static constexpr bool isRt = false;
  static constexpr bool isFh = false;
  static constexpr bool isNnb = true;
};

// Collects unique greedy TB + NN sibling children on core boards (visits >= siblingMinVisits)
// with geometric per-worker dedup watermarks and pairwise set_union to prevent RAM spikes & O(N^2).
// Supports IndexedDasTablebase (SRTBV003) and IndexedNnbTablebase (SRTBN002).
template <typename TbType = IndexedDasTablebase>
inline std::vector<BoardKey>
expandCoreSiblings20(const std::vector<std::pair<BoardKey, uint32_t>> &rawEntries,
                     const StateGenConfig20 &cfg, const TbType *fastTb, const TinyDasNet *nn) {
  static_assert(std::is_same_v<TbType, IndexedDasTablebase>
                    || std::is_same_v<TbType, IndexedNnbTablebase>,
                "expandCoreSiblings20 supports IndexedDasTablebase or IndexedNnbTablebase");
  if (cfg.siblingMinVisits == 0) {
    return {};
  }
  constexpr bool IS_NNB_TB = StateGenTbTraits<TbType>::isNnb;
  const bool tbActive = (fastTb != nullptr && fastTb->isLoaded());
  const bool nnActive = (nn != nullptr
                         && nn->isLoaded()
                         && !nn->isFiniteHorizon()
                         && nn->playMode == (IS_NNB_TB ? PlayMode::NoNextBox : PlayMode::NextBox));
  if (!tbActive && !nnActive) {
    return {};
  }

  assert(rawEntries.size() <= std::numeric_limits<uint32_t>::max());
  std::vector<uint32_t> coreIdx;
  for (size_t i = 0; i < rawEntries.size(); ++i) {
    if (rawEntries[i].second >= cfg.siblingMinVisits) {
      coreIdx.push_back(static_cast<uint32_t>(i));
    }
  }
  if (coreIdx.empty()) {
    return {};
  }

  const int threads = std::max(1, cfg.numThreads);
  const int gravity = getGravity20(cfg.level);
  const double gamma = tbActive ? fastTb->gamma() : cfg.gamma;
  const DiscountMode discMode = tbActive ? fastTb->discountMode() : DiscountMode::PerPiece;
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discMode);
  constexpr size_t LOCAL_DEDUP_STEP = 1000000;
  constexpr size_t MAX_DEDUP_STEP = 2000000;

  std::vector<std::vector<BoardKey>> perThread(static_cast<size_t>(threads));
  std::atomic<size_t> nextPos{0};

  runWorkerPool(threads, coreIdx.size(), 256, [&](int tid) {
    // Stack-local accumulation eliminates cache-line false sharing across worker threads.
    std::vector<BoardKey> local;
    size_t nextDedupAt = LOCAL_DEDUP_STEP;
    PlacementList pl;
    uint16_t afterRows[BOARD_ROWS];
    float childRow[NUM_PIECES];
    std::vector<ScoredNnbMove20> scoredNnb;
    if constexpr (IS_NNB_TB) {
      if (nnActive) {
        scoredNnb.reserve(MAX_PLACEMENTS);
      }
    }

    while (true) {
      const size_t start = nextPos.fetch_add(256, std::memory_order_relaxed);
      if (start >= coreIdx.size())
        break;
      const size_t end = std::min(coreIdx.size(), start + 256);

      for (size_t idx = start; idx < end; ++idx) {
        const BoardKey parentKey = rawEntries[coreIdx[idx]].first;
        const Board20 board = Board20::fromKey(parentKey);
        const TuckSetupInfo tucks = computeTuckSetupInfo(board);

        if constexpr (IS_NNB_TB) {
          (void)disc;
          (void)afterRows;
          (void)childRow;
          const HybridNnbOptions20 opts{/*gateNonKeyToZero=*/true, &tucks};
          for (int c = 0; c < NUM_PIECES; ++c) {
            const auto ch = chooseHybridNnbMove20(
                board, c, gravity, gamma, discMode, tbActive ? fastTb : nullptr,
                nnActive ? nn : nullptr, cfg.outMargin, pl, opts, nnActive ? &scoredNnb : nullptr);
            if (!ch.hasMove) {
              continue;
            }
            if (ch.fitsKey) {
              local.push_back(ch.afterKey);
            }
            if (nnActive && !scoredNnb.empty()) {
              double bestOutQ = -std::numeric_limits<double>::infinity();
              BoardKey bestOutKey = EMPTY_KEY;
              for (const auto &mv : scoredNnb) {
                if (!mv.inTb && mv.fitsKey && mv.qAllOut > bestOutQ) {
                  bestOutQ = mv.qAllOut;
                  bestOutKey = mv.afterKey;
                }
              }
              if (bestOutKey != EMPTY_KEY && (!ch.fitsKey || bestOutKey != ch.afterKey)) {
                local.push_back(bestOutKey);
              }
            }
          }
        } else {
          for (int c = 0; c < NUM_PIECES; ++c) {
            findPlacements(board, tucks, c, gravity, pl, cfg.inputSpeed);
            if (pl.count == 0)
              continue;

            bool anyInTb = false;
            double bestTbQ[NUM_PIECES] = {};
            BoardKey bestTbKey[NUM_PIECES];
            for (int n = 0; n < NUM_PIECES; ++n)
              bestTbKey[n] = EMPTY_KEY;

            bool haveNnBest = false;
            double bestNnQ = -std::numeric_limits<double>::infinity();
            BoardKey bestNnKey = EMPTY_KEY;

            for (int m = 0; m < pl.count; ++m) {
              const CompactPlacement &p = pl.data[m];
              const uint8_t lc = applyPlacement20(board, c, p.rot, p.x, p.y, afterRows);
              const int startRow =
                  (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                   static_cast<int>(p.y)))
                            : 0;
              BoardKey childKey;
              if (!encodeBoardKey(afterRows, childKey, startRow)) {
                continue;
              }
              const double rew = REWARD_NORM_TETRIS[lc];
              const double dFac = disc.f[lc];
              if (tbActive && fastTb->lookup(childKey, childRow)) {
                anyInTb = true;
                for (int n = 0; n < NUM_PIECES; ++n) {
                  const double q = rew + dFac * static_cast<double>(childRow[n]);
                  if (bestTbKey[n] == EMPTY_KEY || q > bestTbQ[n]) {
                    bestTbQ[n] = q;
                    bestTbKey[n] = childKey;
                  }
                }
              }
              if (nnActive) {
                const double qNn =
                    rew + dFac * nn->evalNextPieceExpected(afterRows, cfg.rngMode, c);
                if (!haveNnBest || qNn > bestNnQ) {
                  haveNnBest = true;
                  bestNnQ = qNn;
                  bestNnKey = childKey;
                }
              }
            }

            BoardKey emitted[NUM_PIECES + 1];
            int emitCnt = 0;
            if (haveNnBest && bestNnKey != EMPTY_KEY) {
              emitted[emitCnt++] = bestNnKey;
              local.push_back(bestNnKey);
            }
            if (anyInTb) {
              for (int n = 0; n < NUM_PIECES; ++n) {
                const BoardKey k = bestTbKey[n];
                if (k != EMPTY_KEY
                    && std::find(emitted, emitted + emitCnt, k) == emitted + emitCnt) {
                  emitted[emitCnt++] = k;
                  local.push_back(k);
                }
              }
            }
          }
        }

        if (local.size() >= nextDedupAt) {
          std::sort(local.begin(), local.end());
          local.erase(std::unique(local.begin(), local.end()), local.end());
          nextDedupAt =
              local.size() + std::min(std::max(LOCAL_DEDUP_STEP, local.size()), MAX_DEDUP_STEP);
        }
      }
    }
    std::sort(local.begin(), local.end());
    local.erase(std::unique(local.begin(), local.end()), local.end());
    perThread[static_cast<size_t>(tid)] = std::move(local);
  });

  std::vector<uint32_t>().swap(coreIdx);
  return mergeSortedKeyVectors(perThread);
}

struct PrioritizedBoard20 {
  static constexpr uint8_t TIER_EMPTY = 0;
  static constexpr uint8_t TIER_PRIOR = 1;
  static constexpr uint8_t TIER_CORE = 2;
  static constexpr uint8_t TIER_SCORED = 3;
  static constexpr uint8_t TIER_SIBLING = 4;
  static constexpr uint8_t TIER_PRIOR_FILLER = 5;

  BoardKey key;
  double score;
  uint32_t visits;
  uint8_t tier;
};
static_assert(sizeof(PrioritizedBoard20) == 32,
              "PrioritizedBoard20 should stay packed at 32 bytes");

inline int resolveRtDasBuckets(const IndexedDasRtTablebase *rtTb, const TinyDasNet *nn) noexcept {
  if (rtTb != nullptr && rtTb->isLoaded()) {
    return rtTb->numDasBuckets();
  }
  if (nn != nullptr && nn->isLoaded() && nn->numDasBuckets() >= 2) {
    return nn->numDasBuckets();
  }
  return MAX_DAS_BUCKETS;
}

// Linear two-pointer count of elements common to two strictly sorted BoardKey arrays.
inline size_t countSortedIntersection20(const std::vector<BoardKey> &a,
                                        const std::vector<BoardKey> &b) noexcept {
  size_t i = 0;
  size_t j = 0;
  size_t common = 0;
  while (i < a.size() && j < b.size()) {
    if (a[i] < b[j]) {
      ++i;
    } else if (b[j] < a[i]) {
      ++j;
    } else {
      ++common;
      ++i;
      ++j;
    }
  }
  return common;
}

// Deterministic 3-way merge (rawEntries + priorBoards + coreSiblings), prioritized eviction under
// maxBoards, and strict ascending sort. Thread-count invariant (1T == MT).
// Supports IndexedDasTablebase (SRTBV003), IndexedDasRtTablebase (SRTBV004),
// IndexedFhDasTablebase (SRTBS001), and IndexedNnbTablebase (SRTBN002).
template <typename TbType = IndexedDasTablebase>
inline std::vector<BoardKey>
mergeFilterAndCap20(std::vector<std::pair<BoardKey, uint32_t>> &rawEntries,
                    const std::vector<BoardKey> &priorBoards, std::vector<BoardKey> &coreSiblings,
                    const StateGenConfig20 &cfg, const TbType *fastTb, const TinyDasNet *nn,
                    int fhScoreLine = -1, double fhStatScale = 0.0,
                    size_t *siblingFillersKeptOut = nullptr) {
  static_assert(StateGenTbTraits<TbType>::isSupported,
                "mergeFilterAndCap20 supports IndexedDasTablebase, IndexedDasRtTablebase, "
                "IndexedFhDasTablebase, or IndexedNnbTablebase");
  if (siblingFillersKeptOut != nullptr) {
    *siblingFillersKeptOut = 0;
  }
  std::sort(rawEntries.begin(), rawEntries.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });

  // Pass 1: count exact filtered union size so items.reserve never over-allocates at 20M-50M.
  size_t exactCount = 0;
  bool sawEmpty = false;
  {
    size_t ir = 0, ip = 0, is = 0;
    while (ir < rawEntries.size() || ip < priorBoards.size() || is < coreSiblings.size()) {
      BoardKey cur = EMPTY_KEY;
      if (ir < rawEntries.size() && rawEntries[ir].first < cur)
        cur = rawEntries[ir].first;
      if (ip < priorBoards.size() && priorBoards[ip] < cur)
        cur = priorBoards[ip];
      if (is < coreSiblings.size() && coreSiblings[is] < cur)
        cur = coreSiblings[is];

      uint32_t visits = 0;
      bool inPrior = false, inSib = false;
      if (ir < rawEntries.size() && rawEntries[ir].first == cur) {
        visits = rawEntries[ir].second;
        ir++;
      }
      if (ip < priorBoards.size() && priorBoards[ip] == cur) {
        inPrior = true;
        ip++;
      }
      if (is < coreSiblings.size() && coreSiblings[is] == cur) {
        inSib = true;
        is++;
      }
      const bool isEmptyBoard = (cur == EMPTY_BOARD_KEY);
      if (isEmptyBoard)
        sawEmpty = true;
      if (!isEmptyBoard && !inPrior && !inSib && visits < cfg.minVisits)
        continue;
      exactCount++;
    }
    if (!sawEmpty)
      exactCount++;
  }

  // Fast path: when no eviction is required, emit sorted BoardKeys directly without allocating the
  // 32 B/item PrioritizedBoard20 buffer or re-sorting.
  if (cfg.maxBoards == 0 || exactCount <= cfg.maxBoards) {
    std::vector<BoardKey> out;
    out.reserve(exactCount);
    if (!sawEmpty) {
      out.push_back(EMPTY_BOARD_KEY);
    }
    size_t ir = 0, ip = 0, is = 0;
    while (ir < rawEntries.size() || ip < priorBoards.size() || is < coreSiblings.size()) {
      BoardKey cur = EMPTY_KEY;
      if (ir < rawEntries.size() && rawEntries[ir].first < cur)
        cur = rawEntries[ir].first;
      if (ip < priorBoards.size() && priorBoards[ip] < cur)
        cur = priorBoards[ip];
      if (is < coreSiblings.size() && coreSiblings[is] < cur)
        cur = coreSiblings[is];

      uint32_t visits = 0;
      bool inPrior = false, inSib = false;
      if (ir < rawEntries.size() && rawEntries[ir].first == cur) {
        visits = rawEntries[ir].second;
        ir++;
      }
      if (ip < priorBoards.size() && priorBoards[ip] == cur) {
        inPrior = true;
        ip++;
      }
      if (is < coreSiblings.size() && coreSiblings[is] == cur) {
        inSib = true;
        is++;
      }
      const bool isEmptyBoard = (cur == EMPTY_BOARD_KEY);
      if (!isEmptyBoard && !inPrior && !inSib && visits < cfg.minVisits)
        continue;
      if (!isEmptyBoard
          && !(inPrior && cfg.mergeMode == MergeMode::Pin)
          && inSib
          && visits < cfg.minVisits
          && siblingFillersKeptOut != nullptr) {
        (*siblingFillersKeptOut)++;
      }
      out.push_back(cur);
    }
    std::vector<std::pair<BoardKey, uint32_t>>().swap(rawEntries);
    std::vector<BoardKey>().swap(coreSiblings);
    return out;
  }

  std::vector<PrioritizedBoard20> items;
  items.reserve(exactCount);
  sawEmpty = false;
  size_t visitedScoredCount = 0;
  size_t nonScoredCount = 0;
  size_t nonSiblingCount = 0;
  size_t nonFillerCount = 0;
  {
    size_t ir = 0, ip = 0, is = 0;
    while (ir < rawEntries.size() || ip < priorBoards.size() || is < coreSiblings.size()) {
      BoardKey cur = EMPTY_KEY;
      if (ir < rawEntries.size() && rawEntries[ir].first < cur)
        cur = rawEntries[ir].first;
      if (ip < priorBoards.size() && priorBoards[ip] < cur)
        cur = priorBoards[ip];
      if (is < coreSiblings.size() && coreSiblings[is] < cur)
        cur = coreSiblings[is];

      uint32_t visits = 0;
      bool inPrior = false, inSib = false;
      if (ir < rawEntries.size() && rawEntries[ir].first == cur) {
        visits = rawEntries[ir].second;
        ir++;
      }
      if (ip < priorBoards.size() && priorBoards[ip] == cur) {
        inPrior = true;
        ip++;
      }
      if (is < coreSiblings.size() && coreSiblings[is] == cur) {
        inSib = true;
        is++;
      }
      const bool isEmptyBoard = (cur == EMPTY_BOARD_KEY);
      if (isEmptyBoard)
        sawEmpty = true;
      if (!isEmptyBoard && !inPrior && !inSib && visits < cfg.minVisits)
        continue;

      uint8_t tier = PrioritizedBoard20::TIER_SCORED;
      if (isEmptyBoard) {
        tier = PrioritizedBoard20::TIER_EMPTY;
      } else if (inPrior && cfg.mergeMode == MergeMode::Pin) {
        tier = PrioritizedBoard20::TIER_PRIOR;
      } else if (inSib && visits < cfg.minVisits) {
        // Core siblings below minVisits rank strictly below real visited boards (and above stale
        // unvisited prior boards in Compete mode) so 0/1-visit frontier siblings can never evict
        // real visits >= minVisits boards.
        tier = PrioritizedBoard20::TIER_SIBLING;
      } else if (inPrior && !inSib && visits == 0U && cfg.mergeMode == MergeMode::Compete) {
        // Stale unvisited prior boards rank below all current-round visited boards and core
        // siblings, backfilling remaining slots up to maxBoards so the state set never shrinks.
        tier = PrioritizedBoard20::TIER_PRIOR_FILLER;
      }
      if (tier < PrioritizedBoard20::TIER_SCORED) {
        nonScoredCount++;
      }
      if (tier < PrioritizedBoard20::TIER_SIBLING) {
        nonSiblingCount++;
      }
      if (tier < PrioritizedBoard20::TIER_PRIOR_FILLER) {
        nonFillerCount++;
      }
      if (tier == PrioritizedBoard20::TIER_SCORED && visits > 0U) {
        visitedScoredCount++;
      }
      items.push_back({cur, static_cast<double>(visits), visits, tier});
    }
    if (!sawEmpty) {
      items.push_back({EMPTY_BOARD_KEY, 0.0, 0U, PrioritizedBoard20::TIER_EMPTY});
      nonScoredCount++;
      nonSiblingCount++;
      nonFillerCount++;
    }
  }
  // Free rawEntries & coreSiblings immediately to keep peak RAM tight.
  std::vector<std::pair<BoardKey, uint32_t>>().swap(rawEntries);
  std::vector<BoardKey>().swap(coreSiblings);

  // Promote top `protectedCore` highest-visit TIER_SCORED boards (with visits > 0) to TIER_CORE.
  if (cfg.priorityMode == BoardPriorityMode::NnError
      && cfg.protectedCore > 0
      && visitedScoredCount > 0U) {
    assert(items.size() <= std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> eligible;
    eligible.reserve(visitedScoredCount);
    for (size_t i = 0; i < items.size(); ++i) {
      if (items[i].tier == PrioritizedBoard20::TIER_SCORED && items[i].visits > 0U) {
        eligible.push_back(static_cast<uint32_t>(i));
      }
    }
    const size_t kCore = std::min(cfg.protectedCore, eligible.size());
    if (kCore > 0) {
      auto byVisits = [&](uint32_t a, uint32_t b) noexcept {
        if (items[a].visits != items[b].visits)
          return items[a].visits > items[b].visits;
        return items[a].key < items[b].key;
      };
      if (kCore < eligible.size()) {
        std::nth_element(eligible.begin(), eligible.begin() + static_cast<std::ptrdiff_t>(kCore),
                         eligible.end(), byVisits);
      }
      for (size_t i = 0; i < kCore; ++i) {
        items[eligible[i]].tier = PrioritizedBoard20::TIER_CORE;
      }
      nonScoredCount += kCore;
    }
  }

  // Score only the single boundary tier actually being cut by maxBoards (skipping NN scoring
  // altogether if maxBoards lands cleanly on an exact tier boundary):
  //   - nonScoredCount < maxBoards && nonSiblingCount > maxBoards => cut inside TIER_SCORED
  //   - nonSiblingCount < maxBoards && nonFillerCount > maxBoards => cut inside TIER_SIBLING
  //   - nonFillerCount < maxBoards                                => cut inside TIER_PRIOR_FILLER
  // Deterministic per-item pure function.
  // For SRTBV004, nn-error averages |E_c[V_tb(b, c, k)] - E_c[V_nn(b, c, k)]| across DAS buckets k.
  // For SRTBS001, nn-error evaluates slice `fhScoreLine`, compares normalized V_tb / E[V(0, L)] vs.
  // V_nn, and scales into Tetris-equivalents so --nn-error-weight / --err-cap stay scale-matched.
  // For SRTBN002, nn-error compares |E[V_tb(b, prev)] - E[V_nn(b, prev)]| under fastTb->rngMode().
  constexpr bool IS_RT_TB = StateGenTbTraits<TbType>::isRt;
  constexpr bool IS_FH_TB = StateGenTbTraits<TbType>::isFh;
  constexpr bool IS_NNB_TB = StateGenTbTraits<TbType>::isNnb;
  const bool tbActive = (fastTb != nullptr && fastTb->isLoaded());
  const bool scoreScored = (nonScoredCount < cfg.maxBoards && nonSiblingCount > cfg.maxBoards);
  const bool scoreSibling = (nonSiblingCount < cfg.maxBoards && nonFillerCount > cfg.maxBoards);
  const bool scoreFiller = (nonFillerCount < cfg.maxBoards);
  const int rtK = [&]() {
    if constexpr (IS_RT_TB) {
      return resolveRtDasBuckets(fastTb, nn);
    } else if constexpr (IS_FH_TB) {
      return tbActive ? fastTb->numDasBuckets() : resolveRtDasBuckets(nullptr, nn);
    } else {
      return 1;
    }
  }();
  // Approximate L19 stationary E[V_stat(0, full)] used to keep normalized [0, 1] FH errors on
  // the same dimensionless scale as stationary --nn-error-weight / --err-cap defaults.
  static constexpr double FH_DEFAULT_STAT_EMPTY_SCALE = 6.64;
  double fhEmptyRef = 0.0;
  double fhNnDenom = 1.0;
  double fhErrScale = FH_DEFAULT_STAT_EMPTY_SCALE;
  float fhScoreHorizon[NN_HORIZON_DIM] = {};
  bool fhNnIsHorizon = false;
  if constexpr (IS_FH_TB) {
    if (tbActive && fastTb->hasLineCount(fhScoreLine)) {
      const double ev = fastTb->emptyBoardValueAt(fhScoreLine);
      if (std::isfinite(ev) && ev > 0.0) {
        fhEmptyRef = ev;
      }
      fillFhHorizonFeatures(fhScoreLine, fastTb->terminalLines(), fhScoreHorizon);
    }
    if (nn != nullptr && nn->isLoaded()) {
      fhNnIsHorizon = nn->isFiniteHorizon();
      if (nn->isFhRawPoints) {
        fhNnDenom = (fhEmptyRef > 0.0) ? (fhEmptyRef / FH_POINT_UNIT) : 1.0;
        fhErrScale = (std::isfinite(fhStatScale) && fhStatScale > 0.0)
                         ? fhStatScale
                         : FH_DEFAULT_STAT_EMPTY_SCALE;
      } else if (fhNnIsHorizon) {
        fhNnDenom = 1.0;
        fhErrScale = (std::isfinite(fhStatScale) && fhStatScale > 0.0)
                         ? fhStatScale
                         : FH_DEFAULT_STAT_EMPTY_SCALE;
      } else {
        const double st = (std::isfinite(fhStatScale) && fhStatScale > 0.0)
                              ? fhStatScale
                              : evalNnEmptyBoardExpectedRt(*nn, rtK, cfg.rngMode);
        fhNnDenom = (std::isfinite(st) && st > 0.0) ? st : 0.0;
        fhErrScale = fhNnDenom;
      }
    }
  } else {
    (void)fhScoreLine;
    (void)fhStatScale;
  }
  const bool useNnErr = [&]() {
    if (cfg.priorityMode != BoardPriorityMode::NnError || nn == nullptr || !nn->isLoaded()) {
      return false;
    }
    if constexpr (IS_RT_TB) {
      return !nn->isFiniteHorizon() && nnSupportsDasBuckets(*nn, rtK);
    } else if constexpr (IS_FH_TB) {
      if (!nnSupportsDasBuckets(*nn, rtK) || !(fhNnDenom > 0.0)) {
        return false;
      }
      return !tbActive || (fhEmptyRef > 0.0);
    } else if constexpr (IS_NNB_TB) {
      return nn->playMode == PlayMode::NoNextBox && !nn->isFiniteHorizon();
    } else {
      return nn->playMode == PlayMode::NextBox && !nn->isFiniteHorizon();
    }
  }();
  if (useNnErr && (scoreScored || scoreSibling || scoreFiller)) {
    const uint8_t targetTier = scoreScored    ? PrioritizedBoard20::TIER_SCORED
                               : scoreSibling ? PrioritizedBoard20::TIER_SIBLING
                                              : PrioritizedBoard20::TIER_PRIOR_FILLER;
    if constexpr (IS_FH_TB) {
      if (tbActive) {
        fastTb->adviseLineRangeWillNeed(fhScoreLine, fhScoreLine);
      }
    }
    const int threads = std::max(1, cfg.numThreads);
    std::atomic<size_t> nextIdx{0};
    runWorkerPool(threads, items.size(), 4096, [&](int /*tid*/) {
      float tbRow[MAX_RT_VALUES_PER_BOARD];
      float nnRow[MAX_RT_VALUES_PER_BOARD];
      uint16_t rows[BOARD_ROWS];
      while (true) {
        const size_t s = nextIdx.fetch_add(1024, std::memory_order_relaxed);
        if (s >= items.size())
          break;
        const size_t e = std::min(items.size(), s + 1024);
        for (size_t i = s; i < e; ++i) {
          if constexpr (IS_FH_TB) {
            if (tbActive && i + 8 < e && items[i + 8].tier == targetTier) {
              fastTb->flatIndex().prefetch(items[i + 8].key);
            }
          } else if constexpr (IS_NNB_TB) {
            if (tbActive && i + 8 < e && items[i + 8].tier == targetTier) {
              fastTb->prefetchKey(items[i + 8].key);
            }
          }
          if (items[i].tier != targetTier) {
            continue;
          }
          // Weight 0-visit siblings at 0.5 so 1-visit siblings strictly outscore 0-visit siblings
          // when error/frontier status is equal.
          const double vCount = (scoreSibling && items[i].visits == 0U)
                                    ? 0.5
                                    : static_cast<double>(std::max<uint32_t>(1U, items[i].visits));
          uint32_t nnbId = INVALID_BOARD_ID;
          const bool hitTb = [&]() {
            if (!tbActive) {
              return false;
            }
            if constexpr (IS_FH_TB) {
              return fastTb->lookupSlice(fhScoreLine, items[i].key, tbRow);
            } else if constexpr (IS_NNB_TB) {
              nnbId = fastTb->findBoardId(items[i].key);
              return nnbId != INVALID_BOARD_ID;
            } else {
              return fastTb->lookup(items[i].key, tbRow);
            }
          }();
          if (hitTb) {
            double err = 0.0;
            if constexpr (IS_RT_TB || IS_FH_TB) {
              decodeBoardKey(items[i].key, rows);
              const float *hPtr = (IS_FH_TB && fhNnIsHorizon) ? fhScoreHorizon : nullptr;
              evalNnRtRow(*nn, rows, rtK, nnRow, hPtr);
              double sumErr = 0.0;
              for (int k = 0; k < rtK; ++k) {
                double tbExp = 0.0;
                double nnExp = 0.0;
                for (int c = 0; c < NUM_PIECES; ++c) {
                  const double p = openingPieceProb(cfg.rngMode, c);
                  const int idx = rtValueIndex(c, k, rtK);
                  tbExp += p * static_cast<double>(tbRow[idx]);
                  const double nv = std::isfinite(nnRow[idx])
                                        ? std::max(0.0, static_cast<double>(nnRow[idx]))
                                        : 0.0;
                  nnExp += p * nv;
                }
                if (std::isfinite(tbExp) && std::isfinite(nnExp)) {
                  if constexpr (IS_FH_TB) {
                    sumErr += std::abs(tbExp / fhEmptyRef - nnExp / fhNnDenom) * fhErrScale;
                  } else {
                    sumErr += std::abs(tbExp - nnExp);
                  }
                }
              }
              err = std::min(cfg.priorityErrCap, sumErr / static_cast<double>(rtK));
            } else if constexpr (IS_NNB_TB) {
              (void)tbRow;
              (void)nnRow;
              const double tbExp = fastTb->expectedValueById(nnbId);
              decodeBoardKey(items[i].key, rows);
              const double nnExp = nn->evalExpected(rows, fastTb->rngMode());
              err = (std::isfinite(tbExp) && std::isfinite(nnExp))
                        ? std::min(cfg.priorityErrCap, std::abs(tbExp - nnExp))
                        : 0.0;
            } else {
              (void)nnRow;
              const double tbExp = expectedValueFromRow(tbRow, cfg.rngMode);
              decodeBoardKey(items[i].key, rows);
              const double nnExp = nn->evalExpected(rows, cfg.rngMode);
              err = (std::isfinite(tbExp) && std::isfinite(nnExp))
                        ? std::min(cfg.priorityErrCap, std::abs(tbExp - nnExp))
                        : 0.0;
            }
            items[i].score = vCount * (1.0 + cfg.nnErrorWeight * err);
          } else {
            items[i].score = scoreFiller ? 1.0 : (vCount * (1.0 + cfg.frontierBoost));
          }
        }
      }
    });
    if constexpr (IS_FH_TB) {
      if (tbActive) {
        fastTb->adviseLineRangeDontNeed(fhScoreLine, fhScoreLine);
      }
    }
  }

  auto cmpKeep = [](const PrioritizedBoard20 &a, const PrioritizedBoard20 &b) noexcept {
    if (a.tier != b.tier)
      return a.tier < b.tier;
    if (a.score != b.score)
      return a.score > b.score;
    if (a.visits != b.visits)
      return a.visits > b.visits;
    return a.key < b.key;
  };
  std::nth_element(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(cfg.maxBoards),
                   items.end(), cmpKeep);
  items.resize(cfg.maxBoards);

  std::vector<BoardKey> out;
  out.reserve(items.size());
  size_t sibKept = 0;
  for (const auto &it : items) {
    if (it.tier == PrioritizedBoard20::TIER_SIBLING) {
      sibKept++;
    }
    out.push_back(it.key);
  }
  if (siblingFillersKeptOut != nullptr) {
    *siblingFillersKeptOut = sibKept;
  }
  std::vector<PrioritizedBoard20>().swap(items);
  std::sort(out.begin(), out.end());
  return out;
}

// Shared merge/cap/stats finalization across NB (0-frame, live-RT, FH), NNB (SRTBN002), and
// eval.cpp state generators.
template <typename TbType = IndexedDasTablebase>
inline std::vector<BoardKey>
finalizeStateGen20(std::vector<std::pair<BoardKey, uint32_t>> &rawEntries,
                   const std::vector<BoardKey> &priorBoards, std::vector<BoardKey> &coreSiblings,
                   const StateGenConfig20 &cfg, const TbType *fastTb, const TinyDasNet *nn,
                   const LiveStateGenProgress20 &progress, uint64_t inKeyMoves,
                   std::chrono::steady_clock::time_point t0, StateGenStats20 &statsOut,
                   int fhScoreLine = -1, double fhStatScale = 0.0) {
  statsOut.gamesPlayed = progress.gamesCompleted();
  statsOut.targetBoardsReached = progress.targetReached();
  statsOut.totalMoves = progress.totalMoves();
  statsOut.inKeyMoves = inKeyMoves;
  statsOut.rawUniqueBoards = rawEntries.size();
  statsOut.siblingBoardsAdded = coreSiblings.size();

  std::vector<BoardKey> result =
      mergeFilterAndCap20(rawEntries, priorBoards, coreSiblings, cfg, fastTb, nn, fhScoreLine,
                          fhStatScale, &statsOut.siblingFillersKept);
  statsOut.outputBoards = result.size();
  statsOut.priorRetained = countSortedIntersection20(result, priorBoards);
  statsOut.newBoardsAdmitted = result.size() - statsOut.priorRetained;
  statsOut.elapsedSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return result;
}

} // namespace detail

// Runs TB+NN 50/50 exploration rollouts (half TB runner-ups, half NN frontier probes excluding
// the greedy TB move) and merges/evicts down to cfg.maxBoards (deterministic 1T == MT when
// cfg.targetBoards == 0). Precondition: priorBoards is strictly sorted and unique.
inline std::vector<BoardKey> generateStateSetTbNn20(const StateGenConfig20 &cfg,
                                                    const IndexedDasTablebase *fastTb,
                                                    const TinyDasNet *nn,
                                                    const std::vector<BoardKey> &priorBoards,
                                                    StateGenStats20 &statsOut) {
  const auto t0 = std::chrono::steady_clock::now();
  statsOut = {};

  const bool tbActive = (fastTb != nullptr && fastTb->isLoaded());
  const bool nnActive = (nn != nullptr && nn->isLoaded());
  const int threads = std::max(1, cfg.numThreads);
  const int gravity = getGravity20(cfg.level);
  const StepDiscountTable20 disc = StepDiscountTable20::make(
      cfg.gamma, tbActive ? fastTb->discountMode() : DiscountMode::PerPiece);

  ShardedVisitCounter20 counter;
  detail::LiveStateGenProgress20 progress(priorBoards, cfg, t0);
  std::atomic<int> nextGame{0};
  std::atomic<uint64_t> inKeyMoves{0};

  detail::runWorkerPool(threads, static_cast<size_t>(cfg.numGames), 16, [&](int tid) {
    PlacementList pl;
    uint16_t afterRows[BOARD_ROWS];
    detail::VisitBatchRecorder20 recorder(counter, progress, tid);

    struct MoveCand {
      double hybridScore;
      double nnScore;
      uint8_t lc;
      bool hasNnScore;
      uint16_t rows[BOARD_ROWS];
    };
    std::vector<MoveCand> cands;
    cands.reserve(64);
    std::vector<int> order;
    order.reserve(64);

    while (true) {
      if (recorder.shouldStop())
        break;
      const int g = nextGame.fetch_add(1, std::memory_order_relaxed);
      if (g >= cfg.numGames)
        break;

      Rng rng(cfg.baseSeed + static_cast<uint64_t>(g) * 1009ULL);
      int curP = rng.sampleOpeningPiece(cfg.rngMode);
      int nextP = rng.sampleNextPiece(cfg.rngMode, curP);
      Board20 board = Board20::empty();
      int totalLines = 0;

      for (int step = 0; step < cfg.maxPiecesPerGame; ++step) {
        if (cfg.maxLinesPerGame > 0 && totalLines >= cfg.maxLinesPerGame)
          break;

        BoardKey curKey{};
        const bool hasKey = encodeBoardKey(board.rows(), curKey, board.topNonEmptyRow);
        recorder.recordStep(hasKey, curKey);

        findPlacements(board, curP, gravity, pl, cfg.inputSpeed);
        if (pl.count == 0)
          break;

        cands.clear();
        bool anyInTb = false;
        int greedyIdx = 0;
        double bestHybrid = -std::numeric_limits<double>::infinity();

        auto computeNnScore = [&](const uint16_t rows[BOARD_ROWS], uint8_t lc,
                                  double &outCont) noexcept -> double {
          const double rew = REWARD_NORM_TETRIS[lc];
          outCont = 0.0;
          if (!nnActive)
            return rew;
          const bool topClear = ((rows[0] | rows[1] | rows[2]) & FULL_ROW_MASK) == 0U;
          if (topClear
              || hasAnyLegalMove(Board20::fromRows(rows), nextP, gravity, cfg.inputSpeed)) {
            outCont = std::max(0.0, static_cast<double>(nn->evalPiece(rows, nextP)));
          }
          return rew + disc.f[lc] * outCont;
        };

        for (int m = 0; m < pl.count; ++m) {
          const CompactPlacement &p = pl.data[m];
          const uint8_t lc = applyPlacement20(board, curP, p.rot, p.x, p.y, afterRows);
          const double rew = REWARD_NORM_TETRIS[lc];
          const double dFac = disc.f[lc];
          const int startRow = (lc == 0)
                                   ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                          static_cast<int>(p.y)))
                                   : 0;
          BoardKey afterKey;
          const bool fitsKey = encodeBoardKey(afterRows, afterKey, startRow);
          float vTb = 0.0f;
          const bool inTb = tbActive && fitsKey && fastTb->lookupPiece(afterKey, nextP, vTb);

          MoveCand mc{};
          mc.lc = lc;
          std::memcpy(mc.rows, afterRows, sizeof(afterRows));
          if (inTb) {
            anyInTb = true;
            mc.hybridScore = rew + dFac * static_cast<double>(vTb);
            mc.nnScore = 0.0;
            mc.hasNnScore = false; // Lazily evaluated only on NN frontier-probe steps.
          } else if (fitsKey) {
            double nnCont = 0.0;
            mc.nnScore = computeNnScore(afterRows, lc, nnCont);
            mc.hasNnScore = true;
            mc.hybridScore = nnActive ? (rew + dFac * std::max(0.0, nnCont - cfg.outMargin)) : rew;
          } else {
            // Unrepresentable (!fitsKey, >= 10 holes) boards cannot enter the state set or TB,
            // so zero NN continuation keeps state generation from chasing OOD multi-hole sinks.
            mc.nnScore = rew;
            mc.hasNnScore = true;
            mc.hybridScore = rew;
          }
          cands.push_back(mc);
        }

        // Re-score all-OUT boards without margin clamping.
        for (int m = 0; m < static_cast<int>(cands.size()); ++m) {
          const double sc = anyInTb ? cands[static_cast<size_t>(m)].hybridScore
                                    : cands[static_cast<size_t>(m)].nnScore;
          if (m == 0 || sc > bestHybrid) {
            bestHybrid = sc;
            greedyIdx = m;
          }
        }

        int chosen = greedyIdx;
        if (cfg.epsilon > 0.0 && cands.size() > 1 && rng.nextUniform01() < cfg.epsilon) {
          // 50/50 split: half TB/hybrid runner-ups, half NN frontier probes excluding greedy move.
          const bool useNnProbe = nnActive && (rng.nextUniform01() < 0.5);
          order.resize(cands.size());
          for (size_t i = 0; i < cands.size(); ++i)
            order[i] = static_cast<int>(i);
          if (useNnProbe) {
            // Populate lazy NN scores on in-TB candidates only when actually probing via NN.
            for (auto &mc : cands) {
              if (!mc.hasNnScore) {
                double dummyCont = 0.0;
                mc.nnScore = computeNnScore(mc.rows, mc.lc, dummyCont);
                mc.hasNnScore = true;
              }
            }
            order.erase(std::remove(order.begin(), order.end(), greedyIdx), order.end());
            std::sort(order.begin(), order.end(), [&](int a, int b) {
              const double sa = cands[static_cast<size_t>(a)].nnScore;
              const double sb = cands[static_cast<size_t>(b)].nnScore;
              return (sa != sb) ? (sa > sb) : (a < b);
            });
            const int hi =
                std::min<int>(static_cast<int>(order.size()), std::max(1, cfg.exploreTopK));
            chosen = order[static_cast<size_t>(rng.nextInt(hi))];
          } else {
            std::sort(order.begin(), order.end(), [&](int a, int b) {
              const double sa = anyInTb ? cands[static_cast<size_t>(a)].hybridScore
                                        : cands[static_cast<size_t>(a)].nnScore;
              const double sb = anyInTb ? cands[static_cast<size_t>(b)].hybridScore
                                        : cands[static_cast<size_t>(b)].nnScore;
              return (sa != sb) ? (sa > sb) : (a < b);
            });
            const int hi =
                std::min<int>(static_cast<int>(order.size()), std::max(2, cfg.exploreTopK));
            chosen = order[static_cast<size_t>(1 + rng.nextInt(hi - 1))];
          }
        }

        totalLines += cands[static_cast<size_t>(chosen)].lc;
        board = Board20::fromRows(cands[static_cast<size_t>(chosen)].rows);
        curP = nextP;
        nextP = rng.sampleNextPiece(cfg.rngMode, curP);
      }
      recorder.finishGame();
    }
    recorder.flush();
    inKeyMoves.fetch_add(recorder.inKeyMoves(), std::memory_order_relaxed);
  });

  std::vector<std::pair<BoardKey, uint32_t>> rawEntries = counter.drainAndRelease();
  std::vector<BoardKey> coreSiblings = detail::expandCoreSiblings20(rawEntries, cfg, fastTb, nn);
  return detail::finalizeStateGen20(rawEntries, priorBoards, coreSiblings, cfg, fastTb, nn,
                                    progress, inKeyMoves.load(), t0, statsOut);
}

// On-policy No-Next-Box (SRTBN002 + SRNNN002) state generator: runs 50/50 exploration rollouts
// (half runner-ups, half out-of-TB NN frontier probes) with optional Stage-1 2-ply allOut
// expectimax (`cfg.allOutPly2TopK`), expands core NNB siblings, and merges/evicts down to
// `cfg.maxBoards` via the shared 5-tier pipeline (deterministic 1T == MT when targetBoards == 0).
// Precondition: priorBoards is strictly sorted and unique.
inline std::vector<BoardKey> generateStateSetNnb20(const StateGenConfig20 &cfg,
                                                   const IndexedNnbTablebase *fastTb,
                                                   const TinyDasNet *nn,
                                                   const std::vector<BoardKey> &priorBoards,
                                                   StateGenStats20 &statsOut) {
  const auto t0 = std::chrono::steady_clock::now();
  statsOut = {};

  const bool hasTb = (fastTb != nullptr && fastTb->isLoaded());
  const bool hasNn = (nn != nullptr
                      && nn->isLoaded()
                      && nn->playMode == PlayMode::NoNextBox
                      && !nn->isFiniteHorizon());
  const int gravity = getGravity20(cfg.level);
  const double gamma = hasTb ? fastTb->gamma() : cfg.gamma;
  const DiscountMode discMode = hasTb ? fastTb->discountMode() : DiscountMode::PerPiece;
  const int threads = std::max(1, cfg.numThreads);

  ShardedVisitCounter20 counter;
  detail::LiveStateGenProgress20 progress(priorBoards, cfg, t0);
  std::atomic<int> nextGame{0};
  std::atomic<uint64_t> inKeyMoves{0};
  std::atomic<uint64_t> totalPly2Moves{0};

  detail::runWorkerPool(threads, static_cast<size_t>(cfg.numGames), 16, [&](int tid) {
    detail::VisitBatchRecorder20 recorder(counter, progress, tid);
    PlacementList pl;
    std::vector<ScoredNnbMove20> scored;
    uint16_t outIdxs[MAX_PLACEMENTS];
    uint16_t afterRows[BOARD_ROWS];
    HybridNnbOptions20 optsGreedy{};
    optsGreedy.gateNonKeyToZero = true;
    optsGreedy.allOutPly2TopK = cfg.allOutPly2TopK;
    HybridNnbOptions20 optsExplore{};
    optsExplore.gateNonKeyToZero = true;
    uint64_t localPly2 = 0;

    while (!recorder.shouldStop()) {
      const int g = nextGame.fetch_add(1, std::memory_order_relaxed);
      if (g >= cfg.numGames) {
        break;
      }
      Rng rng(cfg.baseSeed + static_cast<uint64_t>(g) * 1009ULL);
      Board20 board = Board20::empty();
      int curPiece = rng.sampleOpeningPiece(cfg.rngMode);
      int linesClearedTotal = 0;

      for (int step = 0; step < cfg.maxPiecesPerGame; ++step) {
        if (cfg.maxLinesPerGame > 0 && linesClearedTotal >= cfg.maxLinesPerGame) {
          break;
        }
        const bool explore = (cfg.epsilon > 0.0 && rng.nextUniform01() < cfg.epsilon);
        const auto ch =
            chooseHybridNnbMove20(board, curPiece, gravity, gamma, discMode,
                                  hasTb ? fastTb : nullptr, hasNn ? nn : nullptr, cfg.outMargin, pl,
                                  explore ? optsExplore : optsGreedy, explore ? &scored : nullptr);
        if (!ch.hasMove) {
          break;
        }
        if (ch.usedPly2) {
          ++localPly2;
        }

        bool hasKey = false;
        BoardKey k{};
        if (explore && scored.size() > 1) {
          // 50/50 split: half runner-up exploration, half out-of-TB NN frontier probe.
          const bool frontierProbe = hasNn && ((rng.nextU64() & 1ULL) != 0ULL);
          bool picked = false;
          if (frontierProbe) {
            size_t outCount = 0;
            for (size_t idx = 0; idx < scored.size(); ++idx) {
              if (!scored[idx].inTb && scored[idx].fitsKey) {
                outIdxs[outCount++] = static_cast<uint16_t>(idx);
              }
            }
            if (outCount > 0) {
              std::sort(outIdxs, outIdxs + outCount, [&](uint16_t a, uint16_t b) noexcept {
                const double sa = scored[a].qAllOut;
                const double sb = scored[b].qAllOut;
                return (sa != sb) ? (sa > sb) : (a < b);
              });
              const size_t kLim =
                  std::min<size_t>(static_cast<size_t>(std::max(1, cfg.exploreTopK)), outCount);
              const size_t pickIdx = outIdxs[static_cast<size_t>(rng.nextU64() % kLim)];
              const auto &mv = scored[pickIdx];
              const uint8_t lc =
                  applyPlacement20(board, curPiece, mv.move.rot, mv.move.x, mv.move.y, afterRows);
              linesClearedTotal += static_cast<int>(lc);
              board = Board20::fromRows(afterRows);
              hasKey = mv.fitsKey;
              k = mv.afterKey;
              picked = true;
            }
          }
          if (!picked) {
            const auto &mv =
                pickRunnerUpNnbMove20(scored, ch.allOut, rng, std::max(2, cfg.exploreTopK));
            const uint8_t lc =
                applyPlacement20(board, curPiece, mv.move.rot, mv.move.x, mv.move.y, afterRows);
            linesClearedTotal += static_cast<int>(lc);
            board = Board20::fromRows(afterRows);
            hasKey = mv.fitsKey;
            k = mv.afterKey;
          }
        } else {
          linesClearedTotal += static_cast<int>(ch.linesCleared);
          board = ch.afterBoard;
          hasKey = ch.fitsKey;
          k = ch.afterKey;
        }

        recorder.recordStep(hasKey, k);
        curPiece = rng.sampleNextPiece(cfg.rngMode, curPiece);
      }
      recorder.finishGame();
    }
    recorder.flush();
    inKeyMoves.fetch_add(recorder.inKeyMoves(), std::memory_order_relaxed);
    totalPly2Moves.fetch_add(localPly2, std::memory_order_relaxed);
  });

  std::vector<std::pair<BoardKey, uint32_t>> rawEntries = counter.drainAndRelease();
  std::vector<BoardKey> coreSiblings = detail::expandCoreSiblings20(rawEntries, cfg, fastTb, nn);
  std::vector<BoardKey> out =
      detail::finalizeStateGen20(rawEntries, priorBoards, coreSiblings, cfg, fastTb, nn, progress,
                                 inKeyMoves.load(), t0, statsOut);
  statsOut.ply2Moves = totalPly2Moves.load();
  return out;
}

namespace detail {

// Collects unique greedy V_RT + NN sibling children on core boards (visits >= siblingMinVisits)
// across all starting DAS buckets, deduplicating lock-cell transitions per (board, piece).
inline std::vector<BoardKey>
expandCoreSiblingsRt20(const std::vector<std::pair<BoardKey, uint32_t>> &rawEntries,
                       const StateGenConfig20 &cfg, const IndexedDasRtTablebase *rtTb,
                       const DasRtMoveTables &tables, const TinyDasNet *nn) {
  if (cfg.siblingMinVisits == 0) {
    return {};
  }
  const bool tbActive = (rtTb != nullptr && rtTb->isLoaded());
  const int K = resolveRtDasBuckets(rtTb, nn);
  const bool nnActive = (nn != nullptr && !nn->isFiniteHorizon() && nnSupportsDasBuckets(*nn, K));
  if (!tbActive && !nnActive) {
    return {};
  }

  assert(rawEntries.size() <= std::numeric_limits<uint32_t>::max());
  std::vector<uint32_t> coreIdx;
  for (size_t i = 0; i < rawEntries.size(); ++i) {
    if (rawEntries[i].second >= cfg.siblingMinVisits) {
      coreIdx.push_back(static_cast<uint32_t>(i));
    }
  }
  if (coreIdx.empty()) {
    return {};
  }

  const int threads = std::max(1, cfg.numThreads);
  const int vpb = NUM_PIECES * K;
  const StepDiscountTable20 disc =
      StepDiscountTable20::make(cfg.gamma, tbActive ? rtTb->discountMode() : DiscountMode::PerLine);
  const auto transProb = buildTransitionProbMatrix(cfg.rngMode);
  int startDas[MAX_DAS_BUCKETS];
  for (int k = 0; k < K; ++k) {
    startDas[k] = dasBucketRepresentativeCharge(k, K);
  }
  constexpr size_t LOCAL_DEDUP_STEP = 1000000;

  std::vector<std::vector<BoardKey>> perThread(static_cast<size_t>(threads));
  std::atomic<size_t> nextPos{0};

  runWorkerPool(threads, coreIdx.size(), 256, [&](int tid) {
    auto &out = perThread[static_cast<size_t>(tid)];
    size_t nextDedupAt = LOCAL_DEDUP_STEP;
    auto ws = std::make_unique<RtDecisionWorkspace>();
    std::vector<BoardKey> cellKeys(RtDecisionWorkspace::MAX_CELLS, EMPTY_KEY);
    uint16_t afterRows[BOARD_ROWS];
    float childRow[MAX_RT_VALUES_PER_BOARD];

    while (true) {
      const size_t start = nextPos.fetch_add(256, std::memory_order_relaxed);
      if (start >= coreIdx.size())
        break;
      const size_t end = std::min(coreIdx.size(), start + 256);

      for (size_t idx = start; idx < end; ++idx) {
        const BoardKey parentKey = rawEntries[coreIdx[idx]].first;
        const Board20 board = Board20::fromKey(parentKey);

        for (int c = 0; c < NUM_PIECES; ++c) {
          // When no TB is loaded, only full-DAS cells are needed for the NN sibling probe.
          const int searchStarts = tbActive ? K : 1;
          const int *searchDas = tbActive ? startDas : &startDas[K - 1];
          ws->search(tables, board, c, searchDas, searchStarts);
          const int nCells = ws->numCells();
          if (nCells == 0)
            continue;

          bool anyInTb = false;
          bool haveNnBest = false;
          double bestNnQ = -std::numeric_limits<double>::infinity();
          BoardKey bestNnKey = EMPTY_KEY;

          for (int i = 0; i < nCells; ++i) {
            const uint8_t lc = ws->computeAfterRows(board, c, i, afterRows);
            const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                            static_cast<int>(ws->cell(i).y)))
                                     : 0;
            BoardKey childKey;
            const bool fits = encodeBoardKey(afterRows, childKey, sr);
            cellKeys[static_cast<size_t>(i)] = fits ? childKey : EMPTY_KEY;
            const double rew = REWARD_NORM_TETRIS[lc];
            const double dFac = disc.f[lc];
            if (tbActive) {
              double *qc = ws->q(i);
              if (fits && rtTb->lookup(childKey, childRow)) {
                anyInTb = true;
                for (int o = 0; o < vpb; ++o) {
                  qc[o] = rew + dFac * static_cast<double>(childRow[o]);
                }
              } else {
                for (int o = 0; o < vpb; ++o) {
                  qc[o] = rew;
                }
              }
            }
            // Probe the NN's preferred full-DAS sibling to pull high-value frontier boards in.
            if (nnActive && fits) {
              const double qNn =
                  rew + dFac * evalNnNextPieceExpectedRt(*nn, afterRows, cfg.rngMode, c, K - 1, K);
              if (!haveNnBest || qNn > bestNnQ) {
                haveNnBest = true;
                bestNnQ = qNn;
                bestNnKey = childKey;
              }
            }
          }

          BoardKey emitted[NUM_PIECES * MAX_DAS_BUCKETS + 1];
          int emitCnt = 0;
          if (haveNnBest && bestNnKey != EMPTY_KEY) {
            emitted[emitCnt++] = bestNnKey;
            out.push_back(bestNnKey);
          }
          if (anyInTb) {
            for (int k = 0; k < K; ++k) {
              const RtDecisionWorkspace::Choice ch =
                  ws->chooseAction(k, K, transProb[static_cast<size_t>(c)]);
              if (!ch.any || ch.value <= 0.0)
                continue;
              for (int n = 0; n < NUM_PIECES; ++n) {
                const BoardKey ck = cellKeys[static_cast<size_t>(ch.cellForNext[n])];
                if (ck != EMPTY_KEY
                    && std::find(emitted, emitted + emitCnt, ck) == emitted + emitCnt) {
                  emitted[emitCnt++] = ck;
                  out.push_back(ck);
                }
              }
            }
          }
        }

        if (out.size() >= nextDedupAt) {
          std::sort(out.begin(), out.end());
          out.erase(std::unique(out.begin(), out.end()), out.end());
          nextDedupAt = std::max(out.size() + out.size() / 4, out.size() + LOCAL_DEDUP_STEP);
        }
      }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    out.shrink_to_fit();
  });

  return mergeSortedKeyVectors(perThread);
}

} // namespace detail

// On-policy live-RT + DAS-bucket state generator (SRTBV004 + multi-bucket NNUE): runs 50/50
// exploration rollouts under DasRtMoveTables with real DAS-bucket carryover, expands core V_RT
// siblings, and merges/evicts down to cfg.maxBoards (deterministic 1T == MT when
// cfg.targetBoards == 0). Precondition: priorBoards is strictly sorted and unique.
inline std::vector<BoardKey>
generateStateSetRt20(const StateGenConfig20 &cfg, const IndexedDasRtTablebase *rtTb,
                     const DasRtMoveTables &tables, const TinyDasNet *nn,
                     const std::vector<BoardKey> &priorBoards, StateGenStats20 &statsOut) {
  const auto t0 = std::chrono::steady_clock::now();
  statsOut = {};

  const bool tbActive = (rtTb != nullptr && rtTb->isLoaded());
  const int K = detail::resolveRtDasBuckets(rtTb, nn);
  const int vpb = NUM_PIECES * K;
  const bool nnActive = (nn != nullptr && !nn->isFiniteHorizon() && nnSupportsDasBuckets(*nn, K));
  const int threads = std::max(1, cfg.numThreads);
  const StepDiscountTable20 disc =
      StepDiscountTable20::make(cfg.gamma, tbActive ? rtTb->discountMode() : DiscountMode::PerLine);
  const auto transProb = detail::buildTransitionProbMatrix(cfg.rngMode);

  ShardedVisitCounter20 counter;
  detail::LiveStateGenProgress20 progress(priorBoards, cfg, t0);
  std::atomic<int> nextGame{0};
  std::atomic<uint64_t> inKeyMoves{0};

  detail::runWorkerPool(threads, static_cast<size_t>(cfg.numGames), 16, [&](int tid) {
    auto ws = std::make_unique<RtDecisionWorkspace>();
    std::vector<std::array<uint16_t, BOARD_ROWS>> cellRows(DAS_MAX_LOCK_MOVES);
    std::vector<int> bestBucketForCell(DAS_MAX_LOCK_MOVES, 0);
    std::vector<uint8_t> cellIsGuidedOut(DAS_MAX_LOCK_MOVES, 0);
    std::vector<uint8_t> cellFitsKey(DAS_MAX_LOCK_MOVES, 0);
    std::vector<int> order;
    order.reserve(DAS_MAX_LOCK_MOVES);
    detail::VisitBatchRecorder20 recorder(counter, progress, tid);
    float childRow[MAX_RT_VALUES_PER_BOARD];
    float nnRow[MAX_RT_VALUES_PER_BOARD];

    while (true) {
      if (recorder.shouldStop())
        break;
      const int g = nextGame.fetch_add(1, std::memory_order_relaxed);
      if (g >= cfg.numGames)
        break;

      Rng rng(cfg.baseSeed + static_cast<uint64_t>(g) * 1009ULL);
      int curP = rng.sampleOpeningPiece(cfg.rngMode);
      int nextP = rng.sampleNextPiece(cfg.rngMode, curP);
      int bucket = K - 1;
      Board20 board = Board20::empty();
      int totalLines = 0;

      for (int step = 0; step < cfg.maxPiecesPerGame; ++step) {
        if (cfg.maxLinesPerGame > 0 && totalLines >= cfg.maxLinesPerGame)
          break;

        BoardKey curKey{};
        const bool hasKey = encodeBoardKey(board.rows(), curKey, board.topNonEmptyRow);
        recorder.recordStep(hasKey, curKey);

        // Piece 0 has next-box visibility from frame 0 (zeroRt); later pieces respect RT.
        const int repDas = dasBucketRepresentativeCharge(bucket, K);
        const bool zeroRt = (step == 0);
        ws->search(tables, board, curP, &repDas, 1, /*forceZeroRt=*/zeroRt);
        const int nCells = ws->numCells();
        if (nCells == 0)
          break;

        bool bestBucketsReady = false;
        auto ensureBestBuckets = [&]() noexcept {
          if (bestBucketsReady)
            return;
          bestBucketsReady = true;
          detail::computeBestBucketForCells(*ws, K, bestBucketForCell.data());
        };

        // Write raw continuation directly into ws->q(i); if anyInTb is true after scanning all
        // cells, apply cfg.outMargin in-place to guided out-of-TB cells (matching Partial-OUT).
        bool anyInTb = false;
        for (int i = 0; i < nCells; ++i) {
          auto &afterRows = cellRows[static_cast<size_t>(i)];
          const uint8_t lc = ws->computeAfterRows(board, curP, i, afterRows.data());
          const double rew = REWARD_NORM_TETRIS[lc];
          const double dFac = disc.f[lc];
          const int startRow = (lc == 0)
                                   ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                          static_cast<int>(ws->cell(i).y)))
                                   : 0;
          BoardKey afterKey;
          const bool fitsKey = encodeBoardKey(afterRows.data(), afterKey, startRow);
          cellFitsKey[static_cast<size_t>(i)] = fitsKey ? 1 : 0;
          cellIsGuidedOut[static_cast<size_t>(i)] = 0;
          double *qc = ws->q(i);

          if (tbActive && fitsKey && rtTb->lookup(afterKey, childRow)) {
            anyInTb = true;
            for (int o = 0; o < vpb; ++o) {
              qc[o] = rew + dFac * static_cast<double>(childRow[o]);
            }
          } else {
            for (int o = 0; o < vpb; ++o) {
              qc[o] = rew;
            }
            // Unrepresentable (!fitsKey, >= 10 holes) boards cannot enter the state set or TB,
            // so zero NN continuation prevents chasing OOD multi-hole sinks.
            if (nnActive && fitsKey) {
              cellIsGuidedOut[static_cast<size_t>(i)] = 1;
              const bool topClear =
                  ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
              const Board20 bAfter =
                  topClear ? Board20::empty() : Board20::fromRows(afterRows.data());
              evalNnRtRow(*nn, afterRows.data(), K, nnRow);
              for (int n = 0; n < NUM_PIECES; ++n) {
                const bool canSpawn =
                    topClear || !collides20(bAfter, n, SPAWN_COL, PIECES_20[n].initialY, 0);
                if (!canSpawn)
                  continue;
                for (int k = 0; k < K; ++k) {
                  const int o = rtValueIndex(n, k, K);
                  const double est = std::max(0.0, static_cast<double>(nnRow[o]));
                  qc[o] = rew + dFac * est;
                }
              }
            }
          }
        }

        if (nnActive && anyInTb && cfg.outMargin > 0.0) {
          for (int i = 0; i < nCells; ++i) {
            if (cellIsGuidedOut[static_cast<size_t>(i)] == 0U)
              continue;
            const uint8_t lc = ws->cell(i).lc;
            const double rew = REWARD_NORM_TETRIS[lc];
            const double marginDelta = disc.f[lc] * cfg.outMargin;
            double *qc = ws->q(i);
            for (int o = 0; o < vpb; ++o) {
              qc[o] = std::max(rew, qc[o] - marginDelta);
            }
          }
        }

        int greedyCell = 0;
        int greedyBucket = 0;
        if (zeroRt) {
          ensureBestBuckets();
          detail::chooseZeroRtGreedyCell(*ws, bestBucketForCell, nextP, K, greedyCell,
                                         greedyBucket);
        } else {
          const RtDecisionWorkspace::Choice ch =
              ws->chooseAction(0, K, transProb[static_cast<size_t>(curP)]);
          if (!ch.any)
            break;
          greedyCell = ch.cellForNext[nextP];
          greedyBucket = ch.bucketForNext[nextP];
        }

        int chosenCell = greedyCell;
        int chosenBucket = greedyBucket;
        if (cfg.epsilon > 0.0 && nCells > 1 && rng.nextUniform01() < cfg.epsilon) {
          ensureBestBuckets();
          const bool useNnProbe = nnActive && (rng.nextUniform01() < 0.5);
          order.clear();
          for (int i = 0; i < nCells; ++i) {
            if (i != greedyCell) {
              order.push_back(i);
            }
          }
          if (useNnProbe) {
            double nnScores[DAS_MAX_LOCK_MOVES];
            for (int i : order) {
              const auto &afterRows = cellRows[static_cast<size_t>(i)];
              const uint8_t lc = ws->cell(i).lc;
              const double rew = REWARD_NORM_TETRIS[lc];
              double cont = 0.0;
              if (cellFitsKey[static_cast<size_t>(i)] != 0U) {
                const bool topClear =
                    ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
                const bool canSpawn = topClear
                                      || !collides20(Board20::fromRows(afterRows.data()), nextP,
                                                     SPAWN_COL, PIECES_20[nextP].initialY, 0);
                if (canSpawn) {
                  const int kb = bestBucketForCell[static_cast<size_t>(i)];
                  cont = std::max(0.0, static_cast<double>(
                                           evalNnPieceBucket(*nn, afterRows.data(), nextP, kb, K)));
                }
              }
              nnScores[i] = rew + disc.f[lc] * cont;
            }
            std::sort(order.begin(), order.end(), [&](int a, int b) {
              return (nnScores[a] != nnScores[b]) ? (nnScores[a] > nnScores[b]) : (a < b);
            });
            const int hi =
                std::min<int>(static_cast<int>(order.size()), std::max(1, cfg.exploreTopK));
            chosenCell = order[static_cast<size_t>(rng.nextInt(hi))];
            chosenBucket = bestBucketForCell[static_cast<size_t>(chosenCell)];
          } else {
            // Rank non-greedy cells by their post-RT value for nextP and sample from the top beam.
            std::sort(order.begin(), order.end(), [&](int a, int b) {
              const double sa =
                  ws->q(a)[rtValueIndex(nextP, bestBucketForCell[static_cast<size_t>(a)], K)];
              const double sb =
                  ws->q(b)[rtValueIndex(nextP, bestBucketForCell[static_cast<size_t>(b)], K)];
              return (sa != sb) ? (sa > sb) : (a < b);
            });
            const int hi =
                std::min<int>(static_cast<int>(order.size()), std::max(1, cfg.exploreTopK - 1));
            chosenCell = order[static_cast<size_t>(rng.nextInt(hi))];
            chosenBucket = bestBucketForCell[static_cast<size_t>(chosenCell)];
          }
        }

        totalLines += ws->cell(chosenCell).lc;
        board = Board20::fromRows(cellRows[static_cast<size_t>(chosenCell)].data());
        bucket = chosenBucket;
        curP = nextP;
        nextP = rng.sampleNextPiece(cfg.rngMode, curP);
      }
      recorder.finishGame();
    }
    recorder.flush();
    inKeyMoves.fetch_add(recorder.inKeyMoves(), std::memory_order_relaxed);
  });

  std::vector<std::pair<BoardKey, uint32_t>> rawEntries = counter.drainAndRelease();
  std::vector<BoardKey> coreSiblings =
      detail::expandCoreSiblingsRt20(rawEntries, cfg, rtTb, tables, nn);
  return detail::finalizeStateGen20(rawEntries, priorBoards, coreSiblings, cfg, rtTb, nn, progress,
                                    inKeyMoves.load(), t0, statsOut);
}

namespace detail {

// Collects unique greedy finite-horizon V_RT + NN sibling children on core boards
// (visits >= siblingMinVisits) at `refLine`, prefetching and releasing only that 5-slice window so
// multi-slice mmaps stay RAM-bounded (sparse-anchor safe).
inline std::vector<BoardKey>
expandCoreSiblingsFhRt20(const std::vector<std::pair<BoardKey, uint32_t>> &rawEntries,
                         const StateGenConfig20 &cfg, const IndexedFhDasTablebase &fhTb,
                         int refLine, const DasRtMoveTables &tables, const TinyDasNet *nn,
                         double guideStatEmpty) {
  if (cfg.siblingMinVisits == 0 || !fhTb.isLoaded() || !fhTb.hasLineCount(refLine)) {
    return {};
  }
  const int maxLines = fhTb.maxLines();
  const int terminalLines = fhTb.terminalLines();

  assert(rawEntries.size() <= std::numeric_limits<uint32_t>::max());
  assert(rawEntries.size() <= std::numeric_limits<uint32_t>::max());
  std::vector<uint32_t> coreIdx;
  for (size_t i = 0; i < rawEntries.size(); ++i) {
    if (rawEntries[i].second >= cfg.siblingMinVisits) {
      coreIdx.push_back(static_cast<uint32_t>(i));
    }
  }
  if (coreIdx.empty()) {
    return {};
  }

  const int threads = std::max(1, cfg.numThreads);
  const int K = fhTb.numDasBuckets();
  const int vpb = NUM_PIECES * K;
  const RngMode rngMode = fhTb.rngMode();
  const auto transProb = buildTransitionProbMatrix(rngMode);
  const bool useNn =
      (nn != nullptr
       && nnSupportsDasBuckets(*nn, K)
       && (nn->isFiniteHorizon() || (std::isfinite(guideStatEmpty) && guideStatEmpty > 0.0)));
  int startDas[MAX_DAS_BUCKETS];
  for (int k = 0; k < K; ++k) {
    startDas[k] = dasBucketRepresentativeCharge(k, K);
  }

  double rewByLc[5] = {};
  double emptyNextByLc[5] = {};
  double theoMaxByLc[5] = {};
  float horizonByLc[5][NN_HORIZON_DIM] = {};
  for (int lc = 0; lc <= 4; ++lc) {
    rewByLc[lc] = fhRewardAtLines18Start(refLine, lc);
    const int nl = refLine + lc;
    if (nl < terminalLines) {
      theoMaxByLc[lc] = fhTheoreticalMaxScore(nl, terminalLines, 0.0);
      fillFhHorizonFeaturesWithTheoMax(nl, terminalLines, theoMaxByLc[lc], horizonByLc[lc]);
      if (fhTb.hasLineCount(nl)) {
        const double ev = fhTb.emptyBoardValueAt(nl);
        emptyNextByLc[lc] = (std::isfinite(ev) && ev > 0.0) ? ev : 0.0;
      }
    }
  }

  const int prefHi = std::min(maxLines, refLine + 4);
  fhTb.adviseLineRangeWillNeed(refLine, prefHi);

  constexpr size_t LOCAL_DEDUP_STEP = 1000000;
  std::vector<std::vector<BoardKey>> perThread(static_cast<size_t>(threads));
  std::atomic<size_t> nextPos{0};

  runWorkerPool(threads, coreIdx.size(), 256, [&](int tid) {
    auto &out = perThread[static_cast<size_t>(tid)];
    size_t nextDedupAt = LOCAL_DEDUP_STEP;
    auto ws = std::make_unique<RtDecisionWorkspace>();
    std::vector<BoardKey> cellKeys(RtDecisionWorkspace::MAX_CELLS, EMPTY_KEY);
    uint16_t afterRows[BOARD_ROWS];
    float childRow[MAX_RT_VALUES_PER_BOARD];

    while (true) {
      const size_t start = nextPos.fetch_add(256, std::memory_order_relaxed);
      if (start >= coreIdx.size()) {
        break;
      }
      const size_t end = std::min(coreIdx.size(), start + 256);

      for (size_t idx = start; idx < end; ++idx) {
        const BoardKey parentKey = rawEntries[coreIdx[idx]].first;
        const Board20 board = Board20::fromKey(parentKey);

        for (int c = 0; c < NUM_PIECES; ++c) {
          ws->search(tables, board, c, startDas, K);
          const int nCells = ws->numCells();
          if (nCells == 0) {
            continue;
          }

          bool anyInTb = false;
          bool haveNnBest = false;
          double bestNnQ = -std::numeric_limits<double>::infinity();
          BoardKey bestNnKey = EMPTY_KEY;

          for (int i = 0; i < nCells; ++i) {
            const uint8_t lc = ws->computeAfterRows(board, c, i, afterRows);
            const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                            static_cast<int>(ws->cell(i).y)))
                                     : 0;
            const int nextLines = refLine + static_cast<int>(lc);
            const double rew = rewByLc[lc];
            double *qc = ws->q(i);

            if (nextLines >= terminalLines) {
              anyInTb = true;
              cellKeys[static_cast<size_t>(i)] = EMPTY_KEY;
              for (int o = 0; o < vpb; ++o) {
                qc[o] = rew;
              }
              continue;
            }

            BoardKey childKey;
            const bool fits = encodeBoardKey(afterRows, childKey, sr);
            cellKeys[static_cast<size_t>(i)] = fits ? childKey : EMPTY_KEY;
            if (fits && fhTb.lookupSlice(nextLines, childKey, childRow)) {
              anyInTb = true;
              for (int o = 0; o < vpb; ++o) {
                qc[o] = rew + static_cast<double>(childRow[o]);
              }
            } else {
              for (int o = 0; o < vpb; ++o) {
                qc[o] = rew;
              }
            }

            if (useNn && fits && (nn->isFhRawPoints || emptyNextByLc[lc] > 0.0)) {
              const float *hPtr = nn->isFiniteHorizon() ? horizonByLc[lc] : nullptr;
              const double nnVal =
                  evalNnNextPieceExpectedRt(*nn, afterRows, rngMode, c, K - 1, K, hPtr);
              const double scalePts =
                  nn->isFhRawPoints
                      ? FH_POINT_UNIT
                      : (nn->isHorizonNormalized ? emptyNextByLc[lc]
                                                 : (emptyNextByLc[lc] / guideStatEmpty));
              const double qNn = rew + std::min(theoMaxByLc[lc], nnVal * scalePts);
              if (!haveNnBest || qNn > bestNnQ) {
                haveNnBest = true;
                bestNnQ = qNn;
                bestNnKey = childKey;
              }
            }
          }

          BoardKey emitted[NUM_PIECES * MAX_DAS_BUCKETS + 1];
          int emitCnt = 0;
          if (haveNnBest && bestNnKey != EMPTY_KEY) {
            emitted[emitCnt++] = bestNnKey;
            out.push_back(bestNnKey);
          }
          if (anyInTb) {
            for (int k = 0; k < K; ++k) {
              const RtDecisionWorkspace::Choice ch =
                  ws->chooseAction(k, K, transProb[static_cast<size_t>(c)]);
              if (!ch.any || ch.value <= 0.0) {
                continue;
              }
              for (int n = 0; n < NUM_PIECES; ++n) {
                const BoardKey ck = cellKeys[static_cast<size_t>(ch.cellForNext[n])];
                if (ck != EMPTY_KEY
                    && std::find(emitted, emitted + emitCnt, ck) == emitted + emitCnt) {
                  emitted[emitCnt++] = ck;
                  out.push_back(ck);
                }
              }
            }
          }
        }

        if (out.size() >= nextDedupAt) {
          std::sort(out.begin(), out.end());
          out.erase(std::unique(out.begin(), out.end()), out.end());
          nextDedupAt = std::max(out.size() + out.size() / 4, out.size() + LOCAL_DEDUP_STEP);
        }
      }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    out.shrink_to_fit();
  });

  fhTb.adviseLineRangeDontNeed(refLine, prefHi);
  return mergeSortedKeyVectors(perThread);
}

// 50/50 finite-horizon exploration selector (half NN frontier probes reusing rawNnQ on out-of-TB
// cells, half TB/hybrid runner-ups), excluding `greedyCell`.
inline void chooseFhExploreMove(
    const RtDecisionWorkspace &ws, const std::vector<std::array<uint16_t, BOARD_ROWS>> &cellRows,
    const std::vector<int> &bestBucketForCell, const std::vector<uint8_t> &cellIsGuidedOut,
    const std::vector<uint8_t> &cellFitsKey, const std::vector<double> &rawNnQ,
    std::vector<double> &nnScores, std::vector<int> &order, const TinyDasNet *nn, bool useGuide,
    double guideStatEmpty, const std::vector<double> &emptyByOff,
    const std::vector<double> &theoMaxByOff, int fhMinLine, int fhMaxLine, int terminalLines,
    int curLines, int nextP, int K, int exploreTopK, int greedyCell, Rng &rng, int &chosenCell,
    int &chosenBucket) noexcept {
  const int nCells = ws.numCells();
  const bool useNnProbe = useGuide && (rng.nextUniform01() < 0.5);
  order.clear();
  for (int i = 0; i < nCells; ++i) {
    if (i != greedyCell) {
      order.push_back(i);
    }
  }
  if (useNnProbe) {
    float childHorizon[NN_HORIZON_DIM];
    for (int i : order) {
      const int kb = bestBucketForCell[static_cast<size_t>(i)];
      if (cellIsGuidedOut[static_cast<size_t>(i)] != 0U) {
        nnScores[static_cast<size_t>(i)] =
            rawNnQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD + rtValueIndex(nextP, kb, K)];
        continue;
      }
      const auto &afterRows = cellRows[static_cast<size_t>(i)];
      const uint8_t lc = ws.cell(i).lc;
      const double rew = fhRewardAtLines18Start(curLines, lc);
      const int nextLines = curLines + static_cast<int>(lc);
      double contPts = 0.0;
      if (nextLines < terminalLines
          && nextLines >= fhMinLine
          && nextLines <= fhMaxLine
          && cellFitsKey[static_cast<size_t>(i)] != 0U) {
        const double emptyNext = emptyByOff[static_cast<size_t>(nextLines - fhMinLine)];
        if (nn->isFhRawPoints || emptyNext > 0.0) {
          const bool topClear =
              ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
          const bool canSpawn = topClear
                                || !collides20(Board20::fromRows(afterRows.data()), nextP,
                                               SPAWN_COL, PIECES_20[nextP].initialY, 0);
          if (canSpawn) {
            const float *hPtr = nullptr;
            if (nn->isFiniteHorizon()) {
              fillFhHorizonFeatures(nextLines, terminalLines, childHorizon);
              hPtr = childHorizon;
            }
            const double est = std::max(0.0, static_cast<double>(evalNnPieceBucket(
                                                 *nn, afterRows.data(), nextP, kb, K, hPtr)));
            const double scalePts =
                nn->isFhRawPoints
                    ? FH_POINT_UNIT
                    : (nn->isHorizonNormalized ? emptyNext : (emptyNext / guideStatEmpty));
            const double capPts = theoMaxByOff[static_cast<size_t>(nextLines - fhMinLine)];
            contPts = std::min(capPts, est * scalePts);
          }
        }
      }
      nnScores[static_cast<size_t>(i)] = rew + contPts;
    }
    const int hi = std::min<int>(static_cast<int>(order.size()), std::max(1, exploreTopK));
    std::partial_sort(order.begin(), order.begin() + hi, order.end(), [&](int a, int b) {
      const double sa = nnScores[static_cast<size_t>(a)];
      const double sb = nnScores[static_cast<size_t>(b)];
      return (sa != sb) ? (sa > sb) : (a < b);
    });
    chosenCell = order[static_cast<size_t>(rng.nextInt(hi))];
    chosenBucket = bestBucketForCell[static_cast<size_t>(chosenCell)];
  } else {
    const int hi = std::min<int>(static_cast<int>(order.size()), std::max(1, exploreTopK - 1));
    std::partial_sort(order.begin(), order.begin() + hi, order.end(), [&](int a, int b) {
      const double sa = ws.q(a)[rtValueIndex(nextP, bestBucketForCell[static_cast<size_t>(a)], K)];
      const double sb = ws.q(b)[rtValueIndex(nextP, bestBucketForCell[static_cast<size_t>(b)], K)];
      return (sa != sb) ? (sa > sb) : (a < b);
    });
    chosenCell = order[static_cast<size_t>(rng.nextInt(hi))];
    chosenBucket = bestBucketForCell[static_cast<size_t>(chosenCell)];
  }
}

} // namespace detail

// On-policy finite-horizon live-RT state generator (SRTBS001 + optional SRNNF001/SRNNV001 +
// optional stationary SRTBV004 warm-up prefix). Runs games in lockstep 2-line bands (capping
// active FH page cache at 8 slices = ~3.4 GB at 15M K=2), records ONLY boards visited inside
// [fhMinLine .. fhTb.maxLines()], expands core FH siblings, and merges/evicts down to
// cfg.maxBoards (deterministic 1T == MT when cfg.targetBoards == 0). When `onPrefixComplete` is
// provided, it fires once as soon as the final mega-batch finishes Phase A (and before
// finalization) so callers can immediately reclaim prefixTb RAM.
// Precondition: priorBoards is strictly sorted and unique.
inline std::vector<BoardKey>
generateStateSetFhRt20(const StateGenConfig20 &cfg, const IndexedFhDasTablebase &fhTb,
                       const DasRtMoveTables &tables, const TinyDasNet *nn,
                       const IndexedDasRtTablebase *prefixTb, const TinyDasNet *prefixNn,
                       const std::vector<BoardKey> &priorBoards, StateGenStats20 &statsOut,
                       const std::function<void()> &onPrefixComplete = {}) {
  const auto t0 = std::chrono::steady_clock::now();
  statsOut = {};
  if (!fhTb.isLoaded() || fhTb.levelBand() != 19) {
    return {};
  }
  if (cfg.level != fhTb.levelBand() || cfg.rngMode != fhTb.rngMode()) {
    return {};
  }
  const int fhMinLine = (cfg.fhMinLine >= 0) ? cfg.fhMinLine : fhTb.minLines();
  const int fhMaxLine = fhTb.maxLines();
  const int terminalLines = fhTb.terminalLines();
  if (fhMinLine < fhTb.minLines() || fhMinLine > fhMaxLine || terminalLines <= fhMaxLine) {
    return {};
  }
  if (!detail::validateFhPrefixInputs(fhTb, prefixTb, prefixNn, cfg.prefix)) {
    return {};
  }
  const int K = fhTb.numDasBuckets();
  const int vpb = NUM_PIECES * K;
  const RngMode rngMode = fhTb.rngMode();
  if (nn != nullptr && nn->isLoaded()) {
    if (nn->rngMode != rngMode || !nnSupportsDasBuckets(*nn, K)) {
      return {};
    }
  }

  const bool hasPrefix = (prefixTb != nullptr && prefixTb->isLoaded());
  const StepDiscountTable20 prefixDisc =
      hasPrefix ? StepDiscountTable20::make(prefixTb->gamma(), prefixTb->discountMode())
                : StepDiscountTable20::make(0.975, DiscountMode::PerLine);
  const bool hasGuide = (nn != nullptr && nn->isLoaded() && nnSupportsDasBuckets(*nn, K));
  double guideStatEmpty = (std::isfinite(cfg.guideStatEmptyVal) && cfg.guideStatEmptyVal > 0.0)
                              ? cfg.guideStatEmptyVal
                              : 0.0;
  if (!(guideStatEmpty > 0.0)
      && hasPrefix
      && std::isfinite(prefixTb->emptyBoardValue())
      && prefixTb->emptyBoardValue() > 0.0) {
    guideStatEmpty = prefixTb->emptyBoardValue();
  }
  if (hasGuide && !nn->isFiniteHorizon() && !(guideStatEmpty > 0.0)) {
    guideStatEmpty = evalNnEmptyBoardExpectedRt(*nn, K, rngMode);
  }
  const bool useGuide = hasGuide && (nn->isFiniteHorizon() || guideStatEmpty > 0.0);

  const int lineSpan = fhMaxLine - fhMinLine + 1;
  std::vector<double> emptyByOff(static_cast<size_t>(lineSpan), 0.0);
  std::vector<double> theoMaxByOff(static_cast<size_t>(lineSpan), 0.0);
  for (int l = fhMinLine; l <= fhMaxLine; ++l) {
    const size_t off = static_cast<size_t>(l - fhMinLine);
    const double ev = fhTb.emptyBoardValueAt(l);
    emptyByOff[off] = (std::isfinite(ev) && ev > 0.0) ? ev : 0.0;
    theoMaxByOff[off] = fhTheoreticalMaxScore(l, terminalLines, 0.0);
  }

  const int threads = std::max(1, cfg.numThreads);
  const auto transProb = detail::buildTransitionProbMatrix(rngMode);

  ShardedVisitCounter20 counter;
  detail::LiveStateGenProgress20 progress(priorBoards, cfg, t0);
  detail::PersistentWorkerPool pool(threads);

  // Board20 (alignas(64)) placed first packs GameSlot cleanly to 128 bytes (2 cache lines).
  // `started` & `recordedMoves` defer progress.onGameFinished to mega-batch end so each game is
  // counted once across all 2-line bands without double-counting.
  struct GameSlot {
    Board20 board = Board20::empty();
    Rng rng{0ULL};
    uint64_t recordedMoves = 0;
    int curP = 0;
    int nextP = 0;
    int bucket = 0;
    int lines = 0;
    int step = 0;
    bool usePrefix = false;
    bool started = false;
    bool alive = false;
  };
  static_assert(sizeof(GameSlot) <= 128, "GameSlot should stay packed within 128 bytes");

  struct alignas(128) WorkerScratch {
    std::unique_ptr<RtDecisionWorkspace> ws;
    std::unique_ptr<detail::VisitBatchRecorder20> recorder;
    std::vector<std::array<uint16_t, BOARD_ROWS>> cellRows;
    std::vector<int> bestBucketForCell;
    std::vector<uint8_t> cellIsGuidedOut;
    std::vector<uint8_t> cellFitsKey;
    std::vector<double> inTbQ;
    std::vector<double> rawNnQ;
    std::vector<double> nnScores;
    std::vector<int> order;
  };
  std::vector<WorkerScratch> workerScratch(static_cast<size_t>(threads));
  for (int tid = 0; tid < threads; ++tid) {
    auto &w = workerScratch[static_cast<size_t>(tid)];
    w.ws = std::make_unique<RtDecisionWorkspace>();
    w.recorder = std::make_unique<detail::VisitBatchRecorder20>(counter, progress, tid);
    w.cellRows.resize(RtDecisionWorkspace::MAX_CELLS);
    w.bestBucketForCell.resize(RtDecisionWorkspace::MAX_CELLS, 0);
    w.cellIsGuidedOut.resize(RtDecisionWorkspace::MAX_CELLS, 0);
    w.cellFitsKey.resize(RtDecisionWorkspace::MAX_CELLS, 0);
    if (useGuide) {
      w.inTbQ.resize(static_cast<size_t>(RtDecisionWorkspace::MAX_CELLS) * MAX_RT_VALUES_PER_BOARD,
                     0.0);
      w.rawNnQ.resize(static_cast<size_t>(RtDecisionWorkspace::MAX_CELLS) * MAX_RT_VALUES_PER_BOARD,
                      0.0);
    }
    w.nnScores.resize(RtDecisionWorkspace::MAX_CELLS, 0.0);
    w.order.reserve(RtDecisionWorkspace::MAX_CELLS);
  }

  // BAND_WIDTH=2 bounds active FH page cache to 8 slices (~3.4 GB at 15M K=2). Large mega-batches
  // (up to 262,144 games = 32 MB of GameSlots for fixed runs; scaled with targetBoards otherwise)
  // amortize NVMe sweeps so multi-slice files are streamed only 1-few times total.
  constexpr int BAND_WIDTH = 2;
  const int megaBatchCap =
      (cfg.targetBoards == 0U)
          ? std::max(1, std::min(cfg.numGames, 262144))
          : ((cfg.targetBoards < 100000U) ? 256 : ((cfg.targetBoards < 1000000U) ? 16384 : 65536));
  bool prefixReleased = false;
  std::vector<GameSlot> games;

  for (int baseG = 0; baseG < cfg.numGames; baseG += megaBatchCap) {
    if (cfg.targetBoards > 0U && progress.targetReached()) {
      break;
    }
    const int batchCount = std::min(megaBatchCap, cfg.numGames - baseG);
    games.resize(static_cast<size_t>(batchCount));
    for (int local = 0; local < batchCount; ++local) {
      const int g = baseG + local;
      GameSlot &gs = games[static_cast<size_t>(local)];
      gs.rng = Rng(cfg.baseSeed + static_cast<uint64_t>(g) * 1009ULL);
      gs.board = Board20::empty();
      gs.curP = gs.rng.sampleOpeningPiece(rngMode);
      gs.nextP = gs.rng.sampleNextPiece(rngMode, gs.curP);
      gs.bucket = K - 1;
      gs.lines = fhMinLine;
      gs.step = 0;
      gs.usePrefix = hasPrefix && !detail::shouldSkipPrefixWarmup(g, cfg.prefix.emptyStartFrac);
      gs.started = false;
      gs.alive = true;
      gs.recordedMoves = 0;
    }

    // Phase A: warm up prefix-enabled games on stationary TB before paging in FH slices.
    if (hasPrefix) {
      std::atomic<int> nextWarm{0};
      pool.run([&](int tid) {
        WorkerScratch &w = workerScratch[static_cast<size_t>(tid)];
        detail::RtPrefixWarmupScratch scratch{w.ws.get(), &w.cellRows, &w.bestBucketForCell,
                                              &w.cellIsGuidedOut};
        while (true) {
          const int chunkStart = nextWarm.fetch_add(16, std::memory_order_relaxed);
          if (chunkStart >= batchCount) {
            break;
          }
          const int chunkEnd = std::min(batchCount, chunkStart + 16);
          for (int local = chunkStart; local < chunkEnd; ++local) {
            GameSlot &gs = games[static_cast<size_t>(local)];
            if (!gs.alive || !gs.usePrefix) {
              continue;
            }
            int overshoot = 0;
            const bool survived = detail::runStationaryPrefixWarmupRt20(
                gs.board, gs.curP, gs.nextP, gs.bucket, gs.rng, *prefixTb, prefixNn, tables,
                prefixDisc, transProb, cfg.prefix, scratch, overshoot);
            if (!survived) {
              gs.alive = false;
              gs.started = true;
              continue;
            }
            gs.lines = fhMinLine + overshoot;
            if (gs.lines >= terminalLines || gs.lines > fhMaxLine || !fhTb.hasLineCount(gs.lines)) {
              gs.alive = false;
              gs.started = true;
            }
          }
        }
      });
      if (!prefixReleased && (baseG + batchCount >= cfg.numGames) && onPrefixComplete) {
        onPrefixComplete();
        prefixReleased = true;
      }
    }

    // Phase B: lockstep 2-line band sweep across [fhMinLine .. fhMaxLine].
    fhTb.adviseLineRangeWillNeed(fhMinLine, std::min(fhMaxLine, fhMinLine + BAND_WIDTH + 3));

    int stoppedBandEnd = fhMaxLine + 1;
    for (int bandStart = fhMinLine; bandStart <= fhMaxLine; bandStart += BAND_WIDTH) {
      if (cfg.targetBoards > 0U && progress.targetReached()) {
        stoppedBandEnd = bandStart;
        break;
      }
      const int bandEnd = std::min(fhMaxLine + 1, bandStart + BAND_WIDTH);
      const int prefLo = bandStart + BAND_WIDTH + 4;
      const int prefHi = std::min(fhMaxLine, bandEnd + BAND_WIDTH + 3);
      if (prefLo <= prefHi) {
        fhTb.adviseLineRangeWillNeed(prefLo, prefHi);
      }

      std::atomic<int> nextLocal{0};
      std::atomic<bool> anyAliveAfterBand{false};
      pool.run([&](int tid) {
        WorkerScratch &w = workerScratch[static_cast<size_t>(tid)];
        RtDecisionWorkspace *ws = w.ws.get();
        detail::VisitBatchRecorder20 &rec = *w.recorder;
        float childRow[MAX_RT_VALUES_PER_BOARD];
        bool localAnyAlive = false;

        while (true) {
          if (cfg.targetBoards > 0U && rec.shouldStop()) {
            break;
          }
          const int chunkStart = nextLocal.fetch_add(16, std::memory_order_relaxed);
          if (chunkStart >= batchCount) {
            break;
          }
          const int chunkEnd = std::min(batchCount, chunkStart + 16);
          for (int local = chunkStart; local < chunkEnd; ++local) {
            if (cfg.targetBoards > 0U && rec.shouldStop()) {
              break;
            }
            GameSlot &gs = games[static_cast<size_t>(local)];
            if (!gs.alive) {
              continue;
            }
            if (gs.lines >= bandEnd) {
              localAnyAlive = true;
              continue;
            }
            gs.started = true;

            while (gs.alive && gs.lines < bandEnd && gs.step < cfg.maxPiecesPerGame) {
              const int curLines = gs.lines;
              if (curLines < fhMinLine || curLines > fhMaxLine || !fhTb.hasLineCount(curLines)) {
                gs.alive = false;
                break;
              }

              BoardKey curKey{};
              const bool hasKey = encodeBoardKey(gs.board.rows(), curKey, gs.board.topNonEmptyRow);
              rec.recordBoard(hasKey, curKey);
              gs.recordedMoves++;

              // Warmed-up games continue mid-game under live RT; empty starts get piece-0 zeroRt.
              const int repDas = dasBucketRepresentativeCharge(gs.bucket, K);
              const bool zeroRt = (!gs.usePrefix && gs.step == 0);
              ws->search(tables, gs.board, gs.curP, &repDas, 1, /*forceZeroRt=*/zeroRt);
              const int nCells = ws->numCells();
              if (nCells == 0) {
                gs.alive = false;
                break;
              }

              bool bestBucketsReady = false;
              auto ensureBestBuckets = [&]() noexcept {
                if (!bestBucketsReady) {
                  bestBucketsReady = true;
                  detail::computeBestBucketForCells(*ws, K, w.bestBucketForCell.data());
                }
              };

              bool anyInTb = false;
              for (int i = 0; i < nCells; ++i) {
                auto &afterRows = w.cellRows[static_cast<size_t>(i)];
                const uint8_t lc = ws->computeAfterRows(gs.board, gs.curP, i, afterRows.data());
                const double rew = fhRewardAtLines18Start(curLines, lc);
                const int nextLines = curLines + static_cast<int>(lc);
                double *qc = ws->q(i);
                w.cellIsGuidedOut[static_cast<size_t>(i)] = 0;
                w.cellFitsKey[static_cast<size_t>(i)] = 0;

                if (nextLines >= terminalLines) {
                  anyInTb = true;
                  for (int o = 0; o < vpb; ++o) {
                    qc[o] = rew;
                  }
                  continue;
                }

                const int startRow =
                    (lc == 0) ? std::max(0, std::min(static_cast<int>(gs.board.topNonEmptyRow),
                                                     static_cast<int>(ws->cell(i).y)))
                              : 0;
                BoardKey afterKey;
                const bool fitsKey = encodeBoardKey(afterRows.data(), afterKey, startRow);
                w.cellFitsKey[static_cast<size_t>(i)] = fitsKey ? 1 : 0;

                if (fitsKey && fhTb.lookupSlice(nextLines, afterKey, childRow)) {
                  anyInTb = true;
                  for (int o = 0; o < vpb; ++o) {
                    qc[o] = rew + static_cast<double>(childRow[o]);
                  }
                } else {
                  const bool inSliceRange = (nextLines >= fhMinLine && nextLines <= fhMaxLine);
                  const double emptyNext =
                      inSliceRange ? emptyByOff[static_cast<size_t>(nextLines - fhMinLine)] : 0.0;
                  // Gate NN continuation strictly on fitsKey (!fitsKey / >= 10 holes -> 0.0).
                  if (useGuide && fitsKey && (nn->isFhRawPoints || emptyNext > 0.0)) {
                    w.cellIsGuidedOut[static_cast<size_t>(i)] = 1;
                    const bool topClear =
                        ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
                    const Board20 bAfter =
                        topClear ? Board20::empty() : Board20::fromRows(afterRows.data());
                    const double capNext =
                        inSliceRange ? theoMaxByOff[static_cast<size_t>(nextLines - fhMinLine)]
                                     : fhTheoreticalMaxScore(nextLines, terminalLines, 0.0);
                    detail::fillFhGuidedOutCellQ(
                        *nn, afterRows.data(), K, nextLines, terminalLines, rew, emptyNext, capNext,
                        guideStatEmpty, cfg.outMargin, topClear, bAfter, /*knownPiece=*/-1,
                        /*knownCanSpawn=*/false,
                        &w.inTbQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD],
                        &w.rawNnQ[static_cast<size_t>(i) * MAX_RT_VALUES_PER_BOARD]);
                  } else {
                    for (int o = 0; o < vpb; ++o) {
                      qc[o] = rew;
                    }
                  }
                }
              }

              if (useGuide) {
                detail::applyGuidedOutCellsQ(*ws, w.cellIsGuidedOut, w.inTbQ, w.rawNnQ, anyInTb,
                                             vpb);
              }

              int greedyCell = 0;
              int greedyBucket = 0;
              if (zeroRt) {
                ensureBestBuckets();
                detail::chooseZeroRtGreedyCell(*ws, w.bestBucketForCell, gs.nextP, K, greedyCell,
                                               greedyBucket);
              } else {
                const RtDecisionWorkspace::Choice ch =
                    ws->chooseAction(0, K, transProb[static_cast<size_t>(gs.curP)]);
                if (!ch.any) {
                  gs.alive = false;
                  break;
                }
                greedyCell = ch.cellForNext[gs.nextP];
                greedyBucket = ch.bucketForNext[gs.nextP];
              }

              int chosenCell = greedyCell;
              int chosenBucket = greedyBucket;
              if (cfg.epsilon > 0.0 && nCells > 1 && gs.rng.nextUniform01() < cfg.epsilon) {
                ensureBestBuckets();
                detail::chooseFhExploreMove(
                    *ws, w.cellRows, w.bestBucketForCell, w.cellIsGuidedOut, w.cellFitsKey,
                    w.rawNnQ, w.nnScores, w.order, nn, useGuide, guideStatEmpty, emptyByOff,
                    theoMaxByOff, fhMinLine, fhMaxLine, terminalLines, curLines, gs.nextP, K,
                    cfg.exploreTopK, greedyCell, gs.rng, chosenCell, chosenBucket);
              }

              gs.board = Board20::fromRows(w.cellRows[static_cast<size_t>(chosenCell)].data());
              gs.bucket = chosenBucket;
              gs.lines += static_cast<int>(ws->cell(chosenCell).lc);
              gs.step++;
              gs.curP = gs.nextP;
              gs.nextP = gs.rng.sampleNextPiece(rngMode, gs.curP);
              if (gs.lines >= terminalLines
                  || gs.lines > fhMaxLine
                  || !fhTb.hasLineCount(gs.lines)) {
                gs.alive = false;
              }
            }
            if (gs.alive && gs.step < cfg.maxPiecesPerGame) {
              localAnyAlive = true;
            }
          }
        }
        if (cfg.targetBoards > 0U) {
          rec.flush();
        }
        if (localAnyAlive) {
          anyAliveAfterBand.store(true, std::memory_order_relaxed);
        }
      });

      fhTb.adviseSlicesDontNeedBefore(bandStart, bandEnd);
      if (cfg.verbose && batchCount >= 16384 && (((bandStart - fhMinLine) / BAND_WIDTH) % 4 == 3)) {
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("  [gen-fh] batch %d..%d/%d | band L=%d..%d | %.1fs\n", baseG + 1,
               baseG + batchCount, cfg.numGames, bandStart, bandEnd - 1, elapsed);
        fflush(stdout);
      }
      if (!anyAliveAfterBand.load(std::memory_order_relaxed)) {
        stoppedBandEnd = bandEnd;
        break;
      }
    }

    if (stoppedBandEnd <= fhMaxLine) {
      fhTb.adviseLineRangeDontNeed(stoppedBandEnd, fhMaxLine);
    }
    for (int local = 0; local < batchCount; ++local) {
      if (games[static_cast<size_t>(local)].started) {
        progress.onGameFinished(games[static_cast<size_t>(local)].recordedMoves);
      }
    }
  }

  if (hasPrefix && !prefixReleased && onPrefixComplete) {
    onPrefixComplete();
    prefixReleased = true;
  }

  uint64_t totalInKeyMoves = 0;
  for (auto &w : workerScratch) {
    w.recorder->flush();
    totalInKeyMoves += w.recorder->inKeyMoves();
  }
  workerScratch.clear();

  const int anchorLine = std::min(fhMaxLine, std::max(fhMinLine, (fhMinLine + fhMaxLine) / 2));
  std::vector<std::pair<BoardKey, uint32_t>> rawEntries = counter.drainAndRelease();
  std::vector<BoardKey> coreSiblings = detail::expandCoreSiblingsFhRt20(
      rawEntries, cfg, fhTb, anchorLine, tables, nn, guideStatEmpty);
  return detail::finalizeStateGen20(rawEntries, priorBoards, coreSiblings, cfg, &fhTb, nn, progress,
                                    totalInKeyMoves, t0, statsOut, anchorLine, guideStatEmpty);
}

} // namespace das

#endif // DAS_TABLEBASE_STATE_GEN_20ROW_HPP
