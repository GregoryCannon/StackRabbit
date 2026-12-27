#ifndef DAS_TABLEBASE_IO_20ROW_HPP
#define DAS_TABLEBASE_IO_20ROW_HPP

#include "core_20row.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace das {

static_assert(std::numeric_limits<float>::is_iec559,
              "Tablebase binary format requires IEEE-754 float");

inline constexpr char STATES_V2_MAGIC[8] = {'S', 'R', 'S', 'T', 'V', '0', '0', '2'};
inline constexpr char TABLEBASE_V3_MAGIC[8] = {'S', 'R', 'T', 'B', 'V', '0', '0', '3'};
inline constexpr char TABLEBASE_V4_MAGIC[8] = {'S', 'R', 'T', 'B', 'V', '0', '0', '4'};
inline constexpr char NNB_TB_MAGIC[8] = {'S', 'R', 'T', 'B', 'N', '0', '0', '2'};
inline constexpr uint32_t KEY_ENCODING_K16_OPT2C = 1U;
inline constexpr uint32_t REWARD_MODE_NORM_TETRIS = 0U;
inline constexpr uint32_t TB_FLAG_DISCOUNT_PER_LINE = 1U;
inline constexpr uint32_t TB_FLAG_INPUT_30HZ = 1U << 1;
inline constexpr uint32_t TB_V3_FLAGS_MASK = TB_FLAG_DISCOUNT_PER_LINE | TB_FLAG_INPUT_30HZ;
inline constexpr uint32_t TB_V4_MOVE_SLOW_TAPS = 1U << 0;
inline constexpr uint32_t TB_V4_MOVE_POLE_VAULTS = 1U << 1;
inline constexpr uint32_t TB_V4_MOVE_QUICKTAPS = 1U << 2;
inline constexpr uint32_t TB_V4_MOVE_TUCKS = 1U << 3;
inline constexpr uint32_t TB_V4_MOVE_FLAGS_MASK =
    TB_V4_MOVE_SLOW_TAPS | TB_V4_MOVE_POLE_VAULTS | TB_V4_MOVE_QUICKTAPS | TB_V4_MOVE_TUCKS;
inline constexpr int MAX_DAS_BUCKETS = 3;
inline constexpr double MISSING_BOARD_VALUE = -1.0;
inline constexpr uint32_t INVALID_BOARD_ID = UINT32_MAX;

struct StatesHeaderV2 {
  char magic[8];
  uint64_t numBoards;
  uint32_t keyEncoding; // KEY_ENCODING_K16_OPT2C (1)
  uint32_t keyBytes;    // 16
  uint32_t maxRows;     // 20
  uint32_t maxHoles;    // 9
};
static_assert(sizeof(StatesHeaderV2) == 32, "StatesHeaderV2 must be 32 bytes");

struct TablebaseHeaderV3 {
  char magic[8];
  uint64_t numBoards;
  uint32_t keyEncoding;        // KEY_ENCODING_K16_OPT2C (1)
  uint32_t keyBytes;           // 16
  uint32_t maxRows;            // 20
  uint32_t maxHoles;           // 9
  uint32_t rngMode;            // 0 = Uniform, 1 = Nes
  uint32_t rewardMode;         // 0 = NormTetris
  uint32_t level;              // 18, 19, or 29
  uint32_t lineCount;          // 0 = stationary
  uint32_t reactionTimeFrames; // 0 for standard V(b, c)
  uint32_t flags;              // Bit 0: PerLine; Bit 1: 30 Hz input; bits 2..31 reserved (0)
  double gamma;                // Discount factor in (0, 1]
  double emptyBoardValue;      // E[V(0, c)] under rngMode, or MISSING_BOARD_VALUE
  double bellmanResidual;
};
static_assert(sizeof(TablebaseHeaderV3) == 80, "TablebaseHeaderV3 must be 80 bytes");

// Alignment-safe 44-byte on-disk record: 16-byte BoardKey + 7 float32 values.
struct PackedDasRecord {
  uint8_t keyBytes[16];
  uint8_t valueBytes[NUM_PIECES * sizeof(float)];

  BoardKey key() const noexcept {
    BoardKey k;
    std::memcpy(&k, keyBytes, sizeof(k));
    return k;
  }

  float value(int pieceIdx) const noexcept {
    assert(pieceIdx >= 0 && pieceIdx < NUM_PIECES);
    float v = 0.0f;
    std::memcpy(&v, valueBytes + static_cast<size_t>(pieceIdx) * sizeof(float), sizeof(v));
    return v;
  }

  void copyValues(float out[NUM_PIECES]) const noexcept {
    std::memcpy(out, valueBytes, sizeof(valueBytes));
  }

  bool hasValidValues() const noexcept {
    for (int c = 0; c < NUM_PIECES; ++c) {
      const float v = value(c);
      if (!std::isfinite(v) || v < 0.0f) {
        return false;
      }
    }
    return true;
  }

  static PackedDasRecord make(BoardKey k, const float vals[NUM_PIECES]) noexcept {
    PackedDasRecord rec{};
    std::memcpy(rec.keyBytes, &k, sizeof(k));
    std::memcpy(rec.valueBytes, vals, sizeof(rec.valueBytes));
    return rec;
  }
};
static_assert(sizeof(PackedDasRecord) == 44, "PackedDasRecord must be 44 bytes");

namespace detail {

// Reusable worker pool avoiding OS thread spawn/join churn across MPI chunks and Adam batches.
class PersistentWorkerPool {
public:
  explicit PersistentWorkerPool(int numThreads) : numThreads_(std::max(1, numThreads)) {
    if (numThreads_ > 1) {
      workers_.reserve(static_cast<size_t>(numThreads_ - 1));
      for (int tid = 1; tid < numThreads_; ++tid) {
        workers_.emplace_back([this, tid]() { workerLoop(tid); });
      }
    }
  }

  PersistentWorkerPool(const PersistentWorkerPool &) = delete;
  PersistentWorkerPool &operator=(const PersistentWorkerPool &) = delete;

  ~PersistentWorkerPool() {
    if (!workers_.empty()) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        ++epoch_;
      }
      cvWork_.notify_all();
      for (auto &w : workers_) {
        w.join();
      }
    }
  }

  int numThreads() const noexcept { return numThreads_; }

  template <typename Fn> void run(Fn &&fn) {
    if (numThreads_ <= 1) {
      fn(0);
      return;
    }
    std::function<void(int)> task(std::forward<Fn>(fn));
    {
      std::lock_guard<std::mutex> lk(mu_);
      currentTask_ = &task;
      remaining_ = numThreads_ - 1;
      ++epoch_;
    }
    cvWork_.notify_all();
    task(0);
    {
      std::unique_lock<std::mutex> lk(mu_);
      cvDone_.wait(lk, [&]() { return remaining_ == 0; });
      currentTask_ = nullptr;
    }
  }

  template <typename Fn>
  void runSubrange(size_t beginIdx, size_t endIdx, size_t minParallelWork, Fn &&fn) {
    if (beginIdx >= endIdx) {
      return;
    }
    const size_t total = endIdx - beginIdx;
    if (total < minParallelWork || numThreads_ <= 1) {
      fn(0, beginIdx, endIdx);
      return;
    }
    const int nActive = static_cast<int>(std::min<size_t>(static_cast<size_t>(numThreads_), total));
    run([&](int tid) {
      if (tid >= nActive)
        return;
      const size_t subBegin =
          beginIdx + (total * static_cast<size_t>(tid)) / static_cast<size_t>(nActive);
      const size_t subEnd =
          beginIdx + (total * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nActive);
      if (subBegin < subEnd) {
        fn(tid, subBegin, subEnd);
      }
    });
  }

private:
  int numThreads_ = 1;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cvWork_;
  std::condition_variable cvDone_;
  uint64_t epoch_ = 0;
  int remaining_ = 0;
  bool stop_ = false;
  std::function<void(int)> *currentTask_ = nullptr;

  void workerLoop(int tid) {
    uint64_t seenEpoch = 0;
    while (true) {
      std::function<void(int)> *task = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cvWork_.wait(lk, [&]() { return epoch_ != seenEpoch; });
        seenEpoch = epoch_;
        if (stop_) {
          return;
        }
        task = currentTask_;
      }
      if (task != nullptr) {
        (*task)(tid);
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (--remaining_ == 0) {
          cvDone_.notify_one();
        }
      }
    }
  }
};

inline bool isSameFilePath(const std::string &a, const std::string &b) {
  if (a.empty() || b.empty()) {
    return false;
  }
  if (a == b) {
    return true;
  }
  std::error_code ec;
  if (std::filesystem::exists(a, ec) && std::filesystem::exists(b, ec)) {
    return std::filesystem::equivalent(a, b, ec) && !ec;
  }
  const auto ca = std::filesystem::weakly_canonical(a, ec);
  if (ec) {
    return false;
  }
  const auto cb = std::filesystem::weakly_canonical(b, ec);
  if (ec) {
    return false;
  }
  return ca == cb;
}

template <typename Fn>
inline void runWorkerPool(int threads, size_t totalWork, size_t minParallelWork, Fn &&fn) {
  const int nThreads = (totalWork < minParallelWork || threads <= 1) ? 1 : threads;
  if (nThreads == 1) {
    fn(0);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(nThreads));
  for (int tid = 0; tid < nThreads; ++tid) {
    workers.emplace_back(fn, tid);
  }
  for (auto &w : workers) {
    w.join();
  }
}

inline bool validateSortedKeys(const std::vector<BoardKey> &sortedKeys, std::string *errOut) {
  for (size_t i = 0; i < sortedKeys.size(); ++i) {
    if (!isValidBoardKey(sortedKeys[i])) {
      if (errOut) {
        *errOut = "Invalid BoardKey at index " + std::to_string(i);
      }
      return false;
    }
    if (i > 0 && sortedKeys[i] <= sortedKeys[i - 1]) {
      if (errOut) {
        *errOut = "BoardKeys must be strictly sorted ascending with no duplicates";
      }
      return false;
    }
  }
  return true;
}

inline bool validateTbHeaderV3(const TablebaseHeaderV3 &hdr, uint64_t payloadBytes,
                               const std::string &path, std::string *errOut) {
  if (std::memcmp(hdr.magic, TABLEBASE_V3_MAGIC, sizeof(TABLEBASE_V3_MAGIC)) != 0) {
    if (errOut)
      *errOut = "Invalid SRTBV003 magic in: " + path;
    return false;
  }
  if (hdr.keyEncoding != KEY_ENCODING_K16_OPT2C
      || hdr.keyBytes != sizeof(BoardKey)
      || hdr.maxRows != BOARD_ROWS
      || hdr.maxHoles != KEY_MAX_HOLES) {
    if (errOut)
      *errOut = "Unsupported key geometry/encoding in SRTBV003: " + path;
    return false;
  }
  if (hdr.rngMode > 1U
      || hdr.rewardMode != REWARD_MODE_NORM_TETRIS
      || (hdr.flags & ~TB_V3_FLAGS_MASK) != 0U) {
    if (errOut)
      *errOut = "Unsupported rngMode/rewardMode/flags in SRTBV003: " + path;
    return false;
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    if (errOut)
      *errOut = "Unsupported level in SRTBV003: " + path;
    return false;
  }
  if (!std::isfinite(hdr.gamma) || hdr.gamma <= 0.0 || hdr.gamma > 1.0) {
    if (errOut)
      *errOut = "Invalid gamma in SRTBV003: " + path;
    return false;
  }
  if (!std::isfinite(hdr.emptyBoardValue)
      || !std::isfinite(hdr.bellmanResidual)
      || hdr.bellmanResidual < 0.0) {
    if (errOut)
      *errOut = "Invalid header metrics in SRTBV003: " + path;
    return false;
  }
  if (payloadBytes % sizeof(PackedDasRecord) != 0
      || payloadBytes / sizeof(PackedDasRecord) != hdr.numBoards) {
    if (errOut)
      *errOut = "File size mismatch for SRTBV003 payload in: " + path;
    return false;
  }
  return true;
}

inline size_t fastRange64(uint64_t hash, size_t range) noexcept {
#if defined(__SIZEOF_INT128__)
  return static_cast<size_t>(
      (static_cast<unsigned __int128>(hash) * static_cast<unsigned __int128>(range)) >> 64);
#else
  return static_cast<size_t>(hash % static_cast<uint64_t>(range));
#endif
}

// Writes a binary file atomically via a same-directory `.tmp.<pid>` staging file and rename,
// creating missing parent directories and removing the staging file on any I/O failure.
template <typename WriteFn>
inline bool writeFileAtomically(const std::string &path, WriteFn &&writeFn, const char *label,
                                std::string *errOut) {
  if (path.empty()) {
    if (errOut) {
      *errOut = std::string("Cannot write ") + label + " to an empty path";
    }
    return false;
  }
  std::error_code ec;
  const std::filesystem::path targetPath(path);
  if (targetPath.has_parent_path()) {
    std::filesystem::create_directories(targetPath.parent_path(), ec);
    if (ec) {
      if (errOut) {
        *errOut =
            std::string("Failed to create parent directories for ") + path + ": " + ec.message();
      }
      return false;
    }
  }

  const unsigned long long pid =
#ifndef _WIN32
      static_cast<unsigned long long>(::getpid());
#else
      0ULL;
#endif
  const std::string tmpPath = path + ".tmp." + std::to_string(pid);
  {
    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    if (!out) {
      if (errOut) {
        *errOut = std::string("Failed to open temporary ") + label + " output: " + tmpPath;
      }
      return false;
    }
    if (!writeFn(out, tmpPath, errOut)) {
      out.close();
      std::error_code rmEc;
      std::filesystem::remove(tmpPath, rmEc);
      return false;
    }
    out.flush();
    out.close();
    if (!out) {
      if (errOut) {
        *errOut = std::string("Failed flushing ") + label + " output: " + tmpPath;
      }
      std::error_code rmEc;
      std::filesystem::remove(tmpPath, rmEc);
      return false;
    }
  }

  std::filesystem::rename(tmpPath, path, ec);
  if (ec) {
    if (errOut) {
      *errOut = std::string("Failed renaming temporary ")
                + label
                + " file to "
                + path
                + ": "
                + ec.message();
    }
    std::error_code rmEc;
    std::filesystem::remove(tmpPath, rmEc);
    return false;
  }
  return true;
}

} // namespace detail

// Writes strictly sorted BoardKeys atomically to an SRSTV002 file.
inline bool writeStatesFileV2(const std::string &path, const std::vector<BoardKey> &sortedKeys,
                              std::string *errOut = nullptr) {
  if (!detail::validateSortedKeys(sortedKeys, errOut)) {
    return false;
  }
  StatesHeaderV2 hdr{};
  std::memcpy(hdr.magic, STATES_V2_MAGIC, sizeof(STATES_V2_MAGIC));
  hdr.numBoards = static_cast<uint64_t>(sortedKeys.size());
  hdr.keyEncoding = KEY_ENCODING_K16_OPT2C;
  hdr.keyBytes = sizeof(BoardKey);
  hdr.maxRows = BOARD_ROWS;
  hdr.maxHoles = KEY_MAX_HOLES;

  return detail::writeFileAtomically(
      path,
      [&](std::ofstream &out, const std::string &tmpPath, std::string *err) {
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        if (!sortedKeys.empty()) {
          constexpr size_t CHUNK = 65536;
          for (size_t off = 0; off < sortedKeys.size(); off += CHUNK) {
            const size_t cnt = std::min(CHUNK, sortedKeys.size() - off);
            out.write(reinterpret_cast<const char *>(sortedKeys.data() + off),
                      static_cast<std::streamsize>(cnt * sizeof(BoardKey)));
            if (!out.good()) {
              if (err) {
                *err = "I/O error writing states file: " + tmpPath;
              }
              return false;
            }
          }
        }
        if (!out.good()) {
          if (err) {
            *err = "I/O error writing states file: " + tmpPath;
          }
          return false;
        }
        return true;
      },
      "SRSTV002", errOut);
}

// Reads SRSTV002 states file with strict overflow and sortedness validation.
inline bool readStatesFileV2(const std::string &path, std::vector<BoardKey> &outKeys,
                             std::string *errOut = nullptr) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    if (errOut)
      *errOut = "Failed to open states file: " + path;
    return false;
  }
  const std::streamoff endPos = in.tellg();
  if (endPos < static_cast<std::streamoff>(sizeof(StatesHeaderV2))) {
    if (errOut)
      *errOut = "States file smaller than header: " + path;
    return false;
  }
  in.seekg(0, std::ios::beg);
  StatesHeaderV2 hdr{};
  in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
  if (!in.good() || std::memcmp(hdr.magic, STATES_V2_MAGIC, sizeof(STATES_V2_MAGIC)) != 0) {
    if (errOut)
      *errOut = "Invalid SRSTV002 magic in: " + path;
    return false;
  }
  if (hdr.keyEncoding != KEY_ENCODING_K16_OPT2C
      || hdr.keyBytes != sizeof(BoardKey)
      || hdr.maxRows != BOARD_ROWS
      || hdr.maxHoles != KEY_MAX_HOLES) {
    if (errOut)
      *errOut = "Unsupported key geometry/encoding in SRSTV002: " + path;
    return false;
  }
  const uint64_t payloadBytes = static_cast<uint64_t>(endPos) - sizeof(StatesHeaderV2);
  if (payloadBytes % sizeof(BoardKey) != 0 || payloadBytes / sizeof(BoardKey) != hdr.numBoards) {
    if (errOut)
      *errOut = "States file size mismatch: " + path;
    return false;
  }
  if (hdr.numBoards
      > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(BoardKey))) {
    if (errOut)
      *errOut = "States file board count overflows size_t";
    return false;
  }
  std::vector<BoardKey> loaded(static_cast<size_t>(hdr.numBoards));
  constexpr size_t CHUNK = 65536;
  for (size_t off = 0; off < loaded.size(); off += CHUNK) {
    const size_t cnt = std::min(CHUNK, loaded.size() - off);
    in.read(reinterpret_cast<char *>(loaded.data() + off),
            static_cast<std::streamsize>(cnt * sizeof(BoardKey)));
    if (!in.good()) {
      if (errOut)
        *errOut = "I/O error reading states file: " + path;
      return false;
    }
  }
  if (!detail::validateSortedKeys(loaded, errOut)) {
    return false;
  }
  outKeys = std::move(loaded);
  return true;
}

// Writes an SRTBV003 tablebase atomically (.tmp.<pid> + rename) after pre-validating keys and
// values so a failed write can never corrupt an existing file.
inline bool writeTablebaseV3(const std::string &path, const std::vector<BoardKey> &sortedKeys,
                             const std::vector<double> &valuesFlat, const TablebaseHeaderV3 &meta,
                             std::string *errOut = nullptr) {
  if (sortedKeys.size() > std::numeric_limits<size_t>::max() / NUM_PIECES
      || valuesFlat.size() != sortedKeys.size() * NUM_PIECES) {
    if (errOut)
      *errOut = "Value array size does not match numBoards * 7";
    return false;
  }
  if (!detail::validateSortedKeys(sortedKeys, errOut)) {
    return false;
  }
  for (double dv : valuesFlat) {
    const float fv = static_cast<float>(dv);
    if (!std::isfinite(dv) || dv < 0.0 || !std::isfinite(fv) || fv < 0.0f) {
      if (errOut)
        *errOut = "Refusing to write non-finite, overflowing, or negative TB value";
      return false;
    }
  }

  TablebaseHeaderV3 hdr = meta;
  std::memcpy(hdr.magic, TABLEBASE_V3_MAGIC, sizeof(TABLEBASE_V3_MAGIC));
  hdr.numBoards = static_cast<uint64_t>(sortedKeys.size());
  hdr.keyEncoding = KEY_ENCODING_K16_OPT2C;
  hdr.keyBytes = sizeof(BoardKey);
  hdr.maxRows = BOARD_ROWS;
  hdr.maxHoles = KEY_MAX_HOLES;

  const uint64_t payloadBytes =
      static_cast<uint64_t>(sortedKeys.size()) * static_cast<uint64_t>(sizeof(PackedDasRecord));
  if (!detail::validateTbHeaderV3(hdr, payloadBytes, path, errOut)) {
    return false;
  }

  return detail::writeFileAtomically(
      path,
      [&](std::ofstream &out, const std::string &tmpPath, std::string *err) {
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        if (!out.good()) {
          if (err) {
            *err = "I/O error writing SRTBV003 header: " + tmpPath;
          }
          return false;
        }
        constexpr size_t CHUNK = 16384;
        std::vector<PackedDasRecord> buf;
        buf.reserve(std::min(sortedKeys.size(), CHUNK));
        for (size_t i = 0; i < sortedKeys.size(); ++i) {
          float row[NUM_PIECES];
          for (int c = 0; c < NUM_PIECES; ++c) {
            row[c] = static_cast<float>(valuesFlat[i * NUM_PIECES + static_cast<size_t>(c)]);
          }
          buf.push_back(PackedDasRecord::make(sortedKeys[i], row));
          if (buf.size() == CHUNK || i + 1 == sortedKeys.size()) {
            out.write(reinterpret_cast<const char *>(buf.data()),
                      static_cast<std::streamsize>(buf.size() * sizeof(PackedDasRecord)));
            if (!out.good()) {
              if (err) {
                *err = "I/O error writing SRTBV003 file: " + tmpPath;
              }
              return false;
            }
            buf.clear();
          }
        }
        return true;
      },
      "SRTBV003", errOut);
}

// Read-only memory-mapped SRTBV003 tablebase (O(log N) binary search, transactional open).
class MappedDasTablebase {
public:
  static constexpr uint64_t NOT_FOUND = ~0ULL;

  MappedDasTablebase() = default;
  MappedDasTablebase(const MappedDasTablebase &) = delete;
  MappedDasTablebase &operator=(const MappedDasTablebase &) = delete;
  MappedDasTablebase(MappedDasTablebase &&other) noexcept { *this = std::move(other); }

  MappedDasTablebase &operator=(MappedDasTablebase &&other) noexcept {
    if (this != &other) {
      close();
      header_ = other.header_;
      records_ = other.records_;
      loaded_ = other.loaded_;
      path_ = std::move(other.path_);
#ifndef _WIN32
      mapAddr_ = other.mapAddr_;
      mapSize_ = other.mapSize_;
      other.mapAddr_ = nullptr;
      other.mapSize_ = 0;
#else
      ownedRecords_ = std::move(other.ownedRecords_);
      records_ = ownedRecords_.data();
#endif
      other.records_ = nullptr;
      other.loaded_ = false;
      other.header_ = {};
      other.path_.clear();
    }
    return *this;
  }

  ~MappedDasTablebase() { close(); }

  bool open(const std::string &path, std::string *errOut = nullptr, bool verifyRecords = false) {
    MappedDasTablebase staged;
    if (!staged.openInternal(path, errOut, verifyRecords)) {
      return false;
    }
    *this = std::move(staged);
    return true;
  }

  // Advises OS to reclaim clean file-cache pages once a sequential scan completes (e.g., index
  // build, key extraction, or warm-start load).
  void adviseDontNeed() const noexcept {
#ifndef _WIN32
    if (mapAddr_ != nullptr && mapSize_ > 0) {
      ::madvise(mapAddr_, mapSize_, MADV_DONTNEED);
    }
#endif
  }

  // Advises OS for sequential scans (e.g., single-pass index build, key extraction, or warm-start).
  void adviseSequential() const noexcept {
#ifndef _WIN32
    if (mapAddr_ != nullptr && mapSize_ > 0) {
      ::madvise(mapAddr_, mapSize_, MADV_SEQUENTIAL);
    }
#endif
  }

  // Advises OS against read-ahead thrashing during random binary-search lookups (e.g., Soft-MC).
  void adviseRandom() const noexcept {
#ifndef _WIN32
    if (mapAddr_ != nullptr && mapSize_ > 0) {
      ::madvise(mapAddr_, mapSize_, MADV_RANDOM);
    }
#endif
  }

  void close() noexcept {
#ifndef _WIN32
    if (mapAddr_ != nullptr && mapSize_ > 0) {
      ::munmap(mapAddr_, mapSize_);
    }
    mapAddr_ = nullptr;
    mapSize_ = 0;
#else
    ownedRecords_.clear();
    ownedRecords_.shrink_to_fit();
#endif
    records_ = nullptr;
    header_ = {};
    loaded_ = false;
    path_.clear();
  }

  bool isLoaded() const noexcept { return loaded_; }
  const std::string &path() const noexcept { return path_; }
  const TablebaseHeaderV3 &header() const noexcept { return header_; }
  uint64_t size() const noexcept { return loaded_ ? header_.numBoards : 0; }
  RngMode rngMode() const noexcept {
    return (header_.rngMode == 1U) ? RngMode::Nes : RngMode::Uniform;
  }
  int level() const noexcept { return static_cast<int>(header_.level); }
  int gravity() const noexcept { return getGravity20(level()); }
  double gamma() const noexcept { return header_.gamma; }
  DiscountMode discountMode() const noexcept {
    return ((header_.flags & TB_FLAG_DISCOUNT_PER_LINE) != 0U) ? DiscountMode::PerLine
                                                               : DiscountMode::PerPiece;
  }
  InputSpeed inputSpeed() const noexcept {
    return ((header_.flags & TB_FLAG_INPUT_30HZ) != 0U) ? InputSpeed::Hz30 : InputSpeed::Hz10;
  }
  double emptyBoardValue() const noexcept {
    return loaded_ ? header_.emptyBoardValue : MISSING_BOARD_VALUE;
  }
  double bellmanResidual() const noexcept { return loaded_ ? header_.bellmanResidual : 0.0; }

  BoardKey keyAt(uint64_t idx) const noexcept {
    assert(loaded_ && idx < header_.numBoards);
    return records_[idx].key();
  }

  bool recordValuesValidAt(uint64_t idx) const noexcept {
    assert(loaded_ && idx < header_.numBoards);
    return records_[idx].hasValidValues();
  }

  void copyValuesAt(uint64_t idx, float out[NUM_PIECES]) const noexcept {
    assert(loaded_ && idx < header_.numBoards);
    records_[idx].copyValues(out);
  }

  uint64_t findIndex(BoardKey target) const noexcept {
    if (!loaded_ || header_.numBoards == 0) {
      return NOT_FOUND;
    }
    uint64_t lo = 0;
    uint64_t hi = header_.numBoards;
    while (lo < hi) {
      const uint64_t mid = lo + ((hi - lo) >> 1);
      const BoardKey midKey = records_[mid].key();
      if (midKey < target) {
        lo = mid + 1;
      } else if (midKey > target) {
        hi = mid;
      } else {
        return mid;
      }
    }
    return NOT_FOUND;
  }

  bool lookup(BoardKey target, float outRow[NUM_PIECES]) const noexcept {
    const uint64_t idx = findIndex(target);
    if (idx == NOT_FOUND) {
      return false;
    }
    records_[idx].copyValues(outRow);
    return true;
  }

  bool lookupPiece(BoardKey target, int pieceIdx, float &outVal) const noexcept {
    const uint64_t idx = findIndex(target);
    if (idx == NOT_FOUND) {
      return false;
    }
    outVal = records_[idx].value(pieceIdx);
    return true;
  }

private:
  TablebaseHeaderV3 header_{};
  const PackedDasRecord *records_ = nullptr;
  bool loaded_ = false;
  std::string path_;
#ifndef _WIN32
  void *mapAddr_ = nullptr;
  size_t mapSize_ = 0;
#else
  std::vector<PackedDasRecord> ownedRecords_;
#endif

  bool openInternal(const std::string &path, std::string *errOut, bool verifyRecords) {
    path_ = path;
#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      if (errOut)
        *errOut = "Failed to open SRTBV003 file: " + path;
      return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(TablebaseHeaderV3))) {
      ::close(fd);
      if (errOut)
        *errOut = "SRTBV003 file too small or unreadable: " + path;
      return false;
    }
    const uint64_t fileSize = static_cast<uint64_t>(st.st_size);
    if (fileSize > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      ::close(fd);
      if (errOut)
        *errOut = "SRTBV003 file exceeds addressable size_t";
      return false;
    }
    void *mapped = ::mmap(nullptr, static_cast<size_t>(fileSize), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
      if (errOut)
        *errOut = "mmap failed for SRTBV003 file: " + path;
      return false;
    }
    mapAddr_ = mapped;
    mapSize_ = static_cast<size_t>(fileSize);
    std::memcpy(&header_, mapped, sizeof(header_));
    const uint64_t payloadBytes = fileSize - sizeof(TablebaseHeaderV3);
    if (!detail::validateTbHeaderV3(header_, payloadBytes, path, errOut)) {
      close();
      return false;
    }
    records_ = reinterpret_cast<const PackedDasRecord *>(static_cast<const uint8_t *>(mapped)
                                                         + sizeof(TablebaseHeaderV3));
#else
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
      if (errOut)
        *errOut = "Failed to open SRTBV003 file: " + path;
      return false;
    }
    const std::streamoff endPos = in.tellg();
    if (endPos < static_cast<std::streamoff>(sizeof(TablebaseHeaderV3))) {
      if (errOut)
        *errOut = "SRTBV003 file smaller than header: " + path;
      return false;
    }
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char *>(&header_), sizeof(header_));
    const uint64_t payloadBytes = static_cast<uint64_t>(endPos) - sizeof(TablebaseHeaderV3);
    if (!detail::validateTbHeaderV3(header_, payloadBytes, path, errOut)) {
      close();
      return false;
    }
    ownedRecords_.resize(static_cast<size_t>(header_.numBoards));
    if (!ownedRecords_.empty()) {
      in.read(reinterpret_cast<char *>(ownedRecords_.data()),
              static_cast<std::streamsize>(payloadBytes));
      if (!in.good()) {
        if (errOut)
          *errOut = "Failed reading SRTBV003 payload: " + path;
        close();
        return false;
      }
    }
    records_ = ownedRecords_.data();
#endif

    if (verifyRecords) {
      for (uint64_t i = 0; i < header_.numBoards; ++i) {
        const BoardKey k = records_[i].key();
        if (!isValidBoardKey(k) || !records_[i].hasValidValues()) {
          if (errOut)
            *errOut = "Corrupt key or value in SRTBV003 at index " + std::to_string(i);
          close();
          return false;
        }
        if (i > 0 && k <= records_[i - 1].key()) {
          if (errOut)
            *errOut = "Unsorted or duplicate key in SRTBV003 at index " + std::to_string(i);
          close();
          return false;
        }
      }
    }
    loaded_ = true;
    return true;
  }
};

// Loads sorted BoardKeys from either an SRSTV002 states file or an SRTBV003 tablebase.
inline bool loadInputBoardKeys(const std::string &path, std::vector<BoardKey> &outKeys,
                               std::string *errOut = nullptr) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (errOut)
      *errOut = "Failed to open input board file: " + path;
    return false;
  }
  char magic[8] = {};
  in.read(magic, sizeof(magic));
  if (!in.good()) {
    if (errOut)
      *errOut = "Input file smaller than 8-byte magic: " + path;
    return false;
  }
  in.close();

  if (std::memcmp(magic, STATES_V2_MAGIC, sizeof(STATES_V2_MAGIC)) == 0) {
    return readStatesFileV2(path, outKeys, errOut);
  }
  if (std::memcmp(magic, TABLEBASE_V3_MAGIC, sizeof(TABLEBASE_V3_MAGIC)) == 0) {
    MappedDasTablebase tb;
    if (!tb.open(path, errOut, /*verifyRecords=*/false)) {
      return false;
    }
    if (tb.size() > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(BoardKey))) {
      if (errOut)
        *errOut = "Tablebase board count overflows size_t";
      return false;
    }
    tb.adviseSequential();
    std::vector<BoardKey> keys(static_cast<size_t>(tb.size()));
    for (uint64_t i = 0; i < tb.size(); ++i) {
      const BoardKey k = tb.keyAt(i);
      if (!isValidBoardKey(k) || !tb.recordValuesValidAt(i)) {
        tb.adviseDontNeed();
        if (errOut)
          *errOut = "Corrupt key or value in SRTBV003 at index " + std::to_string(i);
        return false;
      }
      if (i > 0 && k <= keys[static_cast<size_t>(i - 1)]) {
        tb.adviseDontNeed();
        if (errOut)
          *errOut = "Unsorted or duplicate key in SRTBV003 at index " + std::to_string(i);
        return false;
      }
      keys[static_cast<size_t>(i)] = k;
    }
    tb.adviseDontNeed();
    outKeys = std::move(keys);
    return true;
  }
  if (errOut)
    *errOut = "Unrecognized input file magic (expected SRSTV002 or SRTBV003): " + path;
  return false;
}

// Cache-line-aligned 6-slot AoS bucket hash table: BoardKey -> uint32_t boardId.
// 128 B/bucket (6 slots = 21.33 B/slot) at ~65% load using Lemire fastrange:
//   - ~32.8 B/board (164 MB at 5M, 656 MB at 20M, 1.64 GB at 50M)
//   - Single 128 B cache-line fetch serves both key probe and boardId on hits.
class FlatBoardIndex {
public:
  static constexpr size_t SLOTS_PER_BUCKET = 6;
  // Low 54 bits of BoardKey::lo encode surface[0..9] (50 bits) + numHoles (4 bits).
  static constexpr uint64_t SURF_HOLES_MASK = (1ULL << 54) - 1ULL;

  struct alignas(128) Bucket {
    BoardKey keys[SLOTS_PER_BUCKET];
    uint32_t ids[SLOTS_PER_BUCKET];
    uint8_t pad[8];
  };
  static_assert(sizeof(Bucket) == 128, "FlatBoardIndex::Bucket must fit one 128-byte cache line");

  static uint64_t hashSurfHoles54(uint64_t sh54) noexcept {
    sh54 ^= sh54 >> 33;
    sh54 *= 0xff51afd7ed558ccdULL;
    sh54 ^= sh54 >> 33;
    sh54 *= 0xc4ceb9fe1a85ec53ULL;
    sh54 ^= sh54 >> 33;
    return sh54;
  }

  static uint64_t bloomWordMask(uint64_t h) noexcept {
    // Low bits [0..28] select the Bloom word (up to 2^32 boards); bits [32..55] pick 4 positions.
    return (1ULL << ((h >> 32) & 63U))
           | (1ULL << ((h >> 38) & 63U))
           | (1ULL << ((h >> 44) & 63U))
           | (1ULL << ((h >> 50) & 63U));
  }

  void clear() noexcept {
    std::vector<Bucket>().swap(buckets_);
    std::vector<uint64_t>().swap(bloomWords_);
    numBuckets_ = 0;
    bloomMask_ = 0;
    size_ = 0;
    buildReservedCount_ = 0;
  }

  template <typename KeyAtFn>
  bool buildFromAccessor(size_t count, KeyAtFn &&keyAt, std::string *errOut = nullptr,
                         bool buildBloom = false) {
    if (!beginBuild(count, errOut, buildBloom)) {
      return false;
    }
    for (size_t i = 0; i < count; ++i) {
      if (!insertBuiltKey(keyAt(i), static_cast<uint32_t>(i), errOut)) {
        return false;
      }
    }
    return true;
  }

  bool build(const std::vector<BoardKey> &sortedKeys, std::string *errOut = nullptr,
             bool buildBloom = false) {
    return buildFromAccessor(
        sortedKeys.size(), [&](size_t i) noexcept { return sortedKeys[i]; }, errOut, buildBloom);
  }

  void prefetch(BoardKey key) const noexcept {
    if (numBuckets_ == 0)
      return;
    const size_t b = detail::fastRange64(hashBoardKeySlot(key), numBuckets_);
    __builtin_prefetch(&buckets_[b], 0, 1);
  }

  void prefetchSurfHolesHash(uint64_t shHash) const noexcept {
    if (bloomWords_.empty())
      return;
    __builtin_prefetch(&bloomWords_[static_cast<size_t>(shHash) & bloomMask_], 0, 3);
  }

  // Returns false only when the board is guaranteed absent (zero false negatives).
  // When built without Bloom (buildBloom == false), conservatively returns size_ > 0.
  bool mayContainSurfHolesHash(uint64_t shHash) const noexcept {
    if (bloomWords_.empty())
      return size_ > 0;
    const uint64_t m = bloomWordMask(shHash);
    return (bloomWords_[static_cast<size_t>(shHash) & bloomMask_] & m) == m;
  }

  bool mayContainSurfHoles(BoardKey key) const noexcept {
    if (bloomWords_.empty())
      return size_ > 0;
    return mayContainSurfHolesHash(hashSurfHoles54(key.lo & SURF_HOLES_MASK));
  }

  uint32_t find(BoardKey key) const noexcept {
    if (numBuckets_ == 0) {
      return INVALID_BOARD_ID;
    }
    size_t b = detail::fastRange64(hashBoardKeySlot(key), numBuckets_);
    while (true) {
      const Bucket &bkt = buckets_[b];
      for (size_t j = 0; j < SLOTS_PER_BUCKET; ++j) {
        const BoardKey cur = bkt.keys[j];
        if (cur == EMPTY_KEY) {
          return INVALID_BOARD_ID;
        }
        if (cur == key) {
          return bkt.ids[j];
        }
      }
      b = (b + 1 == numBuckets_) ? 0 : (b + 1);
    }
  }

  // Exact lookup guarded by the optional cache-resident (surface, numHoles) Bloom filter (zero
  // false negatives; falls straight through to find() when built without Bloom).
  uint32_t findFiltered(BoardKey key) const noexcept {
    if (!bloomWords_.empty() && !mayContainSurfHoles(key)) {
      return INVALID_BOARD_ID;
    }
    return find(key);
  }

  size_t size() const noexcept { return size_; }
  size_t capacity() const noexcept { return numBuckets_ * SLOTS_PER_BUCKET; }
  bool hasBloom() const noexcept { return !bloomWords_.empty(); }
  size_t bloomBytes() const noexcept { return bloomWords_.size() * sizeof(uint64_t); }

private:
  friend class IndexedDasTablebase;
  friend class IndexedDasRtTablebase;
  friend class IndexedFhDasTablebase;
  friend class IndexedNnbTablebase;

  bool beginBuild(size_t count, std::string *errOut = nullptr, bool buildBloom = false) {
    clear();
    if (count >= static_cast<size_t>(INVALID_BOARD_ID)) {
      if (errOut)
        *errOut = "Board count exceeds 32-bit boardId capacity";
      return false;
    }
    if (count == 0) {
      return true;
    }

    // Target <= 65% load factor (6 * 0.65 = 3.9 entries/bucket; integer ratio 10 / 39).
    if (count > (std::numeric_limits<size_t>::max() - 38) / 10) {
      if (errOut)
        *errOut = "FlatBoardIndex bucket count overflow";
      return false;
    }
    const size_t nBuckets = std::max<size_t>(2, (count * 10 + 38) / 39);
    Bucket emptyBucket{};
    for (size_t j = 0; j < SLOTS_PER_BUCKET; ++j) {
      emptyBucket.keys[j] = EMPTY_KEY;
      emptyBucket.ids[j] = INVALID_BOARD_ID;
    }
    std::vector<Bucket> newBuckets(nBuckets, emptyBucket);
    std::vector<uint64_t> newBloom;
    size_t newBloomMask = 0;
    if (buildBloom) {
      // Blocked 64-bit Bloom filter (8-16 bits/board via power-of-2 words: 8 MB @ 5M, 16 MB @
      // 10M-15M).
      const size_t targetWords = std::max<size_t>(1, (count + 7U) / 8U);
      size_t bloomWords = 1;
      while (bloomWords < targetWords && bloomWords <= (std::numeric_limits<size_t>::max() >> 1)) {
        bloomWords <<= 1;
      }
      newBloom.assign(bloomWords, 0ULL);
      newBloomMask = bloomWords - 1;
    }
    buckets_ = std::move(newBuckets);
    bloomWords_ = std::move(newBloom);
    numBuckets_ = nBuckets;
    bloomMask_ = newBloomMask;
    size_ = 0;
    buildReservedCount_ = count;
    return true;
  }

  bool insertBuiltKey(BoardKey k, uint32_t id, std::string *errOut = nullptr) {
    if (k == EMPTY_KEY) {
      clear();
      if (errOut)
        *errOut = "FlatBoardIndex cannot store EMPTY_KEY sentinel";
      return false;
    }
    if (id == INVALID_BOARD_ID) {
      clear();
      if (errOut)
        *errOut = "FlatBoardIndex cannot store INVALID_BOARD_ID sentinel";
      return false;
    }
    if (size_ >= buildReservedCount_ || numBuckets_ == 0) {
      clear();
      if (errOut)
        *errOut = "FlatBoardIndex::insertBuiltKey exceeded reserved build capacity";
      return false;
    }
    size_t b = detail::fastRange64(hashBoardKeySlot(k), numBuckets_);
    while (true) {
      Bucket &bkt = buckets_[b];
      for (size_t j = 0; j < SLOTS_PER_BUCKET; ++j) {
        if (bkt.keys[j] == EMPTY_KEY) {
          bkt.keys[j] = k;
          bkt.ids[j] = id;
          if (!bloomWords_.empty()) {
            const uint64_t shHash = hashSurfHoles54(k.lo & SURF_HOLES_MASK);
            bloomWords_[static_cast<size_t>(shHash) & bloomMask_] |= bloomWordMask(shHash);
          }
          ++size_;
          return true;
        }
        if (bkt.keys[j] == k) {
          clear();
          if (errOut)
            *errOut = "Duplicate BoardKey encountered while building FlatBoardIndex";
          return false;
        }
      }
      b = (b + 1 == numBuckets_) ? 0 : (b + 1);
    }
  }

  std::vector<Bucket> buckets_;
  std::vector<uint64_t> bloomWords_;
  size_t numBuckets_ = 0;
  size_t bloomMask_ = 0;
  size_t size_ = 0;
  size_t buildReservedCount_ = 0;
};

// In-RAM O(1) indexed SRTBV003 tablebase (for fast rollouts, distillation, and benchmarking).
// Memory: ~60.8 B/board (~32.8 B bucket index + 28 B float[7] values -> 1.22 GB at 20M, 3.04 GB at
// 50M).
class IndexedDasTablebase {
public:
  // Single-pass transactional build directly from MappedDasTablebase (no temporary keys vector,
  // validates sorted keys & finite non-negative values while populating FlatBoardIndex inline).
  bool buildFromMapped(const MappedDasTablebase &mapped, std::string *errOut = nullptr) {
    if (!mapped.isLoaded()) {
      if (errOut)
        *errOut = "Cannot index unloaded MappedDasTablebase";
      return false;
    }
    const uint64_t n64 = mapped.size();
    if (n64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / NUM_PIECES)) {
      if (errOut)
        *errOut = "IndexedDasTablebase board count overflows size_t";
      return false;
    }
    const size_t n = static_cast<size_t>(n64);

    FlatBoardIndex stagedIndex;
    if (!stagedIndex.beginBuild(n, errOut)) {
      return false;
    }
    std::vector<float> stagedVals(n * NUM_PIECES);

    BoardKey prevKey = EMPTY_BOARD_KEY;
    for (size_t i = 0; i < n; ++i) {
      const BoardKey k = mapped.keyAt(static_cast<uint64_t>(i));
      if (!isValidBoardKey(k) || !mapped.recordValuesValidAt(static_cast<uint64_t>(i))) {
        if (errOut)
          *errOut = "Corrupt key or value in SRTBV003 at index " + std::to_string(i);
        return false;
      }
      if (i > 0 && k <= prevKey) {
        if (errOut)
          *errOut = "Unsorted or duplicate key in SRTBV003 at index " + std::to_string(i);
        return false;
      }
      prevKey = k;
      mapped.copyValuesAt(static_cast<uint64_t>(i), &stagedVals[i * NUM_PIECES]);
      if (!stagedIndex.insertBuiltKey(k, static_cast<uint32_t>(i), errOut)) {
        return false;
      }
    }

    index_ = std::move(stagedIndex);
    values_ = std::move(stagedVals);
    header_ = mapped.header();
    loaded_ = true;
    return true;
  }

  bool open(const std::string &path, std::string *errOut = nullptr, bool verifyRecords = false) {
    (void)verifyRecords; // buildFromMapped validates all keys and values inline in a single pass.
    MappedDasTablebase mapped;
    if (!mapped.open(path, errOut, /*verifyRecords=*/false)) {
      return false;
    }
    mapped.adviseSequential();
    const bool ok = buildFromMapped(mapped, errOut);
    mapped.adviseDontNeed();
    return ok;
  }

  void clear() noexcept {
    index_.clear();
    std::vector<float>().swap(values_);
    header_ = {};
    loaded_ = false;
  }

  bool isLoaded() const noexcept { return loaded_; }
  uint64_t size() const noexcept { return loaded_ ? header_.numBoards : 0; }
  const TablebaseHeaderV3 &header() const noexcept { return header_; }
  RngMode rngMode() const noexcept {
    return (header_.rngMode == 1U) ? RngMode::Nes : RngMode::Uniform;
  }
  int level() const noexcept { return static_cast<int>(header_.level); }
  int gravity() const noexcept { return getGravity20(level()); }
  double gamma() const noexcept { return header_.gamma; }
  DiscountMode discountMode() const noexcept {
    return ((header_.flags & TB_FLAG_DISCOUNT_PER_LINE) != 0U) ? DiscountMode::PerLine
                                                               : DiscountMode::PerPiece;
  }
  InputSpeed inputSpeed() const noexcept {
    return ((header_.flags & TB_FLAG_INPUT_30HZ) != 0U) ? InputSpeed::Hz30 : InputSpeed::Hz10;
  }
  double emptyBoardValue() const noexcept {
    return loaded_ ? header_.emptyBoardValue : MISSING_BOARD_VALUE;
  }
  double bellmanResidual() const noexcept { return loaded_ ? header_.bellmanResidual : 0.0; }

  bool lookup(BoardKey key, float outRow[NUM_PIECES]) const noexcept {
    if (!loaded_) {
      return false;
    }
    const uint32_t id = index_.find(key);
    if (id == INVALID_BOARD_ID) {
      return false;
    }
    std::memcpy(outRow, &values_[static_cast<size_t>(id) * NUM_PIECES], NUM_PIECES * sizeof(float));
    return true;
  }

  bool lookupPiece(BoardKey key, int pieceIdx, float &outVal) const noexcept {
    assert(pieceIdx >= 0 && pieceIdx < NUM_PIECES);
    if (!loaded_) {
      return false;
    }
    const uint32_t id = index_.find(key);
    if (id == INVALID_BOARD_ID) {
      return false;
    }
    outVal = values_[static_cast<size_t>(id) * NUM_PIECES + static_cast<size_t>(pieceIdx)];
    return true;
  }

private:
  FlatBoardIndex index_;
  std::vector<float> values_;
  TablebaseHeaderV3 header_{};
  bool loaded_ = false;
};

// ---------------- SRTBV004: reaction-time + DAS-bucket tablebase V_RT(b, c, d) ----------------
//
// Each record stores a 16-byte BoardKey followed by NUM_PIECES * numDasBuckets float32 values in
// [curPiece][dasBucket] order (value index = c * numDasBuckets + k). DAS buckets index starting
// DAS charge classes from lowest to highest (2 buckets: {<15, >=15}; 3 buckets: {<10, 10..14,
// >=15}); the representative starting charges used by the move search are given by
// dasBucketRepresentativeCharge().

inline constexpr int MAX_RT_VALUES_PER_BOARD = NUM_PIECES * MAX_DAS_BUCKETS;

constexpr bool isValidDasBucketCount(int numBuckets) noexcept {
  return numBuckets == 2 || numBuckets == 3;
}

// Maps an ending DAS charge (0..16) to its bucket index for `numBuckets` in {2, 3}.
constexpr int dasChargeToBucket(int dasCharge, int numBuckets) noexcept {
  if (dasCharge >= 15) {
    return numBuckets - 1;
  }
  return (numBuckets == 3 && dasCharge >= 10) ? 1 : 0;
}

// Representative starting DAS charge searched for each bucket.
constexpr int dasBucketRepresentativeCharge(int bucket, int numBuckets) noexcept {
  if (bucket >= numBuckets - 1) {
    return 15;
  }
  return (numBuckets == 3 && bucket == 1) ? 10 : 5;
}

constexpr int rtValueIndex(int curPiece, int bucket, int numBuckets) noexcept {
  return curPiece * numBuckets + bucket;
}

constexpr size_t rtRecordBytes(int numBuckets) noexcept {
  return sizeof(BoardKey) + static_cast<size_t>(NUM_PIECES * numBuckets) * sizeof(float);
}

struct TablebaseHeaderV4 {
  char magic[8];
  uint64_t numBoards;
  uint32_t keyEncoding;         // KEY_ENCODING_K16_OPT2C (1)
  uint32_t keyBytes;            // 16
  uint32_t maxRows;             // 20
  uint32_t maxHoles;            // 9
  uint32_t rngMode;             // 0 = Uniform, 1 = Nes
  uint32_t rewardMode;          // 0 = NormTetris
  uint32_t level;               // 18, 19, or 29
  uint32_t lineCount;           // 0 = stationary
  uint32_t reactionTimeFrames;  // frames before the next piece is reacted to (e.g. 18)
  uint32_t flags;               // Bit 0: TB_FLAG_DISCOUNT_PER_LINE; bits 1..31 reserved (0)
  uint32_t numDasBuckets;       // 2 or 3
  uint32_t moveFlags;           // TB_V4_MOVE_* bits describing the move-search input model
  uint32_t dpadGapFrames;       // 0..7
  uint32_t rotGapFrames;        // 0..7
  uint32_t quicktapDelayFrames; // 2..5
  uint32_t reserved;            // 0
  double gamma;                 // Discount factor in (0, 1]
  double emptyBoardValue;       // E_c[V(0, c, highest bucket)] under rngMode, or MISSING
  double bellmanResidual;
};
static_assert(sizeof(TablebaseHeaderV4) == 104, "TablebaseHeaderV4 must be 104 bytes");

namespace detail {

inline bool validateTbHeaderV4(const TablebaseHeaderV4 &hdr, uint64_t payloadBytes,
                               const std::string &path, std::string *errOut) {
  auto fail = [&](const char *msg) {
    if (errOut)
      *errOut = std::string(msg) + ": " + path;
    return false;
  };
  if (std::memcmp(hdr.magic, TABLEBASE_V4_MAGIC, sizeof(TABLEBASE_V4_MAGIC)) != 0) {
    return fail("Invalid SRTBV004 magic");
  }
  if (hdr.keyEncoding != KEY_ENCODING_K16_OPT2C
      || hdr.keyBytes != sizeof(BoardKey)
      || hdr.maxRows != BOARD_ROWS
      || hdr.maxHoles != KEY_MAX_HOLES) {
    return fail("Unsupported key geometry/encoding in SRTBV004");
  }
  if (hdr.rngMode > 1U
      || hdr.rewardMode != REWARD_MODE_NORM_TETRIS
      || (hdr.flags & ~TB_FLAG_DISCOUNT_PER_LINE) != 0U
      || (hdr.moveFlags & ~TB_V4_MOVE_FLAGS_MASK) != 0U
      || hdr.reserved != 0U) {
    return fail("Unsupported rngMode/rewardMode/flags in SRTBV004");
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    return fail("Unsupported level in SRTBV004");
  }
  if (!isValidDasBucketCount(static_cast<int>(hdr.numDasBuckets))) {
    return fail("Unsupported numDasBuckets in SRTBV004 (expected 2 or 3)");
  }
  if (hdr.reactionTimeFrames > 63U
      || hdr.dpadGapFrames > 7U
      || hdr.rotGapFrames > 7U
      || hdr.quicktapDelayFrames < 2U
      || hdr.quicktapDelayFrames > 5U) {
    return fail("Unsupported move-search timing fields in SRTBV004");
  }
  if (!std::isfinite(hdr.gamma) || hdr.gamma <= 0.0 || hdr.gamma > 1.0) {
    return fail("Invalid gamma in SRTBV004");
  }
  if (!std::isfinite(hdr.emptyBoardValue)
      || !std::isfinite(hdr.bellmanResidual)
      || hdr.bellmanResidual < 0.0) {
    return fail("Invalid header metrics in SRTBV004");
  }
  const uint64_t recBytes = rtRecordBytes(static_cast<int>(hdr.numDasBuckets));
  if (payloadBytes % recBytes != 0 || payloadBytes / recBytes != hdr.numBoards) {
    return fail("File size mismatch for SRTBV004 payload");
  }
  return true;
}

} // namespace detail

// Writes an SRTBV004 tablebase atomically (.tmp.<pid> + rename; valuesFlat holds
// numBoards * 7 * numDasBuckets doubles in [board][curPiece][bucket] order) after pre-validating
// keys and values so a failed write can never corrupt an existing file.
inline bool writeTablebaseV4(const std::string &path, const std::vector<BoardKey> &sortedKeys,
                             const std::vector<double> &valuesFlat, const TablebaseHeaderV4 &meta,
                             std::string *errOut = nullptr) {
  const int nb = static_cast<int>(meta.numDasBuckets);
  if (!isValidDasBucketCount(nb)) {
    if (errOut)
      *errOut = "writeTablebaseV4: numDasBuckets must be 2 or 3";
    return false;
  }
  const size_t vpb = static_cast<size_t>(NUM_PIECES * nb);
  if (sortedKeys.size() > std::numeric_limits<size_t>::max() / vpb
      || valuesFlat.size() != sortedKeys.size() * vpb) {
    if (errOut)
      *errOut = "Value array size does not match numBoards * 7 * numDasBuckets";
    return false;
  }
  if (!detail::validateSortedKeys(sortedKeys, errOut)) {
    return false;
  }
  for (double dv : valuesFlat) {
    const float fv = static_cast<float>(dv);
    if (!std::isfinite(dv) || dv < 0.0 || !std::isfinite(fv) || fv < 0.0f) {
      if (errOut)
        *errOut = "Refusing to write non-finite, overflowing, or negative TB value";
      return false;
    }
  }

  TablebaseHeaderV4 hdr = meta;
  std::memcpy(hdr.magic, TABLEBASE_V4_MAGIC, sizeof(TABLEBASE_V4_MAGIC));
  hdr.numBoards = static_cast<uint64_t>(sortedKeys.size());
  hdr.keyEncoding = KEY_ENCODING_K16_OPT2C;
  hdr.keyBytes = sizeof(BoardKey);
  hdr.maxRows = BOARD_ROWS;
  hdr.maxHoles = KEY_MAX_HOLES;
  hdr.reserved = 0U;
  const size_t recBytes = rtRecordBytes(nb);
  const uint64_t payloadBytes =
      static_cast<uint64_t>(sortedKeys.size()) * static_cast<uint64_t>(recBytes);
  if (!detail::validateTbHeaderV4(hdr, payloadBytes, path, errOut)) {
    return false;
  }

  return detail::writeFileAtomically(
      path,
      [&](std::ofstream &out, const std::string &tmpPath, std::string *err) {
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        if (!out.good()) {
          if (err) {
            *err = "I/O error writing SRTBV004 header: " + tmpPath;
          }
          return false;
        }
        constexpr size_t CHUNK = 16384;
        std::vector<uint8_t> buf;
        buf.reserve(std::min(sortedKeys.size(), CHUNK) * recBytes);
        float row[MAX_RT_VALUES_PER_BOARD];
        for (size_t i = 0; i < sortedKeys.size(); ++i) {
          for (size_t v = 0; v < vpb; ++v) {
            row[v] = static_cast<float>(valuesFlat[i * vpb + v]);
          }
          const size_t off = buf.size();
          buf.resize(off + recBytes);
          std::memcpy(buf.data() + off, &sortedKeys[i], sizeof(BoardKey));
          std::memcpy(buf.data() + off + sizeof(BoardKey), row, vpb * sizeof(float));
          if (buf.size() >= CHUNK * recBytes || i + 1 == sortedKeys.size()) {
            out.write(reinterpret_cast<const char *>(buf.data()),
                      static_cast<std::streamsize>(buf.size()));
            if (!out.good()) {
              if (err) {
                *err = "I/O error writing SRTBV004 file: " + tmpPath;
              }
              return false;
            }
            buf.clear();
          }
        }
        return true;
      },
      "SRTBV004", errOut);
}

// Read-only memory-mapped SRTBV004 tablebase (O(log N) binary search, transactional open).
class MappedDasRtTablebase {
public:
  static constexpr uint64_t NOT_FOUND = ~0ULL;

  MappedDasRtTablebase() = default;
  MappedDasRtTablebase(const MappedDasRtTablebase &) = delete;
  MappedDasRtTablebase &operator=(const MappedDasRtTablebase &) = delete;
  MappedDasRtTablebase(MappedDasRtTablebase &&other) noexcept { *this = std::move(other); }

  MappedDasRtTablebase &operator=(MappedDasRtTablebase &&other) noexcept {
    if (this != &other) {
      close();
      header_ = other.header_;
      records_ = other.records_;
      recBytes_ = other.recBytes_;
      loaded_ = other.loaded_;
#ifndef _WIN32
      mapAddr_ = other.mapAddr_;
      mapSize_ = other.mapSize_;
      other.mapAddr_ = nullptr;
      other.mapSize_ = 0;
#else
      owned_ = std::move(other.owned_);
      records_ = owned_.data();
#endif
      other.records_ = nullptr;
      other.loaded_ = false;
      other.header_ = {};
    }
    return *this;
  }

  ~MappedDasRtTablebase() { close(); }

  bool open(const std::string &path, std::string *errOut = nullptr, bool verifyRecords = false) {
    MappedDasRtTablebase staged;
    if (!staged.openInternal(path, errOut, verifyRecords)) {
      return false;
    }
    *this = std::move(staged);
    return true;
  }

  void close() noexcept {
#ifndef _WIN32
    if (mapAddr_ != nullptr && mapSize_ > 0) {
      ::munmap(mapAddr_, mapSize_);
    }
    mapAddr_ = nullptr;
    mapSize_ = 0;
#else
    std::vector<uint8_t>().swap(owned_);
#endif
    records_ = nullptr;
    header_ = {};
    recBytes_ = 0;
    loaded_ = false;
  }

  void adviseSequential() const noexcept {
#ifndef _WIN32
    if (mapAddr_ != nullptr && mapSize_ > 0)
      ::madvise(mapAddr_, mapSize_, MADV_SEQUENTIAL);
#endif
  }
  void adviseRandom() const noexcept {
#ifndef _WIN32
    if (mapAddr_ != nullptr && mapSize_ > 0)
      ::madvise(mapAddr_, mapSize_, MADV_RANDOM);
#endif
  }
  void adviseDontNeed() const noexcept {
#ifndef _WIN32
    if (mapAddr_ != nullptr && mapSize_ > 0)
      ::madvise(mapAddr_, mapSize_, MADV_DONTNEED);
#endif
  }

  bool isLoaded() const noexcept { return loaded_; }
  const TablebaseHeaderV4 &header() const noexcept { return header_; }
  uint64_t size() const noexcept { return loaded_ ? header_.numBoards : 0; }
  int numDasBuckets() const noexcept { return static_cast<int>(header_.numDasBuckets); }
  int valuesPerBoard() const noexcept { return NUM_PIECES * numDasBuckets(); }
  RngMode rngMode() const noexcept {
    return (header_.rngMode == 1U) ? RngMode::Nes : RngMode::Uniform;
  }
  int level() const noexcept { return static_cast<int>(header_.level); }
  int gravity() const noexcept { return getGravity20(level()); }
  double gamma() const noexcept { return header_.gamma; }
  DiscountMode discountMode() const noexcept {
    return ((header_.flags & TB_FLAG_DISCOUNT_PER_LINE) != 0U) ? DiscountMode::PerLine
                                                               : DiscountMode::PerPiece;
  }
  InputSpeed inputSpeed() const noexcept { return InputSpeed::Hz10; }
  double emptyBoardValue() const noexcept {
    return loaded_ ? header_.emptyBoardValue : MISSING_BOARD_VALUE;
  }

  BoardKey keyAt(uint64_t idx) const noexcept {
    assert(loaded_ && idx < header_.numBoards);
    BoardKey k;
    std::memcpy(&k, records_ + idx * recBytes_, sizeof(k));
    return k;
  }

  // Copies valuesPerBoard() floats for record idx.
  void copyValuesAt(uint64_t idx, float *out) const noexcept {
    assert(loaded_ && idx < header_.numBoards);
    std::memcpy(out, records_ + idx * recBytes_ + sizeof(BoardKey),
                static_cast<size_t>(valuesPerBoard()) * sizeof(float));
  }

  bool recordValuesValidAt(uint64_t idx) const noexcept {
    float row[MAX_RT_VALUES_PER_BOARD];
    copyValuesAt(idx, row);
    for (int v = 0; v < valuesPerBoard(); ++v) {
      if (!std::isfinite(row[v]) || row[v] < 0.0f) {
        return false;
      }
    }
    return true;
  }

  uint64_t findIndex(BoardKey target) const noexcept {
    if (!loaded_ || header_.numBoards == 0) {
      return NOT_FOUND;
    }
    uint64_t lo = 0;
    uint64_t hi = header_.numBoards;
    while (lo < hi) {
      const uint64_t mid = lo + ((hi - lo) >> 1);
      const BoardKey midKey = keyAt(mid);
      if (midKey < target) {
        lo = mid + 1;
      } else if (midKey > target) {
        hi = mid;
      } else {
        return mid;
      }
    }
    return NOT_FOUND;
  }

  // Copies valuesPerBoard() floats into outRow when found.
  bool lookup(BoardKey target, float *outRow) const noexcept {
    const uint64_t idx = findIndex(target);
    if (idx == NOT_FOUND) {
      return false;
    }
    copyValuesAt(idx, outRow);
    return true;
  }

private:
  TablebaseHeaderV4 header_{};
  const uint8_t *records_ = nullptr;
  size_t recBytes_ = 0;
  bool loaded_ = false;
#ifndef _WIN32
  void *mapAddr_ = nullptr;
  size_t mapSize_ = 0;
#else
  std::vector<uint8_t> owned_;
#endif

  bool openInternal(const std::string &path, std::string *errOut, bool verifyRecords) {
#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      if (errOut)
        *errOut = "Failed to open SRTBV004 file: " + path;
      return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(TablebaseHeaderV4))) {
      ::close(fd);
      if (errOut)
        *errOut = "SRTBV004 file too small or unreadable: " + path;
      return false;
    }
    const uint64_t fileSize = static_cast<uint64_t>(st.st_size);
    if (fileSize > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      ::close(fd);
      if (errOut)
        *errOut = "SRTBV004 file exceeds addressable size_t";
      return false;
    }
    void *mapped = ::mmap(nullptr, static_cast<size_t>(fileSize), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
      if (errOut)
        *errOut = "mmap failed for SRTBV004 file: " + path;
      return false;
    }
    mapAddr_ = mapped;
    mapSize_ = static_cast<size_t>(fileSize);
    std::memcpy(&header_, mapped, sizeof(header_));
    const uint64_t payloadBytes = fileSize - sizeof(TablebaseHeaderV4);
    if (!detail::validateTbHeaderV4(header_, payloadBytes, path, errOut)) {
      close();
      return false;
    }
    records_ = static_cast<const uint8_t *>(mapped) + sizeof(TablebaseHeaderV4);
#else
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
      if (errOut)
        *errOut = "Failed to open SRTBV004 file: " + path;
      return false;
    }
    const std::streamoff endPos = in.tellg();
    if (endPos < static_cast<std::streamoff>(sizeof(TablebaseHeaderV4))) {
      if (errOut)
        *errOut = "SRTBV004 file smaller than header: " + path;
      return false;
    }
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char *>(&header_), sizeof(header_));
    const uint64_t payloadBytes = static_cast<uint64_t>(endPos) - sizeof(TablebaseHeaderV4);
    if (!detail::validateTbHeaderV4(header_, payloadBytes, path, errOut)) {
      close();
      return false;
    }
    owned_.resize(static_cast<size_t>(payloadBytes));
    if (!owned_.empty()) {
      in.read(reinterpret_cast<char *>(owned_.data()), static_cast<std::streamsize>(payloadBytes));
      if (!in.good()) {
        if (errOut)
          *errOut = "Failed reading SRTBV004 payload: " + path;
        close();
        return false;
      }
    }
    records_ = owned_.data();
#endif
    recBytes_ = rtRecordBytes(static_cast<int>(header_.numDasBuckets));
    loaded_ = true;
    if (verifyRecords) {
      for (uint64_t i = 0; i < header_.numBoards; ++i) {
        const BoardKey k = keyAt(i);
        if (!isValidBoardKey(k) || !recordValuesValidAt(i)) {
          if (errOut)
            *errOut = "Corrupt key or value in SRTBV004 at index " + std::to_string(i);
          close();
          return false;
        }
        if (i > 0 && k <= keyAt(i - 1)) {
          if (errOut)
            *errOut = "Unsorted or duplicate key in SRTBV004 at index " + std::to_string(i);
          close();
          return false;
        }
      }
    }
    return true;
  }
};

// In-RAM O(1) indexed SRTBV004 tablebase (~32.8 B index + 4 * 7 * numDasBuckets B per board).
class IndexedDasRtTablebase {
public:
  bool buildFromMapped(const MappedDasRtTablebase &mapped, std::string *errOut = nullptr) {
    if (!mapped.isLoaded()) {
      if (errOut)
        *errOut = "Cannot index unloaded MappedDasRtTablebase";
      return false;
    }
    const uint64_t n64 = mapped.size();
    const size_t vpb = static_cast<size_t>(mapped.valuesPerBoard());
    if (n64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / vpb)) {
      if (errOut)
        *errOut = "IndexedDasRtTablebase board count overflows size_t";
      return false;
    }
    const size_t n = static_cast<size_t>(n64);
    FlatBoardIndex stagedIndex;
    if (!stagedIndex.beginBuild(n, errOut)) {
      return false;
    }
    std::vector<float> stagedVals(n * vpb);
    BoardKey prevKey = EMPTY_BOARD_KEY;
    for (size_t i = 0; i < n; ++i) {
      const BoardKey k = mapped.keyAt(static_cast<uint64_t>(i));
      if (!isValidBoardKey(k) || !mapped.recordValuesValidAt(static_cast<uint64_t>(i))) {
        if (errOut)
          *errOut = "Corrupt key or value in SRTBV004 at index " + std::to_string(i);
        return false;
      }
      if (i > 0 && k <= prevKey) {
        if (errOut)
          *errOut = "Unsorted or duplicate key in SRTBV004 at index " + std::to_string(i);
        return false;
      }
      prevKey = k;
      mapped.copyValuesAt(static_cast<uint64_t>(i), &stagedVals[i * vpb]);
      if (!stagedIndex.insertBuiltKey(k, static_cast<uint32_t>(i), errOut)) {
        return false;
      }
    }
    index_ = std::move(stagedIndex);
    values_ = std::move(stagedVals);
    header_ = mapped.header();
    vpb_ = static_cast<int>(vpb);
    loaded_ = true;
    return true;
  }

  bool open(const std::string &path, std::string *errOut = nullptr) {
    MappedDasRtTablebase mapped;
    if (!mapped.open(path, errOut, /*verifyRecords=*/false)) {
      return false;
    }
    mapped.adviseSequential();
    const bool ok = buildFromMapped(mapped, errOut);
    mapped.adviseDontNeed();
    return ok;
  }

  void clear() noexcept {
    index_.clear();
    std::vector<float>().swap(values_);
    header_ = {};
    vpb_ = 0;
    loaded_ = false;
  }

  bool isLoaded() const noexcept { return loaded_; }
  uint64_t size() const noexcept { return loaded_ ? header_.numBoards : 0; }
  const TablebaseHeaderV4 &header() const noexcept { return header_; }
  int numDasBuckets() const noexcept { return static_cast<int>(header_.numDasBuckets); }
  int valuesPerBoard() const noexcept { return vpb_; }
  RngMode rngMode() const noexcept {
    return (header_.rngMode == 1U) ? RngMode::Nes : RngMode::Uniform;
  }
  int level() const noexcept { return static_cast<int>(header_.level); }
  int gravity() const noexcept { return getGravity20(level()); }
  double gamma() const noexcept { return header_.gamma; }
  DiscountMode discountMode() const noexcept {
    return ((header_.flags & TB_FLAG_DISCOUNT_PER_LINE) != 0U) ? DiscountMode::PerLine
                                                               : DiscountMode::PerPiece;
  }
  InputSpeed inputSpeed() const noexcept { return InputSpeed::Hz10; }
  double emptyBoardValue() const noexcept {
    return loaded_ ? header_.emptyBoardValue : MISSING_BOARD_VALUE;
  }

  // Returns a pointer to valuesPerBoard() floats, or nullptr when the board is not stored.
  const float *findRow(BoardKey key) const noexcept {
    if (!loaded_) {
      return nullptr;
    }
    const uint32_t id = index_.find(key);
    return (id == INVALID_BOARD_ID) ? nullptr : &values_[static_cast<size_t>(id) * vpb_];
  }

  bool lookup(BoardKey key, float *outRow) const noexcept {
    const float *row = findRow(key);
    if (row == nullptr) {
      return false;
    }
    std::memcpy(outRow, row, static_cast<size_t>(vpb_) * sizeof(float));
    return true;
  }

private:
  FlatBoardIndex index_;
  std::vector<float> values_;
  TablebaseHeaderV4 header_{};
  int vpb_ = 0;
  bool loaded_ = false;
};

// ---------------- SRTBN002: No-Next-Box 10 Hz tablebase V(b, prev) ----------------
//
// Stores 7 float32 values/board (44 B/board): V(b, prev), indexed by the previous piece placed to
// reach board b (exact NES anti-repeat continuation value after placing `prev`).

constexpr bool isValidNnbValuesPerBoard(uint32_t v) noexcept {
  return v == static_cast<uint32_t>(NUM_PIECES);
}

struct NnbTablebaseHeader {
  char magic[8];
  uint64_t numBoards;
  uint32_t keyEncoding;    // KEY_ENCODING_K16_OPT2C (1)
  uint32_t keyBytes;       // 16
  uint32_t maxRows;        // 20
  uint32_t maxHoles;       // 9
  uint32_t rngMode;        // 0 = Uniform, 1 = Nes
  uint32_t rewardMode;     // 0 = NormTetris
  uint32_t level;          // 18, 19, or 29
  uint32_t valuesPerBoard; // Always NUM_PIECES (7): V(b, prev)
  uint32_t flags;          // Bit 0: TB_FLAG_DISCOUNT_PER_LINE; bits 1..31 reserved (0)
  uint32_t reserved;       // 0
  double gamma;            // Discount factor in (0, 1]
  double emptyBoardValue;  // E[V(0)] under rngMode, or MISSING_BOARD_VALUE
  double bellmanResidual;
};
static_assert(sizeof(NnbTablebaseHeader) == 80, "NnbTablebaseHeader must be 80 bytes");

struct PackedNnbPieceRecord {
  uint8_t keyBytes[16];
  uint8_t valueBytes[NUM_PIECES * sizeof(float)];

  BoardKey key() const noexcept {
    BoardKey k{};
    std::memcpy(&k, keyBytes, sizeof(k));
    return k;
  }

  float value(int pieceIdx) const noexcept {
    assert(pieceIdx >= 0 && pieceIdx < NUM_PIECES);
    float v = 0.0f;
    std::memcpy(&v, valueBytes + static_cast<size_t>(pieceIdx) * sizeof(float), sizeof(v));
    return v;
  }

  void copyValues(float out[NUM_PIECES]) const noexcept {
    std::memcpy(out, valueBytes, sizeof(valueBytes));
  }

  bool hasValidValues() const noexcept {
    for (int p = 0; p < NUM_PIECES; ++p) {
      const float v = value(p);
      if (!std::isfinite(v) || v < 0.0f) {
        return false;
      }
    }
    return true;
  }

  static PackedNnbPieceRecord make(BoardKey k, const float vals[NUM_PIECES]) noexcept {
    PackedNnbPieceRecord rec{};
    std::memcpy(rec.keyBytes, &k, sizeof(k));
    std::memcpy(rec.valueBytes, vals, sizeof(rec.valueBytes));
    return rec;
  }
};
static_assert(sizeof(PackedNnbPieceRecord) == 44, "PackedNnbPieceRecord must be 44 bytes");

namespace detail {

inline bool validateNnbHeader(const NnbTablebaseHeader &hdr, uint64_t payloadBytes,
                              const std::string &path, std::string *errOut) {
  if (std::memcmp(hdr.magic, NNB_TB_MAGIC, sizeof(NNB_TB_MAGIC)) != 0) {
    if (errOut) {
      *errOut = "Invalid SRTBN002 magic in: " + path;
    }
    return false;
  }
  if (hdr.keyEncoding != KEY_ENCODING_K16_OPT2C
      || hdr.keyBytes != sizeof(BoardKey)
      || hdr.maxRows != BOARD_ROWS
      || hdr.maxHoles != KEY_MAX_HOLES) {
    if (errOut) {
      *errOut = "Unsupported key geometry/encoding in SRTBN002: " + path;
    }
    return false;
  }
  if (hdr.rngMode > 1U
      || hdr.rewardMode != REWARD_MODE_NORM_TETRIS
      || !isValidNnbValuesPerBoard(hdr.valuesPerBoard)
      || (hdr.flags & ~TB_FLAG_DISCOUNT_PER_LINE) != 0U
      || hdr.reserved != 0U) {
    if (errOut) {
      *errOut = "Unsupported rngMode/rewardMode/valuesPerBoard/flags in SRTBN002: " + path;
    }
    return false;
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    if (errOut) {
      *errOut = "Unsupported level in SRTBN002: " + path;
    }
    return false;
  }
  if (!std::isfinite(hdr.gamma) || hdr.gamma <= 0.0 || hdr.gamma > 1.0) {
    if (errOut) {
      *errOut = "Invalid gamma in SRTBN002: " + path;
    }
    return false;
  }
  if (!std::isfinite(hdr.emptyBoardValue)
      || !std::isfinite(hdr.bellmanResidual)
      || hdr.bellmanResidual < 0.0) {
    if (errOut) {
      *errOut = "Invalid header metrics in SRTBN002: " + path;
    }
    return false;
  }
  if (hdr.numBoards >= static_cast<uint64_t>(INVALID_BOARD_ID)) {
    if (errOut) {
      *errOut = "Board count exceeds 32-bit boardId capacity in SRTBN002: " + path;
    }
    return false;
  }
  const uint64_t recBytes = static_cast<uint64_t>(sizeof(PackedNnbPieceRecord));
  if (payloadBytes % recBytes != 0ULL || payloadBytes / recBytes != hdr.numBoards) {
    if (errOut) {
      *errOut = "File size mismatch for SRTBN002 payload in: " + path;
    }
    return false;
  }
  return true;
}

} // namespace detail

inline NnbTablebaseHeader makeNnbHeader(uint64_t numBoards, RngMode rngMode, int level,
                                        double gamma, DiscountMode discountMode,
                                        double emptyBoardValue, double bellmanResidual) noexcept {
  NnbTablebaseHeader hdr{};
  std::memcpy(hdr.magic, NNB_TB_MAGIC, sizeof(NNB_TB_MAGIC));
  hdr.numBoards = numBoards;
  hdr.keyEncoding = KEY_ENCODING_K16_OPT2C;
  hdr.keyBytes = sizeof(BoardKey);
  hdr.maxRows = BOARD_ROWS;
  hdr.maxHoles = KEY_MAX_HOLES;
  hdr.rngMode = static_cast<uint32_t>(rngMode);
  hdr.rewardMode = REWARD_MODE_NORM_TETRIS;
  hdr.level = static_cast<uint32_t>(level);
  hdr.valuesPerBoard = static_cast<uint32_t>(NUM_PIECES);
  hdr.flags = (discountMode == DiscountMode::PerLine) ? TB_FLAG_DISCOUNT_PER_LINE : 0U;
  hdr.reserved = 0U;
  hdr.gamma = gamma;
  hdr.emptyBoardValue = emptyBoardValue;
  hdr.bellmanResidual = bellmanResidual;
  return hdr;
}

// Writes an SRTBN002 tablebase atomically (.tmp.<pid> + rename) after pre-validating header, keys,
// and finite non-negative values so a failed write can never corrupt an existing file.
inline bool writeNnbTablebase(const std::string &path, const NnbTablebaseHeader &hdr,
                              const std::vector<BoardKey> &sortedKeys,
                              const std::vector<double> &values, std::string *errOut = nullptr) {
  if (!isValidNnbValuesPerBoard(hdr.valuesPerBoard)) {
    if (errOut) {
      *errOut = "Invalid valuesPerBoard in SRTBN002 header (expected 7)";
    }
    return false;
  }
  const size_t n = sortedKeys.size();
  const size_t vpb = static_cast<size_t>(NUM_PIECES);
  if (hdr.numBoards != static_cast<uint64_t>(n)) {
    if (errOut) {
      *errOut = "Header numBoards does not match sortedKeys.size()";
    }
    return false;
  }
  if (n > std::numeric_limits<size_t>::max() / vpb || values.size() != n * vpb) {
    if (errOut) {
      *errOut = "Values array size mismatch when writing SRTBN002";
    }
    return false;
  }
  const uint64_t recBytes = static_cast<uint64_t>(sizeof(PackedNnbPieceRecord));
  if (hdr.numBoards > std::numeric_limits<uint64_t>::max() / recBytes) {
    if (errOut) {
      *errOut = "Payload byte count overflow when writing SRTBN002";
    }
    return false;
  }
  if (!detail::validateNnbHeader(hdr, hdr.numBoards * recBytes, path, errOut)) {
    return false;
  }
  if (!detail::validateSortedKeys(sortedKeys, errOut)) {
    return false;
  }
  for (size_t i = 0; i < values.size(); ++i) {
    const double v = values[i];
    if (!std::isfinite(v) || v < 0.0) {
      if (errOut) {
        *errOut = "Non-finite or negative value encountered when writing SRTBN002";
      }
      return false;
    }
    const float f = static_cast<float>(v);
    if (!std::isfinite(f)) {
      if (errOut) {
        *errOut = "Value overflows float32 when writing SRTBN002";
      }
      return false;
    }
  }

  return detail::writeFileAtomically(
      path,
      [&](std::ofstream &out, const std::string &tmpPath, std::string *err) {
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        if (!out.good()) {
          if (err) {
            *err = "Failed writing SRTBN002 header: " + tmpPath;
          }
          return false;
        }
        constexpr size_t CHUNK = 65536;
        std::vector<PackedNnbPieceRecord> buf;
        buf.reserve(std::min(n, CHUNK));
        for (size_t base = 0; base < n; base += CHUNK) {
          const size_t cnt = std::min(CHUNK, n - base);
          buf.clear();
          for (size_t i = 0; i < cnt; ++i) {
            float row[NUM_PIECES];
            for (int p = 0; p < NUM_PIECES; ++p) {
              row[p] = static_cast<float>(values[(base + i) * NUM_PIECES + static_cast<size_t>(p)]);
            }
            buf.push_back(PackedNnbPieceRecord::make(sortedKeys[base + i], row));
          }
          out.write(reinterpret_cast<const char *>(buf.data()),
                    static_cast<std::streamsize>(cnt * sizeof(PackedNnbPieceRecord)));
          if (!out.good()) {
            if (err) {
              *err = "Failed writing SRTBN002 piece payload: " + tmpPath;
            }
            return false;
          }
        }
        return true;
      },
      "SRTBN002", errOut);
}

// Read-only memory-mapped SRTBN002 tablebase (transactional open, O(log N) binary search).
class MappedNnbTablebase {
public:
  MappedNnbTablebase() = default;
  MappedNnbTablebase(const MappedNnbTablebase &) = delete;
  MappedNnbTablebase &operator=(const MappedNnbTablebase &) = delete;

  MappedNnbTablebase(MappedNnbTablebase &&other) noexcept { moveFrom(std::move(other)); }
  MappedNnbTablebase &operator=(MappedNnbTablebase &&other) noexcept {
    if (this != &other) {
      close();
      moveFrom(std::move(other));
    }
    return *this;
  }
  ~MappedNnbTablebase() { close(); }

  bool open(const std::string &path, std::string *errOut = nullptr, bool verifyRecords = false) {
    MappedNnbTablebase next;
    if (!next.openIntoEmpty(path, errOut, verifyRecords)) {
      return false;
    }
    close();
    moveFrom(std::move(next));
    return true;
  }

  void close() noexcept {
#ifndef _WIN32
    if (mappedPtr_ != nullptr) {
      ::munmap(mappedPtr_, mappedSize_);
      mappedPtr_ = nullptr;
    }
#else
    rawBuf_.clear();
    rawBuf_.shrink_to_fit();
#endif
    mappedSize_ = 0;
    payloadPtr_ = nullptr;
    header_ = {};
    loaded_ = false;
  }

  void adviseSequential() const noexcept {
#ifndef _WIN32
    if (mappedPtr_ != nullptr && mappedSize_ > 0) {
      ::madvise(mappedPtr_, mappedSize_, MADV_SEQUENTIAL);
    }
#endif
  }

  void adviseRandom() const noexcept {
#ifndef _WIN32
    if (mappedPtr_ != nullptr && mappedSize_ > 0) {
      ::madvise(mappedPtr_, mappedSize_, MADV_RANDOM);
    }
#endif
  }

  void adviseDontNeed() const noexcept {
#ifndef _WIN32
    if (mappedPtr_ != nullptr && mappedSize_ > 0) {
      ::madvise(mappedPtr_, mappedSize_, MADV_DONTNEED);
    }
#endif
  }

  bool isLoaded() const noexcept { return loaded_; }
  uint64_t size() const noexcept { return loaded_ ? header_.numBoards : 0ULL; }
  const NnbTablebaseHeader &header() const noexcept { return header_; }
  uint32_t valuesPerBoard() const noexcept { return header_.valuesPerBoard; }
  RngMode rngMode() const noexcept {
    return (header_.rngMode == 1U) ? RngMode::Nes : RngMode::Uniform;
  }
  int level() const noexcept { return static_cast<int>(header_.level); }
  int gravity() const noexcept { return getGravity20(level()); }
  double gamma() const noexcept { return header_.gamma; }
  DiscountMode discountMode() const noexcept {
    return ((header_.flags & TB_FLAG_DISCOUNT_PER_LINE) != 0U) ? DiscountMode::PerLine
                                                               : DiscountMode::PerPiece;
  }
  InputSpeed inputSpeed() const noexcept { return InputSpeed::Hz10; }
  double emptyBoardValue() const noexcept {
    return loaded_ ? header_.emptyBoardValue : MISSING_BOARD_VALUE;
  }
  double bellmanResidual() const noexcept { return loaded_ ? header_.bellmanResidual : 0.0; }

  BoardKey keyAt(uint64_t idx) const noexcept {
    assert(loaded_ && idx < header_.numBoards);
    return reinterpret_cast<const PackedNnbPieceRecord *>(payloadPtr_)[idx].key();
  }

  bool recordValuesValidAt(uint64_t idx) const noexcept {
    assert(loaded_ && idx < header_.numBoards);
    return reinterpret_cast<const PackedNnbPieceRecord *>(payloadPtr_)[idx].hasValidValues();
  }

  void copyPieceValuesAt(uint64_t idx, float out[NUM_PIECES]) const noexcept {
    assert(loaded_ && idx < header_.numBoards);
    reinterpret_cast<const PackedNnbPieceRecord *>(payloadPtr_)[idx].copyValues(out);
  }

  double expectedValueAt(uint64_t idx) const noexcept {
    float row[NUM_PIECES];
    copyPieceValuesAt(idx, row);
    return expectedValueFromRow(row, rngMode());
  }

  bool findIndex(BoardKey target, uint64_t &outIdx) const noexcept {
    if (!loaded_ || header_.numBoards == 0) {
      return false;
    }
    uint64_t lo = 0;
    uint64_t hi = header_.numBoards;
    while (lo < hi) {
      const uint64_t mid = lo + ((hi - lo) >> 1);
      const BoardKey k = keyAt(mid);
      if (k < target) {
        lo = mid + 1;
      } else if (target < k) {
        hi = mid;
      } else {
        outIdx = mid;
        return true;
      }
    }
    return false;
  }

  bool lookupPiece(BoardKey target, float outVals[NUM_PIECES]) const noexcept {
    uint64_t idx = 0;
    if (!findIndex(target, idx)) {
      return false;
    }
    copyPieceValuesAt(idx, outVals);
    return true;
  }

  bool lookupContinuation(BoardKey target, int prevPiece, double &outVal) const noexcept {
    if (!loaded_ || prevPiece < 0 || prevPiece >= NUM_PIECES) {
      return false;
    }
    uint64_t idx = 0;
    if (!findIndex(target, idx)) {
      return false;
    }
    outVal = static_cast<double>(
        reinterpret_cast<const PackedNnbPieceRecord *>(payloadPtr_)[idx].value(prevPiece));
    return true;
  }

private:
  bool openIntoEmpty(const std::string &path, std::string *errOut, bool verifyRecords) {
#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      if (errOut) {
        *errOut = "Failed to open SRTBN002 file: " + path;
      }
      return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
      ::close(fd);
      if (errOut) {
        *errOut = "Failed to stat SRTBN002 file: " + path;
      }
      return false;
    }
    if (st.st_size < static_cast<off_t>(sizeof(NnbTablebaseHeader))) {
      ::close(fd);
      if (errOut) {
        *errOut = "SRTBN002 file smaller than header: " + path;
      }
      return false;
    }
    const uint64_t totalBytes = static_cast<uint64_t>(st.st_size);
    if (totalBytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      ::close(fd);
      if (errOut) {
        *errOut = "SRTBN002 file exceeds virtual address space: " + path;
      }
      return false;
    }
    mappedSize_ = static_cast<size_t>(totalBytes);
    void *ptr = ::mmap(nullptr, mappedSize_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (ptr == MAP_FAILED) {
      mappedSize_ = 0;
      if (errOut) {
        *errOut = "mmap failed for SRTBN002 file: " + path;
      }
      return false;
    }
    mappedPtr_ = ptr;
    ::madvise(mappedPtr_, mappedSize_, verifyRecords ? MADV_SEQUENTIAL : MADV_RANDOM);
    std::memcpy(&header_, mappedPtr_, sizeof(header_));
    const uint64_t payloadBytes = totalBytes - sizeof(NnbTablebaseHeader);
    if (!detail::validateNnbHeader(header_, payloadBytes, path, errOut)) {
      close();
      return false;
    }
    payloadPtr_ = static_cast<const uint8_t *>(mappedPtr_) + sizeof(NnbTablebaseHeader);
#else
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
      if (errOut) {
        *errOut = "Failed to open SRTBN002 file: " + path;
      }
      return false;
    }
    const std::streamoff sz = in.tellg();
    if (sz < static_cast<std::streamoff>(sizeof(NnbTablebaseHeader))) {
      if (errOut) {
        *errOut = "SRTBN002 file smaller than header: " + path;
      }
      return false;
    }
    rawBuf_.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char *>(rawBuf_.data()), sz);
    if (!in.good()) {
      close();
      if (errOut) {
        *errOut = "Failed reading SRTBN002 file: " + path;
      }
      return false;
    }
    std::memcpy(&header_, rawBuf_.data(), sizeof(header_));
    const uint64_t payloadBytes = static_cast<uint64_t>(sz) - sizeof(NnbTablebaseHeader);
    if (!detail::validateNnbHeader(header_, payloadBytes, path, errOut)) {
      close();
      return false;
    }
    mappedSize_ = rawBuf_.size();
    payloadPtr_ = rawBuf_.data() + sizeof(NnbTablebaseHeader);
#endif
    loaded_ = true;
    if (verifyRecords) {
      for (uint64_t i = 0; i < header_.numBoards; ++i) {
        const BoardKey k = keyAt(i);
        if (!isValidBoardKey(k) || !recordValuesValidAt(i)) {
          if (errOut) {
            *errOut = "Corrupt key or value in SRTBN002 at index " + std::to_string(i);
          }
          close();
          return false;
        }
        if (i > 0 && k <= keyAt(i - 1)) {
          if (errOut) {
            *errOut = "Unsorted or duplicate key in SRTBN002 at index " + std::to_string(i);
          }
          close();
          return false;
        }
      }
      adviseRandom();
    }
    return true;
  }

  void moveFrom(MappedNnbTablebase &&other) noexcept {
#ifndef _WIN32
    mappedPtr_ = other.mappedPtr_;
    other.mappedPtr_ = nullptr;
#else
    rawBuf_ = std::move(other.rawBuf_);
#endif
    mappedSize_ = other.mappedSize_;
    payloadPtr_ = other.payloadPtr_;
    header_ = other.header_;
    loaded_ = other.loaded_;
    other.mappedSize_ = 0;
    other.payloadPtr_ = nullptr;
    other.header_ = {};
    other.loaded_ = false;
  }

#ifndef _WIN32
  void *mappedPtr_ = nullptr;
#else
  std::vector<uint8_t> rawBuf_;
#endif
  size_t mappedSize_ = 0;
  const uint8_t *payloadPtr_ = nullptr;
  NnbTablebaseHeader header_{};
  bool loaded_ = false;
};

// In-RAM O(1) indexed SRTBN002 tablebase (~60.8 B/board: 32.8 B FlatBoardIndex + 28 B values).
class IndexedNnbTablebase {
public:
  bool buildFromMapped(const MappedNnbTablebase &mapped, std::string *errOut = nullptr) {
    if (!mapped.isLoaded()) {
      if (errOut) {
        *errOut = "Cannot index unloaded MappedNnbTablebase";
      }
      return false;
    }
    const uint64_t n64 = mapped.size();
    const uint32_t vpb = static_cast<uint32_t>(NUM_PIECES);
    if (n64 >= static_cast<uint64_t>(INVALID_BOARD_ID)
        || n64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / vpb)) {
      if (errOut) {
        *errOut = "IndexedNnbTablebase size overflow";
      }
      return false;
    }
    const size_t n = static_cast<size_t>(n64);
    mapped.adviseSequential();

    FlatBoardIndex nextIndex;
    if (!nextIndex.beginBuild(n, errOut)) {
      return false;
    }
    std::vector<float> nextValues(n * static_cast<size_t>(NUM_PIECES));
    BoardKey prevKey{};
    for (size_t i = 0; i < n; ++i) {
      const uint64_t idx = static_cast<uint64_t>(i);
      const BoardKey k = mapped.keyAt(idx);
      if (!isValidBoardKey(k)) {
        if (errOut) {
          *errOut = "Invalid BoardKey encountered while indexing SRTBN002";
        }
        return false;
      }
      if (i > 0 && k <= prevKey) {
        if (errOut) {
          *errOut = "SRTBN002 keys are not strictly sorted ascending";
        }
        return false;
      }
      prevKey = k;
      float row[NUM_PIECES];
      mapped.copyPieceValuesAt(idx, row);
      for (int p = 0; p < NUM_PIECES; ++p) {
        if (!std::isfinite(row[p]) || row[p] < 0.0f) {
          if (errOut) {
            *errOut = "Invalid piece value in SRTBN002";
          }
          return false;
        }
        nextValues[i * NUM_PIECES + static_cast<size_t>(p)] = row[p];
      }
      if (!nextIndex.insertBuiltKey(k, static_cast<uint32_t>(i), errOut)) {
        return false;
      }
    }

    index_ = std::move(nextIndex);
    values_ = std::move(nextValues);
    header_ = mapped.header();
    const RngMode mode = mapped.rngMode();
    for (int p = 0; p < NUM_PIECES; ++p) {
      openingProb_[static_cast<size_t>(p)] = openingPieceProb(mode, p);
    }
    loaded_ = true;
    return true;
  }

  bool load(const std::string &path, std::string *errOut = nullptr) {
    MappedNnbTablebase mapped;
    if (!mapped.open(path, errOut)) {
      return false;
    }
    const bool ok = buildFromMapped(mapped, errOut);
    mapped.adviseDontNeed();
    return ok;
  }

  bool open(const std::string &path, std::string *errOut = nullptr) { return load(path, errOut); }

  void clear() noexcept {
    index_.clear();
    std::vector<float>().swap(values_);
    header_ = {};
    loaded_ = false;
  }

  bool isLoaded() const noexcept { return loaded_; }
  size_t size() const noexcept { return loaded_ ? static_cast<size_t>(header_.numBoards) : 0; }
  const NnbTablebaseHeader &header() const noexcept { return header_; }
  uint32_t valuesPerBoard() const noexcept { return header_.valuesPerBoard; }
  RngMode rngMode() const noexcept {
    return (header_.rngMode == 1U) ? RngMode::Nes : RngMode::Uniform;
  }
  int level() const noexcept { return static_cast<int>(header_.level); }
  int gravity() const noexcept { return getGravity20(level()); }
  double gamma() const noexcept { return header_.gamma; }
  DiscountMode discountMode() const noexcept {
    return ((header_.flags & TB_FLAG_DISCOUNT_PER_LINE) != 0U) ? DiscountMode::PerLine
                                                               : DiscountMode::PerPiece;
  }
  InputSpeed inputSpeed() const noexcept { return InputSpeed::Hz10; }
  double emptyBoardValue() const noexcept {
    return loaded_ ? header_.emptyBoardValue : MISSING_BOARD_VALUE;
  }
  double bellmanResidual() const noexcept { return loaded_ ? header_.bellmanResidual : 0.0; }

  void prefetchKey(BoardKey k) const noexcept { index_.prefetch(k); }
  uint32_t findBoardId(BoardKey k) const noexcept { return index_.find(k); }

  bool lookupPiece(BoardKey k, float outVals[NUM_PIECES]) const noexcept {
    if (!loaded_) {
      return false;
    }
    const uint32_t id = index_.find(k);
    if (id == INVALID_BOARD_ID) {
      return false;
    }
    std::memcpy(outVals, &values_[static_cast<size_t>(id) * NUM_PIECES],
                NUM_PIECES * sizeof(float));
    return true;
  }

  bool lookupContinuation(BoardKey k, int prevPiece, double &outVal) const noexcept {
    if (!loaded_ || prevPiece < 0 || prevPiece >= NUM_PIECES) {
      return false;
    }
    const uint32_t id = index_.find(k);
    if (id == INVALID_BOARD_ID) {
      return false;
    }
    outVal = continuationById(id, prevPiece);
    return true;
  }

  void copyPieceValuesById(uint32_t id, float outVals[NUM_PIECES]) const noexcept {
    assert(loaded_ && id < header_.numBoards);
    std::memcpy(outVals, &values_[static_cast<size_t>(id) * NUM_PIECES],
                NUM_PIECES * sizeof(float));
  }

  double expectedValueById(uint32_t id) const noexcept {
    assert(loaded_ && id < header_.numBoards);
    const float *row = &values_[static_cast<size_t>(id) * NUM_PIECES];
    double ev = 0.0;
    for (int p = 0; p < NUM_PIECES; ++p) {
      ev += openingProb_[static_cast<size_t>(p)] * static_cast<double>(row[p]);
    }
    return ev;
  }

  // Post-lock continuation value V(b, prev = prevPiece) after placing `prevPiece` onto board `id`.
  double continuationById(uint32_t id, int prevPiece) const noexcept {
    assert(loaded_ && id < header_.numBoards);
    assert(prevPiece >= 0 && prevPiece < NUM_PIECES);
    return static_cast<double>(
        values_[static_cast<size_t>(id) * NUM_PIECES + static_cast<size_t>(prevPiece)]);
  }

private:
  FlatBoardIndex index_;
  std::vector<float> values_;
  NnbTablebaseHeader header_{};
  std::array<double, NUM_PIECES> openingProb_{};
  bool loaded_ = false;
};

// Peeks the 8-byte file magic (empty string on I/O failure).
inline std::string peekFileMagic(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  char magic[8] = {};
  if (!in || !in.read(magic, sizeof(magic))) {
    return std::string();
  }
  return std::string(magic, sizeof(magic));
}

// Loads sorted BoardKeys from SRSTV002, SRTBV003, SRTBV004, or SRTBN002 files.
inline bool loadInputBoardKeysAnyFormat(const std::string &path, std::vector<BoardKey> &outKeys,
                                        std::string *errOut = nullptr) {
  const std::string magic = peekFileMagic(path);
  if (magic.size() == sizeof(TABLEBASE_V4_MAGIC)
      && std::memcmp(magic.data(), TABLEBASE_V4_MAGIC, sizeof(TABLEBASE_V4_MAGIC)) == 0) {
    MappedDasRtTablebase tb;
    if (!tb.open(path, errOut)) {
      return false;
    }
    if (tb.size() > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(BoardKey))) {
      if (errOut) {
        *errOut = "Tablebase board count overflows size_t";
      }
      return false;
    }
    tb.adviseSequential();
    std::vector<BoardKey> keys(static_cast<size_t>(tb.size()));
    for (uint64_t i = 0; i < tb.size(); ++i) {
      keys[static_cast<size_t>(i)] = tb.keyAt(i);
    }
    tb.adviseDontNeed();
    if (!detail::validateSortedKeys(keys, errOut)) {
      return false;
    }
    outKeys = std::move(keys);
    return true;
  }
  if (magic.size() == sizeof(NNB_TB_MAGIC)
      && std::memcmp(magic.data(), NNB_TB_MAGIC, sizeof(NNB_TB_MAGIC)) == 0) {
    MappedNnbTablebase tb;
    if (!tb.open(path, errOut)) {
      return false;
    }
    if (tb.size() > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(BoardKey))) {
      if (errOut) {
        *errOut = "Tablebase board count overflows size_t";
      }
      return false;
    }
    tb.adviseSequential();
    std::vector<BoardKey> keys(static_cast<size_t>(tb.size()));
    for (uint64_t i = 0; i < tb.size(); ++i) {
      keys[static_cast<size_t>(i)] = tb.keyAt(i);
    }
    tb.adviseDontNeed();
    if (!detail::validateSortedKeys(keys, errOut)) {
      return false;
    }
    outKeys = std::move(keys);
    return true;
  }
  if (magic.size() != sizeof(STATES_V2_MAGIC)
      || std::memcmp(magic.data(), STATES_V2_MAGIC, sizeof(STATES_V2_MAGIC)) == 0
      || std::memcmp(magic.data(), TABLEBASE_V3_MAGIC, sizeof(TABLEBASE_V3_MAGIC)) == 0) {
    return loadInputBoardKeys(path, outKeys, errOut);
  }
  if (errOut) {
    *errOut = "Unrecognized input file magic (expected SRSTV002, SRTBV003, SRTBV004, or "
              "SRTBN002): "
              + path;
  }
  return false;
}

inline constexpr int FH_DEFAULT_TERMINAL_LINES = 230;
inline constexpr int FH_MAX_SUPPORTED_LINES = 500;
// Constant finite-horizon point unit for SRNNF002 (1.0 = one Level-29 30x Tetris = 36,000 pts).
inline constexpr double FH_POINT_UNIT = 36000.0;
// Divisor scaling fhTheoreticalMaxScore(L, terminalLines) into O(1) Layer-1 input slot 335.
inline constexpr double FH_THEO_MAX_FEAT_SCALE = 10.0 * FH_POINT_UNIT;
inline constexpr int NN_HORIZON_DIM = 4;

// Exact NTSC 18-start level at line count L (0..129 -> 18, 130..139 -> 19, ..., 220..229 -> 28,
// 230..239 -> 29, ...). Matches getLevelAfterLineClears20() at every transition.
inline constexpr int fhLevelAtLines18Start(int lines) noexcept {
  return (lines < 130) ? 18 : (19 + (lines - 130) / 10);
}

// Exact NTSC 18-start raw NES points awarded when clearing `lc` lines starting at line count
// `lines`. Increments level before scoring when crossing a level boundary (e.g. 226..229 -> 230+
// scores at level 29 / 30x = 36,000 for a Tetris; 126..129 -> 130+ scores at level 19 / 20x).
inline constexpr double fhRewardAtLines18Start(int lines, int lc) noexcept {
  if (lc <= 0 || lc > 4 || lines < 0) {
    return 0.0;
  }
  const int curLv = fhLevelAtLines18Start(lines);
  const int lvAfter = getLevelAfterLineClears20(curLv, lines, lc);
  return static_cast<double>(nesRawScore(lc, lvAfter));
}

// Exact mathematical supremum of NES points achievable from `lines` before stopping once
// `L >= terminalLines` (solved by 1D dynamic programming over clears lc in 1..4 using a 4-double
// sliding window in registers).
// Examples at terminalLines = 230:
//   L = 229: 36,000 (229 -> 233 Tetris @ 30x)
//   L = 228: 37,160 (228 -> 229 single @ 29x + 229 -> 233 Tetris @ 30x)
//   L = 226: 44,700 (226 -> 229 triple @ 29x + 229 -> 233 Tetris @ 30x)
namespace detail {

template <int TermLines> constexpr std::array<double, TermLines> buildFhTheoMaxTable() noexcept {
  std::array<double, TermLines> tbl{};
  double dp[4] = {0.0, 0.0, 0.0, 0.0};
  for (int l = TermLines - 1; l >= 0; --l) {
    double best = 0.0;
    for (int lc = 1; lc <= 4; ++lc) {
      const double cand = fhRewardAtLines18Start(l, lc) + dp[lc - 1];
      if (cand > best) {
        best = cand;
      }
    }
    tbl[static_cast<size_t>(l)] = best;
    dp[3] = dp[2];
    dp[2] = dp[1];
    dp[1] = dp[0];
    dp[0] = best;
  }
  return tbl;
}

inline constexpr auto FH_THEO_MAX_130 = buildFhTheoMaxTable<130>();
inline constexpr auto FH_THEO_MAX_230 = buildFhTheoMaxTable<230>();
inline constexpr auto FH_THEO_MAX_330 = buildFhTheoMaxTable<330>();

} // namespace detail

inline double fhTheoreticalMaxScore(int lines, int terminalLines = FH_DEFAULT_TERMINAL_LINES,
                                    double terminalHandoffMax = 0.0) noexcept {
  if (lines < 0 || terminalLines <= 0) {
    return 0.0;
  }
  const double termBase = std::max(0.0, terminalHandoffMax);
  if (lines >= terminalLines) {
    return termBase;
  }
  if (termBase == 0.0) {
    if (terminalLines == 230) {
      return detail::FH_THEO_MAX_230[static_cast<size_t>(lines)];
    }
    if (terminalLines == 130) {
      return detail::FH_THEO_MAX_130[static_cast<size_t>(lines)];
    }
    if (terminalLines == 330) {
      return detail::FH_THEO_MAX_330[static_cast<size_t>(lines)];
    }
  }
  if (terminalLines - lines > FH_MAX_SUPPORTED_LINES) {
    return std::numeric_limits<double>::infinity();
  }
  // dp[k] holds optimal score from l + 1 + k (k = 0..3).
  double dp[4] = {termBase, termBase, termBase, termBase};
  double cur = termBase;
  for (int l = terminalLines - 1; l >= lines; --l) {
    double best = 0.0;
    for (int lc = 1; lc <= 4; ++lc) {
      const double cand = fhRewardAtLines18Start(l, lc) + dp[lc - 1];
      if (cand > best) {
        best = cand;
      }
    }
    cur = best;
    dp[3] = dp[2];
    dp[2] = dp[1];
    dp[1] = dp[0];
    dp[0] = best;
  }
  return cur;
}

// Fills the 4 finite-horizon NNUE horizon features from a caller-supplied theoretical max score:
//   out[0] = max(0, terminalLines - lines) / 100.0f   (remaining lines to cap; slot 269)
//   out[1] = cos(pi * r / 2)                          (cyclic mod-4 alignment; slot 270)
//   out[2] = sin(pi * r / 2)                          (cyclic mod-4 alignment; slot 271)
//   out[3] = theoMax / 360000.0f                      (v4 ceiling baseline; slot 335)
// where r = (terminalLines - 1 - lines) % 4 in {0, 1, 2, 3} for lines < terminalLines
// (r = 0 at L = 229 -> 233 Tetris, r = 1 at 228, r = 2 at 227, r = 3 at 226).
inline void fillFhHorizonFeaturesWithTheoMax(int lines, int terminalLines, double theoMax,
                                             float (&out)[NN_HORIZON_DIM]) noexcept {
  const int rem = std::max(0, terminalLines - lines);
  out[0] = static_cast<float>(rem) * 0.01f;
  const int r = (rem > 0) ? ((rem - 1) & 3) : 0;
  static constexpr float COS_MOD4[4] = {1.0f, 0.0f, -1.0f, 0.0f};
  static constexpr float SIN_MOD4[4] = {0.0f, 1.0f, 0.0f, -1.0f};
  out[1] = COS_MOD4[r];
  out[2] = SIN_MOD4[r];
  out[3] = (lines >= 0 && lines < terminalLines && std::isfinite(theoMax) && theoMax > 0.0)
               ? static_cast<float>(theoMax / FH_THEO_MAX_FEAT_SCALE)
               : 0.0f;
}

inline void fillFhHorizonFeatures(int lines, int terminalLines,
                                  float (&out)[NN_HORIZON_DIM]) noexcept {
  const double theoMax = (lines >= 0 && lines < terminalLines)
                             ? fhTheoreticalMaxScore(lines, terminalLines, 0.0)
                             : 0.0;
  fillFhHorizonFeaturesWithTheoMax(lines, terminalLines, theoMax, out);
}

inline void fillFhHorizonFeatures(int lines, int terminalLines,
                                  std::array<float, NN_HORIZON_DIM> &out) noexcept {
  float tmp[NN_HORIZON_DIM];
  fillFhHorizonFeatures(lines, terminalLines, tmp);
  for (int i = 0; i < NN_HORIZON_DIM; ++i) {
    out[static_cast<size_t>(i)] = tmp[i];
  }
}

} // namespace das

#endif // DAS_TABLEBASE_IO_20ROW_HPP
