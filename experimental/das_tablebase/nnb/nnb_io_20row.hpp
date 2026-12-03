#ifndef DAS_TABLEBASE_NNB_IO_20ROW_HPP
#define DAS_TABLEBASE_NNB_IO_20ROW_HPP

// No-Next-Box (no mid-air adjustments) 20-row tablebase binary format (SRTBN002) and in-RAM
// indexed lookup table. Stores 7 floats/board (44 B/board): V(b, prev), indexed by the previous
// piece placed to reach board b (exact NES anti-repeat continuation value after placing `prev`).

#include "../core_20row.hpp"
#include "../tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace das::nnb {

inline constexpr char NNB_TB_V2_MAGIC[8] = {'S', 'R', 'T', 'B', 'N', '0', '0', '2'};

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
  if (std::memcmp(hdr.magic, NNB_TB_V2_MAGIC, sizeof(NNB_TB_V2_MAGIC)) != 0) {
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
  std::memcpy(hdr.magic, NNB_TB_V2_MAGIC, sizeof(NNB_TB_V2_MAGIC));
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

// Writes an SRTBN002 tablebase atomically (.tmp + rename) after pre-validating header, keys, and
// finite non-negative values so a failed write can never corrupt an existing file.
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
  if (!das::detail::validateSortedKeys(sortedKeys, errOut)) {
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

  std::error_code ec;
  const std::filesystem::path targetPath(path);
  if (targetPath.has_parent_path()) {
    std::filesystem::create_directories(targetPath.parent_path(), ec);
    if (ec) {
      if (errOut) {
        *errOut = "Failed to create parent directories for " + path + ": " + ec.message();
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
        *errOut = "Failed to open temporary SRTBN002 output: " + tmpPath;
      }
      return false;
    }
    out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    if (!out.good()) {
      if (errOut) {
        *errOut = "Failed writing SRTBN002 header: " + tmpPath;
      }
      out.close();
      std::filesystem::remove(tmpPath, ec);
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
        if (errOut) {
          *errOut = "Failed writing SRTBN002 piece payload: " + tmpPath;
        }
        out.close();
        std::filesystem::remove(tmpPath, ec);
        return false;
      }
    }
    out.flush();
    if (!out.good()) {
      if (errOut) {
        *errOut = "Failed flushing SRTBN002 output: " + tmpPath;
      }
      out.close();
      std::filesystem::remove(tmpPath, ec);
      return false;
    }
  }

  std::filesystem::rename(tmpPath, path, ec);
  if (ec) {
    if (errOut) {
      *errOut = "Failed renaming temporary SRTBN002 file to " + path + ": " + ec.message();
    }
    std::error_code rmEc;
    std::filesystem::remove(tmpPath, rmEc);
    return false;
  }
  return true;
}

// Memory-mapped reader for SRTBN002 tablebases (transactional open, O(log N) binary search).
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

  bool open(const std::string &path, std::string *errOut = nullptr) {
    MappedNnbTablebase next;
    if (!next.openIntoEmpty(path, errOut)) {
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
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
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
  double gamma() const noexcept { return header_.gamma; }
  DiscountMode discountMode() const noexcept {
    return ((header_.flags & TB_FLAG_DISCOUNT_PER_LINE) != 0U) ? DiscountMode::PerLine
                                                               : DiscountMode::PerPiece;
  }
  double emptyBoardValue() const noexcept {
    return loaded_ ? header_.emptyBoardValue : MISSING_BOARD_VALUE;
  }

  BoardKey keyAt(uint64_t idx) const noexcept {
    assert(loaded_ && idx < header_.numBoards);
    return reinterpret_cast<const PackedNnbPieceRecord *>(payloadPtr_)[idx].key();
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
      const uint64_t mid = lo + (hi - lo) / 2;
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
    if (prevPiece < 0 || prevPiece >= NUM_PIECES) {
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
  bool openIntoEmpty(const std::string &path, std::string *errOut) {
#ifndef _WIN32
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      if (errOut) {
        *errOut = "Failed to open SRTBN002 file: " + path;
      }
      return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
      if (errOut) {
        *errOut = "Failed to stat SRTBN002 file: " + path;
      }
      close();
      return false;
    }
    if (st.st_size < static_cast<off_t>(sizeof(NnbTablebaseHeader))) {
      if (errOut) {
        *errOut = "SRTBN002 file smaller than header: " + path;
      }
      close();
      return false;
    }
    const uint64_t totalBytes = static_cast<uint64_t>(st.st_size);
    if (totalBytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      if (errOut) {
        *errOut = "SRTBN002 file exceeds virtual address space: " + path;
      }
      close();
      return false;
    }
    mappedSize_ = static_cast<size_t>(totalBytes);
    void *ptr = ::mmap(nullptr, mappedSize_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
      if (errOut) {
        *errOut = "mmap failed for SRTBN002 file: " + path;
      }
      close();
      return false;
    }
    mappedPtr_ = ptr;
    ::madvise(mappedPtr_, mappedSize_, MADV_RANDOM);
    std::memcpy(&header_, mappedPtr_, sizeof(header_));
    const uint64_t payloadBytes = totalBytes - sizeof(NnbTablebaseHeader);
    if (!detail::validateNnbHeader(header_, payloadBytes, path, errOut)) {
      close();
      return false;
    }
    payloadPtr_ = static_cast<const uint8_t *>(mappedPtr_) + sizeof(NnbTablebaseHeader);
    loaded_ = true;
    return true;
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
    loaded_ = true;
    return true;
#endif
  }

  void moveFrom(MappedNnbTablebase &&other) noexcept {
#ifndef _WIN32
    fd_ = other.fd_;
    mappedPtr_ = other.mappedPtr_;
    other.fd_ = -1;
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
  int fd_ = -1;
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

    std::vector<float> nextValues(n * static_cast<size_t>(NUM_PIECES));
    BoardKey prevKey{};
    bool havePrev = false;
    std::string validationErr;

    FlatBoardIndex nextIndex;
    const bool built = nextIndex.buildFromAccessor(
        n,
        [&](size_t i) -> BoardKey {
          const uint64_t idx = static_cast<uint64_t>(i);
          const BoardKey k = mapped.keyAt(idx);
          if (!isValidBoardKey(k)) {
            validationErr = "Invalid BoardKey encountered while indexing SRTBN002";
            return EMPTY_KEY;
          }
          if (havePrev && k <= prevKey) {
            validationErr = "SRTBN002 keys are not strictly sorted ascending";
            return EMPTY_KEY;
          }
          prevKey = k;
          havePrev = true;
          float row[NUM_PIECES];
          mapped.copyPieceValuesAt(idx, row);
          for (int p = 0; p < NUM_PIECES; ++p) {
            if (!std::isfinite(row[p]) || row[p] < 0.0f) {
              validationErr = "Invalid piece value in SRTBN002";
              return EMPTY_KEY;
            }
            nextValues[i * NUM_PIECES + static_cast<size_t>(p)] = row[p];
          }
          return k;
        },
        errOut);
    if (!built) {
      if (!validationErr.empty() && errOut) {
        *errOut = validationErr;
      }
      return false;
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
  double gamma() const noexcept { return header_.gamma; }
  DiscountMode discountMode() const noexcept {
    return ((header_.flags & TB_FLAG_DISCOUNT_PER_LINE) != 0U) ? DiscountMode::PerLine
                                                               : DiscountMode::PerPiece;
  }
  double emptyBoardValue() const noexcept {
    return loaded_ ? header_.emptyBoardValue : MISSING_BOARD_VALUE;
  }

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

// Loads strictly sorted BoardKeys from SRSTV002 or SRTBN002; rejects all other tablebase magics.
inline bool loadBoardKeysFromStatesOrNnbTb(const std::string &path, std::vector<BoardKey> &outKeys,
                                           std::string *errOut = nullptr) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (errOut) {
      *errOut = "Failed to open input file: " + path;
    }
    return false;
  }
  char magic[8] = {};
  in.read(magic, sizeof(magic));
  if (!in.good()) {
    if (errOut) {
      *errOut = "Input file smaller than 8-byte magic: " + path;
    }
    return false;
  }
  in.close();

  if (std::memcmp(magic, STATES_V2_MAGIC, sizeof(STATES_V2_MAGIC)) == 0) {
    return readStatesFileV2(path, outKeys, errOut);
  }
  if (std::memcmp(magic, NNB_TB_V2_MAGIC, sizeof(NNB_TB_V2_MAGIC)) == 0) {
    MappedNnbTablebase tb;
    if (!tb.open(path, errOut)) {
      return false;
    }
    tb.adviseSequential();
    const uint64_t n = tb.size();
    std::vector<BoardKey> keys(static_cast<size_t>(n));
    for (uint64_t i = 0; i < n; ++i) {
      keys[static_cast<size_t>(i)] = tb.keyAt(i);
    }
    tb.adviseDontNeed();
    if (!das::detail::validateSortedKeys(keys, errOut)) {
      return false;
    }
    outKeys = std::move(keys);
    return true;
  }
  if (errOut) {
    *errOut = "Unrecognized NNB input magic (expected SRSTV002 or SRTBN002): " + path;
  }
  return false;
}

} // namespace das::nnb

#endif // DAS_TABLEBASE_NNB_IO_20ROW_HPP
