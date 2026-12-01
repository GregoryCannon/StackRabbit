#ifndef DAS_TABLEBASE_NNB_IO_20ROW_HPP
#define DAS_TABLEBASE_NNB_IO_20ROW_HPP

// Isolated No-Next-Box (no mid-air adjustments) 20-row tablebase binary format (SRTBN002) and
// in-RAM indexed lookup table. Reuses BoardKey, core_20row, FlatBoardIndex, and SRSTV002
// read-only from experimental/das_tablebase/ with zero modifications to main-project files.
//   - Scalar (1 float/board, 20 B/board): V(b)
//   - Piece  (7 floats/board, 44 B/board): V(b, prev), indexed by the previous piece placed to
//     reach board b (exact NES anti-repeat continuation value after placing `prev`).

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
inline constexpr char NNB_TB_V1_LEGACY_MAGIC[8] = {'S', 'R', 'T', 'B', 'N', '0', '0', '1'};

enum class NnbMode : uint32_t {
  Scalar = 1U, // V(b): 1 float/board, 20 B/board on disk
  Piece = 7U,  // V(b, prev): 7 floats/board, 44 B/board on disk
};

constexpr const char *nnbModeName(NnbMode mode) noexcept {
  return (mode == NnbMode::Piece) ? "piece" : "scalar";
}

constexpr bool parseNnbMode(std::string_view s, NnbMode &out) noexcept {
  if (s == "scalar") {
    out = NnbMode::Scalar;
    return true;
  }
  if (s == "piece") {
    out = NnbMode::Piece;
    return true;
  }
  return false;
}

constexpr bool isValidNnbValuesPerBoard(uint32_t v) noexcept {
  return v == 1U || v == static_cast<uint32_t>(NUM_PIECES);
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
  uint32_t valuesPerBoard; // 1 = V(b) scalar, 7 = V(b, prev) piece
  uint32_t flags;          // Bit 0: TB_FLAG_DISCOUNT_PER_LINE; bits 1..31 reserved (0)
  uint32_t reserved;       // 0
  double gamma;            // Discount factor in (0, 1]
  double emptyBoardValue;  // E[V(0)] under rngMode, or MISSING_BOARD_VALUE
  double bellmanResidual;
};
static_assert(sizeof(NnbTablebaseHeader) == 80, "NnbTablebaseHeader must be 80 bytes");

struct PackedNnbScalarRecord {
  uint8_t keyBytes[16];
  uint8_t valueBytes[sizeof(float)];

  BoardKey key() const noexcept {
    BoardKey k{};
    std::memcpy(&k, keyBytes, sizeof(k));
    return k;
  }

  float value() const noexcept {
    float v = 0.0f;
    std::memcpy(&v, valueBytes, sizeof(v));
    return v;
  }

  static PackedNnbScalarRecord make(BoardKey k, float v) noexcept {
    PackedNnbScalarRecord rec{};
    std::memcpy(rec.keyBytes, &k, sizeof(k));
    std::memcpy(rec.valueBytes, &v, sizeof(v));
    return rec;
  }
};
static_assert(sizeof(PackedNnbScalarRecord) == 20, "PackedNnbScalarRecord must be 20 bytes");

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

inline constexpr size_t nnbRecordBytes(uint32_t valuesPerBoard) noexcept {
  return (valuesPerBoard == 1U) ? sizeof(PackedNnbScalarRecord) : sizeof(PackedNnbPieceRecord);
}

namespace detail {

inline bool validateNnbHeader(const NnbTablebaseHeader &hdr, uint64_t payloadBytes,
                              const std::string &path, std::string *errOut,
                              const char expectedMagic[8] = NNB_TB_V2_MAGIC) {
  const std::string magicTag(expectedMagic, 8);
  if (std::memcmp(hdr.magic, expectedMagic, 8) != 0) {
    if (errOut) {
      *errOut = "Invalid " + magicTag + " magic in: " + path;
    }
    return false;
  }
  if (hdr.keyEncoding != KEY_ENCODING_K16_OPT2C
      || hdr.keyBytes != sizeof(BoardKey)
      || hdr.maxRows != BOARD_ROWS
      || hdr.maxHoles != KEY_MAX_HOLES) {
    if (errOut) {
      *errOut = "Unsupported key geometry/encoding in " + magicTag + ": " + path;
    }
    return false;
  }
  if (hdr.rngMode > 1U
      || hdr.rewardMode != REWARD_MODE_NORM_TETRIS
      || !isValidNnbValuesPerBoard(hdr.valuesPerBoard)
      || (hdr.flags & ~TB_FLAG_DISCOUNT_PER_LINE) != 0U
      || hdr.reserved != 0U) {
    if (errOut) {
      *errOut = "Unsupported rngMode/rewardMode/valuesPerBoard/flags in " + magicTag + ": " + path;
    }
    return false;
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    if (errOut) {
      *errOut = "Unsupported level in " + magicTag + ": " + path;
    }
    return false;
  }
  if (!std::isfinite(hdr.gamma) || hdr.gamma <= 0.0 || hdr.gamma > 1.0) {
    if (errOut) {
      *errOut = "Invalid gamma in " + magicTag + ": " + path;
    }
    return false;
  }
  if (!std::isfinite(hdr.emptyBoardValue)
      || !std::isfinite(hdr.bellmanResidual)
      || hdr.bellmanResidual < 0.0) {
    if (errOut) {
      *errOut = "Invalid header metrics in " + magicTag + ": " + path;
    }
    return false;
  }
  if (hdr.numBoards >= static_cast<uint64_t>(INVALID_BOARD_ID)) {
    if (errOut) {
      *errOut = "Board count exceeds 32-bit boardId capacity in " + magicTag + ": " + path;
    }
    return false;
  }
  const uint64_t recBytes = static_cast<uint64_t>(nnbRecordBytes(hdr.valuesPerBoard));
  if (payloadBytes % recBytes != 0ULL || payloadBytes / recBytes != hdr.numBoards) {
    if (errOut) {
      *errOut = "File size mismatch for " + magicTag + " payload in: " + path;
    }
    return false;
  }
  return true;
}

} // namespace detail

inline NnbTablebaseHeader makeNnbHeader(uint64_t numBoards, NnbMode mode, RngMode rngMode,
                                        int level, double gamma, DiscountMode discountMode,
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
  hdr.valuesPerBoard = static_cast<uint32_t>(mode);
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
      *errOut = "Invalid valuesPerBoard in SRTBN002 header";
    }
    return false;
  }
  const size_t n = sortedKeys.size();
  const size_t vpb = static_cast<size_t>(hdr.valuesPerBoard);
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
  const uint64_t recBytes = static_cast<uint64_t>(nnbRecordBytes(hdr.valuesPerBoard));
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
    if (vpb == 1U) {
      std::vector<PackedNnbScalarRecord> buf;
      buf.reserve(std::min(n, CHUNK));
      for (size_t base = 0; base < n; base += CHUNK) {
        const size_t cnt = std::min(CHUNK, n - base);
        buf.clear();
        for (size_t i = 0; i < cnt; ++i) {
          buf.push_back(PackedNnbScalarRecord::make(sortedKeys[base + i],
                                                    static_cast<float>(values[base + i])));
        }
        out.write(reinterpret_cast<const char *>(buf.data()),
                  static_cast<std::streamsize>(cnt * sizeof(PackedNnbScalarRecord)));
        if (!out.good()) {
          if (errOut) {
            *errOut = "Failed writing SRTBN002 scalar payload: " + tmpPath;
          }
          out.close();
          std::filesystem::remove(tmpPath, ec);
          return false;
        }
      }
    } else {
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
    if (!next.openIntoEmpty(path, NNB_TB_V2_MAGIC, errOut)) {
      return false;
    }
    close();
    moveFrom(std::move(next));
    return true;
  }

  // Opens a legacy SRTBN001 (V(b, cur)) tablebase strictly for lossless conversion or key reading.
  bool openLegacyV1(const std::string &path, std::string *errOut = nullptr) {
    MappedNnbTablebase next;
    if (!next.openIntoEmpty(path, NNB_TB_V1_LEGACY_MAGIC, errOut)) {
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
  bool isV2() const noexcept {
    return loaded_ && std::memcmp(header_.magic, NNB_TB_V2_MAGIC, sizeof(NNB_TB_V2_MAGIC)) == 0;
  }
  uint64_t size() const noexcept { return loaded_ ? header_.numBoards : 0ULL; }
  const NnbTablebaseHeader &header() const noexcept { return header_; }
  uint32_t valuesPerBoard() const noexcept { return header_.valuesPerBoard; }
  NnbMode mode() const noexcept {
    return (header_.valuesPerBoard == 1U) ? NnbMode::Scalar : NnbMode::Piece;
  }
  bool isScalar() const noexcept { return header_.valuesPerBoard == 1U; }
  bool isPiece() const noexcept {
    return header_.valuesPerBoard == static_cast<uint32_t>(NUM_PIECES);
  }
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
    if (isScalar()) {
      return reinterpret_cast<const PackedNnbScalarRecord *>(payloadPtr_)[idx].key();
    }
    return reinterpret_cast<const PackedNnbPieceRecord *>(payloadPtr_)[idx].key();
  }

  float scalarValueAt(uint64_t idx) const noexcept {
    assert(loaded_ && isScalar() && idx < header_.numBoards);
    return reinterpret_cast<const PackedNnbScalarRecord *>(payloadPtr_)[idx].value();
  }

  void copyPieceValuesAt(uint64_t idx, float out[NUM_PIECES]) const noexcept {
    assert(loaded_ && isPiece() && idx < header_.numBoards);
    reinterpret_cast<const PackedNnbPieceRecord *>(payloadPtr_)[idx].copyValues(out);
  }

  double expectedValueAt(uint64_t idx) const noexcept {
    if (isScalar()) {
      return static_cast<double>(scalarValueAt(idx));
    }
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

  bool lookupScalar(BoardKey target, float &outVal) const noexcept {
    if (!isScalar()) {
      return false;
    }
    uint64_t idx = 0;
    if (!findIndex(target, idx)) {
      return false;
    }
    outVal = scalarValueAt(idx);
    return true;
  }

  bool lookupPiece(BoardKey target, float outVals[NUM_PIECES]) const noexcept {
    if (!isPiece()) {
      return false;
    }
    uint64_t idx = 0;
    if (!findIndex(target, idx)) {
      return false;
    }
    copyPieceValuesAt(idx, outVals);
    return true;
  }

private:
  bool openIntoEmpty(const std::string &path, const char expectedMagic[8], std::string *errOut) {
    const std::string magicTag(expectedMagic, 8);
#ifndef _WIN32
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
      if (errOut) {
        *errOut = "Failed to open " + magicTag + " file: " + path;
      }
      return false;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
      if (errOut) {
        *errOut = "Failed to stat " + magicTag + " file: " + path;
      }
      close();
      return false;
    }
    if (st.st_size < static_cast<off_t>(sizeof(NnbTablebaseHeader))) {
      if (errOut) {
        *errOut = magicTag + " file smaller than header: " + path;
      }
      close();
      return false;
    }
    const uint64_t totalBytes = static_cast<uint64_t>(st.st_size);
    if (totalBytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      if (errOut) {
        *errOut = magicTag + " file exceeds virtual address space: " + path;
      }
      close();
      return false;
    }
    mappedSize_ = static_cast<size_t>(totalBytes);
    void *ptr = ::mmap(nullptr, mappedSize_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
      if (errOut) {
        *errOut = "mmap failed for " + magicTag + " file: " + path;
      }
      close();
      return false;
    }
    mappedPtr_ = ptr;
    ::madvise(mappedPtr_, mappedSize_, MADV_RANDOM);
    std::memcpy(&header_, mappedPtr_, sizeof(header_));
    const uint64_t payloadBytes = totalBytes - sizeof(NnbTablebaseHeader);
    if (!detail::validateNnbHeader(header_, payloadBytes, path, errOut, expectedMagic)) {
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
        *errOut = "Failed to open " + magicTag + " file: " + path;
      }
      return false;
    }
    const std::streamoff sz = in.tellg();
    if (sz < static_cast<std::streamoff>(sizeof(NnbTablebaseHeader))) {
      if (errOut) {
        *errOut = magicTag + " file smaller than header: " + path;
      }
      return false;
    }
    rawBuf_.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char *>(rawBuf_.data()), sz);
    if (!in.good()) {
      close();
      if (errOut) {
        *errOut = "Failed reading " + magicTag + " file: " + path;
      }
      return false;
    }
    std::memcpy(&header_, rawBuf_.data(), sizeof(header_));
    const uint64_t payloadBytes = static_cast<uint64_t>(sz) - sizeof(NnbTablebaseHeader);
    if (!detail::validateNnbHeader(header_, payloadBytes, path, errOut, expectedMagic)) {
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

// In-RAM O(1) indexed SRTBN002 tablebase for fast rollouts, distillation, and benchmarking.
// Memory: ~36.8 B/board for Scalar (32.8 B FlatBoardIndex + 4 B float) and ~60.8 B/board for Piece.
class IndexedNnbTablebase {
public:
  bool buildFromMapped(const MappedNnbTablebase &mapped, std::string *errOut = nullptr) {
    if (!mapped.isLoaded()) {
      if (errOut) {
        *errOut = "Cannot index unloaded MappedNnbTablebase";
      }
      return false;
    }
    if (!mapped.isV2()) {
      if (errOut) {
        *errOut = "IndexedNnbTablebase requires an SRTBN002 (V(b, prev)) tablebase; convert "
                  "legacy SRTBN001 files with --convert-vcur-to-vprev first";
      }
      return false;
    }
    const uint64_t n64 = mapped.size();
    const uint32_t vpb = mapped.valuesPerBoard();
    if (n64 >= static_cast<uint64_t>(INVALID_BOARD_ID)
        || n64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / vpb)) {
      if (errOut) {
        *errOut = "IndexedNnbTablebase size overflow";
      }
      return false;
    }
    const size_t n = static_cast<size_t>(n64);
    mapped.adviseSequential();

    std::vector<float> nextValues(n * static_cast<size_t>(vpb));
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
          if (vpb == 1U) {
            const float v = mapped.scalarValueAt(idx);
            if (!std::isfinite(v) || v < 0.0f) {
              validationErr = "Invalid scalar value in SRTBN002";
              return EMPTY_KEY;
            }
            nextValues[i] = v;
          } else {
            float row[NUM_PIECES];
            mapped.copyPieceValuesAt(idx, row);
            for (int p = 0; p < NUM_PIECES; ++p) {
              if (!std::isfinite(row[p]) || row[p] < 0.0f) {
                validationErr = "Invalid piece value in SRTBN002";
                return EMPTY_KEY;
              }
              nextValues[i * NUM_PIECES + static_cast<size_t>(p)] = row[p];
            }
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
  NnbMode mode() const noexcept {
    return (header_.valuesPerBoard == 1U) ? NnbMode::Scalar : NnbMode::Piece;
  }
  bool isScalar() const noexcept { return header_.valuesPerBoard == 1U; }
  bool isPiece() const noexcept {
    return header_.valuesPerBoard == static_cast<uint32_t>(NUM_PIECES);
  }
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

  bool lookupScalar(BoardKey k, float &outVal) const noexcept {
    if (!loaded_ || !isScalar()) {
      return false;
    }
    const uint32_t id = index_.find(k);
    if (id == INVALID_BOARD_ID) {
      return false;
    }
    outVal = values_[id];
    return true;
  }

  bool lookupPiece(BoardKey k, float outVals[NUM_PIECES]) const noexcept {
    if (!loaded_ || !isPiece()) {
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

  float scalarValueById(uint32_t id) const noexcept {
    assert(loaded_ && isScalar() && id < header_.numBoards);
    return values_[id];
  }

  void copyPieceValuesById(uint32_t id, float outVals[NUM_PIECES]) const noexcept {
    assert(loaded_ && isPiece() && id < header_.numBoards);
    std::memcpy(outVals, &values_[static_cast<size_t>(id) * NUM_PIECES],
                NUM_PIECES * sizeof(float));
  }

  // Stationary expected value E[V(b)]: V(b) for scalar, or sum_p pi(p) * V(b, p) for piece.
  double expectedValueById(uint32_t id) const noexcept {
    assert(loaded_ && id < header_.numBoards);
    if (isScalar()) {
      return static_cast<double>(values_[id]);
    }
    const float *row = &values_[static_cast<size_t>(id) * NUM_PIECES];
    double ev = 0.0;
    for (int p = 0; p < NUM_PIECES; ++p) {
      ev += openingProb_[static_cast<size_t>(p)] * static_cast<double>(row[p]);
    }
    return ev;
  }

  // Post-lock continuation value after placing `prevPiece` to land on board `id`.
  // Scalar returns V(b); Piece returns V(b, prev = prevPiece) in O(1) directly.
  double continuationById(uint32_t id, int prevPiece) const noexcept {
    assert(loaded_ && id < header_.numBoards);
    if (isScalar()) {
      return static_cast<double>(values_[id]);
    }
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

// Loads strictly sorted BoardKeys from SRSTV002, SRTBN002, or legacy SRTBN001 (keys only).
// Rejects Next-Box SRTBV003/SRTBV004/SRTBS001 files explicitly to prevent cross-contamination.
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
  const bool isV2 = (std::memcmp(magic, NNB_TB_V2_MAGIC, sizeof(NNB_TB_V2_MAGIC)) == 0);
  const bool isV1 =
      (std::memcmp(magic, NNB_TB_V1_LEGACY_MAGIC, sizeof(NNB_TB_V1_LEGACY_MAGIC)) == 0);
  if (isV2 || isV1) {
    MappedNnbTablebase tb;
    const bool opened = isV2 ? tb.open(path, errOut) : tb.openLegacyV1(path, errOut);
    if (!opened) {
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
    *errOut = "Unrecognized NNB input magic (expected SRSTV002, SRTBN002, or SRTBN001): " + path;
  }
  return false;
}

} // namespace das::nnb

#endif // DAS_TABLEBASE_NNB_IO_20ROW_HPP
