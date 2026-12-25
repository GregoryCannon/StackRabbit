#ifndef CPP_DISTILL_COMMON_HPP
#define CPP_DISTILL_COMMON_HPP

#include "../das_tablebase/core_20row.hpp"
#include "../das_tablebase/dig_benchmark_dataset_20row.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace distill {

inline constexpr uint8_t ANCHOR_10HZ_L19 = 0U; // max5=6,  g=2, hNeut=4, rho=0.5534
inline constexpr uint8_t ANCHOR_10HZ_L18 = 1U; // max5=10, g=3, hNeut=5, rho=0.7560
inline constexpr uint8_t ANCHOR_30HZ_L19 = 2U; // max5=14, g=2, hNeut=8, rho=0.8507

inline constexpr uint8_t STRATUM_NEUTRAL = 0U;
inline constexpr uint8_t STRATUM_CLEAN_ABOVE = 1U;
inline constexpr uint8_t STRATUM_DIG = 2U;
inline constexpr uint8_t STRATUM_HIGH_CRISIS = 3U;
inline constexpr uint8_t STRATUM_SYNTH_TALL = 4U;

inline constexpr double PER_LINE_STEP_TIEBREAK = 0.9999;

// Properly hashed independent SplitMix64 trial seed (prevents Weyl-stride shift collisions
// where `seed + k * 0x9E3779B97F4A7C15ULL` shares one shifted piece stream across all k!).
inline uint64_t mixTrialSeed(uint64_t seedBase, uint64_t boardIdx, uint64_t trialIdx) noexcept {
  const uint64_t hB =
      das::detail::splitmix64Mix(boardIdx * 0xBF58476D1CE4E5B9ULL + 0x9E3779B97F4A7C15ULL);
  const uint64_t hK =
      das::detail::splitmix64Mix(trialIdx * 0x94D049BB133111EBULL + 0xD1B54A32D192ED03ULL);
  return das::detail::splitmix64Mix(seedBase ^ hB ^ hK);
}

struct BoardMetrics {
  int h[das::BOARD_WIDTH];
  int maxLeft9;
  int maxAll;
  int col9H;
  int numHoles;
  int maxAdjDiff; // max |h[c+1] - h[c]| for c in 0..7
  int filledCells;
};

inline BoardMetrics computeBoardMetrics(const uint16_t rows[das::BOARD_ROWS]) noexcept {
  BoardMetrics m{};
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    const uint16_t row = rows[r] & 0x3FFU;
    m.filledCells += __builtin_popcount(static_cast<unsigned int>(row));
    for (int c = 0; c < das::BOARD_WIDTH; ++c) {
      const bool filled = ((row >> (9 - c)) & 1U) != 0U;
      if (filled) {
        if (m.h[c] == 0) {
          m.h[c] = das::BOARD_ROWS - r;
        }
      } else if (m.h[c] > 0) {
        m.numHoles++;
      }
    }
  }
  m.col9H = m.h[9];
  for (int c = 0; c < 9; ++c) {
    m.maxLeft9 = std::max(m.maxLeft9, m.h[c]);
  }
  m.maxAll = std::max(m.maxLeft9, m.col9H);
  for (int c = 0; c < 8; ++c) {
    m.maxAdjDiff = std::max(m.maxAdjDiff, std::abs(m.h[c + 1] - m.h[c]));
  }
  return m;
}

inline bool isNeutralMetrics(const BoardMetrics &m, int hNeut) noexcept {
  if (hNeut < 0) return false;
  return (m.numHoles == 0) && (m.col9H == 0) && (m.maxLeft9 <= hNeut) && (m.maxAdjDiff <= 2);
}

// Clean, flat, open-well low neutral stopping set N_r.
inline bool isNeutralBoard(const uint16_t rows[das::BOARD_ROWS], int hNeut) noexcept {
  if (hNeut < 0) return false;
  return isNeutralMetrics(computeBoardMetrics(rows), hNeut);
}

inline float nesClearRewardTeq(int lc) noexcept {
  static constexpr float kRew[5] = {
      0.0f,
      40.0f / 1200.0f,
      100.0f / 1200.0f,
      300.0f / 1200.0f,
      1.0f,
  };
  return (lc >= 0 && lc <= 4) ? kRew[lc] : 0.0f;
}

// Returns a 7-bit mask where bit `p` is 1 iff piece `p` has at least one legal placement.
inline uint8_t computePieceAliveMask(const uint16_t rows[das::BOARD_ROWS], int gravity,
                                     das::InputSpeed speed) noexcept {
  // Fast path: if rows 0 and 1 are clear in spawn cols 2..7 (0x0FCU), all 7 pieces can spawn & lock.
  if (((rows[0] | rows[1]) & 0x0FCU) == 0U) {
    return 0x7FU;
  }
  const das::Board20 b = das::Board20::fromRows(rows);
  uint8_t mask = 0U;
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    if (das::hasAnyLegalMove(b, p, gravity, speed)) {
      mask |= static_cast<uint8_t>(1U << p);
    }
  }
  return mask;
}

inline bool anyPieceHasLegalMove(const uint16_t rows[das::BOARD_ROWS], int gravity,
                                 das::InputSpeed speed) noexcept {
  if ((rows[0] & 0x078U) == 0U) {
    return true;
  }
  return computePieceAliveMask(rows, gravity, speed) != 0U;
}

inline bool isValidBoardRows(const uint16_t rows[das::BOARD_ROWS]) noexcept {
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    if (rows[r] >= das::FULL_ROW_MASK) {
      return false;
    }
  }
  return true;
}

inline bool isAllZeroBoard(const uint16_t rows[das::BOARD_ROWS]) noexcept {
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    if ((rows[r] & 0x3FFU) != 0U) return false;
  }
  return true;
}

// Exact 20-row bitmask key (normalized to 10 bits per row) for leak-free deduplication & exclusion.
struct RowsOnlyKey {
  std::array<uint16_t, das::BOARD_ROWS> rows{};

  static RowsOnlyKey fromRows(const uint16_t src[das::BOARD_ROWS]) noexcept {
    RowsOnlyKey k{};
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      k.rows[static_cast<size_t>(r)] = static_cast<uint16_t>(src[r] & 0x3FFU);
    }
    return k;
  }

  bool operator==(const RowsOnlyKey &o) const noexcept { return rows == o.rows; }
};

struct RowsOnlyKeyHash {
  size_t operator()(const RowsOnlyKey &k) const noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int r = 0; r < das::BOARD_ROWS; r += 4) {
      const uint64_t w = static_cast<uint64_t>(k.rows[static_cast<size_t>(r + 0)]) |
                         (static_cast<uint64_t>(k.rows[static_cast<size_t>(r + 1)]) << 16) |
                         (static_cast<uint64_t>(k.rows[static_cast<size_t>(r + 2)]) << 32) |
                         (static_cast<uint64_t>(k.rows[static_cast<size_t>(r + 3)]) << 48);
      h ^= w;
      h *= 0x100000001B3ULL;
      h ^= (h >> 33);
    }
    return static_cast<size_t>(h);
  }
};

using RowsOnlySet = std::unordered_set<RowsOnlyKey, RowsOnlyKeyHash>;

// Fixed canonical OOD probe suite (matching experimental/dig_arch_lab & nnue_20row probes).
struct OodProbeBoard {
  const char *name;
  uint16_t rows[das::BOARD_ROWS];
};

inline void makeCleanSlab(int height, uint16_t outRows[das::BOARD_ROWS]) noexcept {
  const int clamped = std::clamp(height, 0, das::BOARD_ROWS);
  std::fill(outRows, outRows + das::BOARD_ROWS, uint16_t{0});
  for (int r = das::BOARD_ROWS - clamped; r < das::BOARD_ROWS; ++r) {
    outRows[r] = 0x3FEU; // cols 0..8 filled, col 9 open
  }
}

inline void makeHoleSlab(int height, int numHoles, uint16_t outRows[das::BOARD_ROWS]) noexcept {
  const int clamped = std::clamp(height, 0, das::BOARD_ROWS);
  makeCleanSlab(clamped, outRows);
  for (int k = 0; k < numHoles && k < clamped - 1; ++k) {
    const int r = das::BOARD_ROWS - 1 - k;
    const int c = (k * 3) % 8;
    outRows[r] &= static_cast<uint16_t>(~(1U << (9 - c)));
  }
}

inline void makeSpireH18(uint16_t outRows[das::BOARD_ROWS]) noexcept {
  std::fill(outRows, outRows + das::BOARD_ROWS, uint16_t{0});
  for (int r = 2; r < das::BOARD_ROWS; ++r) {
    outRows[r] = 0x070U; // exact repo-canonical center spire H=18 (cols 3, 4, 5)
  }
}

inline std::vector<OodProbeBoard> buildOodProbes() {
  std::vector<OodProbeBoard> out;
  auto addClean = [&](const char *name, int h) {
    OodProbeBoard p{};
    p.name = name;
    makeCleanSlab(h, p.rows);
    out.push_back(p);
  };
  auto addHoles = [&](const char *name, int h, int nh) {
    OodProbeBoard p{};
    p.name = name;
    makeHoleSlab(h, nh, p.rows);
    out.push_back(p);
  };
  addClean("empty", 0);
  addClean("clean_H4", 4);
  addClean("clean_H8", 8);
  addClean("clean_H10", 10);
  addClean("clean_H12", 12);
  addClean("clean_H14", 14);
  addClean("clean_H16", 16);
  addClean("clean_H18", 18);
  addHoles("3hole_H10", 10, 3);
  addHoles("3hole_H12", 12, 3);
  addHoles("3hole_H14", 14, 3);
  {
    OodProbeBoard p{};
    p.name = "spire_H18";
    makeSpireH18(p.rows);
    out.push_back(p);
  }
  return out;
}

inline bool parseStrictUnsignedInt(std::string_view sv, int &outVal) noexcept {
  if (sv.empty() || sv.size() > 6) return false;
  int v = 0;
  for (char ch : sv) {
    if (ch < '0' || ch > '9') return false;
    v = v * 10 + (ch - '0');
  }
  outVal = v;
  return true;
}

inline int decodeBoardEncodingChar(char ch) noexcept {
  if (ch >= 'a' && ch <= 'z') return ch - 'a';
  if (ch >= 'A' && ch <= 'F') return 26 + (ch - 'A');
  return -1;
}

// Strict zero-allocation decoder for compressed benchmark board strings ("<empty>,<mid>,<bottom>").
inline bool decodeBenchmarkBoardString(std::string_view compressed,
                                       uint16_t outRows[das::BOARD_ROWS]) noexcept {
  std::fill(outRows, outRows + das::BOARD_ROWS, uint16_t{0});
  const size_t c1 = compressed.find(',');
  if (c1 == std::string_view::npos) return false;
  const size_t c2 = compressed.find(',', c1 + 1);
  if (c2 == std::string_view::npos) return false;
  // Reject extra commas
  if (compressed.find(',', c2 + 1) != std::string_view::npos) return false;

  int numEmpty = 0;
  int numBottom = 0;
  if (!parseStrictUnsignedInt(compressed.substr(0, c1), numEmpty)) return false;
  if (!parseStrictUnsignedInt(compressed.substr(c2 + 1), numBottom)) return false;

  const std::string_view mid = compressed.substr(c1 + 1, c2 - c1 - 1);
  if ((mid.size() % 2) != 0) return false;
  const int numMid = static_cast<int>(mid.size() / 2);
  if (numEmpty < 0 || numBottom < 0 || numEmpty + numMid + numBottom != das::BOARD_ROWS) {
    return false;
  }

  int row = numEmpty;
  for (size_t i = 0; i < mid.size(); i += 2) {
    const int li = decodeBoardEncodingChar(mid[i]);
    const int ri = decodeBoardEncodingChar(mid[i + 1]);
    if (li < 0 || ri < 0) return false;
    outRows[row++] = static_cast<uint16_t>((li << 5) | ri);
  }
  for (; row < das::BOARD_ROWS; ++row) {
    outRows[row] = 0x3FEU; // FULL_ROW - 1
  }
  return true;
}

// ---------- Compact Binary Dataset Formats (shared C++ <-> Python) ----------

inline constexpr char VAL_FILE_MAGIC[8] = {'S', 'R', 'D', 'V', '0', '0', '0', '1'};
inline constexpr char DEC_FILE_MAGIC[8] = {'S', 'R', 'D', 'D', '0', '0', '0', '1'};

struct DistillValFileHeader {
  char magic[8];
  uint32_t version;
  uint8_t anchorId;
  uint8_t gravity;
  uint8_t is30hz;
  uint8_t hNeut;
  uint32_t count;
  uint32_t reserved;
  float rhoEmp;
  float vEmpty;
};
static_assert(sizeof(DistillValFileHeader) == 32, "DistillValFileHeader must be 32 bytes");

struct DistillValRecord {
  uint16_t rows[das::BOARD_ROWS]; // 40 bytes
  float S;                        // 44
  float A;                        // 48
  uint8_t anchorId;               // 49
  uint8_t stratum;                // 50
  uint16_t numTrials;             // 52
  int8_t prevPiece;               // 53 (-1 for stationary, 0..6 for piece-conditioned)
  uint8_t reserved[3];            // 56
};
static_assert(sizeof(DistillValRecord) == 56, "DistillValRecord must be 56 bytes");

struct DistillDecFileHeader {
  char magic[8];
  uint32_t version;
  uint8_t anchorId;
  uint8_t gravity;
  uint8_t is30hz;
  uint8_t reserved0;
  uint32_t numDecisions;
  uint32_t numCands;
  uint64_t reserved1;
};
static_assert(sizeof(DistillDecFileHeader) == 32, "DistillDecFileHeader must be 32 bytes");

struct DistillDecMeta {
  int32_t candOffset;
  uint16_t candCount;
  uint8_t curPiece;
  uint8_t anchorId;
  uint8_t stratum;
  uint8_t reserved[3];
};
static_assert(sizeof(DistillDecMeta) == 12, "DistillDecMeta must be 12 bytes");
static_assert(das::MAX_PLACEMENTS <= std::numeric_limits<uint16_t>::max(),
              "MAX_PLACEMENTS must fit in uint16_t candCount");

struct DistillCandRecord {
  uint16_t rows[das::BOARD_ROWS]; // 40 bytes
  float qTeacher;                 // 44 bytes (in Teq)
  uint8_t lc;                     // 45
  uint8_t terminal;               // 46
  uint8_t reserved[2];            // 48
};
static_assert(sizeof(DistillCandRecord) == 48, "DistillCandRecord must be 48 bytes");

inline bool readValFile(const std::string &path, DistillValFileHeader &hdrOut,
                        std::vector<DistillValRecord> &recsOut, std::string *errOut = nullptr) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    if (errOut) *errOut = "Cannot open val file: " + path;
    return false;
  }
  const std::streamoff fileSize = in.tellg();
  if (fileSize < static_cast<std::streamoff>(sizeof(hdrOut))) {
    if (errOut) *errOut = "Truncated SRDV0001 header in: " + path;
    return false;
  }
  in.seekg(0, std::ios::beg);
  in.read(reinterpret_cast<char *>(&hdrOut), sizeof(hdrOut));
  if (!in.good() || std::memcmp(hdrOut.magic, VAL_FILE_MAGIC, 8) != 0 || hdrOut.version != 1U) {
    if (errOut) *errOut = "Invalid SRDV0001 header in: " + path;
    return false;
  }
  const uint64_t expectedSize =
      sizeof(hdrOut) + static_cast<uint64_t>(hdrOut.count) * sizeof(DistillValRecord);
  if (static_cast<uint64_t>(fileSize) != expectedSize) {
    if (errOut) *errOut = "Corrupt SRDV0001 file size in: " + path;
    return false;
  }
  recsOut.resize(hdrOut.count);
  if (hdrOut.count > 0U) {
    in.read(reinterpret_cast<char *>(recsOut.data()),
            static_cast<std::streamsize>(recsOut.size() * sizeof(DistillValRecord)));
    if (!in.good()) {
      if (errOut) *errOut = "Truncated SRDV0001 body in: " + path;
      return false;
    }
  }
  return true;
}

inline bool readDecFile(const std::string &path, DistillDecFileHeader &hdrOut,
                        std::vector<DistillDecMeta> &metasOut,
                        std::vector<DistillCandRecord> &candsOut, std::string *errOut = nullptr) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    if (errOut) *errOut = "Cannot open dec file: " + path;
    return false;
  }
  const std::streamoff fileSize = in.tellg();
  if (fileSize < static_cast<std::streamoff>(sizeof(hdrOut))) {
    if (errOut) *errOut = "Truncated SRDD0001 header in: " + path;
    return false;
  }
  in.seekg(0, std::ios::beg);
  in.read(reinterpret_cast<char *>(&hdrOut), sizeof(hdrOut));
  if (!in.good() || std::memcmp(hdrOut.magic, DEC_FILE_MAGIC, 8) != 0 || hdrOut.version != 1U) {
    if (errOut) *errOut = "Invalid SRDD0001 header in: " + path;
    return false;
  }
  const uint64_t expectedSize =
      sizeof(hdrOut) + static_cast<uint64_t>(hdrOut.numDecisions) * sizeof(DistillDecMeta) +
      static_cast<uint64_t>(hdrOut.numCands) * sizeof(DistillCandRecord);
  if (static_cast<uint64_t>(fileSize) != expectedSize) {
    if (errOut) *errOut = "Corrupt SRDD0001 file size in: " + path;
    return false;
  }
  metasOut.resize(hdrOut.numDecisions);
  candsOut.resize(hdrOut.numCands);
  if (hdrOut.numDecisions > 0U) {
    in.read(reinterpret_cast<char *>(metasOut.data()),
            static_cast<std::streamsize>(metasOut.size() * sizeof(DistillDecMeta)));
  }
  if (hdrOut.numCands > 0U) {
    in.read(reinterpret_cast<char *>(candsOut.data()),
            static_cast<std::streamsize>(candsOut.size() * sizeof(DistillCandRecord)));
  }
  if (!in.good()) {
    if (errOut) *errOut = "Truncated SRDD0001 body in: " + path;
    return false;
  }
  return true;
}

inline bool writeValFileAtomic(const std::string &path, const DistillValFileHeader &hdr,
                               const std::vector<DistillValRecord> &recs,
                               std::string *errOut = nullptr) {
  if (recs.size() > std::numeric_limits<uint32_t>::max() || hdr.count != recs.size()) {
    if (errOut) *errOut = "Header count mismatch in writeValFileAtomic";
    return false;
  }
  const std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    if (errOut) *errOut = "Cannot open for write: " + tmp;
    return false;
  }
  out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
  if (!recs.empty()) {
    out.write(reinterpret_cast<const char *>(recs.data()),
              static_cast<std::streamsize>(recs.size() * sizeof(DistillValRecord)));
  }
  out.flush();
  out.close();
  if (out.fail()) {
    std::remove(tmp.c_str());
    if (errOut) *errOut = "Write/close failed: " + tmp;
    return false;
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    if (errOut) *errOut = "Atomic rename failed: " + tmp + " -> " + path;
    return false;
  }
  return true;
}

inline bool writeDecFileAtomic(const std::string &path, const DistillDecFileHeader &hdr,
                               const std::vector<DistillDecMeta> &metas,
                               const std::vector<DistillCandRecord> &cands,
                               std::string *errOut = nullptr) {
  if (metas.size() > std::numeric_limits<uint32_t>::max() ||
      cands.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      hdr.numDecisions != metas.size() || hdr.numCands != cands.size()) {
    if (errOut) *errOut = "Header count mismatch or overflow in writeDecFileAtomic";
    return false;
  }
  const std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    if (errOut) *errOut = "Cannot open for write: " + tmp;
    return false;
  }
  out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
  if (!metas.empty()) {
    out.write(reinterpret_cast<const char *>(metas.data()),
              static_cast<std::streamsize>(metas.size() * sizeof(DistillDecMeta)));
  }
  if (!cands.empty()) {
    out.write(reinterpret_cast<const char *>(cands.data()),
              static_cast<std::streamsize>(cands.size() * sizeof(DistillCandRecord)));
  }
  out.flush();
  out.close();
  if (out.fail()) {
    std::remove(tmp.c_str());
    if (errOut) *errOut = "Write/close failed: " + tmp;
    return false;
  }
  if (std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::remove(tmp.c_str());
    if (errOut) *errOut = "Atomic rename failed: " + tmp + " -> " + path;
    return false;
  }
  return true;
}

class ExclusionSet {
public:
  // Skips the all-zero empty board so normal game starts / Tetris perfect-clears are never
  // rejected as leaked test positions.
  void insert(const uint16_t rows[das::BOARD_ROWS]) {
    if (isAllZeroBoard(rows)) return;
    set_.insert(RowsOnlyKey::fromRows(rows));
  }

  bool contains(const uint16_t rows[das::BOARD_ROWS]) const {
    return set_.find(RowsOnlyKey::fromRows(rows)) != set_.end();
  }

  size_t size() const noexcept { return set_.size(); }

  void addCanonicalOodProbes() {
    const auto probes = buildOodProbes();
    for (const auto &p : probes) {
      insert(p.rows);
    }
  }

  bool addDigFile(const std::string &path, std::string *errOut = nullptr) {
    das::DigDatasetHeaderV2 hdr{};
    std::vector<das::DigState20> states;
    if (!das::loadDigDataset(path, hdr, states, errOut)) {
      return false;
    }
    for (const auto &st : states) {
      insert(st.rows);
    }
    return true;
  }

  bool addBenchmarkJsonl(const std::string &path, std::string *errOut = nullptr) {
    std::ifstream in(path);
    if (!in.is_open()) {
      if (errOut) *errOut = "Cannot open benchmark jsonl: " + path;
      return false;
    }
    std::string line;
    while (std::getline(in, line)) {
      const size_t keyPos = line.find("\"board\"");
      if (keyPos == std::string::npos) continue;
      size_t colon = line.find(':', keyPos + 7);
      if (colon == std::string::npos) continue;
      size_t q1 = line.find('"', colon + 1);
      if (q1 == std::string::npos) continue;
      size_t q2 = line.find('"', q1 + 1);
      if (q2 == std::string::npos) continue;
      uint16_t rows[das::BOARD_ROWS];
      if (!decodeBenchmarkBoardString(std::string_view(line).substr(q1 + 1, q2 - q1 - 1), rows)) {
        if (errOut) *errOut = "Malformed board string in " + path;
        return false;
      }
      insert(rows);
    }
    if (in.bad()) {
      if (errOut) *errOut = "Stream read error in " + path;
      return false;
    }
    return true;
  }

  bool addDistillValFile(const std::string &path, std::string *errOut = nullptr) {
    DistillValFileHeader hdr{};
    std::vector<DistillValRecord> recs;
    if (!readValFile(path, hdr, recs, errOut)) return false;
    for (const auto &r : recs) insert(r.rows);
    return true;
  }

  bool addDistillDecFile(const std::string &path, std::string *errOut = nullptr) {
    DistillDecFileHeader hdr{};
    std::vector<DistillDecMeta> metas;
    std::vector<DistillCandRecord> cands;
    if (!readDecFile(path, hdr, metas, cands, errOut)) return false;
    for (const auto &c : cands) insert(c.rows);
    return true;
  }

  // Loads every `val_*_val.bin` and `dec_*_val.bin` found in `dir` into the exclusion set.
  // When `requireAllSixAnchors` is true, fails unless all 6 canonical Phase 1 val files exist.
  bool addAllValFilesInDir(const std::string &dir, std::string *errOut = nullptr,
                           bool requireAllSixAnchors = false, int *outFilesLoaded = nullptr) {
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec)) {
      if (requireAllSixAnchors) {
        if (errOut) *errOut = "Val directory does not exist: " + dir;
        return false;
      }
      if (outFilesLoaded) *outFilesLoaded = 0;
      return true;
    }
    if (requireAllSixAnchors) {
      static constexpr const char *kExpected[6] = {
          "val_a6_val.bin",  "dec_a6_val.bin",  "val_a10_val.bin",
          "dec_a10_val.bin", "val_a14_val.bin", "dec_a14_val.bin",
      };
      for (const char *f : kExpected) {
        const auto p = std::filesystem::path(dir) / f;
        if (!std::filesystem::is_regular_file(p, ec)) {
          if (errOut) {
            *errOut = "Missing required val file for leak-free train harvest: " + p.string() +
                      " (run --split=val on all 3 anchors first, or pass --allow-partial-val)";
          }
          return false;
        }
      }
    }
    int loaded = 0;
    for (const auto &entry : std::filesystem::directory_iterator(dir, ec)) {
      if (ec) {
        if (errOut) *errOut = "Directory scan failed in " + dir + ": " + ec.message();
        return false;
      }
      if (!entry.is_regular_file()) continue;
      const std::string fname = entry.path().filename().string();
      if (fname.size() < 8 || fname.rfind("_val.bin") != fname.size() - 8) continue;
      if (fname.rfind("val_", 0) == 0) {
        if (!addDistillValFile(entry.path().string(), errOut)) return false;
        loaded++;
      } else if (fname.rfind("dec_", 0) == 0) {
        if (!addDistillDecFile(entry.path().string(), errOut)) return false;
        loaded++;
      }
    }
    if (outFilesLoaded) *outFilesLoaded = loaded;
    return true;
  }

  bool loadRepoDefaultExclusions(const std::string &repoRoot = ".", std::string *errOut = nullptr) {
    addCanonicalOodProbes();
    const std::string prefix = (repoRoot.empty() || repoRoot == ".") ? "" : (repoRoot + "/");
    static constexpr const char *kDigFiles[] = {
        "experimental/das_tablebase/data/l18/dec3_18stat_nb_dig_suite_500.dig.bin",
        "experimental/das_tablebase/data/l18/oracle_stick_l18.dig.bin",
        "experimental/das_tablebase/data/l18_nnb/dec10_18stat_nnb_g955_5m_dig_suite_500.dig.bin",
        "experimental/das_tablebase/data/l18_nnb/dec10_18stat_nnb_g965_5m_dig_suite_500.dig.bin",
        "experimental/das_tablebase/data/l18_nnb/dec10_18stat_nnb_g975_5m_dig_suite_500.dig.bin",
        "experimental/das_tablebase/data/l18_nnb/dec10_18stat_nnb_g985_5m_dig_suite_500.dig.bin",
        "experimental/das_tablebase/data/l18_nnb/dec10_dig_fresh500_g975.dig.bin",
        "experimental/das_tablebase/data/l18_nnb/dec10_oracle_stick_l18_g955.dig.bin",
        "experimental/das_tablebase/data/l19/dig_suite_l19_500.dig.bin",
        "experimental/das_tablebase/data/l19_nnb/dec1_19stat_nnb_dig_suite_500.dig.bin",
        "experimental/das_tablebase/data/l19_nnb/oracle_stick.dig.bin",
        "experimental/das_tablebase/data/l19_30hz/pl975_5m_dig500.dig.bin",
        "experimental/das_tablebase/data/l19_30hz/pl990_5m_dig500.dig.bin",
    };
    for (const char *f : kDigFiles) {
      if (!addDigFile(prefix + f, errOut)) return false;
    }
    static constexpr const char *kJsonlFiles[] = {
        "src/benchmark/data/benchmark_positions.jsonl",
        "src/benchmark/data/hard_benchmark_positions.jsonl",
        "src/benchmark/data/oracle_positions.jsonl",
        "src/benchmark/data/hard_oracle_positions.jsonl",
        "src/benchmark/data/position_log.jsonl",
    };
    for (const char *f : kJsonlFiles) {
      if (!addBenchmarkJsonl(prefix + f, errOut)) return false;
    }
    return true;
  }

private:
  RowsOnlySet set_;
};

// Generates diverse, valid, probe-disjoint synthetic tall/spire/wreck boards for CRN physics
// grounding. Guaranteed no full rows and guaranteed disjoint from `excl` when provided.
inline bool sampleSyntheticTallBoard(das::Rng &rng, int max5TapHeight,
                                     const ExclusionSet *excl,
                                     uint16_t outRows[das::BOARD_ROWS]) noexcept {
  for (int attempt = 0; attempt < 32; ++attempt) {
    std::fill(outRows, outRows + das::BOARD_ROWS, uint16_t{0});
    const int family = rng.nextInt(4);
    if (family == 0) {
      // Uneven clean high slab spanning ~[max5 - 1, 19] (explicitly disjoint from OOD slabs)
      const int minBase = std::max(7, max5TapHeight);
      const int baseH = minBase + rng.nextInt(std::max(1, 18 - minBase + 1));
      int h[10] = {};
      for (int c = 0; c < 9; ++c) {
        const int delta = rng.nextInt(5) - 2; // [-2, +2]
        h[c] = std::clamp(baseH + delta, 1, 19);
      }
      // 30% chance col 9 is partially filled (covered well crisis)
      h[9] = (rng.nextInt(10) < 3) ? rng.nextInt(std::min(baseH, 16) + 1) : 0;
      for (int c = 0; c < 10; ++c) {
        const uint16_t bit = static_cast<uint16_t>(1U << (9 - c));
        for (int r = das::BOARD_ROWS - h[c]; r < das::BOARD_ROWS; ++r) {
          outRows[r] |= bit;
        }
      }
    } else if (family == 1) {
      // Tall multi-hole wreck (height [max5, 19], 2..9 holes across random cols/rows)
      const int minH = std::max(7, max5TapHeight);
      const int baseH = minH + rng.nextInt(std::max(1, 19 - minH + 1));
      int h[10] = {};
      for (int c = 0; c < 9; ++c) {
        h[c] = std::clamp(baseH + rng.nextInt(5) - 2, 2, 19);
      }
      h[9] = (rng.nextInt(2) == 0) ? 0 : rng.nextInt(std::min(baseH, 14) + 1);
      for (int c = 0; c < 10; ++c) {
        const uint16_t bit = static_cast<uint16_t>(1U << (9 - c));
        for (int r = das::BOARD_ROWS - h[c]; r < das::BOARD_ROWS; ++r) {
          outRows[r] |= bit;
        }
      }
      const int numHoles = 2 + rng.nextInt(8);
      for (int k = 0; k < numHoles; ++k) {
        const int c = rng.nextInt(9);
        if (h[c] >= 2) {
          const int r = das::BOARD_ROWS - 1 - rng.nextInt(h[c] - 1);
          outRows[r] &= static_cast<uint16_t>(~(1U << (9 - c)));
        }
      }
    } else if (family == 2) {
      // Randomized spire / pyramid (width 2..5, peak [max5 + 3, 19], randomized base)
      const int width = 2 + rng.nextInt(4);
      const int startCol = rng.nextInt(10 - width);
      const int minPeak = std::clamp(max5TapHeight + 3, 10, 18);
      const int peakH = minPeak + rng.nextInt(std::max(1, 19 - minPeak + 1));
      const int baseH = rng.nextInt(std::min(peakH - 3, 8) + 1);
      for (int c = 0; c < 9; ++c) {
        int hc = baseH + rng.nextInt(3);
        if (c >= startCol && c < startCol + width) {
          hc = std::clamp(peakH - rng.nextInt(2), 1, 19);
        }
        hc = std::clamp(hc, 0, 19);
        const uint16_t bit = static_cast<uint16_t>(1U << (9 - c));
        for (int r = das::BOARD_ROWS - hc; r < das::BOARD_ROWS; ++r) {
          outRows[r] |= bit;
        }
      }
      const int nh = rng.nextInt(4);
      for (int k = 0; k < nh; ++k) {
        const int c = startCol + rng.nextInt(width);
        const int r = das::BOARD_ROWS - 1 - rng.nextInt(std::max(1, peakH - 2));
        outRows[r] &= static_cast<uint16_t>(~(1U << (9 - c)));
      }
    } else {
      // Near-topout spawn-clutter board (height 14..19 with dense middle columns 2..7)
      const int baseH = 12 + rng.nextInt(7);
      for (int c = 0; c < 10; ++c) {
        int hc = (c == 9 && rng.nextInt(3) != 0) ? 0 : std::clamp(baseH + rng.nextInt(5) - 2, 0, 19);
        if (c >= 3 && c <= 6 && rng.nextInt(2) == 0) {
          hc = std::clamp(15 + rng.nextInt(5), 1, 19);
        }
        const uint16_t bit = static_cast<uint16_t>(1U << (9 - c));
        for (int r = das::BOARD_ROWS - hc; r < das::BOARD_ROWS; ++r) {
          outRows[r] |= bit;
        }
      }
      const int nh = 1 + rng.nextInt(6);
      for (int k = 0; k < nh; ++k) {
        const int c = rng.nextInt(9);
        const int r = das::BOARD_ROWS - 1 - rng.nextInt(10);
        outRows[r] &= static_cast<uint16_t>(~(1U << (9 - c)));
      }
    }

    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      if ((outRows[r] & 0x3FFU) == 0x3FFU) {
        const int clearCol = (rng.nextInt(3) != 0) ? 9 : rng.nextInt(10);
        outRows[r] &= static_cast<uint16_t>(~(1U << (9 - clearCol)));
      }
    }

    if (!isValidBoardRows(outRows)) continue;
    if (isAllZeroBoard(outRows)) continue;
    if (excl != nullptr && excl->contains(outRows)) continue;
    return true;
  }
  return false;
}

inline double computePearson(const std::vector<double> &xs, const std::vector<double> &ys) {
  const size_t n = xs.size();
  if (n < 2 || ys.size() != n) return 0.0;
  double mx = 0.0, my = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(xs[i]) || !std::isfinite(ys[i])) return 0.0;
    mx += xs[i];
    my += ys[i];
  }
  mx /= static_cast<double>(n);
  my /= static_cast<double>(n);
  double num = 0.0, vx = 0.0, vy = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double dx = xs[i] - mx;
    const double dy = ys[i] - my;
    num += dx * dy;
    vx += dx * dx;
    vy += dy * dy;
  }
  const double den = std::sqrt(vx * vy);
  return (den > 1e-12) ? (num / den) : 0.0;
}

inline std::vector<double> averageRanks(const std::vector<double> &vals) {
  const size_t n = vals.size();
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    const double va = std::isnan(vals[a]) ? -std::numeric_limits<double>::infinity() : vals[a];
    const double vb = std::isnan(vals[b]) ? -std::numeric_limits<double>::infinity() : vals[b];
    return va < vb;
  });
  std::vector<double> ranks(n, 0.0);
  size_t i = 0;
  while (i < n) {
    size_t j = i + 1;
    while (j < n && vals[order[j]] == vals[order[i]]) {
      ++j;
    }
    const double avg = 0.5 * static_cast<double>(i + j - 1);
    for (size_t k = i; k < j; ++k) {
      ranks[order[k]] = avg;
    }
    i = j;
  }
  return ranks;
}

inline double computeSpearman(const std::vector<double> &xs, const std::vector<double> &ys) {
  if (xs.size() < 2 || ys.size() != xs.size()) return 0.0;
  for (size_t i = 0; i < xs.size(); ++i) {
    if (!std::isfinite(xs[i]) || !std::isfinite(ys[i])) return 0.0;
  }
  return computePearson(averageRanks(xs), averageRanks(ys));
}

} // namespace distill

#endif // CPP_DISTILL_COMMON_HPP
