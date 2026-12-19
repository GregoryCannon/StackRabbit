// Extracts strictly clean (holes <= maxHoles, default 0) NNB tablebase boards and all 7 piece
// values from an SRTBN002 tablebase into a compact flat SRCTB001 binary file for fast direct
// multi-task training in train_eval.py, excluding ALL boards (both decision roots and child
// after-boards) appearing in validation SRDIGT02 files and canonical OOD probes.

#include "experimental/das_tablebase/core_20row.hpp"
#include "experimental/das_tablebase/out_of_tb_teacher_20row.hpp"
#include "experimental/das_tablebase/tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

struct CleanTbHeaderV1 {
  char magic[8]; // "SRCTB001"
  uint64_t numBoards;
  uint32_t level;
  uint32_t maxHoles;
};
static_assert(sizeof(CleanTbHeaderV1) == 24, "CleanTbHeaderV1 must be 24 bytes");

struct CleanTbBoardRec {
  uint16_t rows[das::BOARD_ROWS];
  float vals[das::NUM_PIECES];
  uint8_t maxH;
  uint8_t numHoles;
  uint16_t reserved;
};
static_assert(sizeof(CleanTbBoardRec) == 72, "CleanTbBoardRec must be 72 bytes");

struct RowsOnlyKey {
  std::array<uint16_t, das::BOARD_ROWS> rows;
  bool operator==(const RowsOnlyKey &o) const noexcept { return rows == o.rows; }
};

struct RowsOnlyKeyHash {
  size_t operator()(const RowsOnlyKey &k) const noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int r = 0; r < das::BOARD_ROWS; r += 2) {
      const uint64_t w = (static_cast<uint64_t>(k.rows[static_cast<size_t>(r)]) << 16U)
                         | static_cast<uint64_t>(k.rows[static_cast<size_t>(r + 1)]);
      h ^= w;
      h *= 0x100000001B3ULL;
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    return static_cast<size_t>(h);
  }
};

uint8_t boardMaxHeight(const uint16_t rows[das::BOARD_ROWS]) noexcept {
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    if ((rows[r] & das::FULL_ROW_MASK) != 0U) {
      return static_cast<uint8_t>(das::BOARD_ROWS - r);
    }
  }
  return 0U;
}

void addCanonicalOodProbes(std::unordered_set<RowsOnlyKey, RowsOnlyKeyHash> &seen) {
  auto addCleanWell = [&](int h, int wellCol) {
    RowsOnlyKey k{};
    k.rows.fill(0U);
    const uint16_t mask = static_cast<uint16_t>(das::FULL_ROW_MASK & ~(1U << (9 - wellCol)));
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      k.rows[static_cast<size_t>(r)] = mask;
    }
    seen.insert(k);
  };
  for (int h : {4, 8, 10, 12, 14, 16, 18}) {
    addCleanWell(h, 9);
    addCleanWell(h, 0);
  }
  for (int h : {10, 12, 14, 16}) {
    RowsOnlyKey k{};
    k.rows.fill(0U);
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      k.rows[static_cast<size_t>(r)] = 0x3FEU;
    }
    for (int j = 0; j < 3 && j < h - 1; ++j) {
      const int r = das::BOARD_ROWS - 1 - j;
      const int c = (j * 3) % 8;
      k.rows[static_cast<size_t>(r)] &= static_cast<uint16_t>(~(1U << (9 - c)));
    }
    seen.insert(k);
  }
  {
    RowsOnlyKey k{};
    k.rows.fill(0U);
    for (int r = 2; r < das::BOARD_ROWS; ++r) {
      k.rows[static_cast<size_t>(r)] = 0x070U;
    }
    seen.insert(k);
  }
}

bool loadExcludeSrdigt02(const std::string &csvPaths,
                         std::unordered_set<RowsOnlyKey, RowsOnlyKeyHash> &excluded) {
  if (csvPaths.empty()) {
    return true;
  }
  size_t pos = 0;
  while (pos < csvPaths.size()) {
    size_t comma = csvPaths.find(',', pos);
    std::string p =
        (comma == std::string::npos) ? csvPaths.substr(pos) : csvPaths.substr(pos, comma - pos);
    pos = (comma == std::string::npos) ? csvPaths.size() : comma + 1;
    if (p.empty()) {
      continue;
    }
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
      std::fprintf(stderr, "Cannot open exclude file: %s\n", p.c_str());
      return false;
    }
    das::OutOfTbTeacherHeaderV2 hdr{};
    ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "SRDIGT02", 8) != 0) {
      std::fprintf(stderr, "Invalid SRDIGT02 exclude file: %s\n", p.c_str());
      return false;
    }
    std::vector<das::OutOfTbTeacherDecisionRec> decs(hdr.numDecisions);
    ifs.read(reinterpret_cast<char *>(decs.data()),
             static_cast<std::streamsize>(decs.size() * sizeof(das::OutOfTbTeacherDecisionRec)));
    if (!ifs) {
      std::fprintf(stderr, "Short read reading decisions from %s\n", p.c_str());
      return false;
    }
    for (const auto &d : decs) {
      RowsOnlyKey rk{};
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        rk.rows[static_cast<size_t>(r)] = static_cast<uint16_t>(d.rows[r] & das::FULL_ROW_MASK);
      }
      excluded.insert(rk);
    }
    std::vector<das::OutOfTbTeacherMoveRec> mvs(hdr.totalMoves);
    ifs.read(reinterpret_cast<char *>(mvs.data()),
             static_cast<std::streamsize>(mvs.size() * sizeof(das::OutOfTbTeacherMoveRec)));
    if (!ifs) {
      std::fprintf(stderr, "Short read reading moves from %s\n", p.c_str());
      return false;
    }
    for (const auto &m : mvs) {
      RowsOnlyKey mk{};
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        mk.rows[static_cast<size_t>(r)] =
            static_cast<uint16_t>(m.afterRows[r] & das::FULL_ROW_MASK);
      }
      excluded.insert(mk);
    }
    std::fprintf(stderr, "  excluded %s (decs=%llu mvs=%llu -> set=%zu)\n", p.c_str(),
                 static_cast<unsigned long long>(hdr.numDecisions),
                 static_cast<unsigned long long>(hdr.totalMoves), excluded.size());
  }
  return true;
}

bool parseIntStrict(std::string_view s, int &out) {
  if (s.empty()) {
    return false;
  }
  std::string tmp(s);
  char *end = nullptr;
  errno = 0;
  const long long v = std::strtoll(tmp.c_str(), &end, 10);
  if (errno != 0
      || end != tmp.c_str() + tmp.size()
      || v < 0
      || v > std::numeric_limits<int>::max()) {
    return false;
  }
  out = static_cast<int>(v);
  return true;
}

} // namespace

int main(int argc, char **argv) {
  std::string tbPath;
  std::string outPath;
  std::string excludeCsv;
  int maxHoles = 0;

  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    auto getVal = [&](std::string_view pfx) -> std::string_view { return arg.substr(pfx.size()); };
    if (arg.rfind("--tb=", 0) == 0) {
      tbPath = std::string(getVal("--tb="));
    } else if (arg.rfind("--out=", 0) == 0) {
      outPath = std::string(getVal("--out="));
    } else if (arg.rfind("--exclude-srdigt=", 0) == 0) {
      excludeCsv = std::string(getVal("--exclude-srdigt="));
    } else if (arg.rfind("--max-holes=", 0) == 0) {
      if (!parseIntStrict(getVal("--max-holes="), maxHoles) || maxHoles > 9) {
        std::fprintf(stderr, "Invalid --max-holes (must be 0..9)\n");
        return 1;
      }
    } else {
      std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
      return 1;
    }
  }
  if (tbPath.empty() || outPath.empty()) {
    std::fprintf(stderr,
                 "Required: --tb=<path> --out=<path> [--exclude-srdigt=a,b] [--max-holes=0]\n");
    return 1;
  }

  std::unordered_set<RowsOnlyKey, RowsOnlyKeyHash> excluded;
  excluded.reserve(262144);
  addCanonicalOodProbes(excluded);
  if (!loadExcludeSrdigt02(excludeCsv, excluded)) {
    return 1;
  }

  das::MappedNnbTablebase mtb;
  std::string err;
  if (!mtb.open(tbPath, &err, false)) {
    std::fprintf(stderr, "Failed opening TB: %s\n", err.c_str());
    return 1;
  }
  mtb.adviseSequential();
  const uint64_t n = mtb.size();
  const uint32_t level = static_cast<uint32_t>(mtb.level());

  std::vector<CleanTbBoardRec> recs;
  recs.reserve(static_cast<size_t>(std::min<uint64_t>(n, 2000000ULL)));
  std::array<uint64_t, 21> heightHist{};
  uint64_t skippedHoles = 0;
  uint64_t skippedExcluded = 0;
  uint64_t skippedInvalid = 0;

  for (uint64_t i = 0; i < n; ++i) {
    const das::BoardKey k = mtb.keyAt(i);
    const int nh = das::boardKeyNumHoles(k);
    if (nh > maxHoles) {
      ++skippedHoles;
      continue;
    }
    if (!mtb.recordValuesValidAt(i)) {
      ++skippedInvalid;
      continue;
    }
    CleanTbBoardRec rec{};
    das::decodeBoardKey(k, rec.rows);
    RowsOnlyKey rk{};
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      rec.rows[r] = static_cast<uint16_t>(rec.rows[r] & das::FULL_ROW_MASK);
      rk.rows[static_cast<size_t>(r)] = rec.rows[r];
    }
    if (excluded.find(rk) != excluded.end()) {
      ++skippedExcluded;
      continue;
    }
    mtb.copyPieceValuesAt(i, rec.vals);
    bool finiteOk = true;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      if (!std::isfinite(rec.vals[p]) || rec.vals[p] < 0.0f) {
        finiteOk = false;
        break;
      }
    }
    if (!finiteOk) {
      ++skippedInvalid;
      continue;
    }
    rec.maxH = boardMaxHeight(rec.rows);
    rec.numHoles = static_cast<uint8_t>(nh);
    rec.reserved = 0U;
    if (rec.maxH <= 20U) {
      ++heightHist[rec.maxH];
    }
    recs.push_back(rec);
  }
  mtb.close();

  const std::string pidTag =
#ifndef _WIN32
      std::to_string(static_cast<long long>(::getpid()));
#else
      "tmp";
#endif
  const std::string tmpPath = outPath + ".tmp." + pidTag;
  {
    std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      std::fprintf(stderr, "Cannot open output %s\n", tmpPath.c_str());
      return 1;
    }
    CleanTbHeaderV1 hdr{};
    std::memcpy(hdr.magic, "SRCTB001", 8);
    hdr.numBoards = static_cast<uint64_t>(recs.size());
    hdr.level = level;
    hdr.maxHoles = static_cast<uint32_t>(maxHoles);
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    if (!recs.empty()) {
      ofs.write(reinterpret_cast<const char *>(recs.data()),
                static_cast<std::streamsize>(recs.size() * sizeof(CleanTbBoardRec)));
    }
    ofs.flush();
    ofs.close();
    if (ofs.fail()) {
      std::fprintf(stderr, "Write failed on %s\n", tmpPath.c_str());
      return 1;
    }
  }
  if (std::rename(tmpPath.c_str(), outPath.c_str()) != 0) {
    std::fprintf(stderr, "Rename failed %s -> %s\n", tmpPath.c_str(), outPath.c_str());
    return 1;
  }

  std::printf("Wrote %s | kept=%zu / %llu (maxHoles=%d, skippedHoles=%llu, excludedVal=%llu, "
              "invalid=%llu)\n",
              outPath.c_str(), recs.size(), static_cast<unsigned long long>(n), maxHoles,
              static_cast<unsigned long long>(skippedHoles),
              static_cast<unsigned long long>(skippedExcluded),
              static_cast<unsigned long long>(skippedInvalid));
  std::printf("Height histogram:");
  for (int h = 0; h <= 20; ++h) {
    if (heightHist[static_cast<size_t>(h)] > 0) {
      std::printf(" H%d=%llu", h,
                  static_cast<unsigned long long>(heightHist[static_cast<size_t>(h)]));
    }
  }
  std::printf("\n");
  return 0;
}
