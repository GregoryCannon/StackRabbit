#ifndef DAS_TABLEBASE_NNB_DIG_SUITE_20ROW_HPP
#define DAS_TABLEBASE_NNB_DIG_SUITE_20ROW_HPP

// Binary format (SRDIG001) and deterministic evaluation helpers for isolated 20-row No-Next-Box
// "dig" crisis benchmark suites. Stores raw 20-row boards (supporting arbitrary >=10-hole states
// outside K16-Opt2c) harvested from triple-miss crisis turns.

#include "../core_20row.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace das::nnb {

inline constexpr char DIG_SUITE_MAGIC[8] = {'S', 'R', 'D', 'I', 'G', '0', '0', '1'};
inline constexpr uint32_t DIG_SUITE_VERSION = 1U;
inline constexpr uint64_t DIG_SUITE_MAX_STATES = 1000000ULL;

struct DigSuiteHeader {
  char magic[8];
  uint32_t version;
  uint32_t count;
  uint32_t level;
  uint32_t rngMode;      // das::RngMode
  uint32_t discountMode; // das::DiscountMode
  uint32_t reserved0;
  double gamma;
  uint64_t harvestSeed;
};
static_assert(sizeof(DigSuiteHeader) == 48, "DigSuiteHeader must be 48 bytes");

struct DigState20 {
  uint16_t rows[BOARD_ROWS]; // Raw 10-bit row bitmasks (supports >=10 holes)
  int8_t curPiece;           // 0..6
  int8_t prevPiece;          // 0..6, or -1 if opening piece
  uint8_t maxHeight;         // 0..20
  uint8_t numHoles;          // 0..200
  uint32_t sourceGame;       // Originating game index during harvest
};
static_assert(sizeof(DigState20) == 48, "DigState20 must be 48 bytes");

inline DigSuiteHeader makeDigSuiteHeader(uint32_t count, int level, RngMode rngMode,
                                         DiscountMode discountMode, double gamma,
                                         uint64_t harvestSeed) noexcept {
  DigSuiteHeader hdr{};
  std::memcpy(hdr.magic, DIG_SUITE_MAGIC, sizeof(DIG_SUITE_MAGIC));
  hdr.version = DIG_SUITE_VERSION;
  hdr.count = count;
  hdr.level = static_cast<uint32_t>(level);
  hdr.rngMode = static_cast<uint32_t>(rngMode);
  hdr.discountMode = static_cast<uint32_t>(discountMode);
  hdr.reserved0 = 0U;
  hdr.gamma = gamma;
  hdr.harvestSeed = harvestSeed;
  return hdr;
}

inline bool validateDigSuiteHeader(const DigSuiteHeader &hdr, uint64_t fileBytes,
                                   std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (std::memcmp(hdr.magic, DIG_SUITE_MAGIC, sizeof(DIG_SUITE_MAGIC)) != 0) {
    return fail("Invalid SRDIG001 magic");
  }
  if (hdr.version != DIG_SUITE_VERSION) {
    return fail("Unsupported SRDIG001 version "
                + std::to_string(hdr.version)
                + " (expected "
                + std::to_string(DIG_SUITE_VERSION)
                + ")");
  }
  if (hdr.count == 0U || static_cast<uint64_t>(hdr.count) > DIG_SUITE_MAX_STATES) {
    return fail("Invalid SRDIG001 state count "
                + std::to_string(hdr.count)
                + " (expected 1.."
                + std::to_string(DIG_SUITE_MAX_STATES)
                + ")");
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    return fail(
        "Invalid SRDIG001 level " + std::to_string(hdr.level) + " (expected 18, 19, or 29)");
  }
  if (hdr.rngMode != static_cast<uint32_t>(RngMode::Uniform)
      && hdr.rngMode != static_cast<uint32_t>(RngMode::Nes)) {
    return fail("Invalid SRDIG001 rngMode " + std::to_string(hdr.rngMode));
  }
  if (hdr.discountMode != static_cast<uint32_t>(DiscountMode::PerPiece)
      && hdr.discountMode != static_cast<uint32_t>(DiscountMode::PerLine)) {
    return fail("Invalid SRDIG001 discountMode " + std::to_string(hdr.discountMode));
  }
  if (hdr.reserved0 != 0U) {
    return fail("Non-zero SRDIG001 reserved0 (" + std::to_string(hdr.reserved0) + ")");
  }
  if (!(hdr.gamma > 0.0 && hdr.gamma <= 1.0)) {
    return fail("Invalid SRDIG001 gamma " + std::to_string(hdr.gamma) + " (expected in (0, 1])");
  }
  const uint64_t expectedBytes =
      sizeof(DigSuiteHeader) + static_cast<uint64_t>(hdr.count) * sizeof(DigState20);
  if (fileBytes != expectedBytes) {
    return fail("SRDIG001 file size mismatch (got "
                + std::to_string(fileBytes)
                + " bytes, expected "
                + std::to_string(expectedBytes)
                + ")");
  }
  return true;
}

inline bool validateDigState20(const DigState20 &s, size_t idx, std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (s.curPiece < 0 || s.curPiece >= NUM_PIECES || s.prevPiece < -1 || s.prevPiece >= NUM_PIECES) {
    return fail("Invalid piece index in SRDIG001 record "
                + std::to_string(idx)
                + " (cur="
                + std::to_string(static_cast<int>(s.curPiece))
                + ", prev="
                + std::to_string(static_cast<int>(s.prevPiece))
                + ")");
  }
  for (int r = 0; r < BOARD_ROWS; ++r) {
    if ((s.rows[r] & ~FULL_ROW_MASK) != 0U) {
      return fail("Invalid out-of-range row bits in SRDIG001 record "
                  + std::to_string(idx)
                  + " row "
                  + std::to_string(r));
    }
    if (s.rows[r] == FULL_ROW_MASK) {
      return fail("Invalid uncleared full row (0x3FF) in SRDIG001 record "
                  + std::to_string(idx)
                  + " row "
                  + std::to_string(r));
    }
  }
  return true;
}

inline bool writeDigSuite(const std::string &path, const DigSuiteHeader &hdr,
                          const std::vector<DigState20> &states, std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (states.size() != static_cast<size_t>(hdr.count)) {
    return fail("DigSuiteHeader count ("
                + std::to_string(hdr.count)
                + ") does not match states.size() ("
                + std::to_string(states.size())
                + ")");
  }
  const uint64_t expectedBytes =
      sizeof(DigSuiteHeader) + static_cast<uint64_t>(hdr.count) * sizeof(DigState20);
  if (!validateDigSuiteHeader(hdr, expectedBytes, errOut)) {
    return false;
  }
  for (size_t i = 0; i < states.size(); ++i) {
    if (!validateDigState20(states[i], i, errOut)) {
      return false;
    }
  }

  std::error_code ec;
  const std::filesystem::path dst(path);
  if (dst.has_parent_path()) {
    std::filesystem::create_directories(dst.parent_path(), ec);
    if (ec) {
      return fail("Failed to create parent directory: " + ec.message());
    }
  }
  std::string tmpPath = path + ".tmp";
#ifndef _WIN32
  tmpPath += "." + std::to_string(static_cast<unsigned long>(::getpid()));
#endif
  {
    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    if (!out) {
      return fail("Failed to open temp file for writing: " + tmpPath);
    }
    out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    if (!states.empty()) {
      out.write(reinterpret_cast<const char *>(states.data()),
                static_cast<std::streamsize>(states.size() * sizeof(DigState20)));
    }
    out.flush();
    if (!out.good()) {
      out.close();
      std::error_code rmEc;
      std::filesystem::remove(tmpPath, rmEc);
      return fail("Write error while saving SRDIG001: " + path);
    }
  }
  std::filesystem::rename(tmpPath, dst, ec);
  if (ec) {
    std::error_code rmEc;
    std::filesystem::remove(tmpPath, rmEc);
    return fail("Atomic rename failed for SRDIG001 (" + path + "): " + ec.message());
  }
  return true;
}

inline bool loadDigSuite(const std::string &path, DigSuiteHeader &hdrOut,
                         std::vector<DigState20> &statesOut, std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  std::error_code ec;
  const uint64_t fileBytes = std::filesystem::file_size(path, ec);
  if (ec || fileBytes < sizeof(DigSuiteHeader)) {
    return fail("Cannot read SRDIG001 file or truncated header: " + path);
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return fail("Failed to open SRDIG001 file: " + path);
  }
  DigSuiteHeader hdr{};
  in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
  if (!in.good()) {
    return fail("Failed to read SRDIG001 header: " + path);
  }
  std::string hdrErr;
  if (!validateDigSuiteHeader(hdr, fileBytes, &hdrErr)) {
    return fail(hdrErr + " (" + path + ")");
  }
  std::vector<DigState20> states(static_cast<size_t>(hdr.count));
  in.read(reinterpret_cast<char *>(states.data()),
          static_cast<std::streamsize>(states.size() * sizeof(DigState20)));
  if (!in.good()) {
    return fail("Failed to read SRDIG001 states payload: " + path);
  }
  for (size_t i = 0; i < states.size(); ++i) {
    std::string recErr;
    if (!validateDigState20(states[i], i, &recErr)) {
      return fail(recErr + " (" + path + ")");
    }
  }
  hdrOut = hdr;
  statesOut = std::move(states);
  return true;
}

inline uint8_t countBoardHoles20(const uint16_t rows[BOARD_ROWS]) noexcept {
  uint16_t occupiedAbove = 0U;
  int holes = 0;
  for (int r = 0; r < BOARD_ROWS; ++r) {
    const uint16_t row = rows[r] & FULL_ROW_MASK;
    const uint16_t coveredEmpty = occupiedAbove & static_cast<uint16_t>(~row) & FULL_ROW_MASK;
    holes += __builtin_popcount(static_cast<unsigned int>(coveredEmpty));
    occupiedAbove |= row;
  }
  return static_cast<uint8_t>(holes);
}

inline uint8_t boardMaxHeight20(const uint16_t rows[BOARD_ROWS]) noexcept {
  for (int r = 0; r < BOARD_ROWS; ++r) {
    if ((rows[r] & FULL_ROW_MASK) != 0U) {
      return static_cast<uint8_t>(BOARD_ROWS - r);
    }
  }
  return 0U;
}

// Objective non-instant-death filter: current piece has >= 2 legal moves AND at least one legal
// placement leaves a board where at least one of the 7 next pieces has a legal move.
inline bool isPlayableDigState20(const Board20 &board, int curPiece, int gravity) noexcept {
  PlacementList pl;
  findPlacements10Hz(board, curPiece, gravity, pl);
  if (pl.count < 2) {
    return false;
  }
  uint16_t afterRows[BOARD_ROWS];
  for (int i = 0; i < pl.count; ++i) {
    applyPlacement20(board, curPiece, pl.data[i].rot, pl.data[i].x, pl.data[i].y, afterRows);
    if (((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U) {
      return true;
    }
    const Board20 nextBoard = Board20::fromRows(afterRows);
    for (int np = 0; np < NUM_PIECES; ++np) {
      if (hasAnyLegalMove10Hz(nextBoard, np, gravity)) {
        return true;
      }
    }
  }
  return false;
}

} // namespace das::nnb

#endif // DAS_TABLEBASE_NNB_DIG_SUITE_20ROW_HPP
