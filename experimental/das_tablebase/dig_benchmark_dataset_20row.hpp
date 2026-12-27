#ifndef DAS_TABLEBASE_DIG_BENCHMARK_DATASET_20ROW_HPP
#define DAS_TABLEBASE_DIG_BENCHMARK_DATASET_20ROW_HPP

// Unified binary format (SRDIG002, with transparent read compatibility for legacy SRDIG001) and
// shared crisis helpers for isolated 20-row "dig" crisis benchmark datasets covering stationary
// 0-frame Next-Box (SRTBV003, 10 Hz / 30 Hz), Next-Box reaction-time (SRTBV004), and No-Next-Box
// (SRTBN002) regimes. Stores raw 20x10 row bitmasks so arbitrary >=10-hole (!fitsKey) boards are
// preserved cleanly.

#include "core_20row.hpp"
#include "das_rt_move_gen.hpp"
#include "rt_nn_boundary_20row.hpp"
#include "solver_rt_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace das {

inline constexpr char DIG_DATASET_V1_MAGIC[8] = {'S', 'R', 'D', 'I', 'G', '0', '0', '1'};
inline constexpr char DIG_DATASET_V2_MAGIC[8] = {'S', 'R', 'D', 'I', 'G', '0', '0', '2'};
inline constexpr uint32_t DIG_DATASET_V1_VERSION = 1U;
inline constexpr uint32_t DIG_DATASET_V2_VERSION = 2U;
inline constexpr uint64_t DIG_DATASET_MAX_STATES = 1000000ULL;
inline constexpr int MAX_RT_PLY3_BEAM = 32;
// Bit stored in DigDatasetHeaderV2::moveFlags when playMode == NextBox && numDasBuckets == 1
// (0-frame SRTBV003) to tag 30 Hz input speed; strictly disjoint from TB_V4_MOVE_FLAGS_MASK.
inline constexpr uint32_t DIG_V3_MOVE_FLAG_INPUT_30HZ = 1U << 4;
static_assert((DIG_V3_MOVE_FLAG_INPUT_30HZ & TB_V4_MOVE_FLAGS_MASK) == 0U,
              "DIG_V3_MOVE_FLAG_INPUT_30HZ must not overlap TB_V4_MOVE_FLAGS_MASK");

// Legacy NNB-only header (SRDIG001, 48 bytes) retained for read compatibility.
struct DigDatasetHeaderV1 {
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
static_assert(sizeof(DigDatasetHeaderV1) == 48, "DigDatasetHeaderV1 must be 48 bytes");

// Legacy NNB-only record (SRDIG001, 48 bytes) retained for read compatibility.
struct DigState20V1 {
  uint16_t rows[BOARD_ROWS];
  int8_t curPiece;
  int8_t prevPiece;
  uint8_t maxHeight;
  uint8_t numHoles;
  uint32_t sourceGame;
};
static_assert(sizeof(DigState20V1) == 48, "DigState20V1 must be 48 bytes");

// Unified stationary Dig Crisis Dataset header (SRDIG002, exact 72 bytes, zero padding).
// Regime encoding by (playMode, numDasBuckets):
//   - NoNextBox, numDasBuckets == 0: SRTBN002 (all RT move-search fields 0).
//   - NextBox, numDasBuckets == 1: 0-frame SRTBV003 (timing fields 0; moveFlags holds only
//     DIG_V3_MOVE_FLAG_INPUT_30HZ for 30 Hz or 0 for 10 Hz).
//   - NextBox, numDasBuckets in {2, 3}: RT SRTBV004 (validated against TablebaseHeaderV4).
struct DigDatasetHeaderV2 {
  char magic[8];                // "SRDIG002"
  uint32_t version;             // 2
  uint32_t count;               // 1..DIG_DATASET_MAX_STATES
  uint32_t playMode;            // PlayMode (0 = NextBox, 1 = NoNextBox)
  uint32_t level;               // 18, 19, or 29
  uint32_t rngMode;             // RngMode (0 = Uniform, 1 = Nes)
  uint32_t discountMode;        // DiscountMode (0 = PerPiece, 1 = PerLine)
  uint32_t reactionTimeFrames;  // 0 for NNB / 0f NB; 0..63 for NB RT
  uint32_t numDasBuckets;       // 0 for NNB; 1 for 0f NB; 2 or 3 for NB RT
  uint32_t moveFlags;           // 0 for NNB; DIG_V3_MOVE_FLAG_* for 0f NB; TB_V4_MOVE_* for NB RT
  uint32_t dpadGapFrames;       // 0 for NNB / 0f NB; 0..7 for NB RT
  uint32_t rotGapFrames;        // 0 for NNB / 0f NB; 0..7 for NB RT
  uint32_t quicktapDelayFrames; // 0 for NNB / 0f NB; 2..5 for NB RT
  double gamma;                 // Discount factor in (0, 1]
  uint64_t harvestSeed;
};
static_assert(sizeof(DigDatasetHeaderV2) == 72, "DigDatasetHeaderV2 must be 72 bytes");
static_assert(offsetof(DigDatasetHeaderV2, gamma) == 56,
              "DigDatasetHeaderV2::gamma offset mismatch");
static_assert(offsetof(DigDatasetHeaderV2, harvestSeed) == 64,
              "DigDatasetHeaderV2::harvestSeed offset mismatch");

using DigDatasetHeader = DigDatasetHeaderV2;

// Unified stationary Dig Crisis Dataset record (SRDIG002, exact 52 bytes, zero padding).
struct DigState20 {
  uint16_t rows[BOARD_ROWS]; // Raw 10-bit row bitmasks (supports >=10 holes)
  int8_t curPiece;           // 0..6
  int8_t prevPiece;          // -1 for NB; 0..6 (or -1 opening) for NNB
  int8_t nextPiece;          // -1 for NNB; 0..6 for NB
  int8_t dasCharge;          // 16 (DAS_MAX_CHARGE) for NNB; 0..16 for NB
  uint16_t lines;            // 0 for stationary; reserved for future FH
  uint8_t maxHeight;         // 0..20
  uint8_t numHoles;          // 0..200
  uint32_t sourceGame;       // Originating game index during harvest
};
static_assert(sizeof(DigState20) == 52, "DigState20 must be 52 bytes");
static_assert(offsetof(DigState20, curPiece) == 40, "DigState20::curPiece offset mismatch");
static_assert(offsetof(DigState20, lines) == 44, "DigState20::lines offset mismatch");
static_assert(offsetof(DigState20, sourceGame) == 48, "DigState20::sourceGame offset mismatch");

// Unpacks MoveSearchConfig boolean feature flags matching TablebaseHeaderV4::moveFlags.
inline void unpackMoveSearchFlags(uint32_t moveFlags, MoveSearchConfig &cfg) noexcept {
  cfg.enableSlowTaps = (moveFlags & TB_V4_MOVE_SLOW_TAPS) != 0U;
  cfg.enablePoleVaults = (moveFlags & TB_V4_MOVE_POLE_VAULTS) != 0U;
  cfg.enableQuicktaps = (moveFlags & TB_V4_MOVE_QUICKTAPS) != 0U;
  cfg.enableTucks = (moveFlags & TB_V4_MOVE_TUCKS) != 0U;
}

inline MoveSearchConfig moveConfigFromDigDatasetHeader(const DigDatasetHeaderV2 &hdr) noexcept {
  MoveSearchConfig cfg{};
  cfg.gravity = getGravity20(static_cast<int>(hdr.level));
  cfg.reactionTime = static_cast<int>(hdr.reactionTimeFrames);
  cfg.dpadGapFrames = static_cast<int>(hdr.dpadGapFrames);
  cfg.rotGapFrames = static_cast<int>(hdr.rotGapFrames);
  cfg.quicktapDelayFrames = static_cast<int>(hdr.quicktapDelayFrames);
  unpackMoveSearchFlags(hdr.moveFlags, cfg);
  return cfg;
}

inline DigDatasetHeaderV2 makeDigDatasetHeaderNnb(uint32_t count, int level, RngMode rngMode,
                                                  DiscountMode discountMode, double gamma,
                                                  uint64_t harvestSeed) noexcept {
  DigDatasetHeaderV2 hdr{};
  std::memcpy(hdr.magic, DIG_DATASET_V2_MAGIC, sizeof(DIG_DATASET_V2_MAGIC));
  hdr.version = DIG_DATASET_V2_VERSION;
  hdr.count = count;
  hdr.playMode = static_cast<uint32_t>(PlayMode::NoNextBox);
  hdr.level = static_cast<uint32_t>(level);
  hdr.rngMode = static_cast<uint32_t>(rngMode);
  hdr.discountMode = static_cast<uint32_t>(discountMode);
  hdr.gamma = gamma;
  hdr.harvestSeed = harvestSeed;
  return hdr;
}

inline bool isDigDatasetV3Nb0f(const DigDatasetHeaderV2 &hdr) noexcept {
  return static_cast<PlayMode>(hdr.playMode) == PlayMode::NextBox && hdr.numDasBuckets == 1U;
}

inline InputSpeed digDatasetInputSpeed(const DigDatasetHeaderV2 &hdr) noexcept {
  return (isDigDatasetV3Nb0f(hdr) && (hdr.moveFlags & DIG_V3_MOVE_FLAG_INPUT_30HZ) != 0U)
             ? InputSpeed::Hz30
             : InputSpeed::Hz10;
}

inline DigDatasetHeaderV2 makeDigDatasetHeaderV3(uint32_t count, const TablebaseHeaderV3 &tbHdr,
                                                 uint64_t harvestSeed) noexcept {
  DigDatasetHeaderV2 hdr{};
  std::memcpy(hdr.magic, DIG_DATASET_V2_MAGIC, sizeof(DIG_DATASET_V2_MAGIC));
  hdr.version = DIG_DATASET_V2_VERSION;
  hdr.count = count;
  hdr.playMode = static_cast<uint32_t>(PlayMode::NextBox);
  hdr.level = tbHdr.level;
  hdr.rngMode = tbHdr.rngMode;
  hdr.discountMode = static_cast<uint32_t>(((tbHdr.flags & TB_FLAG_DISCOUNT_PER_LINE) != 0U)
                                               ? DiscountMode::PerLine
                                               : DiscountMode::PerPiece);
  hdr.reactionTimeFrames = 0U;
  hdr.numDasBuckets = 1U;
  hdr.moveFlags = ((tbHdr.flags & TB_FLAG_INPUT_30HZ) != 0U) ? DIG_V3_MOVE_FLAG_INPUT_30HZ : 0U;
  hdr.dpadGapFrames = 0U;
  hdr.rotGapFrames = 0U;
  hdr.quicktapDelayFrames = 0U;
  hdr.gamma = tbHdr.gamma;
  hdr.harvestSeed = harvestSeed;
  return hdr;
}

inline DigDatasetHeaderV2 makeDigDatasetHeaderRt(uint32_t count, const TablebaseHeaderV4 &tbHdr,
                                                 uint64_t harvestSeed) noexcept {
  DigDatasetHeaderV2 hdr{};
  std::memcpy(hdr.magic, DIG_DATASET_V2_MAGIC, sizeof(DIG_DATASET_V2_MAGIC));
  hdr.version = DIG_DATASET_V2_VERSION;
  hdr.count = count;
  hdr.playMode = static_cast<uint32_t>(PlayMode::NextBox);
  hdr.level = tbHdr.level;
  hdr.rngMode = tbHdr.rngMode;
  hdr.discountMode = static_cast<uint32_t>(((tbHdr.flags & TB_FLAG_DISCOUNT_PER_LINE) != 0U)
                                               ? DiscountMode::PerLine
                                               : DiscountMode::PerPiece);
  hdr.reactionTimeFrames = tbHdr.reactionTimeFrames;
  hdr.numDasBuckets = tbHdr.numDasBuckets;
  hdr.moveFlags = tbHdr.moveFlags;
  hdr.dpadGapFrames = tbHdr.dpadGapFrames;
  hdr.rotGapFrames = tbHdr.rotGapFrames;
  hdr.quicktapDelayFrames = tbHdr.quicktapDelayFrames;
  hdr.gamma = tbHdr.gamma;
  hdr.harvestSeed = harvestSeed;
  return hdr;
}

inline bool validateRtMoveHeaderFields(PlayMode playMode, uint32_t reactionTimeFrames,
                                       uint32_t numDasBuckets, uint32_t moveFlags,
                                       uint32_t dpadGapFrames, uint32_t rotGapFrames,
                                       uint32_t quicktapDelayFrames, const char *label,
                                       std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (playMode == PlayMode::NoNextBox) {
    if (reactionTimeFrames != 0U
        || numDasBuckets != 0U
        || moveFlags != 0U
        || dpadGapFrames != 0U
        || rotGapFrames != 0U
        || quicktapDelayFrames != 0U) {
      return fail(std::string("Non-zero NB RT fields in NoNextBox ") + label + " header");
    }
    return true;
  }
  if (!isValidDasBucketCount(static_cast<int>(numDasBuckets))) {
    return fail(
        std::string("Unsupported numDasBuckets in NextBox ") + label + " header (expected 2 or 3)");
  }
  if ((moveFlags & ~TB_V4_MOVE_FLAGS_MASK) != 0U) {
    return fail(std::string("Unsupported moveFlags in NextBox ") + label + " header");
  }
  if (reactionTimeFrames >= static_cast<uint32_t>(DAS_MAX_SIM_FRAMES)
      || dpadGapFrames > static_cast<uint32_t>(DAS_MAX_GAP_FRAMES)
      || rotGapFrames > static_cast<uint32_t>(DAS_MAX_GAP_FRAMES)
      || quicktapDelayFrames < 2U
      || quicktapDelayFrames > 5U) {
    return fail(
        std::string("Unsupported move-search timing fields in NextBox ") + label + " header");
  }
  return true;
}

inline bool validateDigDatasetHeaderV2(const DigDatasetHeaderV2 &hdr, uint64_t fileBytes,
                                       std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (std::memcmp(hdr.magic, DIG_DATASET_V2_MAGIC, sizeof(DIG_DATASET_V2_MAGIC)) != 0) {
    return fail("Invalid SRDIG002 magic");
  }
  if (hdr.version != DIG_DATASET_V2_VERSION) {
    return fail("Unsupported SRDIG002 version " + std::to_string(hdr.version));
  }
  if (hdr.count == 0U || static_cast<uint64_t>(hdr.count) > DIG_DATASET_MAX_STATES) {
    return fail("Invalid SRDIG002 state count "
                + std::to_string(hdr.count)
                + " (expected 1.."
                + std::to_string(DIG_DATASET_MAX_STATES)
                + ")");
  }
  if (hdr.playMode != static_cast<uint32_t>(PlayMode::NextBox)
      && hdr.playMode != static_cast<uint32_t>(PlayMode::NoNextBox)) {
    return fail("Invalid SRDIG002 playMode " + std::to_string(hdr.playMode));
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    return fail(
        "Invalid SRDIG002 level " + std::to_string(hdr.level) + " (expected 18, 19, or 29)");
  }
  if (hdr.rngMode != static_cast<uint32_t>(RngMode::Uniform)
      && hdr.rngMode != static_cast<uint32_t>(RngMode::Nes)) {
    return fail("Invalid SRDIG002 rngMode " + std::to_string(hdr.rngMode));
  }
  if (hdr.discountMode != static_cast<uint32_t>(DiscountMode::PerPiece)
      && hdr.discountMode != static_cast<uint32_t>(DiscountMode::PerLine)) {
    return fail("Invalid SRDIG002 discountMode " + std::to_string(hdr.discountMode));
  }
  if (isDigDatasetV3Nb0f(hdr)) {
    if (hdr.reactionTimeFrames != 0U
        || hdr.dpadGapFrames != 0U
        || hdr.rotGapFrames != 0U
        || hdr.quicktapDelayFrames != 0U) {
      return fail("Non-zero RT timing fields in 0-frame NextBox SRDIG002 header");
    }
    if ((hdr.moveFlags & ~DIG_V3_MOVE_FLAG_INPUT_30HZ) != 0U) {
      return fail("Unsupported moveFlags in 0-frame NextBox SRDIG002 header");
    }
  } else if (!validateRtMoveHeaderFields(static_cast<PlayMode>(hdr.playMode),
                                         hdr.reactionTimeFrames, hdr.numDasBuckets, hdr.moveFlags,
                                         hdr.dpadGapFrames, hdr.rotGapFrames,
                                         hdr.quicktapDelayFrames, "SRDIG002", errOut)) {
    return false;
  }
  if (!std::isfinite(hdr.gamma) || !(hdr.gamma > 0.0 && hdr.gamma <= 1.0)) {
    return fail("Invalid SRDIG002 gamma (expected finite in (0, 1])");
  }
  const uint64_t expectedBytes =
      sizeof(DigDatasetHeaderV2) + static_cast<uint64_t>(hdr.count) * sizeof(DigState20);
  if (fileBytes != expectedBytes) {
    return fail("SRDIG002 file size mismatch (got "
                + std::to_string(fileBytes)
                + " bytes, expected "
                + std::to_string(expectedBytes)
                + ")");
  }
  return true;
}

inline bool validateDigDatasetHeaderV1(const DigDatasetHeaderV1 &hdr, uint64_t fileBytes,
                                       std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (std::memcmp(hdr.magic, DIG_DATASET_V1_MAGIC, sizeof(DIG_DATASET_V1_MAGIC)) != 0) {
    return fail("Invalid SRDIG001 magic");
  }
  if (hdr.version != DIG_DATASET_V1_VERSION) {
    return fail("Unsupported SRDIG001 version " + std::to_string(hdr.version));
  }
  if (hdr.count == 0U || static_cast<uint64_t>(hdr.count) > DIG_DATASET_MAX_STATES) {
    return fail("Invalid SRDIG001 state count " + std::to_string(hdr.count));
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    return fail("Invalid SRDIG001 level " + std::to_string(hdr.level));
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
  if (!std::isfinite(hdr.gamma) || !(hdr.gamma > 0.0 && hdr.gamma <= 1.0)) {
    return fail("Invalid SRDIG001 gamma (expected finite in (0, 1])");
  }
  const uint64_t expectedBytes =
      sizeof(DigDatasetHeaderV1) + static_cast<uint64_t>(hdr.count) * sizeof(DigState20V1);
  if (fileBytes != expectedBytes) {
    return fail("SRDIG001 file size mismatch (got "
                + std::to_string(fileBytes)
                + " bytes, expected "
                + std::to_string(expectedBytes)
                + ")");
  }
  return true;
}

inline bool validateDigState20(const DigState20 &s, PlayMode playMode, size_t idx,
                               std::string *errOut = nullptr, uint32_t numDasBuckets = 0U) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (s.curPiece < 0 || s.curPiece >= NUM_PIECES) {
    return fail("Invalid curPiece in SRDIG record " + std::to_string(idx));
  }
  if (s.lines != 0U) {
    return fail("Non-zero lines in stationary SRDIG record " + std::to_string(idx));
  }
  if (s.maxHeight > static_cast<uint8_t>(BOARD_ROWS)
      || s.numHoles > static_cast<uint8_t>(BOARD_ROWS * BOARD_WIDTH)) {
    return fail("Invalid maxHeight/numHoles in SRDIG record " + std::to_string(idx));
  }
  if (playMode == PlayMode::NoNextBox) {
    if (s.prevPiece < -1 || s.prevPiece >= NUM_PIECES) {
      return fail("Invalid prevPiece in NoNextBox SRDIG record " + std::to_string(idx));
    }
    if (s.nextPiece != -1) {
      return fail(
          "Invalid nextPiece in NoNextBox SRDIG record " + std::to_string(idx) + " (expected -1)");
    }
    if (s.dasCharge != static_cast<int8_t>(DAS_MAX_CHARGE)) {
      return fail(
          "Invalid dasCharge in NoNextBox SRDIG record " + std::to_string(idx) + " (expected 16)");
    }
  } else {
    if (s.prevPiece != -1) {
      return fail(
          "Invalid prevPiece in NextBox SRDIG record " + std::to_string(idx) + " (expected -1)");
    }
    if (s.nextPiece < 0 || s.nextPiece >= NUM_PIECES) {
      return fail("Invalid nextPiece in NextBox SRDIG record " + std::to_string(idx));
    }
    if (numDasBuckets == 1U) {
      if (s.dasCharge != static_cast<int8_t>(DAS_MAX_CHARGE)) {
        return fail("Invalid dasCharge in 0-frame NextBox SRDIG record "
                    + std::to_string(idx)
                    + " (expected 16)");
      }
    } else if (s.dasCharge < 0 || s.dasCharge > static_cast<int8_t>(DAS_MAX_CHARGE)) {
      return fail("Invalid dasCharge in NextBox SRDIG record " + std::to_string(idx));
    }
  }
  for (int r = 0; r < BOARD_ROWS; ++r) {
    if ((s.rows[r] & ~FULL_ROW_MASK) != 0U) {
      return fail("Invalid out-of-range row bits in SRDIG record "
                  + std::to_string(idx)
                  + " row "
                  + std::to_string(r));
    }
    if (s.rows[r] == FULL_ROW_MASK) {
      return fail("Invalid uncleared full row (0x3FF) in SRDIG record "
                  + std::to_string(idx)
                  + " row "
                  + std::to_string(r));
    }
  }
  return true;
}

// Validates that an SRDIG002 header matches an authoritative 0-frame SRTBV003 tablebase's
// physical evaluation regime (playMode, numDasBuckets==1, level, rngMode, and inputSpeed).
inline bool digDatasetHeaderMatchesV3Tb(const DigDatasetHeaderV2 &hdr,
                                        const TablebaseHeaderV3 &tbHdr,
                                        std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (static_cast<PlayMode>(hdr.playMode) != PlayMode::NextBox) {
    return fail("Dig dataset playMode is NoNextBox, but --tb is NextBox SRTBV003");
  }
  if (hdr.numDasBuckets != 1U) {
    return fail("Dig dataset numDasBuckets ("
                + std::to_string(hdr.numDasBuckets)
                + ") is not 0-frame SRTBV003 (expected 1)");
  }
  if (hdr.reactionTimeFrames != 0U
      || hdr.dpadGapFrames != 0U
      || hdr.rotGapFrames != 0U
      || hdr.quicktapDelayFrames != 0U
      || (hdr.moveFlags & ~DIG_V3_MOVE_FLAG_INPUT_30HZ) != 0U) {
    return fail("Dig dataset has non-0-frame move-search fields incompatible with SRTBV003");
  }
  if (hdr.level != tbHdr.level) {
    return fail("Dig dataset level ("
                + std::to_string(hdr.level)
                + ") does not match --tb level ("
                + std::to_string(tbHdr.level)
                + ")");
  }
  if (hdr.rngMode != tbHdr.rngMode) {
    return fail("Dig dataset rngMode does not match --tb rngMode");
  }
  const InputSpeed tbSpeed =
      ((tbHdr.flags & TB_FLAG_INPUT_30HZ) != 0U) ? InputSpeed::Hz30 : InputSpeed::Hz10;
  if (digDatasetInputSpeed(hdr) != tbSpeed) {
    return fail(std::string("Dig dataset inputSpeed (")
                + inputSpeedName(digDatasetInputSpeed(hdr))
                + ") does not match --tb inputSpeed ("
                + inputSpeedName(tbSpeed)
                + ")");
  }
  return true;
}

// Validates that an SRDIG002 header matches an authoritative SRTBV004 tablebase's physical
// evaluation regime (playMode, level, rngMode, K, reactionTimeFrames, and MoveSearchConfig).
inline bool digDatasetHeaderMatchesRtTb(const DigDatasetHeaderV2 &hdr,
                                        const TablebaseHeaderV4 &tbHdr,
                                        std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (static_cast<PlayMode>(hdr.playMode) != PlayMode::NextBox) {
    return fail("Dig dataset playMode is NoNextBox, but --tb is NextBox SRTBV004");
  }
  if (hdr.level != tbHdr.level) {
    return fail("Dig dataset level ("
                + std::to_string(hdr.level)
                + ") does not match --tb level ("
                + std::to_string(tbHdr.level)
                + ")");
  }
  if (hdr.rngMode != tbHdr.rngMode) {
    return fail("Dig dataset rngMode does not match --tb rngMode");
  }
  if (hdr.numDasBuckets != tbHdr.numDasBuckets) {
    return fail("Dig dataset numDasBuckets ("
                + std::to_string(hdr.numDasBuckets)
                + ") does not match --tb numDasBuckets ("
                + std::to_string(tbHdr.numDasBuckets)
                + ")");
  }
  if (moveConfigFromDigDatasetHeader(hdr) != moveConfigFromHeaderV4(tbHdr)) {
    return fail("Dig dataset move-search config (rt/flags/gaps) does not match --tb SRTBV004");
  }
  return true;
}

inline bool writeDigDataset(const std::string &path, const DigDatasetHeaderV2 &hdr,
                            const std::vector<DigState20> &states, std::string *errOut = nullptr) {
  if (states.size() != static_cast<size_t>(hdr.count)) {
    if (errOut != nullptr) {
      *errOut = "DigDatasetHeaderV2 count ("
                + std::to_string(hdr.count)
                + ") does not match states.size() ("
                + std::to_string(states.size())
                + ")";
    }
    return false;
  }
  const uint64_t expectedBytes =
      sizeof(DigDatasetHeaderV2) + static_cast<uint64_t>(hdr.count) * sizeof(DigState20);
  if (!validateDigDatasetHeaderV2(hdr, expectedBytes, errOut)) {
    return false;
  }
  const PlayMode mode = static_cast<PlayMode>(hdr.playMode);
  for (size_t i = 0; i < states.size(); ++i) {
    if (!validateDigState20(states[i], mode, i, errOut, hdr.numDasBuckets)) {
      return false;
    }
  }
  return detail::writeFileAtomically(
      path,
      [&](std::ofstream &out, const std::string &tmpPath, std::string *err) {
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        if (!states.empty()) {
          out.write(reinterpret_cast<const char *>(states.data()),
                    static_cast<std::streamsize>(states.size() * sizeof(DigState20)));
        }
        if (!out.good()) {
          if (err != nullptr) {
            *err = "Write error while saving SRDIG002: " + tmpPath;
          }
          return false;
        }
        return true;
      },
      "SRDIG002", errOut);
}

// Loads SRDIG002 or legacy SRDIG001 into unified (DigDatasetHeaderV2, DigState20) structures.
// Transactional: leaves hdrOut and statesOut untouched on any validation or I/O error.
inline bool loadDigDataset(const std::string &path, DigDatasetHeaderV2 &hdrOut,
                           std::vector<DigState20> &statesOut, std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  std::error_code ec;
  const uint64_t fileBytes = std::filesystem::file_size(path, ec);
  if (ec || fileBytes < 8ULL) {
    return fail("Cannot read SRDIG file or truncated magic: " + path);
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return fail("Failed to open SRDIG file: " + path);
  }
  char magic[8] = {};
  in.read(magic, sizeof(magic));
  if (!in.good()) {
    return fail("Failed reading SRDIG magic: " + path);
  }
  in.seekg(0, std::ios::beg);

  if (std::memcmp(magic, DIG_DATASET_V2_MAGIC, sizeof(DIG_DATASET_V2_MAGIC)) == 0) {
    if (fileBytes < sizeof(DigDatasetHeaderV2)) {
      return fail("Truncated SRDIG002 header: " + path);
    }
    DigDatasetHeaderV2 hdr{};
    in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!in.good()) {
      return fail("Failed reading SRDIG002 header: " + path);
    }
    std::string hdrErr;
    if (!validateDigDatasetHeaderV2(hdr, fileBytes, &hdrErr)) {
      return fail(hdrErr + " (" + path + ")");
    }
    std::vector<DigState20> states(static_cast<size_t>(hdr.count));
    in.read(reinterpret_cast<char *>(states.data()),
            static_cast<std::streamsize>(states.size() * sizeof(DigState20)));
    if (!in.good()) {
      return fail("Failed reading SRDIG002 states payload: " + path);
    }
    const PlayMode mode = static_cast<PlayMode>(hdr.playMode);
    for (size_t i = 0; i < states.size(); ++i) {
      std::string recErr;
      if (!validateDigState20(states[i], mode, i, &recErr, hdr.numDasBuckets)) {
        return fail(recErr + " (" + path + ")");
      }
    }
    hdrOut = hdr;
    statesOut = std::move(states);
    return true;
  }

  if (std::memcmp(magic, DIG_DATASET_V1_MAGIC, sizeof(DIG_DATASET_V1_MAGIC)) == 0) {
    if (fileBytes < sizeof(DigDatasetHeaderV1)) {
      return fail("Truncated SRDIG001 header: " + path);
    }
    DigDatasetHeaderV1 v1Hdr{};
    in.read(reinterpret_cast<char *>(&v1Hdr), sizeof(v1Hdr));
    if (!in.good()) {
      return fail("Failed reading SRDIG001 header: " + path);
    }
    std::string hdrErr;
    if (!validateDigDatasetHeaderV1(v1Hdr, fileBytes, &hdrErr)) {
      return fail(hdrErr + " (" + path + ")");
    }
    std::vector<DigState20V1> v1States(static_cast<size_t>(v1Hdr.count));
    in.read(reinterpret_cast<char *>(v1States.data()),
            static_cast<std::streamsize>(v1States.size() * sizeof(DigState20V1)));
    if (!in.good()) {
      return fail("Failed reading SRDIG001 states payload: " + path);
    }
    DigDatasetHeaderV2 hdr = makeDigDatasetHeaderNnb(
        v1Hdr.count, static_cast<int>(v1Hdr.level), static_cast<RngMode>(v1Hdr.rngMode),
        static_cast<DiscountMode>(v1Hdr.discountMode), v1Hdr.gamma, v1Hdr.harvestSeed);
    std::vector<DigState20> states(v1States.size());
    for (size_t i = 0; i < v1States.size(); ++i) {
      const auto &src = v1States[i];
      DigState20 dst{};
      std::memcpy(dst.rows, src.rows, sizeof(dst.rows));
      dst.curPiece = src.curPiece;
      dst.prevPiece = src.prevPiece;
      dst.nextPiece = -1;
      dst.dasCharge = static_cast<int8_t>(DAS_MAX_CHARGE);
      dst.lines = 0U;
      dst.maxHeight = src.maxHeight;
      dst.numHoles = src.numHoles;
      dst.sourceGame = src.sourceGame;
      std::string recErr;
      if (!validateDigState20(dst, PlayMode::NoNextBox, i, &recErr)) {
        return fail(recErr + " (" + path + ")");
      }
      states[i] = dst;
    }
    hdrOut = hdr;
    statesOut = std::move(states);
    return true;
  }

  return fail("Invalid SRDIG magic (expected SRDIG002 or SRDIG001): " + path);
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

// Objective NNB non-instant-death filter: current piece has >= 2 legal moves AND at least one
// legal placement leaves a board where at least one of the 7 next pieces has a legal move.
inline bool isPlayableDigStateNnb20(const Board20 &board, int curPiece, int gravity) noexcept {
  if (curPiece < 0 || curPiece >= NUM_PIECES) {
    return false;
  }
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

// Objective NB RT non-instant-death filter via DasRtMoveTables:
//   - current piece has >= 2 unique reachable lock cells at `dasCharge` under `tables`, AND
//   - at least one reachable ply-1 lock leaves `nextPiece` spawn-legal (hence >= 1 legal lock).
inline bool isPlayableDigStateRt20(const Board20 &board, int curPiece, int nextPiece, int dasCharge,
                                   const DasRtMoveTables &tables, RtDecisionWorkspace &ws,
                                   bool forceZeroRt = false) noexcept {
  if (curPiece < 0
      || curPiece >= NUM_PIECES
      || nextPiece < 0
      || nextPiece >= NUM_PIECES
      || dasCharge < 0
      || dasCharge > DAS_MAX_CHARGE) {
    return false;
  }
  ws.search(tables, board, curPiece, &dasCharge, 1, forceZeroRt);
  const int nCells = ws.numCells();
  if (nCells < 2) {
    return false;
  }
  uint16_t afterRows[BOARD_ROWS];
  for (int i = 0; i < nCells; ++i) {
    ws.computeAfterRows(board, curPiece, i, afterRows);
    if (((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U) {
      return true;
    }
    const Board20 nextBoard = Board20::fromRows(afterRows);
    if (!collides20(nextBoard, nextPiece, SPAWN_COL, PIECES_20[nextPiece].initialY, 0)) {
      return true;
    }
  }
  return false;
}

inline bool isPlayableDigStateRt20(const Board20 &board, int curPiece, int nextPiece, int dasCharge,
                                   const DasRtMoveTables &tables,
                                   bool forceZeroRt = false) noexcept {
  RtDecisionWorkspace ws;
  return isPlayableDigStateRt20(board, curPiece, nextPiece, dasCharge, tables, ws, forceZeroRt);
}

// Heap-allocatable per-thread scratch for bounded beam ply-3 RT TB-re-entry checks (keeps hot
// worker stack frames well below 4 KB on macOS).
struct Ply3ReentryScratchRt20 {
  struct BeamCand {
    double score = 0.0;
    int idx = 0;
    uint8_t bucket = 0U;
  };
  BeamCand cands1[DAS_MAX_LOCK_MOVES] = {};
  BeamCand cands2[DAS_MAX_LOCK_MOVES] = {};
  DasMoveList pl2{};
  DasMoveList pl3{};
};

// Pre-searched ply-3 TB-re-entry checker reusing an existing ply-1 `ws1` search and cached
// `afterRows1` / `lc1` / `bestBucket1` arrays with heap-backed `scratch` (zero duplicate root RT
// search and < 512 B stack frame).
template <typename RtTbType>
inline bool hasPly3TbReentryRt20Presearched(int nextPiece, const RtTbType &rtTb,
                                            const TinyDasNet *nn, const DasRtMoveTables &tables,
                                            double gamma, DiscountMode discMode, RngMode rngMode,
                                            int k1, int k2, int nCells1,
                                            const std::array<uint16_t, BOARD_ROWS> *afterRows1,
                                            const uint8_t *lc1Arr, const uint8_t *bestBucket1,
                                            Ply3ReentryScratchRt20 &scratch) noexcept {
  if (!rtTb.isLoaded()
      || nextPiece < 0
      || nextPiece >= NUM_PIECES
      || k1 <= 0
      || k2 <= 0
      || nCells1 <= 0
      || nCells1 > DAS_MAX_LOCK_MOVES
      || afterRows1 == nullptr
      || lc1Arr == nullptr
      || bestBucket1 == nullptr) {
    return false;
  }
  const int K = rtTb.numDasBuckets();
  if (!isValidDasBucketCount(K)) {
    return false;
  }
  const bool hasNn = (nn != nullptr && !nn->isFiniteHorizon() && nnSupportsDasBuckets(*nn, K));
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discMode);

  for (int i = 0; i < nCells1; ++i) {
    const uint8_t lc1 = lc1Arr[i];
    const int kb1 = static_cast<int>(bestBucket1[i]);
    double sc1 = REWARD_NORM_TETRIS[lc1];
    if (hasNn && disc.f[lc1] != 0.0) {
      const float v1 = evalNnPieceBucket(*nn, afterRows1[i].data(), nextPiece, kb1, K);
      if (std::isfinite(v1) && v1 > 0.0f) {
        sc1 += disc.f[lc1] * static_cast<double>(v1);
      }
    }
    scratch.cands1[i] = {sc1, i, static_cast<uint8_t>(kb1)};
  }

  const int keep1 = std::min(nCells1, std::min(k1, MAX_RT_PLY3_BEAM));
  auto cmpCand = [](const Ply3ReentryScratchRt20::BeamCand &a,
                    const Ply3ReentryScratchRt20::BeamCand &b) noexcept {
    return (a.score != b.score) ? (a.score > b.score) : (a.idx < b.idx);
  };
  if (keep1 < nCells1) {
    std::partial_sort(scratch.cands1, scratch.cands1 + keep1, scratch.cands1 + nCells1, cmpCand);
  } else {
    std::sort(scratch.cands1, scratch.cands1 + nCells1, cmpCand);
  }

  uint16_t after2[BOARD_ROWS];
  uint16_t after3[BOARD_ROWS];
  float tbRow[MAX_RT_VALUES_PER_BOARD];

  for (int ci1 = 0; ci1 < keep1; ++ci1) {
    const int idx1 = scratch.cands1[ci1].idx;
    const Board20 b1 = Board20::fromRows(afterRows1[idx1].data());
    const int repDas2 =
        dasBucketRepresentativeCharge(static_cast<int>(scratch.cands1[ci1].bucket), K);
    tables.searchMoves(b1, nextPiece, DasStartState::spawn(nextPiece, repDas2), scratch.pl2);
    if (scratch.pl2.count <= 0) {
      continue;
    }

    for (int j = 0; j < scratch.pl2.count; ++j) {
      const DasLockMove &m2 = scratch.pl2.data[j];
      const uint8_t lc2 = applyPlacement20(b1, nextPiece, m2.rot, m2.x, m2.y, after2);
      const int kb2 = dasChargeToBucket(m2.dasChargeAfter, K);
      double sc2 = REWARD_NORM_TETRIS[lc2];
      if (hasNn && disc.f[lc2] != 0.0) {
        sc2 += disc.f[lc2] * evalNnNextPieceExpectedRt(*nn, after2, rngMode, nextPiece, kb2, K);
      }
      scratch.cands2[j] = {sc2, j, static_cast<uint8_t>(kb2)};
    }

    const int keep2 = std::min(scratch.pl2.count, std::min(k2, MAX_RT_PLY3_BEAM));
    if (keep2 < scratch.pl2.count) {
      std::partial_sort(scratch.cands2, scratch.cands2 + keep2, scratch.cands2 + scratch.pl2.count,
                        cmpCand);
    } else {
      std::sort(scratch.cands2, scratch.cands2 + scratch.pl2.count, cmpCand);
    }

    for (int ci2 = 0; ci2 < keep2; ++ci2) {
      const DasLockMove &m2 = scratch.pl2.data[scratch.cands2[ci2].idx];
      applyPlacement20(b1, nextPiece, m2.rot, m2.x, m2.y, after2);
      const Board20 b2 = Board20::fromRows(after2);
      const int repDas3 =
          dasBucketRepresentativeCharge(static_cast<int>(scratch.cands2[ci2].bucket), K);

      for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
        if (pieceTransitionProb(rngMode, nextPiece, p3) <= 0.0) {
          continue;
        }
        tables.searchMoves(b2, p3, DasStartState::spawn(p3, repDas3), scratch.pl3);
        for (int m = 0; m < scratch.pl3.count; ++m) {
          const DasLockMove &m3 = scratch.pl3.data[m];
          const uint8_t lc3 = applyPlacement20(b2, p3, m3.rot, m3.x, m3.y, after3);
          const int sr3 = (lc3 == 0) ? std::max(0, std::min(static_cast<int>(b2.topNonEmptyRow),
                                                            static_cast<int>(m3.y)))
                                     : 0;
          BoardKey key3{};
          if (encodeBoardKey(after3, key3, sr3) && rtTb.lookup(key3, tbRow)) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

// Bounded beam ply-3 RT TB-re-entry checker on actual `(curPiece, nextPiece, dasCharge)`:
//   - Screens top-`k1` ply-1 cells of `curPiece` (under `tables` at `dasCharge`) by NN/reward
//     using each cell's highest reachable ending DAS bucket.
//   - For each kept ply-1 cell, screens top-`k2` ply-2 moves of `nextPiece` (from the ply-1
//     ending bucket's representative DAS charge) and checks whether ANY ply-3 placement of ANY
//     reachable 3rd piece `p3` lands inside `rtTb`.
// Short-circuits immediately on the first ply-3 TB hit, distinguishing Tier 2 (double-miss with
// ply-3 TB3 re-entry) from Tier 3 (triple-miss).
template <typename RtTbType>
inline bool hasPly3TbReentryRt20(const Board20 &board, int curPiece, int nextPiece, int dasCharge,
                                 const RtTbType &rtTb, const TinyDasNet *nn,
                                 const DasRtMoveTables &tables, double gamma, DiscountMode discMode,
                                 RngMode rngMode, int k1, int k2,
                                 RtDecisionWorkspace &ws1) noexcept {
  if (!rtTb.isLoaded()
      || curPiece < 0
      || curPiece >= NUM_PIECES
      || nextPiece < 0
      || nextPiece >= NUM_PIECES
      || dasCharge < 0
      || dasCharge > DAS_MAX_CHARGE
      || k1 <= 0
      || k2 <= 0) {
    return false;
  }
  const int K = rtTb.numDasBuckets();
  if (!isValidDasBucketCount(K)) {
    return false;
  }
  const bool hasNn = (nn != nullptr && !nn->isFiniteHorizon() && nnSupportsDasBuckets(*nn, K));
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discMode);

  ws1.search(tables, board, curPiece, &dasCharge, 1, /*forceZeroRt=*/false);
  const int nCells1 = ws1.numCells();
  if (nCells1 <= 0 || nCells1 > DAS_MAX_LOCK_MOVES) {
    return false;
  }

  int bestBucket1[DAS_MAX_LOCK_MOVES];
  detail::computeBestBucketForCells(ws1, K, bestBucket1);

  struct BeamCand {
    double score;
    int idx;
    uint8_t bucket;
  };
  BeamCand cands1[DAS_MAX_LOCK_MOVES];
  uint16_t after1[BOARD_ROWS];
  for (int i = 0; i < nCells1; ++i) {
    const uint8_t lc1 = ws1.computeAfterRows(board, curPiece, i, after1);
    const int kb1 = bestBucket1[i];
    double sc1 = REWARD_NORM_TETRIS[lc1];
    if (hasNn && disc.f[lc1] != 0.0) {
      const float v1 = evalNnPieceBucket(*nn, after1, nextPiece, kb1, K);
      if (std::isfinite(v1) && v1 > 0.0f) {
        sc1 += disc.f[lc1] * static_cast<double>(v1);
      }
    }
    cands1[i] = {sc1, i, static_cast<uint8_t>(kb1)};
  }

  const int keep1 = std::min(nCells1, std::min(k1, MAX_RT_PLY3_BEAM));
  auto cmpCand = [](const BeamCand &a, const BeamCand &b) noexcept {
    return (a.score != b.score) ? (a.score > b.score) : (a.idx < b.idx);
  };
  if (keep1 < nCells1) {
    std::partial_sort(cands1, cands1 + keep1, cands1 + nCells1, cmpCand);
  } else {
    std::sort(cands1, cands1 + nCells1, cmpCand);
  }

  DasMoveList pl2;
  DasMoveList pl3;
  BeamCand cands2[DAS_MAX_LOCK_MOVES];
  uint16_t after2[BOARD_ROWS];
  uint16_t after3[BOARD_ROWS];
  float tbRow[MAX_RT_VALUES_PER_BOARD];

  for (int ci1 = 0; ci1 < keep1; ++ci1) {
    const int idx1 = cands1[ci1].idx;
    ws1.computeAfterRows(board, curPiece, idx1, after1);
    const Board20 b1 = Board20::fromRows(after1);
    const int repDas2 = dasBucketRepresentativeCharge(static_cast<int>(cands1[ci1].bucket), K);
    tables.searchMoves(b1, nextPiece, DasStartState::spawn(nextPiece, repDas2), pl2);
    if (pl2.count <= 0) {
      continue;
    }

    for (int j = 0; j < pl2.count; ++j) {
      const DasLockMove &m2 = pl2.data[j];
      const uint8_t lc2 = applyPlacement20(b1, nextPiece, m2.rot, m2.x, m2.y, after2);
      const int kb2 = dasChargeToBucket(m2.dasChargeAfter, K);
      double sc2 = REWARD_NORM_TETRIS[lc2];
      if (hasNn && disc.f[lc2] != 0.0) {
        sc2 += disc.f[lc2] * evalNnNextPieceExpectedRt(*nn, after2, rngMode, nextPiece, kb2, K);
      }
      cands2[j] = {sc2, j, static_cast<uint8_t>(kb2)};
    }

    const int keep2 = std::min(pl2.count, std::min(k2, MAX_RT_PLY3_BEAM));
    if (keep2 < pl2.count) {
      std::partial_sort(cands2, cands2 + keep2, cands2 + pl2.count, cmpCand);
    } else {
      std::sort(cands2, cands2 + pl2.count, cmpCand);
    }

    for (int ci2 = 0; ci2 < keep2; ++ci2) {
      const DasLockMove &m2 = pl2.data[cands2[ci2].idx];
      applyPlacement20(b1, nextPiece, m2.rot, m2.x, m2.y, after2);
      const Board20 b2 = Board20::fromRows(after2);
      const int repDas3 = dasBucketRepresentativeCharge(static_cast<int>(cands2[ci2].bucket), K);

      for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
        if (pieceTransitionProb(rngMode, nextPiece, p3) <= 0.0) {
          continue;
        }
        tables.searchMoves(b2, p3, DasStartState::spawn(p3, repDas3), pl3);
        for (int m = 0; m < pl3.count; ++m) {
          const DasLockMove &m3 = pl3.data[m];
          const uint8_t lc3 = applyPlacement20(b2, p3, m3.rot, m3.x, m3.y, after3);
          const int sr3 = (lc3 == 0) ? std::max(0, std::min(static_cast<int>(b2.topNonEmptyRow),
                                                            static_cast<int>(m3.y)))
                                     : 0;
          BoardKey key3{};
          if (encodeBoardKey(after3, key3, sr3) && rtTb.lookup(key3, tbRow)) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

// Objective 0-frame Next-Box (SRTBV003) non-instant-death filter:
//   - current piece has >= 2 legal placements under (gravity, inputSpeed), AND
//   - at least one legal ply-1 placement leaves `nextPiece` with >= 1 legal move.
inline bool isPlayableDigStateV3_20(const Board20 &board, int curPiece, int nextPiece, int gravity,
                                    InputSpeed inputSpeed = InputSpeed::Hz10) noexcept {
  if (curPiece < 0 || curPiece >= NUM_PIECES || nextPiece < 0 || nextPiece >= NUM_PIECES) {
    return false;
  }
  PlacementList pl;
  findPlacements(board, curPiece, gravity, pl, inputSpeed);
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
    if (hasAnyLegalMove(nextBoard, nextPiece, gravity, inputSpeed)) {
      return true;
    }
  }
  return false;
}

// Heap-allocatable, cache-line-aligned per-thread scratch for bounded beam ply-3 0-frame
// SRTBV003 TB-re-entry checks (eliminates cross-thread false sharing and keeps worker stack
// frames well below 4 KB on macOS).
struct alignas(128) Ply3ReentryScratchV3_20 {
  struct BeamCand {
    double score = 0.0;
    int idx = 0;
  };
  BeamCand cands1[MAX_PLACEMENTS] = {};
  BeamCand cands2[MAX_PLACEMENTS] = {};
  PlacementList pl1{};
  PlacementList pl2{};
  PlacementList pl3{};
  std::array<uint16_t, BOARD_ROWS> afterRows1[MAX_PLACEMENTS] = {};
  uint8_t lc1[MAX_PLACEMENTS] = {};
};

// Pre-searched ply-3 TB-re-entry checker for 0-frame SRTBV003 reusing cached ply-1 post-lock
// boards (`afterRows1`, `lc1Arr`). Short-circuits on the first ply-3 TB hit, distinguishing Tier 2
// (double-miss with ply-3 TB3 re-entry) from Tier 3 (triple-miss).
template <typename V3TbType>
inline bool
hasPly3TbReentryV3_20Presearched(int nextPiece, const V3TbType &tb, const TinyDasNet *nn,
                                 int gravity, InputSpeed inputSpeed, double gamma,
                                 DiscountMode discMode, RngMode rngMode, int k1, int k2,
                                 int nMoves1, const std::array<uint16_t, BOARD_ROWS> *afterRows1,
                                 const uint8_t *lc1Arr, Ply3ReentryScratchV3_20 &scratch) noexcept {
  if (!tb.isLoaded()
      || nextPiece < 0
      || nextPiece >= NUM_PIECES
      || k1 <= 0
      || k2 <= 0
      || nMoves1 <= 0
      || nMoves1 > MAX_PLACEMENTS
      || afterRows1 == nullptr
      || lc1Arr == nullptr) {
    return false;
  }
  const bool hasNn = (nn != nullptr
                      && nn->isLoaded()
                      && !nn->isFiniteHorizon()
                      && nn->playMode == PlayMode::NextBox
                      && nn->outDim == NUM_PIECES
                      && nn->inputSpeed == inputSpeed);
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discMode);

  for (int i = 0; i < nMoves1; ++i) {
    const uint8_t lc1 = lc1Arr[i];
    double sc1 = REWARD_NORM_TETRIS[lc1];
    if (hasNn && disc.f[lc1] != 0.0) {
      const float v1 = nn->evalPiece(afterRows1[i].data(), nextPiece);
      if (std::isfinite(v1) && v1 > 0.0f) {
        sc1 += disc.f[lc1] * static_cast<double>(v1);
      }
    }
    scratch.cands1[i] = {sc1, i};
  }

  const int keep1 = std::min(nMoves1, std::min(k1, MAX_RT_PLY3_BEAM));
  auto cmpCand = [](const Ply3ReentryScratchV3_20::BeamCand &a,
                    const Ply3ReentryScratchV3_20::BeamCand &b) noexcept {
    return (a.score != b.score) ? (a.score > b.score) : (a.idx < b.idx);
  };
  if (keep1 < nMoves1) {
    std::partial_sort(scratch.cands1, scratch.cands1 + keep1, scratch.cands1 + nMoves1, cmpCand);
  } else {
    std::sort(scratch.cands1, scratch.cands1 + nMoves1, cmpCand);
  }

  uint16_t after2[BOARD_ROWS];
  uint16_t after3[BOARD_ROWS];
  float nnRow[NUM_PIECES];
  float tbVal = 0.0f;

  for (int ci1 = 0; ci1 < keep1; ++ci1) {
    const int idx1 = scratch.cands1[ci1].idx;
    const Board20 b1 = Board20::fromRows(afterRows1[idx1].data());
    findPlacements(b1, nextPiece, gravity, scratch.pl2, inputSpeed);
    if (scratch.pl2.count <= 0) {
      continue;
    }

    for (int j = 0; j < scratch.pl2.count; ++j) {
      const CompactPlacement &m2 = scratch.pl2.data[j];
      const uint8_t lc2 = applyPlacement20(b1, nextPiece, m2.rot, m2.x, m2.y, after2);
      double sc2 = REWARD_NORM_TETRIS[lc2];
      if (hasNn && disc.f[lc2] != 0.0) {
        nn->evalAll(after2, nnRow);
        double ev = 0.0;
        for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
          const double prob = pieceTransitionProb(rngMode, nextPiece, p3);
          if (prob > 0.0 && std::isfinite(nnRow[p3]) && nnRow[p3] > 0.0f) {
            ev += prob * static_cast<double>(nnRow[p3]);
          }
        }
        sc2 += disc.f[lc2] * ev;
      }
      scratch.cands2[j] = {sc2, j};
    }

    const int keep2 = std::min(scratch.pl2.count, std::min(k2, MAX_RT_PLY3_BEAM));
    if (keep2 < scratch.pl2.count) {
      std::partial_sort(scratch.cands2, scratch.cands2 + keep2, scratch.cands2 + scratch.pl2.count,
                        cmpCand);
    } else {
      std::sort(scratch.cands2, scratch.cands2 + scratch.pl2.count, cmpCand);
    }

    for (int ci2 = 0; ci2 < keep2; ++ci2) {
      const CompactPlacement &m2 = scratch.pl2.data[scratch.cands2[ci2].idx];
      applyPlacement20(b1, nextPiece, m2.rot, m2.x, m2.y, after2);
      const Board20 b2 = Board20::fromRows(after2);
      const TuckSetupInfo tucks2 = computeTuckSetupInfo(b2);

      for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
        if (pieceTransitionProb(rngMode, nextPiece, p3) <= 0.0) {
          continue;
        }
        findPlacements(b2, tucks2, p3, gravity, scratch.pl3, inputSpeed);
        for (int m = 0; m < scratch.pl3.count; ++m) {
          const CompactPlacement &m3 = scratch.pl3.data[m];
          const uint8_t lc3 = applyPlacement20(b2, p3, m3.rot, m3.x, m3.y, after3);
          const int sr3 = (lc3 == 0) ? std::max(0, std::min(static_cast<int>(b2.topNonEmptyRow),
                                                            static_cast<int>(m3.y)))
                                     : 0;
          BoardKey key3{};
          if (encodeBoardKey(after3, key3, sr3) && tb.lookupPiece(key3, 0, tbVal)) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

template <typename V3TbType>
inline bool hasPly3TbReentryV3_20(const Board20 &board, int curPiece, int nextPiece,
                                  const V3TbType &tb, const TinyDasNet *nn, int gravity,
                                  InputSpeed inputSpeed, double gamma, DiscountMode discMode,
                                  RngMode rngMode, int k1, int k2,
                                  Ply3ReentryScratchV3_20 &scratch) noexcept {
  if (!tb.isLoaded()
      || curPiece < 0
      || curPiece >= NUM_PIECES
      || nextPiece < 0
      || nextPiece >= NUM_PIECES
      || k1 <= 0
      || k2 <= 0) {
    return false;
  }
  findPlacements(board, curPiece, gravity, scratch.pl1, inputSpeed);
  if (scratch.pl1.count <= 0 || scratch.pl1.count > MAX_PLACEMENTS) {
    return false;
  }
  for (int i = 0; i < scratch.pl1.count; ++i) {
    const CompactPlacement &p = scratch.pl1.data[i];
    scratch.lc1[i] =
        applyPlacement20(board, curPiece, p.rot, p.x, p.y, scratch.afterRows1[i].data());
  }
  return hasPly3TbReentryV3_20Presearched(nextPiece, tb, nn, gravity, inputSpeed, gamma, discMode,
                                          rngMode, k1, k2, scratch.pl1.count, scratch.afterRows1,
                                          scratch.lc1, scratch);
}

} // namespace das

#endif // DAS_TABLEBASE_DIG_BENCHMARK_DATASET_20ROW_HPP
