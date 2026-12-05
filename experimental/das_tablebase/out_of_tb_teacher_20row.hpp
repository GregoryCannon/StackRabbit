#ifndef DAS_TABLEBASE_OUT_OF_TB_TEACHER_20ROW_HPP
#define DAS_TABLEBASE_OUT_OF_TB_TEACHER_20ROW_HPP

// Unified binary format (SRDIGT02, with transparent read compatibility for legacy SRDIGT01),
// exact reaction-time phantom-collapsed Bellman teacher labeling, LabeledDecision20 conversion,
// and tiered validation evaluation for 20-row out-of-TB distillation across stationary Next-Box RT
// (SRTBV004) and No-Next-Box (SRTBN002) regimes.
// Stores raw 20x10 row bitmasks so arbitrary >=10-hole (!fitsKey) boards are preserved cleanly.

#include "dig_benchmark_dataset_20row.hpp"
#include "nnue_20row.hpp"
#include "rt_nn_boundary_20row.hpp"
#include "solver_rt_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace das {

inline constexpr char OUT_OF_TB_TEACHER_V1_MAGIC[8] = {'S', 'R', 'D', 'I', 'G', 'T', '0', '1'};
inline constexpr char OUT_OF_TB_TEACHER_V2_MAGIC[8] = {'S', 'R', 'D', 'I', 'G', 'T', '0', '2'};
inline constexpr uint32_t OUT_OF_TB_TEACHER_V1_VERSION = 1U;
inline constexpr uint32_t OUT_OF_TB_TEACHER_V2_VERSION = 2U;
inline constexpr uint64_t OUT_OF_TB_TEACHER_MAX_DECISIONS = 2000000ULL;
inline constexpr uint64_t OUT_OF_TB_TEACHER_MAX_MOVES = 64000000ULL;
inline constexpr uint32_t OUT_OF_TB_TEACHER_NNB_PIECE_MODE = static_cast<uint32_t>(NUM_PIECES);

// Finite negative sentinel used to mask unexpanded out-of-TB ply-2 cells inside 2-step RT beam
// Bellman collapse (never 0.0 or -inf so only in-TB cells and expanded beam cells compete).
inline constexpr double OUT_OF_TB_RT_BEAM_MASK_SENTINEL = -1e30;

inline constexpr uint8_t OUT_OF_TB_MOVE_FLAG_IN_TB = 1U << 0U;
inline constexpr uint8_t OUT_OF_TB_MOVE_FLAG_TERMINAL = 1U << 1U;
inline constexpr uint8_t OUT_OF_TB_MOVE_FLAG_SUPERVISED = 1U << 2U;

enum class OutOfTbRankSource : uint8_t {
  Bellman = 0,
  Rollout = 1,
};

inline const char *outOfTbRankSourceName(OutOfTbRankSource src) noexcept {
  return (src == OutOfTbRankSource::Rollout) ? "rollout" : "bellman";
}

// Legacy NNB-only header (SRDIGT01, 64 bytes) retained for read compatibility.
struct OutOfTbTeacherHeaderV1 {
  char magic[8];
  uint32_t version;
  uint32_t numDecisions;
  uint32_t totalMoves;
  uint32_t level;
  uint32_t rngMode;
  uint32_t discountMode;
  uint32_t nnbMode; // Must be 7 (Piece V(b, prev))
  uint32_t reserved0;
  double gamma;
  uint64_t harvestSeed;
  uint32_t rolloutHorizon;
  uint32_t rolloutCount;
};
static_assert(sizeof(OutOfTbTeacherHeaderV1) == 64, "OutOfTbTeacherHeaderV1 must be 64 bytes");

// Legacy NNB-only decision record (SRDIGT01, 60 bytes) retained for read compatibility.
struct OutOfTbTeacherDecisionRecV1 {
  uint16_t rows[BOARD_ROWS];
  uint32_t moveOffset;
  uint16_t moveCount;
  int8_t curPiece;
  uint8_t crisisTier;
  uint8_t hasRolloutQ;
  uint8_t reserved0;
  uint16_t reserved1;
  uint32_t sourceGame;
  float vParentBellman;
};
static_assert(sizeof(OutOfTbTeacherDecisionRecV1) == 60,
              "OutOfTbTeacherDecisionRecV1 must be 60 bytes");

// Unified stationary Out-of-TB Teacher header (SRDIGT02, exact 88 bytes, zero padding).
struct OutOfTbTeacherHeaderV2 {
  char magic[8];                // [0..7] "SRDIGT02"
  uint32_t version;             // [8..11] 2
  uint32_t numDecisions;        // [12..15]
  uint32_t totalMoves;          // [16..19]
  uint32_t playMode;            // [20..23] PlayMode (0 = NextBox, 1 = NoNextBox)
  uint32_t level;               // [24..27] 18, 19, or 29
  uint32_t rngMode;             // [28..31] RngMode
  uint32_t discountMode;        // [32..35] DiscountMode
  uint32_t reactionTimeFrames;  // [36..39] 0 for NNB; 0..63 for NB RT
  uint32_t numDasBuckets;       // [40..43] 0 for NNB; 2 or 3 for NB RT
  uint32_t moveFlags;           // [44..47] 0 for NNB; TB_V4_MOVE_* for NB RT
  uint32_t dpadGapFrames;       // [48..51] 0 for NNB; 0..7 for NB RT
  uint32_t rotGapFrames;        // [52..55] 0 for NNB; 0..7 for NB RT
  uint32_t quicktapDelayFrames; // [56..59] 0 for NNB; 2..5 for NB RT
  uint32_t reserved0;           // [60..63] 0
  double gamma;                 // [64..71]
  uint64_t harvestSeed;         // [72..79]
  uint32_t rolloutHorizon;      // [80..83]
  uint32_t rolloutCount;        // [84..87]
};
static_assert(sizeof(OutOfTbTeacherHeaderV2) == 88, "OutOfTbTeacherHeaderV2 must be 88 bytes");
static_assert(offsetof(OutOfTbTeacherHeaderV2, gamma) == 64,
              "OutOfTbTeacherHeaderV2::gamma offset mismatch");
static_assert(offsetof(OutOfTbTeacherHeaderV2, harvestSeed) == 72,
              "OutOfTbTeacherHeaderV2::harvestSeed offset mismatch");
static_assert(offsetof(OutOfTbTeacherHeaderV2, rolloutHorizon) == 80,
              "OutOfTbTeacherHeaderV2::rolloutHorizon offset mismatch");

using OutOfTbTeacherHeader = OutOfTbTeacherHeaderV2;

// Unified stationary Out-of-TB Teacher decision record (SRDIGT02, exact 64 bytes = 1 cache line).
struct OutOfTbTeacherDecisionRec {
  uint16_t rows[BOARD_ROWS]; // [0..39] Raw 10-bit parent board rows
  uint32_t moveOffset;       // [40..43] Start index into OutOfTbTeacherMoveRec array
  uint16_t moveCount;        // [44..45] 1..MAX_PLACEMENTS / DAS_MAX_LOCK_MOVES
  int8_t curPiece;           // [46] 0..6
  int8_t nextPiece;          // [47] -1 for NNB; 0..6 for NB
  int8_t dasCharge;          // [48] 16 (DAS_MAX_CHARGE) for NNB; 0..16 for NB
  uint8_t crisisTier;        // [49] 1=allOut(TB2), 2=DoubleMiss(TB3), 3=TripleMiss
  uint8_t hasRolloutQ;       // [50] 0 or 1
  uint8_t reserved0;         // [51] 0
  uint16_t lines;            // [52..53] 0 for stationary; reserved for future FH
  uint16_t reserved1;        // [54..55] 0
  uint32_t sourceGame;       // [56..59] Originating game index (for disjoint train/val split)
  float vParentBellman;      // [60..63] Best Bellman Q at root (diagnostic)
};
static_assert(sizeof(OutOfTbTeacherDecisionRec) == 64,
              "OutOfTbTeacherDecisionRec must be 64 bytes");
static_assert(offsetof(OutOfTbTeacherDecisionRec, moveOffset) == 40,
              "OutOfTbTeacherDecisionRec::moveOffset offset mismatch");
static_assert(offsetof(OutOfTbTeacherDecisionRec, lines) == 52,
              "OutOfTbTeacherDecisionRec::lines offset mismatch");
static_assert(offsetof(OutOfTbTeacherDecisionRec, sourceGame) == 56,
              "OutOfTbTeacherDecisionRec::sourceGame offset mismatch");

// Unified Out-of-TB Teacher move record (SRDIGT02, exact 56 bytes, bit-identical layout to
// SRDIGT01).
struct OutOfTbTeacherMoveRec {
  uint16_t afterRows[BOARD_ROWS]; // [0..39] Raw 10-bit post-lock board rows
  uint8_t linesCleared;           // [40] 0..4
  uint8_t flags;                  // [41] OUT_OF_TB_MOVE_FLAG_*
  uint8_t endingDasBucket;        // [42] 0 for NNB; 0..K-1 for NB V_RT
  uint8_t reserved0;              // [43] 0
  float contBellman;              // [44..47] Bellman continuation target
  float qBellman;                 // [48..51] rew + dFac * contBellman
  float qRollout;                 // [52..55] TB-grounded paired rollout Q (NNB T3 optional)
};
static_assert(sizeof(OutOfTbTeacherMoveRec) == 56, "OutOfTbTeacherMoveRec must be 56 bytes");
static_assert(offsetof(OutOfTbTeacherMoveRec, endingDasBucket) == 42,
              "OutOfTbTeacherMoveRec::endingDasBucket offset mismatch");
static_assert(offsetof(OutOfTbTeacherMoveRec, contBellman) == 44,
              "OutOfTbTeacherMoveRec::contBellman offset mismatch");

struct OutOfTbTeacherDataset {
  OutOfTbTeacherHeaderV2 header{};
  std::vector<OutOfTbTeacherDecisionRec> decisions;
  std::vector<OutOfTbTeacherMoveRec> moves;
};

inline MoveSearchConfig
moveConfigFromOutOfTbTeacherHeader(const OutOfTbTeacherHeaderV2 &hdr) noexcept {
  MoveSearchConfig cfg{};
  cfg.gravity = getGravity20(static_cast<int>(hdr.level));
  cfg.reactionTime = static_cast<int>(hdr.reactionTimeFrames);
  cfg.dpadGapFrames = static_cast<int>(hdr.dpadGapFrames);
  cfg.rotGapFrames = static_cast<int>(hdr.rotGapFrames);
  cfg.quicktapDelayFrames = static_cast<int>(hdr.quicktapDelayFrames);
  unpackMoveSearchFlags(hdr.moveFlags, cfg);
  return cfg;
}

inline OutOfTbTeacherHeaderV2
makeOutOfTbTeacherHeaderNnb(uint32_t numDecisions, uint32_t totalMoves, int level, RngMode rngMode,
                            DiscountMode discountMode, double gamma, uint64_t harvestSeed,
                            uint32_t rolloutHorizon, uint32_t rolloutCount) noexcept {
  OutOfTbTeacherHeaderV2 hdr{};
  std::memcpy(hdr.magic, OUT_OF_TB_TEACHER_V2_MAGIC, sizeof(OUT_OF_TB_TEACHER_V2_MAGIC));
  hdr.version = OUT_OF_TB_TEACHER_V2_VERSION;
  hdr.numDecisions = numDecisions;
  hdr.totalMoves = totalMoves;
  hdr.playMode = static_cast<uint32_t>(PlayMode::NoNextBox);
  hdr.level = static_cast<uint32_t>(level);
  hdr.rngMode = static_cast<uint32_t>(rngMode);
  hdr.discountMode = static_cast<uint32_t>(discountMode);
  hdr.gamma = gamma;
  hdr.harvestSeed = harvestSeed;
  hdr.rolloutHorizon = rolloutHorizon;
  hdr.rolloutCount = rolloutCount;
  return hdr;
}

inline OutOfTbTeacherHeaderV2 makeOutOfTbTeacherHeaderRt(uint32_t numDecisions, uint32_t totalMoves,
                                                         const TablebaseHeaderV4 &tbHdr,
                                                         uint64_t harvestSeed) noexcept {
  OutOfTbTeacherHeaderV2 hdr{};
  std::memcpy(hdr.magic, OUT_OF_TB_TEACHER_V2_MAGIC, sizeof(OUT_OF_TB_TEACHER_V2_MAGIC));
  hdr.version = OUT_OF_TB_TEACHER_V2_VERSION;
  hdr.numDecisions = numDecisions;
  hdr.totalMoves = totalMoves;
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
  hdr.reserved0 = 0U;
  hdr.gamma = tbHdr.gamma;
  hdr.harvestSeed = harvestSeed;
  hdr.rolloutHorizon = 0U;
  hdr.rolloutCount = 0U;
  return hdr;
}

inline bool validateOutOfTbTeacherHeaderV2(const OutOfTbTeacherHeaderV2 &hdr, uint64_t fileBytes,
                                           std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (std::memcmp(hdr.magic, OUT_OF_TB_TEACHER_V2_MAGIC, sizeof(OUT_OF_TB_TEACHER_V2_MAGIC)) != 0) {
    return fail("Invalid SRDIGT02 magic");
  }
  if (hdr.version != OUT_OF_TB_TEACHER_V2_VERSION) {
    return fail("Unsupported SRDIGT02 version " + std::to_string(hdr.version));
  }
  if (hdr.numDecisions == 0U
      || static_cast<uint64_t>(hdr.numDecisions) > OUT_OF_TB_TEACHER_MAX_DECISIONS) {
    return fail("Invalid SRDIGT02 numDecisions " + std::to_string(hdr.numDecisions));
  }
  if (hdr.totalMoves == 0U || static_cast<uint64_t>(hdr.totalMoves) > OUT_OF_TB_TEACHER_MAX_MOVES) {
    return fail("Invalid SRDIGT02 totalMoves " + std::to_string(hdr.totalMoves));
  }
  if (hdr.playMode != static_cast<uint32_t>(PlayMode::NextBox)
      && hdr.playMode != static_cast<uint32_t>(PlayMode::NoNextBox)) {
    return fail("Invalid SRDIGT02 playMode " + std::to_string(hdr.playMode));
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    return fail("Invalid SRDIGT02 level " + std::to_string(hdr.level));
  }
  if (hdr.rngMode != static_cast<uint32_t>(RngMode::Uniform)
      && hdr.rngMode != static_cast<uint32_t>(RngMode::Nes)) {
    return fail("Invalid SRDIGT02 rngMode " + std::to_string(hdr.rngMode));
  }
  if (hdr.discountMode != static_cast<uint32_t>(DiscountMode::PerPiece)
      && hdr.discountMode != static_cast<uint32_t>(DiscountMode::PerLine)) {
    return fail("Invalid SRDIGT02 discountMode " + std::to_string(hdr.discountMode));
  }
  if (hdr.reserved0 != 0U) {
    return fail("Non-zero SRDIGT02 reserved0");
  }
  if (!validateRtMoveHeaderFields(static_cast<PlayMode>(hdr.playMode), hdr.reactionTimeFrames,
                                  hdr.numDasBuckets, hdr.moveFlags, hdr.dpadGapFrames,
                                  hdr.rotGapFrames, hdr.quicktapDelayFrames, "SRDIGT02", errOut)) {
    return false;
  }
  if (!std::isfinite(hdr.gamma) || !(hdr.gamma > 0.0 && hdr.gamma <= 1.0)) {
    return fail("Invalid SRDIGT02 gamma");
  }
  const uint64_t expectedBytes =
      sizeof(OutOfTbTeacherHeaderV2)
      + static_cast<uint64_t>(hdr.numDecisions) * sizeof(OutOfTbTeacherDecisionRec)
      + static_cast<uint64_t>(hdr.totalMoves) * sizeof(OutOfTbTeacherMoveRec);
  if (fileBytes != expectedBytes) {
    return fail("SRDIGT02 file size mismatch (got "
                + std::to_string(fileBytes)
                + ", expected "
                + std::to_string(expectedBytes)
                + ")");
  }
  return true;
}

inline bool validateOutOfTbTeacherHeaderV1(const OutOfTbTeacherHeaderV1 &hdr, uint64_t fileBytes,
                                           std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (std::memcmp(hdr.magic, OUT_OF_TB_TEACHER_V1_MAGIC, sizeof(OUT_OF_TB_TEACHER_V1_MAGIC)) != 0) {
    return fail("Invalid SRDIGT01 magic");
  }
  if (hdr.version != OUT_OF_TB_TEACHER_V1_VERSION) {
    return fail("Unsupported SRDIGT01 version " + std::to_string(hdr.version));
  }
  if (hdr.numDecisions == 0U
      || static_cast<uint64_t>(hdr.numDecisions) > OUT_OF_TB_TEACHER_MAX_DECISIONS) {
    return fail("Invalid SRDIGT01 numDecisions " + std::to_string(hdr.numDecisions));
  }
  if (hdr.totalMoves == 0U || static_cast<uint64_t>(hdr.totalMoves) > OUT_OF_TB_TEACHER_MAX_MOVES) {
    return fail("Invalid SRDIGT01 totalMoves " + std::to_string(hdr.totalMoves));
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    return fail("Invalid SRDIGT01 level " + std::to_string(hdr.level));
  }
  if (hdr.rngMode != static_cast<uint32_t>(RngMode::Uniform)
      && hdr.rngMode != static_cast<uint32_t>(RngMode::Nes)) {
    return fail("Invalid SRDIGT01 rngMode " + std::to_string(hdr.rngMode));
  }
  if (hdr.discountMode != static_cast<uint32_t>(DiscountMode::PerPiece)
      && hdr.discountMode != static_cast<uint32_t>(DiscountMode::PerLine)) {
    return fail("Invalid SRDIGT01 discountMode " + std::to_string(hdr.discountMode));
  }
  if (hdr.nnbMode != OUT_OF_TB_TEACHER_NNB_PIECE_MODE) {
    return fail("Unsupported SRDIGT01 nnbMode " + std::to_string(hdr.nnbMode) + " (expected 7)");
  }
  if (hdr.reserved0 != 0U) {
    return fail("Non-zero SRDIGT01 reserved0");
  }
  if (!std::isfinite(hdr.gamma) || !(hdr.gamma > 0.0 && hdr.gamma <= 1.0)) {
    return fail("Invalid SRDIGT01 gamma");
  }
  const uint64_t expectedBytes =
      sizeof(OutOfTbTeacherHeaderV1)
      + static_cast<uint64_t>(hdr.numDecisions) * sizeof(OutOfTbTeacherDecisionRecV1)
      + static_cast<uint64_t>(hdr.totalMoves) * sizeof(OutOfTbTeacherMoveRec);
  if (fileBytes != expectedBytes) {
    return fail("SRDIGT01 file size mismatch (got "
                + std::to_string(fileBytes)
                + ", expected "
                + std::to_string(expectedBytes)
                + ")");
  }
  return true;
}

inline bool validateOutOfTbTeacherRows(const uint16_t rows[BOARD_ROWS], const char *kind,
                                       size_t idx, std::string *errOut = nullptr) {
  for (int r = 0; r < BOARD_ROWS; ++r) {
    if ((rows[r] & ~FULL_ROW_MASK) != 0U) {
      if (errOut != nullptr) {
        *errOut = std::string("Invalid out-of-range row bits in SRDIGT ")
                  + kind
                  + " "
                  + std::to_string(idx)
                  + " row "
                  + std::to_string(r);
      }
      return false;
    }
    if (rows[r] == FULL_ROW_MASK) {
      if (errOut != nullptr) {
        *errOut = std::string("Invalid uncleared full row (0x3FF) in SRDIGT ")
                  + kind
                  + " "
                  + std::to_string(idx)
                  + " row "
                  + std::to_string(r);
      }
      return false;
    }
  }
  return true;
}

inline bool validateOutOfTbTeacherPayload(const OutOfTbTeacherHeaderV2 &hdr,
                                          const std::vector<OutOfTbTeacherDecisionRec> &decisions,
                                          const std::vector<OutOfTbTeacherMoveRec> &moves,
                                          std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (decisions.size() != static_cast<size_t>(hdr.numDecisions)) {
    return fail("SRDIGT02 decisions.size() does not match header numDecisions");
  }
  if (moves.size() != static_cast<size_t>(hdr.totalMoves)) {
    return fail("SRDIGT02 moves.size() does not match header totalMoves");
  }
  const PlayMode mode = static_cast<PlayMode>(hdr.playMode);
  const int maxMovesPerDec = (mode == PlayMode::NoNextBox) ? MAX_PLACEMENTS : DAS_MAX_LOCK_MOVES;
  uint64_t totalCounted = 0ULL;
  for (size_t i = 0; i < decisions.size(); ++i) {
    const auto &d = decisions[i];
    if (!validateOutOfTbTeacherRows(d.rows, "decision", i, errOut)) {
      return false;
    }
    if (d.curPiece < 0 || d.curPiece >= NUM_PIECES) {
      return fail("Invalid curPiece in SRDIGT02 decision " + std::to_string(i));
    }
    if (mode == PlayMode::NoNextBox) {
      if (d.nextPiece != -1) {
        return fail("Invalid nextPiece in NoNextBox SRDIGT02 decision "
                    + std::to_string(i)
                    + " (expected -1)");
      }
      if (d.dasCharge != static_cast<int8_t>(DAS_MAX_CHARGE)) {
        return fail("Invalid dasCharge in NoNextBox SRDIGT02 decision "
                    + std::to_string(i)
                    + " (expected 16)");
      }
    } else {
      if (d.nextPiece < 0 || d.nextPiece >= NUM_PIECES) {
        return fail("Invalid nextPiece in NextBox SRDIGT02 decision " + std::to_string(i));
      }
      if (d.dasCharge < 0 || d.dasCharge > static_cast<int8_t>(DAS_MAX_CHARGE)) {
        return fail("Invalid dasCharge in NextBox SRDIGT02 decision " + std::to_string(i));
      }
    }
    if (d.crisisTier < 1U || d.crisisTier > 3U) {
      return fail("Invalid crisisTier in SRDIGT02 decision " + std::to_string(i));
    }
    if (d.hasRolloutQ > 1U || d.reserved0 != 0U || d.lines != 0U || d.reserved1 != 0U) {
      return fail("Invalid flags/lines/reserved fields in SRDIGT02 decision " + std::to_string(i));
    }
    if (d.moveCount == 0U || static_cast<int>(d.moveCount) > maxMovesPerDec) {
      return fail("Invalid moveCount in SRDIGT02 decision " + std::to_string(i));
    }
    if (static_cast<uint64_t>(d.moveOffset) != totalCounted) {
      return fail("Non-contiguous moveOffset in SRDIGT02 decision " + std::to_string(i));
    }
    if (hdr.rolloutCount == 0U && d.hasRolloutQ != 0U) {
      return fail("SRDIGT02 decision "
                  + std::to_string(i)
                  + " sets hasRolloutQ=1 when header rolloutCount=0");
    }
    if (!std::isfinite(d.vParentBellman) || d.vParentBellman < 0.0f) {
      return fail("Invalid vParentBellman in SRDIGT02 decision " + std::to_string(i));
    }
    totalCounted += static_cast<uint64_t>(d.moveCount);
    if (totalCounted > static_cast<uint64_t>(moves.size())) {
      return fail("Out-of-bounds moveOffset/moveCount in SRDIGT02 decision " + std::to_string(i));
    }
  }
  if (totalCounted != static_cast<uint64_t>(moves.size())) {
    return fail("SRDIGT02 sum of moveCounts does not match totalMoves");
  }
  constexpr uint8_t validFlagMask =
      OUT_OF_TB_MOVE_FLAG_IN_TB | OUT_OF_TB_MOVE_FLAG_TERMINAL | OUT_OF_TB_MOVE_FLAG_SUPERVISED;
  for (size_t i = 0; i < moves.size(); ++i) {
    const auto &m = moves[i];
    if (!validateOutOfTbTeacherRows(m.afterRows, "move", i, errOut)) {
      return false;
    }
    if (m.linesCleared > 4U
        || (m.flags & static_cast<uint8_t>(~validFlagMask)) != 0U
        || m.reserved0 != 0U) {
      return fail("Invalid linesCleared/flags/reserved in SRDIGT02 move " + std::to_string(i));
    }
    if (mode == PlayMode::NoNextBox) {
      if (m.endingDasBucket != 0U) {
        return fail("Non-zero endingDasBucket in NoNextBox SRDIGT02 move " + std::to_string(i));
      }
    } else if (static_cast<uint32_t>(m.endingDasBucket) >= hdr.numDasBuckets) {
      return fail("Out-of-range endingDasBucket in NextBox SRDIGT02 move " + std::to_string(i));
    }
    if (!std::isfinite(m.contBellman)
        || m.contBellman < 0.0f
        || !std::isfinite(m.qBellman)
        || m.qBellman < 0.0f
        || !std::isfinite(m.qRollout)
        || m.qRollout < 0.0f) {
      return fail("Invalid non-finite or negative Bellman/rollout target in SRDIGT02 move "
                  + std::to_string(i));
    }
  }
  return true;
}

// Strict compatibility checks for training against a stationary SRTBV004 or SRTBN002 tablebase.
inline bool outOfTbTeacherHeaderMatchesRtTb(const OutOfTbTeacherHeaderV2 &hdr,
                                            const TablebaseHeaderV4 &tbHdr,
                                            std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (static_cast<PlayMode>(hdr.playMode) != PlayMode::NextBox) {
    return fail("--out-of-tb-teacher playMode is NoNextBox, but --tb is NextBox SRTBV004");
  }
  if (hdr.level != tbHdr.level) {
    return fail("--out-of-tb-teacher level ("
                + std::to_string(hdr.level)
                + ") does not match --tb level ("
                + std::to_string(tbHdr.level)
                + ")");
  }
  if (hdr.rngMode != tbHdr.rngMode) {
    return fail("--out-of-tb-teacher rngMode does not match --tb rngMode");
  }
  const uint32_t tbDiscMode = static_cast<uint32_t>(
      ((tbHdr.flags & TB_FLAG_DISCOUNT_PER_LINE) != 0U) ? DiscountMode::PerLine
                                                        : DiscountMode::PerPiece);
  if (hdr.discountMode != tbDiscMode) {
    return fail("--out-of-tb-teacher discountMode does not match --tb discountMode");
  }
  if (std::abs(hdr.gamma - tbHdr.gamma) > 1e-12) {
    return fail("--out-of-tb-teacher gamma does not match --tb gamma");
  }
  if (hdr.numDasBuckets != tbHdr.numDasBuckets) {
    return fail("--out-of-tb-teacher numDasBuckets ("
                + std::to_string(hdr.numDasBuckets)
                + ") does not match --tb numDasBuckets ("
                + std::to_string(tbHdr.numDasBuckets)
                + ")");
  }
  if (moveConfigFromOutOfTbTeacherHeader(hdr) != moveConfigFromHeaderV4(tbHdr)) {
    return fail(
        "--out-of-tb-teacher move-search config (rt/flags/gaps) does not match --tb SRTBV004");
  }
  return true;
}

inline bool outOfTbTeacherHeaderMatchesNnbTb(const OutOfTbTeacherHeaderV2 &hdr,
                                             const NnbTablebaseHeader &tbHdr,
                                             std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (static_cast<PlayMode>(hdr.playMode) != PlayMode::NoNextBox) {
    return fail("--out-of-tb-teacher playMode is NextBox, but --tb is NoNextBox SRTBN002");
  }
  if (hdr.level != tbHdr.level) {
    return fail("--out-of-tb-teacher level ("
                + std::to_string(hdr.level)
                + ") does not match --tb level ("
                + std::to_string(tbHdr.level)
                + ")");
  }
  if (hdr.rngMode != tbHdr.rngMode) {
    return fail("--out-of-tb-teacher rngMode does not match --tb rngMode");
  }
  const uint32_t tbDiscMode = static_cast<uint32_t>(
      ((tbHdr.flags & TB_FLAG_DISCOUNT_PER_LINE) != 0U) ? DiscountMode::PerLine
                                                        : DiscountMode::PerPiece);
  if (hdr.discountMode != tbDiscMode) {
    return fail("--out-of-tb-teacher discountMode does not match --tb discountMode");
  }
  if (std::abs(hdr.gamma - tbHdr.gamma) > 1e-12) {
    return fail("--out-of-tb-teacher gamma does not match --tb gamma");
  }
  return true;
}

inline bool writeOutOfTbTeacherDataset(const std::string &path, const OutOfTbTeacherDataset &ds,
                                       std::string *errOut = nullptr) {
  const uint64_t expectedBytes =
      sizeof(OutOfTbTeacherHeaderV2)
      + static_cast<uint64_t>(ds.header.numDecisions) * sizeof(OutOfTbTeacherDecisionRec)
      + static_cast<uint64_t>(ds.header.totalMoves) * sizeof(OutOfTbTeacherMoveRec);
  if (!validateOutOfTbTeacherHeaderV2(ds.header, expectedBytes, errOut)) {
    return false;
  }
  if (!validateOutOfTbTeacherPayload(ds.header, ds.decisions, ds.moves, errOut)) {
    return false;
  }
  return detail::writeFileAtomically(
      path,
      [&](std::ofstream &out, const std::string &tmpPath, std::string *err) {
        out.write(reinterpret_cast<const char *>(&ds.header), sizeof(ds.header));
        out.write(
            reinterpret_cast<const char *>(ds.decisions.data()),
            static_cast<std::streamsize>(ds.decisions.size() * sizeof(OutOfTbTeacherDecisionRec)));
        out.write(reinterpret_cast<const char *>(ds.moves.data()),
                  static_cast<std::streamsize>(ds.moves.size() * sizeof(OutOfTbTeacherMoveRec)));
        if (!out.good()) {
          if (err != nullptr) {
            *err = "Write error while saving SRDIGT02: " + tmpPath;
          }
          return false;
        }
        return true;
      },
      "SRDIGT02", errOut);
}

// Loads SRDIGT02 or legacy SRDIGT01 (strictly rejecting nnbMode != 7U) into unified
// OutOfTbTeacherDataset. Transactional: leaves dsOut untouched on any validation or I/O error.
inline bool loadOutOfTbTeacherDataset(const std::string &path, OutOfTbTeacherDataset &dsOut,
                                      std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  std::error_code ec;
  const uint64_t fileBytes = std::filesystem::file_size(path, ec);
  if (ec || fileBytes < 8ULL) {
    return fail("Cannot read SRDIGT file or truncated magic: " + path);
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return fail("Failed opening SRDIGT file: " + path);
  }
  char magic[8] = {};
  in.read(magic, sizeof(magic));
  if (!in.good()) {
    return fail("Failed reading SRDIGT magic: " + path);
  }
  in.seekg(0, std::ios::beg);

  if (std::memcmp(magic, OUT_OF_TB_TEACHER_V2_MAGIC, sizeof(OUT_OF_TB_TEACHER_V2_MAGIC)) == 0) {
    if (fileBytes < sizeof(OutOfTbTeacherHeaderV2)) {
      return fail("Truncated SRDIGT02 header: " + path);
    }
    OutOfTbTeacherDataset tmp{};
    in.read(reinterpret_cast<char *>(&tmp.header), sizeof(tmp.header));
    if (!in.good()) {
      return fail("Failed reading SRDIGT02 header: " + path);
    }
    std::string hdrErr;
    if (!validateOutOfTbTeacherHeaderV2(tmp.header, fileBytes, &hdrErr)) {
      return fail(hdrErr + " (" + path + ")");
    }
    tmp.decisions.resize(static_cast<size_t>(tmp.header.numDecisions));
    tmp.moves.resize(static_cast<size_t>(tmp.header.totalMoves));
    in.read(reinterpret_cast<char *>(tmp.decisions.data()),
            static_cast<std::streamsize>(tmp.decisions.size() * sizeof(OutOfTbTeacherDecisionRec)));
    in.read(reinterpret_cast<char *>(tmp.moves.data()),
            static_cast<std::streamsize>(tmp.moves.size() * sizeof(OutOfTbTeacherMoveRec)));
    if (!in.good()) {
      return fail("Failed reading SRDIGT02 payload: " + path);
    }
    std::string payErr;
    if (!validateOutOfTbTeacherPayload(tmp.header, tmp.decisions, tmp.moves, &payErr)) {
      return fail(payErr + " (" + path + ")");
    }
    dsOut = std::move(tmp);
    return true;
  }

  if (std::memcmp(magic, OUT_OF_TB_TEACHER_V1_MAGIC, sizeof(OUT_OF_TB_TEACHER_V1_MAGIC)) == 0) {
    if (fileBytes < sizeof(OutOfTbTeacherHeaderV1)) {
      return fail("Truncated SRDIGT01 header: " + path);
    }
    OutOfTbTeacherHeaderV1 v1Hdr{};
    in.read(reinterpret_cast<char *>(&v1Hdr), sizeof(v1Hdr));
    if (!in.good()) {
      return fail("Failed reading SRDIGT01 header: " + path);
    }
    std::string hdrErr;
    if (!validateOutOfTbTeacherHeaderV1(v1Hdr, fileBytes, &hdrErr)) {
      return fail(hdrErr + " (" + path + ")");
    }
    std::vector<OutOfTbTeacherDecisionRecV1> v1Decs(static_cast<size_t>(v1Hdr.numDecisions));
    OutOfTbTeacherDataset tmp{};
    tmp.header = makeOutOfTbTeacherHeaderNnb(
        v1Hdr.numDecisions, v1Hdr.totalMoves, static_cast<int>(v1Hdr.level),
        static_cast<RngMode>(v1Hdr.rngMode), static_cast<DiscountMode>(v1Hdr.discountMode),
        v1Hdr.gamma, v1Hdr.harvestSeed, v1Hdr.rolloutHorizon, v1Hdr.rolloutCount);
    tmp.moves.resize(static_cast<size_t>(v1Hdr.totalMoves));
    in.read(reinterpret_cast<char *>(v1Decs.data()),
            static_cast<std::streamsize>(v1Decs.size() * sizeof(OutOfTbTeacherDecisionRecV1)));
    in.read(reinterpret_cast<char *>(tmp.moves.data()),
            static_cast<std::streamsize>(tmp.moves.size() * sizeof(OutOfTbTeacherMoveRec)));
    if (!in.good()) {
      return fail("Failed reading SRDIGT01 payload: " + path);
    }
    tmp.decisions.resize(v1Decs.size());
    for (size_t i = 0; i < v1Decs.size(); ++i) {
      const auto &src = v1Decs[i];
      if (src.reserved0 != 0U || src.reserved1 != 0U) {
        return fail("Invalid reserved fields in SRDIGT01 decision "
                    + std::to_string(i)
                    + " ("
                    + path
                    + ")");
      }
      OutOfTbTeacherDecisionRec dst{};
      std::memcpy(dst.rows, src.rows, sizeof(dst.rows));
      dst.moveOffset = src.moveOffset;
      dst.moveCount = src.moveCount;
      dst.curPiece = src.curPiece;
      dst.nextPiece = -1;
      dst.dasCharge = static_cast<int8_t>(DAS_MAX_CHARGE);
      dst.crisisTier = src.crisisTier;
      dst.hasRolloutQ = src.hasRolloutQ;
      dst.reserved0 = 0U;
      dst.lines = 0U;
      dst.reserved1 = 0U;
      dst.sourceGame = src.sourceGame;
      dst.vParentBellman = src.vParentBellman;
      tmp.decisions[i] = dst;
    }
    std::string payErr;
    if (!validateOutOfTbTeacherPayload(tmp.header, tmp.decisions, tmp.moves, &payErr)) {
      return fail(payErr + " (" + path + ")");
    }
    dsOut = std::move(tmp);
    return true;
  }

  return fail("Invalid SRDIGT magic (expected SRDIGT02 or SRDIGT01): " + path);
}

// ---------------- Exact Reaction-Time Phantom-Collapsed Bellman Teacher Labeling ----------------

// Per-worker reusable heap scratch for labelDecisionRtBellman20 (zero per-decision allocations).
struct RtBellmanLabelScratch {
  struct MoveTmp {
    double contGrounded = 0.0;
    double contUnmargined = 0.0;
    bool fixed = false;
  };
  struct ScreenCand {
    double score = 0.0;
    int idx = 0;
  };

  std::unique_ptr<RtDecisionWorkspace> ws1 = std::make_unique<RtDecisionWorkspace>();
  std::unique_ptr<RtDecisionWorkspace> ws2 = std::make_unique<RtDecisionWorkspace>();
  std::unique_ptr<RtDecisionWorkspace> ws3 = std::make_unique<RtDecisionWorkspace>();
  std::vector<int> bestBucket1 = std::vector<int>(DAS_MAX_LOCK_MOVES, 0);
  std::vector<MoveTmp> tmp1 = std::vector<MoveTmp>(DAS_MAX_LOCK_MOVES);
  std::vector<std::array<uint16_t, BOARD_ROWS>> afterRows2 =
      std::vector<std::array<uint16_t, BOARD_ROWS>>(DAS_MAX_LOCK_MOVES);
  std::vector<uint8_t> lc2 = std::vector<uint8_t>(DAS_MAX_LOCK_MOVES, 0U);
  std::vector<uint8_t> bucketMask2 = std::vector<uint8_t>(DAS_MAX_LOCK_MOVES, 0U);
  std::vector<uint8_t> bestBucket2 = std::vector<uint8_t>(DAS_MAX_LOCK_MOVES, 0U);
  std::vector<double> q2G =
      std::vector<double>(static_cast<size_t>(DAS_MAX_LOCK_MOVES) * MAX_RT_VALUES_PER_BOARD, 0.0);
  std::vector<double> q2U =
      std::vector<double>(static_cast<size_t>(DAS_MAX_LOCK_MOVES) * MAX_RT_VALUES_PER_BOARD, 0.0);
  std::vector<double> q3G = std::vector<double>(
      static_cast<size_t>(RtDecisionWorkspace::MAX_CELLS) * MAX_RT_VALUES_PER_BOARD, 0.0);
  std::vector<double> q3U = std::vector<double>(
      static_cast<size_t>(RtDecisionWorkspace::MAX_CELLS) * MAX_RT_VALUES_PER_BOARD, 0.0);
  std::vector<ScreenCand> outCells2;

  RtBellmanLabelScratch() { outCells2.reserve(DAS_MAX_LOCK_MOVES); }
};

namespace detail {

inline void computeBucketMasksForCells(const RtDecisionWorkspace &ws, int numBuckets,
                                       uint8_t *maskOut, uint8_t *bestBucketOut) noexcept {
  const int nCells = ws.numCells();
  for (int i = 0; i < nCells; ++i) {
    maskOut[i] = 0U;
    bestBucketOut[i] = 0U;
  }
  const DasRtSearchResult &sr = ws.result(0);
  for (int e = 0; e < sr.numEarlyMoves; ++e) {
    const int cl = ws.localCellOf(0, sr.earlyMoves[e].cellIdx);
    const int kb = dasChargeToBucket(sr.earlyMoves[e].dasAfter, numBuckets);
    maskOut[cl] = static_cast<uint8_t>(maskOut[cl] | (1U << kb));
    if (static_cast<uint8_t>(kb) > bestBucketOut[cl]) {
      bestBucketOut[cl] = static_cast<uint8_t>(kb);
    }
  }
  const int totalAdjEdges = sr.adjMoveOffset[sr.numAdjStates];
  for (int e = 0; e < totalAdjEdges; ++e) {
    const int cl = ws.localCellOf(0, sr.adjEdges[e].cellIdx);
    const int kb = dasChargeToBucket(sr.adjEdges[e].dasAfter, numBuckets);
    maskOut[cl] = static_cast<uint8_t>(maskOut[cl] | (1U << kb));
    if (static_cast<uint8_t>(kb) > bestBucketOut[cl]) {
      bestBucketOut[cl] = static_cast<uint8_t>(kb);
    }
  }
}

// Evaluates a single RT leaf board against authoritative `rtTb` first, falling back to frozen
// teacher `nn` (computing both margined `qG` and unmargined `qU` continuations with exact spawn
// gating per piece). Returns true iff the leaf landed in `rtTb`.
template <typename RtTbType>
inline bool evalRtBellmanLeaf20(const uint16_t afterRows[BOARD_ROWS], int startRow, uint8_t lc,
                                int K, const StepDiscountTable20 &disc, const RtTbType &rtTb,
                                const TinyDasNet &nn, double clampedMargin, double *qGOut,
                                double *qUOut) noexcept {
  const int vpb = NUM_PIECES * K;
  const double rew = REWARD_NORM_TETRIS[lc];
  const double dFac = disc.f[lc];
  BoardKey ak{};
  float tbRow[MAX_RT_VALUES_PER_BOARD];
  if (encodeBoardKey(afterRows, ak, startRow) && rtTb.lookup(ak, tbRow)) {
    for (int o = 0; o < vpb; ++o) {
      const double q = rew + dFac * std::max(0.0, static_cast<double>(tbRow[o]));
      qGOut[o] = q;
      qUOut[o] = q;
    }
    return true;
  }

  float nnRow[MAX_RT_VALUES_PER_BOARD];
  evalNnRtRow(nn, afterRows, K, nnRow);
  const bool topClear = ((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U;
  const Board20 bAfter = topClear ? Board20::empty() : Board20::fromRows(afterRows);
  for (int p = 0; p < NUM_PIECES; ++p) {
    const bool canSpawn = topClear || !collides20(bAfter, p, SPAWN_COL, PIECES_20[p].initialY, 0);
    for (int kb = 0; kb < K; ++kb) {
      const int o = rtValueIndex(p, kb, K);
      if (!canSpawn) {
        qGOut[o] = rew;
        qUOut[o] = rew;
        continue;
      }
      const double raw = static_cast<double>(nnRow[o]);
      const double uUnm = (std::isfinite(raw) && raw > 0.0) ? raw : 0.0;
      const double uGnd = (std::isfinite(raw) && raw > clampedMargin) ? (raw - clampedMargin) : 0.0;
      qUOut[o] = rew + dFac * uUnm;
      qGOut[o] = rew + dFac * uGnd;
    }
  }
  return false;
}

} // namespace detail

// Labels every unique ply-1 lock cell of an NB RT crisis decision `(board, curPiece, nextPiece,
// dasCharge)` using the exact `RtDecisionWorkspace` phantom-collapsed RT Bellman operator grounded
// in authoritative `rtTb` + frozen teacher `nn`:
//   - Emits exactly 1 OutOfTbTeacherMoveRec per unique ply-1 cell with endingDasBucket =
//     bestBucketForCell[i].
//   - Tier 1 (or tier2Ply3K2 == 0): exact 1-step RT Bellman from `(b', nextPiece,
//     dasBucketRepresentativeCharge(endingDasBucket, K))`.
//   - Tier 2 & Tier 3 (tier2Ply3K2 >= 1): depth-consistent 2-step RT beam Bellman — keeps all
//     in-TB ply-2 cells plus the top-`k2` out-of-TB ply-2 cells globally (guaranteeing >= 1
//     unmasked cell when nCells2 >= 1), expands ALL reachable ending buckets in `bucketMask2[j]`
//     per kept cell via a single multi-DAS `ws3.search` per `p3 in 0..6`, and masks all unexpanded
//     out-of-TB ply-2 cells with finite negative sentinel `OUT_OF_TB_RT_BEAM_MASK_SENTINEL`
//     (-1e30).
//   - Applies `outMargin` uniformly across the entire decision: if ANY ply-1 cell hits a TB leaf
//     (ply-1 direct, ply-2 on T1, or ply-2/ply-3 on T2/T3), all OUT leaves of all sibling ply-1
//     cells are margined; otherwise all siblings are evaluated unmargined (`max(0, V_nn)`).
template <typename RtTbType>
inline bool labelDecisionRtBellman20(const Board20 &board, int curPiece, int nextPiece,
                                     int dasCharge, uint8_t crisisTier, uint32_t sourceGame,
                                     const RtTbType &rtTb, const TinyDasNet &nn,
                                     const DasRtMoveTables &tables, double outMargin,
                                     int tier2Ply3K2, RtBellmanLabelScratch &sc,
                                     OutOfTbTeacherDecisionRec &recOut,
                                     std::vector<OutOfTbTeacherMoveRec> &movesOut) {
  recOut = {};
  movesOut.clear();
  if (!rtTb.isLoaded()
      || curPiece < 0
      || curPiece >= NUM_PIECES
      || nextPiece < 0
      || nextPiece >= NUM_PIECES
      || dasCharge < 0
      || dasCharge > DAS_MAX_CHARGE
      || crisisTier < 1U
      || crisisTier > 3U) {
    return false;
  }
  const int K = rtTb.numDasBuckets();
  if (!isValidDasBucketCount(K) || !nnSupportsDasBuckets(nn, K) || nn.isHorizonNormalized) {
    return false;
  }
  const int vpb = NUM_PIECES * K;
  const RngMode rngMode = rtTb.rngMode();
  const StepDiscountTable20 disc = StepDiscountTable20::make(rtTb.gamma(), rtTb.discountMode());
  const auto transProb = detail::buildTransitionProbMatrix(rngMode);
  const double clampedMargin = std::isfinite(outMargin) ? std::max(0.0, outMargin) : 0.0;
  const bool distinctMarginPass = (clampedMargin > 0.0);
  const bool use2Step = (crisisTier >= 2U && tier2Ply3K2 > 0);

  RtDecisionWorkspace &ws1 = *sc.ws1;
  RtDecisionWorkspace &ws2 = *sc.ws2;
  RtDecisionWorkspace &ws3 = *sc.ws3;

  ws1.search(tables, board, curPiece, &dasCharge, 1, /*forceZeroRt=*/false);
  const int nCells1 = ws1.numCells();
  if (nCells1 <= 0 || nCells1 > DAS_MAX_LOCK_MOVES) {
    return false;
  }

  detail::computeBestBucketForCells(ws1, K, sc.bestBucket1.data());

  std::memcpy(recOut.rows, board.rows(), sizeof(recOut.rows));
  recOut.moveOffset = 0U;
  recOut.moveCount = static_cast<uint16_t>(nCells1);
  recOut.curPiece = static_cast<int8_t>(curPiece);
  recOut.nextPiece = static_cast<int8_t>(nextPiece);
  recOut.dasCharge = static_cast<int8_t>(dasCharge);
  recOut.crisisTier = crisisTier;
  recOut.hasRolloutQ = 0U;
  recOut.reserved0 = 0U;
  recOut.lines = 0U;
  recOut.reserved1 = 0U;
  recOut.sourceGame = sourceGame;
  movesOut.assign(static_cast<size_t>(nCells1), OutOfTbTeacherMoveRec{});

  bool anyDecisionHitTb = false;
  uint16_t after1[BOARD_ROWS];
  uint16_t after3[BOARD_ROWS];
  float tbRow1[MAX_RT_VALUES_PER_BOARD];

  auto collapseWs2 = [&](int nCells2, const std::vector<double> &qBuf) noexcept -> double {
    for (int j = 0; j < nCells2; ++j) {
      std::memcpy(ws2.q(j), &qBuf[static_cast<size_t>(j) * MAX_RT_VALUES_PER_BOARD],
                  static_cast<size_t>(vpb) * sizeof(double));
    }
    const RtDecisionWorkspace::Choice ch =
        ws2.chooseAction(0, K, transProb[static_cast<size_t>(nextPiece)]);
    if (!ch.any) {
      return 0.0;
    }
    assert(ch.value > -1e20);
    return std::max(0.0, ch.value);
  };

  auto collapseWs3 = [&](int nCells3, const std::vector<double> &qBuf, int p3,
                         const int *startBuckets, int numStarts3, double rew2, double dFac2,
                         double *q2Dst) noexcept {
    for (int m = 0; m < nCells3; ++m) {
      std::memcpy(ws3.q(m), &qBuf[static_cast<size_t>(m) * MAX_RT_VALUES_PER_BOARD],
                  static_cast<size_t>(vpb) * sizeof(double));
    }
    for (int s = 0; s < numStarts3; ++s) {
      const RtDecisionWorkspace::Choice ch3 =
          ws3.chooseAction(s, K, transProb[static_cast<size_t>(p3)]);
      const double v3 = ch3.any ? std::max(0.0, ch3.value) : 0.0;
      q2Dst[rtValueIndex(p3, startBuckets[s], K)] = rew2 + dFac2 * v3;
    }
  };

  for (int i = 0; i < nCells1; ++i) {
    const uint8_t lc1 = ws1.computeAfterRows(board, curPiece, i, after1);
    const int endingBucket1 = sc.bestBucket1[static_cast<size_t>(i)];
    const int sr1 = (lc1 == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                      static_cast<int>(ws1.cell(i).y)))
                               : 0;
    OutOfTbTeacherMoveRec &mr = movesOut[static_cast<size_t>(i)];
    std::memcpy(mr.afterRows, after1, sizeof(mr.afterRows));
    mr.linesCleared = lc1;
    mr.endingDasBucket = static_cast<uint8_t>(endingBucket1);
    mr.reserved0 = 0U;

    BoardKey ak1{};
    if (encodeBoardKey(after1, ak1, sr1) && rtTb.lookup(ak1, tbRow1)) {
      const double cont =
          std::max(0.0, static_cast<double>(tbRow1[rtValueIndex(nextPiece, endingBucket1, K)]));
      mr.flags = OUT_OF_TB_MOVE_FLAG_IN_TB | OUT_OF_TB_MOVE_FLAG_SUPERVISED;
      sc.tmp1[static_cast<size_t>(i)] = {cont, cont, true};
      anyDecisionHitTb = true;
      continue;
    }

    const Board20 b1 = Board20::fromRows(after1);
    const int repDas2 = dasBucketRepresentativeCharge(endingBucket1, K);
    ws2.search(tables, b1, nextPiece, &repDas2, 1, /*forceZeroRt=*/false);
    const int nCells2 = ws2.numCells();
    if (nCells2 <= 0) {
      mr.flags = OUT_OF_TB_MOVE_FLAG_TERMINAL | OUT_OF_TB_MOVE_FLAG_SUPERVISED;
      sc.tmp1[static_cast<size_t>(i)] = {0.0, 0.0, true};
      continue;
    }
    assert(nCells2 <= DAS_MAX_LOCK_MOVES);
    if (nCells2 > DAS_MAX_LOCK_MOVES) {
      return false;
    }

    mr.flags = OUT_OF_TB_MOVE_FLAG_SUPERVISED;

    if (!use2Step) {
      // Exact 1-step phantom-collapsed RT Bellman over ply-2 cells.
      for (int j = 0; j < nCells2; ++j) {
        auto &after2 = sc.afterRows2[static_cast<size_t>(j)];
        const uint8_t lc2 = ws2.computeAfterRows(b1, nextPiece, j, after2.data());
        const int sr2 = (lc2 == 0) ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                          static_cast<int>(ws2.cell(j).y)))
                                   : 0;
        double *qG = &sc.q2G[static_cast<size_t>(j) * MAX_RT_VALUES_PER_BOARD];
        double *qU = &sc.q2U[static_cast<size_t>(j) * MAX_RT_VALUES_PER_BOARD];
        if (detail::evalRtBellmanLeaf20(after2.data(), sr2, lc2, K, disc, rtTb, nn, clampedMargin,
                                        qG, qU)) {
          anyDecisionHitTb = true;
        }
      }
      const double contG = collapseWs2(nCells2, sc.q2G);
      const double contU =
          (distinctMarginPass && !anyDecisionHitTb) ? collapseWs2(nCells2, sc.q2U) : contG;
      sc.tmp1[static_cast<size_t>(i)] = {contG, contU, false};
      continue;
    }

    // Depth-consistent 2-step RT beam Bellman:
    //   1. Keep all in-TB ply-2 cells at exact V_RT.
    //   2. Rank all out-of-TB ply-2 cells globally and mask unexpanded cells with -1e30.
    //   3. Expand top-k2 out-of-TB ply-2 cells across ALL reachable ending buckets kb2 in
    //      bucketMask2[j] using one multi-DAS ws3.search per p3 in 0..6.
    detail::computeBucketMasksForCells(ws2, K, sc.bucketMask2.data(), sc.bestBucket2.data());
    sc.outCells2.clear();

    for (int j = 0; j < nCells2; ++j) {
      auto &after2 = sc.afterRows2[static_cast<size_t>(j)];
      const uint8_t lc2 = ws2.computeAfterRows(b1, nextPiece, j, after2.data());
      sc.lc2[static_cast<size_t>(j)] = lc2;
      const double rew2 = REWARD_NORM_TETRIS[lc2];
      const double dFac2 = disc.f[lc2];
      const int sr2 = (lc2 == 0) ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                        static_cast<int>(ws2.cell(j).y)))
                                 : 0;
      double *qG = &sc.q2G[static_cast<size_t>(j) * MAX_RT_VALUES_PER_BOARD];
      double *qU = &sc.q2U[static_cast<size_t>(j) * MAX_RT_VALUES_PER_BOARD];

      BoardKey ak2{};
      float tbRow2[MAX_RT_VALUES_PER_BOARD];
      if (encodeBoardKey(after2.data(), ak2, sr2) && rtTb.lookup(ak2, tbRow2)) {
        anyDecisionHitTb = true;
        for (int o = 0; o < vpb; ++o) {
          const double q = rew2 + dFac2 * std::max(0.0, static_cast<double>(tbRow2[o]));
          qG[o] = q;
          qU[o] = q;
        }
      } else {
        for (int o = 0; o < vpb; ++o) {
          qG[o] = OUT_OF_TB_RT_BEAM_MASK_SENTINEL;
          qU[o] = OUT_OF_TB_RT_BEAM_MASK_SENTINEL;
        }
        const int bestKb2 = static_cast<int>(sc.bestBucket2[static_cast<size_t>(j)]);
        const double sc2 =
            rew2
            + dFac2 * evalNnNextPieceExpectedRt(nn, after2.data(), rngMode, nextPiece, bestKb2, K);
        sc.outCells2.push_back({sc2, j});
      }
    }

    if (!sc.outCells2.empty()) {
      const int keep2 =
          std::min<int>(static_cast<int>(sc.outCells2.size()), std::max(1, tier2Ply3K2));
      auto cmpScreen = [](const RtBellmanLabelScratch::ScreenCand &a,
                          const RtBellmanLabelScratch::ScreenCand &b) noexcept {
        return (a.score != b.score) ? (a.score > b.score) : (a.idx < b.idx);
      };
      if (keep2 < static_cast<int>(sc.outCells2.size())) {
        std::partial_sort(sc.outCells2.begin(), sc.outCells2.begin() + keep2, sc.outCells2.end(),
                          cmpScreen);
      } else {
        std::sort(sc.outCells2.begin(), sc.outCells2.end(), cmpScreen);
      }

      for (int cj = 0; cj < keep2; ++cj) {
        const int j = sc.outCells2[static_cast<size_t>(cj)].idx;
        const uint8_t lc2 = sc.lc2[static_cast<size_t>(j)];
        const double rew2 = REWARD_NORM_TETRIS[lc2];
        const double dFac2 = disc.f[lc2];
        const uint8_t mask2 = sc.bucketMask2[static_cast<size_t>(j)];
        double *q2G = &sc.q2G[static_cast<size_t>(j) * MAX_RT_VALUES_PER_BOARD];
        double *q2U = &sc.q2U[static_cast<size_t>(j) * MAX_RT_VALUES_PER_BOARD];
        for (int o = 0; o < vpb; ++o) {
          q2G[o] = rew2;
          q2U[o] = rew2;
        }

        int startBuckets[MAX_DAS_BUCKETS];
        int startDas3[MAX_DAS_BUCKETS];
        int numStarts3 = 0;
        for (int kb2 = 0; kb2 < K; ++kb2) {
          if (((mask2 >> kb2) & 1U) != 0U) {
            startBuckets[numStarts3] = kb2;
            startDas3[numStarts3] = dasBucketRepresentativeCharge(kb2, K);
            ++numStarts3;
          }
        }
        if (numStarts3 == 0 || dFac2 == 0.0) {
          continue;
        }

        const Board20 b2 = Board20::fromRows(sc.afterRows2[static_cast<size_t>(j)].data());
        for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
          if (transProb[static_cast<size_t>(nextPiece)][static_cast<size_t>(p3)] <= 0.0) {
            continue;
          }
          ws3.search(tables, b2, p3, startDas3, numStarts3, /*forceZeroRt=*/false);
          const int nCells3 = ws3.numCells();
          if (nCells3 <= 0) {
            continue;
          }
          for (int m = 0; m < nCells3; ++m) {
            const uint8_t lc3 = ws3.computeAfterRows(b2, p3, m, after3);
            const int sr3 = (lc3 == 0) ? std::max(0, std::min(static_cast<int>(b2.topNonEmptyRow),
                                                              static_cast<int>(ws3.cell(m).y)))
                                       : 0;
            double *q3G = &sc.q3G[static_cast<size_t>(m) * MAX_RT_VALUES_PER_BOARD];
            double *q3U = &sc.q3U[static_cast<size_t>(m) * MAX_RT_VALUES_PER_BOARD];
            if (detail::evalRtBellmanLeaf20(after3, sr3, lc3, K, disc, rtTb, nn, clampedMargin, q3G,
                                            q3U)) {
              anyDecisionHitTb = true;
            }
          }

          collapseWs3(nCells3, sc.q3G, p3, startBuckets, numStarts3, rew2, dFac2, q2G);
          if (distinctMarginPass && !anyDecisionHitTb) {
            collapseWs3(nCells3, sc.q3U, p3, startBuckets, numStarts3, rew2, dFac2, q2U);
          } else {
            for (int s = 0; s < numStarts3; ++s) {
              const int o = rtValueIndex(p3, startBuckets[s], K);
              q2U[o] = q2G[o];
            }
          }
        }
      }
    }

    const double contG = collapseWs2(nCells2, sc.q2G);
    const double contU =
        (distinctMarginPass && !anyDecisionHitTb) ? collapseWs2(nCells2, sc.q2U) : contG;
    sc.tmp1[static_cast<size_t>(i)] = {contG, contU, false};
  }

  // Apply decision-wide uniform outMargin across all sibling ply-1 moves.
  float bestBellmanQ = 0.0f;
  for (int i = 0; i < nCells1; ++i) {
    OutOfTbTeacherMoveRec &mr = movesOut[static_cast<size_t>(i)];
    const double rew1 = REWARD_NORM_TETRIS[mr.linesCleared];
    const double dFac1 = disc.f[mr.linesCleared];
    const auto &tm = sc.tmp1[static_cast<size_t>(i)];
    const double cont =
        tm.fixed ? tm.contGrounded : (anyDecisionHitTb ? tm.contGrounded : tm.contUnmargined);
    mr.contBellman = static_cast<float>(std::max(0.0, cont));
    mr.qBellman = static_cast<float>(std::max(0.0, rew1 + dFac1 * cont));
    mr.qRollout = 0.0f;
    if (i == 0 || mr.qBellman > bestBellmanQ) {
      bestBellmanQ = mr.qBellman;
    }
  }
  recOut.vParentBellman = bestBellmanQ;
  return true;
}

// ---------------- Conversion to LabeledDecision20 & Tiered OutOfTbVal Evaluation ----------------

struct OutOfTbTeacherSplitStats {
  size_t trainCount = 0;
  size_t valCount = 0;
  size_t tierCounts[4] = {}; // 1..3
  size_t rolloutRankedCount = 0;
  size_t totalSupervisedChildren = 0;
};

// Converts a frozen SRDIGT02 (or upgraded SRDIGT01) dataset into game-disjoint train and
// validation LabeledDecision20 splits for either PlayMode::NextBox (V_RT) or PlayMode::NoNextBox.
// Sets mv.outIdx = (NoNextBox ? curPiece : rtValueIndex(nextPiece, endingDasBucket, K)),
// dec.sampleWeight = 1.0f, dec.boardInTb = false, dec.bestQStar = maxQ, and
// dec.vStarDim = (NoNextBox ? NUM_PIECES : NUM_PIECES * K).
inline void splitOutOfTbTeacherToLabeled(const OutOfTbTeacherDataset &ds,
                                         OutOfTbRankSource rankSource, uint32_t valMod,
                                         std::vector<LabeledDecision20> &trainOut,
                                         std::vector<LabeledDecision20> &valOut,
                                         std::vector<uint8_t> *valTiersOut = nullptr,
                                         OutOfTbTeacherSplitStats *statsOut = nullptr) {
  trainOut.clear();
  valOut.clear();
  if (valTiersOut != nullptr) {
    valTiersOut->clear();
  }
  OutOfTbTeacherSplitStats st{};
  const PlayMode mode = static_cast<PlayMode>(ds.header.playMode);
  const int K = static_cast<int>(ds.header.numDasBuckets);
  const uint8_t vStarDim =
      static_cast<uint8_t>((mode == PlayMode::NoNextBox) ? NUM_PIECES : (NUM_PIECES * K));

  trainOut.reserve(ds.decisions.size());
  if (valMod > 0U) {
    valOut.reserve(ds.decisions.size() / static_cast<size_t>(valMod) + 16U);
    if (valTiersOut != nullptr) {
      valTiersOut->reserve(valOut.capacity());
    }
  }

  for (const auto &d : ds.decisions) {
    LabeledDecision20 dec{};
    std::memcpy(dec.rows.data(), d.rows, sizeof(d.rows));
    dec.curPiece = static_cast<int>(d.curPiece);
    dec.nextPiece = static_cast<int>(d.nextPiece);
    dec.lineCount = -1;
    dec.terminalLines = 0;
    dec.boardInTb = false;
    dec.hasHorizon = false;
    dec.vStarDim = vStarDim;
    dec.sampleWeight = 1.0f;

    const bool useRolloutQ = (rankSource == OutOfTbRankSource::Rollout && d.hasRolloutQ != 0U);
    dec.moves.reserve(static_cast<size_t>(d.moveCount));
    double minQ = std::numeric_limits<double>::infinity();
    double maxQ = -std::numeric_limits<double>::infinity();
    size_t supCnt = 0;

    for (uint32_t k = 0; k < static_cast<uint32_t>(d.moveCount); ++k) {
      const auto &mr = ds.moves[static_cast<size_t>(d.moveOffset + k)];
      LabeledMoveCand20 cand{};
      std::memcpy(cand.afterRows.data(), mr.afterRows, sizeof(mr.afterRows));
      cand.linesCleared = mr.linesCleared;
      cand.outIdx = static_cast<uint8_t>(
          (mode == PlayMode::NoNextBox) ? static_cast<int>(d.curPiece)
                                        : rtValueIndex(static_cast<int>(d.nextPiece),
                                                       static_cast<int>(mr.endingDasBucket), K));
      cand.superviseChildVal = ((mr.flags & OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0U);
      cand.isTerminal = ((mr.flags & OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0U);
      cand.childValTarget = static_cast<double>(mr.contBellman);
      cand.qStar =
          useRolloutQ ? static_cast<double>(mr.qRollout) : static_cast<double>(mr.qBellman);
      if (cand.superviseChildVal) {
        ++supCnt;
      }
      if (cand.qStar < minQ) {
        minQ = cand.qStar;
      }
      if (cand.qStar > maxQ) {
        maxQ = cand.qStar;
      }
      dec.moves.push_back(cand);
    }
    dec.bestQStar = dec.moves.empty() ? 0.0 : maxQ;
    dec.hasRankingSignal = (dec.moves.size() >= 2U) && (maxQ > minQ + 1e-9);
    if (!dec.hasRankingSignal && supCnt == 0U) {
      continue;
    }

    if (d.crisisTier >= 1U && d.crisisTier <= 3U) {
      ++st.tierCounts[d.crisisTier];
    }
    if (useRolloutQ) {
      ++st.rolloutRankedCount;
    }
    st.totalSupervisedChildren += supCnt;

    const bool isVal = (valMod > 0U) && ((d.sourceGame % valMod) == 0U);
    if (isVal) {
      valOut.push_back(std::move(dec));
      if (valTiersOut != nullptr) {
        valTiersOut->push_back(d.crisisTier);
      }
      ++st.valCount;
    } else {
      trainOut.push_back(std::move(dec));
      ++st.trainCount;
    }
  }
  if (statsOut != nullptr) {
    *statsOut = st;
  }
}

struct OutOfTbValMetrics {
  double childMae = 0.0;
  double childRmse = 0.0;
  double childBias = 0.0;
  double top1Pct = 0.0;
  double meanRegret = 0.0;
  size_t decisions = 0;
  size_t children = 0;
};

struct OutOfTbTieredValReport {
  OutOfTbValMetrics all{};
  OutOfTbValMetrics tier[4]{}; // 1..3
};

// Evaluates child continuation accuracy (against contBellman) and move-ranking accuracy (against
// qStar) on a held-out out-of-TB validation split, broken down overall and by crisisTier 1..3.
// Computes detail::effectiveOutIdx20(net, d, mv) per move (supporting distinct per-move
// endingDasBucket slots in NB RT) and extracts features with net.v3Gravity().
inline OutOfTbTieredValReport
evaluateOutOfTbTeacherSplit(const TinyDasNet &net, const std::vector<LabeledDecision20> &valData,
                            const std::vector<uint8_t> &valTiers, double gamma,
                            DiscountMode discountMode, int numThreads = 1) {
  OutOfTbTieredValReport rep{};
  if (!net.isLoaded() || valData.empty() || valData.size() != valTiers.size()) {
    return rep;
  }
  const int threads = std::max(1, std::min(numThreads, static_cast<int>(valData.size())));
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);

  struct Acc {
    double absErr[4] = {};
    double sqErr[4] = {};
    double biasSum[4] = {};
    double regSum[4] = {};
    size_t childCnt[4] = {};
    size_t rankCnt[4] = {};
    size_t top1Cnt[4] = {};
    bool sawNonFinite = false;
  };
  std::vector<Acc> accs(static_cast<size_t>(threads));
  detail::PersistentWorkerPool pool(threads);
  pool.run([&](int tid) {
    const size_t begin = (valData.size() * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
    const size_t end =
        (valData.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
    Acc loc{};
    float x[NN_MAX_INPUT_DIM];
    auto addChildErr = [&](int b, double err) noexcept {
      loc.absErr[b] += std::abs(err);
      loc.sqErr[b] += err * err;
      loc.biasSum[b] += err;
      ++loc.childCnt[b];
    };
    auto addRank = [&](int b, double reg) noexcept {
      ++loc.rankCnt[b];
      loc.regSum[b] += reg;
      if (reg <= 1e-6) {
        ++loc.top1Cnt[b];
      }
    };
    for (size_t i = begin; i < end; ++i) {
      const auto &d = valData[i];
      const uint8_t tier = valTiers[i];
      const int tIdx = (tier >= 1U && tier <= 3U) ? static_cast<int>(tier) : 0;

      double bestTrueQ = -std::numeric_limits<double>::infinity();
      double bestPredQ = -std::numeric_limits<double>::infinity();
      size_t bestPredIdx = 0;

      for (size_t m = 0; m < d.moves.size(); ++m) {
        const auto &mv = d.moves[m];
        const int outIdx = detail::effectiveOutIdx20(net, d, mv);
        if (outIdx < 0 || outIdx >= net.outDim || mv.linesCleared > 4U) {
          loc.sawNonFinite = true;
          continue;
        }
        net.extractInputFeatures(mv.afterRows.data(), x);
        const double uPred = static_cast<double>(net.forwardFeaturesOutput(x, outIdx));
        if (!std::isfinite(uPred)) {
          loc.sawNonFinite = true;
        }
        if (mv.superviseChildVal) {
          const double err = uPred - mv.childValTarget;
          addChildErr(0, err);
          if (tIdx != 0) {
            addChildErr(tIdx, err);
          }
        }
        if (d.hasRankingSignal) {
          if (mv.qStar > bestTrueQ) {
            bestTrueQ = mv.qStar;
          }
          const double pq = REWARD_NORM_TETRIS[mv.linesCleared] + disc.f[mv.linesCleared] * uPred;
          if (!std::isfinite(pq)) {
            loc.sawNonFinite = true;
          }
          if (pq > bestPredQ) {
            bestPredQ = pq;
            bestPredIdx = m;
          }
        }
      }
      if (d.hasRankingSignal && d.moves.size() >= 2U) {
        const double reg = std::max(0.0, bestTrueQ - d.moves[bestPredIdx].qStar);
        addRank(0, reg);
        if (tIdx != 0) {
          addRank(tIdx, reg);
        }
      }
    }
    accs[static_cast<size_t>(tid)] = loc;
  });

  Acc tot{};
  for (const auto &a : accs) {
    tot.sawNonFinite = tot.sawNonFinite || a.sawNonFinite;
    for (int b = 0; b < 4; ++b) {
      tot.absErr[b] += a.absErr[b];
      tot.sqErr[b] += a.sqErr[b];
      tot.biasSum[b] += a.biasSum[b];
      tot.regSum[b] += a.regSum[b];
      tot.childCnt[b] += a.childCnt[b];
      tot.rankCnt[b] += a.rankCnt[b];
      tot.top1Cnt[b] += a.top1Cnt[b];
    }
  }
  auto finalize = [&](int b) -> OutOfTbValMetrics {
    OutOfTbValMetrics m{};
    m.decisions = tot.rankCnt[b];
    m.children = tot.childCnt[b];
    if (tot.sawNonFinite) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      m.childMae = nan;
      m.childRmse = nan;
      m.childBias = nan;
      m.top1Pct = nan;
      m.meanRegret = nan;
      return m;
    }
    if (tot.childCnt[b] > 0) {
      const double dc = static_cast<double>(tot.childCnt[b]);
      m.childMae = tot.absErr[b] / dc;
      m.childRmse = std::sqrt(tot.sqErr[b] / dc);
      m.childBias = tot.biasSum[b] / dc;
    }
    if (tot.rankCnt[b] > 0) {
      const double dr = static_cast<double>(tot.rankCnt[b]);
      m.top1Pct = 100.0 * static_cast<double>(tot.top1Cnt[b]) / dr;
      m.meanRegret = tot.regSum[b] / dr;
    }
    return m;
  };
  rep.all = finalize(0);
  for (int b = 1; b <= 3; ++b) {
    rep.tier[b] = finalize(b);
  }
  return rep;
}

} // namespace das

#endif // DAS_TABLEBASE_OUT_OF_TB_TEACHER_20ROW_HPP
