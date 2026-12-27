#ifndef DAS_TABLEBASE_OUT_OF_TB_TEACHER_20ROW_HPP
#define DAS_TABLEBASE_OUT_OF_TB_TEACHER_20ROW_HPP

// Unified binary format (SRDIGT03 for finite-horizon SRTBS001, SRDIGT02 for stationary 0-frame
// SRTBV003 [10 Hz / 30 Hz], stationary RT SRTBV004, and stationary NNB SRTBN002, with transparent
// read compatibility for legacy SRDIGT01), exact Bellman teacher labeling, LabeledDecision20
// conversion, and tiered validation evaluation for 20-row out-of-TB distillation.
// Stores raw 20x10 row bitmasks so arbitrary >=10-hole (!fitsKey) boards are preserved cleanly.

#include "dig_benchmark_dataset_20row.hpp"
#include "nnue_20row.hpp"
#include "rt_nn_boundary_20row.hpp"
#include "solver_rt_20row.hpp"
#include "tablebase_fh_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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
#include <unordered_set>
#include <vector>

namespace das {

inline constexpr char OUT_OF_TB_TEACHER_V1_MAGIC[8] = {'S', 'R', 'D', 'I', 'G', 'T', '0', '1'};
inline constexpr char OUT_OF_TB_TEACHER_V2_MAGIC[8] = {'S', 'R', 'D', 'I', 'G', 'T', '0', '2'};
inline constexpr char OUT_OF_TB_TEACHER_V3_MAGIC[8] = {'S', 'R', 'D', 'I', 'G', 'T', '0', '3'};
inline constexpr uint32_t OUT_OF_TB_TEACHER_V1_VERSION = 1U;
inline constexpr uint32_t OUT_OF_TB_TEACHER_V2_VERSION = 2U;
inline constexpr uint32_t OUT_OF_TB_TEACHER_V3_VERSION = 3U;
inline constexpr uint64_t OUT_OF_TB_TEACHER_MAX_DECISIONS = 2000000ULL;
inline constexpr uint64_t OUT_OF_TB_TEACHER_MAX_MOVES = 64000000ULL;
inline constexpr uint32_t OUT_OF_TB_TEACHER_NNB_PIECE_MODE = static_cast<uint32_t>(NUM_PIECES);

// Finite negative sentinel used to mask unexpanded out-of-TB ply-2 cells inside 2-step RT beam
// Bellman collapse (never 0.0 or -inf so only in-TB cells and expanded beam cells compete).
inline constexpr double OUT_OF_TB_RT_BEAM_MASK_SENTINEL = -1e30;

inline constexpr uint8_t OUT_OF_TB_MOVE_FLAG_IN_TB = 1U << 0U;
inline constexpr uint8_t OUT_OF_TB_MOVE_FLAG_TERMINAL = 1U << 1U;
inline constexpr uint8_t OUT_OF_TB_MOVE_FLAG_SUPERVISED = 1U << 2U;

inline constexpr uint8_t OUT_OF_TB_TIER_FRONTIER = 4U; // Mixed IN/OUT direct frontier exit
inline constexpr uint8_t OUT_OF_TB_MAX_TIER = 4U;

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
// Regime encoding by (playMode, numDasBuckets):
//   - NoNextBox, numDasBuckets == 0: SRTBN002 (RT fields 0, inputSpeed == 0).
//   - NextBox, numDasBuckets == 1: 0-frame SRTBV003 (RT fields 0, rollout fields 0, inputSpeed
//   0/1).
//   - NextBox, numDasBuckets in {2, 3}: RT SRTBV004 (RT fields validated, inputSpeed == 0).
struct OutOfTbTeacherHeaderV2 {
  char magic[8];                // [0..7] "SRDIGT02"
  uint32_t version;             // [8..11] 2
  uint32_t numDecisions;        // [12..15]
  uint32_t totalMoves;          // [16..19]
  uint32_t playMode;            // [20..23] PlayMode (0 = NextBox, 1 = NoNextBox)
  uint32_t level;               // [24..27] 18, 19, or 29
  uint32_t rngMode;             // [28..31] RngMode
  uint32_t discountMode;        // [32..35] DiscountMode
  uint32_t reactionTimeFrames;  // [36..39] 0 for NNB / 0f NB; 0..63 for NB RT
  uint32_t numDasBuckets;       // [40..43] 0 for NNB; 1 for 0f NB; 2 or 3 for NB RT
  uint32_t moveFlags;           // [44..47] 0 for NNB / 0f NB; TB_V4_MOVE_* for NB RT
  uint32_t dpadGapFrames;       // [48..51] 0 for NNB / 0f NB; 0..7 for NB RT
  uint32_t rotGapFrames;        // [52..55] 0 for NNB / 0f NB; 0..7 for NB RT
  uint32_t quicktapDelayFrames; // [56..59] 0 for NNB / 0f NB; 2..5 for NB RT
  uint8_t inputSpeed;           // [60] InputSpeed (0 = 10Hz, 1 = 30Hz; 30Hz only for SRTBV003)
  uint8_t reserved0[3];         // [61..63] 0
  double gamma;                 // [64..71]
  uint64_t harvestSeed;         // [72..79]
  uint32_t rolloutHorizon;      // [80..83]
  uint32_t rolloutCount;        // [84..87]
};
static_assert(sizeof(OutOfTbTeacherHeaderV2) == 88, "OutOfTbTeacherHeaderV2 must be 88 bytes");
static_assert(offsetof(OutOfTbTeacherHeaderV2, inputSpeed) == 60,
              "OutOfTbTeacherHeaderV2::inputSpeed offset mismatch");
static_assert(offsetof(OutOfTbTeacherHeaderV2, gamma) == 64,
              "OutOfTbTeacherHeaderV2::gamma offset mismatch");
static_assert(offsetof(OutOfTbTeacherHeaderV2, harvestSeed) == 72,
              "OutOfTbTeacherHeaderV2::harvestSeed offset mismatch");
static_assert(offsetof(OutOfTbTeacherHeaderV2, rolloutHorizon) == 80,
              "OutOfTbTeacherHeaderV2::rolloutHorizon offset mismatch");

using OutOfTbTeacherHeader = OutOfTbTeacherHeaderV2;

// Finite-horizon Out-of-TB Teacher header (SRDIGT03, exact 104 bytes, zero padding).
// Extends SRDIGT02 with [minLines, maxLines, terminalLines] for SRTBS001 datasets whose
// contBellman / qBellman values are stored in undiscounted raw NES points.
struct OutOfTbTeacherHeaderV3 {
  OutOfTbTeacherHeaderV2 base; // [0..87] magic="SRDIGT03", version=3, gamma=1.0
  uint32_t minLines;           // [88..91] Lowest line slice covered
  uint32_t maxLines;           // [92..95] Highest line slice covered (< terminalLines)
  uint32_t terminalLines;      // [96..99] Horizon cutoff (e.g. 230)
  uint32_t reserved1;          // [100..103] 0
};
static_assert(sizeof(OutOfTbTeacherHeaderV3) == 104, "OutOfTbTeacherHeaderV3 must be 104 bytes");
static_assert(offsetof(OutOfTbTeacherHeaderV3, minLines) == 88,
              "OutOfTbTeacherHeaderV3::minLines offset mismatch");
static_assert(offsetof(OutOfTbTeacherHeaderV3, terminalLines) == 96,
              "OutOfTbTeacherHeaderV3::terminalLines offset mismatch");

struct OutOfTbTeacherFhMeta {
  uint32_t minLines = 0U;
  uint32_t maxLines = 0U;
  uint32_t terminalLines = 0U;

  bool isFiniteHorizon() const noexcept { return terminalLines > 0U; }
};

// Unified Out-of-TB Teacher decision record (SRDIGT03/02, exact 64 bytes = 1 cache line).
struct OutOfTbTeacherDecisionRec {
  uint16_t rows[BOARD_ROWS]; // [0..39] Raw 10-bit parent board rows
  uint32_t moveOffset;       // [40..43] Start index into OutOfTbTeacherMoveRec array
  uint16_t moveCount;        // [44..45] 1..MAX_PLACEMENTS / DAS_MAX_LOCK_MOVES
  int8_t curPiece;           // [46] 0..6
  int8_t nextPiece;          // [47] -1 for NNB; 0..6 for NB
  int8_t dasCharge;          // [48] 16 (DAS_MAX_CHARGE) for NNB; 0..16 for NB
  uint8_t crisisTier;        // [49] 1=allOut(TB2), 2=DoubleMiss(TB3), 3=TripleMiss, 4=Frontier(FH)
  uint8_t hasRolloutQ;       // [50] 0 or 1
  uint8_t reserved0;         // [51] 0
  uint16_t lines;       // [52..53] 0 for stationary SRDIGT02; [minLines..maxLines] for FH SRDIGT03
  uint16_t reserved1;   // [54..55] 0
  uint32_t sourceGame;  // [56..59] Originating game index (for disjoint train/val split)
  float vParentBellman; // [60..63] Best Bellman Q at root (diagnostic)
};
static_assert(sizeof(OutOfTbTeacherDecisionRec) == 64,
              "OutOfTbTeacherDecisionRec must be 64 bytes");
static_assert(offsetof(OutOfTbTeacherDecisionRec, moveOffset) == 40,
              "OutOfTbTeacherDecisionRec::moveOffset offset mismatch");
static_assert(offsetof(OutOfTbTeacherDecisionRec, lines) == 52,
              "OutOfTbTeacherDecisionRec::lines offset mismatch");
static_assert(offsetof(OutOfTbTeacherDecisionRec, sourceGame) == 56,
              "OutOfTbTeacherDecisionRec::sourceGame offset mismatch");

// Unified Out-of-TB Teacher move record (SRDIGT03/02/01, exact 56 bytes).
struct OutOfTbTeacherMoveRec {
  uint16_t afterRows[BOARD_ROWS]; // [0..39] Raw 10-bit post-lock board rows
  uint8_t linesCleared;           // [40] 0..4
  uint8_t flags;                  // [41] OUT_OF_TB_MOVE_FLAG_*
  uint8_t endingDasBucket;        // [42] 0 for NNB; 0..K-1 for NB V_RT
  uint8_t reserved0;              // [43] 0
  float contBellman;              // [44..47] Bellman continuation target (raw NES pts for SRDIGT03)
  float qBellman;                 // [48..51] Stationary rew + dFac*cont; FH raw NES rew + cont
  float qRollout;                 // [52..55] TB-grounded paired rollout Q (NNB T3 optional)
};
static_assert(sizeof(OutOfTbTeacherMoveRec) == 56, "OutOfTbTeacherMoveRec must be 56 bytes");
static_assert(offsetof(OutOfTbTeacherMoveRec, endingDasBucket) == 42,
              "OutOfTbTeacherMoveRec::endingDasBucket offset mismatch");
static_assert(offsetof(OutOfTbTeacherMoveRec, contBellman) == 44,
              "OutOfTbTeacherMoveRec::contBellman offset mismatch");

struct OutOfTbTeacherDataset {
  OutOfTbTeacherHeaderV2 header{};
  OutOfTbTeacherFhMeta fhMeta{};
  std::vector<OutOfTbTeacherDecisionRec> decisions;
  std::vector<OutOfTbTeacherMoveRec> moves;

  bool isFiniteHorizon() const noexcept { return fhMeta.isFiniteHorizon(); }
};

// Exact 20-row board set for zero-overlap validation harvesting (`--exclude-keys-from`) and
// board-disjoint filtering. Handles both `fitsKey` and `!fitsKey` boards with zero hash-collision
// false exclusions.
struct OutOfTbBoardRowsHash {
  size_t operator()(const std::array<uint16_t, BOARD_ROWS> &rows) const noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (int r = 0; r < BOARD_ROWS; r += 2) {
      const uint64_t w = (static_cast<uint64_t>(rows[static_cast<size_t>(r)]) << 16U)
                         | static_cast<uint64_t>(rows[static_cast<size_t>(r + 1)]);
      h ^= w;
      h *= 0x100000001B3ULL;
    }
    return static_cast<size_t>(detail::splitmix64Mix(h));
  }
};

class OutOfTbBoardKeySet {
public:
  void clear() { rowsSet_.clear(); }
  size_t size() const noexcept { return rowsSet_.size(); }
  bool empty() const noexcept { return rowsSet_.empty(); }

  void insertRows(const uint16_t rows[BOARD_ROWS]) {
    std::array<uint16_t, BOARD_ROWS> key{};
    for (int r = 0; r < BOARD_ROWS; ++r) {
      key[static_cast<size_t>(r)] = static_cast<uint16_t>(rows[r] & FULL_ROW_MASK);
    }
    rowsSet_.insert(key);
  }

  void insertBoardKey(BoardKey bk) {
    uint16_t rows[BOARD_ROWS];
    decodeBoardKey(bk, rows);
    insertRows(rows);
  }

  void insertDecisionRoots(const OutOfTbTeacherDataset &ds) {
    rowsSet_.reserve(rowsSet_.size() + ds.decisions.size());
    for (const auto &d : ds.decisions) {
      insertRows(d.rows);
    }
  }

  void insertAllDecisionAndMoveBoards(const OutOfTbTeacherDataset &ds) {
    rowsSet_.reserve(rowsSet_.size() + ds.decisions.size() + ds.moves.size());
    for (const auto &d : ds.decisions) {
      insertRows(d.rows);
    }
    for (const auto &m : ds.moves) {
      insertRows(m.afterRows);
    }
  }

  bool containsRows(const uint16_t rows[BOARD_ROWS]) const noexcept {
    if (rowsSet_.empty()) {
      return false;
    }
    std::array<uint16_t, BOARD_ROWS> key{};
    for (int r = 0; r < BOARD_ROWS; ++r) {
      key[static_cast<size_t>(r)] = static_cast<uint16_t>(rows[r] & FULL_ROW_MASK);
    }
    return rowsSet_.find(key) != rowsSet_.end();
  }

  bool containsBoardKey(BoardKey bk) const noexcept {
    if (rowsSet_.empty()) {
      return false;
    }
    uint16_t rows[BOARD_ROWS];
    decodeBoardKey(bk, rows);
    return containsRows(rows);
  }

private:
  std::unordered_set<std::array<uint16_t, BOARD_ROWS>, OutOfTbBoardRowsHash> rowsSet_;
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

inline bool isOutOfTbTeacherV3Nb0f(const OutOfTbTeacherHeaderV2 &hdr) noexcept {
  return static_cast<PlayMode>(hdr.playMode) == PlayMode::NextBox && hdr.numDasBuckets == 1U;
}

inline InputSpeed outOfTbTeacherInputSpeed(const OutOfTbTeacherHeaderV2 &hdr) noexcept {
  return (hdr.inputSpeed == static_cast<uint8_t>(InputSpeed::Hz30)) ? InputSpeed::Hz30
                                                                    : InputSpeed::Hz10;
}

inline OutOfTbTeacherHeaderV2 makeOutOfTbTeacherHeaderV3(uint32_t numDecisions, uint32_t totalMoves,
                                                         const TablebaseHeaderV3 &tbHdr,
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
  hdr.reactionTimeFrames = 0U;
  hdr.numDasBuckets = 1U;
  hdr.moveFlags = 0U;
  hdr.dpadGapFrames = 0U;
  hdr.rotGapFrames = 0U;
  hdr.quicktapDelayFrames = 0U;
  hdr.inputSpeed = static_cast<uint8_t>(
      ((tbHdr.flags & TB_FLAG_INPUT_30HZ) != 0U) ? InputSpeed::Hz30 : InputSpeed::Hz10);
  hdr.gamma = tbHdr.gamma;
  hdr.harvestSeed = harvestSeed;
  hdr.rolloutHorizon = 0U;
  hdr.rolloutCount = 0U;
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
  hdr.inputSpeed = static_cast<uint8_t>(InputSpeed::Hz10);
  hdr.gamma = tbHdr.gamma;
  hdr.harvestSeed = harvestSeed;
  hdr.rolloutHorizon = 0U;
  hdr.rolloutCount = 0U;
  return hdr;
}

inline OutOfTbTeacherHeaderV3 makeOutOfTbTeacherHeaderFh(uint32_t numDecisions, uint32_t totalMoves,
                                                         const TablebaseHeaderFh &tbHdr,
                                                         uint64_t harvestSeed) noexcept {
  OutOfTbTeacherHeaderV3 hdr{};
  std::memcpy(hdr.base.magic, OUT_OF_TB_TEACHER_V3_MAGIC, sizeof(OUT_OF_TB_TEACHER_V3_MAGIC));
  hdr.base.version = OUT_OF_TB_TEACHER_V3_VERSION;
  hdr.base.numDecisions = numDecisions;
  hdr.base.totalMoves = totalMoves;
  hdr.base.playMode = static_cast<uint32_t>(PlayMode::NextBox);
  hdr.base.level = tbHdr.levelBand;
  hdr.base.rngMode = tbHdr.rngMode;
  hdr.base.discountMode = static_cast<uint32_t>(DiscountMode::PerLine);
  hdr.base.reactionTimeFrames = tbHdr.reactionTimeFrames;
  hdr.base.numDasBuckets = tbHdr.numDasBuckets;
  hdr.base.moveFlags = tbHdr.moveFlags;
  hdr.base.dpadGapFrames = tbHdr.dpadGapFrames;
  hdr.base.rotGapFrames = tbHdr.rotGapFrames;
  hdr.base.quicktapDelayFrames = tbHdr.quicktapDelayFrames;
  hdr.base.inputSpeed = static_cast<uint8_t>(InputSpeed::Hz10);
  hdr.base.gamma = 1.0;
  hdr.base.harvestSeed = harvestSeed;
  hdr.base.rolloutHorizon = 0U;
  hdr.base.rolloutCount = 0U;
  hdr.minLines = tbHdr.minLines;
  hdr.maxLines = tbHdr.maxLines;
  hdr.terminalLines = tbHdr.terminalLines;
  hdr.reserved1 = 0U;
  return hdr;
}

inline void setOutOfTbTeacherHeaderFh(OutOfTbTeacherDataset &ds, const TablebaseHeaderFh &tbHdr,
                                      uint64_t harvestSeed) noexcept {
  const OutOfTbTeacherHeaderV3 hdr3 =
      makeOutOfTbTeacherHeaderFh(static_cast<uint32_t>(ds.decisions.size()),
                                 static_cast<uint32_t>(ds.moves.size()), tbHdr, harvestSeed);
  ds.header = hdr3.base;
  ds.fhMeta = OutOfTbTeacherFhMeta{hdr3.minLines, hdr3.maxLines, hdr3.terminalLines};
}

namespace detail {

inline bool validateOutOfTbTeacherHeaderCommon(const OutOfTbTeacherHeaderV2 &hdr,
                                               const char expectedMagic[8],
                                               uint32_t expectedVersion, const char *tag,
                                               std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (std::memcmp(hdr.magic, expectedMagic, 8) != 0) {
    return fail(std::string("Invalid ") + tag + " magic");
  }
  if (hdr.version != expectedVersion) {
    return fail(std::string("Unsupported ") + tag + " version " + std::to_string(hdr.version));
  }
  if (hdr.numDecisions == 0U
      || static_cast<uint64_t>(hdr.numDecisions) > OUT_OF_TB_TEACHER_MAX_DECISIONS) {
    return fail(
        std::string("Invalid ") + tag + " numDecisions " + std::to_string(hdr.numDecisions));
  }
  if (hdr.totalMoves == 0U || static_cast<uint64_t>(hdr.totalMoves) > OUT_OF_TB_TEACHER_MAX_MOVES) {
    return fail(std::string("Invalid ") + tag + " totalMoves " + std::to_string(hdr.totalMoves));
  }
  if (hdr.rngMode != static_cast<uint32_t>(RngMode::Uniform)
      && hdr.rngMode != static_cast<uint32_t>(RngMode::Nes)) {
    return fail(std::string("Invalid ") + tag + " rngMode " + std::to_string(hdr.rngMode));
  }
  if (hdr.inputSpeed > static_cast<uint8_t>(InputSpeed::Hz30)) {
    return fail(std::string("Invalid ")
                + tag
                + " inputSpeed "
                + std::to_string(static_cast<unsigned>(hdr.inputSpeed)));
  }
  if (hdr.reserved0[0] != 0U || hdr.reserved0[1] != 0U || hdr.reserved0[2] != 0U) {
    return fail(std::string("Non-zero ") + tag + " reserved0");
  }
  return true;
}

} // namespace detail

inline bool validateOutOfTbTeacherHeaderV3(const OutOfTbTeacherHeaderV3 &hdr, uint64_t fileBytes,
                                           std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  const auto &b = hdr.base;
  if (!detail::validateOutOfTbTeacherHeaderCommon(
          b, OUT_OF_TB_TEACHER_V3_MAGIC, OUT_OF_TB_TEACHER_V3_VERSION, "SRDIGT03", errOut)) {
    return false;
  }
  if (b.playMode != static_cast<uint32_t>(PlayMode::NextBox)) {
    return fail("Invalid SRDIGT03 playMode (expected NextBox)");
  }
  if (b.level != 18U && b.level != 19U) {
    return fail("Invalid SRDIGT03 level " + std::to_string(b.level) + " (expected 18 or 19)");
  }
  if (b.discountMode != static_cast<uint32_t>(DiscountMode::PerLine) || b.gamma != 1.0) {
    return fail("Invalid SRDIGT03 discountMode/gamma (expected undiscounted PerLine, gamma=1.0)");
  }
  if (hdr.reserved1 != 0U) {
    return fail("Non-zero SRDIGT03 reserved1");
  }
  if (b.rolloutHorizon != 0U || b.rolloutCount != 0U) {
    return fail("Non-zero SRDIGT03 rollout fields (FH teacher uses pure Bellman only)");
  }
  if (b.inputSpeed != static_cast<uint8_t>(InputSpeed::Hz10)) {
    return fail("Unsupported non-10Hz inputSpeed in SRDIGT03 header");
  }
  if (!validateRtMoveHeaderFields(PlayMode::NextBox, b.reactionTimeFrames, b.numDasBuckets,
                                  b.moveFlags, b.dpadGapFrames, b.rotGapFrames,
                                  b.quicktapDelayFrames, "SRDIGT03", errOut)) {
    return false;
  }
  if (hdr.terminalLines == 0U
      || hdr.terminalLines > static_cast<uint32_t>(FH_MAX_SUPPORTED_LINES)
      || hdr.minLines > hdr.maxLines
      || hdr.maxLines >= hdr.terminalLines) {
    return fail("Invalid SRDIGT03 line bounds ["
                + std::to_string(hdr.minLines)
                + ".."
                + std::to_string(hdr.maxLines)
                + ", term="
                + std::to_string(hdr.terminalLines)
                + "]");
  }
  const uint64_t expectedBytes =
      sizeof(OutOfTbTeacherHeaderV3)
      + static_cast<uint64_t>(b.numDecisions) * sizeof(OutOfTbTeacherDecisionRec)
      + static_cast<uint64_t>(b.totalMoves) * sizeof(OutOfTbTeacherMoveRec);
  if (fileBytes != expectedBytes) {
    return fail("SRDIGT03 file size mismatch (got "
                + std::to_string(fileBytes)
                + ", expected "
                + std::to_string(expectedBytes)
                + ")");
  }
  return true;
}

inline bool validateOutOfTbTeacherHeaderV2(const OutOfTbTeacherHeaderV2 &hdr, uint64_t fileBytes,
                                           std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (!detail::validateOutOfTbTeacherHeaderCommon(
          hdr, OUT_OF_TB_TEACHER_V2_MAGIC, OUT_OF_TB_TEACHER_V2_VERSION, "SRDIGT02", errOut)) {
    return false;
  }
  if (hdr.playMode != static_cast<uint32_t>(PlayMode::NextBox)
      && hdr.playMode != static_cast<uint32_t>(PlayMode::NoNextBox)) {
    return fail("Invalid SRDIGT02 playMode " + std::to_string(hdr.playMode));
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    return fail("Invalid SRDIGT02 level " + std::to_string(hdr.level));
  }
  if (hdr.discountMode != static_cast<uint32_t>(DiscountMode::PerPiece)
      && hdr.discountMode != static_cast<uint32_t>(DiscountMode::PerLine)) {
    return fail("Invalid SRDIGT02 discountMode " + std::to_string(hdr.discountMode));
  }
  if (isOutOfTbTeacherV3Nb0f(hdr)) {
    if (hdr.reactionTimeFrames != 0U
        || hdr.moveFlags != 0U
        || hdr.dpadGapFrames != 0U
        || hdr.rotGapFrames != 0U
        || hdr.quicktapDelayFrames != 0U) {
      return fail("Non-zero RT move-search fields in 0-frame NextBox SRDIGT02 header");
    }
    if (hdr.rolloutHorizon != 0U || hdr.rolloutCount != 0U) {
      return fail("Non-zero rollout fields in 0-frame NextBox SRDIGT02 header");
    }
  } else {
    if (hdr.inputSpeed != static_cast<uint8_t>(InputSpeed::Hz10)) {
      return fail("Unsupported non-10Hz inputSpeed in non-0-frame SRDIGT02 header");
    }
    if (!validateRtMoveHeaderFields(static_cast<PlayMode>(hdr.playMode), hdr.reactionTimeFrames,
                                    hdr.numDasBuckets, hdr.moveFlags, hdr.dpadGapFrames,
                                    hdr.rotGapFrames, hdr.quicktapDelayFrames, "SRDIGT02",
                                    errOut)) {
      return false;
    }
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
                                          std::string *errOut = nullptr,
                                          const OutOfTbTeacherFhMeta *fhMeta = nullptr) {
  const bool isFh = (fhMeta != nullptr && fhMeta->isFiniteHorizon());
  const char *tag = isFh ? "SRDIGT03" : "SRDIGT02";
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (decisions.size() != static_cast<size_t>(hdr.numDecisions)) {
    return fail(std::string(tag) + " decisions.size() does not match header numDecisions");
  }
  if (moves.size() != static_cast<size_t>(hdr.totalMoves)) {
    return fail(std::string(tag) + " moves.size() does not match header totalMoves");
  }
  const PlayMode mode = static_cast<PlayMode>(hdr.playMode);
  const bool isV3Nb0f = !isFh && isOutOfTbTeacherV3Nb0f(hdr);
  const int maxMovesPerDec =
      (mode == PlayMode::NoNextBox || isV3Nb0f) ? MAX_PLACEMENTS : DAS_MAX_LOCK_MOVES;
  uint64_t totalCounted = 0ULL;
  for (size_t i = 0; i < decisions.size(); ++i) {
    const auto &d = decisions[i];
    if (!validateOutOfTbTeacherRows(d.rows, "decision", i, errOut)) {
      return false;
    }
    if (d.curPiece < 0 || d.curPiece >= NUM_PIECES) {
      return fail(std::string("Invalid curPiece in ") + tag + " decision " + std::to_string(i));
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
        return fail(
            std::string("Invalid nextPiece in NextBox ") + tag + " decision " + std::to_string(i));
      }
      if (isV3Nb0f) {
        if (d.dasCharge != static_cast<int8_t>(DAS_MAX_CHARGE)) {
          return fail("Invalid dasCharge in 0-frame NextBox SRDIGT02 decision "
                      + std::to_string(i)
                      + " (expected 16)");
        }
      } else if (d.dasCharge < 0 || d.dasCharge > static_cast<int8_t>(DAS_MAX_CHARGE)) {
        return fail(
            std::string("Invalid dasCharge in NextBox ") + tag + " decision " + std::to_string(i));
      }
    }
    const uint8_t maxAllowedTier = isFh ? OUT_OF_TB_MAX_TIER : 3U;
    if (d.crisisTier < 1U || d.crisisTier > maxAllowedTier) {
      return fail(std::string("Invalid crisisTier in ") + tag + " decision " + std::to_string(i));
    }
    if (d.hasRolloutQ > 1U || d.reserved0 != 0U || d.reserved1 != 0U) {
      return fail(std::string("Invalid flags/reserved fields in ")
                  + tag
                  + " decision "
                  + std::to_string(i));
    }
    if (isFh) {
      if (static_cast<uint32_t>(d.lines) < fhMeta->minLines
          || static_cast<uint32_t>(d.lines) > fhMeta->maxLines) {
        return fail("Out-of-range lines ("
                    + std::to_string(d.lines)
                    + ") in SRDIGT03 decision "
                    + std::to_string(i)
                    + " (expected ["
                    + std::to_string(fhMeta->minLines)
                    + ".."
                    + std::to_string(fhMeta->maxLines)
                    + "])");
      }
    } else if (d.lines != 0U) {
      return fail("Invalid non-zero lines in stationary SRDIGT02 decision " + std::to_string(i));
    }
    if (d.moveCount == 0U || static_cast<int>(d.moveCount) > maxMovesPerDec) {
      return fail(std::string("Invalid moveCount in ") + tag + " decision " + std::to_string(i));
    }
    if (static_cast<uint64_t>(d.moveOffset) != totalCounted) {
      return fail(
          std::string("Non-contiguous moveOffset in ") + tag + " decision " + std::to_string(i));
    }
    if (hdr.rolloutCount == 0U && d.hasRolloutQ != 0U) {
      return fail(std::string(tag)
                  + " decision "
                  + std::to_string(i)
                  + " sets hasRolloutQ=1 when header rolloutCount=0");
    }
    if (!std::isfinite(d.vParentBellman) || d.vParentBellman < 0.0f) {
      return fail(
          std::string("Invalid vParentBellman in ") + tag + " decision " + std::to_string(i));
    }
    totalCounted += static_cast<uint64_t>(d.moveCount);
    if (totalCounted > static_cast<uint64_t>(moves.size())) {
      return fail(std::string("Out-of-bounds moveOffset/moveCount in ")
                  + tag
                  + " decision "
                  + std::to_string(i));
    }
  }
  if (totalCounted != static_cast<uint64_t>(moves.size())) {
    return fail(std::string(tag) + " sum of moveCounts does not match totalMoves");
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
      return fail(std::string("Invalid linesCleared/flags/reserved in ")
                  + tag
                  + " move "
                  + std::to_string(i));
    }
    if (mode == PlayMode::NoNextBox) {
      if (m.endingDasBucket != 0U) {
        return fail("Non-zero endingDasBucket in NoNextBox SRDIGT02 move " + std::to_string(i));
      }
    } else if (static_cast<uint32_t>(m.endingDasBucket) >= hdr.numDasBuckets) {
      return fail(std::string("Out-of-range endingDasBucket in NextBox ")
                  + tag
                  + " move "
                  + std::to_string(i));
    }
    if (!std::isfinite(m.contBellman)
        || m.contBellman < 0.0f
        || !std::isfinite(m.qBellman)
        || m.qBellman < 0.0f
        || !std::isfinite(m.qRollout)
        || m.qRollout < 0.0f) {
      return fail(std::string("Invalid non-finite or negative Bellman/rollout target in ")
                  + tag
                  + " move "
                  + std::to_string(i));
    }
  }
  return true;
}

// Regime-geometry compatibility checks for 0-frame SRTBV003 cross-gamma / cross-discount
// `--relabel-from` (requires matching stationary SRDIGT02, NextBox, numDasBuckets == 1, zero RT
// fields, level, rngMode, and inputSpeed, while allowing `gamma` and `discountMode` to change).
inline bool outOfTbTeacherHeaderMatchesV3TbForRelabel(const OutOfTbTeacherHeaderV2 &hdr,
                                                      const TablebaseHeaderV3 &tbHdr,
                                                      std::string *errOut = nullptr,
                                                      const char *srcLabel = "--relabel-from") {
  const std::string tag =
      (srcLabel != nullptr && srcLabel[0] != '\0') ? srcLabel : "--relabel-from";
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (std::memcmp(hdr.magic, OUT_OF_TB_TEACHER_V3_MAGIC, sizeof(OUT_OF_TB_TEACHER_V3_MAGIC)) == 0) {
    return fail(tag + " is finite-horizon SRDIGT03, but --tb is stationary SRTBV003");
  }
  if (std::memcmp(hdr.magic, OUT_OF_TB_TEACHER_V2_MAGIC, sizeof(OUT_OF_TB_TEACHER_V2_MAGIC)) != 0
      || hdr.version != OUT_OF_TB_TEACHER_V2_VERSION) {
    return fail(tag
                + " has invalid/unsupported header magic or version for stationary SRTBV003 "
                  "(expected SRDIGT02)");
  }
  if (static_cast<PlayMode>(hdr.playMode) != PlayMode::NextBox) {
    return fail(tag + " playMode is NoNextBox, but --tb is NextBox SRTBV003");
  }
  if (hdr.numDasBuckets != 1U
      || hdr.reactionTimeFrames != 0U
      || hdr.moveFlags != 0U
      || hdr.dpadGapFrames != 0U
      || hdr.rotGapFrames != 0U
      || hdr.quicktapDelayFrames != 0U) {
    return fail(tag
                + " has RT/multi-bucket fields (numDasBuckets="
                + std::to_string(hdr.numDasBuckets)
                + "), but --tb is 0-frame SRTBV003");
  }
  if (hdr.level != tbHdr.level) {
    return fail(tag
                + " level ("
                + std::to_string(hdr.level)
                + ") does not match --tb level ("
                + std::to_string(tbHdr.level)
                + ")");
  }
  if (hdr.rngMode != tbHdr.rngMode) {
    return fail(tag + " rngMode does not match --tb rngMode");
  }
  if (hdr.inputSpeed > static_cast<uint8_t>(InputSpeed::Hz30)) {
    return fail(tag + " has invalid inputSpeed");
  }
  const InputSpeed tbSpeed =
      ((tbHdr.flags & TB_FLAG_INPUT_30HZ) != 0U) ? InputSpeed::Hz30 : InputSpeed::Hz10;
  if (outOfTbTeacherInputSpeed(hdr) != tbSpeed) {
    return fail(tag
                + " inputSpeed ("
                + inputSpeedName(outOfTbTeacherInputSpeed(hdr))
                + ") does not match --tb inputSpeed ("
                + inputSpeedName(tbSpeed)
                + ")");
  }
  return true;
}

// Regime-geometry compatibility checks for cross-gamma / cross-discount `--relabel-from` (requires
// matching stationary format, playMode, level, rngMode, and RT move-search config, while allowing
// `gamma` and `discountMode` to change).
inline bool outOfTbTeacherHeaderMatchesRtTbForRelabel(const OutOfTbTeacherHeaderV2 &hdr,
                                                      const TablebaseHeaderV4 &tbHdr,
                                                      std::string *errOut = nullptr,
                                                      const char *srcLabel = "--relabel-from") {
  const std::string tag =
      (srcLabel != nullptr && srcLabel[0] != '\0') ? srcLabel : "--relabel-from";
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (std::memcmp(hdr.magic, OUT_OF_TB_TEACHER_V3_MAGIC, sizeof(OUT_OF_TB_TEACHER_V3_MAGIC)) == 0) {
    return fail(tag + " is finite-horizon SRDIGT03, but --tb is stationary SRTBV004");
  }
  if (std::memcmp(hdr.magic, OUT_OF_TB_TEACHER_V2_MAGIC, sizeof(OUT_OF_TB_TEACHER_V2_MAGIC)) != 0
      || hdr.version != OUT_OF_TB_TEACHER_V2_VERSION) {
    return fail(tag
                + " has invalid/unsupported header magic or version for stationary SRTBV004 "
                  "(expected SRDIGT02)");
  }
  if (static_cast<PlayMode>(hdr.playMode) != PlayMode::NextBox) {
    return fail(tag + " playMode is NoNextBox, but --tb is NextBox SRTBV004");
  }
  if (hdr.level != tbHdr.level) {
    return fail(tag
                + " level ("
                + std::to_string(hdr.level)
                + ") does not match --tb level ("
                + std::to_string(tbHdr.level)
                + ")");
  }
  if (hdr.rngMode != tbHdr.rngMode) {
    return fail(tag + " rngMode does not match --tb rngMode");
  }
  if (hdr.numDasBuckets != tbHdr.numDasBuckets) {
    return fail(tag
                + " numDasBuckets ("
                + std::to_string(hdr.numDasBuckets)
                + ") does not match --tb numDasBuckets ("
                + std::to_string(tbHdr.numDasBuckets)
                + ")");
  }
  if (hdr.inputSpeed != static_cast<uint8_t>(InputSpeed::Hz10)) {
    return fail(tag + " inputSpeed is non-10Hz, but --tb is 10Hz SRTBV004");
  }
  if (moveConfigFromOutOfTbTeacherHeader(hdr) != moveConfigFromHeaderV4(tbHdr)) {
    return fail(tag + " move-search config (rt/flags/gaps) does not match --tb SRTBV004");
  }
  return true;
}

inline bool outOfTbTeacherHeaderMatchesNnbTbForRelabel(const OutOfTbTeacherHeaderV2 &hdr,
                                                       const NnbTablebaseHeader &tbHdr,
                                                       std::string *errOut = nullptr,
                                                       const char *srcLabel = "--relabel-from") {
  const std::string tag =
      (srcLabel != nullptr && srcLabel[0] != '\0') ? srcLabel : "--relabel-from";
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (std::memcmp(hdr.magic, OUT_OF_TB_TEACHER_V3_MAGIC, sizeof(OUT_OF_TB_TEACHER_V3_MAGIC)) == 0) {
    return fail(tag + " is finite-horizon SRDIGT03, but --tb is stationary SRTBN002");
  }
  if (std::memcmp(hdr.magic, OUT_OF_TB_TEACHER_V2_MAGIC, sizeof(OUT_OF_TB_TEACHER_V2_MAGIC)) != 0
      || hdr.version != OUT_OF_TB_TEACHER_V2_VERSION) {
    return fail(tag
                + " has invalid/unsupported header magic or version for stationary SRTBN002 "
                  "(expected SRDIGT02)");
  }
  if (static_cast<PlayMode>(hdr.playMode) != PlayMode::NoNextBox) {
    return fail(tag + " playMode is NextBox, but --tb is NoNextBox SRTBN002");
  }
  if (hdr.level != tbHdr.level) {
    return fail(tag
                + " level ("
                + std::to_string(hdr.level)
                + ") does not match --tb level ("
                + std::to_string(tbHdr.level)
                + ")");
  }
  if (hdr.rngMode != tbHdr.rngMode) {
    return fail(tag + " rngMode does not match --tb rngMode");
  }
  if (hdr.inputSpeed != static_cast<uint8_t>(InputSpeed::Hz10)) {
    return fail(tag + " inputSpeed is non-10Hz, but --tb is 10Hz SRTBN002");
  }
  return true;
}

// Strict compatibility checks for training against stationary SRTBV003 / SRTBV004 / SRTBN002 or
// finite-horizon SRTBS001 tablebases.
inline bool outOfTbTeacherHeaderMatchesV3Tb(const OutOfTbTeacherHeaderV2 &hdr,
                                            const TablebaseHeaderV3 &tbHdr,
                                            std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (!outOfTbTeacherHeaderMatchesV3TbForRelabel(hdr, tbHdr, errOut, "--out-of-tb-teacher")) {
    return false;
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

inline bool outOfTbTeacherHeaderMatchesRtTb(const OutOfTbTeacherHeaderV2 &hdr,
                                            const TablebaseHeaderV4 &tbHdr,
                                            std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (!outOfTbTeacherHeaderMatchesRtTbForRelabel(hdr, tbHdr, errOut, "--out-of-tb-teacher")) {
    return false;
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

inline bool outOfTbTeacherHeaderMatchesNnbTb(const OutOfTbTeacherHeaderV2 &hdr,
                                             const NnbTablebaseHeader &tbHdr,
                                             std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (!outOfTbTeacherHeaderMatchesNnbTbForRelabel(hdr, tbHdr, errOut, "--out-of-tb-teacher")) {
    return false;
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

inline bool outOfTbTeacherHeaderMatchesFhTb(const OutOfTbTeacherDataset &ds,
                                            const TablebaseHeaderFh &tbHdr,
                                            std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  const auto &hdr = ds.header;
  if (std::memcmp(hdr.magic, OUT_OF_TB_TEACHER_V2_MAGIC, sizeof(OUT_OF_TB_TEACHER_V2_MAGIC)) == 0
      || std::memcmp(hdr.magic, OUT_OF_TB_TEACHER_V1_MAGIC, sizeof(OUT_OF_TB_TEACHER_V1_MAGIC))
             == 0) {
    return fail("--out-of-tb-teacher is stationary SRDIGT02/01, but --tb is finite-horizon "
                "SRTBS001 (expected SRDIGT03)");
  }
  if (!ds.isFiniteHorizon()
      || std::memcmp(hdr.magic, OUT_OF_TB_TEACHER_V3_MAGIC, sizeof(OUT_OF_TB_TEACHER_V3_MAGIC)) != 0
      || hdr.version != OUT_OF_TB_TEACHER_V3_VERSION) {
    return fail("--out-of-tb-teacher has invalid/unsupported header or FH metadata for "
                "finite-horizon SRTBS001 (expected SRDIGT03)");
  }
  if (static_cast<PlayMode>(hdr.playMode) != PlayMode::NextBox) {
    return fail("--out-of-tb-teacher playMode must be NextBox for SRTBS001");
  }
  if (hdr.discountMode != static_cast<uint32_t>(DiscountMode::PerLine) || hdr.gamma != 1.0) {
    return fail("--out-of-tb-teacher discountMode/gamma must be undiscounted PerLine (gamma=1.0) "
                "for SRTBS001");
  }
  if (hdr.level != tbHdr.levelBand) {
    return fail("--out-of-tb-teacher level ("
                + std::to_string(hdr.level)
                + ") does not match --tb levelBand ("
                + std::to_string(tbHdr.levelBand)
                + ")");
  }
  if (hdr.rngMode != tbHdr.rngMode) {
    return fail("--out-of-tb-teacher rngMode does not match --tb rngMode");
  }
  if (hdr.numDasBuckets != tbHdr.numDasBuckets) {
    return fail("--out-of-tb-teacher numDasBuckets ("
                + std::to_string(hdr.numDasBuckets)
                + ") does not match --tb numDasBuckets ("
                + std::to_string(tbHdr.numDasBuckets)
                + ")");
  }
  if (hdr.inputSpeed != static_cast<uint8_t>(InputSpeed::Hz10)) {
    return fail("--out-of-tb-teacher inputSpeed must be 10Hz for SRTBS001");
  }
  if (moveConfigFromOutOfTbTeacherHeader(hdr) != moveConfigFromHeaderFh(tbHdr)) {
    return fail(
        "--out-of-tb-teacher move-search config (rt/flags/gaps) does not match --tb SRTBS001");
  }
  if (ds.fhMeta.minLines > ds.fhMeta.maxLines || ds.fhMeta.maxLines >= ds.fhMeta.terminalLines) {
    return fail("--out-of-tb-teacher has invalid FH line bounds ["
                + std::to_string(ds.fhMeta.minLines)
                + ".."
                + std::to_string(ds.fhMeta.maxLines)
                + ", term="
                + std::to_string(ds.fhMeta.terminalLines)
                + "]");
  }
  if (ds.fhMeta.terminalLines != tbHdr.terminalLines) {
    return fail("--out-of-tb-teacher terminalLines ("
                + std::to_string(ds.fhMeta.terminalLines)
                + ") does not match --tb terminalLines ("
                + std::to_string(tbHdr.terminalLines)
                + ")");
  }
  if (ds.fhMeta.minLines < tbHdr.minLines || ds.fhMeta.maxLines > tbHdr.maxLines) {
    return fail("--out-of-tb-teacher line range ["
                + std::to_string(ds.fhMeta.minLines)
                + ".."
                + std::to_string(ds.fhMeta.maxLines)
                + "] is not covered by --tb ["
                + std::to_string(tbHdr.minLines)
                + ".."
                + std::to_string(tbHdr.maxLines)
                + "]");
  }
  return true;
}

inline bool writeOutOfTbTeacherDataset(const std::string &path, const OutOfTbTeacherDataset &ds,
                                       std::string *errOut = nullptr) {
  const bool isFh = ds.isFiniteHorizon();
  const char *tag = isFh ? "SRDIGT03" : "SRDIGT02";
  OutOfTbTeacherHeaderV3 hdr3{};
  const char *hdrPtr = nullptr;
  std::streamsize hdrSize = 0;

  if (isFh) {
    hdr3.base = ds.header;
    hdr3.minLines = ds.fhMeta.minLines;
    hdr3.maxLines = ds.fhMeta.maxLines;
    hdr3.terminalLines = ds.fhMeta.terminalLines;
    hdr3.reserved1 = 0U;
    const uint64_t expectedBytes =
        sizeof(OutOfTbTeacherHeaderV3)
        + static_cast<uint64_t>(hdr3.base.numDecisions) * sizeof(OutOfTbTeacherDecisionRec)
        + static_cast<uint64_t>(hdr3.base.totalMoves) * sizeof(OutOfTbTeacherMoveRec);
    if (!validateOutOfTbTeacherHeaderV3(hdr3, expectedBytes, errOut)) {
      return false;
    }
    if (!validateOutOfTbTeacherPayload(ds.header, ds.decisions, ds.moves, errOut, &ds.fhMeta)) {
      return false;
    }
    hdrPtr = reinterpret_cast<const char *>(&hdr3);
    hdrSize = static_cast<std::streamsize>(sizeof(hdr3));
  } else {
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
    hdrPtr = reinterpret_cast<const char *>(&ds.header);
    hdrSize = static_cast<std::streamsize>(sizeof(ds.header));
  }

  return detail::writeFileAtomically(
      path,
      [&](std::ofstream &out, const std::string &tmpPath, std::string *err) {
        out.write(hdrPtr, hdrSize);
        out.write(
            reinterpret_cast<const char *>(ds.decisions.data()),
            static_cast<std::streamsize>(ds.decisions.size() * sizeof(OutOfTbTeacherDecisionRec)));
        out.write(reinterpret_cast<const char *>(ds.moves.data()),
                  static_cast<std::streamsize>(ds.moves.size() * sizeof(OutOfTbTeacherMoveRec)));
        if (!out.good()) {
          if (err != nullptr) {
            *err = std::string("Write error while saving ") + tag + ": " + tmpPath;
          }
          return false;
        }
        return true;
      },
      tag, errOut);
}

// Loads SRDIGT03 (finite-horizon), SRDIGT02 (stationary), or legacy SRDIGT01 (strictly rejecting
// nnbMode != 7U) into unified OutOfTbTeacherDataset. Transactional: leaves dsOut untouched on any
// validation or I/O error.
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

  auto readAndCommitPayload = [&](OutOfTbTeacherDataset &tmp, const char *tag,
                                  const OutOfTbTeacherFhMeta *fhMetaPtr) -> bool {
    tmp.decisions.resize(static_cast<size_t>(tmp.header.numDecisions));
    tmp.moves.resize(static_cast<size_t>(tmp.header.totalMoves));
    in.read(reinterpret_cast<char *>(tmp.decisions.data()),
            static_cast<std::streamsize>(tmp.decisions.size() * sizeof(OutOfTbTeacherDecisionRec)));
    in.read(reinterpret_cast<char *>(tmp.moves.data()),
            static_cast<std::streamsize>(tmp.moves.size() * sizeof(OutOfTbTeacherMoveRec)));
    if (!in.good()) {
      return fail(std::string("Failed reading ") + tag + " payload: " + path);
    }
    std::string payErr;
    if (!validateOutOfTbTeacherPayload(tmp.header, tmp.decisions, tmp.moves, &payErr, fhMetaPtr)) {
      return fail(payErr + " (" + path + ")");
    }
    dsOut = std::move(tmp);
    return true;
  };

  if (std::memcmp(magic, OUT_OF_TB_TEACHER_V3_MAGIC, sizeof(OUT_OF_TB_TEACHER_V3_MAGIC)) == 0) {
    if (fileBytes < sizeof(OutOfTbTeacherHeaderV3)) {
      return fail("Truncated SRDIGT03 header: " + path);
    }
    OutOfTbTeacherHeaderV3 hdr3{};
    in.read(reinterpret_cast<char *>(&hdr3), sizeof(hdr3));
    if (!in.good()) {
      return fail("Failed reading SRDIGT03 header: " + path);
    }
    std::string hdrErr;
    if (!validateOutOfTbTeacherHeaderV3(hdr3, fileBytes, &hdrErr)) {
      return fail(hdrErr + " (" + path + ")");
    }
    OutOfTbTeacherDataset tmp{};
    tmp.header = hdr3.base;
    tmp.fhMeta = OutOfTbTeacherFhMeta{hdr3.minLines, hdr3.maxLines, hdr3.terminalLines};
    return readAndCommitPayload(tmp, "SRDIGT03", &tmp.fhMeta);
  }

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
    return readAndCommitPayload(tmp, "SRDIGT02", nullptr);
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

  return fail("Invalid SRDIGT magic (expected SRDIGT03, SRDIGT02, or SRDIGT01): " + path);
}

// ---------------- Exact Reaction-Time Phantom-Collapsed Bellman Teacher Labeling ----------------

// Per-worker reusable heap scratch for labelDecisionRtBellman20 and labelDecisionFhRtBellman20
// (zero per-decision allocations; cache-line padded to eliminate cross-thread false sharing).
struct alignas(128) RtBellmanLabelScratch {
  struct MoveTmp {
    double contGrounded = 0.0;
    double contAllOut = 0.0;
    bool fixed = false;
  };
  struct ScreenCand {
    double score = 0.0;
    int idx = 0;
  };

  std::unique_ptr<RtDecisionWorkspace> ws1 = std::make_unique<RtDecisionWorkspace>();
  std::unique_ptr<RtDecisionWorkspace> ws2 = std::make_unique<RtDecisionWorkspace>();
  std::unique_ptr<RtDecisionWorkspace> ws3 = std::make_unique<RtDecisionWorkspace>();
  std::unique_ptr<Ply3ReentryScratchRt20> ply3Scratch = std::make_unique<Ply3ReentryScratchRt20>();
  std::vector<int> bestBucket1 = std::vector<int>(DAS_MAX_LOCK_MOVES, 0);
  std::vector<MoveTmp> tmp1 = std::vector<MoveTmp>(DAS_MAX_LOCK_MOVES);
  std::vector<std::array<uint16_t, BOARD_ROWS>> afterRows2 =
      std::vector<std::array<uint16_t, BOARD_ROWS>>(DAS_MAX_LOCK_MOVES);
  std::vector<uint8_t> lc2 = std::vector<uint8_t>(DAS_MAX_LOCK_MOVES, 0U);
  std::vector<uint8_t> bucketMask2 = std::vector<uint8_t>(DAS_MAX_LOCK_MOVES, 0U);
  std::vector<uint8_t> bestBucket2 = std::vector<uint8_t>(DAS_MAX_LOCK_MOVES, 0U);
  std::vector<double> q2U =
      std::vector<double>(static_cast<size_t>(DAS_MAX_LOCK_MOVES) * MAX_RT_VALUES_PER_BOARD, 0.0);
  std::vector<double> q3U = std::vector<double>(
      static_cast<size_t>(RtDecisionWorkspace::MAX_CELLS) * MAX_RT_VALUES_PER_BOARD, 0.0);
  std::vector<ScreenCand> outCells2;

  RtBellmanLabelScratch() { outCells2.reserve(DAS_MAX_LOCK_MOVES); }
};

namespace detail {

// Computes a 7-bit mask where bit `p` is 1 iff piece `p` can spawn at
// `(SPAWN_COL, PIECES_20[p].initialY, rot=0)` on `afterRows` without constructing Board20.
inline uint8_t computeSpawnableMask20(const uint16_t afterRows[BOARD_ROWS]) noexcept {
  const uint64_t r0 = static_cast<uint64_t>(afterRows[0] & FULL_ROW_MASK);
  const uint64_t r1 = static_cast<uint64_t>(afterRows[1] & FULL_ROW_MASK);
  const uint64_t r2 = static_cast<uint64_t>(afterRows[2] & FULL_ROW_MASK);
  if ((r0 | r1 | r2) == 0ULL) {
    return static_cast<uint8_t>((1U << NUM_PIECES) - 1U);
  }
  const uint64_t winNeg2 = (r0 << 32U) | (r1 << 48U);
  const uint64_t winNeg1 = (r0 << 16U) | (r1 << 32U) | (r2 << 48U);
  uint8_t mask = 0U;
  for (int p = 0; p < NUM_PIECES; ++p) {
    const uint64_t win = (PIECES_20[p].initialY == -2) ? winNeg2 : winNeg1;
    const uint64_t pm = PIECE_MASK_64.mask[p][0][SPAWN_COL + PIECE_MASK_X_OFFSET];
    if ((win & pm) == 0ULL) {
      mask = static_cast<uint8_t>(mask | (1U << p));
    }
  }
  return mask;
}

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
// teacher `nn` (computing margined `qGOut` and optional unmargined `qUOut` continuations with exact
// spawn gating per piece). Returns true iff the leaf landed in `rtTb`.
// Evaluates a single stationary NB RT leaf board `(afterRows, startRow, lc)` against `(rtTb, nn)`:
//   - In-TB hits return `true` and populate both `qGOut` and optional `qUOut` with exact TB values.
//   - Unspawnable boards return `false` with terminal reward `rew` only.
//   - Out-of-TB boards evaluate `nn` without silent value clamping: `qGOut` subtracts
//   `clampedMargin`
//     (mixed IN/OUT channel), while optional `qUOut` subtracts `clampedAllOutMargin` (all-OUT
//     channel).
template <typename RtTbType>
inline bool evalRtBellmanLeaf20(const uint16_t afterRows[BOARD_ROWS], int startRow, uint8_t lc,
                                int K, const StepDiscountTable20 &disc, const RtTbType &rtTb,
                                const TinyDasNet &nn, double clampedMargin, double *qGOut,
                                double *qUOut, double clampedAllOutMargin = 0.0) noexcept {
  const int vpb = NUM_PIECES * K;
  const double rew = REWARD_NORM_TETRIS[lc];
  const double dFac = disc.f[lc];
  BoardKey ak{};
  float tbRow[MAX_RT_VALUES_PER_BOARD];
  if (encodeBoardKey(afterRows, ak, startRow) && rtTb.lookup(ak, tbRow)) {
    for (int o = 0; o < vpb; ++o) {
      const double q = rew + dFac * std::max(0.0, static_cast<double>(tbRow[o]));
      qGOut[o] = q;
      if (qUOut != nullptr) {
        qUOut[o] = q;
      }
    }
    return true;
  }

  const uint8_t spawnMask = computeSpawnableMask20(afterRows);
  if (spawnMask == 0U) {
    for (int o = 0; o < vpb; ++o) {
      qGOut[o] = rew;
      if (qUOut != nullptr) {
        qUOut[o] = rew;
      }
    }
    return false;
  }

  float nnRow[MAX_RT_VALUES_PER_BOARD];
  evalNnRtRow(nn, afterRows, K, nnRow);
  for (int p = 0; p < NUM_PIECES; ++p) {
    const bool canSpawn = ((spawnMask >> p) & 1U) != 0U;
    for (int kb = 0; kb < K; ++kb) {
      const int o = rtValueIndex(p, kb, K);
      if (!canSpawn) {
        qGOut[o] = rew;
        if (qUOut != nullptr) {
          qUOut[o] = rew;
        }
        continue;
      }
      const double raw = static_cast<double>(nnRow[o]);
      const double uGnd = (std::isfinite(raw) && raw > clampedMargin) ? (raw - clampedMargin) : 0.0;
      qGOut[o] = rew + dFac * uGnd;
      if (qUOut != nullptr) {
        const double uAllOut =
            (std::isfinite(raw) && raw > clampedAllOutMargin) ? (raw - clampedAllOutMargin) : 0.0;
        qUOut[o] = rew + dFac * uAllOut;
      }
    }
  }
  return false;
}

// Self-contained finite-horizon NNUE scaler mirroring FhRuntimeNnScaler for SRNNF001 nets
// without pulling in src/ engine headers. Precomputes E[V(0, L)], theoretical max (via a single
// backward DP), grounded/all-OUT caps, and horizon features for offsets d in [0..15] from
// baseLines (covers up to 3-ply = +12 lines). Matches FhRuntimeNnScaler including finiteMargin
// (+inf outMargin -> 0.0 grounded continuation when any sibling hits TB), while supporting a
// separate finite `allOutMarginNorm` on all-OUT (zero-TB-hit) leaves via `toPtsAllOut()` and
// preserving unmargined beam screening via `toPtsUnmargined()`.
template <typename FhTbType> struct FhBellmanScaler {
  static constexpr int MAX_HORIZON_OFFSETS = 16;

  const FhTbType *fhTb = nullptr;
  double clampedMargin = 0.0;
  double allOutMargin = 0.0;
  bool finiteMargin = true;
  bool isRawPoints = false;
  int baseLines = 0;
  int terminalLines = FH_DEFAULT_TERMINAL_LINES;
  double scalePts_[MAX_HORIZON_OFFSETS] = {};
  double theoMax_[MAX_HORIZON_OFFSETS] = {};
  double groundedCap_[MAX_HORIZON_OFFSETS] = {};
  double allOutCap_[MAX_HORIZON_OFFSETS] = {};
  float horizon_[MAX_HORIZON_OFFSETS][NN_HORIZON_DIM] = {};

  void init(const FhTbType &tb, double outMarginNorm, int curLines, double allOutMarginNorm = 0.0,
            bool rawPoints = false) noexcept {
    fhTb = &tb;
    finiteMargin = std::isfinite(outMarginNorm);
    isRawPoints = rawPoints;
    clampedMargin = finiteMargin ? std::max(0.0, outMarginNorm) : 0.0;
    allOutMargin = std::isfinite(allOutMarginNorm) ? std::max(0.0, allOutMarginNorm) : 0.0;
    baseLines = curLines;
    terminalLines = tb.terminalLines();
    const double mFrac = std::clamp(1.0 - clampedMargin, 0.5, 1.0);
    const double aFrac = std::clamp(1.0 - allOutMargin, 0.5, 1.0);

    for (int d = 0; d < MAX_HORIZON_OFFSETS; ++d) {
      scalePts_[d] = 0.0;
      theoMax_[d] = 0.0;
      groundedCap_[d] = 0.0;
      allOutCap_[d] = 0.0;
      for (int h = 0; h < NN_HORIZON_DIM; ++h) {
        horizon_[d][h] = 0.0f;
      }
    }

    // Single backward DP over [max(0, curLines) .. terminalLines - 1] matches
    // fhTheoreticalMaxScore(curLines + d, terminalLines, 0.0) identically for all d in [0..15].
    const int dpMinLine = std::max(0, curLines);
    if (terminalLines > dpMinLine) {
      if (terminalLines - dpMinLine <= FH_MAX_SUPPORTED_LINES) {
        double dp[4] = {0.0, 0.0, 0.0, 0.0};
        for (int l = terminalLines - 1; l >= dpMinLine; --l) {
          double best = 0.0;
          for (int lc = 1; lc <= 4; ++lc) {
            const double cand = fhRewardAtLines18Start(l, lc) + dp[lc - 1];
            if (cand > best) {
              best = cand;
            }
          }
          const int d = l - curLines;
          if (d >= 0 && d < MAX_HORIZON_OFFSETS) {
            theoMax_[d] = best;
          }
          dp[3] = dp[2];
          dp[2] = dp[1];
          dp[1] = dp[0];
          dp[0] = best;
        }
      } else {
        for (int d = 0; d < MAX_HORIZON_OFFSETS; ++d) {
          const int l = curLines + d;
          if (l >= 0 && l < terminalLines) {
            theoMax_[d] = fhTheoreticalMaxScore(l, terminalLines, 0.0);
          }
        }
      }
    }

    for (int d = 0; d < MAX_HORIZON_OFFSETS; ++d) {
      const int l = curLines + d;
      if (l < 0 || l >= terminalLines) {
        continue;
      }
      const double tMax = theoMax_[d];
      fillFhHorizonFeaturesWithTheoMax(l, terminalLines, tMax, horizon_[d]);
      if (isRawPoints) {
        scalePts_[d] = FH_POINT_UNIT;
        groundedCap_[d] = std::max(0.0, tMax - clampedMargin * FH_POINT_UNIT);
        allOutCap_[d] = std::max(0.0, tMax - allOutMargin * FH_POINT_UNIT);
      } else {
        double emptyL = tb.hasLineCount(l) ? tb.emptyBoardValueAt(l) : MISSING_BOARD_VALUE;
        if (!(emptyL > 0.0) || !std::isfinite(emptyL)) {
          emptyL = FH_FALLBACK_SCORING_EFFICIENCY * tMax;
        }
        scalePts_[d] = emptyL;
        groundedCap_[d] = tMax * mFrac;
        allOutCap_[d] = tMax * aFrac;
      }
    }
  }

  int offsetIdx(int lines) const noexcept {
    const int d = lines - baseLines;
    return (d >= 0 && d < MAX_HORIZON_OFFSETS) ? d : -1;
  }

  const float *horizonAt(int lines) const noexcept {
    const int d = offsetIdx(lines);
    return (d >= 0 && lines < terminalLines) ? horizon_[d] : nullptr;
  }

  double toPtsUnmargined(int lines, double evNn) const noexcept {
    if (lines >= terminalLines || !(evNn > 0.0) || !std::isfinite(evNn)) {
      return 0.0;
    }
    const int d = offsetIdx(lines);
    if (d < 0 || !(scalePts_[d] > 0.0)) {
      return 0.0;
    }
    return std::min(theoMax_[d], evNn * scalePts_[d]);
  }

  double toPtsAllOut(int lines, double evNn) const noexcept {
    if (lines >= terminalLines || !std::isfinite(evNn)) {
      return 0.0;
    }
    const double u = evNn - allOutMargin;
    if (!(u > 0.0)) {
      return 0.0;
    }
    const int d = offsetIdx(lines);
    if (d < 0 || !(scalePts_[d] > 0.0)) {
      return 0.0;
    }
    return std::min(allOutCap_[d], u * scalePts_[d]);
  }

  double toPtsGrounded(int lines, double evNn) const noexcept {
    if (!finiteMargin || lines >= terminalLines || !std::isfinite(evNn)) {
      return 0.0;
    }
    const double u = evNn - clampedMargin;
    if (!(u > 0.0)) {
      return 0.0;
    }
    const int d = offsetIdx(lines);
    if (d < 0 || !(scalePts_[d] > 0.0)) {
      return 0.0;
    }
    return std::min(groundedCap_[d], u * scalePts_[d]);
  }

  // Exact lookup in fhTb; sets `exactTermOut = true` and returns true when lines >= terminalLines
  // (exact 0.0 continuation past the horizon cutoff).
  bool lookupExact(int lines, bool fitsKey, BoardKey key, float *outRow,
                   bool &exactTermOut) const noexcept {
    exactTermOut = false;
    if (lines >= terminalLines) {
      exactTermOut = true;
      return true;
    }
    return fhTb != nullptr && fitsKey && fhTb->lookupSlice(lines, key, outRow);
  }
};

// Evaluates a single finite-horizon RT leaf board at `nl = fromLines + lc` in raw NES points:
//   - nl >= terminalLines -> exact 0.0 continuation (returns true, grounded).
//   - in-TB hit -> exact fhTb.lookupSlice(nl, ...) (returns true, grounded).
//   - out-of-TB -> 1..4 member ensemble pointwise-min prediction scaled by `scaler` with spawn
//     gating (returns false): `qGOut` applies `outMargin` (grounded channel), and optional `qUOut`
//     applies `allOutMargin` (all-OUT channel used only when no sibling hits TB).
template <typename FhTbType>
inline bool evalFhRtBellmanLeaf20(const uint16_t afterRows[BOARD_ROWS], int startRow, uint8_t lc,
                                  int fromLines, int K, const FhBellmanScaler<FhTbType> &scaler,
                                  const FhBoundaryEnsemble &ensemble, double *qGOut,
                                  double *qUOut) noexcept {
  const int vpb = NUM_PIECES * K;
  const double rew = fhRewardAtLines18Start(fromLines, lc);
  const int nl = fromLines + static_cast<int>(lc);
  BoardKey ak{};
  const bool fits = (nl < scaler.terminalLines) && encodeBoardKey(afterRows, ak, startRow);
  float tbRow[MAX_RT_VALUES_PER_BOARD];
  bool exactTerm = false;
  if (scaler.lookupExact(nl, fits, ak, tbRow, exactTerm)) {
    if (exactTerm) {
      for (int o = 0; o < vpb; ++o) {
        qGOut[o] = rew;
        if (qUOut != nullptr) {
          qUOut[o] = rew;
        }
      }
    } else {
      for (int o = 0; o < vpb; ++o) {
        const double q = rew + std::max(0.0, static_cast<double>(tbRow[o]));
        qGOut[o] = q;
        if (qUOut != nullptr) {
          qUOut[o] = q;
        }
      }
    }
    return true;
  }

  const uint8_t spawnMask = computeSpawnableMask20(afterRows);
  const int d = scaler.offsetIdx(nl);
  const double scalePts = (d >= 0) ? scaler.scalePts_[d] : 0.0;
  if (spawnMask == 0U
      || !(scalePts > 0.0)
      || ensemble.empty()
      || (!scaler.finiteMargin && qUOut == nullptr)) {
    for (int o = 0; o < vpb; ++o) {
      qGOut[o] = rew;
      if (qUOut != nullptr) {
        qUOut[o] = rew;
      }
    }
    return false;
  }

  float nnRow[MAX_RT_VALUES_PER_BOARD];
  evalEnsembleRtRowMin(ensemble, afterRows, K, nnRow, scaler.horizon_[d]);
  const double groundedCap = scaler.groundedCap_[d];
  const double allOutCap = scaler.allOutCap_[d];
  const double margin = scaler.clampedMargin;
  const double allOutMargin = scaler.allOutMargin;
  const bool finiteMargin = scaler.finiteMargin;

  for (int p = 0; p < NUM_PIECES; ++p) {
    const bool canSpawn = ((spawnMask >> p) & 1U) != 0U;
    for (int kb = 0; kb < K; ++kb) {
      const int o = rtValueIndex(p, kb, K);
      if (!canSpawn) {
        qGOut[o] = rew;
        if (qUOut != nullptr) {
          qUOut[o] = rew;
        }
        continue;
      }
      const double raw = static_cast<double>(nnRow[o]);
      double gPts = 0.0;
      if (finiteMargin && std::isfinite(raw)) {
        const double u = raw - margin;
        if (u > 0.0) {
          gPts = std::min(groundedCap, u * scalePts);
        }
      }
      qGOut[o] = rew + gPts;
      if (qUOut != nullptr) {
        double uPts = 0.0;
        if (std::isfinite(raw)) {
          const double u = raw - allOutMargin;
          if (u > 0.0) {
            uPts = std::min(allOutCap, u * scalePts);
          }
        }
        qUOut[o] = rew + uPts;
      }
    }
  }
  return false;
}

template <typename FhTbType>
inline bool evalFhRtBellmanLeaf20(const uint16_t afterRows[BOARD_ROWS], int startRow, uint8_t lc,
                                  int fromLines, int K, const FhBellmanScaler<FhTbType> &scaler,
                                  const TinyDasNet &nn, double *qGOut, double *qUOut) noexcept {
  return evalFhRtBellmanLeaf20(afterRows, startRow, lc, fromLines, K, scaler,
                               makeSingleNetEnsemble(&nn), qGOut, qUOut);
}

// Unified exact phantom-collapsed RT Bellman teacher implementation shared by stationary
// `labelDecisionRtBellman20` and finite-horizon `labelDecisionFhRtBellman20`.
template <typename Policy>
inline bool labelDecisionRtBellmanImpl20(
    const Board20 &board, int curPiece, int nextPiece, int dasCharge, int curLines,
    uint8_t crisisTier, uint32_t sourceGame, int K,
    const std::array<std::array<double, NUM_PIECES>, NUM_PIECES> &transProb,
    const DasRtMoveTables &tables, bool distinctMarginPass, int tier2Ply3K2, const Policy &policy,
    RtBellmanLabelScratch &sc, OutOfTbTeacherDecisionRec &recOut,
    std::vector<OutOfTbTeacherMoveRec> &movesOut, bool tier4Ply3 = false) {
  const int vpb = NUM_PIECES * K;
  const bool use2Step = (tier2Ply3K2 > 0)
                        && (crisisTier == 2U
                            || crisisTier == 3U
                            || (crisisTier == OUT_OF_TB_TIER_FRONTIER && tier4Ply3));

  RtDecisionWorkspace &ws1 = *sc.ws1;
  RtDecisionWorkspace &ws2 = *sc.ws2;
  RtDecisionWorkspace &ws3 = *sc.ws3;

  ws1.search(tables, board, curPiece, &dasCharge, 1, /*forceZeroRt=*/false);
  const int nCells1 = ws1.numCells();
  if (nCells1 <= 0 || nCells1 > DAS_MAX_LOCK_MOVES) {
    return false;
  }

  computeBestBucketForCells(ws1, K, sc.bestBucket1.data());

  std::memcpy(recOut.rows, board.rows(), sizeof(recOut.rows));
  recOut.moveOffset = 0U;
  recOut.moveCount = static_cast<uint16_t>(nCells1);
  recOut.curPiece = static_cast<int8_t>(curPiece);
  recOut.nextPiece = static_cast<int8_t>(nextPiece);
  recOut.dasCharge = static_cast<int8_t>(dasCharge);
  recOut.crisisTier = crisisTier;
  recOut.hasRolloutQ = 0U;
  recOut.reserved0 = 0U;
  recOut.lines = static_cast<uint16_t>(curLines);
  recOut.reserved1 = 0U;
  recOut.sourceGame = sourceGame;
  movesOut.assign(static_cast<size_t>(nCells1), OutOfTbTeacherMoveRec{});

  bool anyDecisionHitTb = false;
  uint16_t after1[BOARD_ROWS];
  uint16_t after3[BOARD_ROWS];

  auto collapseWs2Direct = [&]() noexcept -> double {
    const RtDecisionWorkspace::Choice ch =
        ws2.chooseAction(0, K, transProb[static_cast<size_t>(nextPiece)]);
    if (!ch.any) {
      return 0.0;
    }
    assert(ch.value > -1e20);
    return std::max(0.0, ch.value);
  };

  auto collapseWs2FromBuf = [&](int nCells2, const std::vector<double> &qBuf) noexcept -> double {
    for (int j = 0; j < nCells2; ++j) {
      std::memcpy(ws2.q(j), &qBuf[static_cast<size_t>(j) * MAX_RT_VALUES_PER_BOARD],
                  static_cast<size_t>(vpb) * sizeof(double));
    }
    return collapseWs2Direct();
  };

  auto collapseWs3Direct = [&](int p3, const int *startBuckets, int numStarts3, double rew2,
                               double dFac2, double *q2Dst) noexcept {
    for (int s = 0; s < numStarts3; ++s) {
      const RtDecisionWorkspace::Choice ch3 =
          ws3.chooseAction(s, K, transProb[static_cast<size_t>(p3)]);
      const double v3 = ch3.any ? std::max(0.0, ch3.value) : 0.0;
      q2Dst[rtValueIndex(p3, startBuckets[s], K)] = rew2 + dFac2 * v3;
    }
  };

  auto collapseWs3FromBuf = [&](int nCells3, const std::vector<double> &qBuf, int p3,
                                const int *startBuckets, int numStarts3, double rew2, double dFac2,
                                double *q2Dst) noexcept {
    for (int m = 0; m < nCells3; ++m) {
      std::memcpy(ws3.q(m), &qBuf[static_cast<size_t>(m) * MAX_RT_VALUES_PER_BOARD],
                  static_cast<size_t>(vpb) * sizeof(double));
    }
    collapseWs3Direct(p3, startBuckets, numStarts3, rew2, dFac2, q2Dst);
  };

  for (int i = 0; i < nCells1; ++i) {
    const uint8_t lc1 = ws1.computeAfterRows(board, curPiece, i, after1);
    const int endingBucket1 = sc.bestBucket1[static_cast<size_t>(i)];
    const int nl1 = policy.nextLines(curLines, lc1);
    const int sr1 = (lc1 == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                      static_cast<int>(ws1.cell(i).y)))
                               : 0;
    OutOfTbTeacherMoveRec &mr = movesOut[static_cast<size_t>(i)];
    std::memcpy(mr.afterRows, after1, sizeof(mr.afterRows));
    mr.linesCleared = lc1;
    mr.endingDasBucket = static_cast<uint8_t>(endingBucket1);
    mr.reserved0 = 0U;

    double fixedCont = 0.0;
    uint8_t fixedFlags = 0U;
    if (policy.lookupPly1(after1, sr1, nl1, nextPiece, endingBucket1, fixedCont, fixedFlags)) {
      mr.flags = fixedFlags;
      sc.tmp1[static_cast<size_t>(i)] = {fixedCont, fixedCont, true};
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
      recOut = {};
      movesOut.clear();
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
        double *qU = (distinctMarginPass && !anyDecisionHitTb)
                         ? &sc.q2U[static_cast<size_t>(j) * MAX_RT_VALUES_PER_BOARD]
                         : nullptr;
        if (policy.evalLeaf(after2.data(), sr2, lc2, nl1, ws2.q(j), qU)) {
          anyDecisionHitTb = true;
        }
      }
      const double contG = collapseWs2Direct();
      const double contU =
          (distinctMarginPass && !anyDecisionHitTb) ? collapseWs2FromBuf(nCells2, sc.q2U) : contG;
      sc.tmp1[static_cast<size_t>(i)] = {contG, contU, false};
      continue;
    }

    // Depth-consistent 2-step RT beam Bellman:
    //   1. Keep all exact ply-2 cells (in-TB or past terminalLines).
    //   2. Rank all out-of-TB ply-2 cells globally and mask unexpanded cells with -1e30.
    //   3. Expand top-k2 out-of-TB ply-2 cells across ALL reachable ending buckets kb2 in
    //      bucketMask2[j] using one multi-DAS ws3.search per p3 in 0..6.
    computeBucketMasksForCells(ws2, K, sc.bucketMask2.data(), sc.bestBucket2.data());
    sc.outCells2.clear();

    for (int j = 0; j < nCells2; ++j) {
      auto &after2 = sc.afterRows2[static_cast<size_t>(j)];
      const uint8_t lc2 = ws2.computeAfterRows(b1, nextPiece, j, after2.data());
      sc.lc2[static_cast<size_t>(j)] = lc2;
      const int sr2 = (lc2 == 0) ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                        static_cast<int>(ws2.cell(j).y)))
                                 : 0;
      double *qG = ws2.q(j);
      double *qU = (distinctMarginPass && !anyDecisionHitTb)
                       ? &sc.q2U[static_cast<size_t>(j) * MAX_RT_VALUES_PER_BOARD]
                       : nullptr;

      if (policy.lookupPly2Exact(after2.data(), sr2, lc2, nl1, qG, qU)) {
        anyDecisionHitTb = true;
      } else {
        for (int o = 0; o < vpb; ++o) {
          qG[o] = OUT_OF_TB_RT_BEAM_MASK_SENTINEL;
        }
        if (qU != nullptr) {
          for (int o = 0; o < vpb; ++o) {
            qU[o] = OUT_OF_TB_RT_BEAM_MASK_SENTINEL;
          }
        }
        const int bestKb2 = static_cast<int>(sc.bestBucket2[static_cast<size_t>(j)]);
        const double sc2 = policy.screenOutPly2(after2.data(), lc2, nl1, nextPiece, bestKb2);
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
        const double rew2 = policy.reward(nl1, lc2);
        const double dFac2 = policy.discount(lc2);
        const int nl2 = policy.nextLines(nl1, lc2);
        const uint8_t mask2 = sc.bucketMask2[static_cast<size_t>(j)];
        double *q2G = ws2.q(j);
        double *q2U = (distinctMarginPass && !anyDecisionHitTb)
                          ? &sc.q2U[static_cast<size_t>(j) * MAX_RT_VALUES_PER_BOARD]
                          : nullptr;
        for (int o = 0; o < vpb; ++o) {
          q2G[o] = rew2;
        }
        if (q2U != nullptr) {
          for (int o = 0; o < vpb; ++o) {
            q2U[o] = rew2;
          }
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
        if (numStarts3 == 0 || dFac2 == 0.0 || policy.isPastTerminal(nl2)) {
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
            double *q3U = (distinctMarginPass && !anyDecisionHitTb)
                              ? &sc.q3U[static_cast<size_t>(m) * MAX_RT_VALUES_PER_BOARD]
                              : nullptr;
            if (policy.evalLeaf(after3, sr3, lc3, nl2, ws3.q(m), q3U)) {
              anyDecisionHitTb = true;
            }
          }

          collapseWs3Direct(p3, startBuckets, numStarts3, rew2, dFac2, q2G);
          if (distinctMarginPass && !anyDecisionHitTb) {
            collapseWs3FromBuf(nCells3, sc.q3U, p3, startBuckets, numStarts3, rew2, dFac2, q2U);
          }
        }
      }
    }

    const double contG = collapseWs2Direct();
    const double contU =
        (distinctMarginPass && !anyDecisionHitTb) ? collapseWs2FromBuf(nCells2, sc.q2U) : contG;
    sc.tmp1[static_cast<size_t>(i)] = {contG, contU, false};
  }

  // Apply decision-wide uniform margin channel across all sibling ply-1 moves (grounded channel
  // when any sibling hits TB, else all-OUT channel).
  float bestBellmanQ = 0.0f;
  for (int i = 0; i < nCells1; ++i) {
    OutOfTbTeacherMoveRec &mr = movesOut[static_cast<size_t>(i)];
    const double rew1 = policy.reward(curLines, mr.linesCleared);
    const double dFac1 = policy.discount(mr.linesCleared);
    const auto &tm = sc.tmp1[static_cast<size_t>(i)];
    const double cont =
        tm.fixed ? tm.contGrounded : (anyDecisionHitTb ? tm.contGrounded : tm.contAllOut);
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

template <typename RtTbType> struct StationaryRtBellmanPolicy {
  const RtTbType &rtTb;
  const TinyDasNet &nn;
  StepDiscountTable20 disc;
  RngMode rngMode;
  int K;
  double clampedMargin;
  double clampedAllOutMargin;

  double reward(int /*fromLines*/, uint8_t lc) const noexcept { return REWARD_NORM_TETRIS[lc]; }
  double discount(uint8_t lc) const noexcept { return disc.f[lc]; }
  int nextLines(int /*fromLines*/, uint8_t /*lc*/) const noexcept { return 0; }
  bool isPastTerminal(int /*lines*/) const noexcept { return false; }

  bool lookupPly1(const uint16_t after1[BOARD_ROWS], int sr1, int /*nl1*/, int nextPiece,
                  int endingBucket1, double &contOut, uint8_t &flagsOut) const noexcept {
    BoardKey ak1{};
    float tbRow1[MAX_RT_VALUES_PER_BOARD];
    if (encodeBoardKey(after1, ak1, sr1) && rtTb.lookup(ak1, tbRow1)) {
      contOut =
          std::max(0.0, static_cast<double>(tbRow1[rtValueIndex(nextPiece, endingBucket1, K)]));
      flagsOut = OUT_OF_TB_MOVE_FLAG_IN_TB | OUT_OF_TB_MOVE_FLAG_SUPERVISED;
      return true;
    }
    return false;
  }

  bool lookupPly2Exact(const uint16_t after2[BOARD_ROWS], int sr2, uint8_t lc2, int /*nl1*/,
                       double *qGOut, double *qUOut) const noexcept {
    const double rew2 = REWARD_NORM_TETRIS[lc2];
    const double dFac2 = disc.f[lc2];
    BoardKey ak2{};
    float tbRow2[MAX_RT_VALUES_PER_BOARD];
    if (encodeBoardKey(after2, ak2, sr2) && rtTb.lookup(ak2, tbRow2)) {
      const int vpb = NUM_PIECES * K;
      for (int o = 0; o < vpb; ++o) {
        const double q = rew2 + dFac2 * std::max(0.0, static_cast<double>(tbRow2[o]));
        qGOut[o] = q;
        if (qUOut != nullptr) {
          qUOut[o] = q;
        }
      }
      return true;
    }
    return false;
  }

  double screenOutPly2(const uint16_t after2[BOARD_ROWS], uint8_t lc2, int /*nl1*/, int nextPiece,
                       int bestKb2) const noexcept {
    return REWARD_NORM_TETRIS[lc2]
           + disc.f[lc2] * evalNnNextPieceExpectedRt(nn, after2, rngMode, nextPiece, bestKb2, K);
  }

  bool evalLeaf(const uint16_t afterRows[BOARD_ROWS], int sr, uint8_t lc, int /*fromLines*/,
                double *qGOut, double *qUOut) const noexcept {
    return evalRtBellmanLeaf20(afterRows, sr, lc, K, disc, rtTb, nn, clampedMargin, qGOut, qUOut,
                               clampedAllOutMargin);
  }
};

template <typename FhTbType> struct FhRtBellmanPolicy {
  const FhTbType &fhTb;
  const FhBoundaryEnsemble &ensemble;
  const FhBellmanScaler<FhTbType> &scaler;
  RngMode rngMode;
  int K;
  int terminalLines;

  double reward(int fromLines, uint8_t lc) const noexcept {
    return fhRewardAtLines18Start(fromLines, lc);
  }
  double discount(uint8_t /*lc*/) const noexcept { return 1.0; }
  int nextLines(int fromLines, uint8_t lc) const noexcept {
    return fromLines + static_cast<int>(lc);
  }
  bool isPastTerminal(int lines) const noexcept { return lines >= terminalLines; }

  bool lookupPly1(const uint16_t after1[BOARD_ROWS], int sr1, int nl1, int nextPiece,
                  int endingBucket1, double &contOut, uint8_t &flagsOut) const noexcept {
    if (nl1 >= terminalLines) {
      // Exact horizon cutoff: continuation is 0.0 by definition; omit SUPERVISED so SRNNF001 is
      // never supervised past terminalLines.
      contOut = 0.0;
      flagsOut = OUT_OF_TB_MOVE_FLAG_IN_TB | OUT_OF_TB_MOVE_FLAG_TERMINAL;
      return true;
    }
    BoardKey ak1{};
    float tbRow1[MAX_RT_VALUES_PER_BOARD];
    if (encodeBoardKey(after1, ak1, sr1) && fhTb.lookupSlice(nl1, ak1, tbRow1)) {
      contOut =
          std::max(0.0, static_cast<double>(tbRow1[rtValueIndex(nextPiece, endingBucket1, K)]));
      flagsOut = OUT_OF_TB_MOVE_FLAG_IN_TB | OUT_OF_TB_MOVE_FLAG_SUPERVISED;
      return true;
    }
    return false;
  }

  bool lookupPly2Exact(const uint16_t after2[BOARD_ROWS], int sr2, uint8_t lc2, int nl1,
                       double *qGOut, double *qUOut) const noexcept {
    const double rew2 = fhRewardAtLines18Start(nl1, lc2);
    const int nl2 = nl1 + static_cast<int>(lc2);
    BoardKey ak2{};
    const bool fits2 = (nl2 < terminalLines) && encodeBoardKey(after2, ak2, sr2);
    float tbRow2[MAX_RT_VALUES_PER_BOARD];
    bool exactTerm2 = false;
    if (scaler.lookupExact(nl2, fits2, ak2, tbRow2, exactTerm2)) {
      const int vpb = NUM_PIECES * K;
      if (exactTerm2) {
        for (int o = 0; o < vpb; ++o) {
          qGOut[o] = rew2;
          if (qUOut != nullptr) {
            qUOut[o] = rew2;
          }
        }
      } else {
        for (int o = 0; o < vpb; ++o) {
          const double q = rew2 + std::max(0.0, static_cast<double>(tbRow2[o]));
          qGOut[o] = q;
          if (qUOut != nullptr) {
            qUOut[o] = q;
          }
        }
      }
      return true;
    }
    return false;
  }

  double screenOutPly2(const uint16_t after2[BOARD_ROWS], uint8_t lc2, int nl1, int nextPiece,
                       int bestKb2) const noexcept {
    const double rew2 = fhRewardAtLines18Start(nl1, lc2);
    const int nl2 = nl1 + static_cast<int>(lc2);
    const double ev = evalEnsembleNextPieceExpectedRtMin(ensemble, after2, rngMode, nextPiece,
                                                         bestKb2, K, scaler.horizonAt(nl2));
    return rew2 + scaler.toPtsUnmargined(nl2, ev);
  }

  bool evalLeaf(const uint16_t afterRows[BOARD_ROWS], int sr, uint8_t lc, int fromLines,
                double *qGOut, double *qUOut) const noexcept {
    return evalFhRtBellmanLeaf20(afterRows, sr, lc, fromLines, K, scaler, ensemble, qGOut, qUOut);
  }
};

} // namespace detail

// Bounded beam ply-3 FH RT TB-re-entry checker at `(board, curPiece, nextPiece, dasCharge,
// curLines)`. Screens top-`k1` ply-1 cells and top-`k2` ply-2 moves in raw NES points using
// a 1..4 member finite-horizon ensemble + FhBellmanScaler, then checks whether ANY reachable ply-3
// placement either reaches `terminalLines` (exact 0.0 continuation) or lands inside `fhTb`'s board
// key set. For IndexedFhDasTablebase, checks flatIndex() directly without touching slice pages.
template <typename FhTbType>
inline bool hasPly3TbReentryFhRt20(const Board20 &board, int curPiece, int nextPiece, int dasCharge,
                                   int curLines, const FhTbType &fhTb,
                                   const FhBoundaryEnsemble &ensemble,
                                   const DasRtMoveTables &tables, RngMode rngMode, int k1, int k2,
                                   RtDecisionWorkspace &ws1) noexcept {
  if (!fhTb.isLoaded()
      || !fhTb.hasLineCount(curLines)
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
  const int K = fhTb.numDasBuckets();
  if (!isValidDasBucketCount(K)) {
    return false;
  }
  FhBoundaryEnsemble validatedEns{};
  const bool hasNn = !ensemble.empty()
                     && validateFhBoundaryEnsemble(ensemble.nets.data(), ensemble.count,
                                                   fhTb.levelBand(), K, rngMode, validatedEns)
                     && validatedEns.isFiniteHorizon();
  detail::FhBellmanScaler<FhTbType> scaler;
  scaler.init(fhTb, /*outMargin=*/0.0, curLines, /*allOutMargin=*/0.0,
              hasNn && validatedEns.isFhRawPoints());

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
    uint8_t lc;
  };
  BeamCand cands1[DAS_MAX_LOCK_MOVES];
  uint16_t after1[BOARD_ROWS];
  for (int i = 0; i < nCells1; ++i) {
    const uint8_t lc1 = ws1.computeAfterRows(board, curPiece, i, after1);
    const int kb1 = bestBucket1[i];
    const int nl1 = curLines + static_cast<int>(lc1);
    if (nl1 >= scaler.terminalLines) {
      return true;
    }
    double sc1 = fhRewardAtLines18Start(curLines, lc1);
    if (hasNn) {
      const float v1 = evalEnsemblePieceBucketMin(validatedEns, after1, nextPiece, kb1, K,
                                                  scaler.horizonAt(nl1));
      sc1 += scaler.toPtsUnmargined(nl1, static_cast<double>(v1));
    }
    cands1[i] = {sc1, i, static_cast<uint8_t>(kb1), lc1};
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

  for (int ci1 = 0; ci1 < keep1; ++ci1) {
    const int idx1 = cands1[ci1].idx;
    const int nl1 = curLines + static_cast<int>(cands1[ci1].lc);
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
      const int nl2 = nl1 + static_cast<int>(lc2);
      if (nl2 >= scaler.terminalLines) {
        return true;
      }
      double sc2 = fhRewardAtLines18Start(nl1, lc2);
      if (hasNn) {
        const double ev = evalEnsembleNextPieceExpectedRtMin(
            validatedEns, after2, rngMode, nextPiece, kb2, K, scaler.horizonAt(nl2));
        sc2 += scaler.toPtsUnmargined(nl2, ev);
      }
      cands2[j] = {sc2, j, static_cast<uint8_t>(kb2), lc2};
    }

    const int keep2 = std::min(pl2.count, std::min(k2, MAX_RT_PLY3_BEAM));
    if (keep2 < pl2.count) {
      std::partial_sort(cands2, cands2 + keep2, cands2 + pl2.count, cmpCand);
    } else {
      std::sort(cands2, cands2 + pl2.count, cmpCand);
    }

    for (int ci2 = 0; ci2 < keep2; ++ci2) {
      const int nl2 = nl1 + static_cast<int>(cands2[ci2].lc);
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
          const int nl3 = nl2 + static_cast<int>(lc3);
          if (nl3 >= scaler.terminalLines) {
            return true;
          }
          const int sr3 = (lc3 == 0) ? std::max(0, std::min(static_cast<int>(b2.topNonEmptyRow),
                                                            static_cast<int>(m3.y)))
                                     : 0;
          BoardKey ak3{};
          if (!encodeBoardKey(after3, ak3, sr3)) {
            continue;
          }
          if (fhTb.hasLineCount(nl3) && fhTb.contains(ak3)) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

template <typename FhTbType>
inline bool hasPly3TbReentryFhRt20(const Board20 &board, int curPiece, int nextPiece, int dasCharge,
                                   int curLines, const FhTbType &fhTb, const TinyDasNet *nn,
                                   const DasRtMoveTables &tables, RngMode rngMode, int k1, int k2,
                                   RtDecisionWorkspace &ws1) noexcept {
  return hasPly3TbReentryFhRt20(board, curPiece, nextPiece, dasCharge, curLines, fhTb,
                                makeSingleNetEnsemble(nn), tables, rngMode, k1, k2, ws1);
}

// Labels every unique ply-1 lock cell of a stationary NB RT crisis decision `(board, curPiece,
// nextPiece, dasCharge)` using the exact `RtDecisionWorkspace` phantom-collapsed RT Bellman
// operator grounded in authoritative `rtTb` + frozen teacher `nn`:
//   - Emits 1 OutOfTbTeacherMoveRec per unique ply-1 cell with endingDasBucket =
//     bestBucketForCell[i].
//   - Tier 1 (or tier2Ply3K2 == 0): exact 1-step RT Bellman from `(b', nextPiece,
//     dasBucketRepresentativeCharge(endingDasBucket, K))`.
//   - Tier 2 & Tier 3 (tier2Ply3K2 >= 1): depth-consistent 2-step RT beam Bellman with -1e30
//     masking on unexpanded out-of-TB ply-2 cells.
//   - Applies `outMargin` / `allOutMargin` (in stationary normalized-Tetris units) uniformly across
//     the decision: if ANY ply-1 cell hits a TB leaf, all OUT leaves of all sibling ply-1 cells
//     subtract `outMargin`; otherwise all siblings subtract `allOutMargin` (default 0.0). No upper
//     value clamping is applied so OOD hallucinations remain visible to health gates.
template <typename RtTbType>
inline bool labelDecisionRtBellman20(
    const Board20 &board, int curPiece, int nextPiece, int dasCharge, uint8_t crisisTier,
    uint32_t sourceGame, const RtTbType &rtTb, const TinyDasNet &nn, const DasRtMoveTables &tables,
    double outMargin, int tier2Ply3K2, RtBellmanLabelScratch &sc, OutOfTbTeacherDecisionRec &recOut,
    std::vector<OutOfTbTeacherMoveRec> &movesOut, double allOutMargin = 0.0) {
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
      || crisisTier > 3U
      || !std::isfinite(allOutMargin)
      || allOutMargin < 0.0) {
    return false;
  }
  const int K = rtTb.numDasBuckets();
  const RngMode rngMode = rtTb.rngMode();
  if (!isValidDasBucketCount(K)
      || !nn.isLoaded()
      || nn.isFiniteHorizon()
      || !nnSupportsDasBuckets(nn, K)
      || nn.rngMode != rngMode
      || !nnLevelMatches(nn, rtTb.level())) {
    return false;
  }
  const StepDiscountTable20 disc = StepDiscountTable20::make(rtTb.gamma(), rtTb.discountMode());
  const auto transProb = detail::buildTransitionProbMatrix(rngMode);
  const double clampedMargin = std::isfinite(outMargin) ? std::max(0.0, outMargin) : 0.0;
  const double clampedAllOutMargin = std::max(0.0, allOutMargin);
  const bool distinctMarginPass = (clampedMargin != clampedAllOutMargin);
  const detail::StationaryRtBellmanPolicy<RtTbType> policy{
      rtTb, nn, disc, rngMode, K, clampedMargin, clampedAllOutMargin,
  };
  return detail::labelDecisionRtBellmanImpl20(
      board, curPiece, nextPiece, dasCharge, /*curLines=*/0, crisisTier, sourceGame, K, transProb,
      tables, distinctMarginPass, tier2Ply3K2, policy, sc, recOut, movesOut);
}

// Finite-horizon counterpart of labelDecisionRtBellman20 for SRTBS001 + SRNNF002/SRNNF001:
//   - Labels every unique ply-1 lock cell of `(board, curPiece, nextPiece, dasCharge, curLines)`
//     in undiscounted raw NES points using the exact RtDecisionWorkspace phantom-collapsed RT
//     Bellman operator grounded in authoritative `fhTb` + a 1..4 member finite-horizon ensemble
//     (pointwise minimum across members).
//   - Accepts `crisisTier` in 1..4 (`OUT_OF_TB_TIER_FRONTIER = 4` defaults to exact 1-step Bellman
//     unless `tier4Ply3 == true`).
//   - Any transition with `L + lc >= terminalLines` pays exact continuation 0.0 (no NN query) and
//     counts as grounded (`anyDecisionHitTb = true`); ply-1 exact-terminal clears omit
//     OUT_OF_TB_MOVE_FLAG_SUPERVISED so the student is never supervised past the horizon cutoff.
//   - `outMarginNorm` is in `[0.0, 1.0]` (SRNNF002: 36k-pt units; SRNNF001: fraction of E(L); or
//     `+inf` for strict zero-OUT grounding when any sibling hits TB).
//   - `allOutMarginNorm` is a finite pessimism margin in `[0.0, 1.0)` applied to all-OUT decisions.
template <typename FhTbType>
inline bool
labelDecisionFhRtBellman20(const Board20 &board, int curPiece, int nextPiece, int dasCharge,
                           int curLines, uint8_t crisisTier, uint32_t sourceGame,
                           const FhTbType &fhTb, const FhBoundaryEnsemble &ensemble,
                           const DasRtMoveTables &tables, double outMarginNorm,
                           double allOutMarginNorm, int tier2Ply3K2, RtBellmanLabelScratch &sc,
                           OutOfTbTeacherDecisionRec &recOut,
                           std::vector<OutOfTbTeacherMoveRec> &movesOut, bool tier4Ply3 = false) {
  recOut = {};
  movesOut.clear();
  if (!fhTb.isLoaded()
      || !fhTb.hasLineCount(curLines)
      || curLines < fhTb.minLines()
      || curLines > fhTb.maxLines()
      || curLines >= fhTb.terminalLines()
      || curPiece < 0
      || curPiece >= NUM_PIECES
      || nextPiece < 0
      || nextPiece >= NUM_PIECES
      || dasCharge < 0
      || dasCharge > DAS_MAX_CHARGE
      || crisisTier < 1U
      || crisisTier > OUT_OF_TB_MAX_TIER
      || std::isnan(outMarginNorm)
      || outMarginNorm < 0.0
      || (std::isfinite(outMarginNorm) && outMarginNorm > 1.0)
      || !std::isfinite(allOutMarginNorm)
      || allOutMarginNorm < 0.0
      || allOutMarginNorm >= 1.0) {
    return false;
  }
  const int K = fhTb.numDasBuckets();
  const RngMode rngMode = fhTb.rngMode();
  FhBoundaryEnsemble validatedEns{};
  if (ensemble.empty()
      || !validateFhBoundaryEnsemble(ensemble.nets.data(), ensemble.count, fhTb.levelBand(), K,
                                     rngMode, validatedEns)
      || !validatedEns.isFiniteHorizon()) {
    return false;
  }
  const auto transProb = detail::buildTransitionProbMatrix(rngMode);
  detail::FhBellmanScaler<FhTbType> scaler;
  scaler.init(fhTb, outMarginNorm, curLines, allOutMarginNorm, validatedEns.isFhRawPoints());
  const bool distinctMarginPass =
      (!scaler.finiteMargin || scaler.clampedMargin != scaler.allOutMargin);
  const detail::FhRtBellmanPolicy<FhTbType> policy{
      fhTb, validatedEns, scaler, rngMode, K, fhTb.terminalLines(),
  };
  return detail::labelDecisionRtBellmanImpl20(
      board, curPiece, nextPiece, dasCharge, curLines, crisisTier, sourceGame, K, transProb, tables,
      distinctMarginPass, tier2Ply3K2, policy, sc, recOut, movesOut, tier4Ply3);
}

template <typename FhTbType>
inline bool labelDecisionFhRtBellman20(
    const Board20 &board, int curPiece, int nextPiece, int dasCharge, int curLines,
    uint8_t crisisTier, uint32_t sourceGame, const FhTbType &fhTb, const TinyDasNet &nn,
    const DasRtMoveTables &tables, double outMarginNorm, double allOutMarginNorm, int tier2Ply3K2,
    RtBellmanLabelScratch &sc, OutOfTbTeacherDecisionRec &recOut,
    std::vector<OutOfTbTeacherMoveRec> &movesOut, bool tier4Ply3 = false) {
  return labelDecisionFhRtBellman20(board, curPiece, nextPiece, dasCharge, curLines, crisisTier,
                                    sourceGame, fhTb, makeSingleNetEnsemble(&nn), tables,
                                    outMarginNorm, allOutMarginNorm, tier2Ply3K2, sc, recOut,
                                    movesOut, tier4Ply3);
}

// ---------------- Exact 0-Frame SRTBV003 Pure-Bellman Teacher Labeling ----------------

// Per-worker reusable scratch for labelDecisionV3Bellman20 and classifyOutOfTbCrisisTierV3_20
// (zero per-decision heap allocations; cache-line padded to prevent cross-thread false sharing).
struct alignas(128) V3BellmanLabelScratch {
  struct MoveTmp {
    double contGrounded = 0.0;
    double contAllOut = 0.0;
    bool fixed = false;
  };
  struct ScreenCand {
    double score = 0.0;
    int idx = 0;
  };

  PlacementList pl1{};
  PlacementList pl2{};
  PlacementList pl3{};
  Ply3ReentryScratchV3_20 ply3Scratch{};
  MoveTmp tmp1[MAX_PLACEMENTS] = {};
  std::array<uint16_t, BOARD_ROWS> afterRows1[MAX_PLACEMENTS] = {};
  uint8_t lc1[MAX_PLACEMENTS] = {};
  std::array<uint16_t, BOARD_ROWS> afterRows2[MAX_PLACEMENTS] = {};
  uint8_t lc2[MAX_PLACEMENTS] = {};
  ScreenCand outCells2[MAX_PLACEMENTS] = {};
};

namespace detail {

// Computes a 7-bit mask where bit `p` is 1 iff piece `p` has >= 1 legal move on `afterRows` under
// `(gravity, inputSpeed)`. Fast-paths boards with rows 0..2 empty (~95% of boards).
inline uint8_t computeLegalMoveMaskV3_20(const uint16_t afterRows[BOARD_ROWS], int gravity,
                                         InputSpeed inputSpeed) noexcept {
  if (((afterRows[0] | afterRows[1] | afterRows[2]) & FULL_ROW_MASK) == 0U) {
    return static_cast<uint8_t>((1U << NUM_PIECES) - 1U);
  }
  const Board20 b = Board20::fromRows(afterRows);
  uint8_t mask = 0U;
  for (int p = 0; p < NUM_PIECES; ++p) {
    if (hasAnyLegalMove(b, p, gravity, inputSpeed)) {
      mask = static_cast<uint8_t>(mask | (1U << p));
    }
  }
  return mask;
}

// Evaluates a single 0-frame SRTBV003 leaf board `(afterRows, startRow, lc)` following piece
// `prevPiece` against `(tb, nn)`:
//   - In-TB hits return `true` and set both `qGOut` and `qUOut` to the exact expected TB Q-value.
//   - Out-of-TB boards evaluate `nn.evalAll` once with exact legal-move gating, subtracting
//     `clampedMargin` for `qGOut` (mixed IN/OUT channel) and `clampedAllOutMargin` for `qUOut`
//     (when `needAllOut` is true).
template <typename V3TbType>
inline bool
evalV3BellmanLeaf20(const uint16_t afterRows[BOARD_ROWS], int startRow, uint8_t lc, int prevPiece,
                    int gravity, InputSpeed inputSpeed, const StepDiscountTable20 &disc,
                    const std::array<std::array<double, NUM_PIECES>, NUM_PIECES> &transProb,
                    const V3TbType &tb, const TinyDasNet &nn, double clampedMargin,
                    double clampedAllOutMargin, bool needAllOut, double &qGOut,
                    double &qUOut) noexcept {
  const double rew = REWARD_NORM_TETRIS[lc];
  const double dFac = disc.f[lc];
  if (dFac == 0.0) {
    qGOut = rew;
    qUOut = rew;
    return false;
  }

  BoardKey ak{};
  float tbRow[NUM_PIECES];
  if (encodeBoardKey(afterRows, ak, startRow) && tb.lookup(ak, tbRow)) {
    double expV = 0.0;
    for (int p = 0; p < NUM_PIECES; ++p) {
      const double prob = transProb[static_cast<size_t>(prevPiece)][static_cast<size_t>(p)];
      if (prob > 0.0) {
        expV += prob * std::max(0.0, static_cast<double>(tbRow[p]));
      }
    }
    const double q = rew + dFac * expV;
    qGOut = q;
    qUOut = q;
    return true;
  }

  const uint8_t legalMask = computeLegalMoveMaskV3_20(afterRows, gravity, inputSpeed);
  if (legalMask == 0U) {
    qGOut = rew;
    qUOut = rew;
    return false;
  }

  float nnRow[NUM_PIECES];
  nn.evalAll(afterRows, nnRow);
  double expG = 0.0;
  double expU = 0.0;
  for (int p = 0; p < NUM_PIECES; ++p) {
    if (((legalMask >> p) & 1U) == 0U) {
      continue;
    }
    const double prob = transProb[static_cast<size_t>(prevPiece)][static_cast<size_t>(p)];
    if (prob <= 0.0 || !std::isfinite(nnRow[p])) {
      continue;
    }
    const double raw = static_cast<double>(nnRow[p]);
    if (raw > clampedMargin) {
      expG += prob * (raw - clampedMargin);
    }
    if (needAllOut && raw > clampedAllOutMargin) {
      expU += prob * (raw - clampedAllOutMargin);
    }
  }
  qGOut = rew + dFac * expG;
  qUOut = needAllOut ? (rew + dFac * expU) : qGOut;
  return false;
}

} // namespace detail

// Exact 0-frame SRTBV003 pure-Bellman teacher labeler (10 Hz or 30 Hz):
//   - Labels every legal ply-1 placement of `(board, curPiece, nextPiece)` grounded in
//     authoritative `tb` + frozen teacher `nn` (strictly matching `level`, `rngMode`, and
//     `inputSpeed`, with `outDim == 7`).
//   - Tier 1 (or `tier2Ply3K2 == 0`): exact 1-step Bellman over all legal ply-2 replies of
//     `nextPiece`.
//   - Tier 2 & Tier 3 (`tier2Ply3K2 >= 1`): depth-consistent 2-step beam Bellman — keeps all exact
//     in-TB ply-2 moves, screens out-of-TB ply-2 moves by `r2 + d2 * E[nn]`, and expands only the
//     top `tier2Ply3K2` out-of-TB ply-2 moves across all reachable 3rd pieces `p3`.
//   - Applies decision-wide uniform margin channel across all sibling ply-1 moves (`outMargin`
//     when any sibling/leaf hits `tb`, else `allOutMargin`).
template <typename V3TbType>
inline bool labelDecisionV3Bellman20(const Board20 &board, int curPiece, int nextPiece,
                                     uint8_t crisisTier, uint32_t sourceGame, const V3TbType &tb,
                                     const TinyDasNet &nn, double outMargin, int tier2Ply3K2,
                                     V3BellmanLabelScratch &sc, OutOfTbTeacherDecisionRec &recOut,
                                     std::vector<OutOfTbTeacherMoveRec> &movesOut,
                                     double allOutMargin = 0.0) {
  recOut = {};
  movesOut.clear();
  if (!tb.isLoaded()
      || curPiece < 0
      || curPiece >= NUM_PIECES
      || nextPiece < 0
      || nextPiece >= NUM_PIECES
      || crisisTier < 1U
      || crisisTier > 3U
      || !std::isfinite(outMargin)
      || outMargin < 0.0
      || !std::isfinite(allOutMargin)
      || allOutMargin < 0.0
      || tier2Ply3K2 < 0
      || tier2Ply3K2 > MAX_RT_PLY3_BEAM) {
    return false;
  }
  const RngMode rngMode = tb.rngMode();
  const InputSpeed inputSpeed = tb.inputSpeed();
  const int gravity = getGravity20(tb.level());
  if (!nn.isLoaded()
      || nn.isFiniteHorizon()
      || nn.playMode != PlayMode::NextBox
      || nn.outDim != NUM_PIECES
      || nn.rngMode != rngMode
      || nn.inputSpeed != inputSpeed
      || !nnLevelMatches(nn, tb.level())) {
    return false;
  }

  findPlacements(board, curPiece, gravity, sc.pl1, inputSpeed);
  const int nMoves1 = sc.pl1.count;
  if (nMoves1 <= 0 || nMoves1 > MAX_PLACEMENTS) {
    return false;
  }

  const StepDiscountTable20 disc = StepDiscountTable20::make(tb.gamma(), tb.discountMode());
  const auto transProb = detail::buildTransitionProbMatrix(rngMode);
  const double clampedMargin = std::max(0.0, outMargin);
  const double clampedAllOutMargin = std::max(0.0, allOutMargin);
  const bool distinctMarginPass = (clampedMargin != clampedAllOutMargin);
  const bool use2Step = (tier2Ply3K2 > 0) && (crisisTier == 2U || crisisTier == 3U);

  std::memcpy(recOut.rows, board.rows(), sizeof(recOut.rows));
  recOut.moveOffset = 0U;
  recOut.moveCount = static_cast<uint16_t>(nMoves1);
  recOut.curPiece = static_cast<int8_t>(curPiece);
  recOut.nextPiece = static_cast<int8_t>(nextPiece);
  recOut.dasCharge = static_cast<int8_t>(DAS_MAX_CHARGE);
  recOut.crisisTier = crisisTier;
  recOut.hasRolloutQ = 0U;
  recOut.reserved0 = 0U;
  recOut.lines = 0U;
  recOut.reserved1 = 0U;
  recOut.sourceGame = sourceGame;
  movesOut.assign(static_cast<size_t>(nMoves1), OutOfTbTeacherMoveRec{});

  bool anyDecisionHitTb = false;
  uint16_t after1[BOARD_ROWS];
  uint16_t after3[BOARD_ROWS];
  float tbRow2[NUM_PIECES];
  float screenNnRow[NUM_PIECES];

  for (int i = 0; i < nMoves1; ++i) {
    const CompactPlacement &p1 = sc.pl1.data[i];
    const uint8_t lc1 = applyPlacement20(board, curPiece, p1.rot, p1.x, p1.y, after1);
    const int sr1 =
        (lc1 == 0)
            ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p1.y)))
            : 0;

    OutOfTbTeacherMoveRec &mr = movesOut[static_cast<size_t>(i)];
    std::memcpy(mr.afterRows, after1, sizeof(mr.afterRows));
    mr.linesCleared = lc1;
    mr.endingDasBucket = 0U;
    mr.reserved0 = 0U;

    BoardKey ak1{};
    float v1 = 0.0f;
    if (encodeBoardKey(after1, ak1, sr1) && tb.lookupPiece(ak1, nextPiece, v1)) {
      const double fixedCont = std::max(0.0, static_cast<double>(v1));
      mr.flags = OUT_OF_TB_MOVE_FLAG_IN_TB | OUT_OF_TB_MOVE_FLAG_SUPERVISED;
      sc.tmp1[i] = {fixedCont, fixedCont, true};
      anyDecisionHitTb = true;
      continue;
    }

    const Board20 b1 = Board20::fromRows(after1);
    findPlacements(b1, nextPiece, gravity, sc.pl2, inputSpeed);
    const int nMoves2 = sc.pl2.count;
    if (nMoves2 <= 0) {
      mr.flags = OUT_OF_TB_MOVE_FLAG_TERMINAL | OUT_OF_TB_MOVE_FLAG_SUPERVISED;
      sc.tmp1[i] = {0.0, 0.0, true};
      continue;
    }
    mr.flags = OUT_OF_TB_MOVE_FLAG_SUPERVISED;

    if (!use2Step) {
      double bestG = -std::numeric_limits<double>::infinity();
      double bestU = -std::numeric_limits<double>::infinity();
      for (int j = 0; j < nMoves2; ++j) {
        const CompactPlacement &p2 = sc.pl2.data[j];
        auto &after2 = sc.afterRows2[j];
        const uint8_t lc2 = applyPlacement20(b1, nextPiece, p2.rot, p2.x, p2.y, after2.data());
        const int sr2 =
            (lc2 == 0)
                ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow), static_cast<int>(p2.y)))
                : 0;
        double q2G = 0.0;
        double q2U = 0.0;
        const bool needU = distinctMarginPass && !anyDecisionHitTb;
        if (detail::evalV3BellmanLeaf20(after2.data(), sr2, lc2, nextPiece, gravity, inputSpeed,
                                        disc, transProb, tb, nn, clampedMargin, clampedAllOutMargin,
                                        needU, q2G, q2U)) {
          anyDecisionHitTb = true;
        }
        if (q2G > bestG) {
          bestG = q2G;
        }
        if (q2U > bestU) {
          bestU = q2U;
        }
      }
      sc.tmp1[i] = {std::max(0.0, bestG),
                    (distinctMarginPass && !anyDecisionHitTb) ? std::max(0.0, bestU)
                                                              : std::max(0.0, bestG),
                    false};
      continue;
    }

    // Depth-consistent 2-step beam Bellman: keep all exact in-TB ply-2 moves, and expand only the
    // top `tier2Ply3K2` out-of-TB ply-2 moves by 1 full ply over all reachable 3rd pieces.
    double bestG = -std::numeric_limits<double>::infinity();
    double bestU = -std::numeric_limits<double>::infinity();
    int nOut2 = 0;

    for (int j = 0; j < nMoves2; ++j) {
      const CompactPlacement &p2 = sc.pl2.data[j];
      auto &after2 = sc.afterRows2[j];
      const uint8_t lc2 = applyPlacement20(b1, nextPiece, p2.rot, p2.x, p2.y, after2.data());
      sc.lc2[j] = lc2;
      const int sr2 =
          (lc2 == 0)
              ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow), static_cast<int>(p2.y)))
              : 0;
      const double rew2 = REWARD_NORM_TETRIS[lc2];
      const double dFac2 = disc.f[lc2];
      BoardKey ak2{};
      if (encodeBoardKey(after2.data(), ak2, sr2) && tb.lookup(ak2, tbRow2)) {
        anyDecisionHitTb = true;
        double expV = 0.0;
        for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
          const double prob = transProb[static_cast<size_t>(nextPiece)][static_cast<size_t>(p3)];
          if (prob > 0.0) {
            expV += prob * std::max(0.0, static_cast<double>(tbRow2[p3]));
          }
        }
        const double q2 = rew2 + dFac2 * expV;
        if (q2 > bestG) {
          bestG = q2;
        }
        if (q2 > bestU) {
          bestU = q2;
        }
      } else {
        double sc2 = rew2;
        if (dFac2 != 0.0) {
          const uint8_t mask2 =
              detail::computeLegalMoveMaskV3_20(after2.data(), gravity, inputSpeed);
          if (mask2 != 0U) {
            nn.evalAll(after2.data(), screenNnRow);
            double ev = 0.0;
            for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
              if (((mask2 >> p3) & 1U) == 0U) {
                continue;
              }
              const double prob =
                  transProb[static_cast<size_t>(nextPiece)][static_cast<size_t>(p3)];
              if (prob > 0.0 && std::isfinite(screenNnRow[p3]) && screenNnRow[p3] > 0.0f) {
                ev += prob * static_cast<double>(screenNnRow[p3]);
              }
            }
            sc2 += dFac2 * ev;
          }
        }
        sc.outCells2[nOut2++] = {sc2, j};
      }
    }

    if (nOut2 > 0) {
      const int keep2 = std::min(nOut2, std::max(1, tier2Ply3K2));
      auto cmpScreen = [](const V3BellmanLabelScratch::ScreenCand &a,
                          const V3BellmanLabelScratch::ScreenCand &b) noexcept {
        return (a.score != b.score) ? (a.score > b.score) : (a.idx < b.idx);
      };
      if (keep2 < nOut2) {
        std::partial_sort(sc.outCells2, sc.outCells2 + keep2, sc.outCells2 + nOut2, cmpScreen);
      } else {
        std::sort(sc.outCells2, sc.outCells2 + nOut2, cmpScreen);
      }

      for (int cj = 0; cj < keep2; ++cj) {
        const int j = sc.outCells2[cj].idx;
        const uint8_t lc2 = sc.lc2[j];
        const double rew2 = REWARD_NORM_TETRIS[lc2];
        const double dFac2 = disc.f[lc2];
        double exp3G = 0.0;
        double exp3U = 0.0;

        if (dFac2 != 0.0) {
          const Board20 b2 = Board20::fromRows(sc.afterRows2[j].data());
          const TuckSetupInfo tucks2 = computeTuckSetupInfo(b2);
          for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
            const double prob = transProb[static_cast<size_t>(nextPiece)][static_cast<size_t>(p3)];
            if (prob <= 0.0) {
              continue;
            }
            findPlacements(b2, tucks2, p3, gravity, sc.pl3, inputSpeed);
            if (sc.pl3.count <= 0) {
              continue;
            }
            double best3G = -std::numeric_limits<double>::infinity();
            double best3U = -std::numeric_limits<double>::infinity();
            for (int m = 0; m < sc.pl3.count; ++m) {
              const CompactPlacement &p3m = sc.pl3.data[m];
              const uint8_t lc3 = applyPlacement20(b2, p3, p3m.rot, p3m.x, p3m.y, after3);
              const int sr3 = (lc3 == 0) ? std::max(0, std::min(static_cast<int>(b2.topNonEmptyRow),
                                                                static_cast<int>(p3m.y)))
                                         : 0;
              double q3G = 0.0;
              double q3U = 0.0;
              const bool needU = distinctMarginPass && !anyDecisionHitTb;
              if (detail::evalV3BellmanLeaf20(after3, sr3, lc3, p3, gravity, inputSpeed, disc,
                                              transProb, tb, nn, clampedMargin, clampedAllOutMargin,
                                              needU, q3G, q3U)) {
                anyDecisionHitTb = true;
              }
              if (q3G > best3G) {
                best3G = q3G;
              }
              if (q3U > best3U) {
                best3U = q3U;
              }
            }
            exp3G += prob * std::max(0.0, best3G);
            if (distinctMarginPass && !anyDecisionHitTb) {
              exp3U += prob * std::max(0.0, best3U);
            }
          }
        }

        const double q2G = rew2 + dFac2 * exp3G;
        const double q2U = (distinctMarginPass && !anyDecisionHitTb) ? (rew2 + dFac2 * exp3U) : q2G;
        if (q2G > bestG) {
          bestG = q2G;
        }
        if (q2U > bestU) {
          bestU = q2U;
        }
      }
    }

    const double contG = std::max(0.0, bestG);
    const double contU = (distinctMarginPass && !anyDecisionHitTb) ? std::max(0.0, bestU) : contG;
    sc.tmp1[i] = {contG, contU, false};
  }

  float bestBellmanQ = 0.0f;
  for (int i = 0; i < nMoves1; ++i) {
    OutOfTbTeacherMoveRec &mr = movesOut[static_cast<size_t>(i)];
    const double rew1 = REWARD_NORM_TETRIS[mr.linesCleared];
    const double dFac1 = disc.f[mr.linesCleared];
    const auto &tm = sc.tmp1[i];
    const double cont =
        tm.fixed ? tm.contGrounded : (anyDecisionHitTb ? tm.contGrounded : tm.contAllOut);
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
  size_t tierCounts[OUT_OF_TB_MAX_TIER + 1] = {}; // 1..4
  size_t rolloutRankedCount = 0;
  size_t totalSupervisedChildren = 0;
};

// Converts a frozen stationary SRDIGT02 (or upgraded SRDIGT01) dataset into game-disjoint train
// and validation LabeledDecision20 splits for PlayMode::NextBox (0-frame SRTBV003 with K=1 or
// RT SRTBV004 with K in {2, 3}) or PlayMode::NoNextBox.
// Stationary-only: returns empty outputs on finite-horizon SRDIGT03 datasets (use
// splitOutOfTbTeacherToLabeledFh for SRDIGT03). Sets mv.outIdx = (NoNextBox ? curPiece :
// rtValueIndex(nextPiece, endingDasBucket, K)), dec.sampleWeight = 1.0f, dec.boardInTb = false,
// dec.bestQStar = maxQ, and dec.vStarDim = (NoNextBox ? NUM_PIECES : NUM_PIECES * K).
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
  if (ds.isFiniteHorizon()) {
    if (statsOut != nullptr) {
      *statsOut = st;
    }
    return;
  }
  const PlayMode mode = static_cast<PlayMode>(ds.header.playMode);
  const int K = static_cast<int>(ds.header.numDasBuckets);
  const uint8_t vStarDim =
      static_cast<uint8_t>((mode == PlayMode::NoNextBox) ? NUM_PIECES : (NUM_PIECES * K));

  if (valMod != 1U) {
    trainOut.reserve(ds.decisions.size());
  }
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

// Converts a frozen finite-horizon SRDIGT03 dataset (stored in raw NES points) into
// LabeledDecision20 splits: either raw-point targets V / FH_POINT_UNIT (SRNNF002, when
// `rawPointTargets == true`) or horizon-normalized V / E[V(0, full, L)] (SRNNF001, using `fhTb`
// header+dir metadata only; zero slice payload reads). Returns false with diagnostic `errOut` on
// any metadata mismatch or missing positive empty-board normalization value.
template <typename FhTbType>
inline bool splitOutOfTbTeacherToLabeledFh(
    const OutOfTbTeacherDataset &ds, const FhTbType &fhTb, uint32_t valMod,
    std::vector<LabeledDecision20> &trainOut, std::vector<LabeledDecision20> &valOut,
    std::vector<uint8_t> *valTiersOut = nullptr, OutOfTbTeacherSplitStats *statsOut = nullptr,
    std::string *errOut = nullptr, bool rawPointTargets = false) {
  trainOut.clear();
  valOut.clear();
  if (valTiersOut != nullptr) {
    valTiersOut->clear();
  }
  if (statsOut != nullptr) {
    *statsOut = {};
  }
  if (!fhTb.isLoaded()) {
    if (errOut != nullptr) {
      *errOut = "FH tablebase is not loaded";
    }
    return false;
  }
  if (!outOfTbTeacherHeaderMatchesFhTb(ds, fhTb.header(), errOut)) {
    return false;
  }
  const int termLines = static_cast<int>(ds.fhMeta.terminalLines);
  const int dsMin = static_cast<int>(ds.fhMeta.minLines);
  const int dsMax = static_cast<int>(ds.fhMeta.maxLines);
  // Precompute per-slice denominator for every L in [dsMin .. min(termLines - 1, dsMax + 4)]:
  // FH_POINT_UNIT when rawPointTargets is true, or E[V(0, full, L)] from fhTb otherwise.
  const int needMax = std::min(termLines - 1, dsMax + 4);
  std::vector<double> scaleByLine(static_cast<size_t>(termLines), 0.0);
  for (int l = dsMin; l <= needMax; ++l) {
    if (rawPointTargets) {
      scaleByLine[static_cast<size_t>(l)] = FH_POINT_UNIT;
    } else {
      const double ev = fhTb.hasLineCount(l) ? fhTb.emptyBoardValueAt(l) : MISSING_BOARD_VALUE;
      if (!(ev > 0.0) || !std::isfinite(ev)) {
        if (errOut != nullptr) {
          *errOut = "FH tablebase lacks positive emptyBoardValue at L="
                    + std::to_string(l)
                    + " needed to normalize SRDIGT03";
        }
        return false;
      }
      scaleByLine[static_cast<size_t>(l)] = ev;
    }
  }

  OutOfTbTeacherSplitStats st{};
  const int K = static_cast<int>(ds.header.numDasBuckets);
  const uint8_t vStarDim = static_cast<uint8_t>(NUM_PIECES * K);

  if (valMod != 1U) {
    trainOut.reserve(ds.decisions.size());
  }
  if (valMod > 0U) {
    valOut.reserve(ds.decisions.size() / static_cast<size_t>(valMod) + 16U);
    if (valTiersOut != nullptr) {
      valTiersOut->reserve(valOut.capacity());
    }
  }

  for (const auto &d : ds.decisions) {
    const int curLines = static_cast<int>(d.lines);
    if (curLines < dsMin || curLines > dsMax) {
      if (errOut != nullptr) {
        *errOut = "SRDIGT03 decision lineCount out of header bounds";
      }
      trainOut.clear();
      valOut.clear();
      if (valTiersOut != nullptr) {
        valTiersOut->clear();
      }
      return false;
    }
    const double scaleCur = scaleByLine[static_cast<size_t>(curLines)];
    const double invScaleCur = 1.0 / scaleCur;

    LabeledDecision20 dec{};
    std::memcpy(dec.rows.data(), d.rows, sizeof(d.rows));
    dec.curPiece = static_cast<int>(d.curPiece);
    dec.nextPiece = static_cast<int>(d.nextPiece);
    dec.lineCount = curLines;
    dec.terminalLines = termLines;
    dec.boardInTb = false;
    dec.hasHorizon = true;
    fillFhHorizonFeatures(curLines, termLines, dec.horizon);
    for (int lc = 0; lc <= 4; ++lc) {
      dec.stepRew[static_cast<size_t>(lc)] = fhRewardAtLines18Start(curLines, lc) * invScaleCur;
      const int nl = curLines + lc;
      dec.stepContScale[static_cast<size_t>(lc)] =
          (nl < termLines)
              ? (rawPointTargets ? 1.0 : (scaleByLine[static_cast<size_t>(nl)] * invScaleCur))
              : 0.0;
    }
    dec.vStarDim = vStarDim;
    dec.sampleWeight = 1.0f;

    dec.moves.reserve(static_cast<size_t>(d.moveCount));
    double minQ = std::numeric_limits<double>::infinity();
    double maxQ = -std::numeric_limits<double>::infinity();
    size_t supCnt = 0;
    bool anyNonZeroContScale = false;

    for (uint32_t k = 0; k < static_cast<uint32_t>(d.moveCount); ++k) {
      const auto &mr = ds.moves[static_cast<size_t>(d.moveOffset + k)];
      const int nl = curLines + static_cast<int>(mr.linesCleared);
      const bool pastTerm = (nl >= termLines);

      LabeledMoveCand20 cand{};
      std::memcpy(cand.afterRows.data(), mr.afterRows, sizeof(mr.afterRows));
      cand.linesCleared = mr.linesCleared;
      cand.outIdx = static_cast<uint8_t>(
          rtValueIndex(static_cast<int>(d.nextPiece), static_cast<int>(mr.endingDasBucket), K));
      cand.isTerminal = ((mr.flags & OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0U) || pastTerm;
      cand.superviseChildVal = !pastTerm && ((mr.flags & OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0U);
      cand.childValTarget =
          pastTerm ? 0.0
                   : (static_cast<double>(mr.contBellman) / scaleByLine[static_cast<size_t>(nl)]);
      cand.qStar = static_cast<double>(mr.qBellman) * invScaleCur;
      if (cand.superviseChildVal) {
        ++supCnt;
      }
      if (dec.stepContScale[cand.linesCleared] != 0.0) {
        anyNonZeroContScale = true;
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
    dec.hasRankingSignal = (dec.moves.size() >= 2U) && (maxQ > minQ + 1e-9) && anyNonZeroContScale;
    if (!dec.hasRankingSignal && supCnt == 0U) {
      continue;
    }

    if (d.crisisTier >= 1U && d.crisisTier <= OUT_OF_TB_MAX_TIER) {
      ++st.tierCounts[d.crisisTier];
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
  return true;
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
  OutOfTbValMetrics tier[OUT_OF_TB_MAX_TIER + 1]{}; // 1..4
};

// Evaluates child continuation accuracy (against contBellman) and move-ranking accuracy (against
// qStar) on a held-out out-of-TB validation split, broken down overall and by crisisTier 1..4.
// Supports both stationary decisions (d.hasHorizon == false, using gamma/discountMode) and
// finite-horizon decisions (d.hasHorizon == true, using d.stepRew / d.stepContScale and per-child
// horizon features). Computes detail::effectiveOutIdx20(net, d, mv) per move and returns NaN
// metrics if d.hasHorizon != net.isFiniteHorizon() or any non-finite value is encountered.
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

  static constexpr int NUM_BUCKETS = OUT_OF_TB_MAX_TIER + 1;
  struct Acc {
    double absErr[NUM_BUCKETS] = {};
    double sqErr[NUM_BUCKETS] = {};
    double biasSum[NUM_BUCKETS] = {};
    double regSum[NUM_BUCKETS] = {};
    size_t childCnt[NUM_BUCKETS] = {};
    size_t rankCnt[NUM_BUCKETS] = {};
    size_t top1Cnt[NUM_BUCKETS] = {};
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
      if (d.hasHorizon != net.isFiniteHorizon()) {
        loc.sawNonFinite = true;
        continue;
      }
      if (d.hasHorizon && (d.lineCount < 0 || d.terminalLines <= d.lineCount)) {
        loc.sawNonFinite = true;
        continue;
      }
      const uint8_t tier = valTiers[i];
      const int tIdx = (tier >= 1U && tier <= OUT_OF_TB_MAX_TIER) ? static_cast<int>(tier) : 0;

      float childHByLc[5][NN_HORIZON_DIM];
      if (d.hasHorizon) {
        for (int lc = 0; lc <= 4; ++lc) {
          fillFhHorizonFeatures(d.lineCount + lc, d.terminalLines, childHByLc[lc]);
        }
      }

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
        const double rewTerm =
            d.hasHorizon ? d.stepRew[mv.linesCleared] : REWARD_NORM_TETRIS[mv.linesCleared];
        const double contScale =
            d.hasHorizon ? d.stepContScale[mv.linesCleared] : disc.f[mv.linesCleared];
        const bool needForward = mv.superviseChildVal || (d.hasRankingSignal && contScale != 0.0);
        double uPred = 0.0;
        if (needForward) {
          net.extractInputFeatures(mv.afterRows.data(), x,
                                   d.hasHorizon ? childHByLc[mv.linesCleared] : nullptr);
          uPred = static_cast<double>(net.forwardFeaturesOutput(x, outIdx));
          if (!std::isfinite(uPred)) {
            loc.sawNonFinite = true;
          }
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
          const double pq = rewTerm + ((contScale != 0.0) ? (contScale * uPred) : 0.0);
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
    for (int b = 0; b < NUM_BUCKETS; ++b) {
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
  for (int b = 1; b <= static_cast<int>(OUT_OF_TB_MAX_TIER); ++b) {
    rep.tier[b] = finalize(b);
  }
  return rep;
}

// ---------------- Stationary Cross-Gamma / Cross-TB Relabeling ----------------

inline constexpr size_t RELABEL_BATCH_SIZE = 4096U;

enum class RelabelSlotStatus : uint8_t {
  Unset = 0,
  Kept = 1,
  SkippedExcluded = 2,
  SkippedInTb = 3,
  SkippedUnplayable = 4,
};

struct alignas(128) RelabelSlot {
  RelabelSlotStatus status = RelabelSlotStatus::Unset;
  OutOfTbTeacherDecisionRec rec{};
  std::vector<OutOfTbTeacherMoveRec> moves;
};

struct RelabelOutOfTbTeacherRtConfig {
  double outMargin = 0.05;
  double allOutMargin = 0.0;
  int tier2Ply3K2 = 3;
  int ply3BeamK1 = 4;
  int ply3BeamK2 = 4;
  int threads = 1;
};

struct RelabelOutOfTbTeacherResult {
  bool ok = false;
  bool hitMoveCap = false;
  std::string error;
  OutOfTbTeacherDataset dataset{};
  int tierGot[4] = {0, 0, 0, 0};
  size_t skippedInTb = 0;
  size_t skippedExcluded = 0;
  size_t skippedUnplayable = 0;
};

namespace detail {

inline int relabelWorkerThreads(size_t nSrc, int requestedThreads) noexcept {
  const size_t batchCap = std::min(nSrc, RELABEL_BATCH_SIZE);
  return std::max(1, std::min(std::max(1, requestedThreads),
                              static_cast<int>(std::min<size_t>(batchCap, 256U))));
}

// Mode-agnostic chunked parallel relabel driver shared by NB RT (`relabelOutOfTbTeacherRt20`) and
// NNB (`runRelabelNnb`). Reuses a bounded `RELABEL_BATCH_SIZE` slot buffer across batches to avoid
// 3x full-dataset RAM overlap and per-decision heap reallocations, dispatches each batch in
// descending source `crisisTier` order to avoid stragglers, compacts in exact source order
// (`1T == MT` bit-identical), and halts immediately on `OUT_OF_TB_TEACHER_MAX_MOVES`.
template <typename WorkerFn>
inline void runParallelRelabelBatches(const OutOfTbTeacherDataset &srcDs, int requestedThreads,
                                      const OutOfTbBoardKeySet *excludeKeys,
                                      RelabelOutOfTbTeacherResult &res, WorkerFn &&labelOneFn) {
  const size_t nSrc = srcDs.decisions.size();
  const size_t batchCap = std::min(nSrc, RELABEL_BATCH_SIZE);
  const int poolThreads = relabelWorkerThreads(nSrc, requestedThreads);
  PersistentWorkerPool pool(poolThreads);

  std::vector<RelabelSlot> slots(batchCap);
  std::vector<size_t> dispatchOrder(batchCap);

  res.dataset.decisions.reserve(nSrc);
  const uint64_t estMoves =
      std::min<uint64_t>(OUT_OF_TB_TEACHER_MAX_MOVES,
                         std::max<uint64_t>(static_cast<uint64_t>(srcDs.moves.size()),
                                            static_cast<uint64_t>(srcDs.header.totalMoves)));
  res.dataset.moves.reserve(static_cast<size_t>(estMoves));

  for (size_t batchStart = 0; batchStart < nSrc && !res.hitMoveCap; batchStart += batchCap) {
    const size_t batchCount = std::min(batchCap, nSrc - batchStart);
    size_t writePos = 0;
    for (uint8_t tier = 3U; tier >= 1U; --tier) {
      for (size_t bi = 0; bi < batchCount; ++bi) {
        if (srcDs.decisions[batchStart + bi].crisisTier == tier) {
          dispatchOrder[writePos++] = bi;
        }
      }
    }
    for (size_t bi = 0; bi < batchCount; ++bi) {
      const uint8_t t = srcDs.decisions[batchStart + bi].crisisTier;
      if (t < 1U || t > 3U) {
        dispatchOrder[writePos++] = bi;
      }
    }

    std::atomic<size_t> nextPos{0};
    const int activeThreads = std::min(poolThreads, static_cast<int>(batchCount));
    pool.run([&](int tid) {
      if (tid >= activeThreads) {
        return;
      }
      for (;;) {
        const size_t pos = nextPos.fetch_add(1, std::memory_order_relaxed);
        if (pos >= batchCount) {
          break;
        }
        const size_t bi = dispatchOrder[pos];
        const auto &src = srcDs.decisions[batchStart + bi];
        RelabelSlot &slot = slots[bi];
        slot.status = RelabelSlotStatus::Unset;
        slot.moves.clear();
        if (excludeKeys != nullptr && excludeKeys->containsRows(src.rows)) {
          slot.status = RelabelSlotStatus::SkippedExcluded;
          continue;
        }
        labelOneFn(tid, src, slot);
      }
    });

    for (size_t bi = 0; bi < batchCount; ++bi) {
      auto &slot = slots[bi];
      if (slot.status == RelabelSlotStatus::SkippedExcluded) {
        ++res.skippedExcluded;
        continue;
      }
      if (slot.status == RelabelSlotStatus::SkippedInTb) {
        ++res.skippedInTb;
        continue;
      }
      if (slot.status != RelabelSlotStatus::Kept || slot.moves.empty()) {
        ++res.skippedUnplayable;
        continue;
      }
      if (static_cast<uint64_t>(res.dataset.moves.size()) + slot.moves.size()
          > OUT_OF_TB_TEACHER_MAX_MOVES) {
        res.hitMoveCap = true;
        break;
      }
      slot.rec.moveOffset = static_cast<uint32_t>(res.dataset.moves.size());
      res.dataset.decisions.push_back(slot.rec);
      res.dataset.moves.insert(res.dataset.moves.end(), slot.moves.begin(), slot.moves.end());
      if (slot.rec.crisisTier < 4U) {
        ++res.tierGot[slot.rec.crisisTier];
      }
    }
  }
}

} // namespace detail

// Re-classifies a stationary NB RT decision `(board, curPiece, nextPiece, dasCharge)` into exact
// crisis tier 1..3 against `(rtTb, nn)` using `sc` heap buffers (returning 0 if `< 2` legal lock
// cells exist, arguments are invalid, or any ply-1 lock cell lands inside `rtTb`, setting
// `outSkippedInTb` accordingly):
//   - Tier 1: pure ply-1 `allOut` with at least one ply-2 placement of `nextPiece` (across all
//     reachable ply-1 ending DAS buckets) landing in `rtTb`.
//   - Tier 2: double-miss (`!anyPly1InTb && !anyPly2InTb`) with bounded beam ply-3 `rtTb` re-entry.
//   - Tier 3: triple-miss (`!anyPly1InTb && !anyPly2InTb && !ply3Tb`).
template <typename RtTbType>
inline uint8_t
classifyOutOfTbCrisisTierRt20(const Board20 &board, int curPiece, int nextPiece, int dasCharge,
                              const RtTbType &rtTb, const TinyDasNet &nn,
                              const DasRtMoveTables &tables, int ply3BeamK1, int ply3BeamK2,
                              RtBellmanLabelScratch &sc, bool &outSkippedInTb) noexcept {
  outSkippedInTb = false;
  if (!rtTb.isLoaded()
      || !nn.isLoaded()
      || curPiece < 0
      || curPiece >= NUM_PIECES
      || nextPiece < 0
      || nextPiece >= NUM_PIECES
      || dasCharge < 0
      || dasCharge > DAS_MAX_CHARGE
      || ply3BeamK1 <= 0
      || ply3BeamK1 > MAX_RT_PLY3_BEAM
      || ply3BeamK2 <= 0
      || ply3BeamK2 > MAX_RT_PLY3_BEAM) {
    return 0U;
  }
  const int K = rtTb.numDasBuckets();
  if (!isValidDasBucketCount(K)) {
    return 0U;
  }

  RtDecisionWorkspace &ws1 = *sc.ws1;
  ws1.search(tables, board, curPiece, &dasCharge, 1, /*forceZeroRt=*/false);
  const int nCells1 = ws1.numCells();
  if (nCells1 < 2 || nCells1 > DAS_MAX_LOCK_MOVES) {
    return 0U;
  }

  // Temporarily reuse `sc`'s `DAS_MAX_LOCK_MOVES`-sized ply-2 vectors to store ply-1 geometry prior
  // to `labelDecisionRtBellman20` (zero extra heap allocations and < 512 B stack frame).
  detail::computeBucketMasksForCells(ws1, K, sc.bucketMask2.data(), sc.bestBucket2.data());
  if (tables.config().reactionTime == 0) {
    for (int i = 0; i < nCells1; ++i) {
      sc.bucketMask2[static_cast<size_t>(i)] =
          static_cast<uint8_t>(1U << sc.bestBucket2[static_cast<size_t>(i)]);
    }
  }

  float tbRow[MAX_RT_VALUES_PER_BOARD];
  for (int i = 0; i < nCells1; ++i) {
    auto &after1 = sc.afterRows2[static_cast<size_t>(i)];
    const uint8_t lc1 = ws1.computeAfterRows(board, curPiece, i, after1.data());
    sc.lc2[static_cast<size_t>(i)] = lc1;
    const int sr1 = (lc1 == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                      static_cast<int>(ws1.cell(i).y)))
                               : 0;
    BoardKey ak{};
    if (encodeBoardKey(after1.data(), ak, sr1) && rtTb.lookup(ak, tbRow)) {
      outSkippedInTb = true;
      return 0U;
    }
  }

  DasMoveList &pl2 = sc.ply3Scratch->pl2;
  uint16_t after2[BOARD_ROWS];
  for (int i = 0; i < nCells1; ++i) {
    const uint8_t mask1 = sc.bucketMask2[static_cast<size_t>(i)];
    const Board20 b1 = Board20::fromRows(sc.afterRows2[static_cast<size_t>(i)].data());
    for (int kb = K - 1; kb >= 0; --kb) {
      if (((mask1 >> kb) & 1U) == 0U) {
        continue;
      }
      const int repDas = dasBucketRepresentativeCharge(kb, K);
      tables.searchMoves(b1, nextPiece, DasStartState::spawn(nextPiece, repDas), pl2);
      for (int j = 0; j < pl2.count; ++j) {
        const DasLockMove &p = pl2.data[j];
        const uint8_t lc2 = applyPlacement20(b1, nextPiece, p.rot, p.x, p.y, after2);
        const int sr2 =
            (lc2 == 0)
                ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow), static_cast<int>(p.y)))
                : 0;
        BoardKey key2{};
        if (encodeBoardKey(after2, key2, sr2) && rtTb.lookup(key2, tbRow)) {
          return 1U;
        }
      }
    }
  }

  const bool ply3Tb = hasPly3TbReentryRt20Presearched(
      nextPiece, rtTb, &nn, tables, rtTb.gamma(), rtTb.discountMode(), rtTb.rngMode(), ply3BeamK1,
      ply3BeamK2, nCells1, sc.afterRows2.data(), sc.lc2.data(), sc.bestBucket2.data(),
      *sc.ply3Scratch);
  return ply3Tb ? 2U : 3U;
}

// Re-labels an existing stationary NB RT SRDIGT02 dataset against a target `(rtTb, nn)` (allowing
// `gamma`, `discountMode`, and state-set size to change while requiring matching `playMode`,
// `level`, `rngMode`, `numDasBuckets`, and RT move-search config). Preserves input decision order
// and `sourceGame` train/val split with 1T == MT bit-identical outputs.
template <typename RtTbType>
inline RelabelOutOfTbTeacherResult
relabelOutOfTbTeacherRt20(const OutOfTbTeacherDataset &srcDs, const RtTbType &rtTb,
                          const TinyDasNet &nn, const RelabelOutOfTbTeacherRtConfig &cfg,
                          const OutOfTbBoardKeySet *excludeKeys = nullptr) {
  RelabelOutOfTbTeacherResult res{};
  auto fail = [&](const std::string &msg) {
    res.ok = false;
    res.error = msg;
    return res;
  };
  if (!rtTb.isLoaded()) {
    return fail("target SRTBV004 tablebase is not loaded");
  }
  if (srcDs.isFiniteHorizon()) {
    return fail("--relabel-from source dataset is finite-horizon SRDIGT03 (expected stationary "
                "SRDIGT02)");
  }
  if (!outOfTbTeacherHeaderMatchesRtTbForRelabel(srcDs.header, rtTb.header(), &res.error,
                                                 "--relabel-from")) {
    return res;
  }
  if (srcDs.decisions.empty()) {
    return fail("--relabel-from source dataset has 0 decisions");
  }
  if (static_cast<uint64_t>(srcDs.decisions.size()) > OUT_OF_TB_TEACHER_MAX_DECISIONS) {
    return fail("--relabel-from source dataset exceeds OUT_OF_TB_TEACHER_MAX_DECISIONS");
  }
  const int K = rtTb.numDasBuckets();
  if (!nn.isLoaded()
      || nn.isFiniteHorizon()
      || nn.rngMode != rtTb.rngMode()
      || !nnLevelMatches(nn, rtTb.level())
      || !nnSupportsDasBuckets(nn, K)) {
    return fail("teacher NNUE is incompatible with target SRTBV004 tablebase");
  }
  if (!std::isfinite(cfg.outMargin) || cfg.outMargin < 0.0) {
    return fail("invalid outMargin (expected finite value >= 0.0)");
  }
  if (!std::isfinite(cfg.allOutMargin) || cfg.allOutMargin < 0.0) {
    return fail("invalid allOutMargin (expected finite value >= 0.0)");
  }
  if (cfg.tier2Ply3K2 < 0 || cfg.tier2Ply3K2 > MAX_RT_PLY3_BEAM) {
    return fail("invalid tier2Ply3K2 (expected 0..32)");
  }
  if (cfg.ply3BeamK1 <= 0
      || cfg.ply3BeamK1 > MAX_RT_PLY3_BEAM
      || cfg.ply3BeamK2 <= 0
      || cfg.ply3BeamK2 > MAX_RT_PLY3_BEAM) {
    return fail("invalid allout-ply3-beam dimensions (expected 1..32)");
  }

  const size_t nSrc = srcDs.decisions.size();
  for (size_t idx = 0; idx < nSrc; ++idx) {
    const auto &d = srcDs.decisions[idx];
    if (d.curPiece < 0
        || d.curPiece >= NUM_PIECES
        || d.nextPiece < 0
        || d.nextPiece >= NUM_PIECES
        || d.dasCharge < 0
        || d.dasCharge > DAS_MAX_CHARGE) {
      return fail("--relabel-from source decision has out-of-range piece or dasCharge");
    }
    if (!validateOutOfTbTeacherRows(d.rows, "decision", idx, &res.error)) {
      return res;
    }
  }

  const size_t scratchThreads =
      static_cast<size_t>(detail::relabelWorkerThreads(nSrc, cfg.threads));
  std::vector<RtBellmanLabelScratch> scratches(scratchThreads);
  const DasRtMoveTables tables(moveConfigFromHeaderV4(rtTb.header()));

  detail::runParallelRelabelBatches(
      srcDs, cfg.threads, excludeKeys, res,
      [&](int tid, const OutOfTbTeacherDecisionRec &src, RelabelSlot &slot) {
        RtBellmanLabelScratch &sc = scratches[static_cast<size_t>(tid)];
        const Board20 board = Board20::fromRows(src.rows);
        bool skippedInTb = false;
        const uint8_t tier = classifyOutOfTbCrisisTierRt20(
            board, static_cast<int>(src.curPiece), static_cast<int>(src.nextPiece),
            static_cast<int>(src.dasCharge), rtTb, nn, tables, cfg.ply3BeamK1, cfg.ply3BeamK2, sc,
            skippedInTb);
        if (tier == 0U) {
          slot.status =
              skippedInTb ? RelabelSlotStatus::SkippedInTb : RelabelSlotStatus::SkippedUnplayable;
          return;
        }
        if (!labelDecisionRtBellman20(
                board, static_cast<int>(src.curPiece), static_cast<int>(src.nextPiece),
                static_cast<int>(src.dasCharge), tier, src.sourceGame, rtTb, nn, tables,
                cfg.outMargin, cfg.tier2Ply3K2, sc, slot.rec, slot.moves, cfg.allOutMargin)
            || slot.moves.empty()) {
          slot.status = RelabelSlotStatus::SkippedUnplayable;
          slot.moves.clear();
          return;
        }
        slot.status = RelabelSlotStatus::Kept;
      });

  if (res.dataset.decisions.empty()) {
    return fail("--relabel-from produced 0 out-of-TB decisions against target tablebase "
                "(skippedInTb="
                + std::to_string(res.skippedInTb)
                + ", skippedExcluded="
                + std::to_string(res.skippedExcluded)
                + ", skippedUnplayable="
                + std::to_string(res.skippedUnplayable)
                + ")");
  }

  res.dataset.header = makeOutOfTbTeacherHeaderRt(
      static_cast<uint32_t>(res.dataset.decisions.size()),
      static_cast<uint32_t>(res.dataset.moves.size()), rtTb.header(), srcDs.header.harvestSeed);
  res.ok = true;
  return res;
}

using RelabelOutOfTbTeacherV3Config = RelabelOutOfTbTeacherRtConfig;

// Re-classifies a stationary 0-frame SRTBV003 decision `(board, curPiece, nextPiece)` into exact
// crisis tier 1..3 against `(tb, nn)` (returning 0 if `< 2` legal moves exist, arguments are
// invalid, or any ply-1 move lands inside `tb`, setting `outSkippedInTb` accordingly):
//   - Tier 1: pure ply-1 `allOut` with at least one ply-2 placement of `nextPiece` in `tb`.
//   - Tier 2: double-miss (`!anyPly1InTb && !anyPly2InTb`) with bounded beam ply-3 `tb` re-entry.
//   - Tier 3: triple-miss (`!anyPly1InTb && !anyPly2InTb && !ply3Tb`).
template <typename V3TbType>
inline uint8_t classifyOutOfTbCrisisTierV3_20(const Board20 &board, int curPiece, int nextPiece,
                                              const V3TbType &tb, const TinyDasNet &nn,
                                              int ply3BeamK1, int ply3BeamK2,
                                              V3BellmanLabelScratch &sc,
                                              bool &outSkippedInTb) noexcept {
  outSkippedInTb = false;
  if (!tb.isLoaded()
      || !nn.isLoaded()
      || nn.isFiniteHorizon()
      || nn.playMode != PlayMode::NextBox
      || nn.outDim != NUM_PIECES
      || nn.rngMode != tb.rngMode()
      || nn.inputSpeed != tb.inputSpeed()
      || !nnLevelMatches(nn, tb.level())
      || curPiece < 0
      || curPiece >= NUM_PIECES
      || nextPiece < 0
      || nextPiece >= NUM_PIECES
      || ply3BeamK1 <= 0
      || ply3BeamK1 > MAX_RT_PLY3_BEAM
      || ply3BeamK2 <= 0
      || ply3BeamK2 > MAX_RT_PLY3_BEAM) {
    return 0U;
  }
  const int gravity = getGravity20(tb.level());
  const InputSpeed inputSpeed = tb.inputSpeed();
  findPlacements(board, curPiece, gravity, sc.pl1, inputSpeed);
  const int nMoves1 = sc.pl1.count;
  if (nMoves1 < 2 || nMoves1 > MAX_PLACEMENTS) {
    return 0U;
  }

  float tbVal = 0.0f;
  for (int i = 0; i < nMoves1; ++i) {
    const CompactPlacement &p1 = sc.pl1.data[i];
    const uint8_t lc1 =
        applyPlacement20(board, curPiece, p1.rot, p1.x, p1.y, sc.afterRows1[i].data());
    sc.lc1[i] = lc1;
    const int sr1 =
        (lc1 == 0)
            ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p1.y)))
            : 0;
    BoardKey ak{};
    if (encodeBoardKey(sc.afterRows1[i].data(), ak, sr1) && tb.lookupPiece(ak, nextPiece, tbVal)) {
      outSkippedInTb = true;
      return 0U;
    }
  }

  uint16_t after2[BOARD_ROWS];
  for (int i = 0; i < nMoves1; ++i) {
    const Board20 b1 = Board20::fromRows(sc.afterRows1[i].data());
    findPlacements(b1, nextPiece, gravity, sc.pl2, inputSpeed);
    for (int j = 0; j < sc.pl2.count; ++j) {
      const CompactPlacement &p2 = sc.pl2.data[j];
      const uint8_t lc2 = applyPlacement20(b1, nextPiece, p2.rot, p2.x, p2.y, after2);
      const int sr2 =
          (lc2 == 0)
              ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow), static_cast<int>(p2.y)))
              : 0;
      BoardKey key2{};
      if (encodeBoardKey(after2, key2, sr2) && tb.lookupPiece(key2, 0, tbVal)) {
        return 1U;
      }
    }
  }

  const bool ply3Tb = hasPly3TbReentryV3_20Presearched(
      nextPiece, tb, &nn, gravity, inputSpeed, tb.gamma(), tb.discountMode(), tb.rngMode(),
      ply3BeamK1, ply3BeamK2, nMoves1, sc.afterRows1, sc.lc1, sc.ply3Scratch);
  return ply3Tb ? 2U : 3U;
}

// Re-labels an existing stationary 0-frame SRTBV003 SRDIGT02 dataset against a target `(tb, nn)`
// (allowing `gamma`, `discountMode`, and state-set size to change while requiring matching
// `playMode`, `level`, `rngMode`, and `inputSpeed`). Preserves input decision order and
// `sourceGame` train/val split with 1T == MT bit-identical outputs.
template <typename V3TbType>
inline RelabelOutOfTbTeacherResult
relabelOutOfTbTeacherV3_20(const OutOfTbTeacherDataset &srcDs, const V3TbType &tb,
                           const TinyDasNet &nn, const RelabelOutOfTbTeacherV3Config &cfg,
                           const OutOfTbBoardKeySet *excludeKeys = nullptr) {
  RelabelOutOfTbTeacherResult res{};
  auto fail = [&](const std::string &msg) {
    res.ok = false;
    res.error = msg;
    return res;
  };
  if (!tb.isLoaded()) {
    return fail("target SRTBV003 tablebase is not loaded");
  }
  if (srcDs.isFiniteHorizon()) {
    return fail("--relabel-from source dataset is finite-horizon SRDIGT03 (expected stationary "
                "SRDIGT02)");
  }
  if (!outOfTbTeacherHeaderMatchesV3TbForRelabel(srcDs.header, tb.header(), &res.error,
                                                 "--relabel-from")) {
    return res;
  }
  if (srcDs.decisions.empty()) {
    return fail("--relabel-from source dataset has 0 decisions");
  }
  if (static_cast<uint64_t>(srcDs.decisions.size()) > OUT_OF_TB_TEACHER_MAX_DECISIONS) {
    return fail("--relabel-from source dataset exceeds OUT_OF_TB_TEACHER_MAX_DECISIONS");
  }
  if (!nn.isLoaded()
      || nn.isFiniteHorizon()
      || nn.playMode != PlayMode::NextBox
      || nn.outDim != NUM_PIECES
      || nn.rngMode != tb.rngMode()
      || nn.inputSpeed != tb.inputSpeed()
      || !nnLevelMatches(nn, tb.level())) {
    return fail("teacher NNUE is incompatible with target SRTBV003 tablebase");
  }
  if (!std::isfinite(cfg.outMargin) || cfg.outMargin < 0.0) {
    return fail("invalid outMargin (expected finite value >= 0.0)");
  }
  if (!std::isfinite(cfg.allOutMargin) || cfg.allOutMargin < 0.0) {
    return fail("invalid allOutMargin (expected finite value >= 0.0)");
  }
  if (cfg.tier2Ply3K2 < 0 || cfg.tier2Ply3K2 > MAX_RT_PLY3_BEAM) {
    return fail("invalid tier2Ply3K2 (expected 0..32)");
  }
  if (cfg.ply3BeamK1 <= 0
      || cfg.ply3BeamK1 > MAX_RT_PLY3_BEAM
      || cfg.ply3BeamK2 <= 0
      || cfg.ply3BeamK2 > MAX_RT_PLY3_BEAM) {
    return fail("invalid allout-ply3-beam dimensions (expected 1..32)");
  }

  const size_t nSrc = srcDs.decisions.size();
  for (size_t idx = 0; idx < nSrc; ++idx) {
    const auto &d = srcDs.decisions[idx];
    if (d.curPiece < 0
        || d.curPiece >= NUM_PIECES
        || d.nextPiece < 0
        || d.nextPiece >= NUM_PIECES
        || d.dasCharge != static_cast<int8_t>(DAS_MAX_CHARGE)) {
      return fail("--relabel-from source decision has out-of-range piece or dasCharge");
    }
    if (!validateOutOfTbTeacherRows(d.rows, "decision", idx, &res.error)) {
      return res;
    }
  }

  const size_t scratchThreads =
      static_cast<size_t>(detail::relabelWorkerThreads(nSrc, cfg.threads));
  std::vector<V3BellmanLabelScratch> scratches(scratchThreads);

  detail::runParallelRelabelBatches(
      srcDs, cfg.threads, excludeKeys, res,
      [&](int tid, const OutOfTbTeacherDecisionRec &src, RelabelSlot &slot) {
        V3BellmanLabelScratch &sc = scratches[static_cast<size_t>(tid)];
        const Board20 board = Board20::fromRows(src.rows);
        bool skippedInTb = false;
        const uint8_t tier = classifyOutOfTbCrisisTierV3_20(
            board, static_cast<int>(src.curPiece), static_cast<int>(src.nextPiece), tb, nn,
            cfg.ply3BeamK1, cfg.ply3BeamK2, sc, skippedInTb);
        if (tier == 0U) {
          slot.status =
              skippedInTb ? RelabelSlotStatus::SkippedInTb : RelabelSlotStatus::SkippedUnplayable;
          return;
        }
        if (!labelDecisionV3Bellman20(board, static_cast<int>(src.curPiece),
                                      static_cast<int>(src.nextPiece), tier, src.sourceGame, tb, nn,
                                      cfg.outMargin, cfg.tier2Ply3K2, sc, slot.rec, slot.moves,
                                      cfg.allOutMargin)
            || slot.moves.empty()) {
          slot.status = RelabelSlotStatus::SkippedUnplayable;
          slot.moves.clear();
          return;
        }
        slot.status = RelabelSlotStatus::Kept;
      });

  if (res.dataset.decisions.empty()) {
    return fail("--relabel-from produced 0 out-of-TB decisions against target tablebase "
                "(skippedInTb="
                + std::to_string(res.skippedInTb)
                + ", skippedExcluded="
                + std::to_string(res.skippedExcluded)
                + ", skippedUnplayable="
                + std::to_string(res.skippedUnplayable)
                + ")");
  }

  res.dataset.header = makeOutOfTbTeacherHeaderV3(
      static_cast<uint32_t>(res.dataset.decisions.size()),
      static_cast<uint32_t>(res.dataset.moves.size()), tb.header(), srcDs.header.harvestSeed);
  res.ok = true;
  return res;
}

} // namespace das

#endif // DAS_TABLEBASE_OUT_OF_TB_TEACHER_20ROW_HPP
