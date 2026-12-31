// In-process C++ lockstep self-play environment for Option A (Tabula Rasa) NNB NES Tetris.
// Compiled as a shared library (.dylib) and called directly from Python via ctypes to avoid
// standalone native executables and eliminate IPC pipe overhead.

#include "experimental/das_tablebase/core_20row.hpp"
#include "experimental/das_tablebase/das_rt_move_gen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace tr_pilot {

static_assert(das::DAS_MAX_LOCK_MOVES == das::MAX_PLACEMENTS,
              "DAS_MAX_LOCK_MOVES must match MAX_PLACEMENTS");

enum class PilotInputMode : int {
  Hz10 = 0,
  Hz30 = 1,
  Hz12 = 2,
  DasQt = 3,
  DasQtRt18 = 4,
};

inline bool parsePilotInputMode(int code, PilotInputMode &out) noexcept {
  if (code == static_cast<int>(PilotInputMode::Hz10)) {
    out = PilotInputMode::Hz10;
    return true;
  }
  if (code == static_cast<int>(PilotInputMode::Hz30)) {
    out = PilotInputMode::Hz30;
    return true;
  }
  if (code == static_cast<int>(PilotInputMode::Hz12)) {
    out = PilotInputMode::Hz12;
    return true;
  }
  if (code == static_cast<int>(PilotInputMode::DasQt)) {
    out = PilotInputMode::DasQt;
    return true;
  }
  if (code == static_cast<int>(PilotInputMode::DasQtRt18)) {
    out = PilotInputMode::DasQtRt18;
    return true;
  }
  return false;
}

inline bool isDasQtMode(PilotInputMode mode) noexcept {
  return mode == PilotInputMode::DasQt || mode == PilotInputMode::DasQtRt18;
}

inline bool isDasQtRt18Mode(PilotInputMode mode) noexcept {
  return mode == PilotInputMode::DasQtRt18;
}

inline constexpr int MAX_RT_PLANS_PER_GAME = das::DAS_MAX_LOCK_MOVES + das::DAS_MAX_ADJ_STATES;

inline das::InputSpeed toPeriodicInputSpeed(PilotInputMode mode) noexcept {
  assert(!isDasQtMode(mode));
  if (mode == PilotInputMode::Hz30) {
    return das::InputSpeed::Hz30;
  }
  if (mode == PilotInputMode::Hz12) {
    return das::InputSpeed::Hz12;
  }
  return das::InputSpeed::Hz10;
}

inline das::MoveSearchConfig makeDasQtConfig(int gravity, int reactionTime) noexcept {
  das::MoveSearchConfig cfg;
  cfg.gravity = gravity;
  cfg.reactionTime = reactionTime;
  cfg.dpadGapFrames = 7;
  cfg.rotGapFrames = 7;
  cfg.quicktapDelayFrames = 2;
  cfg.enableSlowTaps = true;
  cfg.enablePoleVaults = true;
  cfg.enableQuicktaps = true;
  cfg.enableTucks = true;
  return cfg;
}

inline const das::DasRtMoveTables &getDasQtTables(int gravity) {
  assert(gravity == das::GRAVITY_L29 || gravity == das::GRAVITY_L19 || gravity == das::GRAVITY_L18);
  if (gravity <= das::GRAVITY_L29) {
    static const das::DasRtMoveTables kG1(makeDasQtConfig(das::GRAVITY_L29, 0));
    return kG1;
  }
  if (gravity == das::GRAVITY_L19) {
    static const das::DasRtMoveTables kG2(makeDasQtConfig(das::GRAVITY_L19, 0));
    return kG2;
  }
  static const das::DasRtMoveTables kG3(makeDasQtConfig(das::GRAVITY_L18, 0));
  return kG3;
}

inline const das::DasRtMoveTables &getDasQtRt18Tables(int gravity) {
  assert(gravity == das::GRAVITY_L29 || gravity == das::GRAVITY_L19 || gravity == das::GRAVITY_L18);
  if (gravity <= das::GRAVITY_L29) {
    static const das::DasRtMoveTables kG1(makeDasQtConfig(das::GRAVITY_L29, 18));
    return kG1;
  }
  if (gravity == das::GRAVITY_L19) {
    static const das::DasRtMoveTables kG2(makeDasQtConfig(das::GRAVITY_L19, 18));
    return kG2;
  }
  static const das::DasRtMoveTables kG3(makeDasQtConfig(das::GRAVITY_L18, 18));
  return kG3;
}

struct CandEntry {
  uint16_t afterRows[das::BOARD_ROWS];
  int32_t nextLines;
  int32_t nextLevel;
  float rawReward;   // Authentic NES points (always unscaled)
  float trainReward; // Training reward (== rawReward unless Phase-1 off-target Tetris discount active)
  uint8_t piece;     // curPiece placed (becomes prevPiece for next NES draw)
  uint8_t lc;
  uint8_t tetCol;        // Exact vertical-I column (p.x + 2) when lc == 4, else 0xFF
  uint8_t terminal;      // 1 if (useLineCap && nextLines >= maxLines) OR unconditional dead spawn
  uint8_t hitLineCap;    // 1 if (useLineCap && nextLines >= maxLines)
  uint8_t dasAfter;      // Exact ending DAS charge in [0..16] (16 in periodic modes)
  uint8_t moveFlags;     // das::DasLockMove::flags bitmask (0 in periodic/RT18 modes)
  uint8_t deadPieceMask; // 7-bit mask of next pieces with no legal move (populated in DasQtRt18)
};

struct EpisodeSummary {
  int32_t gameIdx;
  int32_t score;
  int32_t lines;
  int32_t pieces;
  int32_t singles;
  int32_t doubles;
  int32_t triples;
  int32_t tetrises;
  int32_t startLines;
  uint8_t toppedOut;
  uint8_t hitLineCap;
  uint8_t wasSeeded;
  uint8_t nextPiece; // Drawn nextPiece when done && !hitLineCap (deadPiece on topout), else 0xFF
  int32_t tetrisWellCol[das::BOARD_WIDTH];
  int32_t cleanWellCol[das::BOARD_WIDTH];
};

static_assert(std::is_standard_layout_v<EpisodeSummary>, "EpisodeSummary must be standard layout");
static_assert(sizeof(EpisodeSummary) == 120, "EpisodeSummary layout must match Python ctypes struct");
static_assert(offsetof(EpisodeSummary, tetrisWellCol) == 40, "Unexpected tetrisWellCol offset");
static_assert(offsetof(EpisodeSummary, cleanWellCol) == 80, "Unexpected cleanWellCol offset");

struct EpisodeDasStats {
  int32_t gameIdx;
  int32_t qtMoves;         // Moves with MOVE_FLAG_QUICKTAP set
  int32_t lowDasMoves;     // Moves ending with dasAfter < das::DAS_FULL_THRESHOLD (15)
  int32_t wallChargeMoves; // Moves with MOVE_FLAG_WALL_CHARGE set
  int32_t incomingDasSum;  // Sum of pre-move dasCharge across all executed moves in the episode
};

static_assert(std::is_standard_layout_v<EpisodeDasStats>, "EpisodeDasStats must be standard layout");
static_assert(sizeof(EpisodeDasStats) == 20, "EpisodeDasStats layout must match Python ctypes struct");

// In DAS+QT mode, holding no D-pad input drops the piece vertically from spawn (x=SPAWN_COL,
// y=initialY, rot=0), so a collision-free spawn guarantees at least one legal placement regardless
// of startDas.
inline bool hasAnyLegalMoveDasQt(const das::Board20 &board, int pieceIdx, int gravity,
                                 int startDas) noexcept {
  assert(pieceIdx >= 0 && pieceIdx < das::NUM_PIECES);
  const das::PieceDef20 &piece = das::PIECES_20[pieceIdx];
  if (das::collides20(board, pieceIdx, das::SPAWN_COL, piece.initialY, 0)) {
    return false;
  }
  const int8_t *bot = piece.bottomSurface[0];
  bool spawnOk = true;
  for (int c = 0; c < 4; ++c) {
    if (bot[c] >= 0
        && (das::BOARD_ROWS - bot[c] - piece.initialY - board.surface[das::SPAWN_COL + c]) < 0) {
      spawnOk = false;
      break;
    }
  }
  if (spawnOk) {
    return true;
  }
  das::DasMoveList ml;
  getDasQtTables(gravity).searchMoves(board, pieceIdx, das::DasStartState::spawn(pieceIdx, startDas),
                                      ml);
  return ml.count > 0;
}

inline bool hasAnyLegalMoveForMode(const das::Board20 &board, int pieceIdx, int gravity,
                                   int startDas, PilotInputMode mode) noexcept {
  if (isDasQtMode(mode)) {
    return hasAnyLegalMoveDasQt(board, pieceIdx, gravity, startDas);
  }
  return das::hasAnyLegalMove(board, pieceIdx, gravity, toPeriodicInputSpeed(mode));
}

// Fast unconditional dead-spawn check:
// The I piece spawns horizontally at row 0, cols 3..6 (bit mask 0x078U). If all 4 of those cells
// are empty, I is guaranteed to have a legal placement under any periodic tap speed, DAS+QT charge,
// and gravity (stationary drop with zero shifts).
inline bool anyPieceHasLegalMove(const uint16_t afterRows[das::BOARD_ROWS], int gravity,
                                 das::InputSpeed inputSpeed = das::InputSpeed::Hz10) noexcept {
  if ((afterRows[0] & 0x078U) == 0U) {
    return true;
  }
  const das::Board20 b = das::Board20::fromRows(afterRows);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    if (das::hasAnyLegalMove(b, p, gravity, inputSpeed)) {
      return true;
    }
  }
  return false;
}

inline bool anyPieceHasLegalMoveForMode(const uint16_t afterRows[das::BOARD_ROWS], int gravity,
                                        int startDas, PilotInputMode mode) noexcept {
  if (!isDasQtMode(mode)) {
    return anyPieceHasLegalMove(afterRows, gravity, toPeriodicInputSpeed(mode));
  }
  if ((afterRows[0] & 0x078U) == 0U) {
    return true;
  }
  const das::Board20 b = das::Board20::fromRows(afterRows);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    if (hasAnyLegalMoveDasQt(b, p, gravity, startDas)) {
      return true;
    }
  }
  return false;
}

inline bool isSupportedStartLevel(int startLevel) noexcept {
  return startLevel == 18 || startLevel == 19 || startLevel == 26 || startLevel == 29;
}

inline bool isValidBaseLines(int startLevel, bool fixedLevelMode, int baseLines) noexcept {
  if (startLevel == 26) {
    return fixedLevelMode ? (baseLines == 0) : (baseLines == 200);
  }
  if (baseLines == 0) {
    return true;
  }
  return (startLevel == 19) && (!fixedLevelMode) && (baseLines == 130);
}

inline int levelForLines(int startLevel, bool fixedLevelMode, int baseLines, int lines) noexcept {
  if (fixedLevelMode) {
    return startLevel;
  }
  if (startLevel == 19 && baseLines == 130) {
    return 19 + (lines / 10);
  }
  if (startLevel == 26 && baseLines == 200) {
    return 26 + (lines / 10);
  }
  if (startLevel == 18) {
    return (lines < 130) ? 18 : (18 + (lines - 120) / 10);
  }
  if (startLevel == 19) {
    return (lines < 140) ? 19 : (19 + (lines - 130) / 10);
  }
  if (startLevel == 29) {
    return (lines < 200) ? 29 : (29 + (lines - 190) / 10);
  }
  return startLevel;
}

inline bool isValidBoardRows(const uint16_t rows[das::BOARD_ROWS]) noexcept {
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    if (rows[r] >= das::FULL_ROW_MASK) {
      return false;
    }
  }
  return true;
}

struct StartPoolEntry {
  uint16_t rows[das::BOARD_ROWS];
  int32_t lines;
  uint8_t prevPiece;  // 0..6 for sampleNextPiece, or 0xFF for sampleOpeningPiece
  uint8_t das = 0xFF; // 0..16 in DasQt pools, or 0xFF to inherit env->initDasCharge
};

inline das::Board20 buildZeroHoleBoardFromHeights(const std::array<int, das::BOARD_WIDTH> &h) noexcept {
  uint16_t rows[das::BOARD_ROWS] = {};
  for (int c = 0; c < das::BOARD_WIDTH; ++c) {
    const uint16_t bit = static_cast<uint16_t>(1U << (das::BOARD_WIDTH - 1 - c));
    const int hc = h[static_cast<size_t>(c)];
    for (int r = das::BOARD_ROWS - hc; r < das::BOARD_ROWS; ++r) {
      rows[r] |= bit;
    }
  }
  return das::Board20::fromRows(rows);
}

// Pure-math zero-prior 0-hole column profile generator (docs/strategic_reassessment.md §5):
// 50% random-walk surfaces (randomly left-right flipped for exact mirror symmetry),
// 50% random sparse deficits, enforcing exact NES board invariants:
//   - 0 holes (solid columns from bottom)
//   - min(h_i) == 0 (no un-cleared full rows)
//   - max(h_i) <= maxH (ample spawn/reachability clearance)
//   - sum(h_i) % 2 == 0 (every tetromino adds 4 cells and every clear removes 10)
inline das::Board20 sampleSeededZeroHoleBoard(das::Rng &rng, int maxH) noexcept {
  const int safeMaxH = std::clamp(maxH, 2, 10);
  std::array<int, das::BOARD_WIDTH> h{};
  for (int attempt = 0; attempt < 8; ++attempt) {
    if ((rng.nextU64() & 1ULL) == 0ULL) {
      h[0] = rng.nextInt(safeMaxH + 1);
      for (int c = 1; c < das::BOARD_WIDTH; ++c) {
        const int delta = rng.nextInt(5) - 2;
        h[static_cast<size_t>(c)] = std::clamp(h[static_cast<size_t>(c - 1)] + delta, 0, safeMaxH);
      }
      if ((rng.nextU64() & 1ULL) != 0ULL) {
        std::reverse(h.begin(), h.end());
      }
    } else {
      const int baseH = 2 + rng.nextInt(safeMaxH - 1); // 2..safeMaxH
      h.fill(baseH);
      const int k = 1 + rng.nextInt(5); // 1..5
      std::array<int, das::BOARD_WIDTH> cols = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
      for (int i = 0; i < k; ++i) {
        const int j = i + rng.nextInt(das::BOARD_WIDTH - i);
        std::swap(cols[static_cast<size_t>(i)], cols[static_cast<size_t>(j)]);
        const int col = cols[static_cast<size_t>(i)];
        const int depth = 1 + rng.nextInt(baseH); // 1..baseH
        h[static_cast<size_t>(col)] = baseH - depth;
      }
    }

    int minH = h[0];
    for (int c = 1; c < das::BOARD_WIDTH; ++c) {
      minH = std::min(minH, h[static_cast<size_t>(c)]);
    }
    int totalCells = 0;
    for (int c = 0; c < das::BOARD_WIDTH; ++c) {
      h[static_cast<size_t>(c)] -= minH;
      totalCells += h[static_cast<size_t>(c)];
    }

    if ((totalCells & 1) != 0) {
      int posCols[das::BOARD_WIDTH];
      int posCount = 0;
      for (int c = 0; c < das::BOARD_WIDTH; ++c) {
        if (h[static_cast<size_t>(c)] > 0) {
          posCols[posCount++] = c;
        }
      }
      if (posCount > 0) {
        const int pick = posCols[rng.nextInt(posCount)];
        h[static_cast<size_t>(pick)] -= 1;
        totalCells -= 1;
      }
    }

    if (totalCells > 0) {
      break;
    }
  }
  return buildZeroHoleBoardFromHeights(h);
}

// Targeted well-column 0-hole starting board generator (used for both single-well targeted
// seeding and untargeted uniform random-well seeding across seedWellMin..seedWellMax).
// Every column w in 0..9 receives the exact same height/roughness distribution:
//   - h[w] == 0 (unique open well)
//   - h[c] in [1, safeMaxH] for all c != w (50% flat-ish around baseH, 50% smooth +-1 walk)
//   - 0 holes, sum(h_i) % 2 == 0, all 7 pieces legally playable (safeMaxH <= 6 on L19+, <= 10 on L18).
inline das::Board20 sampleTargetedWellBoard(das::Rng &rng, int targetWell, int maxH) noexcept {
  const int safeMaxH = std::clamp(maxH, 2, 10);
  const int w = std::clamp(targetWell, 0, das::BOARD_WIDTH - 1);
  std::array<int, das::BOARD_WIDTH> h{};

  // Build 9 non-well column heights with identical distribution regardless of w.
  std::array<int, das::BOARD_WIDTH - 1> nonWell{};
  if ((rng.nextU64() & 1ULL) == 0ULL) {
    const int baseH = 2 + rng.nextInt(safeMaxH - 1); // 2..safeMaxH
    for (int i = 0; i < das::BOARD_WIDTH - 1; ++i) {
      const int dip = (rng.nextInt(3) == 0) ? 1 : 0;
      nonWell[static_cast<size_t>(i)] = std::max(1, baseH - dip);
    }
  } else {
    nonWell[0] = 1 + rng.nextInt(safeMaxH);
    for (int i = 1; i < das::BOARD_WIDTH - 1; ++i) {
      const int delta = rng.nextInt(3) - 1; // -1, 0, +1
      nonWell[static_cast<size_t>(i)] =
          std::clamp(nonWell[static_cast<size_t>(i - 1)] + delta, 1, safeMaxH);
    }
    if ((rng.nextU64() & 1ULL) != 0ULL) {
      std::reverse(nonWell.begin(), nonWell.end());
    }
  }

  int totalCells = 0;
  int idx = 0;
  for (int c = 0; c < das::BOARD_WIDTH; ++c) {
    if (c == w) {
      h[static_cast<size_t>(c)] = 0;
    } else {
      h[static_cast<size_t>(c)] = nonWell[static_cast<size_t>(idx++)];
      totalCells += h[static_cast<size_t>(c)];
    }
  }

  if ((totalCells & 1) != 0) {
    int decCols[das::BOARD_WIDTH];
    int decCount = 0;
    int incCols[das::BOARD_WIDTH];
    int incCount = 0;
    for (int c = 0; c < das::BOARD_WIDTH; ++c) {
      if (c == w) {
        continue;
      }
      if (h[static_cast<size_t>(c)] >= 2) {
        decCols[decCount++] = c;
      }
      if (h[static_cast<size_t>(c)] < safeMaxH) {
        incCols[incCount++] = c;
      }
    }
    if (decCount > 0) {
      h[static_cast<size_t>(decCols[rng.nextInt(decCount)])] -= 1;
    } else if (incCount > 0) {
      h[static_cast<size_t>(incCols[rng.nextInt(incCount)])] += 1;
    }
  }

  return buildZeroHoleBoardFromHeights(h);
}

inline int findUniqueDeepWellCol(const das::Board20 &board, int minDepth) noexcept {
  int minH = 99;
  int secondH = 99;
  int minCol = -1;
  for (int c = 0; c < das::BOARD_WIDTH; ++c) {
    const int hc = static_cast<int>(board.surface[c]);
    if (hc < minH) {
      secondH = minH;
      minH = hc;
      minCol = c;
    } else if (hc < secondH) {
      secondH = hc;
    }
  }
  if (minCol >= 0 && (secondH - minH) >= minDepth) {
    return minCol;
  }
  return -1;
}

struct GameState {
  das::Rng rng{1ULL};
  das::Rng policyRng{1ULL};
  das::Board20 board = das::Board20::empty();
  int curPiece = 0;
  int dasCharge = das::DAS_MAX_CHARGE;
  int lines = 0;
  int level = 18;
  int startLines = 0;
  int score = 0;
  int pieces = 0;
  int singles = 0;
  int doubles = 0;
  int triples = 0;
  int tetrises = 0;
  int qtMoves = 0;
  int lowDasMoves = 0;
  int wallChargeMoves = 0;
  int incomingDasSum = 0;
  bool done = false;
  bool toppedOut = false;
  bool hitLineCap = false;
  bool wasSeeded = false;
  int tetrisWellCol[das::BOARD_WIDTH] = {};
  int cleanWellCol[das::BOARD_WIDTH] = {};
  std::vector<CandEntry> cands;
  std::vector<uint16_t> rtPlanOffsets;
  std::vector<uint16_t> rtPlanEdgeCands;
  std::vector<uint16_t> rtPlanBestCand;
  bool rtPlansScored = false;

  void clearRtPlans() noexcept {
    rtPlanOffsets.clear();
    rtPlanEdgeCands.clear();
    rtPlanBestCand.clear();
    rtPlansScored = false;
  }

  void reset(int maxLines, bool useLineCap, int startLevel, bool fixedLevelMode, int baseLines,
             float seedFrac, int seedMaxH, int targetWell, int seedWellMin, int seedWellMax,
             float poolFrac, const std::vector<StartPoolEntry> &startPool, PilotInputMode inputMode,
             bool forceVanilla, int initDasCharge = das::DAS_MAX_CHARGE) noexcept {
    done = false;
    toppedOut = false;
    hitLineCap = false;
    score = 0;
    pieces = 0;
    singles = 0;
    doubles = 0;
    triples = 0;
    tetrises = 0;
    qtMoves = 0;
    lowDasMoves = 0;
    wallChargeMoves = 0;
    incomingDasSum = 0;
    dasCharge = std::clamp(initDasCharge, 0, das::DAS_MAX_CHARGE);
    std::memset(tetrisWellCol, 0, sizeof(tetrisWellCol));
    std::memset(cleanWellCol, 0, sizeof(cleanWellCol));
    cands.clear();
    clearRtPlans();

    if ((!forceVanilla) && (poolFrac > 0.0F) && (!startPool.empty())
        && (rng.nextUniform01() < poolFrac)) {
      const int poolN = static_cast<int>(startPool.size());
      for (int attempt = 0; attempt < 8; ++attempt) {
        const auto &e = startPool[static_cast<size_t>(rng.nextInt(poolN))];
        const das::Board20 candBoard = das::Board20::fromRows(e.rows);
        const int candLv = levelForLines(startLevel, fixedLevelMode, baseLines, e.lines);
        const int candPiece =
            (e.prevPiece == 0xFFU)
                ? rng.sampleOpeningPiece(das::RngMode::Nes)
                : rng.sampleNextPiece(das::RngMode::Nes, static_cast<int>(e.prevPiece));
        const int candDas =
            isDasQtMode(inputMode)
                ? ((e.das == 0xFFU) ? std::clamp(initDasCharge, 0, das::DAS_MAX_CHARGE)
                                    : std::clamp(static_cast<int>(e.das), 0, das::DAS_MAX_CHARGE))
                : das::DAS_MAX_CHARGE;
        if (hasAnyLegalMoveForMode(candBoard, candPiece, das::getGravity20(candLv), candDas,
                                   inputMode)) {
          board = candBoard;
          lines = e.lines;
          level = candLv;
          startLines = lines;
          curPiece = candPiece;
          dasCharge = candDas;
          wasSeeded = true;
          return;
        }
      }
      // Fallback to empty board if all 8 pool draws immediately spawn-died.
      board = das::Board20::empty();
      lines = 0;
      level = levelForLines(startLevel, fixedLevelMode, baseLines, 0);
      startLines = 0;
      curPiece = rng.sampleOpeningPiece(das::RngMode::Nes);
      wasSeeded = false;
      return;
    }

    const bool doSeed = (!forceVanilla) && (seedFrac > 0.0F) && (rng.nextUniform01() < seedFrac);
    wasSeeded = doSeed;
    if (doSeed) {
      if (targetWell >= 0) {
        board = sampleTargetedWellBoard(rng, targetWell, seedMaxH);
      } else if (seedWellMin >= 0) {
        const int w = seedWellMin + rng.nextInt(seedWellMax - seedWellMin + 1);
        board = sampleTargetedWellBoard(rng, w, seedMaxH);
      } else {
        board = sampleSeededZeroHoleBoard(rng, seedMaxH);
      }
      if (useLineCap) {
        const int margin = (maxLines <= 40) ? 8 : 15;
        const int maxStartL = std::max(0, maxLines - margin);
        lines = (maxStartL > 0) ? rng.nextInt(maxStartL + 1) : 0;
      } else {
        lines = 0;
      }
      level = levelForLines(startLevel, fixedLevelMode, baseLines, lines);
    } else {
      board = das::Board20::empty();
      lines = 0;
      level = levelForLines(startLevel, fixedLevelMode, baseLines, 0);
    }
    startLines = lines;
    curPiece = rng.sampleOpeningPiece(das::RngMode::Nes);
  }
};

struct SelfPlayEnv {
  int numGames = 0;
  int maxLines = 130;
  bool useLineCap = true;
  int maxPieces = 2000;
  int startLevel = 18;
  bool fixedLevelMode = false;
  int baseLines = 0;
  float seedFrac = 0.0F;
  int seedMaxH = 7;
  int targetWell = -1;
  int seedWellMin = -1;
  int seedWellMax = -1;
  float offTargetTetMult = 1.0F;
  float poolFrac = 0.0F;
  PilotInputMode inputMode = PilotInputMode::Hz10;
  int initDasCharge = das::DAS_MAX_CHARGE;
  mutable das::DasRtMoveTables::SpawnMoveBatchScratch dasScratch;
  mutable das::DasRtSearchResult rtSearchRes;
  mutable das::RtSearchScratch rtSearchScratch;
  mutable std::array<int16_t, das::DAS_MAX_LOCK_MOVES * (das::DAS_MAX_CHARGE + 1)>
      rtCellDasToCand{};
  mutable std::vector<float> rtQCandScratch;
  int lastExpandedTotal = 0;
  std::vector<int32_t> lastExpandedOffsets;
  std::vector<StartPoolEntry> startPool;
  std::vector<GameState> games;

  SelfPlayEnv(int nGames, int maxL, bool lineCap, int maxP, int startLv, bool fixedLv, int baseL,
              float sFrac, int sMaxH, int tWell, float offTetMult, PilotInputMode mode,
              uint64_t seed)
      : numGames(nGames), maxLines(maxL), useLineCap(lineCap), maxPieces(maxP),
        startLevel(startLv), fixedLevelMode(fixedLv), baseLines(baseL), seedFrac(sFrac),
        seedMaxH(sMaxH), targetWell(tWell), offTargetTetMult(offTetMult), inputMode(mode),
        lastExpandedOffsets(static_cast<size_t>(std::max(0, nGames) + 1), 0),
        games(static_cast<size_t>(std::max(0, nGames))) {
    if (isDasQtRt18Mode(inputMode)) {
      if (fixedLevelMode) {
        (void)getDasQtRt18Tables(das::getGravity20(startLevel));
      } else {
        (void)getDasQtRt18Tables(das::GRAVITY_L18);
        (void)getDasQtRt18Tables(das::GRAVITY_L19);
        (void)getDasQtRt18Tables(das::GRAVITY_L29);
      }
    } else if (isDasQtMode(inputMode)) {
      if (fixedLevelMode) {
        (void)getDasQtTables(das::getGravity20(startLevel));
      } else {
        (void)getDasQtTables(das::GRAVITY_L18);
        (void)getDasQtTables(das::GRAVITY_L19);
        (void)getDasQtTables(das::GRAVITY_L29);
      }
    }
    for (auto &gs : games) {
      gs.cands.reserve(das::MAX_PLACEMENTS);
    }
    resetAll(seed, false);
  }

  void seedGameRngs(int g, uint64_t seed) noexcept {
    const uint64_t gSeed =
        das::detail::splitmix64Mix(seed ^ (static_cast<uint64_t>(g + 1) * 0x9E3779B97F4A7C15ULL));
    const uint64_t pSeed = das::detail::splitmix64Mix(
        (seed ^ 0xD6E8FEB86659FD93ULL) + static_cast<uint64_t>(g + 1) * 0xBF58476D1CE4E5B9ULL);
    auto &gs = games[static_cast<size_t>(g)];
    gs.rng = das::Rng(gSeed == 0ULL ? 1ULL : gSeed);
    gs.policyRng = das::Rng(pSeed == 0ULL ? 1ULL : pSeed);
  }

  void resetAll(uint64_t seed, bool forceVanilla) {
    lastExpandedTotal = 0;
    std::fill(lastExpandedOffsets.begin(), lastExpandedOffsets.end(), 0);
    for (int g = 0; g < numGames; ++g) {
      seedGameRngs(g, seed);
      games[static_cast<size_t>(g)].reset(maxLines, useLineCap, startLevel, fixedLevelMode,
                                          baseLines, seedFrac, seedMaxH, targetWell, seedWellMin,
                                          seedWellMax, poolFrac, startPool, inputMode, forceVanilla,
                                          initDasCharge);
    }
  }
};

inline int envExpandImpl(SelfPlayEnv *env, int max_cands, int32_t *out_offsets, uint16_t *out_rows,
                         uint8_t *out_piece, int32_t *out_lines, int32_t *out_level,
                         float *out_reward, uint8_t *out_terminal, uint8_t *out_hit_line_cap,
                         uint8_t *out_das_opt, uint8_t *out_flags_opt) noexcept {
  const bool dasMode = isDasQtMode(env->inputMode);
  const das::InputSpeed periodicSpeed =
      dasMode ? das::InputSpeed::Hz10 : toPeriodicInputSpeed(env->inputMode);
  const bool applyWellDiscount = (env->targetWell >= 0) && (env->offTargetTetMult < 1.0F);
  das::PlacementList pl;
  das::DasMoveList ml;
  int total = 0;
  out_offsets[0] = 0;

  auto emitCand = [&](GameState &gs, int candIdx, int outIdx, int rot, int x, int y,
                      uint8_t dasAfter, uint8_t moveFlags) noexcept {
    auto &ce = gs.cands[static_cast<size_t>(candIdx)];
    ce.lc = das::applyPlacement20(gs.board, gs.curPiece, rot, x, y, ce.afterRows);
    ce.nextLines = gs.lines + static_cast<int32_t>(ce.lc);
    ce.nextLevel =
        env->fixedLevelMode
            ? env->startLevel
            : das::getLevelAfterLineClears20(gs.level, env->baseLines + gs.lines,
                                             static_cast<int>(ce.lc));
    ce.rawReward = static_cast<float>(das::nesRawScore(static_cast<int>(ce.lc), ce.nextLevel));
    ce.trainReward = ce.rawReward;
    const int tetColInt = (ce.lc == 4U) ? (x + 2) : -1;
    ce.tetCol = (tetColInt >= 0 && tetColInt < das::BOARD_WIDTH)
                    ? static_cast<uint8_t>(tetColInt)
                    : 0xFFU;
    if (applyWellDiscount && ce.lc == 4U && tetColInt != env->targetWell) {
      ce.trainReward = ce.rawReward * env->offTargetTetMult;
    }
    ce.piece = static_cast<uint8_t>(gs.curPiece);
    ce.dasAfter = dasAfter;
    ce.moveFlags = moveFlags;
    ce.hitLineCap = (env->useLineCap && ce.nextLines >= env->maxLines) ? 1U : 0U;
    ce.deadPieceMask = 0U;
    if (ce.hitLineCap != 0U) {
      ce.terminal = 1U;
    } else if (isDasQtRt18Mode(env->inputMode)) {
      if (((ce.afterRows[0] | ce.afterRows[1]) & 0x078U) != 0U) {
        const int nextGrav = das::getGravity20(ce.nextLevel);
        const das::Board20 afterBoard = das::Board20::fromRows(ce.afterRows);
        uint8_t dmask = 0U;
        for (int np = 0; np < das::NUM_PIECES; ++np) {
          if (!hasAnyLegalMoveDasQt(afterBoard, np, nextGrav, static_cast<int>(ce.dasAfter))) {
            dmask |= static_cast<uint8_t>(1U << np);
          }
        }
        ce.deadPieceMask = dmask;
        ce.terminal = (dmask == 0x7FU) ? 1U : 0U;
      } else {
        ce.deadPieceMask = 0U;
        ce.terminal = 0U;
      }
    } else {
      const int nextGrav = das::getGravity20(ce.nextLevel);
      ce.terminal =
          anyPieceHasLegalMoveForMode(ce.afterRows, nextGrav, static_cast<int>(ce.dasAfter),
                                      env->inputMode)
              ? 0U
              : 1U;
    }

    std::memcpy(out_rows + static_cast<size_t>(outIdx) * das::BOARD_ROWS, ce.afterRows,
                das::BOARD_ROWS * sizeof(uint16_t));
    out_piece[outIdx] = ce.piece;
    out_lines[outIdx] = ce.nextLines;
    out_level[outIdx] = ce.nextLevel;
    out_reward[outIdx] = ce.trainReward;
    out_terminal[outIdx] = ce.terminal;
    out_hit_line_cap[outIdx] = ce.hitLineCap;
    if (out_das_opt != nullptr) {
      out_das_opt[outIdx] = ce.dasAfter;
    }
    if (out_flags_opt != nullptr) {
      out_flags_opt[outIdx] = ce.moveFlags;
    }
  };

  const bool rt18Mode = isDasQtRt18Mode(env->inputMode);
  env->lastExpandedTotal = 0;

  for (int g = 0; g < env->numGames; ++g) {
    auto &gs = env->games[static_cast<size_t>(g)];
    gs.cands.clear();
    gs.clearRtPlans();
    if (gs.done) {
      out_offsets[g + 1] = total;
      continue;
    }

    const int grav = das::getGravity20(gs.level);
    if (rt18Mode) {
      getDasQtRt18Tables(grav).searchRt(gs.board, gs.curPiece, gs.dasCharge, env->rtSearchRes,
                                        &env->rtSearchScratch);
      const auto &res = env->rtSearchRes;
      if (res.numUniqueCells <= 0) {
        return -1;
      }
      const int stride = das::DAS_MAX_CHARGE + 1;
      std::memset(env->rtCellDasToCand.data(), 0xFF,
                  static_cast<size_t>(res.numUniqueCells * stride) * sizeof(int16_t));

      auto internEdge = [&](const das::AdjEdge &e) noexcept -> int {
        const int key = static_cast<int>(e.cellIdx) * stride + static_cast<int>(e.dasAfter);
        int16_t &slot = env->rtCellDasToCand[static_cast<size_t>(key)];
        if (slot >= 0) {
          return static_cast<int>(slot);
        }
        if (total >= max_cands) {
          return -1;
        }
        const int cidx = static_cast<int>(gs.cands.size());
        gs.cands.emplace_back();
        const das::CompactPlacement &cp = res.uniqueCells[e.cellIdx];
        emitCand(gs, cidx, total, static_cast<int>(cp.rot), static_cast<int>(cp.x),
                 static_cast<int>(cp.y), e.dasAfter, 0U);
        ++total;
        slot = static_cast<int16_t>(cidx);
        return cidx;
      };

      gs.rtPlanOffsets.push_back(0U);
      for (int i = 0; i < res.numEarlyMoves; ++i) {
        const int cidx = internEdge(res.earlyMoves[i]);
        if (cidx < 0) {
          return -1;
        }
        gs.rtPlanEdgeCands.push_back(static_cast<uint16_t>(cidx));
        gs.rtPlanOffsets.push_back(static_cast<uint16_t>(gs.rtPlanEdgeCands.size()));
      }
      for (int a = 0; a < res.numAdjStates; ++a) {
        const uint16_t beg = res.adjMoveOffset[a];
        const uint16_t end = res.adjMoveOffset[a + 1];
        if (end <= beg) {
          continue;
        }
        for (uint16_t j = beg; j < end; ++j) {
          const int cidx = internEdge(res.adjEdges[j]);
          if (cidx < 0) {
            return -1;
          }
          gs.rtPlanEdgeCands.push_back(static_cast<uint16_t>(cidx));
        }
        gs.rtPlanOffsets.push_back(static_cast<uint16_t>(gs.rtPlanEdgeCands.size()));
      }
      if (gs.rtPlanOffsets.size() <= 1U) {
        return -1;
      }
    } else if (dasMode) {
      const das::DasStartState sp = das::DasStartState::spawn(gs.curPiece, gs.dasCharge);
      getDasQtTables(grav).searchMoves(gs.board, gs.curPiece, sp, ml);
      if (ml.count == 0 || ml.count > max_cands - total) {
        return -1;
      }
      gs.cands.resize(static_cast<size_t>(ml.count));
      for (int i = 0; i < ml.count; ++i) {
        const das::DasLockMove &m = ml.data[i];
        emitCand(gs, i, total + i, static_cast<int>(m.rot), static_cast<int>(m.x),
                 static_cast<int>(m.y), m.dasChargeAfter, m.flags);
      }
      total += ml.count;
    } else {
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(gs.board);
      das::findPlacements(gs.board, tucks, gs.curPiece, grav, pl, periodicSpeed);
      if (pl.count == 0 || pl.count > max_cands - total) {
        return -1;
      }
      gs.cands.resize(static_cast<size_t>(pl.count));
      for (int i = 0; i < pl.count; ++i) {
        const das::CompactPlacement &p = pl.data[i];
        emitCand(gs, i, total + i, static_cast<int>(p.rot), static_cast<int>(p.x),
                 static_cast<int>(p.y), static_cast<uint8_t>(das::DAS_MAX_CHARGE), 0U);
      }
      total += pl.count;
    }
    out_offsets[g + 1] = total;
  }

  env->lastExpandedTotal = total;
  std::memcpy(env->lastExpandedOffsets.data(), out_offsets,
              static_cast<size_t>(env->numGames + 1) * sizeof(int32_t));
  return total;
}

inline int envScoreRtPlansImpl(SelfPlayEnv *env, int num_cands, const float *in_v_all7,
                               const uint8_t *in_cand_valid_mask_opt, float score_unit,
                               int use_train_reward, int max_plans, int32_t *out_plan_offsets,
                               float *out_plan_q) noexcept {
  if (!isDasQtRt18Mode(env->inputMode) || num_cands != env->lastExpandedTotal
      || !std::isfinite(score_unit) || score_unit <= 0.0F || max_plans < 0) {
    return -1;
  }
  // Pre-validate all games and in_v_all7 finiteness before mutating any game state.
  int checkTotalPlans = 0;
  for (int g = 0; g < env->numGames; ++g) {
    const auto &gs = env->games[static_cast<size_t>(g)];
    if (gs.done) {
      continue;
    }
    const int nCands = static_cast<int>(gs.cands.size());
    const int nPlans =
        (gs.rtPlanOffsets.size() > 1U) ? static_cast<int>(gs.rtPlanOffsets.size() - 1U) : 0;
    if (nCands <= 0 || nPlans <= 0 || nPlans > max_plans - checkTotalPlans) {
      return -1;
    }
    checkTotalPlans += nPlans;
  }
  const size_t totalV = static_cast<size_t>(num_cands) * das::NUM_PIECES;
  for (size_t i = 0; i < totalV; ++i) {
    if (!std::isfinite(in_v_all7[i])) {
      return -1;
    }
  }

  constexpr float kMaskedPlanSentinel = -1.0e9F;
  const float invUnit = 1.0F / score_unit;
  const bool trainRew = (use_train_reward != 0);
  int totalPlans = 0;
  out_plan_offsets[0] = 0;
  auto &qCand = env->rtQCandScratch;

  for (int g = 0; g < env->numGames; ++g) {
    auto &gs = env->games[static_cast<size_t>(g)];
    if (gs.done) {
      out_plan_offsets[g + 1] = totalPlans;
      continue;
    }
    const int base = env->lastExpandedOffsets[static_cast<size_t>(g)];
    const int nCands = static_cast<int>(gs.cands.size());
    const int nPlans = static_cast<int>(gs.rtPlanOffsets.size() - 1U);

    qCand.resize(static_cast<size_t>(nCands) * das::NUM_PIECES);
    for (int c = 0; c < nCands; ++c) {
      const bool validC =
          (in_cand_valid_mask_opt == nullptr) || (in_cand_valid_mask_opt[base + c] != 0U);
      if (!validC) {
        continue;
      }
      const CandEntry &ce = gs.cands[static_cast<size_t>(c)];
      const float rTeq = (trainRew ? ce.trainReward : ce.rawReward) * invUnit;
      const float *vRow = in_v_all7 + static_cast<size_t>(base + c) * das::NUM_PIECES;
      for (int np = 0; np < das::NUM_PIECES; ++np) {
        float vCont = 0.0F;
        if (ce.hitLineCap != 0U) {
          vCont = std::max(0.0F, vRow[np]);
        } else if (ce.terminal == 0U && ((ce.deadPieceMask & static_cast<uint8_t>(1U << np)) == 0U)) {
          vCont = std::max(0.0F, vRow[np]);
        }
        qCand[static_cast<size_t>(c) * das::NUM_PIECES + static_cast<size_t>(np)] = rTeq + vCont;
      }
    }

    gs.rtPlanBestCand.resize(static_cast<size_t>(nPlans) * das::NUM_PIECES);
    const auto &transRow = das::NES_TRANSITION_NUM[gs.curPiece];
    constexpr float kInvDenom = 1.0F / static_cast<float>(das::NES_TRANSITION_DENOM);

    for (int p = 0; p < nPlans; ++p) {
      const uint16_t beg = gs.rtPlanOffsets[static_cast<size_t>(p)];
      const uint16_t end = gs.rtPlanOffsets[static_cast<size_t>(p + 1)];
      float bestQ[das::NUM_PIECES];
      uint16_t bestC[das::NUM_PIECES];
      bool anyValidEdge = false;
      for (int np = 0; np < das::NUM_PIECES; ++np) {
        bestC[np] = gs.rtPlanEdgeCands[beg];
        bestQ[np] = -std::numeric_limits<float>::infinity();
      }
      for (uint16_t j = beg; j < end; ++j) {
        const uint16_t cidx = gs.rtPlanEdgeCands[j];
        if (in_cand_valid_mask_opt != nullptr && in_cand_valid_mask_opt[base + cidx] == 0U) {
          continue;
        }
        const float *qj = qCand.data() + static_cast<size_t>(cidx) * das::NUM_PIECES;
        if (!anyValidEdge) {
          for (int np = 0; np < das::NUM_PIECES; ++np) {
            bestQ[np] = qj[np];
            bestC[np] = cidx;
          }
          anyValidEdge = true;
        } else {
          for (int np = 0; np < das::NUM_PIECES; ++np) {
            if (qj[np] > bestQ[np]) {
              bestQ[np] = qj[np];
              bestC[np] = cidx;
            }
          }
        }
      }
      float qPlan = 0.0F;
      for (int np = 0; np < das::NUM_PIECES; ++np) {
        gs.rtPlanBestCand[static_cast<size_t>(p) * das::NUM_PIECES + static_cast<size_t>(np)] =
            bestC[np];
        if (anyValidEdge) {
          qPlan += (static_cast<float>(transRow[np]) * kInvDenom) * bestQ[np];
        }
      }
      out_plan_q[totalPlans + p] = anyValidEdge ? qPlan : kMaskedPlanSentinel;
    }

    gs.rtPlansScored = true;
    totalPlans += nPlans;
    out_plan_offsets[g + 1] = totalPlans;
  }

  return totalPlans;
}

inline void envStepCommon(SelfPlayEnv *env, int g, int cidx, int forcedNextPiece, int auto_reset,
                          int &numDone, EpisodeSummary *out_summaries,
                          EpisodeDasStats *out_das_stats_opt) noexcept {
  auto &gs = env->games[static_cast<size_t>(g)];
  const auto ce = gs.cands[static_cast<size_t>(cidx)];
  gs.cands.clear();
  gs.clearRtPlans();

  if (ce.lc == 4U && ce.tetCol < das::BOARD_WIDTH) {
    gs.tetrisWellCol[ce.tetCol] += 1;
  }
  if (gs.board.numHoles == 0U) {
    const int wcol = findUniqueDeepWellCol(gs.board, 2);
    if (wcol >= 0) {
      gs.cleanWellCol[wcol] += 1;
    }
  }

  gs.incomingDasSum += gs.dasCharge;
  if ((ce.moveFlags & das::MOVE_FLAG_QUICKTAP) != 0U) {
    gs.qtMoves += 1;
  }
  if (ce.dasAfter < static_cast<uint8_t>(das::DAS_FULL_THRESHOLD)) {
    gs.lowDasMoves += 1;
  }
  if ((ce.moveFlags & das::MOVE_FLAG_WALL_CHARGE) != 0U) {
    gs.wallChargeMoves += 1;
  }

  gs.board = das::Board20::fromRows(ce.afterRows);
  gs.lines = ce.nextLines;
  gs.level = ce.nextLevel;
  gs.dasCharge = static_cast<int>(ce.dasAfter);
  gs.score += static_cast<int>(ce.rawReward);
  gs.pieces += 1;
  if (ce.lc == 1U) {
    gs.singles += 1;
  } else if (ce.lc == 2U) {
    gs.doubles += 1;
  } else if (ce.lc == 3U) {
    gs.triples += 1;
  } else if (ce.lc == 4U) {
    gs.tetrises += 1;
  }

  if (ce.hitLineCap != 0U) {
    gs.done = true;
    gs.hitLineCap = true;
  } else {
    const int nextPiece = (forcedNextPiece >= 0)
                              ? forcedNextPiece
                              : gs.rng.sampleNextPiece(das::RngMode::Nes, gs.curPiece);
    const int nextGrav = das::getGravity20(gs.level);
    gs.curPiece = nextPiece;
    if (!hasAnyLegalMoveForMode(gs.board, nextPiece, nextGrav, gs.dasCharge, env->inputMode)) {
      gs.done = true;
      gs.toppedOut = true;
    } else if (gs.pieces >= env->maxPieces) {
      gs.done = true;
      gs.toppedOut = false;
    }
  }

  if (gs.done) {
    const int doneIdx = numDone++;
    EpisodeSummary &sum = out_summaries[doneIdx];
    sum.gameIdx = g;
    sum.score = gs.score;
    sum.lines = gs.lines;
    sum.pieces = gs.pieces;
    sum.singles = gs.singles;
    sum.doubles = gs.doubles;
    sum.triples = gs.triples;
    sum.tetrises = gs.tetrises;
    sum.startLines = gs.startLines;
    sum.toppedOut = gs.toppedOut ? 1U : 0U;
    sum.hitLineCap = gs.hitLineCap ? 1U : 0U;
    sum.wasSeeded = gs.wasSeeded ? 1U : 0U;
    sum.nextPiece = gs.hitLineCap ? 0xFFU : static_cast<uint8_t>(gs.curPiece);
    std::memcpy(sum.tetrisWellCol, gs.tetrisWellCol, sizeof(sum.tetrisWellCol));
    std::memcpy(sum.cleanWellCol, gs.cleanWellCol, sizeof(sum.cleanWellCol));

    if (out_das_stats_opt != nullptr) {
      EpisodeDasStats &ds = out_das_stats_opt[doneIdx];
      ds.gameIdx = g;
      ds.qtMoves = gs.qtMoves;
      ds.lowDasMoves = gs.lowDasMoves;
      ds.wallChargeMoves = gs.wallChargeMoves;
      ds.incomingDasSum = gs.incomingDasSum;
    }

    if (auto_reset != 0) {
      gs.reset(env->maxLines, env->useLineCap, env->startLevel, env->fixedLevelMode, env->baseLines,
               env->seedFrac, env->seedMaxH, env->targetWell, env->seedWellMin, env->seedWellMax,
               env->poolFrac, env->startPool, env->inputMode, false, env->initDasCharge);
    }
  }
}

inline int envStepRtImpl(SelfPlayEnv *env, int num_games, const int32_t *chosen_plan_idx,
                         const int32_t *override_cand_local_opt, int auto_reset,
                         EpisodeSummary *out_summaries, EpisodeDasStats *out_das_stats_opt,
                         int32_t *out_chosen_cand_local) noexcept {
  if (!isDasQtRt18Mode(env->inputMode) || num_games != env->numGames) {
    return -1;
  }
  for (int g = 0; g < env->numGames; ++g) {
    const auto &gs = env->games[static_cast<size_t>(g)];
    if (gs.done) {
      continue;
    }
    const int32_t ov = (override_cand_local_opt != nullptr) ? override_cand_local_opt[g] : -1;
    if (ov < -1) {
      return -1;
    }
    if (ov >= 0) {
      const int nCands = static_cast<int>(gs.cands.size());
      if (nCands <= 0 || ov >= nCands) {
        return -1;
      }
    } else {
      const int nPlans =
          (gs.rtPlanOffsets.size() > 1U) ? static_cast<int>(gs.rtPlanOffsets.size() - 1U) : 0;
      if (!gs.rtPlansScored || chosen_plan_idx[g] < 0 || chosen_plan_idx[g] >= nPlans) {
        return -1;
      }
    }
  }

  int numDone = 0;
  for (int g = 0; g < env->numGames; ++g) {
    auto &gs = env->games[static_cast<size_t>(g)];
    if (gs.done) {
      out_chosen_cand_local[g] = 0;
      continue;
    }
    if (override_cand_local_opt != nullptr && override_cand_local_opt[g] >= 0) {
      const int cidx = override_cand_local_opt[g];
      out_chosen_cand_local[g] = cidx;
      envStepCommon(env, g, cidx, -1, auto_reset, numDone, out_summaries, out_das_stats_opt);
    } else {
      const int nextPiece = gs.rng.sampleNextPiece(das::RngMode::Nes, gs.curPiece);
      const int cidx = static_cast<int>(
          gs.rtPlanBestCand[static_cast<size_t>(chosen_plan_idx[g]) * das::NUM_PIECES
                            + static_cast<size_t>(nextPiece)]);
      out_chosen_cand_local[g] = cidx;
      envStepCommon(env, g, cidx, nextPiece, auto_reset, numDone, out_summaries, out_das_stats_opt);
    }
  }
  return numDone;
}

inline int envStepImpl(SelfPlayEnv *env, int num_games, const int32_t *chosen_local_idx,
                       int auto_reset, EpisodeSummary *out_summaries,
                       EpisodeDasStats *out_das_stats_opt) noexcept {
  if (isDasQtRt18Mode(env->inputMode) || num_games != env->numGames) {
    return -1;
  }
  for (int g = 0; g < env->numGames; ++g) {
    const auto &gs = env->games[static_cast<size_t>(g)];
    if (gs.done) {
      continue;
    }
    const int cidx = chosen_local_idx[g];
    if (cidx < 0 || cidx >= static_cast<int>(gs.cands.size())) {
      return -1;
    }
  }

  int numDone = 0;
  for (int g = 0; g < env->numGames; ++g) {
    const auto &gs = env->games[static_cast<size_t>(g)];
    if (gs.done) {
      continue;
    }
    envStepCommon(env, g, chosen_local_idx[g], -1, auto_reset, numDone, out_summaries,
                  out_das_stats_opt);
  }

  return numDone;
}

inline int envExpand2PlyImpl(const SelfPlayEnv *env, int num_pairs, const int32_t *pair_game_idx,
                             const int32_t *pair_cand_idx, int max_cands2,
                             int32_t *out_slot_offsets, uint16_t *out_rows2, uint8_t *out_piece2,
                             int32_t *out_lines2, int32_t *out_level2, float *out_reward2,
                             uint8_t *out_terminal2, uint8_t *out_hit_cap2,
                             uint8_t *out_das2_opt) noexcept {
  const bool dasMode = isDasQtMode(env->inputMode);
  const das::InputSpeed periodicSpeed =
      dasMode ? das::InputSpeed::Hz10 : toPeriodicInputSpeed(env->inputMode);
  const bool applyWellDiscount = (env->targetWell >= 0) && (env->offTargetTetMult < 1.0F);
  das::PlacementList pl2;
  das::DasMoveList pieceMoves[das::NUM_PIECES];
  int total2 = 0;

  auto emitChild2 = [&](const CandEntry &ce1, const das::Board20 &b1, int nextP, int idx2, int rot,
                        int x, int y, uint8_t dasAfter2) noexcept {
    uint16_t rows2[das::BOARD_ROWS];
    const uint8_t lc2 = das::applyPlacement20(b1, nextP, rot, x, y, rows2);
    const int32_t lines2 = ce1.nextLines + static_cast<int32_t>(lc2);
    const int32_t level2 =
        env->fixedLevelMode
            ? env->startLevel
            : das::getLevelAfterLineClears20(ce1.nextLevel, env->baseLines + ce1.nextLines,
                                             static_cast<int>(lc2));
    float reward2 = static_cast<float>(das::nesRawScore(static_cast<int>(lc2), level2));
    if (applyWellDiscount && lc2 == 4U) {
      const int tetCol2 = x + 2;
      if (tetCol2 != env->targetWell) {
        reward2 *= env->offTargetTetMult;
      }
    }
    const uint8_t hitCap2 = (env->useLineCap && lines2 >= env->maxLines) ? 1U : 0U;
    const uint8_t term2 =
        (hitCap2 != 0U)
            ? 1U
            : (anyPieceHasLegalMoveForMode(rows2, das::getGravity20(level2),
                                           static_cast<int>(dasAfter2), env->inputMode)
                   ? 0U
                   : 1U);

    std::memcpy(out_rows2 + static_cast<size_t>(idx2) * das::BOARD_ROWS, rows2,
                das::BOARD_ROWS * sizeof(uint16_t));
    out_piece2[idx2] = static_cast<uint8_t>(nextP);
    out_lines2[idx2] = lines2;
    out_level2[idx2] = level2;
    out_reward2[idx2] = reward2;
    out_terminal2[idx2] = term2;
    out_hit_cap2[idx2] = hitCap2;
    if (out_das2_opt != nullptr) {
      out_das2_opt[idx2] = dasAfter2;
    }
  };

  for (int pIdx = 0; pIdx < num_pairs; ++pIdx) {
    const int g = pair_game_idx[pIdx];
    const int cidx = pair_cand_idx[pIdx];
    if (g < 0 || g >= env->numGames) {
      return -1;
    }
    const auto &gs = env->games[static_cast<size_t>(g)];
    if (gs.done || cidx < 0 || cidx >= static_cast<int>(gs.cands.size())) {
      return -1;
    }
    const auto &ce1 = gs.cands[static_cast<size_t>(cidx)];
    if (ce1.terminal != 0U) {
      return -1;
    }

    const das::Board20 b1 = das::Board20::fromRows(ce1.afterRows);
    const int grav1 = das::getGravity20(ce1.nextLevel);

    if (dasMode) {
      const int startDas1 = static_cast<int>(ce1.dasAfter);
      getDasQtTables(grav1).searchSpawnMovesAllPiecesMultiDas(b1, &startDas1, 1, pieceMoves,
                                                              env->dasScratch);
      for (int nextP = 0; nextP < das::NUM_PIECES; ++nextP) {
        out_slot_offsets[pIdx * das::NUM_PIECES + nextP] = total2;
        const das::DasMoveList &ml2 = pieceMoves[nextP];
        if (ml2.count == 0) {
          continue;
        }
        if (ml2.count > max_cands2 - total2) {
          return -1;
        }
        for (int j = 0; j < ml2.count; ++j) {
          const das::DasLockMove &m2 = ml2.data[j];
          emitChild2(ce1, b1, nextP, total2 + j, static_cast<int>(m2.rot), static_cast<int>(m2.x),
                     static_cast<int>(m2.y), m2.dasChargeAfter);
        }
        total2 += ml2.count;
      }
    } else {
      const das::TuckSetupInfo tucks1 = das::computeTuckSetupInfo(b1);
      for (int nextP = 0; nextP < das::NUM_PIECES; ++nextP) {
        out_slot_offsets[pIdx * das::NUM_PIECES + nextP] = total2;
        das::findPlacements(b1, tucks1, nextP, grav1, pl2, periodicSpeed);
        if (pl2.count == 0) {
          continue;
        }
        if (pl2.count > max_cands2 - total2) {
          return -1;
        }
        for (int j = 0; j < pl2.count; ++j) {
          const das::CompactPlacement &p2 = pl2.data[j];
          emitChild2(ce1, b1, nextP, total2 + j, static_cast<int>(p2.rot), static_cast<int>(p2.x),
                     static_cast<int>(p2.y), static_cast<uint8_t>(das::DAS_MAX_CHARGE));
        }
        total2 += pl2.count;
      }
    }
  }

  out_slot_offsets[num_pairs * das::NUM_PIECES] = total2;
  return total2;
}

inline int expandBoardsAll7Impl(int num_parents, const uint16_t *in_rows, const int32_t *in_lines,
                                const int32_t *in_level, const uint8_t *in_das_opt, int max_lines,
                                int start_level, int fixed_level, int base_lines,
                                PilotInputMode mode, bool lineCap, int max_cands_out,
                                int32_t *out_slot_offsets, uint16_t *out_rows, uint8_t *out_piece,
                                int32_t *out_lines, int32_t *out_level, float *out_reward,
                                uint8_t *out_terminal, uint8_t *out_hit_cap,
                                uint8_t *out_das_opt) {
  const bool fixedMode = (fixed_level != 0);
  const bool dasMode = isDasQtMode(mode);
  const das::InputSpeed periodicSpeed =
      dasMode ? das::InputSpeed::Hz10 : toPeriodicInputSpeed(mode);
  das::PlacementList pl;
  thread_local das::DasRtMoveTables::SpawnMoveBatchScratch dasScratch;
  das::DasMoveList pieceMoves[das::NUM_PIECES];
  int totalOut = 0;

  auto emitChild = [&](const das::Board20 &b, int32_t curLines, int32_t curLevel, int nextP,
                       int idx, int rot, int x, int y, uint8_t dasAfter) noexcept {
    uint16_t childRows[das::BOARD_ROWS];
    const uint8_t lc = das::applyPlacement20(b, nextP, rot, x, y, childRows);
    const int32_t childLines = curLines + static_cast<int32_t>(lc);
    const int32_t childLevel =
        fixedMode ? start_level
                  : das::getLevelAfterLineClears20(curLevel, base_lines + curLines,
                                                   static_cast<int>(lc));
    const float reward = static_cast<float>(das::nesRawScore(static_cast<int>(lc), childLevel));
    const uint8_t hitCap = (lineCap && childLines >= max_lines) ? 1U : 0U;
    const uint8_t term =
        (hitCap != 0U)
            ? 1U
            : (anyPieceHasLegalMoveForMode(childRows, das::getGravity20(childLevel),
                                           static_cast<int>(dasAfter), mode)
                   ? 0U
                   : 1U);

    std::memcpy(out_rows + static_cast<size_t>(idx) * das::BOARD_ROWS, childRows,
                das::BOARD_ROWS * sizeof(uint16_t));
    out_piece[idx] = static_cast<uint8_t>(nextP);
    out_lines[idx] = childLines;
    out_level[idx] = childLevel;
    out_reward[idx] = reward;
    out_terminal[idx] = term;
    out_hit_cap[idx] = hitCap;
    if (out_das_opt != nullptr) {
      out_das_opt[idx] = dasAfter;
    }
  };

  for (int pIdx = 0; pIdx < num_parents; ++pIdx) {
    const int32_t curLines = in_lines[pIdx];
    const int32_t curLevel = in_level[pIdx];
    if (curLines < 0 || (lineCap && curLines >= max_lines) || curLevel < 0) {
      return -1;
    }
    const uint16_t *parentRows = in_rows + static_cast<size_t>(pIdx) * das::BOARD_ROWS;
    const das::Board20 b = das::Board20::fromRows(parentRows);
    const int grav = das::getGravity20(curLevel);

    if (in_das_opt != nullptr && static_cast<int>(in_das_opt[pIdx]) > das::DAS_MAX_CHARGE) {
      return -1;
    }

    if (dasMode) {
      const int startDas = static_cast<int>(in_das_opt[pIdx]);
      getDasQtTables(grav).searchSpawnMovesAllPiecesMultiDas(b, &startDas, 1, pieceMoves,
                                                             dasScratch);
      for (int nextP = 0; nextP < das::NUM_PIECES; ++nextP) {
        out_slot_offsets[pIdx * das::NUM_PIECES + nextP] = totalOut;
        const das::DasMoveList &ml = pieceMoves[nextP];
        if (ml.count == 0) {
          continue;
        }
        if (ml.count > max_cands_out - totalOut) {
          return -1;
        }
        for (int j = 0; j < ml.count; ++j) {
          const das::DasLockMove &m = ml.data[j];
          emitChild(b, curLines, curLevel, nextP, totalOut + j, static_cast<int>(m.rot),
                    static_cast<int>(m.x), static_cast<int>(m.y), m.dasChargeAfter);
        }
        totalOut += ml.count;
      }
    } else {
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
      for (int nextP = 0; nextP < das::NUM_PIECES; ++nextP) {
        out_slot_offsets[pIdx * das::NUM_PIECES + nextP] = totalOut;
        das::findPlacements(b, tucks, nextP, grav, pl, periodicSpeed);
        if (pl.count == 0) {
          continue;
        }
        if (pl.count > max_cands_out - totalOut) {
          return -1;
        }
        for (int j = 0; j < pl.count; ++j) {
          const das::CompactPlacement &cp = pl.data[j];
          emitChild(b, curLines, curLevel, nextP, totalOut + j, static_cast<int>(cp.rot),
                    static_cast<int>(cp.x), static_cast<int>(cp.y),
                    static_cast<uint8_t>(das::DAS_MAX_CHARGE));
        }
        totalOut += pl.count;
      }
    }
  }

  out_slot_offsets[num_parents * das::NUM_PIECES] = totalOut;
  return totalOut;
}

inline int expandBoardsAll7Rt18Impl(int num_parents, const uint16_t *in_rows,
                                    const int32_t *in_lines, const int32_t *in_level,
                                    const uint8_t *in_das, int max_lines, int start_level,
                                    int fixed_level, int base_lines, bool lineCap,
                                    int max_cands_out, int max_plans_out, int max_edges_out,
                                    int32_t *out_cand_offsets, uint16_t *out_rows,
                                    uint8_t *out_piece, int32_t *out_lines, int32_t *out_level,
                                    float *out_reward, uint8_t *out_terminal, uint8_t *out_hit_cap,
                                    uint8_t *out_das, uint8_t *out_dead_mask,
                                    int32_t *out_plan_offsets, int32_t *out_edge_offsets,
                                    uint16_t *out_edge_cands, int32_t *out_totals) noexcept {
  const bool fixedMode = (fixed_level != 0);
  thread_local das::DasRtSearchResult rtRes;
  thread_local das::RtSearchScratch rtScratch;
  thread_local std::array<int16_t, das::DAS_MAX_LOCK_MOVES * (das::DAS_MAX_CHARGE + 1)>
      cellDasToCand{};

  int totalCands = 0;
  int totalPlans = 0;
  int totalEdges = 0;
  const int stride = das::DAS_MAX_CHARGE + 1;

  for (int pIdx = 0; pIdx < num_parents; ++pIdx) {
    const int32_t curLines = in_lines[pIdx];
    const int32_t curLevel = in_level[pIdx];
    const int startDas = static_cast<int>(in_das[pIdx]);
    if (curLines < 0 || (lineCap && curLines >= max_lines) || curLevel < 0
        || startDas > das::DAS_MAX_CHARGE) {
      return -1;
    }
    const uint16_t *parentRows = in_rows + static_cast<size_t>(pIdx) * das::BOARD_ROWS;
    const das::Board20 b = das::Board20::fromRows(parentRows);
    const int grav = das::getGravity20(curLevel);
    const auto &rtTables = getDasQtRt18Tables(grav);

    for (int nextP = 0; nextP < das::NUM_PIECES; ++nextP) {
      const int slot = pIdx * das::NUM_PIECES + nextP;
      out_cand_offsets[slot] = totalCands;
      out_plan_offsets[slot] = totalPlans;

      rtTables.searchRt(b, nextP, startDas, rtRes, &rtScratch);
      if (rtRes.numUniqueCells <= 0) {
        continue;
      }
      const int slotBaseCand = totalCands;
      std::memset(cellDasToCand.data(), 0xFF,
                  static_cast<size_t>(rtRes.numUniqueCells * stride) * sizeof(int16_t));

      auto internEdge = [&](const das::AdjEdge &e) noexcept -> int {
        const int key = static_cast<int>(e.cellIdx) * stride + static_cast<int>(e.dasAfter);
        int16_t &cSlot = cellDasToCand[static_cast<size_t>(key)];
        if (cSlot >= 0) {
          return static_cast<int>(cSlot);
        }
        if (totalCands >= max_cands_out) {
          return -2;
        }
        const int localIdx = totalCands - slotBaseCand;
        if (localIdx >= std::numeric_limits<int16_t>::max()) {
          return -1;
        }
        const das::CompactPlacement &cp = rtRes.uniqueCells[e.cellIdx];
        uint16_t childRows[das::BOARD_ROWS];
        const uint8_t lc = das::applyPlacement20(b, nextP, static_cast<int>(cp.rot),
                                                 static_cast<int>(cp.x), static_cast<int>(cp.y),
                                                 childRows);
        const int32_t childLines = curLines + static_cast<int32_t>(lc);
        const int32_t childLevel =
            fixedMode ? start_level
                      : das::getLevelAfterLineClears20(curLevel, base_lines + curLines,
                                                       static_cast<int>(lc));
        const float reward = static_cast<float>(das::nesRawScore(static_cast<int>(lc), childLevel));
        const uint8_t hitCap = (lineCap && childLines >= max_lines) ? 1U : 0U;
        uint8_t dmask = 0U;
        uint8_t term = 0U;
        if (hitCap != 0U) {
          term = 1U;
        } else if (((childRows[0] | childRows[1]) & 0x078U) != 0U) {
          const int nextGrav = das::getGravity20(childLevel);
          const das::Board20 afterBoard = das::Board20::fromRows(childRows);
          for (int np2 = 0; np2 < das::NUM_PIECES; ++np2) {
            if (!hasAnyLegalMoveDasQt(afterBoard, np2, nextGrav, static_cast<int>(e.dasAfter))) {
              dmask |= static_cast<uint8_t>(1U << np2);
            }
          }
          term = (dmask == 0x7FU) ? 1U : 0U;
        }
        std::memcpy(out_rows + static_cast<size_t>(totalCands) * das::BOARD_ROWS, childRows,
                    das::BOARD_ROWS * sizeof(uint16_t));
        out_piece[totalCands] = static_cast<uint8_t>(nextP);
        out_lines[totalCands] = childLines;
        out_level[totalCands] = childLevel;
        out_reward[totalCands] = reward;
        out_terminal[totalCands] = term;
        out_hit_cap[totalCands] = hitCap;
        out_das[totalCands] = e.dasAfter;
        out_dead_mask[totalCands] = dmask;
        ++totalCands;
        cSlot = static_cast<int16_t>(localIdx);
        return localIdx;
      };

      for (int i = 0; i < rtRes.numEarlyMoves; ++i) {
        if (totalPlans >= max_plans_out || totalEdges >= max_edges_out) {
          return -2;
        }
        const int localC = internEdge(rtRes.earlyMoves[i]);
        if (localC < 0) {
          return localC;
        }
        out_edge_offsets[totalPlans] = totalEdges;
        out_edge_cands[totalEdges++] = static_cast<uint16_t>(localC);
        ++totalPlans;
      }
      for (int a = 0; a < rtRes.numAdjStates; ++a) {
        const uint16_t beg = rtRes.adjMoveOffset[a];
        const uint16_t end = rtRes.adjMoveOffset[a + 1];
        if (end <= beg) {
          continue;
        }
        const int nEdgesA = static_cast<int>(end - beg);
        if (totalPlans >= max_plans_out || nEdgesA > max_edges_out - totalEdges) {
          return -2;
        }
        out_edge_offsets[totalPlans] = totalEdges;
        for (uint16_t j = beg; j < end; ++j) {
          const int localC = internEdge(rtRes.adjEdges[j]);
          if (localC < 0) {
            return localC;
          }
          out_edge_cands[totalEdges++] = static_cast<uint16_t>(localC);
        }
        ++totalPlans;
      }
    }
  }

  out_cand_offsets[num_parents * das::NUM_PIECES] = totalCands;
  out_plan_offsets[num_parents * das::NUM_PIECES] = totalPlans;
  out_edge_offsets[totalPlans] = totalEdges;
  out_totals[0] = totalPlans;
  out_totals[1] = totalEdges;
  return totalCands;
}

inline int reduceRt18SlotsImpl(int num_slots, const uint8_t *slot_piece, float score_unit,
                               float clip_max, int total_cands, const int32_t *cand_offsets,
                               const float *cand_reward, const uint8_t *cand_terminal,
                               const uint8_t *cand_hit_cap, const uint8_t *cand_dead_mask,
                               const float *in_v_all7, int total_plans,
                               const int32_t *plan_offsets, int total_edges,
                               const int32_t *edge_offsets, const uint16_t *edge_cands,
                               float *out_slot_v) noexcept {
  if (num_slots < 0 || total_cands < 0 || total_plans < 0 || total_edges < 0
      || !std::isfinite(score_unit) || score_unit <= 0.0F || !std::isfinite(clip_max)
      || clip_max < 0.0F) {
    return -1;
  }
  if (num_slots == 0) {
    return 0;
  }
  if (slot_piece == nullptr || cand_offsets == nullptr || plan_offsets == nullptr
      || edge_offsets == nullptr || out_slot_v == nullptr) {
    return -1;
  }
  if (cand_offsets[0] != 0 || cand_offsets[num_slots] != total_cands || plan_offsets[0] != 0
      || plan_offsets[num_slots] != total_plans || edge_offsets[0] != 0
      || edge_offsets[total_plans] != total_edges) {
    return -1;
  }
  if (total_cands > 0
      && (cand_reward == nullptr || cand_terminal == nullptr || cand_hit_cap == nullptr
          || cand_dead_mask == nullptr || in_v_all7 == nullptr)) {
    return -1;
  }
  if (total_edges > 0 && edge_cands == nullptr) {
    return -1;
  }
  for (int s = 0; s < num_slots; ++s) {
    if (slot_piece[s] >= das::NUM_PIECES || cand_offsets[s] > cand_offsets[s + 1]
        || plan_offsets[s] > plan_offsets[s + 1]) {
      return -1;
    }
  }
  for (int p = 0; p < total_plans; ++p) {
    if (edge_offsets[p] >= edge_offsets[p + 1]) {
      return -1;
    }
  }
  const size_t totalV = static_cast<size_t>(total_cands) * das::NUM_PIECES;
  for (int i = 0; i < total_cands; ++i) {
    if (!std::isfinite(cand_reward[i])) {
      return -1;
    }
  }
  for (size_t i = 0; i < totalV; ++i) {
    if (!std::isfinite(in_v_all7[i])) {
      return -1;
    }
  }

  const float invUnit = 1.0F / score_unit;
  constexpr float kInvDenom = 1.0F / static_cast<float>(das::NES_TRANSITION_DENOM);
  thread_local std::vector<float> qCand;

  for (int s = 0; s < num_slots; ++s) {
    const int pBeg = plan_offsets[s];
    const int pEnd = plan_offsets[s + 1];
    if (pBeg == pEnd) {
      out_slot_v[s] = 0.0F;
      continue;
    }
    const int cBeg = cand_offsets[s];
    const int cEnd = cand_offsets[s + 1];
    const int nCands = cEnd - cBeg;
    if (nCands <= 0) {
      return -1;
    }
    qCand.resize(static_cast<size_t>(nCands) * das::NUM_PIECES);
    for (int c = 0; c < nCands; ++c) {
      const int gIdx = cBeg + c;
      const float rTeq = cand_reward[gIdx] * invUnit;
      const uint8_t hitCap = cand_hit_cap[gIdx];
      const uint8_t term = cand_terminal[gIdx];
      const uint8_t dmask = cand_dead_mask[gIdx];
      const float *vRow = in_v_all7 + static_cast<size_t>(gIdx) * das::NUM_PIECES;
      for (int np = 0; np < das::NUM_PIECES; ++np) {
        float vCont = 0.0F;
        if (hitCap != 0U) {
          vCont = std::max(0.0F, vRow[np]);
        } else if (term == 0U && ((dmask & static_cast<uint8_t>(1U << np)) == 0U)) {
          vCont = std::max(0.0F, vRow[np]);
        }
        qCand[static_cast<size_t>(c) * das::NUM_PIECES + static_cast<size_t>(np)] = rTeq + vCont;
      }
    }

    const auto &transRow = das::NES_TRANSITION_NUM[slot_piece[s]];
    float bestPlanQ = -std::numeric_limits<float>::infinity();
    for (int p = pBeg; p < pEnd; ++p) {
      const int eBeg = edge_offsets[p];
      const int eEnd = edge_offsets[p + 1];
      const uint16_t c0 = edge_cands[eBeg];
      if (static_cast<int>(c0) >= nCands) {
        return -1;
      }
      float bestQ[das::NUM_PIECES];
      const float *q0 = qCand.data() + static_cast<size_t>(c0) * das::NUM_PIECES;
      for (int np = 0; np < das::NUM_PIECES; ++np) {
        bestQ[np] = q0[np];
      }
      for (int e = eBeg + 1; e < eEnd; ++e) {
        const uint16_t cidx = edge_cands[e];
        if (static_cast<int>(cidx) >= nCands) {
          return -1;
        }
        const float *qj = qCand.data() + static_cast<size_t>(cidx) * das::NUM_PIECES;
        for (int np = 0; np < das::NUM_PIECES; ++np) {
          if (qj[np] > bestQ[np]) {
            bestQ[np] = qj[np];
          }
        }
      }
      float qPlan = 0.0F;
      for (int np = 0; np < das::NUM_PIECES; ++np) {
        qPlan += (static_cast<float>(transRow[np]) * kInvDenom) * bestQ[np];
      }
      if (qPlan > bestPlanQ) {
        bestPlanQ = qPlan;
      }
    }
    if (bestPlanQ < 0.0F) {
      bestPlanQ = 0.0F;
    }
    if (clip_max > 0.0F && bestPlanQ > clip_max) {
      bestPlanQ = clip_max;
    }
    out_slot_v[s] = bestPlanQ;
  }
  return 0;
}

inline int dedupBoardsImpl(int n, const uint16_t *rows, const int32_t *lines, const int32_t *level,
                           const uint8_t *das_opt, int32_t *out_unique_idx,
                           int32_t *out_inverse_map) {
  static_assert(sizeof(size_t) >= 8U, "dedupBoardsImpl requires 64-bit size_t");
  static_assert(das::BOARD_ROWS * sizeof(uint16_t) == 5U * sizeof(uint64_t),
                "hashOne assumes 20 uint16_t rows == 5 uint64_t words");
  size_t cap = 16U;
  const size_t need = static_cast<size_t>(n) * 2U;
  while (cap < need) {
    cap <<= 1U;
  }
  const size_t mask = cap - 1U;
  thread_local std::vector<int32_t> table;
  table.assign(cap, -1);
  int numUnique = 0;

  auto mix64 = [](uint64_t x) noexcept -> uint64_t {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
  };

  auto hashOne = [&](int i) noexcept -> uint64_t {
    const uint16_t *r = rows + static_cast<size_t>(i) * das::BOARD_ROWS;
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(lines[i])) << 32U)
                 ^ static_cast<uint64_t>(static_cast<uint32_t>(level[i]));
    h = mix64(h);
    if (das_opt != nullptr) {
      h = mix64(h ^ static_cast<uint64_t>(das_opt[i]));
    }
    for (int w = 0; w < 5; ++w) {
      uint64_t word = 0ULL;
      std::memcpy(&word, r + w * 4, sizeof(uint64_t));
      h = mix64(h ^ word);
    }
    return h;
  };

  for (int i = 0; i < n; ++i) {
    const uint16_t *ri = rows + static_cast<size_t>(i) * das::BOARD_ROWS;
    const int32_t li = lines[i];
    const int32_t lvi = level[i];
    const uint8_t di = (das_opt != nullptr) ? das_opt[i] : 0U;
    size_t slot = static_cast<size_t>(hashOne(i)) & mask;
    while (true) {
      const int32_t u = table[slot];
      if (u < 0) {
        const int32_t newU = numUnique++;
        table[slot] = newU;
        out_unique_idx[newU] = i;
        out_inverse_map[i] = newU;
        break;
      }
      const int32_t refIdx = out_unique_idx[u];
      if (lines[refIdx] == li && level[refIdx] == lvi
          && (das_opt == nullptr || das_opt[refIdx] == di)
          && std::memcmp(rows + static_cast<size_t>(refIdx) * das::BOARD_ROWS, ri,
                         das::BOARD_ROWS * sizeof(uint16_t))
                 == 0) {
        out_inverse_map[i] = u;
        break;
      }
      slot = (slot + 1U) & mask;
    }
  }
  return numUnique;
}

inline int setStartPoolImpl(void *handle, float pool_frac, int pool_size,
                            const uint16_t *pool_rows, const int32_t *pool_lines,
                            const uint8_t *pool_prev_piece, const uint8_t *pool_das_opt) noexcept {
  if (handle == nullptr || !std::isfinite(pool_frac) || pool_frac < 0.0F || pool_frac > 1.0F
      || pool_size < 0) {
    return -1;
  }
  try {
    auto *env = static_cast<SelfPlayEnv *>(handle);
    if (pool_frac == 0.0F) {
      if (pool_size != 0 || pool_rows != nullptr || pool_lines != nullptr
          || pool_prev_piece != nullptr || pool_das_opt != nullptr) {
        return -1;
      }
      env->poolFrac = 0.0F;
      std::vector<StartPoolEntry>().swap(env->startPool);
      return 0;
    }
    if (env->seedFrac > 0.0F || pool_size <= 0 || pool_rows == nullptr || pool_lines == nullptr
        || pool_prev_piece == nullptr) {
      return -1;
    }
    if (pool_das_opt != nullptr && !isDasQtMode(env->inputMode)) {
      return -1;
    }
    std::vector<StartPoolEntry> nextPool(static_cast<size_t>(pool_size));
    for (int i = 0; i < pool_size; ++i) {
      const uint16_t *r = pool_rows + static_cast<size_t>(i) * das::BOARD_ROWS;
      const int32_t ln = pool_lines[i];
      const uint8_t pp = pool_prev_piece[i];
      const uint8_t d = (pool_das_opt != nullptr) ? pool_das_opt[i] : 0xFFU;
      if (ln < 0 || (env->useLineCap ? (ln >= env->maxLines) : (ln != 0))
          || (pp >= das::NUM_PIECES && pp != 0xFFU)
          || (pool_das_opt != nullptr && static_cast<int>(d) > das::DAS_MAX_CHARGE)
          || !isValidBoardRows(r)) {
        return -1;
      }
      auto &e = nextPool[static_cast<size_t>(i)];
      std::memcpy(e.rows, r, das::BOARD_ROWS * sizeof(uint16_t));
      e.lines = ln;
      e.prevPiece = pp;
      e.das = d;
    }
    env->startPool = std::move(nextPool);
    env->poolFrac = pool_frac;
    return 0;
  } catch (...) {
    return -1;
  }
}

inline int resetFromBoardsImpl(void *handle, int num_games, uint64_t seed, const uint16_t *in_rows,
                               const int32_t *in_lines, const int32_t *in_level,
                               const uint8_t *in_prev_piece, const uint8_t *in_das_opt,
                               EpisodeSummary *out_immediate_summaries) noexcept {
  if (handle == nullptr || in_rows == nullptr || in_lines == nullptr || in_level == nullptr
      || in_prev_piece == nullptr || out_immediate_summaries == nullptr) {
    return -1;
  }
  try {
    auto *env = static_cast<SelfPlayEnv *>(handle);
    if (num_games != env->numGames) {
      return -1;
    }
    if (in_das_opt != nullptr && !isDasQtMode(env->inputMode)) {
      return -1;
    }
    // Validate all inputs before mutating env state.
    for (int g = 0; g < num_games; ++g) {
      const uint16_t *r = in_rows + static_cast<size_t>(g) * das::BOARD_ROWS;
      const int32_t ln = in_lines[g];
      const int32_t lv = in_level[g];
      const uint8_t pp = in_prev_piece[g];
      if (ln < 0 || (env->useLineCap && ln >= env->maxLines)
          || lv != levelForLines(env->startLevel, env->fixedLevelMode, env->baseLines, ln)
          || (pp >= das::NUM_PIECES && pp != 0xFFU)
          || (in_das_opt != nullptr && static_cast<int>(in_das_opt[g]) > das::DAS_MAX_CHARGE)
          || !isValidBoardRows(r)) {
        return -1;
      }
    }

    env->lastExpandedTotal = 0;
    std::fill(env->lastExpandedOffsets.begin(), env->lastExpandedOffsets.end(), 0);
    int numImmediateDone = 0;
    for (int g = 0; g < num_games; ++g) {
      env->seedGameRngs(g, seed);
      auto &gs = env->games[static_cast<size_t>(g)];
      gs.done = false;
      gs.toppedOut = false;
      gs.hitLineCap = false;
      gs.score = 0;
      gs.pieces = 0;
      gs.singles = 0;
      gs.doubles = 0;
      gs.triples = 0;
      gs.tetrises = 0;
      gs.qtMoves = 0;
      gs.lowDasMoves = 0;
      gs.wallChargeMoves = 0;
      gs.incomingDasSum = 0;
      gs.dasCharge =
          (in_das_opt != nullptr) ? static_cast<int>(in_das_opt[g]) : env->initDasCharge;
      std::memset(gs.tetrisWellCol, 0, sizeof(gs.tetrisWellCol));
      std::memset(gs.cleanWellCol, 0, sizeof(gs.cleanWellCol));
      gs.cands.clear();
      gs.clearRtPlans();

      gs.board = das::Board20::fromRows(in_rows + static_cast<size_t>(g) * das::BOARD_ROWS);
      gs.lines = in_lines[g];
      gs.startLines = in_lines[g];
      gs.level = in_level[g];
      gs.wasSeeded = true;
      gs.curPiece = (in_prev_piece[g] == 0xFFU)
                        ? gs.rng.sampleOpeningPiece(das::RngMode::Nes)
                        : gs.rng.sampleNextPiece(das::RngMode::Nes, static_cast<int>(in_prev_piece[g]));
      if (!hasAnyLegalMoveForMode(gs.board, gs.curPiece, das::getGravity20(gs.level), gs.dasCharge,
                                  env->inputMode)) {
        gs.done = true;
        gs.toppedOut = true;
        EpisodeSummary &sum = out_immediate_summaries[numImmediateDone++];
        sum.gameIdx = g;
        sum.score = 0;
        sum.lines = gs.lines;
        sum.pieces = 0;
        sum.singles = 0;
        sum.doubles = 0;
        sum.triples = 0;
        sum.tetrises = 0;
        sum.startLines = gs.startLines;
        sum.toppedOut = 1U;
        sum.hitLineCap = 0U;
        sum.wasSeeded = 1U;
        sum.nextPiece = static_cast<uint8_t>(gs.curPiece);
        std::memset(sum.tetrisWellCol, 0, sizeof(sum.tetrisWellCol));
        std::memset(sum.cleanWellCol, 0, sizeof(sum.cleanWellCol));
      }
    }
    return numImmediateDone;
  } catch (...) {
    return -1;
  }
}

// Reduces ply-2 candidate Q values into exact NES expectimax 2-ply values for each ply-1 pair:
//   v7(pair, q) = max(0.0, max_{j in slot(q)} q2[j])   (0.0 when slot(q) is empty)
//   Q2(pair)    = pair_r1_teq + sum_{q=0..6} P_NES(q | prevPiece) * v7(pair, q).
static inline int reduce2PlyImpl(int num_pairs, const uint8_t *pair_prev_piece,
                                 const float *pair_r1_teq, const int32_t *slot_offsets,
                                 int num_cands2, const float *q2_vals, float *out_q2_expectimax,
                                 float *out_v7_opt) noexcept {
  if (num_pairs < 0 || num_pairs > (std::numeric_limits<int>::max() / das::NUM_PIECES)
      || num_cands2 < 0 || slot_offsets == nullptr) {
    return -1;
  }
  if (num_pairs == 0) {
    return 0;
  }
  if (pair_prev_piece == nullptr || pair_r1_teq == nullptr || out_q2_expectimax == nullptr
      || (num_cands2 > 0 && q2_vals == nullptr)) {
    return -1;
  }
  try {
    constexpr double kInvDenom = 1.0 / static_cast<double>(das::NES_TRANSITION_DENOM);
    for (int pIdx = 0; pIdx < num_pairs; ++pIdx) {
      const int prevP = static_cast<int>(pair_prev_piece[pIdx]);
      if (prevP < 0 || prevP >= das::NUM_PIECES) {
        return -1;
      }
      const float r1 = pair_r1_teq[pIdx];
      if (!std::isfinite(r1)) {
        return -1;
      }
      double expV = 0.0;
      for (int q = 0; q < das::NUM_PIECES; ++q) {
        const int s = slot_offsets[pIdx * das::NUM_PIECES + q];
        const int e = slot_offsets[pIdx * das::NUM_PIECES + q + 1];
        if (s < 0 || e < s || e > num_cands2) {
          return -1;
        }
        double bestQ = 0.0;
        if (e > s) {
          bool any = false;
          for (int j = s; j < e; ++j) {
            const float v = q2_vals[j];
            if (!std::isfinite(v)) {
              return -1;
            }
            const double dv = static_cast<double>(v);
            if (!any || dv > bestQ) {
              bestQ = dv;
              any = true;
            }
          }
          if (bestQ < 0.0) {
            bestQ = 0.0;
          }
        }
        if (out_v7_opt != nullptr) {
          out_v7_opt[static_cast<size_t>(pIdx) * das::NUM_PIECES + q] = static_cast<float>(bestQ);
        }
        const double prob = static_cast<double>(das::NES_TRANSITION_NUM[prevP][q]) * kInvDenom;
        expV += prob * bestQ;
      }
      out_q2_expectimax[pIdx] = r1 + static_cast<float>(expV);
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

} // namespace tr_pilot

extern "C" {

void *tr_env_create_v3(int num_games, int max_lines, int max_pieces, int start_level,
                       int fixed_level_mode, int base_lines, float seed_frac, int seed_max_h,
                       int target_well, float off_target_tet_mult, int input_speed_code,
                       int use_line_cap, uint64_t seed) noexcept {
  tr_pilot::PilotInputMode mode = tr_pilot::PilotInputMode::Hz10;
  if (!tr_pilot::parsePilotInputMode(input_speed_code, mode)
      || (use_line_cap != 0 && use_line_cap != 1)) {
    return nullptr;
  }
  const bool lineCap = (use_line_cap != 0);
  if (lineCap ? (max_lines <= 0) : (max_lines != 0)) {
    return nullptr;
  }
  if (!lineCap && base_lines != 0) {
    return nullptr;
  }
  const int maxAllowedH = (start_level >= 19) ? 6 : 10;
  if (num_games <= 0 || max_pieces <= 0 || !tr_pilot::isSupportedStartLevel(start_level)
      || !tr_pilot::isValidBaseLines(start_level, fixed_level_mode != 0, base_lines)
      || !std::isfinite(seed_frac) || seed_frac < 0.0F || seed_frac > 1.0F || seed_max_h < 2
      || seed_max_h > maxAllowedH || target_well < -1 || target_well >= das::BOARD_WIDTH
      || !std::isfinite(off_target_tet_mult) || off_target_tet_mult < 0.0F
      || off_target_tet_mult > 1.0F) {
    return nullptr;
  }
  try {
    return new tr_pilot::SelfPlayEnv(num_games, max_lines, lineCap, max_pieces, start_level,
                                     fixed_level_mode != 0, base_lines, seed_frac, seed_max_h,
                                     target_well, off_target_tet_mult, mode, seed);
  } catch (...) {
    return nullptr;
  }
}

void *tr_env_create_v2(int num_games, int max_lines, int max_pieces, int start_level,
                       int fixed_level_mode, int base_lines, float seed_frac, int seed_max_h,
                       int target_well, float off_target_tet_mult, uint64_t seed) noexcept {
  return tr_env_create_v3(num_games, max_lines, max_pieces, start_level, fixed_level_mode,
                          base_lines, seed_frac, seed_max_h, target_well, off_target_tet_mult,
                          static_cast<int>(das::InputSpeed::Hz10), 1, seed);
}

void *tr_env_create_ex2(int num_games, int max_lines, int max_pieces, int start_level,
                        int fixed_level_mode, float seed_frac, int seed_max_h, int target_well,
                        float off_target_tet_mult, int input_speed_code, int use_line_cap,
                        uint64_t seed) noexcept {
  return tr_env_create_v3(num_games, max_lines, max_pieces, start_level, fixed_level_mode, 0,
                          seed_frac, seed_max_h, target_well, off_target_tet_mult, input_speed_code,
                          use_line_cap, seed);
}

void *tr_env_create_ex(int num_games, int max_lines, int max_pieces, int start_level,
                       int fixed_level_mode, float seed_frac, int seed_max_h, int target_well,
                       float off_target_tet_mult, uint64_t seed) noexcept {
  return tr_env_create_v3(num_games, max_lines, max_pieces, start_level, fixed_level_mode, 0,
                          seed_frac, seed_max_h, target_well, off_target_tet_mult,
                          static_cast<int>(das::InputSpeed::Hz10), 1, seed);
}

void *tr_env_create(int num_games, int max_lines, int max_pieces, float seed_frac,
                    uint64_t seed) noexcept {
  return tr_env_create_v3(num_games, max_lines, max_pieces, 18, 0, 0, seed_frac, 7, -1, 1.0F,
                          static_cast<int>(das::InputSpeed::Hz10), 1, seed);
}

void tr_env_destroy(void *handle) noexcept {
  delete static_cast<tr_pilot::SelfPlayEnv *>(handle);
}

int tr_env_set_seed_frac(void *handle, float seed_frac) noexcept {
  if (handle == nullptr || !std::isfinite(seed_frac) || seed_frac < 0.0F || seed_frac > 1.0F) {
    return -1;
  }
  auto *env = static_cast<tr_pilot::SelfPlayEnv *>(handle);
  if (seed_frac > 0.0F && env->poolFrac > 0.0F) {
    return -1; // Mutually exclusive with start-pool seeding
  }
  env->seedFrac = seed_frac;
  return 0;
}

int tr_env_set_scaffold(void *handle, float seed_frac, int target_well,
                        float off_target_tet_mult) noexcept {
  if (handle == nullptr || !std::isfinite(seed_frac) || seed_frac < 0.0F || seed_frac > 1.0F
      || target_well < -1 || target_well >= das::BOARD_WIDTH
      || !std::isfinite(off_target_tet_mult) || off_target_tet_mult < 0.0F
      || off_target_tet_mult > 1.0F) {
    return -1;
  }
  auto *env = static_cast<tr_pilot::SelfPlayEnv *>(handle);
  if ((seed_frac > 0.0F && env->poolFrac > 0.0F) || (target_well >= 0 && env->seedWellMin >= 0)) {
    return -1;
  }
  env->seedFrac = seed_frac;
  env->targetWell = target_well;
  env->offTargetTetMult = off_target_tet_mult;
  return 0;
}

int tr_env_set_start_pool(void *handle, float pool_frac, int pool_size, const uint16_t *pool_rows,
                          const int32_t *pool_lines, const uint8_t *pool_prev_piece) noexcept {
  return tr_pilot::setStartPoolImpl(handle, pool_frac, pool_size, pool_rows, pool_lines,
                                    pool_prev_piece, nullptr);
}

int tr_env_set_start_pool_das(void *handle, float pool_frac, int pool_size,
                              const uint16_t *pool_rows, const int32_t *pool_lines,
                              const uint8_t *pool_prev_piece, const uint8_t *pool_das) noexcept {
  if (pool_frac > 0.0F && pool_das == nullptr) {
    return -1;
  }
  return tr_pilot::setStartPoolImpl(handle, pool_frac, pool_size, pool_rows, pool_lines,
                                    pool_prev_piece, pool_das);
}

int tr_env_reset_from_boards(void *handle, int num_games, uint64_t seed, const uint16_t *in_rows,
                             const int32_t *in_lines, const int32_t *in_level,
                             const uint8_t *in_prev_piece,
                             tr_pilot::EpisodeSummary *out_immediate_summaries) noexcept {
  return tr_pilot::resetFromBoardsImpl(handle, num_games, seed, in_rows, in_lines, in_level,
                                       in_prev_piece, nullptr, out_immediate_summaries);
}

int tr_env_reset_from_boards_das(void *handle, int num_games, uint64_t seed,
                                 const uint16_t *in_rows, const int32_t *in_lines,
                                 const int32_t *in_level, const uint8_t *in_prev_piece,
                                 const uint8_t *in_das,
                                 tr_pilot::EpisodeSummary *out_immediate_summaries) noexcept {
  if (in_das == nullptr) {
    return -1;
  }
  return tr_pilot::resetFromBoardsImpl(handle, num_games, seed, in_rows, in_lines, in_level,
                                       in_prev_piece, in_das, out_immediate_summaries);
}

int tr_env_set_seed_well_range(void *handle, int min_col, int max_col) noexcept {
  if (handle == nullptr) {
    return -1;
  }
  auto *env = static_cast<tr_pilot::SelfPlayEnv *>(handle);
  if (min_col == -1 && max_col == -1) {
    env->seedWellMin = -1;
    env->seedWellMax = -1;
    return 0;
  }
  if (min_col < 0 || max_col < min_col || max_col >= das::BOARD_WIDTH || env->targetWell >= 0) {
    return -1;
  }
  env->seedWellMin = min_col;
  env->seedWellMax = max_col;
  return 0;
}

// Sets starting DAS charge [0..16] applied on subsequent resets (ignored in periodic modes).
int tr_env_set_init_das(void *handle, int init_das) noexcept {
  if (handle == nullptr || init_das < 0 || init_das > das::DAS_MAX_CHARGE) {
    return -1;
  }
  auto *env = static_cast<tr_pilot::SelfPlayEnv *>(handle);
  env->initDasCharge = init_das;
  return 0;
}

// Writes each game's current pre-move dasCharge in [0..16] (emits 0 for done games).
int tr_env_get_das_charge(void *handle, int num_games, uint8_t *out_das) noexcept {
  if (handle == nullptr || out_das == nullptr) {
    return -1;
  }
  try {
    const auto *env = static_cast<const tr_pilot::SelfPlayEnv *>(handle);
    if (num_games != env->numGames) {
      return -1;
    }
    for (int g = 0; g < num_games; ++g) {
      const auto &gs = env->games[static_cast<size_t>(g)];
      out_das[g] =
          gs.done ? 0U : static_cast<uint8_t>(std::clamp(gs.dasCharge, 0, das::DAS_MAX_CHARGE));
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

int tr_env_reset_all(void *handle, uint64_t seed, int force_vanilla) noexcept {
  if (handle == nullptr) {
    return -1;
  }
  try {
    auto *env = static_cast<tr_pilot::SelfPlayEnv *>(handle);
    env->resetAll(seed, force_vanilla != 0);
    return 0;
  } catch (...) {
    return -1;
  }
}

// Expands legal NNB placements for all active (not-done) games under env->inputMode.
// out_reward emits training reward (equal to raw NES points unless target_well >= 0 and
// off_target_tet_mult < 1.0 is active on a Tetris in a non-target column).
int tr_env_expand(void *handle, int max_cands, int32_t *out_offsets, uint16_t *out_rows,
                  uint8_t *out_piece, int32_t *out_lines, int32_t *out_level, float *out_reward,
                  uint8_t *out_terminal, uint8_t *out_hit_line_cap) noexcept {
  if (handle == nullptr || max_cands < 0 || out_offsets == nullptr || out_rows == nullptr
      || out_piece == nullptr || out_lines == nullptr || out_level == nullptr
      || out_reward == nullptr || out_terminal == nullptr || out_hit_line_cap == nullptr) {
    return -1;
  }
  try {
    auto *env = static_cast<tr_pilot::SelfPlayEnv *>(handle);
    if (tr_pilot::isDasQtMode(env->inputMode)) {
      return -1; // DAS+QT environments must use tr_env_expand_das to receive exact out_das.
    }
    return tr_pilot::envExpandImpl(env, max_cands, out_offsets, out_rows, out_piece, out_lines,
                                   out_level, out_reward, out_terminal, out_hit_line_cap, nullptr,
                                   nullptr);
  } catch (...) {
    return -1;
  }
}

// DAS-aware expansion emitting exact ending DAS charge (out_das, required) and optional
// move provenance flags (out_flags, nullable).
int tr_env_expand_das(void *handle, int max_cands, int32_t *out_offsets, uint16_t *out_rows,
                      uint8_t *out_piece, int32_t *out_lines, int32_t *out_level, float *out_reward,
                      uint8_t *out_terminal, uint8_t *out_hit_line_cap, uint8_t *out_das,
                      uint8_t *out_flags) noexcept {
  if (handle == nullptr || max_cands < 0 || out_offsets == nullptr || out_rows == nullptr
      || out_piece == nullptr || out_lines == nullptr || out_level == nullptr
      || out_reward == nullptr || out_terminal == nullptr || out_hit_line_cap == nullptr
      || out_das == nullptr) {
    return -1;
  }
  try {
    auto *env = static_cast<tr_pilot::SelfPlayEnv *>(handle);
    return tr_pilot::envExpandImpl(env, max_cands, out_offsets, out_rows, out_piece, out_lines,
                                   out_level, out_reward, out_terminal, out_hit_line_cap, out_das,
                                   out_flags);
  } catch (...) {
    return -1;
  }
}

// Fast C++ top-K Q-spread Boltzmann move selection using each game's independent policyRng.
int tr_env_select_boltzmann(void *handle, int num_games, int num_cands, const int32_t *offsets,
                            const float *q_vals, const float *temp_mults, float min_tau,
                            float max_tau, int top_k, int32_t *out_chosen,
                            float *out_regret) noexcept {
  if (handle == nullptr || num_cands < 0 || offsets == nullptr || q_vals == nullptr
      || temp_mults == nullptr || out_chosen == nullptr || out_regret == nullptr
      || !std::isfinite(min_tau) || !std::isfinite(max_tau) || min_tau <= 0.0F
      || max_tau < min_tau || top_k < 2) {
    return -1;
  }
  try {
    auto *env = static_cast<tr_pilot::SelfPlayEnv *>(handle);
    if (num_games != env->numGames) {
      return -1;
    }

    std::array<float, tr_pilot::MAX_RT_PLANS_PER_GAME> safeQ{};
    std::array<float, tr_pilot::MAX_RT_PLANS_PER_GAME> sortedQ{};
    std::array<double, tr_pilot::MAX_RT_PLANS_PER_GAME> weights{};

    for (int g = 0; g < num_games; ++g) {
      const int s = offsets[g];
      const int e = offsets[g + 1];
      if (s < 0 || e < s || e > num_cands) {
        return -1;
      }
      const int cnt = e - s;
      if (cnt == 0) {
        out_chosen[g] = 0;
        out_regret[g] = 0.0F;
        continue;
      }
      if (cnt > tr_pilot::MAX_RT_PLANS_PER_GAME) {
        return -1;
      }

      int bestIdx = 0;
      float qMax = -std::numeric_limits<float>::infinity();
      int validCnt = 0;
      for (int i = 0; i < cnt; ++i) {
        const float raw = q_vals[s + i];
        const float v = std::isfinite(raw) ? raw : -1.0e9F;
        safeQ[static_cast<size_t>(i)] = v;
        if (v > -1.0e8F) {
          sortedQ[static_cast<size_t>(validCnt++)] = v;
        }
        if (i == 0 || v > qMax) {
          qMax = v;
          bestIdx = i;
        }
      }

      const float tm = temp_mults[g];
      if (cnt == 1 || validCnt <= 1 || !std::isfinite(tm) || tm <= 0.0F) {
        out_chosen[g] = bestIdx;
        out_regret[g] = 0.0F;
        continue;
      }

      const int kIdx = std::min(validCnt, top_k) - 1;
      std::nth_element(sortedQ.begin(), sortedQ.begin() + kIdx, sortedQ.begin() + validCnt,
                       std::greater<float>());
      const float qSpread = std::max(0.0F, qMax - sortedQ[static_cast<size_t>(kIdx)]);
      const double tau = static_cast<double>(std::clamp(tm * qSpread, min_tau, max_tau));

      double sumW = 0.0;
      for (int i = 0; i < cnt; ++i) {
        if (safeQ[static_cast<size_t>(i)] <= -1.0e8F) {
          weights[static_cast<size_t>(i)] = 0.0;
          continue;
        }
        const double diff =
            std::max(-40.0, static_cast<double>(safeQ[static_cast<size_t>(i)] - qMax) / tau);
        const double w = std::exp(diff);
        weights[static_cast<size_t>(i)] = w;
        sumW += w;
      }

      int pick = bestIdx;
      if (std::isfinite(sumW) && sumW > 0.0) {
        const double u = env->games[static_cast<size_t>(g)].policyRng.nextUniform01() * sumW;
        double acc = 0.0;
        for (int i = 0; i < cnt; ++i) {
          if (weights[static_cast<size_t>(i)] <= 0.0) {
            continue;
          }
          acc += weights[static_cast<size_t>(i)];
          if (u < acc) {
            pick = i;
            break;
          }
        }
      }

      out_chosen[g] = pick;
      out_regret[g] = std::max(0.0F, qMax - safeQ[static_cast<size_t>(pick)]);
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

// Applies chosen local candidate index per active game, advances NES RNG, checks termination,
// writes completed EpisodeSummaries (always authentic raw NES score) + optional EpisodeDasStats,
// and optionally auto-resets.
int tr_env_step_ex(void *handle, int num_games, const int32_t *chosen_local_idx, int auto_reset,
                   tr_pilot::EpisodeSummary *out_summaries,
                   tr_pilot::EpisodeDasStats *out_das_stats) noexcept {
  if (handle == nullptr || chosen_local_idx == nullptr || out_summaries == nullptr) {
    return -1;
  }
  try {
    auto *env = static_cast<tr_pilot::SelfPlayEnv *>(handle);
    return tr_pilot::envStepImpl(env, num_games, chosen_local_idx, auto_reset, out_summaries,
                                 out_das_stats);
  } catch (...) {
    return -1;
  }
}

int tr_env_step(void *handle, int num_games, const int32_t *chosen_local_idx, int auto_reset,
                tr_pilot::EpisodeSummary *out_summaries) noexcept {
  return tr_env_step_ex(handle, num_games, chosen_local_idx, auto_reset, out_summaries, nullptr);
}

// Scores all pre-RT plans for a DasQtRt18 environment given per-candidate 7-head continuation
// values in_v_all7[num_cands * 7] (in start-level Teq). Caches best move per (plan, nextPiece).
int tr_env_score_rt_plans_masked(void *handle, int num_cands, const float *in_v_all7,
                                 const uint8_t *in_cand_valid_mask, float score_unit,
                                 int use_train_reward, int max_plans, int32_t *out_plan_offsets,
                                 float *out_plan_q) noexcept {
  if (handle == nullptr || in_v_all7 == nullptr || out_plan_offsets == nullptr
      || out_plan_q == nullptr) {
    return -1;
  }
  try {
    auto *env = static_cast<tr_pilot::SelfPlayEnv *>(handle);
    return tr_pilot::envScoreRtPlansImpl(env, num_cands, in_v_all7, in_cand_valid_mask, score_unit,
                                         use_train_reward, max_plans, out_plan_offsets, out_plan_q);
  } catch (...) {
    return -1;
  }
}

int tr_env_score_rt_plans(void *handle, int num_cands, const float *in_v_all7, float score_unit,
                          int use_train_reward, int max_plans, int32_t *out_plan_offsets,
                          float *out_plan_q) noexcept {
  return tr_env_score_rt_plans_masked(handle, num_cands, in_v_all7, nullptr, score_unit,
                                      use_train_reward, max_plans, out_plan_offsets, out_plan_q);
}

// Steps a DasQtRt18 environment by drawing each game's revealed nextPiece, executing the cached
// optimal frame-18 adjustment for chosen_plan_idx[g], and returning out_chosen_cand_local[g].
int tr_env_step_rt(void *handle, int num_games, const int32_t *chosen_plan_idx, int auto_reset,
                   tr_pilot::EpisodeSummary *out_summaries,
                   tr_pilot::EpisodeDasStats *out_das_stats,
                   int32_t *out_chosen_cand_local) noexcept {
  if (handle == nullptr || chosen_plan_idx == nullptr || out_summaries == nullptr
      || out_chosen_cand_local == nullptr) {
    return -1;
  }
  try {
    auto *env = static_cast<tr_pilot::SelfPlayEnv *>(handle);
    return tr_pilot::envStepRtImpl(env, num_games, chosen_plan_idx, nullptr, auto_reset,
                                   out_summaries, out_das_stats, out_chosen_cand_local);
  } catch (...) {
    return -1;
  }
}

// Steps a DasQtRt18 environment, executing `override_cand_local[g]` directly from `gs.cands` for
// any active game where `override_cand_local[g] >= 0` (used for 3-style organic exploration
// bursts; does not require `rtPlansScored`, while double-step is blocked by `nCands <= 0`).
// `override_cand_local == nullptr` or `-1` falls back to `chosen_plan_idx[g]`; values `< -1` fail.
int tr_env_step_rt_with_overrides(void *handle, int num_games, const int32_t *chosen_plan_idx,
                                  const int32_t *override_cand_local, int auto_reset,
                                  tr_pilot::EpisodeSummary *out_summaries,
                                  tr_pilot::EpisodeDasStats *out_das_stats,
                                  int32_t *out_chosen_cand_local) noexcept {
  if (handle == nullptr || chosen_plan_idx == nullptr || out_summaries == nullptr
      || out_chosen_cand_local == nullptr) {
    return -1;
  }
  try {
    auto *env = static_cast<tr_pilot::SelfPlayEnv *>(handle);
    return tr_pilot::envStepRtImpl(env, num_games, chosen_plan_idx, override_cand_local, auto_reset,
                                   out_summaries, out_das_stats, out_chosen_cand_local);
  } catch (...) {
    return -1;
  }
}

// Writes per-game current board maxHeight (0..20) and numHoles for active games (0 if done).
int tr_env_get_board_stats(void *handle, int num_games, uint8_t *out_max_h,
                           uint8_t *out_num_holes) noexcept {
  if (handle == nullptr || out_max_h == nullptr || out_num_holes == nullptr) {
    return -1;
  }
  try {
    const auto *env = static_cast<const tr_pilot::SelfPlayEnv *>(handle);
    if (num_games != env->numGames) {
      return -1;
    }
    for (int g = 0; g < num_games; ++g) {
      const auto &gs = env->games[static_cast<size_t>(g)];
      if (gs.done) {
        out_max_h[g] = 0U;
        out_num_holes[g] = 0U;
      } else {
        const int maxH = das::BOARD_ROWS - static_cast<int>(gs.board.topNonEmptyRow);
        out_max_h[g] = static_cast<uint8_t>(std::clamp(maxH, 0, das::BOARD_ROWS));
        out_num_holes[g] = gs.board.numHoles;
      }
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

// Writes per-game current active piece (0..6, or 0xFF if game is done).
int tr_env_get_cur_pieces(void *handle, int num_games, uint8_t *out_cur_piece) noexcept {
  if (handle == nullptr || out_cur_piece == nullptr) {
    return -1;
  }
  try {
    const auto *env = static_cast<const tr_pilot::SelfPlayEnv *>(handle);
    if (num_games != env->numGames) {
      return -1;
    }
    for (int g = 0; g < num_games; ++g) {
      const auto &gs = env->games[static_cast<size_t>(g)];
      out_cur_piece[g] = gs.done ? 0xFFU : static_cast<uint8_t>(gs.curPiece);
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

// Writes the 7 cached optimal local candidate indices (one per nextPiece) for `plan_idx[g]`
// on a scored DasQtRt18 environment (or -1 for done games).
int tr_env_get_rt_plan_best_cands(void *handle, int num_games, const int32_t *plan_idx,
                                  int32_t *out_best_cands_7) noexcept {
  if (handle == nullptr || plan_idx == nullptr || out_best_cands_7 == nullptr) {
    return -1;
  }
  try {
    const auto *env = static_cast<const tr_pilot::SelfPlayEnv *>(handle);
    if (!tr_pilot::isDasQtRt18Mode(env->inputMode) || num_games != env->numGames) {
      return -1;
    }
    for (int g = 0; g < num_games; ++g) {
      const auto &gs = env->games[static_cast<size_t>(g)];
      int32_t *dst = out_best_cands_7 + static_cast<size_t>(g) * das::NUM_PIECES;
      if (gs.done) {
        for (int np = 0; np < das::NUM_PIECES; ++np) {
          dst[np] = -1;
        }
        continue;
      }
      const int nPlans =
          (gs.rtPlanOffsets.size() > 1U) ? static_cast<int>(gs.rtPlanOffsets.size() - 1U) : 0;
      const int pid = plan_idx[g];
      if (!gs.rtPlansScored || pid < 0 || pid >= nPlans) {
        return -1;
      }
      const size_t base = static_cast<size_t>(pid) * das::NUM_PIECES;
      for (int np = 0; np < das::NUM_PIECES; ++np) {
        dst[np] = static_cast<int32_t>(gs.rtPlanBestCand[base + static_cast<size_t>(np)]);
      }
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

// Expands all 7 possible next pieces under exact DasQtRt18 physics for a batch of parent boards,
// emitting unique ply-2 candidates and compact CSR plan tables.
// Returns total_cands (>= 0), -2 on output buffer overflow, or -1 on invalid arguments.
int tr_expand_boards_all7_rt18(int num_parents, const uint16_t *in_rows, const int32_t *in_lines,
                               const int32_t *in_level, const uint8_t *in_das, int max_lines,
                               int start_level, int fixed_level, int base_lines, int use_line_cap,
                               int max_cands_out, int max_plans_out, int max_edges_out,
                               int32_t *out_cand_offsets, uint16_t *out_rows, uint8_t *out_piece,
                               int32_t *out_lines, int32_t *out_level, float *out_reward,
                               uint8_t *out_terminal, uint8_t *out_hit_cap, uint8_t *out_das,
                               uint8_t *out_dead_mask, int32_t *out_plan_offsets,
                               int32_t *out_edge_offsets, uint16_t *out_edge_cands,
                               int32_t *out_totals) noexcept {
  if (use_line_cap != 0 && use_line_cap != 1) {
    return -1;
  }
  const bool lineCap = (use_line_cap != 0);
  if (lineCap ? (max_lines <= 0) : (max_lines != 0)) {
    return -1;
  }
  if (!lineCap && base_lines != 0) {
    return -1;
  }
  if (num_parents < 0 || num_parents > (std::numeric_limits<int>::max() / das::NUM_PIECES)
      || max_cands_out < 0 || max_plans_out < 0 || max_edges_out < 0
      || out_cand_offsets == nullptr || out_plan_offsets == nullptr || out_edge_offsets == nullptr
      || out_totals == nullptr || !tr_pilot::isSupportedStartLevel(start_level)
      || !tr_pilot::isValidBaseLines(start_level, fixed_level != 0, base_lines)) {
    return -1;
  }
  if (num_parents == 0) {
    out_cand_offsets[0] = 0;
    out_plan_offsets[0] = 0;
    out_edge_offsets[0] = 0;
    out_totals[0] = 0;
    out_totals[1] = 0;
    return 0;
  }
  if (in_rows == nullptr || in_lines == nullptr || in_level == nullptr || in_das == nullptr
      || out_rows == nullptr || out_piece == nullptr || out_lines == nullptr || out_level == nullptr
      || out_reward == nullptr || out_terminal == nullptr || out_hit_cap == nullptr
      || out_das == nullptr || out_dead_mask == nullptr || out_edge_cands == nullptr) {
    return -1;
  }
  try {
    return tr_pilot::expandBoardsAll7Rt18Impl(
        num_parents, in_rows, in_lines, in_level, in_das, max_lines, start_level, fixed_level,
        base_lines, lineCap, max_cands_out, max_plans_out, max_edges_out, out_cand_offsets,
        out_rows, out_piece, out_lines, out_level, out_reward, out_terminal, out_hit_cap, out_das,
        out_dead_mask, out_plan_offsets, out_edge_offsets, out_edge_cands, out_totals);
  } catch (...) {
    return -1;
  }
}

// Marks selected games done in-place so subsequent expand/score/step calls skip them completely.
int tr_env_mark_done(void *handle, int num_games, const uint8_t *done_mask) noexcept {
  if (handle == nullptr || done_mask == nullptr) {
    return -1;
  }
  try {
    auto *env = static_cast<tr_pilot::SelfPlayEnv *>(handle);
    if (num_games != env->numGames) {
      return -1;
    }
    int newlyMarked = 0;
    for (int g = 0; g < env->numGames; ++g) {
      if (done_mask[g] != 0U) {
        auto &gs = env->games[static_cast<size_t>(g)];
        if (!gs.done) {
          gs.done = true;
          gs.cands.clear();
          gs.clearRtPlans();
          ++newlyMarked;
        }
      }
    }
    return newlyMarked;
  } catch (...) {
    return -1;
  }
}

// Reduces CSR DasQtRt18 plan slots into per-slot exact V_2ply_rt18 values.
int tr_reduce_rt18_slots(int num_slots, const uint8_t *slot_piece, float score_unit, float clip_max,
                         int total_cands, const int32_t *cand_offsets, const float *cand_reward,
                         const uint8_t *cand_terminal, const uint8_t *cand_hit_cap,
                         const uint8_t *cand_dead_mask, const float *in_v_all7, int total_plans,
                         const int32_t *plan_offsets, int total_edges, const int32_t *edge_offsets,
                         const uint16_t *edge_cands, float *out_slot_v) noexcept {
  try {
    return tr_pilot::reduceRt18SlotsImpl(num_slots, slot_piece, score_unit, clip_max, total_cands,
                                         cand_offsets, cand_reward, cand_terminal, cand_hit_cap,
                                         cand_dead_mask, in_v_all7, total_plans, plan_offsets,
                                         total_edges, edge_offsets, edge_cands, out_slot_v);
  } catch (...) {
    return -1;
  }
}

// Expands all 7 possible next pieces for each selected non-terminal ply-1 candidate pair
// (pair_game_idx[p], pair_cand_idx[p]), emitting contiguous ply-2 candidates with
// out_slot_offsets of length (num_pairs * 7 + 1).
int tr_env_expand_2ply(void *handle, int num_pairs, const int32_t *pair_game_idx,
                       const int32_t *pair_cand_idx, int max_cands2, int32_t *out_slot_offsets,
                       uint16_t *out_rows2, uint8_t *out_piece2, int32_t *out_lines2,
                       int32_t *out_level2, float *out_reward2, uint8_t *out_terminal2,
                       uint8_t *out_hit_cap2) noexcept {
  if (handle == nullptr || num_pairs < 0
      || num_pairs > (std::numeric_limits<int>::max() / das::NUM_PIECES) || max_cands2 < 0
      || out_slot_offsets == nullptr) {
    return -1;
  }
  if (num_pairs == 0) {
    out_slot_offsets[0] = 0;
    return 0;
  }
  if (pair_game_idx == nullptr || pair_cand_idx == nullptr || out_rows2 == nullptr
      || out_piece2 == nullptr || out_lines2 == nullptr || out_level2 == nullptr
      || out_reward2 == nullptr || out_terminal2 == nullptr || out_hit_cap2 == nullptr) {
    return -1;
  }
  try {
    const auto *env = static_cast<const tr_pilot::SelfPlayEnv *>(handle);
    if (tr_pilot::isDasQtMode(env->inputMode)) {
      return -1; // DAS+QT environments must use tr_env_expand_2ply_das to receive exact out_das2.
    }
    return tr_pilot::envExpand2PlyImpl(env, num_pairs, pair_game_idx, pair_cand_idx, max_cands2,
                                       out_slot_offsets, out_rows2, out_piece2, out_lines2,
                                       out_level2, out_reward2, out_terminal2, out_hit_cap2,
                                       nullptr);
  } catch (...) {
    return -1;
  }
}

// DAS-aware 2-ply expansion using each ply-1 candidate's exact dasAfter and emitting out_das2.
int tr_env_expand_2ply_das(void *handle, int num_pairs, const int32_t *pair_game_idx,
                           const int32_t *pair_cand_idx, int max_cands2, int32_t *out_slot_offsets,
                           uint16_t *out_rows2, uint8_t *out_piece2, int32_t *out_lines2,
                           int32_t *out_level2, float *out_reward2, uint8_t *out_terminal2,
                           uint8_t *out_hit_cap2, uint8_t *out_das2) noexcept {
  if (handle == nullptr || num_pairs < 0
      || num_pairs > (std::numeric_limits<int>::max() / das::NUM_PIECES) || max_cands2 < 0
      || out_slot_offsets == nullptr) {
    return -1;
  }
  if (num_pairs == 0) {
    out_slot_offsets[0] = 0;
    return 0;
  }
  if (pair_game_idx == nullptr || pair_cand_idx == nullptr || out_rows2 == nullptr
      || out_piece2 == nullptr || out_lines2 == nullptr || out_level2 == nullptr
      || out_reward2 == nullptr || out_terminal2 == nullptr || out_hit_cap2 == nullptr
      || out_das2 == nullptr) {
    return -1;
  }
  try {
    const auto *env = static_cast<const tr_pilot::SelfPlayEnv *>(handle);
    if (tr_pilot::isDasQtRt18Mode(env->inputMode)) {
      return -1; // 2-ply expansion is not defined for DasQtRt18 environments.
    }
    return tr_pilot::envExpand2PlyImpl(env, num_pairs, pair_game_idx, pair_cand_idx, max_cands2,
                                       out_slot_offsets, out_rows2, out_piece2, out_lines2,
                                       out_level2, out_reward2, out_terminal2, out_hit_cap2,
                                       out_das2);
  } catch (...) {
    return -1;
  }
}

int tr_env_reduce_2ply(int num_pairs, const uint8_t *pair_prev_piece, const float *pair_r1_teq,
                       const int32_t *slot_offsets, int num_cands2, const float *q2_vals,
                       float *out_q2_expectimax) noexcept {
  return tr_pilot::reduce2PlyImpl(num_pairs, pair_prev_piece, pair_r1_teq, slot_offsets, num_cands2,
                                  q2_vals, out_q2_expectimax, nullptr);
}

int tr_env_reduce_2ply_v7(int num_pairs, const uint8_t *pair_prev_piece, const float *pair_r1_teq,
                          const int32_t *slot_offsets, int num_cands2, const float *q2_vals,
                          float *out_q2_expectimax, float *out_v7) noexcept {
  if (num_pairs > 0 && out_v7 == nullptr) {
    return -1;
  }
  return tr_pilot::reduce2PlyImpl(num_pairs, pair_prev_piece, pair_r1_teq, slot_offsets, num_cands2,
                                  q2_vals, out_q2_expectimax, out_v7);
}

// Expands all 7 possible next pieces for an arbitrary batch of non-terminal parent boards
// (periodic tap speeds only; DAS+QT requires tr_expand_boards_all7_das with explicit in_das/out_das).
int tr_expand_boards_all7_ex2(int num_parents, const uint16_t *in_rows, const int32_t *in_lines,
                              const int32_t *in_level, int max_lines, int start_level,
                              int fixed_level, int base_lines, int input_speed_code,
                              int use_line_cap, int max_cands_out, int32_t *out_slot_offsets,
                              uint16_t *out_rows, uint8_t *out_piece, int32_t *out_lines,
                              int32_t *out_level, float *out_reward, uint8_t *out_terminal,
                              uint8_t *out_hit_cap) noexcept {
  tr_pilot::PilotInputMode mode = tr_pilot::PilotInputMode::Hz10;
  if (!tr_pilot::parsePilotInputMode(input_speed_code, mode) || tr_pilot::isDasQtMode(mode)
      || (use_line_cap != 0 && use_line_cap != 1)) {
    return -1;
  }
  const bool lineCap = (use_line_cap != 0);
  if (lineCap ? (max_lines <= 0) : (max_lines != 0)) {
    return -1;
  }
  if (!lineCap && base_lines != 0) {
    return -1;
  }
  if (num_parents < 0 || num_parents > (std::numeric_limits<int>::max() / das::NUM_PIECES)
      || max_cands_out < 0 || out_slot_offsets == nullptr
      || !tr_pilot::isSupportedStartLevel(start_level)
      || !tr_pilot::isValidBaseLines(start_level, fixed_level != 0, base_lines)) {
    return -1;
  }
  if (num_parents == 0) {
    out_slot_offsets[0] = 0;
    return 0;
  }
  if (in_rows == nullptr || in_lines == nullptr || in_level == nullptr || out_rows == nullptr
      || out_piece == nullptr || out_lines == nullptr || out_level == nullptr
      || out_reward == nullptr || out_terminal == nullptr || out_hit_cap == nullptr) {
    return -1;
  }
  try {
    return tr_pilot::expandBoardsAll7Impl(num_parents, in_rows, in_lines, in_level, nullptr,
                                          max_lines, start_level, fixed_level, base_lines, mode,
                                          lineCap, max_cands_out, out_slot_offsets, out_rows,
                                          out_piece, out_lines, out_level, out_reward, out_terminal,
                                          out_hit_cap, nullptr);
  } catch (...) {
    return -1;
  }
}

// DAS-aware arbitrary-depth expansion supporting all input modes (including DAS+QT).
int tr_expand_boards_all7_das(int num_parents, const uint16_t *in_rows, const int32_t *in_lines,
                              const int32_t *in_level, const uint8_t *in_das, int max_lines,
                              int start_level, int fixed_level, int base_lines,
                              int input_speed_code, int use_line_cap, int max_cands_out,
                              int32_t *out_slot_offsets, uint16_t *out_rows, uint8_t *out_piece,
                              int32_t *out_lines, int32_t *out_level, float *out_reward,
                              uint8_t *out_terminal, uint8_t *out_hit_cap,
                              uint8_t *out_das) noexcept {
  tr_pilot::PilotInputMode mode = tr_pilot::PilotInputMode::Hz10;
  if (!tr_pilot::parsePilotInputMode(input_speed_code, mode)
      || tr_pilot::isDasQtRt18Mode(mode)
      || (use_line_cap != 0 && use_line_cap != 1)) {
    return -1;
  }
  const bool lineCap = (use_line_cap != 0);
  if (lineCap ? (max_lines <= 0) : (max_lines != 0)) {
    return -1;
  }
  if (!lineCap && base_lines != 0) {
    return -1;
  }
  if (num_parents < 0 || num_parents > (std::numeric_limits<int>::max() / das::NUM_PIECES)
      || max_cands_out < 0 || out_slot_offsets == nullptr
      || !tr_pilot::isSupportedStartLevel(start_level)
      || !tr_pilot::isValidBaseLines(start_level, fixed_level != 0, base_lines)) {
    return -1;
  }
  if (num_parents == 0) {
    out_slot_offsets[0] = 0;
    return 0;
  }
  if (in_rows == nullptr || in_lines == nullptr || in_level == nullptr || in_das == nullptr
      || out_rows == nullptr || out_piece == nullptr || out_lines == nullptr || out_level == nullptr
      || out_reward == nullptr || out_terminal == nullptr || out_hit_cap == nullptr
      || out_das == nullptr) {
    return -1;
  }
  try {
    return tr_pilot::expandBoardsAll7Impl(num_parents, in_rows, in_lines, in_level, in_das,
                                          max_lines, start_level, fixed_level, base_lines, mode,
                                          lineCap, max_cands_out, out_slot_offsets, out_rows,
                                          out_piece, out_lines, out_level, out_reward, out_terminal,
                                          out_hit_cap, out_das);
  } catch (...) {
    return -1;
  }
}

int tr_expand_boards_all7_ex(int num_parents, const uint16_t *in_rows, const int32_t *in_lines,
                             const int32_t *in_level, int max_lines, int start_level,
                             int fixed_level, int base_lines, int max_cands_out,
                             int32_t *out_slot_offsets, uint16_t *out_rows, uint8_t *out_piece,
                             int32_t *out_lines, int32_t *out_level, float *out_reward,
                             uint8_t *out_terminal, uint8_t *out_hit_cap) noexcept {
  return tr_expand_boards_all7_ex2(num_parents, in_rows, in_lines, in_level, max_lines, start_level,
                                   fixed_level, base_lines, static_cast<int>(das::InputSpeed::Hz10),
                                   1, max_cands_out, out_slot_offsets, out_rows, out_piece,
                                   out_lines, out_level, out_reward, out_terminal, out_hit_cap);
}

int tr_expand_boards_all7(int num_parents, const uint16_t *in_rows, const int32_t *in_lines,
                          const int32_t *in_level, int max_lines, int start_level, int fixed_level,
                          int max_cands_out, int32_t *out_slot_offsets, uint16_t *out_rows,
                          uint8_t *out_piece, int32_t *out_lines, int32_t *out_level,
                          float *out_reward, uint8_t *out_terminal, uint8_t *out_hit_cap) noexcept {
  return tr_expand_boards_all7_ex2(num_parents, in_rows, in_lines, in_level, max_lines, start_level,
                                   fixed_level, 0, static_cast<int>(das::InputSpeed::Hz10), 1,
                                   max_cands_out, out_slot_offsets, out_rows, out_piece, out_lines,
                                   out_level, out_reward, out_terminal, out_hit_cap);
}

// Expands a single specified piece per parent board (used by batched CRN rollouts).
// Writes contiguous children with out_offsets of length (num_parents + 1).
int tr_expand_boards_single_piece(int num_parents, const uint16_t *in_rows, const int32_t *in_lines,
                                  const int32_t *in_level, const uint8_t *in_piece, int max_lines,
                                  int start_level, int fixed_level, int base_lines,
                                  int max_cands_out, int32_t *out_offsets, uint16_t *out_rows,
                                  uint8_t *out_piece, int32_t *out_lines, int32_t *out_level,
                                  float *out_reward, uint8_t *out_terminal,
                                  uint8_t *out_hit_cap) noexcept {
  if (num_parents < 0 || max_lines <= 0 || max_cands_out < 0 || out_offsets == nullptr
      || !tr_pilot::isSupportedStartLevel(start_level)
      || !tr_pilot::isValidBaseLines(start_level, fixed_level != 0, base_lines)) {
    return -1;
  }
  if (num_parents == 0) {
    out_offsets[0] = 0;
    return 0;
  }
  if (in_rows == nullptr || in_lines == nullptr || in_level == nullptr || in_piece == nullptr
      || out_rows == nullptr || out_piece == nullptr || out_lines == nullptr
      || out_level == nullptr || out_reward == nullptr || out_terminal == nullptr
      || out_hit_cap == nullptr) {
    return -1;
  }
  try {
    const bool fixedMode = (fixed_level != 0);
    das::PlacementList pl;
    int totalOut = 0;

    for (int pIdx = 0; pIdx < num_parents; ++pIdx) {
      out_offsets[pIdx] = totalOut;
      const int32_t curLines = in_lines[pIdx];
      const int32_t curLevel = in_level[pIdx];
      const int nextP = static_cast<int>(in_piece[pIdx]);
      if (curLines < 0 || curLines >= max_lines || curLevel < 0 || nextP < 0
          || nextP >= das::NUM_PIECES) {
        return -1;
      }
      const uint16_t *parentRows = in_rows + static_cast<size_t>(pIdx) * das::BOARD_ROWS;
      const das::Board20 b = das::Board20::fromRows(parentRows);
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
      const int grav = das::getGravity20(curLevel);

      das::findPlacements10Hz(b, tucks, nextP, grav, pl);
      if (pl.count == 0) {
        continue;
      }
      if (pl.count > max_cands_out - totalOut) {
        return -1;
      }
      for (int j = 0; j < pl.count; ++j) {
        const das::CompactPlacement &cp = pl.data[j];
        uint16_t childRows[das::BOARD_ROWS];
        const uint8_t lc = das::applyPlacement20(b, nextP, cp.rot, cp.x, cp.y, childRows);
        const int32_t childLines = curLines + static_cast<int32_t>(lc);
        const int32_t childLevel =
            fixedMode ? start_level
                      : das::getLevelAfterLineClears20(curLevel, base_lines + curLines,
                                                       static_cast<int>(lc));
        const float reward = static_cast<float>(das::nesRawScore(static_cast<int>(lc), childLevel));
        const uint8_t hitCap = (childLines >= max_lines) ? 1U : 0U;
        const uint8_t term =
            (hitCap != 0U)
                ? 1U
                : (tr_pilot::anyPieceHasLegalMove(childRows, das::getGravity20(childLevel)) ? 0U
                                                                                            : 1U);

        const int idx = totalOut + j;
        std::memcpy(out_rows + static_cast<size_t>(idx) * das::BOARD_ROWS, childRows,
                    das::BOARD_ROWS * sizeof(uint16_t));
        out_piece[idx] = static_cast<uint8_t>(nextP);
        out_lines[idx] = childLines;
        out_level[idx] = childLevel;
        out_reward[idx] = reward;
        out_terminal[idx] = term;
        out_hit_cap[idx] = hitCap;
      }
      totalOut += pl.count;
    }

    out_offsets[num_parents] = totalOut;
    return totalOut;
  } catch (...) {
    return -1;
  }
}

// Exact bit-identical deduplication over (rows[20], lines, level) for N-ply leaf inference.
// Writes unique input indices to out_unique_idx[0..numUnique-1] and maps every input i in 0..n-1
// to its unique slot out_inverse_map[i] in 0..numUnique-1. Returns numUnique (or -1 on error).
int tr_dedup_boards(int n, const uint16_t *rows, const int32_t *lines, const int32_t *level,
                    int32_t *out_unique_idx, int32_t *out_inverse_map) noexcept {
  if (n < 0) {
    return -1;
  }
  if (n == 0) {
    return 0;
  }
  if (rows == nullptr || lines == nullptr || level == nullptr || out_unique_idx == nullptr
      || out_inverse_map == nullptr) {
    return -1;
  }
  try {
    return tr_pilot::dedupBoardsImpl(n, rows, lines, level, nullptr, out_unique_idx,
                                     out_inverse_map);
  } catch (...) {
    return -1;
  }
}

// Exact bit-identical deduplication over (rows[20], lines, level, das) for DAS+QT N-ply inference.
int tr_dedup_boards_das(int n, const uint16_t *rows, const int32_t *lines, const int32_t *level,
                        const uint8_t *das, int32_t *out_unique_idx,
                        int32_t *out_inverse_map) noexcept {
  if (n < 0) {
    return -1;
  }
  if (n == 0) {
    return 0;
  }
  if (rows == nullptr || lines == nullptr || level == nullptr || das == nullptr
      || out_unique_idx == nullptr || out_inverse_map == nullptr) {
    return -1;
  }
  try {
    return tr_pilot::dedupBoardsImpl(n, rows, lines, level, das, out_unique_idx, out_inverse_map);
  } catch (...) {
    return -1;
  }
}

} // extern "C"
