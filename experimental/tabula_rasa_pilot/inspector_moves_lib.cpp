// Shared-library helper for the Python NN-only inspector server.
// Exposes exact periodic (10/12/30 Hz) and frame-exact DAS+QT placement generation
// (with rot/x/y/tuck/cells/afterRows/stats/dasAfter/moveFlags) without touching
// libtabula_rasa_env.dylib.

#include "experimental/das_tablebase/core_20row.hpp"
#include "experimental/das_tablebase/das_rt_move_gen.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

inline const das::DasRtMoveTables &getDasQtTables(int gravity) {
  assert(gravity == das::GRAVITY_L29 || gravity == das::GRAVITY_L19 || gravity == das::GRAVITY_L18);
  auto makeCfg = [](int g) noexcept {
    das::MoveSearchConfig cfg;
    cfg.gravity = g;
    cfg.reactionTime = 0;
    cfg.dpadGapFrames = 7;
    cfg.rotGapFrames = 7;
    cfg.quicktapDelayFrames = 2;
    cfg.enableSlowTaps = true;
    cfg.enablePoleVaults = true;
    cfg.enableQuicktaps = true;
    cfg.enableTucks = true;
    return cfg;
  };
  if (gravity <= das::GRAVITY_L29) {
    static const das::DasRtMoveTables kG1(makeCfg(das::GRAVITY_L29));
    return kG1;
  }
  if (gravity == das::GRAVITY_L19) {
    static const das::DasRtMoveTables kG2(makeCfg(das::GRAVITY_L19));
    return kG2;
  }
  static const das::DasRtMoveTables kG3(makeCfg(das::GRAVITY_L18));
  return kG3;
}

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

inline bool anyPieceHasLegalMoveDas(const uint16_t afterRows[das::BOARD_ROWS], int gravity,
                                    int startDas) noexcept {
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

inline bool parseInputSpeedCode(int code, das::InputSpeed &out) noexcept {
  if (code == static_cast<int>(das::InputSpeed::Hz10)) {
    out = das::InputSpeed::Hz10;
    return true;
  }
  if (code == static_cast<int>(das::InputSpeed::Hz30)) {
    out = das::InputSpeed::Hz30;
    return true;
  }
  if (code == static_cast<int>(das::InputSpeed::Hz12)) {
    out = das::InputSpeed::Hz12;
    return true;
  }
  return false;
}

inline void extractPlacementCells(int pieceIdx, int rot, int x, int y,
                                  int8_t outCells[8]) noexcept {
  for (int i = 0; i < 8; ++i) {
    outCells[i] = -1;
  }
  const int xIdx = x + das::detail::PIECE_MASK_X_OFFSET;
  if (pieceIdx < 0 || pieceIdx >= das::NUM_PIECES || rot < 0 || rot >= 4 || xIdx < 0
      || xIdx >= 16) {
    return;
  }
  const uint64_t pieceMask = das::detail::PIECE_MASK_64.mask[pieceIdx][rot][xIdx];
  int k = 0;
  for (int dr = 0; dr < 4 && k < 4; ++dr) {
    const int r = y + dr;
    if (r < 0 || r >= das::BOARD_ROWS) {
      continue;
    }
    const uint16_t rowBits = static_cast<uint16_t>((pieceMask >> (dr * 16)) & das::FULL_ROW_MASK);
    for (int c = 0; c < das::BOARD_WIDTH && k < 4; ++c) {
      if (((rowBits >> (9 - c)) & 1U) != 0U) {
        outCells[k * 2] = static_cast<int8_t>(r);
        outCells[k * 2 + 1] = static_cast<int8_t>(c);
        ++k;
      }
    }
  }
}

inline bool isValidInspectorBaseLines(bool lineCap, int fixedLevel, int baseLines) noexcept {
  return (baseLines == 0)
         || (lineCap && fixedLevel == 0 && (baseLines == 130 || baseLines == 200));
}

} // namespace

extern "C" {

int nn_insp_board_stats(const uint16_t *rows, int32_t *out_max_h, int32_t *out_holes) noexcept {
  if (rows == nullptr || out_max_h == nullptr || out_holes == nullptr) {
    return -1;
  }
  const das::Board20 b = das::Board20::fromRows(rows);
  const int maxH = das::BOARD_ROWS - static_cast<int>(b.topNonEmptyRow);
  *out_max_h = std::clamp(maxH, 0, das::BOARD_ROWS);
  *out_holes = static_cast<int32_t>(b.numHoles);
  return 0;
}

int nn_insp_list_moves_ex2(const uint16_t *rows, int piece, int lines, int level, int max_lines,
                           int fixed_level, int base_lines, int input_speed_code, int use_line_cap,
                           int max_out, uint8_t *out_rot, int8_t *out_x, int8_t *out_y,
                           uint8_t *out_tuck, int8_t *out_cells, uint16_t *out_after_rows,
                           uint8_t *out_lc, int32_t *out_next_lines, int32_t *out_next_level,
                           float *out_reward, uint8_t *out_after_max_h, uint8_t *out_after_holes,
                           uint8_t *out_terminal, uint8_t *out_hit_line_cap) noexcept {
  das::InputSpeed speed = das::InputSpeed::Hz10;
  if (!parseInputSpeedCode(input_speed_code, speed) || (use_line_cap != 0 && use_line_cap != 1)) {
    return -1;
  }
  const bool lineCap = (use_line_cap != 0);
  if (lineCap ? (max_lines <= 0) : (max_lines != 0)) {
    return -1;
  }
  const bool validBase = isValidInspectorBaseLines(lineCap, fixed_level, base_lines);
  if (rows == nullptr || piece < 0 || piece >= das::NUM_PIECES || lines < 0 || level < 0
      || !validBase || lines > (std::numeric_limits<int>::max() - base_lines) || max_out <= 0
      || out_rot == nullptr || out_x == nullptr || out_y == nullptr || out_tuck == nullptr
      || out_cells == nullptr || out_after_rows == nullptr || out_lc == nullptr
      || out_next_lines == nullptr || out_next_level == nullptr || out_reward == nullptr
      || out_after_max_h == nullptr || out_after_holes == nullptr || out_terminal == nullptr
      || out_hit_line_cap == nullptr) {
    return -1;
  }

  const das::Board20 board = das::Board20::fromRows(rows);
  const int grav = das::getGravity20(level);
  const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(board);
  das::PlacementList pl;
  das::findPlacements(board, tucks, piece, grav, pl, speed);

  const int count = std::min(pl.count, max_out);
  for (int i = 0; i < count; ++i) {
    const das::CompactPlacement &p = pl.data[i];
    uint16_t *dstRows = out_after_rows + static_cast<size_t>(i) * das::BOARD_ROWS;
    const uint8_t lc = das::applyPlacement20(board, piece, p.rot, p.x, p.y, dstRows);
    const int32_t nextLines = lines + static_cast<int32_t>(lc);
    const int32_t nextLevel =
        (fixed_level != 0) ? level : das::getLevelAfterLineClears20(level, base_lines + lines, lc);
    const float rawReward = static_cast<float>(das::nesRawScore(static_cast<int>(lc), nextLevel));
    const das::Board20 afterB = das::Board20::fromRows(dstRows);
    const int afterMaxH = std::clamp(das::BOARD_ROWS - static_cast<int>(afterB.topNonEmptyRow), 0,
                                     das::BOARD_ROWS);

    const uint8_t hitCap = (lineCap && nextLines >= max_lines) ? 1U : 0U;
    uint8_t term = 0U;
    if (hitCap != 0U) {
      term = 1U;
    } else {
      const int nextGrav = das::getGravity20(nextLevel);
      term = anyPieceHasLegalMove(dstRows, nextGrav, speed) ? 0U : 1U;
    }

    out_rot[i] = p.rot;
    out_x[i] = p.x;
    out_y[i] = p.y;
    out_tuck[i] = static_cast<uint8_t>(p.tuckInput);
    extractPlacementCells(piece, p.rot, p.x, p.y, out_cells + static_cast<size_t>(i) * 8);
    out_lc[i] = lc;
    out_next_lines[i] = nextLines;
    out_next_level[i] = nextLevel;
    out_reward[i] = rawReward;
    out_after_max_h[i] = static_cast<uint8_t>(afterMaxH);
    out_after_holes[i] = afterB.numHoles;
    out_terminal[i] = term;
    out_hit_line_cap[i] = hitCap;
  }

  return count;
}

int nn_insp_list_moves_ex(const uint16_t *rows, int piece, int lines, int level, int max_lines,
                          int fixed_level, int base_lines, int max_out, uint8_t *out_rot,
                          int8_t *out_x, int8_t *out_y, uint8_t *out_tuck, int8_t *out_cells,
                          uint16_t *out_after_rows, uint8_t *out_lc, int32_t *out_next_lines,
                          int32_t *out_next_level, float *out_reward, uint8_t *out_after_max_h,
                          uint8_t *out_after_holes, uint8_t *out_terminal,
                          uint8_t *out_hit_line_cap) noexcept {
  return nn_insp_list_moves_ex2(rows, piece, lines, level, max_lines, fixed_level, base_lines,
                                static_cast<int>(das::InputSpeed::Hz10), 1, max_out, out_rot, out_x,
                                out_y, out_tuck, out_cells, out_after_rows, out_lc, out_next_lines,
                                out_next_level, out_reward, out_after_max_h, out_after_holes,
                                out_terminal, out_hit_line_cap);
}

int nn_insp_list_moves(const uint16_t *rows, int piece, int lines, int level, int max_lines,
                       int fixed_level, int max_out, uint8_t *out_rot, int8_t *out_x,
                       int8_t *out_y, uint8_t *out_tuck, int8_t *out_cells,
                       uint16_t *out_after_rows, uint8_t *out_lc, int32_t *out_next_lines,
                       int32_t *out_next_level, float *out_reward, uint8_t *out_after_max_h,
                       uint8_t *out_after_holes, uint8_t *out_terminal,
                       uint8_t *out_hit_line_cap) noexcept {
  return nn_insp_list_moves_ex2(rows, piece, lines, level, max_lines, fixed_level, 0,
                                static_cast<int>(das::InputSpeed::Hz10), 1, max_out, out_rot, out_x,
                                out_y, out_tuck, out_cells, out_after_rows, out_lc, out_next_lines,
                                out_next_level, out_reward, out_after_max_h, out_after_holes,
                                out_terminal, out_hit_line_cap);
}

int nn_insp_list_moves_das(const uint16_t *rows, int piece, int lines, int level, int max_lines,
                           int fixed_level, int base_lines, int start_das, int use_line_cap,
                           int max_out, uint8_t *out_rot, int8_t *out_x, int8_t *out_y,
                           uint8_t *out_tuck, int8_t *out_cells, uint16_t *out_after_rows,
                           uint8_t *out_lc, int32_t *out_next_lines, int32_t *out_next_level,
                           float *out_reward, uint8_t *out_after_max_h, uint8_t *out_after_holes,
                           uint8_t *out_terminal, uint8_t *out_hit_line_cap,
                           uint8_t *out_das_after, uint8_t *out_move_flags) noexcept {
  if ((use_line_cap != 0 && use_line_cap != 1) || start_das < 0 || start_das > das::DAS_MAX_CHARGE) {
    return -1;
  }
  const bool lineCap = (use_line_cap != 0);
  if (lineCap ? (max_lines <= 0) : (max_lines != 0)) {
    return -1;
  }
  const bool validBase = isValidInspectorBaseLines(lineCap, fixed_level, base_lines);
  if (rows == nullptr || piece < 0 || piece >= das::NUM_PIECES || lines < 0 || level < 0
      || !validBase || lines > (std::numeric_limits<int>::max() - base_lines) || max_out <= 0
      || out_rot == nullptr || out_x == nullptr || out_y == nullptr || out_tuck == nullptr
      || out_cells == nullptr || out_after_rows == nullptr || out_lc == nullptr
      || out_next_lines == nullptr || out_next_level == nullptr || out_reward == nullptr
      || out_after_max_h == nullptr || out_after_holes == nullptr || out_terminal == nullptr
      || out_hit_line_cap == nullptr || out_das_after == nullptr || out_move_flags == nullptr) {
    return -1;
  }

  const das::Board20 board = das::Board20::fromRows(rows);
  const int grav = das::getGravity20(level);
  das::DasMoveList ml;
  getDasQtTables(grav).searchMoves(board, piece, das::DasStartState::spawn(piece, start_das), ml);

  const int count = std::min(ml.count, max_out);
  for (int i = 0; i < count; ++i) {
    const das::DasLockMove &m = ml.data[i];
    uint16_t *dstRows = out_after_rows + static_cast<size_t>(i) * das::BOARD_ROWS;
    const uint8_t lc = das::applyPlacement20(board, piece, m.rot, m.x, m.y, dstRows);
    const int32_t nextLines = lines + static_cast<int32_t>(lc);
    const int32_t nextLevel =
        (fixed_level != 0) ? level : das::getLevelAfterLineClears20(level, base_lines + lines, lc);
    const float rawReward = static_cast<float>(das::nesRawScore(static_cast<int>(lc), nextLevel));
    const das::Board20 afterB = das::Board20::fromRows(dstRows);
    const int afterMaxH = std::clamp(das::BOARD_ROWS - static_cast<int>(afterB.topNonEmptyRow), 0,
                                     das::BOARD_ROWS);

    const uint8_t hitCap = (lineCap && nextLines >= max_lines) ? 1U : 0U;
    uint8_t term = 0U;
    if (hitCap != 0U) {
      term = 1U;
    } else {
      const int nextGrav = das::getGravity20(nextLevel);
      term = anyPieceHasLegalMoveDas(dstRows, nextGrav, static_cast<int>(m.dasChargeAfter)) ? 0U : 1U;
    }

    out_rot[i] = m.rot;
    out_x[i] = m.x;
    out_y[i] = m.y;
    out_tuck[i] = static_cast<uint8_t>(m.tuckInput);
    extractPlacementCells(piece, m.rot, m.x, m.y, out_cells + static_cast<size_t>(i) * 8);
    out_lc[i] = lc;
    out_next_lines[i] = nextLines;
    out_next_level[i] = nextLevel;
    out_reward[i] = rawReward;
    out_after_max_h[i] = static_cast<uint8_t>(afterMaxH);
    out_after_holes[i] = afterB.numHoles;
    out_terminal[i] = term;
    out_hit_line_cap[i] = hitCap;
    out_das_after[i] = m.dasChargeAfter;
    out_move_flags[i] = m.flags;
  }

  return count;
}

} // extern "C"
