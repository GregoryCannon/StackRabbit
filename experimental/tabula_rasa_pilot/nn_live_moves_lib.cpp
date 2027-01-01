// Shared-library helper for the Python NN live FCEUX server (nn_live_server.py).
// Zero edits to src/backend/: compiles read-only against das_bfs_move_gen.hpp,
// das_rt_move_gen_ref.hpp (for validateNesInputSequence), and src/backend/'s
// bfs_move_search.cpp + full_move_search.cpp (for tap mode).
//
// Exports:
//   - nn_live_bfs_rt:              Full bit-parallel DAS+QT BFS RT search (root move gen).
//   - nn_live_format_bfs_response: Reconstructs, NES-validates, and formats Lua wire response.
//   - nn_live_tap_search:          Tap-mode search (bfsMoveSearch rt==0, fullMoveSearch rt>0).
//   - nn_live_format_tap_response: Formats exact Lua wire response for tap mode.
//
// Note: out_early_cell / out_early_das capacities are equal to max_cells.

#include "experimental/das_tablebase/core_20row.hpp"
#include "experimental/das_tablebase/das_bfs_move_gen.hpp"
#include "experimental/das_tablebase/das_rt_move_gen_ref.hpp"

// Read-only tap-mode engine reuse from src/backend/.
#include "src/data/tetrominoes.hpp"
#include "src/backend/move_search.cpp"
#include "src/backend/piece_ranges.cpp"
#include "src/backend/bfs_move_search.cpp"
#include "src/backend/full_move_search.cpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr const char *RESPONSE_PIECE_ORDER_STR = "IOLJTSZ";

int normalizeRelRot(int rot, int baseRot, int numOrients) noexcept {
  int r = (rot - baseRot) % numOrients;
  if (r < 0) {
    r += numOrients;
  }
  return r;
}

bool isValidTimeline(const char *timeline) noexcept {
  if (timeline == nullptr || timeline[0] != 'X') {
    return false;
  }
  for (const char *p = timeline; *p != '\0'; ++p) {
    if (*p != 'X' && *p != '.') {
      return false;
    }
  }
  return true;
}

// Minimum gap between consecutive 'X' pulses (exact for single-'X' timelines;
// conservative lower bound for multi-pulse timelines like 11 Hz).
int timelineMinCooldown(const char *timeline) noexcept {
  const int len = static_cast<int>(std::strlen(timeline));
  int lastX = -1;
  int minGap = len;
  int firstX = -1;
  for (int i = 0; i < len; ++i) {
    if (timeline[i] == 'X') {
      if (firstX < 0) {
        firstX = i;
      } else {
        minGap = std::min(minGap, i - lastX);
      }
      lastX = i;
    }
  }
  if (firstX >= 0 && lastX >= 0 && firstX != lastX) {
    minGap = std::min(minGap, (len - lastX) + firstX);
  }
  return std::clamp(minGap - 1, 0, MAX_BFS_COOLDOWN);
}

// Cached per-(gravity, reactionTime) BFS engine (holds precomputed emptyRtAdj_ tables).
const das::bfs::DasBfsMoveGen &getBfsGen(int gravity, int reactionTime) {
  static std::mutex kMu;
  static std::unordered_map<int, std::unique_ptr<das::bfs::DasBfsMoveGen>> kCache;
  const int key = (gravity << 8) | (reactionTime & 0xFF);
  std::lock_guard<std::mutex> lock(kMu);
  auto it = kCache.find(key);
  if (it != kCache.end()) {
    return *it->second;
  }
  das::bfs::DasBfsConfig cfg;
  cfg.gravity = gravity;
  cfg.reactionTime = reactionTime;
  cfg.dpadGapFrames = 7;
  cfg.rotGapFrames = 7;
  cfg.phantomDom = das::bfs::PhantomDomMode::MaxDasPerHeld;
  cfg.domCdActive = true;
  auto inserted = kCache.emplace(key, std::make_unique<das::bfs::DasBfsMoveGen>(cfg));
  return *inserted.first->second;
}

das::bfs::DasBfsScratch &getThreadBfsScratch() {
  thread_local std::unique_ptr<das::bfs::DasBfsScratch> tlScratch =
      std::make_unique<das::bfs::DasBfsScratch>();
  return *tlScratch;
}

const das::DasRtMoveTables &getDasQtTables(int gravity) {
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

bool anyPieceHasLegalMoveDas(const uint16_t afterRows[das::BOARD_ROWS], int gravity,
                             int startDas) noexcept {
  if ((afterRows[0] & 0x078U) == 0U) {
    return true;
  }
  const das::Board20 b = das::Board20::fromRows(afterRows);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    const das::PieceDef20 &piece = das::PIECES_20[p];
    if (das::collides20(b, p, das::SPAWN_COL, piece.initialY, 0)) {
      continue;
    }
    das::DasMoveList ml;
    getDasQtTables(gravity).searchMoves(b, p, das::DasStartState::spawn(p, startDas), ml);
    if (ml.count > 0) {
      return true;
    }
  }
  return false;
}

bool anyPieceHasLegalMoveTap(const uint16_t afterRows[das::BOARD_ROWS], int level, int cooldown) {
  if ((afterRows[0] & 0x078U) == 0U) {
    return true;
  }
  unsigned int board[20];
  for (int r = 0; r < 20; ++r) {
    board[r] = afterRows[r] & 0x3FFU;
  }
  thread_local std::vector<BfsMovePossibility> tmp;
  for (int p = 0; p < 7; ++p) {
    if (bfsMoveSearch(board, &PIECE_LIST[p], level, cooldown, cooldown, false, tmp) > 0) {
      return true;
    }
  }
  return false;
}

std::string renderBoard200(const uint16_t rows[das::BOARD_ROWS]) {
  std::string out;
  out.reserve(200);
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    const uint16_t row = rows[r];
    for (int c = 0; c < das::BOARD_WIDTH; ++c) {
      out.push_back(((row >> (9 - c)) & 1U) != 0U ? '1' : '0');
    }
  }
  return out;
}

// Appends NES entry delay ('*') and line-clear ('^') frames verbatim matching
// getPossibilityFromSimState in src/backend/full_move_search.cpp.
void appendAreAndLineClearSuffix(int pieceIdx, int lockY, int linesCleared, std::string &seq) {
  const int startingY = (pieceIdx == 0 /* I */) ? -2 : -1;
  const int lockHeight = 20 - (lockY - startingY);
  const int numEntryDelayFrames = std::min(18, 10 + ((lockHeight + 1) / 4) * 2);
  seq.append(static_cast<size_t>(std::max(0, numEntryDelayFrames - 5)), '*');
  if (linesCleared > 0) {
    seq.append(17, '^');
  }
  seq.append(5, '*');
}

int reactionSliceIndexLocal(const std::string &seq, int reactionTime) noexcept {
  const bool holdsThroughAre = seq.find('_') != std::string::npos;
  return holdsThroughAre ? (reactionTime + 1) : reactionTime;
}

int copyStringToBuf(const std::string &s, char *outBuf, int outBufCap) noexcept {
  if (outBuf == nullptr || outBufCap <= 0) {
    return -1;
  }
  if (static_cast<int>(s.size()) + 1 > outBufCap) {
    return -3;
  }
  std::memcpy(outBuf, s.data(), s.size());
  outBuf[s.size()] = '\0';
  return static_cast<int>(s.size());
}

void writeErrBuf(const std::string &msg, char *errBuf, int errBufCap) noexcept {
  if (errBuf == nullptr || errBufCap <= 0) {
    return;
  }
  const size_t n = std::min(msg.size(), static_cast<size_t>(errBufCap - 1));
  std::memcpy(errBuf, msg.data(), n);
  errBuf[n] = '\0';
}

void rowsToUnsignedBoard(const uint16_t rows[20], unsigned int out[20]) noexcept {
  for (int r = 0; r < 20; ++r) {
    out[r] = rows[r] & 0x3FFU;
  }
}

int computeNextLevel(int level, int lines, int lc, int fixedLevel) noexcept {
  return fixedLevel ? level : das::getLevelAfterLineClears20(level, lines, lc);
}

std::string formatPlacementPayload(int relRot, int relX, int relY, const std::string &seq,
                                   const uint16_t afterRows[20], int nextLevel, int nextLines,
                                   int dasAfter) {
  char head[48];
  std::snprintf(head, sizeof(head), "%d,%d,%d|", relRot, relX, relY);
  std::string out = head;
  out += seq.empty() ? "none" : seq;
  out.push_back('|');
  out += renderBoard200(afterRows);
  char tail[64];
  std::snprintf(tail, sizeof(tail), "|%d|%d|%d", nextLevel, nextLines, dasAfter);
  out += tail;
  return out;
}

uint64_t packTapPhiKey(const AdjTimeSimState &c) noexcept {
  return (static_cast<uint64_t>(static_cast<uint8_t>(c.x + 16)) << 0)
         | (static_cast<uint64_t>(static_cast<uint8_t>(c.y + 16)) << 8)
         | (static_cast<uint64_t>(c.rotationIndex & 3) << 16)
         | (static_cast<uint64_t>(c.frameIndex & 0xFF) << 20)
         | (static_cast<uint64_t>(c.isArrContinued ? 1 : 0) << 28)
         | (static_cast<uint64_t>(static_cast<uint8_t>(c.dasButtonHeld + 1)) << 30);
}

} // namespace

extern "C" {

// Runs full bit-parallel DAS+QT BFS RT search for one spawn state.
int nn_live_bfs_rt(const uint16_t *rows, int piece_idx, int level, int lines, int start_das,
                   int reaction_time, int max_lines_cap, int fixed_level, int max_cells,
                   int max_adj, int max_edges, int32_t *out_unique_cells, uint16_t *out_after_rows,
                   int32_t *out_next_lines, int32_t *out_next_level, uint8_t *out_terminal,
                   uint8_t *out_hit_cap, int32_t *out_num_cells, int32_t *out_early_cell,
                   uint8_t *out_early_das, int32_t *out_num_early, int32_t *out_adj_states,
                   int32_t *out_adj_offsets, int32_t *out_num_adj, int32_t *out_adj_edge_cell,
                   uint8_t *out_adj_edge_das, int32_t *out_num_edges) noexcept {
  try {
    if (rows == nullptr
        || piece_idx < 0
        || piece_idx >= das::NUM_PIECES
        || level < 0
        || lines < 0
        || start_das < 0
        || start_das > das::DAS_MAX_CHARGE
        || reaction_time < 0
        || reaction_time >= das::DAS_MAX_SIM_FRAMES
        || max_cells <= 0
        || max_adj <= 0
        || max_edges <= 0
        || out_unique_cells == nullptr
        || out_after_rows == nullptr
        || out_next_lines == nullptr
        || out_next_level == nullptr
        || out_terminal == nullptr
        || out_hit_cap == nullptr
        || out_num_cells == nullptr
        || out_early_cell == nullptr
        || out_early_das == nullptr
        || out_num_early == nullptr
        || out_adj_states == nullptr
        || out_adj_offsets == nullptr
        || out_num_adj == nullptr
        || out_adj_edge_cell == nullptr
        || out_adj_edge_das == nullptr
        || out_num_edges == nullptr) {
      return -1;
    }

    const int grav = das::getGravity20(level);
    const das::bfs::DasBfsMoveGen &gen = getBfsGen(grav, reaction_time);
    const das::Board20 board = das::Board20::fromRows(rows);
    das::bfs::DasBfsScratch &sc = getThreadBfsScratch();
    thread_local das::bfs::DasBfsRtResult res;
    gen.searchRt(board, piece_idx, start_das, res, sc);
    if (res.overflowed) {
      return -2;
    }

    const int nCells = static_cast<int>(res.uniqueCells.size());
    const int nEarly = static_cast<int>(res.earlyMoves.size());
    const int nAdj = static_cast<int>(res.adjStates.size());
    const int nEdges = static_cast<int>(res.adjEdges.size());
    if (nCells > max_cells || nEarly > max_cells || nAdj > max_adj || nEdges > max_edges) {
      return -3;
    }

    for (int i = 0; i < nCells; ++i) {
      const das::CompactPlacement &c = res.uniqueCells[static_cast<size_t>(i)];
      uint16_t afterRows[das::BOARD_ROWS];
      const uint8_t lc = das::applyPlacement20(board, piece_idx, c.rot, c.x, c.y, afterRows);
      const int nLines = lines + static_cast<int>(lc);
      const int nLevel = computeNextLevel(level, lines, static_cast<int>(lc), fixed_level);
      const int nextGrav = das::getGravity20(nLevel);
      const bool hitCap = (max_lines_cap > 0) && (nLines >= max_lines_cap);
      const bool anyLegal = anyPieceHasLegalMoveDas(afterRows, nextGrav, das::DAS_FULL_THRESHOLD);

      out_unique_cells[i * 4 + 0] = c.rot;
      out_unique_cells[i * 4 + 1] = c.x;
      out_unique_cells[i * 4 + 2] = c.y;
      out_unique_cells[i * 4 + 3] = lc;
      std::memcpy(out_after_rows + i * das::BOARD_ROWS, afterRows,
                  das::BOARD_ROWS * sizeof(uint16_t));
      out_next_lines[i] = nLines;
      out_next_level[i] = nLevel;
      out_hit_cap[i] = hitCap ? 1U : 0U;
      out_terminal[i] = (hitCap || !anyLegal) ? 1U : 0U;
    }
    *out_num_cells = nCells;

    for (int i = 0; i < nEarly; ++i) {
      out_early_cell[i] = res.earlyMoves[static_cast<size_t>(i)].cellIdx;
      out_early_das[i] = res.earlyMoves[static_cast<size_t>(i)].dasAfter;
    }
    *out_num_early = nEarly;

    for (int i = 0; i < nAdj; ++i) {
      const das::DasStartState &st = res.adjStates[static_cast<size_t>(i)];
      out_adj_states[i * 9 + 0] = st.x;
      out_adj_states[i * 9 + 1] = st.y;
      out_adj_states[i * 9 + 2] = st.rot;
      out_adj_states[i * 9 + 3] = st.frame;
      out_adj_states[i * 9 + 4] = st.dasCharge;
      out_adj_states[i * 9 + 5] = st.heldDir;
      out_adj_states[i * 9 + 6] = st.dpadCooldown;
      out_adj_states[i * 9 + 7] = st.rotCooldown;
      out_adj_states[i * 9 + 8] = st.shiftCooldown;
    }
    for (int i = 0; i <= nAdj; ++i) {
      out_adj_offsets[i] = static_cast<int32_t>(res.adjMoveOffset[static_cast<size_t>(i)]);
    }
    *out_num_adj = nAdj;

    for (int i = 0; i < nEdges; ++i) {
      out_adj_edge_cell[i] = res.adjEdges[static_cast<size_t>(i)].cellIdx;
      out_adj_edge_das[i] = res.adjEdges[static_cast<size_t>(i)].dasAfter;
    }
    *out_num_edges = nEdges;
    return 0;
  } catch (const std::exception &) {
    return -4;
  }
}

// Returns the index in [0, num_phis) with the simplest exact BFS prefix DP cost
// (avoiding L<->R true-shift reversals first, then button presses where a
// trailing pure 'l'/'r' wall-charge is free, then frames until only '.' and
// pure 'l'/'r' remain, then avoiding unneeded wall-charges). Ties break by
// lower cooldown sum, lower dpadCooldown, then 16 > 15.
int nn_live_bfs_best_tied_phi(const uint16_t *rows, int piece_idx, int level, int start_das,
                              int reaction_time, const int32_t *phi_fields_arr, int num_phis,
                              int32_t *out_best_idx) noexcept {
  try {
    if (rows == nullptr
        || piece_idx < 0
        || piece_idx >= das::NUM_PIECES
        || level < 0
        || start_das < 0
        || start_das > das::DAS_MAX_CHARGE
        || reaction_time <= 0
        || reaction_time >= das::DAS_MAX_SIM_FRAMES
        || phi_fields_arr == nullptr
        || num_phis <= 0
        || out_best_idx == nullptr) {
      return -1;
    }

    const int grav = das::getGravity20(level);
    const das::bfs::DasBfsMoveGen &gen = getBfsGen(grav, reaction_time);
    const das::Board20 board = das::Board20::fromRows(rows);
    const das::DasStartState sp = das::DasStartState::spawn(piece_idx, start_das);
    das::bfs::DasBfsScratch &sc = getThreadBfsScratch();

    int bestIdx = -1;
    uint32_t bestCost = 0xFFFFFFFFU;
    int bestCdSum = 100;
    int bestDpadCd = 100;
    int bestDas = -1;

    for (int i = 0; i < num_phis; ++i) {
      const int32_t *f = phi_fields_arr + i * 9;
      const das::DasStartState phi =
          das::DasStartState::makeAdjustment(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8]);
      uint32_t cost = 0xFFFFFFFFU;
      if (!gen.adjPrefixCostBounded(board, piece_idx, sp, phi, bestCost, cost, sc)) {
        continue;
      }
      const int cdSum = phi.dpadCooldown + phi.rotCooldown;
      const int dpadCd = phi.dpadCooldown;
      const int dasCh = phi.dasCharge;
      const bool better =
          (bestIdx < 0)
          || (cost < bestCost)
          || (cost == bestCost && cdSum < bestCdSum)
          || (cost == bestCost && cdSum == bestCdSum && dpadCd < bestDpadCd)
          || (cost == bestCost && cdSum == bestCdSum && dpadCd == bestDpadCd && dasCh > bestDas);
      if (better) {
        bestIdx = i;
        bestCost = cost;
        bestCdSum = cdSum;
        bestDpadCd = dpadCd;
        bestDas = dasCh;
      }
    }

    if (bestIdx < 0) {
      return -2;
    }
    *out_best_idx = bestIdx;
    return 0;
  } catch (const std::exception &) {
    return -4;
  }
}

// Reconstructs, validates via das::ref::validateNesInputSequence, and formats the exact
// stackrabbit.lua wire response for a DAS+QT BFS RT decision (no pushDown rewriting).
int nn_live_format_bfs_response(const uint16_t *rows, int piece_idx, int level, int lines,
                                int start_das, int reaction_time, int fixed_level, int has_adj,
                                const int32_t *phi_fields, int has_default, int default_is_early,
                                int def_rot, int def_x, int def_y, int def_das,
                                const int32_t *piece_choices, char *out_buf, int out_buf_cap,
                                char *err_buf, int err_buf_cap) noexcept {
  try {
    if (rows == nullptr
        || piece_idx < 0
        || piece_idx >= das::NUM_PIECES
        || level < 0
        || lines < 0
        || start_das < 0
        || start_das > das::DAS_MAX_CHARGE
        || reaction_time < 0
        || reaction_time >= das::DAS_MAX_SIM_FRAMES
        || piece_choices == nullptr
        || out_buf == nullptr
        || out_buf_cap <= 0) {
      writeErrBuf("nn_live_format_bfs_response: invalid arguments", err_buf, err_buf_cap);
      return -1;
    }

    const int grav = das::getGravity20(level);
    const das::bfs::DasBfsMoveGen &gen = getBfsGen(grav, reaction_time);
    const das::Board20 board = das::Board20::fromRows(rows);
    const das::PieceDef20 &pDef = das::PIECES_20[piece_idx];
    const int numOrients = pDef.numOrientations;
    const das::DasStartState sp = das::DasStartState::spawn(piece_idx, start_das);

    das::MoveSearchConfig valCfg;
    valCfg.gravity = grav;
    valCfg.reactionTime = reaction_time;
    valCfg.dpadGapFrames = 7;
    valCfg.rotGapFrames = 7;
    valCfg.quicktapDelayFrames = 2;
    valCfg.enableSlowTaps = true;
    valCfg.enablePoleVaults = true;
    valCfg.enableQuicktaps = true;
    valCfg.enableTucks = true;

    das::bfs::DasBfsScratch &sc = getThreadBfsScratch();
    das::DasStartState phi = sp;
    std::string prefixSeq;
    if (reaction_time > 0 && has_adj) {
      if (phi_fields == nullptr) {
        writeErrBuf("nn_live_format_bfs_response: missing phi_fields", err_buf, err_buf_cap);
        return -1;
      }
      phi = das::DasStartState::makeAdjustment(phi_fields[0], phi_fields[1], phi_fields[2],
                                               phi_fields[3], phi_fields[4], phi_fields[5],
                                               phi_fields[6], phi_fields[7], phi_fields[8]);
      if (!gen.reconstructAdjPrefix(board, piece_idx, sp, phi, prefixSeq, sc)) {
        writeErrBuf("Failed to reconstruct adjustment prefix for chosen phi", err_buf, err_buf_cap);
        return -2;
      }
    }

    struct CachedSeq {
      std::string execWithSuffix;
      std::string fullWithSuffix;
      uint16_t afterRows[das::BOARD_ROWS];
      int nLevel;
      int nLines;
    };
    std::unordered_map<uint64_t, CachedSeq> seqCache;

    auto buildAndValidateSeq = [&](bool fromSpawn, int rot, int x, int y, int dasAfter,
                                   const CachedSeq *&outCached) -> bool {
      const uint64_t key = (static_cast<uint64_t>(fromSpawn ? 1 : 0) << 40)
                           | (static_cast<uint64_t>(rot & 3) << 32)
                           | (static_cast<uint64_t>(static_cast<uint8_t>(x + 16)) << 24)
                           | (static_cast<uint64_t>(static_cast<uint8_t>(y + 16)) << 16)
                           | static_cast<uint64_t>(dasAfter & 0xFF);
      auto it = seqCache.find(key);
      if (it != seqCache.end()) {
        outCached = &it->second;
        return true;
      }

      const das::DasStartState &st = fromSpawn ? sp : phi;
      std::string execSeq;
      if (!gen.reconstructSequence(board, piece_idx, st, rot, x, y, dasAfter, execSeq, sc)) {
        writeErrBuf("Failed to reconstruct move sequence", err_buf, err_buf_cap);
        return false;
      }
      const std::string fullValSeq = fromSpawn ? execSeq : (prefixSeq + execSeq);
      const auto vr = das::ref::validateNesInputSequence(board, piece_idx, sp, fullValSeq, valCfg);
      if (!vr.ok
          || vr.finalRot != rot
          || vr.finalX != x
          || vr.finalY != y
          || vr.finalDas != dasAfter) {
        writeErrBuf("NES validation failed: " + vr.error + " seq=" + fullValSeq, err_buf,
                    err_buf_cap);
        return false;
      }

      CachedSeq entry{};
      const uint8_t lc = das::applyPlacement20(board, piece_idx, rot, x, y, entry.afterRows);
      entry.nLines = lines + static_cast<int>(lc);
      entry.nLevel = computeNextLevel(level, lines, static_cast<int>(lc), fixed_level);
      entry.execWithSuffix = std::move(execSeq);
      appendAreAndLineClearSuffix(piece_idx, y, static_cast<int>(lc), entry.execWithSuffix);
      entry.fullWithSuffix = fullValSeq;
      appendAreAndLineClearSuffix(piece_idx, y, static_cast<int>(lc), entry.fullWithSuffix);
      auto ins = seqCache.emplace(key, std::move(entry));
      outCached = &ins.first->second;
      return true;
    };

    std::string out = "Default:";
    std::string defaultPostReactionSeq;
    if (reaction_time == 0) {
      out += "N/A (0 reaction time)";
    } else if (!has_default) {
      return copyStringToBuf("none", out_buf, out_buf_cap);
    } else {
      const CachedSeq *defEntry = nullptr;
      const bool fromSpawn = (default_is_early != 0) || !has_adj;
      if (!buildAndValidateSeq(fromSpawn, def_rot, def_x, def_y, def_das, defEntry)) {
        return -2;
      }
      const int sliceIdx = reactionSliceIndexLocal(defEntry->fullWithSuffix, reaction_time);
      const int clamped = std::min(sliceIdx, static_cast<int>(defEntry->fullWithSuffix.size()));
      const std::string markedSeq = defEntry->fullWithSuffix.substr(0, static_cast<size_t>(clamped))
                                    + "~~"
                                    + defEntry->fullWithSuffix.substr(static_cast<size_t>(clamped));
      if (static_cast<size_t>(sliceIdx) < defEntry->fullWithSuffix.size()) {
        defaultPostReactionSeq = defEntry->fullWithSuffix.substr(static_cast<size_t>(sliceIdx));
      }
      out += formatPlacementPayload(normalizeRelRot(def_rot, 0, numOrients), def_x - das::SPAWN_COL,
                                    def_y - pDef.initialY, markedSeq, defEntry->afterRows,
                                    defEntry->nLevel, defEntry->nLines, def_das);
    }

    const bool canContinue = !defaultPostReactionSeq.empty();
    for (int np = 0; np < 7; ++np) {
      out.push_back('\n');
      out.push_back(RESPONSE_PIECE_ORDER_STR[np]);
      out.push_back(':');

      if (!piece_choices[np * 5 + 0]) {
        out += canContinue ? "continue" : "none";
        continue;
      }
      const int rot = piece_choices[np * 5 + 1];
      const int x = piece_choices[np * 5 + 2];
      const int y = piece_choices[np * 5 + 3];
      const int dasAfter = piece_choices[np * 5 + 4];
      const bool fromSpawn = (reaction_time == 0) || !has_adj;
      const CachedSeq *entry = nullptr;
      if (!buildAndValidateSeq(fromSpawn, rot, x, y, dasAfter, entry)) {
        return -2;
      }

      if (!defaultPostReactionSeq.empty() && entry->execWithSuffix == defaultPostReactionSeq) {
        out += "continue";
      } else {
        const int baseRot = fromSpawn ? 0 : phi.rot;
        const int baseX = fromSpawn ? das::SPAWN_COL : phi.x;
        const int baseY = fromSpawn ? pDef.initialY : phi.y;
        out += formatPlacementPayload(normalizeRelRot(rot, baseRot, numOrients), x - baseX,
                                      y - baseY, entry->execWithSuffix, entry->afterRows,
                                      entry->nLevel, entry->nLines, dasAfter);
      }
    }

    return copyStringToBuf(out, out_buf, out_buf_cap);
  } catch (const std::exception &ex) {
    writeErrBuf(std::string("nn_live_format_bfs_response exception: ") + ex.what(), err_buf,
                err_buf_cap);
    return -4;
  }
}

// Tap-mode search (dasCharge == -1):
//   - reaction_time == 0: bfsMoveSearch (exact pole vaults & multi-tucks).
//   - reaction_time > 0:  fullMoveSearch (tap mode, exact RT adjustment trees).
int nn_live_tap_search(const uint16_t *rows, int piece_idx, int level, int lines,
                       const char *timeline, int reaction_time, int max_lines_cap, int fixed_level,
                       int max_cells, int max_adj, int max_edges, int32_t *out_unique_cells,
                       uint16_t *out_after_rows, int32_t *out_next_lines, int32_t *out_next_level,
                       uint8_t *out_terminal, uint8_t *out_hit_cap, int32_t *out_num_cells,
                       int32_t *out_early_cell, int32_t *out_num_early, int32_t *out_adj_states,
                       int32_t *out_adj_offsets, int32_t *out_num_adj, int32_t *out_adj_edge_cell,
                       int32_t *out_num_edges) noexcept {
  try {
    if (rows == nullptr
        || !isValidTimeline(timeline)
        || piece_idx < 0
        || piece_idx >= 7
        || level < 0
        || lines < 0
        || reaction_time < 0
        || max_cells <= 0
        || max_adj <= 0
        || max_edges <= 0
        || out_unique_cells == nullptr
        || out_after_rows == nullptr
        || out_next_lines == nullptr
        || out_next_level == nullptr
        || out_terminal == nullptr
        || out_hit_cap == nullptr
        || out_num_cells == nullptr
        || out_early_cell == nullptr
        || out_num_early == nullptr
        || out_adj_states == nullptr
        || out_adj_offsets == nullptr
        || out_num_adj == nullptr
        || out_adj_edge_cell == nullptr
        || out_num_edges == nullptr) {
      return -1;
    }

    const int cd = timelineMinCooldown(timeline);
    unsigned int board[20];
    rowsToUnsignedBoard(rows, board);
    const das::Board20 b20 = das::Board20::fromRows(rows);

    std::vector<int> cellLookup(4 * 10 * 21, -1);
    int nCells = 0;
    auto internCell = [&](int rot, int x, int y) -> int {
      if (rot < 0 || rot >= 4 || x < -2 || x > 7 || y < -2 || y > 18) {
        return -1;
      }
      const int idx = ((rot * 10) + (x + 2)) * 21 + (y + 2);
      if (cellLookup[idx] >= 0) {
        return cellLookup[idx];
      }
      if (nCells >= max_cells) {
        return -1;
      }
      uint16_t afterRows[20];
      const uint8_t lc = das::applyPlacement20(b20, piece_idx, rot, x, y, afterRows);
      const int nLines = lines + static_cast<int>(lc);
      const int nLevel = computeNextLevel(level, lines, static_cast<int>(lc), fixed_level);
      const bool hitCap = (max_lines_cap > 0) && (nLines >= max_lines_cap);
      const bool anyLegal = anyPieceHasLegalMoveTap(afterRows, nLevel, cd);

      out_unique_cells[nCells * 4 + 0] = rot;
      out_unique_cells[nCells * 4 + 1] = x;
      out_unique_cells[nCells * 4 + 2] = y;
      out_unique_cells[nCells * 4 + 3] = lc;
      std::memcpy(out_after_rows + nCells * 20, afterRows, 20 * sizeof(uint16_t));
      out_next_lines[nCells] = nLines;
      out_next_level[nCells] = nLevel;
      out_hit_cap[nCells] = hitCap ? 1U : 0U;
      out_terminal[nCells] = (hitCap || !anyLegal) ? 1U : 0U;
      cellLookup[idx] = nCells;
      return nCells++;
    };

    int nEarly = 0;
    int nAdj = 0;
    int nEdges = 0;
    out_adj_offsets[0] = 0;

    if (reaction_time == 0) {
      std::vector<BfsMovePossibility> bfsRes;
      bfsMoveSearch(board, &PIECE_LIST[piece_idx], level, cd, cd, /*returnInputSequences=*/false,
                    bfsRes);
      if (!bfsRes.empty()) {
        const Piece *p = &PIECE_LIST[piece_idx];
        out_adj_states[0] = INITIAL_X;
        out_adj_states[1] = p->initialY;
        out_adj_states[2] = 0;
        out_adj_states[3] = 0;
        out_adj_states[4] = -1;
        out_adj_states[5] = 0;
        out_adj_states[6] = 0;
        out_adj_states[7] = 0;
        out_adj_states[8] = 0;
        nAdj = 1;
        for (const auto &m : bfsRes) {
          const int cIdx = internCell(m.rotationIndex, m.x, m.y);
          if (cIdx < 0 || nEdges >= max_edges) {
            return -3;
          }
          out_adj_edge_cell[nEdges++] = cIdx;
        }
        out_adj_offsets[1] = nEdges;
      }
    } else {
      GameState gs{};
      std::memcpy(gs.board, board, sizeof(board));
      gs.level = level;
      gs.lines = lines;
      const Piece *piece = &PIECE_LIST[piece_idx];
      std::vector<FullMovePossibility> initRes;
      std::vector<AdjTimeSimStateSlot> captures;
      fullMoveSearch(gs, piece, timeline, /*dasCharge=*/-1, /*trackInputSequences=*/true, initRes,
                     FullMoveSearchContext(), reaction_time, &captures);
      if (initRes.empty()) {
        *out_num_cells = 0;
        *out_num_early = 0;
        *out_num_adj = 0;
        *out_num_edges = 0;
        return 0;
      }

      std::vector<uint8_t> earlySeen(static_cast<size_t>(max_cells), 0U);
      std::unordered_map<uint64_t, int> phiMap;
      std::vector<AdjTimeSimState> uniquePhis;
      for (size_t i = 0; i < initRes.size(); ++i) {
        if (!captures[i].hasCapture) {
          const int cIdx = internCell(initRes[i].rotationIndex, initRes[i].x, initRes[i].y);
          if (cIdx < 0) {
            return -3;
          }
          if (!earlySeen[static_cast<size_t>(cIdx)]) {
            earlySeen[static_cast<size_t>(cIdx)] = 1U;
            if (nEarly >= max_cells) {
              return -3;
            }
            out_early_cell[nEarly++] = cIdx;
          }
        } else {
          const AdjTimeSimState &cap = captures[i].capture;
          const uint64_t key = packTapPhiKey(cap);
          if (phiMap.find(key) == phiMap.end()) {
            if (static_cast<int>(uniquePhis.size()) >= max_adj) {
              return -3;
            }
            phiMap.emplace(key, static_cast<int>(uniquePhis.size()));
            uniquePhis.push_back(cap);
          }
        }
      }

      for (size_t pi = 0; pi < uniquePhis.size(); ++pi) {
        const AdjTimeSimState &cap = uniquePhis[pi];
        out_adj_states[pi * 9 + 0] = cap.x;
        out_adj_states[pi * 9 + 1] = cap.y;
        out_adj_states[pi * 9 + 2] = cap.rotationIndex;
        out_adj_states[pi * 9 + 3] = cap.frameIndex;
        out_adj_states[pi * 9 + 4] = -1;
        out_adj_states[pi * 9 + 5] = cap.dasButtonHeld;
        out_adj_states[pi * 9 + 6] = cap.isArrContinued ? 1 : 0;
        out_adj_states[pi * 9 + 7] = 0;
        out_adj_states[pi * 9 + 8] = 0;

        FullMoveSearchContext ctx;
        ctx.existingXOffset = cap.x - INITIAL_X;
        ctx.existingYOffset = cap.y - piece->initialY;
        ctx.framesAlreadyElapsed = cap.frameIndex;
        ctx.existingRotation = cap.rotationIndex;
        ctx.isAdjustment = true;
        ctx.isArrContinued = cap.isArrContinued;
        ctx.dasButtonHeld = cap.dasButtonHeld;

        std::vector<FullMovePossibility> adjRes;
        fullMoveSearch(gs, piece, timeline, /*dasCharge=*/-1, /*trackInputSequences=*/false, adjRes,
                       ctx, -1, nullptr);
        for (const auto &m : adjRes) {
          const int cIdx = internCell(m.rotationIndex, m.x, m.y);
          if (cIdx < 0 || nEdges >= max_edges) {
            return -3;
          }
          out_adj_edge_cell[nEdges++] = cIdx;
        }
        out_adj_offsets[pi + 1] = nEdges;
      }
      nAdj = static_cast<int>(uniquePhis.size());
    }

    *out_num_cells = nCells;
    *out_num_early = nEarly;
    *out_num_adj = nAdj;
    *out_num_edges = nEdges;
    return 0;
  } catch (const std::exception &) {
    return -4;
  }
}

// Formats exact stackrabbit.lua wire response for tap mode (dasCharge == -1).
int nn_live_format_tap_response(const uint16_t *rows, int piece_idx, int level, int lines,
                                const char *timeline, int reaction_time, int fixed_level,
                                int has_adj, const int32_t *phi_fields, int has_default,
                                int default_is_early, int def_rot, int def_x, int def_y,
                                const int32_t *piece_choices, char *out_buf, int out_buf_cap,
                                char *err_buf, int err_buf_cap) noexcept {
  try {
    if (rows == nullptr
        || !isValidTimeline(timeline)
        || piece_idx < 0
        || piece_idx >= 7
        || level < 0
        || lines < 0
        || reaction_time < 0
        || piece_choices == nullptr
        || out_buf == nullptr
        || out_buf_cap <= 0) {
      writeErrBuf("nn_live_format_tap_response: invalid arguments", err_buf, err_buf_cap);
      return -1;
    }

    if (reaction_time > 0 && has_adj && phi_fields == nullptr) {
      writeErrBuf("nn_live_format_tap_response: missing phi_fields", err_buf, err_buf_cap);
      return -1;
    }

    const int cd = timelineMinCooldown(timeline);
    unsigned int board[20];
    rowsToUnsignedBoard(rows, board);
    const das::Board20 b20 = das::Board20::fromRows(rows);
    const Piece *piece = &PIECE_LIST[piece_idx];
    const das::PieceDef20 &pDef = das::PIECES_20[piece_idx];
    const int numOrients = pDef.numOrientations;

    if (reaction_time == 0) {
      std::vector<BfsMovePossibility> bfsRes;
      bfsMoveSearch(board, piece, level, cd, cd, /*returnInputSequences=*/true, bfsRes);
      std::string out = "Default:N/A (0 reaction time)";
      for (int np = 0; np < 7; ++np) {
        out.push_back('\n');
        out.push_back(RESPONSE_PIECE_ORDER_STR[np]);
        out.push_back(':');
        if (!piece_choices[np * 5 + 0]) {
          out += "none";
          continue;
        }
        const int rot = piece_choices[np * 5 + 1];
        const int x = piece_choices[np * 5 + 2];
        const int y = piece_choices[np * 5 + 3];
        const BfsMovePossibility *found = nullptr;
        for (const auto &m : bfsRes) {
          if (m.rotationIndex == rot && m.x == x && m.y == y) {
            found = &m;
            break;
          }
        }
        if (found == nullptr) {
          writeErrBuf("Tap move not found in bfsMoveSearch", err_buf, err_buf_cap);
          return -2;
        }
        uint16_t afterRows[20];
        const uint8_t lc = das::applyPlacement20(b20, piece_idx, rot, x, y, afterRows);
        const int nLines = lines + static_cast<int>(lc);
        const int nLevel = computeNextLevel(level, lines, static_cast<int>(lc), fixed_level);
        std::string seq = found->inputSequence;
        appendAreAndLineClearSuffix(piece_idx, y, static_cast<int>(lc), seq);
        out += formatPlacementPayload(normalizeRelRot(rot, 0, numOrients), x - INITIAL_X,
                                      y - pDef.initialY, seq, afterRows, nLevel, nLines, -1);
      }
      return copyStringToBuf(out, out_buf, out_buf_cap);
    }

    if (!has_default) {
      return copyStringToBuf("none", out_buf, out_buf_cap);
    }

    GameState gs{};
    std::memcpy(gs.board, board, sizeof(board));
    gs.level = level;
    gs.lines = lines;
    std::vector<FullMovePossibility> initRes;
    std::vector<AdjTimeSimStateSlot> captures;
    fullMoveSearch(gs, piece, timeline, -1, true, initRes, FullMoveSearchContext(), reaction_time,
                   &captures);

    const FullMovePossibility *defPoss = nullptr;
    for (size_t i = 0; i < initRes.size(); ++i) {
      if (initRes[i].rotationIndex != def_rot || initRes[i].x != def_x || initRes[i].y != def_y) {
        continue;
      }
      if (default_is_early) {
        if (captures[i].hasCapture) {
          continue;
        }
      } else {
        if (!captures[i].hasCapture) {
          continue;
        }
        if (has_adj) {
          const auto &c = captures[i].capture;
          if (c.x != phi_fields[0]
              || c.y != phi_fields[1]
              || c.rotationIndex != phi_fields[2]
              || c.frameIndex != phi_fields[3]
              || c.dasButtonHeld != phi_fields[5]
              || (c.isArrContinued ? 1 : 0) != phi_fields[6]) {
            continue;
          }
        }
      }
      defPoss = &initRes[i];
      break;
    }
    if (defPoss == nullptr) {
      writeErrBuf("Tap default placement not found in fullMoveSearch", err_buf, err_buf_cap);
      return -2;
    }

    std::string out = "Default:";
    std::string defaultPostReactionSeq;
    {
      uint16_t afterRows[20];
      const uint8_t lc = das::applyPlacement20(b20, piece_idx, def_rot, def_x, def_y, afterRows);
      const int nLines = lines + static_cast<int>(lc);
      const int nLevel = computeNextLevel(level, lines, static_cast<int>(lc), fixed_level);
      const int clamped = std::min(reaction_time, static_cast<int>(defPoss->inputSequence.size()));
      const std::string markedSeq = defPoss->inputSequence.substr(0, static_cast<size_t>(clamped))
                                    + "~~"
                                    + defPoss->inputSequence.substr(static_cast<size_t>(clamped));
      if (static_cast<size_t>(reaction_time) < defPoss->inputSequence.size()) {
        defaultPostReactionSeq = defPoss->inputSequence.substr(static_cast<size_t>(reaction_time));
      }
      out +=
          formatPlacementPayload(normalizeRelRot(def_rot, 0, numOrients), def_x - INITIAL_X,
                                 def_y - pDef.initialY, markedSeq, afterRows, nLevel, nLines, -1);
    }

    FullMoveSearchContext adjCtx;
    std::vector<FullMovePossibility> adjRes;
    if (has_adj) {
      adjCtx.existingXOffset = phi_fields[0] - INITIAL_X;
      adjCtx.existingYOffset = phi_fields[1] - piece->initialY;
      adjCtx.framesAlreadyElapsed = phi_fields[3];
      adjCtx.existingRotation = phi_fields[2];
      adjCtx.isAdjustment = true;
      adjCtx.dasButtonHeld = phi_fields[5];
      adjCtx.isArrContinued = (phi_fields[6] != 0);
      fullMoveSearch(gs, piece, timeline, -1, true, adjRes, adjCtx, -1, nullptr);
    }

    const bool canContinue = !defaultPostReactionSeq.empty();
    for (int np = 0; np < 7; ++np) {
      out.push_back('\n');
      out.push_back(RESPONSE_PIECE_ORDER_STR[np]);
      out.push_back(':');
      if (!piece_choices[np * 5 + 0]) {
        out += canContinue ? "continue" : "none";
        continue;
      }
      const int rot = piece_choices[np * 5 + 1];
      const int x = piece_choices[np * 5 + 2];
      const int y = piece_choices[np * 5 + 3];
      const FullMovePossibility *found = nullptr;
      for (const auto &m : adjRes) {
        if (m.rotationIndex == rot && m.x == x && m.y == y) {
          found = &m;
          break;
        }
      }
      if (found == nullptr) {
        writeErrBuf("Tap adjustment placement not found in fullMoveSearch", err_buf, err_buf_cap);
        return -2;
      }
      if (!defaultPostReactionSeq.empty() && found->inputSequence == defaultPostReactionSeq) {
        out += "continue";
      } else {
        uint16_t afterRows[20];
        const uint8_t lc = das::applyPlacement20(b20, piece_idx, rot, x, y, afterRows);
        const int nLines = lines + static_cast<int>(lc);
        const int nLevel = computeNextLevel(level, lines, static_cast<int>(lc), fixed_level);
        out += formatPlacementPayload(normalizeRelRot(rot, adjCtx.existingRotation, numOrients),
                                      x - (INITIAL_X + adjCtx.existingXOffset),
                                      y - (piece->initialY + adjCtx.existingYOffset),
                                      found->inputSequence, afterRows, nLevel, nLines, -1);
      }
    }
    return copyStringToBuf(out, out_buf, out_buf_cap);
  } catch (const std::exception &ex) {
    writeErrBuf(std::string("nn_live_format_tap_response exception: ") + ex.what(), err_buf,
                err_buf_cap);
    return -4;
  }
}

} // extern "C"
