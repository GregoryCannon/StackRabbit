#ifndef DAS_TABLEBASE_SOLVER_20ROW_HPP
#define DAS_TABLEBASE_SOLVER_20ROW_HPP

#include "core_20row.hpp"
#include "nb_macro_graph.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <cerrno>
#include <unistd.h>
#else
#include <fstream>
#include <process.h>
#endif

namespace das {

// Packed 32-bit MPI policy word (49 words = 196 B/board):
//   - Bit 31 == 0, bits 28..30 in [0 .. 4] (in-TB or zero-payoff out-of-TB ply-1 transition):
//       bits  0..27 : childId in [0 .. 268,435,454] (0x0FFFFFFF = out-of-set / top-out)
//       bits 28..30 : linesCleared in [0 .. 4] (mapped through REWARD_NORM_TETRIS[lc])
//   - Bit 31 == 0, bits 28..30 in [5 .. 7] (ply-2 OUT->TB2 re-entry transition):
//       word = ACTION_TB2_BASE + childId2 * 25 + (lc1 * 5 + lc2), childId2 < MAX_OUT_TB2_BOARDS
//   - Bit 31 == 1:
//       * Soft-boundary NNUE mode: terminal fixed-point payoff qFixed >= 0.0 in bits 0..30
//         (round(clamp(qFixed, 0.0, TERMINAL_MAX_PAYOFF) * TERMINAL_PAYOFF_SCALE), scale = 2^20)
//       * Closed-MDP Macro mode (mutually exclusive): ACTION_MACRO_FLAG | edgeIdx in bits 0..30
inline constexpr uint32_t ACTION_TERMINAL_FLAG = 0x80000000U;
inline constexpr uint32_t ACTION_TB2_BASE = 0x50000000U;
inline constexpr uint32_t ACTION_TB2_SLOTS = ACTION_TERMINAL_FLAG - ACTION_TB2_BASE; // 805,306,368
inline constexpr uint32_t TB2_LINE_PAIRS = 25U; // lc1 in [0..4], lc2 in [0..4]
inline constexpr size_t MAX_OUT_TB2_BOARDS =
    static_cast<size_t>(ACTION_TB2_SLOTS / TB2_LINE_PAIRS); // 32,212,254
inline constexpr uint32_t ACTION_CHILD_MASK = 0x0FFFFFFFU;
inline constexpr uint32_t ACTION_OUT_CHILD = 0x0FFFFFFFU;
inline constexpr int ACTION_REWARD_SHIFT = 28;
inline constexpr uint32_t ACTION_REWARD_MASK = 0x7U;
inline constexpr double TERMINAL_PAYOFF_SCALE = 1048576.0; // 2^20
inline constexpr double TERMINAL_MAX_PAYOFF = 2047.0;
inline constexpr size_t STATES_PER_BOARD = static_cast<size_t>(NUM_PIECES);
inline constexpr size_t ACTIONS_PER_BOARD = STATES_PER_BOARD * STATES_PER_BOARD; // 49
inline constexpr size_t NNB_ACTIONS_PER_BOARD = static_cast<size_t>(NUM_PIECES); // 7
inline constexpr size_t NB_DEFAULT_AUTO_DISK_THRESHOLD_BOARDS = 6000000;
inline constexpr size_t NNB_DEFAULT_AUTO_DISK_THRESHOLD_BOARDS = 30000000;

static_assert((ACTION_CHILD_MASK & ACTION_TERMINAL_FLAG) == 0U, "Mask overlap");
static_assert((ACTION_CHILD_MASK >> ACTION_REWARD_SHIFT) == 0U, "Reward shift overlap");
static_assert((4U << ACTION_REWARD_SHIFT) + ACTION_OUT_CHILD < ACTION_TB2_BASE,
              "Ply-1 action range overlaps TB2 action range");
static_assert(static_cast<uint64_t>(ACTION_TB2_BASE)
                      + (static_cast<uint64_t>(MAX_OUT_TB2_BOARDS) - 1ULL) * TB2_LINE_PAIRS
                      + (TB2_LINE_PAIRS - 1ULL)
                  < static_cast<uint64_t>(ACTION_TERMINAL_FLAG),
              "TB2 action range overlaps terminal flag");
static_assert(static_cast<uint64_t>(TERMINAL_MAX_PAYOFF *TERMINAL_PAYOFF_SCALE) <= 0x7FFFFFFFULL,
              "Fixed-point terminal payoff overflow");

constexpr bool isTerminalPayoff(uint32_t packed) noexcept {
  return (packed & ACTION_TERMINAL_FLAG) != 0U;
}

constexpr bool isTb2PolicyAction(uint32_t packed) noexcept {
  return !isTerminalPayoff(packed) && packed >= ACTION_TB2_BASE;
}

constexpr uint32_t packTb2PolicyAction(uint32_t childId2, uint8_t lc1, uint8_t lc2) noexcept {
  assert(lc1 <= 4U && lc2 <= 4U);
  assert(static_cast<size_t>(childId2) < MAX_OUT_TB2_BOARDS);
  return ACTION_TB2_BASE
         + childId2 * TB2_LINE_PAIRS
         + static_cast<uint32_t>(lc1) * 5U
         + static_cast<uint32_t>(lc2);
}

constexpr void unpackTb2PolicyAction(uint32_t packed, uint32_t &childId2, uint8_t &lc1,
                                     uint8_t &lc2) noexcept {
  assert(isTb2PolicyAction(packed));
  const uint32_t code = packed - ACTION_TB2_BASE;
  childId2 = code / TB2_LINE_PAIRS;
  const uint32_t rem = code % TB2_LINE_PAIRS;
  lc1 = static_cast<uint8_t>(rem / 5U);
  lc2 = static_cast<uint8_t>(rem % 5U);
}

constexpr uint32_t packPolicyAction(uint32_t childId, uint8_t linesCleared) noexcept {
  assert(linesCleared <= 4U);
  assert(childId == INVALID_BOARD_ID || childId < ACTION_OUT_CHILD);
  const uint32_t packedChild = (childId == INVALID_BOARD_ID) ? ACTION_OUT_CHILD : childId;
  return (static_cast<uint32_t>(linesCleared) << ACTION_REWARD_SHIFT) | packedChild;
}

inline uint32_t packTerminalPayoff(double qFixed) noexcept {
  const double clamped = std::isfinite(qFixed) ? std::clamp(qFixed, 0.0, TERMINAL_MAX_PAYOFF) : 0.0;
  const uint32_t fixed = static_cast<uint32_t>(std::llround(clamped * TERMINAL_PAYOFF_SCALE));
  return ACTION_TERMINAL_FLAG | (fixed & ~ACTION_TERMINAL_FLAG);
}

constexpr double unpackTerminalPayoff(uint32_t packed) noexcept {
  return static_cast<double>(packed & ~ACTION_TERMINAL_FLAG) / TERMINAL_PAYOFF_SCALE;
}

constexpr uint32_t unpackPolicyChild(uint32_t packed) noexcept {
  assert(!isTb2PolicyAction(packed));
  if (isTerminalPayoff(packed) || isTb2PolicyAction(packed)) {
    return INVALID_BOARD_ID;
  }
  const uint32_t raw = packed & ACTION_CHILD_MASK;
  return (raw == ACTION_OUT_CHILD) ? INVALID_BOARD_ID : raw;
}

constexpr uint8_t unpackPolicyLines(uint32_t packed) noexcept {
  assert(!isTerminalPayoff(packed));
  assert(!isTb2PolicyAction(packed));
  return static_cast<uint8_t>((packed >> ACTION_REWARD_SHIFT) & ACTION_REWARD_MASK);
}

// Closed-MDP Macro policy action encoding (mutually exclusive with soft-boundary NNUE):
// Bit 31 (ACTION_MACRO_FLAG == ACTION_TERMINAL_FLAG) encodes a MacroGraph edge index in
// [0 .. ACTION_MACRO_EDGE_MASK].
inline constexpr uint32_t ACTION_MACRO_FLAG = ACTION_TERMINAL_FLAG;
inline constexpr uint32_t ACTION_MACRO_EDGE_MASK = ~ACTION_MACRO_FLAG;

constexpr bool isMacroPolicyAction(uint32_t packed) noexcept {
  return (packed & ACTION_MACRO_FLAG) != 0U;
}

constexpr uint32_t packMacroPolicyAction(uint32_t edgeIdx) noexcept {
  assert(edgeIdx <= ACTION_MACRO_EDGE_MASK);
  return ACTION_MACRO_FLAG | (edgeIdx & ACTION_MACRO_EDGE_MASK);
}

constexpr uint32_t unpackMacroEdgeIdx(uint32_t packed) noexcept {
  assert(isMacroPolicyAction(packed));
  return packed & ACTION_MACRO_EDGE_MASK;
}

// Closed-MDP macro-transition inputs for solve20MPI (mutually exclusive with soft-boundary NNUE).
struct MacroClosedMdpCtx20 {
  const macro::MacroGraph *graph = nullptr;
  std::vector<const macro::MacroRolloutLayer *> layers;
  std::vector<const macro::MacroRolloutLayer *> evalLayers; // Optional independent Double-Q layers
  bool allOutOnly = true;          // true = Opt 1 (allOut only), false = Opt 2 (TB-competitive)
  double macroMargin = 0.0;        // Non-negative margin subtracted from E[V_macro(b'')]
  bool allowGammaOverride = false; // Opt-in PerLine re-discount of SRMRO002 to solve gamma
};

// Default hard-boundary evaluator (zero continuation outside the tablebase).
struct NoOpBoundaryEval20 {
  static constexpr bool enabled = false;
  void evalRow(const uint16_t /*afterRows*/[BOARD_ROWS],
               double /*outCont*/[NUM_PIECES]) const noexcept {}
};

// Default hard-boundary evaluator for No-Next-Box stationary solves (zero continuation outside TB).
struct NoOpNnbBoundaryEval20 {
  static constexpr bool enabled = false;
  void evalScaledNonNeg(const uint16_t /*afterRows*/[BOARD_ROWS],
                        double /*outVals*/[NUM_PIECES]) const noexcept {}
  double margin() const noexcept { return 0.0; }
};

enum class PolicyCacheMode {
  Auto,
  Ram,
  Disk,
};

constexpr const char *policyCacheModeName(PolicyCacheMode mode) noexcept {
  switch (mode) {
  case PolicyCacheMode::Ram:
    return "ram";
  case PolicyCacheMode::Disk:
    return "disk";
  case PolicyCacheMode::Auto:
  default:
    return "auto";
  }
}

constexpr bool parsePolicyCacheMode(std::string_view s, PolicyCacheMode &out) noexcept {
  if (s == "auto") {
    out = PolicyCacheMode::Auto;
    return true;
  }
  if (s == "ram") {
    out = PolicyCacheMode::Ram;
    return true;
  }
  if (s == "disk") {
    out = PolicyCacheMode::Disk;
    return true;
  }
  return false;
}

namespace detail {

using TransitionProbMatrix = std::array<std::array<double, NUM_PIECES>, NUM_PIECES>;

inline TransitionProbMatrix buildTransitionProbMatrix(RngMode mode) noexcept {
  TransitionProbMatrix mat{};
  for (int c = 0; c < NUM_PIECES; ++c) {
    for (int n = 0; n < NUM_PIECES; ++n) {
      mat[static_cast<size_t>(c)][static_cast<size_t>(n)] = pieceTransitionProb(mode, c, n);
    }
  }
  return mat;
}

// Per-worker direct-mapped cache for out-of-TB boundary NN evaluations keyed by BoardKey.
// Stores exact double continuations so cache hits match misses bit-for-bit (preserving 1T == MT,
// Ram == Disk, and Soft-MC parity). Freed immediately after outer iteration 1.
class SoftBoundaryCache20 {
public:
  static constexpr size_t NUM_SLOTS =
      262144; // ~18.9 MB/worker, freed immediately after outer iter 1
  static constexpr size_t MASK = NUM_SLOTS - 1;
  static_assert(NUM_SLOTS > 0 && (NUM_SLOTS & (NUM_SLOTS - 1)) == 0,
                "SoftBoundaryCache20::NUM_SLOTS must be a power of two");

  struct Entry {
    BoardKey key = EMPTY_KEY;
    double cont[NUM_PIECES] = {};
  };

  SoftBoundaryCache20() : slots_(NUM_SLOTS) {}

  void clear() noexcept {
    for (auto &e : slots_) {
      e.key = EMPTY_KEY;
    }
  }

  bool lookup(BoardKey key, double outCont[NUM_PIECES]) const noexcept {
    const Entry &e = slots_[static_cast<size_t>(hashBoardKeySlot(key)) & MASK];
    if (e.key != key) {
      return false;
    }
    for (int n = 0; n < NUM_PIECES; ++n) {
      outCont[n] = e.cont[n];
    }
    return true;
  }

  void store(BoardKey key, const double cont[NUM_PIECES]) noexcept {
    Entry &e = slots_[static_cast<size_t>(hashBoardKeySlot(key)) & MASK];
    e.key = key;
    for (int n = 0; n < NUM_PIECES; ++n) {
      e.cont[n] = cont[n];
    }
  }

private:
  std::vector<Entry> slots_;
};

// Evaluates exact ply-2 continuation r(lc2) + d(lc2) * E_{n'|nextPiece}[V(childId2, n')].
inline double evalTb2Cont20(uint32_t childId2, uint8_t lc2, int nextPiece, const double *vCurPtr,
                            const TransitionProbMatrix &transProb,
                            const StepDiscountTable20 &disc) noexcept {
  const double *row2 = &vCurPtr[static_cast<size_t>(childId2) * STATES_PER_BOARD];
  const auto &probs2 = transProb[static_cast<size_t>(nextPiece)];
  double expV2 = 0.0;
  for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
    expV2 += probs2[static_cast<size_t>(n2)] * row2[n2];
  }
  return REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * expV2;
}

// Evaluates a packed ply-2 OUT->TB2 policy word under vCurPtr.
inline double evalPackedTb2Action20(uint32_t packed, int nextPiece, const double *vCurPtr,
                                    const TransitionProbMatrix &transProb,
                                    const StepDiscountTable20 &disc) noexcept {
  uint32_t cid2 = 0;
  uint8_t lc1 = 0;
  uint8_t lc2 = 0;
  unpackTb2PolicyAction(packed, cid2, lc1, lc2);
  return REWARD_NORM_TETRIS[lc1]
         + disc.f[lc1] * evalTb2Cont20(cid2, lc2, nextPiece, vCurPtr, transProb, disc);
}

// Per-worker direct-mapped cache for ply-2 OUT->TB2 re-entry queries keyed by out-of-TB BoardKey.
// Cleared before every full TB2 refresh sweep since entries depend on current vCur.
class OutTb2Cache20 {
public:
  static constexpr size_t NUM_SLOTS = 262144; // 28 MiB/worker
  static constexpr size_t MASK = NUM_SLOTS - 1;
  static constexpr size_t RAW_SLOTS = 16384; // ~2 MiB/worker, lazily allocated on first !fitsKey
  static constexpr size_t RAW_MASK = RAW_SLOTS - 1;
  static_assert(NUM_SLOTS > 0 && (NUM_SLOTS & (NUM_SLOTS - 1)) == 0,
                "OutTb2Cache20::NUM_SLOTS must be a power of two");
  static_assert(RAW_SLOTS > 0 && (RAW_SLOTS & (RAW_SLOTS - 1)) == 0,
                "OutTb2Cache20::RAW_SLOTS must be a power of two");

  struct Result {
    double bestQ2[NUM_PIECES] = {};
    uint32_t bestChild2[NUM_PIECES] = {};
    uint8_t bestLc2[NUM_PIECES] = {};
  };

  struct Entry {
    BoardKey key = EMPTY_KEY;
    Result res{};
  };

  struct RawEntry {
    RawBoard25 board{};
    uint8_t occupied = 0U;
    Result res{};
  };

  OutTb2Cache20() : slots_(NUM_SLOTS) {}

  void clear() noexcept {
    for (auto &e : slots_) {
      e.key = EMPTY_KEY;
    }
    if (rawSlots_) {
      for (size_t i = 0; i < RAW_SLOTS; ++i) {
        rawSlots_[i].occupied = 0U;
      }
    }
  }

  bool lookup(BoardKey key, Result &out) const noexcept {
    const Entry &e = slots_[static_cast<size_t>(hashBoardKeySlot(key)) & MASK];
    if (e.key != key) {
      return false;
    }
    out = e.res;
    return true;
  }

  void store(BoardKey key, const Result &res) noexcept {
    Entry &e = slots_[static_cast<size_t>(hashBoardKeySlot(key)) & MASK];
    e.key = key;
    e.res = res;
  }

  bool lookupRaw(const RawBoard25 &board, Result &out) const noexcept {
    if (!rawSlots_) {
      return false;
    }
    const RawEntry &e = rawSlots_[static_cast<size_t>(hashRawBoard25(board)) & RAW_MASK];
    if (e.occupied == 0U || e.board != board) {
      return false;
    }
    out = e.res;
    return true;
  }

  void storeRaw(const RawBoard25 &board, const Result &res) noexcept {
    if (!rawSlots_) {
      if (rawAllocFailed_) {
        return;
      }
      rawSlots_.reset(new (std::nothrow) RawEntry[RAW_SLOTS]());
      if (!rawSlots_) {
        rawAllocFailed_ = true;
        return;
      }
    }
    RawEntry &e = rawSlots_[static_cast<size_t>(hashRawBoard25(board)) & RAW_MASK];
    e.board = board;
    e.occupied = 1U;
    e.res = res;
  }

private:
  std::vector<Entry> slots_;
  std::unique_ptr<RawEntry[]> rawSlots_;
  bool rawAllocFailed_ = false;
};

// Precomputed 16-byte-aligned vertical column spans for each (piece, rotation) used by
// computeSurfHolesLc0. Every NES tetromino has vertically contiguous cells in every touched column.
struct alignas(16) PieceColSpan20 {
  uint8_t numCols = 0;
  int8_t dx[4] = {};
  int8_t minDy[4] = {};
  int8_t maxDy[4] = {};
  uint8_t pad[3] = {};
};
static_assert(sizeof(PieceColSpan20) == 16, "PieceColSpan20 must be 16 bytes for shift indexing");

struct PieceColSpanTable20 {
  PieceColSpan20 spans[NUM_PIECES][4] = {};
  bool allContiguous = true;
};

constexpr PieceColSpanTable20 buildPieceColSpanTable20() noexcept {
  PieceColSpanTable20 t{};
  for (int p = 0; p < NUM_PIECES; ++p) {
    for (int r = 0; r < PIECES_20[p].numOrientations; ++r) {
      PieceColSpan20 &sp = t.spans[p][r];
      int minRowForCol[BOARD_WIDTH] = {};
      int maxRowForCol[BOARD_WIDTH] = {};
      int cellCountForCol[BOARD_WIDTH] = {};
      for (int col = 0; col < BOARD_WIDTH; ++col) {
        minRowForCol[col] = 99;
        maxRowForCol[col] = -99;
        cellCountForCol[col] = 0;
      }
      // Extract cells at x = 4 (board center, zero clipping).
      const uint64_t pm = detail::PIECE_MASK_64.mask[p][r][4 + detail::PIECE_MASK_X_OFFSET];
      for (int dy = 0; dy < 4; ++dy) {
        const uint16_t rowBits = static_cast<uint16_t>((pm >> (dy * 16)) & FULL_ROW_MASK);
        for (int col = 0; col < BOARD_WIDTH; ++col) {
          if ((rowBits & (1U << (BOARD_WIDTH - 1 - col))) != 0U) {
            if (dy < minRowForCol[col])
              minRowForCol[col] = dy;
            if (dy > maxRowForCol[col])
              maxRowForCol[col] = dy;
            cellCountForCol[col]++;
          }
        }
      }
      for (int col = 0; col < BOARD_WIDTH; ++col) {
        if (cellCountForCol[col] > 0) {
          if (cellCountForCol[col] != (maxRowForCol[col] - minRowForCol[col] + 1)
              || sp.numCols >= 4) {
            t.allContiguous = false;
          } else {
            sp.dx[sp.numCols] = static_cast<int8_t>(col - 4);
            sp.minDy[sp.numCols] = static_cast<int8_t>(minRowForCol[col]);
            sp.maxDy[sp.numCols] = static_cast<int8_t>(maxRowForCol[col]);
            sp.numCols++;
          }
        }
      }
    }
  }
  return t;
}

inline constexpr PieceColSpanTable20 PIECE_COL_SPANS_20 = buildPieceColSpanTable20();
static_assert(PIECE_COL_SPANS_20.allContiguous,
              "All NES tetrominoes must be vertically contiguous in every touched column");

// Pre-unpacked surface + hole count for a base BoardKey (amortized across all placements on that
// board).
struct BoardSurfHoles20 {
  uint64_t surfBits50 = 0;
  uint8_t topRow[BOARD_WIDTH] = {}; // BOARD_ROWS - surface[c], in [0..BOARD_ROWS]
  int numHoles = 0;

  void init(BoardKey k) noexcept {
    surfBits50 = k.lo & ((1ULL << 50) - 1ULL);
    uint64_t s = surfBits50;
    for (int c = 0; c < BOARD_WIDTH; ++c) {
      topRow[c] = static_cast<uint8_t>(BOARD_ROWS - static_cast<int>(s & 0x1FULL));
      s >>= 5;
    }
    numHoles = static_cast<int>((k.lo >> 50) & 0xFULL);
  }

  void initFromBoard(const Board20 &b) noexcept {
    uint64_t surf = 0;
    for (int c = 0; c < BOARD_WIDTH; ++c) {
      const uint64_t h = static_cast<uint64_t>(b.surface[c]);
      surf |= h << (c * 5);
      topRow[c] = static_cast<uint8_t>(BOARD_ROWS - b.surface[c]);
    }
    surfBits50 = surf;
    numHoles = static_cast<int>(b.numHoles);
  }
};

enum class SurfHolesLc0Status : uint8_t {
  FastLc0 = 0,       // lc == 0 and fits <= KEY_MAX_HOLES; outSurfHoles54 populated
  OverflowHoles = 1, // lc == 0 and resulting holes > KEY_MAX_HOLES (guaranteed !fitsKey)
  Fallback = 2,      // lc > 0, clipped, overlapping, or out-of-bounds: use apply+encode
};

// Exact fast path for computing the 54-bit (surface[0..9], numHoles) prefix of a post-placement
// BoardKey without copying or scanning the 20-row board when lc == 0.
inline SurfHolesLc0Status computeSurfHolesLc0(const Board20 &board, const BoardSurfHoles20 &base,
                                              int pieceIdx, int rot, int x, int y,
                                              uint64_t &outSurfHoles54) noexcept {
  const int xIdx = x + detail::PIECE_MASK_X_OFFSET;
  if (pieceIdx < 0
      || pieceIdx >= NUM_PIECES
      || rot < 0
      || rot >= PIECES_20[pieceIdx].numOrientations
      || y < -2
      || y > BOARD_ROWS - 2
      || xIdx < 0
      || xIdx >= detail::PIECE_MASK_X_COUNT) {
    return SurfHolesLc0Status::Fallback;
  }
  const uint64_t pieceMask = detail::PIECE_MASK_64.mask[pieceIdx][rot][xIdx];
  uint64_t board4;
  std::memcpy(&board4, &board.paddedRows[y + 2], sizeof(uint64_t));
  if ((board4 & pieceMask) != 0ULL) {
    return SurfHolesLc0Status::Fallback;
  }
  const uint64_t stamped = board4 | pieceMask;
  const uint64_t fullMask = (stamped + 0x0001000100010001ULL) & 0x0400040004000400ULL;
  if (fullMask != 0ULL) {
    return SurfHolesLc0Status::Fallback;
  }

  const PieceColSpan20 &sp = PIECE_COL_SPANS_20.spans[pieceIdx][rot];
  uint64_t surf = base.surfBits50;
  int newHoles = base.numHoles;
  for (int i = 0; i < sp.numCols; ++i) {
    const int c = x + sp.dx[i];
    const int rMin = y + sp.minDy[i];
    const int rMax = y + sp.maxDy[i];
    if (c < 0 || c >= BOARD_WIDTH || rMin < 0 || rMax >= BOARD_ROWS) {
      return SurfHolesLc0Status::Fallback;
    }
    const int oldTop = base.topRow[c];
    if (rMin < oldTop) {
      if (rMax >= oldTop) {
        return SurfHolesLc0Status::Fallback;
      }
      const uint64_t newH = static_cast<uint64_t>(BOARD_ROWS - rMin);
      const int shift = c * 5;
      surf = (surf & ~(0x1FULL << shift)) | (newH << shift);
      newHoles += (oldTop - 1 - rMax);
    } else {
      // Piece tucked strictly below oldTop (non-overlapping, so every cell fills an existing hole).
      if (rMin == oldTop) {
        return SurfHolesLc0Status::Fallback;
      }
      newHoles -= (rMax - rMin + 1);
    }
  }
  if (newHoles < 0) {
    return SurfHolesLc0Status::Fallback;
  }
  if (newHoles > KEY_MAX_HOLES) {
    return SurfHolesLc0Status::OverflowHoles;
  }
  outSurfHoles54 = surf | (static_cast<uint64_t>(newHoles) << 50);
  return SurfHolesLc0Status::FastLc0;
}

// Streams placements in exact order through a 6-deep L1-prefetched (surface, numHoles) Bloom
// filter. Invokes `onHit(lc, cid)` for every placement that passes Bloom and hits `index`,
// `onRejectedLc0()` for Bloom/overflow-rejected lc==0 exits, and `onMiss(lc)` for all other
// out-of-TB placements.
template <typename OnHitFn, typename OnMissFn, typename OnRejectedLc0Fn>
inline void
forEachBloomFilteredPlacement20(const Board20 &board, const BoardSurfHoles20 &baseSurf,
                                int pieceIdx, const PlacementList &pl, const FlatBoardIndex &index,
                                uint16_t scratchRows[BOARD_ROWS], OnHitFn &&onHit,
                                OnMissFn &&onMiss, OnRejectedLc0Fn &&onRejectedLc0) noexcept {
  constexpr int PREFETCH_DIST = 6;
  constexpr int RING_SIZE = 8; // Power-of-2 >= PREFETCH_DIST + 1
  constexpr int RING_MASK = RING_SIZE - 1;
  uint64_t ringHash[RING_SIZE];
  SurfHolesLc0Status ringState[RING_SIZE];

  auto prep = [&](int idx) noexcept {
    const CompactPlacement &p = pl.data[idx];
    const int slot = idx & RING_MASK;
    uint64_t sh54 = 0;
    const SurfHolesLc0Status st =
        computeSurfHolesLc0(board, baseSurf, pieceIdx, p.rot, p.x, p.y, sh54);
    ringState[slot] = st;
    if (st == SurfHolesLc0Status::FastLc0) {
      const uint64_t h = FlatBoardIndex::hashSurfHoles54(sh54);
      ringHash[slot] = h;
      index.prefetchSurfHolesHash(h);
    }
  };

  const int count = pl.count;
  const int primeEnd = std::min(count, PREFETCH_DIST);
  for (int m = 0; m < primeEnd; ++m) {
    prep(m);
  }
  for (int m = 0; m < count; ++m) {
    if (m + PREFETCH_DIST < count) {
      prep(m + PREFETCH_DIST);
    }
    const int slot = m & RING_MASK;
    const SurfHolesLc0Status st = ringState[slot];
    if (st == SurfHolesLc0Status::OverflowHoles) {
      onRejectedLc0();
      continue;
    }
    if (st == SurfHolesLc0Status::FastLc0 && !index.mayContainSurfHolesHash(ringHash[slot])) {
      onRejectedLc0();
      continue;
    }
    const CompactPlacement &p = pl.data[m];
    const uint8_t lc = applyPlacement20(board, pieceIdx, p.rot, p.x, p.y, scratchRows);
    const int sr =
        (lc == 0)
            ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;
    BoardKey afterKey;
    uint32_t cid = INVALID_BOARD_ID;
    if (encodeBoardKey(scratchRows, afterKey, sr)) {
      if (st == SurfHolesLc0Status::FastLc0 || index.mayContainSurfHoles(afterKey)) {
        cid = index.find(afterKey);
      }
    }
    if (cid != INVALID_BOARD_ID) {
      onHit(lc, cid);
    } else {
      onMiss(lc);
    }
  }
}

// Exact necessary condition for a single tetromino placement on `b` to reach a BoardKey-encodable
// (<= 9 holes) board: either numHoles <= 13 (tucking up to 4 cells with lc == 0 can reach <= 9),
// or at least one row has >= 6 filled cells so a 4-cell tetromino can complete a line clear.
inline bool canPly2ReachFitsKey(const Board20 &b) noexcept {
  if (static_cast<int>(b.numHoles) <= KEY_MAX_HOLES + 4) {
    return true;
  }
  const uint16_t *rows = b.rows();
  for (int r = static_cast<int>(b.topNonEmptyRow); r < BOARD_ROWS; ++r) {
    if (__builtin_popcount(static_cast<uint32_t>(rows[r]) & FULL_ROW_MASK) >= 6) {
      return true;
    }
  }
  return false;
}

// Computes exact best ply-2 in-TB re-entry for every nextPiece n in [0..6] from an out-of-TB
// board `afterRows`. Pure deterministic function of (afterRows, index, vCur). Uses a 6-deep
// prefetch ring buffer over the cache-resident (surface, numHoles) Bloom filter to reject ~99% of
// misses before encoding full keys or probing FlatBoardIndex, preserving exact placement order for
// bit-identical tie breaking across threads.
inline void evalOutTb2ForBoard20(const uint16_t afterRows[BOARD_ROWS], int gravity,
                                 InputSpeed inputSpeed, const FlatBoardIndex &index,
                                 const double *vCurPtr, const TransitionProbMatrix &transProb,
                                 const StepDiscountTable20 &disc, PlacementList &pl2,
                                 OutTb2Cache20::Result &out) noexcept {
  for (int n = 0; n < NUM_PIECES; ++n) {
    out.bestQ2[n] = -1.0;
    out.bestChild2[n] = INVALID_BOARD_ID;
    out.bestLc2[n] = 0;
  }
  const Board20 bAfter = Board20::fromRows(afterRows);
  if (!canPly2ReachFitsKey(bAfter)) {
    return;
  }
  const TuckSetupInfo tucksAfter = computeTuckSetupInfo(bAfter);
  BoardSurfHoles20 baseAfter{};
  baseAfter.initFromBoard(bAfter);
  uint16_t after2[BOARD_ROWS];

  for (int n = 0; n < NUM_PIECES; ++n) {
    findPlacements(bAfter, tucksAfter, n, gravity, pl2, inputSpeed);
    double bestQ = -1.0;
    uint32_t bestCid = INVALID_BOARD_ID;
    uint8_t bestLc = 0;

    forEachBloomFilteredPlacement20(
        bAfter, baseAfter, n, pl2, index, after2,
        [&](uint8_t lc2, uint32_t cid2) noexcept {
          const double q2 = evalTb2Cont20(cid2, lc2, n, vCurPtr, transProb, disc);
          if (bestCid == INVALID_BOARD_ID || q2 > bestQ) {
            bestQ = q2;
            bestCid = cid2;
            bestLc = lc2;
          }
        },
        [](uint8_t) noexcept {}, []() noexcept {});

    out.bestQ2[n] = bestQ;
    out.bestChild2[n] = bestCid;
    out.bestLc2[n] = bestLc;
  }
}

// Sequential chunked storage for N * wordsPerBoard packed uint32_t words (49 words = 196 B/board
// for NB V(b, c) MPI policy, bestOutStore, & bestTb2Store; 7 words = 28 B/board for NNB V(b, prev)
// policy & bestOutStore; 7 * K * 7 words/board for V_RT(b, c, d) MPI policy).
// Supports RAM or auto-unlinked 64-bit SSD temp files.
class PolicyActionStore20 {
public:
  static constexpr size_t CHUNK_BOARDS = 65536; // 65,536 boards per sequential I/O chunk

#ifndef _WIN32
  static_assert(sizeof(off_t) >= 8, "64-bit off_t required for >4 GB policy cache files");
#else
  static_assert(sizeof(std::streamoff) >= 8, "64-bit streamoff required");
#endif

  PolicyActionStore20() = default;
  PolicyActionStore20(const PolicyActionStore20 &) = delete;
  PolicyActionStore20 &operator=(const PolicyActionStore20 &) = delete;
  ~PolicyActionStore20() { close(); }

  bool init(size_t numBoards, bool useDisk, std::string *errOut = nullptr,
            size_t wordsPerBoard = ACTIONS_PER_BOARD) {
    close();
    numBoards_ = numBoards;
    useDisk_ = useDisk;
    wordsPerBoard_ = wordsPerBoard;
    if (numBoards_ == 0) {
      return true;
    }
    if (!useDisk_) {
      if (numBoards_ > std::numeric_limits<size_t>::max() / wordsPerBoard_) {
        if (errOut)
          *errOut = "PolicyActionStore20 RAM allocation overflow";
        return false;
      }
      ramBuf_.assign(numBoards_ * wordsPerBoard_, packPolicyAction(INVALID_BOARD_ID, 0));
      return true;
    }

    const size_t chunkElems = std::min(numBoards_, CHUNK_BOARDS) * wordsPerBoard_;
    ioBuf_.assign(chunkElems, 0U);

    std::error_code ec;
    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path(ec);
    const std::filesystem::path dir = ec ? std::filesystem::path(".") : tmpDir;

#ifndef _WIN32
    std::string tmpl = (dir / "sr_das_policy_XXXXXX").string();
    std::vector<char> pathBuf(tmpl.begin(), tmpl.end());
    pathBuf.push_back('\0');
    fd_ = ::mkstemp(pathBuf.data());
    if (fd_ < 0) {
      if (errOut) {
        *errOut = "Failed to create temporary policy cache file in "
                  + dir.string()
                  + ": "
                  + std::strerror(errno);
      }
      close();
      return false;
    }
    if (::unlink(pathBuf.data()) != 0) {
      tempPath_ = std::filesystem::path(pathBuf.data());
    }
#else
    static std::atomic<uint64_t> uniqueSeq{0};
    const uint64_t seq = uniqueSeq.fetch_add(1, std::memory_order_relaxed);
    tempPath_ =
        dir / ("sr_das_policy_" + std::to_string(::_getpid()) + "_" + std::to_string(seq) + ".tmp");
    stream_.open(tempPath_, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
    if (!stream_) {
      if (errOut)
        *errOut = "Failed to create temporary policy cache file: " + tempPath_.string();
      close();
      return false;
    }
#endif
    return true;
  }

  void close() noexcept {
#ifndef _WIN32
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
#else
    if (stream_.is_open()) {
      stream_.close();
    }
#endif
    if (!tempPath_.empty()) {
      std::error_code ec;
      std::filesystem::remove(tempPath_, ec);
      tempPath_.clear();
    }
    std::vector<uint32_t>().swap(ramBuf_);
    std::vector<uint32_t>().swap(ioBuf_);
    numBoards_ = 0;
    useDisk_ = false;
  }

  bool isDisk() const noexcept { return useDisk_; }

  uint32_t *beginWriteChunk(size_t chunkBegin, size_t chunkCount) noexcept {
    assert(chunkBegin + chunkCount <= numBoards_);
    (void)chunkCount;
    if (!useDisk_) {
      return ramBuf_.data() + chunkBegin * wordsPerBoard_;
    }
    assert(chunkCount <= CHUNK_BOARDS);
    return ioBuf_.data();
  }

  // Loads an existing chunk for in-place read-modify-write; pair with finishWriteChunk().
  uint32_t *beginModifyChunk(size_t chunkBegin, size_t chunkCount, std::string *errOut = nullptr) {
    assert(chunkBegin + chunkCount <= numBoards_);
    if (!useDisk_) {
      return ramBuf_.data() + chunkBegin * wordsPerBoard_;
    }
    if (chunkCount == 0) {
      return ioBuf_.data();
    }
    assert(chunkCount <= CHUNK_BOARDS);
    if (!readBytesAt(ioBuf_.data(), chunkBytes(chunkCount), boardByteOffset(chunkBegin), errOut)) {
      return nullptr;
    }
    return ioBuf_.data();
  }

  bool finishWriteChunk(size_t chunkBegin, size_t chunkCount, std::string *errOut = nullptr) {
    assert(chunkBegin + chunkCount <= numBoards_);
    if (!useDisk_ || chunkCount == 0) {
      return true;
    }
    return writeBytesAt(ioBuf_.data(), chunkBytes(chunkCount), boardByteOffset(chunkBegin), errOut);
  }

  const uint32_t *readChunk(size_t chunkBegin, size_t chunkCount, std::string *errOut = nullptr) {
    assert(chunkBegin + chunkCount <= numBoards_);
    if (!useDisk_) {
      return ramBuf_.data() + chunkBegin * wordsPerBoard_;
    }
    if (chunkCount == 0) {
      return ioBuf_.data();
    }
    assert(chunkCount <= CHUNK_BOARDS);
    if (!readBytesAt(ioBuf_.data(), chunkBytes(chunkCount), boardByteOffset(chunkBegin), errOut)) {
      return nullptr;
    }
    return ioBuf_.data();
  }

private:
  size_t numBoards_ = 0;
  size_t wordsPerBoard_ = ACTIONS_PER_BOARD;
  bool useDisk_ = false;
  std::vector<uint32_t> ramBuf_;
  std::vector<uint32_t> ioBuf_;
  std::filesystem::path tempPath_;
#ifndef _WIN32
  int fd_ = -1;
#else
  std::fstream stream_;
#endif

  size_t chunkBytes(size_t boards) const noexcept {
    return boards * wordsPerBoard_ * sizeof(uint32_t);
  }
  uint64_t boardByteOffset(size_t chunkBegin) const noexcept {
    return static_cast<uint64_t>(chunkBegin) * wordsPerBoard_ * sizeof(uint32_t);
  }

  bool writeBytesAt(const void *src, size_t nBytes, uint64_t offset, std::string *errOut) {
#ifndef _WIN32
    const auto *ptr = static_cast<const uint8_t *>(src);
    size_t done = 0;
    while (done < nBytes) {
      const ssize_t w = ::pwrite(fd_, ptr + done, nBytes - done,
                                 static_cast<off_t>(offset + static_cast<uint64_t>(done)));
      if (w < 0) {
        if (errno == EINTR)
          continue;
        if (errOut)
          *errOut = std::string("pwrite failed: ") + std::strerror(errno);
        return false;
      }
      done += static_cast<size_t>(w);
    }
    return true;
#else
    stream_.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
    stream_.write(static_cast<const char *>(src), static_cast<std::streamsize>(nBytes));
    if (!stream_.good()) {
      if (errOut)
        *errOut = "write failed on temporary policy cache";
      return false;
    }
    return true;
#endif
  }

  bool readBytesAt(void *dst, size_t nBytes, uint64_t offset, std::string *errOut) {
#ifndef _WIN32
    auto *ptr = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < nBytes) {
      const ssize_t r = ::pread(fd_, ptr + done, nBytes - done,
                                static_cast<off_t>(offset + static_cast<uint64_t>(done)));
      if (r < 0) {
        if (errno == EINTR)
          continue;
        if (errOut)
          *errOut = std::string("pread failed: ") + std::strerror(errno);
        return false;
      }
      if (r == 0) {
        if (errOut)
          *errOut = "Unexpected EOF reading temporary policy cache";
        return false;
      }
      done += static_cast<size_t>(r);
    }
    return true;
#else
    stream_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    stream_.read(static_cast<char *>(dst), static_cast<std::streamsize>(nBytes));
    if (!stream_.good()) {
      if (errOut)
        *errOut = "read failed on temporary policy cache";
      return false;
    }
    return true;
#endif
  }
};

struct OutTb2BackupCtx20 {
  bool enabled = false;
  bool refresh = false;
  OutTb2Cache20 *cache = nullptr;
  const uint32_t *bestRead = nullptr;
  uint32_t *bestWrite = nullptr;
  PlacementList *pl2 = nullptr;
};

struct OutTb2SweepCtx20 {
  bool enabled = false;
  bool refresh = false;
  std::vector<OutTb2Cache20> *caches = nullptr;
  PolicyActionStore20 *bestStore = nullptr; // Null if not yet populated on non-refresh sweeps
};

struct MacroBackupCtx20 {
  const macro::MacroGraph *graph = nullptr;
  const double *vMacroEp = nullptr;
  bool allOutOnly = true;
  double macroMargin = 0.0;
};

struct BestPerNextPiece20 {
  double q[NUM_PIECES];
  uint32_t act[NUM_PIECES];
  bool have[NUM_PIECES];

  void reset(uint32_t emptyAct) noexcept {
    for (int n = 0; n < NUM_PIECES; ++n) {
      q[n] = -1.0;
      act[n] = emptyAct;
      have[n] = false;
    }
  }

  void update(int n, double candQ, uint32_t candAct) noexcept {
    if (!have[n] || candQ > q[n]) {
      q[n] = candQ;
      act[n] = candAct;
      have[n] = true;
    }
  }
};

// Evaluates Bellman backup for one (board, curPiece) across all 7 next pieces simultaneously.
// Generates legal placements once and reuses child board lookups across n = 0..6.
// When `bestOutRead` is non-null (outer iterations >= 2 and residual check), skips all out-of-TB
// NN calls completely and initializes bestOut from the precomputed iter-1 packed terminal payoff.
template <bool RecordActions, typename BoundaryFn>
inline double computeBellmanBackup20(
    const Board20 &board, const BoardSurfHoles20 &boardSurf, const TuckSetupInfo &tucks,
    int curPiece, int gravity, InputSpeed inputSpeed, const FlatBoardIndex &index,
    const std::vector<double> &vCur, const TransitionProbMatrix &transProb,
    const StepDiscountTable20 &disc, const BoundaryFn &boundaryFn, SoftBoundaryCache20 *cache,
    const uint32_t *bestOutRead, const OutTb2BackupCtx20 &tb2, PlacementList &pl,
    uint32_t *outActions = nullptr, uint32_t *bestOutWrite = nullptr, bool *sawOverflow = nullptr,
    uint32_t boardId = INVALID_BOARD_ID, const MacroBackupCtx20 *macroCtx = nullptr) noexcept {
  const uint32_t emptyAct = packPolicyAction(INVALID_BOARD_ID, 0);
  findPlacements(board, tucks, curPiece, gravity, pl, inputSpeed);
  if (pl.count == 0) {
    if constexpr (RecordActions) {
      for (int n = 0; n < NUM_PIECES; ++n) {
        outActions[n] = emptyAct;
        if constexpr (BoundaryFn::enabled) {
          if (bestOutWrite != nullptr) {
            bestOutWrite[n] = emptyAct;
          }
        }
        if (tb2.bestWrite != nullptr) {
          tb2.bestWrite[n] = emptyAct;
        }
      }
    }
    return 0.0;
  }

  BestPerNextPiece20 bestIn;
  BestPerNextPiece20 bestTb2;
  BestPerNextPiece20 bestOut;
  bestIn.reset(emptyAct);
  bestTb2.reset(emptyAct);
  bestOut.reset(emptyAct);

  const double *vCurPtr = vCur.data();

  // On outer iter >= 2 / residual check, seed bestOut from the iter-1 precomputed best-OUT word.
  if constexpr (BoundaryFn::enabled) {
    if (bestOutRead != nullptr) {
      for (int n = 0; n < NUM_PIECES; ++n) {
        const uint32_t outWord = bestOutRead[n];
        if (isTerminalPayoff(outWord)) {
          bestOut.update(n, unpackTerminalPayoff(outWord), outWord);
        }
      }
    }
  }

  // On fast non-refresh outer sweeps, evaluate cached best OUT->TB2 transitions under current vCur.
  if (tb2.enabled && !tb2.refresh && tb2.bestRead != nullptr) {
    for (int n = 0; n < NUM_PIECES; ++n) {
      const uint32_t tb2Word = tb2.bestRead[n];
      if (isTb2PolicyAction(tb2Word)) {
        bestTb2.update(n, evalPackedTb2Action20(tb2Word, n, vCurPtr, transProb, disc), tb2Word);
      }
    }
  }

  uint16_t afterRows[BOARD_ROWS];
  double boundCont[NUM_PIECES];
  OutTb2Cache20::Result tb2Res;

  // When out-of-TB continuations are already cached (or hard-boundary V_out=0) and we are not
  // refreshing exact TB2, skip applyPlacement20 + encodeBoardKey + index.find on lc==0 misses via
  // the cache-resident (surface, numHoles) Bloom filter.
  const bool fastSkipLc0Out = !tb2.refresh && (!BoundaryFn::enabled || bestOutRead != nullptr);
  if (fastSkipLc0Out) {
    bool sawHardLc0Out = false;
    forEachBloomFilteredPlacement20(
        board, boardSurf, curPiece, pl, index, afterRows,
        [&](uint8_t lc, uint32_t cid) noexcept {
          const double *childRow = &vCurPtr[static_cast<size_t>(cid) * STATES_PER_BOARD];
          const uint32_t packed = packPolicyAction(cid, lc);
          const double rew = REWARD_NORM_TETRIS[lc];
          const double dFac = disc.f[lc];
          for (int n = 0; n < NUM_PIECES; ++n) {
            bestIn.update(n, rew + dFac * childRow[n], packed);
          }
        },
        [&](uint8_t lc) noexcept {
          if constexpr (!BoundaryFn::enabled) {
            const double rew = REWARD_NORM_TETRIS[lc];
            const uint32_t packed = packPolicyAction(INVALID_BOARD_ID, lc);
            for (int n = 0; n < NUM_PIECES; ++n) {
              bestOut.update(n, rew, packed);
            }
          }
        },
        [&]() noexcept { sawHardLc0Out = true; });
    if constexpr (!BoundaryFn::enabled) {
      if (sawHardLc0Out) {
        for (int n = 0; n < NUM_PIECES; ++n) {
          bestOut.update(n, 0.0, emptyAct);
        }
      }
    }
  } else {
    for (int m = 0; m < pl.count; ++m) {
      const CompactPlacement &p = pl.data[m];
      const uint8_t lc = applyPlacement20(board, curPiece, p.rot, p.x, p.y, afterRows);
      const double rew = REWARD_NORM_TETRIS[lc];
      const int startRow =
          (lc == 0)
              ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p.y)))
              : 0;
      BoardKey afterKey;
      const bool fitsKey = encodeBoardKey(afterRows, afterKey, startRow);
      const uint32_t cid = fitsKey ? index.findFiltered(afterKey) : INVALID_BOARD_ID;

      if (cid != INVALID_BOARD_ID) {
        const double *childRow = &vCurPtr[static_cast<size_t>(cid) * STATES_PER_BOARD];
        const uint32_t packed = packPolicyAction(cid, lc);
        const double dFac = disc.f[lc];
        for (int n = 0; n < NUM_PIECES; ++n) {
          bestIn.update(n, rew + dFac * childRow[n], packed);
        }
      } else {
        // 1. Out-of-TB boundary payoff (frozen soft NN or hard immediate reward).
        if constexpr (BoundaryFn::enabled) {
          if (bestOutRead == nullptr) {
            if (fitsKey) {
              bool cacheHit = false;
              if (cache != nullptr) {
                cacheHit = cache->lookup(afterKey, boundCont);
              }
              if (!cacheHit) {
                boundaryFn.evalRow(afterRows, boundCont);
                if (cache != nullptr) {
                  cache->store(afterKey, boundCont);
                }
              }
              const double dFac = disc.f[lc];
              for (int n = 0; n < NUM_PIECES; ++n) {
                const double cont =
                    (std::isfinite(boundCont[n]) && boundCont[n] > 0.0) ? boundCont[n] : 0.0;
                const double qRaw = rew + dFac * cont;
                if (qRaw > TERMINAL_MAX_PAYOFF && sawOverflow != nullptr) {
                  *sawOverflow = true;
                }
                const uint32_t termWord = packTerminalPayoff(qRaw);
                bestOut.update(n, unpackTerminalPayoff(termWord), termWord);
              }
            } else {
              // Unrepresentable boards (!fitsKey, e.g. >= 10 holes) are gated to 0 continuation.
              const uint32_t termWord = packTerminalPayoff(rew);
              const double qQuant = unpackTerminalPayoff(termWord);
              for (int n = 0; n < NUM_PIECES; ++n) {
                bestOut.update(n, qQuant, termWord);
              }
            }
          }
        } else {
          const uint32_t packed = packPolicyAction(INVALID_BOARD_ID, lc);
          for (int n = 0; n < NUM_PIECES; ++n) {
            bestOut.update(n, rew, packed);
          }
        }

        // 2. Exact ply-2 OUT->TB2 re-entry when enabled and refreshing (including !fitsKey ply-1
        // overhangs that re-enter the TB after nextPiece clears or tucks under the overhang).
        if (tb2.enabled && tb2.refresh) {
          assert(tb2.pl2 != nullptr);
          bool tb2Hit = false;
          RawBoard25 afterRaw{};
          if (tb2.cache != nullptr) {
            if (fitsKey) {
              tb2Hit = tb2.cache->lookup(afterKey, tb2Res);
            } else {
              afterRaw = encodeRawBoard25(afterRows);
              tb2Hit = tb2.cache->lookupRaw(afterRaw, tb2Res);
            }
          }
          if (!tb2Hit) {
            evalOutTb2ForBoard20(afterRows, gravity, inputSpeed, index, vCurPtr, transProb, disc,
                                 *tb2.pl2, tb2Res);
            if (tb2.cache != nullptr) {
              if (fitsKey) {
                tb2.cache->store(afterKey, tb2Res);
              } else {
                tb2.cache->storeRaw(afterRaw, tb2Res);
              }
            }
          }
          const double dFac = disc.f[lc];
          for (int n = 0; n < NUM_PIECES; ++n) {
            const uint32_t cid2 = tb2Res.bestChild2[n];
            if (cid2 == INVALID_BOARD_ID) {
              continue;
            }
            bestTb2.update(n, rew + dFac * tb2Res.bestQ2[n],
                           packTb2PolicyAction(cid2, lc, tb2Res.bestLc2[n]));
          }
        }
      }
    }
  }

  // Persist best-OUT and best-TB2 words when requested.
  if constexpr (BoundaryFn::enabled) {
    if (bestOutWrite != nullptr) {
      for (int n = 0; n < NUM_PIECES; ++n) {
        bestOutWrite[n] = bestOut.have[n] ? bestOut.act[n] : emptyAct;
      }
    }
  }
  if (tb2.bestWrite != nullptr) {
    for (int n = 0; n < NUM_PIECES; ++n) {
      tb2.bestWrite[n] = bestTb2.have[n] ? bestTb2.act[n] : emptyAct;
    }
  }

  BestPerNextPiece20 bestMacro;
  const bool hasMacro =
      (macroCtx != nullptr && macroCtx->graph != nullptr && boardId != INVALID_BOARD_ID);
  if (hasMacro) {
    bestMacro.reset(emptyAct);
    const macro::MacroGraph &g = *macroCtx->graph;
    const uint32_t eBegin = g.rowPtr[boardId];
    const uint32_t eEnd = g.rowPtr[boardId + 1];
    for (uint32_t eIdx = eBegin; eIdx < eEnd; ++eIdx) {
      const macro::MacroEdge &e = g.edges[eIdx];
      const int eCur = e.curPiece();
      if (eCur < curPiece) {
        continue;
      }
      if (eCur > curPiece) {
        break;
      }
      const int n = e.nextPiece();
      if (macroCtx->allOutOnly && (!e.isAllOut() || bestIn.have[n] || bestTb2.have[n])) {
        continue;
      }
      const double qMacro = macro::evalMacroEdgeFromTable(e, n, macroCtx->vMacroEp, transProb, disc,
                                                          macroCtx->macroMargin);
      bestMacro.update(n, qMacro, packMacroPolicyAction(eIdx));
    }
  }

  // Combine bestOut, bestMacro, bestTb2, and bestIn in fixed deterministic priority
  // (bestOut > bestMacro > bestTb2 > bestIn on exact ties) so refreshTb2=true and false agree.
  double expectedV = 0.0;
  const auto &probs = transProb[static_cast<size_t>(curPiece)];
  for (int n = 0; n < NUM_PIECES; ++n) {
    double bestQ = 0.0;
    uint32_t bestAct = emptyAct;
    bool haveBest = false;
    if (bestOut.have[n]) {
      bestQ = bestOut.q[n];
      bestAct = bestOut.act[n];
      haveBest = true;
    }
    if (hasMacro && bestMacro.have[n] && (!haveBest || bestMacro.q[n] > bestQ)) {
      bestQ = bestMacro.q[n];
      bestAct = bestMacro.act[n];
      haveBest = true;
    }
    if (tb2.enabled && bestTb2.have[n] && (!haveBest || bestTb2.q[n] > bestQ)) {
      bestQ = bestTb2.q[n];
      bestAct = bestTb2.act[n];
      haveBest = true;
    }
    if (bestIn.have[n] && (!haveBest || bestIn.q[n] > bestQ)) {
      bestQ = bestIn.q[n];
      bestAct = bestIn.act[n];
      haveBest = true;
    }
    if constexpr (RecordActions) {
      outActions[n] = bestAct;
    }
    expectedV += probs[static_cast<size_t>(n)] * (haveBest ? bestQ : 0.0);
  }
  return expectedV;
}

inline constexpr size_t IMPROVEMENT_DYNAMIC_BOARD_CHUNK = 1024;

// Executes per-thread `threadBody(int tid, auto &&nextRange)` over [chunkBegin, chunkEnd) using
// dynamic 1024-board atomic chunks when multithreaded, eliminating height-correlated NNUE load
// skew on BoardKey-sorted chunks while preserving bit-for-bit 1T == MT equivalence.
template <typename ThreadBody>
inline void runDynamicBoardChunks(PersistentWorkerPool &pool, size_t chunkBegin, size_t chunkEnd,
                                  size_t minParallelBoards, ThreadBody &&threadBody) {
  if (chunkEnd <= chunkBegin) {
    return;
  }
  const size_t chunkCount = chunkEnd - chunkBegin;
  if (pool.numThreads() <= 1 || chunkCount < minParallelBoards) {
    size_t cur = chunkBegin;
    threadBody(0, [&](size_t &b0, size_t &b1) noexcept -> bool {
      if (cur >= chunkEnd) {
        return false;
      }
      b0 = cur;
      b1 = std::min(chunkEnd, cur + IMPROVEMENT_DYNAMIC_BOARD_CHUNK);
      cur = b1;
      return true;
    });
    return;
  }
  std::atomic<size_t> nextBoard{chunkBegin};
  pool.run([&](int tid) {
    threadBody(tid, [&](size_t &b0, size_t &b1) noexcept -> bool {
      const size_t start =
          nextBoard.fetch_add(IMPROVEMENT_DYNAMIC_BOARD_CHUNK, std::memory_order_relaxed);
      if (start >= chunkEnd) {
        return false;
      }
      b0 = start;
      b1 = std::min(chunkEnd, start + IMPROVEMENT_DYNAMIC_BOARD_CHUNK);
      return true;
    });
  });
}

inline bool initializeValuesFromWarmStart(const std::vector<BoardKey> &sortedKeys,
                                          const MappedDasTablebase &initTb, double initScale,
                                          std::vector<double> &vCur, size_t &outMatched,
                                          std::string &errOut) {
  outMatched = 0;
  if (!std::isfinite(initScale) || initScale <= 0.0) {
    errOut = "Invalid initScale (must be finite and > 0)";
    return false;
  }
  const uint64_t initCount = initTb.size();
  if (initCount == 0 || sortedKeys.empty()) {
    return true;
  }
  uint64_t j = 0;
  BoardKey prevKey = EMPTY_BOARD_KEY;
  bool havePrev = false;
  float row[NUM_PIECES];

  auto advanceInit = [&](uint64_t &idx) -> bool {
    const BoardKey k = initTb.keyAt(idx);
    if (havePrev && k <= prevKey) {
      errOut = "Warm-start tablebase keys are not strictly sorted ascending";
      return false;
    }
    prevKey = k;
    havePrev = true;
    ++idx;
    return true;
  };

  for (size_t i = 0; i < sortedKeys.size() && j < initCount; ++i) {
    const BoardKey target = sortedKeys[i];
    while (j < initCount && initTb.keyAt(j) < target) {
      if (!advanceInit(j))
        return false;
    }
    if (j < initCount && initTb.keyAt(j) == target) {
      initTb.copyValuesAt(j, row);
      double *dst = &vCur[i * STATES_PER_BOARD];
      for (int c = 0; c < NUM_PIECES; ++c) {
        if (!std::isfinite(row[c]) || row[c] < 0.0f) {
          errOut = "Warm-start tablebase contains non-finite or negative value";
          return false;
        }
        const double scaled = static_cast<double>(row[c]) * initScale;
        if (!std::isfinite(scaled) || scaled < 0.0) {
          errOut = "Warm-start value overflowed after initScale";
          return false;
        }
        dst[c] = scaled;
      }
      ++outMatched;
      if (!advanceInit(j))
        return false;
    }
  }
  return true;
}

inline bool isStopRequested(const std::atomic<bool> *stopRequested) noexcept {
  return stopRequested != nullptr && stopRequested->load(std::memory_order_relaxed);
}

inline void recordTb2SweepProgress(size_t sliceCount, size_t totalBoards, const char *label,
                                   const std::chrono::steady_clock::time_point &sweepStart,
                                   std::atomic<size_t> &boardsDone,
                                   std::atomic<int> &nextReportPct) {
  if (totalBoards == 0) {
    return;
  }
  const size_t done = boardsDone.fetch_add(sliceCount, std::memory_order_relaxed) + sliceCount;
  const int pct = static_cast<int>((done * 100ULL) / totalBoards);
  int expected = nextReportPct.load(std::memory_order_relaxed);
  while (pct < 100 && expected <= pct) {
    const int nextTarget = std::min(100, ((pct / 10) + 1) * 10);
    if (nextReportPct.compare_exchange_weak(expected, nextTarget, std::memory_order_relaxed)) {
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - sweepStart).count();
      const double frac = static_cast<double>(done) / static_cast<double>(totalBoards);
      const double etaMin = (frac > 1e-6) ? ((elapsed * (1.0 - frac) / frac) / 60.0) : 0.0;
      printf("    [%s] %.2fM/%.2fM (%d%%) -- %.1fs elapsed, ETA %.1fm\n", label,
             static_cast<double>(done) / 1e6, static_cast<double>(totalBoards) / 1e6, pct, elapsed,
             etaMin);
      fflush(stdout);
      break;
    }
  }
}

template <typename BoundaryFn>
inline bool runPolicyImprovementSweep20(
    const std::vector<BoardKey> &sortedKeys, int gravity, InputSpeed inputSpeed,
    const FlatBoardIndex &index, const TransitionProbMatrix &transProb,
    const StepDiscountTable20 &disc, const BoundaryFn &boundaryFn,
    std::vector<SoftBoundaryCache20> *threadCaches, PolicyActionStore20 *bestOutStore,
    bool writeBestOut, const OutTb2SweepCtx20 &tb2Sweep, PersistentWorkerPool &pool,
    size_t minParallelBoards, const std::vector<double> &vCur, std::vector<double> &vNext,
    PolicyActionStore20 &policyStore, const std::atomic<bool> *stopRequested, bool reportProgress,
    bool &outStopped, double &outMaxDiff, double &outMaxVal, std::string &errOut,
    const MacroBackupCtx20 *macroCtx = nullptr) {
  outStopped = false;
  const size_t n = sortedKeys.size();
  const int threads = pool.numThreads();
  const size_t chunkStride =
      policyStore.isDisk() ? PolicyActionStore20::CHUNK_BOARDS : std::max<size_t>(1, n);
  double sweepMaxDiff = 0.0;
  double sweepMaxVal = 0.0;
  std::vector<double> threadMaxDiff(static_cast<size_t>(threads), 0.0);
  std::vector<double> threadMaxVal(static_cast<size_t>(threads), 0.0);
  std::atomic<bool> sawNonFinite{false};
  std::atomic<bool> sawOverflow{false};
  std::atomic<bool> stopped{false};
  const auto sweepStart = std::chrono::steady_clock::now();
  std::atomic<size_t> boardsDone{0};
  std::atomic<int> nextReportPct{10};

  if (tb2Sweep.enabled && tb2Sweep.refresh && tb2Sweep.caches != nullptr) {
    for (auto &c : *tb2Sweep.caches) {
      c.clear();
    }
  }

  for (size_t chunkBegin = 0; chunkBegin < n; chunkBegin += chunkStride) {
    if (isStopRequested(stopRequested)) {
      outStopped = true;
      return true;
    }
    const size_t chunkEnd = std::min(n, chunkBegin + chunkStride);
    const size_t chunkCount = chunkEnd - chunkBegin;
    uint32_t *chunkActions = policyStore.beginWriteChunk(chunkBegin, chunkCount);
    uint32_t *chunkBestOutWrite = nullptr;
    const uint32_t *chunkBestOutRead = nullptr;
    if constexpr (BoundaryFn::enabled) {
      if (bestOutStore != nullptr) {
        if (writeBestOut) {
          chunkBestOutWrite = bestOutStore->beginWriteChunk(chunkBegin, chunkCount);
        } else {
          chunkBestOutRead = bestOutStore->readChunk(chunkBegin, chunkCount, &errOut);
          if (chunkBestOutRead == nullptr)
            return false;
        }
      }
    }
    uint32_t *chunkBestTb2Write = nullptr;
    const uint32_t *chunkBestTb2Read = nullptr;
    if (tb2Sweep.enabled && tb2Sweep.bestStore != nullptr) {
      if (tb2Sweep.refresh) {
        chunkBestTb2Write = tb2Sweep.bestStore->beginWriteChunk(chunkBegin, chunkCount);
      } else {
        chunkBestTb2Read = tb2Sweep.bestStore->readChunk(chunkBegin, chunkCount, &errOut);
        if (chunkBestTb2Read == nullptr)
          return false;
      }
    }
    std::fill(threadMaxDiff.begin(), threadMaxDiff.end(), 0.0);
    std::fill(threadMaxVal.begin(), threadMaxVal.end(), 0.0);

    runDynamicBoardChunks(pool, chunkBegin, chunkEnd, minParallelBoards, [&](int tid, auto &&next) {
      PlacementList pl;
      PlacementList pl2;
      SoftBoundaryCache20 *cache =
          (threadCaches != nullptr) ? &(*threadCaches)[static_cast<size_t>(tid)] : nullptr;
      OutTb2Cache20 *tb2Cache =
          (tb2Sweep.caches != nullptr) ? &(*tb2Sweep.caches)[static_cast<size_t>(tid)] : nullptr;
      double localMaxDiff = 0.0;
      double localMaxVal = 0.0;
      bool localOverflow = false;
      size_t subBegin = 0;
      size_t subEnd = 0;

      while (next(subBegin, subEnd)) {
        if (isStopRequested(stopRequested)) {
          stopped.store(true, std::memory_order_relaxed);
          break;
        }
        for (size_t i = subBegin; i < subEnd; ++i) {
          const Board20 board = Board20::fromKey(sortedKeys[i]);
          BoardSurfHoles20 boardSurf{};
          boardSurf.init(sortedKeys[i]);
          const TuckSetupInfo tucks = computeTuckSetupInfo(board);
          const size_t localIdx = i - chunkBegin;
          uint32_t *boardActions = &chunkActions[localIdx * ACTIONS_PER_BOARD];
          uint32_t *boardBestOutWrite = (chunkBestOutWrite != nullptr)
                                            ? &chunkBestOutWrite[localIdx * ACTIONS_PER_BOARD]
                                            : nullptr;
          const uint32_t *boardBestOutRead = (chunkBestOutRead != nullptr)
                                                 ? &chunkBestOutRead[localIdx * ACTIONS_PER_BOARD]
                                                 : nullptr;
          uint32_t *boardBestTb2Write = (chunkBestTb2Write != nullptr)
                                            ? &chunkBestTb2Write[localIdx * ACTIONS_PER_BOARD]
                                            : nullptr;
          const uint32_t *boardBestTb2Read = (chunkBestTb2Read != nullptr)
                                                 ? &chunkBestTb2Read[localIdx * ACTIONS_PER_BOARD]
                                                 : nullptr;
          const double *oldRow = &vCur[i * STATES_PER_BOARD];
          double *newRow = &vNext[i * STATES_PER_BOARD];

          for (int c = 0; c < NUM_PIECES; ++c) {
            const size_t cOff = static_cast<size_t>(c) * STATES_PER_BOARD;
            OutTb2BackupCtx20 tb2Ctx{};
            tb2Ctx.enabled = tb2Sweep.enabled;
            tb2Ctx.refresh = tb2Sweep.refresh;
            tb2Ctx.cache = tb2Cache;
            tb2Ctx.bestRead = (boardBestTb2Read != nullptr) ? &boardBestTb2Read[cOff] : nullptr;
            tb2Ctx.bestWrite = (boardBestTb2Write != nullptr) ? &boardBestTb2Write[cOff] : nullptr;
            tb2Ctx.pl2 = &pl2;
            const double updatedV = computeBellmanBackup20</*RecordActions=*/true>(
                board, boardSurf, tucks, c, gravity, inputSpeed, index, vCur, transProb, disc,
                boundaryFn, cache,
                (boardBestOutRead != nullptr) ? &boardBestOutRead[cOff] : nullptr, tb2Ctx, pl,
                &boardActions[cOff],
                (boardBestOutWrite != nullptr) ? &boardBestOutWrite[cOff] : nullptr, &localOverflow,
                static_cast<uint32_t>(i), macroCtx);
            newRow[c] = updatedV;
            if (!std::isfinite(updatedV)) {
              sawNonFinite.store(true, std::memory_order_relaxed);
            } else {
              if (updatedV > localMaxVal)
                localMaxVal = updatedV;
              const double diff = std::abs(updatedV - oldRow[c]);
              if (diff > localMaxDiff)
                localMaxDiff = diff;
            }
          }
        }
        if (reportProgress) {
          recordTb2SweepProgress(subEnd - subBegin, n, "tb2-refresh", sweepStart, boardsDone,
                                 nextReportPct);
        }
      }
      if (localOverflow)
        sawOverflow.store(true, std::memory_order_relaxed);
      threadMaxDiff[static_cast<size_t>(tid)] = localMaxDiff;
      threadMaxVal[static_cast<size_t>(tid)] = localMaxVal;
    });

    if (stopped.load(std::memory_order_relaxed) || isStopRequested(stopRequested)) {
      outStopped = true;
      return true;
    }
    if (sawNonFinite.load(std::memory_order_relaxed)) {
      errOut = "Non-finite value encountered during policy-improvement sweep";
      return false;
    }
    if (sawOverflow.load(std::memory_order_relaxed)) {
      errOut = "Soft-boundary terminal payoff exceeded TERMINAL_MAX_PAYOFF ("
               + std::to_string(TERMINAL_MAX_PAYOFF)
               + ")";
      return false;
    }
    sweepMaxDiff =
        std::max(sweepMaxDiff, *std::max_element(threadMaxDiff.begin(), threadMaxDiff.end()));
    sweepMaxVal =
        std::max(sweepMaxVal, *std::max_element(threadMaxVal.begin(), threadMaxVal.end()));

    if (!policyStore.finishWriteChunk(chunkBegin, chunkCount, &errOut)) {
      return false;
    }
    if constexpr (BoundaryFn::enabled) {
      if (bestOutStore != nullptr && writeBestOut) {
        if (!bestOutStore->finishWriteChunk(chunkBegin, chunkCount, &errOut)) {
          return false;
        }
      }
    }
    if (tb2Sweep.enabled && tb2Sweep.bestStore != nullptr && tb2Sweep.refresh) {
      if (!tb2Sweep.bestStore->finishWriteChunk(chunkBegin, chunkCount, &errOut)) {
        return false;
      }
    }
  }
  outMaxDiff = sweepMaxDiff;
  outMaxVal = sweepMaxVal;
  return true;
}

template <bool EnableOutTb2, bool EnableMacro = false>
inline bool runPolicyEvalSweep20(size_t numBoards, const TransitionProbMatrix &transProb,
                                 const StepDiscountTable20 &disc, PersistentWorkerPool &pool,
                                 size_t minParallelBoards, const std::vector<double> &vCur,
                                 std::vector<double> &vNext, PolicyActionStore20 &policyStore,
                                 double &outMaxDiff, double &outMaxVal, std::string &errOut,
                                 const MacroBackupCtx20 *macroCtx = nullptr) {
  const int threads = pool.numThreads();
  const size_t chunkStride =
      policyStore.isDisk() ? PolicyActionStore20::CHUNK_BOARDS : std::max<size_t>(1, numBoards);
  double sweepMaxDiff = 0.0;
  double sweepMaxVal = 0.0;
  std::vector<double> threadMaxDiff(static_cast<size_t>(threads), 0.0);
  std::vector<double> threadMaxVal(static_cast<size_t>(threads), 0.0);
  std::atomic<bool> sawNonFinite{false};

  for (size_t chunkBegin = 0; chunkBegin < numBoards; chunkBegin += chunkStride) {
    const size_t chunkEnd = std::min(numBoards, chunkBegin + chunkStride);
    const size_t chunkCount = chunkEnd - chunkBegin;
    const uint32_t *chunkActions = policyStore.readChunk(chunkBegin, chunkCount, &errOut);
    if (chunkActions == nullptr)
      return false;

    std::fill(threadMaxDiff.begin(), threadMaxDiff.end(), 0.0);
    std::fill(threadMaxVal.begin(), threadMaxVal.end(), 0.0);

    pool.runSubrange(
        chunkBegin, chunkEnd, minParallelBoards, [&](int tid, size_t subBegin, size_t subEnd) {
          double localMaxDiff = 0.0;
          double localMaxVal = 0.0;
          const StepDiscountTable20 localDisc = disc;
          const double *__restrict__ vCurPtr = vCur.data();
          const size_t zeroRowBase = numBoards * STATES_PER_BOARD;
          for (size_t i = subBegin; i < subEnd; ++i) {
            const uint32_t *boardActions = &chunkActions[(i - chunkBegin) * ACTIONS_PER_BOARD];
            const double *oldRow = &vCurPtr[i * STATES_PER_BOARD];
            double *__restrict__ newRow = &vNext[i * STATES_PER_BOARD];

            for (int c = 0; c < NUM_PIECES; ++c) {
              const uint32_t *cActions = &boardActions[static_cast<size_t>(c) * STATES_PER_BOARD];
              const auto &probs = transProb[static_cast<size_t>(c)];
              double updatedV = 0.0;
              for (int n = 0; n < NUM_PIECES; ++n) {
                const uint32_t packed = cActions[n];
                double q = 0.0;
                if (packed < ACTION_TB2_BASE) {
                  // Fast path (95%+ of actions): ply-1 in-TB or zero-continuation out-of-TB move.
                  const uint8_t lc = unpackPolicyLines(packed);
                  q = REWARD_NORM_TETRIS[lc];
                  const uint32_t rawChild = packed & ACTION_CHILD_MASK;
                  const size_t rowBase = (rawChild == ACTION_OUT_CHILD)
                                             ? zeroRowBase
                                             : (static_cast<size_t>(rawChild) * STATES_PER_BOARD);
                  q += localDisc.f[lc] * vCurPtr[rowBase + static_cast<size_t>(n)];
                } else if (EnableMacro ? isMacroPolicyAction(packed) : isTerminalPayoff(packed)) {
                  if constexpr (EnableMacro) {
                    const uint32_t eIdx = unpackMacroEdgeIdx(packed);
                    q = macro::evalMacroEdgeFromTable(macroCtx->graph->edges[eIdx], n,
                                                      macroCtx->vMacroEp, transProb, localDisc,
                                                      macroCtx->macroMargin);
                  } else {
                    q = unpackTerminalPayoff(packed);
                  }
                } else if constexpr (EnableOutTb2) {
                  q = evalPackedTb2Action20(packed, n, vCurPtr, transProb, localDisc);
                }
                updatedV += probs[static_cast<size_t>(n)] * q;
              }
              newRow[c] = updatedV;
              if (!std::isfinite(updatedV)) {
                sawNonFinite.store(true, std::memory_order_relaxed);
              } else {
                if (updatedV > localMaxVal)
                  localMaxVal = updatedV;
                const double diff = std::abs(updatedV - oldRow[c]);
                if (diff > localMaxDiff)
                  localMaxDiff = diff;
              }
            }
          }
          threadMaxDiff[static_cast<size_t>(tid)] = localMaxDiff;
          threadMaxVal[static_cast<size_t>(tid)] = localMaxVal;
        });

    if (sawNonFinite.load(std::memory_order_relaxed)) {
      errOut = "Non-finite value encountered during policy-evaluation sweep";
      return false;
    }
    sweepMaxDiff =
        std::max(sweepMaxDiff, *std::max_element(threadMaxDiff.begin(), threadMaxDiff.end()));
    sweepMaxVal =
        std::max(sweepMaxVal, *std::max_element(threadMaxVal.begin(), threadMaxVal.end()));
  }
  outMaxDiff = sweepMaxDiff;
  outMaxVal = sweepMaxVal;
  return true;
}

template <typename BoundaryFn>
inline bool computeBellmanResidual20(const std::vector<BoardKey> &sortedKeys, int gravity,
                                     InputSpeed inputSpeed, const FlatBoardIndex &index,
                                     const TransitionProbMatrix &transProb,
                                     const StepDiscountTable20 &disc, const BoundaryFn &boundaryFn,
                                     PolicyActionStore20 *bestOutStore,
                                     const OutTb2SweepCtx20 &tb2Sweep, PersistentWorkerPool &pool,
                                     size_t minParallelBoards, const std::vector<double> &vCur,
                                     const std::atomic<bool> *stopRequested, bool reportProgress,
                                     bool &outStopped, double &outResidual, std::string &errOut,
                                     const MacroBackupCtx20 *macroCtx = nullptr) {
  outStopped = false;
  const size_t n = sortedKeys.size();
  const int threads = pool.numThreads();
  const bool anyDisk =
      (bestOutStore != nullptr && bestOutStore->isDisk())
      || (!tb2Sweep.refresh && tb2Sweep.bestStore != nullptr && tb2Sweep.bestStore->isDisk());
  const size_t chunkStride = anyDisk ? PolicyActionStore20::CHUNK_BOARDS : std::max<size_t>(1, n);
  double maxResidual = 0.0;
  std::vector<double> threadMaxDiff(static_cast<size_t>(threads), 0.0);
  std::atomic<bool> stopped{false};
  const auto sweepStart = std::chrono::steady_clock::now();
  std::atomic<size_t> boardsDone{0};
  std::atomic<int> nextReportPct{10};

  if (tb2Sweep.enabled && tb2Sweep.refresh && tb2Sweep.caches != nullptr) {
    for (auto &c : *tb2Sweep.caches) {
      c.clear();
    }
  }

  for (size_t chunkBegin = 0; chunkBegin < n; chunkBegin += chunkStride) {
    if (isStopRequested(stopRequested)) {
      outStopped = true;
      return true;
    }
    const size_t chunkEnd = std::min(n, chunkBegin + chunkStride);
    const size_t chunkCount = chunkEnd - chunkBegin;
    const uint32_t *chunkBestOutRead = nullptr;
    if constexpr (BoundaryFn::enabled) {
      if (bestOutStore != nullptr) {
        chunkBestOutRead = bestOutStore->readChunk(chunkBegin, chunkCount, &errOut);
        if (chunkBestOutRead == nullptr)
          return false;
      }
    }
    const uint32_t *chunkBestTb2Read = nullptr;
    if (tb2Sweep.enabled && !tb2Sweep.refresh && tb2Sweep.bestStore != nullptr) {
      chunkBestTb2Read = tb2Sweep.bestStore->readChunk(chunkBegin, chunkCount, &errOut);
      if (chunkBestTb2Read == nullptr)
        return false;
    }
    std::fill(threadMaxDiff.begin(), threadMaxDiff.end(), 0.0);

    runDynamicBoardChunks(pool, chunkBegin, chunkEnd, minParallelBoards, [&](int tid, auto &&next) {
      PlacementList pl;
      PlacementList pl2;
      OutTb2Cache20 *tb2Cache =
          (tb2Sweep.caches != nullptr) ? &(*tb2Sweep.caches)[static_cast<size_t>(tid)] : nullptr;
      double localMax = 0.0;
      size_t subBegin = 0;
      size_t subEnd = 0;
      while (next(subBegin, subEnd)) {
        if (isStopRequested(stopRequested)) {
          stopped.store(true, std::memory_order_relaxed);
          break;
        }
        for (size_t i = subBegin; i < subEnd; ++i) {
          const Board20 board = Board20::fromKey(sortedKeys[i]);
          BoardSurfHoles20 boardSurf{};
          boardSurf.init(sortedKeys[i]);
          const TuckSetupInfo tucks = computeTuckSetupInfo(board);
          const double *curRow = &vCur[i * STATES_PER_BOARD];
          const uint32_t *boardBestOutRead =
              (chunkBestOutRead != nullptr)
                  ? &chunkBestOutRead[(i - chunkBegin) * ACTIONS_PER_BOARD]
                  : nullptr;
          const uint32_t *boardBestTb2Read =
              (chunkBestTb2Read != nullptr)
                  ? &chunkBestTb2Read[(i - chunkBegin) * ACTIONS_PER_BOARD]
                  : nullptr;
          for (int c = 0; c < NUM_PIECES; ++c) {
            const size_t cOff = static_cast<size_t>(c) * STATES_PER_BOARD;
            const uint32_t *cBestOut =
                (boardBestOutRead != nullptr) ? &boardBestOutRead[cOff] : nullptr;
            OutTb2BackupCtx20 tb2Ctx{};
            tb2Ctx.enabled = tb2Sweep.enabled;
            tb2Ctx.refresh = tb2Sweep.refresh;
            tb2Ctx.cache = tb2Cache;
            tb2Ctx.bestRead = (boardBestTb2Read != nullptr) ? &boardBestTb2Read[cOff] : nullptr;
            tb2Ctx.pl2 = &pl2;
            const double backup = computeBellmanBackup20</*RecordActions=*/false>(
                board, boardSurf, tucks, c, gravity, inputSpeed, index, vCur, transProb, disc,
                boundaryFn, nullptr, cBestOut, tb2Ctx, pl, nullptr, nullptr, nullptr,
                static_cast<uint32_t>(i), macroCtx);
            const double diff = std::abs(backup - curRow[c]);
            if (diff > localMax)
              localMax = diff;
          }
        }
        if (reportProgress) {
          recordTb2SweepProgress(subEnd - subBegin, n, "tb2-residual", sweepStart, boardsDone,
                                 nextReportPct);
        }
      }
      threadMaxDiff[static_cast<size_t>(tid)] = localMax;
    });

    if (stopped.load(std::memory_order_relaxed) || isStopRequested(stopRequested)) {
      outStopped = true;
      return true;
    }
    maxResidual =
        std::max(maxResidual, *std::max_element(threadMaxDiff.begin(), threadMaxDiff.end()));
  }
  outResidual = maxResidual;
  return true;
}

} // namespace detail

struct SolveConfig20 {
  RngMode rngMode = RngMode::Nes;
  int level = 19;
  InputSpeed inputSpeed = InputSpeed::Hz10;
  double gamma = 0.995;
  DiscountMode discountMode = DiscountMode::PerPiece;
  PolicyCacheMode policyCacheMode = PolicyCacheMode::Auto;
  size_t autoDiskThresholdBoards = 0; // 0 = mode default (6M NB 0f/RT, 30M NNB)
  double initScale = 1.0; // Optional warm-start value multiplier > 0 (e.g. PerPiece -> PerLine)
  double tolerance = 1e-5;
  double innerStopRatio = 0.05;
  int maxOuterIterations = 80;
  int innerEvalSweeps = 200;
  double maxValueDivergenceGuard = 500.0;
  int numThreads = 1;
  size_t minParallelBoards = 4096;
  // Next-Box solve20MPI-only controls (ignored by NNB and RT solvers).
  bool enableOutTb2 = false; // Ply-2 OUT->TB2 re-entry inside stationary NB MPI solver
  double tb2Tolerance = 0.0; // 0 = use tolerance; when > 0, must be >= tolerance
  int maxTb2Refreshes = 0;   // 0 = unlimited exact TB2 refreshes
  int checkpointEvery = 0;   // 0 = auto-checkpoint on [tb2] plateaus only (when onCheckpoint set)
  const std::atomic<bool> *stopRequested = nullptr;
  using CheckpointCallback20 =
      std::function<bool(const std::vector<double> &valuesFlat, int outerIter, int tb2Refreshes,
                         double emptyV0, double outerDiff, std::string &errOut)>;
  CheckpointCallback20 onCheckpoint;
  bool verbose = false;
};

struct SolveResult20 {
  bool ok = false;
  std::string error;
  std::vector<double> values; // Flat numBoards * 7 (double)
  int outerIterations = 0;
  int totalInnerSweeps = 0;
  int tb2Refreshes = 0;
  double finalOuterDiff = 0.0;
  double bellmanResidual = 0.0; // On interrupt: finalOuterDiff; when capped: cached-TB2 residual
  double emptyBoardValue = MISSING_BOARD_VALUE;
  double maxValue = 0.0;
  double elapsedSeconds = 0.0;
  size_t warmStartMatched = 0;
  bool converged = false;        // True only on full tolerance / tb2Tolerance convergence
  bool tb2RefreshCapped = false; // Mutually exclusive with converged; stopped at maxTb2Refreshes
  bool interrupted = false;      // Mutually exclusive with converged; stopped via stopRequested
  bool usedDiskPolicyCache = false;
  bool hasDoubleQEval = false;
  double doubleQEmptyBoardValue = MISSING_BOARD_VALUE;
  double doubleQResidual = 0.0;
  int doubleQSweeps = 0;
};

// Mathematical upper bound on stationary normalized-Tetris value (100% Tetrises forever).
// Returns +inf when gamma >= 1.0 (undiscounted).
inline double theoreticalMaxStationaryValue20(double gamma, DiscountMode mode) noexcept {
  if (!std::isfinite(gamma) || gamma <= 0.0 || gamma >= 1.0) {
    return std::numeric_limits<double>::infinity();
  }
  const double stepDecay = (mode == DiscountMode::PerLine) ? std::pow(gamma, 4.0) : gamma;
  return (stepDecay < 1.0) ? (1.0 / (1.0 - stepDecay)) : std::numeric_limits<double>::infinity();
}

// Diagnostic snapshot of the highest-value entry in a solved tablebase (no clamping or masking).
struct MaxValueBoardSummary20 {
  bool found = false;
  double maxValue = 0.0;
  double theoreticalMax = std::numeric_limits<double>::infinity();
  size_t boardIndex = 0;
  int pieceIndex = 0;
  int dasBucket = 0;
  int maxHeight = 0;
  int numHoles = 0;
  std::array<int, BOARD_WIDTH> surface{};
  bool hasHoles = false;
  bool exceedsTheoreticalMax = false;
};

inline MaxValueBoardSummary20 summarizeMaxValueBoard20(const std::vector<BoardKey> &keys,
                                                       const std::vector<double> &values,
                                                       int numBuckets, double gamma,
                                                       DiscountMode mode) noexcept {
  MaxValueBoardSummary20 out{};
  out.theoreticalMax = theoreticalMaxStationaryValue20(gamma, mode);
  if (keys.empty() || numBuckets <= 0) {
    return out;
  }
  const size_t vpb = static_cast<size_t>(NUM_PIECES) * static_cast<size_t>(numBuckets);
  if (values.size() < keys.size() * vpb) {
    return out;
  }

  double bestV = -std::numeric_limits<double>::infinity();
  size_t bestIdx = 0;
  size_t bestOffset = 0;
  for (size_t i = 0; i < keys.size(); ++i) {
    const size_t base = i * vpb;
    for (size_t o = 0; o < vpb; ++o) {
      const double v = values[base + o];
      if (std::isfinite(v) && v > bestV) {
        bestV = v;
        bestIdx = i;
        bestOffset = o;
      }
    }
  }
  if (!std::isfinite(bestV)) {
    return out;
  }

  out.found = true;
  out.maxValue = bestV;
  out.boardIndex = bestIdx;
  out.pieceIndex = static_cast<int>(bestOffset / static_cast<size_t>(numBuckets));
  out.dasBucket = static_cast<int>(bestOffset % static_cast<size_t>(numBuckets));
  const BoardKey key = keys[bestIdx];
  uint64_t s = key.lo;
  int maxH = 0;
  for (int c = 0; c < BOARD_WIDTH; ++c) {
    const int h = static_cast<int>(s & 0x1FULL);
    s >>= 5;
    out.surface[static_cast<size_t>(c)] = h;
    if (h > maxH) {
      maxH = h;
    }
  }
  out.maxHeight = maxH;
  out.numHoles = boardKeyNumHoles(key);
  out.hasHoles = (out.numHoles > 0);
  out.exceedsTheoreticalMax =
      std::isfinite(out.theoreticalMax) && (out.maxValue > out.theoreticalMax + 1e-3);
  return out;
}

inline void printMaxValueBoardSummary20(const MaxValueBoardSummary20 &s, int numBuckets) {
  if (!s.found) {
    return;
  }
  printf("  maxVBoard: H=%d holes=%d surf=[%d,%d,%d,%d,%d,%d,%d,%d,%d,%d] piece=%d", s.maxHeight,
         s.numHoles, s.surface[0], s.surface[1], s.surface[2], s.surface[3], s.surface[4],
         s.surface[5], s.surface[6], s.surface[7], s.surface[8], s.surface[9], s.pieceIndex);
  if (numBuckets > 1) {
    printf(" bucket=%d", s.dasBucket);
  }
  if (std::isfinite(s.theoreticalMax)) {
    printf(" (theoreticalMax=%.3f)", s.theoreticalMax);
  }
  printf("\n");
  if (s.exceedsTheoreticalMax) {
    fprintf(stderr,
            "WARNING: maxV (%.4f) exceeds theoretical upper bound (%.4f) on H=%d holes=%d — "
            "probable OOD NNUE boundary hallucination!\n",
            s.maxValue, s.theoreticalMax, s.maxHeight, s.numHoles);
  } else if (s.hasHoles) {
    fprintf(stderr,
            "WARNING: maxV (%.4f) sits on a %d-hole board (H=%d) instead of a clean 0-hole stack "
            "— inspect for OOD boundary overestimation!\n",
            s.maxValue, s.numHoles, s.maxHeight);
  }
}

// Solves stationary 20-row Next-Box MDP V(b, c) using Modified Policy Iteration with optional
// warm-start (`initTb`) and optional frozen soft-boundary evaluator (`boundaryFn`).
template <typename BoundaryFn = NoOpBoundaryEval20>
inline SolveResult20 solve20MPI(const std::vector<BoardKey> &sortedKeys, const SolveConfig20 &cfg,
                                const MappedDasTablebase *initTb = nullptr,
                                const BoundaryFn &boundaryFn = BoundaryFn{},
                                const MacroClosedMdpCtx20 *macroCtx = nullptr) {
  SolveResult20 res{};
  const auto t0 = std::chrono::steady_clock::now();

  if (!std::isfinite(cfg.gamma) || cfg.gamma <= 0.0 || cfg.gamma > 1.0) {
    res.error = "Invalid gamma (must be in (0, 1])";
    return res;
  }
  if (!std::isfinite(cfg.tolerance) || cfg.tolerance <= 0.0) {
    res.error = "Invalid tolerance (must be > 0)";
    return res;
  }
  if (!std::isfinite(cfg.maxValueDivergenceGuard) || cfg.maxValueDivergenceGuard <= 0.0) {
    res.error = "Invalid maxValueDivergenceGuard";
    return res;
  }
  if (!std::isfinite(cfg.innerStopRatio) || cfg.innerStopRatio < 0.0) {
    res.error = "Invalid innerStopRatio (must be finite and >= 0)";
    return res;
  }
  if (!std::isfinite(cfg.initScale) || cfg.initScale <= 0.0) {
    res.error = "Invalid initScale (must be finite and > 0)";
    return res;
  }
  if (cfg.level != 18 && cfg.level != 19 && cfg.level != 29) {
    res.error = "Unsupported level (expected 18, 19, or 29)";
    return res;
  }
  if (cfg.inputSpeed != InputSpeed::Hz10 && cfg.inputSpeed != InputSpeed::Hz30) {
    res.error = "Unsupported inputSpeed";
    return res;
  }
  if (initTb != nullptr && initTb->isLoaded() && initTb->inputSpeed() != cfg.inputSpeed) {
    res.error = "Warm-start tablebase inputSpeed does not match solver inputSpeed";
    return res;
  }
  if (cfg.maxOuterIterations <= 0 || cfg.innerEvalSweeps < 0) {
    res.error = "Invalid iteration limits";
    return res;
  }
  if (!std::isfinite(cfg.tb2Tolerance) || cfg.tb2Tolerance < 0.0) {
    res.error = "Invalid tb2Tolerance (must be finite and >= 0)";
    return res;
  }
  if (cfg.tb2Tolerance > 0.0 && cfg.tb2Tolerance < cfg.tolerance) {
    res.error = "Invalid tb2Tolerance (when > 0, must be >= tolerance)";
    return res;
  }
  if (cfg.maxTb2Refreshes < 0) {
    res.error = "Invalid maxTb2Refreshes (must be >= 0)";
    return res;
  }
  if (cfg.checkpointEvery < 0) {
    res.error = "Invalid checkpointEvery (must be >= 0)";
    return res;
  }
  if (!cfg.enableOutTb2 && (cfg.tb2Tolerance > 0.0 || cfg.maxTb2Refreshes > 0)) {
    res.error = "tb2Tolerance and maxTb2Refreshes require enableOutTb2=true";
    return res;
  }
  const size_t n = sortedKeys.size();
  if (n >= static_cast<size_t>(ACTION_OUT_CHILD)) {
    res.error = "Board count exceeds 28-bit packed childId capacity (268,435,454)";
    return res;
  }
  if (cfg.enableOutTb2 && n > MAX_OUT_TB2_BOARDS) {
    res.error =
        "Board count exceeds packed OUT->TB2 capacity (" + std::to_string(MAX_OUT_TB2_BOARDS) + ")";
    return res;
  }
  if (!detail::validateSortedKeys(sortedKeys, &res.error)) {
    return res;
  }
  if (macroCtx != nullptr && macroCtx->graph == nullptr) {
    res.error = "MacroClosedMdpCtx20 passed with null MacroGraph";
    return res;
  }
  const bool macroEnabled = (macroCtx != nullptr);
  if (macroEnabled) {
    if constexpr (BoundaryFn::enabled) {
      res.error = "Closed-MDP macro mode is mutually exclusive with soft-boundary NNUE";
      return res;
    }
    if (!cfg.enableOutTb2) {
      res.error = "Closed-MDP macro mode requires enableOutTb2=true";
      return res;
    }
    if (!std::isfinite(macroCtx->macroMargin) || macroCtx->macroMargin < 0.0) {
      res.error = "Invalid macroMargin (must be finite and >= 0)";
      return res;
    }
    if (macroCtx->layers.empty() || macroCtx->layers.size() > macro::MACRO_MAX_ROLLOUT_LAYERS) {
      res.error = "Closed-MDP macro mode requires 1..32 SRMRO002 rollout layers";
      return res;
    }
    if (macroCtx->evalLayers.size() > macro::MACRO_MAX_ROLLOUT_LAYERS) {
      res.error = "Closed-MDP macro mode accepts at most 32 eval SRMRO002 rollout layers";
      return res;
    }
    if (macroCtx->graph->numCoreBoards() != n) {
      res.error = "SRMAC002 numCoreBoards does not match input state count";
      return res;
    }
    if (macro::computeCoreKeysHash64(sortedKeys) != macroCtx->graph->header.coreStateHash64) {
      res.error = "SRMAC002 coreStateHash64 does not match input sorted keys";
      return res;
    }
    if (macroCtx->graph->numEdges() > static_cast<size_t>(ACTION_MACRO_EDGE_MASK)) {
      res.error = "SRMAC002 edge count exceeds 31-bit packed policy action capacity";
      return res;
    }
    if (!macroCtx->allOutOnly
        && (macroCtx->graph->header.flags & macro::MACRO_GRAPH_FLAG_DUAL_OPT2) == 0U) {
      res.error = "Opt 2 (--macro-allout-only=0) requires an SRMAC002 built with --include-opt2=1";
      return res;
    }
    const macro::MacroRolloutLayer *refLayer = nullptr;
    for (const macro::MacroRolloutLayer *layer : macroCtx->layers) {
      if (layer == nullptr
          || !layer->isComplete()
          || !macro::validateRolloutMatchesGraph(
              *macroCtx->graph, *layer, cfg.level, cfg.inputSpeed, cfg.rngMode, cfg.gamma,
              cfg.discountMode, &res.error, macroCtx->allowGammaOverride)) {
        if (res.error.empty()) {
          res.error = "Null or incomplete SRMRO002 rollout layer";
        }
        return res;
      }
      if (refLayer == nullptr) {
        refLayer = layer;
      } else if (!macro::validateRolloutLayerConsistency(*refLayer, *layer, &res.error)) {
        return res;
      }
    }
    for (const macro::MacroRolloutLayer *layer : macroCtx->evalLayers) {
      if (layer == nullptr
          || !layer->isComplete()
          || !macro::validateRolloutMatchesGraph(
              *macroCtx->graph, *layer, cfg.level, cfg.inputSpeed, cfg.rngMode, cfg.gamma,
              cfg.discountMode, &res.error, macroCtx->allowGammaOverride)
          || !macro::validateRolloutLayerConsistency(*refLayer, *layer, &res.error)) {
        if (res.error.empty()) {
          res.error = "Null or incomplete eval SRMRO002 rollout layer";
        }
        return res;
      }
    }
  }
  if (n == 0) {
    res.ok = true;
    res.converged = true;
    return res;
  }

  FlatBoardIndex index;
  if (!index.build(sortedKeys, &res.error, /*buildBloom=*/true)) {
    return res;
  }

  // Extra trailing zero row at index n acts as a branchless sentinel for ACTION_OUT_CHILD.
  std::vector<double> vCur((n + 1) * STATES_PER_BOARD, 0.0);
  std::vector<double> vNext((n + 1) * STATES_PER_BOARD, 0.0);
  if (initTb != nullptr && initTb->isLoaded()) {
    initTb->adviseSequential();
    if (!detail::initializeValuesFromWarmStart(sortedKeys, *initTb, cfg.initScale, vCur,
                                               res.warmStartMatched, res.error)) {
      initTb->adviseDontNeed();
      return res;
    }
    initTb->adviseDontNeed();
  }

  const size_t storeCount = 1U + (BoundaryFn::enabled ? 1U : 0U) + (cfg.enableOutTb2 ? 1U : 0U);
  const size_t diskThreshold = (cfg.autoDiskThresholdBoards > 0)
                                   ? cfg.autoDiskThresholdBoards
                                   : NB_DEFAULT_AUTO_DISK_THRESHOLD_BOARDS;
  const size_t effectiveAutoLimit = macroEnabled
                                        ? std::min<size_t>(diskThreshold / storeCount, 1000000U)
                                        : (diskThreshold / storeCount);
  const bool useDisk = (cfg.policyCacheMode == PolicyCacheMode::Disk)
                       || (cfg.policyCacheMode == PolicyCacheMode::Auto && n > effectiveAutoLimit);
  res.usedDiskPolicyCache = useDisk;

  detail::PolicyActionStore20 policyStore;
  if (!policyStore.init(n, useDisk, &res.error)) {
    return res;
  }

  detail::PolicyActionStore20 bestOutStore;
  if constexpr (BoundaryFn::enabled) {
    if (!bestOutStore.init(n, useDisk, &res.error)) {
      return res;
    }
  }

  detail::PolicyActionStore20 bestTb2Store;
  if (cfg.enableOutTb2) {
    if (!bestTb2Store.init(n, useDisk, &res.error)) {
      return res;
    }
  }

  const int threads = std::max(1, cfg.numThreads);
  detail::PersistentWorkerPool pool(threads);
  const int gravity = getGravity20(cfg.level);
  const auto transProb = detail::buildTransitionProbMatrix(cfg.rngMode);
  const StepDiscountTable20 disc = StepDiscountTable20::make(cfg.gamma, cfg.discountMode);
  const macro::MacroDiscountPowers macroDiscPow =
      (macroEnabled && macroCtx->allowGammaOverride)
          ? macro::MacroDiscountPowers::makeWithRolloutGamma(
                cfg.gamma, macroCtx->layers[0]->header.gamma, cfg.discountMode)
          : macro::MacroDiscountPowers::make(cfg.gamma, cfg.discountMode);
  std::vector<double> vMacroEp;
  std::vector<uint32_t> allOutMacroIds;
  std::vector<uint32_t> policyActiveMacroIds;
  std::vector<uint8_t> macroSeenScratch;
  detail::MacroBackupCtx20 macroBackup{};
  if (macroEnabled) {
    macroBackup.graph = macroCtx->graph;
    macroBackup.allOutOnly = macroCtx->allOutOnly;
    macroBackup.macroMargin = macroCtx->macroMargin;
    const size_t numNodes = macroCtx->graph->numMacroNodes();
    macroSeenScratch.assign(numNodes, 0U);
    if (macroCtx->allOutOnly && numNodes > 0) {
      for (const macro::MacroEdge &e : macroCtx->graph->edges) {
        if (e.isAllOut() && macroSeenScratch[e.macroId] == 0U) {
          macroSeenScratch[e.macroId] = 1U;
          allOutMacroIds.push_back(e.macroId);
        }
      }
      std::sort(allOutMacroIds.begin(), allOutMacroIds.end());
    }
  }
  const std::vector<uint32_t> *outerMacroFilter =
      (macroEnabled && macroCtx->allOutOnly) ? &allOutMacroIds : nullptr;
  auto refreshMacroMeans = [&](const std::vector<const macro::MacroRolloutLayer *> &layers,
                               const std::vector<double> &vSrc,
                               const std::vector<uint32_t> *activeIds) {
    if (!macroEnabled) {
      return;
    }
    macro::computeMacroEndpointMeans(layers, macroCtx->graph->numMacroNodes(), vSrc.data(),
                                     macroDiscPow, pool, cfg.minParallelBoards, vMacroEp,
                                     activeIds);
    macroBackup.vMacroEp = vMacroEp.data();
  };
  auto collectPolicyActiveMacroIds = [&]() -> bool {
    if (!macroEnabled) {
      return true;
    }
    policyActiveMacroIds.clear();
    if (macroSeenScratch.empty()) {
      return true;
    }
    std::fill(macroSeenScratch.begin(), macroSeenScratch.end(), 0U);
    const size_t chunkStride =
        policyStore.isDisk() ? detail::PolicyActionStore20::CHUNK_BOARDS : std::max<size_t>(1, n);
    const auto &edges = macroCtx->graph->edges;
    for (size_t cBegin = 0; cBegin < n; cBegin += chunkStride) {
      const size_t cEnd = std::min(n, cBegin + chunkStride);
      const size_t cCount = cEnd - cBegin;
      const uint32_t *chunkAct = policyStore.readChunk(cBegin, cCount, &res.error);
      if (chunkAct == nullptr) {
        return false;
      }
      const size_t totalWords = cCount * ACTIONS_PER_BOARD;
      for (size_t w = 0; w < totalWords; ++w) {
        const uint32_t packed = chunkAct[w];
        if (isMacroPolicyAction(packed)) {
          const uint32_t mid = edges[unpackMacroEdgeIdx(packed)].macroId;
          if (macroSeenScratch[mid] == 0U) {
            macroSeenScratch[mid] = 1U;
            policyActiveMacroIds.push_back(mid);
          }
        }
      }
    }
    std::sort(policyActiveMacroIds.begin(), policyActiveMacroIds.end());
    return true;
  };
  const uint32_t emptyBoardId = index.find(EMPTY_BOARD_KEY);

  std::vector<detail::SoftBoundaryCache20> threadCaches;
  if constexpr (BoundaryFn::enabled) {
    threadCaches.resize(static_cast<size_t>(threads));
  }
  std::vector<detail::OutTb2Cache20> tb2Caches;

  auto computeEmptyV0 = [&]() -> double {
    return (emptyBoardId != INVALID_BOARD_ID)
               ? expectedValueFromRow(&vCur[static_cast<size_t>(emptyBoardId) * STATES_PER_BOARD],
                                      cfg.rngMode)
               : MISSING_BOARD_VALUE;
  };

  auto invokeCheckpoint = [&](int outer, double outerDiff) -> bool {
    if (!cfg.onCheckpoint) {
      return true;
    }
    const double v0 = computeEmptyV0();
    // Temporarily drop trailing sentinel row so callback receives exact n * 7 layout without copy.
    vCur.resize(n * STATES_PER_BOARD);
    std::string ckptErr;
    const bool ok = cfg.onCheckpoint(vCur, outer, res.tb2Refreshes, v0, outerDiff, ckptErr);
    vCur.resize((n + 1) * STATES_PER_BOARD, 0.0);
    if (!ok) {
      res.error = ckptErr.empty() ? "Checkpoint callback failed" : ckptErr;
      return false;
    }
    return true;
  };

  // Cold starts (vCur == 0) converge ply-1 first before paying for the first exact TB2 refresh;
  // warm starts run an exact TB2 refresh immediately on outer 1.
  const double tb2Tol = (cfg.tb2Tolerance > 0.0) ? cfg.tb2Tolerance : cfg.tolerance;
  bool needTb2Refresh = cfg.enableOutTb2 && (res.warmStartMatched > 0);
  bool tb2StorePopulated = false;
  for (int outer = 1; outer <= cfg.maxOuterIterations; ++outer) {
    if (detail::isStopRequested(cfg.stopRequested)) {
      res.interrupted = true;
      break;
    }
    const auto iterStart = std::chrono::steady_clock::now();
    const bool writeBestOut = (outer == 1);
    const bool refreshTb2 = cfg.enableOutTb2 && needTb2Refresh;
    if (refreshTb2 && tb2Caches.empty()) {
      tb2Caches.resize(static_cast<size_t>(threads));
    }
    detail::OutTb2SweepCtx20 tb2Sweep{};
    tb2Sweep.enabled = cfg.enableOutTb2;
    tb2Sweep.refresh = refreshTb2;
    tb2Sweep.caches = refreshTb2 ? &tb2Caches : nullptr;
    tb2Sweep.bestStore =
        (cfg.enableOutTb2 && (refreshTb2 || tb2StorePopulated)) ? &bestTb2Store : nullptr;

    double outerDiff = 0.0;
    double outerMaxV = 0.0;
    bool sweepStopped = false;
    if (macroEnabled) {
      refreshMacroMeans(macroCtx->layers, vCur, outerMacroFilter);
    }
    if (!detail::runPolicyImprovementSweep20(
            sortedKeys, gravity, cfg.inputSpeed, index, transProb, disc, boundaryFn,
            BoundaryFn::enabled && writeBestOut ? &threadCaches : nullptr,
            BoundaryFn::enabled ? &bestOutStore : nullptr, writeBestOut, tb2Sweep, pool,
            cfg.minParallelBoards, vCur, vNext, policyStore, cfg.stopRequested,
            refreshTb2 && cfg.verbose, sweepStopped, outerDiff, outerMaxV, res.error,
            macroEnabled ? &macroBackup : nullptr)) {
      return res;
    }
    if (sweepStopped) {
      res.interrupted = true;
      break;
    }
    if (writeBestOut && !threadCaches.empty()) {
      // Free per-worker boundary caches once bestOutStore is populated.
      std::vector<detail::SoftBoundaryCache20>().swap(threadCaches);
    }
    if (refreshTb2) {
      res.tb2Refreshes++;
      tb2StorePopulated = true;
    }

    vCur.swap(vNext);
    res.outerIterations = outer;
    res.finalOuterDiff = outerDiff;
    res.maxValue = outerMaxV;

    if (outerMaxV > cfg.maxValueDivergenceGuard) {
      res.error = "Solver diverged: maxV="
                  + std::to_string(outerMaxV)
                  + " > guard="
                  + std::to_string(cfg.maxValueDivergenceGuard);
      return res;
    }

    // Adaptive inner early-stop: stop early on throwaway early policies, tighten near convergence.
    // Skip inner sweeps when an exact TB2 refresh already converged within tb2Tol so vCur stays
    // at T_exact(vPrev) with guaranteed non-expansion residual <= tb2Tol.
    const double innerRunTol = refreshTb2 ? tb2Tol : cfg.tolerance;
    const double innerTol =
        std::max(cfg.tolerance * cfg.innerStopRatio, outerDiff * cfg.innerStopRatio);
    int innerDone = 0;
    double innerDiff = 0.0;
    double innerMaxV = outerMaxV;
    if (outerDiff > innerRunTol && cfg.innerEvalSweeps > 0) {
      if (macroEnabled && !collectPolicyActiveMacroIds()) {
        return res;
      }
      for (int k = 0; k < cfg.innerEvalSweeps; ++k) {
        if (detail::isStopRequested(cfg.stopRequested)) {
          res.interrupted = true;
          break;
        }
        if (macroEnabled) {
          refreshMacroMeans(macroCtx->layers, vCur, &policyActiveMacroIds);
        }
        const bool evalOk =
            macroEnabled
                ? detail::runPolicyEvalSweep20<true, true>(
                      n, transProb, disc, pool, cfg.minParallelBoards, vCur, vNext, policyStore,
                      innerDiff, innerMaxV, res.error, &macroBackup)
                : (cfg.enableOutTb2 ? detail::runPolicyEvalSweep20<true, false>(
                                          n, transProb, disc, pool, cfg.minParallelBoards, vCur,
                                          vNext, policyStore, innerDiff, innerMaxV, res.error)
                                    : detail::runPolicyEvalSweep20<false, false>(
                                          n, transProb, disc, pool, cfg.minParallelBoards, vCur,
                                          vNext, policyStore, innerDiff, innerMaxV, res.error));
        if (!evalOk) {
          return res;
        }
        vCur.swap(vNext);
        innerDone++;
        res.totalInnerSweeps++;
        res.maxValue = innerMaxV;
        if (innerMaxV > cfg.maxValueDivergenceGuard) {
          res.error = "Solver diverged in inner sweep: maxV=" + std::to_string(innerMaxV);
          return res;
        }
        if (innerDiff <= innerTol) {
          break;
        }
      }
    }
    if (res.interrupted || detail::isStopRequested(cfg.stopRequested)) {
      res.interrupted = true;
      break;
    }

    if (cfg.verbose) {
      const double iterSec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - iterStart).count();
      printf("  [MPI outer=%2d]%s outerDiff=%.3e inner=%d(%.2e) E[V(0)]=%.5f maxV=%.3f (%.2fs)\n",
             outer, refreshTb2 ? " [tb2]" : "", outerDiff, innerDone, innerDiff, computeEmptyV0(),
             res.maxValue, iterSec);
      fflush(stdout);
    }

    bool plateauCheckpointDue = false;
    if (refreshTb2 && outerDiff <= tb2Tol) {
      res.converged = true;
      break;
    }
    if (outerDiff <= cfg.tolerance) {
      if (!cfg.enableOutTb2) {
        res.converged = true;
        break;
      }
      if (cfg.maxTb2Refreshes > 0 && res.tb2Refreshes >= cfg.maxTb2Refreshes) {
        res.tb2RefreshCapped = true;
        break;
      }
      // Fast cached-TB2 sweeps converged; checkpoint before starting the next exact TB2 refresh.
      plateauCheckpointDue = true;
      needTb2Refresh = true;
    } else if (refreshTb2) {
      needTb2Refresh = false;
    }

    const bool periodicCheckpointDue =
        (cfg.checkpointEvery > 0) && (outer % cfg.checkpointEvery == 0);
    if ((plateauCheckpointDue || periodicCheckpointDue)
        && outer < cfg.maxOuterIterations
        && !detail::isStopRequested(cfg.stopRequested)) {
      if (!invokeCheckpoint(outer, outerDiff)) {
        return res;
      }
    }
  }

  // Optional Double-Q split-sample fixed-policy evaluation on independent evalLayers (m = 0.0
  // unpenalized true realized value of the frozen greedy policy pi* before closing policyStore).
  if (!res.interrupted
      && !detail::isStopRequested(cfg.stopRequested)
      && macroEnabled
      && !macroCtx->evalLayers.empty()) {
    // Release TB2 worker caches before allocating vEvalCur to keep peak RAM low.
    if (!tb2Caches.empty()) {
      std::vector<detail::OutTb2Cache20>().swap(tb2Caches);
    }
    if (!collectPolicyActiveMacroIds()) {
      return res;
    }
    std::vector<double> vEvalCur = vCur;
    detail::MacroBackupCtx20 evalMacroBackup = macroBackup;
    evalMacroBackup.macroMargin = 0.0;
    const int maxEvalSweeps = std::max(2000, cfg.innerEvalSweeps * 10);
    double evalDiff = 0.0;
    double evalMaxV = 0.0;
    int evalSweepsDone = 0;
    bool evalStopped = false;
    for (int k = 0; k < maxEvalSweeps; ++k) {
      if (detail::isStopRequested(cfg.stopRequested)) {
        evalStopped = true;
        break;
      }
      macro::computeMacroEndpointMeans(macroCtx->evalLayers, macroCtx->graph->numMacroNodes(),
                                       vEvalCur.data(), macroDiscPow, pool, cfg.minParallelBoards,
                                       vMacroEp, &policyActiveMacroIds);
      evalMacroBackup.vMacroEp = vMacroEp.data();
      if (!detail::runPolicyEvalSweep20<true, true>(n, transProb, disc, pool, cfg.minParallelBoards,
                                                    vEvalCur, vNext, policyStore, evalDiff,
                                                    evalMaxV, res.error, &evalMacroBackup)) {
        return res;
      }
      if (evalMaxV > cfg.maxValueDivergenceGuard) {
        res.error = "Double-Q eval diverged: maxV=" + std::to_string(evalMaxV);
        return res;
      }
      vEvalCur.swap(vNext);
      ++evalSweepsDone;
      if (evalDiff <= cfg.tolerance) {
        break;
      }
    }
    if (!evalStopped) {
      res.hasDoubleQEval = true;
      res.doubleQResidual = evalDiff;
      res.doubleQSweeps = evalSweepsDone;
      res.doubleQEmptyBoardValue =
          (emptyBoardId != INVALID_BOARD_ID)
              ? expectedValueFromRow(
                    &vEvalCur[static_cast<size_t>(emptyBoardId) * STATES_PER_BOARD], cfg.rngMode)
              : MISSING_BOARD_VALUE;
    }
  }

  // Release vNext, policyStore, and active-ID scratch before exact residual check.
  std::vector<double>().swap(vNext);
  std::vector<uint32_t>().swap(policyActiveMacroIds);
  std::vector<uint8_t>().swap(macroSeenScratch);
  policyStore.close();

  if (!res.converged && !res.tb2RefreshCapped && detail::isStopRequested(cfg.stopRequested)) {
    res.interrupted = true;
  }
  if (res.interrupted) {
    if (!tb2Caches.empty()) {
      std::vector<detail::OutTb2Cache20>().swap(tb2Caches);
    }
    res.bellmanResidual = res.finalOuterDiff;
  } else {
    // Exact Bellman residual check on vCur.
    // When enableOutTb2 converged on an exact refreshTb2 sweep, or already exhausted its
    // maxTb2Refreshes budget with a populated bestTb2Store, cached residual evaluation avoids
    // triggering an unbudgeted full scan; unconstrained non-converged exits run an uncached scan.
    const bool atRefreshCap =
        (cfg.maxTb2Refreshes > 0 && res.tb2Refreshes >= cfg.maxTb2Refreshes && tb2StorePopulated);
    const bool residualRefreshTb2 =
        cfg.enableOutTb2 && !res.converged && !res.tb2RefreshCapped && !atRefreshCap;
    if (residualRefreshTb2) {
      bestTb2Store.close();
      if (tb2Caches.empty()) {
        tb2Caches.resize(static_cast<size_t>(threads));
      }
    } else if (!tb2Caches.empty()) {
      std::vector<detail::OutTb2Cache20>().swap(tb2Caches);
    }
    detail::OutTb2SweepCtx20 resTb2Sweep{};
    resTb2Sweep.enabled = cfg.enableOutTb2;
    resTb2Sweep.refresh = residualRefreshTb2;
    resTb2Sweep.caches = residualRefreshTb2 ? &tb2Caches : nullptr;
    resTb2Sweep.bestStore =
        (cfg.enableOutTb2 && !residualRefreshTb2 && tb2StorePopulated) ? &bestTb2Store : nullptr;
    bool residualStopped = false;
    if (macroEnabled) {
      refreshMacroMeans(macroCtx->layers, vCur, outerMacroFilter);
    }
    if (!detail::computeBellmanResidual20(
            sortedKeys, gravity, cfg.inputSpeed, index, transProb, disc, boundaryFn,
            BoundaryFn::enabled ? &bestOutStore : nullptr, resTb2Sweep, pool, cfg.minParallelBoards,
            vCur, cfg.stopRequested, residualRefreshTb2 && cfg.verbose, residualStopped,
            res.bellmanResidual, res.error, macroEnabled ? &macroBackup : nullptr)) {
      return res;
    }
    if (residualStopped) {
      res.interrupted = true;
      res.converged = false;
      res.tb2RefreshCapped = false;
      res.bellmanResidual = res.finalOuterDiff;
    }
    if (!tb2Caches.empty()) {
      std::vector<detail::OutTb2Cache20>().swap(tb2Caches);
    }
  }

  res.emptyBoardValue = computeEmptyV0();
  vCur.resize(n * STATES_PER_BOARD);
  res.values = std::move(vCur);
  res.elapsedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  res.ok = true;
  return res;
}

inline constexpr int DEFAULT_SOFT_MC_MAX_STEPS = 25000;

struct SoftMcResult20 {
  int numGames = 0;
  double meanReturn = 0.0;
  double stdError = 0.0;
  double meanSteps = 0.0;
  double meanTb2Reentries = 0.0;
  double exitRate = 0.0;
  double zScore = 0.0; // |meanReturn - expectedV0| / stdError
};

namespace detail {

struct SoftMcTb2Result20 {
  double bestQ2 = -1.0;
  BoardKey bestKey2 = EMPTY_KEY;
  uint8_t bestLc2 = 0;
  bool found = false;
};

// Small per-worker direct-mapped cache for (afterKey, nextP) OUT->TB2 lookups inside Soft-MC.
class SoftMcTb2Cache20 {
public:
  static constexpr size_t NUM_SLOTS = 16384; // ~0.8 MiB/worker
  static constexpr size_t MASK = NUM_SLOTS - 1;

  struct Entry {
    BoardKey key = EMPTY_KEY;
    int piece = -1;
    SoftMcTb2Result20 res{};
  };

  SoftMcTb2Cache20() : slots_(NUM_SLOTS) {}

  bool lookup(BoardKey key, int piece, SoftMcTb2Result20 &out) const noexcept {
    const uint64_t h =
        hashBoardKeySlot(key) ^ (static_cast<uint64_t>(piece) * 0x9E3779B97F4A7C15ULL);
    const Entry &e = slots_[static_cast<size_t>(h) & MASK];
    if (e.key != key || e.piece != piece) {
      return false;
    }
    out = e.res;
    return true;
  }

  void store(BoardKey key, int piece, const SoftMcTb2Result20 &res) noexcept {
    const uint64_t h =
        hashBoardKeySlot(key) ^ (static_cast<uint64_t>(piece) * 0x9E3779B97F4A7C15ULL);
    Entry &e = slots_[static_cast<size_t>(h) & MASK];
    e.key = key;
    e.piece = piece;
    e.res = res;
  }

private:
  std::vector<Entry> slots_;
};

template <typename TbType>
inline SoftMcTb2Result20
evalSoftMcOutTb2ForPiece20(const uint16_t afterRows[BOARD_ROWS], BoardKey afterKey, int nextP,
                           int gravity, InputSpeed inputSpeed, const TbType &tb,
                           const TransitionProbMatrix &transProb, const StepDiscountTable20 &disc,
                           PlacementList &pl2, SoftMcTb2Cache20 *cache) noexcept {
  SoftMcTb2Result20 res{};
  if (cache != nullptr && cache->lookup(afterKey, nextP, res)) {
    return res;
  }
  const Board20 bAfter = Board20::fromRows(afterRows);
  if (!canPly2ReachFitsKey(bAfter)) {
    return res;
  }
  const TuckSetupInfo tucksAfter = computeTuckSetupInfo(bAfter);
  findPlacements(bAfter, tucksAfter, nextP, gravity, pl2, inputSpeed);
  const auto &probs2 = transProb[static_cast<size_t>(nextP)];
  uint16_t after2[BOARD_ROWS];
  float row2[NUM_PIECES];
  for (int m2 = 0; m2 < pl2.count; ++m2) {
    const CompactPlacement &p2 = pl2.data[m2];
    const uint8_t lc2 = applyPlacement20(bAfter, nextP, p2.rot, p2.x, p2.y, after2);
    const int sr2 =
        (lc2 == 0)
            ? std::max(0, std::min(static_cast<int>(bAfter.topNonEmptyRow), static_cast<int>(p2.y)))
            : 0;
    BoardKey key2;
    if (!encodeBoardKey(after2, key2, sr2) || !tb.lookup(key2, row2)) {
      continue;
    }
    double expV2 = 0.0;
    for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
      expV2 += probs2[static_cast<size_t>(n2)] * static_cast<double>(row2[n2]);
    }
    const double q2 = REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * expV2;
    if (!res.found || q2 > res.bestQ2) {
      res.bestQ2 = q2;
      res.bestKey2 = key2;
      res.bestLc2 = lc2;
      res.found = true;
    }
  }
  if (cache != nullptr) {
    cache->store(afterKey, nextP, res);
  }
  return res;
}

} // namespace detail

// Exact Soft-Boundary Monte Carlo verification matching the Bellman equation solved by solve20MPI.
// Uses the exact same quantized terminal payoffs when exiting the TB, optional OUT->TB2 re-entry,
// and step discount schedule.
template <typename TbType, typename BoundaryFn = NoOpBoundaryEval20>
inline SoftMcResult20
evaluateSoftBoundaryMC20(const TbType &tb, int numGames, uint64_t seed, int numThreads,
                         const BoundaryFn &boundaryFn = BoundaryFn{},
                         int maxSteps = DEFAULT_SOFT_MC_MAX_STEPS, bool enableOutTb2 = false) {
  SoftMcResult20 out{};
  if (!tb.isLoaded() || numGames <= 0) {
    return out;
  }
  const uint64_t maxStepsU64 = (maxSteps > 0) ? static_cast<uint64_t>(maxSteps) : 0ULL;
  const int threads = std::max(1, std::min(numThreads, numGames));
  const int gravity = tb.gravity();
  const InputSpeed inputSpeed = tb.inputSpeed();
  const StepDiscountTable20 disc = StepDiscountTable20::make(tb.gamma(), tb.discountMode());
  const RngMode rngMode = tb.rngMode();
  const auto transProb = detail::buildTransitionProbMatrix(rngMode);

  std::vector<double> gameReturns(static_cast<size_t>(numGames), 0.0);
  std::vector<uint64_t> gameSteps(static_cast<size_t>(numGames), 0);
  std::vector<uint64_t> gameTb2(static_cast<size_t>(numGames), 0);
  std::vector<uint8_t> gameExited(static_cast<size_t>(numGames), 0);
  std::atomic<int> nextG{0};

  detail::runWorkerPool(threads, static_cast<size_t>(numGames), 32, [&](int /*tid*/) {
    PlacementList pl;
    PlacementList pl2;
    uint16_t afterRows[BOARD_ROWS];
    double boundCont[NUM_PIECES];
    std::unique_ptr<detail::SoftMcTb2Cache20> mcTb2Cache =
        enableOutTb2 ? std::make_unique<detail::SoftMcTb2Cache20>() : nullptr;
    while (true) {
      const int g = nextG.fetch_add(1, std::memory_order_relaxed);
      if (g >= numGames)
        break;

      Rng rng(seed + static_cast<uint64_t>(g) * 1009ULL);
      int curP = rng.sampleOpeningPiece(rngMode);
      int nextP = rng.sampleNextPiece(rngMode, curP);
      BoardKey curKey = EMPTY_BOARD_KEY;
      double total = 0.0;
      double discount = 1.0;
      uint64_t steps = 0;
      uint64_t tb2Count = 0;
      bool exited = false;

      while (steps < maxStepsU64) {
        if (discount < 1e-12) {
          break;
        }
        const Board20 board = Board20::fromKey(curKey);
        const TuckSetupInfo tucks = computeTuckSetupInfo(board);
        findPlacements(board, tucks, curP, gravity, pl, inputSpeed);
        if (pl.count == 0) {
          break;
        }

        double bestInQ = -1.0;
        BoardKey bestInKey = EMPTY_KEY;
        uint8_t bestInLc = 0;
        bool haveBestIn = false;

        double bestTb2Q = -1.0;
        BoardKey bestTb2Key = EMPTY_KEY;
        uint8_t bestTb2Lc1 = 0;
        uint8_t bestTb2Lc2 = 0;
        bool haveBestTb2 = false;

        double bestOutQ = -1.0;
        bool haveBestOut = false;

        for (int m = 0; m < pl.count; ++m) {
          const CompactPlacement &p = pl.data[m];
          const uint8_t lc = applyPlacement20(board, curP, p.rot, p.x, p.y, afterRows);
          const double rew = REWARD_NORM_TETRIS[lc];
          const int startRow = (lc == 0)
                                   ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                          static_cast<int>(p.y)))
                                   : 0;
          BoardKey afterKey{};
          const bool fitsKey = encodeBoardKey(afterRows, afterKey, startRow);
          float vNextPiece = 0.0f;
          const bool inTb = fitsKey && tb.lookupPiece(afterKey, nextP, vNextPiece);

          if (inTb) {
            const double q = rew + disc.f[lc] * static_cast<double>(vNextPiece);
            if (!haveBestIn || q > bestInQ) {
              bestInQ = q;
              bestInKey = afterKey;
              bestInLc = lc;
              haveBestIn = true;
            }
          } else {
            if constexpr (BoundaryFn::enabled) {
              double qQuant = 0.0;
              if (fitsKey) {
                boundaryFn.evalRow(afterRows, boundCont);
                const double cont = (std::isfinite(boundCont[nextP]) && boundCont[nextP] > 0.0)
                                        ? boundCont[nextP]
                                        : 0.0;
                qQuant = unpackTerminalPayoff(packTerminalPayoff(rew + disc.f[lc] * cont));
              } else {
                qQuant = unpackTerminalPayoff(packTerminalPayoff(rew));
              }
              if (!haveBestOut || qQuant > bestOutQ) {
                bestOutQ = qQuant;
                haveBestOut = true;
              }
            } else {
              if (!haveBestOut || rew > bestOutQ) {
                bestOutQ = rew;
                haveBestOut = true;
              }
            }

            if (enableOutTb2) {
              const detail::SoftMcTb2Result20 tb2Res = detail::evalSoftMcOutTb2ForPiece20(
                  afterRows, afterKey, nextP, gravity, inputSpeed, tb, transProb, disc, pl2,
                  fitsKey ? mcTb2Cache.get() : nullptr);
              if (tb2Res.found) {
                const double qTotal = rew + disc.f[lc] * tb2Res.bestQ2;
                if (!haveBestTb2 || qTotal > bestTb2Q) {
                  bestTb2Q = qTotal;
                  bestTb2Key = tb2Res.bestKey2;
                  bestTb2Lc1 = lc;
                  bestTb2Lc2 = tb2Res.bestLc2;
                  haveBestTb2 = true;
                }
              }
            }
          }
        }

        // Fixed deterministic priority matching computeBellmanBackup20: bestOut > bestTb2 > bestIn.
        enum class Pick { None, Out, Tb2, In };
        Pick pick = Pick::None;
        double bestQ = -1.0;
        if (haveBestOut) {
          pick = Pick::Out;
          bestQ = bestOutQ;
        }
        if (haveBestTb2 && (pick == Pick::None || bestTb2Q > bestQ)) {
          pick = Pick::Tb2;
          bestQ = bestTb2Q;
        }
        if (haveBestIn && (pick == Pick::None || bestInQ > bestQ)) {
          pick = Pick::In;
          bestQ = bestInQ;
        }

        if (pick == Pick::None) {
          break;
        }
        if (pick == Pick::In) {
          steps++;
          total += discount * REWARD_NORM_TETRIS[bestInLc];
          discount *= disc.f[bestInLc];
          curKey = bestInKey;
          curP = nextP;
          nextP = rng.sampleNextPiece(rngMode, curP);
        } else if (pick == Pick::Tb2) {
          steps += 2;
          tb2Count++;
          total += discount
                   * (REWARD_NORM_TETRIS[bestTb2Lc1]
                      + disc.f[bestTb2Lc1] * REWARD_NORM_TETRIS[bestTb2Lc2]);
          discount *= disc.f[bestTb2Lc1] * disc.f[bestTb2Lc2];
          curKey = bestTb2Key;
          curP = rng.sampleNextPiece(rngMode, nextP);
          nextP = rng.sampleNextPiece(rngMode, curP);
        } else {
          steps++;
          // Terminal boundary exit: add exact quantized boundary payoff (or immediate reward).
          total += discount * bestQ;
          exited = true;
          break;
        }
      }

      gameReturns[static_cast<size_t>(g)] = total;
      gameSteps[static_cast<size_t>(g)] = steps;
      gameTb2[static_cast<size_t>(g)] = tb2Count;
      gameExited[static_cast<size_t>(g)] = exited ? 1 : 0;
    }
  });

  double sum = 0.0;
  uint64_t sumSteps = 0;
  uint64_t sumTb2 = 0;
  int exits = 0;
  for (int g = 0; g < numGames; ++g) {
    sum += gameReturns[static_cast<size_t>(g)];
    sumSteps += gameSteps[static_cast<size_t>(g)];
    sumTb2 += gameTb2[static_cast<size_t>(g)];
    exits += gameExited[static_cast<size_t>(g)];
  }
  const double n = static_cast<double>(numGames);
  const double mean = sum / n;
  double varAcc = 0.0;
  for (double r : gameReturns) {
    const double d = r - mean;
    varAcc += d * d;
  }
  const double se = (numGames > 1) ? std::sqrt((varAcc / (n - 1.0)) / n) : 0.0;

  out.numGames = numGames;
  out.meanReturn = mean;
  out.stdError = se;
  out.meanSteps = static_cast<double>(sumSteps) / n;
  out.meanTb2Reentries = static_cast<double>(sumTb2) / n;
  out.exitRate = 100.0 * static_cast<double>(exits) / n;
  out.zScore = (se > 1e-12 && tb.emptyBoardValue() >= 0.0)
                   ? std::abs(mean - tb.emptyBoardValue()) / se
                   : 0.0;
  return out;
}

struct ClosedMdpCoreChoice20 {
  enum class Kind { None, InCore, Tb2, MacroExit, HardOut };
  Kind kind = Kind::None;
  uint8_t lc1 = 0;
  uint8_t lc2 = 0;
  uint32_t targetBoardId = INVALID_BOARD_ID;
  uint32_t macroEdgeIdx = INVALID_BOARD_ID;
  uint16_t afterRows[BOARD_ROWS] = {};
  double bestQ = 0.0;
};

// Shared exact greedy core-board action selector matching solve20MPI's Closed-MDP Bellman operator
// (fixed deterministic tie-break priority: HardOut > MacroExit > Tb2 > InCore).
// Used identically by evaluateMacroGraphMC20 and build_macro_graph_20row (--mode=verify).
template <typename GetRowFn, typename EvalMacroEdgeFn>
inline ClosedMdpCoreChoice20 chooseClosedMdpCoreAction20(
    uint32_t boardId, const Board20 &board, int curP, int nextP, int gravity, InputSpeed inputSpeed,
    const FlatBoardIndex &coreIndex, const macro::MacroGraph &graph,
    const detail::TransitionProbMatrix &transProb, const StepDiscountTable20 &disc, bool allOutOnly,
    GetRowFn &&getRow, EvalMacroEdgeFn &&evalMacroEdge, PlacementList &pl1,
    PlacementList &pl2) noexcept {
  ClosedMdpCoreChoice20 choice{};
  const TuckSetupInfo tucks = computeTuckSetupInfo(board);
  findPlacements(board, tucks, curP, gravity, pl1, inputSpeed);
  if (pl1.count == 0) {
    return choice;
  }

  bool haveIn = false;
  double bestInQ = -1.0;
  uint32_t bestInCid = INVALID_BOARD_ID;
  uint8_t bestInLc = 0;
  uint16_t bestInRows[BOARD_ROWS] = {};

  bool haveTb2 = false;
  double bestTb2Q = -1.0;
  uint32_t bestTb2Cid2 = INVALID_BOARD_ID;
  uint8_t bestTb2Lc1 = 0;
  uint8_t bestTb2Lc2 = 0;

  bool haveOut = false;
  double bestOutQ = -1.0;
  uint8_t bestOutLc = 0;
  uint16_t bestOutRows[BOARD_ROWS] = {};

  uint16_t afterRows[BOARD_ROWS];
  uint16_t afterRows2[BOARD_ROWS];
  double tbRow[NUM_PIECES];
  const auto &probs2 = transProb[static_cast<size_t>(nextP)];

  for (int m = 0; m < pl1.count; ++m) {
    const CompactPlacement &p = pl1.data[m];
    const uint8_t lc1 = applyPlacement20(board, curP, p.rot, p.x, p.y, afterRows);
    const double rew1 = REWARD_NORM_TETRIS[lc1];
    const int sr1 =
        (lc1 == 0)
            ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;
    BoardKey k1{};
    const bool fits1 = encodeBoardKey(afterRows, k1, sr1);
    const uint32_t cid1 = fits1 ? coreIndex.findFiltered(k1) : INVALID_BOARD_ID;
    if (cid1 != INVALID_BOARD_ID) {
      getRow(cid1, tbRow);
      const double q = rew1 + disc.f[lc1] * tbRow[nextP];
      if (!haveIn || q > bestInQ) {
        haveIn = true;
        bestInQ = q;
        bestInCid = cid1;
        bestInLc = lc1;
        std::memcpy(bestInRows, afterRows, sizeof(afterRows));
      }
    } else {
      if (!haveOut || rew1 > bestOutQ) {
        haveOut = true;
        bestOutQ = rew1;
        bestOutLc = lc1;
        std::memcpy(bestOutRows, afterRows, sizeof(afterRows));
      }
      const Board20 b1 = Board20::fromRows(afterRows);
      if (detail::canPly2ReachFitsKey(b1)) {
        const TuckSetupInfo t2 = computeTuckSetupInfo(b1);
        findPlacements(b1, t2, nextP, gravity, pl2, inputSpeed);
        detail::BoardSurfHoles20 surf1{};
        surf1.initFromBoard(b1);
        for (int j = 0; j < pl2.count; ++j) {
          const CompactPlacement &p2 = pl2.data[j];
          uint64_t sh54 = 0;
          const detail::SurfHolesLc0Status st =
              detail::computeSurfHolesLc0(b1, surf1, nextP, p2.rot, p2.x, p2.y, sh54);
          if (st == detail::SurfHolesLc0Status::OverflowHoles) {
            continue;
          }
          if (st == detail::SurfHolesLc0Status::FastLc0
              && !coreIndex.mayContainSurfHolesHash(FlatBoardIndex::hashSurfHoles54(sh54))) {
            continue;
          }
          const uint8_t lc2 = applyPlacement20(b1, nextP, p2.rot, p2.x, p2.y, afterRows2);
          const int sr2 = (lc2 == 0) ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                            static_cast<int>(p2.y)))
                                     : 0;
          BoardKey k2{};
          if (!encodeBoardKey(afterRows2, k2, sr2)) {
            continue;
          }
          const uint32_t cid2 = coreIndex.findFiltered(k2);
          if (cid2 == INVALID_BOARD_ID) {
            continue;
          }
          getRow(cid2, tbRow);
          double expV2 = 0.0;
          for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
            expV2 += probs2[static_cast<size_t>(n2)] * tbRow[n2];
          }
          const double qTot = rew1 + disc.f[lc1] * (REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * expV2);
          if (!haveTb2 || qTot > bestTb2Q) {
            haveTb2 = true;
            bestTb2Q = qTot;
            bestTb2Cid2 = cid2;
            bestTb2Lc1 = lc1;
            bestTb2Lc2 = lc2;
          }
        }
      }
    }
  }

  bool haveMacro = false;
  double bestMacroQ = -1.0;
  uint32_t bestMacroIdx = INVALID_BOARD_ID;
  const uint8_t pn = static_cast<uint8_t>(curP * NUM_PIECES + nextP);
  const uint32_t eIdx = graph.findEdgeIndex(boardId, pn);
  if (eIdx != INVALID_BOARD_ID) {
    const macro::MacroEdge &e = graph.edges[eIdx];
    if (!allOutOnly || (e.isAllOut() && !haveIn && !haveTb2)) {
      haveMacro = true;
      bestMacroIdx = eIdx;
      bestMacroQ = evalMacroEdge(e, nextP);
    }
  }

  double bestQ = -1.0;
  if (haveOut) {
    choice.kind = ClosedMdpCoreChoice20::Kind::HardOut;
    choice.lc1 = bestOutLc;
    std::memcpy(choice.afterRows, bestOutRows, sizeof(bestOutRows));
    bestQ = bestOutQ;
  }
  if (haveMacro && (choice.kind == ClosedMdpCoreChoice20::Kind::None || bestMacroQ > bestQ)) {
    choice.kind = ClosedMdpCoreChoice20::Kind::MacroExit;
    choice.macroEdgeIdx = bestMacroIdx;
    choice.lc1 = graph.edges[bestMacroIdx].lc1;
    choice.lc2 = graph.edges[bestMacroIdx].lc2;
    bestQ = bestMacroQ;
  }
  if (haveTb2 && (choice.kind == ClosedMdpCoreChoice20::Kind::None || bestTb2Q > bestQ)) {
    choice.kind = ClosedMdpCoreChoice20::Kind::Tb2;
    choice.targetBoardId = bestTb2Cid2;
    choice.lc1 = bestTb2Lc1;
    choice.lc2 = bestTb2Lc2;
    bestQ = bestTb2Q;
  }
  if (haveIn && (choice.kind == ClosedMdpCoreChoice20::Kind::None || bestInQ > bestQ)) {
    choice.kind = ClosedMdpCoreChoice20::Kind::InCore;
    choice.targetBoardId = bestInCid;
    choice.lc1 = bestInLc;
    std::memcpy(choice.afterRows, bestInRows, sizeof(bestInRows));
    bestQ = bestInQ;
  }
  choice.bestQ = bestQ;
  return choice;
}

struct MacroGraphMcResult20 {
  int numGames = 0;
  double meanReturn = 0.0;
  double stdError = 0.0;
  double meanSteps = 0.0;
  double meanTb2Reentries = 0.0;
  double meanMacroExits = 0.0;
  double macroReentryRate = 0.0;
  double zScore = 0.0;
};

// Graph-exact Closed-MDP Monte Carlo verifier: plays the solved TB's greedy policy on core boards
// (ply-1 in-core, ply-2 OUT->TB2, and MacroEdges), sampling one of the loaded SRMRO002 layers
// uniformly at random on each MacroEdge transition and continuing inside the TB upon re-entry.
// Evaluates macro edges on-the-fly directly from mmap-backed tb + layers (zero vCur/vMacroEp RAM).
// When macroMargin == 0.0, E[meanReturn] == E[V_closed(0)] identically.
inline MacroGraphMcResult20
evaluateMacroGraphMC20(const MappedDasTablebase &tb, const macro::MacroGraph &graph,
                       const std::vector<const macro::MacroRolloutLayer *> &layers, bool allOutOnly,
                       double macroMargin, int numGames, uint64_t seed, int numThreads,
                       int maxSteps = DEFAULT_SOFT_MC_MAX_STEPS, bool allowGammaOverride = false) {
  MacroGraphMcResult20 out{};
  if (!tb.isLoaded()
      || !graph.isLoaded()
      || layers.empty()
      || layers.size() > macro::MACRO_MAX_ROLLOUT_LAYERS
      || numGames <= 0
      || !std::isfinite(macroMargin)
      || macroMargin < 0.0
      || tb.size() != graph.header.numCoreBoards) {
    return out;
  }
  if (!allOutOnly && (graph.header.flags & macro::MACRO_GRAPH_FLAG_DUAL_OPT2) == 0U) {
    return out;
  }
  const macro::MacroRolloutLayer *refLayer = nullptr;
  for (const macro::MacroRolloutLayer *layer : layers) {
    if (layer == nullptr
        || !layer->isComplete()
        || !macro::validateRolloutMatchesGraph(graph, *layer, tb.level(), tb.inputSpeed(),
                                               tb.rngMode(), tb.gamma(), tb.discountMode(), nullptr,
                                               allowGammaOverride)) {
      return out;
    }
    if (refLayer == nullptr) {
      refLayer = layer;
    } else if (!macro::validateRolloutLayerConsistency(*refLayer, *layer, nullptr)) {
      return out;
    }
  }

  FlatBoardIndex coreIndex;
  if (!coreIndex.buildFromAccessor(
          static_cast<size_t>(tb.size()), [&](size_t i) noexcept { return tb.keyAt(i); }, nullptr,
          /*buildBloom=*/true)) {
    return out;
  }
  const uint32_t emptyBoardId = coreIndex.find(EMPTY_BOARD_KEY);
  if (emptyBoardId == INVALID_BOARD_ID) {
    return out;
  }

  const int threads = std::max(1, std::min(numThreads, numGames));
  detail::PersistentWorkerPool pool(threads);
  const auto discPow = allowGammaOverride
                           ? macro::MacroDiscountPowers::makeWithRolloutGamma(
                                 tb.gamma(), refLayer->header.gamma, tb.discountMode())
                           : macro::MacroDiscountPowers::make(tb.gamma(), tb.discountMode());
  const int gravity = tb.gravity();
  const InputSpeed inputSpeed = tb.inputSpeed();
  const RngMode rngMode = tb.rngMode();
  const StepDiscountTable20 disc = StepDiscountTable20::make(tb.gamma(), tb.discountMode());
  const auto transProb = detail::buildTransitionProbMatrix(rngMode);
  const uint64_t maxStepsU64 = (maxSteps > 0) ? static_cast<uint64_t>(maxSteps) : 0ULL;
  const size_t numLayers = layers.size();

  std::vector<double> gameReturns(static_cast<size_t>(numGames), 0.0);
  std::vector<uint64_t> gameSteps(static_cast<size_t>(numGames), 0);
  std::vector<uint64_t> gameTb2(static_cast<size_t>(numGames), 0);
  std::vector<uint64_t> gameMacroExits(static_cast<size_t>(numGames), 0);
  std::vector<uint64_t> gameMacroRe(static_cast<size_t>(numGames), 0);
  std::atomic<int> nextG{0};

  pool.run([&](int /*tid*/) {
    PlacementList pl1;
    PlacementList pl2;
    auto getRow = [&](uint32_t cid, double outRow[NUM_PIECES]) noexcept {
      float rowF[NUM_PIECES];
      tb.copyValuesAt(cid, rowF);
      for (int c = 0; c < NUM_PIECES; ++c) {
        outRow[c] = static_cast<double>(rowF[c]);
      }
    };
    auto evalMacro = [&](const macro::MacroEdge &e, int nextP) noexcept {
      return macro::evalMacroEdgeOnTheFly(e, nextP, layers, tb, discPow, transProb, disc,
                                          macroMargin);
    };
    while (true) {
      const int g = nextG.fetch_add(1, std::memory_order_relaxed);
      if (g >= numGames) {
        break;
      }
      Rng rng(seed + static_cast<uint64_t>(g) * 1009ULL);
      int curP = rng.sampleOpeningPiece(rngMode);
      int nextP = rng.sampleNextPiece(rngMode, curP);
      uint32_t curCid = emptyBoardId;
      double total = 0.0;
      double curDisc = 1.0;
      uint64_t steps = 0;
      uint64_t tb2Count = 0;
      uint64_t mExits = 0;
      uint64_t mRe = 0;

      while (steps < maxStepsU64 && curDisc >= 1e-12) {
        const Board20 board = Board20::fromKey(tb.keyAt(curCid));
        const ClosedMdpCoreChoice20 ch = chooseClosedMdpCoreAction20(
            curCid, board, curP, nextP, gravity, inputSpeed, coreIndex, graph, transProb, disc,
            allOutOnly, getRow, evalMacro, pl1, pl2);
        if (ch.kind == ClosedMdpCoreChoice20::Kind::None) {
          break;
        }
        if (ch.kind == ClosedMdpCoreChoice20::Kind::InCore) {
          ++steps;
          total += curDisc * REWARD_NORM_TETRIS[ch.lc1];
          curDisc *= disc.f[ch.lc1];
          curCid = ch.targetBoardId;
          curP = nextP;
          nextP = rng.sampleNextPiece(rngMode, curP);
        } else if (ch.kind == ClosedMdpCoreChoice20::Kind::Tb2) {
          steps += 2;
          ++tb2Count;
          total +=
              curDisc * (REWARD_NORM_TETRIS[ch.lc1] + disc.f[ch.lc1] * REWARD_NORM_TETRIS[ch.lc2]);
          curDisc *= disc.f[ch.lc1] * disc.f[ch.lc2];
          curCid = ch.targetBoardId;
          curP = rng.sampleNextPiece(rngMode, nextP);
          nextP = rng.sampleNextPiece(rngMode, curP);
        } else if (ch.kind == ClosedMdpCoreChoice20::Kind::MacroExit) {
          const macro::MacroEdge &e = graph.edges[ch.macroEdgeIdx];
          steps += 2;
          ++mExits;
          total +=
              curDisc * (REWARD_NORM_TETRIS[e.lc1] + disc.f[e.lc1] * REWARD_NORM_TETRIS[e.lc2]);
          curDisc *= disc.f[e.lc1] * disc.f[e.lc2];
          const int n2 = rng.sampleNextPiece(rngMode, nextP);
          const size_t layerIdx =
              (numLayers == 1) ? 0 : static_cast<size_t>(rng.nextU64() % numLayers);
          const macro::MacroEndpoint12 &ep = layers[layerIdx]->at(e.macroId, n2);
          total += curDisc * discPow.evalEndpointReward(ep);
          steps += ep.dPieces();
          if (!ep.isReentered()) {
            break;
          }
          ++mRe;
          curDisc *= discPow.stepDisc(ep.dLines(), ep.dPieces());
          curCid = ep.reentryBoardId;
          curP = ep.reentryCurPiece();
          nextP = rng.sampleNextPiece(rngMode, curP);
        } else {
          ++steps;
          total += curDisc * ch.bestQ;
          break;
        }
      }

      gameReturns[static_cast<size_t>(g)] = total;
      gameSteps[static_cast<size_t>(g)] = steps;
      gameTb2[static_cast<size_t>(g)] = tb2Count;
      gameMacroExits[static_cast<size_t>(g)] = mExits;
      gameMacroRe[static_cast<size_t>(g)] = mRe;
    }
  });

  double sum = 0.0;
  uint64_t sumSteps = 0;
  uint64_t sumTb2 = 0;
  uint64_t sumExits = 0;
  uint64_t sumRe = 0;
  for (int g = 0; g < numGames; ++g) {
    sum += gameReturns[static_cast<size_t>(g)];
    sumSteps += gameSteps[static_cast<size_t>(g)];
    sumTb2 += gameTb2[static_cast<size_t>(g)];
    sumExits += gameMacroExits[static_cast<size_t>(g)];
    sumRe += gameMacroRe[static_cast<size_t>(g)];
  }
  const double dn = static_cast<double>(numGames);
  const double mean = sum / dn;
  double varAcc = 0.0;
  for (double r : gameReturns) {
    const double d = r - mean;
    varAcc += d * d;
  }
  const double se = (numGames > 1) ? std::sqrt((varAcc / (dn - 1.0)) / dn) : 0.0;
  out.numGames = numGames;
  out.meanReturn = mean;
  out.stdError = se;
  out.meanSteps = static_cast<double>(sumSteps) / dn;
  out.meanTb2Reentries = static_cast<double>(sumTb2) / dn;
  out.meanMacroExits = static_cast<double>(sumExits) / dn;
  out.macroReentryRate = (sumExits > 0) ? (100.0 * static_cast<double>(sumRe) / sumExits) : 100.0;
  out.zScore = (se > 1e-12 && tb.emptyBoardValue() >= 0.0)
                   ? std::abs(mean - tb.emptyBoardValue()) / se
                   : 0.0;
  return out;
}

// ---------------- Stationary No-Next-Box (NNB) 10 Hz MPI Solver (SRTBN002) ----------------
// Solves V(b, prev) = sum_c P(c|prev) * max_{a in Moves(b, c)} [r(a) + delta(lc) * V(b', c)].

namespace detail {

#if defined(_MSC_VER)
#define DAS_SOLVER_NOINLINE __declspec(noinline)
#else
#define DAS_SOLVER_NOINLINE __attribute__((noinline))
#endif

template <typename T, typename = void> struct HasBoundaryScaleMethod : std::false_type {};
template <typename T>
struct HasBoundaryScaleMethod<T, std::void_t<decltype(std::declval<const T &>().scale())>>
    : std::true_type {};

template <typename BoundaryFn>
inline bool extractBoundaryScale(const BoundaryFn &boundaryFn, double &outScale) noexcept {
  if constexpr (HasBoundaryScaleMethod<BoundaryFn>::value) {
    outScale = static_cast<double>(boundaryFn.scale());
    return true;
  } else {
    (void)boundaryFn;
    outScale = 1.0;
    return false;
  }
}

// Per-worker direct-mapped cache of scaled non-negative out-of-TB boundary predictions keyed by
// BoardKey. Stores exact doubles so cache hits match misses bit-for-bit (preserving 1T == MT and
// Soft-MC parity). Freed immediately after outer iteration 1.
class SoftBoundaryCacheNnb20 {
public:
  static constexpr size_t NUM_SLOTS = 262144;
  static constexpr size_t MASK = NUM_SLOTS - 1;
  static_assert((NUM_SLOTS & (NUM_SLOTS - 1)) == 0, "NUM_SLOTS must be power of two");

  struct Entry {
    BoardKey key = EMPTY_KEY;
    double vals[NUM_PIECES] = {};
  };

  SoftBoundaryCacheNnb20() : slots_(NUM_SLOTS) {}

  bool lookupSlot(BoardKey key, int slot, double &outVal) const noexcept {
    assert(slot >= 0 && slot < NUM_PIECES);
    const Entry &e = slots_[static_cast<size_t>(hashBoardKeySlot(key)) & MASK];
    if (e.key != key) {
      return false;
    }
    outVal = e.vals[slot];
    return true;
  }

  void store(BoardKey key, const double vals[NUM_PIECES]) noexcept {
    Entry &e = slots_[static_cast<size_t>(hashBoardKeySlot(key)) & MASK];
    e.key = key;
    for (int i = 0; i < NUM_PIECES; ++i) {
      e.vals[i] = vals[i];
    }
  }

private:
  std::vector<Entry> slots_;
};

// Out-of-line cache-miss NNUE path keeps the hot in-TB / cache-hit loop stack frame < 2 KB on
// ARM64 (avoiding ___chkstk_darwin probes).
template <typename BoundaryFn>
DAS_SOLVER_NOINLINE inline void
evalOutBoundaryMissNnb(const uint16_t afterRows[BOARD_ROWS], BoardKey afterKey,
                       const BoundaryFn &boundaryFn, SoftBoundaryCacheNnb20 *cache,
                       double outVals[NUM_PIECES]) noexcept {
  boundaryFn.evalScaledNonNeg(afterRows, outVals);
  for (int i = 0; i < NUM_PIECES; ++i) {
    if (!std::isfinite(outVals[i]) || outVals[i] < 0.0) {
      outVals[i] = 0.0;
    }
  }
  if (cache != nullptr) {
    cache->store(afterKey, outVals);
  }
}

template <typename BoundaryFn>
inline double evalOutContinuationNnb(const uint16_t afterRows[BOARD_ROWS], BoardKey afterKey,
                                     int prevPiece, const BoundaryFn &boundaryFn,
                                     SoftBoundaryCacheNnb20 *cache) noexcept {
  double v = 0.0;
  const bool hit = (cache != nullptr) && cache->lookupSlot(afterKey, prevPiece, v);
  if (!hit) {
    double vals[NUM_PIECES] = {};
    evalOutBoundaryMissNnb(afterRows, afterKey, boundaryFn, cache, vals);
    v = vals[static_cast<size_t>(prevPiece)];
  }
  const double m = std::max(0.0, boundaryFn.margin());
  return (v > m) ? (v - m) : 0.0;
}

// Evaluates the exact NNB Bellman Q-backup for a single (board, curPiece):
//   Q(b, c) = max_{a in Moves(b, c)} [ r(a) + delta(lc_a) * V(b'_a, prev = c) ]
// Tracks in-TB and out-of-TB optima separately so iter-1 and iter-2+ tie-breaking match
// bit-for-bit (bestOut wins exact ties against bestIn, matching iter-2+ bestOutStore seeding).
template <bool RecordActions, typename BoundaryFn>
inline double
computeNnbPieceBackup20(const Board20 &board, const TuckSetupInfo &tucks, int curPiece, int gravity,
                        const FlatBoardIndex &index, const std::vector<double> &vCur,
                        const StepDiscountTable20 &disc, const BoundaryFn &boundaryFn,
                        SoftBoundaryCacheNnb20 *cache, const uint32_t *bestOutRead,
                        PlacementList &pl, uint32_t *outAction = nullptr,
                        uint32_t *bestOutWrite = nullptr, bool *sawOverflow = nullptr) noexcept {
  findPlacements10Hz(board, tucks, curPiece, gravity, pl);

  double bestInQ = 0.0;
  bool haveBestIn = false;
  uint32_t bestInAct = packPolicyAction(INVALID_BOARD_ID, 0);

  double bestOutQ = 0.0;
  bool haveBestOut = false;
  uint32_t bestOutAct = packPolicyAction(INVALID_BOARD_ID, 0);

  const bool useCachedOut = BoundaryFn::enabled && (bestOutRead != nullptr);
  if constexpr (BoundaryFn::enabled) {
    if (useCachedOut && isTerminalPayoff(*bestOutRead)) {
      haveBestOut = true;
      bestOutQ = unpackTerminalPayoff(*bestOutRead);
      bestOutAct = *bestOutRead;
    }
  }

  uint16_t afterRows[BOARD_ROWS];

  for (int m = 0; m < pl.count; ++m) {
    const CompactPlacement &p = pl.data[m];
    const uint8_t lc = applyPlacement20(board, curPiece, p.rot, p.x, p.y, afterRows);
    const double rew = REWARD_NORM_TETRIS[lc];
    const double dFac = disc.f[lc];
    const int sr =
        (lc == 0)
            ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;

    BoardKey afterKey{};
    const bool fitsKey = encodeBoardKey(afterRows, afterKey, sr);
    const uint32_t cid = fitsKey ? index.find(afterKey) : INVALID_BOARD_ID;

    if (cid != INVALID_BOARD_ID) {
      const double cont =
          vCur[static_cast<size_t>(cid) * NUM_PIECES + static_cast<size_t>(curPiece)];
      const double q = rew + dFac * cont;
      if (!haveBestIn || q > bestInQ) {
        haveBestIn = true;
        bestInQ = q;
        bestInAct = packPolicyAction(cid, lc);
      }
    } else if (!useCachedOut) {
      if constexpr (BoundaryFn::enabled) {
        // Gate Soft-Boundary NN continuation strictly on fitsKey == true (>= 10 holes -> 0.0).
        double qRaw = rew;
        if (fitsKey) {
          const double cont =
              evalOutContinuationNnb(afterRows, afterKey, curPiece, boundaryFn, cache);
          qRaw = rew + dFac * cont;
        }
        if (qRaw > TERMINAL_MAX_PAYOFF && sawOverflow != nullptr) {
          *sawOverflow = true;
        }
        const uint32_t termWord = packTerminalPayoff(qRaw);
        const double qQuant = unpackTerminalPayoff(termWord);
        if (!haveBestOut || qQuant > bestOutQ) {
          haveBestOut = true;
          bestOutQ = qQuant;
          bestOutAct = termWord;
        }
      } else {
        if (!haveBestOut || rew > bestOutQ) {
          haveBestOut = true;
          bestOutQ = rew;
          bestOutAct = packPolicyAction(INVALID_BOARD_ID, lc);
        }
      }
    }
  }

  if constexpr (BoundaryFn::enabled) {
    if (bestOutWrite != nullptr) {
      *bestOutWrite = haveBestOut ? bestOutAct : packPolicyAction(INVALID_BOARD_ID, 0);
    }
  }

  double bestQ = 0.0;
  uint32_t bestAct = packPolicyAction(INVALID_BOARD_ID, 0);
  if (haveBestOut) {
    bestQ = bestOutQ;
    bestAct = bestOutAct;
    if (haveBestIn && bestInQ > bestQ) {
      bestQ = bestInQ;
      bestAct = bestInAct;
    }
  } else if (haveBestIn) {
    bestQ = bestInQ;
    bestAct = bestInAct;
  }

  if constexpr (RecordActions) {
    if (outAction != nullptr) {
      *outAction = bestAct;
    }
  }
  return bestQ;
}

inline bool initializeNnbValuesFromWarmStart(const std::vector<BoardKey> &sortedKeys,
                                             const MappedNnbTablebase &initTb, double initScale,
                                             std::vector<double> &vCur, size_t &outMatched,
                                             std::string &errOut) {
  outMatched = 0;
  if (!std::isfinite(initScale) || initScale <= 0.0) {
    errOut = "Invalid initScale (must be finite and > 0)";
    return false;
  }
  const uint64_t initCount = initTb.size();
  if (initCount == 0 || sortedKeys.empty()) {
    return true;
  }
  uint64_t j = 0;
  BoardKey prevKey{};
  bool havePrev = false;
  float row[NUM_PIECES];

  auto advanceInit = [&](uint64_t &idx) -> bool {
    const BoardKey k = initTb.keyAt(idx);
    if (havePrev && k <= prevKey) {
      errOut = "Warm-start SRTBN002 keys are not strictly sorted ascending";
      return false;
    }
    prevKey = k;
    havePrev = true;
    ++idx;
    return true;
  };

  for (size_t i = 0; i < sortedKeys.size() && j < initCount; ++i) {
    const BoardKey target = sortedKeys[i];
    while (j < initCount && initTb.keyAt(j) < target) {
      if (!advanceInit(j)) {
        return false;
      }
    }
    if (j < initCount && initTb.keyAt(j) == target) {
      initTb.copyPieceValuesAt(j, row);
      double *dst = &vCur[i * NUM_PIECES];
      for (int p = 0; p < NUM_PIECES; ++p) {
        if (!std::isfinite(row[p]) || row[p] < 0.0f) {
          errOut = "Warm-start SRTBN002 contains non-finite or negative piece value";
          return false;
        }
        const double scaled = static_cast<double>(row[p]) * initScale;
        if (!std::isfinite(scaled) || scaled < 0.0) {
          errOut = "Warm-start piece value overflowed after initScale";
          return false;
        }
        dst[p] = scaled;
      }
      ++outMatched;
      if (!advanceInit(j)) {
        return false;
      }
    }
  }
  return true;
}

template <typename BoundaryFn>
inline bool runNnbPolicyImprovementSweep20(
    const std::vector<BoardKey> &sortedKeys, int gravity, const FlatBoardIndex &index,
    const TransitionProbMatrix &transProb, const StepDiscountTable20 &disc,
    const BoundaryFn &boundaryFn, std::vector<SoftBoundaryCacheNnb20> *threadCaches,
    PolicyActionStore20 *bestOutStore, bool writeBestOut, PersistentWorkerPool &pool,
    size_t minParallelBoards, const std::vector<double> &vCur, std::vector<double> &vNext,
    PolicyActionStore20 &policyStore, double &outMaxDiff, double &outMaxVal, std::string &errOut) {
  const size_t n = sortedKeys.size();
  const int threads = pool.numThreads();
  const size_t chunkStride =
      policyStore.isDisk() ? PolicyActionStore20::CHUNK_BOARDS : std::max<size_t>(1, n);
  double sweepMaxDiff = 0.0;
  double sweepMaxVal = 0.0;
  std::vector<double> threadMaxDiff(static_cast<size_t>(threads), 0.0);
  std::vector<double> threadMaxVal(static_cast<size_t>(threads), 0.0);
  std::atomic<bool> sawNonFinite{false};
  std::atomic<bool> sawOverflow{false};

  for (size_t chunkBegin = 0; chunkBegin < n; chunkBegin += chunkStride) {
    const size_t chunkEnd = std::min(n, chunkBegin + chunkStride);
    const size_t chunkCount = chunkEnd - chunkBegin;
    uint32_t *chunkActions = policyStore.beginWriteChunk(chunkBegin, chunkCount);
    uint32_t *chunkBestOutWrite = nullptr;
    const uint32_t *chunkBestOutRead = nullptr;
    if constexpr (BoundaryFn::enabled) {
      if (bestOutStore != nullptr) {
        if (writeBestOut) {
          chunkBestOutWrite = bestOutStore->beginWriteChunk(chunkBegin, chunkCount);
        } else {
          chunkBestOutRead = bestOutStore->readChunk(chunkBegin, chunkCount, &errOut);
          if (chunkBestOutRead == nullptr) {
            return false;
          }
        }
      }
    }
    std::fill(threadMaxDiff.begin(), threadMaxDiff.end(), 0.0);
    std::fill(threadMaxVal.begin(), threadMaxVal.end(), 0.0);

    runDynamicBoardChunks(pool, chunkBegin, chunkEnd, minParallelBoards, [&](int tid, auto &&next) {
      PlacementList pl;
      SoftBoundaryCacheNnb20 *cache =
          (threadCaches != nullptr) ? &(*threadCaches)[static_cast<size_t>(tid)] : nullptr;
      double localMaxDiff = 0.0;
      double localMaxVal = 0.0;
      bool localOverflow = false;
      size_t subBegin = 0;
      size_t subEnd = 0;

      while (next(subBegin, subEnd)) {
        for (size_t i = subBegin; i < subEnd; ++i) {
          const Board20 board = Board20::fromKey(sortedKeys[i]);
          const TuckSetupInfo tucks = computeTuckSetupInfo(board);
          const size_t localIdx = i - chunkBegin;
          uint32_t *boardActions = &chunkActions[localIdx * NNB_ACTIONS_PER_BOARD];
          uint32_t *boardBestOutWrite = (chunkBestOutWrite != nullptr)
                                            ? &chunkBestOutWrite[localIdx * NNB_ACTIONS_PER_BOARD]
                                            : nullptr;
          const uint32_t *boardBestOutRead =
              (chunkBestOutRead != nullptr) ? &chunkBestOutRead[localIdx * NNB_ACTIONS_PER_BOARD]
                                            : nullptr;

          double qPiece[NUM_PIECES];
          for (int c = 0; c < NUM_PIECES; ++c) {
            qPiece[c] = computeNnbPieceBackup20<true>(
                board, tucks, c, gravity, index, vCur, disc, boundaryFn, cache,
                (boardBestOutRead != nullptr) ? &boardBestOutRead[c] : nullptr, pl,
                &boardActions[c], (boardBestOutWrite != nullptr) ? &boardBestOutWrite[c] : nullptr,
                &localOverflow);
          }
          const double *oldRow = &vCur[i * NUM_PIECES];
          double *newRow = &vNext[i * NUM_PIECES];
          for (int p = 0; p < NUM_PIECES; ++p) {
            const auto &probs = transProb[static_cast<size_t>(p)];
            double vp = 0.0;
            for (int c = 0; c < NUM_PIECES; ++c) {
              vp += probs[static_cast<size_t>(c)] * qPiece[c];
            }
            newRow[p] = vp;
            if (!std::isfinite(vp)) {
              sawNonFinite.store(true, std::memory_order_relaxed);
            } else {
              if (vp > localMaxVal) {
                localMaxVal = vp;
              }
              const double diff = std::abs(vp - oldRow[p]);
              if (diff > localMaxDiff) {
                localMaxDiff = diff;
              }
            }
          }
        }
      }
      if (localOverflow) {
        sawOverflow.store(true, std::memory_order_relaxed);
      }
      threadMaxDiff[static_cast<size_t>(tid)] = localMaxDiff;
      threadMaxVal[static_cast<size_t>(tid)] = localMaxVal;
    });

    if (sawNonFinite.load(std::memory_order_relaxed)) {
      errOut = "Non-finite value encountered during NNB policy-improvement sweep";
      return false;
    }
    if (sawOverflow.load(std::memory_order_relaxed)) {
      errOut = "Soft-boundary terminal payoff exceeded TERMINAL_MAX_PAYOFF ("
               + std::to_string(TERMINAL_MAX_PAYOFF)
               + ")";
      return false;
    }
    sweepMaxDiff =
        std::max(sweepMaxDiff, *std::max_element(threadMaxDiff.begin(), threadMaxDiff.end()));
    sweepMaxVal =
        std::max(sweepMaxVal, *std::max_element(threadMaxVal.begin(), threadMaxVal.end()));

    if (!policyStore.finishWriteChunk(chunkBegin, chunkCount, &errOut)) {
      return false;
    }
    if constexpr (BoundaryFn::enabled) {
      if (bestOutStore != nullptr && writeBestOut) {
        if (!bestOutStore->finishWriteChunk(chunkBegin, chunkCount, &errOut)) {
          return false;
        }
      }
    }
  }
  outMaxDiff = sweepMaxDiff;
  outMaxVal = sweepMaxVal;
  return true;
}

inline bool runNnbPolicyEvalSweep20(size_t numBoards, const TransitionProbMatrix &transProb,
                                    const StepDiscountTable20 &disc, PersistentWorkerPool &pool,
                                    size_t minParallelBoards, const std::vector<double> &vCur,
                                    std::vector<double> &vNext, PolicyActionStore20 &policyStore,
                                    double &outMaxDiff, double &outMaxVal, std::string &errOut) {
  const int threads = pool.numThreads();
  const size_t chunkStride =
      policyStore.isDisk() ? PolicyActionStore20::CHUNK_BOARDS : std::max<size_t>(1, numBoards);
  double sweepMaxDiff = 0.0;
  double sweepMaxVal = 0.0;
  std::vector<double> threadMaxDiff(static_cast<size_t>(threads), 0.0);
  std::vector<double> threadMaxVal(static_cast<size_t>(threads), 0.0);
  std::atomic<bool> sawNonFinite{false};

  for (size_t chunkBegin = 0; chunkBegin < numBoards; chunkBegin += chunkStride) {
    const size_t chunkEnd = std::min(numBoards, chunkBegin + chunkStride);
    const size_t chunkCount = chunkEnd - chunkBegin;
    const uint32_t *chunkActions = policyStore.readChunk(chunkBegin, chunkCount, &errOut);
    if (chunkActions == nullptr) {
      return false;
    }
    std::fill(threadMaxDiff.begin(), threadMaxDiff.end(), 0.0);
    std::fill(threadMaxVal.begin(), threadMaxVal.end(), 0.0);

    pool.runSubrange(
        chunkBegin, chunkEnd, minParallelBoards, [&](int tid, size_t subBegin, size_t subEnd) {
          double localMaxDiff = 0.0;
          double localMaxVal = 0.0;
          bool localNonFinite = false;
          const StepDiscountTable20 localDisc = disc;
          const double *__restrict__ vCurPtr = vCur.data();
          double *__restrict__ vNextPtr = vNext.data();
          const uint32_t *__restrict__ chunkActPtr = chunkActions;
          const size_t localChunkBegin = chunkBegin;

          constexpr size_t PREFETCH_AHEAD = 8;
          const size_t zeroRowBase = numBoards * NUM_PIECES;
          for (size_t i = subBegin; i < subEnd; ++i) {
            if (i + PREFETCH_AHEAD < subEnd) {
              const uint32_t *pfActs =
                  &chunkActPtr[(i + PREFETCH_AHEAD - localChunkBegin) * NNB_ACTIONS_PER_BOARD];
              for (int c = 0; c < NUM_PIECES; ++c) {
                const uint32_t pfPacked = pfActs[c];
                if (!isTerminalPayoff(pfPacked)) {
                  const uint32_t pfRaw = pfPacked & ACTION_CHILD_MASK;
                  const size_t pfIdx =
                      (pfRaw == ACTION_OUT_CHILD)
                          ? zeroRowBase
                          : (static_cast<size_t>(pfRaw) * NUM_PIECES + static_cast<size_t>(c));
                  __builtin_prefetch(&vCurPtr[pfIdx], 0, 1);
                }
              }
            }
            const uint32_t *boardActions =
                &chunkActPtr[(i - localChunkBegin) * NNB_ACTIONS_PER_BOARD];
            double qPiece[NUM_PIECES];
            for (int c = 0; c < NUM_PIECES; ++c) {
              const uint32_t packed = boardActions[c];
              if (isTerminalPayoff(packed)) {
                qPiece[c] = unpackTerminalPayoff(packed);
              } else {
                const uint8_t lc = unpackPolicyLines(packed);
                const uint32_t rawChild = packed & ACTION_CHILD_MASK;
                const size_t childIdx =
                    (rawChild == ACTION_OUT_CHILD)
                        ? zeroRowBase
                        : (static_cast<size_t>(rawChild) * NUM_PIECES + static_cast<size_t>(c));
                qPiece[c] = REWARD_NORM_TETRIS[lc] + localDisc.f[lc] * vCurPtr[childIdx];
              }
            }
            const double *oldRow = &vCurPtr[i * NUM_PIECES];
            double *__restrict__ newRow = &vNextPtr[i * NUM_PIECES];
            for (int p = 0; p < NUM_PIECES; ++p) {
              const auto &probs = transProb[static_cast<size_t>(p)];
              double vp = 0.0;
              for (int c = 0; c < NUM_PIECES; ++c) {
                vp += probs[static_cast<size_t>(c)] * qPiece[c];
              }
              newRow[p] = vp;
              if (!std::isfinite(vp)) {
                localNonFinite = true;
              } else {
                if (vp > localMaxVal) {
                  localMaxVal = vp;
                }
                const double diff = std::abs(vp - oldRow[p]);
                if (diff > localMaxDiff) {
                  localMaxDiff = diff;
                }
              }
            }
          }
          if (localNonFinite) {
            sawNonFinite.store(true, std::memory_order_relaxed);
          }
          threadMaxDiff[static_cast<size_t>(tid)] = localMaxDiff;
          threadMaxVal[static_cast<size_t>(tid)] = localMaxVal;
        });

    if (sawNonFinite.load(std::memory_order_relaxed)) {
      errOut = "Non-finite value encountered during NNB policy-evaluation sweep";
      return false;
    }
    sweepMaxDiff =
        std::max(sweepMaxDiff, *std::max_element(threadMaxDiff.begin(), threadMaxDiff.end()));
    sweepMaxVal =
        std::max(sweepMaxVal, *std::max_element(threadMaxVal.begin(), threadMaxVal.end()));
  }
  outMaxDiff = sweepMaxDiff;
  outMaxVal = sweepMaxVal;
  return true;
}

template <typename BoundaryFn>
inline bool
computeExactNnbBellmanResidual20(const std::vector<BoardKey> &sortedKeys, int gravity,
                                 const FlatBoardIndex &index, const TransitionProbMatrix &transProb,
                                 const StepDiscountTable20 &disc, const BoundaryFn &boundaryFn,
                                 PolicyActionStore20 *bestOutStore, PersistentWorkerPool &pool,
                                 size_t minParallelBoards, const std::vector<double> &vCur,
                                 double &outResidual, std::string &errOut) {
  const size_t n = sortedKeys.size();
  const int threads = pool.numThreads();
  const bool useBestOut = BoundaryFn::enabled && (bestOutStore != nullptr);
  const size_t chunkStride = (useBestOut && bestOutStore->isDisk())
                                 ? PolicyActionStore20::CHUNK_BOARDS
                                 : std::max<size_t>(1, n);
  double maxResidual = 0.0;
  std::vector<double> threadMaxDiff(static_cast<size_t>(threads), 0.0);

  for (size_t chunkBegin = 0; chunkBegin < n; chunkBegin += chunkStride) {
    const size_t chunkEnd = std::min(n, chunkBegin + chunkStride);
    const size_t chunkCount = chunkEnd - chunkBegin;
    const uint32_t *chunkBestOutRead = nullptr;
    if constexpr (BoundaryFn::enabled) {
      if (useBestOut) {
        chunkBestOutRead = bestOutStore->readChunk(chunkBegin, chunkCount, &errOut);
        if (chunkBestOutRead == nullptr) {
          return false;
        }
      }
    }
    std::fill(threadMaxDiff.begin(), threadMaxDiff.end(), 0.0);

    pool.runSubrange(chunkBegin, chunkEnd, minParallelBoards,
                     [&](int tid, size_t subBegin, size_t subEnd) {
                       PlacementList pl;
                       double localMax = 0.0;
                       for (size_t i = subBegin; i < subEnd; ++i) {
                         const Board20 board = Board20::fromKey(sortedKeys[i]);
                         const TuckSetupInfo tucks = computeTuckSetupInfo(board);
                         const uint32_t *boardBestOutRead =
                             (chunkBestOutRead != nullptr)
                                 ? &chunkBestOutRead[(i - chunkBegin) * NNB_ACTIONS_PER_BOARD]
                                 : nullptr;
                         double qPiece[NUM_PIECES];
                         for (int c = 0; c < NUM_PIECES; ++c) {
                           qPiece[c] = computeNnbPieceBackup20<false>(
                               board, tucks, c, gravity, index, vCur, disc, boundaryFn,
                               static_cast<SoftBoundaryCacheNnb20 *>(nullptr),
                               (boardBestOutRead != nullptr) ? &boardBestOutRead[c] : nullptr, pl);
                         }
                         const double *curRow = &vCur[i * NUM_PIECES];
                         for (int p = 0; p < NUM_PIECES; ++p) {
                           const auto &probs = transProb[static_cast<size_t>(p)];
                           double vp = 0.0;
                           for (int c = 0; c < NUM_PIECES; ++c) {
                             vp += probs[static_cast<size_t>(c)] * qPiece[c];
                           }
                           const double diff = std::abs(vp - curRow[p]);
                           if (diff > localMax) {
                             localMax = diff;
                           }
                         }
                       }
                       threadMaxDiff[static_cast<size_t>(tid)] = localMax;
                     });

    maxResidual =
        std::max(maxResidual, *std::max_element(threadMaxDiff.begin(), threadMaxDiff.end()));
  }
  outResidual = maxResidual;
  return true;
}

template <typename BoundaryFn>
inline void solve20NnbMPIImpl(const std::vector<BoardKey> &sortedKeys, const SolveConfig20 &baseCfg,
                              const BoundaryFn &boundaryFn, const MappedNnbTablebase *initTb,
                              SolveResult20 &res) {
  const auto tStart = std::chrono::steady_clock::now();
  const size_t n = sortedKeys.size();
  const int gravity = getGravity20(baseCfg.level);
  const int threads = std::max(1, baseCfg.numThreads);
  constexpr size_t vpb = static_cast<size_t>(NUM_PIECES);

  FlatBoardIndex index;
  if (!index.build(sortedKeys, &res.error)) {
    return;
  }

  // NNB policy words are 7 uint32_t/board (28 B/board); dividing by (2 * storeCount) caps auto
  // RAM policy storage at ~420 MB (15M boards hard, 7.5M soft) before streaming to SSD.
  constexpr size_t storeCount = BoundaryFn::enabled ? 2 : 1;
  const size_t diskThreshold = (baseCfg.autoDiskThresholdBoards > 0)
                                   ? baseCfg.autoDiskThresholdBoards
                                   : NNB_DEFAULT_AUTO_DISK_THRESHOLD_BOARDS;
  const size_t effectiveDiskThreshold = diskThreshold / (2 * storeCount);
  const bool useDiskPolicy =
      (baseCfg.policyCacheMode == PolicyCacheMode::Disk)
      || (baseCfg.policyCacheMode == PolicyCacheMode::Auto && n > effectiveDiskThreshold);
  res.usedDiskPolicyCache = useDiskPolicy;

  PolicyActionStore20 policyStore;
  if (!policyStore.init(n, useDiskPolicy, &res.error, NNB_ACTIONS_PER_BOARD)) {
    return;
  }

  std::unique_ptr<PolicyActionStore20> bestOutStore;
  if constexpr (BoundaryFn::enabled) {
    bestOutStore = std::make_unique<PolicyActionStore20>();
    if (!bestOutStore->init(n, useDiskPolicy, &res.error, NNB_ACTIONS_PER_BOARD)) {
      return;
    }
  }

  if (n > (std::numeric_limits<size_t>::max() / vpb) - 1) {
    res.error = "Value buffer allocation overflow";
    return;
  }
  // Extra zero sentinel row at index n avoids conditional branches in inner eval sweeps.
  std::vector<double> vCur((n + 1) * vpb, 0.0);
  std::vector<double> vNext((n + 1) * vpb, 0.0);

  if (initTb != nullptr && initTb->isLoaded()) {
    initTb->adviseSequential();
    const bool warmOk = initializeNnbValuesFromWarmStart(sortedKeys, *initTb, baseCfg.initScale,
                                                         vCur, res.warmStartMatched, res.error);
    // Drop warm-start mmap pages immediately before MPI sweeps begin.
    initTb->adviseDontNeed();
    if (!warmOk) {
      return;
    }
  }

  const auto transProb = buildTransitionProbMatrix(baseCfg.rngMode);
  std::array<double, NUM_PIECES> openingProb{};
  for (int c = 0; c < NUM_PIECES; ++c) {
    openingProb[static_cast<size_t>(c)] = openingPieceProb(baseCfg.rngMode, c);
  }
  const StepDiscountTable20 disc = StepDiscountTable20::make(baseCfg.gamma, baseCfg.discountMode);
  PersistentWorkerPool pool(threads);

  std::unique_ptr<std::vector<SoftBoundaryCacheNnb20>> threadCaches;
  if constexpr (BoundaryFn::enabled) {
    threadCaches =
        std::make_unique<std::vector<SoftBoundaryCacheNnb20>>(static_cast<size_t>(threads));
  }

  const uint32_t emptyId = index.find(EMPTY_BOARD_KEY);
  auto currentEmptyEv = [&]() -> double {
    if (emptyId == INVALID_BOARD_ID) {
      return MISSING_BOARD_VALUE;
    }
    double ev = 0.0;
    const double *row = &vCur[static_cast<size_t>(emptyId) * NUM_PIECES];
    for (int c = 0; c < NUM_PIECES; ++c) {
      ev += openingProb[static_cast<size_t>(c)] * row[c];
    }
    return ev;
  };

  for (int outer = 1; outer <= baseCfg.maxOuterIterations; ++outer) {
    const auto tIter = std::chrono::steady_clock::now();
    const bool writeBestOut = (outer == 1);
    double outerDiff = 0.0;
    double outerMaxV = 0.0;

    if (!runNnbPolicyImprovementSweep20(
            sortedKeys, gravity, index, transProb, disc, boundaryFn,
            writeBestOut ? threadCaches.get() : nullptr, bestOutStore.get(), writeBestOut, pool,
            baseCfg.minParallelBoards, vCur, vNext, policyStore, outerDiff, outerMaxV, res.error)) {
      return;
    }
    if (writeBestOut && threadCaches != nullptr) {
      threadCaches.reset(); // Release ~19 MB/worker cache immediately after iter 1.
    }

    vCur.swap(vNext);
    res.outerIterations = outer;
    res.finalOuterDiff = outerDiff;
    res.maxValue = outerMaxV;

    if (outerMaxV > baseCfg.maxValueDivergenceGuard) {
      res.error = "Divergence guard tripped: maxV="
                  + std::to_string(outerMaxV)
                  + " exceeded ceiling "
                  + std::to_string(baseCfg.maxValueDivergenceGuard);
      return;
    }

    int innerRan = 0;
    double lastInnerDiff = 0.0;
    if (outerDiff > baseCfg.tolerance && baseCfg.innerEvalSweeps > 0) {
      const double innerStop =
          std::max(baseCfg.tolerance * baseCfg.innerStopRatio, outerDiff * baseCfg.innerStopRatio);
      for (int inner = 1; inner <= baseCfg.innerEvalSweeps; ++inner) {
        double innerDiff = 0.0;
        double innerMaxV = 0.0;
        if (!runNnbPolicyEvalSweep20(n, transProb, disc, pool, baseCfg.minParallelBoards, vCur,
                                     vNext, policyStore, innerDiff, innerMaxV, res.error)) {
          return;
        }
        vCur.swap(vNext);
        ++innerRan;
        ++res.totalInnerSweeps;
        lastInnerDiff = innerDiff;
        res.maxValue = innerMaxV;
        if (innerMaxV > baseCfg.maxValueDivergenceGuard) {
          res.error = "Divergence guard tripped in inner sweep: maxV=" + std::to_string(innerMaxV);
          return;
        }
        if (innerDiff <= innerStop) {
          break;
        }
      }
    }

    if (baseCfg.verbose) {
      const double iterSec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tIter).count();
      fprintf(stderr,
              "[nnb-mpi] outer=%2d inner=%3d outerDiff=%.3e innerDiff=%.3e maxV=%.4f E[V(0)]=%.6f "
              "(%.2fs)\n",
              outer, innerRan, outerDiff, lastInnerDiff, res.maxValue, currentEmptyEv(), iterSec);
      fflush(stderr);
    }

    if (outerDiff <= baseCfg.tolerance) {
      res.converged = true;
      break;
    }
  }

  // Release vNext and policyStore before exact residual check to lower peak RAM at 20M-50M scale.
  std::vector<double>().swap(vNext);
  policyStore.close();

  if (!computeExactNnbBellmanResidual20(sortedKeys, gravity, index, transProb, disc, boundaryFn,
                                        bestOutStore.get(), pool, baseCfg.minParallelBoards, vCur,
                                        res.bellmanResidual, res.error)) {
    return;
  }

  res.emptyBoardValue = currentEmptyEv();
  vCur.resize(n * vpb); // Drop trailing zero sentinel row.
  res.values = std::move(vCur);
  res.elapsedSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
  res.ok = true;
}

} // namespace detail

// Solves stationary 20-row No-Next-Box MDP V(b, prev) using Modified Policy Iteration.
// On success, res.values stores flat numBoards * NUM_PIECES doubles for V(b, prev).
// Enforces boundaryScale in (0, 1.0] (never amplifying out-of-TB boundary predictions > 1.0).
template <typename BoundaryFn = NoOpNnbBoundaryEval20>
inline SolveResult20 solve20NnbMPI(const std::vector<BoardKey> &sortedKeys,
                                   const SolveConfig20 &cfg,
                                   const BoundaryFn &boundaryFn = NoOpNnbBoundaryEval20{},
                                   const MappedNnbTablebase *initTb = nullptr) {
  SolveResult20 res{};
  if (!std::isfinite(cfg.gamma) || cfg.gamma <= 0.0 || cfg.gamma > 1.0) {
    res.error = "Invalid gamma (must be in (0, 1])";
    return res;
  }
  if (!std::isfinite(cfg.tolerance) || cfg.tolerance <= 0.0) {
    res.error = "Invalid tolerance (must be > 0)";
    return res;
  }
  if (cfg.level != 18 && cfg.level != 19 && cfg.level != 29) {
    res.error = "Unsupported level (expected 18, 19, or 29)";
    return res;
  }
  if (cfg.inputSpeed != InputSpeed::Hz10) {
    res.error = "NNB stationary solver only supports 10hz input speed";
    return res;
  }
  if (cfg.maxOuterIterations <= 0) {
    res.error = "Invalid maxOuterIterations (must be >= 1)";
    return res;
  }
  if (cfg.innerEvalSweeps < 0) {
    res.error = "Invalid innerEvalSweeps (must be >= 0)";
    return res;
  }
  if (!std::isfinite(cfg.maxValueDivergenceGuard) || cfg.maxValueDivergenceGuard <= 0.0) {
    res.error = "Invalid maxValueDivergenceGuard (must be finite and > 0)";
    return res;
  }
  if (!std::isfinite(cfg.innerStopRatio) || cfg.innerStopRatio < 0.0) {
    res.error = "Invalid innerStopRatio (must be finite and >= 0)";
    return res;
  }
  if (!std::isfinite(cfg.initScale) || cfg.initScale <= 0.0) {
    res.error = "Invalid initScale (must be finite and > 0)";
    return res;
  }
  if constexpr (BoundaryFn::enabled) {
    const double mgn = static_cast<double>(boundaryFn.margin());
    if (!std::isfinite(mgn) || mgn < 0.0) {
      res.error = "Invalid boundaryMargin (must be finite and >= 0)";
      return res;
    }
    double sc = 1.0;
    if (detail::extractBoundaryScale(boundaryFn, sc)
        && (!std::isfinite(sc) || sc <= 0.0 || sc > 1.0)) {
      res.error = "Invalid boundaryScale (must be finite and in (0, 1.0])";
      return res;
    }
  }
  if (sortedKeys.size() >= static_cast<size_t>(ACTION_OUT_CHILD)) {
    res.error = "Board count exceeds 28-bit policy childId capacity";
    return res;
  }
  if (!detail::validateSortedKeys(sortedKeys, &res.error)) {
    return res;
  }
  if (sortedKeys.empty()) {
    res.ok = true;
    res.converged = true;
    return res;
  }
  detail::solve20NnbMPIImpl(sortedKeys, cfg, boundaryFn, initTb, res);
  return res;
}

inline MaxValueBoardSummary20 summarizeMaxValueBoardNnb20(const std::vector<BoardKey> &keys,
                                                          const std::vector<double> &values,
                                                          double gamma,
                                                          DiscountMode discountMode) noexcept {
  MaxValueBoardSummary20 out{};
  out.theoreticalMax = theoreticalMaxStationaryValue20(gamma, discountMode);
  constexpr size_t vpb = static_cast<size_t>(NUM_PIECES);
  if (keys.empty() || values.size() != keys.size() * vpb) {
    return out;
  }
  size_t bestIdx = 0;
  double bestVal = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < values.size(); ++i) {
    if (std::isfinite(values[i]) && values[i] > bestVal) {
      bestVal = values[i];
      bestIdx = i;
    }
  }
  if (!std::isfinite(bestVal)) {
    return out;
  }
  out.found = true;
  out.maxValue = bestVal;
  out.boardIndex = bestIdx / vpb;
  out.pieceIndex = static_cast<int>(bestIdx % vpb);
  out.dasBucket = 0;
  const BoardKey k = keys[out.boardIndex];
  out.maxHeight = boardKeyMaxHeight(k);
  out.numHoles = boardKeyNumHoles(k);
  out.hasHoles = (out.numHoles > 0);
  const Board20 b = Board20::fromKey(k);
  for (int col = 0; col < BOARD_WIDTH; ++col) {
    out.surface[static_cast<size_t>(col)] = static_cast<int>(b.surface[col]);
  }
  out.exceedsTheoreticalMax =
      std::isfinite(out.theoreticalMax) && (out.maxValue > out.theoreticalMax + 1e-6);
  return out;
}

// Exact Soft-Boundary Monte Carlo verifier matching solve20NnbMPI's Bellman equation, terminal
// quantization, and !fitsKey -> 0.0 gate. Supports IndexedNnbTablebase and MappedNnbTablebase.
// SoftMcResult20::exitRate is stored in [0, 100] percent.
template <typename NnbTbType, typename BoundaryFn = NoOpNnbBoundaryEval20>
inline SoftMcResult20
evaluateSoftBoundaryMcNnb20(const NnbTbType &tb, int numGames, uint64_t seed, int numThreads,
                            const BoundaryFn &boundaryFn = NoOpNnbBoundaryEval20{},
                            int maxStepsPerGame = 25000) {
  static_assert(std::is_same_v<NnbTbType, IndexedNnbTablebase>
                    || std::is_same_v<NnbTbType, MappedNnbTablebase>,
                "evaluateSoftBoundaryMcNnb20 requires IndexedNnbTablebase or MappedNnbTablebase");
  SoftMcResult20 stats{};
  if (!tb.isLoaded() || numGames <= 0) {
    return stats;
  }
  const RngMode rngMode = tb.rngMode();
  const int gravity = getGravity20(tb.level());
  const StepDiscountTable20 disc = StepDiscountTable20::make(tb.gamma(), tb.discountMode());
  const int threads = std::max(1, std::min(numThreads, numGames));

  struct ThreadAcc {
    uint64_t steps = 0;
    uint64_t outTerms = 0;
  };
  std::vector<double> returns(static_cast<size_t>(numGames), 0.0);
  std::vector<ThreadAcc> accs(static_cast<size_t>(threads));
  detail::PersistentWorkerPool pool(threads);

  pool.run([&](int tid) {
    const int gBegin = static_cast<int>((static_cast<int64_t>(numGames) * tid) / threads);
    const int gEnd = static_cast<int>((static_cast<int64_t>(numGames) * (tid + 1)) / threads);
    PlacementList pl;
    uint16_t afterRows[BOARD_ROWS];
    uint16_t bestInRows[BOARD_ROWS];
    ThreadAcc local{};

    for (int g = gBegin; g < gEnd; ++g) {
      Rng rng(seed + static_cast<uint64_t>(g) * 1009ULL);
      Board20 board = Board20::empty();
      int curPiece = rng.sampleOpeningPiece(rngMode);
      double totalReturn = 0.0;
      double discPow = 1.0;

      for (int step = 0; step < maxStepsPerGame; ++step) {
        const TuckSetupInfo tucks = computeTuckSetupInfo(board);
        findPlacements10Hz(board, tucks, curPiece, gravity, pl);
        if (pl.count == 0) {
          break;
        }

        double bestInQ = 0.0;
        bool haveBestIn = false;
        uint8_t bestInLc = 0;

        double bestOutQ = 0.0;
        bool haveBestOut = false;

        for (int m = 0; m < pl.count; ++m) {
          const CompactPlacement &p = pl.data[m];
          const uint8_t lc = applyPlacement20(board, curPiece, p.rot, p.x, p.y, afterRows);
          const double rew = REWARD_NORM_TETRIS[lc];
          const double dFac = disc.f[lc];
          const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                          static_cast<int>(p.y)))
                                   : 0;
          BoardKey afterKey{};
          const bool fitsKey = encodeBoardKey(afterRows, afterKey, sr);
          double tbCont = 0.0;
          const bool inTb = fitsKey && tb.lookupContinuation(afterKey, curPiece, tbCont);
          if (inTb) {
            const double q = rew + dFac * tbCont;
            if (!haveBestIn || q > bestInQ) {
              haveBestIn = true;
              bestInQ = q;
              bestInLc = lc;
              std::memcpy(bestInRows, afterRows, sizeof(bestInRows));
            }
          } else {
            double qOut = rew;
            if constexpr (BoundaryFn::enabled) {
              double qRaw = rew;
              if (fitsKey) {
                const double cont = detail::evalOutContinuationNnb(
                    afterRows, afterKey, curPiece, boundaryFn,
                    static_cast<detail::SoftBoundaryCacheNnb20 *>(nullptr));
                qRaw = rew + dFac * cont;
              }
              qOut = unpackTerminalPayoff(packTerminalPayoff(qRaw));
            }
            if (!haveBestOut || qOut > bestOutQ) {
              haveBestOut = true;
              bestOutQ = qOut;
            }
          }
        }

        // Exact solver tie parity: bestOut wins exact ties against bestIn.
        const bool chooseIn = haveBestIn && (!haveBestOut || bestInQ > bestOutQ);
        ++local.steps;
        if (!chooseIn) {
          if (haveBestOut) {
            totalReturn += discPow * bestOutQ;
          }
          ++local.outTerms;
          break;
        }
        totalReturn += discPow * REWARD_NORM_TETRIS[bestInLc];
        discPow *= disc.f[bestInLc];
        board = Board20::fromRows(bestInRows);
        curPiece = rng.sampleNextPiece(rngMode, curPiece);
        if (discPow < 1e-12) {
          break;
        }
      }

      returns[static_cast<size_t>(g)] = totalReturn;
    }
    accs[static_cast<size_t>(tid)] = local;
  });

  double sum = 0.0;
  for (double r : returns) {
    sum += r;
  }
  const double dn = static_cast<double>(numGames);
  const double mean = sum / dn;
  double sumSqDiff = 0.0;
  for (double r : returns) {
    const double d = r - mean;
    sumSqDiff += d * d;
  }
  uint64_t totalSteps = 0;
  uint64_t totalOut = 0;
  for (const auto &a : accs) {
    totalSteps += a.steps;
    totalOut += a.outTerms;
  }
  const double var = (numGames > 1) ? (sumSqDiff / (dn - 1.0)) : 0.0;
  stats.numGames = numGames;
  stats.meanReturn = mean;
  stats.stdError = std::sqrt(var / dn);
  stats.meanSteps = static_cast<double>(totalSteps) / dn;
  stats.exitRate = 100.0 * static_cast<double>(totalOut) / dn;

  const double expected = tb.emptyBoardValue();
  if (!std::isfinite(expected) || expected < 0.0) {
    stats.zScore = std::numeric_limits<double>::quiet_NaN();
  } else if (stats.stdError > 1e-12) {
    stats.zScore = std::abs(stats.meanReturn - expected) / stats.stdError;
  } else if (std::abs(stats.meanReturn - expected) > 1e-6) {
    stats.zScore = std::numeric_limits<double>::infinity();
  } else {
    stats.zScore = 0.0;
  }
  return stats;
}

} // namespace das

#undef DAS_SOLVER_NOINLINE

#endif // DAS_TABLEBASE_SOLVER_20ROW_HPP
