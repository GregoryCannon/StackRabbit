#ifndef DAS_TABLEBASE_DAS_BFS_MOVE_GEN_HPP
#define DAS_TABLEBASE_DAS_BFS_MOVE_GEN_HPP

// Bit-parallel frame-exact BFS move & reaction-time generator with full NES DAS
// charge tracking and independent D-pad / rotate thumb cooldowns.
//
// State per frame f (all states on frame f share the same piece y from gravity):
//   - Position & rotation: uint64_t bitmask (4 rotations x 16-bit lanes; piece x in
//     [-2, 7] occupies bits [1..10], leaving guard bits 0 and 11..15 always 0).
//   - Bucket key: (heldDir in {none, L, R}, dasCharge in [0..16],
//     dpadCooldown in [0..7], rotCooldown in [0..7]) -> at most 3,264 buckets
//     (26 KB dense mask buffer, iterated sparsely via a generation-stamped active list).
//
// Input model (exact NES Shift -> Rotate -> Gravity frame ordering):
//   - D-pad thumb: >= dpadGapFrames empty frames between any two fresh D-pad
//     button-downs (default 7 -> 7.5 Hz taps). Continuous DAS hold is one press,
//     and after a held DAS shift dpadCooldown is already 0, so a 1-frame release
//     plus re-press ("X.X" quicktap) falls out naturally without chaining X.X.X.
//   - Rotate thumb (independent): >= rotGapFrames empty frames between any two
//     A/B button-downs (default 7 -> 7.5 Hz).
//   - ARE hold ('_') on spawn when dasCharge > 5 continues holding L or R from
//     frame 0 with dpadCooldown decremented (0 at standard spawn). Fresh
//     down-presses on frame 0 are also explored when 6 <= dasCharge <= 14 so
//     immediate frame-0 shifts and wall-charges to 16 remain reachable.
//   - Note on shiftCooldown: this model does NOT track shiftCooldown (always emits
//     shiftCooldown = 0 on adjStates and ignores input shiftCooldown). Do not pass
//     its adjStates directly into DasRtMoveTables with enableQuicktaps = false.
//   - Pre-reaction overhang tucks, wall-charge tucks, chained reversals, pole
//     vaults, and early quicktaps are all discovered natively with zero special cases.
//
// Sequence reconstruction:
//   - Normal search (searchMoves / searchRt) stores NO input strings and NO history
//     records (compile-time template specialization).
//   - reconstructSequence() / reconstructAdjPrefix() run a minimum-cost forward
//     DP over the exact reachable graph to pick the simplest valid NES frame string
//     (avoiding L<->R true-shift reversals first, then button presses where a
//     trailing pure 'l'/'r' wall-charge is free, then frames until only '.' and
//     pure 'l'/'r' remain, then avoiding unneeded wall-charges).
//     Outputs can be verified externally via das::ref::validateNesInputSequence.

#include "das_rt_move_gen.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace das {
namespace bfs {

inline constexpr int BFS_X_MIN = MIN_PIECE_X;
inline constexpr int BFS_X_MAX = MAX_PIECE_X;
inline constexpr int BFS_X_OFFSET = 3; // x in [-2..7] -> bit [1..10]
inline constexpr int BFS_NUM_X = BFS_X_MAX - BFS_X_MIN + 1;
inline constexpr int BFS_Y_MIN = MIN_PIECE_Y;
inline constexpr int BFS_Y_MAX = MAX_PIECE_Y;
inline constexpr int BFS_Y_OFFSET = Y_ROW_OFFSET; // y in [-2..18] -> idx [0..20]
inline constexpr int BFS_NUM_Y = BFS_Y_MAX - BFS_Y_MIN + 1;

inline constexpr int HELD_COUNT = 3;                    // 0 = none, 1 = left (-1), 2 = right (+1)
inline constexpr int DAS_COUNT = DAS_MAX_CHARGE + 1;    // 0..16
inline constexpr int CD_COUNT = DAS_MAX_GAP_FRAMES + 1; // 0..7
inline constexpr int NUM_BUCKETS = HELD_COUNT * DAS_COUNT * CD_COUNT * CD_COUNT; // 3264

inline constexpr char INPUT_TABLE[3][3] = {
    {'F', 'L', 'E'}, // shift -1: rot -1, 0, +1
    {'B', '.', 'A'}, // shift  0: rot -1, 0, +1
    {'G', 'R', 'I'}, // shift +1: rot -1, 0, +1
};

inline constexpr uint16_t REV5_TABLE[32] = {
    0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30,
    1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31,
};

inline constexpr uint16_t packBucket(int heldIdx, int das, int dpadCd, int rotCd) noexcept {
  return static_cast<uint16_t>((((heldIdx * DAS_COUNT + das) * CD_COUNT) + dpadCd) * CD_COUNT
                               + rotCd);
}

inline constexpr void unpackBucket(uint16_t b, int &heldIdx, int &das, int &dpadCd,
                                   int &rotCd) noexcept {
  // Avoid integer division/modulo by non-power-of-two constants (17, 1088).
  const int v = static_cast<int>(b);
  const int hd = v >> 6; // 0..50
  heldIdx = (hd >= 2 * DAS_COUNT) ? 2 : ((hd >= DAS_COUNT) ? 1 : 0);
  das = hd - heldIdx * DAS_COUNT;
  dpadCd = (v >> 3) & 7;
  rotCd = v & 7;
}

inline constexpr int heldDirToIdx(int heldDir) noexcept {
  return (heldDir < 0) ? 1 : ((heldDir > 0) ? 2 : 0);
}

inline constexpr int heldIdxToDir(int heldIdx) noexcept {
  return (heldIdx == 1) ? -1 : ((heldIdx == 2) ? 1 : 0);
}

inline constexpr uint64_t stateBit(int rot, int x) noexcept {
  return 1ULL << ((rot << 4) + (x + BFS_X_OFFSET));
}

inline uint64_t rotateCwMask(uint64_t mask, int numOrients) noexcept {
  if (numOrients == 4) {
    return (mask << 16) | (mask >> 48);
  }
  return ((mask & 0xFFFFULL) << 16) | ((mask >> 16) & 0xFFFFULL);
}

inline uint64_t rotateCcwMask(uint64_t mask) noexcept { return (mask >> 16) | (mask << 48); }

inline char makeFrameChar(int shiftDir, int rotDelta, bool didShift) noexcept {
  char c = INPUT_TABLE[shiftDir + 1][rotDelta + 1];
  if (shiftDir != 0 && !didShift && c != '.') {
    c = static_cast<char>(c + ('a' - 'A'));
  }
  return c;
}

inline int charShiftDir(char c) noexcept {
  switch (c) {
  case 'L':
  case 'E':
  case 'F':
  case 'l':
  case 'e':
  case 'f':
    return -1;
  case 'R':
  case 'I':
  case 'G':
  case 'r':
  case 'i':
  case 'g':
    return 1;
  default:
    return 0;
  }
}

inline int charRotDelta(char c) noexcept {
  switch (c) {
  case 'A':
  case 'E':
  case 'I':
  case 'a':
  case 'e':
  case 'i':
    return 1;
  case 'B':
  case 'F':
  case 'G':
  case 'b':
  case 'f':
  case 'g':
    return -1;
  default:
    return 0;
  }
}

inline bool charIsUpper(char c) noexcept { return c >= 'A' && c <= 'Z'; }

enum class PhantomDomMode : uint8_t {
  Exact = 0,         // lossless: heldDir==0 max das + strict (dpadCd, rotCd) dominance
  MaxDasPerCd = 1,   // lossy heuristic: keep max das per (x, y, rot, heldDir, dpadCd, rotCd)
  MaxDasPerHeld = 2, // lossy heuristic: keep max eff das (15==16), then min dp+rp/dp, tie 16>15
};

struct DasBfsConfig {
  int gravity = GRAVITY_L19; // 1 (L29), 2 (L19), 3 (L18)
  int reactionTime = 18;     // 0 = no RT split; >0 = capture mid-air states at frame == RT
  int dpadGapFrames = 7;     // empty frames between fresh D-pad down-presses (0..7; 7 -> 7.5 Hz)
  int rotGapFrames = 7;      // empty frames between A/B down-presses (0..7; 7 -> 7.5 Hz)
  PhantomDomMode phantomDom = PhantomDomMode::MaxDasPerHeld;
  bool domCdActive = true; // lossless active-frontier dominance (cooldowns, h==0 das, 16>15, rem)

  bool operator==(const DasBfsConfig &o) const noexcept {
    return gravity == o.gravity
           && reactionTime == o.reactionTime
           && dpadGapFrames == o.dpadGapFrames
           && rotGapFrames == o.rotGapFrames
           && phantomDom == o.phantomDom
           && domCdActive == o.domCdActive;
  }
  bool operator!=(const DasBfsConfig &o) const noexcept { return !(*this == o); }

  bool isValid() const noexcept {
    return gravity >= 1
           && gravity <= 3
           && reactionTime >= 0
           && reactionTime < DAS_MAX_SIM_FRAMES
           && dpadGapFrames >= 0
           && dpadGapFrames <= DAS_MAX_GAP_FRAMES
           && rotGapFrames >= 0
           && rotGapFrames <= DAS_MAX_GAP_FRAMES
           && static_cast<uint8_t>(phantomDom)
                  <= static_cast<uint8_t>(PhantomDomMode::MaxDasPerHeld);
  }
};

// Reusable across calls via clear() to avoid per-call heap allocations after warmup.
struct DasBfsRtResult {
  std::vector<CompactPlacement> uniqueCells;
  std::vector<AdjEdge> earlyMoves;
  std::vector<DasStartState> adjStates;
  std::vector<uint32_t> adjMoveOffset;
  std::vector<AdjEdge> adjEdges;
  bool overflowed = false; // true if uniqueCells or LockTable hit DAS_MAX_LOCK_MOVES (256)

  void clear() noexcept {
    uniqueCells.clear();
    earlyMoves.clear();
    adjStates.clear();
    adjMoveOffset.clear();
    adjMoveOffset.push_back(0);
    adjEdges.clear();
    overflowed = false;
  }
};

namespace detail {

struct RotGeom {
  uint16_t validXMask = 0;
  int maxY = -100;
  int numCells = 0;
  int cellRow[4] = {};
  int cellCol[4] = {};
};

struct PieceGeom {
  int numOrients = 0;
  int rotMask = 0;
  RotGeom rots[4];
};

struct AllPieceGeom {
  PieceGeom pieces[NUM_PIECES];
};

inline AllPieceGeom buildAllPieceGeom() noexcept {
  AllPieceGeom all{};
  for (int p = 0; p < NUM_PIECES; ++p) {
    const PieceDef20 &pd = PIECES_20[p];
    PieceGeom &g = all.pieces[p];
    g.numOrients = pd.numOrientations;
    g.rotMask = pd.numOrientations - 1;
    for (int r = 0; r < pd.numOrientations; ++r) {
      RotGeom &rg = g.rots[r];
      rg.maxY = pd.maxY[r];
      rg.numCells = 0;
      for (int dr = 0; dr < 4; ++dr) {
        const uint16_t rowBits = pd.rows[r][dr];
        if (rowBits == PIECE_NONE || rowBits == 0U) {
          continue;
        }
        for (int dc = 0; dc < 4; ++dc) {
          if (((rowBits >> (BOARD_WIDTH - 1 - dc)) & 1U) != 0U) {
            rg.cellRow[rg.numCells] = dr;
            rg.cellCol[rg.numCells] = dc;
            rg.numCells++;
          }
        }
      }
      uint16_t mask = 0;
      for (int x = BFS_X_MIN; x <= BFS_X_MAX; ++x) {
        bool ok = true;
        for (int k = 0; k < rg.numCells; ++k) {
          const int c = x + rg.cellCol[k];
          if (c < 0 || c >= BOARD_WIDTH) {
            ok = false;
            break;
          }
        }
        if (ok) {
          mask |= static_cast<uint16_t>(1U << (x + BFS_X_OFFSET));
        }
      }
      rg.validXMask = mask;
    }
  }
  return all;
}

inline const AllPieceGeom &getPieceGeom() noexcept {
  static const AllPieceGeom kGeom = buildAllPieceGeom();
  return kGeom;
}

inline int buildLegalMasks(const Board20 &board, const PieceGeom &geom,
                           uint64_t legalMask[BFS_NUM_Y]) noexcept {
  uint16_t revRow[BOARD_ROWS] = {};
  for (int row = 0; row < BOARD_ROWS; ++row) {
    const uint16_t bits = static_cast<uint16_t>(board.rows()[row] & FULL_ROW_MASK);
    // Reverse 10-bit row so column c sits at bit (c + BFS_X_OFFSET).
    revRow[row] =
        static_cast<uint16_t>((REV5_TABLE[bits >> 5] << 3) | (REV5_TABLE[bits & 31U] << 8));
  }

  int maxLegalY = BFS_Y_MIN - 1;
  for (int yIdx = 0; yIdx < BFS_NUM_Y; ++yIdx) {
    const int y = yIdx - BFS_Y_OFFSET;
    uint64_t packed = 0ULL;
    for (int rot = 0; rot < geom.numOrients; ++rot) {
      const RotGeom &rg = geom.rots[rot];
      if (y > rg.maxY) {
        continue;
      }
      uint16_t blocked = 0;
      for (int k = 0; k < rg.numCells; ++k) {
        const int r = y + rg.cellRow[k];
        if (r >= 0) {
          blocked |= static_cast<uint16_t>(revRow[r] >> rg.cellCol[k]);
        }
      }
      const uint16_t legalX = static_cast<uint16_t>(rg.validXMask & ~blocked);
      packed |= static_cast<uint64_t>(legalX) << (rot << 4);
    }
    legalMask[yIdx] = packed;
    if (packed != 0ULL) {
      maxLegalY = y;
    }
  }
  return maxLegalY;
}

struct DpNode {
  uint32_t cost;
  int32_t parentIdx; // -1 for seed
  uint8_t actionChar;
  uint8_t areHoldFlag; // 1 iff step 0 used ARE hold ('_' marker)
  uint16_t rotStepSum; // tiebreak on equal `cost`: smaller sum => earlier rotations
};

struct DpScratch {
  static constexpr int NUM_POS = 4 * BFS_NUM_X; // 40 (rot 0..3, x -2..7)
  static constexpr int NUM_SM = 6;              // lastShiftDir (0..2) * 2 + pendingWc (0..1)
  static constexpr int TOTAL_SLOTS = NUM_BUCKETS * NUM_POS * NUM_SM; // 783,360

  uint32_t nextGen[TOTAL_SLOTS] = {};
  uint32_t nextNodeIdx[TOTAL_SLOTS];
  uint32_t curGen = 1;

  std::vector<uint32_t> curSlots;
  std::vector<uint32_t> curNodeIdxs;
  std::vector<uint32_t> nextSlots;
  std::vector<DpNode> nodes;

  static constexpr uint32_t packSlot(uint16_t bucket, int rot, int x, int lastShift,
                                     int pendingWc) noexcept {
    const int pos = rot * BFS_NUM_X + (x - BFS_X_MIN);
    const int sm = lastShift * 2 + pendingWc;
    return static_cast<uint32_t>(((static_cast<int>(bucket) * NUM_POS) + pos) * NUM_SM + sm);
  }

  static constexpr void unpackSlot(uint32_t slot, uint16_t &bucket, int &rot, int &x,
                                   int &lastShift, int &pendingWc) noexcept {
    const int sm = static_cast<int>(slot % static_cast<uint32_t>(NUM_SM));
    lastShift = sm >> 1;
    pendingWc = sm & 1;
    const uint32_t tmp = slot / static_cast<uint32_t>(NUM_SM);
    const int pos = static_cast<int>(tmp % static_cast<uint32_t>(NUM_POS));
    bucket = static_cast<uint16_t>(tmp / static_cast<uint32_t>(NUM_POS));
    rot = pos / BFS_NUM_X;
    x = (pos % BFS_NUM_X) + BFS_X_MIN;
  }

  void resetNextGen() noexcept {
    if (++curGen == 0) {
      std::memset(nextGen, 0, sizeof(nextGen));
      curGen = 1;
    }
  }
};

struct LockTable {
  // Best ending dasChargeAfter (0..16) for each (rot, x, y).
  static constexpr int SIZE = 4 * BFS_NUM_X * BFS_NUM_Y;
  int8_t bestDas[SIZE];
  uint32_t gen[SIZE] = {};
  uint32_t curGen = 1;
  bool overflowed = false;

  uint16_t touched[DAS_MAX_LOCK_MOVES];
  int numTouched = 0;

  void clear() noexcept {
    numTouched = 0;
    overflowed = false;
    if (++curGen == 0) {
      std::memset(gen, 0, sizeof(gen));
      curGen = 1;
    }
  }

  static constexpr int cellIdx(int rot, int x, int y) noexcept {
    return (rot * BFS_NUM_X + (x - BFS_X_MIN)) * BFS_NUM_Y + (y - BFS_Y_MIN);
  }

  static constexpr void unpackCellIdx(int idx, int &rot, int &x, int &y) noexcept {
    y = (idx % BFS_NUM_Y) + BFS_Y_MIN;
    const int tmp = idx / BFS_NUM_Y;
    x = (tmp % BFS_NUM_X) + BFS_X_MIN;
    rot = tmp / BFS_NUM_X;
  }

  void record(int rot, int x, int y, int das) noexcept {
    const int idx = cellIdx(rot, x, y);
    if (gen[idx] != curGen) {
      gen[idx] = curGen;
      bestDas[idx] = static_cast<int8_t>(das);
      if (numTouched < DAS_MAX_LOCK_MOVES) {
        touched[numTouched++] = static_cast<uint16_t>(idx);
      } else {
        overflowed = true;
      }
    } else if (das > bestDas[idx]) {
      bestDas[idx] = static_cast<int8_t>(das);
    }
  }

  void emitToMoveList(DasMoveList &out) const noexcept {
    out.count = 0;
    for (int i = 0; i < numTouched; ++i) {
      int rot = 0, x = 0, y = 0;
      unpackCellIdx(touched[i], rot, x, y);
      out.data[out.count++] = {static_cast<int8_t>(x),
                               static_cast<int8_t>(y),
                               static_cast<uint8_t>(rot),
                               static_cast<uint8_t>(bestDas[touched[i]]),
                               0U,
                               '.'};
    }
  }
};

inline bool isBetterPhantom(const DasStartState &cand, const DasStartState &cur) noexcept {
  // 15 and 16 are mechanically identical; prefer lower cooldowns before preferring 16>15.
  const int candEff = std::min<int>(cand.dasCharge, DAS_FULL_THRESHOLD);
  const int curEff = std::min<int>(cur.dasCharge, DAS_FULL_THRESHOLD);
  if (candEff != curEff) {
    return candEff > curEff;
  }
  const int candSum = cand.dpadCooldown + cand.rotCooldown;
  const int curSum = cur.dpadCooldown + cur.rotCooldown;
  if (candSum != curSum) {
    return candSum < curSum;
  }
  if (cand.dpadCooldown != cur.dpadCooldown) {
    return cand.dpadCooldown < cur.dpadCooldown;
  }
  return cand.dasCharge > cur.dasCharge;
}

} // namespace detail

// Reusable per-thread scratch workspace (~81 KB; fits inside Apple Silicon P-core L1d).
// Generation-stamped arrays (curMask, nextMask, curList, nextList, rpActive, cellLookup)
// are intentionally uninitialized on construction.
struct alignas(64) DasBfsScratch {
  uint64_t curMask[NUM_BUCKETS];
  uint64_t nextMask[NUM_BUCKETS];
  uint32_t nextGen[NUM_BUCKETS] = {};
  uint16_t curList[NUM_BUCKETS];
  uint16_t nextList[NUM_BUCKETS];
  uint32_t curGen = 1;

  // Compact active-rotCd bitmasks for lossless compaction reading straight from nextMask.
  uint8_t rpActive[HELD_COUNT][DAS_COUNT][CD_COUNT];
  uint32_t domGen[HELD_COUNT][DAS_COUNT] = {};
  uint32_t domStamp = 1;

  detail::LockTable lockTable;

  // Lazy DP scratch allocated only when reconstruct*() is called.
  std::unique_ptr<detail::DpScratch> dp;

  // Scratch for searchRt uniqueCells interning.
  uint8_t cellLookup[detail::LockTable::SIZE];
  uint32_t cellGen[detail::LockTable::SIZE] = {};
  uint32_t curCellGen = 1;

  void resetNextGen() noexcept {
    if (++curGen == 0) {
      std::memset(nextGen, 0, sizeof(nextGen));
      curGen = 1;
    }
  }

  void resetDomStamp() noexcept {
    if (++domStamp == 0) {
      std::memset(domGen, 0, sizeof(domGen));
      domStamp = 1;
    }
  }

  void resetCellGen() noexcept {
    if (++curCellGen == 0) {
      std::memset(cellGen, 0, sizeof(cellGen));
      curCellGen = 1;
    }
  }
};

class DasBfsMoveGen {
public:
  explicit DasBfsMoveGen(const DasBfsConfig &cfg = DasBfsConfig{}) : cfg_(cfg) {
    assert(cfg_.isValid());
    if (cfg_.isValid() && cfg_.reactionTime > 0) {
      precomputeEmptyRtTables();
    }
  }

  const DasBfsConfig &config() const noexcept { return cfg_; }

  bool isValidStart(int pieceIdx, const DasStartState &start) const noexcept {
    return pieceIdx >= 0
           && pieceIdx < NUM_PIECES
           && start.x >= BFS_X_MIN
           && start.x <= BFS_X_MAX
           && start.y >= BFS_Y_MIN
           && start.y <= BFS_Y_MAX
           && start.rot < PIECES_20[pieceIdx].numOrientations
           && start.frame < DAS_MAX_SIM_FRAMES
           && start.dasCharge <= DAS_MAX_CHARGE
           && start.heldDir >= -1
           && start.heldDir <= 1
           && start.dpadCooldown <= cfg_.dpadGapFrames
           && start.rotCooldown <= cfg_.rotGapFrames;
  }

  // Fast pure-bitboard move search for one DasStartState (zero strings, zero history).
  // Clears `out` on invalid inputs or immediate entry collision.
  void searchMoves(const Board20 &board, int pieceIdx, const DasStartState &start, DasMoveList &out,
                   DasBfsScratch &sc) const noexcept {
    out.clear();
    if (!cfg_.isValid() || !isValidStart(pieceIdx, start)) {
      return;
    }
    const detail::PieceGeom &geom = detail::getPieceGeom().pieces[pieceIdx];
    uint64_t legalMask[BFS_NUM_Y];
    const int maxLegalY = detail::buildLegalMasks(board, geom, legalMask);
    if (runBfsCore</*CaptureRt=*/false>(legalMask, maxLegalY, geom, start, -1, sc, nullptr)) {
      sc.lockTable.emitToMoveList(out);
    }
  }

  // Full 2-half reaction-time search:
  //   - earlyMoves: locks strictly before frame == cfg.reactionTime
  //   - adjStates: distinct (dominance-pruned) mid-air states at frame == cfg.reactionTime
  //   - adjEdges: CSR edges reachable from each adjStates[i]
  // When cfg.reactionTime == 0, adjStates = {spawn} and earlyMoves is empty.
  void searchRt(const Board20 &board, int pieceIdx, int startDas, DasBfsRtResult &res,
                DasBfsScratch &sc) const {
    res.clear();
    if (!cfg_.isValid() || pieceIdx < 0 || pieceIdx >= NUM_PIECES) {
      return;
    }
    const DasStartState sp = DasStartState::spawn(pieceIdx, startDas);
    if (!isValidStart(pieceIdx, sp)) {
      return;
    }

    const detail::PieceGeom &geom = detail::getPieceGeom().pieces[pieceIdx];
    uint64_t legalMask[BFS_NUM_Y];
    const int maxLegalY = detail::buildLegalMasks(board, geom, legalMask);
    if ((legalMask[sp.y + BFS_Y_OFFSET] & stateBit(sp.rot, sp.x)) == 0ULL) {
      return;
    }

    sc.resetCellGen();
    auto internCell = [&](int rot, int x, int y, uint8_t &outIdx) -> bool {
      const int idx = detail::LockTable::cellIdx(rot, x, y);
      if (sc.cellGen[idx] == sc.curCellGen) {
        outIdx = sc.cellLookup[idx];
        return true;
      }
      if (res.uniqueCells.size() >= DAS_MAX_LOCK_MOVES) {
        res.overflowed = true;
        return false;
      }
      const uint8_t cIdx = static_cast<uint8_t>(res.uniqueCells.size());
      sc.cellGen[idx] = sc.curCellGen;
      sc.cellLookup[idx] = cIdx;
      res.uniqueCells.push_back(
          {static_cast<int8_t>(x), static_cast<int8_t>(y), static_cast<uint8_t>(rot), '.'});
      outIdx = cIdx;
      return true;
    };

    auto appendLockTableEdges = [&](std::vector<AdjEdge> &dst) {
      if (sc.lockTable.overflowed) {
        res.overflowed = true;
      }
      for (int i = 0; i < sc.lockTable.numTouched; ++i) {
        const int idx = sc.lockTable.touched[i];
        int rot = 0, x = 0, y = 0;
        detail::LockTable::unpackCellIdx(idx, rot, x, y);
        uint8_t cIdx = 0;
        if (internCell(rot, x, y, cIdx)) {
          dst.push_back({cIdx, static_cast<uint8_t>(sc.lockTable.bestDas[idx])});
        }
      }
    };

    if (cfg_.reactionTime <= 0) {
      runBfsCore</*CaptureRt=*/false>(legalMask, maxLegalY, geom, sp, -1, sc, nullptr);
      res.adjStates.push_back(sp);
      res.adjMoveOffset.clear();
      res.adjMoveOffset.push_back(0);
      appendLockTableEdges(res.adjEdges);
      res.adjMoveOffset.push_back(static_cast<uint32_t>(res.adjEdges.size()));
      return;
    }

    // Half 1: fast empty-board lookup when stack sits completely below the RT reach.
    if (board.topNonEmptyRow > emptyRtMaxRow_[pieceIdx]) {
      res.adjStates = emptyRtAdj_[pieceIdx][sp.dasCharge];
    } else {
      runBfsCore</*CaptureRt=*/true>(legalMask, maxLegalY, geom, sp, cfg_.reactionTime, sc,
                                     &res.adjStates);
      appendLockTableEdges(res.earlyMoves);
    }

    res.adjMoveOffset.clear();
    res.adjMoveOffset.push_back(0);

    // Half 2: for each surviving adjState phi, find all reachable lock placements.
    for (size_t i = 0; i < res.adjStates.size(); ++i) {
      runBfsCore</*CaptureRt=*/false>(legalMask, maxLegalY, geom, res.adjStates[i], -1, sc,
                                      nullptr);
      appendLockTableEdges(res.adjEdges);
      res.adjMoveOffset.push_back(static_cast<uint32_t>(res.adjEdges.size()));
    }
  }

  // Reconstructs a simplest-path exact NES input sequence from `start` to a lock
  // placement (targetRot, targetX, targetY, targetDas), minimizing L<->R true-shift
  // reversals first and button events (press/release/rotate) second.
  // Returns true and writes `outSeq` (with leading '_' if frame 0 used ARE hold).
  bool reconstructSequence(const Board20 &board, int pieceIdx, const DasStartState &start,
                           int targetRot, int targetX, int targetY, int targetDas,
                           std::string &outSeq, DasBfsScratch &sc) const {
    outSeq.clear();
    if (!cfg_.isValid() || !isValidStart(pieceIdx, start)) {
      return false;
    }
    const detail::PieceGeom &geom = detail::getPieceGeom().pieces[pieceIdx];
    if (targetRot < 0
        || targetRot >= geom.numOrients
        || targetX < BFS_X_MIN
        || targetX > BFS_X_MAX
        || targetY < BFS_Y_MIN
        || targetY > BFS_Y_MAX
        || targetDas < 0
        || targetDas > DAS_MAX_CHARGE) {
      return false;
    }
    uint64_t legalMask[BFS_NUM_Y];
    const int maxLegalY = detail::buildLegalMasks(board, geom, legalMask);
    return reconstructWithProgressiveBound</*TargetAdj=*/false>(
        legalMask, maxLegalY, geom, start, -1, targetRot, targetX, targetY, targetDas,
        DasStartState{}, sc, outSeq);
  }

  // Reconstructs a simplest-path exact prefix sequence from spawn `start` to mid-air
  // `targetAdj` at frame `targetAdj.frame` (typically cfg.reactionTime).
  // Returns true and writes `outSeq` (with leading '_' if frame 0 used ARE hold).
  bool reconstructAdjPrefix(const Board20 &board, int pieceIdx, const DasStartState &start,
                            const DasStartState &targetAdj, std::string &outSeq,
                            DasBfsScratch &sc) const {
    outSeq.clear();
    if (!cfg_.isValid()
        || !isValidStart(pieceIdx, start)
        || !isValidStart(pieceIdx, targetAdj)
        || start.isAdjustment
        || targetAdj.frame <= start.frame) {
      return false;
    }
    const detail::PieceGeom &geom = detail::getPieceGeom().pieces[pieceIdx];
    uint64_t legalMask[BFS_NUM_Y];
    const int maxLegalY = detail::buildLegalMasks(board, geom, legalMask);
    return reconstructWithProgressiveBound</*TargetAdj=*/true>(
        legalMask, maxLegalY, geom, start, targetAdj.frame, targetAdj.rot, targetAdj.x, targetAdj.y,
        targetAdj.dasCharge, targetAdj, sc, outSeq);
  }

  // Returns true and writes exact minimum DP prefix cost to `outCost` iff `targetAdj`
  // is reachable from `start` within `maxCostBound` (used to break RT phantom ties).
  bool adjPrefixCostBounded(const Board20 &board, int pieceIdx, const DasStartState &start,
                            const DasStartState &targetAdj, uint32_t maxCostBound,
                            uint32_t &outCost, DasBfsScratch &sc) const {
    outCost = 0xFFFFFFFFU;
    if (!cfg_.isValid()
        || !isValidStart(pieceIdx, start)
        || !isValidStart(pieceIdx, targetAdj)
        || start.isAdjustment
        || targetAdj.frame <= start.frame) {
      return false;
    }
    const detail::PieceGeom &geom = detail::getPieceGeom().pieces[pieceIdx];
    uint64_t legalMask[BFS_NUM_Y];
    const int maxLegalY = detail::buildLegalMasks(board, geom, legalMask);
    static constexpr uint32_t kCaps[] = {(2U << 16) | 0xFFFFU, (4U << 16) | 0xFFFFU,
                                         (6U << 16) | 0xFFFFU, (16U << 16) | 0xFFFFU, 0xFFFFFFFFU};
    std::string unusedSeq;
    for (uint32_t cap : kCaps) {
      const uint32_t bound = std::min(cap, maxCostBound);
      if (runMinCostDp</*TargetAdj=*/true>(legalMask, maxLegalY, geom, start, targetAdj.frame,
                                           targetAdj.rot, targetAdj.x, targetAdj.y,
                                           targetAdj.dasCharge, targetAdj, sc, bound, unusedSeq,
                                           &outCost, /*buildSeq=*/false)) {
        return true;
      }
      if (bound >= maxCostBound) {
        return false;
      }
    }
    return false;
  }

private:
  DasBfsConfig cfg_;
  std::vector<DasStartState> emptyRtAdj_[NUM_PIECES][DAS_COUNT];
  int emptyRtMaxRow_[NUM_PIECES] = {};

  void precomputeEmptyRtTables() {
    const Board20 empty = Board20::empty();
    auto sc = std::make_unique<DasBfsScratch>();
    for (int p = 0; p < NUM_PIECES; ++p) {
      const PieceDef20 &pd = PIECES_20[p];
      const int drops = rt_detail::countGravityDrops(0, cfg_.reactionTime, cfg_.gravity);
      // Lowest piece-relative occupied row index + 1 -> lowest board row touched by frame RT.
      int maxCellDr = 0;
      for (int r = 0; r < pd.numOrientations; ++r) {
        for (int dr = 0; dr < 4; ++dr) {
          if (pd.rows[r][dr] != PIECE_NONE && pd.rows[r][dr] != 0U) {
            maxCellDr = std::max(maxCellDr, dr);
          }
        }
      }
      // Also guard against colliding with the row checked for lock at frame RT - 1 (y + 1).
      emptyRtMaxRow_[p] = std::min(BOARD_ROWS, pd.initialY + drops + maxCellDr + 1);

      const detail::PieceGeom &geom = detail::getPieceGeom().pieces[p];
      uint64_t legalMask[BFS_NUM_Y];
      const int maxLegalY = detail::buildLegalMasks(empty, geom, legalMask);
      for (int d = 0; d < DAS_COUNT; ++d) {
        const DasStartState sp = DasStartState::spawn(p, d);
        runBfsCore</*CaptureRt=*/true>(legalMask, maxLegalY, geom, sp, cfg_.reactionTime, *sc,
                                       &emptyRtAdj_[p][d]);
      }
    }
  }

  // Because all DP edge costs are non-negative, the first bound that finds any path
  // is guaranteed to return the exact global minimum-cost path while pruning almost
  // all junk fanout on deep empty-board L18 searches.
  template <bool TargetAdj>
  bool reconstructWithProgressiveBound(const uint64_t legalMask[BFS_NUM_Y], int maxLegalY,
                                       const detail::PieceGeom &geom, const DasStartState &start,
                                       int rtFrame, int targetRot, int targetX, int targetY,
                                       int targetDas, const DasStartState &targetAdj,
                                       DasBfsScratch &sc, std::string &outSeq) const {
    static constexpr uint32_t kBounds[] = {(2U << 16) | 0xFFFFU, (4U << 16) | 0xFFFFU,
                                           (6U << 16) | 0xFFFFU, (16U << 16) | 0xFFFFU,
                                           0xFFFFFFFFU};
    for (uint32_t bound : kBounds) {
      if (runMinCostDp<TargetAdj>(legalMask, maxLegalY, geom, start, rtFrame, targetRot, targetX,
                                  targetY, targetDas, targetAdj, sc, bound, outSeq, nullptr,
                                  /*buildSeq=*/true)) {
        return true;
      }
    }
    return false;
  }

  template <bool TargetAdj>
  bool runMinCostDp(const uint64_t legalMask[BFS_NUM_Y], int maxLegalY,
                    const detail::PieceGeom &geom, const DasStartState &start, int rtFrame,
                    int targetRot, int targetX, int targetY, int targetDas,
                    const DasStartState &targetAdj, DasBfsScratch &sc, uint32_t maxCostBound,
                    std::string &outSeq, uint32_t *outCost, bool buildSeq) const {
    // Packed uint32_t cost (DAS_MAX_SIM_FRAMES = 64):
    //   bits [16..31]: L<->R true-shift reversals (512 each) + paid button presses (1 each).
    //                  One trailing pure fresh wall-charge ('l'/'r', no rotation) is tentatively
    //                  free and billed retroactively if any non-'.'/non-'l'/'r' action follows.
    //   bits [8..15]:  frames until only '.' and pure 'l'/'r' remain.
    //   bits [0..7]:   pending free wall-charge flag (0 or 1; avoids unneeded wall-charges).
    // Releasing is free so holding at lock never beats finishing early and idling with '.'.
    static constexpr uint32_t COST_REV_SHIFT = 512U << 16;
    static constexpr uint32_t COST_BUTTON_EVENT = 1U << 16;
    static constexpr uint32_t INF_COST = 0xFFFFFFFFU;
    const uint32_t costLimit = (maxCostBound == INF_COST) ? INF_COST : (maxCostBound + 1U);

    outSeq.clear();
    if (!sc.dp) {
      sc.dp = std::make_unique<detail::DpScratch>();
    }
    detail::DpScratch &dp = *sc.dp;
    dp.nodes.clear();
    dp.curSlots.clear();
    dp.curNodeIdxs.clear();

    const int startYIdx = start.y + BFS_Y_OFFSET;
    const uint64_t startBit = stateBit(start.rot, start.x);
    if ((legalMask[startYIdx] & startBit) == 0ULL) {
      return false;
    }

    const uint16_t seedBucket = packBucket(heldDirToIdx(start.heldDir), start.dasCharge,
                                           start.dpadCooldown, start.rotCooldown);
    dp.nodes.push_back({0U, -1, 0U, 0U, 0U});
    dp.curSlots.push_back(detail::DpScratch::packSlot(seedBucket, start.rot, start.x, 0, 0));
    dp.curNodeIdxs.push_back(0U);

    const uint16_t targetAdjBucket =
        TargetAdj ? packBucket(heldDirToIdx(targetAdj.heldDir), targetAdj.dasCharge,
                               targetAdj.dpadCooldown, targetAdj.rotCooldown)
                  : 0U;

    const int numOrients = geom.numOrients;
    const int rotMask = geom.rotMask;
    const int dpadGap = cfg_.dpadGapFrames;
    const int rotGap = cfg_.rotGapFrames;
    const bool allowAreHold = !start.isAdjustment && start.dasCharge > DAS_RESET_THRESHOLD;
    const bool allowBothAreAndFresh = allowAreHold && start.dasCharge < DAS_FULL_THRESHOLD;

    uint32_t bestCost = costLimit;
    uint16_t bestRotStepSum = 0xFFFFU;
    int32_t bestParentIdx = -1;
    uint8_t bestAction = 0U;
    uint8_t bestAreHold = 0U;

    int y = start.y;
    int f = start.frame;
    int step = 0;

    while (!dp.curSlots.empty() && f < DAS_MAX_SIM_FRAMES && y <= maxLegalY) {
      const uint64_t legalY = legalMask[y + BFS_Y_OFFSET];
      const uint64_t legalNextY = (y + 1 <= maxLegalY) ? legalMask[y + 1 + BFS_Y_OFFSET] : 0ULL;
      const bool isGrav = das::detail::isGravityFrame(f, cfg_.gravity);
      const int nextY = y + (isGrav ? 1 : 0);
      const bool isStep0Are = (step == 0 && allowAreHold);
      const bool isRtTargetFrame = TargetAdj && (f + 1 == rtFrame);

      dp.resetNextGen();
      dp.nextSlots.clear();

      auto relaxAirborne = [&](uint32_t slot, uint32_t newCost, uint16_t newRotStepSum,
                               int32_t parentIdx, char actionChar, bool areHoldFlag) {
        if (newCost >= costLimit || newCost > bestCost) {
          return;
        }
        if (dp.nextGen[slot] != dp.curGen) {
          dp.nextGen[slot] = dp.curGen;
          dp.nextNodeIdx[slot] = static_cast<uint32_t>(dp.nodes.size());
          dp.nodes.push_back({newCost, parentIdx, static_cast<uint8_t>(actionChar),
                              static_cast<uint8_t>(areHoldFlag ? 1 : 0), newRotStepSum});
          dp.nextSlots.push_back(slot);
        } else {
          const uint32_t nIdx = dp.nextNodeIdx[slot];
          const detail::DpNode &cur = dp.nodes[nIdx];
          if (newCost < cur.cost || (newCost == cur.cost && newRotStepSum < cur.rotStepSum)) {
            dp.nodes[nIdx] = {newCost, parentIdx, static_cast<uint8_t>(actionChar),
                              static_cast<uint8_t>(areHoldFlag ? 1 : 0), newRotStepSum};
          }
        }
      };

      auto emitPostShift = [&](int32_t parentIdx, uint32_t baseCost, uint16_t baseRotStepSum,
                               int srcRot, int postX, int srcLastShift, int srcPendingWc,
                               int dstHeldIdx, int dstDas, int dstDpadCd, int srcRotCd,
                               int shiftDir, bool didShift, bool areHoldFlag, bool isFreshDpad) {
        const int dstLastShift = didShift ? ((shiftDir < 0) ? 1 : 2) : srcLastShift;
        uint32_t shiftEventPart = baseCost & ~0xFFFFU;
        if (didShift && srcLastShift != 0 && srcLastShift != dstLastShift) {
          shiftEventPart += COST_REV_SHIFT;
        }
        const uint32_t baseLastActive = (baseCost >> 8) & 0xFFU;
        const int baseDstB = packBucket(dstHeldIdx, dstDas, dstDpadCd, 0);
        const int maxR = (srcRotCd == 0 && numOrients > 1) ? ((numOrients == 4) ? 3 : 2) : 1;
        for (int ri = 0; ri < maxR; ++ri) {
          int rotDelta = 0;
          int dstRot = srcRot;
          int dstRotCd = (srcRotCd > 0) ? (srcRotCd - 1) : 0;
          uint32_t rotEventPart = shiftEventPart;
          if (ri == 1) {
            rotDelta = 1;
            dstRot = (srcRot + 1) & rotMask;
            dstRotCd = rotGap;
            rotEventPart += COST_BUTTON_EVENT;
          } else if (ri == 2) {
            rotDelta = -1;
            dstRot = (srcRot + 3) & rotMask;
            dstRotCd = rotGap;
            rotEventPart += COST_BUTTON_EVENT;
          }
          const uint64_t bit = stateBit(dstRot, postX);
          if ((legalY & bit) == 0ULL) {
            continue;
          }
          const char ch = makeFrameChar(shiftDir, rotDelta, didShift);
          const bool isPureWallCharge = (ch == 'l' || ch == 'r');
          int dstPendingWc = srcPendingWc;
          if (ch != '.' && !isPureWallCharge && dstPendingWc != 0) {
            // Something came after the wall-charge, so it wasn't the final action: bill it.
            rotEventPart += COST_BUTTON_EVENT;
            dstPendingWc = 0;
          }
          if (isFreshDpad) {
            if (isPureWallCharge) {
              if (dstPendingWc == 0) {
                dstPendingWc = 1;
              } else {
                rotEventPart += COST_BUTTON_EVENT;
              }
            } else {
              rotEventPart += COST_BUTTON_EVENT;
            }
          }
          const uint32_t lastActive =
              (ch != '.' && !isPureWallCharge) ? static_cast<uint32_t>(step + 1) : baseLastActive;
          const uint32_t rotCost =
              rotEventPart | (lastActive << 8) | static_cast<uint32_t>(dstPendingWc);
          const uint16_t dstRotStepSum =
              static_cast<uint16_t>(baseRotStepSum + ((rotDelta != 0) ? (step + 1) : 0));
          const uint16_t dstB = static_cast<uint16_t>(baseDstB + dstRotCd);

          if constexpr (!TargetAdj) {
            if (isGrav && (legalNextY & bit) == 0ULL) {
              if (y == targetY
                  && dstDas == targetDas
                  && dstRot == targetRot
                  && postX == targetX
                  && (rotCost < bestCost
                      || (rotCost == bestCost && dstRotStepSum < bestRotStepSum))) {
                bestCost = rotCost;
                bestRotStepSum = dstRotStepSum;
                bestParentIdx = parentIdx;
                bestAction = static_cast<uint8_t>(ch);
                bestAreHold = static_cast<uint8_t>(areHoldFlag ? 1 : 0);
              }
              continue;
            }
          } else if (isGrav && (legalNextY & bit) == 0ULL) {
            continue;
          }

          if constexpr (TargetAdj) {
            if (isRtTargetFrame) {
              if (nextY == targetY
                  && dstB == targetAdjBucket
                  && dstRot == targetRot
                  && postX == targetX
                  && (rotCost < bestCost
                      || (rotCost == bestCost && dstRotStepSum < bestRotStepSum))) {
                bestCost = rotCost;
                bestRotStepSum = dstRotStepSum;
                bestParentIdx = parentIdx;
                bestAction = static_cast<uint8_t>(ch);
                bestAreHold = static_cast<uint8_t>(areHoldFlag ? 1 : 0);
              }
              continue;
            }
          }

          const uint32_t dstSlot =
              detail::DpScratch::packSlot(dstB, dstRot, postX, dstLastShift, dstPendingWc);
          relaxAirborne(dstSlot, rotCost, dstRotStepSum, parentIdx, ch, areHoldFlag);
        }
      };

      const size_t nCur = dp.curSlots.size();
      for (size_t ci = 0; ci < nCur; ++ci) {
        const uint32_t slot = dp.curSlots[ci];
        const int32_t parentIdx = static_cast<int32_t>(dp.curNodeIdxs[ci]);
        const uint32_t srcCost = dp.nodes[static_cast<size_t>(parentIdx)].cost;
        const uint16_t srcRotStepSum = dp.nodes[static_cast<size_t>(parentIdx)].rotStepSum;

        uint16_t srcB = 0;
        int srcRot = 0, srcX = 0, srcLastShift = 0, srcPendingWc = 0;
        detail::DpScratch::unpackSlot(slot, srcB, srcRot, srcX, srcLastShift, srcPendingWc);
        int srcHeldIdx = 0, srcDas = 0, srcDpadCd = 0, srcRotCd = 0;
        unpackBucket(srcB, srcHeldIdx, srcDas, srcDpadCd, srcRotCd);
        const int decDpadCd = (srcDpadCd > 0) ? (srcDpadCd - 1) : 0;

        // 1. Release / no D-pad input (dir = 0).
        emitPostShift(parentIdx, srcCost, srcRotStepSum, srcRot, srcX, srcLastShift, srcPendingWc,
                      /*dstHeldIdx=*/0, srcDas, decDpadCd, srcRotCd, /*shiftDir=*/0,
                      /*didShift=*/false, /*areHoldFlag=*/false, /*isFreshDpad=*/false);

        // 2. D-pad directions: -1 (left) and +1 (right).
        for (int dir = -1; dir <= 1; dir += 2) {
          const int dirIdx = heldDirToIdx(dir);
          const bool canShift = ((legalY & stateBit(srcRot, srcX + dir)) != 0ULL);
          const bool isContinuedHold = (srcHeldIdx == dirIdx);
          const bool isAreHold = (isStep0Are && !isContinuedHold);

          if (isContinuedHold || isAreHold) {
            if (srcDas >= DAS_FULL_THRESHOLD) {
              if (canShift) {
                emitPostShift(parentIdx, srcCost, srcRotStepSum, srcRot, srcX + dir, srcLastShift,
                              srcPendingWc, dirIdx, DAS_POST_SHIFT_CHARGE, decDpadCd, srcRotCd, dir,
                              /*didShift=*/true, isAreHold, /*isFreshDpad=*/false);
              } else {
                emitPostShift(parentIdx, srcCost, srcRotStepSum, srcRot, srcX, srcLastShift,
                              srcPendingWc, dirIdx, DAS_MAX_CHARGE, decDpadCd, srcRotCd, dir,
                              /*didShift=*/false, isAreHold, /*isFreshDpad=*/false);
              }
            } else {
              emitPostShift(parentIdx, srcCost, srcRotStepSum, srcRot, srcX, srcLastShift,
                            srcPendingWc, dirIdx, srcDas + 1, decDpadCd, srcRotCd, dir,
                            /*didShift=*/false, isAreHold, /*isFreshDpad=*/false);
              if (isAreHold && allowBothAreAndFresh && srcDpadCd == 0) {
                if (canShift) {
                  emitPostShift(parentIdx, srcCost, srcRotStepSum, srcRot, srcX + dir, srcLastShift,
                                srcPendingWc, dirIdx, /*dstDas=*/0, dpadGap, srcRotCd, dir,
                                /*didShift=*/true, /*areHoldFlag=*/false, /*isFreshDpad=*/true);
                } else {
                  emitPostShift(parentIdx, srcCost, srcRotStepSum, srcRot, srcX, srcLastShift,
                                srcPendingWc, dirIdx, DAS_MAX_CHARGE, dpadGap, srcRotCd, dir,
                                /*didShift=*/false, /*areHoldFlag=*/false, /*isFreshDpad=*/true);
                }
              }
            }
          } else if (srcDpadCd == 0) {
            if (canShift) {
              emitPostShift(parentIdx, srcCost, srcRotStepSum, srcRot, srcX + dir, srcLastShift,
                            srcPendingWc, dirIdx, /*dstDas=*/0, dpadGap, srcRotCd, dir,
                            /*didShift=*/true, /*areHoldFlag=*/false, /*isFreshDpad=*/true);
            } else {
              emitPostShift(parentIdx, srcCost, srcRotStepSum, srcRot, srcX, srcLastShift,
                            srcPendingWc, dirIdx, DAS_MAX_CHARGE, dpadGap, srcRotCd, dir,
                            /*didShift=*/false, /*areHoldFlag=*/false, /*isFreshDpad=*/true);
            }
          }
        }
      }

      if constexpr (!TargetAdj) {
        if (isGrav && y == targetY) {
          break;
        }
      } else if (isRtTargetFrame) {
        break;
      }

      dp.curSlots.swap(dp.nextSlots);
      dp.curNodeIdxs.resize(dp.curSlots.size());
      for (size_t i = 0; i < dp.curSlots.size(); ++i) {
        dp.curNodeIdxs[i] = dp.nextNodeIdx[dp.curSlots[i]];
      }
      y = nextY;
      f++;
      step++;
    }

    if (bestCost >= costLimit) {
      return false;
    }
    if (outCost != nullptr) {
      *outCost = bestCost;
    }
    if (!buildSeq) {
      return true;
    }

    std::string rev;
    rev.reserve(static_cast<size_t>(step + 2));
    rev.push_back(static_cast<char>(bestAction));
    bool areHold = (bestAreHold != 0U);
    int32_t cur = bestParentIdx;
    while (cur > 0) {
      const detail::DpNode &node = dp.nodes[static_cast<size_t>(cur)];
      rev.push_back(static_cast<char>(node.actionChar));
      if (node.areHoldFlag != 0U) {
        areHold = true;
      }
      cur = node.parentIdx;
    }
    outSeq.reserve(rev.size() + (areHold ? 1U : 0U));
    if (areHold) {
      outSeq.push_back('_');
    }
    for (auto it = rev.rbegin(); it != rev.rend(); ++it) {
      outSeq.push_back(*it);
    }
    return true;
  }

  // Compacts sc.nextList[0..nextCount) directly into sc.curMask / sc.curList using
  // lossless dominance (reading straight from sc.nextMask via rpActive, zero domMask):
  //   - heldDir == none: higher das strictly dominates lower das at (<=dp, <=rp).
  //   - heldDir in {L, R}: das == 16 strictly dominates das == 15; additionally,
  //     any das with d + remFrames < 15 can never shift via holding before lock, so
  //     higher das in that band strictly dominates lower das at (<=dp, <=rp).
  //   - Within each remaining das, smaller (dpadCd, rotCd) strictly dominates larger.
  void compactNextFrontier(DasBfsScratch &sc, int nextCount, int numOrients, int remFrames,
                           int &outCurCount) const noexcept {
    sc.resetDomStamp();
    uint64_t hdMask = 0ULL;
    uint8_t dpActive[HELD_COUNT][DAS_COUNT];
    for (int ni = 0; ni < nextCount; ++ni) {
      const uint16_t b = sc.nextList[ni];
      int h = 0, d = 0, dp = 0, rp = 0;
      unpackBucket(b, h, d, dp, rp);
      if (sc.domGen[h][d] != sc.domStamp) {
        sc.domGen[h][d] = sc.domStamp;
        dpActive[h][d] = 0U;
        std::memset(sc.rpActive[h][d], 0, sizeof(sc.rpActive[h][d]));
        hdMask |= 1ULL << (h * DAS_COUNT + d);
      }
      dpActive[h][d] |= static_cast<uint8_t>(1U << dp);
      sc.rpActive[h][d][dp] |= static_cast<uint8_t>(1U << rp);
    }

    const int rpLimit = (numOrients == 1) ? 1 : CD_COUNT;
    const int lowBandTop = std::max(-1, DAS_FULL_THRESHOLD - remFrames - 1);

    outCurCount = 0;
    for (int h = 0; h < HELD_COUNT; ++h) {
      uint64_t hSlice = (hdMask >> (h * DAS_COUNT)) & ((1ULL << DAS_COUNT) - 1ULL);
      if (hSlice == 0ULL) {
        continue;
      }
      uint64_t cumShared[CD_COUNT][CD_COUNT];
      int sharedGroup = -1; // -1 = none, 0 = h==0 all das, 1 = 16->15, 2 = low-das band

      while (hSlice != 0ULL) {
        const int d = 63 - __builtin_clzll(hSlice);
        hSlice &= ~(1ULL << d);

        int myGroup = -1;
        if (h == 0) {
          myGroup = 0;
        } else if (d >= DAS_FULL_THRESHOLD) {
          myGroup = 1;
        } else if (d <= lowBandTop) {
          myGroup = 2;
        }

        const bool useShared = (myGroup >= 0 && myGroup == sharedGroup);
        const bool startShared = (myGroup >= 0 && myGroup != sharedGroup);
        const uint8_t dpMask = dpActive[h][d];
        const int baseB = packBucket(h, d, 0, 0);

        if (!useShared && !startShared) {
          uint64_t rowCum[CD_COUNT] = {};
          uint8_t m = dpMask;
          while (m != 0U) {
            const int dp = __builtin_ctz(m);
            m &= static_cast<uint8_t>(m - 1U);
            const uint8_t rm = sc.rpActive[h][d][dp];
            const int rowBase = baseB + (dp << 3);
            uint64_t left = 0ULL;
            for (int rp = 0; rp < rpLimit; ++rp) {
              const uint64_t strictDom = left | rowCum[rp];
              const uint64_t v = (((rm >> rp) & 1U) != 0U) ? sc.nextMask[rowBase + rp] : 0ULL;
              const uint64_t pruned = v & ~strictDom;
              left = strictDom | v;
              rowCum[rp] = left;
              if (pruned != 0ULL) {
                const uint16_t nb = static_cast<uint16_t>(rowBase + rp);
                sc.curMask[nb] = pruned;
                sc.curList[outCurCount++] = nb;
              }
            }
          }
        } else if (startShared) {
          const int firstDp = __builtin_ctz(dpMask);
          for (int dp = 0; dp < firstDp; ++dp) {
            for (int rp = 0; rp < rpLimit; ++rp) {
              cumShared[dp][rp] = 0ULL;
            }
          }
          uint64_t rowCum[CD_COUNT] = {};
          for (int dp = firstDp; dp < CD_COUNT; ++dp) {
            const uint8_t rm = (((dpMask >> dp) & 1U) != 0U) ? sc.rpActive[h][d][dp] : 0U;
            const int rowBase = baseB + (dp << 3);
            uint64_t left = 0ULL;
            for (int rp = 0; rp < rpLimit; ++rp) {
              const uint64_t strictDom = left | rowCum[rp];
              const uint64_t v = (((rm >> rp) & 1U) != 0U) ? sc.nextMask[rowBase + rp] : 0ULL;
              const uint64_t pruned = v & ~strictDom;
              left = strictDom | v;
              rowCum[rp] = left;
              cumShared[dp][rp] = left;
              if (pruned != 0ULL) {
                const uint16_t nb = static_cast<uint16_t>(rowBase + rp);
                sc.curMask[nb] = pruned;
                sc.curList[outCurCount++] = nb;
              }
            }
          }
          sharedGroup = myGroup;
        } else {
          uint64_t rowCum[CD_COUNT] = {};
          for (int dp = 0; dp < CD_COUNT; ++dp) {
            const uint8_t rm = (((dpMask >> dp) & 1U) != 0U) ? sc.rpActive[h][d][dp] : 0U;
            const int rowBase = baseB + (dp << 3);
            uint64_t left = 0ULL;
            for (int rp = 0; rp < rpLimit; ++rp) {
              const uint64_t dom = left | rowCum[rp] | cumShared[dp][rp];
              const uint64_t v = (((rm >> rp) & 1U) != 0U) ? sc.nextMask[rowBase + rp] : 0ULL;
              const uint64_t pruned = v & ~dom;
              left = dom | v;
              rowCum[rp] = left;
              cumShared[dp][rp] = left;
              if (pruned != 0ULL) {
                const uint16_t nb = static_cast<uint16_t>(rowBase + rp);
                sc.curMask[nb] = pruned;
                sc.curList[outCurCount++] = nb;
              }
            }
          }
        }
      }
    }
  }

  // Emits final RT adjStates directly from the compacted frontier (zero hash table,
  // zero O(N^2) pass, zero overflow risk).
  void emitAdjStatesFromFrontier(const DasBfsScratch &sc, int curCount, int f, int y,
                                 std::vector<DasStartState> &outAdj) const {
    outAdj.clear();
    if (cfg_.phantomDom == PhantomDomMode::Exact) {
      for (int i = 0; i < curCount; ++i) {
        const uint16_t b = sc.curList[i];
        int h = 0, das = 0, dCd = 0, rCd = 0;
        unpackBucket(b, h, das, dCd, rCd);
        const int hDir = heldIdxToDir(h);
        uint64_t m = sc.curMask[b];
        while (m != 0ULL) {
          const int bit = __builtin_ctzll(m);
          m &= m - 1ULL;
          const int rot = bit >> 4;
          const int x = (bit & 15) - BFS_X_OFFSET;
          outAdj.push_back(
              DasStartState::makeAdjustment(x, y, rot, f, das, hDir, dCd, rCd, /*shiftCd=*/0));
        }
      }
      return;
    }

    if (cfg_.phantomDom == PhantomDomMode::MaxDasPerCd) {
      // Compact frontier is already grouped by descending das within each h;
      // claim bits per (h, dp, rp) so only the highest das survives per (x,y,rot,h,dp,rp).
      uint64_t claimed[HELD_COUNT][CD_COUNT][CD_COUNT];
      std::memset(claimed, 0, sizeof(claimed));
      for (int i = 0; i < curCount; ++i) {
        const uint16_t b = sc.curList[i];
        int h = 0, das = 0, dCd = 0, rCd = 0;
        unpackBucket(b, h, das, dCd, rCd);
        const int hDir = heldIdxToDir(h);
        uint64_t m = sc.curMask[b] & ~claimed[h][dCd][rCd];
        if (m == 0ULL) {
          continue;
        }
        claimed[h][dCd][rCd] |= m;
        while (m != 0ULL) {
          const int bit = __builtin_ctzll(m);
          m &= m - 1ULL;
          const int rot = bit >> 4;
          const int x = (bit & 15) - BFS_X_OFFSET;
          outAdj.push_back(
              DasStartState::makeAdjustment(x, y, rot, f, das, hDir, dCd, rCd, /*shiftCd=*/0));
        }
      }
      return;
    }

    // MaxDasPerHeld: flat [3][4][10] table (120 max entries, O(1) lookup).
    DasStartState best[HELD_COUNT][4][BFS_NUM_X];
    uint8_t seen[HELD_COUNT][4][BFS_NUM_X] = {};
    for (int i = 0; i < curCount; ++i) {
      const uint16_t b = sc.curList[i];
      int h = 0, das = 0, dCd = 0, rCd = 0;
      unpackBucket(b, h, das, dCd, rCd);
      const int hDir = heldIdxToDir(h);
      uint64_t m = sc.curMask[b];
      while (m != 0ULL) {
        const int bit = __builtin_ctzll(m);
        m &= m - 1ULL;
        const int rot = bit >> 4;
        const int x = (bit & 15) - BFS_X_OFFSET;
        const int xi = x - BFS_X_MIN;
        const DasStartState st =
            DasStartState::makeAdjustment(x, y, rot, f, das, hDir, dCd, rCd, /*shiftCd=*/0);
        if (!seen[h][rot][xi] || detail::isBetterPhantom(st, best[h][rot][xi])) {
          seen[h][rot][xi] = 1U;
          best[h][rot][xi] = st;
        }
      }
    }
    for (int h = 0; h < HELD_COUNT; ++h) {
      for (int rot = 0; rot < 4; ++rot) {
        for (int xi = 0; xi < BFS_NUM_X; ++xi) {
          if (seen[h][rot][xi]) {
            outAdj.push_back(best[h][rot][xi]);
          }
        }
      }
    }
  }

  template <bool CaptureRt>
  bool runBfsCore(const uint64_t legalMask[BFS_NUM_Y], int maxLegalY, const detail::PieceGeom &geom,
                  const DasStartState &start, int rtFrame, DasBfsScratch &sc,
                  std::vector<DasStartState> *outAdj) const {
    sc.lockTable.clear();
    if constexpr (CaptureRt) {
      outAdj->clear();
    }

    const int startYIdx = start.y + BFS_Y_OFFSET;
    const uint64_t startBit = stateBit(start.rot, start.x);
    if ((legalMask[startYIdx] & startBit) == 0ULL) {
      return false;
    }

    sc.resetNextGen();
    const uint16_t seedBucket = packBucket(heldDirToIdx(start.heldDir), start.dasCharge,
                                           start.dpadCooldown, start.rotCooldown);
    sc.curMask[seedBucket] = startBit;
    sc.curList[0] = seedBucket;
    int curCount = 1;

    int y = start.y;
    int f = start.frame;

    const int numOrients = geom.numOrients;
    const int dpadGap = cfg_.dpadGapFrames;
    const int rotGap = cfg_.rotGapFrames;
    const bool allowAreHold = !start.isAdjustment && start.dasCharge > DAS_RESET_THRESHOLD;
    // When ARE hold starts with 6 <= das <= 14, a fresh frame-0 down-press is also
    // legal (either an immediate frame-0 shift with das = 0 or a wall-charge to 16).
    const bool allowBothAreAndFresh = allowAreHold && start.dasCharge < DAS_FULL_THRESHOLD;

    int step = 0;
    while (curCount > 0 && f < DAS_MAX_SIM_FRAMES && y <= maxLegalY) {
      const uint64_t legalY = legalMask[y + BFS_Y_OFFSET];
      const uint64_t legalNextY = (y + 1 <= maxLegalY) ? legalMask[y + 1 + BFS_Y_OFFSET] : 0ULL;
      const uint64_t canShiftL = legalY << 1;
      const uint64_t canShiftR = legalY >> 1;
      const bool isGrav = das::detail::isGravityFrame(f, cfg_.gravity);
      const int nextY = y + (isGrav ? 1 : 0);
      const bool isStep0Are = (step == 0 && allowAreHold);

      sc.resetNextGen();
      int nextCount = 0;

      // Deduplicates identical (dstBucket, rot, x) bits within the current frame.
      auto pushAirborne = [&](uint16_t dst, uint64_t bits) {
        if (bits == 0ULL) {
          return;
        }
        if (sc.nextGen[dst] != sc.curGen) {
          sc.nextGen[dst] = sc.curGen;
          sc.nextMask[dst] = bits;
          sc.nextList[nextCount++] = dst;
        } else {
          sc.nextMask[dst] |= bits;
        }
      };

      auto handlePostShift = [&](uint64_t postShiftMask, int dstHeldIdx, int dstDas, int dstDpadCd,
                                 int srcRotCd) {
        if (postShiftMask == 0ULL) {
          return;
        }
        const int baseDstB = packBucket(dstHeldIdx, dstDas, dstDpadCd, 0);
        const int maxR = (srcRotCd == 0 && numOrients > 1) ? ((numOrients == 4) ? 3 : 2) : 1;
        for (int ri = 0; ri < maxR; ++ri) {
          int dstRotCd = (srcRotCd > 0) ? (srcRotCd - 1) : 0;
          uint64_t rotMask = postShiftMask;
          if (ri == 1) {
            dstRotCd = rotGap;
            rotMask = rotateCwMask(postShiftMask, numOrients) & legalY;
          } else if (ri == 2) {
            dstRotCd = rotGap;
            rotMask = rotateCcwMask(postShiftMask) & legalY;
          }
          if (rotMask == 0ULL) {
            continue;
          }

          const uint16_t dstB = static_cast<uint16_t>(baseDstB + dstRotCd);
          if (isGrav) {
            uint64_t lm = rotMask & ~legalNextY;
            while (lm != 0ULL) {
              const int bit = __builtin_ctzll(lm);
              lm &= lm - 1ULL;
              sc.lockTable.record(bit >> 4, (bit & 15) - BFS_X_OFFSET, y, dstDas);
            }
            pushAirborne(dstB, rotMask & legalNextY);
          } else {
            pushAirborne(dstB, rotMask);
          }
        }
      };

      auto emitFreshPress = [&](uint64_t srcMask, uint64_t canShift, int dir, int dirIdx,
                                int srcRotCd) {
        const uint64_t moveBits = srcMask & canShift;
        const uint64_t shifted = (dir < 0) ? (moveBits >> 1) : (moveBits << 1);
        const uint64_t wallBits = srcMask & ~canShift;
        handlePostShift(shifted, dirIdx, /*dstDas=*/0, dpadGap, srcRotCd);
        handlePostShift(wallBits, dirIdx, DAS_MAX_CHARGE, dpadGap, srcRotCd);
      };

      for (int ci = 0; ci < curCount; ++ci) {
        const uint16_t srcB = sc.curList[ci];
        const uint64_t srcMask = sc.curMask[srcB];
        int srcHeldIdx = 0, srcDas = 0, srcDpadCd = 0, srcRotCd = 0;
        unpackBucket(srcB, srcHeldIdx, srcDas, srcDpadCd, srcRotCd);
        const int decDpadCd = (srcDpadCd > 0) ? (srcDpadCd - 1) : 0;

        // 1. Release / no D-pad input (dir = 0).
        handlePostShift(srcMask, /*dstHeldIdx=*/0, srcDas, decDpadCd, srcRotCd);

        // 2. D-pad directions: -1 (left) and +1 (right).
        for (int dir = -1; dir <= 1; dir += 2) {
          const int dirIdx = heldDirToIdx(dir);
          const uint64_t canShift = (dir < 0) ? canShiftL : canShiftR;
          const bool isContinuedHold = (srcHeldIdx == dirIdx);
          const bool isAreHold = (isStep0Are && !isContinuedHold);

          if (isContinuedHold || isAreHold) {
            if (srcDas >= DAS_FULL_THRESHOLD) {
              const uint64_t moveBits = srcMask & canShift;
              const uint64_t shifted = (dir < 0) ? (moveBits >> 1) : (moveBits << 1);
              const uint64_t wallBits = srcMask & ~canShift;
              handlePostShift(shifted, dirIdx, DAS_POST_SHIFT_CHARGE, decDpadCd, srcRotCd);
              handlePostShift(wallBits, dirIdx, DAS_MAX_CHARGE, decDpadCd, srcRotCd);
            } else {
              handlePostShift(srcMask, dirIdx, srcDas + 1, decDpadCd, srcRotCd);
              if (isAreHold && allowBothAreAndFresh && srcDpadCd == 0) {
                emitFreshPress(srcMask, canShift, dir, dirIdx, srcRotCd);
              }
            }
          } else if (srcDpadCd == 0) {
            emitFreshPress(srcMask, canShift, dir, dirIdx, srcRotCd);
          }
        }
      }

      y = nextY;
      f++;
      step++;

      if constexpr (CaptureRt) {
        if (f == rtFrame) {
          if (nextCount > 0) {
            // Run lossless compaction first (disable remFrames band so RT states keep
            // exact das), then let emitAdjStatesFromFrontier apply cfg_.phantomDom.
            compactNextFrontier(sc, nextCount, numOrients, /*remFrames=*/DAS_MAX_CHARGE, curCount);
            emitAdjStatesFromFrontier(sc, curCount, f, y, *outAdj);
          }
          return true;
        }
      }

      if (cfg_.domCdActive && nextCount > 1 && y <= maxLegalY) {
        const int remFrames = (maxLegalY - y) * cfg_.gravity + (cfg_.gravity - (f % cfg_.gravity));
        compactNextFrontier(sc, nextCount, numOrients, remFrames, curCount);
      } else {
        curCount = nextCount;
        for (int ni = 0; ni < nextCount; ++ni) {
          const uint16_t b = sc.nextList[ni];
          sc.curMask[b] = sc.nextMask[b];
          sc.curList[ni] = b;
        }
      }
    }

    return true;
  }
};

} // namespace bfs
} // namespace das

#endif // DAS_TABLEBASE_DAS_BFS_MOVE_GEN_HPP
