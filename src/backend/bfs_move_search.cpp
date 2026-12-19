#include "bfs_move_search.hpp"

#include "utils.hpp"
#include <cassert>
#include <stdint.h>
#include <string.h>

// Packed 64-bit board layout for one row y:
//   4 rotations in four 16-bit lanes (lane rot = bits [16*rot .. 16*rot + 15]).
//   Within each lane, piece x in [-2, 7] maps to bit (x + BFS_X_OFFSET) in [1, 10].
//   Bit 0 and bits 11..15 are always 0 in legalMask so << 1 and >> 1 never bleed across lanes.
static constexpr int BFS_X_MIN = -2;
static constexpr int BFS_X_MAX = 7;
static constexpr int BFS_X_OFFSET = 3;
static constexpr int BFS_Y_MIN = -2;
static constexpr int BFS_Y_MAX = 18;
static constexpr int BFS_Y_OFFSET = 2;
static constexpr int BFS_NUM_Y = BFS_Y_MAX - BFS_Y_MIN + 1; // 21 rows: [-2, 18]

// Stack fast-path capacity for the active frontier: covers cooldowns up to 15x15 (3.75 Hz)
// with zero heap allocations. Larger cooldowns (up to MAX_BFS_COOLDOWN) fall back to std::vector.
static constexpr int BFS_STACK_STATE_CAP = 256;

// Maximum frames a piece can fall from y = -2 to y = 18 at gravity = 3 (21 * 3 = 63).
static constexpr int BFS_MAX_STEPS = 72;

// 5-bit reversal lookup table for fast 10-bit board row reversal.
static constexpr uint16_t BFS_REV5_TABLE[32] = {
    0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30,
    1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31,
};

struct BfsRotGeometry {
  uint16_t validXMask = 0;
  int maxY = -100;
  int numCells = 0;
  int cellRow[4] = {};
  int cellCol[4] = {};
};

struct BfsPieceGeometry {
  int numOrientations = 0;
  BfsRotGeometry rots[4];
};

struct BfsAllPieceGeometry {
  BfsPieceGeometry pieces[7];
};

static BfsAllPieceGeometry buildBfsPieceGeometry() {
  BfsAllPieceGeometry all = {};
  for (int p = 0; p < 7; p++) {
    const Piece &piece = PIECE_LIST[p];
    BfsPieceGeometry &geom = all.pieces[p];
    int numOrients = 0;
    for (int rot = 0; rot < 4; rot++) {
      if (piece.rowsByRotation[rot][0] == NONE) {
        break;
      }
      numOrients++;
      BfsRotGeometry &rg = geom.rots[rot];
      rg.maxY = piece.maxYByRotation[rot];
      rg.numCells = 0;
      for (int cellR = 0; cellR < 4; cellR++) {
        const unsigned int rowBits = piece.rowsByRotation[rot][cellR];
        if (rowBits == NONE || rowBits == 0) {
          continue;
        }
        for (int cellC = 0; cellC < 4; cellC++) {
          if (rowBits & (1U << (9 - cellC))) {
            rg.cellRow[rg.numCells] = cellR;
            rg.cellCol[rg.numCells] = cellC;
            rg.numCells++;
          }
        }
      }
      uint16_t mask = 0;
      for (int x = BFS_X_MIN; x <= BFS_X_MAX; x++) {
        bool inBounds = true;
        for (int k = 0; k < rg.numCells; k++) {
          const int col = x + rg.cellCol[k];
          if (col < 0 || col > 9) {
            inBounds = false;
            break;
          }
        }
        if (inBounds) {
          mask |= static_cast<uint16_t>(1U << (x + BFS_X_OFFSET));
        }
      }
      rg.validXMask = mask;
    }
    geom.numOrientations = numOrients;
  }
  return all;
}

static const BfsAllPieceGeometry BFS_GEOMETRY = buildBfsPieceGeometry();

static inline uint64_t bfsStateBit(int rot, int x) {
  return 1ULL << ((rot << 4) + (x + BFS_X_OFFSET));
}

static inline int bfsCtz64(uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(v);
#else
  int n = 0;
  while ((v & 1ULL) == 0ULL) {
    v >>= 1;
    n++;
  }
  return n;
#endif
}

static inline uint64_t bfsRotateBothMask(uint64_t mask, int numOrientations) {
  if (numOrientations == 4) {
    return ((mask << 16) | (mask >> 48)) | ((mask >> 16) | (mask << 48));
  }
  // 2-orientation pieces only populate lanes 0 and 1; lane 2 spill is masked by legalMask.
  return (mask << 16) | (mask >> 16);
}

/**
 * Precomputes the packed 64-bit legalMask[y + BFS_Y_OFFSET] for every y in [-2, 18].
 * Each board row is reversed so column c sits at bit (c + BFS_X_OFFSET), allowing
 * all 10 horizontal positions for a rotation to be collision-checked in 4 shifts+ORs.
 */
static void bfsBuildLegalMasks(const unsigned int board[20], const BfsPieceGeometry &geom,
                               OUT uint64_t legalMask[BFS_NUM_Y]) {
  uint16_t revRow[22];
  revRow[0] = 0; // y = -2 (above ceiling)
  revRow[1] = 0; // y = -1 (above ceiling)
  for (int row = 0; row < 20; row++) {
    const unsigned int rowBits = board[row] & 0x3FFU;
    revRow[row + 2] = static_cast<uint16_t>((BFS_REV5_TABLE[rowBits >> 5] << 3)
                                            | (BFS_REV5_TABLE[rowBits & 31U] << 8));
  }

  for (int yIdx = 0; yIdx < BFS_NUM_Y; yIdx++) {
    const int y = yIdx - BFS_Y_OFFSET;
    uint64_t packed = 0;
    for (int rot = 0; rot < geom.numOrientations; rot++) {
      const BfsRotGeometry &rg = geom.rots[rot];
      if (y > rg.maxY) {
        continue;
      }
      // y <= rg.maxY guarantees y + rg.cellRow[k] <= 19, keeping index in [0, 21].
      uint16_t blocked = 0;
      for (int k = 0; k < rg.numCells; k++) {
        blocked |= static_cast<uint16_t>(revRow[y + rg.cellRow[k] + 2] >> rg.cellCol[k]);
      }
      const uint16_t lane = static_cast<uint16_t>(rg.validXMask & ~blocked);
      packed |= (static_cast<uint64_t>(lane) << (rot << 4));
    }
    legalMask[yIdx] = packed;
  }
}

struct PendingBfsLock {
  int rot;
  int x;
  int y;
  int lockStep;
  int mAfter;
  int rAfter;
};

struct BfsCandidateAction {
  int dx;
  int dRot;
  char notation;
};

// Backtracking preference order: prefer no-op, then single-axis inputs, then combined inputs.
// For 2-orientation pieces, prefer 'A' over 'B' (both toggle 0 <-> 1).
static constexpr BfsCandidateAction BFS_ACTIONS_4ROT[9] = {
    {0, 0, '.'},  {-1, 0, 'L'}, {1, 0, 'R'},   {0, 1, 'A'},  {0, -1, 'B'},
    {-1, 1, 'E'}, {1, 1, 'I'},  {-1, -1, 'F'}, {1, -1, 'G'},
};
static constexpr BfsCandidateAction BFS_ACTIONS_2ROT[6] = {
    {0, 0, '.'}, {-1, 0, 'L'}, {1, 0, 'R'}, {0, 1, 'A'}, {-1, 1, 'E'}, {1, 1, 'I'},
};
static constexpr BfsCandidateAction BFS_ACTIONS_1ROT[3] = {
    {0, 0, '.'},
    {-1, 0, 'L'},
    {1, 0, 'R'},
};

static inline int bfsCollectPrevCooldowns(int delta, int cdAfter, int maxCd, int out[2]) {
  int count = 0;
  if (delta != 0) {
    out[count++] = 0;
  } else {
    if (cdAfter == 0) {
      out[count++] = 0;
    }
    if (cdAfter + 1 <= maxCd) {
      out[count++] = cdAfter + 1;
    }
  }
  return count;
}

static std::string bfsReconstructSequence(const PendingBfsLock &lock,
                                          const std::vector<uint64_t> &histCur,
                                          const int stepY[BFS_MAX_STEPS],
                                          const uint64_t legalMask[BFS_NUM_Y], int dpadCooldown,
                                          int effRotCooldown, int numOrientations) {
  const int rotStates = effRotCooldown + 1;
  const int stateCount = (dpadCooldown + 1) * rotStates;

  const BfsCandidateAction *actions = BFS_ACTIONS_4ROT;
  int numActions = 9;
  if (numOrientations == 2) {
    actions = BFS_ACTIONS_2ROT;
    numActions = 6;
  } else if (numOrientations == 1) {
    actions = BFS_ACTIONS_1ROT;
    numActions = 3;
  }

  std::string seq(static_cast<size_t>(lock.lockStep + 1), '.');
  int curRot = lock.rot;
  int curX = lock.x;
  int mAfter = lock.mAfter;
  int rAfter = lock.rAfter;

  for (int s = lock.lockStep; s >= 0; s--) {
    const uint64_t *slice = histCur.data() + static_cast<size_t>(s) * stateCount;
    const uint64_t legalS = legalMask[stepY[s] + BFS_Y_OFFSET];
    bool matched = false;

    for (int a = 0; a < numActions && !matched; a++) {
      const int dx = actions[a].dx;
      const int dRot = actions[a].dRot;

      if (dx != 0 && mAfter != dpadCooldown) {
        continue;
      }
      if (dRot != 0 && rAfter != effRotCooldown) {
        continue;
      }

      const int prevX = curX - dx;
      if (prevX < BFS_X_MIN || prevX > BFS_X_MAX) {
        continue;
      }
      const int prevRot =
          (dRot != 0) ? ((curRot - dRot + numOrientations) % numOrientations) : curRot;

      // Shift executes before rotate: when both happen on the same frame, the
      // post-shift / pre-rotate position (prevRot, curX) must be legal at stepY[s].
      if (dx != 0 && dRot != 0 && (legalS & bfsStateBit(prevRot, curX)) == 0ULL) {
        continue;
      }

      int mCandidates[2];
      const int mCount = bfsCollectPrevCooldowns(dx, mAfter, dpadCooldown, mCandidates);
      int rCandidates[2];
      const int rCount = bfsCollectPrevCooldowns(dRot, rAfter, effRotCooldown, rCandidates);

      const uint64_t prevBit = bfsStateBit(prevRot, prevX);
      for (int mi = 0; mi < mCount && !matched; mi++) {
        const int mBefore = mCandidates[mi];
        const int mOffset = mBefore * rotStates;
        for (int ri = 0; ri < rCount; ri++) {
          const int rBefore = rCandidates[ri];
          if (slice[mOffset + rBefore] & prevBit) {
            seq[static_cast<size_t>(s)] = actions[a].notation;
            curRot = prevRot;
            curX = prevX;
            mAfter = mBefore;
            rAfter = rBefore;
            matched = true;
            break;
          }
        }
      }
    }
    assert(matched);
  }
  return seq;
}

int bfsMoveSearch(const unsigned int board[20], const Piece *piece, int level, int dpadCooldown,
                  int rotCooldown, bool returnInputSequences,
                  OUT std::vector<BfsMovePossibility> &results, const BfsMoveSearchContext &ctx) {
  results.clear();

  if (piece == nullptr || piece->index < 0 || piece->index > 6 || level < 0) {
    return 0;
  }
  if (dpadCooldown < 0
      || dpadCooldown > MAX_BFS_COOLDOWN
      || rotCooldown < 0
      || rotCooldown > MAX_BFS_COOLDOWN) {
    return 0;
  }

  const BfsPieceGeometry &geom = BFS_GEOMETRY.pieces[piece->index];
  const int numOrientations = geom.numOrientations;
  const int effRotCooldown = (numOrientations == 1) ? 0 : rotCooldown;

  const int startX = INITIAL_X + ctx.existingXOffset;
  const int startY = piece->initialY + ctx.existingYOffset;
  const int startRot = ctx.existingRotation;
  const int initDpadCd = ctx.initialDpadCooldown;

  if (startX < BFS_X_MIN
      || startX > BFS_X_MAX
      || startY < BFS_Y_MIN
      || startY > BFS_Y_MAX
      || startRot < 0
      || startRot >= numOrientations
      || ctx.framesAlreadyElapsed < 0
      || initDpadCd < 0
      || initDpadCd > dpadCooldown
      || ctx.initialRotCooldown < 0
      || ctx.initialRotCooldown > rotCooldown) {
    return 0;
  }
  const int initRotCd = (numOrientations == 1) ? 0 : ctx.initialRotCooldown;

  uint64_t legalMask[BFS_NUM_Y];
  bfsBuildLegalMasks(board, geom, legalMask);

  const uint64_t startBit = bfsStateBit(startRot, startX);
  if ((legalMask[startY + BFS_Y_OFFSET] & startBit) == 0ULL) {
    return 0; // immediate collision at spawn / starting state
  }

  const int dpadStates = dpadCooldown + 1;
  const int rotStates = effRotCooldown + 1;
  const int stateCount = dpadStates * rotStates;

  uint64_t curStack[BFS_STACK_STATE_CAP];
  uint64_t midStack[BFS_STACK_STATE_CAP];
  uint64_t afterStack[BFS_STACK_STATE_CAP];
  std::vector<uint64_t> heapBuffers;

  uint64_t *cur = curStack;
  uint64_t *mid = midStack;
  uint64_t *after = afterStack;
  if (stateCount > BFS_STACK_STATE_CAP) {
    heapBuffers.assign(static_cast<size_t>(stateCount) * 3, 0ULL);
    cur = heapBuffers.data();
    mid = cur + stateCount;
    after = mid + stateCount;
  } else {
    memset(cur, 0, static_cast<size_t>(stateCount) * sizeof(uint64_t));
  }

  cur[initDpadCd * rotStates + initRotCd] = startBit;

  const int gravity = getGravity(level);
  const bool gravityDoubled = isGravityDoubled(level);
  const int gravitySteps = gravityDoubled ? 2 : 1;

  uint64_t lockedAtY[BFS_NUM_Y] = {};
  std::vector<uint64_t> histCur;
  int stepY[BFS_MAX_STEPS];
  std::vector<PendingBfsLock> pendingLocks;
  if (returnInputSequences) {
    const int estSteps = (BFS_Y_MAX - startY + 2) * gravity;
    histCur.reserve(static_cast<size_t>(estSteps) * stateCount);
    pendingLocks.reserve(64);
  }

  int y = startY;
  // Reduce modulo gravity so extreme framesAlreadyElapsed values cannot overflow on increment.
  int frameIndex = ctx.framesAlreadyElapsed % gravity;

  for (int step = 0; step < BFS_MAX_STEPS && y <= BFS_Y_MAX; step++) {
    if (returnInputSequences) {
      stepY[step] = y;
      histCur.insert(histCur.end(), cur, cur + stateCount);
    }

    const uint64_t legalY = legalMask[y + BFS_Y_OFFSET];

    // Pass 1: D-pad (L / R / stay) updates x and dpad cooldown, keeping rot cooldown intact.
    // Written row-major without pre-zeroing: every slot in mid[0..stateCount-1] is overwritten.
    if (dpadCooldown == 0) {
      for (int rotCd = 0; rotCd < rotStates; rotCd++) {
        const uint64_t readyMask = cur[rotCd];
        mid[rotCd] = readyMask | (((readyMask << 1) | (readyMask >> 1)) & legalY);
      }
    } else {
      // Row 0 receives stay-at-0 plus cd=1 decrementing to 0.
      const uint64_t *curRow1 = cur + rotStates;
      for (int rotCd = 0; rotCd < rotStates; rotCd++) {
        mid[rotCd] = cur[rotCd] | curRow1[rotCd];
      }
      // Rows 1..(dpadCooldown - 1) receive rows 2..dpadCooldown shifted down by 1.
      if (dpadCooldown >= 2) {
        memcpy(mid + rotStates, cur + static_cast<size_t>(2) * rotStates,
               static_cast<size_t>(dpadCooldown - 1) * rotStates * sizeof(uint64_t));
      }
      // Row dpadCooldown receives fresh L/R shifts from row 0.
      uint64_t *midLast = mid + static_cast<size_t>(dpadCooldown) * rotStates;
      for (int rotCd = 0; rotCd < rotStates; rotCd++) {
        const uint64_t readyMask = cur[rotCd];
        midLast[rotCd] = ((readyMask << 1) | (readyMask >> 1)) & legalY;
      }
    }

    // Pass 2: Rotation (A / B / stay) updates rot and rot cooldown, keeping dpad cooldown intact.
    if (numOrientations == 1) {
      std::swap(mid, after);
    } else if (effRotCooldown == 0) {
      for (int dpadCd = 0; dpadCd <= dpadCooldown; dpadCd++) {
        const uint64_t readyMask = mid[dpadCd];
        after[dpadCd] = readyMask | (bfsRotateBothMask(readyMask, numOrientations) & legalY);
      }
    } else {
      for (int dpadCd = 0; dpadCd <= dpadCooldown; dpadCd++) {
        const int rowOff = dpadCd * rotStates;
        const uint64_t readyMask = mid[rowOff];
        after[rowOff] = readyMask | mid[rowOff + 1];
        for (int rotCd = 1; rotCd < effRotCooldown; rotCd++) {
          after[rowOff + rotCd] = mid[rowOff + rotCd + 1];
        }
        after[rowOff + effRotCooldown] = bfsRotateBothMask(readyMask, numOrientations) & legalY;
      }
    }

    // Pass 3: Gravity & locking.
    if (isGravityDropFrame(frameIndex, gravity)) {
      bool anyAlive = false;
      for (int g = 0; g < gravitySteps && y <= BFS_Y_MAX; g++) {
        const uint64_t nextLegal = (y + 1 <= BFS_Y_MAX) ? legalMask[y + 1 + BFS_Y_OFFSET] : 0ULL;
        uint64_t unionMask = 0ULL;
        for (int i = 0; i < stateCount; i++) {
          unionMask |= after[i];
        }
        const uint64_t lockedNow = unionMask & ~nextLegal;
        const uint64_t newLocks = lockedNow & ~lockedAtY[y + BFS_Y_OFFSET];
        if (newLocks != 0ULL) {
          lockedAtY[y + BFS_Y_OFFSET] |= newLocks;
          if (returnInputSequences) {
            uint64_t bits = newLocks;
            while (bits != 0ULL) {
              const int bitIdx = bfsCtz64(bits);
              bits &= bits - 1ULL;
              const uint64_t bitMask = 1ULL << bitIdx;
              const int rot = bitIdx >> 4;
              const int x = (bitIdx & 15) - BFS_X_OFFSET;
              // Scan ascending (dpadCd, rotCd) to pick the lowest remaining cooldown at lock.
              int foundM = 0;
              int foundR = 0;
              bool found = false;
              for (int dpadCd = 0; dpadCd <= dpadCooldown && !found; dpadCd++) {
                const int rowOff = dpadCd * rotStates;
                for (int rotCd = 0; rotCd <= effRotCooldown; rotCd++) {
                  if (after[rowOff + rotCd] & bitMask) {
                    foundM = dpadCd;
                    foundR = rotCd;
                    found = true;
                    break;
                  }
                }
              }
              pendingLocks.push_back({rot, x, y, step, foundM, foundR});
            }
          }
        }

        anyAlive = (unionMask & nextLegal) != 0ULL;
        y++;
        if (!anyAlive) {
          break;
        }
        // Only mask out locked bits when at least one state locked on this drop.
        if (lockedNow != 0ULL) {
          for (int i = 0; i < stateCount; i++) {
            after[i] &= nextLegal;
          }
        }
      }
      if (!anyAlive) {
        break;
      }
    }

    std::swap(cur, after);
    frameIndex++;
  }

  // Note: result order is unspecified and differs between returnInputSequences modes.
  if (returnInputSequences) {
    results.reserve(pendingLocks.size());
    for (const PendingBfsLock &lock : pendingLocks) {
      BfsMovePossibility p;
      p.x = lock.x;
      p.y = lock.y;
      p.rotationIndex = lock.rot;
      p.inputSequence = bfsReconstructSequence(lock, histCur, stepY, legalMask, dpadCooldown,
                                               effRotCooldown, numOrientations);
      results.push_back(std::move(p));
    }
  } else {
    results.reserve(64);
    for (int yIdx = 0; yIdx < BFS_NUM_Y; yIdx++) {
      uint64_t bits = lockedAtY[yIdx];
      if (bits == 0ULL) {
        continue;
      }
      const int lockY = yIdx - BFS_Y_OFFSET;
      while (bits != 0ULL) {
        const int bitIdx = bfsCtz64(bits);
        bits &= bits - 1ULL;
        const int rot = bitIdx >> 4;
        const int x = (bitIdx & 15) - BFS_X_OFFSET;
        results.push_back({x, lockY, rot, std::string()});
      }
    }
  }

  return static_cast<int>(results.size());
}

std::string bfsMoveSearchJson(const std::string &boardStr, int level, int pieceIndex,
                              int dpadCooldown, int rotCooldown, bool returnInputSequences) {
  if (boardStr.size() != 200) {
    return "Error: invalid board string (expected 200 characters of 0/1).";
  }
  for (int i = 0; i < 200; i++) {
    if (boardStr[i] != '0' && boardStr[i] != '1') {
      return "Error: invalid board string (expected 200 characters of 0/1).";
    }
  }
  if (level < 0) {
    return "Error: invalid level value (expected a non-negative integer).";
  }
  if (pieceIndex < 0 || pieceIndex > 6) {
    return "Error: unknown piece index (expected 0-6).";
  }
  if (dpadCooldown < 0 || dpadCooldown > MAX_BFS_COOLDOWN) {
    return "Error: invalid dpadCooldown (expected 0-" + std::to_string(MAX_BFS_COOLDOWN) + ").";
  }
  if (rotCooldown < 0 || rotCooldown > MAX_BFS_COOLDOWN) {
    return "Error: invalid rotCooldown (expected 0-" + std::to_string(MAX_BFS_COOLDOWN) + ").";
  }

  unsigned int board[20] = {};
  encodeBoard(boardStr.c_str(), board);

  std::vector<BfsMovePossibility> results;
  bfsMoveSearch(board, &PIECE_LIST[pieceIndex], level, dpadCooldown, rotCooldown,
                returnInputSequences, results);

  std::string out = "{";
  out.reserve(results.size() * (returnInputSequences ? 80 : 18) + 2);
  for (size_t i = 0; i < results.size(); i++) {
    if (i > 0) {
      out += ",";
    }
    const BfsMovePossibility &p = results[i];
    out += "\"";
    out += std::to_string(p.rotationIndex);
    out += "|";
    out += std::to_string(p.x);
    out += "|";
    out += std::to_string(p.y);
    out += "\":";
    if (returnInputSequences) {
      out += "\"";
      out += p.inputSequence;
      out += "\"";
    } else {
      out += "null";
    }
  }
  out += "}";
  return out;
}
