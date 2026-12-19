#ifndef BFS_MOVE_SEARCH_TESTS
#define BFS_MOVE_SEARCH_TESTS

#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace bfs_test_helpers {

static void setBoardCell(unsigned int board[20], int row, int col) { board[row] |= CELL_BIT(col); }

static void initGameStateFromBoard(const unsigned int rawBoard[20], int level, GameState &gs) {
  gs = {};
  memcpy(gs.board, rawBoard, sizeof(gs.board));
  gs.level = level;
  getSurfaceArray(gs.board, gs.surfaceArray);
  auto holes = updateSurfaceAndHoles(gs.surfaceArray, gs.board, 9, false);
  gs.numTrueHoles = holes.first;
  gs.numPartialHoles = holes.second;
}

static void decodeBfsChar(char c, int &dx, int &dRot) {
  switch (c) {
  case '.':
    dx = 0;
    dRot = 0;
    break;
  case 'L':
    dx = -1;
    dRot = 0;
    break;
  case 'R':
    dx = 1;
    dRot = 0;
    break;
  case 'A':
    dx = 0;
    dRot = 1;
    break;
  case 'B':
    dx = 0;
    dRot = -1;
    break;
  case 'E':
    dx = -1;
    dRot = 1;
    break;
  case 'I':
    dx = 1;
    dRot = 1;
    break;
  case 'F':
    dx = -1;
    dRot = -1;
    break;
  case 'G':
    dx = 1;
    dRot = -1;
    break;
  default:
    dx = 99;
    dRot = 99;
    break;
  }
}

static int numOrientsForPiece(const Piece *piece) {
  int n = 0;
  for (int rot = 0; rot < 4; rot++) {
    if (piece->rowsByRotation[rot][0] == NONE) {
      break;
    }
    n++;
  }
  return n;
}

/**
 * Independent forward verifier using collision() directly (no bitboard code shared).
 * Checks cooldown invariants, non-collision of shift then rotate, and exact lock on the
 * final frame of seq at (outRot, outX, outY).
 */
static bool verifySequenceForward(const unsigned int board[20], const Piece *piece, int level,
                                  int dpadCooldown, int rotCooldown, const std::string &seq,
                                  const BfsMoveSearchContext &ctx, int &outRot, int &outX,
                                  int &outY, std::string &errMsg) {
  if (seq.empty()) {
    errMsg = "empty sequence";
    return false;
  }
  const int numOrients = numOrientsForPiece(piece);
  const int gravity = getGravity(level);
  const bool gravityDoubled = isGravityDoubled(level);
  const int gravitySteps = gravityDoubled ? 2 : 1;

  int x = INITIAL_X + ctx.existingXOffset;
  int y = piece->initialY + ctx.existingYOffset;
  int rot = ctx.existingRotation;
  int cdM = ctx.initialDpadCooldown;
  int cdR = (numOrients == 1) ? 0 : ctx.initialRotCooldown;
  int frameIndex = ctx.framesAlreadyElapsed;

  if (collision(board, piece, x, y, rot)) {
    errMsg = "immediate spawn collision";
    return false;
  }

  for (size_t s = 0; s < seq.size(); s++) {
    int dx = 0;
    int dRot = 0;
    decodeBfsChar(seq[s], dx, dRot);
    if (dx == 99) {
      errMsg = std::string("unknown input char: ") + seq[s];
      return false;
    }

    if (dx != 0) {
      if (cdM > 0) {
        errMsg = "dpad input during cooldown at step " + std::to_string(s);
        return false;
      }
      if (collision(board, piece, x + dx, y, rot)) {
        errMsg = "shift collision at step " + std::to_string(s);
        return false;
      }
      x += dx;
      cdM = dpadCooldown;
    } else if (cdM > 0) {
      cdM--;
    }

    if (dRot != 0) {
      if (numOrients == 1) {
        errMsg = "rotation input on O piece at step " + std::to_string(s);
        return false;
      }
      if (cdR > 0) {
        errMsg = "rotation input during cooldown at step " + std::to_string(s);
        return false;
      }
      const int nextRot = (rot + dRot + numOrients) % numOrients;
      if (collision(board, piece, x, y, nextRot)) {
        errMsg = "rotation collision at step " + std::to_string(s);
        return false;
      }
      rot = nextRot;
      cdR = rotCooldown;
    } else if (cdR > 0) {
      cdR--;
    }

    bool locked = false;
    if (isGravityDropFrame(frameIndex, gravity)) {
      for (int g = 0; g < gravitySteps; g++) {
        if (collision(board, piece, x, y + 1, rot)) {
          locked = true;
          break;
        }
        y++;
      }
    }

    if (s + 1 < seq.size() && locked) {
      errMsg =
          "locked prematurely at step " + std::to_string(s) + " of " + std::to_string(seq.size());
      return false;
    }
    if (s + 1 == seq.size() && !locked) {
      errMsg = "did not lock on final step " + std::to_string(s);
      return false;
    }
    frameIndex++;
  }

  outRot = rot;
  outX = x;
  outY = y;
  return true;
}

/**
 * Dead-simple reference BFS oracle using collision() directly with no bitboard packing.
 */
static std::set<std::tuple<int, int, int>>
naiveBfsOracle(const unsigned int board[20], const Piece *piece, int level, int dpadCooldown,
               int rotCooldown, const BfsMoveSearchContext &ctx = BfsMoveSearchContext()) {
  std::set<std::tuple<int, int, int>> locked;
  const int numOrients = numOrientsForPiece(piece);
  const int gravity = getGravity(level);
  const int gravitySteps = isGravityDoubled(level) ? 2 : 1;

  const int startX = INITIAL_X + ctx.existingXOffset;
  const int startY = piece->initialY + ctx.existingYOffset;
  const int startRot = ctx.existingRotation;
  const int initRotCd = (numOrients == 1) ? 0 : ctx.initialRotCooldown;

  if (collision(board, piece, startX, startY, startRot)) {
    return locked;
  }

  using State = std::tuple<int, int, int, int>; // rot, x, cdM, cdR
  std::set<State> cur;
  cur.insert({startRot, startX, ctx.initialDpadCooldown, initRotCd});
  int y = startY;
  int frame = ctx.framesAlreadyElapsed;

  for (int step = 0; step < 70 && !cur.empty() && y <= 18; step++, frame++) {
    std::set<State> after;
    for (const auto &st : cur) {
      int rot, x, cdM, cdR;
      std::tie(rot, x, cdM, cdR) = st;
      const int dxs[3] = {0, -1, 1};
      const int dRots[3] = {0, 1, -1};
      for (int dx : dxs) {
        if (dx != 0 && cdM > 0) {
          continue;
        }
        const int nx = x + dx;
        if (dx != 0 && collision(board, piece, nx, y, rot)) {
          continue;
        }
        const int ncdM = (dx != 0) ? dpadCooldown : (cdM > 0 ? cdM - 1 : 0);
        for (int dRot : dRots) {
          if (dRot != 0 && (numOrients == 1 || cdR > 0)) {
            continue;
          }
          const int nrot = (dRot == 0) ? rot : ((rot + dRot + numOrients) % numOrients);
          if (dRot != 0 && collision(board, piece, nx, y, nrot)) {
            continue;
          }
          const int ncdR = (dRot != 0) ? rotCooldown : (cdR > 0 ? cdR - 1 : 0);
          after.insert({nrot, nx, ncdM, ncdR});
        }
      }
    }

    if (isGravityDropFrame(frame, gravity)) {
      for (int g = 0; g < gravitySteps && y <= 18; g++) {
        std::set<State> next;
        for (const auto &st : after) {
          int rot, x, cdM, cdR;
          std::tie(rot, x, cdM, cdR) = st;
          if (collision(board, piece, x, y + 1, rot)) {
            locked.insert({rot, x, y});
          } else {
            next.insert(st);
          }
        }
        after.swap(next);
        y++;
      }
    }
    cur.swap(after);
  }
  return locked;
}

static std::set<std::tuple<int, int, int>> toKeySet(const std::vector<BfsMovePossibility> &moves) {
  std::set<std::tuple<int, int, int>> keys;
  for (const auto &m : moves) {
    keys.insert({m.rotationIndex, m.x, m.y});
  }
  return keys;
}

static bool hasMove(const std::vector<BfsMovePossibility> &moves, int rot, int x, int y) {
  for (const auto &m : moves) {
    if (m.rotationIndex == rot && m.x == x && m.y == y) {
      return true;
    }
  }
  return false;
}

static bool hasFastMove(const std::vector<LockPlacement> &moves, int rot, int x, int y) {
  for (const auto &m : moves) {
    if (m.rotationIndex == rot && m.x == x && m.y == y) {
      return true;
    }
  }
  return false;
}

static void makeRandomBoard(std::mt19937 &rng, int maxHeight, unsigned int board[20]) {
  memset(board, 0, sizeof(unsigned int) * 20);
  for (int row = 20 - maxHeight; row < 20; row++) {
    unsigned int bits = 0;
    for (int col = 0; col < 10; col++) {
      if (rng() % 100 < 55) {
        bits |= CELL_BIT(col);
      }
    }
    if (bits == FULL_ROW) {
      bits ^= CELL_BIT(rng() % 10);
    }
    board[row] = bits;
  }
}

} // namespace bfs_test_helpers

TEST_CASE("BFS move search: returnInputSequences parity & forward simulation across all pieces") {
  using namespace bfs_test_helpers;
  std::mt19937 rng(12345);

  std::vector<std::vector<unsigned int>> boards;
  boards.push_back(std::vector<unsigned int>(20, 0));
  for (int b = 0; b < 6; b++) {
    unsigned int raw[20] = {};
    makeRandomBoard(rng, 4 + b * 2, raw);
    GameState gs;
    initGameStateFromBoard(raw, 18, gs); // populates auxiliary hole/tuck bits
    boards.emplace_back(gs.board, gs.board + 20);
  }

  const int levels[] = {18, 19, 29};
  const std::pair<int, int> cooldowns[] = {{0, 0}, {1, 1}, {2, 2}, {3, 3}, {5, 5}, {5, 2}, {2, 5}};

  for (const auto &boardVec : boards) {
    const unsigned int *board = boardVec.data();
    for (int level : levels) {
      for (const auto &cd : cooldowns) {
        for (int pIdx = 0; pIdx < 7; pIdx++) {
          const Piece *piece = &PIECE_LIST[pIdx];
          std::vector<BfsMovePossibility> noSeq;
          std::vector<BfsMovePossibility> withSeq;

          const int n1 = bfsMoveSearch(board, piece, level, cd.first, cd.second, false, noSeq);
          const int n2 = bfsMoveSearch(board, piece, level, cd.first, cd.second, true, withSeq);
          REQUIRE(n1 == n2);
          REQUIRE(noSeq.size() == static_cast<size_t>(n1));
          REQUIRE(withSeq.size() == static_cast<size_t>(n2));

          auto set1 = toKeySet(noSeq);
          auto set2 = toKeySet(withSeq);
          REQUIRE(set1.size() == noSeq.size());   // no duplicates
          REQUIRE(set2.size() == withSeq.size()); // no duplicates
          REQUIRE(set1 == set2);

          for (const auto &m : noSeq) {
            CHECK(m.inputSequence.empty());
          }
          for (const auto &m : withSeq) {
            int simRot = -1, simX = -1, simY = -1;
            std::string err;
            bool ok =
                verifySequenceForward(board, piece, level, cd.first, cd.second, m.inputSequence,
                                      BfsMoveSearchContext(), simRot, simX, simY, err);
            INFO("piece="
                 << piece->id
                 << " level="
                 << level
                 << " cd="
                 << cd.first
                 << "/"
                 << cd.second
                 << " target="
                 << m.rotationIndex
                 << "|"
                 << m.x
                 << "|"
                 << m.y
                 << " seq="
                 << m.inputSequence
                 << " err="
                 << err);
            REQUIRE(ok);
            CHECK(simRot == m.rotationIndex);
            CHECK(simX == m.x);
            CHECK(simY == m.y);
          }
        }
      }
    }
  }
}

TEST_CASE("BFS move search: pole vault over tall spire missed by fastMoveSearch") {
  using namespace bfs_test_helpers;

  // Spire in col 6 rows 3..19 (height 17) on L18 (gravity=3) at 15 Hz (cd=3).
  // L-piece spawns at (x=3, y=-1, rot=0) with its hanging foot at (r=2, c=1):
  // walking right in rot=0 collides with (row 3, col 6) and locks on top of the spire,
  // whereas rotating to clear col 6 and rotating back to rot=0 on the right side
  // reaches (rot=0, x=6, y=17).
  unsigned int board[20] = {};
  for (int row = 3; row < 20; row++) {
    setBoardCell(board, row, 6);
  }
  GameState gs;
  initGameStateFromBoard(board, 18, gs);

  std::vector<LockPlacement> fastMoves;
  fastMoveSearch(gs, &PIECE_L, "X...", fastMoves);

  std::vector<BfsMovePossibility> bfsMoves;
  bfsMoveSearch(board, &PIECE_L, 18, 3, 3, true, bfsMoves);

  CHECK_FALSE(hasFastMove(fastMoves, 0, 6, 17));
  REQUIRE(hasMove(bfsMoves, 0, 6, 17));

  for (const auto &m : bfsMoves) {
    if (m.rotationIndex == 0 && m.x == 6 && m.y == 17) {
      int simRot = -1, simX = -1, simY = -1;
      std::string err;
      REQUIRE(verifySequenceForward(board, &PIECE_L, 18, 3, 3, m.inputSequence,
                                    BfsMoveSearchContext(), simRot, simX, simY, err));
      CHECK(simRot == 0);
      CHECK(simX == 6);
      CHECK(simY == 17);
      CHECK(m.inputSequence.find_first_of("ABEFGI") != std::string::npos);
    }
  }
}

TEST_CASE("BFS move search: multi-tuck deep under overhang missed by fastMoveSearch") {
  using namespace bfs_test_helpers;

  // Overhang ceiling at row 15 covering cols 0..3 with open rows 16..19 underneath.
  // At L18 (gravity=3) and 30 Hz (cd=1), an O-piece drops past row 15 at x=3 (cols 4..5)
  // and tucks left multiple times across rows 15..17 to reach x=0 (cols 1..2) and
  // x=-1 (cols 0..1) at y=17 — beyond fastMoveSearch's single-step tuck limit.
  unsigned int board[20] = {};
  for (int col = 0; col <= 3; col++) {
    setBoardCell(board, 15, col);
  }
  GameState gs;
  initGameStateFromBoard(board, 18, gs);

  std::vector<LockPlacement> fastMoves;
  fastMoveSearch(gs, &PIECE_O, "X.", fastMoves);

  std::vector<BfsMovePossibility> bfsMoves;
  bfsMoveSearch(board, &PIECE_O, 18, 1, 1, true, bfsMoves);

  CHECK_FALSE(hasFastMove(fastMoves, 0, -1, 17));
  CHECK_FALSE(hasFastMove(fastMoves, 0, 0, 17));
  REQUIRE(hasMove(bfsMoves, 0, -1, 17));
  REQUIRE(hasMove(bfsMoves, 0, 0, 17));

  for (const auto &m : bfsMoves) {
    if (m.x == -1 && m.y == 17) {
      int simRot = -1, simX = -1, simY = -1;
      std::string err;
      REQUIRE(verifySequenceForward(board, &PIECE_O, 18, 1, 1, m.inputSequence,
                                    BfsMoveSearchContext(), simRot, simX, simY, err));
      CHECK(simRot == 0);
      CHECK(simX == -1);
      CHECK(simY == 17);
    }
  }
}

TEST_CASE("BFS move search: tuck-into-spin under overhang") {
  using namespace bfs_test_helpers;

  // Classic NES T-spin slot under a right-side overhang: floor at row 19 with a 1-cell
  // pit at col 2, overhang at (row 17, col 3) blocking a flat rot=0 drop into x=0.
  // T-piece must drop vertically in rot=1 (nub facing left into open col 1) and spin
  // CCW ('B') into rot=0 at (x=0, y=17), filling row 18 cols 1..3 and row 19 col 2.
  unsigned int board[20] = {};
  for (int col = 0; col < 10; col++) {
    if (col != 2) {
      setBoardCell(board, 19, col);
    }
  }
  setBoardCell(board, 17, 3);
  setBoardCell(board, 18, 0);
  setBoardCell(board, 18, 4);

  std::vector<BfsMovePossibility> bfsMoves;
  bfsMoveSearch(board, &PIECE_T, 18, 5, 5, true, bfsMoves);

  REQUIRE(hasMove(bfsMoves, 0, 0, 17));
  for (const auto &m : bfsMoves) {
    if (m.rotationIndex == 0 && m.x == 0 && m.y == 17) {
      int simRot = -1, simX = -1, simY = -1;
      std::string err;
      REQUIRE(verifySequenceForward(board, &PIECE_T, 18, 5, 5, m.inputSequence,
                                    BfsMoveSearchContext(), simRot, simX, simY, err));
      CHECK(simRot == 0);
      CHECK(simX == 0);
      CHECK(simY == 17);
    }
  }
}

TEST_CASE("BFS move search: same-frame Shift-then-Rotate ordering") {
  using namespace bfs_test_helpers;

  // On L29 (gravity=1), fill row 1 everywhere except col 6.
  // I-piece spawns at (x=3, y=-2, rot=0, row 0 cols 3..6). To pass through the sole
  // vertical gap at col 6 on frame 0, it MUST shift R first to x=4 (row 0 cols 4..7)
  // and THEN rotate A on the same frame ('I') into (x=4, rot=1, col 6 rows 0..1).
  // Rotating A before shifting R would collide with (row 1, col 5).
  unsigned int board[20] = {};
  for (int col = 0; col < 10; col++) {
    if (col != 6) {
      setBoardCell(board, 1, col);
    }
  }

  std::vector<BfsMovePossibility> bfsMoves;
  bfsMoveSearch(board, &PIECE_I, 29, 5, 5, true, bfsMoves);

  REQUIRE(hasMove(bfsMoves, 1, 4, 16));
  for (const auto &m : bfsMoves) {
    if (m.rotationIndex == 1 && m.x == 4 && m.y == 16) {
      CHECK(m.inputSequence[0] == 'I');
      int simRot = -1, simX = -1, simY = -1;
      std::string err;
      REQUIRE(verifySequenceForward(board, &PIECE_I, 29, 5, 5, m.inputSequence,
                                    BfsMoveSearchContext(), simRot, simX, simY, err));
      CHECK(simRot == 1);
      CHECK(simX == 4);
      CHECK(simY == 16);
    }
  }

  // Converse: blocking (row 0, col 7) forbids shifting R first to x=4 while flat, even
  // though the post-rotate target (x=4, rot=1, col 6) is open — so 'I' must fail.
  setBoardCell(board, 0, 7);
  std::vector<BfsMovePossibility> blockedMoves;
  bfsMoveSearch(board, &PIECE_I, 29, 5, 5, true, blockedMoves);
  CHECK_FALSE(hasMove(blockedMoves, 1, 4, 16));
}

TEST_CASE("BFS move search: superset of fastMoveSearch on integer timelines") {
  using namespace bfs_test_helpers;
  std::mt19937 rng(98765);

  const char *timelines[] = {"X.....", "X....", "X...", "X..", "X."};
  const int cooldowns[] = {5, 4, 3, 2, 1};
  const int levels[] = {18, 19, 29};

  for (int b = 0; b < 5; b++) {
    unsigned int raw[20] = {};
    if (b > 0) {
      makeRandomBoard(rng, 3 + b * 3, raw);
    }
    for (int level : levels) {
      GameState gs;
      initGameStateFromBoard(raw, level, gs);
      for (int t = 0; t < 5; t++) {
        for (int pIdx = 0; pIdx < 7; pIdx++) {
          const Piece *piece = &PIECE_LIST[pIdx];
          std::vector<LockPlacement> fastMoves;
          fastMoveSearch(gs, piece, timelines[t], fastMoves);

          std::vector<BfsMovePossibility> bfsMoves;
          bfsMoveSearch(gs, piece, cooldowns[t], cooldowns[t], false, bfsMoves);
          auto bfsSet = toKeySet(bfsMoves);

          for (const auto &fm : fastMoves) {
            INFO("board="
                 << b
                 << " level="
                 << level
                 << " tl="
                 << timelines[t]
                 << " piece="
                 << piece->id
                 << " move="
                 << fm.rotationIndex
                 << "|"
                 << fm.x
                 << "|"
                 << fm.y
                 << " tuck="
                 << fm.tuckInput);
            // fastMoveSearch's findTucks approximates tuck availability without full fall
            // simulation, so assert strict superset over non-tuck placements.
            if (fm.tuckInput == NO_TUCK_NOTATION) {
              CHECK(bfsSet.count({fm.rotationIndex, fm.x, fm.y}) == 1);
            }
          }
        }
      }
    }
  }
}

TEST_CASE("BFS move search: independent cooldowns (staggered A then R, and L/R mutual cooldown)") {
  using namespace bfs_test_helpers;

  // Part 1: Independent channels allow A on frame 0 followed immediately by R on frame 1
  // even when both cooldowns are 5 (10 Hz).
  // On L29 (gravity=1), I-piece spawns at (x=3, y=-2, rot=0, cols 3..6).
  // - (row 0, col 7) blocks shifting R on frame 0 while flat.
  // - (row 3, col 5) locks vertical I at col 5 on frame 1 unless shifted R to col 6 on frame 1.
  // Reaching (rot=1, x=4, y=16) therefore requires A on frame 0 and R on frame 1.
  unsigned int board[20] = {};
  setBoardCell(board, 0, 7);
  setBoardCell(board, 3, 5);

  std::vector<BfsMovePossibility> bfsMoves;
  bfsMoveSearch(board, &PIECE_I, 29, 5, 5, true, bfsMoves);

  REQUIRE(hasMove(bfsMoves, 1, 4, 16));
  for (const auto &m : bfsMoves) {
    if (m.rotationIndex == 1 && m.x == 4 && m.y == 16) {
      REQUIRE(m.inputSequence.size() >= 2);
      CHECK(m.inputSequence[0] == 'A');
      CHECK(m.inputSequence[1] == 'R');
      int simRot = -1, simX = -1, simY = -1;
      std::string err;
      REQUIRE(verifySequenceForward(board, &PIECE_I, 29, 5, 5, m.inputSequence,
                                    BfsMoveSearchContext(), simRot, simX, simY, err));
    }
  }

  // Part 2: Same-channel cooldown is enforced across opposite directions (L then R).
  // O-piece on L29 (gravity=1):
  // - (row 2, col 5) blocks staying at x=3 past y=0, forcing L to x=2 on frame 0.
  // - (row 5, col 3) locks x=2 at y=2 on frame 3 unless it shifts R back to x=3 on frame 3.
  // - L on frame 0 blocks L/R on frames 1..cd, so cd=2 allows R on frame 3 while cd=3 forbids it.
  memset(board, 0, sizeof(board));
  setBoardCell(board, 2, 5);
  setBoardCell(board, 5, 3);

  std::vector<BfsMovePossibility> cd2Moves;
  bfsMoveSearch(board, &PIECE_O, 29, 2, 2, true, cd2Moves);
  CHECK(hasMove(cd2Moves, 0, 3, 17));

  std::vector<BfsMovePossibility> cd3Moves;
  bfsMoveSearch(board, &PIECE_O, 29, 3, 3, true, cd3Moves);
  CHECK_FALSE(hasMove(cd3Moves, 0, 3, 17));
}

TEST_CASE("BFS move search: exact match against naive collision()-based BFS oracle") {
  using namespace bfs_test_helpers;
  std::mt19937 rng(424242);

  const int levels[] = {18, 19, 29};
  const std::pair<int, int> cds[] = {{0, 0}, {0, 3}, {3, 0}, {1, 1},
                                     {2, 2}, {5, 5}, {4, 1}, {1, 4}};

  for (int b = 0; b < 4; b++) {
    unsigned int board[20] = {};
    if (b > 0) {
      makeRandomBoard(rng, 5 + b * 3, board);
    }
    for (int level : levels) {
      for (const auto &cd : cds) {
        for (int pIdx = 0; pIdx < 7; pIdx++) {
          const Piece *piece = &PIECE_LIST[pIdx];
          std::vector<BfsMovePossibility> bfsMoves;
          bfsMoveSearch(board, piece, level, cd.first, cd.second, false, bfsMoves);
          auto actual = toKeySet(bfsMoves);
          auto expected = naiveBfsOracle(board, piece, level, cd.first, cd.second);
          INFO("board="
               << b
               << " level="
               << level
               << " cd="
               << cd.first
               << "/"
               << cd.second
               << " piece="
               << piece->id);
          REQUIRE(actual == expected);
        }
      }
    }
  }
}

TEST_CASE("BFS move search: mid-air context, heap fallback, invalid inputs, and JSON validation") {
  using namespace bfs_test_helpers;

  // 1. Immediate spawn collision returns 0 moves and "{}"
  unsigned int fullTop[20] = {};
  fullTop[0] = FULL_ROW;
  std::vector<BfsMovePossibility> res = {{1, 2, 0, "stale"}};
  CHECK(bfsMoveSearch(fullTop, &PIECE_T, 18, 5, 5, false, res) == 0);
  CHECK(res.empty()); // clears non-empty output vector
  CHECK(bfsMoveSearch(fullTop, &PIECE_T, 18, 5, 5, true, res) == 0);
  std::string fullTopStr(200, '0');
  for (int c = 0; c < 10; c++) {
    fullTopStr[c] = '1';
  }
  CHECK(bfsMoveSearchJson(fullTopStr, 18, IDX_T, 5, 5, false) == "{}");

  // 2. Heap-buffer fallback (stateCount = 19 * 19 = 361 > BFS_STACK_STATE_CAP=256)
  //    and boundary MAX_BFS_COOLDOWN == 60
  unsigned int emptyBoard[20] = {};
  std::vector<BfsMovePossibility> slowNoSeq, slowWithSeq;
  int nSlow1 = bfsMoveSearch(emptyBoard, &PIECE_T, 18, 18, 18, false, slowNoSeq);
  int nSlow2 = bfsMoveSearch(emptyBoard, &PIECE_T, 18, 18, 18, true, slowWithSeq);
  REQUIRE(nSlow1 > 0);
  REQUIRE(nSlow1 == nSlow2);
  CHECK(toKeySet(slowNoSeq) == toKeySet(slowWithSeq));
  for (const auto &m : slowWithSeq) {
    int simRot = -1, simX = -1, simY = -1;
    std::string err;
    REQUIRE(verifySequenceForward(emptyBoard, &PIECE_T, 18, 18, 18, m.inputSequence,
                                  BfsMoveSearchContext(), simRot, simX, simY, err));
    CHECK(simRot == m.rotationIndex);
    CHECK(simX == m.x);
    CHECK(simY == m.y);
  }
  std::vector<BfsMovePossibility> maxCdMoves;
  CHECK(
      bfsMoveSearch(emptyBoard, &PIECE_T, 18, MAX_BFS_COOLDOWN, MAX_BFS_COOLDOWN, false, maxCdMoves)
      > 0);

  // 3. Mid-air context parity against oracle + O-piece with non-zero initialRotCooldown
  BfsMoveSearchContext ctx;
  ctx.existingXOffset = -1;
  ctx.existingYOffset = 10;
  ctx.existingRotation = 1;
  ctx.framesAlreadyElapsed = 21;
  ctx.initialDpadCooldown = 4;
  ctx.initialRotCooldown = 2;
  std::vector<BfsMovePossibility> midMoves;
  int nMid = bfsMoveSearch(emptyBoard, &PIECE_L, 19, 5, 3, true, midMoves, ctx);
  REQUIRE(nMid > 0);
  CHECK(toKeySet(midMoves) == naiveBfsOracle(emptyBoard, &PIECE_L, 19, 5, 3, ctx));
  for (const auto &m : midMoves) {
    int simRot = -1, simX = -1, simY = -1;
    std::string err;
    REQUIRE(verifySequenceForward(emptyBoard, &PIECE_L, 19, 5, 3, m.inputSequence, ctx, simRot,
                                  simX, simY, err));
    CHECK(simRot == m.rotationIndex);
    CHECK(simX == m.x);
    CHECK(simY == m.y);
  }

  BfsMoveSearchContext oCtx;
  oCtx.existingYOffset = 8;
  oCtx.framesAlreadyElapsed = 16;
  oCtx.initialDpadCooldown = 2;
  oCtx.initialRotCooldown = 3; // valid (<= rotCooldown=5), ignored for 1-orientation O piece
  std::vector<BfsMovePossibility> oMidMoves;
  REQUIRE(bfsMoveSearch(emptyBoard, &PIECE_O, 19, 5, 5, true, oMidMoves, oCtx) > 0);
  CHECK(toKeySet(oMidMoves) == naiveBfsOracle(emptyBoard, &PIECE_O, 19, 5, 5, oCtx));

  // 4. Direct C++ invalid-input & invalid-context rejection (returns 0 and clears results)
  CHECK(bfsMoveSearch(emptyBoard, nullptr, 18, 5, 5, false, res) == 0);
  CHECK(bfsMoveSearch(emptyBoard, &PIECE_T, -1, 5, 5, false, res) == 0);
  CHECK(bfsMoveSearch(emptyBoard, &PIECE_T, 18, -1, 5, false, res) == 0);
  CHECK(bfsMoveSearch(emptyBoard, &PIECE_T, 18, 5, MAX_BFS_COOLDOWN + 1, false, res) == 0);
  BfsMoveSearchContext badCtx;
  badCtx.initialDpadCooldown = 6; // > dpadCooldown=5
  CHECK(bfsMoveSearch(emptyBoard, &PIECE_T, 18, 5, 5, false, res, badCtx) == 0);
  badCtx = {};
  badCtx.initialRotCooldown = 6; // > rotCooldown=5 (must fail even for O piece)
  CHECK(bfsMoveSearch(emptyBoard, &PIECE_O, 18, 5, 5, false, res, badCtx) == 0);
  badCtx = {};
  badCtx.existingRotation = 2; // invalid for 2-orientation I piece
  CHECK(bfsMoveSearch(emptyBoard, &PIECE_I, 18, 5, 5, false, res, badCtx) == 0);
  badCtx = {};
  badCtx.framesAlreadyElapsed = -1;
  CHECK(bfsMoveSearch(emptyBoard, &PIECE_T, 18, 5, 5, false, res, badCtx) == 0);

  // 5. JSON formatting & strict input validation
  const std::string emptyStr = makeEmptyBoard();
  const std::string jsonNoSeq = bfsMoveSearchJson(emptyStr, 18, IDX_O, 5, 5, false);
  CHECK(jsonNoSeq.find("\"0|3|17\":null") != std::string::npos);
  const std::string jsonWithSeq = bfsMoveSearchJson(emptyStr, 18, IDX_O, 5, 5, true);
  CHECK(jsonWithSeq.find("\"0|3|17\":\"") != std::string::npos);

  CHECK(bfsMoveSearchJson("0101", 18, IDX_I, 5, 5, false).rfind("Error:", 0) == 0);
  std::string badCharBoard = emptyStr;
  badCharBoard[50] = '2';
  CHECK(bfsMoveSearchJson(badCharBoard, 18, IDX_I, 5, 5, false).rfind("Error:", 0) == 0);
  CHECK(bfsMoveSearchJson(emptyStr, -1, IDX_I, 5, 5, false).rfind("Error:", 0) == 0);
  CHECK(bfsMoveSearchJson(emptyStr, 18, 7, 5, 5, false).rfind("Error:", 0) == 0);
  CHECK(bfsMoveSearchJson(emptyStr, 18, IDX_I, -1, 5, false).rfind("Error:", 0) == 0);
  CHECK(bfsMoveSearchJson(emptyStr, 18, IDX_I, 5, MAX_BFS_COOLDOWN + 1, false).rfind("Error:", 0)
        == 0);
}

#endif // BFS_MOVE_SEARCH_TESTS
