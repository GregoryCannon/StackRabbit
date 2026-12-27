#ifndef BFS_MOVE_SEARCH
#define BFS_MOVE_SEARCH

#include "types.hpp"
#include <string>
#include <vector>

/**
 * Maximum cooldown (in frames) accepted by bfsMoveSearch.
 * Cooldown c means after pressing an input on frame t, the next legal input on
 * that channel is frame t + c + 1 (period = c + 1; e.g., 30 Hz = 1, 20 Hz = 2,
 * 15 Hz = 3, 12 Hz = 4, 10 Hz = 5, 60 Hz = 0).
 */
constexpr int MAX_BFS_COOLDOWN = 60;

/**
 * Optional starting state for bfsMoveSearch. Default-constructed values match
 * standard piece spawn (INITIAL_X, piece->initialY, rotation 0, frame 0, both
 * cooldowns ready).
 *
 * Field invariants (out-of-range values cause bfsMoveSearch to return 0):
 *   - INITIAL_X + existingXOffset in [-2, 7]
 *   - piece->initialY + existingYOffset in [-2, 18]
 *   - existingRotation in [0, numOrientations - 1]
 *   - framesAlreadyElapsed >= 0 (sets the gravity drop phase)
 *   - initialDpadCooldown in [0, dpadCooldown]
 *   - initialRotCooldown in [0, rotCooldown]
 */
struct BfsMoveSearchContext {
  int existingXOffset = 0;
  int existingYOffset = 0;
  int existingRotation = 0;
  int framesAlreadyElapsed = 0;
  int initialDpadCooldown = 0;
  int initialRotCooldown = 0;
};

/** One reachable lock placement returned by bfsMoveSearch. */
struct BfsMovePossibility {
  int x;
  int y;
  int rotationIndex;
  // Per-frame input sequence ('.', 'L', 'R', 'A', 'B', 'E', 'F', 'I', 'G')
  // ending on the lock frame. Empty unless returnInputSequences == true.
  std::string inputSequence;
};

/**
 * Bit-parallel BFS move search with independent D-pad (L/R) and rotation (A/B)
 * cooldowns. Explores every reachable lock placement (including pole vaults,
 * multi-tucks, spins, and spin-tuck chains) under exact NES Shift -> Rotate ->
 * Gravity frame ordering. Simultaneous D-pad + rotation inputs on the same
 * frame are allowed when both cooldowns are 0.
 *
 * Output order in `results` is unspecified (deduplicated by (rot, x, y)).
 * Returns 0 (with `results` cleared) if the starting state collides immediately
 * or if any argument / context field is invalid (e.g., level < 0, nullptr
 * piece, cooldown outside [0, MAX_BFS_COOLDOWN], or out-of-range ctx).
 *
 * @param board - 20-row bitboard (low 10 bits per row; auxiliary bits ignored)
 * @param piece - piece to search
 * @param level - NES level controlling gravity (>= 0; <= 18: 3f, 19-28: 2f, 29+: 1f)
 * @param dpadCooldown - frames after L/R during which no L/R input is allowed
 * @param rotCooldown - frames after A/B during which no A/B input is allowed
 * @param returnInputSequences - when true, populates inputSequence on each result;
 *   when false, skips history storage and backtracking completely.
 * @param results - output vector (cleared before populating)
 * @param ctx - optional mid-air starting state (default = standard spawn)
 * @return number of reachable lock placements found
 */
int bfsMoveSearch(const unsigned int board[20], const Piece *piece, int level, int dpadCooldown,
                  int rotCooldown, bool returnInputSequences,
                  OUT std::vector<BfsMovePossibility> &results,
                  const BfsMoveSearchContext &ctx = BfsMoveSearchContext());

inline int bfsMoveSearch(const GameState &gameState, const Piece *piece, int dpadCooldown,
                         int rotCooldown, bool returnInputSequences,
                         OUT std::vector<BfsMovePossibility> &results,
                         const BfsMoveSearchContext &ctx = BfsMoveSearchContext()) {
  return bfsMoveSearch(gameState.board, piece, gameState.level, dpadCooldown, rotCooldown,
                       returnInputSequences, results, ctx);
}

/**
 * Validated JSON wrapper around bfsMoveSearch for WASM and external callers.
 * Returns a JSON object keyed by "rot|x|y", where each value is the input
 * sequence string when returnInputSequences is true, or null when false.
 * Returns a plaintext "Error: ..." string on invalid inputs.
 */
std::string bfsMoveSearchJson(const std::string &boardStr, int level, int pieceIndex,
                              int dpadCooldown, int rotCooldown, bool returnInputSequences);

#endif // BFS_MOVE_SEARCH
