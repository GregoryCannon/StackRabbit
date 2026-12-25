#ifndef LEAF_VALUE_HPP
#define LEAF_VALUE_HPP

#include "config.hpp"
#include "types.hpp"
#include <cstdint>

static const int LEAF_ROWS = 20;
static const int LEAF_COLS = 10;
static const int LEAF_SPARSE_DIM = 200;
static const int LEAF_DENSE_DIM = 140;
static const int LEAF_IN_DIM = LEAF_SPARSE_DIM + LEAF_DENSE_DIM; // 340
static const int LEAF_H1 = 256;
static const int LEAF_H2 = 64;

/**
 * Physics-relative accessibility ceilings derived purely from PieceRangeContext so identical
 * speed/level ceiling pairs (e.g., 10 Hz L19 and 20 Hz L29) map to the exact same inputs.
 */
struct LeafPhysicsContext {
  int maxLeft5[7];  // cols 0..6
  int maxRight4[5]; // cols 5..9
  int maxLeftL[5];  // cols 0..4
  int max5TapHeight;
  int max4TapHeight;
};

/** Calibrated dual-head output from the embedded leaf-value MLP. */
struct LeafEvalSA {
  float survival;  // Survival probability S in [0, 1]
  float advantage; // Expected advantage A in Tetrises (Teq)
};

/** Returns true when the embedded leaf-value MLP and expectimax search govern this request.
 * LINEOUT and SHOULD_PLAY_PERFECT remain isolated on the legacy fastEval/playout paths.
 */
inline bool useLeafValueMode(AiMode aiMode) { return !SHOULD_PLAY_PERFECT && aiMode != LINEOUT; }

inline bool useLeafValueMode(const EvalContext *evalContext) {
  return evalContext != nullptr && useLeafValueMode(evalContext->aiMode);
}

/** Builds a LeafPhysicsContext directly from a production PieceRangeContext. */
LeafPhysicsContext makeLeafPhysicsContext(const PieceRangeContext &prc);

/** Extracts the 200 sparse binary cells and 140 dense physics/dig features from a board.
 * @returns the number of active cells written to `activeCells`.
 */
int extractLeafFeaturesSparse(const unsigned int board[LEAF_ROWS], const LeafPhysicsContext &ctx,
                              uint16_t activeCells[LEAF_SPARSE_DIM], float dense[LEAF_DENSE_DIM]);

/** Evaluates calibrated (survivalChance, advantageTeq) on `board` under `ctx`.
 * @param prevPiece - previous piece index in 0..6, or -1 for the piece-agnostic base head.
 */
LeafEvalSA evalLeafValueSA(const unsigned int board[LEAF_ROWS], const LeafPhysicsContext &ctx,
                           int prevPiece);

/** Convenience overload taking a PieceRangeContext directly. */
LeafEvalSA evalLeafValueSA(const unsigned int board[LEAF_ROWS], const PieceRangeContext &prc,
                           int prevPiece);

#endif // LEAF_VALUE_HPP
