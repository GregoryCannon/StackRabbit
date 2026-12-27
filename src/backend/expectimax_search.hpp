#ifndef EXPECTIMAX_SEARCH_HPP
#define EXPECTIMAX_SEARCH_HPP

#include "leaf_value.hpp"
#include "types.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

/** Calibrated piecewise-linear equilibrium Teq/4L rate rho(max5TapHeight). */
float leafInterpRho(int max5TapHeight);

/** Production death price lambda(rootLevel, hasNextBox, aggressionLevel) in Teq. */
float computeProductionLambda(int rootLevel, bool hasNextBox, AggressionLevel aggressionLevel);

/** NES line-clear points for 1..4 lines at post-clear level. */
int nesPointsForLineClear(int linesCleared, int postLevel);

/** Root-anchored immediate clear reward in Teq (zero opportunity cost past line 230 when
 * lineoutAt29 is active).
 */
float clearRewardTeq(int linesCleared, int oldLines, int postLevel, int rootLevel, float rhoRoot,
                     bool lineoutAt29);

/** Combines independent survival probability S and advantage A into scalar value in Teq. */
inline float combineLeafSA(float survival, float advantage, float lambdaRoot) {
  const float v = lambdaRoot * survival + advantage;
  return v > 0.0f ? v : 0.0f;
}

/** NES Tetris 2-roll reroll piece transition probability P(next | prev). */
float nesPieceTransitionProb(int prevPieceIdx, int nextPieceIdx);

/** Maps level to pieceRangeContextLookup index (0 = double KS, 1..3 = gravity). */
int leafPrcIndexForLevel(int level);

/** Stack-local memoization cache entry for Stage-0 leafValue_1 evaluations. */
struct LeafEvalMemoEntry {
  uint16_t rows[LEAF_ROWS];
  int evalPIdx;
  int prevPiece;
  LeafEvalSA sa;
};

using LeafEvalMemoMap = std::unordered_map<uint64_t, LeafEvalMemoEntry>;

/** Evaluates (S, A) on `state` with LINEOUT isolation and post-230 terminal handling,
 * optionally consulting/populating a caller-owned stack-local memo table.
 * @param outCacheHit - optional output set to true if answered from `memo`.
 */
LeafEvalSA evalStateLeafSA(const GameState &state, int prevPiece, AiMode origAiMode,
                           bool lineoutAt29, const EvalContext *evalContext,
                           const PieceRangeContext *pieceRangeContextLookup,
                           LeafEvalMemoMap *memo = nullptr, bool *outCacheHit = nullptr);

/** Formatted concise explanation string for GET_TOP_MOVES when leafValue_1 is active. */
std::string formatLeafExplanation(float survivalChance, float advantageTeq, float immediateReward,
                                  float lambdaRoot);

/** Execution configuration for the pure leafValue_1 deduplicated expectimax search. */
struct ExpectimaxConfig {
  int depth = 2; // 0 = Stage-0 eval0, 1..4 = exp1..exp4
  int b1 = 12;
  int b2 = 4;
  int b3 = 2;
  int b4 = 2;
  bool parallel7T = false;
  bool hasDeadline = false;
  std::chrono::steady_clock::time_point deadline{};
  int timeBudgetMs = 0;
  const std::atomic<bool> *cancelFlag = nullptr;
};

/** Strictly parses the optional stageBreadths wire field ("" for defaults, or "b1x...xbd"
 * with exact length == expectimaxDepth, non-increasing, within per-stage bounds {64, 16, 8, 4}).
 */
bool parseStageBreadthsField(const std::string &arg, int expectimaxDepth,
                             int outBreadths[MAX_EXPECTIMAX_DEPTH], int &outCount,
                             std::string &errorOut);

/** Strictly parses the optional timeBudgetMs wire field ("" for fixed depth, or a positive
 * integer in 1..MAX_TIME_BUDGET_MS; disallowed when expectimaxDepth == 0).
 */
bool parseTimeBudgetField(const std::string &arg, int expectimaxDepth, bool &outHasTimeBudget,
                          int &outTimeBudgetMs, std::string &errorOut);

/** Maps wire/budget parameters to an ExpectimaxConfig.
 * @param expectimaxDepth - target/max expectimax depth in 0..4.
 * @param parallel7T - true when the caller can parallelize the 7 ply-1 branches across 7 threads
 *   (e.g., 1-ply NNB precompute on native builds).
 */
ExpectimaxConfig buildExpectimaxConfig(const SearchBudget &budget, int expectimaxDepth,
                                       bool parallel7T);

/** Per-possibility output from evaluatePossibilitiesExpectimax (index-aligned with inputs). */
struct ExpectimaxEvalResult {
  float totalScore = 0.0f;
  float shallowScore = 0.0f;
  float survivalChance = 0.0f;
  float advantageTeq = 0.0f;
  float immediateReward = 0.0f;
  float lambdaRoot = 0.0f;
  int evaluatedStage = 0; // Deepest expectimax stage (0..4) evaluated for this candidate
};

/**
 * Evaluates a set of root possibilities using pure leafValue_1 deduplicated exact expectimax
 * (Stages 0..4), propagating calibrated (totalScore, survivalChance, advantageTeq) back to
 * every input possibility (including commuting pairs that share an identical resulting state).
 *
 * @param forcedEvalIndices - optional list of possibility indices (e.g. player move in RATE_MOVE
 *   or GET_TOP_MOVES) guaranteed to be evaluated through the deepest completed stage alongside
 *   the top candidates.
 * @param externalStage0Memo - optional caller-owned Stage-0 memo table (e.g., reused from DAS
 *   penalty bucket evaluation) to avoid recomputing leafValue_1 on already-evaluated boards.
 */
std::vector<ExpectimaxEvalResult> evaluatePossibilitiesExpectimax(
    const GameState &rootState, const std::vector<Possibility> &possibilities,
    const Piece *lastSeenPiece, bool hasNextBox, const EvalContext *evalContext,
    const PieceRangeContext pieceRangeContextLookup[4], const ExpectimaxConfig &cfg,
    const std::vector<int> *forcedEvalIndices = nullptr,
    LeafEvalMemoMap *externalStage0Memo = nullptr);

/**
 * Runs 7 deterministic greedy leafValue_1 sample traces (using the first 7 canonical piece
 * sequences) for GET_TOP_MOVES UI preview slots (playout1 = best .. playout7 = worst).
 * Optionally respects cfg's deadline and cancelFlag to avoid overrunning timed requests.
 */
void buildLeafPreviewPlayouts(const GameState &resultingState, float immediateReward,
                              float shallowScore, int lastSeenPieceIdx, int rootLevel,
                              int previewLength, const EvalContext *evalContext,
                              const PieceRangeContext pieceRangeContextLookup[4], bool hasNextBox,
                              OUT PlayoutData outPlayouts[7],
                              const ExpectimaxConfig *cfg = nullptr);

#endif // EXPECTIMAX_SEARCH_HPP
