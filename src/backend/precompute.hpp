#ifndef PRECOMPUTE_HPP
#define PRECOMPUTE_HPP

#include "full_move_search.hpp"
#include "leaf_value.hpp"
#include "types.hpp"

#include <string>
#include <unordered_map>
#include <vector>

/**
 * The synchronous precompute pipeline (see precompute.cpp for the full
 * description). It splits into two halves so each can run on its own:
 *
 *   - preparePrecomputeState runs the searches (steps 1-4) and returns the
 *     mid-pipeline state: the phantom placements with their adjustment
 *     searches, the per-next-piece lock value maps, and the two request
 *     fields (DAS mode, reaction time) the collapse needs.
 *   - collapseAndFormatPrecompute reduces that state to the response string
 *     (steps 5-6). It is a pure function of the state plus the board, piece,
 *     level, lines and push-down flag, so it can also be driven with a
 *     hand-built state: synthetic phantom sets and lock value maps.
 */
struct PrecomputeState;

/** One placement outcome shaped for the collapse and the formatters. */
struct PrecomputePossibility {
  int relRot; // placement relative to the search's entry state
  int relX;
  int relY;
  int rot; // absolute lock coordinates: the lock value map keys
  int x;
  int y;
  std::string inputSequence;
  char tuckInput; // '.' for basic placements
  int dasChargeAfter;
  int numLinesCleared;
};

/** One candidate initial placement and its adjustment search. */
struct PrecomputePhantom {
  std::string inputSequence; // pre-reaction input prefix (up to the reaction-time slice)
  bool hasInitialPlacement = false;
  PrecomputePossibility initial{};
  bool hasAdjustmentState = false;
  FullMoveSearchContext adjustmentCtx;
  int adjustmentDasCharge = 0;
  std::vector<PrecomputePossibility> possibleAdjustments;
};

typedef std::unordered_map<std::string, double> PrecomputeValueMap;
typedef std::unordered_map<std::string, LeafEvalSA> PrecomputeSAMap;

/** The searches' output: what the collapse and formatters consume. */
struct PrecomputeState {
  std::vector<PrecomputePhantom> phantoms;
  bool useDAS = false; // false = tap mode (incoming dasCharge == -1)
  int reactionTime = 0;
  bool usedNoNextBoxPath = false;   // true when every initial placement locked before reactionTime
  bool useTeqUnits = false;         // true when lockValues/penalties are in calibrated Teq units
  bool hasLeafSA = false;           // true when lockSA / DAS SA penalty maps are populated
  PrecomputeValueMap lockValues[7]; // one map per next piece (shared 1-ply map in NNB mode)
  PrecomputeValueMap partialPenalties[7]; // DAS mode only
  PrecomputeValueMap minPenalties[7];     // DAS mode only
  PrecomputeSAMap lockSA[7];              // Teq mode only: raw (S, A) per lock key
  PrecomputeSAMap partialPenaltySA[7];    // Teq + DAS mode only: (dS, dA) for partial charge
  PrecomputeSAMap minPenaltySA[7];        // Teq + DAS mode only: (dS, dA) for min charge
};

/**
 * Steps 1-4 of the pipeline: the current piece's full move search with the
 * player's real timeline, DAS charge and reaction time; the phantom placements;
 * one adjustment search per phantom that captured a mid-air state; and finally
 * the lock value lookups (seven concurrent 2-ply lookups when at least one
 * phantom can adjust, or one 1-ply next-box-independent lookup plus seven
 * concurrent shallow DAS penalty maps in DAS mode when every initial placement
 * locks before reaction time). Running the phantom and adjustment searches
 * before the timed lock lookups lets timed requests measure their exact
 * duration against the deadline before sizing playouts. A current piece with
 * no legal placement yields a state with no phantoms (the adjustment and
 * lookup steps are skipped entirely).
 */
PrecomputeState preparePrecomputeState(GameState gameState, const Piece *curPiece,
                                       char const *inputFrameTimeline, int dasCharge,
                                       int reactionTime, int pruningBreadth, int playoutCount,
                                       int playoutLength, const EvalContext *evalContext,
                                       const PieceRangeContext pieceRangeContextLookup[4],
                                       const SearchBudget *budget = nullptr);

/**
 * Steps 5-6: the collapse and the response formatting. Per phantom, the best
 * value per next piece weighted by the NES piece-transition probabilities and
 * averaged over the seven pieces; the phantom with the highest average wins
 * (ties keep the first). pushDown enables the push-down input rewrite on the
 * per-piece lines when the level after the placement is 18.
 */
std::string collapseAndFormatPrecompute(const PrecomputeState &state, const unsigned int board[20],
                                        const Piece *piece, int level, int lines, bool pushDown);

/** Per-next-piece breakdown for one phantom inside collapseAndFormatPrecompute. */
struct PrecomputePieceBreakdown {
  bool valid = false;
  bool isContinue = false;
  std::string key; // "rot|x|y"
  int rot = 0;
  int x = 0;
  int y = 0;
  int relRot = 0; // relative to spawn (INITIAL_X, piece->initialY)
  int relX = 0;
  int relY = 0;
  double rawLockValue = 0.0;
  double dasPenalty = 0.0;
  const char *dasBucket = "tap"; // "full" | "partial" | "min" | "tap"
  double inputCost = 0.0;
  double totalValue = 0.0;
  bool hasLeafBreakdown = false;
  double survivalChance = 0.0; // Clamped [0, 1] survival probability after DAS penalty
  double advantageTeq = 0.0;   // Advantage in Teq after DAS penalty + inputCost
  int dasChargeAfter = -1;
  int linesCleared = 0;
  std::string inputSequence; // post-reaction adjustment sequence (full sequence when RT == 0,
                             // empty when the piece locked before reactionTime)
};

/** Full collapse diagnostic breakdown for one phantom. */
struct PrecomputePhantomBreakdown {
  int phantomIndex = 0;
  bool hasInitialPlacement = false;
  std::string defaultKey; // "rot|x|y", or "" when reactionTime == 0
  int rot = 0;
  int x = 0;
  int y = 0;
  int relRot = 0;
  int relX = 0;
  int relY = 0;
  int dasChargeAfter = -1;
  int linesCleared = 0;
  std::string inputPrefix;
  int numAdjustments = 0;
  std::vector<std::string> adjustmentKeys;
  double weightedAvg = 0.0;      // NES-weighted score WITH adjustments
  double noAdjWeightedAvg = 0.0; // NES-weighted score using initial placement only
  bool hasNoAdjAvg = false;
  bool hasLeafBreakdown = false;
  double survivalChance = 0.0; // NES-weighted survival probability WITH adjustments
  double advantageTeq = 0.0;   // NES-weighted advantage (Teq) WITH adjustments
  bool hasNoAdjLeafBreakdown = false;
  double noAdjSurvivalChance =
      0.0;                        // NES-weighted survival probability using initial placement only
  double noAdjAdvantageTeq = 0.0; // NES-weighted advantage (Teq) using initial placement only
  bool isWinner = false;
  PrecomputePieceBreakdown byPiece[7]; // indexed by PIECE_LIST (I,O,L,J,T,S,Z)
};

/**
 * Evaluates every phantom in `state` using the exact same collapse math and
 * tie-breaking as collapseAndFormatPrecompute, returning per-phantom and
 * per-next-piece breakdowns sorted by descending weightedAvg (winner first).
 */
std::vector<PrecomputePhantomBreakdown> analyzePrecomputeCollapse(const PrecomputeState &state,
                                                                  const Piece *piece);

/**
 * Serializes a prepared PrecomputeState into structured JSON with mid-air hover
 * coordinates, NaN filtering, hover-placement deduplication (keeping highest
 * weightedAvg), and per-next-piece adjustment breakdowns including input strings.
 */
std::string formatPrecomputeJson(const PrecomputeState &state, const Piece *piece);

/**
 * The full pipeline for one JSON precompute request: prepare the state from the
 * game state, then collapse and serialize it to JSON.
 */
std::string runPrecomputeJson(GameState gameState, const Piece *curPiece,
                              char const *inputFrameTimeline, int dasCharge, int reactionTime,
                              int pruningBreadth, int playoutCount, int playoutLength,
                              const EvalContext *evalContext,
                              const PieceRangeContext pieceRangeContextLookup[4],
                              const SearchBudget *budget = nullptr);

/**
 * The full pipeline for one request: prepare the state from the game state,
 * then collapse and format it. pushDown comes from SHOULD_PUSHDOWN.
 */
std::string runPrecompute(GameState gameState, const Piece *curPiece,
                          char const *inputFrameTimeline, int dasCharge, int reactionTime,
                          int pruningBreadth, int playoutCount, int playoutLength,
                          const EvalContext *evalContext,
                          const PieceRangeContext pieceRangeContextLookup[4],
                          const SearchBudget *budget = nullptr);

/**
 * The backup response for the live game server: the best-eval placement of the
 * current piece plus keep-playing-the-default markers for every next piece.
 * Served when the full precompute has not finished by poll time.
 * The response is "none" when the piece has no legal placement, otherwise
 * "Default:<placement>" plus one ":continue" line per next piece.
 */
std::string runPrecomputeBackup(GameState gameState, const Piece *curPiece,
                                char const *inputFrameTimeline, int dasCharge, int reactionTime,
                                const EvalContext *evalContext,
                                const PieceRangeContext pieceRangeContextLookup[4]);

#endif // PRECOMPUTE_HPP
