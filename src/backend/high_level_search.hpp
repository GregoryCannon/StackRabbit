#ifndef HIGH_LEVEL_SEARCH
#define HIGH_LEVEL_SEARCH

#include "expectimax_search.hpp"
#include "types.hpp"
#include <unordered_map>
#include <vector>

LockLocation playOneMove(GameState gameState, const Piece *firstPiece, const Piece *secondPiece,
                         int numCandidatesToPlayout, int playoutCount, int playoutLength,
                         const EvalContext *evalContext,
                         const PieceRangeContext pieceRangeContextLookup[4],
                         const SearchBudget *budget = nullptr);

std::string rateMove(GameState gameState, const Piece *firstPiece, const Piece *secondPiece,
                     unsigned int playerBoardAfter[20], int numCandidatesToPlayout,
                     int playoutCount, int playoutLength, const EvalContext *evalContext,
                     const PieceRangeContext pieceRangeContextLookup[4],
                     const SearchBudget *budget = nullptr);

std::string getTopMoveList(GameState gameState, const Piece *firstPiece, const Piece *secondPiece,
                           int maxMovesToReturn, int playoutCount, int playoutLength,
                           const EvalContext *evalContext,
                           const PieceRangeContext pieceRangeContextLookup[4],
                           bool generateExplanation = true,
                           unsigned int *playerBoardAfter = nullptr, int searchBreadth = -999,
                           const SearchBudget *budget = nullptr);

std::string getLockValueLookupEncoded(GameState gameState, const Piece *firstPiece,
                                      const Piece *secondPiece, int pruningBreadth,
                                      int playoutCount, int playoutLength,
                                      const EvalContext *evalContext,
                                      const PieceRangeContext pieceRangeContextLookup[4],
                                      const SearchBudget *budget = nullptr);

/**
 * The partial-charge and min-charge DAS penalty maps (relative to full charge,
 * clamped at zero) for one next piece, plus optional (dS, dA) decompositions
 * when leafValue_1 is active.
 */
struct DasPenaltyMaps {
  std::unordered_map<std::string, float> partialPenalty;
  std::unordered_map<std::string, float> minPenalty;
  std::unordered_map<std::string, LeafEvalSA> partialPenaltySA;
  std::unordered_map<std::string, LeafEvalSA> minPenaltySA;
};

/**
 * The three value maps behind a DAS lock value lookup: the partial-charge and
 * min-charge penalty maps (relative to full charge, clamped at zero) and the
 * deep lock value map, plus optional (S, A) decompositions when leafValue_1 is
 * active. Returned directly so in-process consumers can use the maps without
 * re-parsing generated JSON.
 */
struct DasLockValueMaps {
  std::unordered_map<std::string, float> partialPenalty;
  std::unordered_map<std::string, float> minPenalty;
  std::unordered_map<std::string, float> lockValue;
  std::unordered_map<std::string, LeafEvalSA> partialPenaltySA;
  std::unordered_map<std::string, LeafEvalSA> minPenaltySA;
  std::unordered_map<std::string, LeafEvalSA> lockSA;
};

/** Precomputed first-piece placement and post-placement state shared across next-piece lookups. */
struct FirstMoveBranch {
  LockPlacement firstPlacement;
  int dasChargeAfter; // DAS mode only: leftover charge after first placement (-1 in tap mode)
  GameState afterFirstMove;
  float firstMoveEval;
  float firstMoveReward;
  float firstMoveTiebreak;
};

struct FirstMoveSearchResult {
  bool useDas = false;
  bool useLegacyFastEval = false;
  const Piece *firstPiece = nullptr;
  GameState rootState = {};
  std::vector<FirstMoveBranch> branches;
};

FirstMoveSearchResult
buildFirstMoveBranches(const GameState &gameState, const Piece *firstPiece, int firstPieceDasCharge,
                       char const *dasInputFrameTimeline, const EvalContext *evalContext,
                       const PieceRangeContext *pieceRangeContextLookup = nullptr,
                       bool hasNextBox = true, bool forceLegacyFastEval = false);

DasPenaltyMaps
getDasPenaltyMapsWithFirstMoves(const FirstMoveSearchResult &firstMoves, const Piece *secondPiece,
                                char const *dasInputFrameTimeline, const EvalContext *evalContext,
                                const std::atomic<bool> *cancelFlag = nullptr,
                                OUT std::vector<Possibility> *outFullChargePossibilities = nullptr,
                                const PieceRangeContext *pieceRangeContextLookup = nullptr,
                                OUT LeafEvalMemoMap *outLeafMemo = nullptr);

std::unordered_map<std::string, float> getLockValueLookupNoNextBoxWithFirstMoves(
    const FirstMoveSearchResult &firstMoves, int pruningBreadth, int playoutCount,
    int playoutLength, const EvalContext *evalContext,
    const PieceRangeContext pieceRangeContextLookup[4], const SearchBudget *budget = nullptr,
    OUT std::unordered_map<std::string, LeafEvalSA> *outLockSA = nullptr);

DasLockValueMaps getLockValueLookupDasMapsWithFirstMoves(
    const FirstMoveSearchResult &firstMoves, const Piece *secondPiece, int pruningBreadth,
    int playoutCount, int playoutLength, char const *dasInputFrameTimeline,
    const EvalContext *evalContext, const PieceRangeContext pieceRangeContextLookup[4],
    const SearchBudget *budget = nullptr);

DasLockValueMaps getLockValueLookupDasMaps(
    GameState gameState, const Piece *firstPiece, const Piece *secondPiece, int pruningBreadth,
    int playoutCount, int playoutLength, int firstPieceDasCharge, char const *dasInputFrameTimeline,
    const EvalContext *evalContext, const PieceRangeContext pieceRangeContextLookup[4],
    const SearchBudget *budget = nullptr);

std::string getLockValueLookupDas(GameState gameState, const Piece *firstPiece,
                                  const Piece *secondPiece, int pruningBreadth, int playoutCount,
                                  int playoutLength, int firstPieceDasCharge,
                                  char const *dasInputFrameTimeline, const EvalContext *evalContext,
                                  const PieceRangeContext pieceRangeContextLookup[4],
                                  const SearchBudget *budget = nullptr);

unordered_map<string, float> getLockValueLookupMappedWithFirstMoves(
    const FirstMoveSearchResult &firstMoves, const Piece *secondPiece, int pruningBreadth,
    int playoutCount, int playoutLength, const EvalContext *evalContext,
    const PieceRangeContext pieceRangeContextLookup[4], const SearchBudget *budget = nullptr,
    OUT std::unordered_map<std::string, LeafEvalSA> *outLockSA = nullptr);

unordered_map<string, float> getLockValueLookupMapped(
    GameState gameState, const Piece *firstPiece, const Piece *secondPiece, int pruningBreadth,
    int playoutCount, int playoutLength, const EvalContext *evalContext,
    const PieceRangeContext pieceRangeContextLookup[4], const SearchBudget *budget = nullptr);

std::vector<const Possibility *>
sortPossibilitiesDesc(const std::vector<Possibility> &possibilities);

int searchDepth1(GameState gameState, const Piece *firstPiece, const EvalContext *evalContext,
                 OUT std::vector<Possibility> &possibilities, bool generateExplanation = false,
                 const PieceRangeContext *pieceRangeContextLookup = nullptr,
                 bool hasNextBox = false);

int searchDepth2FromFirstMoves(const FirstMoveSearchResult &firstMoves, const Piece *secondPiece,
                               int secondPieceDasCharge, char const *dasInputFrameTimeline,
                               const EvalContext *evalContext,
                               OUT std::vector<Possibility> &possibilities,
                               bool generateExplanation = false,
                               OUT std::vector<int> *dasChargesForThirdPiece = nullptr,
                               const std::atomic<bool> *cancelFlag = nullptr,
                               const PieceRangeContext *pieceRangeContextLookup = nullptr,
                               LeafEvalMemoMap *leafMemo = nullptr, bool computeShallowEval = true);

int searchDepth2(GameState gameState, const Piece *firstPiece, const Piece *secondPiece,
                 int firstPieceDasCharge, int secondPieceDasCharge,
                 char const *dasInputFrameTimeline, const EvalContext *evalContext,
                 OUT std::vector<Possibility> &possibilities, bool generateExplanation = false,
                 const PieceRangeContext *pieceRangeContextLookup = nullptr,
                 bool computeShallowEval = true, LeafEvalMemoMap *leafMemo = nullptr);

#endif
