#include "high_level_search.hpp"
#include "expectimax_search.hpp"
#include "formatting.hpp"
#include "full_move_search.hpp"
#include "leaf_value.hpp"
#include "tournament_search.hpp"
#include <algorithm>
#include <list>
#include <string>
#include <unordered_map>
#include <unordered_set>
using namespace std;

#define MAP_OFFSET 5000 // An offset to make any placement better than the default 0 in the map

/** Returns pointers to possibilities sorted descending by eval score, preserving tie order. */
std::vector<const Possibility *>
sortPossibilitiesDesc(const std::vector<Possibility> &possibilities) {
  std::vector<const Possibility *> sorted;
  sorted.reserve(possibilities.size());
  for (Possibility const &p : possibilities) {
    sorted.push_back(&p);
  }
  std::stable_sort(sorted.begin(), sorted.end(), [](const Possibility *a, const Possibility *b) {
    return a->evalScoreInclReward > b->evalScoreInclReward;
  });
  return sorted;
}

/** Searches 1-ply from a starting state, and performs an eval on each resulting state.
 * @returns the number of possibilities found
 * @param generateExplanation - when true, captures a per-move evalExplanation string
 *   (only used by GET_TOP_MOVES / GET_TOP_MOVES_HYBRID paths).
 */
int searchDepth1(GameState gameState, const Piece *firstPiece, const EvalContext *evalContext,
                 OUT std::vector<Possibility> &possibilities, bool generateExplanation,
                 const PieceRangeContext *pieceRangeContextLookup, bool hasNextBox) {
  vector<LockPlacement> firstLockPlacements;
  fastMoveSearch(gameState, firstPiece, evalContext->pieceRangeContext.inputFrameTimeline,
                 firstLockPlacements);
  possibilities.reserve(possibilities.size() + firstLockPlacements.size());

  const bool leafMode = useLeafValueMode(evalContext);
  const float rhoRoot =
      leafMode ? leafInterpRho(evalContext->pieceRangeContext.max5TapHeight) : 0.0f;
  const float lamRoot =
      leafMode ? computeProductionLambda(gameState.level, hasNextBox, evalContext->aggressionLevel)
               : 0.0f;

  for (auto it = begin(firstLockPlacements); it != end(firstLockPlacements); ++it) {
    LockPlacement firstPlacement = *it;

    GameState resultingState = advanceGameState(gameState, firstPlacement, evalContext);

    float reward = 0.0f;
    float evalScoreInclReward = 0.0f;
    float survivalChance = 0.0f;
    float advantageTeq = 0.0f;
    std::string explanation;
    if (leafMode) {
      const int lc = resultingState.lines - gameState.lines;
      reward = clearRewardTeq(lc, gameState.lines, resultingState.level, gameState.level, rhoRoot,
                              evalContext->lineoutAt29);
      const LeafEvalSA sa =
          evalStateLeafSA(resultingState, firstPiece->index, evalContext->aiMode,
                          evalContext->lineoutAt29, evalContext, pieceRangeContextLookup);
      survivalChance = sa.survival;
      advantageTeq = reward + sa.advantage;
      evalScoreInclReward = reward + combineLeafSA(sa.survival, sa.advantage, lamRoot);
      if (generateExplanation) {
        explanation = formatLeafExplanation(sa.survival, reward + sa.advantage, reward, lamRoot);
      }
    } else {
      reward = getLineClearFactor(resultingState.lines - gameState.lines, evalContext->weights,
                                  evalContext->shouldRewardLineClears, gameState.lines,
                                  evalContext->lineoutAt29);
      std::string *explanationPtr = generateExplanation ? &explanation : nullptr;
      evalScoreInclReward =
          fastEval(gameState, resultingState, firstPlacement, evalContext, explanationPtr);
    }

    Possibility newPossibility = {
        {firstPlacement.x, firstPlacement.y, firstPlacement.rotationIndex},
        NULL_LOCK_LOCATION,
        resultingState,
        evalScoreInclReward,
        reward,
        std::move(explanation),
        /* tiebreakBias= */ 0.0f,
        survivalChance,
        advantageTeq};
    possibilities.push_back(std::move(newPossibility));
  }
  return (int)possibilities.size();
}

/** Precomputes first-piece placements, post-placement game states, 1-ply eval scores, line-clear
 * rewards, and duplicate-piece intermediate tiebreaks. */
FirstMoveSearchResult buildFirstMoveBranches(const GameState &gameState, const Piece *firstPiece,
                                             int firstPieceDasCharge,
                                             char const *dasInputFrameTimeline,
                                             const EvalContext *evalContext,
                                             const PieceRangeContext *pieceRangeContextLookup,
                                             bool hasNextBox, bool forceLegacyFastEval) {
  FirstMoveSearchResult result;
  result.useDas = firstPieceDasCharge >= 0;
  result.useLegacyFastEval = forceLegacyFastEval;
  result.firstPiece = firstPiece;
  result.rootState = gameState;

  const bool leafMode = !forceLegacyFastEval && useLeafValueMode(evalContext);
  const float rhoRoot =
      leafMode ? leafInterpRho(evalContext->pieceRangeContext.max5TapHeight) : 0.0f;
  const float lamRoot =
      leafMode ? computeProductionLambda(gameState.level, hasNextBox, evalContext->aggressionLevel)
               : 0.0f;

  auto appendBranch = [&](const LockPlacement &firstPlacement, int dasChargeAfter) {
    GameState afterFirstMove = advanceGameState(gameState, firstPlacement, evalContext);
    float firstMoveReward = 0.0f;
    float firstMoveEval = 0.0f;
    float firstMoveTiebreak = 0.0f;
    if (leafMode) {
      const int lc = afterFirstMove.lines - gameState.lines;
      firstMoveReward = clearRewardTeq(lc, gameState.lines, afterFirstMove.level, gameState.level,
                                       rhoRoot, evalContext->lineoutAt29);
      const LeafEvalSA sa =
          evalStateLeafSA(afterFirstMove, firstPiece->index, evalContext->aiMode,
                          evalContext->lineoutAt29, evalContext, pieceRangeContextLookup);
      firstMoveEval = firstMoveReward + combineLeafSA(sa.survival, sa.advantage, lamRoot);
      firstMoveTiebreak = 5e-4f * std::max(firstMoveEval, 0.0f);
    } else {
      firstMoveReward = getLineClearFactor(
          afterFirstMove.lines - gameState.lines, evalContext->weights,
          evalContext->shouldRewardLineClears, gameState.lines, evalContext->lineoutAt29);
      firstMoveEval = fastEval(gameState, afterFirstMove, firstPlacement, evalContext,
                               /* outExplanation= */ nullptr);
      firstMoveTiebreak = INTERMEDIATE_EVAL_TIEBREAK_WEIGHT
                          * std::max(firstMoveEval, INTERMEDIATE_EVAL_TIEBREAK_FLOOR);
    }
    result.branches.push_back({firstPlacement, dasChargeAfter, afterFirstMove, firstMoveEval,
                               firstMoveReward, firstMoveTiebreak});
  };

  // Get the placements of the first piece. In DAS mode the results come out of
  // fullMoveSearch as DasPossibilities and are converted BY VALUE into
  // LockPlacements -- LockPlacement itself is unchanged (a struct edit regressed
  // the playout benchmark once already; see TESTING.md's benchmarking methodology).
  if (result.useDas) {
    vector<FullMovePossibility> firstFullMovePossibilities;
    firstFullMovePossibilities.reserve(64);
    fullMoveSearch(gameState, firstPiece, dasInputFrameTimeline, firstPieceDasCharge,
                   /* trackInputSequences= */ false, firstFullMovePossibilities);
    result.branches.reserve(firstFullMovePossibilities.size());
    for (FullMovePossibility const &fullMovePossibility : firstFullMovePossibilities) {
      appendBranch({fullMovePossibility.x, fullMovePossibility.y, fullMovePossibility.rotationIndex,
                    -1, fullMovePossibility.tuckInput, firstPiece},
                   fullMovePossibility.dasChargeAfter);
    }
  } else {
    vector<LockPlacement> firstLockPlacements;
    firstLockPlacements.reserve(48);
    fastMoveSearch(gameState, firstPiece, evalContext->pieceRangeContext.inputFrameTimeline,
                   firstLockPlacements);
    result.branches.reserve(firstLockPlacements.size());
    for (LockPlacement const &firstPlacement : firstLockPlacements) {
      appendBranch(firstPlacement, -1);
    }
  }
  return result;
}

/** Runs the second-ply move search and fast eval against precomputed first-piece branches.
 * When `dasChargesForThirdPiece` is non-null, appends each second placement's post-lock DAS
 * charge index-aligned with `possibilities` (-1 in tap mode).
 */
int searchDepth2FromFirstMoves(const FirstMoveSearchResult &firstMoves, const Piece *secondPiece,
                               int secondPieceDasCharge, char const *dasInputFrameTimeline,
                               const EvalContext *evalContext,
                               OUT std::vector<Possibility> &possibilities,
                               bool generateExplanation,
                               OUT std::vector<int> *dasChargesForThirdPiece,
                               const std::atomic<bool> *cancelFlag,
                               const PieceRangeContext *pieceRangeContextLookup,
                               LeafEvalMemoMap *leafMemo, bool computeShallowEval) {
  if (!firstMoves.useDas && secondPieceDasCharge >= 0) {
    fprintf(stderr,
            "Error: searchDepth2FromFirstMoves received secondPieceDasCharge (%d) for tap-mode "
            "first branches.\n",
            secondPieceDasCharge);
    return 0;
  }

  possibilities.reserve(possibilities.size() + firstMoves.branches.size() * 32);
  if (dasChargesForThirdPiece != nullptr) {
    dasChargesForThirdPiece->reserve(dasChargesForThirdPiece->size()
                                     + firstMoves.branches.size() * 32);
  }

  // Hoist per-branch scratch vectors outside the loop to avoid repeated heap allocations.
  vector<FullMovePossibility> secondFullMovePossibilities;
  secondFullMovePossibilities.reserve(64);
  vector<LockPlacement> secondLockPlacements;
  secondLockPlacements.reserve(64);

  const bool isDuplicatePiece =
      firstMoves.firstPiece != nullptr && firstMoves.firstPiece->index == secondPiece->index;
  const bool leafMode = !firstMoves.useLegacyFastEval && useLeafValueMode(evalContext);
  const bool runLeafStage0 = leafMode && computeShallowEval;
  const float rhoRoot =
      leafMode ? leafInterpRho(evalContext->pieceRangeContext.max5TapHeight) : 0.0f;
  const float lamRoot =
      runLeafStage0 ? computeProductionLambda(firstMoves.rootState.level, /* hasNextBox= */ true,
                                              evalContext->aggressionLevel)
                    : 0.0f;
  LeafEvalMemoMap localLeafMemo;
  LeafEvalMemoMap *activeMemo = nullptr;
  if (runLeafStage0) {
    if (leafMemo != nullptr) {
      activeMemo = leafMemo;
    } else {
      localLeafMemo.reserve(firstMoves.branches.size() * 16 + 64);
      activeMemo = &localLeafMemo;
    }
  }

  for (FirstMoveBranch const &branch : firstMoves.branches) {
    if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_relaxed)) {
      return 0;
    }
    const LockPlacement &firstPlacement = branch.firstPlacement;
    const GameState &afterFirstMove = branch.afterFirstMove;
    const float dupTiebreak = isDuplicatePiece ? branch.firstMoveTiebreak : 0.0f;
    float firstMoveReward = branch.firstMoveReward + (leafMode ? 0.0f : dupTiebreak);
    const bool ply1Crossed230 = leafMode && evalContext->lineoutAt29 && afterFirstMove.lines >= 230;
    maybePrint("\n\n\n\nNEW FIRST MOVE: rot=%d x=%d\n", firstPlacement.rotationIndex,
               firstPlacement.x);

    for (int i = 0; i < 19; i++) {
      maybePrint("%d ", (afterFirstMove.board[i] & ALL_TUCK_SETUP_BITS) >> 20);
    }
    maybePrint("%d end of post first move\n",
               (afterFirstMove.board[19] & ALL_TUCK_SETUP_BITS) >> 20);
    if (LOGGING_ENABLED) {
      printBoard(afterFirstMove.board);
    }

    auto appendSecondPlacement = [&](const LockPlacement &secondPlacement,
                                     int dasChargeForThirdPiece) {
      GameState resultingState = advanceGameState(afterFirstMove, secondPlacement, evalContext);
      std::string explanation;
      float evalScore = 0.0f;
      float secondMoveReward = 0.0f;
      float survivalChance = 0.0f;
      float advantageTeq = 0.0f;
      if (leafMode) {
        const int lc2 = resultingState.lines - afterFirstMove.lines;
        secondMoveReward =
            ply1Crossed230
                ? 0.0f
                : clearRewardTeq(lc2, afterFirstMove.lines, resultingState.level,
                                 firstMoves.rootState.level, rhoRoot, evalContext->lineoutAt29);
        const float immTotal = firstMoveReward + secondMoveReward;
        if (runLeafStage0) {
          const LeafEvalSA sa = evalStateLeafSA(resultingState, secondPiece->index,
                                                evalContext->aiMode, evalContext->lineoutAt29,
                                                evalContext, pieceRangeContextLookup, activeMemo);
          survivalChance = sa.survival;
          advantageTeq = immTotal + sa.advantage;
          evalScore = immTotal + dupTiebreak + combineLeafSA(sa.survival, sa.advantage, lamRoot);
          if (generateExplanation) {
            explanation =
                formatLeafExplanation(sa.survival, immTotal + sa.advantage, immTotal, lamRoot);
          }
        } else {
          evalScore = immTotal + dupTiebreak;
        }
      } else {
        std::string *explanationPtr = generateExplanation ? &explanation : nullptr;
        evalScore = firstMoveReward
                    + fastEval(afterFirstMove, resultingState, secondPlacement, evalContext,
                               explanationPtr);
        secondMoveReward = getLineClearFactor(
            resultingState.lines - afterFirstMove.lines, evalContext->weights,
            evalContext->shouldRewardLineClears, afterFirstMove.lines, evalContext->lineoutAt29);
      }

      possibilities.push_back(
          {{firstPlacement.x, firstPlacement.y, firstPlacement.rotationIndex},
           {secondPlacement.x, secondPlacement.y, secondPlacement.rotationIndex},
           resultingState,
           evalScore,
           firstMoveReward + secondMoveReward,
           std::move(explanation),
           leafMode ? dupTiebreak : 0.0f,
           survivalChance,
           advantageTeq});
      if (dasChargesForThirdPiece != nullptr) {
        dasChargesForThirdPiece->push_back(dasChargeForThirdPiece);
      }
    };

    // Get the placements of the second piece
    if (firstMoves.useDas) {
      // DAS mode: the second piece spawns with the first placement's leftover charge
      // by default (generic semantics), or with secondPieceDasCharge when the caller
      // prescribes it.
      secondFullMovePossibilities.clear();
      int effectiveSecondPieceDasCharge =
          secondPieceDasCharge >= 0 ? secondPieceDasCharge : branch.dasChargeAfter;
      fullMoveSearch(afterFirstMove, secondPiece, dasInputFrameTimeline,
                     effectiveSecondPieceDasCharge,
                     /* trackInputSequences= */ false, secondFullMovePossibilities);
      for (FullMovePossibility const &fullMovePossibility : secondFullMovePossibilities) {
        appendSecondPlacement({fullMovePossibility.x, fullMovePossibility.y,
                               fullMovePossibility.rotationIndex, -1, fullMovePossibility.tuckInput,
                               secondPiece},
                              fullMovePossibility.dasChargeAfter);
      }
    } else {
      secondLockPlacements.clear();
      fastMoveSearch(afterFirstMove, secondPiece, evalContext->pieceRangeContext.inputFrameTimeline,
                     secondLockPlacements);
      for (LockPlacement const &secondPlacement : secondLockPlacements) {
        appendSecondPlacement(secondPlacement, -1);
      }
    }
  }
  return (int)possibilities.size();
}

/** Searches 2-ply from a starting state, and performs a fast eval on each of the resulting states.
 * @returns the number of possibilities found (0 if the arguments are invalid)
 * @param firstPieceDasCharge - the first piece's incoming DAS charge: -1 = tap mode, 0..16 = DAS
 *   mode (searches run through fullMoveSearch on dasInputFrameTimeline, the player's real
 *   timeline).
 * @param secondPieceDasCharge - the second piece's starting DAS charge in DAS mode: -1 = inherit
 *   each first placement's dasChargeAfter, 0..16 = prescribe the second piece's starting charge
 *   (used by DAS penalty buckets to evaluate the hypothesis "the player ends the first placement
 *   with Q left over" independently of the path taken to the lock cell). Passing >= 0 with
 *   firstPieceDasCharge < 0 (tap mode) is invalid and returns 0.
 * @param generateExplanation - when true, captures a per-move evalExplanation string
 *   (only used by GET_TOP_MOVES / GET_TOP_MOVES_HYBRID paths).
 */
int searchDepth2(GameState gameState, const Piece *firstPiece, const Piece *secondPiece,
                 int firstPieceDasCharge, int secondPieceDasCharge,
                 char const *dasInputFrameTimeline, const EvalContext *evalContext,
                 OUT std::vector<Possibility> &possibilities, bool generateExplanation,
                 const PieceRangeContext *pieceRangeContextLookup, bool computeShallowEval,
                 LeafEvalMemoMap *leafMemo) {
  if (firstPieceDasCharge < 0 && secondPieceDasCharge >= 0) {
    fprintf(stderr,
            "Error: searchDepth2 received secondPieceDasCharge (%d) with tap-mode "
            "firstPieceDasCharge (%d).\n",
            secondPieceDasCharge, firstPieceDasCharge);
    return 0;
  }

  const FirstMoveSearchResult firstMoves =
      buildFirstMoveBranches(gameState, firstPiece, firstPieceDasCharge, dasInputFrameTimeline,
                             evalContext, pieceRangeContextLookup, /* hasNextBox= */ true);
  return searchDepth2FromFirstMoves(
      firstMoves, secondPiece, secondPieceDasCharge, dasInputFrameTimeline, evalContext,
      possibilities, generateExplanation, /* dasChargesForThirdPiece= */ nullptr,
      /* cancelFlag= */ nullptr, pieceRangeContextLookup, leafMemo, computeShallowEval);
}

/** Plays one move from a given state, with or without knowledge of the next box. */
LockLocation playOneMove(GameState gameState, const Piece *firstPiece, const Piece *secondPiece,
                         int numCandidatesToPlayout, int playoutCount, int playoutLength,
                         const EvalContext *evalContext,
                         const PieceRangeContext pieceRangeContextLookup[4],
                         const SearchBudget *budget) {
  std::vector<Possibility> possibilities;
  const bool hasNb = (secondPiece != NULL);
  const bool leafMode = useLeafValueMode(evalContext);

  // Search depth either 1 or 2 depending on whether a next piece was provided
  const Piece *lastSeenPiece;
  if (!hasNb) {
    searchDepth1(gameState, firstPiece, evalContext, possibilities,
                 /* generateExplanation= */ false, pieceRangeContextLookup,
                 /* hasNextBox= */ false);
    lastSeenPiece = firstPiece;
  } else {
    searchDepth2(gameState, firstPiece, secondPiece, /* dasCharge= */ -1,
                 /* secondPieceDasCharge= */ -1, evalContext->pieceRangeContext.inputFrameTimeline,
                 evalContext, possibilities, /* generateExplanation= */ false,
                 pieceRangeContextLookup, /* computeShallowEval= */ !leafMode);
    lastSeenPiece = secondPiece;
  }

  if (possibilities.empty()) {
    return NULL_LOCK_LOCATION; // Return an invalid lock location to indicate the agent has topped
                               // out
  }

  if (leafMode) {
    const SearchBudget effectiveBudget =
        budget != nullptr ? *budget
                          : SearchBudget::fromLegacyParams(numCandidatesToPlayout, playoutCount);
    const ExpectimaxConfig cfg =
        buildExpectimaxConfig(effectiveBudget, playoutLength, /* parallel7T= */ false);
    const std::vector<ExpectimaxEvalResult> evals = evaluatePossibilitiesExpectimax(
        gameState, possibilities, lastSeenPiece, hasNb, evalContext, pieceRangeContextLookup, cfg);
    size_t bestIdx = 0;
    for (size_t i = 1; i < evals.size(); ++i) {
      if (evals[i].totalScore > evals[bestIdx].totalScore) {
        bestIdx = i;
      }
    }
    return possibilities[bestIdx].firstPlacement;
  }

  const std::vector<const Possibility *> sorted = sortPossibilitiesDesc(possibilities);

  if (playoutCount * playoutLength == 0) {
    return sorted[0]->firstPlacement;
  }

  LockLocation bestLockLocation = {NONE, NONE, NONE};
  float bestPossibilityScore = FLOAT_MIN;
  int numPlayedOut = 0;
  for (const Possibility *possibilityPtr : sorted) {
    if (numPlayedOut >= numCandidatesToPlayout) {
      break;
    }
    Possibility const &possibility = *possibilityPtr;
    float overallScore = possibility.immediateReward
                         + getPlayoutScore(possibility.resultingState, playoutCount, playoutLength,
                                           pieceRangeContextLookup, lastSeenPiece->index,
                                           evalContext->aggressionLevel, evalContext->aiMode,
                                           /* playoutDataList */ NULL);

    maybePrint("Possibility %d %d has overallscore %f %f\n",
               possibility.firstPlacement.rotationIndex, possibility.firstPlacement.x - 3,
               overallScore, possibility.evalScoreInclReward);

    // Potentially update the best possibility
    if (bestLockLocation.x == NONE || overallScore > bestPossibilityScore) {
      bestLockLocation = possibility.firstPlacement;
      bestPossibilityScore = overallScore;
    }
    numPlayedOut++;
  }

  return bestLockLocation;
}

/**
 * Checks whether a game state's board matches a player-provided resulting board.
 * Only the cell bits are compared, since player boards carry none of the
 * auxiliary hole/tuck metadata.
 */
bool boardMatchesPlayerBoard(const GameState &gameState, unsigned int playerBoardAfter[20]) {
  for (int i = 19; i >= 0; i--) {
    if (playerBoardAfter[i] != (gameState.board[i] & FULL_ROW)) {
      return false;
    }
  }
  return true;
}

/**
 * Finds the possibility whose resulting board equals the player's resulting board.
 * @returns true and sets outPossibility on match, false otherwise.
 */
bool findPossibilityByPlayerBoard(std::vector<Possibility> const &possibilities,
                                  unsigned int playerBoardAfter[20],
                                  OUT Possibility &outPossibility) {
  for (auto const &possibility : possibilities) {
    if (boardMatchesPlayerBoard(possibility.resultingState, playerBoardAfter)) {
      outPossibility = possibility;
      return true;
    }
  }
  return false;
}

/**
 * Finds the move out of possibilities that has the resulting board equal to the player's
 * resulting board. NB: REMOVES THE ELEMENT IN-PLACE (to avoid re-running its playouts
 * later in rateMove()).
 */
Possibility findPlayerMove(std::vector<Possibility> &possibilities,
                           unsigned int playerBoardAfter[20]) {
  for (auto iter = possibilities.begin(); iter != possibilities.end(); iter++) {
    if (boardMatchesPlayerBoard(iter->resultingState, playerBoardAfter)) {
      Possibility match = *iter;
      possibilities.erase(iter);
      return match;
    }
  }
  // Error out
  return {NULL_LOCK_LOCATION, NULL_LOCK_LOCATION, {}, -1, -1, ""};
}

std::string rateMove(GameState gameState, const Piece *firstPiece, const Piece *secondPiece,
                     unsigned int playerBoardAfter[20], int numCandidatesToPlayout,
                     int playoutCount, int playoutLength, const EvalContext *evalContext,
                     const PieceRangeContext pieceRangeContextLookup[4],
                     const SearchBudget *budget) {
  std::vector<Possibility> possibilitiesD1;
  std::vector<Possibility> possibilitiesD2;
  bool hasNb = secondPiece != NULL;
  const bool leafMode = useLeafValueMode(evalContext);
  LeafEvalMemoMap d2LeafMemo;

  // Search depth 1
  searchDepth1(gameState, firstPiece, evalContext, possibilitiesD1,
               /* generateExplanation= */ false, pieceRangeContextLookup, /* hasNextBox= */ false);
  if (hasNb) {
    if (leafMode) {
      d2LeafMemo.reserve(512);
    }
    searchDepth2(gameState, firstPiece, secondPiece, /* dasCharge= */ -1,
                 /* secondPieceDasCharge= */ -1, evalContext->pieceRangeContext.inputFrameTimeline,
                 evalContext, possibilitiesD2, /* generateExplanation= */ false,
                 pieceRangeContextLookup, /* computeShallowEval= */ true,
                 leafMode ? &d2LeafMemo : nullptr);
  }
  if (possibilitiesD1.empty() || (hasNb && possibilitiesD2.empty())) {
    return std::string("Error: no legal moves found");
  }

  if (leafMode) {
    int playerD1Idx = -1;
    for (size_t i = 0; i < possibilitiesD1.size(); ++i) {
      if (boardMatchesPlayerBoard(possibilitiesD1[i].resultingState, playerBoardAfter)) {
        playerD1Idx = static_cast<int>(i);
        break;
      }
    }
    if (playerD1Idx < 0) {
      return std::string("Error: player move not found");
    }
    const LockLocation playerFirstPlacement =
        possibilitiesD1[static_cast<size_t>(playerD1Idx)].firstPlacement;

    const SearchBudget effectiveBudget =
        budget != nullptr ? *budget
                          : SearchBudget::fromLegacyParams(numCandidatesToPlayout, playoutCount);
    ExpectimaxConfig cfgD1 =
        buildExpectimaxConfig(effectiveBudget, playoutLength, /* parallel7T= */ false);
    ExpectimaxConfig cfgD2 = cfgD1;
    // When running both NNB (D1) and NB (D2) under a shared deadline, give D1 half the
    // remaining budget so it cannot starve D2 down to Stage 0.
    if (hasNb && cfgD1.hasDeadline) {
      const auto now = std::chrono::steady_clock::now();
      const auto remMs =
          std::chrono::duration_cast<std::chrono::milliseconds>(cfgD1.deadline - now).count();
      if (remMs > 0) {
        const long long halfMs = std::max<long long>(1LL, remMs / 2);
        cfgD1.deadline = now + std::chrono::milliseconds(halfMs);
        cfgD1.timeBudgetMs = static_cast<int>(halfMs);
      }
    }

    const std::vector<int> forcedD1 = {playerD1Idx};
    const std::vector<ExpectimaxEvalResult> evalsD1 = evaluatePossibilitiesExpectimax(
        gameState, possibilitiesD1, firstPiece, /* hasNextBox= */ false, evalContext,
        pieceRangeContextLookup, cfgD1, &forcedD1);

    size_t bestD1Idx = 0;
    for (size_t i = 1; i < evalsD1.size(); ++i) {
      if (evalsD1[i].totalScore > evalsD1[bestD1Idx].totalScore) {
        bestD1Idx = i;
      }
    }

    RateMoveLeafBreakdown leaf{};
    const ExpectimaxEvalResult &p1Res = evalsD1[static_cast<size_t>(playerD1Idx)];
    const ExpectimaxEvalResult &b1Res = evalsD1[bestD1Idx];
    const float playerValNoAdj = p1Res.totalScore;
    const float bestValNoAdj = b1Res.totalScore;
    leaf.playerSurvivalNoAdj = p1Res.survivalChance;
    leaf.bestSurvivalNoAdj = b1Res.survivalChance;
    leaf.playerAdvantageNoAdj = p1Res.advantageTeq;
    leaf.bestAdvantageNoAdj = b1Res.advantageTeq;

    float playerValAfterAdj = 0.0f;
    float bestValAfterAdj = 0.0f;
    if (hasNb) {
      // Force the top Stage-0 continuations sharing the player's first placement through the same
      // expectimax depth so playerMoveAfterAdjustment is apples-to-apples with bestMove.
      std::vector<int> playerSiblings;
      for (size_t i = 0; i < possibilitiesD2.size(); ++i) {
        if (lockLocationEquals(possibilitiesD2[i].firstPlacement, playerFirstPlacement)) {
          playerSiblings.push_back(static_cast<int>(i));
        }
      }
      std::stable_sort(playerSiblings.begin(), playerSiblings.end(), [&](int a, int b) {
        return possibilitiesD2[static_cast<size_t>(a)].evalScoreInclReward
               > possibilitiesD2[static_cast<size_t>(b)].evalScoreInclReward;
      });
      std::vector<int> forcedD2;
      const size_t maxForcedSiblings = std::min(playerSiblings.size(), static_cast<size_t>(2));
      for (size_t k = 0; k < maxForcedSiblings; ++k) {
        forcedD2.push_back(playerSiblings[k]);
      }

      const std::vector<ExpectimaxEvalResult> evalsD2 = evaluatePossibilitiesExpectimax(
          gameState, possibilitiesD2, secondPiece, /* hasNextBox= */ true, evalContext,
          pieceRangeContextLookup, cfgD2, forcedD2.empty() ? nullptr : &forcedD2, &d2LeafMemo);

      size_t bestD2Idx = 0;
      for (size_t i = 1; i < evalsD2.size(); ++i) {
        if (evalsD2[i].totalScore > evalsD2[bestD2Idx].totalScore) {
          bestD2Idx = i;
        }
      }
      bestValAfterAdj = evalsD2[bestD2Idx].totalScore;
      leaf.bestSurvivalAfterAdj = evalsD2[bestD2Idx].survivalChance;
      leaf.bestAdvantageAfterAdj = evalsD2[bestD2Idx].advantageTeq;

      if (!playerSiblings.empty()) {
        // Restrict selection to siblings evaluated at the deepest stage reached by any player
        // sibling so an unpromoted Stage-0 sibling cannot outrank a forced deeper-stage sibling.
        int maxPlayerStage = -1;
        for (int sibIdx : playerSiblings) {
          maxPlayerStage =
              std::max(maxPlayerStage, evalsD2[static_cast<size_t>(sibIdx)].evaluatedStage);
        }
        int bestPlayerD2Idx = -1;
        for (int sibIdx : playerSiblings) {
          const ExpectimaxEvalResult &cand = evalsD2[static_cast<size_t>(sibIdx)];
          if (cand.evaluatedStage != maxPlayerStage) {
            continue;
          }
          if (bestPlayerD2Idx < 0
              || cand.totalScore > evalsD2[static_cast<size_t>(bestPlayerD2Idx)].totalScore) {
            bestPlayerD2Idx = sibIdx;
          }
        }
        const ExpectimaxEvalResult &p2Res = evalsD2[static_cast<size_t>(bestPlayerD2Idx)];
        playerValAfterAdj = p2Res.totalScore;
        leaf.playerSurvivalAfterAdj = p2Res.survivalChance;
        leaf.playerAdvantageAfterAdj = p2Res.advantageTeq;
      } else {
        // Ply 1 leaves no legal second placement (instant death on ply 2), preserving any ply-1
        // clear reward earned before topping out.
        const float ply1Rew = possibilitiesD1[static_cast<size_t>(playerD1Idx)].immediateReward;
        playerValAfterAdj = ply1Rew;
        leaf.playerSurvivalAfterAdj = 0.0f;
        leaf.playerAdvantageAfterAdj = ply1Rew;
      }
    }

    return formatRateMove(playerValNoAdj, bestValNoAdj, playerValAfterAdj, bestValAfterAdj, hasNb,
                          &leaf);
  }

  // Find the player move (and remove it from the D1 possibility vector)
  Possibility playerMove = findPlayerMove(possibilitiesD1, playerBoardAfter);
  if (playerMove.firstPlacement.x
      == NONE) { // Check for the particular error value supplied by the function
    return std::string("Error: player move not found");
  }

  // Sort the rest of the possibilities
  const std::vector<const Possibility *> sortedD1 =
      sortPossibilitiesDesc(possibilitiesD1); // Does not include player move
  const std::vector<const Possibility *> sortedD2 =
      hasNb ? sortPossibilitiesDesc(possibilitiesD2)
            : std::vector<const Possibility *>{}; // Includes player move

  float playerValNoAdj = FLOAT_MIN;
  float bestValNoAdj = FLOAT_MIN;
  float playerValAfterAdj = FLOAT_MIN;
  float bestValAfterAdj = FLOAT_MIN;

  // NO PLAYOUTS NEEDED
  if (playoutCount * playoutLength == 0) {
    // NNB
    // If no playouts are requested, add the NNB values based on the already sorted list
    playerValNoAdj = playerMove.evalScoreInclReward;
    bestValNoAdj = playerValNoAdj;
    if (!sortedD1.empty()) {
      float bestOtherVal = sortedD1[0]->evalScoreInclReward;
      bestValNoAdj = std::max(playerValNoAdj, bestOtherVal);
    }

    if (hasNb) {
      // WITH NB
      // Find the best NB values, as well as the best NB value that uses the player move for the
      // first move
      bestValAfterAdj = sortedD2[0]->evalScoreInclReward;
      for (const Possibility *possibilityPtr : sortedD2) {
        if (lockLocationEquals(possibilityPtr->firstPlacement, playerMove.firstPlacement)) {
          playerValAfterAdj = possibilityPtr->evalScoreInclReward;
          break;
        }
      }
    }
  }
  // PLAYOUTS NEEDED
  else {
    // NNB Playouts (first on the player move, then on the rest)
    playerValNoAdj = playerMove.immediateReward
                     + getPlayoutScore(playerMove.resultingState, playoutCount, playoutLength,
                                       pieceRangeContextLookup, firstPiece->index,
                                       evalContext->aggressionLevel, evalContext->aiMode,
                                       /* playoutDataList */ NULL);

    bestValNoAdj = playerValNoAdj;
    int numPlayedOut = 0;
    for (const Possibility *possibilityPtr : sortedD1) {
      if (numPlayedOut >= numCandidatesToPlayout) {
        break;
      }
      Possibility const &possibility = *possibilityPtr;
      float overallScore =
          possibility.immediateReward
          + getPlayoutScore(possibility.resultingState, playoutCount, playoutLength,
                            pieceRangeContextLookup, firstPiece->index,
                            evalContext->aggressionLevel, evalContext->aiMode,
                            /* playoutDataList */ NULL);
      if (overallScore > bestValNoAdj) {
        bestValNoAdj = overallScore;
      }
      numPlayedOut++;
    }

    if (hasNb) {
      // NB Playouts
      bestValAfterAdj = FLOAT_MIN;
      playerValAfterAdj = FLOAT_MIN;
      numPlayedOut = 0;
      // Play out the top `numCandidatesToPlayout` continuations, plus any continuations
      // whose first placement matches the player's (the sorted list is fully scanned
      // to find them, but scanning without playouts is cheap). The player's move can
      // rank arbitrarily low in this list, so it must never gate early termination.
      for (const Possibility *possibilityPtr : sortedD2) {
        Possibility const &possibility = *possibilityPtr;
        bool inTopSet = numPlayedOut < numCandidatesToPlayout;
        bool isPlayerSibling =
            lockLocationEquals(playerMove.firstPlacement, possibility.firstPlacement);
        if (inTopSet || isPlayerSibling) {
          float overallScore =
              possibility.immediateReward
              + getPlayoutScore(possibility.resultingState, playoutCount, playoutLength,
                                pieceRangeContextLookup, secondPiece->index,
                                evalContext->aggressionLevel, evalContext->aiMode,
                                /* playoutDataList */ NULL);
          if (overallScore > bestValAfterAdj) {
            bestValAfterAdj = overallScore;
          }
          if (isPlayerSibling && overallScore > playerValAfterAdj) {
            playerValAfterAdj = overallScore;
          }
          numPlayedOut++;
        }
      }
    }
  }

  return formatRateMove(playerValNoAdj, bestValNoAdj, playerValAfterAdj, bestValAfterAdj, hasNb);
}

/**
 * Runs full playouts for a single possibility and inserts the result into the
 * sorted move list (ordered by playout score).
 * @returns true if the move had legal playouts and was added, false otherwise.
 */
bool playoutAndInsert(Possibility const &possibility, int playoutCount, int playoutLength,
                      const PieceRangeContext pieceRangeContextLookup[4], int lastSeenPieceIndex,
                      AggressionLevel aggressionLevel, AiMode originalAiMode,
                      bool generateExplanation, bool isPlayerMove,
                      OUT list<EngineMoveData> &sortedList) {
  if (playoutCount * playoutLength == 0) {
    PlayoutData base{};
    base.totalScore = possibility.evalScoreInclReward;
    std::memcpy(base.resultingBoard, possibility.resultingState.board, sizeof(base.resultingBoard));
    EngineMoveData newMoveData = {
        possibility.firstPlacement,
        possibility.secondPlacement,
        /* playoutScore */ possibility.evalScoreInclReward,
        /* shallowEvalScore */ possibility.evalScoreInclReward,
        /* resultingBoard */ formatBoard(possibility.resultingState.board),
        base,
        base,
        base,
        base,
        base,
        base,
        base,
        /* evalExplanation */ generateExplanation ? possibility.evalExplanation : std::string(""),
        /* isPlayerMove */ isPlayerMove,
        /* survivalChance */ 0.0f,
        /* advantageTeq */ 0.0f,
        /* hasLeafBreakdown */ false,
    };
    insertIntoList(newMoveData, sortedList);
    return true;
  }

  vector<PlayoutData> playoutDataList = {};
  float overallScore = possibility.immediateReward
                       + getPlayoutScore(possibility.resultingState, playoutCount, playoutLength,
                                         pieceRangeContextLookup, lastSeenPieceIndex,
                                         aggressionLevel, originalAiMode, &playoutDataList);

  // If this position has no legal playouts, ignore it
  if (playoutDataList.size() == 0) {
    return false;
  }
  // Pick 7 playouts from the sorted playout list
  int len = (int)playoutDataList.size();
  EngineMoveData newMoveData = {
      possibility.firstPlacement,
      possibility.secondPlacement,
      /* playoutScore */ overallScore,
      /* shallowEvalScore */ possibility.evalScoreInclReward,
      /* resultingBoard */ formatBoard(possibility.resultingState.board),
      /* playout1 (best case) */ playoutDataList.at(0),
      /* playout2 (83 %ile case) */ playoutDataList.at(len / 6), // Fractions are "backwards"
                                                                 // because moves are ordered best
                                                                 // (100%ile) to worst (0%ile).
      /* playout3 (66 %ile case) */ playoutDataList.at(len / 3),
      /* playout4 (median case) */ playoutDataList.at(len / 2),
      /* playout5 (33 %ile case) */ playoutDataList.at(len * 2 / 3),
      /* playout6 (16 %ile case) */ playoutDataList.at(len * 5 / 6),
      /* playout7 (worst case) */ playoutDataList.at(len - 1),
      /* evalExplanation */ generateExplanation ? possibility.evalExplanation : std::string(""),
      /* isPlayerMove */ isPlayerMove,
      /* survivalChance */ 0.0f,
      /* advantageTeq */ 0.0f,
      /* hasLeafBreakdown */ false,
  };
  insertIntoList(newMoveData, sortedList);
  return true;
}

/**
 * Gets a list of the top moves, formatted as a JSON string. (See formatting.hpp for exact format
 * details).
 * @param generateExplanation - when true, each EngineMoveData includes an evalExplanation
 *   string (used by GET_TOP_MOVES / GET_TOP_MOVES_HYBRID); when false, no explanation
 *   strings are allocated.
 * @param playerBoardAfter - optional board resulting from the player's move (i.e. secondBoard).
 *   When provided, the returned list is guaranteed to include the player's move
 *   (appended in sorted order, usually last) even if it wouldn't otherwise make the top N.
 *   Included moves have isPlayerMove set to true in EngineMoveData and in the JSON output.
 */
std::string getTopMoveList(GameState gameState, const Piece *firstPiece, const Piece *secondPiece,
                           int maxMovesToReturn, int playoutCount, int playoutLength,
                           const EvalContext *evalContext,
                           const PieceRangeContext pieceRangeContextLookup[4],
                           bool generateExplanation, unsigned int *playerBoardAfter,
                           int searchBreadth, const SearchBudget *budget) {
  std::vector<Possibility> possibilities;
  list<EngineMoveData> sortedList;
  const bool hasNb = (secondPiece != NULL);
  const bool leafMode = useLeafValueMode(evalContext);
  LeafEvalMemoMap d2LeafMemo;

  // Search depth either 1 or 2 depending on whether a next piece was provided
  const Piece *lastSeenPiece;
  if (!hasNb) {
    searchDepth1(gameState, firstPiece, evalContext, possibilities, generateExplanation,
                 pieceRangeContextLookup, /* hasNextBox= */ false);
    lastSeenPiece = firstPiece;
  } else {
    const bool needShallowForPlayer = (playerBoardAfter != nullptr);
    if (leafMode && needShallowForPlayer) {
      d2LeafMemo.reserve(512);
    }
    searchDepth2(gameState, firstPiece, secondPiece, /* dasCharge= */ -1,
                 /* secondPieceDasCharge= */ -1, evalContext->pieceRangeContext.inputFrameTimeline,
                 evalContext, possibilities, generateExplanation, pieceRangeContextLookup,
                 /* computeShallowEval= */ !leafMode || needShallowForPlayer,
                 (leafMode && needShallowForPlayer) ? &d2LeafMemo : nullptr);
    lastSeenPiece = secondPiece;
  }

  if (possibilities.empty()) {
    return "No legal moves";
  }

  if (leafMode) {
    int playerPossIdx = -1;
    LockLocation playerFirstPlacement = NULL_LOCK_LOCATION;
    if (playerBoardAfter != nullptr) {
      if (!hasNb) {
        for (size_t i = 0; i < possibilities.size(); ++i) {
          if (boardMatchesPlayerBoard(possibilities[i].resultingState, playerBoardAfter)) {
            playerPossIdx = static_cast<int>(i);
            playerFirstPlacement = possibilities[i].firstPlacement;
            break;
          }
        }
      } else {
        std::vector<LockPlacement> d1Placements;
        fastMoveSearch(gameState, firstPiece, evalContext->pieceRangeContext.inputFrameTimeline,
                       d1Placements);
        for (const LockPlacement &lp1 : d1Placements) {
          const GameState after1 = advanceGameState(gameState, lp1, evalContext);
          if (boardMatchesPlayerBoard(after1, playerBoardAfter)) {
            playerFirstPlacement = {lp1.x, lp1.y, lp1.rotationIndex};
            break;
          }
        }
        if (playerFirstPlacement.x != NONE) {
          float bestStage0 = FLOAT_MIN;
          for (size_t i = 0; i < possibilities.size(); ++i) {
            if (lockLocationEquals(possibilities[i].firstPlacement, playerFirstPlacement)) {
              if (playerPossIdx < 0 || possibilities[i].evalScoreInclReward > bestStage0) {
                bestStage0 = possibilities[i].evalScoreInclReward;
                playerPossIdx = static_cast<int>(i);
              }
            }
          }
        }
      }
    }

    SearchBudget effectiveBudget{};
    if (budget != nullptr) {
      effectiveBudget = *budget;
    } else {
      const int effectiveSearchBreadth =
          (searchBreadth == -999)
              ? std::max(maxMovesToReturn, 1)
              : (searchBreadth >= 0 ? std::max(searchBreadth, maxMovesToReturn) : searchBreadth);
      effectiveBudget = SearchBudget::fromLegacyParams(effectiveSearchBreadth, playoutCount);
    }
    const ExpectimaxConfig cfg =
        buildExpectimaxConfig(effectiveBudget, playoutLength, /* parallel7T= */ false);

    std::vector<int> forcedIndices;
    if (playerPossIdx >= 0) {
      forcedIndices.push_back(playerPossIdx);
    }
    const std::vector<ExpectimaxEvalResult> evals = evaluatePossibilitiesExpectimax(
        gameState, possibilities, lastSeenPiece, hasNb, evalContext, pieceRangeContextLookup, cfg,
        forcedIndices.empty() ? nullptr : &forcedIndices,
        (hasNb && playerBoardAfter != nullptr) ? &d2LeafMemo : nullptr);

    std::vector<int> order(possibilities.size());
    for (size_t i = 0; i < possibilities.size(); ++i) {
      order[i] = static_cast<int>(i);
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return evals[static_cast<size_t>(a)].totalScore > evals[static_cast<size_t>(b)].totalScore;
    });

    auto makeEngineMove = [&](int idx, bool isPlayer) -> EngineMoveData {
      const Possibility &poss = possibilities[static_cast<size_t>(idx)];
      const ExpectimaxEvalResult &ev = evals[static_cast<size_t>(idx)];
      PlayoutData previews[7];
      const int previewLen = (ev.evaluatedStage > 0 && cfg.depth > 0)
                                 ? std::min(ev.evaluatedStage, MAX_EXPECTIMAX_DEPTH)
                                 : 0;
      buildLeafPreviewPlayouts(poss.resultingState, ev.immediateReward, ev.shallowScore,
                               lastSeenPiece->index, gameState.level, previewLen, evalContext,
                               pieceRangeContextLookup, hasNb, previews, &cfg);
      std::string explanation;
      if (generateExplanation) {
        explanation = formatLeafExplanation(ev.survivalChance, ev.advantageTeq, ev.immediateReward,
                                            ev.lambdaRoot);
      }
      return {
          poss.firstPlacement,
          poss.secondPlacement,
          /* playoutScore */ ev.totalScore,
          /* shallowEvalScore */ ev.shallowScore,
          /* resultingBoard */ formatBoard(poss.resultingState.board),
          std::move(previews[0]),
          std::move(previews[1]),
          std::move(previews[2]),
          std::move(previews[3]),
          std::move(previews[4]),
          std::move(previews[5]),
          std::move(previews[6]),
          std::move(explanation),
          isPlayer,
          ev.survivalChance,
          ev.advantageTeq,
          /* hasLeafBreakdown */ true,
      };
    };

    bool playerIncluded = false;
    const int limit = std::min(static_cast<int>(order.size()), std::max(0, maxMovesToReturn));
    for (int i = 0; i < limit; ++i) {
      const int idx = order[static_cast<size_t>(i)];
      const bool isPlayer =
          playerFirstPlacement.x != NONE
          && !playerIncluded
          && lockLocationEquals(possibilities[static_cast<size_t>(idx)].firstPlacement,
                                playerFirstPlacement);
      if (isPlayer) {
        playerIncluded = true;
      }
      insertIntoList(makeEngineMove(idx, isPlayer), sortedList);
    }
    if (playerPossIdx >= 0 && !playerIncluded) {
      insertIntoList(makeEngineMove(playerPossIdx, /* isPlayer= */ true), sortedList);
    }

    return formatEngineMoveList(sortedList, firstPiece, secondPiece);
  }

  const std::vector<const Possibility *> initiallySorted = sortPossibilitiesDesc(possibilities);

  // Perform playouts on the promising possibilities
  int numAdded = 0;
  for (const Possibility *possibilityPtr : initiallySorted) {
    if (numAdded >= maxMovesToReturn) {
      break;
    }
    Possibility const &possibility = *possibilityPtr;
    // printf("Doing playout for: %s %s\n", encodeLockPosition(possibility.firstPlacement).c_str(),
    // encodeLockPosition(possibility.secondPlacement).c_str());
    if (playoutAndInsert(possibility, playoutCount, playoutLength, pieceRangeContextLookup,
                         lastSeenPiece->index, evalContext->aggressionLevel, evalContext->aiMode,
                         generateExplanation, /* isPlayerMove= */ false, sortedList)) {
      numAdded++;
    }
  }

  // If a player board was provided, ensure the player's move is included even if it
  // didn't make the top N (common RATE_MOVE -> GET_TOP_MOVES flow).
  if (playerBoardAfter != nullptr) {
    bool foundPlayer = false;
    Possibility playerPossibility = {NULL_LOCK_LOCATION, NULL_LOCK_LOCATION, {}, 0, 0, ""};
    if (secondPiece == NULL) {
      // Depth-1: match the resulting board directly.
      foundPlayer =
          findPossibilityByPlayerBoard(possibilities, playerBoardAfter, playerPossibility);
    } else {
      // Depth-2: secondBoard only describes the board after the *first* piece.
      // First resolve the player's first placement via a depth-1 search, then pick
      // the best depth-2 continuation sharing that first placement.
      std::vector<Possibility> depth1Possibilities;
      searchDepth1(gameState, firstPiece, evalContext, depth1Possibilities, generateExplanation);
      Possibility depth1PlayerMove = {};
      LockLocation playerFirstPlacement = NULL_LOCK_LOCATION;
      if (findPossibilityByPlayerBoard(depth1Possibilities, playerBoardAfter, depth1PlayerMove)) {
        playerFirstPlacement = depth1PlayerMove.firstPlacement;
      }
      if (playerFirstPlacement.x != NONE) {
        bool bestUnset = true;
        float bestEval = FLOAT_MIN;
        for (auto const &possibility : possibilities) {
          if (lockLocationEquals(possibility.firstPlacement, playerFirstPlacement)) {
            if (bestUnset || possibility.evalScoreInclReward > bestEval) {
              bestUnset = false;
              bestEval = possibility.evalScoreInclReward;
              playerPossibility = possibility;
              foundPlayer = true;
            }
          }
        }
      }
    }

    if (foundPlayer) {
      // Check if the player move is already in the top N.
      bool playerMoveInTopN = false;
      for (auto &move : sortedList) {
        if (lockLocationEquals(move.firstPlacement, playerPossibility.firstPlacement)) {
          move.isPlayerMove = true;
          playerMoveInTopN = true;
          break;
        }
      }
      // If the player move wasn't already played out, do the playouts now
      if (!playerMoveInTopN) {
        playoutAndInsert(playerPossibility, playoutCount, playoutLength, pieceRangeContextLookup,
                         lastSeenPiece->index, evalContext->aggressionLevel, evalContext->aiMode,
                         generateExplanation, /* isPlayerMove= */ true, sortedList);
      }
    }
  }

  return formatEngineMoveList(sortedList, firstPiece, secondPiece);
}

/**
 * Static penalty for leaving the third piece below full DAS charge (15) in the shallow
 * DAS bucket lookups: capped at charge 5, since charges <= 5 all trigger a tap-reset to 0
 * on the first shift and behave equivalently. Uses Teq-calibrated scale (-0.007 Teq/charge,
 * max -0.07 Teq) when useTeqUnits is true, or legacy fastEval scale (-2.0/charge, max -20.0).
 */
static float thirdPieceDasPenalty(int dasChargeAfter, bool useTeqUnits = false) {
  if (dasChargeAfter < 0 || dasChargeAfter >= 15) {
    return 0.0f;
  }
  const int effectiveCharge = std::max(5, dasChargeAfter);
  const float perCharge = useTeqUnits ? -0.007f : -2.0f;
  return perCharge * static_cast<float>(15 - effectiveCharge);
}

/** Builds a shallow (eval-only) lock-value map, optionally adding thirdPieceDasPenalty per
 * index-aligned second-placement charge and optionally recording the winning placement's (S, A)
 * decomposition (with thirdPieceDasPenalty folded into advantageTeq).
 */
static unordered_map<string, float>
buildShallowLockValueMap(const std::vector<Possibility> &possibilities,
                         const std::vector<int> *dasChargesForThirdPiece, bool useTeqUnits = false,
                         OUT std::unordered_map<std::string, LeafEvalSA> *outLockSA = nullptr) {
  unordered_map<string, float> lockValueMap;
  if (outLockSA != nullptr) {
    outLockSA->clear();
    outLockSA->reserve(std::min<size_t>(possibilities.size(), 64));
  }
  for (size_t i = 0; i < possibilities.size(); i++) {
    Possibility const &possibility = possibilities[i];
    const string lockPosEncoded = encodeLockPosition(possibility.firstPlacement);
    const float penalty = dasChargesForThirdPiece != nullptr
                              ? thirdPieceDasPenalty((*dasChargesForThirdPiece)[i], useTeqUnits)
                              : 0.0f;
    const float overallScore = possibility.evalScoreInclReward + penalty;
    auto it = lockValueMap.find(lockPosEncoded);
    if (it == lockValueMap.end() || overallScore > it->second) {
      lockValueMap[lockPosEncoded] = overallScore;
      if (outLockSA != nullptr) {
        (*outLockSA)[lockPosEncoded] = {possibility.survivalChance,
                                        possibility.advantageTeq + penalty};
      }
    }
  }
  return lockValueMap;
}

static unordered_map<string, float>
getLockValueLookupFromPossibilities(const std::vector<Possibility> &possibilities,
                                    int pruningBreadth, int playoutCount, int playoutLength,
                                    const Piece *lastSeenPiece, const EvalContext *evalContext,
                                    const PieceRangeContext pieceRangeContextLookup[4],
                                    const std::atomic<bool> *cancelFlag = nullptr) {
  // If no playouts, just use the eval
  if (playoutCount * playoutLength == 0) {
    return buildShallowLockValueMap(possibilities, /* dasChargesForThirdPiece= */ nullptr);
  }

  unordered_map<string, float> lockValueMap;
  {
    unordered_map<string, int> lockValueRepeatMap;
    int numSorted = 99999;

    const std::vector<const Possibility *> sortedPtrs = sortPossibilitiesDesc(possibilities);

    // Perform playouts on the promising possibilities
    int i = 0;
    int numPlayedOut = 0;
    // The repeat cap is a fraction of the breadth, but a cap of 0 would disqualify every
    // possibility from playouts entirely (leaving the whole map at the deathCoef sentinel),
    // so small breadths always allow at least one pair per lock position.
    for (const Possibility *possibilityPtr : sortedPtrs) {
      if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_relaxed)) {
        break;
      }
      Possibility const &possibility = *possibilityPtr;
      string lockPosEncoded = encodeLockPosition(possibility.firstPlacement);
      // Cap the number of times a lock position can be repeated (despite differing second
      // placements)
      int shouldPlayout = i < numSorted
                          && numPlayedOut < pruningBreadth
                          && lockValueRepeatMap[lockPosEncoded] < LOCK_POSITION_REPEAT_CAP;
      if (PLAYOUT_LOGGING_ENABLED) {
        printf("\n----%s, repeats %d, willPlay %d\n", lockPosEncoded.c_str(),
               lockValueRepeatMap[lockPosEncoded], shouldPlayout);
      }
      lockValueRepeatMap[lockPosEncoded] += 1;

      float overallScore =
          (shouldPlayout
               ? possibility.immediateReward
                     + getPlayoutScore(possibility.resultingState, playoutCount, playoutLength,
                                       pieceRangeContextLookup, lastSeenPiece->index,
                                       evalContext->aggressionLevel, evalContext->aiMode,
                                       /* playoutDataList */ NULL, /* outPlayoutScores= */ nullptr,
                                       /* sequenceOffset= */ 0, /* outMovesExecuted= */ nullptr,
                                       cancelFlag)
               : evalContext->weights.deathCoef);

      if (lockValueMap.count(lockPosEncoded) == 0 || overallScore > lockValueMap[lockPosEncoded]) {
        if (PLAYOUT_LOGGING_ENABLED || PLAYOUT_RESULT_LOGGING_ENABLED) {
          if (shouldPlayout) {
            printf("Adding to map: %s %f (%f + %f)\n", lockPosEncoded.c_str(), overallScore,
                   possibility.immediateReward, overallScore - possibility.immediateReward);
          }
        }
        lockValueMap[lockPosEncoded] = overallScore;
      } else if (PLAYOUT_LOGGING_ENABLED || PLAYOUT_RESULT_LOGGING_ENABLED) {
        if (shouldPlayout) {
          printf("Score of %.1f is worse than existing move %.1f\n", overallScore,
                 lockValueMap[lockPosEncoded]);
        }
      }
      i++;
      if (shouldPlayout) {
        numPlayedOut++;
      }
    }
  }

  return lockValueMap;
}

/** Calculates the valuation of every possible terminal position for a given piece on a given board,
 * and stores it in a map.
 * @param firstPieceDasCharge - First piece's incoming DAS charge: -1 = tap mode, 0..16 = DAS mode
 * (see searchDepth2).
 * @param secondPieceDasCharge - Second piece's starting DAS charge in DAS mode: -1 = inherit
 * dasChargeAfter, 0..16 = prescribed charge (invalid if firstPieceDasCharge < 0).
 * @param dasInputFrameTimeline - The player's real input frame timeline, consumed by the DAS move
 * search in DAS mode.
 */
unordered_map<string, float>
getLockValueLookup(GameState gameState, const Piece *firstPiece, const Piece *secondPiece,
                   int pruningBreadth, int playoutCount, int playoutLength, int firstPieceDasCharge,
                   int secondPieceDasCharge, char const *dasInputFrameTimeline,
                   const EvalContext *evalContext,
                   const PieceRangeContext pieceRangeContextLookup[4]) {
  const bool leafMode = useLeafValueMode(evalContext);
  std::vector<Possibility> possibilities;
  searchDepth2(gameState, firstPiece, secondPiece, firstPieceDasCharge, secondPieceDasCharge,
               dasInputFrameTimeline, evalContext, possibilities, /* generateExplanation= */ false,
               pieceRangeContextLookup, /* computeShallowEval= */ !leafMode);
  if (leafMode) {
    const SearchBudget budget = SearchBudget::fromLegacyParams(pruningBreadth, playoutCount);
    const ExpectimaxConfig cfg =
        buildExpectimaxConfig(budget, playoutLength, /* parallel7T= */ false);
    const std::vector<ExpectimaxEvalResult> evals = evaluatePossibilitiesExpectimax(
        gameState, possibilities, secondPiece, /* hasNextBox= */ true, evalContext,
        pieceRangeContextLookup, cfg);
    unordered_map<string, float> lockValueMap;
    for (size_t i = 0; i < possibilities.size(); ++i) {
      const string key = encodeLockPosition(possibilities[i].firstPlacement);
      const float score = evals[i].totalScore;
      auto it = lockValueMap.find(key);
      if (it == lockValueMap.end() || score > it->second) {
        lockValueMap[key] = score;
      }
    }
    return lockValueMap;
  }
  return getLockValueLookupFromPossibilities(possibilities, pruningBreadth, playoutCount,
                                             playoutLength, secondPiece, evalContext,
                                             pieceRangeContextLookup);
}

std::string encodeMapToJSON(unordered_map<string, float> map, bool useTeqUnits = false) {
  std::string mapEncoded = std::string("{");
  const char *fmt = useTeqUnits ? "%.4f" : "%.2f";
  for (const auto &n : map) {
    char valBuf[32];
    snprintf(valBuf, sizeof(valBuf), fmt, static_cast<double>(n.second));
    if (strcmp(valBuf, "-0.0000") == 0) {
      strcpy(valBuf, "0.0000");
    } else if (strcmp(valBuf, "-0.00") == 0) {
      strcpy(valBuf, "0.00");
    }
    mapEncoded.push_back('"');
    mapEncoded.append(n.first);
    mapEncoded.append("\":");
    mapEncoded.append(valBuf);
    mapEncoded.push_back(',');
  }
  if (map.size() > 0) {
    mapEncoded.pop_back(); // Remove the last comma
  }
  mapEncoded.append("}");
  return mapEncoded;
}

unordered_map<string, float> getLockValueLookupMapped(
    GameState gameState, const Piece *firstPiece, const Piece *secondPiece, int pruningBreadth,
    int playoutCount, int playoutLength, const EvalContext *evalContext,
    const PieceRangeContext pieceRangeContextLookup[4], const SearchBudget *budget) {
  const FirstMoveSearchResult firstMoves = buildFirstMoveBranches(
      gameState, firstPiece, /* firstPieceDasCharge= */ -1,
      evalContext->pieceRangeContext.inputFrameTimeline, evalContext, pieceRangeContextLookup,
      /* hasNextBox= */ true);
  return getLockValueLookupMappedWithFirstMoves(firstMoves, secondPiece, pruningBreadth,
                                                playoutCount, playoutLength, evalContext,
                                                pieceRangeContextLookup, budget);
}

static unordered_map<string, float> dispatchLookupFromPossibilities(
    const GameState &rootState, const std::vector<Possibility> &possibilities,
    const Piece *lastSeenPiece, int pruningBreadth, int playoutCount, int playoutLength,
    const EvalContext *evalContext, const PieceRangeContext pieceRangeContextLookup[4],
    const SearchBudget *budget, bool hasNextBox, bool parallel7T, bool useLegacyFastEval,
    LeafEvalMemoMap *externalStage0Memo = nullptr,
    OUT std::unordered_map<std::string, LeafEvalSA> *outLockSA = nullptr) {
  if (outLockSA != nullptr) {
    outLockSA->clear();
  }
  const SearchBudget effectiveBudget =
      budget != nullptr ? *budget : SearchBudget::fromLegacyParams(pruningBreadth, playoutCount);
  if (!useLegacyFastEval && useLeafValueMode(evalContext)) {
    const ExpectimaxConfig cfg = buildExpectimaxConfig(effectiveBudget, playoutLength, parallel7T);
    const std::vector<ExpectimaxEvalResult> evals = evaluatePossibilitiesExpectimax(
        rootState, possibilities, lastSeenPiece, hasNextBox, evalContext, pieceRangeContextLookup,
        cfg, /* forcedEvalIndices= */ nullptr, externalStage0Memo);
    const size_t lockReserve = std::min<size_t>(possibilities.size(), 64);
    unordered_map<string, float> lockValueMap;
    lockValueMap.reserve(lockReserve);
    if (outLockSA != nullptr) {
      outLockSA->reserve(lockReserve);
    }
    for (size_t i = 0; i < possibilities.size(); ++i) {
      const string key = encodeLockPosition(possibilities[i].firstPlacement);
      const float score = evals[i].totalScore;
      auto it = lockValueMap.find(key);
      if (it == lockValueMap.end() || score > it->second) {
        lockValueMap[key] = score;
        if (outLockSA != nullptr) {
          (*outLockSA)[key] = {evals[i].survivalChance, evals[i].advantageTeq};
        }
      }
    }
    return lockValueMap;
  }
  if (effectiveBudget.mode == BUDGET_TIME_MS || effectiveBudget.pruningBreadth == -1) {
    return getLockValueLookupTournamentFromPossibilities(possibilities, lastSeenPiece,
                                                         playoutLength, effectiveBudget,
                                                         evalContext, pieceRangeContextLookup);
  }
  return getLockValueLookupFromPossibilities(
      possibilities, effectiveBudget.pruningBreadth, effectiveBudget.playoutCount, playoutLength,
      lastSeenPiece, evalContext, pieceRangeContextLookup, effectiveBudget.cancelFlag);
}

std::unordered_map<std::string, float> getLockValueLookupNoNextBoxWithFirstMoves(
    const FirstMoveSearchResult &firstMoves, int pruningBreadth, int playoutCount,
    int playoutLength, const EvalContext *evalContext,
    const PieceRangeContext pieceRangeContextLookup[4], const SearchBudget *budget,
    OUT std::unordered_map<std::string, LeafEvalSA> *outLockSA) {
  if (firstMoves.firstPiece == nullptr) {
    fprintf(stderr, "Error: getLockValueLookupNoNextBoxWithFirstMoves received null firstPiece.\n");
    if (outLockSA != nullptr) {
      outLockSA->clear();
    }
    return {};
  }
  std::vector<Possibility> possibilities;
  possibilities.reserve(firstMoves.branches.size());
  std::unordered_set<int> seenCells;
  seenCells.reserve(firstMoves.branches.size());
  for (const FirstMoveBranch &branch : firstMoves.branches) {
    const int cellKey = (branch.firstPlacement.rotationIndex * 100 + branch.firstPlacement.x) * 1000
                        + branch.firstPlacement.y;
    if (!seenCells.insert(cellKey).second) {
      continue;
    }
    possibilities.push_back(
        {{branch.firstPlacement.x, branch.firstPlacement.y, branch.firstPlacement.rotationIndex},
         NULL_LOCK_LOCATION,
         branch.afterFirstMove,
         branch.firstMoveEval,
         branch.firstMoveReward,
         ""});
  }
#ifdef __EMSCRIPTEN__
  const bool useParallel7T = false;
#else
  const bool useParallel7T = true;
#endif
  return dispatchLookupFromPossibilities(
      firstMoves.rootState, possibilities, firstMoves.firstPiece, pruningBreadth, playoutCount,
      playoutLength, evalContext, pieceRangeContextLookup, budget, /* hasNextBox= */ false,
      useParallel7T, firstMoves.useLegacyFastEval, /* externalStage0Memo= */ nullptr, outLockSA);
}

unordered_map<string, float> getLockValueLookupMappedWithFirstMoves(
    const FirstMoveSearchResult &firstMoves, const Piece *secondPiece, int pruningBreadth,
    int playoutCount, int playoutLength, const EvalContext *evalContext,
    const PieceRangeContext pieceRangeContextLookup[4], const SearchBudget *budget,
    OUT std::unordered_map<std::string, LeafEvalSA> *outLockSA) {
  if (firstMoves.useDas) {
    fprintf(stderr,
            "Error: getLockValueLookupMappedWithFirstMoves expects tap-mode first moves.\n");
    if (outLockSA != nullptr) {
      outLockSA->clear();
    }
    return {};
  }
  const std::atomic<bool> *cancelFlag = budget != nullptr ? budget->cancelFlag : nullptr;
  const bool leafMode = !firstMoves.useLegacyFastEval && useLeafValueMode(evalContext);
  std::vector<Possibility> possibilities;
  searchDepth2FromFirstMoves(firstMoves, secondPiece, /* secondPieceDasCharge= */ -1,
                             evalContext->pieceRangeContext.inputFrameTimeline, evalContext,
                             possibilities, /* generateExplanation= */ false,
                             /* dasChargesForThirdPiece= */ nullptr, cancelFlag,
                             pieceRangeContextLookup, /* leafMemo= */ nullptr,
                             /* computeShallowEval= */ !leafMode);
  return dispatchLookupFromPossibilities(firstMoves.rootState, possibilities, secondPiece,
                                         pruningBreadth, playoutCount, playoutLength, evalContext,
                                         pieceRangeContextLookup, budget, /* hasNextBox= */ true,
                                         /* parallel7T= */ false, firstMoves.useLegacyFastEval,
                                         /* externalStage0Memo= */ nullptr, outLockSA);
}

std::string getLockValueLookupEncoded(GameState gameState, const Piece *firstPiece,
                                      const Piece *secondPiece, int pruningBreadth,
                                      int playoutCount, int playoutLength,
                                      const EvalContext *evalContext,
                                      const PieceRangeContext pieceRangeContextLookup[4],
                                      const SearchBudget *budget) {
  return encodeMapToJSON(getLockValueLookupMapped(gameState, firstPiece, secondPiece,
                                                  pruningBreadth, playoutCount, playoutLength,
                                                  evalContext, pieceRangeContextLookup, budget),
                         useLeafValueMode(evalContext));
}

DasLockValueMaps getLockValueLookupDasMaps(
    GameState gameState, const Piece *firstPiece, const Piece *secondPiece, int pruningBreadth,
    int playoutCount, int playoutLength, int firstPieceDasCharge, char const *dasInputFrameTimeline,
    const EvalContext *evalContext, const PieceRangeContext pieceRangeContextLookup[4],
    const SearchBudget *budget) {
  const FirstMoveSearchResult firstMoves =
      buildFirstMoveBranches(gameState, firstPiece, firstPieceDasCharge, dasInputFrameTimeline,
                             evalContext, pieceRangeContextLookup, /* hasNextBox= */ true);
  return getLockValueLookupDasMapsWithFirstMoves(firstMoves, secondPiece, pruningBreadth,
                                                 playoutCount, playoutLength, dasInputFrameTimeline,
                                                 evalContext, pieceRangeContextLookup, budget);
}

DasPenaltyMaps getDasPenaltyMapsWithFirstMoves(
    const FirstMoveSearchResult &firstMoves, const Piece *secondPiece,
    char const *dasInputFrameTimeline, const EvalContext *evalContext,
    const std::atomic<bool> *cancelFlag, OUT std::vector<Possibility> *outFullChargePossibilities,
    const PieceRangeContext *pieceRangeContextLookup, OUT LeafEvalMemoMap *outLeafMemo) {
  if (!firstMoves.useDas) {
    fprintf(stderr, "Error: getDasPenaltyMapsWithFirstMoves expects DAS-mode first moves.\n");
    if (outFullChargePossibilities != nullptr) {
      outFullChargePossibilities->clear();
    }
    return {};
  }
  DasPenaltyMaps penalties;
  const bool useTeqUnits = !firstMoves.useLegacyFastEval && useLeafValueMode(evalContext);
  LeafEvalMemoMap localDasLeafMemo;
  LeafEvalMemoMap *memoPtr = nullptr;
  if (useTeqUnits) {
    memoPtr = (outLeafMemo != nullptr) ? outLeafMemo : &localDasLeafMemo;
    memoPtr->reserve(firstMoves.branches.size() * 16 + 64);
  }

  std::vector<Possibility> fullChargePossibilities;
  std::vector<int> dasChargesForThirdPiece;
  std::unordered_map<std::string, LeafEvalSA> fullSA;
  std::unordered_map<std::string, LeafEvalSA> partialSA;
  std::unordered_map<std::string, LeafEvalSA> minSA;
  searchDepth2FromFirstMoves(firstMoves, secondPiece, /* secondPieceDasCharge= */ 15,
                             dasInputFrameTimeline, evalContext, fullChargePossibilities,
                             /* generateExplanation= */ false, &dasChargesForThirdPiece, cancelFlag,
                             pieceRangeContextLookup, memoPtr);
  const unordered_map<string, float> shallowFullBaseline =
      buildShallowLockValueMap(fullChargePossibilities, &dasChargesForThirdPiece, useTeqUnits,
                               useTeqUnits ? &fullSA : nullptr);

  std::vector<Possibility> bucketPossibilities;
  dasChargesForThirdPiece.clear();
  searchDepth2FromFirstMoves(firstMoves, secondPiece, /* secondPieceDasCharge= */ 10,
                             dasInputFrameTimeline, evalContext, bucketPossibilities,
                             /* generateExplanation= */ false, &dasChargesForThirdPiece, cancelFlag,
                             pieceRangeContextLookup, memoPtr);
  penalties.partialPenalty =
      buildShallowLockValueMap(bucketPossibilities, &dasChargesForThirdPiece, useTeqUnits,
                               useTeqUnits ? &partialSA : nullptr);

  bucketPossibilities.clear();
  dasChargesForThirdPiece.clear();
  searchDepth2FromFirstMoves(firstMoves, secondPiece, /* secondPieceDasCharge= */ 5,
                             dasInputFrameTimeline, evalContext, bucketPossibilities,
                             /* generateExplanation= */ false, &dasChargesForThirdPiece, cancelFlag,
                             pieceRangeContextLookup, memoPtr);
  penalties.minPenalty = buildShallowLockValueMap(bucketPossibilities, &dasChargesForThirdPiece,
                                                  useTeqUnits, useTeqUnits ? &minSA : nullptr);

  if (useTeqUnits) {
    penalties.partialPenaltySA.reserve(shallowFullBaseline.size());
    penalties.minPenaltySA.reserve(shallowFullBaseline.size());
  }
  for (const auto &pair : shallowFullBaseline) {
    const string &key = pair.first;
    const float value = pair.second;
    if (penalties.partialPenalty.count(key) == 0 || penalties.minPenalty.count(key) == 0) {
      continue;
    }
    float penaltyPartial = penalties.partialPenalty.at(key) - value;
    float penaltyMin = penalties.minPenalty.at(key) - value;

    penalties.partialPenalty[key] = std::min(penaltyPartial, 0.0f);
    penalties.minPenalty[key] = std::min(penaltyMin, 0.0f);

    if (useTeqUnits) {
      const auto fIt = fullSA.find(key);
      const auto pIt = partialSA.find(key);
      const auto mIt = minSA.find(key);
      if (fIt != fullSA.end() && pIt != partialSA.end() && mIt != minSA.end()) {
        penalties.partialPenaltySA[key] =
            penaltyPartial < 0.0f ? LeafEvalSA{pIt->second.survival - fIt->second.survival,
                                               pIt->second.advantage - fIt->second.advantage}
                                  : LeafEvalSA{0.0f, 0.0f};
        penalties.minPenaltySA[key] =
            penaltyMin < 0.0f ? LeafEvalSA{mIt->second.survival - fIt->second.survival,
                                           mIt->second.advantage - fIt->second.advantage}
                              : LeafEvalSA{0.0f, 0.0f};
      }
    }
  }

  if (outFullChargePossibilities != nullptr) {
    *outFullChargePossibilities = std::move(fullChargePossibilities);
  }
  return penalties;
}

DasLockValueMaps getLockValueLookupDasMapsWithFirstMoves(
    const FirstMoveSearchResult &firstMoves, const Piece *secondPiece, int pruningBreadth,
    int playoutCount, int playoutLength, char const *dasInputFrameTimeline,
    const EvalContext *evalContext, const PieceRangeContext pieceRangeContextLookup[4],
    const SearchBudget *budget) {
  if (!firstMoves.useDas) {
    fprintf(stderr,
            "Error: getLockValueLookupDasMapsWithFirstMoves expects DAS-mode first moves.\n");
    return {};
  }
  const std::atomic<bool> *cancelFlag = budget != nullptr ? budget->cancelFlag : nullptr;
  std::vector<Possibility> fullChargePossibilities;
  LeafEvalMemoMap dasLeafMemo;
  const bool useTeqUnits = !firstMoves.useLegacyFastEval && useLeafValueMode(evalContext);
  DasPenaltyMaps penalties = getDasPenaltyMapsWithFirstMoves(
      firstMoves, secondPiece, dasInputFrameTimeline, evalContext, cancelFlag,
      &fullChargePossibilities, pieceRangeContextLookup, useTeqUnits ? &dasLeafMemo : nullptr);

  DasLockValueMaps maps;
  maps.partialPenalty = std::move(penalties.partialPenalty);
  maps.minPenalty = std::move(penalties.minPenalty);
  maps.partialPenaltySA = std::move(penalties.partialPenaltySA);
  maps.minPenaltySA = std::move(penalties.minPenaltySA);

  const int deepAmount = budget != nullptr ? (budget->mode == BUDGET_TIME_MS ? budget->timeBudgetMs
                                                                             : budget->playoutCount)
                                           : playoutCount;
  if (playoutLength > 0 && (useTeqUnits || deepAmount > 0)) {
    maps.lockValue = dispatchLookupFromPossibilities(
        firstMoves.rootState, fullChargePossibilities, secondPiece, pruningBreadth, playoutCount,
        playoutLength, evalContext, pieceRangeContextLookup, budget, /* hasNextBox= */ true,
        /* parallel7T= */ false, firstMoves.useLegacyFastEval, useTeqUnits ? &dasLeafMemo : nullptr,
        useTeqUnits ? &maps.lockSA : nullptr);
  } else {
    maps.lockValue = buildShallowLockValueMap(fullChargePossibilities,
                                              /* dasChargesForThirdPiece= */ nullptr, useTeqUnits,
                                              useTeqUnits ? &maps.lockSA : nullptr);
  }

  return maps;
}

std::string getLockValueLookupDas(GameState gameState, const Piece *firstPiece,
                                  const Piece *secondPiece, int pruningBreadth, int playoutCount,
                                  int playoutLength, int firstPieceDasCharge,
                                  char const *dasInputFrameTimeline, const EvalContext *evalContext,
                                  const PieceRangeContext pieceRangeContextLookup[4],
                                  const SearchBudget *budget) {
  const DasLockValueMaps maps = getLockValueLookupDasMaps(
      gameState, firstPiece, secondPiece, pruningBreadth, playoutCount, playoutLength,
      firstPieceDasCharge, dasInputFrameTimeline, evalContext, pieceRangeContextLookup, budget);
  const bool useTeqUnits = useLeafValueMode(evalContext);

  // Compile result as array of JSONs
  std::string resultStr = std::string("[\n");
  resultStr.append(encodeMapToJSON(maps.partialPenalty, useTeqUnits));
  resultStr.append(",\n");
  resultStr.append(encodeMapToJSON(maps.minPenalty, useTeqUnits));
  resultStr.append(",\n");
  resultStr.append(encodeMapToJSON(maps.lockValue, useTeqUnits));
  resultStr.append("\n]");
  return resultStr;
}

// void evaluatePossibilitiesWithPlayouts(int timeoutMs){
//   auto millisec_since_epoch =
//   std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
//
// }
