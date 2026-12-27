#include "precompute.hpp"

#include "eval.hpp"
#include "formatting.hpp"
#include "full_move_search.hpp"
#include "high_level_search.hpp"
#include "move_result.hpp"
#include "utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <stdio.h>
#include <string.h>
#ifndef __EMSCRIPTEN__
#include <thread>
#endif
#include <unordered_map>
#include <unordered_set>

using namespace std;

/**
 * Synchronous precompute pipeline. Chooses the current piece's placement by how
 * well each reachable mid-air adjustment leads into every possible next piece:
 *
 *   1. One full move search for the current piece with the player's real
 *      timeline, DAS charge and reaction time. No legal move ends the request.
 *   2. Phantom placements: each initial placement (fewest inputs first),
 *      carrying the mid-air state captured at the reaction-time frame. A
 *      reaction time of zero means the piece has not been placed yet, so the
 *      single phantom starts from the spawn state.
 *   3. One adjustment move search per phantom from its mid-air state.
 *   4. Lock value lookups, run in-process on the same game state (seven
 *      concurrent 2-ply lookups when any phantom can adjust; or one 1-ply
 *      next-box-independent lookup — plus seven concurrent shallow DAS penalty
 *      maps in DAS mode — when every initial placement locks before reaction
 *      time). Each map value is rounded to four decimals in Teq mode (two
 *      decimals in LINEOUT/fastEval mode), matching wire formatting.
 *   5. The collapse: per phantom, the best value per next piece weighted by
 *      the NES piece-transition probabilities and averaged over the seven
 *      pieces; the phantom with the highest average wins.
 *   6. The response string: a default line plus one line per next piece.
 *
 * The lock lookup and the adjustment search are two separate reachable sets by
 * design: the lookup values each lock cell once from a canonical spawn
 * context, while the adjustment search runs from per-phantom midair states.
 * Their intersection is what the collapse may consider; a cell outside the
 * lookup is skipped, and on a near-topped board an empty lookup makes the
 * per-piece fallback the intended response.
 *
 * preparePrecomputeState performs steps 1-4 and collapseAndFormatPrecompute
 * performs steps 5-6; runPrecompute is the composition of the two.
 */

namespace {

/** Number.MIN_SAFE_INTEGER, the starting value of the maximisation loops. */
const double PRECOMPUTE_MIN_VALUE = -9007199254740991.0;

/** The next pieces in response order; PIECE_CHAR_LIST shares this order. */
const char *const RESPONSE_PIECE_ORDER = "IOLJTSZ";

int numOrientationsOf(const Piece *piece) {
  for (int r = 0; r < 4; r++) {
    if (piece->rowsByRotation[r][0] == NONE) {
      return r;
    }
  }
  return 4;
}

/** countInputs over the relative placement: a pure rotation counts as one. */
int countInputsOf(int relRot, int relX) {
  if (relRot == 3) {
    return 1 + abs(relX);
  }
  return relRot + abs(relX);
}

std::string encodeLockCell(int rot, int x, int y) {
  char buffer[16];
  snprintf(buffer, sizeof(buffer), "%d|%d|%d", rot, x, y);
  return std::string(buffer);
}

/** The 200-character 0/1 rendering of a board (bit 9 is the leftmost column). */
std::string renderBoard(const unsigned int board[20]) {
  std::string out;
  out.reserve(200);
  for (int r = 0; r < 20; r++) {
    for (int c = 0; c < 10; c++) {
      out += ((board[r] >> (9 - c)) & 1U) ? '1' : '0';
    }
  }
  return out;
}

/** Places the piece and collapses full rows, mirroring the move search's own
 * board-after computation. Returns the number of cleared lines. */
int boardAfterLock(const unsigned int board[20], const Piece *piece, int rotationIndex, int x,
                   int y, OUT unsigned int newBoard[20]) {
  unsigned int temp[20];
  memcpy(temp, board, sizeof(temp));
  for (int r = 0; r < 4; r++) {
    const int pieceRow = piece->rowsByRotation[rotationIndex][r];
    if (pieceRow == NONE) {
      break;
    }
    if (pieceRow == 0) {
      continue;
    }
    if (y + r < 0 || y + r >= 20) {
      continue;
    }
    temp[y + r] |= SHIFTBY(pieceRow, x) & 0x3FF;
  }

  int cleared = 0;
  int writeRow = 19;
  for (int r = 19; r >= 0; r--) {
    if ((temp[r] & 0x3FF) == 0x3FF) {
      cleared++;
      continue;
    }
    temp[writeRow--] = temp[r];
  }
  for (; writeRow >= 0; writeRow--) {
    temp[writeRow] = 0;
  }
  memcpy(newBoard, temp, sizeof(temp));
  return cleared;
}

/** Rounds map values to match JSON wire precision (4 decimals in Teq mode, 2 decimals legacy). */
double roundForConsumer(float value, bool useTeqUnits = false) {
  char buffer[32];
  snprintf(buffer, sizeof(buffer), useTeqUnits ? "%.4f" : "%.2f", static_cast<double>(value));
  return strtod(buffer, NULL);
}

void roundAndCopyMap(const std::unordered_map<std::string, float> &source,
                     OUT PrecomputeValueMap &out, bool useTeqUnits = false) {
  out.reserve(source.size());
  for (const auto &entry : source) {
    out[entry.first] = roundForConsumer(entry.second, useTeqUnits);
  }
}

/** A missing key reads as NaN, which poisons the phantom's total and drops it. */
double lockValueOrNan(const PrecomputeValueMap &map, const std::string &key) {
  const auto it = map.find(key);
  return it == map.end() ? std::numeric_limits<double>::quiet_NaN() : it->second;
}

double dasPenalty(bool useDas, int dasChargeAfter, const std::string &key,
                  const PrecomputeValueMap &partialPenalties,
                  const PrecomputeValueMap &minPenalties) {
  if (!useDas) {
    return 0;
  }
  if (partialPenalties.find(key) == partialPenalties.end()
      || minPenalties.find(key) == minPenalties.end()) {
    return 0;
  }
  if (dasChargeAfter >= 15) {
    return 0;
  }
  if (dasChargeAfter >= 10) {
    return partialPenalties.at(key);
  }
  return minPenalties.at(key);
}

LeafEvalSA dasPenaltySA(bool useDas, int dasChargeAfter, const std::string &key,
                        const PrecomputeSAMap &partialPenalties,
                        const PrecomputeSAMap &minPenalties) {
  if (!useDas || dasChargeAfter >= 15) {
    return {0.0f, 0.0f};
  }
  if (partialPenalties.find(key) == partialPenalties.end()
      || minPenalties.find(key) == minPenalties.end()) {
    return {0.0f, 0.0f};
  }
  if (dasChargeAfter >= 10) {
    return partialPenalties.at(key);
  }
  return minPenalties.at(key);
}

const double SHIFT_INPUT_COST = -0.1;
const double ROT_INPUT_COST = -0.2;
const double COMBINED_SHIFT_ROT_INPUT_COST = -0.3;
// Scales legacy fastEval (~300 pts/Tetris) input-cost tiebreakers into calibrated Teq units
// (-0.0005 shift, -0.0010 rot, -0.0015 combined).
const double TEQ_INPUT_COST_SCALE = 1.0 / 200.0;

int reactionSliceIndex(const std::string &inputSequence, int reactionTime) {
  const bool holdsThroughAre = inputSequence.find('_') != std::string::npos;
  return holdsThroughAre ? reactionTime + 1 : reactionTime;
}

int activeShiftDir(char c) {
  switch (c) {
  case 'L':
  case 'E':
  case 'F':
    return -1;
  case 'R':
  case 'I':
  case 'G':
    return 1;
  default:
    return 0;
  }
}

int activeRotDir(char c) {
  switch (c) {
  case 'A':
  case 'E':
  case 'I':
  case 'e':
  case 'i':
    return 1;
  case 'B':
  case 'F':
  case 'G':
  case 'f':
  case 'g':
    return -1;
  default:
    return 0;
  }
}

/**
 * Input cost of an adjustment measured as symmetric frame-by-frame deviation
 * from the phantom's post-reaction default move, plus symmetric tuck/spin
 * deviation.
 *
 * Active shift and rotation components matching the default move on the same
 * frame are discounted to zero; any differing component (whether added,
 * omitted, or changed to the opposite direction) pays one standard cost
 * (-0.1 shift, -0.2 rotation, -0.3 combined).
 *
 * TODO: non-default tuck/spin adjustments still count the tuck character twice
 * (once in the per-frame loop and once via inputCostX10ForChar). Fixing it is a
 * deliberate behavior change pinned by the collapse tests.
 */
double adjustmentInputCost(const PrecomputePossibility &possibility,
                           const PrecomputePhantom &phantom, int reactionTime) {
  const std::string *defSeqPtr = nullptr;
  size_t defOffset = 0;
  size_t defSuffixLen = 0;
  if (phantom.hasInitialPlacement) {
    const std::string &defSeq = phantom.initial.inputSequence;
    defSeqPtr = &defSeq;
    defOffset = static_cast<size_t>(
        min(reactionSliceIndex(defSeq, reactionTime), static_cast<int>(defSeq.size())));
    defSuffixLen = defSeq.size() - defOffset;
  }

  const std::string &adjSeq = possibility.inputSequence;
  const size_t len = max(adjSeq.size(), defSuffixLen);
  double cost = 0;
  for (size_t k = 0; k < len; k++) {
    const char adjChar = k < adjSeq.size() ? adjSeq[k] : '.';
    const char defChar = k < defSuffixLen ? (*defSeqPtr)[defOffset + k] : '.';

    const bool shiftDiffers = activeShiftDir(adjChar) != activeShiftDir(defChar);
    const bool rotDiffers = activeRotDir(adjChar) != activeRotDir(defChar);

    if (shiftDiffers && rotDiffers) {
      cost += COMBINED_SHIFT_ROT_INPUT_COST;
    } else if (shiftDiffers) {
      cost += SHIFT_INPUT_COST;
    } else if (rotDiffers) {
      cost += ROT_INPUT_COST;
    }
  }

  const int defTuckCostX10 = (phantom.hasInitialPlacement && defSuffixLen > 0)
                                 ? inputCostX10ForChar(phantom.initial.tuckInput)
                                 : 0;
  const bool sameDefaultTuck = defTuckCostX10 != 0
                               && possibility.tuckInput == phantom.initial.tuckInput
                               && possibility.rot == phantom.initial.rot
                               && possibility.x == phantom.initial.x
                               && possibility.y == phantom.initial.y;
  const double tuckCost =
      sameDefaultTuck ? 0.0 : (inputCostX10ForChar(possibility.tuckInput) + defTuckCostX10) / 10.0;
  return cost + tuckCost;
}

/** NES PRNG transition odds, indexed T J Z O S L I. */
double pieceProbability(const Piece *current, const Piece *next) {
  static const int TRANSITIONS[7][7] = {{2, 10, 12, 10, 10, 10, 10}, {12, 2, 10, 10, 10, 10, 10},
                                        {10, 12, 2, 10, 10, 10, 10}, {10, 10, 10, 4, 10, 10, 10},
                                        {10, 10, 10, 10, 4, 10, 10}, {12, 10, 10, 10, 10, 2, 10},
                                        {10, 10, 10, 10, 12, 10, 2}};
  auto tableIndex = [](char id) {
    switch (id) {
    case 'T':
      return 0;
    case 'J':
      return 1;
    case 'Z':
      return 2;
    case 'O':
      return 3;
    case 'S':
      return 4;
    case 'L':
      return 5;
    case 'I':
      return 6;
    default:
      return 0;
    }
  };
  return TRANSITIONS[tableIndex(current->id)][tableIndex(next->id)] / 64.0;
}

PrecomputePossibility toPrecomputePossibility(const FullMovePossibility &possibility,
                                              int existingRotation, int initialX, int initialY,
                                              int numOrientations) {
  PrecomputePossibility out;
  out.rot = possibility.rotationIndex;
  out.x = possibility.x;
  out.y = possibility.y;
  out.relRot = (possibility.rotationIndex - existingRotation + numOrientations) % numOrientations;
  out.relX = possibility.x - initialX;
  out.relY = possibility.y - initialY;
  out.inputSequence = possibility.inputSequence;
  out.tuckInput = possibility.tuckInput;
  out.dasChargeAfter = possibility.dasChargeAfter;
  out.numLinesCleared = possibility.numLinesCleared;
  return out;
}

/** The push-down rewrite: hold the piece on the stack with D inputs. */
std::string pushDownSequence(const std::string &inputString) {
  const std::string::size_type lockStart = inputString.find('*');
  std::string preLock = inputString.substr(0, lockStart);
  int fallenFrames = 0;
  for (int i = static_cast<int>(preLock.length()) - 1; i > 0; i--) {
    if (preLock[i] != '.') {
      break;
    }
    fallenFrames++;
  }
  preLock = preLock.substr(0, preLock.length() - fallenFrames);
  const int holdFrames = static_cast<int>(ceil(0.666 * fallenFrames)) + 2;
  for (int i = 0; i < holdFrames; i++) {
    preLock += "D";
  }
  return preLock;
}

/** rot,x,y | sequence split at the reaction time | board | level | lines | das. */
std::string formatDefaultLine(const PrecomputePossibility &placement, int reactionTime,
                              const unsigned int board[20], const Piece *piece, int level,
                              int lines) {
  char head[32];
  snprintf(head, sizeof(head), "%d,%d,%d|", placement.relRot, placement.relX, placement.relY);

  const std::string sequence = placement.inputSequence.empty() ? "none" : placement.inputSequence;
  const int sliceIndex = reactionSliceIndex(placement.inputSequence, reactionTime);
  const int clamped = min(sliceIndex, static_cast<int>(sequence.size()));

  std::string out = head;
  out += sequence.substr(0, clamped);
  out += "~~";
  out += sequence.substr(clamped);
  out += "|";

  unsigned int afterBoard[20];
  boardAfterLock(board, piece, placement.rot, placement.x, placement.y, afterBoard);
  out += renderBoard(afterBoard);

  char tail[48];
  snprintf(tail, sizeof(tail), "|%d|%d|%d",
           getLevelAfterLineClears(level, lines, placement.numLinesCleared),
           lines + placement.numLinesCleared, placement.dasChargeAfter);
  out += tail;
  return out;
}

/** rot,x,y | sequence | board | level | lines | das. */
std::string formatPieceLine(const PrecomputePossibility &placement, bool pushDown,
                            const unsigned int board[20], const Piece *piece, int level,
                            int lines) {
  const int levelAfter = getLevelAfterLineClears(level, lines, placement.numLinesCleared);
  const std::string sequence =
      (pushDown && levelAfter == 18)
          ? pushDownSequence(placement.inputSequence)
          : (placement.inputSequence.empty() ? "none" : placement.inputSequence);

  char head[32];
  snprintf(head, sizeof(head), "%d,%d,%d|", placement.relRot, placement.relX, placement.relY);
  std::string out = head;
  out += sequence;

  unsigned int afterBoard[20];
  boardAfterLock(board, piece, placement.rot, placement.x, placement.y, afterBoard);
  out += "|";
  out += renderBoard(afterBoard);

  char tail[48];
  snprintf(tail, sizeof(tail), "|%d|%d|%d", levelAfter, lines + placement.numLinesCleared,
           placement.dasChargeAfter);
  out += tail;
  return out;
}

/** Default line plus one line per next piece, with the fallback markers. */
std::string formatPrecomputeResult(const PrecomputePhantom &phantom,
                                   const PrecomputePossibility *const bestPerPiece[7],
                                   int reactionTime, bool pushDown, const unsigned int board[20],
                                   const Piece *piece, int level, int lines) {
  std::string out = "Default:";
  std::string defaultPostReactionSeq;
  if (phantom.hasInitialPlacement) {
    out += formatDefaultLine(phantom.initial, reactionTime, board, piece, level, lines);
    if (!phantom.initial.inputSequence.empty()) {
      const int sliceIndex = reactionSliceIndex(phantom.initial.inputSequence, reactionTime);
      if (static_cast<size_t>(sliceIndex) < phantom.initial.inputSequence.size()) {
        defaultPostReactionSeq = phantom.initial.inputSequence.substr(sliceIndex);
      }
    }
  } else {
    out += "N/A (0 reaction time)";
  }

  const bool canContinue =
      phantom.hasInitialPlacement
      && phantom.initial.inputSequence.length() > static_cast<size_t>(reactionTime);
  for (int i = 0; i < 7; i++) {
    out += "\n";
    out += RESPONSE_PIECE_ORDER[i];
    out += ":";
    if (bestPerPiece[i] != NULL) {
      const int levelAfter =
          getLevelAfterLineClears(level, lines, bestPerPiece[i]->numLinesCleared);
      const std::string pieceSeq = (pushDown && levelAfter == 18)
                                       ? pushDownSequence(bestPerPiece[i]->inputSequence)
                                       : bestPerPiece[i]->inputSequence;
      if (!defaultPostReactionSeq.empty() && pieceSeq == defaultPostReactionSeq) {
        out += "continue";
      } else {
        out += formatPieceLine(*bestPerPiece[i], pushDown, board, piece, level, lines);
      }
    } else {
      out += canContinue ? "continue" : "none";
    }
  }
  return out;
}

} // namespace

PrecomputeState preparePrecomputeState(GameState gameState, const Piece *curPiece,
                                       char const *inputFrameTimeline, int dasCharge,
                                       int reactionTime, int pruningBreadth, int playoutCount,
                                       int playoutLength, const EvalContext *evalContext,
                                       const PieceRangeContext pieceRangeContextLookup[4],
                                       const SearchBudget *budget) {
  const int numOrientations = numOrientationsOf(curPiece);
  const std::chrono::steady_clock::time_point entryNow = std::chrono::steady_clock::now();

  // Step 1: the current piece's placements, with the mid-air snapshots.
  std::vector<FullMovePossibility> initialResults;
  std::vector<AdjTimeSimStateSlot> captures;
  fullMoveSearch(gameState, curPiece, inputFrameTimeline, dasCharge,
                 /* trackInputSequences= */ true, initialResults, FullMoveSearchContext(),
                 reactionTime, &captures);
  PrecomputeState state;
  state.reactionTime = reactionTime;
  state.useDAS = dasCharge != -1;
  state.useTeqUnits = useLeafValueMode(evalContext);
  state.hasLeafSA = state.useTeqUnits;
  if (initialResults.empty()) {
    // No legal placement: the state keeps no phantoms and the lock lookups do
    // not run at all; the collapse responds "none".
    return state;
  }

  // Step 2: the phantom placements.
  if (reactionTime == 0) {
    // The piece is still unplaced at the reaction time, so the single phantom
    // starts from the spawn state and has no initial placement to show.
    PrecomputePhantom phantom;
    phantom.hasAdjustmentState = true;
    phantom.adjustmentCtx = FullMoveSearchContext();
    phantom.adjustmentDasCharge = dasCharge;
    state.phantoms.push_back(phantom);
  } else {
    std::vector<PrecomputePossibility> initialPlacements;
    initialPlacements.reserve(initialResults.size());
    for (const FullMovePossibility &result : initialResults) {
      initialPlacements.push_back(toPrecomputePossibility(
          result, /* existingRotation= */ 0, INITIAL_X, curPiece->initialY, numOrientations));
    }

    // Fewest inputs first; ties keep the search order.
    std::vector<size_t> order(initialPlacements.size());
    for (size_t i = 0; i < order.size(); i++) {
      order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&initialPlacements](size_t a, size_t b) {
      return countInputsOf(initialPlacements[a].relRot, initialPlacements[a].relX)
             < countInputsOf(initialPlacements[b].relRot, initialPlacements[b].relX);
    });

    state.phantoms.reserve(order.size());
    for (const size_t index : order) {
      const std::string &seq = initialPlacements[index].inputSequence;
      PrecomputePhantom phantom;
      phantom.inputSequence = seq.substr(0, reactionSliceIndex(seq, reactionTime));
      phantom.hasInitialPlacement = true;
      phantom.initial = initialPlacements[index];
      const AdjTimeSimStateSlot &slot = captures[index];
      phantom.hasAdjustmentState = slot.hasCapture;
      if (slot.hasCapture) {
        const AdjTimeSimState &capture = slot.capture;
        phantom.adjustmentCtx.existingXOffset = capture.x - INITIAL_X;
        phantom.adjustmentCtx.existingYOffset = capture.y - curPiece->initialY;
        phantom.adjustmentCtx.framesAlreadyElapsed = capture.frameIndex;
        phantom.adjustmentCtx.existingRotation = capture.rotationIndex;
        phantom.adjustmentCtx.isAdjustment = true;
        phantom.adjustmentCtx.isArrContinued = capture.isArrContinued;
        phantom.adjustmentCtx.dasButtonHeld = capture.dasButtonHeld;
        phantom.adjustmentCtx.preAdjInputSequence = capture.preAdjInputSequence;
        phantom.adjustmentDasCharge = capture.dasCharge;
      }
      state.phantoms.push_back(std::move(phantom));
    }
  }

  // Step 3: one adjustment search per phantom that captured a mid-air state. Running this before
  // Step 4 ensures timed lock lookups observe the exact remaining budget and only the collapse
  // remains afterwards.
  bool anyPhantomHasAdjustment = false;
  for (PrecomputePhantom &phantom : state.phantoms) {
    if (budget != nullptr && budget->isCancelled()) {
      return PrecomputeState();
    }
    if (!phantom.hasAdjustmentState) {
      continue;
    }
    anyPhantomHasAdjustment = true;
    std::vector<FullMovePossibility> adjustmentResults;
    fullMoveSearch(gameState, curPiece, inputFrameTimeline, phantom.adjustmentDasCharge,
                   /* trackInputSequences= */ true, adjustmentResults, phantom.adjustmentCtx,
                   /* reactionTime= */ -1, /* adjTimeCaptures= */ NULL);
    phantom.possibleAdjustments.reserve(adjustmentResults.size());
    for (const FullMovePossibility &result : adjustmentResults) {
      phantom.possibleAdjustments.push_back(toPrecomputePossibility(
          result, phantom.adjustmentCtx.existingRotation,
          INITIAL_X + phantom.adjustmentCtx.existingXOffset,
          curPiece->initialY + phantom.adjustmentCtx.existingYOffset, numOrientations));
    }
  }

  // Step 4: lock value lookup(s), values rounded for the collapse.
  // Precompute the first piece's placements and resulting boards once so all seven next-piece
  // threads (and every DAS charge bucket) share them read-only.
  if (budget != nullptr && budget->isCancelled()) {
    return PrecomputeState();
  }
  const FirstMoveSearchResult firstMoves = buildFirstMoveBranches(
      gameState, curPiece, state.useDAS ? dasCharge : -1,
      state.useDAS ? inputFrameTimeline : evalContext->pieceRangeContext.inputFrameTimeline,
      evalContext, pieceRangeContextLookup, /* hasNextBox= */ anyPhantomHasAdjustment);
  SearchBudget lookupBudget =
      budget != nullptr ? *budget : SearchBudget::fromLegacyParams(pruningBreadth, playoutCount);
  if (lookupBudget.mode == BUDGET_TIME_MS) {
    if (!lookupBudget.hasDeadline) {
      lookupBudget.hasDeadline = true;
      lookupBudget.deadline =
          entryNow + std::chrono::milliseconds(std::max(0, lookupBudget.timeBudgetMs));
    }
    int reserveMs =
        std::min(PRECOMPUTE_COLLAPSE_RESERVE_MS, std::max(0, lookupBudget.timeBudgetMs / 3));
    lookupBudget.deadline -= std::chrono::milliseconds(reserveMs);
  }
  const SearchBudget *lookupBudgetPtr =
      lookupBudget.mode == BUDGET_TIME_MS ? &lookupBudget : budget;

  auto runForSevenPieces = [](auto &&work) {
#ifdef __EMSCRIPTEN__
    // Single-threaded WASM runs the seven independent per-piece jobs sequentially.
    for (int i = 0; i < 7; i++) {
      work(i);
    }
#else
    struct ThreadJoinGuard {
      std::thread (&threads)[7];
      ~ThreadJoinGuard() {
        for (std::thread &t : threads) {
          if (t.joinable()) {
            t.join();
          }
        }
      }
    };
    std::exception_ptr errors[7] = {};
    std::thread threads[7];
    {
      ThreadJoinGuard joinGuard{threads};
      for (int i = 0; i < 7; i++) {
        threads[i] = std::thread([i, &work, &errors]() {
          try {
            work(i);
          } catch (...) {
            errors[i] = std::current_exception();
          }
        });
      }
    }
    // All threads are joined before rethrowing, so a failure surfaces with the
    // first failing piece's diagnostic (piece 0 first).
    for (int i = 0; i < 7; i++) {
      if (errors[i]) {
        std::rethrow_exception(errors[i]);
      }
    }
#endif
  };

  if (!anyPhantomHasAdjustment) {
    // Every initial placement locks before reaction time, so no mid-air adjustment is possible.
    // Run a single next-box-independent (1-ply) lock value lookup instead of seven 2-ply lookups.
    // In DAS mode, still compute all seven shallow per-next-piece DAS penalty maps in parallel so
    // the collapse averages ending-DAS penalties across all seven next pieces.
    state.usedNoNextBoxPath = true;
    if (state.useDAS) {
      const std::atomic<bool> *cancelFlag =
          lookupBudgetPtr != nullptr ? lookupBudgetPtr->cancelFlag : nullptr;
      runForSevenPieces([&](int i) {
        const Piece *nextPiece = &PIECE_LIST[i];
        DasPenaltyMaps penalties = getDasPenaltyMapsWithFirstMoves(
            firstMoves, nextPiece, inputFrameTimeline, evalContext, cancelFlag,
            /* outFullChargePossibilities= */ nullptr, pieceRangeContextLookup);
        roundAndCopyMap(penalties.partialPenalty, state.partialPenalties[i], state.useTeqUnits);
        roundAndCopyMap(penalties.minPenalty, state.minPenalties[i], state.useTeqUnits);
        if (state.hasLeafSA) {
          state.partialPenaltySA[i] = std::move(penalties.partialPenaltySA);
          state.minPenaltySA[i] = std::move(penalties.minPenaltySA);
        }
      });
      if (budget != nullptr && budget->isCancelled()) {
        return PrecomputeState();
      }
    }

#ifdef __EMSCRIPTEN__
    if (lookupBudget.mode == BUDGET_TIME_MS && lookupBudget.calibratedMovesPerMs <= 0.0) {
      lookupBudget.calibratedMovesPerMs = DEFAULT_WASM_CALIBRATED_MOVES_PER_MS;
    }
#endif
    roundAndCopyMap(getLockValueLookupNoNextBoxWithFirstMoves(
                        firstMoves, pruningBreadth, playoutCount, playoutLength, evalContext,
                        pieceRangeContextLookup, lookupBudgetPtr,
                        state.hasLeafSA ? &state.lockSA[0] : nullptr),
                    state.lockValues[0], state.useTeqUnits);
    for (int i = 1; i < 7; i++) {
      state.lockValues[i] = state.lockValues[0];
      if (state.hasLeafSA) {
        state.lockSA[i] = state.lockSA[0];
      }
    }
    return state;
  }

  // Standard precompute: seven independent 2-ply lookups (one thread per next piece on native,
  // sequential under single-threaded Emscripten), each writing only its own slot, so no shared
  // mutable state is touched. Under Emscripten in timed mode, split the remaining wall-clock
  // deadline evenly across the remaining sequential pieces and propagate measured throughput.
#ifdef __EMSCRIPTEN__
  double runningCalibratedRate = lookupBudget.calibratedMovesPerMs > 0.0
                                     ? lookupBudget.calibratedMovesPerMs
                                     : DEFAULT_WASM_CALIBRATED_MOVES_PER_MS;
  bool hasObservedRate = false;
#endif
  runForSevenPieces([&](int i) {
    const Piece *nextPiece = &PIECE_LIST[i];
    const SearchBudget *pieceBudgetPtr = lookupBudgetPtr;
#ifdef __EMSCRIPTEN__
    SearchBudget pieceBudget{};
    double pieceObservedRate = 0.0;
    if (lookupBudget.mode == BUDGET_TIME_MS) {
      const auto now = std::chrono::steady_clock::now();
      const double remainingMs = std::max(
          0.0, std::chrono::duration<double, std::milli>(lookupBudget.deadline - now).count());
      const int piecesLeft = 7 - i;
      const int sliceMs =
          remainingMs > 0.0 ? std::max(1, static_cast<int>(remainingMs / piecesLeft)) : 0;
      const auto pieceDeadline =
          remainingMs > 0.0 ? now + std::chrono::milliseconds(sliceMs) : lookupBudget.deadline;
      pieceBudget = SearchBudget::fromDeadline(sliceMs, pieceDeadline, runningCalibratedRate);
      pieceBudget.setStageBreadths(lookupBudget.stageBreadths, lookupBudget.numStageBreadths);
      pieceBudget.cancelFlag = lookupBudget.cancelFlag;
      pieceBudget.observedMovesPerMsOut = &pieceObservedRate;
      pieceBudgetPtr = &pieceBudget;
    }
#endif
    if (state.useDAS) {
      DasLockValueMaps maps = getLockValueLookupDasMapsWithFirstMoves(
          firstMoves, nextPiece, pruningBreadth, playoutCount, playoutLength, inputFrameTimeline,
          evalContext, pieceRangeContextLookup, pieceBudgetPtr);
      roundAndCopyMap(maps.partialPenalty, state.partialPenalties[i], state.useTeqUnits);
      roundAndCopyMap(maps.minPenalty, state.minPenalties[i], state.useTeqUnits);
      roundAndCopyMap(maps.lockValue, state.lockValues[i], state.useTeqUnits);
      if (state.hasLeafSA) {
        state.partialPenaltySA[i] = std::move(maps.partialPenaltySA);
        state.minPenaltySA[i] = std::move(maps.minPenaltySA);
        state.lockSA[i] = std::move(maps.lockSA);
      }
    } else {
      roundAndCopyMap(getLockValueLookupMappedWithFirstMoves(
                          firstMoves, nextPiece, pruningBreadth, playoutCount, playoutLength,
                          evalContext, pieceRangeContextLookup, pieceBudgetPtr,
                          state.hasLeafSA ? &state.lockSA[i] : nullptr),
                      state.lockValues[i], state.useTeqUnits);
    }
#ifdef __EMSCRIPTEN__
    if (pieceObservedRate > 0.0) {
      runningCalibratedRate = hasObservedRate
                                  ? (0.5 * runningCalibratedRate + 0.5 * pieceObservedRate)
                                  : pieceObservedRate;
      hasObservedRate = true;
      if (lookupBudget.observedMovesPerMsOut != nullptr) {
        *lookupBudget.observedMovesPerMsOut = runningCalibratedRate;
      }
    }
#endif
  });

  return state;
}

std::string collapseAndFormatPrecompute(const PrecomputeState &state, const unsigned int board[20],
                                        const Piece *piece, int level, int lines, bool pushDown) {
  // Step 5: the collapse.
  const double inputScale = state.useTeqUnits ? TEQ_INPUT_COST_SCALE : 1.0;
  double bestPhantomValue = PRECOMPUTE_MIN_VALUE;
  std::string overallResponse = "none";
  for (const PrecomputePhantom &phantom : state.phantoms) {
    double totalValue = 0;
    const PrecomputePossibility *bestPerPiece[7] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL};

    if (phantom.possibleAdjustments.empty()) {
      if (!phantom.hasInitialPlacement) {
        // The spawn-state search already proved non-empty (prepare returns no
        // phantoms otherwise), so the reaction-time-zero phantom always has
        // adjustments. Reaching this point would mean the invariant broke.
        throw std::runtime_error("Precompute phantom has no placement and no adjustments.");
      }
      for (int i = 0; i < 7; i++) {
        const std::string key =
            encodeLockCell(phantom.initial.rot, phantom.initial.x, phantom.initial.y);
        const double value = lockValueOrNan(state.lockValues[i], key)
                             + (inputCostX10ForChar(phantom.initial.tuckInput) / 10.0) * inputScale
                             + dasPenalty(state.useDAS, phantom.initial.dasChargeAfter, key,
                                          state.partialPenalties[i], state.minPenalties[i]);
        // Keep the multiply out of the addition: a fused multiply-add rounds
        // once per term instead of twice, and the single-rounding result can
        // flip one of the exact phantom ties the collapse must resolve
        // first-wins. The two-rounding accumulation is the contract here.
        const double term = value * pieceProbability(piece, &PIECE_LIST[i]);
        totalValue += term;
      }
    } else {
      for (int i = 0; i < 7; i++) {
        double maxValue = PRECOMPUTE_MIN_VALUE;
        const PrecomputePossibility *bestAdjustment = NULL;
        for (const PrecomputePossibility &adjustment : phantom.possibleAdjustments) {
          const std::string key = encodeLockCell(adjustment.rot, adjustment.x, adjustment.y);
          if (state.lockValues[i].find(key) == state.lockValues[i].end()) {
            continue;
          }
          const double value =
              state.lockValues[i].at(key)
              + adjustmentInputCost(adjustment, phantom, state.reactionTime) * inputScale
              + dasPenalty(state.useDAS, adjustment.dasChargeAfter, key, state.partialPenalties[i],
                           state.minPenalties[i]);
          // A tie keeps the later adjustment.
          if (value >= maxValue) {
            maxValue = value;
            bestAdjustment = &adjustment;
          }
        }
        bestPerPiece[i] = bestAdjustment;
        // Two roundings per term, never a fused multiply-add (see the
        // default-placement branch above for why the fused form is wrong).
        const double term = maxValue * pieceProbability(piece, &PIECE_LIST[i]);
        totalValue += term;
      }
    }

    const double phantomValue = totalValue / 7;
    // A tie keeps the earlier phantom.
    if (phantomValue > bestPhantomValue) {
      overallResponse = formatPrecomputeResult(phantom, bestPerPiece, state.reactionTime, pushDown,
                                               board, piece, level, lines);
      bestPhantomValue = phantomValue;
    }
  }

  return overallResponse;
}

std::vector<PrecomputePhantomBreakdown> analyzePrecomputeCollapse(const PrecomputeState &state,
                                                                  const Piece *piece) {
  std::vector<PrecomputePhantomBreakdown> breakdowns;
  breakdowns.reserve(state.phantoms.size());

  const double inputScale = state.useTeqUnits ? TEQ_INPUT_COST_SCALE : 1.0;
  double bestPhantomValue = PRECOMPUTE_MIN_VALUE;
  int winnerBreakdownIdx = -1;

  auto classifyDasBucket = [&](int dasAfter) -> const char * {
    if (!state.useDAS) {
      return "tap";
    }
    if (dasAfter >= 15) {
      return "full";
    }
    if (dasAfter >= 10) {
      return "partial";
    }
    return "min";
  };

  for (size_t pIdx = 0; pIdx < state.phantoms.size(); pIdx++) {
    const PrecomputePhantom &phantom = state.phantoms[pIdx];
    PrecomputePhantomBreakdown bd;
    bd.phantomIndex = static_cast<int>(pIdx);
    bd.hasInitialPlacement = phantom.hasInitialPlacement;
    bd.inputPrefix = phantom.inputSequence;
    bd.numAdjustments = static_cast<int>(phantom.possibleAdjustments.size());

    if (phantom.hasInitialPlacement) {
      bd.rot = phantom.initial.rot;
      bd.x = phantom.initial.x;
      bd.y = phantom.initial.y;
      bd.relRot = phantom.initial.rot;
      bd.relX = phantom.initial.x - INITIAL_X;
      bd.relY = phantom.initial.y - piece->initialY;
      bd.defaultKey = encodeLockCell(bd.rot, bd.x, bd.y);
      bd.dasChargeAfter = phantom.initial.dasChargeAfter;
      bd.linesCleared = phantom.initial.numLinesCleared;

      // Compute no-adjustment baseline (initial placement for all 7 next pieces).
      double noAdjTotal = 0.0;
      double noAdjSurvTotal = 0.0;
      double noAdjAdvTotal = 0.0;
      bool noAdjOk = true;
      bool noAdjSAOk = state.useTeqUnits && state.hasLeafSA;
      for (int i = 0; i < 7; i++) {
        auto it = state.lockValues[i].find(bd.defaultKey);
        if (it == state.lockValues[i].end()) {
          noAdjOk = false;
          break;
        }
        const double inCost = (inputCostX10ForChar(phantom.initial.tuckInput) / 10.0) * inputScale;
        const double val = it->second
                           + inCost
                           + dasPenalty(state.useDAS, phantom.initial.dasChargeAfter, bd.defaultKey,
                                        state.partialPenalties[i], state.minPenalties[i]);
        const double prob = pieceProbability(piece, &PIECE_LIST[i]);
        // Separate multiply and add to disable FMA contraction and stay bit-exact with
        // collapseAndFormatPrecompute on phantom tie-breaks.
        const double term = val * prob;
        noAdjTotal += term;
        if (noAdjSAOk) {
          const auto saIt = state.lockSA[i].find(bd.defaultKey);
          if (saIt == state.lockSA[i].end()) {
            noAdjSAOk = false;
          } else {
            const LeafEvalSA dasSA =
                dasPenaltySA(state.useDAS, phantom.initial.dasChargeAfter, bd.defaultKey,
                             state.partialPenaltySA[i], state.minPenaltySA[i]);
            const double s =
                std::max(0.0, std::min(1.0, static_cast<double>(saIt->second.survival)
                                                + static_cast<double>(dasSA.survival)));
            const double a = static_cast<double>(saIt->second.advantage)
                             + static_cast<double>(dasSA.advantage)
                             + inCost;
            noAdjSurvTotal += s * prob;
            noAdjAdvTotal += a * prob;
          }
        }
      }
      if (noAdjOk) {
        bd.hasNoAdjAvg = true;
        bd.noAdjWeightedAvg = noAdjTotal;
        if (noAdjSAOk) {
          bd.hasNoAdjLeafBreakdown = true;
          bd.noAdjSurvivalChance = std::max(0.0, std::min(1.0, noAdjSurvTotal));
          bd.noAdjAdvantageTeq = noAdjAdvTotal;
        }
      }
    }

    // Collect unique adjustment lock keys in search order.
    for (const PrecomputePossibility &adj : phantom.possibleAdjustments) {
      std::string ak = encodeLockCell(adj.rot, adj.x, adj.y);
      if (std::find(bd.adjustmentKeys.begin(), bd.adjustmentKeys.end(), ak)
          == bd.adjustmentKeys.end()) {
        bd.adjustmentKeys.push_back(std::move(ak));
      }
    }

    double totalValue = 0.0;
    double totalSurv = 0.0;
    double totalAdv = 0.0;
    bool allPiecesSAOk = state.useTeqUnits && state.hasLeafSA;
    if (phantom.possibleAdjustments.empty()) {
      if (phantom.hasInitialPlacement) {
        for (int i = 0; i < 7; i++) {
          const double raw = lockValueOrNan(state.lockValues[i], bd.defaultKey);
          const double inCost =
              (inputCostX10ForChar(phantom.initial.tuckInput) / 10.0) * inputScale;
          const double pen = dasPenalty(state.useDAS, phantom.initial.dasChargeAfter, bd.defaultKey,
                                        state.partialPenalties[i], state.minPenalties[i]);
          const double value = raw + inCost + pen;
          const double prob = pieceProbability(piece, &PIECE_LIST[i]);
          const double term = value * prob;
          totalValue += term;

          PrecomputePieceBreakdown &pb = bd.byPiece[i];
          pb.valid = !std::isnan(raw);
          pb.isContinue = true;
          pb.key = bd.defaultKey;
          pb.rot = bd.rot;
          pb.x = bd.x;
          pb.y = bd.y;
          pb.relRot = bd.relRot;
          pb.relX = bd.relX;
          pb.relY = bd.relY;
          pb.rawLockValue = raw;
          pb.dasPenalty = pen;
          pb.dasBucket = classifyDasBucket(phantom.initial.dasChargeAfter);
          pb.inputCost = inCost;
          pb.totalValue = value;
          pb.dasChargeAfter = phantom.initial.dasChargeAfter;
          pb.linesCleared = phantom.initial.numLinesCleared;
          pb.inputSequence.clear();
          if (state.useTeqUnits && state.hasLeafSA) {
            const auto saIt = state.lockSA[i].find(bd.defaultKey);
            if (pb.valid && saIt != state.lockSA[i].end()) {
              const LeafEvalSA dasSA =
                  dasPenaltySA(state.useDAS, phantom.initial.dasChargeAfter, bd.defaultKey,
                               state.partialPenaltySA[i], state.minPenaltySA[i]);
              pb.hasLeafBreakdown = true;
              pb.survivalChance =
                  std::max(0.0, std::min(1.0, static_cast<double>(saIt->second.survival)
                                                  + static_cast<double>(dasSA.survival)));
              pb.advantageTeq = static_cast<double>(saIt->second.advantage)
                                + static_cast<double>(dasSA.advantage)
                                + inCost;
              totalSurv += pb.survivalChance * prob;
              totalAdv += pb.advantageTeq * prob;
            } else {
              allPiecesSAOk = false;
            }
          }
        }
      } else {
        allPiecesSAOk = false;
      }
    } else {
      for (int i = 0; i < 7; i++) {
        double maxValue = PRECOMPUTE_MIN_VALUE;
        const PrecomputePossibility *bestAdjustment = NULL;
        double bestRaw = 0.0;
        double bestPen = 0.0;
        double bestInCost = 0.0;
        std::string bestKey;

        for (const PrecomputePossibility &adjustment : phantom.possibleAdjustments) {
          const std::string key = encodeLockCell(adjustment.rot, adjustment.x, adjustment.y);
          auto it = state.lockValues[i].find(key);
          if (it == state.lockValues[i].end()) {
            continue;
          }
          const double raw = it->second;
          const double inCost =
              adjustmentInputCost(adjustment, phantom, state.reactionTime) * inputScale;
          const double pen = dasPenalty(state.useDAS, adjustment.dasChargeAfter, key,
                                        state.partialPenalties[i], state.minPenalties[i]);
          const double value = raw + inCost + pen;
          // Tie keeps the later adjustment (identical to collapseAndFormatPrecompute).
          if (value >= maxValue) {
            maxValue = value;
            bestAdjustment = &adjustment;
            bestRaw = raw;
            bestPen = pen;
            bestInCost = inCost;
            bestKey = key;
          }
        }
        const double prob = pieceProbability(piece, &PIECE_LIST[i]);
        const double term = maxValue * prob;
        totalValue += term;

        if (bestAdjustment != NULL) {
          PrecomputePieceBreakdown &pb = bd.byPiece[i];
          pb.valid = true;
          pb.key = bestKey;
          pb.rot = bestAdjustment->rot;
          pb.x = bestAdjustment->x;
          pb.y = bestAdjustment->y;
          pb.relRot = bestAdjustment->rot;
          pb.relX = bestAdjustment->x - INITIAL_X;
          pb.relY = bestAdjustment->y - piece->initialY;
          pb.isContinue = phantom.hasInitialPlacement && bestKey == bd.defaultKey;
          pb.rawLockValue = bestRaw;
          pb.dasPenalty = bestPen;
          pb.dasBucket = classifyDasBucket(bestAdjustment->dasChargeAfter);
          pb.inputCost = bestInCost;
          pb.totalValue = maxValue;
          pb.dasChargeAfter = bestAdjustment->dasChargeAfter;
          pb.linesCleared = bestAdjustment->numLinesCleared;
          pb.inputSequence = bestAdjustment->inputSequence;
          if (state.useTeqUnits && state.hasLeafSA) {
            const auto saIt = state.lockSA[i].find(bestKey);
            if (saIt != state.lockSA[i].end()) {
              const LeafEvalSA dasSA =
                  dasPenaltySA(state.useDAS, bestAdjustment->dasChargeAfter, bestKey,
                               state.partialPenaltySA[i], state.minPenaltySA[i]);
              pb.hasLeafBreakdown = true;
              pb.survivalChance =
                  std::max(0.0, std::min(1.0, static_cast<double>(saIt->second.survival)
                                                  + static_cast<double>(dasSA.survival)));
              pb.advantageTeq = static_cast<double>(saIt->second.advantage)
                                + static_cast<double>(dasSA.advantage)
                                + bestInCost;
              totalSurv += pb.survivalChance * prob;
              totalAdv += pb.advantageTeq * prob;
            } else {
              allPiecesSAOk = false;
            }
          }
        } else {
          allPiecesSAOk = false;
        }
      }
    }

    const double phantomValue = totalValue / 7;
    bd.weightedAvg = totalValue;
    if (allPiecesSAOk) {
      bd.hasLeafBreakdown = true;
      bd.survivalChance = std::max(0.0, std::min(1.0, totalSurv));
      bd.advantageTeq = totalAdv;
    }
    if (phantomValue > bestPhantomValue) {
      bestPhantomValue = phantomValue;
      winnerBreakdownIdx = static_cast<int>(breakdowns.size());
    }
    breakdowns.push_back(std::move(bd));
  }

  if (winnerBreakdownIdx >= 0) {
    breakdowns[winnerBreakdownIdx].isWinner = true;
  }

  std::stable_sort(breakdowns.begin(), breakdowns.end(),
                   [](const PrecomputePhantomBreakdown &a, const PrecomputePhantomBreakdown &b) {
                     if (a.isWinner != b.isWinner) {
                       return a.isWinner;
                     }
                     const bool aNan = std::isnan(a.weightedAvg);
                     const bool bNan = std::isnan(b.weightedAvg);
                     if (aNan != bNan) {
                       return !aNan;
                     }
                     if (a.weightedAvg != b.weightedAvg) {
                       return a.weightedAvg > b.weightedAvg;
                     }
                     return a.phantomIndex < b.phantomIndex;
                   });
  return breakdowns;
}

std::string formatPrecomputeJson(const PrecomputeState &state, const Piece *piece) {
  auto formatJsonDouble = [&state](double val) -> std::string {
    if (!std::isfinite(val)) {
      return "null";
    }
    char buf[32];
    snprintf(buf, sizeof(buf), state.useTeqUnits ? "%.4f" : "%.2f", val);
    if (strcmp(buf, "-0.00") == 0) {
      return "0.00";
    }
    if (strcmp(buf, "-0.0000") == 0) {
      return "0.0000";
    }
    return std::string(buf);
  };

  std::ostringstream out;
  if (state.phantoms.empty()) {
    out
        << "{\"noLegalMoves\":true"
        << ",\"reactionTime\":"
        << state.reactionTime
        << ",\"useDas\":"
        << (state.useDAS ? "true" : "false")
        << ",\"usedNoNextBoxPath\":false"
        << ",\"useTeqUnits\":"
        << (state.useTeqUnits ? "true" : "false")
        << ",\"totalPhantoms\":0"
        << ",\"bestNoAdj\":null"
        << ",\"phantoms\":[]}";
    return out.str();
  }

  const std::vector<PrecomputePhantomBreakdown> rawBreakdowns =
      analyzePrecomputeCollapse(state, piece);

  // Select the best no-adjustment baseline BEFORE mid-air hover deduplication so that
  // two initial placements sharing a mid-air state cannot hide the true max noAdjWeightedAvg.
  // Ties prefer the earlier entry in rawBreakdowns (higher post-adjustment weightedAvg, then
  // fewest inputs).
  const PrecomputePhantomBreakdown *bestNoAdj = nullptr;
  for (const PrecomputePhantomBreakdown &bd : rawBreakdowns) {
    if (!bd.hasInitialPlacement
        || !bd.hasNoAdjAvg
        || !std::isfinite(bd.noAdjWeightedAvg)
        || !std::isfinite(bd.weightedAvg)) {
      continue;
    }
    if (bestNoAdj == nullptr || bd.noAdjWeightedAvg > bestNoAdj->noAdjWeightedAvg) {
      bestNoAdj = &bd;
    }
  }

  // Drop non-finite (NaN/Inf) phantoms and deduplicate phantoms sharing the exact same
  // mid-air hover placement (rot, x, y), keeping the first seen in descending weightedAvg
  // order (winner first).
  std::vector<const PrecomputePhantomBreakdown *> kept;
  kept.reserve(rawBreakdowns.size());
  std::unordered_set<std::string> seenHoverKeys;
  seenHoverKeys.reserve(rawBreakdowns.size());
  for (const PrecomputePhantomBreakdown &bd : rawBreakdowns) {
    if (!std::isfinite(bd.weightedAvg)) {
      continue;
    }
    const PrecomputePhantom &phantom = state.phantoms[bd.phantomIndex];
    if (phantom.hasAdjustmentState && state.reactionTime > 0) {
      const int midRot = phantom.adjustmentCtx.existingRotation;
      const int midX = INITIAL_X + phantom.adjustmentCtx.existingXOffset;
      const int midY = piece->initialY + phantom.adjustmentCtx.existingYOffset;
      if (!seenHoverKeys.insert(encodeLockCell(midRot, midX, midY)).second) {
        continue;
      }
    }
    kept.push_back(&bd);
  }

  static const char *PIECE_NAMES[7] = {"I", "O", "L", "J", "T", "S", "Z"};
  auto writePhantomJson = [&](const PrecomputePhantomBreakdown &bd) {
    const PrecomputePhantom &phantom = state.phantoms[bd.phantomIndex];
    const bool hasMidair = phantom.hasAdjustmentState && state.reactionTime > 0;

    out
        << "{\"phantomIndex\":"
        << bd.phantomIndex
        << ",\"isWinner\":"
        << (bd.isWinner ? "true" : "false")
        << ",\"weightedAvg\":"
        << formatJsonDouble(bd.weightedAvg)
        << ",\"noAdjWeightedAvg\":"
        << ((bd.hasNoAdjAvg && std::isfinite(bd.noAdjWeightedAvg))
                ? formatJsonDouble(bd.noAdjWeightedAvg)
                : "null");
    if (bd.hasLeafBreakdown) {
      out
          << ",\"survivalChance\":"
          << formatJsonDouble(bd.survivalChance)
          << ",\"advantageTeq\":"
          << formatJsonDouble(bd.advantageTeq)
          << ",\"noAdjSurvivalChance\":"
          << ((bd.hasNoAdjLeafBreakdown && std::isfinite(bd.noAdjSurvivalChance))
                  ? formatJsonDouble(bd.noAdjSurvivalChance)
                  : "null")
          << ",\"noAdjAdvantageTeq\":"
          << ((bd.hasNoAdjLeafBreakdown && std::isfinite(bd.noAdjAdvantageTeq))
                  ? formatJsonDouble(bd.noAdjAdvantageTeq)
                  : "null");
    }

    out << ",\"midair\":";
    if (hasMidair) {
      const int midRot = phantom.adjustmentCtx.existingRotation;
      const int midX = INITIAL_X + phantom.adjustmentCtx.existingXOffset;
      const int midY = piece->initialY + phantom.adjustmentCtx.existingYOffset;
      out
          << "{\"rot\":"
          << midRot
          << ",\"x\":"
          << midX
          << ",\"y\":"
          << midY
          << ",\"dasCharge\":"
          << phantom.adjustmentDasCharge
          << ",\"frameIndex\":"
          << phantom.adjustmentCtx.framesAlreadyElapsed
          << ",\"inputSequence\":\""
          << escapeJsonString(phantom.adjustmentCtx.preAdjInputSequence)
          << "\"}";
    } else {
      out << "null";
    }

    out << ",\"default\":";
    if (bd.hasInitialPlacement) {
      out
          << "{\"key\":\""
          << escapeJsonString(bd.defaultKey)
          << "\""
          << ",\"rot\":"
          << bd.rot
          << ",\"x\":"
          << bd.x
          << ",\"y\":"
          << bd.y
          << ",\"dasChargeAfter\":"
          << bd.dasChargeAfter
          << ",\"linesCleared\":"
          << bd.linesCleared
          << ",\"inputSequence\":\""
          << escapeJsonString(phantom.initial.inputSequence)
          << "\"}";
    } else {
      out << "null";
    }

    out << ",\"byPiece\":{";
    for (int p = 0; p < 7; p++) {
      if (p > 0) {
        out << ",";
      }
      out << "\"" << PIECE_NAMES[p] << "\":";
      const PrecomputePieceBreakdown &pb = bd.byPiece[p];
      if (!pb.valid
          || !std::isfinite(pb.totalValue)
          || !std::isfinite(pb.rawLockValue)
          || !std::isfinite(pb.dasPenalty)
          || !std::isfinite(pb.inputCost)) {
        out << "null";
      } else {
        out
            << "{\"key\":\""
            << escapeJsonString(pb.key)
            << "\""
            << ",\"rot\":"
            << pb.rot
            << ",\"x\":"
            << pb.x
            << ",\"y\":"
            << pb.y
            << ",\"isContinue\":"
            << (pb.isContinue ? "true" : "false")
            << ",\"totalValue\":"
            << formatJsonDouble(pb.totalValue)
            << ",\"rawLockValue\":"
            << formatJsonDouble(pb.rawLockValue)
            << ",\"dasPenalty\":"
            << formatJsonDouble(pb.dasPenalty)
            << ",\"inputCost\":"
            << formatJsonDouble(pb.inputCost);
        if (pb.hasLeafBreakdown) {
          out
              << ",\"survivalChance\":"
              << formatJsonDouble(pb.survivalChance)
              << ",\"advantageTeq\":"
              << formatJsonDouble(pb.advantageTeq);
        }
        out
            << ",\"dasChargeAfter\":"
            << pb.dasChargeAfter
            << ",\"dasBucket\":\""
            << pb.dasBucket
            << "\""
            << ",\"linesCleared\":"
            << pb.linesCleared
            << ",\"inputSequence\":\""
            << escapeJsonString(pb.inputSequence)
            << "\"}";
      }
    }
    out << "}}";
  };

  out
      << "{\"noLegalMoves\":false"
      << ",\"reactionTime\":"
      << state.reactionTime
      << ",\"useDas\":"
      << (state.useDAS ? "true" : "false")
      << ",\"usedNoNextBoxPath\":"
      << (state.usedNoNextBoxPath ? "true" : "false")
      << ",\"useTeqUnits\":"
      << (state.useTeqUnits ? "true" : "false")
      << ",\"totalPhantoms\":"
      << kept.size()
      << ",\"bestNoAdj\":";
  if (bestNoAdj != nullptr) {
    writePhantomJson(*bestNoAdj);
  } else {
    out << "null";
  }
  out << ",\"phantoms\":[";

  for (size_t i = 0; i < kept.size(); i++) {
    if (i > 0) {
      out << ",";
    }
    writePhantomJson(*kept[i]);
  }

  out << "]}";
  return out.str();
}

std::string runPrecomputeJson(GameState gameState, const Piece *curPiece,
                              char const *inputFrameTimeline, int dasCharge, int reactionTime,
                              int pruningBreadth, int playoutCount, int playoutLength,
                              const EvalContext *evalContext,
                              const PieceRangeContext pieceRangeContextLookup[4],
                              const SearchBudget *budget) {
  const PrecomputeState state = preparePrecomputeState(
      gameState, curPiece, inputFrameTimeline, dasCharge, reactionTime, pruningBreadth,
      playoutCount, playoutLength, evalContext, pieceRangeContextLookup, budget);
  if (budget != nullptr && budget->isCancelled()) {
    PrecomputeState cancelled;
    cancelled.reactionTime = reactionTime;
    cancelled.useDAS = dasCharge != -1;
    cancelled.useTeqUnits = useLeafValueMode(evalContext);
    return formatPrecomputeJson(cancelled, curPiece);
  }
  return formatPrecomputeJson(state, curPiece);
}

std::string runPrecompute(GameState gameState, const Piece *curPiece,
                          char const *inputFrameTimeline, int dasCharge, int reactionTime,
                          int pruningBreadth, int playoutCount, int playoutLength,
                          const EvalContext *evalContext,
                          const PieceRangeContext pieceRangeContextLookup[4],
                          const SearchBudget *budget) {
  const PrecomputeState state = preparePrecomputeState(
      gameState, curPiece, inputFrameTimeline, dasCharge, reactionTime, pruningBreadth,
      playoutCount, playoutLength, evalContext, pieceRangeContextLookup, budget);
  if (budget != nullptr && budget->isCancelled()) {
    return "none";
  }
  return collapseAndFormatPrecompute(state, gameState.board, curPiece, gameState.level,
                                     gameState.lines, SHOULD_PUSHDOWN);
}

std::string runPrecomputeBackup(GameState gameState, const Piece *curPiece,
                                char const *inputFrameTimeline, int dasCharge, int reactionTime,
                                const EvalContext *evalContext,
                                const PieceRangeContext pieceRangeContextLookup[4]) {
  // Step 1 of the precompute pipeline only: the current piece's placements
  // with their input sequences.
  std::vector<FullMovePossibility> results;
  fullMoveSearch(gameState, curPiece, inputFrameTimeline, dasCharge,
                 /* trackInputSequences= */ true, results, FullMoveSearchContext(), reactionTime,
                 /* adjTimeCaptures= */ NULL);
  if (results.empty()) {
    return "none";
  }

  // The best-eval placement wins. In STANDARD/DIG mode each candidate is scored with
  // leafValue_1 (0-ply calibrated Teq); in LINEOUT it stays on fastEval.
  // Ties keep the first placement in search order.
  const bool leafMode = useLeafValueMode(evalContext);
  const float rhoRoot =
      leafMode ? leafInterpRho(evalContext->pieceRangeContext.max5TapHeight) : 0.0f;
  const float lamRoot = leafMode ? computeProductionLambda(gameState.level, /* hasNextBox= */ false,
                                                           evalContext->aggressionLevel)
                                 : 0.0f;
  const FullMovePossibility *winner = &results[0];
  float bestScore = FLOAT_MIN;
  for (const FullMovePossibility &result : results) {
    const LockPlacement placement = {result.x,
                                     result.y,
                                     result.rotationIndex,
                                     /* tuckFrame= */ -1,
                                     result.tuckInput,
                                     curPiece};
    const GameState resultingState = advanceGameState(gameState, placement, evalContext);
    float score = 0.0f;
    if (leafMode) {
      const int lc = resultingState.lines - gameState.lines;
      const float rew = clearRewardTeq(lc, gameState.lines, resultingState.level, gameState.level,
                                       rhoRoot, evalContext->lineoutAt29);
      const LeafEvalSA sa =
          evalStateLeafSA(resultingState, curPiece->index, evalContext->aiMode,
                          evalContext->lineoutAt29, evalContext, pieceRangeContextLookup);
      score = rew + combineLeafSA(sa.survival, sa.advantage, lamRoot);
    } else {
      score =
          fastEval(gameState, resultingState, placement, evalContext, /* outExplanation= */ NULL);
    }
    if (score > bestScore) {
      bestScore = score;
      winner = &result;
    }
  }

  const PrecomputePossibility placement =
      toPrecomputePossibility(*winner, /* existingRotation= */ 0, INITIAL_X, curPiece->initialY,
                              numOrientationsOf(curPiece));
  // The 999 reaction time means no slicing: the Default line carries the full
  // input sequence (the slice clamps to the sequence length).
  std::string out = "Default:";
  out += formatDefaultLine(placement, /* reactionTime= */ 999, gameState.board, curPiece,
                           gameState.level, gameState.lines);
  for (int i = 0; i < 7; i++) {
    out += "\n";
    out += RESPONSE_PIECE_ORDER[i];
    out += ":continue";
  }
  return out;
}
