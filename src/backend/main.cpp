#include <memory>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Unity-build aggregation: all engine C++ sources are included here so every
// target (live_game_server, wasm, CLI, tests) compiles from a single entry point.
#include "../data/tetrominoes.hpp"
#include "../data/canonical_sequences.cpp"
#include "eval.cpp"
#include "eval_context.cpp"
#include "move_result.cpp"
#include "move_search.cpp"
#include "bfs_move_search.cpp"
#include "full_move_search.cpp"
#include "piece_ranges.cpp"
#include "leaf_value.cpp"
#include "expectimax_search.cpp"
#include "playout.cpp"
#include "high_level_search.cpp"
#include "precompute.cpp"
#include "tournament_search.cpp"
#include "piece_rng.cpp"
// #include "../data/ranks_output.cpp"
#include "../data/ranks_base_7.cpp"

template <typename... Args> std::string string_format(const std::string &format, Args... args) {
  int size_s = std::snprintf(nullptr, 0, format.c_str(), args...) + 1; // Extra space for '\0'
  if (size_s <= 0) {
    return "";
  }
  auto size = static_cast<size_t>(size_s);
  std::unique_ptr<char[]> buf(new char[size]);
  std::snprintf(buf.get(), size, format.c_str(), args...);
  return std::string(buf.get(), buf.get() + size - 1); // We don't want the '\0' inside
}

std::string mainProcess(char const *inputStr, RequestType requestType,
                        const EngineTimingContext *timing = nullptr) {
  maybePrint("Input string %s, requestType %d\n", inputStr, requestType);

  // Init empty data structures
  GameState startingGameState = {/* board= */ {},
                                 /* surfaceArray= */ {},
                                 /* numTrueHoles */ 0,
                                 /* numPartialHoles= */ 0,
                                 /* lines= */ 0,
                                 /* level= */ 0};
  unsigned int secondBoard[20] = {};
  const Piece *curPiece = NULL;
  const Piece *nextPiece = NULL;
  int expectimaxDepth = DEFAULT_EXPECTIMAX_DEPTH;
  std::string stageBreadthsRaw;
  std::string timeBudgetMsRaw;
  std::string inputFrameTimeline;
  AggressionLevel aggressionLevel = SAFE;
  // Field 10 of the pipe string (appended after aggressionLevel). -1 = tap mode;
  // 0..16 = the player is holding DAS with this much charge. The field is
  // mandatory -- see TESTING.md's input format.
  int dasCharge = -1;
  // Field 11, present only on PRECOMPUTE requests: the frames the player has to
  // react. 0..60, where 0 means the piece is still unplaced at the reaction time.
  int reactionTime = 0;

  // Loop through the other args
  std::string nonBoardInputString;
  std::string secondBoardStr;
  // The board must be exactly 200 characters of 0/1 followed by the '|' delimiter;
  // anything else (too short, wrong length, bad characters, missing delimiter) is a
  // malformed request: the slicing below would misparse the args or read past the buffer.
  bool board1Valid = strlen(inputStr) > 200 && inputStr[200] == '|';
  for (int i = 0; board1Valid && i < 200; i++) {
    if (inputStr[i] != '0' && inputStr[i] != '1') {
      board1Valid = false;
    }
  }
  if (!board1Valid) {
    return "Error: invalid board string (expected 200 characters of 0/1).";
  }

  // Detect an optional second board: board1 (200 chars of 0/1) + '|' + board2 (200 chars of 0/1) +
  // '|' + rest. RATE_MOVE always has two boards; GET_TOP_MOVES / GET_TOP_MOVES_HYBRID may
  // optionally include one.
  bool hasSecondBoard = false;
  {
    std::string inputStrStd(inputStr);
    if (inputStrStd.length() > 402 && inputStrStd[200] == '|' && inputStrStd[401] == '|') {
      hasSecondBoard = true;
      for (int i = 0; i < 200; i++) {
        if (inputStr[i] != '0' && inputStr[i] != '1') {
          hasSecondBoard = false;
          break;
        }
      }
      if (hasSecondBoard) {
        for (int i = 0; i < 200; i++) {
          if (inputStr[201 + i] != '0' && inputStr[201 + i] != '1') {
            hasSecondBoard = false;
            break;
          }
        }
      }
    }
  }
  if (hasSecondBoard) {
    // Requests with two boards (RATE_MOVE always; GET_TOP_MOVES / GET_TOP_MOVES_HYBRID optionally).
    secondBoardStr = std::string(inputStr + 201, 200);
    nonBoardInputString = std::string(inputStr + 402); // board1 + delim + board2 + delim
  } else if (requestType == RATE_MOVE) {
    return "Error: RATE_MOVE requests require a value for secondBoard.";
  } else {
    nonBoardInputString =
        std::string(inputStr + 201); // 201 = the length of the board string + 1 for the delimiter
  }

  std::string delim = "|";
  auto start = 0U;
  auto end = nonBoardInputString.find(delim);
  // Every non-board pipe slot is mandatory (stageBreadths and timeBudgetMs may be
  // empty strings "" to use defaults / fixed-depth mode). Missing or malformed fields
  // are rejected with an error instead of silently degrading via atoi() truncation.
  bool fieldProvided[11] = {};
  for (int i = 0; end != std::string::npos; i++) {
    std::string arg = nonBoardInputString.substr(start, end - start);
    int argAsInt = 0;
    const bool argIsInt = parseStrictInt(arg, argAsInt);
    maybePrint("ARG %d: %d\n", i, argAsInt);
    switch (i) {
    case 0:
      if (!argIsInt) {
        return "Error: invalid level value (expected an integer): " + arg;
      }
      if (argAsInt < 18) {
        return "Error: currently only 18, 19, and 29 starts are supported by StackRabbit. "
               "Requested: "
               + arg;
      }
      startingGameState.level = argAsInt;
      fieldProvided[0] = true;
      break;
    case 1:
      if (!argIsInt) {
        return "Error: invalid lines value (expected an integer): " + arg;
      }
      if (argAsInt < 0) {
        return "Error: invalid line count: " + arg;
      }
      startingGameState.lines = argAsInt;
      fieldProvided[1] = true;
      break;
    case 2:
      if (!argIsInt) {
        return "Error: invalid currentPiece value (expected a piece index or -1): " + arg;
      }
      if (argAsInt == -1) {
        return "Error: please provide a value for currentPiece.";
      }
      if (argAsInt < 0 || argAsInt > 6) {
        return "Error: unknown current piece: " + arg;
      }
      curPiece = &(PIECE_LIST[argAsInt]);
      fieldProvided[2] = true;
      break;
    case 3:
      if (!argIsInt) {
        return "Error: invalid nextPiece value (expected a piece index or -1): " + arg;
      }
      if (argAsInt == -1) {
        nextPiece = NULL;
      } else {
        if (argAsInt < 0 || argAsInt > 6) {
          return "Error: unknown next piece: " + arg;
        }
        nextPiece = &(PIECE_LIST[argAsInt]);
      }
      fieldProvided[3] = true;
      break;
    case 4:
      // The timeline drives all tap timing: an empty string (or one with no input
      // frames) makes shouldPerformInputsThisFrame do x % 0 and the engine never
      // taps (or hangs on some platforms), so it is validated strictly.
      if (arg.empty()
          || arg.find_first_not_of("X.") != std::string::npos
          || arg.find('X') == std::string::npos) {
        return "Error: invalid inputFrameTimeline (expected X/. frames with at least one input "
               "frame): "
               + arg;
      }
      inputFrameTimeline = arg;
      fieldProvided[4] = true;
      break;
    case 5:
      if (!argIsInt) {
        return "Error: invalid expectimaxDepth value (expected an integer 0-"
               + std::to_string(MAX_EXPECTIMAX_DEPTH)
               + "): "
               + arg;
      }
      if (argAsInt < 0 || argAsInt > MAX_EXPECTIMAX_DEPTH) {
        return "Error: invalid expectimaxDepth (expected 0-"
               + std::to_string(MAX_EXPECTIMAX_DEPTH)
               + "): "
               + arg;
      }
      expectimaxDepth = argAsInt;
      fieldProvided[5] = true;
      break;
    case 6:
      // Optional 'x'-delimited per-stage breadth overrides (e.g., "12x4x2"); empty = defaults.
      // Validated after parsing once expectimaxDepth is known.
      stageBreadthsRaw = arg;
      fieldProvided[6] = true;
      break;
    case 7:
      // Optional positive wall-clock time budget in milliseconds; empty = fixed-depth mode.
      timeBudgetMsRaw = arg;
      fieldProvided[7] = true;
      break;
    case 8:
      // Play style: "safe", "aggro", or "hyper"; anything else is rejected.
      if (arg == "safe") {
        aggressionLevel = SAFE;
      } else if (arg == "aggro") {
        aggressionLevel = AGGRO;
      } else if (arg == "hyper") {
        aggressionLevel = HYPER;
      } else {
        return "Error: invalid aggressionLevel value (expected safe, aggro, or hyper): " + arg;
      }
      fieldProvided[8] = true;
      break;
    case 9:
      // Incoming DAS charge: -1 = tap mode, 0..16 = DAS mode.
      if (!argIsInt) {
        return "Error: invalid dasCharge value (expected -1 or 0-16): " + arg;
      }
      if (argAsInt < -1 || argAsInt > 16) {
        return "Error: illegal DAS charge (expected -1 for tap mode, or 0-16): " + arg;
      }
      dasCharge = argAsInt;
      fieldProvided[9] = true;
      break;
    case 10:
      if (!isPrecomputePipeRequest(requestType)) {
        break; // other request types ignore trailing fields
      }
      if (!argIsInt) {
        return "Error: invalid reactionTime value (expected an integer between 0 and 60): " + arg;
      }
      if (argAsInt < 0 || argAsInt > 60) {
        return "Error: reaction time exceeds the maximum possible of 60 frames. Did you "
               "accidentally send it in milliseconds? "
               + arg;
      }
      reactionTime = argAsInt;
      fieldProvided[10] = true;
      break;
    default:
      break;
    }

    start = (int)end + (int)delim.length();
    end = nonBoardInputString.find(delim, start);
  }
  // All ten non-board pipe slots are mandatory (stageBreadths and timeBudgetMs may be
  // empty strings "" to use defaults / fixed-depth mode; dasCharge uses -1 for tap mode).
  // The precompute pipe format additionally requires reactionTime as field 11.
  char const *fieldNames[11] = {
      "level",           "lines",         "currentPiece", "nextPiece",       "inputFrameTimeline",
      "expectimaxDepth", "stageBreadths", "timeBudgetMs", "aggressionLevel", "dasCharge",
      "reactionTime"};
  const int requiredFields = isPrecomputePipeRequest(requestType) ? 11 : 10;
  for (int i = 0; i < requiredFields; i++) {
    if (!fieldProvided[i]) {
      return std::string("Error: please provide a value for ") + fieldNames[i] + ".";
    }
  }
  int stageBreadths[MAX_EXPECTIMAX_DEPTH] = {};
  int numStageBreadths = 0;
  bool hasTimeBudget = false;
  int timeBudgetMs = 0;
  std::string searchParseError;
  if (!parseStageBreadthsField(stageBreadthsRaw, expectimaxDepth, stageBreadths, numStageBreadths,
                               searchParseError)) {
    return searchParseError;
  }
  if (!parseTimeBudgetField(timeBudgetMsRaw, expectimaxDepth, hasTimeBudget, timeBudgetMs,
                            searchParseError)) {
    return searchParseError;
  }
  int wellColumn = 9;
  // Fill in the data structures
  encodeBoard(inputStr, startingGameState.board);
  if (secondBoardStr.length() > 0) {
    encodeBoard(secondBoardStr.c_str(), secondBoard);
  }
  getSurfaceArray(startingGameState.board, startingGameState.surfaceArray);
  std::pair<int, float> result = updateSurfaceAndHoles(
      startingGameState.surfaceArray, startingGameState.board, wellColumn, /* isDigMode= */ false);
  startingGameState.numTrueHoles = result.first;
  startingGameState.numPartialHoles = result.second;

  // Calculate global context for the 3 possible gravity values.
  // DAS requests (dasCharge >= 0) carry the player's real timeline on the wire for
  // the DAS move search; the piece-range / eval / playout contexts keep the
  // "DAS-equivalent" tapper approximation
  std::string dasEquivalentTimelineStorage;
  char const *contextInputFrameTimeline = inputFrameTimeline.c_str();
  if (dasCharge >= 0) {
    dasEquivalentTimelineStorage = getDasEquivalentInputTimeline(inputFrameTimeline.c_str());
    contextInputFrameTimeline = dasEquivalentTimelineStorage.c_str();
  }
  const PieceRangeContext pieceRangeContextLookup[4] = {
      getPieceRangeContext(contextInputFrameTimeline, 1, /* gravityDoubled= */ true),
      getPieceRangeContext(contextInputFrameTimeline, 1, /* gravityDoubled= */ false),
      getPieceRangeContext(contextInputFrameTimeline, 2, /* gravityDoubled= */ false),
      getPieceRangeContext(contextInputFrameTimeline, 3, /* gravityDoubled= */ false),
  };
  const EvalContext context = getEvalContext(startingGameState, pieceRangeContextLookup,
                                             /* useTestWeights= */ false, aggressionLevel);

  // Recalculate holes once we have the eval context
  pair<int, float> result2 = updateSurfaceAndHoles(
      startingGameState.surfaceArray, startingGameState.board,
      context.countWellHoles ? -1 : context.wellColumn, context.aiMode == DIG);
  startingGameState.numTrueHoles = result2.first;
  startingGameState.numPartialHoles = result2.second;

  if (LOGGING_ENABLED) {
    printBoard(startingGameState.board);
    printBoardBits(startingGameState.board);
  }

  // Take the specified action on the input based on the request type
  // The lock value lookup is a 2-ply search, so it requires the next piece to be known.
  if ((requestType == GET_LOCK_VALUE_LOOKUP || requestType == GET_LOCK_VALUE_LOOKUP_DAS)
      && nextPiece == NULL) {
    return "Error: lock value lookup requests require a value for nextPiece.";
  }

  const bool leafMode = useLeafValueMode(&context);
  const LineoutPlayoutParams lo =
      lineoutParamsForSearch(expectimaxDepth, stageBreadths, numStageBreadths, hasTimeBudget);
  const int searchDepthArg = leafMode ? expectimaxDepth : lo.playoutLength;
  const int legacyPlayoutCount = leafMode ? 0 : lo.playoutCount;
  const int legacyPruningBreadth =
      leafMode ? (numStageBreadths > 0 ? stageBreadths[0] : 12) : lo.pruningBreadth;

  SearchBudget effectiveBudget{};
  const bool useTimedTournament = hasTimeBudget
                                  && (leafMode
                                      || requestType == GET_LOCK_VALUE_LOOKUP
                                      || requestType == GET_LOCK_VALUE_LOOKUP_DAS
                                      || isPrecomputePipeRequest(requestType));
  if (useTimedTournament) {
    const auto anchor = (timing != nullptr && timing->hasRequestReceived)
                            ? timing->requestReceived
                            : std::chrono::steady_clock::now();
    const double calibratedRate = (requestType == PRECOMPUTE || requestType == PRECOMPUTE_JSON)
                                      ? (timing != nullptr ? timing->calibratedMovesPerMs7T : 0.0)
                                      : (timing != nullptr ? timing->calibratedMovesPerMs1T : 0.0);
    effectiveBudget = SearchBudget::fromDeadline(
        timeBudgetMs, anchor + std::chrono::milliseconds(timeBudgetMs), calibratedRate);
  } else if (leafMode) {
    effectiveBudget = SearchBudget::fromFixedDepth(stageBreadths, numStageBreadths);
  } else {
    effectiveBudget = SearchBudget::fromPlayoutCount(legacyPruningBreadth, legacyPlayoutCount);
  }
  effectiveBudget.setStageBreadths(stageBreadths, numStageBreadths);
  if (timing != nullptr) {
    effectiveBudget.cancelFlag = timing->cancelFlag;
    effectiveBudget.observedMovesPerMsOut = timing->observedMovesPerMsOut;
  }
  const SearchBudget *budgetPtr = &effectiveBudget;

  switch (requestType) {
  case GET_LOCK_VALUE_LOOKUP: {
    return getLockValueLookupEncoded(startingGameState, curPiece, nextPiece, legacyPruningBreadth,
                                     legacyPlayoutCount, searchDepthArg, &context,
                                     pieceRangeContextLookup, budgetPtr);
  }

  case GET_LOCK_VALUE_LOOKUP_DAS: {
    // The real timeline goes to the DAS move search; the piece-range/playout
    // contexts above already hold the derived tapper approximation. When a
    // starting dasCharge is provided (>= 0), filter first-piece reachability
    // from that charge; -1 falls back to DAS_CHARGE_MAX.
    const int firstPieceDasCharge = dasCharge >= 0 ? dasCharge : DAS_CHARGE_MAX;
    return getLockValueLookupDas(startingGameState, curPiece, nextPiece, legacyPruningBreadth,
                                 legacyPlayoutCount, searchDepthArg, firstPieceDasCharge,
                                 inputFrameTimeline.c_str(), &context, pieceRangeContextLookup,
                                 budgetPtr);
  }

  case GET_TOP_MOVES: {
    // needExplanation(GET_TOP_MOVES) is true, so per-move evalExplanation strings are populated.
    // Optionally includes the player's move (from secondBoard) even if it wouldn't otherwise make
    // the top N.
    unsigned int *playerBoard = secondBoardStr.length() > 0 ? secondBoard : nullptr;
    return getTopMoveList(startingGameState, curPiece, nextPiece, NUM_ENGINE_MOVES,
                          legacyPlayoutCount, searchDepthArg, &context, pieceRangeContextLookup,
                          needExplanation(GET_TOP_MOVES), playerBoard, legacyPruningBreadth,
                          budgetPtr);
  }

  case GET_TOP_MOVES_HYBRID: {
    // needExplanation(GET_TOP_MOVES_HYBRID) is true, so both lists include evalExplanation.
    unsigned int *playerBoardHybrid = secondBoardStr.length() > 0 ? secondBoard : nullptr;
    SearchBudget nnbBudget = effectiveBudget;
    if (nnbBudget.mode == BUDGET_TIME_MS && nnbBudget.hasDeadline) {
      const auto now = std::chrono::steady_clock::now();
      if (nnbBudget.deadline > now) {
        const auto halfRem = (nnbBudget.deadline - now) / 2;
        nnbBudget.deadline = now + halfRem;
      }
      nnbBudget.timeBudgetMs = std::max(1, effectiveBudget.timeBudgetMs / 2);
    }
    std::string nnbResult = getTopMoveList(
        startingGameState, curPiece, /* nextPiece= */ NULL, NUM_ENGINE_MOVES, legacyPlayoutCount,
        searchDepthArg, &context, pieceRangeContextLookup, needExplanation(GET_TOP_MOVES_HYBRID),
        playerBoardHybrid, legacyPruningBreadth, &nnbBudget);
    std::string nbResult = getTopMoveList(
        startingGameState, curPiece, nextPiece, NUM_ENGINE_MOVES_ADJUSTMENTS, legacyPlayoutCount,
        searchDepthArg, &context, pieceRangeContextLookup, needExplanation(GET_TOP_MOVES_HYBRID),
        playerBoardHybrid, legacyPruningBreadth, budgetPtr);
    return "{\"noNextBox\":" + nnbResult + ", \"nextBox\":" + nbResult + "}";
  }

  case RATE_MOVE: {
    return rateMove(startingGameState, curPiece, nextPiece, secondBoard, legacyPruningBreadth,
                    legacyPlayoutCount, searchDepthArg, &context, pieceRangeContextLookup,
                    budgetPtr);
  }

  case GET_MOVE: {
    LockLocation bestMove = playOneMove(startingGameState, curPiece, nextPiece,
                                        legacyPruningBreadth, legacyPlayoutCount, searchDepthArg,
                                        &context, pieceRangeContextLookup, budgetPtr);
    // A topped-out board returns NULL_LOCK_LOCATION, which formats here as
    // sentinel coordinates (xOffset > 999999); wire callers rely on this
    // sentinel to detect "no legal moves".
    int xOffset = bestMove.x - 3;
    int rot = bestMove.rotationIndex;
    int yOffset = bestMove.y - curPiece->initialY;
    return string_format("[%d, %d, %d]", rot, xOffset, yOffset);
  }

  case PRECOMPUTE:
  case PRECOMPUTE_BACKUP:
  case PRECOMPUTE_JSON: {
    // The real timeline goes to the move searches; the piece-range / eval /
    // playout contexts above keep the derived tapper approximation.
    if (requestType == PRECOMPUTE) {
      return runPrecompute(startingGameState, curPiece, inputFrameTimeline.c_str(), dasCharge,
                           reactionTime, legacyPruningBreadth, legacyPlayoutCount, searchDepthArg,
                           &context, pieceRangeContextLookup, budgetPtr);
    }
    if (requestType == PRECOMPUTE_JSON) {
      return runPrecomputeJson(startingGameState, curPiece, inputFrameTimeline.c_str(), dasCharge,
                               reactionTime, legacyPruningBreadth, legacyPlayoutCount,
                               searchDepthArg, &context, pieceRangeContextLookup, budgetPtr);
    }
    return runPrecomputeBackup(startingGameState, curPiece, inputFrameTimeline.c_str(), dasCharge,
                               reactionTime, &context, pieceRangeContextLookup);
  }

  default: {
    return "Unknown request";
  }
  }
}
